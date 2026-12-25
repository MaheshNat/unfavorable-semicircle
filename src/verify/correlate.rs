use super::HALF;
use crate::error::{Result, UfscError};
use crate::signal::{self, fft_radix2, sample_linear};
use rayon::prelude::*;
use serde::Serialize;
use std::ops::Range;
use std::sync::OnceLock;

pub const BLOCK_BYTES: usize = 512;
pub const SEED_BYTES: usize = 8_192;
// A block whose bytes barely vary carries no waveform to correlate.
const FLAT_STD: f64 = 1.0;
const INDEX_SIZE: usize = 1 << 16;
const INDEX_HOP: usize = 49_152;
const INDEX_MAX_TEMPLATE: usize = INDEX_SIZE - INDEX_HOP + 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Codec {
    Uint8,
    Int16Le,
    Alaw,
}

impl Codec {
    pub fn width(self) -> usize {
        match self {
            Self::Int16Le => 2,
            Self::Uint8 | Self::Alaw => 1,
        }
    }

    pub fn decode(self, bytes: &[u8]) -> Vec<f32> {
        match self {
            Self::Uint8 => bytes.iter().map(|&b| f32::from(b) - 128.0).collect(),
            Self::Int16Le => bytes
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])))
                .collect(),
            Self::Alaw => bytes.iter().map(|&b| f32::from(alaw(b))).collect(),
        }
    }
}

// ITU-T G.711 A-law expansion to 16-bit linear.
fn alaw(byte: u8) -> i16 {
    let code = byte ^ 0x55;
    let mantissa = i16::from(code & 0x0f) << 4;
    let magnitude = match (code >> 4) & 0x07 {
        0 => mantissa + 8,
        segment => (mantissa + 0x108) << (segment - 1),
    };
    if code & 0x80 == 0 {
        -magnitude
    } else {
        magnitude
    }
}

/// Precomputed forward block-FFTs for repeated correlation searches over one haystack.
pub struct SearchIndex {
    centre: f64,
    spread: f64,
    pairs: Vec<(Vec<f32>, Vec<f32>)>,
}

impl SearchIndex {
    pub fn new(haystack: &[f32]) -> Self {
        if haystack.is_empty() {
            return Self {
                centre: 0.0,
                spread: 0.0,
                pairs: Vec::new(),
            };
        }
        let centre = average(haystack);
        let spread = haystack
            .par_iter()
            .map(|&x| (f64::from(x) - centre).powi(2))
            .sum::<f64>()
            / haystack.len() as f64;
        let num_pairs = haystack.len().div_ceil(2 * INDEX_HOP);
        let pairs: Vec<(Vec<f32>, Vec<f32>)> = (0..num_pairs)
            .into_par_iter()
            .map(|pair| {
                let base = 2 * INDEX_HOP * pair;
                let mut re = vec![0.0; INDEX_SIZE];
                let mut im = vec![0.0; INDEX_SIZE];
                fill_centred(&mut re, haystack, base, centre);
                fill_centred(&mut im, haystack, base + INDEX_HOP, centre);
                fft_radix2(&mut re, &mut im, false);
                (
                    re.into_iter().map(|v| v as f32).collect(),
                    im.into_iter().map(|v| v as f32).collect(),
                )
            })
            .collect();
        Self {
            centre,
            spread,
            pairs,
        }
    }

    pub fn profile(&self, template: &[f32], haystack: &[f32]) -> Vec<f32> {
        let n = template.len();
        if n < 2 || haystack.len() < n {
            return Vec::new();
        }
        if n > INDEX_MAX_TEMPLATE {
            return profile(template, haystack);
        }
        let (kernel_re, kernel_im, energy) = kernel_fft(template, INDEX_SIZE);
        let floor = 1e-6 * self.spread * n as f64;
        let mut out = vec![0.0; haystack.len() - n + 1];
        out.par_chunks_mut(2 * INDEX_HOP).enumerate().for_each_init(
            || (vec![0.0; INDEX_SIZE], vec![0.0; INDEX_SIZE]),
            |(re, im), (pair, scores)| {
                let (cached_re, cached_im) = &self.pairs[pair];
                for i in 0..INDEX_SIZE {
                    let (x, y) = (f64::from(cached_re[i]), f64::from(cached_im[i]));
                    re[i] = x * kernel_re[i] + y * kernel_im[i];
                    im[i] = y * kernel_re[i] - x * kernel_im[i];
                }
                fft_radix2(re, im, true);
                let base = 2 * INDEX_HOP * pair;
                score_pair(
                    scores,
                    &ScoreCtx {
                        haystack,
                        hop: INDEX_HOP,
                        n,
                        centre: self.centre,
                        floor,
                        energy,
                    },
                    base,
                    re,
                    im,
                );
            },
        );
        out
    }

    pub fn search(&self, template: &[f32], haystack: &[f32]) -> Option<Peak> {
        peak_from_scores(&self.profile(template, haystack), 0..haystack.len())
    }

    pub fn search_in(
        &self,
        template: &[f32],
        haystack: &[f32],
        range: Range<usize>,
    ) -> Option<Peak> {
        let n = template.len();
        if n < 2 || range.end > haystack.len() || range.len() < n {
            return None;
        }
        let scores = self.profile(template, haystack);
        let valid = range.start..range.end - n + 1;
        let mut peak = peak_from_scores(&scores, valid)?;
        peak.offset -= range.start;
        peak.runner_up_offset -= range.start;
        Some(peak)
    }
}

/// A file's bytes, kept raw for flatness checks and decoded for matching.
pub struct Reference {
    bytes: Vec<u8>,
    samples: Vec<f32>,
    codec: Codec,
    index: OnceLock<SearchIndex>,
}

impl Reference {
    pub fn new(bytes: Vec<u8>, codec: Codec) -> Self {
        let samples = codec.decode(&bytes);
        Self {
            bytes,
            samples,
            codec,
            index: OnceLock::new(),
        }
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    fn search_index(&self) -> &SearchIndex {
        self.index.get_or_init(|| SearchIndex::new(&self.samples))
    }

    pub fn search(&self, template: &[f32]) -> Option<Peak> {
        self.search_index().search(template, &self.samples)
    }

    pub fn search_in(&self, template: &[f32], range: Range<usize>) -> Option<Peak> {
        self.search_index()
            .search_in(template, &self.samples, range)
    }

    /// The same samples in the opposite order, whatever their width.
    pub fn reversed(&self) -> Self {
        let bytes = self.bytes.chunks_exact(self.codec.width()).rev();
        Self::new(bytes.flatten().copied().collect(), self.codec)
    }
}

/// A recording and the number of its samples that each reference sample lasts.
pub struct Clock<'a> {
    pub pcm: &'a [f32],
    pub step: f64,
}

impl Clock<'_> {
    pub fn len(&self, phase: f64) -> usize {
        (self.pcm.len() as f64 / self.step - phase).floor().max(0.0) as usize
    }

    pub fn ticks(&self, phase: f64) -> Vec<f32> {
        let count = self.len(phase);
        (0..count)
            .into_par_iter()
            .map(|i| sample_linear(self.pcm, (i as f64 + phase) * self.step) as f32)
            .collect()
    }

    pub fn ticks_in(&self, span: Range<usize>, phase: f64) -> Option<Vec<f32>> {
        if span.end > self.len(phase) {
            return None;
        }
        Some(if span.len() >= 65_536 {
            span.into_par_iter()
                .map(|i| sample_linear(self.pcm, (i as f64 + phase) * self.step) as f32)
                .collect()
        } else {
            span.map(|i| sample_linear(self.pcm, (i as f64 + phase) * self.step) as f32)
                .collect()
        })
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Peak {
    pub offset: usize,
    pub r: f64,
    pub runner_up: f64,
    pub runner_up_offset: usize,
}

fn fill_centred(dst: &mut [f64], haystack: &[f32], start: usize, centre: f64) {
    dst.fill(0.0);
    if let Some(tail) = haystack.get(start..) {
        for (slot, &x) in dst.iter_mut().zip(tail) {
            *slot = f64::from(x) - centre;
        }
    }
}

fn kernel_fft(template: &[f32], size: usize) -> (Vec<f64>, Vec<f64>, f64) {
    let mean = average(template);
    let mut kernel_re = vec![0.0; size];
    let mut kernel_im = vec![0.0; size];
    for (dst, &x) in kernel_re.iter_mut().zip(template) {
        *dst = f64::from(x) - mean;
    }
    let energy = signal::dot(&kernel_re, &kernel_re);
    fft_radix2(&mut kernel_re, &mut kernel_im, false);
    (kernel_re, kernel_im, energy)
}

struct ScoreCtx<'a> {
    haystack: &'a [f32],
    hop: usize,
    n: usize,
    centre: f64,
    floor: f64,
    energy: f64,
}

fn score_pair(scores: &mut [f32], ctx: &ScoreCtx<'_>, base: usize, re: &[f64], im: &[f64]) {
    let ScoreCtx {
        haystack,
        hop,
        n,
        centre,
        floor,
        energy,
    } = *ctx;
    for ((chunk, seg_start), products) in
        scores.chunks_mut(hop).zip([base, base + hop]).zip([re, im])
    {
        let at = |idx: usize| {
            haystack
                .get(seg_start + idx)
                .map_or(0.0, |&x| f64::from(x) - centre)
        };
        let mut sum = 0.0;
        let mut squares = 0.0;
        for idx in 0..n {
            let v = at(idx);
            sum += v;
            squares += v * v;
        }
        for (i, score) in chunk.iter_mut().enumerate() {
            let variance = squares - sum * sum / n as f64;
            if variance > floor && energy > 0.0 {
                *score = (products[i] / (variance * energy).sqrt()) as f32;
            }
            let next = at(i + n);
            let old = at(i);
            sum += next - old;
            squares += next * next - old * old;
        }
    }
}

fn peak_from_scores(scores: &[f32], range: Range<usize>) -> Option<Peak> {
    let start = range.start.min(scores.len());
    let end = range.end.min(scores.len());
    if start >= end {
        return None;
    }
    let slice = &scores[start..end];
    let strongest = |keep: &(dyn Fn(usize) -> bool + Sync)| {
        slice
            .par_iter()
            .enumerate()
            .filter(|&(i, _)| keep(i))
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .map(|(i, &r)| (start + i, f64::from(r)))
    };
    let (offset, r) = strongest(&|_| true)?;
    let rel = offset - start;
    let (runner_up_offset, second) = strongest(&|i| i.abs_diff(rel) > 2).unwrap_or((offset, 0.0));
    Some(Peak {
        offset,
        r,
        runner_up: second.abs(),
        runner_up_offset,
    })
}

/// Pearson r of `template` against every full placement in `haystack`.
pub fn profile(template: &[f32], haystack: &[f32]) -> Vec<f32> {
    let n = template.len();
    if n < 2 || haystack.len() < n {
        return Vec::new();
    }
    let size = (4 * n).next_power_of_two().max(1 << 16);
    let hop = size - n + 1;
    let (kernel_re, kernel_im, energy) = kernel_fft(template, size);

    let centre = average(haystack);
    let spread = haystack
        .par_iter()
        .map(|&x| (f64::from(x) - centre).powi(2))
        .sum::<f64>()
        / haystack.len() as f64;
    // Below a millionth of the usual variance, r would only measure rounding.
    let floor = 1e-6 * spread * n as f64;
    let mut out = vec![0.0; haystack.len() - n + 1];
    // The kernel is real, so one complex transform carries two segments.
    out.par_chunks_mut(2 * hop).enumerate().for_each_init(
        || (vec![0.0; size], vec![0.0; size]),
        |(re, im), (pair, scores)| {
            let base = 2 * hop * pair;
            fill_centred(re, haystack, base, centre);
            fill_centred(im, haystack, base + hop, centre);
            fft_radix2(re, im, false);
            for i in 0..size {
                let (x, y) = (re[i], im[i]);
                re[i] = x * kernel_re[i] + y * kernel_im[i];
                im[i] = y * kernel_re[i] - x * kernel_im[i];
            }
            fft_radix2(re, im, true);
            score_pair(
                scores,
                &ScoreCtx {
                    haystack,
                    hop,
                    n,
                    centre,
                    floor,
                    energy,
                },
                base,
                re,
                im,
            );
        },
    );
    out
}

/// The strongest placement of either sign, and the best one elsewhere.
pub fn search(template: &[f32], haystack: &[f32]) -> Option<Peak> {
    let scores = profile(template, haystack);
    peak_from_scores(&scores, 0..scores.len())
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct BlockScore {
    pub blocks: usize,
    /// Blocks too uniform to correlate, such as padding.
    pub flat: usize,
    /// Blocks the reference is too short to answer for.
    pub missing: usize,
    pub median_r: f64,
    /// Median of the worst tenth of the span, so a bad stretch cannot hide.
    pub weakest_tenth_r: f64,
    pub fraction_half: f64,
}

impl BlockScore {
    fn clears(&self) -> bool {
        self.median_r >= HALF && self.fraction_half >= HALF
    }
}

enum Block {
    Scored(f64),
    Flat,
    Missing,
}

/// Scores fixed-size blocks at one placement without refitting anything.
/// `offset` is the reference index heard at tick zero. The sign is the seed's.
pub fn score(
    ticks: &[f32],
    span: Range<usize>,
    seed: &Range<usize>,
    reference: &Reference,
    offset: i64,
    sign: f64,
) -> BlockScore {
    let seeds = std::slice::from_ref(seed);
    score_outside(ticks, span, seeds, reference, offset, sign)
}

/// The same for a placement that rests on several seeds.
pub fn score_outside(
    ticks: &[f32],
    span: Range<usize>,
    seeds: &[Range<usize>],
    reference: &Reference,
    offset: i64,
    sign: f64,
) -> BlockScore {
    let width = reference.codec.width();
    let block = BLOCK_BYTES / width;
    let blocks: Vec<Block> = (span.start..span.end)
        .into_par_iter()
        .step_by(block)
        .filter_map(|start| {
            let end = start + block;
            if end > span.end || seeds.iter().any(|s| start < s.end && end > s.start) {
                return None;
            }
            let at = usize::try_from(start as i64 + offset).ok();
            let known = at.and_then(|at| {
                let raw = reference.bytes.get(at * width..(at + block) * width)?;
                Some((
                    ticks.get(start..end)?,
                    raw,
                    &reference.samples[at..at + block],
                ))
            });
            Some(match known {
                None => Block::Missing,
                Some((_, raw, _)) if byte_std(raw) <= FLAT_STD => Block::Flat,
                Some((audio, _, samples)) => {
                    Block::Scored(sign * signal::pearson_r(audio, samples))
                }
            })
        })
        .collect();
    let count = |kind: fn(&Block) -> bool| blocks.iter().filter(|b| kind(b)).count();
    let rs: Vec<f64> = blocks
        .iter()
        .filter_map(|b| match b {
            Block::Scored(r) => Some(*r),
            Block::Flat | Block::Missing => None,
        })
        .collect();
    let above = rs.iter().filter(|&&r| r >= HALF).count();
    BlockScore {
        blocks: rs.len(),
        flat: count(|b| matches!(b, Block::Flat)),
        missing: count(|b| matches!(b, Block::Missing)),
        median_r: signal::median(&rs),
        weakest_tenth_r: rs
            .chunks(rs.len().div_ceil(10).max(1))
            .map(signal::median)
            .reduce(f64::min)
            .unwrap_or(0.0),
        fraction_half: above as f64 / rs.len().max(1) as f64,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Match {
    pub offset: i64,
    pub phase: f64,
    pub seed: Peak,
    pub held_out: BlockScore,
    pub shifted: [(i64, BlockScore); 4],
    /// The next best place the seed fits, scored in the same way.
    pub elsewhere: BlockScore,
    pub reversed: BlockScore,
}

impl Match {
    pub fn passed(&self) -> bool {
        let real = self.held_out;
        // A decoy that keeps half the true score has not collapsed, and one
        // that scored nothing was never tested.
        let collapsed = |c: &BlockScore| c.blocks > 0 && c.median_r.abs() < HALF * real.median_r;
        real.clears()
            && real.missing == 0
            && real.weakest_tenth_r >= HALF * real.median_r
            && self.shifted.iter().all(|(_, s)| collapsed(s))
            && collapsed(&self.reversed)
            // Two places that both match leave the origin undecided.
            && !self.elsewhere.clears()
    }
}

/// Finds the seed without hints, then scores the rest of `span` at that placement.
pub fn verify(
    clock: &Clock,
    span: Range<usize>,
    seed: Range<usize>,
    reference: &Reference,
) -> Result<Match> {
    let short_err = || UfscError::InsufficientSamples {
        required: (seed.end as f64 * clock.step).ceil() as usize,
        actual: clock.pcm.len(),
    };
    // Eighths of a tick keep the worst timing error to a sixteenth.
    let (phase, peak) = (0..8)
        .filter_map(|i| {
            let phase = f64::from(i) / 8.0;
            let window = clock.ticks_in(seed.clone(), phase)?;
            let peak = reference.search(&window)?;
            Some((phase, peak))
        })
        .max_by(|a, b| a.1.r.abs().total_cmp(&b.1.r.abs()))
        .ok_or_else(short_err)?;
    let ticks = clock.ticks(phase);
    let place = |found: usize| found as i64 - seed.start as i64;
    let offset = place(peak.offset);
    let at = |offset: i64| {
        score(
            &ticks,
            span.clone(),
            &seed,
            reference,
            offset,
            peak.r.signum(),
        )
    };
    let backward = reference.reversed();
    // Only places with room for the whole span make a fair decoy.
    let lead = seed.start.saturating_sub(span.start);
    let tail = span.end.saturating_sub(seed.end);
    let room = lead..backward.samples.len().saturating_sub(tail).max(lead);
    let decoy = ticks
        .get(seed.clone())
        .and_then(|window| search(window, backward.samples.get(room).unwrap_or(&[])))
        .ok_or_else(short_err)?;
    Ok(Match {
        offset,
        phase,
        seed: peak,
        held_out: at(offset),
        shifted: [-2, -1, 1, 2].map(|shift| (shift, at(offset + shift))),
        elsewhere: at(place(peak.runner_up_offset)),
        reversed: score(
            &ticks,
            span.clone(),
            &seed,
            &backward,
            place(lead + decoy.offset),
            decoy.r.signum(),
        ),
    })
}

fn average(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| f64::from(x)).sum::<f64>() / xs.len() as f64
}

fn byte_std(bytes: &[u8]) -> f64 {
    let n = bytes.len() as f64;
    let mean = bytes.iter().map(|&b| f64::from(b)).sum::<f64>() / n;
    (bytes
        .iter()
        .map(|&b| (f64::from(b) - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt()
}

#[doc(hidden)]
pub mod testing {
    pub fn noise(len: usize, mut state: u64) -> Vec<u8> {
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 32) as u8
            })
            .collect()
    }

    /// Holds each sample for `step` ticks and buries it in noise.
    pub fn play(samples: &[f32], step: usize, gain: f32, seed: u64) -> Vec<f32> {
        let peak = samples.iter().fold(1.0_f32, |m, x| m.max(x.abs()));
        let hiss = noise(samples.len() * step, seed);
        samples
            .iter()
            .flat_map(|&x| std::iter::repeat_n(gain * x / peak, step))
            .zip(hiss)
            .map(|(x, h)| x + (f32::from(h) - 128.0) / 1_280.0)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{noise, play};
    use super::*;

    fn check(codec: Codec, gain: f32) -> Match {
        let bytes = noise(200_000, 7);
        let reference = Reference::new(bytes, codec);
        let start = 30_001;
        let len = 40_000;
        let pcm = play(&reference.samples[start..start + len], 9, gain, 11);
        let clock = Clock {
            pcm: &pcm,
            step: 9.0,
        };
        let found = verify(&clock, 0..len, 4_096..4_096 + SEED_BYTES, &reference).unwrap();
        assert_eq!(found.offset, start as i64);
        found
    }

    #[test]
    fn finds_planted_bytes_and_rejects_every_decoy() {
        for codec in [Codec::Uint8, Codec::Int16Le, Codec::Alaw] {
            let found = check(codec, 0.5);
            assert!(found.passed(), "{codec:?}: {found:?}");
            assert!(found.held_out.median_r > 0.8);
            assert!(found.shifted.iter().all(|(_, s)| s.fraction_half == 0.0));
            assert_eq!(found.reversed.fraction_half, 0.0);
        }
    }

    #[test]
    fn follows_inverted_playback() {
        assert!(check(Codec::Alaw, -0.5).passed());
    }

    /// Plays `heard` and checks it against `bytes`.
    fn passes(heard: &[u8], bytes: Vec<u8>) -> bool {
        let pcm = play(&Codec::Uint8.decode(heard), 9, 0.5, 11);
        let clock = Clock {
            pcm: &pcm,
            step: 9.0,
        };
        let reference = Reference::new(bytes, Codec::Uint8);
        let seed = 4_096..4_096 + SEED_BYTES;
        verify(&clock, 0..heard.len(), seed, &reference).is_ok_and(|found| found.passed())
    }

    #[test]
    fn a_file_that_covers_only_part_of_the_span_does_not_pass() {
        let bytes = noise(200_000, 7);
        let heard = &bytes[30_000..70_000];
        assert!(passes(heard, bytes.clone()));
        assert!(!passes(heard, bytes[34_096..42_800].to_vec()));
        assert!(!passes(heard, bytes[..60_000].to_vec()));
    }

    #[test]
    fn a_span_with_foreign_bytes_spliced_in_does_not_pass() {
        let bytes = noise(200_000, 7);
        let mut heard = bytes[30_000..70_000].to_vec();
        heard[27_648..].copy_from_slice(&noise(12_352, 99));
        assert!(!passes(&heard, bytes));
    }

    #[test]
    fn bytes_that_fit_in_two_places_do_not_pass() {
        let bytes = noise(100_000, 7);
        assert!(!passes(
            &bytes[30_000..70_000],
            [&bytes[..], &bytes].concat()
        ));
    }

    #[test]
    fn reversal_keeps_wide_samples_whole() {
        let forward = Reference::new(noise(1_000, 7), Codec::Int16Le);
        let expected: Vec<f32> = forward.samples.iter().rev().copied().collect();
        assert_eq!(forward.reversed().samples, expected);
    }

    #[test]
    fn unrelated_bytes_do_not_pass() {
        let other = Codec::Uint8.decode(&noise(40_000, 99));
        let pcm = play(&other, 9, 0.5, 11);
        let clock = Clock {
            pcm: &pcm,
            step: 9.0,
        };
        let reference = Reference::new(noise(200_000, 7), Codec::Uint8);
        let found = verify(&clock, 0..40_000, 0..SEED_BYTES, &reference).unwrap();
        assert!(!found.passed());
    }

    #[test]
    fn fft_profile_equals_direct_correlation() {
        let haystack = Codec::Uint8.decode(&noise(150_000, 3));
        let template = &Codec::Uint8.decode(&noise(1_000, 5));
        let fast = profile(template, &haystack);
        let indexed = SearchIndex::new(&haystack).profile(template, &haystack);
        for at in [0, 1, 49_151, 49_152, 64_536, 64_537, 131_073, 149_000] {
            let direct = signal::pearson_r(template, &haystack[at..at + 1_000]);
            assert!((f64::from(fast[at]) - direct).abs() < 1e-5, "at {at}");
            assert!(
                (f64::from(indexed[at]) - direct).abs() < 1e-5,
                "indexed at {at}"
            );
        }
    }

    #[test]
    fn alaw_matches_g711_code_points() {
        let codes = [0xd5, 0x55, 0xaa, 0x2a, 0x80, 0x00];
        let expected = [8.0, -8.0, 32_256.0, -32_256.0, 5_504.0, -5_504.0];
        assert_eq!(Codec::Alaw.decode(&codes), expected);
    }
}
