//! Finds programs played as sound, one byte per sample, at an unknown speed.

use super::correlate::{self, BlockScore, Clock, Codec, Reference, SearchIndex};
use super::pe::Icon;
use super::HALF;
use crate::signal::{dot, mean, pearson_r, sample_linear};
use rayon::prelude::*;
use serde::Serialize;
use std::ops::Range;

const COARSE: usize = 512;
/// Three seeds of this length hold 48 KB of a program heard byte by byte.
const SEED: usize = 16_384;
/// Enough of a seed to single out one place in a file of millions of bytes.
const LONG: usize = 4_096;
/// Where seeds are tried, as shares of the recording, until three agree.
const STARTS: [f64; 7] = [0.5, 0.25, 0.75, 0.375, 0.625, 0.125, 0.875];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Playback {
    pub codec: Codec,
    pub backward: bool,
}

impl Playback {
    pub const ALL: [Self; 4] = [
        Self::new(Codec::Uint8, true),
        Self::new(Codec::Uint8, false),
        Self::new(Codec::Int16Le, true),
        Self::new(Codec::Int16Le, false),
    ];

    const fn new(codec: Codec, backward: bool) -> Self {
        Self { codec, backward }
    }

    /// The file in the order it is heard. Samples turn round, not their bytes.
    fn stream(self, bytes: &[u8]) -> Vec<u8> {
        let samples = bytes.chunks_exact(self.codec.width());
        if self.backward {
            samples.rev().flatten().copied().collect()
        } else {
            samples.flatten().copied().collect()
        }
    }
}

/// What one stretch of sound says when every speed and format is open.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Scan {
    pub playback: Playback,
    pub start_s: f64,
    pub samples_per_second: f64,
    /// Match that picked the speed, and the best at any other speed or format.
    pub r: f64,
    pub elsewhere_r: f64,
}

/// One stretch of sound, placed by a search through the whole file.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Seed {
    pub start_s: f64,
    pub samples_per_second: f64,
    /// Where in the stream the seed starts, in samples.
    pub place: f64,
    pub r: f64,
    /// The next best place in the file.
    pub second_place: f64,
    pub second_r: f64,
}

/// Differences ignore slow drift and give sharp, well-timed peaks.
fn steps(xs: &[f32]) -> Vec<f32> {
    xs.windows(2).map(|w| w[1] - w[0]).collect()
}

fn heard(pcm: &[f32], origin: f64, step: f64, len: usize) -> Vec<f32> {
    let ticks: Vec<f32> = (0..=len)
        .map(|k| sample_linear(pcm, origin + k as f64 * step) as f32)
        .collect();
    steps(&ticks)
}

fn stronger(a: f64, b: f64) -> std::cmp::Ordering {
    a.abs().total_cmp(&b.abs())
}

/// Speed and timing of a match whose place in the file is already known.
#[derive(Clone, Copy)]
struct Timing {
    rate: f64,
    shift: f64,
    r: f64,
}

/// A recording and its sample rate.
#[derive(Clone, Copy)]
pub struct Tape<'a> {
    pub pcm: &'a [f32],
    pub hz: f64,
}

/// Searches every speed in `range`, every format and both directions.
fn scan(
    tape: Tape,
    streams: &[(Vec<f32>, SearchIndex)],
    start: f64,
    range: &Range<f64>,
) -> Option<Scan> {
    // Neighbouring speeds drift one sample apart over the short stretch.
    let ratio = 1.0 + 1.0 / COARSE as f64;
    let count = ((range.end / range.start).ln() / ratio.ln()).ceil() as i32;
    let mut peaks: Vec<(usize, Timing, usize)> = Vec::new();
    // Each search already uses every core, so they run one at a time.
    for (which, (stream, index)) in streams.iter().enumerate() {
        for i in 0..count {
            let rate = range.start * ratio.powi(i);
            for shift in [0.0, HALF] {
                let step = tape.hz / rate;
                let short = heard(tape.pcm, start + shift * step, step, COARSE);
                let peak = index.search(&short, stream)?;
                let r = peak.r;
                peaks.push((which, Timing { rate, shift, r }, peak.offset));
            }
        }
    }
    let (which, coarse, offset) = *peaks.iter().max_by(|a, b| stronger(a.1.r, b.1.r))?;
    // Two steps either side leave the peak's own shoulders behind.
    let far = 2.5 * (ratio - 1.0);
    let elsewhere_r = peaks
        .iter()
        .filter(|p| p.0 != which || (p.1.rate / coarse.rate - 1.0).abs() > far)
        .map(|p| p.1.r.abs())
        .fold(0.0, f64::max);
    let fine = sharpen(tape, start, streams[which].0.get(offset..)?, coarse, COARSE);
    Some(Scan {
        playback: Playback::ALL[which],
        start_s: start / tape.hz,
        samples_per_second: fine.rate,
        r: coarse.r,
        elsewhere_r,
    })
}

/// Places one seed anywhere in the file, then refits its own speed.
fn settle(tape: Tape, stream: &[f32], index: &SearchIndex, start: f64, rate: f64) -> Option<Seed> {
    let step = tape.hz / rate;
    let (shift, peak) = [0.0, 0.25, 0.5, 0.75]
        .into_iter()
        .filter_map(|shift| {
            let long = heard(tape.pcm, start + shift * step, step, LONG);
            Some((shift, index.search(&long, stream)?))
        })
        .max_by(|a, b| stronger(a.1.r, b.1.r))?;
    let coarse = Timing {
        rate,
        shift,
        r: peak.r,
    };
    let fine = sharpen(tape, start, stream.get(peak.offset..)?, coarse, LONG);
    Some(Seed {
        start_s: start / tape.hz,
        samples_per_second: fine.rate,
        place: peak.offset as f64 - fine.shift,
        r: fine.r,
        second_place: peak.runner_up_offset as f64 - fine.shift,
        second_r: peak.runner_up,
    })
}

/// Doubles the seed while refitting speed and timing, never the place.
fn sharpen(tape: Tape, start: f64, stream: &[f32], coarse: Timing, shortest: usize) -> Timing {
    let mut best = coarse;
    let mut len = shortest;
    while len <= SEED {
        for unit in [1.0 / 16.0, 1.0 / 128.0] {
            let centre = best;
            let grid: Vec<(i32, i32)> = (-8..=8)
                .flat_map(|a| (-16..=16).map(move |b| (a, b)))
                .collect();
            let fits: Vec<Timing> = grid
                .into_par_iter()
                .filter_map(|(a, b)| {
                    let rate = centre.rate * (1.0 + f64::from(a) * unit / len as f64);
                    let shift = centre.shift + f64::from(b) * unit;
                    let step = tape.hz / rate;
                    let audio = heard(tape.pcm, start + shift * step, step, len);
                    let r = pearson_r(&audio, stream.get(..len)?);
                    Some(Timing { rate, shift, r })
                })
                .collect();
            let top = fits.iter().map(|t| t.r.abs()).fold(0.0, f64::max);
            // Samples held flat fit equally well over a range of timings, and
            // the middle of that range is the true one.
            let ties: Vec<&Timing> = fits.iter().filter(|t| top - t.r.abs() < 1e-9).collect();
            let of = |f: fn(&Timing) -> f64| mean(&ties.iter().map(|t| f(t)).collect::<Vec<_>>());
            if !ties.is_empty() {
                best = Timing {
                    rate: of(|t| t.rate),
                    shift: of(|t| t.shift),
                    r: of(|t| t.r),
                };
            }
        }
        len *= 2;
    }
    best
}

/// Where a program lies in the recording, with nothing left to adjust.
#[derive(Clone, Debug, Serialize)]
pub struct Lock {
    pub playback: Playback,
    pub samples_per_second: f64,
    /// Stream sample heard at time zero. It can lie before the file starts.
    pub place: f64,
    /// Largest distance of an agreeing seed from the common line, in samples.
    pub spread: f64,
    pub inverted: bool,
    pub scan: Scan,
    pub agreeing: Vec<Seed>,
    pub disagreeing: usize,
}

/// Minimum single-seed correlation so noise windows outside a program's span
/// cannot join an agreeing clique and skew the linear clock fit.
const MIN_SEED_R: f64 = 0.25;

/// Two seeds agree when the speed between them is the speed inside them.
fn agree(a: &Seed, b: &Seed) -> bool {
    // A seed settles its speed to about a quarter of a sample over its length.
    let tolerance = 0.25 / SEED as f64;
    let between = (b.place - a.place) / (b.start_s - a.start_s);
    a.r.abs() >= MIN_SEED_R
        && b.r.abs() >= MIN_SEED_R
        && a.r.signum() == b.r.signum()
        && [a, b]
            .iter()
            .all(|s| (between / s.samples_per_second - 1.0).abs() <= tolerance)
}

/// The widest-span agreeing triple of strong seeds (`r.abs() >= MIN_SEED_R`).
/// Keeping exactly `AGREEING` seeds leaves the rest of the recording held out
/// while maximizing the lever arm for the linear clock fit.
fn agreeing(seeds: &[Seed]) -> Option<Vec<Seed>> {
    let strong: Vec<Seed> = seeds
        .iter()
        .copied()
        .filter(|s| s.r.abs() >= MIN_SEED_R)
        .collect();
    let mut best: Option<(f64, f64, Vec<Seed>)> = None;
    for i in 0..strong.len() {
        for j in (i + 1)..strong.len() {
            if !agree(&strong[i], &strong[j]) {
                continue;
            }
            for k in (j + 1)..strong.len() {
                if !agree(&strong[i], &strong[k]) || !agree(&strong[j], &strong[k]) {
                    continue;
                }
                let triple = vec![strong[i], strong[j], strong[k]];
                let t_min = triple
                    .iter()
                    .map(|s| s.start_s)
                    .fold(f64::INFINITY, f64::min);
                let t_max = triple
                    .iter()
                    .map(|s| s.start_s)
                    .fold(f64::NEG_INFINITY, f64::max);
                let span = t_max - t_min;
                let strength: f64 = triple.iter().map(|s| s.r.abs()).sum();
                let better = best.as_ref().is_none_or(|(best_span, best_strength, _)| {
                    (span - *best_span).abs() > 1e-6 && span > *best_span
                        || (span - *best_span).abs() <= 1e-6 && strength > *best_strength
                });
                if better {
                    best = Some((span, strength, triple));
                }
            }
        }
    }
    best.map(|(_, _, group)| group)
}

/// Finds speed, format, direction and place without being told any of them.
/// One short stretch picks the speed out of `range`, in samples a second. Then
/// seeds across the recording each search the whole file, and three must agree.
/// On failure it returns what every scan saw.
pub fn lock(tape: Tape, bytes: &[u8], range: Range<f64>) -> std::result::Result<Lock, Vec<Scan>> {
    let streams = Playback::ALL.map(|p| {
        let diff = steps(&p.codec.decode(&p.stream(bytes)));
        let index = SearchIndex::new(&diff);
        (diff, index)
    });
    let starts = STARTS.map(|share| (share * tape.pcm.len() as f64).floor());
    let mut scans = Vec::new();
    for start in starts {
        let Some(scan) = scan(tape, &streams, start, &range) else {
            continue;
        };
        scans.push(scan);
        let Some(which) = Playback::ALL.iter().position(|p| *p == scan.playback) else {
            continue;
        };
        let (stream, index) = &streams[which];
        let seeds: Vec<Seed> = starts
            .iter()
            .filter_map(|&start| settle(tape, stream, index, start, scan.samples_per_second))
            .collect();
        if let Some(group) = agreeing(&seeds) {
            let disagreeing = seeds
                .iter()
                .filter(|s| !group.iter().any(|g| g.start_s == s.start_s || agree(g, s)))
                .count();
            return Ok(line(scan, group, disagreeing));
        }
    }
    Err(scans)
}

/// The straight line of file place against time through the agreeing seeds.
fn line(scan: Scan, agreeing: Vec<Seed>, disagreeing: usize) -> Lock {
    let of = |f: fn(&Seed) -> f64| agreeing.iter().map(f).collect::<Vec<_>>();
    let (times, places) = (of(|s| s.start_s), of(|s| s.place));
    let (time, place) = (mean(&times), mean(&places));
    let centred: Vec<f64> = times.iter().map(|t| t - time).collect();
    let rate = dot(&centred, &places) / dot(&centred, &centred);
    let origin = place - rate * time;
    let spread = times
        .iter()
        .zip(&places)
        .map(|(t, p)| (p - origin - rate * t).abs())
        .fold(0.0, f64::max);
    Lock {
        playback: scan.playback,
        samples_per_second: rate,
        place: origin,
        spread,
        inverted: agreeing[0].r < 0.0,
        scan,
        agreeing,
        disagreeing,
    }
}

/// A program pinned to the recording.
pub struct Placed {
    pub lock: Lock,
    step: f64,
    phase: f64,
    offset: i64,
    file_len: usize,
    seeds: Vec<Range<usize>>,
    reference: Reference,
}

/// Best shift within two samples at the start, middle and end.
pub type Drift = [i64; 3];

impl Placed {
    pub fn new(lock: Lock, hz: f64, bytes: &[u8]) -> Self {
        let stream = lock.playback.stream(bytes);
        let offset = lock.place.ceil();
        let phase = offset - lock.place;
        let seeds = lock
            .agreeing
            .iter()
            .map(|s| (s.start_s * lock.samples_per_second - phase).max(0.0) as usize)
            .map(|start| start..start + SEED + 1)
            .collect();
        Self {
            step: hz / lock.samples_per_second,
            phase,
            offset: offset as i64,
            file_len: bytes.len(),
            seeds,
            reference: Reference::new(stream, lock.playback.codec),
            lock,
        }
    }

    /// The byte heard at time zero. It can lie past the end of the file.
    pub fn first_byte(&self) -> f64 {
        let at = self.lock.place * self.lock.playback.codec.width() as f64;
        if self.lock.playback.backward {
            self.file_len as f64 - 1.0 - at
        } else {
            at
        }
    }

    /// The ticks of the recording in which these bytes of the file are heard.
    pub fn span(&self, bytes: Range<usize>) -> Range<usize> {
        let stream = if self.lock.playback.backward {
            self.file_len - bytes.end..self.file_len - bytes.start
        } else {
            bytes
        };
        let tick = |at: usize| {
            let at = (at / self.lock.playback.codec.width()) as i64 - self.offset;
            usize::try_from(at).unwrap_or(0)
        };
        tick(stream.start)..tick(stream.end)
    }

    pub fn seconds(&self, tick: usize, hz: f64) -> f64 {
        self.moment(tick) / hz
    }

    fn moment(&self, tick: usize) -> f64 {
        (tick as f64 + self.phase) * self.step
    }

    /// The tick of this program that sounds with `tick` of another one.
    pub fn same_time(&self, other: &Self, tick: usize) -> usize {
        (other.moment(tick) / self.step - self.phase).max(0.0) as usize
    }

    pub fn ticks(&self, pcm: &[f32]) -> Vec<f32> {
        Clock {
            pcm,
            step: self.step,
        }
        .ticks(self.phase)
    }

    fn sign(&self) -> f64 {
        if self.lock.inverted {
            -1.0
        } else {
            1.0
        }
    }

    pub fn score(&self, ticks: &[f32], span: &Range<usize>, shift: i64) -> BlockScore {
        correlate::score_outside(
            ticks,
            span.clone(),
            &self.seeds,
            &self.reference,
            self.offset + shift,
            self.sign(),
        )
    }

    pub fn drift(&self, ticks: &[f32], span: &Range<usize>) -> Drift {
        let third = span.end.min(ticks.len()).saturating_sub(span.start) / 3;
        [0, 1, 2].map(|part| {
            let start = span.start + part * third;
            let r = |shift| self.score(ticks, &(start..start + third), shift).median_r;
            (-2..=2).max_by(|&a, &b| r(a).total_cmp(&r(b))).unwrap_or(0)
        })
    }

    /// The best this file does at the next best place of any seed. If it fits
    /// there too, the place is not settled.
    pub fn elsewhere(&self, ticks: &[f32], span: &Range<usize>) -> BlockScore {
        self.lock
            .agreeing
            .iter()
            .map(|seed| {
                let origin = seed.second_place - self.lock.samples_per_second * seed.start_s;
                let moved = (origin + self.phase).round() as i64 - self.offset;
                self.score(ticks, span, moved)
            })
            .max_by(|a, b| a.median_r.total_cmp(&b.median_r))
            .unwrap_or_default()
    }

    /// The best held-out score another file reaches at this speed. It may use
    /// whichever place suits it best, which only makes it harder to beat.
    pub fn rival(&self, ticks: &[f32], span: &Range<usize>, bytes: &[u8]) -> BlockScore {
        self.search(ticks, span, self.lock.playback, bytes)
    }

    /// The same for this program played in the other direction.
    pub fn turned(&self, ticks: &[f32], span: &Range<usize>, bytes: &[u8]) -> BlockScore {
        let playback = Playback {
            backward: !self.lock.playback.backward,
            ..self.lock.playback
        };
        self.search(ticks, span, playback, bytes)
    }

    /// Only places where the file covers at least half of the span count, so a
    /// few lucky blocks cannot stand for a whole decoy.
    fn search(
        &self,
        ticks: &[f32],
        span: &Range<usize>,
        playback: Playback,
        bytes: &[u8],
    ) -> BlockScore {
        let stream = playback.stream(bytes);
        let reference = Reference::new(stream, playback.codec);
        let haystack = steps(reference.samples());
        let index = SearchIndex::new(&haystack);
        let end = span.end.min(ticks.len());
        let quarter = end.saturating_sub(span.start) / 4;
        (1..4)
            .filter_map(|part| {
                let start = span.start + part * quarter;
                let own_span = start..start + correlate::SEED_BYTES;
                let own = steps(ticks.get(own_span.clone())?);
                let first = (start - span.start).saturating_sub(2 * quarter);
                let after = end.checked_sub(own_span.end)?.saturating_sub(2 * quarter);
                let room = first..haystack.len().checked_sub(after)?;
                let peak = index.search_in(&own, &haystack, room)?;
                let offset = (first + peak.offset) as i64 - start as i64;
                Some(correlate::score_outside(
                    ticks,
                    span.clone(),
                    std::slice::from_ref(&own_span),
                    &reference,
                    offset,
                    peak.r.signum(),
                ))
            })
            .filter(|s: &BlockScore| s.missing <= s.blocks + s.flat)
            .max_by(|a, b| a.median_r.total_cmp(&b.median_r))
            .unwrap_or_default()
    }

    /// The program's own waveform at a moment given in recording samples.
    fn at(&self, t: f64) -> f64 {
        let samples = self.reference.samples();
        let i = t / self.step + self.lock.place;
        if i < 0.0 || i > samples.len() as f64 {
            return 0.0;
        }
        sample_linear(samples, i)
    }

    /// The recording without this program, whose gain is fitted on `train`.
    pub fn remove_from(&self, pcm: &[f32], train: &Range<usize>) -> Vec<f32> {
        let ticks = self.ticks(pcm);
        let train = train.start..train.end.min(ticks.len());
        let y: Vec<f64> = train.clone().map(|i| f64::from(ticks[i])).collect();
        let own: Vec<f64> = train.map(|i| self.at(self.moment(i))).collect();
        let [gain, _, _] = fit(&y, &own, &vec![0.0; y.len()]);
        self.subtract(pcm, gain)
    }

    fn subtract(&self, pcm: &[f32], gain: f64) -> Vec<f32> {
        pcm.par_iter()
            .enumerate()
            .map(|(i, &x)| (f64::from(x) - gain * self.at(i as f64)) as f32)
            .collect()
    }

    /// How well each stored icon follows the sound where it should be heard,
    /// and the best it does when moved by up to `reach` samples.
    pub fn icons(&self, ticks: &[f32], icons: &[Icon], reach: usize) -> Vec<Slot> {
        icons
            .iter()
            .filter_map(|icon| {
                let span = self.span(icon.bytes.clone());
                let audio = ticks.get(span.clone())?;
                let start = usize::try_from(span.start as i64 + self.offset).ok()?;
                let own = self.reference.samples().get(start..start + span.len())?;
                let from = span.start.saturating_sub(reach);
                let moved = correlate::search(own, ticks.get(from..span.end + reach)?)?;
                Some(Slot {
                    icon: icon.clone(),
                    r: self.sign() * pearson_r(audio, own),
                    moved_r: self.sign() * moved.r,
                    moved_by: moved.offset as i64 - (span.start - from) as i64,
                })
            })
            .collect()
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Slot {
    pub icon: Icon,
    pub r: f64,
    pub moved_r: f64,
    pub moved_by: i64,
}

/// Least-squares gains for two programs, then the constant.
fn fit(heard: &[f64], first: &[f64], second: &[f64]) -> [f64; 3] {
    let centred = |xs: &[f64]| {
        let m = mean(xs);
        (m, xs.iter().map(|x| x - m).collect::<Vec<_>>())
    };
    let ((my, y), (ma, a), (mb, b)) = (centred(heard), centred(first), centred(second));
    let (aa, ab, bb) = (dot(&a, &a), dot(&a, &b), dot(&b, &b));
    let (ay, by) = (dot(&a, &y), dot(&b, &y));
    let spread = aa * bb - ab * ab;
    // A flat waveform explains nothing, so the other one is fitted alone.
    let (p, q) = if spread > 1e-9 * aa * bb {
        ((ay * bb - by * ab) / spread, (by * aa - ay * ab) / spread)
    } else if aa > 0.0 {
        (ay / aa, 0.0)
    } else if bb > 0.0 {
        (0.0, by / bb)
    } else {
        (0.0, 0.0)
    };
    [p, q, my - p * ma - q * mb]
}

/// How much of the held-out sound two programs explain, alone and together.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Overlap {
    pub seconds: f64,
    pub first_r2: f64,
    pub second_r2: f64,
    pub both_r2: f64,
    /// Block scores of each program before and after the other is taken out.
    pub first_before: BlockScore,
    pub first_after: BlockScore,
    pub second_before: BlockScore,
    pub second_after: BlockScore,
}

/// Fits both programs on the first half of `span` and judges the second half.
/// `span` counts ticks of the first program.
pub fn overlap(
    pcm: &[f32],
    hz: f64,
    first: &Placed,
    second: &Placed,
    span: Range<usize>,
) -> Overlap {
    let ticks = first.ticks(pcm);
    let end = span.end.min(ticks.len());
    let start = span.start.min(end);
    let half = (end - start) / 2;
    let y: Vec<f64> = ticks[start..end].iter().map(|&x| f64::from(x)).collect();
    let of = |program: &Placed| -> Vec<f64> {
        (start..end)
            .into_par_iter()
            .map(|i| program.at(first.moment(i)))
            .collect()
    };
    let (a, b) = (of(first), of(second));
    let flat = vec![0.0; y.len()];
    let gains = |a: &[f64], b: &[f64]| fit(&y[..half], &a[..half], &b[..half]);
    let explained = |a: &[f64], b: &[f64]| {
        let [p, q, c] = gains(a, b);
        let mu = mean(&y[half..]);
        let (mut left, mut total) = (0.0, 0.0);
        for i in half..y.len() {
            left += (y[i] - p * a[i] - q * b[i] - c).powi(2);
            total += (y[i] - mu).powi(2);
        }
        if total > 0.0 {
            1.0 - left / total
        } else {
            0.0
        }
    };
    let [p, q, _] = gains(&a, &b);
    let late = start + half..end;
    let own_late = second.same_time(first, late.start)..second.same_time(first, late.end);
    let of_second = |pcm: &[f32]| second.score(&second.ticks(pcm), &own_late, 0);
    Overlap {
        seconds: (end - start) as f64 * first.step / hz,
        first_r2: explained(&a, &flat),
        second_r2: explained(&flat, &b),
        both_r2: explained(&a, &b),
        first_before: first.score(&ticks, &late, 0),
        first_after: first.score(&first.ticks(&second.subtract(pcm, q)), &late, 0),
        second_before: of_second(pcm),
        second_after: of_second(&first.subtract(pcm, p)),
    }
}

#[cfg(test)]
mod tests {
    use super::super::correlate::testing::noise;
    use super::super::pe;
    use super::*;

    const HZ: f64 = 6_000.0;
    const SPEEDS: Range<f64> = 1_460.0..1_505.0;

    /// A quiet recording to which backward programs can be added.
    struct Reel(Vec<f32>);

    impl Reel {
        fn tape(&self) -> Tape<'_> {
            Tape {
                pcm: &self.0,
                hz: HZ,
            }
        }

        fn new(seconds: usize) -> Self {
            let hiss = noise(seconds * HZ as usize, 11);
            Self(
                hiss.iter()
                    .map(|&h| (f32::from(h) - 128.0) / 16.0)
                    .collect(),
            )
        }

        /// Plays `bytes` backward so that `first` is heard at time zero.
        fn play(mut self, bytes: &[u8], rate: f64, first: f64) -> Self {
            for (i, x) in self.0.iter_mut().enumerate() {
                let at = first - i as f64 * rate / HZ;
                if at >= 0.0 && at < bytes.len() as f64 {
                    let level: Vec<f64> = bytes[at as usize..]
                        .iter()
                        .take(2)
                        .map(|&b| f64::from(b) - 128.0)
                        .collect();
                    *x += sample_linear(&level, at.fract()) as f32;
                }
            }
            self
        }
    }

    fn placed(tape: &Reel, bytes: &[u8]) -> Placed {
        Placed::new(lock(tape.tape(), bytes, SPEEDS).unwrap(), HZ, bytes)
    }

    #[test]
    fn finds_a_backward_program_and_rejects_its_decoys() {
        let bytes = noise(150_000, 7);
        let tape = Reel::new(80).play(&bytes, 1_467.99, 140_000.25);
        let found = placed(&tape, &bytes);
        assert_eq!(found.lock.playback, Playback::ALL[0]);
        assert!((found.lock.samples_per_second - 1_467.99).abs() < 0.001);
        assert!((found.first_byte() - 140_000.25).abs() < 0.1);

        let ticks = found.ticks(&tape.0);
        let all = 0..ticks.len();
        assert!(found.score(&ticks, &all, 0).median_r > 0.8);
        assert_eq!(found.drift(&ticks, &all), [0; 3]);
        for decoy in [
            found.score(&ticks, &all, -1),
            found.score(&ticks, &all, 1),
            found.elsewhere(&ticks, &all),
            found.turned(&ticks, &all, &bytes),
            found.rival(&ticks, &all, &noise(150_000, 99)),
        ] {
            assert!(decoy.blocks > 0 && decoy.median_r.abs() < 0.1, "{decoy:?}");
        }
    }

    #[test]
    fn an_unrelated_program_never_settles() {
        let tape = Reel::new(80).play(&noise(150_000, 7), 1_500.0, 140_000.0);
        assert!(lock(tape.tape(), &noise(30_000, 99), SPEEDS).is_err());
    }

    #[test]
    fn a_program_that_fits_in_two_places_is_not_settled() {
        let half = noise(75_000, 7);
        let bytes = [&half[..], &half].concat();
        let tape = Reel::new(40).play(&bytes, 1_500.0, 70_000.0);
        let found = placed(&tape, &bytes);
        let ticks = found.ticks(&tape.0);
        assert!(found.elsewhere(&ticks, &(0..45_000)).median_r > 0.8);
    }

    #[test]
    fn separates_two_programs_played_at_once() {
        let (loud, quiet) = (noise(150_000, 7), noise(140_000, 5));
        let tape = Reel::new(80)
            .play(&loud, 1_500.0, 140_000.0)
            .play(&quiet, 1_467.99, 130_000.0);
        let first = placed(&tape, &loud);
        let train = 0..first.ticks(&tape.0).len() / 2;
        let rest = Reel(first.remove_from(&tape.0, &train));
        let second = placed(&rest, &quiet);
        assert!((second.first_byte() - 130_000.0).abs() < 0.1);

        let both = overlap(&tape.0, HZ, &first, &second, 0..2 * train.end);
        assert!(both.both_r2 > both.first_r2.max(both.second_r2) + 0.3);
        assert!(both.first_after.median_r > both.first_before.median_r + 0.1);
        assert!(both.second_after.median_r > both.second_before.median_r + 0.1);
    }

    #[test]
    fn shows_which_icons_were_replaced() {
        let icon = |seed| (32, noise(4_000, seed));
        let stock = pe::testing::program(noise(150_000, 7), 0x1_a000, &[icon(1), icon(2)]);
        let changed = pe::testing::program(noise(150_000, 7), 0x1_a000, &[icon(1), icon(3)]);
        let tape = Reel::new(80).play(&changed, 1_500.0, 140_000.0);
        let found = placed(&tape, &stock);
        let icons = pe::resources(&stock).unwrap().icons;
        let slots = found.icons(&found.ticks(&tape.0), &icons, 500);
        assert!(slots[0].r > 0.8 && slots[0].moved_by == 0);
        assert!(slots[1].r.abs() < 0.2 && slots[1].moved_r.abs() < 0.2);
    }

    #[test]
    fn sixteen_bit_samples_turn_round_without_swapping_their_bytes() {
        let backward = Playback::new(Codec::Int16Le, true);
        assert_eq!(backward.stream(&[1, 2, 3, 4, 5]), [3, 4, 1, 2]);
    }

    #[test]
    fn noise_seed_cannot_join_agreeing_clique() {
        let strong = |start_s: f64, place: f64| Seed {
            start_s,
            samples_per_second: 1_500.0,
            place,
            r: 0.70,
            second_place: 0.0,
            second_r: 0.10,
        };
        let noise_seed = Seed {
            start_s: 100.0,
            samples_per_second: 1_500.0,
            place: 150_000.5,
            r: 0.16,
            second_place: 200_000.0,
            second_r: 0.15,
        };
        let seeds = [
            noise_seed,
            strong(400.0, 600_000.0),
            strong(600.0, 900_000.0),
            strong(800.0, 1_200_000.0),
            strong(1_000.0, 1_500_000.0),
        ];
        let clique = agreeing(&seeds).unwrap();
        assert_eq!(clique.len(), 3);
        assert!(clique.iter().all(|s| s.r >= MIN_SEED_R));
        let min_t = clique
            .iter()
            .map(|s| s.start_s)
            .fold(f64::INFINITY, f64::min);
        let max_t = clique
            .iter()
            .map(|s| s.start_s)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!((max_t - min_t - 600.0).abs() < 1e-9);
    }
}
