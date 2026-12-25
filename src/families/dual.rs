use crate::error::{Result, UfscError};
use crate::signal::{autocorrelation_fft, downsample_box, mean, median, pearson_r, sample_linear};
use crate::transforms::byte_to_printable;
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::TAU;

pub const RATE: u32 = 1_000;
const DECIMATE: usize = 5;
const WORK_RATE: f64 = RATE as f64 / DECIMATE as f64;
// Slowing the sound left a ripple from about 42 Hz up. A Hann window this
// long has its first null at 40 Hz and keeps the letters, all under 9 Hz.
const SMOOTH: usize = 50;
// Unsigned 8-bit sound rests at 128.
const SILENCE: f64 = 128.0;
const PRINTABLE: std::ops::RangeInclusive<i32> = 32..=126;
const BINS: usize = 240;
const HARMONICS: usize = 16;
const PHASES: usize = 120;
const SHUFFLES: usize = 100;
// Coarse fits kept for the finer rotation search.
const FINALISTS: usize = 32;
/// If none of these does as well, chance is under about 3 in 10,000 (95% bound).
pub const RANDOM_LISTS: usize = 10_000;

#[derive(Serialize)]
pub struct Reading {
    pub text: String,
    pub code_size: f64,
    /// Root mean square miss from whole codes, in codes.
    pub misfit: f64,
    /// The low level between words in the fast loop, on this scale. The blur
    /// leaves it uncertain by about a code. A space is 32.
    pub gap_code: f64,
}

/// The same levels moved along the alphabet or run backward. The held levels
/// fit these exactly as well as the reading given.
#[derive(Serialize)]
pub struct EqualFit {
    pub text: String,
    pub silence_needed: i32,
    pub gap_code: f64,
}

#[derive(Serialize)]
pub struct Dual {
    /// The letters assume silence is code 128. The spaces are assumed too.
    pub decoded_text: String,
    pub assumptions: Vec<String>,
    pub held_text: String,
    pub held_letters: usize,
    pub different_letters: usize,
    /// One level per held letter, in order.
    pub levels: Vec<f64>,
    /// How far the level moves for one letter code.
    pub code_size: f64,
    pub misfit: f64,
    pub gap_code: f64,
    /// Every code size that beats the median random list, with silence at 128.
    pub readings: Vec<Reading>,
    /// Other readings in capitals that only a different silence would allow.
    pub equal_fits: Vec<EqualFit>,
    pub random_lists: usize,
    pub random_lists_as_good: usize,
    pub random_best_misfit: f64,
    pub random_median_misfit: f64,
    pub block_period_s: f64,
    pub blocks_averaged: usize,
    pub block_r: f64,
    /// For information. The period was picked for the highest `block_r`.
    pub shifted_block_r: f64,
    pub loop_s: f64,
    pub characters_per_loop: usize,
    pub characters_per_block: f64,
    /// How far the held letters are from lasting whole characters.
    pub held_length_miss: f64,
    /// The same with any other number of characters in the loop.
    pub other_count_length_miss: f64,
    pub loops_measured: f64,
    /// `loops_measured` rounded. The blur hides the ends of the loop.
    pub loops_rounded: usize,
    pub r_squared: f64,
    pub other_spacing_r_squared: f64,
    /// Best after trading any two unlike letters.
    pub swapped_r_squared: f64,
    pub shuffled_r_squared: f64,
    pub reversed_r_squared: f64,
}

impl Dual {
    /// The held levels must sit on whole codes better than every random list.
    /// Their order must fit the loop better than any other spacing, any swap of
    /// two letters, 100 shuffles and the reverse, each with every spacing tried.
    /// Held letters must last whole characters on the loop's own clock.
    /// None of this tells the reading from its `equal_fits`.
    pub fn holds(&self) -> bool {
        self.random_lists_as_good == 0
            && self.r_squared > 0.99
            && self.r_squared > self.best_rival().1
            && self.held_length_miss < self.other_count_length_miss
    }

    /// The closest rival fit to the loop, by name.
    pub fn best_rival(&self) -> (&'static str, f64) {
        [
            ("two letters swapped", self.swapped_r_squared),
            ("letters shuffled", self.shuffled_r_squared),
            ("letters reversed", self.reversed_r_squared),
        ]
        .into_iter()
        .fold(("other gaps", self.other_spacing_r_squared), |a, b| {
            if b.1 > a.1 {
                b
            } else {
                a
            }
        })
    }
}

fn fail(detail: &str) -> UfscError {
    UfscError::Calibration(detail.to_owned())
}

fn smooth(samples: &[f64]) -> Vec<f64> {
    let window: Vec<f64> = (0..SMOOTH)
        .map(|i| 1.0 - (TAU * (i as f64 + 0.5) / SMOOTH as f64).cos())
        .collect();
    let total: f64 = window.iter().sum();
    samples
        .par_windows(SMOOTH)
        .step_by(DECIMATE)
        .map(|w| w.iter().zip(&window).map(|(x, y)| x * y).sum::<f64>() / total)
        .collect()
}

fn spread(xs: &[f64]) -> f64 {
    let mu = mean(xs);
    (xs.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / xs.len().max(1) as f64).sqrt()
}

fn runs(flags: &[bool]) -> Vec<(usize, usize)> {
    let mut start = 0;
    flags
        .chunk_by(|a, b| a == b)
        .filter_map(|chunk| {
            let span = (start, start + chunk.len());
            start = span.1;
            chunk[0].then_some(span)
        })
        .collect()
}

struct Quiet {
    sections: Vec<(usize, usize)>,
    threshold: f64,
}

const WINDOW: usize = 20;

// A held letter is flat for a second or more, while the loop never rests.
// Taking the median over a second hides the jumps between held letters.
fn quiet_sections(x: &[f64]) -> Quiet {
    let spreads: Vec<f64> = x.chunks_exact(WINDOW).map(spread).collect();
    let reach = WORK_RATE as usize / WINDOW / 2;
    let typical: Vec<f64> = (0..spreads.len())
        .map(|i| median(&spreads[i.saturating_sub(reach)..(i + reach).min(spreads.len())]))
        .collect();
    let mut sorted = typical.clone();
    sorted.sort_by(f64::total_cmp);
    let tenth = sorted.len() / 10;
    let threshold = (sorted[tenth] * sorted[sorted.len() - 1 - tenth]).sqrt();
    let flags: Vec<bool> = typical.iter().map(|&s| s < threshold).collect();
    let sections = runs(&flags)
        .into_iter()
        .map(|(a, b)| (a * WINDOW, b * WINDOW))
        .collect();
    Quiet {
        sections,
        threshold,
    }
}

fn slice_at(x: &[f64], start: f64, len: usize) -> Vec<f64> {
    (0..len)
        .map(|i| sample_linear(x, start + i as f64))
        .collect()
}

fn best_lag(x: &[f64], start: usize, len: usize, lags: &[f64]) -> f64 {
    let block = &x[start..start + len];
    if len < 2 {
        return 0.0;
    }
    let ma = mean(block);
    let va: f64 = block.iter().map(|&a| (a - ma).powi(2)).sum();
    let inv_n = 1.0 / len as f64;
    lags.par_iter()
        .map(|&lag| {
            let at = start as f64 + lag;
            let (mut sum_y, mut sum_yy, mut cov) = (0.0, 0.0, 0.0);
            for (i, &a) in block.iter().enumerate() {
                let y = sample_linear(x, at + i as f64);
                sum_y += y;
                sum_yy += y * y;
                cov += (a - ma) * y;
            }
            let vb = (sum_yy - sum_y * sum_y * inv_n).max(0.0);
            let denom = (va * vb).sqrt();
            let r = if denom <= 1e-18 { 0.0 } else { cov / denom };
            (r, lag)
        })
        .reduce(
            || (f64::NEG_INFINITY, 0.0),
            |a, b| if b.0 > a.0 { b } else { a },
        )
        .1
}

struct Block {
    period: f64,
    count: usize,
    start: usize,
    average: Vec<f64>,
}

fn average_block(x: &[f64], sections: &[(usize, usize)]) -> Result<Block> {
    let gaps: Vec<f64> = sections
        .windows(2)
        .map(|w| (w[1].0 - w[0].0) as f64)
        .collect();
    let rough = median(&gaps).round();
    let margin = 2 * WORK_RATE as usize;
    let start = sections.first().map_or(0, |s| s.0.saturating_sub(margin));
    let len = rough as usize;
    let half_second = WORK_RATE as i32 / 2;
    if len <= 4 * margin || start + 2 * len + margin > x.len() {
        return Err(fail("the held letters do not repeat"));
    }
    let lags: Vec<f64> = (-half_second..=half_second)
        .map(|d| rough + f64::from(d))
        .collect();
    let coarse = best_lag(x, start, len, &lags);
    // Later in the track the block is cut up and pasted. Stop at the first cut.
    let follows = |k: usize| {
        let at = start as f64 + k as f64 * coarse;
        at + 2.0 * coarse < x.len() as f64
            && pearson_r(&slice_at(x, at, len), &slice_at(x, at + coarse, len)) > 0.98
    };
    let count = (0..).take_while(|&k| follows(k)).count();
    if count == 0 {
        return Err(fail("the block does not repeat"));
    }
    let span = count as f64;
    let lags: Vec<f64> = (-10 * count as i32..=10 * count as i32)
        .map(|d| span * coarse + f64::from(d) / 10.0)
        .collect();
    let period = best_lag(x, start, len, &lags) / span;
    let mut average = vec![0.0; period as usize];
    for k in 0..=count {
        let block = slice_at(x, start as f64 + k as f64 * period, average.len());
        for (sum, v) in average.iter_mut().zip(block) {
            *sum += v / (span + 1.0);
        }
    }
    Ok(Block {
        period,
        count,
        start,
        average,
    })
}

struct Held {
    levels: Vec<f64>,
    edges: Vec<f64>,
    end: usize,
}

fn held_levels(block: &[f64], end: usize, threshold: f64) -> Result<Held> {
    let end = end.min(block.len());
    let flat: Vec<bool> = block[..end]
        .windows(WINDOW)
        .map(|w| spread(w) < threshold)
        .collect();
    // Three windows is far shorter than a held letter and longer than the
    // flat top of a blurred loop letter.
    let plateaus: Vec<(usize, usize)> = runs(&flat)
        .into_iter()
        .filter(|(a, b)| b - a > 3 * WINDOW)
        .map(|(a, b)| (a, b + WINDOW - 1))
        .collect();
    if plateaus.len() < 3 {
        return Err(fail("too few held levels"));
    }
    let levels: Vec<f64> = plateaus.iter().map(|&(a, b)| mean(&block[a..b])).collect();
    let mut edges = Vec::new();
    for (p, l) in plateaus.windows(2).zip(levels.windows(2)) {
        let middle = 0.5 * (l[0] + l[1]);
        let from = p[0].0 + (p[0].1 - p[0].0) / 2;
        let to = p[1].0 + (p[1].1 - p[1].0) / 2;
        let crossing = (from..to)
            .find(|&i| (block[i] - middle) * (block[i + 1] - middle) <= 0.0)
            .ok_or_else(|| fail("no jump between two held levels"))?;
        let (a, b) = (block[crossing] - middle, block[crossing + 1] - middle);
        let fraction = if a == b { 0.0 } else { a / (a - b) };
        edges.push(crossing as f64 + fraction);
    }
    Ok(Held {
        end: plateaus[plateaus.len() - 1].1,
        levels,
        edges,
    })
}

// How one jump between held letters looks after the blur, from 0 to 1.
// The fast loop passed through the same blur, so nothing is left to fit there.
fn step_response(block: &[f64], held: &Held) -> Vec<f64> {
    let shortest = held
        .edges
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);
    let half = (shortest / 2.0) as i32;
    let jumps: Vec<(f64, f64, f64)> = held
        .edges
        .iter()
        .zip(held.levels.windows(2))
        .map(|(&t, l)| (t, l[0], l[1] - l[0]))
        .collect();
    let weight: f64 = jumps.iter().map(|j| j.2 * j.2).sum();
    (-half..=half)
        .map(|d| {
            let sum: f64 = jumps
                .iter()
                .map(|&(t, from, jump)| jump * (sample_linear(block, t + f64::from(d)) - from))
                .sum();
            sum / weight
        })
        .collect()
}

fn fold(x: &[f64], period: f64) -> (Vec<f64>, f64) {
    let bin = |i: usize| ((i as f64 / period).fract() * BINS as f64) as usize % BINS;
    let mut sums = vec![(0.0, 0.0); BINS];
    for (i, &v) in x.iter().enumerate() {
        let slot = &mut sums[bin(i)];
        slot.0 += v;
        slot.1 += 1.0;
    }
    let shape: Vec<f64> = sums.iter().map(|s| s.0 / f64::max(s.1, 1.0)).collect();
    let left: f64 = x
        .iter()
        .enumerate()
        .map(|(i, &v)| (v - shape[bin(i)]).powi(2))
        .sum();
    (shape, left)
}

fn loop_period(loud: &[f64]) -> Result<f64> {
    let r = autocorrelation_fft(loud, loud.len() / 2);
    let peaks: Vec<usize> = (1..r.len().saturating_sub(1))
        .filter(|&i| r[i] > r[i - 1] && r[i] >= r[i + 1])
        .collect();
    let top = peaks.iter().map(|&i| r[i]).fold(0.0, f64::max);
    // Every multiple of the loop scores alike. Take the shortest.
    let first = peaks
        .into_iter()
        .find(|&i| r[i] > 0.95 * top && r[i] > 0.5)
        .ok_or_else(|| fail("the loud part does not loop"))?;
    let mut best = first as f64;
    for step in [0.02, 0.002, 0.0002] {
        best = (-50..=50)
            .into_par_iter()
            .map(|d| best + f64::from(d) * step)
            .map(|p| (fold(loud, p).1, p))
            .reduce(
                || (f64::INFINITY, best),
                |a, b| if b.0 < a.0 { b } else { a },
            )
            .1;
    }
    Ok(best)
}

type Complex = (f64, f64);
type Spectrum = [Complex; HARMONICS + 1];

fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

// Real part of a times the conjugate of b, summed over both halves of the
// spectrum. The constant term counts once.
fn inner(a: &Spectrum, b: &Spectrum) -> f64 {
    let sum: f64 = a.iter().zip(b).map(|(a, b)| a.0 * b.0 + a.1 * b.1).sum();
    2.0 * sum - a[0].0 * b[0].0 - a[0].1 * b[0].1
}

fn turn(xs: &Spectrum, cycles: f64) -> Spectrum {
    std::array::from_fn(|k| {
        let (sin, cos) = (TAU * k as f64 * cycles).sin_cos();
        mul(xs[k], (cos, sin))
    })
}

fn harmonics(shape: &[f64]) -> Spectrum {
    let n = shape.len() as f64;
    std::array::from_fn(|k| {
        shape.iter().enumerate().fold((0.0, 0.0), |acc, (i, v)| {
            let (sin, cos) = (-TAU * (k * i) as f64 / n).sin_cos();
            (acc.0 + v * cos / n, acc.1 + v * sin / n)
        })
    })
}

#[derive(Clone, Copy)]
struct Fit {
    r_squared: f64,
    gap_level: f64,
    gaps: u32,
    cycles: f64,
}

struct Loop {
    /// The measured loop at each trial rotation.
    turned: Vec<Spectrum>,
    spectrum: Spectrum,
    spectrum_power: f64,
    variance: f64,
    period: f64,
    response: Vec<f64>,
    /// One blurred character in each place, for each number of gaps.
    places: Vec<Vec<Spectrum>>,
}

// Letters and gaps laid out, before the gap level and rotation are known.
struct Layout {
    word: Spectrum,
    gap: Spectrum,
    word_power: f64,
    gap_power: f64,
    cross: f64,
}

impl Loop {
    fn new(shape: &[f64], period: f64, response: Vec<f64>, letters: usize) -> Self {
        let spectrum = harmonics(shape);
        let spectrum_power = inner(&spectrum, &spectrum);
        let mut fast = Self {
            turned: (0..PHASES)
                .map(|j| turn(&spectrum, j as f64 / PHASES as f64))
                .collect(),
            variance: spread(shape).powi(2),
            spectrum,
            spectrum_power,
            period,
            response,
            places: Vec::new(),
        };
        fast.places = (letters..=2 * letters)
            .map(|n| {
                let pulse = fast.pulse(n);
                (0..n)
                    .map(|i| turn(&pulse, -(i as f64) / n as f64))
                    .collect()
            })
            .collect();
        fast
    }

    fn pulse(&self, characters: usize) -> Spectrum {
        let width = self.period / characters as f64;
        let center = (self.response.len() / 2) as f64;
        let response = |t: f64| {
            if t < -center {
                0.0
            } else if t > center {
                1.0
            } else {
                sample_linear(&self.response, t + center)
            }
        };
        let turns = (center / self.period).ceil() as i32 + 1;
        let shape: Vec<f64> = (0..BINS)
            .map(|i| {
                let t = i as f64 / BINS as f64 * self.period;
                (-turns..=turns)
                    .map(|j| t + f64::from(j) * self.period)
                    .map(|t| response(t) - response(t - width))
                    .sum()
            })
            .collect();
        harmonics(&shape)
    }

    // Put a gap after each letter marked in `gaps`.
    fn lay_out(&self, letters: &[f64], gaps: u32) -> Layout {
        let mut places = self.places[gaps.count_ones() as usize].iter();
        let mut word: Spectrum = [(0.0, 0.0); HARMONICS + 1];
        let mut gap: Spectrum = [(0.0, 0.0); HARMONICS + 1];
        let add = |sum: &mut Spectrum, level: f64, place: Option<&Spectrum>| {
            if let Some(p) = place {
                for (s, p) in sum.iter_mut().zip(p.iter()) {
                    s.0 += level * p.0;
                    s.1 += level * p.1;
                }
            }
        };
        for (i, &level) in letters.iter().enumerate() {
            add(&mut word, level, places.next());
            if gaps >> i & 1 == 1 {
                add(&mut gap, 1.0, places.next());
            }
        }
        Layout {
            word_power: inner(&word, &word),
            gap_power: inner(&gap, &gap),
            cross: inner(&word, &gap),
            word,
            gap,
        }
    }

    // Only the gap level and the rotation are free.
    fn score(&self, layout: &Layout, gaps: u32, seen: &Spectrum, cycles: f64) -> Fit {
        let on_word = inner(seen, &layout.word);
        let on_gap = inner(seen, &layout.gap);
        let gap_level = if gaps == 0 {
            0.0
        } else {
            (on_gap - layout.cross) / layout.gap_power
        };
        let left = self.spectrum_power + layout.word_power - 2.0 * on_word
            + gap_level * (gap_level * layout.gap_power + 2.0 * layout.cross - 2.0 * on_gap);
        Fit {
            r_squared: 1.0 - left / self.variance,
            gap_level,
            gaps,
            cycles,
        }
    }

    /// Try a gap or none after every letter, and return the best two, best first.
    fn spacings(&self, letters: &[f64]) -> Vec<Fit> {
        let better = |a: &Fit, b: &Fit| {
            b.r_squared
                .total_cmp(&a.r_squared)
                .then_with(|| a.gaps.cmp(&b.gaps))
        };
        let push_top = |top: &mut Vec<Fit>, fit: Fit| {
            if top.len() < FINALISTS || top.last().is_some_and(|worst| better(&fit, worst).is_lt())
            {
                let pos = top
                    .binary_search_by(|probe| better(probe, &fit))
                    .unwrap_or_else(|i| i);
                top.insert(pos, fit);
                top.truncate(FINALISTS);
            }
        };
        let fits: Vec<Fit> = (0..1u32 << letters.len())
            .into_par_iter()
            .fold(
                || Vec::with_capacity(FINALISTS + 1),
                |mut top, gaps| {
                    let layout = self.lay_out(letters, gaps);
                    if let Some(best) = self
                        .turned
                        .iter()
                        .enumerate()
                        .map(|(j, seen)| self.score(&layout, gaps, seen, j as f64 / PHASES as f64))
                        .min_by(better)
                    {
                        push_top(&mut top, best);
                    }
                    top
                },
            )
            .reduce(
                || Vec::with_capacity(FINALISTS + 1),
                |mut a, b| {
                    for fit in b {
                        push_top(&mut a, fit);
                    }
                    a
                },
            );
        let mut fits: Vec<Fit> = fits
            .into_iter()
            .filter_map(|fit| {
                let layout = self.lay_out(letters, fit.gaps);
                (-10..=10)
                    .map(|d| fit.cycles + f64::from(d) / (10 * PHASES) as f64)
                    .map(|c| self.score(&layout, fit.gaps, &turn(&self.spectrum, c), c))
                    .min_by(better)
            })
            .collect();
        fits.sort_by(better);
        fits.truncate(2);
        fits
    }
}

struct Random(u64);

impl Random {
    // SplitMix64, so the controls are the same on every run.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn shuffle(&mut self, xs: &mut [f64]) {
        for i in (1..xs.len()).rev() {
            xs.swap(i, (self.next() * (i + 1) as f64) as usize);
        }
    }
}

fn code(level: f64, step: f64) -> f64 {
    SILENCE + level / step
}

fn misfit(levels: &[f64], step: f64) -> f64 {
    let sum: f64 = levels
        .iter()
        .map(|&l| code(l, step))
        .map(|c| (c - c.round()).powi(2))
        .sum();
    (sum / levels.len() as f64).sqrt()
}

// Try every step size that keeps all levels printable and return each
// local best with its miss, best first.
fn step_sizes(levels: &[f64]) -> Vec<(f64, f64)> {
    let deepest = levels.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = levels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if highest >= 0.0 {
        return Vec::new();
    }
    let smallest = deepest / (f64::from(*PRINTABLE.start()) - SILENCE);
    let largest = highest / (f64::from(*PRINTABLE.end()) - SILENCE);
    // The deepest level moves by at most a fiftieth of a code per trial.
    let ratio = 1.0 + 0.02 / (SILENCE - f64::from(*PRINTABLE.start()));
    let trials: Vec<(f64, f64)> = std::iter::successors(Some(smallest), |s| Some(s * ratio))
        .take_while(|&s| s <= largest)
        .map(|s| (s, misfit(levels, s)))
        .collect();
    let mut best: Vec<(f64, f64)> = trials
        .windows(3)
        .filter(|w| w[1].1 <= w[0].1 && w[1].1 < w[2].1)
        .map(|w| w[1])
        .collect();
    best.sort_by(|a, b| a.1.total_cmp(&b.1));
    best
}

fn codes(levels: &[f64], step: f64) -> Vec<i32> {
    levels
        .iter()
        .map(|&l| code(l, step).round() as i32)
        .collect()
}

fn text(codes: &[i32]) -> String {
    codes.iter().map(|&c| byte_to_printable(c)).collect()
}

fn distinct(letters: &[i32]) -> Vec<i32> {
    let mut out = letters.to_vec();
    out.sort_unstable();
    out.dedup();
    out
}

// Random heights over the same range, equal wherever the reading repeats a letter.
fn random_misfits(levels: &[f64], letters: &[i32], count: usize, random: &mut Random) -> Vec<f64> {
    let deepest = levels.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = levels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let distinct = distinct(letters);
    let lists: Vec<Vec<f64>> = (0..count)
        .map(|_| {
            let heights: Vec<f64> = distinct
                .iter()
                .map(|_| deepest + (highest - deepest) * random.next())
                .collect();
            letters
                .iter()
                .map(|c| heights[distinct.partition_point(|d| d < c)])
                .collect()
        })
        .collect();
    lists
        .par_iter()
        .filter_map(|list| step_sizes(list).first().map(|s| s.1))
        .collect()
}

// Moving silence by a whole code moves every letter with it, and the levels
// fit as well as before. List each such reading in capitals, in both directions.
fn equal_fits(letters: &[i32], gap: f64) -> Vec<EqualFit> {
    let capitals = i32::from(b'A')..=i32::from(b'Z');
    let silence = SILENCE as i32;
    let mut out = Vec::new();
    for sign in [1, -1] {
        for shift in -255..=255 {
            let moved: Vec<i32> = letters.iter().map(|c| sign * c + shift).collect();
            if moved != letters && moved.iter().all(|c| capitals.contains(c)) {
                out.push(EqualFit {
                    text: text(&moved),
                    silence_needed: sign * silence + shift,
                    gap_code: f64::from(sign) * gap + f64::from(shift),
                });
            }
        }
    }
    out
}

fn assumptions(equal: &[EqualFit], gaps: usize, gap_code: f64) -> Vec<String> {
    let mut silence = format!(
        "Silence is code {SILENCE}, the middle of 8-bit sound. The levels do not prove it: \
         moving silence by whole codes moves every letter and fits equally well."
    );
    for e in equal {
        silence += &format!(" At {} they read {}.", e.silence_needed, e.text);
    }
    let spaces = format!(
        "The {gaps} gaps in the loop are spaces. Their level reads as code {gap_code:.2}; \
         a space is 32, and the blur leaves about a code of doubt."
    );
    vec![silence, spaces]
}

// How far these lengths are from whole characters, root mean square.
fn length_miss(lengths: &[f64], character: f64) -> f64 {
    let misses: Vec<f64> = lengths
        .iter()
        .map(|l| l / character)
        .map(|l| (l - l.round()).powi(2))
        .collect();
    mean(&misses).sqrt()
}

// Count the loops from the last held letter to the first, one character at a
// time. `origin` is where the folded shape starts.
fn unbroken(
    block: &[f64],
    end: usize,
    width: usize,
    period: f64,
    shape: &[f64],
    origin: usize,
) -> f64 {
    let limit = spread(shape) / 2.0;
    let around = [block, block].concat();
    let error: Vec<f64> = around[end..]
        .iter()
        .take(block.len())
        .enumerate()
        .map(|(i, v)| {
            let at = ((end + i) as f64 - origin as f64).rem_euclid(period) / period * BINS as f64;
            (v - shape[at as usize % BINS]).powi(2)
        })
        .collect();
    let good: Vec<bool> = downsample_box(&error, width)
        .into_iter()
        .map(|e| e.sqrt() < limit)
        .collect();
    let longest = runs(&good).into_iter().map(|(a, b)| b - a).max();
    (longest.unwrap_or(0) * width) as f64 / period
}

pub fn decode(samples: &[f64], random_lists: usize) -> Result<Dual> {
    let required = 20 * RATE as usize;
    if samples.len() < required {
        return Err(UfscError::InsufficientSamples {
            required,
            actual: samples.len(),
        });
    }
    let x = smooth(samples);
    let quiet = quiet_sections(&x);
    let block = average_block(&x, &quiet.sections)?;
    let margin = WORK_RATE as usize;
    let end = quiet.sections[0].1 + margin - block.start;
    let held = held_levels(&block.average, end, quiet.threshold)?;
    let count = held.levels.len();
    // The spacing search doubles with each letter.
    if count > 20 {
        return Err(fail("too many held levels"));
    }

    let from = held.end + margin;
    let loud = block
        .average
        .get(from..)
        .filter(|l| l.len() > 2 * margin)
        .ok_or_else(|| fail("no loud part"))?;
    let period = loop_period(loud)?;
    let (shape, _) = fold(loud, period);
    let fast = Loop::new(&shape, period, step_response(&block.average, &held), count);
    let fits = fast.spacings(&held.levels);
    let [best, other] = fits.as_slice() else {
        return Err(fail("no spacing fits the loop"));
    };
    let gaps = best.gaps.count_ones() as usize;
    let characters = count + gaps;

    let steps = step_sizes(&held.levels);
    let &(step, miss) = steps
        .first()
        .ok_or_else(|| fail("no step size fits the held levels"))?;
    let letters = codes(&held.levels, step);
    let pairs: Vec<(usize, usize)> = (0..count)
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .filter(|&(i, j)| letters[i] != letters[j])
        .collect();
    // Every rival order gets the same search over spacings as the real one.
    let best_of = |orders: Vec<Vec<f64>>| {
        orders
            .iter()
            .filter_map(|order| fast.spacings(order).first().map(|f| f.r_squared))
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let swaps = pairs.iter().map(|&(i, j)| {
        let mut order = held.levels.clone();
        order.swap(i, j);
        order
    });
    let swapped_r_squared = best_of(swaps.collect());
    let mut random = Random(1);
    let shuffles = (0..SHUFFLES).map(|_| {
        let mut order = held.levels.clone();
        random.shuffle(&mut order);
        order
    });
    let shuffled_r_squared = best_of(shuffles.collect());
    let reversed_r_squared = best_of(vec![held.levels.iter().rev().copied().collect()]);

    let chance = random_misfits(&held.levels, &letters, random_lists, &mut random);
    let random_median_misfit = median(&chance);
    let readings = steps
        .iter()
        .filter(|s| s.1 < random_median_misfit)
        .map(|&(code_size, misfit)| Reading {
            text: text(&codes(&held.levels, code_size)),
            code_size,
            misfit,
            gap_code: code(best.gap_level, code_size),
        })
        .collect();
    let gap_code = code(best.gap_level, step);
    let mut decoded_text = String::new();
    for (i, &c) in letters.iter().enumerate() {
        decoded_text.push(byte_to_printable(c));
        if best.gaps >> i & 1 == 1 {
            decoded_text.push(' ');
        }
    }

    let width = period / characters as f64;
    let lengths: Vec<f64> = held.edges.windows(2).map(|w| w[1] - w[0]).collect();
    let other_count_length_miss = (count..=2 * count)
        .filter(|&n| n != characters)
        .map(|n| length_miss(&lengths, period / n as f64))
        .fold(f64::INFINITY, f64::min);
    let loops_measured = unbroken(
        &block.average,
        held.end,
        width as usize,
        period,
        &shape,
        from,
    );
    let block_r = |lag: f64| {
        let len = block.average.len();
        pearson_r(
            &x[block.start..block.start + len],
            &slice_at(&x, block.start as f64 + lag, len),
        )
    };
    let equal_fits = equal_fits(&letters, gap_code);
    Ok(Dual {
        assumptions: assumptions(&equal_fits, gaps, gap_code),
        decoded_text: decoded_text.trim_end().to_owned(),
        held_text: text(&letters),
        held_letters: count,
        different_letters: distinct(&letters).len(),
        code_size: step,
        misfit: miss,
        gap_code,
        readings,
        equal_fits,
        random_lists: chance.len(),
        random_lists_as_good: chance.iter().filter(|&&m| m <= miss).count(),
        random_best_misfit: chance.iter().copied().fold(f64::INFINITY, f64::min),
        random_median_misfit,
        block_period_s: block.period / WORK_RATE,
        blocks_averaged: block.count + 1,
        block_r: block_r(block.period),
        // One loop early or late keeps the loud part in step and moves only
        // the held letters.
        shifted_block_r: block_r(block.period - period).max(block_r(block.period + period)),
        loop_s: period / WORK_RATE,
        characters_per_loop: characters,
        characters_per_block: block.period / width,
        held_length_miss: length_miss(&lengths, width),
        other_count_length_miss,
        loops_measured,
        loops_rounded: loops_measured.round() as usize,
        r_squared: best.r_squared,
        other_spacing_r_squared: other.r_squared,
        swapped_r_squared,
        shuffled_r_squared,
        reversed_r_squared,
        levels: held.levels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Not a round number of working samples, so the loops fill every fold bin.
    const CHARACTER: usize = 53;

    const LISTS: usize = 500;

    // Blocks of a fast loop and then the held letters, as 8-bit levels,
    // blurred by a box one character wide, over a faint 47 Hz ripple. `beat` is
    // the held letters' clock.
    fn track(looped: &str, held: &[f64], beat: usize) -> Vec<f64> {
        let mut levels = Vec::new();
        for _ in 0..5 {
            for _ in 0..40 {
                for c in looped.bytes() {
                    levels.extend([f64::from(c); CHARACTER]);
                }
            }
            for (i, &c) in held.iter().enumerate() {
                levels.extend(vec![c; (28 + 3 * (i % 4)) * beat]);
            }
        }
        levels
            .windows(CHARACTER)
            .enumerate()
            .map(|(i, w)| (mean(w) - 128.0) * 0.003 + 0.001 * (TAU * 0.047 * i as f64).sin())
            .collect()
    }

    fn letters(text: &str) -> Vec<f64> {
        text.bytes().map(f64::from).collect()
    }

    #[test]
    fn reads_held_letters_and_names_the_other_reading_that_fits() -> Result<()> {
        let data = decode(&track("RED BOAT ", &letters("REDBOAT"), CHARACTER), LISTS)?;
        assert_eq!(data.decoded_text, "RED BOAT");
        assert_eq!(data.characters_per_loop, 9);
        assert_eq!(data.loops_rounded, 40, "{}", data.loops_measured);
        assert!((data.code_size - 0.003).abs() < 2e-5, "{}", data.code_size);
        assert!(data.holds());
        // The gate cannot rule this out, so the receipt has to say it.
        let next = data.equal_fits.iter().find(|e| e.silence_needed == 129);
        assert_eq!(next.map(|e| e.text.as_str()), Some("SFECPBU"));
        assert!(data.assumptions.iter().any(|a| a.contains("SFECPBU")));
        Ok(())
    }

    #[test]
    fn rejects_a_loop_that_says_something_else() -> Result<()> {
        let data = decode(&track("RED TOAB ", &letters("REDBOAT"), CHARACTER), LISTS)?;
        assert_eq!(data.best_rival().0, "two letters swapped");
        assert!(data.best_rival().1 > data.r_squared);
        assert!(!data.holds());
        Ok(())
    }

    #[test]
    fn rejects_held_levels_off_the_letter_codes() -> Result<()> {
        let uneven: Vec<f64> = letters("REDBOAT")
            .into_iter()
            .map(|c| c + 0.45 * (c * c).sin())
            .collect();
        let data = decode(&track("RED BOAT ", &uneven, CHARACTER), LISTS)?;
        assert!(data.random_lists_as_good > 0);
        assert!(!data.holds());
        Ok(())
    }

    #[test]
    fn rejects_held_letters_on_another_clock() -> Result<()> {
        let data = decode(&track("RED BOAT ", &letters("REDBOAT"), 58), LISTS)?;
        assert!(data.held_length_miss > data.other_count_length_miss);
        assert!(!data.holds());
        Ok(())
    }

    #[test]
    fn rejects_a_loop_with_no_held_letters() {
        assert!(decode(&track("RED BOAT ", &[], CHARACTER), LISTS).is_err());
    }
}
