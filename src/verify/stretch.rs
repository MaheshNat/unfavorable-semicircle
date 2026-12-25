use crate::error::{Result, UfscError};
use crate::signal::{autocorrelation_fft, median, sample_linear};
use rayon::prelude::*;

const WINDOW_S: usize = 10;
const PERIOD_S: usize = 60;
// Time stretchers use grains long enough to hold a bass cycle, short enough
// not to echo.
const GRAIN_MS: std::ops::RangeInclusive<usize> = 20..=100;
// Each doubling halves the error of the measured period.
const DOUBLINGS: u32 = 8;
const REPEATS: usize = 8;
// The crossfade is under a twelfth of a grain, so a ninth clears it.
const FADE: f64 = 1.0 / 12.0;
const MARGIN: f64 = 1.0 / 9.0;

/// A recording with its time stretch undone. The sections hold recovered
/// sound, so this type is deliberately neither printable nor serialisable.
pub struct Restored {
    pub period: f64,
    pub hop: f64,
    /// Share of the variance left when overlapping grains are laid together.
    pub overlap_error: f64,
    pub sections: Vec<Vec<f32>>,
}

struct Section {
    start: usize,
    end: usize,
    phase: f64,
}

/// Finds the grains of a slowed recording and puts them back at their
/// original spacing. Nothing about the stretch is assumed.
pub fn restore(pcm: &[f32], rate: usize) -> Result<Restored> {
    let window = WINDOW_S * rate;
    if pcm.len() < 3 * window {
        return Err(UfscError::InsufficientSamples {
            required: 3 * window,
            actual: pcm.len(),
        });
    }
    // Splices are abrupt and the content is slow, so curvature shows them.
    let mut clicks = vec![0.0];
    clicks.extend(
        pcm.windows(3)
            .map(|w| f64::from(w[0] - 2.0 * w[1] + w[2]).abs()),
    );
    let coarse = grain_period(&clicks, rate)?;
    let folded = phases(&clicks, window, coarse);
    let drifts: Vec<f64> = folded
        .windows(2)
        .map(|w| wrap(w[1] - w[0], coarse))
        .collect();
    let period = coarse + median(&drifts) * coarse / window as f64;
    let sections = split(&phases(&clicks, window, period), window, period);
    let (hop, overlap_error) = grain_hop(pcm, &sections, period)?;
    let sections = sections
        .par_iter()
        .map(|s| stitch(pcm, s, period, hop))
        .collect();
    Ok(Restored {
        period,
        hop,
        overlap_error,
        sections,
    })
}

fn grain_period(clicks: &[f64], rate: usize) -> Result<f64> {
    let len = clicks.len().min(PERIOD_S * rate);
    let start = (clicks.len() - len) / 2;
    let shortest = GRAIN_MS.start() * rate / 1_000;
    let longest = GRAIN_MS.end() * rate / 1_000;
    let r = autocorrelation_fft(&clicks[start..start + len], (longest + 2) << DOUBLINGS);
    let missing = || UfscError::Calibration("no repeating splices".into());
    let usual = median(r.get(shortest..=longest).ok_or_else(missing)?);
    // Neighbouring grains share sound, which also repeats at one shorter lag.
    // Only the splices themselves keep repeating at every multiple.
    let persistence = |tenths: usize| {
        (1..=REPEATS)
            .map(|k| r.get((tenths * k + 5) / 10).map_or(0.0, |r| r - usual))
            .sum::<f64>()
    };
    let scores: Vec<f64> = (10 * shortest..=10 * longest).map(persistence).collect();
    let strongest = scores.iter().copied().fold(0.0, f64::max);
    // Half the period scores half as much, and twice the period just as much.
    let first = scores
        .iter()
        .position(|&s| strongest > 0.0 && s >= 0.75 * strongest)
        .ok_or_else(missing)?;
    let (best, _) = scores[first..]
        .iter()
        .take(20)
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .ok_or_else(missing)?;
    let mut period = (10 * shortest + first + best) as f64 / 10.0;
    for multiple in (1..=DOUBLINGS).map(|n| f64::from(1 << n)) {
        let centre = (period * multiple).round() as usize;
        if centre + 3 >= r.len() {
            break;
        }
        let at = (centre - 2..=centre + 2)
            .max_by(|&a, &b| r[a].total_cmp(&r[b]))
            .ok_or_else(missing)?;
        period = (at as f64 + vertex(r[at - 1], r[at], r[at + 1])) / multiple;
    }
    Ok(period)
}

/// Offset of a parabola's turning point from the middle of three samples.
fn vertex(before: f64, middle: f64, after: f64) -> f64 {
    let bend = before - 2.0 * middle + after;
    if bend.abs() < 1e-18 {
        0.0
    } else {
        (0.5 * (before - after) / bend).clamp(-0.5, 0.5)
    }
}

fn wrap(difference: f64, period: f64) -> f64 {
    (difference + period / 2.0).rem_euclid(period) - period / 2.0
}

/// Where the splices fall within the period, window by window.
fn phases(clicks: &[f64], window: usize, period: f64) -> Vec<f64> {
    let bins = period.round() as usize;
    let fade = (period * FADE).round() as usize;
    clicks
        .par_chunks_exact(window)
        .enumerate()
        .map(|(w, chunk)| {
            let mut sums = vec![0.0; bins];
            for (i, &click) in chunk.iter().enumerate() {
                let turn = ((w * window + i) as f64 / period).fract();
                sums[((turn * bins as f64) as usize).min(bins - 1)] += click;
            }
            let around = |centre: usize| {
                (0..=fade)
                    .map(|i| sums[(centre + bins + i - fade / 2) % bins])
                    .sum::<f64>()
            };
            let best = (0..bins).max_by(|&a, &b| around(a).total_cmp(&around(b)));
            best.unwrap_or(0) as f64 * period / bins as f64
        })
        .collect()
}

/// Cuts the recording wherever the splices restart at a new phase.
fn split(phases: &[f64], window: usize, period: f64) -> Vec<Section> {
    let tolerance = period * FADE / 2.0;
    let mut windows = phases.iter().enumerate().peekable();
    let mut sections = Vec::new();
    while let Some((first, &phase)) = windows.next() {
        let mut last = first;
        let mut previous = phase;
        while let Some((w, &next)) =
            windows.next_if(|(_, &next)| wrap(next - previous, period).abs() <= tolerance)
        {
            last = w;
            previous = next;
        }
        // A lone window straddles a restart and belongs to neither side.
        if last > first {
            sections.push(Section {
                start: first * window,
                end: (last + 1) * window,
                phase,
            });
        }
    }
    sections
}

impl Section {
    /// Starts of the whole grains inside the section.
    fn grains(&self, period: f64) -> (f64, usize) {
        let first = ((self.start as f64 - self.phase) / period).ceil() * period + self.phase;
        let count = ((self.end as f64 - first) / period).floor().max(0.0) as usize;
        (first, count)
    }
}

/// The spacing at which neighbouring grains agree best, over the whole file.
/// Every pair counts equally, so a loud restart cannot outvote the rest.
fn grain_hop(pcm: &[f32], sections: &[Section], period: f64) -> Result<(f64, f64)> {
    let margin = (period * MARGIN).ceil() as usize;
    let width = period as usize / 2 - margin / 2;
    let lags = period as usize - 2 * margin - width;
    let (errors, pairs) = sections
        .par_iter()
        .flat_map_iter(|s| {
            let (first, count) = s.grains(period);
            (1..count).map(move |k| {
                let at = |k: usize| (first + k as f64 * period).round() as usize + margin;
                (at(k - 1), at(k))
            })
        })
        .filter_map(|(a, b)| {
            let next = pcm.get(b..b + width)?;
            let before = pcm.get(a..a + width + lags)?;
            let mean = next.iter().sum::<f32>() / width as f32;
            let energy: f32 = next.iter().map(|x| (x - mean).powi(2)).sum();
            if energy <= 0.0 {
                return None;
            }
            let errors: Vec<f64> = before
                .windows(width)
                .map(|w| {
                    w.iter()
                        .zip(next)
                        .map(|(x, y)| (x - y).powi(2))
                        .sum::<f32>()
                })
                .map(|error| f64::from((error / energy).min(1.0)))
                .collect();
            Some((errors, 1))
        })
        .reduce(
            || (vec![0.0; lags + 1], 0_usize),
            |(mut a, x), (b, y)| {
                a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
                (a, x + y)
            },
        );
    let best = (1..lags)
        .min_by(|&a, &b| errors[a].total_cmp(&errors[b]))
        .filter(|_| pairs > 0)
        .ok_or_else(|| UfscError::Calibration("grains do not overlap".into()))?;
    let hop = best as f64 + vertex(errors[best - 1], errors[best], errors[best + 1]);
    Ok((hop, errors[best] / pairs as f64))
}

/// Lays the grains at their original spacing and averages where they overlap.
fn stitch(pcm: &[f32], section: &Section, period: f64, hop: f64) -> Vec<f32> {
    let (first, count) = section.grains(period);
    if count == 0 {
        return Vec::new();
    }
    let margin = period * MARGIN;
    let end = (count - 1) as f64 * hop + period - margin;
    (margin.ceil() as usize..end as usize)
        .map(|p| {
            let p = p as f64;
            let from = ((p - period + margin) / hop).ceil().max(0.0) as usize;
            let to = (((p - margin) / hop) as usize).min(count - 1);
            let sum: f64 = (from..=to)
                .map(|k| sample_linear(pcm, first + p + k as f64 * (period - hop)))
                .sum();
            (sum / (to + 1 - from) as f64) as f32
        })
        .collect()
}
