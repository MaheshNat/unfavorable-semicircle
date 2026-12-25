use super::calibrate::calibrate;
use super::deconvolve::{deconvolve, restore};
use super::layout::{decode, letter_hits, segment_cells, ScalarCell};
use super::{PoemDecode, SHORT_HALF_MS, WORK_RATE};
use crate::error::{Result, UfscError};
use crate::signal::{self, pearson_r};
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::TAU;

#[derive(Serialize)]
pub struct Ruler {
    pub period_ms: usize,
    pub step_ms: usize,
    pub tick_rate_hz: u32,
    pub period_ticks: usize,
    pub ascending_pulses: usize,
    pub ascending_linear_r: f64,
    pub trailing_small_pulses: usize,
    pub ruler_offset_ms: usize,
    pub baseline: f64,
    pub slope_per_step: f64,
}

#[derive(Serialize)]
pub struct Stride {
    pub fundamental_lag: usize,
    pub filler_stride: usize,
    pub peak_count: usize,
    pub runner_up_lag: usize,
    pub runner_up_count: usize,
    /// The same search on the later lines alone. Only compared, never used.
    pub second_half_lag: Option<usize>,
}

#[derive(Serialize)]
pub struct Reading {
    pub ruler: Ruler,
    pub target_offset_ms: usize,
    pub stride: Stride,
    pub first_char_index: usize,
    pub dc_shift_bytes: f64,
    #[serde(flatten)]
    pub poem: PoemDecode,
}

fn ruler_peaks(samples_1khz: &[f64], lo_ms: usize, hi_ms: usize) -> Result<RulerPeaks> {
    let hi = hi_ms.min(samples_1khz.len());
    if hi <= lo_ms + 2_000 {
        return Err(UfscError::Calibration(
            "ruler search region too short".to_owned(),
        ));
    }
    let slice = &samples_1khz[lo_ms..hi];
    let baseline = signal::median(slice);
    let mut work: Vec<f64> = slice.iter().map(|&v| v - baseline).collect();
    let peak_max = work.iter().copied().fold(0.0_f64, f64::max);
    if peak_max <= 1e-6 {
        return Err(UfscError::Calibration(
            "no positive ruler spikes detected".to_owned(),
        ));
    }

    let thresh = 0.10 * peak_max;
    let suppress_radius = 300usize;
    let mut peaks: Vec<(usize, f64)> = Vec::new();
    loop {
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &v) in work.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        if best_val < thresh {
            break;
        }
        peaks.push((lo_ms + best_idx, best_val));
        let s_lo = best_idx.saturating_sub(suppress_radius);
        let s_hi = (best_idx + suppress_radius + 1).min(work.len());
        work[s_lo..s_hi].fill(f64::NEG_INFINITY);
    }
    peaks.sort_unstable_by_key(|&(t, _)| t);

    let strong: Vec<(usize, f64)> = peaks
        .iter()
        .copied()
        .filter(|&(_, a)| a > 0.50 * peak_max)
        .collect();
    if strong.len() < 5 {
        return Err(UfscError::Calibration(format!(
            "found only {} strong ruler spikes",
            strong.len()
        )));
    }

    let dts: Vec<f64> = strong
        .windows(2)
        .map(|w| (w[1].0 - w[0].0) as f64)
        .collect();
    let period_ms = signal::median(&dts).round() as usize;
    if period_ms < 500 {
        return Err(UfscError::Calibration(format!(
            "implausible ruler period {period_ms} ms"
        )));
    }

    let mut train_strong = vec![strong[0]];
    for &p in &strong[1..] {
        let last_t = train_strong[train_strong.len() - 1].0;
        let dt = p.0.saturating_sub(last_t);
        if dt.abs_diff(period_ms) <= period_ms / 10 {
            train_strong.push(p);
        }
    }

    let last_strong_t = train_strong[train_strong.len() - 1].0;
    let small_count = peaks
        .iter()
        .copied()
        .filter(|&(t, a)| t > last_strong_t && a <= 0.50 * peak_max)
        .count();

    let xs: Vec<f64> = (0..train_strong.len()).map(|i| i as f64).collect();
    let ys: Vec<f64> = train_strong.iter().map(|&(_, a)| a).collect();
    let linear_r = pearson_r(&xs, &ys);
    let mx = signal::mean(&xs);
    let my = signal::mean(&ys);
    let num: f64 = xs.iter().zip(&ys).map(|(&x, &y)| (x - mx) * (y - my)).sum();
    let den: f64 = xs.iter().map(|&x| (x - mx) * (x - mx)).sum();
    let slope_per_step = if den > 1e-18 { num / den } else { 0.0 };

    Ok(RulerPeaks {
        baseline,
        period_ms,
        strong: train_strong,
        small_count,
        linear_r,
        slope_per_step,
    })
}

struct RulerPeaks {
    baseline: f64,
    period_ms: usize,
    strong: Vec<(usize, f64)>,
    small_count: usize,
    linear_r: f64,
    slope_per_step: f64,
}

// The gaps between zeros of the averaged sinc pulse give a first estimate.
// Of the nearby divisors of the ruler period, choose the one whose grid
// puts the target peaks closest to a common phase.
fn tick_step_ms(
    ruler_1khz: &[f64],
    ruler_peaks: &RulerPeaks,
    target_1khz: &[f64],
) -> Result<usize> {
    let half = 150usize;
    let mut avg_kernel = vec![0.0; 2 * half];
    let mut used = 0usize;
    for &(t, _) in &ruler_peaks.strong {
        if t >= half && t + half <= ruler_1khz.len() {
            for (dst, &v) in avg_kernel.iter_mut().zip(&ruler_1khz[t - half..t + half]) {
                *dst += v - ruler_peaks.baseline;
            }
            used += 1;
        }
    }
    if used > 0 {
        for v in &mut avg_kernel {
            *v /= used as f64;
        }
    }

    let mut zcs = Vec::new();
    for i in (half + 1)..(half + 90).min(avg_kernel.len()) {
        let a = avg_kernel[i - 1];
        let b = avg_kernel[i];
        if a * b <= 0.0 && (a - b).abs() > 1e-12 {
            let frac = a.abs() / (a.abs() + b.abs());
            zcs.push((i - 1 - half) as f64 + frac);
        }
    }
    let est_step = if zcs.len() >= 3 {
        let diffs: Vec<f64> = zcs.windows(2).map(|w| w[1] - w[0]).collect();
        signal::median(&diffs).round().clamp(4.0, 25.0) as usize
    } else if let Some(&z0) = zcs.first() {
        z0.round().clamp(4.0, 25.0) as usize
    } else {
        return Err(UfscError::Calibration("no ruler zero crossings".into()));
    };

    let scan_len = target_1khz.len().min(300_000);
    let target_med = signal::median(&target_1khz[..scan_len]);
    let mut target_peaks = Vec::new();
    let peak_thresh = (ruler_peaks.slope_per_step * 15.0).max(0.02);
    for i in 2..scan_len.saturating_sub(2) {
        let v = target_1khz[i] - target_med;
        if v > peak_thresh
            && target_1khz[i] >= target_1khz[i - 1]
            && target_1khz[i] > target_1khz[i + 1]
        {
            target_peaks.push(i);
        }
    }

    let lo = est_step.saturating_sub(3).max(2);
    let hi = est_step + 3;
    let mut best_step = est_step;
    let mut best_score = f64::NEG_INFINITY;
    for cand in lo..=hi {
        if ruler_peaks.period_ms % cand != 0 {
            continue;
        }
        if target_peaks.is_empty() {
            best_step = cand;
            break;
        }
        let mut cos_sum = 0.0;
        let mut sin_sum = 0.0;
        let cf = cand as f64;
        for &t in &target_peaks {
            let angle = TAU * (t % cand) as f64 / cf;
            cos_sum += angle.cos();
            sin_sum += angle.sin();
        }
        let coherence = (cos_sum * cos_sum + sin_sum * sin_sum).sqrt() / target_peaks.len() as f64;
        if coherence > best_score {
            best_score = coherence;
            best_step = cand;
        }
    }
    Ok(best_step)
}

fn find_active_plateau_bounds(samples_1khz: &[f64]) -> Result<(usize, usize)> {
    let n_sec = samples_1khz.len() / 1_000;
    if n_sec < 10 {
        return Err(UfscError::InsufficientSamples {
            required: 10_000,
            actual: samples_1khz.len(),
        });
    }
    let means: Vec<f64> = samples_1khz.chunks_exact(1_000).map(signal::mean).collect();
    let max_abs = means.iter().map(|m| m.abs()).fold(0.0_f64, f64::max);
    let active_thresh = 0.25 * max_abs;
    let first_sec = means
        .iter()
        .position(|m| m.abs() > active_thresh)
        .ok_or_else(|| UfscError::Calibration("no active plateau in ruler signal".to_owned()))?;
    let last_sec = means
        .iter()
        .rposition(|m| m.abs() > active_thresh)
        .unwrap_or(first_sec);
    Ok(((first_sec + 1) * 1_000, last_sec * 1_000))
}

fn detect_step_onset_ms(samples_1khz: &[f64], search_limit_ms: usize) -> usize {
    let limit = search_limit_ms.min(samples_1khz.len());
    if limit < 200 {
        return 0;
    }
    let dc = signal::median(&samples_1khz[100..limit]);
    let half = 0.5 * dc;
    (0..limit.saturating_sub(1))
        .find(|&i| {
            if dc < 0.0 {
                samples_1khz[i] > half && samples_1khz[i + 1] <= half
            } else {
                samples_1khz[i] < half && samples_1khz[i + 1] >= half
            }
        })
        .map_or(0, |i| i + 1)
}

fn find_non_silent_second_ranges(samples_1khz: &[f64]) -> Result<Vec<(usize, usize)>> {
    let n_sec = samples_1khz.len() / 1_000;
    if n_sec < 120 {
        return Err(UfscError::InsufficientSamples {
            required: 120_000,
            actual: samples_1khz.len(),
        });
    }
    let sec_means: Vec<f64> = samples_1khz.chunks_exact(1_000).map(signal::mean).collect();
    let max_abs = sec_means.iter().map(|m| m.abs()).fold(0.0_f64, f64::max);
    let silence_thresh = 0.15 * max_abs;

    let mut regions = Vec::new();
    let mut s = 0usize;
    while s < n_sec {
        if sec_means[s].abs() <= silence_thresh {
            s += 1;
            continue;
        }
        let start = s;
        while s < n_sec && sec_means[s].abs() > silence_thresh {
            s += 1;
        }
        if s - start >= 20 {
            regions.push((start, s));
        }
    }
    Ok(regions)
}

// MAX_TEND and FOND put the ruler after the long passage, across a gap.
fn embedded_ruler(samples: &[f64]) -> Result<(RulerPeaks, usize, usize, usize)> {
    let regions = find_non_silent_second_ranges(samples)?;
    let pair = regions
        .windows(2)
        .max_by_key(|pair| pair[0].1 - pair[0].0)
        .ok_or_else(|| UfscError::Calibration("no trailing ruler after the passage".into()))?;
    let (lo, hi) = pair[0];
    let (tail_start, tail_end) = pair[1];
    let peaks = ruler_peaks(samples, (tail_start + 1) * 1_000, (tail_end - 1) * 1_000)?;
    Ok((peaks, lo, hi, tail_start))
}

fn embedded_offsets(
    max_tend_1khz: &[f64],
    tail_peaks: &RulerPeaks,
    dense_sec_lo: usize,
    dense_sec_hi: usize,
    tail_sec_lo: usize,
    step_ms: usize,
) -> (usize, usize) {
    let n_sec = max_tend_1khz.len() / 1_000;
    let period_ms = tail_peaks.period_ms;
    let ruler_dc = tail_peaks.baseline;
    let tail_search_lo = tail_sec_lo.saturating_sub(1) * 1_000;
    let tail_search_hi = (tail_sec_lo + 2).min(n_sec) * 1_000;
    let tail_half = 0.5 * ruler_dc;
    let tail_onset_ms = (tail_search_lo..tail_search_hi.saturating_sub(1))
        .find(|&i| {
            if ruler_dc < 0.0 {
                max_tend_1khz[i] > tail_half && max_tend_1khz[i + 1] <= tail_half
            } else {
                max_tend_1khz[i] < tail_half && max_tend_1khz[i + 1] >= tail_half
            }
        })
        .unwrap_or(tail_peaks.strong[0].0.saturating_sub(period_ms - step_ms));
    let tail_phase = (tail_peaks.strong[0].0 as isize
        - (tail_onset_ms + period_ms - step_ms) as isize)
        .clamp(-200, 200);
    let ruler_offset_ms = if tail_phase.abs() <= 80 {
        tail_onset_ms
    } else {
        tail_peaks.strong[0].0.saturating_sub(period_ms - step_ms)
    };

    let sec_medians: Vec<f64> = (dense_sec_lo..dense_sec_hi)
        .map(|sec| signal::median(&max_tend_1khz[sec * 1_000..(sec + 1) * 1_000]))
        .collect();
    let mid_idx = sec_medians.len() / 2;
    let dense_dc = signal::median(&sec_medians[mid_idx / 2..mid_idx + mid_idx / 2]);
    let dc_mid = 0.5 * (ruler_dc + dense_dc);
    let dense_higher = dense_dc > ruler_dc;

    let dense_sec_rel = (0..sec_medians.len().saturating_sub(5))
        .find(|&i| {
            (0..5)
                .filter(|&k| {
                    if dense_higher {
                        sec_medians[i + k] > dc_mid
                    } else {
                        sec_medians[i + k] < dc_mid
                    }
                })
                .count()
                >= 4
        })
        .unwrap_or(0);
    let approx_dense_ms = (dense_sec_lo + dense_sec_rel) * 1_000;

    let ref_lo = approx_dense_ms.saturating_sub(2_000);
    let ref_hi = (approx_dense_ms + 2_000).min(max_tend_1khz.len());
    let mut splice_peak_ms = approx_dense_ms;
    let mut splice_peak_val = f64::NEG_INFINITY;
    for (i, &v) in max_tend_1khz[ref_lo..ref_hi].iter().enumerate() {
        let dev = v - dense_dc;
        if dev > splice_peak_val {
            splice_peak_val = dev;
            splice_peak_ms = ref_lo + i;
        }
    }
    let dense_start_ms = (splice_peak_ms as isize - tail_phase).max(0) as usize;
    (ruler_offset_ms, dense_start_ms)
}

// Count distances in scalar cells, not bytes. A repeated pulse one
// character later spans a whole filler block plus the character itself.
fn find_stride(cells: &[ScalarCell], min_lag: usize, period_ticks: usize) -> Result<Stride> {
    let events: Vec<_> = cells
        .iter()
        .enumerate()
        .filter(|(_, cell)| cell.width == 1 && (40..=126).contains(&cell.nearest))
        .map(|(i, _)| i)
        .collect();
    // Stop before the second harmonic of the ruler.
    let mut counts = vec![0usize; 2 * period_ticks];
    for (i, &start) in events.iter().enumerate() {
        for &end in &events[i + 1..] {
            let lag = end - start;
            if lag >= counts.len() {
                break;
            }
            counts[lag] += 1;
        }
    }
    let mut ranked: Vec<_> = (min_lag..counts.len())
        .filter(|&lag| counts[lag] > 0)
        .collect();
    ranked.sort_by_key(|&lag| std::cmp::Reverse(counts[lag]));
    let &fundamental_lag = ranked
        .first()
        .ok_or_else(|| UfscError::Calibration("no recurring text pulses".into()))?;
    let runner_up_lag = ranked
        .into_iter()
        .find(|&lag| lag.abs_diff(fundamental_lag) > 1)
        .unwrap_or(0);
    Ok(Stride {
        fundamental_lag,
        filler_stride: fundamental_lag - 1,
        peak_count: counts[fundamental_lag],
        runner_up_lag,
        runner_up_count: counts[runner_up_lag],
        second_half_lag: None,
    })
}

fn opening_offset(first_line: &[ScalarCell], stride: usize) -> Result<usize> {
    // Score the first line only. Longer candidate lines get more hits
    // by chance, so subtract the expected count under a random rotation.
    (0..=stride.min(first_line.len()))
        .into_par_iter()
        .filter_map(|offset| {
            let line = &first_line[offset..];
            let len = line.len() % stride;
            if len == 0 || len > stride / 2 {
                return None;
            }
            let letters: Vec<_> = line
                .iter()
                .enumerate()
                .filter_map(|(i, cell)| cell.ch.is_ascii_alphabetic().then_some(i))
                .collect();
            let hits = letter_hits(&letters, line.len(), len, stride, 0);
            let expected = (letters.len() as f64 * (len as f64 / stride as f64)).min(len as f64);
            Some((offset, hits as f64 - expected))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)))
        .map(|(offset, _)| offset)
        .ok_or_else(|| UfscError::Calibration("no opening alignment fits the first line".into()))
}

pub fn discover(target: &[f64], external_ruler: Option<&[f64]>, embedded: bool) -> Result<Reading> {
    let (samples, peaks, step_ms, ruler_offset_ms, mut target_offset_ms) = if embedded {
        let (tail, lo, hi, start) = embedded_ruler(target)?;
        let step = tick_step_ms(target, &tail, target)?;
        let (offset, onset) = embedded_offsets(target, &tail, lo, hi, start, step);
        if let Some(samples) = external_ruler {
            let (a, b) = find_active_plateau_bounds(samples)?;
            let peaks = ruler_peaks(samples, a, b)?;
            let phase = peaks.strong[0].0 as isize - (peaks.period_ms - step) as isize;
            let tail_phase = tail.strong[0].0 as isize - (offset + tail.period_ms - step) as isize;
            (
                samples,
                peaks,
                step,
                0,
                onset.saturating_add_signed(tail_phase - phase),
            )
        } else {
            (target, tail, step, offset, onset)
        }
    } else {
        let samples =
            external_ruler.ok_or_else(|| UfscError::Calibration("missing FEND ruler".into()))?;
        let (lo, hi) = find_active_plateau_bounds(samples)?;
        let peaks = ruler_peaks(samples, lo, hi)?;
        let step = tick_step_ms(samples, &peaks, target)?;
        let offset = if peaks.strong[0].0 > peaks.period_ms + 500 {
            peaks.strong[0].0.saturating_sub(peaks.period_ms - step)
        } else {
            0
        };
        let onset = detect_step_onset_ms(target, peaks.period_ms)
            .saturating_sub(detect_step_onset_ms(samples, peaks.period_ms));
        (samples, peaks, step, offset, onset)
    };
    let period_ms = peaks.period_ms;
    let ruler = Ruler {
        period_ms,
        step_ms,
        tick_rate_hz: WORK_RATE / step_ms as u32,
        period_ticks: period_ms / step_ms,
        ascending_pulses: peaks.strong.len(),
        ascending_linear_r: peaks.linear_r,
        trailing_small_pulses: peaks.small_count,
        ruler_offset_ms,
        baseline: peaks.baseline,
        slope_per_step: peaks.slope_per_step,
    };
    let cal = calibrate(
        samples,
        ruler_offset_ms,
        period_ms,
        step_ms,
        ruler.ascending_pulses,
    )?;
    let mut fit = deconvolve(target, &cal, target_offset_ms)?;
    // The kernel fit handles sub-sample shifts. Move the grid for whole milliseconds.
    for _ in 0..2 {
        let next = target_offset_ms.saturating_add_signed(-fit.sub_ms_shift.round() as isize);
        if next == target_offset_ms {
            break;
        }
        target_offset_ms = next;
        fit = deconvolve(target, &cal, next)?;
    }
    let dc_shift_bytes = (fit.baseline - cal.baseline) / ruler.slope_per_step;
    let (cells, bounds) = segment_cells(&fit.raw_values);
    // Exclude nearby peaks inside the matched filter's half-window.
    let &end = bounds
        .first()
        .ok_or_else(|| UfscError::Calibration("no CRLF boundary in pulse train".into()))?;
    // The later lines test the layout, so take the stride from the earlier ones.
    let split = bounds[bounds.len() / 2];
    let min_lag = SHORT_HALF_MS.div_ceil(step_ms);
    let mut stride = find_stride(&cells[..split], min_lag, ruler.period_ticks)?;
    stride.second_half_lag = find_stride(&cells[split..], min_lag, ruler.period_ticks)
        .ok()
        .map(|s| s.fundamental_lag);
    let first_char_index = opening_offset(&cells[..end], stride.filler_stride)?;
    let train = restore(fit, first_char_index, stride.filler_stride)?;
    let poem = decode(
        &train,
        first_char_index,
        stride.filler_stride,
        cells[split].tick,
    )?;
    Ok(Reading {
        ruler,
        target_offset_ms,
        stride,
        first_char_index,
        dc_shift_bytes,
        poem,
    })
}
