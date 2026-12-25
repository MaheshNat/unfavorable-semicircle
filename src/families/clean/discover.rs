use super::{codepages, fold_left_table, odd_cycle, score_cycles, sharp_phases, CodepageMatch};
use crate::error::{Result, UfscError};
use crate::signal::{
    self, adjacent_sums, autocorrelation_fft, pcm_to_u8_level, power_spectrum_fft,
};
use crate::transforms::{byte_to_printable, is_printable_ascii};
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::TAU;

#[derive(Serialize)]
pub struct Clock {
    pub clock_hz: u32,
    pub in_band_energy_ratio: f64,
    pub fundamental_lag: usize,
    pub lag_r: f64,
}

#[derive(Serialize)]
pub struct Clean {
    pub right: RightChannel,
    pub left: LeftChannel,
}

fn find_fundamental_lag(ac: &[f64], lo: usize, hi: usize, min_frac: f64) -> (usize, f64) {
    let hi_clamped = hi.min(ac.len().saturating_sub(1));
    if lo >= hi_clamped {
        return (lo, 0.0);
    }
    let max_r = ac[lo..=hi_clamped]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let target = min_frac * max_r;
    for lag in lo..=hi_clamped {
        let v = ac[lag];
        let left_ok = lag == lo || v >= ac[lag - 1];
        let right_ok = lag == hi_clamped || v >= ac[lag + 1];
        if v >= target && left_ok && right_ok {
            return (lag, v);
        }
    }
    (lo, max_r)
}

fn spectral_in_band_ratio(
    power: &[f64],
    n_fft: usize,
    sample_rate: f64,
    low_hz: f64,
    nyquist_hz: f64,
    ceil_hz: f64,
) -> f64 {
    let bin_hz = sample_rate / n_fft as f64;
    let b_lo = (low_hz / bin_hz).ceil() as usize;
    let b_nyq = ((nyquist_hz / bin_hz).floor() as usize).min(power.len().saturating_sub(1));
    let b_ceil = ((ceil_hz / bin_hz).floor() as usize).min(power.len().saturating_sub(1));
    if b_lo >= b_ceil || b_lo > b_nyq {
        return 0.0;
    }
    let e_in: f64 = power[b_lo..=b_nyq].iter().sum();
    let e_tot: f64 = power[b_lo..=b_ceil].iter().sum();
    if e_tot <= 1e-18 {
        0.0
    } else {
        e_in / e_tot
    }
}

fn sample_levels(pcm: &[f32], rate: u32, clock_hz: f64, phase: f64) -> Vec<f64> {
    let step = f64::from(rate) / clock_hz;
    if pcm.len() < 2 || phase >= (pcm.len() - 1) as f64 {
        return Vec::new();
    }
    let n = (((pcm.len() - 1) as f64 - phase) / step).floor() as usize + 1;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let t = phase + k as f64 * step;
        out.push(pcm_to_u8_level(signal::sample_linear(pcm, t)));
    }
    out
}

pub fn discover(left: &[f32], right: &[f32], rate: u32) -> Result<Clean> {
    let (right_res, left_res) = rayon::join(|| clean_right(right, rate), || clean_left(left, rate));
    Ok(Clean {
        right: right_res?,
        left: left_res?,
    })
}

impl Clean {
    pub fn passed(&self) -> bool {
        self.right.passed() && self.left.passed()
    }
}

#[derive(Serialize)]
pub struct RightChannel {
    pub clock_hz: u32,
    pub unit_len: usize,
    pub unit_r: f64,
    pub cycle_len: usize,
    pub cycle_r: f64,
    pub unit_text: String,
    pub unit_codes: Vec<i32>,
    pub complete_cycles: usize,
    pub min_cycle_r: f64,
    pub max_shift_one_r: f64,
    pub max_reversed_r: f64,
    pub clock_sweep: Vec<Clock>,
}

impl RightChannel {
    /// The worst cycle must match the average better than the best cycle
    /// does when shifted one character or reversed, and the unit must be text.
    fn passed(&self) -> bool {
        self.min_cycle_r >= 0.99
            && self.min_cycle_r > self.max_shift_one_r
            && self.min_cycle_r > self.max_reversed_r
            && self.unit_codes.iter().all(|&c| is_printable_ascii(c))
    }
}

fn windowed_power_spectrum(pcm: &[f32]) -> (Vec<f64>, usize) {
    let n = pcm.len().min(131_072);
    let slice = &pcm[..n];
    let mu = slice.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let inv = 1.0 / (n - 1) as f64;
    let windowed: Vec<f64> = slice
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let w = 0.5 * (1.0 - (TAU * i as f64 * inv).cos());
            (f64::from(v) - mu) * w
        })
        .collect();
    power_spectrum_fft(&windowed)
}

// A harmonic can correlate just as well as the byte clock. Take the
// lowest rate that retains the signal band and has a strong repeat.
fn clock_sweep(samples: &[f32], rate: u32, band: (f64, f64), lags: (usize, usize)) -> Vec<Clock> {
    let (power, n_fft) = windowed_power_spectrum(samples);
    (1..=10u32)
        .into_par_iter()
        .map(|n| n * 50)
        .map(|hz| {
            let in_band_energy_ratio = spectral_in_band_ratio(
                &power,
                n_fft,
                f64::from(rate),
                band.0,
                f64::from(hz) / 2.0,
                band.1,
            );
            let adj = adjacent_sums(&sample_levels(samples, rate, f64::from(hz), 0.0));
            let hi = lags.1.min(adj.len() / 2);
            let lo = lags.0.min(hi.saturating_sub(1));
            let ac = autocorrelation_fft(&adj, hi);
            let (fundamental_lag, lag_r) = find_fundamental_lag(&ac, lo, hi, 0.95);
            Clock {
                clock_hz: hz,
                in_band_energy_ratio,
                fundamental_lag,
                lag_r,
            }
        })
        .collect()
}

fn choose_clock(sweep: &[Clock], min_energy: f64) -> Result<&Clock> {
    let strongest = sweep
        .iter()
        .max_by(|a, b| a.lag_r.total_cmp(&b.lag_r))
        .ok_or_else(|| UfscError::Calibration("no CLEAN clock candidates".into()))?;
    Ok(sweep
        .iter()
        .find(|c| c.in_band_energy_ratio >= min_energy && c.lag_r >= 0.95 * strongest.lag_r)
        .unwrap_or(strongest))
}

fn invert_clean_right_phase(
    right: &[f32],
    rate: u32,
    clock_hz: u32,
    unit_len: usize,
    cycle_len: usize,
    active_end: usize,
    phase: usize,
) -> Option<(f64, Vec<f64>, Vec<i32>, usize)> {
    let series = sample_levels(right, rate, f64::from(clock_hz), phase as f64);
    let adj = adjacent_sums(&series[..active_end.min(series.len())]);
    let scan_limit = adj.len().min(cycle_len).saturating_sub(2 * unit_len);
    if scan_limit <= unit_len * 4 || unit_len % 2 == 0 {
        return None;
    }
    let errs: Vec<f64> = (0..scan_limit)
        .map(|i| {
            (0..unit_len)
                .map(|j| (adj[i + j] - adj[i + unit_len + j]).abs())
                .sum::<f64>()
                / unit_len as f64
        })
        .collect();
    let clean_thresh = (signal::median(&errs) * 2.5).max(4.0);
    let mut best_run_start = 0usize;
    let mut best_run_len = 0usize;
    let mut cur = 0usize;
    while cur < errs.len() {
        if errs[cur] > clean_thresh {
            cur += 1;
            continue;
        }
        let start = cur;
        while cur < errs.len() && errs[cur] <= clean_thresh {
            cur += 1;
        }
        if cur - start > best_run_len {
            best_run_len = cur - start;
            best_run_start = start;
        }
    }
    let interior_start = best_run_start + unit_len;
    let interior_end = (best_run_start + best_run_len).saturating_sub(unit_len);
    if interior_end <= interior_start + 5 * unit_len {
        return None;
    }
    let aligned: Vec<usize> = (interior_start..interior_end).step_by(unit_len).collect();

    let (mut unit, rmse) = odd_cycle(&series, &aligned, unit_len);
    let word = longest_word_start(&unit);
    unit.rotate_left(word);
    Some((rmse, series, unit, best_run_start))
}

fn measure_clean_right_cycles(
    series: &[f64],
    start_offset: usize,
    complete_cycles: usize,
    cycle_len: usize,
) -> (f64, f64, f64, f64) {
    let mut tmpl = vec![0.0_f64; cycle_len];
    for c in 1..complete_cycles {
        let off = start_offset + c * cycle_len;
        for j in 0..cycle_len {
            tmpl[j] += series[off + j];
        }
    }
    let denom = (complete_cycles - 1) as f64;
    for v in &mut tmpl {
        *v /= denom;
    }
    score_cycles(series, start_offset, complete_cycles, &tmpl)
}

fn clean_right(right: &[f32], rate: u32) -> Result<RightChannel> {
    let sr = f64::from(rate);
    let active_start = right.iter().position(|&v| v.abs() > 0.03).unwrap_or(0);
    let interior_start = (active_start + rate as usize).min(right.len());
    let active_slice = &right[interior_start..];
    let probe_samples = active_slice.len().min((rate as usize) * 15);
    if probe_samples < 65_536 {
        return Err(UfscError::InsufficientSamples {
            required: 65_536,
            actual: active_slice.len(),
        });
    }
    let clock_sweep = clock_sweep(&active_slice[..probe_samples], rate, (5.0, 400.0), (5, 64));
    let chosen = choose_clock(&clock_sweep, 0.96)?;
    let clock_hz = chosen.clock_hz;
    let unit_len = chosen.fundamental_lag;
    let unit_r = chosen.lag_r;

    let full_coarse = sample_levels(right, rate, f64::from(clock_hz), 0.0);
    let active_end = full_coarse
        .iter()
        .rposition(|&v| (v - 128.0).abs() > 4.0)
        .map_or(0, |idx| idx + 1);
    if active_end < 20_000 {
        return Err(UfscError::InsufficientSamples {
            required: 20_000,
            actual: active_end,
        });
    }
    let adj_full = adjacent_sums(&full_coarse[..active_end]);
    let ac_macro = autocorrelation_fft(&adj_full, 20_000);
    let (cycle_len, cycle_r) = (5_000..=20_000.min(ac_macro.len().saturating_sub(1)))
        .map(|lag| (lag, ac_macro[lag]))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| UfscError::Calibration("failed to discover CLEAN macro cycle".to_owned()))?;

    let sharp_phases = sharp_phases(right, sr / f64::from(clock_hz), unit_len, 0, active_end);
    let (_, best_series, best_unit, best_block_start) = sharp_phases
        .into_par_iter()
        .filter_map(|phase| {
            invert_clean_right_phase(
                right, rate, clock_hz, unit_len, cycle_len, active_end, phase,
            )
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or_else(|| {
            UfscError::Calibration(format!(
                "failed to invert CLEAN Right unit (clock={clock_hz}Hz, unit_len={unit_len})"
            ))
        })?;

    let active = active_end.min(best_series.len());
    let complete_cycles = active.saturating_sub(best_block_start) / cycle_len;
    if complete_cycles < 2 {
        return Err(UfscError::Calibration(
            "CLEAN Right does not repeat a full cycle".to_owned(),
        ));
    }
    let (min_cycle_r, _, max_shift_one_r, max_reversed_r) =
        measure_clean_right_cycles(&best_series, best_block_start, complete_cycles, cycle_len);

    Ok(RightChannel {
        clock_hz,
        unit_len,
        unit_r,
        cycle_len,
        cycle_r,
        unit_text: best_unit.iter().map(|&b| byte_to_printable(b)).collect(),
        unit_codes: best_unit,
        complete_cycles,
        min_cycle_r,
        max_shift_one_r,
        max_reversed_r,
        clock_sweep,
    })
}

fn longest_word_start(unit: &[i32]) -> usize {
    let n = unit.len();
    let is_alpha = |b| u8::try_from(b).is_ok_and(|v| v.is_ascii_alphabetic());
    let mut best_start = 0usize;
    let mut best_len = 0usize;
    for i in 0..n {
        if is_alpha(unit[i]) && !is_alpha(unit[(i + n - 1) % n]) {
            let mut len = 0usize;
            while len < n && is_alpha(unit[(i + len) % n]) {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_start = i;
            }
        }
    }
    best_start
}

#[derive(Serialize)]
pub struct LeftChannel {
    pub clock_hz: u32,
    pub loop_len: usize,
    pub loop_r: f64,
    pub ascii_offset: usize,
    pub winner: CodepageMatch,
    pub candidates: Vec<CodepageMatch>,
    pub clock_sweep: Vec<Clock>,
}

impl LeftChannel {
    /// Candidates are ranked by correlation, so the lead is checked on a second
    /// measure: how many levels round to the exact byte.
    fn passed(&self) -> bool {
        self.winner.adj_r > 0.99
            && self
                .candidates
                .iter()
                .all(|c| self.winner.exact_levels > c.exact_levels)
    }
}

fn clean_left(left: &[f32], rate: u32) -> Result<LeftChannel> {
    let sr = f64::from(rate);
    let active_end = left
        .iter()
        .rposition(|&v| v.abs() > 0.03)
        .map_or(0, |idx| idx + 1);
    let tail_samples = (rate as usize) * 60;
    if active_end < 65_536 {
        return Err(UfscError::InsufficientSamples {
            required: 65_536,
            actual: active_end,
        });
    }
    let tail_start = active_end.saturating_sub(tail_samples);
    let tail = &left[tail_start..active_end];
    let clock_sweep = clock_sweep(tail, rate, (2.0, 300.0), (100, 2_500));
    let chosen = choose_clock(&clock_sweep, 0.97)?;
    let clock_hz = chosen.clock_hz;
    let loop_len = chosen.fundamental_lag;
    let loop_r = chosen.lag_r;
    let step = sr / f64::from(clock_hz);

    let fold = fold_left_table(tail, step, loop_len, 0)?;
    let ascii_offset = (fold.anchor_sample / step).round() as usize % loop_len;
    let mut candidates = Vec::from(codepages(&fold.raw_upper, &fold.adj_upper));
    candidates.sort_by(|a, b| b.adj_r.total_cmp(&a.adj_r));
    let winner = candidates.remove(0);

    Ok(LeftChannel {
        clock_hz,
        loop_len,
        loop_r,
        ascii_offset,
        winner,
        candidates,
        clock_sweep,
    })
}

#[cfg(test)]
mod tests {
    use super::super::CP865;
    use super::*;

    const RATE: u32 = 6_000;
    const SECONDS: usize = 105;

    // Play one byte per tick, band-limited like a resampled recording.
    fn play(bytes: &[u8], clock_hz: usize) -> Vec<f32> {
        const REACH: usize = 8;
        let step = RATE as usize / clock_hz;
        let kernel: Vec<Vec<f64>> = (0..step)
            .map(|phase| {
                (0..2 * REACH)
                    .map(|k| {
                        let t = std::f64::consts::PI
                            * (phase as f64 / step as f64 + REACH as f64 - 1.0 - k as f64);
                        let sinc = |x: f64| if x == 0.0 { 1.0 } else { x.sin() / x };
                        sinc(t) * sinc(t / REACH as f64)
                    })
                    .collect()
            })
            .collect();
        (0..SECONDS * RATE as usize)
            .map(|i| {
                let at = i / step + bytes.len();
                let level: f64 = kernel[i % step]
                    .iter()
                    .enumerate()
                    .map(|(k, w)| {
                        let byte = bytes[(at + k + 1 - REACH) % bytes.len()];
                        w * (f64::from(byte) - 128.0)
                    })
                    .sum();
                (level / 128.0) as f32
            })
            .collect()
    }

    // One cycle: the unit over and over, then a longer line.
    fn status(unit: &[u8; 15]) -> Vec<f32> {
        let mut cycle = unit.repeat(699);
        cycle.extend(b"~~all doors shut~");
        play(&cycle, 300)
    }

    // Every code from 2 up with CR and LF, the top half through `upper`.
    fn table(upper: &[u8]) -> Vec<f32> {
        let loop_bytes: Vec<u8> = (2..128u8)
            .chain(upper.iter().copied())
            .flat_map(|c| [c, b'\r', b'\n'])
            .collect();
        play(&loop_bytes, 100)
    }

    #[test]
    fn reads_the_status_line_and_names_the_table() -> Result<()> {
        let data = discover(&table(&CP865), &status(b"lantern~!~wait~"), RATE)?;
        assert_eq!(data.right.unit_text, "lantern~!~wait~");
        assert_eq!(data.right.cycle_len, 10_502);
        assert_eq!(data.left.winner.name, "CP865");
        assert!(data.passed());
        Ok(())
    }

    #[test]
    fn rejects_bytes_that_are_not_text_and_a_table_that_fits_no_candidate() -> Result<()> {
        let mut unit = *b"lantern~!~wait~";
        unit.iter_mut().for_each(|b| *b += 100);
        let mut shuffled = CP865;
        shuffled.rotate_left(40);
        let data = discover(&table(&shuffled), &status(&unit), RATE)?;
        assert!(!data.right.passed());
        assert!(!data.left.passed());
        Ok(())
    }
}
