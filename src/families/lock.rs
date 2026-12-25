use crate::error::{Result, UfscError};
use crate::signal::{autocorrelation_fft, downsample_box, pearson_r};
use crate::LOCK_RATE;
use rayon::prelude::*;
use serde::Serialize;

// Name, start and end in seconds, and row spacing in 48 kHz samples.
type Table = (&'static str, f64, f64, usize);

// The first two tables belong to Unity, the font to DOOM3.exe. The search
// never sees the spacings. They are only compared with what it finds.
pub const TABLES: [Table; 3] = [
    ("openssl_24b", 824.25, 838.53, 768),
    ("hlsl_164b", 981.25, 991.52, 5_248),
    ("simplex_font", 1_519.87, 1_548.86, 14_649),
];

#[derive(Serialize)]
pub struct Band {
    name: &'static str,
    start_s: f64,
    end_s: f64,
    lag_ms: f64,
    lag_samples: usize,
    left_r: f64,
    right_control_r: f64,
    control_checked: bool,
    pub passed: bool,
}

pub fn check_lock(left: &[f32], right: &[f32]) -> Result<Vec<Band>> {
    let rate = f64::from(LOCK_RATE);
    let mut bands = Vec::new();
    let carrier = ("hs_icon_375hz", 5.0, 25.0, 128);
    for (name, start_s, end_s, lag_samples) in std::iter::once(carrier).chain(TABLES) {
        let start = (start_s * rate).round() as usize;
        let end = (end_s * rate).round() as usize;
        let available = left.len().min(right.len());
        if end > available {
            return Err(UfscError::InsufficientSamples {
                required: end,
                actual: available,
            });
        }
        let at_lag = |track: &[f32]| {
            pearson_r(
                &track[start..end - lag_samples],
                &track[start + lag_samples..end],
            )
        };
        let left_r = at_lag(left);
        let right_control_r = at_lag(right);
        // The right channel repeats at the icon's lag too, so it can't
        // serve as a control there.
        let control_checked = name != carrier.0;
        bands.push(Band {
            name,
            start_s,
            end_s,
            lag_ms: lag_samples as f64 / rate * 1_000.0,
            lag_samples,
            left_r,
            right_control_r,
            control_checked,
            passed: left_r > 0.40 && (!control_checked || right_control_r.abs() < 0.15),
        });
    }
    Ok(bands)
}

#[derive(Serialize)]
pub struct Region {
    pub start_s: f64,
    pub end_s: f64,
    pub lag_ms: f64,
    pub lag_samples: usize,
    pub left_r: f64,
    pub right_control_r: f64,
    pub window_hits: usize,
}

/// The row spacing found over a table's time span, beside the reference.
#[derive(Serialize)]
pub struct Spacing {
    pub name: &'static str,
    pub reference_samples: usize,
    /// The lag where neighboring rows agree best.
    pub strongest_lag_samples: usize,
    /// The lag where all the rows agree best.
    pub found_samples: usize,
    pub tolerance_samples: usize,
    /// How much of the sound survives averaging the rows, and the most
    /// that survives on the right over the same lags.
    pub left_kept: f64,
    pub right_control_kept: f64,
    pub matches: bool,
}

#[derive(Serialize)]
pub struct Lock {
    pub duration_s: f64,
    pub windows_scanned: usize,
    pub spacings: Vec<Spacing>,
    pub regions: Vec<Region>,
}

const MIN_LEFT_R: f64 = 0.45;
const MAX_RIGHT_R: f64 = 0.15;
// Lags within one part in 30 count as the same repeat.
const SAME_LAG: usize = 30;
// The spacing search moves one sample at a time, and the references are
// rounded to whole samples.
const SPACING_TOLERANCE: usize = 1;

fn scan_lock_window(
    left: &[f64],
    right: &[f64],
    min_lag: usize,
    max_lag: usize,
) -> Option<(usize, f64)> {
    let l = autocorrelation_fft(left, max_lag);
    let lags = min_lag..=max_lag;
    // Most windows have no strong repeat. Only transform the control
    // channel when there's a left-channel peak to check.
    if !lags.clone().any(|k| l[k] > MIN_LEFT_R) {
        return None;
    }
    let r = autocorrelation_fft(right, max_lag);
    let candidate = |&k: &usize| l[k] > MIN_LEFT_R && r[k].abs() < MAX_RIGHT_R;
    let strongest = lags
        .filter(candidate)
        .max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a)))?;
    // A harmonic can be stronger than its fundamental.
    for divisor in [4, 3, 2] {
        let center = strongest / divisor;
        if center < min_lag {
            continue;
        }
        let lo = center.saturating_sub(2).max(min_lag);
        let hi = (center + 2).min(max_lag);
        if let Some(k) = (lo..=hi)
            .filter(candidate)
            .filter(|&k| l[k] >= 0.78 * l[strongest])
            .max_by(|&a, &b| l[a].total_cmp(&l[b]))
        {
            return Some((k, l[k]));
        }
    }
    Some((strongest, l[strongest]))
}

impl Region {
    pub fn left_only(&self) -> bool {
        self.left_r > MIN_LEFT_R && self.right_control_r.abs() < MAX_RIGHT_R
    }
}

fn refine_lock_region(
    left: &[f32],
    right: &[f32],
    sr: f64,
    ds: usize,
    region: (f64, f64, usize, usize),
) -> Region {
    let (start_s, end_s, lag_ds, window_hits) = region;
    let shared_len = left.len().min(right.len());
    let i0 = (start_s * sr).round() as usize;
    let i1 = ((end_s * sr).round() as usize).min(shared_len);
    let center = lag_ds * ds;
    let rad = 2 * ds;
    let lo = center.saturating_sub(rad).max(1);
    let hi = (center + rad).min(i1.saturating_sub(i0 + 2));
    let l_win = &left[i0..i1];
    let r_win = &right[i0..i1];
    let mut best_lag = center;
    let mut best_l = f64::NEG_INFINITY;
    for lag in lo..=hi {
        let rl = pearson_r(&l_win[..l_win.len() - lag], &l_win[lag..]);
        if rl > best_l {
            best_l = rl;
            best_lag = lag;
        }
    }
    Region {
        start_s,
        end_s,
        lag_ms: 1_000.0 * best_lag as f64 / sr,
        lag_samples: best_lag,
        left_r: best_l,
        right_control_r: pearson_r(&r_win[..r_win.len() - best_lag], &r_win[best_lag..]),
        window_hits,
    }
}

// The share of the variance left after averaging every row.
fn kept(track: &[f32], lag: usize) -> f64 {
    let mut sums = vec![0.0; lag];
    let (mut total, mut squares) = (0.0, 0.0);
    for row in track.chunks_exact(lag) {
        for (sum, &v) in sums.iter_mut().zip(row) {
            let v = f64::from(v);
            *sum += v;
            total += v;
            squares += v * v;
        }
    }
    let rows = (track.len() / lag) as f64;
    let level = total * total / (rows * lag as f64);
    let variance = squares - level;
    if variance <= 1e-18 {
        return 0.0;
    }
    (sums.iter().map(|s| s * s).sum::<f64>() / rows - level) / variance
}

fn best_kept(track: &[f32], around: usize) -> (usize, f64) {
    let reach = around / SAME_LAG;
    (around - reach..=around + reach)
        .into_par_iter()
        .map(|lag| (lag, kept(track, lag)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((around, 0.0))
}

// Both programs play at once, so a multiple of one table's spacing can
// land near the other's and pull the strongest lag away from it. That
// drifts out of step over many rows, so average them all.
fn measure_spacing(
    left: &[f32],
    right: &[f32],
    sr: f64,
    regions: &[Region],
    table: &Table,
) -> Option<Spacing> {
    let &(name, begin, end, reference_samples) = table;
    // Identify the table by its time span, leaving the lag free.
    let region = regions
        .iter()
        .filter(|r| r.start_s <= begin && r.end_s >= end && r.left_only())
        .max_by(|a, b| a.left_r.total_cmp(&b.left_r))?;
    let from = (region.start_s * sr).round() as usize;
    let to = ((region.end_s * sr).round() as usize).min(left.len().min(right.len()));
    let (found_samples, left_kept) = best_kept(&left[from..to], region.lag_samples);
    let (_, right_control_kept) = best_kept(&right[from..to], region.lag_samples);
    Some(Spacing {
        name,
        reference_samples,
        strongest_lag_samples: region.lag_samples,
        found_samples,
        tolerance_samples: SPACING_TOLERANCE,
        left_kept,
        right_control_kept,
        matches: found_samples.abs_diff(reference_samples) <= SPACING_TOLERANCE
            && left_kept > right_control_kept,
    })
}

pub fn discover(left: &[f32], right: &[f32], rate: u32, tables: &[Table]) -> Result<Lock> {
    let shared_len = left.len().min(right.len());
    let sr = f64::from(rate);
    let duration_s = shared_len as f64 / sr;
    let win_secs = 15.0_f64;
    let step_secs = 5.0_f64;
    if duration_s < win_secs {
        return Err(UfscError::InsufficientSamples {
            required: (win_secs * sr) as usize,
            actual: shared_len,
        });
    }

    let ds = 4usize;
    let sr_ds = sr / ds as f64;
    let (l_ds, r_ds) = rayon::join(
        || downsample_box(&left[..shared_len], ds),
        || downsample_box(&right[..shared_len], ds),
    );

    let win_len = (win_secs * sr_ds).round() as usize;
    let step_len = (step_secs * sr_ds).round() as usize;
    let min_lag_ds = (0.008 * sr_ds).round().max(4.0) as usize;
    let max_lag_ds = (0.350 * sr_ds).round().min((win_len / 2) as f64) as usize;

    let starts: Vec<usize> = (0..=l_ds.len().saturating_sub(win_len))
        .step_by(step_len.max(1))
        .collect();
    let windows_scanned = starts.len();

    let raw_hits: Vec<(f64, f64, usize, f64)> = starts
        .par_iter()
        .filter_map(|&s0| {
            let (fund_lag, fund_l) = scan_lock_window(
                &l_ds[s0..s0 + win_len],
                &r_ds[s0..s0 + win_len],
                min_lag_ds,
                max_lag_ds,
            )?;
            Some((
                s0 as f64 / sr_ds,
                (s0 + win_len) as f64 / sr_ds,
                fund_lag,
                fund_l,
            ))
        })
        .collect();

    let mut merged: Vec<(f64, f64, usize, f64, usize)> = Vec::new();
    for (s0, s1, lag_ds, rl) in raw_hits {
        if let Some(last) = merged.last_mut() {
            let lag_close = lag_ds.abs_diff(last.2) <= (last.2 / SAME_LAG).max(2);
            let time_close = s0 <= last.1 + step_secs;
            if lag_close && time_close {
                last.1 = last.1.max(s1);
                last.4 += 1;
                if rl > last.3 {
                    last.2 = lag_ds;
                    last.3 = rl;
                }
                continue;
            }
        }
        merged.push((s0, s1, lag_ds, rl, 1));
    }

    let regions: Vec<Region> = merged
        .into_par_iter()
        .map(|(s0, s1, lag_ds, _, hits)| {
            refine_lock_region(left, right, sr, ds, (s0, s1, lag_ds, hits))
        })
        .collect();

    let spacings = tables
        .iter()
        .filter_map(|table| measure_spacing(left, right, sr, &regions, table))
        .collect();

    Ok(Lock {
        duration_s,
        windows_scanned,
        spacings,
        regions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 8_000;
    const ROW: usize = 1_000;
    // Nineteen of these make 988, close to one row.
    const SHORT_LOOP: usize = 52;

    fn noise(seed: u32, len: usize) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 16) as f32 / 32_768.0 - 1.0
            })
            .collect()
    }

    // Thirty seconds of one repeated row under a shorter loop and hiss.
    fn tracks() -> [Vec<f32>; 2] {
        let len = 30 * RATE as usize;
        let smooth = |xs: Vec<f32>| -> Vec<f32> {
            (0..xs.len())
                .map(|i| (0..24).map(|k| xs[(i + k) % xs.len()]).sum::<f32>() / 5.0)
                .collect()
        };
        let (row, short) = (smooth(noise(1, ROW)), noise(2, SHORT_LOOP));
        let (hiss, right) = (noise(3, len), noise(4, len));
        let left = (0..len)
            .map(|i| row[i % ROW] + 0.9 * short[i % SHORT_LOOP] + 0.3 * hiss[i])
            .collect();
        [left, right]
    }

    fn spacing(reference: usize) -> Spacing {
        let [left, right] = tracks();
        let table = ("table", 5.0, 25.0, reference);
        let mut found = discover(&left, &right, RATE, &[table]).unwrap();
        found.spacings.remove(0)
    }

    #[test]
    fn finds_the_row_spacing_under_a_second_loop() {
        let found = spacing(ROW);
        assert_ne!(found.strongest_lag_samples, ROW);
        assert_eq!(found.found_samples, ROW);
        assert!(found.matches);
    }

    #[test]
    fn rejects_a_near_miss_spacing() {
        for reference in [988, ROW - 2, ROW + 2] {
            assert!(!spacing(reference).matches);
        }
    }

    #[test]
    fn finds_no_table_in_noise() {
        let len = 30 * RATE as usize;
        let table = ("table", 5.0, 25.0, ROW);
        let found = discover(&noise(5, len), &noise(6, len), RATE, &[table]).unwrap();
        assert!(found.spacings.is_empty());
    }
}
