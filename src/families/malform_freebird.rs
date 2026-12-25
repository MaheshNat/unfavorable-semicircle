use crate::error::{Result, UfscError};
use crate::signal::{fft_radix2, median, pearson_r};
use serde::Serialize;

/// Working sample rate for three-way cancellation and burst unmasking.
pub const RATE: u32 = 11_025;

/// Carrier-alignment window after the opening 0..22 s residual bursts.
const CARRIER_START_S: usize = 25;
const CARRIER_END_S: usize = 85;
const BURST_WINDOW_END_S: usize = 22;
const MAX_LAG_S: usize = 2;
const EXPECTED_BURSTS: usize = 9;
const BURST_THRESHOLD_DB: f64 = 25.0;

#[derive(Serialize)]
pub struct PairCancellation {
    pub lag_samples: isize,
    pub lag_ms: f64,
    pub pearson_r: f64,
    pub scale_alpha: f64,
    pub cancellation_db: f64,
}

#[derive(Serialize)]
pub struct Burst {
    pub start_s: f64,
    pub end_s: f64,
    pub peak_snr_db: f64,
}

#[derive(Serialize)]
pub struct MalformFreebirdReport {
    pub sample_rate_hz: u32,
    pub malform_vs_fond_r: PairCancellation,
    pub malform_vs_fond_l_control: PairCancellation,
    pub malform_vs_fond_r_reversed_control: PairCancellation,
    pub malform_vs_fend5_lag_samples: isize,
    pub fond_r_vs_fend5_lag_samples: isize,
    pub three_way_closure_samples: isize,
    pub residual_floor_rms: f64,
    pub bursts_0_to_22s: Vec<Burst>,
    pub late_window_bursts_25_to_85s: usize,
    pub control_fond_l_bursts_0_to_22s: usize,
    pub note: &'static str,
}

impl MalformFreebirdReport {
    pub fn passed(&self) -> bool {
        // Because both tracks share a symmetric 100 Hz click train, reversing
        // FOND 0 R still aligns partially with the periodic clicks (~0.65), so
        // forward must clear reversed by a wide correlation and cancellation margin.
        self.malform_vs_fond_r.pearson_r > 0.98
            && self.malform_vs_fond_r.cancellation_db <= -30.0
            && self.malform_vs_fond_l_control.pearson_r.abs() < 0.15
            && self.malform_vs_fond_r.pearson_r
                >= self.malform_vs_fond_r_reversed_control.pearson_r + 0.20
            && self.malform_vs_fond_r.cancellation_db
                <= self.malform_vs_fond_r_reversed_control.cancellation_db - 10.0
            && self.three_way_closure_samples.unsigned_abs() <= 1
            && self.bursts_0_to_22s.len() == EXPECTED_BURSTS
            && self
                .bursts_0_to_22s
                .iter()
                .all(|b| b.peak_snr_db >= BURST_THRESHOLD_DB)
            && self.late_window_bursts_25_to_85s == 0
            && self.control_fond_l_bursts_0_to_22s == 0
    }
}

/// Finds the lag in `[-max_lag, +max_lag]` maximizing `|xcorr(a, b)|` via FFT.
fn best_lag_fft(a: &[f32], b: &[f32], max_lag: usize) -> Result<isize> {
    let n_min = a.len().min(b.len());
    if n_min <= 2 * max_lag + 16 {
        return Err(UfscError::InsufficientSamples {
            required: 2 * max_lag + 17,
            actual: n_min,
        });
    }
    let a = &a[..n_min];
    let b = &b[..n_min];
    let mean_a = a.iter().map(|&v| f64::from(v)).sum::<f64>() / n_min as f64;
    let mean_b = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n_min as f64;
    let fft_len = (2 * n_min).next_power_of_two();

    let mut re_a = vec![0.0_f64; fft_len];
    let mut im_a = vec![0.0_f64; fft_len];
    let mut re_b = vec![0.0_f64; fft_len];
    let mut im_b = vec![0.0_f64; fft_len];
    for i in 0..n_min {
        re_a[i] = f64::from(a[i]) - mean_a;
        re_b[i] = f64::from(b[i]) - mean_b;
    }
    fft_radix2(&mut re_a, &mut im_a, false);
    fft_radix2(&mut re_b, &mut im_b, false);
    // Multiply A * conj(B)
    for i in 0..fft_len {
        let ra = re_a[i];
        let ia = im_a[i];
        let rb = re_b[i];
        let ib = im_b[i];
        re_a[i] = ra * rb + ia * ib;
        im_a[i] = ia * rb - ra * ib;
    }
    fft_radix2(&mut re_a, &mut im_a, true);

    let mut best_lag = 0_isize;
    let mut best_val = f64::NEG_INFINITY;
    for lag in -(max_lag as isize)..=(max_lag as isize) {
        let idx = if lag >= 0 {
            lag as usize
        } else {
            fft_len - lag.unsigned_abs()
        };
        let v = re_a[idx].abs();
        if v > best_val {
            best_val = v;
            best_lag = lag;
        }
    }
    Ok(best_lag)
}

fn align_slices<'a>(a: &'a [f32], b: &'a [f32], lag: isize) -> (&'a [f32], &'a [f32]) {
    let shift = lag.unsigned_abs();
    if lag >= 0 {
        let len = a.len().saturating_sub(shift).min(b.len());
        (&a[shift..shift + len], &b[..len])
    } else {
        let len = b.len().saturating_sub(shift).min(a.len());
        (&a[..len], &b[shift..shift + len])
    }
}

fn measure_pair(a: &[f32], b: &[f32], rate: u32, max_lag: usize) -> Result<PairCancellation> {
    let lag = best_lag_fft(a, b, max_lag)?;
    let (xa, yb) = align_slices(a, b, lag);
    let r = pearson_r(xa, yb);
    let mut dot_xy = 0.0_f64;
    let mut dot_yy = 0.0_f64;
    let mut dot_xx = 0.0_f64;
    for (&x, &y) in xa.iter().zip(yb) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot_xy += xf * yf;
        dot_yy += yf * yf;
        dot_xx += xf * xf;
    }
    let alpha = if dot_yy > 1e-18 { dot_xy / dot_yy } else { 0.0 };
    let res_power: f64 = xa
        .iter()
        .zip(yb)
        .map(|(&x, &y)| (f64::from(x) - alpha * f64::from(y)).powi(2))
        .sum();
    let ratio = if dot_xx > 1e-18 {
        (res_power / dot_xx).max(1e-15)
    } else {
        1.0
    };
    let cancellation_db = 10.0 * ratio.log10();
    Ok(PairCancellation {
        lag_samples: lag,
        lag_ms: 1_000.0 * lag as f64 / f64::from(rate),
        pearson_r: r,
        scale_alpha: alpha,
        cancellation_db,
    })
}

fn detect_bursts(residual: &[f32], rate: u32) -> (f64, Vec<Burst>, usize) {
    let step = (rate as usize / 10).max(1);
    let frames = residual.len() / step;
    let env: Vec<f64> = (0..frames)
        .map(|i| {
            let chunk = &residual[i * step..(i + 1) * step];
            let power: f64 = chunk.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            (power / chunk.len() as f64).sqrt()
        })
        .collect();
    let late_start = (CARRIER_START_S * 10).min(env.len());
    let late_end = (CARRIER_END_S * 10).min(env.len());
    let floor = if late_end > late_start {
        median(&env[late_start..late_end])
    } else {
        median(&env)
    }
    .max(1e-12);

    let extract = |lo: usize, hi: usize| -> Vec<Burst> {
        let mut out = Vec::new();
        let mut i = lo;
        while i < hi {
            let snr = 20.0 * (env[i] / floor).max(1e-12).log10();
            if snr >= BURST_THRESHOLD_DB {
                let start = i;
                let mut peak = snr;
                while i < hi {
                    let cur = 20.0 * (env[i] / floor).max(1e-12).log10();
                    if cur < BURST_THRESHOLD_DB {
                        break;
                    }
                    peak = peak.max(cur);
                    i += 1;
                }
                if i - start >= 2 {
                    out.push(Burst {
                        start_s: start as f64 / 10.0,
                        end_s: i as f64 / 10.0,
                        peak_snr_db: peak,
                    });
                }
            } else {
                i += 1;
            }
        }
        out
    };

    let early_end = (BURST_WINDOW_END_S * 10).min(env.len());
    let early = extract(0, early_end);
    let late = extract(late_start, late_end).len();
    (floor, early, late)
}

/// Verifies the three-way alignment closure between MAX_TEND MALFORM, FOND 0 R
/// and FEND 5, plus the 9 high-SNR opening bursts unmasked when the shared
/// carrier is subtracted.
pub fn analyze(
    malform: &[f32],
    fond_l: &[f32],
    fond_r: &[f32],
    fend5: &[f32],
    rate: u32,
) -> Result<MalformFreebirdReport> {
    let sr = rate as usize;
    let s0 = CARRIER_START_S * sr;
    let s1 = CARRIER_END_S * sr;
    let max_lag = MAX_LAG_S * sr;
    let min_len = malform
        .len()
        .min(fond_l.len())
        .min(fond_r.len())
        .min(fend5.len());
    if min_len < s1 {
        return Err(UfscError::InsufficientSamples {
            required: s1,
            actual: min_len,
        });
    }

    let m_win = &malform[s0..s1];
    let fr_win = &fond_r[s0..s1];
    let fl_win = &fond_l[s0..s1];
    let f5_win = &fend5[s0..s1];
    let fr_rev: Vec<f32> = fr_win.iter().rev().copied().collect();

    let malform_vs_fond_r = measure_pair(m_win, fr_win, rate, max_lag)?;
    let malform_vs_fond_l_control = measure_pair(m_win, fl_win, rate, max_lag)?;
    let malform_vs_fond_r_reversed_control = measure_pair(m_win, &fr_rev, rate, max_lag)?;
    let malform_vs_fend5_lag_samples = best_lag_fft(m_win, f5_win, max_lag)?;
    let fond_r_vs_fend5_lag_samples = best_lag_fft(fr_win, f5_win, max_lag)?;
    let three_way_closure_samples =
        malform_vs_fond_r.lag_samples + fond_r_vs_fend5_lag_samples - malform_vs_fend5_lag_samples;

    let full_end = s1.min(malform.len()).min(fond_r.len());
    let (ma, fa) = align_slices(
        &malform[..full_end],
        &fond_r[..full_end],
        malform_vs_fond_r.lag_samples,
    );
    let alpha = malform_vs_fond_r.scale_alpha as f32;
    let residual: Vec<f32> = ma.iter().zip(fa).map(|(&m, &f)| m - alpha * f).collect();
    let (residual_floor_rms, bursts_0_to_22s, late_window_bursts_25_to_85s) =
        detect_bursts(&residual, rate);

    let (mc, flc) = align_slices(
        &malform[..full_end],
        &fond_l[..full_end],
        malform_vs_fond_l_control.lag_samples,
    );
    let alpha_l = malform_vs_fond_l_control.scale_alpha as f32;
    let ctrl_residual: Vec<f32> = mc.iter().zip(flc).map(|(&m, &f)| m - alpha_l * f).collect();
    let (_, ctrl_bursts, _) = detect_bursts(&ctrl_residual, rate);

    Ok(MalformFreebirdReport {
        sample_rate_hz: rate,
        malform_vs_fond_r,
        malform_vs_fond_l_control,
        malform_vs_fond_r_reversed_control,
        malform_vs_fend5_lag_samples,
        fond_r_vs_fend5_lag_samples,
        three_way_closure_samples,
        residual_floor_rms,
        bursts_0_to_22s,
        late_window_bursts_25_to_85s,
        control_fond_l_bursts_0_to_22s: ctrl_bursts.len(),
        note: "Verifies exact three-way lag closure across MAX_TEND MALFORM, FOND 0 R and FEND 5, carrier cancellation against FOND 0 L and reversed controls, and the 9 high-SNR unmasked bursts in 0..22 s. Decoding the 9 spoken bursts as FREEBIRD3 requires the external YT1 voice-bank clips not bundled in archive.json.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    fn shift_track(src: &[f32], delay: usize, scale: f32) -> Vec<f32> {
        let mut out = vec![0.0_f32; src.len()];
        for i in delay..src.len() {
            out[i] = src[i - delay] * scale;
        }
        out
    }

    fn synth_tracks(num_bursts: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let rate = 1_000_u32;
        let len = 90 * rate as usize;
        let carrier = noise(len, 42);
        let fond_l = noise(len, 99);
        let fond_r = shift_track(&carrier, 12, 0.9);
        let mut malform = shift_track(&carrier, 47, 0.42);
        let fend5 = shift_track(&carrier, 83, 0.8);
        // Add tiny independent floor noise so cancellation is realistic (~40 dB)
        for (i, n) in noise(len, 7).iter().enumerate() {
            malform[i] += 0.002 * n;
        }
        // Plant spoken-like bursts in 0..20 s of malform only
        let voice = noise(len, 123);
        for k in 0..num_bursts {
            let start = (1 + 2 * k) * rate as usize;
            let end = start + (rate as usize * 4) / 10;
            for i in start..end.min(len) {
                malform[i] += 0.35 * voice[i];
            }
        }
        (malform, fond_l, fond_r, fend5)
    }

    #[test]
    fn passes_on_planted_three_way_carrier_and_nine_bursts() {
        let (m, fl, fr, f5) = synth_tracks(9);
        let report = analyze(&m, &fl, &fr, &f5, 1_000).unwrap();
        assert!(
            report.passed(),
            "{}",
            serde_json::to_string(&report).unwrap()
        );
        assert_eq!(report.three_way_closure_samples, 0);
        assert_eq!(report.bursts_0_to_22s.len(), 9);
        assert_eq!(report.late_window_bursts_25_to_85s, 0);
    }

    #[test]
    fn rejects_wrong_burst_count() {
        let (m, fl, fr, f5) = synth_tracks(5);
        let report = analyze(&m, &fl, &fr, &f5, 1_000).unwrap();
        assert!(!report.passed());
        assert_eq!(report.bursts_0_to_22s.len(), 5);
    }

    #[test]
    fn rejects_uncorrelated_noise() {
        let len = 90_000;
        let report = analyze(
            &noise(len, 1),
            &noise(len, 2),
            &noise(len, 3),
            &noise(len, 4),
            1_000,
        )
        .unwrap();
        assert!(!report.passed());
    }
}
