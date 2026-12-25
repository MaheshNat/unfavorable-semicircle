use sha2::{Digest, Sha256};
use std::f64::consts::TAU;

pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.iter().sum::<f64>() / xs.len() as f64
}

pub fn median(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut buf = xs.to_vec();
    let (lower, &mut middle, _) = buf.select_nth_unstable_by(xs.len() / 2, f64::total_cmp);
    if xs.len() % 2 == 1 {
        middle
    } else {
        0.5 * (lower.iter().copied().fold(f64::NEG_INFINITY, f64::max) + middle)
    }
}

pub fn pearson_r<T: Copy + Into<f64>>(a: &[T], b: &[T]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let average = |xs: &[T]| xs[..n].iter().copied().map(Into::into).sum::<f64>() / n as f64;
    let (ma, mb) = (average(a), average(b));
    let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let dx = x.into() - ma;
        let dy = y.into() - mb;
        cov += dx * dy;
        va += dx * dx;
        vb += dy * dy;
    }
    let denom = (va * vb).sqrt();
    if denom <= 1e-18 {
        0.0
    } else {
        cov / denom
    }
}

// Adjacent sums cancel the alternating error left by the resampler at Nyquist.
pub fn adjacent_sums(xs: &[f64]) -> Vec<f64> {
    xs.windows(2).map(|w| w[0] + w[1]).collect()
}

pub fn pcm_to_u8_level(sample: f64) -> f64 {
    crate::transforms::u8_pcm_from_sample(sample)
}

pub fn downsample_box<T: Copy + Into<f64>>(xs: &[T], step: usize) -> Vec<f64> {
    if step == 0 || xs.len() < step {
        return Vec::new();
    }
    xs.chunks_exact(step)
        .map(|chunk| chunk.iter().copied().map(Into::into).sum::<f64>() / step as f64)
        .collect()
}

// Shrinks a square picture, weighting each pixel by the area it covers.
pub fn downsample_area(pixels: &[f64], from: usize, to: usize) -> Vec<f64> {
    let step = from as f64 / to as f64;
    let weights: Vec<Vec<(usize, f64)>> = (0..to)
        .map(|i| {
            let (start, end) = (i as f64 * step, (i + 1) as f64 * step);
            (start as usize..from.min(end.ceil() as usize))
                .map(|j| {
                    let covered = end.min((j + 1) as f64) - start.max(j as f64);
                    (j, covered.max(0.0) / step)
                })
                .collect()
        })
        .collect();
    let mut out = Vec::with_capacity(to * to);
    for rows in &weights {
        for columns in &weights {
            let sum = |&(y, wy): &(usize, f64)| {
                let row = columns.iter().map(|&(x, wx)| wx * pixels[y * from + x]);
                wy * row.sum::<f64>()
            };
            out.push(rows.iter().map(sum).sum());
        }
    }
    out
}

pub fn sample_linear<T: Copy + Into<f64>>(xs: &[T], t: f64) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    if t <= 0.0 {
        return xs[0].into();
    }
    let max_idx = (xs.len() - 1) as f64;
    if t >= max_idx {
        return xs[xs.len() - 1].into();
    }
    let i0 = t.floor() as usize;
    let frac = t - i0 as f64;
    xs[i0].into() * (1.0 - frac) + xs[i0 + 1].into() * frac
}

pub(crate) fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    if n <= 1 || im.len() != n || !n.is_power_of_two() {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * TAU / len as f64;
        let w_re = angle.cos();
        let w_im = angle.sin();
        for start in (0..n).step_by(len) {
            let mut cur_re = 1.0;
            let mut cur_im = 0.0;
            for k in 0..half {
                let u = start + k;
                let v = u + half;
                let t_re = cur_re * re[v] - cur_im * im[v];
                let t_im = cur_re * im[v] + cur_im * re[v];
                re[v] = re[u] - t_re;
                im[v] = im[u] - t_im;
                re[u] += t_re;
                im[u] += t_im;
                let next_re = cur_re * w_re - cur_im * w_im;
                cur_im = cur_re * w_im + cur_im * w_re;
                cur_re = next_re;
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / n as f64;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= inv_n;
            *i *= inv_n;
        }
    }
}

// The inverse power spectrum gives the cross products. Each lag needs
// its own means and variances because the two slices shrink as lag grows.
pub fn autocorrelation_fft(xs: &[f64], max_lag: usize) -> Vec<f64> {
    let n = xs.len();
    if n < 3 {
        return Vec::new();
    }
    let cap = max_lag.min(n.saturating_sub(2));
    let mu = mean(xs);
    let n_fft = (n + cap + 1).next_power_of_two();
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    let mut pref_sum = Vec::with_capacity(n + 1);
    let mut pref_sq = Vec::with_capacity(n + 1);
    pref_sum.push(0.0);
    pref_sq.push(0.0);
    for (i, &x) in xs.iter().enumerate() {
        let d = x - mu;
        re[i] = d;
        pref_sum.push(pref_sum[i] + d);
        pref_sq.push(pref_sq[i] + d * d);
    }

    fft_radix2(&mut re, &mut im, false);
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        *r = (*r) * (*r) + (*i) * (*i);
        *i = 0.0;
    }
    fft_radix2(&mut re, &mut im, true);

    let mut out = Vec::with_capacity(cap + 1);
    out.push(1.0);
    for lag in 1..=cap {
        let m = n - lag;
        let mf = m as f64;
        let sa = pref_sum[m];
        let sb = pref_sum[n] - pref_sum[lag];
        let sq_a = pref_sq[m];
        let sq_b = pref_sq[n] - pref_sq[lag];
        let var_a = (sq_a - sa * sa / mf).max(0.0);
        let var_b = (sq_b - sb * sb / mf).max(0.0);
        let denom = (var_a * var_b).sqrt();
        if denom <= 1e-18 {
            out.push(0.0);
        } else {
            let cov = re[lag] - sa * sb / mf;
            out.push((cov / denom).clamp(-1.0, 1.0));
        }
    }
    out
}

/// Standard 44.1 kHz AAC-LC MDCT frame rate (`44100 / 1024 = 43.06640625 Hz`).
pub const AAC_FRAME_RATE_44100_HZ: f64 = 44_100.0 / 1_024.0;

/// Returns the `k`-th AAC-LC MDCT frame-rate harmonic (`k * sample_rate_hz / 1024.0`).
pub fn aac_frame_harmonic_hz(sample_rate_hz: f64, harmonic_k: u32) -> f64 {
    f64::from(harmonic_k) * (sample_rate_hz / 1_024.0)
}

pub fn power_spectrum_fft(xs: &[f64]) -> (Vec<f64>, usize) {
    if xs.is_empty() {
        return (Vec::new(), 0);
    }
    let n_fft = xs.len().next_power_of_two();
    let mu = mean(xs);
    let mut re = vec![0.0; n_fft];
    let mut im = vec![0.0; n_fft];
    for (dst, &x) in re.iter_mut().zip(xs) {
        *dst = x - mu;
    }
    fft_radix2(&mut re, &mut im, false);
    let half = n_fft / 2;
    let power = (0..=half).map(|k| re[k] * re[k] + im[k] * im[k]).collect();
    (power, n_fft)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn pearson_r_matches_hand_worked_values() {
        let up = [1.0, 2.0, 3.0, 4.0];
        assert!(close(pearson_r(&up, &[1.0, 3.0, 2.0, 4.0]), 0.8));
        assert!(close(pearson_r(&up, &[9.0, 7.0, 5.0, 3.0]), -1.0));
        assert!(close(pearson_r(&up, &[5.0; 4]), 0.0));
    }

    #[test]
    fn autocorrelation_matches_hand_worked_values() {
        // At lag 1 the pairs are (1,2) (2,4) (4,3), at lag 2 (1,4) (2,3).
        let r = autocorrelation_fft(&[1.0, 2.0, 4.0, 3.0], 2);
        assert_eq!(r.len(), 3);
        assert!(close(r[0], 1.0));
        assert!(close(r[1], 3.0 / 84.0_f64.sqrt()), "{}", r[1]);
        assert!(close(r[2], -1.0), "{}", r[2]);
    }

    #[test]
    fn aac_frame_harmonics_match_mdct_rate() {
        assert!((AAC_FRAME_RATE_44100_HZ - 43.066_406_25).abs() < 1e-12);
        assert!((aac_frame_harmonic_hz(44_100.0, 6) - 258.398_437_5).abs() < 1e-12);
        assert!((aac_frame_harmonic_hz(48_000.0, 6) - 281.25).abs() < 1e-12);
    }
}
