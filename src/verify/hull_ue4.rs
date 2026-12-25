//! A vocabulary-free test for a partial serialized package in HULL.
//! The public report contains lengths, locations and aggregate controls only.

use super::sampling::Sampler;
use crate::error::{Result, UfscError};
use crate::signal::{fft_radix2, median, pearson_r, power_spectrum_fft};
use crate::AUDIO_RATE;
use serde::Serialize;
use std::f64::consts::PI;
use std::ops::Range;

const RATE: f64 = 1829.7245;
const FIRST: f64 = 5480.85;
const BYTES: usize = 22079;
const SCAN: Range<usize> = 1294..22000;
const OS: usize = 4;
const ITERATIONS: usize = 300;

#[derive(Serialize)]
pub struct Clock {
    pub peak_hz: f64,
    pub bin_hz: f64,
    pub power_over_median: f64,
}

fn clock(x: &[f64]) -> Clock {
    let steps: Vec<_> = x.windows(2).map(|w| (w[1] - w[0]).powi(2)).collect();
    let (power, size) = power_spectrum_fft(&steps);
    let bin_hz = f64::from(AUDIO_RATE) / size as f64;
    let start = (1811. / bin_hz).ceil() as usize;
    let stop = (1848. / bin_hz).ceil() as usize;
    let mut best = start;
    for i in start + 1..stop {
        if power[i] > power[best] {
            best = i;
        }
    }
    let floor = median(&power[start..stop]);
    Clock {
        peak_hz: best as f64 * bin_hz,
        bin_hz,
        power_over_median: if floor > 0. { power[best] / floor } else { 0. },
    }
}

fn observations(pcm: &[f64]) -> Result<Vec<f64>> {
    let dt = f64::from(AUDIO_RATE) / (RATE * OS as f64);
    let required = (FIRST + (BYTES * OS - 1) as f64 * dt).floor() as usize + 3;
    if pcm.len() < required {
        return Err(UfscError::InsufficientSamples {
            required,
            actual: pcm.len(),
        });
    }
    if pcm.iter().any(|v| !v.is_finite()) {
        return Err(UfscError::InvalidFormat("non-finite PCM".into()));
    }
    let mut out = Vec::with_capacity(BYTES * OS);
    for j in 0..BYTES * OS {
        let t = FIRST + j as f64 * dt;
        let k = t as usize;
        let u = t.fract();
        // Cubic interpolation of the original 24.1 samples per byte.
        let [a, b, c, d] = [k - 1, k, k + 1, k + 2].map(|i| pcm[i]);
        let value =
            b + 0.5 * u * (c - a + u * (2. * a - 5. * b + 4. * c - d + u * (3. * (b - c) + d - a)));
        out.push((value + 1.) * 127.5);
    }
    Ok(out)
}

// A real, even frequency response makes the filtering step self-adjoint.
// Zero insertion's adjoint simply samples every OS-th point. The guard on
// both sides is the 100-byte pulse half-width of the reference measurement.
struct Pulse {
    response: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Pulse {
    fn new(len: usize) -> Self {
        let n = (len + 2 * 100 * OS).next_power_of_two();
        let response = (0..n)
            .map(|k| {
                let f = 2. * OS as f64 * k.min(n - k) as f64 / n as f64;
                let phase = ((0.98 - f) / 0.04).clamp(0., 1.);
                OS as f64 * 0.5 * (1. - (PI * phase).cos())
            })
            .collect();
        Self {
            response,
            re: vec![0.; n],
            im: vec![0.; n],
        }
    }

    fn apply(&mut self) {
        self.im.fill(0.);
        fft_radix2(&mut self.re, &mut self.im, false);
        for ((a, b), &h) in self.re.iter_mut().zip(&mut self.im).zip(&self.response) {
            *a *= h;
            *b *= h;
        }
        fft_radix2(&mut self.re, &mut self.im, true);
    }

    fn forward(&mut self, bytes: &[f64]) {
        self.re.fill(0.);
        for (v, &b) in self.re.iter_mut().step_by(OS).zip(bytes) {
            *v = b;
        }
        self.apply();
    }

    fn residual(&mut self, bytes: &[f64], z: &[f64]) {
        self.forward(bytes);
        for (v, &observed) in self.re.iter_mut().zip(z) {
            let error = *v - observed;
            // Clipping tells us only a bound. Do not penalize a prediction
            // beyond the same rail. Tolerances are in original byte counts.
            *v = if observed < 2.5 {
                error.max(0.)
            } else if observed > 251. {
                error.min(0.)
            } else {
                error
            };
        }
        self.re[z.len()..].fill(0.);
    }
}

fn invert(z: &[f64]) -> (Vec<u8>, f64) {
    let mut pulse = Pulse::new(z.len());
    let mut b: Vec<_> = z.iter().step_by(OS).map(|v| v.clamp(0., 255.)).collect();
    let mut x = b.clone();
    let mut t = 1_f64;
    // FISTA on [0,255]^n. The passband does not overlap its byte-rate
    // aliases, so the squared operator norm is OS. Use the reference
    // 10% step margin and scale its L1 weight by the observation count.
    let step = 1. / (1.1 * OS as f64);
    let penalty = 0.1 * OS as f64 / 8.;
    for _ in 0..ITERATIONS {
        pulse.residual(&x, z);
        pulse.apply();
        let next = 0.5 * (1. + (1. + 4. * t * t).sqrt());
        let beta = (t - 1.) / next;
        for ((v, old), &gradient) in x.iter_mut().zip(&mut b).zip(pulse.re.iter().step_by(OS)) {
            let new = (*v - step * (gradient + penalty)).clamp(0., 255.);
            *v = new + beta * (new - *old);
            *old = new;
        }
        t = next;
    }
    pulse.residual(&b, z);
    let rms = (pulse.re[..z.len()].iter().map(|v| v * v).sum::<f64>() / z.len() as f64).sqrt();
    (b.iter().map(|v| v.round() as u8).collect(), rms)
}

#[derive(Serialize)]
pub struct Field {
    pub offset: usize,
    pub length: usize,
}

fn fields(bytes: &[u8], tol: u8) -> Vec<Field> {
    let mut found = Vec::new();
    for (i, header) in bytes.windows(4).enumerate() {
        let n = usize::from(header[0]);
        if !(5..=45).contains(&n) || header[1..].iter().any(|&v| v > tol) {
            continue;
        }
        let Some(payload) = bytes.get(i + 4..i + 4 + n) else {
            continue;
        };
        if payload[n - 1] <= tol && payload[..n - 1].iter().all(|v| (32..=122).contains(v)) {
            found.push(Field {
                offset: i,
                length: n - 1,
            });
        }
    }
    found
}

#[derive(Serialize)]
pub struct Report {
    pub clock: Clock,
    pub prefix_bytes: usize,
    pub residual_rms: f64,
    pub exact: usize,
    pub fstrings: Vec<Field>,
    pub halves: [usize; 2],
    pub reversed: usize,
    pub shuffled_max: usize,
    pub header_even_odd_mean: [f64; 2],
    pub property_r_34_36_38_40: [f64; 4],
}

impl Report {
    pub fn passed(&self) -> bool {
        let p = self.property_r_34_36_38_40;
        (self.clock.peak_hz - RATE).abs() <= self.clock.bin_hz
            && self.fstrings.len() >= 40
            && self.exact > 0
            && self.reversed == 0
            && self.halves.iter().all(|&n| n > 0)
            && self.shuffled_max < self.fstrings.len()
            && self.header_even_odd_mean[0] > self.header_even_odd_mean[1]
            && p[1..].iter().all(|&r| r > p[0])
    }
}

pub fn verify(pcm: &[f64]) -> Result<Report> {
    let z = observations(pcm)?;
    let end = (FIRST + BYTES as f64 * f64::from(AUDIO_RATE) / RATE) as usize;
    let clock = clock(&pcm[FIRST as usize..end]);
    let (bytes, residual_rms) = invert(&z);
    let window = &bytes[SCAN];
    let exact = fields(window, 0).len();
    let mut fstrings = fields(window, 1);
    let mut halves = [0; 2];
    for field in &mut fstrings {
        halves[usize::from(field.offset >= window.len() / 2)] += 1;
        field.offset += SCAN.start;
    }
    let mut control = window.to_vec();
    control.reverse();
    let reversed = fields(&control, 1).len();
    let mut rng = Sampler(1);
    let mut words: Vec<_> = window.chunks_exact(4).collect();
    let mut shuffled_max = 0;
    for _ in 0..10 {
        rng.shuffle(&mut words);
        control.clear();
        for w in &words {
            control.extend_from_slice(w);
        }
        shuffled_max = shuffled_max.max(fields(&control, 1).len());
    }
    let header_even_odd_mean = [0, 1].map(|i| {
        bytes[i..1292]
            .iter()
            .step_by(2)
            .map(|&v| f64::from(v))
            .sum::<f64>()
            / 646.
    });
    let records = &bytes[1294..2458];
    let property_r_34_36_38_40 = [34, 36, 38, 40].map(|k| pearson_r(records, &records[k..]));
    Ok(Report {
        clock,
        prefix_bytes: BYTES,
        residual_rms,
        exact,
        fstrings,
        halves,
        reversed,
        shuffled_max,
        header_even_odd_mean,
        property_r_34_36_38_40,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    #[test]
    fn bounded_record_and_tolerance() {
        let mut record = [5, 0, 0, 0, 67, 111, 100, 101, 0];
        assert_eq!(fields(&record, 0).len(), 1);
        assert!(fields(&record[..8], 1).is_empty());
        record[8] = 1;
        assert!(fields(&record, 0).is_empty());
        assert_eq!(fields(&record, 1).len(), 1);
        record[1] = 2;
        assert!(fields(&record, 1).is_empty());
        assert!(verify(&[]).is_err());
    }

    #[test]
    fn clipped_tables_and_reversed_records() {
        let mut pulse = Pulse::new(512 * OS);
        calibrate(|rng| {
            let mut bytes = [0.; 512];
            for slot in bytes.chunks_exact_mut(32) {
                let n = 5 + rng.index(18);
                slot[0] = n as f64;
                for v in &mut slot[4..n + 3] {
                    *v = (65 + rng.index(26)) as f64;
                }
                slot[30] = rng.index(256) as f64;
            }
            pulse.forward(&bytes);
            let observed: Vec<_> = pulse.re[..512 * OS]
                .iter()
                .map(|v| {
                    let jitter = (rng.index(4096) as f64 / 4096. - 0.5) * 12_f64.sqrt() * 0.408;
                    v.clamp(0., 255.) + jitter
                })
                .collect();
            let (mut data, _) = invert(&observed);
            let positives = fields(&data, 1);
            let ok = positives
                .iter()
                .any(|s| s.offset % 32 == 0 && s.length + 1 == bytes[s.offset] as usize);
            data.reverse();
            (ok, !fields(&data, 1).is_empty())
        });
    }
}
