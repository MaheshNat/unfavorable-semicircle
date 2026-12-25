//! A test for a family of difference codes, not the identity of a file.
//! The reference generator operates on numeric samples in memory.

use super::sampling::Sampler;
use crate::error::{Result, UfscError};
use crate::signal::{mean, pearson_r, power_spectrum_fft};
use crate::AUDIO_RATE;
use serde::Serialize;
use std::f64::consts::TAU;

const BLOCK: usize = 2048;
const BANDS: usize = 100;
const OPENING: usize = 24_000;
const MAX_DB: f64 = 0.88; // twice the largest published within-VOX plant distance
const ADJUST: [i32; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];
// The 49 Dialogic step sizes are the 16 through 1552 subset of IMA's table.
const STEPS: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Model {
    Vox,
    Yamaha,
    Ima,
    PcmU8,
    ClippedWalk,
}
pub const MODELS: [Model; 5] = [
    Model::Vox,
    Model::Yamaha,
    Model::Ima,
    Model::PcmU8,
    Model::ClippedWalk,
];

fn adpcm(model: Model, bytes: &[u8]) -> Vec<f32> {
    let (table, rail) = if model == Model::Vox {
        (&STEPS[8..=56], 2048)
    } else {
        (&STEPS[..], 32768)
    };
    let (mut value, mut index, mut step) = (0_i32, 0_i32, 127_i32);
    let mut values = Vec::with_capacity(2 * bytes.len());
    for code in bytes.iter().flat_map(|&v| [v >> 4, v & 15]) {
        let m = usize::from(code & 7);
        let delta = if model == Model::Yamaha {
            let diff = (2 * m as i32 + 1) * step / 8;
            let mult = [230, 230, 230, 230, 307, 409, 512, 614][m];
            step = ((step * mult) >> 8).clamp(127, 24576);
            diff
        } else {
            let st = table[index as usize];
            index = (index + ADJUST[m]).clamp(0, table.len() as i32 - 1);
            (st >> 3)
                + (st >> 2) * (m as i32 & 1)
                + (st >> 1) * ((m as i32 >> 1) & 1)
                + st * (m as i32 >> 2)
        };
        value = (value + if code & 8 == 0 { delta } else { -delta }).clamp(-rail, rail - 1);
        values.push(value as f32 / rail as f32);
    }
    values
}

fn dense(model: Model, n: usize, rng: &mut Sampler) -> Vec<f32> {
    match model {
        Model::PcmU8 => (0..n)
            .map(|_| (rng.index(256) as f32 - 128.) / 128.)
            .collect(),
        Model::ClippedWalk => {
            let mut x = 0_f32;
            // Variance of a linear stationary walk with uniform PCM power.
            let gain = (1. - 0.96_f32.powi(2)).sqrt();
            (0..n)
                .map(|_| {
                    x = (0.96 * x + gain * (rng.index(256) as f32 - 128.) / 128.).clamp(-1., 1.);
                    x
                })
                .collect()
        }
        _ => {
            let bytes: Vec<_> = (0..n.div_ceil(2)).map(|_| rng.index(256) as u8).collect();
            let mut data = adpcm(model, &bytes);
            data.truncate(n);
            data
        }
    }
}

/// One reference per codec. The media layer passes each through the same
/// AAC channel before the spectral comparison.
pub fn reference(model: Model) -> Vec<f32> {
    dense(model, BLOCK * 96, &mut Sampler(31))
}

#[derive(Serialize)]
pub struct Stats {
    pub rms: f64,
    pub dc: f64,
    pub positive: f64,
}

fn stats(samples: &[f32]) -> Stats {
    let mut total = 0.;
    let mut power = 0.;
    let mut positive = 0;
    for &v in samples {
        let x = f64::from(v);
        total += x;
        power += x * x;
        positive += usize::from(x > 0.);
    }
    let n = samples.len() as f64;
    Stats {
        dc: total / n,
        rms: (power / n).sqrt(),
        positive: positive as f64 / n,
    }
}

fn volatility(samples: &[f32]) -> [f64; 5] {
    let steps: Vec<_> = samples.windows(2).map(|p| (p[1] - p[0]).abs()).collect();
    [1, 2, 3, 5, 10].map(|k| pearson_r(&steps, &steps[k..]))
}

struct Signature {
    levels: [f64; BANDS],
    stats: Stats,
}

fn spectrum(samples: &[f32]) -> Signature {
    let hann: [f64; BLOCK] =
        std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f64 / (BLOCK - 1) as f64).cos());
    let mut power = [0.; BLOCK / 2 + 1];
    let mut buf = [0.; BLOCK];
    for frame in samples.chunks_exact(BLOCK) {
        for ((out, &v), &w) in buf.iter_mut().zip(frame).zip(&hann) {
            *out = f64::from(v) * w;
        }
        let (bins, _) = power_spectrum_fft(&buf);
        for (dst, value) in power.iter_mut().zip(bins) {
            *dst += value;
        }
    }
    let bin = |j: usize| ((200 * BANDS + 14_800 * j) * BLOCK).div_ceil(AUDIO_RATE as usize * BANDS);
    let levels = std::array::from_fn(|k| {
        let p = mean(&power[bin(k)..bin(k + 1)]) / (samples.len() / BLOCK) as f64;
        10. * p.max(f64::MIN_POSITIVE).log10()
    });
    Signature {
        levels,
        stats: stats(samples),
    }
}

fn distance(a: &Signature, b: &Signature) -> (f64, f64) {
    let delta: [f64; BANDS] = std::array::from_fn(|i| a.levels[i] - b.levels[i]);
    let rms = |offset: f64| {
        (delta.iter().map(|&v| (v - offset).powi(2)).sum::<f64>() / BANDS as f64).sqrt()
    };
    (rms(mean(&delta)), rms(0.))
}

#[derive(Serialize)]
pub struct Comparison {
    pub model: Model,
    pub rms: f64,
    pub shape_db: f64,
    pub absolute_db: f64,
    pub last_quarter_db: f64,
    pub volatility: [f64; 5],
}

#[derive(Serialize)]
pub struct Sensitivity {
    pub first_sample: usize,
    pub samples: usize,
    pub opening: Stats,
    pub second_half: Stats,
    pub vox_shape_db: f64,
}

#[derive(Serialize)]
pub struct Report {
    pub stricter_002: Sensitivity,
    pub first_sample: usize,
    pub samples: usize,
    pub bytes_at_two_samples: f64,
    pub opening: Stats,
    pub second_half: Stats,
    pub volatility: [f64; 5],
    pub zero_bytes: Stats,
    pub flipped_sign: Stats,
    pub controls: Vec<Comparison>,
}

impl Report {
    pub fn passed(&self) -> bool {
        let best = |family: bool, quarter: bool| {
            self.controls
                .iter()
                .filter(|c| matches!(c.model, Model::Vox | Model::Yamaha) == family)
                .map(|c| {
                    if quarter {
                        c.last_quarter_db
                    } else {
                        c.shape_db
                    }
                })
                .fold(f64::INFINITY, f64::min)
        };
        self.stricter_002.vox_shape_db <= MAX_DB
            && best(true, false) <= MAX_DB
            && best(true, false) < best(false, false)
            && best(true, true) < best(false, true)
            && self.opening.dc > self.second_half.dc.abs()
            && self.opening.positive > 0.5
            && self.zero_bytes.dc > 0.
            && self.flipped_sign.dc < 0.
            && self
                .controls
                .iter()
                .filter(|s| s.model == Model::ClippedWalk)
                .all(|s| self.volatility[4] > s.volatility[4])
    }
}

pub fn verify(pcm: &[f32], references: &[Vec<f32>; 5]) -> Result<Report> {
    let active = |threshold: f32| -> Result<(usize, &[f32])> {
        let present = |v: &f32| v.abs() > threshold;
        let (Some(first), Some(last)) =
            (pcm.iter().position(present), pcm.iter().rposition(present))
        else {
            return Err(UfscError::InvalidFormat("no live samples".into()));
        };
        Ok((first, &pcm[first..=last]))
    };
    // Both published endpoint conventions. A low-amplitude lead changes
    // the byte estimate but should not change the family verdict.
    let (first, x) = active(0.01)?;
    let (later, tight) = active(0.02)?;
    if tight.len() < 2 * OPENING
        || references.iter().any(|r| r.len() < BLOCK)
        || pcm
            .iter()
            .chain(references.iter().flatten())
            .any(|v| !v.is_finite())
    {
        return Err(UfscError::InvalidFormat(
            "incomplete ADPCM comparison".into(),
        ));
    }
    let half = &x[x.len() / 2..];
    let end = spectrum(&x[3 * x.len() / 4..]);
    let observed = spectrum(half);
    let mut controls = Vec::new();
    for (model, r) in MODELS.into_iter().zip(references) {
        let s = spectrum(r);
        let (shape_db, absolute_db) = distance(&observed, &s);
        controls.push(Comparison {
            model,
            rms: s.stats.rms,
            shape_db,
            absolute_db,
            last_quarter_db: distance(&end, &s).0,
            volatility: volatility(r),
        });
    }
    let tight_half = spectrum(&tight[tight.len() / 2..]);
    let stricter_002 = Sensitivity {
        first_sample: later,
        samples: tight.len(),
        opening: stats(&tight[..OPENING]),
        vox_shape_db: distance(&tight_half, &spectrum(&references[0])).0,
        second_half: tight_half.stats,
    };
    Ok(Report {
        stricter_002,
        first_sample: first,
        samples: x.len(),
        bytes_at_two_samples: x.len() as f64 / 2.,
        opening: stats(&x[..OPENING]),
        second_half: observed.stats,
        volatility: volatility(half),
        zero_bytes: stats(&adpcm(Model::Vox, &[0; OPENING / 2])),
        flipped_sign: stats(&adpcm(Model::Vox, &[0x88; OPENING / 2])),
        controls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    #[test]
    fn dense_vox_against_ima() {
        let vox = spectrum(&reference(Model::Vox));
        let ima = spectrum(&reference(Model::Ima));
        calibrate(|rng| {
            let mut calls = |model| {
                let mut y = dense(model, BLOCK * 96, rng);
                for v in &mut y {
                    *v = (*v * 128.).round() / 128.;
                }
                let s = spectrum(&y);
                let d = distance(&vox, &s).0;
                d <= MAX_DB && d < distance(&ima, &s).0
            };
            (calls(Model::Vox), calls(Model::Ima))
        });
    }

    #[test]
    fn high_nibble_first_and_symmetric_zero_runs() {
        assert_eq!(adpcm(Model::Vox, &[0x08]), [2. / 2048., 0.]);
        assert_eq!(adpcm(Model::Vox, &[0x80]), [-2. / 2048., 0.]);
        let zero = adpcm(Model::Vox, &[0; 1024]);
        let neg = adpcm(Model::Vox, &[0x88; 1024]);
        assert_eq!(zero.last(), Some(&(2047. / 2048.)));
        assert_eq!(neg.last(), Some(&-1.));
        assert!(stats(&zero).dc > 0. && stats(&neg).dc < 0.);
    }

    #[test]
    fn silence_is_not_encoded_data() {
        assert!(verify(&[0.; BLOCK], &std::array::from_fn(|_| Vec::new())).is_err());
    }
}
