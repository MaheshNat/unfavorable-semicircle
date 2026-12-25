//! Color-matrix discrimination and fine raster pitch in BRING.

use super::video;
use crate::error::{Result, UfscError};
use crate::signal::{fft_radix2, mean};
use serde::Serialize;
use std::f64::consts::TAU;
use std::ops::RangeInclusive;

pub const FRAMES: usize = 10_806;
const GRID: f64 = 0.005;
const FINE: RangeInclusive<usize> = 8..=36;
const EXPECTED: f64 = 73.502;
type Color = [f64; 3];

/// Ignore isolated bright and dark pixels when measuring each flat field.
pub fn flat(frame: &video::Frame) -> Color {
    video::planes(frame).map(|plane| {
        let mut hist = [0_u16; 256];
        for &v in plane {
            hist[v as usize] += 1;
        }
        let mut cumulative = 0;
        let mut cut = [0; 2];
        for (i, &n) in hist.iter().enumerate() {
            let end = cumulative + usize::from(n);
            for (j, p) in [(plane.len() - 1) / 2, plane.len() / 2]
                .into_iter()
                .enumerate()
            {
                if (cumulative..end).contains(&p) {
                    cut[j] = i;
                }
            }
            cumulative = end;
            if cumulative > plane.len() / 2 {
                break;
            }
        }
        let center = cut[0] + cut[1];
        let mut sum = 0;
        let mut count = 0;
        for (k, &n) in hist.iter().enumerate() {
            if (k * 2).abs_diff(center) <= 4 {
                sum += k * usize::from(n);
                count += usize::from(n);
            }
        }
        if count == 0 {
            center as f64 / 2.
        } else {
            sum as f64 / count as f64
        }
    })
}

fn bt709([y, u, v]: Color) -> Color {
    let l = (y - 16.) * 255. / 219.;
    let cb = (u - 128.) * 255. / 224.;
    let cr = (v - 128.) * 255. / 224.;
    [
        l + 1.5748 * cr,
        l - 0.1873 * cb - 0.4681 * cr,
        l + 1.8556 * cb,
    ]
}

#[derive(Default, Serialize)]
pub struct Outliers {
    pub frames: usize,
    pub channels: usize,
}

fn outliers(samples: &[Color], matrix: fn(Color) -> Color) -> Outliers {
    let mut totals = Outliers::default();
    for &sample in samples {
        let n = matrix(sample)
            .into_iter()
            .filter(|v| !(-5.0..=260.0).contains(v))
            .count();
        totals.frames += usize::from(n > 0);
        totals.channels += n;
    }
    totals
}

// Goertzel's recurrence evaluates single frequencies without an FFT grid.
fn power(xs: &[f64], period: f64, band: RangeInclusive<usize>) -> f64 {
    let energy: f64 = xs.iter().map(|v| v * v).sum();
    if energy == 0.0 {
        return 0.;
    }
    band.map(|h| {
        let a = 2. * (TAU * h as f64 / period).cos();
        let (mut x, mut y) = (0., 0.);
        for &v in xs {
            (x, y) = (v + a * x - y, x);
        }
        (x * x + y * y - a * x * y) / energy
    })
    .sum()
}

#[derive(Serialize)]
pub struct Peak {
    pub period: f64,
    pub power: f64,
    pub best_distant_period: f64,
    pub best_distant_power: f64,
    pub at_73: f64,
    pub at_74: f64,
}

fn search(xs: &[f64]) -> (Peak, f64) {
    // Fourfold zero padding resolves the highest harmonic to within a grid
    // step. Use exact DFT power for the parabolic fit and all reported scores.
    let n = (4 * xs.len()).next_power_of_two();
    let mut re = vec![0.; n];
    let mut im = vec![0.; n];
    re[..xs.len()].copy_from_slice(xs);
    fft_radix2(&mut re, &mut im, false);
    let spectrum: Vec<_> = re
        .into_iter()
        .zip(im)
        .take(n / 2 + 1)
        .map(|(r, i)| r * r + i * i)
        .collect();
    let approx = |p: f64, band: RangeInclusive<usize>| -> f64 {
        band.map(|h| {
            let f = n as f64 * h as f64 / p;
            let j = f as usize;
            spectrum[j] + f.fract() * (spectrum[j + 1] - spectrum[j])
        })
        .sum()
    };
    let best = |band: RangeInclusive<usize>, exclude: Option<f64>| {
        (0..=400)
            .map(|k| 72.5 + GRID * f64::from(k))
            .filter(|p| exclude.is_none_or(|q| (p - q).abs() > 0.05))
            .map(|p| (p, approx(p, band.clone())))
            .fold((0., -1.), |old, new| if new.1 > old.1 { new } else { old })
            .0
    };
    let p = best(FINE, None);
    let [a, b, c] = [p - GRID, p, p + GRID].map(|q| power(xs, q, FINE));
    let curvature = a - 2. * b + c;
    let offset = if curvature < 0. {
        (0.5 * (a - c) / curvature).clamp(-1., 1.)
    } else {
        0.
    };
    let period = (p + GRID * offset).clamp(72.5, 74.5);
    let far = best(FINE, Some(period));
    (
        Peak {
            period,
            power: power(xs, period, FINE),
            best_distant_period: far,
            best_distant_power: power(xs, far, FINE),
            at_73: power(xs, 73., FINE),
            at_74: power(xs, 74., FINE),
        },
        best(1..=7, None),
    )
}

#[derive(Serialize)]
pub struct Report {
    pub frames: usize,
    pub channels: usize,
    pub outside_601: Outliers,
    pub outside_709: Outliers,
    pub fine: Peak,
    pub low_band_grid_peak: f64,
    pub halves_vs_74: [[f64; 2]; 2],
}

impl Report {
    pub fn passed(&self) -> bool {
        let resolution = EXPECTED * EXPECTED / (self.frames as f64 * *FINE.end() as f64);
        self.outside_601.frames == 0
            && self.outside_709.frames > 0
            && (self.fine.period - EXPECTED).abs() < resolution
            && self.fine.power > self.fine.best_distant_power
            && self
                .halves_vs_74
                .iter()
                .all(|[selected, rival]| selected > rival)
    }
}

pub fn verify(samples: &[Color]) -> Result<Report> {
    if samples.len() != FRAMES || samples.iter().flatten().any(|x| !(0.0..=255.).contains(x)) {
        return Err(UfscError::InvalidFormat(format!(
            "expected {FRAMES} BRING colors"
        )));
    }
    let mut brightness: Vec<_> = samples.iter().map(|&p| mean(&video::bt601(p))).collect();
    // Two successive rows occupy 147 frames. The trailing samples
    // share the final row's mean, as in the original folding experiment.
    let mut from = 0;
    for row in 1..=147 {
        let to = if row == 147 {
            FRAMES
        } else {
            (147_usize * row).div_ceil(2)
        };
        let slice = &mut brightness[from..to];
        let mu = mean(slice);
        for x in slice {
            *x -= mu;
        }
        from = to;
    }
    let (fine, low_band_grid_peak) = search(&brightness);
    let (left, right) = brightness.split_at(FRAMES / 2);
    let halves_vs_74 = [left, right].map(|xs| [power(xs, fine.period, FINE), power(xs, 74., FINE)]);
    Ok(Report {
        frames: FRAMES,
        channels: 3 * FRAMES,
        outside_601: outliers(samples, video::bt601),
        outside_709: outliers(samples, bt709),
        fine,
        low_band_grid_peak,
        halves_vs_74,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::{calibrate, Sampler};

    fn plant(rng: &mut Sampler, p: f64) -> Vec<Color> {
        // Interleaved stripes in a saturated red/green raster. The phase is
        // independent across plants, and each plane has a code of jitter.
        let phase = rng.index(FRAMES) as f64;
        (0..FRAMES)
            .map(|i| {
                let t = (i as f64 + phase) * TAU / p;
                let yuv = if (13. * t).sin() + (19. * t).cos() > 0. {
                    [81., 90., 240.]
                } else {
                    [145., 54., 34.]
                };
                yuv.map(|v| v + rng.index(3) as f64 - 1.)
            })
            .collect()
    }

    #[test]
    fn saturated_rasters_and_independent_row_phases() {
        calibrate(|rng| {
            let mut samples = plant(rng, EXPECTED);
            let hit = verify(&samples).is_ok_and(|m| m.passed());
            for row in samples.chunks_mut(147) {
                row.rotate_left(rng.index(row.len()));
            }
            (hit, verify(&samples).is_ok_and(|m| m.passed()))
        });
    }

    #[test]
    fn permuting_whole_cycles_preserves_pitch() -> Result<()> {
        let mut rng = Sampler(11);
        let samples = plant(&mut rng, 73.5);
        let mut rows: Vec<_> = samples[..FRAMES / 147 * 147].chunks_exact(147).collect();
        rng.shuffle(&mut rows);
        let mut shuffled = rows.concat();
        shuffled.extend_from_slice(&samples[shuffled.len()..]);
        assert!(verify(&shuffled)?.passed());
        Ok(())
    }

    #[test]
    fn rival_pitch_and_flat_gray_are_rejected() -> Result<()> {
        let m = verify(&plant(&mut Sampler(2), 74.))?;
        assert!((m.fine.period - 74.).abs() < GRID);
        assert!(!m.passed());
        assert!(!verify(&vec![[128.; 3]; FRAMES])?.passed());
        assert!(verify(&[]).is_err());
        Ok(())
    }

    #[test]
    fn two_bad_channels_count_as_one_frame() {
        let counts = outliers(&[[16., 16., 16.], [128.; 3]], video::bt601);
        assert_eq!((counts.frames, counts.channels), (1, 2));
    }

    #[test]
    fn excludes_isolated_specks() {
        let mut frame = [96; 3750];
        frame[0] = 255;
        frame[2500] = 0;
        assert_eq!(flat(&frame), [96.; 3]);
    }
}
