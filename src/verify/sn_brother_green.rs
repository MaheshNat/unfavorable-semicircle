//! Spatial structure of input 7 in the minimum-height bars of SN/BROTHER.

use super::{sampling::Sampler, video};
use crate::error::{Result, UfscError};
use crate::signal::mean;
use serde::Serialize;

const SIDE: usize = 100;
const SITES: usize = SIDE * SIDE;
const HEIGHT: u8 = 38;
const GREEN: usize = 7;
const RED: usize = 18;
const BLUE: usize = 2;
const DRAWS: usize = 2_000;
type Bars = [u8; 50];

/// Each site lasts one second. Ignore the six transition frames. Keep only
/// temporal luma sums for the white bars, never the lower dark rectangles.
pub struct Panel {
    sums: [u16; 1900],
    bars: Vec<Bars>,
    frame: usize,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            sums: [0; 1900],
            bars: Vec::with_capacity(SITES),
            frame: 0,
        }
    }
}

impl Panel {
    pub fn push(&mut self, frame: &video::Frame) {
        if self.frame >= 6 {
            for (total, &y) in self.sums.iter_mut().zip(frame) {
                *total += u16::from(y);
            }
        }
        self.frame += 1;
        if self.frame == 30 {
            let mut site = [0; 50];
            for row in self.sums.chunks_exact(50) {
                for (n, &sum) in site.iter_mut().zip(row) {
                    *n += u8::from(sum > 24 * 130);
                }
            }
            self.bars.push(site);
            self.sums.fill(0);
            self.frame = 0;
        }
    }

    pub fn verify(&self) -> Result<Report> {
        if self.frame != 0 || self.bars.len() != SITES {
            return Err(UfscError::InvalidFormat(
                "expected 10,000 complete bar holds".into(),
            ));
        }
        Ok(analyze(&self.bars))
    }
}

#[derive(Clone, Copy)]
struct Bounds {
    low: [u8; 38],
    high: [u8; 38],
}

impl Bounds {
    fn solve(bars: &Bars) -> Self {
        let mut low = [0; 38];
        let mut high = [HEIGHT; 38];
        // An input caps bars i..2i. If it is the only input that could
        // attain a bar's minimum, that bar also supplies an upper bound.
        for i in 1..38 {
            low[i] = bars[i..(2 * i).min(50)].iter().copied().fold(0, u8::max);
        }
        for (column, &h) in bars.iter().enumerate().skip(1) {
            let mut candidates = (column / 2 + 1..=column.min(37)).filter(|&i| low[i] <= h);
            if let (Some(i), None) = (candidates.next(), candidates.next()) {
                high[i] = high[i].min(h);
            }
        }
        Self { low, high }
    }

    fn class(&self) -> usize {
        2 * usize::from(self.high[BLUE]) + usize::from(self.high[RED] == 0)
    }

    fn label(&self, i: usize) -> f64 {
        if self.high[BLUE] == 29 {
            0.
        } else if self.high[i] <= 19 {
            -1.
        } else if self.low[i] > 19 {
            1.
        } else {
            0.
        }
    }

    // The Windows palette is the union of the two binary cubes and silver.
    // Testing bounds channel by channel is equivalent to enumerating a cube.
    fn fits(&self, levels: &[u8]) -> bool {
        [RED, GREEN, BLUE].iter().all(|&i| {
            levels
                .iter()
                .any(|&k| self.low[i] <= k && k <= self.high[i])
        })
    }
}

#[derive(Serialize)]
pub struct Cluster {
    pub labeled: usize,
    pub pairs: usize,
    pub z: f64,
    pub p: f64,
}

fn cluster(
    sites: &[Bounds],
    input: usize,
    select: impl Fn(usize, usize) -> bool,
    draws: usize,
) -> Cluster {
    let mut classes: [Vec<usize>; 78] = std::array::from_fn(|_| Vec::new());
    let mut v = vec![0.; sites.len()];
    let mut labels = Vec::new();
    for (i, site) in sites.iter().enumerate() {
        let c = site.class();
        let value = site.label(input);
        if value != 0. && select(i, c) {
            classes[c].push(i);
            labels.push(i);
            v[i] = value;
        }
    }
    let groups: Vec<_> = classes.iter().filter(|g| !g.is_empty()).collect();
    for group in &groups {
        let center = group.iter().map(|&i| v[i]).sum::<f64>() / group.len() as f64;
        for &i in group.iter() {
            v[i] -= center;
        }
    }
    // No same-row edges. Adjacent sites in time would confound the result.
    let mut edges = Vec::new();
    for &i in &labels {
        let x = i % SIDE;
        for dy in 1..=3 {
            for col in x.saturating_sub(3)..=(x + 3).min(SIDE - 1) {
                let j = (i / SIDE + dy) * SIDE + col;
                if j < v.len() && v[j] != 0. && v[i] != 0. {
                    let dx = col.abs_diff(x);
                    edges.push((i, j, 1. / (dx * dx + dy * dy) as f64));
                }
            }
        }
    }
    let score = |values: &[f64]| -> f64 {
        edges
            .iter()
            .map(|&(a, b, w)| values[a] * values[b] * w)
            .sum()
    };
    let observed = score(&v);
    let mut rng = Sampler(1);
    let mut null = Vec::with_capacity(draws);
    for _ in 0..draws {
        for group in &groups {
            for j in (1..group.len()).rev() {
                v.swap(group[j], group[rng.index(j + 1)]);
            }
        }
        null.push(score(&v));
    }
    let mu = mean(&null);
    let sd = (null.iter().map(|&q| (q - mu).powi(2)).sum::<f64>() / draws as f64).sqrt();
    let as_high = null.iter().filter(|&&s| s >= observed - 1e-12).count();
    Cluster {
        labeled: labels.len(),
        pairs: edges.len(),
        z: if sd > 0. { (observed - mu) / sd } else { 0. },
        p: (as_high + 1) as f64 / (draws + 1) as f64,
    }
}

#[derive(Serialize)]
pub struct Report {
    pub sites: usize,
    pub shuffles: usize,
    pub green: Cluster,
    pub left_right: [Cluster; 2],
    pub blue19_red0: Cluster,
    pub blue38_red_positive: Cluster,
    pub noise_8_to_13: [Cluster; 6],
    pub windows16_impossible: usize,
    pub cube_impossible: usize,
    pub cube_silver_impossible: usize,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.green.z > 9.
            && self.left_right.iter().all(|s| s.p < 0.01)
            && self.blue19_red0.p < 0.01
            && self.blue38_red_positive.p < 0.01
            && self.noise_8_to_13.iter().all(|s| s.p > 0.01 / 6.)
            && self.windows16_impossible == 1237
            && self.cube_silver_impossible == 0
    }
}

fn analyze(bars: &[Bars]) -> Report {
    let sites: Vec<_> = bars.iter().map(Bounds::solve).collect();
    let mut windows = 0;
    let mut cube = 0;
    let mut silver = 0;
    for site in &sites {
        let gray = site.fits(&[29]);
        let mix = site.fits(&[0, 19, 38]);
        windows += usize::from(!gray && !site.fits(&[0, 19]) && !site.fits(&[0, 38]));
        cube += usize::from(!mix);
        silver += usize::from(!mix && !gray);
    }
    let all = |i| cluster(&sites, i, |_, _| true, DRAWS);
    Report {
        sites: sites.len(),
        shuffles: DRAWS,
        green: all(GREEN),
        left_right: [true, false]
            .map(|left| cluster(&sites, GREEN, |i, _| (i % SIDE < SIDE / 2) == left, DRAWS)),
        blue19_red0: cluster(&sites, GREEN, |_, c| c == 39, DRAWS),
        blue38_red_positive: cluster(&sites, GREEN, |_, c| c == 76, DRAWS),
        noise_8_to_13: std::array::from_fn(|j| all(j + 8)),
        windows16_impossible: windows,
        cube_impossible: cube,
        cube_silver_impossible: silver,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    // Forward model: paint each input on its full interval and retain the
    // minimum. No knowledge of which input will survive the overlaps.
    fn paint(inputs: [u8; 38]) -> Bars {
        let mut bars = [38; 50];
        for (i, &h) in inputs.iter().enumerate().skip(1) {
            for b in &mut bars[i..(2 * i).min(50)] {
                *b = (*b).min(h);
            }
        }
        bars
    }

    #[test]
    fn smooth_green_and_red_only() {
        calibrate(|rng| {
            let phase = rng.index(SIDE);
            let mut panels = [Vec::with_capacity(SITES), Vec::with_capacity(SITES)];
            for i in 0..SITES {
                let mut u = std::array::from_fn(|_| (1 + rng.index(38)) as u8);
                let x = i % SIDE;
                let y = i / SIDE;
                // Empirical white-bar partners. Red zero and blue are
                // structured in both panels. Only green loses its phase.
                u[BLUE] = if (x + 2 * y) % SIDE < 37 { 19 } else { 38 };
                u[RED] = if (2 * x + y) % SIDE < 40 {
                    0
                } else {
                    [19, 38][rng.index(2)]
                };
                let stripe = (x + y + phase) % SIDE;
                for (panel, q) in panels.iter_mut().zip([stripe, rng.index(SIDE)]) {
                    u[GREEN] = if q < 38 { 19 } else { 38 };
                    panel.push(Bounds::solve(&paint(u)));
                }
            }
            let [hit, rival] = panels
                .each_ref()
                .map(|p| cluster(p, GREEN, |_, _| true, 200).z > 9.);
            (hit, rival)
        });
    }

    #[test]
    fn mixed_primary_requires_the_larger_cube() {
        let mut u = [38; 38];
        u[RED] = 0;
        u[BLUE] = 19;
        let b = Bounds::solve(&paint(u));
        assert!(b.fits(&[0, 19, 38]));
        assert!(!b.fits(&[0, 19]) && !b.fits(&[0, 38]) && !b.fits(&[29]));
        assert_eq!(b.label(GREEN), 1.);
        u[GREEN] = 19;
        assert!(Bounds::solve(&paint(u)).fits(&[0, 19]));
    }

    #[test]
    fn transition_frames_and_small_y_noise_do_not_change_bars() {
        let mut panel = Panel::default();
        for f in 0..30 {
            let mut frame = [16; 3750];
            if f < 6 {
                frame.fill(235);
            } else {
                for i in 0..19 {
                    frame[50 * i + 7] = 235 - (f % 3);
                }
            }
            panel.push(&frame);
        }
        assert_eq!(panel.bars[0][7], 19);
        assert_eq!(panel.bars[0][8], 0);
        assert!(panel.verify().is_err());
    }
}
