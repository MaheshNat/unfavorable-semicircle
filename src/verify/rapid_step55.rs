//! Row continuity and byte phase in the left strip of RAPID.

use super::{sampling::Sampler, video};
use crate::error::{Result, UfscError};
use crate::signal::pearson_r;
use serde::Serialize;

const ROWS: usize = 23;
const WIDTH: usize = 76;
const STEP: i32 = 55;
const OUTER: usize = 499;
const STRIDE: usize = OUTER - STEP as usize;
const MAX_SHIFT: i32 = 64; // require at least 12 overlapping bytes
pub const FRAMES: usize = ROWS * 500;
type Row = [u8; WIDTH];

pub fn gray(frame: &video::Frame) -> u8 {
    let y = f64::from(video::median(&frame[..2500]));
    ((y - 16.) * 255. / 219.).round() as u8
}

#[derive(Serialize)]
pub struct Alignment {
    pub best_step: i32,
    pub mad: f64,
    pub runner_up_step: i32,
    pub runner_up_mad: f64,
    pub correlation_step: i32,
    pub correlation: f64,
}

#[derive(Serialize)]
pub struct Report {
    pub all: Alignment,
    pub halves: [Alignment; 2],
    pub phase_counts: [[usize; 3]; 3],
    pub stride_bytes: usize,
    pub offsets_tested: usize,
    pub compared_bytes: usize,
    pub permutations: usize,
    pub fixed_as_good: usize,
    pub any_as_good: usize,
}

impl Report {
    pub fn passed(&self) -> bool {
        matches_step(&self.all, &self.halves, &self.phase_counts)
    }
}

fn matches_step(all: &Alignment, halves: &[Alignment; 2], counts: &[[usize; 3]; 3]) -> bool {
    let peak = |n: &[usize; 3]| n[0].max(n[1]).max(n[2]);
    let unique = |a: &Alignment| a.best_step == STEP && a.mad < a.runner_up_mad;
    unique(all)
        && all.correlation_step == STEP
        && halves.iter().all(unique)
        && peak(&counts[1]) * 2 > counts[1].iter().sum()
        && peak(&counts[1]) > peak(&counts[0]).max(peak(&counts[2]))
}

fn overlap<'a>(a: &'a Row, b: &'a Row, s: i32) -> (&'a [u8], &'a [u8]) {
    let k = s.unsigned_abs() as usize;
    if s >= 0 {
        (&a[k..], &b[..WIDTH - k])
    } else {
        (&a[..WIDTH - k], &b[k..])
    }
}

fn distance(a: &[u8], b: &[u8]) -> u32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| u32::from(x.abs_diff(y)))
        .sum()
}

fn alignment(rows: &[Row]) -> Alignment {
    let mut left = Vec::with_capacity(rows.len() * WIDTH);
    let mut right = Vec::with_capacity(rows.len() * WIDTH);
    let mut scores = Vec::new();
    let mut best_r = (-1.0, 0);
    for step in -MAX_SHIFT..=MAX_SHIFT {
        left.clear();
        right.clear();
        for pair in rows.windows(2) {
            let (a, b) = overlap(&pair[0], &pair[1], step);
            left.extend_from_slice(a);
            right.extend_from_slice(b);
        }
        let mad = f64::from(distance(&left, &right)) / left.len() as f64;
        scores.push((mad, step));
        let r = pearson_r(&left, &right);
        if r > best_r.0 {
            best_r = (r, step);
        }
    }
    scores.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    Alignment {
        best_step: scores[0].1,
        mad: scores[0].0,
        runner_up_step: scores[1].1,
        runner_up_mad: scores[1].0,
        correlation_step: best_r.1,
        correlation: best_r.0,
    }
}

// Test two consecutive pixels of a flat tint (k,k,k+d). The high byte has
// display column i+3, since the strip starts at column 1.
fn phases(rows: &[Row]) -> [[usize; 3]; 3] {
    let mut counts = [[0; 3]; 3];
    for (y, row) in rows.iter().enumerate() {
        for (i, p) in row.windows(6).enumerate() {
            if p[0].abs_diff(p[1]) <= 1
                && (18..=36).contains(&p[2].saturating_sub(p[0]))
                && (0..3).all(|k| p[k].abs_diff(p[k + 3]) <= 1)
            {
                for (bins, stride) in counts.iter_mut().zip(STRIDE - 1..=STRIDE + 1) {
                    bins[((OUTER * y + i + 3) % stride) % 3] += 1;
                }
            }
        }
    }
    counts
}

fn permutation_counts(rows: &[Row], observed: f64, repeats: usize) -> (usize, usize) {
    // Compute pair costs once. Each shuffle then just adds the 22 selected edges.
    let mut tables = Vec::new();
    for step in -MAX_SHIFT..=MAX_SHIFT {
        let mut costs = [[0_u16; ROWS]; ROWS];
        for (i, a) in rows.iter().enumerate() {
            for (j, b) in rows.iter().enumerate() {
                let (x, y) = overlap(a, b, step);
                costs[i][j] = distance(x, y) as u16;
            }
        }
        tables.push((step, costs));
    }
    let mut order: [usize; ROWS] = std::array::from_fn(|i| i);
    let mut rng = Sampler(606);
    let (mut fixed, mut any) = (0, 0);
    for _ in 0..repeats {
        rng.shuffle(&mut order);
        let mut matched = false;
        for (step, costs) in &tables {
            let n = (WIDTH - step.unsigned_abs() as usize) * (ROWS - 1);
            let sum: u32 = order.windows(2).map(|p| u32::from(costs[p[0]][p[1]])).sum();
            if f64::from(sum) / n as f64 <= observed {
                fixed += usize::from(*step == STEP);
                matched = true;
            }
        }
        any += usize::from(matched);
    }
    (fixed, any)
}

fn measure(rows: &[Row]) -> (Alignment, [Alignment; 2], [[usize; 3]; 3]) {
    (
        alignment(rows),
        [alignment(&rows[..12]), alignment(&rows[11..])],
        phases(rows),
    )
}

pub fn verify(series: &[u8]) -> Result<Report> {
    let prefix = series.get(..FRAMES).ok_or(UfscError::InsufficientSamples {
        required: FRAMES,
        actual: series.len(),
    })?;
    let rows: Vec<Row> = prefix
        .chunks_exact(500)
        .map(|r| std::array::from_fn(|i| r[1 + i]))
        .collect();
    let (all, halves, phase_counts) = measure(&rows);
    let permutations = 10_000;
    let (fixed_as_good, any_as_good) = permutation_counts(&rows, all.mad, permutations);
    Ok(Report {
        all,
        halves,
        phase_counts,
        stride_bytes: STRIDE,
        offsets_tested: (2 * MAX_SHIFT + 1) as usize,
        compared_bytes: (ROWS - 1) * (WIDTH - STEP as usize),
        permutations,
        fixed_as_good,
        any_as_good,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    fn strip(rng: &mut Sampler, advance: usize) -> Vec<Row> {
        // A white background with tinted runs and observed quantization noise.
        let pixels: Vec<[u8; 3]> = (0..STRIDE / 3)
            .map(|_| {
                let v = if rng.index(3) == 0 {
                    100 + rng.index(100) as u8
                } else {
                    255
                };
                [v, v, v.saturating_add(24)]
            })
            .collect();
        let mut stream = pixels;
        for start in (0..stream.len() - 4).step_by(9) {
            stream[start..start + 4].fill([145, 145, 169]);
        }
        (0..ROWS)
            .map(|y| {
                std::array::from_fn(|i| {
                    let z = (y * advance + i + 1) % STRIDE;
                    let x = stream[z / 3][z % 3];
                    x.saturating_sub(rng.index(2) as u8)
                })
            })
            .collect()
    }

    fn detected(rows: &[Row]) -> bool {
        let (all, halves, counts) = measure(rows);
        matches_step(&all, &halves, &counts)
    }

    #[test]
    fn noisy_rgb_and_row_permutations() {
        calibrate(|rng| {
            let mut rows = strip(rng, OUTER);
            let ok = detected(&rows);
            rng.shuffle(&mut rows);
            (ok, detected(&rows))
        });
    }

    #[test]
    fn rejects_neighboring_pixel_and_truncated_raster() {
        let rows = strip(&mut Sampler(1), OUTER + 3);
        assert_eq!(alignment(&rows).best_step, 58);
        assert!(!detected(&rows));
        assert!(verify(&[0; FRAMES - 1]).is_err());
    }
}
