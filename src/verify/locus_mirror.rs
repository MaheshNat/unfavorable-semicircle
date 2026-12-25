//! The low episode bit selects a path. The next three bits predict
//! reflections about the measured axes. Derive the signs from unchanged
//! corners and test the remaining two positions independently.

mod order;

use super::{
    dualcon::Order,
    geometry::{add, dot, scale, sub, Point},
    video,
};
use crate::error::{Result, UfscError};
use order::OrderReport;
use serde::Serialize;

const FACES: usize = 131_025;
const BLOCKS: usize = 8;
pub const EPISODES: usize = 2 * BLOCKS;
pub const DISPLAY: usize = 1 + 6 * FACES;
type Quad = [Point; 4];
type Sample = Option<[f32; 3]>;

// Published color-space calibration. These axes and the lattice fit are
// frozen for the second path and for every control.
const CENTER: Point = [115.859992810203, 118.595828783101, 77.794716031892];
const AXES: [Point; 3] = [
    [-0.373407444372, 0.927667247364, -0.000601233215],
    [0.916477973344, 0.368802988755, -0.155088628483],
    [0.143648904253, 0.058462265392, 0.987900378913],
];
const CELL: Point = [1.2408, 1.2408, 1.2375];
const BOX: Point = [-29.144, -34.75, 19.252];

fn sample(frame: &video::Frame) -> Sample {
    let [y, u, v] = video::planes(frame).map(|values| {
        values.iter().map(|&x| u32::from(x)).sum::<u32>() as f32 / values.len() as f32
    });
    let (l, u, v) = (1.164 * (y - 16.), u - 128., v - 128.);
    let rgb = [l + 1.596 * v, l - 0.392 * u - 0.813 * v, l + 2.017 * u];
    if rgb.iter().sum::<f32>() <= 30. {
        return None;
    }
    let centered = sub(rgb.map(f64::from), CENTER);
    Some(AXES.map(|axis| dot(axis, centered) as f32))
}

pub struct Track {
    lead: bool,
    data: Vec<Sample>,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            lead: true,
            data: Vec::with_capacity(DISPLAY - 1),
        }
    }
}

impl Track {
    pub fn push(&mut self, frame: &video::Frame) {
        if self.lead {
            self.lead = false;
        } else {
            self.data.push(sample(frame));
        }
    }
}

fn reflect(p: Point, mask: usize) -> Point {
    std::array::from_fn(|k| if mask >> k & 1 == 0 { p[k] } else { -p[k] })
}

fn slot(i: usize, swapped: bool) -> usize {
    if swapped && (i == 1 || i == 4) {
        5 - i
    } else {
        i
    }
}

fn odd(mask: usize) -> bool {
    mask.count_ones() % 2 == 1
}

#[derive(Serialize)]
pub struct Pair {
    pub blocks: [usize; 2],
    pub observed_mask: usize,
    pub diagonal_pairs: usize,
    pub swapped: bool,
    pub diagonal_r: f64,
    pub assignment_rank: usize,
}

fn assignment_rank(cost: &[[f64; 6]; 6], swapped: bool) -> usize {
    // The 36 pairwise costs suffice for all 720 permutations. No need to
    // revisit millions of observations for each assignment.
    let score = |p: [usize; 6]| {
        p.into_iter()
            .enumerate()
            .map(|(i, j)| cost[i][j])
            .sum::<f64>()
    };
    let target = score(std::array::from_fn(|i| slot(i, swapped)));
    let mut p = [0, 1, 2, 3, 4, 5];
    let mut rank = 1;
    loop {
        rank += usize::from(score(p) < target);
        let Some(k) = (0..5).rev().find(|&i| p[i] < p[i + 1]) else {
            break;
        };
        let mut j = 5;
        while p[j] < p[k] {
            j -= 1;
        }
        p.swap(k, j);
        p[k + 1..].reverse();
    }
    rank
}

fn compare(x: &[Sample], y: &[Sample], a: usize, b: usize) -> Result<Pair> {
    let mut signs = [0.; 3];
    let mut xx = 0.;
    let mut yy = 0.;
    let mut xy = [0.; 3];
    let mut n = 0;
    // Sufficient statistics per six-slot assignment, split by axis.
    let mut cross = [[[0.; 3]; 6]; 6];
    let mut squares = [[0.; 6]; 6];
    let mut counts = [[0_usize; 6]; 6];
    for (left, right) in x.chunks_exact(6).zip(y.chunks_exact(6)) {
        for i in [0, 2, 3, 5] {
            if let (Some(u), Some(v)) = (left[i], right[i]) {
                for k in 0..3 {
                    signs[k] += f64::from(u[k]) * f64::from(v[k]);
                }
            }
        }
        if let (Some(j), Some(k), Some(l), Some(m)) = (left[1], left[4], right[1], right[4]) {
            let p = sub(j.map(f64::from), k.map(f64::from));
            let q = sub(l.map(f64::from), m.map(f64::from));
            xx += dot(p, p);
            yy += dot(q, q);
            for i in 0..3 {
                xy[i] += p[i] * q[i];
            }
            n += 1;
        }
        for (i, u) in left.iter().enumerate() {
            let Some(u) = u else {
                continue;
            };
            let u = u.map(f64::from);
            let len = dot(u, u);
            for (j, v) in right.iter().enumerate() {
                let Some(v) = v else {
                    continue;
                };
                let v = v.map(f64::from);
                for k in 0..3 {
                    cross[i][j][k] += u[k] * v[k];
                }
                squares[i][j] += len + dot(v, v);
                counts[i][j] += 1;
            }
        }
    }
    if xx == 0. || yy == 0. || counts.iter().flatten().any(|&n| n == 0) {
        return Err(UfscError::Calibration(
            "insufficient shared LOCUS corners".into(),
        ));
    }
    let mask = signs
        .iter()
        .enumerate()
        .fold(0, |m, (i, &s)| m | (usize::from(s < 0.) << i));
    let diagonal_r = reflect(xy, mask).iter().sum::<f64>() / (xx * yy).sqrt();
    let cost = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            (squares[i][j] - 2. * reflect(cross[i][j], mask).iter().sum::<f64>())
                / counts[i][j] as f64
        })
    });
    Ok(Pair {
        blocks: [a, b],
        observed_mask: mask,
        diagonal_pairs: n,
        swapped: diagonal_r < 0.,
        diagonal_r,
        assignment_rank: assignment_rank(&cost, odd(a ^ b)),
    })
}

#[derive(Serialize)]
pub struct PathReport {
    pub masks: [usize; 8],
    pub odd_swaps: [bool; 8],
    pub pairs: Vec<Pair>,
    pub best_of_720: usize,
    pub order: OrderReport,
}

fn average(group: [&[Sample]; BLOCKS]) -> Result<Vec<Quad>> {
    let mut quads = Vec::with_capacity(FACES);
    for i in 0..FACES {
        let mut sum = [[0.; 3]; 6];
        let mut count = [0; 6];
        for (block, data) in group.iter().enumerate() {
            for k in 0..6 {
                if let Some(v) = data[i * 6 + slot(k, odd(block))] {
                    sum[k] = add(sum[k], reflect(v.map(f64::from), block));
                    count[k] += 1;
                }
            }
        }
        if count.contains(&0) {
            return Err(UfscError::Calibration(
                "unobserved LOCUS corner in all eight copies".into(),
            ));
        }
        let value = |k: usize| {
            let p = scale(sum[k], 1. / f64::from(count[k]));
            // The first axis is reversed to express the box in the
            // right-handed order used by the contouring walk.
            let p = [-p[0], p[1], p[2]];
            std::array::from_fn(|j| (p[j] - BOX[j]) / CELL[j] + 64.)
        };
        quads.push([
            scale(add(value(0), value(5)), 0.5),
            value(1),
            scale(add(value(2), value(3)), 0.5),
            value(4),
        ]);
    }
    Ok(quads)
}

fn path(group: [&[Sample]; BLOCKS], grid: &Order) -> Result<PathReport> {
    let mut pairs = Vec::new();
    let mut masks = [0; 8];
    let mut odd_swaps = [false; 8];
    for a in 0..BLOCKS {
        for b in a + 1..BLOCKS {
            let evidence = compare(group[a], group[b], a, b)?;
            if a == 0 {
                masks[b] = evidence.observed_mask;
                odd_swaps[b] = evidence.swapped;
            }
            pairs.push(evidence);
        }
    }
    let best_of_720 = pairs.iter().filter(|p| p.assignment_rank == 1).count();
    let order = order::measure(grid, &average(group)?)?;
    Ok(PathReport {
        masks,
        odd_swaps,
        pairs,
        best_of_720,
        order,
    })
}

#[derive(Serialize)]
pub struct Report {
    pub frames: usize,
    pub faces_per_block: usize,
    pub matching_blocks: usize,
    pub matching_pairs: usize,
    pub paths: [PathReport; 2],
}

impl Report {
    pub fn passed(&self) -> bool {
        self.matching_blocks == BLOCKS
            && self.paths.iter().all(|p| p.order.passed())
            && self.matching_pairs >= 55
    }
}

pub fn verify(tracks: &[Track]) -> Result<Report> {
    if tracks.len() != EPISODES || tracks.iter().any(|part| part.data.len() != DISPLAY - 1) {
        return Err(UfscError::InvalidFormat(
            "expected sixteen complete LOCUS display streams".into(),
        ));
    }
    let grid = Order::new(7);
    let group = |path: usize| std::array::from_fn(|i| tracks[2 * i + path].data.as_slice());
    let paths = [path(group(0), &grid)?, path(group(1), &grid)?];
    let matching_blocks = (0..BLOCKS)
        .filter(|&i| {
            paths
                .iter()
                .all(|p| p.masks[i] == i && p.odd_swaps[i] == odd(i))
        })
        .count();
    let matching_pairs = paths
        .iter()
        .flat_map(|p| &p.pairs)
        .filter(|p| {
            let expected = p.blocks[0] ^ p.blocks[1];
            p.observed_mask == expected && p.swapped == odd(expected)
        })
        .count();
    Ok(Report {
        frames: EPISODES * (DISPLAY - 1),
        faces_per_block: FACES * 2,
        matching_blocks,
        matching_pairs,
        paths,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::{calibrate, Sampler};

    #[test]
    fn reflected_corner_order_and_omitted_swap() {
        calibrate(|rng| {
            let base: Vec<Point> = (0..6 * 256)
                .map(|_| std::array::from_fn(|_| rng.index(100) as f64 - 50.))
                .collect();
            let raw: Vec<_> = base.iter().map(|p| Some(p.map(|v| v as f32))).collect();
            let mut check = |mask: usize, swap: bool| {
                let other: Vec<_> = (0..base.len())
                    .map(|i| {
                        let p = base[i / 6 * 6 + slot(i % 6, swap)];
                        Some(reflect(p, mask).map(|v| v as f32 + rng.index(5) as f32 - 2.))
                    })
                    .collect();
                compare(&raw, &other, 0, mask).is_ok_and(|p| {
                    p.observed_mask == mask && p.swapped == odd(mask) && p.assignment_rank == 1
                })
            };
            let hit = (0..BLOCKS).all(|m| check(m, odd(m)));
            (hit, check(1, false))
        });
    }

    #[test]
    fn missing_or_dark_observations_are_inconclusive() {
        assert!(verify(&[]).is_err());
        assert!(compare(&[None; 6], &[None; 6], 0, 1).is_err());
        let mut frame = [128; 3750];
        frame[..2500].fill(16);
        assert!(sample(&frame).is_none());
    }

    #[test]
    fn mirror_is_an_involution() {
        let mut rng = Sampler(1);
        for mask in 0..8 {
            let p = std::array::from_fn(|_| rng.index(128) as f64 - 64.);
            assert_eq!(reflect(reflect(p, mask), mask), p);
            for i in 0..6 {
                assert_eq!(slot(slot(i, odd(mask)), odd(mask)), i);
            }
        }
    }
}
