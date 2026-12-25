//! Test the fixed depth-seven box before imposing any order. The optional
//! path fit then asks how many discontinuities survive near-cell ambiguity.

use super::Quad;
use crate::error::{Result, UfscError};
use crate::verify::{
    dualcon::{Edge, Order},
    geometry::{add, dot, scale, sub},
    sampling::Sampler,
};
use serde::Serialize;

const SIDE: usize = 128;
const KEEP: usize = 24;
const RESTART: f64 = 12.;
const PERMUTATIONS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

#[derive(Clone, Copy)]
struct Choice {
    edge: Edge,
    rank: u32,
    loss: f64,
}

// Separate the center likelihood from the four centered corners. Winding
// uses all 24 axis/orientation choices, without granting either of the two
// claimed windings an advantage from the subsequent grid fit.
fn candidates(q: Quad, grid: &Order, choices: &mut Vec<Choice>) -> usize {
    let center = scale(q.into_iter().fold([0.; 3], add), 0.25);
    let shape = q.map(|p| sub(p, center));
    let base = center.map(|x| x.floor() as i32);
    let mut best = (f64::INFINITY, 0);
    choices.clear();
    for axis in 0..3 {
        let example = Edge { axis, low: [0; 3] };
        let ring = example
            .ring()
            .map(|v| scale(sub(v, example.center()), 0.86));
        let mut costs = [0.; 2];
        for mode in 0..8 {
            let mut cost = 0.;
            for (i, &p) in shape.iter().enumerate() {
                let j = if mode < 4 {
                    (mode + i) % 4
                } else {
                    (mode + 4 - i) % 4
                };
                let d = sub(p, ring[j]);
                cost += dot(d, d);
            }
            if cost < best.0 {
                best = (cost, mode);
            }
            if mode == 0 || mode == 7 {
                costs[mode / 7] = cost / 0.25_f64.powi(2);
            }
        }
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let delta = [dx, dy, dz];
                    let low = std::array::from_fn(|k| {
                        (base[k] + delta[k] - i32::from(k != axis)) as usize
                    });
                    let edge = Edge { axis, low };
                    if let Some(rank) = grid.rank(edge) {
                        let d = sub(edge.center(), center);
                        let distance = dot(d, d) / 0.20_f64.powi(2);
                        for cost in costs {
                            choices.push(Choice {
                                edge,
                                rank,
                                loss: 0.5 * (distance + cost),
                            });
                        }
                    }
                }
            }
        }
    }
    if choices.len() > KEEP {
        choices.select_nth_unstable_by(KEEP, |a, b| a.loss.total_cmp(&b.loss));
        choices.truncate(KEEP);
    }
    best.1
}

#[derive(Clone, Copy)]
struct State {
    rank: u32,
    cost: f64,
    breaks: usize,
}

#[derive(Default)]
struct Walk {
    previous: Vec<State>,
    next: Vec<State>,
}

impl Walk {
    /// In increasing rank order the possible predecessors form a growing
    /// prefix. Reuse its best cost instead of comparing every pair.
    fn advance(&mut self, row: &mut [Choice]) -> Result<()> {
        if row.is_empty() {
            return Err(UfscError::Calibration(
                "no interior edge within the LOCUS box".into(),
            ));
        }
        row.sort_unstable_by_key(|c| c.rank);
        let cheapest = self
            .previous
            .iter()
            .min_by(|a, b| a.cost.total_cmp(&b.cost));
        let mut cost = cheapest.map_or(0., |s| s.cost + RESTART);
        let mut breaks = cheapest.map_or(0, |s| s.breaks + 1);
        let mut i = 0;
        self.next.clear();
        for c in row {
            while i < self.previous.len() && self.previous[i].rank < c.rank {
                let s = self.previous[i];
                if s.cost < cost {
                    cost = s.cost;
                    breaks = s.breaks;
                }
                i += 1;
            }
            self.next.push(State {
                rank: c.rank,
                cost: cost + c.loss,
                breaks,
            });
        }
        std::mem::swap(&mut self.next, &mut self.previous);
        Ok(())
    }

    fn breaks(&self) -> usize {
        self.previous
            .iter()
            .min_by(|a, b| a.cost.total_cmp(&b.cost))
            .map_or(0, |s| s.breaks)
    }
}

fn rate<T: Ord + Copy>(edges: &[Edge], key: impl Fn(Edge) -> T) -> f64 {
    let mut prev = None;
    let mut advances = 0;
    for &e in edges {
        let r = key(e);
        if prev.is_some_and(|p| r > p) {
            advances += 1;
        }
        prev = Some(r);
    }
    advances as f64 / edges.len().saturating_sub(1).max(1) as f64
}

fn alternative(edge: Edge, perm: [usize; 3], mask: usize) -> Edge {
    let mut axis = 0;
    let low = std::array::from_fn(|i| {
        let k = perm[i];
        if k == edge.axis {
            axis = i;
        }
        if mask >> i & 1 == 0 {
            edge.low[k]
        } else {
            SIDE - 1 - usize::from(k != edge.axis) - edge.low[k]
        }
    });
    Edge { axis, low }
}

fn shifted_breaks(sample: &[Vec<Choice>], grid: &Order) -> Result<[usize; 6]> {
    let mut counts = [0; 6];
    let mut options = Vec::with_capacity(KEEP);
    for (i, score) in counts.iter_mut().enumerate() {
        let mut walk = Walk::default();
        for row in sample {
            options.clear();
            for &c in row {
                let mut edge = c.edge;
                let x = &mut edge.low[i / 2];
                *x = if i % 2 == 0 {
                    x.wrapping_sub(1)
                } else {
                    *x + 1
                };
                if let Some(rank) = grid.rank(edge) {
                    options.push(Choice {
                        edge,
                        rank,
                        loss: c.loss,
                    });
                }
            }
            walk.advance(&mut options)?;
        }
        *score = walk.breaks();
    }
    Ok(counts)
}

#[derive(Serialize)]
pub struct OrderReport {
    pub faces: usize,
    pub nearest_forward: f64,
    pub best_other_orientation: f64,
    pub morton: f64,
    pub shuffled: f64,
    pub winding: [usize; 8],
    pub restarts: usize,
    pub fitted_forward: f64,
    pub shift_sample: usize,
    pub shifted_restarts: [usize; 6],
    pub corner_span: [usize; 3],
}

impl OrderReport {
    pub(super) fn passed(&self) -> bool {
        self.nearest_forward >= 0.95
            && self.nearest_forward
                > self
                    .best_other_orientation
                    .max(self.morton)
                    .max(self.shuffled)
            && self.winding[0] + self.winding[7] > self.faces / 2
            && self.restarts * 1000 < self.faces
            && self
                .shifted_restarts
                .iter()
                .all(|&s| s > 0 && s >= 20 * self.restarts)
    }
}

pub(super) fn measure(grid: &Order, quads: &[Quad]) -> Result<OrderReport> {
    let mut choices = Vec::with_capacity(3 * 2 * 27);
    let mut edges = Vec::with_capacity(quads.len());
    let mut winding = [0; 8];
    let mut walk = Walk::default();
    let mut sample = Vec::new();
    let (mut lower, mut upper) = ([SIDE; 3], [0; 3]);
    for (i, &quad) in quads.iter().enumerate() {
        let mode = candidates(quad, grid, &mut choices);
        winding[mode] += 1;
        let Some(c) = choices.iter().min_by(|a, b| a.loss.total_cmp(&b.loss)) else {
            return Err(UfscError::Calibration(
                "LOCUS face outside the depth-seven box".into(),
            ));
        };
        edges.push(c.edge);
        for k in 0..3 {
            lower[k] = lower[k].min(c.edge.low[k]);
            upper[k] = upper[k].max(c.edge.low[k] + usize::from(k != c.edge.axis));
        }
        // Eleven 600-face stretches spaced 13,000 faces apart per path.
        if i % 13_000 < 600 && i - i % 13_000 + 700 < quads.len() {
            sample.push(choices.clone());
        }
        walk.advance(&mut choices)?;
    }
    let shifted_restarts = shifted_breaks(&sample, grid)?;
    let restarts = walk.breaks();
    let faces = quads.len();
    let corner_span = std::array::from_fn(|k| upper[k] + 1 - lower[k]);
    let fitted_forward = 1. - restarts as f64 / (faces - 1) as f64;
    let morton = rate(&edges, Edge::morton);
    let rank = |e| grid.rank(e);
    let nearest_forward = rate(&edges, rank);
    let mut best_other_orientation = 0_f64;
    for perm in PERMUTATIONS {
        for mask in 0..8 {
            if perm != [0, 1, 2] || mask != 0 {
                best_other_orientation =
                    best_other_orientation.max(rate(&edges, |e| rank(alternative(e, perm, mask))));
            }
        }
    }
    Sampler(9).shuffle(&mut edges);
    let shuffled = rate(&edges, rank);
    Ok(OrderReport {
        faces,
        nearest_forward,
        best_other_orientation,
        morton,
        shuffled,
        winding,
        restarts,
        fitted_forward,
        shift_sample: sample.len(),
        shifted_restarts,
        corner_span,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    #[test]
    fn ordered_grid_against_shuffled_faces() {
        let grid = Order::new(7);
        calibrate(|rng| {
            let mut planted = Vec::new();
            for _ in 0..600 {
                let e = Edge {
                    axis: rng.index(3),
                    low: std::array::from_fn(|_| 8 + rng.index(112)),
                };
                let mut quad = e.ring();
                if rng.index(2) == 1 {
                    quad.reverse();
                }
                let center = e.center();
                for p in &mut quad {
                    *p = add(center, scale(sub(*p, center), 0.86));
                    // A centered quantization error with 0.25 cell RMS.
                    for x in p {
                        *x += (rng.index(4096) as f64 / 4096. - 0.5) * 12_f64.sqrt() * 0.25;
                    }
                }
                planted.push((grid.rank(e), quad));
            }
            planted.sort_unstable_by_key(|p| p.0);
            let mut choices = Vec::new();
            let mut nearest = Vec::new();
            for (_, q) in planted {
                candidates(q, &grid, &mut choices);
                if let Some(c) = choices.iter().min_by(|a, b| a.loss.total_cmp(&b.loss)) {
                    nearest.push(c.edge);
                }
            }
            let detect = |v: &[Edge]| rate(v, |e| grid.rank(e)) >= 0.95;
            let hit = detect(&nearest);
            rng.shuffle(&mut nearest);
            (hit, detect(&nearest))
        });
    }

    #[test]
    fn ambiguity_can_bridge_a_gap_but_an_inversion_costs_a_restart() -> Result<()> {
        let mut path = Walk::default();
        let choice = |rank, loss| Choice {
            rank,
            loss,
            edge: Edge {
                low: [0; 3],
                axis: 0,
            },
        };
        path.advance(&mut [choice(1, 0.)])?;
        path.advance(&mut [choice(8, 0.), choice(3, 1.)])?;
        path.advance(&mut [choice(6, 0.)])?;
        assert_eq!(path.breaks(), 0);
        path.advance(&mut [choice(0, 0.)])?;
        assert_eq!(path.breaks(), 1);
        Ok(())
    }
}
