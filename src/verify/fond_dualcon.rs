//! FOND transmits directions, not depths. Rank all interior octree edges
//! near a line of sight, then allow just one edge per emitted face.

use super::{
    dualcon::{Edge, Order},
    geometry::{add, dot, scale, sub, unit, Point},
    sampling::Sampler,
    video,
};
use crate::error::{Result, UfscError};
use crate::signal::median;
use serde::Serialize;

const CELLS: usize = 5700;
pub const FRAMES: usize = CELLS / 2 * 15 + 1;
const ORIGIN: Point = [1.4, 1.8, 1.6]; // fitted on episodes 0–3
type Direction = Option<Point>;
type Corners = [Direction; 4];

pub fn color(frame: &video::Frame) -> [u8; 3] {
    video::planes(frame).map(video::median)
}

/// Ignore the isolated first frame. Verify the observed 7/8 cadence
/// separately in every episode before collapsing the interiors of the holds.
pub fn holds(frames: &[[u8; 3]]) -> Result<Vec<Point>> {
    if frames.len() != FRAMES {
        return Err(UfscError::InvalidFormat(format!(
            "expected {FRAMES} frames per FOND part"
        )));
    }
    let mut transitions = [0_u32; 15];
    for (i, w) in frames.windows(2).enumerate() {
        transitions[i % 15] += u32::from(w[0][0].abs_diff(w[1][0]));
    }
    if transitions
        .iter()
        .enumerate()
        .any(|(i, &x)| i != 0 && i != 7 && x >= transitions[0].min(transitions[7]))
    {
        return Err(UfscError::InvalidFormat("missing FOND hold cadence".into()));
    }
    let mut colors = Vec::with_capacity(CELLS);
    for pair in frames[1..].chunks_exact(15) {
        for part in [&pair[1..6], &pair[8..14]] {
            let yuv = std::array::from_fn(|k| {
                let mut v = [0; 6];
                for (slot, p) in v.iter_mut().zip(part) {
                    *slot = p[k];
                }
                v[..part.len()].sort_unstable();
                (f64::from(v[(part.len() - 1) / 2]) + f64::from(v[part.len() / 2])) / 2.
            });
            colors.push(video::bt601(yuv));
        }
    }
    Ok(colors)
}

fn chroma(p: Point) -> Direction {
    p.iter()
        .all(|&x| x >= 12.)
        .then(|| scale(p, p.iter().sum::<f64>().recip()))
}

fn average(a: Direction, b: Direction) -> Direction {
    match (a, b) {
        (Some(x), Some(y)) => Some(scale(add(x, y), 0.5)),
        _ => a.or(b),
    }
}

fn corners(p: &[Direction]) -> Corners {
    [average(p[0], p[5]), p[1], average(p[2], p[3]), p[4]]
}

fn face_ray([a, b, c, d]: Corners) -> Direction {
    let diagonal = |x: Direction, y: Direction| x.zip(y).map(|(u, v)| add(u, v));
    average(diagonal(a, c), diagonal(b, d)).map(unit)
}

#[derive(Serialize)]
pub struct Sixes {
    pub repeat_over_side: f64,
    pub closing_ratio: f64,
}

impl Sixes {
    fn matches(&self) -> bool {
        self.repeat_over_side < 0.5 && self.closing_ratio < 0.5
    }
}

fn sixes(s: &[Direction]) -> Option<Sixes> {
    let dist = |v: Point| v[0].hypot(v[1]);
    let mut lengths: [Vec<f64>; 6] = std::array::from_fn(|_| Vec::new());
    let mut correct = Vec::new();
    let mut other = Vec::new();
    for f in s.chunks_exact(6) {
        for j in 0..6 {
            if let (Some(a), Some(b)) = (f[j], f[(j + 1) % 6]) {
                lengths[j].push(dist(sub(a, b)));
            }
        }
        if let [Some(a), Some(b), Some(c), Some(d)] = corners(f) {
            correct.push(dist(sub(add(a, c), add(b, d))));
            other.push(dist(sub(add(a, b), add(c, d))));
        }
    }
    let [ab, bc, cc, cd, da, aa] = lengths.each_ref().map(|v| median(v));
    let side = ab.min(bc).min(cd).min(da);
    let wrong = median(&other);
    (side > 0. && wrong > 0.).then(|| Sixes {
        repeat_over_side: aa.max(cc) / side,
        closing_ratio: median(&correct) / wrong,
    })
}

// At a fixed dominant coordinate the nearest accepted point can be at
// most one lattice step either side of the rounded ray intersection.
fn intersect(ray: Point, side: usize, mut emit: impl FnMut(Edge)) {
    let m = if ray[0] >= ray[1].max(ray[2]) {
        0
    } else if ray[1] >= ray[2] {
        1
    } else {
        2
    };
    let (p, q) = ((m + 1) % 3, (m + 2) % 3);
    for axis in 0..3 {
        let off = |i| if i == axis { 0.5 } else { 1.0 };
        for i in 0..side {
            let z = i as f64 + off(m) - ORIGIN[m];
            if z <= 0. {
                continue;
            }
            let t = z / ray[m];
            let round = |k: usize| (ORIGIN[k] + t * ray[k] - off(k)).round() as i32;
            let (x, y) = (round(p), round(q));
            for j in (x - 1).max(0)..=(x + 1).min(side as i32 - 1) {
                for k in (y - 1).max(0)..=(y + 1).min(side as i32 - 1) {
                    let mut low = [0; 3];
                    low[m] = i;
                    low[p] = j as usize;
                    low[q] = k as usize;
                    let edge = Edge { axis, low };
                    let delta = sub(edge.center(), ORIGIN);
                    let along = dot(delta, ray);
                    if along > 0. && dot(delta, delta) - along * along <= 0.25 {
                        emit(edge);
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Candidate {
    rank: u32,
    edge: Edge,
}

fn options(grid: &Order, side: usize, ray: Point) -> Vec<Candidate> {
    let mut choices = Vec::new();
    intersect(ray, side, |edge| {
        if let Some(rank) = grid.rank(edge) {
            choices.push(Candidate { rank, edge });
        }
    });
    choices.sort_unstable_by_key(|a| std::cmp::Reverse(a.rank));
    choices
}

/// Patience sorting in descending order *within* a face prevents two
/// candidates for that face from extending one another. Backlinks retain
/// the selected placements for a separate winding test.
fn chain(rows: &[Vec<Candidate>]) -> Vec<(usize, Edge)> {
    let mut nodes = Vec::new();
    let mut ends: Vec<(u32, usize)> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for &Candidate { rank, edge } in row {
            let j = ends.partition_point(|&(r, _)| r < rank);
            let parent = j.checked_sub(1).map(|k| ends[k].1);
            let id = nodes.len();
            nodes.push((i, edge, parent));
            if j == ends.len() {
                ends.push((rank, id));
            } else {
                ends[j] = (rank, id);
            }
        }
    }
    let mut placed = Vec::with_capacity(ends.len());
    let mut next = ends.last().map(|&(_, i)| i);
    while let Some(i) = next {
        let (face, edge, parent) = nodes[i];
        placed.push((face, edge));
        next = parent;
    }
    placed.reverse();
    placed
}

fn length<'a>(rows: impl Iterator<Item = &'a Vec<Candidate>>) -> usize {
    let mut ends = Vec::new();
    for row in rows {
        for &Candidate { rank, .. } in row {
            let j = ends.partition_point(|&r| r < rank);
            if j == ends.len() {
                ends.push(rank);
            } else {
                ends[j] = rank;
            }
        }
    }
    ends.len()
}

fn best_orientation(edge: Edge, corners: Corners) -> Option<usize> {
    if corners.iter().flatten().count() < 3 {
        return None;
    }
    let ring = edge.ring().map(|p| unit(sub(p, ORIGIN)));
    let mut errors = [0.; 8];
    for (i, corner) in corners.iter().enumerate() {
        if let Some(direction) = corner {
            let u = unit(*direction);
            for (k, error) in errors.iter_mut().enumerate() {
                let j = if k < 4 { (k + i) % 4 } else { (k + 4 - i) % 4 };
                let diff = sub(u, ring[j]);
                *error += dot(diff, diff);
            }
        }
    }
    let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
    order.sort_unstable_by(|&a, &b| errors[a].total_cmp(&errors[b]));
    (errors[order[0]] < errors[order[1]]).then_some(order[0])
}

#[derive(Serialize)]
pub struct Report {
    pub faces: usize,
    pub phase: [Option<Sixes>; 6],
    pub first_half_share: f64,
    pub usable: usize,
    pub placed: usize,
    pub dualcon: f64,
    pub morton: f64,
    pub depth_five: f64,
    pub reversed: f64,
    pub shuffled: f64,
    pub orientations: [usize; 8],
    pub winding_z: f64,
}

impl Report {
    pub fn passed(&self) -> bool {
        self.phase[0].as_ref().is_some_and(Sixes::matches)
            && !self.phase[1..].iter().flatten().any(Sixes::matches)
            && self.first_half_share >= 0.85
            && self.dualcon >= 0.85
            && [self.morton, self.depth_five, self.reversed, self.shuffled]
                .iter()
                .all(|&v| v < 0.75)
            && self.orientations[1..7]
                .iter()
                .all(|&n| n < self.orientations[0].min(self.orientations[7]))
            && self.winding_z > 24.
    }
}

pub fn verify(rgb: &[Point]) -> Result<Report> {
    if rgb.len() != 8 * CELLS || rgb.iter().flatten().any(|x| !x.is_finite()) {
        return Err(UfscError::InvalidFormat(
            "expected eight FOND color lists".into(),
        ));
    }
    let data: Vec<_> = rgb.iter().copied().map(chroma).collect();
    let (first, held) = data.split_at(4 * CELLS);
    let phase = std::array::from_fn(|i| sixes(&held[i..]));
    let read = |s: &[Direction]| {
        s.chunks_exact(6)
            .map(corners)
            .filter_map(|c| face_ray(c).map(|r| (c, r)))
            .collect::<Vec<_>>()
    };
    let grid = Order::new(6);
    let first_half_share = {
        let faces = read(first);
        let rows: Vec<_> = faces.iter().map(|&(_, r)| options(&grid, 64, r)).collect();
        length(rows.iter()) as f64 / faces.len().max(1) as f64
    };
    let faces = read(held);
    let usable = faces.len();
    let share = |n: usize| n as f64 / usable.max(1) as f64;
    let mut rows: Vec<_> = faces.iter().map(|&(_, r)| options(&grid, 64, r)).collect();
    let placements = chain(&rows);
    let placed = placements.len();
    let reversed = share(length(rows.iter().rev()));
    let mut perm: Vec<_> = (0..usable).collect();
    Sampler(7).shuffle(&mut perm);
    let shuffled = share(length(perm.into_iter().map(|i| &rows[i])));
    for row in &mut rows {
        for c in row.iter_mut() {
            c.rank = c.edge.morton();
        }
        row.sort_unstable_by_key(|a| std::cmp::Reverse(a.rank));
    }
    let morton = share(length(rows.iter()));
    let smaller = Order::new(5);
    let coarse: Vec<_> = faces
        .iter()
        .map(|&(_, r)| options(&smaller, 32, r))
        .collect();
    let depth_five = share(length(coarse.iter()));
    let mut orientations = [0; 8];
    for (i, e) in placements {
        if let Some(k) = best_orientation(e, faces[i].0) {
            orientations[k] += 1;
        }
    }
    let n = orientations.iter().sum::<usize>() as f64;
    let hits = (orientations[0] + orientations[7]) as f64;
    let winding_z = if n == 0. {
        0.
    } else {
        (hits - 0.25 * n) / (n * 0.25 * 0.75).sqrt()
    };
    Ok(Report {
        faces: data.len() / 6,
        phase,
        first_half_share,
        usable,
        placed,
        dualcon: share(placed),
        morton,
        depth_five,
        reversed,
        shuffled,
        orientations,
        winding_z,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    #[test]
    fn noisy_forward_faces_and_shuffled_lists() {
        let grid = Order::new(6);
        calibrate(|rng| {
            let mut rows = Vec::new();
            for _ in 0..512 {
                let e = Edge {
                    axis: rng.index(3),
                    low: std::array::from_fn(|_| 8 + rng.index(48)),
                };
                // A random 14% common gain per corner, quantization and
                // missing corners reproduce the directional measurement.
                let mut sample = [None; 6];
                for (v, i) in sample.iter_mut().zip([0, 1, 2, 2, 3, 0]) {
                    if rng.index(4) > 0 {
                        let gain = 4. * (0.86 + 0.28 * rng.index(100) as f64 / 100.);
                        *v = chroma(sub(e.ring()[i], ORIGIN).map(|x| (x * gain).round()));
                    }
                }
                if let (Some(rank), Some(ray)) = (grid.rank(e), face_ray(corners(&sample))) {
                    rows.push((rank, options(&grid, 64, ray)));
                }
            }
            rows.sort_unstable_by_key(|r| r.0);
            let accepts = |rows: &[(u32, Vec<Candidate>)]| {
                length(rows.iter().map(|x| &x.1)) as f64 >= 0.85 * rows.len() as f64
            };
            let hit = accepts(&rows);
            rng.shuffle(&mut rows);
            (hit, accepts(&rows))
        });
    }

    #[test]
    fn a_face_cannot_extend_its_own_chain() {
        let e = Edge {
            axis: 1,
            low: [2, 3, 4],
        };
        let row = |ranks: &[u32]| {
            ranks
                .iter()
                .map(|&rank| Candidate { rank, edge: e })
                .collect::<Vec<_>>()
        };
        let choices = [row(&[7, 3, 1]), row(&[4, 1]), row(&[4, 2])];
        assert_eq!(chain(&choices).len(), 2);
        assert_eq!(length(choices.iter()), 2);
    }

    #[test]
    fn oriented_ring_and_reversal_are_distinct_on_each_axis() {
        for axis in 0..3 {
            let e = Edge {
                axis,
                low: [8, 14, 21],
            };
            let mut p = e.ring().map(|x| chroma(scale(sub(x, ORIGIN), 4.)));
            assert_eq!(best_orientation(e, p), Some(0));
            p.reverse();
            assert_eq!(best_orientation(e, p), Some(7));
            p.rotate_left(1);
            assert_ne!(best_orientation(e, p), Some(7));
        }
        assert!(holds(&[]).is_err());
        assert!(verify(&[]).is_err());
    }

    #[test]
    fn decodes_alternating_hold_lengths() -> Result<()> {
        let mut frames = vec![[0; 3]];
        for _ in 0..CELLS / 2 {
            frames.extend([[16, 128, 128]; 7]);
            frames.extend([[235, 128, 128]; 8]);
        }
        let data = holds(&frames)?;
        assert_eq!(data.len(), CELLS);
        assert_eq!(data[0], [0.; 3]);
        assert_eq!(data[1], [255.; 3]);
        frames.rotate_left(1);
        assert!(holds(&frames).is_err());
        Ok(())
    }
}
