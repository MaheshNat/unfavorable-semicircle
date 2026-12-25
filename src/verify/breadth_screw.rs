//! Recover BREADTH's edge list from repeated, rotated face corners. The
//! first third can change hue, so fit extrema there instead of channel order.

use super::{
    geometry::{add, dot, norm, scale, sub, unit, Point},
    sampling::Sampler,
    video,
};
use crate::error::{Result, UfscError};
use crate::signal::{median, pearson_r};
use serde::Serialize;
use std::f64::consts::{FRAC_PI_8, TAU};
use std::ops::Range;

pub const FRAMES: usize = 788_571;
const CLEAN: usize = 262_800;
const HUE: usize = 256_000;
const CORNER: [usize; 6] = [0, 1, 2, 2, 3, 0];
const RAIL: [usize; 6] = [0, 1, 1, 1, 0, 0];
const ADVANCE: [usize; 6] = [0, 0, 1, 1, 1, 0];
const STEPS: usize = 16;
type Edge = [Point; 2];
type Color = [u8; 3];

/// Center 20 × 20 luma and corresponding 10 × 10 chroma, at quarter levels.
pub fn geometry_color(frame: &video::Frame) -> Point {
    let middle = |plane: &[u8], n: usize| {
        let skip = n / 2 - n / 5;
        let take = 2 * (n / 5);
        let sum: u32 = plane
            .chunks_exact(n)
            .skip(skip)
            .take(take)
            .flat_map(|row| &row[skip..skip + take])
            .map(|&v| u32::from(v))
            .sum();
        sum as f32 / (take * take) as f32
    };
    let [luma, cb, cr] = video::planes(frame);
    let (y, u, v) = (
        1.164 * (middle(luma, 50) - 16.),
        middle(cb, 25) - 128.,
        middle(cr, 25) - 128.,
    );
    [y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u]
        .map(|x| f64::from((4. * x).round_ties_even()) / 4.)
}

/// The archive-wide frame table omits the last two rows.
pub fn archive_color(frame: &video::Frame) -> Color {
    let mut total = [0u32; 3];
    for (y, row) in frame[..2400].chunks_exact(50).enumerate() {
        for (x, &luma) in row.iter().enumerate() {
            let k = (y / 2) * 25 + x / 2;
            let p = video::pixel(luma, frame[2500 + k], frame[3125 + k]);
            for i in 0..3 {
                total[i] += u32::from(p[i]);
            }
        }
    }
    total.map(|v| ((v + 1200) / 2400) as u8)
}

fn step(i: usize, phase: usize) -> usize {
    (17 * i + phase) / 15
}

fn repeats(samples: &[Point], phase: usize, resampled: bool) -> f64 {
    let mut distances = [Vec::new(), Vec::new()];
    let mut last = [None; 2];
    for (i, &p) in samples.iter().enumerate() {
        let j = if resampled { step(i, phase) } else { i + phase };
        let (face, pos) = (j / 6, j % 6);
        match pos {
            0 | 2 => last[pos / 2] = Some((face, p)),
            3 | 5 => {
                let k = usize::from(pos == 3);
                if let Some((f, v)) = last[k] {
                    if f == face {
                        distances[k].push(norm(sub(v, p)));
                    }
                }
            }
            _ => {}
        }
    }
    if distances.iter().any(Vec::is_empty) {
        return f64::INFINITY;
    }
    median(&distances[0]) + median(&distances[1])
}

#[derive(Serialize)]
pub struct Clock {
    pub phase: usize,
    pub score: f64,
    pub next: f64,
    pub unresampled: f64,
    pub ring_start: usize,
    pub largest_jump: f64,
}

fn clock(samples: &[Point], from: usize) -> Clock {
    let segment = &samples[from..from + 60_000];
    let mut scores: Vec<_> = (0..90).map(|k| (repeats(segment, k, true), k)).collect();
    scores.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let (score, phase) = scores[0];
    let unresampled = (0..6)
        .map(|k| repeats(segment, k, false))
        .fold(f64::INFINITY, f64::min);
    let mut jumps: [Vec<f64>; STEPS] = std::array::from_fn(|_| Vec::new());
    let mut prev = None;
    for (j, &v) in samples.iter().enumerate().skip(from) {
        let slot = step(j, phase);
        let face = slot / 6;
        match slot % 6 {
            4 => prev = Some((face, v)),
            0 => {
                if let Some((prior, p)) = prev {
                    if prior + 1 == face {
                        jumps[face % STEPS].push(norm(sub(p, v)));
                    }
                }
            }
            _ => {}
        }
    }
    let (ring_start, largest_jump) = jumps
        .iter()
        .enumerate()
        .map(|(j, v)| (j, median(v)))
        .fold((0, 0.), |a, b| if b.1 > a.1 { b } else { a });
    Clock {
        phase,
        score,
        next: scores[1].0,
        unresampled,
        ring_start,
        largest_jump,
    }
}

#[derive(Default, Clone, Copy)]
struct Corner {
    sum: Point,
    count: usize,
}

impl Corner {
    fn put(&mut self, p: Point) {
        self.sum = add(self.sum, p);
        self.count += 1;
    }

    fn value(&self) -> Option<Point> {
        (self.count > 0).then(|| scale(self.sum, 1. / self.count as f64))
    }
}

fn center(x: &[Point], clock: &Clock) -> Point {
    let mut ring = [[Corner::default(); 4]; STEPS];
    let mut midpoints = Vec::new();
    let mut heights = Vec::new();
    for (i, &p) in x.iter().enumerate() {
        let s = step(i, clock.phase);
        let Some(face) = (s / 6).checked_sub(clock.ring_start) else {
            continue;
        };
        let position = face % STEPS;
        if position == 0 && s % 6 < 2 && ring[STEPS - 1][0].count != 0 {
            for j in 0..8 {
                for (left, right) in ring[j].iter().zip(&ring[j + 8]) {
                    if let (Some(a), Some(b)) = (left.value(), right.value()) {
                        midpoints.push(scale(add(a, b), 0.5));
                    }
                }
            }
            ring = [[Corner::default(); 4]; STEPS];
        }
        ring[position][CORNER[s % 6]].put(p);
        heights.push(p[2]);
    }
    let median_at = |k: usize| median(&midpoints.iter().map(|p| p[k]).collect::<Vec<_>>());
    heights.sort_unstable_by(f64::total_cmp);
    // The published center discards the outer 0.05% at each blue rail.
    let q = heights.len() / 2000;
    [
        median_at(0),
        median_at(1),
        (heights[q] + heights[heights.len() - 1 - q]) / 2.,
    ]
}

fn turn_z([x, y, z]: Point, (s, c): (f64, f64)) -> Point {
    [c * x - s * y, s * x + c * y, z]
}

#[derive(Clone, Copy)]
struct Sample {
    color: Point,
    theta: usize,
    face: usize,
    frame: usize,
}

fn unspin(samples: &[Sample], origin: Point, period: f64, train: usize) -> Point {
    let mut points = Vec::with_capacity(samples.len());
    for obs in samples.iter().filter(|s| s.face < train) {
        let t = -TAU * obs.theta as f64 / period;
        points.push(turn_z(sub(obs.color, origin), t.sin_cos()));
    }
    std::array::from_fn(|k| median(&points.iter().map(|p| p[k]).collect::<Vec<_>>()))
}

fn minmax(p: Point) -> [f64; 2] {
    [p[0].min(p[1]).min(p[2]), p[0].max(p[1]).max(p[2])]
}

fn extremes_error(a: Point, b: Point) -> f64 {
    let [lo, hi] = minmax(a);
    let [l, h] = minmax(b);
    (lo - l).abs().max((hi - h).abs())
}

fn predicted(point: Point, obs: Sample, origin: Point, angles: &[(f64, f64); 17]) -> Point {
    add(turn_z(point, angles[obs.theta]), origin)
}

fn hue_fit(samples: &[Sample], origin: Point, angles: &[(f64, f64); 17]) -> Point {
    // An unmixed observation yields the original point under one of six
    // channel permutations. Test each hypothesis using the whole revolution.
    let mut point = [0.; 3];
    let mut loss = f64::INFINITY;
    for &a in samples {
        let (s, c) = angles[a.theta];
        for indices in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            let candidate = turn_z(sub(indices.map(|j| a.color[j]), origin), (-s, c));
            let mut score = 0.;
            for &b in samples {
                score += extremes_error(predicted(candidate, b, origin, angles), b.color).min(3.);
                if score >= loss {
                    break;
                }
            }
            if score < loss {
                loss = score;
                point = candidate;
            }
        }
    }
    // Reassign min and max to predicted channels and refit by least squares.
    // The blue coordinate is constant. The red/green normal system is 2×2.
    for _ in 0..3 {
        let (mut xx, mut xy, mut yy, mut z) = (0., 0., 0., 0.);
        let mut rhs = [0.; 3];
        for &obs in samples {
            let p = predicted(point, obs, origin, angles);
            if extremes_error(p, obs.color) >= 3. {
                continue;
            }
            let mut order = [0, 1, 2];
            order.sort_unstable_by(|&i, &j| p[i].total_cmp(&p[j]));
            let (s, c) = angles[obs.theta];
            for (k, v) in [order[0], order[2]].into_iter().zip(minmax(obs.color)) {
                let y = v - origin[k];
                if k == 2 {
                    rhs[2] += y;
                    z += 1.;
                } else {
                    let (a, b) = if k == 0 { (c, -s) } else { (s, c) };
                    xx += a * a;
                    xy += a * b;
                    yy += b * b;
                    rhs[0] += a * y;
                    rhs[1] += b * y;
                }
            }
        }
        let det = xx * yy - xy * xy;
        if det > f64::EPSILON * xx * yy {
            point[0] = (yy * rhs[0] - xy * rhs[1]) / det;
            point[1] = (xx * rhs[1] - xy * rhs[0]) / det;
        }
        if z > 0. {
            point[2] = rhs[2] / z;
        }
    }
    point
}

fn rings(samples: &[Point], clock: &Clock, mut visit: impl FnMut(usize, &[Vec<Sample>; 2])) {
    let mut group = std::array::from_fn(|_| Vec::with_capacity(3 * STEPS));
    let mut index = 0;
    for (frame, &color) in samples.iter().enumerate() {
        let s = step(frame, clock.phase);
        let Some(face) = (s / 6).checked_sub(clock.ring_start) else {
            continue;
        };
        if face / STEPS != index {
            visit(index, &group);
            for row in &mut group {
                row.clear();
            }
            index = face / STEPS;
        }
        let k = s % 6;
        group[RAIL[k]].push(Sample {
            color,
            theta: face % STEPS + ADVANCE[k],
            face: face % STEPS,
            frame,
        });
    }
}

fn predict_later_faces(samples: &[Sample], origin: Point, period: f64) -> f64 {
    let edge = unspin(samples, origin, period, 4);
    let mut residuals = Vec::new();
    for obs in samples.iter().filter(|s| s.face >= 4) {
        let angle = TAU * obs.theta as f64 / period;
        residuals.push(norm(sub(
            add(turn_z(edge, angle.sin_cos()), origin),
            obs.color,
        )));
    }
    median(&residuals)
}

fn rotate(p: Point, axis: Point) -> Point {
    let [a, b, c] = axis;
    let [x, y, z] = p;
    let cross = [b * z - c * y, c * x - a * z, a * y - b * x];
    let (s, v) = FRAC_PI_8.sin_cos();
    add(
        add(scale(p, v), scale(cross, s)),
        scale(axis, dot(axis, p) * (1. - v)),
    )
}

#[derive(Serialize, Default)]
pub struct Block {
    pub eligible: usize,
    pub hits: usize,
    pub rival_hits: usize,
}

impl Block {
    fn passed(&self) -> bool {
        self.eligible > 0 && self.hits * 10 >= self.eligible * 9 && self.hits > self.rival_hits
    }
}

fn block(edges: &[Edge], span: Range<usize>, axes: &[Point], rivals: &[Point]) -> Block {
    let mut out = Block::default();
    let min_cos = 2.5_f64.to_radians().cos();
    for &[a, b] in &edges[span] {
        let (ra, rb) = (norm(a), norm(b));
        if ra.min(rb) <= 40. || (ra - rb).abs() >= 4. {
            continue;
        }
        let (a, b) = (unit(a), unit(b));
        let matches = |list: &[Point]| {
            list.iter()
                .any(|&axis| dot(rotate(a, axis), b).max(dot(rotate(b, axis), a)) > min_cos)
        };
        out.eligible += 1;
        out.hits += usize::from(matches(axes));
        out.rival_hits += usize::from(matches(rivals));
    }
    out
}

// One word per 64 blue values. Dilate occupied colors in red and green
// once, with the five-bit blue neighborhood packed into at most two words.
struct Neighborhood(Vec<u64>);

impl Neighborhood {
    fn new(colors: impl Iterator<Item = Color>) -> Self {
        let mut bits = vec![0; 256 * 256 * 4];
        for p in colors {
            let [r, g, b] = p.map(usize::from);
            let (lo, hi) = (b.saturating_sub(2), (b + 2).min(255));
            for i in r.saturating_sub(2)..=(r + 2).min(255) {
                for j in g.saturating_sub(2)..=(g + 2).min(255) {
                    let at = (i * 256 + j) * 4;
                    let left = u64::MAX << (lo % 64);
                    let right = u64::MAX >> (63 - hi % 64);
                    if lo / 64 == hi / 64 {
                        bits[at + lo / 64] |= left & right;
                    } else {
                        bits[at + lo / 64] |= left;
                        bits[at + hi / 64] |= right;
                    }
                }
            }
        }
        Self(bits)
    }

    fn outside(&self, p: Color) -> bool {
        let [r, g, b] = p.map(usize::from);
        self.0[(r * 256 + g) * 4 + b / 64] & (1 << (b % 64)) == 0
    }
}

fn quantize(p: Point) -> Color {
    p.map(|v| v.round_ties_even() as u8)
}

fn with_hue(object: Point, source: Point) -> Point {
    let mut order = [0, 1, 2];
    order.sort_unstable_by(|&a, &b| source[a].total_cmp(&source[b]));
    let [a, b, c] = order;
    let [lo, hi] = minmax(object);
    let span = source[c] - source[a];
    let t = if span > 0. {
        (source[b] - source[a]) / span
    } else {
        0.
    };
    let mut p = [0.; 3];
    p[a] = lo;
    p[b] = lo + t * (hi - lo);
    p[c] = hi;
    p
}

#[derive(Serialize)]
pub struct Hue {
    pub outside: usize,
    pub before_276000: usize,
    pub checked: usize,
    pub extrema_match: usize,
    pub excess_real_object_random: [usize; 3],
    pub object_r: f64,
    pub random_hue_r: f64,
}

fn hue(ia: &[Vec<Color>; 2], b1: &[Point], pairs: &[(Point, Point)], checked: usize) -> Hue {
    let (mut outside, mut before) = (0, 0);
    let table = Neighborhood::new(ia[1].iter().copied());
    for (i, &p) in ia[0].iter().enumerate() {
        if table.outside(p) {
            outside += 1;
            before += usize::from(i < 276_000);
        }
    }
    drop(table);
    let near = Neighborhood::new(b1.iter().copied().map(quantize));
    let mut perm: Vec<_> = (0..pairs.len()).collect();
    Sampler(11).shuffle(&mut perm);
    let mut hist: [Vec<u32>; 3] = std::array::from_fn(|_| vec![0; 64 * 64 * 64]);
    let mut excess = [0; 3];
    for (&(observed, object), other) in pairs.iter().zip(perm) {
        let shuffled = with_hue(object, pairs[other].0);
        for (k, p) in [observed, object, shuffled].into_iter().enumerate() {
            let point = quantize(p);
            if near.outside(point) {
                let [r, g, b] = point.map(|v| usize::from(v) / 4);
                hist[k][(r * 64 + g) * 64 + b] += 1;
                excess[k] += 1;
            }
        }
    }
    Hue {
        outside,
        before_276000: before,
        checked,
        extrema_match: pairs.len(),
        excess_real_object_random: excess,
        object_r: pearson_r(&hist[0], &hist[1]),
        random_hue_r: pearson_r(&hist[0], &hist[2]),
    }
}

#[derive(Serialize)]
pub struct Report {
    pub clocks: [Clock; 2],
    pub center: Point,
    pub prediction_errors_15_16_17: [f64; 3],
    pub blocks_z_y_carried_z: [Block; 3],
    pub hue: Hue,
}

impl Report {
    pub fn passed(&self) -> bool {
        let [a, b, c] = self.prediction_errors_15_16_17;
        self.clocks.iter().zip([1, 9]).all(|(k, start)| {
            k.phase == 69 && k.score < k.next.min(k.unresampled) && k.ring_start == start
        }) && b < a.min(c)
            && self.blocks_z_y_carried_z.iter().all(Block::passed)
            && self.hue.before_276000 * 2 > self.hue.outside
            && self.hue.extrema_match * 10 >= self.hue.checked * 9
            && self.hue.excess_real_object_random[0] > self.hue.excess_real_object_random[1]
            && self.hue.random_hue_r > self.hue.object_r
    }
}

pub fn verify(parts: &[Vec<Point>; 2], ia: &[Vec<Color>; 2]) -> Result<Report> {
    if parts
        .iter()
        .any(|p| p.len() != FRAMES || p.iter().flatten().any(|v| !v.is_finite()))
        || ia.iter().any(|p| p.len() != FRAMES)
    {
        return Err(UfscError::InvalidFormat(format!(
            "expected {FRAMES} displayed frames per BREADTH part"
        )));
    }
    let clocks = [clock(&parts[0], CLEAN), clock(&parts[1], 0)];
    let origin = center(&parts[1], &clocks[1]);
    let mut edges = Vec::new();
    let mut pairs = Vec::with_capacity(HUE);
    let mut checked = 0;
    let angles = std::array::from_fn(|j| (j as f64 * FRAC_PI_8).sin_cos());
    let mut errors: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
    for (episode, part) in parts.iter().enumerate() {
        // A single ring crosses the cut and is not independently complete
        // in either episode. Its slot still advances the edge list.
        if episode == 1 {
            edges.push([[0.; 3]; 2]);
        }
        rings(part, &clocks[episode], |i, rails| {
            let mixed = episode == 0 && rails[0].first().is_some_and(|obs| obs.frame < CLEAN);
            let edge = rails.each_ref().map(|samples| {
                if mixed {
                    let point = hue_fit(samples, origin, &angles);
                    for &obs in samples.iter().filter(|obs| obs.frame < HUE) {
                        let p = predicted(point, obs, origin, &angles);
                        checked += 1;
                        if extremes_error(p, obs.color) < 3. {
                            pairs.push((obs.color, p));
                        }
                    }
                    point
                } else {
                    if i % 2 == 1 {
                        for (v, period) in errors.iter_mut().zip([15., 16., 17.]) {
                            v.push(predict_later_faces(samples, origin, period));
                        }
                    }
                    unspin(samples, origin, 16., STEPS)
                }
            });
            edges.push(edge);
        });
    }
    let [x, y, z] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let carried = |offset: f64| -> [Point; 8] {
        std::array::from_fn(|i| {
            let (s, c) = ((i as f64 + offset) * FRAC_PI_8).sin_cos();
            [s, 0., c]
        })
    };
    let blocks_z_y_carried_z = [
        block(&edges, 24..428, &[z], &[x, y]),
        block(&edges, 788..7280, &[y], &[x, z]),
        block(&edges, 7583..13673, &carried(0.), &carried(0.5)),
    ];
    Ok(Report {
        clocks,
        center: origin,
        prediction_errors_15_16_17: errors.each_ref().map(|v| median(v)),
        blocks_z_y_carried_z,
        hue: hue(ia, &parts[1], &pairs, checked),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    fn synthetic(period: f64, rng: &mut Sampler) -> Vec<Point> {
        let mut edges = vec![[[0.; 3]; 2]; 128];
        for e in &mut edges {
            for end in e {
                *end = std::array::from_fn(|_| rng.index(100) as f64 - 50.);
            }
        }
        (0..10_000)
            .map(|i| {
                let s = (i * 17 + 69) / 15;
                let face = s / 6;
                let group = face / STEPS;
                let theta = face % STEPS + ADVANCE[s % 6];
                let p = turn_z(
                    edges[group][RAIL[s % 6]],
                    (TAU * theta as f64 / period).sin_cos(),
                );
                p.map(|v| v + 110. + (rng.index(5) as f64 - 2.) / 4.)
            })
            .collect()
    }

    #[test]
    fn noisy_revolutions_and_wrong_period() {
        calibrate(|rng| {
            let mut detect = |period| {
                let data = synthetic(period, rng);
                let c = Clock {
                    phase: 69,
                    score: 0.,
                    next: 0.,
                    unresampled: 0.,
                    ring_start: 0,
                    largest_jump: 0.,
                };
                let mut errors: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
                rings(&data, &c, |_, rails| {
                    for row in rails {
                        for (v, p) in errors.iter_mut().zip([15., 16., 17.]) {
                            v.push(predict_later_faces(row, [110.; 3], p));
                        }
                    }
                });
                let [a, b, c] = errors.each_ref().map(|v| median(v));
                b < a.min(c) && repeats(&data, 69, true) < repeats(&data, 69 + 15, true)
            };
            (detect(16.), detect(17.))
        });
    }

    #[test]
    fn hue_replacement_preserves_extrema() {
        let origin = [111., 107., 109.];
        let real = [36., -24., 15.];
        let angles = std::array::from_fn(|j| (j as f64 * FRAC_PI_8).sin_cos());
        let mut samples = Vec::new();
        for (j, &angle) in angles.iter().take(16).enumerate() {
            let p = add(origin, turn_z(real, angle));
            let color = if j % 2 == 0 {
                with_hue(p, [1., 0., 0.])
            } else {
                p
            };
            assert_eq!(minmax(p), minmax(color));
            samples.push(Sample {
                color,
                theta: j,
                face: j,
                frame: j,
            });
        }
        assert!(norm(sub(hue_fit(&samples, origin, &angles), real)) < 1e-8);
    }

    #[test]
    fn tolerance_survives_word_boundaries_and_clamping() {
        let table = Neighborhood::new([[1, 0, 63], [255, 255, 255]].into_iter());
        for p in [[0, 1, 61], [3, 2, 65], [253, 254, 255]] {
            assert!(!table.outside(p));
        }
        for p in [[0, 0, 66], [4, 0, 63], [255, 252, 255], [0, 0, 0]] {
            assert!(table.outside(p));
        }
    }

    #[test]
    fn rotation_block_distinguishes_axes() {
        let (x, y, z) = ([1., 0., 0.], [0., 1., 0.], [0., 0., 1.]);
        let p = [45., 35., 25.];
        let e = [[p, rotate(p, y)]];
        assert!(block(&e, 0..1, &[y], &[x, z]).passed());
        assert!(!block(&e, 0..1, &[z], &[x, y]).passed());
    }
}
