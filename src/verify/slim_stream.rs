//! Two independent witnesses in SLIM: shared triangle corners and a
//! geometric repeat whose offset can be found without fitting a rotation.

use super::{
    correlate,
    geometry::{add, dot, norm, scale, sub, Point},
    sampling::Sampler,
};
use crate::error::{Result, UfscError};
use crate::signal::{mean, median, pearson_r};
use serde::Serialize;

pub const FRAMES: usize = 21_602;
const LAG: usize = 5850;
const WRONG: [isize; 9] = [-3, -2, -1, 1, 2, 3, 5, 100, 3333];

#[derive(Clone, Copy)]
pub struct Color {
    mean: Point,
    median: Point,
}

/// Reproduce the fixed-point BT.601 conversion of the audited RGB stream.
/// Its 13-bit multiply-high terms truncate separately before addition.
/// Converting the whole pixel in floating point, or letting the host pick
/// its SIMD path, changes the joins right at the 3.5-level boundary.
fn pixel(y: u8, u: u8, v: u8) -> [u8; 3] {
    let (u, v) = (i32::from(u) - 128, i32::from(v) - 128);
    let y = (9539 * (i32::from(y) - 16)) >> 13;
    [
        y + ((13075 * v) >> 13),
        y + ((-3209 * u) >> 13) + ((-6660 * v) >> 13),
        y + ((16525 * u) >> 13),
    ]
    .map(|x| x.clamp(0, 255) as u8)
}

/// The middle half of each dimension avoids the H.264 border.
pub fn read(frame: &[u8; 3750]) -> Color {
    let mut sums = [0_u32; 3];
    let mut planes = [[0_u8; 625]; 3];
    for y in 12..37 {
        for x in 12..37 {
            let uv = (y / 2) * 25 + x / 2;
            let p = pixel(frame[y * 50 + x], frame[2500 + uv], frame[3125 + uv]);
            for k in 0..3 {
                sums[k] += u32::from(p[k]);
                planes[k][(y - 12) * 25 + x - 12] = p[k];
            }
        }
    }
    Color {
        mean: sums.map(|s| f64::from((s + 312) / 625)),
        median: planes
            .each_ref()
            .map(|plane| f64::from(super::video::median(plane))),
    }
}

#[derive(Default, Serialize, Clone, Copy)]
pub struct Joins {
    pub r: usize,
    pub s: usize,
    pub valid: usize,
    pub repeated_r: usize,
    pub repeated_s: usize,
}

fn joins(x: &[Point], offset: usize, strict: bool) -> Joins {
    let mut counts = Joins::default();
    let d2 = |a, b| {
        let d = sub(a, b);
        dot(d, d)
    };
    let wide = |tri: &[Point]| {
        (0..3).all(|i| {
            let s = d2(tri[i], tri[(i + 1) % 3]);
            if strict {
                s > 100.
            } else {
                s >= 100.
            }
        })
    };
    let close = |a, b| d2(a, b) <= 3.5 * 3.5;
    for w in x[offset..].windows(6).step_by(3) {
        if wide(&w[..3]) && wide(&w[3..]) {
            counts.valid += 1;
            // An edge joins two different triangles only when their
            // remaining corners differ. Account separately for duplicates.
            if close(w[0], w[3]) && close(w[2], w[4]) {
                if close(w[1], w[5]) {
                    counts.repeated_r += 1;
                } else {
                    counts.r += 1;
                }
            }
            if close(w[2], w[3]) && close(w[0], w[5]) {
                if close(w[1], w[4]) {
                    counts.repeated_s += 1;
                } else {
                    counts.s += 1;
                }
            }
        }
    }
    counts
}

fn phase_two(t: &[Joins; 3]) -> bool {
    let target = t[2].r;
    target > t[2].s && t[..2].iter().all(|c| target > c.r.max(c.s))
}

#[derive(Serialize)]
pub struct Film {
    pub starts: [Joins; 3],
    pub median_starts: [Joins; 3],
    pub strict_start_two: Joins,
    pub side_median: f64,
    pub random_median: f64,
}

fn describe(colors: &[Color]) -> Film {
    let x: Vec<_> = colors.iter().map(|c| c.mean).collect();
    let med: Vec<_> = colors.iter().map(|c| c.median).collect();
    let starts = std::array::from_fn(|i| joins(&x, i, false));
    let median_starts = std::array::from_fn(|i| joins(&med, i, false));
    // Remove the measured column modulation before comparing side lengths.
    let bin = |i: usize| (2 * i % 685) * 40 / 685;
    let mut totals = [[0.; 3]; 40];
    let mut size = [0_usize; 40];
    for (i, &p) in x.iter().enumerate() {
        let k = bin(i);
        totals[k] = add(totals[k], p);
        size[k] += 1;
    }
    let flat: Vec<_> = x
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let k = bin(i);
            sub(p, scale(totals[k], 1. / size[k] as f64))
        })
        .collect();
    let lengths: Vec<_> = flat[2..]
        .chunks_exact(3)
        .flat_map(|tri| {
            [
                norm(sub(tri[0], tri[1])),
                norm(sub(tri[1], tri[2])),
                norm(sub(tri[2], tri[0])),
            ]
        })
        .collect();
    let mut rng = Sampler(0);
    let control: Vec<_> = flat
        .iter()
        .map(|&p| norm(sub(p, flat[rng.index(flat.len())])))
        .collect();
    Film {
        starts,
        median_starts,
        strict_start_two: joins(&x, 2, true),
        side_median: median(&lengths),
        random_median: median(&control),
    }
}

fn center(x: &[Point]) -> Point {
    scale(x.iter().copied().fold([0.; 3], add), 1. / x.len() as f64)
}

type Matrix = [[f64; 4]; 4];

/// Jacobi diagonalization of Horn's symmetric four-by-four matrix. Unlike
/// power iteration this picks the largest signed eigenvalue, even when a
/// reflection has a larger absolute one.
fn largest_axis(mut a: Matrix) -> [f64; 4] {
    let mut vectors: Matrix = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    loop {
        let (mut p, mut q, mut off, mut best) = (0, 1, 0., 0);
        for i in 0..4 {
            if a[i][i] > a[best][best] {
                best = i;
            }
            for (j, &entry) in a[i].iter().enumerate().skip(i + 1) {
                if entry.abs() > off {
                    p = i;
                    q = j;
                    off = entry.abs();
                }
            }
        }
        if off <= f64::EPSILON * a[best][best].abs() {
            return vectors.map(|row| row[best]);
        }
        let angle = 0.5 * (2. * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (s, c) = angle.sin_cos();
        let turn = |x: f64, y: f64| (c * x - s * y, s * x + c * y);
        for row in a.iter_mut().chain(vectors.iter_mut()) {
            (row[p], row[q]) = turn(row[p], row[q]);
        }
        let (before, after) = a.split_at_mut(q);
        for (left, right) in before[p].iter_mut().zip(&mut after[0]) {
            (*left, *right) = turn(*left, *right);
        }
        a[p][q] = 0.;
        a[q][p] = 0.;
    }
}

fn rotation(x: &[Point], y: &[Point], a: Point, b: Point) -> [f64; 4] {
    let mut m = [[0.; 3]; 3];
    for (&u, &v) in x.iter().zip(y) {
        let (u, v) = (sub(u, a), sub(v, b));
        for i in 0..3 {
            for (j, &val) in v.iter().enumerate() {
                m[i][j] += u[i] * val;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = m;
    largest_axis([
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, zz - xx - yy],
    ])
}

fn rotate([w, x, y, z]: [f64; 4], v: Point) -> Point {
    let axis = [x, y, z];
    let cross = [
        y * v[2] - z * v[1],
        z * v[0] - x * v[2],
        x * v[1] - y * v[0],
    ];
    add(
        scale(v, 2. * w * w - 1.),
        add(scale(axis, 2. * dot(axis, v)), scale(cross, 2. * w)),
    )
}

#[derive(Serialize)]
pub struct Fit {
    pub degrees: f64,
    pub held_out: usize,
    pub raw_r: Point,
    pub turned_r: Point,
    pub closer: f64,
    pub closer_vs_translation: f64,
    pub rms_scale: f64,
}

fn fit(x: &[Point], y: &[Point], offset: usize) -> Fit {
    let n = y.len() - offset;
    let (xa, xb) = x[..n].split_at(n / 2);
    let (ya, yb) = y[offset..].split_at(n / 2);
    let (a, b) = (center(xa), center(ya));
    let q = rotation(xa, ya, a, b);
    let mut hit = 0;
    let mut translated_hit = 0;
    let mut predicted = Vec::with_capacity(xb.len());
    let mut spread = [0.; 2];
    for (&u, &v) in xb.iter().zip(yb) {
        let du = sub(u, a);
        let dv = sub(v, b);
        let turned = rotate(q, du);
        let error = norm(sub(turned, dv));
        predicted.push(add(turned, b));
        hit += usize::from(error < norm(sub(u, v)));
        translated_hit += usize::from(error < norm(sub(du, dv)));
        spread[0] += dot(du, du);
        spread[1] += dot(dv, dv);
    }
    let corr = |points: &[Point]| {
        std::array::from_fn(|k| {
            let column = |v: &[Point]| v.iter().map(|p| p[k]).collect::<Vec<_>>();
            pearson_r(&column(points), &column(yb))
        })
    };
    let held_out = xb.len();
    Fit {
        degrees: 2. * q[0].abs().min(1.).acos().to_degrees(),
        held_out,
        raw_r: corr(xb),
        turned_r: corr(&predicted),
        closer: hit as f64 / held_out as f64,
        closer_vs_translation: translated_hit as f64 / held_out as f64,
        rms_scale: if spread[0] > 0. {
            (spread[1] / spread[0]).sqrt()
        } else {
            0.
        },
    }
}

fn distances(p: &[Point]) -> Vec<f32> {
    p.windows(2)
        .map(|pair| norm(sub(pair[1], pair[0])) as f32)
        .collect()
}

#[derive(Serialize)]
pub struct Report {
    pub films: [Film; 4],
    pub r: usize,
    pub s: usize,
    pub lag: usize,
    pub step_r: f64,
    pub runner_up: f32,
    pub transform: Fit,
    pub wrong_lag_max_mean_r: f64,
}

impl Report {
    pub fn passed(&self) -> bool {
        let f = &self.transform;
        self.lag == LAG
            && self.films.iter().all(|s| phase_two(&s.starts))
            && (50.7..=51.8).contains(&f.degrees)
            && f.closer_vs_translation > 0.5
            && (0..3).all(|k| f.turned_r[k] > f.raw_r[k])
            && mean(&f.turned_r) > self.wrong_lag_max_mean_r
    }
}

pub fn verify(episodes: &[Vec<Color>; 4]) -> Result<Report> {
    if episodes.iter().any(|e| e.len() != FRAMES) {
        return Err(UfscError::InvalidFormat(format!(
            "expected {FRAMES} SLIM frames per episode"
        )));
    }
    let films = episodes.each_ref().map(|e| describe(e));
    let r = films.iter().map(|f| f.starts[2].r).sum();
    let s = films.iter().map(|f| f.starts[2].s).sum();
    let [x, y] = [0, 3].map(|i| episodes[i].iter().map(|c| c.mean).collect::<Vec<_>>());
    let (dx, dy) = (distances(&x), distances(&y));
    let profile = correlate::profile(&dx[..dx.len() / 2], &dy);
    let mut peaks: Vec<_> = profile.iter().copied().enumerate().collect();
    peaks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let (lag, runner_up) = (peaks[0].0, peaks[1].1);
    let step_r = pearson_r(&dx, &dy[lag..]);
    let transform = fit(&x, &y, lag);
    let wrong_lag_max_mean_r = WRONG
        .iter()
        .map(|&k| mean(&fit(&x, &y, LAG.wrapping_add_signed(k)).turned_r))
        .fold(-1., f64::max);
    Ok(Report {
        films,
        r,
        s,
        lag,
        step_r,
        runner_up,
        transform,
        wrong_lag_max_mean_r,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::sampling::calibrate;

    #[test]
    fn noisy_rotation_and_two_diagonal_cuts() {
        let mut point_hits = 0;
        calibrate(|rng| {
            let sample = |r: &mut Sampler| std::array::from_fn(|_| r.index(90) as f64 - 45.);
            let mut x: Vec<_> = (0..6002).map(|_| sample(rng)).collect();
            let mut rival = x.clone();
            // One paired edge per hundred triangles. Scatter both copied
            // endpoints by a code per channel.
            for i in (2..x.len() - 5).step_by(300) {
                let a = add(x[i], std::array::from_fn(|_| rng.index(3) as f64 - 1.));
                let c = add(x[i + 2], std::array::from_fn(|_| rng.index(3) as f64 - 1.));
                x[i + 3] = a;
                x[i + 4] = c;
                rival[i + 3] = c;
                rival[i + 5] = a;
            }
            let check = |seq: &[Point]| phase_two(&std::array::from_fn(|k| joins(seq, k, false)));
            let a = 51.77_f64.to_radians();
            let (s, c) = a.sin_cos();
            let mut y = vec![[0.; 3]; 3];
            y.extend(x[..x.len() - 3].iter().map(|&[u, v, w]| {
                [c * u - s * v, s * u + c * v, w]
                    .map(|q| q * 0.96 + 100. + rng.index(13) as f64 - 6.)
            }));
            let f = fit(&x, &y, 3);
            let point_hit =
                check(&x) && (50.7..=51.8).contains(&f.degrees) && f.closer_vs_translation > 0.5;
            point_hits += usize::from(point_hit);
            // iid integer noise -6..=6 has variance 14. For a turn about
            // Z, each point contributes its squared transverse radius to
            // the local information for the angle. Account for the scale.
            let training = &x[..(y.len() - 3) / 2];
            let center = center(training);
            let energy: f64 = training
                .iter()
                .map(|&p| {
                    let [u, v, _] = sub(p, center);
                    u * u + v * v
                })
                .sum();
            let band = (1.96 * (14. / energy).sqrt() / 0.96).to_degrees();
            (
                check(&x) && (f.degrees - 51.77).abs() <= band && f.closer_vs_translation > 0.5,
                check(&rival) || (f.degrees - 52.77).abs() <= band,
            )
        });
        println!("literal published point range {point_hits}/50 on finite noisy plants");
    }

    #[test]
    fn rotations_are_proper_and_wrong_offsets_fail() {
        let mut rng = Sampler(7);
        let a: Vec<Point> = (0..600)
            .map(|_| std::array::from_fn(|_| rng.index(256) as f64))
            .collect();
        let b: Vec<_> = a.iter().map(|&[x, y, z]| [z + 8., x - 12., y]).collect();
        let result = fit(&a, &b, 0);
        assert!((result.degrees - 120.).abs() < 1e-8);
        assert!(result.turned_r.iter().all(|&r| r > 0.999999));
        assert!(mean(&fit(&a, &b, 1).turned_r) < 0.5);
        let reflected: Vec<_> = a.iter().map(|&[x, y, z]| [-x, y, z]).collect();
        assert!(mean(&fit(&a, &reflected, 0).turned_r) < 0.5);
        assert!(verify(&std::array::from_fn(|_| Vec::new())).is_err());
    }

    #[test]
    fn quantization_precedes_rgb_summing() {
        assert_eq!(pixel(99, 128, 141), [116, 85, 96]);
        assert_eq!(pixel(93, 124, 141), [109, 79, 80]);
        assert_eq!(pixel(16, 128, 128), [0, 0, 0]);
    }

    #[test]
    fn a_third_shared_corner_is_a_repeat() {
        let (a, b, c) = ([0.; 3], [20., 0., 0.], [0., 20., 0.]);
        let near_b = [21., 3., 1.];
        let counts = joins(&[a, b, c, a, c, near_b], 0, false);
        assert_eq!((counts.r, counts.repeated_r), (0, 1));
        let counts = joins(&[a, b, c, c, b, a], 0, false);
        assert_eq!((counts.s, counts.repeated_s), (0, 1));
    }

    #[test]
    fn ten_level_side_is_a_boundary() {
        let a = [0., 0., 0.];
        let b = [10., 0., 0.];
        let c = [0., 20., 0.];
        let d = [20., 20., 0.];
        let list = [a, b, c, a, c, d];
        assert_eq!(joins(&list, 0, false).r, 1);
        assert_eq!(joins(&list, 0, true).r, 0);
        assert_eq!(joins(&[a, b, c, c, d, a], 0, false).s, 1);
    }
}
