//! Predict the order of MOTH face centers by unwinding four subdivisions.
//! This needs neither a Blender installation nor a stored face list.

use super::geometry::{add, dot, norm, scale, sub, unit, Point};
use super::video;
use crate::error::{Result, UfscError};
use crate::signal::median;
use serde::Serialize;
use std::f64::consts::TAU;

const WIDTH: usize = 99;
const BASE: usize = WIDTH * WIDTH;
const FACES: usize = BASE * 256;
const PART: usize = 1_000_000;
const TRAIN: usize = 160_000;
const TEST_START: usize = 60_000;
const TEST_CELLS: usize = 30_000;
pub const EPISODES: usize = 15;
type Coord = [f64; 2];
type Matrix = [Point; 3];

#[derive(Clone, Copy)]
enum Layout {
    Split,
    Plain,
    QuarterTurn,
    Reverse,
}

const MODELS: [Layout; 4] = [
    Layout::Split,
    Layout::Plain,
    Layout::QuarterTurn,
    Layout::Reverse,
];

/// Return the center in base cells. In each subdivision one child keeps
/// the old slot. The other three are emitted from last parent to first.
/// Split frees all parent slots once, refilled in last-freed-first order.
fn position(mut i: usize, layout: Layout) -> Coord {
    if matches!(layout, Layout::Reverse) {
        i = FACES - 1 - i;
    }
    let mut offset = [0; 2];
    for level in (0..4).rev() {
        let parents = BASE << (2 * level);
        let free = if level == 1 && !matches!(layout, Layout::Plain) {
            parents
        } else {
            0
        };
        let (parent, child) = if (free..free + parents).contains(&i) {
            (i - free, 0)
        } else {
            let emitted = if i < free { free - 1 - i } else { i - parents };
            (parents - 1 - emitted / 3, 1 + emitted % 3)
        };
        let [dx, dy] = [[1, 1], [0, 1], [0, 0], [1, 0]][child];
        offset[0] += dx * (8 >> level);
        offset[1] += dy * (8 >> level);
        i = parent;
    }
    if matches!(layout, Layout::QuarterTurn) {
        offset = [15 - offset[1], offset[0]];
    }
    let cell = [i % WIDTH, i / WIDTH];
    std::array::from_fn(|k| cell[k] as f64 + (offset[k] as f64 + 0.5) / 16.)
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[derive(Default)]
struct Moments {
    sum: Point,
    products: Matrix,
    n: usize,
}

impl Moments {
    fn push(&mut self, p: Point) {
        self.sum = add(self.sum, p);
        self.n += 1;
        for (row, k) in self.products.iter_mut().zip(p) {
            *row = add(*row, scale(p, k));
        }
    }

    fn centered(&self) -> (Point, Matrix) {
        let mean = scale(self.sum, 1. / self.n as f64);
        let covariance = std::array::from_fn(|k| {
            sub(
                scale(self.products[k], 1. / self.n as f64),
                scale(mean, mean[k]),
            )
        });
        (mean, covariance)
    }

    // Smallest eigenvector of the symmetric covariance, including Y.
    fn tilt(&self) -> Result<f64> {
        let (_, a) = self.centered();
        let trace = a[0][0] + a[1][1] + a[2][2];
        let q = trace / 3.;
        let mut b = a;
        for (i, row) in b.iter_mut().enumerate() {
            row[i] -= q;
        }
        let p = (b.iter().map(|&row| dot(row, row)).sum::<f64>() / 6.).sqrt();
        if p <= f64::EPSILON * trace.abs() {
            return Err(UfscError::Calibration("undefined sheet normal".into()));
        }
        let det = dot(b[0], cross(b[1], b[2]));
        let angle = (det / (2. * p.powi(3))).clamp(-1., 1.).acos() / 3.;
        let lambda = 2. * p * (angle + TAU / 3.).cos();
        for (i, row) in b.iter_mut().enumerate() {
            row[i] -= lambda;
        }
        let mut normal = [0.; 3];
        for i in 0..3 {
            let v = cross(b[i], b[(i + 1) % 3]);
            if dot(v, v) > dot(normal, normal) {
                normal = v;
            }
        }
        if norm(normal) == 0. {
            return Err(UfscError::Calibration("degenerate sheet".into()));
        }
        Ok(unit(normal)[2].abs().min(1.).acos().to_degrees())
    }
}

fn interior(plane: &[u8], side: usize) -> f64 {
    let margin = side / 8;
    let n = side - 2 * margin;
    let sum: u32 = plane
        .chunks_exact(side)
        .skip(margin)
        .take(n)
        .flat_map(|row| &row[margin..margin + n])
        .map(|&v| u32::from(v))
        .sum();
    f64::from(sum) / (n * n) as f64
}

fn colors([y, u, v]: Point) -> [Point; 2] {
    let (y, u, v) = (1.164 * (y - 16.), u - 128., v - 128.);
    [
        [y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u],
        [y + 1.793 * v, y - 0.213 * u - 0.533 * v, y + 2.112 * u],
    ]
}

/// Decode all of the first two clips for the tilt comparison. For the
/// others seek directly to the registered scoring window on the 30 Hz clock.
pub struct Segment {
    episode: usize,
    start: usize,
    offset: usize,
    frames: usize,
    positions: usize,
    partial: Point,
    cells: Vec<Point>,
    planes: [Moments; 2],
}

impl Segment {
    pub fn new(episode: usize) -> Result<Self> {
        if episode >= EPISODES {
            return Err(UfscError::InvalidFormat(
                "episode outside first MOTH sheet".into(),
            ));
        }
        let skip = if episode == 0 { 0 } else { 6 * TEST_START };
        let start = if episode < 2 { 0 } else { skip };
        let offset = (PART * episode).next_multiple_of(6) - PART * episode + skip - start;
        let positions = if episode == 0 { TRAIN } else { TEST_CELLS };
        Ok(Self {
            episode,
            start,
            offset,
            frames: 0,
            positions,
            partial: [0.; 3],
            cells: Vec::with_capacity(positions),
            planes: std::array::from_fn(|_| Moments::default()),
        })
    }

    pub fn start_seconds(&self) -> usize {
        self.start / 30
    }
    pub fn frame_count(&self) -> usize {
        if self.episode < 2 {
            PART
        } else {
            self.offset + 6 * self.positions
        }
    }

    pub fn push(&mut self, frame: &video::Frame) {
        let [y, u, v] = video::planes(frame);
        if self.episode < 2 {
            let p = colors([interior(y, 50), interior(u, 25), interior(v, 25)]);
            for (stats, point) in self.planes.iter_mut().zip(p) {
                stats.push(point);
            }
        }
        let i = self.frames;
        self.frames += 1;
        if i >= self.offset && self.cells.len() < self.positions {
            let yuv = [y, u, v].map(|p| f64::from(video::median(p)));
            self.partial = add(self.partial, colors(yuv)[0]);
            if (i - self.offset) % 6 == 5 {
                self.cells.push(scale(self.partial, 1. / 6.));
                self.partial = [0.; 3];
            }
        }
    }

    fn first_face(&self) -> usize {
        (self.episode * PART + self.start + self.offset) / 6
    }
}

struct Map {
    origin: Point,
    offset: Coord,
    weights: [Point; 2],
}

impl Map {
    /// Centering removes the affine intercept. Fit RGB to X and Y directly.
    fn fit(data: &[Point], layout: Layout) -> Result<Self> {
        let mut stats = Moments::default();
        for &p in data {
            stats.push(p);
        }
        let (origin, [a, b, c]) = stats.centered();
        let inverse = [cross(b, c), cross(c, a), cross(a, b)];
        let det = dot(a, inverse[0]);
        if det.abs() <= f64::EPSILON * norm(a) * norm(b) * norm(c) {
            return Err(UfscError::Calibration("singular MOTH color map".into()));
        }
        let mut sums = [[0.; 3]; 2];
        let mut offset = [0.; 2];
        for (i, &p) in data.iter().enumerate() {
            let xy = position(i, layout);
            for k in 0..2 {
                offset[k] += xy[k];
                sums[k] = add(sums[k], scale(sub(p, origin), xy[k]));
            }
        }
        let n = data.len() as f64;
        let weights = sums.map(|sum| inverse.map(|row| dot(sum, row) / (det * n)));
        Ok(Self {
            origin,
            offset: offset.map(|v| v / n),
            weights,
        })
    }

    fn miss(&self, start: usize, data: &[Point], layout: Layout) -> f64 {
        let errors: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(j, &p)| {
                let xy = position((start + j) % FACES, layout);
                let delta =
                    |k: usize| dot(self.weights[k], sub(p, self.origin)) + self.offset[k] - xy[k];
                delta(0).hypot(delta(1))
            })
            .collect();
        median(&errors)
    }
}

#[derive(Serialize)]
pub struct Report {
    pub faces: usize,
    pub split_reused: usize,
    pub tilt_601_709: [[f64; 2]; 2],
    pub errors_split_plain_quarter_reverse: Vec<[f64; 4]>,
    pub median_errors: [f64; 4],
    pub wins: usize,
}

fn wins(errors: &[f64; 4]) -> bool {
    errors[1..].iter().all(|&r| r > errors[0])
}

impl Report {
    pub fn passed(&self) -> bool {
        self.wins == EPISODES - 1
            && self.median_errors[0] < 0.5
            && self
                .tilt_601_709
                .iter()
                .all(|&[a, b]| (a - 42.56).abs() < (a - 45.).abs().min((b - 42.56).abs()))
    }
}

pub fn verify(segments: &[Segment]) -> Result<Report> {
    if segments.len() != EPISODES
        || segments.iter().enumerate().any(|(i, s)| {
            s.episode != i || s.frames != s.frame_count() || s.cells.len() != s.positions
        })
    {
        return Err(UfscError::InvalidFormat(
            "incomplete MOTH scoring windows".into(),
        ));
    }
    let tilt =
        |part: &Segment| -> Result<Coord> { Ok([part.planes[0].tilt()?, part.planes[1].tilt()?]) };
    let tilt_601_709 = [tilt(&segments[0])?, tilt(&segments[1])?];
    let mut errors = vec![[0.; 4]; EPISODES - 1];
    for (k, layout) in MODELS.into_iter().enumerate() {
        let map = Map::fit(&segments[0].cells, layout)?;
        for (row, part) in errors.iter_mut().zip(&segments[1..]) {
            row[k] = map.miss(part.first_face(), &part.cells, layout);
        }
    }
    let median_errors =
        std::array::from_fn(|k| median(&errors.iter().map(|r| r[k]).collect::<Vec<_>>()));
    Ok(Report {
        faces: FACES,
        split_reused: 4 * BASE,
        tilt_601_709,
        wins: errors.iter().filter(|r| wins(r)).count(),
        errors_split_plain_quarter_reverse: errors,
        median_errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signal::sha256_hex;
    use crate::verify::sampling::calibrate;

    #[test]
    fn full_orders_match_blender_center_streams() {
        // SHA-256 of 2,509,056 little-endian u16 pairs in each independent
        // Blender 2.78c export. Each pair sums four corner ticks at 16×.
        for (model, digest) in [
            (
                Layout::Split,
                "f168ac415788011649fe27238d81c95080bcd19dcb61f84512ee100221db8fd8",
            ),
            (
                Layout::Plain,
                "392e382134df6a30f75506f13a3d6daf1c7a7b432e67a968f50b5e2734d71c94",
            ),
        ] {
            let mut bytes = Vec::with_capacity(FACES * 4);
            for i in 0..FACES {
                for coordinate in position(i, model) {
                    bytes.extend_from_slice(&((coordinate * 64.) as u16).to_le_bytes());
                }
            }
            assert_eq!(sha256_hex(&bytes), digest);
        }
    }

    #[test]
    fn global_phase_is_preserved_across_million_frame_parts() -> Result<()> {
        let first = Segment::new(0)?;
        assert_eq!(first.first_face(), 0);
        let next = Segment::new(1)?;
        assert_eq!(next.first_face(), 166_667 + TEST_START);
        let second = Segment::new(2)?;
        assert_eq!(second.start_seconds(), 12000);
        assert_eq!(second.first_face(), 333_334 + TEST_START);
        assert!(verify(&[first, next, second]).is_err());
        Ok(())
    }

    #[test]
    fn tilted_quantized_sheets_vs_no_split() {
        let trial = |rng: &mut crate::verify::sampling::Sampler, observations: usize| {
            let (s, c) = 42.56_f64.to_radians().sin_cos();
            let mut noisy = |i, layout| {
                let [x, y] = position(i, layout);
                [24. + 2. * x * c, 20. + 2. * y, 180. - 2. * x * s].map(|v| {
                    (0..observations)
                        .map(|_| (v + rng.index(3) as f64 - 1.).round())
                        .sum::<f64>()
                        / observations as f64
                })
            };
            // Include the complete kept block and its first refill.
            let train: Vec<_> = (0..5 * BASE).map(|i| noisy(i, Layout::Split)).collect();
            let start = FACES / 2;
            let held: Vec<_> = (0..BASE).map(|i| noisy(start + i, Layout::Split)).collect();
            let rival: Vec<_> = (0..BASE).map(|i| noisy(start + i, Layout::Plain)).collect();
            let mut scores = [[0.; 4]; 2];
            for (j, model) in MODELS.into_iter().enumerate() {
                let Ok(fit) = Map::fit(&train, model) else {
                    return [[f64::INFINITY; 4]; 2];
                };
                scores[0][j] = fit.miss(start, &held, model);
                scores[1][j] = fit.miss(start, &rival, model);
            }
            scores
        };
        for n in [1, 6] {
            let scores = trial(&mut crate::verify::sampling::Sampler(0), n);
            println!("median errors per {n} observations {scores:?}");
        }
        calibrate(|rng| {
            let scores = trial(rng, 6);
            let detect = |e: &[f64; 4]| e[0] < 0.5 && wins(e);
            (detect(&scores[0]), detect(&scores[1]))
        });
    }

    #[test]
    fn plane_normal_and_degenerate_input() -> Result<()> {
        let mut m = Moments::default();
        for i in 0..BASE {
            let x = (i % WIDTH) as f64;
            m.push([x, (i / WIDTH) as f64, -x]);
        }
        assert!((m.tilt()? - 45.).abs() < 1e-8);
        assert!(Map::fit(&[[1.; 3]; 32], Layout::Split).is_err());
        Ok(())
    }
}
