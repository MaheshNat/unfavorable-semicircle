use crate::error::{Result, UfscError};
use crate::signal::{downsample_area, mean};
use rayon::prelude::*;
use serde::Serialize;
use std::ops::RangeInclusive;

// UPRIGHT slides by a few pixels as it plays, enough to blur a plain
// average. Half-pixel steps are enough to line its frames up again.
const MAX_SLIDE: usize = 4;
const SLIDE_STEP: f64 = 0.5;
const ALIGN_ROUNDS: usize = 6;
const SHUFFLES: u64 = 100;
const SHUFFLE_GRID: usize = 5;

#[derive(Clone)]
struct Picture {
    width: usize,
    height: usize,
    pixels: Vec<f64>,
}

#[derive(Clone, Copy, Serialize)]
pub struct Repeat {
    pub lag: usize,
    pub r: f64,
    /// Allows for how many pixels overlap at this lag.
    pub z: f64,
    /// Where the likeness between near neighbours stops falling.
    pub shortest_lag: usize,
    pub longest_lag: usize,
    pub best_other_lag: usize,
    pub best_other_lag_r: f64,
    pub best_other_lag_z: f64,
}

/// The best fit of a different picture, given the same search.
#[derive(Serialize)]
pub struct Rival {
    pub name: String,
    pub fit: Fit,
}

#[derive(Clone, Copy, Serialize)]
pub struct Fit {
    pub tile: usize,
    pub offset_y: usize,
    pub offset_x: usize,
    pub r: f64,
}

#[derive(Serialize)]
pub struct Tiling {
    pub frames: usize,
    pub repeat_y: Repeat,
    pub repeat_x: Repeat,
    /// How many tiles fit across the frame. Little more than one here, so
    /// the repeat rests on the edges.
    pub tiles_across: f64,
    pub scale: f64,
    pub fit: Fit,
    /// Share of UPRIGHT's variation that the source picture accounts for.
    pub explained: f64,
    /// The same fit to the plain average, before lining the frames up.
    pub unaligned_r: f64,
    pub best_other_place_r: f64,
    /// Placed on one tile only, then scored on the pixels outside it. Not a
    /// separate proof, since the outside mostly repeats the inside.
    pub wrapped_r: f64,
    pub best_turned_wrapped_r: f64,
    pub best_turned_r: f64,
    /// DELOCK cut into squares that are moved around.
    pub best_shuffled_r: f64,
    pub shuffled_z: f64,
    /// DELOCK's four panels of bars, with the bars moved inside each panel.
    pub best_moved_bars_r: f64,
    pub moved_bars_z: f64,
    /// Pictures from other recordings, in all eight orientations.
    pub rivals: Vec<Rival>,
}

impl Tiling {
    pub fn best_rival_r(&self) -> f64 {
        highest(self.rivals.iter().map(|r| r.fit.r))
    }

    pub fn passed(&self) -> bool {
        self.repeat_y.lag == self.repeat_x.lag
            && self.fit.tile == self.repeat_y.lag
            && self.repeat_y.z > self.repeat_y.best_other_lag_z
            && self.repeat_x.z > self.repeat_x.best_other_lag_z
            && self.fit.r > self.best_turned_r.max(self.best_rival_r())
            && self.fit.r > self.best_shuffled_r.max(self.best_moved_bars_r)
            && self.wrapped_r > self.best_turned_wrapped_r
            && self.shuffled_z > 5.0
            && self.moved_bars_z > 5.0
    }
}

impl Picture {
    fn at(&self, y: f64, x: f64) -> f64 {
        let y = y.clamp(0.0, (self.height - 1) as f64);
        let x = x.clamp(0.0, (self.width - 1) as f64);
        let (y0, x0) = (y as usize, x as usize);
        let (y1, x1) = ((y0 + 1).min(self.height - 1), (x0 + 1).min(self.width - 1));
        let (fy, fx) = (y - y0 as f64, x - x0 as f64);
        let row = |r: usize| {
            self.pixels[r * self.width + x0] * (1.0 - fx) + self.pixels[r * self.width + x1] * fx
        };
        row(y0) * (1.0 - fy) + row(y1) * fy
    }

    // The part of the frame that stays in view at every slide.
    fn interior(&self, (dy, dx): (f64, f64)) -> Vec<f64> {
        let mut out = Vec::new();
        for y in MAX_SLIDE..self.height - MAX_SLIDE {
            for x in MAX_SLIDE..self.width - MAX_SLIDE {
                out.push(self.at(y as f64 + dy, x as f64 + dx));
            }
        }
        out
    }

    fn slid(&self, (dy, dx): (f64, f64)) -> Self {
        let pixels = (0..self.width * self.height)
            .map(|i| self.at((i / self.width) as f64 + dy, (i % self.width) as f64 + dx))
            .collect();
        Self { pixels, ..*self }
    }

    // One of the eight ways to turn or mirror a square.
    fn turned(&self, way: usize) -> Self {
        let n = self.width;
        let pixels = (0..n * n)
            .map(|i| {
                let (mut y, mut x) = (i / n, i % n);
                if way & 1 != 0 {
                    x = n - 1 - x;
                }
                if way & 2 != 0 {
                    y = n - 1 - y;
                }
                if way & 4 != 0 {
                    (y, x) = (x, y);
                }
                self.pixels[y * n + x]
            })
            .collect();
        Self { pixels, ..*self }
    }

    // Cutting the picture up and moving the pieces keeps its bars and
    // brightness but loses its layout.
    fn shuffled(&self, seed: u64) -> Self {
        let block = self.width / SHUFFLE_GRID;
        let order = shuffled_order(SHUFFLE_GRID * SHUFFLE_GRID, seed);
        let mut pixels = self.pixels.clone();
        for (to, &from) in order.iter().enumerate() {
            for y in 0..block {
                for x in 0..block {
                    let place = |b: usize| {
                        (b / SHUFFLE_GRID * block + y) * self.width + b % SHUFFLE_GRID * block + x
                    };
                    pixels[place(to)] = self.pixels[place(from)];
                }
            }
        }
        Self { pixels, ..*self }
    }

    // A harder rival than a shuffle. Each quarter of the picture keeps its
    // bars and their direction, but slices of it trade places.
    fn moved_bars(&self, seed: u64) -> Self {
        let (n, half) = (self.width, self.width / 2);
        let slice = half / SHUFFLE_GRID;
        let mut pixels = self.pixels.clone();
        for quarter in 0..4 {
            let (top, left) = (quarter / 2 * half, quarter % 2 * half);
            let place = |across: bool, line: usize, along: usize| {
                let (y, x) = if across { (line, along) } else { (along, line) };
                (top + y) * n + left + x
            };
            // Neighbours along a bar are alike, so the direction with the
            // smaller steps is the way the bars run.
            let roughness = |across: bool| -> f64 {
                (0..half * (half - 1))
                    .map(|i| {
                        let (line, along) = (i / (half - 1), i % (half - 1));
                        let step = self.pixels[place(across, line, along)]
                            - self.pixels[place(across, line, along + 1)];
                        step.abs()
                    })
                    .sum()
            };
            let across = roughness(true) < roughness(false);
            let order = shuffled_order(SHUFFLE_GRID, 4 * seed + quarter as u64);
            for line in 0..SHUFFLE_GRID * slice {
                let from = order[line / slice] * slice + line % slice;
                for along in 0..half {
                    pixels[place(across, line, along)] = self.pixels[place(across, from, along)];
                }
            }
        }
        Self { pixels, ..*self }
    }
}

fn shuffled_order(count: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..count).collect();
    let mut state = seed.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for i in (1..count).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        order.swap(i, (state % (i as u64 + 1)) as usize);
    }
    order
}

fn highest(xs: impl Iterator<Item = f64>) -> f64 {
    xs.fold(f64::NEG_INFINITY, f64::max)
}

fn average(frames: &[Picture]) -> Picture {
    let mut pixels = vec![0.0; frames[0].pixels.len()];
    for frame in frames {
        for (sum, p) in pixels.iter_mut().zip(&frame.pixels) {
            *sum += p / frames.len() as f64;
        }
    }
    Picture {
        pixels,
        ..frames[0]
    }
}

// Lines the frames up with their own average. DELOCK plays no part here.
fn align(frames: &[Picture]) -> Picture {
    let reach = (MAX_SLIDE as f64 / SLIDE_STEP) as i32 - 1;
    let steps = -reach..=reach;
    let slides: Vec<(f64, f64)> = steps
        .clone()
        .flat_map(|y| {
            steps
                .clone()
                .map(move |x| (f64::from(y) * SLIDE_STEP, f64::from(x) * SLIDE_STEP))
        })
        .collect();
    let mut picture = average(frames);
    let (h, w) = (picture.height, picture.width);
    let inner_n = ((h - 2 * MAX_SLIDE) * (w - 2 * MAX_SLIDE)) as f64;
    for _ in 0..ALIGN_ROUNDS {
        let target = picture.interior((0.0, 0.0));
        let mt = mean(&target);
        let centered: Vec<f64> = target.iter().map(|&v| v - mt).collect();
        let vt: f64 = centered.iter().map(|&d| d * d).sum();
        let moved: Vec<Picture> = frames
            .par_iter()
            .map(|frame| {
                let score = |(dy, dx): (f64, f64)| -> f64 {
                    if vt <= 1e-18 || inner_n < 2.0 {
                        return 0.0;
                    }
                    let (mut sum_b, mut sum_bb, mut cov) = (0.0, 0.0, 0.0);
                    let mut idx = 0usize;
                    for y in MAX_SLIDE..h - MAX_SLIDE {
                        let fy = y as f64 + dy;
                        for x in MAX_SLIDE..w - MAX_SLIDE {
                            let v = frame.at(fy, x as f64 + dx);
                            sum_b += v;
                            sum_bb += v * v;
                            cov += centered[idx] * v;
                            idx += 1;
                        }
                    }
                    let vb = (sum_bb - sum_b * sum_b / inner_n).max(0.0);
                    let denom = (vt * vb).sqrt();
                    if denom <= 1e-18 {
                        0.0
                    } else {
                        cov / denom
                    }
                };
                let best = slides
                    .iter()
                    .map(|&s| (score(s), s))
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                best.map_or_else(|| frame.clone(), |(_, s)| frame.slid(s))
            })
            .collect();
        picture = average(&moved);
    }
    picture
}

fn repeat(picture: &Picture, vertical: bool) -> Option<Repeat> {
    let (w, h) = (picture.width, picture.height);
    let size = if vertical { h } else { w };
    // Every lag that leaves at least two lines to compare.
    let longest_lag = size - 2;
    let scores: Vec<(usize, f64, f64)> = (1..=longest_lag)
        .map(|lag| {
            let (dy, dx) = if vertical { (lag, 0) } else { (0, lag) };
            let rows = h - dy;
            let cols = w - dx;
            let n = rows * cols;
            let r = if n < 2 {
                0.0
            } else {
                let (mut sa, mut sb) = (0.0, 0.0);
                for y in 0..rows {
                    let row_a = &picture.pixels[y * w..y * w + cols];
                    let row_b = &picture.pixels[(y + dy) * w + dx..(y + dy) * w + dx + cols];
                    for (&a, &b) in row_a.iter().zip(row_b) {
                        sa += a;
                        sb += b;
                    }
                }
                let (ma, mb) = (sa / n as f64, sb / n as f64);
                let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
                for y in 0..rows {
                    let row_a = &picture.pixels[y * w..y * w + cols];
                    let row_b = &picture.pixels[(y + dy) * w + dx..(y + dy) * w + dx + cols];
                    for (&a, &b) in row_a.iter().zip(row_b) {
                        let da = a - ma;
                        let db = b - mb;
                        cov += da * db;
                        va += da * da;
                        vb += db * db;
                    }
                }
                let denom = (va * vb).sqrt();
                if denom <= 1e-18 {
                    0.0
                } else {
                    cov / denom
                }
            };
            // A thin overlap matches by luck more easily.
            let z = r.clamp(-0.999_999, 0.999_999).atanh() * (n as f64 - 3.0).sqrt();
            (lag, r, z)
        })
        .collect();
    // Near neighbours always look alike. Start where the likeness stops
    // falling, and skip the slopes of the winning peak the same way.
    let shortest_lag = scores.windows(2).find(|s| s[1].1 >= s[0].1)?[0].0;
    let top = |lags: &mut dyn Iterator<Item = usize>| {
        lags.map(|lag| scores[lag - 1])
            .max_by(|a, b| a.2.total_cmp(&b.2))
    };
    let (lag, r, z) = top(&mut (shortest_lag..=longest_lag))?;
    let falls = |from: usize, to: usize| scores[to - 1].1 < scores[from - 1].1;
    let (mut low, mut high) = (lag, lag);
    while low > shortest_lag && falls(low, low - 1) {
        low -= 1;
    }
    while high < longest_lag && falls(high, high + 1) {
        high += 1;
    }
    let mut others = (shortest_lag..low).chain(high + 1..=longest_lag);
    let (best_other_lag, best_other_lag_r, best_other_lag_z) = top(&mut others)?;
    Some(Repeat {
        lag,
        r,
        z,
        shortest_lag,
        longest_lag,
        best_other_lag,
        best_other_lag_r,
        best_other_lag_z,
    })
}

// Every offset of the tile, scored on the pixels the filter keeps. Pixels
// that show the same spot of the tile are added up first, so each offset
// costs one tile and not the whole picture.
fn placements(
    picture: &Picture,
    source: &Picture,
    tile: usize,
    keep: fn(usize, usize, usize) -> bool,
) -> Vec<Fit> {
    let small = downsample_area(&source.pixels, source.width, tile);
    let mut spots = vec![(0.0, 0.0); tile * tile];
    let mut seen = Vec::new();
    for (i, &p) in picture.pixels.iter().enumerate() {
        let (y, x) = (i / picture.width, i % picture.width);
        if keep(y, x, tile) {
            let spot = &mut spots[y % tile * tile + x % tile];
            spot.0 += p;
            spot.1 += 1.0;
            seen.push(p);
        }
    }
    let count = seen.len().max(1) as f64;
    let center = mean(&seen);
    let spread: f64 = seen.iter().map(|p| (p - center).powi(2)).sum();
    // Two copies side by side, so a shifted row is one slice.
    let rows: Vec<f64> = small
        .chunks_exact(tile)
        .flat_map(|r| [r, r].concat())
        .collect();
    (0..tile * tile)
        .map(|offset| {
            let (offset_y, offset_x) = (offset / tile, offset % tile);
            let (mut cross, mut sum, mut squares) = (0.0, 0.0, 0.0);
            for (y, line) in spots.chunks_exact(tile).enumerate() {
                let at = (y + offset_y) % tile * 2 * tile + offset_x;
                for (&(p, n), &t) in line.iter().zip(&rows[at..at + tile]) {
                    cross += p * t;
                    sum += n * t;
                    squares += n * t * t;
                }
            }
            let scale = (spread * (squares - sum * sum / count)).max(0.0).sqrt();
            Fit {
                tile,
                offset_y,
                offset_x,
                r: if scale > 1e-9 {
                    (cross - center * sum) / scale
                } else {
                    0.0
                },
            }
        })
        .collect()
}

fn best(fits: impl IntoIterator<Item = Fit>) -> Option<Fit> {
    fits.into_iter().max_by(|a, b| a.r.total_cmp(&b.r))
}

fn everywhere(_: usize, _: usize, _: usize) -> bool {
    true
}

fn first_tile(y: usize, x: usize, tile: usize) -> bool {
    y < tile && x < tile
}

fn outside_first_tile(y: usize, x: usize, tile: usize) -> bool {
    !first_tile(y, x, tile)
}

fn fit(picture: &Picture, source: &Picture, sizes: &RangeInclusive<usize>) -> Option<Fit> {
    best(
        sizes
            .clone()
            .filter_map(|tile| best(placements(picture, source, tile, everywhere))),
    )
}

fn wrapped(picture: &Picture, source: &Picture, tile: usize) -> f64 {
    let place = best(placements(picture, source, tile, first_tile));
    let rest = placements(picture, source, tile, outside_first_tile);
    place.map_or(0.0, |p| rest[p.offset_y * tile + p.offset_x].r)
}

fn pictures(pixels: &[u8], width: usize, height: usize) -> Result<Vec<Picture>> {
    if width * height == 0 || pixels.len() < width * height {
        return Err(UfscError::InvalidFormat("no video frames".into()));
    }
    Ok(pixels
        .chunks_exact(width * height)
        .map(|frame| Picture {
            width,
            height,
            pixels: frame.iter().map(|&p| f64::from(p)).collect(),
        })
        .collect())
}

// The average of a recording and its still with the most contrast. Pictures
// drawn a few pixels at a time only show up in one of the two.
fn views(pixels: &[u8], width: usize, height: usize) -> Result<[Picture; 2]> {
    // One frame at a time, since the longer recordings hold tens of thousands.
    let contrast = |frame: &[u8]| {
        let center = frame.iter().map(|&p| f64::from(p)).sum::<f64>() / frame.len() as f64;
        let squares = frame.iter().map(|&p| (f64::from(p) - center).powi(2));
        squares.sum::<f64>()
    };
    let size = (width * height).max(1);
    let frames = pixels.chunks_exact(size);
    let count = frames.len() as f64;
    let mut sums = vec![0.0; size];
    let mut still = (0.0, 0);
    for (i, frame) in frames.enumerate() {
        for (sum, &p) in sums.iter_mut().zip(frame) {
            *sum += f64::from(p) / count;
        }
        let c = contrast(frame);
        if c > still.0 {
            still = (c, i);
        }
    }
    let start = still.1 * size;
    let mut views = pictures(
        pixels.get(start..start + size).unwrap_or(&[]),
        width,
        height,
    )?;
    let still = views.swap_remove(0);
    Ok([
        Picture {
            pixels: sums,
            ..still
        },
        still,
    ])
}

/// Gray frames, one byte per pixel.
pub struct Video<'a> {
    pub name: &'a str,
    pub pixels: &'a [u8],
    pub size: (usize, usize),
}

/// Average all grayscale frames into a single 8-bit image.
pub fn mean_frame(pixels: &[u8], width: usize, height: usize) -> Result<Vec<u8>> {
    let frames = pictures(pixels, width, height)?;
    Ok(average(&frames)
        .pixels
        .into_iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect())
}

/// Align sliding grayscale frames against their mean and return the sharp 8-bit average.
pub fn aligned_average(pixels: &[u8], width: usize, height: usize) -> Result<Vec<u8>> {
    let frames = pictures(pixels, width, height)?;
    let out = if width.min(height) > 4 * MAX_SLIDE {
        align(&frames)
    } else {
        average(&frames)
    };
    Ok(out
        .pixels
        .into_iter()
        .map(|v| v.round().clamp(0.0, 255.0) as u8)
        .collect())
}

pub fn solve(video: &Video, source: &Video, others: &[Video]) -> Result<Tiling> {
    let (width, height) = video.size;
    let (source_width, source_height) = source.size;
    if width.min(height) <= 4 * MAX_SLIDE
        || source_width != source_height
        || others.iter().any(|o| o.size.0 != o.size.1)
    {
        return Err(UfscError::InvalidFormat(format!(
            "cannot fit a {source_width}x{source_height} picture into {width}x{height}"
        )));
    }
    let frames = pictures(video.pixels, width, height)?;
    let source = average(&pictures(source.pixels, source_width, source_height)?);
    let picture = align(&frames);
    let no_repeat = || UfscError::Calibration("no repeat in the picture".into());
    let repeat_y = repeat(&picture, true).ok_or_else(no_repeat)?;
    let repeat_x = repeat(&picture, false).ok_or_else(no_repeat)?;
    // The tile gets every size the repeat search could have returned.
    let shortest = repeat_y.shortest_lag.min(repeat_x.shortest_lag);
    let sizes = shortest..=repeat_y.longest_lag.max(repeat_x.longest_lag);
    let no_fit = || UfscError::Calibration("the picture is flat".into());
    let found = fit(&picture, &source, &sizes).ok_or_else(no_fit)?;
    let unaligned = fit(&average(&frames), &source, &sizes).ok_or_else(no_fit)?;

    let apart = |a: usize, b: usize| a.abs_diff(b).min(found.tile - a.abs_diff(b));
    let elsewhere = placements(&picture, &source, found.tile, everywhere)
        .into_iter()
        .filter(|f| apart(f.offset_y, found.offset_y).max(apart(f.offset_x, found.offset_x)) > 2);
    let best_other_place_r = best(elsewhere).ok_or_else(no_fit)?.r;

    let turned: Vec<(f64, f64)> = (1..8)
        .into_par_iter()
        .map(|way| {
            let control = source.turned(way);
            let r = fit(&picture, &control, &sizes).map_or(0.0, |f| f.r);
            (r, wrapped(&picture, &control, found.tile))
        })
        .collect();
    // The best of many altered copies, and how far the real one stands out.
    let against = |alter: fn(&Picture, u64) -> Picture| {
        let scores: Vec<f64> = (0..SHUFFLES)
            .into_par_iter()
            .filter_map(|seed| fit(&picture, &alter(&source, seed), &sizes))
            .map(|f| f.r)
            .collect();
        let center = mean(&scores);
        let squares: Vec<f64> = scores.iter().map(|r| (r - center).powi(2)).collect();
        let z = (found.r - center) / mean(&squares).sqrt().max(f64::EPSILON);
        (highest(scores.into_iter()), z)
    };
    let (best_shuffled_r, shuffled_z) = against(Picture::shuffled);
    let (best_moved_bars_r, moved_bars_z) = against(Picture::moved_bars);
    let mut rivals = Vec::new();
    for other in others {
        let views = views(other.pixels, other.size.0, other.size.1)?;
        for (view, kind) in views.iter().zip(["average", "still"]) {
            let turns = (0..8)
                .into_par_iter()
                .filter_map(|way| fit(&picture, &view.turned(way), &sizes))
                .collect::<Vec<_>>();
            rivals.push(Rival {
                name: format!("{} {kind}", other.name),
                fit: best(turns).ok_or_else(no_fit)?,
            });
        }
    }
    Ok(Tiling {
        frames: frames.len(),
        repeat_y,
        repeat_x,
        tiles_across: width.min(height) as f64 / found.tile as f64,
        explained: found.r * found.r,
        scale: found.tile as f64 / source_width as f64,
        fit: found,
        unaligned_r: unaligned.r,
        best_other_place_r,
        wrapped_r: wrapped(&picture, &source, found.tile),
        best_turned_wrapped_r: highest(turned.iter().map(|t| t.1)),
        best_turned_r: highest(turned.iter().map(|t| t.0)),
        best_shuffled_r,
        shuffled_z,
        best_moved_bars_r,
        moved_bars_z,
        rivals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SOURCE: usize = 60;
    const FRAME: usize = 24;
    const TILE: usize = 17;

    // An uneven patchwork, so that turning or mirroring it changes it.
    fn patchwork(salt: usize) -> Vec<u8> {
        (0..SOURCE * SOURCE)
            .map(|i| {
                let (y, x) = (i / SOURCE / 10, i % SOURCE / 10);
                let mut mixed = ((y * 6 + x + salt) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                mixed ^= mixed >> 29;
                (mixed.wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 32) as u8
            })
            .collect()
    }

    fn sliding_tiles(source: &[u8]) -> Vec<u8> {
        let pixels: Vec<f64> = source.iter().map(|&p| f64::from(p)).collect();
        let small = downsample_area(&pixels, SOURCE, TILE);
        (0..8)
            .flat_map(|t| {
                let small = small.clone();
                (0..FRAME * FRAME).map(move |i| {
                    let (y, x) = (i / FRAME + 5 + t % 3, i % FRAME + 11 + t / 4);
                    small[y % TILE * TILE + x % TILE] as u8
                })
            })
            .collect()
    }

    // Fits `source` into the video, with `other` as the rival recording.
    fn tiling(video: &[u8], source: &[u8], other: &[u8]) -> Tiling {
        let picture = |pixels, side| Video {
            name: "test",
            pixels,
            size: (side, side),
        };
        let others = [picture(other, SOURCE)];
        solve(&picture(video, FRAME), &picture(source, SOURCE), &others).unwrap()
    }

    #[test]
    fn finds_a_shrunken_tile_in_a_sliding_video() {
        let source = patchwork(3);
        let video = sliding_tiles(&source);
        let found = tiling(&video, &source, &patchwork(1_000));
        assert_eq!((found.repeat_y.lag, found.repeat_x.lag), (TILE, TILE));
        assert_eq!(found.fit.tile, TILE);
        assert!(found.passed());
    }

    #[test]
    fn rejects_a_different_picture() {
        let video = sliding_tiles(&patchwork(3));
        let found = tiling(&video, &patchwork(1_000), &patchwork(2_000));
        assert!(!found.passed());
    }

    #[test]
    fn fails_when_another_recording_fits_better() {
        let source = patchwork(3);
        let mut worn = source.clone();
        worn[..SOURCE * 8].fill(128);
        let video = sliding_tiles(&source);
        assert!(tiling(&video, &worn, &patchwork(1_000)).passed());
        assert!(!tiling(&video, &worn, &source).passed());
    }
}
