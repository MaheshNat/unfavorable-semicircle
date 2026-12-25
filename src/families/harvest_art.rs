use crate::error::{Result, UfscError};
use crate::signal::autocorrelation_fft;
use rayon::prelude::*;
use serde::Serialize;

/// Raw 750x700 raster contains 50 held duplicate columns at `x % 15 == 8`,
/// collapsing to the conformal 700x700 image.
pub const RAW_WIDTH: usize = 750;
pub const DEDUP_WIDTH: usize = 700;
pub const RASTER_HEIGHT: usize = 700;
pub const DUP_COL_MOD: usize = 15;
pub const DUP_COL_REM: usize = 8;

pub fn is_duplicate_col(x: usize) -> bool {
    x < RAW_WIDTH && x % DUP_COL_MOD == DUP_COL_REM
}

// Black cells decode below 8. Drawn ones start near 40, because a few are
// dimmer than the rest, and one missing cell lets an outline leak.
const LIT: u8 = 24;
const CUTOFF_NOTE: &str = "Moved from 64 to 24 after seeing the real recording. \
    Under an earlier version of these checks, cutoffs from 8 to 64 passed and 72 up failed.";

// A cell needs a row above and a row below to be enclosed.
const MIN_ROWS: usize = 3;

/// A strip of small shapes, in cells. Both ends are inclusive.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Band {
    pub left: usize,
    pub right: usize,
    pub top: usize,
    pub bottom: usize,
    /// Changes between dark and lit along the average row, over the height.
    pub score: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Gap {
    pub left: usize,
    pub right: usize,
    pub columns: usize,
}

/// How well three ways of drawing the enclosed cells explain the lit ones.
/// Each is the overlap divided by the union.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Fits {
    pub outline_4: f64,
    pub outline_8: f64,
    pub solid: f64,
}

#[derive(Serialize)]
pub struct Harvest {
    pub width: usize,
    pub height: usize,
    pub width_r: f64,
    pub neighbor_width_r: f64,
    pub lit_cutoff: u8,
    pub cutoff_note: &'static str,
    pub band: Band,
    pub lit_cells: usize,
    pub enclosed_cells: usize,
    pub gap: Option<Gap>,
    pub fits: Fits,
    pub shuffles: usize,
    /// How many shuffled pictures led the search back to the same rows.
    pub shuffles_on_same_rows: usize,
    pub best_shuffled_fit: f64,
    pub widest_shuffled_gap: usize,
    pub wrong_width_fit: f64,
    pub windows: usize,
    pub windows_with_blank_margins: usize,
    pub windows_matching: usize,
    pub reads_text: bool,
    #[serde(skip)]
    pub drawing: String,
}

impl Harvest {
    pub fn passed(&self) -> bool {
        let f = self.fits;
        f.outline_4 > f.outline_8.max(f.solid)
            && self.shuffles > 0
            && f.outline_4 > self.best_shuffled_fit
            && f.outline_4 > self.wrong_width_fit
            && self
                .gap
                .is_some_and(|g| g.columns > self.widest_shuffled_gap)
            && self.windows_matching == 0
    }
}

struct Grid {
    width: usize,
    height: usize,
    lit: Vec<bool>,
}

impl Grid {
    fn fold(lit: &[bool], width: usize) -> Self {
        let height = lit.len() / width;
        Self {
            width,
            height,
            lit: lit[..width * height].to_vec(),
        }
    }

    fn at(&self, row: usize, col: usize) -> bool {
        self.lit[row * self.width + col]
    }

    fn crop(&self, band: &Band) -> Self {
        let lit = (band.top..=band.bottom)
            .flat_map(|r| &self.lit[r * self.width + band.left..=r * self.width + band.right])
            .copied()
            .collect();
        Self {
            width: band.right - band.left + 1,
            height: band.bottom - band.top + 1,
            lit,
        }
    }

    // Stepping by a number coprime to the width visits every column once.
    fn shuffled(&self, step: usize) -> Self {
        let lit = (0..self.height)
            .flat_map(|r| (0..self.width).map(move |c| self.at(r, c * step % self.width)))
            .collect();
        Self { lit, ..*self }
    }

    fn pasted(&self, band: &Band, strip: &Self) -> Self {
        let mut lit = self.lit.clone();
        for (r, row) in strip.lit.chunks(strip.width).enumerate() {
            let at = (band.top + r) * self.width + band.left;
            lit[at..at + strip.width].copy_from_slice(row);
        }
        Self { lit, ..*self }
    }
}

// Sums over any rectangle in four lookups.
struct Sums {
    stride: usize,
    sums: Vec<i64>,
}

impl Sums {
    fn new(width: usize, height: usize, value: impl Fn(usize, usize) -> i64) -> Self {
        let stride = width + 1;
        let mut sums = vec![0; stride * (height + 1)];
        for r in 0..height {
            let mut row = 0;
            for c in 0..width {
                row += value(r, c);
                sums[(r + 1) * stride + c + 1] = sums[r * stride + c + 1] + row;
            }
        }
        Self { stride, sums }
    }

    // Row and column ends are exclusive.
    fn sum(&self, rows: (usize, usize), cols: (usize, usize)) -> i64 {
        let at = |r: usize, c: usize| self.sums[r * self.stride + c];
        at(rows.1, cols.1) - at(rows.0, cols.1) - at(rows.1, cols.0) + at(rows.0, cols.0)
    }
}

// Neighboring rows of a picture look alike, so one full row is the best
// match for half a row either side. That rules out short lags, which match
// because neighboring cells do, and multiples of the width.
fn find_width(levels: &[f64]) -> Result<(usize, f64, f64)> {
    let n = levels.len();
    let r = autocorrelation_fft(levels, n / 2);
    let sharpness = |k: usize| r[k] - 0.5 * (r[k - 1] + r[k + 1]);
    let width = (2..r.len() * 2 / 3)
        .filter(|&k| n % k == 0)
        .filter(|&k| (k / 2..=k + k / 2).all(|j| j == k || r[j] < r[k]))
        .max_by(|&a, &b| sharpness(a).total_cmp(&sharpness(b)))
        .ok_or_else(|| UfscError::Calibration("no picture width divides the frames".into()))?;
    Ok((width, r[width], r[width - 1].max(r[width + 1])))
}

// A line of small shapes is long, low and busy, with black rows just above
// and below it. Score each such strip by how often its rows change between
// dark and lit, over its height. This says nothing about how the shapes are
// drawn, so the styles can be compared afterwards.
fn find_band(grid: &Grid) -> Option<Band> {
    let lit = Sums::new(grid.width, grid.height, |r, c| i64::from(grid.at(r, c)));
    let changes = Sums::new(grid.width - 1, grid.height, |r, c| {
        i64::from(grid.at(r, c) != grid.at(r, c + 1))
    });
    let strip = |top: usize, bottom: usize, from: usize, to: usize, best: f64| {
        let rows = (bottom - top + 1) as f64;
        // A row can't change more often than it has cells.
        if to <= from + 1 || (to - from) as f64 / rows <= best {
            return None;
        }
        let score = changes.sum((top, bottom + 1), (from, to - 1)) as f64 / (rows * rows);
        // A blank row would split the strip in two.
        if score <= best || (top..=bottom).any(|r| lit.sum((r, r + 1), (from, to)) == 0) {
            return None;
        }
        let used = |&c: &usize| lit.sum((top, bottom + 1), (c, c + 1)) > 0;
        Some(Band {
            left: (from..to).find(used)?,
            right: (from..to).rfind(used)?,
            top,
            bottom,
            score,
        })
    };
    (1..grid.height.saturating_sub(MIN_ROWS))
        .into_par_iter()
        .filter_map(|top| {
            let mut best: Option<Band> = None;
            for bottom in top + MIN_ROWS - 1..grid.height - 1 {
                let score = best.map_or(0.0, |b| b.score);
                if grid.width as f64 / (bottom - top + 1) as f64 <= score {
                    break;
                }
                let mut from = 0;
                for c in 0..=grid.width {
                    if c < grid.width && !grid.at(top - 1, c) && !grid.at(bottom + 1, c) {
                        continue;
                    }
                    let score = best.map_or(0.0, |b| b.score);
                    best = strip(top, bottom, from, c, score).or(best);
                    from = c + 1;
                }
            }
            best
        })
        .max_by(|a, b| a.score.total_cmp(&b.score))
}

struct Reading {
    band: Band,
    strip: Grid,
    enclosed_cells: usize,
    fits: Fits,
    gap: Option<Gap>,
}

// The whole search. The controls go through it too.
fn read(grid: &Grid) -> Option<Reading> {
    let band = find_band(grid)?;
    let strip = grid.crop(&band);
    let inside = enclosed(&strip, band.left > 0, band.right + 1 < grid.width);
    Some(Reading {
        band,
        enclosed_cells: inside.iter().filter(|&&v| v).count(),
        fits: fits(&strip, &inside),
        gap: find_gap(&strip, band.left),
        strip,
    })
}

// Dark cells that can't reach the outside without crossing a lit one.
// The picture's own edge may cut a letter, so it doesn't count as outside.
fn enclosed(strip: &Grid, open_left: bool, open_right: bool) -> Vec<bool> {
    let (w, h) = (strip.width, strip.height);
    let mut inside: Vec<bool> = strip.lit.iter().map(|&v| !v).collect();
    let mut queue: Vec<usize> = (0..w * h)
        .filter(|i| {
            let (r, c) = (i / w, i % w);
            r == 0 || r + 1 == h || (open_left && c == 0) || (open_right && c + 1 == w)
        })
        .collect();
    while let Some(i) = queue.pop() {
        if !std::mem::replace(&mut inside[i], false) {
            continue;
        }
        let (r, c) = (i / w, i % w);
        if r > 0 {
            queue.push(i - w);
        }
        if r + 1 < h {
            queue.push(i + w);
        }
        if c > 0 {
            queue.push(i - 1);
        }
        if c + 1 < w {
            queue.push(i + 1);
        }
    }
    inside
}

fn fits(strip: &Grid, inside: &[bool]) -> Fits {
    let (w, h) = (strip.width, strip.height);
    let touches = |r: usize, c: usize, corners: bool| {
        (r.saturating_sub(1)..(r + 2).min(h)).any(|y| {
            (c.saturating_sub(1)..(c + 2).min(w))
                .any(|x| (corners || y == r || x == c) && inside[y * w + x])
        })
    };
    let overlap = |drawn: &dyn Fn(usize) -> bool| {
        let (mut both, mut either) = (0usize, 0usize);
        for (i, &lit) in strip.lit.iter().enumerate() {
            let drawn = drawn(i);
            both += usize::from(lit && drawn);
            either += usize::from(lit || drawn);
        }
        both as f64 / either.max(1) as f64
    };
    Fits {
        outline_4: overlap(&|i| !inside[i] && touches(i / w, i % w, false)),
        outline_8: overlap(&|i| !inside[i] && touches(i / w, i % w, true)),
        solid: overlap(&|i| touches(i / w, i % w, false)),
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

// Every other window of the band's size, held to the band's own test.
fn other_windows(grid: &Grid, band: &Band, fit: f64) -> (usize, usize, usize) {
    let lit = Sums::new(grid.width, grid.height, |r, c| i64::from(grid.at(r, c)));
    let (w, h) = (band.right - band.left + 1, band.bottom - band.top + 1);
    (1..grid.height - h)
        .into_par_iter()
        .filter(|top| top.abs_diff(band.top) >= h)
        .flat_map_iter(|top| (0..=grid.width - w).map(move |left| (top, left)))
        .map(|(top, left)| {
            let cols = (left, left + w);
            let blank = lit.sum((top - 1, top), cols) == 0
                && lit.sum((top + h, top + h + 1), cols) == 0
                && lit.sum((top, top + h), cols) > 0;
            let matching = blank && {
                let strip = grid.crop(&Band {
                    left,
                    right: left + w - 1,
                    top,
                    bottom: top + h - 1,
                    score: 0.0,
                });
                let inside = enclosed(&strip, left > 0, left + w < grid.width);
                let f = fits(&strip, &inside);
                f.outline_4 > f.outline_8.max(f.solid) && f.outline_4 >= fit
            };
            (1, usize::from(blank), usize::from(matching))
        })
        .reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
}

// The longest run of blank columns.
fn find_gap(strip: &Grid, left: usize) -> Option<Gap> {
    let mut longest: Option<Gap> = None;
    let mut start = 0;
    for c in 0..=strip.width {
        if c < strip.width && (0..strip.height).all(|r| !strip.at(r, c)) {
            continue;
        }
        if c - start > longest.map_or(0, |g| g.columns) {
            longest = Some(Gap {
                left: left + start,
                right: left + c - 1,
                columns: c - start,
            });
        }
        start = c + 1;
    }
    longest
}

/// Find a strip of small shapes in a picture sent one cell per frame, and
/// say which of three drawing styles suits it best.
///
/// This doesn't read the strip or show that it is writing.
pub fn decode(frames: &[[u8; 3]]) -> Result<Harvest> {
    let peaks: Vec<u8> = frames.iter().map(|&[r, g, b]| r.max(g).max(b)).collect();
    let levels: Vec<f64> = peaks.iter().map(|&v| f64::from(v)).collect();
    let (width, width_r, neighbor_width_r) = find_width(&levels)?;
    let lit: Vec<bool> = peaks.iter().map(|&v| v >= LIT).collect();
    let grid = Grid::fold(&lit, width);
    let found = read(&grid)
        .ok_or_else(|| UfscError::Calibration("no strip with black rows around it".into()))?;
    let (band, strip) = (found.band, &found.strip);

    // Shuffle the strip's columns, put it back and search the whole picture
    // again. A step and its complement give mirror images, so half are enough.
    let steps: Vec<usize> = (2..strip.width.div_ceil(2))
        .filter(|&step| gcd(step, strip.width) == 1)
        .collect();
    let shuffled: Vec<Reading> = steps
        .par_iter()
        .filter_map(|&step| read(&grid.pasted(&band, &strip.shuffled(step))))
        .collect();
    let wrong_width_fit = [width - 1, width + 1]
        .into_iter()
        .filter_map(|w| read(&Grid::fold(&lit, w)))
        .map(|r| r.fits.outline_4)
        .fold(0.0, f64::max);
    let (windows, windows_with_blank_margins, windows_matching) =
        other_windows(&grid, &band, found.fits.outline_4);

    let drawing = strip
        .lit
        .chunks(strip.width)
        .flat_map(|row| {
            row.iter()
                .map(|&v| if v { '#' } else { '.' })
                .chain(std::iter::once('\n'))
        })
        .collect();
    Ok(Harvest {
        width,
        height: grid.height,
        width_r,
        neighbor_width_r,
        lit_cutoff: LIT,
        cutoff_note: CUTOFF_NOTE,
        band,
        lit_cells: strip.lit.iter().filter(|&&v| v).count(),
        enclosed_cells: found.enclosed_cells,
        gap: found.gap,
        fits: found.fits,
        shuffles: steps.len(),
        shuffles_on_same_rows: shuffled
            .iter()
            .filter(|r| (r.band.top, r.band.bottom) == (band.top, band.bottom))
            .count(),
        best_shuffled_fit: shuffled
            .iter()
            .map(|r| r.fits.outline_4)
            .fold(0.0, f64::max),
        widest_shuffled_gap: shuffled
            .iter()
            .filter_map(|r| r.gap)
            .map(|g| g.columns)
            .max()
            .unwrap_or(0),
        wrong_width_fit,
        windows,
        windows_with_blank_margins,
        windows_matching,
        reads_text: false,
        drawing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::RangeInclusive;

    const WIDTH: usize = 150;
    const HEIGHT: usize = 60;
    const TOP: usize = 40;
    // Made-up letters, five rows tall, repeated along the line.
    const INK: [&str; 5] = [
        "##.....#...###...#...#..####.",
        "#.#....#..#......##.##..#....",
        "###...#...#..##..#.#.#..###..",
        "#..#..#...#...#..#...#..#....",
        "###..###...###...#...#..####.",
    ];

    #[derive(Clone, Copy, Debug)]
    enum Style {
        Outline4,
        Outline8,
        Solid,
    }

    // A slope above, a line of lettering below it with some columns
    // blanked, and a flat block at the bottom.
    fn picture(style: Style, blank: RangeInclusive<usize>) -> Vec<[u8; 3]> {
        let ink = |r: isize, c: isize| {
            (0..5).contains(&r)
                && (0..100).contains(&c)
                && INK[r as usize].as_bytes()[c as usize % 29] == b'#'
        };
        let mut cells = vec![[0, 0, 0]; WIDTH * HEIGHT];
        for r in 0..HEIGHT {
            for c in 0..WIDTH {
                let (y, x) = (r as isize - TOP as isize - 1, c as isize - 21);
                let near = |corners: bool| {
                    (-1..=1).any(|dy| {
                        (-1..=1).any(|dx| (corners || dy == 0 || dx == 0) && ink(y + dy, x + dx))
                    })
                };
                let line = match style {
                    Style::Outline4 => near(false) && !ink(y, x),
                    Style::Outline8 => near(true) && !ink(y, x),
                    Style::Solid => near(false),
                };
                let hill = (3..34).contains(&r) && (60 - r / 3..90).contains(&c);
                let floor = r >= 52 && c < 120;
                if hill || floor || (line && !blank.contains(&c)) {
                    cells[r * WIDTH + c] = [0, 114, 0];
                }
            }
        }
        cells
    }

    fn rows(found: &Harvest) -> (usize, usize) {
        (found.band.top, found.band.bottom)
    }

    #[test]
    fn finds_an_outlined_line_and_its_gap() {
        let found = decode(&picture(Style::Outline4, 60..=66)).unwrap();
        assert_eq!((found.width, found.height), (WIDTH, HEIGHT));
        assert_eq!(rows(&found), (TOP, TOP + 6));
        assert_eq!((found.band.left, found.band.right), (20, 121));
        assert_eq!(
            found.gap,
            Some(Gap {
                left: 60,
                right: 66,
                columns: 7
            })
        );
        assert!(found.passed());
    }

    #[test]
    fn finds_the_line_in_any_style_but_passes_only_one() {
        let eight = decode(&picture(Style::Outline8, 60..=66)).unwrap();
        assert_eq!(rows(&eight), (TOP, TOP + 6));
        assert!(eight.fits.outline_8 > eight.fits.outline_4);
        assert!(!eight.passed());
        let solid = decode(&picture(Style::Solid, 60..=66)).unwrap();
        assert_eq!(rows(&solid), (TOP, TOP + 6));
        assert!(!solid.passed());
    }

    #[test]
    fn rejects_a_gap_no_wider_than_chance() {
        let found = decode(&picture(Style::Outline4, 60..=60)).unwrap();
        assert_eq!(rows(&found), (TOP, TOP + 6));
        assert!(!found.passed());
    }

    #[test]
    fn rejects_a_line_with_its_columns_shuffled() {
        let source = picture(Style::Outline4, 60..=66);
        let mut mixed = source.clone();
        for r in TOP..=TOP + 6 {
            for c in 0..100 {
                mixed[r * WIDTH + 20 + c] = source[r * WIDTH + 20 + c * 37 % 100];
            }
        }
        let found = decode(&mixed).unwrap();
        assert_eq!(rows(&found), (TOP, TOP + 6));
        assert!(!found.passed());
    }

    #[test]
    fn rejects_frames_without_a_picture() {
        assert!(decode(&vec![[0, 0, 0]; 9_000]).is_err());
    }

    #[test]
    fn duplicate_columns_collapse_750_to_700() {
        let dup_count = (0..RAW_WIDTH).filter(|&x| is_duplicate_col(x)).count();
        assert_eq!(dup_count, 50);
        assert_eq!(RAW_WIDTH - dup_count, DEDUP_WIDTH);
        assert!(is_duplicate_col(8));
        assert!(is_duplicate_col(23));
        assert!(!is_duplicate_col(0));
        assert!(!is_duplicate_col(RAW_WIDTH));
    }
}
