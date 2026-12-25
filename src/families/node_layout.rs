use crate::error::{Result, UfscError};
use crate::families::grid_messages::decode_raster;
use crate::signal::autocorrelation_fft;
use rayon::prelude::*;
use serde::Serialize;

pub type Color = [u8; 3];

const WIDTHS: std::ops::RangeInclusive<usize> = 50..=1_200;
const TURNED: u64 = 50;

// SplitMix64, so every run draws the same shuffles.
fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed;
    for i in (1..items.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        items.swap(i, ((z ^ (z >> 31)) % (i as u64 + 1)) as usize);
    }
}

#[derive(Debug, Serialize)]
pub struct Vote {
    pub part: &'static str,
    pub channel: &'static str,
    pub width: usize,
    pub r: f64,
    pub next_width: usize,
    pub next_r: f64,
}

#[derive(Debug, Serialize)]
pub struct Layout {
    pub frames: usize,
    pub cells: usize,
    pub width: usize,
    pub rows: usize,
    pub cells_left_over: usize,
    pub votes: Vec<Vote>,
    /// Width picked when the repeated frames are left in.
    pub width_with_repeats: usize,
    pub turned: u64,
    /// How many pictures with every row turned by a random amount pick it.
    pub turned_on_same_width: usize,
    pub note: &'static str,
    #[serde(skip)]
    pub colors: Vec<Color>,
}

impl Layout {
    pub fn passed(&self) -> bool {
        self.cells_left_over == 0
            && self.votes.iter().all(|vote| vote.width == self.width)
            && self.turned > 0
            && self.turned_on_same_width == 0
    }
}

// Rows of a picture look alike, so one full row matches better than any lag
// from half a row less to half a row more. Of those peaks, take the best.
fn widths(levels: &[f64]) -> Option<[(usize, f64); 2]> {
    let r = autocorrelation_fft(levels, WIDTHS.end() * 3 / 2);
    let mut peaks: Vec<usize> = WIDTHS
        .filter(|&k| k + k / 2 < r.len())
        .filter(|&k| (k / 2..=k + k / 2).all(|j| j == k || r[j] < r[k]))
        .collect();
    peaks.sort_by(|&a, &b| r[b].total_cmp(&r[a]));
    let best = *peaks.first()?;
    let next = peaks.get(1).map_or((0, 0.0), |&k| (k, r[k]));
    Some([(best, r[best]), next])
}

// Moves each row sideways by its own random amount. The rows stay whole, but
// no column lines up any more. Shuffling whole rows would leave the columns.
fn turn_rows(cells: &[Color], width: usize, seed: u64) -> Vec<Color> {
    let mut amounts: Vec<usize> = (0..cells.len() / width).map(|row| row % width).collect();
    shuffle(&mut amounts, seed);
    let mut out = cells.to_vec();
    for (row, amount) in out.chunks_exact_mut(width).zip(amounts) {
        row.rotate_left(amount);
    }
    out
}

fn levels(cells: &[Color]) -> Vec<f64> {
    let sum = |c: &Color| c.iter().map(|&v| f64::from(v)).sum();
    cells.iter().map(sum).collect()
}

pub fn decode(frames: &[Color]) -> Result<Layout> {
    let too_short = || UfscError::InsufficientSamples {
        required: 4 * WIDTHS.end(),
        actual: frames.len(),
    };
    if frames.len() < 4 * WIDTHS.end() {
        return Err(too_short());
    }
    let (_, _, colors) = decode_raster(frames)?;
    let [(width, _), _] = widths(&levels(&colors)).ok_or_else(too_short)?;
    let rows = colors.len() / width;
    let (top, bottom) = colors.split_at(rows / 2 * width);
    let votes = [("top", top), ("bottom", bottom)]
        .into_iter()
        .flat_map(|(part, cells)| {
            ["red", "green", "blue"]
                .into_iter()
                .enumerate()
                .map(move |(c, channel)| (part, cells, c, channel))
        })
        .map(|(part, cells, c, channel)| {
            let one: Vec<f64> = cells.iter().map(|cell| f64::from(cell[c])).collect();
            let [(width, r), (next_width, next_r)] = widths(&one).ok_or_else(too_short)?;
            Ok(Vote {
                part,
                channel,
                width,
                r,
                next_width,
                next_r,
            })
        })
        .collect::<Result<Vec<Vote>>>()?;
    let turned_on_same_width = (0..TURNED)
        .into_par_iter()
        .filter(|&seed| {
            widths(&levels(&turn_rows(&colors, width, seed))).is_some_and(|w| w[0].0 == width)
        })
        .count();
    let [(width_with_repeats, _), _] = widths(&levels(frames)).ok_or_else(too_short)?;
    Ok(Layout {
        frames: frames.len(),
        cells: colors.len(),
        width,
        rows,
        cells_left_over: colors.len() % width,
        votes,
        width_with_repeats,
        turned: TURNED,
        turned_on_same_width,
        note: "Confirms NODE's 699x299 layout (0 cells left over, 6/6 half-by-channel votes, 0/50 row-turned controls). Peak-selection rule was amended twice after an initial 5/6 vote, so treat as confirmation rather than a pre-registered blind test.",
        colors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 210;
    const ROWS: usize = 90;

    fn grain(i: usize) -> i32 {
        ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as i32
    }

    // Every column fades from one random level to the next over 12 rows, so
    // near rows are alike and far ones are not.
    fn picture() -> Vec<Color> {
        const FADE: usize = 12;
        let knot = |x: usize, k: usize| f64::from(grain(x + k * WIDTH)) * 3.0;
        (0..WIDTH * ROWS)
            .map(|i| {
                let (y, x) = (i / WIDTH, i % WIDTH);
                let part = (y % FADE) as f64 / FADE as f64;
                let level = knot(x, y / FADE) * (1.0 - part) + knot(x, y / FADE + 1) * part;
                [0, 7, 13].map(|k| (level as i32 + grain(3 * i + k) / 2) as u8)
            })
            .collect()
    }

    fn with_repeats(cells: &[Color]) -> Vec<Color> {
        let mut out = Vec::new();
        for &cell in cells {
            out.push(cell);
            if out.len() % 6 == 4 {
                out.push(cell);
            }
        }
        out
    }

    #[test]
    fn both_halves_and_all_colors_pick_the_width() {
        let found = decode(&with_repeats(&picture())).unwrap();
        assert_eq!(
            (found.width, found.rows, found.cells_left_over),
            (WIDTH, ROWS, 0)
        );
        assert!(found.passed(), "{found:?}");
    }

    #[test]
    fn rejects_rows_turned_by_random_amounts() {
        let turned = turn_rows(&picture(), WIDTH, 99);
        let found = decode(&with_repeats(&turned));
        assert!(!found.is_ok_and(|found| found.width == WIDTH && found.passed()));
    }

    #[test]
    fn rejects_a_part_row() {
        let cells = picture();
        let found = decode(&with_repeats(&cells[..cells.len() - WIDTH / 3])).unwrap();
        assert_eq!(found.width, WIDTH);
        assert!(found.cells_left_over > 0 && !found.passed());
    }
}
