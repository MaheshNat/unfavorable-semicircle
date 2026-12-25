use crate::error::{Result, UfscError};
use crate::render::write_png_rgb;
use crate::transforms::RgbPoint;
use serde::Serialize;

pub type Color = [u8; 3];

// The video runs at 15 frames a second and shows 14 new cells in each.
const CYCLE: usize = 15;
const WIDTH: usize = 700;
// The last row belongs to the picture's frame, not to the band above it.
const BAND_ROWS: std::ops::Range<usize> = 630..699;

#[derive(Debug, Serialize)]
pub struct HeldColumns {
    pub phase: usize,
    pub step: f64,
    /// Smallest and largest mean step among the other phases.
    pub other_steps: (f64, f64),
}

impl HeldColumns {
    /// The held phase stands apart by more than the others differ.
    pub fn passed(&self) -> bool {
        self.other_steps.0 - self.step > self.other_steps.1 - self.other_steps.0
    }
}

#[derive(Debug, Serialize)]
pub struct MirroredRow {
    /// Cells of the last row present in this copy, with their partner.
    pub compared: usize,
    pub matching: usize,
    pub best_wrong_shift: usize,
    pub best_other_row: usize,
    /// Matches when the row is reversed but light and dark are not swapped.
    pub not_swapped: usize,
    /// Matches when light and dark are swapped but the row is not reversed.
    pub not_reversed: usize,
}

impl MirroredRow {
    pub fn passed(&self) -> bool {
        let rivals = [
            self.best_wrong_shift,
            self.best_other_row,
            self.not_swapped,
            self.not_reversed,
        ];
        self.compared > 0
            && self.matching == self.compared
            && rivals.iter().all(|&rival| rival < self.matching)
    }
}

#[derive(Debug, Serialize)]
pub struct Layout {
    pub frames: usize,
    pub missing_frames: usize,
    pub width: usize,
    pub rows: usize,
    pub cells_left_over: usize,
    pub held: HeldColumns,
    pub mirrored: MirroredRow,
    #[serde(skip)]
    pub cells: Vec<Option<Color>>,
}

impl Layout {
    pub fn passed(&self) -> bool {
        self.cells_left_over == 0 && self.held.passed() && self.mirrored.passed()
    }

    /// The square picture. Missing cells are drawn black.
    pub fn png(&self, out: impl std::io::Write) -> Result<()> {
        let rgb: Vec<u8> = self
            .cells
            .iter()
            .flat_map(|cell| cell.unwrap_or_default())
            .collect();
        write_png_rgb(self.width as u32, self.rows as u32, &rgb, out)
    }

    /// The bottom band as points, with red, green and blue as the axes.
    pub fn band_points(&self) -> Vec<RgbPoint> {
        let end = (BAND_ROWS.end * self.width).min(self.cells.len());
        let start = (BAND_ROWS.start * self.width).min(end);
        let present = self.cells[start..end].iter().flatten();
        present
            .map(|&[r, g, b]| RgbPoint {
                x: f32::from(r),
                y: f32::from(g),
                z: f32::from(b),
                r,
                g,
                b,
            })
            .collect()
    }
}

fn find_held(frames: &[Option<Color>]) -> Result<HeldColumns> {
    let mut sums = [(0.0, 0usize); CYCLE];
    for (i, pair) in frames.windows(2).enumerate() {
        if let [Some(a), Some(b)] = pair {
            let change: u32 = a
                .iter()
                .zip(b)
                .map(|(x, y)| u32::from(x.abs_diff(*y)))
                .sum();
            let (sum, count) = &mut sums[(i + 1) % CYCLE];
            *sum += f64::from(change) / 3.0;
            *count += 1;
        }
    }
    if sums.iter().any(|&(_, count)| count == 0) {
        return Err(UfscError::InsufficientSamples {
            required: 2 * CYCLE,
            actual: frames.len(),
        });
    }
    let mut steps: Vec<(f64, usize)> = sums
        .iter()
        .enumerate()
        .map(|(phase, &(sum, count))| (sum / count as f64, phase))
        .collect();
    steps.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(HeldColumns {
        phase: steps[0].1,
        step: steps[0].0,
        other_steps: (steps[1].0, steps[CYCLE - 1].0),
    })
}

// Each row is split halfway between its own darkest and lightest cells,
// because the last row is drawn dimmer than the first.
fn light_cells(row: &[Option<Color>]) -> Vec<Option<bool>> {
    let level = |c: &Color| c.iter().map(|&v| u32::from(v)).sum::<u32>();
    let levels = || row.iter().flatten().map(level);
    let (Some(low), Some(high)) = (levels().min(), levels().max()) else {
        return vec![None; row.len()];
    };
    row.iter()
        .map(|cell| cell.as_ref().map(|c| 2 * level(c) > low + high))
        .collect()
}

fn agree(
    last: &[Option<bool>],
    partner: impl Fn(usize) -> Option<bool>,
    swapped: bool,
) -> (usize, usize) {
    let pairs = last
        .iter()
        .enumerate()
        .filter_map(|(x, a)| Some(((*a)?, partner(x)?)));
    pairs.fold((0, 0), |(same, all), (a, b)| {
        (same + usize::from((a != b) == swapped), all + 1)
    })
}

fn compare_rows(rows: &[Vec<Option<bool>>]) -> Option<MirroredRow> {
    let (last, others) = rows.split_last()?;
    let (first, middle) = others.split_first()?;
    let n = last.len();
    let mirrored = |row: &[Option<bool>], shift: usize| {
        agree(last, |x| row[(2 * n - 1 - x - shift) % n], true)
    };
    let (matching, compared) = mirrored(first, 0);
    Some(MirroredRow {
        compared,
        matching,
        best_wrong_shift: (1..n).map(|s| mirrored(first, s).0).max()?,
        best_other_row: middle.iter().map(|row| mirrored(row, 0).0).max()?,
        not_swapped: agree(last, |x| first[n - 1 - x], false).0,
        not_reversed: agree(last, |x| first[x], true).0,
    })
}

/// One entry per frame time; `None` where the copy lost the frame.
pub fn decode(frames: &[Option<Color>]) -> Result<Layout> {
    let held = find_held(frames)?;
    let cells: Vec<Option<Color>> = frames
        .iter()
        .enumerate()
        .filter(|(i, _)| i % CYCLE != held.phase)
        .map(|(_, &cell)| cell)
        .collect();
    let rows: Vec<Vec<Option<bool>>> = cells.chunks_exact(WIDTH).map(light_cells).collect();
    let mirrored = compare_rows(&rows).ok_or(UfscError::InsufficientSamples {
        required: 3 * WIDTH,
        actual: cells.len(),
    })?;
    Ok(Layout {
        frames: frames.len(),
        missing_frames: frames.iter().filter(|cell| cell.is_none()).count(),
        width: WIDTH,
        rows: rows.len(),
        cells_left_over: cells.len() % WIDTH,
        held,
        mirrored,
        cells,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROWS: usize = 30;

    #[derive(Clone, Copy, PartialEq)]
    enum Last {
        Mirrored,
        NotSwapped,
        NotReversed,
    }

    fn noise(i: usize) -> bool {
        ((i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) & 1 == 1
    }

    fn picture(last: Last, held: bool) -> Vec<Option<Color>> {
        let mut cells: Vec<bool> = (0..WIDTH * ROWS).map(noise).collect();
        for x in 0..WIDTH {
            let from = if last == Last::NotReversed {
                x
            } else {
                WIDTH - 1 - x
            };
            cells[(ROWS - 1) * WIDTH + x] = cells[from] ^ (last != Last::NotSwapped);
        }
        let colors = cells
            .iter()
            .map(|&light| Some([if light { 220 } else { 20 }; 3]));
        if !held {
            return colors.collect();
        }
        let mut out = Vec::new();
        for color in colors {
            out.push(color);
            if out.len() % CYCLE == 8 {
                out.push(color);
            }
        }
        out
    }

    #[test]
    fn finds_held_columns_and_the_mirrored_row() {
        let found = decode(&picture(Last::Mirrored, true)).unwrap();
        assert_eq!(
            (found.held.phase, found.rows, found.cells_left_over),
            (8, ROWS, 0)
        );
        assert_eq!(found.mirrored.matching, WIDTH);
        assert!(found.passed());
    }

    #[test]
    fn missing_frames_are_skipped_not_guessed() {
        let mut frames = picture(Last::Mirrored, true);
        for i in (3..frames.len()).step_by(97) {
            frames[i] = None;
        }
        let found = decode(&frames).unwrap();
        assert!(found.mirrored.compared < WIDTH);
        assert!(found.passed());
    }

    #[test]
    fn rejects_a_picture_without_held_columns() {
        assert!(!decode(&picture(Last::Mirrored, false))
            .unwrap()
            .held
            .passed());
    }

    #[test]
    fn rejects_a_last_row_only_reversed_or_only_swapped() {
        for last in [Last::NotSwapped, Last::NotReversed] {
            let found = decode(&picture(last, true)).unwrap();
            assert!(found.held.passed());
            assert!(!found.mirrored.passed());
        }
    }
}
