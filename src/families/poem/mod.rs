mod calibrate;
mod deconvolve;
mod discover;
mod layout;

pub use discover::{discover, Reading};

use serde::Serialize;

pub const WORK_RATE: u32 = 1_000;
pub const POEM_SHA256: &str = "acd20703f65ed07663851b8000691db111c861c304a511112a7705d591d70612";
const SPACE_LEVEL: f64 = b' ' as f64;
const ACTIVE_CUTOFF: f64 = 8.0;
const EXTRA_PULSE_CUTOFF: f64 = 2.0;
const SHORT_HALF_MS: usize = 200;

pub struct Calibration {
    pub step_ms: usize,
    pub phase_ms: isize,
    pub baseline: f64,
    short_kernel: Vec<f64>,
    long_kernel: Vec<f64>,
    short_energy: f64,
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct BiasCorrection {
    pub radius_ticks: usize,
    pub coefficient: f64,
    pub train_count: usize,
    pub validation_count: usize,
    pub final_count: usize,
    pub validation_before: f64,
    pub validation_after: f64,
    pub final_before: f64,
    pub final_after: f64,
}

pub struct PulseTrain {
    origin_ms: isize,
    step_ms: usize,
    values: Vec<f64>,
    bias: BiasCorrection,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ByteKind {
    Ascii,
    Utf8Lead,
    Utf8Continuation,
    Cr,
    Lf,
}

#[derive(Serialize)]
pub struct ByteReading {
    pub line: usize,
    pub char_pos: usize,
    pub part_index: usize,
    pub tick: usize,
    pub time_ms: isize,
    pub raw_value: f64,
    pub offset_applied: i32,
    pub byte: u8,
    pub kind: ByteKind,
}

#[derive(Serialize)]
pub struct LineRotationStats {
    pub line: usize,
    pub length: usize,
    pub scalar_count: usize,
    pub observed_letters: usize,
    pub null_mean: f64,
    pub null_sd: f64,
    pub z_score: f64,
    pub rank: usize,
    pub best_other: usize,
    pub has_crlf: bool,
}

#[derive(Serialize)]
pub struct RotationStats {
    pub per_line: Vec<LineRotationStats>,
    pub total_observed_letters: usize,
    pub total_null_mean: f64,
    pub total_null_sd: f64,
    pub total_z_score: f64,
    /// Lines after the halfway line. The stride they are scored with comes
    /// from the lines before them.
    pub held_observed_letters: usize,
    pub held_null_mean: f64,
    pub held_null_sd: f64,
    pub held_z_score: f64,
    pub held_nonzero_rotations: usize,
}

#[derive(Serialize)]
pub struct PoemDecode {
    pub text: String,
    #[serde(skip)]
    pub bytes: Vec<u8>,
    pub line_count: usize,
    pub letter_count: usize,
    pub utf8_offset: i32,
    pub utf8_packets_total: usize,
    pub utf8_packets_valid: usize,
    pub bias: BiasCorrection,
    pub readings: Vec<ByteReading>,
    pub rotation_stats: RotationStats,
}

/// Both copies must read the same, and in the later lines the letters must
/// follow the layout found in the earlier ones far better than when rotated.
pub fn passed(first: &PoemDecode, second: &PoemDecode) -> bool {
    first.bytes == second.bytes
        && !first.bytes.is_empty()
        && first.rotation_stats.held_z_score > 5.0
}

fn matched_pick(samples: &[f64], kernel: &[f64], energy: f64, center: usize, dc: f64) -> f64 {
    let half = kernel.len() / 2;
    samples[center - half..center + half]
        .iter()
        .zip(kernel)
        .map(|(&v, &h)| (v - dc) * h)
        .sum::<f64>()
        / energy
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Result;

    const TICK_MS: usize = 10;
    const PERIOD_MS: usize = 1_200;
    const STRIDE: usize = 101;
    const OPENING: usize = 40;
    const LINES: [&str; 16] = [
        "Seven grey geese",
        "cross the barn roof.",
        "Nobody counts them",
        "until the kettle",
        "sings, and by then",
        "only a feather",
        "turns in the yard",
        "where they had been.",
        "A bucket fills slowly",
        "under the broken gutter.",
        "Two boots wait",
        "beside the stove,",
        "one still wet.",
        "The road goes on",
        "past the last lamp",
        "without asking why.",
    ];

    // Silence, then a level with one narrow pulse per tick, then silence.
    // Heights are counted from space.
    fn play(heights: &[f64]) -> Vec<f64> {
        const REACH: isize = 150;
        const LEAD_MS: usize = 20;
        let len = LEAD_MS + heights.len() * TICK_MS;
        let mut out = vec![-0.3; len];
        out[..LEAD_MS].fill(0.0);
        for (i, height) in heights.iter().enumerate().filter(|(_, h)| **h != 0.0) {
            for d in -REACH..=REACH {
                // Off the sample grid, so a zero crossing never lands on a sample.
                let t = (d as f64 - 0.3) / TICK_MS as f64 * std::f64::consts::PI;
                let sinc = t.sin() / t;
                let taper = 0.5 + 0.5 * (std::f64::consts::PI * d as f64 / REACH as f64).cos();
                if let Some(v) = (LEAD_MS + i * TICK_MS)
                    .checked_add_signed(d)
                    .and_then(|at| out.get_mut(at))
                {
                    *v += 0.003 * height * sinc * taper;
                }
            }
        }
        out.resize(len + 3 * PERIOD_MS, 0.0);
        out
    }

    fn ruler() -> Vec<f64> {
        let ticks = PERIOD_MS / TICK_MS;
        let mut heights = vec![0.0; 27 * ticks];
        for (i, letter) in (b'b'..=b'z').enumerate() {
            heights[(i + 1) * ticks - 1] = f64::from(letter) - SPACE_LEVEL;
        }
        play(&heights)
    }

    // Filler is mostly space, with some stray digits and two-byte characters.
    fn filler(count: usize, state: &mut u32) -> Vec<Vec<u8>> {
        (0..count)
            .map(|_| {
                *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match (*state >> 16) % 60 {
                    0 => vec![b'0' + (*state >> 24) as u8 % 10],
                    1 | 2 => "\u{e9}".into(),
                    _ => vec![b' '],
                }
            })
            .collect()
    }

    // Each character is followed by one stride of filler. `turn` rotates the
    // cells of a line, given its number.
    fn track(lines: &[&str], stride: fn(usize) -> usize, turn: fn(usize) -> usize) -> Vec<f64> {
        let mut state = 5;
        let mut cells = filler(OPENING, &mut state);
        for (n, line) in lines.iter().enumerate() {
            let mut row = Vec::new();
            for letter in line.bytes() {
                row.push(vec![letter]);
                row.extend(filler(stride(n), &mut state));
            }
            row.rotate_right(turn(n));
            cells.extend(row);
            if n + 1 < lines.len() {
                cells.extend([vec![b'\r'], vec![b'\n']]);
            }
        }
        // The filter can't see this close to the end, so a two-byte character
        // here would count as two cells.
        let end = cells.len() - SHORT_HALF_MS / TICK_MS;
        cells[end..].fill(vec![b' ']);
        let heights: Vec<f64> = cells
            .concat()
            .into_iter()
            .map(|b| f64::from(b) - SPACE_LEVEL)
            .collect();
        play(&heights)
    }

    fn read(target: &[f64]) -> Result<Reading> {
        discover(target, Some(&ruler()), false)
    }

    fn planted(lines: &[&str]) -> Result<Reading> {
        read(&track(lines, |_| STRIDE, |_| 0))
    }

    #[test]
    fn reads_a_planted_text() -> Result<()> {
        let found = planted(&LINES)?;
        assert_eq!(found.poem.text, LINES.join("\r\n"));
        assert_eq!(found.stride.filler_stride, STRIDE);
        assert_eq!(found.first_char_index, OPENING);
        assert!(passed(&found.poem, &found.poem));
        Ok(())
    }

    #[test]
    fn rejects_copies_that_differ_by_one_letter() -> Result<()> {
        let mut other = LINES;
        other[5] = "only a leather";
        let (a, b) = (planted(&LINES)?.poem, planted(&other)?.poem);
        assert!(passed(&a, &a) && passed(&b, &b));
        assert!(!passed(&a, &b));
        Ok(())
    }

    #[test]
    fn rejects_an_empty_text() -> Result<()> {
        let mut poem = planted(&LINES)?.poem;
        assert!(passed(&poem, &poem));
        poem.bytes.clear();
        assert!(!passed(&poem, &poem));
        Ok(())
    }

    #[test]
    fn rejects_later_lines_turned_out_of_place() -> Result<()> {
        let found = read(&track(&LINES, |_| STRIDE, |n| if n < 8 { 0 } else { 50 }))?;
        assert_eq!(found.stride.filler_stride, STRIDE);
        assert!(!found.poem.bytes.is_empty());
        assert!(!passed(&found.poem, &found.poem));
        Ok(())
    }

    // The later lines hold more text, so they would win a count of the whole
    // recording and then be scored with their own stride.
    #[test]
    fn later_lines_cannot_choose_the_stride_they_are_scored_with() -> Result<()> {
        let lines: Vec<&str> = [&LINES[..8], &[LINES[1]; 8]].concat();
        let found = read(&track(&lines, |n| if n < 8 { STRIDE } else { 89 }, |_| 0))?;
        assert_eq!(found.stride.filler_stride, STRIDE);
        assert_eq!(found.stride.second_half_lag, Some(90));
        assert!(!passed(&found.poem, &found.poem));
        Ok(())
    }
}
