use crate::error::{Result, UfscError};
use crate::signal::{autocorrelation_fft, mean, median};
use crate::transforms::is_printable_ascii;
use rayon::prelude::*;
use serde::Serialize;

pub type Color = [u8; 3];

// The pictures run at 25 cells a second inside 30 fps video, so one frame
// in every six is a repeat.
const CYCLE: usize = 6;
const SHUFFLES: u64 = 200;
// Groups wider than a byte are searched too, so nine is not just the limit.
const MAX_GROUP: usize = 17;

/// How cells become bytes. Learned from one recording, then left alone.
#[derive(Clone, Debug, Serialize)]
pub struct Rule {
    pub group_cells: usize,
    pub light_is_one: bool,
    pub high_bit_first: bool,
    pub dark_below: f64,
    pub light_above: f64,
}

#[derive(Debug, Serialize)]
pub struct Learned {
    pub rule: Rule,
    pub groups: usize,
    /// Cells covered by the best run with any other group size.
    pub runner_up_cells: usize,
    pub printable_share: f64,
    pub rival_printable_share: f64,
}

#[derive(Debug, Serialize)]
pub struct Message {
    pub text: String,
    pub start_cell: usize,
    pub row: usize,
    pub column: usize,
    pub separator_level: f64,
    /// Rows over which the separators keep their color.
    pub bar_first_row: usize,
    pub bar_rows: usize,
    /// Cells of the separator color anywhere outside these bars.
    pub same_color_elsewhere: usize,
}

#[derive(Debug, Serialize)]
pub struct Controls {
    /// Longest printable run under the other polarity and bit orders.
    pub rival_rules: usize,
    /// Longest printable run when a frame that is not a repeat is dropped.
    pub other_phases: usize,
    /// Longest printable run over all shuffles of the cells.
    pub shuffled: usize,
    pub shuffles: u64,
}

impl Controls {
    pub fn longest(&self) -> usize {
        self.rival_rules.max(self.other_phases).max(self.shuffled)
    }
}

#[derive(Debug, Serialize)]
pub struct Picture {
    pub frames: usize,
    pub dropped_phase: usize,
    pub repeat_change: f64,
    pub next_smallest_change: f64,
    pub cells: usize,
    pub width: usize,
    pub width_r: f64,
    pub rows: usize,
    pub cells_left_over: usize,
    pub messages: Vec<Message>,
    pub controls: Controls,
}

impl Picture {
    /// The cells fill whole rows and some text outlasts every control.
    pub fn passed(&self) -> bool {
        self.cells_left_over == 0 && !self.messages.is_empty()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Dark,
    Light,
    Grey,
    Colored,
}

fn classify(color: Color, dark_below: f64, light_above: f64) -> Cell {
    let all = |test: &dyn Fn(f64) -> bool| color.iter().all(|&v| test(f64::from(v)));
    if all(&|v| v < dark_below) {
        Cell::Dark
    } else if all(&|v| v > light_above) {
        Cell::Light
    } else if all(&|v| v >= dark_below && v <= light_above) {
        Cell::Grey
    } else {
        Cell::Colored
    }
}

fn is_group(group: &[Cell]) -> bool {
    group.split_last().is_some_and(|(separator, bits)| {
        *separator == Cell::Grey && bits.iter().all(|b| matches!(b, Cell::Dark | Cell::Light))
    })
}

fn byte(group: &[Cell], rule: &Rule) -> Option<u8> {
    if !is_group(group) {
        return None;
    }
    let bits = &group[..group.len() - 1];
    let push =
        |value: u8, cell: &Cell| value << 1 | u8::from((*cell == Cell::Light) == rule.light_is_one);
    Some(if rule.high_bit_first {
        bits.iter().fold(0, push)
    } else {
        bits.iter().rev().fold(0, push)
    })
}

struct Repeats {
    phase: usize,
    change: f64,
    next: f64,
}

fn find_repeats(frames: &[Color]) -> Result<Repeats> {
    if frames.len() < 2 * CYCLE {
        return Err(UfscError::InsufficientSamples {
            required: 2 * CYCLE,
            actual: frames.len(),
        });
    }
    let mut changes: Vec<(f64, usize)> = (0..CYCLE)
        .map(|phase| {
            let steps: Vec<f64> = (phase..frames.len())
                .step_by(CYCLE)
                .filter(|&i| i > 0)
                .map(|i| {
                    let pairs = frames[i].iter().zip(&frames[i - 1]);
                    pairs.map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / 3.0
                })
                .collect();
            (mean(&steps), phase)
        })
        .collect();
    changes.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(Repeats {
        phase: changes[0].1,
        change: changes[0].0,
        next: changes[1].0,
    })
}

fn drop_phase(frames: &[Color], phase: usize) -> Vec<Color> {
    let kept = frames
        .iter()
        .enumerate()
        .filter(|(i, _)| i % CYCLE != phase);
    kept.map(|(_, &color)| color).collect()
}

/// Drop the 1-in-6 repeated frame phase and recover the raster width for rendering.
pub fn decode_raster(frames: &[Color]) -> Result<(usize, usize, Vec<Color>)> {
    let repeats = find_repeats(frames)?;
    let cells = drop_phase(frames, repeats.phase);
    let (width, _) = find_width(&cells)?;
    let rows = cells.len() / width;
    Ok((width, rows, cells))
}

// Each possible separator sets its own cuts, halfway to black and to white.
// The grouping that explains the longest stretch of cells wins.
pub fn learn(frames: &[Color]) -> Result<Learned> {
    let cells = drop_phase(frames, find_repeats(frames)?.phase);
    let mut best: Vec<(usize, usize, Rule)> = (2..=MAX_GROUP)
        .into_par_iter()
        .filter_map(|size| {
            let runs = (0..(cells.len() + 1).saturating_sub(size)).map(|start| {
                let grey = mean(&cells[start + size - 1].map(f64::from));
                let (dark_below, light_above) = (grey / 2.0, (grey + 255.0) / 2.0);
                let groups = cells[start..]
                    .chunks_exact(size)
                    .take_while(|group| {
                        let (separator, bits) = (group[size - 1], &group[..size - 1]);
                        let kind = |c| classify(c, dark_below, light_above);
                        kind(separator) == Cell::Grey
                            && bits
                                .iter()
                                .all(|&c| matches!(kind(c), Cell::Dark | Cell::Light))
                    })
                    .count();
                let rule = Rule {
                    group_cells: size,
                    light_is_one: true,
                    high_bit_first: true,
                    dark_below,
                    light_above,
                };
                (groups * size, start, rule)
            });
            runs.reduce(|a, b| if b.0 > a.0 { b } else { a })
        })
        .collect();
    best.sort_by_key(|run| std::cmp::Reverse(run.0));
    let [(covered, start, rule), (runner_up_cells, ..), ..] = best.as_slice() else {
        return Err(UfscError::Calibration("no groups of cells".into()));
    };
    if rule.group_cells > 9 || *covered == 0 {
        return Err(UfscError::Calibration(format!(
            "best group of {} cells does not hold a byte",
            rule.group_cells
        )));
    }
    let kinds: Vec<Cell> = cells[*start..start + covered]
        .iter()
        .map(|&c| classify(c, rule.dark_below, rule.light_above))
        .collect();
    let mut readings: Vec<(f64, Rule)> = readings(rule)
        .into_iter()
        .map(|rule| {
            let bytes = kinds
                .chunks_exact(rule.group_cells)
                .filter_map(|g| byte(g, &rule));
            let good = bytes.filter(|&b| is_printable_ascii(i32::from(b))).count();
            (
                good as f64 * rule.group_cells as f64 / *covered as f64,
                rule,
            )
        })
        .collect();
    readings.sort_by(|a, b| b.0.total_cmp(&a.0));
    Ok(Learned {
        groups: covered / rule.group_cells,
        runner_up_cells: *runner_up_cells,
        printable_share: readings[0].0,
        rival_printable_share: readings[1].0,
        rule: readings.swap_remove(0).1,
    })
}

fn readings(rule: &Rule) -> Vec<Rule> {
    [(true, true), (true, false), (false, true), (false, false)]
        .map(|(light_is_one, high_bit_first)| Rule {
            light_is_one,
            high_bit_first,
            ..rule.clone()
        })
        .to_vec()
}

fn kinds(cells: &[Color], rule: &Rule) -> Vec<Cell> {
    let kind = |&c: &Color| classify(c, rule.dark_below, rule.light_above);
    cells.iter().map(kind).collect()
}

// Every starting cell is tried. A run ends at the first group that is not
// framed by a separator or not printable.
fn printable_runs(kinds: &[Cell], rule: &Rule) -> Vec<(usize, String)> {
    let size = rule.group_cells;
    let letter = |start: usize| {
        kinds
            .get(start..start + size)
            .and_then(|group| byte(group, rule))
            .filter(|&b| is_printable_ascii(i32::from(b)))
    };
    (0..kinds.len())
        .filter(|&start| start < size || letter(start - size).is_none())
        .filter_map(|start| {
            let run = (start..).step_by(size).map_while(letter);
            let text: String = run.map(char::from).collect();
            (!text.is_empty()).then_some((start, text))
        })
        .collect()
}

fn longest(kinds: &[Cell], rule: &Rule) -> usize {
    let runs = printable_runs(kinds, rule);
    runs.iter().map(|(_, text)| text.len()).max().unwrap_or(0)
}

// SplitMix64 keeps the shuffles the same on every run.
fn shuffle<T>(items: &mut [T], mut state: u64) {
    for i in (1..items.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        items.swap(i, ((z ^ (z >> 31)) % (i as u64 + 1)) as usize);
    }
}

// Neighboring cells look alike, so the correlation falls away from lag zero.
// The row above brings it back up.
fn find_width(cells: &[Color]) -> Result<(usize, f64)> {
    let levels: Vec<f64> = cells.iter().map(|c| mean(&c.map(f64::from))).collect();
    let r = autocorrelation_fft(&levels, levels.len() / 2);
    let rise = r.windows(2).position(|w| w[1] > w[0]);
    rise.and_then(|from| {
        let lags = r.iter().copied().enumerate().skip(from + 1);
        lags.max_by(|a, b| a.1.total_cmp(&b.1))
    })
    .ok_or_else(|| UfscError::Calibration("no repeating row width".into()))
}

fn near(color: Color, level: f64, noise: f64) -> bool {
    color.iter().all(|&v| (f64::from(v) - level).abs() <= noise)
}

fn locate(
    cells: &[Color],
    width: usize,
    rule: &Rule,
    noise: f64,
    (start, text): (usize, String),
) -> Message {
    let size = rule.group_cells;
    let separators = (0..text.len()).map(|i| start + (i + 1) * size - 1);
    let levels: Vec<f64> = separators
        .clone()
        .flat_map(|i| cells[i].map(f64::from))
        .collect();
    let separator_level = median(&levels);
    let (row, column) = (start / width, start % width);
    let is_bar = |r: usize| {
        separators.clone().all(|i| {
            let cell = cells.get(i - row * width + r * width);
            cell.is_some_and(|&c| near(c, separator_level, noise))
        })
    };
    let above = (0..row).rev().take_while(|&r| is_bar(r)).count();
    let bar_rows = above + (row..).take_while(|&r| is_bar(r)).count();
    let same_color = cells.iter().filter(|&&c| near(c, separator_level, noise));
    Message {
        start_cell: start,
        row,
        column,
        separator_level,
        bar_first_row: row - above,
        bar_rows,
        same_color_elsewhere: same_color.count().saturating_sub(bar_rows * text.len()),
        text,
    }
}

pub fn read(frames: &[Color], rule: &Rule) -> Result<Picture> {
    let repeats = find_repeats(frames)?;
    let cells = drop_phase(frames, repeats.phase);
    let (width, width_r) = find_width(&cells)?;
    let found = kinds(&cells, rule);

    let rivals = readings(rule)
        .into_iter()
        .filter(|r| (r.light_is_one, r.high_bit_first) != (rule.light_is_one, rule.high_bit_first));
    // Either frame of a matching pair can go, so the one before is no control.
    let twin = (repeats.phase + CYCLE - 1) % CYCLE;
    let phases = (0..CYCLE).filter(|&p| p != repeats.phase && p != twin);
    let controls = Controls {
        rival_rules: rivals.map(|r| longest(&found, &r)).max().unwrap_or(0),
        other_phases: phases
            .map(|p| longest(&kinds(&drop_phase(frames, p), rule), rule))
            .max()
            .unwrap_or(0),
        shuffled: (0..SHUFFLES)
            .into_par_iter()
            .map(|seed| {
                let mut mixed = found.clone();
                shuffle(&mut mixed, seed);
                longest(&mixed, rule)
            })
            .max()
            .unwrap_or(0),
        shuffles: SHUFFLES,
    };
    let mut texts = printable_runs(&found, rule);
    texts.retain(|(_, text)| text.len() > controls.longest());
    // The black and white cells show how far the codec moves a color.
    let noise = texts
        .iter()
        .flat_map(|(start, text)| {
            cells[*start..]
                .chunks_exact(rule.group_cells)
                .take(text.len())
        })
        .flat_map(|group| group[..rule.group_cells - 1].iter().flatten())
        .map(|&v| f64::from(v.min(255 - v)))
        .fold(0.0, f64::max);
    let messages = texts
        .into_iter()
        .map(|found| locate(&cells, width, rule, noise, found))
        .collect();
    Ok(Picture {
        frames: frames.len(),
        dropped_phase: repeats.phase,
        repeat_change: repeats.change,
        next_smallest_change: repeats.next,
        cells: cells.len(),
        width,
        width_r,
        rows: cells.len() / width,
        cells_left_over: cells.len() % width,
        messages,
        controls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 61;
    const ROWS: usize = 200;

    // A colorful picture where each row resembles the ones near it, as in the
    // real ones.
    fn picture() -> Vec<Color> {
        const BLUR: usize = 6;
        let mut noise: Vec<usize> = (0..WIDTH * (ROWS + BLUR)).collect();
        shuffle(&mut noise, 7);
        (0..WIDTH * ROWS)
            .map(|i| {
                let near: usize = (0..BLUR).map(|row| noise[i + row * WIDTH] % 160).sum();
                let level = (near / BLUR) as u8;
                [level, 180 - level / 2, 40 + level / 2]
            })
            .collect()
    }

    // Seven bits a letter, dark for one, low bit first. The recordings use
    // none of these.
    fn plant(cells: &mut [Color], start: usize, text: &str, grey: u8) {
        for (i, letter) in text.bytes().enumerate() {
            for bit in 0..7 {
                let level = if letter >> bit & 1 == 1 { 2 } else { 253 };
                cells[start + 8 * i + bit] = [level; 3];
            }
            for row in 0..3 {
                cells[start + 8 * i + 7 + row * WIDTH] = [grey; 3];
            }
        }
    }

    // Repeats every sixth frame, starting at the third.
    fn film(cells: &[Color]) -> Vec<Color> {
        let repeat = |(i, &c): (usize, &Color)| vec![c; if i % 5 == 1 { 2 } else { 1 }];
        cells.iter().enumerate().flat_map(repeat).collect()
    }

    fn teacher() -> Vec<Color> {
        let mut cells = picture();
        plant(&mut cells, 0, "pitch dark", 90);
        film(&cells)
    }

    #[test]
    fn a_rule_learned_on_one_picture_reads_another() {
        let learned = learn(&teacher()).unwrap();
        assert_eq!(learned.rule.group_cells, 8);
        assert!(learned.printable_share > learned.rival_printable_share);

        let mut cells = picture();
        plant(&mut cells, 5 * WIDTH + 9, "Bring it", 120);
        let found = read(&film(&cells), &learned.rule).unwrap();
        assert!(found.passed());
        assert_eq!(
            (found.dropped_phase, found.width, found.rows),
            (2, WIDTH, ROWS)
        );
        assert_eq!(found.messages.len(), 1);
        let message = &found.messages[0];
        assert_eq!(message.text, "Bring it");
        assert_eq!((message.row, message.column), (5, 9));
        assert_eq!((message.bar_first_row, message.bar_rows), (5, 3));
        assert_eq!(message.separator_level, 120.0);
    }

    #[test]
    fn the_same_letters_without_separators_are_not_a_message() {
        let rule = learn(&teacher()).unwrap().rule;
        let mut cells = picture();
        plant(&mut cells, 5 * WIDTH + 9, "Bring it", 255);
        let found = read(&film(&cells), &rule).unwrap();
        assert!(!found.passed());
        assert!(found.messages.is_empty());
    }

    #[test]
    fn a_cut_off_picture_fails() {
        let rule = learn(&teacher()).unwrap().rule;
        let mut cells = picture();
        plant(&mut cells, 0, "Bring it", 120);
        cells.truncate(150 * WIDTH + 5);
        let found = read(&film(&cells), &rule).unwrap();
        assert_eq!((found.messages.len(), found.cells_left_over), (1, 5));
        assert!(!found.passed());
    }
}
