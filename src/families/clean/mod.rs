mod discover;

pub use discover::discover;

use crate::error::{Result, UfscError};
use crate::signal::{adjacent_sums, pcm_to_u8_level, pearson_r, sample_linear};
use crate::transforms::byte_to_printable;
use crate::AUDIO_RATE;
use rayon::prelude::*;
use serde::Serialize;

pub(super) const CR: f64 = b'\r' as f64;
pub(super) const LF: f64 = b'\n' as f64;

// The standalone CLEAN command also decodes the inserts. Each block
// repeats the status message 96 times before an insert interrupts it.
const RIGHT_STEP: usize = AUDIO_RATE as usize / 300;
const UNIT_LEN: usize = 21;
const BLOCK_REPS: usize = 96;
const BLOCK_LEN: usize = BLOCK_REPS * UNIT_LEN;
const BLOCKS_PER_CYCLE: usize = 7;
const LONG_INSERTION_LEN: usize = 23;
const SHORT_INSERTION_LEN: usize = 13;
const CYCLE_LEN: usize = BLOCKS_PER_CYCLE * BLOCK_LEN
    + LONG_INSERTION_LEN
    + (BLOCKS_PER_CYCLE - 1) * SHORT_INSERTION_LEN;

const LEFT_LOOP_LEN: usize = 767;
const LEFT_ASCII_OFFSET: usize = 115;
const UPPER_START: usize = 128;
const UPPER_COUNT: usize = 0xff - 0x80;

// Windows bestfit1252 maps DOS glyphs 0x80..=0xfe to these bytes.
// CP865 and CP850 are close enough to make useful controls.
const CP437: [u8; UPPER_COUNT] = [
    199, 252, 233, 226, 228, 224, 229, 231, 234, 235, 232, 239, 238, 236, 196, 197, 201, 230, 198,
    244, 246, 242, 251, 249, 255, 214, 220, 162, 163, 165, 80, 131, 225, 237, 243, 250, 241, 209,
    170, 186, 191, 172, 172, 189, 188, 161, 171, 187, 166, 166, 166, 166, 166, 166, 166, 43, 43,
    166, 166, 43, 43, 43, 43, 43, 43, 45, 45, 43, 45, 43, 166, 166, 43, 43, 45, 45, 166, 45, 43,
    45, 45, 45, 45, 43, 43, 43, 43, 43, 43, 43, 43, 166, 95, 166, 166, 175, 97, 223, 71, 112, 83,
    115, 181, 116, 70, 84, 79, 100, 56, 102, 101, 110, 61, 177, 61, 61, 40, 41, 247, 152, 176, 183,
    183, 118, 110, 178, 166,
];

const CP865: [u8; UPPER_COUNT] = [
    199, 252, 233, 226, 228, 224, 229, 231, 234, 235, 232, 239, 238, 236, 196, 197, 201, 230, 198,
    244, 246, 242, 251, 249, 255, 214, 220, 248, 163, 216, 80, 131, 225, 237, 243, 250, 241, 209,
    170, 186, 191, 172, 172, 189, 188, 161, 171, 164, 166, 166, 166, 166, 166, 166, 166, 43, 43,
    166, 166, 43, 43, 43, 43, 43, 43, 45, 45, 43, 45, 43, 166, 166, 43, 43, 45, 45, 166, 45, 43,
    45, 45, 45, 45, 43, 43, 43, 43, 43, 43, 43, 43, 166, 95, 166, 166, 175, 97, 223, 71, 112, 83,
    115, 181, 116, 70, 84, 79, 100, 56, 102, 101, 110, 61, 177, 61, 61, 40, 41, 247, 152, 176, 183,
    183, 118, 110, 178, 166,
];

const CP850: [u8; UPPER_COUNT] = [
    199, 252, 233, 226, 228, 224, 229, 231, 234, 235, 232, 239, 238, 236, 196, 197, 201, 230, 198,
    244, 246, 242, 251, 249, 255, 214, 220, 248, 163, 216, 215, 131, 225, 237, 243, 250, 241, 209,
    170, 186, 191, 174, 172, 189, 188, 161, 171, 187, 166, 166, 166, 166, 166, 193, 194, 192, 169,
    166, 166, 43, 43, 162, 165, 43, 43, 45, 45, 43, 45, 43, 227, 195, 43, 43, 45, 45, 166, 45, 43,
    164, 240, 208, 202, 203, 200, 105, 205, 206, 207, 43, 43, 166, 95, 166, 204, 175, 211, 223,
    212, 210, 245, 213, 181, 254, 222, 218, 219, 217, 253, 221, 175, 180, 173, 177, 61, 190, 182,
    167, 247, 184, 176, 168, 183, 185, 179, 178, 166,
];

#[derive(Serialize)]
pub struct AdjacentSumSpan {
    pub bytes: Vec<u8>,
    pub text: String,
    pub rmse: f64,
    pub margin: f64,
}

#[derive(Serialize)]
pub struct StatusLoop {
    pub phase: usize,
    pub cycle_start_byte: usize,
    pub complete_cycles: usize,
    pub unit_text: String,
    pub unit_bytes: Vec<u8>,
    pub unit_rmse: f64,
    pub long_insertion: AdjacentSumSpan,
    pub short_insertion: AdjacentSumSpan,
    pub min_cycle_r: f64,
    pub mean_cycle_r: f64,
    pub max_shift_one_r: f64,
    pub max_reversed_r: f64,
}

#[derive(Serialize)]
pub struct CodepageMatch {
    pub name: &'static str,
    pub adj_r: f64,
    pub raw_r: f64,
    pub adj_rmse: f64,
    pub raw_rmse: f64,
    pub exact_levels: usize,
    pub glyph_count: usize,
}

#[derive(Serialize)]
pub struct CharacterTable {
    pub start_sample: f64,
    pub cycles_used: usize,
    pub fit_rmse: f64,
    pub train_ascii_r: f64,
    pub mean_cr: f64,
    pub mean_lf: f64,
    pub crlf_sum_rmse: f64,
    pub decoded_upper_bytes: Vec<u8>,
    pub cp437: CodepageMatch,
    pub cp865_control: CodepageMatch,
    pub cp850_control: CodepageMatch,
    pub reversed_cp437_control: CodepageMatch,
}

fn clamp_u8(v: f64) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

// Each pair cancels the alternating ringing. Known bytes on both ends
// resolve the remaining ambiguity in the interior.
fn solve_adjacent_sum_span(
    levels: &[f64],
    left_flank: u8,
    right_flank: u8,
) -> Result<AdjacentSumSpan> {
    if levels.len() < 3 {
        return Err(UfscError::InsufficientSamples {
            required: 3,
            actual: levels.len(),
        });
    }
    let sums = adjacent_sums(levels);
    let mut rounded: Vec<i32> = sums.iter().map(|v| v.round() as i32).collect();
    let left_i = i32::from(left_flank);
    let right_i = i32::from(right_flank);

    let reconstruct = |w: &[i32]| -> Vec<i32> {
        let mut seq = Vec::with_capacity(w.len() + 1);
        seq.push(left_i);
        let mut cur = left_i;
        for &pair_sum in w {
            cur = pair_sum - cur;
            seq.push(cur);
        }
        seq
    };

    let initial_seq = reconstruct(&rounded);
    let end_val = *initial_seq.last().unwrap_or(&left_i);
    let diff = right_i - end_val;

    // Each +/-1 step on rounded[i] shifts the right endpoint by (-1)^(len - 1 - i).
    if diff != 0 {
        let step_sign = diff.signum();
        let remaining = diff.unsigned_abs() as usize;
        for _ in 0..remaining {
            let mut best_choice: Option<(usize, i32, f64)> = None;
            for (i, &cur_val) in rounded.iter().enumerate() {
                let delta = step_sign * if (rounded.len() - i) % 2 == 0 { -1 } else { 1 };
                let cost = (f64::from(cur_val + delta) - sums[i]).powi(2)
                    - (f64::from(cur_val) - sums[i]).powi(2);
                if best_choice.is_none_or(|(_, _, best_cost)| cost < best_cost) {
                    best_choice = Some((i, delta, cost));
                }
            }
            if let Some((idx, delta, _)) = best_choice {
                rounded[idx] += delta;
            }
        }
    }

    let final_seq = reconstruct(&rounded);
    let interior = &final_seq[1..final_seq.len() - 1];
    let bytes: Vec<u8> = interior.iter().map(|&b| b.clamp(0, 255) as u8).collect();
    let text: String = interior.iter().map(|&b| byte_to_printable(b)).collect();

    let sse: f64 = rounded
        .iter()
        .zip(&sums)
        .map(|(&p, &s)| (f64::from(p) - s).powi(2))
        .sum();
    let rmse = (sse / sums.len() as f64).sqrt();

    let min_flip = |sign: i32| -> f64 {
        rounded
            .iter()
            .enumerate()
            .map(|(k, &p)| {
                let parity = if k % 2 == 0 { 1.0 } else { -1.0 };
                1.0 + 2.0 * (f64::from(p) - sums[k]) * f64::from(sign) * parity
            })
            .fold(f64::INFINITY, f64::min)
    };
    let margin = min_flip(1) + min_flip(-1);

    Ok(AdjacentSumSpan {
        bytes,
        text,
        rmse,
        margin,
    })
}

fn active_series_end(series: &[f64]) -> usize {
    series
        .iter()
        .rposition(|&v| (v - 128.0).abs() > 4.0)
        .map_or(0, |idx| idx + 1)
}

fn cycle_positions(
    cycle_start: usize,
    from_cycle: usize,
    to_cycle: usize,
    unit_stride: usize,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let mut unit_positions = Vec::new();
    let mut long_positions = Vec::new();
    let mut short_positions = Vec::new();
    for cycle in from_cycle..to_cycle {
        let mut base = cycle_start + cycle * CYCLE_LEN;
        for part in 0..BLOCKS_PER_CYCLE {
            for j in (1..(BLOCK_REPS - 1)).step_by(unit_stride.max(1)) {
                unit_positions.push(base + UNIT_LEN * j);
            }
            base += BLOCK_LEN;
            if part == 0 {
                long_positions.push(base);
                base += LONG_INSERTION_LEN;
            } else {
                short_positions.push(base);
                base += SHORT_INSERTION_LEN;
            }
        }
    }
    (unit_positions, long_positions, short_positions)
}

// For an odd period, squared differences have the same energy at every
// phase. Fourth powers distinguish sharp transitions from blurred ones.
fn sharp_phases(pcm: &[f32], step: f64, unit: usize, start: usize, end: usize) -> Vec<usize> {
    let base = start + unit * 5;
    let repeats = (end.saturating_sub(base + unit) / unit).clamp(1, 40);
    let scores: Vec<_> = (0..step.round() as usize)
        .into_par_iter()
        .map(|phase| {
            let mut avg = vec![0.0; unit];
            for (i, value) in avg.iter_mut().enumerate() {
                for rep in 0..repeats {
                    let t = phase as f64 + (base + rep * unit + i) as f64 * step;
                    *value += pcm_to_u8_level(sample_linear(pcm, t));
                }
                *value /= repeats as f64;
            }
            (0..unit)
                .map(|j| (avg[(j + 1) % unit] - avg[j]).powi(4))
                .sum::<f64>()
        })
        .collect();
    let best = scores.iter().copied().fold(0.0, f64::max);
    scores
        .into_iter()
        .enumerate()
        .filter_map(|(i, score)| (score >= 0.90 * best).then_some(i))
        .collect()
}

fn right_phase(pcm: &[f32]) -> Result<usize> {
    let coarse = right_series(pcm, 0);
    let start = cycle_start(&coarse)?;
    let candidates = sharp_phases(pcm, RIGHT_STEP as f64, UNIT_LEN, start, coarse.len());
    let best = candidates
        .par_iter()
        .filter_map(|&phase| {
            let series = right_series(pcm, phase);
            let cycle_start = cycle_start(&series).ok()?;
            let active_end = active_series_end(&series);
            let complete_cycles = active_end.saturating_sub(cycle_start) / CYCLE_LEN;
            if complete_cycles == 0 {
                return None;
            }
            let from_cycle = usize::from(complete_cycles > 1);
            let (unit_pos, long_pos, short_pos) =
                cycle_positions(cycle_start, from_cycle, complete_cycles, 3);
            let (unit_bytes, _, unit_rmse) = read_unit(&series, &unit_pos);
            let left_flank = unit_bytes[UNIT_LEN - 1];
            let right_flank = unit_bytes[0];
            let long_ins = solve_adjacent_sum_span(
                &avg_flanked_span(&series, &long_pos, LONG_INSERTION_LEN),
                left_flank,
                right_flank,
            )
            .ok()?;
            let short_ins = solve_adjacent_sum_span(
                &avg_flanked_span(&series, &short_pos, SHORT_INSERTION_LEN),
                left_flank,
                right_flank,
            )
            .ok()?;
            let error = UNIT_LEN as f64 * (unit_rmse * unit_rmse)
                + (LONG_INSERTION_LEN + 1) as f64 * (long_ins.rmse * long_ins.rmse)
                + (SHORT_INSERTION_LEN + 1) as f64 * (short_ins.rmse * short_ins.rmse);
            Some((phase, error))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1));

    Ok(best.map_or(0, |(phase, _)| phase))
}

fn cycle_start(series: &[f64]) -> Result<usize> {
    if series.len() < CYCLE_LEN {
        return Err(UfscError::InsufficientSamples {
            required: CYCLE_LEN,
            actual: series.len(),
        });
    }

    let adj = adjacent_sums(series);
    let diff_len = adj.len().saturating_sub(UNIT_LEN);
    let mut prefix = Vec::with_capacity(diff_len + 1);
    prefix.push(0.0);
    for i in 0..diff_len {
        prefix.push(prefix[i] + (adj[i] - adj[i + UNIT_LEN]).abs());
    }

    let mut block_offsets = [0usize; BLOCKS_PER_CYCLE];
    let mut pos = 0usize;
    for (part, slot) in block_offsets.iter_mut().enumerate() {
        *slot = pos;
        pos += BLOCK_LEN
            + if part == 0 {
                LONG_INSERTION_LEN
            } else {
                SHORT_INSERTION_LEN
            };
    }

    let max_start = (series.len() - CYCLE_LEN).min(CYCLE_LEN);
    let interior_len = BLOCK_LEN - UNIT_LEN - 1;

    let mut best_start = 0usize;
    let mut best_cost = f64::INFINITY;
    for c in 0..=max_start {
        let mut cost = 0.0;
        let mut valid = true;
        for &off in &block_offsets {
            let lo = c + off;
            let hi = lo + interior_len;
            if hi >= prefix.len() {
                valid = false;
                break;
            }
            cost += prefix[hi] - prefix[lo];
        }
        if valid && cost < best_cost {
            best_cost = cost;
            best_start = c;
        }
    }

    if !best_cost.is_finite() {
        return Err(UfscError::Calibration("no CLEAN cycle boundary".to_owned()));
    }
    Ok(best_start)
}

fn read_unit(series: &[f64], positions: &[usize]) -> (Vec<u8>, String, f64) {
    let (unit, error) = odd_cycle(series, positions, UNIT_LEN);
    let bytes = unit.iter().map(|&v| v.clamp(0, 255) as u8).collect();
    let text = unit.iter().map(|&v| byte_to_printable(v)).collect();
    (bytes, text, error)
}

// With an odd number of bytes the alternating sum of adjacent pairs
// cancels everything except twice the first byte.
fn odd_cycle(series: &[f64], aligned: &[usize], unit_len: usize) -> (Vec<i32>, f64) {
    let mut pairs = vec![0.0_f64; unit_len];
    for (j, slot) in pairs.iter_mut().enumerate() {
        let s: f64 = aligned
            .iter()
            .map(|&idx| series[idx + j] + series[idx + (j + 1) % unit_len])
            .sum();
        *slot = s / aligned.len() as f64;
    }
    let mut sums: Vec<i32> = pairs.iter().map(|v| v.round() as i32).collect();
    if sums.iter().sum::<i32>().rem_euclid(2) != 0 {
        if let Some((wi, _)) = pairs.iter().enumerate().max_by(|a, b| {
            (a.1 - f64::from(sums[a.0]))
                .abs()
                .total_cmp(&(b.1 - f64::from(sums[b.0])).abs())
        }) {
            sums[wi] += if pairs[wi] > f64::from(sums[wi]) {
                1
            } else {
                -1
            };
        }
    }
    let mut unit = vec![0i32; unit_len];
    unit[0] = sums
        .iter()
        .enumerate()
        .map(|(j, &s)| if j % 2 == 0 { s } else { -s })
        .sum::<i32>()
        / 2;
    for j in 0..(unit_len - 1) {
        unit[j + 1] = sums[j] - unit[j];
    }
    let rmse = (pairs
        .iter()
        .zip(&sums)
        .map(|(&p, &s)| (p - f64::from(s)).powi(2))
        .sum::<f64>()
        / unit_len as f64)
        .sqrt();
    (unit, rmse)
}

fn score_cycles(
    series: &[f64],
    cycle_start: usize,
    complete_cycles: usize,
    template: &[f64],
) -> (f64, f64, f64, f64) {
    let cycle_len = template.len();
    let reversed_template: Vec<f64> = template.iter().rev().copied().collect();
    let mut min_cycle_r = 1.0f64;
    let mut sum_cycle_r = 0.0f64;
    let mut max_shift_one_r = -1.0f64;
    let mut max_reversed_r = -1.0f64;

    for cycle in 0..complete_cycles {
        let s = cycle_start + cycle * cycle_len;
        let e = s + cycle_len;
        let slice = &series[s..e];
        let r = pearson_r(slice, template);
        min_cycle_r = min_cycle_r.min(r);
        sum_cycle_r += r;
        if s >= 1 {
            max_shift_one_r = max_shift_one_r.max(pearson_r(&series[s - 1..e - 1], template));
        } else {
            max_shift_one_r =
                max_shift_one_r.max(pearson_r(&slice[1..], &template[..cycle_len - 1]));
        }
        if e < series.len() {
            max_shift_one_r = max_shift_one_r.max(pearson_r(&series[(s + 1)..=e], template));
        } else {
            max_shift_one_r =
                max_shift_one_r.max(pearson_r(&slice[..cycle_len - 1], &template[1..]));
        }
        max_reversed_r = max_reversed_r.max(pearson_r(slice, &reversed_template));
    }

    (
        min_cycle_r,
        sum_cycle_r / complete_cycles as f64,
        max_shift_one_r,
        max_reversed_r,
    )
}

fn right_series(pcm: &[f32], phase: usize) -> Vec<f64> {
    pcm[phase..]
        .iter()
        .step_by(RIGHT_STEP)
        .map(|&s| pcm_to_u8_level(f64::from(s)))
        .collect()
}

fn avg_flanked_span(series: &[f64], positions: &[usize], len: usize) -> Vec<f64> {
    let valid: Vec<usize> = positions
        .iter()
        .copied()
        .filter(|&i| i >= 1 && i + len < series.len())
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }
    (0..len + 2)
        .map(|j| valid.iter().map(|&i| series[i + j - 1]).sum::<f64>() / valid.len() as f64)
        .collect()
}

pub fn decode_right(pcm: &[f32]) -> Result<StatusLoop> {
    let required = CYCLE_LEN * RIGHT_STEP;
    if pcm.len() < required {
        return Err(UfscError::InsufficientSamples {
            required,
            actual: pcm.len(),
        });
    }

    let phase = right_phase(pcm)?;
    let series = right_series(pcm, phase);
    let cycle_start = cycle_start(&series)?;
    let active_end = active_series_end(&series);
    let complete_cycles = active_end.saturating_sub(cycle_start) / CYCLE_LEN;
    if complete_cycles == 0 {
        return Err(UfscError::InsufficientSamples {
            required: (cycle_start + CYCLE_LEN) * RIGHT_STEP,
            actual: pcm.len(),
        });
    }

    let from_cycle = usize::from(complete_cycles > 1);
    let (unit_positions, long_positions, short_positions) =
        cycle_positions(cycle_start, from_cycle, complete_cycles, 1);

    let (unit_bytes, unit_text, unit_rmse) = read_unit(&series, &unit_positions);
    let left_flank = unit_bytes[UNIT_LEN - 1];
    let right_flank = unit_bytes[0];

    let long_insertion = solve_adjacent_sum_span(
        &avg_flanked_span(&series, &long_positions, LONG_INSERTION_LEN),
        left_flank,
        right_flank,
    )?;
    let short_insertion = solve_adjacent_sum_span(
        &avg_flanked_span(&series, &short_positions, SHORT_INSERTION_LEN),
        left_flank,
        right_flank,
    )?;

    let mut template = Vec::with_capacity(CYCLE_LEN);
    for part in 0..BLOCKS_PER_CYCLE {
        for _ in 0..BLOCK_REPS {
            template.extend(unit_bytes.iter().map(|&b| f64::from(b)));
        }
        let ins = if part == 0 {
            &long_insertion.bytes
        } else {
            &short_insertion.bytes
        };
        template.extend(ins.iter().map(|&b| f64::from(b)));
    }

    let (min_cycle_r, mean_cycle_r, max_shift_one_r, max_reversed_r) =
        score_cycles(&series, cycle_start, complete_cycles, &template);

    Ok(StatusLoop {
        phase,
        cycle_start_byte: cycle_start,
        complete_cycles,
        unit_text,
        unit_bytes,
        unit_rmse,
        long_insertion,
        short_insertion,
        min_cycle_r,
        mean_cycle_r,
        max_shift_one_r,
        max_reversed_r,
    })
}

fn ascii_anchor() -> Vec<f64> {
    (40..=90)
        .flat_map(|code| [f64::from(code), CR, LF])
        .collect()
}

fn anchor_adj_mse(pcm: &[f32], anchor_start: f64, step: f64, anchor: &[f64]) -> f64 {
    let mut total = 0.0;
    let mut prev_err = 0.0;
    for (j, &expected) in anchor.iter().enumerate() {
        let t = anchor_start + j as f64 * step;
        let err = pcm_to_u8_level(sample_linear(pcm, t)) - expected;
        if j > 0 {
            let sum = prev_err + err;
            total += sum * sum;
        }
        prev_err = err;
    }
    total / (anchor.len() - 1) as f64
}

fn codepages(raw: &[f64], adjusted: &[f64]) -> [CodepageMatch; 4] {
    let mut reversed = CP437;
    reversed.reverse();
    [
        ("CP437", &CP437),
        ("CP865", &CP865),
        ("CP850", &CP850),
        ("CP437_rev", &reversed),
    ]
    .map(|(name, table)| evaluate_codepage(name, raw, adjusted, table))
}

fn evaluate_codepage(
    name: &'static str,
    raw_obs: &[f64],
    adj_obs: &[f64],
    table: &[u8],
) -> CodepageMatch {
    let expected: Vec<f64> = table.iter().map(|&b| f64::from(b)).collect();
    let n = expected.len().min(adj_obs.len());
    let adj_r = pearson_r(&adj_obs[..n], &expected[..n]);
    let raw_r = pearson_r(&raw_obs[..n], &expected[..n]);
    let adj_rmse = (adj_obs[..n]
        .iter()
        .zip(&expected[..n])
        .map(|(&a, &e)| (a - e) * (a - e))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    let raw_rmse = (raw_obs[..n]
        .iter()
        .zip(&expected[..n])
        .map(|(&r, &e)| (r - e) * (r - e))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    let exact_levels = adj_obs[..n]
        .iter()
        .zip(&table[..n])
        .filter(|&(&a, &e)| a.round() as i32 == i32::from(e))
        .count();

    CodepageMatch {
        name,
        adj_r,
        raw_r,
        adj_rmse,
        raw_rmse,
        exact_levels,
        glyph_count: n,
    }
}

pub(super) struct LeftFold {
    pub anchor_sample: f64,
    pub fit_rmse: f64,
    pub cycles_used: usize,
    pub train_ascii_r: f64,
    pub mean_cr: f64,
    pub mean_lf: f64,
    pub crlf_sum_rmse: f64,
    pub raw_upper: [f64; UPPER_COUNT],
    pub adj_upper: [f64; UPPER_COUNT],
}

pub(super) fn fold_left_table(
    pcm: &[f32],
    step: f64,
    loop_len: usize,
    anchor_offset: usize,
) -> Result<LeftFold> {
    let anchor = ascii_anchor();
    let anchor_adj = adjacent_sums(&anchor);
    let mut best_coarse_mse = f64::INFINITY;
    let mut best_anchor_start = 0.0f64;

    for phase_slot in 0u8..3 {
        let phase = f64::from(phase_slot) * step / 3.0;
        let n_grid = ((pcm.len() as f64 - phase) / step).floor().max(0.0) as usize;
        if n_grid < loop_len.max(anchor.len() + 1) {
            continue;
        }
        let grid: Vec<f64> = (0..n_grid)
            .map(|k| pcm_to_u8_level(sample_linear(pcm, phase + k as f64 * step)))
            .collect();
        let grid_adj = adjacent_sums(&grid);

        let min_k = anchor_offset.max(1);
        let max_k = if anchor_offset > 0 {
            n_grid.saturating_sub(loop_len.saturating_sub(anchor_offset))
        } else {
            grid_adj.len().saturating_sub(anchor_adj.len())
        };
        if min_k > max_k {
            continue;
        }
        for k in min_k..=max_k {
            if grid_adj[k + 1] > 48.0 || grid_adj[k + 4] > 48.0 {
                continue;
            }
            let mut mse = 0.0;
            for (j, &target_sum) in anchor_adj.iter().enumerate() {
                let d = grid_adj[k + j] - target_sum;
                mse += d * d;
            }
            mse /= anchor_adj.len() as f64;
            if mse < best_coarse_mse {
                best_coarse_mse = mse;
                best_anchor_start = phase + k as f64 * step;
            }
        }
    }

    if !best_coarse_mse.is_finite() {
        return Err(UfscError::Calibration(
            "unable to locate 100 Hz ASCII/CRLF anchor in CLEAN Left stream".to_owned(),
        ));
    }

    let cycle_samples = loop_len as f64 * step;
    let min_anchor = (anchor_offset.max(1) as f64) * step;
    let max_tail = if anchor_offset > 0 {
        (loop_len - anchor_offset) as f64 * step
    } else {
        anchor.len() as f64 * step
    };
    let accept_thresh = (best_coarse_mse * 4.0 + 100.0).max(250.0);
    while best_anchor_start >= min_anchor + cycle_samples {
        let prev = best_anchor_start - cycle_samples;
        if anchor_adj_mse(pcm, prev, step, &anchor) <= accept_thresh {
            best_anchor_start = prev;
        } else {
            break;
        }
    }

    let span = step.ceil() as i64;
    let base_int = best_anchor_start.round() as i64;
    let mut best_int_start = base_int as f64;
    let mut best_int_mse = f64::INFINITY;
    let pcm_end = (pcm.len() - 1) as f64;
    for delta in -span..=span {
        let candidate = (base_int + delta) as f64;
        if candidate < min_anchor || candidate + max_tail >= pcm_end {
            continue;
        }
        let mse = anchor_adj_mse(pcm, candidate, step, &anchor);
        if mse < best_int_mse {
            best_int_mse = mse;
            best_int_start = candidate;
        }
    }

    let mut refined_anchor = best_int_start;
    let mut best_mse = best_int_mse;
    for sub in -64..=64 {
        let candidate = best_int_start + f64::from(sub) / 64.0;
        if candidate < min_anchor || candidate + max_tail >= pcm_end {
            continue;
        }
        let mse = anchor_adj_mse(pcm, candidate, step, &anchor);
        if mse < best_mse {
            best_mse = mse;
            refined_anchor = candidate;
        }
    }

    let fold_tail = if anchor_offset > 0 {
        (loop_len - 1 - anchor_offset) as f64 * step
    } else {
        ((254 - 40) * 3 + 2) as f64 * step
    };
    let mut raw_upper = [0.0f64; UPPER_COUNT];
    let mut adj_upper = [0.0f64; UPPER_COUNT];
    let mut train_obs = vec![0.0f64; anchor.len()];
    let mut cycle_anchor = vec![0.0f64; anchor.len()];
    let mut cr_sum = 0.0;
    let mut lf_sum = 0.0;
    let mut crlf_sq_err = 0.0;
    let mut crlf_count = 0usize;
    let mut cycles_used = 0usize;

    loop {
        let base = refined_anchor + cycles_used as f64 * cycle_samples;
        if base < min_anchor || base + fold_tail >= pcm_end {
            break;
        }
        let sample_at = |offset_bytes: isize| -> f64 {
            pcm_to_u8_level(sample_linear(pcm, base + offset_bytes as f64 * step))
        };
        for (j, slot) in cycle_anchor.iter_mut().enumerate() {
            *slot = sample_at(j as isize);
        }
        if cycles_used > 0 && pearson_r(&cycle_anchor, &anchor) < 0.80 {
            break;
        }
        for (slot, &obs) in train_obs.iter_mut().zip(&cycle_anchor) {
            *slot += obs;
        }
        // A glyph sits between LF and CR, so both adjacent sums add up to twice its level plus 23.
        for j in 40..=254 {
            let pos = (3 * (j - 40)) as isize;
            let cr = sample_at(pos + 1);
            let lf = sample_at(pos + 2);
            cr_sum += cr;
            lf_sum += lf;
            let crlf_err = cr + lf - (CR + LF);
            crlf_sq_err += crlf_err * crlf_err;
            crlf_count += 1;

            if j >= UPPER_START {
                let y_prev = sample_at(pos - 1);
                let y_cur = sample_at(pos);
                let slot = j - UPPER_START;
                raw_upper[slot] += y_cur;
                let q = (y_prev + y_cur) + (y_cur + cr);
                adj_upper[slot] += 0.5 * (q - (CR + LF));
            }
        }
        cycles_used += 1;
    }

    if cycles_used == 0 {
        return Err(UfscError::Calibration(
            "no complete cycles folded in CLEAN Left slow section".to_owned(),
        ));
    }

    let inv_cycles = 1.0 / cycles_used as f64;
    for k in 0..UPPER_COUNT {
        raw_upper[k] *= inv_cycles;
        adj_upper[k] *= inv_cycles;
    }
    for v in &mut train_obs {
        *v *= inv_cycles;
    }

    Ok(LeftFold {
        anchor_sample: refined_anchor,
        fit_rmse: best_mse.sqrt(),
        cycles_used,
        train_ascii_r: pearson_r(&train_obs, &anchor),
        mean_cr: cr_sum / crlf_count as f64,
        mean_lf: lf_sum / crlf_count as f64,
        crlf_sum_rmse: (crlf_sq_err / crlf_count as f64).sqrt(),
        raw_upper,
        adj_upper,
    })
}

pub fn decode_left(pcm: &[f32]) -> Result<CharacterTable> {
    let step = f64::from(AUDIO_RATE) / 100.0;
    let required = (LEFT_LOOP_LEN as f64 * step).ceil() as usize;
    if pcm.len() < required {
        return Err(UfscError::InsufficientSamples {
            required,
            actual: pcm.len(),
        });
    }

    let fold = fold_left_table(pcm, step, LEFT_LOOP_LEN, LEFT_ASCII_OFFSET)?;
    let [cp437, cp865_control, cp850_control, reversed_cp437_control] =
        codepages(&fold.raw_upper, &fold.adj_upper);

    Ok(CharacterTable {
        start_sample: fold.anchor_sample - LEFT_ASCII_OFFSET as f64 * step,
        cycles_used: fold.cycles_used,
        fit_rmse: fold.fit_rmse,
        train_ascii_r: fold.train_ascii_r,
        mean_cr: fold.mean_cr,
        mean_lf: fold.mean_lf,
        crlf_sum_rmse: fold.crlf_sum_rmse,
        decoded_upper_bytes: fold.adj_upper.iter().map(|&v| clamp_u8(v)).collect(),
        cp437,
        cp865_control,
        cp850_control,
        reversed_cp437_control,
    })
}
