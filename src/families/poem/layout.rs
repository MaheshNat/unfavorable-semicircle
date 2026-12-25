use super::{ByteKind, ByteReading, LineRotationStats, PoemDecode, PulseTrain, RotationStats};
use crate::error::{Result, UfscError};
use rayon::prelude::*;
use std::cmp::Reverse;

pub struct ScalarCell {
    pub tick: usize,
    pub width: usize,
    pub nearest: i32,
    pub ch: char,
}

pub(super) struct LineSpan {
    pub line: usize,
    pub u0: usize,
    pub u1: usize,
    pub b1: usize,
    pub length: usize,
    pub blocks: usize,
    pub has_crlf: bool,
}

fn utf8_cell_width(v: f64, remaining: usize) -> usize {
    let raw = if v > 211.0 {
        3
    } else if v > 160.0 {
        2
    } else {
        1
    };
    raw.min(remaining)
}

pub fn segment_cells(values: &[f64]) -> (Vec<ScalarCell>, Vec<usize>) {
    let mut cells = Vec::with_capacity(values.len());
    let mut boundaries = Vec::new();
    let mut i = 0;
    while i < values.len() {
        let s = values[i];
        if i + 1 < values.len() && (s - 13.0).abs() <= 1.5 && (values[i + 1] - 10.0).abs() <= 1.5 {
            boundaries.push(cells.len());
        }
        let width = utf8_cell_width(s, values.len() - i);
        let nearest = if s.is_finite() { s.round() as i32 } else { -1 };
        let ch = if width > 1 {
            '◇'
        } else if nearest == -1 {
            '_'
        } else if (24..=39).contains(&nearest) {
            ' '
        } else if (40..=126).contains(&nearest) {
            nearest as u8 as char
        } else {
            '?'
        };
        cells.push(ScalarCell {
            tick: i,
            width,
            nearest,
            ch,
        });
        i += width;
    }
    (cells, boundaries)
}

pub(super) fn build_line_spans(
    cells: &[ScalarCell],
    boundaries: &[usize],
    total_ticks: usize,
    first_char_index: usize,
    filler_stride: usize,
) -> Vec<LineSpan> {
    let mut spans = Vec::new();
    let mut u0 = first_char_index;
    let mut ends = boundaries.to_vec();
    ends.push(cells.len());

    for (idx, u1) in ends.into_iter().enumerate() {
        if u1 < u0 || u0 >= cells.len() {
            break;
        }
        let has_crlf = u1 < cells.len();
        let b1 = if has_crlf {
            cells[u1].tick
        } else {
            total_ticks
        };
        // Each complete block is filler. The remainder is the line length
        // in Unicode scalars, which can occupy more than one tick.
        let diff = u1 - u0;
        spans.push(LineSpan {
            line: idx + 1,
            u0,
            u1,
            b1,
            length: diff % filler_stride,
            blocks: diff / filler_stride,
            has_crlf,
        });
        u0 = u1 + 2;
    }
    spans
}

// Fit only on filler. Exclude every possible text column, even the ones
// the final route skips, as well as the CRLF delimiters.
pub(super) fn build_target_mask(
    cells: &[ScalarCell],
    spans: &[LineSpan],
    total_ticks: usize,
    filler_stride: usize,
) -> Vec<bool> {
    let mut mask = vec![false; total_ticks];
    for span in spans {
        for (u, cell) in cells.iter().enumerate().take(span.u1).skip(span.u0) {
            if (u - span.u0) % filler_stride < span.length {
                mask[cell.tick..cell.tick + cell.width].fill(true);
            }
        }
        if span.has_crlf {
            mask[span.b1..span.b1 + 2].fill(true);
        }
    }
    mask
}

fn decode_utf8_packet(values: &[f64], delta: i32) -> Option<char> {
    let mut bytes = [0u8; 4];
    if values.is_empty() || values.len() > 4 {
        return None;
    }
    for (slot, &v) in bytes.iter_mut().zip(values) {
        if !v.is_finite() {
            return None;
        }
        *slot = u8::try_from(v.round() as i32 + delta).ok()?;
    }
    let s = std::str::from_utf8(&bytes[..values.len()]).ok()?;
    let mut chars = s.chars();
    let ch = chars.next()?;
    if chars.next().is_none() && ch.len_utf8() == values.len() {
        Some(ch)
    } else {
        None
    }
}

// Setting the baseline to space already undoes the shift for ASCII.
// The continuation bytes of filler must still land in 0x80..=0xbf.
// Their observed range (125..=188) leaves just one shift, +3.
fn calibrate_utf8_offset(
    values: &[f64],
    cells: &[ScalarCell],
    mask: &[bool],
) -> (i32, usize, usize) {
    let packets: Vec<_> = cells
        .iter()
        .filter(|cell| cell.width > 1)
        .map(|cell| (cell.tick, &values[cell.tick..cell.tick + cell.width]))
        .collect();
    let fit_packets: Vec<_> = packets
        .iter()
        .filter(|(tick, _)| *tick < values.len() / 2 && !mask[*tick])
        .map(|&(_, bytes)| bytes)
        .collect();

    let tails = fit_packets
        .iter()
        .flat_map(|p| &p[1..])
        .filter(|v| v.is_finite())
        .map(|v| v.round() as i32);
    let (Some(min), Some(max)) = (tails.clone().min(), tails.max()) else {
        return (0, packets.len(), 0);
    };
    let lo = 128 - min;
    let hi = 191 - max;
    let delta = if lo == hi {
        lo
    } else {
        // A noisy recording may have no shift that fits every packet.
        (lo.min(hi)..=lo.max(hi))
            .max_by_key(|&shift| {
                let valid = fit_packets
                    .iter()
                    .filter(|p| decode_utf8_packet(p, shift).is_some())
                    .count();
                (valid, Reverse(shift.abs()))
            })
            .unwrap_or(0)
    };

    let valid_total = packets
        .iter()
        .filter(|(_, p)| decode_utf8_packet(p, delta).is_some())
        .count();
    (delta, packets.len(), valid_total)
}

#[derive(Clone, Copy)]
struct RouteSite {
    group: usize,
    tick: usize,
    ch: char,
    width: usize,
}

type RouteScore = (i32, i32, i32, i32);

const fn add_score(a: RouteScore, b: RouteScore) -> RouteScore {
    (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
}

fn char_weight(v: char) -> RouteScore {
    (
        i32::from(v.is_ascii_alphabetic()),
        0,
        i32::from(v == '.' || v == ','),
        -i32::from(!v.is_ascii_alphabetic() && !matches!(v, ' ' | '.' | ',')),
    )
}

const fn advance_penalty(group: usize, prior: usize) -> RouteScore {
    (0, -(group.saturating_sub(prior + 1) as i32), 0, 0)
}

fn solve_line_route(input: &[Vec<RouteSite>], last_block: usize) -> Result<Vec<RouteSite>> {
    let n = input.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut back: Vec<Vec<(RouteScore, usize)>> = input
        .iter()
        .map(|row| vec![((0, 0, 0, 0), 0); row.len()])
        .collect();

    for p in (0..n).rev() {
        for (j, x) in input[p].iter().enumerate() {
            let (tail, next) = if p + 1 == n {
                (advance_penalty(last_block, x.group), 0)
            } else {
                input[p + 1]
                    .iter()
                    .enumerate()
                    .filter(|(_, y)| y.group >= x.group)
                    .map(|(k, y)| {
                        (
                            add_score(back[p + 1][k].0, advance_penalty(y.group, x.group)),
                            k,
                        )
                    })
                    .max()
                    .ok_or_else(|| {
                        UfscError::InvalidFormat(format!(
                            "no chronological route continuation at position {p}"
                        ))
                    })?
            };
            back[p][j] = (add_score(tail, char_weight(x.ch)), next);
        }
    }

    let (_, mut j) = input[0]
        .iter()
        .enumerate()
        .map(|(k, x)| (add_score(back[0][k].0, advance_penalty(x.group, 0)), k))
        .max()
        .ok_or_else(|| {
            UfscError::InvalidFormat("empty route candidates at position 0".to_owned())
        })?;

    let mut path = Vec::with_capacity(n);
    for (p, row) in input.iter().enumerate() {
        path.push(row[j]);
        j = back[p][j].1;
    }
    Ok(path)
}

// Sorting rows backwards within a column prevents two hits in the same
// column from extending the longest chronological subsequence.
pub fn letter_hits(
    letter_positions: &[usize],
    scalar_count: usize,
    line_len: usize,
    stride: usize,
    spin: usize,
) -> usize {
    if line_len == 0 || scalar_count == 0 {
        return 0;
    }
    let mut active = Vec::with_capacity(letter_positions.len());
    for &i in letter_positions {
        let r = (i + scalar_count - spin) % scalar_count;
        if r % stride < line_len {
            active.push((r % stride, Reverse(r / stride)));
        }
    }
    active.sort_unstable();
    let mut tails = Vec::new();
    for (_, Reverse(row)) in active {
        let at = tails.partition_point(|&k| k <= row);
        if at == tails.len() {
            tails.push(row);
        } else {
            tails[at] = row;
        }
    }
    tails.len()
}

fn aggregate_rotation<'a>(
    lines: impl Iterator<Item = &'a LineRotationStats>,
) -> (usize, f64, f64, f64) {
    let mut obs = 0usize;
    let mut mean = 0.0;
    let mut var = 0.0;
    for l in lines {
        obs += l.observed_letters;
        mean += l.null_mean;
        var += l.null_sd * l.null_sd;
    }
    let sd = var.sqrt();
    let z = if sd > 1e-12 {
        (obs as f64 - mean) / sd
    } else {
        0.0
    };
    (obs, mean, sd, z)
}

fn rotation_stats(
    cells: &[ScalarCell],
    spans: &[LineSpan],
    filler_stride: usize,
    split_tick: usize,
) -> RotationStats {
    let per_line: Vec<LineRotationStats> = spans
        .par_iter()
        .map(|span| {
            let scalar_count = span.u1 - span.u0;
            let loc: Vec<_> = cells[span.u0..span.u1]
                .iter()
                .enumerate()
                .filter_map(|(i, cell)| cell.ch.is_ascii_alphabetic().then_some(i))
                .collect();
            if scalar_count <= 1 || span.length == 0 {
                return LineRotationStats {
                    line: span.line,
                    length: span.length,
                    scalar_count,
                    observed_letters: 0,
                    null_mean: 0.0,
                    null_sd: 0.0,
                    z_score: 0.0,
                    rank: 1,
                    best_other: 0,
                    has_crlf: span.has_crlf,
                };
            }
            let scores: Vec<usize> = (0..scalar_count)
                .map(|spin| letter_hits(&loc, scalar_count, span.length, filler_stride, spin))
                .collect();
            let observed = scores[0];
            let null_slice = &scores[1..];
            let count = null_slice.len() as f64;
            let mean = null_slice.iter().sum::<usize>() as f64 / count;
            let var = null_slice
                .iter()
                .map(|&q| (q as f64 - mean).powi(2))
                .sum::<f64>()
                / count;
            let sd = var.sqrt();
            let z = if sd > 1e-12 {
                (observed as f64 - mean) / sd
            } else {
                0.0
            };
            let rank = 1 + null_slice.iter().filter(|&&q| q >= observed).count();
            let best_other = null_slice.iter().copied().max().unwrap_or(0);
            LineRotationStats {
                line: span.line,
                length: span.length,
                scalar_count,
                observed_letters: observed,
                null_mean: mean,
                null_sd: sd,
                z_score: z,
                rank,
                best_other,
                has_crlf: span.has_crlf,
            }
        })
        .collect();

    let (total_observed_letters, total_null_mean, total_null_sd, total_z_score) =
        aggregate_rotation(per_line.iter());

    // The last line ends at silence, so it has no CRLF anchor.
    let held: Vec<&LineRotationStats> = per_line
        .iter()
        .zip(spans)
        .filter(|(l, span)| cells[span.u0].tick > split_tick && l.has_crlf)
        .map(|(l, _)| l)
        .collect();
    let (held_observed_letters, held_null_mean, held_null_sd, held_z_score) =
        aggregate_rotation(held.iter().copied());
    let held_nonzero_rotations: usize = held.iter().map(|l| l.scalar_count.saturating_sub(1)).sum();

    RotationStats {
        per_line,
        total_observed_letters,
        total_null_mean,
        total_null_sd,
        total_z_score,
        held_observed_letters,
        held_null_mean,
        held_null_sd,
        held_z_score,
        held_nonzero_rotations,
    }
}

fn decode_line_bytes(
    span: &LineSpan,
    cells: &[ScalarCell],
    train: &PulseTrain,
    filler_stride: usize,
    utf8_offset: i32,
    bytes: &mut Vec<u8>,
    readings: &mut Vec<ByteReading>,
) -> Result<()> {
    let values = &train.values;
    let origin_ms = train.origin_ms;
    if span.length > 0 {
        let mut columns: Vec<Vec<RouteSite>> = vec![Vec::new(); span.length];
        for (u, cell) in cells.iter().enumerate().take(span.u1).skip(span.u0) {
            let p = (u - span.u0) % filler_stride;
            if p >= span.length || cell.nearest == -1 {
                continue;
            }
            columns[p].push(RouteSite {
                group: (u - span.u0) / filler_stride,
                tick: cell.tick,
                ch: cell.ch,
                width: cell.width,
            });
        }

        let final_group = columns[span.length - 1]
            .last()
            .ok_or_else(|| {
                UfscError::InvalidFormat(format!(
                    "line {} has no observed terminal column",
                    span.line
                ))
            })?
            .group;
        for col in &mut columns {
            col.retain(|site| site.group <= final_group);
            if col.is_empty() {
                return Err(UfscError::InvalidFormat(format!(
                    "line {} has an empty candidate column after terminal pruning",
                    span.line
                )));
            }
        }

        let chosen = solve_line_route(&columns, span.blocks)?;
        for (pos, site) in chosen.iter().enumerate() {
            let delta = if site.width > 1 { utf8_offset } else { 0 };
            for part in 0..site.width {
                let tick = site.tick + part;
                let raw_val = values[tick];
                if !raw_val.is_finite() {
                    return Err(UfscError::InvalidFormat(format!(
                        "non-finite reading at tick {tick}"
                    )));
                }
                let adjusted = raw_val.round() as i32 + delta;
                let byte = u8::try_from(adjusted).map_err(|_| {
                    UfscError::InvalidFormat(format!("byte {adjusted} out of range at tick {tick}"))
                })?;
                let kind = match (site.width, part) {
                    (1, _) => ByteKind::Ascii,
                    (_, 0) => ByteKind::Utf8Lead,
                    _ => ByteKind::Utf8Continuation,
                };
                bytes.push(byte);
                readings.push(ByteReading {
                    line: span.line,
                    char_pos: pos,
                    part_index: part,
                    tick,
                    time_ms: origin_ms + (tick * train.step_ms) as isize,
                    raw_value: raw_val,
                    offset_applied: delta,
                    byte,
                    kind,
                });
            }
        }
    }

    if span.has_crlf {
        for (part, kind) in [(0usize, ByteKind::Cr), (1usize, ByteKind::Lf)] {
            let tick = span.b1 + part;
            let raw_val = values[tick];
            if !raw_val.is_finite() {
                return Err(UfscError::InvalidFormat(format!(
                    "non-finite line delimiter at tick {tick}"
                )));
            }
            let byte = u8::try_from(raw_val.round() as i32).map_err(|_| {
                UfscError::InvalidFormat(format!("line delimiter out of range at tick {tick}"))
            })?;
            bytes.push(byte);
            readings.push(ByteReading {
                line: span.line,
                char_pos: span.length + part,
                part_index: 0,
                tick,
                time_ms: origin_ms + (tick * train.step_ms) as isize,
                raw_value: raw_val,
                offset_applied: 0,
                byte,
                kind,
            });
        }
    }
    Ok(())
}

/// Lines after `split_tick` are scored as held out.
pub fn decode(
    train: &PulseTrain,
    first_char: usize,
    stride: usize,
    split_tick: usize,
) -> Result<PoemDecode> {
    let values = &train.values;
    let (cells, boundaries) = segment_cells(values);
    let spans = build_line_spans(&cells, &boundaries, values.len(), first_char, stride);
    if spans.is_empty() {
        return Err(UfscError::InvalidFormat(
            "no text lines found in pulse train".to_owned(),
        ));
    }

    let mask = build_target_mask(&cells, &spans, values.len(), stride);
    let (utf8_offset, utf8_packets_total, utf8_packets_valid) =
        calibrate_utf8_offset(values, &cells, &mask);

    let mut bytes = Vec::new();
    let mut readings = Vec::new();
    for span in &spans {
        decode_line_bytes(
            span,
            &cells,
            train,
            stride,
            utf8_offset,
            &mut bytes,
            &mut readings,
        )?;
    }

    let text = String::from_utf8_lossy(&bytes).into_owned();
    let letter_count = text.chars().filter(char::is_ascii_alphabetic).count();
    let rotation_stats = rotation_stats(&cells, &spans, stride, split_tick);

    Ok(PoemDecode {
        text,
        bytes,
        line_count: spans.len(),
        letter_count,
        utf8_offset,
        utf8_packets_total,
        utf8_packets_valid,
        bias: train.bias,
        readings,
        rotation_stats,
    })
}
