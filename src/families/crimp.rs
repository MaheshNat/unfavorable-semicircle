use crate::error::{Result, UfscError};
use crate::signal::{mean, median, pcm_to_u8_level, pearson_r};
use crate::transforms::{byte_to_printable, is_printable_ascii};
use rayon::prelude::*;
use serde::Serialize;

const CR: f64 = b'\r' as f64;
const LF: f64 = b'\n' as f64;

#[derive(Serialize)]
pub struct CrimpDecode {
    pub median_pulse_ms: f64,
    pub median_spacing_ms: f64,
    pub observed_pulses: usize,
    pub period: usize,
    pub num_levels: usize,
    pub level_codes: Vec<i32>,
    pub period_text: String,
    pub paired_groups_text: String,
    pub held_out_r: f64,
    pub best_rotation_r: f64,
    pub reversed_r: f64,
}

impl CrimpDecode {
    /// The levels learned from the first half must predict the second half
    /// better than any rotation, even one pulse, and better than reversed.
    /// Reading each pulse with its neighbors must give the same text.
    pub fn passed(&self) -> bool {
        self.held_out_r > 0.95
            && self.held_out_r > self.best_rotation_r
            && self.held_out_r > self.reversed_r
            && self.level_codes.iter().all(|&c| is_printable_ascii(c))
            && self.paired_groups_text.contains(&self.period_text)
    }
}

struct Pulse {
    index: usize,
    high: f64,
    paired: f64,
}

fn read_pulses(
    pcm: &[f64],
    starts: &[usize],
    width: usize,
    spacing: usize,
    threshold: f64,
) -> Vec<Pulse> {
    let gap = spacing - width;
    let low = |s: &&f64| pcm_to_u8_level(**s) < threshold;
    let level = |i| pcm_to_u8_level(mean(&pcm[i..i + width]));
    let mut pulses = Vec::new();
    let mut previous_gap = None;
    let mut offset = 0;
    for section in starts.chunk_by(|a, b| b - a <= 2 * spacing) {
        let base = offset;
        offset += section.len();
        if section.len() < 3 {
            continue;
        }
        let mut phases: Vec<_> = section
            .iter()
            .enumerate()
            .map(|(i, &pos)| pos as isize - (spacing * i) as isize)
            .collect();
        phases.sort_unstable();
        let Ok(anchor) = usize::try_from(phases[phases.len() / 2]) else {
            continue;
        };
        let tail = anchor + spacing * (section.len() - 1);
        if tail + width > pcm.len() {
            continue;
        }

        // At a cut, the two low intervals tell us how many pulses went missing.
        let before = pcm[..anchor]
            .iter()
            .rev()
            .take(spacing)
            .take_while(low)
            .count();
        let after = pcm[tail + width..]
            .iter()
            .take(spacing)
            .take_while(low)
            .count();
        let gaps = ((previous_gap.unwrap_or(0) + before) as f64 / gap as f64).round() as usize;
        let missing = gaps.saturating_sub(usize::from(previous_gap.is_some()));
        offset += missing;
        previous_gap = Some(after);

        for i in 1..section.len() - 1 {
            let start = anchor + i * spacing;
            let high = level(start);
            // The low intervals on either side carry LF and CR.
            let paired = high + (level(start - width) + level(start + width) - CR - LF) / 2.0;
            pulses.push(Pulse {
                index: base + missing + i,
                high,
                paired,
            });
        }
    }
    pulses
}

fn fit_period(pulses: &[Pulse], midpoint: usize) -> Result<(usize, Vec<f64>)> {
    let mut grid = vec![None; midpoint + 1];
    for p in pulses {
        grid[p.index] = Some(p.high);
    }
    let (period, _) = (1..=midpoint / 2)
        .into_par_iter()
        .filter_map(|lag| {
            let (xs, ys): (Vec<_>, Vec<_>) = grid
                .iter()
                .zip(&grid[lag..])
                .filter_map(|(&a, &b)| a.zip(b))
                .unzip();
            (xs.len() >= 4).then(|| (lag, pearson_r(&xs, &ys)))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .ok_or_else(|| UfscError::Calibration("no repeating CRIMP pulses".into()))?;

    // Equal-width levels must divide the period. BIC penalizes splitting
    // one level into many just to fit the noise.
    let n = pulses.len() as f64;
    let levels = (1..=period)
        .filter(|k| period % k == 0)
        .filter_map(|k| {
            let width = period / k;
            let mut means = vec![0.0; k];
            let mut counts = vec![0; k];
            let bucket = |p: &Pulse| p.index % period / width;
            for p in pulses {
                means[bucket(p)] += p.high;
                counts[bucket(p)] += 1;
            }
            if counts.contains(&0) {
                return None;
            }
            for (m, count) in means.iter_mut().zip(counts) {
                *m /= count as f64;
            }
            let sse: f64 = pulses
                .iter()
                .map(|p| (p.high - means[bucket(p)]).powi(2))
                .sum();
            let bic = n * (sse / n).max(1e-12).ln() + k as f64 * n.ln();
            Some((bic, means))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .ok_or_else(|| UfscError::Calibration("CRIMP has no complete level groups".into()))?
        .1;
    Ok((period, levels))
}

fn decode_crimp(
    pcm: &[f64],
    rate: u32,
    starts: &[usize],
    width: usize,
    spacing: usize,
    threshold: f64,
) -> Result<CrimpDecode> {
    if width < 4 || spacing < 2 * width {
        return Err(UfscError::Calibration("invalid CRIMP pulse spacing".into()));
    }
    let pulses = read_pulses(pcm, starts, width, spacing, threshold);
    if pulses.len() < 8 {
        return Err(UfscError::Calibration(
            "too few CRIMP pulses to compare halves".into(),
        ));
    }
    let midpoint = pulses[pulses.len() - 1].index / 2;
    let (train, held) = pulses.split_at(pulses.partition_point(|p| p.index <= midpoint));
    let (period, mut levels) = fit_period(train, midpoint)?;
    let group_width = period / levels.len();
    levels.iter_mut().for_each(|v| *v = v.round());
    let level_codes: Vec<i32> = levels.iter().map(|&v| v as i32).collect();
    let period_text = level_codes.iter().map(|&c| byte_to_printable(c)).collect();
    let paired_groups_text = pulses
        .chunk_by(|a, b| a.index / group_width == b.index / group_width)
        .map(|group| {
            let avg = group.iter().map(|p| p.paired).sum::<f64>() / group.len() as f64;
            byte_to_printable(avg.round() as i32)
        })
        .collect();
    let observed: Vec<_> = held.iter().map(|p| p.high).collect();
    let score = |shift, levels: &[f64]| {
        let predicted: Vec<_> = held
            .iter()
            .map(|p| levels[(p.index + shift) % period / group_width])
            .collect();
        pearson_r(&observed, &predicted)
    };
    let held_out_r = score(0, &levels);
    let best_rotation_r = (1..period)
        .map(|i| score(i, &levels))
        .fold(f64::NEG_INFINITY, f64::max);
    levels.reverse();
    let reversed_r = score(0, &levels);
    Ok(CrimpDecode {
        median_pulse_ms: width as f64 * 1_000.0 / f64::from(rate),
        median_spacing_ms: spacing as f64 * 1_000.0 / f64::from(rate),
        observed_pulses: pulses.len(),
        period,
        num_levels: levels.len(),
        level_codes,
        period_text,
        paired_groups_text,
        held_out_r,
        best_rotation_r,
        reversed_r,
    })
}

pub fn discover(right_pcm: &[f64], rate: u32) -> Result<CrimpDecode> {
    if right_pcm.len() < rate as usize {
        return Err(UfscError::InsufficientSamples {
            required: rate as usize,
            actual: right_pcm.len(),
        });
    }
    // PCM silence maps to byte 128, above both pulse levels.
    let mut levels: Vec<f64> = right_pcm
        .iter()
        .step_by(8)
        .map(|&s| pcm_to_u8_level(s))
        .filter(|&v| (v - 128.0).abs() > 4.0)
        .collect();
    if levels.len() < 16 {
        return Err(UfscError::Calibration(
            "no CRIMP pulses above silence".to_owned(),
        ));
    }
    levels.sort_by(f64::total_cmp);
    let p10 = levels[levels.len() / 10];
    let p90 = levels[(levels.len() * 9) / 10];
    let adaptive_threshold = 0.5 * (p10 + p90);

    let min_glitch_samples = (0.002 * f64::from(rate)).round().max(1.0) as usize;
    let mut starts = Vec::new();
    let mut widths = Vec::new();
    let mut i = 0usize;
    while i < right_pcm.len() {
        if !right_pcm[i].is_finite() || pcm_to_u8_level(right_pcm[i]) < adaptive_threshold {
            i += 1;
            continue;
        }
        let start = i;
        while i < right_pcm.len() && pcm_to_u8_level(right_pcm[i]) >= adaptive_threshold {
            i += 1;
        }
        let width = i - start;
        if width >= min_glitch_samples {
            starts.push(start);
            widths.push(width as f64);
        }
    }
    if starts.len() < 12 {
        return Err(UfscError::Calibration(
            "too few pulse runs detected in CRIMP".to_owned(),
        ));
    }

    let med_width_samples = median(&widths);
    let short_dts: Vec<f64> = starts
        .windows(2)
        .map(|w| (w[1] - w[0]) as f64)
        .filter(|&dt| dt < 5.0 * med_width_samples)
        .collect();
    if short_dts.is_empty() {
        return Err(UfscError::Calibration(
            "failed to measure inter-pulse spacing in CRIMP".to_owned(),
        ));
    }
    let med_spacing_samples = median(&short_dts);
    let width = med_width_samples.round() as usize;
    let spacing = med_spacing_samples.round() as usize;
    let pulses: Vec<_> = starts
        .into_iter()
        .zip(widths)
        .filter_map(|(i, w)| {
            (width / 2..3 * width / 2)
                .contains(&(w as usize))
                .then_some(i)
        })
        .collect();
    decode_crimp(right_pcm, rate, &pulses, width, spacing, adaptive_threshold)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 4_000;
    const WIDTH: usize = 40;

    // Silence, then five pulses per letter with CR and LF between them.
    fn track(letters: &[u8]) -> Vec<f64> {
        let mut levels = vec![128.0; RATE as usize];
        for &letter in letters {
            for _ in 0..5 {
                for byte in [f64::from(letter), CR, LF] {
                    levels.extend([byte; WIDTH]);
                }
            }
        }
        levels.iter().map(|v| v / 128.0 - 1.0).collect()
    }

    #[test]
    fn reads_a_repeating_word() -> Result<()> {
        let data = discover(&track(&b"WAVE".repeat(12)), RATE)?;
        assert_eq!(data.period_text, "WAVE");
        assert_eq!(data.period, 20);
        assert!(data.passed());
        Ok(())
    }

    #[test]
    fn rejects_letters_that_never_repeat() -> Result<()> {
        let letters: Vec<u8> = (1..=48u32)
            .map(|i| 65 + (i.pow(3) % 101 % 26) as u8)
            .collect();
        assert!(!discover(&track(&letters), RATE)?.passed());
        Ok(())
    }

    #[test]
    fn rejects_a_repeat_that_is_not_text() -> Result<()> {
        let data = discover(&track(&[160, 190, 175, 205].repeat(12)), RATE)?;
        assert!(data.held_out_r > data.best_rotation_r);
        assert!(!data.passed());
        Ok(())
    }
}
