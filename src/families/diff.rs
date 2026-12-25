//! Decoder for `YT3/DIFF` (disputed third channel): period-6 duplicate-frame
//! cadence with BT.601 studio-range 2-channel byte encoding (`R_hi`, `B_lo`).

use crate::error::{Result, UfscError};
use crate::transforms::{decode_bt601_stream, is_text_ascii, Bt601ChannelOrder};
use serde::Serialize;

const EXPECTED_PERIOD: usize = 6;
const ANCHORS: [&str; 4] = [
    "Four score",
    "upon this continent",
    "new nation",
    "conceived in liberty",
];

#[derive(Clone, Debug, Serialize)]
pub struct DiffReport {
    pub total_frames: usize,
    pub kept_frames: usize,
    pub period: usize,
    pub printable_share: f64,
    pub swapped_order_printable_share: f64,
    pub shuffled_printable_share: f64,
    pub anchor_hits: usize,
    pub anchor_total: usize,
    pub preview: String,
    pub disputed_channel_note: String,
}

impl DiffReport {
    pub fn passed(&self) -> bool {
        self.kept_frames >= 100
            && self.printable_share >= 0.85
            && self.printable_share > self.swapped_order_printable_share + 0.25
            && self.anchor_hits >= 3
    }
}

fn printable_ratio(bytes: &[u8]) -> f64 {
    if bytes.is_empty() {
        return 0.0;
    }
    let ok = bytes.iter().filter(|&&b| is_text_ascii(b)).count();
    ok as f64 / bytes.len() as f64
}

fn l1_rgb(a: [u8; 3], b: [u8; 3]) -> f64 {
    (f64::from(a[0]) - f64::from(b[0])).abs()
        + (f64::from(a[1]) - f64::from(b[1])).abs()
        + (f64::from(a[2]) - f64::from(b[2])).abs()
}

/// Drop the repeated frame phase in a period-6 stream when one phase is a duplicate.
fn dedup_period(frames: &[[u8; 3]], period: usize) -> Vec<[u8; 3]> {
    if frames.len() < period * 2 {
        return frames.to_vec();
    }
    let mut phase_diff = vec![0.0_f64; period];
    let mut phase_count = vec![0usize; period];
    for i in 1..frames.len() {
        let p = i % period;
        phase_diff[p] += l1_rgb(frames[i], frames[i - 1]);
        phase_count[p] += 1;
    }
    let means: Vec<f64> = phase_diff
        .iter()
        .zip(&phase_count)
        .map(|(&s, &c)| if c == 0 { f64::INFINITY } else { s / c as f64 })
        .collect();
    let (dup_phase, &min_diff) = means
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or((0, &f64::INFINITY));
    let mut others: Vec<f64> = means
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != dup_phase)
        .map(|(_, &v)| v)
        .collect();
    others.sort_by(f64::total_cmp);
    let median_other = others.get(others.len() / 2).copied().unwrap_or(0.0);
    if median_other > 0.0 && min_diff < median_other / 3.0 {
        frames
            .iter()
            .enumerate()
            .filter(|&(i, _)| i == 0 || i % period != dup_phase)
            .map(|(_, &rgb)| rgb)
            .collect()
    } else {
        frames.to_vec()
    }
}

pub fn decode(frames: &[[u8; 3]]) -> Result<DiffReport> {
    if frames.len() < 12 {
        return Err(UfscError::InsufficientSamples {
            required: 12,
            actual: frames.len(),
        });
    }
    let kept = dedup_period(frames, EXPECTED_PERIOD);
    let primary = decode_bt601_stream(&kept, Bt601ChannelOrder::RedHighBlueLow);
    let swapped = decode_bt601_stream(&kept, Bt601ChannelOrder::BlueHighRedLow);

    // Deterministic nibble-mismatch control: pair red from frame i with blue from a distant frame.
    let shifted_frames: Vec<[u8; 3]> = kept
        .iter()
        .enumerate()
        .map(|(i, &[r, g, _])| [r, g, kept[(i + 17) % kept.len()][2]])
        .collect();
    let shuffled = decode_bt601_stream(&shifted_frames, Bt601ChannelOrder::RedHighBlueLow);

    let text: String = primary
        .iter()
        .map(|&b| if is_text_ascii(b) { b as char } else { '?' })
        .collect();
    let lower = text.to_ascii_lowercase();
    let anchor_hits = ANCHORS
        .iter()
        .filter(|&&phrase| lower.contains(&phrase.to_ascii_lowercase()))
        .count();
    let preview: String = text.chars().take(120).collect();

    Ok(DiffReport {
        total_frames: frames.len(),
        kept_frames: kept.len(),
        period: EXPECTED_PERIOD,
        printable_share: printable_ratio(&primary),
        swapped_order_printable_share: printable_ratio(&swapped),
        shuffled_printable_share: printable_ratio(&shuffled),
        anchor_hits,
        anchor_total: ANCHORS.len(),
        preview,
        disputed_channel_note:
            "YT3 is a disputed third YouTube channel whose link to the original creator is unestablished."
                .to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transforms::encode_bt601_two_channel_byte;

    #[test]
    fn decodes_planted_gettysburg_with_period_6_duplicates_and_rejects_swapped() -> Result<()> {
        let sample = "Four score and seven years ago, our fathers brought forth\r\nupon this continent a new nation:  conceived in liberty, and\r\ndedicated to the proposition that all men are created equal.\r\n";
        let mut frames = Vec::new();
        for (i, &byte) in sample.as_bytes().iter().enumerate() {
            let (r, b) = encode_bt601_two_channel_byte(byte, Bt601ChannelOrder::RedHighBlueLow);
            let rgb = [r, ((i * 53) % 256) as u8, b];
            frames.push(rgb);
            if frames.len() % EXPECTED_PERIOD == EXPECTED_PERIOD - 1 {
                frames.push(rgb);
            }
        }
        let report = decode(&frames)?;
        assert!(report.passed(), "expected planted DIFF to pass: {report:?}");
        assert_eq!(report.anchor_hits, ANCHORS.len());
        assert!(report.printable_share > 0.99);
        assert!(report.swapped_order_printable_share < 0.65);

        let wrong: Vec<[u8; 3]> = sample
            .as_bytes()
            .iter()
            .enumerate()
            .map(|(i, &byte)| {
                let (r, b) = encode_bt601_two_channel_byte(byte, Bt601ChannelOrder::BlueHighRedLow);
                [r, ((i * 29) % 256) as u8, b]
            })
            .collect();
        let bad = decode(&wrong)?;
        assert!(!bad.passed(), "swapped-channel video must fail: {bad:?}");
        Ok(())
    }
}
