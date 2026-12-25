//! Reusable pure-math transforms and detector calibration helpers.

use crate::signal::pearson_r;
use std::f64::consts::{PI, TAU};

pub fn u8_pcm_from_sample(sample: f64) -> f64 {
    (sample + 1.0) * 128.0
}

pub fn is_printable_ascii(b: i32) -> bool {
    (32..=126).contains(&b)
}

pub fn byte_to_printable(b: i32) -> char {
    if is_printable_ascii(b) {
        (b as u8) as char
    } else {
        '?'
    }
}

pub fn is_text_ascii(b: u8) -> bool {
    matches!(b, b'\t' | b'\r' | b'\n' | b' '..=b'~')
}

pub fn sample_from_u8_pcm(byte: u8) -> f64 {
    f64::from(byte) / 128.0 - 1.0
}

pub fn decode_u8_pcm_bytes(samples: &[f64]) -> Vec<u8> {
    samples
        .iter()
        .map(|&s| u8_pcm_from_sample(s).round().clamp(0.0, 255.0) as u8)
        .collect()
}

pub fn polarity_flip(samples: &[f64]) -> Vec<f64> {
    samples.iter().map(|&s| -s).collect()
}

/// Nibble order for BT.601 studio-range 2-channel byte-per-frame codecs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bt601ChannelOrder {
    RedHighBlueLow,
    BlueHighRedLow,
}

pub fn studio_channel_to_nibble(channel: u8) -> u8 {
    ((u16::from(channel) + 8) / 16).min(15) as u8
}

pub fn nibble_to_studio_channel(nibble: u8) -> u8 {
    nibble.min(15) * 16
}

pub fn decode_bt601_two_channel_byte(red: u8, blue: u8, order: Bt601ChannelOrder) -> u8 {
    let r = studio_channel_to_nibble(red);
    let b = studio_channel_to_nibble(blue);
    match order {
        Bt601ChannelOrder::RedHighBlueLow => (r << 4) | b,
        Bt601ChannelOrder::BlueHighRedLow => (b << 4) | r,
    }
}

pub fn encode_bt601_two_channel_byte(byte: u8, order: Bt601ChannelOrder) -> (u8, u8) {
    let hi = byte >> 4;
    let lo = byte & 0x0f;
    match order {
        Bt601ChannelOrder::RedHighBlueLow => {
            (nibble_to_studio_channel(hi), nibble_to_studio_channel(lo))
        }
        Bt601ChannelOrder::BlueHighRedLow => {
            (nibble_to_studio_channel(lo), nibble_to_studio_channel(hi))
        }
    }
}

pub fn decode_bt601_stream(frames: &[[u8; 3]], order: Bt601ChannelOrder) -> Vec<u8> {
    frames
        .iter()
        .map(|&[r, _g, b]| decode_bt601_two_channel_byte(r, b, order))
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarPoint {
    pub radius: f64,
    pub theta_rad: f64,
}

pub fn cartesian_to_polar(x: f64, y: f64, cx: f64, cy: f64) -> PolarPoint {
    let dx = x - cx;
    let dy = y - cy;
    PolarPoint {
        radius: dx.hypot(dy),
        theta_rad: dy.atan2(dx),
    }
}

/// Unwrap angles in radians across `+/- pi` branch cuts.
pub fn unwrap_angles(angles_rad: &[f64]) -> Vec<f64> {
    let Some(&first) = angles_rad.first() else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(angles_rad.len());
    out.push(first);
    let mut offset = 0.0;
    let mut prev = first;
    for &angle in &angles_rad[1..] {
        let mut delta = angle - prev;
        while delta > PI {
            offset -= TAU;
            delta -= TAU;
        }
        while delta < -PI {
            offset += TAU;
            delta += TAU;
        }
        out.push(angle + offset);
        prev = angle;
    }
    out
}

/// Score candidate row strides in `min_stride..=max_stride` via lag-`stride` Pearson
/// autocorrelation between `series[..n - stride]` and `series[stride..]`.
pub fn row_stride_autocorrelation(
    series: &[f64],
    min_stride: usize,
    max_stride: usize,
) -> Vec<(usize, f64)> {
    let start = min_stride.max(1);
    let limit = max_stride.min(series.len().saturating_sub(2));
    if start > limit {
        return Vec::new();
    }
    (start..=limit)
        .map(|stride| {
            let n = series.len() - stride;
            (stride, pearson_r(&series[..n], &series[stride..]))
        })
        .collect()
}

/// Measure wrap-seam discontinuity ratio for a 1D signal folded at `width`:
/// returns `mean_abs_seam_jump / mean_abs_interior_jump`.
///
/// For a true 2D raster folded at its real width, row ends jump discontinuously
/// to the opposite side of the next row (`ratio > 1.0`), whereas a continuous
/// 1D stream wrapped at an arbitrary width stays near `1.0`.
pub fn wrap_seam_ratio(series: &[f64], width: usize) -> Option<f64> {
    if width < 2 || series.len() < width * 2 {
        return None;
    }
    let rows = series.len() / width;
    let mut seam_sum = 0.0;
    let mut seam_n = 0usize;
    let mut interior_sum = 0.0;
    let mut interior_n = 0usize;
    for row in 0..rows {
        let base = row * width;
        for col in 0..(width - 1) {
            interior_sum += (series[base + col + 1] - series[base + col]).abs();
            interior_n += 1;
        }
        if row + 1 < rows {
            seam_sum += (series[(row + 1) * width] - series[base + width - 1]).abs();
            seam_n += 1;
        }
    }
    if seam_n == 0 || interior_n == 0 {
        return None;
    }
    let interior_mean = interior_sum / interior_n as f64;
    if interior_mean <= 1e-18 {
        return None;
    }
    Some((seam_sum / seam_n as f64) / interior_mean)
}

/// Circularly shift a slice left by `offset` elements (for shifted negative controls).
pub fn rotate_left_copy(series: &[f64], offset: usize) -> Vec<f64> {
    if series.is_empty() {
        return Vec::new();
    }
    let shift = offset % series.len();
    let mut out = series.to_vec();
    out.rotate_left(shift);
    out
}

/// Summary of planted-positive recall and shifted/reversed control false-positive rate.
#[derive(Clone, Debug, PartialEq)]
pub struct CalibrationSummary {
    pub target_score: f64,
    pub planted_scores: Vec<f64>,
    pub shifted_scores: Vec<f64>,
    pub reversed_score: f64,
    pub planted_recall: f64,
    pub control_fpr: f64,
    pub calibrated: bool,
}

/// Run a detector `score_fn` uniformly on the real target, degraded planted positives,
/// circularly shifted negative controls, and the reversed control, then check whether
/// `planted_recall >= min_recall` and `control_fpr <= max_fpr`.
pub fn calibrate_detector(
    target: &[f64],
    plants: &[Vec<f64>],
    shifts: &[usize],
    threshold: f64,
    min_recall: f64,
    max_fpr: f64,
    score_fn: impl Fn(&[f64]) -> f64,
) -> CalibrationSummary {
    let target_score = score_fn(target);
    let planted_scores: Vec<f64> = plants.iter().map(|p| score_fn(p)).collect();
    let shifted_scores: Vec<f64> = shifts
        .iter()
        .map(|&s| score_fn(&rotate_left_copy(target, s)))
        .collect();
    let mut reversed = target.to_vec();
    reversed.reverse();
    let reversed_score = score_fn(&reversed);

    let planted_hits = planted_scores.iter().filter(|&&s| s >= threshold).count();
    let planted_recall = if planted_scores.is_empty() {
        0.0
    } else {
        planted_hits as f64 / planted_scores.len() as f64
    };

    let total_controls = shifted_scores.len() + 1;
    let control_hits = shifted_scores.iter().filter(|&&s| s >= threshold).count()
        + usize::from(reversed_score >= threshold);
    let control_fpr = control_hits as f64 / total_controls as f64;

    let calibrated =
        !planted_scores.is_empty() && planted_recall >= min_recall && control_fpr <= max_fpr;

    CalibrationSummary {
        target_score,
        planted_scores,
        shifted_scores,
        reversed_score,
        planted_recall,
        control_fpr,
        calibrated,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RgbPoint {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

pub fn rgb_to_points(
    frames: &[[u8; 3]],
    color: impl Fn(usize, [u8; 3]) -> [u8; 3],
) -> Vec<RgbPoint> {
    frames
        .iter()
        .enumerate()
        .map(|(i, &rgb)| {
            let [r, g, b] = color(i, rgb);
            RgbPoint {
                x: f32::from(rgb[0]),
                y: f32::from(rgb[1]),
                z: f32::from(rgb[2]),
                r,
                g,
                b,
            }
        })
        .collect()
}

pub fn write_ply_binary_le(
    points: &[RgbPoint],
    mut out: impl std::io::Write,
) -> std::io::Result<()> {
    write!(
        out,
        "ply\n\
         format binary_little_endian 1.0\n\
         element vertex {}\n\
         property float x\n\
         property float y\n\
         property float z\n\
         property uchar red\n\
         property uchar green\n\
         property uchar blue\n\
         end_header\n",
        points.len()
    )?;
    let mut record = [0u8; 15];
    for p in points {
        record[0..4].copy_from_slice(&p.x.to_le_bytes());
        record[4..8].copy_from_slice(&p.y.to_le_bytes());
        record[8..12].copy_from_slice(&p.z.to_le_bytes());
        record[12] = p.r;
        record[13] = p.g;
        record[14] = p.b;
        out.write_all(&record)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u8_pcm_round_trip_and_polarity_flip_control() {
        let word = b"LIST";
        let samples: Vec<f64> = word.iter().map(|&b| sample_from_u8_pcm(b)).collect();
        assert_eq!(decode_u8_pcm_bytes(&samples), word);

        let flipped = polarity_flip(&samples);
        assert_ne!(decode_u8_pcm_bytes(&flipped), word);
        // Flipping polarity maps byte b -> 256 - b (clamped at 255).
        assert_eq!(decode_u8_pcm_bytes(&flipped), vec![180, 183, 173, 172]);
    }

    #[test]
    fn bt601_two_channel_round_trip_and_wrong_order_control() {
        let msg = b"Four score and seven years ago";
        let frames: Vec<[u8; 3]> = msg
            .iter()
            .enumerate()
            .map(|(i, &byte)| {
                let (r, b) = encode_bt601_two_channel_byte(byte, Bt601ChannelOrder::RedHighBlueLow);
                let g = ((i * 37) % 256) as u8; // arbitrary green carrier
                [r, g, b]
            })
            .collect();

        assert_eq!(
            decode_bt601_stream(&frames, Bt601ChannelOrder::RedHighBlueLow),
            msg
        );
        assert_ne!(
            decode_bt601_stream(&frames, Bt601ChannelOrder::BlueHighRedLow),
            msg
        );
    }

    #[test]
    fn polar_unwrap_recovers_continuous_rotation() {
        let true_angles: Vec<f64> = (0..20).map(|i| i as f64 * 0.65).collect();
        let wrapped: Vec<f64> = true_angles
            .iter()
            .map(|&a| {
                let p = cartesian_to_polar(10.0 + 3.0 * a.cos(), -4.0 + 3.0 * a.sin(), 10.0, -4.0);
                assert!((p.radius - 3.0).abs() < 1e-12);
                p.theta_rad
            })
            .collect();
        let unwrapped = unwrap_angles(&wrapped);
        for (&expected, &got) in true_angles.iter().zip(&unwrapped) {
            assert!((expected - got).abs() < 1e-12);
        }
    }

    #[test]
    fn row_stride_autocorrelation_and_wrap_seam_detect_raster_width() {
        // Construct a smooth horizontal ramp repeated vertically with width 16.
        let width = 16usize;
        let rows = 12usize;
        let mut raster = Vec::with_capacity(width * rows);
        for r in 0..rows {
            for c in 0..width {
                let val = (c as f64) * 10.0 + (r as f64) * 0.5;
                raster.push(val);
            }
        }
        let scores = row_stride_autocorrelation(&raster, 10, 22);
        let best = scores
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        assert_eq!(best.0, width);
        assert!(best.1 > 0.99);

        let seam_true = wrap_seam_ratio(&raster, width).unwrap();
        let seam_wrong = wrap_seam_ratio(&raster, width + 3).unwrap();
        assert!(
            seam_true > 5.0,
            "expected strong seam jump, got {seam_true}"
        );
        assert!(
            seam_true > seam_wrong * 2.0,
            "true width {seam_true} should exceed wrong width {seam_wrong}"
        );
    }

    #[test]
    fn calibration_passes_on_planted_signal_and_fails_on_weak_detector() {
        // Asymmetric template so shifts and reversal drop cleanly.
        let template: Vec<f64> = (0..64)
            .map(|i| {
                let x = i as f64;
                (x * 0.31).sin() + 0.7 * (x * 0.13 + 1.1).cos() + if i < 16 { 1.5 } else { -0.3 }
            })
            .collect();
        let plants: Vec<Vec<f64>> = (0..10)
            .map(|k| {
                template
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v + 0.15 * (((i * 7 + k * 13) % 11) as f64 / 11.0 - 0.5))
                    .collect()
            })
            .collect();
        let shifts = [7, 19, 31, 43];
        let good = calibrate_detector(&template, &plants, &shifts, 0.85, 0.90, 0.05, |xs| {
            pearson_r(xs, &template)
        });
        assert!(good.calibrated);
        assert!((good.planted_recall - 1.0).abs() < 1e-12);
        assert!((good.control_fpr - 0.0).abs() < 1e-12);
        assert!(good.reversed_score < 0.85);

        // A threshold so high that planted positives miss must fail calibration.
        let bad = calibrate_detector(&template, &plants, &shifts, 0.9999, 0.90, 0.05, |xs| {
            pearson_r(xs, &template)
        });
        assert!(!bad.calibrated);
        assert!(bad.planted_recall < 0.90);
    }

    #[test]
    fn rgb_to_ply_binary_le_round_trips_header_and_records() {
        let frames = [[10, 20, 30], [200, 150, 50], [0, 255, 128]];
        let points = rgb_to_points(&frames, |i, rgb| [rgb[0], (i as u8) * 10, rgb[2]]);
        assert_eq!(points.len(), 3);
        let mut buf = Vec::new();
        write_ply_binary_le(&points, &mut buf).unwrap();

        let marker = b"end_header\n";
        let split = buf.windows(marker.len()).position(|w| w == marker).unwrap() + marker.len();
        let header = std::str::from_utf8(&buf[..split]).unwrap();
        assert!(header.starts_with("ply\nformat binary_little_endian 1.0\n"));
        assert!(header.contains("element vertex 3\n"));

        let body = &buf[split..];
        assert_eq!(body.len(), points.len() * 15);
        for (expected, rec) in points.iter().zip(body.chunks_exact(15)) {
            let decoded = RgbPoint {
                x: f32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]),
                y: f32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
                z: f32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
                r: rec[12],
                g: rec[13],
                b: rec[14],
            };
            assert_eq!(decoded, *expected);
        }
    }
}
