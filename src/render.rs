//! Pure-Rust visual and audio proof renderers (PNG, 3-view orthographic PLY projection, PCM-16 WAV).

use crate::error::{Result, UfscError};
use crate::families::harvest_art::{is_duplicate_col, DEDUP_WIDTH, RAW_WIDTH};
use crate::signal::sample_linear;
use crate::transforms::RgbPoint;
use std::io::Write;

const ORTHO_BG: [u8; 3] = [0x12, 0x12, 0x14];
const ORTHO_DIVIDER: [u8; 3] = [0x26, 0x26, 0x2B];
const HARVEST_BAND_START_ROW: usize = 630;
/// Exclusive end row: stops before row 699, which is an inverted mirror of row 0.
const HARVEST_BAND_END_ROW: usize = 699;
const SN_BARS: usize = 50;

/// Encode an 8-bit RGB image buffer as PNG.
pub fn write_png_rgb(width: u32, height: u32, rgb: &[u8], out: impl Write) -> Result<()> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| UfscError::InvalidFormat("image dimensions overflow".into()))?;
    if width == 0 || height == 0 || rgb.len() != expected {
        return Err(UfscError::InvalidFormat(format!(
            "invalid RGB PNG buffer: {width}x{height} expects {expected} bytes, got {}",
            rgb.len()
        )));
    }
    let mut encoder = png::Encoder::new(out, width, height);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|err| UfscError::InvalidFormat(format!("png header: {err}")))?;
    writer
        .write_image_data(rgb)
        .map_err(|err| UfscError::InvalidFormat(format!("png data: {err}")))?;
    Ok(())
}

/// Encode an 8-bit grayscale image buffer as PNG.
pub fn write_png_gray(width: u32, height: u32, gray: &[u8], out: impl Write) -> Result<()> {
    let expected = usize::try_from(width)
        .ok()
        .and_then(|w| usize::try_from(height).ok().and_then(|h| w.checked_mul(h)))
        .ok_or_else(|| UfscError::InvalidFormat("image dimensions overflow".into()))?;
    if width == 0 || height == 0 || gray.len() != expected {
        return Err(UfscError::InvalidFormat(format!(
            "invalid grayscale PNG buffer: {width}x{height} expects {expected} bytes, got {}",
            gray.len()
        )));
    }
    let mut encoder = png::Encoder::new(out, width, height);
    encoder.set_color(png::ColorType::Grayscale);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .map_err(|err| UfscError::InvalidFormat(format!("png header: {err}")))?;
    writer
        .write_image_data(gray)
        .map_err(|err| UfscError::InvalidFormat(format!("png data: {err}")))?;
    Ok(())
}

/// Write a standard PCM-16 little-endian RIFF/WAVE file, clamping samples to `[-1.0, 1.0]`.
pub fn write_wav_pcm16(
    sample_rate: u32,
    channels: u16,
    interleaved_f32: &[f32],
    mut out: impl Write,
) -> Result<()> {
    if sample_rate == 0 || channels == 0 || interleaved_f32.len() % usize::from(channels) != 0 {
        return Err(UfscError::InvalidFormat(format!(
            "invalid WAV parameters: rate={sample_rate}, channels={channels}, samples={}",
            interleaved_f32.len()
        )));
    }
    let data_bytes = u32::try_from(interleaved_f32.len().saturating_mul(2))
        .map_err(|_| UfscError::InvalidFormat("WAV exceeds 4 GiB RIFF limit".into()))?;
    let riff_size = 36u32
        .checked_add(data_bytes)
        .ok_or_else(|| UfscError::InvalidFormat("WAV exceeds 4 GiB RIFF limit".into()))?;
    let block_align = channels.saturating_mul(2);
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| UfscError::InvalidFormat("WAV byte rate overflow".into()))?;
    let map_io = |err: std::io::Error| UfscError::InvalidFormat(format!("wav write: {err}"));

    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes());
    header[22..24].copy_from_slice(&channels.to_le_bytes());
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&block_align.to_le_bytes());
    header[34..36].copy_from_slice(&16u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    out.write_all(&header).map_err(map_io)?;

    let mut chunk = [0u8; 4096];
    for samples in interleaved_f32.chunks(chunk.len() / 2) {
        let mut cursor = 0usize;
        for &s in samples {
            let clamped = if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let pcm = (clamped * 32_767.0).round() as i16;
            chunk[cursor..cursor + 2].copy_from_slice(&pcm.to_le_bytes());
            cursor += 2;
        }
        out.write_all(&chunk[..cursor]).map_err(map_io)?;
    }
    Ok(())
}

/// Project a 3D RGB point cloud onto a 3-panel orthographic strip (`XY` front, `XZ` top, `YZ` side)
/// with Z-buffered depth shading over a dark charcoal `#121214` ground.
pub fn project_points_ortho(points: &[RgbPoint], panel_size: u32) -> (u32, u32, Vec<u8>) {
    let side = panel_size as usize;
    let Some(total_w) = side.checked_mul(3) else {
        return (0, 0, Vec::new());
    };
    let total_h = side;
    let Some(pixels) = total_w.checked_mul(total_h) else {
        return (0, 0, Vec::new());
    };
    let Some(rgb_bytes) = pixels.checked_mul(3) else {
        return (0, 0, Vec::new());
    };
    if side == 0 || rgb_bytes > 256 * 1024 * 1024 {
        return (0, 0, Vec::new());
    }
    let mut rgb = Vec::with_capacity(rgb_bytes);
    for _ in 0..pixels {
        rgb.extend_from_slice(&ORTHO_BG);
    }
    for y in 0..total_h {
        for divider_x in [side, side * 2] {
            let idx = (y * total_w + divider_x) * 3;
            rgb[idx..idx + 3].copy_from_slice(&ORTHO_DIVIDER);
        }
    }

    let mut min_v = [f32::INFINITY; 3];
    let mut max_v = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for p in points {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            continue;
        }
        any = true;
        min_v[0] = min_v[0].min(p.x);
        min_v[1] = min_v[1].min(p.y);
        min_v[2] = min_v[2].min(p.z);
        max_v[0] = max_v[0].max(p.x);
        max_v[1] = max_v[1].max(p.y);
        max_v[2] = max_v[2].max(p.z);
    }
    if !any {
        return (total_w as u32, total_h as u32, rgb);
    }

    let center = [
        0.5 * (min_v[0] + max_v[0]),
        0.5 * (min_v[1] + max_v[1]),
        0.5 * (min_v[2] + max_v[2]),
    ];
    let spans = [
        max_v[0] - min_v[0],
        max_v[1] - min_v[1],
        max_v[2] - min_v[2],
    ];
    let max_span = spans[0].max(spans[1]).max(spans[2]);
    let pad = if side >= 16 { (side / 25).max(1) } else { 0 };
    let usable = side.saturating_sub(2 * pad).saturating_sub(1) as f32;
    let map_axis = |v: f32, c: f32| -> f32 {
        if max_span <= 1e-6 {
            0.5
        } else {
            ((v - c) / max_span + 0.5).clamp(0.0, 1.0)
        }
    };
    let map_depth = |v: f32, lo: f32, span: f32| -> f32 {
        if span <= 1e-6 {
            1.0
        } else {
            ((v - lo) / span).clamp(0.0, 1.0)
        }
    };

    let splat = if side >= 256 && max_span > 1.0 {
        ((usable / max_span).ceil() as usize).clamp(1, 2)
    } else {
        1
    };
    let mut zbuf = vec![f32::NEG_INFINITY; total_w * total_h];
    for p in points {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            continue;
        }
        let nx = map_axis(p.x, center[0]);
        let ny = map_axis(p.y, center[1]);
        let nz = map_axis(p.z, center[2]);
        let dx = map_depth(p.x, min_v[0], spans[0]);
        let dy = map_depth(p.y, min_v[1], spans[1]);
        let dz = map_depth(p.z, min_v[2], spans[2]);

        let views = [
            (0usize, nx, ny, dz), // XY front
            (1usize, nx, nz, dy), // XZ top
            (2usize, ny, nz, dx), // YZ side
        ];
        for (panel, u, v, depth) in views {
            let x0 = panel * side + pad + (u * usable).round() as usize;
            let y0 = pad + ((1.0 - v) * usable).round() as usize;
            let panel_end = (panel + 1) * side;
            let shade = 0.55 + 0.45 * depth;
            let lift = |c: u8| -> u8 {
                if c == 0 {
                    0
                } else {
                    ((f32::from(c) / 255.0).powf(0.80) * 255.0 * shade)
                        .round()
                        .clamp(0.0, 255.0) as u8
                }
            };
            let cr = lift(p.r);
            let cg = lift(p.g);
            let cb = lift(p.b);
            for oy in 0..splat {
                let py = y0 + oy;
                if py >= total_h {
                    continue;
                }
                for ox in 0..splat {
                    let px = x0 + ox;
                    if px >= panel_end {
                        continue;
                    }
                    let flat = py * total_w + px;
                    if depth >= zbuf[flat] {
                        zbuf[flat] = depth;
                        let idx = flat * 3;
                        rgb[idx] = cr;
                        rgb[idx + 1] = cg;
                        rgb[idx + 2] = cb;
                    }
                }
            }
        }
    }

    (total_w as u32, total_h as u32, rgb)
}

/// Fold 1-pixel-per-frame mean RGBs into a `width x height` RGB image buffer.
pub fn composite_raster_rgb(frames: &[[u8; 3]], width: usize) -> (u32, u32, Vec<u8>) {
    if width == 0 || frames.len() < width {
        return (0, 0, Vec::new());
    }
    let height = frames.len() / width;
    let count = width * height;
    let mut rgb = Vec::with_capacity(count * 3);
    for &[r, g, b] in &frames[..count] {
        rgb.push(r);
        rgb.push(g);
        rgb.push(b);
    }
    (width as u32, height as u32, rgb)
}

/// Remove HARVEST's 50 duplicate `x % 15 == 8` columns from each `750`-wide row
/// to produce the conformal `700`-wide square RGB image.
pub fn harvest_square_700(frames: &[[u8; 3]]) -> (u32, u32, Vec<u8>) {
    let rows = frames.len() / RAW_WIDTH;
    if rows == 0 {
        return (0, 0, Vec::new());
    }
    let mut rgb = Vec::with_capacity(DEDUP_WIDTH * rows * 3);
    for row in frames.chunks_exact(RAW_WIDTH).take(rows) {
        for (x, &[r, g, b]) in row.iter().enumerate() {
            if !is_duplicate_col(x) {
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
        }
    }
    (DEDUP_WIDTH as u32, rows as u32, rgb)
}

/// Extract HARVEST's bottom 3D band (`rows 630..699` of the conformal `700x700` grid,
/// excluding mirrored row `699`) as an RGB-space point cloud (`(x, y, z) = (R, G, B)`).
pub fn harvest_band_points(frames: &[[u8; 3]]) -> Vec<RgbPoint> {
    let (w, h, rgb) = harvest_square_700(frames);
    let width = w as usize;
    let height = h as usize;
    let start_row = HARVEST_BAND_START_ROW.min(height);
    let end_row = HARVEST_BAND_END_ROW.min(height);
    if width == 0 || start_row >= end_row {
        return Vec::new();
    }
    let mut points = Vec::with_capacity((end_row - start_row) * width);
    for row in start_row..end_row {
        for col in 0..width {
            let idx = (row * width + col) * 3;
            let (r, g, b) = (rgb[idx], rgb[idx + 1], rgb[idx + 2]);
            points.push(RgbPoint {
                x: f32::from(r),
                y: f32::from(g),
                z: f32::from(b),
                r,
                g,
                b,
            });
        }
    }
    points
}

/// Split an RGB image into its 4 `(y % 2, x % 2)` sublattices:
/// `[sub00, sub01, sub10, sub11]`.
pub fn golden_sublattices(rgb: &[u8], width: usize, height: usize) -> [(u32, u32, Vec<u8>); 4] {
    if width == 0 || height == 0 || rgb.len() < width.saturating_mul(height).saturating_mul(3) {
        return std::array::from_fn(|_| (0, 0, Vec::new()));
    }
    let offsets = [(0usize, 0usize), (0, 1), (1, 0), (1, 1)];
    offsets.map(|(dy, dx)| {
        let sub_w = width.saturating_sub(dx).div_ceil(2);
        let sub_h = height.saturating_sub(dy).div_ceil(2);
        let mut out = Vec::with_capacity(sub_w * sub_h * 3);
        for y in (dy..height).step_by(2) {
            for x in (dx..width).step_by(2) {
                let idx = (y * width + x) * 3;
                out.extend_from_slice(&rgb[idx..idx + 3]);
            }
        }
        (sub_w as u32, sub_h as u32, out)
    })
}

/// Extract 50 vertical white-bar heights (`0..=255`) from a single grayscale video frame.
pub fn extract_sn_bar_heights(gray: &[u8], frame_w: usize, frame_h: usize) -> [u8; SN_BARS] {
    let mut out = [0u8; SN_BARS];
    let Some(frame_pixels) = frame_w.checked_mul(frame_h) else {
        return out;
    };
    if frame_w < SN_BARS || frame_h == 0 || gray.len() < frame_pixels {
        return out;
    }
    for (k, slot) in out.iter_mut().enumerate() {
        let x0 = k * frame_w / SN_BARS;
        let x1 = ((k + 1) * frame_w / SN_BARS).max(x0 + 1);
        let cols = (x1 - x0) as u32;
        let mut lit_rows = 0usize;
        for y in 0..frame_h {
            let row = &gray[y * frame_w + x0..y * frame_w + x1];
            let sum: u32 = row.iter().map(|&v| u32::from(v)).sum();
            if sum >= cols * 128 {
                lit_rows += 1;
            }
        }
        *slot = ((lit_rows * 255 + frame_h / 2) / frame_h).min(255) as u8;
    }
    out
}

/// Invert Stabilitory Newing's `bar[k] = min(u[k/2..k])` relation to estimate
/// channels `U[2]` (R), `U[7]` (G), and `U[18]` (B) per frame and fold at `width`.
pub fn sn_min_law_invert(bar_heights: &[[u8; SN_BARS]], width: usize) -> (u32, u32, Vec<u8>) {
    let estimate = |bars: &[u8; SN_BARS], m: usize| -> u8 {
        let lo = (m + 1).min(SN_BARS);
        let hi = (2 * m + 1).min(SN_BARS - 1);
        bars[lo..=hi].iter().copied().max().unwrap_or(0)
    };
    let pixels: Vec<[u8; 3]> = bar_heights
        .iter()
        .map(|bars| [estimate(bars, 2), estimate(bars, 7), estimate(bars, 18)])
        .collect();
    composite_raster_rgb(&pixels, width)
}

/// Resample a mono signal at playback multiplier `speed` via linear interpolation,
/// optionally inverting sample polarity.
pub fn resample_linear_speed(samples: &[f32], speed: f64, invert: bool) -> Vec<f32> {
    if samples.is_empty() || !speed.is_finite() || speed <= 0.0 {
        return Vec::new();
    }
    let out_len = (((samples.len() - 1) as f64) / speed).floor() as usize + 1;
    let sign = if invert { -1.0f32 } else { 1.0f32 };
    (0..out_len)
        .map(|i| sign * (sample_linear(samples, i as f64 * speed) as f32))
        .collect()
}

/// Cancel a panned/bleeding reference track `left` from `right`: `right[i] - k * left[i]`.
pub fn pan_null(left: &[f32], right: &[f32], k: f32) -> Vec<f32> {
    left.iter().zip(right).map(|(&l, &r)| r - k * l).collect()
}

/// Least-squares optimal scale `k` minimizing `||target - k * carrier||^2`.
pub fn optimal_cancellation_scale(carrier: &[f32], target: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&c, &t) in carrier.iter().zip(target) {
        let cf = f64::from(c);
        let tf = f64::from(t);
        num += cf * tf;
        den += cf * cf;
    }
    if den <= 1e-18 {
        0.0
    } else {
        (num / den) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_rgb_and_gray_write_valid_headers_and_dimensions() {
        let mut rgb_out = Vec::new();
        let rgb = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        write_png_rgb(2, 2, &rgb, &mut rgb_out).unwrap();
        assert_eq!(&rgb_out[0..8], b"\x89PNG\r\n\x1a\n");
        let decoder = png::Decoder::new(rgb_out.as_slice());
        let mut reader = decoder.read_info().unwrap();
        assert_eq!(reader.info().width, 2);
        assert_eq!(reader.info().height, 2);
        assert_eq!(reader.info().color_type, png::ColorType::Rgb);
        let mut decoded = vec![0u8; reader.output_buffer_size()];
        let info = reader.next_frame(&mut decoded).unwrap();
        assert_eq!(&decoded[..info.buffer_size()], rgb.as_slice());

        let mut gray_out = Vec::new();
        let gray = vec![0, 64, 128, 255, 32, 96];
        write_png_gray(3, 2, &gray, &mut gray_out).unwrap();
        assert_eq!(&gray_out[0..8], b"\x89PNG\r\n\x1a\n");
        let mut greader = png::Decoder::new(gray_out.as_slice()).read_info().unwrap();
        assert_eq!(greader.info().width, 3);
        assert_eq!(greader.info().height, 2);
        assert_eq!(greader.info().color_type, png::ColorType::Grayscale);
        let mut gdecoded = vec![0u8; greader.output_buffer_size()];
        let ginfo = greader.next_frame(&mut gdecoded).unwrap();
        assert_eq!(&gdecoded[..ginfo.buffer_size()], gray.as_slice());

        assert!(write_png_rgb(2, 2, &[0u8; 3], Vec::new()).is_err());
        assert!(write_png_gray(0, 2, &[], Vec::new()).is_err());
    }

    #[test]
    fn wav_pcm16_round_trips_header_and_clamped_samples() {
        let samples = [-1.5f32, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, f32::NAN];
        let mut wav = Vec::new();
        write_wav_pcm16(44_100, 1, &samples, &mut wav).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            44_100
        );
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1);
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize,
            samples.len() * 2
        );
        let decoded: Vec<i16> = wav[44..]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        assert_eq!(decoded[0], -32_767);
        assert_eq!(decoded[1], -32_767);
        assert_eq!(decoded[2], -16_384);
        assert_eq!(decoded[3], 0);
        assert_eq!(decoded[4], 16_384);
        assert_eq!(decoded[5], 32_767);
        assert_eq!(decoded[6], 32_767);
        assert_eq!(decoded[7], 0);
    }

    #[test]
    fn ortho_projection_obeys_z_buffer_and_paints_all_three_panels() {
        // Two points at identical (x, y) with different z: frontmost (red, z=100) must beat back (blue, z=0).
        let points = [
            RgbPoint {
                x: 50.0,
                y: 50.0,
                z: 0.0,
                r: 0,
                g: 0,
                b: 255,
            },
            RgbPoint {
                x: 50.0,
                y: 50.0,
                z: 100.0,
                r: 255,
                g: 0,
                b: 0,
            },
            RgbPoint {
                x: 0.0,
                y: 0.0,
                z: 0.0,
                r: 0,
                g: 255,
                b: 0,
            },
            RgbPoint {
                x: 100.0,
                y: 100.0,
                z: 100.0,
                r: 0,
                g: 255,
                b: 0,
            },
        ];
        let panel = 32u32;
        let (w, h, rgb) = project_points_ortho(&points, panel);
        assert_eq!((w, h), (panel * 3, panel));
        assert_eq!(rgb.len(), (w * h * 3) as usize);

        // In XY panel (panel 0), center pixel corresponds to (50, 50) where red (z=100) is in front of blue (z=0).
        let mut red_xy_hits = 0usize;
        let mut blue_xy_hits = 0usize;
        for y in 0..panel as usize {
            for x in 0..panel as usize {
                let idx = (y * w as usize + x) * 3;
                if rgb[idx] > 200 && rgb[idx + 2] < 30 {
                    red_xy_hits += 1;
                }
                if rgb[idx + 2] > 100 && rgb[idx] < 30 {
                    blue_xy_hits += 1;
                }
            }
        }
        assert!(
            red_xy_hits >= 1,
            "front red point should appear in XY panel"
        );
        assert_eq!(
            blue_xy_hits, 0,
            "back blue point must be occluded in XY panel"
        );

        // All 3 panels must have non-background painted pixels.
        for p in 0..3 {
            let painted = (0..panel as usize)
                .flat_map(|y| {
                    (p * panel as usize + 1..(p + 1) * panel as usize).map(move |x| (x, y))
                })
                .filter(|&(x, y)| {
                    let idx = (y * w as usize + x) * 3;
                    let px = [rgb[idx], rgb[idx + 1], rgb[idx + 2]];
                    px != ORTHO_BG && px != ORTHO_DIVIDER
                })
                .count();
            assert!(painted >= 2, "panel {p} should contain projected points");
        }
    }

    #[test]
    fn harvest_square_deduplicates_750_to_700_and_extracts_rgb_band() {
        let rows = 700usize;
        let mut frames = vec![[0u8; 3]; RAW_WIDTH * rows];
        for r in 0..rows {
            for c in 0..RAW_WIDTH {
                let val = if is_duplicate_col(c) {
                    255
                } else if r == 699 {
                    // Sentinel in mirrored row 699 that must be excluded from the 3D band.
                    254
                } else {
                    (c % 200) as u8
                };
                frames[r * RAW_WIDTH + c] = [val, (r % 256) as u8, 40];
            }
        }
        let (w, h, rgb) = harvest_square_700(&frames);
        assert_eq!((w, h), (700, 700));
        assert_eq!(rgb.len(), 700 * 700 * 3);
        // Every duplicate sentinel (r == 255) must have been stripped.
        assert!(rgb.chunks_exact(3).all(|px| px[0] != 255));

        let pts = harvest_band_points(&frames);
        // Rows 630..699 (69 rows x 700 cols = 48,300 points); row 699 excluded.
        assert_eq!(pts.len(), 69 * 700);
        assert!(pts.iter().all(|p| p.r != 254));
        // Coordinates must plot (R, G, B) directly as (X, Y, Z).
        let first = &pts[0];
        assert!((first.x - f32::from(first.r)).abs() < 1e-6);
        assert!((first.y - f32::from(first.g)).abs() < 1e-6);
        assert!((first.z - f32::from(first.b)).abs() < 1e-6);
        assert_eq!(first.g, (630 % 256) as u8);
        assert_eq!(pts[pts.len() - 1].g, (698 % 256) as u8);
    }

    #[test]
    fn golden_sublattices_partition_odd_square_grid() {
        let (w, h) = (7usize, 7usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = (y % 2) as u8;
                rgb[idx + 1] = (x % 2) as u8;
                rgb[idx + 2] = (y * 10 + x) as u8;
            }
        }
        let subs = golden_sublattices(&rgb, w, h);
        assert_eq!((subs[0].0, subs[0].1), (4, 4));
        assert_eq!((subs[1].0, subs[1].1), (3, 4));
        assert_eq!((subs[2].0, subs[2].1), (4, 3));
        assert_eq!((subs[3].0, subs[3].1), (3, 3));
        let expected_tags = [(0u8, 0u8), (0, 1), (1, 0), (1, 1)];
        for (sub, (ey, ex)) in subs.iter().zip(expected_tags) {
            assert!(sub.2.chunks_exact(3).all(|px| px[0] == ey && px[1] == ex));
        }
    }

    #[test]
    fn sn_min_law_invert_recovers_channels_and_bar_extractor_reads_heights() {
        // Plant u where U[2]=40, U[7]=90, U[18]=150 and all other u[j]=250 so each is a window minimum.
        let mut u = [250u8; SN_BARS];
        u[2] = 40;
        u[7] = 90;
        u[18] = 150;
        let mut bars = [0u8; SN_BARS];
        bars[0] = u[0];
        for k in 1..SN_BARS {
            bars[k] = u[k / 2..k].iter().copied().min().unwrap();
        }
        let (w, h, rgb) = sn_min_law_invert(&[bars, bars], 2);
        assert_eq!((w, h), (2, 1));
        assert_eq!(&rgb[0..3], &[40, 90, 150]);
        assert_eq!(&rgb[3..6], &[40, 90, 150]);

        // Synthetic 100x100 frame where bar 0 is half lit and bar 49 is fully lit.
        let mut gray = vec![0u8; 100 * 100];
        for y in 50..100 {
            for x in 0..2 {
                gray[y * 100 + x] = 255;
            }
        }
        for y in 0..100 {
            for x in 98..100 {
                gray[y * 100 + x] = 255;
            }
        }
        let heights = extract_sn_bar_heights(&gray, 100, 100);
        assert!((i32::from(heights[0]) - 128).abs() <= 1);
        assert_eq!(heights[49], 255);
        assert_eq!(heights[25], 0);
    }

    #[test]
    fn pan_null_and_resample_speed_cancel_bleed_and_invert() {
        let left: Vec<f32> = (0..100).map(|i| ((i as f32) * 0.13).sin()).collect();
        let voice: Vec<f32> = (0..100).map(|i| 0.25 * ((i as f32) * 0.41).cos()).collect();
        let right: Vec<f32> = left
            .iter()
            .zip(&voice)
            .map(|(&l, &v)| 0.60 * l + v)
            .collect();

        let nulled = pan_null(&left, &right, 0.60);
        for (&got, &want) in nulled.iter().zip(&voice) {
            assert!((got - want).abs() < 1e-6);
        }

        let k_opt = optimal_cancellation_scale(&left, &right);
        assert!((k_opt - 0.60).abs() < 0.05);

        let ramp: Vec<f32> = (0..11).map(|i| i as f32 * 0.1).collect();
        let fast = resample_linear_speed(&ramp, 2.0, true);
        assert_eq!(fast.len(), 6);
        assert!((fast[0] - 0.0).abs() < 1e-6);
        assert!((fast[1] + 0.2).abs() < 1e-6);
        assert!((fast[5] + 1.0).abs() < 1e-6);
    }
}
