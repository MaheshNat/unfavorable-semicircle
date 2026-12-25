use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use ufsc::error::{io_error, Result, UfscError};
use ufsc::LOCK_RATE;

const STREAM_CHUNK: usize = 65_536;

#[derive(Clone, Copy)]
pub enum Channel {
    Right,
    Mono,
}

pub struct Stereo {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

fn ffmpeg_threads() -> usize {
    if rayon::current_thread_index().is_some() {
        1
    } else {
        rayon::current_num_threads().max(1)
    }
}

fn ffmpeg(path: &Path, start: usize, threads: usize) -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin"]);
    cmd.arg("-threads").arg(threads.to_string());
    if start > 0 {
        cmd.arg("-ss").arg(start.to_string());
    }
    cmd.arg("-i").arg(path);
    cmd
}

fn stream_frames(
    path: &Path,
    cmd: &mut Command,
    frame_size: usize,
    mut on_chunk: impl FnMut(&[u8]),
) -> Result<()> {
    let mut child = cmd
        .arg("pipe:1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(io_error(path))?;
    let mut stdout = child.stdout.take().ok_or_else(|| UfscError::MediaDecode {
        path: path.to_owned(),
        detail: "missing ffmpeg stdout".into(),
    })?;
    let mut stderr = child.stderr.take().ok_or_else(|| UfscError::MediaDecode {
        path: path.to_owned(),
        detail: "missing ffmpeg stderr".into(),
    })?;
    let mut err_buf = Vec::new();
    let read_result = std::thread::scope(|scope| {
        let err_handle = scope.spawn(|| {
            let _ = stderr.read_to_end(&mut err_buf);
        });
        let mut buf = vec![0u8; STREAM_CHUNK];
        let mut carry = 0usize;
        let mut total = 0usize;
        let res: std::io::Result<()> = loop {
            let n = match stdout.read(&mut buf[carry..]) {
                Ok(0) => break Ok(()),
                Ok(n) => n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => break Err(e),
            };
            let valid = carry + n;
            total += n;
            let whole = if frame_size <= buf.len() {
                (valid / frame_size) * frame_size
            } else {
                valid
            };
            if whole > 0 {
                on_chunk(&buf[..whole]);
            }
            carry = valid - whole;
            if carry > 0 {
                buf.copy_within(whole..valid, 0);
            }
        };
        let _ = err_handle.join();
        res.map(|()| (total, carry))
    });
    let status = child.wait().map_err(io_error(path))?;
    let (total, carry) = read_result.map_err(io_error(path))?;
    if !status.success() {
        return Err(UfscError::MediaDecode {
            path: path.to_owned(),
            detail: String::from_utf8_lossy(&err_buf).trim().into(),
        });
    }
    if total % frame_size != 0 || (frame_size <= STREAM_CHUNK && carry != 0) {
        return Err(UfscError::MediaDecode {
            path: path.to_owned(),
            detail: "incomplete frame from ffmpeg".into(),
        });
    }
    Ok(())
}

pub fn channel(path: &Path, channel: Channel, rate: u32) -> Result<Vec<f64>> {
    let pan = match channel {
        Channel::Right => "pan=mono|c0=c1",
        Channel::Mono => "pan=mono|c0=0.5*c0+0.5*c1",
    };
    let mut cmd = ffmpeg(path, 0, ffmpeg_threads());
    cmd.args([
        "-vn",
        "-af",
        pan,
        "-ar",
        &rate.to_string(),
        "-ac",
        "1",
        "-f",
        "f32le",
    ]);
    let mut out = Vec::new();
    stream_frames(path, &mut cmd, 4, |chunk| {
        out.extend(
            chunk
                .chunks_exact(4)
                .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
        );
    })?;
    Ok(out)
}

/// Mixes to mono in single precision, for recordings that last for hours.
pub fn mono(path: &Path, rate: u32) -> Result<Vec<f32>> {
    let mut cmd = ffmpeg(path, 0, ffmpeg_threads());
    cmd.args(["-vn", "-ar", &rate.to_string(), "-ac", "1", "-f", "f32le"]);
    let mut out = Vec::new();
    stream_frames(path, &mut cmd, 4, |chunk| {
        out.extend(
            chunk
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
        );
    })?;
    Ok(out)
}

pub fn stereo(path: &Path, rate: u32) -> Result<Stereo> {
    stereo_segment(path, rate, 0, None, ffmpeg_threads())
}

fn stereo_segment(
    path: &Path,
    rate: u32,
    start: usize,
    duration: Option<usize>,
    threads: usize,
) -> Result<Stereo> {
    let mut cmd = ffmpeg(path, start, threads);
    if let Some(seconds) = duration {
        cmd.arg("-t").arg(seconds.to_string());
    }
    cmd.args(["-vn", "-ar", &rate.to_string(), "-ac", "2", "-f", "f32le"]);
    let mut left = Vec::new();
    let mut right = Vec::new();
    stream_frames(path, &mut cmd, 8, |chunk| {
        for b in chunk.chunks_exact(8) {
            left.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            right.push(f32::from_le_bytes([b[4], b[5], b[6], b[7]]));
        }
    })?;
    Ok(Stereo { left, right })
}

// One mean color per frame. These recordings show a picture or a file one
// cell at a time, so each frame holds a single value.
pub fn colors(path: &Path) -> Result<Vec<[u8; 3]>> {
    frame_colors(path, "passthrough", "scale=1:1:flags=area,format=rgb24")
}

// Same as `colors`, forcing BT.601 studio-range YUV->RGB conversion (for streams
// tagged BT.709 in container metadata that were actually encoded in BT.601).
pub fn colors_bt601(path: &Path) -> Result<Vec<[u8; 3]>> {
    frame_colors(
        path,
        "passthrough",
        "scale=1:1:flags=area:in_color_matrix=bt601:in_range=tv,format=rgb24",
    )
}

// Some encodes drop repeated frames and leave a hole in the timestamps.
// Fill the holes so every cell keeps its place.
pub fn steady_colors(path: &Path) -> Result<Vec<[u8; 3]>> {
    frame_colors(path, "cfr", "scale=1:1:flags=area,format=rgb24")
}

// Place each decoded frame at its rounded `pts_time * fps` slot, leaving
// `None` where the encode dropped a frame instead of fabricating a fill.
pub fn placed_colors(path: &Path, fps: f64) -> Result<Vec<Option<[u8; 3]>>> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .map_err(io_error(path))?;
    if !output.status.success() {
        return Err(UfscError::MediaDecode {
            path: path.to_owned(),
            detail: String::from_utf8_lossy(&output.stderr).trim().into(),
        });
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut slots: Vec<usize> = text
        .lines()
        .filter_map(|line| line.trim_end_matches(',').parse::<f64>().ok())
        .map(|t| (t * fps).round().max(0.0) as usize)
        .collect();
    slots.sort_unstable();
    let frames = colors(path)?;
    if slots.len() != frames.len() {
        return Err(UfscError::InvalidFormat(format!(
            "{} timestamps for {} frames",
            slots.len(),
            frames.len()
        )));
    }
    let mut placed = vec![None; slots.last().map_or(0, |last| last + 1)];
    for (slot, color) in slots.into_iter().zip(frames) {
        placed[slot] = Some(color);
    }
    Ok(placed)
}

fn frame_colors(path: &Path, timing: &str, vf: &str) -> Result<Vec<[u8; 3]>> {
    let mut cmd = ffmpeg(path, 0, ffmpeg_threads());
    cmd.args(["-an", "-fps_mode", timing, "-vf", vf, "-f", "rawvideo"]);
    let mut out = Vec::new();
    stream_frames(path, &mut cmd, 3, |chunk| {
        out.extend(chunk.chunks_exact(3).map(|c| [c[0], c[1], c[2]]));
    })?;
    Ok(out)
}

pub struct GrayFrames {
    pub size: (usize, usize),
    pub pixels: Vec<u8>,
}

fn video_size(path: &Path) -> Result<(usize, usize)> {
    let output = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=width,height", "-of", "csv=p=0"])
        .arg(path)
        .output()
        .map_err(io_error(path))?;
    if !output.status.success() {
        return Err(UfscError::MediaDecode {
            path: path.to_owned(),
            detail: String::from_utf8_lossy(&output.stderr).trim().into(),
        });
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.trim()
        .split_once(',')
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
        .ok_or_else(|| UfscError::MediaDecode {
            path: path.to_owned(),
            detail: "no video size from ffprobe".into(),
        })
}

/// Stream native 50 × 50 YUV420 frames. A wrong geometry would quietly
/// shift every subsequent frame boundary in the raw pipe.
pub fn yuv50(path: &Path, limit: Option<usize>, visit: impl FnMut(&[u8; 3750])) -> Result<()> {
    sample_yuv50(path, 0, limit, None, visit)
}

/// Expand missing presentation slots at 30 Hz before grouping corners.
pub fn display_yuv50(path: &Path, limit: usize, visit: impl FnMut(&[u8; 3750])) -> Result<()> {
    sample_yuv50(path, 0, Some(limit), Some("fps=30"), visit)
}

/// Accurate input seek before decoding an interval of a constant-rate recording.
pub fn yuv50_from(
    path: &Path,
    start_seconds: usize,
    limit: Option<usize>,
    visit: impl FnMut(&[u8; 3750]),
) -> Result<()> {
    sample_yuv50(path, start_seconds, limit, None, visit)
}

fn sample_yuv50(
    path: &Path,
    start_seconds: usize,
    limit: Option<usize>,
    filter: Option<&str>,
    mut visit: impl FnMut(&[u8; 3750]),
) -> Result<()> {
    if video_size(path)? != (50, 50) {
        return Err(UfscError::InvalidFormat("expected 50 x 50 video".into()));
    }
    let mut cmd = ffmpeg(path, start_seconds, ffmpeg_threads());
    if let Some(vf) = filter {
        cmd.args(["-filter_threads", "1", "-vf", vf]);
    }
    if let Some(count) = limit {
        cmd.arg("-frames:v").arg(count.to_string());
    }
    cmd.args([
        "-map",
        "0:v:0",
        "-an",
        "-fps_mode",
        "passthrough",
        "-pix_fmt",
        "yuv420p",
        "-threads:v",
        "1",
        "-f",
        "rawvideo",
    ]);
    stream_frames(path, &mut cmd, 3750, |chunk| {
        for frame in chunk.chunks_exact(3750) {
            if let Ok(frame) = frame.try_into() {
                visit(frame);
            }
        }
    })
}

// Every frame at full size, one byte per pixel.
pub fn gray_frames(path: &Path) -> Result<GrayFrames> {
    let size = video_size(path)?;
    let mut cmd = ffmpeg(path, 0, ffmpeg_threads());
    cmd.args(["-an", "-fps_mode", "passthrough", "-pix_fmt", "gray"]);
    cmd.args(["-f", "rawvideo"]);
    let mut pixels = Vec::new();
    stream_frames(path, &mut cmd, size.0 * size.1, |chunk| {
        pixels.extend_from_slice(chunk);
    })?;
    Ok(GrayFrames { size, pixels })
}

/// Decodes LOCK's stereo Opus stream in a single sample-exact pass.
/// Chunked `-ss` seeking on Opus introduces packet-boundary jumps (-48 / +960 samples).
pub fn lock_audio(path: &Path) -> Result<Stereo> {
    stereo(path, LOCK_RATE)
}
