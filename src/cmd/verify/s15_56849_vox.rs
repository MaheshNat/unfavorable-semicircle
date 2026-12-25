use super::{Context, Outcome};
use crate::media;
use std::io::Write;
use std::process::{Command, Stdio};
use ufsc::error::{io_error, Result, UfscError};
use ufsc::verify::s15_56849_vox::{self, MODELS};
use ufsc::AUDIO_RATE;

// The matched codec control stays in pipes. Drain stdout and stderr while
// writing stdin: a full pipe in either direction must not stall the decoder.
fn ffmpeg(input: &[u8], args: &[&str]) -> Result<Vec<u8>> {
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-threads", "1"])
        .args(args)
        .arg("pipe:1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(io_error(std::path::Path::new("ffmpeg")))?;
    let mut sink = child
        .stdin
        .take()
        .ok_or_else(|| UfscError::InvalidFormat("no codec input".into()))?;
    let out = std::thread::scope(|s| -> Result<_> {
        let writer = s.spawn(move || sink.write_all(input));
        let result = child
            .wait_with_output()
            .map_err(io_error(std::path::Path::new("ffmpeg")))?;
        let written = writer
            .join()
            .map_err(|_| UfscError::InvalidFormat("codec input failed".into()))?;
        if !result.status.success() {
            return Err(UfscError::InvalidFormat(
                String::from_utf8_lossy(&result.stderr).trim().to_owned(),
            ));
        }
        written.map_err(io_error(std::path::Path::new("ffmpeg")))?;
        Ok(result.stdout)
    })?;
    Ok(out)
}

fn aac96(reference: &[f32]) -> Result<Vec<f32>> {
    let input: Vec<_> = reference.iter().flat_map(|x| x.to_le_bytes()).collect();
    let encoded = ffmpeg(
        &input,
        &[
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            &AUDIO_RATE.to_string(),
            "-i",
            "pipe:0",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-threads",
            "1",
            "-f",
            "adts",
        ],
    )?;
    let decoded = ffmpeg(&encoded, &["-f", "aac", "-i", "pipe:0", "-f", "f32le"])?;
    // Raw ADTS does not signal the encoder's one AAC-LC frame of priming.
    let body = decoded
        .get(4 * 1024..4 * (1024 + reference.len()))
        .ok_or_else(|| UfscError::InvalidFormat("short AAC reference".into()))?;
    Ok(body
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]]))
        .collect())
}

pub fn run(ctx: &Context) -> Result<Outcome> {
    let samples = media::mono(&ctx.recording("s15_56849")?, AUDIO_RATE)?;
    let mut refs = std::array::from_fn(|_| Vec::new());
    for (dest, model) in refs.iter_mut().zip(MODELS) {
        *dest = aac96(&s15_56849_vox::reference(model))?;
    }
    let m = s15_56849_vox::verify(&samples, &refs)?;
    let metric=format!(
        "{} samples | opening DC {:+.4} ({:.1}% positive) | second-half RMS {:.4} | VOX {:.2} dB, IMA {:.2} dB",
        m.samples, m.opening.dc, 100.*m.opening.positive,m.second_half.rms,m.controls[0].shape_db,m.controls[2].shape_db
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
