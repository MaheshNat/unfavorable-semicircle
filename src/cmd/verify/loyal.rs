use super::{Context, Outcome};
use crate::media;
use serde_json::json;
use std::path::PathBuf;
use ufsc::error::Result;
use ufsc::verify::loyal_audio::{self, PREVIEW_RATE, RECORDING_RATE, SPEEDS};

const PREVIEW: &str = "fairy_tail_preview";

pub fn duet(ctx: &Context) -> Result<Outcome> {
    let recording = media::mono(&ctx.recording("loyal")?, RECORDING_RATE)?;
    let preview = media::mono(&preview(ctx)?, PREVIEW_RATE)?;
    let found = loyal_audio::verify(&recording, &preview, SPEEDS)?;
    // Another recording of the tune gets the same search and the same rule.
    let rivals = ctx
        .rival_paths()?
        .into_iter()
        .map(|(name, path)| {
            let sound = media::mono(path, PREVIEW_RATE)?;
            Ok((name, loyal_audio::verify(&recording, &sound, SPEEDS)?))
        })
        .collect::<Result<Vec<_>>>()?;
    let matching = rivals.iter().filter(|(_, rival)| rival.passed()).count();
    let (spectrum, chroma, drift) = (&found.spectrum, &found.chroma, &found.drift);
    let parts = &found.windows.scores;
    let metric = format!(
        "{:.4}x slower | {:.2}-{:.2} s | {:.2}% in {}/{} parts | r={:.3} vs {:.3} reversed | chroma r={:.3} vs {:.3} | jitter {:.2}ms, largest {:.2}ms | {matching}/{} rivals match",
        drift.speed,
        found.fit.at.start_s,
        found.end_s,
        100.0 * found.coverage,
        parts.iter().filter(|w| w.passed).count(),
        parts.len(),
        spectrum.r,
        spectrum.reversed.max,
        chroma.r,
        chroma.reversed.max,
        drift.jitter_ms,
        drift.largest_ms,
        rivals.len(),
    );
    Ok(Outcome {
        passed: found.passed() && matching == 0,
        metric,
        metrics: json!({
            "preview": found,
            "rivals": rivals
                .iter()
                .map(|(name, rival)| json!({
                    "file": name,
                    "passed": rival.passed(),
                    "match": rival,
                }))
                .collect::<Vec<_>>(),
        }),
    })
}

/// ffmpeg has to seek in the preview, so it needs a file rather than bytes.
fn preview(ctx: &Context) -> Result<PathBuf> {
    let wanted = ctx.published(PREVIEW)?;
    let (path, _) = ctx.supplied(wanted)?.ok_or_else(|| wanted.missing())?;
    Ok(path)
}
