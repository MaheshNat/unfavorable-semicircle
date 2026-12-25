use super::{Context, Outcome};
use crate::media;
use ufsc::error::Result;
use ufsc::verify::fond_dualcon::{self, FRAMES};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let mut colors = Vec::new();
    let mut frames = Vec::with_capacity(FRAMES);
    for episode in 0..8 {
        frames.clear();
        let path = ctx.recording(&format!("fond_{episode}_ia"))?;
        media::yuv50(&path, Some(FRAMES + 1), |frame| {
            frames.push(fond_dualcon::color(frame));
        })?;
        colors.extend(fond_dualcon::holds(&frames)?);
    }
    let m = fond_dualcon::verify(&colors)?;
    let metric = format!(
        "{} faces | held-out DualCon {}/{} ({:.4}) vs Morton {:.4} | winding z={:.2}",
        m.faces, m.placed, m.usable, m.dualcon, m.morton, m.winding_z
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
