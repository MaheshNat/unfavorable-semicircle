use super::{Context, Outcome};
use crate::media;
use ufsc::error::Result;
use ufsc::verify::bring_period::{self, FRAMES};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let mut colors = Vec::with_capacity(FRAMES);
    media::yuv50(&ctx.recording("bring")?, Some(FRAMES + 1), |frame| {
        colors.push(bring_period::flat(frame));
    })?;
    let m = bring_period::verify(&colors)?;
    let pct = 100. / m.frames as f64;
    let metric = format!(
        "BT.601 {:.2}% vs BT.709 {:.2}% of frames outside gamut | period {:.4} frames | power {:.1} vs {:.1} at 74",
        m.outside_601.frames as f64 * pct, m.outside_709.frames as f64 * pct,
        m.fine.period, m.fine.power, m.fine.at_74
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
