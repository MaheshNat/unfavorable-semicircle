use super::{Context, Outcome};
use crate::media;
use ufsc::{error::Result, verify::s15_73671, AUDIO_RATE};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let samples = media::mono(&ctx.recording("s15_73671")?, AUDIO_RATE)?;
    let m = s15_73671::verify(&samples)?;
    let n = &m.names;
    let metric = format!(
        "{} FName slots, {} bytes | {} public names, mean r={:.4} vs {:.4} reversed | 68 B r={:.4}",
        n.slots, n.covered, n.aligned, n.mean_r, n.reversed_r, m.lags_64_68_72[1]
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
