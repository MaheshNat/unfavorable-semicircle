use super::{Context, Outcome};
use crate::media;
use ufsc::{error::Result, verify::hull_ue4, AUDIO_RATE};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let pcm = media::channel(&ctx.recording("hull")?, media::Channel::Mono, AUDIO_RATE)?;
    let m = hull_ue4::verify(&pcm)?;
    let metric=format!(
        "{:.3} Hz | {} bytes | residual {:.3} | {} FStrings ({} exact), {} reversed, {} max shuffled",
        m.clock.peak_hz,m.prefix_bytes,m.residual_rms,m.fstrings.len(),m.exact,m.reversed,m.shuffled_max
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
