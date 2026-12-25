use super::{Context, Outcome};
use crate::media;
use ufsc::error::Result;
use ufsc::verify::slim_stream::{self, FRAMES};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let mut films = std::array::from_fn(|_| Vec::with_capacity(FRAMES));
    for (i, film) in films.iter_mut().enumerate() {
        let path = ctx.recording(&format!("slim_{i}_ia"))?;
        media::yuv50(&path, Some(FRAMES + 1), |frame| {
            film.push(slim_stream::read(frame));
        })?;
    }
    let m = slim_stream::verify(&films)?;
    let metric=format!(
        "start 2 R:S {}:{} | lag {} (step r={:.4}) | {:.2} deg | {:.1}% of {} held-out points closer",
        m.r,m.s,m.lag,m.step_r,m.transform.degrees,100.*m.transform.closer,m.transform.held_out
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
