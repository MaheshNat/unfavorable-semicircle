use super::{Context, Outcome};
use crate::media;
use ufsc::error::Result;
use ufsc::verify::moth_grid::{self, Segment, EPISODES};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let mut parts = Vec::with_capacity(EPISODES);
    for i in 0..EPISODES {
        let path = ctx.recording(&format!("moth_{i}_ia"))?;
        let mut part = Segment::new(i)?;
        media::yuv50_from(
            &path,
            part.start_seconds(),
            Some(part.frame_count()),
            |frame| part.push(frame),
        )?;
        parts.push(part);
    }
    let m = moth_grid::verify(&parts)?;
    let metric = format!(
        "{} faces | tilt {:.2}°, {:.2}° | Split wins {}/14 \
         | median {:.3} cells vs {:.3} without Split",
        m.faces,
        m.tilt_601_709[0][0],
        m.tilt_601_709[1][0],
        m.wins,
        m.median_errors[0],
        m.median_errors[1]
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
