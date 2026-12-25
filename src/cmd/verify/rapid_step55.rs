use super::{Context, Outcome};
use crate::media;
use ufsc::error::Result;
use ufsc::verify::rapid_step55::{self, FRAMES};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let mut raster = Vec::with_capacity(FRAMES);
    media::yuv50(&ctx.recording("rapid")?, Some(FRAMES), |frame| {
        raster.push(rapid_step55::gray(frame));
    })?;
    let m = rapid_step55::verify(&raster)?;
    Ok(Outcome{
        passed:m.passed(),
        metric:format!("{:+} B among {} offsets | MAD {:.3} | r={:.4} | {} B if the outer step is 499 B | RGB phase {:?}",m.all.best_step,m.offsets_tested,m.all.mad,m.all.correlation,m.stride_bytes,m.phase_counts[1]),
        metrics:serde_json::to_value(m)?,
    })
}
