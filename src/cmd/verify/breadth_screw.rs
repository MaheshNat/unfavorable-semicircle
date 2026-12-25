use super::{Context, Outcome};
use crate::media;
use ufsc::error::Result;
use ufsc::verify::breadth_screw::{self, FRAMES};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let mut parts = std::array::from_fn(|_| Vec::with_capacity(FRAMES));
    let mut ia = std::array::from_fn(|_| Vec::with_capacity(FRAMES));
    for i in 0..2 {
        let path = ctx.recording(&format!("breadth_{i}"))?;
        media::display_yuv50(&path, FRAMES + 1, |frame| {
            parts[i].push(breadth_screw::geometry_color(frame));
        })?;
        let path = ctx.recording(&format!("breadth_{i}_ia"))?;
        media::yuv50(&path, Some(FRAMES + 1), |frame| {
            ia[i].push(breadth_screw::archive_color(frame));
        })?;
    }
    let m = breadth_screw::verify(&parts, &ia)?;
    let counts = m
        .blocks_z_y_carried_z
        .each_ref()
        .map(|s| (s.hits, s.eligible));
    let metric = format!(
        "17/15 phases {:?} | 22.5 deg (hits, edges) {counts:?} \
         | {} excess colors, {} before 276000 | shuffled hue r={:.3}, unchanged {:.3}",
        m.clocks.each_ref().map(|k| k.phase),
        m.hue.outside,
        m.hue.before_276000,
        m.hue.random_hue_r,
        m.hue.object_r
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
