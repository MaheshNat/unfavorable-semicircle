use super::{Context, Outcome};
use crate::media;
use rayon::prelude::*;
use ufsc::error::Result;
use ufsc::verify::locus_mirror::{self, Track, DISPLAY, EPISODES};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let files = (0..EPISODES)
        .map(|i| ctx.recording(&format!("locus_{i}")))
        .collect::<Result<Vec<_>>>()?;
    let tracks = files
        .par_iter()
        .map(|file| {
            let mut t = Track::default();
            media::display_yuv50(file, DISPLAY + 1, |frame| t.push(frame))?;
            Ok(t)
        })
        .collect::<Result<Vec<_>>>()?;
    let m = locus_mirror::verify(&tracks)?;
    let rates = m.paths.each_ref().map(|p| p.order.fitted_forward * 100.);
    let metric = format!(
        "{} frames | {} faces per block | {}/8 signs and corner parity \
         | {}/56 pair checks | fitted order {:.3}% and {:.3}%",
        m.frames, m.faces_per_block, m.matching_blocks, m.matching_pairs, rates[0], rates[1]
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
