use super::{Context, Outcome};
use crate::media;
use ufsc::error::{Result, UfscError};
use ufsc::verify::sn_brother_green::Panel;

pub fn run(ctx: &Context) -> Result<Outcome> {
    let mut panel = Panel::default();
    for i in 0..56 {
        let file = ctx.recording(&format!("sn_brother_{i:02}"))?;
        let expected = 30 * if i == 55 { 100 } else { 180 };
        let mut n = 0;
        media::yuv50(&file, Some(expected + 1), |frame| {
            panel.push(frame);
            n += 1;
        })?;
        if n != expected {
            return Err(UfscError::InvalidFormat(format!(
                "unexpected hold count in SN/BROTHER {i}"
            )));
        }
    }
    let m = panel.verify()?;
    Ok(Outcome{
        passed:m.passed(),
        metric:format!("{} green labels | z={:.2}, p={:.5} | incompatible cells among {}: cube + silver {}, Win-16 {}",m.green.labeled,m.green.z,m.green.p,m.sites,m.cube_silver_impossible,m.windows16_impossible),
        metrics:serde_json::to_value(m)?,
    })
}
