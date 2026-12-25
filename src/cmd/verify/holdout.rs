use super::{Context, Outcome};
use crate::media;
use ufsc::{error::Result, verify::holdout};

pub fn run(ctx: &Context) -> Result<Outcome> {
    let pcm = media::channel(
        &ctx.recording("holdout")?,
        media::Channel::Mono,
        holdout::SAMPLE_RATE,
    )?;
    let m = holdout::verify(&pcm)?;
    let metric = format!(
        "{} pieces -> {} clusters (own >= {:.3}, other <= {:.3}) | clashes {} vs shuffled min {} | 23-chunk joins {}/22 numeric vs {}/22 played (rand max {}/22) | {} cycles, {}x 'bureaucracy belated', {}x 'at a cost'",
        m.pieces,
        m.clusters,
        m.own_min_corr,
        m.other_max_corr,
        m.opening_clashes,
        m.shuffled_min_clashes,
        m.chunk23_numeric_joins,
        m.chunk23_as_played_joins,
        m.chunk23_random_max_joins,
        m.by_the_swing_count,
        m.bureaucracy_belated_count,
        m.at_a_cost_count
    );
    Ok(Outcome {
        passed: m.passed(),
        metric,
        metrics: serde_json::to_value(m)?,
    })
}
