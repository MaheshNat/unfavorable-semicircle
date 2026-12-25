use super::{Context, Outcome};
use crate::media;
use ufsc::error::Result;
use ufsc::verify::golden_10586;
use ufsc::verify::golden_evtx::{self, RATE};

pub fn evtx(ctx: &Context) -> Result<Outcome> {
    let pcm = media::mono(&ctx.recording("golden")?, RATE as u32)?;
    let report = golden_evtx::scan(&pcm)?;
    let metric = format!(
        "{:.2}Hz | {:.3}x slower | {} sections | {}/{} names | error {:.2} | {}/{} log markers | reversed {} | off speed {} | wrong names {}/{}",
        report.byte_hz,
        report.slowdown,
        report.sections,
        report.names_found(),
        report.names.len(),
        report.median_error(),
        report.markers_ahead(),
        report.markers.len(),
        report.reversed_found(),
        report.off_speed_found(),
        report.absent_found(),
        report.absent.len(),
    );
    Ok(Outcome {
        passed: report.passed(),
        metric,
        metrics: serde_json::to_value(&report)?,
    })
}

pub fn evtx_10586(ctx: &Context) -> Result<Outcome> {
    let pcm = media::mono(&ctx.recording("golden")?, RATE as u32)?;
    let report = golden_10586::scan(&pcm)?;
    let app = &report.provider_guids[0];
    let sync = &report.provider_guids[1];
    let adj = &report.record_adjacency;
    let metric = format!(
        "build {} ({} secs, rms {:.2} vs rival {} {:.2}) | AppReadiness #{}/{} ({:.1} vs {:.1}) | SettingSync #{}/{} ({:.1} vs {:.1}) | adj {} pairs r={:.3}/{:.3} (shifted {:.3}/{:.3})",
        report.build_version.recovered_build,
        report.build_version.sections,
        report.build_version.target_rms,
        report.build_version.best_rival_build,
        report.build_version.best_rival_rms,
        app.expected_rank,
        app.candidates_tested,
        app.expected_rms,
        app.runner_up_rms,
        sync.expected_rank,
        sync.candidates_tested,
        sync.expected_rms,
        sync.runner_up_rms,
        adj.aligned_pairs,
        adj.header_size_r,
        adj.footer_size_r,
        adj.shifted_header_r,
        adj.shifted_footer_r,
    );
    Ok(Outcome {
        passed: report.passed(),
        metric,
        metrics: serde_json::to_value(&report)?,
    })
}
