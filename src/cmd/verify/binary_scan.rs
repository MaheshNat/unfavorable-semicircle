use super::{Context, Outcome};
use crate::media::{self, Channel};
use serde_json::json;
use ufsc::error::Result;
use ufsc::verify::binary_scan;
use ufsc::verify::correlate::{Codec, Reference};
use ufsc::AUDIO_RATE;

const BROAD_BYTE_RATE_HZ: f64 = 4_419.191_4;
const BRILL_BYTE_RATE_HZ: f64 = 5_000.0;

pub fn broad_silverlight(ctx: &Context) -> Result<Outcome> {
    let reference = Reference::new(ctx.reference("agcore_5_1_20513")?, Codec::Uint8);
    let rivals = ctx.rivals()?;
    let pcm = media::mono(&ctx.recording("broad_9")?, AUDIO_RATE)?;
    let report = binary_scan::scan_audio(&pcm, AUDIO_RATE, BROAD_BYTE_RATE_HZ, &reference, 12)?;
    finish(
        "agcore.dll 5.1.20513.0",
        &pcm,
        BROAD_BYTE_RATE_HZ,
        &report,
        rivals,
        "BROAD_9 is one upload; System.Windows.dll and System.Runtime.Serialization.dll remain build-open.",
    )
}

pub fn brill_javafx(ctx: &Context) -> Result<Outcome> {
    let reference = Reference::new(ctx.reference("jfxwebkit_8u66_x64")?, Codec::Uint8);
    let rivals = ctx.rivals()?;
    let pcm: Vec<f32> = media::channel(&ctx.recording("brill_long")?, Channel::Right, AUDIO_RATE)?
        .into_iter()
        .map(|x| x as f32)
        .collect();
    let report = binary_scan::scan_audio(&pcm, AUDIO_RATE, BRILL_BYTE_RATE_HZ, &reference, 12)?;
    finish(
        "jfxwebkit.dll (8u60-8u77 x64)",
        &pcm,
        BRILL_BYTE_RATE_HZ,
        &report,
        rivals,
        "Checks compiled .rdata spans; .text and .pdata are absent and exact patch inside 8u60-8u77 remains open.",
    )
}

fn finish(
    label: &str,
    pcm: &[f32],
    byte_rate_hz: f64,
    report: &binary_scan::ScanReport,
    rivals: Vec<(String, Vec<u8>)>,
    note: &str,
) -> Result<Outcome> {
    let mut rival_reports = Vec::new();
    let mut rivals_beaten = true;
    for (name, bytes) in rivals {
        let rival_ref = Reference::new(bytes, Codec::Uint8);
        let r = binary_scan::scan_audio(pcm, AUDIO_RATE, byte_rate_hz, &rival_ref, 12)?;
        if r.passed() && r.best_median_r >= 0.9 * report.best_median_r {
            rivals_beaten = false;
        }
        rival_reports.push(json!({
            "file": name,
            "matched_windows": r.matched_windows,
            "best_median_r": r.best_median_r,
        }));
    }
    let passed = report.passed() && rivals_beaten;
    let metric = format!(
        "{label} | {}/{} windows | best held-out r={:.3} | rivals {}",
        report.matched_windows,
        report.windows_checked,
        report.best_median_r,
        rival_reports.len(),
    );
    Ok(Outcome {
        passed,
        metric,
        metrics: json!({
            "report": report,
            "rivals": rival_reports,
            "note": note,
        }),
    })
}
