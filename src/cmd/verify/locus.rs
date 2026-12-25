use super::{Context, Outcome};
use crate::media;
use rayon::prelude::*;
use serde_json::{json, Value};
use ufsc::error::Result;
use ufsc::verify::locus::{self, Binary, Slice};
use ufsc::verify::locus_cnc3::{self, TRACKS};
use ufsc::verify::locus_libcef::{coverage, Placed, SLICES};

// Decoding takes most of the time, so it runs side by side. Each recording
// needs a few hundred megabytes, which is why they are not all done together.
const AT_ONCE: usize = 5;

pub fn cnc3(ctx: &Context) -> Result<Outcome> {
    // Ask for the files first. The recordings are a large download.
    let launcher = Binary::new(ctx.reference("cnc3_launcher")?);
    let game = Binary::new(ctx.reference("cnc3_game")?);
    let rivals = ctx.rivals()?;
    let (first, (second, third)) = rayon::join(
        || sound(ctx, TRACKS[0]),
        || rayon::join(|| sound(ctx, TRACKS[1]), || sound(ctx, TRACKS[2])),
    );
    let recordings = [first?, second?, third?];
    let report = locus_cnc3::check(&launcher, &game, &recordings, locus::SEED_AT)?;
    let (rivals_fail, rivals) = score_rivals(rivals, &recordings[1..], &report.game[1..])?;
    let last = report.game.last().map_or(0.0, |s| s.end);
    Ok(Outcome {
        passed: report.passed(launcher.len()) && report.as_expected && rivals_fail,
        metric: format!(
            "CNC3.exe {} at {:.0} | cnc3game.dat 0..{last:.0} | LOCUS 2, 14, 6 r {} | gaps {} B | offsets {}",
            if report.launcher_whole(launcher.len()) {
                "whole to within a few bytes at the start"
            } else {
                "incomplete"
            },
            report.launcher_tick,
            join(&report.game, |s| format!("{:.3}", s.found.held_out.median_r)),
            join(&report.gaps, |gap| format!("{:.0}", gap.round().abs())),
            agreement(report.as_expected),
        ),
        metrics: json!({"report": report, "rivals": rivals}),
    })
}

pub fn libcef(ctx: &Context) -> Result<Outcome> {
    // Ask for the file first. The recordings are a large download.
    let file = Binary::new(ctx.reference("cef_2623_epic")?);
    let mut rival_bytes = ctx.rivals()?;
    let mut placed = Vec::new();
    let (mut rivals_fail, mut rivals) = (true, Vec::new());
    for batch in SLICES.chunks(AT_ONCE) {
        let sounds = batch
            .par_iter()
            .map(|expected| {
                let (pcm, repeat) = rayon::join(
                    || sound(ctx, expected.track),
                    || expected.repeat.map(|track| sound(ctx, track)).transpose(),
                );
                let (pcm, repeat) = (pcm?, repeat?);
                let identical = repeat.map(|repeat| repeat == pcm);
                Ok((expected, pcm, identical))
            })
            .collect::<Result<Vec<_>>>()?;
        for (expected, pcm, identical) in &sounds {
            let slice = locus::place(pcm, &locus::heard(pcm)?, locus::SEED_AT, &file)?;
            placed.push(Placed::new(expected, slice, *identical));
        }
        // Other builds share some code, so one batch of recordings is enough.
        if !rival_bytes.is_empty() {
            let real: Vec<_> = placed.iter().map(|p| p.slice.clone()).collect();
            let pcms: Vec<_> = sounds.into_iter().map(|(_, pcm, _)| pcm).collect();
            (rivals_fail, rivals) = score_rivals(std::mem::take(&mut rival_bytes), &pcms, &real)?;
        }
    }
    let good = placed.iter().filter(|p| p.passed()).count();
    let repeats = placed
        .iter()
        .filter(|p| p.repeat_identical == Some(true))
        .count();
    let covered = coverage(placed.iter().map(|p| &p.slice), file.len());
    let weakest = placed
        .iter()
        .map(|p| p.slice.found.held_out.median_r)
        .fold(1.0, f64::min);
    let as_expected = placed.iter().all(|p| p.as_expected);
    Ok(Outcome {
        passed: good == SLICES.len() && rivals_fail,
        metric: format!(
            "{good}/{} slices | {repeats} repeats | {:.2}% of libcef.dll | weakest r {weakest:.3} | offsets {}",
            SLICES.len(),
            100.0 * covered,
            agreement(as_expected),
        ),
        metrics: json!({
            "slices": placed,
            "coverage": covered,
            "file_bytes": file.len(),
            "rivals": rivals,
        }),
    })
}

fn sound(ctx: &Context, track: u8) -> Result<Vec<f32>> {
    media::mono(&ctx.recording(&format!("locus_{track}"))?, locus::RATE)
}

/// Gives every rival its own unguided search. None may keep half the score of the
/// real file in the same recording.
fn score_rivals(
    rivals: Vec<(String, Vec<u8>)>,
    sounds: &[Vec<f32>],
    real: &[Slice],
) -> Result<(bool, Vec<Value>)> {
    let mut all_fail = true;
    let mut scores = Vec::new();
    for (path, bytes) in rivals {
        let rival = Binary::new(bytes);
        let slices = sounds
            .iter()
            .map(|pcm| locus::place(pcm, &locus::heard(pcm)?, locus::SEED_AT, &rival))
            .collect::<Result<Vec<_>>>()?;
        all_fail &= slices
            .iter()
            .zip(real)
            .all(|(slice, real)| slice.rejected(real));
        scores.push(json!({"file": path, "slices": slices}));
    }
    Ok((all_fail, scores))
}

fn join<T>(items: &[T], show: impl Fn(&T) -> String) -> String {
    items.iter().map(show).collect::<Vec<_>>().join("/")
}

fn agreement(as_expected: bool) -> &'static str {
    if as_expected {
        "as expected"
    } else {
        "differ from the expected map"
    }
}
