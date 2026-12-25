use super::{Context, Outcome};
use crate::media::{self, Stereo};
use serde::Serialize;
use serde_json::json;
use std::ops::Range;
use ufsc::error::{Result, UfscError};
use ufsc::verify::correlate::BlockScore;
use ufsc::verify::lock_binaries::{lock, overlap, Drift, Lock, Overlap, Placed, Scan, Tape};
use ufsc::verify::pe;
use ufsc::LOCK_RATE;

const HZ: f64 = LOCK_RATE as f64;
/// One octave of speeds, in samples a second.
const SPEEDS: Range<f64> = 1_000.0..2_000.0;
/// Recordings that share no sound with LOCK.
const OTHERS: [&str; 2] = ["clean_0", "fend_10"];
/// An icon set can grow or shrink the headers before it by less than a page.
const ICON_REACH: usize = 4_096;

/// Limits written down before the first run. The recording is lossy.
const MEDIAN: f64 = 0.45;
const STRONG_SHARE: f64 = 0.75;
const CONTROL: f64 = 0.10;
const RIVAL_MARGIN: f64 = 0.15;
const GAIN: f64 = 0.10;
const ICON: f64 = 0.20;
const ACCOUNTED: f64 = 0.90;

struct Program {
    name: &'static str,
    /// Speed and byte at time zero measured earlier, used only to compare.
    expected: (f64, f64),
    /// Text found in every build of the program.
    marker: &'static [u8],
    /// Builds that must lose before this one can be named.
    builds: usize,
}

const UNITY: Program = Program {
    name: "Unity 4.6.5f1",
    expected: (1_500.0, 11_236_451.0),
    marker: b"BuildPlayer-",
    builds: 5,
};
const DOOM: Program = Program {
    name: "Doom 3 1.3.1",
    expected: (1_467.987_510_623, 5_840_674.383),
    marker: b"DOOM 1.",
    builds: 2,
};

#[derive(Serialize)]
struct Gate {
    name: &'static str,
    value: f64,
    limit: f64,
    passed: bool,
}

fn at_least(name: &'static str, value: f64, limit: f64) -> Gate {
    let passed = value >= limit;
    Gate {
        name,
        value,
        limit,
        passed,
    }
}

fn below(name: &'static str, value: f64, limit: f64) -> Gate {
    Gate {
        passed: value < limit,
        ..at_least(name, value, limit)
    }
}

#[derive(Serialize)]
struct Report {
    program: &'static str,
    lock: Lock,
    first_byte: f64,
    heard_s: [f64; 2],
    /// Distance from the earlier fit at the start and end, in bytes.
    off_expected: [f64; 2],
    held_out: BlockScore,
    shifted: Vec<(i64, BlockScore)>,
    forward: BlockScore,
    elsewhere: BlockScore,
    right_channel: BlockScore,
    other_recordings: Vec<(&'static str, BlockScore)>,
    drift: Drift,
    /// Other builds of this program, then programs that have nothing to do with it.
    builds: Vec<(String, BlockScore)>,
    unrelated: Vec<(String, BlockScore)>,
    gates: Vec<Gate>,
}

struct Sound<'a> {
    left: &'a [f32],
    right: &'a [f32],
    others: &'a [(&'static str, Vec<f32>)],
    rivals: &'a [(String, Vec<u8>)],
}

impl Program {
    /// Scores the whole program at its fixed place, next to every control.
    fn judge(&self, placed: &Placed, bytes: &[u8], body: Range<usize>, sound: &Sound) -> Report {
        let ticks = placed.ticks(sound.left);
        let body = body.start..body.end.min(ticks.len());
        let held_out = placed.score(&ticks, &body, 0);
        let shifted: Vec<_> = [-2, -1, 1, 2]
            .map(|shift| (shift, placed.score(&ticks, &body, shift)))
            .into();
        let forward = placed.turned(&ticks, &body, bytes);
        let elsewhere = placed.elsewhere(&ticks, &body);
        let right_channel = placed.score(&placed.ticks(sound.right), &body, 0);
        let other_recordings: Vec<_> = sound
            .others
            .iter()
            .map(|(id, pcm)| {
                let ticks = placed.ticks(pcm);
                (*id, placed.rival(&ticks, &(0..ticks.len()), bytes))
            })
            .collect();
        let (builds, unrelated): (Vec<_>, Vec<_>) = sound
            .rivals
            .iter()
            .map(|(name, rival)| {
                let sibling = rival.windows(self.marker.len()).any(|w| w == self.marker);
                (sibling, (name.clone(), placed.rival(&ticks, &body, rival)))
            })
            .partition(|(sibling, _)| *sibling);
        let named = |rows: Vec<(bool, (String, BlockScore))>| -> Vec<_> {
            rows.into_iter().map(|(_, row)| row).collect()
        };
        let (builds, unrelated) = (named(builds), named(unrelated));
        let drift = placed.drift(&ticks, &body);
        let controls: Vec<BlockScore> = shifted
            .iter()
            .map(|c| c.1)
            .chain([forward, elsewhere, right_channel])
            .chain(other_recordings.iter().map(|c| c.1))
            .chain(unrelated.iter().map(|c| c.1))
            .collect();
        let loudest = controls
            .iter()
            .map(|c| c.median_r.abs())
            .fold(0.0, f64::max);
        let untested = controls.iter().filter(|c| c.blocks == 0).count();
        // A build whose file cannot reach the span has not been beaten.
        let scored: Vec<f64> = builds
            .iter()
            .filter(|b| b.1.blocks > 0)
            .map(|b| b.1.median_r)
            .collect();
        let furthest = drift.iter().map(|d| d.abs()).max().unwrap_or(0) as f64;
        let seconds = sound.left.len() as f64 / HZ;
        let (speed, first) = self.expected;
        let start = placed.first_byte() - first;
        let end = start - (placed.lock.samples_per_second - speed) * seconds;
        let mut gates = vec![
            at_least("held-out median r", held_out.median_r, MEDIAN),
            at_least(
                "share of blocks at r .5",
                held_out.fraction_half,
                STRONG_SHARE,
            ),
            below("drift in bytes", furthest, 1.0),
            below("loudest control", loudest, CONTROL),
            below("controls left untested", untested as f64, 1.0),
            below("blocks the file cannot fill", held_out.missing as f64, 1.0),
            below(
                "bytes from the earlier fit",
                start.abs().max(end.abs()),
                1.0,
            ),
        ];
        // When rival builds are supplied, require enough full-length builds
        // and a clear margin over the strongest sibling.
        if !sound.rivals.is_empty() {
            gates.push(at_least(
                "other builds compared",
                scored.len() as f64,
                self.builds.min(sound.rivals.len()) as f64,
            ));
        }
        if let Some(best) = scored.into_iter().reduce(f64::max) {
            let margin = held_out.median_r - best;
            gates.push(at_least("margin over other builds", margin, RIVAL_MARGIN));
        }
        Report {
            program: self.name,
            first_byte: placed.first_byte(),
            heard_s: [body.start, body.end].map(|t| placed.seconds(t, HZ)),
            off_expected: [start, end],
            lock: placed.lock.clone(),
            held_out,
            shifted,
            forward,
            elsewhere,
            right_channel,
            other_recordings,
            drift,
            builds,
            unrelated,
            gates,
        }
    }
}

impl Report {
    fn metric(&self) -> String {
        format!(
            "{} {:.4} B/s from byte {:.0} | median r={:.3} | {:.0}% strong | worst tenth {:.3} | {}",
            self.program,
            self.lock.samples_per_second,
            self.first_byte,
            self.held_out.median_r,
            100.0 * self.held_out.fraction_half,
            self.held_out.weakest_tenth_r,
            misses(&self.gates)
        )
    }
}

fn misses(gates: &[Gate]) -> String {
    let missed: Vec<_> = gates.iter().filter(|g| !g.passed).map(|g| g.name).collect();
    if missed.is_empty() {
        "all limits met".into()
    } else {
        format!("missed: {}", missed.join(", "))
    }
}

fn unsettled(program: &str, scans: &[Scan]) -> Result<Outcome> {
    Ok(Outcome {
        passed: false,
        metric: format!("{program}: no three seeds agree"),
        metrics: json!({ "program": program, "scans": scans }),
    })
}

fn overlap_gates(shared: &Overlap, accounted: f64) -> Vec<Gate> {
    let alone = shared.first_r2.max(shared.second_r2);
    let lift = |after: BlockScore, before: BlockScore| after.median_r - before.median_r;
    vec![
        at_least("seconds shared", shared.seconds, 1.0),
        at_least("share of the recording placed", accounted, ACCOUNTED),
        at_least("R2 gained by both", shared.both_r2 - alone, GAIN),
        at_least(
            "Unity lift without Doom 3",
            lift(shared.first_after, shared.first_before),
            GAIN,
        ),
        at_least(
            "Doom 3 lift without Unity",
            lift(shared.second_after, shared.second_before),
            GAIN,
        ),
    ]
}

pub fn left(ctx: &Context) -> Result<Outcome> {
    let unity = ctx.reference("unity_player_4_6_5")?;
    let doom = ctx.supplied(ctx.published("doom3_1_3_1")?)?;
    let rivals = ctx.rivals()?;
    let Stereo { left, right } = media::lock_audio(&ctx.recording("lock")?)?;
    let others = OTHERS
        .iter()
        .map(|&id| Ok((id, media::mono(&ctx.recording(id)?, LOCK_RATE)?)))
        .collect::<Result<Vec<_>>>()?;
    let sound = Sound {
        left: &left,
        right: &right,
        others: &others,
        rivals: &rivals,
    };

    let resources = pe::resources(&unity)
        .ok_or_else(|| UfscError::InvalidFormat("the Unity player has no icons".into()))?;
    let tape = |pcm| Tape { pcm, hz: HZ };
    let found = match lock(tape(&left), &unity, SPEEDS) {
        Ok(found) => found,
        Err(scans) => return unsettled(UNITY.name, &scans),
    };
    let unity_at = Placed::new(found, HZ, &unity);
    // A game replaces the player's icons, so the program is judged without them.
    let body = unity_at.span(0..resources.section.start);

    let slots = unity_at.icons(&unity_at.ticks(&left), &resources.icons, ICON_REACH);
    let closest = slots.iter().map(|s| s.r).fold(-1.0, f64::max);
    // This only shows that the stock icons are gone. The artwork heard in their
    // place looks like Hearthstone's, but it is not compared here.
    let stored = resources.icons.len().max(1) as f64;
    let icon_gates = [
        at_least("icon slots compared", slots.len() as f64, stored),
        below("closest stock icon", closest, ICON),
    ];
    let icons = json!({
        "gates": icon_gates,
        "slots": slots,
        "hearthstone_artwork": "not compared",
    });

    let Some((_, doom)) = doom else {
        let unity_report = UNITY.judge(&unity_at, &unity, body, &sound);
        let metric = format!(
            "{} | {} icon slots, stock icon at most r={closest:.3}, new artwork not compared | Doom 3 not supplied",
            unity_report.metric(),
            slots.len()
        );
        return Ok(Outcome {
            passed: false,
            metric,
            metrics: json!({ "unity": unity_report, "icons": icons, "doom3": "not supplied" }),
        });
    };
    let ticks = left.len() as f64 / HZ * unity_at.lock.samples_per_second;
    let shared = body.start..body.end.min(ticks as usize);
    let train = shared.start..shared.start + shared.len() / 2;
    let rest = unity_at.remove_from(&left, &train);
    let found = match lock(tape(&rest), &doom, SPEEDS) {
        Ok(found) => found,
        Err(scans) => {
            let unity_report = UNITY.judge(&unity_at, &unity, body, &sound);
            let doom = unsettled(DOOM.name, &scans)?;
            let metric = format!(
                "{} | {} icon slots, stock icon at most r={closest:.3}, new artwork not compared | {}",
                unity_report.metric(),
                slots.len(),
                doom.metric
            );
            return Ok(Outcome {
                passed: false,
                metric,
                metrics: json!({ "unity": unity_report, "icons": icons, "doom3": doom.metrics }),
            });
        }
    };
    let doom_at = Placed::new(found, HZ, &doom);
    let doom_body = doom_at.span(0..doom.len());
    let doom_ticks = left.len() as f64 / HZ * doom_at.lock.samples_per_second;
    let doom_shared = doom_body.start..doom_body.end.min(doom_ticks as usize);
    let doom_train = doom_shared.start..doom_shared.start + doom_shared.len() / 2;
    // Judge each program on the residual with the other subtracted, while
    // `overlap` still measures raw single-program scores and subtraction lift.
    let without_doom = doom_at.remove_from(&left, &doom_train);
    let unity_report = UNITY.judge(
        &unity_at,
        &unity,
        body,
        &Sound {
            left: &without_doom,
            ..sound
        },
    );
    let unity_passed =
        icon_gates.iter().all(|g| g.passed) && unity_report.gates.iter().all(|g| g.passed);
    let doom_report = DOOM.judge(
        &doom_at,
        &doom,
        doom_body.clone(),
        &Sound {
            left: &rest,
            ..sound
        },
    );
    let start = shared
        .start
        .max(unity_at.same_time(&doom_at, doom_body.start));
    let end = shared.end.min(unity_at.same_time(&doom_at, doom_body.end));
    let together = overlap(&left, HZ, &unity_at, &doom_at, start..end);
    // The two spans overlap, so their union is one stretch.
    let [a, b] = [&unity_report, &doom_report].map(|r| r.heard_s);
    let placed = a[1].max(b[1]) - a[0].min(b[0]);
    let gates = overlap_gates(&together, placed * HZ / left.len() as f64);
    let metric = format!(
        "{} | {} icon slots, stock icon at most r={closest:.3}, new artwork not compared | {} | Unity without Doom 3 r={:.3}, {:.0}% strong | R2 {:.3} + {:.3}, both {:.3} | {}",
        unity_report.metric(),
        slots.len(),
        doom_report.metric(),
        together.first_after.median_r,
        100.0 * together.first_after.fraction_half,
        together.first_r2,
        together.second_r2,
        together.both_r2,
        misses(&gates)
    );
    Ok(Outcome {
        passed: unity_passed && doom_report.gates.iter().chain(&gates).all(|g| g.passed),
        metric,
        metrics: json!({
            "unity": unity_report,
            "icons": icons,
            "doom3": doom_report,
            "overlap": { "scores": together, "gates": gates },
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ufsc::verify::correlate::testing::noise;

    #[test]
    fn a_program_is_not_named_until_other_builds_have_lost() {
        let mut file = noise(120_000, 7);
        file[..UNITY.marker.len()].copy_from_slice(UNITY.marker);
        let step = 32;
        let left: Vec<f32> = file[10_000..110_000]
            .iter()
            .rev()
            .flat_map(|&b| std::iter::repeat_n(f32::from(b) - 128.0, step))
            .collect();
        let tape = Tape { pcm: &left, hz: HZ };
        let placed = Placed::new(lock(tape, &file, 1_499.0..1_501.0).unwrap(), HZ, &file);
        let missed = |rivals: &[(String, Vec<u8>)]| {
            let sound = Sound {
                left: &left,
                right: &vec![0.0; left.len()],
                others: &[],
                rivals,
            };
            let report = UNITY.judge(&placed, &file, placed.span(0..file.len()), &sound);
            misses(&report.gates)
        };
        assert!(!missed(&[]).contains("other builds compared"));
        let twins = vec![("twin".into(), file.clone()); UNITY.builds];
        assert!(missed(&twins).contains("margin over other builds"));
        let mut cut = twins;
        cut.iter_mut().for_each(|(_, bytes)| bytes.truncate(20_000));
        assert!(missed(&cut).contains("other builds compared"));
    }
}
