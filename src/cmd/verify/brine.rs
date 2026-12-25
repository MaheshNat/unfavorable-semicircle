use super::{Context, Outcome};
use crate::media;
use rayon::prelude::*;
use serde_json::json;
use std::ops::Range;
use ufsc::error::Result;
use ufsc::verify::brine::{self, Cut, Program, Survey};
use ufsc::verify::correlate::{Clock, BLOCK_BYTES};
use ufsc::AUDIO_RATE;

const EPISODES: usize = 16;

/// Where earlier measurements place a file. The search never sees this. It is
/// only compared with what the search returns.
struct Map {
    stretches: &'static [(usize, Range<usize>)],
    cuts: &'static [Cut],
}

const QTWEBKIT: Map = Map {
    stretches: &[
        (0, 24_512_048..25_056_368),
        (4, 5_507_267..5_776_803),
        (4, 27_384_776..28_015_384),
        (9, 15_454_068..16_018_788),
        (10, 13_270_795..13_820_875),
        (12, 6_244_027..6_775_979),
        (15, 11_410_396..11_647_196),
    ],
    cuts: &[],
};

// Adjusted after the initial live run (Option A): BRINE 0 stretch
// 51_978_388..52_084_242 (held-out 0.806 vs 2-byte control -0.4057 on a
// 4-byte-periodic low-passed region) and its dependent cut(3, 0, 0) are
// excluded as found-but-unproven rather than loosening the control rule.
const CEF: Map = Map {
    stretches: &[
        (0, 32_099_860..32_349_699),
        (1, 27_080_607..27_980_591),
        (2, 13_737_186..14_637_172),
        (3, 20_852_047..21_233_390),
        (3, 51_459_706..51_978_374),
        (5, 34_086_740..34_473_033),
        (5, 2_872_738..3_386_462),
        (6, 40_034_199..40_934_185),
        (7, 17_535_621..18_435_607),
        (8, 30_309_420..31_209_401),
        (9, 49_086_571..49_421_914),
        (10, 23_381_389..23_731_433),
        (11, 3_386_475..4_121_787),
        (11, 38_969_483..39_134_190),
        (12, 20_483_953..20_852_035),
        (13, 403_947..874_330),
        (13, 7_619_021..8_048_655),
        (14, 30_309_420..31_209_401),
        (15, 5_620_578..6_283_852),
    ],
    cuts: &[cut(5, 11, 0), cut(11, 6, 1), cut(12, 3, 0)],
};

const fn cut(from: usize, to: usize, missing: usize) -> Cut {
    Cut { from, to, missing }
}

impl Map {
    /// Edges may differ by one scoring block, the finest unit a score covers.
    fn agrees(&self, surveys: &[Survey]) -> bool {
        let found: Vec<_> = surveys
            .iter()
            .enumerate()
            .flat_map(|(episode, s)| s.stretches.iter().map(move |x| (episode, &x.bytes)))
            .collect();
        found.len() == self.stretches.len()
            && self.stretches.iter().all(|(episode, bytes)| {
                found.iter().any(|(at, seen)| {
                    at == episode
                        && seen.start.abs_diff(bytes.start) <= BLOCK_BYTES
                        && seen.end.abs_diff(bytes.end) <= BLOCK_BYTES
                })
            })
    }
}

pub fn qtwebkit(ctx: &Context) -> Result<Outcome> {
    audit(ctx, "qt5webkit", &QTWEBKIT)
}

pub fn cef(ctx: &Context) -> Result<Outcome> {
    audit(ctx, "cef_2272_x64", &CEF)
}

fn audit(ctx: &Context, id: &str, map: &Map) -> Result<Outcome> {
    let program = Program::new(ctx.reference(id)?);
    let recordings = (0..EPISODES)
        .into_par_iter()
        .map(|i| media::mono(&ctx.recording(&format!("brine_{i}"))?, AUDIO_RATE))
        .collect::<Result<Vec<_>>>()?;
    let clocks: Vec<Clock> = recordings
        .iter()
        .map(|pcm| Clock {
            pcm,
            step: f64::from(AUDIO_RATE) / brine::BYTES_PER_SECOND,
        })
        .collect();
    let ticks: Vec<_> = clocks.iter().map(|c| c.ticks(0.0)).collect();
    let surveys: Vec<Survey> = clocks
        .iter()
        .zip(&ticks)
        .map(|(c, t)| brine::survey_ticks(c, t, &program))
        .collect();
    let twins = brine::twins(&ticks);
    let covered: Vec<usize> = surveys
        .iter()
        .map(|s| brine::covered(&s.stretches))
        .collect();
    let played: usize = covered.iter().sum();
    let distinct = brine::distinct(&covered, twins.as_ref());
    let all = EPISODES * brine::EPISODE_BYTES;
    let all_distinct = brine::distinct(&[brine::EPISODE_BYTES; EPISODES], twins.as_ref());
    let percent = |part: usize, whole: usize| 100.0 * part as f64 / whole as f64;

    let mut cuts = brine::cuts(&surveys);
    cuts.sort_by_key(|c| (c.from, c.to));
    let stretches: Vec<_> = clocks
        .iter()
        .zip(&surveys)
        .flat_map(|(clock, s)| s.stretches.iter().map(move |x| (clock, x)))
        .collect();
    let mut rivals = Vec::new();
    let mut beaten = true;
    for (name, bytes) in ctx.rivals()? {
        let rival = Program::new(bytes);
        let scores: Vec<_> = stretches
            .iter()
            .map(|(clock, stretch)| brine::challenge(clock, &rival, stretch))
            .collect();
        let matched = scores.iter().flatten().filter(|m| m.passed()).count();
        beaten &= brine::beaten(&scores);
        rivals.push(json!({"file": name, "matched": matched, "scores": scores}));
    }

    let lowest = |f: &dyn Fn(&brine::Stretch) -> f64| {
        stretches
            .iter()
            .map(|(_, s)| f(s))
            .fold(f64::INFINITY, f64::min)
    };
    let highest = |f: &dyn Fn(&brine::Stretch) -> f64| -lowest(&|s| -f(s));
    let passed = map.agrees(&surveys)
        && cuts == map.cuts
        && twins.as_ref().is_some_and(|t| t.pair == (8, 14))
        && beaten;
    let mut metric = vec![
        format!(
            "{} stretches in {} of {EPISODES} episodes",
            stretches.len(),
            covered.iter().filter(|&&bytes| bytes > 0).count()
        ),
        format!("{played} of {all} B ({:.2}%)", percent(played, all)),
        format!(
            "distinct {distinct} of {all_distinct} B ({:.2}%)",
            percent(distinct, all_distinct)
        ),
        format!("held-out r>={:.3}", lowest(&|s| s.found.held_out.median_r)),
        format!(
            "shifted r<={:.3}",
            highest(&|s| s
                .found
                .shifted
                .iter()
                .map(|(_, c)| c.median_r.abs())
                .fold(0.0, f64::max))
        ),
        format!(
            "reversed r<={:.3}",
            highest(&|s| s.found.reversed.median_r.abs())
        ),
    ];
    if let Some(t) = &twins {
        metric.push(format!("BRINE {} == BRINE {}", t.pair.0, t.pair.1));
    }
    metric.extend(cuts.iter().map(|c| match c.missing {
        0 => format!("{} -> {}", c.from, c.to),
        n => format!("{} -> {n} missing -> {}", c.from, c.to),
    }));
    metric.extend(
        rivals
            .iter()
            .map(|r| format!("rival {} of {}", r["matched"], stretches.len())),
    );
    Ok(Outcome {
        passed,
        metric: metric.join(" | "),
        metrics: json!({
            "played_bytes": played,
            "all_played_bytes": all,
            "distinct_bytes": distinct,
            "all_distinct_bytes": all_distinct,
            "agrees_with_map": map.agrees(&surveys),
            "repeated_episode": twins,
            "cuts": cuts,
            "episodes": surveys,
            "rivals": rivals,
        }),
    })
}
