use super::correlate::{score, Clock, Codec, Match, Peak, Reference, SEED_BYTES};
use crate::signal;
use serde::Serialize;
use std::ops::Range;

pub const BYTES_PER_SECOND: f64 = 5_000.0;
/// Each recording plays for 180 seconds.
pub const EPISODE_BYTES: usize = 900_000;
// Any stretch over 12 seconds then holds at least two whole probes.
const PROBE_SPACING: usize = 25_000;
// Probes run at phase zero, which can round a placement either way.
const ROUNDING: i64 = 1;

/// A program file, whose bytes are played as unsigned 8-bit samples.
pub struct Program {
    forward: Reference,
    backward: Reference,
}

impl Program {
    pub fn new(bytes: Vec<u8>) -> Self {
        let forward = Reference::new(bytes, Codec::Uint8);
        let backward = forward.reversed();
        Self { forward, backward }
    }
}

/// One unbroken run of a program's bytes inside an episode.
#[derive(Clone, Debug, Serialize)]
pub struct Stretch {
    /// Position in the recording, counted in played bytes.
    pub heard: Range<usize>,
    /// Position in the program file.
    pub bytes: Range<usize>,
    pub seed: Range<usize>,
    pub found: Match,
}

#[derive(Debug, Default, Serialize)]
pub struct Survey {
    pub probes: usize,
    pub strongest_probe_r: f64,
    pub stretches: Vec<Stretch>,
    /// Placements that two probes agreed on but the controls did not support.
    pub rejected: Vec<Stretch>,
}

/// Finds every stretch of `program` in an episode without being told where to look.
pub fn survey(clock: &Clock, program: &Program) -> Survey {
    survey_ticks(clock, &clock.ticks(0.0), program)
}

/// Same as [`survey`], reusing already-sampled phase-zero ticks.
pub fn survey_ticks(clock: &Clock, ticks: &[f32], program: &Program) -> Survey {
    let mut survey = Survey::default();
    let mut probes: Vec<(usize, Peak)> = Vec::new();
    let place = |(start, peak): (usize, Peak)| peak.offset as i64 - start as i64;
    for start in (0..ticks.len()).step_by(PROBE_SPACING) {
        // Only sound that is still unexplained is worth a whole-file search.
        if survey.stretches.iter().any(|s| s.heard.contains(&start)) {
            continue;
        }
        let Some(peak) = ticks
            .get(start..start + SEED_BYTES)
            .and_then(|window| program.forward.search(window))
        else {
            continue;
        };
        survey.probes += 1;
        survey.strongest_probe_r = survey.strongest_probe_r.max(peak.r.abs());
        let probe = (start, peak);
        let explained = |at| survey.stretches.iter().any(|s| s.heard.contains(&at));
        let seed = probes
            .iter()
            .filter(|&&other| !explained(other.0))
            .filter(|&&other| (place(other) - place(probe)).abs() <= ROUNDING)
            .copied()
            .max_by(|a, b| a.1.r.abs().total_cmp(&b.1.r.abs()));
        probes.push(probe);
        let Some(stretch) = seed.and_then(|other| {
            let (start, peak) = if other.1.r.abs() > peak.r.abs() {
                other
            } else {
                probe
            };
            measure(clock, program, start..start + SEED_BYTES, peak, None)
        }) else {
            continue;
        };
        if stretch.found.passed() {
            survey.stretches.push(stretch);
        } else {
            survey.rejected.push(stretch);
        }
    }
    survey
}

/// Gives another program its own unguided search for the sound of `stretch`.
pub fn challenge(clock: &Clock, rival: &Program, stretch: &Stretch) -> Option<Match> {
    let window = clock.ticks_in(stretch.seed.clone(), stretch.found.phase)?;
    let peak = rival.forward.search(&window)?;
    let heard = Some(stretch.heard.clone());
    Some(measure(clock, rival, stretch.seed.clone(), peak, heard)?.found)
}

// Fits the timing on the seed alone, then scores everything else at that placement.
fn measure(
    clock: &Clock,
    program: &Program,
    seed: Range<usize>,
    peak: Peak,
    heard: Option<Range<usize>>,
) -> Option<Stretch> {
    let samples = program.forward.samples();
    let rough = peak.offset as i64 - seed.start as i64;
    let mut best: Option<(f64, f64, i64)> = None;
    for eighth in 0..8 {
        let phase = f64::from(eighth) / 8.0;
        let Some(audio) = clock.ticks_in(seed.clone(), phase) else {
            continue;
        };
        for offset in rough - ROUNDING..=rough + ROUNDING {
            let Ok(start) = usize::try_from(seed.start as i64 + offset) else {
                continue;
            };
            let Some(bytes) = samples.get(start..start + seed.len()) else {
                continue;
            };
            let r = signal::pearson_r(&audio, bytes);
            if best.is_none_or(|(top, ..)| r.abs() > top.abs()) {
                best = Some((r, phase, offset));
            }
        }
    }
    let (r, phase, offset) = best?;
    let ticks = clock.ticks(phase);
    let heard = match heard {
        Some(heard) => heard,
        None => grow(&ticks, samples, &seed, offset)?,
    };
    let at = |reference: &Reference, offset: i64, r: f64| {
        let span = heard.clone();
        score(&ticks, span, &seed, reference, offset, r.signum())
    };
    let place = |found: usize| found as i64 - seed.start as i64;
    // Only places with room for the whole span make a fair decoy.
    let backward = program.backward.samples();
    let lead = seed.start.checked_sub(heard.start)?;
    let room = lead..backward
        .len()
        .checked_sub(heard.end.checked_sub(seed.end)?)?;
    let decoy = program.backward.search_in(ticks.get(seed.clone())?, room)?;
    let found = Match {
        offset,
        phase,
        seed: Peak {
            offset: usize::try_from(seed.start as i64 + offset).ok()?,
            r,
            ..peak
        },
        held_out: at(&program.forward, offset, r),
        shifted: [-2, -1, 1, 2].map(|by| (by, at(&program.forward, offset + by, r))),
        elsewhere: at(&program.forward, place(peak.runner_up_offset), r),
        reversed: at(&program.backward, place(lead + decoy.offset), decoy.r),
    };
    let byte = |tick: usize| usize::try_from(tick as i64 + offset).unwrap_or(0);
    Some(Stretch {
        bytes: byte(heard.start)..byte(heard.end),
        heard,
        seed,
        found,
    })
}

fn pair<'a>(
    ticks: &'a [f32],
    samples: &'a [f32],
    span: &Range<usize>,
    offset: i64,
) -> Option<(&'a [f32], &'a [f32])> {
    let start = usize::try_from(span.start as i64 + offset).ok()?;
    Some((
        ticks.get(span.clone())?,
        samples.get(start..start + span.len())?,
    ))
}

/// Extends the seed both ways to where the bytes stop explaining the sound.
/// Each sample counts for or against by how much subtracting the scaled byte
/// shrinks it, so the running total peaks at the true edge. A seed's length
/// without a new peak ends the walk, so foreign sound is never bridged.
fn grow(ticks: &[f32], samples: &[f32], seed: &Range<usize>, offset: i64) -> Option<Range<usize>> {
    let (audio, bytes) = pair(ticks, samples, seed, offset)?;
    // Byte 128 plays as silence, so one gain relates the two with no offset.
    let wide = |xs: &[f32]| xs.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
    let (audio, bytes) = (wide(audio), wide(bytes));
    let gain = signal::dot(&audio, &bytes) / signal::dot(&bytes, &bytes);
    let evidence = |tick: usize| {
        let at = usize::try_from(tick as i64 + offset).ok()?;
        let heard = f64::from(*ticks.get(tick)?);
        let expected = gain * f64::from(*samples.get(at)?);
        Some(heard.powi(2) - (heard - expected).powi(2))
    };
    let reach = |walk: &mut dyn Iterator<Item = usize>| {
        let (mut total, mut top, mut steps) = (0.0, 0.0, 0);
        for (i, value) in walk.map_while(evidence).enumerate() {
            total += value;
            if total > top {
                (top, steps) = (total, i + 1);
            } else if i >= steps + SEED_BYTES {
                break;
            }
        }
        steps
    };
    let after = reach(&mut (seed.end..ticks.len()));
    let before = reach(&mut (0..seed.start).rev());
    Some(seed.start - before..seed.end + after)
}

/// Two stretches that are one continuous read of the file, cut into
/// episode-length pieces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Cut {
    pub from: usize,
    pub to: usize,
    /// Whole episodes missing between the two.
    pub missing: usize,
}

pub fn cuts(surveys: &[Survey]) -> Vec<Cut> {
    let placed: Vec<(usize, i64)> = surveys
        .iter()
        .enumerate()
        .flat_map(|(episode, s)| s.stretches.iter().map(move |x| (episode, x.found.offset)))
        .collect();
    let mut out = Vec::new();
    for &(from, a) in &placed {
        for &(to, b) in &placed {
            let Ok(gap) = usize::try_from(b - a) else {
                continue;
            };
            let episodes = gap / EPISODE_BYTES;
            if gap % EPISODE_BYTES == 0 && (1..surveys.len()).contains(&episodes) {
                out.push(Cut {
                    from,
                    to,
                    missing: episodes - 1,
                });
            }
        }
    }
    out
}

// The same bytes through this codec reach about 0.93 against the file itself,
// so only a second copy of one soundtrack comes this close to another.
const SAME_SOUND: f64 = 0.99;

/// Two episodes with one soundtrack, and how alike the next closest pair is.
#[derive(Debug, Serialize)]
pub struct Twins {
    pub pair: (usize, usize),
    pub r: f64,
    pub next_r: f64,
}

/// Finds the one repeated episode. Several repeats would leave the count of
/// distinct bytes wrong, so they are no answer.
pub fn twins(episodes: &[Vec<f32>]) -> Option<Twins> {
    let mut pairs: Vec<_> = (0..episodes.len())
        .flat_map(|b| (0..b).map(move |a| (a, b)))
        .map(|(a, b)| ((a, b), signal::pearson_r(&episodes[a], &episodes[b])))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let &(pair, r) = pairs.first()?;
    let next_r = pairs.get(1).map_or(0.0, |p| p.1);
    (r >= SAME_SOUND && next_r < SAME_SOUND).then_some(Twins { pair, r, next_r })
}

/// Explained bytes, counting a repeated episode only once.
pub fn distinct(covered: &[usize], twins: Option<&Twins>) -> usize {
    let repeat = twins.map(|t| t.pair.1);
    let counted = covered.iter().enumerate();
    counted
        .filter(|&(episode, _)| Some(episode) != repeat)
        .map(|(_, bytes)| bytes)
        .sum()
}

/// Two builds can share code, but only the right one explains every stretch.
/// A stretch the rival was never scored on proves nothing.
pub fn beaten(rival: &[Option<Match>]) -> bool {
    rival.iter().all(Option::is_some) && rival.iter().flatten().any(|m| !m.passed())
}

/// Played bytes that at least one stretch explains.
pub fn covered(stretches: &[Stretch]) -> usize {
    super::union_span(
        stretches
            .iter()
            .map(|s| (s.heard.start as f64, s.heard.end as f64)),
    ) as usize
}

#[cfg(test)]
mod tests {
    use super::super::correlate::testing::{noise, play};
    use super::*;

    const STEP: usize = 4;

    fn listen(played: &[u8], program: Vec<u8>) -> Survey {
        let pcm = play(&Codec::Uint8.decode(played), STEP, 0.5, 11);
        let clock = Clock {
            pcm: &pcm,
            step: STEP as f64,
        };
        survey(&clock, &Program::new(program))
    }

    #[test]
    fn maps_both_spliced_stretches_and_rejects_their_decoys() {
        let program = noise(260_000, 7);
        let foreign = noise(60_000, 99);
        let played = [
            &program[150_001..220_001],
            &foreign[..],
            &program[20_000..90_000],
        ]
        .concat();
        let found = listen(&played, program);
        assert_eq!(found.stretches.len(), 2);
        let expected = [
            (0..70_000, 150_001..220_001),
            (130_000..200_000, 20_000..90_000),
        ];
        for (stretch, (heard, bytes)) in found.stretches.iter().zip(expected) {
            // One stray byte can look right by chance, but a run of eight cannot.
            assert!(stretch.heard.start.abs_diff(heard.start) < 8, "{stretch:?}");
            assert!(stretch.heard.end.abs_diff(heard.end) < 8, "{stretch:?}");
            assert_eq!(
                stretch.heard.start + bytes.start,
                stretch.bytes.start + heard.start
            );
            assert!(stretch
                .found
                .shifted
                .iter()
                .all(|s| s.1.fraction_half == 0.0));
            assert_eq!(stretch.found.reversed.fraction_half, 0.0);
        }
        assert!(covered(&found.stretches).abs_diff(140_000) < 32);
    }

    #[test]
    fn foreign_bytes_inside_a_stretch_are_not_claimed() {
        let program = noise(260_000, 7);
        let mut played = program[20_000..220_000].to_vec();
        played[90_000..100_000].copy_from_slice(&noise(10_000, 99));
        let found = listen(&played, program);
        assert_eq!(found.stretches.len(), 2);
        assert!(covered(&found.stretches).abs_diff(190_000) < 32);
    }

    #[test]
    fn a_confirmed_stretch_is_not_found_again() {
        // Hiss over the second half makes the confirmed probes the better seeds.
        let program = noise(260_000, 7);
        let mut played = program[20_000..220_000].to_vec();
        played[60_000..90_000].copy_from_slice(&noise(30_000, 99));
        for (i, hiss) in noise(110_000, 5).into_iter().enumerate() {
            let byte = &mut played[90_000 + i];
            *byte = byte.midpoint(hiss);
        }
        let found = listen(&played, program);
        assert_eq!(found.stretches.len(), 2);
    }

    #[test]
    fn a_repeated_episode_adds_no_distinct_bytes() {
        let twins = Twins {
            pair: (0, 2),
            r: 1.0,
            next_r: 0.0,
        };
        assert_eq!(distinct(&[5, 7, 5], Some(&twins)), 12);
        assert_eq!(distinct(&[5, 7, 5], None), 17);
    }

    #[test]
    fn unrelated_program_explains_nothing() {
        let found = listen(&noise(120_000, 99), noise(260_000, 7));
        assert!(found.stretches.is_empty());
    }

    #[test]
    fn lookalike_pointer_tables_explain_nothing() {
        let table = |seed| -> Vec<u8> {
            noise(120_000, seed)
                .chunks_exact(8)
                .flat_map(|x| [x[0], x[1], x[2], 0x80, 1, 0, 0, 0])
                .collect()
        };
        let found = listen(&table(99), table(7));
        assert!(found.strongest_probe_r > 0.5);
        assert!(found.stretches.is_empty());
    }

    #[test]
    fn rival_build_with_shared_code_fails_past_the_seed() {
        let program = noise(260_000, 7);
        let played = &program[50_000..130_000];
        let pcm = play(&Codec::Uint8.decode(played), STEP, 0.5, 11);
        let clock = Clock {
            pcm: &pcm,
            step: STEP as f64,
        };
        let found = survey(&clock, &Program::new(program.clone()));
        let stretch = &found.stretches[0];
        let mut rival = noise(260_000, 5);
        let shared = stretch.found.seed.offset..stretch.found.seed.offset + SEED_BYTES;
        rival[shared.clone()].copy_from_slice(&program[shared]);
        let lost = challenge(&clock, &Program::new(rival), stretch).unwrap();
        assert!(lost.seed.r > 0.8);
        assert!(!lost.passed());
        let kept = challenge(&clock, &Program::new(program), stretch).unwrap();
        assert!(kept.passed());
        assert!(beaten(&[Some(kept.clone()), Some(lost.clone())]));
        assert!(!beaten(&[Some(kept)]));
        assert!(!beaten(&[Some(lost), None]));
    }

    #[test]
    fn whole_episode_strides_are_cuts_and_near_misses_are_not() {
        let at = |offset: i64| {
            let peak = Peak {
                offset: 0,
                r: 1.0,
                runner_up: 0.0,
                runner_up_offset: 0,
            };
            let found = Match {
                offset,
                phase: 0.0,
                seed: peak,
                held_out: Default::default(),
                shifted: [-2, -1, 1, 2].map(|by| (by, Default::default())),
                elsewhere: Default::default(),
                reversed: Default::default(),
            };
            Survey {
                stretches: vec![Stretch {
                    heard: 0..1,
                    bytes: 0..1,
                    seed: 0..1,
                    found,
                }],
                ..Survey::default()
            }
        };
        let cut = |from, to, missing| Cut { from, to, missing };
        assert_eq!(cuts(&[at(900_005), at(5)]), [cut(1, 0, 0)]);
        assert_eq!(cuts(&[at(5), at(7), at(1_800_005)]), [cut(0, 2, 1)]);
        assert!(cuts(&[at(5), at(900_006)]).is_empty());
    }

    #[test]
    fn repeated_episode_is_the_closest_pair() {
        let sound = |seed| Codec::Uint8.decode(&noise(5_000, seed));
        let found = twins(&[sound(1), sound(2), sound(3), sound(2)]).unwrap();
        assert_eq!(found.pair, (1, 3));
        assert!(found.r > 0.999 && found.next_r < 0.1);
        assert!(twins(&[sound(1), sound(2), sound(3)]).is_none());
        assert!(twins(&[sound(1), sound(2), sound(1), sound(2)]).is_none());
    }
}
