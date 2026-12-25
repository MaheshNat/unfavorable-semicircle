use super::correlate::{self, Clock, Codec, Match, Reference, SEED_BYTES};
use super::HALF;
use crate::error::{Result, UfscError};
use crate::signal;
use rayon::prelude::*;
use serde::Serialize;
use std::ops::Range;

const BYTE_RATE: u32 = 180;
/// The matcher tries eighths of a byte. At this rate each one is a real sample,
/// and nothing is lost because the sound stops below 180 Hz.
pub const RATE: u32 = 8 * BYTE_RATE;
const STEP: f64 = 8.0;
/// Far enough in to skip headers and padding, yet inside the shortest slice.
pub const SEED_AT: usize = 900_000;
/// 100 seconds. Long enough that only solid padding leaves a window silent.
const WINDOW: usize = 100 * BYTE_RATE as usize;
/// Lengths checked at each end. The short ones notice a few missing bytes, and
/// the long ones make it harder for other sound to match by luck.
const ENDS: [i64; 4] = [4, 8, 16, 32];
/// Where LOCUS 2, 14 and 6 meet, any level from a twentieth to a fifth of the
/// usual loudness finds the same edges within half a byte. This is the middle.
const QUIET: f64 = 0.1;

/// A publisher's file, read as inverted A-law sound.
pub struct Binary {
    reference: Reference,
}

impl Binary {
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            reference: Reference::new(bytes, Codec::Alaw),
        }
    }

    pub fn len(&self) -> usize {
        self.reference.bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.reference.bytes().is_empty()
    }
}

/// One stretch of sound placed in a file.
#[derive(Clone, Debug, Serialize)]
pub struct Slice {
    /// File position when the stretch starts. Cuts can fall inside a byte.
    pub start: f64,
    pub end: f64,
    pub windows: usize,
    pub weakest_window_r: f64,
    /// The worst of a few short runs at each end. A long window would hide them.
    pub first_bytes_r: f64,
    pub last_bytes_r: f64,
    pub found: Match,
}

impl Slice {
    /// A skipped or repeated byte breaks every window after it.
    pub fn passed(&self) -> bool {
        self.found.passed() && self.windows > 0 && self.weakest_window_r >= HALF
    }

    /// A decoy really was compared, and kept less than half of the true score.
    pub fn rejected(&self, real: &Self) -> bool {
        let score = self.found.held_out;
        score.blocks > 0 && score.median_r.abs() < HALF * real.found.held_out.median_r
    }

    /// The match holds right up to both ends of the stretch.
    pub fn sharp(&self) -> bool {
        self.first_bytes_r >= HALF && self.last_bytes_r >= HALF
    }
}

/// When the sound starts and stops, in bytes played since the recording began.
/// A nearly silent byte right at a cut cannot be told from the silence beyond it.
pub fn heard(pcm: &[f32]) -> Result<Range<f64>> {
    let level = QUIET * loudness(pcm);
    let loud = |x: &f32| f64::from(x.abs()) > level;
    match (pcm.iter().position(loud), pcm.iter().rposition(loud)) {
        (Some(first), Some(last)) => Ok((first as f64 - 0.5) / STEP..(last as f64 + 0.5) / STEP),
        _ => Err(UfscError::Calibration("the recording is silent".into())),
    }
}

fn loudness(pcm: &[f32]) -> f64 {
    let power = pcm.par_iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    (power / pcm.len().max(1) as f64).sqrt()
}

/// Finds one stretch without hints from a single seed, then checks all of it.
pub fn place(pcm: &[f32], stretch: &Range<f64>, seed_at: usize, file: &Binary) -> Result<Slice> {
    let clock = Clock { pcm, step: STEP };
    // Rounding keeps the first byte when the sampled middle falls just early.
    let span = stretch.start.max(0.0).round() as usize..stretch.end.max(0.0).round() as usize;
    let seed = span.start + seed_at..span.start + seed_at + SEED_BYTES;
    let found = correlate::verify(&clock, span.clone(), seed, &file.reference)?;

    let ticks = clock.ticks(found.phase);
    let at = |tick: usize| tick as i64 + found.offset;
    let from = at(span.start).max(0);
    let to = at(span.end.min(ticks.len())).min(file.len() as i64);
    let level = QUIET * loudness(pcm);
    let agreement = |window: Range<i64>| {
        let audio =
            ticks.get(index(window.start - found.offset)?..index(window.end - found.offset)?)?;
        let byte_range = index(window.start)?..index(window.end)?;
        let bytes = file.reference.bytes().get(byte_range.clone())?;
        // A constant run plays as silence. Anything louder is not this file.
        if bytes.iter().all(|b| *b == bytes[0]) {
            return (loudness(audio) > level).then_some(0.0);
        }
        let samples = file.reference.samples().get(byte_range)?;
        let r = signal::pearson_r(audio, samples);
        Some(found.seed.r.signum() * r)
    };
    let rs = windows(from..to).filter_map(agreement).collect::<Vec<_>>();
    let worst = |end: &dyn Fn(i64) -> Range<i64>| {
        let rs = ENDS.iter().map(|&n| agreement(end(n)).unwrap_or(0.0));
        rs.fold(1.0, f64::min)
    };
    let first_bytes_r = worst(&|n| from..from + n);
    let last_bytes_r = worst(&|n| to - n..to);
    // The matcher samples the middle of each byte.
    let origin = found.offset as f64 - found.phase + 0.5;
    Ok(Slice {
        start: stretch.start + origin,
        end: stretch.end + origin,
        windows: rs.len(),
        weakest_window_r: rs.iter().copied().fold(1.0, f64::min),
        first_bytes_r,
        last_bytes_r,
        found,
    })
}

/// Finds a whole file inside a longer recording. Returns when it would play.
pub fn locate(pcm: &[f32], file: &Binary) -> Result<Range<f64>> {
    let clock = Clock { pcm, step: STEP };
    let at = file.len() / 2;
    let template = file
        .reference
        .samples()
        .get(at..at + SEED_BYTES)
        .unwrap_or_default();
    (0..STEP as usize)
        .filter_map(|i| {
            let phase = i as f64 / STEP;
            let peak = correlate::search(template, &clock.ticks(phase))?;
            Some((peak.r.abs(), peak.offset as f64 + phase - 0.5 - at as f64))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, start)| start..start + file.len() as f64)
        .ok_or(UfscError::InsufficientSamples {
            required: SEED_BYTES * STEP as usize,
            actual: pcm.len(),
        })
}

/// Splits a range evenly, so no short tail is judged on a few bytes.
fn windows(range: Range<i64>) -> impl Iterator<Item = Range<i64>> {
    let len = (range.end - range.start).max(0);
    let count = (len / WINDOW as i64).max(1);
    (0..count).map(move |i| range.start + i * len / count..range.start + (i + 1) * len / count)
}

fn index(at: i64) -> Option<usize> {
    usize::try_from(at).ok()
}

#[cfg(test)]
pub mod testing {
    use super::*;
    use crate::verify::correlate::testing::noise;

    pub fn binary(len: usize, seed: u64) -> Binary {
        Binary::new(noise(len, seed))
    }

    /// Random bytes with loud ones either side of each cut, so it can be heard.
    pub fn cut_binary(len: usize, seed: u64, cuts: &[usize]) -> Binary {
        let mut bytes = noise(len, seed);
        for &cut in cuts {
            bytes[cut - 2..cut + 2].copy_from_slice(&[0x2a, 0xaa, 0x2a, 0xaa]);
        }
        Binary::new(bytes)
    }

    pub fn bytes(file: &Binary, range: Range<usize>) -> &[u8] {
        &file.reference.bytes()[range]
    }

    /// Plays bytes as upside-down A-law pulses, with silence on both sides.
    pub fn play(bytes: &[u8]) -> Vec<f32> {
        let steps = STEP as usize;
        let pulse = |i: usize| (std::f32::consts::PI * (i as f32 + 0.5) / STEP as f32).sin();
        let hiss = noise(bytes.len() * steps, 77);
        let mut pcm = vec![0.0; 13 * steps];
        for (at, level) in Codec::Alaw.decode(bytes).into_iter().enumerate() {
            pcm.extend((0..steps).map(|i| {
                let hiss = (f32::from(hiss[at * steps + i]) - 128.0) / 12_800.0;
                -level / 32_768.0 * pulse(i) + hiss
            }));
        }
        pcm.extend(vec![0.0; 7 * steps]);
        pcm
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{binary, bytes, cut_binary, play};
    use super::*;

    fn placed(played: &[u8], file: &Binary) -> Slice {
        let pcm = play(played);
        place(&pcm, &heard(&pcm).unwrap(), 5_000, file).unwrap()
    }

    #[test]
    fn a_slice_is_found_with_both_of_its_ends() {
        let file = cut_binary(150_000, 3, &[40_000, 100_000]);
        let slice = placed(bytes(&file, 40_000..100_000), &file);
        assert!(slice.passed(), "{slice:?}");
        assert!(slice.found.seed.r < 0.0, "the sound is upside down");
        assert!((slice.start - 40_000.0).abs() <= 1.0, "{}", slice.start);
        assert!((slice.end - 100_000.0).abs() <= 1.0, "{}", slice.end);
    }

    #[test]
    fn one_missing_or_repeated_byte_inside_a_slice_fails() {
        let file = binary(150_000, 3);
        for resume in [89_999, 90_001] {
            let mut spliced = bytes(&file, 40_000..90_000).to_vec();
            spliced.extend(bytes(&file, resume..100_000));
            let slice = placed(&spliced, &file);
            assert!(!slice.passed(), "resumed at {resume}: {slice:?}");
        }
    }

    #[test]
    fn another_file_fails() {
        let played = binary(60_000, 4);
        let slice = placed(bytes(&played, 0..60_000), &binary(150_000, 3));
        let file = binary(150_000, 3);
        let real = placed(bytes(&file, 40_000..100_000), &file);
        assert!(!slice.passed() && slice.rejected(&real));
    }

    #[test]
    fn a_decoy_that_keeps_half_the_true_score_is_not_rejected() {
        let file = binary(150_000, 3);
        let sound = play(bytes(&file, 40_000..100_000));
        // Random sound mixed over the file lowers its score without moving it.
        let mixed = |share: f32| {
            let other = play(bytes(&binary(60_000, 8), 0..60_000));
            let pcm: Vec<f32> = sound
                .iter()
                .zip(other)
                .map(|(x, y)| x + share * y)
                .collect();
            place(&pcm, &(13.0..60_013.0), 5_000, &file).unwrap()
        };
        let (real, partial) = (mixed(1.0), mixed(2.0));
        assert!(partial.found.held_out.median_r < HALF);
        assert!(!partial.rejected(&real), "{partial:?}");
    }

    #[test]
    fn padding_is_not_counted_as_a_mismatch() {
        let mut raw = bytes(&binary(150_000, 3), 0..150_000).to_vec();
        raw[58_000..76_000].fill(0);
        let file = Binary::new(raw);
        // The middle window plays nothing but padding.
        let mut pcm = play(bytes(&file, 40_000..94_000));
        let quiet = (13 + 18_000) * 8..(13 + 36_000) * 8;
        pcm[quiet].fill(0.0);
        let slice = place(&pcm, &(13.0..54_013.0), 5_000, &file).unwrap();
        assert!(slice.passed(), "{slice:?}");
        assert_eq!(slice.windows, 2);

        // The same padding with other sound playing over it.
        let other = play(bytes(&binary(18_000, 9), 0..18_000));
        pcm[(13 + 18_000) * 8..(13 + 36_000) * 8]
            .copy_from_slice(&other[13 * 8..(13 + 18_000) * 8]);
        let slice = place(&pcm, &(13.0..54_013.0), 5_000, &file).unwrap();
        assert!(!slice.passed());
    }

    #[test]
    fn silence_has_no_edges() {
        assert!(heard(&[0.0; 100]).is_err());
    }
}
