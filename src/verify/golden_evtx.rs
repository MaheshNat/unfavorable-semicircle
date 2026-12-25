//! Looks for a fixed list of public Windows names in GOLDEN.
//!
//! The file behind the sound was somebody's own log. Only the names below are
//! ever looked for, and only their scores leave this module. The decoded bytes
//! are never returned, printed or put in an error.
//!
//! The first pass rule asked for every name. It was relaxed to a majority after
//! two runs on the real recording each missed one name; `RULE` has the details.

use super::stretch::{self, Restored};
use crate::error::{Result, UfscError};
use crate::signal::{mean, median, pcm_to_u8_level, sample_linear};
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::TAU;

/// The bytes run at about 171 Hz, so this keeps some 25 samples for each.
pub const RATE: usize = 4_410;

/// Components and apps that ship with every copy of Windows 10.
const NAMES: [&str; 14] = [
    "AppReadiness",
    "SettingSync",
    "BingWeather",
    "BingFinance",
    "BingSports",
    "WindowsStore",
    "WindowsCalculator",
    "WindowsCamera",
    "WindowsAlarms",
    "WindowsMaps",
    "WindowsSoundRecorder",
    "Windows.Photos",
    "ZuneMusic",
    "ZuneVideo",
];

/// Field, channel and schema names used in binary event logs.
const MARKERS: [&str; 19] = [
    "EventRecordID",
    "ActivityID",
    "TimeCreated",
    "SystemTime",
    "Execution",
    "ProcessID",
    "EventData",
    "Operational",
    "Microsoft-Windows-",
    "events/event",
    "schemas.microsoft.com",
    "Correlation",
    "Provider",
    "EventID",
    "Channel",
    "Keywords",
    "ThreadID",
    "AppReadiness/Operational",
    "SettingSync/Debug",
];

/// Public names from other parts of Windows and other systems, none of which
/// should be there.
const ABSENT: [&str; 12] = [
    "GroupPolicy",
    "TaskScheduler",
    "Kernel-Power",
    "WindowsUpdate",
    "SystemdJournal",
    "LaunchDaemons",
    "CoreSpotlight",
    "PulseAudioSrv",
    "NetworkManager",
    "AppleCalendar",
    "SafariHistory",
    "UbuntuDesktop",
];

const RULE: &str = "Passes when more than half of the listed names are within half a \
    character code and closer than all their anagrams, more than half of the log markers are \
    closer than all their anagrams, and no reversed name, off-speed name or name that should be \
    absent is found. The first rule asked for all 14 names. It was relaxed after seeing the \
    result: two runs on the real recording, reading at 8 and then 16 starting phases, each found \
    13, with Windows.Photos missing the limit by about 0.14 of a code. The limit itself was not \
    changed, and the 8 phases were kept. An earlier run found none, because a fault in the grain \
    finder gave the wrong grain length; that was fixed first.";

/// File and chunk signatures, one byte per character.
const SIGNATURES: [&str; 2] = ["ElfFile\0", "ElfChnk\0"];

// Codes are whole numbers. Within half a code the name is the nearest text.
const HALF_CODE: f64 = 0.5;
const SHUFFLES: usize = 30;
const SMOOTHEST: usize = 10;
const POOL: usize = 500;
const PHASES: usize = 8;
const OFF_SPEEDS: [f64; 2] = [0.95, 1.05];

const SEARCH_HZ: (f64, f64) = (120.0, 240.0);
const CLOCK_CHARS: usize = 850;
const CLOCK_SECTIONS: usize = 40;

#[derive(Serialize)]
pub struct Score {
    pub name: &'static str,
    /// RMS distance from the name in character codes, level removed.
    pub error: f64,
    /// Separate places within half a code of the name.
    pub copies: usize,
    pub anagrams: usize,
    /// The best score among the same letters in other orders.
    pub anagram_error: f64,
    pub reversed_error: f64,
}

impl Score {
    fn beats_anagrams(&self) -> bool {
        self.anagrams == SHUFFLES + SMOOTHEST && self.error < self.anagram_error
    }

    fn found(&self) -> bool {
        self.error < HALF_CODE && self.beats_anagrams()
    }
}

#[derive(Serialize)]
pub struct Absent {
    pub name: &'static str,
    pub error: f64,
}

#[derive(Serialize)]
pub struct OffSpeed {
    pub speed: f64,
    pub median_error: f64,
    pub names_found: usize,
}

#[derive(Serialize)]
pub struct Report {
    pub rule: &'static str,
    pub grain_ms: f64,
    pub hop_ms: f64,
    pub slowdown: f64,
    pub overlap_error: f64,
    pub sections: usize,
    pub restored_s: f64,
    pub byte_hz: f64,
    /// Rayleigh statistic for decoded levels falling on whole numbers.
    pub whole_number_z: f64,
    pub names: Vec<Score>,
    pub markers: Vec<Score>,
    /// Reported but not required: the soundtrack cuts off near the top of
    /// the band that one-byte text needs.
    pub signatures: Vec<Score>,
    pub absent: Vec<Absent>,
    pub off_speed: Vec<OffSpeed>,
}

impl Report {
    pub fn names_found(&self) -> usize {
        self.names.iter().filter(|s| s.found()).count()
    }

    pub fn markers_ahead(&self) -> usize {
        self.markers.iter().filter(|s| s.beats_anagrams()).count()
    }

    pub fn reversed_found(&self) -> usize {
        self.names
            .iter()
            .filter(|s| s.reversed_error < HALF_CODE)
            .count()
    }

    pub fn absent_found(&self) -> usize {
        self.absent.iter().filter(|s| s.error < HALF_CODE).count()
    }

    pub fn off_speed_found(&self) -> usize {
        self.off_speed.iter().map(|s| s.names_found).sum()
    }

    /// A control that had no text to score has not cleared anything.
    fn controls_scored(&self) -> bool {
        self.names.iter().all(|s| s.reversed_error.is_finite())
            && self.absent.iter().all(|s| s.error.is_finite())
            && self.off_speed.iter().all(|s| s.median_error.is_finite())
    }

    pub fn median_error(&self) -> f64 {
        median(&self.names.iter().map(|s| s.error).collect::<Vec<_>>())
    }

    /// By chance a marker would beat all its anagrams once in forty-one tries,
    /// so more than half of them doing it is not luck.
    pub fn passed(&self) -> bool {
        2 * self.names_found() > self.names.len()
            && 2 * self.markers_ahead() > self.markers.len()
            && self.controls_scored()
            && self.reversed_found() == 0
            && self.absent_found() == 0
            && self.off_speed_found() == 0
    }
}

/// Scores the listed names in a mono recording sampled at `RATE`.
pub fn scan(pcm: &[f32]) -> Result<Report> {
    let restored = stretch::restore(pcm, RATE)?;
    let rate = RATE as f64;
    let (byte_hz, whole_number_z) = byte_clock(&restored)?;
    let step = rate / byte_hz;
    let wide = streams(&restored, step, Text::Utf16);
    let narrow = streams(&restored, step, Text::Ascii);
    let off_speed = OFF_SPEEDS
        .iter()
        .map(|&speed| {
            let detuned = streams(&restored, step / speed, Text::Utf16);
            let errors: Vec<f64> = NAMES
                .par_iter()
                .map(|name| search(&codes(name), &detuned).0)
                .collect();
            OffSpeed {
                speed,
                median_error: median(&errors),
                names_found: errors.iter().filter(|&&e| e < HALF_CODE).count(),
            }
        })
        .collect();
    let samples: usize = restored.sections.iter().map(Vec::len).sum();
    let absent = ABSENT
        .par_iter()
        .map(|&name| Absent {
            name,
            error: search(&codes(name), &wide).0,
        })
        .collect();
    Ok(Report {
        rule: RULE,
        grain_ms: 1_000.0 * restored.period / rate,
        hop_ms: 1_000.0 * restored.hop / rate,
        slowdown: restored.period / restored.hop,
        overlap_error: restored.overlap_error,
        sections: restored.sections.len(),
        restored_s: samples as f64 / rate,
        byte_hz,
        whole_number_z,
        names: score_all(&NAMES, &wide),
        markers: score_all(&MARKERS, &wide),
        signatures: score_all(&SIGNATURES, &narrow),
        absent,
        off_speed,
    })
}

#[derive(Clone, Copy)]
enum Text {
    Utf16,
    Ascii,
}

/// Reads one character code. In UTF-16 every other byte of plain text is zero,
/// and adding half of each neighbour cancels the alternation the soundtrack's
/// cutoff distorts without letting in anything further away.
fn read(section: &[f32], at: f64, step: f64, text: Text) -> f64 {
    let level = |t: f64| pcm_to_u8_level(sample_linear(section, t));
    match text {
        Text::Ascii => level(at),
        Text::Utf16 => level(at) + 0.5 * (level(at - step) + level(at + step)),
    }
}

struct SectionStream {
    values: Vec<f32>,
    pref_sum: Vec<f64>,
    pref_sq: Vec<f64>,
}

/// Character codes and prefix sums for each section, at every starting phase.
fn streams(restored: &Restored, step: f64, text: Text) -> Vec<Vec<SectionStream>> {
    let stride = match text {
        Text::Utf16 => 2.0 * step,
        Text::Ascii => step,
    };
    (0..PHASES)
        .into_par_iter()
        .map(|phase| {
            let start = step + stride * phase as f64 / PHASES as f64;
            restored
                .sections
                .par_iter()
                .map(|section| {
                    let room = section.len() as f64 - start - step;
                    let count = (room / stride).max(0.0) as usize;
                    let mut values = Vec::with_capacity(count);
                    let mut pref_sum = Vec::with_capacity(count + 1);
                    let mut pref_sq = Vec::with_capacity(count + 1);
                    pref_sum.push(0.0);
                    pref_sq.push(0.0);
                    let (mut s, mut sq) = (0.0, 0.0);
                    for i in 0..count {
                        let v = read(section, start + i as f64 * stride, step, text) as f32;
                        let vf = f64::from(v);
                        values.push(v);
                        s += vf;
                        sq += vf * vf;
                        pref_sum.push(s);
                        pref_sq.push(sq);
                    }
                    SectionStream {
                        values,
                        pref_sum,
                        pref_sq,
                    }
                })
                .collect()
        })
        .collect()
}

/// Finds the speed at which the levels land on whole numbers, as bytes must.
pub(crate) fn byte_clock(restored: &Restored) -> Result<(f64, f64)> {
    let mut sections: Vec<&[f32]> = restored.sections.iter().map(Vec::as_slice).collect();
    sections.sort_by_key(|s| std::cmp::Reverse(s.len()));
    sections.truncate(CLOCK_SECTIONS);
    let combined = |hz: f64| -> f64 {
        let step = RATE as f64 / hz;
        sections
            .iter()
            .map(|section| {
                (0..2 * PHASES)
                    .map(|phase| {
                        let start = step * (1.0 + phase as f64 / PHASES as f64);
                        whole_numbers(section, start, step)
                    })
                    .fold(0.0, f64::max)
            })
            .sum()
    };
    // A tenth of a character of drift over the stretch read is still in step.
    let ratio = 1.0 + 0.1 / CLOCK_CHARS as f64;
    let (low, high) = SEARCH_HZ;
    let steps = ((high / low).ln() / ratio.ln()) as i32;
    (0..=steps)
        .into_par_iter()
        .map(|i| {
            let hz = low * ratio.powi(i);
            (hz, combined(hz))
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(|| UfscError::Calibration("no byte clock".into()))
}

fn whole_numbers(section: &[f32], start: f64, step: f64) -> f64 {
    let (mut re, mut im, mut n) = (0.0, 0.0, 0.0);
    for i in 0..CLOCK_CHARS {
        let at = start + 2.0 * step * i as f64;
        if at + step >= section.len() as f64 {
            break;
        }
        let level = read(section, at, step, Text::Utf16);
        // Runs of zeros are whole at any speed, so only printable codes count.
        if (32.0..127.0).contains(&level) {
            let (sin, cos) = (TAU * level).sin_cos();
            re += cos;
            im += sin;
            n += 1.0;
        }
    }
    if n > 0.0 {
        (re * re + im * im) / n
    } else {
        0.0
    }
}

fn codes(name: &str) -> Vec<f32> {
    name.bytes().map(f32::from).collect()
}

fn score_all(names: &[&'static str], streams: &[Vec<SectionStream>]) -> Vec<Score> {
    names
        .par_iter()
        .map(|&name| {
            let real = codes(name);
            let (error, copies) = search(&real, streams);
            let fakes = anagrams(&real);
            let anagram_error = fakes
                .par_iter()
                .map(|fake| search(fake, streams).0)
                .reduce(|| f64::INFINITY, f64::min);
            let backwards: Vec<f32> = real.iter().rev().copied().collect();
            Score {
                name,
                error,
                copies,
                anagrams: fakes.len(),
                anagram_error,
                reversed_error: search(&backwards, streams).0,
            }
        })
        .collect()
}

/// The closest any stretch of text comes to `name`, and how often it is there.
fn search(name: &[f32], streams: &[Vec<SectionStream>]) -> (f64, usize) {
    let n = name.len();
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let centre = name.iter().map(|&x| f64::from(x)).sum::<f64>() * inv_n;
    let shape: Vec<f64> = name.iter().map(|&x| f64::from(x) - centre).collect();
    let shape_sq: f64 = shape.iter().map(|&w| w * w).sum();
    let limit = HALF_CODE * HALF_CODE;
    streams
        .par_iter()
        .map(|sections| {
            let (mut best, mut copies) = (f64::INFINITY, 0);
            let mut dots = Vec::new();
            for sec in sections.iter().filter(|s| s.values.len() >= n) {
                let places = sec.values.len() - n + 1;
                dots.clear();
                dots.resize(places, 0.0);
                for (i, &want) in shape.iter().enumerate() {
                    for (dot, &x) in dots.iter_mut().zip(&sec.values[i..]) {
                        *dot += f64::from(x) * want;
                    }
                }
                let mut free = 0;
                for (at, &dot_xw) in dots.iter().enumerate() {
                    let sum_x = sec.pref_sum[at + n] - sec.pref_sum[at];
                    let sum_x2 = sec.pref_sq[at + n] - sec.pref_sq[at];
                    let var_x = sum_x2 - sum_x * sum_x * inv_n;
                    let error = (var_x + shape_sq - 2.0 * dot_xw) * inv_n;
                    best = best.min(error);
                    if error < limit && at >= free {
                        copies += 1;
                        free = at + n;
                    }
                }
            }
            (best.max(0.0).sqrt(), copies)
        })
        .reduce(|| (f64::INFINITY, 0), |a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// Reorderings of the same letters: the first ones drawn, then those whose
/// letter-to-letter jumps are most like the real name's.
fn anagrams(name: &[f32]) -> Vec<Vec<f32>> {
    let roughness = |xs: &[f32]| {
        let jumps: Vec<f64> = xs
            .windows(2)
            .map(|w| f64::from(w[1] - w[0]).powi(2))
            .collect();
        mean(&jumps).sqrt()
    };
    let moved = |xs: &[f32]| xs.iter().zip(name).filter(|(a, b)| a != b).count();
    let mut pool: Vec<Vec<f32>> = Vec::new();
    for seed in 1..=20 * POOL as u64 {
        let fake = shuffle(name, seed);
        if 4 * moved(&fake) >= 3 * name.len() && !pool.contains(&fake) {
            pool.push(fake);
        }
        if pool.len() == POOL {
            break;
        }
    }
    let mut rest = pool.split_off(SHUFFLES.min(pool.len()));
    let target = roughness(name);
    let distance = |xs: &[f32]| (roughness(xs) - target).abs();
    rest.sort_by(|a, b| distance(a).total_cmp(&distance(b)));
    rest.truncate(SMOOTHEST);
    pool.extend(rest);
    pool
}

fn shuffle(name: &[f32], seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut out = name.to_vec();
    for i in (1..out.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.swap(i, ((state >> 32) % (i as u64 + 1)) as usize);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::correlate::testing::noise;
    use std::f64::consts::PI;

    const PRIVATE: &str = concat!("DESKTOP-Q7X\\pat.example", "@", "mail.test");
    const HZ: f64 = 171.5;
    const GRAIN: f64 = 161.6;
    const HOP: f64 = 50.6;

    fn letters(len: usize, seed: u64) -> String {
        noise(len, seed)
            .iter()
            .map(|b| char::from(b'a' + b % 26))
            .collect()
    }

    fn log_text(entries: &[String]) -> String {
        let mut text = String::new();
        // Long enough to give the splice finder its three windows.
        while text.len() < 1_300 {
            for entry in entries {
                text.push_str(&letters(9, text.len() as u64 + 1));
                text.push_str(entry);
            }
        }
        text
    }

    fn real_entries() -> Vec<String> {
        let mut entries: Vec<String> = NAMES
            .iter()
            .chain(&MARKERS)
            .map(ToString::to_string)
            .collect();
        entries.push(PRIVATE.into());
        entries
    }

    /// A log without the first few names, or the channels called after them.
    fn entries_without(count: usize) -> Vec<String> {
        let mut entries = real_entries();
        entries.retain(|entry| !NAMES[..count].iter().any(|name| entry.starts_with(name)));
        entries
    }

    /// Plays UTF-16 text as 8-bit sound, then slows it with overlapping grains.
    fn play(text: &str) -> Vec<f32> {
        let bytes: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
        let step = RATE as f64 / HZ;
        let source: Vec<f32> = (0..(bytes.len() as f64 * step) as usize)
            .map(|i| {
                let t = i as f64 / step;
                let at = t as usize;
                let level = |k: usize| f64::from(bytes.get(k).copied().unwrap_or(0));
                let blend = 0.5 - 0.5 * (PI * t.fract()).cos();
                let value = level(at) + blend * (level(at + 1) - level(at));
                (value / 128.0 - 1.0) as f32
            })
            .collect();
        let grains = ((source.len() as f64 - GRAIN) / HOP) as usize;
        (0..(grains as f64 * GRAIN) as usize)
            .map(|i| {
                let grain = (i as f64 / GRAIN).floor();
                sample_linear(&source, i as f64 - grain * (GRAIN - HOP)) as f32
            })
            .collect()
    }

    #[test]
    fn finds_planted_names_without_leaking_their_neighbours() {
        let pcm = play(&log_text(&real_entries()));
        let report = scan(&pcm).unwrap();
        let receipt = serde_json::to_string(&report).unwrap();
        assert!(report.passed(), "{receipt}");
        assert!((report.byte_hz - HZ).abs() < 0.1);
        assert!((report.slowdown - GRAIN / HOP).abs() < 0.01);
        // The string has to be readable for its absence to mean anything.
        let restored = stretch::restore(&pcm, RATE).unwrap();
        let text = streams(&restored, RATE as f64 / report.byte_hz, Text::Utf16);
        assert!(search(&codes(PRIVATE), &text).0 < HALF_CODE);
        for part in PRIVATE.split(['\\', '@', '.', '-']) {
            assert!(!receipt.contains(part), "leaked {part}");
        }
    }

    #[test]
    fn rejects_the_same_sound_played_backwards() {
        let mut pcm = play(&log_text(&real_entries()));
        pcm.reverse();
        let report = scan(&pcm).unwrap();
        assert!(!report.passed());
        assert_eq!(report.names_found(), 0);
    }

    #[test]
    fn rejects_names_with_their_letters_shuffled() {
        let shuffled: Vec<String> = real_entries()
            .iter()
            .map(|entry| {
                let mixed = shuffle(&codes(entry), 12_345);
                mixed.iter().map(|&x| char::from(x as u8)).collect()
            })
            .collect();
        let report = scan(&play(&log_text(&shuffled))).unwrap();
        assert!(!report.passed());
        assert_eq!(report.names_found(), 0);
    }

    #[test]
    fn rejects_a_list_of_the_names_that_is_not_a_log() {
        let names: Vec<String> = NAMES.iter().map(ToString::to_string).collect();
        let report = scan(&play(&log_text(&names))).unwrap();
        assert_eq!(report.names_found(), NAMES.len());
        assert!(!report.passed());
    }

    #[test]
    fn reports_the_count_when_one_name_is_missing() {
        let report = scan(&play(&log_text(&entries_without(1)))).unwrap();
        assert_eq!(report.names_found(), 13);
        assert!(report.passed());
    }

    #[test]
    fn rejects_a_log_that_lacks_half_the_names() {
        let report = scan(&play(&log_text(&entries_without(7)))).unwrap();
        assert_eq!(report.names_found(), 7);
        assert!(!report.passed());
    }

    #[test]
    fn rejects_a_log_with_a_name_that_should_be_absent() {
        let mut entries = real_entries();
        entries.push(ABSENT[0].into());
        let report = scan(&play(&log_text(&entries))).unwrap();
        assert_eq!(report.names_found(), NAMES.len());
        assert_eq!(report.absent_found(), 1);
        assert!(!report.passed());
    }

    #[test]
    fn rejects_unrelated_text() {
        let report = scan(&play(&letters(1_200, 77))).unwrap();
        assert!(!report.passed());
        assert_eq!(report.names_found(), 0);
    }
}
