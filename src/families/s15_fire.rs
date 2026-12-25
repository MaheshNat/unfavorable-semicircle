use crate::error::{Result, UfscError};
use crate::signal::{median, pearson_r, power_spectrum_fft};
use rayon::prelude::*;
use serde::Serialize;
use std::f64::consts::PI;

const PHASES: usize = 32;
// The best reading is tuned again on a grid this much finer.
const TUNING: usize = 16;
const SINC_HALF: isize = 32;
// The search costs the square of the time it covers. A package opens with
// its header and name table, so the first second is enough to find one, and
// a long recording costs no more than that.
const SEARCH_SECONDS: f64 = 1.0;
// The search reads the nearest point of a copy with this many times the rate.
const OVERSAMPLE: usize = 8;
const LEVELS: usize = 4_096;
// Silence sits at zero and the loudest bytes at one, so an edge between
// them crosses half scale.
const EDGE: f32 = 0.5;
// Printable text starts here, so halfway to it separates text from zeros.
const FIRST_PRINTABLE: u8 = b' ';
// Unreal packages end with this tag, 0x9E2A83C1 in little-endian order.
const PACKAGE_TAG: [u8; 4] = [0xc1, 0x83, 0x2a, 0x9e];

// The one-byte sample formats of a raw import. Wider ones lose their low
// bytes to the audio codec, so a file played that way couldn't be read back.
struct Format {
    name: &'static str,
    play: fn(u8) -> f64,
}
const FORMATS: [Format; 4] = [
    Format {
        name: "unsigned 8-bit",
        play: |b| f64::from(b) / 128.0 - 1.0,
    },
    Format {
        name: "signed 8-bit",
        play: |b| f64::from(b as i8) / 128.0,
    },
    Format {
        name: "mu-law",
        play: mu_law,
    },
    Format {
        name: "A-law",
        play: a_law,
    },
];
const LAYOUTS: [&str; 3] = ["stereo, left first", "stereo, right first", "mono"];
const READINGS: usize = LAYOUTS.len() * FORMATS.len();

// The controls spoil the sound and then get the same search.
#[derive(Clone, Copy)]
enum Sound {
    AsHeard,
    Reversed,
    // Every byte loses its neighbours. One frame wouldn't do, because it
    // restores a file in the other channel order.
    SlippedChannel,
}
const SOUNDS: [Sound; 3] = [Sound::AsHeard, Sound::Reversed, Sound::SlippedChannel];

impl Sound {
    fn spoil<T>(self, left: &mut Vec<T>, right: &mut Vec<T>) {
        match self {
            Self::AsHeard => {}
            Self::Reversed => {
                left.reverse();
                right.reverse();
                std::mem::swap(left, right);
            }
            Self::SlippedChannel => {
                let slip = right.len().min(2);
                right.rotate_left(slip);
            }
        }
    }
}

#[derive(Serialize)]
pub struct Name {
    /// The length prefix as heard.
    pub prefix: u8,
    /// The length measured from the zeros around the text.
    pub length: usize,
    /// The nearest character to each level. Most are a few letters off.
    pub nearest_text: String,
}

#[derive(Clone, Copy, Serialize)]
pub struct Agreement {
    pub clock_hz: f64,
    pub format: &'static str,
    pub layout: &'static str,
    pub names: usize,
    /// Names the search never used. The numbers below come from these.
    pub held_out_names: usize,
    pub prefix_r: f64,
    pub z: f64,
}

/// The four bytes where the sound stops, compared with the package tag.
#[derive(Serialize)]
pub struct Tag {
    pub rms_error: f64,
    /// Other places in the clip that fit the tag at least as well.
    pub places_as_good: usize,
    pub places: usize,
}

const SEARCH_NOTE: &str = "The rule that picks the clock, format and layout was changed twice \
    after seeing this recording. The scored names never take part in the search, but the rule \
    was chosen knowing the expected answer.";

#[derive(Serialize)]
pub struct Package {
    pub search_note: &'static str,
    /// The band holding 99% of the power sets the clocks tried.
    pub bandwidth_hz: f64,
    pub clocks_from_hz: f64,
    pub clocks_to_hz: f64,
    pub clock_step_hz: f64,
    pub bytes_heard: usize,
    pub table: Agreement,
    /// The runner-up among the other sample formats and channel layouts.
    pub best_other_reading: Agreement,
    /// Median miss of the length bytes alone. They are small numbers, and
    /// larger bytes such as the closing tag can miss by more.
    pub median_prefix_miss: f64,
    pub closing_tag: Tag,
    pub reversed_control: Agreement,
    pub slipped_channel_control: Agreement,
    /// Each prefix compared with the length of some other name.
    pub best_mispaired_prefix_r: f64,
    #[serde(skip)]
    pub names: Vec<Name>,
}

impl Package {
    pub fn passed(&self) -> bool {
        let controls = [self.reversed_control, self.slipped_channel_control];
        self.table.z > 5.0
            && self.table.prefix_r > self.best_mispaired_prefix_r
            && controls.iter().all(|c| c.z < 5.0)
            && self.closing_tag.places_as_good == 0
    }
}

fn mu_law(byte: u8) -> f64 {
    let b = !byte;
    let size =
        ((f64::from(b & 15) * 8.0 + 132.0) * f64::from(1u32 << (b >> 4 & 7)) - 132.0) / 32_768.0;
    if b & 128 == 0 {
        size
    } else {
        -size
    }
}

fn a_law(byte: u8) -> f64 {
    let b = byte ^ 0x55;
    let (exponent, fraction) = (b >> 4 & 7, f64::from(b & 15) * 16.0 + 8.0);
    let size = if exponent == 0 {
        fraction
    } else {
        (fraction + 256.0) * f64::from(1u32 << (exponent - 1))
    } / 32_768.0;
    if b & 128 == 0 {
        -size
    } else {
        size
    }
}

fn level(sample: f64) -> usize {
    let scaled = (sample + 1.0) / 2.0 * (LEVELS - 1) as f64;
    scaled.round().clamp(0.0, (LEVELS - 1) as f64) as usize
}

// What one sample format makes of each level.
struct Hearing {
    // The byte that plays closest.
    byte: Vec<u8>,
    // Judged by level and not by byte, because the byte next to zero can be
    // 255, as it is in signed audio.
    zero: Vec<bool>,
}

fn hearing(play: fn(u8) -> f64) -> Hearing {
    let reach = (play(FIRST_PRINTABLE) - play(0)).abs() / 2.0;
    let (byte, zero) = (0..LEVELS)
        .map(|i| {
            let x = i as f64 / (LEVELS - 1) as f64 * 2.0 - 1.0;
            let miss = |b: &u8| (play(*b) - x).abs();
            let byte = (0..=u8::MAX).min_by(|a, b| miss(a).total_cmp(&miss(b)));
            (byte.unwrap_or(0), miss(&0) < reach)
        })
        .unzip();
    Hearing { byte, zero }
}

fn sample_sinc(xs: &[f32], t: f64) -> f64 {
    let center = t.floor() as isize;
    (center - SINC_HALF + 1..=center + SINC_HALF)
        .filter_map(|i| {
            let x = f64::from(*xs.get(usize::try_from(i).ok()?)?);
            let d = t - i as f64;
            let sinc = if d.abs() < 1e-9 {
                1.0
            } else {
                (PI * d).sin() / (PI * d)
            };
            Some(x * sinc * (0.5 + 0.5 * (PI * d / SINC_HALF as f64).cos()))
        })
        .sum()
}

// A name table stores a four-byte length, the text and a zero. Between two
// names that leaves a zero, the length, and the length's three high zeros.
// Bit k of each word says whether stream k has a zero there. Calls back with
// the stream and the zeros before and after each name.
fn each_name(words: &[u32], mut found: impl FnMut(usize, usize, usize)) {
    let mut open = 0u32;
    let mut gaps = [0u32; 5];
    let mut last = [0usize; u32::BITS as usize];
    for (i, &zero) in words.iter().enumerate() {
        open |= gaps[i % 5];
        let gap = if i > 0 && i + 5 < words.len() {
            !words[i - 1] & zero & words[i + 2] & words[i + 3] & words[i + 4] & !words[i + 5]
        } else {
            0
        };
        gaps[i % 5] = gap;
        let mut left = gap;
        while left != 0 {
            let stream = left.trailing_zeros() as usize;
            if open >> stream & 1 == 1 {
                found(stream, last[stream], i);
            }
            last[stream] = i;
            left &= left - 1;
        }
        open &= !zero;
    }
}

fn names(levels: &[usize], hearing: &Hearing) -> Vec<Name> {
    let words: Vec<u32> = levels.iter().map(|&l| hearing.zero[l].into()).collect();
    let bytes: Vec<u8> = levels.iter().map(|&l| hearing.byte[l]).collect();
    let mut names = Vec::new();
    each_name(&words, |_, start, end| {
        let text = &bytes[start + 5..end];
        names.push(Name {
            prefix: bytes[start + 1],
            length: text.len() + 1,
            nearest_text: text.iter().map(|&b| char::from(b.clamp(32, 126))).collect(),
        });
    });
    names
}

// How much better the prefixes predict the lengths than their average does.
// Loose matches turn up in any data, but their prefixes don't fit.
#[derive(Clone, Copy, Default)]
struct Evidence {
    seen: usize,
    sum: f64,
    squares: f64,
    misses: f64,
    count: f64,
}

impl Evidence {
    // Only every other name helps to choose. The rest are kept for the score.
    fn add(&mut self, prefix: u8, length: usize) {
        if self.seen % 2 == 0 {
            let length = length as f64;
            self.count += 1.0;
            self.sum += length;
            self.squares += length * length;
            // Count round the byte, so 255 sits next to zero.
            let miss = (length - f64::from(prefix)).rem_euclid(256.0);
            self.misses += miss.min(256.0 - miss).powi(2);
        }
        self.seen += 1;
    }

    fn weight(&self) -> f64 {
        if self.count < 3.0 {
            return 0.0;
        }
        let spread = self.squares - self.sum * self.sum / self.count;
        // One byte step is the finest miss that means anything.
        0.5 * self.count * ((spread + self.count) / (self.misses + self.count)).ln()
    }
}

struct Clip<'a> {
    left: &'a [f32],
    right: &'a [f32],
    rate: f64,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy)]
struct Clock {
    hz: f64,
    // Where the first frame falls, as a share of a frame.
    phase: f64,
}

#[derive(Clone, Copy)]
struct Found {
    weight: f64,
    clock: Clock,
}

impl Clip<'_> {
    fn times(&self, clock: Clock) -> impl Iterator<Item = f64> {
        let step = self.rate / clock.hz;
        let (first, end) = (self.start as f64 + step * clock.phase, self.end as f64);
        (0..)
            .map(move |i| first + f64::from(i) * step)
            .take_while(move |t| *t <= end)
    }

    fn levels(&self, clock: Clock, sound: Sound, layout: usize) -> Vec<usize> {
        let read =
            |xs: &[f32]| -> Vec<f64> { self.times(clock).map(|t| sample_sinc(xs, t)).collect() };
        let (mut left, mut right) = (read(self.left), read(self.right));
        sound.spoil(&mut left, &mut right);
        let cap = if layout < 2 {
            left.len() * 2
        } else {
            left.len()
        };
        let mut out = Vec::with_capacity(cap);
        match layout {
            0 => {
                for (&l, &r) in left.iter().zip(&right) {
                    out.push(level(l));
                    out.push(level(r));
                }
            }
            1 => {
                for (&l, &r) in left.iter().zip(&right) {
                    out.push(level(r));
                    out.push(level(l));
                }
            }
            _ => {
                for (&l, &r) in left.iter().zip(&right) {
                    out.push(level(0.5 * (l + r)));
                }
            }
        }
        out
    }
}

// Scored on the names that had no part in choosing the reading.
fn agreement(clock_hz: f64, reading: usize, names: &[Name]) -> Agreement {
    let (heard, measured) = held_out(names);
    let prefix_r = pearson_r(&heard, &measured);
    let freedom = heard.len().saturating_sub(3) as f64;
    Agreement {
        clock_hz,
        format: FORMATS[reading % FORMATS.len()].name,
        layout: LAYOUTS[reading / FORMATS.len()],
        names: names.len(),
        held_out_names: heard.len(),
        prefix_r,
        z: prefix_r.clamp(-0.999_999, 0.999_999).atanh() * freedom.sqrt(),
    }
}

fn held_out(names: &[Name]) -> (Vec<f64>, Vec<f64>) {
    let kept = names.iter().skip(1).step_by(2);
    kept.map(|n| (f64::from(n.prefix), n.length as f64)).unzip()
}

// Width of the band that holds 99% of the power, counted from zero.
fn bandwidth(left: &[f32], right: &[f32], rate: f64) -> f64 {
    let power = |xs: &[f32]| power_spectrum_fft(&xs.iter().map(|&x| x.into()).collect::<Vec<_>>());
    let ((mut total, n_fft), (other, _)) = (power(left), power(right));
    for (a, b) in total.iter_mut().zip(other) {
        *a += b;
    }
    let goal = 0.99 * total.iter().sum::<f64>();
    let mut sum = 0.0;
    let bin = total.iter().position(|p| {
        sum += p;
        sum >= goal
    });
    bin.unwrap_or(0) as f64 * rate / n_fft.max(1) as f64
}

// Reads every clock and phase in all formats and layouts at once. Returns
// the best clock for each sound and reading, judged by half of the names.
fn sweep(clip: &Clip, clocks: &[Clock], hearings: &[Hearing]) -> Vec<Found> {
    struct Scratch {
        base_l: Vec<usize>,
        base_r: Vec<usize>,
        l: Vec<usize>,
        r: Vec<usize>,
        stereo: Vec<u32>,
        mono: Vec<usize>,
        mono_zeros: Vec<u32>,
        best: [(f64, usize); SOUNDS.len() * READINGS],
    }

    let dense = |xs: &[f32]| -> Vec<usize> {
        (clip.start * OVERSAMPLE..=(clip.end + 1) * OVERSAMPLE)
            .into_par_iter()
            .map(|i| level(sample_sinc(xs, i as f64 / OVERSAMPLE as f64)))
            .collect()
    };
    let (left, right) = (dense(clip.left), dense(clip.right));
    // Bit f says that format f hears a zero at this level.
    let zeros: Vec<u32> = (0..LEVELS)
        .map(|i| {
            let bit = |(f, h): (usize, &Hearing)| u32::from(h.zero[i]) << f;
            hearings.iter().enumerate().map(bit).sum()
        })
        .collect();
    let formats = FORMATS.len();
    let keep_best = |slot: &mut (f64, usize), cand: (f64, usize)| {
        // On a tie the lower clock wins, whatever order threads finish in.
        if cand.0 > slot.0 || (cand.0 == slot.0 && cand.1 < slot.1) {
            *slot = cand;
        }
    };
    let merged = (0..clocks.len())
        .into_par_iter()
        .fold(
            || Scratch {
                base_l: Vec::new(),
                base_r: Vec::new(),
                l: Vec::new(),
                r: Vec::new(),
                stereo: Vec::new(),
                mono: Vec::new(),
                mono_zeros: Vec::new(),
                best: [(f64::NEG_INFINITY, 0); SOUNDS.len() * READINGS],
            },
            |mut sc, idx| {
                sc.base_l.clear();
                sc.base_r.clear();
                for t in clip.times(clocks[idx]) {
                    let at = ((t - clip.start as f64) * OVERSAMPLE as f64).round() as usize;
                    sc.base_l.push(left[at]);
                    sc.base_r.push(right[at]);
                }
                for (s_idx, sound) in SOUNDS.iter().enumerate() {
                    sc.l.clear();
                    sc.l.extend_from_slice(&sc.base_l);
                    sc.r.clear();
                    sc.r.extend_from_slice(&sc.base_r);
                    sound.spoil(&mut sc.l, &mut sc.r);
                    sc.stereo.clear();
                    sc.mono.clear();
                    sc.mono_zeros.clear();
                    for (&lv, &rv) in sc.l.iter().zip(&sc.r) {
                        sc.stereo.push(zeros[lv] | zeros[rv] << formats);
                        sc.stereo.push(zeros[rv] | zeros[lv] << formats);
                        let m = (lv + rv) / 2;
                        sc.mono.push(m);
                        sc.mono_zeros.push(zeros[m]);
                    }
                    let mut evidence = [Evidence::default(); READINGS];
                    each_name(&sc.stereo, |stream, start, end| {
                        let (layout, at) = (stream / formats, start + 1);
                        let side = if (at + layout) % 2 == 0 { &sc.l } else { &sc.r };
                        let prefix = hearings[stream % formats].byte[side[at / 2]];
                        evidence[stream].add(prefix, end - start - 4);
                    });
                    each_name(&sc.mono_zeros, |format, start, end| {
                        let prefix = hearings[format].byte[sc.mono[start + 1]];
                        evidence[2 * formats + format].add(prefix, end - start - 4);
                    });
                    let base = s_idx * READINGS;
                    for (r_idx, ev) in evidence.iter().enumerate() {
                        keep_best(&mut sc.best[base + r_idx], (ev.weight(), idx));
                    }
                }
                sc
            },
        )
        .map(|sc| sc.best)
        .reduce(
            || [(f64::NEG_INFINITY, 0); SOUNDS.len() * READINGS],
            |mut a, b| {
                for (slot, cand) in a.iter_mut().zip(b) {
                    keep_best(slot, cand);
                }
                a
            },
        );
    merged
        .into_iter()
        .map(|(weight, i)| Found {
            weight,
            clock: clocks[i],
        })
        .collect()
}

fn grid(from_hz: f64, to_hz: f64, step_hz: f64, phases: usize) -> Vec<Clock> {
    let count = ((to_hz - from_hz) / step_hz).round() as usize;
    (0..=count)
        .flat_map(|i| {
            (0..phases).map(move |p| Clock {
                hz: from_hz + i as f64 * step_hz,
                phase: p as f64 / phases as f64,
            })
        })
        .collect()
}

// The place is fixed by where the sound stops, not by looking for the tag.
fn closing_tag(bytes: &[u8]) -> Option<Tag> {
    let errors: Vec<f64> = bytes
        .windows(PACKAGE_TAG.len())
        .map(|w| {
            let miss = |(&b, t): (&u8, u8)| (f64::from(b) - f64::from(t)).powi(2);
            let sum: f64 = w.iter().zip(PACKAGE_TAG).map(miss).sum();
            (sum / w.len() as f64).sqrt()
        })
        .collect();
    let (&rms_error, others) = errors.split_last()?;
    let others = &others[..others.len().saturating_sub(PACKAGE_TAG.len() - 1)];
    Some(Tag {
        rms_error,
        places_as_good: others.iter().filter(|e| **e <= rms_error).count(),
        places: others.len(),
    })
}

pub fn solve(left: &[f32], right: &[f32], rate: u32) -> Result<Package> {
    let rate = f64::from(rate);
    let loud = |i: &usize| left[*i].abs().max(right[*i].abs()) > EDGE;
    let mut all = 0..left.len().min(right.len());
    let (Some(start), Some(end)) = (all.find(loud), all.rfind(loud)) else {
        return Err(UfscError::Calibration("the clip is too quiet".into()));
    };
    let whole = Clip {
        left,
        right,
        rate,
        start,
        end,
    };
    let end = end.min(start + (SEARCH_SECONDS * rate) as usize);
    let clip = Clip { end, ..whole };
    // Sound made of bytes fills up to half its clock. Look an octave to
    // each side of that, in steps that slip one frame over the part searched.
    let bandwidth_hz = bandwidth(&left[start..=end], &right[start..=end], rate);
    let (from_hz, to_hz) = (bandwidth_hz, (4.0 * bandwidth_hz).min(rate));
    let step_hz = rate / (end - start) as f64;
    if from_hz < step_hz {
        return Err(UfscError::Calibration("the clip has no signal".into()));
    }
    let hearings: Vec<Hearing> = FORMATS.iter().map(|f| hearing(f.play)).collect();
    let coarse = sweep(&clip, &grid(from_hz, to_hz, step_hz, PHASES), &hearings);
    // Tune one reading of one sound around its best clock.
    let tuned = |sound: usize, reading: usize| -> Result<(Agreement, Clock)> {
        let hz = coarse[sound * READINGS + reading].clock.hz;
        let format = &hearings[reading % FORMATS.len()];
        let step = step_hz / TUNING as f64;
        grid((hz - step_hz).max(step), hz + step_hz, step, PHASES)
            .into_par_iter()
            .map(|clock| {
                let levels = clip.levels(clock, SOUNDS[sound], reading / FORMATS.len());
                let names = names(&levels, format);
                let mut evidence = Evidence::default();
                for name in &names {
                    evidence.add(name.prefix, name.length);
                }
                (evidence.weight(), clock, names)
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(_, clock, names)| (agreement(clock.hz, reading, &names), clock))
            .ok_or_else(|| UfscError::Calibration("the clip is too short".into()))
    };
    let choose = |sound: usize, except: Option<usize>| {
        let weight = |r: &usize| coarse[sound * READINGS + r].weight;
        (0..READINGS)
            .filter(|r| Some(*r) != except)
            .max_by(|a, b| weight(a).total_cmp(&weight(b)))
            .unwrap_or(0)
    };
    let reading = choose(0, None);
    let (opening, clock) = tuned(0, reading)?;
    if opening.names < 4 {
        return Err(UfscError::Calibration("no name table in the audio".into()));
    }
    let levels = whole.levels(clock, Sound::AsHeard, reading / FORMATS.len());
    let format = &hearings[reading % FORMATS.len()];
    let bytes: Vec<u8> = levels.iter().map(|&l| format.byte[l]).collect();
    let names = names(&levels, format);
    let table = agreement(clock.hz, reading, &names);
    let (heard, measured) = held_out(&names);
    let misses: Vec<f64> = heard
        .iter()
        .zip(&measured)
        .map(|(h, m)| (h - m).abs())
        .collect();
    let best_mispaired_prefix_r = (1..measured.len())
        .map(|turn| {
            let mut other = measured.clone();
            other.rotate_left(turn);
            pearson_r(&heard, &other)
        })
        .fold(f64::NEG_INFINITY, f64::max);
    Ok(Package {
        search_note: SEARCH_NOTE,
        bandwidth_hz,
        clocks_from_hz: from_hz,
        clocks_to_hz: to_hz,
        clock_step_hz: step_hz,
        bytes_heard: bytes.len(),
        table,
        best_other_reading: tuned(0, choose(0, Some(reading)))?.0,
        median_prefix_miss: median(&misses),
        closing_tag: closing_tag(&bytes)
            .ok_or_else(|| UfscError::Calibration("the clip is too short".into()))?,
        reversed_control: tuned(1, choose(1, None))?.0,
        slipped_channel_control: tuned(2, choose(2, None))?.0,
        best_mispaired_prefix_r,
        names,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 44_100;

    fn package() -> Vec<u8> {
        let mut bytes = vec![7, 0, 0, 0, 90, 1, 0, 0, 3, 0, 2, 0, 1, 0, 40, 9, 11, 0];
        for i in 0..41 {
            let text = &"PlantedNamesOfManyDifferentLengthsToMeasure"[..3 + i * 17 % 41];
            bytes.extend((text.len() as u32 + 1).to_le_bytes());
            bytes.extend(text.bytes());
            bytes.push(0);
        }
        bytes.extend((0..200u32).flat_map(|i| (i % 7).to_le_bytes()));
        // A whole number of stereo frames.
        bytes.resize(bytes.len().next_multiple_of(2), 0);
        bytes.extend(PACKAGE_TAG);
        bytes
    }

    // Plays the bytes in stereo with silence on both sides.
    fn play(bytes: &[u8], clock: f64, format: usize, right_first: bool) -> [Vec<f32>; 2] {
        let step = f64::from(RATE) / clock;
        let pad = 700.0;
        [0, 1].map(|side| {
            let channel: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|pair| (FORMATS[format].play)(pair[side ^ usize::from(right_first)]) as f32)
                .collect();
            let end = pad + channel.len() as f64 * step;
            (0..(end + pad) as usize)
                .map(|i| sample_sinc(&channel, (i as f64 - pad) / step) as f32)
                .collect()
        })
    }

    #[test]
    fn finds_the_clock_format_and_channel_order() {
        for (clock, format, right_first) in [(6_130.0, 0, false), (7_310.0, 1, true)] {
            let [left, right] = play(&package(), clock, format, right_first);
            let found = solve(&left, &right, RATE).unwrap();
            assert!((found.table.clock_hz - clock).abs() < found.clock_step_hz);
            assert_eq!(found.table.format, FORMATS[format].name);
            assert_eq!(found.table.layout, LAYOUTS[usize::from(right_first)]);
            assert!(found.passed());
        }
    }

    #[test]
    fn fails_a_name_table_without_the_closing_tag() {
        let mut bytes = package();
        let tag = bytes.len() - PACKAGE_TAG.len();
        bytes[tag..].reverse();
        let [left, right] = play(&bytes, 6_130.0, 0, false);
        let found = solve(&left, &right, RATE).unwrap();
        assert!(found.table.z > 5.0);
        assert!(!found.passed());
    }

    #[test]
    fn rejects_the_same_bytes_out_of_order() {
        let bytes = package();
        // 389 shares no factor with the length, so every byte moves once.
        let mixed: Vec<u8> = (0..bytes.len())
            .map(|i| bytes[i * 389 % bytes.len()])
            .collect();
        let [left, right] = play(&mixed, 6_130.0, 0, false);
        assert!(!solve(&left, &right, RATE).is_ok_and(|p| p.passed()));
    }
}
