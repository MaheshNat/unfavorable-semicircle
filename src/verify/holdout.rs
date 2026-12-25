use crate::error::{Result, UfscError};
use crate::signal::{fft_radix2, median, sha256_hex};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Downsampled mono rate (1/4 of 44.1 kHz) used to separate HOLDOUT's 1 s noise clips.
pub const SAMPLE_RATE: u32 = 11_025;
const PIECE_SECONDS: f64 = 1.000_139;
const MIDDLE_SECONDS: f64 = 0.9;
const OFFSET_SECONDS: f64 = 0.05;
const ACTIVE_THRESHOLD: f64 = 0.2;
const FFT_SIZE: usize = 16_384;
const MAX_LAG: usize = 20;
const CLUSTER_THRESHOLD: f64 = 0.80;
const SHUFFLE_TRIALS: usize = 100;

const OPENING: &str = "By the swing of the square man\
the tide of the seawater\
seeps beneath the hidden rock\
In the murkiness ";

const PHRASES: &[&str] = &[
    "will soon",
    "arrive",
    "Violet",
    "A day in",
    "To generate",
    "synchronized",
    "While truth",
    "Such is",
    "Hidden best",
    "For the lost",
];

#[derive(Debug, Serialize)]
pub struct HoldoutMetrics {
    pub active_start_s: f64,
    pub active_end_s: f64,
    pub pieces: usize,
    pub clusters: usize,
    pub own_min_corr: f64,
    pub own_median_corr: f64,
    pub other_max_corr: f64,
    pub opening_mapped: usize,
    pub opening_clashes: usize,
    pub opening_duplicate_chars: usize,
    pub shuffled_min_clashes: usize,
    pub total_decoded_chars: usize,
    pub unknown_chars: usize,
    pub by_the_swing_count: usize,
    pub bureaucracy_belated_count: usize,
    pub at_a_cost_count: usize,
    pub distortion_in_flesh_count: usize,
    pub ink_of_its_work_count: usize,
    pub chunk23_numeric_joins: usize,
    pub chunk23_as_played_joins: usize,
    pub chunk23_one_based_joins: usize,
    pub chunk23_reversed_joins: usize,
    pub chunk23_random_max_joins: usize,
    pub text_sha256: String,
    pub first_cycle_preview: String,
}

impl HoldoutMetrics {
    pub fn passed(&self) -> bool {
        self.pieces >= 5_000
            && self.clusters == 34
            && self.own_min_corr >= 0.85
            && self.other_max_corr <= 0.35
            && self.opening_clashes == 0
            && self.opening_duplicate_chars == 0
            && self.shuffled_min_clashes >= 40
            && self.unknown_chars == 0
            && self.by_the_swing_count >= 7
            && self.bureaucracy_belated_count >= 6
            && self.at_a_cost_count >= 7
            && self.chunk23_numeric_joins == 22
            && self.chunk23_as_played_joins < 22
            && self.chunk23_random_max_joins <= 12
    }
}

struct Spectrum {
    re: Vec<f64>,
    im: Vec<f64>,
}

fn normalized_spectrum(slice: &[f64]) -> Spectrum {
    let n = slice.len();
    let mean = slice.iter().sum::<f64>() / n.max(1) as f64;
    let norm = slice
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        .sqrt()
        .max(1e-9);
    let mut re = vec![0.0; FFT_SIZE];
    let mut im = vec![0.0; FFT_SIZE];
    for (dst, &v) in re.iter_mut().zip(slice) {
        *dst = (v - mean) / norm;
    }
    fft_radix2(&mut re, &mut im, false);
    Spectrum { re, im }
}

fn max_lag_correlation(
    proto: &Spectrum,
    spec: &Spectrum,
    work_re: &mut [f64],
    work_im: &mut [f64],
) -> f64 {
    for k in 0..FFT_SIZE {
        // conj(proto) * spec
        let pr = proto.re[k];
        let pi = proto.im[k];
        let sr = spec.re[k];
        let si = spec.im[k];
        work_re[k] = pr * sr + pi * si;
        work_im[k] = pr * si - pi * sr;
    }
    fft_radix2(work_re, work_im, true);
    let mut best = f64::NEG_INFINITY;
    for &v in &work_re[..=MAX_LAG] {
        best = best.max(v);
    }
    for &v in &work_re[FFT_SIZE - MAX_LAG..] {
        best = best.max(v);
    }
    best
}

fn count_opening_clashes(kinds: &[usize], chars: &[char]) -> (BTreeMap<usize, char>, usize, usize) {
    let mut map: BTreeMap<usize, char> = BTreeMap::new();
    let mut clashes = 0usize;
    for (&kind, &ch) in kinds.iter().zip(chars.iter()) {
        match map.get(&kind) {
            Some(&prev) if prev != ch => clashes += 1,
            Some(_) => {}
            None => {
                map.insert(kind, ch);
            }
        }
    }
    let unique_chars: BTreeSet<char> = map.values().copied().collect();
    let duplicates = map.len().saturating_sub(unique_chars.len());
    (map, clashes, duplicates)
}

fn shuffled_min_clashes(kinds: &[usize], opening: &[char]) -> usize {
    let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_usize = |bound: usize| -> usize {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng as usize) % bound
    };
    let mut buf = opening.to_vec();
    let mut min_clashes = usize::MAX;
    for _ in 0..SHUFFLE_TRIALS {
        for i in (1..buf.len()).rev() {
            let j = next_usize(i + 1);
            buf.swap(i, j);
        }
        let (_, clashes, _) = count_opening_clashes(kinds, &buf);
        min_clashes = min_clashes.min(clashes);
    }
    min_clashes
}

fn render_text(kinds: &[usize], key: &BTreeMap<usize, char>) -> String {
    kinds
        .iter()
        .map(|k| key.get(k).copied().unwrap_or('?'))
        .collect()
}

fn find_phase(seg: &[u8], cycle_doubled: &[u8], cycle_len: usize) -> Option<usize> {
    const ANCHOR: usize = 16;
    if seg.len() < ANCHOR || cycle_len == 0 {
        return None;
    }
    for off in 0..=seg.len() - ANCHOR {
        let needle = &seg[off..off + ANCHOR];
        if let Some(pos) = cycle_doubled
            .windows(ANCHOR)
            .take(cycle_len)
            .position(|w| w == needle)
        {
            return Some((pos + cycle_len - (off % cycle_len)) % cycle_len);
        }
    }
    None
}

fn check_chunk23_lex_order(text: &str) -> (usize, usize, usize, usize, usize) {
    const N_CHUNKS: usize = 23;
    const ANCHOR_WIN: usize = 60;
    let bytes = text.as_bytes();
    // Locate the first clean 705-char poem cycle (second "By the swing" -> third "By the swing").
    let mut starts_iter = text.match_indices("By the swing").map(|(i, _)| i);
    let _first = starts_iter.next();
    let (Some(c_start), Some(c_end)) = (starts_iter.next(), starts_iter.next()) else {
        return (0, 0, 0, 0, 0);
    };
    if c_end <= c_start || c_end > bytes.len() || bytes.len() < N_CHUNKS * ANCHOR_WIN {
        return (0, 0, 0, 0, 0);
    }
    let cycle = &bytes[c_start..c_end];
    let cycle_len = cycle.len();
    let mut doubled = Vec::with_capacity(cycle_len * 2);
    doubled.extend_from_slice(cycle);
    doubled.extend_from_slice(cycle);

    let step = bytes.len() as f64 / N_CHUNKS as f64;
    let mut starts: [Option<usize>; N_CHUNKS] = [None; N_CHUNKS];
    let mut ends: [Option<usize>; N_CHUNKS] = [None; N_CHUNKS];
    for c in 0..N_CHUNKS {
        let a = (c as f64 * step).round() as usize;
        let b = (((c + 1) as f64) * step).round() as usize;
        if b > bytes.len() || b < a + ANCHOR_WIN {
            continue;
        }
        starts[c] = find_phase(&bytes[a..a + ANCHOR_WIN], &doubled, cycle_len);
        if let Some(eb) = find_phase(&bytes[b - ANCHOR_WIN..b], &doubled, cycle_len) {
            ends[c] = Some((eb + ANCHOR_WIN) % cycle_len);
        }
    }

    let score = |order: &[usize]| -> usize {
        order
            .windows(2)
            .filter(|w| {
                if let (Some(e), Some(s)) = (ends[w[0]], starts[w[1]]) {
                    let gap = (s + cycle_len - e) % cycle_len;
                    gap <= 3 || cycle_len - gap <= 1
                } else {
                    false
                }
            })
            .count()
    };

    let played: Vec<usize> = (0..N_CHUNKS).collect();
    let reversed: Vec<usize> = (0..N_CHUNKS).rev().collect();

    // Lexicographic order of "0".."22" inverted back to numeric 0..22.
    let mut lex0: Vec<(String, usize)> = (0..N_CHUNKS).map(|i| (i.to_string(), i)).collect();
    lex0.sort_by(|a, b| a.0.cmp(&b.0));
    let mut numeric0 = vec![0usize; N_CHUNKS];
    for (played_pos, &(_, num)) in lex0.iter().enumerate() {
        numeric0[num] = played_pos;
    }

    // Rival: 1-based lexicographic order "1".."23" inverted back to numeric 1..23.
    let mut lex1: Vec<(String, usize)> = (1..=N_CHUNKS).map(|i| (i.to_string(), i - 1)).collect();
    lex1.sort_by(|a, b| a.0.cmp(&b.0));
    let mut numeric1 = vec![0usize; N_CHUNKS];
    for (played_pos, &(_, num)) in lex1.iter().enumerate() {
        numeric1[num] = played_pos;
    }

    let mut rng: u64 = 0x243f_6a88_85a3_08d3;
    let mut perm = played.clone();
    let mut rand_max = 0usize;
    for _ in 0..10_000 {
        for i in (1..N_CHUNKS).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let j = (rng as usize) % (i + 1);
            perm.swap(i, j);
        }
        rand_max = rand_max.max(score(&perm));
    }

    (
        score(&numeric0),
        score(&played),
        score(&numeric1),
        score(&reversed),
        rand_max,
    )
}

pub fn verify(pcm: &[f64]) -> Result<HoldoutMetrics> {
    let rate = f64::from(SAMPLE_RATE);
    let piece_samples = PIECE_SECONDS * rate;
    let middle_samples = (MIDDLE_SECONDS * rate) as usize;
    let offset_samples = OFFSET_SECONDS * rate;

    let first_loud = pcm.iter().position(|&v| v.abs() > ACTIVE_THRESHOLD);
    let last_loud = pcm.iter().rposition(|&v| v.abs() > ACTIVE_THRESHOLD);
    let (start, end) = match (first_loud, last_loud) {
        (Some(s), Some(e)) if e > s => (s, e),
        _ => {
            return Err(UfscError::InvalidFormat(
                "HOLDOUT audio has no active loud region above 0.2".into(),
            ));
        }
    };

    let pieces = (((end - start) as f64) / piece_samples).round() as usize;
    let opening_chars: Vec<char> = OPENING.chars().collect();
    if pieces < opening_chars.len() {
        return Err(UfscError::InvalidFormat(format!(
            "HOLDOUT audio too short: only {pieces} pieces"
        )));
    }

    let mut prototypes: Vec<Spectrum> = Vec::new();
    let mut kinds: Vec<usize> = Vec::with_capacity(pieces);
    let mut own_corrs: Vec<f64> = Vec::with_capacity(pieces);
    let mut other_corrs: Vec<f64> = Vec::with_capacity(pieces);
    let mut work_re = vec![0.0; FFT_SIZE];
    let mut work_im = vec![0.0; FFT_SIZE];

    for k in 0..pieces {
        let a = start + (k as f64 * piece_samples + offset_samples).round() as usize;
        if a + middle_samples > pcm.len() {
            break;
        }
        let spec = normalized_spectrum(&pcm[a..a + middle_samples]);
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        let mut second_val = f64::NEG_INFINITY;
        for (idx, proto) in prototypes.iter().enumerate() {
            let r = max_lag_correlation(proto, &spec, &mut work_re, &mut work_im);
            if r > best_val {
                second_val = best_val;
                best_val = r;
                best_idx = idx;
            } else if r > second_val {
                second_val = r;
            }
        }
        if !prototypes.is_empty() && best_val >= CLUSTER_THRESHOLD {
            kinds.push(best_idx);
            own_corrs.push(best_val);
            if second_val.is_finite() {
                other_corrs.push(second_val);
            }
        } else {
            kinds.push(prototypes.len());
            prototypes.push(spec);
        }
    }

    let (mut key, opening_clashes, opening_duplicate_chars) =
        count_opening_clashes(&kinds, &opening_chars);
    let opening_mapped = key.len();
    let shuffled_min = shuffled_min_clashes(&kinds, &opening_chars);

    if opening_clashes == 0 {
        for &phrase in PHRASES {
            let phrase_chars: Vec<char> = phrase.chars().collect();
            let used_chars: BTreeSet<char> = key.values().copied().collect();
            let current: Vec<char> = kinds
                .iter()
                .map(|k| key.get(k).copied().unwrap_or('?'))
                .collect();
            let mut readings: BTreeSet<Vec<(usize, char)>> = BTreeSet::new();
            for i in 0..=current.len().saturating_sub(phrase_chars.len()) {
                let fits = current[i..i + phrase_chars.len()]
                    .iter()
                    .zip(&phrase_chars)
                    .all(|(&c, &w)| c == w || (c == '?' && !used_chars.contains(&w)));
                if fits {
                    let mut pairs: Vec<(usize, char)> = Vec::new();
                    for (j, &w) in phrase_chars.iter().enumerate() {
                        let k = kinds[i + j];
                        if !key.contains_key(&k) {
                            pairs.push((k, w));
                        }
                    }
                    pairs.sort_unstable();
                    pairs.dedup();
                    readings.insert(pairs);
                }
            }
            if readings.len() == 1 {
                if let Some(pairs) = readings.into_iter().next() {
                    for (k, ch) in pairs {
                        key.insert(k, ch);
                    }
                }
            }
        }
    }

    let text = render_text(&kinds, &key);
    let unknown_chars = text.chars().filter(|&c| c == '?').count();
    let own_min_corr = own_corrs.iter().copied().fold(f64::INFINITY, f64::min);
    let own_min_corr = if own_min_corr.is_finite() {
        own_min_corr
    } else {
        0.0
    };
    let other_max_corr = other_corrs
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let other_max_corr = if other_max_corr.is_finite() {
        other_max_corr
    } else {
        0.0
    };

    let preview_end = text
        .char_indices()
        .nth(908)
        .map_or(text.len(), |(idx, _)| idx);
    let (
        chunk23_numeric_joins,
        chunk23_as_played_joins,
        chunk23_one_based_joins,
        chunk23_reversed_joins,
        chunk23_random_max_joins,
    ) = check_chunk23_lex_order(&text);

    Ok(HoldoutMetrics {
        active_start_s: start as f64 / rate,
        active_end_s: end as f64 / rate,
        pieces: kinds.len(),
        clusters: prototypes.len(),
        own_min_corr,
        own_median_corr: median(&own_corrs),
        other_max_corr,
        opening_mapped,
        opening_clashes,
        opening_duplicate_chars,
        shuffled_min_clashes: shuffled_min,
        total_decoded_chars: text.len(),
        unknown_chars,
        by_the_swing_count: text.matches("By the swing").count(),
        bureaucracy_belated_count: text.matches("bureaucracy belated").count(),
        at_a_cost_count: text.matches("at a cost").count(),
        distortion_in_flesh_count: text.matches("distortion in flesh").count(),
        ink_of_its_work_count: text.matches("Ink of its work").count(),
        chunk23_numeric_joins,
        chunk23_as_played_joins,
        chunk23_one_based_joins,
        chunk23_reversed_joins,
        chunk23_random_max_joins,
        text_sha256: sha256_hex(text.as_bytes()),
        first_cycle_preview: text[..preview_end].to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prng_wave(seed: u64, len: usize) -> Vec<f64> {
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s as f64 / u64::MAX as f64) * 1.4 - 0.7
            })
            .collect()
    }

    #[test]
    fn planted_noise_alphabet_decodes_and_rejects_shuffled_opening() {
        let poem = concat!(
            "By the swing of the square man",
            "the tide of the seawater",
            "seeps beneath the hidden rock",
            "In the murkiness a generation will soon arrive",
            "Violet orange often",
            "gives rise to the the blue moon of yesteryear",
            "A day in a drop is an ocean in a monsoon",
            "To generte clouds a storm becomes frightened",
            "A synchronized system is well distilled",
            "While truth is carefully allocated",
            "Such is a message of a simple thing",
            "A source of lost ancient wishes",
            "The time of tommorow is the bed of tracks",
            "Hidden best of all is the distortion in flesh",
            "The aggregat is abrasive the bureaucracy belated",
            "A time for new ages comes at a cost and wind of silence",
            "For the lost past is a answer to hope",
            "The future has penmanship ",
            "Ink of its work has already been split",
        );
        let rate = f64::from(SAMPLE_RATE);
        let piece_f = PIECE_SECONDS * rate;
        let piece_cap = piece_f.ceil() as usize;
        let mut alphabet: BTreeMap<char, Vec<f64>> = BTreeMap::new();
        for (i, ch) in poem
            .chars()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .enumerate()
        {
            alphabet.insert(ch, prng_wave(100 + i as u64, piece_cap));
        }
        let total_len = (poem.len() as f64 * piece_f).ceil() as usize + piece_cap;
        let mut pcm = vec![0.0; total_len];
        for (k, ch) in poem.chars().enumerate() {
            let a = (k as f64 * piece_f).round() as usize;
            let b = ((k + 1) as f64 * piece_f).round() as usize;
            let n = (b - a).min(piece_cap);
            pcm[a..a + n].copy_from_slice(&alphabet[&ch][..n]);
        }
        let m = verify(&pcm).unwrap();
        assert_eq!(m.clusters, alphabet.len());
        assert_eq!(m.opening_clashes, 0);
        assert_eq!(m.opening_duplicate_chars, 0);
        assert!(m.shuffled_min_clashes >= 40, "{}", m.shuffled_min_clashes);
        assert!(m.own_min_corr > 0.99, "{}", m.own_min_corr);
        assert!(m.other_max_corr < 0.25, "{}", m.other_max_corr);
        assert_eq!(m.bureaucracy_belated_count, 1);
        assert_eq!(m.at_a_cost_count, 1);
        assert!(m.first_cycle_preview.contains("bureaucracy belated"));
        assert!(m.first_cycle_preview.contains("at a cost"));
    }

    #[test]
    fn uncorrelated_noise_fails_clustering() {
        let rate = f64::from(SAMPLE_RATE);
        let piece_len = (PIECE_SECONDS * rate).round() as usize;
        let pcm = prng_wave(777, piece_len * 110);
        let m = verify(&pcm).unwrap();
        assert!(!m.passed());
        assert!(m.clusters >= 100, "{}", m.clusters);
    }
}
