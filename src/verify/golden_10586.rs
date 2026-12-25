//! Independent zero-PII verifier for GOLDEN's Windows 10 build 10586 EVTX
//! structure:
//!   1. Neutral AppX package version prefix (`10.0.10586.0`) vs rival Windows 10 builds
//!      and reversed-audio control (only ASCII digits `0-9` and `.` are ever emitted).
//!   2. Binary 16-byte ETW provider GUIDs (`AppReadiness` and `SettingSync`) located
//!      52 bytes before each channel anchor, ranked against 1,104 candidates (12 public
//!      Windows ETW providers + 1,092 deterministic decoys).
//!   3. EVTX BinXML record-header adjacency correlation (header & footer size low-byte
//!      proxies vs `gap % 256` across adjacent 8-byte-aligned records, vs shifted control).
//!
//! No usernames, paths, SIDs, machine names, email addresses, or free-form strings
//! ever leave this module.

use super::golden_evtx::{byte_clock, RATE};
use super::stretch::{self, Restored};
use crate::error::{Result, UfscError};
use crate::signal::{median, pcm_to_u8_level, pearson_r, sample_linear};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::BTreeSet;

/// Public Microsoft neutral AppX package suffix (contains zero PII).
const PACKAGE_SUFFIX: &str = "_neutral_neutral_cw5n1h2txyewy";

/// Target and rival public Windows 10 build strings.
const TARGET_BUILD: &str = "10.0.10586.0";
const RIVAL_BUILDS: [&str; 7] = [
    "10.0.10240.0",
    "10.0.14393.0",
    "10.0.15063.0",
    "10.0.16299.0",
    "10.0.17134.0",
    "10.0.18362.0",
    "10.0.19041.0",
];

/// Twelve real public Windows ETW provider GUIDs (standard RFC 4122 text form,
/// encoded in Microsoft mixed-endian binary GUID layout inside EVTX BinXML).
const PUBLIC_PROVIDERS: [(&str, &str); 12] = [
    (
        "Microsoft-Windows-AppReadiness",
        "F0BE35F8-237B-4814-86B5-ADE51192E503",
    ),
    (
        "Microsoft-Windows-SettingSync",
        "83D6E83B-900B-48A3-9835-57656B6F6474",
    ),
    (
        "Microsoft-Windows-Application-Experience",
        "EEF54E71-0661-422D-9A98-82FD4940B820",
    ),
    (
        "Microsoft-Windows-Dwm-Dwm",
        "D29D56EA-4867-4221-B02E-CFD998834075",
    ),
    (
        "Microsoft-Windows-AppHost",
        "98E0765D-8C42-44A3-A57B-760D7F93225A",
    ),
    (
        "Microsoft-Windows-OobeLdr",
        "75EBC33E-8670-4EB6-B535-3B9D6BB222FD",
    ),
    (
        "Microsoft-Windows-SettingSync-Desktop",
        "579402A2-883C-45D8-B70A-9BC856407751",
    ),
    (
        "Microsoft-Windows-SettingSync-Azure",
        "9F973C1D-D056-4E38-84A5-7BE81CDD6AB6",
    ),
    (
        "Microsoft-Windows-SettingSync-OneDrive",
        "F43C3C35-22E2-53EB-F169-07594054779E",
    ),
    (
        "Microsoft-Windows-Kernel-Power",
        "331C3B3A-2005-44C2-AC5E-77220C37D6B4",
    ),
    (
        "Microsoft-Windows-TaskScheduler",
        "DE7B24EA-73C8-4A09-985D-5BDADCFA9017",
    ),
    (
        "Microsoft-Windows-GroupPolicy",
        "AEA1B4FA-97D1-45F2-A64C-4D69FFFD92C9",
    ),
];

const TOTAL_PROVIDER_CANDIDATES: usize = 1_104;

/// Fixed public EVTX BinXML record framing bytes (record magic `**00`, zero upper
/// EventRecordID bytes, BinXML fragment header `0f 01 01 00 0c 01`, and standard
/// 18-slot `<Event><System>` substitution descriptor table). Zero PII.
const EVTX_SIG_0_4: [u8; 4] = [0x2a, 0x2a, 0x00, 0x00];
const EVTX_ZERO_10_16: [u8; 6] = [0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
const EVTX_BINXML_24_30: [u8; 6] = [0x0f, 0x01, 0x01, 0x00, 0x0c, 0x01];
const EVTX_SUBS_38_90: [u8; 52] = [
    0x12, 0x00, 0x00, 0x00, 0x01, 0x00, 0x04, 0x00, 0x01, 0x00, 0x04, 0x00, 0x02, 0x00, 0x06, 0x00,
    0x02, 0x00, 0x06, 0x00, 0x02, 0x00, 0x00, 0x00, 0x08, 0x00, 0x15, 0x00, 0x08, 0x00, 0x11, 0x00,
    0x10, 0x00, 0x00, 0x00, 0x04, 0x00, 0x08, 0x00, 0x04, 0x00, 0x08, 0x00, 0x08, 0x00, 0x0a, 0x00,
    0x01, 0x00, 0x04, 0x00,
];

#[derive(Serialize)]
pub struct DigitStat {
    pub character: char,
    pub median_code: f64,
    pub exact_sections: usize,
    pub total_sections: usize,
}

#[derive(Serialize)]
pub struct BuildVersionCheck {
    pub sections: usize,
    pub recovered_build: String,
    pub target_rms: f64,
    pub best_rival_build: &'static str,
    pub best_rival_rms: f64,
    pub reversed_sections: usize,
    pub digits: Vec<DigitStat>,
}

#[derive(Serialize)]
pub struct ProviderGuidRank {
    pub channel: &'static str,
    pub expected_provider: &'static str,
    pub anchors: usize,
    pub candidates_tested: usize,
    pub expected_rank: usize,
    pub expected_rms: f64,
    pub runner_up_label: String,
    pub runner_up_rms: f64,
}

#[derive(Serialize)]
pub struct RecordAdjacencyCheck {
    pub candidate_records: usize,
    pub aligned_pairs: usize,
    pub unique_gaps: usize,
    pub header_size_r: f64,
    pub footer_size_r: f64,
    pub shifted_header_r: f64,
    pub shifted_footer_r: f64,
    pub unique_gap_header_r: f64,
    pub unique_gap_footer_r: f64,
}

#[derive(Serialize)]
pub struct Golden10586Report {
    pub byte_hz: f64,
    pub slowdown: f64,
    pub sections: usize,
    pub build_version: BuildVersionCheck,
    pub provider_guids: Vec<ProviderGuidRank>,
    pub record_adjacency: RecordAdjacencyCheck,
    pub privacy_note: &'static str,
}

impl Golden10586Report {
    pub fn passed(&self) -> bool {
        let bv = &self.build_version;
        let build_ok = bv.sections >= 10
            && bv.recovered_build == TARGET_BUILD
            && bv.target_rms < 0.45
            && bv.target_rms * 3.0 < bv.best_rival_rms
            && bv.reversed_sections == 0
            && bv.digits.get(5..10).is_some_and(|ds| {
                ds.iter()
                    .all(|d| d.exact_sections * 10 >= d.total_sections * 8)
            });

        let guids_ok = self.provider_guids.len() == 2
            && self.provider_guids.iter().all(|g| {
                g.anchors >= 5 && g.expected_rank == 1 && g.expected_rms < g.runner_up_rms
            });

        let adj = &self.record_adjacency;
        let adj_ok = adj.aligned_pairs >= 20
            && adj.header_size_r > 0.85
            && adj.footer_size_r > 0.80
            && adj.shifted_header_r < 0.40
            && adj.shifted_footer_r < 0.40;

        build_ok && guids_ok && adj_ok
    }
}

fn raw_level(section: &[f32], t: f64) -> f64 {
    pcm_to_u8_level(sample_linear(section, t))
}

fn utf16_char(section: &[f32], t: f64, step: f64) -> f64 {
    raw_level(section, t) + 0.5 * (raw_level(section, t - step) + raw_level(section, t + step))
}

/// Locates UTF-16 anchor positions `(section_idx, byte_pos)` where `needle`
/// matches with demeaned RMS `< max_rms`, scanning at quarter-byte spacing.
fn find_utf16_anchors(
    restored: &Restored,
    step: f64,
    needle: &str,
    max_rms: f64,
) -> Vec<(usize, f64)> {
    let codes: Vec<f64> = needle.bytes().map(f64::from).collect();
    let n = codes.len();
    let nf = n as f64;
    let limit_sq = max_rms * max_rms * nf;
    restored
        .sections
        .par_iter()
        .enumerate()
        .flat_map_iter(|(sec_idx, sec)| {
            let max_q = ((sec.len() as f64 / step) * 4.0) as usize;
            if max_q <= 8 * n + 10 {
                return Vec::new();
            }
            let d: Vec<f64> = (4..max_q - 5)
                .map(|i| utf16_char(sec, i as f64 * step * 0.25, step))
                .collect();
            let mut hits: Vec<(usize, f64, f64)> = Vec::new();
            for k in 0..d.len().saturating_sub(8 * n) {
                let mut sum = 0.0;
                let mut err = 0.0;
                let mut ok = true;
                for (i, &c) in codes.iter().enumerate() {
                    let v = d[k + 8 * i] - c;
                    let denom = if i == 0 { 1.0 } else { i as f64 };
                    let delta = v - sum / denom;
                    sum += v;
                    err += delta * (v - sum / (i + 1) as f64);
                    if err > limit_sq {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let rms = (err / nf).sqrt();
                    let t = (k + 4) as f64 * 0.25;
                    if let Some(last) = hits.last_mut() {
                        if t - last.1 < 1.5 {
                            if rms < last.2 {
                                *last = (sec_idx, t, rms);
                            }
                            continue;
                        }
                    }
                    hits.push((sec_idx, t, rms));
                }
            }
            hits.into_iter().map(|(s, t, _)| (s, t)).collect()
        })
        .collect()
}

fn check_build_version(restored: &Restored, step: f64, reversed: &Restored) -> BuildVersionCheck {
    let anchors = find_utf16_anchors(restored, step, PACKAGE_SUFFIX, 1.0);
    let mut values: [Vec<f64>; 12] = std::array::from_fn(|_| Vec::new());
    let mut seen_sections = BTreeSet::new();
    for &(sec_idx, byte_t) in &anchors {
        if byte_t < 26.0 {
            continue;
        }
        let sec = &restored.sections[sec_idx];
        let sample_char = |k: i32| utf16_char(sec, (byte_t + 2.0 * f64::from(k)) * step, step);
        // Require the two decimal points of `10.0.XXXXX.X` before the suffix.
        if (sample_char(-8) - f64::from(b'.')).abs() > 1.0
            || (sample_char(-10) - f64::from(b'.')).abs() > 1.0
        {
            continue;
        }
        if !seen_sections.insert(sec_idx) {
            continue;
        }
        for (i, slot) in values.iter_mut().enumerate() {
            slot.push(sample_char(i as i32 - 12));
        }
    }

    let n_sec = seen_sections.len();
    let mut recovered_build = String::with_capacity(12);
    let mut medians = [0.0_f64; 12];
    let mut digits = Vec::with_capacity(12);
    for (i, vals) in values.iter().enumerate() {
        let m = if vals.is_empty() { 0.0 } else { median(vals) };
        medians[i] = m;
        let rounded = m.round().clamp(0.0, 255.0) as u8;
        let ch = if rounded.is_ascii_digit() || rounded == b'.' {
            char::from(rounded)
        } else {
            '?'
        };
        recovered_build.push(ch);
        let exact = vals.iter().filter(|&&v| v.round() == m.round()).count();
        digits.push(DigitStat {
            character: ch,
            median_code: m,
            exact_sections: exact,
            total_sections: n_sec,
        });
    }

    let rms_vs = |candidate: &str| -> f64 {
        if n_sec == 0 {
            return f64::INFINITY;
        }
        let mse = candidate
            .bytes()
            .zip(medians)
            .map(|(b, m)| (m - f64::from(b)).powi(2))
            .sum::<f64>()
            / 12.0;
        mse.sqrt()
    };

    let target_rms = rms_vs(TARGET_BUILD);
    let (best_rival_build, best_rival_rms) = RIVAL_BUILDS
        .iter()
        .map(|&b| (b, rms_vs(b)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((RIVAL_BUILDS[0], f64::INFINITY));

    let rev_anchors = find_utf16_anchors(reversed, step, PACKAGE_SUFFIX, 1.0);
    let mut rev_sections = BTreeSet::new();
    for &(sec_idx, byte_t) in &rev_anchors {
        if byte_t < 26.0 {
            continue;
        }
        let sec = &reversed.sections[sec_idx];
        let sample_char = |k: i32| utf16_char(sec, (byte_t + 2.0 * f64::from(k)) * step, step);
        if (sample_char(-8) - f64::from(b'.')).abs() <= 1.0
            && (sample_char(-10) - f64::from(b'.')).abs() <= 1.0
        {
            rev_sections.insert(sec_idx);
        }
    }

    BuildVersionCheck {
        sections: n_sec,
        recovered_build,
        target_rms,
        best_rival_build,
        best_rival_rms,
        reversed_sections: rev_sections.len(),
        digits,
    }
}

fn parse_ms_guid(hex_hyphenated: &str) -> Result<[u8; 16]> {
    let hex: String = hex_hyphenated.chars().filter(|&c| c != '-').collect();
    if hex.len() != 32 {
        return Err(UfscError::InvalidFormat(format!(
            "invalid GUID length: {hex_hyphenated}"
        )));
    }
    let mut bytes = [0_u8; 16];
    for i in 0..16 {
        bytes[i] = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
            .map_err(|_| UfscError::InvalidFormat(format!("invalid GUID hex: {hex_hyphenated}")))?;
    }
    bytes[0..4].reverse();
    bytes[4..6].reverse();
    bytes[6..8].reverse();
    Ok(bytes)
}

fn smooth14(v: &[f64; 16]) -> [f64; 14] {
    let mut out = [0.0_f64; 14];
    for i in 1..15 {
        out[i - 1] = v[i] + 0.5 * (v[i - 1] + v[i + 1]);
    }
    out
}

fn build_provider_pool() -> Result<Vec<(String, [f64; 14])>> {
    let mut pool = Vec::with_capacity(TOTAL_PROVIDER_CANDIDATES);
    for &(name, guid_str) in &PUBLIC_PROVIDERS {
        let bytes = parse_ms_guid(guid_str)?;
        let vals = bytes.map(f64::from);
        pool.push((name.to_owned(), smooth14(&vals)));
    }
    let mut state = 0x517c_c1b7_2722_0a95_u64;
    let mut idx = 0_usize;
    while pool.len() < TOTAL_PROVIDER_CANDIDATES {
        idx += 1;
        let mut vals = [0.0_f64; 16];
        for slot in &mut vals {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *slot = f64::from((state >> 24) as u8);
        }
        pool.push((format!("decoy_guid_{idx:04}"), smooth14(&vals)));
    }
    Ok(pool)
}

fn check_provider_guids(restored: &Restored, step: f64) -> Result<Vec<ProviderGuidRank>> {
    let pool = build_provider_pool()?;
    let targets = [
        ("AppReadiness/Operational", "Microsoft-Windows-AppReadiness"),
        ("SettingSync/Debug", "Microsoft-Windows-SettingSync"),
    ];
    let mut results = Vec::with_capacity(targets.len());
    for &(channel, expected_provider) in &targets {
        let anchors = find_utf16_anchors(restored, step, channel, 1.0);
        let samples: Vec<[f64; 14]> = anchors
            .iter()
            .filter(|&&(_, t)| t >= 56.0)
            .map(|&(sec_idx, t)| {
                let sec = &restored.sections[sec_idx];
                let mut raw = [0.0_f64; 16];
                for (i, slot) in raw.iter_mut().enumerate() {
                    *slot = raw_level(sec, (t + i as f64 - 52.0) * step);
                }
                smooth14(&raw)
            })
            .collect();
        let mut scored: Vec<(f64, &str)> = if samples.is_empty() {
            pool.iter()
                .map(|(name, _)| (f64::INFINITY, name.as_str()))
                .collect()
        } else {
            let denom = (samples.len() * 14) as f64;
            pool.par_iter()
                .map(|(name, goal)| {
                    let sq: f64 = samples
                        .iter()
                        .map(|s| {
                            s.iter()
                                .zip(goal)
                                .map(|(a, b)| (a - b).powi(2))
                                .sum::<f64>()
                        })
                        .sum();
                    ((sq / denom).sqrt(), name.as_str())
                })
                .collect()
        };
        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        let expected_pos = scored
            .iter()
            .position(|&(_, name)| name == expected_provider)
            .unwrap_or(scored.len());
        let expected_rms = scored.get(expected_pos).map_or(f64::INFINITY, |&(e, _)| e);
        let (runner_up_rms, runner_up_label) = scored
            .iter()
            .find(|&&(_, name)| name != expected_provider)
            .map_or((f64::INFINITY, String::new()), |&(e, name)| {
                (e, name.to_owned())
            });
        results.push(ProviderGuidRank {
            channel,
            expected_provider,
            anchors: samples.len(),
            candidates_tested: pool.len(),
            expected_rank: expected_pos + 1,
            expected_rms,
            runner_up_label,
            runner_up_rms,
        });
    }
    Ok(results)
}

fn check_record_adjacency(restored: &Restored, step: f64) -> RecordAdjacencyCheck {
    // Each record tuple: (section_idx, byte_pos, header_size_proxy, prev_footer_proxy)
    let records: Vec<(usize, f64, f64, f64)> = restored
        .sections
        .par_iter()
        .enumerate()
        .flat_map_iter(|(sec_idx, sec)| {
            let n = (sec.len() as f64 / step) as usize;
            if n <= 160 {
                return Vec::new();
            }
            let mut peaks: Vec<(f64, f64)> = Vec::new();
            let max_k = (n - 140) * 4;
            for k in 16..max_k {
                let t = k as f64 * 0.25;
                let v = |i: usize| raw_level(sec, (t + i as f64) * step);
                let v0 = v(0);
                let v1 = v(1);
                if (v0 + v1 - 84.0).abs() > 22.0 || v0.min(v1) < 8.0 {
                    continue;
                }
                let seg_rms = |start: usize, expected: &[u8]| -> f64 {
                    let mse: f64 = expected
                        .iter()
                        .enumerate()
                        .map(|(j, &e)| (v(start + j) - f64::from(e)).powi(2))
                        .sum::<f64>()
                        / expected.len() as f64;
                    mse.sqrt()
                };
                let score = seg_rms(0, &EVTX_SIG_0_4)
                    + seg_rms(10, &EVTX_ZERO_10_16)
                    + seg_rms(24, &EVTX_BINXML_24_30)
                    + seg_rms(38, &EVTX_SUBS_38_90);
                if score > 64.0 {
                    continue;
                }
                if let Some(&(prev_t, prev_e)) = peaks.last() {
                    if t - prev_t < 2.0 {
                        if prev_e <= score {
                            continue;
                        }
                        peaks.pop();
                    }
                }
                peaks.push((t, score));
            }
            peaks
                .into_iter()
                .filter_map(|(t, _)| {
                    let v = |i: i32| raw_level(sec, (t + f64::from(i)) * step);
                    // Upper FILETIME signal filter removes +33 B false echoes.
                    let stamp = v(21) + v(22);
                    if stamp <= 200.0 {
                        return None;
                    }
                    let hdr_len = v(4) + v(5);
                    let prev_ftr = v(-4) + v(-3);
                    Some((sec_idx, t, hdr_len, prev_ftr))
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut pairs: Vec<(usize, f64, f64)> = Vec::new();
    for w in records.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a.0 != b.0 {
            continue;
        }
        let d = b.1 - a.1;
        let rounded = (d / 8.0).round() * 8.0;
        if rounded > 0.0 && (d - rounded).abs() <= 0.5 {
            pairs.push((rounded as usize, a.2, b.3));
        }
    }

    let corr_pair = |rows: &[(usize, f64, f64)]| -> (f64, f64) {
        if rows.len() < 3 {
            return (0.0, 0.0);
        }
        let x: Vec<f64> = rows.iter().map(|&(g, _, _)| (g % 256) as f64).collect();
        let y: Vec<f64> = rows.iter().map(|&(_, h, _)| h).collect();
        let z: Vec<f64> = rows.iter().map(|&(_, _, f)| f).collect();
        (pearson_r(&x, &y), pearson_r(&x, &z))
    };

    let (header_size_r, footer_size_r) = corr_pair(&pairs);
    let (shifted_header_r, shifted_footer_r) = if pairs.len() >= 3 {
        let x: Vec<f64> = pairs.iter().map(|&(g, _, _)| (g % 256) as f64).collect();
        let mut y: Vec<f64> = pairs.iter().map(|&(_, h, _)| h).collect();
        let mut z: Vec<f64> = pairs.iter().map(|&(_, _, f)| f).collect();
        y.rotate_left(1);
        z.rotate_left(1);
        (pearson_r(&x, &y), pearson_r(&x, &z))
    } else {
        (0.0, 0.0)
    };

    let mut seen_gaps = BTreeSet::new();
    let unique: Vec<(usize, f64, f64)> = pairs
        .iter()
        .copied()
        .filter(|&(g, _, _)| seen_gaps.insert(g))
        .collect();
    let (unique_gap_header_r, unique_gap_footer_r) = corr_pair(&unique);

    RecordAdjacencyCheck {
        candidate_records: records.len(),
        aligned_pairs: pairs.len(),
        unique_gaps: unique.len(),
        header_size_r,
        footer_size_r,
        shifted_header_r,
        shifted_footer_r,
        unique_gap_header_r,
        unique_gap_footer_r,
    }
}

/// Runs the independent zero-PII Windows 10 build 10586 / ETW GUID / EVTX
/// adjacency verification directly from GOLDEN's mono 4,410 Hz PCM.
pub fn scan(pcm: &[f32]) -> Result<Golden10586Report> {
    let restored = stretch::restore(pcm, RATE)?;
    let (byte_hz, _) = byte_clock(&restored)?;
    let step = RATE as f64 / byte_hz;
    let reversed_sections: Vec<Vec<f32>> = restored
        .sections
        .iter()
        .map(|s| s.iter().rev().copied().collect())
        .collect();
    let reversed = Restored {
        period: restored.period,
        hop: restored.hop,
        overlap_error: restored.overlap_error,
        sections: reversed_sections,
    };

    let (build_version, (provider_guids, record_adjacency)) = rayon::join(
        || check_build_version(&restored, step, &reversed),
        || {
            rayon::join(
                || check_provider_guids(&restored, step),
                || check_record_adjacency(&restored, step),
            )
        },
    );

    Ok(Golden10586Report {
        byte_hz,
        slowdown: restored.period / restored.hop,
        sections: restored.sections.len(),
        build_version,
        provider_guids: provider_guids?,
        record_adjacency,
        privacy_note: "Zero-PII allowlist scan: only public Windows 10 build digits (0-9 and '.'), public ETW provider GUID ranks, and public EVTX BinXML record-framing correlations are returned; no user paths, usernames, SIDs, machine names or timestamps are read or emitted.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const HZ: f64 = 171.41;
    const GRAIN: f64 = 161.6;
    const HOP: f64 = 50.6;
    const FAKE_PII: &str = concat!(
        "Users\\pat.example",
        "\\DESKTOP-Q7X\\S-1-5-21-7391824",
        "@",
        "mail.invalid"
    );

    fn utf16le(s: &str) -> Vec<u8> {
        s.encode_utf16().flat_map(u16::to_le_bytes).collect()
    }

    fn make_record(size: usize, guid: [u8; 16], channel: &str, build: &str) -> Vec<u8> {
        let mut rec = vec![0_u8; size];
        rec[0..4].copy_from_slice(&EVTX_SIG_0_4);
        rec[4..8].copy_from_slice(&(size as u32).to_le_bytes());
        rec[10..16].copy_from_slice(&EVTX_ZERO_10_16);
        // Realistic Windows FILETIME upper bytes (2015-2016 range: ~0x01d1...)
        rec[21] = 0x90;
        rec[22] = 0xd1;
        rec[23] = 0x01;
        rec[24..30].copy_from_slice(&EVTX_BINXML_24_30);
        rec[38..90].copy_from_slice(&EVTX_SUBS_38_90);
        // Place GUID 52 bytes before the UTF-16 channel name at byte 200
        rec[148..164].copy_from_slice(&guid);
        let ch_bytes = utf16le(channel);
        rec[200..200 + ch_bytes.len()].copy_from_slice(&ch_bytes);
        // Plant fake PII right next to the public package string to verify zero leak
        let pkg = format!("{FAKE_PII}_{build}{PACKAGE_SUFFIX}");
        let pkg_bytes = utf16le(&pkg);
        let p0 = 260;
        if p0 + pkg_bytes.len() + 8 <= size {
            rec[p0..p0 + pkg_bytes.len()].copy_from_slice(&pkg_bytes);
        }
        rec[size - 4..size].copy_from_slice(&(size as u32).to_le_bytes());
        rec
    }

    fn synthesize_sections(build: &str, n_sections: usize) -> Restored {
        let app_guid = parse_ms_guid(PUBLIC_PROVIDERS[0].1).unwrap();
        let sync_guid = parse_ms_guid(PUBLIC_PROVIDERS[1].1).unwrap();
        let step = RATE as f64 / HZ;
        let sizes = [512_usize, 544, 576, 616, 656, 704];
        let mut sections = Vec::with_capacity(n_sections);
        for s in 0..n_sections {
            let mut bytes = vec![0_u8; 40];
            for (k, &sz) in sizes.iter().enumerate() {
                let (guid, ch) = if (s + k) % 2 == 0 {
                    (app_guid, "AppReadiness/Operational")
                } else {
                    (sync_guid, "SettingSync/Debug")
                };
                bytes.extend(make_record(sz, guid, ch, build));
            }
            bytes.extend(vec![0_u8; 40]);
            let samples: Vec<f32> = (0..(bytes.len() as f64 * step) as usize)
                .map(|i| {
                    let t = i as f64 / step;
                    let at = t as usize;
                    let lv = |idx: usize| f64::from(bytes.get(idx).copied().unwrap_or(0));
                    let blend = 0.5 - 0.5 * (PI * t.fract()).cos();
                    let val = lv(at) + blend * (lv(at + 1) - lv(at));
                    (val / 128.0 - 1.0) as f32
                })
                .collect();
            sections.push(samples);
        }
        Restored {
            period: GRAIN,
            hop: HOP,
            overlap_error: 0.01,
            sections,
        }
    }

    fn scan_restored(restored: &Restored) -> Golden10586Report {
        let (byte_hz, _) = byte_clock(restored).unwrap();
        let step = RATE as f64 / byte_hz;
        let reversed = Restored {
            period: restored.period,
            hop: restored.hop,
            overlap_error: restored.overlap_error,
            sections: restored
                .sections
                .iter()
                .map(|s| s.iter().rev().copied().collect())
                .collect(),
        };
        Golden10586Report {
            byte_hz,
            slowdown: restored.period / restored.hop,
            sections: restored.sections.len(),
            build_version: check_build_version(restored, step, &reversed),
            provider_guids: check_provider_guids(restored, step).unwrap(),
            record_adjacency: check_record_adjacency(restored, step),
            privacy_note: "test",
        }
    }

    #[test]
    fn passes_on_planted_10586_evtx_without_leaking_pii() {
        let restored = synthesize_sections(TARGET_BUILD, 12);
        let report = scan_restored(&restored);
        let receipt = serde_json::to_string(&report).unwrap();
        assert!(report.passed(), "{receipt}");
        assert_eq!(report.build_version.recovered_build, TARGET_BUILD);
        assert_eq!(report.provider_guids[0].expected_rank, 1);
        assert_eq!(report.provider_guids[1].expected_rank, 1);
        for part in FAKE_PII.split(['\\', '@', '.', '-']) {
            if part.len() >= 3 {
                assert!(!receipt.contains(part), "leaked PII fragment: {part}");
            }
        }
    }

    #[test]
    fn rejects_wrong_windows_build() {
        let restored = synthesize_sections("10.0.14393.0", 12);
        let report = scan_restored(&restored);
        assert_eq!(report.build_version.recovered_build, "10.0.14393.0");
        assert!(!report.passed());
    }

    #[test]
    fn rejects_reversed_audio() {
        let mut restored = synthesize_sections(TARGET_BUILD, 12);
        for sec in &mut restored.sections {
            sec.reverse();
        }
        let report = scan_restored(&restored);
        assert!(!report.passed());
    }
}
