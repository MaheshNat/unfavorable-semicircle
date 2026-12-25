//! Windowed raw-byte binary verifier built on `correlate::verify`.

use crate::error::Result;
use crate::verify::correlate::{self, Clock, Match, Reference, SEED_BYTES};
use serde::Serialize;

pub const SPAN_BYTES: usize = 65_536;

#[derive(Clone, Debug, Serialize)]
pub struct SpanHit {
    pub tick_start: usize,
    pub tick_end: usize,
    pub found: Match,
}

#[derive(Clone, Debug, Serialize)]
pub struct ScanReport {
    pub byte_rate_hz: f64,
    pub windows_checked: usize,
    pub matched_windows: usize,
    pub best_median_r: f64,
    pub hits: Vec<SpanHit>,
}

impl ScanReport {
    pub fn passed(&self) -> bool {
        self.matched_windows > 0 && self.hits.iter().any(|h| h.found.passed())
    }
}

/// Scan evenly spaced spans of `pcm` at `byte_rate_hz` against `reference`.
pub fn scan_audio(
    pcm: &[f32],
    sample_rate: u32,
    byte_rate_hz: f64,
    reference: &Reference,
    max_windows: usize,
) -> Result<ScanReport> {
    let step = f64::from(sample_rate) / byte_rate_hz;
    let clock = Clock { pcm, step };
    let total_ticks = ((pcm.len() as f64 / step).floor().max(0.0) as usize).saturating_sub(1);
    let span_len = SPAN_BYTES.min(total_ticks);
    let seed_len = SEED_BYTES.min(span_len / 4);
    if span_len < 4 * correlate::BLOCK_BYTES || seed_len < correlate::BLOCK_BYTES {
        return Ok(ScanReport {
            byte_rate_hz,
            windows_checked: 0,
            matched_windows: 0,
            best_median_r: 0.0,
            hits: Vec::new(),
        });
    }

    let stride = (total_ticks / max_windows.max(1)).max(span_len);
    let mut hits = Vec::new();
    let mut windows_checked = 0usize;
    let mut best_median_r = 0.0_f64;

    let mut start = 0usize;
    while start + span_len <= total_ticks && windows_checked < max_windows {
        let end = start + span_len;
        let seed_start = start + (span_len - seed_len) / 2;
        let seed = seed_start..seed_start + seed_len;
        windows_checked += 1;
        if let Ok(found) = correlate::verify(&clock, start..end, seed, reference) {
            best_median_r = best_median_r.max(found.held_out.median_r);
            if found.passed() {
                hits.push(SpanHit {
                    tick_start: start,
                    tick_end: end,
                    found,
                });
            }
        }
        start += stride;
    }

    Ok(ScanReport {
        byte_rate_hz,
        windows_checked,
        matched_windows: hits.len(),
        best_median_r,
        hits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::correlate::{
        testing::{noise, play},
        Codec,
    };

    #[test]
    fn finds_planted_binary_span_and_rejects_unrelated_file() -> Result<()> {
        let file = noise(131_072, 0x51a7_cafe_1234_5678);
        let reference = Reference::new(file.clone(), Codec::Uint8);
        let samples = Codec::Uint8.decode(&file[16_384..81_920]);
        let pcm = play(&samples, 4, 0.85, 0xdead_beef);

        let good = scan_audio(&pcm, 20_000, 5_000.0, &reference, 4)?;
        assert!(good.passed(), "expected planted binary to pass: {good:?}");
        assert!(good.best_median_r > 0.90);

        let wrong = Reference::new(noise(131_072, 0x9999_8888_7777_6666), Codec::Uint8);
        let bad = scan_audio(&pcm, 20_000, 5_000.0, &wrong, 4)?;
        assert!(!bad.passed(), "unrelated file should not pass: {bad:?}");
        Ok(())
    }
}
