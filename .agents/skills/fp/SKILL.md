---
name: fp
description: "First-principles audit, rethink, or breaking through an apparent signal, tool, or code limit from raw media bytes, primary sources, and controlled measurement."
---

# First Principles (`/fp`)

Systems and investigations drift one reasonable-looking assumption at a time until whole layers stand on folklore or hotfix ratchets. A "can't" or a "NULL" is a hypothesis, not a fact: trace it to the exact raw bytes, transform, or line of code where it lives and settle it by measurement.

## 1. Rawest Source First (Parallel Evidence Fan-Out)

- **Go to raw bytes, never summaries:** Re-decode Archive.org media directly via `ffmpeg` and inspect raw samples, frames, or container headers. Cached arrays and secondary notes hide resampling bugs, color-space mismatches (BT.601 vs BT.709), stride rounding, and clipped channels.
- **Pin every "can't" or failure to its exact layer:** State in one line what you want, what blocks it, and what claimed it, then trace to the exact `file:line`, codec parameter, or planted-control drop-off — or prove the limit does not exist.
- **Parallel lookups first:** Fan out 2–3 fast read-only checks across `findings/*.jsonl`, `src/`, and primary external references before proposing a mechanism or rewrite.
- **Concrete false-refutation checklist (check before trusting any negative):**
  - Color-matrix or range mismatch (`BT.601` TV-range vs `BT.709` full-range)
  - High-level codec parser skips (e.g., `libsndfile` dropping non-standard sync frames vs raw frame parsing)
  - Optimizer zero-delta freezes (e.g., tiny-simplex Nelder-Mead stalling at `dx=0` on noisy terrain) and double bilinear resampling
  - Naive geometry or traversal priors (plain Morton failing where recursive `DualCon` octree order holds at `>24σ`)
  - Amplitude clipping or 2-level saturation blinding standard correlation detectors.

## 2. Root Assumption & Ratchet Audit

Rank questionable assumptions by blast radius:

| Claim or Guard (1 plain sentence) | Source (`file:line` or record) | Blast radius | Structural Invariant vs. Hotfix Ratchet |
|---|---|---|---|

- **Ratchet smells to delete:** Hardcoded magic thresholds uncalibrated on planted controls, double-resampling pipelines, duplicate ad-hoc decoders, ungrounded limits, stale prose docs projecting code state, and cold-path micro-optimizations that do not move Amdahl end-to-end runtime.
- **Real invariants to keep:** Compiled/typed schema checks, `unsafe_code = "forbid"`, planted recall `>= 90%` / control FPR `< 5%`, independent cross-model verification, zero-PII boundaries, and inert `&[u8]` handling of external `--ref` binaries.

## 3. Bubble Up to the Canonical Primitive (Eigenspan)

Before stacking another one-off script or guard, find the smallest orthogonal primitive that solves the whole family by construction:

- **Signal & transform reuse:** Unify recurring codecs (BT.601 nibble unpack, u8 PCM, FFT cross-correlation, 3D RGB→PLY point clouds, PNG/WAV export) inside `src/signal.rs` and `src/transforms.rs` instead of re-implementing per series.
- **Seam ladder when blocked:**
  1. Is the failure in the data, or in the wrapper/optimizer (e.g. Nelder-Mead zero-delta freeze, wrong channel polarity, double bilinear scaling)?
  2. Is there a lower layer we control (raw container packets, pre-compression frame luminance, phase-unwrapped STFT, exact original software version) where the signal separates cleanly?
  3. Does a small purpose-built Rust/FFT scanner replace a slow general loop by 100×?
- **Never prune-only:** When replacing a flawed detector or ratchet, install the root primitive and delete the superseded path in the same change.

## 4. Settle by Controlled Measurement

- **Pre-register a two-stage gate:** Verify split-half target stability and degraded planted recall (`>= 90%` on `>= 50` matched-noise plants, `< 5%` FPR) before searching real maps or corpora. If either pre-gate fails, stop immediately as **inconclusive / uninformative** — never `NULL`.
- **Audit every refutation for false negatives:** Re-check the Section 1 false-refutation checklist (color matrix, parser skips, optimizer freeze, traversal prior, clipping, skipped nested archives) before retiring any lead as `NULL`.
- **Amdahl optimization rule:** Profile before optimizing; optimize only hot paths costing `> 5%` of end-to-end runtime (e.g. cached haystack FFTs, ffmpeg thread budgets, allocation-free inner sweeps).
- **Close cleanly:** Record both confirmed breakthroughs and calibrated dead ends in `findings/findings.jsonl` with explicit limits so future runs compound instead of repeating work.
