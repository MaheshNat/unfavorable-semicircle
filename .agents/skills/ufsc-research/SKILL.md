---
name: ufsc-research
description: Self-contained entry-point skill for autonomous research, cross-model verification, hierarchical swarm coordination, and code/findings PRs on unfavorable-semicircle. Works with any coding-agent harness, auto-detects OS/hardware, and requires querying findings/ before hunting.
---

# UFSC Research Skill

Point any scriptable coding-agent harness at this single skill to investigate `unfavorable-semicircle`, verify candidate claims with an independent model family, coordinate a self-perpetuating multi-worker swarm, or submit a pull request.

Companion skills in this repo:
- `../clarify/SKILL.md` — run eigenquestion clarification before heavy downloads, swarm launches, or breaking changes.
- `../fp/SKILL.md` — run first-principles audits from raw media bytes, Amdahl hot-path checks, and false-refutation reviews whenever a lane stalls or hits an apparent limit.

## 1. Comfort & Scope Intake (Ask First)

Follow `../clarify/SKILL.md` (1–3 root eigenquestions, no trivia). Before downloading recordings, spawning workers, or running sweeps, clarify:

1. **Goal:** Discovery on a target series, independent cross-model verification of a lead, or shipping a verified decoder / `findings/` PR?
2. **Execution shape:** Solo agent (default), small team (lead + 1–2 hunters + 1 independent verifier), or 3-tier sharded pyramid?
3. **Hardware & budget:** Local CPU thread/RAM cap (default: 2–4 threads so the machine stays responsive), optional user-owned SSH box, and cloud spend cap (default **`$0`**)?
4. **Target & download size:** Which series is in scope, and is fetching missing Archive.org bytes okay after inspecting `just cache`?

Wait for answers before launching heavy downloads or parallel lanes.

## 2. Environment Auto-Detection

Check hardware, tools, and cache before running heavy work. Use native subagents or standard background shells by default (atomic `<out>.tmp` -> `<out>` writes, zero busy-polling); offer `tmux` panes only if detected and approved by the user:

```sh
uname -s; nproc 2>/dev/null || sysctl -n hw.ncpu; df -h . | tail -n 1
for b in cargo just ffmpeg ffprobe curl jq tmux; do command -v "$b" >/dev/null && printf "%s:ok " "$b"; done; echo
just cache
```

Downloads use a 4-way parallel resumable `.part` + SHA-256-verified fetcher (`just cache fetch --family <name>`). Check `just cache --family <name>` before pulling large families.

## 3. Mandatory Pre-Hunt Cross-Reference (`findings/*.jsonl`)

**NEVER claim a lead is novel or start a sweep before checking `findings/`.** Read `findings/findings.jsonl`, `findings/series.jsonl`, `findings/connections.jsonl`, and `findings/gallery/` (pre-rendered PNG proofs), and run `just findings` to validate integrity. Build on `open_questions` and `limits` when a `final`/`survived` record exists; inspect `controls` and `limits` before re-opening any `NULL` or `broken` lead.

## 4. Tiers, Verdict Emojis, Calibrated `P(true)` & Dual-Model Verification

### Finding Tiers & Tags (`findings/schema.json`)

| Tier | Badge | Standard |
|---|---|---|
| **`S`** | **`🏆 S`** | **Hidden message or exact outside source file** (compiled DLL/EXE, book, song, blueprint, plaintext decode) |
| **`A`** | **`🔥 A`** | **Human-recognizable subject, place, document, 3D sculpture, or audio** (satellite shoreline, EVTX log schema, recognizable 3D solid, melodic/vocal recovery) |
| **`B`** | **`🧩 B`** | **Construction mechanism, signal transform, or toolchain detail** (raster cadence, octree/mesh order, encoder pipeline, resampling rate, cross-series link) |
| **`C`** | **`🧪 C`** | **Container, encoding, calibration correction, or archive quirk** (edition truncation, bitrate/muxer trap, color-matrix error, frame-drop artifact) |
| **`NULL`** | **`❌ NULL`** | **Calibrated negative search or refuted claim** (`>= 90%` degraded plant recall, or actively falsified — always recorded so future runs never retry dead ends) |

- **Tag `🪞 fourth_wall` (`"tags": ["fourth_wall"]`):** Attachable to **any** tier (`S`, `A`, `B`, `C`) — never a separate tier. Marks a deliberate 4th-wall break or public meta-signal addressing the audience/solvers (e.g. `S + fourth_wall` on the `FEND`/`CREM` poem, `DUAL` `"There is always more"`, `HARVEST` Wikipedia `"Art"`, `MALFORM`/`FOND` `FREEBIRD3`, G+ Caesar `+3` provenance, `PORT`/`RUN`/`NODE` messages).

### Cross-Model Verdicts & Calibrated `P(true)` Judgement

Every `P(true) %` is an explicit **calibrated judgement** paired with measured evidence — never empirical odds, and never sufficient alone to raise a tier.

| Verdict | Calibrated `P(true)` | Standard |
|---|---:|---|
| **`✅ ACCEPTED`** | `95–99.9%` | Corroborated by a second model family via `independent_new_code` on raw media with passing planted + negative controls |
| **`⚠️ PARTIAL / NARROWED`** | `55–94%` | Core signal corroborated, with narrowed scope/wording, cached-array replay only, or open caveat documented |
| **`🔍 PENDING`** | `provisional` | Independent cross-model check still running or open |
| **`🧪 INCONCLUSIVE`** | `15–50%` | Control gate failed, key rival untested, or fault prevents a firm call |
| **`❌ REJECTED (NULL)`** | `< 5%` | Calibrated negative result (`>= 90%` degraded plant recall) within stated coverage boundaries |
| **`🚫 REFUTED / BROKEN`** | `< 1%` | Actively falsified by direct counter-evidence or superior rival mechanism |

### Dual-Model Verification, Discovery Playbook & False-Refutation Audit
1. **Structural fingerprinting before brute-force search:** Measure byte-clock periodicity, clipping/rail polarity asymmetry (e.g., negative-rail bias separating zero-rich uncompressed tables like `.ttf` from compressed payloads), mod-N channel phase locks, split-half stability, and exact software traversal order (`DualCon` vs Morton) *before* sweeping large external corpora.
2. **Phase-0 shared media kit:** For multi-worker runs, materialize canonical decoded PCM/frame tables and witness SHA-256 maps once so workers do not repeat `ffmpeg` work; independent verifiers bypass the kit and re-decode raw Archive.org bytes from scratch.
3. **Pre-registered two-stage gates (`UNINFORMATIVE` vs `NULL`):** Freeze `RULE.md` (metric, held-out split, controls, fail lines) and reuse `src/signal.rs`, `src/transforms.rs`, and `src/families/`/`src/verify/` primitives first. Pass both split-half target stability and degraded planted recall (`>= 90%` on `>= 50` matched-noise plants, `< 5%` FPR) *before* searching real targets; if either pre-gate fails, stop immediately and record `🧪 INCONCLUSIVE / UNINFORMATIVE` (zero maps/corpora touched, never a false `NULL`).
4. **Strict cross-model barrier & blind multimodal pack:** Hand an independent model family only the one-sentence claim, series ID, and pinned `manifests/archive.json` IDs (plus official `--ref` URL/SHA-256), and seal `VERDICT.md` before reading hunter notes or code. For audio/visual interpretation, give multimodal listeners/viewers strictly neutral filenames (`clip_01.wav`, `render_01.png`) with the answer key sealed in a separate file they must not open until their blind transcript/description is written.
5. **Witness, tier & false-refutation hygiene:** Set `witnesses[].independent: true` ONLY for distinct uploads/editions (never same-upload splits); keep single-model leads `proposed` until an independent verifier issues `✅ ACCEPTED`; never double-count mechanism `B` records as `S`. Before retiring any `❌ NULL`, `🚫 REFUTED`, or `🧪 INCONCLUSIVE` lead, run the `../fp/SKILL.md` false-refutation checklist (SNR/clipping/color-matrix mismatch, codec parser skips, optimizer freezes, double resampling, wrong traversal priors, or skipped nested archives).

## 5. Self-Perpetuating Swarm Loop, Speed Infra & Anti-Footguns

When running continuous autonomous cycles instead of a one-shot solo check:

- **Self-perpetuating cycle (runs continuously until user stop / quota / budget cap):**
  1. **Select:** Grep `findings/findings.jsonl` and `findings/series.jsonl` (`open_questions`, `limits`, unverified `proposed` leads) to rank the highest-value open lanes and skip every calibrated `NULL`/`broken` dead end.
  2. **Hunt & Render:** Run focused discovery or decoder/renderer lanes on raw Archive.org bytes; output reproducible proofs (JSON receipts + `.png` images, `.ply` 3D point clouds + `_ortho.png` views, or `.wav` audio reconstructions via `just render <target>` into `out/render/`).
  3. **Independent Cross-Model Audit:** Hand every candidate claim across a strict information barrier to a second model family (`independent_new_code` on raw media with planted + negative controls) and run a `/fp` false-refutation check on any negative with `< 90%` recall.
  4. **Fold In & Re-Rank:** Append both confirmed findings and calibrated `NULL`s to `findings/*.jsonl`, validate with `just check`, update `scratch/SCOREBOARD.md`, and let a periodic steward re-rank and launch the next cycle automatically.
- **3-tier pyramid:** Organize as `Root Coordinator -> 2–3 Domain Leads (Code & Findings, Discovery, Media & Audit) -> Area Leads -> Workers`. Only major milestones, blockers, and periodic executive rollups flow up to the root coordinator so it never becomes a serial bottleneck.
- **Shared lightweight scoreboard & steward:** Maintain a terse shared board (`scratch/SCOREBOARD.md`, gitignored) listing active threads, owner, state, and artifact paths so peer lanes deduplicate overlaps without polling each other. Every 10–15 minutes, a lightweight steward checks CPU, RAM, and swap, flags busy-poll loops, HTTP `429` bursts, or information-barrier leaks, and shifts lanes to read/audit work whenever CPU saturates.
- **Anti-spinning-wheels circuit breaker & context hygiene:**
  - Kill/reset a lane or switch model family after **2 rounds without `>= 100x` structural narrowing** rather than letting context degrade quadratically.
  - Compact early, prefer grep-first bounded reads (`<= 150` lines), and cap single JSON outputs at `5 MB` (use Parquet, DuckDB read-only, or sharded JSONL for large tables).
  - Reject unverified claims lacking raw-media controls, pinned SHA-256s, or reproducible scripts.

### Parallel Speed, Resource Infrastructure & Anti-Footguns (OS-Agnostic)

1. **Shared incremental Rust cache & CoW clones:** Point parallel worktrees at one shared `CARGO_TARGET_DIR` on fast local SSD (`CARGO_BUILD_JOBS=2`, `RAYON_NUM_THREADS=2`), and clone scratch trees/fixtures via `cp -c` (macOS APFS) or `cp --reflink=always` (Linux Btrfs/XFS).
2. **Shared read-only media cache + Phase-0 kit:** Share one read-only Archive.org cache (`~/.cache/ufsc` or `$XDG_CACHE_HOME/ufsc`, populated via `just cache fetch`) and materialize a Phase-0 canonical decoded PCM/frame kit once so parallel workers do not duplicate `ffmpeg` decodes.
3. **Shared `flock` hygiene, `MemAvailable` pre-flight & no Linux `/tmp`:** Serialize heavy compute behind one shared `flock`, close the lock FD in children (`9>&-`), wrap jobs with `timeout -k 15`, and cap heavy compute chunks at `5–8 min` so one long or orphaned job never starves sibling workers. Check `MemAvailable`/swap headroom first and **never** put caches, `CARGO_TARGET_DIR`, or scratch data in Linux `/tmp` (`tmpfs`).
4. **Exact-PID cleanup only:** Never run broad `pkill -f` patterns that can SIGTERM sibling test or verification runners.
5. **Zero guessed-path polling, bounded stdout & HTTP pacing:** List directories (`ls` / `rg --files`) before reading to avoid wasted missing-file reads; bound command stdout (`head`/`jq`) instead of dumping truncated megabytes; share a per-domain HTTP semaphore (`<= 2` concurrent + exponential backoff) to eliminate `429` bursts; publish outputs via atomic `<out>.tmp` -> `<out>` renames and suppress macOS Spotlight with `touch .metadata_never_index` in `scratch/`.
6. **Optional BYO cloud fan-out (80/20 rule):** `90%+` of UFSC work runs faster locally in compiled Rust at `$0`. Use optional user-owned serverless or GPU fan-out (e.g. RunPod, AWS Batch, GCP Batch) **only** for 10k+-item corpus sweeps or large ASR batches, and **only** after calibrating on 1 file in local Rust first; never commit credentials.

## 6. Standing Privacy, Copyright & Code Holds

- **Zero PII:** Never commit or log personal paths, hostnames, usernames, emails, Windows SIDs, or raw free text from event logs outside a pre-declared public schema allowlist.
- **Inert reads & clean git:** Read external reference binaries strictly as raw `&[u8]` bytes (`--ref <PATH>` with pinned SHA-256); **never execute** reference executables or installers. Accept only official publisher releases (or disclosed multi-copy SHA-256 consensus). Never commit media blobs, reference binaries, `out/`, or `scratch/`.
- **Compute discipline:** Keep cloud spend at `$0` unless explicitly approved; cap local builds (`CARGO_BUILD_JOBS=2`, `RAYON_NUM_THREADS=2`); enforce shared per-domain HTTP pacing (`<= 2` concurrent + exponential backoff); use exact-PID cleanup only; never poll guessed paths.

## 7. Code & PR Submission

1. Keep pure math in the `ufsc` library modules (`src/families/`, `src/verify/`, `src/signal.rs`, `src/transforms.rs`, `src/render.rs`, `src/findings.rs` — zero filesystem/process/env/net/time/print I/O, `unsafe_code = "forbid"`, no `.unwrap()`/`.expect()`/`panic!()`/`#[allow(...)]` outside `#[cfg(test)]`, stay within existing crates unless justified) and keep CLI/media I/O in `src/cache.rs`, `src/media.rs`, `src/solve.rs`, and `src/cmd/`. Include offline unit tests for both a planted positive and negative controls.
2. **Mandatory runnable verifier on every new `S`/`A`/`B` finding PR:** Include either a `just verify <target>` implementation in `src/` or a standalone reproducible script referenced in `reproduce.script`, with `reproduce.runnable: true` and exact `reproduce.command` validated by `just findings`.
3. **Append-only JSONL updates (zero merge conflicts):** Append 1 compact JSON line per new record to `findings/findings.jsonl` (plus matching `series.jsonl` / `connections.jsonl` updates) and `manifests/archive.json` (pinned `sha256` and exact `bytes`).
4. Verify locally before pushing: `just check`, `just cache`, `just poem`, `just verify <target>`, `just render <target>`, and clean `git status --short`.
5. Push a feature branch (`git checkout -b feat/<slug>`) and open a PR with summary, tier/status/audit verdict, pinned SHA-256s, controls table, commands run, and explicit limits. Never push directly to `main`.
