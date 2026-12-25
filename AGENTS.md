# Agents

Skills in this repository (auto-discovered via `.agents/skills/`):
- [.agents/skills/ufsc-research/SKILL.md](.agents/skills/ufsc-research/SKILL.md) — main entry point for autonomous research, self-perpetuating swarms, cross-model verification, and PRs.
- [.agents/skills/clarify/SKILL.md](.agents/skills/clarify/SKILL.md) — eigenquestion clarification before heavy downloads, swarm launches, or breaking changes.
- [.agents/skills/fp/SKILL.md](.agents/skills/fp/SKILL.md) — first-principles audit from raw media bytes, Amdahl hot-path discipline, and false-refutation checks.

Read `.agents/skills/ufsc-research/SKILL.md` first before starting work.

## Check first
- Run `just findings` and grep `findings/findings.jsonl` before claiming novelty or retrying a `NULL` or `broken` lead.
- Run `just cache` before downloading Archive.org bytes; keep local builds light (`CARGO_BUILD_JOBS=2`, `RAYON_NUM_THREADS=2`).
- Reuse `src/signal.rs`, `src/transforms.rs`, `src/render.rs` (PNG, 3D `.ply` + ortho PNG, PCM-16 WAV), and existing `src/families/` + `src/verify/` math before writing new scripts.

## Autopilot (proceed without asking)
- Read-only checks, grep/analysis of `findings/` and `manifests/`, and local verification (`just fmt`, `just check`).
- Running `just poem`, `just verify <target>`, `just render <target>`, and offline planted/negative control tests on already-cached media.
- Appending verified findings or ruled-out negatives to `findings/*.jsonl` (with `limits`, controls, and runnable `reproduce.command`) on a feature branch.
- Opening a draft PR once `just check` passes.

## Pause and ask the user first
- Large Archive.org downloads, optional cloud/GPU spend (`$0` default), or starting multi-agent swarms (`tmux` or parallel workers).
- Fetching login-gated/external reference binaries or accepting `--ref` sources without official publisher SHA-256 consensus.
- Upgrading a single-model `proposed` claim to `survived`/`final` without an independent second-model check.
- Pushing directly to `main`, publishing media blobs, or touching anything that could contain PII (paths, usernames, emails, SIDs).

## Code & evidence rules
- Library modules (`src/families/`, `src/verify/`, `src/signal.rs`, `src/transforms.rs`, `src/render.rs`, `src/findings.rs`): pure math, `unsafe_code = "forbid"`, no `.unwrap()`/`.expect()`/`panic!()`/`#[allow(...)]` outside tests.
- Read `--ref` binaries strictly as inert `&[u8]` bytes; never execute them.
- Record **calibrated negatives and refuted leads** in `findings/findings.jsonl` (`tier: "NULL"`) so future runs do not retry dead ends. If planted recall is `< 90%`, record it as inconclusive rather than refuted.
- Every new `S`/`A`/`B` finding requires a runnable verifier (`reproduce.runnable: true`) validated by `just findings`.
- Keep tone plain and direct; never commit `out/`, `scratch/`, media blobs, or reference binaries.
