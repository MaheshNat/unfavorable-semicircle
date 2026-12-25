---
name: clarify
description: "Clarify scope, compute comfort, and design forks before launching heavy runs or implementations by asking the highest-leverage eigenquestions first."
---

# Clarification (Eigenquestions First)

Before launching a swarm, heavy download, or non-trivial code change, resolve the root decisions that shape the work without blasting the user with low-signal trivia.

Core principle: **ask the eigenquestions first, then surface only pragmatic edge cases likely to matter in practice.** An eigenquestion is the root question whose answer unlocks, collapses, or eliminates the largest subtree of downstream choices.

## How to Run a Clarify Pass

1. **Investigate first.** Answer everything knowable from `findings/*.jsonl`, `manifests/`, git history, and `src/` before asking a single question. Never bounce a lookup back to the user.
2. **Map the decision tree silently, then prune.** Rank choices by blast radius (irreversibility, compute/download cost, schema/CLI contract, scope).
3. **Ask only 1–3 root eigenquestions per round.**
   - Batch genuinely independent root questions into one prompt.
   - Never ask a downstream leaf question whose relevance depends on an unanswered root question.
4. **Surface pragmatic edge cases that survive the root decision.** Once the direction is set, flag concrete failure modes (disk/RAM caps, external `--ref` licensing, single-copy witnesses, codec distortion) with a recommended default for each.
5. **State assumed defaults for reversible leaves.** Pick the clean default, state it in one line, and keep moving.
6. **Stop early.** Cap at 1–2 tight rounds and begin execution as soon as high-leverage forks are settled.

## High-Leverage Eigenquestions in UFSC Work

- **Goal & scope:** Discovery on an open series, independent cross-model verification of a lead, renderer/decoder build, or `findings/` PR?
- **Autonomy & swarm shape:** Solo agent, small hunter + independent verifier pair, or self-perpetuating sharded swarm?
- **Hardware & budget:** Local CPU/RAM cap (default 2–4 threads, `$0` cloud spend), optional user-owned SSH box, or Archive.org download size budget?
- **External reference policy:** Public self-contained families only, or user-supplied `--ref` publisher files?

## When NOT to Ask

- Anything answerable from `findings/findings.jsonl`, `just cache`, or `src/`.
- Reversible implementation details or routine verification runs (`just fmt`, `just check`, offline unit tests).
- Permission filler ("Ready to proceed?", "Should I run tests?") once the user has authorized the lane.
