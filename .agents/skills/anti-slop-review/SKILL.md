---
name: anti-slop-review
description: >-
  Run a hostile pre-commit diff audit for bloat, leaked test/validation FFI APIs,
  net-positive simplifications, and unapproved subsystems before committing any change
  over ~40 lines or touching core, FFI, or protocols.
---

# Anti-Slop Pre-Commit Review

Activate before finalizing or committing any non-trivial change in `spatial-spur-redesign` (always enforcing `AGENTS.md`).

## Steps

1. **Inspect scope and LoC first**:
   Run `git diff --numstat` (plus `git ls-files --others --exclude-standard`) before running slow verification suites.
   - Any refactoring or "simplification" must be net-negative LoC unless an explicit correctness tradeoff is documented.
   - Separate unrelated fixes, refactors, and docs into one commit per logical item.

2. **Spawn a fresh read-only adversarial `research` subagent**:
   Give it the diff stats and ask it to ruthlessly hunt for:
   - **Leaked test/validation APIs**: `pub` core exports, PyO3 functions, R `.Call` entrypoints, or Stata subcommands added only to serve tests or validation scripts (move internal gates/benchmarks into `#[ignore]` Rust tests instead).
   - **Unapproved new subsystems**: custom arithmetic engines, numerical subsystems, or FFI wire protocols (pause and confirm with the user first).
   - **Net-positive abstractions**: single-use wrappers, structs, or helper layers whose call-site overhead exceeds what they save.
   - **4-host boilerplate**: duplicated marshaling or row builders across `spatial-core`, `spatial-py`, `spatial-r`, and `spatial-stata`.
   - **Test/script bloat**: oversized validation scripts, unasserted fixture logic, or duplicated setup helpers.

3. **Trim before verifying and committing**:
   Remove or simplify every confirmed finding, verify the trimmed tree with the canonical `AGENTS.md` checks, and commit cleanly with a scoped commit message.
