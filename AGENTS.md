# AGENTS.md

## Repo Structure & Source of Truth
- **Architecture**: `crates/spatial-core` owns all numerical algorithms, input validation, RNG streams, and error classification (`CoreError` / `ErrorKind`). Host bridges—`crates/spatial-py` + `python/spatial_spur`, `crates/spatial-r` + `r/spatialSpur`, and `crates/spatial-stata` + `stata/`—must remain thin marshaling and formatting layers.
- **Specification**: `spec/VERSION` identifies the active specification directory (currently `spec/0.8.0/`). Numerical behavior, error classes, and output schemas must remain aligned across `spatial-core`, all three host bridges, and `spec/`.
- **Workspace boundary**: Edit only inside `spatial-spur-redesign`; never modify sibling repositories (such as `../spatial-rust`) unless explicitly requested.

## Simplicity & Refactoring
- **One commit per logical item/fix**: Do not bundle unrelated fixes, refactors, and docs into one mega-diff.
- **Adversarial anti-slop review before non-trivial commits**: Before committing any change over ~40 changed lines or touching core, FFI, or protocols, inspect `git diff --numstat` and run a fresh read-only `research` subagent with an adversarial prompt checking for net-positive "simplifications", leaked test/validation FFI APIs, unnecessary wrappers/abstractions, duplicated boilerplate, and unrequested subsystems. Trim before final verification and commit.
- **Default to the simpler design**: Favor fewer abstractions, shallower call chains, and single code paths unless extra complexity is directly justified by correctness, numerical stability, spec conformance, or measured performance. Simplifications must be net-negative LoC unless an explicit correctness tradeoff is documented.
- **No production/FFI APIs for tests or validation scripts**: Never add `pub` core exports, PyO3 functions, R `.Call` entrypoints, or Stata subcommands solely to feed tests or validation scripts; put internal benchmarks/gates in `#[ignore]` Rust tests.
- **Ask before adding new subsystems**: Pause and confirm with the user before introducing custom arithmetic engines, new numerical subsystems, or new FFI wire protocols.
- **Flag nearby refactoring opportunities**: If you notice overengineering, dead code, or duplication outside the current task's scope, briefly flag it (file, what is duplicated/overcomplicated, rough payoff) rather than silently expanding the diff.

## Correctness, Determinism & Performance
- **Fail fast**: Return a specific `CoreError` or host validation error as soon as a check indicates an invalid design, invalid data, or unresolved inference. Emit a warning when the checks indicate a borderline condition and the requested inference remains valid.
- **Determinism & invariance**: Preserve reproducible seeded RNG streams, row-permutation and coordinate/response scale invariance, and thread-count invariance (`nthreads = 1` vs multi-threaded).
- **Hot paths**: Do not remove performance specializations (e.g., packed half-life tiles or BLAS-backed paths) without benchmarking the `#[ignore]` V11 release tests in `crates/spatial-core/tests/spec_060_verification.rs`.
- **Dependencies**: Keep `--locked` Cargo builds working and avoid adding new crate or Python dependencies without strong justification.

## Host-Specific Rules & Traps
- **R (`crates/spatial-r`, `r/spatialSpur`)**:
  - Protect every allocated `SEXP` in strict LIFO order using `RListBuilder` / `ProtectGuard`, and run a `gctorture(TRUE)` smoke test whenever modifying `exports.rs` or `r_ffi.rs`.
  - Never create or mutate `.Random.seed` in R from Rust-backed functions.
  - `r/spatialSpur/cleanup` runs on `R CMD INSTALL --clean`; when installing without `--clean`, remove `r/spatialSpur/src/*.o r/spatialSpur/src/*.so r/spatialSpur/src/rust/target`.
  - Run workspace clippy and tests with `--exclude spatial-r` (to avoid R framework link errors) and test `spatial-r` separately.
- **Python (`crates/spatial-py`, `python/spatial_spur`)**:
  - On macOS, pass `RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup"` **only** when building `spatial-spur-rust`—never export it globally for workspace, R, or Stata builds.
  - Rebuild and restage `_native.abi3.so` alongside `python/spatial_spur/*.py` into a staging directory before running `pytest tests/python`.
- **Stata (`crates/spatial-stata`, `stata/`)**:
  - Build the plugin bundle with `bash scripts/build_stata_bundle.sh /tmp/stata-bundle` (builds in isolated `target-stata`).
  - Run `stata-se -b do tests/stata/installed.do <bundle> <plus>` from a `/tmp` working directory (Stata writes `<last-arg-basename>.log` to `cwd`), verify `Stata installed integration checks passed` in the log, and never leave `.log` files in the repo.
  - Never mutate Stata's `c(rngstate)` or user Mata globals.

## Canonical Verification Commands
Run all relevant suites **after** the final edit:

```bash
# Rust format, lint, unit, portable, and R-FFI unit tests
cargo fmt --all -- --check
cargo clippy --workspace --exclude spatial-r --all-targets --release -- -D warnings
cargo test --workspace --release --exclude spatial-r
cargo test -p spatial-core --release --features portable
cargo test -p spatial-r --release
# Opt-in V11 release benchmarks:
cargo test -p spatial-core --release --test spec_060_verification v11_release_ -- --ignored --nocapture

# Python (macOS native extension + pytest; also run ruff check/format when editing .py files)
RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" cargo build -p spatial-spur-rust --release --locked
# Copy target/release/libspatial_spur_rust.dylib -> <stage>/spatial_spur/_native.abi3.so & python/spatial_spur/*.py -> <stage>/spatial_spur/
PYTHONPATH=<stage> pytest tests/python

# R (install to /tmp lib, clean src artifacts, run installed & gctorture checks)
R CMD INSTALL --no-multiarch -l /tmp/review-r-lib r/spatialSpur
rm -rf r/spatialSpur/src/*.o r/spatialSpur/src/*.so r/spatialSpur/src/rust/target
R_LIBS=/tmp/review-r-lib Rscript r/spatialSpur/tests/installed.R

# Stata (build bundle then run batch .do from /tmp)
bash scripts/build_stata_bundle.sh /tmp/stata-bundle
(cd /tmp && stata-se -b do /path/to/tests/stata/installed.do /tmp/stata-bundle /tmp/stata-plus && cat stata-plus.log)
```

## Pre-Completion Checklist
- Re-run all affected suites after the final edit and report exact observed counts (including any ignored or skipped cases).
- Verify `git status -s` contains no stray `.o`, `.so`, `.dylib`, `.log`, or `r/spatialSpur/src/rust/target` artifacts, and inspect `git diff --stat` to keep diffs clean and concise.
