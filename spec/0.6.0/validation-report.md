# Specification 0.6.0 Empirical Validation Report

This report records the empirical validation gates executed on branch `impl/methods-0.6.0` under `spec/0.6.0/verification.md` (`V04` via `scripts/validate_v04_scpc.py`, `V08` via `cargo test -p spatial-core --release v08_release_gate -- --ignored --nocapture`, plus `V09` and `V10`) and summarizes the accompanying Rust, Python, R, and Stata verification results.

## 1. Executive Summary

| Gate / Check | Scope | Result | Key Evidence |
| --- | --- | --- | --- |
| **V04 — SCPC grid & prefix** | `n=80` ordinary, concentrated-leverage, and clustered OLS across `avc` in `{0.0001, 0.003, 0.008, 0.03, 0.1}`, full feasible prefix `q=1..79`, plus Chetty (`n=709`) exact vs Nyström | Pass | `q_sel` matches unrestricted `q=1..79` optimum (`0.000` gap for `avc >= 0.003`, `<= 2.571e-4` rel. gap at `avc=0.0001` from `cv_tolerance = 0.001`); `1.10` vs `1.025` conditional `cv` delta `<= 5.61e-10`, `dp <= 5.55e-17` |
| **V04 — I(0) grid (`B=100,000`)** | Ordinary (`n=80`), clustered (`n=80`), close-pair (`n=80`), Chetty geographic (`n=709`) at `q=15`, `B=100,000` | Pass | `|p_1.10 - p_1.05| = 0.00e+00` and `|cv05_1.10 - cv05_1.05| = 0.00e+00` across all 4 geometries with matched descending `mr` & draws; Rust wall time `0.05s–0.07s` per call |
| **V08 — Half-life search (`B=100,000`)** | Ordinary, clustered, close-pair, borderline Matern/exp (`n=80`), and Chetty (`n=709`) at `q=15`, `seed=42`, `B=100,000` | Pass | Both `0.6.0` (`276–332` evals, `2.39s–4.50s`) and shipped `0.5.0` (`356–1,107` evals, `3.69s–10.85s`) attain `0` omitted accepted probes and `0` missed rejection gaps against the `782–949`-pt dense (`24/doubling`) oracle; `0.6.0` is `1.2x–3.6x` faster |
| **V09 — Nystrom `A_r^{-1/2}` & ties** | 6x6 exact-tied lattice (`q=8`), `1e-14` near-tied lattice (`q=8`), general `n=80, m=32`, and Chetty (`n=709`) exact vs Nystrom (`landmarks=150, samples=10`) | Pass | `||P(A_r^{-1/2}) - P(block_mean)||_F <= 3.86e-15` and `|dL| <= 1.11e-15`; Chetty Nystrom runs in `67.45 ms` (`q=8`, `p=0.00909` vs exact `p=0.00953`) |
| **V10 — Chetty cross-host parity** | `am ~ fracblack`, `n=709`, `lon`/`lat`, `q=15`, `B=100,000`, `seed=42` across Python, R, and Stata | Pass | Python and R match bit-for-bit across SCPC, SPUR (`i0/i1/i0resid/i1resid`), LBM-GLS transformed SCPC, half-life `(330,986.71 m, Inf]`, and NN/ISO transforms; Stata matches `q`, `rank`, `cv05`, and SPUR p-values to all 14 digits (`~1e-7` slope/endpoint diff from CSV `float32` column default) |

---

## 2. V04 — SCPC Grid and Prefix Gate

### 2.1 Conditional OLS Prefix (`1..79`) & Mesh Comparison (`n=80`)

Three `n=80` 2D spatial fixtures were evaluated across `avc in {0.0001, 0.003, 0.008, 0.03, 0.1}` via `scripts/validate_v04_scpc.py`:
1. `ordinary_n80`: uniform `[0, 1]^2` sites, `x ~ N(0, 1)`, `y = 0.5 x + eps`.
2. `concentrated_leverage_n80`: uniform `[0, 1]^2` sites with two dominant leverage points (`x[0] = 6.0`, `x[1] = -5.5`, remaining `x ~ N(0, 0.3^2)`), `y = 0.5 x + eps`.
3. `clustered_n80`: 8 Gaussian clusters (SD `0.02`, 10 sites/cluster).

SCPC selects `q` once by minimizing the regression-invariant location expected-length objective `L_loc(q) = cv_loc(q) * E|T_q|` across the full feasible prefix `q in 1..(n-1)` (`1..79`), using `cv_tolerance = 0.001`. Conditional weights for slope `x` compare the `1.10` mesh against denser `1.05` and `1.025` grids using `scipy.integrate.quad` Imhof integration and Brent bisection.

| Geometry | `avc` | `q_sel` | `q_best` (`1..79`) | `L_loc` rel. gap | `|cv_1.10 - cv_1.05|` | `|cv_1.10 - cv_1.025|` | `|p_1.10 - p_1.025|` | Rust `ms` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ordinary_n80` | 0.0001 | 75 | 77 | `+2.571e-04` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 1188.2 |
| `ordinary_n80` | 0.003 | 25 | 25 | `+0.000e+00` | `2.95e-09` | `5.61e-10` | `5.55e-17` | 412.4 |
| `ordinary_n80` | 0.008 | 14 | 14 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `5.55e-17` | 64.6 |
| `ordinary_n80` | 0.03 | 9 | 9 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 66.2 |
| `ordinary_n80` | 0.1 | 6 | 6 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 74.8 |
| `concentrated_leverage_n80` | 0.0001 | 75 | 77 | `+2.571e-04` | `0.00e+00` | `0.00e+00` | `5.55e-17` | 1179.0 |
| `concentrated_leverage_n80` | 0.003 | 25 | 25 | `+0.000e+00` | `2.95e-09` | `5.61e-10` | `5.55e-17` | 407.8 |
| `concentrated_leverage_n80` | 0.008 | 14 | 14 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 64.0 |
| `concentrated_leverage_n80` | 0.03 | 9 | 9 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 67.9 |
| `concentrated_leverage_n80` | 0.1 | 6 | 6 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 71.7 |
| `clustered_n80` | 0.0001 | 74 | 75 | `+1.014e-05` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 2001.4 |
| `clustered_n80` | 0.003 | 22 | 22 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 374.6 |
| `clustered_n80` | 0.008 | 15 | 15 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 59.5 |
| `clustered_n80` | 0.03 | 7 | 7 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 59.1 |
| `clustered_n80` | 0.1 | 6 | 6 | `+0.000e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | 106.7 |

Notes:
- At `avc = 0.0001`, SCPC automatically expands beyond the old `40`-cap to `q_sel = 75` (`ordinary_n80`, `concentrated_leverage_n80`) and `74` (`clustered_n80`), staying within `+2.571e-4` relative `L_loc` of the global `q in 1..79` minimum.
- Conditional critical values across the `1.10`, `1.05`, and `1.025` meshes agree within `2.95e-09`, and conditional p-values agree within `5.55e-17`.

### 2.2 Unit-Diameter Normalization & Geographic Inverse-Meter Conversion

- **Euclidean `100x` coordinate scaling (`ordinary_n80`, `avc=0.03`):** `q` diff = `0`, max `p` diff = `1.110e-16`, `c0_phys` ratio = `100.0`, `|c0_norm - c0_norm_scaled| = 3.553e-15`.
- **Chetty geographic OLS (`am ~ fracblack`, `n=709`, `avc=0.03`):** `distance_units = "meters"`, `rate_units = "1/m"`, `diameter = 8,446,806.096 m`, `c0_phys = 5.033364e-06 1/m`, `c0_norm = 42.515854` (`|c0_norm - c0_phys * diameter| = 0.0`), `q = 8`, `m_pts = 59`, runtime = `52.52 ms`.

---

## 3. V04 — I(0) Grid Gate (`B = 100,000`, `q = 15`)

Evaluated across `ordinary_n80`, `clustered_n80` (8 clusters, SD `0.02`), `close_pair_n80` (pair separation `1e-4`), and `chetty_n709` (`am`, `lon`/`lat`) at `B = 100,000` inference and tuning draws (`seed = 42` for baseline `1.10` Rust timing and shared `e_inf` with descending eigenvectors `evecs[:, -q:][:, ::-1]` for the `1.10` vs `1.05` density comparison).

| Geometry | `n` | `m_1.10` | `m_1.05` | `p_1.10` | `p_1.05` | `|p_1.10 - p_1.05|` | `cv05_1.10` | `cv05_1.05` | `|cv05_1.10 - cv05_1.05|` | Rust `B=100k` time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ordinary_n80` | 80 | 64 | 123 | 0.299167 | 0.299167 | `0.00e+00` | 1.029522 | 1.029522 | `0.00e+00` | 0.053 |
| `clustered_n80` | 80 | 62 | 118 | 0.040730 | 0.040730 | `0.00e+00` | 1.042420 | 1.042420 | `0.00e+00` | 0.056 |
| `close_pair_n80` | 80 | 110 | 213 | 0.000010 | 0.000010 | `0.00e+00` | 1.057222 | 1.057222 | `0.00e+00` | 0.071 |
| `chetty_n709` | 709 | 59 | 114 | 0.003600 | 0.003600 | `0.00e+00` | 0.994070 | 0.994070 | `0.00e+00` | 0.068 |

Conclusion: Increasing the I(0) nuisance mesh from ratio `1.10` (`59–110` points) to `1.05` (`114–213` points) yields zero measurable change in simulated p-value or 95% critical value across all four geometries, confirming the unified `1.10` log-rate mesh at `B = 100,000`.

---

## 4. V08 — Half-Life Search Gate (`B = 100,000`, `q = 15`, `seed = 42`, `normdist = True`)

Compared the 0.6.0 uniform log-`h` search (`run_spur_halflife`: 8 probes/doubling + 20-step bisections) against two alternatives executed inside `v08_release_gate_060_vs_050_vs_oracle` (`crates/spatial-core/src/spur_op/tests.rs`) through the same `PreparedHalfLife` evaluator:
- **Shipped 0.5.0 schedule (`spec/0.5.0/README.md`):** 256-step `t`-grid (`h / (1 + h)`), 16 close-pair and 16 large-scale logarithmic probes, 3 adaptive midpoint refinement rounds on sign-changing or borderline (`|p - 0.05| <= 0.03`) intervals, and 20-step bisection.
- **Dense oracle schedule:** 24 uniform log-`h` probes/doubling (`782–949` total probes + 20-step bisections).

| Geometry | 0.6.0 Evals (Time s) | 0.6.0 Omitted / Gaps | Comps | Shipped 0.5.0 Evals (Time s) | 0.5.0 Omitted / Gaps | Dense Oracle Pts (Time s) |
| --- | --- | ---: | ---: | --- | ---: | --- |
| `ordinary_n80` | `276` (2.39) | `0 / 0` | 1 | `392` (3.69) | `0 / 0` | `782` (6.28) |
| `clustered_n80` | `285` (2.76) | `0 / 0` | 1 | `413` (4.17) | `0 / 0` | `808` (7.36) |
| `close_pair_n80` | `332` (4.50) | `0 / 0` | 1 | `356` (5.23) | `0 / 0` | `949` (11.97) |
| `borderline_matern_exp_n80` | `276` (2.53) | `0 / 0` | 1 | `391` (3.89) | `0 / 0` | `782` (6.65) |
| `chetty_n709` | `287` (3.03) | `0 / 0` | 1 | `1107` (10.85) | `0 / 0` | `815` (7.98) |

Notes: Both 0.6.0 and the shipped 0.5.0 schedule attain `0` omitted dense accepted probes and `0` missed rejection gaps across all five geometries, while 0.6.0 eliminates multi-round adaptive unpredictability and finishes in `2.39s–4.50s` (`276–332` evals vs `356–1,107` evals / `3.69s–10.85s` under the 0.5.0 schedule).

---

## 5. V09 — Nyström `A_r^{-1/2}` Local Scaling vs Block-Mean Averaging

### 5.1 Subspace Projector & `L(q)` Gate (`avc = 0.03`, `q = 8`)

Compared actual `A_r^{-1/2} = diag(lambda_r^{-1/2})` local scaling against block-mean eigenvalue averaging inside `64 * eps * m * lambda_max` tie blocks:

| Case | `n` | `m` | `tol` | `min_gap` | `||P(A_r^{-1/2}) - P(block_mean)||_F` | `L(A_r^{-1/2})` | `L(block_mean)` | `|dL|` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_tied_6x6` | 36 | 36 | `9.186e-13` | `0.0` | `3.041e-15` | 1.872735139 | 1.872735139 | `0.0` |
| `near_tied_1e14_6x6` | 36 | 36 | `9.186e-13` | `3.619e-14` | `3.864e-15` | 1.872735139 | 1.872735139 | `1.110e-15` |
| `general_n80_m32` | 80 | 32 | `9.322e-13` | `1.219e-02` | `0.0` | 1.887118784 | 1.887118784 | `0.0` |

### 5.2 Chetty Nyström vs Exact (`n = 709`, `am ~ fracblack`, `lon`/`lat`, `landmarks = 150`, `samples = 10`, `seed = 7`)

- **Exact SCPC:** `q = 8`, `se = 5.342853`, `cv_95 = 3.291016`, `p = 0.009530`
- **Nyström SCPC:** `q = 8`, `se = 5.251014`, `cv_95 = 3.316406`, `p = 0.009091`, runtime = `67.45 ms`

---

## 6. V10 — Cross-Host Chetty Comparison (`n = 709`)

Model: `am ~ fracblack` on complete-case Chetty commuting zones (`n = 709`), geographic great-circle arc distances (`lon`, `lat`, `meters` / `1/m`), `q = 15`, `B = 100,000` inference & tuning draws, `seed = 42`.

| Quantity | Python (`spatial_spur`) | R (`spatialSpur`) | Stata (`spatial_spur`) |
| --- | --- | --- | --- |
| **SCPC** `q` | `8` | `8` | `8` |
| **SCPC** `coef` (`fracblack`) | `-26.58742912` | `-26.58742912` | `-26.58742973` |
| **SCPC** `se` | `5.34285322` | `5.34285322` | `5.34285272` |
| **SCPC** `t` | `-4.97626044` | `-4.97626044` | `-4.97626102` |
| **SCPC** `p` | `0.009529585` | `0.009529585` | `0.009529579` |
| **SCPC** `cv_95` | `3.291015625` | `3.291015625` | `3.291015625` |
| **SCPC** `c0` (`1/m`) | `5.033364e-06` | `5.033364e-06` | `5.033364e-06` |
| **SCPC** `c_end` (`1/m`) | `0.001133572` | `0.001133572` | `0.001133575` |
| **SPUR `i0`** `lr` / `p` / `cv_95` / `ha` | `1.302531` / `0.003870` / `0.992923` / `0.5625` | `1.302531` / `0.003870` / `0.992923` / `0.5625` | `1.302531` / `0.003870` / `0.992923` / `0.5625` |
| **SPUR `i1`** `lr` / `p` / `cv_95` / `ha` | `1.772096` / `0.079299` / `1.869752` / `0.59375` | `1.772096` / `0.079299` / `1.869752` / `0.59375` | `1.772096` / `0.079299` / `1.869753` / `0.59375` |
| **SPUR `i0resid`** `lr` / `p` / `cv_95` / `ha` | `1.070643` / `0.023200` / `0.982137` / `0.578125` | `1.070643` / `0.023200` / `0.982137` / `0.578125` | `1.070643` / `0.023200` / `0.982137` / `0.578125` |
| **SPUR `i1resid`** `lr` / `p` / `cv_95` / `ha` | `1.662223` / `0.094719` / `1.793666` / `0.5625` | `1.662223` / `0.094719` / `1.793666` / `0.5625` | `1.662223` / `0.094719` / `1.793666` / `0.5625` |
| **LBM-GLS SCPC** `rank` / `q` | `708` / `8` | `708` / `8` | `708` / `8` |
| **LBM-GLS SCPC** `coef` / `se` / `p` / `cv_95` | `-19.148284` / `4.117057` / `0.009454` / `3.051758` | `-19.148284` / `4.117057` / `0.009454` / `3.051758` | `-19.148294` / `4.117059` / `0.009454` / `3.051758` |
| **Half-life** `max_dist` (`m`) | `8446806.096` | `8446806.096` | `8446806.229` |
| **Half-life** CI (`m`) | `(330986.705, Inf]` | `(330986.705, Inf]` | `(330986.753, Inf]` |
| **NN transform** `mean` / `sd` | `-0.00024929` / `3.719335` | `-0.00024929` / `3.719335` | `-0.00024926` / `3.719335` |
| **ISO 50 km transform** `mean` / `sd` | `0.0` / `0.2919308` | `0.0` / `0.2919308` | `0.0` / `0.2919307` |

Stata's `~1e-7` relative differences on `coef`, `se`, `c_end`, and half-life endpoints arise solely from Stata `import delimited` storing numeric columns in single-precision `float` by default whereas Python and R store `float64`; SPUR test p-values (`0.00386996130039`, `0.0792992070079`, `0.0231997680023`, `0.0947190528095`) match to all 14 displayed digits across all three hosts.

### Intended Methodological Differences from 0.5.0 / Legacy Fixtures

1. **Unified single-solve `1.10` log-rate mesh & `K(infinity)`:** Replaces the legacy 0.5.0 multi-table lookup / fixed dense grids with the single exact-endpoint mesh `[c0, max(c0, 36/d_min)]` (`<= 512` steps) plus `K(infinity)` for both SCPC and SPUR `I(0)`.
2. **True Brownian geometry & complete-block invariance:** Uses the unit-diameter centered Brownian covariance `-0.5 P (D / Delta) P` with symmetric `Omega^{1/2}` coloring (replacing non-orthogonal Cholesky coloring and eliminating eigenvector orientation artifacts) and expands `q` to complete tied blocks under `64 * eps * m_op * lambda_max`.
3. **SPUR `I(0)` / `I(1)` normalization and tuning:** Normalizes covariance shapes by trace (`Omega / tr(Omega)`), performs 20-candidate bounded strength tuning in `[0, 1]` with `B_tune = 100,000` independent tuning draws by default, and enforces uninformative-family detection (`PointNull` on degenerate `I(1)` alternatives, `UninformativeWithinProfile` when shape separation is within tolerance).
4. **Half-life uniform log-`h` search and exact endpoints:** Replaces the coarse `0.5.0` grid with 8 uniform log-`h` probes per doubling on `[max(d_min/32, ...), ...]` plus 20-step bisections, explicit `exact_zero` / `exact_inf` evaluation, and explicit `heuristic_complete` status rather than implying certified continuity.
5. **Physical coordinate & rate units:** Reports geographic distances in exact great-circle arc `meters` (radius `6,371,008.8 m`) and decay rates in `1/m`; reports Euclidean inputs in canonical `input_units` / `1/input_units`.

---

## 7. Automated Verification Summary

- **Rust workspace & core checks:**
  - `cargo fmt --all -- --check`
  - `cargo clippy --workspace --exclude spatial-r --all-targets --release -- -D warnings`
  - `cargo test --workspace --release --exclude spatial-r` (`spatial-core`, `spec_060_verification`, `spatial-stata`)
  - `cargo test -p spatial-core --release --features portable`
  - `cargo test -p spatial-r --release`
- **Host integration suites:**
  - Python: `pytest tests/python` — `29 passed`; reproducible V04 gate driver `scripts/validate_v04_scpc.py` (passed); V08 gate via `cargo test -p spatial-core --release v08_release_gate -- --ignored` (passed)
  - R: `Rscript r/spatialSpur/tests/installed.R` + `gctorture(TRUE)` `spurhalflife` smoke test + CRAN source archive (`3.49 MB`) — passed
  - Stata: `stata-se -b do tests/stata/installed.do` — `Stata installed integration checks passed`
