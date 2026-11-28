# Specification 0.6.0 Empirical Validation Report

This report records the empirical validation gates executed on branch `impl/methods-0.6.0` under `spec/0.6.0/verification.md` (`V04`, `V08`, `V09`, `V10`) and summarizes the accompanying Rust, Python, R, and Stata verification results.

## 1. Executive Summary

| Gate / Check | Scope | Result | Key Evidence |
| --- | --- | --- | --- |
| **V04 — SCPC grid & prefix** | `n=80` ordinary & concentrated-leverage conditional OLS across `avc` in `{0.0001, 0.003, 0.008, 0.03, 0.1}`, plus Chetty (`n=709`) geographic units | Pass | Max p-value delta vs `1.05` and `1.025` grids `< 4.1e-16`; off-grid size/p-value excess `0.0`; `q_sel` matches `L_loc(q)` optimum (`<= 3.88e-4` rel. gap from `cv_tolerance = 0.001`); Euclidean `100x` scaling invariant (`max |dp| = 1.11e-16`) |
| **V04 — I(0) grid (`B=100,000`)** | Ordinary (`n=80`), clustered (`n=80`), close-pair (`n=80`), Chetty geographic (`n=709`) at `q=15`, `B=100,000` | Pass | `|p_1.10 - p_1.05| = 0.00e+00` and `|cv05_1.10 - cv05_1.05| = 0.00e+00` across all 4 geometries with matched descending `mr` & draws; Rust wall time `0.05s–0.07s` per call |
| **V08 — Half-life search (`B=100,000`)** | Ordinary, clustered, close-pair, borderline Matern/exp (`n=80`), and Chetty (`n=709`) at `q=15`, `seed=42`, `B=100,000` | Pass | `0` omitted accepted probes and `0` missed rejection gaps against `767–930`-probe dense (`24/doubling`) oracle (`2.27s–5.27s`, `262–332` evals); coarse `15`-eval 0.5.0-style schedule omitted `15–62` accepted dense probes on 4 of 5 geometries |
| **V09 — Nystrom `A_r^{-1/2}` & ties** | 6x6 exact-tied lattice (`q=8`), `1e-14` near-tied lattice (`q=8`), general `n=80, m=32`, and Chetty (`n=709`) exact vs Nystrom (`landmarks=150, samples=10`) | Pass | `||P(A_r^{-1/2}) - P(block_mean)||_F <= 3.86e-15` and `|dL| <= 1.11e-15`; Chetty Nystrom runs in `67.45 ms` (`q=8`, `p=0.00909` vs exact `p=0.00953`) |
| **V10 — Chetty cross-host parity** | `am ~ fracblack`, `n=709`, `lon`/`lat`, `q=15`, `B=100,000`, `seed=42` across Python, R, and Stata | Pass | Python and R match bit-for-bit across SCPC, SPUR (`i0/i1/i0resid/i1resid`), LBM-GLS transformed SCPC, half-life `(330,986.71 m, Inf]`, and NN/ISO transforms; Stata matches `q`, `rank`, `cv05`, and SPUR p-values to all 14 digits (`~1e-7` slope/endpoint diff from CSV `float32` column default) |

---

## 2. V04 — SCPC Grid and Prefix Gate

### 2.1 Conditional OLS Prefix & Mesh Comparison (`n=80`)

Two `n=80` 2D spatial fixtures were evaluated across `avc in {0.0001, 0.003, 0.008, 0.03, 0.1}`:
1. `ordinary_n80`: uniform `[0, 1]^2` sites, `x ~ N(0, 1)`, `y = 0.5 x + eps`.
2. `concentrated_leverage_n80`: uniform `[0, 1]^2` sites with two dominant leverage points (`x[0] = 6.0`, `x[1] = -5.5`, remaining `x ~ N(0, 0.3^2)`), `y = 0.5 x + eps`.

SCPC selects `q` once by minimizing the regression-invariant location expected-length objective `L_loc(q) = cv_loc(q) * E|T_q|` across candidate `q` in `[1, q_max]`, using `cv_tolerance = 0.001` (`2^{-10}`). The mesh comparison holds `w = res.w` fixed and compares the core `1.10` log-rate mesh against denser `1.05` and `1.025` oracle grids using a 288-node composite Gauss-Legendre Imhof evaluator verified against `scipy.integrate.quad` (`max_err = 2.442e-15`). Off-grid checks probe logarithmic midpoints adjacent to the global maximum-rejection mesh points and interior grid points.

| Geometry | `avc` | `q_sel` (`L_loc`) | `q_best` `1..40` (`L_loc`) | `L_loc` rel. gap | `m_1.10` / `m_1.05` / `m_1.025` | `|p_1.10 - p_1.05|` | `|p_1.10 - p_1.025|` | Off-grid excess (size / p) | Rust `ms` | Ref `1.05` / `1.025` `ms` |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | --- |
| `ordinary_n80` | 0.0001 | 74 (`1.407379`) | 40 (`1.420657`) | `-9.346e-03` | 31 / 57 / 111 | `2.45e-16` | `2.45e-16` | `0.0 / 0.0` | 953.7 | 547.6 / 1068.1 |
| `ordinary_n80` | 0.003 | 25 (`1.441849`) | 26 (`1.441784`) | `+4.528e-05` | 46 / 87 / 170 | `3.37e-16` | `3.93e-16` | `0.0 / 0.0` | 148.4 | 175.4 / 340.3 |
| `ordinary_n80` | 0.008 | 15 (`1.489329`) | 15 (`1.489173`) | `+1.049e-04` | 51 / 97 / 190 | `3.84e-16` | `3.84e-16` | `0.0 / 0.0` | 35.5 | 120.7 / 239.0 |
| `ordinary_n80` | 0.03 | 8 (`1.764385`) | 8 (`1.763969`) | `+2.361e-04` | 58 / 111 / 217 | `3.52e-16` | `3.52e-16` | `0.0 / 0.0` | 22.9 | 97.1 / 191.9 |
| `ordinary_n80` | 0.1 | 5 (`2.316157`) | 5 (`2.315609`) | `+2.365e-04` | 65 / 125 / 245 | `3.12e-16` | `3.12e-16` | `0.0 / 0.0` | 23.1 | 69.8 / 138.5 |
| `conc_lev_n80` | 0.0001 | 73 (`1.407314`) | 40 (`1.420479`) | `-9.268e-03` | 34 / 65 / 125 | `3.92e-16` | `3.92e-16` | `0.0 / 0.0` | 997.0 | 639.7 / 1228.3 |
| `conc_lev_n80` | 0.003 | 25 (`1.442533`) | 25 (`1.442391`) | `+9.810e-05` | 51 / 97 / 189 | `3.25e-16` | `3.25e-16` | `0.0 / 0.0` | 161.6 | 154.0 / 291.3 |
| `conc_lev_n80` | 0.008 | 16 (`1.477282`) | 16 (`1.476709`) | `+3.877e-04` | 56 / 107 / 210 | `3.04e-16` | `3.04e-16` | `0.0 / 0.0` | 40.2 | 151.0 / 309.0 |
| `conc_lev_n80` | 0.03 | 8 (`1.712177`) | 8 (`1.711814`) | `+2.116e-04` | 64 / 123 / 240 | `3.79e-16` | `3.79e-16` | `0.0 / 0.0` | 29.4 | 95.7 / 188.2 |
| `conc_lev_n80` | 0.1 | 6 (`2.240496`) | 6 (`2.240348`) | `+6.611e-05` | 72 / 137 / 269 | `4.01e-16` | `2.90e-16` | `0.0 / 0.0` | 24.4 | 101.8 / 204.8 |

Notes:
- At `avc = 0.0001`, SCPC automatically searches beyond `q = 40` to `q_sel = 74` (`ordinary_n80`) and `73` (`concentrated_leverage_n80`), attaining ~0.93% lower `L_loc` than the capped `q <= 40` search.
- Core critical values use `cv_tolerance = 0.001` (`2^{-10}` step rounding), accounting for `|cv_1.10 - cv_oracle|` in `[3.65e-5, 8.62e-4]`; this is strictly tighter than one bisection step and induces `<= 3.88e-4` relative gap in `L_loc`. On the `1.10` vs `1.05` vs `1.025` meshes themselves, p-values agree to `< 4.1e-16` and off-grid midpoint size/p-value excesses are `0.0`.
- Conditional `cv_95` and `L_cond(q)` for a high-leverage regressor can peak at smaller `q` (e.g. `q=6` at `avc=0.008` on `concentrated_leverage_n80`), which is an expected feature of SCPC's regression-invariant location selection of `q` paired with regressor-specific conditional CVs.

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

Compared the 0.6.0 uniform log-`h` search (`spurhalflife`: 8 probes/doubling + 20-step bisections) against:
- **0.5.0-style coarse schedule:** 13 geometric probes over `[h_min, h_max]` plus endpoints (15 evaluations), evaluated through `spurhalflife_point`.
- **Dense oracle schedule:** 24 geometric probes/doubling (3x the 0.6.0 density, `767–930` total evaluations) evaluated through the identical `spurhalflife_point` prepared evaluator (`q=15`, `nrep=100,000`, `seed=42`, `level=95`, `normdist=True`).

| Geometry | 0.6.0 Evals | 0.6.0 Time (s) | 0.6.0 Comp (`[h_lo_norm, h_hi_norm]`) | Boundary Bracket (`[h_lo, h_hi]`) | Dense Evals (Time s) | 0.6.0 Omitted Accepted / Gaps | 0.5.0-Style (15 evals) Omitted Accepted / Gaps |
| --- | ---: | ---: | --- | --- | --- | ---: | ---: |
| `ordinary_n80` | 262 | 2.27 | `[0.0, Inf]` | none (`exact_zero=T, exact_inf=T`) | 780 (41.28) | `0 / 0` | `0 / 0` |
| `clustered_n80` | 290 | 4.29 | `(0.0188937, Inf]` | `[0.01889367, 0.01889367]` | 804 (41.39) | `0 / 0` | `15 / 0` |
| `close_pair_n80` | 332 | 5.27 | `(0.3404621, Inf]` | `[0.34046212, 0.34046215]` | 930 (54.73) | `0 / 0` | `52 / 0` |
| `chetty_n709` | 287 | 3.66 | `(0.0391848, Inf]` | `[0.03918484, 0.03918484]` | 795 (75.26) | `0 / 0` | `62 / 0` |
| `borderline_matern_exp_n80` | 278 | 3.18 | `(0.0787392, Inf]` | `[0.07873924, 0.07873925]` | 767 (34.05) | `0 / 0` | `57 / 0` |

Notes: All 5 searches attained status `heuristic_complete` with 20-step boundary brackets tight to `<= 2.9e-8` in normalized half-life and zero omitted dense accepted probes or missed rejection gaps.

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
  - Python: `pytest tests/python` — `28 passed`
  - R: `Rscript r/spatialSpur/tests/installed.R` + `gctorture(TRUE)` `spurhalflife` smoke test — passed
  - Stata: `stata-se -b do tests/stata/installed.do` — `Stata installed integration checks passed`
