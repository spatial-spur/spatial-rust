# Specification 0.6.0 Empirical Validation Report

The V04 SCPC, V08 half-life, and V09 partial-landmark checks below were replayed for the 0.6.0 review fixes. The I(0) grid and Chetty B=100,000 comparisons retain the original release measurements.

## 1. Executive Summary

| Gate / Check | Scope | Result | Key Evidence |
| --- | --- | --- | --- |
| **V04 — SCPC grid & prefix** | Three conditional OLS fixtures across five `avc` values and all 79 location prefixes | Pass | Largest relative length gap 2.571e-4. Largest 1.025-grid cutoff and p-value deltas 2.20e-6 and 6.82e-8. |
| **V04 — I(0) grid (`B=100,000`)** | Ordinary, clustered, close-pair, and Chetty at `q=15` | Original measurement | The 1.10 and 1.05 meshes produced identical p-values and 95% cutoffs with the same basis and draws. |
| **V08 — Half-life search** | Five fixtures at `B=100,000` with the 0.5.0 replay and dense comparison | Pass | Zero omitted accepted probes or missed rejection gaps. 0.6.0 evaluated 276–332 points and the legacy schedule evaluated 566–2,106. |
| **V09 — Nyström local scaling and ties** | Partial-landmark near-tied blocks, as well as the full-landmark and Chetty comparisons | Pass | Partial-landmark production and dense projectors differed by 6.167e-16 in Frobenius norm. Block-mean averaging changed the projector by 5.472e-13. |
| **V10 — Chetty cross-host parity** | `am ~ fracblack`, `n=709`, `lon`/`lat`, `q=15`, `B=100,000`, `seed=42` across Python, R, and Stata | Pass | Python and R match bit-for-bit across SCPC, SPUR (`i0/i1/i0resid/i1resid`), LBM-GLS transformed SCPC, half-life `(330,986.71 m, Inf]`, and NN/ISO transforms; Stata matches `q`, `rank`, `cv05`, and SPUR p-values to all 14 digits (`~1e-7` slope/endpoint diff from CSV `float32` column default) |

---

## 2. V04 — SCPC Grid and Prefix Gate

Run `python -m scripts.validate_v04_scpc` from the repository root with the installed Python extension. The script compares all 79 candidate location prefixes and independently constructs both the location and conditional slope covariance families. Each cutoff or p-value is the worst case across those two families. Imhof integration and Brent root finding use the dense matrices. The 0.5.0 replay holds the selected basis fixed and uses the finite 1.05 grid and average-correlation tail rule from `c41aaaca`. The 0.6.0 and 1.025 grids extend through the same upper decay and include the exact co-location endpoint.

The gate requires relative length loss at most 0.002, independent reproduction of the reported cutoff within 0.001 and p-value within 0.000002, dense-grid cutoff difference at most 0.01 and 0.5%, dense-grid p-value difference at most 0.002, and rejection probability at most 0.052 at the off-grid probes. The probes include log-rate midpoints and refinements around sampled interior peaks. They assess mesh sensitivity on these fixtures.

| Geometry | `avc` | Selected / best `q` | Relative length gap | 1.10 cutoff | Cutoff delta vs 0.5.0 | P-value delta vs 0.5.0 | Absolute cutoff delta vs 1.025 | Absolute p-value delta vs 1.025 | Largest off-grid tail | Rust ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 0.0001 | 75 / 77 | 2.571e-04 | 2.0493682 | +0.00e+00 | +0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0499430 | 1653.1 |
| Ordinary | 0.003 | 25 / 25 | 0.000e+00 | 2.1530262 | -1.95e-10 | +4.93e-10 | 8.88e-16 | 1.11e-16 | 0.0497235 | 579.1 |
| Ordinary | 0.008 | 14 / 14 | 0.000e+00 | 2.2617686 | +0.00e+00 | +0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0488064 | 58.1 |
| Ordinary | 0.03 | 9 / 9 | 0.000e+00 | 2.6304608 | +0.00e+00 | +0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0473325 | 126.6 |
| Ordinary | 0.1 | 6 / 6 | 0.000e+00 | 3.4967957 | +0.00e+00 | +0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0464528 | 36.5 |
| Concentrated leverage | 0.0001 | 75 / 77 | 2.571e-04 | 4.3157044 | +5.58e-05 | +6.11e-08 | 3.80e-10 | 5.55e-17 | 0.0499731 | 756.6 |
| Concentrated leverage | 0.003 | 25 / 25 | 0.000e+00 | 3.8822326 | +9.84e-05 | +1.77e-07 | 1.16e-09 | 0.00e+00 | 0.0499776 | 425.7 |
| Concentrated leverage | 0.008 | 14 / 14 | 0.000e+00 | 3.9606651 | +1.49e-04 | +7.55e-07 | 3.85e-09 | 5.55e-17 | 0.0499901 | 29.4 |
| Concentrated leverage | 0.03 | 9 / 9 | 0.000e+00 | 4.0528021 | +9.29e-05 | +6.72e-07 | 2.65e-09 | 5.55e-17 | 0.0499700 | 31.8 |
| Concentrated leverage | 0.1 | 6 / 6 | 0.000e+00 | 4.6493817 | -1.22e-06 | -7.26e-08 | 2.20e-06 | 6.82e-08 | 0.0499991 | 34.5 |
| Clustered | 0.0001 | 74 / 75 | 1.014e-05 | 2.0659718 | +0.00e+00 | +0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0498754 | 640.0 |
| Clustered | 0.003 | 22 / 22 | 0.000e+00 | 2.2207650 | +3.76e-04 | +7.78e-05 | 2.06e-09 | 2.22e-16 | 0.0499154 | 150.9 |
| Clustered | 0.008 | 15 / 15 | 0.000e+00 | 2.3065300 | +7.04e-04 | +1.56e-04 | 5.68e-10 | 2.78e-16 | 0.0499905 | 27.0 |
| Clustered | 0.03 | 7 / 7 | 0.000e+00 | 2.4694618 | +0.00e+00 | +0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0495565 | 45.4 |
| Clustered | 0.1 | 6 / 6 | 0.000e+00 | 2.7756808 | +0.00e+00 | +0.00e+00 | 0.00e+00 | 0.00e+00 | 0.0482438 | 34.9 |

The greatest absolute dense-grid differences were 2.20e-6 for the cutoff and 6.82e-8 for the p-value. At concentrated-leverage `avc=0.03`, the independently calibrated slope cutoff was 4.0528021. The solver returned 4.0537109.

The ordinary fixture at `avc=0.03` retained its selected dimension and inference under a 100-fold coordinate rescaling. Both Chetty fits (`am ~ fracblack`, `n=709`) verified geographic units and `c0_phys * diameter = c0_norm` at relative tolerance 1e-14. Their slope p-values were 0.009530 for exact SCPC and 0.009091 for Nyström.

---

## 3. V04 — I(0) Grid Gate (`B = 100,000`, `q = 15`)

Evaluated across `ordinary_n80`, `clustered_n80` (8 clusters, SD `0.02`), `close_pair_n80` (pair separation `1e-4`), and `chetty_n709` (`am`, `lon`/`lat`) at `B = 100,000` inference and tuning draws (`seed = 42` for baseline `1.10` Rust timing and shared `e_inf` with descending eigenvectors `evecs[:, -q:][:, ::-1]` for the `1.10` vs `1.05` density comparison).

| Geometry | `n` | `m_1.10` | `m_1.05` | `p_1.10` | `p_1.05` | Absolute p-value delta | `cv05_1.10` | `cv05_1.05` | Absolute cutoff delta | Rust `B=100k` time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ordinary_n80` | 80 | 64 | 123 | 0.299167 | 0.299167 | `0.00e+00` | 1.029522 | 1.029522 | `0.00e+00` | 0.053 |
| `clustered_n80` | 80 | 62 | 118 | 0.040730 | 0.040730 | `0.00e+00` | 1.042420 | 1.042420 | `0.00e+00` | 0.056 |
| `close_pair_n80` | 80 | 110 | 213 | 0.000010 | 0.000010 | `0.00e+00` | 1.057222 | 1.057222 | `0.00e+00` | 0.071 |
| `chetty_n709` | 709 | 59 | 114 | 0.003600 | 0.003600 | `0.00e+00` | 0.994070 | 0.994070 | `0.00e+00` | 0.068 |

Conclusion: Increasing the I(0) nuisance mesh from ratio `1.10` (`59–110` points) to `1.05` (`114–213` points) yields zero measurable change in simulated p-value or 95% critical value across all four geometries, confirming the unified `1.10` log-rate mesh at `B = 100,000`.

---

## 4. V08 — Half-Life Search Gate

Run `cargo test -p spatial-core --release v08_release_gate -- --ignored --nocapture`. Each schedule uses the same point-null implementation, basis, quadrature, draws and exact acceptance rule at `q=15`, `B=100,000`, `seed=42`, and 95% confidence.

- The 0.5.0 replay uses the schedule at `c41aaaca`. It combines the 256-step compact grid with 8 probes per doubling below its first interior point and 4 above its last. It uses three adaptive rounds on eligible same-decision intervals, then bisects crossing brackets to the original width tolerance.
- The 0.6.0 schedule uses 8 probes per doubling between `d_min/32` and `10^6`, with exact zero and infinity and 20 bisection steps.
- The dense comparison uses 24 probes per doubling over that log range plus 256 uniform compact-scale steps and 24 bisection steps.

Each schedule found one component in every fixture. The columns for omissions and gaps count accepted dense probes outside the detected set and rejected dense probes inside it. Elapsed times are local observations and include preparation.

| Geometry | 0.6.0 evals (s) | Omitted / gaps | 0.5.0 evals (s) | Omitted / gaps | Dense evals (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 276 (2.64) | 0/0 | 566 (5.62) | 0/0 | 1041 (9.66) |
| Clustered | 285 (3.83) | 0/0 | 668 (8.10) | 0/0 | 1067 (16.58) |
| Close pair | 332 (5.47) | 0/0 | 2094 (28.94) | 0/0 | 1208 (17.70) |
| Borderline Matérn/exp | 276 (3.21) | 0/0 | 617 (7.33) | 0/0 | 1041 (10.74) |
| Chetty | 287 (3.22) | 0/0 | 2106 (22.51) | 0/0 | 1074 (18.42) |

For the ordinary fixture, the component runs from exact zero to the upper bracket bound. For the other fixtures it runs from the lower bracket bound to exact infinity. The table gives compactified bounds `t`, normalized half-lives `h_norm = t/(1-t)`, and physical half-lives `h_phys = diameter * h_norm`, in coordinate units for the synthetic fixtures and meters for Chetty. The test prints unrounded brackets and component bounds.

| Geometry | Schedule | Compactified `t` | Normalized `h` | Physical `h` |
| --- | --- | --- | --- | --- |
| Ordinary | 0.6.0 | [0.15214815425, 0.15214816485] | [0.17945134520, 0.17945135995] | [0.23052065788, 0.23052067682] |
| Ordinary | 0.5.0 | [0.15214812756, 0.15214815736] | [0.17945130807, 0.17945134952] | [0.23052061017, 0.23052066343] |
| Ordinary | Dense | [0.15214815497, 0.15214815515] | [0.17945134621, 0.17945134645] | [0.23052065917, 0.23052065948] |
| Clustered | 0.6.0 | [0.11564710705, 0.11564711532] | [0.13077031576, 0.13077032633] | [0.11590213680, 0.11590214617] |
| Clustered | 0.5.0 | [0.11564710736, 0.11564713717] | [0.13077031615, 0.13077035426] | [0.11590213715, 0.11590217093] |
| Clustered | Dense | [0.11564710964, 0.11564710976] | [0.13077031907, 0.13077031922] | [0.11590213974, 0.11590213987] |
| Close pair | 0.6.0 | [0.08295682223, 0.08295682847] | [0.09046119555, 0.09046120297] | [0.11620517131, 0.11620518084] |
| Close pair | 0.5.0 | [0.08295682073, 0.08295685053] | [0.09046119376, 0.09046122920] | [0.11620516901, 0.11620521453] |
| Close pair | Dense | [0.08295682427, 0.08295682440] | [0.09046119797, 0.09046119813] | [0.11620517442, 0.11620517462] |
| Borderline Matérn/exp | 0.6.0 | [0.07073563236, 0.07073563772] | [0.07612003088, 0.07612003708] | [0.09778271417, 0.09778272214] |
| Borderline Matérn/exp | 0.5.0 | [0.07073563337, 0.07073566318] | [0.07612003205, 0.07612006657] | [0.09778271568, 0.09778276001] |
| Borderline Matérn/exp | Dense | [0.07073563534, 0.07073563545] | [0.07612003433, 0.07612003446] | [0.09778271860, 0.09778271877] |
| Chetty | 0.6.0 | [0.03770728162, 0.03770728472] | [0.03918483524, 0.03918483859] | [330986.705164, 330986.733443] |
| Chetty | 0.5.0 | [0.03770726919, 0.03770729899] | [0.03918482182, 0.03918485400] | [330986.591786, 330986.863635] |
| Chetty | Dense | [0.03770728234, 0.03770728241] | [0.03918483602, 0.03918483609] | [330986.711759, 330986.712332] |

---

## 5. V09 — Nyström `A_r^{-1/2}` Local Scaling vs Block-Mean Averaging

### 5.1 Subspace Projector & `L(q)` Gate (`avc = 0.03`, `q = 8`)

Compared actual `A_r^{-1/2} = diag(lambda_r^{-1/2})` local scaling against block-mean eigenvalue averaging inside the tested tie blocks:

| Case | `n` | `m` | `tol` | `min_gap` | Frobenius distance between projectors | `L(A_r^{-1/2})` | `L(block_mean)` | Absolute length delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_tied_6x6` | 36 | 36 | `9.186e-13` | `0.0` | `3.041e-15` | 1.872735139 | 1.872735139 | `0.0` |
| `near_tied_1e14_6x6` | 36 | 36 | `9.186e-13` | `3.619e-14` | `3.864e-15` | 1.872735139 | 1.872735139 | `1.110e-15` |
| `general_n80_m32` | 80 | 32 | `9.322e-13` | `1.219e-02` | `0.0` | 1.887118784 | 1.887118784 | `0.0` |

### 5.2 Partial landmarks with tied local eigenvalue blocks

The Rust test `v09_partial_landmarks_with_near_tied_local_spectra` uses two concentric four-point subsets, each containing four of eight sites. Both local operators retain the leading near-tied block at `q=2`. It independently constructs the pooled projector by dense cross-kernel multiplication and compares actual local scaling with block-mean scaling. The production projector's Frobenius distance from the dense actual-scaling projector was 6.167e-16. The change from block-mean scaling was 5.472e-13. Both expected-length objectives were 3.747346905 at displayed precision.

### 5.3 Chetty Nyström vs Exact (`n = 709`, `am ~ fracblack`, `lon`/`lat`, `landmarks = 150`, `samples = 10`, `seed = 7`)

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
2. **True Brownian geometry & complete-block invariance:** Uses the unit-diameter centered Brownian covariance `-0.5 P (D / Delta) P` with symmetric `Omega^{1/2}` coloring (replacing non-orthogonal Cholesky coloring and eliminating eigenvector orientation artifacts) and expands `q` to complete tied blocks under the shared rank and gap rules in the numerical profile.
3. **SPUR `I(0)` / `I(1)` normalization and tuning:** Normalizes covariance shapes by trace (`Omega / tr(Omega)`), performs 20-candidate bounded strength tuning in `[0, 1]` with `B_tune = 100,000` independent tuning draws by default, and enforces uninformative-family detection (`PointNull` on degenerate `I(1)` alternatives, `UninformativeWithinProfile` when shape separation is within tolerance).
4. **Half-life uniform log-`h` search and exact endpoints:** Replaces the coarse `0.5.0` grid with 8 uniform log-`h` probes per doubling on `[max(d_min/32, ...), ...]` plus 20-step bisections, explicit `exact_zero` / `exact_inf` evaluation, and explicit `heuristic_complete` status rather than implying certified continuity.
5. **Physical coordinate & rate units:** Reports geographic distances in exact great-circle arc `meters` (radius `6,371,008.8 m`) and decay rates in `1/m`; reports Euclidean inputs in canonical `input_units` / `1/input_units`.

---

## 7. Automated Verification Summary

| Check | Observed result |
| --- | --- |
| `cargo fmt --all -- --check` and release Clippy with warnings denied | Both passed |
| `cargo test --workspace --release --exclude spatial-r` | 129 passed, 0 failed, 3 ignored |
| `cargo test -p spatial-core --release --features portable` | 114 passed, 0 failed, 3 ignored |
| `cargo test -p spatial-r --release` | 5 passed, 0 failed, 0 ignored |
| `pytest tests/python` with current dependencies | 34 passed, 0 failed, 0 skipped |
| `pytest tests/python` with Statsmodels 0.14.4 and SciPy 1.15.3 | 28 passed, 0 failed, 6 skipped because PyFixest was absent |
| R installed integration and calibration under `gctorture(TRUE)` | 1 installed integration script and 1 smoke check passed |
| Stata installed integration | 1 installed integration script passed |
| Cross-host Chetty parity with shared draws | 52 fits per host passed across Python, R, and Stata |
| V04 SCPC grid and prefix gate | 15 fixture/correlation combinations and 2 Chetty fits passed |
| V08 half-life release gate | 1 gate passed across 5 fixtures |
| V11 release benchmarks | 2 passed, 0 failed |

The default Rust suites leave the V08 release gate and both V11 benchmarks for explicit runs. The installed R and Stata scripts stop on assertion failure and report success for the whole script.
