# Spatial SPUR

Fit a regression in Python, R or Stata and use Spatial SPUR for spatial
correlation-robust inference (SCPC), spatial unit root diagnostics, half-life
confidence sets, coefficient variability tests and spatial transformations.
All three packages use the same Rust implementation.

[Version 0.9.0][release] adds a common `spatial_fit` interface for models
you have already estimated and expands support for weighted least squares,
instrumental variables and fixed effects. See the [supported models](#fitted-regressions-in-090)
or follow the [worked example in all three languages][guide].

## Installation

### Python

Use CPython 3.11 or newer. The wheels include the native library.

```sh
python -m pip install "spatial-spur==0.9.0" --extra-index-url https://spatial-spur.github.io/wheels/
python -c "import spatial_spur as sp; print(sp.__version__)"
```

Statsmodels is included. For PyFixest and linearmodels, install either extra
or both. On Intel Macs the PyFixest extra requires Python 3.11–3.13.

```sh
python -m pip install "spatial-spur[pyfixest,linearmodels]==0.9.0" --extra-index-url https://spatial-spur.github.io/wheels/
```

The [0.9.0 release][release] also provides direct downloads for
[macOS ARM64][wheel-mac-arm], [macOS Intel][wheel-mac-intel],
[Linux ARM64][wheel-linux-arm], [Linux x86-64][wheel-linux-x64],
[Windows x64][wheel-windows-x64], or [Python source][python-source] (source builds
require Cargo and Rust 1.93 or newer).

### R

Use R 4.2 or newer. R-universe provides macOS and Windows binaries.

```r
install.packages("spatialSpur", repos = c(
  "https://spatial-spur.r-universe.dev", "https://cloud.r-project.org"
))
library(spatialSpur)
packageVersion("spatialSpur")
```

To build from source, download the [vendored R archive][r-source].
You need Cargo, Rust 1.93 or newer and R's compilation tools. On Windows use
[Rtools](https://cran.r-project.org/bin/windows/Rtools/) and
`rustup target add x86_64-pc-windows-gnu` for x64 or `aarch64-pc-windows-gnullvm`
for ARM64.

```sh
R CMD INSTALL spatialSpur_0.9.0.tar.gz
```

### Stata

Use Stata 16 or newer. In a fresh session, install the package and check
that the native plugin reports specification 0.9.0.

```stata
net install spatial_spur, from("https://spatial-spur.github.io/stata") replace
scpc, capabilities
```

For offline installation, download the [Apple Silicon bundle][stata-arm],
[Intel Mac bundle][stata-intel], [Windows x64 bundle][stata-win] *(untested)*,
or [Linux x86-64 bundle][stata-linux] *(untested)*, unzip it, and point
`from()` to the unzipped directory. The Windows and Linux Stata plugins are
compiled and symbol-checked in CI, but have not yet been runtime-tested inside a
Windows or Linux Stata executable. To build from a checkout on macOS, Linux, or
Windows, use the [Unix build script][stata-unix-build] or
[Windows build script][stata-windows-build]. See the [release checklist][build]
for validation.

## Fit once and supply the locations

SCPC exposes the decay solver's achieved average correlation, residual, iteration
count, stopping criterion, and final normalized-rate bracket in
`mesh_summary["calibration"]` in Python and `mesh_summary$calibration` in R.
Stata stores these diagnostics in `e(calibration_achieved_avc)`,
`e(calibration_residual)`, `e(calibration_iterations)`,
`e(calibration_criterion)`, and `e(calibration_bracket_norm)`.

### Python

```python
import statsmodels.formula.api as smf
from spatial_spur import load_chetty_data, scpc, spur, svpscale, svptest

data = load_chetty_data().query("state not in ['AK', 'HI']")
data = data.dropna(subset=["am", "fracblack", "lat", "lon"])
fit = smf.ols("am ~ fracblack", data).fit()
print(scpc(fit, data, lon="lon", lat="lat"))
print(svptest(fit, data, lon="lon", lat="lat"))
print(svpscale(fit, data, lon="lon", lat="lat"))
result = spur("am ~ fracblack", data, lon="lon", lat="lat")
print(result.summary())
```

### R

```r
library(spatialSpur)
d <- subset(load_chetty_data(), !(state %in% c("AK", "HI")))
d <- d[complete.cases(d[c("am", "fracblack", "lat", "lon")]), ]
fit <- lm(am ~ fracblack, d)
scpc(fit, d, lon = "lon", lat = "lat")
svptest(fit, d, lon = "lon", lat = "lat")
svpscale(fit, d, lon = "lon", lat = "lat")
p <- spur(am ~ fracblack, d, lon = "lon", lat = "lat")
p$transformed
```

### Stata

Start with an empty dataset. With `latlong`, latitude goes in `s_1` and
longitude in `s_2`.

```stata
import delimited "https://raw.githubusercontent.com/spatial-spur/spatial-rust/v0.9.0/python/spatial_spur/data/chetty.csv", varnames(1) asdouble
drop if inlist(state, "AK", "HI") | missing(am, fracblack, lat, lon)
generate double s_1 = lat
generate double s_2 = lon
regress am fracblack
scpc, latlong weights
svptest, latlong
svpscale, latlong
spur am fracblack, latlong
```

For Statsmodels and R `lm`, you can pass the original estimation frame with
default row numbers even when responses and regressors repeat. Keep the
original order, especially when weights vary. The adapter checks the named
inputs saved by the fit. Use stable labels or fitted-order `coords` if inputs
are unnamed NumPy arrays or R stores transformed columns like `factor(x)`
that are absent from the supplied data.

For a separate coordinate table, set a unique index or row names before
fitting and preserve them, use a `row_id` column retained in both frames,
or pass `coords` in fitted order. R `lm` and direct Statsmodels fits generally
omit unused ID columns. A PyFixest fit needs stored data and either
matching fitted row values or an explicit `row_id` column. For R fixest, use
`demeaned = TRUE, data.save = TRUE`. A spatial cluster must identify one actual
site with constant coordinates across its fitted observations. Python's SPUR
formula workflows build their design in Patsy and fit it with Statsmodels.

SCPC returns coefficient-specific 95% critical values and separate
location-only `cv`. Python and R return spatial weights in the reported site
order. Stata’s `weights` option returns `e(W)` with `e(site_rows)`.
The full geometry and Nyström approximation are explicit choices. Approximate
results include the seed and landmark settings. An exact run has no
approximation seed.

The [methods specification and support matrix][methods] describe the statistical
scope, model requirements, geometry, and randomization.

## Fitted regressions in 0.9.0

Pass the fit directly to `scpc`, `svptest`, or `svpscale`. Weighted fits
work with `scpc` only.

| Model | Python | R | Stata |
| --- | --- | --- | --- |
| OLS | Statsmodels, PyFixest, linearmodels PooledOLS and PanelOLS | `lm`, `fixest::feols` | `regress` |
| Plain WLS | Statsmodels, PyFixest analytic weights, weighted PooledOLS and PanelOLS without effects | `lm`, `fixest::feols` | `regress` with analytic or probability weights |
| Ordinary unweighted 2SLS | PyFixest, linearmodels IV2SLS | `fixest::feols`, `ivreg` from ivreg or AER | `ivregress 2sls` |
| Absorbed effects | PyFixest, PanelOLS entity and/or time effects | `fixest::feols` | one-way `areg` (SCPC requires `uncond`) |

Both [Python extras](#python) include `pyhdfe` for multiway PyFixest fits
and PanelOLS effects. The generic
`fixed_effects` option requires `pyhdfe` in Python or `fixest` in R, even for
one effect. Keep the original fitting data intact until conversion. Use stable
row labels or fitted-order `coords` when the saved regressors repeat.

### Another regression package

Supply the exact fitted rows, all estimated coefficients, raw design columns
and structural residuals. The examples reuse the OLS fits above.

```python
from spatial_spur import as_spatial_fit, spatial_fit

s = spatial_fit(fit.params, fit.model.exog, fit.resid, data=data)
print(scpc(s, lon="lon", lat="lat"))
```

```r
s <- spatial_fit(coef(fit), model.matrix(fit), fit$residuals, data = d)
scpc(s, lon = "lon", lat = "lat")
```

When fixed effects absorb a large outcome level, rounding errors can remain
in the residuals. With `fixed_effects`, you can pass `outcome_scale=max(abs(y))`
using the original outcome on the fitted rows. PanelOLS supplies this value
automatically. Both checks on the residuals retain a 1% relative cap.

For another model class, register a Python function with
`@as_spatial_fit.register(MyModel)` or implement the R S3 method
`as_spatial_fit.MyModel`. Return `spatial_fit(...)` from the method.
In Stata, save a named coefficient row vector and a double-precision residual
variable, then run `spatial_fit if e(sample), coefficients(b) residuals(u)`.
This replaces the active estimation results. See `help spatial_fit`.

For 2SLS, give Python or R the full `instruments` matrix, including exogenous
regressors. Stata takes `endogenous()` and the excluded `instruments()` only.
Use strong instruments. For absorbed effects, Python and R take
`fixed_effects` group IDs and raw slope columns without an intercept.
For plain WLS, supply positive `weights` and unscaled regressors and errors.
Frequency weights, weighted IV, weighted absorbed effects, offsets, robust
losses and penalized fits are outside this interface.

## Performance and memory scaling (0.7.0)

The table below shows wall-clock time and isolated-process peak RSS (`ru_maxrss`)
across all Spatial SPUR 0.7.0 commands at default settings on synthetic geographic
`(lon, lat)` data (uniform over the contiguous US, one-regressor OLS `y ~ x`).
Measured in Python (`CPython 3.11`, Rust 0.7.0 with Apple `Accelerate`, default
multi-threaded workers) on an Apple M4 (10 cores, 24 GB RAM, macOS). Each cell
ran in a fresh child process, whose Python/NumPy/Pandas/Statsmodels baseline RSS
before calling Spatial SPUR was 153–155 MiB.

| Command | N = 500 | N = 2,000 | N = 10,000 | N = 20,000 |
| --- | ---: | ---: | ---: | ---: |
| `scpc` | 0.068 s / 161 MiB | 0.28 s / 243 MiB | 6.54 s / 407 MiB | 29.23 s / 462 MiB |
| `svptest` | 0.51 s / 199 MiB | 0.60 s / 264 MiB | 6.54 s / 480 MiB | 20.64 s / 665 MiB |
| `svpscale` | 17.35 s / 444 MiB | 18.29 s / 483 MiB | 24.55 s / 538 MiB | 47.16 s / 661 MiB |
| `spurtest (i0)` | 0.12 s / 204 MiB | 0.30 s / 254 MiB | 7.64 s / 215 MiB | 38.85 s / 258 MiB |
| `spurtest (i1)` | 0.064 s / 182 MiB | 0.094 s / 234 MiB | 1.58 s / 215 MiB | 7.10 s / 255 MiB |
| `spurtest (i0resid)` | 0.11 s / 210 MiB | 0.34 s / 255 MiB | 7.82 s / 214 MiB | 36.34 s / 260 MiB |
| `spurtest (i1resid)` | 0.055 s / 182 MiB | 0.14 s / 234 MiB | 1.66 s / 218 MiB | 6.49 s / 258 MiB |
| `spurhalflife` | 4.25 s / 210 MiB | 5.14 s / 255 MiB | 26.24 s / 199 MiB | 93.96 s / 246 MiB |
| `spurtransform (lbmgls)` | 0.015 s / 162 MiB | 0.57 s / 257 MiB | 6.38 s / 439 MiB | 20.20 s / 736 MiB |
| `spurtransform (nn)` | 0.002 s / 154 MiB | 0.004 s / 154 MiB | 0.008 s / 158 MiB | 0.030 s / 162 MiB |
| `spur` | 0.42 s / 217 MiB | 2.60 s / 356 MiB | 34.17 s / 464 MiB | 142.41 s / 745 MiB |

Default settings use `avc = 0.03` for `scpc`, `avc = 0.01` and auto-selected `q`
for `svptest`/`svpscale` (`100,000` draws for `svpscale`), and `q = 15` with
`100,000` simulation draws for `spurtest`, `spurhalflife`, and `spur`; under
`method = "auto"`, `scpc`, `svptest`, and `svpscale` switch to 1,000-landmark ×
20-sample Nyström approximation when the number of distinct sites `m >= 4,500`.
For `N > 4,096`, `lbmgls` whitening switches automatically from full `N x N`
eigendecomposition (`dsyevd_` on macOS/Accelerate; `faer` on Linux/Windows or
under `--features portable`) to exact co-located site reduction (using reduced
dense `m x m` eigendecomposition when distinct sites `m <= 4,096`) and
matrix-free Hale–Higham–Trefethen rational quadrature (`~1e-11` relative
accuracy) with Vecchia-preconditioned block-PCG above `4,096` distinct sites
(raising a resource-limit error near the `1e-10` eigenvalue cutoff for `m > 4,096`),
keeping every command across all 11 workflows under 750 MiB of total process RSS
even at `N = 20,000`.

## Performance compared with the original packages

Each cell below reports median compute wall-clock time (`old → 0.7.0 s` with speedup
in parentheses) on the first line and isolated-process peak RSS (`old → 0.7.0 MiB`
via `ru_maxrss`) on the second line. Both ran on the same Apple M4 Mac
(`CPython 3.11.15`, `R 4.6.2`, `StataNow/SE 19.5`) using each version's default
threading (without artificial single-thread caps). Each cell ran in an isolated
child process, excluding imports, data loading, and the initial OLS regression from
the timed loop for standalone SCPC (while peak RSS captures full process memory
including runtime startup overhead, and peak memory reached before cutoff on `>180 s`
timeouts).

| Workload | Python old → 0.7.0 | R old → 0.7.0 | Stata old → 0.7.0 |
| --- | ---: | ---: | ---: |
| Exact SCPC, 200 sites | 0.12 → 0.037 s (3.22×)<br>130 → 156 MiB | 0.13 → 0.039 s (3.33×)<br>280 → 84 MiB | 0.16 → 0.041 s (4.00×)<br>195 → 193 MiB |
| Exact SCPC, 1,000 sites | 0.50 → 0.12 s (4.10×)<br>182 → 187 MiB | 1.05 → 0.12 s (9.02×)<br>387 → 115 MiB | 0.99 → 0.14 s (7.34×)<br>230 → 226 MiB |
| Approximate SCPC, 4,500 sites | 8.16 → 1.62 s (5.03×)<br>1,119 → 374 MiB | 55.11 → 1.95 s (28.32×)<br>2,062 → 306 MiB | 41.06 → 1.87 s (22.01×)<br>880 → 422 MiB |
| Full SPUR workflow, 693 sites | 1.72 → 0.19 s (8.83×)<br>200 → 199 MiB | 10.99 → 0.19 s (56.67×)<br>443 → 120 MiB | 11.74 → 0.22 s (54.34×)<br>240 → 234 MiB |
| Half-life confidence set, 693 sites | 0.51 → 0.14 s (3.65×)<br>194 → 182 MiB | 1.37 → 0.14 s (10.06×)<br>377 → 105 MiB | 2.04 → 0.14 s (14.85×)<br>221 → 215 MiB |
| LBM-GLS transformation, 693 sites | 0.039 → 0.025 s (1.53×)<br>187 → 173 MiB | 0.48 → 0.024 s (19.83×)<br>171 → 95 MiB | 0.89 → 0.030 s (29.53×)<br>229 → 203 MiB |
| LBM-GLS transformation, 5,000 sites | 16.17 → 2.40 s (6.75×)<br>1,586 → 351 MiB | >180 → 1.94 s (>93.0×)<br>1,371 → 248 MiB | >180 → 2.01 s (>89.5×)<br>971 → 374 MiB |
| LBM-GLS transformation, 10,000 sites | 132.51 → 7.26 s (18.24×)<br>3,282 → 473 MiB | >180 → 4.72 s (>38.2×)<br>4,142 → 385 MiB | >180 → 4.73 s (>38.1×)<br>3,050 → 533 MiB |
| Full SPUR workflow, 5,000 sites | >180 → 9.96 s (>18.1×)<br>2,431 → 482 MiB | >180 → 12.65 s (>14.2×)<br>3,346 → 399 MiB | >180 → 10.48 s (>17.2×)<br>1,036 → 534 MiB |

The first six workloads ran one warmup plus three timed calls; the three large-`N`
workloads used a 180-second per-cell timeout (`>180`) with one warmup plus three
timed calls when warmup took under 5 s, one warmup plus one timed call for 5–30 s,
and one timed call otherwise. SCPC used `avc = 0.03` and `cvs = FALSE` on
synthetic Euclidean data (`y ~ x1`), with 20 samples of 1,000 landmarks (`seed = 1`)
at 4,500 sites. The 693-site SPUR cases used the contiguous-US commuting zones
(`am ~ fracblack`, geographic coordinates) with `q = 10`, `seed = 42`, and `500`
inference draws (`0.7.0` also drew `500` independent `nrep_tune` draws). The
5,000- and 10,000-site cases used synthetic Euclidean data (`y ~ x1`) at default
settings (`q = 15`, `100,000` simulation draws, `avc = 0.03`, `seed = 42`,
`cvs = FALSE`; plus `100,000` tuning draws in `0.7.0`).

![SPUR runtime and memory scaling across locations](docs/spur_scaling.png)

The figure extends the full `spur` workflow comparison across `N = 200` to `15,000`
locations under the same default settings and 180-second cutoff. Original R and
Stata hit the 180-second limit at `N = 2,000` and original Python hits it at
`N = 5,000`, whereas all three `0.7.0` runtimes finish through `N = 15,000` in
77–115 seconds while keeping peak RSS within 570–671 MiB across the `4,096` /
`4,500` large-`N` switch.

The original versions are pinned at the revisions below:

| Runtime | SCPC baseline | SPUR baseline |
| --- | --- | --- |
| Python | [scpc-python `83716a8`][old-scpc-python] | [spur-python `8c1a3b7`][old-spur-python] |
| R | [scpcR `e6e451c`][old-scpcr] | [spuR `ca70e08`][old-spur-r] |
| Stata | [scpc-stata `064a622`][old-scpc-stata] | [spur-stata `faaac27`][old-spur-stata] |

In an earlier 0.6.0 local rerun based on [spuR issue #2][spur-issue], a 1,000-site
workload used `q = 15` and 100,000 inference draws (plus 100,000 tuning draws).
With four Rust workers, the full workflow took 0.739 seconds versus 33.253 seconds
in public spuR (45.0×) and 9.223 seconds in the issue's Rcpp fork (12.5×). The
`i0resid` test took 0.227 seconds versus 20.708 seconds in public spuR (91.2×).
These were local timings on the same machine after warmup. [Rcpp fork revision][issue-fork]

## Citation and data attribution

If you use Spatial SPUR, cite Becker, Boll and Voth (2026). For SCPC, also cite
Müller and Watson (2022, 2023). For SPUR diagnostics, transformations or
half-life confidence sets, also cite Müller and Watson (2024). For `svptest` or
`svpscale`, also cite Müller and Watson (2025) and (for `svpscale`) Müller and Wang (2019).

- Becker, Sascha O., P. David Boll, and Hans-Joachim Voth (2026). “Testing and correcting for spatial unit roots in regression analysis.” *The Stata Journal* 26(2), 177–202. [DOI](https://doi.org/10.1177/1536867X261449932)
- Müller, Ulrich K., and Yulong Wang (2019). “Nearly Weighted Risk Minimal Unbiased Estimation.” *Journal of Econometrics* 209(1), 18–34.
- Müller, Ulrich K., and Mark W. Watson (2022). “Spatial Correlation Robust Inference.” *Econometrica* 90(6), 2901–2935. [DOI](https://doi.org/10.3982/ECTA19465)
- Müller, Ulrich K., and Mark W. Watson (2023). “Spatial Correlation Robust Inference in Linear Regression and Panel Models.” *Journal of Business & Economic Statistics* 41(4), 1050–1064. [DOI](https://doi.org/10.1080/07350015.2022.2127737)
- Müller, Ulrich K., and Mark W. Watson (2024). “Spatial Unit Roots and Spurious Regression.” *Econometrica* 92(5), 1661–1695. [DOI](https://doi.org/10.3982/ECTA21654)
- Müller, Ulrich K., and Mark W. Watson (2025). “Testing Coefficient Variability in Spatial Regression.” Working Paper, Princeton University.

The original packages provide BibTeX entries. [SCPC BibTeX][scpc-bib] ·
[SPUR BibTeX][spur-bib]

Software authors are P. David Boll, Daniel Goettlich, Sascha O. Becker, and
Hans-Joachim Voth. Ulrich K. Müller and Mark W. Watson developed the original
methods and reference implementations.

The commuting-zone example uses data from Raj Chetty, Nathaniel Hendren,
Patrick Kline, and Emmanuel Saez (2014), “Where Is the Land of Opportunity?
The Geography of Intergenerational Mobility in the United States,” *The
Quarterly Journal of Economics* 129(4), 1553–1623. The bundled CSV was converted
from the workbook in the Müller and Watson (2024) replication materials.
[Article](https://doi.org/10.1093/qje/qju022) ·
[Original data](https://doi.org/10.7910/DVN/NALG3E) ·
[Replication files](https://zenodo.org/records/11199509)

The software is [MIT licensed][license]. The bundled example data carry
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Data notices][data-notices]

[guide]: https://spatial-spur.github.io/spatial-spur/
[release]: https://github.com/spatial-spur/spatial-rust/releases/tag/v0.9.0
[wheel-mac-arm]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial_spur-0.9.0-cp311-abi3-macosx_11_0_arm64.whl
[wheel-mac-intel]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial_spur-0.9.0-cp311-abi3-macosx_10_12_x86_64.whl
[wheel-linux-arm]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial_spur-0.9.0-cp311-abi3-manylinux_2_28_aarch64.whl
[wheel-linux-x64]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial_spur-0.9.0-cp311-abi3-manylinux_2_28_x86_64.whl
[wheel-windows-x64]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial_spur-0.9.0-cp311-abi3-win_amd64.whl
[python-source]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial_spur-0.9.0.tar.gz
[r-source]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatialSpur_0.9.0.tar.gz
[stata-arm]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial-spur-stata-macos-arm64.zip
[stata-intel]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial-spur-stata-macos-x86_64.zip
[stata-win]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial-spur-stata-windows-x86_64.zip
[stata-linux]: https://github.com/spatial-spur/spatial-rust/releases/download/v0.9.0/spatial-spur-stata-linux-x86_64.zip
[stata-unix-build]: https://github.com/spatial-spur/spatial-rust/blob/main/scripts/build_stata_bundle.sh
[stata-windows-build]: https://github.com/spatial-spur/spatial-rust/blob/main/crates/spatial-stata/build_windows.ps1
[build]: https://github.com/spatial-spur/spatial-rust/blob/main/docs/releasing.md
[methods]: https://github.com/spatial-spur/spatial-rust/tree/main/spec/0.9.0
[old-scpc-python]: https://github.com/spatial-spur/scpc-python/tree/83716a88de329d834b7b981d9bab7d58791b1633
[old-spur-python]: https://github.com/spatial-spur/spur-python/tree/8c1a3b7b4f0151299f57d1283c2692cf92318ac5
[old-scpcr]: https://github.com/spatial-spur/scpcR/tree/e6e451cafacdfc6337e3ba398efc3eaecdf9b350
[old-spur-r]: https://github.com/spatial-spur/spuR/tree/ca70e08d1b80d2dc04205e654da6f7485e8af442
[old-scpc-stata]: https://github.com/spatial-spur/scpc-stata/tree/064a6227558cdbf9b206232378bd98e1f570524b
[old-spur-stata]: https://github.com/spatial-spur/spur-stata/tree/faaac276080e6bf389705ac00742db5841bb93d8
[spur-issue]: https://github.com/spatial-spur/spuR/issues/2
[issue-fork]: https://github.com/rariariari/spuR/tree/3904af4953633e08af2d2dd70b3042fa05a632b3
[scpc-bib]: https://github.com/spatial-spur/scpcR/blob/e6e451cafacdfc6337e3ba398efc3eaecdf9b350/CITATION.bib
[spur-bib]: https://github.com/spatial-spur/spuR/blob/ca70e08d1b80d2dc04205e654da6f7485e8af442/CITATION.bib
[license]: https://github.com/spatial-spur/spatial-rust/blob/main/LICENSE
[data-notices]: https://github.com/spatial-spur/spatial-rust/blob/main/python/spatial_spur/data/COPYRIGHTS.txt
