# Spatial SPUR methods specification 0.7.0

**Status: active specification.** Methods **0.7.0** incorporates all normative
[0.6.0 chapters](../0.6.0/README.md) (`scpc.md`, `spur.md`,
`half-life-and-transforms.md`, `numerics.md`, `decisions.md`, `verification.md`,
and `sources.md`), adds [SVP (`svptest` and `svpscale`)](svp.md), and records
the additive extensions below.

## Additive 0.7.0 extensions

### 1. Native WLS in SCPC (`conditional_wls`)

- **Scope**: Strictly positive analytic/probability weights on non-absorbed
  linear regressions (`statsmodels` `WLS`, R `lm(weights = ...)`, Stata
  `regress [aw=/pw=]`). Frequency weights, weighted absorbed-FE models, and
  weighted SVP remain unsupported.
- **Scores and projection**: Fitted scores $s_i = w_i x_i \hat e_i$ and bread
  $(X^\top W X)^{-1}$ are invariant to positive weight rescaling and coincide
  with `conditional_ols` when $w_i \equiv c > 0$.
- **Conditional error benchmarks (`weight_benchmark` / `wbenchmark`)**:
  - `raw`: spatially correlated raw errors $\varepsilon \sim N(0, \sigma^2 \Sigma_c)$
    under the oblique WLS residualizer $M_{\text{WLS}}^\top = I - (W^{1/2} U)(X S^{-1} V \Sigma^{-1})^\top$.
  - `precision`: precision-weighted heteroskedastic errors
    $W^{1/2}\varepsilon \sim N(0, \sigma^2 \Sigma_c)$ under the symmetric
    projector $I - U U^\top$.
  - `both` *(default)*: conservative envelope taking the maximum over
    `{location, raw, precision}` across the calibration mesh in a single pass.

### 2. Rank-tolerant and non-formula residual SPUR (`i0resid`, `i1resid`)

- **Rank-tolerant residual projector**: `orthonormal_design_basis` applies
  column-equilibrated thin SVD (dropping zero columns and singular values
  $\sigma \le 10^{-10}\sigma_{\max}$) to construct the exact residual projector
  $M_X$ for rank-deficient designs (requiring $1 \le \operatorname{rank}(X) < n$,
  $q \le n - \operatorname{rank}(X)$, and $\mathbf 1_n \in \operatorname{col}(X)$).
  Full-rank coefficient identification remains enforced for `scpc` and the
  combined `spur` pipeline.
- **Non-formula design input**: Python and R `spurtest` accept `design=`
  (column names with an automatic intercept, a numeric matrix, or a numeric data
  frame) alongside a response column name, bypassing formula parsers on
  high-dimensional fixed-effect designs.

### 3. Site-clustered SPUR diagnostics and half-life (`cluster`)

- **Site validation**: Clusters must partition the sample into $m \ge 2$ sites
  with constant coordinates within each cluster (after geographic longitude/pole
  canonicalization) and $2 \le q < m$.
- **Levels (`i0`, `i1`, `spurhalflife`, `spurhalflife_point`)**: Collapse $y$
  to overflow-safe anchored site means $\bar y_g$ and evaluate the site-level
  SPUR procedure on the $m$ sites. Calibration is exact under the pure
  site-level spatial model $y = \mu \mathbf 1_n + A u_{\text{site}}$ (no
  observation-level nugget). Under unbalanced cluster sizes $n_g$, levels tests
  weight sites equally whereas intercept-only `i0resid`/`i1resid` weight sites
  by $n_g$.
- **Residuals (`i0resid`, `i1resid`)**: Project the site indicator matrix $A$
  through the observation-level design ($G = M_X A$) and take the leading $q$
  eigenvectors of $M_X A \Sigma_{\text{LBM,dm}} A^\top M_X$ (dense thin SVD on
  $G$ when $m \le 4{,}096$ and $n_{\text{obs}} m \le 4{,}096^2$, with a
  matrix-free thick-restart block-Krylov fallback otherwise). Since
  $A \mathbf 1_m = \mathbf 1_n \in \operatorname{col}(X)$,
  $G \mathbf 1_m = 0$ holds even for unbalanced $n_g$. Kernel projections
  evaluate $K_{\text{site}}(c)$ on the $m$ sites with $m_{\text{op}} = n_{\text{obs}}$
  and $c_{\text{ref}} = n_{\text{obs}} / (2 \operatorname{tr}(\Omega_B))$,
  preserving exact uniform site-duplication invariance and failing cleanly when
  the residual site rank is below $q$.

## Additional 0.7.0 sources

- **MW2025**: Müller, Ulrich K., and Mark W. Watson (October 2025).
  *Testing Coefficient Variability in Spatial Regression*. Princeton University
  working paper (`SVP.pdf`).
- **MWang2019**: Müller, Ulrich K., and Yulong Wang (2019).
  *Nearly Weighted Risk Minimal Unbiased Estimation*, *Journal of Econometrics*
  209(1), 18–34.
