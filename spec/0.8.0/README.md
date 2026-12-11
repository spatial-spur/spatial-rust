# Spatial SPUR methods specification 0.8.0

**Status: active specification.** Methods **0.8.0** incorporates all normative
[0.6.0 chapters](../0.6.0/README.md) (`scpc.md`, `spur.md`,
`half-life-and-transforms.md`, `numerics.md`, `decisions.md`, `verification.md`,
and `sources.md`) and [0.7.0 SVP (`svptest` and `svpscale`)](../0.7.0/svp.md)
except as extended or amended below.

## Additive 0.8.0 extensions

### 1. Native WLS in SCPC (`conditional_wls`)

- **Scope**: Strictly positive analytic/probability weights on non-absorbed
  linear regressions (`statsmodels` `WLS`, R `lm(weights = ...)`, Stata
  `regress [aw=/pw=]`), supporting both conditional (`conditional_wls`) and
  unconditional (`uncond`) SCPC. Frequency weights, weighted absorbed-FE models,
  and weighted SVP remain unsupported.
- **Consolidated equilibrated preparation and normal-equation verification**:
  All hosts (Python, R, Stata) pass the raw design $X$, weights $w$, structural
  residuals $\hat e$, and full coefficient vector $\hat\beta$ to `spatial-core`.
  Square-root weights are normalized in $(0, 1]$ via
  $\tilde w_i^{1/2} = \sqrt{w_i} / \sqrt{\max_j w_j}$, and $X$ undergoes
  two-stage column equilibration ($X_{\text{unit}} = X S_x^{-1}$,
  $\tilde X = \tilde W^{1/2} X_{\text{unit}} S_t^{-1} = U \Sigma V^\top$).
  The core verifies the weighted normal equations
  $\|U^\top (\tilde w^{1/2} \circ \hat e)\|_2 \le 10^{-6}\|\tilde w^{1/2}\circ\hat e\|_2 + 64\sqrt{n}\,\varepsilon_{\text{mach}}(\|\tilde w^{1/2}\circ X\hat\beta\|_2 + \|\tilde w^{1/2}\circ\hat e\|_2)$
  and forms site influence values directly from $A = U \Sigma^{-1} V^\top$
  without squaring column scales into $(X^\top W X)^{-1}$, preserving both
  positive weight-scale invariance and slope-unit invariance across extreme
  scales, and coinciding with `conditional_ols` when $w_i \equiv c > 0$.
- **Conditional error benchmarks (`weight_benchmark` / `wbenchmark`)**:
  Using the same equilibrated thin SVD $\tilde X = U \Sigma V^\top$ with
  diagonal column scale $S = S_x S_t$, only allowed for `conditional_wls`
  (rejected on unweighted or `uncond` calls):
  - `raw`: worst case over `{location, raw}` with spatially correlated raw
    errors $\varepsilon \sim N(0, \sigma^2 \Sigma_c)$ under the oblique WLS
    residualizer
    $M_{\text{WLS}}^\top = I - (\tilde W^{1/2} U)(X S^{-1} V \Sigma^{-1})^\top$.
  - `precision`: worst case over `{location, precision}` with precision-weighted
    heteroskedastic errors $W^{1/2}\varepsilon \sim N(0, \sigma^2 \Sigma_c)$
    under the symmetric projector $I - U U^\top$.
  - `both` *(default)*: conservative envelope taking the maximum over
    `{location, raw, precision}` across the calibration mesh in a single pass.

### 2. Rank-tolerant and non-formula residual SPUR (`i0resid`, `i1resid`)

- **Rank-tolerant residual projector**: `orthonormal_design_basis` applies
  column-equilibrated thin SVD (dropping zero columns and singular values
  $\sigma \le 10^{-10}\sigma_{\max}$) to construct the exact residual projector
  $M_X$ for rank-deficient designs (requiring $1 \le \operatorname{rank}(X) < n$,
  $q \le n - \operatorname{rank}(X)$, and $\mathbf 1_n \in \operatorname{col}(X)$
  within tolerance scaled by $\operatorname{rank}(X)$). Full-rank coefficient
  identification remains enforced for `scpc` and the combined `spur` pipeline.
- **Non-formula design input**: Python and R `spurtest` accept `design=`
  (column names with an automatic intercept, an unlabeled numeric matrix, or a
  numeric data frame / labeled matrix aligned by row labels to `data`) alongside
  a response column name, bypassing formula parsers on high-dimensional
  fixed-effect designs.

### 3. Site-clustered SPUR diagnostics and half-life (`cluster`)

- **Site validation and `avc` scope**: Clusters must partition the sample into
  $m \ge 2$ sites with constant coordinates within each cluster (after
  geographic longitude/pole canonicalization) and $2 \le q < m$. For clustered
  `i0` and `i0resid`, the average-correlation bound (`avc = 0.03`) and decay
  mesh are calibrated over the $m$ distinct site pairs rather than the $n$
  observation pairs.
- **Levels (`i0`, `i1`, `spurhalflife`, `spurhalflife_point`)**: Collapse $y$
  to within-site order-independent, overflow-safe per-site means $\bar y_g$
  (rejecting site-mean variation indistinguishable from floating-point
  averaging roundoff, $\le 10^{-12}$ of the averaged observation scale, as
  degenerate) and evaluate the site-level SPUR procedure on the $m$ sites.
  Calibration is exact under the pure site-level spatial model
  $y = \mu \mathbf 1_n + A u_{\text{site}}$ (no observation-level nugget).
  Under unbalanced cluster sizes $n_g$, levels tests weight sites equally
  whereas intercept-only `i0resid`/`i1resid` weight sites by $n_g$.
- **Residuals (`i0resid`, `i1resid`)**: When cluster counts are uniform
  ($n_g \equiv k$) and $X$ is constant within every site ($X = A X_{\text{site}}$,
  including uniform site duplication), $M_X A = A M_{X_{\text{site}}}$ reduces
  identically to the site-level residual basis on $X_{\text{site}}$ with
  per-site means $\bar y_g$, guaranteeing bit-exact uniform site-duplication
  invariance across arbitrary spectra. Otherwise, project the site indicator
  matrix $A$ through the observation-level design ($G = M_X A$) and take the
  leading $q$ eigenvectors of $M_X A \Sigma_{\text{LBM,dm}} A^\top M_X$ (dense
  thin SVD on $G$ when $m \le 4{,}096$ and $n_{\text{obs}} m \le 4{,}096^2$,
  with a matrix-free thick-restart block-Krylov fallback otherwise). Since
  $A \mathbf 1_m = \mathbf 1_n \in \operatorname{col}(X)$,
  $G \mathbf 1_m = 0$ holds even for unbalanced $n_g$. Kernel projections
  evaluate $K_{\text{site}}(c)$ on the $m$ sites with $m_{\text{op}} = n_{\text{obs}}$
  and $c_{\text{ref}} = n_{\text{obs}} / (2 \operatorname{tr}(\Omega_B))$,
  canonicalizing each direction's sign by its earliest near-maximum site entry
  in $A^\top M_X R_q$ and failing cleanly when the residual site rank is below
  $q$. Consistent with
  MW2024 and [0.6.0 `spur.md`](../0.6.0/spur.md), calibration is exact under the
  pure site-level disturbance model $e = A u_{\text{site}}$ (no observation-level
  nugget); under unbalanced cluster sizes $n_g$, an additional observation-level
  i.i.d. error component lies outside the calibrated null family.
