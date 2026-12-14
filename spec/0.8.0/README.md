# Spatial SPUR methods specification 0.8.0

**Superseded by [0.9.0](../0.9.0/README.md).** Methods **0.8.0** incorporates all normative
[0.6.0 chapters](../0.6.0/README.md) (`scpc.md`, `spur.md`,
`half-life-and-transforms.md`, `numerics.md`, `decisions.md`, `verification.md`,
and `sources.md`) and [0.7.0 SVP (`svptest` and `svpscale`)](../0.7.0/svp.md)
except as extended or amended below.

## Additive 0.8.0 extensions

**Estimation frames with default row numbers.** For Statsmodels and R `lm`,
supplying the full estimation frame declares that its original row numbers
are intact. Apply fitted row selections and verify the retained input values
at those positions, allowing repeated responses and regressors. Warn when
ties with varying weights depend on this ordering. Partial tables still
require identifying information under [§4.1](../0.6.0/README.md#41-fitted-state-contract).
Default row numbers alone cannot identify rows in a separate coordinate table.

### 1. Native WLS in SCPC (`conditional_wls`)

- **Scope**: Strictly positive analytic/probability weights on non-absorbed
  linear regressions (`statsmodels` `WLS`, R `lm(weights = ...)`, Stata
  `regress [aw=/pw=varname]`), supporting both conditional (`conditional_wls`)
  and unconditional (`uncond`) SCPC. In Stata, `e(wexp)` must name a single
  existing numeric variable (volatile or order-dependent weight expressions are
  rejected before evaluation, and the variable's fitted values must remain
  unchanged between `regress` and `scpc`). Frequency weights, weighted
  absorbed-FE models, and weighted SVP remain unsupported.
- **Consolidated equilibrated preparation and normal-equation verification**:
  All hosts (Python, R, Stata) pass the raw design $X$, weights $w$, structural
  residuals $\hat e$, and full coefficient vector $\hat\beta$ to `spatial-core`
  (and Python rejects rank-truncated `statsmodels` pseudoinverse fits where the
  host dropped a regressor). Square-root weights are normalized in $(0, 1]$ via
  $\tilde w_i^{1/2} = \sqrt{w_i} / \sqrt{\max_j w_j}$, and $X$ undergoes
  two-stage column equilibration ($X_{\text{unit}} = X S_x^{-1}$,
  $\tilde X = \tilde W^{1/2} X_{\text{unit}} S_t^{-1} = U \Sigma V^\top$).
  A zero row of $X$ has zero leverage. Set the corresponding row of $U$
  to zero and exclude its residual from score and normal-equation norms,
  retaining the observation in the spatial sample.
  The core verifies the weighted normal equations
  $\|U^\top (\tilde w^{1/2} \circ \hat e)\|_2 \le \min\!\big(10^{-2}\|\tilde w^{1/2}\circ\hat e\|_2,\; 10^{-6}\|\tilde w^{1/2}\circ\hat e\|_2 + 64\sqrt{n}\,\varepsilon_{\text{mach}}(\|\tilde w^{1/2}\circ X\hat\beta\|_2 + \|\tilde w^{1/2}\circ\hat e\|_2)\big)$,
  rejects subnormal or overflowing influence scales cleanly, and forms site
  influence values directly from $H = U \Sigma^{-1} V^\top$ without squaring column scales into
  $(X^\top W X)^{-1}$, preserving positive weight-scale and slope-unit
  invariance and coinciding with `conditional_ols` when $w_i \equiv c > 0$.
  For $p$ regressors, set $H_{ij}$ to zero for both observed scores and
  calibration if
  $|H_{ij}| \le 8\sqrt{p}\,\varepsilon_{\rm mach}\|\tilde X_{i,:}\|_2
  \|\Sigma^{-2}V^\top e_j\|_2$. This bounds cancellation in
  $H=\tilde X V\Sigma^{-2}V^\top$ without forming the inverse cross-product.
  If this removes every nonzero contribution to a coefficient's score,
  report a precision error. For site incidence matrix $A$ (the identity
  for unclustered fits), a nonzero
  $\|A^\top\operatorname{diag}(\tilde u)H_j\|_2$ at or below
  $8\sqrt{p}\,\varepsilon_{\rm mach}\|\operatorname{diag}(\tilde u)\tilde X\|_F
  \|\Sigma^{-2}V^\top e_j\|_2$ requires a precision error.
- **Clustered SCPC scores**. Sum observation scores by site with compensated
  summation, using $H_{ij}\tilde u_i$ for WLS before restoring coefficient units.
  For each score column, give each site sum a roundoff allowance of
  $64\sqrt{n}\,\varepsilon_{\rm mach}$ times the sum of absolute terms at that
  site, with $n$ fitted observations. If all intervals share a common value,
  treat the centered column as zero. This avoids creating variation by
  rounding only some sites to zero.
  For unweighted fits with site score matrix $G$ and coefficient row $b^\top$
  of the inverse Hessian, a nonzero $\|G b\|_\infty$ at or below
  $8\sqrt{p}\,\varepsilon_{\rm mach}\sum_{l=1}^p |b_l|\,\|G_l\|_\infty$
  requires a precision error. Residual roundoff can also dominate a column
  without cancellation in $G b$. For each requested coefficient with positive
  $B_{jj}$, set $s_j=\|G b_j\|_\infty/\sqrt{B_{jj}}$, where $b_j^\top$ is
  row $j$ of the inverse Hessian $B$. Require a precision error if
  $0<s_j\le 8\sqrt{p}\,\varepsilon_{\rm mach}\max_l s_l$ over those coefficients.
  When $\|h_j\|_\infty\le 8\sqrt{p}\,\varepsilon_{\rm mach}|\hat\beta_j|$,
  also check the normal equation before centering. Require a precision
  error if $|\sum_g h_{gj}|>10^{-2}\sum_g |h_{gj}|$. These checks apply with
  one observation per site and when reporting a subset of coefficients.
- **Conditional error benchmarks (`weight_benchmark` / `wbenchmark`)**:
  Using the same equilibrated thin SVD $\tilde X = U \Sigma V^\top$ with
  diagonal column scale $S = S_x S_t$ (snapping cancellation noise in $H$ via
  a row-wise Cauchy–Schwarz roundoff bound before sign selection, matching
  OLS), each benchmark follows the inherited Müller–Watson conditional
  site-direction model of
  [0.6.0 `scpc.md` §4.2](../0.6.0/scpc.md#42-coefficient-specific-conditional-family)
  with $\eta \sim N(0, \sigma^2 K(c))$ and coefficient-specific direction
  matrices $S_j \in \mathbb R^{N \times m}$ formed by normalizing each site's
  column of $\operatorname{diag}(a_j) A$ (where $A \in \{0, 1\}^{N \times m}$
  is the site incidence matrix) to unit length (using the singleton convention
  $\operatorname{sgn}_+(0) = +1$ and zero vectors for multi-row zero-direction
  sites). Calibration covers these signed-direction families (plus the location
  family) rather than unsigned $\varepsilon \sim N(0, K(c))$, only for
  `conditional_wls` (rejected on unweighted or `uncond` calls):
  - `raw`: worst case over `{location, raw}` with signed raw errors
    $\varepsilon = S_j^{\text{raw}} \eta$ ($a_j^{\text{raw}} = \tilde W^{1/2} H_{:,j}$)
    under the oblique WLS residualizer
    $M_{\text{WLS}}^\top = I - (\tilde W^{1/2} U)(X S^{-1} V \Sigma^{-1})^\top$.
  - `precision`: worst case over `{location, precision}` with signed
    precision-weighted errors $W^{1/2}\varepsilon = S_j^{\text{prec}} \eta$
    ($a_j^{\text{prec}} = H_{:,j}$) under the symmetric projector
    $I - U U^\top$.
  - `both` *(default)*: conservative envelope taking the maximum over
    `{location, raw, precision}` across the calibration mesh in a single pass.

  With constant weights the two conditional families coincide. Use the
  same symmetric projector $I-UU^\top$ for all three benchmark choices.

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
  (preserving exact site values without recentering when $y$ is constant within
  every site; otherwise centering before averaging and rejecting site-mean
  variation indistinguishable from floating-point averaging roundoff,
  $\le 10^{-12}$ of the averaged observation scale, as degenerate) and evaluate
  the site-level SPUR procedure on the $m$ sites.
  Calibration is exact under the pure site-level spatial model
  $y = \mu \mathbf 1_n + A u_{\text{site}}$ (no observation-level nugget).
  Under unbalanced cluster sizes $n_g$, levels tests weight sites equally
  whereas intercept-only `i0resid`/`i1resid` weight sites by $n_g$.
- **Residuals (`i0resid`, `i1resid`)**: When cluster counts are uniform
  ($n_g \equiv k$) and $X$ is constant within every site ($X = A X_{\text{site}}$,
  including uniform site duplication), $M_X A = A M_{X_{\text{site}}}$ reduces
  identically to the site-level residual basis on $X_{\text{site}}$ with
  per-site means $\bar y_g$ (propagating within-site averaging uncertainty into
  the $10^{-12}$ zero-residual check), guaranteeing bit-exact uniform
  site-duplication invariance across arbitrary spectra. Otherwise, project the
  site indicator matrix $A$ through the observation-level design ($G = M_X A$)
  and take the leading $q$ eigenvectors of $M_X A \Sigma_{\text{LBM,dm}} A^\top M_X$
  (dense thin SVD on $G$ when $m \le 4{,}096$ and $n_{\text{obs}} m \le 4{,}096^2$,
  with a matrix-free thick-restart block-Krylov fallback otherwise, supplying
  the implicit $0$ successor eigenvalue at $q = \operatorname{rank}(G)$ for
  boundary-tie checks). Since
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
