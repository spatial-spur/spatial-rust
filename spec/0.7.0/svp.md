# SVP: Spatial coefficient variability testing and scale estimation

This chapter is normative for methods **0.7.0**, together with the
[scope and geometry contract](../0.6.0/README.md) and
[numerical profile](../0.6.0/numerics.md).

Provenance labels follow [0.6.0 conventions](../0.6.0/README.md): **[P]** published
definition/result, **[R]** published recommendation, **[A]** author-software
convention, **[D]** package decision, and **[I]** algebraic consequence.

## 1. Model, scores, and spatial geometry

**[P/D]** Consider a fitted unweighted OLS or ordinary 2SLS regression with $N$
observations across $m \ge 3$ declared spatial sites ($m = N$ without site
clustering), structural design $X$, instruments $Z$ when applicable, FE
residual-maker $F$, fitted structural residuals $\hat{e}$, and observation-level
regressor direction $d_{i,j}$ for target coefficient $j$:

- **OLS**: $d_{i,j} = (FX)_{i,j}$.
- **2SLS**: $d_{i,j} = (P_Z FX)_{i,j}$, where $P_Z$ projects onto $FZ$
  ([SVP.pdf §6]).

The site-level empirical score vector for coefficient $j$ is

$$
s_j = A^\top (d_{\cdot, j} \odot \hat{e}) \in \mathbb{R}^m,
$$

and the observation-level squared direction sum is $S_{d,j} = \sum_{i=1}^N d_{i,j}^2$.
Distances use `UnitDiameterGeometry` ($d_{gh} = D_{gh} / \Delta \in [0, 1]$, with
positive diameter $\Delta > 0$).

## 2. Demeaned Lévy–Brownian motion basis

**[P/I/D]** On unit-diameter distances $d_{gh}$, define the demeaned LBM
covariance

$$
\bar{\Sigma}_L^{(1)} = M_1\left(-\tfrac{1}{2} d\right)M_1 \in \mathbb{R}^{m\times m},
\qquad M_1 = I_m - \frac{1}{m}\mathbf{1}_m\mathbf{1}_m^\top.
$$

Let $U_q \in \mathbb{R}^{m \times q}$ collect the $q$ leading orthonormal
centered eigenvectors ($U_q^\top U_q = I_q$, $U_q^\top \mathbf{1}_m = 0$) with
raw eigenvalues $\tilde{\lambda}_1 \ge \dots \ge \tilde{\lambda}_q > 0$, and
define normalized eigenvalues $\lambda_r = \tilde{\lambda}_r / (\pi^2 \tilde{\lambda}_1)$
so that $\lambda_1 = 1/\pi^2$ (matching a demeaned Wiener process on $[0, 1]$
and `svp_test.m`). Complete
positive blocks are determined with operator size $m_{\mathrm{op}} = m$ under
`numerics.md` §2.1. A user-specified $q$ that splits a numerical tie fails with
`TiedEigenspace`.

**[D]** In `method = "nystrom"` (default when $m \ge 4500$), coordinates are
sorted in canonical order, $M$ subsets of size $\ell$ are drawn without
replacement using `ChaCha20Rng` (`RngStream::NystromSubsets`), each local
$\ell \times \ell$ demeaned LBM matrix is extended across all $m$ sites via
$\Phi_r = M_{1,m}(-\tfrac{1}{2} d_{mr}) V_r \mu_r^{-1/2}$, pooled into
$\Psi = M^{-1/2}[\Phi_1, \dots, \Phi_M]$, and diagonalized via $\Psi^\top \Psi$
to obtain $(\tilde{\Lambda}_q, U_q)$ before restoring caller site order.

## 3. `svptest`: stability test and automatic $q^*$ selection

**[P/D]** For coefficient $j$, form $y_{q,j} = U_q^\top s_j$. If $\|s_j\|_2 = 0$
or $\|y_{q,j}\|_2 \le 10^{-12}\|s_j\|_2$, reject with `DegenerateVariance`.
Otherwise the self-normalized statistic is

$$
\xi_q^s = \frac{\sum_{r=1}^q \lambda_r y_{q,j,r}^2}{\sum_{r=1}^q y_{q,j,r}^2}
\in [\lambda_q, \lambda_1].
$$

**[P/D]** Calibration evaluates the Gaussian Ornstein–Uhlenbeck location model
$\Omega_q(c) = U_q^\top K(c) U_q$ across `DecayMesh::build(&geom, avc, false)`
(default $\mathrm{avc} = 0.01$) plus exact $K(\infty)$. Null probabilities
$P_c(\tilde{\xi}_q^s > cv)$ reduce via $\Omega_q(c)^{1/2}(\Lambda_q - cv\, I_q)\Omega_q(c)^{1/2}$
to exact two-mode $\frac{2}{\pi}\arctan(\sqrt{\kappa_+ / |\kappa_-|})$ or
error-controlled adaptive `bilby` Imhof (1961) quadrature (`abs_tol = 1e-10`,
analytic tail bound $\le 10^{-11}$). Critical values bisect over $(\lambda_q, \lambda_1)$
with active-set pruning so $\max_{c \in \mathcal{C}} P_c(\tilde{\xi}_q^s > cv) \le \alpha$.

**[P/R/D]** When $q$ is omitted, candidate complete positive blocks $q \in [2, 50]$
are evaluated in parallel to find $\kappa_q$ solving
$P_{\kappa_q}(\check{\xi}_q^s > cv_{q,n}(\alpha)) = 0.5$ under i.i.d. errors and
$\beta_l - \beta = \kappa L(s_l)$ (using closed-form weights
$(\lambda_r - cv_{q,n})(1 + \kappa^2 \lambda_r)$ on the $\lambda_1 = 1/\pi^2$ scale), selecting $q^*$ minimizing
$\kappa_q$ (smallest $q$ on exact ties).

## 4. `svpscale`: variation magnitude estimator

**[P/R/D]** Using the same normalized eigenvalues $\lambda_r$ ($\lambda_1 = 1/\pi^2$,
with sample-size scale factor $s_L = m / (\pi^2 \tilde{\lambda}_1)$ converting $\hat\psi$
back to $\hat\kappa_{\mathrm{unit}} = \sqrt{m s_L}\,\hat\psi / S_{d,j}$). Over the
$m_{\text{grid}} = 100$ parameter grid ($5$ log-spaced $c_a = c_{\bar\rho}\exp(5a/4)$
$\times$ $20$ linearly spaced $\psi_b = 0.1 + 49.9b/19$, equal weights $w_i = 1/100$),
covariance $\Omega_{\theta_i} = \Omega_U(c_a) + \psi_b^2 \Lambda_q$ is factored
symmetrically.

Using $N \ge 500$ (`MIN_SCALE_DRAWS`, default `100_000`) stratified draws from the
equal mixture $f_p(y_s) = m_{\text{grid}}^{-1}\sum_i f_{\theta_i}(y_s)$ via
`ChaCha20Rng` (`RngStream::SvpScale`), the dual solver minimizes expected shortfall
loss $\frac{1}{m_{\text{grid}}}\sum_i \mathbb{E}_{\theta_i}[(\psi_i - \Psi(Y_s) U)_+]$
subject to $P_{\theta_i}(\Psi(Y_s) U > \psi_i) \le 1/2$, emitting
`SVP_MULTIPLIERS_UNCONVERGED` if tolerance is not met within `max_iter` (≥ 1).
Zero or orthogonal projected scores fail with `DegenerateVariance`. Pre-solved
multipliers may be supplied directly to evaluate additional regressions on the same
spatial map deterministically. Final evaluation uses exact regularized incomplete gamma
$P(a, x)$ (`libm::lgamma`) and reports:

$$
\hat{\kappa}_{\text{unit}} = \frac{\sqrt{m\, s_L}}{S_{d,j}}\,\hat{\psi}(U_q^\top s_j),
\qquad
\hat{\kappa}_{\text{phys}} = \frac{\hat{\kappa}_{\text{unit}}}{\sqrt{\Delta}},
\qquad
\sigma_{\Delta\beta}(d_0) = \hat{\kappa}_{\text{unit}}\sqrt{\frac{d_0}{\Delta}}.
$$

Default $d_0$ is $1{,}000{,}000\text{ m}$ (`1,000 km`) for geographic metrics and
$1.0$ input unit for Euclidean metrics.
