\encoding{UTF-8}
\name{spatialSpur}
\alias{spatialSpur}
\alias{scpc}
\alias{print.scpc}
\alias{summary.scpc}
\alias{print.summary.scpc}
\alias{coef.scpc}
\alias{confint.scpc}
\alias{spur}
\alias{print.spatial_spur_pipeline}
\alias{summary.spatial_spur_pipeline}
\alias{spurtest}
\alias{spurtest_i0}
\alias{spurtest_i1}
\alias{spurtest_i0resid}
\alias{spurtest_i1resid}
\alias{print.spatial_spur_test}
\alias{summary.spatial_spur_test}
\alias{spurhalflife}
\alias{spurhalflife_point}
\alias{print.spatial_spur_halflife}
\alias{print.spatial_spur_halflife_point}
\alias{spurtransform}
\alias{svptest}
\alias{svpscale}
\alias{print.spatial_svp_test}
\alias{summary.spatial_svp_test}
\alias{print.spatial_svp_scale}
\alias{summary.spatial_svp_scale}
\alias{load_chetty_data}
\alias{spatial_build_info}
\title{Spatial Correlation-Robust Inference, SVP Stability Tests, and SPUR Diagnostics}
\description{
Calculate spatial correlation-robust intervals for fitted linear regressions,
test for spatially varying coefficients (\code{svptest}) and estimate variation
scale (\code{svpscale}), run spatial unit root diagnostics, invert spatial
half-life tests, and transform spatial observations. The functions use a shared
native numerical engine.
}
\usage{
scpc(model, data = NULL, lon = NULL, lat = NULL, coords_euclidean = NULL,
  cluster = NULL, ncoef = NULL, avc = 0.03, method = "auto",
  large_n_seed = 1, uncond = FALSE, cvs = FALSE, backend = NULL,
  nthreads = NULL, coords = NULL, geographic = FALSE, row_id = NULL,
  units = NULL, inference = NULL, landmarks = 1000L,
  landmark_samples = 20L, cv_tolerance = 0.001, weight_benchmark = NULL)

spur(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
  q = 15, nrep = NULL, nrep_tune = NULL, seed = 42, avc = 0.03,
  uncond = FALSE, cvs = FALSE, backend = NULL, nthreads = NULL,
  draws = NULL, tuning_draws = NULL, method = "auto", large_n_seed = 1)

spurtest(formula, data, test, lon = NULL, lat = NULL, coords_euclidean = NULL,
  q = 15, nrep = NULL, nrep_tune = NULL, seed = 42, backend = NULL,
  nthreads = NULL, draws = NULL, tuning_draws = NULL, design = NULL,
  cluster = NULL)
spurtest_i0(formula, data, ...)
spurtest_i1(formula, data, ...)
spurtest_i0resid(formula, data, ...)
spurtest_i1resid(formula, data, ...)

spurhalflife(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
  q = 15, nrep = NULL, level = 95, normdist = FALSE, seed = 42,
  backend = NULL, nthreads = NULL, draws = NULL, cluster = NULL)

spurhalflife_point(formula, data, h0, lon = NULL, lat = NULL, coords_euclidean = NULL,
  q = 15, nrep = NULL, level = 95, normdist = FALSE, seed = 42,
  backend = NULL, nthreads = NULL, draws = NULL, cluster = NULL)

spurtransform(formula, data, lon = NULL, lat = NULL, coords_euclidean = NULL,
  prefix = "h_", transformation = "lbmgls", radius = NULL,
  clustvar = NULL, backend = NULL, nthreads = NULL, replace = FALSE)

svptest(model, data = NULL, lon = NULL, lat = NULL, coords_euclidean = NULL,
  cluster = NULL, parm = NULL, avc = 0.01, q = NULL, alpha = 0.05,
  method = "auto", large_n_seed = 1, landmarks = 1000L,
  landmark_samples = 20L, cv_tolerance = 1e-5, backend = NULL,
  nthreads = NULL, coords = NULL, geographic = FALSE,
  row_id = NULL, units = NULL)

svpscale(model, data = NULL, lon = NULL, lat = NULL, coords_euclidean = NULL,
  cluster = NULL, parm = NULL, avc = 0.01, q = NULL,
  reference_distance = NULL, seed = 42, nrep = 100000L,
  max_iter = 200L, multipliers = NULL, method = "auto",
  large_n_seed = 1, landmarks = 1000L, landmark_samples = 20L,
  backend = NULL, nthreads = NULL, coords = NULL,
  geographic = FALSE, row_id = NULL, units = NULL)

load_chetty_data()
spatial_build_info()

\method{print}{scpc}(x, ...)
\method{summary}{scpc}(object, ...)
\method{print}{summary.scpc}(x, ...)
\method{coef}{scpc}(object, ...)
\method{confint}{scpc}(object, parm, level = 0.95, ...)
\method{print}{spatial_spur_halflife}(x, ...)
\method{print}{spatial_spur_halflife_point}(x, ...)
\method{print}{spatial_spur_test}(x, ...)
\method{summary}{spatial_spur_test}(object, ...)
\method{print}{spatial_spur_pipeline}(x, ...)
\method{summary}{spatial_spur_pipeline}(object, ...)
\method{print}{spatial_svp_test}(x, ...)
\method{summary}{spatial_svp_test}(object, ...)
\method{print}{spatial_svp_scale}(x, ...)
\method{summary}{spatial_svp_scale}(object, ...)
}
\arguments{
\item{model}{An \code{lm}, \code{fixest::feols}, ordinary unweighted
\code{ivreg}, or \code{\link{spatial_fit}} object, or a class with an
\code{\link{as_spatial_fit}} method. Only \code{scpc} accepts positive
analytic weights on plain regressions without instruments or absorbed effects.
For fixest, retain fitted matrices with \code{demeaned = TRUE}. Save source rows
with \code{data.save = TRUE} to look up coordinates by name.}
\item{data}{A data frame containing coordinates and, for formula interfaces,
analysis variables.}
\item{lon, lat}{The names of geographic coordinate columns in degrees.}
\item{coords_euclidean}{Names of Euclidean coordinate columns.}
\item{coords}{A numeric coordinate matrix in fitted observation order.}
\item{geographic}{Whether \code{coords} contains longitude and latitude.}
\item{row_id}{A unique identifier column retained in both the fit and the
supplied data. For \code{lm}, the original estimation frame may have repeated
values and default row names. Keep its original order, especially when weights
vary. For a separate coordinate table or when saved model columns such as
\code{factor(x)} are absent from \code{data}, set unique row names before
fitting and preserve them, or pass \code{coords} in fitted order.}
\item{cluster}{A site label column or a fitted-order site label vector. For clustered \code{spurtest} and \code{spurhalflife}, the average-correlation bound is calibrated over distinct site pairs and assumes a pure site-level spatial disturbance (no observation-level nugget).}
\item{units}{A descriptive label for the supplied coordinate units.}
\item{ncoef}{The number of coefficients to report.}
\item{avc}{The upper bound on average pairwise correlation.}
\item{method}{Spatial geometry choice \code{"auto"}, \code{"exact"}, or \code{"nystrom"}.}
\item{large_n_seed, landmarks, landmark_samples}{Settings for the Nyström ensemble (\code{landmarks >= 3} for \code{svptest} and \code{svpscale}).}
\item{uncond, inference}{Select conditional OLS, conditional WLS, conditional ordinary 2SLS, or
unconditional inference.}
\item{weight_benchmark}{Conditional signed-direction error benchmark (inheriting the Müller–Watson signed site-direction model rather than unsigned spatial errors) for weighted \code{lm} fits in \code{scpc}:
\code{"both"} (default conservative envelope over raw and precision benchmarks),
\code{"raw"}, or \code{"precision"}. Must be \code{NULL} for unweighted or unconditional calls.}
\item{cvs}{Whether to return additional critical values.}
\item{cv_tolerance}{The critical-value solver tolerance (in t units for \code{scpc} or \eqn{\xi_q^s} scale units for \code{svptest}).}
\item{backend}{Native backend selector \code{"rust"} or \code{"auto"}.}
\item{nthreads}{Optional positive native thread budget.}
\item{formula}{A regression formula, one-response formula, or supplied variable
names, depending on the procedure.}
\item{test}{One of \code{"i0"}, \code{"i1"}, \code{"i0resid"}, or \code{"i1resid"}.}
\item{design}{Optional non-formula residual design for \code{i0resid} and \code{i1resid}:
a character vector of column names in \code{data} (an intercept is prepended automatically),
an unlabeled numeric matrix, or a numeric data frame / labeled matrix matched by row names to \code{data}. When supplied, \code{formula} names the response column.}
\item{q}{The number of low-frequency spatial directions (\code{NULL} selects optimal \code{q} automatically in \code{svptest} and \code{svpscale}).}
\item{nrep}{Requested simulation draws. Defaults to 100,000 (minimum 500 when fitting multipliers in \code{svpscale}) or the width of the supplied draw matrix.}
\item{nrep_tune}{Optional tuning draw count when seeding diagnostics in the core.}
\item{seed}{Unsigned 32-bit integer seed in \code{[0, 2^32 - 1]} for core ChaCha20 simulation draws. Caller R RNG state is never read or modified.}
\item{h0}{Point-null half-life value in \code{[0, Inf]} for \code{spurhalflife_point}.}
\item{draws, tuning_draws}{Optional matrices with \code{q} rows of independent
standard Gaussian drivers for inference and tuning. Half-life uses one draw matrix.}
\item{level}{Confidence level (in percent for \code{spurhalflife} and \code{spurhalflife_point}, or as a fraction in \code{(0, 1)} for \code{confint.scpc}).}
\item{normdist}{Return half-life in sample diameters when true.}
\item{prefix}{Prefix for transformed columns.}
\item{transformation}{One of \code{"lbmgls"}, \code{"nn"}, \code{"iso"}, or \code{"cluster"}.}
\item{radius}{A strictly positive ISO radius in input units or meters for geography.}
\item{clustvar}{Site label column for cluster demeaning.}
\item{replace}{Allow replacement of existing output columns in the returned data.}
\item{x, object}{A fitted result object returned by \code{scpc}, \code{summary.scpc}, \code{spur}, \code{spurtest}, \code{spurhalflife}, \code{spurhalflife_point}, \code{svptest}, or \code{svpscale}.}
\item{parm}{Optional vector of coefficient names or 1-based indices for \code{confint.scpc}, \code{svptest}, or \code{svpscale}.}
\item{alpha}{Nominal significance level in \code{(0, 1)} used for automatic \code{q} selection and \code{cv_alpha} in \code{svptest}.}
\item{reference_distance}{Physical reference distance \eqn{d_0} for \code{sigma_delta_beta} in \code{svpscale}. Defaults to \code{1e6} meters for geographic coordinates and \code{1.0} otherwise.}
\item{max_iter}{Maximum dual optimization iterations for Lagrange multipliers in \code{svpscale}.}
\item{multipliers}{Optional 100-element Lagrange multiplier vector or \code{spatial_svp_scale} object to reuse in \code{svpscale}.}
\item{...}{Additional arguments passed to \code{spurtest} or S3 print and summary methods.}
}
\value{
\code{scpc} returns coefficient estimates, uncertainty, effective critical values
and a spatial basis in the reported site order. Valid conditional 2SLS t intervals
assume strong identification (for weak IV, scalar Anderson--Rubin testing is
recommended). Diagnostics return likelihood
ratios, p-values, critical values, and tuned alternatives; \code{spur} runs the
SPUR diagnostics and returns both the levels SCPC fit and the no-intercept
LBM-GLS transformed SCPC fit; \code{spurtransform} evaluates formula terms or
variable names on complete cases and returns the augmented data frame;
\code{spurhalflife} returns half-life confidence intervals and matrices of confidence
components with units and normalization using spec 0.9.0;
\code{spurhalflife_point} returns point-null test exceedance counts, p-values, and
acceptance indicators; \code{svptest} returns the \enc{Müller}{Muller}--Watson (2025)
coefficient stability test statistics, p-values, critical values, selected
dimension \code{q}, and eigenvalues; \code{svpscale} returns nearly median-unbiased
LBM scale estimates (\code{kappa_unit}, \code{kappa_phys}, \code{sigma_delta_beta}),
raw \code{psi_hat}, and reusable Lagrange multipliers; \code{load_chetty_data} returns the Chetty et al. commuting-zone
example data frame; and \code{spatial_build_info} returns the compiled methods
version and provider.
}
\examples{
d <- load_chetty_data()
d <- d[complete.cases(d[c("am", "fracblack", "lat", "lon")]), ][1:60, ]
fit <- lm(am ~ fracblack, d)
scpc(fit, d, lon = "lon", lat = "lat", nthreads = 1L)
svptest(fit, d, lon = "lon", lat = "lat", parm = "fracblack", nthreads = 1L)
}
