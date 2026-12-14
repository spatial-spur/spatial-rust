\name{spatial_fit}
\alias{spatial_fit}
\alias{as_spatial_fit}
\alias{as_spatial_fit.default}
\title{Supply a Fitted Linear Model for Spatial Inference}
\description{
Describe a fitted OLS, weighted least squares, or ordinary 2SLS regression once
and use it with \code{\link{scpc}}, \code{\link{svptest}}, or \code{\link{svpscale}}.
The original model is not refitted.
}
\usage{
spatial_fit(coefficients, design, residuals, instruments = NULL, weights = NULL,
  fixed_effects = NULL, data = NULL, outcome_scale = NULL)

as_spatial_fit(model)
}
\arguments{
\item{coefficients}{Numeric estimates in design column order. If both names and
column names are present they must agree.}
\item{design}{Numeric matrix or data frame of structural regressors in estimation
order, including an intercept column if estimated. Supply the original columns,
before applying weights or removing the specified fixed effects.}
\item{residuals}{One raw structural residual per fitted row, after accounting for
any fixed effects. With \code{na.exclude}, use the stored residuals without
reinstating omitted observations.}
\item{instruments}{For ordinary 2SLS, the full instrument matrix or numeric data
frame, including all exogenous regressors and any intercept.}
\item{weights}{Strictly positive analytic weights for plain WLS. Only
\code{scpc} supports weighted inference.}
\item{fixed_effects}{A matrix or data frame with a categorical ID column for
each absorbed effect. Supply only estimable slopes and omit absorbed columns
from both matrices. Requires \pkg{fixest}.}
\item{data}{Optional data frame of the fitted rows, for looking up coordinates,
site labels or row identifiers. Supplied row names must agree across inputs.}
\item{outcome_scale}{Optional maximum absolute outcome on the fitted rows,
\code{max(abs(y))}, before removing fixed effects. Supply this value when
subtracting a large level leaves rounding error in the fitted residuals.
Requires \code{fixed_effects}.}
\item{model}{A supported fitted model or an object returned by \code{spatial_fit}.}
}
\details{
\code{as_spatial_fit} is an S3 generic. A method for another class should extract
the exact estimation sample and return \code{spatial_fit(...)}. The default method
accepts \code{lm}, \code{fixest::feols}, and ordinary unweighted \code{ivreg}
objects from \pkg{ivreg} or \pkg{AER}. For \pkg{fixest} retain
\code{demeaned = TRUE} and use \code{data.save = TRUE} for named coordinate lookup.
Keep the fitting data unchanged before conversion. If row identities are
unavailable, pass \code{coords} in fitted order at inference time.

Use full-rank linear fits without offsets. Weighted IV, weighted absorbed effects,
frequency weights and robust or penalized estimators are unsupported. Ordinary
2SLS inference requires strong identification.
}
\value{An object of class \code{spatial_fit} containing the fitted sample and the
inputs for spatial inference.}
\examples{
d <- data.frame(y = mtcars$mpg, x = mtcars$wt, location = seq_len(nrow(mtcars)))
m <- lm(y ~ x, d)
s <- spatial_fit(coef(m), model.matrix(m), m$residuals, data = d)
scpc(s, coords_euclidean = "location", nthreads = 1L)
}
