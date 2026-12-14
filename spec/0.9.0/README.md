# Spatial SPUR methods specification 0.9.0

**Active specification.** This version incorporates [0.8.0](../0.8.0/README.md),
including its [0.6.0 chapters](../0.6.0/README.md) and [0.7.0 SVP methods](../0.7.0/svp.md).
The following extensions amend the fitted-state contract and support matrix.
The statistical calibrations, result schemas and random streams are unchanged.

## Supported fitted models

| Fit | Python | R | Stata |
| --- | --- | --- | --- |
| OLS | Statsmodels OLS, PyFixest feols, linearmodels PooledOLS and PanelOLS | lm, fixest feols | regress |
| Plain WLS for SCPC | Statsmodels WLS, PyFixest analytic weights, weighted PooledOLS or PanelOLS without effects | lm, fixest feols | regress with analytic or probability weights |
| Ordinary unweighted 2SLS | PyFixest Feiv, linearmodels IV2SLS | fixest feols, ivreg from ivreg or AER | ivregress 2sls without absorb |
| Unweighted absorbed effects | PyFixest categorical effects, PanelOLS entity and/or time effects | fixest categorical effects | one-way areg slopes, unconditional SCPC only |
| User-supplied fit | spatial_fit or as_spatial_fit dispatch | spatial_fit or as_spatial_fit S3 method | spatial_fit with materialized regressors |

Only SCPC supports WLS. Weights must be strictly positive. Weighted IV, weighted
absorbed effects, frequency weights, offsets, varying slopes, non-linear models,
penalization, and robust loss functions are excluded. SVP uses the same
unweighted fitted inputs. The existing bounds on strong-instrument interpretation
and the restrictions on the combined SPUR workflow still apply.

In linearmodels, PooledOLS and PanelOLS retain explicit weights even when
constant. IV2SLS stores only normalized weights. An all-ones IV weight vector
is equivalent to omitted weights, and nonconstant IV weights are rejected.

## Fitted-state contract

1. Use the exact fitted sample after missing values, subsets and singleton
   handling. Supply the complete coefficient vector in design order and one
   structural residual per observation. Include the intercept when estimated,
   except for intercepts absorbed by fixed effects. Preserve all nuisance
   columns even when reporting only selected coefficients. Do not refit a model
   from its formula or use first-stage residuals.
2. Python and R constructors accept the unweighted structural design and, for
   IV, a full instrument matrix including the exogenous columns. Labeled inputs
   must agree in order. Source data, when supplied, must refer to the same rows.
   Without verified row identities, supply coordinates directly in fitted order.
   Stata uses a named coefficient row vector and residual variable. Put endogenous
   regressors first and the constant last. Supply excluded instruments only.
   Posting replaces the active estimates. The variables must remain unchanged.
3. For generic absorbed effects in Python and R, supply categorical groups and
   raw slope columns. Project the design and instruments off the group indicators
   and check that the residuals already lie in the within space. With
   $r=\max_i|u_i|$ and $a$ the supplied maximum absolute fitted-sample outcome
   (zero if unavailable), require
   $\max_i |(Fu)_i-u_i|\leq\min(10^{-7}r+8\sqrt{N}\epsilon a,10^{-2}r)$,
   where $N$ is the fitted sample size and $\epsilon$ is binary64 machine
   epsilon. Retain the
   fitted rows. Use the same effect space to project conditional spatial
   directions. Reject absorbed or numerically unresolved columns before
   rescaling. Adapters may use the exact within matrices retained at estimation.
4. All hosts use the core to form the unweighted directions, coefficient
   bread and scores described in [SCPC](../0.6.0/scpc.md). The 2SLS directions
   are the projection of the structural design onto the instrument space.
   Equilibrate before projecting and reject rank supported only by roundoff.
   For SCPC, retain the inverse cross-product in equilibrated units and apply
   the two column scales separately to avoid losing diagonal or cross terms.
   Reject unrepresentable raw scores and unresolved reported influences.
   An all-zero instrument row has an exactly zero basis row. For SVP scale
   check squared direction norms on the requested columns only.
5. Validate the normal equations on the entire fitted space. For OLS use
   the orthonormal design basis U. For IV use Q times U, where Q spans the
   instruments and U spans the columns of Q'X. Compute the Euclidean norm
   of the residual projection with the existing SVD factors. Apply the
   [0.8.0 weighted tolerance](../0.8.0/README.md) with unit weights, ignoring
   residuals on all-zero design rows (all-zero instrument rows for IV).
   The fitted norm may be raised to the supplied maximum absolute outcome
   when a large level was absorbed. Retain the 1% relative cap. Stata also
   verifies the residual sum of squares to relative tolerance 1e-9.
   These checks detect inconsistent inputs but cannot establish the estimator,
   original row order, or instrument strength from numeric inputs alone.

## Verification

Compare direct fits and user-supplied fits against independent projected-design
calculations, explicit indicator regressions, and the existing WLS benchmarks.
Include reordered and omitted observations, weak numerical rank, unbalanced
panels, scaled columns, and stale residuals. Verify the same installed-package
and cross-host fixtures as in the incorporated specifications. The methods
version and finite-mesh profile advance to 0.9.0. The SCPC native interface is
version 10, SPUR remains at 7 and SVP at 1.
