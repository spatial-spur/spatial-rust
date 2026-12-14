//! Regression-side preparation for exact and Nyström SCPC. All matrices are row-major.

use crate::scpc_op::{run_scpc_prepared, ConditionalFamily, Residualize, ScpcRequest};
use crate::{
    checked_len, linalg, nystrom::normalize_coords, AdvisoryFlags, CoreError, Metric, ScpcOutput,
};

const RANK_TOL: f64 = 1e-10;
const RANK_WARNING_MULTIPLIER: f64 = 10.0;

/// Observation-level weighted least squares inputs consolidated in the core.
#[derive(Clone, Copy)]
pub struct WlsInputs<'a> {
    /// Strictly positive analytic/sampling weights (length `n_obs`).
    pub weights: &'a [f64],
    /// Fitted structural residuals `y - X beta` (length `n_obs`).
    pub residuals: &'a [f64],
    /// Full fitted coefficient vector (length `design_cols`).
    pub full_coefficients: &'a [f64],
}

/// Inputs extracted from the fitted host model. All indices are zero-based.
#[derive(Clone, Copy)]
pub struct ScpcPreparation<'a> {
    pub n_sites: usize,
    pub n_obs: usize,
    pub n_scores: usize,
    /// Estimates of the selected coefficients, in the order of the bread rows.
    pub coefficients: &'a [f64],
    /// Leading k rows of the inverse total Hessian (k × n_scores), in fitted score order.
    /// Must be empty when `wls` is `Some` (computed directly in equilibrated coordinates).
    pub bread: &'a [f64],
    /// Column scales S when bread is stored as S B S. Empty for ordinary raw bread.
    pub bread_scales: &'a [f64],
    /// Fitted score contribution for each observation (n_obs × n_scores).
    /// Must be empty when `wls` is `Some` (computed directly in equilibrated coordinates).
    pub scores: &'a [f64],
    /// Actual regressor columns, including the fitted intercept, before FE absorption.
    /// For IV these are the fitted structural regressors. Conditional inference and WLS require them.
    pub design: Option<&'a [f64]>,
    pub design_cols: usize,
    /// Full instrument design, including exogenous regressors and the fitted intercept.
    pub instruments: Option<&'a [f64]>,
    pub instrument_cols: usize,
    /// Optional fitted regressor matrix in the score columns' order (n_obs × n_scores).
    /// Otherwise OLS uses the supplied design and IV computes P_Z X in the core.
    pub direction_design: Option<&'a [f64]>,
    pub cluster_ids: Option<&'a [usize]>,
    /// One-way fixed effects; the same groups are applied later to spatial directions.
    pub fixed_effects: Option<&'a [usize]>,
    /// Optional consolidated WLS inputs (weights, residuals, full coefficients).
    pub wls: Option<WlsInputs<'a>>,
}

/// Owned conditional projection inputs for an additional calibration family (e.g. WLS envelope).
#[derive(Debug)]
pub struct ConditionalInputs {
    pub xj: Vec<f64>,
    pub xjs: Vec<f64>,
    pub proj_u: Vec<f64>,
    pub proj_v: Option<Vec<f64>>,
    pub proj_rank: usize,
}

#[derive(Debug)]
pub struct PreparedScpcInputs {
    /// Scaled influence contributions for each site, separate from coefficient estimates.
    pub wj: Vec<f64>,
    pub xj: Option<Vec<f64>>,
    pub xjs: Option<Vec<f64>>,
    /// Left and right projection factors, already transposed as required for IV or raw-error WLS.
    pub proj_u: Option<Vec<f64>>,
    pub proj_v: Option<Vec<f64>>,
    pub proj_rank: usize,
    /// Optional secondary conditional benchmark (populated when WLS uses `WeightBenchmark::Both`).
    pub extra_conditional: Option<ConditionalInputs>,
}

fn check_matrix(a: &[f64], rows: usize, cols: usize) -> Result<(), CoreError> {
    if a.len() != checked_len(&[rows, cols])? || a.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "SCPC model matrix has invalid dimensions or non-finite entries",
        ));
    }
    Ok(())
}

impl ScpcPreparation<'_> {
    fn validate(&self) -> Result<(), CoreError> {
        let k = self.coefficients.len();
        if self.n_sites < 2
            || self.n_obs < self.n_sites
            || k == 0
            || k > self.n_scores
            || [
                self.n_obs,
                self.n_scores,
                self.design_cols,
                self.instrument_cols,
            ]
            .into_iter()
            .any(|v| v > i32::MAX as usize)
        {
            return Err(CoreError::invalid_input("invalid SCPC model dimensions"));
        }
        check_matrix(self.coefficients, 1, k)?;
        if let Some(wls) = self.wls {
            if self.instruments.is_some()
                || self.fixed_effects.is_some()
                || self.direction_design.is_some()
            {
                return Err(CoreError::invalid_input(
                    "weighted SCPC supports non-absorbed WLS fits only",
                ));
            }
            if !self.bread.is_empty() || !self.bread_scales.is_empty() || !self.scores.is_empty() {
                return Err(CoreError::invalid_input(
                    "WLS SCPC preparation takes design, weights, and residuals without host scores or bread",
                ));
            }
            if self.design.is_none() || self.design_cols != self.n_scores {
                return Err(CoreError::invalid_input(
                    "WLS SCPC preparation requires the fitted design matrix",
                ));
            }
            check_weights(wls.weights, self.n_obs)?;
            check_matrix(wls.residuals, self.n_obs, 1)?;
            check_matrix(wls.full_coefficients, 1, self.n_scores)?;
            if self.coefficients != &wls.full_coefficients[..k] {
                return Err(CoreError::invalid_input(
                    "WLS selected coefficients must match the leading full_coefficients entries",
                ));
            }
        } else {
            check_matrix(self.bread, k, self.n_scores)?;
            check_matrix(self.scores, self.n_obs, self.n_scores)?;
            if !self.bread_scales.is_empty()
                && (self.bread_scales.len() != self.n_scores
                    || self.bread_scales.iter().any(|&v| !v.is_finite() || v <= 0.))
            {
                return Err(CoreError::invalid_input("invalid fitted design scales"));
            }
        }
        if let Some(ids) = self.cluster_ids {
            if ids.len() != self.n_obs || ids.iter().any(|&g| g >= self.n_sites) {
                return Err(CoreError::invalid_input("invalid SCPC cluster indices"));
            }
            let mut seen = vec![false; self.n_sites];
            for &g in ids {
                seen[g] = true;
            }
            if seen.contains(&false) {
                return Err(CoreError::invalid_input(
                    "SCPC cluster indices must cover the spatial sites",
                ));
            }
        } else if self.n_obs != self.n_sites {
            return Err(CoreError::invalid_input(
                "SCPC requires cluster indices when observations exceed sites",
            ));
        }
        if let Some(ids) = self.fixed_effects {
            if ids.len() != self.n_obs || ids.iter().any(|&g| g >= self.n_obs) {
                return Err(CoreError::invalid_input(
                    "invalid SCPC fixed-effect indices",
                ));
            }
        }
        if let Some(a) = self.design {
            if self.design_cols == 0
                || (self.direction_design.is_none() && self.design_cols != self.n_scores)
            {
                return Err(CoreError::invalid_input(
                    "SCPC design columns do not match the fitted scores",
                ));
            }
            check_matrix(a, self.n_obs, self.design_cols)?;
        } else if self.design_cols != 0
            || self.instruments.is_some()
            || self.direction_design.is_some()
        {
            return Err(CoreError::invalid_input(
                "conditional SCPC inputs require a model design",
            ));
        }
        if let Some(z) = self.instruments {
            if self.instrument_cols == 0 {
                return Err(CoreError::invalid_input(
                    "IV residualizer is rank deficient: empty instrument design",
                ));
            }
            check_matrix(z, self.n_obs, self.instrument_cols)?;
        } else if self.instrument_cols != 0 {
            return Err(CoreError::invalid_input(
                "instrument columns require an instrument matrix",
            ));
        }
        if let Some(x) = self.direction_design {
            check_matrix(x, self.n_obs, self.n_scores)?;
        }
        Ok(())
    }
}

fn check_weights(weights: &[f64], n_obs: usize) -> Result<f64, CoreError> {
    if weights.len() != n_obs {
        return Err(CoreError::invalid_input(
            "regression weights length does not match observation count",
        ));
    }
    let mut max_w = 0.0_f64;
    for &w in weights {
        if !w.is_finite() || w <= 0.0 {
            return Err(CoreError::invalid_input(
                "regression weights must be finite and strictly positive",
            ));
        }
        max_w = max_w.max(w);
    }
    Ok(max_w.sqrt())
}

/// Forward spacing within a binary64 binade, including the finite endpoint.
fn spacing(magnitude: f64) -> f64 {
    if magnitude == f64::MAX {
        magnitude - f64::from_bits(magnitude.to_bits() - 1)
    } else {
        f64::from_bits(magnitude.to_bits() + 1) - magnitude
    }
}

/// Remove a one-way fixed effect in group-scaled coordinates so translations do
/// not hide representable within variation and sums cannot overflow.
pub(crate) fn within(
    a: &mut [f64],
    cols: usize,
    ids: &[usize],
    screen: bool,
) -> Result<(), CoreError> {
    demean(a, cols, ids, screen, None)
}

/// Center each column and return its scale separately for a later linear transform.
pub(crate) fn center_scaled(a: &mut [f64], cols: usize) -> Result<Vec<f64>, CoreError> {
    let mut scales = vec![0.0; cols];
    let ids = vec![0; a.len() / cols];
    demean(a, cols, &ids, false, Some(&mut scales))?;
    Ok(scales)
}

fn demean(
    a: &mut [f64],
    cols: usize,
    ids: &[usize],
    screen: bool,
    mut column_scales: Option<&mut [f64]>,
) -> Result<(), CoreError> {
    let groups = ids.iter().copied().max().unwrap_or(0) + 1;
    debug_assert!(column_scales.is_none() || (groups == 1 && !screen));
    let mut first = vec![usize::MAX; groups];
    let mut count = vec![0usize; groups];
    for (i, &g) in ids.iter().enumerate() {
        if count[g] == 0 {
            first[g] = i;
        }
        count[g] += 1;
    }
    let mut largest = vec![0.0_f64; groups];
    let mut scale = vec![0.0_f64; groups];
    let mut anchor = vec![0.0_f64; groups];
    let mut mean = vec![0.0_f64; groups];
    let mut correction = vec![0.0_f64; groups];
    let mut amplitude = vec![0.0_f64; groups];
    for col in 0..cols {
        largest.fill(0.0);
        scale.fill(0.0);
        for (i, &g) in ids.iter().enumerate() {
            let x = a[i * cols + col];
            largest[g] = largest[g].max(x.abs());
            scale[g] = scale[g].max((x - a[first[g] * cols + col]).abs());
        }
        anchor.fill(0.0);
        for g in 0..groups {
            if scale[g] < largest[g] {
                anchor[g] = a[first[g] * cols + col];
            } else {
                scale[g] = largest[g];
            }
            if scale[g] == 0.0 {
                scale[g] = 1.0;
            }
        }
        mean.fill(0.0);
        correction.fill(0.0);
        for (i, &g) in ids.iter().enumerate() {
            let x = &mut a[i * cols + col];
            *x = (*x - anchor[g]) / scale[g];
            let add = *x - correction[g];
            let sum = mean[g] + add;
            correction[g] = (sum - mean[g]) - add;
            mean[g] = sum;
        }
        for g in 0..groups {
            if count[g] > 0 {
                mean[g] /= count[g] as f64;
            }
        }
        amplitude.fill(0.0);
        for (i, &g) in ids.iter().enumerate() {
            let x = &mut a[i * cols + col];
            *x -= mean[g];
            amplitude[g] = amplitude[g].max(x.abs());
        }
        if let Some(scales) = column_scales.as_deref_mut() {
            scales[col] = scale[0];
            continue;
        }
        for (i, &g) in ids.iter().enumerate() {
            let x = &mut a[i * cols + col];
            if screen && 2.0 * amplitude[g] < spacing(largest[g]) / scale[g] {
                *x = 0.0;
            } else {
                *x *= scale[g];
            }
            if !x.is_finite() {
                return Err(CoreError::invalid_input(
                    "fixed-effect demeaning produced a non-finite entry",
                ));
            }
        }
    }
    Ok(())
}

fn column_maxima(a: &[f64], cols: usize) -> Vec<f64> {
    let mut scales = vec![0.0_f64; cols];
    for row in a.chunks_exact(cols) {
        for (s, x) in scales.iter_mut().zip(row) {
            *s = s.max(x.abs());
        }
    }
    scales
}

pub(crate) fn equilibrate(a: &mut [f64], cols: usize) -> Vec<f64> {
    let scales = column_maxima(a, cols);
    for row in a.chunks_exact_mut(cols) {
        for (x, &s) in row.iter_mut().zip(&scales) {
            if s > 0.0 {
                *x /= s;
            }
        }
    }
    scales
}

/// Thin SVD A = U diag(s) V'. U and V' are row-major, with V' omitted when unused.
pub(crate) struct ThinSvd {
    pub(crate) u: Vec<f64>,
    pub(crate) s: Vec<f64>,
    pub(crate) vt: Vec<f64>,
}

pub(crate) fn thin_svd(
    a: &[f64],
    rows: usize,
    cols: usize,
    want_right: bool,
) -> Result<ThinSvd, CoreError> {
    if rows == 0 || cols == 0 || a.len() != checked_len(&[rows, cols])? {
        return Err(CoreError::invalid_input(
            "SCPC model SVD dimensions do not match",
        ));
    }
    #[cfg(all(target_vendor = "apple", not(feature = "portable")))]
    let (m, n, mut data) = {
        let m = i32::try_from(cols).map_err(|_| {
            CoreError::invalid_input("matrix column count exceeds LAPACK i32 range")
        })?;
        let n = i32::try_from(rows)
            .map_err(|_| CoreError::invalid_input("matrix row count exceeds LAPACK i32 range"))?;
        let mut data = crate::zeroed(&[a.len()], "SVD input buffer")?;
        data.copy_from_slice(a);
        (m, n, data)
    };
    let rank = rows.min(cols);
    let mut output = ThinSvd {
        s: crate::zeroed(&[rank], "SVD singular values")?,
        u: crate::zeroed(&[rows, rank], "SVD left singular vectors")?,
        vt: crate::zeroed(
            &[cols, if want_right { rank } else { 0 }],
            "SVD right singular vectors",
        )?,
    };
    #[cfg(all(target_vendor = "apple", not(feature = "portable")))]
    {
        use lapack_sys::dgesvd_;
        // LAPACK sees the row-major matrix as A'. Its column-major VT and U are
        // already the required row-major U and V' of A, respectively.
        let rank = m.min(n);
        let mut dummy = 0.0;
        let vt = if want_right {
            output.vt.as_mut_ptr()
        } else {
            &mut dummy
        };
        let job = if want_right { c"S" } else { c"N" };
        let ldu = if want_right { m } else { 1 };
        let mut decompose = |work: &mut [f64], lwork: i32| -> Result<(), CoreError> {
            let mut info = 0;
            // SAFETY: input/output buffers cover `m x n`; work has length 1 for query (-1) and `lwork` for solve.
            unsafe {
                dgesvd_(
                    job.as_ptr(),
                    c"S".as_ptr(),
                    &m,
                    &n,
                    data.as_mut_ptr(),
                    &m,
                    output.s.as_mut_ptr(),
                    vt,
                    &ldu,
                    output.u.as_mut_ptr(),
                    &rank,
                    work.as_mut_ptr(),
                    &lwork,
                    &mut info,
                );
            }
            if info != 0 {
                return Err(CoreError::internal("SCPC model SVD failed to converge"));
            }
            Ok(())
        };
        let mut query = [0.0];
        decompose(&mut query, -1)?;
        if !query[0].is_finite() || !(1.0..=i32::MAX as f64).contains(&query[0]) {
            return Err(CoreError::invalid_input(
                "SCPC model SVD workspace is too large",
            ));
        }
        let lwork = query[0].ceil() as i32;
        let mut work = crate::zeroed(&[lwork as usize], "SVD workspace")?;
        decompose(&mut work, lwork)?;
    }
    #[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
    {
        use faer::linalg::svd::{svd, svd_scratch, ComputeSvdVectors};
        let right = if want_right {
            ComputeSvdVectors::Thin
        } else {
            ComputeSvdVectors::No
        };
        let par = linalg::faer_par();
        let req = svd_scratch::<f64>(
            rows,
            cols,
            ComputeSvdVectors::Thin,
            right,
            par,
            faer::prelude::default(),
        );
        let mut mem = faer::dyn_stack::MemBuffer::new(req);
        svd(
            faer::MatRef::from_row_major_slice(a, rows, cols),
            faer::diag::DiagMut::from_slice_mut(&mut output.s),
            Some(faer::MatMut::from_row_major_slice_mut(
                &mut output.u,
                rows,
                rank,
            )),
            want_right
                .then(|| faer::MatMut::from_column_major_slice_mut(&mut output.vt, cols, rank)),
            par,
            faer::dyn_stack::MemStack::new(&mut mem),
            faer::prelude::default(),
        )
        .map_err(|_| CoreError::internal("SCPC model SVD failed to converge"))?;
    }
    Ok(output)
}

fn product(
    a: &[f64],
    b: &[f64],
    rows: usize,
    inner: usize,
    cols: usize,
    transpose_a: bool,
) -> Result<Vec<f64>, CoreError> {
    let mut result = crate::zeroed(&[rows, cols], "matrix product")?;
    linalg::multiply(a, b, &mut result, rows, inner, cols, transpose_a);
    Ok(result)
}

fn instrument_basis(
    mut z: Vec<f64>,
    rows: usize,
    cols: usize,
    min_rank: usize,
    rank_error: &'static str,
) -> Result<(Vec<f64>, usize), CoreError> {
    equilibrate(&mut z, cols);
    let svd = thin_svd(&z, rows, cols, false)?;
    let cutoff = RANK_TOL * svd.s[0];
    let rank = svd.s.iter().take_while(|&&value| value > cutoff).count();
    if rank < min_rank {
        return Err(CoreError::invalid_input(rank_error));
    }
    let mut basis = if rank == svd.s.len() {
        svd.u
    } else {
        svd.u
            .chunks_exact(svd.s.len())
            .flat_map(|row| row[..rank].iter().copied())
            .collect()
    };
    // SVD roundoff on a zero instrument row must not create an IV score.
    for (row, q) in z.chunks_exact(cols).zip(basis.chunks_exact_mut(rank)) {
        if row.iter().all(|&v| v == 0.) {
            q.fill(0.);
        }
    }
    Ok((basis, rank))
}

/// Score matrix, inverse total cross-product, and squared direction column sums.
#[derive(Debug, Default)]
pub struct RegressionScores {
    pub scores: Vec<f64>,
    pub bread: Vec<f64>,
    /// Pass these scales with the bread to SCPC. SVP uses the raw scores and norms.
    pub bread_scales: Vec<f64>,
    pub direction_sq_sums: Vec<f64>,
}

/// Form unweighted OLS or 2SLS score contributions from fitted design
/// columns and structural residuals. The bread uses the inverse total cross
/// product, without any residual-variance or degrees-of-freedom factor.
pub fn regression_scores(
    x: &[f64],
    residuals: &[f64],
    columns: usize,
    instruments: Option<(&[f64], usize)>,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let out = regression_scores_inner(x, residuals, columns, instruments, false, None)?;
    Ok((out.scores, out.bread))
}

/// Form unweighted OLS or 2SLS score contributions, inverse total cross-product
/// `bread`, and column-wise squared direction norms `sum_i d_{i,j}^2`.
pub fn regression_scores_with_directions(
    x: &[f64],
    residuals: &[f64],
    columns: usize,
    instruments: Option<(&[f64], usize)>,
) -> Result<RegressionScores, CoreError> {
    let out = regression_scores_inner(x, residuals, columns, instruments, true, None)?;
    if out
        .direction_sq_sums
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(CoreError::invalid_input(
            "regression direction norms exceed the floating-point range",
        ));
    }
    Ok(out)
}

/// Prepare a host's fitted unweighted regression for both SCPC and SVP.
/// The optional outcome scale protects checks after absorbing a large level.
/// For host-projected effects, supply max |F u - u| as the last argument.
pub fn fitted_regression(
    design_x: &[f64],
    residuals: &[f64],
    estimates: &[f64],
    instruments: Option<(&[f64], usize)>,
    y_scale_hint: f64,
    max_fe_error: f64,
) -> Result<RegressionScores, CoreError> {
    let p = estimates.len();
    check_matrix(estimates, 1, p)?;
    if !y_scale_hint.is_finite() || y_scale_hint < 0.0 {
        return Err(CoreError::invalid_input("invalid fitted outcome scale"));
    }
    if max_fe_error != 0.0 {
        let peak = residuals.iter().map(|v| v.abs()).fold(0.0, f64::max);
        // Absorption can accumulate roundoff across the fitted sample.
        // A large outcome level must never disable the within check.
        let roundoff = 8. * (residuals.len() as f64).sqrt() * f64::EPSILON * y_scale_hint;
        let tol = (1e-7 * peak + roundoff).min(1e-2 * peak);
        if !(0.0..=tol).contains(&max_fe_error) {
            return Err(CoreError::invalid_input(
                "fitted residuals must already account for the fixed effects",
            ));
        }
    }
    regression_scores_inner(
        design_x,
        residuals,
        p,
        instruments,
        true,
        Some((estimates, y_scale_hint)),
    )
}

// Test orthogonality in the fitted column space, so adding a large level to
// a regressor cannot conceal errors. For 2SLS the basis is Q_z U_c.
fn normal_equations_hold(
    left: &[f64],
    x: &[f64],
    residuals: &[f64],
    beta: &[f64],
    instruments: Option<(&[f64], usize)>,
    y_scale_hint: f64,
) -> Result<bool, CoreError> {
    let rows = residuals.len();
    let p = beta.len();
    let mut u = residuals.to_vec();
    // Zero leverage rows must not set the tolerance.
    let (leverage, width) = instruments.unwrap_or((x, p));
    for (row, value) in leverage.chunks_exact(width).zip(&mut u) {
        if row.iter().all(|&v| v == 0.0) {
            *value = 0.0;
        }
    }
    let scale = u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok(true);
    }
    for v in &mut u {
        *v /= scale;
    }
    let u_norm = linalg::norm_in_scaled_units(u.iter().copied(), 1.0);
    let y_hat = product(x, beta, rows, p, 1, false)?;
    if y_hat.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "fitted values exceed the floating-point range",
        ));
    }
    let max_y = y_hat.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let fitted_norm = if max_y > 0.0 {
        (max_y / scale) * linalg::norm_in_scaled_units(y_hat.into_iter(), max_y)
    } else {
        0.0
    };
    let (u, rank) = match instruments {
        Some((q, rank)) => (product(q, &u, rank, rows, 1, true)?, rank),
        None => (u, rows),
    };
    let proj = product(left, &u, p, rank, 1, true)?;
    let discrepancy = linalg::norm_in_scaled_units(proj.into_iter(), 1.0);
    // A large fitted offset must not disable the check or overflow the tolerance.
    let tol = (1e-6 * u_norm
        + 64.0
            * (rows as f64).sqrt()
            * f64::EPSILON
            * (fitted_norm.max(y_scale_hint / scale) + u_norm))
        .min(1e-2 * u_norm);
    Ok(discrepancy.is_finite() && tol.is_finite() && discrepancy <= tol)
}

fn regression_scores_inner(
    x: &[f64],
    residuals: &[f64],
    columns: usize,
    instruments: Option<(&[f64], usize)>,
    compute_dir_sq: bool,
    verify: Option<(&[f64], f64)>,
) -> Result<RegressionScores, CoreError> {
    crate::threads::check_native_process()?;
    let n = residuals.len();
    if columns == 0 || columns > n || n > i32::MAX as usize {
        return Err(CoreError::invalid_input(
            "invalid fitted regression dimensions",
        ));
    }
    check_matrix(x, n, columns)?;
    check_matrix(residuals, n, 1)?;
    let check = |left: &[f64], q: Option<(&[f64], usize)>| -> Result<(), CoreError> {
        if let Some((beta, hint)) = verify {
            if !normal_equations_hold(left, x, residuals, beta, q, hint)? {
                return Err(CoreError::invalid_input(
                    "current observations no longer satisfy the fitted normal equations",
                ));
            }
        }
        Ok(())
    };
    let (mut scores, mut dual, singular_values, scales) = if let Some((z, width)) = instruments {
        if width < columns || width > i32::MAX as usize {
            return Err(CoreError::invalid_input("too few fitted instruments"));
        }
        check_matrix(z, n, width)?;
        let (q, rank) = instrument_basis(
            z.to_vec(),
            n,
            width,
            columns,
            "fitted instruments have insufficient rank",
        )?;
        let mut x_scaled = x.to_vec();
        let scales = equilibrate(&mut x_scaled, columns);
        if scales.contains(&0.0) {
            return Err(CoreError::invalid_input(
                "fitted coefficients are not separately identified (zero column)",
            ));
        }
        // Equilibrate X before projecting onto Q_z so orthogonal noise cannot
        // be rescaled to O(1) and extreme regressor units cannot overflow.
        let c = product(&q, &x_scaled, rank, n, columns, true)?;
        let csvd = thin_svd(&c, rank, columns, true)?;
        if csvd.s[columns - 1] <= RANK_TOL * csvd.s[0].max(1.0) {
            return Err(CoreError::invalid_input(
                "fitted coefficients are not separately identified (rank-deficient 2SLS projection)",
            ));
        }
        check(&csvd.u, Some((&q, rank)))?;
        let mut fitted = product(&q, &c, n, rank, columns, false)?;
        for row in fitted.chunks_exact_mut(columns) {
            for (value, &scale) in row.iter_mut().zip(&scales) {
                *value *= scale;
            }
        }
        (fitted, csvd.vt, csvd.s, scales)
    } else {
        let mut x_scaled = x.to_vec();
        let scales = equilibrate(&mut x_scaled, columns);
        let fit = thin_svd(&x_scaled, n, columns, true)?;
        if fit.s[columns - 1] <= fit.s[0] * RANK_TOL || scales.contains(&0.0) {
            return Err(CoreError::invalid_input(
                "fitted coefficients are not separately identified (rank-deficient design)",
            ));
        }
        check(&fit.u, None)?;
        (x.to_vec(), fit.vt, fit.s, scales)
    };
    for (row, s) in dual.chunks_exact_mut(columns).zip(singular_values) {
        for v in row {
            *v /= s;
        }
    }
    // G = S B S is the inverse cross-product of the equilibrated directions.
    // Keep both scales out of this product, including for nuisance columns.
    let mut bread = product(&dual, &dual, columns, columns, columns, true)?;
    if verify.is_none() {
        // The low-level score helpers promise raw B, which may be unrepresentable.
        for (row, &sj) in bread.chunks_exact_mut(columns).zip(&scales) {
            for (b, &sl) in row.iter_mut().zip(&scales) {
                let raw = (*b / sj) / sl;
                if *b != 0. && !raw.is_normal() {
                    return Err(CoreError::invalid_input(
                        "regression bread exceeds the floating-point range",
                    ));
                }
                *b = raw;
            }
        }
    }
    let direction_sq_sums = if compute_dir_sq {
        let mut sums = vec![0.0_f64; columns];
        for row in scores.chunks_exact(columns) {
            for (sq, (&d_val, &scale)) in sums.iter_mut().zip(row.iter().zip(&scales)) {
                let scaled = d_val / scale;
                *sq += scaled * scaled;
            }
        }
        for (sq, &scale) in sums.iter_mut().zip(&scales) {
            *sq = (*sq * scale) * scale;
        }
        // Only SVP scale needs these squares. It checks the selected columns
        // there, so an extreme nuisance unit cannot disable SCPC.
        sums
    } else {
        Vec::new()
    };
    if bread.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "regression bread exceeds the floating-point range",
        ));
    }
    for (row, &u) in scores.chunks_exact_mut(columns).zip(residuals) {
        for value in row {
            let score = *value * u;
            if !score.is_finite() || (score.abs() < f64::MIN_POSITIVE && *value != 0. && u != 0.) {
                return Err(CoreError::invalid_input(
                    "regression scores exceed the floating-point range",
                ));
            }
            *value = score;
        }
    }
    Ok(RegressionScores {
        scores,
        bread,
        bread_scales: if verify.is_some() { scales } else { Vec::new() },
        direction_sq_sums,
    })
}

fn directions(
    xj: &[f64],
    k: usize,
    sites: usize,
    cluster: Option<&[usize]>,
) -> Result<Vec<f64>, CoreError> {
    let Some(ids) = cluster else {
        return Ok(xj
            .iter()
            .map(|&v| if v < 0.0 { -1.0 } else { 1.0 })
            .collect());
    };
    let mut scales = vec![0.0_f64; checked_len(&[sites, k])?];
    let mut counts = vec![0; sites];
    for (row, &g) in xj.chunks_exact(k).zip(ids) {
        counts[g] += 1;
        for j in 0..k {
            scales[g * k + j] = scales[g * k + j].max(row[j].abs());
        }
    }
    let mut ss = vec![0.0_f64; scales.len()];
    let mut result = xj.to_vec();
    for (row, &g) in result.chunks_exact_mut(k).zip(ids) {
        for j in 0..k {
            if scales[g * k + j] > 0.0 {
                row[j] /= scales[g * k + j];
                ss[g * k + j] += row[j] * row[j];
            }
        }
    }
    for s in &mut ss {
        *s = s.sqrt();
    }
    for (row, &g) in result.chunks_exact_mut(k).zip(ids) {
        for j in 0..k {
            if ss[g * k + j] > 0.0 {
                row[j] /= ss[g * k + j];
            } else if counts[g] == 1 {
                // A singleton site has the same sign convention as an unclustered site.
                row[j] = 1.0;
            }
        }
    }
    Ok(result)
}

/// Construct model influence values, conditional directions and projection factors.
pub fn prepare_scpc_inputs(req: ScpcPreparation<'_>) -> Result<PreparedScpcInputs, CoreError> {
    prepare_scpc_inputs_with_rank_warning(req, true, WeightBenchmark::Both)
        .map(|(inputs, _)| inputs)
}

/// Accumulate site scores with Neumaier compensation. Treat a column as constant
/// only if all site sums agree within their own construction error bounds.
fn group_scores_snapped(
    rows: &[f64],
    row_scale: Option<&[f64]>,
    ids: &[usize],
    n_sites: usize,
    width: usize,
) -> Result<Vec<f64>, CoreError> {
    let mut sums = crate::zeroed(&[n_sites, width], "grouped regression scores")?;
    let mut corrections = vec![0.0_f64; sums.len()];
    let mut abs_sums = vec![0.0_f64; sums.len()];
    for (i, (row, &g)) in rows.chunks_exact(width).zip(ids).enumerate() {
        let s = row_scale.map_or(1.0, |v| v[i]);
        for (j, &value) in row.iter().enumerate() {
            let idx = g * width + j;
            let term = value * s;
            let prev = sums[idx];
            let next = prev + term;
            corrections[idx] += if prev.abs() >= term.abs() {
                (prev - next) + term
            } else {
                (term - next) + prev
            };
            sums[idx] = next;
            abs_sums[idx] += term.abs();
        }
    }
    // Rounding in the fitted residuals can dominate summation error. Snapping
    // individual sites independently can itself manufacture spatial variation.
    let tol = 64.0 * f64::EPSILON * (ids.len() as f64).sqrt();
    for j in 0..width {
        let mut lo = f64::NEG_INFINITY;
        let mut hi = f64::INFINITY;
        for idx in (j..sums.len()).step_by(width) {
            sums[idx] += corrections[idx];
            if !abs_sums[idx].is_finite() || !sums[idx].is_finite() {
                return Err(CoreError::invalid_input(
                    "SCPC site scores exceed the floating-point range",
                ));
            }
            let error = tol * abs_sums[idx];
            lo = lo.max(sums[idx] - error);
            hi = hi.min(sums[idx] + error);
        }
        if lo <= hi {
            for row in sums.chunks_exact_mut(width) {
                row[j] = 0.0;
            }
        }
    }
    Ok(sums)
}

/// Snap cancellation noise using the Cauchy–Schwarz bound
/// `8 * sqrt(p) * eps * ||left[i, :]||_2 * ||right[:, j]||_2`.
/// Return the right column norms for the site influence check.
fn snap_zero_directions(
    mat: &mut [f64],
    left: &[f64],
    right: &[f64],
    rows: usize,
    p: usize,
    k: usize,
) -> Vec<f64> {
    let factor = 8.0 * (p as f64).sqrt() * f64::EPSILON;
    let col_norms: Vec<f64> = (0..k)
        .map(|j| {
            let max = (0..p)
                .map(|l| right[l * k + j].abs())
                .fold(0.0_f64, f64::max);
            if max > 0.0 && max.is_finite() {
                max * linalg::norm_in_scaled_units((0..p).map(|l| right[l * k + j]), max)
            } else {
                0.0
            }
        })
        .collect();
    for i in 0..rows {
        let lrow = &left[i * p..(i + 1) * p];
        let rmax = lrow.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let row_norm = if rmax > 0.0 && rmax.is_finite() {
            rmax * linalg::norm_in_scaled_units(lrow.iter().copied(), rmax)
        } else {
            0.0
        };
        let mrow = &mut mat[i * k..(i + 1) * k];
        for j in 0..k {
            if mrow[j].abs() <= (factor * row_norm) * col_norms[j] {
                mrow[j] = 0.0;
            }
        }
    }
    col_norms
}

fn prepare_wls_inputs(
    req: ScpcPreparation<'_>,
    wls: WlsInputs<'_>,
    conditional: bool,
    weight_benchmark: WeightBenchmark,
) -> Result<(PreparedScpcInputs, bool), CoreError> {
    let raw = req.design.expect("validated WLS design");
    let rows = req.n_obs;
    let p = req.design_cols;
    let k = req.coefficients.len();
    let sqrt_max_w = check_weights(wls.weights, rows)?;
    let sqrt_w: Vec<f64> = wls.weights.iter().map(|&w| w.sqrt() / sqrt_max_w).collect();

    // Two-stage column equilibration: scale X to [-1, 1], then equilibrate diag(sw) * X_unit
    // so diag(sw) * X = X_tilde * diag(col_scale) without ever squaring into (X' W X)^{-1}.
    let mut x_unit = raw.to_vec();
    let sx = equilibrate(&mut x_unit, p);
    let deficient = || {
        CoreError::invalid_input(
            "fitted coefficients are not separately identified (rank-deficient WLS design)",
        )
    };
    if rows < p || sx.contains(&0.0) {
        return Err(deficient());
    }
    let mut x_tilde = x_unit.clone();
    for (row, &sw) in x_tilde.chunks_exact_mut(p).zip(&sqrt_w) {
        for v in row {
            *v *= sw;
        }
    }
    let st = equilibrate(&mut x_tilde, p);
    if st.contains(&0.0) {
        return Err(deficient());
    }
    let col_scale: Vec<f64> = sx.iter().zip(&st).map(|(&a, &b)| a * b).collect();
    if col_scale.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(CoreError::invalid_input(
            "WLS design column scales exceed the floating-point range",
        ));
    }

    let mut svd = thin_svd(&x_tilde, rows, p, true)?;
    let cutoff = RANK_TOL * svd.s[0];
    if svd.s[p - 1] <= cutoff {
        return Err(deficient());
    }
    let near_rank_cutoff = svd.s[p - 1] <= RANK_WARNING_MULTIPLIER * cutoff;

    // A zero design row has exactly zero leverage. Its residual cannot
    // contribute to scores or set the tolerance for the normal equations.
    let mut u_raw_max = 0.0_f64;
    let mut u_tilde = vec![0.0; rows];
    for (i, row) in raw.chunks_exact(p).enumerate() {
        if row.iter().all(|&x| x == 0.0) {
            svd.u[i * p..(i + 1) * p].fill(0.0);
        } else {
            u_raw_max = u_raw_max.max(wls.residuals[i].abs());
            u_tilde[i] = sqrt_w[i] * wls.residuals[i];
        }
    }
    // Verify weighted normal equations U^T (sw * u) == 0 in u_max-normalized coordinates.
    let u_max = u_tilde.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    if !u_max.is_finite() || (u_raw_max > 0.0 && u_max < f64::MIN_POSITIVE) {
        return Err(CoreError::invalid_input(
            "WLS residuals exceed the floating-point range",
        ));
    }
    if u_max > 0.0 {
        let tbeta: Vec<f64> = wls
            .full_coefficients
            .iter()
            .zip(&col_scale)
            .map(|(&b, &s)| b * s)
            .collect();
        if !normal_equations_hold(&svd.u, &x_tilde, &u_tilde, &tbeta, None, 0.0)? {
            return Err(CoreError::invalid_input(
                "fitted WLS model does not satisfy the weighted normal equations",
            ));
        }
    }

    // Equilibrated factor H = U Sigma^{-1} V_{:,0..k}' (rows x k) is O(1) and unit-invariant:
    //   influence:           wj[:, j] = (n_sites * grouped(H[:, j] * u_tilde)) / col_scale[j]
    //   precision direction: xj_prec ~ H
    //   raw direction:       xj_raw  ~ diag(sw) * H
    let mut v_inv_s_k = vec![0.0_f64; p * k];
    for (r, &s_val) in svd.s.iter().enumerate() {
        let vt_row = &svd.vt[r * p..(r + 1) * p];
        for j in 0..k {
            v_inv_s_k[r * k + j] = vt_row[j] / s_val;
        }
    }
    let mut a_mat = product(&svd.u, &v_inv_s_k, rows, p, k, false)?;
    // Distinguish a direction lost entirely to rounding from actual
    // cancellation of nonzero terms within every site.
    let has_terms = |h: &[f64], j: usize| {
        h.chunks_exact(k)
            .zip(&u_tilde)
            .any(|(row, &u)| u != 0.0 && row[j] != 0.0)
    };
    let had_terms: Vec<_> = (0..k).map(|j| has_terms(&a_mat, j)).collect();
    // Bound cancellation in H = X_tilde V Sigma^{-2} V', including error
    // from computing U. Orthogonal V preserves the inverse column norms.
    for (row, &s) in v_inv_s_k.chunks_exact_mut(k).zip(&svd.s) {
        for v in row {
            *v /= s;
        }
    }
    let inverse_norms = snap_zero_directions(&mut a_mat, &x_tilde, &v_inv_s_k, rows, p, k);
    let wj = if u_max > 0.0 {
        let mut wj = if let Some(ids) = req.cluster_ids {
            group_scores_snapped(&a_mat, Some(&u_tilde), ids, req.n_sites, k)?
        } else {
            let mut obs_infl = a_mat.clone();
            for (row, &ut) in obs_infl.chunks_exact_mut(k).zip(&u_tilde) {
                for v in row {
                    *v *= ut;
                }
            }
            obs_infl
        };
        // Test the whole site score column after within-site cancellation.
        // For a near-singular design, even resolved entries of H can leave
        // only factorization noise in the sum.
        let design_error = 8.0
            * (p as f64).sqrt()
            * f64::EPSILON
            * x_tilde
                .chunks_exact(p)
                .zip(&u_tilde)
                .map(|(row, &u)| (u / u_max).powi(2) * row.iter().map(|x| x * x).sum::<f64>())
                .sum::<f64>()
                .sqrt();
        let n_sites = req.n_sites as f64;
        for j in 0..k {
            let scale = col_scale[j];
            let score_norm =
                linalg::norm_in_scaled_units((0..req.n_sites).map(|g| wj[g * k + j]), u_max);
            if score_norm <= design_error * inverse_norms[j]
                && (score_norm > 0.0 || (had_terms[j] && !has_terms(&a_mat, j)))
            {
                return Err(CoreError::numerical_accuracy(
                    "WLS influence cannot be resolved in binary64 for this fitted design",
                ));
            }
            let mut raw_max = 0.0_f64;
            let mut scaled_max = 0.0_f64;
            for g in 0..req.n_sites {
                let raw_v = wj[g * k + j];
                raw_max = raw_max.max(raw_v.abs());
                let scaled = if scale > 1.0 {
                    (raw_v / scale) * n_sites
                } else {
                    (raw_v * n_sites) / scale
                };
                scaled_max = scaled_max.max(scaled.abs());
                wj[g * k + j] = scaled;
            }
            if raw_max > 0.0 && (raw_max < f64::MIN_POSITIVE || scaled_max < f64::MIN_POSITIVE) {
                return Err(CoreError::invalid_input(
                    "SCPC model influence values exceed the floating-point range",
                ));
            }
        }
        wj
    } else {
        vec![0.0_f64; checked_len(&[req.n_sites, k])?]
    };
    if wj.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "SCPC model influence values are non-finite",
        ));
    }

    let mut out = PreparedScpcInputs {
        wj,
        xj: None,
        xjs: None,
        proj_u: None,
        proj_v: None,
        proj_rank: 0,
        extra_conditional: None,
    };
    if !conditional {
        return Ok((out, near_rank_cutoff));
    }

    // With constant weights both families use I - UU'. Reconstructing U
    // as X_tilde V Sigma^{-1} loses precision with shifted regressors.
    let want_raw =
        weight_benchmark != WeightBenchmark::Precision && sqrt_w.iter().any(|&sw| sw != 1.0);
    let want_prec = !want_raw || weight_benchmark == WeightBenchmark::Both;

    let raw_family = if want_raw {
        let mut xj_raw = a_mat.clone();
        for (row, &sw) in xj_raw.chunks_exact_mut(k).zip(&sqrt_w) {
            for v in row {
                *v *= sw;
            }
        }
        equilibrate(&mut xj_raw, k);
        let xjs_raw = directions(&xj_raw, k, req.n_sites, req.cluster_ids)?;
        // Oblique M_WLS' = I - (W'^{1/2} U)((X_unit / st) V Sigma^{-1})'.
        let mut proj_u_raw = svd.u.clone();
        for (row, &sw) in proj_u_raw.chunks_exact_mut(p).zip(&sqrt_w) {
            for v in row {
                *v *= sw;
            }
        }
        let mut x_eq = x_unit;
        for row in x_eq.chunks_exact_mut(p) {
            for (v, &tsc) in row.iter_mut().zip(&st) {
                *v /= tsc;
            }
        }
        if x_eq.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input(
                "WLS raw-error conditional projection exceeded floating-point range",
            ));
        }
        let mut v_inv_s = vec![0.0_f64; p * p];
        for (r, &s_val) in svd.s.iter().enumerate() {
            let vt_row = &svd.vt[r * p..(r + 1) * p];
            for c in 0..p {
                v_inv_s[c * p + r] = vt_row[c] / s_val;
            }
        }
        let proj_v_raw = product(&x_eq, &v_inv_s, rows, p, p, false)?;
        if proj_v_raw.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input(
                "WLS raw-error conditional projection exceeded floating-point range",
            ));
        }
        Some(ConditionalInputs {
            xj: xj_raw,
            xjs: xjs_raw,
            proj_u: proj_u_raw,
            proj_v: Some(proj_v_raw),
            proj_rank: p,
        })
    } else {
        None
    };

    let prec_family = if want_prec {
        let mut xj_prec = a_mat;
        equilibrate(&mut xj_prec, k);
        let xjs_prec = directions(&xj_prec, k, req.n_sites, req.cluster_ids)?;
        Some(ConditionalInputs {
            xj: xj_prec,
            xjs: xjs_prec,
            proj_u: svd.u,
            proj_v: None,
            proj_rank: p,
        })
    } else {
        None
    };

    let (primary, secondary) = match (raw_family, prec_family) {
        (Some(r), Some(pr)) => (r, Some(pr)),
        (Some(r), None) => (r, None),
        (None, Some(pr)) => (pr, None),
        (None, None) => unreachable!(),
    };
    out.xj = Some(primary.xj);
    out.xjs = Some(primary.xjs);
    out.proj_u = Some(primary.proj_u);
    out.proj_v = primary.proj_v;
    out.proj_rank = primary.proj_rank;
    out.extra_conditional = secondary;
    Ok((out, near_rank_cutoff))
}

fn prepare_scpc_inputs_with_rank_warning(
    req: ScpcPreparation<'_>,
    conditional: bool,
    weight_benchmark: WeightBenchmark,
) -> Result<(PreparedScpcInputs, bool), CoreError> {
    crate::threads::check_native_process()?;
    req.validate()?;
    if let Some(wls) = req.wls {
        return prepare_wls_inputs(req, wls, conditional, weight_benchmark);
    }
    let k = req.coefficients.len();
    let mut bread_t = vec![0.0; req.bread.len()];
    transpose::transpose(req.bread, &mut bread_t, req.n_scores, k);
    // Multiply the raw scores by S^{-1} G, then divide each reported
    // influence by its own scale. Forming B first can silently lose terms.
    for (row, &scale) in bread_t.chunks_exact_mut(k).zip(req.bread_scales) {
        for v in row {
            *v /= scale;
        }
    }
    let scale = |j: usize| req.bread_scales.get(j).copied().unwrap_or(1.);
    let grouped;
    let scores = if let Some(ids) = req.cluster_ids {
        grouped = group_scores_snapped(req.scores, None, ids, req.n_sites, req.n_scores)?;
        grouped.as_slice()
    } else {
        req.scores
    };
    let mut wj = product(scores, &bread_t, req.n_sites, req.n_scores, k, false)?;
    // A shift of the regressor origin can turn an exact zero influence into
    // cancellation between score columns. Keep each bound invariant to units.
    let peaks = column_maxima(scores, req.n_scores);
    let tol = 8.0 * (req.n_scores as f64).sqrt() * f64::EPSILON;
    let influence_peaks = column_maxima(&wj, k);
    // Residual roundoff can be the only signal in an otherwise zero column,
    // even without cancellation in the product. Divide by the direction norm
    // sqrt(B_jj) to compare influences in common response units.
    let mut residual_scale = 0.0_f64;
    for (j, row) in req.bread.chunks_exact(req.n_scores).enumerate() {
        if row[j] > 0.0 {
            residual_scale = residual_scale.max(influence_peaks[j] / row[j].sqrt());
        }
    }
    for (j, row) in req.bread.chunks_exact(req.n_scores).enumerate() {
        let peak = influence_peaks[j];
        if peak == 0.0 || !peak.is_finite() {
            continue;
        }
        let restored_peak = peak / scale(j);
        if !peak.is_normal() || !restored_peak.is_normal() {
            return Err(CoreError::invalid_input(
                "SCPC model influence values exceed the floating-point range",
            ));
        }
        let bound = bread_t
            .chunks_exact(k)
            .zip(&peaks)
            .map(|(b, s)| b[j].abs() * s * tol)
            .sum::<f64>();
        if peak <= bound.max(tol * residual_scale * row[j].sqrt()) {
            return Err(CoreError::numerical_accuracy(
                "SCPC influence cannot be resolved in binary64 for this fitted design",
            ));
        }
        // A single requested coefficient has no other direction for comparison.
        // If all contributions are at coefficient roundoff, check their balance
        // before centering can hide a violated normal equation.
        if restored_peak <= tol * req.coefficients[j].abs() {
            let h = wj.chunks_exact(k).map(|site| site[j] / peak);
            if h.clone().sum::<f64>().abs() > 1e-2 * h.map(f64::abs).sum::<f64>() {
                return Err(CoreError::numerical_accuracy(
                    "SCPC influence cannot be resolved because the fitted scores do not balance",
                ));
            }
        }
    }
    let n = req.n_sites as f64;
    let restore_units = |values: &mut [f64]| {
        for row in values.chunks_exact_mut(k) {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (*v / scale(j)) * n;
            }
        }
    };
    restore_units(&mut wj);
    if wj.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "SCPC model influence values are non-finite",
        ));
    }
    let mut out = PreparedScpcInputs {
        wj,
        xj: None,
        xjs: None,
        proj_u: None,
        proj_v: None,
        proj_rank: 0,
        extra_conditional: None,
    };
    let Some(raw) = req.design else {
        return Ok((out, false));
    };
    let rows = req.n_obs;
    let p = req.design_cols;

    let mut x = raw.to_vec();
    if let Some(ids) = req.fixed_effects {
        within(&mut x, p, ids, true)?;
    }

    let mut xj = if let Some(fitted) = req.direction_design {
        if let Some(ids) = req.fixed_effects {
            let mut fitted = fitted.to_vec();
            within(&mut fitted, req.n_scores, ids, false)?;
            product(&fitted, &bread_t, rows, req.n_scores, k, false)?
        } else {
            product(fitted, &bread_t, rows, req.n_scores, k, false)?
        }
    } else if req.instruments.is_none() {
        product(&x, &bread_t, rows, p, k, false)?
    } else {
        Vec::new()
    };

    let scales = equilibrate(&mut x, p);
    let near_rank_cutoff;
    if let Some(raw_z) = req.instruments {
        let deficient = "IV residualizer is rank deficient: projected design is not full rank";
        if rows < p || scales.contains(&0.0) {
            return Err(CoreError::invalid_input(deficient));
        }
        let mut z = raw_z.to_vec();
        if let Some(ids) = req.fixed_effects {
            within(&mut z, req.instrument_cols, ids, true)?;
        }
        let (qz, rank) = instrument_basis(z, rows, req.instrument_cols, p, deficient)?;
        // C = Qz' X. Its SVD avoids squaring the condition number in X' Pz X.
        let c = product(&qz, &x, rank, rows, p, true)?;
        let mut csvd = thin_svd(&c, rank, p, true)?;
        let cutoff = RANK_TOL * csvd.s[0].max(1.0);
        if csvd.s[p - 1] <= cutoff {
            return Err(CoreError::invalid_input(deficient));
        }
        near_rank_cutoff = csvd.s[p - 1] <= RANK_WARNING_MULTIPLIER * cutoff;
        for row in csvd.u.chunks_exact_mut(p) {
            for (u, s) in row.iter_mut().zip(&csvd.s) {
                *u /= s;
            }
        }
        let c_dual = product(&csvd.u, &csvd.vt, rank, p, p, false)?;
        out.proj_u = Some(product(&qz, &c_dual, rows, rank, p, false)?);
        out.proj_v = Some(x); // Xi_s' M_IV' Xi R requires the transposed IV projection.
        if req.direction_design.is_none() {
            for (row, scale) in bread_t.chunks_exact_mut(k).zip(scales) {
                for b in row {
                    *b *= scale;
                }
            }
            let qz_scores = product(&c, &bread_t, rank, p, k, false)?;
            xj = product(&qz, &qz_scores, rows, rank, k, false)?;
        }
    } else {
        let deficient = CoreError::invalid_input("OLS residualizer is rank deficient");
        if rows < p || scales.contains(&0.0) {
            return Err(deficient);
        }
        let svd = thin_svd(&x, rows, p, false)?;
        let cutoff = RANK_TOL * svd.s[0];
        if svd.s[p - 1] <= cutoff {
            return Err(deficient);
        }
        near_rank_cutoff = svd.s[p - 1] <= RANK_WARNING_MULTIPLIER * cutoff;
        if req.fixed_effects.is_none() && req.n_scores == p {
            let mut bread_eq = bread_t.clone();
            if let Some(fitted) = req.direction_design {
                let mut dir_eq = fitted.to_vec();
                let d_scales = equilibrate(&mut dir_eq, p);
                for (row, &s) in bread_eq.chunks_exact_mut(k).zip(&d_scales) {
                    for b in row {
                        *b *= s;
                    }
                }
                snap_zero_directions(&mut xj, &dir_eq, &bread_eq, rows, p, k);
            } else {
                for (row, &s) in bread_eq.chunks_exact_mut(k).zip(&scales) {
                    for b in row {
                        *b *= s;
                    }
                }
                snap_zero_directions(&mut xj, &x, &bread_eq, rows, p, k);
            }
        }
        out.proj_u = Some(svd.u);
        out.proj_v = None;
    }
    restore_units(&mut xj);
    if xj.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "SCPC model score directions are non-finite",
        ));
    }
    out.xjs = Some(directions(&xj, k, req.n_sites, req.cluster_ids)?);
    out.xj = Some(xj);
    out.proj_rank = p;
    Ok((out, near_rank_cutoff))
}

/// Conditional error benchmark for weighted least squares (`ScpcInference::ConditionalWls`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightBenchmark {
    /// Conservative worst-case envelope over both `Raw` and `Precision` conditional families.
    #[default]
    Both,
    /// Structural level-error benchmark (`e = S_j eta`, oblique `M_WLS'`).
    Raw,
    /// Precision-weighted inverse-variance benchmark (`sqrt(w) * e = S_j eta`, symmetric `M_tilde`).
    Precision,
}

impl WeightBenchmark {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "both" => Some(Self::Both),
            "raw" => Some(Self::Raw),
            "precision" => Some(Self::Precision),
            _ => None,
        }
    }
}

/// Statistical procedure requested by the host adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScpcInference {
    ConditionalOls,
    ConditionalWls(WeightBenchmark),
    ConditionalTwoStageLeastSquares,
    Unconditional,
}

/// Approximation and its sampling settings. An exact request has no random inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScpcGeometry {
    Exact,
    Nystrom {
        seed: u32,
        landmarks: usize,
        samples: usize,
    },
}

impl ScpcGeometry {
    pub const fn nystrom(seed: u32) -> Self {
        Self::Nystrom {
            seed,
            landmarks: 1000,
            samples: 20,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ScpcOptions {
    pub inference: ScpcInference,
    pub geometry: ScpcGeometry,
    pub avc: f64,
    pub cvs: bool,
    pub cv_tolerance: f64,
    pub nthreads: Option<usize>,
}

/// A fitted model with separate observation and site orderings. If the host passes
/// within-transformed fitted matrices, the fixed-effect projection is applied only
/// to spatial directions. A host residualizer is called on the initiating thread.
#[allow(clippy::too_many_arguments)]
pub fn run_fitted_scpc(
    mut prep: ScpcPreparation<'_>,
    coords: &[f64],
    d: usize,
    metric: Metric,
    options: ScpcOptions,
    within_design: bool,
    residualize: Option<&Residualize<'_>>,
) -> Result<ScpcOutput, CoreError> {
    let n = prep.n_sites;
    let k = prep.coefficients.len();
    crate::threads::validate_nthreads(options.nthreads)?;
    if d == 0 || coords.len() != checked_len(&[n, d])? {
        return Err(CoreError::invalid_input(
            "invalid SCPC coordinate dimensions",
        ));
    }
    if prep.wls.is_some()
        && (prep.instruments.is_some()
            || prep.fixed_effects.is_some()
            || prep.direction_design.is_some()
            || residualize.is_some())
    {
        return Err(CoreError::invalid_input(
            "weighted SCPC supports non-absorbed WLS fits only",
        ));
    }
    let (conditional, weight_benchmark) = match options.inference {
        ScpcInference::Unconditional => {
            if prep.wls.is_none() {
                prep.design = None;
                prep.design_cols = 0;
            }
            prep.instruments = None;
            prep.instrument_cols = 0;
            prep.direction_design = None;
            prep.fixed_effects = None;
            (false, WeightBenchmark::Both)
        }
        ScpcInference::ConditionalOls
            if prep.design.is_some() && prep.instruments.is_none() && prep.wls.is_none() =>
        {
            (true, WeightBenchmark::Both)
        }
        ScpcInference::ConditionalWls(benchmark)
            if prep.design.is_some() && prep.instruments.is_none() && prep.wls.is_some() =>
        {
            (true, benchmark)
        }
        ScpcInference::ConditionalTwoStageLeastSquares
            if prep.design.is_some() && prep.instruments.is_some() && prep.wls.is_none() =>
        {
            (true, WeightBenchmark::Both)
        }
        _ => {
            return Err(CoreError::invalid_input(
                "fitted design does not match the requested SCPC procedure",
            ))
        }
    };
    if residualize.is_some() && (!within_design || prep.fixed_effects.is_some()) {
        return Err(CoreError::invalid_input(
            "host projection requires stored within-transformed matrices",
        ));
    }
    let fe_id = prep.fixed_effects;
    if within_design {
        prep.fixed_effects = None;
    }
    let (inputs, near_rank_cutoff) =
        prepare_scpc_inputs_with_rank_warning(prep, conditional, weight_benchmark)?;
    let add_rank_advisory = |mut out: ScpcOutput| {
        if near_rank_cutoff {
            out.advisory_flags
                .insert(AdvisoryFlags::NEAR_FITTED_RANK_CUTOFF);
        }
        out
    };
    let extra_cond: Vec<ConditionalFamily<'_>> = inputs
        .extra_conditional
        .as_ref()
        .map(|alt| ConditionalFamily {
            xj: &alt.xj,
            xjs: &alt.xjs,
            projection: Some((
                &alt.proj_u,
                alt.proj_v.as_deref().unwrap_or(&alt.proj_u),
                alt.proj_rank,
            )),
        })
        .into_iter()
        .collect();
    let request = ScpcRequest {
        coords,
        n,
        d,
        metric,
        coef: prep.coefficients,
        wj: &inputs.wj,
        cluster_id: prep.cluster_ids,
        fe_id,
        xj: inputs.xj.as_deref(),
        xjs: inputs.xjs.as_deref(),
        projection: inputs
            .proj_u
            .as_deref()
            .map(|u| (u, inputs.proj_v.as_deref().unwrap_or(u), inputs.proj_rank)),
        options,
    };
    if options.geometry == ScpcGeometry::Exact {
        return run_scpc_prepared(request, residualize, &extra_cond).map(add_rank_advisory);
    }
    let (coords, perm) = normalize_coords(coords, n, d, metric)?;
    let wj: Vec<_> = perm
        .iter()
        .flat_map(|&old| inputs.wj[old * k..(old + 1) * k].iter().copied())
        .collect();
    let mut inverse = vec![0; n];
    for (i, &old) in perm.iter().enumerate() {
        inverse[old] = i;
    }
    // Keep observation-indexed arrays in fitted order even when sites are reordered.
    let cluster_ids = prep
        .cluster_ids
        .map(|ids| ids.iter().map(|&g| inverse[g]).collect::<Vec<_>>());
    let mut out = run_scpc_prepared(
        ScpcRequest {
            coords: &coords,
            wj: &wj,
            cluster_id: Some(cluster_ids.as_deref().unwrap_or(&inverse)),
            ..request
        },
        residualize,
        &extra_cond,
    )?;
    let width = out.q + 1;
    out.wfin = inverse
        .into_iter()
        .flat_map(|i| out.wfin[i * width..(i + 1) * width].iter().copied())
        .collect();
    Ok(add_rank_advisory(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditional_design_rank_warning_is_scale_invariant() {
        let x = [-1., 1., -1., 1.];
        let z = [-1., -1., 1., 1.];
        let instruments: Vec<_> = x.iter().zip(z).flat_map(|(&x, z)| [x, z]).collect();
        for scale in [1e-200, 1.0, 1e200] {
            for (gap, warning) in [
                (1e-7, Some(false)),
                (1e-9, Some(true)),
                (1e-11, None),
                (1e-13, None),
            ] {
                let design: Vec<f64> = x
                    .iter()
                    .zip(z)
                    .flat_map(|(&x, z)| [x, (x + gap * z) * scale])
                    .collect();
                let req = ScpcPreparation {
                    n_sites: 4,
                    n_obs: 4,
                    n_scores: 2,
                    coefficients: &[0.0],
                    bread: &[1., 0.],
                    bread_scales: &[],
                    scores: &[0.; 8],
                    design: Some(&design),
                    design_cols: 2,
                    instruments: None,
                    instrument_cols: 0,
                    direction_design: None,
                    cluster_ids: None,
                    fixed_effects: None,
                    wls: None,
                };
                assert_eq!(
                    prepare_scpc_inputs_with_rank_warning(req, true, WeightBenchmark::Both)
                        .ok()
                        .map(|(_, warning)| warning),
                    warning,
                    "scale={scale}, gap={gap}"
                );
                let iv = ScpcPreparation {
                    instruments: Some(&instruments),
                    instrument_cols: 2,
                    ..req
                };
                assert_eq!(
                    prepare_scpc_inputs_with_rank_warning(iv, true, WeightBenchmark::Both)
                        .ok()
                        .map(|(_, warning)| warning),
                    warning,
                    "IV scale={scale}, gap={gap}"
                );
            }
        }
    }

    #[test]
    fn grouping_preserves_representable_contrasts_at_the_largest_binade() {
        let max = f64::MAX;
        let hi = f64::from_bits(max.to_bits() - 1);
        let lo = f64::from_bits(max.to_bits() - 2);
        let ulp = max - hi;
        let mut values = [max, 0.0, hi, 1.0, lo, 2.0];
        within(&mut values, 1, &[0, 1, 0, 1, 0, 1], true).unwrap();
        assert_eq!(values, [ulp, -1., 0., 0., -ulp, 1.]);
        let anchor = 2.0_f64.powi(52);
        let mut one_step = [anchor, anchor + 1., anchor, anchor + 1.];
        within(&mut one_step, 1, &[0, 0, 1, 1], true).unwrap();
        assert_eq!(one_step, [-0.5, 0.5, -0.5, 0.5]);
        let tiny = f64::from_bits(1);
        assert_eq!(spacing(tiny), tiny);
        let mut subnormal = [0., tiny, 2. * tiny];
        within(&mut subnormal, 1, &[0; 3], true).unwrap();
        assert_eq!(subnormal, [-tiny, 0., tiny]);
    }

    #[test]
    fn clustered_norms_handle_extreme_units_and_singleton_zero_sign() {
        let x = [-3.0, 0.0, 4.0, -0.0, 0.0, 0.0];
        assert_eq!(
            directions(&x, 1, 6, None).unwrap(),
            [-1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        );
        for scale in [1e-200, 1.0, 1e200] {
            let values = x.map(|v| v * scale);
            let normalized = directions(&values, 1, 3, Some(&[0, 0, 0, 1, 2, 2])).unwrap();
            for (a, b) in normalized.iter().zip([-0.6, 0., 0.8, 1., 0., 0.]) {
                assert!((a - b).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn whole_model_se_is_offset_invariant_and_singletons_preserve_zero_directions() {
        let coords = [0.77, 0.44, 0.86, 0.697, 0.094];
        let design = [1., -2., 1., -1., 1., 0., 1., 1., 1., 2.];
        let scores = [1., -2., -2., 2., 0., 0., 2., 2., -1., -2.];
        let prep = ScpcPreparation {
            n_sites: 5,
            n_obs: 5,
            n_scores: 2,
            coefficients: &[0., 1.],
            bread: &[0.2, 0., 0., 0.1],
            bread_scales: &[],
            scores: &scores,
            design: Some(&design),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
            wls: None,
        };
        let fit = |prep| {
            let opts = ScpcOptions {
                inference: ScpcInference::ConditionalOls,
                geometry: ScpcGeometry::Exact,
                avc: 0.3,
                cvs: true,
                cv_tolerance: 0.001,
                nthreads: Some(1),
            };
            run_fitted_scpc(prep, &coords, 1, Metric::Euclidean, opts, false, None).unwrap()
        };
        let unclustered = fit(prep);
        let clustered = fit(ScpcPreparation {
            cluster_ids: Some(&[0, 1, 2, 3, 4]),
            ..prep
        });
        for (a, b) in unclustered.scpcstats.iter().zip(&clustered.scpcstats) {
            assert!((a - b).abs() < 1e-10);
        }
        let offset = fit(ScpcPreparation {
            coefficients: &[1e12, 1.],
            ..prep
        });
        assert_eq!(offset.scpcstats[1], unclustered.scpcstats[1]);
        assert_eq!(offset.scpcstats[2], 1e12 / offset.scpcstats[1]);
    }

    #[test]
    fn iv_uses_the_fitted_score_design_with_redundant_instruments_and_fixed_effects() {
        let fe = [0, 0, 0, 1, 1, 1];
        let x = [3., 5., 7., 6., 8., 10.];
        let z: Vec<_> = x.iter().flat_map(|v| [*v, 0., *v * 2.]).collect();
        let fitted = [11., 13., 9., -8., -2., -5.];
        let req = ScpcPreparation {
            n_sites: 3,
            n_obs: 6,
            n_scores: 1,
            coefficients: &[0.5],
            bread: &[2.],
            bread_scales: &[],
            scores: &[2., -3., 4., -4., 3., -2.],
            design: Some(&x),
            design_cols: 1,
            instruments: Some(&z),
            instrument_cols: 3,
            direction_design: Some(&fitted),
            cluster_ids: Some(&[0, 0, 1, 1, 2, 2]),
            fixed_effects: Some(&fe),
            wls: None,
        };
        let out = prepare_scpc_inputs(req).unwrap();
        assert_eq!(out.wj, [-6., 0., 6.]);
        assert_eq!(out.xj.unwrap(), [0., 12., -12., -18., 18., 0.]);
        let u = out.proj_u.unwrap();
        let v = out.proj_v.unwrap();
        assert!((u.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>() - 1.).abs() < 1e-12);
        // Removing the optional fitted matrix makes the core project the
        // structural X through Z; in this example X is already in that span.
        let projected = prepare_scpc_inputs(ScpcPreparation {
            direction_design: None,
            ..req
        })
        .unwrap()
        .xj
        .unwrap();
        for (a, b) in projected.iter().zip([-12., 0., 12., -12., 0., 12.]) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn iv_rejects_roundoff_only_projections_even_when_their_condition_number_is_one() {
        let x = [1., 0., 0., 1., 0., 0., 0., 0.];
        for projected in [1e-16, 1e-310] {
            let z = [projected, 0., 0., projected, 1., 0., 0., 1.];
            let req = ScpcPreparation {
                n_sites: 4,
                n_obs: 4,
                n_scores: 2,
                coefficients: &[0.],
                bread: &[1., 0.],
                bread_scales: &[],
                scores: &[0.; 8],
                design: Some(&x),
                design_cols: 2,
                instruments: Some(&z),
                instrument_cols: 2,
                direction_design: None,
                cluster_ids: None,
                fixed_effects: None,
                wls: None,
            };
            assert!(prepare_scpc_inputs(req)
                .unwrap_err()
                .message()
                .contains("rank deficient"));
        }
    }

    #[test]
    fn run_model_scpc_validates_nthreads_up_front() {
        let scores = [0.0_f64; 4];
        let coords = [0.0_f64, 1.0];
        let prep = ScpcPreparation {
            n_sites: 2,
            n_obs: 2,
            n_scores: 1,
            coefficients: &[0.0],
            bread: &[1.0],
            bread_scales: &[],
            scores: &scores,
            design: None,
            design_cols: 0,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
            wls: None,
        };
        for bad in [Some(0), Some(crate::threads::MAX_THREADS + 1)] {
            let opts = ScpcOptions {
                inference: ScpcInference::Unconditional,
                geometry: ScpcGeometry::Exact,
                avc: 0.05,
                cvs: false,
                cv_tolerance: 0.001,
                nthreads: bad,
            };
            let err = run_fitted_scpc(prep, &coords, 1, Metric::Euclidean, opts, false, None)
                .unwrap_err();
            assert!(err.message().contains("between 1 and 1024"), "got: {err:?}");
        }
    }

    #[test]
    fn fitted_regression_checks_all_columns_even_when_only_one_slope_is_reported() {
        let x = [1., -1., 1., 0., 1., 1.];
        let u = [1., -2., 1.];
        let b = [2., 0.5];
        let reg = fitted_regression(&x, &u, &b, None, 0., 0.).unwrap();
        assert_eq!(reg.scores, [1., -1., -2., 0., 1., 1.]);
        assert_eq!(reg.direction_sq_sums, [3., 2.]);
        let bad = fitted_regression(&x, &[-2., 1., 1.], &b, None, 0., 0.).unwrap_err();
        assert!(bad.message().contains("normal equations"));
        assert!(fitted_regression(&x, &u, &[2.], None, 0., 0.).is_err());
    }

    #[test]
    fn fitted_regression_cannot_hide_stale_residuals_behind_large_levels() {
        let x = [1., 1e7 - 1., 1., 1e7 - 1., 1., 1e7 + 1., 1., 1e7 + 1.];
        for z in [None, Some((x.as_slice(), 2))] {
            fitted_regression(&x, &[-1., 1., -1., 1.], &[0., 0.], z, 0., 0.).unwrap();
            let err = fitted_regression(&x, &[-1., -1., 1., 1.], &[0., 0.], z, 0., 0.).unwrap_err();
            assert!(err.message().contains("normal equations"));
        }
        for (x, b) in [(1., 1e15), (1e307, 1e-307)] {
            let err = fitted_regression(&[x; 32], &[0.125; 32], &[b], None, 0., 0.).unwrap_err();
            assert!(err.message().contains("normal equations"));
        }
        let x = [0., 1., 1., 0.];
        for z in [None, Some((x.as_slice(), 1))] {
            let u = [1e20, 1., 2., 1e20];
            let err = fitted_regression(&x, &u, &[1.], z, 0., 0.).unwrap_err();
            assert!(err.message().contains("normal equations"));
            let u = [1e20, -1., 1., 1e20];
            let fit = fitted_regression(&x, &u, &[1.], z, 0., 0.).unwrap();
            assert_eq!((fit.scores[0], fit.scores[3]), (0., 0.));
        }
    }

    #[test]
    fn regression_scores_rejects_roundoff_only_iv_and_unrepresentable_raw_bread() {
        let x = [1., 0., 0., 1., 0., 0., 0., 0.];
        let resid = [1., -1., 0.5, -0.5];
        for projected in [1e-16, 1e-310] {
            let z = [projected, 0., 0., projected, 1., 0., 0., 1.];
            let err = regression_scores(&x, &resid, 2, Some((&z, 2))).unwrap_err();
            assert!(
                err.message().contains("rank-deficient 2SLS projection"),
                "got: {err:?}"
            );
        }
        let x_huge = [1e200, 0., 0., 1e200, 1e200, 1e200, 2e200, -1e200];
        let z_huge = [1., 0., 0., 1., 1., 1., 2., -1.];
        // The raw inverse cannot represent even its diagonal in these units.
        let err = regression_scores(&x_huge, &resid, 2, Some((&z_huge, 2))).unwrap_err();
        assert!(err.message().contains("floating-point range"));
    }

    #[test]
    fn regression_rejects_underflowing_raw_scores() {
        let x = [1., 0., 1., 1e-170, 1., 2e-170];
        let residuals = [1e-170, -2e-170, 1e-170];
        for z in [None, Some((x.as_slice(), 2))] {
            let err = fitted_regression(&x, &residuals, &[0., 1.], z, 0., 0.).unwrap_err();
            assert!(err.message().contains("floating-point range"));
        }
    }

    #[test]
    fn noncentered_scaled_fitted_influences_are_invariant_to_units() {
        // The slope direction is [-1/2, 0, 1/2] in the original units.
        let z = [1., 0., 1., 1., 1., 2.];
        for scale in [1., 1e160, 1e200, 1e-200] {
            let x = [1., 0., 1., scale, 1., 2. * scale];
            let b = [1., 0.5 / scale];
            for instruments in [None, Some((z.as_slice(), 2))] {
                let fit = fitted_regression(&x, &[1., -2., 1.], &b, instruments, 0., 0.).unwrap();
                let out = prepare_scpc_inputs(ScpcPreparation {
                    n_sites: 3,
                    n_obs: 3,
                    n_scores: 2,
                    coefficients: &b,
                    bread: &fit.bread,
                    bread_scales: &fit.bread_scales,
                    scores: &fit.scores,
                    design: Some(&x),
                    design_cols: 2,
                    instruments: instruments.map(|(z, _)| z),
                    instrument_cols: instruments.map_or(0, |(_, p)| p),
                    direction_design: None,
                    cluster_ids: None,
                    fixed_effects: None,
                    wls: None,
                })
                .unwrap();
                for v in [out.wj, out.xj.unwrap()] {
                    for (row, expected) in v.as_chunks::<2>().0.iter().zip([-1.5, 0., 1.5]) {
                        assert!((row[1] * scale - expected).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn thin_svd_validates_dimensions() {
        assert!(thin_svd(&[], 0, 2, false).is_err());
        assert!(thin_svd(&[], 2, 0, false).is_err());
        assert!(thin_svd(&[1.0, 2.0, 3.0], 2, 2, false).is_err());
    }

    #[test]
    fn wls_scpc_benchmarks_satisfy_identities_and_invariance() {
        // Deliberately unsorted coordinates to exercise Nyström row-permutation alignment.
        let coords = [
            0.71, 0.12, 0.96, 0.27, 0.52, 0.05, 0.88, 0.34, 0.63, 0.19, 0.80, 0.41,
        ];
        let n = coords.len();
        let x: Vec<f64> = (0..n).flat_map(|i| [1.0, (i as f64 - 5.5) / 3.0]).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 1.0 + 0.5 * ((i as f64 - 5.5) / 3.0) + (i as f64 * 1.7).sin() * 0.4)
            .collect();
        let w: Vec<f64> = (0..n)
            .map(|i| 0.2 + 5.0 * ((i % 4) as f64 + 0.3).powi(2))
            .collect();

        let solve_wls = |design: &[f64], y_vec: &[f64], weights: &[f64]| {
            let max_w = weights.iter().copied().fold(0.0_f64, f64::max);
            let mut xtwx = [0.0; 4];
            let mut xtwy = [0.0; 2];
            for i in 0..n {
                let (wi, x0, x1) = (weights[i] / max_w, design[2 * i], design[2 * i + 1]);
                xtwy[0] += wi * x0 * y_vec[i];
                xtwy[1] += wi * x1 * y_vec[i];
                xtwx[0] += wi * x0 * x0;
                xtwx[1] += wi * x0 * x1;
                xtwx[2] += wi * x1 * x0;
                xtwx[3] += wi * x1 * x1;
            }
            let det = xtwx[0] * xtwx[3] - xtwx[1] * xtwx[2];
            let beta = [
                (xtwx[3] * xtwy[0] - xtwx[1] * xtwy[1]) / det,
                (-xtwx[2] * xtwy[0] + xtwx[0] * xtwy[1]) / det,
            ];
            let resid: Vec<f64> = (0..n)
                .map(|i| y_vec[i] - beta[0] * design[2 * i] - beta[1] * design[2 * i + 1])
                .collect();
            (beta, resid)
        };

        let try_ols = |c: &[f64],
                       n_sites: usize,
                       beta: &[f64],
                       bread: &[f64],
                       scores: &[f64],
                       design: &[f64],
                       cluster_ids: Option<&[usize]>,
                       geometry: ScpcGeometry| {
            let p = beta.len();
            run_fitted_scpc(
                ScpcPreparation {
                    n_sites,
                    n_obs: design.len() / p,
                    n_scores: p,
                    coefficients: beta,
                    bread,
                    bread_scales: &[],
                    scores,
                    design: Some(design),
                    design_cols: p,
                    instruments: None,
                    instrument_cols: 0,
                    direction_design: cluster_ids.is_none().then_some(design),
                    cluster_ids,
                    fixed_effects: None,
                    wls: None,
                },
                c,
                1,
                Metric::Euclidean,
                ScpcOptions {
                    inference: ScpcInference::ConditionalOls,
                    geometry,
                    avc: 0.1,
                    cvs: true,
                    cv_tolerance: 0.001,
                    nthreads: Some(1),
                },
                false,
                None,
            )
        };
        let run_ols = |c: &[f64],
                       n_sites: usize,
                       beta: &[f64],
                       bread: &[f64],
                       scores: &[f64],
                       design: &[f64],
                       geometry: ScpcGeometry| {
            try_ols(c, n_sites, beta, bread, scores, design, None, geometry).unwrap()
        };

        let try_wls = |c: &[f64],
                       n_sites: usize,
                       beta_sel: &[f64],
                       beta_all: &[f64],
                       resid: &[f64],
                       design: &[f64],
                       weights: &[f64],
                       cluster_ids: Option<&[usize]>,
                       inference: ScpcInference,
                       geometry: ScpcGeometry| {
            run_fitted_scpc(
                ScpcPreparation {
                    n_sites,
                    n_obs: weights.len(),
                    n_scores: beta_all.len(),
                    coefficients: beta_sel,
                    bread: &[],
                    bread_scales: &[],
                    scores: &[],
                    design: Some(design),
                    design_cols: beta_all.len(),
                    instruments: None,
                    instrument_cols: 0,
                    direction_design: None,
                    cluster_ids,
                    fixed_effects: None,
                    wls: Some(WlsInputs {
                        weights,
                        residuals: resid,
                        full_coefficients: beta_all,
                    }),
                },
                c,
                1,
                Metric::Euclidean,
                ScpcOptions {
                    inference,
                    geometry,
                    avc: 0.1,
                    cvs: true,
                    cv_tolerance: 0.001,
                    nthreads: Some(1),
                },
                false,
                None,
            )
        };
        let run_wls = |c: &[f64],
                       n_sites: usize,
                       beta_sel: &[f64],
                       beta_all: &[f64],
                       resid: &[f64],
                       design: &[f64],
                       weights: &[f64],
                       cluster_ids: Option<&[usize]>,
                       inference: ScpcInference,
                       geometry: ScpcGeometry| {
            try_wls(
                c,
                n_sites,
                beta_sel,
                beta_all,
                resid,
                design,
                weights,
                cluster_ids,
                inference,
                geometry,
            )
            .unwrap()
        };

        let nystrom = ScpcGeometry::Nystrom {
            seed: 7,
            landmarks: 8,
            samples: 3,
        };
        let ones = vec![3.7; n];
        let (beta_c, resid_c) = solve_wls(&x, &y, &ones);
        let reg_ols = regression_scores_with_directions(&x, &resid_c, 2, None).unwrap();
        let (beta_w, resid_w) = solve_wls(&x, &y, &w);
        let x_tilde: Vec<f64> = (0..n)
            .flat_map(|i| [x[2 * i] * w[i].sqrt(), x[2 * i + 1] * w[i].sqrt()])
            .collect();
        let r_tilde: Vec<f64> = (0..n)
            .map(|i| {
                y[i] * w[i].sqrt() - beta_w[0] * x_tilde[2 * i] - beta_w[1] * x_tilde[2 * i + 1]
            })
            .collect();
        let reg_tilde = regression_scores_with_directions(&x_tilde, &r_tilde, 2, None).unwrap();

        // 1 & 2. Exact AND Nyström (unsorted coords): constant-weight OLS parity,
        //        Precision == sqrt(w)-rescaled OLS, and Both == max(Raw, Precision).
        for geom in [ScpcGeometry::Exact, nystrom] {
            let ols_ref = run_ols(
                &coords,
                n,
                &beta_c,
                &reg_ols.bread,
                &reg_ols.scores,
                &x,
                geom,
            );
            for bench in [
                WeightBenchmark::Both,
                WeightBenchmark::Raw,
                WeightBenchmark::Precision,
            ] {
                let w_const = run_wls(
                    &coords,
                    n,
                    &beta_c,
                    &beta_c,
                    &resid_c,
                    &x,
                    &ones,
                    None,
                    ScpcInference::ConditionalWls(bench),
                    geom,
                );
                for (a, b) in ols_ref.scpcstats.iter().zip(&w_const.scpcstats) {
                    assert!(
                        (a - b).abs() < 1e-11,
                        "geom={geom:?} bench={bench:?}: {a} vs {b}"
                    );
                }
            }
            let out_raw = run_wls(
                &coords,
                n,
                &beta_w,
                &beta_w,
                &resid_w,
                &x,
                &w,
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Raw),
                geom,
            );
            let out_prec = run_wls(
                &coords,
                n,
                &beta_w,
                &beta_w,
                &resid_w,
                &x,
                &w,
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Precision),
                geom,
            );
            let out_both = run_wls(
                &coords,
                n,
                &beta_w,
                &beta_w,
                &resid_w,
                &x,
                &w,
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Both),
                geom,
            );
            let out_tilde = run_ols(
                &coords,
                n,
                &beta_w,
                &reg_tilde.bread,
                &reg_tilde.scores,
                &x_tilde,
                geom,
            );
            for (a, b) in out_prec.scpcstats.iter().zip(&out_tilde.scpcstats) {
                assert!(
                    (a - b).abs() < 1e-11,
                    "geom={geom:?} prec vs tilde: {a} vs {b}"
                );
            }
            for j in 0..2 {
                assert_eq!(out_both.scpcstats[j * 6 + 1], out_raw.scpcstats[j * 6 + 1]);
                assert!(
                    (out_both.scpcstats[j * 6 + 3]
                        - out_raw.scpcstats[j * 6 + 3].max(out_prec.scpcstats[j * 6 + 3]))
                    .abs()
                        < 1e-12
                );
                assert!(
                    (out_both.critical_95[j] - out_raw.critical_95[j].max(out_prec.critical_95[j]))
                        .abs()
                        < 1e-12
                );
            }
            let cvs_both = out_both.scpccvs.as_ref().unwrap();
            for ((&b, &r), &p) in cvs_both
                .iter()
                .zip(out_raw.scpccvs.as_ref().unwrap())
                .zip(out_prec.scpccvs.as_ref().unwrap())
            {
                assert!((b - r.max(p)).abs() < 1e-12);
            }
        }

        // 3. Weight scaling (1e-160..1e160), slope unit invariance (1e-200..1e200) for both
        //    conditional and unconditional WLS, k < p subset, and clustered WLS.
        let out_base = run_wls(
            &coords,
            n,
            &beta_w,
            &beta_w,
            &resid_w,
            &x,
            &w,
            None,
            ScpcInference::ConditionalWls(WeightBenchmark::Both),
            ScpcGeometry::Exact,
        );
        let out_uncond = run_wls(
            &coords,
            n,
            &beta_w,
            &beta_w,
            &resid_w,
            &x,
            &w,
            None,
            ScpcInference::Unconditional,
            ScpcGeometry::Exact,
        );
        for factor in [1e-160, 1e160] {
            let w_scaled: Vec<f64> = w.iter().map(|v| v * factor).collect();
            let out_s = run_wls(
                &coords,
                n,
                &beta_w,
                &beta_w,
                &resid_w,
                &x,
                &w_scaled,
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Both),
                ScpcGeometry::Exact,
            );
            for (a, b) in out_base.scpcstats.iter().zip(&out_s.scpcstats) {
                assert!((a - b).abs() < 1e-10, "factor={factor}: {a} vs {b}");
            }
        }
        for unit_scale in [1e-200, 1e-170, 1e170, 1e200] {
            let x_unit: Vec<f64> = (0..n)
                .flat_map(|i| [x[2 * i], x[2 * i + 1] * unit_scale])
                .collect();
            let beta_unit = [beta_w[0], beta_w[1] / unit_scale];
            for (inf, base) in [
                (
                    ScpcInference::ConditionalWls(WeightBenchmark::Both),
                    &out_base,
                ),
                (ScpcInference::Unconditional, &out_uncond),
            ] {
                let out_u = run_wls(
                    &coords,
                    n,
                    &beta_unit,
                    &beta_unit,
                    &resid_w,
                    &x_unit,
                    &w,
                    None,
                    inf,
                    ScpcGeometry::Exact,
                );
                // t-stat and p-value are unit-invariant for both intercept and scaled slope.
                for j in 0..2 {
                    assert!(
                        (out_u.scpcstats[j * 6 + 2] - base.scpcstats[j * 6 + 2]).abs() < 1e-10,
                        "scale={unit_scale} inf={inf:?} j={j} t mismatch"
                    );
                    assert!(
                        (out_u.scpcstats[j * 6 + 3] - base.scpcstats[j * 6 + 3]).abs() < 1e-10,
                        "scale={unit_scale} inf={inf:?} j={j} p mismatch"
                    );
                }
            }
        }
        let out_k1 = run_wls(
            &coords,
            n,
            &beta_w[..1],
            &beta_w,
            &resid_w,
            &x,
            &w,
            None,
            ScpcInference::ConditionalWls(WeightBenchmark::Both),
            ScpcGeometry::Exact,
        );
        for (a, b) in out_k1.scpcstats.iter().zip(&out_base.scpcstats[..6]) {
            assert!((a - b).abs() < 1e-12);
        }
        let cl_ids: Vec<usize> = (0..n).map(|i| i % 6).collect();
        let cl_coords = [0.71, 0.12, 0.96, 0.27, 0.52, 0.05];
        for geom in [
            ScpcGeometry::Exact,
            ScpcGeometry::Nystrom {
                seed: 7,
                landmarks: 4,
                samples: 3,
            },
        ] {
            let cl_raw = run_wls(
                &cl_coords,
                6,
                &beta_w,
                &beta_w,
                &resid_w,
                &x,
                &w,
                Some(&cl_ids),
                ScpcInference::ConditionalWls(WeightBenchmark::Raw),
                geom,
            );
            let cl_prec = run_wls(
                &cl_coords,
                6,
                &beta_w,
                &beta_w,
                &resid_w,
                &x,
                &w,
                Some(&cl_ids),
                ScpcInference::ConditionalWls(WeightBenchmark::Precision),
                geom,
            );
            let cl_both = run_wls(
                &cl_coords,
                6,
                &beta_w,
                &beta_w,
                &resid_w,
                &x,
                &w,
                Some(&cl_ids),
                ScpcInference::ConditionalWls(WeightBenchmark::Both),
                geom,
            );
            for j in 0..2 {
                assert!(
                    (cl_both.scpcstats[j * 6 + 3]
                        - cl_raw.scpcstats[j * 6 + 3].max(cl_prec.scpcstats[j * 6 + 3]))
                    .abs()
                        < 1e-12
                );
            }
        }

        // 4. Oblique annihilation (I - U_raw V_raw')(W X) == 0 across wide weight ratios.
        let w_wide: Vec<f64> = (0..n).map(|i| 10.0_f64.powi(i as i32 - 6)).collect();
        let (bw, rw) = solve_wls(&x, &y, &w_wide);
        let prep_wide = ScpcPreparation {
            n_sites: n,
            n_obs: n,
            n_scores: 2,
            coefficients: &bw,
            bread: &[],
            bread_scales: &[],
            scores: &[],
            design: Some(&x),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
            wls: Some(WlsInputs {
                weights: &w_wide,
                residuals: &rw,
                full_coefficients: &bw,
            }),
        };
        let (prepared, _) =
            prepare_scpc_inputs_with_rank_warning(prep_wide, true, WeightBenchmark::Raw).unwrap();
        let (u, v) = (prepared.proj_u.unwrap(), prepared.proj_v.unwrap());
        let wx: Vec<f64> = (0..n)
            .flat_map(|i| [w_wide[i] * x[2 * i], w_wide[i] * x[2 * i + 1]])
            .collect();
        let vtwx = product(&v, &wx, 2, n, 2, true).unwrap();
        let proj = product(&u, &vtwx, n, 2, 2, false).unwrap();
        let max_wx = wx.iter().map(|val| val.abs()).fold(0.0_f64, f64::max);
        let max_err = wx
            .iter()
            .zip(&proj)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err <= 1e-12 * max_wx, "oblique resid err={max_err}");

        // 5. Reject non-positive weights, failed weighted normal equations, direction_design,
        //    and absorbed FE; extreme positive ratios [1e308, 1e-320] stay strictly positive.
        let mut bad_w = w.clone();
        for bad in [0.0, -1.0, f64::NAN] {
            bad_w[0] = bad;
            assert!(prepare_scpc_inputs(ScpcPreparation {
                wls: Some(WlsInputs {
                    weights: &bad_w,
                    residuals: &resid_w,
                    full_coefficients: &beta_w,
                }),
                ..prep_wide
            })
            .is_err());
        }
        // Unweighted OLS residuals fail weighted normal equations under non-constant weights,
        // and huge residuals (~1e308) or mismatched selected coefficients are also rejected.
        let err_ne = prepare_scpc_inputs(ScpcPreparation {
            coefficients: &beta_c,
            wls: Some(WlsInputs {
                weights: &w,
                residuals: &resid_c,
                full_coefficients: &beta_c,
            }),
            ..prep_wide
        })
        .unwrap_err();
        assert!(err_ne.message().contains("normal equations"));
        let err_huge_ne = prepare_scpc_inputs(ScpcPreparation {
            coefficients: &[0.0, 0.0],
            wls: Some(WlsInputs {
                weights: &w,
                residuals: &vec![1e308; n],
                full_coefficients: &[0.0, 0.0],
            }),
            ..prep_wide
        })
        .unwrap_err();
        assert!(err_huge_ne.message().contains("normal equations"));
        let err_coef_mismatch = prepare_scpc_inputs(ScpcPreparation {
            coefficients: &[bw[0] + 1.0],
            ..prep_wide
        })
        .unwrap_err();
        assert!(err_coef_mismatch.message().contains("full_coefficients"));
        // Large fitted offset (1e12) must not disable the weighted normal-equation check on a
        // truncated slope (`beta_1 = 0`).
        let x_off: Vec<f64> = (0..n).flat_map(|i| [1.0, 1e-16 * x[2 * i + 1]]).collect();
        let u_trunc: Vec<f64> = (0..n)
            .map(|i| 0.02 * x[2 * i + 1] + 0.002 * resid_w[i])
            .collect();
        let err_trunc = prepare_scpc_inputs(ScpcPreparation {
            coefficients: &[1e12, 0.0],
            design: Some(&x_off),
            wls: Some(WlsInputs {
                weights: &w,
                residuals: &u_trunc,
                full_coefficients: &[1e12, 0.0],
            }),
            ..prep_wide
        })
        .unwrap_err();
        assert!(err_trunc.message().contains("normal equations"));
        // S1: Exact-zero directions match between OLS and constant-weight WLS across integer
        // shifts and row reversals, while genuine small negative directions (2^-46) are preserved.
        let u_z = [1.0, 1.0, -1.0, -1.0, 0.0, 0.0];
        let b_z = [0.0, 2.32];
        let w_z = [1.0; 6];
        let c_fwd = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let c_rev = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0];
        let u_z_rev: Vec<f64> = u_z.iter().rev().copied().collect();
        for shift in [-1.0_f64, 0.0, 1.0, 100.0, 10_000.0] {
            let xs = [
                shift,
                2.0 + shift,
                shift,
                2.0 + shift,
                1.0 + shift,
                1.0 + shift,
            ];
            let x_fwd: Vec<f64> = xs.iter().flat_map(|&v| [1.0, v]).collect();
            let x_rev: Vec<f64> = xs.iter().rev().flat_map(|&v| [1.0, v]).collect();
            let reg_z = regression_scores_with_directions(&x_fwd, &u_z, 2, None).unwrap();
            let ols_fwd = run_ols(
                &c_fwd,
                6,
                &b_z,
                &reg_z.bread,
                &reg_z.scores,
                &x_fwd,
                ScpcGeometry::Exact,
            );
            let wls_fwd = run_wls(
                &c_fwd,
                6,
                &b_z,
                &b_z,
                &u_z,
                &x_fwd,
                &w_z,
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Both),
                ScpcGeometry::Exact,
            );
            let wls_rev = run_wls(
                &c_rev,
                6,
                &b_z,
                &b_z,
                &u_z_rev,
                &x_rev,
                &w_z,
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Both),
                ScpcGeometry::Exact,
            );
            let p = wls_fwd.scpcstats[9];
            assert!((p - wls_rev.scpcstats[9]).abs() < 1e-12, "shift={shift}");
            assert!((p - ols_fwd.scpcstats[9]).abs() < 1e-12, "shift={shift}");
        }
        let delta = 2.0_f64.powi(-46);
        let x_small = [
            1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -delta, 1.0, delta,
        ];
        let reg_small = regression_scores_with_directions(&x_small, &u_z, 2, None).unwrap();
        let ols_small = run_ols(
            &c_fwd,
            6,
            &b_z,
            &reg_small.bread,
            &reg_small.scores,
            &x_small,
            ScpcGeometry::Exact,
        );
        let wls_small = run_wls(
            &c_fwd,
            6,
            &b_z,
            &b_z,
            &u_z,
            &x_small,
            &w_z,
            None,
            ScpcInference::ConditionalWls(WeightBenchmark::Both),
            ScpcGeometry::Exact,
        );
        assert!((wls_small.scpcstats[9] - ols_small.scpcstats[9]).abs() < 1e-12);
        // With exact residuals only at the mean, the two intercept influences
        // are +/-1/6. Losing both to roundoff requires a precision error.
        let d = 2.0_f64.powi(-24);
        let near: Vec<_> = [-d, d, -d, d, 0.0, 0.0]
            .into_iter()
            .flat_map(|x| [1.0, 1.0 + x])
            .collect();
        // In contrast, a residual on a zero design row has exactly zero influence.
        let zero_row: Vec<_> = c_fwd.iter().flat_map(|&x| [x, x * x]).collect();
        for (design, residuals, kind) in [
            (
                near,
                [0., 0., 0., 0., 1., -1.],
                crate::ErrorKind::NumericalAccuracy,
            ),
            (
                zero_row,
                [1., 0., 0., 0., 0., 0.],
                crate::ErrorKind::DegenerateVariance,
            ),
        ] {
            let err = try_wls(
                &c_fwd,
                6,
                &[0.0],
                &[0.0, 0.0],
                &residuals,
                &design,
                &w_z,
                None,
                ScpcInference::Unconditional,
                ScpcGeometry::Exact,
            )
            .unwrap_err();
            assert_eq!(err.kind(), kind);
        }
        // Clustered OLS and WLS reject roundoff-only site sums while preserving real site variation.
        let m_zero = 20usize;
        let c_zero: Vec<f64> = (0..m_zero).map(|g| g as f64).collect();
        let ids_zero: Vec<usize> = (0..m_zero).flat_map(|g| [g, g]).collect();
        let x_zero = vec![1.0_f64; 2 * m_zero];
        let w_zero_cl = vec![1.0_f64; 2 * m_zero];
        let u_zero_cl: Vec<f64> = (0..m_zero)
            .flat_map(|g| {
                let jitter = (g as f64 + 1.0) * 1e-16;
                [-1.0 + jitter, 1.0 + jitter]
            })
            .collect();
        assert_eq!(
            try_ols(
                &c_zero,
                m_zero,
                &[1.0],
                &[1.0 / (2 * m_zero) as f64],
                &u_zero_cl,
                &x_zero,
                Some(&ids_zero),
                ScpcGeometry::Exact,
            )
            .unwrap_err()
            .kind(),
            crate::ErrorKind::DegenerateVariance
        );
        for inf in [
            ScpcInference::ConditionalWls(WeightBenchmark::Both),
            ScpcInference::Unconditional,
        ] {
            assert_eq!(
                try_wls(
                    &c_zero,
                    m_zero,
                    &[1.0],
                    &[1.0],
                    &u_zero_cl,
                    &x_zero,
                    &w_zero_cl,
                    Some(&ids_zero),
                    inf,
                    ScpcGeometry::Exact,
                )
                .unwrap_err()
                .kind(),
                crate::ErrorKind::DegenerateVariance
            );
        }
        let u_small_site: Vec<f64> = (0..m_zero)
            .flat_map(|g| {
                let dev = (g as f64 - 9.5) * 1e-6;
                [-1.0 + dev, 1.0 + dev]
            })
            .collect();
        let out_small_site = run_wls(
            &c_zero,
            m_zero,
            &[1.0],
            &[1.0],
            &u_small_site,
            &x_zero,
            &w_zero_cl,
            Some(&ids_zero),
            ScpcInference::ConditionalWls(WeightBenchmark::Both),
            ScpcGeometry::Exact,
        );
        assert!(out_small_site.scpcstats[1].is_finite() && out_small_site.scpcstats[1] > 0.0);
        // Pathological subnormal/underflowing weighted residuals error cleanly instead of corrupting p.
        let w_tiny: Vec<f64> = (0..n)
            .map(|i| if i < n / 2 { 1.0 } else { 1e-300 })
            .collect();
        let u_tiny: Vec<f64> = (0..n)
            .map(|i| if i < n / 2 { 0.0 } else { 1e-200 })
            .collect();
        assert!(prepare_scpc_inputs(ScpcPreparation {
            coefficients: &[0.0, 0.0],
            wls: Some(WlsInputs {
                weights: &w_tiny,
                residuals: &u_tiny,
                full_coefficients: &[0.0, 0.0],
            }),
            ..prep_wide
        })
        .unwrap_err()
        .message()
        .contains("floating-point range"));
        for ext_w in [
            {
                let mut v = vec![1e-165; n];
                v[..5].fill(1e165);
                v
            },
            vec![1e308; n],
            vec![1e-320; n],
            {
                let mut v = vec![1e-320; n];
                v[..5].fill(1e308);
                v
            },
        ] {
            let (be, re) = solve_wls(&x, &y, &ext_w);
            assert!(prepare_scpc_inputs(ScpcPreparation {
                coefficients: &be,
                wls: Some(WlsInputs {
                    weights: &ext_w,
                    residuals: &re,
                    full_coefficients: &be,
                }),
                ..prep_wide
            })
            .is_ok());
        }
        let fe = vec![0; n];
        for bad_prep in [
            ScpcPreparation {
                fixed_effects: Some(&fe),
                ..prep_wide
            },
            ScpcPreparation {
                direction_design: Some(&x),
                ..prep_wide
            },
        ] {
            let err = run_fitted_scpc(
                bad_prep,
                &coords,
                1,
                Metric::Euclidean,
                ScpcOptions {
                    inference: ScpcInference::ConditionalWls(WeightBenchmark::Both),
                    geometry: ScpcGeometry::Exact,
                    avc: 0.1,
                    cvs: false,
                    cv_tolerance: 0.001,
                    nthreads: Some(1),
                },
                false,
                None,
            )
            .unwrap_err();
            assert!(err.message().contains("non-absorbed WLS"));
        }
    }
}
