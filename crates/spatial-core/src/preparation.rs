//! Regression-side preparation for exact and Nyström SCPC. All matrices are row-major.

use crate::scpc_op::{run_scpc_prepared, ConditionalFamily, Residualize, ScpcRequest};
use crate::{
    checked_len, linalg, nystrom::normalize_coords, AdvisoryFlags, CoreError, Metric, ScpcOutput,
};

const RANK_TOL: f64 = 1e-10;
const RANK_WARNING_MULTIPLIER: f64 = 10.0;

/// Inputs extracted from the fitted host model. All indices are zero-based.
#[derive(Clone, Copy)]
pub struct ScpcPreparation<'a> {
    pub n_sites: usize,
    pub n_obs: usize,
    pub n_scores: usize,
    /// Estimates of the selected coefficients, in the order of the bread rows.
    pub coefficients: &'a [f64],
    /// Selected rows of the inverse total Hessian (k × n_scores), in fitted score order.
    pub bread: &'a [f64],
    /// Fitted score contribution for each observation (n_obs × n_scores).
    pub scores: &'a [f64],
    /// Actual regressor columns, including the fitted intercept, before FE absorption.
    /// For IV these are the fitted structural regressors. Conditional inference requires them.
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
    /// Optional strictly positive analytic/sampling weights (length `n_obs`) for WLS.
    pub weights: Option<&'a [f64]>,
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
        check_matrix(self.bread, k, self.n_scores)?;
        check_matrix(self.scores, self.n_obs, self.n_scores)?;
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
        if let Some(w) = self.weights {
            check_weights(w, self.n_obs)?;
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
    let (mut min_w, mut max_w) = (f64::INFINITY, 0.0_f64);
    for &w in weights {
        if !w.is_finite() || w <= 0.0 {
            return Err(CoreError::invalid_input(
                "regression weights must be finite and strictly positive",
            ));
        }
        min_w = min_w.min(w);
        max_w = max_w.max(w);
    }
    let scale = if min_w == max_w {
        max_w
    } else {
        (0.5 * (min_w.ln() + max_w.ln())).exp()
    };
    if !(min_w / scale > 0.0 && (max_w / scale).is_finite()) {
        return Err(CoreError::invalid_input(
            "regression weights exceed the representable dynamic range",
        ));
    }
    Ok(scale)
}

/// Validate strictly positive weights and rescale in place by their geometric midpoint.
pub fn normalize_weights(weights: &mut [f64]) -> Result<(), CoreError> {
    let scale = check_weights(weights, weights.len())?;
    for w in weights {
        *w /= scale;
    }
    Ok(())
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

pub(crate) fn equilibrate(a: &mut [f64], cols: usize) -> Vec<f64> {
    let mut scales = vec![0.0_f64; cols];
    for row in a.chunks_exact(cols) {
        for (s, x) in scales.iter_mut().zip(row) {
            *s = s.max(x.abs());
        }
    }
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
    let basis = if rank == svd.s.len() {
        svd.u
    } else {
        svd.u
            .chunks_exact(svd.s.len())
            .flat_map(|row| row[..rank].iter().copied())
            .collect()
    };
    Ok((basis, rank))
}

/// Score matrix, inverse total cross-product, and squared direction column sums.
#[derive(Debug)]
pub struct RegressionScores {
    pub scores: Vec<f64>,
    pub bread: Vec<f64>,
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
    let out = regression_scores_inner(x, residuals, columns, instruments, None, false)?;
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
    regression_scores_inner(x, residuals, columns, instruments, None, true)
}

/// Form weighted WLS score contributions (`w_i * x_i * e_i`) and inverse weighted
/// cross-product `(X' W X)^{-1}`.
pub fn weighted_regression_scores(
    x: &[f64],
    residuals: &[f64],
    weights: &[f64],
    columns: usize,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let out = regression_scores_inner(x, residuals, columns, None, Some(weights), false)?;
    Ok((out.scores, out.bread))
}

fn regression_scores_inner(
    x: &[f64],
    residuals: &[f64],
    columns: usize,
    instruments: Option<(&[f64], usize)>,
    weights: Option<&[f64]>,
    compute_dir_sq: bool,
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
    let weight_scale = match weights {
        Some(_) if instruments.is_some() => {
            return Err(CoreError::invalid_input(
                "weighted SCPC supports non-absorbed WLS fits only",
            ))
        }
        Some(w) => Some(check_weights(w, n)?),
        None => None,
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
        let mut fitted = product(&q, &c, n, rank, columns, false)?;
        for row in fitted.chunks_exact_mut(columns) {
            for (value, &scale) in row.iter_mut().zip(&scales) {
                *value *= scale;
            }
        }
        (fitted, csvd.vt, csvd.s, scales)
    } else {
        let mut x_scaled = x.to_vec();
        let mut scores_out = x.to_vec();
        if let Some(w) = weights {
            let w_scale = weight_scale.expect("validated weight scale");
            for ((s_row, d_row), &wi) in x_scaled
                .chunks_exact_mut(columns)
                .zip(scores_out.chunks_exact_mut(columns))
                .zip(w)
            {
                let wn = wi / w_scale;
                let sw = wn.sqrt();
                for (sv, dv) in s_row.iter_mut().zip(d_row.iter_mut()) {
                    *sv *= sw;
                    *dv *= wn;
                }
            }
            if x_scaled.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::invalid_input(
                    "weighted regression design exceeds the floating-point range",
                ));
            }
        }
        let scales = equilibrate(&mut x_scaled, columns);
        let fit = thin_svd(&x_scaled, n, columns, true)?;
        if fit.s[columns - 1] <= fit.s[0] * RANK_TOL || scales.contains(&0.0) {
            return Err(CoreError::invalid_input(
                "fitted coefficients are not separately identified (rank-deficient design)",
            ));
        }
        (scores_out, fit.vt, fit.s, scales)
    };
    for (row, s) in dual.chunks_exact_mut(columns).zip(singular_values) {
        for (v, scale) in row.iter_mut().zip(&scales) {
            *v = (*v / s) / *scale;
        }
    }
    let bread = product(&dual, &dual, columns, columns, columns, true)?;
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
        if sums.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(CoreError::invalid_input(
                "regression direction norms exceed the floating-point range",
            ));
        }
        sums
    } else {
        Vec::new()
    };
    for (row, &u) in scores.chunks_exact_mut(columns).zip(residuals) {
        for value in row {
            *value *= u;
        }
    }
    if scores.iter().any(|v| !v.is_finite())
        || bread.iter().any(|v| !v.is_finite())
        || (weights.is_some() && (0..columns).any(|j| bread[j * columns + j] <= 0.0))
    {
        return Err(CoreError::invalid_input(
            "regression scores or bread exceed the floating-point range",
        ));
    }
    Ok(RegressionScores {
        scores,
        bread,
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
    prepare_scpc_inputs_with_rank_warning(req, WeightBenchmark::Both).map(|(inputs, _)| inputs)
}

fn prepare_scpc_inputs_with_rank_warning(
    req: ScpcPreparation<'_>,
    weight_benchmark: WeightBenchmark,
) -> Result<(PreparedScpcInputs, bool), CoreError> {
    crate::threads::check_native_process()?;
    req.validate()?;
    let k = req.coefficients.len();
    let mut bread_t = vec![0.0; req.bread.len()];
    transpose::transpose(req.bread, &mut bread_t, req.n_scores, k);
    let grouped;
    let scores = if let Some(ids) = req.cluster_ids {
        let mut sums = crate::zeroed(&[req.n_sites, req.n_scores], "grouped regression scores")?;
        linalg::add_grouped_rows(req.scores, ids, req.n_scores, &mut sums);
        grouped = sums;
        grouped.as_slice()
    } else {
        req.scores
    };
    let mut wj = product(scores, &bread_t, req.n_sites, req.n_scores, k, false)?;
    let n = req.n_sites as f64;
    for v in &mut wj {
        *v *= n;
    }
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

    if let Some(weights) = req.weights {
        if req.instruments.is_some()
            || req.fixed_effects.is_some()
            || req.direction_design.is_some()
        {
            return Err(CoreError::invalid_input(
                "weighted SCPC supports non-absorbed WLS fits only",
            ));
        }
        let w_scale = check_weights(weights, rows)?;
        let w_norm: Vec<f64> = weights.iter().map(|&w| w / w_scale).collect();
        let sqrt_w: Vec<f64> = w_norm.iter().map(|&w| w.sqrt()).collect();

        let mut x_tilde = raw.to_vec();
        for (row, &sw) in x_tilde.chunks_exact_mut(p).zip(&sqrt_w) {
            for value in row {
                *value *= sw;
            }
        }
        if x_tilde.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input(
                "weighted regression design exceeds the floating-point range",
            ));
        }
        let scales = equilibrate(&mut x_tilde, p);
        let deficient = CoreError::invalid_input("WLS residualizer is rank deficient");
        if rows < p || scales.contains(&0.0) {
            return Err(deficient);
        }
        let want_raw = matches!(
            weight_benchmark,
            WeightBenchmark::Raw | WeightBenchmark::Both
        );
        let want_prec = matches!(
            weight_benchmark,
            WeightBenchmark::Precision | WeightBenchmark::Both
        );
        let svd = thin_svd(&x_tilde, rows, p, want_raw)?;
        let cutoff = RANK_TOL * svd.s[0];
        if svd.s[p - 1] <= cutoff {
            return Err(deficient);
        }
        let near_rank_cutoff = svd.s[p - 1] <= RANK_WARNING_MULTIPLIER * cutoff;

        // Base observation-level WLS direction X B_{:,1:k}; equilibrate per column
        // before row-scaling by w' (raw) or sqrt(w') (precision) so extreme bread/weight scales cannot overflow.
        let mut x_bread = product(raw, &bread_t, rows, p, k, false)?;
        if x_bread.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input(
                "SCPC model score directions are non-finite",
            ));
        }
        equilibrate(&mut x_bread, k);
        let build_scaled_xj = |row_scale: &[f64]| -> Result<(Vec<f64>, Vec<f64>), CoreError> {
            let mut xj = x_bread.clone();
            for (row, &s) in xj.chunks_exact_mut(k).zip(row_scale) {
                for v in row {
                    *v *= s;
                }
            }
            if xj.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::invalid_input(
                    "SCPC model score directions are non-finite",
                ));
            }
            let xjs = directions(&xj, k, req.n_sites, req.cluster_ids)?;
            Ok((xj, xjs))
        };

        let raw_family = if want_raw {
            let (xj_raw, xjs_raw) = build_scaled_xj(&w_norm)?;
            // Oblique M_WLS' = I - (W'^{1/2} U)(X_eq V Sigma^{-1})': zero division by small weights.
            let mut proj_u_raw = svd.u.clone();
            for (row, &sw) in proj_u_raw.chunks_exact_mut(p).zip(&sqrt_w) {
                for v in row {
                    *v *= sw;
                }
            }
            let mut x_eq = raw.to_vec();
            for row in x_eq.chunks_exact_mut(p) {
                for (v, &sc) in row.iter_mut().zip(&scales) {
                    *v /= sc;
                }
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
            let (xj_prec, xjs_prec) = build_scaled_xj(&sqrt_w)?;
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
        return Ok((out, near_rank_cutoff));
    }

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
        out.proj_u = Some(svd.u);
        out.proj_v = None;
    }
    for value in &mut xj {
        *value *= n;
    }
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
    if prep.weights.is_some()
        && (prep.instruments.is_some()
            || prep.fixed_effects.is_some()
            || prep.direction_design.is_some()
            || residualize.is_some())
    {
        return Err(CoreError::invalid_input(
            "weighted SCPC supports non-absorbed WLS fits only",
        ));
    }
    let weight_benchmark = match options.inference {
        ScpcInference::Unconditional => {
            prep.design = None;
            prep.design_cols = 0;
            prep.instruments = None;
            prep.instrument_cols = 0;
            prep.direction_design = None;
            prep.fixed_effects = None;
            WeightBenchmark::Both
        }
        ScpcInference::ConditionalOls
            if prep.design.is_some() && prep.instruments.is_none() && prep.weights.is_none() =>
        {
            WeightBenchmark::Both
        }
        ScpcInference::ConditionalWls(benchmark)
            if prep.design.is_some() && prep.instruments.is_none() && prep.weights.is_some() =>
        {
            benchmark
        }
        ScpcInference::ConditionalTwoStageLeastSquares
            if prep.design.is_some() && prep.instruments.is_some() && prep.weights.is_none() =>
        {
            WeightBenchmark::Both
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
    let (inputs, near_rank_cutoff) = prepare_scpc_inputs_with_rank_warning(prep, weight_benchmark)?;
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
                    scores: &[0.; 8],
                    design: Some(&design),
                    design_cols: 2,
                    instruments: None,
                    instrument_cols: 0,
                    direction_design: None,
                    cluster_ids: None,
                    fixed_effects: None,
                    weights: None,
                };
                assert_eq!(
                    prepare_scpc_inputs_with_rank_warning(req, WeightBenchmark::Both)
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
                    prepare_scpc_inputs_with_rank_warning(iv, WeightBenchmark::Both)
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
            scores: &scores,
            design: Some(&design),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
            weights: None,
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
            scores: &[2., -3., 4., -4., 3., -2.],
            design: Some(&x),
            design_cols: 1,
            instruments: Some(&z),
            instrument_cols: 3,
            direction_design: Some(&fitted),
            cluster_ids: Some(&[0, 0, 1, 1, 2, 2]),
            fixed_effects: Some(&fe),
            weights: None,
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
                scores: &[0.; 8],
                design: Some(&x),
                design_cols: 2,
                instruments: Some(&z),
                instrument_cols: 2,
                direction_design: None,
                cluster_ids: None,
                fixed_effects: None,
                weights: None,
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
            scores: &scores,
            design: None,
            design_cols: 0,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
            weights: None,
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
    fn regression_scores_rejects_roundoff_only_iv_and_handles_extreme_scale() {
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
        let (scores, bread) = regression_scores(&x_huge, &resid, 2, Some((&z_huge, 2))).unwrap();
        assert!(scores.iter().all(|v| v.is_finite()));
        assert!(bread.iter().all(|v| v.is_finite()));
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
            let mut xtwx = [0.0; 4];
            let mut xtwy = [0.0; 2];
            for i in 0..n {
                let (wi, x0, x1) = (weights[i], design[2 * i], design[2 * i + 1]);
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
            let (scores, bread) = weighted_regression_scores(design, &resid, weights, 2)
                .expect("weighted regression scores");
            (beta, resid, scores, bread)
        };

        let run_fit = |c: &[f64],
                       n_sites: usize,
                       beta: &[f64],
                       bread: &[f64],
                       scores: &[f64],
                       design: &[f64],
                       weights: Option<&[f64]>,
                       cluster_ids: Option<&[usize]>,
                       inference: ScpcInference,
                       geometry: ScpcGeometry| {
            run_fitted_scpc(
                ScpcPreparation {
                    n_sites,
                    n_obs: n,
                    n_scores: 2,
                    coefficients: beta,
                    bread,
                    scores,
                    design: Some(design),
                    design_cols: 2,
                    instruments: None,
                    instrument_cols: 0,
                    direction_design: None,
                    cluster_ids,
                    fixed_effects: None,
                    weights,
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
            .unwrap()
        };

        let nystrom = ScpcGeometry::Nystrom {
            seed: 7,
            landmarks: 8,
            samples: 3,
        };
        let (beta_c, resid_c, scores_c, bread_c) = solve_wls(&x, &y, &vec![3.7; n]);
        let reg_ols = regression_scores_with_directions(&x, &resid_c, 2, None).unwrap();
        let (beta_w, _resid_w, scores_w, bread_w) = solve_wls(&x, &y, &w);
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
        let ones = vec![3.7; n];
        for geom in [ScpcGeometry::Exact, nystrom] {
            let ols_ref = run_fit(
                &coords,
                n,
                &beta_c,
                &reg_ols.bread,
                &reg_ols.scores,
                &x,
                None,
                None,
                ScpcInference::ConditionalOls,
                geom,
            );
            for bench in [
                WeightBenchmark::Both,
                WeightBenchmark::Raw,
                WeightBenchmark::Precision,
            ] {
                let w_const = run_fit(
                    &coords,
                    n,
                    &beta_c,
                    &bread_c,
                    &scores_c,
                    &x,
                    Some(&ones),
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
            let out_raw = run_fit(
                &coords,
                n,
                &beta_w,
                &bread_w,
                &scores_w,
                &x,
                Some(&w),
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Raw),
                geom,
            );
            let out_prec = run_fit(
                &coords,
                n,
                &beta_w,
                &bread_w,
                &scores_w,
                &x,
                Some(&w),
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Precision),
                geom,
            );
            let out_both = run_fit(
                &coords,
                n,
                &beta_w,
                &bread_w,
                &scores_w,
                &x,
                Some(&w),
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Both),
                geom,
            );
            let out_tilde = run_fit(
                &coords,
                n,
                &beta_w,
                &reg_tilde.bread,
                &reg_tilde.scores,
                &x_tilde,
                None,
                None,
                ScpcInference::ConditionalOls,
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

        // 3. Extreme weight scaling invariance (1e-160 and 1e160), k < p subset, and clustered WLS.
        let out_base = run_fit(
            &coords,
            n,
            &beta_w,
            &bread_w,
            &scores_w,
            &x,
            Some(&w),
            None,
            ScpcInference::ConditionalWls(WeightBenchmark::Both),
            ScpcGeometry::Exact,
        );
        for factor in [1e-160, 1e160] {
            let w_scaled: Vec<f64> = w.iter().map(|v| v * factor).collect();
            let (scores_s, bread_s) =
                weighted_regression_scores(&x, &_resid_w, &w_scaled, 2).unwrap();
            let out_s = run_fit(
                &coords,
                n,
                &beta_w,
                &bread_s,
                &scores_s,
                &x,
                Some(&w_scaled),
                None,
                ScpcInference::ConditionalWls(WeightBenchmark::Both),
                ScpcGeometry::Exact,
            );
            for (a, b) in out_base.scpcstats.iter().zip(&out_s.scpcstats) {
                assert!((a - b).abs() < 1e-10, "factor={factor}: {a} vs {b}");
            }
        }
        let out_k1 = run_fit(
            &coords,
            n,
            &beta_w[..1],
            &bread_w[..2],
            &scores_w,
            &x,
            Some(&w),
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
            let cl_raw = run_fit(
                &cl_coords,
                6,
                &beta_w,
                &bread_w,
                &scores_w,
                &x,
                Some(&w),
                Some(&cl_ids),
                ScpcInference::ConditionalWls(WeightBenchmark::Raw),
                geom,
            );
            let cl_prec = run_fit(
                &cl_coords,
                6,
                &beta_w,
                &bread_w,
                &scores_w,
                &x,
                Some(&w),
                Some(&cl_ids),
                ScpcInference::ConditionalWls(WeightBenchmark::Precision),
                geom,
            );
            let cl_both = run_fit(
                &cl_coords,
                6,
                &beta_w,
                &bread_w,
                &scores_w,
                &x,
                Some(&w),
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
        let (bw, rw, scores_wide, bread_wide) = solve_wls(&x, &y, &w_wide);
        let prep_wide = ScpcPreparation {
            n_sites: n,
            n_obs: n,
            n_scores: 2,
            coefficients: &bw,
            bread: &bread_wide,
            scores: &scores_wide,
            design: Some(&x),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
            weights: Some(&w_wide),
        };
        let (prepared, _) =
            prepare_scpc_inputs_with_rank_warning(prep_wide, WeightBenchmark::Raw).unwrap();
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

        // 5. Reject non-positive weights, extreme unrepresentable ratios, direction_design, and absorbed FE on WLS.
        let mut bad_w = w;
        for bad in [0.0, -1.0, f64::NAN] {
            bad_w[0] = bad;
            assert!(weighted_regression_scores(&x, &rw, &bad_w, 2).is_err());
        }
        let mut ext_w = vec![1e-165; n];
        for v in &mut ext_w[..5] {
            *v = 1e165;
        }
        assert!(check_weights(&ext_w, n).is_ok());
        assert!(weighted_regression_scores(&x, &rw, &vec![1e308; n], 2).is_ok());
        assert!(weighted_regression_scores(&x, &rw, &vec![1e-320; n], 2).is_ok());
        ext_w[0] = 1e308;
        ext_w[n - 1] = 1e-320;
        assert!(check_weights(&ext_w, n).is_err());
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
