//! Regression-side preparation for exact and Nyström SCPC. All matrices are row-major.

use crate::scpc_op::{run_scpc_prepared, Residualize, ScpcRequest};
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
}

#[derive(Debug)]
pub struct PreparedScpcInputs {
    /// Scaled influence contributions for each site, separate from coefficient estimates.
    pub wj: Vec<f64>,
    pub xj: Option<Vec<f64>>,
    pub xjs: Option<Vec<f64>>,
    /// Left and right projection factors, already transposed as required for IV.
    pub proj_u: Option<Vec<f64>>,
    pub proj_v: Option<Vec<f64>>,
    pub proj_rank: usize,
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
        Ok(())
    }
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
    vt: Vec<f64>,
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
    let out = regression_scores_inner(x, residuals, columns, instruments, false)?;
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
    regression_scores_inner(x, residuals, columns, instruments, true)
}

fn regression_scores_inner(
    x: &[f64],
    residuals: &[f64],
    columns: usize,
    instruments: Option<(&[f64], usize)>,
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
        let mut scaled = x.to_vec();
        let scales = equilibrate(&mut scaled, columns);
        let fit = thin_svd(&scaled, n, columns, true)?;
        if fit.s[columns - 1] <= fit.s[0] * RANK_TOL || scales.contains(&0.0) {
            return Err(CoreError::invalid_input(
                "fitted coefficients are not separately identified (rank-deficient design)",
            ));
        }
        (x.to_vec(), fit.vt, fit.s, scales)
    };
    for (row, s) in dual.chunks_exact_mut(columns).zip(singular_values) {
        for (v, scale) in row.iter_mut().zip(&scales) {
            *v = (*v / s) / scale;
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
    if scores.iter().any(|v| !v.is_finite()) || bread.iter().any(|v| !v.is_finite()) {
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
    prepare_scpc_inputs_with_rank_warning(req).map(|(inputs, _)| inputs)
}

fn prepare_scpc_inputs_with_rank_warning(
    req: ScpcPreparation<'_>,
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

/// Statistical procedure requested by the host adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScpcInference {
    ConditionalOls,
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
    match options.inference {
        ScpcInference::Unconditional => {
            prep.design = None;
            prep.design_cols = 0;
            prep.instruments = None;
            prep.instrument_cols = 0;
            prep.direction_design = None;
            prep.fixed_effects = None;
        }
        ScpcInference::ConditionalOls if prep.design.is_some() && prep.instruments.is_none() => {}
        ScpcInference::ConditionalTwoStageLeastSquares
            if prep.design.is_some() && prep.instruments.is_some() => {}
        _ => {
            return Err(CoreError::invalid_input(
                "fitted design does not match the requested SCPC procedure",
            ))
        }
    }
    if residualize.is_some() && (!within_design || prep.fixed_effects.is_some()) {
        return Err(CoreError::invalid_input(
            "host projection requires stored within-transformed matrices",
        ));
    }
    let fe_id = prep.fixed_effects;
    if within_design {
        prep.fixed_effects = None;
    }
    let (inputs, near_rank_cutoff) = prepare_scpc_inputs_with_rank_warning(prep)?;
    let add_rank_advisory = |mut out: ScpcOutput| {
        if near_rank_cutoff {
            out.advisory_flags
                .insert(AdvisoryFlags::NEAR_FITTED_RANK_CUTOFF);
        }
        out
    };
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
        return run_scpc_prepared(request, residualize).map(add_rank_advisory);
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
                };
                assert_eq!(
                    prepare_scpc_inputs_with_rank_warning(req)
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
                    prepare_scpc_inputs_with_rank_warning(iv)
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
}
