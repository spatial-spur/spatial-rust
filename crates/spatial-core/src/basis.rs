//! Symmetric eigensolvers and the centered SCPC working basis (0.6.0 unified tolerances).

use crate::contract::{BasisKind, BasisMetadata};
use crate::{checked_len, covariance::phi_neg_exp, linalg, CoreError};
use rayon::prelude::*;
use std::borrow::Cow;

#[cfg(all(target_vendor = "apple", not(feature = "portable")))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn dsyevr_(
        job: *const u8,
        range: *const u8,
        triangle: *const u8,
        n: *const i32,
        matrix: *mut f64,
        leading_dimension: *const i32,
        lower_value: *const f64,
        upper_value: *const f64,
        lower_index: *const i32,
        upper_index: *const i32,
        tolerance: *const f64,
        found: *mut i32,
        values: *mut f64,
        vectors: *mut f64,
        vector_dimension: *const i32,
        support: *mut i32,
        work: *mut f64,
        work_len: *const i32,
        iwork: *mut i32,
        iwork_len: *const i32,
        status: *mut i32,
    );
    fn dsyevd_(
        jobz: *const u8,
        uplo: *const u8,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        w: *mut f64,
        work: *mut f64,
        lwork: *const i32,
        iwork: *mut i32,
        liwork: *const i32,
        info: *mut i32,
    );
    fn cblas_dgemv(
        order: i32,
        transpose: i32,
        rows: i32,
        cols: i32,
        alpha: f64,
        matrix: *const f64,
        stride: i32,
        x: *const f64,
        inc_x: i32,
        beta: f64,
        y: *mut f64,
        inc_y: i32,
    );
}

/// Unified numerical rank/block floor per `spec/0.6.0/numerics.md#21-rank-and-eigenvalue-blocks`:
/// `tau_floor = 64 * epsilon * m_op`, where `m_op` is the size of the spatial operator.
#[inline]
pub(crate) fn tau_floor(m_op: usize) -> f64 {
    64.0 * f64::EPSILON * (m_op.max(1) as f64)
}

#[inline]
pub(crate) fn positive_eigen_threshold(leading: f64, m_op: usize) -> f64 {
    tau_floor(m_op).max(1e-12 * leading.max(0.0))
}

#[inline]
pub(crate) fn eigen_gap_tolerance(leading: f64, m_op: usize) -> f64 {
    tau_floor(m_op).max(1e-11 * leading.abs())
}

pub struct ScpcBasis {
    /// Row-major weights `n x (q + 1)`, with a normalized constant in column 0.
    pub weights: Vec<f64>,
    /// Eigenvalues corresponding to the nonconstant weight columns.
    pub eigenvalues: Vec<f64>,
    /// True when leading eigenvalues are numerically tied or degenerate across the cutoff.
    pub tied: bool,
    /// Complete positive eigenspace sizes within the computed prefix.
    pub candidates: Vec<usize>,
    /// The requested prefix ended inside a positive block.
    pub cutoff_tied: bool,
    /// There are additional positive directions beyond the prefix.
    pub more_positive: bool,
}

impl ScpcBasis {
    pub(crate) fn metadata(&self, q_requested: usize, q_effective: usize) -> BasisMetadata {
        let max_pos = self.candidates.last().copied().unwrap_or(0);
        let (lb, total, all_used) = if self.more_positive {
            (max_pos + 1, None, Some(false))
        } else {
            (max_pos, Some(max_pos), Some(q_effective == max_pos))
        };
        BasisMetadata {
            kind: BasisKind::Exact,
            q_requested,
            q_effective,
            positive_rank_lower_bound: lb,
            total_positive_rank: total,
            all_positive_directions_used: all_used,
            retained_tie_count: retained_tie_count(&self.candidates, q_effective),
        }
    }
}

pub(crate) fn retained_tie_count(block_ends: &[usize], q: usize) -> usize {
    std::iter::once(0)
        .chain(block_ends.iter().copied())
        .zip(block_ends.iter().copied())
        .take_while(|&(_, end)| end <= q)
        .filter(|&(start, end)| end - start > 1)
        .count()
}

/// The leading algebraic eigenvectors of the exponential covariance restricted
/// to the centered subspace, with the normalized constant prepended.
/// Uses operator size `m_op = n` under the unified 0.6.0 rank/block rules.
pub fn scpc_basis(
    distances: &[f64],
    n: usize,
    scale: f64,
    q: usize,
) -> Result<ScpcBasis, CoreError> {
    scpc_basis_with_op_size(distances, n, scale, q, n)
}

pub(crate) fn scpc_basis_with_op_size(
    distances: &[f64],
    n: usize,
    scale: f64,
    q: usize,
    m_op: usize,
) -> Result<ScpcBasis, CoreError> {
    crate::threads::check_native_process()?;
    if q == 0 || q >= n || n > i32::MAX as usize / 26 || distances.len() != checked_len(&[n, n])? {
        return Err(CoreError::invalid_input(
            "SCPC basis dimensions do not match",
        ));
    }
    if !scale.is_finite() || scale < 0.0 {
        return Err(CoreError::invalid_input(
            "SCPC basis scale must be finite and nonnegative",
        ));
    }
    if distances.iter().any(|&d| !d.is_finite() || d < 0.0) {
        return Err(CoreError::invalid_input(
            "distances must be finite and nonnegative",
        ));
    }

    let dimension = n - 1;
    let covariance = contrast_covariance(distances, n, scale);
    let eigen = leading_eigenpairs(Cow::Owned(covariance), dimension, q, m_op)?;
    let blocks = positive_blocks(&eigen.values, eigen.next_value, m_op);

    let root_n = (n as f64).sqrt();
    let mut result = vec![root_n.recip(); checked_len(&[n, q + 1])?];
    for (j, vector) in eigen.vectors.chunks_exact(dimension).enumerate() {
        let sum = vector.iter().sum::<f64>();
        let correction = sum / (root_n * (root_n + 1.0));
        for (row, &value) in result.chunks_exact_mut(q + 1).zip(vector) {
            row[j + 1] = value - correction;
        }
        result[dimension * (q + 1) + j + 1] = -sum / root_n;
    }
    Ok(ScpcBasis {
        weights: result,
        eigenvalues: eigen.values,
        tied: blocks.tied,
        candidates: blocks.ends,
        cutoff_tied: blocks.cutoff_tied,
        more_positive: blocks.more_positive,
    })
}

pub struct SymmetricEigen {
    pub values: Vec<f64>,
    pub vectors: Vec<f64>,
    pub tied: bool,
    pub next_value: Option<f64>,
}

#[cfg(test)]
pub(crate) fn symmetric_eigenpairs(
    matrix: &[f64],
    n: usize,
    q: usize,
) -> Result<SymmetricEigen, CoreError> {
    symmetric_eigenpairs_with_op_size(matrix, n, q, n)
}

pub(crate) fn symmetric_eigenpairs_with_op_size(
    matrix: &[f64],
    n: usize,
    q: usize,
    m_op: usize,
) -> Result<SymmetricEigen, CoreError> {
    if n == 0 || q == 0 || q > n || matrix.len() != checked_len(&[n, n])? {
        return Err(CoreError::invalid_input(
            "symmetric eigenproblem dimensions do not match",
        ));
    }
    leading_eigenpairs(Cow::Borrowed(matrix), n, q, m_op)
}

fn leading_eigenpairs(
    mut covariance: Cow<'_, [f64]>,
    n: usize,
    q: usize,
    m_op: usize,
) -> Result<SymmetricEigen, CoreError> {
    let steps = (2 * q + 16).max(64);
    if n >= 256 && steps < n / 2 {
        if let Some(mut pairs) = partial_eigenvectors(&covariance, n, q, steps, m_op)? {
            return Ok(SymmetricEigen {
                next_value: pairs.values.pop(),
                values: pairs.values,
                vectors: pairs.vectors,
                tied: false,
            });
        }
    }
    let mut pairs = dense_eigenpairs(covariance.to_mut(), n, (q + 1).min(n))?;
    let tied = has_tied_values(&pairs.values, m_op);
    let next_value = pairs.values.get(q).copied();
    pairs.values.truncate(q);
    pairs.vectors.truncate(q * n);
    Ok(SymmetricEigen {
        values: pairs.values,
        vectors: pairs.vectors,
        tied,
        next_value,
    })
}

fn fill_centered_kernel_slice(distances: &[f64], scale: f64, out: &mut [f64]) {
    if scale == 0.0 {
        for (o, &d) in out.iter_mut().zip(distances) {
            *o = -0.5 * d;
        }
    } else if scale < 0.01 {
        // Constant-annihilating projected representative: -0.5 * d * phi(scale * d) = expm1(-scale * d) / (2 * scale),
        // wait: H_0 = C_m K(c0) C_m has unscaled eigenvalues, so expm1(-scale * d) = K(c0) - 1 has IDENTICAL
        // C_m (...) C_m matrix without the 1.0 - ... cancellation!
        for (o, &d) in out.iter_mut().zip(distances) {
            let x = scale * d;
            *o = if x == 0.0 {
                0.0
            } else {
                -d * scale * phi_neg_exp(x)
            };
        }
    } else {
        linalg::exp_scaled(distances, -scale, out);
    }
}

fn contrast_covariance(distances: &[f64], n: usize, scale: f64) -> Vec<f64> {
    // The first n-1 columns of the Householder reflection taking the last
    // coordinate vector to -1/sqrt(n) span the centered subspace.
    let m = n - 1;
    let root_n = (n as f64).sqrt();
    let mut last_row = vec![0.0; n];
    fill_centered_kernel_slice(&distances[m * n..], scale, &mut last_row);
    let projection = |row_sum: f64, last: f64| (row_sum / root_n + last) / (root_n + 1.0);
    let mut projected = vec![0.0; n];
    let mut covariance = vec![0.0; m * m];
    let fill_row = |i, (row, result): (&mut [f64], &mut f64)| {
        let start = i * n;
        fill_centered_kernel_slice(&distances[start..start + m], scale, row);
        *result = projection(row.iter().sum::<f64>() + last_row[i], last_row[i]);
    };
    let parallel = crate::threads::use_parallel() && m >= 256;
    if parallel {
        covariance
            .par_chunks_exact_mut(m)
            .zip(projected[..m].par_iter_mut())
            .enumerate()
            .for_each(|(i, row)| fill_row(i, row));
    } else {
        for (i, row) in covariance
            .chunks_exact_mut(m)
            .zip(&mut projected)
            .enumerate()
        {
            fill_row(i, row);
        }
    }
    projected[m] = projection(last_row.iter().sum(), last_row[m]);
    let common = projection(projected.iter().sum(), projected[m]);
    let center_row = |i, row: &mut [f64]| {
        for (j, value) in row.iter_mut().enumerate() {
            *value += common - (projected[i] + projected[j]);
        }
    };
    if parallel {
        covariance
            .par_chunks_exact_mut(m)
            .enumerate()
            .for_each(|(i, row)| center_row(i, row));
    } else {
        for (i, row) in covariance.chunks_exact_mut(m).enumerate() {
            center_row(i, row);
        }
    }
    covariance
}

pub(crate) struct Eigenpairs {
    pub(crate) values: Vec<f64>,
    pub(crate) vectors: Vec<f64>,
}

pub(crate) struct PositiveBlocks {
    pub ends: Vec<usize>,
    pub tied: bool,
    pub cutoff_tied: bool,
    pub more_positive: bool,
}

/// Partition leading eigenvalues under `spec/0.6.0/numerics.md#21-rank-and-eigenvalue-blocks`:
/// - positive predicate: `lambda > max(64 * eps * m_op, 1e-12 * lmax)`
/// - block-gap predicate: `lambda_k - lambda_{k+1} > max(64 * eps * m_op, 1e-11 * lmax)`
pub(crate) fn positive_blocks(values: &[f64], next: Option<f64>, m_op: usize) -> PositiveBlocks {
    if values.is_empty() {
        return PositiveBlocks {
            ends: Vec::new(),
            tied: false,
            cutoff_tied: false,
            more_positive: false,
        };
    }
    let leading = values[0];
    let threshold = positive_eigen_threshold(leading, m_op);
    if !leading.is_finite() || leading <= threshold {
        return PositiveBlocks {
            ends: Vec::new(),
            tied: false,
            cutoff_tied: false,
            more_positive: false,
        };
    }
    let tolerance = eigen_gap_tolerance(leading, m_op);
    let mut ends = Vec::new();
    let mut tied = false;
    let mut cutoff_tied = false;
    for (i, &value) in values.iter().take_while(|&&v| v > threshold).enumerate() {
        let following = values.get(i + 1).copied().or(next);
        if following.is_none_or(|f| value - f > tolerance) {
            ends.push(i + 1);
        } else {
            tied = true;
            if i + 1 == values.len() {
                cutoff_tied = true;
            }
        }
    }
    PositiveBlocks {
        ends,
        tied,
        cutoff_tied,
        more_positive: next.is_some_and(|v| v > threshold),
    }
}

fn has_tied_values(values: &[f64], m_op: usize) -> bool {
    if values.len() < 2 {
        return false;
    }
    let tolerance = eigen_gap_tolerance(values[0], m_op);
    values.windows(2).any(|pair| pair[0] - pair[1] <= tolerance)
}

pub(crate) fn dense_eigenpairs(a: &mut [f64], n: usize, q: usize) -> Result<Eigenpairs, CoreError> {
    if q > n || a.len() < checked_len(&[n, n])? {
        return Err(CoreError::invalid_input(
            "symmetric eigenproblem dimensions do not match",
        ));
    }
    if n == 0 || q == 0 {
        return Ok(Eigenpairs {
            values: Vec::new(),
            vectors: Vec::new(),
        });
    }
    if n == 1 {
        return Ok(Eigenpairs {
            values: vec![a[0]],
            vectors: vec![1.0],
        });
    }
    dense_eigenpairs_backend(a, n, q)
}

#[cfg(all(target_vendor = "apple", not(feature = "portable")))]
fn dense_eigenpairs_backend(a: &mut [f64], n: usize, q: usize) -> Result<Eigenpairs, CoreError> {
    let n_i32 = i32::try_from(n)
        .map_err(|_| CoreError::invalid_input("matrix dimension exceeds LAPACK i32 range"))?;
    let q_i32 = i32::try_from(q)
        .map_err(|_| CoreError::invalid_input("matrix dimension exceeds LAPACK i32 range"))?;
    let mut values = crate::zeroed(&[n], "eigenvalues")?;
    let mut status = 0;
    let alloc_ints = |len: usize, msg: &'static str| -> Result<Vec<i32>, CoreError> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| CoreError::resource_limit(msg))?;
        buf.resize(len, 0);
        Ok(buf)
    };
    let checked_workspaces =
        |work_q: f64, iwork_q: i32, min_work: Option<usize>, min_iwork: Option<usize>| {
            if iwork_q < 1 {
                return Err(CoreError::internal(
                    "SCPC basis eigensolver workspace query failed",
                ));
            }
            if !work_q.is_finite() || !(1.0..=i32::MAX as f64).contains(&work_q) {
                return Err(CoreError::invalid_input(
                    "eigensolver workspace exceeds LAPACK i32 limit",
                ));
            }
            let min_w = min_work.ok_or(CoreError::invalid_input(
                "eigensolver workspace exceeds LAPACK i32 limit",
            ))?;
            let min_iw = min_iwork.ok_or(CoreError::invalid_input(
                "eigensolver integer workspace exceeds LAPACK i32 limit",
            ))?;
            let lwork = (work_q.ceil() as usize).max(min_w);
            let liwork = (iwork_q as usize).max(min_iw);
            let lwork_i32 = i32::try_from(lwork).map_err(|_| {
                CoreError::invalid_input("eigensolver workspace exceeds LAPACK i32 limit")
            })?;
            let liwork_i32 = i32::try_from(liwork).map_err(|_| {
                CoreError::invalid_input("eigensolver integer workspace exceeds LAPACK i32 limit")
            })?;
            Ok((lwork, liwork, lwork_i32, liwork_i32))
        };

    if q == n {
        let mut work_query = 0.0_f64;
        let mut iwork_query = 0_i32;
        let neg1 = -1_i32;
        unsafe {
            dsyevd_(
                b"V".as_ptr(),
                b"L".as_ptr(),
                &n_i32,
                a.as_mut_ptr(),
                &n_i32,
                values.as_mut_ptr(),
                &mut work_query,
                &neg1,
                &mut iwork_query,
                &neg1,
                &mut status,
            );
        }
        if status != 0 {
            return Err(CoreError::internal(
                "SCPC basis eigensolver workspace query failed",
            ));
        }
        let min_work = n
            .checked_mul(n)
            .and_then(|nn| nn.checked_mul(2))
            .and_then(|w| {
                n.checked_mul(6)
                    .and_then(|s| s.checked_add(1)?.checked_add(w))
            });
        let min_iwork = n.checked_mul(5).and_then(|s| s.checked_add(3));
        let (lwork, liwork, lwork_i32, liwork_i32) =
            checked_workspaces(work_query, iwork_query, min_work, min_iwork)?;
        let mut work = crate::zeroed(&[lwork], "eigensolver workspace")?;
        let mut iwork = alloc_ints(liwork, "eigensolver integer workspace allocation failed")?;
        unsafe {
            dsyevd_(
                b"V".as_ptr(),
                b"L".as_ptr(),
                &n_i32,
                a.as_mut_ptr(),
                &n_i32,
                values.as_mut_ptr(),
                work.as_mut_ptr(),
                &lwork_i32,
                iwork.as_mut_ptr(),
                &liwork_i32,
                &mut status,
            );
        }
        if status != 0 {
            return Err(CoreError::internal(
                "SCPC basis eigensolver failed to converge",
            ));
        }
        values.reverse();
        let mut vectors = crate::zeroed(&[n, n], "eigenvectors")?;
        for j in 0..n {
            vectors[(n - 1 - j) * n..(n - j) * n].copy_from_slice(&a[j * n..(j + 1) * n]);
        }
        return Ok(Eigenpairs { values, vectors });
    }

    let mut vectors = crate::zeroed(&[q, n], "eigenvectors")?;
    let support_len = q.checked_mul(2).ok_or(CoreError::invalid_input(
        "matrix dimension exceeds LAPACK i32 range",
    ))?;
    let mut support = alloc_ints(support_len, "eigensolver support allocation failed")?;
    let lower = n_i32 - q_i32 + 1;
    let mut found = 0;
    let mut work_query = 0.0_f64;
    let mut iwork_query = 0_i32;
    let neg1 = -1_i32;
    unsafe {
        dsyevr_(
            b"V".as_ptr(),
            b"I".as_ptr(),
            b"L".as_ptr(),
            &n_i32,
            a.as_mut_ptr(),
            &n_i32,
            &0.0,
            &0.0,
            &lower,
            &n_i32,
            &0.0,
            &mut found,
            values.as_mut_ptr(),
            vectors.as_mut_ptr(),
            &n_i32,
            support.as_mut_ptr(),
            &mut work_query,
            &neg1,
            &mut iwork_query,
            &neg1,
            &mut status,
        );
    }
    if status != 0 {
        return Err(CoreError::internal(
            "SCPC basis eigensolver workspace query failed",
        ));
    }
    let (lwork, liwork, lwork_i32, liwork_i32) = checked_workspaces(
        work_query,
        iwork_query,
        n.checked_mul(26),
        n.checked_mul(10),
    )?;
    let mut work = crate::zeroed(&[lwork], "eigensolver workspace")?;
    let mut iwork = alloc_ints(liwork, "eigensolver integer workspace allocation failed")?;
    unsafe {
        dsyevr_(
            b"V".as_ptr(),
            b"I".as_ptr(),
            b"L".as_ptr(),
            &n_i32,
            a.as_mut_ptr(),
            &n_i32,
            &0.0,
            &0.0,
            &lower,
            &n_i32,
            &0.0,
            &mut found,
            values.as_mut_ptr(),
            vectors.as_mut_ptr(),
            &n_i32,
            support.as_mut_ptr(),
            work.as_mut_ptr(),
            &lwork_i32,
            iwork.as_mut_ptr(),
            &liwork_i32,
            &mut status,
        );
    }
    if status != 0 || found as usize != q {
        return Err(CoreError::internal(
            "SCPC basis eigensolver failed to converge",
        ));
    }
    values.truncate(q);
    values.reverse();
    for j in 0..q / 2 {
        let (left, right) = vectors.split_at_mut((q - 1 - j) * n);
        left[j * n..(j + 1) * n].swap_with_slice(&mut right[..n]);
    }
    Ok(Eigenpairs { values, vectors })
}

#[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
fn dense_eigenpairs_backend(a: &mut [f64], n: usize, q: usize) -> Result<Eigenpairs, CoreError> {
    let par = linalg::faer_par();
    let a_view = faer::MatRef::from_row_major_slice(&a[..n * n], n, n);
    let mut u = faer::Mat::<f64>::zeros(n, n);
    let mut s = faer::diag::Diag::<f64>::zeros(n);
    let req = faer::linalg::evd::self_adjoint_evd_scratch::<f64>(
        n,
        faer::linalg::evd::ComputeEigenvectors::Yes,
        par,
        faer::prelude::default(),
    );
    let mut mem = faer::dyn_stack::MemBuffer::new(req);
    faer::linalg::evd::self_adjoint_evd(
        a_view,
        s.as_mut(),
        Some(u.as_mut()),
        par,
        faer::dyn_stack::MemStack::new(&mut mem),
        faer::prelude::default(),
    )
    .map_err(|_| CoreError::internal("SCPC basis eigensolver failed to converge"))?;

    let diag = s.column_vector();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&i, &j| diag[j].total_cmp(&diag[i]));
    let values: Vec<f64> = order[..q].iter().map(|&idx| diag[idx]).collect();
    let mut vectors = Vec::with_capacity(q * n);
    for &idx in &order[..q] {
        let col = u.col(idx);
        if let Some(slice) = col.try_as_col_major().map(|c| c.as_slice()) {
            vectors.extend_from_slice(slice);
        } else {
            for row in 0..n {
                vectors.push(col[row]);
            }
        }
    }
    Ok(Eigenpairs { values, vectors })
}

fn multiply_vector(a: &[f64], x: &[f64], y: &mut [f64]) {
    let n = x.len();
    assert!(
        n.checked_mul(n).is_some_and(|nn| a.len() >= nn) && y.len() == n,
        "matrix-vector multiply dimension mismatch"
    );
    #[cfg(all(target_vendor = "apple", not(feature = "portable")))]
    {
        if n == 0 {
            return;
        }
        let n_i32 = i32::try_from(n).expect("vector length exceeds CBLAS i32 range");
        unsafe {
            cblas_dgemv(
                101,
                111,
                n_i32,
                n_i32,
                1.0,
                a.as_ptr(),
                n_i32,
                x.as_ptr(),
                1,
                0.0,
                y.as_mut_ptr(),
                1,
            );
        }
    }
    #[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
    linalg::multiply(a, x, y, n, n, 1, false);
}

#[cfg(all(target_vendor = "apple", not(feature = "portable")))]
fn orthogonalize(
    vectors: &[f64],
    work: &mut [f64],
    coefficients: &mut [f64],
    correction: &mut [f64],
) -> f64 {
    assert!(!work.is_empty(), "work vector must be non-empty");
    assert_eq!(
        vectors.len() % work.len(),
        0,
        "basis vectors length must be a multiple of work length"
    );
    let count_usize = vectors.len() / work.len();
    assert!(
        coefficients.len() >= count_usize && correction.len() >= count_usize,
        "orthogonalize buffer length mismatch"
    );
    let n = i32::try_from(work.len()).expect("vector length exceeds CBLAS i32 range");
    let count = i32::try_from(count_usize).expect("basis vector count exceeds CBLAS i32 range");
    if count > 0 {
        for projection in [&mut *coefficients, &mut *correction] {
            unsafe {
                cblas_dgemv(
                    101,
                    111,
                    count,
                    n,
                    1.0,
                    vectors.as_ptr(),
                    n,
                    work.as_ptr(),
                    1,
                    0.0,
                    projection.as_mut_ptr(),
                    1,
                );
                cblas_dgemv(
                    101,
                    112,
                    count,
                    n,
                    -1.0,
                    vectors.as_ptr(),
                    n,
                    projection.as_ptr(),
                    1,
                    1.0,
                    work.as_mut_ptr(),
                    1,
                );
            }
        }
        for (h, &delta) in coefficients[..count as usize]
            .iter_mut()
            .zip(correction.iter())
        {
            *h += delta;
        }
    }
    work.iter().map(|x| x * x).sum::<f64>().sqrt()
}

#[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
fn orthogonalize(
    vectors: &[f64],
    work: &mut [f64],
    coefficients: &mut [f64],
    _correction: &mut [f64],
) -> f64 {
    assert!(!work.is_empty(), "work vector must be non-empty");
    assert_eq!(
        vectors.len() % work.len(),
        0,
        "basis vectors length must be a multiple of work length"
    );
    let count = vectors.len() / work.len();
    assert!(
        coefficients.len() >= count,
        "orthogonalize coefficient buffer length mismatch"
    );
    coefficients.fill(0.0);
    for _ in 0..2 {
        for (vector, coefficient) in vectors.chunks_exact(work.len()).zip(&mut *coefficients) {
            let dot = vector.iter().zip(&*work).map(|(x, y)| x * y).sum::<f64>();
            for (value, &direction) in work.iter_mut().zip(vector) {
                *value -= dot * direction;
            }
            *coefficient += dot;
        }
    }
    work.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn seed_vector(state: &mut u64, values: &mut [f64]) {
    for value in values {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *value = ((*state >> 11) as f64) * (1.0 / (1_u64 << 53) as f64) - 0.5;
    }
}

fn partial_eigenvectors(
    a: &[f64],
    n: usize,
    q: usize,
    steps: usize,
    m_op: usize,
) -> Result<Option<Eigenpairs>, CoreError> {
    const STARTS: usize = 2;
    let capacity = steps + STARTS;
    let retained = q + 4;
    let mut vectors = vec![0.0; n * capacity];
    let mut projected = vec![0.0; steps * steps];
    let mut coupling = vec![0.0; STARTS * steps];
    let mut work = vec![0.0; n];
    let mut coefficients = vec![0.0; capacity];
    let mut correction = vec![0.0; capacity];
    let mut basis = vec![0.0; n * retained];
    let mut product = vec![0.0; n * retained];
    let mut state = 0xa0761d6478bd642f_u64;
    let mut available = 0;
    let mut processed = 0;

    for _ in 0..8 {
        for j in processed..steps {
            while available < STARTS || j == available {
                seed_vector(&mut state, &mut work);
                let length = orthogonalize(
                    &vectors[..available * n],
                    &mut work,
                    &mut coefficients,
                    &mut correction,
                );
                if length <= 1e-12 {
                    return Ok(None);
                }
                for (out, value) in vectors[available * n..(available + 1) * n]
                    .iter_mut()
                    .zip(&work)
                {
                    *out = value / length;
                }
                available += 1;
            }
            multiply_vector(a, &vectors[j * n..(j + 1) * n], &mut work);
            let length = orthogonalize(
                &vectors[..available * n],
                &mut work,
                &mut coefficients,
                &mut correction,
            );
            for (i, &value) in coefficients[..available].iter().enumerate() {
                if i < steps {
                    projected[j * steps + i] = value;
                    projected[i * steps + j] = value;
                } else {
                    coupling[(i - steps) * steps + j] = value;
                }
            }
            if available < capacity && length > 1e-13 * coefficients[j].abs().max(1.0) {
                for (out, value) in vectors[available * n..(available + 1) * n]
                    .iter_mut()
                    .zip(&work)
                {
                    *out = value / length;
                }
                if available >= steps {
                    coupling[(available - steps) * steps + j] = length;
                }
                available += 1;
            }
        }

        let ritz = dense_eigenpairs(&mut projected, steps, retained)?;
        let row_major_coefficients: Vec<_> = (0..steps)
            .flat_map(|i| {
                ritz.vectors
                    .chunks_exact(steps)
                    .map(move |vector| vector[i])
            })
            .collect();
        linalg::multiply(
            &vectors[..n * steps],
            &row_major_coefficients,
            &mut basis,
            n,
            steps,
            retained,
            true,
        );
        let tolerance = eigen_gap_tolerance(ritz.values[0], m_op) / 8.0;
        let residuals_small = ritz.vectors.chunks_exact(steps).take(q + 1).all(|vector| {
            coupling
                .chunks_exact(steps)
                .map(|row| {
                    row.iter()
                        .zip(vector)
                        .map(|(x, y)| x * y)
                        .sum::<f64>()
                        .powi(2)
                })
                .sum::<f64>()
                .sqrt()
                <= tolerance
        });
        let transpose = |j| basis.chunks_exact(retained).map(move |row| row[j]);
        if residuals_small {
            linalg::multiply(a, &basis, &mut product, n, n, retained, false);
            let certified = (0..=q).all(|j| {
                basis
                    .chunks_exact(retained)
                    .zip(product.chunks_exact(retained))
                    .map(|(x, ax)| (ax[j] - ritz.values[j] * x[j]).powi(2))
                    .sum::<f64>()
                    .sqrt()
                    <= tolerance
            });
            let ortho_tol = 64.0 * f64::EPSILON * (q as f64).max(1.0);
            let orthonormal = certified
                && (0..=q).all(|i| {
                    (i..=q).all(|j| {
                        let dot: f64 = basis
                            .chunks_exact(retained)
                            .map(|row| row[i] * row[j])
                            .sum();
                        let expected = if i == j { 1.0 } else { 0.0 };
                        (dot - expected).abs() <= ortho_tol
                    })
                });
            return Ok(
                (orthonormal && !has_tied_values(&ritz.values[..=q], m_op)).then(|| Eigenpairs {
                    values: ritz.values[..=q].to_vec(),
                    vectors: (0..q).flat_map(transpose).collect(),
                }),
            );
        }
        for (out, value) in vectors[..n * retained]
            .iter_mut()
            .zip((0..retained).flat_map(transpose))
        {
            *out = value;
        }
        vectors.copy_within(steps * n..available * n, retained * n);
        available = retained + (available - steps);
        processed = retained;
        projected.fill(0.0);
        for (i, &value) in ritz.values.iter().enumerate() {
            projected[i * steps + i] = value;
        }
        coupling.fill(0.0);
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_solver_checks_interior_and_cutoff_ties() {
        let n = 260;
        let q = 2;
        let steps = (2 * q + 16).max(64);
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            matrix[i * n + i] = 1.0 / (i as f64 + 1.0);
        }
        for (i, &v) in [10.0, 9.0, 8.0].iter().enumerate() {
            matrix[i * n + i] = v;
        }
        assert!(partial_eigenvectors(&matrix, n, q, steps, n)
            .unwrap()
            .is_some());
        assert!(!symmetric_eigenpairs(&matrix, n, q).unwrap().tied);

        // Ties within the retained prefix and across its cutoff force dense fallback.
        for leading in [[10.0, 10.0, 8.0], [10.0, 9.0, 9.0]] {
            for (i, &v) in leading.iter().enumerate() {
                matrix[i * n + i] = v;
            }
            assert!(partial_eigenvectors(&matrix, n, q, steps, n)
                .unwrap()
                .is_none());
            assert!(symmetric_eigenpairs(&matrix, n, q).unwrap().tied);
        }
    }

    #[test]
    fn dense_full_eigenpairs_reconstructs_and_is_orthonormal() {
        let n = 24usize;
        let mut a = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let d = ((i as f64) - (j as f64)).abs() / (n as f64);
                let v = (-2.0 * d).exp();
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        let orig = a.clone();
        let pairs = dense_eigenpairs(&mut a, n, n).unwrap();
        assert_eq!(pairs.values.len(), n);
        assert_eq!(pairs.vectors.len(), n * n);
        for w in pairs.values.windows(2) {
            assert!(w[0] >= w[1] - 1e-14);
        }
        for i in 0..n {
            for j in 0..n {
                let dot: f64 = (0..n)
                    .map(|k| pairs.vectors[i * n + k] * pairs.vectors[j * n + k])
                    .sum();
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-12, "V'V[{i},{j}]={dot}");
            }
        }
        for i in 0..n {
            for j in 0..n {
                let rec: f64 = (0..n)
                    .map(|k| pairs.values[k] * pairs.vectors[k * n + i] * pairs.vectors[k * n + j])
                    .sum();
                assert!(
                    (rec - orig[i * n + j]).abs() < 1e-12,
                    "recon[{i},{j}]={rec} vs {}",
                    orig[i * n + j]
                );
            }
        }
    }

    #[test]
    fn positive_blocks_keeps_ties_straddling_threshold_intact() {
        let m_op = 100usize;
        let lmax = 1.0_f64;
        let tol = 64.0 * f64::EPSILON * (m_op as f64) * lmax;
        // Second eigenvalue is slightly above `tol`, followed by `next_value` slightly below `tol`
        // inside the tie tolerance: the incomplete tie straddling `tol` must not be split.
        let blocks = positive_blocks(
            &[lmax, tol + 5.0 * f64::EPSILON],
            Some(tol - 5.0 * f64::EPSILON),
            m_op,
        );
        assert_eq!(blocks.ends, vec![1]);
        assert!(blocks.tied);
        assert!(blocks.cutoff_tied);
        assert!(!blocks.more_positive);

        // When all retained eigenvalues tie across `next_value`, zero complete blocks exist and `cutoff_tied` stays true.
        let zero_tied = positive_blocks(&[1.0], Some(1.0 - 1e-15), 10);
        assert!(zero_tied.ends.is_empty());
        assert!(zero_tied.cutoff_tied);
        assert!(zero_tied.more_positive);
    }

    #[test]
    fn dense_eigenpairs_validates_dimensions_and_base_cases() {
        let mut empty = [];
        let zero = dense_eigenpairs(&mut empty, 0, 0).unwrap();
        assert!(zero.values.is_empty() && zero.vectors.is_empty());

        let mut single = [3.5];
        let one = dense_eigenpairs(&mut single, 1, 1).unwrap();
        assert_eq!(one.values, vec![3.5]);
        assert_eq!(one.vectors, vec![1.0]);

        let mut small = [1.0, 0.0, 0.0, 1.0];
        assert!(dense_eigenpairs(&mut small, 2, 3).is_err());
        assert!(dense_eigenpairs(&mut small[..3], 2, 1).is_err());
    }
}
