//! Symmetric eigensolvers and the centered SCPC working basis (0.6.0 unified tolerances).

use crate::contract::{BasisKind, BasisMetadata};
use crate::covariance::{self, Kernel};
use crate::distance::UnitDiameterGeometry;
use crate::{checked_len, linalg, CoreError};
use rayon::prelude::*;
use std::borrow::Cow;

#[cfg(all(target_vendor = "apple", not(feature = "portable")))]
use lapack_sys::{dsyevd_, dsyevr_};

/// Threshold above which `scpc`, `spurtest`, `spurhalflife`, and exact `svptest`/`svpscale`
/// switch from dense `n x n` eigensolves to matrix-free tiled block-Krylov partial eigensolves.
pub(crate) const DENSE_EIGEN_LIMIT: usize = 4096;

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
    pub(crate) fn into_prefix(self) -> (Vec<f64>, PositiveBlocks) {
        (
            self.weights,
            PositiveBlocks {
                ends: self.candidates,
                tied: self.tied,
                cutoff_tied: self.cutoff_tied,
                more_positive: self.more_positive,
            },
        )
    }
}

pub(crate) fn rank_metadata(
    kind: BasisKind,
    q_requested: usize,
    q_effective: usize,
    observed_rank: usize,
    more_positive: bool,
    block_ends: &[usize],
) -> BasisMetadata {
    BasisMetadata {
        kind,
        q_requested,
        q_effective,
        positive_rank_lower_bound: observed_rank + usize::from(more_positive),
        total_positive_rank: (!more_positive).then_some(observed_rank),
        all_positive_directions_used: Some(!more_positive && q_effective == observed_rank),
        retained_tie_count: retained_tie_count(block_ends, q_effective),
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
    let covariance = contrast_covariance(distances, n, scale)?;
    let eigen = leading_eigenpairs(Cow::Owned(covariance), dimension, q, n)?;
    let blocks = positive_blocks(&eigen.values, eigen.next_value, n);

    let root_n = (n as f64).sqrt();
    let mut result = crate::zeroed(&[n, q + 1], "SCPC basis")?;
    result.fill(root_n.recip());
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

/// Matrix-free tiled `scpc_basis` using `C_n K(scale) C_n` directly without materializing `n x n`.
pub(crate) fn scpc_basis_tiled(
    geom: &UnitDiameterGeometry<'_>,
    scale: f64,
    q: usize,
) -> Result<ScpcBasis, CoreError> {
    let n = geom.n();
    if q == 0 || q >= n {
        return Err(CoreError::invalid_input(
            "SCPC basis dimensions do not match",
        ));
    }
    if !scale.is_finite() || scale < 0.0 {
        return Err(CoreError::invalid_input(
            "SCPC basis scale must be finite and nonnegative",
        ));
    }
    let kernel = Kernel::scpc_centered(scale);
    let eigen = projected_kernel_eigenpairs(geom, kernel, q, n, |block, k| {
        linalg::center_columns(block, n, k);
        Ok(())
    })?;
    let blocks = positive_blocks(&eigen.values, eigen.next_value, n);
    let mut eigen_rows = eigen.vectors;
    let kept = orthonormalize_centered_rows(&mut eigen_rows, n, q);
    if kept < q {
        return Err(CoreError::numerical_accuracy(
            "tiled SCPC eigenvector orthonormalization lost rank",
        ));
    }
    let root_n = (n as f64).sqrt();
    let mut result = crate::zeroed(&[n, q + 1], "SCPC basis")?;
    let c0 = root_n.recip();
    for (row_idx, row) in result.chunks_exact_mut(q + 1).enumerate() {
        row[0] = c0;
        for col in 0..q {
            row[col + 1] = eigen_rows[col * n + row_idx];
        }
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

/// Center each length-`m` vector stored as a contiguous row in `rows` (`width x m`) and
/// orthonormalize via two-pass Modified Gram–Schmidt.
fn orthonormalize_centered_rows(rows: &mut [f64], m: usize, width: usize) -> usize {
    for c in 0..width {
        let (prevs, rest) = rows.split_at_mut(c * m);
        let col = &mut rest[..m];
        for _ in 0..2 {
            let mean = col.iter().sum::<f64>() / m as f64;
            for v in col.iter_mut() {
                *v -= mean;
            }
            for prev in prevs.chunks_exact(m) {
                let dot: f64 = prev.iter().zip(&*col).map(|(a, b)| a * b).sum();
                for (v, &p) in col.iter_mut().zip(prev) {
                    *v -= dot * p;
                }
            }
        }
        let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            return c;
        }
        let inv = norm.recip();
        for v in col.iter_mut() {
            *v *= inv;
        }
    }
    width
}

/// Center each column and run two-pass Modified Gram–Schmidt on row-major `m x width` matrix.
pub(crate) fn orthonormalize_centered(
    mat: &mut [f64],
    m: usize,
    width: usize,
) -> Result<usize, CoreError> {
    let mut rows = crate::zeroed(&[width, m], "orthonormalized basis rows")?;
    unpack_cols_to_rows(mat, width, m, &mut rows);
    let kept = orthonormalize_centered_rows(&mut rows, m, width);
    for (i, row) in mat.chunks_exact_mut(width).enumerate() {
        for c in 0..kept {
            row[c] = rows[c * m + i];
        }
    }
    Ok(kept)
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

enum KrylovOp<'a> {
    Project(&'a mut [f64], usize),
    Apply(&'a [f64], &'a mut [f64], usize),
}

pub(crate) fn can_solve_tiled(n: usize, q: usize) -> bool {
    block_params(n, q).is_some()
}

/// Matrix-free partial symmetric eigensolve for `P K P` via thick-restart block Krylov.
pub(crate) fn projected_kernel_eigenpairs(
    geom: &UnitDiameterGeometry<'_>,
    kernel: Kernel,
    q: usize,
    m_op: usize,
    mut project: impl FnMut(&mut [f64], usize) -> Result<(), CoreError>,
) -> Result<SymmetricEigen, CoreError> {
    let n = geom.n();
    if n == 0 || q == 0 || q > n {
        return Err(CoreError::invalid_input(
            "symmetric eigenproblem dimensions do not match",
        ));
    }
    let mut scratch = Vec::new();
    let Some(mut pairs) = block_partial_eigenvectors(n, q, m_op, true, |op| match op {
        KrylovOp::Project(block, k) => project(block, k),
        KrylovOp::Apply(rhs, out, k) => {
            scratch.clear();
            scratch.try_reserve(rhs.len()).map_err(|_| {
                CoreError::resource_limit("tiled eigensolver scratch allocation failed")
            })?;
            scratch.extend_from_slice(rhs);
            project(&mut scratch, k)?;
            covariance::multiply_kernel_tiles(
                n,
                kernel,
                &scratch,
                k,
                |i, j, ni, nj, tile| geom.fill_tile_norm(i, j, ni, nj, tile),
                out,
            )?;
            project(out, k)
        }
    })?
    else {
        return Err(CoreError::numerical_accuracy(
            "tiled partial eigensolver failed to certify leading eigenspace",
        ));
    };
    let tied = has_tied_values(&pairs.values, m_op);
    let next_value = (pairs.values.len() > q)
        .then(|| pairs.values.pop())
        .flatten();
    Ok(SymmetricEigen {
        values: pairs.values,
        vectors: pairs.vectors,
        tied,
        next_value,
    })
}

/// Matrix-free partial symmetric eigensolve for `M_X A K_site A^T M_X` via thick-restart block Krylov.
pub(crate) fn clustered_projected_kernel_eigenpairs(
    site_geom: &UnitDiameterGeometry<'_>,
    n_obs: usize,
    cluster_id: &[usize],
    kernel: Kernel,
    q: usize,
    mut project_obs: impl FnMut(&mut [f64], usize) -> Result<(), CoreError>,
) -> Result<SymmetricEigen, CoreError> {
    let m = site_geom.n();
    if m == 0 || n_obs < m || cluster_id.len() != n_obs || q == 0 || q >= m {
        return Err(CoreError::invalid_input(
            "symmetric eigenproblem dimensions do not match",
        ));
    }
    if !can_solve_tiled(n_obs, q) {
        return Err(CoreError::numerical_accuracy(
            "tiled partial eigensolver failed to certify leading eigenspace",
        ));
    }
    let mut obs_scratch = Vec::new();
    let mut site_in = Vec::new();
    let mut site_out = Vec::new();
    let mut max_out_norm = 0.0_f64;
    let Some(mut pairs) = block_partial_eigenvectors(n_obs, q, n_obs, true, |op| match op {
        KrylovOp::Project(block, k) => project_obs(block, k),
        KrylovOp::Apply(rhs, out, k) => {
            obs_scratch.clear();
            obs_scratch.try_reserve(rhs.len()).map_err(|_| {
                CoreError::resource_limit("clustered eigensolver scratch allocation failed")
            })?;
            obs_scratch.extend_from_slice(rhs);
            project_obs(&mut obs_scratch, k)?;
            let mk = checked_len(&[m, k])?;
            site_in.clear();
            site_in.try_reserve(mk).map_err(|_| {
                CoreError::resource_limit("clustered eigensolver site scratch allocation failed")
            })?;
            site_in.resize(mk, 0.0);
            linalg::add_grouped_rows(&obs_scratch, cluster_id, k, &mut site_in);
            site_out.clear();
            site_out.try_reserve(mk).map_err(|_| {
                CoreError::resource_limit("clustered eigensolver site output allocation failed")
            })?;
            site_out.resize(mk, 0.0);
            covariance::multiply_kernel_tiles(
                m,
                kernel,
                &site_in,
                k,
                |i, j, ni, nj, tile| site_geom.fill_tile_norm(i, j, ni, nj, tile),
                &mut site_out,
            )?;
            for (i, &g) in cluster_id.iter().enumerate() {
                out[i * k..(i + 1) * k].copy_from_slice(&site_out[g * k..(g + 1) * k]);
            }
            project_obs(out, k)?;
            for col in 0..k {
                let norm = (0..n_obs)
                    .map(|row| out[row * k + col].powi(2))
                    .sum::<f64>()
                    .sqrt();
                max_out_norm = if norm.is_finite() {
                    max_out_norm.max(norm)
                } else {
                    f64::INFINITY
                };
            }
            Ok(())
        }
    })?
    else {
        if max_out_norm <= tau_floor(n_obs) {
            return Err(CoreError::invalid_input("insufficient positive rank").with_message(
                format!(
                    "SPUR residual spatial subspace has zero rank after partialling out X (requested q={q})."
                ),
            ));
        }
        return Err(CoreError::numerical_accuracy(
            "tiled partial eigensolver failed to certify leading eigenspace",
        ));
    };
    let tied = has_tied_values(&pairs.values, n_obs);
    let next_value = (pairs.values.len() > q)
        .then(|| pairs.values.pop())
        .flatten();
    Ok(SymmetricEigen {
        values: pairs.values,
        vectors: pairs.vectors,
        tied,
        next_value,
    })
}

fn block_params(n: usize, q: usize) -> Option<(usize, usize, usize, usize)> {
    let need = (q + 1).min(n);
    let b = if q >= 32 { 16 } else { 8 }.min(n).max(2);
    let retained = (q + 4).max(need + 2).min(n);
    let steps = (2 * q + 3 * b).max(48).min(n.saturating_sub(b));
    (steps >= retained + b && steps + b <= n).then_some((need, b, retained, steps))
}

fn leading_eigenpairs(
    mut covariance: Cow<'_, [f64]>,
    n: usize,
    q: usize,
    m_op: usize,
) -> Result<SymmetricEigen, CoreError> {
    if let Some((_, _, _, steps)) = block_params(n, q) {
        if n >= 256 && steps < n / 2 {
            let cov = covariance.as_ref();
            if let Some(mut pairs) = block_partial_eigenvectors(n, q, m_op, false, |op| match op {
                KrylovOp::Project(_, _) => Ok(()),
                KrylovOp::Apply(rhs, out, k) => {
                    linalg::multiply(cov, rhs, out, n, n, k, false);
                    Ok(())
                }
            })? {
                let next_value = (pairs.values.len() > q)
                    .then(|| pairs.values.pop())
                    .flatten();
                return Ok(SymmetricEigen {
                    values: pairs.values,
                    vectors: pairs.vectors,
                    tied: false,
                    next_value,
                });
            }
        }
    }
    let mut pairs = dense_eigen(covariance.to_mut(), n, (q + 1).min(n))?;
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

fn contrast_covariance(distances: &[f64], n: usize, scale: f64) -> Result<Vec<f64>, CoreError> {
    // The first n-1 columns of the Householder reflection taking the last
    // coordinate vector to -1/sqrt(n) span the centered subspace.
    let m = n - 1;
    let root_n = (n as f64).sqrt();
    let kernel = Kernel::scpc_centered(scale);
    let mut last_row = vec![0.0; n];
    kernel.fill(&distances[m * n..], &mut last_row);
    let projection = |row_sum: f64, last: f64| (row_sum / root_n + last) / (root_n + 1.0);
    let mut projected = vec![0.0; n];
    let mut covariance = crate::zeroed(&[m, m], "contrast covariance")?;
    let fill_row = |i, (row, result): (&mut [f64], &mut f64)| {
        let start = i * n;
        kernel.fill(&distances[start..start + m], row);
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
    Ok(covariance)
}

pub(crate) struct Eigenpairs {
    pub(crate) values: Vec<f64>,
    pub(crate) vectors: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct PositiveBlocks {
    pub ends: Vec<usize>,
    pub tied: bool,
    pub cutoff_tied: bool,
    pub more_positive: bool,
}

impl PositiveBlocks {
    pub(crate) fn retained_rank(&self) -> usize {
        self.ends.last().copied().unwrap_or(0)
    }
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

/// Diagonalize a square matrix. A full solve takes the buffer for its eigenvectors.
pub(crate) fn dense_eigen(a: &mut Vec<f64>, n: usize, q: usize) -> Result<Eigenpairs, CoreError> {
    if q > n || a.len() != checked_len(&[n, n])? {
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
fn dense_eigenpairs_backend(a: &mut Vec<f64>, n: usize, q: usize) -> Result<Eigenpairs, CoreError> {
    let n_i32 = i32::try_from(n)
        .map_err(|_| CoreError::invalid_input("matrix dimension exceeds LAPACK i32 range"))?;
    let mut values = crate::zeroed(&[n], "eigenvalues")?;
    let alloc_ints = |len: usize, msg: &'static str| -> Result<Vec<i32>, CoreError> {
        let mut buf = Vec::new();
        buf.try_reserve_exact(len)
            .map_err(|_| CoreError::resource_limit(msg))?;
        buf.resize(len, 0);
        Ok(buf)
    };
    let full = q == n;
    let (mut vectors, mut support) = if full {
        (Vec::new(), Vec::new())
    } else {
        let vectors = crate::zeroed(&[q, n], "eigenvectors")?;
        let support_len = q.checked_mul(2).ok_or(CoreError::invalid_input(
            "matrix dimension exceeds LAPACK i32 range",
        ))?;
        let support = alloc_ints(support_len, "eigensolver support allocation failed")?;
        (vectors, support)
    };
    let lower = n_i32 - q as i32 + 1;
    let mut found = 0;
    let mut decompose = |work: &mut [f64], lwork: i32, iwork: &mut [i32], liwork: i32| {
        let mut status = 0;
        // SAFETY: input/output buffers cover `n_i32`; work buffers have length 1 for queries (-1) and checked sizes for solves.
        unsafe {
            if full {
                dsyevd_(
                    c"V".as_ptr(),
                    c"L".as_ptr(),
                    &n_i32,
                    a.as_mut_ptr(),
                    &n_i32,
                    values.as_mut_ptr(),
                    work.as_mut_ptr(),
                    &lwork,
                    iwork.as_mut_ptr(),
                    &liwork,
                    &mut status,
                );
            } else {
                dsyevr_(
                    c"V".as_ptr(),
                    c"I".as_ptr(),
                    c"L".as_ptr(),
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
                    &lwork,
                    iwork.as_mut_ptr(),
                    &liwork,
                    &mut status,
                );
            }
        }
        status
    };
    let mut work_query = [0.0];
    let mut iwork_query = [0];
    if decompose(&mut work_query, -1, &mut iwork_query, -1) != 0 || iwork_query[0] < 1 {
        return Err(CoreError::internal(
            "SCPC basis eigensolver workspace query failed",
        ));
    }
    if !work_query[0].is_finite() || !(1.0..=i32::MAX as f64).contains(&work_query[0]) {
        return Err(CoreError::invalid_input(
            "eigensolver workspace exceeds LAPACK i32 limit",
        ));
    }
    let (min_work, min_iwork) = if full {
        let min_work = n
            .checked_mul(n)
            .and_then(|nn| nn.checked_mul(2))
            .and_then(|w| {
                n.checked_mul(6)
                    .and_then(|s| s.checked_add(1)?.checked_add(w))
            });
        (min_work, n.checked_mul(5).and_then(|s| s.checked_add(3)))
    } else {
        (n.checked_mul(26), n.checked_mul(10))
    };
    let min_work = min_work.ok_or(CoreError::invalid_input(
        "eigensolver workspace exceeds LAPACK i32 limit",
    ))?;
    let min_iwork = min_iwork.ok_or(CoreError::invalid_input(
        "eigensolver integer workspace exceeds LAPACK i32 limit",
    ))?;
    let lwork = (work_query[0].ceil() as usize).max(min_work);
    let liwork = (iwork_query[0] as usize).max(min_iwork);
    let lwork_i32 = i32::try_from(lwork)
        .map_err(|_| CoreError::invalid_input("eigensolver workspace exceeds LAPACK i32 limit"))?;
    let liwork_i32 = i32::try_from(liwork).map_err(|_| {
        CoreError::invalid_input("eigensolver integer workspace exceeds LAPACK i32 limit")
    })?;
    let mut work = crate::zeroed(&[lwork], "eigensolver workspace")?;
    let mut iwork = alloc_ints(liwork, "eigensolver integer workspace allocation failed")?;
    let status = decompose(&mut work, lwork_i32, &mut iwork, liwork_i32);
    if status != 0 || (!full && found as usize != q) {
        return Err(CoreError::internal(
            "SCPC basis eigensolver failed to converge",
        ));
    }
    if full {
        // DSYEVD writes column-major eigenvectors into the input, one contiguous vector each.
        vectors = std::mem::take(a);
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
fn dense_eigenpairs_backend(a: &mut Vec<f64>, n: usize, q: usize) -> Result<Eigenpairs, CoreError> {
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
    let mut vectors = if q == n {
        std::mem::take(a)
    } else {
        Vec::new()
    };
    vectors.clear();
    vectors.reserve_exact(q * n);
    for &idx in &order[..q] {
        vectors.extend_from_slice(u.col_as_slice(idx));
    }
    Ok(Eigenpairs { values, vectors })
}

fn seed_vector(state: &mut u64, values: &mut [f64]) {
    for value in values {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *value = ((*state >> 11) as f64) * (1.0 / (1_u64 << 53) as f64) - 0.5;
    }
}

fn max_tie_cluster_len(values: &[f64], m_op: usize) -> usize {
    if values.is_empty() {
        return 0;
    }
    let lead = values[0];
    let pos_thresh = positive_eigen_threshold(lead, m_op);
    let tol = eigen_gap_tolerance(lead, m_op);
    let mut best = 1usize;
    let mut run = 1usize;
    for pair in values.windows(2) {
        if pair[0] <= pos_thresh {
            break;
        }
        if pair[0] - pair[1] <= tol {
            run += 1;
            best = best.max(run);
        } else {
            run = 1;
        }
    }
    best
}

fn pack_cols_from_rows(rows: &[f64], k: usize, n: usize, cols_out: &mut [f64]) {
    for col in 0..k {
        let src = &rows[col * n..(col + 1) * n];
        for (i, &val) in src.iter().enumerate() {
            cols_out[i * k + col] = val;
        }
    }
}

fn unpack_cols_to_rows(cols: &[f64], k: usize, n: usize, rows_out: &mut [f64]) {
    for col in 0..k {
        let dst = &mut rows_out[col * n..(col + 1) * n];
        for (i, out) in dst.iter_mut().enumerate() {
            *out = cols[i * k + col];
        }
    }
}

struct KrylovOrthoScratch {
    coeff: Vec<f64>,
    coeff_pass: Vec<f64>,
    tmp_nk: Vec<f64>,
    dots: Vec<f64>,
}

/// Two-pass BLAS3 orthogonalization of `w_block` (`n x k` row-major) against `basis` (`avail x n` row-major).
fn orthogonalize_against_basis(
    basis: &[f64],
    avail: usize,
    n: usize,
    k: usize,
    w_block: &mut [f64],
    scratch: &mut KrylovOrthoScratch,
) {
    if avail == 0 || k == 0 {
        return;
    }
    scratch.coeff[..avail * k].fill(0.0);
    for _ in 0..2 {
        linalg::multiply(
            &basis[..avail * n],
            &w_block[..n * k],
            &mut scratch.coeff_pass[..avail * k],
            avail,
            n,
            k,
            false,
        );
        for (acc, &delta) in scratch.coeff[..avail * k]
            .iter_mut()
            .zip(&scratch.coeff_pass[..avail * k])
        {
            *acc += delta;
        }
        linalg::multiply(
            &basis[..avail * n],
            &scratch.coeff_pass[..avail * k],
            &mut scratch.tmp_nk[..n * k],
            n,
            avail,
            k,
            true,
        );
        for (w, &t) in w_block[..n * k].iter_mut().zip(&scratch.tmp_nk[..n * k]) {
            *w -= t;
        }
    }
}

/// Two-pass MGS orthonormalization of `w_cols` (`k x n` row-major) appended after `vectors[0..avail]`.
fn mgs_append_rows(
    w_cols: &mut [f64],
    dims: (usize, usize),
    vectors: &mut [f64],
    avail_and_cap: (usize, usize),
    col_scales: Option<&[f64]>,
    dots_scratch: &mut [f64],
    mut record: impl FnMut(usize, usize, f64),
) -> usize {
    let (k, n) = dims;
    let (avail, capacity) = avail_and_cap;
    let mut accepted = 0usize;
    for col in 0..k {
        let work = &mut w_cols[col * n..(col + 1) * n];
        dots_scratch[..accepted].fill(0.0);
        for _ in 0..2 {
            for prev in 0..accepted {
                let dir = &vectors[(avail + prev) * n..(avail + prev + 1) * n];
                let dot: f64 = dir.iter().zip(&*work).map(|(x, y)| x * y).sum();
                for (w, &d) in work.iter_mut().zip(dir) {
                    *w -= dot * d;
                }
                dots_scratch[prev] += dot;
            }
        }
        for (prev, &dot) in dots_scratch[..accepted].iter().enumerate() {
            record(avail + prev, col, dot);
        }
        let nrm = work.iter().map(|v| v * v).sum::<f64>().sqrt();
        let scale = col_scales.map_or(1.0, |s| s[col].max(f64::MIN_POSITIVE));
        if nrm.is_finite() && nrm > 1e-11 * scale && avail + accepted < capacity {
            let total = avail + accepted;
            let inv = nrm.recip();
            for v in work.iter_mut() {
                *v *= inv;
            }
            // Parlett-Kahan re-orthogonalization after normalization when cancellation occurs
            // keeps `||V^T V - I||` at machine epsilon and drops pure-roundoff vectors.
            let mut nrm2 = 1.0_f64;
            if nrm < 0.5 * scale {
                for r in 0..total {
                    let dir = &vectors[r * n..(r + 1) * n];
                    let dot: f64 = dir.iter().zip(&*work).map(|(x, y)| x * y).sum();
                    for (w, &d) in work.iter_mut().zip(dir) {
                        *w -= dot * d;
                    }
                    record(r, col, dot * nrm);
                }
                nrm2 = work.iter().map(|v| v * v).sum::<f64>().sqrt();
            }
            if nrm2.is_finite() && nrm2 > 0.5 {
                let dst = &mut vectors[total * n..(total + 1) * n];
                let inv2 = nrm2.recip();
                for (out, &v) in dst.iter_mut().zip(&*work) {
                    *out = v * inv2;
                }
                record(total, col, nrm * nrm2);
                accepted += 1;
            }
        }
    }
    accepted
}

fn block_partial_eigenvectors(
    n: usize,
    q: usize,
    m_op: usize,
    allow_interior_ties: bool,
    mut op: impl FnMut(KrylovOp<'_>) -> Result<(), CoreError>,
) -> Result<Option<Eigenpairs>, CoreError> {
    const MAX_RESTARTS: usize = 12;
    let Some((need, b, retained, steps)) = block_params(n, q) else {
        return Ok(None);
    };
    let capacity = steps + b;
    let mut vectors = crate::zeroed(&[capacity, n], "block partial eigensolver vectors")?;
    let mut projected = crate::zeroed(&[steps, steps], "block partial eigensolver projected")?;
    let mut coupling = crate::zeroed(&[b, steps], "block partial eigensolver coupling")?;
    let mut x_block = crate::zeroed(&[n, b], "block partial eigensolver x_block")?;
    let mut w_block = crate::zeroed(&[n, b], "block partial eigensolver w_block")?;
    let mut w_cols = crate::zeroed(&[b, n], "block partial eigensolver w_cols")?;
    let mut scratch = KrylovOrthoScratch {
        coeff: crate::zeroed(&[capacity, b], "block partial eigensolver coeff")?,
        coeff_pass: crate::zeroed(&[capacity, b], "block partial eigensolver coeff_pass")?,
        tmp_nk: crate::zeroed(&[n, b], "block partial eigensolver tmp")?,
        dots: vec![0.0_f64; b],
    };
    let mut col_scales = vec![0.0_f64; b];
    let mut ritz_basis = crate::zeroed(&[retained, n], "block partial eigensolver ritz")?;
    let mut u_block = crate::zeroed(&[n, need], "block partial eigensolver u_block")?;
    let mut au_block = crate::zeroed(&[n, need], "block partial eigensolver au_block")?;
    let mut gram = crate::zeroed(&[need, need], "block partial eigensolver gram")?;
    let mut h_sub = crate::zeroed(&[steps, steps], "block partial eigensolver h_sub")?;

    let mut state = 0xa0761d6478bd642f_u64;
    let mut avail = 0usize;
    let mut processed = 0usize;
    let mut max_apply_norm = 0.0_f64;

    let mut add_seeded = |count: usize,
                          avail: &mut usize,
                          vectors: &mut [f64],
                          x_block: &mut [f64],
                          w_cols: &mut [f64],
                          scratch: &mut KrylovOrthoScratch,
                          op: &mut dyn FnMut(KrylovOp<'_>) -> Result<(), CoreError>|
     -> Result<usize, CoreError> {
        if count == 0 {
            return Ok(0);
        }
        seed_vector(&mut state, &mut x_block[..n * count]);
        op(KrylovOp::Project(&mut x_block[..n * count], count))?;
        orthogonalize_against_basis(vectors, *avail, n, count, x_block, scratch);
        unpack_cols_to_rows(&x_block[..n * count], count, n, w_cols);
        let added = mgs_append_rows(
            w_cols,
            (count, n),
            vectors,
            (*avail, capacity),
            None,
            &mut scratch.dots,
            |_, _, _| {},
        );
        *avail += added;
        Ok(added)
    };

    add_seeded(
        b.min(steps),
        &mut avail,
        &mut vectors,
        &mut x_block,
        &mut w_cols,
        &mut scratch,
        &mut op,
    )?;
    if avail == 0 {
        return Ok(None);
    }

    for _ in 0..MAX_RESTARTS {
        while processed < steps {
            let mut k = (steps - processed).min(avail - processed);
            if k == 0 {
                let want = (steps - processed).min(b);
                let added = add_seeded(
                    want,
                    &mut avail,
                    &mut vectors,
                    &mut x_block,
                    &mut w_cols,
                    &mut scratch,
                    &mut op,
                )?;
                if added == 0 {
                    break;
                }
                k = (steps - processed).min(avail - processed);
            }
            pack_cols_from_rows(
                &vectors[processed * n..(processed + k) * n],
                k,
                n,
                &mut x_block,
            );
            op(KrylovOp::Apply(&x_block[..n * k], &mut w_block[..n * k], k))?;
            for (col, scale) in col_scales[..k].iter_mut().enumerate() {
                let pre_norm = (0..n)
                    .map(|row| w_block[row * k + col].powi(2))
                    .sum::<f64>()
                    .sqrt();
                max_apply_norm = max_apply_norm.max(pre_norm);
                *scale = max_apply_norm.max(f64::MIN_POSITIVE);
            }

            orthogonalize_against_basis(&vectors, avail, n, k, &mut w_block, &mut scratch);
            for col in 0..k {
                let j = processed + col;
                for i in 0..avail {
                    let val = scratch.coeff[i * k + col];
                    if i < steps {
                        projected[i * steps + j] = val;
                    } else {
                        coupling[(i - steps) * steps + j] = val;
                    }
                }
            }
            unpack_cols_to_rows(&w_block[..n * k], k, n, &mut w_cols);
            let accepted = mgs_append_rows(
                &mut w_cols,
                (k, n),
                &mut vectors,
                (avail, capacity),
                Some(&col_scales[..k]),
                &mut scratch.dots,
                |row, col, val| {
                    let j = processed + col;
                    if row < steps {
                        projected[row * steps + j] += val;
                    } else {
                        coupling[(row - steps) * steps + j] += val;
                    }
                },
            );
            avail += accepted;
            processed += k;
        }

        let active_steps = processed;
        let tail = avail - active_steps;
        let exhaustive_exact = active_steps == q && tail == 0 && q < n;
        if active_steps < q || (active_steps < need && !exhaustive_exact) {
            return Ok(None);
        }
        let cert_n = if exhaustive_exact { q } else { need };

        h_sub.resize(active_steps * active_steps, 0.0);
        for i in 0..active_steps {
            for j in 0..=i {
                let v = 0.5 * (projected[i * steps + j] + projected[j * steps + i]);
                h_sub[i * active_steps + j] = v;
                h_sub[j * active_steps + i] = v;
            }
        }
        let keep = retained.min(active_steps);
        let mut ritz = dense_eigen(&mut h_sub, active_steps, keep)?;
        linalg::multiply(
            &ritz.vectors[..keep * active_steps],
            &vectors[..active_steps * n],
            &mut ritz_basis[..keep * n],
            keep,
            active_steps,
            n,
            false,
        );

        let op_scale = ritz.values[0].abs().max(max_apply_norm);
        let rel_tol = (1e-11 * op_scale).max(64.0 * f64::EPSILON * (n as f64).sqrt() * op_scale);
        let tolerance = (eigen_gap_tolerance(ritz.values[0], m_op) / 8.0).min(rel_tol);
        let residuals_small = ritz
            .vectors
            .chunks_exact(active_steps)
            .take(cert_n)
            .all(|vector| {
                (0..tail)
                    .map(|t| {
                        coupling[t * steps..t * steps + active_steps]
                            .iter()
                            .zip(vector)
                            .map(|(x, y)| x * y)
                            .sum::<f64>()
                            .powi(2)
                    })
                    .sum::<f64>()
                    .sqrt()
                    <= tolerance
            });

        if residuals_small {
            pack_cols_from_rows(&ritz_basis[..cert_n * n], cert_n, n, &mut u_block);
            op(KrylovOp::Apply(
                &u_block[..n * cert_n],
                &mut au_block[..n * cert_n],
                cert_n,
            ))?;
            let certified = (0..cert_n).all(|j| {
                let lambda = ritz.values[j];
                (0..n)
                    .map(|row| {
                        (au_block[row * cert_n + j] - lambda * u_block[row * cert_n + j]).powi(2)
                    })
                    .sum::<f64>()
                    .sqrt()
                    <= tolerance
            });
            if certified {
                linalg::multiply(
                    &ritz_basis[..cert_n * n],
                    &u_block[..n * cert_n],
                    &mut gram[..cert_n * cert_n],
                    cert_n,
                    n,
                    cert_n,
                    false,
                );
                let ortho_tol = 64.0 * f64::EPSILON * (q as f64).max(1.0);
                let orthonormal = (0..cert_n).all(|i| {
                    (i..cert_n).all(|j| {
                        let expected = if i == j { 1.0 } else { 0.0 };
                        (gram[i * cert_n + j] - expected).abs() <= ortho_tol
                    })
                });
                if !orthonormal {
                    return Ok(None);
                }
                ritz.values.truncate(cert_n);
                if exhaustive_exact && cert_n < need {
                    ritz.values.push(0.0);
                }
                let ties_ok = if allow_interior_ties {
                    max_tie_cluster_len(&ritz.values, m_op) < b
                } else {
                    !has_tied_values(&ritz.values, m_op)
                };
                if ties_ok {
                    ritz_basis.truncate(q * n);
                    return Ok(Some(Eigenpairs {
                        values: ritz.values,
                        vectors: ritz_basis,
                    }));
                }
                return Ok(None);
            }
        }

        vectors[..keep * n].copy_from_slice(&ritz_basis[..keep * n]);
        if tail > 0 {
            vectors.copy_within(active_steps * n..avail * n, keep * n);
        }
        projected.fill(0.0);
        for (i, &value) in ritz.values.iter().enumerate() {
            projected[i * steps + i] = value;
        }
        for t in 0..tail {
            let coup_row = &coupling[t * steps..t * steps + active_steps];
            for i in 0..keep {
                let ritz_row = &ritz.vectors[i * active_steps..(i + 1) * active_steps];
                let beta: f64 = coup_row.iter().zip(ritz_row).map(|(c, r)| c * r).sum();
                projected[(keep + t) * steps + i] = beta;
                projected[i * steps + (keep + t)] = beta;
            }
        }
        coupling.fill(0.0);
        processed = keep;
        avail = keep + tail;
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
        let mut matrix = vec![0.0; n * n];
        for i in 0..n {
            matrix[i * n + i] = 1.0 / (i as f64 + 1.0);
        }
        for (i, &v) in [10.0, 9.0, 8.0].iter().enumerate() {
            matrix[i * n + i] = v;
        }
        let run_dense_block = |m: &[f64]| {
            block_partial_eigenvectors(n, q, n, false, |op| match op {
                KrylovOp::Project(_, _) => Ok(()),
                KrylovOp::Apply(rhs, out, k) => {
                    linalg::multiply(m, rhs, out, n, n, k, false);
                    Ok(())
                }
            })
            .unwrap()
        };
        assert!(run_dense_block(&matrix).is_some());
        assert!(!symmetric_eigenpairs(&matrix, n, q).unwrap().tied);

        // Ties within the retained prefix and across its cutoff force dense fallback.
        for leading in [[10.0, 10.0, 8.0], [10.0, 9.0, 9.0]] {
            for (i, &v) in leading.iter().enumerate() {
                matrix[i * n + i] = v;
            }
            assert!(run_dense_block(&matrix).is_none());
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
        let pairs = dense_eigen(&mut a, n, n).unwrap();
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
        let mut empty = vec![];
        let zero = dense_eigen(&mut empty, 0, 0).unwrap();
        assert!(zero.values.is_empty() && zero.vectors.is_empty());

        let mut single = vec![3.5];
        let one = dense_eigen(&mut single, 1, 1).unwrap();
        assert_eq!(one.values, vec![3.5]);
        assert_eq!(one.vectors, vec![1.0]);

        let mut small = vec![1.0, 0.0, 0.0, 1.0];
        assert!(dense_eigen(&mut small, 2, 3).is_err());
        small.truncate(3);
        assert!(dense_eigen(&mut small, 2, 1).is_err());
    }

    fn projector_frob_diff(vecs_a: &[f64], vecs_b: &[f64], q: usize, n: usize) -> f64 {
        let mut a_cols = vec![0.0; n * q];
        let mut b_cols = vec![0.0; n * q];
        pack_cols_from_rows(vecs_a, q, n, &mut a_cols);
        pack_cols_from_rows(vecs_b, q, n, &mut b_cols);
        let mut pa = vec![0.0; n * n];
        let mut pb = vec![0.0; n * n];
        linalg::multiply(&a_cols, vecs_a, &mut pa, n, q, n, false);
        linalg::multiply(&b_cols, vecs_b, &mut pb, n, q, n, false);
        pa.iter()
            .zip(&pb)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn tiled_partial_solver_matches_dense_lbm_and_scpc() {
        use crate::distance::Metric;
        use crate::threads::run_with_threads;
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha20Rng;

        let n = 300usize;
        let q = 15usize;
        let mut rng = ChaCha20Rng::seed_from_u64(4242);
        let coords: Vec<f64> = (0..n * 2).map(|_| rng.gen_range(-5.0..5.0)).collect();
        let geom = UnitDiameterGeometry::new(&coords, n, 2, Metric::Euclidean, true).unwrap();

        // 1. Centered LBM: tiled vs dense and thread-count invariance.
        let mut sig_bm = geom.dense_brownian().unwrap();
        crate::spur_op::double_demean(&mut sig_bm, n);
        let dense_lbm = symmetric_eigenpairs_with_op_size(&sig_bm, n, q, n).unwrap();

        let run_lbm_tiled = |threads| {
            run_with_threads(Some(threads), || {
                projected_kernel_eigenpairs(&geom, Kernel::Brownian, q, n, |blk, k| {
                    linalg::center_columns(blk, n, k);
                    Ok(())
                })
            })
            .unwrap()
            .unwrap()
        };
        let tiled_1 = run_lbm_tiled(1);
        let tiled_4 = run_lbm_tiled(4);
        assert_eq!(tiled_1.values, tiled_4.values);
        assert_eq!(tiled_1.vectors, tiled_4.vectors);
        for (a, b) in dense_lbm.values.iter().zip(&tiled_1.values) {
            assert!((a - b).abs() < 1e-11, "LBM eval mismatch: {a} vs {b}");
        }
        let frob = projector_frob_diff(&dense_lbm.vectors, &tiled_1.vectors, q, n);
        assert!(frob < 1e-10, "LBM projector frob diff={frob}");

        // 2. SCPC tiled vs dense for both Exponential (c0 = 2.0) and CenteredSmallDecay (c0 = 1e-4).
        let dmat = geom.dense_norm_matrix().unwrap();
        for c0 in [2.0_f64, 1e-4_f64] {
            let dense_scpc = scpc_basis(&dmat, n, c0, q).unwrap();
            let tiled_scpc_1 = run_with_threads(Some(1), || scpc_basis_tiled(&geom, c0, q))
                .unwrap()
                .unwrap();
            let tiled_scpc_4 = run_with_threads(Some(4), || scpc_basis_tiled(&geom, c0, q))
                .unwrap()
                .unwrap();
            assert_eq!(tiled_scpc_1.eigenvalues, tiled_scpc_4.eigenvalues);
            assert_eq!(tiled_scpc_1.weights, tiled_scpc_4.weights);
            for (a, b) in dense_scpc.eigenvalues.iter().zip(&tiled_scpc_1.eigenvalues) {
                assert!(
                    (a - b).abs() < 1e-11,
                    "SCPC(c0={c0}) eval mismatch: {a} vs {b}"
                );
            }
            let extract_dirs = |weights: &[f64]| -> Vec<f64> {
                (1..=q)
                    .flat_map(|col| weights.chunks_exact(q + 1).map(move |row| row[col]))
                    .collect()
            };
            let scpc_frob = projector_frob_diff(
                &extract_dirs(&dense_scpc.weights),
                &extract_dirs(&tiled_scpc_1.weights),
                q,
                n,
            );
            assert!(scpc_frob < 1e-8, "SCPC(c0={c0}) projector diff={scpc_frob}");
        }
    }

    #[test]
    fn tiled_partial_solver_resolves_regular_grid_ties() {
        use crate::distance::Metric;

        let side = 18usize;
        let n = side * side;
        let mut coords = Vec::with_capacity(n * 2);
        for i in 0..side {
            for j in 0..side {
                coords.push(i as f64);
                coords.push(j as f64);
            }
        }
        let geom = UnitDiameterGeometry::new(&coords, n, 2, Metric::Euclidean, true).unwrap();
        let mut sig_bm = geom.dense_brownian().unwrap();
        crate::spur_op::double_demean(&mut sig_bm, n);
        // Pick a complete-block q on the symmetric square grid.
        let full = dense_eigen(&mut sig_bm.clone(), n, 20).unwrap();
        let blocks = positive_blocks(&full.values[..19], Some(full.values[19]), n);
        let q = *blocks
            .ends
            .iter()
            .find(|&&e| (8..=16).contains(&e))
            .expect("expected complete block boundary in [8, 16] on 18x18 grid");
        let dense_lbm = symmetric_eigenpairs_with_op_size(&sig_bm, n, q, n).unwrap();
        assert!(
            dense_lbm.tied,
            "18x18 regular grid should have leading eigenvalue ties"
        );

        let tiled = projected_kernel_eigenpairs(&geom, Kernel::Brownian, q, n, |blk, k| {
            linalg::center_columns(blk, n, k);
            Ok(())
        })
        .unwrap();
        assert!(tiled.tied);
        for (a, b) in dense_lbm.values.iter().zip(&tiled.values) {
            assert!((a - b).abs() < 1e-11, "grid eval mismatch: {a} vs {b}");
        }
        let frob = projector_frob_diff(&dense_lbm.vectors, &tiled.vectors, q, n);
        assert!(frob < 1e-10, "grid projector diff={frob}");
    }

    #[test]
    fn tiled_partial_solver_allows_tied_zero_nullspace() {
        use crate::distance::Metric;

        // 10 distinct locations repeated 30 times => rank 9, 290 exact zero eigenvalues.
        let n = 300usize;
        let q = 20usize;
        let mut coords = Vec::with_capacity(n * 2);
        for i in 0..n {
            let loc = i % 10;
            coords.push((loc as f64) * 1.1);
            coords.push(((loc * 3) % 10) as f64 * 0.7);
        }
        let geom = UnitDiameterGeometry::new(&coords, n, 2, Metric::Euclidean, true).unwrap();
        let basis = scpc_basis_tiled(&geom, 1e-6, q).unwrap();
        assert_eq!(basis.candidates.last().copied(), Some(9));
        let dmat = geom.dense_norm_matrix().unwrap();
        let dense = scpc_basis(&dmat, n, 1e-6, q).unwrap();
        assert_eq!(basis.candidates, dense.candidates);
    }

    #[test]
    fn tiled_partial_solver_handles_near_full_q_and_tiny_scale() {
        use crate::distance::Metric;
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha20Rng;

        // 1. block_params never allows `keep + tail >= steps` (even for q near n).
        for n in [100usize, 300, 5000] {
            for q in [
                1usize,
                10,
                n.saturating_sub(36),
                n.saturating_sub(18),
                n - 1,
            ] {
                if let Some((need, b, retained, steps)) = block_params(n, q) {
                    assert!(steps >= retained + b && steps + b <= n && need <= q + 1);
                }
            }
        }

        // 2. Tiny SCPC decay c0 = 1e-7 keeps dense parity despite small operator norm.
        let n = 300usize;
        let q = 8usize;
        let mut rng = ChaCha20Rng::seed_from_u64(8080);
        let coords: Vec<f64> = (0..n * 2).map(|_| rng.gen_range(-2.0..2.0)).collect();
        let geom = UnitDiameterGeometry::new(&coords, n, 2, Metric::Euclidean, true).unwrap();
        let dmat = geom.dense_norm_matrix().unwrap();
        let dense = scpc_basis(&dmat, n, 1e-7, q).unwrap();
        let tiled = scpc_basis_tiled(&geom, 1e-7, q).unwrap();
        for (a, b) in dense.eigenvalues.iter().zip(&tiled.eigenvalues) {
            assert!((a - b).abs() <= 1e-10 * a.abs(), "tiny c0 eval: {a} vs {b}");
        }
        let extract_dirs = |weights: &[f64]| -> Vec<f64> {
            (1..=q)
                .flat_map(|col| weights.chunks_exact(q + 1).map(move |row| row[col]))
                .collect()
        };
        let frob = projector_frob_diff(
            &extract_dirs(&dense.weights),
            &extract_dirs(&tiled.weights),
            q,
            n,
        );
        assert!(frob < 1e-8, "tiny c0 projector diff={frob}");
    }
}
