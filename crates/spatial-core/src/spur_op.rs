//! Whole-operation 0.6.0 SPUR diagnostics, half-life confidence sets, and spatial transforms.

use crate::basis::{self, positive_eigen_threshold};
use crate::contract::{
    reject_mc_exact, spur_rank_cutoff_index, AdvisoryFlags, BasisKind, BasisMetadata,
    CalibrationStatus, DecayMeshSummary, DistanceUnits, DrawProvenance, RateUnits, TuningStatus,
};
use crate::covariance::{self, Kernel};
use crate::distance::{Metric, UnitDiameterGeometry};
use crate::linalg::{center_columns, column_means};
use crate::mesh::DecayMesh;
use crate::rng::{
    draw_standard_normal_matrix, validate_and_normalize_draws, RngStream, MIN_TUNING_DRAWS,
};
use crate::threads::{collect_mapped, run_with_threads, use_parallel};
use crate::{checked_len, linalg, CoreError};

pub mod halflife;
mod lbmgls_iter;
pub mod transform;

pub use halflife::{
    run_spur_halflife, run_spur_halflife_point, HalfLifeBracket, HalfLifeComponent,
    HalfLifeEndpointState, HalfLifeTraceEntry, HalfLifeTraceStage, PreparedHalfLife,
    SpurHalfLifeOutput, SpurHalfLifePointOutput, SpurHalfLifePointRequest, SpurHalfLifeRequest,
};
use transform::apply_lbmgls_eigen_with_rank;
pub use transform::{
    run_spur_transform, run_spur_transform_detailed, SpurTransformKind, SpurTransformOutput,
    SpurTransformRequest,
};

const TILE_COLS: usize = 1024;
const SIZE_DENOMINATORS: [usize; 3] = [100, 20, 10];
const RHO_I0_MAX: f64 = 0.03;
const RHO_I0_REF: f64 = 0.001;
const TUNING_MAX_INTERIOR_CANDIDATES: usize = 20;
const TUNING_POWER_TOL: f64 = 0.01;
const TUNING_LOW_POWER_WARN: f64 = 0.45;
const SHAPE_FROB_TOL: f64 = 1e-12;

impl<'a> UnitDiameterGeometry<'a> {
    fn for_spur(coords: &'a [f64], n: usize, d: usize, metric: Metric) -> Result<Self, CoreError> {
        if n < 2 {
            return Err(CoreError::invalid_input(
                "SPUR requires at least two observations",
            ));
        }
        Self::new(coords, n, d, metric, true)
    }

    fn site_summary(&self) -> String {
        format!(
            "{} distinct locations, co-located-pair fraction {:.6}.",
            self.distinct_locations(),
            self.colocation_fraction
        )
    }

    fn sigma_lbm_dm(&self) -> Result<Vec<f64>, CoreError> {
        let mut matrix = self.dense_brownian()?;
        double_demean(&mut matrix, self.n());
        Ok(matrix)
    }

    fn projected_kernels(
        &self,
        kernels: &[Kernel],
        mr: &[f64],
        q: usize,
    ) -> Result<Vec<f64>, CoreError> {
        if kernels.is_empty() {
            return Ok(Vec::new());
        }
        covariance::project_kernels(self.n(), &[mr], q, kernels, |i, j, ni, nj, tile| {
            self.fill_tile_norm(i, j, ni, nj, tile);
        })
    }

    fn independence_limit(&self, mr: &[f64], q: usize) -> Result<Vec<f64>, CoreError> {
        covariance::independence_limit(self.locations(), mr, q)
    }

    fn projected_omega_from_mr(
        &self,
        scale: f64,
        mr: &[f64],
        q: usize,
    ) -> Result<Vec<f64>, CoreError> {
        if scale == f64::INFINITY {
            return self.independence_limit(mr, q);
        }
        self.projected_omega_grid(&[scale], mr, q)
    }

    fn projected_omega_grid(
        &self,
        scales: &[f64],
        mr: &[f64],
        q: usize,
    ) -> Result<Vec<f64>, CoreError> {
        let kernels = scales
            .iter()
            .map(|&scale| {
                if scale == 0.0 {
                    Kernel::Brownian
                } else if scale < 0.01 {
                    Kernel::ProjectedSmallDecay(scale)
                } else {
                    Kernel::Exponential(scale)
                }
            })
            .collect::<Vec<_>>();
        self.projected_kernels(&kernels, mr, q)
    }

    fn residual_sigma_bm(&self, qx: &[f64], k_x: usize) -> Result<Vec<f64>, CoreError> {
        let n = self.n();
        let mut sig = self.dense_brownian()?;
        let mut qt_sig = vec![0.0_f64; k_x * n];
        linalg::multiply(qx, &sig, &mut qt_sig, k_x, n, n, true);
        let mut qt_sig_q = vec![0.0_f64; k_x * k_x];
        linalg::multiply(&qt_sig, qx, &mut qt_sig_q, k_x, n, k_x, false);

        let mut adj = vec![0.0_f64; k_x * n];
        let mut qx_t = vec![0.0_f64; k_x * n];
        for i in 0..n {
            for l in 0..k_x {
                qx_t[l * n + i] = qx[i * k_x + l];
            }
        }
        linalg::multiply(&qt_sig_q, &qx_t, &mut adj, k_x, k_x, n, false);

        for i in 0..n {
            for j in 0..=i {
                let mut sub = 0.0_f64;
                for l in 0..k_x {
                    sub += qx[i * k_x + l] * qt_sig[l * n + j]
                        + qx[j * k_x + l] * (qt_sig[l * n + i] - adj[l * n + i]);
                }
                let val = sig[i * n + j] - sub;
                sig[i * n + j] = val;
                sig[j * n + i] = val;
            }
        }
        Ok(sig)
    }
}

/// Draw source specification for 0.6.0 canonical SPUR operations.
#[derive(Clone, Copy, Debug)]
pub enum SpurDraws<'a> {
    Seeded {
        seed: u32,
        b_inf: usize,
        b_tune: usize,
    },
    SuppliedCombined {
        emat: &'a [f64],
        nrep: usize,
    },
    SuppliedSeparate {
        emat_inf: &'a [f64],
        b_inf: usize,
        emat_tune: &'a [f64],
        b_tune: usize,
    },
}

/// Canonical 0.6.0 SPUR diagnostic request supporting separate inference/tuning counts,
/// optional site clustering (`cluster_id`), and core-owned RNG.
///
/// When `cluster_id` is `Some(ids)` (length `n`), `coords` holds the `n_sites x d`
/// distinct site coordinates (`n_sites = coords.len() / d <= n`), while `y` and `x_in`
/// remain observation-indexed (`n` rows).
#[derive(Clone, Copy, Debug)]
pub struct SpurRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub y: &'a [f64],
    pub n_y: usize,
    pub x_in: Option<&'a [f64]>,
    pub k_x: usize,
    pub cluster_id: Option<&'a [usize]>,
    pub draws: SpurDraws<'a>,
    pub q: usize,
    pub nthreads: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct SpurI0Output {
    pub lr: Vec<f64>,
    pub pvalue: Vec<f64>,
    pub cvalue: Vec<f64>,
    pub ha_param: f64,
    pub best_tuning_power: Option<f64>,
    pub all_directions: bool,
    pub pvalue_mat: Vec<f64>,
    pub cvalue_mat: Vec<f64>,
    pub rho_grid: Vec<f64>,
    pub tied: bool,
    // ---- 0.6.0 canonical result & reproducibility fields ----
    pub mesh_rates_norm: Vec<f64>,
    pub mesh_rates_phys: Vec<f64>,
    pub mesh_is_exact_limit: Vec<bool>,
    pub mesh_exceedances: Option<Vec<usize>>,
    pub max_exceedance_count: Option<Vec<usize>>,
    pub reject_10: Vec<bool>,
    pub reject_05: Vec<bool>,
    pub reject_01: Vec<bool>,
    pub worst_mesh_index: Vec<usize>,
    pub alternative_strength: f64,
    pub reference_c_star_norm: f64,
    pub reference_c_star_phys: f64,
    pub reference_is_exact_limit: bool,
    pub calibration_status: CalibrationStatus,
    pub tuning_status: TuningStatus,
    pub tuning_candidates_evaluated: usize,
    pub tuning_evaluations: Vec<(f64, f64)>,
    pub basis_metadata: BasisMetadata,
    pub draw_provenance: DrawProvenance,
    pub mesh_summary: DecayMeshSummary,
    pub advisory_flags: AdvisoryFlags,
}

#[derive(Clone, Debug)]
pub struct SpurI1Output {
    pub lr: Vec<f64>,
    pub pvalue: Vec<f64>,
    pub cvalue: Vec<f64>,
    pub ha_param: f64,
    pub best_tuning_power: Option<f64>,
    pub all_directions: bool,
    pub tied: bool,
    // ---- 0.6.0 canonical result & reproducibility fields ----
    pub exceedance_count: Option<Vec<usize>>,
    pub reject_10: Vec<bool>,
    pub reject_05: Vec<bool>,
    pub reject_01: Vec<bool>,
    pub alternative_strength: f64,
    pub c_ref_norm: f64,
    pub c_ref_phys: f64,
    pub c_a_norm: f64,
    pub c_a_phys: f64,
    pub achieved_avc: Option<f64>,
    pub alternative_is_exact_limit: bool,
    pub calibration_status: CalibrationStatus,
    pub tuning_status: TuningStatus,
    pub tuning_candidates_evaluated: usize,
    pub tuning_evaluations: Vec<(f64, f64)>,
    pub basis_metadata: BasisMetadata,
    pub draw_provenance: DrawProvenance,
    pub diameter: f64,
    pub distance_units: DistanceUnits,
    pub rate_units: RateUnits,
    pub advisory_flags: AdvisoryFlags,
}

/// Canonical 0.6.0 combined pipeline request supporting core-owned RNG and separate tuning draws.
#[derive(Clone, Copy, Debug)]
pub struct SpurPipelineRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub y: &'a [f64],
    pub x_in: &'a [f64],
    pub k_x: usize,
    pub draws: SpurDraws<'a>,
    pub q: usize,
    pub transform_vars: &'a [f64],
    pub n_transform_vars: usize,
    pub nthreads: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct SpurPipelineOutput {
    pub i0: SpurI0Output,
    pub i1: SpurI1Output,
    pub i0resid: SpurI0Output,
    pub i1resid: SpurI1Output,
    pub transformed_vars: Vec<f64>,
    pub whitening_rank: usize,
}

pub(crate) fn double_demean(mat: &mut [f64], n: usize) {
    let col_means = column_means(mat, n, n);
    for row in mat.chunks_exact_mut(n) {
        let mut row_sum = 0.0_f64;
        for (value, mean) in row.iter_mut().zip(&col_means) {
            *value -= mean;
            row_sum += *value;
        }
        let row_mean = row_sum / n as f64;
        for v in row.iter_mut() {
            *v -= row_mean;
        }
    }
    linalg::symmetrize(mat, n, |a, b| 0.5 * (a + b));
}

fn residual_project_matrix(src: &[f64], qx: &[f64], n: usize, k_x: usize, q: usize) -> Vec<f64> {
    let mut qt_src = vec![0.0_f64; k_x * q];
    linalg::multiply(qx, src, &mut qt_src, k_x, n, q, true);
    let mut q_qt_src = vec![0.0_f64; n * q];
    linalg::multiply(qx, &qt_src, &mut q_qt_src, n, k_x, q, false);
    src.iter().zip(&q_qt_src).map(|(&s, &p)| s - p).collect()
}

fn residual_project_twice_in_place(
    buf: &mut [f64],
    qx: &[f64],
    n: usize,
    k_x: usize,
    cols: usize,
    scratch: &mut (Vec<f64>, Vec<f64>),
) -> Result<(), CoreError> {
    let (qt_buf, q_qt_buf) = scratch;
    let qt_len = checked_len(&[k_x, cols])?;
    let q_qt_len = checked_len(&[n, cols])?;
    if qt_buf.len() < qt_len {
        qt_buf.try_reserve(qt_len - qt_buf.len()).map_err(|_| {
            CoreError::resource_limit("residual projection scratch allocation failed")
        })?;
    }
    qt_buf.resize(qt_len, 0.0);
    if q_qt_buf.len() < q_qt_len {
        q_qt_buf
            .try_reserve(q_qt_len - q_qt_buf.len())
            .map_err(|_| {
                CoreError::resource_limit("residual projection scratch allocation failed")
            })?;
    }
    q_qt_buf.resize(q_qt_len, 0.0);
    for _ in 0..2 {
        linalg::multiply(qx, buf, qt_buf, k_x, n, cols, true);
        linalg::multiply(qx, qt_buf, q_qt_buf, n, k_x, cols, false);
        for (dst, &proj) in buf.iter_mut().zip(q_qt_buf.iter()) {
            *dst -= proj;
        }
    }
    Ok(())
}

pub(super) fn select_lbm_leading_basis(
    geom: &UnitDiameterGeometry<'_>,
    q: usize,
) -> Result<(Vec<f64>, BasisMetadata), CoreError> {
    let n = geom.n();
    if n <= basis::DENSE_EIGEN_LIMIT {
        return select_leading_basis(&geom.sigma_lbm_dm()?, geom, q);
    }
    let eigen = basis::projected_kernel_eigenpairs(geom, Kernel::Brownian, q, n, |block, k| {
        center_columns(block, n, k);
        Ok(())
    })?;
    select_leading_subspace(&eigen.values, &eigen.vectors, eigen.next_value, geom, q)
}

/// Build an orthonormal column-space basis for `X` via column-equilibrated thin SVD,
/// dropping zero and linearly redundant columns (`sigma <= 1e-10 * sigma_max`).
fn orthonormal_design_basis(
    x_in: &[f64],
    n: usize,
    k_x: usize,
) -> Result<(Vec<f64>, usize), CoreError> {
    if n < 2 || k_x == 0 || x_in.len() != checked_len(&[n, k_x])? {
        return Err(CoreError::invalid_input(
            "invalid residual test design matrix dimensions",
        ));
    }
    if x_in.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "residual test design matrix must be finite",
        ));
    }
    let mut col_max = vec![0.0_f64; k_x];
    for row in x_in.chunks_exact(k_x) {
        for (m, &v) in col_max.iter_mut().zip(row) {
            *m = m.max(v.abs());
        }
    }
    let active: Vec<usize> = col_max
        .iter()
        .enumerate()
        .filter_map(|(j, &m)| (m > 0.0).then_some(j))
        .collect();
    if active.is_empty() {
        return Err(CoreError::invalid_input(
            "residual test design matrix has zero column rank",
        ));
    }
    let width = active.len();
    let mut scaled = crate::zeroed(&[n, width], "equilibrated SPUR design")?;
    for (i, row) in x_in.chunks_exact(k_x).enumerate() {
        let dst = &mut scaled[i * width..(i + 1) * width];
        for (c, &j) in active.iter().enumerate() {
            dst[c] = row[j] / col_max[j];
        }
    }
    let svd = crate::preparation::thin_svd(&scaled, n, width, false)?;
    let s_len = svd.s.len();
    let rank = svd.s.iter().take_while(|&&s| s > 1e-10 * svd.s[0]).count();
    if rank == 0 || rank >= n {
        return Err(CoreError::invalid_input(
            "residual test design matrix leaves no residual degrees of freedom",
        ));
    }
    let qx = if rank == s_len {
        svd.u
    } else {
        let mut out = Vec::with_capacity(checked_len(&[n, rank])?);
        for row in svd.u.chunks_exact(s_len) {
            out.extend_from_slice(&row[..rank]);
        }
        out
    };
    Ok((qx, rank))
}

/// Normalize a symmetric `q x q` covariance to unit trace (`H = Omega / tr(Omega)`).
pub(super) fn normalize_trace_shape(omega: &[f64], q: usize) -> Result<(Vec<f64>, f64), CoreError> {
    if omega.len() != q * q || omega.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::degenerate(
            "SPUR covariance contains non-finite values or wrong dimensions",
        ));
    }
    let max_diag = (0..q)
        .map(|i| omega[i * q + i].abs())
        .fold(0.0_f64, f64::max);
    let sym_tol = 32.0 * (q as f64) * f64::EPSILON * max_diag.max(f64::MIN_POSITIVE);
    let mut shape = vec![0.0_f64; q * q];
    for i in 0..q {
        for j in 0..=i {
            let a = omega[i * q + j];
            let b = omega[j * q + i];
            if (a - b).abs() > sym_tol {
                return Err(CoreError::numerical_accuracy(
                    "SPUR projected covariance is materially asymmetric",
                ));
            }
            let mid = a.midpoint(b);
            shape[i * q + j] = mid;
            shape[j * q + i] = mid;
        }
    }
    let trace: f64 = (0..q).map(|i| shape[i * q + i]).sum();
    if !trace.is_finite() || trace <= 0.0 {
        return Err(CoreError::degenerate(
            "SPUR covariance has non-positive trace",
        ));
    }
    for v in &mut shape {
        *v /= trace;
    }
    Ok((shape, trace))
}

/// Check Frobenius equivalence `||H_a - H_b||_F <= 1e-12` on unit-trace covariance shapes
/// (`spec/0.6.0/numerics.md#21`, strictly rotation-invariant).
pub(super) fn shape_frob_distance(shape_a: &[f64], shape_b: &[f64]) -> f64 {
    let diff_sq: f64 = shape_a
        .iter()
        .zip(shape_b)
        .map(|(&a, &b)| {
            let d = a - b;
            d * d
        })
        .sum();
    diff_sq.sqrt()
}

/// Spectral factorization of a unit-trace `q x q` covariance shape `H = V Lambda V^T`.
/// Provides the unique symmetric positive-definite square root `H^{1/2} = V Lambda^{1/2} V^T`
/// for draw coloring AND `H^{-1/2} = V Lambda^{-1/2} V^T` + `log |H|^{-1/2}` for quadratic forms.
pub(super) struct SpectralFactor {
    trace: f64,
    pub(super) shape: Vec<f64>,
    pub(super) sym_sqrt: Vec<f64>,
    pub(super) sym_inv_sqrt: Vec<f64>,
    pub(super) log_inv_sqrt_det: f64,
}

impl SpectralFactor {
    fn whiten_coloring(&self, source: &Self, q: usize) -> Vec<f64> {
        let mut product = vec![0.0; q * q];
        linalg::multiply(
            &self.sym_inv_sqrt,
            &source.sym_sqrt,
            &mut product,
            q,
            q,
            q,
            false,
        );
        product
    }
}

pub(super) fn factor_omega_spectral(raw: &[f64], q: usize) -> Result<SpectralFactor, CoreError> {
    let (shape, trace) = normalize_trace_shape(raw, q)?;
    let mut work = shape.clone();
    let eigen = basis::dense_eigen(&mut work, q, q)?;
    let lmax = eigen.values[0];
    if !lmax.is_finite() || lmax <= 0.0 {
        return Err(CoreError::degenerate(
            "SPUR covariance matrix is not positive definite",
        ));
    }
    let pd_floor = f64::EPSILON * lmax;
    for &lam in &eigen.values {
        if !lam.is_finite() || lam <= pd_floor {
            return Err(CoreError::degenerate(
                "SPUR covariance matrix is not positive definite",
            ));
        }
    }

    // `eigen.vectors` holds q eigenvectors row-by-row (k * q + i is entry i of eigenvector k).
    let mut sym_sqrt = vec![0.0_f64; q * q];
    let mut sym_inv_sqrt = vec![0.0_f64; q * q];
    let mut log_inv_sqrt_det = 0.0_f64;
    for (k, &lam) in eigen.values.iter().enumerate() {
        let s = lam.sqrt();
        let inv_s = s.recip();
        log_inv_sqrt_det -= 0.5 * lam.ln();
        let vk = &eigen.vectors[k * q..(k + 1) * q];
        for i in 0..q {
            let s_i = s * vk[i];
            let inv_i = inv_s * vk[i];
            for j in 0..=i {
                let sv = sym_sqrt[i * q + j] + s_i * vk[j];
                sym_sqrt[i * q + j] = sv;
                sym_sqrt[j * q + i] = sv;

                let iv = sym_inv_sqrt[i * q + j] + inv_i * vk[j];
                sym_inv_sqrt[i * q + j] = iv;
                sym_inv_sqrt[j * q + i] = iv;
            }
        }
    }
    if sym_sqrt.iter().any(|v| !v.is_finite()) || sym_inv_sqrt.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::degenerate(
            "SPUR spectral covariance factorization exceeded numeric range",
        ));
    }
    Ok(SpectralFactor {
        trace,
        shape,
        sym_sqrt,
        sym_inv_sqrt,
        log_inv_sqrt_det,
    })
}

/// Checked integer-rank cutoff: `k`-th largest value in `draws`, or `+inf` if unattainable.
fn rank_cutoff_from_rank(draws: &mut [f64], alpha_den: usize) -> f64 {
    let b = draws.len();
    match spur_rank_cutoff_index(b, alpha_den) {
        None => f64::INFINITY,
        Some(rank) => *draws.select_nth_unstable_by(b - rank, f64::total_cmp).1,
    }
}

fn monte_carlo_count_ge(draws: &[f64], observed: f64) -> usize {
    draws.iter().filter(|&&score| score >= observed).count()
}

fn monte_carlo_cutoffs(draws: &mut [f64]) -> Vec<f64> {
    SIZE_DENOMINATORS
        .iter()
        .map(|&denom| rank_cutoff_from_rank(draws, denom))
        .collect()
}

fn squared_column_norms(emat: &[f64], cols: usize) -> Vec<f64> {
    let mut norms = vec![0.0; cols];
    for row in emat.chunks_exact(cols) {
        for (norm, &value) in norms.iter_mut().zip(row) {
            *norm += value * value;
        }
    }
    norms
}

fn accumulate_quad_forms(
    mat_a: &[f64],
    mat_b: &[f64],
    emat: &[f64],
    q: usize,
    nrep: usize,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let mut qa = crate::zeroed(&[nrep], "SPUR quadratic form numerator")?;
    let mut qb = crate::zeroed(&[nrep], "SPUR quadratic form denominator")?;
    let tile_cols = TILE_COLS.min(nrep);
    let mut buf_a = vec![0.0_f64; q * tile_cols];
    let mut buf_b = vec![0.0_f64; q * tile_cols];
    let mut tile_e = (nrep > TILE_COLS).then(|| vec![0.0_f64; q * TILE_COLS]);
    for start in (0..nrep).step_by(TILE_COLS) {
        let cols = (nrep - start).min(TILE_COLS);
        let e_slice: &[f64] = if cols == nrep {
            &emat[..q * cols]
        } else {
            let te = tile_e.as_mut().unwrap();
            for r in 0..q {
                te[r * cols..(r + 1) * cols]
                    .copy_from_slice(&emat[r * nrep + start..r * nrep + start + cols]);
            }
            &te[..q * cols]
        };
        linalg::multiply(mat_a, e_slice, &mut buf_a[..q * cols], q, q, cols, false);
        linalg::multiply(mat_b, e_slice, &mut buf_b[..q * cols], q, q, cols, false);
        for r in 0..q {
            let ra = &buf_a[r * cols..(r + 1) * cols];
            let rb = &buf_b[r * cols..(r + 1) * cols];
            for c in 0..cols {
                qa[start + c] += ra[c] * ra[c];
                qb[start + c] += rb[c] * rb[c];
            }
        }
    }
    Ok((qa, qb))
}

impl PreparedDraws {
    /// Evaluate the strong endpoint, then up to 20 interior strengths, retaining
    /// the last factor for inference if that candidate wins (`spur.md` §5.2).
    fn tune_strength(
        &self,
        reference: &SpectralFactor,
        q: usize,
        covariance_at_strength: impl Fn(f64) -> Result<Vec<f64>, CoreError>,
    ) -> TuningResult {
        let b = self.b_tune;
        let cutoff_rank = spur_rank_cutoff_index(b, 20).ok_or_else(|| {
            CoreError::invalid_input("tuning draw count must be at least 19 for a finite 5% cutoff")
        })?;
        let e_sq = squared_column_norms(&self.tune, b);
        let mut evaluated = Vec::with_capacity(TUNING_MAX_INTERIOR_CANDIDATES + 1);
        let mut latest = None;
        let mut evaluate = |w| -> Result<f64, CoreError> {
            drop(latest.take());
            let alt = factor_omega_spectral(&covariance_at_strength(w)?, q)?;
            // Equivalent shapes have zero tuning power.
            let power = if shape_frob_distance(&reference.shape, &alt.shape) <= SHAPE_FROB_TOL {
                0.0
            } else {
                let m_null = alt.whiten_coloring(reference, q);
                let m_alt = reference.whiten_coloring(&alt, q);
                let (mut null_stats, q0_alt) =
                    accumulate_quad_forms(&m_null, &m_alt, &self.tune, q, b)?;
                for (stat, &norm) in null_stats.iter_mut().zip(&e_sq) {
                    *stat = norm / *stat;
                }
                let cutoff = *null_stats
                    .select_nth_unstable_by(b - cutoff_rank, f64::total_cmp)
                    .1;
                let exceed = (0..b).filter(|&k| (q0_alt[k] / e_sq[k]) > cutoff).count();
                (exceed as f64) / (b as f64)
            };
            latest = Some(alt);
            evaluated.push((w, power));
            Ok(power)
        };

        let p_1 = evaluate(1.0)?;
        let p_05 = evaluate(0.5)?;
        let within_target = |power: f64| (power - 0.5).abs() <= TUNING_POWER_TOL;
        let bracket = if p_05 > 0.5 {
            Some((0.0, 0.5))
        } else if p_05 < 0.5 && p_1 > 0.5 {
            Some((0.5, 1.0))
        } else {
            None
        };
        let status = if within_target(p_1) || within_target(p_05) {
            TuningStatus::TargetAttained
        } else if let Some((mut lo, mut hi)) = bracket {
            let mut status = TuningStatus::TargetToleranceNotMet;
            for _ in 1..TUNING_MAX_INTERIOR_CANDIDATES {
                // At most 19 halvings of a half-unit interval are exact in f64.
                let mid = 0.5 * (lo + hi);
                let power = evaluate(mid)?;
                if within_target(power) {
                    status = TuningStatus::TargetAttained;
                    break;
                }
                if power < 0.5 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            status
        } else {
            TuningStatus::NoEvaluatedBracket
        };
        let &(w, power) = evaluated
            .iter()
            .min_by(|a, b| {
                (a.1 - 0.5)
                    .abs()
                    .total_cmp(&(b.1 - 0.5).abs())
                    .then_with(|| a.0.total_cmp(&b.0))
            })
            .expect("two tuning candidates evaluated");
        let factor = latest.filter(|_| evaluated.last() == Some(&(w, power)));
        Ok(((w, power, status, evaluated), factor))
    }
}

type TuningSelection = (f64, f64, TuningStatus, Vec<(f64, f64)>);
type TuningResult = Result<(TuningSelection, Option<SpectralFactor>), CoreError>;

struct SpurBasis {
    basis_r: Vec<f64>,
    meta: BasisMetadata,
    mr: Vec<f64>,
    om_bm: Vec<f64>,
    n_obs: usize,
}

fn select_leading_basis(
    sigdm: &[f64],
    geom: &UnitDiameterGeometry<'_>,
    q: usize,
) -> Result<(Vec<f64>, BasisMetadata), CoreError> {
    let n = geom.n();
    let eigen = basis::symmetric_eigenpairs_with_op_size(sigdm, n, q, n)?;
    select_leading_subspace(&eigen.values, &eigen.vectors, eigen.next_value, geom, q)
}

/// Validate 0-based site cluster IDs and return per-site observation counts.
pub(super) fn validate_cluster_sites(
    coords_len: usize,
    n_obs: usize,
    d: usize,
    cluster_id: Option<&[usize]>,
) -> Result<(usize, Option<Vec<usize>>), CoreError> {
    let Some(ids) = cluster_id else {
        return Ok((n_obs, None));
    };
    if d == 0 || coords_len == 0 || !coords_len.is_multiple_of(d) {
        return Err(CoreError::invalid_input(
            "invalid SPUR site coordinate dimensions",
        ));
    }
    let n_sites = coords_len / d;
    if n_sites < 2 || n_obs < n_sites || ids.len() != n_obs {
        return Err(CoreError::invalid_input("invalid SPUR cluster indices"));
    }
    let mut counts = vec![0usize; n_sites];
    for &g in ids {
        if g >= n_sites {
            return Err(CoreError::invalid_input(
                "SPUR cluster index out of bounds for site count",
            ));
        }
        counts[g] += 1;
    }
    if counts.contains(&0) {
        return Err(CoreError::invalid_input(
            "SPUR cluster indices must cover every spatial site",
        ));
    }
    Ok((n_sites, Some(counts)))
}

/// Compute overflow-safe, within-site order-independent per-site means of `y`
/// (`n_obs x n_y`) -> `n_sites x n_y` via exact floating-point expansion summation.
pub(super) fn site_mean_responses(
    y: &[f64],
    n_obs: usize,
    n_y: usize,
    n_sites: usize,
    cluster_id: &[usize],
    counts: &[usize],
) -> Result<Vec<f64>, CoreError> {
    if n_y == 0 || y.len() != checked_len(&[n_obs, n_y])? {
        return Err(CoreError::invalid_input("invalid response Y dimensions"));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input("response Y values must be finite"));
    }
    let mut offsets = vec![0usize; n_sites + 1];
    for g in 0..n_sites {
        offsets[g + 1] = offsets[g] + counts[g];
    }
    let mut cursor = offsets[..n_sites].to_vec();
    let mut site_rows = vec![0usize; n_obs];
    for (i, &g) in cluster_id.iter().enumerate() {
        site_rows[cursor[g]] = i;
        cursor[g] += 1;
    }
    let mut buf = Vec::with_capacity(counts.iter().copied().max().unwrap_or(0));
    let mut exp = Vec::with_capacity(16);
    let mut means = crate::zeroed(&[n_sites, n_y], "SPUR site mean responses")?;
    for g in 0..n_sites {
        let rows = &site_rows[offsets[g]..offsets[g + 1]];
        let cnt = rows.len() as f64;
        for j in 0..n_y {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &i in rows {
                let v = y[i * n_y + j];
                lo = lo.min(v);
                hi = hi.max(v);
            }
            if lo == hi {
                means[g * n_y + j] = lo;
                continue;
            }
            // Scale only by an exact power of two when accumulation could overflow,
            // preserving exact binary mantissas for arbitrary cancellation.
            let max_abs = lo.abs().max(hi.abs());
            let scale = if max_abs > f64::MAX / (2.0 * cnt) {
                2.0_f64.powi(usize::BITS as i32 - rows.len().leading_zeros() as i32 + 1)
            } else {
                1.0
            };
            let inv_scale = scale.recip();
            buf.clear();
            for &i in rows {
                buf.push(y[i * n_y + j] * inv_scale);
            }
            buf.sort_unstable_by(f64::total_cmp);
            // Exact Shewchuk grow_expansion + compress: preserves arbitrarily small
            // remainders behind cancelling large terms independent of input order.
            let two_sum = |q: f64, a: f64| -> (f64, f64) {
                let s = q + a;
                let v = s - q;
                (s, (q - (s - v)) + (a - v))
            };
            exp.clear();
            for &z in &buf {
                let mut q = z;
                let mut out = 0usize;
                for k in 0..exp.len() {
                    let (s, e) = two_sum(q, exp[k]);
                    if e != 0.0 {
                        exp[out] = e;
                        out += 1;
                    }
                    q = s;
                }
                exp.truncate(out);
                if q != 0.0 {
                    exp.push(q);
                }
            }
            if exp.len() > 1 {
                let mut q = exp[exp.len() - 1];
                let mut bottom = exp.len() - 1;
                for k in (0..exp.len() - 1).rev() {
                    let (s, e) = two_sum(q, exp[k]);
                    if e != 0.0 {
                        exp[bottom] = s;
                        bottom -= 1;
                        q = e;
                    } else {
                        q = s;
                    }
                }
                exp[bottom] = q;
                let mut top = 0usize;
                let mut q = exp[bottom];
                for k in (bottom + 1)..exp.len() {
                    let (s, e) = two_sum(q, exp[k]);
                    if e != 0.0 {
                        exp[top] = e;
                        top += 1;
                    }
                    q = s;
                }
                exp[top] = q;
                exp.truncate(top + 1);
            }
            let total: f64 = exp.iter().sum();
            means[g * n_y + j] = scale * (total / cnt);
        }
    }
    Ok(means)
}

/// Canonicalize each retained eigenvalue block (`block_ends`) using pivoted site-row
/// Gram–Schmidt on `mr[:, start..end]`, fixing both simple-direction signs and tied
/// eigenspace rotations so uniform site duplication and dense/Krylov paths agree.
fn orient_basis_blocks(
    mr: &mut [f64],
    basis_r: &mut [f64],
    m: usize,
    q: usize,
    block_ends: &[usize],
) {
    let mut start = 0usize;
    for &end in block_ends {
        let d = end - start;
        if d == 1 {
            let j = start;
            let max_abs = (0..m).map(|g| mr[g * q + j].abs()).fold(0.0_f64, f64::max);
            let cutoff = (1.0 - 1e-9) * max_abs;
            if (0..m)
                .find(|&g| mr[g * q + j].abs() >= cutoff)
                .is_some_and(|g| mr[g * q + j] < 0.0)
            {
                for row in mr.chunks_exact_mut(q) {
                    row[j] = -row[j];
                }
                for row in basis_r.chunks_exact_mut(q) {
                    row[j] = -row[j];
                }
            }
            start = end;
            continue;
        }
        let mut q_rows = vec![0.0_f64; d * d];
        let mut proj = vec![0.0_f64; d];
        let mut built = 0usize;
        let mut block_scale = 0.0_f64;
        let orth_in_place = |out: &mut [f64], q_rows: &[f64], built: usize| {
            for prev in 0..built {
                let u = &q_rows[prev * d..(prev + 1) * d];
                let dot: f64 = out.iter().zip(u).map(|(a, b)| a * b).sum();
                for (p, &uv) in out.iter_mut().zip(u) {
                    *p -= dot * uv;
                }
            }
            out.iter().map(|v| v * v).sum::<f64>().sqrt()
        };
        for t in 0..d {
            let mut max_norm = 0.0_f64;
            for g in 0..m {
                proj.copy_from_slice(&mr[g * q + start..g * q + end]);
                max_norm = max_norm.max(orth_in_place(&mut proj, &q_rows, built));
            }
            if t == 0 {
                block_scale = max_norm;
            }
            let mut accepted = false;
            if max_norm > 1e-12 * block_scale && max_norm > 0.0 {
                let cutoff = (1.0 - 1e-9) * max_norm;
                let chosen = (0..m)
                    .find(|&g| {
                        proj.copy_from_slice(&mr[g * q + start..g * q + end]);
                        orth_in_place(&mut proj, &q_rows, built) >= cutoff
                    })
                    .unwrap_or(0);
                // Two-pass orthogonalization for machine-precision orthonormal Q.
                proj.copy_from_slice(&mr[chosen * q + start..chosen * q + end]);
                orth_in_place(&mut proj, &q_rows, built);
                let norm = orth_in_place(&mut proj, &q_rows, built);
                if norm > 1e-12 * block_scale && norm.is_finite() {
                    for (dst, &v) in q_rows[built * d..(built + 1) * d].iter_mut().zip(&proj) {
                        *dst = v / norm;
                    }
                    built += 1;
                    accepted = true;
                }
            }
            if !accepted {
                // Degenerate/rank-drop fallback: pick the canonical axis maximizing orthogonal
                // norm (guaranteed >= 1/sqrt(d) for all d >= 1).
                let mut best_axis = 0usize;
                let mut best_norm = -1.0_f64;
                for axis in 0..d {
                    proj.fill(0.0);
                    proj[axis] = 1.0;
                    orth_in_place(&mut proj, &q_rows, built);
                    let norm = orth_in_place(&mut proj, &q_rows, built);
                    if norm > best_norm {
                        best_norm = norm;
                        best_axis = axis;
                    }
                }
                if best_norm > 0.0 && best_norm.is_finite() {
                    proj.fill(0.0);
                    proj[best_axis] = 1.0;
                    orth_in_place(&mut proj, &q_rows, built);
                    let norm = orth_in_place(&mut proj, &q_rows, built);
                    for (dst, &v) in q_rows[built * d..(built + 1) * d].iter_mut().zip(&proj) {
                        *dst = v / norm;
                    }
                    built += 1;
                }
            }
        }
        if built == d {
            let mut tmp = vec![0.0_f64; d];
            for mat in [&mut *mr, &mut *basis_r] {
                for row in mat.chunks_exact_mut(q) {
                    let block = &mut row[start..end];
                    for (dst, u) in tmp.iter_mut().zip(q_rows.chunks_exact(d)) {
                        *dst = block.iter().zip(u).map(|(a, b)| a * b).sum();
                    }
                    block.copy_from_slice(&tmp);
                }
            }
        }
        start = end;
    }
}

fn select_leading_subspace(
    values: &[f64],
    vectors: &[f64],
    next: Option<f64>,
    geom: &UnitDiameterGeometry<'_>,
    q: usize,
) -> Result<(Vec<f64>, BasisMetadata), CoreError> {
    let (r, meta, _) =
        select_leading_subspace_with_dim(values, vectors, next, geom, geom.n(), geom.n(), q)?;
    Ok((r, meta))
}

fn select_leading_subspace_with_dim(
    values: &[f64],
    vectors: &[f64],
    next: Option<f64>,
    geom: &UnitDiameterGeometry<'_>,
    vec_dim: usize,
    m_op: usize,
    q: usize,
) -> Result<(Vec<f64>, BasisMetadata, Vec<usize>), CoreError> {
    let lead = values[0];
    let pos_thresh = positive_eigen_threshold(lead, m_op);
    let observed_rank = values.partition_point(|&v| v > pos_thresh);
    if observed_rank < q {
        return Err(CoreError::invalid_input("insufficient positive rank").with_message(format!(
            "SPUR covariance basis has insufficient positive rank for requested q={q} (positive rank {observed_rank}, lambda_max={lead:.3e}, tau_floor={:.3e}). {}",
            basis::tau_floor(m_op),
            geom.site_summary()
        )));
    }
    let blocks = basis::positive_blocks(&values[..q], values.get(q).copied().or(next), m_op);
    if blocks.cutoff_tied {
        return Err(
            CoreError::tied("requested q splits a tied eigenspace").with_message(format!(
                "Requested q={q} splits a tied eigenspace; eligible complete block boundaries: {:?}. {}",
                blocks.ends,
                geom.site_summary()
            )),
        );
    }
    // Transpose leading eigenvectors into `vec_dim x q` row-major.
    let mut r = crate::zeroed(&[vec_dim, q], "SPUR directions")?;
    for (col_idx, vec_col) in vectors.chunks_exact(vec_dim).take(q).enumerate() {
        for (i, &val) in vec_col.iter().enumerate() {
            r[i * q + col_idx] = val;
        }
    }
    let more_positive = next.is_some_and(|v| v > pos_thresh);
    let meta = basis::rank_metadata(
        BasisKind::Exact,
        q,
        q,
        observed_rank,
        more_positive,
        &blocks.ends,
    );
    Ok((r, meta, blocks.ends))
}

fn project_scaled_y_cols(
    y_scaled: &[f64],
    y_norms: &[f64],
    n: usize,
    n_y: usize,
    basis_r: &[f64],
    q: usize,
) -> Result<Vec<f64>, CoreError> {
    let mut p_mat = vec![0.0_f64; q * n_y];
    linalg::multiply(basis_r, y_scaled, &mut p_mat, q, n, n_y, true);
    for j in 0..n_y {
        let values = (0..q).map(|r| p_mat[r * n_y + j]);
        let p_max = values.clone().map(f64::abs).fold(0.0_f64, f64::max);
        if !p_max.is_finite() || p_max == 0.0 {
            return Err(
                CoreError::degenerate("projected SPUR response column has zero norm")
                    .with_message(format!("projected SPUR response column {j} has zero norm")),
            );
        }
        let p_norm = p_max * linalg::norm_in_scaled_units(values, p_max);
        if !p_norm.is_finite() || p_norm <= 1e-12 * y_norms[j] {
            return Err(CoreError::degenerate(
                "projected SPUR response column is indistinguishable from zero",
            )
            .with_message(format!(
                "projected SPUR response column {j} is indistinguishable from zero"
            )));
        }
    }
    Ok(p_mat)
}

fn center_scaled_y_column(
    y: &[f64],
    n: usize,
    n_y: usize,
    j: usize,
) -> Result<(Vec<f64>, f64), CoreError> {
    let zero_variation = || {
        CoreError::degenerate(
            "response Y has zero variation; SPUR inference requires non-constant Y",
        )
        .with_message(format!(
            "response Y column {j} has zero variation; SPUR inference requires non-constant Y"
        ))
    };
    let (min, max) = y
        .chunks_exact(n_y)
        .map(|row| row[j])
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    if min == max {
        return Err(zero_variation());
    }
    let anchor = min.midpoint(max);
    // Centering preserves order, so both max-absolute scales occur at an endpoint.
    let scale = (min - anchor).abs().max((max - anchor).abs());
    let normalize = |x| (x - anchor) / scale;
    let mut col: Vec<_> = y.chunks_exact(n_y).map(|row| normalize(row[j])).collect();
    let mean = col.iter().fold(0.0, |sum, value| sum + value) / n as f64;
    for v in &mut col {
        *v -= mean;
    }
    let max_abs = (normalize(min) - mean)
        .abs()
        .max((normalize(max) - mean).abs());
    let norm = max_abs * linalg::norm_in_scaled_units(col.iter().copied(), max_abs);
    if !norm.is_finite() || norm <= 0.0 {
        return Err(zero_variation());
    }
    Ok((col, norm))
}

fn prepare_y_projections(
    y: &[f64],
    n: usize,
    n_y: usize,
    basis_r: &[f64],
    q: usize,
    design: Option<&[f64]>,
) -> Result<Vec<f64>, CoreError> {
    if n_y == 0 || y.len() != checked_len(&[n, n_y])? {
        return Err(CoreError::invalid_input("invalid response Y dimensions"));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input("response Y values must be finite"));
    }
    let mut scaled = vec![0.0; y.len()];
    let mut norms = vec![0.0; n_y];
    for (j, norm) in norms.iter_mut().enumerate() {
        let (col, col_norm) = center_scaled_y_column(y, n, n_y, j)?;
        let output = scaled.chunks_exact_mut(n_y);
        if let Some(qx) = design {
            let k_x = qx.len() / n;
            let once = residual_project_matrix(&col, qx, n, k_x, 1);
            let residual = residual_project_matrix(&once, qx, n, k_x, 1);
            let max = residual.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let zero_residual = || {
                CoreError::degenerate("residualized response Y has zero variation").with_message(
                    format!(
                        "residualized response Y column {j} has zero variation orthogonal to X"
                    ),
                )
            };
            if !max.is_finite() || max == 0.0 {
                return Err(zero_residual());
            }
            let residual_norm = max * linalg::norm_in_scaled_units(residual.iter().copied(), max);
            if !residual_norm.is_finite() || residual_norm <= 1e-12 * col_norm {
                return Err(zero_residual());
            }
            for (row, value) in output.zip(residual) {
                row[j] = value / max;
            }
            *norm = residual_norm / max;
        } else {
            for (row, value) in output.zip(col) {
                row[j] = value;
            }
            *norm = col_norm;
        }
    }
    project_scaled_y_cols(&scaled, &norms, n, n_y, basis_r, q)
}

fn eval_sim_lr_ratio(
    om_null: &SpectralFactor,
    ho_ref: &SpectralFactor,
    ha_alt: &SpectralFactor,
    emat: &[f64],
    q: usize,
    nrep: usize,
) -> Result<Vec<f64>, CoreError> {
    let a_ho = ho_ref.whiten_coloring(om_null, q);
    let a_ha = ha_alt.whiten_coloring(om_null, q);
    let (mut q_ho, q_ha) = accumulate_quad_forms(&a_ho, &a_ha, emat, q, nrep)?;
    for (ratio, denom) in q_ho.iter_mut().zip(q_ha) {
        *ratio /= denom;
    }
    Ok(q_ho)
}

fn eval_observed_lr(
    ho_ref: &SpectralFactor,
    ha_alt: &SpectralFactor,
    p_mat: &[f64],
    q: usize,
    n_y: usize,
) -> Result<Vec<f64>, CoreError> {
    let mut y_ho = vec![0.0_f64; q * n_y];
    let mut y_ha = vec![0.0_f64; q * n_y];
    linalg::multiply(&ho_ref.sym_inv_sqrt, p_mat, &mut y_ho, q, q, n_y, false);
    linalg::multiply(&ha_alt.sym_inv_sqrt, p_mat, &mut y_ha, q, q, n_y, false);
    (0..n_y)
        .map(|j| {
            let num: f64 = (0..q).map(|r| y_ho[r * n_y + j].powi(2)).sum();
            let den: f64 = (0..q).map(|r| y_ha[r * n_y + j].powi(2)).sum();
            if !num.is_finite() || !den.is_finite() || den <= 0.0 {
                return Err(CoreError::degenerate("SPUR LR denominator is non-positive"));
            }
            Ok(num / den)
        })
        .collect()
}

struct PreparedDraws {
    inf: Vec<f64>,
    b_inf: usize,
    tune: Vec<f64>,
    b_tune: usize,
    provenance: DrawProvenance,
}

fn inference_summary(counts: Option<&[usize]>, n_y: usize, b: usize) -> (Vec<f64>, [Vec<bool>; 3]) {
    if let Some(counts) = counts {
        (
            pvalues_from_counts(counts, b),
            [10, 20, 100].map(|den| {
                counts
                    .iter()
                    .map(|&count| reject_mc_exact(count, b, 1, den))
                    .collect()
            }),
        )
    } else {
        (vec![1.0; n_y], std::array::from_fn(|_| vec![false; n_y]))
    }
}

fn tuning_outcome(
    advisories: &mut AdvisoryFlags,
    informative: bool,
    power: f64,
    tuning: TuningStatus,
    calibration: CalibrationStatus,
) -> (Option<f64>, TuningStatus, CalibrationStatus) {
    if !informative {
        advisories.insert(AdvisoryFlags::UNINFORMATIVE_WITHIN_PROFILE);
        return (
            None,
            TuningStatus::UninformativeWithinProfile,
            CalibrationStatus::UninformativeWithinProfile,
        );
    }
    if power < TUNING_LOW_POWER_WARN {
        advisories.insert(AdvisoryFlags::LOW_TUNING_POWER);
    }
    if tuning != TuningStatus::TargetAttained {
        advisories.insert(AdvisoryFlags::REFERENCE_POWER_UNATTAINED);
    }
    (Some(power), tuning, calibration)
}

fn summarize_sim_lr(lr: &[f64], lr_ho: &mut [f64]) -> (Vec<f64>, Vec<usize>) {
    let counts = lr
        .iter()
        .map(|&obs_lr| monte_carlo_count_ge(lr_ho, obs_lr))
        .collect();
    (monte_carlo_cutoffs(lr_ho), counts)
}

fn pvalues_from_counts(counts: &[usize], b_inf: usize) -> Vec<f64> {
    counts
        .iter()
        .map(|&cnt| (cnt + 1) as f64 / (b_inf + 1) as f64)
        .collect()
}

fn resolve_draws(draws: SpurDraws<'_>, n: usize, q: usize) -> Result<PreparedDraws, CoreError> {
    if q < 2 || q >= n {
        return Err(CoreError::invalid_input("invalid SPUR dimension").with_message(format!(
            "SPUR inference requires 2 <= q < n (requested q={q}, n={n}); q = 1 has no covariance-shape information"
        )));
    }
    let normalize = |inf, b_inf, tune, b_tune| -> Result<_, CoreError> {
        let (inf, _) = validate_and_normalize_draws(inf, q, b_inf, 1, "SPUR inference draws")?;
        let (tune, _) =
            validate_and_normalize_draws(tune, q, b_tune, MIN_TUNING_DRAWS, "SPUR tuning draws")?;
        Ok((inf, b_inf, tune, b_tune, None))
    };
    let (inf, b_inf, tune, b_tune, seed) = match draws {
        SpurDraws::Seeded {
            seed,
            b_inf,
            b_tune,
        } => {
            if b_inf == 0 {
                return Err(CoreError::invalid_input(
                    "SPUR inference draw count B must be at least 1",
                ));
            }
            if b_tune < MIN_TUNING_DRAWS {
                return Err(CoreError::invalid_input(
                    "SPUR tuning draw count B_tune must be at least 19 for a finite 5% cutoff",
                ));
            }
            (
                draw_standard_normal_matrix(q, b_inf, seed, RngStream::SpurInference)?,
                b_inf,
                draw_standard_normal_matrix(q, b_tune, seed, RngStream::SpurTuning)?,
                b_tune,
                Some(seed),
            )
        }
        SpurDraws::SuppliedCombined { emat, nrep } => {
            if nrep < MIN_TUNING_DRAWS || emat.len() != checked_len(&[2, q, nrep])? {
                return Err(CoreError::invalid_input(if nrep < MIN_TUNING_DRAWS {
                    "supplied combined draw count nrep must be at least 19"
                } else {
                    "emat has wrong dimensions for (2*q) x nrep"
                }));
            }
            let (inf, tune) = emat.split_at(q * nrep);
            normalize(inf, nrep, tune, nrep)?
        }
        SpurDraws::SuppliedSeparate {
            emat_inf,
            b_inf,
            emat_tune,
            b_tune,
        } => normalize(emat_inf, b_inf, emat_tune, b_tune)?,
    };
    Ok(PreparedDraws {
        inf,
        b_inf,
        tune,
        b_tune,
        provenance: DrawProvenance {
            source_is_seeded: seed.is_some(),
            seed,
            b_inference: b_inf,
            b_tuning: Some(b_tune),
        },
    })
}

fn prepare_i0_cal(geom: &UnitDiameterGeometry<'_>) -> Result<(DecayMesh, f64, f64), CoreError> {
    let floor = geom.colocation_fraction;
    if floor > RHO_I0_MAX {
        return Err(
            CoreError::calibration("I(0) null is infeasible").with_message(format!(
                "I(0) null requires a co-located-pair fraction at or below 0.03. {}",
                geom.site_summary()
            )),
        );
    }
    let mesh = if floor == RHO_I0_MAX {
        DecayMesh::exact_limit_only(geom, RHO_I0_MAX)
    } else {
        DecayMesh::build(geom, RHO_I0_MAX, true)?
    };
    let (c_star_norm, c_star_phys) = if floor < RHO_I0_REF {
        let cal_star = crate::calibration::calibrate_geometry(geom, RHO_I0_REF)?;
        (cal_star.c_norm, cal_star.c_phys)
    } else {
        (f64::INFINITY, f64::INFINITY)
    };
    Ok((mesh, c_star_norm, c_star_phys))
}

fn run_spur_i0_from_basis(
    geom: &UnitDiameterGeometry<'_>,
    basis: &SpurBasis,
    p_mat: &[f64],
    draws: &PreparedDraws,
    (mesh, c_star_norm, c_star_phys): (DecayMesh, f64, f64),
) -> Result<SpurI0Output, CoreError> {
    let meta = basis.meta;
    let q = meta.q_effective;
    let n_y = p_mat.len() / q;
    let mut advisories = AdvisoryFlags::for_basis(&meta);
    let om_star = geom.projected_omega_from_mr(c_star_norm, &basis.mr, q)?;
    let ho_f = factor_omega_spectral(&om_star, q)?;
    let bm_f = factor_omega_spectral(&basis.om_bm, q)?;

    let m_pts = mesh.total_points();
    let mut mesh_is_exact = vec![false; m_pts];
    mesh_is_exact[m_pts - 1] = true;

    // Pre-tuning shape equivalence check (`spur.md` §7), else 20-candidate bounded strength tuning.
    let (lr, w_a, tune_power, tune_status, tune_evals, ha_f_opt) =
        if shape_frob_distance(&ho_f.shape, &bm_f.shape) <= SHAPE_FROB_TOL {
            (
                vec![f64::NAN; n_y],
                f64::NAN,
                0.0,
                TuningStatus::UninformativeWithinProfile,
                Vec::new(),
                None,
            )
        } else {
            let mix_shape = |w: f64| -> Vec<f64> {
                ho_f.shape
                    .iter()
                    .zip(&bm_f.shape)
                    .map(|(&h0, &hb)| (1.0 - w) * h0 + w * hb)
                    .collect()
            };
            let ((w_a, tune_power, tune_status, tune_evals), cached) =
                draws.tune_strength(&ho_f, q, |w| Ok(mix_shape(w)))?;
            let ha_f = match cached {
                Some(factor) => factor,
                None => factor_omega_spectral(&mix_shape(w_a), q)?,
            };
            let lr = eval_observed_lr(&ho_f, &ha_f, p_mat, q, n_y)?;
            let ha_opt =
                (shape_frob_distance(&ho_f.shape, &ha_f.shape) > SHAPE_FROB_TOL).then_some(ha_f);
            (lr, w_a, tune_power, tune_status, tune_evals, ha_opt)
        };

    let (cvalue, cvalue_mat, worst_mesh_index, counts) = if let Some(ha_f) = ha_f_opt {
        advisories.insert(
            if mesh.summary.calibration_status == CalibrationStatus::ExactLimitOnly {
                AdvisoryFlags::EXACT_LIMIT_ONLY
            } else {
                AdvisoryFlags::FINITE_MESH_CALIBRATION
            },
        );

        // Build nuisance covariances across finite mesh + K(infinity).
        let om_grid = geom.projected_omega_grid(&mesh.rates_norm, &basis.mr, q)?;
        let exact = geom.independence_limit(&basis.mr, q)?;
        let matrices: Vec<_> = om_grid
            .chunks_exact(q * q)
            .chain([exact.as_slice()])
            .collect();
        let eval_grid_point = |&omega: &&[f64]| -> Result<_, CoreError> {
            let null_f = factor_omega_spectral(omega, q)?;
            let mut lr_ho = eval_sim_lr_ratio(&null_f, &ho_f, &ha_f, &draws.inf, q, draws.b_inf)?;
            Ok(summarize_sim_lr(&lr, &mut lr_ho))
        };
        let grid_results: Vec<_> =
            collect_mapped::<_, _, _, Result<_, _>>(&matrices, use_parallel(), eval_grid_point)?;

        let mut cvalue_mat = Vec::with_capacity(m_pts * 3);
        let mut mesh_exceedances = Vec::with_capacity(m_pts * n_y);
        let mut cvalue = vec![f64::NEG_INFINITY; 3];
        let mut max_exceedance_count = vec![0usize; n_y];
        let mut worst_mesh_index = vec![0usize; n_y];

        for (ir, (cvs, counts)) in grid_results.into_iter().enumerate() {
            for (max, &cv) in cvalue.iter_mut().zip(&cvs) {
                *max = max.max(cv);
            }
            for (j, (&count, max)) in counts.iter().zip(&mut max_exceedance_count).enumerate() {
                if count > *max {
                    *max = count;
                    worst_mesh_index[j] = ir;
                }
            }
            cvalue_mat.extend(cvs);
            mesh_exceedances.extend(counts);
        }
        (
            cvalue,
            cvalue_mat,
            worst_mesh_index,
            Some((mesh_exceedances, max_exceedance_count)),
        )
    } else {
        (
            vec![f64::INFINITY; 3],
            vec![f64::INFINITY; m_pts * 3],
            vec![0; n_y],
            None,
        )
    };
    let (mesh_exceedances, max_exceedance_count) = counts.unzip();
    let pvalue_mat = mesh_exceedances.as_ref().map_or_else(
        || vec![1.0; m_pts * n_y],
        |counts| pvalues_from_counts(counts, draws.b_inf),
    );
    let (pvalue, [reject_10, reject_05, reject_01]) =
        inference_summary(max_exceedance_count.as_deref(), n_y, draws.b_inf);
    let (best_tuning_power, tuning_status, calibration_status) = tuning_outcome(
        &mut advisories,
        max_exceedance_count.is_some(),
        tune_power,
        tune_status,
        mesh.summary.calibration_status,
    );

    Ok(SpurI0Output {
        lr,
        pvalue,
        cvalue,
        ha_param: w_a,
        best_tuning_power,
        all_directions: meta.all_positive_directions_used.unwrap_or(false),
        pvalue_mat,
        cvalue_mat,
        rho_grid: mesh.achieved_avc,
        tied: meta.retained_tie_count > 0,
        mesh_rates_norm: mesh.rates_norm,
        mesh_rates_phys: mesh.rates_phys,
        mesh_is_exact_limit: mesh_is_exact,
        mesh_exceedances,
        max_exceedance_count,
        reject_10,
        reject_05,
        reject_01,
        worst_mesh_index,
        alternative_strength: w_a,
        reference_c_star_norm: c_star_norm,
        reference_c_star_phys: c_star_phys,
        reference_is_exact_limit: c_star_norm.is_infinite(),
        calibration_status,
        tuning_status,
        tuning_candidates_evaluated: tune_evals.len(),
        tuning_evaluations: tune_evals,
        basis_metadata: meta,
        draw_provenance: draws.provenance,
        mesh_summary: mesh.summary,
        advisory_flags: advisories,
    })
}

fn run_spur_i1_from_basis(
    geom: &UnitDiameterGeometry<'_>,
    basis: &SpurBasis,
    p_mat: &[f64],
    draws: &PreparedDraws,
) -> Result<SpurI1Output, CoreError> {
    let meta = basis.meta;
    let q = meta.q_effective;
    let n_y = p_mat.len() / q;
    let mut advisories = AdvisoryFlags::for_basis(&meta);
    let ho_f = factor_omega_spectral(&basis.om_bm, q)?;

    // Contrast-scaled decay anchor: c_ref = n_obs / (2 * tr(Omega_B)) (`spur.md` §3).
    // Using `basis.n_obs` preserves exact uniform site-duplication invariance for clustered residuals.
    let c_ref_norm = (basis.n_obs as f64) / (2.0 * ho_f.trace);
    let c_ref_phys = geom.rate_to_physical(c_ref_norm);
    if !c_ref_norm.is_finite() || c_ref_norm <= 0.0 || !c_ref_phys.is_finite() {
        return Err(CoreError::numerical_accuracy(
            "SPUR I(1) reference decay rate exceeded floating-point range",
        ));
    }

    let rate_at_strength = |w: f64| -> Result<f64, CoreError> {
        if w >= 1.0 {
            return Ok(f64::INFINITY);
        }
        let rate = c_ref_norm * (w / (1.0 - w));
        if !rate.is_finite() {
            return Err(CoreError::numerical_accuracy(
                "SPUR I(1) decay parameter c(w) exceeded floating-point range",
            ));
        }
        Ok(rate)
    };

    let ((w_a, tune_power, tune_status, tune_evals), cached) =
        draws.tune_strength(&ho_f, q, |w| {
            geom.projected_omega_from_mr(rate_at_strength(w)?, &basis.mr, q)
        })?;

    let c_a_norm = rate_at_strength(w_a)?;
    let alt_is_inf = c_a_norm.is_infinite();
    let c_a_phys = geom.rate_to_physical(c_a_norm);
    if !alt_is_inf && !c_a_phys.is_finite() {
        return Err(CoreError::numerical_accuracy(
            "SPUR I(1) physical decay rate c_a_phys exceeded floating-point range",
        ));
    }
    let achieved_avc = if alt_is_inf {
        Some(geom.colocation_fraction)
    } else {
        Some(crate::calibration::avg_correlation_geometry(geom, c_a_norm))
    };

    let ha_f = match cached {
        Some(factor) => factor,
        None => factor_omega_spectral(&geom.projected_omega_from_mr(c_a_norm, &basis.mr, q)?, q)?,
    };
    let lr = eval_observed_lr(&ho_f, &ha_f, p_mat, q, n_y)?;

    // Check uninformative equivalence for the finally selected pair (`spur.md` §7).
    let (cvalue, exceedance_count) =
        if shape_frob_distance(&ho_f.shape, &ha_f.shape) <= SHAPE_FROB_TOL {
            (vec![f64::INFINITY; 3], None)
        } else {
            let mut lr_ho = eval_sim_lr_ratio(&ho_f, &ho_f, &ha_f, &draws.inf, q, draws.b_inf)?;
            let (cvalue, counts) = summarize_sim_lr(&lr, &mut lr_ho);
            (cvalue, Some(counts))
        };
    let (pvalue, [reject_10, reject_05, reject_01]) =
        inference_summary(exceedance_count.as_deref(), n_y, draws.b_inf);
    let (best_tuning_power, tuning_status, calibration_status) = tuning_outcome(
        &mut advisories,
        exceedance_count.is_some(),
        tune_power,
        tune_status,
        CalibrationStatus::PointNull,
    );

    Ok(SpurI1Output {
        lr,
        pvalue,
        cvalue,
        ha_param: w_a,
        best_tuning_power,
        all_directions: meta.all_positive_directions_used.unwrap_or(false),
        tied: meta.retained_tie_count > 0,
        exceedance_count,
        reject_10,
        reject_05,
        reject_01,
        alternative_strength: w_a,
        c_ref_norm,
        c_ref_phys,
        c_a_norm,
        c_a_phys,
        achieved_avc,
        alternative_is_exact_limit: alt_is_inf,
        calibration_status,
        tuning_status,
        tuning_candidates_evaluated: tune_evals.len(),
        tuning_evaluations: tune_evals,
        basis_metadata: meta,
        draw_provenance: draws.provenance,
        diameter: geom.diameter,
        distance_units: geom.metric().distance_units(),
        rate_units: geom.metric().rate_units(),
        advisory_flags: advisories,
    })
}

fn prepare_lbm_basis(
    geom: &UnitDiameterGeometry<'_>,
    (basis_r, meta): (Vec<f64>, BasisMetadata),
) -> Result<SpurBasis, CoreError> {
    let q = meta.q_effective;
    let mut mr = basis_r.clone();
    center_columns(&mut mr, geom.n(), q);
    let om_bm = geom.projected_kernels(&[Kernel::Brownian], &mr, q)?;
    Ok(SpurBasis {
        basis_r,
        meta,
        mr,
        om_bm,
        n_obs: geom.n(),
    })
}

fn prepare_resid_design(
    x_in: &[f64],
    n: usize,
    k_x: usize,
    q: usize,
) -> Result<Vec<f64>, CoreError> {
    let (qx, rank) = orthonormal_design_basis(x_in, n, k_x)?;
    let residual_df = n - rank;
    if q > residual_df {
        return Err(
            CoreError::invalid_input("q exceeds residual dimension").with_message(format!(
                "q={q} cannot exceed residual degrees of freedom (n - rank(X) = {residual_df})"
            )),
        );
    }
    let unit_constant = vec![(n as f64).sqrt().recip(); n];
    let unit_once = residual_project_matrix(&unit_constant, &qx, n, rank, 1);
    let constant_residual = residual_project_matrix(&unit_once, &qx, n, rank, 1);
    let norm_sq = constant_residual.iter().map(|v| v * v).sum::<f64>();
    let bound = 64.0 * f64::EPSILON * (rank as f64);
    if norm_sq.sqrt() > bound {
        return Err(CoreError::invalid_input(
            "SPUR residual tests require a design spanning a constant vector",
        ));
    }
    Ok(qx)
}

fn prepare_resid_basis(
    geom: &UnitDiameterGeometry<'_>,
    qx: &[f64],
    q: usize,
) -> Result<SpurBasis, CoreError> {
    let n = geom.n();
    let k_x = qx.len() / n;
    let (basis_r, meta, mr, om_bm) = if n <= basis::DENSE_EIGEN_LIMIT {
        let sigdm_bm = geom.residual_sigma_bm(qx, k_x)?;
        let eigen = basis::symmetric_eigenpairs_with_op_size(&sigdm_bm, n, q, n)?;
        let (mut basis_r, meta, block_ends) = select_leading_subspace_with_dim(
            &eigen.values,
            &eigen.vectors,
            eigen.next_value,
            geom,
            n,
            n,
            q,
        )?;
        let mut mr = residual_project_matrix(&basis_r, qx, n, k_x, q);
        orient_basis_blocks(&mut mr, &mut basis_r, n, q, &block_ends);
        let mut sig_r = crate::zeroed(&[n, q], "SPUR residual covariance product")?;
        linalg::multiply(&sigdm_bm, &basis_r, &mut sig_r, n, n, q, false);
        let mut om_bm = crate::zeroed(&[q, q], "SPUR residual Omega_BM")?;
        linalg::multiply(&basis_r, &sig_r, &mut om_bm, q, n, q, true);
        linalg::symmetrize(&mut om_bm, q, |a, b| 0.5 * (a + b));
        (basis_r, meta, mr, om_bm)
    } else {
        let mut proj_scratch = (Vec::new(), Vec::new());
        let eigen =
            basis::projected_kernel_eigenpairs(geom, Kernel::Brownian, q, n, |block, cols| {
                residual_project_twice_in_place(block, qx, n, k_x, cols, &mut proj_scratch)
            })?;
        let (mut basis_r, meta, block_ends) = select_leading_subspace_with_dim(
            &eigen.values,
            &eigen.vectors,
            eigen.next_value,
            geom,
            n,
            n,
            q,
        )?;
        let mut mr = residual_project_matrix(&basis_r, qx, n, k_x, q);
        orient_basis_blocks(&mut mr, &mut basis_r, n, q, &block_ends);
        let om_bm = geom.projected_kernels(&[Kernel::Brownian], &mr, q)?;
        (basis_r, meta, mr, om_bm)
    };
    Ok(SpurBasis {
        basis_r,
        meta,
        mr,
        om_bm,
        n_obs: n,
    })
}

fn prepare_clustered_resid_basis(
    site_geom: &UnitDiameterGeometry<'_>,
    qx: &[f64],
    n_obs: usize,
    cluster_id: &[usize],
    site_counts: &[usize],
    q: usize,
) -> Result<SpurBasis, CoreError> {
    let m = site_geom.n();
    let rank_x = qx.len() / n_obs;
    let dense_budget = basis::DENSE_EIGEN_LIMIT * basis::DENSE_EIGEN_LIMIT;
    if m <= basis::DENSE_EIGEN_LIMIT && n_obs.saturating_mul(m) <= dense_budget {
        // Form G = M_X A (n_obs x m) without materializing A explicitly:
        // (Q_X^T A)[l, g] = sum_{i: cluster_id[i] == g} Q_X[i, l].
        let mut qt_a = crate::zeroed(&[rank_x, m], "clustered residual design projection")?;
        for (i, &g) in cluster_id.iter().enumerate() {
            let qrow = &qx[i * rank_x..(i + 1) * rank_x];
            for l in 0..rank_x {
                qt_a[l * m + g] += qrow[l];
            }
        }
        let mut g_mat = crate::zeroed(&[n_obs, m], "clustered residual site operator")?;
        linalg::multiply(qx, &qt_a, &mut g_mat, n_obs, rank_x, m, false);
        drop(qt_a);
        for v in &mut g_mat {
            *v = -*v;
        }
        for (i, &g) in cluster_id.iter().enumerate() {
            g_mat[i * m + g] += 1.0;
        }
        let mut proj_scratch = (Vec::new(), Vec::new());
        residual_project_twice_in_place(&mut g_mat, qx, n_obs, rank_x, m, &mut proj_scratch)?;
        drop(proj_scratch);

        let g_max = g_mat.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !g_max.is_finite() || g_max <= 1e-12 {
            return Err(
                CoreError::invalid_input("insufficient positive rank").with_message(format!(
                    "SPUR residual spatial subspace has zero rank after partialling out X (requested q={q}). {}",
                    site_geom.site_summary()
                )),
            );
        }

        // Thin SVD G = Q_G diag(s) V_G^T (n_obs >= m -> s.len() == m).
        let svd = crate::preparation::thin_svd(&g_mat, n_obs, m, true)?;
        drop(g_mat);
        let s_cutoff = 1e-10 * svd.s[0];
        let rank_g = svd.s.iter().take_while(|&&s| s > s_cutoff).count();
        if rank_g < q {
            return Err(
                CoreError::invalid_input("insufficient positive rank").with_message(format!(
                    "SPUR residual spatial subspace has insufficient positive rank for requested q={q} (residual site rank {rank_g}). {}",
                    site_geom.site_summary()
                )),
            );
        }

        let mut q_g = crate::zeroed(&[n_obs, rank_g], "clustered residual left singular basis")?;
        for (dst, src) in q_g.chunks_exact_mut(rank_g).zip(svd.u.chunks_exact(m)) {
            dst.copy_from_slice(&src[..rank_g]);
        }
        let mut t_mat = crate::zeroed(&[rank_g, m], "clustered residual site factor")?;
        let mut t_mat_t = crate::zeroed(&[m, rank_g], "clustered residual site factor transpose")?;
        for r in 0..rank_g {
            let sr = svd.s[r];
            let vt_row = &svd.vt[r * m..(r + 1) * m];
            let t_row = &mut t_mat[r * m..(r + 1) * m];
            for c in 0..m {
                let val = sr * vt_row[c];
                t_row[c] = val;
                t_mat_t[c * rank_g + r] = val;
            }
        }
        drop(svd);

        let b_site = site_geom.sigma_lbm_dm()?;
        let mut tb = crate::zeroed(&[rank_g, m], "clustered residual Brownian product")?;
        linalg::multiply(&t_mat, &b_site, &mut tb, rank_g, m, m, false);
        drop(b_site);
        drop(t_mat);
        let mut h_g = crate::zeroed(&[rank_g, rank_g], "clustered residual Brownian spectrum")?;
        linalg::multiply(&tb, &t_mat_t, &mut h_g, rank_g, m, rank_g, false);
        drop(tb);
        linalg::symmetrize(&mut h_g, rank_g, |a, b| 0.5 * (a + b));

        let eigen = basis::dense_eigen(&mut h_g, rank_g, rank_g)?;
        let (u_q, meta, block_ends) = select_leading_subspace_with_dim(
            &eigen.values,
            &eigen.vectors,
            None,
            site_geom,
            rank_g,
            n_obs,
            q,
        )?;
        let mut basis_r = crate::zeroed(&[n_obs, q], "clustered SPUR directions")?;
        linalg::multiply(&q_g, &u_q, &mut basis_r, n_obs, rank_g, q, false);
        let mut mr = crate::zeroed(&[m, q], "clustered SPUR site projections")?;
        linalg::multiply(&t_mat_t, &u_q, &mut mr, m, rank_g, q, false);
        orient_basis_blocks(&mut mr, &mut basis_r, m, q, &block_ends);
        let om_bm = site_geom.projected_kernels(&[Kernel::Brownian], &mr, q)?;
        return Ok(SpurBasis {
            basis_r,
            meta,
            mr,
            om_bm,
            n_obs,
        });
    }

    // Precheck max_g ||M_X a_g||_2^2 = max_g (n_g - ||Q_X^T a_g||_2^2) in O(n_obs * rank_x) time
    // and O(m) memory so site-collinear designs (G = 0) fail cleanly with InvalidInput.
    let mut col_sums = crate::zeroed(&[m], "clustered residual rank precheck")?;
    let mut site_proj_sq = crate::zeroed(&[m], "clustered residual site projection")?;
    for l in 0..rank_x {
        col_sums.fill(0.0);
        for (i, &g) in cluster_id.iter().enumerate() {
            col_sums[g] += qx[i * rank_x + l];
        }
        for (sq, &v) in site_proj_sq.iter_mut().zip(&col_sums) {
            *sq += v * v;
        }
    }
    let max_site_count = site_counts.iter().copied().max().unwrap_or(1);
    let max_site_res_sq = site_counts
        .iter()
        .zip(&site_proj_sq)
        .map(|(&cnt, &proj)| (cnt as f64) - proj)
        .fold(0.0_f64, f64::max);
    let zero_tol = 64.0 * f64::EPSILON * (rank_x.max(1) as f64) * (max_site_count as f64);
    if !max_site_res_sq.is_finite() || max_site_res_sq <= zero_tol {
        return Err(
            CoreError::invalid_input("insufficient positive rank").with_message(format!(
                "SPUR residual spatial subspace has zero rank after partialling out X (requested q={q}). {}",
                site_geom.site_summary()
            )),
        );
    }

    // Large-m / large-n matrix-free tiled block-Krylov fallback for M_X A Sigma_LBM_dm A^T M_X.
    let mut proj_scratch = (Vec::new(), Vec::new());
    let eigen = basis::clustered_projected_kernel_eigenpairs(
        site_geom,
        n_obs,
        cluster_id,
        Kernel::Brownian,
        q,
        |block, cols| {
            residual_project_twice_in_place(block, qx, n_obs, rank_x, cols, &mut proj_scratch)
        },
    )?;
    let (mut basis_r, meta, block_ends) = select_leading_subspace_with_dim(
        &eigen.values,
        &eigen.vectors,
        eigen.next_value,
        site_geom,
        n_obs,
        n_obs,
        q,
    )?;
    let mr_obs = residual_project_matrix(&basis_r, qx, n_obs, rank_x, q);
    let mut mr = crate::zeroed(&[m, q], "clustered SPUR site projections")?;
    linalg::add_grouped_rows(&mr_obs, cluster_id, q, &mut mr);
    orient_basis_blocks(&mut mr, &mut basis_r, m, q, &block_ends);
    let om_bm = site_geom.projected_kernels(&[Kernel::Brownian], &mr, q)?;
    Ok(SpurBasis {
        basis_r,
        meta,
        mr,
        om_bm,
        n_obs,
    })
}

fn run_spur<T: Send>(
    req: &SpurRequest<'_>,
    residual: bool,
    infer: impl FnOnce(
            &UnitDiameterGeometry<'_>,
            &SpurBasis,
            &[f64],
            &PreparedDraws,
        ) -> Result<T, CoreError>
        + Send,
) -> Result<T, CoreError> {
    let (n_sites, site_counts) =
        validate_cluster_sites(req.coords.len(), req.n, req.d, req.cluster_id)?;
    let draws = resolve_draws(req.draws, n_sites, req.q)?;
    let x = match (residual, req.x_in) {
        (true, None) => {
            return Err(CoreError::invalid_input(
                "residual test requires X_in design matrix",
            ))
        }
        (true, x) => x,
        (false, _) => None,
    };
    run_with_threads(req.nthreads, || {
        let design = x
            .map(|x| prepare_resid_design(x, req.n, req.k_x, req.q))
            .transpose()?;
        let geom = UnitDiameterGeometry::for_spur(req.coords, n_sites, req.d, req.metric)?;
        let (basis, p) = match (design.as_deref(), req.cluster_id) {
            (Some(qx), Some(ids)) => {
                let counts = site_counts.as_deref().expect("validated site counts");
                let basis = prepare_clustered_resid_basis(&geom, qx, req.n, ids, counts, req.q)?;
                let p =
                    prepare_y_projections(req.y, req.n, req.n_y, &basis.basis_r, req.q, Some(qx))?;
                (basis, p)
            }
            (Some(qx), None) => {
                let basis = prepare_resid_basis(&geom, qx, req.q)?;
                let p =
                    prepare_y_projections(req.y, req.n, req.n_y, &basis.basis_r, req.q, Some(qx))?;
                (basis, p)
            }
            (None, Some(ids)) => {
                let counts = site_counts.as_deref().expect("validated site counts");
                let y_sites = site_mean_responses(req.y, req.n, req.n_y, n_sites, ids, counts)?;
                let basis = prepare_lbm_basis(&geom, select_lbm_leading_basis(&geom, req.q)?)?;
                let p =
                    prepare_y_projections(&y_sites, n_sites, req.n_y, &basis.basis_r, req.q, None)?;
                (basis, p)
            }
            (None, None) => {
                let basis = prepare_lbm_basis(&geom, select_lbm_leading_basis(&geom, req.q)?)?;
                let p = prepare_y_projections(req.y, req.n, req.n_y, &basis.basis_r, req.q, None)?;
                (basis, p)
            }
        };
        infer(&geom, &basis, &p, &draws)
    })?
}

pub fn run_spur_i0(req: &SpurRequest<'_>) -> Result<SpurI0Output, CoreError> {
    run_spur(req, false, |g, b, p, d| {
        run_spur_i0_from_basis(g, b, p, d, prepare_i0_cal(g)?)
    })
}

pub fn run_spur_i1(req: &SpurRequest<'_>) -> Result<SpurI1Output, CoreError> {
    run_spur(req, false, run_spur_i1_from_basis)
}

pub fn run_spur_i0_resid(req: &SpurRequest<'_>) -> Result<SpurI0Output, CoreError> {
    run_spur(req, true, |g, b, p, d| {
        run_spur_i0_from_basis(g, b, p, d, prepare_i0_cal(g)?)
    })
}

pub fn run_spur_i1_resid(req: &SpurRequest<'_>) -> Result<SpurI1Output, CoreError> {
    run_spur(req, true, run_spur_i1_from_basis)
}

pub fn run_spur_pipeline(req: &SpurPipelineRequest<'_>) -> Result<SpurPipelineOutput, CoreError> {
    let draws = resolve_draws(req.draws, req.n, req.q)?;
    if req.y.len() != req.n || req.y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "invalid y vector for SPUR pipeline",
        ));
    }
    if req.n_transform_vars == 0
        || req.transform_vars.len() != checked_len(&[req.n, req.n_transform_vars])?
        || req.transform_vars.iter().any(|v| !v.is_finite())
    {
        return Err(CoreError::invalid_input(
            "invalid transform variables for SPUR pipeline",
        ));
    }

    run_with_threads(req.nthreads, || {
        let design = prepare_resid_design(req.x_in, req.n, req.k_x, req.q)?;
        if design.len() / req.n < req.k_x {
            return Err(CoreError::invalid_input(
                "residual test design matrix is rank deficient",
            ));
        }
        let geom = UnitDiameterGeometry::for_spur(req.coords, req.n, req.d, req.metric)?;
        let (lbm, transformed_vars, whitening_rank) = if req.n <= basis::DENSE_EIGEN_LIMIT {
            let mut sigdm_lbm = geom.sigma_lbm_dm()?;
            // Solve the Brownian eigensystem once for both LBM inference and LBM-GLS whitening.
            let decomposition = basis::dense_eigen(&mut sigdm_lbm, req.n, req.n)?;
            drop(sigdm_lbm);
            let lbm = prepare_lbm_basis(
                &geom,
                select_leading_subspace(
                    &decomposition.values,
                    &decomposition.vectors,
                    None,
                    &geom,
                    req.q,
                )?,
            )?;
            let (transformed_vars, whitening_rank) = apply_lbmgls_eigen_with_rank(
                &decomposition,
                req.n,
                req.transform_vars,
                req.n_transform_vars,
            )?;
            drop(decomposition);
            (lbm, transformed_vars, whitening_rank)
        } else {
            let lbm = prepare_lbm_basis(&geom, select_lbm_leading_basis(&geom, req.q)?)?;
            let (transformed_vars, whitening_rank) = transform::run_lbmgls_whitening(
                &geom,
                req.transform_vars,
                req.n_transform_vars,
                Some(lbm.om_bm[0]),
            )?;
            (lbm, transformed_vars, whitening_rank)
        };

        let i0_cal = prepare_i0_cal(&geom)?;
        let diagnostics =
            |basis: &SpurBasis, design: Option<&[f64]>, i0_cal| -> Result<_, CoreError> {
                let p = prepare_y_projections(req.y, req.n, 1, &basis.basis_r, req.q, design)?;
                Ok((
                    run_spur_i0_from_basis(&geom, basis, &p, &draws, i0_cal)?,
                    run_spur_i1_from_basis(&geom, basis, &p, &draws)?,
                ))
            };
        let (i0, i1) = diagnostics(&lbm, None, i0_cal.clone())?;
        let resid = prepare_resid_basis(&geom, &design, req.q)?;
        let (i0resid, i1resid) = diagnostics(&resid, Some(&design), i0_cal)?;

        Ok(SpurPipelineOutput {
            i0,
            i1,
            i0resid,
            i1resid,
            transformed_vars,
            whitening_rank,
        })
    })?
}

#[cfg(test)]
mod tests;
