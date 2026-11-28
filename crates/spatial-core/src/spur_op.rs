//! Whole-operation 0.6.0 SPUR diagnostics, half-life confidence sets, and spatial transforms.

use crate::basis::{self, positive_eigen_threshold};
use crate::contract::{
    reject_mc_exact, spur_rank_cutoff_index, AdvisoryFlags, BasisKind, BasisMetadata,
    CalibrationStatus, DecayMeshSummary, DistanceUnits, DrawProvenance, RateUnits, TuningStatus,
};
use crate::covariance::{self, Kernel};
use crate::distance::{Metric, UnitDiameterGeometry};
use crate::mesh::DecayMesh;
use crate::rng::{draw_standard_normal_matrix, validate_and_normalize_draws, RngStream, MIN_TUNING_DRAWS};
use crate::threads::{is_serial, run_with_threads};
use crate::{checked_len, linalg, CoreError};
use rayon::prelude::*;

pub mod halflife;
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

/// Unit-diameter normalized SPUR geometry wrapping `UnitDiameterGeometry`.
pub(super) struct SpurGeometry<'a> {
    pub inner: UnitDiameterGeometry<'a>,
    n: usize,
}

impl<'a> SpurGeometry<'a> {
    fn from_coords(
        coords: &'a [f64],
        n: usize,
        d: usize,
        metric: Metric,
    ) -> Result<Self, CoreError> {
        if n < 2 {
            return Err(CoreError::invalid_input(
                "SPUR requires at least two observations",
            ));
        }
        let inner = UnitDiameterGeometry::new(coords, n, d, metric, true)?;
        Ok(Self { inner, n })
    }

    fn site_summary(&self) -> String {
        format!(
            "{} distinct locations, co-located-pair fraction {:.6}.",
            self.inner.distinct_locations(),
            self.inner.colocation_fraction
        )
    }

    fn sigma_lbm_dm(&self) -> Result<Vec<f64>, CoreError> {
        let mut matrix = self.inner.dense_brownian()?;
        double_demean(&mut matrix, self.n);
        Ok(matrix)
    }

    fn projected_kernels(
        &self,
        kernels: &[Kernel],
        mr: &[f64],
        q: usize,
    ) -> Result<Vec<Vec<f64>>, CoreError> {
        if kernels.is_empty() {
            return Ok(Vec::new());
        }
        let grid = covariance::project_kernels(self.n, &[mr], &[q], kernels, |i, j, ni, nj, tile| {
            self.inner.fill_tile_norm(i, j, ni, nj, tile);
        })?
        .remove(0);
        Ok(grid.chunks_exact(q * q).map(<[f64]>::to_vec).collect())
    }

    fn independence_limit(&self, mr: &[f64], q: usize) -> Result<Vec<f64>, CoreError> {
        covariance::independence_limit(self.inner.locations(), mr, q)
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
        if scale == 0.0 {
            return Ok(self
                .projected_kernels(&[Kernel::Brownian], mr, q)?
                .remove(0));
        }
        Ok(self.projected_omega_grid(&[scale], mr, q)?.remove(0))
    }

    fn projected_omega_grid(
        &self,
        scales: &[f64],
        mr: &[f64],
        q: usize,
    ) -> Result<Vec<Vec<f64>>, CoreError> {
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
        let n = self.n;
        let mut sig = self.inner.dense_brownian()?;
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

/// Draw source specification for 0.6.0 canonical SPUR operations (`SpurTestRequest` supports
/// both supplied `emat` and core-owned `uint32` seeded ChaCha20 streams).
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

#[derive(Clone, Copy, Debug)]
pub struct SpurTestRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub y: &'a [f64],
    pub n_y: usize,
    pub x_in: Option<&'a [f64]>,
    pub k_x: usize,
    /// Row-major `(2q) x nrep` supplied draws when using the legacy 0.5.0 bridge shape.
    /// Null draws precede independent tuning draws.
    pub emat: &'a [f64],
    pub q: usize,
    pub nrep: usize,
    pub nthreads: Option<usize>,
}

/// Canonical 0.6.0 request supporting separate inference/tuning counts and core-owned RNG.
#[derive(Clone, Copy, Debug)]
pub struct SpurV06Request<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub y: &'a [f64],
    pub n_y: usize,
    pub x_in: Option<&'a [f64]>,
    pub k_x: usize,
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
    pub mesh_exceedances: Vec<usize>,
    pub max_exceedance_count: Vec<usize>,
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
    pub exceedance_count: Vec<usize>,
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
    pub basis_metadata: BasisMetadata,
    pub draw_provenance: DrawProvenance,
    pub diameter: f64,
    pub distance_units: DistanceUnits,
    pub rate_units: RateUnits,
    pub advisory_flags: AdvisoryFlags,
}

#[derive(Clone, Copy, Debug)]
pub struct SpurPipelineRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub y: &'a [f64],
    pub x_in: &'a [f64],
    pub k_x: usize,
    pub emat: &'a [f64],
    pub q: usize,
    pub nrep: usize,
    pub transform_vars: &'a [f64],
    pub n_transform_vars: usize,
    pub nthreads: Option<usize>,
}

/// Canonical 0.6.0 combined pipeline request supporting core-owned RNG and separate tuning draws.
#[derive(Clone, Copy, Debug)]
pub struct SpurPipelineV06Request<'a> {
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

fn double_demean(mat: &mut [f64], n: usize) {
    let mut col_means = vec![0.0_f64; n];
    for row in mat.chunks_exact(n) {
        for j in 0..n {
            col_means[j] += row[j];
        }
    }
    for m in &mut col_means {
        *m /= n as f64;
    }
    for row in mat.chunks_exact_mut(n) {
        let mut row_sum = 0.0_f64;
        for j in 0..n {
            row[j] -= col_means[j];
            row_sum += row[j];
        }
        let row_mean = row_sum / n as f64;
        for v in row.iter_mut() {
            *v -= row_mean;
        }
    }
    symmetrize(mat, n);
}

fn symmetrize(mat: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            let avg = 0.5 * (mat[i * n + j] + mat[j * n + i]);
            mat[i * n + j] = avg;
            mat[j * n + i] = avg;
        }
    }
}

fn center_columns(out: &mut [f64], n: usize, q: usize) {
    let mut col_means = vec![0.0_f64; q];
    for row in out.chunks_exact(q) {
        for j in 0..q {
            col_means[j] += row[j];
        }
    }
    for m in &mut col_means {
        *m /= n as f64;
    }
    for row in out.chunks_exact_mut(q) {
        for j in 0..q {
            row[j] -= col_means[j];
        }
    }
}

fn residual_project_matrix(src: &[f64], qx: &[f64], n: usize, k_x: usize, q: usize) -> Vec<f64> {
    let mut qt_src = vec![0.0_f64; k_x * q];
    linalg::multiply(qx, src, &mut qt_src, k_x, n, q, true);
    let mut q_qt_src = vec![0.0_f64; n * q];
    linalg::multiply(qx, &qt_src, &mut q_qt_src, n, k_x, q, false);
    src.iter().zip(&q_qt_src).map(|(&s, &p)| s - p).collect()
}

/// Validate residual design via column-equilibrated thin SVD (`1e-10 * sigma_max`).
fn orthonormal_design_basis(x_in: &[f64], n: usize, k_x: usize) -> Result<(Vec<f64>, usize), CoreError> {
    if k_x == 0 || k_x >= n || x_in.len() != checked_len(&[n, k_x])? {
        return Err(CoreError::invalid_input(
            "invalid residual test design matrix dimensions",
        ));
    }
    if x_in.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "residual test design matrix must be finite",
        ));
    }
    let mut scaled = vec![0.0_f64; n * k_x];
    for j in 0..k_x {
        let max_abs = (0..n)
            .map(|i| x_in[i * k_x + j].abs())
            .fold(0.0_f64, f64::max);
        if !max_abs.is_finite() || max_abs == 0.0 {
            return Err(CoreError::invalid_input(
                "design matrix is rank-deficient; residual tests require full column rank",
            ));
        }
        for i in 0..n {
            scaled[i * k_x + j] = x_in[i * k_x + j] / max_abs;
        }
    }
    let svd = crate::preparation::thin_svd(&scaled, n, k_x, false)?;
    let rank = svd
        .s
        .iter()
        .take_while(|&&s| s > 1e-10 * svd.s[0])
        .count();
    if rank < k_x {
        return Err(CoreError::invalid_input(
            "design matrix is rank-deficient; residual tests require full column rank",
        ));
    }
    Ok((svd.u, rank))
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
    pub(super) shape: Vec<f64>,
    pub(super) sym_sqrt: Vec<f64>,
    pub(super) sym_inv_sqrt: Vec<f64>,
    pub(super) log_inv_sqrt_det: f64,
}

pub(super) fn factor_omega_spectral(raw: &[f64], q: usize) -> Result<SpectralFactor, CoreError> {
    let (shape, _) = normalize_trace_shape(raw, q)?;
    let mut work = shape.clone();
    let eigen = basis::dense_eigenpairs(&mut work, q, q)?;
    let lmax = eigen.values[0];
    if !lmax.is_finite() || lmax <= 0.0 {
        return Err(CoreError::degenerate(
            "SPUR covariance matrix is not positive definite",
        ));
    }
    let pd_floor = 4.0 * f64::EPSILON * lmax;
    for &lam in &eigen.values {
        if !lam.is_finite() || lam <= 0.0 || lam < pd_floor {
            if lam <= 0.0 {
                return Err(CoreError::degenerate(
                    "SPUR covariance matrix is not positive definite",
                ));
            }
            // Reject negative/zero eigenvalues; positive sub-roundoff eigenvalue also non-PD.
            if lam <= f64::EPSILON * lmax {
                return Err(CoreError::degenerate(
                    "SPUR covariance matrix is numerically singular",
                ));
            }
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

struct TuningEvaluator<'a> {
    q: usize,
    b_tune: usize,
    emat_tune: &'a [f64],
    e_sq: Vec<f64>,
    ref_factor: &'a SpectralFactor,
    cutoff_rank: usize,
}

impl<'a> TuningEvaluator<'a> {
    fn new(
        ref_factor: &'a SpectralFactor,
        emat_tune: &'a [f64],
        q: usize,
        b_tune: usize,
    ) -> Result<Self, CoreError> {
        let cutoff_rank = spur_rank_cutoff_index(b_tune, 20).ok_or_else(|| {
            CoreError::invalid_input("tuning draw count must be at least 19 for a finite 5% cutoff")
        })?;
        let mut e_sq = vec![0.0_f64; b_tune];
        for r in 0..q {
            let row = &emat_tune[r * b_tune..(r + 1) * b_tune];
            for k in 0..b_tune {
                e_sq[k] += row[k] * row[k];
            }
        }
        Ok(Self {
            q,
            b_tune,
            emat_tune,
            e_sq,
            ref_factor,
            cutoff_rank,
        })
    }

    fn eval_power(&self, om_a_raw: &[f64]) -> Result<f64, CoreError> {
        let q = self.q;
        let b = self.b_tune;
        let alt = factor_omega_spectral(om_a_raw, q)?;
        // Conservative zero-power rule if shape agrees with reference within 1e-12 (`spur.md` §5.2).
        if shape_frob_distance(&self.ref_factor.shape, &alt.shape) <= SHAPE_FROB_TOL {
            return Ok(0.0);
        }

        // Null draw statistic T(H_0^{1/2} e) = ||e||^2 / ||H_a^{-1/2} H_0^{1/2} e||^2
        // Alt  draw statistic T(H_a^{1/2} e) = ||H_0^{-1/2} H_a^{1/2} e||^2 / ||e||^2
        let mut m_null = vec![0.0_f64; q * q];
        let mut m_alt = vec![0.0_f64; q * q];
        linalg::multiply(
            &alt.sym_inv_sqrt,
            &self.ref_factor.sym_sqrt,
            &mut m_null,
            q,
            q,
            q,
            false,
        );
        linalg::multiply(
            &self.ref_factor.sym_inv_sqrt,
            &alt.sym_sqrt,
            &mut m_alt,
            q,
            q,
            q,
            false,
        );

        let mut qa_null = vec![0.0_f64; b];
        let mut q0_alt = vec![0.0_f64; b];
        let mut buf_a = vec![0.0_f64; q * TILE_COLS.min(b)];
        let mut buf_0 = vec![0.0_f64; q * TILE_COLS.min(b)];
        let mut tile_e = if b > TILE_COLS {
            vec![0.0_f64; q * TILE_COLS]
        } else {
            Vec::new()
        };

        for start in (0..b).step_by(TILE_COLS) {
            let cols = (b - start).min(TILE_COLS);
            let e_slice: &[f64] = if cols == b {
                &self.emat_tune[..q * cols]
            } else {
                for r in 0..q {
                    tile_e[r * cols..(r + 1) * cols]
                        .copy_from_slice(&self.emat_tune[r * b + start..r * b + start + cols]);
                }
                &tile_e[..q * cols]
            };
            linalg::multiply(&m_null, e_slice, &mut buf_a[..q * cols], q, q, cols, false);
            linalg::multiply(&m_alt, e_slice, &mut buf_0[..q * cols], q, q, cols, false);
            for r in 0..q {
                let ra = &buf_a[r * cols..(r + 1) * cols];
                let r0 = &buf_0[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    qa_null[start + c] += ra[c] * ra[c];
                    q0_alt[start + c] += r0[c] * r0[c];
                }
            }
        }

        let mut null_stats = vec![0.0_f64; b];
        for k in 0..b {
            null_stats[k] = self.e_sq[k] / qa_null[k];
        }
        // Same rank cutoff as inference: k = floor((B_tune + 1) / 20); strictly above cutoff.
        let cutoff = *null_stats
            .select_nth_unstable_by(b - self.cutoff_rank, f64::total_cmp)
            .1;
        let exceed = (0..b)
            .filter(|&k| (q0_alt[k] / self.e_sq[k]) > cutoff)
            .count();
        Ok((exceed as f64) / (b as f64))
    }
}

/// Bounded 0.6.0 strength search (`spec/0.6.0/spur.md` §5.2):
/// evaluates `w = 1.0`, `w = 0.5`, then up to 19 bisection midpoints (`<= 20` interior candidates).
fn bounded_strength_search(
    build_shape_and_power: impl Fn(f64) -> Result<f64, CoreError>,
) -> Result<(f64, f64, TuningStatus, usize), CoreError> {
    let mut evaluated: Vec<(f64, f64)> = Vec::with_capacity(TUNING_MAX_INTERIOR_CANDIDATES + 1);

    // 1. Evaluate w = 1.0 (exact strong endpoint) and w = 0.5.
    let p_1 = build_shape_and_power(1.0)?;
    evaluated.push((1.0, p_1));
    let p_05 = build_shape_and_power(0.5)?;
    evaluated.push((0.5, p_05));
    let mut interior_count = 1usize;

    let select_best = |cands: &[(f64, f64)]| -> (f64, f64) {
        *cands
            .iter()
            .min_by(|a, b| {
                (a.1 - 0.5)
                    .abs()
                    .total_cmp(&(b.1 - 0.5).abs())
                    .then_with(|| a.0.total_cmp(&b.0))
            })
            .expect("at least one positive candidate")
    };

    // 2. Check if any retained candidate already meets |power - 0.5| <= 0.01.
    let near: Vec<(f64, f64)> = evaluated
        .iter()
        .copied()
        .filter(|&(_, p)| (p - 0.5).abs() <= TUNING_POWER_TOL)
        .collect();
    if !near.is_empty() {
        let (w, pow) = select_best(&near);
        return Ok((w, pow, TuningStatus::TargetAttained, evaluated.len()));
    }

    // 3. Find adjacent sign bracket in { (0, 0.0), (0.5, p_05), (1.0, p_1) }.
    let bracket = if p_05 > 0.5 {
        Some((0.0_f64, 0.0_f64, 0.5_f64, p_05))
    } else if p_05 < 0.5 && p_1 > 0.5 {
        Some((0.5_f64, p_05, 1.0_f64, p_1))
    } else {
        None
    };

    let Some((mut w_lo, mut _p_lo, mut w_hi, mut _p_hi)) = bracket else {
        let (w, pow) = select_best(&evaluated);
        return Ok((w, pow, TuningStatus::NoEvaluatedBracket, evaluated.len()));
    };

    // 4. Arithmetic midpoint bisection within remaining interior budget.
    while interior_count < TUNING_MAX_INTERIOR_CANDIDATES {
        let w_mid = 0.5 * (w_lo + w_hi);
        if w_mid <= w_lo || w_mid >= w_hi {
            break;
        }
        let p_mid = build_shape_and_power(w_mid)?;
        evaluated.push((w_mid, p_mid));
        interior_count += 1;

        if (p_mid - 0.5).abs() <= TUNING_POWER_TOL {
            let (w, pow) = select_best(
                &evaluated
                    .iter()
                    .copied()
                    .filter(|&(_, p)| (p - 0.5).abs() <= TUNING_POWER_TOL)
                    .collect::<Vec<_>>(),
            );
            return Ok((w, pow, TuningStatus::TargetAttained, evaluated.len()));
        }
        if p_mid < 0.5 {
            w_lo = w_mid;
            _p_lo = p_mid;
        } else {
            w_hi = w_mid;
            _p_hi = p_mid;
        }
    }

    let (w, pow) = select_best(&evaluated);
    Ok((w, pow, TuningStatus::TargetToleranceNotMet, evaluated.len()))
}

fn select_leading_basis(
    sigdm: &[f64],
    geom: &SpurGeometry<'_>,
    q: usize,
) -> Result<(Vec<f64>, BasisMetadata, bool), CoreError> {
    let n = geom.n;
    let eigen = basis::symmetric_eigenpairs_with_op_size(sigdm, n, q, n)?;
    select_leading_subspace(&eigen.values, &eigen.vectors, eigen.next_value, eigen.used_partial_solver, geom)
}

fn select_leading_subspace(
    values: &[f64],
    vectors: &[f64],
    next: Option<f64>,
    used_partial_solver: bool,
    geom: &SpurGeometry<'_>,
) -> Result<(Vec<f64>, BasisMetadata, bool), CoreError> {
    let n = geom.n;
    let q = values.len();
    let lead = values[0];
    let pos_thresh = positive_eigen_threshold(lead, n);
    let rank_in_prefix = values.iter().take_while(|&&v| v > pos_thresh).count();
    if rank_in_prefix < q {
        return Err(CoreError::invalid_input("insufficient positive rank").with_message(format!(
            "SPUR covariance basis has insufficient positive rank for requested q={q}. Positive rank is {rank_in_prefix}. {}",
            geom.site_summary()
        )));
    }
    let blocks = basis::positive_blocks(values, next, n);
    if blocks.cutoff_tied {
        return Err(
            CoreError::tied("requested q splits a tied eigenspace").with_message(format!(
                "Requested q splits a tied eigenspace (q={q}). Choose q at an eigenvalue gap. {}",
                geom.site_summary()
            )),
        );
    }
    // No bespoke projector orientation (`orient_block` removed per 0.6.0 contract);
    // transpose leading eigenvectors cleanly into `n x q` row-major.
    let mut r = crate::zeroed(&[n, q], "SPUR directions")?;
    for (col_idx, vec_col) in vectors.chunks_exact(n).take(q).enumerate() {
        for (i, &val) in vec_col.iter().enumerate() {
            r[i * q + col_idx] = val;
        }
    }
    let (lb, total_pos, all_pos) = if blocks.more_positive {
        (q + 1, None, Some(false))
    } else if used_partial_solver {
        (q, Some(q), Some(true))
    } else {
        (q, Some(q), Some(true))
    };
    let meta = BasisMetadata {
        kind: BasisKind::Exact,
        q_requested: q,
        q_effective: q,
        positive_rank_lower_bound: lb,
        total_positive_rank: total_pos,
        all_positive_directions_used: all_pos,
        retained_tie_count: usize::from(blocks.tied),
    };
    Ok((r, meta, blocks.tied))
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
        let p_max = (0..q)
            .map(|r| p_mat[r * n_y + j].abs())
            .fold(0.0_f64, f64::max);
        if !p_max.is_finite() || p_max == 0.0 {
            return Err(
                CoreError::degenerate("projected SPUR response column has zero norm").with_message(
                    format!("projected SPUR response column {j} has zero norm"),
                ),
            );
        }
        let p_norm = p_max
            * (0..q)
                .map(|r| (p_mat[r * n_y + j] / p_max).powi(2))
                .sum::<f64>()
                .sqrt();
        if !p_norm.is_finite() || p_norm <= 1e-12 * y_norms[j] {
            return Err(
                CoreError::degenerate("projected SPUR response column is indistinguishable from zero")
                    .with_message(format!(
                        "projected SPUR response column {j} is indistinguishable from zero"
                    )),
            );
        }
    }
    Ok(p_mat)
}

fn offset_response_column(
    y: &[f64],
    n_y: usize,
    j: usize,
    col: &mut [f64],
) -> Result<f64, CoreError> {
    let (min, max) = y
        .chunks_exact(n_y)
        .map(|row| row[j])
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    if min == max {
        return Err(CoreError::degenerate(
            "response Y has zero variation; SPUR inference requires non-constant Y",
        ));
    }
    let anchor = min.midpoint(max);
    for (value, row) in col.iter_mut().zip(y.chunks_exact(n_y)) {
        *value = row[j] - anchor;
    }
    Ok(anchor)
}

pub(super) fn prepare_y_projections(
    y: &[f64],
    n: usize,
    n_y: usize,
    basis_r: &[f64],
    q: usize,
) -> Result<Vec<f64>, CoreError> {
    if n_y == 0 || y.len() != checked_len(&[n, n_y])? {
        return Err(CoreError::invalid_input("invalid response Y dimensions"));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input("response Y values must be finite"));
    }
    let mut y_dm = vec![0.0; y.len()];
    let mut col = vec![0.0; n];
    for j in 0..n_y {
        offset_response_column(y, n_y, j, &mut col)?;
        let scale = col.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        for (row, value) in y_dm.chunks_exact_mut(n_y).zip(&col) {
            row[j] = value / scale;
        }
    }
    center_columns(&mut y_dm, n, n_y);
    let y_dm_norm: Vec<_> = (0..n_y)
        .map(|j| {
            y_dm.chunks_exact(n_y)
                .map(|row| row[j].powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    project_scaled_y_cols(&y_dm, &y_dm_norm, n, n_y, basis_r, q)
}

fn prepare_residual_y_projections(
    y: &[f64],
    n: usize,
    n_y: usize,
    basis_r: &[f64],
    design: &ResidDesign,
    q: usize,
) -> Result<Vec<f64>, CoreError> {
    if n_y == 0 || y.len() != checked_len(&[n, n_y])? {
        return Err(CoreError::invalid_input("invalid response Y dimensions"));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input("response Y values must be finite"));
    }
    let mut y_res = vec![0.0_f64; n * n_y];
    let mut y_res_norm = vec![0.0_f64; n_y];
    let mut col = vec![0.0_f64; n];
    let max_constant_residual = design
        .constant_residual
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let k_x = design.qx.len() / n;

    for j in 0..n_y {
        let anchor = offset_response_column(y, n_y, j, &mut col)?;
        let scale = col
            .iter()
            .map(|v| v.abs())
            .fold(anchor.abs() * max_constant_residual, f64::max);
        for v in &mut col {
            *v /= scale;
        }
        for (value, constant) in col.iter_mut().zip(&design.constant_residual) {
            *value += (anchor * constant) / scale;
        }
        let col_norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        let u_once = residual_project_matrix(&col, &design.qx, n, k_x, 1);
        let u = residual_project_matrix(&u_once, &design.qx, n, k_x, 1);
        let u_max = u.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !u_max.is_finite() || u_max == 0.0 {
            return Err(CoreError::degenerate(
                "residualized response Y has zero variation; SPUR inference requires variation orthogonal to X",
            ));
        }
        let u_norm = u_max * u.iter().map(|v| (v / u_max).powi(2)).sum::<f64>().sqrt();
        let allowance = if design.constant_residual.is_empty() {
            0.0
        } else {
            (8.0 * f64::EPSILON * anchor.abs() / scale) * (n as f64).sqrt()
        };
        if !u_norm.is_finite() || u_norm <= 1e-12 * col_norm + allowance {
            return Err(CoreError::degenerate(
                "residualized response Y has zero variation; SPUR inference requires variation orthogonal to X",
            ));
        }
        for i in 0..n {
            y_res[i * n_y + j] = u[i] / u_max;
        }
        y_res_norm[j] = u_norm / u_max;
    }

    project_scaled_y_cols(&y_res, &y_res_norm, n, n_y, basis_r, q)
}

fn eval_sim_lr_ratio(
    om_null: &SpectralFactor,
    ho_ref: &SpectralFactor,
    ha_alt: &SpectralFactor,
    emat: &[f64],
    q: usize,
    nrep: usize,
) -> Vec<f64> {
    // Draw coloring: Z_b = H_null^{1/2} E_b (unique symmetric square root!).
    // Test statistic: T(Z_b) = ||H_ref^{-1/2} H_null^{1/2} E_b||^2 / ||H_alt^{-1/2} H_null^{1/2} E_b||^2.
    let mut a_ho = vec![0.0_f64; q * q];
    let mut a_ha = vec![0.0_f64; q * q];
    linalg::multiply(
        &ho_ref.sym_inv_sqrt,
        &om_null.sym_sqrt,
        &mut a_ho,
        q,
        q,
        q,
        false,
    );
    linalg::multiply(
        &ha_alt.sym_inv_sqrt,
        &om_null.sym_sqrt,
        &mut a_ha,
        q,
        q,
        q,
        false,
    );

    let mut lr_ho = vec![0.0_f64; nrep];
    let mut tile_e = if nrep > TILE_COLS {
        vec![0.0_f64; q * TILE_COLS]
    } else {
        Vec::new()
    };
    let mut buf_ho = vec![0.0_f64; q * TILE_COLS.min(nrep)];
    let mut buf_ha = vec![0.0_f64; q * TILE_COLS.min(nrep)];
    let mut q_ho = vec![0.0_f64; TILE_COLS.min(nrep)];
    let mut q_ha = vec![0.0_f64; TILE_COLS.min(nrep)];

    for start in (0..nrep).step_by(TILE_COLS) {
        let cols = (nrep - start).min(TILE_COLS);
        let e_slice: &[f64] = if cols == nrep {
            &emat[..q * cols]
        } else {
            for r in 0..q {
                tile_e[r * cols..(r + 1) * cols]
                    .copy_from_slice(&emat[r * nrep + start..r * nrep + start + cols]);
            }
            &tile_e[..q * cols]
        };
        linalg::multiply(&a_ho, e_slice, &mut buf_ho[..q * cols], q, q, cols, false);
        linalg::multiply(&a_ha, e_slice, &mut buf_ha[..q * cols], q, q, cols, false);
        q_ho[..cols].fill(0.0);
        q_ha[..cols].fill(0.0);
        for r in 0..q {
            let rho = &buf_ho[r * cols..(r + 1) * cols];
            let rha = &buf_ha[r * cols..(r + 1) * cols];
            for c in 0..cols {
                q_ho[c] += rho[c] * rho[c];
                q_ha[c] += rha[c] * rha[c];
            }
        }
        for c in 0..cols {
            lr_ho[start + c] = q_ho[c] / q_ha[c];
        }
    }
    lr_ho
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

fn resolve_draws(draws: SpurDraws<'_>, n: usize, q: usize) -> Result<PreparedDraws, CoreError> {
    if q < 2 || q >= n {
        return Err(CoreError::invalid_input("invalid SPUR dimension").with_message(format!(
            "SPUR inference requires 2 <= q < n (requested q={q}, n={n}); q = 1 has no covariance-shape information"
        )));
    }
    match draws {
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
            let inf = draw_standard_normal_matrix(q, b_inf, seed, RngStream::SpurInference)?;
            let tune = draw_standard_normal_matrix(q, b_tune, seed, RngStream::SpurTuning)?;
            Ok(PreparedDraws {
                inf,
                b_inf,
                tune,
                b_tune,
                provenance: DrawProvenance {
                    source_is_seeded: true,
                    seed: Some(seed),
                    b_inference: b_inf,
                    b_tuning: Some(b_tune),
                },
            })
        }
        SpurDraws::SuppliedCombined { emat, nrep } => {
            if nrep < MIN_TUNING_DRAWS {
                return Err(CoreError::invalid_input(
                    "supplied combined draw count nrep must be at least 19",
                ));
            }
            let expected = checked_len(&[2, q, nrep])?;
            if emat.len() != expected {
                return Err(CoreError::invalid_input(
                    "emat has wrong dimensions for (2*q) x nrep",
                ));
            }
            let (raw_inf, raw_tune) = emat.split_at(q * nrep);
            let (inf, _) =
                validate_and_normalize_draws(raw_inf, q, nrep, 1, "SPUR inference draws")?;
            let (tune, _) = validate_and_normalize_draws(
                raw_tune,
                q,
                nrep,
                MIN_TUNING_DRAWS,
                "SPUR tuning draws",
            )?;
            Ok(PreparedDraws {
                inf,
                b_inf: nrep,
                tune,
                b_tune: nrep,
                provenance: DrawProvenance {
                    source_is_seeded: false,
                    seed: None,
                    b_inference: nrep,
                    b_tuning: Some(nrep),
                },
            })
        }
        SpurDraws::SuppliedSeparate {
            emat_inf,
            b_inf,
            emat_tune,
            b_tune,
        } => {
            let (inf, _) =
                validate_and_normalize_draws(emat_inf, q, b_inf, 1, "SPUR inference draws")?;
            let (tune, _) = validate_and_normalize_draws(
                emat_tune,
                q,
                b_tune,
                MIN_TUNING_DRAWS,
                "SPUR tuning draws",
            )?;
            Ok(PreparedDraws {
                inf,
                b_inf,
                tune,
                b_tune,
                provenance: DrawProvenance {
                    source_is_seeded: false,
                    seed: None,
                    b_inference: b_inf,
                    b_tuning: Some(b_tune),
                },
            })
        }
    }
}

fn base_advisories(meta: &BasisMetadata) -> AdvisoryFlags {
    let mut flags = AdvisoryFlags::empty();
    if meta.q_effective >= 40 {
        flags.insert(AdvisoryFlags::LARGE_Q);
    }
    if meta.all_positive_directions_used == Some(true) {
        flags.insert(AdvisoryFlags::ALL_POSITIVE_DIRECTIONS);
    }
    flags
}

#[allow(clippy::too_many_arguments)]
fn run_spur_i0_from_basis(
    geom: &SpurGeometry<'_>,
    meta: BasisMetadata,
    tied: bool,
    mr: &[f64],
    om_bm: &[f64],
    p_mat: &[f64],
    n_y: usize,
    draws: &PreparedDraws,
) -> Result<SpurI0Output, CoreError> {
    let q = meta.q_effective;
    let floor = geom.inner.colocation_fraction;
    if floor > RHO_I0_MAX {
        return Err(
            CoreError::calibration("I(0) null is infeasible").with_message(format!(
                "I(0) null requires a co-located-pair fraction at or below 0.03. {}",
                geom.site_summary()
            )),
        );
    }

    // Build I(0) nuisance mesh (`f == 0.03` exact-limit-only, `f < 0.03` unified `1.10` mesh).
    let mesh = if floor == RHO_I0_MAX {
        DecayMesh::exact_limit_only(&geom.inner, RHO_I0_MAX)
    } else {
        DecayMesh::build(&geom.inner, RHO_I0_MAX, true)?
    };
    let mut advisories = base_advisories(&meta);
    if mesh.summary.calibration_status == CalibrationStatus::ExactLimitOnly {
        advisories.insert(AdvisoryFlags::EXACT_LIMIT_ONLY);
    } else {
        advisories.insert(AdvisoryFlags::FINITE_MESH_CALIBRATION);
    }

    // Reference correlation rho* = 0.001 (fallback to exact K(infinity) if f >= 0.001).
    let (c_star_norm, c_star_phys, ref_is_inf) = if floor < RHO_I0_REF {
        let cal_star = crate::calibration::calibrate_geometry(&geom.inner, RHO_I0_REF)?;
        (cal_star.c_norm, cal_star.c_phys, false)
    } else {
        (f64::INFINITY, f64::INFINITY, true)
    };
    let om_star = geom.projected_omega_from_mr(c_star_norm, mr, q)?;
    let ho_f = factor_omega_spectral(&om_star, q)?;
    let bm_f = factor_omega_spectral(om_bm, q)?;

    // Check pre-tuning shape equivalence between reference H* and Brownian H_B (`spur.md` §7).
    if shape_frob_distance(&ho_f.shape, &bm_f.shape) <= SHAPE_FROB_TOL {
        advisories.insert(AdvisoryFlags::UNINFORMATIVE_WITHIN_PROFILE);
        let m_pts = mesh.total_points();
        let mesh_is_exact: Vec<bool> = (0..mesh.rates_norm.len())
            .map(|_| false)
            .chain(std::iter::once(true))
            .collect();
        return Ok(SpurI0Output {
            lr: vec![f64::NAN; n_y],
            pvalue: vec![1.0; n_y],
            cvalue: vec![f64::INFINITY; 3],
            ha_param: f64::NAN,
            best_tuning_power: None,
            all_directions: meta.all_positive_directions_used.unwrap_or(false),
            pvalue_mat: vec![1.0; m_pts * n_y],
            cvalue_mat: vec![f64::INFINITY; m_pts * 3],
            rho_grid: mesh.achieved_avc.clone(),
            tied,
            mesh_rates_norm: mesh.rates_norm,
            mesh_rates_phys: mesh.rates_phys,
            mesh_is_exact_limit: mesh_is_exact,
            mesh_exceedances: vec![draws.b_inf; m_pts * n_y],
            max_exceedance_count: vec![draws.b_inf; n_y],
            reject_10: vec![false; n_y],
            reject_05: vec![false; n_y],
            reject_01: vec![false; n_y],
            worst_mesh_index: vec![0; n_y],
            alternative_strength: f64::NAN,
            reference_c_star_norm: c_star_norm,
            reference_c_star_phys: c_star_phys,
            reference_is_exact_limit: ref_is_inf,
            calibration_status: CalibrationStatus::UninformativeWithinProfile,
            tuning_status: TuningStatus::UninformativeWithinProfile,
            tuning_candidates_evaluated: 0,
            basis_metadata: meta,
            draw_provenance: draws.provenance,
            mesh_summary: mesh.summary,
            advisory_flags: advisories,
        });
    }

    // 20-candidate bounded strength tuning on H_{0,a}(w) = (1 - w) H* + w H_B.
    let tuner = TuningEvaluator::new(&ho_f, &draws.tune, q, draws.b_tune)?;
    let mix_shape = |w: f64| -> Vec<f64> {
        ho_f.shape
            .iter()
            .zip(&bm_f.shape)
            .map(|(&h0, &hb)| (1.0 - w) * h0 + w * hb)
            .collect()
    };
    let (w_a, tune_power, tune_status, tune_evals) =
        bounded_strength_search(|w| tuner.eval_power(&mix_shape(w)))?;

    if tune_power < TUNING_LOW_POWER_WARN {
        advisories.insert(AdvisoryFlags::LOW_TUNING_POWER);
    }
    if tune_status != TuningStatus::TargetAttained {
        advisories.insert(AdvisoryFlags::REFERENCE_POWER_UNATTAINED);
    }

    let om_ha = mix_shape(w_a);
    let ha_f = factor_omega_spectral(&om_ha, q)?;
    let lr = eval_observed_lr(&ho_f, &ha_f, p_mat, q, n_y)?;

    // Build nuisance covariances across finite mesh + K(infinity).
    let mut om_grid = if mesh.rates_norm.is_empty() {
        Vec::new()
    } else {
        geom.projected_omega_grid(&mesh.rates_norm, mr, q)?
    };
    om_grid.push(geom.independence_limit(mr, q)?);
    let mesh_is_exact: Vec<bool> = (0..mesh.rates_norm.len())
        .map(|_| false)
        .chain(std::iter::once(true))
        .collect();

    let eval_grid_point = |omega: &Vec<f64>| -> Result<(Vec<f64>, Vec<usize>, Vec<f64>), CoreError> {
        let null_f = factor_omega_spectral(omega, q)?;
        let mut lr_ho = eval_sim_lr_ratio(&null_f, &ho_f, &ha_f, &draws.inf, q, draws.b_inf);
        let counts: Vec<usize> = lr
            .iter()
            .map(|&obs_lr| monte_carlo_count_ge(&lr_ho, obs_lr))
            .collect();
        let pvals: Vec<f64> = counts
            .iter()
            .map(|&cnt| (cnt + 1) as f64 / (draws.b_inf + 1) as f64)
            .collect();
        let cvs = monte_carlo_cutoffs(&mut lr_ho);
        Ok((cvs, counts, pvals))
    };

    let grid_results: Vec<(Vec<f64>, Vec<usize>, Vec<f64>)> = if is_serial() {
        om_grid
            .iter()
            .map(eval_grid_point)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        om_grid
            .par_iter()
            .map(eval_grid_point)
            .collect::<Result<Vec<_>, _>>()?
    };

    let m_pts = grid_results.len();
    let mut cvalue_mat = vec![0.0_f64; m_pts * 3];
    let mut pvalue_mat = vec![0.0_f64; m_pts * n_y];
    let mut mesh_exceedances = vec![0usize; m_pts * n_y];
    let mut cvalue = vec![f64::NEG_INFINITY; 3];
    let mut pvalue = vec![0.0_f64; n_y];
    let mut max_exceedance_count = vec![0usize; n_y];
    let mut worst_mesh_index = vec![0usize; n_y];

    for (ir, (cvs, counts, pvals)) in grid_results.into_iter().enumerate() {
        for k in 0..3 {
            cvalue_mat[ir * 3 + k] = cvs[k];
            if cvs[k] > cvalue[k] {
                cvalue[k] = cvs[k];
            }
        }
        for j in 0..n_y {
            mesh_exceedances[ir * n_y + j] = counts[j];
            pvalue_mat[ir * n_y + j] = pvals[j];
            if ir == 0 || counts[j] > max_exceedance_count[j] {
                max_exceedance_count[j] = counts[j];
                pvalue[j] = pvals[j];
                worst_mesh_index[j] = ir;
            }
        }
    }

    let reject_01: Vec<bool> = max_exceedance_count
        .iter()
        .map(|&cnt| reject_mc_exact(cnt, draws.b_inf, 1, 100))
        .collect();
    let reject_05: Vec<bool> = max_exceedance_count
        .iter()
        .map(|&cnt| reject_mc_exact(cnt, draws.b_inf, 1, 20))
        .collect();
    let reject_10: Vec<bool> = max_exceedance_count
        .iter()
        .map(|&cnt| reject_mc_exact(cnt, draws.b_inf, 1, 10))
        .collect();

    Ok(SpurI0Output {
        lr,
        pvalue,
        cvalue,
        ha_param: w_a,
        best_tuning_power: Some(tune_power),
        all_directions: meta.all_positive_directions_used.unwrap_or(false),
        pvalue_mat,
        cvalue_mat,
        rho_grid: mesh.achieved_avc.clone(),
        tied,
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
        reference_is_exact_limit: ref_is_inf,
        calibration_status: mesh.summary.calibration_status,
        tuning_status: tune_status,
        tuning_candidates_evaluated: tune_evals,
        basis_metadata: meta,
        draw_provenance: draws.provenance,
        mesh_summary: mesh.summary,
        advisory_flags: advisories,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_spur_i1_from_basis(
    geom: &SpurGeometry<'_>,
    meta: BasisMetadata,
    tied: bool,
    mr: &[f64],
    om_ho: &[f64],
    p_mat: &[f64],
    n_y: usize,
    draws: &PreparedDraws,
) -> Result<SpurI1Output, CoreError> {
    let q = meta.q_effective;
    let mut advisories = base_advisories(&meta);
    let ho_f = factor_omega_spectral(om_ho, q)?;

    // Contrast-scaled decay anchor: c_ref = n / (2 * tr(Omega_B)) (`spur.md` §3).
    let tr_omega_b: f64 = (0..q).map(|i| om_ho[i * q + i]).sum();
    if !tr_omega_b.is_finite() || tr_omega_b <= 0.0 {
        return Err(CoreError::degenerate(
            "SPUR Brownian covariance has non-positive trace",
        ));
    }
    let c_ref_norm = (geom.n as f64) / (2.0 * tr_omega_b);
    let c_ref_phys = geom.inner.rate_to_physical(c_ref_norm);

    let omega_at_w = |w: f64| -> Result<(Vec<f64>, f64, bool), CoreError> {
        if w >= 1.0 {
            Ok((geom.independence_limit(mr, q)?, f64::INFINITY, true))
        } else {
            let c_w = c_ref_norm * (w / (1.0 - w));
            if !c_w.is_finite() {
                Ok((geom.independence_limit(mr, q)?, f64::INFINITY, true))
            } else {
                Ok((geom.projected_omega_from_mr(c_w, mr, q)?, c_w, false))
            }
        }
    };

    let tuner = TuningEvaluator::new(&ho_f, &draws.tune, q, draws.b_tune)?;
    let (w_a, tune_power, tune_status, tune_evals) = bounded_strength_search(|w| {
        let (om_w, _, _) = omega_at_w(w)?;
        tuner.eval_power(&om_w)
    })?;

    if tune_power < TUNING_LOW_POWER_WARN {
        advisories.insert(AdvisoryFlags::LOW_TUNING_POWER);
    }
    if tune_status != TuningStatus::TargetAttained {
        advisories.insert(AdvisoryFlags::REFERENCE_POWER_UNATTAINED);
    }

    let (om_ha, c_a_norm, alt_is_inf) = omega_at_w(w_a)?;
    let c_a_phys = if alt_is_inf {
        f64::INFINITY
    } else {
        geom.inner.rate_to_physical(c_a_norm)
    };
    let achieved_avc = if alt_is_inf {
        Some(geom.inner.colocation_fraction)
    } else {
        Some(crate::calibration::avg_correlation_geometry(
            &geom.inner,
            c_a_norm,
        ))
    };

    let ha_f = factor_omega_spectral(&om_ha, q)?;
    let lr = eval_observed_lr(&ho_f, &ha_f, p_mat, q, n_y)?;

    // Check uninformative equivalence for the finally selected pair (`spur.md` §7).
    if shape_frob_distance(&ho_f.shape, &ha_f.shape) <= SHAPE_FROB_TOL {
        advisories.insert(AdvisoryFlags::UNINFORMATIVE_WITHIN_PROFILE);
        return Ok(SpurI1Output {
            lr,
            pvalue: vec![1.0; n_y],
            cvalue: vec![f64::INFINITY; 3],
            ha_param: w_a,
            best_tuning_power: Some(tune_power),
            all_directions: meta.all_positive_directions_used.unwrap_or(false),
            tied,
            exceedance_count: vec![draws.b_inf; n_y],
            reject_10: vec![false; n_y],
            reject_05: vec![false; n_y],
            reject_01: vec![false; n_y],
            alternative_strength: w_a,
            c_ref_norm,
            c_ref_phys,
            c_a_norm,
            c_a_phys,
            achieved_avc,
            alternative_is_exact_limit: alt_is_inf,
            calibration_status: CalibrationStatus::UninformativeWithinProfile,
            tuning_status: TuningStatus::UninformativeWithinProfile,
            tuning_candidates_evaluated: tune_evals,
            basis_metadata: meta,
            draw_provenance: draws.provenance,
            diameter: geom.inner.diameter,
            distance_units: geom.inner.metric().distance_units(),
            rate_units: geom.inner.metric().rate_units(),
            advisory_flags: advisories,
        });
    }

    let mut lr_ho = eval_sim_lr_ratio(&ho_f, &ho_f, &ha_f, &draws.inf, q, draws.b_inf);
    let exceedance_count: Vec<usize> = lr
        .iter()
        .map(|&obs_lr| monte_carlo_count_ge(&lr_ho, obs_lr))
        .collect();
    let pvalue: Vec<f64> = exceedance_count
        .iter()
        .map(|&cnt| (cnt + 1) as f64 / (draws.b_inf + 1) as f64)
        .collect();
    let cvalue = monte_carlo_cutoffs(&mut lr_ho);
    let reject_01: Vec<bool> = exceedance_count
        .iter()
        .map(|&cnt| reject_mc_exact(cnt, draws.b_inf, 1, 100))
        .collect();
    let reject_05: Vec<bool> = exceedance_count
        .iter()
        .map(|&cnt| reject_mc_exact(cnt, draws.b_inf, 1, 20))
        .collect();
    let reject_10: Vec<bool> = exceedance_count
        .iter()
        .map(|&cnt| reject_mc_exact(cnt, draws.b_inf, 1, 10))
        .collect();

    Ok(SpurI1Output {
        lr,
        pvalue,
        cvalue,
        ha_param: w_a,
        best_tuning_power: Some(tune_power),
        all_directions: meta.all_positive_directions_used.unwrap_or(false),
        tied,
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
        calibration_status: CalibrationStatus::FiniteGrid,
        tuning_status: tune_status,
        tuning_candidates_evaluated: tune_evals,
        basis_metadata: meta,
        draw_provenance: draws.provenance,
        diameter: geom.inner.diameter,
        distance_units: geom.inner.metric().distance_units(),
        rate_units: geom.inner.metric().rate_units(),
        advisory_flags: advisories,
    })
}

fn prepare_lbm_basis(
    sigdm_bm: &[f64],
    geom: &SpurGeometry<'_>,
    q: usize,
) -> Result<(Vec<f64>, BasisMetadata, bool, Vec<f64>, Vec<f64>), CoreError> {
    let (basis_r, meta, tied) = select_leading_basis(sigdm_bm, geom, q)?;
    prepare_lbm_projections(basis_r, meta, tied, geom, q)
}

fn prepare_lbm_projections(
    basis_r: Vec<f64>,
    meta: BasisMetadata,
    tied: bool,
    geom: &SpurGeometry<'_>,
    q: usize,
) -> Result<(Vec<f64>, BasisMetadata, bool, Vec<f64>, Vec<f64>), CoreError> {
    let mut mr = basis_r.clone();
    center_columns(&mut mr, geom.n, q);
    let om_bm = geom
        .projected_kernels(&[Kernel::Brownian], &mr, q)?
        .remove(0);
    Ok((basis_r, meta, tied, mr, om_bm))
}

struct ResidBasis {
    basis_r: Vec<f64>,
    meta: BasisMetadata,
    tied: bool,
    mr: Vec<f64>,
    om_bm: Vec<f64>,
    design: ResidDesign,
}

struct ResidDesign {
    qx: Vec<f64>,
    constant_residual: Vec<f64>,
}

fn prepare_resid_design(
    x_in: &[f64],
    n: usize,
    k_x: usize,
    q: usize,
) -> Result<ResidDesign, CoreError> {
    let (qx, rank) = orthonormal_design_basis(x_in, n, k_x)?;
    if q > n - rank {
        return Err(
            CoreError::invalid_input("q exceeds residual dimension").with_message(format!(
                "q={q} cannot exceed residual degrees of freedom (n - rank(X) = {})",
                n - rank
            )),
        );
    }
    let unit_constant = vec![(n as f64).sqrt().recip(); n];
    let unit_once = residual_project_matrix(&unit_constant, &qx, n, k_x, 1);
    let mut constant_residual = residual_project_matrix(&unit_once, &qx, n, k_x, 1);
    let norm_sq = constant_residual.iter().map(|v| v * v).sum::<f64>();
    let bound = 64.0 * f64::EPSILON * (rank.max(1) as f64);
    if norm_sq.sqrt() > bound {
        return Err(CoreError::invalid_input(
            "SPUR residual tests require a design spanning a constant vector",
        ));
    }
    if norm_sq <= (8.0 * f64::EPSILON).powi(2) {
        constant_residual.clear();
    } else {
        for value in &mut constant_residual {
            *value *= (n as f64).sqrt();
        }
    }
    Ok(ResidDesign {
        qx,
        constant_residual,
    })
}

fn prepare_resid_basis(
    geom: &SpurGeometry<'_>,
    design: ResidDesign,
    q: usize,
) -> Result<ResidBasis, CoreError> {
    let n = geom.n;
    let k_x = design.qx.len() / n;
    let sigdm_bm = geom.residual_sigma_bm(&design.qx, k_x)?;
    let (basis_r, meta, tied) = select_leading_basis(&sigdm_bm, geom, q)?;
    let mr = residual_project_matrix(&basis_r, &design.qx, n, k_x, q);
    let mut sig_r = vec![0.0_f64; n * q];
    linalg::multiply(&sigdm_bm, &basis_r, &mut sig_r, n, n, q, false);
    let mut om_bm = vec![0.0_f64; q * q];
    linalg::multiply(&basis_r, &sig_r, &mut om_bm, q, n, q, true);
    symmetrize(&mut om_bm, q);
    Ok(ResidBasis {
        basis_r,
        meta,
        tied,
        mr,
        om_bm,
        design,
    })
}

pub fn run_spur_i0_v06(req: &SpurV06Request<'_>) -> Result<SpurI0Output, CoreError> {
    let draws = resolve_draws(req.draws, req.n, req.q)?;
    run_with_threads(req.nthreads, || {
        let geom = SpurGeometry::from_coords(req.coords, req.n, req.d, req.metric)?;
        let (basis_r, meta, tied, mr, om_bm) =
            prepare_lbm_basis(&geom.sigma_lbm_dm()?, &geom, req.q)?;
        let p_mat = prepare_y_projections(req.y, req.n, req.n_y, &basis_r, req.q)?;
        run_spur_i0_from_basis(&geom, meta, tied, &mr, &om_bm, &p_mat, req.n_y, &draws)
    })?
}

pub fn run_spur_i1_v06(req: &SpurV06Request<'_>) -> Result<SpurI1Output, CoreError> {
    let draws = resolve_draws(req.draws, req.n, req.q)?;
    run_with_threads(req.nthreads, || {
        let geom = SpurGeometry::from_coords(req.coords, req.n, req.d, req.metric)?;
        let (basis_r, meta, tied, mr, om_bm) =
            prepare_lbm_basis(&geom.sigma_lbm_dm()?, &geom, req.q)?;
        let p_mat = prepare_y_projections(req.y, req.n, req.n_y, &basis_r, req.q)?;
        run_spur_i1_from_basis(&geom, meta, tied, &mr, &om_bm, &p_mat, req.n_y, &draws)
    })?
}

pub fn run_spur_i0_resid_v06(req: &SpurV06Request<'_>) -> Result<SpurI0Output, CoreError> {
    let draws = resolve_draws(req.draws, req.n, req.q)?;
    let x_in = req
        .x_in
        .ok_or_else(|| CoreError::invalid_input("residual test requires X_in design matrix"))?;
    run_with_threads(req.nthreads, || {
        let design = prepare_resid_design(x_in, req.n, req.k_x, req.q)?;
        let geom = SpurGeometry::from_coords(req.coords, req.n, req.d, req.metric)?;
        let resid = prepare_resid_basis(&geom, design, req.q)?;
        let p_mat = prepare_residual_y_projections(
            req.y,
            req.n,
            req.n_y,
            &resid.basis_r,
            &resid.design,
            req.q,
        )?;
        run_spur_i0_from_basis(
            &geom,
            resid.meta,
            resid.tied,
            &resid.mr,
            &resid.om_bm,
            &p_mat,
            req.n_y,
            &draws,
        )
    })?
}

pub fn run_spur_i1_resid_v06(req: &SpurV06Request<'_>) -> Result<SpurI1Output, CoreError> {
    let draws = resolve_draws(req.draws, req.n, req.q)?;
    let x_in = req
        .x_in
        .ok_or_else(|| CoreError::invalid_input("residual test requires X_in design matrix"))?;
    run_with_threads(req.nthreads, || {
        let design = prepare_resid_design(x_in, req.n, req.k_x, req.q)?;
        let geom = SpurGeometry::from_coords(req.coords, req.n, req.d, req.metric)?;
        let resid = prepare_resid_basis(&geom, design, req.q)?;
        let p_mat = prepare_residual_y_projections(
            req.y,
            req.n,
            req.n_y,
            &resid.basis_r,
            &resid.design,
            req.q,
        )?;
        run_spur_i1_from_basis(
            &geom,
            resid.meta,
            resid.tied,
            &resid.mr,
            &resid.om_bm,
            &p_mat,
            req.n_y,
            &draws,
        )
    })?
}

fn to_v06<'a>(req: &'a SpurTestRequest<'a>) -> SpurV06Request<'a> {
    SpurV06Request {
        coords: req.coords,
        n: req.n,
        d: req.d,
        metric: req.metric,
        y: req.y,
        n_y: req.n_y,
        x_in: req.x_in,
        k_x: req.k_x,
        draws: SpurDraws::SuppliedCombined {
            emat: req.emat,
            nrep: req.nrep,
        },
        q: req.q,
        nthreads: req.nthreads,
    }
}

pub fn run_spur_i0(req: &SpurTestRequest<'_>) -> Result<SpurI0Output, CoreError> {
    run_spur_i0_v06(&to_v06(req))
}

pub fn run_spur_i1(req: &SpurTestRequest<'_>) -> Result<SpurI1Output, CoreError> {
    run_spur_i1_v06(&to_v06(req))
}

pub fn run_spur_i0_resid(req: &SpurTestRequest<'_>) -> Result<SpurI0Output, CoreError> {
    run_spur_i0_resid_v06(&to_v06(req))
}

pub fn run_spur_i1_resid(req: &SpurTestRequest<'_>) -> Result<SpurI1Output, CoreError> {
    run_spur_i1_resid_v06(&to_v06(req))
}

pub fn run_spur_pipeline_v06(
    req: &SpurPipelineV06Request<'_>,
) -> Result<SpurPipelineOutput, CoreError> {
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
        let geom = SpurGeometry::from_coords(req.coords, req.n, req.d, req.metric)?;
        let mut sigdm_lbm = geom.sigma_lbm_dm()?;
        let (basis_lbm, meta_lbm, tied_lbm, mr_lbm, om_lbm) =
            prepare_lbm_basis(&sigdm_lbm, &geom, req.q)?;
        let decomposition = basis::dense_eigenpairs(&mut sigdm_lbm, req.n, req.n)?;
        drop(sigdm_lbm);
        let (transformed_vars, whitening_rank) = apply_lbmgls_eigen_with_rank(
            &decomposition,
            req.n,
            req.transform_vars,
            req.n_transform_vars,
        )?;
        drop(decomposition);
        let p_lbm = prepare_y_projections(req.y, req.n, 1, &basis_lbm, req.q)?;
        let i0 =
            run_spur_i0_from_basis(&geom, meta_lbm, tied_lbm, &mr_lbm, &om_lbm, &p_lbm, 1, &draws)?;
        let i1 =
            run_spur_i1_from_basis(&geom, meta_lbm, tied_lbm, &mr_lbm, &om_lbm, &p_lbm, 1, &draws)?;

        let resid = prepare_resid_basis(&geom, design, req.q)?;
        let p_res =
            prepare_residual_y_projections(req.y, req.n, 1, &resid.basis_r, &resid.design, req.q)?;
        let i0resid = run_spur_i0_from_basis(
            &geom,
            resid.meta,
            resid.tied,
            &resid.mr,
            &resid.om_bm,
            &p_res,
            1,
            &draws,
        )?;
        let i1resid = run_spur_i1_from_basis(
            &geom,
            resid.meta,
            resid.tied,
            &resid.mr,
            &resid.om_bm,
            &p_res,
            1,
            &draws,
        )?;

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

pub fn run_spur_pipeline(req: &SpurPipelineRequest<'_>) -> Result<SpurPipelineOutput, CoreError> {
    run_spur_pipeline_v06(&SpurPipelineV06Request {
        coords: req.coords,
        n: req.n,
        d: req.d,
        metric: req.metric,
        y: req.y,
        x_in: req.x_in,
        k_x: req.k_x,
        draws: SpurDraws::SuppliedCombined {
            emat: req.emat,
            nrep: req.nrep,
        },
        q: req.q,
        transform_vars: req.transform_vars,
        n_transform_vars: req.n_transform_vars,
        nthreads: req.nthreads,
    })
}

#[cfg(test)]
mod tests;
