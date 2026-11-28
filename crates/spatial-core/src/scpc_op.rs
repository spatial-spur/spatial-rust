//! 0.6.0 exact and Nyström SCPC inference pipeline.

use crate::basis::{scpc_basis_with_op_size, ScpcBasis};
use crate::contract::{
    AdvisoryFlags, BasisMetadata, CalibrationStatus, DecayMeshSummary, DistanceUnits, RateUnits,
};
use crate::covariance;
use crate::distance::{Locations, Metric, UnitDiameterGeometry};
use crate::linalg::{self, TailKind};
use crate::mesh::DecayMesh;
use crate::nystrom::{generate_landmarks, landmark_basis_prepared};
use crate::threads::{is_serial, run_with_threads};
use crate::{checked_len, CoreError};
use rayon::prelude::*;

mod probability;
use probability::{CriticalSolution, ProbabilityWorkspace};

const EXTRA_CV_LEVELS: [f64; 3] = [0.32, 0.10, 0.01];
const SCALE_REL_TOL: f64 = 1e-12;
const INITIAL_PREFIX_LIMIT: usize = 20;

/// Complete input bundle for one exact SCPC inference call.
///
/// All two-dimensional arrays are contiguous and row-major.
pub struct ExactScpcRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub avc: f64,
    pub uncond: bool,
    pub cvs: bool,
    /// Estimated regression coefficients (`k_use`).
    pub coef: &'a [f64],
    /// Coefficient influence contributions, scaled by the site count (`n x k_use`).
    pub wj: &'a [f64],
    /// Cluster membership indices in `0..n` for `m_obs` observations when clustered,
    /// or `None` when spatial sites equal observations (`m_obs == n`).
    pub cluster_id: Option<&'a [usize]>,
    /// Optional 1-way absorbed fixed-effect membership indices in `0..n_fe` for `m_obs`
    /// observations when `uncond == false`, or `None` when not demeaning by a 1-way FE.
    pub fe_id: Option<&'a [usize]>,
    /// Conditional regressor direction (`m_obs x k_use`): required when `uncond == false`.
    pub xj: Option<&'a [f64]>,
    /// Conditional scaling direction (`m_obs x k_use`): required when `uncond == false`.
    pub xjs: Option<&'a [f64]>,
    pub proj_u: Option<&'a [f64]>,
    pub proj_v: Option<&'a [f64]>,
    pub proj_rank: usize,
    /// Critical value solver tolerance in ordinary t-units (default `0.001`).
    pub cv_tolerance: f64,
    /// Optional thread budget (`Some(1)` runs sequentially on caller thread).
    pub nthreads: Option<usize>,
}

/// Complete input bundle for one approximate (Nyström) SCPC inference call.
pub struct ApproxScpcRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub avc: f64,
    pub uncond: bool,
    pub cvs: bool,
    pub coef: &'a [f64],
    pub wj: &'a [f64],
    pub cluster_id: Option<&'a [usize]>,
    pub fe_id: Option<&'a [usize]>,
    pub xj: Option<&'a [f64]>,
    pub xjs: Option<&'a [f64]>,
    pub proj_u: Option<&'a [f64]>,
    pub proj_v: Option<&'a [f64]>,
    pub proj_rank: usize,
    pub cv_tolerance: f64,
    pub nthreads: Option<usize>,
    pub seed: u32,
    pub landmarks: usize,
    pub samples: usize,
}

/// Output of exact and approximate SCPC inference.
#[derive(Debug, Clone)]
pub struct ScpcOutput {
    /// Row-major `k_use x 6`: `[coef, se, tstat, pvalue, ci_lower, ci_upper]`.
    pub scpcstats: Vec<f64>,
    /// Optional row-major `k_use x 4`: two-sided critical values at `[32%, 10%, 5%, 1%]`.
    pub scpccvs: Option<Vec<f64>>,
    /// Effective coefficient-specific critical values for the reported 95% intervals.
    pub critical_95: Vec<f64>,
    /// Selected spatial basis `n x (q + 1)` in row-major order.
    pub wfin: Vec<f64>,
    /// Coordinate/diameter normalization scale (legacy Nyström compatibility + physical diameter).
    pub distance_scale: f64,
    /// Physical `c0` in declared rate units (`1/m` for geographic 0.6.0, `1/input_units` for Euclidean).
    pub c0: f64,
    /// Physical upper mesh decay rate `c_end` in declared rate units.
    pub cmax: f64,
    /// Location-only 5% critical value for the selected `q`.
    pub cvfin: f64,
    pub q: usize,
    pub tied: bool,
    // ---- 0.6.0 canonical result & reproducibility metadata ----
    pub diameter: f64,
    pub c0_norm: f64,
    pub c_end_norm: f64,
    pub colocation_fraction: f64,
    pub d_min_norm: f64,
    pub distance_units: DistanceUnits,
    pub rate_units: RateUnits,
    pub mesh_rates_norm: Vec<f64>,
    pub mesh_rates_phys: Vec<f64>,
    pub calibration_status: CalibrationStatus,
    pub basis_metadata: BasisMetadata,
    pub mesh_summary: DecayMeshSummary,
    pub advisory_flags: AdvisoryFlags,
    /// Operational 5% rejection indicator (`|T_j| > critical_95[j]`).
    pub reject_95: Vec<bool>,
    pub cv_loc_bracket: [f64; 2],
    pub worst_mesh_index_loc: usize,
    pub worst_mesh_index_coef: Vec<usize>,
}

fn map_indices<T: Send>(
    len: usize,
    f: impl Fn(usize) -> Result<T, CoreError> + Send + Sync,
) -> Result<Vec<T>, CoreError> {
    if is_serial() || len <= 1 {
        (0..len).map(f).collect()
    } else {
        (0..len).into_par_iter().map(f).collect()
    }
}

/// Exact two-step recurrence for `cv * Gamma((q+1)/2) / (sqrt(q) * Gamma(q/2))`,
/// requiring no general log-gamma function (`spec/0.6.0/scpc.md` §6).
pub(crate) fn expected_length_objective(q: usize, cv: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let mut k = if q % 2 == 1 { 1 } else { 2 };
    let mut r_q = if k == 1 {
        pi.sqrt().recip()
    } else {
        0.5 * pi.sqrt()
    };
    while k < q {
        r_q *= ((k + 1) as f64) / (k as f64);
        k += 2;
    }
    cv * r_q / (q as f64).sqrt()
}

fn project_mesh_omegas(
    geom: &UnitDiameterGeometry<'_>,
    weights: &[&[f64]],
    widths: &[usize],
    rates_norm: &[f64],
) -> Result<Vec<Vec<f64>>, CoreError> {
    let n = geom.n();
    let mut grid = covariance::project(n, weights, widths, rates_norm, |i, j, ni, nj, tile| {
        geom.fill_tile_norm(i, j, ni, nj, tile);
    })?;
    let locations = geom.locations();
    for ((values, basis), &width) in grid.iter_mut().zip(weights).zip(widths) {
        values.extend(covariance::independence_limit(locations, basis, width)?);
    }
    Ok(grid)
}

fn select_final_q(
    oms: &[f64],
    width: usize,
    candidates: &[usize],
    tolerance: f64,
) -> Result<Option<(usize, CriticalSolution)>, CoreError> {
    if candidates.is_empty() {
        return Ok(None);
    }
    let mut best: Option<(usize, CriticalSolution, f64)> = None;
    let results = map_indices(candidates.len(), |idx| {
        let q = candidates[idx];
        let mut ws = ProbabilityWorkspace::new(q);
        let sol = ws.critical_with_hint(oms, width, q, 0.05, tolerance, None)?;
        let len_obj = expected_length_objective(q, sol.cv);
        Ok((q, sol, len_obj))
    })?;
    for (q, sol, len_obj) in results {
        let replace = match &best {
            None => true,
            Some((bq, _, bl)) => len_obj < *bl || (len_obj == *bl && q < *bq),
        };
        if replace {
            best = Some((q, sol, len_obj));
        }
    }
    Ok(best.map(|(q, sol, _)| (q, sol)))
}

fn scaled_norm(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let scale = values.clone().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    scale
        * values
            .map(|value| (value / scale).powi(2))
            .sum::<f64>()
            .sqrt()
}

/// SCPC probabilities are homogeneous in all columns of a coefficient's W.
fn normalize_covariance_basis(mut weights: Vec<f64>) -> Vec<f64> {
    let scale = weights
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    if scale > 0.0 {
        for value in &mut weights {
            *value /= scale;
        }
    }
    weights
}

#[allow(clippy::too_many_arguments)]
pub type Residualize<'a> = dyn Fn(&mut [f64], usize) -> Result<(), CoreError> + 'a;

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn build_conditional_basis(
    wfin: &[f64],
    n: usize,
    q: usize,
    cluster_id: Option<&[usize]>,
    fe_id: Option<&[usize]>,
    xj: &[f64],
    xjs: &[f64],
    k_use: usize,
    col_j: usize,
    proj_u: Option<&[f64]>,
    proj_v: Option<&[f64]>,
    proj_rank: usize,
) -> Result<Vec<f64>, CoreError> {
    conditional_basis(
        wfin, n, q, cluster_id, fe_id, xj, xjs, k_use, col_j, proj_u, proj_v, proj_rank, None,
    )
}

#[allow(clippy::too_many_arguments)]
fn conditional_basis(
    wfin: &[f64],
    n: usize,
    q: usize,
    cluster_id: Option<&[usize]>,
    fe_id: Option<&[usize]>,
    xj: &[f64],
    xjs: &[f64],
    k_use: usize,
    col_j: usize,
    proj_u: Option<&[f64]>,
    proj_v: Option<&[f64]>,
    proj_rank: usize,
    residualize: Option<&Residualize<'_>>,
) -> Result<Vec<f64>, CoreError> {
    let width = q + 1;
    let mut wx = vec![0.0; checked_len(&[n, width])?];
    let pre_frob;

    if fe_id.is_some() || residualize.is_some() {
        let m_obs = xj.len() / k_use;
        let site = |i| cluster_id.map_or(i, |ids| ids[i]);
        let mut weighted = crate::zeroed(&[m_obs, q], "fixed-effect spatial directions")?;
        let mut diagonal = vec![0.; n];
        for i in 0..m_obs {
            let g = site(i);
            let x = xj[i * k_use + col_j];
            diagonal[g] += x * xjs[i * k_use + col_j];
            for c in 0..q {
                weighted[i * q + c] = wfin[g * width + 1 + c] * x;
            }
        }
        for g in 0..n {
            wx[g * width] = diagonal[g] * wfin[g * width];
        }
        pre_frob = {
            let diag = diagonal.as_slice();
            scaled_norm((0..n).flat_map(|g| (0..q).map(move |c| diag[g] * wfin[g * width + 1 + c])))
        };
        if let Some(project) = residualize {
            project(&mut weighted, q)?;
            if weighted.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::invalid_input(
                    "fixed-effect projection returned non-finite directions",
                ));
            }
        } else if let Some(ids) = fe_id {
            crate::preparation::within(&mut weighted, q, ids, false)?;
        }
        if proj_rank > 0 {
            let u = proj_u.expect("validated projection U");
            let v = proj_v.expect("validated projection V");
            let mut vtw = crate::zeroed(&[proj_rank, q], "fixed-effect score projection")?;
            let mut adjustment = crate::zeroed(&[m_obs, q], "fixed-effect score adjustment")?;
            linalg::multiply(v, &weighted, &mut vtw, proj_rank, m_obs, q, true);
            linalg::multiply(u, &vtw, &mut adjustment, m_obs, proj_rank, q, false);
            for (value, adj) in weighted.iter_mut().zip(adjustment) {
                *value -= adj;
            }
        }
        for (i, row) in weighted.chunks_exact(q).enumerate() {
            let g = site(i);
            for c in 0..q {
                wx[g * width + 1 + c] += xjs[i * k_use + col_j] * row[c];
            }
        }
    } else if let Some(cl_id) = cluster_id {
        let mut diag_g = vec![0.0_f64; n];
        for (i, &g) in cl_id.iter().enumerate() {
            diag_g[g] += xj[i * k_use + col_j] * xjs[i * k_use + col_j];
        }
        for g in 0..n {
            wx[g * width] = wfin[g * width] * diag_g[g];
        }

        if q > 0 {
            let mut b_q = vec![0.0_f64; checked_len(&[n, q])?];
            for g in 0..n {
                b_q[g * q..(g + 1) * q].copy_from_slice(&wfin[g * width + 1..g * width + 1 + q]);
            }
            for c in 0..q {
                for g in 0..n {
                    wx[g * width + 1 + c] = diag_g[g] * b_q[g * q + c];
                }
            }
            pre_frob = {
                let wx_ref = wx.as_slice();
                scaled_norm((0..n).flat_map(|g| (1..width).map(move |c| wx_ref[g * width + c])))
            };

            if proj_rank > 0 {
                let u = proj_u.ok_or(CoreError::invalid_input(
                    "missing conditional projection U factor",
                ))?;
                let v = proj_v.ok_or(CoreError::invalid_input(
                    "missing conditional projection V factor",
                ))?;
                let mut u_cl = vec![0.0_f64; checked_len(&[n, proj_rank])?];
                let mut v_cl = vec![0.0_f64; checked_len(&[n, proj_rank])?];
                for (i, &g) in cl_id.iter().enumerate() {
                    let xj_i = xj[i * k_use + col_j];
                    let xjs_i = xjs[i * k_use + col_j];
                    let u_row = &u[i * proj_rank..(i + 1) * proj_rank];
                    let v_row = &v[i * proj_rank..(i + 1) * proj_rank];
                    let uc_row = &mut u_cl[g * proj_rank..(g + 1) * proj_rank];
                    let vc_row = &mut v_cl[g * proj_rank..(g + 1) * proj_rank];
                    for l in 0..proj_rank {
                        uc_row[l] += xjs_i * u_row[l];
                        vc_row[l] += xj_i * v_row[l];
                    }
                }
                let mut vt_bq = vec![0.0_f64; checked_len(&[proj_rank, q])?];
                let mut corr = vec![0.0_f64; checked_len(&[n, q])?];
                linalg::multiply(&v_cl, &b_q, &mut vt_bq, proj_rank, n, q, true);
                linalg::multiply(&u_cl, &vt_bq, &mut corr, n, proj_rank, q, false);
                for g in 0..n {
                    for c in 0..q {
                        wx[g * width + 1 + c] -= corr[g * q + c];
                    }
                }
            }
        } else {
            pre_frob = 0.0;
        }
    } else {
        for i in 0..n {
            let xj_i = xj[i * k_use + col_j];
            let xjs_i = xjs[i * k_use + col_j];
            wx[i * width] = wfin[i * width] * xj_i * xjs_i;
        }

        if q > 0 {
            let mut rx = vec![0.0; checked_len(&[n, q])?];
            for c in 0..q {
                for i in 0..n {
                    let idx = i * k_use + col_j;
                    rx[i * q + c] = wfin[i * width + 1 + c] * xj[idx];
                }
            }
            pre_frob = {
                let rx_ref = rx.as_slice();
                scaled_norm((0..n).flat_map(|i| (0..q).map(move |c| rx_ref[i * q + c] * xjs[i * k_use + col_j])))
            };
            let rr = if proj_rank > 0 {
                let u = proj_u.ok_or(CoreError::invalid_input(
                    "missing conditional projection U factor",
                ))?;
                let v = proj_v.ok_or(CoreError::invalid_input(
                    "missing conditional projection V factor",
                ))?;
                let mut vt_rx = vec![0.0; checked_len(&[proj_rank, q])?];
                let mut u_vt_rx = vec![0.0; checked_len(&[n, q])?];
                linalg::multiply(v, &rx, &mut vt_rx, proj_rank, n, q, true);
                linalg::multiply(u, &vt_rx, &mut u_vt_rx, n, proj_rank, q, false);
                for (r, p) in rx.iter_mut().zip(u_vt_rx.iter()) {
                    *r -= *p;
                }
                rx
            } else {
                rx
            };
            for i in 0..n {
                let xjs_i = xjs[i * k_use + col_j];
                for c in 0..q {
                    wx[i * width + 1 + c] = rr[i * q + c] * xjs_i;
                }
            }
        } else {
            pre_frob = 0.0;
        }
    }

    if wx.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::degenerate(
            "conditional projection produced non-finite W values",
        ));
    }
    if width > 1 {
        // Rotation-invariant Frobenius norm check (`spec/0.6.0/numerics.md#21`).
        let wx_ref = wx.as_slice();
        let post_frob = scaled_norm((0..n).flat_map(|i| (1..width).map(move |c| wx_ref[i * width + c])));
        if !pre_frob.is_finite()
            || pre_frob == 0.0
            || !post_frob.is_finite()
            || post_frob <= SCALE_REL_TOL * pre_frob
        {
            return Err(CoreError::degenerate(
                "conditional projection collapsed the retained denominator subspace",
            ));
        }
    }
    Ok(wx)
}

/// Detect algebraic co-location group cancellation in conditional weights before root finding
/// or covariance projection (`spec/0.6.0/scpc.md` §5, `verification.md` V02).
fn check_colocation_group_degeneracy(
    wx: &[f64],
    n: usize,
    width: usize,
    locations: &Locations,
    coef_idx: usize,
) -> Result<(), CoreError> {
    if width <= 1 {
        return Ok(());
    }
    let d_loc = locations.distinct_count();
    let mut group_sums = vec![0.0_f64; d_loc * width];
    for (i, &g) in locations.ids.iter().enumerate() {
        for c in 0..width {
            group_sums[g * width + c] += wx[i * width + c];
        }
    }
    let num_group_norm = scaled_norm((0..d_loc).map(|g| group_sums[g * width]));
    let gs_ref = group_sums.as_slice();
    let den_group_frob = scaled_norm((0..d_loc).flat_map(|g| (1..width).map(move |c| gs_ref[g * width + c])));
    let den_raw_frob = scaled_norm((0..n).flat_map(|i| (1..width).map(move |c| wx[i * width + c])));
    if num_group_norm > 0.0
        && den_group_frob <= 64.0 * f64::EPSILON * (n as f64).sqrt() * den_raw_frob
    {
        return Err(CoreError::calibration("SCPC conditional benchmark has zero denominator variance and positive numerator variance").with_message(format!(
            "Coefficient {coef_idx}: conditional denominator weights sum to zero within every co-location group (positive numerator variance, zero denominator variance across all decays)."
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn validate_common_inputs(
    coords: &[f64],
    n: usize,
    d: usize,
    avc: f64,
    uncond: bool,
    coef: &[f64],
    wj: &[f64],
    cluster_id: Option<&[usize]>,
    fe_id: Option<&[usize]>,
    xj: Option<&[f64]>,
    xjs: Option<&[f64]>,
    proj_u: Option<&[f64]>,
    proj_v: Option<&[f64]>,
    proj_rank: usize,
    cv_tolerance: f64,
) -> Result<f64, CoreError> {
    if n < 2 || d == 0 || coef.is_empty() {
        return Err(CoreError::invalid_input(
            "invalid SCPC sample or coefficient dimensions",
        ));
    }
    let k_use = coef.len();
    if coords.len() != checked_len(&[n, d])? || wj.len() != checked_len(&[n, k_use])? {
        return Err(CoreError::invalid_input(
            "SCPC input array dimensions do not match",
        ));
    }
    if coef.iter().any(|v| !v.is_finite()) || wj.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input("SCPC inputs must be finite"));
    }
    // 0.6.0: no historical (0.001, 0.99) cap; enforce mathematical attainability (f < avc < 1).
    if !avc.is_finite() || avc <= 0.0 || avc >= 1.0 {
        return Err(CoreError::calibration(
            "avc must lie strictly in (0, 1) and exceed the co-location fraction",
        ));
    }
    if !cv_tolerance.is_finite() || cv_tolerance <= 0.0 {
        return Err(CoreError::invalid_input(
            "cv_tolerance must be finite and strictly positive",
        ));
    }
    let tol = cv_tolerance;
    let m_obs = if let Some(cl) = cluster_id {
        if cl.len() < n {
            return Err(CoreError::invalid_input(
                "cluster_id length must be at least the number of clusters n",
            ));
        }
        let mut counts = vec![0usize; n];
        for &g in cl {
            if g >= n {
                return Err(CoreError::invalid_input(
                    "cluster_id entry is out of bounds for n clusters",
                ));
            }
            counts[g] += 1;
        }
        if counts.contains(&0) {
            return Err(CoreError::invalid_input(
                "every cluster index in 0..n must appear in cluster_id",
            ));
        }
        cl.len()
    } else {
        n
    };
    if uncond {
        if fe_id.is_some() {
            return Err(CoreError::invalid_input(
                "unconditional SCPC does not accept absorbed fe_id",
            ));
        }
    } else {
        if let Some(fe) = fe_id {
            if fe.len() != m_obs {
                return Err(CoreError::invalid_input(
                    "fe_id length must match the number of model observations",
                ));
            }
            let max_fe = *fe.iter().max().ok_or(CoreError::invalid_input(
                "fe_id must contain at least one element",
            ))?;
            if max_fe >= m_obs {
                return Err(CoreError::invalid_input(
                    "fe_id entry is out of bounds for observation count",
                ));
            }
            let mut fe_counts = vec![0usize; max_fe + 1];
            for &f in fe {
                fe_counts[f] += 1;
            }
            if fe_counts.contains(&0) {
                return Err(CoreError::invalid_input(
                    "every fixed-effect index in 0..n_fe must appear in fe_id",
                ));
            }
        }
        let xj = xj.ok_or(CoreError::invalid_input(
            "conditional SCPC requires xj direction matrix",
        ))?;
        let xjs = xjs.ok_or(CoreError::invalid_input(
            "conditional SCPC requires xjs scaling matrix",
        ))?;
        if xj.len() != checked_len(&[m_obs, k_use])? || xjs.len() != checked_len(&[m_obs, k_use])? {
            return Err(CoreError::invalid_input(
                "SCPC conditional xj/xjs dimensions do not match",
            ));
        }
        if xj.iter().any(|v| !v.is_finite()) || xjs.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input(
                "SCPC conditional directions must be finite",
            ));
        }
        if proj_rank > 0 {
            let expected = checked_len(&[m_obs, proj_rank])?;
            let u = proj_u.ok_or(CoreError::invalid_input(
                "conditional SCPC requires projection U factor",
            ))?;
            let v = proj_v.ok_or(CoreError::invalid_input(
                "conditional SCPC requires projection V factor",
            ))?;
            if u.len() != expected || v.len() != expected {
                return Err(CoreError::invalid_input(
                    "conditional projection factor dimensions do not match",
                ));
            }
            if u.iter().any(|val| !val.is_finite()) || v.iter().any(|val| !val.is_finite()) {
                return Err(CoreError::invalid_input(
                    "conditional projection factors must be finite",
                ));
            }
        }
    }
    Ok(tol)
}

fn trim_basis_columns(
    weights: &[f64],
    n: usize,
    full_width: usize,
    width: usize,
) -> Result<Vec<f64>, CoreError> {
    let mut wfin = vec![0.0; checked_len(&[n, width])?];
    for (dst, src) in wfin
        .chunks_exact_mut(width)
        .zip(weights.chunks_exact(full_width))
    {
        dst.copy_from_slice(&src[..width]);
    }
    Ok(wfin)
}

// SCPC weights are homogeneous within each coefficient. Work in bounded units
// before projections and restore the score column's units only on its SE.
fn normalized_columns(values: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let mut scales = vec![0.0_f64; width];
    for row in values.chunks_exact(width) {
        for (scale, &value) in scales.iter_mut().zip(row) {
            *scale = scale.max(value.abs());
        }
    }
    let mut normalized = values.to_vec();
    for row in normalized.chunks_exact_mut(width) {
        for (value, &scale) in row.iter_mut().zip(&scales) {
            if scale > 0.0 {
                *value /= scale;
            }
        }
    }
    (normalized, scales)
}

fn compute_uncond_stats(
    wfin: &[f64],
    wj: &[f64],
    n: usize,
    q: usize,
    coef: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let k_use = coef.len();
    let width = q + 1;
    let mut projected = vec![0.0; checked_len(&[width, k_use])?];
    let (mut wj, scales) = normalized_columns(wj, k_use);
    let mut means = vec![0.0; k_use];
    for row in wj.chunks_exact(k_use) {
        for (mean, &value) in means.iter_mut().zip(row) {
            *mean += value;
        }
    }
    for mean in &mut means {
        *mean /= n as f64;
    }
    for row in wj.chunks_exact_mut(k_use) {
        for (value, mean) in row.iter_mut().zip(&means) {
            *value -= mean;
        }
    }
    linalg::multiply(wfin, &wj, &mut projected, width, n, k_use, true);
    let q_root = (q as f64).sqrt();
    let se_denom = q_root * (n as f64).sqrt();

    let mut se_vec = Vec::with_capacity(k_use);
    let mut tau_vec = Vec::with_capacity(k_use);
    for j in 0..k_use {
        let wj_norm = scaled_norm((0..n).map(|i| wj[i * k_use + j]));
        let norm = scaled_norm((1..width).map(|row| projected[row * k_use + j]));
        let se = (norm / se_denom) * scales[j];
        if norm <= SCALE_REL_TOL * wj_norm {
            return Err(CoreError::degenerate(
                "SCPC variance projection is degenerate",
            ));
        }
        if !se.is_finite() || se == 0.0 {
            return Err(CoreError::degenerate(
                "SCPC standard error is outside the floating-point range",
            ));
        }
        let tau = coef[j] / se;
        if !tau.is_finite() {
            return Err(CoreError::degenerate(
                "SCPC t-statistic is outside the floating-point range",
            ));
        }
        tau_vec.push(tau);
        se_vec.push(se);
    }
    Ok((se_vec, tau_vec))
}

#[allow(clippy::too_many_arguments)]
fn finalize_scpc_output(
    k_use: usize,
    q: usize,
    width: usize,
    oms_full: &[f64],
    full_width: usize,
    cv_loc_sol: CriticalSolution,
    coef: &[f64],
    se_vec: &[f64],
    tau_vec: &[f64],
    omsx_list: Option<&[Vec<f64>]>,
    cvs: bool,
    cv_tolerance: f64,
    wfin: Vec<f64>,
    mesh: DecayMesh,
    tied: bool,
    basis_metadata: BasisMetadata,
    is_nystrom: bool,
) -> Result<ScpcOutput, CoreError> {
    let q_root = (q as f64).sqrt();
    let cvfin = cv_loc_sol.cv;

    // Observed two-sided p-values MUST use inclusive tails at genuine atoms (`scpc.md` §5).
    let p_u = map_indices(k_use, |j| {
        let mut ws = ProbabilityWorkspace::new(q);
        ws.maximum(
            oms_full,
            full_width,
            tau_vec[j].abs() / q_root,
            TailKind::Inclusive,
            None,
        )
    })?;

    let cvs_uncond: Option<[f64; 4]> = if cvs {
        let vals = map_indices(EXTRA_CV_LEVELS.len(), |idx| {
            let mut ws = ProbabilityWorkspace::new(q);
            ws.critical_with_hint(
                oms_full,
                full_width,
                q,
                EXTRA_CV_LEVELS[idx],
                cv_tolerance,
                Some(cvfin),
            )
            .map(|sol| sol.cv)
        })?;
        Some([vals[0], vals[1], cvfin, vals[2]])
    } else {
        None
    };

    let mut scpcstats = vec![0.0; checked_len(&[k_use, 6])?];
    let mut critical_95 = vec![cvfin; k_use];
    let mut reject_95 = vec![false; k_use];
    let mut worst_mesh_index_coef: Vec<usize> = p_u.iter().map(|&(_, idx)| idx).collect();
    let mut scpccvs = if cvs {
        Some(vec![0.0; checked_len(&[k_use, 4])?])
    } else {
        None
    };

    if let Some(omsx_list) = omsx_list {
        let cond_results = map_indices(k_use, |j| {
            let omsx = &omsx_list[j];
            let mut ws = ProbabilityWorkspace::new(q);
            let cvx_sol = ws.critical_with_hint(
                omsx,
                width,
                q,
                0.05,
                cv_tolerance,
                Some(cvfin),
            )?;
            let (p_c, p_idx) = ws.maximum(
                omsx,
                width,
                tau_vec[j].abs() / q_root,
                TailKind::Inclusive,
                None,
            )?;
            let cond_cvs = if cvs {
                let extra = map_indices(EXTRA_CV_LEVELS.len(), |idx| {
                    let mut inner = ProbabilityWorkspace::new(q);
                    inner
                        .critical_with_hint(
                            omsx,
                            width,
                            q,
                            EXTRA_CV_LEVELS[idx],
                            cv_tolerance,
                            Some(cvx_sol.cv),
                        )
                        .map(|sol| sol.cv)
                })?;
                Some([extra[0], extra[1], cvx_sol.cv, extra[2]])
            } else {
                None
            };
            Ok((p_c, p_idx, cvx_sol.cv, cond_cvs))
        })?;

        for j in 0..k_use {
            let (p_c, p_c_idx, cvx, cond_cvs) = cond_results[j];
            let (p_final, worst_idx) = if p_c > p_u[j].0 {
                (p_c, p_c_idx)
            } else {
                p_u[j]
            };
            worst_mesh_index_coef[j] = worst_idx;
            let cv = cvfin.max(cvx);
            critical_95[j] = cv;
            reject_95[j] = tau_vec[j].abs() > cv;
            let row = &mut scpcstats[j * 6..(j + 1) * 6];
            row[0] = coef[j];
            row[1] = se_vec[j];
            row[2] = tau_vec[j];
            row[3] = p_final;
            row[4] = coef[j] - cv * se_vec[j];
            row[5] = coef[j] + cv * se_vec[j];

            if let (Some(out_cvs), Some(uncond_cvs), Some(c_cvs)) =
                (scpccvs.as_mut(), cvs_uncond.as_ref(), cond_cvs.as_ref())
            {
                let row = &mut out_cvs[j * 4..(j + 1) * 4];
                for idx in 0..4 {
                    row[idx] = uncond_cvs[idx].max(c_cvs[idx]);
                }
            }
        }
    } else {
        for j in 0..k_use {
            reject_95[j] = tau_vec[j].abs() > cvfin;
            let row = &mut scpcstats[j * 6..(j + 1) * 6];
            row[0] = coef[j];
            row[1] = se_vec[j];
            row[2] = tau_vec[j];
            row[3] = p_u[j].0;
            row[4] = coef[j] - cvfin * se_vec[j];
            row[5] = coef[j] + cvfin * se_vec[j];
        }
        if let (Some(out_cvs), Some(uncond_cvs)) = (scpccvs.as_mut(), cvs_uncond.as_ref()) {
            for row in out_cvs.chunks_exact_mut(4) {
                row.copy_from_slice(uncond_cvs);
            }
        }
    }

    let mut advisory_flags = AdvisoryFlags::empty().with(AdvisoryFlags::FINITE_MESH_CALIBRATION);
    if basis_metadata.q_effective >= 40 {
        advisory_flags.insert(AdvisoryFlags::LARGE_Q);
    }
    if basis_metadata.all_positive_directions_used == Some(true) {
        advisory_flags.insert(AdvisoryFlags::ALL_POSITIVE_DIRECTIONS);
    }
    if is_nystrom {
        advisory_flags.insert(AdvisoryFlags::NYSTROM_APPROXIMATION);
    }

    Ok(ScpcOutput {
        scpcstats,
        scpccvs,
        critical_95,
        distance_scale: 1.0,
        wfin,
        c0: mesh.summary.c0_phys.expect("calibrated physical c0"),
        cmax: mesh.summary.c_end_phys.expect("physical mesh end"),
        cvfin,
        q,
        tied,
        diameter: mesh.summary.diameter,
        c0_norm: mesh.summary.c0_norm.expect("normalized c0"),
        c_end_norm: mesh.summary.c_end_norm.expect("normalized c_end"),
        colocation_fraction: mesh.summary.colocation_fraction,
        d_min_norm: mesh.summary.d_min_norm,
        distance_units: mesh.summary.distance_units,
        rate_units: mesh.summary.rate_units,
        mesh_rates_norm: mesh.rates_norm,
        mesh_rates_phys: mesh.rates_phys,
        calibration_status: CalibrationStatus::FiniteGrid,
        basis_metadata,
        mesh_summary: mesh.summary,
        advisory_flags,
        reject_95,
        cv_loc_bracket: cv_loc_sol.bracket,
        worst_mesh_index_loc: cv_loc_sol.max_index,
        worst_mesh_index_coef,
    })
}

struct ScpcPhaseOne<'a> {
    geom: UnitDiameterGeometry<'a>,
    mesh: DecayMesh,
    oms_full: Vec<f64>,
    full_width: usize,
    q: usize,
    cv_loc_sol: CriticalSolution,
    wfin: Vec<f64>,
    basis_metadata: BasisMetadata,
    tied: bool,
    approx: bool,
}

#[allow(clippy::too_many_arguments)]
fn project_conditional_weights(
    geom: &UnitDiameterGeometry<'_>,
    wfin: &[f64],
    n: usize,
    q: usize,
    k_use: usize,
    cluster_id: Option<&[usize]>,
    fe_id: Option<&[usize]>,
    xj: &[f64],
    xjs: &[f64],
    proj_u: Option<&[f64]>,
    proj_v: Option<&[f64]>,
    proj_rank: usize,
    residualize: Option<&Residualize<'_>>,
) -> Result<Vec<Vec<f64>>, CoreError> {
    let width = q + 1;
    let project_col = |j, host: Option<&Residualize<'_>>| {
        let wx = conditional_basis(
            wfin, n, q, cluster_id, fe_id, xj, xjs, k_use, j, proj_u, proj_v, proj_rank, host,
        )?;
        check_colocation_group_degeneracy(&wx, n, width, geom.locations(), j)?;
        Ok(normalize_covariance_basis(wx))
    };
    if residualize.is_some() {
        (0..k_use)
            .map(|j| project_col(j, residualize))
            .collect::<Result<Vec<_>, _>>()
    } else {
        map_indices(k_use, |j| project_col(j, None))
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_scpc_pipeline(
    phase1: ScpcPhaseOne<'_>,
    n: usize,
    k_use: usize,
    uncond: bool,
    cvs: bool,
    cv_tolerance: f64,
    coef: &[f64],
    wj: &[f64],
    cluster_id: Option<&[usize]>,
    fe_id: Option<&[usize]>,
    xj_in: Option<&[f64]>,
    xjs_in: Option<&[f64]>,
    proj_u: Option<&[f64]>,
    proj_v: Option<&[f64]>,
    proj_rank: usize,
    nthreads: Option<usize>,
    residualize: Option<&Residualize<'_>>,
) -> Result<ScpcOutput, CoreError> {
    let width = phase1.q + 1;
    // Host fixed-effect callbacks execute strictly on the initiating thread without requiring Sync.
    let precomputed_wx = if !uncond && residualize.is_some() {
        let (xj, _) = normalized_columns(xj_in.expect("validated conditional xj"), k_use);
        let xjs = xjs_in.expect("validated conditional xjs");
        Some(project_conditional_weights(
            &phase1.geom,
            &phase1.wfin,
            n,
            phase1.q,
            k_use,
            cluster_id,
            fe_id,
            &xj,
            xjs,
            proj_u,
            proj_v,
            proj_rank,
            residualize,
        )?)
    } else {
        None
    };

    run_with_threads(nthreads, || {
        let wx_list = if uncond {
            None
        } else if precomputed_wx.is_some() {
            precomputed_wx
        } else {
            let (xj, _) = normalized_columns(xj_in.expect("validated conditional xj"), k_use);
            let xjs = xjs_in.expect("validated conditional xjs");
            Some(project_conditional_weights(
                &phase1.geom,
                &phase1.wfin,
                n,
                phase1.q,
                k_use,
                cluster_id,
                fe_id,
                &xj,
                xjs,
                proj_u,
                proj_v,
                proj_rank,
                None,
            )?)
        };

        let (se_vec, tau_vec) = compute_uncond_stats(&phase1.wfin, wj, n, phase1.q, coef)?;
        let omsx_list = if let Some(wx_list) = wx_list {
            let wx_refs: Vec<&[f64]> = wx_list.iter().map(Vec::as_slice).collect();
            let widths = vec![width; k_use];
            Some(project_mesh_omegas(
                &phase1.geom,
                &wx_refs,
                &widths,
                &phase1.mesh.rates_norm,
            )?)
        } else {
            None
        };

        finalize_scpc_output(
            k_use,
            phase1.q,
            width,
            &phase1.oms_full,
            phase1.full_width,
            phase1.cv_loc_sol,
            coef,
            &se_vec,
            &tau_vec,
            omsx_list.as_deref(),
            cvs,
            cv_tolerance,
            phase1.wfin,
            phase1.mesh,
            phase1.tied,
            phase1.basis_metadata,
            phase1.approx,
        )
    })?
}

/// Run the full exact SCPC inference pipeline in one call.
#[cfg(test)]
pub fn run_exact_scpc(req: &ExactScpcRequest<'_>) -> Result<ScpcOutput, CoreError> {
    run_exact_scpc_with_projection(req, None)
}

pub fn run_exact_scpc_with_projection(
    req: &ExactScpcRequest<'_>,
    residualize: Option<&Residualize<'_>>,
) -> Result<ScpcOutput, CoreError> {
    let cv_tolerance = validate_common_inputs(
        req.coords,
        req.n,
        req.d,
        req.avc,
        req.uncond,
        req.coef,
        req.wj,
        req.cluster_id,
        req.fe_id,
        req.xj,
        req.xjs,
        req.proj_u,
        req.proj_v,
        req.proj_rank,
        req.cv_tolerance,
    )?;
    let n = req.n;
    let k_use = req.coef.len();
    let q_limit = n - 1;

    let phase1 = run_with_threads(req.nthreads, || -> Result<ScpcPhaseOne<'_>, CoreError> {
        // 1. Construct unit-diameter geometry and single-solve log-rate mesh ONCE before q expansion.
        let geom = UnitDiameterGeometry::new(req.coords, n, req.d, req.metric, true)?;
        let mesh = DecayMesh::build(&geom, req.avc, false)?;
        let c0_norm = mesh.summary.c0_norm.expect("calibrated normalized c0");
        let distmat = geom.dense_norm_matrix()?;

        // 2. Candidate prefix expansion: start at min(n-1, 20) and double 2k.
        let mut qmax = q_limit.min(INITIAL_PREFIX_LIMIT);
        let (basis, oms_full, q, cv_loc_sol): (ScpcBasis, Vec<f64>, usize, CriticalSolution) =
            loop {
                qmax = qmax.min(q_limit);
                let basis = scpc_basis_with_op_size(&distmat, n, c0_norm, qmax, n)?;
                if basis.cutoff_tied {
                    if qmax < q_limit {
                        qmax = q_limit.min(qmax * 2);
                        continue;
                    }
                    return Err(CoreError::tied("requested prefix splits a positive block within SCPC dimension limit").with_message(format!(
                        "SCPC prefix q={qmax} splits a tied positive eigenspace at the sample dimension limit."
                    )));
                }
                let mut grids = project_mesh_omegas(
                    &geom,
                    &[&basis.weights],
                    &[qmax + 1],
                    &mesh.rates_norm,
                )?;
                let oms = grids.remove(0);
                let Some((q_opt, cv_sol)) =
                    select_final_q(&oms, qmax + 1, &basis.candidates, cv_tolerance)?
                else {
                    return Err(CoreError::degenerate(
                        "SCPC has no complete positive spatial eigenspace",
                    ));
                };
                let max_cand = *basis.candidates.last().unwrap();
                if q_opt == max_cand && basis.more_positive && qmax < q_limit {
                    qmax = q_limit.min(qmax * 2);
                    continue;
                }
                break (basis, oms, q_opt, cv_sol);
            };
        drop(distmat);

        let basis_metadata = basis.metadata(qmax, q);
        let tied = basis.tied;
        let wfin = trim_basis_columns(&basis.weights, n, qmax + 1, q + 1)?;
        Ok(ScpcPhaseOne {
            geom,
            mesh,
            oms_full,
            full_width: qmax + 1,
            q,
            cv_loc_sol,
            wfin,
            basis_metadata,
            tied,
            approx: false,
        })
    })??;

    finish_scpc_pipeline(
        phase1,
        n,
        k_use,
        req.uncond,
        req.cvs,
        cv_tolerance,
        req.coef,
        req.wj,
        req.cluster_id,
        req.fe_id,
        req.xj,
        req.xjs,
        req.proj_u,
        req.proj_v,
        req.proj_rank,
        req.nthreads,
        residualize,
    )
}

/// Run the full approximate (Nyström) SCPC inference pipeline in one call.
#[cfg(test)]
pub fn run_approx_scpc(req: &ApproxScpcRequest<'_>) -> Result<ScpcOutput, CoreError> {
    run_approx_scpc_with_projection(req, None)
}

pub fn run_approx_scpc_with_projection(
    req: &ApproxScpcRequest<'_>,
    residualize: Option<&Residualize<'_>>,
) -> Result<ScpcOutput, CoreError> {
    let cv_tolerance = validate_common_inputs(
        req.coords,
        req.n,
        req.d,
        req.avc,
        req.uncond,
        req.coef,
        req.wj,
        req.cluster_id,
        req.fe_id,
        req.xj,
        req.xjs,
        req.proj_u,
        req.proj_v,
        req.proj_rank,
        req.cv_tolerance,
    )?;
    if req.landmarks < 2 || req.samples == 0 {
        return Err(CoreError::invalid_input(
            "invalid Nystrom landmark or sampling parameters",
        ));
    }
    let n = req.n;
    let k_use = req.coef.len();
    let m = req.landmarks.min(n);
    let q_limit = m - 1;

    let phase1 = run_with_threads(req.nthreads, || -> Result<ScpcPhaseOne<'_>, CoreError> {
        // Compute full-site unit-diameter geometry, calibration mesh, and landmark subsets ONCE.
        let geom = UnitDiameterGeometry::new(req.coords, n, req.d, req.metric, false)?;
        let mesh = DecayMesh::build(&geom, req.avc, false)?;
        let c0_norm = mesh.summary.c0_norm.expect("calibrated normalized c0");
        let c0_phys = mesh.summary.c0_phys.expect("calibrated physical c0");
        let subsets = generate_landmarks(n, m, req.samples, req.seed);

        let mut qmax = q_limit.min(INITIAL_PREFIX_LIMIT);
        let (lb, oms_full, q, cv_loc_sol) = loop {
            qmax = qmax.min(q_limit);
            let lb = landmark_basis_prepared(&geom, &subsets, c0_norm, c0_phys, qmax, true)?;
            if lb.cutoff_tied {
                if qmax < q_limit {
                    qmax = q_limit.min(qmax * 2);
                    continue;
                }
                return Err(CoreError::tied("Nyström component limit splits the leading eigenspace; increase landmarks or request exact SCPC"));
            }
            let full_width = qmax + 1;
            let oms = project_mesh_omegas(&geom, &[&lb.weights], &[full_width], &mesh.rates_norm)?
                .remove(0);
            let Some((q_opt, cv_sol)) =
                select_final_q(&oms, full_width, &lb.candidates, cv_tolerance)?
            else {
                return Err(CoreError::degenerate(
                    "Nyström SCPC has no complete positive spatial block",
                ));
            };
            let max_cand = *lb.candidates.last().unwrap();
            if q_opt == max_cand && lb.more_positive && qmax < q_limit {
                qmax = q_limit.min(qmax * 2);
                continue;
            }
            break (lb, oms, q_opt, cv_sol);
        };

        let mut basis_metadata = lb.metadata;
        basis_metadata.q_effective = q;
        let full_width = qmax + 1;
        let tied = lb.tied;
        let wfin = trim_basis_columns(&lb.weights, n, full_width, q + 1)?;
        Ok(ScpcPhaseOne {
            geom,
            mesh,
            oms_full,
            full_width,
            q,
            cv_loc_sol,
            wfin,
            basis_metadata,
            tied,
            approx: true,
        })
    })??;

    finish_scpc_pipeline(
        phase1,
        n,
        k_use,
        req.uncond,
        req.cvs,
        cv_tolerance,
        req.coef,
        req.wj,
        req.cluster_id,
        req.fe_id,
        req.xj,
        req.xjs,
        req.proj_u,
        req.proj_v,
        req.proj_rank,
        req.nthreads,
        residualize,
    )
}

#[cfg(test)]
mod tests;
