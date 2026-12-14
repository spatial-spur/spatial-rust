//! 0.6.0 exact and Nyström SCPC inference pipeline.

use crate::basis::{rank_metadata, scpc_basis, scpc_basis_tiled, DENSE_EIGEN_LIMIT};
use crate::contract::{
    AdvisoryFlags, BasisKind, BasisMetadata, CalibrationStatus, DecayMeshSummary, DistanceUnits,
    RateUnits,
};
use crate::covariance;
use crate::distance::{Locations, Metric, UnitDiameterGeometry};
use crate::linalg::{self, TailKind};
use crate::mesh::DecayMesh;
use crate::nystrom::{generate_landmarks, landmark_basis_prepared};
use crate::preparation::{ScpcGeometry, ScpcInference::Unconditional, ScpcOptions};
use crate::threads::{collect_mapped, run_with_threads, use_parallel};
use crate::{checked_len, CoreError};
use rayon::prelude::*;

mod probability;
use probability::{CriticalSolution, ProbabilityFamily, ProbabilityWorkspace};

const EXTRA_CV_LEVELS: [f64; 3] = [0.32, 0.10, 0.01];
const SCALE_REL_TOL: f64 = 1e-12;
const INITIAL_PREFIX_LIMIT: usize = 20;

/// Left and right factors of the transposed projection, followed by their width.
pub(crate) type ProjectionFactors<'a> = (&'a [f64], &'a [f64], usize);

/// Additional conditional SCPC family inputs evaluated alongside the primary conditional family.
pub(crate) struct ConditionalFamily<'a> {
    pub(crate) xj: &'a [f64],
    pub(crate) xjs: &'a [f64],
    pub(crate) projection: Option<ProjectionFactors<'a>>,
}

/// Complete internal input bundle for exact or Nyström SCPC inference.
///
/// All two-dimensional arrays are contiguous and row-major.
pub(crate) struct ScpcRequest<'a> {
    pub(crate) coords: &'a [f64],
    pub(crate) n: usize,
    pub(crate) d: usize,
    pub(crate) metric: Metric,
    pub(crate) coef: &'a [f64],
    pub(crate) wj: &'a [f64],
    pub(crate) cluster_id: Option<&'a [usize]>,
    pub(crate) fe_id: Option<&'a [usize]>,
    pub(crate) xj: Option<&'a [f64]>,
    pub(crate) xjs: Option<&'a [f64]>,
    pub(crate) projection: Option<ProjectionFactors<'a>>,
    pub(crate) options: ScpcOptions,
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
    collect_mapped(0..len, use_parallel() && len > 1, f)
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
    width: usize,
    rates_norm: &[f64],
) -> Result<Vec<Vec<f64>>, CoreError> {
    let fill = |i, j, ni, nj, tile: &mut [f64]| geom.fill_tile_norm(i, j, ni, nj, tile);
    covariance::project_mesh(weights, width, rates_norm, geom.locations(), fill)
}

struct SelectedPrefix {
    q: usize,
    solution: CriticalSolution,
    family: ProbabilityFamily,
    objective: f64,
}

fn select_final_q(
    oms: &[f64],
    width: usize,
    candidates: &[usize],
    tolerance: f64,
) -> Result<Option<SelectedPrefix>, CoreError> {
    if candidates.is_empty() {
        return Ok(None);
    }
    let solve = |&q: &usize| {
        let family = ProbabilityFamily::new(oms, width, q)?;
        let solution =
            ProbabilityWorkspace::new(q).critical_with_hint(&family, 0.05, tolerance, None)?;
        Ok(SelectedPrefix {
            q,
            objective: expected_length_objective(q, solution.cv),
            solution,
            family,
        })
    };
    let choose = |a: SelectedPrefix, b: SelectedPrefix| {
        Ok(
            if b.objective < a.objective || (b.objective == a.objective && b.q < a.q) {
                b
            } else {
                a
            },
        )
    };
    if use_parallel() && candidates.len() > 1 {
        // Reduce as each prefix finishes so only the winning law is carried forward.
        candidates
            .par_iter()
            .map(solve)
            .try_reduce_with(choose)
            .transpose()
    } else {
        let mut solutions = candidates.iter().map(solve);
        let first = solutions.next().unwrap()?;
        solutions
            .try_fold(first, |best, result| choose(best, result?))
            .map(Some)
    }
}

fn scaled_norm(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let scale = values.clone().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    scale * linalg::norm_in_scaled_units(values, scale)
}

fn denominator_norm(weights: &[f64], width: usize) -> f64 {
    scaled_norm(
        weights
            .chunks_exact(width)
            .flat_map(|row| row[1..].iter().copied()),
    )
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
    projection: Option<ProjectionFactors<'_>>,
) -> Result<Vec<f64>, CoreError> {
    let common = ScpcRequest {
        coords: &[],
        n,
        d: 1,
        metric: Metric::Euclidean,
        options: ScpcOptions {
            avc: 0.03,
            inference: crate::preparation::ScpcInference::ConditionalOls,
            cvs: false,
            cv_tolerance: 0.001,
            nthreads: None,
            geometry: ScpcGeometry::Exact,
        },
        coef: &xjs[..k_use],
        wj: &[],
        cluster_id,
        fe_id,
        xj: Some(xj),
        xjs: Some(xjs),
        projection,
    };
    conditional_basis(wfin, q, &common, xj, xjs, projection, col_j, None)
}

#[allow(clippy::too_many_arguments)]
fn conditional_basis(
    wfin: &[f64],
    q: usize,
    common: &ScpcRequest<'_>,
    xj: &[f64],
    xjs: &[f64],
    projection: Option<ProjectionFactors<'_>>,
    col_j: usize,
    residualize: Option<&Residualize<'_>>,
) -> Result<Vec<f64>, CoreError> {
    let n = common.n;
    let k_use = common.coef.len();
    let cluster_id = common.cluster_id;
    let fe_id = common.fe_id;
    let width = q + 1;
    let mut wx = crate::zeroed(&[n, width], "conditional SCPC weights")?;
    let m_obs = xj.len() / k_use;
    let site = |i| cluster_id.map_or(i, |ids| ids[i]);
    let mut diag_g = vec![0.0_f64; n];
    for i in 0..m_obs {
        diag_g[site(i)] += xj[i * k_use + col_j] * xjs[i * k_use + col_j];
    }
    for g in 0..n {
        wx[g * width] = diag_g[g] * wfin[g * width];
    }
    let pre_frob;

    if fe_id.is_some() || residualize.is_some() {
        let mut weighted = crate::zeroed(&[m_obs, q], "fixed-effect spatial directions")?;
        for i in 0..m_obs {
            let g = site(i);
            let x = xj[i * k_use + col_j];
            for c in 0..q {
                weighted[i * q + c] = wfin[g * width + 1 + c] * x;
            }
        }
        pre_frob = {
            let diag = diag_g.as_slice();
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
        if let Some((u, v, proj_rank)) = projection {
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
    } else {
        let mut b_q = crate::zeroed(&[n, q], "conditional SCPC basis")?;
        for g in 0..n {
            b_q[g * q..(g + 1) * q].copy_from_slice(&wfin[g * width + 1..g * width + 1 + q]);
            for c in 0..q {
                wx[g * width + 1 + c] = diag_g[g] * b_q[g * q + c];
            }
        }
        pre_frob = denominator_norm(&wx, width);

        if let Some((u, v, proj_rank)) = projection {
            let mut u_cl = crate::zeroed(&[n, proj_rank], "clustered projection left factor")?;
            let mut v_cl = crate::zeroed(&[n, proj_rank], "clustered projection right factor")?;
            for i in 0..m_obs {
                let g = site(i);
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
            let mut vt_bq = crate::zeroed(&[proj_rank, q], "conditional score projection")?;
            let mut corr = crate::zeroed(&[n, q], "conditional score correction")?;
            linalg::multiply(&v_cl, &b_q, &mut vt_bq, proj_rank, n, q, true);
            linalg::multiply(&u_cl, &vt_bq, &mut corr, n, proj_rank, q, false);
            for g in 0..n {
                for c in 0..q {
                    wx[g * width + 1 + c] -= corr[g * q + c];
                }
            }
        }
    }

    if wx.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::degenerate(
            "conditional projection produced non-finite W values",
        ));
    }
    // Rotation-invariant Frobenius norm check (`spec/0.6.0/numerics.md#21`).
    let post_frob = denominator_norm(&wx, width);
    if !pre_frob.is_finite()
        || pre_frob == 0.0
        || !post_frob.is_finite()
        || post_frob <= SCALE_REL_TOL * pre_frob
    {
        return Err(CoreError::degenerate(
            "conditional projection collapsed the retained denominator subspace",
        ));
    }
    Ok(wx)
}

/// Reject zero or unresolved co-location group denominator sums before
/// projecting the conditional covariance family (`spec/0.6.0/numerics.md`).
fn check_colocation_group_degeneracy(
    wx: &[f64],
    locations: &Locations,
    width: usize,
    col_j: usize,
) -> Result<(), CoreError> {
    let n = locations.ids.len();
    let d_loc = locations.distinct_count();
    // Distinct sites retain the same denominator norm after grouping.
    if d_loc == n {
        return Ok(());
    }
    let mut group_sums = vec![0.0_f64; d_loc * width];
    linalg::add_grouped_rows(wx, &locations.ids, width, &mut group_sums);
    let num_group_norm = scaled_norm((0..d_loc).map(|g| group_sums[g * width]));
    let den_group_frob = denominator_norm(&group_sums, width);
    let den_raw_frob = denominator_norm(wx, width);
    if num_group_norm > 0.0
        && den_group_frob <= 64.0 * f64::EPSILON * (n as f64).sqrt() * den_raw_frob
    {
        return Err(CoreError::numerical_accuracy(
            "conditional denominator variance at co-location limit is too small to resolve in binary64",
        ).with_message(format!(
            "Coefficient {col_j}: co-location group denominator sums are zero or unresolved within binary64 tolerance (ratio {:.3e}).",
            den_group_frob / den_raw_frob.max(f64::MIN_POSITIVE)
        )));
    }
    Ok(())
}

fn validate_prepared_request(req: &ScpcRequest<'_>) -> Result<(), CoreError> {
    let (avc, cv_tolerance) = (req.options.avc, req.options.cv_tolerance);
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
    let m_obs = req.cluster_id.map_or(req.n, <[usize]>::len);
    // Stored within-transformed designs bypass the fixed-effect check in fitted preparation.
    if let Some(fe) = req.fe_id {
        if req.options.inference == Unconditional {
            return Err(CoreError::invalid_input(
                "unconditional SCPC does not accept absorbed fe_id",
            ));
        }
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
        let mut seen = vec![false; max_fe + 1];
        for &f in fe {
            seen[f] = true;
        }
        if seen.contains(&false) {
            return Err(CoreError::invalid_input(
                "every fixed-effect index in 0..n_fe must appear in fe_id",
            ));
        }
    }
    if let Some((u, v, rank)) = req
        .projection
        .filter(|_| req.options.inference != Unconditional)
    {
        let expected = checked_len(&[m_obs, rank])?;
        if u.len() != expected || v.len() != expected {
            return Err(CoreError::invalid_input(
                "conditional projection factor dimensions do not match",
            ));
        }
        if u.iter().chain(v).any(|val| !val.is_finite()) {
            return Err(CoreError::invalid_input(
                "conditional projection factors must be finite",
            ));
        }
    }
    Ok(())
}

// SCPC weights are homogeneous within each coefficient. Work in bounded units
// before projections and restore the score column's units only on its SE.
fn normalized_columns(values: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let mut normalized = values.to_vec();
    let scales = crate::preparation::equilibrate(&mut normalized, width);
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
    let mut projected = crate::zeroed(&[width, k_use], "unconditional SCPC projection")?;
    let (mut wj, scales) = normalized_columns(wj, k_use);
    linalg::center_columns(&mut wj, n, k_use);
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

fn finalize_scpc_output(
    phase1: ScpcPhaseOne<'_>,
    common: &ScpcRequest<'_>,
    se_vec: &[f64],
    tau_vec: &[f64],
    omsx_list: Option<&[Vec<f64>]>,
) -> Result<ScpcOutput, CoreError> {
    let ScpcPhaseOne {
        geom,
        mesh,
        selected,
        wfin,
        basis_metadata,
    } = phase1;
    drop(geom);
    let (coef, cvs, cv_tolerance) = (common.coef, common.options.cvs, common.options.cv_tolerance);
    let k_use = coef.len();
    let q = selected.q;
    let cv_loc_sol = selected.solution;
    let location_family = &selected.family;
    let q_root = (q as f64).sqrt();
    let cvfin = cv_loc_sol.cv;

    // Observed two-sided p-values MUST use inclusive tails at genuine atoms (`scpc.md` §5).
    let p_u = map_indices(k_use, |j| {
        let mut ws = ProbabilityWorkspace::new(q);
        ws.maximum(
            location_family,
            tau_vec[j].abs() / q_root,
            TailKind::Inclusive,
        )
    })?;

    let extra_cutoffs = |family: &ProbabilityFamily, cv_95| -> Result<_, CoreError> {
        if !cvs {
            return Ok(None);
        }
        let vals = map_indices(EXTRA_CV_LEVELS.len(), |idx| {
            ProbabilityWorkspace::new(q)
                .critical_with_hint(family, EXTRA_CV_LEVELS[idx], cv_tolerance, Some(cv_95))
                .map(|sol| sol.cv)
        })?;
        Ok(Some([vals[0], vals[1], cv_95, vals[2]]))
    };
    let cvs_uncond = extra_cutoffs(location_family, cvfin)?;

    let mut scpcstats = Vec::with_capacity(checked_len(&[k_use, 6])?);
    let mut critical_95 = Vec::with_capacity(k_use);
    let mut reject_95 = Vec::with_capacity(k_use);
    let mut worst_mesh_index_coef = Vec::with_capacity(k_use);
    let mut scpccvs = cvs
        .then(|| checked_len(&[k_use, 4]).map(Vec::with_capacity))
        .transpose()?;

    let conditional = omsx_list
        .map(|omegas| {
            debug_assert_eq!(omegas.len() % k_use, 0);
            let n_families = omegas.len() / k_use;
            map_indices(k_use, |j| {
                let mut ws = ProbabilityWorkspace::new(q);
                let mut best_p: Option<(f64, usize)> = None;
                let mut best_cv = 0.0_f64;
                let mut best_extra: Option<[f64; 4]> = None;
                for f in 0..n_families {
                    let family = ProbabilityFamily::new(&omegas[f * k_use + j], q + 1, q)?;
                    let cv = ws
                        .critical_with_hint(&family, 0.05, cv_tolerance, Some(cvfin))?
                        .cv;
                    let p = ws.maximum(&family, tau_vec[j].abs() / q_root, TailKind::Inclusive)?;
                    let extra = extra_cutoffs(&family, cv)?;
                    if best_p.is_none_or(|prev| p.0 > prev.0) {
                        best_p = Some(p);
                    }
                    best_cv = best_cv.max(cv);
                    if let Some(ex) = extra {
                        match &mut best_extra {
                            Some(prev) => {
                                for (a, b) in prev.iter_mut().zip(ex) {
                                    *a = a.max(b);
                                }
                            }
                            None => best_extra = Some(ex),
                        }
                    }
                }
                Ok((
                    best_p.expect("at least one conditional family"),
                    best_cv,
                    best_extra,
                ))
            })
        })
        .transpose()?;

    for (j, mut p) in p_u.into_iter().enumerate() {
        let mut cv = cvfin;
        let mut cutoffs = cvs_uncond;
        if let Some(results) = &conditional {
            let (p_cond, cv_cond, cutoffs_cond) = results[j];
            if p_cond.0 > p.0 {
                p = p_cond;
            }
            cv = cv.max(cv_cond);
            if let (Some(row), Some(extra)) = (&mut cutoffs, cutoffs_cond) {
                for (value, candidate) in row.iter_mut().zip(extra) {
                    *value = value.max(candidate);
                }
            }
        }
        let (beta, se, t) = (coef[j], se_vec[j], tau_vec[j]);
        scpcstats.extend([beta, se, t, p.0, beta - cv * se, beta + cv * se]);
        critical_95.push(cv);
        reject_95.push(t.abs() > cv);
        worst_mesh_index_coef.push(p.1);
        if let (Some(out), Some(row)) = (&mut scpccvs, cutoffs) {
            out.extend(row);
        }
    }

    let mut advisory_flags =
        AdvisoryFlags::for_basis(&basis_metadata).with(AdvisoryFlags::FINITE_MESH_CALIBRATION);
    if basis_metadata.kind == BasisKind::Nystrom {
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
        tied: basis_metadata.retained_tie_count > 0,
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
    selected: SelectedPrefix,
    wfin: Vec<f64>,
    basis_metadata: BasisMetadata,
}

fn project_conditional_family(
    geom: &UnitDiameterGeometry<'_>,
    wfin: &[f64],
    q: usize,
    common: &ScpcRequest<'_>,
    family: &ConditionalFamily<'_>,
    residualize: Option<&Residualize<'_>>,
) -> Result<Vec<Vec<f64>>, CoreError> {
    let k_use = common.coef.len();
    let (xj, _) = normalized_columns(family.xj, k_use);
    let width = q + 1;
    let project_col = |j, host: Option<&Residualize<'_>>| {
        let wx = conditional_basis(wfin, q, common, &xj, family.xjs, family.projection, j, host)?;
        check_colocation_group_degeneracy(&wx, geom.locations(), width, j)?;
        Ok(normalize_covariance_basis(wx))
    };
    if residualize.is_some() {
        (0..k_use).map(|j| project_col(j, residualize)).collect()
    } else {
        map_indices(k_use, |j| project_col(j, None))
    }
}

fn project_conditional_weights(
    geom: &UnitDiameterGeometry<'_>,
    wfin: &[f64],
    q: usize,
    common: &ScpcRequest<'_>,
    extra_conditional: &[ConditionalFamily<'_>],
    residualize: Option<&Residualize<'_>>,
) -> Result<Vec<Vec<f64>>, CoreError> {
    let primary = ConditionalFamily {
        xj: common.xj.expect("validated conditional xj"),
        xjs: common.xjs.expect("validated conditional xjs"),
        projection: common.projection,
    };
    let mut out = project_conditional_family(geom, wfin, q, common, &primary, residualize)?;
    for alt in extra_conditional {
        out.extend(project_conditional_family(
            geom,
            wfin,
            q,
            common,
            alt,
            residualize,
        )?);
    }
    Ok(out)
}

fn finish_scpc_pipeline(
    phase1: ScpcPhaseOne<'_>,
    common: &ScpcRequest<'_>,
    residualize: Option<&Residualize<'_>>,
    extra_conditional: &[ConditionalFamily<'_>],
) -> Result<ScpcOutput, CoreError> {
    let q = phase1.selected.q;
    let width = q + 1;
    // Host fixed-effect callbacks execute strictly on the initiating thread without requiring Sync.
    let conditional = common.options.inference != Unconditional;
    let precomputed_wx = (conditional && residualize.is_some())
        .then(|| {
            project_conditional_weights(
                &phase1.geom,
                &phase1.wfin,
                q,
                common,
                extra_conditional,
                residualize,
            )
        })
        .transpose()?;

    run_with_threads(common.options.nthreads, || {
        let wx_list = if !conditional {
            None
        } else if precomputed_wx.is_some() {
            precomputed_wx
        } else {
            Some(project_conditional_weights(
                &phase1.geom,
                &phase1.wfin,
                q,
                common,
                extra_conditional,
                None,
            )?)
        };

        let (se_vec, tau_vec) =
            compute_uncond_stats(&phase1.wfin, common.wj, common.n, q, common.coef)?;
        let omsx_list = wx_list
            .map(|wx| {
                let wx_refs: Vec<&[f64]> = wx.iter().map(Vec::as_slice).collect();
                project_mesh_omegas(&phase1.geom, &wx_refs, width, &phase1.mesh.rates_norm)
            })
            .transpose()?;

        finalize_scpc_output(phase1, common, &se_vec, &tau_vec, omsx_list.as_deref())
    })?
}

pub(crate) fn run_scpc_prepared(
    common: ScpcRequest<'_>,
    residualize: Option<&Residualize<'_>>,
    extra_conditional: &[ConditionalFamily<'_>],
) -> Result<ScpcOutput, CoreError> {
    // Fitted preparation checks sample and array dimensions, site membership,
    // and finiteness of the influence and direction arrays before this call.
    validate_prepared_request(&common)?;
    let n = common.n;
    let (exact, q_limit, subsets_opt) = match common.options.geometry {
        ScpcGeometry::Exact => (true, n - 1, None),
        ScpcGeometry::Nystrom {
            seed,
            landmarks,
            samples,
        } => {
            if landmarks < 2 || samples == 0 {
                return Err(CoreError::invalid_input(
                    "invalid Nystrom landmark or sampling parameters",
                ));
            }
            let m = landmarks.min(n);
            (false, m - 1, Some(generate_landmarks(n, m, samples, seed)?))
        }
    };

    let use_dense = exact && n <= DENSE_EIGEN_LIMIT;
    let phase1 = run_with_threads(
        common.options.nthreads,
        || -> Result<ScpcPhaseOne<'_>, CoreError> {
            let geom =
                UnitDiameterGeometry::new(common.coords, n, common.d, common.metric, use_dense)?;
            let mesh = DecayMesh::build(&geom, common.options.avc, false)?;
            let c0_norm = mesh.summary.c0_norm.expect("calibrated normalized c0");
            let distmat = use_dense.then(|| geom.dense_norm_matrix()).transpose()?;

            let mut qmax = q_limit.min(INITIAL_PREFIX_LIMIT);
            let next_qmax = |cur: usize| -> Result<usize, CoreError> {
                let next = q_limit.min(cur * 2);
                if distmat.is_none()
                    && subsets_opt.is_none()
                    && !crate::basis::can_solve_tiled(n, next)
                {
                    return Err(CoreError::resource_limit(
                        "exact tiled SCPC prefix expansion exceeded partial eigensolver capacity",
                    )
                    .with_message(format!(
                        "Tiled exact SCPC cannot expand prefix to q={next} for n={n}; use Nystrom geometry instead."
                    )));
                }
                Ok(next)
            };
            let (weights, blocks, selected) = loop {
                let (weights, blocks) = match (distmat.as_deref(), subsets_opt.as_deref()) {
                    (Some(dm), None) => scpc_basis(dm, n, c0_norm, qmax)?.into_prefix(),
                    (None, None) => scpc_basis_tiled(&geom, c0_norm, qmax)?.into_prefix(),
                    (None, Some(subsets)) => {
                        landmark_basis_prepared(&geom, subsets, c0_norm, qmax, true)?
                    }
                    _ => unreachable!(),
                };
                if blocks.cutoff_tied {
                    if qmax < q_limit {
                        qmax = next_qmax(qmax)?;
                        continue;
                    }
                    return Err(if exact {
                        CoreError::tied("requested prefix splits a positive block within SCPC dimension limit")
                        .with_message(format!(
                            "SCPC prefix q={qmax} splits a tied positive eigenspace at the sample dimension limit."
                        ))
                    } else {
                        CoreError::tied("Nyström component limit splits the leading eigenspace; increase landmarks or request exact SCPC")
                    });
                }
                let full_width = qmax + 1;
                let oms = project_mesh_omegas(&geom, &[&weights], full_width, &mesh.rates_norm)?
                    .remove(0);
                let Some(selected) =
                    select_final_q(&oms, full_width, &blocks.ends, common.options.cv_tolerance)?
                else {
                    let tau = crate::basis::tau_floor(n);
                    return Err(CoreError::degenerate(
                        "SCPC has no complete positive spatial eigenspace",
                    )
                    .with_message(format!(
                        "SCPC has no complete positive spatial block (tau_floor={tau:.3e})."
                    )));
                };
                if selected.q == blocks.retained_rank() && blocks.more_positive && qmax < q_limit {
                    qmax = next_qmax(qmax)?;
                    continue;
                }
                break (weights, blocks, selected);
            };
            drop(distmat);

            let q = selected.q;
            let kind = if exact {
                BasisKind::Exact
            } else {
                BasisKind::Nystrom
            };
            let basis_metadata = rank_metadata(
                kind,
                qmax,
                q,
                blocks.retained_rank(),
                blocks.more_positive,
                &blocks.ends,
            );
            let wfin = if q == qmax {
                weights
            } else {
                let width = q + 1;
                let mut prefix = Vec::with_capacity(checked_len(&[n, width])?);
                for row in weights.chunks_exact(qmax + 1) {
                    prefix.extend_from_slice(&row[..width]);
                }
                prefix
            };
            Ok(ScpcPhaseOne {
                geom,
                mesh,
                selected,
                wfin,
                basis_metadata,
            })
        },
    )??;

    finish_scpc_pipeline(phase1, &common, residualize, extra_conditional)
}

#[cfg(test)]
mod tests;
