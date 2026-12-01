//! Spatially Varying Parameters (`SVP.pdf`, Müller & Watson 2025) test and scale estimator.

pub mod imhof;
mod nystrom_lbm;
pub mod scale;

#[cfg(test)]
mod tests;

use crate::basis;
use crate::contract::{AdvisoryFlags, BasisMetadata, DecayMeshSummary, DistanceUnits, RateUnits};
use crate::covariance::{self, Kernel};
use crate::distance::{Metric, UnitDiameterGeometry};
use crate::mesh::DecayMesh;
use crate::threads::{collect_mapped, run_with_threads, use_parallel};
use crate::{checked_len, CoreError};
use imhof::{eval_max_pvalue, prepare_family, solve_critical_value, solve_kappa_50};
use nystrom_lbm::{compute_lbm_basis, LbmBasis};

pub use nystrom_lbm::SvpGeometry;
pub use scale::{run_svp_scale, SvpScaleOutput, SvpScaleRequest};

const MAX_AUTO_Q: usize = 50;
const STANDARD_ALPHAS: [f64; 3] = [0.10, 0.05, 0.01];
const DEGENERATE_SCORE_RATIO: f64 = 1e-12;

/// Request for `svptest` (`SVP.pdf` Sections 2–4.2 & 6).
#[derive(Clone, Copy, Debug)]
pub struct SvpTestRequest<'a> {
    pub coords: &'a [f64],
    pub n_sites: usize,
    pub d: usize,
    pub metric: Metric,
    /// Row-major `n_sites x k_coef` site-summed regression scores (`x_l * e_l` or `xhat_l * e_l`).
    pub site_scores: &'a [f64],
    pub k_coef: usize,
    /// Target average pairwise correlation `rho_bar` (default `0.01`).
    pub avc: f64,
    /// Fixed number of LBM eigenvectors `q`, or `None` to select optimal `q* in [2, 50]`.
    pub q: Option<usize>,
    /// Target size `alpha` used for `q*` selection and `cv_alpha` / `reject_alpha` (default `0.05`).
    pub alpha: f64,
    /// Bisection tolerance for critical-value calibration (default `1e-5`).
    pub cv_tolerance: f64,
    pub geometry: SvpGeometry,
    pub nthreads: Option<usize>,
}

/// Output of `svptest`.
#[derive(Clone, Debug)]
pub struct SvpTestOutput {
    pub statistic: Vec<f64>,
    pub pvalue: Vec<f64>,
    pub reject_10: Vec<bool>,
    pub reject_05: Vec<bool>,
    pub reject_01: Vec<bool>,
    pub reject_alpha: Vec<bool>,
    pub worst_mesh_index: Vec<usize>,
    pub q: usize,
    pub q_auto: bool,
    pub alpha: f64,
    pub cv_10: f64,
    pub cv_05: f64,
    pub cv_01: f64,
    pub cv_alpha: f64,
    pub cv_alpha_bracket: [f64; 2],
    /// Paper-scaled eigenvalues `lambda_j = tilde_lambda_j / m` for `j = 1..=q`.
    pub eigenvalues: Vec<f64>,
    pub q_candidates: Vec<usize>,
    /// `kappa_50(q) = tilde_kappa_50 / sqrt(m)` for each candidate in `q_candidates` (when `q_auto`).
    pub q_kappa_50: Vec<f64>,
    pub basis_metadata: BasisMetadata,
    pub mesh_summary: DecayMeshSummary,
    pub advisory_flags: AdvisoryFlags,
    pub diameter: f64,
    pub distance_units: DistanceUnits,
    pub rate_units: RateUnits,
}

/// Shared geometry + LBM basis preparation used by both `svptest` and `svpscale`.
pub(crate) struct PreparedSvpGeometry<'a> {
    pub(crate) geom: UnitDiameterGeometry<'a>,
    pub(crate) lbm: LbmBasis,
    pub(crate) m: usize,
}

pub(crate) fn prepare_svp_geometry<'a>(
    coords: &'a [f64],
    n_sites: usize,
    d: usize,
    metric: Metric,
    q_fixed: Option<usize>,
    q_cap: usize,
    geometry: SvpGeometry,
) -> Result<PreparedSvpGeometry<'a>, CoreError> {
    if n_sites < 3 {
        return Err(CoreError::invalid_input(
            "SVP requires at least 3 spatial sites",
        ));
    }
    let cache_dense = matches!(geometry, SvpGeometry::Exact) && n_sites <= 4096;
    let geom = UnitDiameterGeometry::new(coords, n_sites, d, metric, cache_dense)?;
    let lbm = compute_lbm_basis(coords, n_sites, d, metric, &geom, q_fixed, q_cap, geometry)?;
    Ok(PreparedSvpGeometry {
        geom,
        lbm,
        m: n_sites,
    })
}

pub(crate) fn project_centered_omegas(
    geom: &UnitDiameterGeometry<'_>,
    basis_u: &[f64],
    width: usize,
    rates_norm: &[f64],
) -> Result<Vec<Vec<f64>>, CoreError> {
    if rates_norm.is_empty() {
        let exact = covariance::independence_limit(geom.locations(), basis_u, width)?;
        return Ok(vec![exact]);
    }
    let kernels: Vec<Kernel> = rates_norm
        .iter()
        .map(|&c| {
            if c < 0.01 {
                Kernel::ProjectedSmallDecay(c)
            } else {
                Kernel::Exponential(c)
            }
        })
        .collect();
    let grid = covariance::project_kernels(
        geom.n(),
        &[basis_u],
        width,
        &kernels,
        |i, j, ni, nj, tile| geom.fill_tile_norm(i, j, ni, nj, tile),
    )?;
    let mat_len = width * width;
    let mut omegas = Vec::with_capacity(rates_norm.len() + 1);
    for (&c, chunk) in rates_norm.iter().zip(grid.chunks_exact(mat_len)) {
        if c < 0.01 {
            // ProjectedSmallDecay evaluates 0.5 * (exp(-c d) - 1) / c; multiply by 2c for U' K(c) U.
            let scale = 2.0 * c;
            omegas.push(chunk.iter().map(|&v| v * scale).collect());
        } else {
            omegas.push(chunk.to_vec());
        }
    }
    omegas.push(covariance::independence_limit(
        geom.locations(),
        basis_u,
        width,
    )?);
    Ok(omegas)
}

pub(crate) fn validate_scores(
    site_scores: &[f64],
    n_sites: usize,
    k_coef: usize,
) -> Result<(), CoreError> {
    if k_coef == 0 {
        return Err(CoreError::invalid_input(
            "SVP requires at least one score column",
        ));
    }
    if site_scores.len() != checked_len(&[n_sites, k_coef])? {
        return Err(CoreError::invalid_input(
            "SVP score matrix dimensions do not match n_sites x k_coef",
        ));
    }
    if site_scores.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "SVP site scores must contain only finite entries",
        ));
    }
    Ok(())
}

/// Project `U_q' s_j` for a single column `j` and check non-degeneracy.
pub(crate) fn project_score_column(
    u: &[f64],
    u_stride: usize,
    q: usize,
    site_scores: &[f64],
    k_coef: usize,
    col_j: usize,
    m: usize,
) -> Result<(Vec<f64>, f64), CoreError> {
    let mut s_max = 0.0_f64;
    for i in 0..m {
        s_max = s_max.max(site_scores[i * k_coef + col_j].abs());
    }
    if s_max == 0.0 || !s_max.is_finite() {
        return Err(
            CoreError::degenerate("SVP projected regression score is zero or degenerate")
                .with_message(format!(
                    "Coefficient {col_j} has zero or non-finite spatial score."
                )),
        );
    }
    let inv_s_max = s_max.recip();
    let mut s_norm_sq = 0.0_f64;
    let mut y_q = vec![0.0_f64; q];
    for i in 0..m {
        let s = site_scores[i * k_coef + col_j] * inv_s_max;
        s_norm_sq += s * s;
        let u_row = &u[i * u_stride..i * u_stride + q];
        for (dst, &u_val) in y_q.iter_mut().zip(u_row) {
            *dst += u_val * s;
        }
    }
    let y_norm_sq: f64 = y_q.iter().map(|v| v * v).sum();
    if y_norm_sq <= (DEGENERATE_SCORE_RATIO * DEGENERATE_SCORE_RATIO) * s_norm_sq {
        return Err(
            CoreError::degenerate("SVP projected regression score is zero or degenerate")
                .with_message(format!(
                    "Coefficient {col_j} has zero or degenerate projected spatial score (||U_q' s||_2 / ||s||_2 <= {DEGENERATE_SCORE_RATIO:.1e})."
                )),
        );
    }
    Ok((y_q, s_max))
}

pub(crate) struct OptimalQSelection {
    pub(crate) q: usize,
    pub(crate) candidates: Vec<usize>,
    pub(crate) kappas: Vec<f64>,
    pub(crate) family: Vec<imhof::PreparedSvpCovariance>,
    pub(crate) cv_alpha: f64,
    pub(crate) cv_alpha_bracket: [f64; 2],
}

pub(crate) fn normalize_lbm_eigenvalues(raw: &[f64]) -> Vec<f64> {
    let scale = 1.0 / (std::f64::consts::PI * std::f64::consts::PI * raw[0]);
    raw.iter().map(|&v| v * scale).collect()
}

pub(crate) fn select_optimal_q(
    omegas_max: &[Vec<f64>],
    q_max: usize,
    lambdas_all: &[f64],
    blocks: &crate::basis::PositiveBlocks,
    alpha: f64,
    cv_tolerance: f64,
) -> Result<OptimalQSelection, CoreError> {
    let candidates: Vec<usize> = blocks
        .ends
        .iter()
        .copied()
        .filter(|&end| (2..=MAX_AUTO_Q).contains(&end))
        .collect();
    if candidates.is_empty() {
        return Err(CoreError::calibration(
            "no complete LBM eigenvalue block in [2, 50] for automatic q selection",
        ));
    }
    let eval_candidate = |&q_cand: &usize| -> Result<_, CoreError> {
        let lam_q = &lambdas_all[..q_cand];
        let family = prepare_family(omegas_max, q_max, lam_q, q_cand)?;
        let mut work = Vec::new();
        let (cv_a, bracket_a, _) =
            solve_critical_value(&family, lam_q, alpha, cv_tolerance, &mut work)?;
        let kappa = solve_kappa_50(lam_q, cv_a)?;
        Ok((q_cand, kappa, family, cv_a, bracket_a))
    };
    let results = collect_mapped::<_, _, _, Result<Vec<_>, CoreError>>(
        0..candidates.len(),
        use_parallel() && candidates.len() > 1,
        |i| eval_candidate(&candidates[i]),
    )?;
    let kappas: Vec<f64> = results.iter().map(|r| r.1).collect();
    let best = results
        .into_iter()
        .filter(|r| r.1.is_finite())
        .min_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
        .ok_or_else(|| {
            CoreError::calibration(
                "no candidate q in [2, 50] achieved 50% power at target size alpha",
            )
        })?;
    Ok(OptimalQSelection {
        q: best.0,
        candidates,
        kappas,
        family: best.2,
        cv_alpha: best.3,
        cv_alpha_bracket: best.4,
    })
}

pub fn run_svp_test(request: &SvpTestRequest<'_>) -> Result<SvpTestOutput, CoreError> {
    crate::threads::check_native_process()?;
    validate_scores(request.site_scores, request.n_sites, request.k_coef)?;
    if !request.avc.is_finite() || request.avc <= 0.0 || request.avc >= 1.0 {
        return Err(CoreError::invalid_input(
            "SVP avc must lie strictly between 0 and 1",
        ));
    }
    if !request.alpha.is_finite() || request.alpha <= 0.0 || request.alpha >= 1.0 {
        return Err(CoreError::invalid_input(
            "SVP alpha must lie strictly between 0 and 1",
        ));
    }
    if !request.cv_tolerance.is_finite() || request.cv_tolerance <= 0.0 {
        return Err(CoreError::invalid_input(
            "SVP cv_tolerance must be finite and positive",
        ));
    }

    run_with_threads(request.nthreads, || {
        let prep = prepare_svp_geometry(
            request.coords,
            request.n_sites,
            request.d,
            request.metric,
            request.q,
            MAX_AUTO_Q,
            request.geometry,
        )?;
        let m = prep.m;
        let q_max = prep.lbm.eigenvalues_raw.len();
        let mesh = DecayMesh::build(&prep.geom, request.avc, false)?;
        let omegas_max =
            project_centered_omegas(&prep.geom, &prep.lbm.vectors, q_max, &mesh.rates_norm)?;

        let lambdas_all = normalize_lbm_eigenvalues(&prep.lbm.eigenvalues_raw);

        let (q_sel, q_candidates, q_kappa_50, selected_family, cv_alpha, cv_alpha_bracket) =
            if let Some(q) = request.q {
                let family = prepare_family(&omegas_max, q_max, &lambdas_all[..q], q)?;
                let mut work = Vec::new();
                let (cv_a, bracket_a, _) = solve_critical_value(
                    &family,
                    &lambdas_all[..q],
                    request.alpha,
                    request.cv_tolerance,
                    &mut work,
                )?;
                (q, vec![q], Vec::new(), family, cv_a, bracket_a)
            } else {
                let sel = select_optimal_q(
                    &omegas_max,
                    q_max,
                    &lambdas_all,
                    &prep.lbm.blocks,
                    request.alpha,
                    request.cv_tolerance,
                )?;
                (
                    sel.q,
                    sel.candidates,
                    sel.kappas,
                    sel.family,
                    sel.cv_alpha,
                    sel.cv_alpha_bracket,
                )
            };

        let lam_sel = &lambdas_all[..q_sel];
        let mut work = Vec::new();
        let mut std_cvs = [0.0_f64; 3];
        for (slot, &lvl) in std_cvs.iter_mut().zip(&STANDARD_ALPHAS) {
            if (lvl - request.alpha).abs() <= 1e-12 {
                *slot = cv_alpha;
            } else {
                *slot = solve_critical_value(
                    &selected_family,
                    lam_sel,
                    lvl,
                    request.cv_tolerance,
                    &mut work,
                )?
                .0;
            }
        }

        let k_coef = request.k_coef;
        let mut statistic = Vec::with_capacity(k_coef);
        let mut pvalue = Vec::with_capacity(k_coef);
        let mut reject_10 = Vec::with_capacity(k_coef);
        let mut reject_05 = Vec::with_capacity(k_coef);
        let mut reject_01 = Vec::with_capacity(k_coef);
        let mut reject_alpha = Vec::with_capacity(k_coef);
        let mut worst_mesh_index = Vec::with_capacity(k_coef);

        for col_j in 0..k_coef {
            let (y_q, _) = project_score_column(
                &prep.lbm.vectors,
                q_max,
                q_sel,
                request.site_scores,
                k_coef,
                col_j,
                m,
            )?;
            let denom: f64 = y_q.iter().map(|v| v * v).sum();
            let numer: f64 = y_q.iter().zip(lam_sel).map(|(&y, &l)| l * y * y).sum();
            let stat = (numer / denom).clamp(lam_sel[q_sel - 1], lam_sel[0]);
            let (pval, worst_idx) = eval_max_pvalue(&selected_family, lam_sel, stat, &mut work)?;
            statistic.push(stat);
            pvalue.push(pval);
            reject_10.push(stat > std_cvs[0]);
            reject_05.push(stat > std_cvs[1]);
            reject_01.push(stat > std_cvs[2]);
            reject_alpha.push(stat > cv_alpha);
            worst_mesh_index.push(worst_idx);
        }

        let basis_metadata = basis::rank_metadata(
            prep.lbm.metadata.kind,
            request.q.unwrap_or(q_sel),
            q_sel,
            prep.lbm.eigenvalues_raw.len(),
            prep.lbm.blocks.more_positive,
            &prep.lbm.blocks.ends,
        );
        let mut flags = AdvisoryFlags::for_basis(&basis_metadata);
        flags.insert(AdvisoryFlags::FINITE_MESH_CALIBRATION);
        if matches!(request.geometry, SvpGeometry::Nystrom { .. }) {
            flags.insert(AdvisoryFlags::NYSTROM_APPROXIMATION);
        }

        Ok(SvpTestOutput {
            statistic,
            pvalue,
            reject_10,
            reject_05,
            reject_01,
            reject_alpha,
            worst_mesh_index,
            q: q_sel,
            q_auto: request.q.is_none(),
            alpha: request.alpha,
            cv_10: std_cvs[0],
            cv_05: std_cvs[1],
            cv_01: std_cvs[2],
            cv_alpha,
            cv_alpha_bracket,
            eigenvalues: lam_sel.to_vec(),
            q_candidates,
            q_kappa_50,
            basis_metadata,
            mesh_summary: mesh.summary,
            advisory_flags: flags,
            diameter: prep.geom.diameter,
            distance_units: prep.geom.metric().distance_units(),
            rate_units: prep.geom.metric().rate_units(),
        })
    })?
}
