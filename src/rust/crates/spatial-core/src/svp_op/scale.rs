//! Section 4.3 nearly median-unbiased scale estimator (`SVP.pdf` §4.3 & Appendix,
//! Müller & Wang 2019).

use super::imhof::validated_symmetric_matrix;
use super::nystrom_lbm::SvpGeometry;
use super::{
    prepare_svp_geometry, project_centered_omegas, project_score_column, select_optimal_q,
    validate_scores, MAX_AUTO_Q,
};
use crate::calibration::calibrate_geometry;
use crate::contract::{AdvisoryFlags, BasisMetadata, DistanceUnits, DrawProvenance};
use crate::distance::Metric;
use crate::linalg::{self, log_sum_exp};
use crate::rng::{draw_standard_normal_matrix, RngStream};
use crate::threads::{collect_mapped, run_with_threads, use_parallel};
use crate::{basis, checked_len, CoreError};
use rayon::prelude::*;
use std::borrow::Cow;
use std::f64::consts::PI;

const N_C: usize = 5;
const N_PSI: usize = 20;
pub const SVP_SCALE_GRID_LEN: usize = N_C * N_PSI;
const MIN_SCALE_DRAWS: usize = 500;
const D_GRID_POINTS: usize = 48;
const GAMMA_TABLE_POINTS: usize = 4096;

/// Request for `svpscale` (`SVP.pdf` §4.3).
#[derive(Clone, Copy, Debug)]
pub struct SvpScaleRequest<'a> {
    pub coords: &'a [f64],
    pub n_sites: usize,
    pub d: usize,
    pub metric: Metric,
    /// Row-major `n_sites x k_coef` site-summed regression scores (`x_l * e_l` or `xhat_l * e_l`).
    pub site_scores: &'a [f64],
    /// Observation-level squared direction sums `sum_i d_{i,j}^2` for each requested coefficient.
    pub direction_sq_sums: &'a [f64],
    pub k_coef: usize,
    /// Target average pairwise correlation `rho_bar` (default `0.01`).
    pub avc: f64,
    /// Fixed number of LBM eigenvectors `q`, or `None` to select optimal `q* in [2, 50]` at `alpha = 0.05`.
    pub q: Option<usize>,
    /// Physical reference distance `d_0` for `sigma_delta_beta` (defaults to 1,000,000 m if geographic, 1.0 if Euclidean).
    pub reference_distance: Option<f64>,
    pub seed: u32,
    pub nrep: usize,
    pub max_iter: usize,
    /// Optional pre-solved 100-element Lagrange multipliers for instant evaluation on repeated regressions.
    pub multipliers: Option<&'a [f64]>,
    pub geometry: SvpGeometry,
    pub nthreads: Option<usize>,
}

/// Output of `svpscale`.
#[derive(Clone, Debug)]
pub struct SvpScaleOutput {
    /// Nearly median-unbiased unit-diameter LBM scale `kappa_hat_unit` (`max SD` across unit diameter).
    pub kappa_unit: Vec<f64>,
    /// Physical-unit LBM scale `kappa_hat_phys = kappa_unit / sqrt(diameter)`.
    pub kappa_phys: Vec<f64>,
    /// Implied SD of coefficient change over `reference_distance`: `kappa_unit * sqrt(d_0 / diameter)`.
    pub sigma_delta_beta: Vec<f64>,
    /// Raw scale-equivariant estimate `psi_hat` in `1 / pi^2`-normalized LBM units.
    pub psi_hat: Vec<f64>,
    pub reference_distance: f64,
    pub q: usize,
    pub q_auto: bool,
    pub diameter: f64,
    pub distance_units: DistanceUnits,
    pub c_grid: Vec<f64>,
    pub psi_grid: Vec<f64>,
    pub multipliers: Vec<f64>,
    pub max_constraint_violation: f64,
    pub iterations: usize,
    pub converged: bool,
    pub basis_metadata: BasisMetadata,
    pub draw_provenance: DrawProvenance,
    pub advisory_flags: AdvisoryFlags,
}

/// Regularized lower incomplete gamma `P(a, x) = gamma(a, x) / Gamma(a)` for `a > 0, x >= 0`.
pub(crate) fn regularized_gamma_p(a: f64, x: f64) -> Result<f64, CoreError> {
    if !a.is_finite() || a <= 0.0 || x.is_nan() {
        return Err(CoreError::numerical_accuracy(
            "invalid incomplete gamma arguments",
        ));
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    if x.is_infinite() {
        return Ok(1.0);
    }
    let ln_gamma_a = libm::lgamma(a);
    let log_pref = -x + a * x.ln() - ln_gamma_a;
    if log_pref < -745.0 {
        return Ok(if x < a + 1.0 { 0.0 } else { 1.0 });
    }
    let pref = log_pref.exp();

    let max_steps = 500 + 2 * (a.sqrt() as usize);
    if x < a + 1.0 {
        let mut ap = a;
        let mut del = 1.0 / a;
        let mut sum = del;
        for _ in 0..max_steps {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() <= sum.abs() * (4.0 * f64::EPSILON) {
                return Ok((sum * pref).clamp(0.0, 1.0));
            }
        }
        Err(CoreError::numerical_accuracy(
            "incomplete gamma series failed to converge",
        ))
    } else {
        // Modified Lentz method for Q(a, x) = 1 - P(a, x).
        let tiny = 1e-300_f64;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = if b.abs() < tiny { 1.0 / tiny } else { 1.0 / b };
        let mut h = d;
        for i in 1..=max_steps {
            let fi = i as f64;
            let an = -fi * (fi - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() <= 4.0 * f64::EPSILON {
                let q_val = (h * pref).clamp(0.0, 1.0);
                return Ok((1.0 - q_val).clamp(0.0, 1.0));
            }
        }
        Err(CoreError::numerical_accuracy(
            "incomplete gamma continued fraction failed to converge",
        ))
    }
}

/// 1D cubic-Hermite table for `P(a, t)` over `u = ln(t)` on the active `(1e-14, 1 - 1e-14)` range.
pub(crate) struct GammaTable {
    u_min: f64,
    u_max: f64,
    inv_h: f64,
    h: f64,
    values: Vec<f64>,
    derivs: Vec<f64>,
}

impl GammaTable {
    pub(crate) fn new(a: f64) -> Result<Self, CoreError> {
        let ln_gamma_a = libm::lgamma(a);
        // Locate support bounds [t_min, t_max] where P(a, t_min) <= 1e-14 and 1 - P(a, t_max) <= 1e-14.
        let mut t_min = (a * 0.5).max(1e-6);
        while t_min > 1e-30 && regularized_gamma_p(a, t_min)? > 1e-14 {
            t_min *= 0.25;
        }
        let mut t_max = (a + 10.0).max(4.0);
        while regularized_gamma_p(a, t_max)? < 1.0 - 1e-14 && t_max < 1e6 {
            t_max *= 1.5;
        }
        let u_min = t_min.ln();
        let u_max = t_max.ln();
        let h = (u_max - u_min) / ((GAMMA_TABLE_POINTS - 1) as f64);
        let inv_h = h.recip();
        let mut values = Vec::with_capacity(GAMMA_TABLE_POINTS);
        let mut derivs = Vec::with_capacity(GAMMA_TABLE_POINTS);
        for k in 0..GAMMA_TABLE_POINTS {
            let u = u_min + (k as f64) * h;
            let t = u.exp();
            values.push(regularized_gamma_p(a, t)?);
            // dP/du = t * dP/dt = exp(-t + a * ln(t) - lgamma(a)).
            let log_deriv = -t + a * u - ln_gamma_a;
            derivs.push(if log_deriv < -745.0 {
                0.0
            } else {
                log_deriv.exp()
            });
        }
        Ok(Self {
            u_min,
            u_max,
            inv_h,
            h,
            values,
            derivs,
        })
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn eval(&self, t: f64) -> f64 {
        if t <= 0.0 {
            0.0
        } else {
            self.eval_log(t.ln())
        }
    }

    #[inline]
    pub(crate) fn eval_log(&self, u: f64) -> f64 {
        if u <= self.u_min {
            return 0.0;
        }
        if u >= self.u_max {
            return 1.0;
        }
        let pos = (u - self.u_min) * self.inv_h;
        let idx = (pos as usize).min(GAMMA_TABLE_POINTS - 2);
        let s = (pos - idx as f64).clamp(0.0, 1.0);
        let s2 = s * s;
        let s3 = s2 * s;
        let h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
        let h10 = s3 - 2.0 * s2 + s;
        let h01 = -2.0 * s3 + 3.0 * s2;
        let h11 = s3 - s2;
        (h00 * self.values[idx]
            + h10 * self.h * self.derivs[idx]
            + h01 * self.values[idx + 1]
            + h11 * self.h * self.derivs[idx + 1])
            .clamp(0.0, 1.0)
    }
}

struct ThetaComponent {
    psi: f64,
    weight: f64,
    sym_sqrt: Vec<f64>,
    vecs: Vec<f64>,
    inv_vals: Vec<f64>,
    log_det: f64,
}

impl ThetaComponent {
    fn from_covariance(psi: f64, weight: f64, omega: &[f64], q: usize) -> Result<Self, CoreError> {
        let mut sym = validated_symmetric_matrix(omega, q, q)?;
        let eigen = basis::dense_eigen(&mut sym, q, q)?;
        let lmax = eigen.values[0];
        if !lmax.is_finite() || lmax <= 0.0 {
            return Err(CoreError::degenerate(
                "SVP covariance matrix is not positive definite",
            ));
        }
        let pd_floor = f64::EPSILON * lmax;
        if eigen
            .values
            .iter()
            .any(|&v| !v.is_finite() || v <= pd_floor || !v.recip().is_finite())
        {
            return Err(CoreError::degenerate(
                "SVP covariance matrix is singular or indefinite",
            ));
        }
        let mut sym_sqrt = vec![0.0_f64; q * q];
        let mut inv_vals = Vec::with_capacity(q);
        let mut log_det = 0.0_f64;
        for (k, &lam) in eigen.values.iter().enumerate() {
            let s = lam.sqrt();
            inv_vals.push(lam.recip());
            log_det += lam.ln();
            let vk = &eigen.vectors[k * q..(k + 1) * q];
            for i in 0..q {
                let sv_i = s * vk[i];
                let row = &mut sym_sqrt[i * q..(i + 1) * q];
                for j in i..q {
                    row[j] += sv_i * vk[j];
                }
            }
        }
        for i in 0..q {
            for j in 0..i {
                sym_sqrt[i * q + j] = sym_sqrt[j * q + i];
            }
        }
        Ok(Self {
            psi,
            weight,
            sym_sqrt,
            vecs: eigen.vectors,
            inv_vals,
            log_det,
        })
    }

    #[inline]
    fn quad_form(&self, x: &[f64], q: usize) -> f64 {
        let mut acc = 0.0_f64;
        for (row, &inv_lam) in self.vecs.chunks_exact(q).zip(&self.inv_vals) {
            let dot: f64 = row.iter().zip(x).map(|(&v, &xj)| v * xj).sum();
            acc += inv_lam * dot * dot;
        }
        acc
    }
}

#[inline]
fn eval_radial_terms(
    psi: f64,
    (d, log_d): (f64, f64),
    log_half_psi2_qv: f64,
    inv_sqrt_qv: f64,
    rho_a: f64,
    (tab_a, tab_ap1): (&GammaTable, &GammaTable),
) -> (f64, f64) {
    let u = log_half_psi2_qv - 2.0 * log_d;
    let f_val = tab_a.eval_log(u);
    let m_val = std::f64::consts::SQRT_2 * inv_sqrt_qv * rho_a * tab_ap1.eval_log(u);
    (f_val, psi * f_val - d * m_val)
}

fn eval_exact_profile(
    d: f64,
    q_vals: &[f64],
    r_vals: &[f64],
    a: f64,
    rho_a: f64,
    components: &[ThetaComponent],
    lambdas: &[f64],
) -> Result<f64, CoreError> {
    let mut total = 0.0_f64;
    for (i, comp) in components.iter().enumerate() {
        let (f_val, d_a_val) = if d <= 0.0 {
            (1.0, comp.psi)
        } else {
            let x = comp.psi / d;
            let t = 0.5 * x * x * q_vals[i];
            let f_val = regularized_gamma_p(a, t)?;
            let m_val = (2.0 / q_vals[i]).sqrt() * rho_a * regularized_gamma_p(a + 0.5, t)?;
            (f_val, comp.psi * f_val - d * m_val)
        };
        total += r_vals[i] * (comp.weight * d_a_val + lambdas[i] * (0.5 - f_val));
    }
    Ok(total)
}

#[allow(clippy::too_many_arguments)]
fn fill_q_and_weights(
    components: &[ThetaComponent],
    y: &[f64],
    q: usize,
    half_q: f64,
    log_prop: &[f64],
    q_row: &mut [f64],
    log_f: &mut [f64],
    r_row: &mut [f64],
) -> Result<(), CoreError> {
    let m_grid = components.len();
    for (i, comp) in components.iter().enumerate() {
        let qv = comp.quad_form(y, q);
        if !qv.is_finite() || qv <= 0.0 {
            return Err(CoreError::numerical_accuracy(
                "SVP scale quadratic form is non-positive",
            ));
        }
        q_row[i] = qv;
        log_f[i] = -0.5 * comp.log_det - half_q * qv.ln();
    }
    let lse = log_sum_exp((0..m_grid).map(|i| log_prop[i] + log_f[i]));
    for i in 0..m_grid {
        r_row[i] = (log_f[i] - lse).exp();
    }
    Ok(())
}

fn build_draw_d_grid(
    q_vals: &[f64],
    components: &[ThetaComponent],
    q: usize,
) -> [f64; D_GRID_POINTS] {
    let mut min_scale = f64::INFINITY;
    let mut max_scale = 0.0_f64;
    let fq = q as f64;
    for (&qv, comp) in q_vals.iter().zip(components) {
        let d_typ = comp.psi * (qv / fq).sqrt();
        min_scale = min_scale.min(d_typ);
        max_scale = max_scale.max(d_typ);
    }
    let d_lo = (0.02 * min_scale).max(1e-6);
    let d_hi = (8.0 * max_scale).max(d_lo * 10.0);
    let log_lo = d_lo.ln();
    let log_span = (d_hi.ln() - log_lo) / ((D_GRID_POINTS - 2) as f64);
    let mut grid = [0.0_f64; D_GRID_POINTS];
    grid[0] = 0.0;
    for (k, slot) in grid.iter_mut().enumerate().skip(1) {
        *slot = (log_lo + ((k - 1) as f64) * log_span).exp();
    }
    grid
}

#[inline]
fn parabolic_refine(d0: f64, d1: f64, d2: f64, p0: f64, p1: f64, p2: f64) -> f64 {
    // Fit quadratic through (d0, p0), (d1, p1), (d2, p2) with p1 <= p0, p1 <= p2.
    let num = (d1 - d0).powi(2) * (p1 - p2) - (d1 - d2).powi(2) * (p1 - p0);
    let den = 2.0 * ((d1 - d0) * (p1 - p2) - (d1 - d2) * (p1 - p0));
    if den.abs() <= 1e-30 || !num.is_finite() || !den.is_finite() {
        return d1;
    }
    let d_min = d1 - num / den;
    if d_min.is_finite() && d_min >= d0 && d_min <= d2 {
        d_min
    } else {
        d1
    }
}

fn solve_psi_for_obs(
    y_s: &[f64],
    q: usize,
    a: f64,
    rho_a: f64,
    components: &[ThetaComponent],
    lambdas: &[f64],
) -> Result<f64, CoreError> {
    let m_grid = components.len();
    let half_q = 0.5 * (q as f64);
    let mut q_vals = vec![0.0_f64; m_grid];
    let mut log_f = vec![0.0_f64; m_grid];
    let mut r_vals = vec![0.0_f64; m_grid];
    let uniform_log_prop = vec![-(m_grid as f64).ln(); m_grid];
    fill_q_and_weights(
        components,
        y_s,
        q,
        half_q,
        &uniform_log_prop,
        &mut q_vals,
        &mut log_f,
        &mut r_vals,
    )?;

    let d_grid = build_draw_d_grid(&q_vals, components, q);
    let mut best_k = 0usize;
    let mut best_p = f64::INFINITY;
    for (k, &d) in d_grid.iter().enumerate() {
        let p = eval_exact_profile(d, &q_vals, &r_vals, a, rho_a, components, lambdas)?;
        if p < best_p {
            best_p = p;
            best_k = k;
        }
    }
    let ln_gamma_a = libm::lgamma(a);
    let eval_deriv = |d: f64| -> Result<f64, CoreError> {
        let mut deriv = 0.0_f64;
        for (i, comp) in components.iter().enumerate() {
            let qv = q_vals[i];
            let x = comp.psi / d;
            let t = 0.5 * x * x * qv;
            let m_val = (2.0 / qv).sqrt() * rho_a * regularized_gamma_p(a + 0.5, t)?;
            let f_pdf_scaled = if !t.is_finite() || t > 1e6 {
                0.0
            } else {
                let log_pdf = a * t.ln() - t - ln_gamma_a;
                if log_pdf >= -745.0 {
                    (2.0 / d) * log_pdf.exp()
                } else {
                    0.0
                }
            };
            deriv += r_vals[i] * (-comp.weight * m_val + lambdas[i] * f_pdf_scaled);
        }
        Ok(deriv)
    };
    let mut lo = if best_k > 0 { d_grid[best_k - 1] } else { 0.0 };
    let mut hi = if best_k + 1 < D_GRID_POINTS {
        d_grid[best_k + 1]
    } else {
        let mut bound = d_grid[best_k] * 2.0;
        let mut bracketed = false;
        for _ in 0..40 {
            if !bound.is_finite() {
                return Err(CoreError::numerical_accuracy(
                    "svpscale failed to bracket finite upper minimizer",
                ));
            }
            if eval_deriv(bound)? >= 0.0 {
                bracketed = true;
                break;
            }
            lo = bound;
            bound *= 2.0;
        }
        if !bracketed {
            return Err(CoreError::numerical_accuracy(
                "svpscale failed to bracket upper minimizer",
            ));
        }
        bound
    };
    let lo_probe = lo.max(1e-12);
    let d_lo = eval_deriv(lo_probe)?;
    let d_hi = eval_deriv(hi)?;
    if d_lo < 0.0 && d_hi > 0.0 {
        lo = lo_probe;
        for _ in 0..56 {
            let mid = 0.5 * (lo + hi);
            if hi - lo <= 1e-14 * (1.0 + mid) {
                break;
            }
            if eval_deriv(mid)? < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return Ok(0.5 * (lo + hi));
    }

    let gr = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = hi - gr * (hi - lo);
    let mut d = lo + gr * (hi - lo);
    let mut fc = eval_exact_profile(c, &q_vals, &r_vals, a, rho_a, components, lambdas)?;
    let mut fd = eval_exact_profile(d, &q_vals, &r_vals, a, rho_a, components, lambdas)?;
    for _ in 0..50 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - gr * (hi - lo);
            fc = eval_exact_profile(c, &q_vals, &r_vals, a, rho_a, components, lambdas)?;
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + gr * (hi - lo);
            fd = eval_exact_profile(d, &q_vals, &r_vals, a, rho_a, components, lambdas)?;
        }
    }
    let cand = 0.5 * (lo + hi);
    if best_k == 0
        && eval_exact_profile(cand, &q_vals, &r_vals, a, rho_a, components, lambdas)? >= best_p
    {
        return Ok(0.0);
    }
    Ok(cand)
}

pub fn run_svp_scale(request: &SvpScaleRequest<'_>) -> Result<SvpScaleOutput, CoreError> {
    crate::threads::check_native_process()?;
    validate_scores(request.site_scores, request.n_sites, request.k_coef)?;
    if request.direction_sq_sums.len() != request.k_coef
        || request
            .direction_sq_sums
            .iter()
            .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(CoreError::invalid_input(
            "direction_sq_sums must be positive and finite for every coefficient",
        ));
    }
    if !request.avc.is_finite() || request.avc <= 0.0 || request.avc >= 1.0 {
        return Err(CoreError::invalid_input(
            "SVP avc must lie strictly between 0 and 1",
        ));
    }
    if request.multipliers.is_none() && request.nrep < MIN_SCALE_DRAWS {
        return Err(CoreError::invalid_input("svpscale draw count too small")
            .with_message(format!("svpscale requires nrep >= {MIN_SCALE_DRAWS}")));
    }
    if request.max_iter == 0 {
        return Err(CoreError::invalid_input(
            "svpscale max_iter must be a positive integer",
        ));
    }
    if let Some(ref_d) = request.reference_distance {
        if !ref_d.is_finite() || ref_d <= 0.0 {
            return Err(CoreError::invalid_input(
                "svpscale reference_distance must be finite and positive",
            ));
        }
    }
    if let Some(mult) = request.multipliers {
        if mult.len() != SVP_SCALE_GRID_LEN
            || mult.iter().any(|&v| !v.is_finite() || v < 0.0)
            || mult.iter().all(|&v| v == 0.0)
        {
            return Err(
                CoreError::invalid_input("invalid svpscale multipliers").with_message(format!(
                    "svpscale multipliers must have length {SVP_SCALE_GRID_LEN} with finite non-negative entries and at least one positive multiplier"
                )),
            );
        }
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

        // Determine `q`: use user `q` or select optimal `q*` at alpha = 0.05 (reusing calibrated c0).
        let (q_sel, c0) = if let Some(q) = request.q {
            (q, calibrate_geometry(&prep.geom, request.avc)?.c_norm)
        } else {
            let mesh = crate::mesh::DecayMesh::build(&prep.geom, request.avc, false)?;
            let omegas_max = project_centered_omegas(
                &prep.geom,
                &prep.lbm.vectors,
                q_max,
                &mesh.rates_norm,
                true,
            )?;
            let lambdas_all = super::normalize_lbm_eigenvalues(&prep.lbm.eigenvalues_raw);
            let q_star = select_optimal_q(
                &omegas_max,
                q_max,
                &lambdas_all,
                &prep.lbm.blocks,
                0.05,
                1e-5,
            )?
            .q;
            let c0_norm = mesh
                .summary
                .c0_norm
                .ok_or_else(|| CoreError::calibration("DecayMesh missing c0_norm"))?;
            (q_star, c0_norm)
        };

        // Slice retained U_q (m x q_sel) and scale-normalize eigenvalues so lambda_1* = 1 / pi^2.
        let u_q: Cow<'_, [f64]> = if q_sel == q_max {
            Cow::Borrowed(&prep.lbm.vectors)
        } else {
            let mut sliced = crate::zeroed(&[m, q_sel], "SVP scale basis")?;
            for i in 0..m {
                sliced[i * q_sel..(i + 1) * q_sel]
                    .copy_from_slice(&prep.lbm.vectors[i * q_max..i * q_max + q_sel]);
            }
            Cow::Owned(sliced)
        };
        let tilde_lambda_1 = prep.lbm.eigenvalues_raw[0];
        let s_l = (m as f64) / (PI * PI * tilde_lambda_1);
        let lambdas_star = super::normalize_lbm_eigenvalues(&prep.lbm.eigenvalues_raw[..q_sel]);

        let c_grid: Vec<f64> = (0..N_C)
            .map(|a| c0 * (5.0 * (a as f64) / ((N_C - 1) as f64)).exp())
            .collect();
        if c_grid.iter().any(|c| !c.is_finite()) {
            return Err(CoreError::resource_limit(
                "SVP scale exponential rate grid overflowed finite range",
            ));
        }
        let psi_grid: Vec<f64> = (0..N_PSI)
            .map(|b| 0.1 + 49.9 * (b as f64) / ((N_PSI - 1) as f64))
            .collect();

        // Project Omega_U(c_a) for the 5 grid points only (skipping final K(inf)).
        let omegas_c = project_centered_omegas(&prep.geom, &u_q, q_sel, &c_grid, false)?;

        let weight = 1.0 / (SVP_SCALE_GRID_LEN as f64);
        let mut components = Vec::with_capacity(SVP_SCALE_GRID_LEN);
        for omega_c in &omegas_c {
            for &psi in &psi_grid {
                let mut omega_theta = omega_c.clone();
                let psi2 = psi * psi;
                for r in 0..q_sel {
                    omega_theta[r * q_sel + r] += psi2 * lambdas_star[r];
                }
                components.push(ThetaComponent::from_covariance(
                    psi,
                    weight,
                    &omega_theta,
                    q_sel,
                )?);
            }
        }

        let a_param = 0.5 * (q_sel as f64);
        let rho_a = (libm::lgamma(a_param + 0.5) - libm::lgamma(a_param)).exp();

        let (multipliers, max_violation, iterations, converged, draw_provenance) =
            if let Some(supplied) = request.multipliers {
                (
                    supplied.to_vec(),
                    f64::NAN,
                    0usize,
                    true,
                    DrawProvenance {
                        source_is_seeded: false,
                        seed: None,
                        b_inference: 0,
                        b_tuning: None,
                    },
                )
            } else {
                let (mult, viol, iters, conv) = solve_lagrange_multipliers(
                    &components,
                    q_sel,
                    a_param,
                    rho_a,
                    request.seed,
                    request.nrep,
                    request.max_iter,
                )?;
                (
                    mult,
                    viol,
                    iters,
                    conv,
                    DrawProvenance {
                        source_is_seeded: true,
                        seed: Some(request.seed),
                        b_inference: request.nrep,
                        b_tuning: None,
                    },
                )
            };

        let ref_dist = request.reference_distance.unwrap_or_else(|| {
            match prep.geom.metric().distance_units() {
                DistanceUnits::Meters => 1_000_000.0,
                DistanceUnits::InputUnits => 1.0,
            }
        });
        let kappa_factor_base = (m as f64 * s_l).sqrt();
        let inv_root_diam = prep.geom.diameter.sqrt().recip();
        let ref_ratio_sqrt = (ref_dist / prep.geom.diameter).sqrt();

        let mut kappa_unit = Vec::with_capacity(request.k_coef);
        let mut kappa_phys = Vec::with_capacity(request.k_coef);
        let mut sigma_delta_beta = Vec::with_capacity(request.k_coef);
        let mut psi_hat = Vec::with_capacity(request.k_coef);

        for col_j in 0..request.k_coef {
            let (z_obs, s_max) = project_score_column(
                &u_q,
                q_sel,
                q_sel,
                request.site_scores,
                request.k_coef,
                col_j,
                m,
            )?;
            let u_obs_scaled = z_obs.iter().map(|v| v * v).sum::<f64>().sqrt();
            let y_s: Vec<f64> = z_obs.iter().map(|&v| v / u_obs_scaled).collect();
            let psi_s = solve_psi_for_obs(&y_s, q_sel, a_param, rho_a, &components, &multipliers)?;
            let psi_est = (u_obs_scaled * s_max) * psi_s;
            let ku = (kappa_factor_base * (u_obs_scaled * psi_s))
                * (s_max / request.direction_sq_sums[col_j]);
            psi_hat.push(psi_est);
            kappa_unit.push(ku);
            kappa_phys.push(ku * inv_root_diam);
            sigma_delta_beta.push(ku * ref_ratio_sqrt);
        }

        let basis_metadata = basis::rank_metadata(
            prep.lbm.kind,
            request.q.unwrap_or(q_sel),
            q_sel,
            prep.lbm.eigenvalues_raw.len(),
            prep.lbm.more_positive,
            &prep.lbm.blocks.ends,
        );
        let mut flags = AdvisoryFlags::for_basis(&basis_metadata);
        if matches!(request.geometry, SvpGeometry::Nystrom { .. }) {
            flags.insert(AdvisoryFlags::NYSTROM_APPROXIMATION);
        }
        if !converged {
            flags.insert(AdvisoryFlags::SVP_MULTIPLIERS_UNCONVERGED);
        }

        Ok(SvpScaleOutput {
            kappa_unit,
            kappa_phys,
            sigma_delta_beta,
            psi_hat,
            reference_distance: ref_dist,
            q: q_sel,
            q_auto: request.q.is_none(),
            diameter: prep.geom.diameter,
            distance_units: prep.geom.metric().distance_units(),
            c_grid,
            psi_grid,
            multipliers,
            max_constraint_violation: max_violation,
            iterations,
            converged,
            basis_metadata,
            draw_provenance,
            advisory_flags: flags,
        })
    })?
}

fn solve_lagrange_multipliers(
    components: &[ThetaComponent],
    q: usize,
    a_param: f64,
    rho_a: f64,
    seed: u32,
    nrep: usize,
    max_iter: usize,
) -> Result<(Vec<f64>, f64, usize, bool), CoreError> {
    let m_grid = components.len();
    let tab_a = GammaTable::new(a_param)?;
    let tab_ap1 = GammaTable::new(a_param + 0.5)?;

    // Stratified importance sampling from f_actual = sum_i (cnt_i / nrep) f_{theta_i}.
    let z_mat = draw_standard_normal_matrix(nrep, q, seed, RngStream::SvpScale)?;
    let base_count = nrep / m_grid;
    let extra = nrep % m_grid;
    let log_prop: Vec<f64> = (0..m_grid)
        .map(|i| {
            let cnt = base_count + usize::from(i < extra);
            ((cnt as f64) / (nrep as f64)).ln()
        })
        .collect();

    // Color draws per component via unique symmetric square root `sym_sqrt = V diag(sqrt(lam)) V^T`,
    // then normalize onto the unit sphere `Y_s` (nrep x q).
    let mut y_draws = crate::zeroed(&[nrep, q], "SVP importance-sampled draws")?;
    let mut offset = 0usize;
    for (i, comp) in components.iter().enumerate() {
        let cnt = base_count + usize::from(i < extra);
        if cnt == 0 {
            continue;
        }
        let z_slice = &z_mat[offset * q..(offset + cnt) * q];
        let y_slice = &mut y_draws[offset * q..(offset + cnt) * q];
        linalg::multiply(z_slice, &comp.sym_sqrt, y_slice, cnt, q, q, false);
        for row in y_slice.chunks_exact_mut(q) {
            let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 0.0 && norm.is_finite() {
                for v in row.iter_mut() {
                    *v /= norm;
                }
            } else {
                row[0] = 1.0;
                for v in row[1..].iter_mut() {
                    *v = 0.0;
                }
            }
        }
        offset += cnt;
    }
    drop(z_mat);

    // Precompute per-draw packed Q_{j, i} and unbiased importance ratios r_{j, i}.
    let total_pairs = checked_len(&[nrep, m_grid])?;
    let mut q_mat = crate::zeroed(&[total_pairs], "SVP importance quadratic forms")?;
    let mut r_mat = crate::zeroed(&[total_pairs], "SVP importance weights")?;
    let half_q = 0.5 * (q as f64);

    let compute_chunk =
        |j_start: usize, q_out: &mut [f64], r_out: &mut [f64]| -> Result<(), CoreError> {
            let rows = q_out.len() / m_grid;
            let mut log_f = vec![0.0_f64; m_grid];
            for r in 0..rows {
                let y_row = &y_draws[(j_start + r) * q..(j_start + r + 1) * q];
                let q_row = &mut q_out[r * m_grid..(r + 1) * m_grid];
                let r_row = &mut r_out[r * m_grid..(r + 1) * m_grid];
                fill_q_and_weights(
                    components, y_row, q, half_q, &log_prop, q_row, &mut log_f, r_row,
                )?;
            }
            Ok(())
        };

    if use_parallel() && nrep >= 512 {
        let chunk_draws = 512usize;
        let stride = chunk_draws * m_grid;
        q_mat
            .par_chunks_mut(stride)
            .zip(r_mat.par_chunks_mut(stride))
            .enumerate()
            .try_for_each(|(c_idx, (qc, rc))| compute_chunk(c_idx * chunk_draws, qc, rc))?;
    } else {
        compute_chunk(0, &mut q_mat, &mut r_mat)?;
    }
    drop(y_draws);

    // Precompute per-draw d-grid once, along with log(d_grid[k]) for fast table lookups.
    let mut d_grids = crate::zeroed(&[checked_len(&[nrep, D_GRID_POINTS])?], "SVP d grids")?;
    for (q_row, grid_out) in q_mat
        .chunks_exact(m_grid)
        .zip(d_grids.as_chunks_mut::<D_GRID_POINTS>().0.iter_mut())
    {
        *grid_out = build_draw_d_grid(q_row, components, q);
    }

    // Parallel chunking for fixed-order constraint accumulation (thread-count invariant).
    let chunk_draws = 512usize;
    let n_chunks = nrep.div_ceil(chunk_draws);
    let mut lambdas = vec![0.1_f64; m_grid];
    let mut m_mom = vec![0.0_f64; m_grid];
    let mut v_mom = vec![0.0_f64; m_grid];
    let tol = (2.5 / (nrep as f64).sqrt()).max(0.005);

    let mut best_lambdas = lambdas.clone();
    let mut best_viol = f64::INFINITY;
    let mut converged = false;
    let mut iters_done = 0usize;

    let eval_constraints = |lam: &[f64]| -> Result<Vec<f64>, CoreError> {
        let chunk_sums: Vec<Vec<f64>> = collect_mapped::<_, _, _, Result<Vec<_>, CoreError>>(
            0..n_chunks,
            use_parallel() && n_chunks > 1,
            |c_idx| {
                let start = c_idx * chunk_draws;
                let end = (start + chunk_draws).min(nrep);
                let mut sum_rf = vec![0.0_f64; m_grid];
                let mut p_vals = [0.0_f64; D_GRID_POINTS];
                let mut d_logs = [0.0_f64; D_GRID_POINTS];
                for j in start..end {
                    let q_row = &q_mat[j * m_grid..(j + 1) * m_grid];
                    let r_row = &r_mat[j * m_grid..(j + 1) * m_grid];
                    let d_grid = &d_grids[j * D_GRID_POINTS..(j + 1) * D_GRID_POINTS];
                    for k in 1..D_GRID_POINTS {
                        d_logs[k] = d_grid[k].ln();
                    }
                    p_vals.fill(0.0);
                    for i in 0..m_grid {
                        let ri = r_row[i];
                        if ri == 0.0 {
                            continue;
                        }
                        let comp = &components[i];
                        let qv = q_row[i];
                        let lam_i = lam[i];
                        let log_base = (0.5 * comp.psi * comp.psi * qv).ln();
                        let inv_sqrt_qv = qv.sqrt().recip();
                        p_vals[0] += ri * (comp.weight * comp.psi - 0.5 * lam_i);
                        for k in 1..D_GRID_POINTS {
                            let (f_val, d_a_val) = eval_radial_terms(
                                comp.psi,
                                (d_grid[k], d_logs[k]),
                                log_base,
                                inv_sqrt_qv,
                                rho_a,
                                (&tab_a, &tab_ap1),
                            );
                            p_vals[k] += ri * (comp.weight * d_a_val + lam_i * (0.5 - f_val));
                        }
                    }
                    let mut best_k = 0usize;
                    let mut best_p = p_vals[0];
                    for (k, &val) in p_vals.iter().enumerate().skip(1) {
                        if val < best_p {
                            best_p = val;
                            best_k = k;
                        }
                    }
                    let d_star = if best_k == 0 {
                        0.0
                    } else if best_k + 1 < D_GRID_POINTS {
                        parabolic_refine(
                            d_grid[best_k - 1],
                            d_grid[best_k],
                            d_grid[best_k + 1],
                            p_vals[best_k - 1],
                            p_vals[best_k],
                            p_vals[best_k + 1],
                        )
                    } else {
                        d_grid[best_k]
                    };
                    if d_star <= 0.0 {
                        for i in 0..m_grid {
                            sum_rf[i] += r_row[i];
                        }
                    } else {
                        let two_log_d = 2.0 * d_star.ln();
                        for i in 0..m_grid {
                            let u = (0.5 * components[i].psi * components[i].psi * q_row[i]).ln()
                                - two_log_d;
                            sum_rf[i] += r_row[i] * tab_a.eval_log(u);
                        }
                    }
                }
                Ok(sum_rf)
            },
        )?;
        let mut total = vec![0.0_f64; m_grid];
        for part in chunk_sums {
            for (dst, src) in total.iter_mut().zip(part) {
                *dst += src;
            }
        }
        let inv_n = (nrep as f64).recip();
        Ok(total.into_iter().map(|s| 0.5 - s * inv_n).collect())
    };

    for iter in 0..max_iter {
        iters_done = iter + 1;
        let g = eval_constraints(&lambdas)?;
        let primal_viol = g.iter().copied().fold(0.0_f64, f64::max);
        let comp_viol = lambdas
            .iter()
            .zip(&g)
            .map(|(&l, &gi)| l * (-gi).max(0.0))
            .fold(0.0_f64, f64::max);
        let score = primal_viol.max(0.0) + comp_viol;
        if score < best_viol {
            best_viol = score;
            best_lambdas.clone_from(&lambdas);
        }
        if primal_viol <= tol && comp_viol <= tol {
            converged = true;
            best_lambdas.clone_from(&lambdas);
            best_viol = primal_viol.max(0.0);
            break;
        }
        let eta = 0.15 / (1.0 + 0.01 * (iter as f64));
        for i in 0..m_grid {
            m_mom[i] = 0.7 * m_mom[i] + 0.3 * g[i];
            v_mom[i] = 0.9 * v_mom[i] + 0.1 * g[i] * g[i];
            let step = eta * m_mom[i] / (v_mom[i] + 1e-6).sqrt();
            lambdas[i] = (lambdas[i] + step).max(0.0);
        }
    }

    // Re-evaluate primal violation on best_lambdas if loop hit max_iter.
    let final_viol = if converged {
        best_viol
    } else {
        let g = eval_constraints(&best_lambdas)?;
        g.iter().copied().fold(0.0_f64, f64::max).max(0.0)
    };
    Ok((best_lambdas, final_viol, iters_done, converged))
}
