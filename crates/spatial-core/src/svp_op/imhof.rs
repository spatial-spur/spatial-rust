//! Error-controlled Imhof (1961) quadratic-form probabilities and calibration for SVP.

use crate::{basis, CoreError};
use bilby::{AdaptiveIntegrator, GKPair};
use std::f64::consts::{FRAC_1_PI, FRAC_2_PI, PI};

const ZERO_WEIGHT_REL_TOL: f64 = 1e-24;
const SMALL_T_TAYLOR: f64 = 1e-7;
const IMHOF_TAIL_TARGET: f64 = 1e-11;
const IMHOF_ABS_TOL: f64 = 1e-10;
const IMHOF_MAX_EVALS: usize = 8192;
const MAX_ACTIVE_EIGS: usize = 64;

/// Evaluate `P(sum_j weights[j] Z_j^2 > 0)` with `Z_j ~ iid N(0, 1)`.
/// Returns `(probability, error_bound)`.
pub(crate) fn imhof_prob(weights: &[f64]) -> Result<(f64, f64), CoreError> {
    if weights.is_empty() {
        return Err(CoreError::invalid_input("empty quadratic form weights"));
    }
    if weights.iter().any(|w| !w.is_finite()) {
        return Err(CoreError::numerical_accuracy(
            "quadratic form weights contain non-finite entries",
        ));
    }
    let max_abs = weights
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    if max_abs == 0.0 {
        return Ok((0.0, 0.0));
    }

    let cutoff = ZERO_WEIGHT_REL_TOL * max_abs;
    let mut nonzero = [0.0_f64; MAX_ACTIVE_EIGS];
    let mut active_vec = Vec::new();
    let active: &mut [f64] = if weights.len() <= MAX_ACTIVE_EIGS {
        let mut count = 0usize;
        for &w in weights {
            if w.abs() > cutoff {
                nonzero[count] = w / max_abs;
                count += 1;
            }
        }
        &mut nonzero[..count]
    } else {
        active_vec.extend(
            weights
                .iter()
                .copied()
                .filter(|&w| w.abs() > cutoff)
                .map(|w| w / max_abs),
        );
        active_vec.as_mut_slice()
    };

    if active.is_empty() {
        return Ok((0.0, 0.0));
    }
    let mut pos_count = 0usize;
    let mut neg_count = 0usize;
    let mut pos_first = 0.0_f64;
    let mut neg_first = 0.0_f64;
    for &w in active.iter() {
        if w > 0.0 {
            if pos_count == 0 {
                pos_first = w;
            }
            pos_count += 1;
        } else {
            if neg_count == 0 {
                neg_first = w;
            }
            neg_count += 1;
        }
    }
    if neg_count == 0 {
        return Ok((1.0, 0.0));
    }
    if pos_count == 0 {
        return Ok((0.0, 0.0));
    }
    if pos_count == 1 && neg_count == 1 {
        let p = (FRAC_2_PI * (pos_first / -neg_first).sqrt().atan()).clamp(0.0, 1.0);
        return Ok((p, 8.0 * f64::EPSILON));
    }

    // Sort by descending magnitude to compute the tightest Imhof (1961) truncation limit T.
    active.sort_by(|a, b| b.abs().total_cmp(&a.abs()));
    let upper_t = truncation_limit(active, IMHOF_TAIL_TARGET)?;
    let u_max = upper_t.ln_1p();

    let linear_sum: f64 = active.iter().sum();
    let cubic_sum: f64 = active.iter().map(|&w| w * w * w).sum();
    let integrand = |u: f64| -> f64 {
        let t = u.exp_m1();
        if t <= SMALL_T_TAYLOR {
            let theta = 0.5 * t * linear_sum - (t * t * t / 6.0) * cubic_sum;
            let theta_over_t = 0.5 * linear_sum - (t * t / 6.0) * cubic_sum;
            let sin_over_theta = if theta.abs() < 1e-6 {
                1.0 - (theta * theta) / 6.0
            } else {
                theta.sin() / theta
            };
            let log_rho = 0.25 * active.iter().map(|&w| (w * t * w * t).ln_1p()).sum::<f64>();
            let exp_u_over_rho = (u - log_rho).exp();
            return sin_over_theta * theta_over_t * exp_u_over_rho;
        }
        let theta = 0.5 * active.iter().map(|&w| (w * t).atan()).sum::<f64>();
        let log_rho = 0.25 * active.iter().map(|&w| (w * t * w * t).ln_1p()).sum::<f64>();
        let scale = (u - log_rho).exp() / t;
        theta.sin() * scale
    };

    let breaks_buf = [0.5_f64, 2.0, 6.0, 15.0];
    let n_breaks = breaks_buf.iter().take_while(|&&b| b < u_max).count();
    let integrator = AdaptiveIntegrator::default()
        .with_pair(GKPair::G10K21)
        .with_max_evals(IMHOF_MAX_EVALS)
        .with_abs_tol(IMHOF_ABS_TOL * PI)
        .with_rel_tol(0.0);
    let res = if n_breaks > 0 {
        integrator.integrate_with_breaks(0.0, u_max, &breaks_buf[..n_breaks], integrand)
    } else {
        integrator.integrate(0.0, u_max, integrand)
    }
    .map_err(|err| {
        CoreError::numerical_accuracy("SVP Imhof probability quadrature failed")
            .with_message(err.to_string())
    })?;
    if !res.is_converged() || !res.value.is_finite() || !res.error_estimate.is_finite() {
        return Err(CoreError::numerical_accuracy(
            "SVP Imhof quadrature did not meet accuracy tolerance",
        ));
    }

    let raw = 0.5 + FRAC_1_PI * res.value;
    let err = FRAC_1_PI * res.error_estimate + IMHOF_TAIL_TARGET + 64.0 * f64::EPSILON;
    if raw < -err.max(1e-9) || raw > 1.0 + err.max(1e-9) {
        return Err(CoreError::numerical_accuracy(
            "SVP Imhof quadrature excursion exceeded error allowance outside [0, 1]",
        ));
    }
    Ok((raw.clamp(0.0, 1.0), err))
}

fn truncation_limit(sorted_desc_abs: &[f64], tail_target: f64) -> Result<f64, CoreError> {
    let mut sum_half_log = 0.5 * sorted_desc_abs[0].abs().ln();
    let mut best_log_t = f64::INFINITY;
    for (idx, &w) in sorted_desc_abs.iter().enumerate().skip(1) {
        let k = (idx + 1) as f64;
        sum_half_log += 0.5 * w.abs().ln();
        let numerator_log = (2.0 / (PI * k * tail_target)).ln();
        let log_t = (2.0 / k) * (numerator_log - sum_half_log);
        if log_t.is_finite() && log_t < best_log_t {
            best_log_t = log_t;
        }
    }
    if !best_log_t.is_finite() {
        return Err(CoreError::numerical_accuracy(
            "failed to bound Imhof tail integral truncation limit",
        ));
    }
    // Clamp below exp(700) so `expm1(u)` stays finite; `ln(1+T) <= 55` for weights > 1e-24.
    Ok(best_log_t.min(60.0).exp().max(1.0))
}

/// Validate symmetry and finiteness of the top-left `q x q` block of `full` (stride `stride`),
/// returning an exactly symmetrized `q x q` buffer.
pub(crate) fn validated_symmetric_matrix(
    full: &[f64],
    stride: usize,
    q: usize,
) -> Result<Vec<f64>, CoreError> {
    let mut sym = crate::zeroed(&[q, q], "SVP symmetric covariance")?;
    let mut max_diag = 0.0_f64;
    for i in 0..q {
        let d = full[i * stride + i];
        if !d.is_finite() {
            return Err(CoreError::numerical_accuracy(
                "SVP covariance matrix contains non-finite entries",
            ));
        }
        max_diag = max_diag.max(d.abs());
    }
    let sym_tol = 32.0 * (q as f64) * f64::EPSILON * max_diag.max(f64::MIN_POSITIVE);
    for i in 0..q {
        for j in 0..=i {
            let a = full[i * stride + j];
            let b = full[j * stride + i];
            if !a.is_finite() || !b.is_finite() || (a - b).abs() > sym_tol {
                return Err(CoreError::numerical_accuracy(
                    "SVP covariance matrix is not symmetric or finite",
                ));
            }
            let mid = a.midpoint(b);
            sym[i * q + j] = mid;
            sym[j * q + i] = mid;
        }
    }
    Ok(sym)
}

/// Prepared projected covariance `Omega_q(c)` for fast Imhof evaluations across cutoffs `cv`.
pub(crate) struct PreparedSvpCovariance {
    /// Strictly positive eigenvalues `mu_r > 0` of `Omega_q(c)`.
    mu: Vec<f64>,
    /// Symmetric `rank x rank` matrix `S_Lambda = D_mu^{1/2} V' Lambda_q V D_mu^{1/2}`.
    s_lambda: Vec<f64>,
    rank: usize,
}

impl PreparedSvpCovariance {
    pub(crate) fn new(
        omega_full: &[f64],
        stride: usize,
        lambdas: &[f64],
        q: usize,
        point_idx: usize,
    ) -> Result<Self, CoreError> {
        let mut sym = validated_symmetric_matrix(omega_full, stride, q)?;
        let eigen = basis::dense_eigen(&mut sym, q, q)?;
        let mu_max = eigen.values[0];
        if !mu_max.is_finite() || mu_max <= 0.0 {
            return Err(CoreError::degenerate(
                "SVP projected covariance has non-positive variance",
            )
            .with_message(format!(
                "SVP projected covariance at mesh point {point_idx} is zero or negative."
            )));
        }
        let psd_floor = -32.0 * (q as f64) * f64::EPSILON * mu_max;
        if eigen
            .values
            .iter()
            .any(|&v| !v.is_finite() || v < psd_floor)
        {
            return Err(CoreError::numerical_accuracy(
                "SVP projected covariance is not positive semidefinite",
            ));
        }

        let rank = eigen.values.iter().take_while(|&&v| v > 0.0).count();
        let mu = eigen.values[..rank].to_vec();
        // `eigen.vectors` holds row-wise eigenvectors v_r (r = 0..rank).
        // `W_{r, j} = sqrt(mu_r) * v_{r, j}` gives S_Lambda = W Lambda_q W'.
        let mut s_lambda = crate::zeroed(&[rank, rank], "SVP weighted Lambda form")?;
        for r in 0..rank {
            let vr = &eigen.vectors[r * q..(r + 1) * q];
            let sr = mu[r].sqrt();
            for s in r..rank {
                let vs = &eigen.vectors[s * q..(s + 1) * q];
                let ss = mu[s].sqrt();
                let mut dot = 0.0_f64;
                for j in 0..q {
                    dot += vr[j] * lambdas[j] * vs[j];
                }
                let val = sr * ss * dot;
                s_lambda[r * rank + s] = val;
                s_lambda[s * rank + r] = val;
            }
        }
        Ok(Self { mu, s_lambda, rank })
    }

    pub(crate) fn prob_exceeds(
        &self,
        cv: f64,
        work: &mut Vec<f64>,
    ) -> Result<(f64, f64), CoreError> {
        let rank = self.rank;
        work.resize(rank * rank, 0.0);
        work.copy_from_slice(&self.s_lambda);
        for r in 0..rank {
            work[r * rank + r] -= cv * self.mu[r];
        }
        let eigen = basis::dense_eigen(work, rank, rank)?;
        imhof_prob(&eigen.values)
    }
}

pub(crate) fn prepare_family(
    omegas_full: &[Vec<f64>],
    stride: usize,
    lambdas: &[f64],
    q: usize,
) -> Result<Vec<PreparedSvpCovariance>, CoreError> {
    omegas_full
        .iter()
        .enumerate()
        .map(|(idx, om)| PreparedSvpCovariance::new(om, stride, lambdas, q, idx))
        .collect()
}

/// Evaluate `max_{c in mesh} P_c(xi_q^s > stat)` and its maximizing mesh index.
pub(crate) fn eval_max_pvalue(
    family: &[PreparedSvpCovariance],
    lambdas: &[f64],
    stat: f64,
    work: &mut Vec<f64>,
) -> Result<(f64, usize), CoreError> {
    let q = lambdas.len();
    if stat >= lambdas[0] {
        return Ok((0.0, 0));
    }
    if stat <= lambdas[q - 1] {
        return Ok((1.0, 0));
    }
    let mut max_p = -1.0_f64;
    let mut best_idx = 0usize;
    for (idx, law) in family.iter().enumerate() {
        let (p, _) = law.prob_exceeds(stat, work)?;
        if p > max_p {
            max_p = p;
            best_idx = idx;
        }
    }
    Ok((max_p.clamp(0.0, 1.0), best_idx))
}

/// Bisect critical value `cv in (lambda_q, lambda_1)` so `max_{c} P_c(xi_q^s > cv) <= alpha`.
/// Returns `(cv, [lo, hi])`.
pub(crate) fn solve_critical_value(
    family: &[PreparedSvpCovariance],
    lambdas: &[f64],
    alpha: f64,
    cv_tol: f64,
    work: &mut Vec<f64>,
) -> Result<(f64, [f64; 2]), CoreError> {
    if family.is_empty() {
        return Err(CoreError::invalid_input("empty SVP covariance mesh"));
    }
    let q = lambdas.len();
    let mut lo = lambdas[q - 1];
    let mut hi = lambdas[0];
    if hi - lo <= 16.0 * f64::EPSILON * hi.max(1.0) {
        return Err(CoreError::calibration(
            "LBM eigenvalues are all tied on the retained subspace",
        ));
    }
    let abs_tol = cv_tol.max(16.0 * f64::EPSILON * hi);
    let mut active: Vec<usize> = (0..family.len()).collect();

    for _ in 0..80 {
        if hi - lo <= abs_tol {
            break;
        }
        let mid = 0.5 * (lo + hi);
        let mut max_hi = -1.0_f64;
        let mut max_lo = -1.0_f64;
        let mut evals = Vec::with_capacity(active.len());
        for &idx in &active {
            let (p, err) = family[idx].prob_exceeds(mid, work)?;
            max_hi = max_hi.max(p + err);
            max_lo = max_lo.max(p - err);
            evals.push((idx, p + err));
        }
        if max_hi <= alpha {
            hi = mid;
        } else if max_lo > alpha {
            // Only drop indices already guaranteed <= alpha at mid, since P_c(cv) decreases in cv.
            active.clear();
            for (idx, p_hi) in evals {
                if p_hi > alpha {
                    active.push(idx);
                }
            }
            lo = mid;
        } else {
            // Quadrature error band overlaps target size alpha; stop at the current conservative bracket.
            break;
        }
    }
    Ok((hi, [lo, hi]))
}

/// Solve `P_kappa(xi_q^s > cv) = 0.5` in the i.i.d. location model (`Section 4.2`)
/// on the normalized `lambda_1 = 1 / pi^2` eigenvalue scale, returning `f64::INFINITY`
/// if the `kappa -> inf` limit <= 0.5.
pub(crate) fn solve_kappa_50(lambdas: &[f64], cv: f64) -> Result<f64, CoreError> {
    let q = lambdas.len();
    if cv <= lambdas[q - 1] {
        return Ok(0.0);
    }
    if cv >= lambdas[0] {
        return Ok(f64::INFINITY);
    }

    let mut weights = vec![0.0_f64; q];
    // Asymptotic kappa -> infinity limit: weights (lambda_j - cv) * lambda_j.
    for j in 0..q {
        weights[j] = (lambdas[j] - cv) * lambdas[j];
    }
    let (p_inf, _) = imhof_prob(&weights)?;
    if p_inf <= 0.5 {
        return Ok(f64::INFINITY);
    }

    let eval_at = |tk: f64, w: &mut [f64]| -> Result<f64, CoreError> {
        let tk2 = tk * tk;
        for j in 0..q {
            w[j] = (lambdas[j] - cv) * (1.0 + tk2 * lambdas[j]);
        }
        Ok(imhof_prob(w)?.0)
    };

    if eval_at(0.0, &mut weights)? >= 0.5 {
        return Ok(0.0);
    }

    let mut lo = 0.0_f64;
    let mut hi = (lambdas[0].recip()).sqrt().max(1.0);
    let mut bracketed = false;
    for _ in 0..64 {
        let p = eval_at(hi, &mut weights)?;
        if p >= 0.5 {
            bracketed = true;
            break;
        }
        lo = hi;
        hi *= 2.0;
        if !hi.is_finite() {
            return Ok(f64::INFINITY);
        }
    }
    if !bracketed {
        return Ok(f64::INFINITY);
    }
    for _ in 0..50 {
        if hi - lo <= 1e-6 * (1.0 + hi) {
            break;
        }
        let mid = 0.5 * (lo + hi);
        if eval_at(mid, &mut weights)? >= 0.5 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}
