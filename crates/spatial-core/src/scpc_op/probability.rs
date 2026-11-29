//! Gaussian rejection probabilities, error-aware integration, and bidirectional critical-value calibration.

use crate::linalg::{EigenWorkspace, PreparedCovariance, RejectionOutcome, TailKind};
use crate::quadrature::RULE;
use crate::CoreError;
use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug)]
struct ProbabilityEval {
    probability: f64,
    error_estimate: f64,
}

fn log_one_plus_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

fn angular_product(cos2: f64, ratios: &[f64], logs: &[f64]) -> f64 {
    if cos2 <= 0.0 {
        return 0.0;
    }
    if !ratios.iter().any(|&v| !v.is_finite()) {
        let product: f64 = ratios.iter().map(|value| cos2 / (cos2 + value)).product();
        if product >= f64::MIN_POSITIVE {
            return product.sqrt();
        }
    }
    let log_cos = cos2.ln();
    (-0.5
        * logs
            .iter()
            .map(|ratio| log_one_plus_exp(ratio - log_cos))
            .sum::<f64>())
    .exp()
}

fn complement_integrand(sin2: f64, denom: f64, ratios: &[f64], scale: f64) -> f64 {
    let mut product = 1.0;
    let mut deficit = 0.0;
    for &ratio in ratios {
        let extra = (ratio / scale) * denom;
        let inv = 1.0 / (sin2 + extra);
        deficit += product * extra * inv;
        product *= sin2 * inv;
    }
    deficit / ((1.0 + product.sqrt()) * denom)
}

fn panel(f: &impl Fn(f64, f64) -> f64, left: f64, right: f64) -> f64 {
    const HALF: f64 = FRAC_PI_2 * 0.5;
    type Rule = [(f64, f64, f64); RULE.len()];
    static COMMON: OnceLock<[Rule; 3]> = OnceLock::new();
    let index = match (left, right) {
        (0.0, FRAC_PI_2) => Some(0),
        (0.0, HALF) => Some(1),
        (HALF, FRAC_PI_2) => Some(2),
        _ => None,
    };
    if let Some(index) = index {
        let rules = COMMON.get_or_init(|| {
            [(0.0, FRAC_PI_2), (0.0, HALF), (HALF, FRAC_PI_2)].map(|(lo, hi)| {
                RULE.map(|(node, weight)| {
                    let (sin, cos) = (lo + (hi - lo) * node).sin_cos();
                    (sin * sin, cos * cos, (hi - lo) * weight)
                })
            })
        });
        return rules[index]
            .iter()
            .map(|&(sin2, cos2, weight)| weight * f(sin2, cos2))
            .sum();
    }
    let width = right - left;
    width
        * RULE
            .iter()
            .map(|&(node, weight)| {
                let (sin, cos) = (left + width * node).sin_cos();
                weight * f(sin * sin, cos * cos)
            })
            .sum::<f64>()
}

const MAX_INTEGRATION_DEPTH: u8 = 20;

fn adaptive(
    f: &impl Fn(f64, f64) -> f64,
    lo: f64,
    hi: f64,
    whole: f64,
    tol: f64,
    rel_scale: f64,
    depth: u8,
) -> Result<(f64, f64), CoreError> {
    let mid = 0.5 * (lo + hi);
    if mid == lo || mid == hi {
        return Err(CoreError::numerical_accuracy(
            "SCPC adaptive quadrature interval collapsed before meeting accuracy tolerance",
        ));
    }
    let left = panel(f, lo, mid);
    let right = panel(f, mid, hi);
    let sum = left + right;
    let diff = (sum - whole).abs();
    let req_tol = tol.max(1e-11 * rel_scale * whole.abs());
    if !sum.is_finite() {
        return Err(CoreError::numerical_accuracy(
            "SCPC adaptive quadrature produced a non-finite integral",
        ));
    }
    if diff <= req_tol {
        return Ok((sum, diff));
    }
    if depth >= MAX_INTEGRATION_DEPTH {
        return Err(CoreError::numerical_accuracy("SCPC adaptive quadrature reached maximum recursion depth without meeting tolerance").with_message(format!(
            "SCPC probability quadrature did not meet accuracy tolerance {req_tol:.3e} (remaining diff {diff:.3e}) at recursion depth {MAX_INTEGRATION_DEPTH}."
        )));
    }
    let (l_val, l_err) = adaptive(f, lo, mid, left, tol * 0.5, rel_scale, depth + 1)?;
    let (r_val, r_err) = adaptive(f, mid, hi, right, tol * 0.5, rel_scale, depth + 1)?;
    Ok((l_val + r_val, l_err + r_err))
}

fn integrate(f: &impl Fn(f64, f64) -> f64, rel_scale: f64) -> Result<(f64, f64), CoreError> {
    let whole = panel(f, 0.0, FRAC_PI_2);
    if !whole.is_finite() {
        return Err(CoreError::numerical_accuracy(
            "SCPC quadrature initial panel produced non-finite value",
        ));
    }
    let est = whole.abs() * FRAC_2_PI;
    let tolerance = if est < 1e-8 {
        (1e-8 * whole.abs()).max(f64::MIN_POSITIVE) * rel_scale
    } else {
        (1e-11 / FRAC_2_PI) * rel_scale
    };
    let (val, err) = adaptive(f, 0.0, FRAC_PI_2, whole, tolerance, rel_scale, 0)?;
    Ok((val * FRAC_2_PI, err * FRAC_2_PI))
}

pub(super) struct CriticalSolution {
    pub cv: f64,
    pub bracket: [f64; 2],
    pub max_index: usize,
}

/// The fixed covariance laws for a single basis prefix and decay family.
pub(super) struct ProbabilityFamily {
    q: usize,
    laws: Vec<PreparedCovariance>,
}

impl ProbabilityFamily {
    pub(super) fn new(omegas: &[f64], width: usize, q: usize) -> Result<Self, CoreError> {
        let matrices = omegas.chunks_exact(width * width);
        if matrices.len() == 0 {
            return Err(CoreError::invalid_input("empty SCPC covariance family"));
        }
        let mut laws = Vec::with_capacity(matrices.len());
        let mut eigensolver = EigenWorkspace::new(q + 1);
        for (idx, omega) in matrices.enumerate() {
            let law = eigensolver.prepare(omega, width)?;
            if law.has_zero_denominator() {
                return Err(CoreError::calibration("SCPC benchmark covariance has zero denominator variance and positive numerator variance").with_message(format!(
                    "SCPC benchmark covariance point {idx} has positive numerator variance and identically zero denominator variance (infinite cutoff)."
                )));
            }
            laws.push(law);
        }
        Ok(Self { q, laws })
    }
}

pub(super) struct ProbabilityWorkspace {
    ratios: Vec<f64>,
    logs: Vec<f64>,
}

impl ProbabilityWorkspace {
    pub(super) fn new(q: usize) -> Self {
        Self {
            ratios: Vec::with_capacity(q),
            logs: Vec::with_capacity(q),
        }
    }

    fn evaluate_with_tail(
        &mut self,
        law: &PreparedCovariance,
        cv: f64,
        tail: TailKind,
        rel_tol_scale: f64,
    ) -> Result<ProbabilityEval, CoreError> {
        match law.rejection_eigen_ratios(
            cv,
            tail,
            &mut self.ratios,
            &mut self.logs,
        )? {
            RejectionOutcome::ZeroDenomPosNum => {
                return Err(CoreError::calibration(
                    "SCPC benchmark covariance has strictly positive numerator variance and identically zero denominator variance (infinite cutoff)",
                ));
            }
            RejectionOutcome::ExactProbability(p) => {
                return Ok(ProbabilityEval {
                    probability: p,
                    error_estimate: 0.0,
                });
            }
            RejectionOutcome::Integrate => {}
        }

        if self.ratios.is_empty() {
            return Err(CoreError::calibration(
                "SCPC benchmark covariance has zero denominator variance",
            ));
        }
        if self.ratios.len() == 1 {
            let p = FRAC_2_PI * (-0.5 * self.logs[0]).exp().atan();
            return Ok(ProbabilityEval {
                probability: p.clamp(0.0, 1.0),
                error_estimate: 8.0 * f64::EPSILON,
            });
        }

        let scale: f64 = self.ratios.iter().sum();
        if scale == 0.0 {
            if !self.logs.is_empty() && self.logs.iter().all(|v| v.is_finite()) {
                // `exp(log_r)` underflowed float64 for every denominator mode (extremely small `cv`):
                // complement probability is far below binary64 ULP, so p rounds to 1.0 cleanly.
                return Ok(ProbabilityEval {
                    probability: 1.0,
                    error_estimate: 16.0 * f64::EPSILON,
                });
            }
            return Err(CoreError::calibration(
                "SCPC benchmark covariance has zero denominator eigenvalues",
            ));
        }
        let (raw_prob, err_est) = if scale < 0.0625 {
            let root_scale = scale.sqrt();
            let (deficit, def_err) = integrate(
                &|sin2, cos2| complement_integrand(sin2, cos2 + scale * sin2, &self.ratios, scale),
                rel_tol_scale,
            )?;
            (1.0 - root_scale * deficit, root_scale * def_err)
        } else {
            integrate(
                &|_, cos2| angular_product(cos2, &self.ratios, &self.logs),
                rel_tol_scale,
            )?
        };

        let clamp_allow = err_est.max(1e-11) + 64.0 * f64::EPSILON;
        if raw_prob < -clamp_allow || raw_prob > 1.0 + clamp_allow {
            return Err(CoreError::numerical_accuracy(
                "SCPC quadrature excursion exceeded error allowance outside [0, 1]",
            ));
        }
        Ok(ProbabilityEval {
            probability: raw_prob.clamp(0.0, 1.0),
            error_estimate: err_est + 16.0 * f64::EPSILON,
        })
    }

    #[cfg(test)]
    pub(super) fn evaluate(
        &mut self,
        omega: &[f64],
        width: usize,
        cv: f64,
    ) -> Result<f64, CoreError> {
        let law = EigenWorkspace::new(width).prepare(omega, width)?;
        self.evaluate_with_tail(&law, cv, TailKind::Strict, 1.0)
            .map(|ev| ev.probability)
    }

    #[cfg(test)]
    pub(super) fn evaluate_inclusive(
        &mut self,
        omega: &[f64],
        width: usize,
        cv: f64,
    ) -> Result<f64, CoreError> {
        let law = EigenWorkspace::new(width).prepare(omega, width)?;
        self.evaluate_with_tail(&law, cv, TailKind::Inclusive, 1.0)
            .map(|ev| ev.probability)
    }

    fn maximum_with_tail(
        &mut self,
        family: &ProbabilityFamily,
        cv: f64,
        tail: TailKind,
        upper_error_aware: bool,
    ) -> Result<(ProbabilityEval, usize), CoreError> {
        let mut best_idx = 0;
        let mut best_eval = ProbabilityEval {
            probability: -1.0,
            error_estimate: 0.0,
        };
        let mut best_score = -1.0_f64;
        for (i, law) in family.laws.iter().enumerate() {
            let ev = self.evaluate_with_tail(law, cv, tail, 1.0)?;
            let score = if upper_error_aware {
                ev.probability + ev.error_estimate
            } else {
                ev.probability
            };
            if score > best_score {
                best_score = score;
                best_eval = ev;
                best_idx = i;
            }
        }
        Ok((best_eval, best_idx))
    }

    pub(super) fn maximum(
        &mut self,
        family: &ProbabilityFamily,
        cv: f64,
        tail: TailKind,
    ) -> Result<(f64, usize), CoreError> {
        let (ev, idx) = self.maximum_with_tail(family, cv, tail, false)?;
        Ok((ev.probability, idx))
    }

    fn eval_refined(
        &mut self,
        law: &PreparedCovariance,
        cv: f64,
        level: f64,
    ) -> Result<ProbabilityEval, CoreError> {
        let mut ev = self.evaluate_with_tail(law, cv, TailKind::Strict, 1.0)?;
        for scale in [0.05, 0.005] {
            if ev.probability + ev.error_estimate <= level
                || ev.probability - ev.error_estimate > level
            {
                break;
            }
            ev = self.evaluate_with_tail(law, cv, TailKind::Strict, scale)?;
        }
        Ok(ev)
    }

    /// Warm-started bidirectional error-aware critical-value solver over the prepared family (NO Student-t floor).
    pub(super) fn critical_with_hint(
        &mut self,
        family: &ProbabilityFamily,
        level: f64,
        tolerance: f64,
        cv_hint_t: Option<f64>,
    ) -> Result<CriticalSolution, CoreError> {
        let root_q = (family.q as f64).sqrt();
        let tol = tolerance / root_q;
        let grid_count = family.laws.len();

        let start = cv_hint_t
            .filter(|&v| v.is_finite() && v > 0.0)
            .map_or(2.0 / root_q, |v| v / root_q);

        let is_valid_upper =
            |ev: ProbabilityEval| -> bool { ev.probability + ev.error_estimate <= level };
        let is_valid_lower =
            |ev: ProbabilityEval| -> bool { ev.probability - ev.error_estimate > level };

        // Check global family at `start` to establish an initial direction cleanly.
        let (init_max, init_idx) =
            self.maximum_with_tail(family, start, TailKind::Strict, true)?;
        let init_refined = (!is_valid_upper(init_max))
            .then(|| {
                self.eval_refined(&family.laws[init_idx], start, level)
            })
            .transpose()?
            .filter(|&ev| is_valid_lower(ev));

        let (mut cv0, mut cv1, mut active) = if init_refined.is_some() {
            (start, start, init_idx)
        } else {
            // Search downward until some covariance is certified > level, or hit 0.
            let mut upper = start;
            let mut lower = start * 0.5;
            let mut found_lower = false;
            let mut low_idx = init_idx;
            for _ in 0..2048 {
                if lower <= f64::MIN_POSITIVE {
                    let (zmax, zidx) = self.maximum_with_tail(family, 0.0, TailKind::Strict, true)?;
                    if is_valid_upper(zmax) {
                        return Ok(CriticalSolution {
                            cv: 0.0,
                            bracket: [0.0, 0.0],
                            max_index: zidx,
                        });
                    }
                    lower = 0.0;
                    low_idx = zidx;
                    found_lower = true;
                    break;
                }
                let (m_eval, m_idx) = self.maximum_with_tail(family, lower, TailKind::Strict, true)?;
                if is_valid_upper(m_eval) {
                    upper = lower;
                    lower *= 0.5;
                } else {
                    let refined = self.eval_refined(&family.laws[m_idx], lower, level)?;
                    if is_valid_lower(refined) {
                        low_idx = m_idx;
                        found_lower = true;
                        break;
                    }
                    lower *= 0.5;
                }
            }
            if !found_lower {
                return Err(CoreError::numerical_accuracy(
                    "failed to locate lower rejection bracket for SCPC critical value",
                ));
            }
            (lower, upper, low_idx)
        };

        let mut converged = false;
        let mut final_idx = active;

        for _ in 0..=grid_count + 8 {
            let law = &family.laws[active];

            // Expand cv1 upward if needed until `active` satisfies upper error-aware bound.
            let mut ev1 = self.eval_refined(law, cv1, level)?;
            for iter in 0..1024 {
                if is_valid_upper(ev1) {
                    break;
                }
                if is_valid_lower(ev1) {
                    cv0 = cv1;
                }
                cv1 = if cv1 == 0.0 {
                    1.0 / root_q
                } else if iter < 32 {
                    cv1 + 1.0 / root_q
                } else {
                    cv1 * 2.0
                };
                if !cv1.is_finite() {
                    return Err(CoreError::calibration(
                        "SCPC critical value upper bracket overflowed",
                    ));
                }
                ev1 = self.eval_refined(law, cv1, level)?;
            }
            if !is_valid_upper(ev1) {
                return Err(CoreError::calibration(
                    "SCPC critical value could not be bracketed",
                ));
            }

            // Bisect inside `[cv0, cv1]` maintaining certified endpoints on both sides.
            while cv1 - cv0 > tol {
                let mid = cv0 + 0.5 * (cv1 - cv0);
                if mid == cv0 || mid == cv1 {
                    return Err(CoreError::numerical_accuracy(
                        "SCPC critical value bisection stagnated before meeting tolerance",
                    ));
                }
                let ev_mid = self.eval_refined(law, mid, level)?;
                if is_valid_lower(ev_mid) {
                    cv0 = mid;
                } else if is_valid_upper(ev_mid) {
                    cv1 = mid;
                    ev1 = ev_mid;
                } else {
                    return Err(CoreError::numerical_accuracy(
                        "SCPC critical value bisection could not separate bracket within quadrature error",
                    ));
                }
            }

            // Certify EVERY covariance in `omegas` at `cv1`, tracking worst failing member.
            let mut worst_fail: Option<(usize, ProbabilityEval)> = None;
            let mut worst_ok_idx = active;
            let mut worst_ok_score = ev1.probability + ev1.error_estimate;
            for (i, law) in family.laws.iter().enumerate() {
                let ev = if i == active {
                    ev1
                } else {
                    let raw = self.evaluate_with_tail(law, cv1, TailKind::Strict, 1.0)?;
                    if is_valid_upper(raw) {
                        raw
                    } else {
                        self.eval_refined(law, cv1, level)?
                    }
                };
                let score = ev.probability + ev.error_estimate;
                if is_valid_upper(ev) {
                    if score > worst_ok_score {
                        worst_ok_score = score;
                        worst_ok_idx = i;
                    }
                } else if worst_fail
                    .as_ref()
                    .is_none_or(|(_, prev)| score > prev.probability + prev.error_estimate)
                {
                    worst_fail = Some((i, ev));
                }
            }

            let Some((worst_i, worst_ev)) = worst_fail else {
                converged = true;
                final_idx = worst_ok_idx;
                break;
            };
            active = worst_i;
            if is_valid_lower(worst_ev) {
                cv0 = cv1;
            } else {
                cv1 += tol.max(1e-12);
            }
        }

        if !converged {
            return Err(CoreError::numerical_accuracy(
                "SCPC critical value calibration did not satisfy upper family criterion within budget",
            ));
        }

        Ok(CriticalSolution {
            cv: cv1 * root_q,
            bracket: [cv0 * root_q, cv1 * root_q],
            max_index: final_idx,
        })
    }
}
