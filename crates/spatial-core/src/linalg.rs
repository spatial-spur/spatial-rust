use crate::CoreError;

#[cfg(all(target_vendor = "apple", not(feature = "portable")))]
#[link(name = "Accelerate", kind = "framework")]
extern "C" {
    fn cblas_dgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: f64,
        c: *mut f64,
        ldc: i32,
    );
    fn vvexp(output: *mut f64, input: *const f64, count: *const i32);

}

#[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
pub(crate) fn faer_par() -> faer::Par {
    faer::Par::Seq
}

#[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
#[inline(always)]
fn fast_exp_block8(x: [f64; 8]) -> [f64; 8] {
    const INV_LN2: f64 = 1.4426950408889634;
    const LN2_HI: f64 = 0.6931471804855391;
    const LN2_LO: f64 = 7.440617110012397e-11;
    const SHIFT: f64 = 6755399441055744.0;
    const C2: f64 = 0.5;
    const C3: f64 = 1.0 / 6.0;
    const C4: f64 = 1.0 / 24.0;
    const C5: f64 = 1.0 / 120.0;
    const C6: f64 = 1.0 / 720.0;
    const C7: f64 = 1.0 / 5040.0;
    const C8: f64 = 1.0 / 40320.0;
    const C9: f64 = 1.0 / 362880.0;
    const C10: f64 = 1.0 / 3628800.0;
    const C11: f64 = 1.0 / 39916800.0;
    const C12: f64 = 1.0 / 479001600.0;

    let mut out = [0.0_f64; 8];
    for i in 0..8 {
        let z = x[i];
        let t = z * INV_LN2 + SHIFT;
        let kf = t - SHIFT;
        let r = (z - kf * LN2_HI) - kf * LN2_LO;
        let r2 = r * r;
        let r4 = r2 * r2;
        let e0 = 1.0 + r + r2 * (C2 + r * C3);
        let e1 = C4 + r * C5 + r2 * (C6 + r * C7);
        let e2 = C8 + r * C9 + r2 * (C10 + r * C11) + r4 * C12;
        let p = e0 + r4 * (e1 + r4 * e2);
        let scale_pow2 = f64::from_bits(t.to_bits().wrapping_add(1023) << 52);
        out[i] = scale_pow2 * p;
    }
    out
}

pub(crate) fn exp_scaled(input: &[f64], scale: f64, output: &mut [f64]) {
    assert_eq!(input.len(), output.len());
    if scale == 0.0 {
        output.fill(1.0);
        return;
    }
    #[cfg(all(target_vendor = "apple", not(feature = "portable")))]
    {
        for (out_chunk, in_chunk) in output
            .chunks_mut(i32::MAX as usize)
            .zip(input.chunks(i32::MAX as usize))
        {
            for (value, distance) in out_chunk.iter_mut().zip(in_chunk) {
                *value = scale * distance;
            }
            let count = out_chunk.len() as i32;
            unsafe { vvexp(out_chunk.as_mut_ptr(), out_chunk.as_ptr(), &count) };
        }
    }
    #[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
    {
        let mut in_chunks = input.chunks_exact(8);
        let mut out_chunks = output.chunks_exact_mut(8);
        for (ich, och) in (&mut in_chunks).zip(&mut out_chunks) {
            let z = [
                scale * ich[0],
                scale * ich[1],
                scale * ich[2],
                scale * ich[3],
                scale * ich[4],
                scale * ich[5],
                scale * ich[6],
                scale * ich[7],
            ];
            let fast_ok = (z[0].abs() <= 700.0)
                & (z[1].abs() <= 700.0)
                & (z[2].abs() <= 700.0)
                & (z[3].abs() <= 700.0)
                & (z[4].abs() <= 700.0)
                & (z[5].abs() <= 700.0)
                & (z[6].abs() <= 700.0)
                & (z[7].abs() <= 700.0);
            if fast_ok {
                och.copy_from_slice(&fast_exp_block8(z));
            } else {
                for j in 0..8 {
                    och[j] = z[j].exp();
                }
            }
        }
        for (value, distance) in out_chunks
            .into_remainder()
            .iter_mut()
            .zip(in_chunks.remainder())
        {
            *value = (scale * distance).exp();
        }
    }
}

/// Covariance and basis products use the same row-major convention.
pub(crate) fn multiply(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    k: usize,
    n: usize,
    transpose_a: bool,
) {
    assert!(
        m.checked_mul(k).is_some_and(|mk| a.len() >= mk)
            && k.checked_mul(n).is_some_and(|kn| b.len() >= kn)
            && m.checked_mul(n).is_some_and(|mn| c.len() >= mn),
        "matrix multiply buffer length mismatch"
    );
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c[..m * n].fill(0.0);
        return;
    }
    #[cfg(all(target_vendor = "apple", not(feature = "portable")))]
    {
        let lda = if transpose_a { m } else { k };
        if let (Ok(m_i32), Ok(n_i32), Ok(k_i32), Ok(lda_i32)) = (
            i32::try_from(m),
            i32::try_from(n),
            i32::try_from(k),
            i32::try_from(lda),
        ) {
            unsafe {
                cblas_dgemm(
                    101,
                    if transpose_a { 112 } else { 111 },
                    111,
                    m_i32,
                    n_i32,
                    k_i32,
                    1.0,
                    a.as_ptr(),
                    lda_i32,
                    b.as_ptr(),
                    n_i32,
                    0.0,
                    c.as_mut_ptr(),
                    n_i32,
                );
            }
        } else {
            c[..m * n].fill(0.0);
            if transpose_a {
                for l in 0..k {
                    let a_row = &a[l * m..(l + 1) * m];
                    let b_row = &b[l * n..(l + 1) * n];
                    for i in 0..m {
                        let a_val = a_row[i];
                        let c_row = &mut c[i * n..(i + 1) * n];
                        for j in 0..n {
                            c_row[j] += a_val * b_row[j];
                        }
                    }
                }
            } else {
                for i in 0..m {
                    let a_row = &a[i * k..(i + 1) * k];
                    let c_row = &mut c[i * n..(i + 1) * n];
                    for l in 0..k {
                        let a_val = a_row[l];
                        let b_row = &b[l * n..(l + 1) * n];
                        for j in 0..n {
                            c_row[j] += a_val * b_row[j];
                        }
                    }
                }
            }
        }
    }
    #[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
    {
        let a_view = if transpose_a {
            faer::MatRef::from_row_major_slice(&a[..k * m], k, m).transpose()
        } else {
            faer::MatRef::from_row_major_slice(&a[..m * k], m, k)
        };
        let b_view = faer::MatRef::from_row_major_slice(&b[..k * n], k, n);
        let mut c_view = faer::MatMut::from_row_major_slice_mut(&mut c[..m * n], m, n);
        faer::linalg::matmul::matmul(
            &mut c_view,
            faer::Accum::Replace,
            a_view,
            b_view,
            1.0,
            faer_par(),
        );
    }
}

fn check_bivariate_psd(a: f64, b: f64, d: f64) -> Result<(), CoreError> {
    let tol = 64.0 * f64::EPSILON;
    let error = || CoreError::numerical_accuracy("SCPC covariance is not positive semidefinite");
    let magnitude = a.abs().max(d.abs()).max(b.abs());
    if magnitude == 0.0 {
        return Ok(());
    }
    let (v0, v1) = (a / magnitude + tol, d / magnitude + tol);
    if v0 < 0.0 || v1 < 0.0 || b.abs() / magnitude > v0.sqrt() * v1.sqrt() {
        return Err(error());
    }
    Ok(())
}

/// Tail convention for SCPC quadratic-form probability evaluations:
/// - `Strict`: `P(G_0^2 - (k^2/q) sum G_l^2 > 0)` (used for critical-value calibration).
/// - `Inclusive`: `P(G_0^2 - (t^2/q) sum G_l^2 >= 0)` (used for observed two-sided p-values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TailKind {
    Strict,
    Inclusive,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum RejectionOutcome {
    ExactProbability(f64),
    ZeroDenomPosNum,
    Integrate,
}

fn variance_exponent(diag: f64) -> i32 {
    if diag > 0.0 {
        (diag.log2().floor() as i32).div_euclid(2)
    } else {
        0
    }
}

fn scale_power_of_two(value: f64, exponent: i32) -> f64 {
    if (-1022..=1023).contains(&exponent) {
        value * 2.0_f64.powi(exponent)
    } else {
        // Apply the scale in steps when it would overflow or underflow alone.
        (value * 2.0_f64.powi(exponent / 2)) * 2.0_f64.powi(exponent - exponent / 2)
    }
}

#[derive(Clone, Copy)]
struct ScaledVariances {
    numerator: f64,
    denominator: f64,
    cutoff_exponent: i32,
}

impl ScaledVariances {
    fn new(numerator: f64, denominator: f64) -> Self {
        Self::with_covariance(numerator, 0.0, denominator).0
    }

    fn with_covariance(numerator: f64, covariance: f64, denominator: f64) -> (Self, f64) {
        let en = variance_exponent(numerator);
        let ed = variance_exponent(denominator);
        let sn = 2.0_f64.powi(-en);
        let sd = 2.0_f64.powi(-ed);
        (
            Self {
                numerator: (numerator * sn) * sn,
                denominator: (denominator * sd) * sd,
                cutoff_exponent: ed - en,
            },
            (covariance * sn) * sd,
        )
    }

    fn scaled_cutoff(self, cv: f64) -> f64 {
        scale_power_of_two(cv, self.cutoff_exponent)
    }

    fn difference(self, t: f64) -> f64 {
        if t > 2.0_f64.powi(500) {
            return f64::NEG_INFINITY;
        }
        let td = t * self.denominator;
        let ttd = t * td;
        (self.numerator - ttd) - (t * t.mul_add(self.denominator, -td) + td.mul_add(t, -ttd))
    }

    fn compare_at_boundary(
        self,
        t: f64,
        trace_rel_error: f64,
    ) -> Result<std::cmp::Ordering, CoreError> {
        let difference = self.difference(t);
        let uncertainty = self.numerator * (trace_rel_error + 4.0 * f64::EPSILON.powi(2));
        if difference.abs() > uncertainty {
            return Ok(difference.total_cmp(&0.0));
        }

        let t_squared = t * t;
        // If t²d equals a binary64 value exactly, both products are exact near
        // the normalized cutoff: multiplying by d cannot remove significant bits.
        if trace_rel_error == 0.0
            && t.mul_add(t, -t_squared) == 0.0
            && t_squared.mul_add(self.denominator, -self.numerator) == 0.0
        {
            return Ok(std::cmp::Ordering::Equal);
        }
        Err(CoreError::numerical_accuracy(
            "SCPC singular cutoff could not be resolved in binary64",
        ))
    }
}

/// Certify zero 2x2 minors exactly. Comparing only the rounded products can
/// misclassify a genuinely positive but tiny variance as an atom.
pub(crate) fn equal_products(a: f64, b: f64, c: f64, d: f64) -> bool {
    let p = a * b;
    if !p.is_finite() || p != c * d {
        return false;
    }
    if p == 0.0 {
        return (a == 0.0 || b == 0.0) && (c == 0.0 || d == 0.0);
    }
    p.abs() >= f64::MIN_POSITIVE / f64::EPSILON.powi(2) && a.mul_add(b, -p) == c.mul_add(d, -p)
}

fn exact_nonnegative_sum(a: f64, b: f64, sum: f64) -> bool {
    // Sterbenz subtraction of the larger addend recovers the smaller exactly.
    sum - a.max(b) == a.min(b)
}

struct BivariateLaw {
    variances: ScaledVariances,
    determinant: f64,
    trace_rel_error: f64,
}

impl BivariateLaw {
    fn new(a: f64, b: f64, d: f64, symmetric: bool) -> Result<Self, CoreError> {
        check_bivariate_psd(a, b, d)?;
        let (variances, bn) = ScaledVariances::with_covariance(a, b, d);
        let (an, dn) = (variances.numerator, variances.denominator);
        let ad = an * dn;
        let bb = bn * bn;
        let determinant = if bb > 2.0 * ad {
            0.0
        } else {
            ((ad - bb) + (an.mul_add(dn, -ad) - bn.mul_add(bn, -bb))).max(0.0)
        };
        if determinant == 0.0 && !(symmetric && equal_products(an, dn, bn, bn)) {
            return Err(CoreError::numerical_accuracy(
                "SCPC singular cutoff has no exactly certified covariance minor",
            ));
        }
        Ok(Self {
            variances,
            determinant,
            trace_rel_error: 0.0,
        })
    }

    fn evaluate(&self, cv: f64, tail: TailKind) -> Result<f64, CoreError> {
        let t = self.variances.scaled_cutoff(cv);
        if self.determinant == 0.0 {
            return Ok(
                match self
                    .variances
                    .compare_at_boundary(t, self.trace_rel_error)?
                {
                    std::cmp::Ordering::Greater => 1.0,
                    std::cmp::Ordering::Equal if tail == TailKind::Inclusive => 1.0,
                    _ => 0.0,
                },
            );
        }
        let spread = 2.0 * self.determinant.sqrt();
        let (spread, difference) = if t > 2.0_f64.powi(500) {
            let scaled_spread = if t.is_finite() {
                spread / t
            } else {
                scale_power_of_two(spread / cv, -self.variances.cutoff_exponent)
            };
            (scaled_spread, self.variances.denominator)
        } else {
            (spread * t, -self.variances.difference(t))
        };
        Ok(spread.atan2(difference) / std::f64::consts::PI)
    }
}

fn one_factor_law(omega: &[f64], n: usize, width: usize) -> Option<BivariateLaw> {
    let e0 = variance_exponent(omega[0]);
    let s0 = 2.0_f64.powi(-e0);
    let numerator = (omega[0] * s0) * s0;
    let mut denom_max_e = i32::MIN;
    for i in 1..n {
        let diag = omega[i * width + i];
        if diag < 0.0 {
            return None;
        }
        let ei = variance_exponent(diag);
        if diag == 0.0 {
            if (0..n).any(|j| omega[i * width + j] != 0.0) {
                return None;
            }
            continue;
        }
        denom_max_e = denom_max_e.max(ei);
        let si = 2.0_f64.powi(-ei);
        let left = (omega[i * width] * s0) * si;
        // Check this diagonal minor first, before visiting the off-diagonal row.
        if !equal_products(numerator, (diag * si) * si, left, left) {
            return None;
        }
        for j in 1..i {
            let sj = 2.0_f64.powi(-variance_exponent(omega[j * width + j]));
            let sample = (omega[i * width + j] * si) * sj;
            let right = (omega[j * width] * s0) * sj;
            if !equal_products(numerator, sample, left, right) {
                return None;
            }
        }
    }
    let sd = 2.0_f64.powi(-denom_max_e);
    let mut denominator: f64 = 0.0;
    let mut trace_exact = true;
    for i in 1..n {
        let raw = omega[i * width + i];
        let term = (raw * sd) * sd;
        let next = denominator + term;
        // Sterbenz subtraction of the larger addend detects an exact sum.
        trace_exact &= ((term / sd) / sd == raw) && exact_nonnegative_sum(denominator, term, next);
        denominator = next;
    }
    Some(BivariateLaw {
        variances: ScaledVariances {
            numerator,
            denominator,
            cutoff_exponent: denom_max_e - e0,
        },
        determinant: 0.0,
        trace_rel_error: if trace_exact {
            0.0
        } else {
            4.0 * n as f64 * f64::EPSILON
        },
    })
}

fn isolated_coupling(
    omega: &[f64],
    n: usize,
    width: usize,
    a: f64,
) -> Option<(usize, ScaledVariances)> {
    let mut coupled = (1..n).filter(|&i| omega[i * width] != 0.0);
    let i = coupled.next()?;
    if coupled.next().is_some() || (1..n).any(|j| i != j && omega[i * width + j] != 0.0) {
        return None;
    }
    let d = omega[i * width + i];
    if d <= 0.0 {
        return None;
    }
    let (pair, b) = ScaledVariances::with_covariance(a, omega[i * width], d);
    equal_products(pair.numerator, pair.denominator, b, b).then_some((i, pair))
}

/// An exact minor plus proportional covariance rows certify G_0 = a G_i.
fn exact_coordinate_support(omega: &[f64], n: usize, width: usize) -> Option<ScaledVariances> {
    let numerator = omega[0];
    let i = (1..n).find(|&i| {
        omega[i * width + i] > 0.0
            && equal_products(numerator, omega[i * width + i], omega[i], omega[i])
    })?;
    let d = omega[i * width + i];
    let b = omega[i];
    let other_has_variance = (1..n).any(|j| i != j && omega[j * width + j] > 0.0);
    let proportional = (1..n).all(|j| equal_products(d, omega[j], b, omega[i * width + j]));
    (other_has_variance && proportional).then(|| ScaledVariances::new(numerator, d))
}

/// For diagonal D, certify G_0 = u'G_D with u_i = Cov(G_0, G_i) / D_ii.
fn exact_diagonal_support(omega: &[f64], n: usize, width: usize) -> Option<ScaledVariances> {
    let mut explained = 0.0;
    let mut radius_squared = 0.0;
    for i in 1..n {
        let d = omega[i * width + i];
        if d < 0.0 || (1..i).any(|j| omega[i * width + j] != 0.0) {
            return None;
        }

        let b = omega[i];
        if b == 0.0 {
            continue;
        }
        let coefficient = b / d;
        let term = coefficient * b;
        let squared = coefficient * coefficient;
        let next_explained = explained + term;
        let next_radius = radius_squared + squared;
        if !equal_products(coefficient, d, b, 1.0)
            || !equal_products(coefficient, b, term, 1.0)
            || !equal_products(coefficient, coefficient, squared, 1.0)
            || !exact_nonnegative_sum(explained, term, next_explained)
            || !exact_nonnegative_sum(radius_squared, squared, next_radius)
        {
            return None;
        }
        explained = next_explained;
        radius_squared = next_radius;
    }
    (explained == omega[0]).then(|| ScaledVariances::new(radius_squared, 1.0))
}

fn log_sum_exp(iter: impl Iterator<Item = f64> + Clone) -> f64 {
    let max_val = iter.clone().fold(f64::NEG_INFINITY, f64::max);
    if !max_val.is_finite() {
        return max_val;
    }
    max_val + iter.map(|x| (x - max_val).exp()).sum::<f64>().ln()
}

#[inline]
fn log1p_exp(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// Solve `H(u) = s * e^{-u} + sum w_j / (e^u + a_j) - 1 = 0` for `u = ln(lambda_pos) <= 0`.
/// Returns `Ok(None)` if `s == 0` and `alpha^2 >= sum w_j / mu_j` (no positive eigenvalue).
fn solve_lambda_pos_ln(
    active: &[(f64, f64)],
    s: f64,
    two_ln_alpha: f64,
    boundary_tol: f64,
) -> Result<Option<f64>, CoreError> {
    if active.is_empty() {
        return Ok(if s > 0.0 { Some(s.ln()) } else { None });
    }
    if s == 0.0 || boundary_tol > 0.0 {
        let ln_g0_over_alpha_sq = log_sum_exp(
            active
                .iter()
                .map(|&(mu, w)| w.ln() - two_ln_alpha - mu.ln()),
        );
        // A positive residual within the factorization error cannot certify
        // a positive mode at or above the estimated singular-law support.
        if ln_g0_over_alpha_sq <= boundary_tol && (s > 0.0 || ln_g0_over_alpha_sq >= -boundary_tol)
        {
            return Err(CoreError::numerical_accuracy(
                "SCPC singular cutoff could not be resolved in binary64",
            ));
        }
        if s == 0.0 && (!ln_g0_over_alpha_sq.is_finite() || ln_g0_over_alpha_sq <= 0.0) {
            return Ok(None);
        }
    }

    let eval_h = |u: f64| -> (f64, f64) {
        let s_term = if s > 0.0 { (s.ln() - u).exp() } else { 0.0 };
        let mut sum_t = 0.0_f64;
        let mut sum_tp = 0.0_f64;
        for &(mu, w) in active {
            let log_a = two_ln_alpha + mu.ln();
            let diff = log_a - u;
            let t = (w.ln() - u - log1p_exp(diff)).exp();
            let p = if diff > 700.0 {
                0.0
            } else if diff < -700.0 {
                1.0
            } else {
                (1.0 + diff.exp()).recip()
            };
            sum_t += t;
            sum_tp += t * p;
        }
        (s_term + sum_t - 1.0, -(s_term + sum_tp))
    };

    let mut u_hi = 0.0_f64;
    let (h_hi, _) = eval_h(u_hi);
    if h_hi >= 0.0 {
        return Ok(Some(0.0));
    }

    let mut u_lo = if s > 0.0 {
        let lo = s.ln();
        let (h_lo, _) = eval_h(lo);
        if h_lo <= 0.0 {
            return Ok(Some(lo));
        }
        lo
    } else {
        let min_log_a = active
            .iter()
            .map(|&(mu, _)| two_ln_alpha + mu.ln())
            .fold(f64::INFINITY, f64::min);
        let floor_u = min_log_a - 64.0;
        let mut u = min_log_a.min(0.0) - 1.0;
        let mut step = 1.0;
        loop {
            let (h_lo, _) = eval_h(u);
            if h_lo > 0.0 {
                break u;
            }
            if u <= floor_u || step > 1e12 {
                return Ok(None);
            }
            u -= step;
            step *= 2.0;
        }
    };

    let mut u = 0.5 * (u_lo + u_hi);
    for _ in 0..128 {
        if (u_hi - u_lo) <= 1e-15 {
            break;
        }
        let (h, dh) = eval_h(u);
        if h == 0.0 {
            return Ok(Some(u));
        }
        if h > 0.0 {
            u_lo = u;
        } else {
            u_hi = u;
        }
        let next = if dh != 0.0 && dh.is_finite() {
            u - h / dh
        } else {
            f64::NAN
        };
        if next.is_finite() && next > u_lo && next < u_hi {
            u = next;
        } else {
            u = 0.5 * (u_lo + u_hi);
        }
    }
    Ok(Some(0.5 * (u_lo + u_hi)))
}

/// Solve the negative root `eta in (a, b)` of
/// `-s / eta + sum_{j} w_j / (mu_j - eta) = alpha^2` with shifted coordinates
/// around `mid = 0.5 * (a + b)` so poles at `a` and `b` never cancel.
fn solve_eta_interval(
    active: &[(f64, f64)],
    s: f64,
    two_ln_alpha: f64,
    a: f64,
    k: usize,
) -> Result<f64, CoreError> {
    let b = active[k].0;
    let log_rhs = two_ln_alpha + b.ln();
    if log_rhs > 100.0 {
        return Ok(b);
    }
    let rhs = if log_rhs < -745.0 { 0.0 } else { log_rhs.exp() };
    let a_hat = a / b;
    let half = 0.5 * (1.0 - a_hat);
    if half <= 0.0 {
        return Ok(b);
    }
    let mid_hat = 0.5 * (a_hat + 1.0);

    let eval_direct = |u: f64| -> f64 {
        let mut val = if s > 0.0 { -s / u } else { 0.0 };
        for &(mu, w) in active {
            val += w / (mu / b - u);
        }
        val - rhs
    };

    if eval_direct(mid_hat) >= 0.0 {
        // Root lies in (a_hat, mid_hat]; parameterize by t = eta_hat - a_hat in (0, half].
        let pole_w = if a == 0.0 { s } else { active[k - 1].1 };
        let eval_near_a = |t: f64| -> (f64, f64, f64) {
            let mut non_pole = if a > 0.0 && s > 0.0 {
                -s / (a_hat + t)
            } else {
                0.0
            };
            let mut deriv = if a > 0.0 && s > 0.0 {
                let d = a_hat + t;
                s / (d * d)
            } else {
                0.0
            };
            for (j, &(mu, w)) in active.iter().enumerate() {
                if a > 0.0 && j + 1 == k {
                    continue;
                }
                let denom = if j < k {
                    -((a - mu) / b + t)
                } else {
                    (mu - a) / b - t
                };
                non_pole += w / denom;
                deriv += w / (denom * denom);
            }
            let pole = -pole_w / t;
            deriv += pole_w / (t * t);
            (pole + non_pole - rhs, non_pole - rhs, deriv)
        };

        let (_, r_half, _) = eval_near_a(half);
        let mut t_lo = if r_half > 0.0 {
            (0.5 * pole_w / r_half)
                .min(0.5 * half)
                .max(f64::MIN_POSITIVE)
        } else {
            half * 1e-6
        };
        for _ in 0..128 {
            let (f_lo, _, _) = eval_near_a(t_lo);
            if f_lo < 0.0 || t_lo <= f64::MIN_POSITIVE {
                break;
            }
            t_lo *= 0.25;
        }
        let mut t_hi = half;
        let mut t = (0.5 * (t_lo + t_hi)).min(t_lo.sqrt() * t_hi.sqrt().max(t_lo));
        if !(t > t_lo && t < t_hi) {
            t = 0.5 * (t_lo + t_hi);
        }
        for _ in 0..128 {
            if (t_hi - t_lo) <= 1e-15 * (a_hat + t_hi) {
                break;
            }
            let (f, _, df) = eval_near_a(t);
            if f == 0.0 {
                return Ok(b * (a_hat + t));
            }
            if f < 0.0 {
                t_lo = t;
            } else {
                t_hi = t;
            }
            let next = if df > 0.0 && df.is_finite() {
                t - f / df
            } else {
                f64::NAN
            };
            if next.is_finite() && next > t_lo && next < t_hi {
                t = next;
            } else if t_lo > 0.0 && t_hi / t_lo > 16.0 {
                t = t_lo.sqrt() * t_hi.sqrt();
            } else {
                t = 0.5 * (t_lo + t_hi);
            }
        }
        let eta_hat = a_hat + 0.5 * (t_lo + t_hi);
        Ok(b * eta_hat)
    } else {
        // Root lies in (mid_hat, 1.0); parameterize by t = 1.0 - eta_hat in (0, half).
        let pole_w = active[k].1;
        let eval_near_b = |t: f64| -> (f64, f64) {
            let mut val = if s > 0.0 { -s / (1.0 - t) } else { 0.0 };
            let mut deriv = if s > 0.0 {
                let d = 1.0 - t;
                -s / (d * d)
            } else {
                0.0
            };
            for (j, &(mu, w)) in active.iter().enumerate() {
                if j == k {
                    val += pole_w / t;
                    deriv -= pole_w / (t * t);
                } else if j < k {
                    let denom = (1.0 - mu / b) - t;
                    val -= w / denom;
                    deriv -= w / (denom * denom);
                } else {
                    let denom = (mu / b - 1.0) + t;
                    val += w / denom;
                    deriv -= w / (denom * denom);
                }
            }
            (val - rhs, deriv)
        };

        let mut t_lo = 0.0_f64;
        let mut t_hi = half;
        let mut t = if rhs > 0.0 {
            (pole_w / rhs).clamp(1e-16, 0.5 * half)
        } else {
            0.5 * half
        };
        for _ in 0..128 {
            if (t_hi - t_lo) <= 1e-15 {
                break;
            }
            let (f, df) = eval_near_b(t);
            if f == 0.0 {
                return Ok(b * (1.0 - t));
            }
            if f > 0.0 {
                t_lo = t;
            } else {
                t_hi = t;
            }
            let next = if df < 0.0 && df.is_finite() {
                t - f / df
            } else {
                f64::NAN
            };
            if next.is_finite() && next > t_lo && next < t_hi {
                t = next;
            } else {
                t = 0.5 * (t_lo + t_hi);
            }
        }
        Ok(b * (1.0 - 0.5 * (t_lo + t_hi)))
    }
}

pub(crate) struct EigenWorkspace {
    n: usize,
    matrix: Vec<f64>,
    auxiliary: Vec<f64>,
    scratch: Vec<f64>,
    coupling: Vec<f64>,
    terms: Vec<(f64, f64)>,
}

pub(crate) struct PreparedCovariance(RejectionLaw);

enum RejectionLaw {
    ZeroDenominator,
    ZeroNumerator,
    Bivariate(BivariateLaw),
    Spectral {
        log_variance_scale: f64,
        numerator: SpectralNumerator,
        boundary_tol: f64,
        active: Vec<(f64, f64)>,
        deflated: Vec<f64>,
    },
}

enum SpectralNumerator {
    Isolated(ScaledVariances),
    Schur {
        residual: f64,
        support: Option<ScaledVariances>,
    },
}

impl EigenWorkspace {
    pub(crate) fn new(n: usize) -> Self {
        let q = n - 1;
        Self {
            n,
            matrix: vec![0.0; q * q],
            auxiliary: vec![0.0; q],
            scratch: vec![0.0; q * q],
            coupling: vec![0.0; q],
            terms: Vec::with_capacity(q),
        }
    }

    #[cfg(test)]
    pub(crate) fn rejection_eigen_ratios(
        &mut self,
        omega: &[f64],
        width: usize,
        cv: f64,
        ratios: &mut Vec<f64>,
        logs: &mut Vec<f64>,
    ) -> Result<Option<f64>, CoreError> {
        match self.rejection_eigen_ratios_checked(
            omega,
            width,
            cv,
            TailKind::Strict,
            ratios,
            logs,
        )? {
            RejectionOutcome::ExactProbability(p) => Ok(Some(p)),
            RejectionOutcome::ZeroDenomPosNum => Ok(Some(1.0)),
            RejectionOutcome::Integrate => Ok(None),
        }
    }

    #[cfg(test)]
    fn rejection_eigen_ratios_checked(
        &mut self,
        omega: &[f64],
        width: usize,
        cv: f64,
        tail: TailKind,
        ratios: &mut Vec<f64>,
        logs: &mut Vec<f64>,
    ) -> Result<RejectionOutcome, CoreError> {
        self.prepare(omega, width)?
            .rejection_eigen_ratios(cv, tail, ratios, logs)
    }

    /// Validate and reduce one projected covariance to a cutoff-independent law.
    /// The denominator eigensystem is scratch; the law retains only its modes and couplings.
    pub(crate) fn prepare(
        &mut self,
        omega: &[f64],
        width: usize,
    ) -> Result<PreparedCovariance, CoreError> {
        let n = self.n;
        let base_tol = 32.0 * (n as f64) * f64::EPSILON;
        let psd_error =
            || CoreError::numerical_accuracy("SCPC covariance is not positive semidefinite");
        let raw_pos_diag = omega[0];
        let raw_neg_max_diag = (1..n).map(|i| omega[i * width + i]).fold(0.0_f64, f64::max);
        let overall_max_diag = raw_pos_diag.max(raw_neg_max_diag);
        let global_tol = base_tol * overall_max_diag;
        let mut exactly_symmetric = true;
        for i in 0..n {
            for j in 0..=i {
                let a = omega[i * width + j];
                let b = omega[j * width + i];
                if !a.is_finite() || !b.is_finite() {
                    return Err(CoreError::invalid_input(
                        "SCPC covariance contains non-finite values",
                    ));
                }
                if (a - b).abs() > global_tol {
                    return Err(CoreError::numerical_accuracy(
                        "SCPC covariance is not symmetric",
                    ));
                }
                exactly_symmetric &= a == b;
            }
        }
        let negative_diag_tol = base_tol * overall_max_diag * f64::EPSILON;
        let pos_tol = base_tol * raw_pos_diag.abs().max(overall_max_diag * f64::EPSILON);
        if raw_pos_diag < -pos_tol
            || (1..n).any(|i| {
                omega[i * width + i] < -(base_tol * raw_neg_max_diag).max(negative_diag_tol)
            })
        {
            return Err(psd_error());
        }

        let pos_diag = raw_pos_diag.max(0.0);
        if raw_neg_max_diag == 0.0 {
            for i in 1..n {
                for j in 0..=i {
                    if omega[i * width + j].midpoint(omega[j * width + i]) != 0.0 {
                        return Err(psd_error());
                    }
                }
            }
            if pos_diag > 0.0 {
                return Ok(PreparedCovariance(RejectionLaw::ZeroDenominator));
            }
            return Err(CoreError::degenerate(
                "SCPC covariance has zero numerator and zero denominator variance",
            ));
        }

        let j = (1..n).find(|&i| omega[i * width + i] > 0.0).unwrap();
        if (1..n).all(|i| {
            i == j || (0..n).all(|k| omega[i * width + k] == 0.0 && omega[k * width + i] == 0.0)
        }) {
            let d = omega[j * width + j];
            let (b, transpose) = (omega[j], omega[j * width]);
            if (b - transpose).abs() > 64.0 * f64::EPSILON * pos_diag.max(d).max(b.abs()) {
                return Err(CoreError::numerical_accuracy(
                    "SCPC covariance is not symmetric",
                ));
            }
            if pos_diag == 0.0 {
                check_bivariate_psd(pos_diag, b.midpoint(transpose), d)?;
                return Ok(PreparedCovariance(RejectionLaw::ZeroNumerator));
            }
            return Ok(PreparedCovariance(RejectionLaw::Bivariate(
                BivariateLaw::new(pos_diag, b.midpoint(transpose), d, b == transpose)?,
            )));
        }

        let mut isolated = None;
        let mut neg_scale = raw_neg_max_diag;
        if pos_diag > 0.0 && exactly_symmetric {
            if let Some(law) = one_factor_law(omega, n, width) {
                return Ok(PreparedCovariance(RejectionLaw::Bivariate(law)));
            }
            isolated = isolated_coupling(omega, n, width, pos_diag);
            if let Some((i, _)) = isolated {
                neg_scale = (1..n)
                    .filter(|&j| i != j)
                    .map(|j| omega[j * width + j])
                    .fold(0.0_f64, f64::max);
                if neg_scale == 0.0 {
                    return Err(CoreError::numerical_accuracy(
                        "SCPC covariance denominator support could not be resolved in binary64",
                    ));
                }
            }
        }

        let q = n - 1;
        let skip = isolated.map_or(0, |(index, _)| index);
        let s_neg = neg_scale.sqrt();
        for i in 1..n {
            for j in 1..=i {
                let sym = if i == skip || j == skip {
                    0.0
                } else {
                    omega[i * width + j].midpoint(omega[j * width + i])
                };
                let val = (sym / s_neg) / s_neg;
                if !val.is_finite() || (sym != 0.0 && val == 0.0) {
                    return Err(CoreError::numerical_accuracy(
                        "SCPC covariance denominator scale exceeds binary64 range",
                    ));
                }
                self.matrix[(i - 1) * q + j - 1] = val;
                self.matrix[(j - 1) * q + i - 1] = val;
            }
        }
        symmetric_eigen(
            &mut self.matrix,
            &mut self.auxiliary,
            Some(&mut self.scratch),
        )?;

        // Check the denominator on its own scale, even beside a large numerator.
        if self.auxiliary.iter().any(|&mu| mu < -base_tol) {
            return Err(CoreError::numerical_accuracy(
                "SCPC covariance denominator block is not positive semidefinite",
            ));
        }

        if pos_diag == 0.0 {
            if (1..n).any(|j| omega[j].midpoint(omega[j * width]).abs() > base_tol * neg_scale) {
                return Err(psd_error());
            }
            return Ok(PreparedCovariance(RejectionLaw::ZeroNumerator));
        }
        let log_variance_scale = neg_scale.ln() - pos_diag.ln();
        if let Some((_, variances)) = isolated {
            return Ok(PreparedCovariance(RejectionLaw::Spectral {
                log_variance_scale,
                numerator: SpectralNumerator::Isolated(variances),
                boundary_tol: base_tol,
                active: Vec::new(),
                deflated: self
                    .auxiliary
                    .iter()
                    .copied()
                    .filter(|&mu| mu > 0.0)
                    .collect(),
            }));
        }

        let s0 = pos_diag.sqrt();
        for i in 1..n {
            let sym = omega[i * width].midpoint(omega[i]);
            let r_i = (sym / s0) / s_neg;
            if !r_i.is_finite() {
                return Err(CoreError::numerical_accuracy(
                    "SCPC covariance normalization overflowed",
                ));
            }
            self.coupling[i - 1] = r_i;
        }

        self.terms.clear();
        for (&mu, eigenvector) in self.auxiliary.iter().zip(self.scratch.chunks_exact(q)) {
            let proj: f64 = eigenvector
                .iter()
                .zip(&self.coupling)
                .map(|(v, r)| v * r)
                .sum();
            if mu <= 0.0 {
                if proj * proj > (1.0 + base_tol) * base_tol {
                    return Err(psd_error());
                }
                continue;
            }
            // Retain strictly positive denominator modes, even below the PSD tolerance.
            let weight = (proj / mu.sqrt()).powi(2);
            if weight > 1.0 + base_tol {
                return Err(psd_error());
            }
            self.terms.push((mu, weight));
        }

        let w_sum: f64 = self.terms.iter().map(|&(_, w)| w).sum();
        if w_sum > 1.0 + base_tol {
            return Err(psd_error());
        }
        let support = if exactly_symmetric && w_sum > 1.0 - 1e-12 {
            exact_coordinate_support(omega, n, width)
                .or_else(|| exact_diagonal_support(omega, n, width))
        } else {
            None
        };
        let mut s = (1.0 - w_sum).max(0.0);
        if support.is_some() {
            s = 0.0;
        } else if w_sum > 1.0 - 1e-12 {
            // Recompute the Schur complement without normalization by sqrt(pos_diag).
            let mut b_quad = 0.0_f64;
            for (&mu, eigenvector) in self.auxiliary.iter().zip(self.scratch.chunks_exact(q)) {
                if mu <= 0.0 {
                    continue;
                }
                let raw_proj: f64 = eigenvector
                    .iter()
                    .enumerate()
                    .map(|(k, v)| {
                        let sym = omega[(k + 1) * width].midpoint(omega[k + 1]);
                        v * (sym / s_neg)
                    })
                    .sum();
                b_quad += (raw_proj / mu.sqrt()).powi(2);
            }
            if b_quad.is_finite() {
                let diff = (pos_diag - b_quad) / pos_diag;
                if diff >= -base_tol {
                    s = diff.clamp(0.0, 1.0);
                }
            }
        }
        if w_sum > 0.0 && (w_sum > 1.0 || w_sum > 1.0 - s) {
            let scale = (1.0 - s) / w_sum;
            for (_, w) in &mut self.terms {
                *w *= scale;
            }
        }

        self.terms.sort_by(|a, b| a.0.total_cmp(&b.0));
        let boundary_tol = if self.terms.len() <= 1 {
            if s == 0.0 {
                base_tol
            } else {
                0.0
            }
        } else {
            let largest = self.terms.last().unwrap().0;
            // Schur residuals inherit the error of the coupled inverse modes.
            // Weight them by their participation to keep an uncoupled small
            // eigenvalue from overstating the uncertainty in the residual.
            let coupled_condition: f64 = self.terms.iter().map(|&(mu, w)| w * largest / mu).sum();
            if s <= base_tol * coupled_condition.max(1.0) {
                base_tol * largest / self.terms[0].0
            } else {
                0.0
            }
        };
        let mut deflated = Vec::new();
        let mut active: Vec<(f64, f64)> = Vec::new();
        for &(mu, w) in &self.terms {
            if w <= 1e-30 {
                deflated.push(mu);
            } else if let Some(last) = active.last_mut() {
                if mu - last.0 <= 32.0 * f64::EPSILON * mu {
                    let w_tot = last.1 + w;
                    let mu_merged = (last.1 * last.0 + w * mu) / w_tot;
                    let mu_defl = (w * last.0 + last.1 * mu) / w_tot;
                    last.0 = mu_merged;
                    last.1 = w_tot;
                    deflated.push(mu_defl);
                } else {
                    active.push((mu, w));
                }
            } else {
                active.push((mu, w));
            }
        }
        Ok(PreparedCovariance(RejectionLaw::Spectral {
            log_variance_scale,
            numerator: SpectralNumerator::Schur {
                residual: s,
                support,
            },
            boundary_tol,
            active,
            deflated,
        }))
    }
}

impl PreparedCovariance {
    pub(crate) fn has_zero_denominator(&self) -> bool {
        matches!(self.0, RejectionLaw::ZeroDenominator)
    }

    pub(crate) fn rejection_eigen_ratios(
        &self,
        cv: f64,
        tail: TailKind,
        ratios: &mut Vec<f64>,
        logs: &mut Vec<f64>,
    ) -> Result<RejectionOutcome, CoreError> {
        ratios.clear();
        logs.clear();
        if !cv.is_finite() {
            return Err(CoreError::invalid_input(
                "SCPC critical value must be finite",
            ));
        }
        let RejectionLaw::Spectral {
            log_variance_scale,
            numerator,
            boundary_tol,
            active,
            deflated,
        } = &self.0
        else {
            return Ok(match &self.0 {
                RejectionLaw::ZeroDenominator => RejectionOutcome::ZeroDenomPosNum,
                RejectionLaw::ZeroNumerator => RejectionOutcome::ExactProbability(f64::from(
                    cv < 0.0 || (cv == 0.0 && tail == TailKind::Inclusive),
                )),
                RejectionLaw::Bivariate(law) => RejectionOutcome::ExactProbability(if cv <= 0.0 {
                    1.0
                } else {
                    law.evaluate(cv, tail)?
                }),
                RejectionLaw::Spectral { .. } => unreachable!(),
            });
        };
        if cv <= 0.0 {
            return Ok(RejectionOutcome::ExactProbability(1.0));
        }

        let two_ln_alpha = 2.0 * cv.ln() + log_variance_scale;
        let (s, ln_lambda_pos) = match numerator {
            SpectralNumerator::Isolated(pair) => {
                // This common factor is independent of all other denominator modes.
                // The signed coefficient must retain its low bits near cancellation.
                let t = pair.scaled_cutoff(cv);
                if pair.compare_at_boundary(t, 0.0)? != std::cmp::Ordering::Greater {
                    return Ok(RejectionOutcome::ExactProbability(0.0));
                }
                (0.0, (pair.difference(t) / pair.numerator).ln())
            }
            SpectralNumerator::Schur { residual, support } => {
                if let Some(pair) = support {
                    if pair.compare_at_boundary(pair.scaled_cutoff(cv), 0.0)?
                        != std::cmp::Ordering::Greater
                    {
                        // The certified linear predictor bounds |G_0| / ||G_D||.
                        // Equality here is confined to a probability-zero set.
                        return Ok(RejectionOutcome::ExactProbability(0.0));
                    }
                }
                let Some(root) =
                    solve_lambda_pos_ln(active, *residual, two_ln_alpha, *boundary_tol)?
                else {
                    if support.is_some() {
                        return Ok(RejectionOutcome::ExactProbability(0.0));
                    }
                    return Err(CoreError::numerical_accuracy(
                        "SCPC covariance has no resolvable positive quadratic-form mode",
                    ));
                };
                (*residual, root)
            }
        };

        let mut add_ratio = |eta: f64| {
            if eta > 0.0 {
                let log_r = two_ln_alpha + eta.ln() - ln_lambda_pos;
                logs.push(log_r);
                ratios.push(log_r.exp());
            }
        };
        if !active.is_empty() {
            if s > 0.0 {
                add_ratio(solve_eta_interval(active, s, two_ln_alpha, 0.0, 0)?);
            }
            for k in 1..active.len() {
                add_ratio(solve_eta_interval(
                    active,
                    s,
                    two_ln_alpha,
                    active[k - 1].0,
                    k,
                )?);
            }
        }
        for &eta in deflated {
            add_ratio(eta);
        }

        if logs.is_empty() {
            return Err(CoreError::numerical_accuracy(
                "SCPC covariance has no resolvable negative quadratic-form mode",
            ));
        }
        Ok(RejectionOutcome::Integrate)
    }
}

pub(crate) fn symmetric_eigen(
    a: &mut [f64],
    values: &mut [f64],
    mut vectors: Option<&mut [f64]>,
) -> Result<(), CoreError> {
    let n = values.len();
    if let Some(vectors) = vectors.as_deref_mut() {
        vectors.fill(0.0);
        for i in 0..n {
            vectors[i * n + i] = 1.0;
        }
    }
    for _ in 0..64 {
        let mut changed = false;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                if apq == 0.0
                    || apq.abs() <= 4.0 * f64::EPSILON * (app.abs().sqrt() * aqq.abs().sqrt())
                {
                    continue;
                }
                changed = true;
                let difference = (aqq - app) * 0.5;
                let tangent = if difference == 0.0 {
                    1.0
                } else {
                    apq / (difference + difference.signum() * difference.hypot(apq))
                };
                let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
                let sine = tangent * cosine;
                a[p * n + p] = app - tangent * apq;
                a[q * n + q] = aqq + tangent * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for k in (0..n).filter(|&k| k != p && k != q) {
                    let left = a[k * n + p];
                    let right = a[k * n + q];
                    a[k * n + p] = cosine * left - sine * right;
                    a[k * n + q] = sine * left + cosine * right;
                    a[p * n + k] = a[k * n + p];
                    a[q * n + k] = a[k * n + q];
                }
                if let Some(vectors) = vectors.as_deref_mut() {
                    for k in 0..n {
                        let left = vectors[p * n + k];
                        let right = vectors[q * n + k];
                        vectors[p * n + k] = cosine * left - sine * right;
                        vectors[q * n + k] = sine * left + cosine * right;
                    }
                }
            }
        }
        if !changed {
            for (i, value) in values.iter_mut().enumerate() {
                *value = a[i * n + i];
            }
            return Ok(());
        }
    }
    Err(CoreError::internal(
        "SCPC covariance eigensolver failed to converge",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_small_numerator_mode_requires_a_resolved_cutoff() {
        let small = 2.0_f64.powi(-28);
        let (a, b) = (-20.0 * small.sqrt(), 15.0 * small.sqrt());
        // G_0 = 5 U and the denominator rotates (5 Z, 5 sqrt(small) U).
        let omega = [
            25.0,
            a,
            b,
            a,
            9.0 + 16.0 * small,
            12.0 - 12.0 * small,
            b,
            12.0 - 12.0 * small,
            16.0 + 9.0 * small,
        ];
        let law = EigenWorkspace::new(3).prepare(&omega, 3).unwrap();
        for cv in [small.sqrt().recip(), 1.01 / small.sqrt()] {
            match law.rejection_eigen_ratios(
                cv,
                TailKind::Inclusive,
                &mut Vec::new(),
                &mut Vec::new(),
            ) {
                Ok(RejectionOutcome::ExactProbability(p)) => assert_eq!(p, 0.0),
                Err(e) => assert_eq!(e.kind(), crate::ErrorKind::NumericalAccuracy),
                Ok(other) => panic!("cutoff {cv} produced {other:?} at or above the support"),
            }
        }
    }

    #[test]
    fn multiply_respects_row_major_layout_and_transpose() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let mut product = [0.0; 4];
        multiply(&a, &b, &mut product, 2, 3, 2, false);
        assert_eq!(product, [58.0, 64.0, 139.0, 154.0]);

        let mut transposed = [0.0; 9];
        multiply(&a, &b, &mut transposed, 3, 2, 3, true);
        assert_eq!(
            transposed,
            [47.0, 52.0, 57.0, 64.0, 71.0, 78.0, 81.0, 90.0, 99.0]
        );

        let mut product = [1.0; 6];
        multiply(&[], &[], &mut product, 2, 0, 3, false);
        assert_eq!(product, [0.0; 6]);
    }

    #[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
    #[test]
    fn exp_scaled_matches_libm_across_range_and_boundaries() {
        let mut xs = Vec::new();
        for i in 0..=2000 {
            xs.push(-700.0 + 1400.0 * (i as f64 / 2000.0));
        }
        xs.extend_from_slice(&[
            -700.0,
            -700.1,
            -708.0,
            -750.0,
            0.0,
            -0.0,
            700.0,
            700.1,
            710.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ]);
        let mut out = vec![0.0; xs.len()];
        exp_scaled(&xs, 1.0, &mut out);
        for (i, (&x, &got)) in xs.iter().zip(&out).enumerate() {
            let expected = x.exp();
            if expected.is_nan() {
                assert!(got.is_nan(), "idx {i}");
            } else if expected.is_infinite() {
                assert_eq!(got, expected, "idx {i}");
            } else if expected == 0.0 {
                assert_eq!(got, 0.0, "idx {i}");
            } else {
                let rel = (got - expected).abs() / expected;
                assert!(
                    rel < 2e-15,
                    "idx {i} x={x} got={got} expected={expected} rel={rel}"
                );
            }
        }
        let mut scaled = vec![0.0; xs.len()];
        exp_scaled(&xs, -0.5, &mut scaled);
        for (i, (&x, &got)) in xs.iter().zip(&scaled).enumerate() {
            let expected = (-0.5 * x).exp();
            if expected.is_finite() && expected > 0.0 {
                let rel = (got - expected).abs() / expected;
                assert!(rel < 2e-15, "scaled idx {i} x={x} rel={rel}");
            }
        }
    }

    #[test]
    fn rejection_eigen_ratios_handles_zero_cv_scale_disparity_and_indefiniteness() {
        let mut ratios = Vec::new();
        let mut logs = Vec::new();

        // 1. Scale disparity IV and FE blocks produce non-trivial pos and neg modes.
        let cov_iv = [1.0, 5e6, 5e6, 1e14];
        let mut ws2 = EigenWorkspace::new(2);
        assert!(matches!(
            ws2.rejection_eigen_ratios(&cov_iv, 2, 1.0, &mut ratios, &mut logs),
            Ok(Some(p)) if p > 0.0 && p < 1.0
        ));
        assert!(matches!(
            ws2.rejection_eigen_ratios(&[1.0, 0.0, 0.0, 1e14], 2, 1.0, &mut ratios, &mut logs),
            Ok(Some(p)) if p > 0.0 && p < 1e-6
        ));
        assert!(matches!(
            ws2.rejection_eigen_ratios(&[1e14, 0.0, 0.0, 1.0], 2, 1.0, &mut ratios, &mut logs),
            Ok(Some(p)) if p > 0.999999 && p < 1.0
        ));

        // 2. Correlated 10x10 SPD matrix at cv == 0.0 must return exact 1.0 (zero Jacobi roundoff).
        let n10 = 10usize;
        let mut omega10 = vec![0.0_f64; n10 * n10];
        for i in 0..n10 {
            for j in 0..n10 {
                omega10[i * n10 + j] = (-0.35 * ((i as f64) - (j as f64)).abs()).exp();
            }
        }
        let mut ws10 = EigenWorkspace::new(n10);
        let p0 = ws10
            .rejection_eigen_ratios(&omega10, n10, 0.0, &mut ratios, &mut logs)
            .unwrap();
        assert_eq!(p0, Some(1.0));

        // 3. Extreme scale disparity diagonal Diag(1e200, 1e-120, 1e-120) at cv = 1e160 -> ratios ~ 1.0.
        let mut ws3 = EigenWorkspace::new(3);
        let res_extreme = ws3
            .rejection_eigen_ratios(
                &[1e200, 0.0, 0.0, 0.0, 1e-120, 0.0, 0.0, 0.0, 1e-120],
                3,
                1e160,
                &mut ratios,
                &mut logs,
            )
            .unwrap();
        assert!(res_extreme.is_none());
        assert_eq!(ratios.len(), 2);
        for &r in &ratios {
            assert!((r - 1.0).abs() < 1e-12, "unexpected ratio {r}");
        }

        // 4. Rank-1 extreme scale disparity v = (2^400, 2^-400, 2^-400).
        let hi = 2.0_f64.powi(400);
        let lo = 2.0_f64.powi(-400);
        let v = [hi, lo, lo];
        let mut r1 = [0.0_f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                r1[i * 3 + j] = v[i] * v[j];
            }
        }
        let cv_thresh = (hi / lo) / 2.0_f64.sqrt();
        assert_eq!(
            ws3.rejection_eigen_ratios(&r1, 3, 0.5 * cv_thresh, &mut ratios, &mut logs)
                .unwrap(),
            Some(1.0)
        );
        assert_eq!(
            ws3.rejection_eigen_ratios(&r1, 3, 2.0 * cv_thresh, &mut ratios, &mut logs)
                .unwrap(),
            Some(0.0)
        );

        // 5. Validation guards: non-finite, asymmetric, indefinite, roundoff.
        assert!(ws2
            .rejection_eigen_ratios(
                &[f64::INFINITY, 0.0, 0.0, 1.0],
                2,
                1.0,
                &mut ratios,
                &mut logs
            )
            .is_err());
        assert!(ws2
            .rejection_eigen_ratios(&[1.0, 0.5, 0.0, 1.0], 2, 1.0, &mut ratios, &mut logs)
            .is_err());
        assert!(ws2
            .rejection_eigen_ratios(&[0.0, 1.0, 1.0, 0.0], 2, 1.0, &mut ratios, &mut logs)
            .is_err());

        let eps = f64::EPSILON;
        // Scale-aware PSD check: a materially indefinite small-variance block
        // hidden beside a large numerator variance MUST fail cleanly!
        let indefinite_small = [1e12, 0.0, 0.0, 0.0, eps, 16.0 * eps, 0.0, 16.0 * eps, 0.0];
        assert!(ws3
            .rejection_eigen_ratios(&indefinite_small, 3, 1.0, &mut ratios, &mut logs)
            .is_err());
        // Within-block rounding (~2 * eps * diag) passes cleanly without false failure.
        let roundoff = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -2.0 * eps];
        let ro_res = ws3
            .rejection_eigen_ratios(&roundoff, 3, 1.0, &mut ratios, &mut logs)
            .unwrap();
        assert!(ro_res.is_none() || ro_res == Some(1.0));

        let indefinite = [1.0, 0.0, 0.0, 0.0, eps, 1e-3, 0.0, 1e-3, 0.0];
        assert!(ws3
            .rejection_eigen_ratios(&indefinite, 3, 1.0, &mut ratios, &mut logs)
            .is_err());
        assert!(ws3
            .rejection_eigen_ratios(
                &[1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 2.0, 1.0],
                3,
                0.0,
                &mut ratios,
                &mut logs,
            )
            .is_err());
    }

    #[test]
    fn tail_kind_distinguishes_strict_vs_inclusive_at_genuine_atom() {
        let mut ws2 = EigenWorkspace::new(2);
        let mut ratios = Vec::new();
        let mut logs = Vec::new();
        // G_0 = G_1 => |G_0 / G_1| = 1 almost surely; strict at cv=1 is 0, inclusive is 1.
        let atom2 = [1.0, 1.0, 1.0, 1.0];
        assert_eq!(
            ws2.rejection_eigen_ratios_checked(
                &atom2,
                2,
                1.0,
                TailKind::Strict,
                &mut ratios,
                &mut logs
            )
            .unwrap(),
            RejectionOutcome::ExactProbability(0.0)
        );
        assert_eq!(
            ws2.rejection_eigen_ratios_checked(
                &atom2,
                2,
                1.0,
                TailKind::Inclusive,
                &mut ratios,
                &mut logs
            )
            .unwrap(),
            RejectionOutcome::ExactProbability(1.0)
        );
    }

    #[test]
    fn dense_omega_eigen_ratios_match_direct_decomposition() {
        // Test non-trivial 4x4 dense covariance against direct Omega^{1/2} D Omega^{1/2} eigen.
        let n = 4usize;
        let coords = [0.0_f64, 0.3, 1.1, 2.4];
        let mut omega = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in 0..n {
                omega[i * n + j] = (-0.7 * (coords[i] - coords[j]).abs()).exp();
            }
        }
        let mut a = omega.clone();
        let mut vals = vec![0.0; n];
        let mut vecs = vec![0.0; n * n];
        symmetric_eigen(&mut a, &mut vals, Some(&mut vecs)).unwrap();
        let cv = 1.5_f64;
        let mut mat = vec![0.0; n * n];
        for i in 0..n {
            for j in i..n {
                let inner: f64 = (1..n).map(|k| vecs[i * n + k] * vecs[j * n + k]).sum();
                let v =
                    (vecs[i * n] * vecs[j * n] - cv * cv * inner) * vals[i].sqrt() * vals[j].sqrt();
                mat[i * n + j] = v;
                mat[j * n + i] = v;
            }
        }
        let mut evs = vec![0.0; n];
        symmetric_eigen(&mut mat, &mut evs, None).unwrap();
        let max_p = evs.iter().copied().fold(0.0_f64, f64::max);
        let mut ref_r: Vec<f64> = evs
            .iter()
            .filter(|&&v| v < 0.0)
            .map(|&v| -v / max_p)
            .collect();
        ref_r.sort_by(|a, b| a.total_cmp(b));

        let mut ws = EigenWorkspace::new(n);
        let mut ratios = Vec::new();
        let mut logs = Vec::new();
        ws.rejection_eigen_ratios(&omega, n, cv, &mut ratios, &mut logs)
            .unwrap();
        ratios.sort_by(|a, b| a.total_cmp(b));
        assert_eq!(ratios.len(), ref_r.len());
        for (a, b) in ratios.iter().zip(&ref_r) {
            assert!((a - b).abs() < 1e-11, "got={ratios:?} vs ref={ref_r:?}");
        }
    }

    #[test]
    fn n2_negative_cv_rejects_non_psd_and_subnormal_one_factor_ignores_zero_diags() {
        let mut ws2 = EigenWorkspace::new(2);
        let mut ratios = Vec::new();
        let mut logs = Vec::new();
        assert!(ws2
            .rejection_eigen_ratios(&[1.0, 2.0, 2.0, 1.0], 2, -1.0, &mut ratios, &mut logs)
            .is_err());

        // Rank-1 subnormal matrix with a zero denominator diagonal alongside a subnormal one.
        let sub = 1e-312_f64;
        let omega = [sub, 0.0, sub, 0.0, 0.0, 0.0, sub, 0.0, sub];
        let law = one_factor_law(&omega, 3, 3).unwrap();
        assert_eq!(law.evaluate(0.5, TailKind::Strict).unwrap(), 1.0);
        assert_eq!(law.evaluate(2.0, TailKind::Strict).unwrap(), 0.0);
        assert_eq!(law.evaluate(1.0, TailKind::Strict).unwrap(), 0.0);
        assert_eq!(law.evaluate(1.0, TailKind::Inclusive).unwrap(), 1.0);
    }
}
