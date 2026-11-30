//! 0.6.0 scale-invariant exponential decay calibration with analytic bracketing
//! and separate positive-pair residuals.

use crate::distance::UnitDiameterGeometry;
use crate::threads::{check_native_process, use_parallel};
use crate::{linalg, CoreError};
use rayon::prelude::*;

const CHUNK_SIZE: usize = 32_768;
const MAX_CALIBRATION_ITERS: usize = 128;

#[cfg(test)]
std::thread_local! {
    static CALIBRATE_GEOMETRY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn reset_calibrate_geometry_calls() {
    CALIBRATE_GEOMETRY_CALLS.with(|c| c.set(0));
}

#[cfg(test)]
pub(crate) fn calibrate_geometry_calls() -> usize {
    CALIBRATE_GEOMETRY_CALLS.with(|c| c.get())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationCriterion {
    ClosedFormEquidistant,
    ResidualTolerance,
    BracketWidth,
}

impl CalibrationCriterion {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClosedFormEquidistant => "closed_form_equidistant",
            Self::ResidualTolerance => "residual_tolerance",
            Self::BracketWidth => "bracket_width",
        }
    }
}

/// Diagnostics for the solve at the lower endpoint of a finite decay mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecayCalibrationDiagnostics {
    pub achieved_avc: f64,
    pub residual: f64,
    /// Final numerical bracket in normalized decay-rate units.
    pub bracket_norm: [f64; 2],
    pub iterations: usize,
    pub criterion: CalibrationCriterion,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DecayCalibration {
    pub c_norm: f64,
    pub c_phys: f64,
    pub diagnostics: DecayCalibrationDiagnostics,
}

/// Evaluate average pairwise correlation `mean(exp(-c * dist))`.
pub fn avg_correlation(c: f64, distances: &[f64]) -> f64 {
    let _ = check_native_process();
    if distances.is_empty() {
        return f64::NAN;
    }
    let sum_chunk = |scratch: &mut Vec<f64>, chunk: &[f64]| {
        scratch.resize(chunk.len(), 0.0);
        linalg::exp_scaled(chunk, -c, scratch);
        scratch.iter().sum::<f64>()
    };
    let chunk_sums: Vec<f64> = if use_parallel() && distances.len() >= 4 * CHUNK_SIZE {
        distances
            .par_chunks(CHUNK_SIZE)
            .map_init(Vec::new, sum_chunk)
            .collect()
    } else {
        let mut scratch = Vec::with_capacity(distances.len().min(CHUNK_SIZE));
        distances
            .chunks(CHUNK_SIZE)
            .map(|chunk| sum_chunk(&mut scratch, chunk))
            .collect()
    };
    chunk_sums.into_iter().sum::<f64>() / distances.len() as f64
}

/// Fraction of zero-distance pairs in `distances` (co-location correlation floor).
pub fn correlation_floor(distances: &[f64]) -> Result<f64, CoreError> {
    if distances.is_empty() {
        return Err(CoreError::invalid_input(
            "at least two locations are required",
        ));
    }
    let mut zeros = 0usize;
    for &d in distances {
        if !d.is_finite() || d < 0.0 {
            return Err(CoreError::invalid_input(
                "distances must be finite and nonnegative",
            ));
        }
        if d == 0.0 {
            zeros += 1;
        }
    }
    Ok(zeros as f64 / distances.len() as f64)
}

/// Evaluate strictly-positive pair sums `(sum_{d>0} term(c, d), sum_{d>0} d * exp(-c * d))`
/// without including `d == 0` co-located pairs in exponential accumulation.
pub(crate) fn eval_positive_pair_chunk(
    distances: &[f64],
    c: f64,
    near_one: bool,
    pos_buf: &mut Vec<f64>,
    exp_buf: &mut Vec<f64>,
) -> (f64, f64) {
    if near_one {
        return distances
            .iter()
            .fold((0.0, 0.0), |(delta_sum, slope_sum), &d| {
                if d == 0.0 {
                    (delta_sum, slope_sum)
                } else {
                    let m1 = (-c * d).exp_m1();
                    (delta_sum + m1, slope_sum + d * (1.0 + m1))
                }
            });
    }
    pos_buf.clear();
    pos_buf.extend(distances.iter().copied().filter(|&d| d > 0.0));
    if pos_buf.is_empty() {
        return (0.0, 0.0);
    }
    exp_buf.resize(pos_buf.len(), 0.0);
    linalg::exp_scaled(pos_buf, -c, exp_buf);
    let mut mass = 0.0_f64;
    let mut slope = 0.0_f64;
    for (&e, &d) in exp_buf.iter().zip(pos_buf.iter()) {
        mass += e;
        slope += e * d;
    }
    (mass, slope)
}

fn eval_residual_and_slope_from_slice(
    distances: &[f64],
    c: f64,
    target_avc: f64,
    floor: f64,
    near_one: bool,
) -> (f64, f64) {
    let chunk_pairs: Vec<(f64, f64)> = if use_parallel() && distances.len() >= 4 * CHUNK_SIZE {
        distances
            .par_chunks(CHUNK_SIZE)
            .map_init(
                || (Vec::new(), Vec::new()),
                |(pos, exp), chunk| eval_positive_pair_chunk(chunk, c, near_one, pos, exp),
            )
            .collect()
    } else {
        let cap = distances.len().min(CHUNK_SIZE);
        let mut pos = Vec::with_capacity(cap);
        let mut exp = Vec::with_capacity(cap);
        distances
            .chunks(CHUNK_SIZE)
            .map(|chunk| eval_positive_pair_chunk(chunk, c, near_one, &mut pos, &mut exp))
            .collect()
    };
    reduce_pair_sums(
        chunk_pairs,
        distances.len() as f64,
        target_avc,
        floor,
        near_one,
    )
}

fn reduce_pair_sums(
    parts: Vec<(f64, f64)>,
    total_pairs: f64,
    target_avc: f64,
    floor: f64,
    near_one: bool,
) -> (f64, f64) {
    let (pos_mass, pos_slope) = parts
        .into_iter()
        .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let residual = if near_one {
        (1.0 - target_avc) + pos_mass / total_pairs
    } else {
        pos_mass / total_pairs - (target_avc - floor)
    };
    (residual, -pos_slope / total_pairs)
}

/// Core 0.6.0 safeguarded scalar root finder inside the exact analytic bracket
/// `[L / d_max, L / d_min]`.
pub(crate) fn solve_decay_analytic(
    target_avc: f64,
    floor: f64,
    min_pos_d: f64,
    max_d: f64,
    distinct_sites: Option<usize>,
    evaluate: impl Fn(f64, bool) -> (f64, f64),
) -> Result<(f64, f64, [f64; 2], usize, CalibrationCriterion), CoreError> {
    if !target_avc.is_finite() || !floor.is_finite() || target_avc <= floor || target_avc >= 1.0 {
        let sites_note = distinct_sites
            .map(|s| format!(" ({s} distinct locations)"))
            .unwrap_or_default();
        return Err(CoreError::calibration("unattainable spatial decay correlation").with_message(
            format!(
                "Target average correlation avc={target_avc} must lie strictly in ({floor:.6}, 1.0){sites_note}."
            ),
        ));
    }
    if !max_d.is_finite() || max_d <= 0.0 || !min_pos_d.is_finite() || min_pos_d <= 0.0 {
        return Err(CoreError::numerical_accuracy(
            "invalid positive distance bounds for decay calibration",
        ));
    }

    let one_minus_f = 1.0 - floor;
    let a = (target_avc - floor) / one_minus_f;
    let near_one = a > 0.5;
    let l_const = if near_one {
        -((target_avc - 1.0) / one_minus_f).ln_1p()
    } else {
        -a.ln()
    };
    if !l_const.is_finite() || l_const <= 0.0 {
        return Err(CoreError::calibration(
            "failed to condition target correlation log bound",
        ));
    }

    let tol_res = 1e-12 * (target_avc - floor).min(1.0 - target_avc).max(1e-15);

    // Closed form when all positive distances are identical.
    if min_pos_d == max_d {
        let c = l_const / max_d;
        if !c.is_finite() || c <= 0.0 {
            return Err(CoreError::calibration(
                "equidistant closed-form decay is non-finite",
            ));
        }
        let (res, _) = evaluate(c, near_one);
        if !res.is_finite() || res.abs() > tol_res {
            return Err(CoreError::calibration(
                "equidistant decay calibration failed residual accuracy check",
            ));
        }
        return Ok((
            c,
            res,
            [c, c],
            0,
            CalibrationCriterion::ClosedFormEquidistant,
        ));
    }

    let mut lo = l_const / max_d;
    let mut hi = l_const / min_pos_d;
    if !lo.is_finite() || !hi.is_finite() || lo <= 0.0 || hi < lo {
        return Err(CoreError::calibration("analytic decay bracket could not be represented").with_message(format!(
            "Analytic bracket [{lo:.6e}, {hi:.6e}] is non-finite or inverted for target avc={target_avc}."
        )));
    }

    let (f_lo, d_lo) = evaluate(lo, near_one);
    if !f_lo.is_finite() {
        return Err(CoreError::calibration(
            "non-finite calibration residual at lower analytic bound",
        ));
    }
    if f_lo.abs() <= tol_res {
        return Ok((
            lo,
            f_lo,
            [lo, hi],
            0,
            CalibrationCriterion::ResidualTolerance,
        ));
    }

    let (f_hi, _) = evaluate(hi, near_one);
    if !f_hi.is_finite() {
        return Err(CoreError::calibration(
            "non-finite calibration residual at upper analytic bound",
        ));
    }
    if f_hi.abs() <= tol_res {
        return Ok((
            hi,
            f_hi,
            [lo, hi],
            0,
            CalibrationCriterion::ResidualTolerance,
        ));
    }

    if f_lo < 0.0 || f_hi > 0.0 {
        return Err(CoreError::calibration("analytic bracket failed to enclose target correlation").with_message(format!(
            "Analytic bracket [{lo:.6e}, {hi:.6e}] has residuals ({f_lo:.3e}, {f_hi:.3e}) for target avc={target_avc}."
        )));
    }

    let newton = |c, residual, slope: f64, lo, hi| {
        if slope < 0.0 && slope.is_finite() {
            let candidate: f64 = c - residual / slope;
            (candidate > lo && candidate < hi && candidate.is_finite()).then_some(candidate)
        } else {
            None
        }
    };
    let mut c = newton(lo, f_lo, d_lo, lo, hi).unwrap_or_else(|| {
        if hi / lo > 4.0 {
            (lo * hi).sqrt()
        } else {
            0.5 * (lo + hi)
        }
    });

    for iter in 1..=MAX_CALIBRATION_ITERS {
        let (f, slope) = evaluate(c, near_one);
        if !f.is_finite() {
            return Err(CoreError::calibration(
                "decay calibration produced a non-finite residual",
            ));
        }
        if f.abs() <= tol_res {
            return Ok((
                c,
                f,
                [lo, hi],
                iter,
                CalibrationCriterion::ResidualTolerance,
            ));
        }
        if f > 0.0 {
            lo = c;
        } else {
            hi = c;
        }
        let width_tol = 1e-12 * c.max(f64::MIN_POSITIVE);
        if (hi - lo) <= width_tol {
            let mid = 0.5 * (lo + hi);
            let (f_mid, _) = evaluate(mid, near_one);
            return Ok((
                mid,
                f_mid,
                [lo, hi],
                iter,
                CalibrationCriterion::BracketWidth,
            ));
        }

        let midpoint = if lo > 0.0 && hi / lo > 4.0 {
            let geom = (lo * hi).sqrt();
            if geom > lo && geom < hi && geom.is_finite() {
                geom
            } else {
                lo + 0.5 * (hi - lo)
            }
        } else {
            lo + 0.5 * (hi - lo)
        };

        let next = newton(c, f, slope, lo, hi).unwrap_or(midpoint);

        if next == c || next <= lo || next >= hi {
            if midpoint == c || midpoint <= lo || midpoint >= hi {
                return Err(CoreError::calibration(
                    "decay calibration stagnated before reaching tolerance",
                ));
            }
            c = midpoint;
        } else {
            c = next;
        }
    }

    Err(CoreError::calibration("spatial decay calibration did not converge within 128 iterations")
        .with_message(format!(
            "Decay calibration for target avc={target_avc} exceeded {MAX_CALIBRATION_ITERS} iterations with bracket [{lo:.6e}, {hi:.6e}]."
        )))
}

/// Solve for exponential decay parameter `c` matching `target_avc` over a pre-extracted
/// slice of pairwise distances (physical or normalized).
pub fn solve_c0_from_avc(distances: &[f64], target_avc: f64) -> Result<f64, CoreError> {
    check_native_process()?;
    if distances.is_empty() {
        return Err(CoreError::invalid_input(
            "at least two locations are required",
        ));
    }
    let mut zeros = 0usize;
    let mut max_d = 0.0_f64;
    let mut min_pos_d = f64::INFINITY;
    for &d in distances {
        if !d.is_finite() || d < 0.0 {
            return Err(CoreError::invalid_input(
                "distances must be finite and nonnegative",
            ));
        }
        if d == 0.0 {
            zeros += 1;
        } else {
            max_d = max_d.max(d);
            min_pos_d = min_pos_d.min(d);
        }
    }
    if max_d == 0.0 {
        return Err(CoreError::calibration(
            "all site pairs are co-located; positive distance required",
        ));
    }
    let floor = zeros as f64 / distances.len() as f64;
    let (c, _, _, _, _) = solve_decay_analytic(
        target_avc,
        floor,
        min_pos_d,
        max_d,
        None,
        |rate, near_one| {
            eval_residual_and_slope_from_slice(distances, rate, target_avc, floor, near_one)
        },
    )?;
    Ok(c)
}

/// Calibrate the decay rate on `UnitDiameterGeometry`, returning both rates and solver diagnostics.
pub(crate) fn calibrate_geometry(
    geom: &UnitDiameterGeometry<'_>,
    target_avc: f64,
) -> Result<DecayCalibration, CoreError> {
    #[cfg(test)]
    CALIBRATE_GEOMETRY_CALLS.with(|c| c.set(c.get() + 1));
    let floor = geom.colocation_fraction;
    let n = geom.n();
    let total_pairs = (n as f64) * ((n - 1) as f64) * 0.5;
    let cache = geom.pair_cache();
    let (c_norm, residual, bracket, iterations, criterion) = solve_decay_analytic(
        target_avc,
        floor,
        geom.d_min_norm,
        1.0,
        Some(geom.distinct_locations()),
        |rate, near_one| {
            if let Some(cache) = cache {
                return eval_residual_and_slope_from_slice(
                    cache, rate, target_avc, floor, near_one,
                );
            }
            let eval_row = |i: usize| {
                let mut mass = 0.0_f64;
                let mut slope = 0.0_f64;
                for j in 0..i {
                    let d = geom.dist_norm(i, j);
                    if d > 0.0 {
                        if near_one {
                            let m1 = (-rate * d).exp_m1();
                            mass += m1;
                            slope += d * (1.0 + m1);
                        } else {
                            let e = (-rate * d).exp();
                            mass += e;
                            slope += d * e;
                        }
                    }
                }
                (mass, slope)
            };
            let sums = if use_parallel() && n >= 64 {
                (1..n).into_par_iter().map(eval_row).collect()
            } else {
                (1..n).map(eval_row).collect()
            };
            reduce_pair_sums(sums, total_pairs, target_avc, floor, near_one)
        },
    )?;
    let c_phys = geom.rate_to_physical(c_norm);
    if !c_phys.is_finite() {
        return Err(CoreError::numerical_accuracy(
            "physical decay rate overflowed after dividing by sample diameter",
        ));
    }
    Ok(DecayCalibration {
        c_norm,
        c_phys,
        diagnostics: DecayCalibrationDiagnostics {
            achieved_avc: target_avc + residual,
            residual,
            bracket_norm: bracket,
            iterations,
            criterion,
        },
    })
}

pub(crate) fn avg_correlation_geometry(geom: &UnitDiameterGeometry<'_>, c_norm: f64) -> f64 {
    if let Some(cache) = geom.pair_cache() {
        return avg_correlation(c_norm, cache);
    }
    let n = geom.n();
    let total_pairs = (n as f64) * ((n - 1) as f64) * 0.5;
    let eval_row = |i: usize| -> f64 {
        (0..i)
            .map(|j| {
                let d = geom.dist_norm(i, j);
                if d == 0.0 {
                    1.0
                } else {
                    (-c_norm * d).exp()
                }
            })
            .sum()
    };
    let row_sums: Vec<f64> = if use_parallel() && n >= 64 {
        (1..n).into_par_iter().map(eval_row).collect()
    } else {
        (1..n).map(eval_row).collect()
    };
    let mass: f64 = row_sums.into_iter().sum();
    mass / total_pairs
}

pub(crate) fn avg_correlation_grid_geometry(
    geom: &UnitDiameterGeometry<'_>,
    rates: &[f64],
) -> Result<Vec<f64>, CoreError> {
    if rates.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(cache) = geom.pair_cache() {
        let average = |&rate| avg_correlation(rate, cache);
        return Ok(if use_parallel() && rates.len() >= 4 {
            rates.par_iter().map(average).collect()
        } else {
            rates.iter().map(average).collect()
        });
    }

    // Stream lower-triangular tiles across the whole rate grid. The fixed row
    // groups and ordered reduction make the result independent of thread count.
    const ROWS_PER_TILE: usize = 64;
    let n = geom.n();
    let n_tiles = (n - 1).div_ceil(ROWS_PER_TILE);
    let mut partials = crate::zeroed(&[n_tiles, rates.len()], "correlation grid tile sums")?;
    let accumulate_tile = |(tile, sums): (usize, &mut [f64])| -> Result<(), CoreError> {
        let mut distances = crate::zeroed(&[CHUNK_SIZE], "correlation grid distances")?;
        let mut exp = crate::zeroed(&[CHUNK_SIZE], "correlation grid exponentials")?;
        let mut accumulate = |distances: &[f64]| {
            let exp = &mut exp[..distances.len()];
            for (&rate, sum) in rates.iter().zip(sums.iter_mut()) {
                linalg::exp_scaled(distances, -rate, exp);
                *sum += exp.iter().sum::<f64>();
            }
        };
        let start = 1 + tile * ROWS_PER_TILE;
        let mut len = 0;
        for i in start..n.min(start + ROWS_PER_TILE) {
            for j in 0..i {
                distances[len] = geom.dist_norm(i, j);
                len += 1;
                if len == CHUNK_SIZE {
                    accumulate(&distances);
                    len = 0;
                }
            }
        }
        if len > 0 {
            accumulate(&distances[..len]);
        }
        Ok(())
    };
    if use_parallel() && n_tiles > 1 {
        partials
            .par_chunks_exact_mut(rates.len())
            .enumerate()
            .try_for_each(accumulate_tile)?;
    } else {
        partials
            .chunks_exact_mut(rates.len())
            .enumerate()
            .try_for_each(accumulate_tile)?;
    }
    let mut averages = crate::zeroed(&[rates.len()], "correlation grid averages")?;
    for sums in partials.chunks_exact(rates.len()) {
        for (average, &sum) in averages.iter_mut().zip(sums) {
            *average += sum;
        }
    }
    let total_pairs = (n as f64) * ((n - 1) as f64) * 0.5;
    for value in &mut averages {
        *value /= total_pairs;
    }
    Ok(averages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ErrorKind, Metric};
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn decay_solver_is_scale_invariant_across_twenty_four_orders_of_magnitude() {
        let base = [1.0, 2.5, 4.0, 7.2, 10.5, 13.0];
        let target = 0.03;
        let c_base = solve_c0_from_avc(&base, target).unwrap();
        assert!((avg_correlation(c_base, &base) - target).abs() < 1e-12);

        for scale in [1e-12, 1e-6, 1e6, 1e12] {
            let scaled: Vec<f64> = base.iter().map(|&d| d * scale).collect();
            let c_scaled = solve_c0_from_avc(&scaled, target).unwrap();
            let rel = (c_scaled * scale - c_base).abs() / c_base;
            assert!(rel < 1e-12, "scale={scale}, rel={rel}");
            assert!((avg_correlation(c_scaled, &scaled) - target).abs() < 1e-12);
        }
    }

    #[test]
    fn equidistant_closed_form_matches_residual_to_machine_precision() {
        let distances = [2.5_f64; 10];
        let c = solve_c0_from_avc(&distances, 0.03).unwrap();
        assert!((c - (-0.03_f64.ln() / 2.5)).abs() < 1e-15);
    }

    #[test]
    fn decay_solver_handles_near_one_targets_and_colocation_floor() {
        // 2 out of 6 pairs are co-located -> floor = 1/3
        let distances = [0.0, 0.0, 1.0, 2.0, 3.0, 4.0];
        let floor = correlation_floor(&distances).unwrap();
        assert!((floor - 1.0 / 3.0).abs() < 1e-15);

        // Near floor (V01 style f + 1e-8) and near 1 (expm1 regime) both succeed
        let c_low = solve_c0_from_avc(&distances, floor + 1e-8).unwrap();
        assert!(c_low.is_finite() && c_low > 0.0);
        let c_hi = solve_c0_from_avc(&distances, 0.4).unwrap();
        assert!((avg_correlation(c_hi, &distances) - 0.4).abs() < 1e-12);
        let c_near1 = solve_c0_from_avc(&distances, 0.99999).unwrap();
        assert!((avg_correlation(c_near1, &distances) - 0.99999).abs() < 1e-12);

        // At or below floor fails cleanly with CalibrationFailed
        for bad in [floor, floor - 0.05, 1.0, 0.0] {
            let err = solve_c0_from_avc(&distances, bad).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::CalibrationFailed);
        }

        // All identical distances fail cleanly
        let identical = [0.0, 0.0, 0.0];
        let err = solve_c0_from_avc(&identical, 0.5).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::CalibrationFailed);
    }

    #[test]
    fn unit_diameter_calibration_supports_geographic_inverse_meters() {
        let coords = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
        let geom =
            UnitDiameterGeometry::new(&coords, 3, 2, Metric::GreatCircleLatLon, true).unwrap();
        let cal = calibrate_geometry(&geom, 0.03).unwrap();
        assert!((cal.c_phys * geom.diameter - cal.c_norm).abs() < 1e-15);
        assert!(cal.diagnostics.residual.abs() <= 1e-12);
    }

    #[test]
    fn randomized_decay_calibration_matches_direct_pair_average() {
        for seed in 0..13 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            // Exercise the cached parallel path once as well as streamed row evaluation.
            let n = if seed < 12 {
                rng.gen_range(64..80)
            } else {
                rng.gen_range(520..530)
            };
            let scale = 2.0_f64.powi(rng.gen_range(-200..200));
            let coords: Vec<_> = (0..n)
                .map(|i| {
                    if i % 7 == 0 {
                        0.0
                    } else {
                        scale * rng.gen_range(0.1..3.0)
                    }
                })
                .collect();
            for cache_pairs in [false, true] {
                let geom = UnitDiameterGeometry::new(&coords, n, 1, Metric::Euclidean, cache_pairs)
                    .unwrap();
                assert_eq!(geom.pair_cache().is_some(), cache_pairs);
                for target in [geom.colocation_fraction + 1e-8, 0.35, 0.99999] {
                    let run = |threads| {
                        crate::threads::run_with_threads(Some(threads), || {
                            calibrate_geometry(&geom, target)
                        })
                        .unwrap()
                        .unwrap()
                    };
                    let cal = run(1);
                    assert_eq!(cal, run(4), "seed {seed}, cached={cache_pairs}");
                    let total = (n * (n - 1) / 2) as f64;
                    let average = (1..n)
                        .flat_map(|i| (0..i).map(move |j| (i, j)))
                        .map(|(i, j)| (-cal.c_phys * (coords[i] - coords[j]).abs()).exp())
                        .sum::<f64>()
                        / total;
                    assert!(
                        (average - target).abs() < 2e-12,
                        "seed {seed}, target {target}"
                    );
                    assert!((cal.diagnostics.achieved_avc - average).abs() < 2e-12);
                }
            }
        }
    }

    #[test]
    fn avg_correlation_geometry_is_thread_count_invariant() {
        let n = 80;
        let coords: Vec<f64> = (0..n)
            .flat_map(|i| [(i as f64 * 0.37).sin(), (i as f64 * 0.73).cos()])
            .collect();
        let geom = UnitDiameterGeometry::new(&coords, n, 2, Metric::Euclidean, false).unwrap();
        let serial =
            crate::threads::run_with_threads(Some(1), || avg_correlation_geometry(&geom, 3.25))
                .unwrap();
        let parallel =
            crate::threads::run_with_threads(Some(4), || avg_correlation_geometry(&geom, 3.25))
                .unwrap();
        assert_eq!(serial.to_bits(), parallel.to_bits());
    }
}
