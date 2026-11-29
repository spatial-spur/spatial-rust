//! Shared 0.6.0 single-solve log-rate covariance mesh for SCPC and SPUR I(0).

use crate::calibration::{avg_correlation_grid_geometry, calibrate_geometry, DecayCalibration};
use crate::contract::{CalibrationStatus, DecayMeshSummary};
use crate::distance::UnitDiameterGeometry;
use crate::CoreError;

pub const MESH_MAX_RATIO: f64 = 1.10;
pub const MESH_END_MULTIPLIER: f64 = 36.0;
pub const MESH_MAX_STEPS: usize = 512;

#[derive(Clone, Debug)]
pub struct DecayMesh {
    pub summary: DecayMeshSummary,
    pub calibration: Option<DecayCalibration>,
    /// Finite normalized decay rates in increasing order `[c0, ..., c_end]` (empty only for exact-limit-only).
    pub rates_norm: Vec<f64>,
    /// Corresponding physical rates `rates_norm / diameter` (`1/m` for geographic, `1/input_units` for Euclidean).
    pub rates_phys: Vec<f64>,
    /// Achieved average pairwise correlation at every evaluated covariance (including `K(infinity)` at end).
    pub achieved_avc: Vec<f64>,
}

impl DecayMesh {
    /// Build the normative §4 single log-rate mesh at `target_rho` plus `K(infinity)`.
    pub(crate) fn build(
        geom: &UnitDiameterGeometry<'_>,
        target_rho: f64,
        compute_achieved_avc: bool,
    ) -> Result<Self, CoreError> {
        let cal = calibrate_geometry(geom, target_rho)?;
        let c0 = cal.c_norm;
        let c_tail = MESH_END_MULTIPLIER / geom.d_min_norm;
        if !c_tail.is_finite() || c_tail <= 0.0 {
            return Err(CoreError::resource_limit("mesh endpoint rate overflowed").with_message(format!(
                "Upper mesh rate 36/d_min overflowed floating-point range (d_min_norm={:.6e}, c0={c0:.6e}).",
                geom.d_min_norm
            )));
        }
        let c_end = c0.max(c_tail);
        if !c_end.is_finite() || !geom.rate_to_physical(c_end).is_finite() {
            return Err(
                CoreError::resource_limit("mesh endpoint rate is non-finite").with_message(
                    format!(
                "Upper mesh rate c_end={c_end:.6e} (d_min_norm={:.6e}) is not representable.",
                geom.d_min_norm
            ),
                ),
            );
        }

        let rates_norm = if c_end <= c0 {
            vec![c0]
        } else {
            let log_c0 = c0.ln();
            let log_end = c_end.ln();
            let log_span = log_end - log_c0;
            if !log_span.is_finite() || log_span <= 0.0 {
                return Err(CoreError::numerical_accuracy(
                    "failed to compute log-domain mesh span",
                ));
            }
            let n_steps_f = (log_span / MESH_MAX_RATIO.ln()).ceil();
            if !n_steps_f.is_finite() || n_steps_f > MESH_MAX_STEPS as f64 {
                return Err(CoreError::resource_limit("decay mesh exceeds 512-step limit").with_message(format!(
                    "Single log-rate mesh from c0={c0:.6e} to c_end={c_end:.6e} (d_min_norm={:.6e}) requires {n_steps_f:.0} steps, exceeding cap {MESH_MAX_STEPS}.",
                    geom.d_min_norm
                )));
            }
            let n_steps = (n_steps_f as usize).max(1);
            let mut rates = Vec::with_capacity(n_steps + 1);
            rates.push(c0);
            for k in 1..n_steps {
                let c = (log_c0 + (k as f64 / n_steps as f64) * log_span).exp();
                if !c.is_finite() || c <= *rates.last().unwrap() {
                    return Err(CoreError::numerical_accuracy(
                        "log-rate mesh lost monotonicity or finite representation",
                    ));
                }
                rates.push(c);
            }
            if c_end <= *rates.last().unwrap() {
                return Err(CoreError::numerical_accuracy(
                    "log-rate mesh upper endpoint coincided with prior grid step",
                ));
            }
            rates.push(c_end);
            rates
        };

        let rates_phys: Vec<f64> = rates_norm
            .iter()
            .map(|&c| {
                let p = geom.rate_to_physical(c);
                if p.is_finite() {
                    Ok(p)
                } else {
                    Err(CoreError::numerical_accuracy(
                        "physical mesh rate exceeded floating-point range",
                    ))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        let achieved_avc = if compute_achieved_avc {
            let mut vals = avg_correlation_grid_geometry(geom, &rates_norm)?;
            vals.push(geom.colocation_fraction);
            vals
        } else {
            Vec::new()
        };

        let summary = DecayMeshSummary {
            calibration_status: CalibrationStatus::FiniteGrid,
            target_correlation: target_rho,
            colocation_fraction: geom.colocation_fraction,
            d_min_norm: geom.d_min_norm,
            diameter: geom.diameter,
            distance_units: geom.metric().distance_units(),
            rate_units: geom.metric().rate_units(),
            c0_norm: Some(c0),
            c0_phys: Some(cal.c_phys),
            c_end_norm: Some(c_end),
            c_end_phys: Some(geom.rate_to_physical(c_end)),
            n_finite_points: rates_norm.len(),
            include_exact_limit: true,
        };

        Ok(Self {
            summary,
            calibration: Some(cal),
            rates_norm,
            rates_phys,
            achieved_avc,
        })
    }

    /// Construct the degenerate exact-limit-only mesh for I(0) when `f == 0.03`.
    pub(crate) fn exact_limit_only(geom: &UnitDiameterGeometry<'_>, target_rho: f64) -> Self {
        let summary = DecayMeshSummary {
            calibration_status: CalibrationStatus::ExactLimitOnly,
            target_correlation: target_rho,
            colocation_fraction: geom.colocation_fraction,
            d_min_norm: geom.d_min_norm,
            diameter: geom.diameter,
            distance_units: geom.metric().distance_units(),
            rate_units: geom.metric().rate_units(),
            c0_norm: None,
            c0_phys: None,
            c_end_norm: None,
            c_end_phys: None,
            n_finite_points: 0,
            include_exact_limit: true,
        };
        Self {
            summary,
            calibration: None,
            rates_norm: Vec::new(),
            rates_phys: Vec::new(),
            achieved_avc: vec![geom.colocation_fraction],
        }
    }

    /// Total evaluated points including the exact `K(infinity)` endpoint.
    pub fn total_points(&self) -> usize {
        self.rates_norm.len() + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ErrorKind, Metric};

    #[test]
    fn mesh_handles_log_domain_overflow_and_512_cap() {
        // Trigger log-domain span near 512 cap vs above 512 cap.
        // Here put 12 sites with pair (0,1) at d_min = 1e-23 and remaining spread across [0.1, 1.0],
        // so c0 ~ 4 while 36/d_min = 3.6e24 -> span ~ 9e23 > 1.10^512 -> exceeds 512 steps!
        let coords = [0.0, 1e-23, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
        let geom = UnitDiameterGeometry::new(&coords, 12, 1, Metric::Euclidean, true).unwrap();
        let err = DecayMesh::build(&geom, 0.03, false)
            .expect_err("d_min = 1e-23 should exceed 512 mesh steps");
        assert_eq!(err.kind(), ErrorKind::ResourceLimit);

        // Moderately close pair (1e-18): 36/1e-18 = 3.6e19, c0 ~ 1.15 -> ratio ~ 3.1e19 < 1.10^512
        let ok_coords = [0.0, 1e-18, 1.0];
        let ok_geom = UnitDiameterGeometry::new(&ok_coords, 3, 1, Metric::Euclidean, true).unwrap();
        let mesh = DecayMesh::build(&ok_geom, 0.03, true).unwrap();
        assert!(mesh.rates_norm.len() <= MESH_MAX_STEPS + 1);
        assert_eq!(mesh.rates_norm[0], mesh.summary.c0_norm.unwrap());
        assert_eq!(
            *mesh.rates_norm.last().unwrap(),
            mesh.summary.c_end_norm.unwrap()
        );
        for w in mesh.rates_norm.windows(2) {
            assert!(w[1] > w[0]);
            assert!(w[1] / w[0] <= 1.1000001);
        }
        assert_eq!(mesh.achieved_avc.len(), mesh.total_points());
    }

    #[test]
    fn mesh_uncached_geographic_correlations_match_pairwise_values() {
        let n = 150;
        let coords: Vec<_> = (0..n).flat_map(|i| [0.0, (i / 2) as f64]).collect();
        let geom =
            UnitDiameterGeometry::new(&coords, n, 2, Metric::GreatCircleLatLon, false).unwrap();
        let build = |nthreads| {
            crate::threads::run_with_threads(Some(nthreads), || DecayMesh::build(&geom, 0.03, true))
                .unwrap()
                .unwrap()
        };
        let serial = build(1);
        assert_eq!(serial.achieved_avc, build(4).achieved_avc);

        let n_pairs = n * (n - 1) / 2;
        for (&rate, &actual) in serial.rates_norm.iter().zip(&serial.achieved_avc) {
            let expected = (1..n)
                .flat_map(|i| (0..i).map(move |j| (i / 2 - j / 2) as f64 / 74.0))
                .map(|d| (-rate * d).exp())
                .sum::<f64>()
                / n_pairs as f64;
            assert!((actual - expected).abs() < 1e-13);
        }
        assert_eq!(
            serial.achieved_avc[serial.rates_norm.len()],
            75.0 / n_pairs as f64
        );
    }
}
