//! Canonical 0.6.0 result contracts, advisories, and exact decision arithmetic.

macro_rules! labeled_enum {
    ($(#[$meta:meta])* $name:ident { $($variant:ident $(= $value:literal)? => $label:literal),+ $(,)? }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum $name {
            $($variant $(= $value)?),+
        }

        impl $name {
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::$variant => $label),+
                }
            }
        }
    };
}

pub(crate) use labeled_enum;

labeled_enum! {
    /// Physical distance units matching `spec/0.6.0/README.md#52-metrics-and-units`.
    #[repr(u32)]
    DistanceUnits {
        InputUnits = 0 => "input_units",
        Meters = 1 => "meters",
    }
}

labeled_enum! {
    /// Physical decay-rate units corresponding to `DistanceUnits`.
    #[repr(u32)]
    RateUnits {
        InverseInputUnits = 0 => "1/input_units",
        InverseMeters = 1 => "1/m",
    }
}

labeled_enum! {
    /// Calibration status under `spec/0.6.0/numerics.md`.
    #[repr(u32)]
    CalibrationStatus {
        FiniteGrid = 0 => "finite_grid",
        ExactLimitOnly = 1 => "exact_limit_only",
        UninformativeWithinProfile = 2 => "uninformative_within_profile",
        DegenerateVariance = 3 => "degenerate_variance",
        PointNull = 4 => "point_null",
    }
}

labeled_enum! {
    /// Reference-tuning completion status under `spec/0.6.0/spur.md`.
    #[repr(u32)]
    TuningStatus {
        TargetAttained = 0 => "target_attained",
        TargetToleranceNotMet = 1 => "target_tolerance_not_met",
        NoEvaluatedBracket = 2 => "no_evaluated_bracket",
        UninformativeWithinProfile = 3 => "uninformative_within_profile",
    }
}

labeled_enum! {
    /// Half-life search completion status under `spec/0.6.0/half-life-and-transforms.md`.
    #[repr(u32)]
    HalfLifeStatus {
        HeuristicComplete = 0 => "heuristic_complete",
        UninformativeWithinProfile = 1 => "uninformative_within_profile",
        UnattainableRankLevel = 2 => "unattainable_rank_level",
    }
}

labeled_enum! {
    /// Reason why a point experiment or endpoint evaluation was bypassed analytically.
    #[repr(u32)]
    BypassReason {
        None = 0 => "none",
        UninformativeWithinProfile = 1 => "uninformative_within_profile",
        UnattainableRankLevel = 2 => "unattainable_rank_level",
    }
}

labeled_enum! {
    /// Spatial basis construction method.
    #[repr(u32)]
    BasisKind {
        Exact = 0 => "exact",
        Nystrom = 1 => "nystrom",
    }
}

/// Provenance and rank metadata for a retained spatial basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BasisMetadata {
    pub kind: BasisKind,
    pub q_requested: usize,
    pub q_effective: usize,
    pub positive_rank_lower_bound: usize,
    pub total_positive_rank: Option<usize>,
    pub all_positive_directions_used: Option<bool>,
    /// Number of complete retained eigenvalue blocks with more than one direction.
    pub retained_tie_count: usize,
}

/// Reproducibility metadata for Monte Carlo simulation draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawProvenance {
    pub source_is_seeded: bool,
    pub seed: Option<u32>,
    pub b_inference: usize,
    pub b_tuning: Option<usize>,
}

/// Summary of the evaluated single-solve log-rate mesh + `K(infinity)`.
#[derive(Clone, Debug, PartialEq)]
pub struct DecayMeshSummary {
    pub calibration_status: CalibrationStatus,
    pub calibration: Option<crate::calibration::DecayCalibrationDiagnostics>,
    pub target_correlation: f64,
    pub colocation_fraction: f64,
    pub d_min_norm: f64,
    pub diameter: f64,
    pub distance_units: DistanceUnits,
    pub rate_units: RateUnits,
    pub c0_norm: Option<f64>,
    pub c0_phys: Option<f64>,
    pub c_end_norm: Option<f64>,
    pub c_end_phys: Option<f64>,
    pub n_finite_points: usize,
    pub include_exact_limit: bool,
}

macro_rules! labeled_advisories {
    ($($flag:ident = $bit:literal => $label:literal),+ $(,)?) => {
        $(pub const $flag: u32 = 1 << $bit;)+

        /// Return canonical lowercase flag labels in stable order for host bridges.
        pub fn labels(self) -> Vec<&'static str> {
            let table: &[(u32, &str)] = &[$((Self::$flag, $label)),+];
            table
                .iter()
                .filter_map(|&(bit, label)| self.contains(bit).then_some(label))
                .collect()
        }
    };
}

/// Consolidated bitwise advisory flags emitted per operation by `spatial-core`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdvisoryFlags(pub u32);

impl AdvisoryFlags {
    labeled_advisories! {
        FINITE_MESH_CALIBRATION = 0 => "finite_mesh_calibration",
        HEURISTIC_CONFIDENCE_SET = 1 => "heuristic_confidence_set",
        LARGE_Q = 2 => "large_q",
        ALL_POSITIVE_DIRECTIONS = 3 => "all_positive_directions",
        LOW_TUNING_POWER = 4 => "low_tuning_power",
        REFERENCE_POWER_UNATTAINED = 5 => "reference_power_unattained",
        UNINFORMATIVE_WITHIN_PROFILE = 6 => "uninformative_within_profile",
        ENDPOINT_RESOLUTION_LIMIT = 7 => "endpoint_resolution_limit",
        EXACT_LIMIT_ONLY = 8 => "exact_limit_only",
        NYSTROM_APPROXIMATION = 9 => "nystrom_approximation",
        NEAR_FITTED_RANK_CUTOFF = 10 => "near_fitted_rank_cutoff",
        SVP_MULTIPLIERS_UNCONVERGED = 11 => "svp_multipliers_unconverged",
    }

    pub(crate) fn for_basis(meta: &BasisMetadata) -> Self {
        let mut flags = Self::empty();
        if meta.q_effective >= 40 {
            flags.insert(Self::LARGE_Q);
        }
        if meta.all_positive_directions_used == Some(true) {
            flags.insert(Self::ALL_POSITIVE_DIRECTIONS);
        }
        flags
    }

    pub const fn empty() -> Self {
        Self(0)
    }

    pub const fn with(self, flag: u32) -> Self {
        Self(self.0 | flag)
    }

    pub const fn contains(self, flag: u32) -> bool {
        (self.0 & flag) != 0
    }

    pub fn insert(&mut self, flag: u32) {
        self.0 |= flag;
    }
}

/// Checked rational Monte Carlo rejection rule for rational level `alpha_num / alpha_den`:
/// `(exceedances + 1) / (b + 1) <= alpha_num / alpha_den`.
pub fn reject_mc_exact(exceedances: usize, b: usize, alpha_num: u64, alpha_den: u64) -> bool {
    debug_assert!(b >= 1 && alpha_den > 0);
    let lhs = ((exceedances as u128) + 1) * (alpha_den as u128);
    let rhs = (alpha_num as u128) * ((b as u128) + 1);
    lhs <= rhs
}

/// Checked integer rank `k = floor((b + 1) / alpha_den)` for `alpha = 1 / alpha_den`.
/// Returns `None` when `k == 0` (rejection is unattainable at `alpha`).
pub fn spur_rank_cutoff_index(b: usize, alpha_den: usize) -> Option<usize> {
    let rank = b.checked_add(1)?.checked_div(alpha_den)?;
    if rank == 0 {
        None
    } else {
        Some(rank)
    }
}

/// Half-life acceptance rule per `spec/0.6.0/half-life-and-transforms.md#32-finite-simulation-and-acceptance`:
/// Let `K = b - exceedances` (checked); accept iff `(K as f64) / ((b + 1) as f64) < level`.
pub fn accept_halflife_level(exceedances: usize, b: usize, level: f64) -> bool {
    let k = b.saturating_sub(exceedances) as f64;
    let denom = (b as f64) + 1.0;
    (k / denom) < level
}

/// Unattainable half-life level check (`level > B / (B + 1)`).
pub fn halflife_level_unattainable(b: usize, level: f64) -> bool {
    let max_complement = (b as f64) / ((b as f64) + 1.0);
    level > max_complement
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_rational_rejection_handles_boundary_without_float_drift() {
        // B = 19, alpha = 0.05 = 1/20 -> floor((19+1)/20) = 1.
        // exceedances = 0 gives (0+1)/(19+1) = 1/20 <= 1/20 -> reject.
        assert!(reject_mc_exact(0, 19, 1, 20));
        assert!(!reject_mc_exact(1, 19, 1, 20));
        assert_eq!(spur_rank_cutoff_index(19, 20), Some(1));
        assert_eq!(spur_rank_cutoff_index(18, 20), None);

        // B = 99999, alpha = 1/20 -> k = 5000.
        // exceedances = 4999 -> 5000/100000 = 0.05 -> reject; 5000 -> 5001/100000 -> fail to reject.
        assert!(reject_mc_exact(4999, 99_999, 1, 20));
        assert!(!reject_mc_exact(5000, 99_999, 1, 20));
        assert_eq!(spur_rank_cutoff_index(99_999, 20), Some(5000));
        assert_eq!(spur_rank_cutoff_index(99_999, 100), Some(1000));
        assert_eq!(spur_rank_cutoff_index(99_999, 10), Some(10000));
    }

    #[test]
    fn halflife_acceptance_respects_complement_boundary() {
        // B = 19, level = 0.95 -> alpha = 0.05.
        // exceedances = 0 -> p = 1/20 = 0.05 -> NOT > 0.05 -> reject (accept = false).
        // K = 19, K/20 = 0.95 == 0.95 -> (0.95 < 0.95) is false -> reject!
        assert!(!accept_halflife_level(0, 19, 0.95));
        assert!(accept_halflife_level(1, 19, 0.95));
        assert!(!halflife_level_unattainable(19, 0.95));
        assert!(halflife_level_unattainable(19, 0.96));
    }
}
