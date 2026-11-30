//! Canonical 0.6.0 result contracts, advisories, and exact decision arithmetic.

/// Physical distance units matching `spec/0.6.0/README.md#52-metrics-and-units`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DistanceUnits {
    InputUnits = 0,
    Meters = 1,
}

impl DistanceUnits {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InputUnits => "input_units",
            Self::Meters => "meters",
        }
    }
}

/// Physical decay-rate units corresponding to `DistanceUnits`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum RateUnits {
    InverseInputUnits = 0,
    InverseMeters = 1,
}

impl RateUnits {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InverseInputUnits => "1/input_units",
            Self::InverseMeters => "1/m",
        }
    }
}

/// Calibration status under `spec/0.6.0/numerics.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum CalibrationStatus {
    FiniteGrid = 0,
    ExactLimitOnly = 1,
    UninformativeWithinProfile = 2,
    DegenerateVariance = 3,
    PointNull = 4,
}

impl CalibrationStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FiniteGrid => "finite_grid",
            Self::ExactLimitOnly => "exact_limit_only",
            Self::UninformativeWithinProfile => "uninformative_within_profile",
            Self::DegenerateVariance => "degenerate_variance",
            Self::PointNull => "point_null",
        }
    }
}

/// Reference-tuning completion status under `spec/0.6.0/spur.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum TuningStatus {
    TargetAttained = 0,
    TargetToleranceNotMet = 1,
    NoEvaluatedBracket = 2,
    UninformativeWithinProfile = 3,
}

impl TuningStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TargetAttained => "target_attained",
            Self::TargetToleranceNotMet => "target_tolerance_not_met",
            Self::NoEvaluatedBracket => "no_evaluated_bracket",
            Self::UninformativeWithinProfile => "uninformative_within_profile",
        }
    }
}

/// Half-life search completion status under `spec/0.6.0/half-life-and-transforms.md`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HalfLifeStatus {
    HeuristicComplete = 0,
    UninformativeWithinProfile = 1,
    UnattainableRankLevel = 2,
}

impl HalfLifeStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HeuristicComplete => "heuristic_complete",
            Self::UninformativeWithinProfile => "uninformative_within_profile",
            Self::UnattainableRankLevel => "unattainable_rank_level",
        }
    }
}

/// Reason why a point experiment or endpoint evaluation was bypassed analytically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BypassReason {
    None = 0,
    UninformativeWithinProfile = 1,
    UnattainableRankLevel = 2,
}

impl BypassReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::UninformativeWithinProfile => "uninformative_within_profile",
            Self::UnattainableRankLevel => "unattainable_rank_level",
        }
    }
}

/// Spatial basis construction method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BasisKind {
    Exact = 0,
    Nystrom = 1,
}

impl BasisKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Nystrom => "nystrom",
        }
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

/// Consolidated bitwise advisory flags emitted per operation by `spatial-core`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdvisoryFlags(pub u32);

impl AdvisoryFlags {
    pub const FINITE_MESH_CALIBRATION: u32 = 1 << 0;
    pub const HEURISTIC_CONFIDENCE_SET: u32 = 1 << 1;
    pub const LARGE_Q: u32 = 1 << 2;
    pub const ALL_POSITIVE_DIRECTIONS: u32 = 1 << 3;
    pub const LOW_TUNING_POWER: u32 = 1 << 4;
    pub const REFERENCE_POWER_UNATTAINED: u32 = 1 << 5;
    pub const UNINFORMATIVE_WITHIN_PROFILE: u32 = 1 << 6;
    pub const ENDPOINT_RESOLUTION_LIMIT: u32 = 1 << 7;
    pub const EXACT_LIMIT_ONLY: u32 = 1 << 8;
    pub const NYSTROM_APPROXIMATION: u32 = 1 << 9;
    pub const NEAR_FITTED_RANK_CUTOFF: u32 = 1 << 10;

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

    /// Return canonical lowercase flag labels in stable order for host bridges.
    pub fn labels(self) -> Vec<&'static str> {
        let table: &[(u32, &str)] = &[
            (Self::FINITE_MESH_CALIBRATION, "finite_mesh_calibration"),
            (Self::HEURISTIC_CONFIDENCE_SET, "heuristic_confidence_set"),
            (Self::LARGE_Q, "large_q"),
            (Self::ALL_POSITIVE_DIRECTIONS, "all_positive_directions"),
            (Self::LOW_TUNING_POWER, "low_tuning_power"),
            (
                Self::REFERENCE_POWER_UNATTAINED,
                "reference_power_unattained",
            ),
            (
                Self::UNINFORMATIVE_WITHIN_PROFILE,
                "uninformative_within_profile",
            ),
            (Self::ENDPOINT_RESOLUTION_LIMIT, "endpoint_resolution_limit"),
            (Self::EXACT_LIMIT_ONLY, "exact_limit_only"),
            (Self::NYSTROM_APPROXIMATION, "nystrom_approximation"),
            (Self::NEAR_FITTED_RANK_CUTOFF, "near_fitted_rank_cutoff"),
        ];
        table
            .iter()
            .filter_map(|&(bit, label)| self.contains(bit).then_some(label))
            .collect()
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
