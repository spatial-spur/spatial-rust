//! Shared numerical core for spatial SCPC and SPUR.
//!
//! Matrices at this boundary are contiguous and row-major.

pub mod basis;
pub mod calibration;
pub mod contract;
mod covariance;
pub mod distance;
pub mod linalg;
pub mod mesh;
mod neighbors;
pub mod nystrom;
pub mod preparation;
mod quadrature;
pub mod rng;
mod scpc_op;
pub mod spur_op;
pub mod threads;

pub use contract::{
    AdvisoryFlags, BasisKind, BasisMetadata, BypassReason, CalibrationStatus, DecayMeshSummary,
    DistanceUnits, DrawProvenance, HalfLifeStatus, RateUnits, TuningStatus,
};
pub use distance::Metric;
pub use preparation::{
    run_fitted_scpc, run_model_scpc, ScpcGeometry, ScpcInference, ScpcOptions, ScpcPreparation,
};
pub use rng::{DrawSource, RngStream, RNG_ID};
pub use scpc_op::{Residualize, ScpcOutput};
pub use spur_op::halflife::{
    run_spur_halflife_point, run_spur_halflife_point_in_units, run_spur_halflife_v06,
    HalfLifeBracket, HalfLifeComponent, HalfLifeDraws, HalfLifeEndpointState, HalfLifeTraceEntry,
    HalfLifeTraceStage, PreparedHalfLife, SpurHalfLifePointOutput, SpurHalfLifePointRequest,
    SpurHalfLifeV06Request,
};
pub use spur_op::transform::{run_spur_transform_detailed, SpurTransformOutput};
pub use spur_op::{
    run_spur_halflife, run_spur_i0, run_spur_i0_resid, run_spur_i0_resid_v06, run_spur_i0_v06,
    run_spur_i1, run_spur_i1_resid, run_spur_i1_resid_v06, run_spur_i1_v06, run_spur_pipeline,
    run_spur_pipeline_v06, run_spur_transform, SpurDraws, SpurHalfLifeOutput, SpurHalfLifeRequest,
    SpurI0Output, SpurI1Output, SpurPipelineOutput, SpurPipelineRequest, SpurPipelineV06Request,
    SpurTestRequest, SpurTransformKind, SpurTransformRequest, SpurV06Request,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const SPEC_VERSION: &str = "0.6.0";
pub const PROFILE_ID: &str = "spatial-spur-finite-mesh-0.6.0";
pub const SCPC_API_VERSION: usize = 8;
pub const SPUR_API_VERSION: usize = 6;
pub const EARTH_RADIUS_M: f64 = 6_371_008.8;
pub const EARTH_CIRCUMFERENCE_M: f64 = 2.0 * std::f64::consts::PI * EARTH_RADIUS_M;

/// Returns the active linear algebra provider compiled into `spatial-core`.
pub const fn linalg_provider() -> &'static str {
    #[cfg(all(target_vendor = "apple", not(feature = "portable")))]
    {
        "accelerate"
    }
    #[cfg(any(not(target_vendor = "apple"), feature = "portable"))]
    {
        "faer"
    }
}

use std::fmt;

/// Categorized error kind so host adapters can distinguish recoverable states
/// (e.g. tied eigenspaces, degenerate variance, calibration failure) from bugs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    InvalidInput,
    UnsupportedCase,
    TiedEigenspace,
    CalibrationFailed,
    DegenerateVariance,
    ResourceLimit,
    NumericalAccuracy,
    InternalFailure,
}

/// A numerical input or calculation error, translated by each host adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreError {
    pub kind: ErrorKind,
    pub message: std::borrow::Cow<'static, str>,
}

impl CoreError {
    pub const fn new(kind: ErrorKind, message: &'static str) -> Self {
        Self {
            kind,
            message: std::borrow::Cow::Borrowed(message),
        }
    }

    pub const fn invalid_input(message: &'static str) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }

    pub const fn unsupported(message: &'static str) -> Self {
        Self::new(ErrorKind::UnsupportedCase, message)
    }

    pub const fn tied(message: &'static str) -> Self {
        Self::new(ErrorKind::TiedEigenspace, message)
    }

    pub const fn calibration(message: &'static str) -> Self {
        Self::new(ErrorKind::CalibrationFailed, message)
    }

    pub const fn degenerate(message: &'static str) -> Self {
        Self::new(ErrorKind::DegenerateVariance, message)
    }

    pub const fn resource_limit(message: &'static str) -> Self {
        Self::new(ErrorKind::ResourceLimit, message)
    }

    pub const fn numerical_accuracy(message: &'static str) -> Self {
        Self::new(ErrorKind::NumericalAccuracy, message)
    }

    pub const fn internal(message: &'static str) -> Self {
        Self::new(ErrorKind::InternalFailure, message)
    }

    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    pub fn with_message(mut self, message: String) -> Self {
        self.message = message.into();
        self
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(f)
    }
}

impl std::error::Error for CoreError {}

pub(crate) fn checked_len(dimensions: &[usize]) -> Result<usize, CoreError> {
    dimensions
        .iter()
        .try_fold(1usize, |size, dimension| size.checked_mul(*dimension))
        .filter(|&size| size <= isize::MAX as usize / size_of::<f64>())
        .ok_or(CoreError::invalid_input("matrix dimensions are too large"))
}

pub(crate) fn zeroed(dimensions: &[usize], name: &str) -> Result<Vec<f64>, CoreError> {
    let count = checked_len(dimensions)?;
    let mut output = Vec::new();
    output.try_reserve_exact(count).map_err(|_| {
        CoreError::resource_limit("matrix allocation failed")
            .with_message(format!("Unable to allocate {name} ({count} doubles)."))
    })?;
    output.resize(count, 0.0);
    Ok(output)
}
