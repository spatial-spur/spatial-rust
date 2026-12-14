//! Shared numerical core for spatial SCPC and SPUR.
//!
//! Matrices at this boundary are contiguous and row-major.

pub mod basis;
pub mod calibration;
pub mod contract;
mod covariance;
pub mod distance;
mod linalg;
mod mesh;
mod neighbors;
mod nystrom;
pub mod preparation;
pub mod rng;
mod scpc_op;
pub mod spur_op;
pub mod svp_op;
pub mod threads;

pub use contract::{
    AdvisoryFlags, BasisKind, BasisMetadata, BypassReason, CalibrationStatus, DecayMeshSummary,
    DistanceUnits, DrawProvenance, HalfLifeStatus, RateUnits, TuningStatus,
};
pub use distance::Metric;
pub use preparation::{
    run_fitted_scpc, ScpcGeometry, ScpcInference, ScpcOptions, ScpcPreparation, WeightBenchmark,
    WlsInputs,
};
pub use rng::{RngStream, RNG_ID};
pub use scpc_op::{Residualize, ScpcOutput};
pub use spur_op::halflife::{
    run_spur_halflife, run_spur_halflife_point, run_spur_halflife_point_in_units, HalfLifeBracket,
    HalfLifeComponent, HalfLifeDraws, HalfLifeEndpointState, HalfLifeTraceEntry,
    HalfLifeTraceStage, PreparedHalfLife, SpurHalfLifeOutput, SpurHalfLifePointOutput,
    SpurHalfLifePointRequest, SpurHalfLifeRequest,
};
pub use spur_op::transform::{run_spur_transform_detailed, SpurTransformOutput};
pub use spur_op::{
    run_spur_i0, run_spur_i0_resid, run_spur_i1, run_spur_i1_resid, run_spur_pipeline,
    run_spur_transform, SpurDraws, SpurI0Output, SpurI1Output, SpurPipelineOutput,
    SpurPipelineRequest, SpurRequest, SpurTransformKind, SpurTransformRequest,
};
pub use svp_op::{
    run_svp_scale, run_svp_test, SvpGeometry, SvpScaleOutput, SvpScaleRequest, SvpTestOutput,
    SvpTestRequest,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const SPEC_VERSION: &str = "0.9.0";
pub const PROFILE_ID: &str = "spatial-spur-finite-mesh-0.9.0";
pub const SCPC_API_VERSION: usize = 10;
pub const SPUR_API_VERSION: usize = 7;
pub const SVP_API_VERSION: usize = 1;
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

macro_rules! error_kinds {
    ($(#[$meta:meta])* $($kind:ident => $constructor:ident, $label:literal);+ $(;)?) => {
        crate::contract::labeled_enum! {
            $(#[$meta])*
            ErrorKind { $($kind => $label),+ }
        }

        impl CoreError {
            $(pub const fn $constructor(message: &'static str) -> Self {
                Self::new(ErrorKind::$kind, message)
            })+
        }
    };
}

error_kinds! {
    /// Categorized error kind so host adapters can distinguish recoverable states
    /// (e.g. tied eigenspaces, degenerate variance, calibration failure) from bugs.
    InvalidInput => invalid_input, "invalid input";
    UnsupportedCase => unsupported, "unsupported case";
    TiedEigenspace => tied, "tied eigenspace";
    CalibrationFailed => calibration, "calibration failed";
    DegenerateVariance => degenerate, "degenerate variance";
    ResourceLimit => resource_limit, "resource limit";
    NumericalAccuracy => numerical_accuracy, "numerical accuracy";
    InternalFailure => internal, "internal failure";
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
