// PyO3 0.22's exception/pyfunction macros trigger `unexpected_cfgs` (`gil-refs`) and
// `useless_conversion` (`PyErr -> PyErr`) on newer Rust clippy versions.
#![allow(clippy::useless_conversion)]

use numpy::ndarray::{Array1, Array2, Dimension};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyModule, PyTuple};
use spatial_core::rng::{OwnedHalfLifeDraws, OwnedSpurDraws};
use spatial_core::spur_op::halflife::OwnedSpurHalfLifeRequest;
use spatial_core::{
    BasisMetadata, CoreError, DecayMeshSummary, DistanceUnits, DrawProvenance, ErrorKind,
    HalfLifeEndpointState, Metric, ScpcOutput, SpurHalfLifeOutput, SpurHalfLifePointOutput,
    SpurI0Output, SpurI1Output, SpurPipelineRequest, SpurRequest, SpurTransformKind,
    SpurTransformRequest, SvpGeometry, SvpScaleRequest, SvpTestRequest,
};

// PyO3 0.22's exception macro checks its own `gil-refs` feature in the caller.
#[allow(unexpected_cfgs)]
mod exceptions {
    use pyo3::exceptions::PyValueError;
    pyo3::create_exception!(spatial_spur._native, TiedEigenspaceError, PyValueError);
}
use exceptions::TiedEigenspaceError;

fn map_core_err(err: CoreError) -> PyErr {
    match err.kind() {
        ErrorKind::InvalidInput
        | ErrorKind::CalibrationFailed
        | ErrorKind::DegenerateVariance
        | ErrorKind::NumericalAccuracy => PyValueError::new_err(err.to_string()),
        ErrorKind::UnsupportedCase => PyNotImplementedError::new_err(err.to_string()),
        ErrorKind::TiedEigenspace => TiedEigenspaceError::new_err(err.to_string()),
        ErrorKind::InternalFailure | ErrorKind::ResourceLimit => {
            PyRuntimeError::new_err(err.to_string())
        }
    }
}

fn check_rows(actual: usize, expected: usize, subject: &str) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "{subject} {actual} does not match coords rows {expected}"
        )));
    }
    Ok(())
}

struct NumpyInput<'py> {
    numpy: Bound<'py, PyModule>,
    require: Bound<'py, PyAny>,
    float_dtype: Bound<'py, PyAny>,
    requirements: Bound<'py, PyTuple>,
}

impl<'py> NumpyInput<'py> {
    fn new(py: Python<'py>) -> PyResult<Self> {
        let numpy = py.import_bound("numpy")?;
        Ok(Self {
            require: numpy.getattr("require")?,
            float_dtype: numpy.getattr("float64")?,
            requirements: PyTuple::new_bound(py, ["C", "A"]),
            numpy,
        })
    }

    fn array<D: Dimension>(
        &self,
        value: &Bound<'py, PyAny>,
        name: &str,
    ) -> PyResult<PyReadonlyArray<'py, f64, D>> {
        if value.is_none() {
            return Err(PyTypeError::new_err(format!("{name} must not be None")));
        }
        self.require
            .call1((value, &self.float_dtype, &self.requirements))?
            .extract()
    }

    fn vector(&self, value: &Bound<'py, PyAny>, name: &str) -> PyResult<Vec<f64>> {
        let arr: PyReadonlyArray1<'py, f64> = self.array(value, name)?;
        copy_finite_f64(&arr, name)
    }

    fn matrix(&self, value: &Bound<'py, PyAny>, name: &str) -> PyResult<(Vec<f64>, usize, usize)> {
        let arr: PyReadonlyArray2<'py, f64> = self.array(value, name)?;
        let shape = arr.shape();
        Ok((copy_finite_f64(&arr, name)?, shape[0], shape[1]))
    }

    fn responses(
        &self,
        value: &Bound<'py, PyAny>,
        expected_n: usize,
        name: &str,
    ) -> PyResult<(Vec<f64>, usize, bool)> {
        let arr: PyReadonlyArrayDyn<'py, f64> = self.array(value, name)?;
        let (cols, was_vector) = match *arr.shape() {
            [n] if n == expected_n => (1, true),
            [n] => {
                return Err(PyValueError::new_err(format!(
                    "{name} length {n} does not match expected {expected_n}"
                )))
            }
            [rows, cols] if rows == expected_n => (cols, false),
            [rows, cols] => {
                return Err(PyValueError::new_err(format!(
                    "{name} shape ({rows}, {cols}) does not match expected rows {expected_n}"
                )))
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "{name} must be a 1D or 2D float array"
                )))
            }
        };
        Ok((copy_finite_f64(&arr, name)?, cols, was_vector))
    }

    fn coords(
        &self,
        coords: &Bound<'py, PyAny>,
        latlong: bool,
    ) -> PyResult<(Vec<f64>, usize, usize, Metric)> {
        let (coords_vec, n, d) = self.matrix(coords, "coords")?;
        if n < 2 || d == 0 {
            return Err(PyValueError::new_err(
                "coords must have at least 2 rows and 1 column",
            ));
        }
        if latlong && d != 2 {
            return Err(PyValueError::new_err(
                "geodesic coordinates require exactly 2 columns (lon, lat)",
            ));
        }
        let metric = if latlong {
            Metric::GreatCircleLonLat
        } else {
            Metric::Euclidean
        };
        Ok((coords_vec, n, d, metric))
    }

    fn indices(
        &self,
        obj: &Bound<'py, PyAny>,
        upper_bound: usize,
        name: &str,
        bound_label: &str,
    ) -> PyResult<Vec<usize>> {
        if obj.is_none() {
            return Err(PyTypeError::new_err(format!("{name} must not be None")));
        }
        let raw_arr = self.numpy.getattr("asarray")?.call1((obj,))?;
        let dtype = raw_arr.getattr("dtype")?;
        let kind: String = dtype.getattr("kind")?.extract()?;
        if kind != "i" && kind != "u" {
            return Err(PyTypeError::new_err(format!(
                "{name} must have an integer dtype (int/uint)"
            )));
        }
        let dtype = self.numpy.getattr("int64")?;
        let arr: PyReadonlyArray1<'py, i64> = self
            .require
            .call1((raw_arr, dtype, &self.requirements))?
            .extract()?;
        let slice = contiguous_slice(&arr, name)?;
        let mut out = Vec::with_capacity(slice.len());
        for &val in slice {
            if val < 0 || (val as usize) >= upper_bound {
                return Err(PyValueError::new_err(format!(
                    "{name} entry {val} out of bounds for {upper_bound} {bound_label}"
                )));
            }
            out.push(val as usize);
        }
        Ok(out)
    }
}

fn contiguous_slice<'a, T: Element, D: Dimension>(
    arr: &'a PyReadonlyArray<'_, T, D>,
    name: &str,
) -> PyResult<&'a [T]> {
    if arr.is_empty() {
        return Ok(&[]);
    }
    if !arr.is_c_contiguous() || !arr.data().is_aligned() {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and C-contiguous"
        )));
    }
    arr.as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))
}

fn copy_finite_f64<D: Dimension>(
    arr: &PyReadonlyArray<'_, f64, D>,
    name: &str,
) -> PyResult<Vec<f64>> {
    let data = contiguous_slice(arr, name)?;
    if data.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name} must contain only finite values"
        )));
    }
    Ok(data.to_vec())
}

fn vec_to_pyarray1<'py, T: Element>(py: Python<'py>, data: Vec<T>) -> Bound<'py, PyArray1<T>> {
    Array1::from_vec(data).into_pyarray_bound(py)
}

fn vec_to_pyarray2<'py, T: Element>(
    py: Python<'py>,
    data: Vec<T>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let array = Array2::from_shape_vec((rows, cols), data)
        .map_err(|err| PyValueError::new_err(format!("invalid output shape: {err}")))?;
    Ok(array.into_pyarray_bound(py))
}

fn usize_vec_to_i64(values: &[usize]) -> PyResult<Vec<i64>> {
    values
        .iter()
        .map(|&v| i64::try_from(v).map_err(|_| PyValueError::new_err("index exceeds i64 range")))
        .collect()
}

macro_rules! py_dict_set {
    ($d:expr; $($k:expr => $v:expr),* $(,)?) => {{
        $( $d.set_item($k, $v)?; )*
    }};
}

macro_rules! py_dict {
    ($py:expr; $($k:expr => $v:expr),* $(,)?) => {{
        let d = PyDict::new_bound($py);
        py_dict_set!(d; $($k => $v),*);
        Ok::<Bound<'_, PyDict>, PyErr>(d)
    }};
}

fn basis_metadata_dict<'py>(py: Python<'py>, meta: &BasisMetadata) -> PyResult<Bound<'py, PyDict>> {
    py_dict!(py;
        "kind" => meta.kind.as_str(),
        "q_requested" => meta.q_requested,
        "q_effective" => meta.q_effective,
        "positive_rank_lower_bound" => meta.positive_rank_lower_bound,
        "total_positive_rank" => meta.total_positive_rank,
        "all_positive_directions_used" => meta.all_positive_directions_used,
        "retained_tie_count" => meta.retained_tie_count,
    )
}

fn draw_provenance_dict<'py>(
    py: Python<'py>,
    prov: &DrawProvenance,
) -> PyResult<Bound<'py, PyDict>> {
    py_dict!(py;
        "source_is_seeded" => prov.source_is_seeded,
        "seed" => prov.seed,
        "b_inference" => prov.b_inference,
        "b_tuning" => prov.b_tuning,
        "rng_id" => prov.source_is_seeded.then_some(spatial_core::RNG_ID),
    )
}

fn mesh_summary_dict<'py>(py: Python<'py>, s: &DecayMeshSummary) -> PyResult<Bound<'py, PyDict>> {
    let calibration = s
        .calibration
        .map(|cal| {
            py_dict!(py;
                "achieved_avc" => cal.achieved_avc,
                "residual" => cal.residual,
                "bracket_norm" => cal.bracket_norm.to_vec(),
                "iterations" => cal.iterations,
                "criterion" => cal.criterion.as_str(),
            )
        })
        .transpose()?;
    py_dict!(py;
        "calibration_status" => s.calibration_status.as_str(),
        "calibration" => calibration,
        "target_correlation" => s.target_correlation,
        "colocation_fraction" => s.colocation_fraction,
        "d_min_norm" => s.d_min_norm,
        "diameter" => s.diameter,
        "distance_units" => s.distance_units.as_str(),
        "rate_units" => s.rate_units.as_str(),
        "c0_norm" => s.c0_norm,
        "c0_phys" => s.c0_phys,
        "c_end_norm" => s.c_end_norm,
        "c_end_phys" => s.c_end_phys,
        "n_finite_points" => s.n_finite_points,
        "include_exact_limit" => s.include_exact_limit,
    )
}

fn endpoint_state_dict<'py>(
    py: Python<'py>,
    ep: &HalfLifeEndpointState,
) -> PyResult<Bound<'py, PyDict>> {
    py_dict!(py;
        "evaluated" => ep.evaluated,
        "bypass_reason" => ep.bypass_reason.as_str(),
        "has_count" => ep.has_count,
        "exceedance_count" => ep.exceedance_count,
        "b_draws" => ep.b_draws,
        "pvalue" => ep.pvalue,
        "accepted" => ep.accepted,
        "bound_is_extreme" => ep.bound_is_extreme,
        "inf_from_overflow" => ep.inf_from_overflow,
        "endpoint_closed" => ep.endpoint_closed,
    )
}

#[cfg(unix)]
static NATIVE_PID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(unix)]
fn fork_error() -> PyErr {
    PyRuntimeError::new_err(
        "Spatial Rust was used before this process forked. Use the multiprocessing 'spawn' or 'forkserver' start method for native calls.",
    )
}

fn check_not_forked() -> PyResult<()> {
    #[cfg(unix)]
    {
        use std::sync::atomic::Ordering;
        let parent = NATIVE_PID.load(Ordering::Acquire);
        if parent != 0 && parent != std::process::id() {
            return Err(fork_error());
        }
    }
    Ok(())
}

fn mark_native_used() -> PyResult<()> {
    #[cfg(unix)]
    {
        use std::sync::atomic::Ordering;
        let pid = std::process::id();
        if let Err(parent) =
            NATIVE_PID.compare_exchange(0, pid, Ordering::AcqRel, Ordering::Acquire)
        {
            if parent != pid {
                return Err(fork_error());
            }
        }
    }
    Ok(())
}

fn allow_threads_checked<T, F>(py: Python<'_>, f: F) -> PyResult<T>
where
    F: Ungil + FnOnce() -> T,
    T: Ungil,
{
    mark_native_used()?;
    Ok(py.allow_threads(f))
}

fn extract_integer<'py, T: FromPyObject<'py>>(value: &Bound<'py, PyAny>) -> PyResult<T> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("expected an integer, received bool"));
    }
    value.extract()
}

fn extract_f64<'py>(value: &Bound<'py, PyAny>) -> PyResult<f64> {
    if value.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("expected a float, received bool"));
    }
    value.extract()
}

fn parse_nthreads(nthreads: Option<Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    check_not_forked()?;
    let Some(obj) = nthreads else {
        return Ok(None);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "nthreads must be an integer >= 1 or None",
        ));
    }
    let val: i64 = obj.extract()?;
    if val < 1 {
        return Err(PyValueError::new_err("nthreads must be >= 1"));
    }
    let count =
        Some(usize::try_from(val).map_err(|_| PyValueError::new_err("nthreads is too large"))?);
    spatial_core::threads::validate_nthreads(count).map_err(map_core_err)?;
    Ok(count)
}

fn build_scpc_result_dict<'py>(
    py: Python<'py>,
    o: ScpcOutput,
    n: usize,
    k_use: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let scpccvs = match o.scpccvs {
        Some(cvs) => vec_to_pyarray2(py, cvs, k_use, 4)?.into_any(),
        None => py.None().into_bound(py),
    };
    py_dict!(py;
        "scpcstats" => vec_to_pyarray2(py, o.scpcstats, k_use, 6)?,
        "scpccvs" => scpccvs,
        "wfin" => vec_to_pyarray2(py, o.wfin, n, o.q + 1)?,
        "critical_95" => vec_to_pyarray1(py, o.critical_95),
        "distance_scale" => o.distance_scale,
        "c0" => o.c0,
        "cmax" => o.cmax,
        "c_end" => o.cmax,
        "cv" => o.cvfin,
        "q" => o.q,
        "tied" => o.tied,
        "diameter" => o.diameter,
        "c0_norm" => o.c0_norm,
        "c_end_norm" => o.c_end_norm,
        "colocation_fraction" => o.colocation_fraction,
        "d_min_norm" => o.d_min_norm,
        "distance_units" => o.distance_units.as_str(),
        "rate_units" => o.rate_units.as_str(),
        "mesh_rates_norm" => vec_to_pyarray1(py, o.mesh_rates_norm),
        "mesh_rates_phys" => vec_to_pyarray1(py, o.mesh_rates_phys),
        "calibration_status" => o.calibration_status.as_str(),
        "basis_metadata" => basis_metadata_dict(py, &o.basis_metadata)?,
        "mesh_summary" => mesh_summary_dict(py, &o.mesh_summary)?,
        "advisory_flags" => o.advisory_flags.0,
        "advisories" => o.advisory_flags.labels(),
        "reject_95" => o.reject_95,
        "cv_loc_bracket" => o.cv_loc_bracket.to_vec(),
        "worst_mesh_index_loc" => o.worst_mesh_index_loc,
        "worst_mesh_index_coef" => o.worst_mesh_index_coef,
    )
}

/// Share the fitted OLS/2SLS preparation between SCPC and the two SVP calls.
#[pyfunction]
#[pyo3(signature = (design, residuals, coefficients, instruments=None, outcome_scale=0., max_fe_error=0.))]
fn fitted_regression<'py>(
    py: Python<'py>,
    design: &Bound<'py, PyAny>,
    residuals: &Bound<'py, PyAny>,
    coefficients: &Bound<'py, PyAny>,
    instruments: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = "extract_f64")] outcome_scale: f64,
    #[pyo3(from_py_with = "extract_f64")] max_fe_error: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let input = NumpyInput::new(py)?;
    let (x, n, p) = input.matrix(design, "design")?;
    let e = input.vector(residuals, "residuals")?;
    let b = input.vector(coefficients, "coefficients")?;
    let z = instruments
        .as_ref()
        .map(|a| input.matrix(a, "instruments"))
        .transpose()?;
    if e.len() != n || b.len() != p || z.as_ref().is_some_and(|a| a.1 != n) {
        return Err(PyValueError::new_err(
            "inconsistent fitted matrix dimensions",
        ));
    }
    let fit = allow_threads_checked(py, || {
        spatial_core::preparation::fitted_regression(
            &x,
            &e,
            &b,
            z.as_ref().map(|(data, _, width)| (data.as_slice(), *width)),
            outcome_scale,
            max_fe_error,
        )
    })?
    .map_err(map_core_err)?;
    py_dict!(py;
        "scores" => vec_to_pyarray2(py, fit.scores, n, p)?,
        "bread" => vec_to_pyarray2(py, fit.bread, p, p)?,
        "bread_scales" => vec_to_pyarray1(py, fit.bread_scales),
        "direction_sq_sums" => vec_to_pyarray1(py, fit.direction_sq_sums),
    )
}

/// Run SCPC on fitted-model inputs.
#[pyfunction]
#[pyo3(signature = (coords, coef, bread, scores, avc, *, inference, method,
    design=None, instruments=None, direction_design=None, bread_scales=None, weights=None,
    residuals=None, full_coef=None, weight_benchmark="both", cluster_id=None, fe_id=None,
    residualizer=None, latlong=false, cvs=false, nthreads=None, seed=None,
    landmarks=1000, samples=20, cv_tolerance=0.001))]
#[allow(clippy::too_many_arguments)]
fn run_model_scpc<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    coef: &Bound<'py, PyAny>,
    bread: Option<Bound<'py, PyAny>>,
    scores: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = "extract_f64")] avc: f64,
    inference: &str,
    method: &str,
    design: Option<Bound<'py, PyAny>>,
    instruments: Option<Bound<'py, PyAny>>,
    direction_design: Option<Bound<'py, PyAny>>,
    bread_scales: Option<Bound<'py, PyAny>>,
    weights: Option<Bound<'py, PyAny>>,
    residuals: Option<Bound<'py, PyAny>>,
    full_coef: Option<Bound<'py, PyAny>>,
    weight_benchmark: &str,
    cluster_id: Option<Bound<'py, PyAny>>,
    fe_id: Option<Bound<'py, PyAny>>,
    residualizer: Option<PyObject>,
    latlong: bool,
    cvs: bool,
    nthreads: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
    #[pyo3(from_py_with = "extract_integer")] landmarks: usize,
    #[pyo3(from_py_with = "extract_integer")] samples: usize,
    #[pyo3(from_py_with = "extract_f64")] cv_tolerance: f64,
) -> PyResult<Bound<'py, PyDict>> {
    use spatial_core::{
        run_fitted_scpc, ScpcGeometry, ScpcInference, ScpcOptions, ScpcPreparation,
        WeightBenchmark, WlsInputs,
    };
    let benchmark = WeightBenchmark::parse(weight_benchmark).ok_or_else(|| {
        PyValueError::new_err("weight_benchmark must be 'both', 'raw', or 'precision'")
    })?;
    let inference = match inference {
        "conditional_ols" => ScpcInference::ConditionalOls,
        "conditional_wls" => ScpcInference::ConditionalWls(benchmark),
        "conditional_2sls" => ScpcInference::ConditionalTwoStageLeastSquares,
        "unconditional" => ScpcInference::Unconditional,
        _ => return Err(PyValueError::new_err("unknown SCPC inference procedure")),
    };
    let geometry = match (method, seed) {
        ("exact", None) => ScpcGeometry::Exact,
        ("nystrom", Some(seed)) => ScpcGeometry::Nystrom {
            seed,
            landmarks,
            samples,
        },
        _ => {
            return Err(PyValueError::new_err(
                "exact SCPC takes no seed; Nyström SCPC requires a seed",
            ))
        }
    };

    let nthreads = parse_nthreads(nthreads)?;
    if !avc.is_finite() || avc <= 0.0 || avc >= 1.0 {
        return Err(PyValueError::new_err("avc must lie strictly in (0, 1)"));
    }
    if !cv_tolerance.is_finite() || cv_tolerance <= 0.0 {
        return Err(PyValueError::new_err(
            "cv_tolerance must be finite and strictly positive",
        ));
    }
    let input = NumpyInput::new(py)?;
    let (coords, n_sites, d, metric) = input.coords(coords, latlong)?;
    let coefficients = input.vector(coef, "coef")?;
    let bread_scales = bread_scales
        .as_ref()
        .map(|x| input.vector(x, "bread_scales"))
        .transpose()?
        .unwrap_or_default();
    let k = coefficients.len();
    let cluster_ids = cluster_id
        .as_ref()
        .map(|x| input.indices(x, n_sites, "cluster_id", "sites"))
        .transpose()?;
    let n_obs = cluster_ids.as_ref().map_or(n_sites, Vec::len);
    let weights = weights
        .as_ref()
        .map(|x| input.vector(x, "weights"))
        .transpose()?;
    let residuals = residuals
        .as_ref()
        .map(|x| input.vector(x, "residuals"))
        .transpose()?;
    let full_coefficients = full_coef
        .as_ref()
        .map(|x| input.vector(x, "full_coef"))
        .transpose()?;
    let (bread, scores, design, design_cols, n_scores) = if let Some(ref w) = weights {
        if bread.is_some() || scores.is_some() {
            return Err(PyValueError::new_err(
                "WLS SCPC takes design, weights, and residuals without bread or scores",
            ));
        }
        let Some(design_obj) = design else {
            return Err(PyValueError::new_err("WLS SCPC requires the fitted design"));
        };
        let (design_data, rows, cols) = input.matrix(&design_obj, "design")?;
        if rows != n_obs || cols == 0 || k == 0 || cols < k {
            return Err(PyValueError::new_err(
                "design, coefficients and coordinates have incompatible dimensions",
            ));
        }
        if w.len() != n_obs
            || residuals.as_ref().is_none_or(|r| r.len() != n_obs)
            || full_coefficients.as_ref().is_none_or(|c| c.len() != cols)
        {
            return Err(PyValueError::new_err(
                "weights, residuals, and full_coef dimensions do not match the WLS design",
            ));
        }
        (Vec::new(), Vec::new(), Some(design_data), cols, cols)
    } else {
        if residuals.is_some() || full_coefficients.is_some() {
            return Err(PyValueError::new_err(
                "residuals and full_coef are only used with weighted SCPC",
            ));
        }
        let (Some(bread_obj), Some(scores_obj)) = (bread, scores) else {
            return Err(PyValueError::new_err(
                "unweighted SCPC requires bread and scores matrices",
            ));
        };
        let (scores_data, s_rows, n_scores) = input.matrix(&scores_obj, "scores")?;
        let (bread_data, b_rows, b_cols) = input.matrix(&bread_obj, "bread")?;
        if k == 0 || n_scores < k || (b_rows, b_cols) != (k, n_scores) || s_rows != n_obs {
            return Err(PyValueError::new_err(
                "scores, bread, coefficients and coordinates have incompatible dimensions",
            ));
        }
        let (design_data, design_cols) = match design {
            Some(value) => {
                let (data, rows, cols) = input.matrix(&value, "design")?;
                if rows != n_obs || cols == 0 {
                    return Err(PyValueError::new_err(
                        "design must have one row per observation and at least one column",
                    ));
                }
                (Some(data), cols)
            }
            None => (None, 0),
        };
        (bread_data, scores_data, design_data, design_cols, n_scores)
    };
    let fixed_effects = fe_id
        .as_ref()
        .map(|x| input.indices(x, n_obs, "fe_id", "observations"))
        .transpose()?;
    if fixed_effects.as_ref().is_some_and(|fe| fe.len() != n_obs) {
        return Err(PyValueError::new_err(
            "fe_id must have one entry per observation",
        ));
    }
    let read_design =
        |value: Option<Bound<'py, PyAny>>, name: &str| -> PyResult<(Option<Vec<f64>>, usize)> {
            let Some(value) = value else {
                return Ok((None, 0));
            };
            let (data, rows, cols) = input.matrix(&value, name)?;
            if rows != n_obs || cols == 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} must have one row per observation and at least one column",
                )));
            }
            Ok((Some(data), cols))
        };
    let (instruments, instrument_cols) = read_design(instruments, "instruments")?;
    let (direction_design, direction_cols) = read_design(direction_design, "direction_design")?;
    if (direction_design.is_some() && direction_cols != n_scores)
        || (design.is_none()
            && (instruments.is_some() || direction_design.is_some() || fixed_effects.is_some()))
    {
        return Err(PyValueError::new_err(
            "conditional model matrices have incompatible dimensions",
        ));
    }
    let wls = match (&weights, &residuals, &full_coefficients) {
        (Some(w), Some(r), Some(fc)) => Some(WlsInputs {
            weights: w.as_slice(),
            residuals: r.as_slice(),
            full_coefficients: fc.as_slice(),
        }),
        _ => None,
    };
    let callback_err = std::sync::Mutex::new(None);
    let output_result = allow_threads_checked(py, || {
        let project = |values: &mut [f64], width| {
            Python::with_gil(|py| {
                let matrix = vec_to_pyarray2(py, values.to_vec(), n_obs, width)?;
                let fit = residualizer
                    .as_ref()
                    .expect("present residualizer")
                    .bind(py)
                    .call1((matrix,))?;
                let input = NumpyInput::new(py)?;
                let (projected, rows, cols) = input.matrix(&fit, "within directions")?;
                if (rows, cols) != (n_obs, width) {
                    return Err(PyValueError::new_err(
                        "host residualizer changed the dimensions of its input",
                    ));
                }
                values.copy_from_slice(&projected);
                Ok(())
            })
            .map_err(|err: PyErr| {
                let msg = format!("Fixed-effect projection failed: {err}");
                if let Ok(mut slot) = callback_err.lock() {
                    *slot = Some(err);
                }
                CoreError::invalid_input("host residualizer failed").with_message(msg)
            })
        };
        run_fitted_scpc(
            ScpcPreparation {
                n_sites,
                n_obs,
                n_scores,
                coefficients: &coefficients,
                bread: &bread,
                bread_scales: &bread_scales,
                scores: &scores,
                design: design.as_deref(),
                design_cols,
                instruments: instruments.as_deref(),
                instrument_cols,
                direction_design: direction_design.as_deref(),
                cluster_ids: cluster_ids.as_deref(),
                fixed_effects: fixed_effects.as_deref(),
                wls,
            },
            &coords,
            d,
            metric,
            ScpcOptions {
                inference,
                geometry,
                avc,
                cvs,
                nthreads,
                cv_tolerance,
            },
            true,
            residualizer
                .as_ref()
                .map(|_| &project as &spatial_core::Residualize<'_>),
        )
    })?;
    if let Ok(Some(err)) = callback_err.into_inner() {
        return Err(err);
    }
    let output = output_result.map_err(map_core_err)?;
    build_scpc_result_dict(py, output, n_sites, k)
}

macro_rules! py_spur_common_dict {
    ($py:expr, $out:expr, $diameter:expr, $du:expr, $ru:expr) => {
        py_dict!($py;
            "lr" => vec_to_pyarray1($py, $out.lr),
            "pvalue" => vec_to_pyarray1($py, $out.pvalue),
            "cvalue" => vec_to_pyarray1($py, $out.cvalue),
            "best_tuning_power" => $out.best_tuning_power,
            "reference_tuning_power" => $out.best_tuning_power,
            "ha_param" => $out.ha_param,
            "all_directions" => $out.all_directions,
            "tied" => $out.tied,
            "reject_10" => $out.reject_10,
            "reject_05" => $out.reject_05,
            "reject_01" => $out.reject_01,
            "alternative_strength" => $out.alternative_strength,
            "calibration_status" => $out.calibration_status.as_str(),
            "tuning_status" => $out.tuning_status.as_str(),
            "tuning_candidates_evaluated" => $out.tuning_candidates_evaluated,
            "tuning_evaluations" => $out.tuning_evaluations,
            "basis_metadata" => basis_metadata_dict($py, &$out.basis_metadata)?,
            "draw_provenance" => draw_provenance_dict($py, &$out.draw_provenance)?,
            "diameter" => $diameter,
            "distance_units" => $du.as_str(),
            "rate_units" => $ru.as_str(),
            "advisory_flags" => $out.advisory_flags.0,
            "advisories" => $out.advisory_flags.labels(),
        )
    };
}

fn build_spur_i0_dict<'py>(
    py: Python<'py>,
    out: SpurI0Output,
    n_y: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let n_rho = out.rho_grid.len();
    let mesh_exc = match out.mesh_exceedances.as_deref() {
        Some(v) => vec_to_pyarray2(py, usize_vec_to_i64(v)?, n_rho, n_y)?.into_any(),
        None => py.None().into_bound(py),
    };
    let max_exc = match out.max_exceedance_count.as_deref() {
        Some(v) => vec_to_pyarray1(py, usize_vec_to_i64(v)?).into_any(),
        None => py.None().into_bound(py),
    };
    let pv_mat = vec_to_pyarray2(py, out.pvalue_mat, n_rho, n_y)?;
    let cv_mat = vec_to_pyarray2(py, out.cvalue_mat, n_rho, 3)?;
    let rho_grid = vec_to_pyarray1(py, out.rho_grid);
    let mr_norm = vec_to_pyarray1(py, out.mesh_rates_norm);
    let mr_phys = vec_to_pyarray1(py, out.mesh_rates_phys);
    let ms_dict = mesh_summary_dict(py, &out.mesh_summary)?;
    let d = py_spur_common_dict!(
        py,
        out,
        out.mesh_summary.diameter,
        out.mesh_summary.distance_units,
        out.mesh_summary.rate_units
    )?;
    py_dict_set!(d;
        "pvalue_mat" => pv_mat,
        "cvalue_mat" => cv_mat,
        "rho_grid" => rho_grid,
        "mesh_rates_norm" => mr_norm,
        "mesh_rates_phys" => mr_phys,
        "mesh_is_exact_limit" => out.mesh_is_exact_limit,
        "mesh_exceedances" => mesh_exc,
        "max_exceedance_count" => max_exc,
        "worst_mesh_index" => out.worst_mesh_index,
        "reference_c_star_norm" => out.reference_c_star_norm,
        "reference_c_star_phys" => out.reference_c_star_phys,
        "reference_is_exact_limit" => out.reference_is_exact_limit,
        "mesh_summary" => ms_dict,
    );
    Ok(d)
}

fn build_spur_i1_dict<'py>(py: Python<'py>, out: SpurI1Output) -> PyResult<Bound<'py, PyDict>> {
    let exc = match out.exceedance_count.as_deref() {
        Some(v) => vec_to_pyarray1(py, usize_vec_to_i64(v)?).into_any(),
        None => py.None().into_bound(py),
    };
    let d = py_spur_common_dict!(py, out, out.diameter, out.distance_units, out.rate_units)?;
    py_dict_set!(d;
        "exceedance_count" => exc,
        "c_ref_norm" => out.c_ref_norm,
        "c_ref_phys" => out.c_ref_phys,
        "c_a_norm" => out.c_a_norm,
        "c_a_phys" => out.c_a_phys,
        "achieved_avc" => out.achieved_avc,
        "alternative_is_exact_limit" => out.alternative_is_exact_limit,
    );
    Ok(d)
}

fn build_spur_halflife_dict<'py>(
    py: Python<'py>,
    out: SpurHalfLifeOutput,
    normdist: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let comp_list = PyList::empty_bound(py);
    for c in &out.component_details {
        comp_list.append(py_dict!(py;
            "t_lo" => c.t_lo, "t_hi" => c.t_hi,
            "h_lo_norm" => c.h_lo_norm, "h_hi_norm" => c.h_hi_norm,
            "h_lo_phys" => c.h_lo_phys, "h_hi_phys" => c.h_hi_phys,
            "lower_is_zero" => c.lower_is_zero, "lower_closed" => c.lower_closed,
            "upper_is_inf" => c.upper_is_inf, "upper_inf_from_overflow" => c.upper_inf_from_overflow,
            "upper_closed" => c.upper_closed,
        )?)?;
    }
    let trace_list = PyList::empty_bound(py);
    for e in &out.trace {
        trace_list.append(py_dict!(py;
            "t" => e.t, "h_norm" => e.h_norm, "h_phys" => e.h_phys,
            "exceedance_count" => e.exceedance_count, "b_draws" => e.b_draws,
            "pvalue" => e.pvalue, "accepted" => e.accepted, "stage" => e.stage.as_str(),
        )?)?;
    }
    let bracket_list = PyList::empty_bound(py);
    for br in &out.brackets {
        bracket_list.append(py_dict!(py;
            "initial_t_lo" => br.initial_t_lo, "initial_t_hi" => br.initial_t_hi,
            "final_t_lo" => br.final_t_lo, "final_t_hi" => br.final_t_hi,
            "h_lo_norm" => br.h_lo_norm, "h_hi_norm" => br.h_hi_norm,
            "h_lo_phys" => br.h_lo_phys, "h_hi_phys" => br.h_hi_phys,
            "left_accepted" => br.left_accepted, "bisection_steps" => br.bisection_steps,
        )?)?;
    }
    let components = out.component_bounds(normdist);
    let (ci_lower, ci_upper) = components.first().map_or((f64::NAN, f64::NAN), |c| {
        (c[0], components.last().unwrap()[1])
    });
    let (hl_grid, pv_mat) = out.initial_grid(normdist);
    let (exact_zero, exact_inf, advisories) = out.resolved_endpoints(normdist);
    py_dict!(py;
        "ci_lower" => ci_lower,
        "ci_upper" => ci_upper,
        "max_dist" => out.max_dist,
        "pv_mat" => vec_to_pyarray1(py, pv_mat),
        "hl_grid_ho" => vec_to_pyarray1(py, hl_grid),
        "components" => components,
        "all_directions" => out.all_directions,
        "tied" => out.tied,
        "status" => out.status.as_str(),
        "level" => out.level,
        "distance_units" => out.distance_units.as_str(),
        "quadrature_panels" => out.quadrature_panels,
        "quadrature_nodes" => out.quadrature_nodes,
        "basis_metadata" => basis_metadata_dict(py, &out.basis_metadata)?,
        "draw_provenance" => draw_provenance_dict(py, &out.draw_provenance)?,
        "exact_zero" => endpoint_state_dict(py, &exact_zero)?,
        "exact_inf" => endpoint_state_dict(py, &exact_inf)?,
        "exact_inf_accepted" => exact_inf.accepted,
        "upper_bound_is_inf" => exact_inf.bound_is_extreme,
        "component_details" => comp_list,
        "trace" => trace_list,
        "brackets" => bracket_list,
        "advisory_flags" => advisories.0,
        "advisories" => advisories.labels(),
    )
}

fn build_spur_halflife_point_dict<'py>(
    py: Python<'py>,
    out: SpurHalfLifePointOutput,
) -> PyResult<Bound<'py, PyDict>> {
    py_dict!(py;
        "h0_norm" => out.h0_norm,
        "h0_phys" => out.h0_phys,
        "t0" => out.t0,
        "has_count" => out.has_count,
        "exceedance_count" => out.exceedance_count,
        "b_draws" => out.b_draws,
        "pvalue" => out.pvalue,
        "accepted" => out.accepted,
        "level" => out.level,
        "diameter" => out.diameter,
        "distance_units" => out.distance_units.as_str(),
        "quadrature_panels" => out.quadrature_panels,
        "quadrature_nodes" => out.quadrature_nodes,
        "basis_metadata" => basis_metadata_dict(py, &out.basis_metadata)?,
        "draw_provenance" => draw_provenance_dict(py, &out.draw_provenance)?,
        "bypass_reason" => out.bypass_reason.as_str(),
        "advisory_flags" => out.advisory_flags.0,
        "advisories" => out.advisory_flags.labels(),
    )
}

fn draw_block<'py>(
    input: &NumpyInput<'py>,
    value: &Bound<'py, PyAny>,
    q: usize,
    count: Option<usize>,
    name: &str,
    count_name: &str,
) -> PyResult<(Vec<f64>, usize)> {
    let (draws, rows, cols) = input.matrix(value, name)?;
    if rows != q {
        return Err(PyValueError::new_err(format!(
            "{name} shape ({rows}, {cols}) does not match expected ({q}, {count_name})"
        )));
    }
    if count.is_some_and(|expected| expected != cols) {
        return Err(PyValueError::new_err(format!(
            "{count_name} does not match supplied {name} columns"
        )));
    }
    Ok((draws, cols))
}

#[allow(clippy::too_many_arguments)]
fn resolve_py_spur_draws<'py>(
    input: &NumpyInput<'py>,
    q: usize,
    nrep: Option<usize>,
    nrep_tune: Option<usize>,
    seed: Option<u32>,
    draws: Option<&Bound<'py, PyAny>>,
    tuning_draws: Option<&Bound<'py, PyAny>>,
) -> PyResult<OwnedSpurDraws> {
    match (draws, tuning_draws) {
        (None, Some(_)) => Err(PyValueError::new_err(
            "Supply both draws and tuning_draws for explicit diagnostic draws",
        )),
        (Some(_), None) => Err(PyValueError::new_err(
            "Diagnostics require a separate tuning_draws block when draws are supplied",
        )),
        (None, None) => {
            let seed = seed.ok_or_else(|| {
                PyValueError::new_err("Supply a uint32 seed or explicit draws and tuning_draws")
            })?;
            let b_inf = nrep.unwrap_or(100_000);
            let b_tune = nrep_tune.unwrap_or(100_000);
            Ok(OwnedSpurDraws::Seeded {
                seed,
                b_inf,
                b_tune,
            })
        }
        (Some(d_obj), Some(t_obj)) => {
            let (inf, b_inf) = draw_block(input, d_obj, q, nrep, "draws", "nrep")?;
            let (tune, b_tune) =
                draw_block(input, t_obj, q, nrep_tune, "tuning_draws", "nrep_tune")?;
            Ok(OwnedSpurDraws::SuppliedSeparate {
                emat_inf: inf,
                b_inf,
                emat_tune: tune,
                b_tune,
            })
        }
    }
}

fn resolve_py_halflife_draws<'py>(
    input: &NumpyInput<'py>,
    q: usize,
    nrep: Option<usize>,
    seed: Option<u32>,
    draws: Option<&Bound<'py, PyAny>>,
) -> PyResult<OwnedHalfLifeDraws> {
    match draws {
        None => {
            let seed = seed
                .ok_or_else(|| PyValueError::new_err("Supply a uint32 seed or explicit draws"))?;
            Ok(OwnedHalfLifeDraws::Seeded {
                seed,
                b: nrep.unwrap_or(100_000),
            })
        }
        Some(d_obj) => {
            let (emat, b) = draw_block(input, d_obj, q, nrep, "draws", "nrep")?;
            Ok(OwnedHalfLifeDraws::Supplied { emat, b })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_spur_test_impl<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    q: usize,
    nrep: Option<usize>,
    nrep_tune: Option<usize>,
    seed: Option<u32>,
    draws: Option<&Bound<'py, PyAny>>,
    tuning_draws: Option<&Bound<'py, PyAny>>,
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
    cluster_id: Option<&Bound<'py, PyAny>>,
    x_in: Option<&Bound<'py, PyAny>>,
    is_i0: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let nthreads_usize = parse_nthreads(nthreads)?;
    let input = NumpyInput::new(py)?;
    let (coords_vec, n_sites, d, metric) = input.coords(coords, latlong)?;
    let cluster_ids = cluster_id
        .map(|cid| input.indices(cid, n_sites, "cluster_id", "sites"))
        .transpose()?;
    let n_obs = cluster_ids.as_ref().map_or(n_sites, Vec::len);
    let (y_vec, n_y, _) = input.responses(y, n_obs, "y")?;
    let py_draws = resolve_py_spur_draws(&input, q, nrep, nrep_tune, seed, draws, tuning_draws)?;
    let (x_vec, k_x) = match x_in {
        Some(x_obj) => {
            let (xv, xr, xc) = input.matrix(x_obj, "x_in")?;
            check_rows(xr, n_obs, "x_in rows")?;
            (Some(xv), xc)
        }
        None => (None, 0),
    };

    let req = SpurRequest {
        coords: &coords_vec,
        n: n_obs,
        d,
        metric,
        y: &y_vec,
        n_y,
        x_in: x_vec.as_deref(),
        k_x,
        cluster_id: cluster_ids.as_deref(),
        draws: py_draws.as_borrowed(),
        q,
        nthreads: nthreads_usize,
    };
    if is_i0 {
        let output = allow_threads_checked(py, || {
            if req.x_in.is_some() {
                spatial_core::run_spur_i0_resid(&req)
            } else {
                spatial_core::run_spur_i0(&req)
            }
        })?
        .map_err(map_core_err)?;
        build_spur_i0_dict(py, output, n_y)
    } else {
        let output = allow_threads_checked(py, || {
            if req.x_in.is_some() {
                spatial_core::run_spur_i1_resid(&req)
            } else {
                spatial_core::run_spur_i1(&req)
            }
        })?
        .map_err(map_core_err)?;
        build_spur_i1_dict(py, output)
    }
}

macro_rules! py_spur_test_fn {
    ($fn_name:ident($($x:ident)?), $is_i0:expr, $design:expr) => {
        #[pyfunction]
        #[pyo3(signature = (coords, y, $($x,)? q, nrep = None, nrep_tune = None, seed = None, draws = None, tuning_draws = None, latlong = false, nthreads = None, cluster_id = None))]
        #[allow(clippy::too_many_arguments)]
        fn $fn_name<'py>(
            py: Python<'py>,
            coords: &Bound<'py, PyAny>,
            y: &Bound<'py, PyAny>,
            $($x: &Bound<'py, PyAny>,)?
            #[pyo3(from_py_with = "extract_integer")] q: usize,
            #[pyo3(from_py_with = "extract_integer")] nrep: Option<usize>,
            #[pyo3(from_py_with = "extract_integer")] nrep_tune: Option<usize>,
            #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
            draws: Option<Bound<'py, PyAny>>,
            tuning_draws: Option<Bound<'py, PyAny>>,
            latlong: bool,
            nthreads: Option<Bound<'py, PyAny>>,
            cluster_id: Option<Bound<'py, PyAny>>,
        ) -> PyResult<Bound<'py, PyDict>> {
            run_spur_test_impl(
                py,
                coords,
                y,
                q,
                nrep,
                nrep_tune,
                seed,
                draws.as_ref(),
                tuning_draws.as_ref(),
                latlong,
                nthreads,
                cluster_id.as_ref(),
                $design,
                $is_i0,
            )
        }
    };
}

py_spur_test_fn!(run_spur_i0(), true, None);
py_spur_test_fn!(run_spur_i1(), false, None);
py_spur_test_fn!(run_spur_i0_resid(x_in), true, Some(x_in));
py_spur_test_fn!(run_spur_i1_resid(x_in), false, Some(x_in));

#[allow(clippy::too_many_arguments)]
fn parse_hl_inputs<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    q: usize,
    nrep: Option<usize>,
    seed: Option<u32>,
    draws: Option<Bound<'py, PyAny>>,
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
    level: f64,
    cluster_id: Option<Bound<'py, PyAny>>,
) -> PyResult<OwnedSpurHalfLifeRequest> {
    let nthreads = parse_nthreads(nthreads)?;
    let input = NumpyInput::new(py)?;
    let (coords, n_sites, d, metric) = input.coords(coords, latlong)?;
    let cluster_ids = cluster_id
        .as_ref()
        .map(|cid| input.indices(cid, n_sites, "cluster_id", "sites"))
        .transpose()?;
    let n_obs = cluster_ids.as_ref().map_or(n_sites, Vec::len);
    let y = input.vector(y, "y")?;
    check_rows(y.len(), n_obs, "y length")?;
    let draws = resolve_py_halflife_draws(&input, q, nrep, seed, draws.as_ref())?;
    Ok(OwnedSpurHalfLifeRequest {
        coords,
        n: n_obs,
        d,
        metric,
        y,
        cluster_id: cluster_ids,
        draws,
        q,
        level,
        nthreads,
    })
}

#[pyfunction]
#[pyo3(signature = (coords, y, q, nrep = None, seed = None, draws = None, level = 0.95, normdist = true, latlong = false, nthreads = None, cluster_id = None))]
#[allow(clippy::too_many_arguments)]
fn run_spur_halflife<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = "extract_integer")] q: usize,
    #[pyo3(from_py_with = "extract_integer")] nrep: Option<usize>,
    #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
    draws: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = "extract_f64")] level: f64,
    normdist: bool,
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
    cluster_id: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let request = parse_hl_inputs(
        py, coords, y, q, nrep, seed, draws, latlong, nthreads, level, cluster_id,
    )?;
    let output = allow_threads_checked(py, || request.confidence_set())?.map_err(map_core_err)?;
    build_spur_halflife_dict(py, output, normdist)
}

#[pyfunction]
#[pyo3(signature = (coords, y, q, h0, normdist = true, nrep = None, seed = None, draws = None, level = 0.95, latlong = false, nthreads = None, cluster_id = None))]
#[allow(clippy::too_many_arguments)]
fn run_spur_halflife_point<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = "extract_integer")] q: usize,
    #[pyo3(from_py_with = "extract_f64")] h0: f64,
    normdist: bool,
    #[pyo3(from_py_with = "extract_integer")] nrep: Option<usize>,
    #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
    draws: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = "extract_f64")] level: f64,
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
    cluster_id: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let request = parse_hl_inputs(
        py, coords, y, q, nrep, seed, draws, latlong, nthreads, level, cluster_id,
    )?;
    let output =
        allow_threads_checked(py, || request.test_point(h0, normdist))?.map_err(map_core_err)?;
    build_spur_halflife_point_dict(py, output)
}

#[pyfunction]
#[pyo3(signature = (
    kind,
    n,
    y,
    coords = None,
    latlong = false,
    radius = None,
    cluster_id = None,
    nthreads = None
))]
#[allow(clippy::too_many_arguments)]
fn run_spur_transform<'py>(
    py: Python<'py>,
    kind: &str,
    #[pyo3(from_py_with = "extract_integer")] n: usize,
    y: &Bound<'py, PyAny>,
    coords: Option<Bound<'py, PyAny>>,
    latlong: bool,
    radius: Option<Bound<'py, PyAny>>,
    cluster_id: Option<Bound<'py, PyAny>>,
    nthreads: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let nthreads_usize = parse_nthreads(nthreads)?;
    let input = NumpyInput::new(py)?;
    let transform_kind = match kind {
        "nn" => SpurTransformKind::Nn,
        "iso" => {
            let r_obj = radius.ok_or_else(|| PyValueError::new_err("iso requires radius"))?;
            if r_obj.is_instance_of::<PyBool>() {
                return Err(PyTypeError::new_err("radius must be a float, not bool"));
            }
            let r: f64 = r_obj.extract()?;
            SpurTransformKind::Iso { radius: r }
        }
        "cluster" => SpurTransformKind::Cluster,
        "lbmgls" => SpurTransformKind::LbmGls,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown transform kind '{kind}' (expected nn, iso, cluster, or lbmgls)"
            )));
        }
    };

    let (coords_opt, d, metric) = match coords.as_ref() {
        Some(c_obj) => {
            let (cv, cn, cd, cm) = input.coords(c_obj, latlong)?;
            if cn != n {
                return Err(PyValueError::new_err(format!(
                    "coords rows {cn} does not match expected n={n}"
                )));
            }
            (Some(cv), cd, cm)
        }
        None => (None, 0, Metric::Euclidean),
    };

    let cluster_opt = match cluster_id.as_ref() {
        Some(cl_obj) => Some(input.indices(cl_obj, n, "cluster_id", "observations")?),
        None => None,
    };

    let (y_vec, n_y, y_was_1d) = input.responses(y, n, "y")?;

    let output = allow_threads_checked(py, || {
        spatial_core::run_spur_transform_detailed(&SpurTransformRequest {
            coords: coords_opt.as_deref(),
            n,
            d,
            metric,
            kind: transform_kind,
            cluster_id: cluster_opt.as_deref(),
            y: &y_vec,
            n_y,
            nthreads: nthreads_usize,
        })
    })?
    .map_err(map_core_err)?;

    let transformed = if y_was_1d {
        vec_to_pyarray1(py, output.values).into_any()
    } else {
        vec_to_pyarray2(py, output.values, n, n_y)?.into_any()
    };
    py_dict!(py;
        "transformed" => transformed,
        "whitening_rank" => output.whitening_rank,
        "isolated_rows" => output.isolated_rows,
        "distance_units" => if latlong { DistanceUnits::Meters } else { DistanceUnits::InputUnits }.as_str(),
    )
}

#[pyfunction]
#[pyo3(signature = (
    coords,
    y,
    x_in,
    q,
    transform_vars,
    nrep = None,
    nrep_tune = None,
    seed = None,
    draws = None,
    tuning_draws = None,
    latlong = false,
    nthreads = None
))]
#[allow(clippy::too_many_arguments)]
fn run_spur_pipeline<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    x_in: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = "extract_integer")] q: usize,
    transform_vars: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = "extract_integer")] nrep: Option<usize>,
    #[pyo3(from_py_with = "extract_integer")] nrep_tune: Option<usize>,
    #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
    draws: Option<Bound<'py, PyAny>>,
    tuning_draws: Option<Bound<'py, PyAny>>,
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let nthreads_usize = parse_nthreads(nthreads)?;
    let input = NumpyInput::new(py)?;
    let (coords_vec, n, d, metric) = input.coords(coords, latlong)?;
    let y_vec = input.vector(y, "y")?;
    check_rows(y_vec.len(), n, "y length")?;
    let (x_vec, xr, k_x) = input.matrix(x_in, "x_in")?;
    check_rows(xr, n, "x_in rows")?;
    let py_draws = resolve_py_spur_draws(
        &input,
        q,
        nrep,
        nrep_tune,
        seed,
        draws.as_ref(),
        tuning_draws.as_ref(),
    )?;
    let (tr_vec, tr_rows, n_tr) = input.matrix(transform_vars, "transform_vars")?;
    check_rows(tr_rows, n, "transform_vars rows")?;

    let output = allow_threads_checked(py, || {
        spatial_core::run_spur_pipeline(&SpurPipelineRequest {
            coords: &coords_vec,
            n,
            d,
            metric,
            y: &y_vec,
            x_in: &x_vec,
            k_x,
            draws: py_draws.as_borrowed(),
            q,
            transform_vars: &tr_vec,
            n_transform_vars: n_tr,
            nthreads: nthreads_usize,
        })
    })?
    .map_err(map_core_err)?;

    py_dict!(py;
        "i0" => build_spur_i0_dict(py, output.i0, 1)?,
        "i1" => build_spur_i1_dict(py, output.i1)?,
        "i0resid" => build_spur_i0_dict(py, output.i0resid, 1)?,
        "i1resid" => build_spur_i1_dict(py, output.i1resid)?,
        "transformed_vars" => vec_to_pyarray2(py, output.transformed_vars, n, n_tr)?,
        "whitening_rank" => output.whitening_rank,
    )
}

fn parse_svp_geometry(
    method: &str,
    seed: Option<u32>,
    landmarks: usize,
    samples: usize,
) -> PyResult<SvpGeometry> {
    match (method, seed) {
        ("exact", None) => Ok(SvpGeometry::Exact),
        ("nystrom", Some(seed)) => Ok(SvpGeometry::Nystrom {
            seed,
            landmarks,
            samples,
        }),
        _ => Err(PyValueError::new_err(
            "exact SVP takes no seed; Nyström SVP requires a seed",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (
    coords,
    site_scores,
    avc = 0.01,
    q = None,
    alpha = 0.05,
    cv_tolerance = 1e-5,
    method = "exact",
    seed = None,
    landmarks = 1000,
    samples = 20,
    latlong = false,
    nthreads = None
))]
#[allow(clippy::too_many_arguments)]
fn run_svp_test<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    site_scores: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = "extract_f64")] avc: f64,
    #[pyo3(from_py_with = "extract_integer")] q: Option<usize>,
    #[pyo3(from_py_with = "extract_f64")] alpha: f64,
    #[pyo3(from_py_with = "extract_f64")] cv_tolerance: f64,
    method: &str,
    #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
    #[pyo3(from_py_with = "extract_integer")] landmarks: usize,
    #[pyo3(from_py_with = "extract_integer")] samples: usize,
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let geometry = parse_svp_geometry(method, seed, landmarks, samples)?;
    let nthreads_usize = parse_nthreads(nthreads)?;
    let input = NumpyInput::new(py)?;
    let (coords_vec, n_sites, d, metric) = input.coords(coords, latlong)?;
    let (scores_vec, k_coef, _) = input.responses(site_scores, n_sites, "site_scores")?;

    let output = allow_threads_checked(py, || {
        spatial_core::run_svp_test(&SvpTestRequest {
            coords: &coords_vec,
            n_sites,
            d,
            metric,
            site_scores: &scores_vec,
            k_coef,
            avc,
            q,
            alpha,
            cv_tolerance,
            geometry,
            nthreads: nthreads_usize,
        })
    })?
    .map_err(map_core_err)?;

    py_dict!(py;
        "statistic" => vec_to_pyarray1(py, output.statistic),
        "pvalue" => vec_to_pyarray1(py, output.pvalue),
        "reject_10" => output.reject_10,
        "reject_05" => output.reject_05,
        "reject_01" => output.reject_01,
        "reject_alpha" => output.reject_alpha,
        "worst_mesh_index" => output.worst_mesh_index,
        "q" => output.q,
        "q_auto" => output.q_auto,
        "alpha" => output.alpha,
        "cv_10" => output.cv_10,
        "cv_05" => output.cv_05,
        "cv_01" => output.cv_01,
        "cv_alpha" => output.cv_alpha,
        "cv_alpha_bracket" => output.cv_alpha_bracket.to_vec(),
        "eigenvalues" => vec_to_pyarray1(py, output.eigenvalues),
        "q_candidates" => output.q_candidates,
        "q_kappa_50" => vec_to_pyarray1(py, output.q_kappa_50),
        "basis_metadata" => basis_metadata_dict(py, &output.basis_metadata)?,
        "mesh_summary" => mesh_summary_dict(py, &output.mesh_summary)?,
        "advisory_flags" => output.advisory_flags.0,
        "advisories" => output.advisory_flags.labels(),
        "diameter" => output.diameter,
        "distance_units" => output.distance_units.as_str(),
        "rate_units" => output.rate_units.as_str(),
    )
}

#[pyfunction]
#[pyo3(signature = (
    coords,
    site_scores,
    direction_sq_sums,
    avc = 0.01,
    q = None,
    reference_distance = None,
    seed = 42,
    nrep = 100_000,
    max_iter = 200,
    multipliers = None,
    method = "exact",
    large_n_seed = None,
    landmarks = 1000,
    samples = 20,
    latlong = false,
    nthreads = None
))]
#[allow(clippy::too_many_arguments)]
fn run_svp_scale<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    site_scores: &Bound<'py, PyAny>,
    direction_sq_sums: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = "extract_f64")] avc: f64,
    #[pyo3(from_py_with = "extract_integer")] q: Option<usize>,
    reference_distance: Option<Bound<'py, PyAny>>,
    #[pyo3(from_py_with = "extract_integer")] seed: u32,
    #[pyo3(from_py_with = "extract_integer")] nrep: usize,
    #[pyo3(from_py_with = "extract_integer")] max_iter: usize,
    multipliers: Option<Bound<'py, PyAny>>,
    method: &str,
    #[pyo3(from_py_with = "extract_integer")] large_n_seed: Option<u32>,
    #[pyo3(from_py_with = "extract_integer")] landmarks: usize,
    #[pyo3(from_py_with = "extract_integer")] samples: usize,
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if max_iter < 1 {
        return Err(PyValueError::new_err("max_iter must be a positive integer"));
    }
    let geometry = parse_svp_geometry(method, large_n_seed, landmarks, samples)?;
    let nthreads_usize = parse_nthreads(nthreads)?;
    let ref_dist = reference_distance.as_ref().map(extract_f64).transpose()?;
    let input = NumpyInput::new(py)?;
    let (coords_vec, n_sites, d, metric) = input.coords(coords, latlong)?;
    let (scores_vec, k_coef, _) = input.responses(site_scores, n_sites, "site_scores")?;
    let dir_sq = input.vector(direction_sq_sums, "direction_sq_sums")?;
    let mult_opt = multipliers
        .as_ref()
        .map(|m| input.vector(m, "multipliers"))
        .transpose()?;

    let output = allow_threads_checked(py, || {
        spatial_core::run_svp_scale(&SvpScaleRequest {
            coords: &coords_vec,
            n_sites,
            d,
            metric,
            site_scores: &scores_vec,
            direction_sq_sums: &dir_sq,
            k_coef,
            avc,
            q,
            reference_distance: ref_dist,
            seed,
            nrep,
            max_iter,
            multipliers: mult_opt.as_deref(),
            geometry,
            nthreads: nthreads_usize,
        })
    })?
    .map_err(map_core_err)?;

    py_dict!(py;
        "kappa_unit" => vec_to_pyarray1(py, output.kappa_unit),
        "kappa_phys" => vec_to_pyarray1(py, output.kappa_phys),
        "sigma_delta_beta" => vec_to_pyarray1(py, output.sigma_delta_beta),
        "psi_hat" => vec_to_pyarray1(py, output.psi_hat),
        "reference_distance" => output.reference_distance,
        "q" => output.q,
        "q_auto" => output.q_auto,
        "diameter" => output.diameter,
        "distance_units" => output.distance_units.as_str(),
        "c_grid" => vec_to_pyarray1(py, output.c_grid),
        "psi_grid" => vec_to_pyarray1(py, output.psi_grid),
        "multipliers" => vec_to_pyarray1(py, output.multipliers),
        "max_constraint_violation" => output.max_constraint_violation,
        "iterations" => output.iterations,
        "converged" => output.converged,
        "basis_metadata" => basis_metadata_dict(py, &output.basis_metadata)?,
        "draw_provenance" => draw_provenance_dict(py, &output.draw_provenance)?,
        "advisory_flags" => output.advisory_flags.0,
        "advisories" => output.advisory_flags.labels(),
    )
}

#[pyfunction]
fn build_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    py_dict!(py;
        "version" => spatial_core::VERSION,
        "package_version" => env!("CARGO_PKG_VERSION"),
        "spec_version" => spatial_core::SPEC_VERSION,
        "profile_id" => spatial_core::PROFILE_ID,
        "rng_id" => spatial_core::RNG_ID,
        "precision" => "f64",
        "earth_circumference_m" => spatial_core::EARTH_CIRCUMFERENCE_M,
        "os" => std::env::consts::OS,
        "arch" => std::env::consts::ARCH,
        "linalg_provider" => spatial_core::linalg_provider(),
        "api_version" => spatial_core::SCPC_API_VERSION,
        "spur_api_version" => spatial_core::SPUR_API_VERSION,
        "svp_api_version" => spatial_core::SVP_API_VERSION,
    )
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "TiedEigenspaceError",
        m.py().get_type_bound::<TiedEigenspaceError>(),
    )?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(fitted_regression, m)?)?;
    m.add_function(wrap_pyfunction!(run_model_scpc, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i0, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i1, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i0_resid, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i1_resid, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_halflife, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_halflife_point, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_transform, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_pipeline, m)?)?;
    m.add_function(wrap_pyfunction!(run_svp_test, m)?)?;
    m.add_function(wrap_pyfunction!(run_svp_scale, m)?)?;
    Ok(())
}
