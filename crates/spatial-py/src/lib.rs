// PyO3 0.22's exception/pyfunction macros trigger `unexpected_cfgs` (`gil-refs`) and
// `useless_conversion` (`PyErr -> PyErr`) on newer Rust clippy versions.
#![allow(clippy::useless_conversion)]

use numpy::ndarray::{Array1, Array2, Dimension};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1,
    PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::marker::Ungil;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};
use spatial_core::{
    BasisMetadata, CoreError, DecayMeshSummary, DistanceUnits, DrawProvenance, ErrorKind,
    HalfLifeDraws, HalfLifeEndpointState, Metric, ScpcOutput, SpurDraws, SpurHalfLifeOutput,
    SpurHalfLifePointOutput, SpurHalfLifePointRequest, SpurHalfLifeRequest, SpurI0Output,
    SpurI1Output, SpurPipelineRequest, SpurRequest, SpurTransformKind, SpurTransformRequest,
};
use std::mem::align_of;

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

fn require_c_aligned_f64<'py>(
    require_fn: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    if obj.is_none() {
        return Err(PyTypeError::new_err(format!("{name} must not be None")));
    }
    require_fn.call((obj,), Some(kwargs))
}

fn copy_finite_f64<D: Dimension>(
    arr: &PyReadonlyArray<'_, f64, D>,
    name: &str,
) -> PyResult<Vec<f64>> {
    if arr.is_empty() {
        return Ok(Vec::new());
    }
    if !arr.is_c_contiguous() || (arr.data() as usize) % align_of::<f64>() != 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and C-contiguous"
        )));
    }
    let data = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?;
    if data.iter().any(|v| !v.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name} must contain only finite values"
        )));
    }
    Ok(data.to_vec())
}

fn extract_1d_f64<'py>(
    require_fn: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Vec<f64>> {
    let aligned = require_c_aligned_f64(require_fn, kwargs, obj, name)?;
    let arr: PyReadonlyArray1<'py, f64> = aligned.extract()?;
    copy_finite_f64(&arr, name)
}

fn extract_2d_row_major_f64<'py>(
    require_fn: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<(Vec<f64>, usize, usize)> {
    let aligned = require_c_aligned_f64(require_fn, kwargs, obj, name)?;
    let arr: PyReadonlyArray2<'py, f64> = aligned.extract()?;
    let shape = arr.shape();
    let (rows, cols) = (shape[0], shape[1]);
    Ok((copy_finite_f64(&arr, name)?, rows, cols))
}

fn vec_to_pyarray1<'py>(py: Python<'py>, data: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    Array1::from_vec(data).into_pyarray_bound(py)
}

fn vec_to_pyarray2<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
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

fn usize_vec_to_pyarray1<'py>(
    py: Python<'py>,
    values: &[usize],
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    Ok(Array1::from_vec(usize_vec_to_i64(values)?).into_pyarray_bound(py))
}

fn usize_vec_to_pyarray2<'py>(
    py: Python<'py>,
    values: &[usize],
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<i64>>> {
    let array = Array2::from_shape_vec((rows, cols), usize_vec_to_i64(values)?)
        .map_err(|err| PyValueError::new_err(format!("invalid output shape: {err}")))?;
    Ok(array.into_pyarray_bound(py))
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

fn extract_1d_index_id<'py>(
    py: Python<'py>,
    require_fn: &Bound<'py, PyAny>,
    obj: &Bound<'py, PyAny>,
    upper_bound: usize,
    name: &str,
    bound_label: &str,
) -> PyResult<Vec<usize>> {
    if obj.is_none() {
        return Err(PyTypeError::new_err(format!("{name} must not be None")));
    }
    let np_mod = py.import_bound("numpy")?;
    let raw_arr = np_mod.getattr("asarray")?.call1((obj,))?;
    let dtype = raw_arr.getattr("dtype")?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    if kind != "i" && kind != "u" {
        return Err(PyTypeError::new_err(format!(
            "{name} must have an integer dtype (int/uint)"
        )));
    }
    let int64_dtype = np_mod.getattr("int64")?;
    let reqs = PyTuple::new_bound(py, ["C", "A"]);
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("dtype", int64_dtype)?;
    kwargs.set_item("requirements", reqs)?;
    let aligned = require_fn.call((raw_arr,), Some(&kwargs))?;
    let arr: PyReadonlyArray1<'py, i64> = aligned.extract()?;
    if !arr.is_empty() && (!arr.is_c_contiguous() || (arr.data() as usize) % align_of::<i64>() != 0)
    {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and C-contiguous"
        )));
    }
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be C-contiguous")))?;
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

/// Run SCPC on fitted-model inputs. All numerical preparation and row permutations
/// take place inside the same native call as inference.
#[pyfunction]
#[pyo3(signature = (coords, coef, bread, scores, avc, *, inference, method,
    design=None, instruments=None, direction_design=None, cluster_id=None, fe_id=None,
    residualizer=None, latlong=false, cvs=false, nthreads=None, seed=None,
    landmarks=1000, samples=20, cv_tolerance=0.001))]
#[allow(clippy::too_many_arguments)]
fn run_model_scpc<'py>(
    py: Python<'py>,
    coords: &Bound<'py, PyAny>,
    coef: &Bound<'py, PyAny>,
    bread: &Bound<'py, PyAny>,
    scores: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = "extract_f64")] avc: f64,
    inference: &str,
    method: &str,
    design: Option<Bound<'py, PyAny>>,
    instruments: Option<Bound<'py, PyAny>>,
    direction_design: Option<Bound<'py, PyAny>>,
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
    };
    let inference = match inference {
        "conditional_ols" => ScpcInference::ConditionalOls,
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
    let (require, kwargs) = make_float64_kwargs(py)?;
    let (coords, n_sites, d, metric) = parse_coords(&require, &kwargs, coords, latlong)?;
    let coefficients = extract_1d_f64(&require, &kwargs, coef, "coef")?;
    let k = coefficients.len();
    let (scores, n_obs, n_scores) = extract_2d_row_major_f64(&require, &kwargs, scores, "scores")?;
    let (bread, rows, cols) = extract_2d_row_major_f64(&require, &kwargs, bread, "bread")?;
    if k == 0 || n_scores < k || (rows, cols) != (k, n_scores) {
        return Err(PyValueError::new_err(
            "scores, bread, coefficients and coordinates have incompatible dimensions",
        ));
    }
    let cluster_ids = cluster_id
        .as_ref()
        .map(|x| extract_1d_index_id(py, &require, x, n_sites, "cluster_id", "sites"))
        .transpose()?;
    if cluster_ids.as_ref().map_or(n_sites, Vec::len) != n_obs {
        return Err(PyValueError::new_err(
            "scores must have one row per model observation",
        ));
    }
    let fixed_effects = fe_id
        .as_ref()
        .map(|x| extract_1d_index_id(py, &require, x, n_obs, "fe_id", "observations"))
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
            let (data, rows, cols) = extract_2d_row_major_f64(&require, &kwargs, &value, name)?;
            if rows != n_obs || cols == 0 {
                return Err(PyValueError::new_err(format!(
                    "{name} must have one row per observation and at least one column",
                )));
            }
            Ok((Some(data), cols))
        };
    let (design, design_cols) = read_design(design, "design")?;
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
                let (require, kwargs) = make_float64_kwargs(py)?;
                let (projected, rows, cols) =
                    extract_2d_row_major_f64(&require, &kwargs, &fit, "within directions")?;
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
                scores: &scores,
                design: design.as_deref(),
                design_cols,
                instruments: instruments.as_deref(),
                instrument_cols,
                direction_design: direction_design.as_deref(),
                cluster_ids: cluster_ids.as_deref(),
                fixed_effects: fixed_effects.as_deref(),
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

fn make_float64_kwargs<'py>(py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyDict>)> {
    let np_mod = py.import_bound("numpy")?;
    let require_fn = np_mod.getattr("require")?;
    let float64_dtype = np_mod.getattr("float64")?;
    let reqs = PyTuple::new_bound(py, ["C", "A"]);
    let kwargs = PyDict::new_bound(py);
    kwargs.set_item("dtype", float64_dtype)?;
    kwargs.set_item("requirements", reqs)?;
    Ok((require_fn, kwargs))
}

fn extract_y_matrix_f64<'py>(
    require_fn: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
    obj: &Bound<'py, PyAny>,
    expected_n: usize,
    name: &str,
) -> PyResult<(Vec<f64>, usize, bool)> {
    let aligned = require_c_aligned_f64(require_fn, kwargs, obj, name)?;
    let arr: PyReadonlyArrayDyn<'py, f64> = aligned.extract()?;
    match *arr.shape() {
        [n] => {
            if n != expected_n {
                return Err(PyValueError::new_err(format!(
                    "{name} length {n} does not match expected {expected_n}"
                )));
            }
            Ok((copy_finite_f64(&arr, name)?, 1, true))
        }
        [rows, cols] => {
            if rows != expected_n {
                return Err(PyValueError::new_err(format!(
                    "{name} shape ({rows}, {cols}) does not match expected rows {expected_n}"
                )));
            }
            Ok((copy_finite_f64(&arr, name)?, cols, false))
        }
        _ => Err(PyValueError::new_err(format!(
            "{name} must be a 1D or 2D float array"
        ))),
    }
}

fn parse_coords<'py>(
    require_fn: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
    coords: &Bound<'py, PyAny>,
    latlong: bool,
) -> PyResult<(Vec<f64>, usize, usize, Metric)> {
    let (coords_vec, n, d) = extract_2d_row_major_f64(require_fn, kwargs, coords, "coords")?;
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
        Some(v) => usize_vec_to_pyarray2(py, v, n_rho, n_y)?.into_any(),
        None => py.None().into_bound(py),
    };
    let max_exc = match out.max_exceedance_count.as_deref() {
        Some(v) => usize_vec_to_pyarray1(py, v)?.into_any(),
        None => py.None().into_bound(py),
    };
    let pv_mat = vec_to_pyarray2(py, out.pvalue_mat, n_rho, n_y)?;
    let cv_mat = vec_to_pyarray2(py, out.cvalue_mat, n_rho, 3)?;
    let rho_grid = vec_to_pyarray1(py, out.rho_grid);
    let mr_norm = vec_to_pyarray1(py, out.mesh_rates_norm);
    let mr_phys = vec_to_pyarray1(py, out.mesh_rates_phys);
    let mr_exact = out.mesh_is_exact_limit;
    let worst = out.worst_mesh_index;
    let (cstar_n, cstar_p, ref_inf) = (
        out.reference_c_star_norm,
        out.reference_c_star_phys,
        out.reference_is_exact_limit,
    );
    let ms_dict = mesh_summary_dict(py, &out.mesh_summary)?;
    let (diam, du, ru) = (
        out.mesh_summary.diameter,
        out.mesh_summary.distance_units,
        out.mesh_summary.rate_units,
    );
    let d = py_spur_common_dict!(py, out, diam, du, ru)?;
    py_dict_set!(d;
        "pvalue_mat" => pv_mat,
        "cvalue_mat" => cv_mat,
        "rho_grid" => rho_grid,
        "mesh_rates_norm" => mr_norm,
        "mesh_rates_phys" => mr_phys,
        "mesh_is_exact_limit" => mr_exact,
        "mesh_exceedances" => mesh_exc,
        "max_exceedance_count" => max_exc,
        "worst_mesh_index" => worst,
        "reference_c_star_norm" => cstar_n,
        "reference_c_star_phys" => cstar_p,
        "reference_is_exact_limit" => ref_inf,
        "mesh_summary" => ms_dict,
    );
    Ok(d)
}

fn build_spur_i1_dict<'py>(py: Python<'py>, out: SpurI1Output) -> PyResult<Bound<'py, PyDict>> {
    let exc = match out.exceedance_count.as_deref() {
        Some(v) => usize_vec_to_pyarray1(py, v)?.into_any(),
        None => py.None().into_bound(py),
    };
    let (c_ref_n, c_ref_p, c_a_n, c_a_p, avc, alt_inf) = (
        out.c_ref_norm,
        out.c_ref_phys,
        out.c_a_norm,
        out.c_a_phys,
        out.achieved_avc,
        out.alternative_is_exact_limit,
    );
    let (diam, du, ru) = (out.diameter, out.distance_units, out.rate_units);
    let d = py_spur_common_dict!(py, out, diam, du, ru)?;
    py_dict_set!(d;
        "exceedance_count" => exc,
        "c_ref_norm" => c_ref_n,
        "c_ref_phys" => c_ref_p,
        "c_a_norm" => c_a_n,
        "c_a_phys" => c_a_p,
        "achieved_avc" => avc,
        "alternative_is_exact_limit" => alt_inf,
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

enum PySpurDraws {
    Seeded {
        seed: u32,
        b_inf: usize,
        b_tune: usize,
    },
    Supplied {
        inf: Vec<f64>,
        b_inf: usize,
        tune: Vec<f64>,
        b_tune: usize,
    },
}

impl PySpurDraws {
    fn as_core(&self) -> SpurDraws<'_> {
        match self {
            Self::Seeded {
                seed,
                b_inf,
                b_tune,
            } => SpurDraws::Seeded {
                seed: *seed,
                b_inf: *b_inf,
                b_tune: *b_tune,
            },
            Self::Supplied {
                inf,
                b_inf,
                tune,
                b_tune,
            } => SpurDraws::SuppliedSeparate {
                emat_inf: inf,
                b_inf: *b_inf,
                emat_tune: tune,
                b_tune: *b_tune,
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_py_spur_draws<'py>(
    require_fn: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
    q: usize,
    nrep: Option<usize>,
    nrep_tune: Option<usize>,
    seed: Option<u32>,
    draws: Option<&Bound<'py, PyAny>>,
    tuning_draws: Option<&Bound<'py, PyAny>>,
) -> PyResult<PySpurDraws> {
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
            Ok(PySpurDraws::Seeded {
                seed,
                b_inf,
                b_tune,
            })
        }
        (Some(d_obj), Some(t_obj)) => {
            let (inf, d_rows, b_inf) =
                extract_2d_row_major_f64(require_fn, kwargs, d_obj, "draws")?;
            if d_rows != q {
                return Err(PyValueError::new_err(format!(
                    "draws shape ({d_rows}, {b_inf}) does not match expected ({q}, nrep)"
                )));
            }
            if let Some(nr) = nrep {
                if nr != b_inf {
                    return Err(PyValueError::new_err(
                        "nrep does not match supplied draws columns",
                    ));
                }
            }
            let (tune, t_rows, b_tune) =
                extract_2d_row_major_f64(require_fn, kwargs, t_obj, "tuning_draws")?;
            if t_rows != q {
                return Err(PyValueError::new_err(format!(
                    "tuning_draws shape ({t_rows}, {b_tune}) does not match expected ({q}, nrep_tune)"
                )));
            }
            if let Some(nt) = nrep_tune {
                if nt != b_tune {
                    return Err(PyValueError::new_err(
                        "nrep_tune does not match supplied tuning_draws columns",
                    ));
                }
            }
            Ok(PySpurDraws::Supplied {
                inf,
                b_inf,
                tune,
                b_tune,
            })
        }
    }
}

enum PyHalfLifeDraws {
    Seeded { seed: u32, b: usize },
    Supplied { emat: Vec<f64>, b: usize },
}

impl PyHalfLifeDraws {
    fn as_core(&self) -> HalfLifeDraws<'_> {
        match self {
            Self::Seeded { seed, b } => HalfLifeDraws::Seeded { seed: *seed, b: *b },
            Self::Supplied { emat, b } => HalfLifeDraws::Supplied { emat, b: *b },
        }
    }
}

fn resolve_py_halflife_draws<'py>(
    require_fn: &Bound<'py, PyAny>,
    kwargs: &Bound<'py, PyDict>,
    q: usize,
    nrep: Option<usize>,
    seed: Option<u32>,
    draws: Option<&Bound<'py, PyAny>>,
) -> PyResult<PyHalfLifeDraws> {
    match draws {
        None => {
            let seed = seed
                .ok_or_else(|| PyValueError::new_err("Supply a uint32 seed or explicit draws"))?;
            Ok(PyHalfLifeDraws::Seeded {
                seed,
                b: nrep.unwrap_or(100_000),
            })
        }
        Some(d_obj) => {
            let (emat, d_rows, b) = extract_2d_row_major_f64(require_fn, kwargs, d_obj, "draws")?;
            if d_rows != q {
                return Err(PyValueError::new_err(format!(
                    "draws shape ({d_rows}, {b}) does not match expected ({q}, nrep)"
                )));
            }
            if let Some(nr) = nrep {
                if nr != b {
                    return Err(PyValueError::new_err(
                        "nrep does not match supplied draws columns",
                    ));
                }
            }
            Ok(PyHalfLifeDraws::Supplied { emat, b })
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
    x_in: Option<&Bound<'py, PyAny>>,
    is_i0: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let nthreads_usize = parse_nthreads(nthreads)?;
    let (require_fn, kwargs) = make_float64_kwargs(py)?;
    let (coords_vec, n, d, metric) = parse_coords(&require_fn, &kwargs, coords, latlong)?;
    let (y_vec, n_y, _) = extract_y_matrix_f64(&require_fn, &kwargs, y, n, "y")?;
    let py_draws = resolve_py_spur_draws(
        &require_fn,
        &kwargs,
        q,
        nrep,
        nrep_tune,
        seed,
        draws,
        tuning_draws,
    )?;
    let (x_vec, k_x) = match x_in {
        Some(x_obj) => {
            let (xv, xr, xc) = extract_2d_row_major_f64(&require_fn, &kwargs, x_obj, "x_in")?;
            check_rows(xr, n, "x_in rows")?;
            (Some(xv), xc)
        }
        None => (None, 0),
    };

    if is_i0 {
        let output = allow_threads_checked(py, || {
            let req = SpurRequest {
                coords: &coords_vec,
                n,
                d,
                metric,
                y: &y_vec,
                n_y,
                x_in: x_vec.as_deref(),
                k_x,
                draws: py_draws.as_core(),
                q,
                nthreads: nthreads_usize,
            };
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
            let req = SpurRequest {
                coords: &coords_vec,
                n,
                d,
                metric,
                y: &y_vec,
                n_y,
                x_in: x_vec.as_deref(),
                k_x,
                draws: py_draws.as_core(),
                q,
                nthreads: nthreads_usize,
            };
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
    ($fn_name:ident, no_x, $is_i0:expr) => {
        #[pyfunction]
        #[pyo3(signature = (coords, y, q, nrep = None, nrep_tune = None, seed = None, draws = None, tuning_draws = None, latlong = false, nthreads = None))]
        #[allow(clippy::too_many_arguments)]
        fn $fn_name<'py>(
            py: Python<'py>,
            coords: &Bound<'py, PyAny>,
            y: &Bound<'py, PyAny>,
            #[pyo3(from_py_with = "extract_integer")] q: usize,
            #[pyo3(from_py_with = "extract_integer")] nrep: Option<usize>,
            #[pyo3(from_py_with = "extract_integer")] nrep_tune: Option<usize>,
            #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
            draws: Option<Bound<'py, PyAny>>,
            tuning_draws: Option<Bound<'py, PyAny>>,
            latlong: bool,
            nthreads: Option<Bound<'py, PyAny>>,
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
                None,
                $is_i0,
            )
        }
    };
    ($fn_name:ident, with_x, $is_i0:expr) => {
        #[pyfunction]
        #[pyo3(signature = (coords, y, x_in, q, nrep = None, nrep_tune = None, seed = None, draws = None, tuning_draws = None, latlong = false, nthreads = None))]
        #[allow(clippy::too_many_arguments)]
        fn $fn_name<'py>(
            py: Python<'py>,
            coords: &Bound<'py, PyAny>,
            y: &Bound<'py, PyAny>,
            x_in: &Bound<'py, PyAny>,
            #[pyo3(from_py_with = "extract_integer")] q: usize,
            #[pyo3(from_py_with = "extract_integer")] nrep: Option<usize>,
            #[pyo3(from_py_with = "extract_integer")] nrep_tune: Option<usize>,
            #[pyo3(from_py_with = "extract_integer")] seed: Option<u32>,
            draws: Option<Bound<'py, PyAny>>,
            tuning_draws: Option<Bound<'py, PyAny>>,
            latlong: bool,
            nthreads: Option<Bound<'py, PyAny>>,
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
                Some(x_in),
                $is_i0,
            )
        }
    };
}

py_spur_test_fn!(run_spur_i0, no_x, true);
py_spur_test_fn!(run_spur_i1, no_x, false);
py_spur_test_fn!(run_spur_i0_resid, with_x, true);
py_spur_test_fn!(run_spur_i1_resid, with_x, false);

type HlParsedInputs = (
    Vec<f64>,
    usize,
    usize,
    Metric,
    Vec<f64>,
    PyHalfLifeDraws,
    Option<usize>,
);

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
) -> PyResult<HlParsedInputs> {
    let nthreads_usize = parse_nthreads(nthreads)?;
    let (require_fn, kwargs) = make_float64_kwargs(py)?;
    let (coords_vec, n, d, metric) = parse_coords(&require_fn, &kwargs, coords, latlong)?;
    let y_vec = extract_1d_f64(&require_fn, &kwargs, y, "y")?;
    check_rows(y_vec.len(), n, "y length")?;
    let py_draws = resolve_py_halflife_draws(&require_fn, &kwargs, q, nrep, seed, draws.as_ref())?;
    Ok((coords_vec, n, d, metric, y_vec, py_draws, nthreads_usize))
}

#[pyfunction]
#[pyo3(signature = (coords, y, q, nrep = None, seed = None, draws = None, level = 0.95, normdist = true, latlong = false, nthreads = None))]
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
) -> PyResult<Bound<'py, PyDict>> {
    let (coords_vec, n, d, metric, y_vec, py_draws, nthreads_usize) =
        parse_hl_inputs(py, coords, y, q, nrep, seed, draws, latlong, nthreads)?;
    let output = allow_threads_checked(py, || {
        spatial_core::run_spur_halflife(&SpurHalfLifeRequest {
            coords: &coords_vec,
            n,
            d,
            metric,
            y: &y_vec,
            draws: py_draws.as_core(),
            q,
            level,
            nthreads: nthreads_usize,
        })
    })?
    .map_err(map_core_err)?;
    build_spur_halflife_dict(py, output, normdist)
}

#[pyfunction]
#[pyo3(signature = (coords, y, q, h0, normdist = true, nrep = None, seed = None, draws = None, level = 0.95, latlong = false, nthreads = None))]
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
) -> PyResult<Bound<'py, PyDict>> {
    let (coords_vec, n, d, metric, y_vec, py_draws, nthreads_usize) =
        parse_hl_inputs(py, coords, y, q, nrep, seed, draws, latlong, nthreads)?;
    let output = allow_threads_checked(py, || {
        spatial_core::run_spur_halflife_point_in_units(
            &SpurHalfLifePointRequest {
                coords: &coords_vec,
                n,
                d,
                metric,
                y: &y_vec,
                draws: py_draws.as_core(),
                q,
                h0_norm: h0,
                level,
                nthreads: nthreads_usize,
            },
            normdist,
        )
    })?
    .map_err(map_core_err)?;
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
    let (require_fn, kwargs) = make_float64_kwargs(py)?;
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
            let (cv, cn, cd, cm) = parse_coords(&require_fn, &kwargs, c_obj, latlong)?;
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
        Some(cl_obj) => Some(extract_1d_index_id(
            py,
            &require_fn,
            cl_obj,
            n,
            "cluster_id",
            "observations",
        )?),
        None => None,
    };

    let (y_vec, n_y, y_was_1d) = extract_y_matrix_f64(&require_fn, &kwargs, y, n, "y")?;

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
    let (require_fn, kwargs) = make_float64_kwargs(py)?;
    let (coords_vec, n, d, metric) = parse_coords(&require_fn, &kwargs, coords, latlong)?;
    let y_vec = extract_1d_f64(&require_fn, &kwargs, y, "y")?;
    check_rows(y_vec.len(), n, "y length")?;
    let (x_vec, xr, k_x) = extract_2d_row_major_f64(&require_fn, &kwargs, x_in, "x_in")?;
    check_rows(xr, n, "x_in rows")?;
    let py_draws = resolve_py_spur_draws(
        &require_fn,
        &kwargs,
        q,
        nrep,
        nrep_tune,
        seed,
        draws.as_ref(),
        tuning_draws.as_ref(),
    )?;
    let (tr_vec, tr_rows, n_tr) =
        extract_2d_row_major_f64(&require_fn, &kwargs, transform_vars, "transform_vars")?;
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
            draws: py_draws.as_core(),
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
    )
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("API_VERSION", spatial_core::SCPC_API_VERSION)?;
    m.add("SPUR_API_VERSION", spatial_core::SPUR_API_VERSION)?;
    m.add("LINALG_PROVIDER", spatial_core::linalg_provider())?;
    m.add(
        "TiedEigenspaceError",
        m.py().get_type_bound::<TiedEigenspaceError>(),
    )?;
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(run_model_scpc, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i0, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i1, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i0_resid, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_i1_resid, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_halflife, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_halflife_point, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_transform, m)?)?;
    m.add_function(wrap_pyfunction!(run_spur_pipeline, m)?)?;
    Ok(())
}
