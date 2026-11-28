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
    run_spur_halflife_point_in_units, run_spur_halflife_v06, run_spur_i0_resid_v06,
    run_spur_i0_v06, run_spur_i1_resid_v06, run_spur_i1_v06, run_spur_pipeline_v06,
    run_spur_transform_detailed, BasisMetadata, CoreError, DecayMeshSummary, DrawProvenance,
    ErrorKind, HalfLifeDraws, HalfLifeEndpointState, Metric, ScpcOutput, SpurDraws,
    SpurHalfLifeOutput, SpurHalfLifePointOutput, SpurHalfLifePointRequest, SpurHalfLifeV06Request,
    SpurI0Output, SpurI1Output, SpurPipelineV06Request, SpurTransformKind, SpurTransformRequest,
    SpurV06Request,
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

fn basis_metadata_dict<'py>(py: Python<'py>, meta: &BasisMetadata) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("kind", meta.kind.as_str())?;
    d.set_item("q_requested", meta.q_requested)?;
    d.set_item("q_effective", meta.q_effective)?;
    d.set_item("positive_rank_lower_bound", meta.positive_rank_lower_bound)?;
    d.set_item("total_positive_rank", meta.total_positive_rank)?;
    d.set_item(
        "all_positive_directions_used",
        meta.all_positive_directions_used,
    )?;
    d.set_item("retained_tie_count", meta.retained_tie_count)?;
    Ok(d)
}

fn draw_provenance_dict<'py>(
    py: Python<'py>,
    prov: &DrawProvenance,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("source_is_seeded", prov.source_is_seeded)?;
    d.set_item("seed", prov.seed)?;
    d.set_item("b_inference", prov.b_inference)?;
    d.set_item("b_tuning", prov.b_tuning)?;
    d.set_item(
        "rng_id",
        prov.source_is_seeded.then_some(spatial_core::RNG_ID),
    )?;
    Ok(d)
}

fn mesh_summary_dict<'py>(
    py: Python<'py>,
    summary: &DecayMeshSummary,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("calibration_status", summary.calibration_status.as_str())?;
    d.set_item("target_correlation", summary.target_correlation)?;
    d.set_item("colocation_fraction", summary.colocation_fraction)?;
    d.set_item("d_min_norm", summary.d_min_norm)?;
    d.set_item("diameter", summary.diameter)?;
    d.set_item("distance_units", summary.distance_units.as_str())?;
    d.set_item("rate_units", summary.rate_units.as_str())?;
    d.set_item("c0_norm", summary.c0_norm)?;
    d.set_item("c0_phys", summary.c0_phys)?;
    d.set_item("c_end_norm", summary.c_end_norm)?;
    d.set_item("c_end_phys", summary.c_end_phys)?;
    d.set_item("n_finite_points", summary.n_finite_points)?;
    d.set_item("include_exact_limit", summary.include_exact_limit)?;
    Ok(d)
}

fn endpoint_state_dict<'py>(
    py: Python<'py>,
    ep: &HalfLifeEndpointState,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("evaluated", ep.evaluated)?;
    d.set_item("bypass_reason", ep.bypass_reason.as_str())?;
    d.set_item("has_count", ep.has_count)?;
    d.set_item("exceedance_count", ep.exceedance_count)?;
    d.set_item("b_draws", ep.b_draws)?;
    d.set_item("pvalue", ep.pvalue)?;
    d.set_item("accepted", ep.accepted)?;
    d.set_item("bound_is_extreme", ep.bound_is_extreme)?;
    d.set_item("inf_from_overflow", ep.inf_from_overflow)?;
    d.set_item("endpoint_closed", ep.endpoint_closed)?;
    Ok(d)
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
    output: ScpcOutput,
    n: usize,
    k_use: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new_bound(py);
    result.set_item(
        "scpcstats",
        vec_to_pyarray2(py, output.scpcstats, k_use, 6)?,
    )?;
    match output.scpccvs {
        Some(cvs_data) => {
            result.set_item("scpccvs", vec_to_pyarray2(py, cvs_data, k_use, 4)?)?;
        }
        None => {
            result.set_item("scpccvs", py.None())?;
        }
    }
    result.set_item("wfin", vec_to_pyarray2(py, output.wfin, n, output.q + 1)?)?;
    result.set_item("critical_95", vec_to_pyarray1(py, output.critical_95))?;
    result.set_item("distance_scale", output.distance_scale)?;
    result.set_item("c0", output.c0)?;
    result.set_item("cmax", output.cmax)?;
    result.set_item("c_end", output.cmax)?;
    result.set_item("cv", output.cvfin)?;
    result.set_item("q", output.q)?;
    result.set_item("tied", output.tied)?;
    result.set_item("diameter", output.diameter)?;
    result.set_item("c0_norm", output.c0_norm)?;
    result.set_item("c_end_norm", output.c_end_norm)?;
    result.set_item("colocation_fraction", output.colocation_fraction)?;
    result.set_item("d_min_norm", output.d_min_norm)?;
    result.set_item("distance_units", output.distance_units.as_str())?;
    result.set_item("rate_units", output.rate_units.as_str())?;
    result.set_item(
        "mesh_rates_norm",
        vec_to_pyarray1(py, output.mesh_rates_norm),
    )?;
    result.set_item(
        "mesh_rates_phys",
        vec_to_pyarray1(py, output.mesh_rates_phys),
    )?;
    result.set_item("calibration_status", output.calibration_status.as_str())?;
    result.set_item(
        "basis_metadata",
        basis_metadata_dict(py, &output.basis_metadata)?,
    )?;
    result.set_item("mesh_summary", mesh_summary_dict(py, &output.mesh_summary)?)?;
    result.set_item("advisory_flags", output.advisory_flags.0)?;
    result.set_item("advisories", output.advisory_flags.labels())?;
    result.set_item("reject_95", output.reject_95)?;
    result.set_item("cv_loc_bracket", output.cv_loc_bracket.to_vec())?;
    result.set_item("worst_mesh_index_loc", output.worst_mesh_index_loc)?;
    result.set_item("worst_mesh_index_coef", output.worst_mesh_index_coef)?;
    Ok(result)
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

fn build_spur_i0_dict<'py>(
    py: Python<'py>,
    out: SpurI0Output,
    n_y: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new_bound(py);
    result.set_item("lr", vec_to_pyarray1(py, out.lr))?;
    result.set_item("pvalue", vec_to_pyarray1(py, out.pvalue))?;
    result.set_item("cvalue", vec_to_pyarray1(py, out.cvalue))?;
    result.set_item("best_tuning_power", out.best_tuning_power)?;
    result.set_item("reference_tuning_power", out.best_tuning_power)?;
    result.set_item("ha_param", out.ha_param)?;
    let n_rho = out.rho_grid.len();
    result.set_item(
        "pvalue_mat",
        vec_to_pyarray2(py, out.pvalue_mat, n_rho, n_y)?,
    )?;
    result.set_item("cvalue_mat", vec_to_pyarray2(py, out.cvalue_mat, n_rho, 3)?)?;
    result.set_item("rho_grid", vec_to_pyarray1(py, out.rho_grid))?;
    result.set_item("all_directions", out.all_directions)?;
    result.set_item("tied", out.tied)?;
    result.set_item("mesh_rates_norm", vec_to_pyarray1(py, out.mesh_rates_norm))?;
    result.set_item("mesh_rates_phys", vec_to_pyarray1(py, out.mesh_rates_phys))?;
    result.set_item("mesh_is_exact_limit", out.mesh_is_exact_limit)?;
    result.set_item(
        "mesh_exceedances",
        usize_vec_to_pyarray2(py, &out.mesh_exceedances, n_rho, n_y)?,
    )?;
    result.set_item(
        "max_exceedance_count",
        usize_vec_to_pyarray1(py, &out.max_exceedance_count)?,
    )?;
    result.set_item("reject_10", out.reject_10)?;
    result.set_item("reject_05", out.reject_05)?;
    result.set_item("reject_01", out.reject_01)?;
    result.set_item("worst_mesh_index", out.worst_mesh_index)?;
    result.set_item("alternative_strength", out.alternative_strength)?;
    result.set_item("reference_c_star_norm", out.reference_c_star_norm)?;
    result.set_item("reference_c_star_phys", out.reference_c_star_phys)?;
    result.set_item("reference_is_exact_limit", out.reference_is_exact_limit)?;
    result.set_item("calibration_status", out.calibration_status.as_str())?;
    result.set_item("tuning_status", out.tuning_status.as_str())?;
    result.set_item(
        "tuning_candidates_evaluated",
        out.tuning_candidates_evaluated,
    )?;
    result.set_item(
        "basis_metadata",
        basis_metadata_dict(py, &out.basis_metadata)?,
    )?;
    result.set_item(
        "draw_provenance",
        draw_provenance_dict(py, &out.draw_provenance)?,
    )?;
    result.set_item("diameter", out.mesh_summary.diameter)?;
    result.set_item("distance_units", out.mesh_summary.distance_units.as_str())?;
    result.set_item("rate_units", out.mesh_summary.rate_units.as_str())?;
    result.set_item("mesh_summary", mesh_summary_dict(py, &out.mesh_summary)?)?;
    result.set_item("advisory_flags", out.advisory_flags.0)?;
    result.set_item("advisories", out.advisory_flags.labels())?;
    Ok(result)
}

fn build_spur_i1_dict<'py>(py: Python<'py>, out: SpurI1Output) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new_bound(py);
    result.set_item("lr", vec_to_pyarray1(py, out.lr))?;
    result.set_item("pvalue", vec_to_pyarray1(py, out.pvalue))?;
    result.set_item("cvalue", vec_to_pyarray1(py, out.cvalue))?;
    result.set_item("best_tuning_power", out.best_tuning_power)?;
    result.set_item("reference_tuning_power", out.best_tuning_power)?;
    result.set_item("ha_param", out.ha_param)?;
    result.set_item("all_directions", out.all_directions)?;
    result.set_item("tied", out.tied)?;
    result.set_item(
        "exceedance_count",
        usize_vec_to_pyarray1(py, &out.exceedance_count)?,
    )?;
    result.set_item("reject_10", out.reject_10)?;
    result.set_item("reject_05", out.reject_05)?;
    result.set_item("reject_01", out.reject_01)?;
    result.set_item("alternative_strength", out.alternative_strength)?;
    result.set_item("c_ref_norm", out.c_ref_norm)?;
    result.set_item("c_ref_phys", out.c_ref_phys)?;
    result.set_item("c_a_norm", out.c_a_norm)?;
    result.set_item("c_a_phys", out.c_a_phys)?;
    result.set_item("achieved_avc", out.achieved_avc)?;
    result.set_item("alternative_is_exact_limit", out.alternative_is_exact_limit)?;
    result.set_item("calibration_status", out.calibration_status.as_str())?;
    result.set_item("tuning_status", out.tuning_status.as_str())?;
    result.set_item(
        "tuning_candidates_evaluated",
        out.tuning_candidates_evaluated,
    )?;
    result.set_item(
        "basis_metadata",
        basis_metadata_dict(py, &out.basis_metadata)?,
    )?;
    result.set_item(
        "draw_provenance",
        draw_provenance_dict(py, &out.draw_provenance)?,
    )?;
    result.set_item("diameter", out.diameter)?;
    result.set_item("distance_units", out.distance_units.as_str())?;
    result.set_item("rate_units", out.rate_units.as_str())?;
    result.set_item("advisory_flags", out.advisory_flags.0)?;
    result.set_item("advisories", out.advisory_flags.labels())?;
    Ok(result)
}

fn build_spur_halflife_dict<'py>(
    py: Python<'py>,
    out: SpurHalfLifeOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new_bound(py);
    result.set_item("ci_lower", out.ci_lower)?;
    result.set_item("ci_upper", out.ci_upper)?;
    result.set_item("max_dist", out.max_dist)?;
    result.set_item("pv_mat", vec_to_pyarray1(py, out.pv_mat))?;
    result.set_item("hl_grid_ho", vec_to_pyarray1(py, out.hl_grid_ho))?;
    result.set_item("components", out.components)?;
    result.set_item("all_directions", out.all_directions)?;
    result.set_item("tied", out.tied)?;
    result.set_item("status", out.status.as_str())?;
    result.set_item("level", out.level)?;
    result.set_item("distance_units", out.distance_units.as_str())?;
    result.set_item("quadrature_panels", out.quadrature_panels)?;
    result.set_item("quadrature_nodes", out.quadrature_nodes)?;
    result.set_item(
        "basis_metadata",
        basis_metadata_dict(py, &out.basis_metadata)?,
    )?;
    result.set_item(
        "draw_provenance",
        draw_provenance_dict(py, &out.draw_provenance)?,
    )?;
    result.set_item("exact_zero", endpoint_state_dict(py, &out.exact_zero)?)?;
    result.set_item("exact_inf", endpoint_state_dict(py, &out.exact_inf)?)?;
    result.set_item("exact_inf_accepted", out.exact_inf.accepted)?;
    result.set_item("upper_bound_is_inf", out.exact_inf.bound_is_extreme)?;

    let comp_list = PyList::empty_bound(py);
    for comp in &out.component_details {
        let d = PyDict::new_bound(py);
        d.set_item("t_lo", comp.t_lo)?;
        d.set_item("t_hi", comp.t_hi)?;
        d.set_item("h_lo_norm", comp.h_lo_norm)?;
        d.set_item("h_hi_norm", comp.h_hi_norm)?;
        d.set_item("h_lo_phys", comp.h_lo_phys)?;
        d.set_item("h_hi_phys", comp.h_hi_phys)?;
        d.set_item("lower_is_zero", comp.lower_is_zero)?;
        d.set_item("lower_closed", comp.lower_closed)?;
        d.set_item("upper_is_inf", comp.upper_is_inf)?;
        d.set_item("upper_inf_from_overflow", comp.upper_inf_from_overflow)?;
        d.set_item("upper_closed", comp.upper_closed)?;
        comp_list.append(d)?;
    }
    result.set_item("component_details", comp_list)?;

    let trace_list = PyList::empty_bound(py);
    for entry in &out.trace {
        let d = PyDict::new_bound(py);
        d.set_item("t", entry.t)?;
        d.set_item("h_norm", entry.h_norm)?;
        d.set_item("h_phys", entry.h_phys)?;
        d.set_item("exceedance_count", entry.exceedance_count)?;
        d.set_item("b_draws", entry.b_draws)?;
        d.set_item("pvalue", entry.pvalue)?;
        d.set_item("accepted", entry.accepted)?;
        d.set_item("stage", entry.stage.as_str())?;
        trace_list.append(d)?;
    }
    result.set_item("trace", trace_list)?;

    let bracket_list = PyList::empty_bound(py);
    for br in &out.brackets {
        let d = PyDict::new_bound(py);
        d.set_item("initial_t_lo", br.initial_t_lo)?;
        d.set_item("initial_t_hi", br.initial_t_hi)?;
        d.set_item("final_t_lo", br.final_t_lo)?;
        d.set_item("final_t_hi", br.final_t_hi)?;
        d.set_item("h_lo_norm", br.h_lo_norm)?;
        d.set_item("h_hi_norm", br.h_hi_norm)?;
        d.set_item("h_lo_phys", br.h_lo_phys)?;
        d.set_item("h_hi_phys", br.h_hi_phys)?;
        d.set_item("left_accepted", br.left_accepted)?;
        d.set_item("bisection_steps", br.bisection_steps)?;
        bracket_list.append(d)?;
    }
    result.set_item("brackets", bracket_list)?;
    result.set_item("advisory_flags", out.advisory_flags.0)?;
    result.set_item("advisories", out.advisory_flags.labels())?;
    Ok(result)
}

fn build_spur_halflife_point_dict<'py>(
    py: Python<'py>,
    out: SpurHalfLifePointOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new_bound(py);
    result.set_item("h0_norm", out.h0_norm)?;
    result.set_item("h0_phys", out.h0_phys)?;
    result.set_item("t0", out.t0)?;
    result.set_item("has_count", out.has_count)?;
    result.set_item("exceedance_count", out.exceedance_count)?;
    result.set_item("b_draws", out.b_draws)?;
    result.set_item("pvalue", out.pvalue)?;
    result.set_item("accepted", out.accepted)?;
    result.set_item("level", out.level)?;
    result.set_item("diameter", out.diameter)?;
    result.set_item("distance_units", out.distance_units.as_str())?;
    result.set_item("quadrature_panels", out.quadrature_panels)?;
    result.set_item("quadrature_nodes", out.quadrature_nodes)?;
    result.set_item(
        "basis_metadata",
        basis_metadata_dict(py, &out.basis_metadata)?,
    )?;
    result.set_item(
        "draw_provenance",
        draw_provenance_dict(py, &out.draw_provenance)?,
    )?;
    result.set_item("bypass_reason", out.bypass_reason.as_str())?;
    result.set_item("advisory_flags", out.advisory_flags.0)?;
    result.set_item("advisories", out.advisory_flags.labels())?;
    Ok(result)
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
            let b_tune = nrep_tune.unwrap_or(b_inf);
            Ok(PySpurDraws::Seeded {
                seed,
                b_inf,
                b_tune,
            })
        }
        (Some(d_obj), Some(t_obj)) => {
            let (inf, d_rows, b_inf) = extract_2d_row_major_f64(require_fn, kwargs, d_obj, "draws")?;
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
            Self::Seeded { seed, b } => HalfLifeDraws::Seeded {
                seed: *seed,
                b: *b,
            },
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
            let seed = seed.ok_or_else(|| {
                PyValueError::new_err("Supply a uint32 seed or explicit draws")
            })?;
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
            if xr != n {
                return Err(PyValueError::new_err(format!(
                    "x_in rows {xr} does not match coords rows {n}"
                )));
            }
            (Some(xv), xc)
        }
        None => (None, 0),
    };

    if is_i0 {
        let output = allow_threads_checked(py, || {
            let req = SpurV06Request {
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
                run_spur_i0_resid_v06(&req)
            } else {
                run_spur_i0_v06(&req)
            }
        })?
        .map_err(map_core_err)?;
        build_spur_i0_dict(py, output, n_y)
    } else {
        let output = allow_threads_checked(py, || {
            let req = SpurV06Request {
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
                run_spur_i1_resid_v06(&req)
            } else {
                run_spur_i1_v06(&req)
            }
        })?
        .map_err(map_core_err)?;
        build_spur_i1_dict(py, output)
    }
}

#[pyfunction]
#[pyo3(signature = (coords, y, q, nrep = None, nrep_tune = None, seed = None, draws = None, tuning_draws = None, latlong = false, nthreads = None))]
#[allow(clippy::too_many_arguments)]
fn run_spur_i0<'py>(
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
        true,
    )
}

#[pyfunction]
#[pyo3(signature = (coords, y, q, nrep = None, nrep_tune = None, seed = None, draws = None, tuning_draws = None, latlong = false, nthreads = None))]
#[allow(clippy::too_many_arguments)]
fn run_spur_i1<'py>(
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
        false,
    )
}

#[pyfunction]
#[pyo3(signature = (coords, y, x_in, q, nrep = None, nrep_tune = None, seed = None, draws = None, tuning_draws = None, latlong = false, nthreads = None))]
#[allow(clippy::too_many_arguments)]
fn run_spur_i0_resid<'py>(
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
        true,
    )
}

#[pyfunction]
#[pyo3(signature = (coords, y, x_in, q, nrep = None, nrep_tune = None, seed = None, draws = None, tuning_draws = None, latlong = false, nthreads = None))]
#[allow(clippy::too_many_arguments)]
fn run_spur_i1_resid<'py>(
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
        false,
    )
}

#[pyfunction]
#[pyo3(signature = (coords, y, q, nrep = None, seed = None, draws = None, level = 0.95, latlong = false, nthreads = None))]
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
    latlong: bool,
    nthreads: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let nthreads_usize = parse_nthreads(nthreads)?;
    let (require_fn, kwargs) = make_float64_kwargs(py)?;
    let (coords_vec, n, d, metric) = parse_coords(&require_fn, &kwargs, coords, latlong)?;
    let y_vec = extract_1d_f64(&require_fn, &kwargs, y, "y")?;
    if y_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "y length {} does not match coords rows {n}",
            y_vec.len()
        )));
    }
    let py_draws =
        resolve_py_halflife_draws(&require_fn, &kwargs, q, nrep, seed, draws.as_ref())?;
    let output = allow_threads_checked(py, || {
        run_spur_halflife_v06(&SpurHalfLifeV06Request {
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
    build_spur_halflife_dict(py, output)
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
    let nthreads_usize = parse_nthreads(nthreads)?;
    let (require_fn, kwargs) = make_float64_kwargs(py)?;
    let (coords_vec, n, d, metric) = parse_coords(&require_fn, &kwargs, coords, latlong)?;
    let y_vec = extract_1d_f64(&require_fn, &kwargs, y, "y")?;
    if y_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "y length {} does not match coords rows {n}",
            y_vec.len()
        )));
    }
    let py_draws =
        resolve_py_halflife_draws(&require_fn, &kwargs, q, nrep, seed, draws.as_ref())?;
    let output = allow_threads_checked(py, || {
        run_spur_halflife_point_in_units(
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
        run_spur_transform_detailed(&SpurTransformRequest {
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

    let result = PyDict::new_bound(py);
    if y_was_1d {
        result.set_item("transformed", vec_to_pyarray1(py, output.values))?;
    } else {
        result.set_item("transformed", vec_to_pyarray2(py, output.values, n, n_y)?)?;
    }
    result.set_item("whitening_rank", output.whitening_rank)?;
    result.set_item("isolated_rows", output.isolated_rows)?;
    Ok(result)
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
    if y_vec.len() != n {
        return Err(PyValueError::new_err(format!(
            "y length {} does not match coords rows {n}",
            y_vec.len()
        )));
    }
    let (x_vec, xr, k_x) = extract_2d_row_major_f64(&require_fn, &kwargs, x_in, "x_in")?;
    if xr != n {
        return Err(PyValueError::new_err(format!(
            "x_in rows {xr} does not match coords rows {n}"
        )));
    }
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
    if tr_rows != n {
        return Err(PyValueError::new_err(format!(
            "transform_vars rows {tr_rows} does not match coords rows {n}"
        )));
    }

    let output = allow_threads_checked(py, || {
        run_spur_pipeline_v06(&SpurPipelineV06Request {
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

    let result = PyDict::new_bound(py);
    result.set_item("i0", build_spur_i0_dict(py, output.i0, 1)?)?;
    result.set_item("i1", build_spur_i1_dict(py, output.i1)?)?;
    result.set_item("i0resid", build_spur_i0_dict(py, output.i0resid, 1)?)?;
    result.set_item("i1resid", build_spur_i1_dict(py, output.i1resid)?)?;
    result.set_item(
        "transformed_vars",
        vec_to_pyarray2(py, output.transformed_vars, n, n_tr)?,
    )?;
    result.set_item("whitening_rank", output.whitening_rank)?;
    Ok(result)
}

#[pyfunction]
fn build_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let info = PyDict::new_bound(py);
    info.set_item("version", spatial_core::VERSION)?;
    info.set_item("package_version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("spec_version", spatial_core::SPEC_VERSION)?;
    info.set_item("profile_id", spatial_core::PROFILE_ID)?;
    info.set_item("rng_id", spatial_core::RNG_ID)?;
    info.set_item("precision", "f64")?;
    info.set_item("earth_circumference_m", spatial_core::EARTH_CIRCUMFERENCE_M)?;
    info.set_item("os", std::env::consts::OS)?;
    info.set_item("arch", std::env::consts::ARCH)?;
    info.set_item("linalg_provider", spatial_core::linalg_provider())?;
    info.set_item("api_version", spatial_core::SCPC_API_VERSION)?;
    info.set_item("spur_api_version", spatial_core::SPUR_API_VERSION)?;
    Ok(info)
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
