"""Spatial persistence diagnostics, confidence sets, and transformations."""

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from importlib.resources import files

import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.typing import ArrayLike
from patsy import INTERCEPT, EvalEnvironment, ModelDesc, NAAction, PatsyError, dmatrices, dmatrix

from . import _native
from ._model import (
    FloatMatrix,
    canonical_coordinates,
    coefficient_bread,
    coordinate_axes,
    coordinate_columns,
    coordinates_from_frame,
    factor_codes,
    is_real_numeric_dtype,
    numeric_matrix,
    spatial_sites,
)
from .scpc import SCPCResult, _SampleResult, integer, native_info, real_float, scpc

TESTS = ("i0", "i1", "i0resid", "i1resid")


@dataclass(frozen=True)
class Simulation:
    q: int
    requested_draws: int
    inference_draws: int
    tuning_draws: int
    seed: int | None
    rng_id: str | None = None


@dataclass(frozen=True)
class TestResult(_SampleResult):
    test: str
    lr: float
    pvalue: float
    cvalue: FloatMatrix
    ha_param: float
    best_tuning_power: float | None
    tied: bool
    all_directions: bool
    simulation: Simulation
    observations: pd.Index
    coordinate_units: str
    normalization: str
    execution: dict
    null_grid: FloatMatrix | None = None
    null_pvalues: FloatMatrix | None = None
    cvalue_mat: FloatMatrix | None = None
    reference_tuning_power: float | None = None
    exceedance_count: int | None = None
    reject_10: bool = False
    reject_05: bool = False
    reject_01: bool = False
    alternative_strength: float = 0.0
    calibration_status: str = "finite_grid"
    tuning_status: str = "not_applicable"
    tuning_candidates_evaluated: int = 0
    tuning_evaluations: tuple[tuple[float, float], ...] = ()
    basis_metadata: dict = field(default_factory=dict)
    draw_provenance: dict = field(default_factory=dict)
    advisory_flags: int = 0
    advisories: tuple[str, ...] = ()
    diameter: float = 0.0
    distance_units: str = "input_units"
    rate_units: str = "1/input_units"
    statistic_normalization: str = "unit_trace"
    mesh_rates_norm: FloatMatrix | None = None
    mesh_rates_phys: FloatMatrix | None = None
    mesh_is_exact_limit: tuple[bool, ...] = ()
    mesh_exceedances: tuple[int, ...] = ()
    worst_mesh_index: int | None = None
    reference_c_star_norm: float | None = None
    reference_c_star_phys: float | None = None
    reference_is_exact_limit: bool | None = None
    mesh_summary: dict = field(default_factory=dict)
    c_ref_norm: float | None = None
    c_ref_phys: float | None = None
    c_a_norm: float | None = None
    c_a_phys: float | None = None
    achieved_avc: float | None = None
    alternative_is_exact_limit: bool | None = None
    sites: pd.Index | None = None

    def __repr__(self) -> str:
        return (
            f"TestResult(test={self.test!r}, lr={self.lr:.4f}, "
            f"pvalue={self.pvalue:.4g}, q={self.simulation.q})"
        )

    def summary(self) -> str:
        stat_name = "LFUR" if self.test.startswith("i1") else "LFST"
        lines = [
            f"Spatial {self.test.upper()} Test Results (q={self.simulation.q}, backend=rust)",
            "-" * 45,
            f"Test Statistic ({stat_name}):  {self.lr:9.4f}",
            f"P-value:                {self.pvalue:9.4f}",
            f"CV 1%:                  {self.cvalue[0]:9.4f}",
            f"CV 5%:                  {self.cvalue[1]:9.4f}",
            f"CV 10%:                 {self.cvalue[2]:9.4f}",
            f"Calibration / Tuning:   {self.calibration_status} / {self.tuning_status}",
            "-" * 45,
        ]
        return "\n".join(lines)


@dataclass(frozen=True)
class HalfLifeResult(_SampleResult):
    ci_lower: float
    ci_upper: float
    max_dist: float
    level: float
    normdist: bool
    distance_units: str
    pv_mat: FloatMatrix
    hl_grid: FloatMatrix
    components: FloatMatrix
    tied: bool
    all_directions: bool
    simulation: Simulation
    observations: pd.Index
    execution: dict
    status: str = "heuristic_complete"
    quadrature_panels: int = 0
    quadrature_nodes: int = 0
    basis_metadata: dict = field(default_factory=dict)
    draw_provenance: dict = field(default_factory=dict)
    exact_zero: dict = field(default_factory=dict)
    exact_inf: dict = field(default_factory=dict)
    exact_inf_accepted: bool = False
    upper_bound_is_inf: bool = False
    component_details: tuple[dict, ...] = ()
    trace: tuple[dict, ...] = ()
    brackets: tuple[dict, ...] = ()
    advisory_flags: int = 0
    advisories: tuple[str, ...] = ()
    sites: pd.Index | None = None

    def __repr__(self) -> str:
        return (
            f"HalfLifeResult(level={self.level:g}, ci=({self.ci_lower:.4g}, {self.ci_upper:.4g}), "
            f"q={self.simulation.q}, normdist={self.normdist}, status={self.status!r})"
        )

    def summary(self) -> str:
        units = "sample diameters" if self.normdist else self.distance_units
        lines = [
            (
                f"{self.level:g}% spatial half-life detected numerical confidence set "
                f"({units}; status={self.status})"
            )
        ]
        if self.component_details:
            for comp in self.component_details:
                lo = comp["h_lo_norm"] if self.normdist else comp["h_lo_phys"]
                hi = comp["h_hi_norm"] if self.normdist else comp["h_hi_phys"]
                lbr = "[" if comp["lower_closed"] else "("
                rbr = "]" if comp["upper_closed"] else ")"
                lines.append(f"{lbr}{lo:.6g}, {hi:.6g}{rbr}")
        elif self.components.size:
            lines.extend(f"[{lo:.6g}, {hi:.6g}]" for lo, hi in self.components)
        else:
            lines.append("Empty confidence set")
        if "endpoint_resolution_limit" in self.advisories:
            lines.append(
                "Note: Numerical bracket reaches an extreme boundary where the exact endpoint "
                "null was rejected."
            )
        lines.append(f"Max distance in sample {self.max_dist:.6g} {self.distance_units}")
        return "\n".join(lines)


@dataclass(frozen=True)
class HalfLifePointResult:
    h0_norm: float
    h0_phys: float
    t0: float
    has_count: bool
    exceedance_count: int | None
    b_draws: int
    pvalue: float
    accepted: bool
    level: float
    normdist: bool
    diameter: float
    distance_units: str
    quadrature_panels: int
    quadrature_nodes: int
    basis_metadata: dict
    draw_provenance: dict
    bypass_reason: str
    advisory_flags: int
    advisories: tuple[str, ...]
    simulation: Simulation
    observations: pd.Index
    execution: dict
    sites: pd.Index | None = None

    @property
    def n_obs(self) -> int:
        return len(self.observations)

    @property
    def n_sites(self) -> int:
        return len(self.sites) if self.sites is not None else len(self.observations)

    def __repr__(self) -> str:
        h0 = self.h0_norm if self.normdist else self.h0_phys
        return (
            f"HalfLifePointResult(h0={h0:.4g}, pvalue={self.pvalue:.4g}, "
            f"accepted={self.accepted}, level={self.level:g})"
        )


@dataclass(frozen=True)
class PipelineResult:
    tests: dict[str, TestResult]
    levels: SCPCResult
    transformed: SCPCResult
    transformed_data: pd.DataFrame
    whitening_rank: int = 0
    n_obs: int = 0
    n_excluded: int = 0
    observations: pd.Index | None = None

    def summary(self) -> str:
        diagnostics = pd.Series({name: result.pvalue for name, result in self.tests.items()})
        return (
            f"SPUR diagnostic p-values (n={self.n_obs}, excluded={self.n_excluded}, "
            f"whitening_rank={self.whitening_rank})\n{diagnostics.to_string()}\n\n"
            f"Levels\n{self.levels.summary()}\n\nTransformed\n{self.transformed.summary()}"
        )

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"PipelineResult(n_obs={self.n_obs}, n_excluded={self.n_excluded}, "
            f"whitening_rank={self.whitening_rank}, tests={list(self.tests)})"
        )


def _simulation_options(q, nrep, nrep_tune, seed, draws, tuning_draws, *, tune, rng_id=None):
    q = integer(q, "q", 2)
    inference = tuning = None
    b_tune = 0
    if draws is None:
        if tuning_draws is not None:
            raise ValueError("Supply both inference and tuning draws for a diagnostic")
        if seed is None:
            raise ValueError(
                "seed=None is unsupported in 0.6.0; supply an integer seed in [0, 2**32 - 1] "
                "or explicit draws"
            )
        seed = integer(seed, "seed", 0, 2**32 - 1)
        nrep = 100_000 if nrep is None else integer(nrep, "nrep", 1)
        if tune:
            b_tune = 100_000 if nrep_tune is None else integer(nrep_tune, "nrep_tune", 19)
    else:
        inference = numeric_matrix(draws, "Inference draws")
        if inference.shape[0] != q:
            raise ValueError("Inference draws must have shape (q, nrep)")
        if nrep is not None and integer(nrep, "nrep", 1) != inference.shape[1]:
            raise ValueError("nrep does not match the supplied draws")
        nrep = inference.shape[1]
        seed = rng_id = None
        if tune:
            if tuning_draws is None:
                raise ValueError("Diagnostics require a separate tuning draw block")
            tuning = numeric_matrix(tuning_draws, "Tuning draws")
            if tuning.shape[0] != q:
                raise ValueError("Tuning draws must have q rows")
            if nrep_tune is not None and integer(nrep_tune, "nrep_tune", 19) != tuning.shape[1]:
                raise ValueError("nrep_tune does not match the supplied tuning_draws")
            b_tune = tuning.shape[1]
        elif tuning_draws is not None:
            raise ValueError("Half-life uses one supplied draw block")
    options = {"nrep": nrep, "seed": seed, "draws": inference}
    if tune:
        options.update(nrep_tune=b_tune, tuning_draws=tuning)
    return Simulation(q, nrep, nrep, b_tune, seed, rng_id), options


def _coordinates(frame, lon, lat, coords_euclidean):
    columns = coordinate_columns(lon, lat, coords_euclidean)
    geographic = lon is not None
    return canonical_coordinates(coordinates_from_frame(frame, columns), geographic), geographic


def _spur_sites(data, sample, lon, lat, coords_euclidean, cluster):
    columns = coordinate_columns(lon, lat, coords_euclidean)
    geographic = lon is not None
    coordinates = coordinates_from_frame(sample, columns)
    labels = None
    if isinstance(cluster, str):
        if cluster not in sample:
            raise ValueError(f"Spatial cluster column {cluster!r} is missing")
        labels = sample[cluster]
    elif isinstance(cluster, (bytes, bytearray)):
        raise TypeError("cluster must be a column name or a sequence of site labels")
    elif cluster is not None:
        if not isinstance(cluster, (Sequence, pd.Index, pd.Series, np.ndarray)):
            raise TypeError("cluster must be a column name or a sequence of site labels")
        if np.ndim(cluster) != 1:
            raise ValueError("Spatial cluster must be a one-dimensional vector of site labels")
        if len(cluster) != len(data):
            raise ValueError("Cluster labels must have one entry per row of data")
        if sample is data:
            labels = cluster
        else:
            pos = data.index.get_indexer(sample.index)
            labels = (
                cluster.iloc[pos] if isinstance(cluster, pd.Series) else pd.Index(cluster).take(pos)
            )
    return spatial_sites(coordinates, sample.index, labels, geographic)


def _complete_coordinate_mask(data, columns):
    mask = np.ones(len(data), dtype=bool)
    for values in coordinate_axes(data, columns, allow_missing=True):
        mask &= ~np.isnan(values)
    return mask


def _require_dataframe(data: pd.DataFrame) -> None:
    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("data must be a pandas DataFrame with unique columns")


def _coerce_masked_columns(data: pd.DataFrame) -> pd.DataFrame:
    out = data.copy(deep=False)
    for col in out.columns:
        series = out[col]
        if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) and is_real_numeric_dtype(
            series
        ):
            out[col] = series.to_numpy(dtype=float, na_value=np.nan)
    return out


def _warn_spur_inference(
    q: int,
    nrep: int,
    tests: Sequence[TestResult],
    *,
    level: float | None = None,
    all_directions: bool = False,
    advisories: Sequence[str] = (),
) -> None:
    notes = []
    merged = set(advisories)
    for t in tests:
        merged.update(t.advisories)
    all_directions = (
        all_directions
        or ("all_positive_directions" in merged)
        or any(t.all_directions for t in tests)
    )
    if q >= 40 or "large_q" in merged or all_directions:
        scope = " uses all positive directions and" if all_directions else ""
        notes.append(
            f"q={q}{scope} retains higher spatial frequencies. "
            "Results can be sensitive to local noise."
        )
    if level is None:
        unattainable = [f"{alpha}%" for alpha in (1, 5, 10) if nrep + 1 < 100 // alpha]
        if unattainable:
            notes.append(
                f"With nrep={nrep}, the minimum p-value is {1 / (nrep + 1):.4g}. "
                f"Rejection is unattainable at {', '.join(unattainable)}."
            )
        for test in tests:
            if "low_tuning_power" in test.advisories and test.best_tuning_power is not None:
                notes.append(
                    f"{test.test} did not reach the 50% tuning target. "
                    f"The best estimated power was {test.best_tuning_power:.1%}."
                )
    else:
        if q <= 5:
            notes.append(f"q={q} provides few spatial contrasts for estimating the half-life.")
        if nrep / (nrep + 1) < level / 100:
            notes.append(
                f"With nrep={nrep}, the minimum p-value is {1 / (nrep + 1):.4g}. "
                f"The {level:g}% confidence set necessarily covers [0, infinity]."
            )
        if "endpoint_resolution_limit" in merged:
            notes.append(
                "Numeric bracket reaches an extreme boundary where the exact endpoint null "
                "was rejected."
            )
    if "uninformative_within_profile" in merged:
        notes.append(
            "Model covariance is numerically indistinguishable under this profile; "
            "results reflect conservative full-domain behavior."
        )
    if notes:
        warnings.warn(" ".join(notes), UserWarning, stacklevel=3)


def _diagnostic(test, native, sim, rows, geographic, execution, *, sites=None):
    result = native.copy()
    if "rho_grid" in result:
        result["null_grid"] = result.pop("rho_grid")
        result["null_pvalues"] = result.pop("pvalue_mat")
        result["exceedance_count"] = result.pop("max_exceedance_count")
        mesh_exceedances = result["mesh_exceedances"]
        result["mesh_exceedances"] = (
            () if mesh_exceedances is None else tuple(map(int, mesh_exceedances[:, 0]))
        )
        result["mesh_is_exact_limit"] = tuple(result["mesh_is_exact_limit"])
        result["worst_mesh_index"] = result["worst_mesh_index"][0]
    exceedances = result["exceedance_count"]
    result["exceedance_count"] = None if exceedances is None else int(exceedances[0])
    for name in ("lr", "pvalue"):
        result[name] = float(result[name][0])
    for name in ("reject_10", "reject_05", "reject_01"):
        result[name] = result[name][0]
    result["advisories"] = tuple(result["advisories"])
    result["tuning_evaluations"] = tuple(result["tuning_evaluations"])
    return TestResult(
        test=test,
        simulation=sim,
        observations=rows.copy(),
        sites=rows.copy() if sites is None else sites.copy(),
        coordinate_units="meters" if geographic else "coordinate units",
        normalization="sample diameter",
        execution=execution,
        **result,
    )


def _response(data, column):
    if column not in data or not is_real_numeric_dtype(data[column]):
        raise ValueError(f"Response {column!r} must name a numeric column")
    values = data[column].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError(f"Response {column!r} contains missing or non-finite values")
    return values


def _formula_design(formula, data, environment, *, require_full_rank: bool = True):
    _require_dataframe(data)
    if not data.index.is_unique:
        raise ValueError("Use a unique index to identify fitted regression rows")
    if isinstance(formula, str) and re.search(r"\boffset\s*\(", formula):
        raise ValueError("SPUR does not support regression offsets")
    prepared = _coerce_masked_columns(data)
    # Keep the design and its term slices together across Statsmodels versions.
    try:
        response, design = dmatrices(
            formula, prepared, eval_env=environment, return_type="dataframe"
        )
    except PatsyError as exc:
        raise ValueError(f"Invalid SPUR formula: {exc}") from exc
    if len(design) == 0:
        raise ValueError("SPUR formula has no complete finite observations")
    if response.shape[1] != 1 or not np.isfinite(response.to_numpy()).all():
        raise ValueError("SPUR requires one finite numeric response")
    x = numeric_matrix(design, "Fitted SPUR design")
    if require_full_rank:
        coefficient_bread(x, tuple(design.columns))
    return response.iloc[:, 0], design, data.loc[design.index]


def _explicit_design(
    response_col: str,
    design: Sequence[str] | pd.DataFrame | ArrayLike,
    data: pd.DataFrame,
) -> tuple[FloatMatrix, FloatMatrix]:
    if not isinstance(response_col, str) or not response_col.strip() or "~" in response_col:
        raise ValueError("When design is supplied, pass the response column name without '~'")
    y = _response(data, response_col.strip())
    if isinstance(design, (str, bytes, bytearray)):
        raise TypeError("design must be a sequence of column names, a DataFrame, or a 2D array")
    if isinstance(design, (Sequence, pd.Index)) and all(isinstance(col, str) for col in design):
        columns = tuple(design)
        missing = next((col for col in columns if col not in data), None)
        if missing is not None:
            raise ValueError(f"Design column {missing!r} is missing")
        cols = [np.ones(len(data), dtype=float)]
        for col in columns:
            series = data[col]
            if not is_real_numeric_dtype(series):
                raise ValueError(f"Design column {col!r} must be numeric")
            values = series.to_numpy(dtype=float, na_value=np.nan)
            if not np.isfinite(values).all():
                raise ValueError(f"Design column {col!r} contains missing or non-finite values")
            cols.append(values)
        x = np.column_stack(cols)
    else:
        if isinstance(design, pd.DataFrame):
            if len(design) != len(data):
                raise ValueError("design rows must match data rows")
            if not design.index.equals(data.index):
                if (
                    design.index.isna().any()
                    or data.index.isna().any()
                    or not data.index.is_unique
                    or not design.index.is_unique
                ):
                    raise ValueError("Residual design index does not match data index")
                pos = design.index.get_indexer(data.index)
                if (pos < 0).any():
                    raise ValueError("Residual design index does not match data index")
                design = design.iloc[pos]
        x = numeric_matrix(design, "Residual design")
    if len(x) != len(data):
        raise ValueError("design rows must match data rows")
    return y, x


def spurtest(
    formula: str,
    data: pd.DataFrame,
    *,
    test: str,
    lon: str | None = None,
    lat: str | None = None,
    coords_euclidean: Sequence[str] | None = None,
    design: Sequence[str] | pd.DataFrame | ArrayLike | None = None,
    cluster: str | Sequence | None = None,
    q: int = 15,
    nrep: int | None = None,
    nrep_tune: int | None = None,
    seed: int = 42,
    draws: ArrayLike | None = None,
    tuning_draws: ArrayLike | None = None,
    backend: str | None = None,
    nthreads: int | None = None,
    _environment=None,
) -> TestResult:
    if test not in TESTS:
        raise ValueError("test must be i0, i1, i0resid, or i1resid")
    _require_dataframe(data)
    execution = native_info(backend, nthreads)
    q = integer(q, "q", 2)
    if test.endswith("resid"):
        if design is not None:
            sample = data
            model_inputs = _explicit_design(formula, design, data)
        else:
            environment = _environment or EvalEnvironment.capture(1)
            response, design_frame, sample = _formula_design(
                formula, data, environment, require_full_rank=False
            )
            model_inputs = (response.to_numpy(), design_frame.to_numpy())
    else:
        if design is not None:
            raise ValueError("design is only supported for residual tests (i0resid, i1resid)")
        sample = data
        column, _, rhs = formula.partition("~")
        if rhs.strip() not in ("", "1"):
            raise ValueError("Levels diagnostics take one response column")
        model_inputs = (_response(data, column.strip()),)
    sites = _spur_sites(data, sample, lon, lat, coords_euclidean, cluster)
    if q >= len(sites.ids):
        raise ValueError("q exceeds the available spatial or residual degrees of freedom")
    sim, draw_options = _simulation_options(
        q, nrep, nrep_tune, seed, draws, tuning_draws, tune=True, rng_id=execution.get("rng_id")
    )
    compute = {
        "i0": _native.run_spur_i0,
        "i1": _native.run_spur_i1,
        "i0resid": _native.run_spur_i0_resid,
        "i1resid": _native.run_spur_i1_resid,
    }[test]
    result = compute(
        sites.coordinates,
        *model_inputs,
        sim.q,
        latlong=sites.geographic,
        nthreads=execution["nthreads_requested"],
        cluster_id=sites.membership,
        **draw_options,
    )
    out = _diagnostic(test, result, sim, sample.index, sites.geographic, execution, sites=sites.ids)
    _warn_spur_inference(sim.q, sim.inference_draws, [out])
    return out


def spurtest_i0(var: str, data: pd.DataFrame, **kwargs) -> TestResult:
    return spurtest(var, data, test="i0", **kwargs)


def spurtest_i1(var: str, data: pd.DataFrame, **kwargs) -> TestResult:
    return spurtest(var, data, test="i1", **kwargs)


def spurtest_i0resid(formula: str, data: pd.DataFrame, **kwargs) -> TestResult:
    return spurtest(
        formula, data, test="i0resid", _environment=EvalEnvironment.capture(1), **kwargs
    )


def spurtest_i1resid(formula: str, data: pd.DataFrame, **kwargs) -> TestResult:
    return spurtest(
        formula, data, test="i1resid", _environment=EvalEnvironment.capture(1), **kwargs
    )


def _scale_component_details(details: Sequence[dict], normdist: bool) -> tuple[dict, ...]:
    out = []
    for item in details:
        copied = dict(item)
        copied["scaled_lo"] = copied["h_lo_norm"] if normdist else copied["h_lo_phys"]
        copied["scaled_hi"] = copied["h_hi_norm"] if normdist else copied["h_hi_phys"]
        out.append(copied)
    return tuple(out)


def _halflife(
    var, data, spatial, cluster, q, nrep, level, normdist, seed, draws, runtime, *, h0_args=()
):
    _require_dataframe(data)
    if not isinstance(normdist, (bool, np.bool_)):
        raise TypeError("normdist must be a boolean")
    normdist = bool(normdist)
    if h0_args:
        (value,) = h0_args
        if isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
            raise TypeError("h0 must be a real number in [0, +infinity]")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("h0 must be a real number in [0, +infinity]") from exc
        if np.isnan(value) or value < 0.0:
            raise ValueError("h0 must be in [0, +infinity]")
        h0_args = (value,)
    execution = native_info(*runtime)
    q = integer(q, "q", 2, 100)
    level = real_float(level, "level", gt=0.0, lt=100.0)
    sites = _spur_sites(data, data, *spatial, cluster)
    if q >= len(sites.ids):
        raise ValueError("q must be smaller than the number of spatial sites")
    sim, draw_options = _simulation_options(
        q, nrep, None, seed, draws, None, tune=False, rng_id=execution.get("rng_id")
    )
    compute = _native.run_spur_halflife_point if h0_args else _native.run_spur_halflife
    out = compute(
        sites.coordinates,
        _response(data, var),
        q,
        *h0_args,
        level=level / 100,
        normdist=normdist,
        latlong=sites.geographic,
        nthreads=execution["nthreads_requested"],
        cluster_id=sites.membership,
        **draw_options,
    )
    out.update(
        level=level,
        normdist=normdist,
        simulation=sim,
        execution=execution,
        sites=sites.ids.copy(),
    )
    return out


def spurhalflife(
    var: str,
    data: pd.DataFrame,
    *,
    lon: str | None = None,
    lat: str | None = None,
    coords_euclidean: Sequence[str] | None = None,
    cluster: str | Sequence | None = None,
    q: int = 15,
    nrep: int | None = None,
    level: float = 95,
    normdist: bool = False,
    seed: int = 42,
    draws: ArrayLike | None = None,
    backend: str | None = None,
    nthreads: int | None = None,
) -> HalfLifeResult:
    spatial = (lon, lat, coords_euclidean)
    runtime = (backend, nthreads)
    out = _halflife(var, data, spatial, cluster, q, nrep, level, normdist, seed, draws, runtime)
    sim = out["simulation"]
    _warn_spur_inference(
        sim.q,
        sim.inference_draws,
        [],
        level=out["level"],
        all_directions=out["all_directions"],
        advisories=out["advisories"],
    )
    out["hl_grid"] = out.pop("hl_grid_ho")
    out["components"] = np.asarray(out["components"], dtype=float).reshape(-1, 2)
    out["component_details"] = _scale_component_details(out["component_details"], out["normdist"])
    out["trace"] = tuple(out["trace"])
    out["brackets"] = tuple(out["brackets"])
    out["advisories"] = tuple(out["advisories"])
    return HalfLifeResult(observations=data.index.copy(), **out)


def spurhalflife_point(
    var: str,
    data: pd.DataFrame,
    h0: float,
    *,
    lon: str | None = None,
    lat: str | None = None,
    coords_euclidean: Sequence[str] | None = None,
    cluster: str | Sequence | None = None,
    q: int = 15,
    nrep: int | None = None,
    level: float = 95,
    normdist: bool = False,
    seed: int = 42,
    draws: ArrayLike | None = None,
    backend: str | None = None,
    nthreads: int | None = None,
) -> HalfLifePointResult:
    spatial = (lon, lat, coords_euclidean)
    runtime = (backend, nthreads)
    out = _halflife(
        var, data, spatial, cluster, q, nrep, level, normdist, seed, draws, runtime, h0_args=(h0,)
    )
    sim = out["simulation"]
    _warn_spur_inference(
        sim.q,
        sim.inference_draws,
        [],
        level=out["level"],
        all_directions=bool(out["basis_metadata"]["all_positive_directions_used"]),
        advisories=out["advisories"],
    )
    out["advisories"] = tuple(out["advisories"])
    return HalfLifePointResult(observations=data.index.copy(), **out)


class _TransformNAAction(NAAction):
    def __init__(self, row_positions: np.ndarray):
        super().__init__()
        self.row_positions = row_positions

    def handle_NA(self, values, is_NAs, origins):
        # Filter positions alongside the factors while preserving their pandas labels.
        filtered = super().handle_NA(
            [*values, self.row_positions],
            [*is_NAs, np.zeros(len(self.row_positions), dtype=bool)],
            [*origins, None],
        )
        self.row_positions = filtered.pop()
        return filtered


def _transform_inputs(
    formula: str | Sequence[str],
    data: pd.DataFrame,
    row_positions: np.ndarray,
    environment: EvalEnvironment,
) -> tuple[tuple[str, ...], pd.DataFrame]:
    if isinstance(formula, str):
        stripped = formula.strip()
        if stripped in data:
            columns = (stripped,)
        elif "~" not in formula and all(
            part.strip() in data for part in formula.split("+") if part.strip()
        ):
            columns = tuple(part.strip() for part in formula.split("+") if part.strip())
        else:
            if re.search(r"\boffset\s*\(", formula):
                raise ValueError("SPUR transformation does not support offsets")
            work = _coerce_masked_columns(data)
            try:
                desc = ModelDesc.from_formula(formula)
                na_action = _TransformNAAction(row_positions)
                options = {
                    "eval_env": environment,
                    "return_type": "dataframe",
                    "NA_action": na_action,
                }
                matrices = (
                    dmatrices(desc, work, **options)
                    if desc.lhs_termlist
                    else (dmatrix(desc, work, **options),)
                )
            except PatsyError as exc:
                raise ValueError(f"Invalid SPUR transformation formula: {exc}") from exc
            designs = []
            for matrix in matrices:
                intercept = matrix.design_info.term_slices.get(INTERCEPT)
                designs.append(
                    matrix if intercept is None else matrix.drop(columns=matrix.columns[intercept])
                )
            design = pd.concat(designs, axis=1)
            if design.shape[1] == 0:
                raise ValueError("Supply at least one response variable to transform")
            design.index = na_action.row_positions
            return tuple(design.columns), design
    else:
        columns = tuple(formula)
    if not columns or not all(isinstance(col, str) for col in columns):
        raise ValueError("Supply distinct response columns")
    if (missing := next((col for col in columns if col not in data), None)) is not None:
        raise ValueError(f"Response {missing!r} must name a numeric column")
    selected = {}
    for col in columns:
        series = data[col]
        if not is_real_numeric_dtype(series):
            raise ValueError(f"Response {col!r} must name a numeric column")
        selected[col] = series.to_numpy(dtype=float, na_value=np.nan)
    return columns, pd.DataFrame(selected, index=row_positions)


def spurtransform(
    formula: str | Sequence[str],
    data: pd.DataFrame,
    *,
    lon: str | None = None,
    lat: str | None = None,
    coords_euclidean: Sequence[str] | None = None,
    prefix: str = "h_",
    transformation: str = "lbmgls",
    radius: float | None = None,
    clustvar: str | None = None,
    replace: bool = False,
    backend: str | None = None,
    nthreads: int | None = None,
) -> pd.DataFrame:
    _require_dataframe(data)
    if not isinstance(replace, (bool, np.bool_)):
        raise TypeError("replace must be a boolean")
    replace = bool(replace)
    if not isinstance(prefix, str) or not prefix:
        raise ValueError("Supply a nonempty string output prefix")
    execution = native_info(backend, nthreads)
    if transformation not in {"lbmgls", "nn", "iso", "cluster"}:
        raise ValueError("transformation must be lbmgls, nn, iso, or cluster")
    if (transformation == "iso") != (radius is not None):
        raise ValueError("Supply radius only for the ISO transformation")
    if (transformation == "cluster") != (clustvar is not None):
        raise ValueError("Supply clustvar only for the cluster transformation")
    if transformation == "cluster" and any(val is not None for val in (lon, lat, coords_euclidean)):
        raise ValueError("Do not supply spatial coordinates for the cluster transformation")
    if radius is not None:
        radius = real_float(radius, "radius", gt=0.0)

    if clustvar is None:
        coord_cols = coordinate_columns(lon, lat, coords_euclidean)
        geographic = lon is not None
        spatial_mask = _complete_coordinate_mask(data, coord_cols)
        min_rows = 2
        sample_error = "SPUR transformation requires at least 2 complete observations"
    else:
        if not isinstance(clustvar, str) or clustvar not in data:
            raise ValueError(f"Spatial cluster column {clustvar!r} is missing")
        geographic = False
        spatial_mask = ~data[clustvar].isna().to_numpy()
        min_rows = 1
        sample_error = "Cluster transformation requires at least 1 complete observation"

    sample_rows = np.flatnonzero(spatial_mask)
    if len(sample_rows) < min_rows:
        raise ValueError(sample_error)
    columns, selected = _transform_inputs(
        formula, data.loc[spatial_mask], sample_rows, EvalEnvironment.capture(1)
    )
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Supply distinct response columns and a nonempty output prefix")
    outputs = [prefix + name for name in columns]
    if not replace and any(name in data for name in outputs):
        raise ValueError("The requested output columns already exist")

    resp_raw = selected.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(resp_raw).any():
        raise ValueError("Response contains non-finite values")
    complete = ~np.isnan(resp_raw).any(axis=1)
    valid_rows = selected.index[complete].to_numpy()
    if len(valid_rows) < min_rows:
        raise ValueError(sample_error)

    if clustvar is None:
        coords = canonical_coordinates(
            coordinates_from_frame(data.iloc[valid_rows], coord_cols), geographic
        )
        groups = None
    else:
        coords = None
        groups, _ = factor_codes(data[clustvar].iloc[valid_rows], "Spatial cluster")

    native = _native.run_spur_transform(
        transformation,
        len(valid_rows),
        np.ascontiguousarray(resp_raw[complete]),
        coords=coords,
        latlong=geographic,
        radius=radius,
        cluster_id=groups,
        nthreads=execution["nthreads_requested"],
    )
    result = native["transformed"]
    padded = np.full((len(data), len(outputs)), np.nan, dtype=float)
    padded[valid_rows] = result
    out = data.copy()
    for name, col in zip(outputs, padded.T, strict=True):
        out[name] = col
    isolated = [int(valid_rows[idx]) for idx in native["isolated_rows"]]
    out.attrs["spatial_spur"] = {
        "transformation": transformation,
        "whitening_rank": native["whitening_rank"],
        "isolated_rows": isolated,
        "isolated_count": len(isolated),
        "n_obs": len(valid_rows),
        "n_excluded": len(data) - len(valid_rows),
        "distance_units": native.get("distance_units", "meters" if geographic else "input_units"),
        "execution": execution,
    }
    return out


def spur(
    formula: str,
    data: pd.DataFrame,
    *,
    lon: str | None = None,
    lat: str | None = None,
    coords_euclidean: Sequence[str] | None = None,
    q: int = 15,
    nrep: int | None = None,
    nrep_tune: int | None = None,
    seed: int = 42,
    draws: ArrayLike | None = None,
    tuning_draws: ArrayLike | None = None,
    avc: float = 0.03,
    uncond: bool = False,
    cvs: bool = False,
    method: str = "auto",
    large_n_seed: int = 1,
    backend: str | None = None,
    nthreads: int | None = None,
) -> PipelineResult:
    _require_dataframe(data)
    execution = native_info(backend, nthreads)
    avc = real_float(avc, "avc", gt=0.0, lt=1.0)
    coord_cols = coordinate_columns(lon, lat, coords_euclidean)
    coord_sample = data.loc[_complete_coordinate_mask(data, coord_cols)]
    response, design, sample = _formula_design(formula, coord_sample, EvalEnvironment.capture(1))
    y, x = response.to_numpy(), design.to_numpy()
    const_cols = [j for j in range(x.shape[1]) if x[0, j] != 0.0 and np.all(x[:, j] == x[0, j])]
    if len(const_cols) != 1 or x.shape[1] < 2:
        raise ValueError(
            "The combined SPUR workflow requires one explicit, separable nonzero constant column "
            "and at least one slope regressor; refit with an intercept and explicit contrasts."
        )
    const_col = const_cols[0]
    regressors = [i for i in range(x.shape[1]) if i != const_col]
    coords, geographic = _coordinates(sample, lon, lat, coords_euclidean)
    if integer(q, "q", 2) > len(coords) - x.shape[1]:
        raise ValueError("q exceeds the residual degrees of freedom")
    sim, draw_options = _simulation_options(
        q, nrep, nrep_tune, seed, draws, tuning_draws, tune=True, rng_id=execution.get("rng_id")
    )
    out = _native.run_spur_pipeline(
        coords,
        y,
        x,
        sim.q,
        np.column_stack((y, x[:, regressors])),
        latlong=geographic,
        nthreads=execution["nthreads_requested"],
        **draw_options,
    )
    tests = {
        test: _diagnostic(test, out[test], sim, sample.index, geographic, execution)
        for test in TESTS
    }
    _warn_spur_inference(sim.q, sim.inference_draws, list(tests.values()))
    raw = out["transformed_vars"]
    column_names = design.columns
    slope_names = [column_names[i] for i in regressors]
    coefficient_bread(raw[:, 1:], tuple(slope_names))
    transformed_fit = sm.OLS(
        pd.Series(raw[:, 0], index=sample.index),
        pd.DataFrame(raw[:, 1:], index=sample.index, columns=slope_names),
    ).fit()
    options = {
        "coords": coords,
        "geographic": geographic,
        "avc": avc,
        "uncond": uncond,
        "cvs": cvs,
        "method": method,
        "large_n_seed": large_n_seed,
        "backend": backend,
        "nthreads": nthreads,
    }
    levels = scpc(sm.OLS(response, design).fit(), **options)
    transformed = scpc(transformed_fit, **options)
    names = [response.name, *slope_names]
    transformed_data = sample.copy()
    for name, values in zip(names, raw.T, strict=True):
        column = f"h_{name}"
        while column in transformed_data:
            column = "h_" + column
        transformed_data[column] = values
    return PipelineResult(
        tests,
        levels,
        transformed,
        transformed_data,
        whitening_rank=int(out["whitening_rank"]),
        n_obs=len(sample),
        n_excluded=len(data) - len(sample),
        observations=sample.index.copy(),
    )


def load_chetty_data() -> pd.DataFrame:
    """Load the public Chetty et al. commuting-zone example."""
    with files("spatial_spur").joinpath("data/chetty.csv").open("rb") as source:
        return pd.read_csv(source)


def standardize(data: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Center and scale columns using their sample standard deviations."""
    _require_dataframe(data)
    if isinstance(columns, str):
        raise ValueError("columns must be a sequence of column names")  # noqa: TRY004
    cols = list(columns)
    missing = [col for col in cols if col not in data]
    if missing:
        raise ValueError(f"Column {missing[0]!r} is missing from data")
    out = data.copy()
    for col in cols:
        values = out[col]
        out[col] = (values - values.mean()) / values.std()
    return out
