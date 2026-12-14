"""Inference on a fitted OLS, WLS, or ordinary 2SLS regression."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from . import _native
from ._model import (
    FloatMatrix,
    as_spatial_fit,
    prepare_fit_sites,
    resolve_geometry_method,
)

STAT_COLUMNS = ("coef", "se", "t", "p", "ci_lower", "ci_upper")
CV_COLUMNS = ("32%", "10%", "5%", "1%")
CV_LEVELS = {0.68: 0, 0.90: 1, 0.95: 2, 0.99: 3}


def integer(value: Any, name: str, minimum: int, maximum: int | None = None) -> int:
    try:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError
        number = index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"{name} is outside its supported range")
    return number


def real_float(
    value: Any,
    name: str,
    *,
    gt: float | None = None,
    lt: float | None = None,
) -> float:
    if isinstance(value, (bool, np.bool_, complex, np.complexfloating, str, bytes)):
        raise TypeError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    if gt is not None and not (number > gt):
        raise ValueError(f"{name} must be greater than {gt}")
    if lt is not None and not (number < lt):
        raise ValueError(f"{name} must be less than {lt}")
    return number


def _resolve_parm_indices(
    coef_names: tuple[str, ...],
    parm: str | int | Sequence[str] | Sequence[int] | None,
) -> list[int]:
    if parm is None:
        return list(range(len(coef_names)))
    if isinstance(parm, str):
        values = [parm]
    elif isinstance(parm, (int, np.integer)) and not isinstance(parm, (bool, np.bool_)):
        idx = int(parm)
        if not 0 <= idx < len(coef_names):
            raise ValueError(f"Coefficient index {idx} out of range")
        return [idx]
    else:
        values = list(parm)
    if all(isinstance(v, str) for v in values):
        out = []
        for name in values:
            if name not in coef_names:
                raise ValueError(f"Unknown coefficient {name!r}")
            out.append(coef_names.index(name))
        return out
    return [integer(v, "parm", 0, len(coef_names) - 1) for v in values]


def native_info(backend: str | None, nthreads: int | None) -> dict:
    if backend not in (None, "auto", "rust"):
        raise ValueError("backend must be 'rust' or 'auto'")
    info = dict(_native.build_info())
    info["nthreads_requested"] = None if nthreads is None else integer(nthreads, "nthreads", 1)
    return info


class _SampleResult:
    observations: pd.Index

    @property
    def backend(self) -> str:
        return "rust"

    @property
    def n_obs(self) -> int:
        return len(self.observations)

    @property
    def n_sites(self) -> int:
        sites = getattr(self, "sites", None)
        return len(sites) if sites is not None else len(self.observations)

    def __str__(self) -> str:
        return self.summary()


@dataclass(frozen=True)
class SCPCResult(_SampleResult):
    scpcstats: FloatMatrix
    scpccvs: FloatMatrix | None
    w: FloatMatrix
    coef_names: tuple[str, ...]
    critical_95: FloatMatrix
    cv: float
    q: int
    c0: float
    cmax: float
    avc: float
    inference: str
    estimator: str
    method: str
    large_n_seed: int | None
    landmarks: int | None
    landmark_samples: int | None
    cv_tolerance: float
    observations: pd.Index
    sites: pd.Index
    site_membership: tuple[int, ...]
    coordinates: FloatMatrix
    coordinate_units: str
    distance_scale: float
    tied: bool
    execution: dict
    diameter: float = 0.0
    c0_norm: float = 0.0
    c_end: float = 0.0
    c_end_norm: float = 0.0
    colocation_fraction: float = 0.0
    d_min_norm: float = 0.0
    distance_units: str = "input_units"
    rate_units: str = "1/input_units"
    mesh_rates_norm: FloatMatrix | None = None
    mesh_rates_phys: FloatMatrix | None = None
    calibration_status: str = "finite_grid"
    basis_metadata: dict = field(default_factory=dict)
    mesh_summary: dict = field(default_factory=dict)
    advisory_flags: int = 0
    advisories: tuple[str, ...] = ()
    reject_95: tuple[bool, ...] = ()
    cv_loc_bracket: tuple[float, float] = (0.0, 0.0)
    worst_mesh_index_loc: int = 0
    worst_mesh_index_coef: tuple[int, ...] = ()
    weight_benchmark: str | None = None

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    @property
    def diagnostics(self) -> dict[str, bool]:
        return {"tied_eigenvalues": self.tied}

    @property
    def table(self) -> pd.DataFrame:
        return pd.DataFrame(self.scpcstats, index=self.coef_names, columns=STAT_COLUMNS)

    def __repr__(self) -> str:
        return (
            f"SCPCResult(ncoef={len(self.coef_names)}, q={self.q}, "
            f"avc={self.avc!r}, method={self.method!r}, inference={self.inference!r})"
        )

    def coef(self) -> pd.Series:
        return pd.Series(self.scpcstats[:, 0], index=self.coef_names, name="coef")

    def confint(
        self,
        parm: str | int | Sequence[str] | Sequence[int] | None = None,
        level: float = 0.95,
    ) -> pd.DataFrame:
        level = real_float(level, "level", gt=0.0, lt=1.0)
        idx = _resolve_parm_indices(self.coef_names, parm)
        names = [self.coef_names[i] for i in idx]
        if level == 0.95:
            values = self.scpcstats[idx, 4:6]
        else:
            if self.scpccvs is None or level not in CV_LEVELS:
                raise ValueError(
                    f"Confidence level {level} is not available (pass cvs=True for 68%/90%/99%)"
                )
            cv_vals = self.scpccvs[idx, CV_LEVELS[level]]
            coef_vals = self.scpcstats[idx, 0]
            se_vals = self.scpcstats[idx, 1]
            values = np.column_stack((coef_vals - cv_vals * se_vals, coef_vals + cv_vals * se_vals))
        lower = 100 * (1 - level) / 2
        upper = 100 * (1 + level) / 2
        return pd.DataFrame(values, index=names, columns=[f"{lower:g} %", f"{upper:g} %"])

    def summary(self) -> str:
        table = self.table.assign(critical_95=self.critical_95)
        provider = self.execution.get("linalg_provider", "unknown")
        details = [
            f"SCPC {self.inference}, {self.method}",
            f"q={self.q}",
            f"avc={self.avc:g}",
            f"{self.n_obs} observations at {self.n_sites} sites",
            f"backend=rust ({provider})",
        ]
        if self.weight_benchmark is not None:
            details.insert(1, f"weight_benchmark={self.weight_benchmark}")
        if self.method == "nystrom":
            details.append(
                f"seed={self.large_n_seed}, landmarks={self.landmarks}, "
                f"samples={self.landmark_samples}"
            )
        lines = [", ".join(details), table.to_string()]
        if self.scpccvs is not None:
            cvs = pd.DataFrame(self.scpccvs, index=self.coef_names, columns=CV_COLUMNS)
            lines.extend(["", "Two-sided critical values:", cvs.to_string()])
        lines.extend(
            [
                "",
                (
                    f"Calibration: status={self.calibration_status}, rate_units={self.rate_units}, "
                    f"profile={self.execution.get('profile_id', '0.6.0')}."
                ),
            ]
        )
        if self.tied:
            lines.extend(["", "Note: Leading spatial eigenvalues exhibited a numerical tie."])
        if self.inference == "conditional_2sls":
            lines.extend(
                [
                    "",
                    (
                        "Note: Conditional 2SLS intervals rely on strong identification; "
                        "for weak IV, use scalar Anderson-Rubin testing."
                    ),
                ]
            )
        return "\n".join(lines)


def scpc(
    model,
    data: pd.DataFrame | None = None,
    *,
    lon: str | None = None,
    lat: str | None = None,
    coords_euclidean: Sequence[str] | None = None,
    coords: ArrayLike | None = None,
    geographic: bool = False,
    units: str | None = None,
    cluster: str | Sequence | None = None,
    row_id: str | None = None,
    ncoef: int | None = None,
    avc: float = 0.03,
    inference: str | None = None,
    uncond: bool = False,
    weight_benchmark: str | None = None,
    method: str = "auto",
    large_n_seed: int = 1,
    landmarks: int = 1000,
    landmark_samples: int = 20,
    cv_tolerance: float = 0.001,
    cvs: bool = False,
    backend: str | None = None,
    nthreads: int | None = None,
) -> SCPCResult:
    """Run SCPC with coordinates joined to fitted rows or supplied in fitted order.

    Set cluster to one actual spatial site identifier when clustering observations.
    The returned weight matrix is in result.sites order and the zero-based
    site_membership maps each fitted observation to a row of that matrix.
    For conditional WLS, weight_benchmark ('both', 'raw', or 'precision') uses the
    inherited Mueller-Watson signed-direction error benchmarks rather than
    unsigned spatial errors.
    """
    execution = native_info(backend, nthreads)
    avc = real_float(avc, "avc", gt=0.0, lt=1.0)
    cv_tolerance = real_float(cv_tolerance, "cv_tolerance", gt=0.0)
    if (
        not isinstance(uncond, (bool, np.bool_))
        or not isinstance(cvs, (bool, np.bool_))
        or not isinstance(geographic, (bool, np.bool_))
    ):
        raise TypeError("uncond, cvs, and geographic must be booleans")
    uncond = bool(uncond)
    cvs = bool(cvs)
    geographic = bool(geographic)
    landmarks = integer(landmarks, "landmarks", 2)
    landmark_samples = integer(landmark_samples, "landmark_samples", 1)
    fit = as_spatial_fit(model)
    if fit.weights is not None:
        estimator = "wls"
    elif fit.instruments is None:
        estimator = "ols"
    else:
        estimator = "2sls"
    procedure = inference or ("unconditional" if uncond else f"conditional_{estimator}")
    if procedure not in {"unconditional", f"conditional_{estimator}"} or (
        uncond and procedure != "unconditional"
    ):
        raise ValueError(
            f"Inference {procedure!r} is incompatible with the fitted {estimator} model"
        )
    if procedure == "conditional_wls":
        resolved_benchmark: str | None = "both" if weight_benchmark is None else weight_benchmark
        if not isinstance(resolved_benchmark, str) or resolved_benchmark not in {
            "both",
            "raw",
            "precision",
        }:
            raise ValueError("weight_benchmark must be 'both', 'raw', or 'precision'")
    else:
        if weight_benchmark is not None:
            raise ValueError("weight_benchmark is only supported for conditional WLS SCPC")
        resolved_benchmark = None

    sites, obs = prepare_fit_sites(
        fit,
        data,
        lon=lon,
        lat=lat,
        coords_euclidean=coords_euclidean,
        coords=coords,
        geographic=geographic,
        units=units,
        cluster=cluster,
        row_id=row_id,
    )
    method = resolve_geometry_method(method, len(sites.ids))
    seed = integer(large_n_seed, "large_n_seed", 0, 2**32 - 1) if method == "nystrom" else None
    conditional = procedure != "unconditional"
    is_wls = fit.weights is not None
    k = len(fit.names) if ncoef is None else integer(ncoef, "ncoef", 1, len(fit.names))
    out = _native.run_model_scpc(
        sites.coordinates,
        fit.estimates[:k],
        None if is_wls else fit.bread[:k],
        None if is_wls else fit.scores,
        avc,
        bread_scales=fit.bread_scales,
        inference=procedure,
        method=method,
        design=fit.design if (conditional or is_wls) else None,
        instruments=fit.instruments if conditional else None,
        weights=fit.weights if is_wls else None,
        residuals=fit.residuals if is_wls else None,
        full_coef=fit.estimates if is_wls else None,
        weight_benchmark=resolved_benchmark or "both",
        cluster_id=sites.membership,
        fe_id=fit.fe_id if conditional else None,
        residualizer=fit.residualize if conditional else None,
        latlong=sites.geographic,
        cvs=cvs,
        nthreads=execution["nthreads_requested"],
        seed=seed,
        landmarks=landmarks,
        samples=landmark_samples,
        cv_tolerance=cv_tolerance,
    )
    if "near_fitted_rank_cutoff" in out["advisories"]:
        warnings.warn(
            "The fitted SCPC design is close to the numerical rank cutoff. "
            "Check for nearly redundant regressors or instruments.",
            stacklevel=2,
        )
    out["w"] = out.pop("wfin")
    out["advisories"] = tuple(out["advisories"])
    out["reject_95"] = tuple(out["reject_95"])
    out["cv_loc_bracket"] = tuple(out["cv_loc_bracket"])
    out["worst_mesh_index_coef"] = tuple(out["worst_mesh_index_coef"])
    return SCPCResult(
        coef_names=fit.names[:k],
        avc=avc,
        inference=procedure,
        estimator=estimator,
        method=method,
        large_n_seed=seed,
        landmarks=min(landmarks, len(sites.ids)) if seed is not None else None,
        landmark_samples=landmark_samples if seed is not None else None,
        cv_tolerance=cv_tolerance,
        observations=obs.copy(),
        sites=sites.ids.copy(),
        site_membership=(
            tuple(range(len(obs)))
            if sites.membership is None
            else tuple(map(int, sites.membership))
        ),
        coordinates=sites.coordinates.copy(),
        coordinate_units=sites.units,
        execution=execution,
        weight_benchmark=resolved_benchmark,
        **out,
    )
