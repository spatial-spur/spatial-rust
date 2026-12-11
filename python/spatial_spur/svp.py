"""Spatial coefficient variability testing (`svptest`) and scale estimation (`svpscale`)."""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from . import _native
from ._model import (
    Fit,
    FloatMatrix,
    Sites,
    extract_fit,
    prepare_fit_sites,
    resolve_geometry_method,
)
from .scpc import _resolve_parm_indices, _SampleResult, integer, native_info, real_float


def _lexsorted_coords(coords: FloatMatrix) -> FloatMatrix:
    if len(coords) <= 1:
        return coords
    return coords[np.lexsort(coords[:, ::-1].T)]


def _prepare_svp_inputs(
    model,
    data: pd.DataFrame | None,
    *,
    lon: str | None,
    lat: str | None,
    coords_euclidean: Sequence[str] | None,
    coords: ArrayLike | None,
    geographic: bool,
    units: str | None,
    cluster: str | Sequence | None,
    row_id: str | None,
    parm: str | int | Sequence[str] | Sequence[int] | None,
    method: str,
    large_n_seed: int,
    landmarks: int,
    landmark_samples: int,
    need_dir_sq: bool,
) -> tuple[Fit, Sites, pd.Index, tuple[str, ...], FloatMatrix, FloatMatrix | None, str, int | None]:
    if not isinstance(geographic, (bool, np.bool_)):
        raise TypeError("geographic must be a boolean")
    geographic = bool(geographic)
    integer(landmarks, "landmarks", 3)
    integer(landmark_samples, "landmark_samples", 1)
    fit = extract_fit(model)
    if fit.weights is not None:
        raise ValueError("SVP supports unweighted regressions only")
    idx = _resolve_parm_indices(fit.names, parm)
    if not idx:
        raise ValueError("parm must select at least one coefficient")
    if len(set(idx)) != len(idx):
        raise ValueError("parm must not contain duplicate coefficients")
    coef_names = tuple(fit.names[i] for i in idx)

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

    obs_scores = fit.scores[:, idx]
    if sites.membership is None:
        site_scores = np.ascontiguousarray(obs_scores, dtype=float)
    else:
        site_scores = np.zeros((len(sites.ids), len(idx)), dtype=float)
        np.add.at(site_scores, sites.membership, obs_scores)

    dir_sq = None
    if need_dir_sq:
        directions = (fit.direction if fit.direction is not None else fit.design)[:, idx]
        dir_sq = np.sum(directions * directions, axis=0)
    return fit, sites, obs, coef_names, site_scores, dir_sq, method, seed


def _site_result_kwargs(
    fit: Fit,
    sites: Sites,
    obs: pd.Index,
    method: str,
    seed: int | None,
    landmarks: int,
    landmark_samples: int,
    execution: dict,
) -> dict[str, Any]:
    return {
        "estimator": "ols" if fit.instruments is None else "2sls",
        "method": method,
        "large_n_seed": seed,
        "landmarks": min(landmarks, len(sites.ids)) if seed is not None else None,
        "landmark_samples": landmark_samples if seed is not None else None,
        "observations": obs.copy(),
        "sites": sites.ids.copy(),
        "site_membership": (
            tuple(range(len(obs)))
            if sites.membership is None
            else tuple(map(int, sites.membership))
        ),
        "coordinates": sites.coordinates.copy(),
        "coordinate_units": sites.units,
        "execution": execution,
    }


@dataclass(frozen=True)
class SVPTestResult(_SampleResult):
    coef_names: tuple[str, ...]
    statistic: FloatMatrix
    pvalue: FloatMatrix
    reject_10: tuple[bool, ...]
    reject_05: tuple[bool, ...]
    reject_01: tuple[bool, ...]
    reject_alpha: tuple[bool, ...]
    worst_mesh_index: tuple[int, ...]
    q: int
    q_auto: bool
    avc: float
    alpha: float
    cv_10: float
    cv_05: float
    cv_01: float
    cv_alpha: float
    cv_alpha_bracket: tuple[float, float]
    cv_tolerance: float
    eigenvalues: FloatMatrix
    q_candidates: tuple[int, ...]
    q_kappa_50: FloatMatrix
    estimator: str
    method: str
    large_n_seed: int | None
    landmarks: int | None
    landmark_samples: int | None
    observations: pd.Index
    sites: pd.Index
    site_membership: tuple[int, ...]
    coordinates: FloatMatrix
    coordinate_units: str
    diameter: float
    distance_units: str
    rate_units: str
    basis_metadata: dict = field(default_factory=dict)
    mesh_summary: dict = field(default_factory=dict)
    advisory_flags: int = 0
    advisories: tuple[str, ...] = ()
    execution: dict = field(default_factory=dict)

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    def __repr__(self) -> str:
        return (
            f"SVPTestResult(ncoef={len(self.coef_names)}, q={self.q}, "
            f"avc={self.avc!r}, method={self.method!r}, estimator={self.estimator!r})"
        )

    @property
    def stats(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "statistic": self.statistic,
                "pvalue": self.pvalue,
                "cv_10": np.full(len(self.coef_names), self.cv_10),
                "cv_05": np.full(len(self.coef_names), self.cv_05),
                "cv_01": np.full(len(self.coef_names), self.cv_01),
                "reject_05": list(self.reject_05),
            },
            index=self.coef_names,
        )

    @property
    def q_search(self) -> pd.DataFrame:
        k50 = (
            self.q_kappa_50
            if len(self.q_kappa_50) == len(self.q_candidates)
            else np.full(len(self.q_candidates), np.nan)
        )
        return pd.DataFrame({"q": list(self.q_candidates), "kappa_50": k50})

    def summary(self) -> str:
        provider = self.execution.get("linalg_provider", "unknown")
        q_label = f"q={self.q} (auto)" if self.q_auto else f"q={self.q}"
        header = (
            f"SVP stability test ({self.estimator}, {self.method}), {q_label}, "
            f"avc={self.avc:g}, {self.n_obs} obs at {self.n_sites} sites, "
            f"backend=rust ({provider})"
        )
        lines = [header]
        if self.method == "nystrom":
            lines.append(
                f"Nystrom: seed={self.large_n_seed}, landmarks={self.landmarks}, "
                f"samples={self.landmark_samples}"
            )
        lines.append(self.stats.to_string())
        if self.advisories:
            lines.extend(["", f"Advisories: {', '.join(self.advisories)}"])
        return "\n".join(lines)


@dataclass(frozen=True)
class SVPScaleResult(_SampleResult):
    coef_names: tuple[str, ...]
    kappa_unit: FloatMatrix
    kappa_phys: FloatMatrix
    sigma_delta_beta: FloatMatrix
    psi_hat: FloatMatrix
    reference_distance: float
    q: int
    q_auto: bool
    avc: float
    diameter: float
    distance_units: str
    c_grid: FloatMatrix
    psi_grid: FloatMatrix
    multipliers: FloatMatrix
    max_constraint_violation: float
    iterations: int
    converged: bool
    estimator: str
    method: str
    large_n_seed: int | None
    landmarks: int | None
    landmark_samples: int | None
    observations: pd.Index
    sites: pd.Index
    site_membership: tuple[int, ...]
    coordinates: FloatMatrix
    coordinate_units: str
    basis_metadata: dict = field(default_factory=dict)
    draw_provenance: dict = field(default_factory=dict)
    advisory_flags: int = 0
    advisories: tuple[str, ...] = ()
    execution: dict = field(default_factory=dict)

    @property
    def n_sites(self) -> int:
        return len(self.sites)

    def __repr__(self) -> str:
        return (
            f"SVPScaleResult(ncoef={len(self.coef_names)}, q={self.q}, "
            f"avc={self.avc!r}, reference_distance={self.reference_distance!r}, "
            f"converged={self.converged!r}, method={self.method!r})"
        )

    @property
    def stats(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "kappa_unit": self.kappa_unit,
                "kappa_phys": self.kappa_phys,
                "sigma_delta_beta": self.sigma_delta_beta,
                "psi_hat": self.psi_hat,
            },
            index=self.coef_names,
        )

    def summary(self) -> str:
        provider = self.execution.get("linalg_provider", "unknown")
        q_label = f"q={self.q} (auto)" if self.q_auto else f"q={self.q}"
        header = (
            f"SVP variation scale ({self.estimator}, {self.method}), {q_label}, "
            f"avc={self.avc:g}, ref_dist={self.reference_distance:g} {self.distance_units}, "
            f"converged={self.converged} (iters={self.iterations}), backend=rust ({provider})"
        )
        lines = [header]
        if self.method == "nystrom":
            lines.append(
                f"Nystrom: seed={self.large_n_seed}, landmarks={self.landmarks}, "
                f"samples={self.landmark_samples}"
            )
        lines.append(self.stats.to_string())
        if self.advisories:
            lines.extend(["", f"Advisories: {', '.join(self.advisories)}"])
        return "\n".join(lines)


def svptest(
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
    parm: str | int | Sequence[str] | Sequence[int] | None = None,
    avc: float = 0.01,
    q: int | None = None,
    alpha: float = 0.05,
    method: str = "auto",
    large_n_seed: int = 1,
    landmarks: int = 1000,
    landmark_samples: int = 20,
    cv_tolerance: float = 1e-5,
    backend: str | None = None,
    nthreads: int | None = None,
) -> SVPTestResult:
    """Test spatial coefficient variability (`svptest`, Müller & Watson 2025)."""
    execution = native_info(backend, nthreads)
    avc = real_float(avc, "avc", gt=0.0, lt=1.0)
    alpha = real_float(alpha, "alpha", gt=0.0, lt=1.0)
    cv_tolerance = real_float(cv_tolerance, "cv_tolerance", gt=0.0)
    q_val = None if q is None else integer(q, "q", 2)

    fit, sites, obs, coef_names, site_scores, _, method, seed = _prepare_svp_inputs(
        model,
        data,
        lon=lon,
        lat=lat,
        coords_euclidean=coords_euclidean,
        coords=coords,
        geographic=geographic,
        units=units,
        cluster=cluster,
        row_id=row_id,
        parm=parm,
        method=method,
        large_n_seed=large_n_seed,
        landmarks=landmarks,
        landmark_samples=landmark_samples,
        need_dir_sq=False,
    )
    out = _native.run_svp_test(
        sites.coordinates,
        site_scores,
        avc=avc,
        q=q_val,
        alpha=alpha,
        cv_tolerance=cv_tolerance,
        method=method,
        seed=seed,
        landmarks=landmarks,
        samples=landmark_samples,
        latlong=sites.geographic,
        nthreads=execution["nthreads_requested"],
    )
    for key in (
        "reject_10",
        "reject_05",
        "reject_01",
        "reject_alpha",
        "worst_mesh_index",
        "cv_alpha_bracket",
        "q_candidates",
        "advisories",
    ):
        out[key] = tuple(out[key])
    return SVPTestResult(
        coef_names=coef_names,
        avc=avc,
        cv_tolerance=cv_tolerance,
        **_site_result_kwargs(
            fit, sites, obs, method, seed, landmarks, landmark_samples, execution
        ),
        **out,
    )


def svpscale(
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
    parm: str | int | Sequence[str] | Sequence[int] | None = None,
    avc: float = 0.01,
    q: int | None = None,
    reference_distance: float | None = None,
    seed: int = 42,
    nrep: int = 100_000,
    max_iter: int = 200,
    multipliers: ArrayLike | SVPScaleResult | None = None,
    method: str = "auto",
    large_n_seed: int = 1,
    landmarks: int = 1000,
    landmark_samples: int = 20,
    backend: str | None = None,
    nthreads: int | None = None,
) -> SVPScaleResult:
    """Estimate spatial coefficient variation scale `kappa` (`svpscale`, Müller & Watson 2025 §4.3)."""
    execution = native_info(backend, nthreads)
    avc = real_float(avc, "avc", gt=0.0, lt=1.0)
    seed_val = integer(seed, "seed", 0, 2**32 - 1)
    nrep_val = integer(nrep, "nrep", 1)
    max_iter_val = integer(max_iter, "max_iter", 1)
    ref_dist = (
        None
        if reference_distance is None
        else real_float(reference_distance, "reference_distance", gt=0.0)
    )
    q_val = None if q is None else integer(q, "q", 2)

    fit, sites, obs, coef_names, site_scores, dir_sq, method, l_seed = _prepare_svp_inputs(
        model,
        data,
        lon=lon,
        lat=lat,
        coords_euclidean=coords_euclidean,
        coords=coords,
        geographic=geographic,
        units=units,
        cluster=cluster,
        row_id=row_id,
        parm=parm,
        method=method,
        large_n_seed=large_n_seed,
        landmarks=landmarks,
        landmark_samples=landmark_samples,
        need_dir_sq=True,
    )

    mult_arr: Any = None
    if isinstance(multipliers, SVPScaleResult):
        if abs(multipliers.avc - avc) > 1e-12:
            raise ValueError(
                f"Supplied SVPScaleResult has avc={multipliers.avc}, expected avc={avc}"
            )
        if q_val is None:
            q_val = multipliers.q
        elif q_val != multipliers.q:
            raise ValueError(f"Supplied SVPScaleResult has q={multipliers.q}, expected q={q_val}")
        if multipliers.method != method:
            raise ValueError(
                f"Supplied SVPScaleResult uses method={multipliers.method!r}, expected {method!r}"
            )
        if (
            multipliers.n_sites != len(sites.ids)
            or multipliers.coordinate_units != sites.units
            or multipliers.coordinates.shape != sites.coordinates.shape
            or not np.allclose(
                _lexsorted_coords(multipliers.coordinates),
                _lexsorted_coords(sites.coordinates),
                rtol=0.0,
                atol=1e-12,
            )
        ):
            raise ValueError("Supplied SVPScaleResult was fit on a different spatial map")
        mult_arr = multipliers.multipliers
    elif multipliers is not None:
        raw_mult = np.asarray(multipliers)
        if raw_mult.dtype == bool or (
            raw_mult.dtype == object and any(isinstance(v, (bool, np.bool_)) for v in raw_mult.flat)
        ):
            raise TypeError("multipliers must be real numeric values or an SVPScaleResult")
        mult_arr = np.asarray(raw_mult, dtype=float)

    out = _native.run_svp_scale(
        sites.coordinates,
        site_scores,
        dir_sq,
        avc=avc,
        q=q_val,
        reference_distance=ref_dist,
        seed=seed_val,
        nrep=nrep_val,
        max_iter=max_iter_val,
        multipliers=mult_arr,
        method=method,
        large_n_seed=l_seed,
        landmarks=landmarks,
        samples=landmark_samples,
        latlong=sites.geographic,
        nthreads=execution["nthreads_requested"],
    )
    if not out["converged"]:
        warnings.warn(
            "svpscale Lagrange multipliers did not reach full convergence tolerance; "
            f"max constraint violation={out['max_constraint_violation']:.4f}.",
            stacklevel=2,
        )

    out["advisories"] = tuple(out["advisories"])
    return SVPScaleResult(
        coef_names=coef_names,
        avc=avc,
        **_site_result_kwargs(
            fit, sites, obs, method, l_seed, landmarks, landmark_samples, execution
        ),
        **out,
    )
