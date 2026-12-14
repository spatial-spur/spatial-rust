"""Extract fitted regression state and map it to spatial sites."""

import re
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from statsmodels.regression.linear_model import OLS, WLS

FloatMatrix = NDArray[np.float64]
RANK_TOLERANCE = 1e-10


@dataclass(frozen=True)
class Fit:
    names: tuple[str, ...]
    estimates: FloatMatrix
    design: FloatMatrix
    instruments: FloatMatrix | None
    scores: FloatMatrix | None
    bread: FloatMatrix | None
    labels: pd.Index | None
    frame: pd.DataFrame | None
    host: str
    fe_id: NDArray[np.int64] | None = None
    residualize: Callable[[FloatMatrix], FloatMatrix] | None = None
    direction: FloatMatrix | None = None
    weights: FloatMatrix | None = None
    residuals: FloatMatrix | None = None
    frame_covers_model: bool = False


@dataclass(frozen=True)
class Sites:
    coordinates: FloatMatrix
    ids: pd.Index
    membership: NDArray[np.int64] | None
    geographic: bool
    units: str


def numeric_matrix(values: Any, name: str, *, width: int | None = None) -> FloatMatrix:
    if isinstance(values, pd.DataFrame):
        if not all(is_real_numeric_dtype(dt) for dt in values.dtypes):
            raise TypeError(f"{name} must contain real numeric values")
        matrix = values.to_numpy(dtype=float, na_value=np.nan)
    else:
        raw = np.asarray(values)
        if raw.dtype == object:
            if any(isinstance(v, (bool, np.bool_, complex, np.complexfloating)) for v in raw.flat):
                raise TypeError(f"{name} must contain real numeric values")
            try:
                matrix = np.asarray(
                    [np.nan if pd.isna(v) else float(v) for v in raw.flat], dtype=float
                ).reshape(raw.shape)
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{name} must contain real numeric values") from exc
        elif not is_real_numeric_dtype(raw):
            raise TypeError(f"{name} must contain real numeric values")
        else:
            matrix = raw.astype(float, copy=False)
    if (
        matrix.ndim != 2
        or not matrix.shape[0]
        or not matrix.shape[1]
        or (width is not None and matrix.shape[1] != width)
    ):
        raise ValueError(f"{name} must be a nonempty matrix of the required width")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains missing or non-finite values")
    return matrix


def is_real_numeric_dtype(values: Any) -> bool:
    return (
        pd.api.types.is_numeric_dtype(values)
        and not pd.api.types.is_bool_dtype(values)
        and not pd.api.types.is_complex_dtype(values)
    )


def _is_missing_label(value: Any) -> bool:
    if isinstance(value, tuple):
        return any(_is_missing_label(item) for item in value)
    missing = pd.isna(value)
    return bool(missing) if np.ndim(missing) == 0 else bool(np.any(missing))


def factor_codes(values: Sequence, name: str) -> tuple[NDArray[np.int64], pd.Index]:
    if np.ndim(values) != 1:
        raise ValueError(f"{name} must be a one-dimensional vector of site labels")
    target = values if isinstance(values, pd.Series) else pd.Index(values)
    if isinstance(target, pd.MultiIndex) and _has_missing_labels(target):
        raise ValueError(f"{name} contains missing labels")
    codes, levels = pd.factorize(target)
    levels_idx = pd.Index(levels)
    check_items = levels_idx.dtype == object or (
        isinstance(levels_idx, pd.CategoricalIndex) and levels_idx.categories.dtype == object
    )
    if (
        (codes < 0).any()
        or _has_missing_labels(levels_idx)
        or (check_items and any(_is_missing_label(v) for v in levels_idx))
    ):
        raise ValueError(f"{name} contains missing labels")
    return codes.astype(np.int64, copy=False), levels_idx


def scaled_svd(x: FloatMatrix):
    scale = np.max(np.abs(x), axis=0)
    safe = np.where(scale > 0, scale, 1)
    u, s, vt = np.linalg.svd(x / safe, full_matrices=x.shape[0] < x.shape[1])
    rank = np.count_nonzero(s > s[0] * RANK_TOLERANCE)
    return u, s, vt, safe, rank


def coefficient_bread(x: FloatMatrix, names: tuple[str, ...]) -> FloatMatrix:
    _, s, vt, scale, rank = scaled_svd(x)
    if rank < x.shape[1]:
        nonidentified = np.any(np.abs(vt[rank:]) > 1e-7, axis=0)
        aliases = ", ".join(name for name, bad in zip(names, nonidentified, strict=True) if bad)
        raise ValueError(f"Fitted coefficients are not separately identified: {aliases}")
    factor = vt.T / s / scale[:, None]
    bread = factor @ factor.T
    if not np.isfinite(bread).all():
        raise ValueError("Fitted coefficient covariance exceeds the floating-point range")
    return bread


def fitted_directions(x: FloatMatrix, z: FloatMatrix | None) -> FloatMatrix:
    if z is None:
        return x
    u, _, _, _, rank = scaled_svd(z)
    qz = u[:, :rank]
    return qz @ (qz.T @ x)


def _extract_statsmodels(model) -> Fit:
    base = model.model
    raw = getattr(model, "_results", model)
    is_wls = type(base) is WLS
    if (
        type(base) not in (OLS, WLS)
        or type(raw).__name__ not in {"RegressionResults", "OLSResults"}
        or getattr(model, "method", None) in {"elastic_net", "sqrt_lasso"}
    ):
        raise ValueError("SCPC requires an unpenalized Statsmodels OLS or WLS fit")
    if getattr(base, "offset", None) is not None or getattr(base, "exposure", None) is not None:
        raise ValueError("SCPC does not support regression offsets")
    for attr in ("freq_weights", "var_weights"):
        if getattr(base, attr, None) is not None:
            raise ValueError("SCPC requires unweighted or analytic-weight WLS regression")
    names = tuple(base.exog_names)
    if not names:
        raise ValueError("SCPC requires at least one fitted regressor")
    x = numeric_matrix(base.exog, "Fitted design", width=len(names))
    params = np.asarray(model.params, dtype=float)
    if params.ndim != 1 or len(params) != len(names) or not np.isfinite(params).all():
        raise ValueError("Fitted coefficients must be finite")
    residuals = np.asarray(model.resid, dtype=float)
    if residuals.ndim != 1 or len(residuals) != len(x) or not np.isfinite(residuals).all():
        raise ValueError("Fitted residuals must be finite")
    bread: FloatMatrix | None = None
    scores: FloatMatrix | None = None
    weights_out: FloatMatrix | None = None
    residuals_out: FloatMatrix | None = None
    if is_wls:
        raw_weights = getattr(base, "weights", None)
        if raw_weights is None:
            raise ValueError("SCPC WLS regression is missing observation weights")
        w_raw = np.asarray(raw_weights)
        if not is_real_numeric_dtype(w_raw):
            raise ValueError("SCPC regression weights must be real numeric values")
        w = w_raw.astype(float, copy=False)
        if w.ndim == 0:
            w = np.full(len(x), float(w), dtype=float)
        if w.ndim != 1 or len(w) != len(x) or not np.isfinite(w).all() or not np.all(w > 0.0):
            raise ValueError("SCPC regression weights must be finite and strictly positive")
        weights_out = w
        residuals_out = residuals
    else:
        weights = getattr(base, "weights", None)
        if weights is not None and not np.all(np.asarray(weights) == 1.0):
            raise ValueError("SCPC requires unweighted regression")
        bread = coefficient_bread(x, names)
        scores = x * residuals[:, None]
    # A dropped direction can be spread over many small entries. Check the full
    # identity error in column-scaled units to avoid dependence on regressor units.
    pw = getattr(base, "pinv_wexog", None)
    wx = getattr(base, "wexog", None)
    identified = False
    if pw is not None and wx is not None:
        scale = np.max(np.abs(wx), axis=0)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            error = (pw * scale[:, None]) @ (wx / scale) - np.eye(len(names))
            identified = np.linalg.norm(error) <= 1e-2
    # Statsmodels 0.15 no longer stores R. The model can be shared by QR and
    # pinv results, so check that the QR solve reproduces this result's coefficients.
    if not identified and wx is not None and hasattr(base, "effects"):
        try:
            r = np.linalg.qr(wx, mode="r")
            identified = np.array_equal(params, np.linalg.solve(r, base.effects))
        except np.linalg.LinAlgError:
            pass
    if not identified:
        raise ValueError(
            "Fitted coefficients are not separately identified (rank-deficient host fit)"
        )
    data = base.data
    frame = getattr(data, "frame", None)
    frame_covers_model = isinstance(frame, pd.DataFrame)
    labels = data.row_labels
    if labels is not None:
        labels = labels.copy() if isinstance(labels, pd.Index) else pd.Index(labels)
        # Direct OLS/WLS fits retain named pandas inputs without a formula frame.
        if frame is None and labels.is_unique:
            parts = [
                v
                for v in (data.orig_endog, data.orig_exog)
                if isinstance(v, pd.DataFrame) or (isinstance(v, pd.Series) and v.name is not None)
            ]
            if parts:
                frame = pd.concat(parts, axis=1)
                frame_covers_model = frame.columns.is_unique and (
                    len(parts) == 2
                    or (parts[0] is data.orig_endog and len(names) == 1 and np.all(x == x[0]))
                )
                frame = frame.loc[:, ~frame.columns.duplicated(keep=False)]
    if isinstance(frame, pd.DataFrame) and labels is not None and frame.index.is_unique:
        frame = frame.loc[labels]
    else:
        frame = None
    return Fit(
        names,
        params,
        x,
        None,
        scores,
        bread,
        labels,
        frame,
        "statsmodels",
        direction=x,
        weights=weights_out,
        residuals=residuals_out,
        frame_covers_model=frame_covers_model,
    )


def _extract_pyfixest(model) -> Fit:
    # PyFixest stores the exact within-transformed second-stage matrices. Its
    # separately exposed first-stage fit can be evaluated on a different sample.
    if getattr(model, "_method", None) != "feols" or type(model).__name__ not in {"Feols", "Feiv"}:
        raise ValueError("SCPC accepts one unweighted PyFixest feols() or ordinary 2SLS fit")
    fml = str(getattr(model, "_fml", "") or "")
    fml_parts = fml.split("|")
    if (
        getattr(model, "_offset", None) is not None
        or getattr(model, "_has_offset", False)
        or re.search(r"\boffset\s*\(", fml)
    ):
        raise ValueError("SCPC does not support regression offsets")
    if getattr(model, "_has_varying_slopes", False) or (
        len(fml_parts) >= 2 and "[" in fml_parts[1]
    ):
        raise ValueError("SCPC does not support varying-slope absorbed effects")
    weights = getattr(model, "_weights", None)
    if (
        getattr(model, "_weights_name", None) is not None
        or getattr(model, "_has_weights", False)
        or (weights is not None and not np.all(np.asarray(weights) == 1))
    ):
        raise ValueError("SCPC requires unweighted regression")
    if getattr(model, "_lean", False) or not getattr(model, "_store_data", False):
        raise ValueError("Fit PyFixest with lean=False and store_data=True")
    names = tuple(map(str, model._coefnames))
    if not names:
        raise ValueError("SCPC requires at least one fitted regressor")
    x = numeric_matrix(model._X, "Stored PyFixest design", width=len(names))
    z = numeric_matrix(model._Z, "Stored PyFixest instruments") if model._is_iv else None
    direction = fitted_directions(x, z)
    bread = coefficient_bread(direction, names)
    residuals = np.asarray(model._u_hat, dtype=float).ravel()
    if len(residuals) != len(x):
        raise ValueError("Stored PyFixest residuals do not match the fitted design")
    frame = model._data
    if not isinstance(frame, pd.DataFrame) or len(frame) != len(x):
        raise ValueError("Stored PyFixest estimation rows do not match the fit")
    fe_id = None
    residualize = None
    if model._has_fixef:
        groups = model._fe
        if groups.shape[1] == 1:
            fe_id, _ = factor_codes(groups.iloc[:, 0], "Fitted fixed effect")
        else:
            fe_raw = groups.to_numpy()
            if not np.issubdtype(fe_raw.dtype, np.integer) and (
                not np.all(np.isfinite(fe_raw)) or not np.all(np.equal(fe_raw, np.trunc(fe_raw)))
            ):
                raise ValueError("PyFixest fixed-effect group codes must be finite integers")
            if np.any(fe_raw < 0):
                raise ValueError("PyFixest fixed-effect group codes must be non-negative")
            fe = np.ascontiguousarray(fe_raw, dtype=np.uintp)
            weights = np.ones(len(x))
            demean = model._demean_func
            tol = min(1e-10, model._fixef_tol)
            maxiter = model._fixef_maxiter

            def residualize(values):
                output, success = demean(
                    x=values,
                    flist=fe,
                    weights=weights,
                    tol=tol,
                    maxiter=maxiter,
                )
                if not success:
                    raise ValueError(
                        "PyFixest did not converge while projecting spatial directions"
                    )
                return output

    return Fit(
        names,
        np.asarray(model._beta_hat).ravel(),
        x,
        z,
        direction * residuals[:, None],
        bread,
        None,
        frame,
        "pyfixest",
        fe_id,
        residualize,
        direction,
    )


def extract_fit(model) -> Fit:
    if type(getattr(model, "model", None)) in (OLS, WLS) and hasattr(model, "resid"):
        return _extract_statsmodels(model)
    if type(model).__module__.startswith("pyfixest."):
        return _extract_pyfixest(model)
    raise ValueError(
        "SCPC supports Statsmodels OLS or WLS and unweighted PyFixest OLS or ordinary 2SLS"
    )


def _has_missing_labels(labels: pd.Index) -> bool:
    if isinstance(labels, pd.MultiIndex):
        return any((codes < 0).any() for codes in labels.codes)
    return labels.hasnans


def _lossless_index_equal(left: pd.Index, right: pd.Index) -> bool:
    if not left.equals(right):
        return False
    pairs = (
        zip(
            (left.get_level_values(i) for i in range(left.nlevels)),
            (right.get_level_values(i) for i in range(right.nlevels)),
            strict=True,
        )
        if isinstance(left, pd.MultiIndex)
        else [(left, right)]
    )
    for a, b in pairs:
        a_int, b_int = (
            pd.api.types.is_integer_dtype(a.dtype),
            pd.api.types.is_integer_dtype(b.dtype),
        )
        a_flt, b_flt = pd.api.types.is_float_dtype(a.dtype), pd.api.types.is_float_dtype(b.dtype)
        if (a_int and b_flt) or (b_int and a_flt):
            iv = (a if a_int else b).to_numpy()
            fv = (b if a_int else a).to_numpy(dtype=np.float64)
            if not np.isfinite(fv).all() or not np.array_equal(fv, np.trunc(fv)):
                return False
            if np.any(np.abs(fv) >= 9007199254740992.0) and not all(
                int(x) == float(y) for x, y in zip(iv.tolist(), fv.tolist(), strict=True)
            ):
                return False
    return True


def _match_keys(fitted: pd.Index, supplied: pd.Index, name: str) -> NDArray[np.intp]:
    if (
        not fitted.is_unique
        or not supplied.is_unique
        or _has_missing_labels(fitted)
        or _has_missing_labels(supplied)
    ):
        raise ValueError(f"{name} must uniquely identify fitted and supplied rows")
    if (
        fitted.nlevels != supplied.nlevels
        or isinstance(fitted, pd.IntervalIndex)
        or isinstance(supplied, pd.IntervalIndex)
    ):
        raise ValueError(f"{name} does not identify every fitted row in the supplied data")
    positions = supplied.get_indexer(fitted)
    if (
        (positions < 0).any()
        or len(np.unique(positions)) != len(fitted)
        or not _lossless_index_equal(supplied.take(positions), fitted)
    ):
        raise ValueError(f"{name} does not identify every fitted row in the supplied data")
    return positions


def _same_series_values(left: pd.Series, right: pd.Series) -> bool:
    if is_real_numeric_dtype(left) and is_real_numeric_dtype(right):
        lv = left.to_numpy(dtype=float, na_value=np.nan)
        rv = right.to_numpy(dtype=float, na_value=np.nan)
        return bool(np.array_equal(lv, rv, equal_nan=True))
    return (
        left.reset_index(drop=True)
        .astype(object)
        .equals(right.reset_index(drop=True).astype(object))
    )


def _same_rows(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    if len(a) != len(b) or list(a.columns) != list(b.columns):
        return False
    return all(_same_series_values(a[col], b[col]) for col in a.columns)


def _comparable_columns(
    stored: pd.DataFrame, data: pd.DataFrame, spatial_columns: Sequence[str]
) -> list[str]:
    columns = []
    for col in stored.columns:
        if col not in data or col in spatial_columns:
            continue
        try:
            pd.util.hash_pandas_object(stored[col], index=False)
            pd.util.hash_pandas_object(data[col], index=False)
        except TypeError:
            continue
        columns.append(col)
    return columns


def align_frame(
    fit: Fit,
    data: pd.DataFrame | None,
    row_id: str | None,
    spatial_columns: Sequence[str],
) -> tuple[pd.DataFrame, pd.Index]:
    if data is None:
        if fit.frame is None:
            raise ValueError(
                "Supply a frame with fitted row identifiers or coordinates in fitted order"
            )
        labels = fit.labels if fit.labels is not None else fit.frame.index
        if row_id is not None:
            if row_id not in fit.frame:
                raise ValueError(f"Fitted data does not contain row identifier {row_id!r}")
            labels = pd.Index(fit.frame[row_id])
            _match_keys(labels, labels, row_id)
        return fit.frame, labels

    if not isinstance(data, pd.DataFrame) or not data.columns.is_unique:
        raise ValueError("data must be a pandas DataFrame with unique column names")
    stored = fit.frame
    common = [] if stored is None else _comparable_columns(stored, data, spatial_columns)
    if row_id is not None:
        if stored is None or row_id not in stored or row_id not in data:
            raise ValueError(
                f"Fitted and supplied data must both contain row identifier {row_id!r}. "
                "Set the index before fitting or supply coords in fitted order."
            )
        labels = pd.Index(stored[row_id])
        positions = _match_keys(labels, pd.Index(data[row_id]), row_id)
    elif fit.labels is not None:
        labels = fit.labels
        positions = _match_keys(labels, data.index, "Data index")
        if data.index.equals(pd.RangeIndex(len(data))) and (
            not common or data[common].duplicated(keep=False).to_numpy()[positions].any()
        ):
            # Ties require the original estimation frame. An added constant
            # need not be in data, but a partial regressor table is ambiguous.
            if (
                stored is None
                or not fit.frame_covers_model
                or not any(stored[col].nunique(dropna=False) > 1 for col in common)
                or any(
                    not is_real_numeric_dtype(stored[col]) or stored[col].nunique(dropna=False) != 1
                    for col in stored.columns.difference(data.columns, sort=False)
                )
            ):
                raise ValueError(
                    "Default row numbers do not identify fitted observations. "
                    "Supply the named estimation inputs, a row_id saved in both frames, "
                    "or coords in fitted order."
                )
            # Formula fits may also retain the original coordinates or site labels.
            common.extend(col for col in stored if col in spatial_columns and col in data)
            if fit.weights is not None and np.any(fit.weights != fit.weights[0]):
                warnings.warn(
                    "Repeated fitted values with varying weights rely on the original row order. "
                    "If you reset the index after sorting, supply coords in fitted order.",
                    stacklevel=4,
                )
    else:
        if fit.host != "pyfixest" or stored is None:
            raise ValueError(
                "Fitted model has no row labels; "
                "supply coords=... in fitted order or fit from a DataFrame"
            )
        if not common:
            raise ValueError("PyFixest needs shared fitted columns or a stable row_id column")
        stored_keys = pd.Index(pd.util.hash_pandas_object(stored[common], index=False))
        supplied_keys = pd.Index(pd.util.hash_pandas_object(data[common], index=False))
        if not stored_keys.is_unique:
            raise ValueError(
                "Shared PyFixest rows are not unique; supply row_id=... to match observations"
            )
        unique_positions = np.flatnonzero(~supplied_keys.duplicated(keep=False))
        positions = supplied_keys.take(unique_positions).get_indexer(stored_keys)
        if (positions < 0).any():
            raise ValueError(
                "Shared PyFixest rows do not uniquely match fitted observations; supply row_id=..."
            )
        positions = unique_positions[positions]
        labels = data.index.take(positions)
        if not labels.is_unique:
            raise ValueError("Supply unique data index labels or row_id for the fitted rows")
    sample = data.iloc[positions]
    if common and stored is not None and not _same_rows(stored[common], sample[common]):
        raise ValueError("Supplied data values disagree with the fitted observations")
    return sample, labels


def coordinate_columns(lon, lat, coords_euclidean) -> tuple[str, ...]:
    if coords_euclidean is not None:
        if lon is not None or lat is not None:
            raise ValueError("Choose geographic or Euclidean coordinates")
        if isinstance(coords_euclidean, str) or len(coords_euclidean) == 0:
            raise ValueError("coords_euclidean must be a sequence of column names")
        cols = tuple(coords_euclidean)
        if len(set(cols)) != len(cols):
            raise ValueError("coords_euclidean must not contain duplicate column names")
        return cols
    if lon is None or lat is None or lon == lat:
        raise ValueError("Supply both lon and lat, or coords_euclidean")
    return (lon, lat)


def coordinate_axes(frame, columns, *, allow_missing=False) -> Iterator[FloatMatrix]:
    for column in columns:
        if column not in frame:
            raise ValueError(f"Coordinate column {column!r} is missing")
        series = frame[column]
        if not is_real_numeric_dtype(series):
            raise ValueError(f"Coordinate column {column!r} must be numeric")
        values = series.to_numpy(dtype=float, na_value=np.nan)
        invalid = np.isinf(values).any() if allow_missing else not np.isfinite(values).all()
        if invalid:
            detail = "non-finite values" if allow_missing else "missing or non-finite values"
            raise ValueError(f"Coordinate column {column!r} contains {detail}")
        yield values


def coordinates_from_frame(frame, columns) -> FloatMatrix:
    return np.column_stack(list(coordinate_axes(frame, columns)))


def canonical_coordinates(array: FloatMatrix, geographic: bool) -> FloatMatrix:
    if not geographic:
        coordinates = numeric_matrix(array, "Coordinates").copy()
        coordinates[coordinates == 0] = 0.0
        return coordinates
    coordinates = numeric_matrix(array, "Geographic coordinates", width=2).copy()
    lon, lat = coordinates.T
    if np.any(np.abs(lat) > 90):
        raise ValueError("Latitude must be between -90 and 90 degrees")
    lon[:] = np.fmod(lon, 360)
    lon[lon >= 180] -= 360
    lon[lon < -180] += 360
    lon[np.abs(lat) == 90] = 0
    coordinates[coordinates == 0] = 0.0
    return coordinates


def spatial_sites(
    coordinates: FloatMatrix,
    obs: pd.Index,
    cluster: Sequence | None,
    geographic: bool,
    units: str | None = None,
) -> Sites:
    if len(coordinates) != len(obs):
        raise ValueError("Coordinates must have one row per fitted observation")
    coordinates = canonical_coordinates(coordinates, geographic)
    units = units or ("meters" if geographic else "coordinate units")
    if cluster is None:
        return Sites(coordinates, obs, None, geographic, units)
    if len(cluster) != len(obs):
        raise ValueError("Cluster labels must have one entry per fitted observation")
    codes, levels = factor_codes(cluster, "Spatial cluster")
    _, first = np.unique(codes, return_index=True)
    sites = coordinates[first]
    if np.any(coordinates != sites[codes]):
        raise ValueError("Coordinates must be constant within each spatial cluster")
    return Sites(sites, levels, codes, geographic, units)


def prepare_fit_sites(
    fit: Fit,
    data: pd.DataFrame | None,
    *,
    lon: str | None,
    lat: str | None,
    coords_euclidean: Sequence[str] | None,
    coords: Any,
    geographic: bool,
    units: str | None,
    cluster: str | Sequence | None,
    row_id: str | None,
) -> tuple[Sites, pd.Index]:
    if coords is None:
        if coords_euclidean is not None and geographic:
            raise ValueError("Do not set geographic=True with Euclidean coordinates")
        columns = coordinate_columns(lon, lat, coords_euclidean)
        keys = (*columns, cluster) if isinstance(cluster, str) else columns
        sample, obs = align_frame(fit, data, row_id, keys)
        coordinates = coordinates_from_frame(sample, columns)
        geographic = lon is not None
        if isinstance(cluster, str):
            if cluster not in sample:
                raise ValueError(f"Spatial cluster column {cluster!r} is missing")
            cluster = sample[cluster]
    else:
        if any(value is not None for value in (lon, lat, coords_euclidean, row_id, data)):
            raise ValueError(
                "With explicit coords, supply coordinates and labels in fitted row order"
            )
        if isinstance(cluster, str):
            raise ValueError("With explicit coords, supply cluster as fitted-order labels")
        coordinates = numeric_matrix(coords, "Coordinates")
        obs = fit.labels if fit.labels is not None else pd.RangeIndex(len(fit.design))
    return spatial_sites(coordinates, obs, cluster, geographic, units), obs


def resolve_geometry_method(method: str, n_sites: int) -> str:
    if method == "approx":
        method = "nystrom"
    if method not in {"auto", "exact", "nystrom"}:
        raise ValueError("method must be 'auto', 'exact', or 'nystrom'")
    if method == "auto":
        return "nystrom" if n_sites >= 4500 else "exact"
    return method
