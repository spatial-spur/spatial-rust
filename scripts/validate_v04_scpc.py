#!/usr/bin/env python3
"""Reproducible V04 SCPC full-prefix (q = 1..79) and mesh validation gate."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import spatial_spur
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln

from reference.spatial import center, conditional_weights, distances, regression, rejection

CHETTY_CSV = (
    Path(__file__).resolve().parent.parent / "python" / "spatial_spur" / "data" / "chetty.csv"
)
ALPHA = 0.05
CV_TOLERANCE = 0.001
P_TOLERANCE = 0.002


def _loc_basis(dnorm, c0):
    n = dnorm.shape[0]
    p = center(n)
    _, vectors = np.linalg.eigh(p @ np.exp(-c0 * dnorm) @ p)
    return np.column_stack([np.full(n, 1 / math.sqrt(n)), vectors[:, :0:-1]])


def _worst_cv(omegas):
    cv = 0.0

    for om in omegas:

        def objective(c):
            return rejection(om, c) - ALPHA

        if objective(cv) > 0:
            hi = max(1.0, cv * 2)
            while objective(hi) > 0:
                hi *= 2
            cv = brentq(objective, cv, hi, xtol=1e-8)
    return cv


def _scpc_050_grid(dnorm, c0, avc):
    """Replay the finite 1.05 mesh at c41aaaca, holding the basis and q fixed."""
    pairs = dnorm[np.tril_indices_from(dnorm, -1)]
    floor = np.mean(pairs == 0)
    target = floor + min((1 - floor) * 1e-5, 0.1 * (avc - floor))
    upper = -math.log((target - floor) / (1 - floor)) / min(pairs[pairs > 0])
    cmax = brentq(lambda rate: np.mean(np.exp(-rate * pairs)) - target, c0, upper)
    count = max(2, math.ceil(math.log(cmax / c0) / math.log(1.05)))
    return np.r_[c0 * 1.05 ** np.arange(count), cmax]


def _family(kernels, *weights):
    return np.concatenate([w.T @ kernels @ w for w in weights])


def _off_grid_tail(dnorm, rates, cutoff, *weights):
    def tail(log_rate):
        kernel = np.exp(-np.exp(log_rate) * dnorm)
        return max(rejection(w.T @ kernel @ w, cutoff) for w in weights)

    log_rates = np.log(rates)
    # Probe every interval, then refine interior peaks in the merged sample.
    logs = np.sort(np.r_[log_rates, (log_rates[1:] + log_rates[:-1]) / 2])
    tails = np.array([tail(v) for v in logs])
    peak = max(tails[1::2], default=0.0)
    for k in range(1, len(logs) - 1):
        if tails[k] > max(tails[k - 1], tails[k + 1]) + 1e-8:
            fit = minimize_scalar(
                lambda v: -tail(v), bounds=(logs[k - 1], logs[k + 1]), method="bounded"
            )
            if not fit.success:
                raise RuntimeError("Off-grid rejection-tail maximization failed")
            peak = max(peak, -fit.fun)
    return peak


def main() -> int:
    rng = np.random.default_rng(101)
    n = 80
    c_ord = rng.uniform(0.0, 1.0, size=(n, 2))
    x_ord = rng.normal(size=n)
    x_lev = rng.normal(scale=0.3, size=n)
    x_lev[0], x_lev[1] = 6.0, -5.5
    centers = rng.uniform(0.1, 0.9, size=(8, 2))
    c_cl = np.vstack([c + rng.normal(scale=0.02, size=(10, 2)) for c in centers])
    fixtures = [
        ("ordinary_n80", c_ord, x_ord, 0.5 * x_ord + 0.8 * rng.normal(size=n)),
        ("concentrated_leverage_n80", c_ord, x_lev, 0.5 * x_lev + 0.8 * rng.normal(size=n)),
        (
            "clustered_n80",
            c_cl,
            x_ord,
            np.repeat(rng.normal(size=8), 10) + 0.25 * rng.normal(size=n),
        ),
    ]
    all_ok = True
    prefix_objectives = {}
    qs = np.arange(1, n)
    length_scale = np.exp(gammaln((qs + 1) / 2) - gammaln(qs / 2)) / np.sqrt(qs)
    print("=== V04: SCPC Full-Prefix (q = 1..79) and Mesh Gate ===")
    for name, coords, x, y in fixtures:
        df = pd.DataFrame({"s1": coords[:, 0], "s2": coords[:, 1], "x": x, "y": y})
        d = distances(coords)
        dnorm = d / np.max(d)
        fit = smf.ols("y ~ x", df).fit()
        _, _, directions, projection = regression(y, fit.model.exog)
        for avc in (0.0001, 0.003, 0.008, 0.03, 0.1):
            t0 = time.perf_counter()
            res = spatial_spur.scpc(
                fit,
                df,
                coords_euclidean=["s1", "s2"],
                avc=avc,
                nthreads=1,
                cv_tolerance=CV_TOLERANCE,
            )
            dt_ms = (time.perf_counter() - t0) * 1e3
            c0, c_end = res.c0_norm, res.c_end_norm
            rates = res.mesh_rates_norm
            kernels = np.concatenate([np.exp(-rates[:, None, None] * dnorm), (dnorm == 0)[None]])
            key = (dnorm.tobytes(), avc)
            if key not in prefix_objectives:
                oms = _family(kernels, _loc_basis(dnorm, c0))
                prefix_objectives[key] = length_scale * np.array(
                    [_worst_cv(oms[:, : q + 1, : q + 1]) for q in qs]
                )
            objective = prefix_objectives[key]
            q_best = int(np.argmin(objective)) + 1
            rel_gap = objective[res.q - 1] / objective[q_best - 1] - 1

            w_slope = conditional_weights(res.w, directions[:, 1], projection, np.eye(n))
            selected = _family(kernels, res.w, w_slope)
            old = _scpc_050_grid(dnorm, c0, avc)
            old_family = _family(np.exp(-old[:, None, None] * dnorm), res.w, w_slope)
            steps = math.ceil(math.log(c_end / c0) / math.log(1.025))
            dense = np.geomspace(c0, c_end, steps + 1)
            dense_family = _family(
                np.concatenate([np.exp(-dense[:, None, None] * dnorm), (dnorm == 0)[None]]),
                res.w,
                w_slope,
            )
            cv, cv_old, cv_dense = map(_worst_cv, (selected, old_family, dense_family))
            t_stat = abs(res.scpcstats[1, 2])
            p, p_old, p_dense = (
                max(rejection(om, t_stat, inclusive=True) for om in family)
                for family in (selected, old_family, dense_family)
            )
            max_tail = _off_grid_tail(dnorm, rates, res.critical_95[1], res.w, w_slope)
            cv_error = res.critical_95[1] - cv
            p_error = abs(res.scpcstats[1, 3] - p)
            cv_delta = abs(cv - cv_dense)
            p_delta = abs(p - p_dense)
            ok = (
                rel_gap <= 2e-3
                and -1e-7 <= cv_error <= CV_TOLERANCE + 1e-7
                and p_error <= 2e-6
                and cv_delta <= min(0.01, 0.005 * cv_dense)
                and p_delta <= P_TOLERANCE
                and max_tail <= ALPHA + P_TOLERANCE
            )
            all_ok = all_ok and ok
            if name == "ordinary_n80" and avc == 0.03:
                scaled = df.assign(s1=100 * df.s1, s2=100 * df.s2)
                scaled_result = spatial_spur.scpc(
                    fit,
                    scaled,
                    coords_euclidean=["s1", "s2"],
                    avc=avc,
                    nthreads=1,
                    cv_tolerance=CV_TOLERANCE,
                )
                assert scaled_result.q == res.q
                np.testing.assert_allclose(scaled_result.scpcstats, res.scpcstats, atol=1e-12)
                np.testing.assert_allclose(100 * scaled_result.c0, res.c0, rtol=1e-13)
                np.testing.assert_allclose(scaled_result.c0_norm, c0, rtol=1e-13)
            print(
                f"{name:26s} avc={avc:<6g} q={res.q:2d} q_best={q_best:2d} "
                f"L_gap={rel_gap:.3e} cv={cv:.7f} cv_error={cv_error:.2e} p_error={p_error:.2e} "
                f"d_cv_050={cv - cv_old:+.2e} d_p_050={p - p_old:+.2e} "
                f"d_cv_dense={cv_delta:.2e} d_p_dense={p_delta:.2e} "
                f"off_mesh_tail={max_tail:.7f} time={dt_ms:.1f}ms ok={ok}",
                flush=True,
            )

    chetty = (
        pd.read_csv(CHETTY_CSV)[["am", "fracblack", "lon", "lat"]].dropna().reset_index(drop=True)
    )
    fit_ch = smf.ols("am ~ fracblack", chetty).fit()
    for method, kw in (
        ("Exact", {"method": "exact"}),
        (
            "Nystrom",
            {"method": "nystrom", "landmarks": 150, "landmark_samples": 10, "large_n_seed": 7},
        ),
    ):
        t0 = time.perf_counter()
        res = spatial_spur.scpc(fit_ch, chetty, lon="lon", lat="lat", avc=0.03, nthreads=1, **kw)
        assert res.distance_units == "meters" and res.rate_units == "1/m"
        np.testing.assert_allclose(res.c0 * res.diameter, res.c0_norm, rtol=1e-14)
        print(
            f"  chetty_n709 {method:7s}: q={res.q} se={res.scpcstats[1, 1]:.6f} p={res.scpcstats[1, 3]:.6f} time={(time.perf_counter() - t0) * 1e3:.1f}ms"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
