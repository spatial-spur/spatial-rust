#!/usr/bin/env python3
"""Reproducible V04 SCPC full-prefix (q = 1..79) and mesh validation gate."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.integrate import quad
from scipy.optimize import brentq

import spatial_spur

CHETTY_CSV = Path(__file__).resolve().parent.parent / "python" / "spatial_spur" / "data" / "chetty.csv"


def _dist_norm(coords: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    return d / float(d.max())


def _loc_basis(dnorm: np.ndarray, c0: float) -> np.ndarray:
    n = dnorm.shape[0]
    m, r = n - 1, math.sqrt(n)
    k0 = np.exp(-c0 * dnorm)
    p = (k0.sum(axis=1) / r + k0[m, :]) / (r + 1.0)
    h = 0.5 * (t := k0[:m, :m] + (p.sum() / r + p[m]) / (r + 1.0) - p[:m, None] - p[None, :m]) + 0.5 * t.T
    vals, vecs = np.linalg.eigh(h)
    vecs = vecs[:, np.argsort(vals)[::-1]]
    s = vecs.sum(axis=0)
    w = np.empty((n, m), dtype=float)
    w[:m, :], w[m, :] = vecs - s / (r * (r + 1.0)), -s / r
    return np.column_stack([np.full(n, 1.0 / r), w])


def _imhof_tail(omega: np.ndarray, cv: float, q: int) -> float:
    w = np.array([1.0] + [-(cv * cv) / q] * q)
    vals, vecs = np.linalg.eigh(omega)
    s_o = (vecs * np.sqrt(np.maximum(vals, 0.0))[None, :]) @ vecs.T
    lams = np.linalg.eigvalsh(0.5 * ((m := (s_o * w[None, :]) @ s_o.T) + m.T))
    lams = lams[np.abs(lams) > 1e-14]
    def integrand(u: float) -> float:
        if u == 0.0:
            return 0.5 * float(lams.sum())
        return math.sin(0.5 * float(np.arctan(lams * u).sum())) * math.exp(-0.25 * float(np.log1p((lams * u) ** 2).sum())) / u

    return 0.5 + quad(integrand, 0.0, np.inf, epsabs=1e-12, epsrel=1e-10, limit=200)[0] / math.pi


def _worst_cv(omegas: np.ndarray, q: int, alpha: float = 0.05) -> float:
    cv = 0.0
    for om in omegas:
        if _imhof_tail(om, cv, q) > alpha:
            hi = max(1.0, cv * 2.0)
            while _imhof_tail(om, hi, q) > alpha:
                hi *= 2.0
            cv = float(brentq(lambda c: _imhof_tail(om, c, q) - alpha, 0.0, hi, xtol=1e-7))
    return cv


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
        ("clustered_n80", c_cl, x_ord, np.repeat(rng.normal(size=8), 10) + 0.25 * rng.normal(size=n)),
    ]
    all_ok = True
    print("=== V04: SCPC Full-Prefix (q = 1..79) and Mesh Gate ===")
    for name, coords, x, y in fixtures:
        df = pd.DataFrame({"s1": coords[:, 0], "s2": coords[:, 1], "x": x, "y": y})
        dnorm = _dist_norm(coords)
        fit = smf.ols("y ~ x", df).fit()
        for avc in (0.0001, 0.003, 0.008, 0.03, 0.1):
            t0 = time.perf_counter()
            res = spatial_spur.scpc(fit, df, coords_euclidean=["s1", "s2"], avc=avc, nthreads=1)
            dt_ms = (time.perf_counter() - t0) * 1e3
            c0, c_end = res.c0_norm, float(res.mesh_rates_norm[-1])
            rates_110 = np.asarray(res.mesh_rates_norm, dtype=float)
            w_full = _loc_basis(dnorm, c0)
            oms_110 = np.array([w_full.T @ np.exp(-r * dnorm) @ w_full for r in rates_110] + [w_full.T @ w_full])
            l_by_q = {}
            r_vals = [1.0 / math.sqrt(math.pi), 0.5 * math.sqrt(math.pi)]
            for q in range(1, n):
                if q > 2:
                    r_vals[q % 2 == 0] *= (q - 1) / (q - 2)
                l_by_q[q] = _worst_cv(oms_110[:, : q + 1, : q + 1], q) * r_vals[q % 2 == 0] / math.sqrt(q)
            q_best = min(l_by_q, key=lambda q: (l_by_q[q], q))
            rel_gap = (l_by_q[res.q] - l_by_q[q_best]) / l_by_q[q_best]

            def grid(ratio: float) -> np.ndarray:
                m = 1 if c_end <= c0 else int(math.ceil(math.log(c_end / c0) / math.log(ratio))) + 1
                return np.array([c0]) if m == 1 else c0 * (c_end / c0) ** (np.arange(m) / (m - 1))

            w_c = np.asarray(res.w, dtype=float)
            w_s = w_c[:, :, 1] if w_c.ndim == 3 else w_c
            oms_c = {r: np.array([w_s.T @ np.exp(-v * dnorm) @ w_s for v in (rates_110 if r == 1.10 else grid(r))] + [w_s.T @ w_s]) for r in (1.10, 1.05, 1.025)}
            cv_110, cv_105, cv_1025 = (_worst_cv(oms_c[r], res.q) for r in (1.10, 1.05, 1.025))
            t_stat = abs(float(res.scpcstats[1, 2]))
            dp = abs(max(_imhof_tail(om, t_stat, res.q) for om in oms_c[1.10]) - max(_imhof_tail(om, t_stat, res.q) for om in oms_c[1.025]))
            ok = rel_gap <= 2e-3 and abs(cv_110 - cv_1025) <= 2e-3
            all_ok = all_ok and ok
            print(f"  {name:26s} avc={avc:<6g} q_sel={res.q:2d} q_best(1..79)={q_best:2d} rel_gap={rel_gap:+.3e} d_cv(1.10-1.05)={abs(cv_110-cv_105):.2e} d_cv(1.10-1.025)={abs(cv_110-cv_1025):.2e} dp(1.025)={dp:.2e} time={dt_ms:.1f}ms ok={ok}")

    chetty = pd.read_csv(CHETTY_CSV)[["am", "fracblack", "lon", "lat"]].dropna().reset_index(drop=True)
    fit_ch = smf.ols("am ~ fracblack", chetty).fit()
    for method, kw in (("Exact", {"method": "exact"}), ("Nystrom", {"method": "nystrom", "landmarks": 150, "landmark_samples": 10, "large_n_seed": 7})):
        t0 = time.perf_counter()
        res = spatial_spur.scpc(fit_ch, chetty, lon="lon", lat="lat", avc=0.03, nthreads=1, **kw)
        print(f"  chetty_n709 {method:7s}: q={res.q} se={res.scpcstats[1,1]:.6f} p={res.scpcstats[1,3]:.6f} time={(time.perf_counter()-t0)*1e3:.1f}ms")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
