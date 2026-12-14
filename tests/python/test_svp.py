"""Tests for svptest and svpscale."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from spatial_spur import (
    TiedEigenspaceError,
    build_info,
    load_chetty_data,
    svpscale,
    svptest,
)


def _synthetic_ols_df(n: int = 45, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c1 = rng.uniform(0.0, 10.0, size=n)
    c2 = rng.uniform(0.0, 10.0, size=n)
    x = rng.normal(1.0, 0.7, size=n)
    z = rng.normal(0.0, 0.5, size=n)
    beta = 0.5 + 0.35 * (c1 - 5.0)
    y = 1.2 + beta * x + 0.4 * z + rng.normal(0.0, 0.3, size=n)
    return pd.DataFrame({"y": y, "x": x, "z": z, "c1": c1, "c2": c2})


def test_build_info_exposes_090_and_svp_api():
    info = build_info()
    assert info["spec_version"] == "0.9.0"
    assert info["api_version"] == 10
    assert info["spur_api_version"] == 7
    assert info["svp_api_version"] == 1


def test_svptest_ols_auto_q_and_imhof_scipy_crosscheck():
    df = _synthetic_ols_df(45, seed=11)
    fit = smf.ols("y ~ x + z", df).fit()

    res = svptest(fit, df, coords_euclidean=("c1", "c2"), parm="x", nthreads=1)
    assert res.q >= 2 and res.q <= 50
    assert res.q_auto
    assert res.coef_names == ("x",)
    assert res.pvalue[0] < 0.05
    assert res.reject_05 == (True,)
    assert res.cv_01 > res.cv_05 > res.cv_10
    assert len(res.q_candidates) >= 1
    assert res.backend == "rust"
    assert repr(res).startswith("SVPTestResult(")
    assert "SVP stability test" in res.summary()

    # Fixed q and explicit coords match frame-matched result.
    res_q = svptest(fit, df, coords_euclidean=("c1", "c2"), parm=["x", "z"], q=6, nthreads=2)
    res_coords = svptest(fit, coords=df[["c1", "c2"]].to_numpy(), parm=["x", "z"], q=6)
    np.testing.assert_allclose(res_q.statistic, res_coords.statistic, rtol=1e-12)
    np.testing.assert_allclose(res_q.pvalue, res_coords.pvalue, rtol=1e-9)

    # Independent SciPy Imhof cross-check using actual returned svptest eigenvalues & statistic.
    scipy_integrate = pytest.importorskip("scipy.integrate")

    def imhof_exceeds(weights: np.ndarray) -> float:
        def integrand(t: float) -> float:
            return float(
                np.sin(0.5 * np.sum(np.arctan(weights * t)))
                / (t * np.prod((1.0 + (weights * t) ** 2) ** 0.25))
            )

        val, _ = scipy_integrate.quad(integrand, 1e-10, 5000.0, limit=300)
        return float(0.5 + val / np.pi)

    for j in range(len(res_q.statistic)):
        p_inf = imhof_exceeds(res_q.eigenvalues - res_q.statistic[j])
        assert res_q.pvalue[j] >= p_inf - 1e-8
    # At the independence limit (c -> inf), Omega_q = I_q must also have exceedance <= alpha.
    assert imhof_exceeds(res_q.eigenvalues - res_q.cv_05) <= 0.05 + 1e-7

    # alpha != 0.05 populates cv_alpha / reject_alpha matching standard level.
    res_a10 = svptest(fit, df, coords_euclidean=("c1", "c2"), parm="x", q=6, alpha=0.10)
    assert abs(res_a10.cv_alpha - res_a10.cv_10) < 1e-12
    assert res_a10.reject_alpha == res_a10.reject_10

    # Duplicate and empty parm fail fast before native call.
    with pytest.raises(ValueError, match="duplicate"):
        svptest(fit, df, coords_euclidean=("c1", "c2"), parm=["x", "x"])
    with pytest.raises(ValueError, match="at least one"):
        svptest(fit, df, coords_euclidean=("c1", "c2"), parm=[])


def test_svptest_clustering_nystrom_and_tied_error():
    df = _synthetic_ols_df(40, seed=19)
    # Two observations per spatial site -> 20 sites.
    df2 = df.assign(
        site=np.arange(40) % 20,
        c1=df["c1"].iloc[np.arange(40) % 20].to_numpy(),
        c2=df["c2"].iloc[np.arange(40) % 20].to_numpy(),
    ).reset_index(drop=True)
    fit = smf.ols("y ~ x", df2).fit()
    res_cl = svptest(fit, df2, coords_euclidean=("c1", "c2"), cluster="site", parm="x", q=4)
    assert res_cl.n_obs == 40
    assert res_cl.n_sites == 20
    assert res_cl.q == 4

    # Nyström mode matches exact when landmarks >= n_sites and reports Nyström settings.
    res_ny = svptest(
        fit,
        df2,
        coords_euclidean=("c1", "c2"),
        cluster="site",
        parm="x",
        q=4,
        method="nystrom",
        landmarks=20,
        landmark_samples=3,
    )
    assert "Nystrom:" in res_ny.summary()
    np.testing.assert_allclose(res_cl.statistic, res_ny.statistic, rtol=1e-11)

    # Regular 3D cube has 3-way leading LBM eigenvalue tie -> q=2 raises TiedEigenspaceError.
    cube = pd.DataFrame(
        [(x, y, z) for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
        columns=["c1", "c2", "c3"],
    )
    cube["x"] = np.linspace(1.0, 2.0, 8)
    cube["y"] = cube["c1"] * cube["x"] + np.array([0.1, -0.2, 0.3, -0.1, 0.2, -0.3, 0.1, -0.1])
    fit_cube = smf.ols("y ~ x", cube).fit()
    with pytest.raises(TiedEigenspaceError):
        svptest(fit_cube, cube, coords_euclidean=("c1", "c2", "c3"), parm="x", q=2)


def test_svpscale_and_multiplier_reuse_and_chetty():
    df = _synthetic_ols_df(35, seed=23)
    fit = smf.ols("y ~ x", df).fit()

    s1 = svpscale(
        fit,
        df,
        coords_euclidean=("c1", "c2"),
        parm="x",
        q=5,
        reference_distance=2.5,
        nrep=3000,
        nthreads=1,
    )
    assert s1.converged
    assert s1.backend == "rust"
    assert repr(s1).startswith("SVPScaleResult(")
    assert s1.multipliers.shape == (100,)
    assert np.all(s1.multipliers >= 0.0)
    assert s1.kappa_unit[0] > 0.0
    assert "SVP variation scale" in s1.summary()

    # Auto-q, Nyström mode, and unconverged warning.
    s_auto = svpscale(fit, df, coords_euclidean=("c1", "c2"), parm="x", nrep=1000, nthreads=1)
    assert s_auto.q_auto and 2 <= s_auto.q <= 50
    s_ny = svpscale(
        fit,
        df,
        coords_euclidean=("c1", "c2"),
        parm="x",
        q=5,
        nrep=600,
        method="nystrom",
        landmarks=25,
        landmark_samples=3,
    )
    assert "Nystrom:" in s_ny.summary()
    with pytest.warns(UserWarning, match="did not reach full convergence"):
        s_unconv = svpscale(
            fit, df, coords_euclidean=("c1", "c2"), parm="x", q=5, nrep=500, max_iter=1
        )
    assert not s_unconv.converged

    # Reuse multipliers via SVPScaleResult and raw array.
    s2 = svpscale(
        fit,
        df,
        coords_euclidean=("c1", "c2"),
        parm="x",
        reference_distance=2.5,
        multipliers=s1,
    )
    s3 = svpscale(
        fit,
        df,
        coords_euclidean=("c1", "c2"),
        parm="x",
        q=5,
        reference_distance=2.5,
        multipliers=s1.multipliers,
    )
    np.testing.assert_allclose(s1.kappa_unit, s2.kappa_unit, rtol=1e-12)
    np.testing.assert_allclose(s1.sigma_delta_beta, s3.sigma_delta_beta, rtol=1e-12)

    # Mismatched avc, q, spatial map, or boolean multipliers fail fast.
    with pytest.raises(ValueError, match="avc"):
        svpscale(fit, df, coords_euclidean=("c1", "c2"), avc=0.02, multipliers=s1)
    with pytest.raises(ValueError, match="q"):
        svpscale(fit, df, coords_euclidean=("c1", "c2"), q=6, multipliers=s1)
    with pytest.raises(ValueError, match="different spatial map"):
        svpscale(
            fit,
            df.assign(c1=df["c1"] + 0.1),
            coords_euclidean=("c1", "c2"),
            multipliers=s1,
        )
    with pytest.raises(TypeError, match="real numeric"):
        svpscale(fit, df, coords_euclidean=("c1", "c2"), q=5, multipliers=[True] * 100)

    # Chetty commuting-zone geographic smoke test.
    chetty = (
        load_chetty_data()
        .query("state not in ['AK', 'HI']")
        .dropna(subset=["am", "fracblack", "lat", "lon"])
    )
    fit_c = smf.ols("am ~ fracblack", chetty).fit()
    t_c = svptest(fit_c, chetty, lon="lon", lat="lat", parm="fracblack", q=15)
    assert t_c.n_sites == len(chetty)
    assert t_c.distance_units == "meters"
    assert 0.0 <= t_c.pvalue[0] <= 1.0


def test_svp_pyfixest_fe_and_2sls():
    pf = pytest.importorskip("pyfixest")
    rng = np.random.default_rng(101)
    n = 60
    fe = np.repeat(np.arange(6), 10)
    z = rng.normal(size=n)
    c1 = rng.uniform(0.0, 10.0, size=n)
    c2 = rng.uniform(0.0, 10.0, size=n)
    u = rng.normal(scale=0.3, size=n)
    x = 0.8 * z + 0.4 * u + 0.5 * fe + rng.normal(scale=0.3, size=n)
    y = (0.5 + 0.4 * (c1 - 5.0)) * x + 0.3 * fe + u
    df = pd.DataFrame({"y": y, "x": x, "z": z, "fe": fe, "c1": c1, "c2": c2})

    iv = pf.feols("y ~ 1 | fe | x ~ z", data=df)
    res_iv = svptest(iv, df, coords_euclidean=("c1", "c2"), parm="x", q=5)
    assert res_iv.estimator == "2sls"
    assert np.isfinite(res_iv.statistic[0])
    sc_iv = svpscale(iv, df, coords_euclidean=("c1", "c2"), parm="x", q=5, nrep=1500)
    assert sc_iv.estimator == "2sls"
    assert np.isfinite(sc_iv.kappa_unit[0])

    # Absorbed one-way FE matches explicit dummy-variable OLS on within-demeaned x.
    fe_ols = pf.feols("y ~ x | fe", data=df)
    x_within = df["x"] - df.groupby("fe")["x"].transform("mean")
    dummy_ols = smf.ols("y ~ x_within + C(fe)", df.assign(x_within=x_within)).fit()
    t_fe = svptest(fe_ols, df, coords_euclidean=("c1", "c2"), parm="x", q=5)
    t_dum = svptest(dummy_ols, df, coords_euclidean=("c1", "c2"), parm="x_within", q=5)
    np.testing.assert_allclose(t_fe.statistic, t_dum.statistic, rtol=1e-12)
    np.testing.assert_allclose(t_fe.pvalue, t_dum.pvalue, rtol=1e-10)
