import warnings
from itertools import product

import numpy as np
import pandas as pd
import pytest
from spatial_spur import (
    load_chetty_data,
    spur,
    spurhalflife,
    spurhalflife_point,
    spurtest_i0,
    spurtest_i0resid,
    spurtest_i1,
    spurtest_i1resid,
    spurtransform,
)

from reference.spatial import brownian_gls, distances


def test_geographic_nearest_neighbors_and_iso_radius():
    d = pd.DataFrame({"lon": -120 + np.arange(17) / 4, "lat": 0, "y": np.arange(17)})
    nn = spurtransform("~y", d, transformation="nn", lon="lon", lat="lat", nthreads=1)
    np.testing.assert_array_equal(nn.h_y, np.r_[-1, np.zeros(15), 1])
    coords = pd.DataFrame({"s": [0.0, 0.0, 1.0, 2.1], "y": [2, 6, 9, 10]})
    iso = spurtransform(
        "y", coords, coords_euclidean=["s"], transformation="iso", radius=1, nthreads=1
    )
    np.testing.assert_array_equal(iso.h_y, [-4, 4, 0, 0])
    nn = spurtransform("y", coords, coords_euclidean=["s"], transformation="nn", nthreads=1)
    np.testing.assert_allclose(nn.h_y, [-7, -3, 5, 1])


def test_native_cluster_rejects_unaligned_empty_indices():
    from spatial_spur import _native

    storage = np.empty(2, dtype=np.int64)
    clusters = np.ndarray((0,), dtype=storage.dtype, buffer=storage, offset=1)
    assert clusters.ctypes.data % clusters.dtype.alignment != 0
    with pytest.raises(ValueError, match="cluster_id length mismatch"):
        _native.run_spur_transform("cluster", 2, [1.0, 2.0], cluster_id=clusters, nthreads=1)


def test_stable_neighbors_under_common_offsets():
    d = pd.DataFrame({"s": np.arange(1000), "y": (np.arange(1000) % 13) / 8})
    args = {"coords_euclidean": ["s"], "transformation": "iso", "radius": 2000, "nthreads": 2}
    ref = spurtransform("y", d, **args)
    np.testing.assert_array_equal(ref.h_y, spurtransform("y", d.assign(y=d.y + 1e12), **args).h_y)
    np.testing.assert_array_equal(spurtransform("y", d.assign(y=1e12), **args).h_y, 0)
    d = pd.DataFrame({"s": [-1.0, 0.0, 1.0], "y": [1.0, 4.0, 3.0]})
    assert spurtransform("y", d, coords_euclidean=["s"], transformation="nn").h_y[1] == 2.0


def test_lbmgls_and_pipeline_use_fitted_sample_and_named_inputs():
    rng = np.random.default_rng(19)
    d = pd.DataFrame(rng.normal(size=(48, 4)), columns=["a", "b", "y", "x"])
    d.loc[[4, 5], "y"] = np.nan
    clean = d.dropna()
    expected = brownian_gls(clean[["y", "x"]].to_numpy(), distances(clean[["a", "b"]].to_numpy()))
    options = {"coords_euclidean": ["a", "b"], "backend": "rust", "nthreads": 1}
    separate = spurtransform("y~x", clean, **options)
    np.testing.assert_allclose(separate[["h_y", "h_x"]], expected, atol=1e-11)
    draws = rng.standard_normal((4, 240))
    tuning = rng.standard_normal((4, 240))
    result = spur("y~x", d, q=4, draws=draws, tuning_draws=tuning, **options)
    np.testing.assert_allclose(result.transformed_data[["h_y", "h_x"]], expected, atol=1e-11)
    assert result.levels.n_obs == result.transformed.n_obs == len(clean)
    single = spurtest_i0("y", clean, q=4, draws=draws, tuning_draws=tuning, **options)
    # Likelihood ratio is basis-orientation invariant between full pipeline eigensolve and partial standalone solve.
    assert np.isclose(single.lr, result.tests["i0"].lr, rtol=0, atol=1e-12)
    assert single.simulation.inference_draws == single.simulation.tuning_draws == 240
    assert single.simulation.seed is None
    with pytest.raises(ValueError, match="separate tuning draw"):
        spurtest_i0("y", clean, q=4, draws=draws, **options)


def test_pipeline_and_residual_diagnostics_preserve_formula_terms():
    rng = np.random.default_rng(27)
    data = pd.DataFrame(rng.normal(size=(60, 4)), columns=["a", "b", "y", "x"])
    data["group"] = pd.Categorical(np.tile(["a", "b", "c"], 20))
    data.loc[14, "x"] = np.nan

    def squared(values):
        return values**2

    draws = rng.standard_normal((4, 240))
    options = {
        "coords_euclidean": ["a", "b"],
        "q": 4,
        "draws": draws,
        "tuning_draws": rng.standard_normal(draws.shape),
        "nthreads": 1,
    }
    formula = "y ~ C(group) + squared(x)"
    result = spur(formula, data, **options)
    assert result.levels.table.index.tolist() == [
        "Intercept",
        "C(group)[T.b]",
        "C(group)[T.c]",
        "squared(x)",
    ]
    assert result.levels.observations.equals(data.index.delete(14))
    assert "h_squared(x)" in result.transformed_data
    transform_options = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    separate = spurtransform(formula, data, **transform_options)
    columns = result.transformed_data.columns[len(data.columns) :]
    assert separate.columns[len(data.columns) :].equals(columns)
    np.testing.assert_allclose(
        separate.loc[result.observations, columns], result.transformed_data[columns]
    )
    no_intercept = spurtransform("y ~ 0 + C(group) + x", data, **transform_options)
    assert no_intercept.columns[len(data.columns) :].tolist() == [
        "h_y",
        "h_C(group)[a]",
        "h_C(group)[b]",
        "h_C(group)[c]",
        "h_x",
    ]
    direct = spurtest_i1resid(formula, data, **options)
    assert direct.pvalue == result.tests["i1resid"].pvalue
    np.testing.assert_allclose(direct.lr, result.tests["i1resid"].lr)
    # Any explicit separable nonzero constant column succeeds in spur().
    sep = spur("y ~ 0 + my_const + x", data.assign(my_const=2.5), **options)
    assert sep.levels.n_obs == result.levels.n_obs
    # Full-indicator parameterization without a separable constant works in residual SPUR tests
    # but is rejected by the combined spur() workflow.
    clean_row_check = data.dropna()
    assert spurtest_i0resid("y ~ 0 + C(group) + x", data, **options).n_obs == len(clean_row_check)
    with pytest.raises(ValueError, match="separable nonzero constant"):
        spur("y ~ 0 + C(group) + x", data, **options)


def test_spurtransform_fits_stateful_terms_on_the_spatial_sample():
    rng = np.random.default_rng(654)
    data = pd.DataFrame(rng.normal(size=(40, 3)), columns=["s", "y", "x"])
    data.index = pd.Index([f"row-{i}" for i in range(len(data))], name="id")
    data["group"] = np.tile(["a", "b"], 20)
    excluded = data.index[5]
    data.loc[excluded, ["s", "group", "x"]] = [np.nan, None, 1000.0]
    formula = "y ~ standardize(x)"
    columns = ["h_y", "h_standardize(x)"]

    options = {"coords_euclidean": ["s"], "nthreads": 1}
    fit = spur(formula, data, q=4, nrep=99, nrep_tune=31, uncond=True, **options)
    separate = spurtransform(formula, data, **options)
    assert separate.index.equals(data.index)
    assert separate.loc[excluded, columns].isna().all()
    np.testing.assert_allclose(
        separate.loc[fit.observations, columns], fit.transformed_data[columns]
    )

    cluster_options = {"transformation": "cluster", "clustvar": "group", "nthreads": 1}
    cluster = spurtransform(formula, data, **cluster_options)
    clean = data.drop(index=excluded).copy()
    clean["scaled"] = (clean.x - clean.x.mean()) / clean.x.std(ddof=0)
    expected = spurtransform(["y", "scaled"], clean, **cluster_options)
    assert cluster.loc[excluded, columns].isna().all()
    np.testing.assert_allclose(cluster.loc[clean.index, columns], expected[["h_y", "h_scaled"]])


def test_spurtransform_evaluates_formulas_with_original_row_labels():
    rng = np.random.default_rng(716)
    data = pd.DataFrame(
        rng.normal(size=(40, 3)), columns=["s", "y", "x"], index=pd.Index(101 + 2 * np.arange(40))
    )
    data.loc[105, "s"] = np.nan
    data.loc[113, "x"] = np.nan

    def by_label(values):
        return values * (values.index % 3 + 1)

    formula = "y ~ by_label(x)"
    options = {"coords_euclidean": ["s"], "nthreads": 1}
    fit = spur(formula, data, q=12, nrep=99, nrep_tune=31, uncond=True, **options)
    separate = spurtransform(formula, data, **options)
    columns = ["h_y", "h_by_label(x)"]
    assert separate.index.equals(data.index)
    assert separate.loc[[105, 113], columns].isna().all().all()
    np.testing.assert_allclose(
        separate.loc[fit.observations, columns], fit.transformed_data[columns]
    )


def test_spurtransform_restores_formula_rows_with_duplicate_labels():
    data = pd.DataFrame(
        {
            "group": [0, 0, 0, 0, np.nan, 0],
            "y": [2, 3, 6, 8, 10, 12],
            "x": [np.nan, 3, 5, np.nan, 7, 12],
        },
        index=pd.Index([101, 101, 104, 104, 110, 114], name="id"),
    )

    def by_label(values):
        return values * (values.index % 3 + 1)

    out = spurtransform("y ~ by_label(x)", data, transformation="cluster", clustvar="group")
    assert out.index.equals(data.index)
    np.testing.assert_allclose(out["h_y"], [np.nan, -4, -1, np.nan, np.nan, 5])
    np.testing.assert_allclose(out["h_by_label(x)"], [np.nan, -3, 3, np.nan, np.nan, 0], atol=1e-12)


def test_half_life_saved_units_and_components():
    d = load_chetty_data().loc[:, ["lat", "lon", "am"]].dropna().iloc[:39]
    draws = np.random.default_rng(14).standard_normal((4, 256))
    opts = {"lon": "lon", "lat": "lat", "q": 4, "draws": draws, "backend": "rust", "nthreads": 1}
    raw = spurhalflife("am", d, **opts)
    normalized = spurhalflife("am", d, normdist=True, **opts)
    assert raw.distance_units == "meters"
    assert str(normalized).startswith(
        "95% spatial half-life detected numerical confidence set (sample diameters; status="
    )
    np.testing.assert_allclose(raw.components, normalized.components * raw.max_dist)
    np.testing.assert_allclose(raw.hl_grid, normalized.hl_grid * raw.max_dist)
    assert raw.simulation.tuning_draws == 0


def test_i1_gaussian_calibration_against_independent_angular_ratio():
    from spatial_spur import spurtest_i1

    from reference.spatial import i1_calibration

    rng = np.random.default_rng(713)
    d = pd.DataFrame(rng.normal(size=(36, 3)), columns=["a", "b", "y"])
    # Dense and native eigensolvers may choose opposite eigenvector signs.
    # Complete sign orbits give both providers the same finite-draw ranks.
    signs = np.array(list(product((-1.0, 1.0), repeat=4)))
    inference, tuning = [
        (draws * signs).reshape(-1, 4).T for draws in rng.standard_normal((2, 16, 1, 4))
    ]
    result = spurtest_i1(
        "y",
        d,
        coords_euclidean=["a", "b"],
        q=4,
        nthreads=1,
        draws=inference,
        tuning_draws=tuning,
    )
    dmat = distances(d[["a", "b"]].to_numpy())
    rate = np.inf if result.alternative_is_exact_limit else result.c_a_norm
    lr, pvalue, cutoffs = i1_calibration(d.y.to_numpy(), dmat, 4, rate, inference)
    assert result.pvalue == pvalue
    np.testing.assert_allclose(result.lr, lr, rtol=1e-11)
    np.testing.assert_allclose(result.cvalue, cutoffs, rtol=1e-11)


def test_nn_tolerance_preserves_ties_and_distinguishes_resolved_neighbors():
    # V09(a): (0, 1, 17/8) with y=(0, 1, 4) shifted by 10^15 preserves exact distances & unique NN.
    base_1d = pd.DataFrame({"s": [0.0, 1.0, 17.0 / 8.0], "y": [0.0, 1.0, 4.0]})
    shifted_1d = base_1d.assign(s=base_1d["s"] + 1e15)
    opts_1d = {"coords_euclidean": ["s"], "transformation": "nn", "nthreads": 1}
    assert np.allclose(
        spurtransform("y", base_1d, **opts_1d)["h_y"].to_numpy(), [-1.0, 1.0, 3.0], atol=1e-12
    )
    assert np.allclose(
        spurtransform("y", shifted_1d, **opts_1d)["h_y"].to_numpy(), [-1.0, 1.0, 3.0], atol=1e-12
    )

    # V09(b): 0.1-degree and 0.01-degree longitude grids preserve two-sided ties under 1e-11 rule.
    for step in (0.1, 0.01):
        geo = pd.DataFrame(
            {
                "lon": -120.0 + step * np.arange(4),
                "lat": np.zeros(4),
                "y": np.arange(4, dtype=float),
            }
        )
        tr = spurtransform("y", geo, lon="lon", lat="lat", transformation="nn", nthreads=1)
        assert tr["h_y"].iloc[1] == 0.0
    near_geo = pd.DataFrame(
        {
            "lon": [-120.0, -120.0 - 0.1, -120.0 + 0.100001],
            "lat": np.zeros(3),
            "y": [10.0, 2.0, 99.0],
        }
    )
    assert (
        spurtransform("y", near_geo, lon="lon", lat="lat", transformation="nn", nthreads=1)[
            "h_y"
        ].iloc[0]
        == 8.0
    )


def test_spur_booleans_nullable_formulas_self_col_and_summaries():
    rng = np.random.default_rng(77)
    d = pd.DataFrame(
        {
            "a": rng.normal(size=30),
            "b": rng.normal(size=30),
            "y": pd.Series(rng.normal(size=30), dtype="Float64"),
            "x": pd.Series(rng.normal(size=30), dtype="Float64"),
            "self": rng.normal(size=30),
        }
    )
    d.loc[2, "y"] = pd.NA
    d.loc[5, "x"] = pd.NA
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}

    with pytest.raises((TypeError, ValueError)):
        spurhalflife("y", d, level=True, q=4, nrep=50, **opts)
    with pytest.raises((TypeError, ValueError)):
        spurtransform("y", d, transformation="iso", radius=True, **opts)
    with pytest.raises((TypeError, ValueError)):
        spur("y ~ x", d, q=4, nrep=50, avc=True, **opts)

    tr = spurtransform("y ~ I(x ** 2) + self", d, transformation="lbmgls", **opts)
    assert "h_y" in tr.columns and "h_I(x ** 2)" in tr.columns and "h_self" in tr.columns
    assert np.isnan(tr.loc[2, "h_y"]) and np.isnan(tr.loc[5, "h_y"])
    assert tr["h_y"].notna().sum() == 28

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t_res = spurtest_i0("y", d.dropna(), q=4, nrep=80, **opts)
        hl_res = spurhalflife("y", d.dropna(), q=4, nrep=10, level=95, **opts)
        s_res = spur("y ~ x", d, q=4, nrep=80, **opts)
    assert any("unattainable" in str(w.message) for w in caught)
    assert any("few spatial contrasts" in str(w.message) for w in caught)
    assert t_res.cvalue_mat.shape == (len(t_res.null_grid), 3)
    assert (
        len(t_res.null_grid)
        == len(t_res.mesh_rates_norm) + 1
        == len(t_res.mesh_is_exact_limit)
        <= 514
    )
    assert not any(t_res.mesh_is_exact_limit[:-1])
    assert t_res.mesh_is_exact_limit[-1]
    assert "P-value:" in t_res.summary() and repr(t_res).startswith("TestResult(")
    assert "half-life" in hl_res.summary() and repr(hl_res).startswith("HalfLifeResult(")
    assert "SPUR diagnostic p-values" in s_res.summary()
    assert s_res.transformed.table.index.tolist() == ["x"]
    assert s_res.whitening_rank > 0 and s_res.n_excluded == 2


def test_spur_rejects_zero_draws_reports_25_draw_power_and_is_row_permutation_invariant():
    from spatial_spur import spurtest_i1

    d = pd.DataFrame(
        {
            "s": np.linspace(0.0, 1.0, 24),
            "y": np.sin(np.linspace(0.2, 2.7, 24)),
        }
    )
    opts = {"coords_euclidean": ["s"], "q": 4, "nthreads": 1}
    zeros = np.zeros((4, 25))
    valid = np.random.default_rng(11).standard_normal((4, 25))
    for fn in (spurtest_i0, spurtest_i1):
        with pytest.raises(ValueError, match="positive column norms"):
            fn("y", d, draws=zeros, tuning_draws=valid, **opts)
        with pytest.raises(ValueError, match="positive column norms"):
            fn("y", d, draws=valid, tuning_draws=zeros, **opts)

    tuned = spurtest_i0("y", d, nrep=25, seed=9, **opts)
    assert tuned.best_tuning_power is not None and np.isfinite(tuned.best_tuning_power)

    rng = np.random.default_rng(31)
    draws = rng.standard_normal((4, 80))
    tuning = rng.standard_normal((4, 80))
    d_rev = d.iloc[::-1].reset_index(drop=True)
    for fn in (spurtest_i0, spurtest_i1):
        a = fn("y", d, draws=draws, tuning_draws=tuning, **opts)
        b = fn("y", d_rev, draws=draws, tuning_draws=tuning, **opts)
        assert np.isclose(a.lr, b.lr, rtol=0, atol=1e-11)
        assert np.isclose(a.pvalue, b.pvalue, rtol=0, atol=1e-12)
        assert np.isclose(a.ha_param, b.ha_param, rtol=0, atol=1e-11)


def test_spur_explicit_draws_are_scale_invariant():
    from spatial_spur import spurtest_i0resid, spurtest_i1

    rng = np.random.default_rng(109)
    d = pd.DataFrame(
        {
            "a": rng.normal(size=24),
            "b": rng.normal(size=24),
            "x": rng.normal(size=24),
        }
    )
    d["y"] = 0.5 + 1.2 * d["x"] + rng.normal(scale=0.5, size=24)
    draws = rng.standard_normal((4, 100))
    tuning = rng.standard_normal((4, 100))
    opts = {"coords_euclidean": ["a", "b"], "q": 4, "nthreads": 1}

    for fn, target in (
        (spurtest_i0, "y"),
        (spurtest_i1, "y"),
        (spurtest_i0resid, "y ~ x"),
        (spurtest_i1resid, "y ~ x"),
    ):
        base = fn(target, d, draws=draws, tuning_draws=tuning, **opts)
        for factor in (1e170, 1e-170):
            scaled = fn(target, d, draws=draws * factor, tuning_draws=tuning * factor, **opts)
            assert scaled.pvalue == base.pvalue
            assert np.all(np.isfinite(scaled.cvalue))
            np.testing.assert_allclose(scaled.cvalue, base.cvalue, rtol=1e-12, atol=1e-12)
            assert np.isclose(scaled.ha_param, base.ha_param, rtol=1e-12, atol=1e-12)

    hl_base = spurhalflife("y", d, draws=draws, **opts)
    for factor in (1e170, 1e-170):
        hl_scaled = spurhalflife("y", d, draws=draws * factor, **opts)
        np.testing.assert_allclose(hl_scaled.components, hl_base.components, rtol=1e-12, atol=1e-12)


def test_v09_v10_core_rng_seed_domain_unequal_tuning_point_null_and_metadata():
    rng = np.random.default_rng(701)
    d = pd.DataFrame(
        {
            "lon": -120.0 + 0.5 * rng.uniform(size=36),
            "lat": 35.0 + 0.5 * rng.uniform(size=36),
            "x": rng.normal(size=36),
        }
    )
    d["y"] = 0.5 + 1.3 * d["x"] + rng.normal(scale=0.4, size=36)
    opts = {"lon": "lon", "lat": "lat", "q": 4, "nthreads": 1}

    # Seed=None rejected; uint32 boundary 2^32 - 1 accepted; caller NumPy RNG untouched.
    with pytest.raises(ValueError, match="seed=None"):
        spurtest_i0("y", d, seed=None, nrep=50, **opts)
    state_before = np.random.get_state()[1].copy()
    r1 = spurtest_i0("y", d, seed=2**32 - 1, nrep=60, nrep_tune=25, **opts)
    r2 = spurtest_i0("y", d, seed=2**32 - 1, nrep=60, nrep_tune=25, **opts)
    np.testing.assert_array_equal(state_before, np.random.get_state()[1])
    assert r1.pvalue == r2.pvalue and r1.simulation.tuning_draws == 25
    assert r1.draw_provenance["b_tuning"] == 25 and r1.draw_provenance["seed"] == 2**32 - 1
    with pytest.raises(ValueError):
        spurtest_i0("y", d, seed=2**32, nrep=50, **opts)

    # Point-null matches full confidence-set trace and supports infinity.
    hl = spurhalflife("y", d, nrep=120, seed=42, **opts)
    pt = spurhalflife_point("y", d, hl.trace[1]["h_phys"], nrep=120, seed=42, **opts)
    assert pt.exceedance_count == hl.trace[1]["exceedance_count"]
    assert pt.pvalue == hl.trace[1]["pvalue"]
    pt_inf = spurhalflife_point("y", d, np.inf, nrep=120, seed=42, **opts)
    assert pt_inf.t0 == 1.0 and pt_inf.accepted == hl.exact_inf_accepted

    # Standalone transform metadata and single-sample combined coordinate NA exclusion.
    tr_lbm = spurtransform("y", d, transformation="lbmgls", lon="lon", lat="lat", nthreads=1)
    assert tr_lbm.attrs["spatial_spur"]["whitening_rank"] >= 2
    d_miss = d.copy()
    d_miss.loc[3, "lon"] = np.nan
    pipe = spur("y ~ x", d_miss, nrep=60, nrep_tune=25, seed=42, **opts)
    assert pipe.n_obs == 35 and pipe.n_excluded == 1
    assert pipe.levels.n_obs == 35 and pipe.transformed.n_obs == 35

    # Public diagnostic records: tuning_evaluations, mesh, trace, brackets, and physical overflow.
    assert len(pipe.tests["i0"].tuning_evaluations) >= 2
    assert len(pipe.tests["i0"].mesh_rates_norm) + 1 == len(pipe.tests["i0"].mesh_exceedances)
    assert len(hl.trace) >= 20 and isinstance(hl.brackets, tuple)
    n_ov = 48
    u = np.linspace(0.0, 1.0, n_ov)
    d_ov = pd.DataFrame(
        {
            "s": (u * 2.0 - 1.0) * 0.85e308,
            "y": np.sin(u * 12.0),
        }
    )
    with warnings.catch_warnings(record=True) as ov_warn:
        warnings.simplefilter("always")
        hl_ov_phys = spurhalflife(
            "y",
            d_ov,
            coords_euclidean=["s"],
            q=8,
            nrep=4999,
            level=85,
            seed=42,
            normdist=False,
            nthreads=1,
        )
    hl_ov_norm = spurhalflife(
        "y",
        d_ov,
        coords_euclidean=["s"],
        q=8,
        nrep=4999,
        level=85,
        seed=42,
        normdist=True,
        nthreads=1,
    )
    assert np.isfinite(hl_ov_norm.ci_upper) and not hl_ov_norm.upper_bound_is_inf
    assert np.isinf(hl_ov_phys.ci_upper) and hl_ov_phys.upper_bound_is_inf
    assert not hl_ov_phys.exact_inf["accepted"]
    assert "endpoint_resolution_limit" in hl_ov_phys.advisories
    assert any("endpoint" in str(w.message).lower() for w in ov_warn)


def test_python_api_packaging_hygiene():
    import spatial_spur

    assert spatial_spur.__version__ == spatial_spur.build_info()["package_version"]
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "x": np.arange(6.0),
            "y": np.arange(6.0) + rng.normal(scale=0.1, size=6),
            "lon": rng.uniform(-1.0, 1.0, size=6),
            "lat": rng.uniform(-1.0, 1.0, size=6),
        }
    )
    with pytest.raises(ValueError, match="sequence of column names"):
        spatial_spur.standardize(df, "xy")
    res = spur("y ~ x", df, lon="lon", lat="lat", q=2, nrep=19, nrep_tune=19, seed=1, nthreads=1)
    assert str(res) == res.summary()
    assert "PipelineResult(" in repr(res)


def test_spurhalflife_point_emits_advisory_warnings():
    rng = np.random.default_rng(11)
    d = pd.DataFrame(
        {
            "lon": rng.uniform(-100.0, -90.0, 24),
            "lat": rng.uniform(30.0, 40.0, 24),
            "y": rng.normal(size=24),
        }
    )
    with pytest.warns(UserWarning, match="few spatial contrasts"):
        spurhalflife_point("y", d, 0.25, lon="lon", lat="lat", q=4, nrep=120, seed=42, nthreads=1)


def test_rank_tolerant_and_non_formula_residual_spur():
    rng = np.random.default_rng(2026)
    n = 60
    df = pd.DataFrame(
        {
            "a": rng.uniform(size=n),
            "b": rng.uniform(size=n),
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
            "fe1": np.repeat(np.arange(6), 10),
            "fe2": np.tile(np.arange(10), 6),
        }
    )
    # Create an exact collinearity between fe1 and a duplicate indicator + alias regressor.
    df["fe1_dup"] = df["fe1"]
    df["x_alias"] = 2.5 * df["x"]
    opts = {
        "coords_euclidean": ["a", "b"],
        "q": 4,
        "nrep": 200,
        "nrep_tune": 40,
        "seed": 7,
        "nthreads": 1,
    }

    base_i0 = spurtest_i0resid("y ~ x + C(fe1) + C(fe2)", df, **opts)
    col_i0 = spurtest_i0resid("y ~ x + x_alias + C(fe1) + C(fe1_dup) + C(fe2)", df, **opts)
    assert np.isclose(base_i0.lr, col_i0.lr, atol=1e-11)
    assert base_i0.pvalue == col_i0.pvalue

    base_i1 = spurtest_i1resid("y ~ x + C(fe1) + C(fe2)", df, **opts)
    col_i1 = spurtest_i1resid("y ~ x + x_alias + C(fe1) + C(fe1_dup) + C(fe2)", df, **opts)
    assert np.isclose(base_i1.lr, col_i1.lr, atol=1e-11)
    assert base_i1.pvalue == col_i1.pvalue

    # Combined spur() still enforces identifiable full-rank regressors for SCPC.
    with pytest.raises(ValueError, match="not separately identified"):
        spur("y ~ x + x_alias", df, **opts)

    # Non-formula design= as column names, Index, duplicate-column FE DataFrame, empty [], and 2D ndarray.
    ref_x = spurtest_i0resid("y ~ x", df, **opts)
    by_cols = spurtest_i0resid("y", df, design=["x"], **opts)
    by_idx = spurtest_i0resid("y", df, design=pd.Index(["x"]), **opts)
    by_cols_dup = spurtest_i0resid("y", df, design=["x", "x_alias"], **opts)
    x_mat = np.column_stack([np.ones(n), df["x"].to_numpy()])
    by_arr = spurtest_i0resid("y", df, design=x_mat, **opts)
    by_df = spurtest_i0resid("y", df, design=pd.DataFrame(x_mat, columns=["c", "x"]), **opts)
    by_df_shuf = spurtest_i0resid(
        "y", df, design=pd.DataFrame(x_mat, index=df.index, columns=["c", "x"]).iloc[::-1], **opts
    )
    mi = pd.MultiIndex.from_arrays([df["fe1"].to_numpy(), np.arange(n)], names=["g", "row"])
    df_mi = df.set_axis(mi, axis=0)
    by_mi_shuf = spurtest_i0resid(
        "y", df_mi, design=pd.DataFrame(x_mat, index=mi, columns=["c", "x"]).iloc[::-1], **opts
    )
    for res in (by_cols, by_idx, by_cols_dup, by_arr, by_df, by_df_shuf, by_mi_shuf):
        assert np.isclose(res.lr, ref_x.lr, atol=1e-11)
        assert res.pvalue == ref_x.pvalue
    with pytest.raises(ValueError, match="index"):
        spurtest_i0resid(
            "y",
            df,
            design=pd.DataFrame(x_mat, index=np.arange(n) + 1000, columns=["c", "x"]),
            **opts,
        )
    # Duplicate labels and lossy int64/float64 indexes above 2^53 must be rejected.
    dup_idx = pd.Index([i // 2 for i in range(n)])
    df_dup_idx = df.set_axis(dup_idx, axis=0)
    with pytest.raises(ValueError, match="uniquely"):
        spurtest_i0resid(
            "y", df_dup_idx, design=pd.DataFrame(x_mat, index=dup_idx, columns=["c", "x"]), **opts
        )
    hi_int = pd.Index([2**53 + 4 * i + 1 for i in range(n)], dtype="int64")
    hi_flt = pd.Index([float(2**53 + 4 * i) for i in range(n)], dtype="float64")
    with pytest.raises(ValueError, match="does not identify every fitted row"):
        spurtest_i0resid(
            "y",
            df.set_axis(hi_int, axis=0),
            design=pd.DataFrame(x_mat, index=hi_flt, columns=["c", "x"]),
            **opts,
        )

    # Multi-way FE concat with overlapping column names (0, 1, ...) must succeed.
    fe_dup_df = pd.concat(
        [
            df[["x"]],
            pd.get_dummies(df["fe1"], dtype=float),
            pd.get_dummies(df["fe2"], dtype=float),
        ],
        axis=1,
    )
    assert fe_dup_df.columns.has_duplicates
    by_fe_dup = spurtest_i0resid("y", df, design=fe_dup_df, **opts)
    assert np.isclose(by_fe_dup.lr, base_i0.lr, atol=1e-11)
    assert by_fe_dup.pvalue == base_i0.pvalue

    # Empty column list matches intercept-only y ~ 1; wide redundant design allows q > n - k_x.
    ref_int = spurtest_i0resid("y ~ 1", df, **opts)
    by_empty = spurtest_i0resid("y", df, design=[], **opts)
    assert np.isclose(by_empty.lr, ref_int.lr, atol=1e-11)
    wide_x = np.column_stack([np.ones(n), np.tile(df[["x"]].to_numpy(), (1, n))])
    by_wide = spurtest_i0resid("y", df, design=wide_x, **opts)
    assert np.isclose(by_wide.lr, ref_x.lr, atol=1e-11)

    # High-dimensional FE matrix (1,100 dummy columns) bypasses Patsy recursion cleanly.
    n_hd = 1200
    fe_id = np.arange(n_hd) % 1100
    dummies = np.zeros((n_hd, 1100), dtype=float)
    dummies[np.arange(n_hd), fe_id] = 1.0
    x_hd = np.column_stack([rng.normal(size=n_hd), dummies])
    df_hd = pd.DataFrame(
        {"a": rng.uniform(size=n_hd), "b": rng.uniform(size=n_hd), "y": rng.normal(size=n_hd)}
    )
    res_hd = spurtest_i0resid(
        "y",
        df_hd,
        design=x_hd,
        coords_euclidean=["a", "b"],
        q=4,
        nrep=40,
        nrep_tune=25,
        seed=7,
        nthreads=1,
    )
    assert np.isfinite(res_hd.lr) and 0.0 < res_hd.pvalue <= 1.0

    # Validation errors on invalid design= usage.
    with pytest.raises(ValueError, match="residual tests"):
        spurtest_i0("y", df, design=["x"], **opts)
    with pytest.raises(ValueError, match="without '~'"):
        spurtest_i0resid("y ~ x", df, design=["x"], **opts)
    with pytest.raises(ValueError, match="without '~'"):
        spurtest_i0resid("   ", df, design=["x"], **opts)
    with pytest.raises(TypeError, match="sequence of column names"):
        spurtest_i0resid("y", df, design="x", **opts)
    with pytest.raises(ValueError, match="design rows"):
        spurtest_i0resid("y", df, design=x_mat[:-1], **opts)
    with pytest.raises(ValueError, match="nonempty matrix"):
        spurtest_i0resid("y", df, design=df["x"].to_numpy(), **opts)
    with pytest.raises(ValueError, match="constant"):
        spurtest_i0resid("y", df, design=df[["x"]].to_numpy(), **opts)


def test_clustered_spur_and_halflife():
    rng = np.random.default_rng(2027)
    m = 24
    sites_df = pd.DataFrame(
        {
            "site": [f"s{i}" for i in range(m)],
            "a": rng.uniform(0.0, 4.0, size=m),
            "b": rng.uniform(0.0, 4.0, size=m),
            "x": rng.normal(size=m),
            "y": rng.normal(size=m),
        }
    )
    opts = {
        "coords_euclidean": ["a", "b"],
        "q": 4,
        "nrep": 120,
        "nrep_tune": 200,
        "seed": 19,
        "nthreads": 1,
    }
    hl_opts = {
        "coords_euclidean": ["a", "b"],
        "q": 4,
        "nrep": 120,
        "seed": 19,
        "nthreads": 1,
    }

    # 1. Singleton clusters match unclustered exactly across all diagnostics and half-life.
    u_i0 = spurtest_i0("y", sites_df, **opts)
    u_i1 = spurtest_i1("y", sites_df, **opts)
    u_i0r = spurtest_i0resid("y ~ x", sites_df, **opts)
    u_i1r = spurtest_i1resid("y ~ x", sites_df, **opts)
    u_hl = spurhalflife("y", sites_df, **hl_opts)
    u_pt = spurhalflife_point("y", sites_df, 0.5, **hl_opts)

    c_i0 = spurtest_i0("y", sites_df, cluster="site", **opts)
    c_i1 = spurtest_i1("y", sites_df, cluster="site", **opts)
    c_i0r = spurtest_i0resid("y ~ x", sites_df, cluster="site", **opts)
    c_i1r = spurtest_i1resid("y ~ x", sites_df, cluster="site", **opts)
    c_hl = spurhalflife("y", sites_df, cluster="site", **hl_opts)
    c_pt = spurhalflife_point("y", sites_df, 0.5, cluster="site", **hl_opts)

    for u, c in ((u_i0, c_i0), (u_i1, c_i1), (u_i0r, c_i0r), (u_i1r, c_i1r)):
        assert np.isclose(u.lr, c.lr, atol=1e-12)
        assert u.pvalue == c.pvalue
        assert c.n_obs == m and c.n_sites == m
    assert np.isclose(u_hl.ci_lower, c_hl.ci_lower, atol=1e-12, equal_nan=True)
    assert np.isclose(u_hl.ci_upper, c_hl.ci_upper, atol=1e-12, equal_nan=True)
    assert u_pt.pvalue == c_pt.pvalue and c_pt.n_obs == m and c_pt.n_sites == m

    # 2. Uniform 4x duplication (96 obs / 24 sites -> obs coloc 3/95 > 0.03): unclustered fails,
    #    clustered succeeds and matches 24-site results identically.
    dup = pd.concat([sites_df] * 4, ignore_index=True)
    with pytest.raises(ValueError, match="co-located|0.03|calibration"):
        spurtest_i0resid("y ~ x", dup, **opts)

    d_i0 = spurtest_i0("y", dup, cluster="site", **opts)
    d_i1 = spurtest_i1("y", dup, cluster="site", **opts)
    d_i0r = spurtest_i0resid("y ~ x", dup, cluster="site", **opts)
    d_i1r = spurtest_i1resid("y ~ x", dup, cluster="site", **opts)
    d_design = spurtest_i0resid("y", dup, design=["x"], cluster=dup["site"].to_numpy(), **opts)
    d_hl = spurhalflife("y", dup, cluster="site", **hl_opts)
    d_pt = spurhalflife_point("y", dup, 0.5, cluster="site", **hl_opts)

    for u, d in (
        (u_i0, d_i0),
        (u_i1, d_i1),
        (u_i0r, d_i0r),
        (u_i1r, d_i1r),
        (u_i0r, d_design),
    ):
        assert np.isclose(u.lr, d.lr, atol=1e-11)
        assert u.pvalue == d.pvalue
        assert d.n_obs == 4 * m and d.n_sites == m
    assert d_i0r.mesh_summary["colocation_fraction"] == 0.0
    assert d_hl.n_obs == 4 * m and d_hl.n_sites == m
    assert np.isclose(u_hl.ci_lower, d_hl.ci_lower, atol=1e-12, equal_nan=True)
    assert np.isclose(u_hl.ci_upper, d_hl.ci_upper, atol=1e-12, equal_nan=True)
    assert d_pt.pvalue == u_pt.pvalue and d_pt.n_obs == 4 * m and d_pt.n_sites == m

    # 3. Formula NA dropping aligns external cluster vector identically to column-name cluster.
    dup_na = dup.copy()
    dup_na.loc[0, "y"] = np.nan
    na_col = spurtest_i0resid("y ~ x", dup_na, cluster="site", **opts)
    na_vec = spurtest_i0resid("y ~ x", dup_na, cluster=dup_na["site"].to_list(), **opts)
    na_fit = spurtest_i0resid("y ~ x", dup_na, cluster=dup_na["site"].iloc[1:].to_list(), **opts)
    assert np.isclose(na_col.lr, na_vec.lr, atol=1e-12)
    assert np.isclose(na_col.lr, na_fit.lr, atol=1e-12)
    assert na_col.n_obs == 4 * m - 1 and na_col.n_sites == m

    # 4. Pandey-like rank deficiency (10 sites, 3 block FEs -> residual site rank 7 < q = 8).
    low = pd.DataFrame(
        {
            "site": np.arange(50) % 10,
            "a": sites_df["a"].to_numpy()[np.arange(50) % 10],
            "b": sites_df["b"].to_numpy()[np.arange(50) % 10],
            "block": (np.arange(50) % 10) // 4,
            "x": rng.normal(size=50),
            "y": rng.normal(size=50),
        }
    )
    with pytest.raises(ValueError, match="rank"):
        spurtest_i0resid(
            "y ~ x + C(block)",
            low,
            cluster="site",
            coords_euclidean=["a", "b"],
            q=8,
            nrep=80,
            nrep_tune=30,
            seed=5,
            nthreads=1,
        )

    # 5. Non-constant coordinates within cluster, missing cluster, and bad cluster types error cleanly.
    bad_coords = dup.copy()
    bad_coords.loc[m, "a"] += 0.25
    with pytest.raises(ValueError, match="constant within each spatial cluster"):
        spurtest_i0("y", bad_coords, cluster="site", **opts)
    bad_na = dup.copy()
    bad_na.loc[0, "site"] = None
    with pytest.raises(ValueError, match="missing labels"):
        spurtest_i0("y", bad_na, cluster="site", **opts)
    for bad_comp in (
        pd.MultiIndex.from_tuples(
            [(np.nan, np.nan) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])]
        ),
        pd.MultiIndex.from_tuples(
            [(s, np.nan) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])]
        ),
        pd.Series([(np.nan, np.nan) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])]),
        pd.Series([(s, None) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])]),
        pd.Categorical([(np.nan, np.nan) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])]),
        pd.Series(
            pd.Categorical(
                [(np.nan, np.nan) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])]
            )
        ),
        pd.CategoricalIndex([(s, np.nan) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])]),
    ):
        with pytest.raises(ValueError, match="missing labels"):
            spurtest_i0("y", dup, cluster=bad_comp, **opts)
    dup_tuple_col = dup.copy()
    dup_tuple_col["comp"] = [
        (np.nan, np.nan) if i == 0 else (s, 1) for i, s in enumerate(dup["site"])
    ]
    with pytest.raises(ValueError, match="missing labels"):
        spurtest_i0("y", dup_tuple_col, cluster="comp", **opts)
    with pytest.raises(ValueError, match="Spatial cluster column"):
        spurtest_i0("y", dup, cluster="missing_col", **opts)
    with pytest.raises(TypeError, match="cluster"):
        spurtest_i0("y", dup, cluster=b"site", **opts)
    with pytest.raises(ValueError, match="one-dimensional"):
        spurtest_i0("y", dup, cluster=np.array("s0"), **opts)

    # 6. MultiIndex cluster labels on formula call, h0=inf with cluster, and ±180 seam canonicalization.
    mi_labels = pd.MultiIndex.from_tuples([(s, 1) for s in dup_na["site"]])
    na_mi = spurtest_i0resid("y ~ x", dup_na, cluster=mi_labels, **opts)
    assert np.isclose(na_col.lr, na_mi.lr, atol=1e-12)
    pt_inf_u = spurhalflife_point("y", sites_df, np.inf, **hl_opts)
    pt_inf_d = spurhalflife_point("y", dup, np.inf, cluster="site", **hl_opts)
    assert pt_inf_u.pvalue == pt_inf_d.pvalue and pt_inf_u.accepted == pt_inf_d.accepted

    geo = pd.DataFrame(
        {
            "site": np.repeat(np.arange(12), 3),
            "lon": np.repeat(np.linspace(-180.0, 170.0, 12), 3),
            "lat": np.repeat(np.linspace(-30.0, 30.0, 12), 3),
            "y": rng.normal(size=36),
        }
    )
    geo.loc[1, "lon"] = 180.0  # canonicalizes to -180.0 matching site 0
    geo_res = spurtest_i0(
        "y",
        geo,
        lon="lon",
        lat="lat",
        cluster="site",
        q=4,
        nrep=60,
        nrep_tune=30,
        seed=7,
        nthreads=1,
    )
    assert geo_res.n_obs == 36 and geo_res.n_sites == 12 and np.isfinite(geo_res.lr)

    # H1 & H3: Reject mismatched MultiIndex depths on labeled designs; preserve exact padded column names.
    i16 = np.arange(16)
    mi_data = pd.DataFrame(
        {"g": i16, "y": np.sin(i16**2) + i16 / 5.0, " y ": np.cos(i16 / 3.0), "x": np.sin(i16)},
        index=pd.MultiIndex.from_tuples([(j // 2, 0, j) for j in i16]),
    )
    bad_design = pd.DataFrame(
        {"intercept": 1.0, "x": np.sin(i16)},
        index=pd.MultiIndex.from_tuples([(j, 0) for j in i16]),
    )
    with pytest.raises(ValueError, match="does not identify every fitted row"):
        spurtest_i1resid(
            "y",
            mi_data,
            design=bad_design,
            coords_euclidean=["g"],
            q=3,
            nrep=60,
            nrep_tune=30,
            seed=7,
            nthreads=1,
        )
    mi_data["copy"] = mi_data[" y "]
    r_pad = spurtest_i1resid(
        " y ",
        mi_data,
        design=["x"],
        coords_euclidean=["g"],
        q=3,
        nrep=60,
        nrep_tune=30,
        seed=7,
        nthreads=1,
    )
    r_copy = spurtest_i1resid(
        "copy",
        mi_data,
        design=["x"],
        coords_euclidean=["g"],
        q=3,
        nrep=60,
        nrep_tune=30,
        seed=7,
        nthreads=1,
    )
    assert np.isclose(r_pad.lr, r_copy.lr, atol=1e-12)
