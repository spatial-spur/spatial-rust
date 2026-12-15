import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from spatial_spur import TiedEigenspaceError, __version__, build_info, scpc

from reference.spatial import distances, regression, scpc_at_dimension


def fixture(n=72):
    rng = np.random.default_rng(19)
    d = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("yxuzwa"))
    d.index = [f"row{i}" for i in range(n)]
    d["b"] = rng.normal(size=n)
    d["u"] = 2 * d.z + d.u
    d["y"] = d.y + d.x + d.u
    d["g"] = np.arange(n) % 4
    d["h"] = np.arange(n) // 6
    d["id"] = np.arange(n) + 1000
    return d


def inference_table(result):
    return result.table.assign(critical_95=result.critical_95)


def test_fitted_order_rank_and_nullable_columns():
    d = fixture()
    d["a"] = d.a.astype("Float64")
    d.loc[d.index[5], "y"] = np.nan
    m = smf.ols("y ~ x", d).fit()
    opt = {"coords_euclidean": ["a", "b"], "backend": "rust", "nthreads": 1, "cvs": True}
    expected = scpc(m, d, **opt)
    actual = scpc(m, d.iloc[::-1], **opt)
    np.testing.assert_array_equal(expected.scpcstats, actual.scpcstats)
    np.testing.assert_allclose(actual.critical_95, actual.scpccvs[:, 2])
    np.testing.assert_allclose(actual.w[:, 1:].T @ actual.w[:, 1:], np.eye(actual.q), atol=2e-14)
    assert actual.observations.tolist() == m.model.data.row_labels.tolist()
    assert actual.n_obs == actual.n_sites == 71
    bad = d.copy()
    bad.loc[d.index[10], "a"] = pd.NA
    with pytest.raises(ValueError, match="Coordinate column 'a'.*missing"):
        scpc(m, bad, **opt)
    d["alias"] = 2 * d.x
    rank_deficient = smf.ols("y ~ x + alias", d).fit()
    for uncond in (True, False):
        with pytest.raises(ValueError, match="not separately identified.*x, alias"):
            scpc(rank_deficient, d, uncond=uncond, **opt)


@pytest.mark.parametrize("method", ["exact", "nystrom"])
def test_conditional_scpc_warns_near_fitted_rank_cutoff(method):
    d = fixture()
    d["near_alias"] = d.x + 1e-9 * d.w
    model = smf.ols("y ~ x + near_alias", d).fit()
    with pytest.warns(UserWarning, match="close to the numerical rank cutoff"):
        result = scpc(
            model, d, coords_euclidean=["a", "b"], method=method, landmarks=22, nthreads=1
        )
    assert "near_fitted_rank_cutoff" in result.advisories
    assert np.isfinite(result.scpcstats).all()


@pytest.mark.parametrize("method", ["exact", "nystrom"])
def test_clustered_public_weights_reconstruct_standard_errors(method):
    d = fixture(72)
    d["site"] = np.arange(len(d)) // 2
    d[["a", "b"]] = np.repeat(d[["a", "b"]].to_numpy()[::2], 2, axis=0)
    d = d.sample(frac=1, random_state=42)
    m = smf.ols("y ~ x", d).fit()
    out = scpc(
        m,
        d.iloc[::-1],
        coords_euclidean=["a", "b"],
        cluster="site",
        method=method,
        large_n_seed=17,
        landmarks=22,
        landmark_samples=4,
        nthreads=1,
    )
    eig = out.w[:, 1:]
    np.testing.assert_allclose(out.w.T @ out.w, np.eye(out.q + 1), atol=2e-12)
    score = m.model.exog * m.resid.to_numpy()[:, None] @ m.normalized_cov_params.to_numpy()
    by_site = np.zeros((out.n_sites, score.shape[1]))
    np.add.at(by_site, np.asarray(out.site_membership), score)
    se = np.sqrt(out.n_sites / out.q) * np.linalg.norm(eig.T @ by_site, axis=0)
    np.testing.assert_allclose(out.scpcstats[:, 1], se, rtol=1e-12)
    if method == "nystrom":
        assert (out.large_n_seed, out.landmarks, out.landmark_samples) == (17, 22, 4)


def test_complete_tied_blocks_and_geographic_colocation():
    d = pd.DataFrame({"x": [0, 1, 2, 4, 8, 5], "y": [2, 5, 1, 2, 8, 3], "a": np.eye(6).tolist()})
    coordinates = np.asarray(d.pop("a").tolist())
    model = smf.ols("y ~ x", d).fit()
    out = scpc(model, coords=coordinates, nthreads=1)
    assert out.q == 5 and out.tied
    order = [3, 0, 2, 5, 1, 4]
    again = scpc(smf.ols("y ~ x", d.iloc[order]).fit(), coords=coordinates[order], nthreads=1)
    np.testing.assert_allclose(out.scpcstats, again.scpcstats, atol=2e-13)
    coordinates = np.column_stack(([-180, 180, 0, 120, 22, 138], [0, 0, 90, 90, 20, 20]))
    with pytest.raises(ValueError, match=r"must lie strictly in \(.*4 distinct locations"):
        scpc(model, coords=coordinates, geographic=True, nthreads=1)


def test_scpc_reports_retained_tie_blocks_and_decay_calibration():
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    data = pd.DataFrame(
        {"x": np.cos(theta), "s": np.sin(theta), "y": np.sin(2 * theta) + 0.3 * np.cos(3 * theta)}
    )
    fit = smf.ols("y ~ 1", data).fit()
    out = scpc(fit, data, coords_euclidean=["x", "s"], uncond=True, avc=0.1, nthreads=1)
    assert out.q == 6
    assert out.basis_metadata["retained_tie_count"] == 3
    cal = out.mesh_summary["calibration"]
    assert cal["criterion"] in {"residual_tolerance", "bracket_width"}
    assert cal["bracket_norm"][0] <= out.c0_norm <= cal["bracket_norm"][1]
    assert abs(cal["residual"]) < 1e-12


def test_dense_reference_for_clustered_conditional_ols():
    d = fixture(18)
    d["s"] = np.repeat(np.arange(9), 2)
    d[["a", "b"]] = np.repeat(d[["a", "b"]].to_numpy()[::2], 2, axis=0)
    m = smf.ols("y ~ x", d).fit()
    out = scpc(m, d, coords_euclidean=["a", "b"], cluster="s", nthreads=1, cv_tolerance=1e-6)
    membership = np.eye(out.n_sites)[np.asarray(out.site_membership)]
    ref = scpc_at_dimension(
        d.y.to_numpy(),
        m.model.exog,
        distances(out.coordinates),
        out.q,
        out.avc,
        membership=membership,
    )
    columns = ["coef", "se", "t", "p"]
    expected = np.column_stack([ref[col] for col in columns])
    np.testing.assert_allclose(out.scpcstats[:, :4], expected, atol=2e-8)
    np.testing.assert_allclose(out.critical_95, ref["critical"], atol=1.1e-6)
    assert np.all(out.critical_95 + 1e-6 >= ref["endpoint"])


@pytest.mark.parametrize("two_way, iv", [(False, False), (True, False), (True, True)])
def test_pyfixest_fitted_design_and_rows(two_way, iv):
    pf = pytest.importorskip("pyfixest")
    if two_way:
        pytest.importorskip("pyhdfe")
    d = fixture(90)
    d.loc[d.index[::4], "y"] = np.nan
    d["clipw"] = d.w.clip(*d.w.quantile([0.1, 0.9]))
    opt = {"coords_euclidean": ["a", "b"], "nthreads": 1, "cvs": True}
    clip = "np.clip(w, np.quantile(w, .1), np.quantile(w, .9))"
    instruments = " | u ~ z" if iv else ""
    effects = "g + h" if two_way else "g"
    explicit = "C(g) + C(h)" if two_way else "C(g)"
    a = pf.feols(f"y ~ x + {clip} | {effects}{instruments}", d, fixef_tol=1e-12)
    b = pf.feols(f"y ~ x + clipw | {effects}{instruments}", d, fixef_tol=1e-12)
    result = scpc(a, d.iloc[::-1], row_id="id", **opt)
    literal = inference_table(scpc(b, d, **opt))
    np.testing.assert_allclose(inference_table(result), literal, atol=2e-12)
    dummy = pf.feols(f"y ~ x + clipw + {explicit}{instruments}", d)
    expected = inference_table(scpc(dummy, d, **opt)).loc[literal.index]
    np.testing.assert_allclose(inference_table(result), expected, atol=1e-9, rtol=1e-9)
    assert result.estimator == ("2sls" if iv else "ols")
    assert result.n_obs == d.y.notna().sum()
    with pytest.raises(ValueError, match="row_id"):
        scpc(a, d[["a", "b"]], **opt)


def test_pyfixest_spline_only_instruments_match_fitted_matrix_oracle():
    pf = pytest.importorskip("pyfixest")
    d = fixture(84)
    d.loc[d.index[::5], "y"] = np.nan
    m = pf.feols("y ~ x | g | u ~ bs(z, df=4)", d)
    out = scpc(m, d, coords_euclidean=["a", "b"], backend="rust", nthreads=1)
    beta, u, influence, _ = regression(m._Y.ravel(), m._X, m._Z)
    np.testing.assert_allclose(out.scpcstats[:, 0], beta, atol=1e-12)
    target = np.sqrt(out.n_sites / out.q) * np.linalg.norm(
        out.w[:, 1:].T @ (influence * u[:, None]), axis=0
    )
    np.testing.assert_allclose(out.scpcstats[:, 1], target, rtol=1e-11)


def test_chetty_fracfor_independence_limit_sets_cutoff():
    from spatial_spur import load_chetty_data, standardize

    from reference.spatial import conditional_weights, critical

    d = load_chetty_data().query("state not in ['AK', 'HI']")
    d = standardize(d[["am", "fracfor", "lon", "lat"]].dropna(), ["am", "fracfor"])
    model = smf.ols("am ~ 0 + fracfor", d).fit()
    fits = [
        scpc(
            model,
            d,
            lon="lon",
            lat="lat",
            method=method,
            landmarks=len(d),
            cv_tolerance=1e-6,
            nthreads=1,
        )
        for method in ("exact", "nystrom")
    ]
    _, _, directions, projection = regression(model.model.endog, model.model.exog)
    for out in fits:
        assert out.q >= 2
        wc = conditional_weights(out.w, directions[:, 0], projection, np.eye(len(d)))
        bound = critical([out.w.T @ out.w, wc.T @ wc])
        assert out.critical_95[0] + 2e-6 >= bound
        assert out.distance_units == "meters"
        assert out.rate_units == "1/m"
        assert out.mesh_rates_phys[-1] == pytest.approx(out.c_end)


def test_v01_40_duplicates_p_ci_consistency_and_avc_domain():
    rng = np.random.default_rng(2026)
    n = 100
    s = np.concatenate([np.zeros(40), np.arange(1.0, 61.0)])
    x = rng.standard_normal(n)
    y = 1.0 + 0.5 * x + rng.standard_normal(n)
    df = pd.DataFrame({"s": s, "x": x, "y": y})
    fit = smf.ols("y ~ x", df).fit()
    f = (40 * 39) / (n * (n - 1))
    for avc in (f + 1e-8, f + 0.001, f + 0.01):
        res = scpc(fit, df, coords_euclidean=["s"], avc=avc, cv_tolerance=1e-5, nthreads=1)
        for j in range(2):
            p = res.scpcstats[j, 3]
            lo, hi = res.scpcstats[j, 4], res.scpcstats[j, 5]
            zero_in_ci = lo <= 0.0 <= hi
            assert zero_in_ci == (p > 0.05)
            assert res.reject_95[j] == (p <= 0.05)
    # Historical (0.001, 0.99) clamp removed: distinct sites accept avc=0.0005 and avc=0.995.
    distinct_df = pd.DataFrame({"s": np.arange(float(n)), "x": x, "y": y})
    distinct_fit = smf.ols("y ~ x", distinct_df).fit()
    assert scpc(distinct_fit, distinct_df, coords_euclidean=["s"], avc=0.0005, nthreads=1).q >= 2
    assert scpc(distinct_fit, distinct_df, coords_euclidean=["s"], avc=0.995, nthreads=1).q >= 2


def test_v02_four_site_conditional_degeneracy_and_strict_ols_support():
    df = pd.DataFrame(
        {"s": [0.0, 0.0, 1.0, 1.0], "x": [1.0, 3.0, -3.0, -1.0], "y": [1.0, 7.0, -5.0, -3.0]}
    )
    fit = smf.ols("y ~ x", df).fit()
    with pytest.raises(ValueError, match="(?i)zero|degenerate|variance|calibration"):
        scpc(fit, df, coords_euclidean=["s"], avc=0.5, nthreads=1)

    class CustomOLS(sm.OLS):
        pass

    d = fixture(32)
    with pytest.raises(ValueError, match="Statsmodels OLS or WLS"):
        scpc(
            CustomOLS(d.y, sm.add_constant(d[["x"]])).fit(),
            d,
            coords_euclidean=["a", "b"],
            nthreads=1,
        )
    reg_fit = smf.ols("y ~ x", d).fit_regularized(alpha=0.1)
    with pytest.raises(ValueError, match="Statsmodels OLS or WLS"):
        scpc(reg_fit, d, coords_euclidean=["a", "b"], nthreads=1)


def test_statsmodels_panel_index_aligns_by_observation():
    d = fixture()
    d.index = pd.MultiIndex.from_arrays([d.g, d.id], names=["unit", "row"])
    model = smf.ols("y ~ x", d).fit()
    options = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    aligned = scpc(model, d, **options)
    shuffled = scpc(model, d.iloc[::-1], **options)
    assert aligned.observations.equals(d.index)
    np.testing.assert_array_equal(aligned.scpcstats, shuffled.scpcstats)


def test_statsmodels_external_default_index_needs_identifying_columns():
    d = fixture(32).reset_index(drop=True).assign(k=1)
    fit = smf.wls("y ~ x", d, weights=d.id).fit()
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    expected = scpc(fit, d, **opts).scpcstats
    reordered = d.iloc[::-1][["a", "b"]]
    np.testing.assert_array_equal(scpc(fit, reordered, **opts).scpcstats, expected)
    reset = reordered.reset_index(drop=True)
    for frame in (reset, reset.assign(k=1)):
        with pytest.raises(ValueError, match="row_id.*coords"):
            scpc(fit, frame, **opts)
    keyed = reset.assign(id=d.id.to_numpy()[::-1])
    np.testing.assert_array_equal(scpc(fit, keyed, row_id="id", **opts).scpcstats, expected)
    direct = sm.WLS(d.y, sm.add_constant(d[["x"]]), weights=d.id).fit()
    np.testing.assert_allclose(scpc(direct, d, **opts).scpcstats, expected)


def test_default_index_estimation_frame_allows_repeated_observations():
    i = np.arange(32)
    d = pd.DataFrame({"y": (i % 5 >= 2).astype(int), "x": i % 2, "a": i, "b": np.sin(i)})
    coords = d[["a", "b"]].to_numpy()
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    for fit in (
        smf.ols("y ~ x", d).fit(),
        sm.OLS(d.y, sm.add_constant(d[["x"]])).fit(),
        sm.OLS(d.y, np.ones(len(d))).fit(),
    ):
        expected = scpc(fit, coords=coords, nthreads=1)
        np.testing.assert_array_equal(scpc(fit, d, **opts).scpcstats, expected.scpcstats)
        with pytest.raises(ValueError, match="row_id.*coords"):
            scpc(fit, d.drop(columns="y"), **opts)
        with pytest.raises(ValueError, match="disagree"):
            scpc(fit, d.iloc[np.roll(i, 1)].reset_index(drop=True), **opts)

    weighted = sm.WLS(d.y, sm.add_constant(d[["x"]]), weights=i + 1).fit()
    with pytest.warns(UserWarning, match="original.*order"):
        result = scpc(weighted, d, **opts)
    expected = scpc(weighted, coords=coords, nthreads=1)
    np.testing.assert_array_equal(result.scpcstats, expected.scpcstats)


def test_default_index_ties_cannot_identify_an_external_table():
    i = np.arange(32)
    d = pd.DataFrame({"y": i % 3, "x": i % 2, "a": i})
    opts = {"coords_euclidean": ["a"], "nthreads": 1}
    for fit in (sm.OLS(d.y.to_numpy(), d[["x"]]).fit(), sm.OLS(d.y, d.x.to_numpy()).fit()):
        with pytest.raises(ValueError, match="row_id.*coords"):
            scpc(fit, d, **opts)
    # Formula fits retain the coordinates, so a swap within a tie is detectable.
    fit = smf.ols("y ~ x", d).fit()
    swapped = d.copy()
    swapped.loc[[0, 6], "a"] = [6, 0]
    with pytest.raises(ValueError, match="disagree"):
        scpc(fit, swapped, **opts)


def test_statsmodels_rejects_distributed_rank_loss_after_qr_refit():
    # A lost direction with entries of size 1/m in the identity error.
    m = 128
    x = np.zeros((2 * m + 2, m + 1))
    x[:m, :m] = x[m : 2 * m, :m] = np.eye(m) - (1 - 1 / 8) / m
    x[-2:, -1] = 2.0**48
    y = np.r_[np.full(m, 2.0), np.zeros(m), 2.0**26, -(2.0**26)]
    opts = {"coords": np.arange(len(y))[:, None], "ncoef": 1, "uncond": True, "nthreads": 1}
    model = sm.WLS(y, x)
    fit = model.fit()
    with pytest.raises(ValueError, match="rank-deficient host fit"):
        scpc(fit, **opts)
    qr = model.fit(method="qr")
    np.testing.assert_allclose(scpc(qr, **opts).coef(), [8.0])
    with pytest.raises(ValueError, match="rank-deficient host fit"):
        scpc(fit, **opts)


def test_scpc_validation_methods_and_metadata():
    assert TiedEigenspaceError.__module__ == "spatial_spur._native"
    info = build_info()
    assert info["package_version"] == __version__

    d = fixture(32)
    m = smf.ols("y ~ x", d).fit()
    base = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    for bad in (
        {"avc": True},
        {"cv_tolerance": True},
        {"method": "nystrom", "landmarks": True},
        {"method": "nystrom", "landmark_samples": False},
        {"geographic": True},
    ):
        with pytest.raises((TypeError, ValueError)):
            scpc(m, d, **{**base, **bad})
    with pytest.raises(ValueError, match="duplicate"):
        scpc(m, d, coords_euclidean=["a", "a"], nthreads=1)

    off = smf.ols("y ~ x", d, offset=d.z).fit()
    with pytest.raises(ValueError, match="offsets"):
        scpc(off, d, **base)
    with pytest.raises(ValueError, match="weight_benchmark"):
        scpc(m, d, weight_benchmark="raw", **base)

    res = scpc(m, d, cvs=True, **base)
    np.testing.assert_allclose(res.coef(), m.params.to_numpy())
    ci95 = res.confint()
    ci90 = res.confint(level=0.90)
    assert ci95.shape == (2, 2)
    assert np.all(ci90.iloc[:, 1] - ci90.iloc[:, 0] < ci95.iloc[:, 1] - ci95.iloc[:, 0])
    assert "SCPC" in repr(res)
    summary_text = res.summary()
    assert "avc=" in summary_text and "Two-sided critical values:" in summary_text

    d_unhash = d.copy()
    d_unhash["tags"] = [[i] for i in range(len(d))]
    m_unhash = smf.ols("y ~ x", d_unhash).fit()
    aligned = scpc(m_unhash, d_unhash, **base)
    np.testing.assert_allclose(aligned.scpcstats, res.scpcstats)


def test_residualizer_exception_preservation():
    from spatial_spur import _native

    d = fixture(40)
    coords = d[["a", "b"]].to_numpy()
    coef = np.array([1.0])
    bread = np.array([[1.0]])
    scores = d[["y"]].to_numpy()

    class CustomResidualizerError(RuntimeError):
        pass

    def raise_interrupt(_matrix):
        raise KeyboardInterrupt("user stop")

    def raise_custom(_matrix):
        raise CustomResidualizerError("boom from callback")

    for err_cls, fn in (
        (KeyboardInterrupt, raise_interrupt),
        (CustomResidualizerError, raise_custom),
    ):
        with pytest.raises(err_cls):
            _native.run_model_scpc(
                coords,
                coef,
                bread,
                scores,
                0.03,
                inference="conditional_ols",
                method="exact",
                design=d[["x"]].to_numpy(),
                direction_design=d[["x"]].to_numpy(),
                residualizer=fn,
                nthreads=1,
            )


def test_pyfixest_weighted_uses_unscaled_design_and_structural_residuals():
    pf = pytest.importorskip("pyfixest")
    d = fixture(60)
    d.loc[d.index[::7], "y"] = np.nan
    d["weight"] = 1 + d.g
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    fit = pf.feols("y ~ x", d, weights="weight")
    ref = smf.wls("y ~ x", d, weights=d.weight).fit()
    for extra in ({}, {"weight_benchmark": "precision"}, {"uncond": True}):
        out = scpc(fit, d.iloc[::-1], row_id="id", **opts, **extra)
        assert out.estimator == "wls"
        np.testing.assert_allclose(
            inference_table(out), inference_table(scpc(ref, d, **opts, **extra)), atol=1e-11
        )
    for bad in (
        pf.feols("y ~ x | g", d, weights="weight"),
        pf.feols("y ~ x", d, weights="weight", weights_type="fweights"),
    ):
        with pytest.raises(ValueError, match="weight"):
            scpc(bad, d, **opts)


def test_pyfixest_unhashable_unused_column():
    pf = pytest.importorskip("pyfixest")
    d = fixture(40)
    unhash = pf.feols("y ~ x", d)
    d_list = d.copy()
    d_list["meta"] = [[i] for i in range(len(d))]
    out = scpc(unhash, d_list.iloc[::-1], coords_euclidean=["a", "b"], nthreads=1)
    assert out.n_obs == len(d)


def test_spatial_fit_reuses_labeled_fitted_rows_and_dispatches_for_scpc_and_svp():
    import spatial_spur as sp

    d = fixture(48)
    x = sm.add_constant(d[["x"]])
    ref = sm.OLS(d.y, x).fit()
    fit = sp.spatial_fit(ref.params, x, ref.resid, data=d)

    class OtherOLS:
        pass

    @sp.as_spatial_fit.register(OtherOLS)
    def convert(model):
        return fit

    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    expected = scpc(ref, d, **opts)
    np.testing.assert_allclose(inference_table(scpc(OtherOLS(), **opts)), inference_table(expected))
    actual = sp.svptest(fit, d.iloc[::-1], q=4, **opts)
    np.testing.assert_allclose(actual.statistic, sp.svptest(ref, d, q=4, **opts).statistic)
    wls = sm.WLS(d.y, x, weights=d.id).fit()
    wfit = sp.spatial_fit(wls.params, x, wls.resid, weights=d.id)
    np.testing.assert_allclose(
        inference_table(scpc(wfit, d, **opts)), inference_table(scpc(wls, d, **opts))
    )
    with pytest.raises(ValueError, match="unweighted"):
        sp.svpscale(wfit, d, **opts)
    d.sort_values("a", inplace=True, ignore_index=True)
    np.testing.assert_array_equal(scpc(fit, **opts).scpcstats, expected.scpcstats)


def test_spatial_fit_rejects_inconsistent_design_rows_weights_and_moments():
    import spatial_spur as sp

    d = fixture(48)
    x = sm.add_constant(d[["x"]])
    m = sm.OLS(d.y, x).fit()
    with pytest.raises(ValueError, match="order|index"):
        sp.spatial_fit(m.params, x, m.resid[::-1])
    with pytest.raises(ValueError, match="names|columns"):
        sp.spatial_fit(m.params[::-1], x, m.resid)
    with pytest.raises(ValueError, match="normal equations"):
        sp.spatial_fit(m.params, x, m.resid.to_numpy()[::-1])
    with pytest.raises(ValueError, match="weights"):
        sp.spatial_fit(m.params, x, m.resid, weights=-d.id)
    with pytest.raises(ValueError, match="weighted"):
        sp.spatial_fit(m.params, x, m.resid, weights=d.id, instruments=x)
    with pytest.raises(ValueError, match="instrument"):
        sp.spatial_fit(m.params, x, m.resid, instruments=x.iloc[:-1])
    bad = d.copy()
    bad["x"] = d.x.to_numpy()[::-1]
    with pytest.raises(ValueError, match="disagree"):
        sp.spatial_fit(m.params, x, m.resid, data=bad)
    with pytest.raises(ValueError, match="disagree"):
        sp.spatial_fit(m.params, x.to_numpy(), m.resid.to_numpy(), data=bad)
    with pytest.raises(ValueError, match="disagree"):
        sp.spatial_fit(m.params, x, m.resid, instruments=d[["w", "z"]], data=d.assign(z=-d.z))


def test_spatial_fit_rejects_a_roundoff_only_first_stage():
    from spatial_spur import spatial_fit

    x = np.tile([1.0, -1.0], 20)[:, None]
    with pytest.raises(ValueError, match="2SLS projection"):
        spatial_fit([1.0], x, np.arange(40) - 19.5, instruments=np.ones_like(x))


@pytest.mark.parametrize("iv", [False, True])
def test_scpc_preserves_scaled_influences_with_extreme_slope_and_nuisance_units(iv):
    from spatial_spur import spatial_fit

    d = fixture(48)
    x = np.column_stack([d.x + 2, d.x + d.w, np.ones(len(d))])
    z = np.column_stack([d.x + d.z, d.w, np.ones(len(d))]) if iv else None
    b, e, _, _ = regression(d.y.to_numpy(), x, z)
    opts = {"coords": d[["a", "b"]].to_numpy(), "nthreads": 1}
    base = spatial_fit(b, x, e, instruments=z)
    for uncond in (False, True):
        ref = scpc(base, uncond=uncond, **opts).scpcstats
        # Lose the diagonal, or just a cross term with an unreported slope.
        for units, k in (([1e170, 1, 1], 3), ([1e149, 1e185, 1], 1), ([1, 1e200, 1], 1)):
            model = spatial_fit(b / units, x * units, e, instruments=z)
            actual = scpc(model, uncond=uncond, ncoef=k, **opts).scpcstats
            actual[:, [0, 1, 4, 5]] *= np.array(units[:k])[:, None]
            np.testing.assert_allclose(actual, ref[:k], rtol=1e-9, atol=1e-11)
    # A subnormal influence is unsafe only if that coefficient is requested.
    units = [1, 1e200, 1]
    tiny = spatial_fit(1e-122 * b / units, x * units, e * 1e-122, instruments=z)
    scpc(tiny, ncoef=1, **opts)
    with pytest.raises(ValueError, match="floating-point range"):
        scpc(tiny, **opts)


def test_linearmodels_iv_matches_independent_projection_and_rejects_other_estimators():
    lm = pytest.importorskip("linearmodels")
    import spatial_spur as sp

    d = fixture(60).assign(const=1.0)
    d["u"] += 1.7 * d.z
    d.loc[d.index[3], "z"] = np.nan
    args = d.y, d[["const", "x"]], d.u, d[["z", "w"]]
    with pytest.warns(Warning, match="missing"):
        m = lm.IV2SLS(*args).fit()
    keep = d.dropna()
    x = keep[["const", "x", "u"]]
    z = keep[["const", "x", "z", "w"]]
    b, e, influence, _ = regression(keep.y.to_numpy(), x.to_numpy(), z.to_numpy())
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    out = scpc(m, d.iloc[::-1], **opts)
    assert out.estimator == "2sls" and out.observations.equals(keep.index)
    np.testing.assert_allclose(out.scpcstats[:, 0], b, atol=1e-11)
    se = np.linalg.norm(out.w[:, 1:].T @ (e[:, None] * influence), axis=0)
    np.testing.assert_allclose(out.scpcstats[:, 1], se * np.sqrt(len(e) / out.q), atol=1e-11)
    manual = sp.spatial_fit(b, x, e, instruments=z)
    np.testing.assert_allclose(
        inference_table(scpc(manual, d, **opts)), inference_table(out), atol=1e-11
    )
    assert sp.svptest(m, d, q=4, **opts).estimator == "2sls"
    args = keep.y, x[["const", "x"]], keep.u, keep.z
    for bad in (lm.IV2SLS(*args), lm.IV2SLS(*args, weights=keep.id).fit(), lm.IVLIML(*args).fit()):
        with pytest.raises(ValueError):
            scpc(bad, d, **opts)
    uniform = lm.IV2SLS(*args, weights=np.full(len(keep), 2.5)).fit()
    np.testing.assert_allclose(
        scpc(uniform, d, **opts).scpcstats, scpc(lm.IV2SLS(*args).fit(), d, **opts).scpcstats
    )
    # Empty IVData blocks carry a fresh RangeIndex even on a labelled sample.
    plain = lm.IV2SLS(keep.y, keep.x, None, None).fit()
    no_exog = lm.IV2SLS(keep.y, None, keep.u, keep.z).fit()
    for result in (plain, no_exog):
        check = scpc(result, d, **opts)
        assert check.observations.equals(keep.index)
        np.testing.assert_allclose(check.scpcstats[:, 0], result.params)


def test_linearmodels_retains_explicit_panel_weights_after_normalization():
    lm = pytest.importorskip("linearmodels")
    import spatial_spur as sp

    d = fixture(72).assign(t=np.arange(72) // 4).set_index(["g", "t"])
    x = sm.add_constant(d[["x"]])
    weights = np.full(len(d), 2.5)
    opts = {"coords": d[["a", "b"]].to_numpy(), "nthreads": 1}
    for cls in (lm.PooledOLS, lm.PanelOLS):
        fit = cls(d.y, x, weights=weights).fit()
        out = scpc(fit, weight_benchmark="raw", **opts)
        assert out.estimator == "wls"
        np.testing.assert_allclose(out.scpcstats, scpc(cls(d.y, x).fit(), **opts).scpcstats)
        with pytest.raises(ValueError, match="unweighted"):
            sp.svptest(fit, q=4, **opts)
    with pytest.raises(ValueError, match="unweighted"):
        sp.as_spatial_fit(lm.PanelOLS(d.y, x, entity_effects=True, weights=weights).fit())


def test_linearmodels_panel_slopes_match_explicit_indicators_and_pooled_wls():
    lm = pytest.importorskip("linearmodels")
    import spatial_spur as sp

    d = fixture(72).assign(t=np.arange(72) // 4).set_index(["g", "t"])
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    x = sm.add_constant(d[["x"]])
    m = lm.PooledOLS(d.y, x, weights=d.id).fit()
    ref = sm.WLS(d.y, x, weights=d.id).fit()
    np.testing.assert_allclose(
        inference_table(scpc(m, d, **opts)), inference_table(scpc(ref, d, **opts))
    )
    for time in (False, True):
        panel = lm.PanelOLS(d.y, x, entity_effects=True, time_effects=time).fit()
        fe = d.index.to_frame()[["g", "t"] if time else ["g"]]
        indicators = pd.get_dummies(fe.astype(str), drop_first=True, dtype=float)
        ref = sm.OLS(d.y, pd.concat([x, indicators], axis=1)).fit()
        expected = inference_table(scpc(ref, d, ncoef=2, **opts)).loc[["x"]]
        out = scpc(panel, d.iloc[::-1], **opts)
        assert out.coef_names == ("x",) and out.observations.equals(d.index)
        np.testing.assert_allclose(inference_table(out), expected, atol=1e-9)
        manual = sp.spatial_fit(panel.params[["x"]], d[["x"]], panel.resids, fixed_effects=fe)
        np.testing.assert_allclose(inference_table(scpc(manual, d, **opts)), expected, atol=1e-9)
        with pytest.raises(ValueError, match="residuals.*fixed effects"):
            sp.spatial_fit(
                panel.params[["x"]], d[["x"]], d.y - panel.params.x * d.x, fixed_effects=fe
            )
    with pytest.raises(ValueError, match="weighted"):
        scpc(lm.PanelOLS(d.y, x, entity_effects=True, weights=d.id).fit(), d, **opts)


@pytest.mark.parametrize("time_effects", [False, True])
def test_absorbed_outcome_roundoff_and_stale_residuals(time_effects):
    lm = pytest.importorskip("linearmodels")
    from spatial_spur import spatial_fit

    d = fixture(72).assign(t=np.arange(72) // 4).set_index(["g", "t"])
    x = sm.add_constant(d[["x"]])
    effects = d.index.to_frame()[["g", "t"] if time_effects else ["g"]]
    opts = {"coords": d[["a", "b"]].to_numpy(), "nthreads": 1}
    level = 1e11
    model = lm.PanelOLS(d.y + level, x, entity_effects=True, time_effects=time_effects).fit()
    indicators = pd.get_dummies(effects.astype(str), drop_first=True, dtype=float)
    ref = sm.OLS(d.y, pd.concat([x, indicators], axis=1)).fit()
    expected = scpc(ref, ncoef=2, **opts).scpcstats[1]
    np.testing.assert_allclose(scpc(model, **opts).scpcstats[0], expected, atol=2e-4)

    def manual(u, scale):
        return spatial_fit(
            model.params[["x"]], d[["x"]], u, fixed_effects=effects, outcome_scale=scale
        )

    fit = manual(model.resids, (d.y + level).abs().max())
    np.testing.assert_allclose(scpc(fit, **opts).scpcstats, scpc(model, **opts).scpcstats)
    with pytest.raises(ValueError, match="residuals.*fixed effects"):
        manual(model.resids + 0.5, 1e30)
    with pytest.raises(ValueError, match="normal equations"):
        manual(model.resids + fit.design[:, 0], 1e30)
    with pytest.raises(ValueError, match="scale"):
        manual(model.resids, -1)
    for invalid in (np.bool_(True), np.complex128(1 + 2j)):
        with pytest.raises(TypeError, match="outcome_scale"):
            manual(model.resids, invalid)
    with pytest.raises(ValueError, match="fixed_effects"):
        spatial_fit(model.params, x, model.resids, outcome_scale=level)


def test_panelols_sparse_solver_handles_a_large_absorbed_level():
    lm = pytest.importorskip("linearmodels")
    from spatial_spur import as_spatial_fit

    rng = np.random.default_rng(0)
    index = pd.MultiIndex.from_product([range(70), range(7)], names=["g", "t"])
    x = pd.DataFrame({"const": 1.0, "x": rng.normal(size=len(index))}, index=index)
    x = x[rng.random(len(x)) > 0.17]
    y = 1.5 * x.x + rng.normal(size=len(x))
    ref = lm.PanelOLS(y, x, entity_effects=True, time_effects=True).fit()
    shifted = lm.PanelOLS(y + 1e11, x, entity_effects=True, time_effects=True).fit(use_lsmr=True)
    fit = as_spatial_fit(shifted)
    np.testing.assert_allclose(fit.estimates, [ref.params.x], atol=1e-4)


def test_spatial_fit_unbalanced_effects_are_invariant_to_regressor_units():
    pytest.importorskip("pyhdfe")
    from spatial_spur import spatial_fit

    d = fixture(88)
    d = d[(d.g < 2) | (d.h > 6)]
    ref = smf.ols("y ~ x + C(g) + C(h)", d).fit()
    with pytest.raises(ValueError, match="absorbed|not separately identified"):
        spatial_fit([ref.params.x, 0], d[["x", "h"]], ref.resid, fixed_effects=d[["g", "h"]])
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    target = scpc(ref, d, **opts).scpcstats[-1]
    # Even if the group partition is unchanged, check every input before
    # pandas can align a later Series to the first one's index.
    for groups in (
        {"g": d.g, "h": d.h.iloc[::-1]},
        {"g": d.g.iloc[::-1], "h": d.h},
        [d.g, d.h],
        (row for _, row in d[["g", "h"]].iloc[::-1].iterrows()),
    ):
        with pytest.raises(ValueError, match="fixed_effects.*order"):
            spatial_fit([ref.params.x], d[["x"]], ref.resid, fixed_effects=groups)
    for groups in ({"g": d.g, "h": d.h}, d[["g", "h"]].to_numpy()):
        fit = spatial_fit([ref.params.x], d[["x"]], ref.resid, fixed_effects=groups)
        np.testing.assert_allclose(scpc(fit, d, **opts).scpcstats[0], target, atol=1e-9)
    for scale in (1e-13, 1e12):
        fit = spatial_fit(
            [ref.params.x / scale], d[["x"]] * scale, ref.resid, fixed_effects=d[["g", "h"]]
        )
        result = scpc(fit, d[["a", "b"]], **opts).scpcstats[0]
        np.testing.assert_allclose(result[1:4] * [scale, 1, 1], target[1:4], atol=1e-9)
    # Combining these columns as floats would merge distinct group identifiers.
    groups = d[["g", "h"]].assign(g=d.g + 2**56, h=d.h.astype(float))
    fit = spatial_fit([ref.params.x], d[["x"]], ref.resid, fixed_effects=groups)
    np.testing.assert_allclose(scpc(fit, d, **opts).scpcstats[0], target, atol=1e-9)

    # A sparse cycle converges slowly. A fully absorbed column can have a
    # remainder larger than 1e-8 even with a tight change tolerance.
    i = np.arange(3 * 256)
    g = i // 3
    h = (g + (i % 3 == 0)) % 256
    u = np.tile([0.0, 1, -1], 256)
    with pytest.raises(ValueError, match="absorbed"):
        spatial_fit([0], h[:, None], u, fixed_effects=np.c_[g, h])
    x = u * (-1.0) ** g
    with pytest.raises(ValueError, match="not separately identified"):
        spatial_fit([0, 0], np.c_[x, x + h / 256], u, fixed_effects=np.c_[g, h])


def test_native_build_info_matches_package_version():
    from spatial_spur import _native

    assert isinstance(sm, object)
    assert _native.build_info()["package_version"] == __version__


def test_pyfixest_constant_shared_column_rejected_on_external_frame():
    pf = pytest.importorskip("pyfixest")
    d = fixture(36).assign(k=1)
    m = pf.feols("y ~ x", d)
    external = d[["a", "b", "k"]].iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="row_id"):
        scpc(m, external, coords_euclidean=["a", "b"], nthreads=1)


def test_pyfixest_duplicate_excluded_rows_do_not_break_unique_fitted_lookup():
    pf = pytest.importorskip("pyfixest")
    d = fixture(40)
    # Two excluded rows with identical values across all columns (both dropped via missing y).
    d.iloc[0] = d.iloc[1].values
    d.loc[d.index[:2], "y"] = np.nan
    m = pf.feols("y ~ x", d)
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    expected = scpc(m, d, **opts)
    actual = scpc(m, d.iloc[::-1], **opts)
    np.testing.assert_allclose(expected.scpcstats, actual.scpcstats)

    # Duplicate fitted rows must still raise a clear ValueError.
    d_dup_fit = fixture(40)
    d_dup_fit.iloc[1] = d_dup_fit.iloc[0].values
    m_dup = pf.feols("y ~ x", d_dup_fit)
    with pytest.raises(ValueError, match="row_id"):
        scpc(m_dup, d_dup_fit.iloc[::-1], **opts)


def test_nystrom_single_sample_does_not_stop_at_initial_limit():
    rng = np.random.default_rng(123)
    d = pd.DataFrame(
        {
            "a": rng.uniform(0, 10, 48),
            "b": rng.uniform(0, 10, 48),
            "x": rng.normal(size=48),
        }
    )
    d["y"] = 1.0 + 0.5 * d["x"] + rng.normal(scale=0.3, size=48)
    m = smf.ols("y ~ x", d).fit()
    out = scpc(
        m,
        d,
        coords_euclidean=["a", "b"],
        avc=0.005,
        method="nystrom",
        landmarks=27,
        landmark_samples=1,
        large_n_seed=1,
        nthreads=1,
    )
    assert out.q > 10


def test_pyfixest_ordinary_factor_i_matches_C_while_varying_slopes_fail():
    pf = pytest.importorskip("pyfixest")
    d = fixture(36)
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1}
    for extra in ("", " | h"):
        fit_i = pf.feols(f"y ~ x + i(g){extra}", d)
        fit_c = pf.feols(f"y ~ x + C(g){extra}", d)
        res_i = scpc(fit_i, d, **opts)
        res_c = scpc(fit_c, d, **opts)
        np.testing.assert_allclose(res_i.scpcstats, res_c.scpcstats)

    fit_slope = pf.feols("y ~ x | g", d)
    fit_slope._has_varying_slopes = True
    with pytest.raises(ValueError, match="varying-slope"):
        scpc(fit_slope, d, **opts)


def test_numeric_matrix_rejects_complex_boolean_and_nullable_na():
    d = fixture(24)
    fit = smf.ols("y ~ x", d).fit()
    complex_coords = d[["a", "b"]].to_numpy().astype(np.complex128) + 1j
    with pytest.raises((TypeError, ValueError), match="numeric"):
        scpc(fit, coords=complex_coords, nthreads=1)
    bool_coords = np.column_stack([np.arange(len(d)) % 2 == 0, np.arange(len(d)) % 3 == 0])
    with pytest.raises((TypeError, ValueError), match="numeric"):
        scpc(fit, coords=bool_coords, nthreads=1)
    nullable_coords = pd.DataFrame(
        {"a": pd.array(d["a"], dtype="Float64"), "b": pd.array(d["b"], dtype="Float64")}
    )
    nullable_coords.loc[0, "a"] = pd.NA
    with pytest.raises(ValueError, match="missing or non-finite"):
        scpc(fit, coords=nullable_coords, nthreads=1)


@pytest.mark.parametrize("method", [sm.OLS, sm.WLS])
def test_zero_slope_influence_after_shifting_the_regressor(method):
    # Every nonzero residual is on a row with exactly zero slope influence.
    i = np.arange(8)
    x = np.array([-1, 1, -1, 1, 0, 0, 0, 0])
    y = np.tile([-1.0, 1.0], 4)
    for shift, order in ((0, i), (1, i), (0, np.roll(i, -3))):
        fit = method(y[order], sm.add_constant(x[order] + shift)).fit()
        for cluster in (None, i):
            for uncond in (False, True):
                with pytest.raises(ValueError, match="degenerate|cannot be resolved"):
                    scpc(fit, coords=order[:, None], cluster=cluster, uncond=uncond, nthreads=1)

    # Asking for just the slope must not turn roundoff into a nonzero variance.
    for order in (np.array([6, 1, 5, 3, 0, 7, 4, 2]), np.array([4, 1, 0, 3, 2, 5, 7, 6])):
        fit = method(y[order], sm.add_constant(x[order], prepend=False)).fit()
        with pytest.raises(ValueError, match="degenerate|cannot be resolved"):
            scpc(fit, coords=order[:, None], ncoef=1, uncond=True, nthreads=1)

    y[:4] += 1e-9 * np.array([1, 1, -1, -1])
    fit = method(y, sm.add_constant(x)).fit()
    assert scpc(fit, coords=i[:, None], uncond=True, nthreads=1).scpcstats[1, 1] > 0


def test_wls_shift_and_reversal_preserve_slope_decision():
    # The last two observations are at the mean, so their slope directions
    # are zero. A spurious negative sign changes the 5% decision.
    x = np.array([0, 2, 0, 2, 1, 1]) + 10_000
    y = 2.32 * x + [1, 1, -1, -1, 0, 0]
    i = np.arange(len(x))
    ols = scpc(sm.OLS(y, sm.add_constant(x)).fit(), coords=i[:, None], nthreads=1)
    assert ols.scpcstats[1, 3] > 0.05
    for order in (i, i[::-1], [0, 3, 1, 5, 4, 2], [0, 1, 2, 4, 3, 5]):
        fit = sm.WLS(y[order], sm.add_constant(x[order])).fit()
        for benchmark in ("both", "raw", "precision"):
            res = scpc(fit, coords=i[order, None], weight_benchmark=benchmark, nthreads=1)
            assert not res.reject_95[1]
            np.testing.assert_allclose(res.scpcstats[1, 3], ols.scpcstats[1, 3], atol=1e-10, rtol=0)


def test_wls_unresolved_site_influence():
    # Only rows with an all-zero design have nonzero residuals. Rounding in
    # the fitted coefficients must not manufacture variance on the other rows.
    i = np.arange(8)
    x = np.array([0, 0, 2, 1, 1, 1, 1, 1], dtype=float)
    design = np.column_stack((x, x * i))
    response = design.sum(axis=1) + [1, -1, 0, 0, 0, 0, 0, 0]
    for order in (i, i[::-1]):
        fit = sm.WLS(response[order], design[order]).fit()
        with pytest.raises(ValueError, match="degenerate|normal equations|cannot be resolved"):
            scpc(fit, coords=order[:, None], uncond=True, nthreads=1)

    # The intercept influence is +/-1/16 at the last eight sites. With a nearly
    # constant regressor the inverse cross-product cannot resolve those terms.
    z = np.r_[np.tile([-1.0, 1.0], 4), np.zeros(8)]
    y = 1 / 32 + np.r_[np.zeros(8), np.tile([1.0, -1.0], 4)]
    for copies in (1, 2):
        g = np.arange(16).repeat(copies)
        fit = sm.WLS(y[g], sm.add_constant(1 + 2.0**-24 * z[g])).fit()
        for cluster in (None, g):
            with pytest.raises(ValueError, match="influence cannot be resolved"):
                scpc(fit, coords=g[:, None], cluster=cluster, ncoef=1, uncond=True, nthreads=1)

    # Opposite residuals at identical design rows cancel within every site.
    g = np.arange(16).repeat(2)
    x = 1 + 1e-3 * np.sin(g)
    fit = sm.WLS(1 / 32 + np.tile([1.0, -1.0], 16), sm.add_constant(x)).fit()
    with pytest.raises(ValueError, match="degenerate|cannot be resolved"):
        scpc(fit, coords=g[:, None], cluster=g, uncond=True, nthreads=1)


def test_wls_scpc_benchmarks_identities_and_validation():
    from spatial_spur import svptest

    d = fixture(40)
    opts = {"coords_euclidean": ["a", "b"], "nthreads": 1, "cvs": True}

    # Constant weights match unweighted OLS across all weight benchmarks.
    ols_fit = smf.ols("y ~ x", d).fit()
    ols_res = scpc(ols_fit, d, **opts)
    wls_const = smf.wls("y ~ x", d, weights=np.full(len(d), 4.5)).fit()
    for bench in ("both", "raw", "precision"):
        res_c = scpc(wls_const, d, weight_benchmark=bench, **opts)
        assert res_c.estimator == "wls"
        assert res_c.inference == "conditional_wls"
        assert res_c.weight_benchmark == bench
        np.testing.assert_allclose(res_c.scpcstats, ols_res.scpcstats, rtol=1e-10, atol=1e-10)

    # Non-constant weights: precision matches sqrt(w)-rescaled OLS, both == max(raw, precision).
    w = np.exp(np.linspace(-1.5, 2.0, len(d)))
    wls_fit = smf.wls("y ~ x", d, weights=w).fit()
    res_both = scpc(wls_fit, d, **opts)
    res_raw = scpc(wls_fit, d, weight_benchmark="raw", **opts)
    res_prec = scpc(wls_fit, d, weight_benchmark="precision", **opts)
    assert res_both.weight_benchmark == "both"
    assert "weight_benchmark=both" in res_both.summary()

    sw = np.sqrt(w)
    x_mat = np.column_stack([sw, sw * d["x"].to_numpy()])
    ols_tilde = sm.OLS(sw * d["y"].to_numpy(), x_mat).fit()
    res_tilde = scpc(ols_tilde, coords=d[["a", "b"]].to_numpy(), nthreads=1, cvs=True)
    np.testing.assert_allclose(res_prec.scpcstats, res_tilde.scpcstats, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        res_both.scpcstats[:, 3],
        np.maximum(res_raw.scpcstats[:, 3], res_prec.scpcstats[:, 3]),
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        res_both.critical_95,
        np.maximum(res_raw.critical_95, res_prec.critical_95),
        rtol=1e-12,
        atol=1e-12,
    )

    # Weight scaling invariance, extreme positive weight ratio preservation, no-intercept WLS,
    # unconditional WLS, clustered WLS, Nystrom WLS.
    wls_scaled = smf.wls("y ~ x", d, weights=w * 1e5).fit()
    res_scaled = scpc(wls_scaled, d, **opts)
    np.testing.assert_allclose(res_scaled.scpcstats, res_both.scpcstats, rtol=1e-10, atol=1e-10)

    w_ext = np.where(np.arange(len(d)) < 5, 1e165, 1e-165)
    wls_ext = sm.WLS(d["y"], sm.add_constant(d[["x"]]), weights=w_ext).fit()
    res_ext_cond = scpc(wls_ext, d, **opts)
    res_ext_uncond = scpc(wls_ext, d, uncond=True, **opts)
    assert np.all(np.isfinite(res_ext_cond.scpcstats))
    assert np.all(np.isfinite(res_ext_uncond.scpcstats))
    # Rescaling fitted slope units across extreme scales preserves both conditional and
    # unconditional WLS inference, and fits failing weighted normal equations are rejected.
    x_huge_units = np.column_stack([np.ones(len(d)), d["x"].to_numpy() * 1e100])
    res_ext_units = scpc(sm.WLS(d["y"], x_huge_units, weights=w_ext).fit(method="qr"), d, **opts)
    np.testing.assert_allclose(
        res_ext_units.scpcstats[:, 2:4], res_ext_cond.scpcstats[:, 2:4], rtol=1e-10, atol=1e-10
    )
    # Default pinv drops a regressor at extreme unit disparity and is rejected up front.
    with pytest.raises(ValueError, match="rank-deficient host fit"):
        scpc(sm.WLS(d["y"], x_huge_units, weights=w_ext).fit(), d, **opts)
    for tiny_scale in (1e-16, 2.0**-50):
        x_tiny_slope = np.column_stack([np.ones(len(d)), d["x"].to_numpy() * tiny_scale])
        for cls in (sm.OLS, sm.WLS):
            with pytest.raises(ValueError, match="rank-deficient host fit"):
                scpc(cls(d["y"], x_tiny_slope).fit(), d, **opts)
            if cls is sm.WLS:
                with pytest.raises(ValueError, match="rank-deficient host fit"):
                    scpc(cls(d["y"], x_tiny_slope).fit(), d, uncond=True, **opts)
        res_qr = scpc(sm.WLS(d["y"], x_tiny_slope, weights=w).fit(method="qr"), d, **opts)
        np.testing.assert_allclose(
            res_qr.scpcstats[:, 2:4], res_both.scpcstats[:, 2:4], rtol=1e-10, atol=1e-10
        )
    for unit_scale in (1e-140, 1e140):
        x_scaled_slope = np.column_stack([np.ones(len(d)), d["x"].to_numpy() * unit_scale])
        fit_scaled = sm.WLS(d["y"], x_scaled_slope, weights=w).fit(method="qr")
        res_scaled_cond = scpc(fit_scaled, d, **opts)
        res_scaled_uncond = scpc(fit_scaled, d, uncond=True, **opts)
        np.testing.assert_allclose(
            res_scaled_cond.scpcstats[:, 2:4], res_both.scpcstats[:, 2:4], rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            res_scaled_uncond.scpcstats[:, 2:4],
            scpc(wls_fit, d, uncond=True, **opts).scpcstats[:, 2:4],
            rtol=1e-10,
            atol=1e-10,
        )
    # Beyond statsmodels' own R'R inversion range (~1e154), scpc still stays unit-invariant at 1e±170.
    for unit_scale in (1e-170, 1e170):
        fit_ext_unit = smf.wls("y ~ x", d, weights=w).fit()
        fit_ext_unit.model.exog = np.column_stack([np.ones(len(d)), d["x"].to_numpy() * unit_scale])
        fit_ext_unit._results.params = np.array(
            [wls_fit.params.iloc[0], wls_fit.params.iloc[1] / unit_scale]
        )
        res_eu = scpc(fit_ext_unit, d, **opts)
        np.testing.assert_allclose(
            res_eu.scpcstats[:, 2:4], res_both.scpcstats[:, 2:4], rtol=1e-10, atol=1e-10
        )
    # Mutated WLS weights violate weighted normal equations and are rejected.
    bad_wls = smf.wls("y ~ x", d, weights=w).fit()
    bad_wls.model.weights = w[::-1].copy()
    with pytest.raises(ValueError, match="normal equations"):
        scpc(bad_wls, d, **opts)
    x_nuis_huge = np.column_stack([d["x"].to_numpy(), np.ones(len(d)), d["z"].to_numpy() * 1e170])
    res_nuis_wls = scpc(
        sm.WLS(d["y"], x_nuis_huge, weights=np.ones(len(d))).fit(method="qr"), d, ncoef=1, **opts
    )
    res_nuis_ols = scpc(sm.OLS(d["y"], x_nuis_huge).fit(method="qr"), d, ncoef=1, **opts)
    np.testing.assert_allclose(
        res_nuis_wls.scpcstats, res_nuis_ols.scpcstats, rtol=1e-10, atol=1e-10
    )
    w_extreme = np.where(np.arange(len(d)) < 5, 1e308, 1e-320)
    wls_extreme = sm.WLS(d["y"], sm.add_constant(d[["x"]]), weights=w_extreme).fit()
    for uncond_flag in (False, True):
        assert np.all(np.isfinite(scpc(wls_extreme, d, uncond=uncond_flag, **opts).scpcstats))

    wls_nocons = smf.wls("y ~ 0 + x + z", d, weights=w).fit()
    res_nocons = scpc(wls_nocons, d, **opts)
    assert res_nocons.scpcstats.shape == (2, 6)
    assert np.all(np.isfinite(res_nocons.scpcstats))

    res_uncond = scpc(wls_fit, d, uncond=True, **opts)
    assert res_uncond.inference == "unconditional"
    assert res_uncond.weight_benchmark is None
    with pytest.raises(ValueError, match="weight_benchmark"):
        scpc(wls_fit, d, uncond=True, weight_benchmark="raw", **opts)

    d_cl = d.copy()
    d_cl["a"] = d_cl["g"].astype(float) / 10.0
    d_cl["b"] = (d_cl["g"].astype(float) ** 2) / 100.0
    wls_cl = smf.wls("y ~ x", d_cl, weights=w).fit()
    res_cl = scpc(wls_cl, d_cl, coords_euclidean=["a", "b"], cluster="g", nthreads=1)
    assert res_cl.n_sites == d_cl["g"].nunique()

    # Zero per-site residual sums under clustered WLS must report degenerate variance.
    df_zero = pd.DataFrame(
        {
            "g": np.repeat(np.arange(20), 2),
            "s": np.repeat(np.arange(20, dtype=float), 2),
            "y": np.tile([0.0, 2.0], 20),
        }
    )
    wls_zero = sm.WLS(df_zero["y"], np.ones((40, 1)), weights=np.ones(40)).fit()
    with pytest.raises(ValueError, match="degenerate|zero"):
        scpc(wls_zero, df_zero, coords_euclidean=["s"], cluster="g", nthreads=1)

    res_nys = scpc(
        wls_fit,
        d,
        coords_euclidean=["a", "b"],
        method="nystrom",
        landmarks=20,
        landmark_samples=3,
        large_n_seed=7,
        nthreads=1,
    )
    assert res_nys.method == "nystrom"

    # Validation errors: zero/negative weights, invalid benchmark, SVP rejection.
    w_zero = w.copy()
    w_zero[0] = 0.0
    with pytest.raises(ValueError, match="strictly positive"):
        scpc(smf.wls("y ~ x", d, weights=w_zero).fit(), d, **opts)
    with pytest.raises(ValueError, match="weight_benchmark"):
        scpc(wls_fit, d, weight_benchmark="invalid", **opts)
    with pytest.raises(ValueError, match="unweighted"):
        svptest(wls_fit, d, coords_euclidean=["a", "b"], nthreads=1)
