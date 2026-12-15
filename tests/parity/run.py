"""Run the installed Python, R, and Stata interfaces on common inputs."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from spatial_spur import (
    load_chetty_data,
    scpc,
    spur,
    spurhalflife,
    spurhalflife_point,
    spurtransform,
    standardize,
    svpscale,
    svptest,
)

HERE = Path(__file__).resolve().parent
TERMS = [
    "fracblack",
    "racseg",
    "segpov25",
    "fraccom15",
    "hipc",
    "gini",
    "incsh1",
    "tsr",
    "tsperc",
    "hsdrop",
    "scind",
    "fracrel",
    "crimer",
    "fracsm",
    "fracdiv",
    "fracmar",
    "loctr",
    "colpc",
    "coltui",
    "colgrad",
    "manshare",
    "chimp",
    "tlfpr",
    "migirate",
    "migorate",
    "fracfor",
]
GEO = {"lon": "lon", "lat": "lat", "nthreads": 1, "backend": "rust"}
ARCHIVES = HERE / "fixtures"


def summary(result, case, stage):
    table = result.table.rename(columns={"ci_lower": "lo", "ci_upper": "hi"})
    table["cv"] = result.critical_95
    table["term"] = ["_cons" if name == "Intercept" else name for name in table.index]
    table["case"], table["stage"], table["q"], table["n"] = case, stage, result.q, result.n_obs
    return table.reset_index(drop=True)


def common_inputs(directory, full_chetty):
    chetty = load_chetty_data().query("state not in ['AK', 'HI']")
    common = standardize(
        chetty[["am", "fracblack", "gini", "lon", "lat"]].dropna().iloc[::6],
        ["am", "fracblack", "gini"],
    ).rename(columns={"am": "y", "fracblack": "x", "gini": "x2"})
    row = np.arange(len(common))
    common = common.assign(g=row % 7, h=row // 14, wt=np.exp(common.x2.clip(-2, 2)))
    common.to_csv(directory / "common.csv", index=False, float_format="%.17g")
    common = pd.read_csv(directory / "common.csv", float_precision="round_trip")
    rng = np.random.default_rng(54)
    normals = rng.standard_normal((12, 400)).astype("<f8")
    half_normals = rng.standard_normal((6, 400)).astype("<f8")
    normals.tofile(directory / "diagnostics.bin")
    half_normals.tofile(directory / "halflife.bin")
    p = spur(
        "y ~ x + x2",
        common,
        q=6,
        draws=normals[:6],
        tuning_draws=normals[6:],
        cvs=True,
        **GEO,
    )
    common_ols = sm.OLS.from_formula("y ~ x + x2", common).fit()
    # The precision benchmark equals OLS after scaling the entire design by sqrt(w).
    # Dropping the indicators after demeaning preserves both slopes and SEs here
    # but changes the conditional critical values and intervals.
    x = pd.get_dummies(
        common[["x", "x2", "g", "h"]], columns=["g", "h"], drop_first=True, dtype=float
    ).assign(intercept=1.0)
    sw = np.sqrt(common.wt)
    scaled = sm.OLS(common.y * sw, x.mul(sw, axis=0)).fit()
    weighted = sm.WLS(common.y, x, weights=common.wt).fit()
    coords = common[["lon", "lat"]].to_numpy()
    reference = scpc(scaled, coords=coords, geographic=True, ncoef=2, nthreads=1)
    actual = scpc(weighted, common, ncoef=2, weight_benchmark="precision", **GEO)
    wls_rows = summary(reference, "wls_indicators", "levels")
    compare(wls_rows, summary(actual, "wls_indicators", "levels"), ["case", "stage", "term"], "WLS")
    svp_auto = svptest(common_ols, common, **GEO)
    svp_q6 = svptest(common_ols, common, q=6, **GEO)
    svp_ny = svptest(
        common_ols,
        common,
        q=6,
        method="nystrom",
        landmarks=40,
        landmark_samples=4,
        large_n_seed=7,
        **GEO,
    )
    scale_q6 = svpscale(
        common_ols,
        common,
        q=6,
        seed=42,
        nrep=5000,
        reference_distance=1_000_000.0,
        **GEO,
    )
    scale_ny = svpscale(
        common_ols,
        common,
        q=6,
        seed=42,
        nrep=1500,
        reference_distance=1_000_000.0,
        method="nystrom",
        landmarks=40,
        landmark_samples=4,
        large_n_seed=7,
        **GEO,
    )
    svp_mult = scale_q6.multipliers
    half = spurhalflife("y", common, q=6, draws=half_normals, normdist=True, **GEO)
    half_raw = spurhalflife("y", common, q=6, draws=half_normals, normdist=False, **GEO)
    p_seeded = spur("y ~ x + x2", common, q=6, nrep=400, nrep_tune=250, seed=42, cvs=True, **GEO)
    half_seeded = spurhalflife("y", common, q=6, nrep=400, seed=42, normdist=True, **GEO)
    half_pt_seeded = spurhalflife_point(
        "y", common, 0.25, q=6, nrep=400, seed=42, normdist=True, **GEO
    )
    diagnostic = pd.DataFrame(
        [(name, t.lr, t.pvalue, t.ha_param, *t.cvalue) for name, t in p.tests.items()]
        + [
            (f"{name}_seeded", t.lr, t.pvalue, t.ha_param, *t.cvalue)
            for name, t in p_seeded.tests.items()
        ],
        columns=["test", "statistic", "p", "ha", "cv01", "cv05", "cv10"],
    )
    cvs_df = pd.concat(
        [
            pd.DataFrame(p.levels.scpccvs, columns=["cv32", "cv10", "cv05", "cv01"]).assign(
                stage="levels",
                term=[("_cons" if n == "Intercept" else n) for n in p.levels.coef_names],
            ),
            pd.DataFrame(p.transformed.scpccvs, columns=["cv32", "cv10", "cv05", "cv01"]).assign(
                stage="adjusted",
                term=[("_cons" if n == "Intercept" else n) for n in p.transformed.coef_names],
            ),
        ],
        ignore_index=True,
    )

    clustered = pd.concat(
        [
            common.iloc[:20].assign(cl=np.arange(20), y=common.y.iloc[:20] + 0.1),
            common.iloc[:20].assign(cl=np.arange(20), x=common.x.iloc[:20] + 0.2),
        ],
        ignore_index=True,
    )
    clustered.to_csv(directory / "clustered.csv", index=False, float_format="%.17g")
    clustered = pd.read_csv(directory / "clustered.csv", float_precision="round_trip")
    clustered_ols = sm.OLS(clustered.y, sm.add_constant(clustered[["x"]])).fit()
    cl_fit = scpc(clustered_ols, clustered, cluster="cl", **GEO)
    cl_summary = summary(cl_fit, "clustered", "levels")
    cl_summary["term"] = ["_cons" if t == "const" else t for t in cl_summary["term"]]

    svp_cl = svptest(clustered_ols, clustered, cluster="cl", q=4, **GEO)
    scale_cl = svpscale(clustered_ols, clustered, cluster="cl", q=4, seed=42, nrep=1500, **GEO)
    svp_test_df = pd.concat(
        [
            res.stats[["statistic", "pvalue", "cv_10", "cv_05", "cv_01"]]
            .assign(
                case=case,
                term=[("_cons" if n in ("Intercept", "const") else n) for n in res.coef_names],
                q=res.q,
            )
            .reset_index(drop=True)
            for case, res in (
                ("common_auto", svp_auto),
                ("common_q6", svp_q6),
                ("nystrom_geo", svp_ny),
                ("clustered", svp_cl),
            )
        ],
        ignore_index=True,
    )
    svp_scale_df = pd.concat(
        [
            res.stats[["kappa_unit", "kappa_phys", "sigma_delta_beta", "psi_hat"]]
            .assign(
                case=case,
                term=[("_cons" if n in ("Intercept", "const") else n) for n in res.coef_names],
                q=res.q,
            )
            .reset_index(drop=True)
            for case, res in (
                ("common_q6", scale_q6),
                ("nystrom_geo", scale_ny),
                ("clustered", scale_cl),
            )
        ],
        ignore_index=True,
    )

    ny_fit = scpc(
        sm.OLS(common.y, sm.add_constant(common[["x", "x2"]])).fit(),
        common,
        method="nystrom",
        landmarks=40,
        landmark_samples=4,
        large_n_seed=7,
        **GEO,
    )
    ny_summary = summary(ny_fit, "nystrom_geo", "levels")
    ny_summary["term"] = ["_cons" if t == "const" else t for t in ny_summary["term"]]

    nn_tr = spurtransform("y", common, transformation="nn", **GEO)["h_y"].to_numpy()
    iso_tr = spurtransform("y", common, transformation="iso", radius=500000.0, **GEO)[
        "h_y"
    ].to_numpy()
    cl_tr = spurtransform(
        "y", clustered, transformation="cluster", clustvar="cl", nthreads=1, backend="rust"
    )["h_y"].to_numpy()
    transforms = (nn_tr, iso_tr, cl_tr)

    fits = [
        summary(p.levels, "common", "levels"),
        summary(p.transformed, "common", "adjusted"),
        summary(p_seeded.levels, "common_seeded", "levels"),
        summary(p_seeded.transformed, "common_seeded", "adjusted"),
        cl_summary,
        ny_summary,
        wls_rows,
    ]
    if full_chetty:
        cases = []
        for name in TERMS:
            d = standardize(chetty[["am", name, "lon", "lat"]].dropna(), ["am", name])
            cases.append(d.rename(columns={"am": "y", name: "x"}).assign(term=name))
        pd.concat(cases).to_csv(directory / "chetty-cases.csv", index=False, float_format="%.17g")
        for term, data in pd.read_csv(
            directory / "chetty-cases.csv", float_precision="round_trip"
        ).groupby("term", sort=False):
            a = scpc(sm.OLS(data.y, data[["x"]]).fit(), data, **GEO)
            transformed = spurtransform("y~x", data, **GEO).rename(
                columns={"x": "x_orig", "h_x": "x"}
            )
            b = scpc(sm.OLS(transformed.h_y, transformed[["x"]]).fit(), transformed, **GEO)
            fits.extend([summary(a, term, "levels"), summary(b, term, "adjusted")])
    return (
        pd.concat(fits),
        diagnostic,
        (half.components, half_raw.components, half_seeded.components, half_pt_seeded.pvalue),
        cvs_df,
        transforms,
        (svp_test_df, svp_scale_df, svp_mult),
    )


def compare(expected, result, keys, label):
    a = expected.set_index(keys).sort_index().sort_index(axis=1)
    b = result.set_index(keys).sort_index().sort_index(axis=1)
    assert a.index.equals(b.index) and a.columns.equals(b.columns), label
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), rtol=3e-9, atol=5e-10, err_msg=label)
    return float(np.max(np.abs(a.to_numpy() - b.to_numpy())))


def historical(fits, path):
    archive = json.loads(path.read_text())
    previous = json.loads((ARCHIVES / "chetty_0_3_9.json").read_text())
    historical = {}
    chetty_cases = [name.lower() for name in archive["reg_names"]]
    for stage, name in (("levels", "ols"), ("adjusted", "fgls")):
        actual = fits.loc[(fits.stage == stage) & (fits.case.isin(chetty_cases))].set_index("case")
        actual = actual.loc[chetty_cases]
        original = archive[name]
        if stage == "levels":
            np.testing.assert_allclose(actual.coef, original["beta"], atol=2e-10)
        old = np.array(
            [
                previous[name]["levels" if stage == "levels" else "transformed"]["stats"]
                for name in actual.index
            ]
        )
        low = np.abs(actual.lo - original["lo"])
        high = np.abs(actual.hi - original["hi"])
        historical[stage] = {
            "largest_se_difference_vs_matlab": float(np.max(np.abs(actual.se - original["se"]))),
            "max_se_change_from_0_3_9": float(np.max(np.abs(actual.se - old[:, 1]))),
            "changed_q_vs_matlab": [
                c
                for c, q_new, q_old in zip(actual.index, actual.q, original["q"], strict=True)
                if int(q_new) != int(q_old)
            ],
            "largest_endpoint_difference": float(max(low.max(), high.max())),
            "case": low.idxmax() if low.max() >= high.max() else high.idxmax(),
            "different_5_percent_decisions": actual.index[
                ((actual.lo > 0) | (actual.hi < 0))
                != ((np.asarray(original["lo"]) > 0) | (np.asarray(original["hi"]) < 0))
            ].tolist(),
        }
    return historical


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--stata-package", type=Path)
    parser.add_argument("--stata", default="stata")
    parser.add_argument("--skip-stata", action="store_true")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--chetty", action="store_true")
    parser.add_argument(
        "--historical-reference", type=Path, default=ARCHIVES / "chetty_matlab.json"
    )
    args = parser.parse_args()
    if not args.skip_stata and args.stata_package is None:
        parser.error("--stata-package is required unless --skip-stata is set")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    (work / "plus").mkdir()
    fits, diagnostic, half_bundle, cvs_df, transforms, svp_bundle = common_inputs(work, args.chetty)
    half, half_raw, half_seeded, half_pt_p = half_bundle
    svp_test_df, svp_scale_df, svp_mult = svp_bundle
    fits.to_csv(work / "scpc-python.csv", index=False)

    env = os.environ.copy()
    with (work / "r.log").open("w") as log:
        subprocess.run(
            [args.rscript, "--vanilla", HERE / "host.R"],
            cwd=work,
            env=env,
            stderr=subprocess.STDOUT,
            stdout=log,
            check=True,
        )
    hosts = [("r", pd.read_csv, "csv")]
    if not args.skip_stata:
        subprocess.run(
            [
                args.stata,
                "-b",
                "do",
                str(HERE / "host.do"),
                str(args.stata_package.resolve()),
                str(work / "plus"),
            ],
            cwd=work,
            check=True,
        )
        stata_log = work / "plus.log"
        if not stata_log.exists():
            stata_log = next(path for path in work.glob("*.log") if path.name != "r.log")
        assert "Stata parity completed\n" in stata_log.read_text(), stata_log
        hosts.append(("stata", pd.read_stata, "dta"))
    result = {"chetty_fits_per_host": 52 if args.chetty else 0, "common_draws": 400}
    nn_py, iso_py, cl_py = transforms
    for lang, read, extension in hosts:
        result[lang] = {
            "scpc_max_abs_difference": compare(
                fits, read(work / f"scpc-{lang}.{extension}"), ["case", "stage", "term"], lang
            ),
            "diagnostic_max_abs_difference": compare(
                diagnostic, read(work / f"diagnostics-{lang}.{extension}"), ["test"], lang
            ),
            "cvs_max_abs_difference": compare(
                cvs_df, read(work / f"cvs-{lang}.{extension}"), ["stage", "term"], f"{lang}-cvs"
            ),
        }
        matrix = read(work / f"halflife-{lang}.{extension}").to_numpy()
        matrix_raw = read(work / f"halflife_raw-{lang}.{extension}").to_numpy()
        matrix_seeded = read(work / f"halflife_seeded-{lang}.{extension}").to_numpy()
        pt_row = read(work / f"halflife_pt-{lang}.{extension}").to_numpy().ravel()
        if lang == "stata":
            matrix[:, 1] = np.nan_to_num(matrix[:, 1], nan=np.inf, posinf=np.inf)
            matrix_raw[:, 1] = np.nan_to_num(matrix_raw[:, 1], nan=np.inf, posinf=np.inf)
            matrix_seeded[:, 1] = np.nan_to_num(matrix_seeded[:, 1], nan=np.inf, posinf=np.inf)
        np.testing.assert_allclose(half, matrix, rtol=2e-9, atol=1e-10, err_msg=lang)
        np.testing.assert_allclose(
            half_raw, matrix_raw, rtol=2e-9, atol=1e-10, err_msg=f"{lang}-raw"
        )
        np.testing.assert_allclose(
            half_seeded, matrix_seeded, rtol=2e-9, atol=1e-10, err_msg=f"{lang}-seeded"
        )
        np.testing.assert_allclose(
            half_pt_p, float(pt_row[0]), rtol=1e-12, atol=1e-12, err_msg=f"{lang}-pt"
        )
        nn_other = read(work / f"tr_nn_{lang}.{extension}")["h_y"].to_numpy()
        iso_other = read(work / f"tr_iso_{lang}.{extension}")["h_y"].to_numpy()
        cl_other = read(work / f"tr_cl_{lang}.{extension}")["h_y"].to_numpy()
        np.testing.assert_allclose(nn_py, nn_other, rtol=1e-11, atol=1e-12, err_msg=f"{lang}-nn")
        np.testing.assert_allclose(iso_py, iso_other, rtol=1e-11, atol=1e-12, err_msg=f"{lang}-iso")
        np.testing.assert_allclose(cl_py, cl_other, rtol=1e-11, atol=1e-12, err_msg=f"{lang}-cl")
        result[lang]["svptest_max_abs_difference"] = compare(
            svp_test_df, read(work / f"svptest-{lang}.{extension}"), ["case", "term"], f"{lang}-svp"
        )
        result[lang]["svpscale_max_abs_difference"] = compare(
            svp_scale_df,
            read(work / f"svpscale-{lang}.{extension}"),
            ["case", "term"],
            f"{lang}-svpscale",
        )
        mult_other = read(work / f"svpscale_mult-{lang}.{extension}").to_numpy().ravel()
        np.testing.assert_allclose(
            svp_mult, mult_other, rtol=1e-11, atol=1e-12, err_msg=f"{lang}-svpmult"
        )
    if args.historical_reference and args.chetty:
        result["historical_matlab"] = historical(fits, args.historical_reference)
    (work / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
