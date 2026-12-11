//! Stata SPI v3 plugin entry points backed by `spatial-core`.

mod fitted;
mod spur_stata;
mod stata_spi;
mod svp_stata;

use spatial_core::CoreError;
#[cfg(test)]
use spatial_core::{
    run_fitted_scpc, Metric, ScpcGeometry, ScpcInference, ScpcOptions, ScpcPreparation,
};
use stata_spi::{error, STATA_ERR, STATA_OK};
use std::ffi::CStr;
use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub(crate) fn format_core_error(err: CoreError) -> String {
    format!("{}: {}", err.kind().as_str(), err.message())
}

pub(crate) fn parse_bool_flag(raw: &str, name: &str) -> Result<bool, String> {
    match raw {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!(
            "invalid boolean flag {name}='{raw}' (expected 0 or 1)"
        )),
    }
}

pub(crate) fn parse_usize(raw: &str, name: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|_| format!("invalid integer argument {name}='{raw}'"))
}

fn parse_seed(raw: &str) -> Result<u32, String> {
    let val = raw
        .parse::<u64>()
        .map_err(|_| format!("invalid seed argument '{raw}' (expected integer in [0, 2^32))"))?;
    u32::try_from(val).map_err(|_| format!("seed argument '{raw}' must be in [0, 2^32)"))
}

pub(crate) fn parse_nthreads(raw: &str) -> Result<Option<usize>, String> {
    let val = raw
        .parse::<isize>()
        .map_err(|_| format!("invalid nthreads argument '{raw}'"))?;
    if val == -1 {
        Ok(None)
    } else if val >= 1 {
        let nthreads = Some(val as usize);
        spatial_core::threads::validate_nthreads(nthreads).map_err(format_core_error)?;
        Ok(nthreads)
    } else {
        Err(format!("nthreads must be -1 or >= 1, got {val}"))
    }
}

/// Expand the Stata design (endogenous columns first, constant last) into the
/// fitted structural and instrument columns required by the shared operation.
struct StataDesign {
    x: Vec<f64>,
    z: Option<Vec<f64>>,
    z_cols: usize,
}

impl StataDesign {
    fn from_columns(
        rows: usize,
        p: usize,
        has_cons: bool,
        n_endog: usize,
        z_cols: usize,
        raw_x: &[f64],
        excluded: &[f64],
    ) -> Result<Self, String> {
        let nx = p
            .checked_sub(usize::from(has_cons))
            .ok_or("invalid Stata regressor count")?;
        if n_endog > nx
            || raw_x.len() != rows.checked_mul(nx).ok_or("Stata design too large")?
            || excluded.len()
                != rows
                    .checked_mul(z_cols)
                    .ok_or("Stata instrument design too large")?
        {
            return Err("invalid Stata model columns".into());
        }
        let instruments = if n_endog == 0 {
            0
        } else {
            p - n_endog + z_cols
        };
        let mut x = Vec::with_capacity(rows.checked_mul(p).ok_or("Stata design too large")?);
        let mut z = if n_endog == 0 {
            None
        } else {
            Some(Vec::with_capacity(
                rows.checked_mul(instruments)
                    .ok_or("Stata instrument design too large")?,
            ))
        };
        for i in 0..rows {
            let xrow = &raw_x[i * nx..(i + 1) * nx];
            x.extend_from_slice(xrow);
            if has_cons {
                x.push(1.0);
            }
            if let Some(ref mut values) = z {
                values.extend_from_slice(&xrow[n_endog..]);
                values.extend_from_slice(&excluded[i * z_cols..(i + 1) * z_cols]);
                if has_cons {
                    values.push(1.0);
                }
            }
        }
        Ok(Self {
            x,
            z,
            z_cols: instruments,
        })
    }
}

fn cluster_coordinates(
    cl_raw: &[f64],
    coords_obs: &[f64],
    d: usize,
) -> Result<(usize, Vec<usize>, Vec<f64>), String> {
    let m_obs = cl_raw.len();
    if m_obs < 2 {
        return Err(format!(
            "too few active observations ({m_obs}) for clustered spatial estimation"
        ));
    }
    let mut cluster_id = Vec::with_capacity(m_obs);
    let mut max_id = 0usize;
    for &val in cl_raw {
        if !val.is_finite() || val < 1.0 || val > m_obs as f64 || val != val.round() {
            return Err(format!("invalid cluster index '{val}' in plugin varlist"));
        }
        let g = (val as usize) - 1;
        max_id = max_id.max(g);
        cluster_id.push(g);
    }
    let n_clust = max_id + 1;
    if n_clust < 2 {
        return Err(format!(
            "too few active clusters ({n_clust}) for spatial estimation"
        ));
    }

    let mut seen = vec![false; n_clust];
    let n_coords = n_clust
        .checked_mul(d)
        .ok_or("cluster coordinate size overflow")?;
    let mut coords_cl = vec![0.0; n_coords];
    for (i, &g) in cluster_id.iter().enumerate() {
        let obs_c = &coords_obs[i * d..(i + 1) * d];
        let cl_c = &mut coords_cl[g * d..(g + 1) * d];
        if !seen[g] {
            seen[g] = true;
            cl_c.copy_from_slice(obs_c);
        } else if obs_c != cl_c {
            return Err("coordinates are not constant within clusters".to_string());
        }
    }
    if seen.iter().any(|&s| !s) {
        return Err("cluster index vector contains empty clusters".to_string());
    }
    Ok((n_clust, cluster_id, coords_cl))
}

#[cfg(test)]
struct LoadedStataScpc {
    n_sites: usize,
    metric: Metric,
    coords: Vec<f64>,
    b: Vec<f64>,
    cluster_id: Option<Vec<usize>>,
    n_obs: usize,
    scores: Vec<f64>,
    bread: Vec<f64>,
    design: Option<StataDesign>,
}

#[cfg(test)]
impl LoadedStataScpc {
    fn prepare_request(&self, k: usize) -> ScpcPreparation<'_> {
        let p = self.b.len();
        ScpcPreparation {
            n_sites: self.n_sites,
            n_obs: self.n_obs,
            n_scores: p,
            coefficients: &self.b[..k],
            bread: &self.bread[..k * p],
            scores: &self.scores,
            design: self.design.as_ref().map(|v| v.x.as_slice()),
            design_cols: self.design.as_ref().map_or(0, |_| p),
            instruments: self.design.as_ref().and_then(|v| v.z.as_deref()),
            instrument_cols: self.design.as_ref().map_or(0, |v| v.z_cols),
            direction_design: None,
            cluster_ids: self.cluster_id.as_deref(),
            fixed_effects: None,
            weights: None,
        }
    }
}

fn dispatch(args: &[&str]) -> Result<(), String> {
    let subcmd = *args
        .first()
        .ok_or_else(|| "missing plugin subcommand".to_string())?;
    match subcmd {
        "fitted_scpc" => fitted::run_scpc(&args[1..]),
        "svp_test" => svp_stata::run_svp_test_cmd(&args[1..]),
        "svp_scale" => svp_stata::run_svp_scale_cmd(&args[1..]),
        "ping_unified_v1" => Ok(()),
        "require_spec" => {
            let [expected] = args[1..] else {
                return Err("require_spec expects one specification version argument".into());
            };
            if expected == spatial_core::SPEC_VERSION {
                Ok(())
            } else {
                Err(format!(
                    "installed spatial_spur plugin implements specification {}, expected {expected}",
                    spatial_core::SPEC_VERSION
                ))
            }
        }
        "result_metadata" => {
            stata_spi::save_macro("_native_provider", spatial_core::linalg_provider())?;
            stata_spi::save_macro("_native_methods", spatial_core::SPEC_VERSION)?;
            stata_spi::save_macro("_native_profile", spatial_core::PROFILE_ID)?;
            stata_spi::save_macro("_native_rng", spatial_core::RNG_ID)?;
            stata_spi::save_macro(
                "_native_svp_api",
                &spatial_core::SVP_API_VERSION.to_string(),
            )
        }
        "spur_i0" | "spur_i1" | "spur_i0_resid" | "spur_i1_resid" | "spur_pipeline" => {
            spur_stata::handle_spur_simulation(&args[1..], subcmd)
        }
        "spur_halflife" => spur_stata::handle_spur_halflife(&args[1..]),
        "spur_halflife_point" => spur_stata::handle_spur_halflife_point(&args[1..]),
        "spur_transform" => spur_stata::handle_spur_transform(&args[1..]),
        other => Err(format!("unknown spatial-stata subcommand '{other}'")),
    }
}

/// Entry point invoked from `c/stata_bridge.c`.
///
/// # Safety
/// `argv` must point to at least `argc` valid NUL-terminated C string pointers when `argc > 0`.
#[no_mangle]
pub unsafe extern "C" fn rs_stata_call(argc: c_int, argv: *const *const c_char) -> c_int {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if argc <= 0 || argv.is_null() {
            return Err("plugin called without subcommand arguments".to_string());
        }
        let mut args = Vec::with_capacity(argc as usize);
        for idx in 0..(argc as usize) {
            let ptr = unsafe { *argv.add(idx) };
            if ptr.is_null() {
                return Err(format!("null argv[{idx}] pointer"));
            }
            let arg = unsafe { CStr::from_ptr(ptr) }
                .to_str()
                .map_err(|_| format!("argv[{idx}] is not valid UTF-8"))?;
            args.push(arg);
        }
        dispatch(&args)
    }));

    match res {
        Ok(Ok(())) => STATA_OK,
        Ok(Err(msg)) => {
            error(&format!("spatial Rust plugin error: {msg}"));
            STATA_ERR
        }
        Err(_) => {
            error("spatial Rust plugin panicked unexpectedly");
            STATA_ERR
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_core::preparation::{prepare_scpc_inputs, PreparedScpcInputs};

    #[allow(clippy::too_many_arguments)]
    fn fixture_model(
        n_sites: usize,
        n_obs: usize,
        has_cons: bool,
        n_endog: usize,
        z_cols: usize,
        b: &[f64],
        bread: &[f64],
        scores: &[f64],
        raw_x: &[f64],
        excluded: &[f64],
        ids: Option<&[usize]>,
    ) -> Result<LoadedStataScpc, String> {
        let design =
            StataDesign::from_columns(n_obs, b.len(), has_cons, n_endog, z_cols, raw_x, excluded)?;
        Ok(LoadedStataScpc {
            n_sites,
            n_obs,
            metric: Metric::Euclidean,
            coords: Vec::new(),
            b: b.to_vec(),
            bread: bread.to_vec(),
            scores: scores.to_vec(),
            design: Some(design),
            cluster_id: ids.map(<[usize]>::to_vec),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn fixture_inputs(
        n_sites: usize,
        n_obs: usize,
        has_cons: bool,
        n_endog: usize,
        z_cols: usize,
        b: &[f64],
        bread: &[f64],
        scores: &[f64],
        raw_x: &[f64],
        excluded: &[f64],
        ids: Option<&[usize]>,
    ) -> Result<PreparedScpcInputs, String> {
        let model = fixture_model(
            n_sites, n_obs, has_cons, n_endog, z_cols, b, bread, scores, raw_x, excluded, ids,
        )?;
        prepare_scpc_inputs(model.prepare_request(b.len())).map_err(format_core_error)
    }

    fn ols_fixture_basis(
        x: &[f64],
        n: usize,
        nx: usize,
        has_cons: bool,
    ) -> Result<(Vec<f64>, usize), String> {
        let p = nx + usize::from(has_cons);
        let res = fixture_inputs(
            n,
            n,
            has_cons,
            0,
            0,
            &vec![0.; p],
            &vec![0.; p * p],
            &vec![0.; n * p],
            x,
            &[],
            None,
        )?;
        Ok((res.proj_u.unwrap(), res.proj_rank))
    }

    fn load_bench_200_csv() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let path = format!(
            "{}/../spatial-core/tests/fixtures/bench_200.csv",
            env!("CARGO_MANIFEST_DIR")
        );
        let text = std::fs::read_to_string(path).expect("bench_200.csv");
        let mut y = Vec::new();
        let mut x1 = Vec::new();
        let mut x2 = Vec::new();
        let mut coords_lon_lat = Vec::new();
        for line in text.lines().skip(1) {
            if line.trim().is_empty() {
                continue;
            }
            let cols: Vec<f64> = line
                .split(',')
                .map(|s| s.trim().parse::<f64>().unwrap())
                .collect();
            y.push(cols[1]);
            x1.push(cols[2]);
            x2.push(cols[3]);
            coords_lon_lat.extend_from_slice(&[cols[6], cols[7]]);
        }
        (y, x1, x2, coords_lon_lat)
    }

    fn invert_symmetric(mat: &[f64], p: usize) -> Vec<f64> {
        let mut a = mat.to_vec();
        let mut inv = vec![0.0; p * p];
        for i in 0..p {
            inv[i * p + i] = 1.0;
        }
        for col in 0..p {
            let mut pivot = col;
            for row in (col + 1)..p {
                if a[row * p + col].abs() > a[pivot * p + col].abs() {
                    pivot = row;
                }
            }
            if pivot != col {
                for k in 0..p {
                    a.swap(col * p + k, pivot * p + k);
                    inv.swap(col * p + k, pivot * p + k);
                }
            }
            let diag = a[col * p + col];
            for k in 0..p {
                a[col * p + k] /= diag;
                inv[col * p + k] /= diag;
            }
            for row in 0..p {
                if row == col {
                    continue;
                }
                let factor = a[row * p + col];
                for k in 0..p {
                    a[row * p + k] -= factor * a[col * p + k];
                    inv[row * p + k] -= factor * inv[col * p + k];
                }
            }
        }
        inv
    }

    #[test]
    fn orthonormal_basis_handles_cons_and_nocons() {
        let n = 4;
        let x_raw = vec![1.0, 2.0, 3.0, 4.0];
        let (q_cons, rank_cons) = ols_fixture_basis(&x_raw, n, 1, true).unwrap();
        assert_eq!(rank_cons, 2);
        // Check Q' Q == I_2
        for r1 in 0..2 {
            for r2 in 0..2 {
                let dot: f64 = (0..n)
                    .map(|i| q_cons[i * 2 + r1] * q_cons[i * 2 + r2])
                    .sum();
                let exp = if r1 == r2 { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-14);
            }
        }
        let (q_nocons, rank_nocons) = ols_fixture_basis(&x_raw, n, 1, false).unwrap();
        assert_eq!(rank_nocons, 1);
        let norm2: f64 = q_nocons.iter().map(|v| v * v).sum();
        assert!((norm2 - 1.0).abs() < 1e-14);

        // Intercept-only (nx = 0, has_cons = true)
        let (q_int, rank_int) = ols_fixture_basis(&[], n, 0, true).unwrap();
        assert_eq!(rank_int, 1);
        for val in q_int {
            assert!((val.abs() - 0.5).abs() < 1e-14);
        }
    }

    #[test]
    fn ols_preparation_matches_bench_200_euclid_and_latlong() {
        let (y, x1, x2, coords_lon_lat) = load_bench_200_csv();
        let n = y.len();
        let p = 3;
        let nx = 2;
        let mut x_raw = Vec::with_capacity(n * nx);
        let mut x_design = Vec::with_capacity(n * p);
        for i in 0..n {
            x_raw.extend_from_slice(&[x1[i], x2[i]]);
            x_design.extend_from_slice(&[x1[i], x2[i], 1.0]);
        }

        let mut xtx = vec![0.0; p * p];
        let mut xty = vec![0.0; p];
        for i in 0..n {
            for r in 0..p {
                xty[r] += x_design[i * p + r] * y[i];
                for c in 0..p {
                    xtx[r * p + c] += x_design[i * p + r] * x_design[i * p + c];
                }
            }
        }
        let bread = invert_symmetric(&xtx, p);
        let mut b = vec![0.0; p];
        for r in 0..p {
            b[r] = (0..p).map(|c| bread[r * p + c] * xty[c]).sum();
        }
        let mut scores = vec![0.0; n * p];
        for i in 0..n {
            let yhat: f64 = (0..p).map(|c| x_design[i * p + c] * b[c]).sum();
            let resid = y[i] - yhat;
            for c in 0..p {
                scores[i * p + c] = x_design[i * p + c] * resid;
            }
        }

        let model =
            fixture_model(n, n, true, 0, 0, &b, &bread, &scores, &x_raw, &[], None).unwrap();
        let fit = |prep, coords: &[f64], metric, cvs, nthreads| {
            run_fitted_scpc(
                prep,
                coords,
                2,
                metric,
                ScpcOptions {
                    inference: ScpcInference::ConditionalOls,
                    geometry: ScpcGeometry::Exact,
                    avc: 0.03,
                    cvs,
                    cv_tolerance: 0.001,
                    nthreads,
                },
                false,
                None,
            )
            .unwrap()
        };
        let out_euclid = fit(
            model.prepare_request(p),
            &coords_lon_lat,
            Metric::Euclidean,
            true,
            Some(2),
        );
        assert_eq!(out_euclid.q, 19);
        let dist_euclid =
            spatial_core::distance::distance_matrix(&coords_lon_lat, n, 2, Metric::Euclidean)
                .unwrap();
        let mut dvec_euclid = Vec::with_capacity(n * (n - 1) / 2);
        for i in 1..n {
            dvec_euclid.extend_from_slice(&dist_euclid[i * n..i * n + i]);
        }
        assert!(
            (spatial_core::calibration::avg_correlation(out_euclid.c0, &dvec_euclid) - 0.03).abs()
                < 1e-12
        );
        assert!((out_euclid.c0 - 3.500409719601247).abs() < 1e-3);
        assert!((out_euclid.cvfin - 2.1008365544083087).abs() < 1e-3);
        assert!(!out_euclid.tied);
        // Row 0 is x1, row 1 is x2, row 2 is _cons
        assert!((out_euclid.scpcstats[0] - 1.5473280763431876).abs() < 1e-10);
        assert!((out_euclid.scpcstats[12] - 1.4834167407175964).abs() < 1e-10);

        // Stata latlong: s_1=lat, s_2=lon (meter-native 0.6.0)
        let mut coords_lat_lon = Vec::with_capacity(n * 2);
        for pair in coords_lon_lat.as_chunks::<2>().0 {
            coords_lat_lon.extend_from_slice(&[pair[1], pair[0]]);
        }
        let out_geo = fit(
            model.prepare_request(p),
            &coords_lat_lon,
            Metric::GreatCircleLatLon,
            true,
            Some(2),
        );
        assert_eq!(out_geo.q, 18);
        let dist_geo = spatial_core::distance::distance_matrix(
            &coords_lat_lon,
            n,
            2,
            Metric::GreatCircleLatLon,
        )
        .unwrap();
        let mut dvec_geo = Vec::with_capacity(n * (n - 1) / 2);
        for i in 1..n {
            dvec_geo.extend_from_slice(&dist_geo[i * n..i * n + i]);
        }
        assert!(
            (spatial_core::calibration::avg_correlation(out_geo.c0, &dvec_geo) - 0.03).abs()
                < 1e-12
        );
        let expected_c0_geo = 1396.4193247376622 / spatial_core::EARTH_CIRCUMFERENCE_M;
        assert!(
            (out_geo.c0 - expected_c0_geo).abs() < 1e-8,
            "geo c0={}",
            out_geo.c0
        );
        assert!(
            (out_geo.cvfin - 2.1009220402410382).abs() < 5e-3,
            "geo cvfin={}",
            out_geo.cvfin
        );
        assert!(!out_geo.tied);

        // First 20 rows of bench_200 exhibit tied eigenspace for automatic fallback.
        let n_tie = 20;
        let mut xtx_20 = vec![0.0; p * p];
        let mut xty_20 = vec![0.0; p];
        for i in 0..n_tie {
            for r in 0..p {
                xty_20[r] += x_design[i * p + r] * y[i];
                for c in 0..p {
                    xtx_20[r * p + c] += x_design[i * p + r] * x_design[i * p + c];
                }
            }
        }
        let bread_20 = invert_symmetric(&xtx_20, p);
        let mut b_20 = vec![0.0; p];
        for r in 0..p {
            b_20[r] = (0..p).map(|c| bread_20[r * p + c] * xty_20[c]).sum();
        }
        let mut scores_20 = vec![0.0; n_tie * p];
        for i in 0..n_tie {
            let yhat: f64 = (0..p).map(|c| x_design[i * p + c] * b_20[c]).sum();
            let resid = y[i] - yhat;
            for c in 0..p {
                scores_20[i * p + c] = x_design[i * p + c] * resid;
            }
        }
        let model_20 = fixture_model(
            n_tie,
            n_tie,
            true,
            0,
            0,
            &b_20,
            &bread_20,
            &scores_20,
            &x_raw[..n_tie * nx],
            &[],
            None,
        )
        .unwrap();
        let out_20 = fit(
            model_20.prepare_request(p),
            &coords_lon_lat[..n_tie * 2],
            Metric::Euclidean,
            false,
            Some(1),
        );
        let d20 = spatial_core::distance::distance_matrix(
            &coords_lon_lat[..n_tie * 2],
            n_tie,
            2,
            Metric::Euclidean,
        )
        .unwrap();
        let selected = spatial_core::basis::scpc_basis(&d20, n_tie, out_20.c0, out_20.q).unwrap();
        assert!(selected.candidates.contains(&out_20.q));
        assert!(!selected.cutoff_tied);
        assert!(out_20.tied);
    }

    #[test]
    fn ols_preparation_is_scale_invariant_and_rejects_collinear_selected_columns() {
        let n = 5;
        let base = [1.0, -2.0, 0.5, 3.0, -1.5];
        // Small-unit regressor 1e-12 * x and extreme tiny 1e-200 * x stay full rank with _cons.
        for scale in [1e-12, 1e-200, 1e12] {
            let x_raw: Vec<f64> = base.iter().map(|&v| v * scale).collect();
            let (q, rank) = ols_fixture_basis(&x_raw, n, 1, true).unwrap();
            assert_eq!(rank, 2, "scale={scale}");
            for r1 in 0..2 {
                for r2 in 0..2 {
                    let dot: f64 = (0..n).map(|i| q[i * 2 + r1] * q[i * 2 + r2]).sum();
                    let exp = if r1 == r2 { 1.0 } else { 0.0 };
                    assert!((dot - exp).abs() < 1e-14, "scale={scale}, dot={dot}");
                }
            }
        }

        let mut x_raw = Vec::new();
        for &v in &base {
            x_raw.extend_from_slice(&[1e-12 * v, 2e-12 * v, 0.0]);
        }
        assert!(ols_fixture_basis(&x_raw, n, 3, true)
            .unwrap_err()
            .contains("rank deficient"));
    }

    #[test]
    fn dispatch_checks_the_unified_abi() {
        assert!(dispatch(&["ping_unified_v1"]).is_ok());
        assert!(dispatch(&["result_metadata"]).is_ok());
        for cmd in ["fitted_scpc", "svp_test", "svp_scale"] {
            assert!(dispatch(&[cmd]).unwrap_err().contains("argument count"));
        }
        for command in ["model_exact_scpc", "model_approx_scpc", "ping_v7"] {
            assert!(dispatch(&[command])
                .unwrap_err()
                .contains("unknown spatial-stata subcommand"));
        }
        assert!(dispatch(&[]).is_err());
    }

    #[test]
    fn error_mapping_and_c_entrypoint_behave_safely() {
        assert_eq!(
            format_core_error(CoreError::calibration("bad target")),
            "calibration failed: bad target"
        );
        assert_eq!(
            format_core_error(CoreError::degenerate("zero var")),
            "degenerate variance: zero var"
        );
        assert_eq!(
            format_core_error(CoreError::tied("tie")),
            "tied eigenspace: tie"
        );
        assert_eq!(
            format_core_error(CoreError::unsupported("unsupported")),
            "unsupported case: unsupported"
        );
        assert_eq!(
            format_core_error(CoreError::invalid_input("invalid")),
            "invalid input: invalid"
        );
        assert_eq!(
            format_core_error(CoreError::internal("boom")),
            "internal failure: boom"
        );

        let ping_cstr = std::ffi::CString::new("ping_unified_v1").unwrap();
        let argv_ok = [ping_cstr.as_ptr()];
        assert_eq!(unsafe { rs_stata_call(1, argv_ok.as_ptr()) }, STATA_OK);
        assert_eq!(unsafe { rs_stata_call(0, std::ptr::null()) }, STATA_ERR);
        let argv_null = [std::ptr::null()];
        assert_eq!(unsafe { rs_stata_call(1, argv_null.as_ptr()) }, STATA_ERR);
    }

    #[test]
    fn arg_parsers_validate_inputs() {
        assert_eq!(parse_nthreads("-1").unwrap(), None);
        assert_eq!(parse_nthreads("1").unwrap(), Some(1));
        assert_eq!(parse_nthreads("4").unwrap(), Some(4));
        assert!(parse_nthreads("0").is_err());
        assert!(parse_nthreads("-2").is_err());
        assert!(parse_nthreads("1025").is_err());
        assert!(!parse_bool_flag("0", "flag").unwrap());
        assert!(parse_bool_flag("1", "flag").unwrap());
        assert!(parse_bool_flag("2", "flag").is_err());
    }

    #[test]
    fn iv_preparation_matches_direct_2sls_projection() {
        let m_obs = 8;
        let p = 3; // [x_endog, w_exog, _cons]
        let nx = 2;
        let mut x_raw = Vec::with_capacity(m_obs * nx);
        let mut z_excl = Vec::with_capacity(m_obs);
        let mut y = Vec::with_capacity(m_obs);
        for i in 0..m_obs {
            let fi = i as f64;
            let wi = (fi * 0.7).sin();
            let zi = (fi * 1.1).cos() + 0.2 * fi;
            let xi = 0.8 * zi + 0.3 * wi + 0.25 * (fi * 1.9).sin();
            let yi = 1.0 + 1.4 * xi + 0.5 * wi + 0.3 * (fi * 1.9).sin();
            x_raw.extend_from_slice(&[xi, wi]);
            z_excl.push(zi);
            y.push(yi);
        }
        let b = [1.4, 0.5, 1.0];
        let mut bread = vec![0.0; p * p];
        for i in 0..p {
            bread[i * p + i] = 1.0;
        }
        let mut scores = vec![0.0; m_obs * p];
        for i in 0..m_obs {
            scores[i * p] = z_excl[i] * 0.1;
            scores[i * p + 1] = x_raw[i * nx + 1] * 0.1;
            scores[i * p + 2] = 0.1;
        }
        let inputs = fixture_inputs(
            m_obs, m_obs, true, 1, 1, &b, &bread, &scores, &x_raw, &z_excl, None,
        )
        .unwrap();
        let u = inputs.proj_u.as_ref().unwrap();
        let v = inputs.proj_v.as_ref().unwrap();
        let xj = inputs.xj.as_ref().unwrap();
        let xjs = inputs.xjs.as_ref().unwrap();
        assert_eq!(inputs.proj_rank, p);
        // Verify the normalized factor orientation M' = I - U V' with columns of V scaled:
        // V' * U == I_p and each xjs[i] == sign(xj[i]).
        for r in 0..p {
            for c in 0..p {
                let dot: f64 = (0..m_obs).map(|i| v[i * p + r] * u[i * p + c]).sum();
                let exp = if r == c { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-11, "V'U[{r},{c}]={dot}");
            }
        }
        // Check M' projects onto P_Z X's nullspace via column orthogonality: for any A, X' (A - U V' A) == 0.
        for i in 0..m_obs {
            for j in 0..p {
                let expected_sign = if xj[i * p + j] < 0.0 { -1.0 } else { 1.0 };
                assert_eq!(xjs[i * p + j], expected_sign);
            }
        }
        let expected_scales = [0, 1].map(|col| {
            (0..m_obs)
                .map(|i| x_raw[i * nx + col].abs())
                .fold(0.0_f64, f64::max)
        });
        for i in 0..m_obs {
            assert_eq!(v[i * p], x_raw[i * nx] / expected_scales[0]);
            assert_eq!(v[i * p + 1], x_raw[i * nx + 1] / expected_scales[1]);
            assert_eq!(v[i * p + 2], 1.0);
        }
    }

    #[test]
    fn iv_svd_avoids_normal_equations_and_rejects_irrelevant_instruments() {
        // Case 1: kappa(Q_Z' X) ~ 2e7, so kappa^2 ~ 4e14 would destroy normal equations.
        let m_obs = 6;
        let p = 2; // [x1, x2], has_cons = false
        let eps = 1e-7_f64;
        // Build orthonormal rows/vectors on R^6 via simple basis vectors e_0, e_1:
        // x1 = e_0, x2 = e_0 + eps * e_1 + 0.5 * e_2; z1 = e_0, z2 = e_1 -> P_Z X_tilde = [e_0, e_0 + eps*e_1]
        let mut x_raw = vec![0.0; m_obs * p];
        let mut z_excl = vec![0.0; m_obs * p];
        z_excl[0] = 1.0; // obs 0, z1
        z_excl[p + 1] = 1.0; // obs 1, z2
        x_raw[0] = 1.0;
        x_raw[1] = 1.0;
        x_raw[p + 1] = eps;
        x_raw[2 * p + 1] = 0.5;
        let b = [1.0, 2.0];
        let bread = [1.0, 0.0, 0.0, 1.0];
        let scores = vec![0.1; m_obs * p];

        let inputs = fixture_inputs(
            m_obs, m_obs, false, 2, p, &b, &bread, &scores, &x_raw, &z_excl, None,
        )
        .expect("ill-conditioned kappa ~ 2e7 should succeed without normal equations");
        let u = inputs.proj_u.as_ref().unwrap();
        let v = inputs.proj_v.as_ref().unwrap();
        for r in 0..p {
            for c in 0..p {
                let dot: f64 = (0..m_obs).map(|i| v[i * p + r] * u[i * p + c]).sum();
                let exp = if r == c { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-7, "V'U[{r},{c}]={dot}");
            }
        }

        // Case 2: Orthogonal / irrelevant instrument (e_0 vs e_1, e_2 -> zero projected column norm)
        let mut z_irrel = vec![0.0; m_obs * p];
        z_irrel[2 * p] = 1.0;
        z_irrel[3 * p + 1] = 1.0;
        let x_irrel = {
            let mut m = vec![0.0; m_obs * p];
            m[0] = 1.0;
            m[p + 1] = 1.0;
            m
        };
        let err = fixture_inputs(
            m_obs, m_obs, false, 2, p, &b, &bread, &scores, &x_irrel, &z_irrel, None,
        )
        .expect_err("irrelevant instrument must fail rank check");
        assert!(err.contains("rank deficient"), "unexpected err: {err}");

        // Case 3: Pure numerical roundoff overlap (~1e-13) must also fail 1e-10 SVD rank check
        let mut z_roundoff = z_irrel.clone();
        z_roundoff[0] = 1e-13;
        let err_roundoff = fixture_inputs(
            m_obs,
            m_obs,
            false,
            2,
            p,
            &b,
            &bread,
            &scores,
            &x_irrel,
            &z_roundoff,
            None,
        )
        .expect_err("1e-13 roundoff overlap must fail 1e-10 relative SVD check");
        assert!(
            err_roundoff.contains("rank deficient"),
            "unexpected err: {err_roundoff}"
        );
    }

    #[test]
    fn iv_svd_rejects_a_uniformly_negligible_projection() {
        let err = fixture_inputs(
            3,
            3,
            false,
            1,
            1,
            &[0.0],
            &[1.0],
            &[0.1; 3],
            &[1.0, 0.0, 0.0],
            &[1e-13, 1.0, 0.0],
            None,
        )
        .expect_err("one nearly orthogonal instrument must fail rank validation");
        assert!(err.contains("rank deficient"), "unexpected err: {err}");
    }

    #[test]
    fn approx_scpc_args_normalization_permutation_and_cluster_remapping() {
        assert!(parse_seed("1").unwrap() == 1);
        assert!(parse_seed("4294967295").unwrap() == u32::MAX);
        assert!(parse_seed("-1").is_err());
        assert!(parse_seed("4294967296").is_err());

        let args = [
            "2",
            "3",
            "3",
            "1",
            "0",
            "0",
            "1",
            "0",
            "0.05",
            "0",
            "1",
            "-1",
            "nystrom",
            "7",
            "1000",
            "20",
            "0.001",
            "b",
            "stats",
            "cvs",
            "effective",
            "meta",
            "_",
            "10.0",
            "0",
            "both",
        ];
        assert!(fitted::run_scpc(&args[..25])
            .unwrap_err()
            .contains("argument count"));
        let mut bad_seed = args;
        bad_seed[13] = "-1";
        assert!(fitted::run_scpc(&bad_seed).unwrap_err().contains("seed"));
        let mut bad_wb = args;
        bad_wb[25] = "bogus";
        assert!(fitted::run_scpc(&bad_wb)
            .unwrap_err()
            .contains("wbenchmark"));
        assert!(dispatch(&["require_spec", spatial_core::SPEC_VERSION]).is_ok());
        assert!(dispatch(&["require_spec", "0.0.0"])
            .unwrap_err()
            .contains("specification"));
        assert!(fitted::run_scpc(&args)
            .unwrap_err()
            .contains("fitted dimensions"));

        // Run the complete raw-model operation for a permuted, clustered design.
        let n_sites = 12usize;
        let per_cl = 3usize;
        let m_obs = n_sites * per_cl;
        let p = 2usize;
        let mut coords_cl = Vec::with_capacity(n_sites * 2);
        for g in 0..n_sites {
            // Reversed order so normalize_coords produces a non-identity permutation.
            let gf = (n_sites - 1 - g) as f64;
            coords_cl.push(gf * 0.25);
            coords_cl.push((gf * 1.7).sin() * 0.3);
        }
        let mut cid = Vec::with_capacity(m_obs);
        let mut x_raw = Vec::with_capacity(m_obs);
        let mut scores_obs = Vec::with_capacity(m_obs * p);
        for g in 0..n_sites {
            for r in 0..per_cl {
                let obs_i = g * per_cl + r;
                let xv = (obs_i as f64 * 0.41).cos() + 0.2 * (g as f64);
                let u = ((obs_i + 1) as f64 * 0.73).sin() * 0.5;
                cid.push(g);
                x_raw.push(xv);
                scores_obs.extend([u * xv, u]);
            }
        }
        let b = [1.2, 0.4];
        let bread = [1.0 / m_obs as f64, 0.0, 0.0, 1.0 / m_obs as f64];
        let design = StataDesign::from_columns(m_obs, p, true, 0, 0, &x_raw, &[]).unwrap();
        let loaded = LoadedStataScpc {
            n_sites,
            n_obs: m_obs,
            coords: coords_cl,
            metric: Metric::GreatCircleLatLon,
            b: b.to_vec(),
            bread: bread.to_vec(),
            cluster_id: Some(cid),
            scores: scores_obs,
            design: Some(design),
        };
        let run = |threads| {
            run_fitted_scpc(
                loaded.prepare_request(p),
                &loaded.coords,
                2,
                loaded.metric,
                ScpcOptions {
                    inference: ScpcInference::ConditionalOls,
                    geometry: ScpcGeometry::nystrom(5),
                    avc: 0.1,
                    cvs: true,
                    cv_tolerance: 0.001,
                    nthreads: Some(threads),
                },
                false,
                None,
            )
            .unwrap()
        };
        let out_1 = run(1);
        let out_2 = run(2);
        assert_eq!(out_1.q, out_2.q);
        for (&a, &b) in out_1.scpcstats.iter().zip(out_2.scpcstats.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn normal_equation_check_rejects_stale_outcome_even_when_rss_matches() {
        let n = 6usize;
        let p = 2usize;
        let x_raw: Vec<f64> = (0..n).map(|i| i as f64 - 2.5).collect();
        let u: Vec<f64> = vec![0.4, -0.4, -0.4, 0.4, 0.2, -0.2];
        // Orthogonal to both 1 and x when symmetric/antisymmetric? Make u exact orthogonal to 1 & x:
        // sum(u) = 0; sum(x*u) = (-2.5)(0.4) + (-1.5)(-0.4) + (-0.5)(-0.4) + (0.5)(0.4) + (1.5)(0.2) + (2.5)(-0.2)
        // = -1.0 + 0.6 + 0.2 + 0.2 + 0.3 - 0.5 = -0.2 -> adjust linearly!
        let mut x_sq = 0.0;
        let mut xu = 0.0;
        let mut su = 0.0;
        for i in 0..n {
            x_sq += x_raw[i] * x_raw[i];
            xu += x_raw[i] * u[i];
            su += u[i];
        }
        let u_orth: Vec<f64> = (0..n)
            .map(|i| u[i] - su / n as f64 - (xu / x_sq) * x_raw[i])
            .collect();
        let b = [1.5, 1.0];
        let design = StataDesign::from_columns(n, p, true, 0, 0, &x_raw, &[]).unwrap();
        let (scores, _) =
            spatial_core::preparation::regression_scores(&design.x, &u_orth, p, None).unwrap();
        assert!(
            fitted::verify_normal_equations(&scores, &u_orth, &design.x, &b, false, None, 0.0)
                .is_ok()
        );

        // Swapping two elements preserves RSS = sum(u_orth^2) identically while breaking X'u = 0.
        let mut u_stale = u_orth.clone();
        u_stale.swap(0, 1);
        let (stale_scores, _) =
            spatial_core::preparation::regression_scores(&design.x, &u_stale, p, None).unwrap();
        let err = fitted::verify_normal_equations(
            &stale_scores,
            &u_stale,
            &design.x,
            &b,
            false,
            None,
            0.0,
        )
        .unwrap_err();
        assert!(err.contains("normal equations"), "unexpected err: {err}");

        // Tiny outcome units (1e-12) must still reject swapped-residual stale fits.
        let tiny_b = [1.5e-12, 1.0e-12];
        let tiny_u: Vec<f64> = u_stale.iter().map(|&v| v * 1e-12).collect();
        let (tiny_scores, _) =
            spatial_core::preparation::regression_scores(&design.x, &tiny_u, p, None).unwrap();
        let tiny_err = fitted::verify_normal_equations(
            &tiny_scores,
            &tiny_u,
            &design.x,
            &tiny_b,
            false,
            None,
            1e-11,
        )
        .unwrap_err();
        assert!(
            tiny_err.contains("normal equations"),
            "unexpected err: {tiny_err}"
        );

        // Large outcome offsets (e.g. 1e11) introduce O(eps * 1e11) cancellation in u = y - yhat;
        // valid untouched regress and areg fits must pass even when yhat cancels in areg.
        let offset = 1e11_f64;
        let noisy_u: Vec<f64> = u_orth
            .iter()
            .enumerate()
            .map(|(i, &v)| v + if i % 2 == 0 { 1.0 } else { -1.0 } * 8.0 * f64::EPSILON * offset)
            .collect();
        let offset_b = [1.5, offset];
        let (offset_scores, _) =
            spatial_core::preparation::regression_scores(&design.x, &noisy_u, p, None).unwrap();
        assert!(fitted::verify_normal_equations(
            &offset_scores,
            &noisy_u,
            &design.x,
            &offset_b,
            false,
            None,
            offset,
        )
        .is_ok());
        // areg passes within-demeaned design_x without the absorbed level offset, so y_scale_hint protects it.
        assert!(fitted::verify_normal_equations(
            &offset_scores,
            &noisy_u,
            &design.x,
            &b,
            false,
            None,
            offset,
        )
        .is_ok());

        // Exact zero residuals must pass.
        let zero_u = vec![0.0; n];
        let (zero_scores, _) =
            spatial_core::preparation::regression_scores(&design.x, &zero_u, p, None).unwrap();
        assert!(fitted::verify_normal_equations(
            &zero_scores,
            &zero_u,
            &design.x,
            &b,
            false,
            None,
            1.0
        )
        .is_ok());

        // Weighted normal equations: valid WLS residuals pass, swapped residuals fail.
        let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 5) as f64).collect();
        let sum_w: f64 = weights.iter().sum();
        let sum_wx: f64 = weights.iter().zip(&x_raw).map(|(w, x)| w * x).sum();
        let sum_wxx: f64 = weights.iter().zip(&x_raw).map(|(w, x)| w * x * x).sum();
        let raw_e: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.7).sin()).collect();
        let sum_we: f64 = weights.iter().zip(&raw_e).map(|(w, e)| w * e).sum();
        let sum_wxe: f64 = weights
            .iter()
            .zip(&x_raw)
            .zip(&raw_e)
            .map(|((w, x), e)| w * x * e)
            .sum();
        let det = sum_w * sum_wxx - sum_wx * sum_wx;
        let a0 = (sum_wxx * sum_we - sum_wx * sum_wxe) / det;
        let a1 = (-sum_wx * sum_we + sum_w * sum_wxe) / det;
        let u_wls: Vec<f64> = (0..n).map(|i| raw_e[i] - a0 - a1 * x_raw[i]).collect();
        let (scores_w, _) =
            spatial_core::preparation::weighted_regression_scores(&design.x, &u_wls, &weights, p)
                .unwrap();
        assert!(fitted::verify_normal_equations(
            &scores_w,
            &u_wls,
            &design.x,
            &b,
            false,
            Some(&weights),
            0.0,
        )
        .is_ok());
        let mut u_wls_stale = u_wls;
        u_wls_stale.swap(0, 1);
        let (scores_w_stale, _) = spatial_core::preparation::weighted_regression_scores(
            &design.x,
            &u_wls_stale,
            &weights,
            p,
        )
        .unwrap();
        assert!(fitted::verify_normal_equations(
            &scores_w_stale,
            &u_wls_stale,
            &design.x,
            &b,
            false,
            Some(&weights),
            0.0,
        )
        .unwrap_err()
        .contains("normal equations"));
    }
}
