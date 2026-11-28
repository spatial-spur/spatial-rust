//! Stata SPI v3 handlers for SPUR diagnostics, half-life CI, spatial transforms, and pipeline.

use crate::stata_spi::{
    active_obs, plugin_var_count, read_f64_bin_file, read_var_matrix, save_macro, save_scalar,
    save_scalar_or_missing, write_matrix, write_matrix_with_infinity, write_var_matrix,
};
use crate::{format_core_error, parse_bool_flag, parse_nthreads, parse_seed, parse_usize};
use spatial_core::{
    run_spur_halflife_point_in_units, run_spur_halflife_v06, run_spur_i0_resid_v06,
    run_spur_i0_v06, run_spur_i1_resid_v06, run_spur_i1_v06, run_spur_pipeline_v06,
    run_spur_transform_detailed, HalfLifeDraws, Metric, SpurDraws, SpurHalfLifePointRequest,
    SpurHalfLifeV06Request, SpurPipelineV06Request, SpurTransformKind, SpurTransformRequest,
    SpurV06Request,
};
use std::collections::HashMap;

const HALF_LIFE_COMPONENT_ROWS: usize = 65;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpurTestFlavor {
    I0,
    I1,
    I0Resid,
    I1Resid,
}

impl SpurTestFlavor {
    fn is_residual(self) -> bool {
        matches!(self, Self::I0Resid | Self::I1Resid)
    }

    fn label(self) -> &'static str {
        match self {
            Self::I0 => "spur_i0",
            Self::I1 => "spur_i1",
            Self::I0Resid => "spur_i0_resid",
            Self::I1Resid => "spur_i1_resid",
        }
    }
}

fn parse_spur_metric(d: usize, latlong: bool) -> Result<Metric, String> {
    if d == 0 {
        return Err("coordinate dimension d must be at least 1".to_string());
    }
    if latlong {
        if d != 2 {
            return Err(format!("latlong requires d=2 coordinates, got d={d}"));
        }
        Ok(Metric::GreatCircleLatLon)
    } else {
        Ok(Metric::Euclidean)
    }
}

fn require_non_empty(val: &str, name: &str, context: &str) -> Result<(), String> {
    if val.is_empty() {
        return Err(format!("{name} passed to {context} must be non-empty"));
    }
    Ok(())
}

fn read_emat_checked(path: &str, q: usize, nrep: usize) -> Result<Vec<f64>, String> {
    let expected = q
        .checked_mul(nrep)
        .ok_or_else(|| "q * nrep size overflow".to_string())?;
    if expected == 0 {
        return Err("q and nrep must be at least 1".to_string());
    }
    read_f64_bin_file(path, expected, "emat")
}

enum StataSpurDraws {
    Seeded {
        seed: u32,
        b_inf: usize,
        b_tune: usize,
    },
    Combined {
        emat: Vec<f64>,
        nrep: usize,
    },
    Separate {
        inf: Vec<f64>,
        b_inf: usize,
        tune: Vec<f64>,
        b_tune: usize,
    },
}

impl StataSpurDraws {
    fn as_core(&self) -> SpurDraws<'_> {
        match self {
            Self::Seeded {
                seed,
                b_inf,
                b_tune,
            } => SpurDraws::Seeded {
                seed: *seed,
                b_inf: *b_inf,
                b_tune: *b_tune,
            },
            Self::Combined { emat, nrep } => SpurDraws::SuppliedCombined { emat, nrep: *nrep },
            Self::Separate {
                inf,
                b_inf,
                tune,
                b_tune,
            } => SpurDraws::SuppliedSeparate {
                emat_inf: inf,
                b_inf: *b_inf,
                emat_tune: tune,
                b_tune: *b_tune,
            },
        }
    }
}

fn resolve_stata_spur_draws(
    q: usize,
    nrep: usize,
    nrep_tune_raw: isize,
    seed_str: &str,
    emat_path: &str,
    tune_path: &str,
) -> Result<StataSpurDraws, String> {
    let b_tune = if nrep_tune_raw == -1 {
        nrep
    } else if nrep_tune_raw >= 19 {
        nrep_tune_raw as usize
    } else {
        return Err(format!("nrep_tune must be -1 or >= 19, got {nrep_tune_raw}"));
    };
    if emat_path == "_" {
        if tune_path != "_" {
            return Err("tunefile() requires drawfile() for supplied draws".to_string());
        }
        let seed = parse_seed(seed_str)?;
        Ok(StataSpurDraws::Seeded {
            seed,
            b_inf: nrep,
            b_tune,
        })
    } else if tune_path == "_" {
        let emat = read_emat_checked(emat_path, q.checked_mul(2).ok_or("q overflow")?, nrep)?;
        Ok(StataSpurDraws::Combined { emat, nrep })
    } else {
        let inf = read_emat_checked(emat_path, q, nrep)?;
        let tune = read_emat_checked(tune_path, q, b_tune)?;
        Ok(StataSpurDraws::Separate {
            inf,
            b_inf: nrep,
            tune,
            b_tune,
        })
    }
}

enum StataHlDraws {
    Seeded { seed: u32, b: usize },
    Supplied { emat: Vec<f64>, b: usize },
}

impl StataHlDraws {
    fn as_core(&self) -> HalfLifeDraws<'_> {
        match self {
            Self::Seeded { seed, b } => HalfLifeDraws::Seeded {
                seed: *seed,
                b: *b,
            },
            Self::Supplied { emat, b } => HalfLifeDraws::Supplied { emat, b: *b },
        }
    }
}

fn resolve_stata_hl_draws(
    q: usize,
    nrep: usize,
    seed_str: &str,
    emat_path: &str,
) -> Result<StataHlDraws, String> {
    if emat_path == "_" {
        Ok(StataHlDraws::Seeded {
            seed: parse_seed(seed_str)?,
            b: nrep,
        })
    } else {
        Ok(StataHlDraws::Supplied {
            emat: read_emat_checked(emat_path, q, nrep)?,
            b: nrep,
        })
    }
}

/// Prepend an intercept column of `1.0` when `include_intercept` is true, matching Stata `[1, X_raw]`.
fn build_x_in(
    x_raw: &[f64],
    n: usize,
    k_x_raw: usize,
    include_intercept: bool,
) -> Result<(Vec<f64>, usize), String> {
    let k_x = k_x_raw + usize::from(include_intercept);
    if k_x == 0 {
        return Err("residual SPUR test requires at least one regressor or intercept".to_string());
    }
    let expected_raw = n
        .checked_mul(k_x_raw)
        .ok_or_else(|| "x_raw size overflow".to_string())?;
    if x_raw.len() != expected_raw {
        return Err(format!(
            "x_raw length {} does not match {n}x{k_x_raw}",
            x_raw.len()
        ));
    }
    let out_len = n
        .checked_mul(k_x)
        .ok_or_else(|| "X_in size overflow".to_string())?;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..n {
        if include_intercept {
            out.push(1.0);
        }
        if k_x_raw > 0 {
            out.extend_from_slice(&x_raw[i * k_x_raw..(i + 1) * k_x_raw]);
        }
    }
    Ok((out, k_x))
}

/// Map arbitrary finite cluster values (including gapped group IDs from `egen = group()` with `if`)
/// into contiguous 0-based cluster indices `0..n_clusters`.
fn normalize_cluster_ids(raw: &[f64]) -> Result<Vec<usize>, String> {
    let mut map: HashMap<u64, usize> = HashMap::new();
    let mut ids = Vec::with_capacity(raw.len());
    for &val in raw {
        if !val.is_finite() {
            return Err("missing or non-finite cluster value".to_string());
        }
        let key = if val == 0.0 {
            0.0_f64.to_bits()
        } else {
            val.to_bits()
        };
        let next_id = map.len();
        let id = *map.entry(key).or_insert(next_id);
        ids.push(id);
    }
    Ok(ids)
}

struct SpurTestSummary {
    lr: f64,
    pvalue: f64,
    cvalue: Vec<f64>,
    ha_param: f64,
    info: [f64; 8],
    cal_status: &'static str,
    tune_status: &'static str,
}

fn diagnostic_info(
    tied: bool,
    all: bool,
    best: Option<f64>,
    adv: u32,
    exc: usize,
    r01: bool,
    r05: bool,
    r10: bool,
) -> [f64; 8] {
    [
        f64::from(tied),
        f64::from(all),
        best.unwrap_or(f64::INFINITY),
        f64::from(adv),
        exc as f64,
        f64::from(r01),
        f64::from(r05),
        f64::from(r10),
    ]
}

fn summarize_i0(out: spatial_core::SpurI0Output) -> SpurTestSummary {
    SpurTestSummary {
        lr: out.lr[0],
        pvalue: out.pvalue[0],
        cvalue: out.cvalue,
        ha_param: out.ha_param,
        info: diagnostic_info(
            out.tied,
            out.all_directions,
            out.best_tuning_power,
            out.advisory_flags.0,
            out.max_exceedance_count[0],
            out.reject_01[0],
            out.reject_05[0],
            out.reject_10[0],
        ),
        cal_status: out.calibration_status.as_str(),
        tune_status: out.tuning_status.as_str(),
    }
}

fn summarize_i1(out: spatial_core::SpurI1Output) -> SpurTestSummary {
    SpurTestSummary {
        lr: out.lr[0],
        pvalue: out.pvalue[0],
        cvalue: out.cvalue,
        ha_param: out.ha_param,
        info: diagnostic_info(
            out.tied,
            out.all_directions,
            out.best_tuning_power,
            out.advisory_flags.0,
            out.exceedance_count[0],
            out.reject_01[0],
            out.reject_05[0],
            out.reject_10[0],
        ),
        cal_status: out.calibration_status.as_str(),
        tune_status: out.tuning_status.as_str(),
    }
}

pub(crate) fn handle_spur_test(args: &[&str], flavor: SpurTestFlavor) -> Result<(), String> {
    let ctx = flavor.label();
    if args.len() != 16 {
        return Err(format!(
            "{ctx} expects 16 arguments after subcommand, got {}",
            args.len()
        ));
    }

    let d = parse_usize(args[0], "d")?;
    let k_x_raw = parse_usize(args[1], "k_x_raw")?;
    let include_intercept = parse_bool_flag(args[2], "include_intercept")?;
    let latlong = parse_bool_flag(args[3], "latlong")?;
    let q = parse_usize(args[4], "q")?;
    let nrep = parse_usize(args[5], "nrep")?;
    let nrep_tune_raw = args[6]
        .parse::<isize>()
        .map_err(|_| format!("invalid nrep_tune argument '{}'", args[6]))?;
    let seed_str = args[7];
    let nthreads = parse_nthreads(args[8])?;
    let emat_path = args[9];
    let tune_path = args[10];
    let cv_mat_name = args[11];
    let stat_scal_name = args[12];
    let p_scal_name = args[13];
    let ha_scal_name = args[14];
    let info_mat_name = args[15];

    let metric = parse_spur_metric(d, latlong)?;
    if q == 0 || nrep == 0 {
        return Err(format!("invalid simulation dimensions: q={q}, nrep={nrep}"));
    }
    if !flavor.is_residual() && (k_x_raw != 0 || include_intercept) {
        return Err(format!("{ctx} requires k_x_raw=0 and include_intercept=0"));
    }
    if flavor.is_residual() && k_x_raw + usize::from(include_intercept) == 0 {
        return Err(format!(
            "{ctx} requires at least one regressor or intercept"
        ));
    }
    require_non_empty(emat_path, "emat_path", ctx)?;
    require_non_empty(tune_path, "tune_path", ctx)?;
    require_non_empty(cv_mat_name, "cv_mat_name", ctx)?;
    require_non_empty(stat_scal_name, "stat_scal_name", ctx)?;
    require_non_empty(p_scal_name, "p_scal_name", ctx)?;
    require_non_empty(ha_scal_name, "ha_scal_name", ctx)?;
    require_non_empty(info_mat_name, "info_mat_name", ctx)?;

    let expected_vars = d + 1 + k_x_raw;
    let actual_vars = plugin_var_count();
    if actual_vars != expected_vars {
        return Err(format!(
            "{ctx} expected {expected_vars} variables in plugin varlist, got {actual_vars}"
        ));
    }

    let obs = active_obs();
    let n = obs.len();
    if n < 3 {
        return Err(format!("too few active observations ({n}) for {ctx}"));
    }

    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let y = read_var_matrix(&obs, 1 + d, 1, "response (y)")?;
    let x_raw = if k_x_raw > 0 {
        read_var_matrix(&obs, 2 + d, k_x_raw, "regressors (X)")?
    } else {
        Vec::new()
    };
    let (x_in_buf, k_x) = if flavor.is_residual() {
        let (buf, kx) = build_x_in(&x_raw, n, k_x_raw, include_intercept)?;
        (Some(buf), kx)
    } else {
        (None, 0)
    };
    let draws = resolve_stata_spur_draws(q, nrep, nrep_tune_raw, seed_str, emat_path, tune_path)?;

    let req = SpurV06Request {
        coords: &coords,
        n,
        d,
        metric,
        y: &y,
        n_y: 1,
        x_in: x_in_buf.as_deref(),
        k_x,
        draws: draws.as_core(),
        q,
        nthreads,
    };

    let summary = match flavor {
        SpurTestFlavor::I0 => summarize_i0(run_spur_i0_v06(&req).map_err(format_core_error)?),
        SpurTestFlavor::I1 => summarize_i1(run_spur_i1_v06(&req).map_err(format_core_error)?),
        SpurTestFlavor::I0Resid => {
            summarize_i0(run_spur_i0_resid_v06(&req).map_err(format_core_error)?)
        }
        SpurTestFlavor::I1Resid => {
            summarize_i1(run_spur_i1_resid_v06(&req).map_err(format_core_error)?)
        }
    };

    write_matrix_with_infinity(info_mat_name, 1, 8, &summary.info)?;
    write_matrix_with_infinity(cv_mat_name, 3, 1, &summary.cvalue)?;
    save_scalar(stat_scal_name, summary.lr)?;
    save_scalar(p_scal_name, summary.pvalue)?;
    save_scalar(ha_scal_name, summary.ha_param)?;
    save_macro("_native_cal_status", summary.cal_status)?;
    save_macro("_native_tune_status", summary.tune_status)
}

pub(crate) fn handle_spur_halflife(args: &[&str]) -> Result<(), String> {
    const CTX: &str = "spur_halflife";
    if args.len() != 15 {
        return Err(format!(
            "{CTX} expects 15 arguments after subcommand, got {}",
            args.len()
        ));
    }

    let d = parse_usize(args[0], "d")?;
    let latlong = parse_bool_flag(args[1], "latlong")?;
    let q = parse_usize(args[2], "q")?;
    if q > 100 {
        return Err(format!(
            "q={q} exceeds the validated half-life quadrature limit of 100"
        ));
    }
    let nrep = parse_usize(args[3], "nrep")?;
    let seed_str = args[4];
    let level_pct = args[5]
        .parse::<f64>()
        .map_err(|_| format!("invalid level '{}'", args[5]))?;
    let nthreads = parse_nthreads(args[6])?;
    let emat_path = args[7];
    let ci_l_scal_name = args[8];
    let ci_u_scal_name = args[9];
    let max_dist_scal_name = args[10];
    let info_mat_name = args[11];
    let components_name = args[12];
    let n_components_name = args[13];
    let ep_mat_name = args[14];

    let metric = parse_spur_metric(d, latlong)?;
    if q == 0 || nrep == 0 {
        return Err(format!("invalid simulation dimensions: q={q}, nrep={nrep}"));
    }
    if !level_pct.is_finite() || level_pct <= 0.0 || level_pct >= 100.0 {
        return Err(format!(
            "level must lie strictly in (0, 100), got {level_pct}"
        ));
    }
    require_non_empty(emat_path, "emat_path", CTX)?;
    require_non_empty(ci_l_scal_name, "ci_l_scal_name", CTX)?;
    require_non_empty(ci_u_scal_name, "ci_u_scal_name", CTX)?;
    require_non_empty(max_dist_scal_name, "max_dist_scal_name", CTX)?;
    require_non_empty(info_mat_name, "info_mat_name", CTX)?;
    require_non_empty(ep_mat_name, "ep_mat_name", CTX)?;

    let expected_vars = d + 1;
    let actual_vars = plugin_var_count();
    if actual_vars != expected_vars {
        return Err(format!(
            "{CTX} expected {expected_vars} variables in plugin varlist, got {actual_vars}"
        ));
    }

    let obs = active_obs();
    let n = obs.len();
    if n < 3 {
        return Err(format!("too few active observations ({n}) for {CTX}"));
    }

    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let y = read_var_matrix(&obs, 1 + d, 1, "response (y)")?;
    let draws = resolve_stata_hl_draws(q, nrep, seed_str, emat_path)?;

    let out = run_spur_halflife_v06(&SpurHalfLifeV06Request {
        coords: &coords,
        n,
        d,
        metric,
        y: &y,
        draws: draws.as_core(),
        q,
        level: level_pct / 100.0,
        nthreads,
    })
    .map_err(format_core_error)?;

    if out.components.len() > HALF_LIFE_COMPONENT_ROWS {
        return Err(format!(
            "detected {} half-life components, exceeding Stata's output capacity of {HALF_LIFE_COMPONENT_ROWS}",
            out.components.len()
        ));
    }
    write_matrix_with_infinity(
        info_mat_name,
        1,
        3,
        &[
            f64::from(out.tied),
            f64::from(out.all_directions),
            f64::from(out.advisory_flags.0),
        ],
    )?;
    save_scalar(max_dist_scal_name, out.max_dist)?;
    save_scalar_or_missing(
        ci_l_scal_name,
        out.ci_lower.is_finite().then_some(out.ci_lower),
    )?;
    save_scalar_or_missing(
        ci_u_scal_name,
        out.ci_upper.is_finite().then_some(out.ci_upper),
    )?;
    save_scalar(n_components_name, out.components.len() as f64)?;
    write_matrix_with_infinity(
        ep_mat_name,
        1,
        9,
        &[
            f64::from(out.exact_zero.evaluated),
            f64::from(out.exact_zero.accepted),
            f64::from(out.exact_zero.bound_is_extreme),
            f64::from(out.exact_inf.evaluated),
            f64::from(out.exact_inf.accepted),
            f64::from(out.exact_inf.bound_is_extreme),
            out.quadrature_panels as f64,
            out.quadrature_nodes as f64,
            f64::from(out.advisory_flags.0),
        ],
    )?;
    save_macro("_native_hl_status", out.status.as_str())?;
    let mut data = vec![f64::INFINITY; HALF_LIFE_COMPONENT_ROWS * 4];
    for (row, comp) in data.chunks_exact_mut(4).zip(&out.component_details) {
        row[0] = comp.h_lo_norm;
        row[1] = comp.h_hi_norm;
        row[2] = f64::from(comp.lower_closed);
        row[3] = f64::from(comp.upper_closed);
    }
    write_matrix_with_infinity(components_name, HALF_LIFE_COMPONENT_ROWS, 4, &data)
}

pub(crate) fn handle_spur_halflife_point(args: &[&str]) -> Result<(), String> {
    const CTX: &str = "spur_halflife_point";
    if args.len() != 11 {
        return Err(format!(
            "{CTX} expects 11 arguments after subcommand, got {}",
            args.len()
        ));
    }

    let d = parse_usize(args[0], "d")?;
    let latlong = parse_bool_flag(args[1], "latlong")?;
    let q = parse_usize(args[2], "q")?;
    if q > 100 {
        return Err(format!(
            "q={q} exceeds the validated half-life quadrature limit of 100"
        ));
    }
    let nrep = parse_usize(args[3], "nrep")?;
    let seed_str = args[4];
    let normdist = parse_bool_flag(args[5], "normdist")?;
    let h0_raw = args[6].trim().to_ascii_lowercase();
    let h0_val = if matches!(h0_raw.as_str(), "inf" | "+inf" | "infinity" | ".") {
        f64::INFINITY
    } else {
        args[6]
            .parse::<f64>()
            .map_err(|_| format!("invalid h0 '{}'", args[6]))?
    };
    let level_pct = args[7]
        .parse::<f64>()
        .map_err(|_| format!("invalid level '{}'", args[7]))?;
    let nthreads = parse_nthreads(args[8])?;
    let emat_path = args[9];
    let out_mat_name = args[10];

    let metric = parse_spur_metric(d, latlong)?;
    if q == 0 || nrep == 0 {
        return Err(format!("invalid simulation dimensions: q={q}, nrep={nrep}"));
    }
    if !level_pct.is_finite() || level_pct <= 0.0 || level_pct >= 100.0 {
        return Err(format!(
            "level must lie strictly in (0, 100), got {level_pct}"
        ));
    }
    require_non_empty(emat_path, "emat_path", CTX)?;
    require_non_empty(out_mat_name, "out_mat_name", CTX)?;

    let expected_vars = d + 1;
    let actual_vars = plugin_var_count();
    if actual_vars != expected_vars {
        return Err(format!(
            "{CTX} expected {expected_vars} variables in plugin varlist, got {actual_vars}"
        ));
    }
    let obs = active_obs();
    let n = obs.len();
    if n < 3 {
        return Err(format!("too few active observations ({n}) for {CTX}"));
    }
    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let y = read_var_matrix(&obs, 1 + d, 1, "response (y)")?;
    let draws = resolve_stata_hl_draws(q, nrep, seed_str, emat_path)?;

    let out = run_spur_halflife_point_in_units(
        &SpurHalfLifePointRequest {
            coords: &coords,
            n,
            d,
            metric,
            y: &y,
            draws: draws.as_core(),
            q,
            h0_norm: h0_val,
            level: level_pct / 100.0,
            nthreads,
        },
        normdist,
    )
    .map_err(format_core_error)?;

    write_matrix_with_infinity(
        out_mat_name,
        1,
        9,
        &[
            out.h0_norm,
            out.h0_phys,
            out.t0,
            out.exceedance_count.map_or(f64::INFINITY, |c| c as f64),
            out.pvalue,
            f64::from(out.accepted),
            out.diameter,
            out.quadrature_panels as f64,
            f64::from(out.advisory_flags.0),
        ],
    )?;
    save_macro("_native_hl_bypass", out.bypass_reason.as_str())
}

pub(crate) fn handle_spur_transform(args: &[&str]) -> Result<(), String> {
    const CTX: &str = "spur_transform";
    if args.len() != 7 {
        return Err(format!(
            "{CTX} expects 7 arguments after subcommand, got {}",
            args.len()
        ));
    }

    let d = parse_usize(args[0], "d")?;
    let kind_str = args[1];
    let latlong = parse_bool_flag(args[2], "latlong")?;
    let radius = args[3]
        .parse::<f64>()
        .map_err(|_| format!("invalid radius '{}'", args[3]))?;
    let has_cluster = parse_bool_flag(args[4], "has_cluster")?;
    let n_y = parse_usize(args[5], "n_y")?;
    let nthreads = parse_nthreads(args[6])?;

    if n_y == 0 {
        return Err("n_y must be at least 1".to_string());
    }

    let kind = match kind_str {
        "nn" => {
            if has_cluster {
                return Err("has_cluster=1 is only allowed for cluster transform".to_string());
            }
            SpurTransformKind::Nn
        }
        "iso" => {
            if has_cluster {
                return Err("has_cluster=1 is only allowed for cluster transform".to_string());
            }
            if !radius.is_finite() || radius <= 0.0 {
                return Err(format!(
                    "iso radius must be positive and finite, got {radius}"
                ));
            }
            SpurTransformKind::Iso { radius }
        }
        "cluster" => {
            if !has_cluster {
                return Err("cluster transform requires has_cluster=1".to_string());
            }
            SpurTransformKind::Cluster
        }
        "lbmgls" => {
            if has_cluster {
                return Err("has_cluster=1 is only allowed for cluster transform".to_string());
            }
            SpurTransformKind::LbmGls
        }
        other => {
            return Err(format!(
                "invalid transformation '{other}' (expected nn, iso, cluster, or lbmgls)"
            ))
        }
    };

    let metric = if has_cluster {
        Metric::Euclidean
    } else {
        parse_spur_metric(d, latlong)?
    };
    let cl_vars = usize::from(has_cluster);
    let expected_vars = d + cl_vars + 2 * n_y;
    let actual_vars = plugin_var_count();
    if actual_vars != expected_vars {
        return Err(format!(
            "{CTX} expected {expected_vars} variables in plugin varlist, got {actual_vars}"
        ));
    }

    let obs = active_obs();
    let n = obs.len();

    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let cluster_ids = if has_cluster {
        let cl_raw = read_var_matrix(&obs, 1 + d, 1, "cluster index")?;
        Some(normalize_cluster_ids(&cl_raw)?)
    } else {
        None
    };
    let y_in = read_var_matrix(&obs, 1 + d + cl_vars, n_y, "input variables (Y)")?;

    let out = run_spur_transform_detailed(&SpurTransformRequest {
        coords: (d > 0).then_some(&coords),
        n,
        d,
        metric,
        kind,
        cluster_id: cluster_ids.as_deref(),
        y: &y_in,
        n_y,
        nthreads,
    })
    .map_err(format_core_error)?;

    save_scalar_or_missing("_native_tr_rank", out.whitening_rank.map(|r| r as f64))?;
    save_scalar("_native_tr_iso_cnt", out.isolated_rows.len() as f64)?;
    write_var_matrix(
        &obs,
        1 + d + cl_vars + n_y,
        n_y,
        &out.values,
        "transformed variables",
    )
}

pub(crate) fn handle_spur_pipeline(args: &[&str]) -> Result<(), String> {
    const CTX: &str = "spur_pipeline";
    if args.len() != 14 {
        return Err(format!(
            "{CTX} expects 14 arguments after subcommand, got {}",
            args.len()
        ));
    }

    let d = parse_usize(args[0], "d")?;
    let k_x_raw = parse_usize(args[1], "k_x_raw")?;
    let include_intercept = parse_bool_flag(args[2], "include_intercept")?;
    let latlong = parse_bool_flag(args[3], "latlong")?;
    let q = parse_usize(args[4], "q")?;
    let nrep = parse_usize(args[5], "nrep")?;
    let nrep_tune_raw = args[6]
        .parse::<isize>()
        .map_err(|_| format!("invalid nrep_tune argument '{}'", args[6]))?;
    let seed_str = args[7];
    let nthreads = parse_nthreads(args[8])?;
    let emat_path = args[9];
    let tune_path = args[10];
    let diag_mat_name = args[11];
    let cvs_mat_name = args[12];
    let info_mat_name = args[13];

    let metric = parse_spur_metric(d, latlong)?;
    if k_x_raw == 0 || q == 0 || nrep == 0 {
        return Err(format!(
            "invalid pipeline dimensions: k_x_raw={k_x_raw}, q={q}, nrep={nrep}"
        ));
    }
    require_non_empty(emat_path, "emat_path", CTX)?;
    require_non_empty(tune_path, "tune_path", CTX)?;
    require_non_empty(diag_mat_name, "diag_mat_name", CTX)?;
    require_non_empty(cvs_mat_name, "cvs_mat_name", CTX)?;
    require_non_empty(info_mat_name, "info_mat_name", CTX)?;

    let n_vars_tr = 1 + k_x_raw;
    let expected_vars = d + 2 * n_vars_tr;
    let actual_vars = plugin_var_count();
    if actual_vars != expected_vars {
        return Err(format!(
            "{CTX} expected {expected_vars} variables in plugin varlist, got {actual_vars}"
        ));
    }

    let obs = active_obs();
    let n = obs.len();
    if n < 3 {
        return Err(format!("too few active observations ({n}) for {CTX}"));
    }

    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let y_and_x = read_var_matrix(&obs, 1 + d, n_vars_tr, "spur variables (depvar indepvars)")?;
    let draws = resolve_stata_spur_draws(q, nrep, nrep_tune_raw, seed_str, emat_path, tune_path)?;

    let k_x = k_x_raw + usize::from(include_intercept);
    let mut y = Vec::with_capacity(n);
    let mut x_in = Vec::with_capacity(n * k_x);
    for i in 0..n {
        let row = &y_and_x[i * n_vars_tr..(i + 1) * n_vars_tr];
        y.push(row[0]);
        if include_intercept {
            x_in.push(1.0);
        }
        x_in.extend_from_slice(&row[1..]);
    }

    let out = run_spur_pipeline_v06(&SpurPipelineV06Request {
        coords: &coords,
        n,
        d,
        metric,
        y: &y,
        x_in: &x_in,
        k_x,
        draws: draws.as_core(),
        q,
        transform_vars: &y_and_x,
        n_transform_vars: n_vars_tr,
        nthreads,
    })
    .map_err(format_core_error)?;

    let s_i0 = summarize_i0(out.i0);
    let s_i1 = summarize_i1(out.i1);
    let s_i0r = summarize_i0(out.i0resid);
    let s_i1r = summarize_i1(out.i1resid);
    let info = [s_i0.info, s_i1.info, s_i0r.info, s_i1r.info];
    write_matrix_with_infinity(info_mat_name, 4, 8, info.as_flattened())?;

    let diag = [
        s_i0.lr,
        s_i0.pvalue,
        s_i0.ha_param,
        s_i1.lr,
        s_i1.pvalue,
        s_i1.ha_param,
        s_i0r.lr,
        s_i0r.pvalue,
        s_i0r.ha_param,
        s_i1r.lr,
        s_i1r.pvalue,
        s_i1r.ha_param,
    ];
    let mut cvs = Vec::with_capacity(12);
    cvs.extend_from_slice(&s_i0.cvalue);
    cvs.extend_from_slice(&s_i1.cvalue);
    cvs.extend_from_slice(&s_i0r.cvalue);
    cvs.extend_from_slice(&s_i1r.cvalue);

    write_matrix(diag_mat_name, 4, 3, &diag)?;
    write_matrix_with_infinity(cvs_mat_name, 4, 3, &cvs)?;
    save_scalar("_native_pipe_rank", out.whitening_rank as f64)?;
    write_var_matrix(
        &obs,
        1 + d + n_vars_tr,
        n_vars_tr,
        &out.transformed_vars,
        "transformed spur variables",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch;

    #[test]
    fn ping_and_spur_arg_validation_work() {
        assert!(dispatch(&["ping_unified_v1"]).is_ok());
        for retired in ["ping_spur_v1", "ping_spur_v2", "ping_spur_v3"] {
            assert!(dispatch(&[retired]).is_err());
        }

        // Wrong arity errors cleanly
        assert!(dispatch(&["spur_i0", "2"]).is_err());
        assert!(dispatch(&["spur_i1", "2"]).is_err());
        assert!(dispatch(&["spur_i0_resid", "2"]).is_err());
        assert!(dispatch(&["spur_i1_resid", "2"]).is_err());
        assert!(dispatch(&["spur_halflife", "2"]).is_err());
        assert!(dispatch(&["spur_halflife_point", "2"]).is_err());
        assert!(dispatch(&["spur_transform", "2"]).is_err());
        assert!(dispatch(&["spur_pipeline", "2"]).is_err());

        // Non-residual test rejects k_x_raw > 0 or include_intercept = 1
        assert!(dispatch(&[
            "spur_i0", "2", "1", "0", "1", "15", "100", "-1", "42", "-1", "_", "_", "cv", "st",
            "p", "ha", "t"
        ])
        .is_err());
        assert!(dispatch(&[
            "spur_i1", "2", "0", "1", "1", "15", "100", "-1", "42", "-1", "_", "_", "cv", "st",
            "p", "ha", "t"
        ])
        .is_err());

        // Residual test with empty regressor + no intercept errors cleanly
        assert!(dispatch(&[
            "spur_i0_resid",
            "2",
            "0",
            "0",
            "1",
            "15",
            "100",
            "-1",
            "42",
            "-1",
            "_",
            "_",
            "cv",
            "st",
            "p",
            "ha",
            "t"
        ])
        .is_err());

        // Invalid halflife level
        assert!(dispatch(&[
            "spur_halflife",
            "2",
            "1",
            "15",
            "100",
            "42",
            "100",
            "-1",
            "_",
            "cil",
            "ciu",
            "md",
            "info",
            "comp",
            "cnt",
            "ep"
        ])
        .unwrap_err()
        .contains("level must lie strictly in (0, 100)"));

        assert!(dispatch(&[
            "spur_halflife_point",
            "2",
            "1",
            "15",
            "100",
            "42",
            "1",
            "0.5",
            "100",
            "-1",
            "_",
            "out"
        ])
        .unwrap_err()
        .contains("level must lie strictly in (0, 100)"));

        // Invalid transform combinations
        assert!(dispatch(&["spur_transform", "2", "iso", "1", "0", "0", "1", "-1"]).is_err());
        assert!(dispatch(&["spur_transform", "2", "cluster", "0", "-1", "0", "1", "-1"]).is_err());
        assert!(dispatch(&["spur_transform", "2", "bogus", "0", "-1", "0", "1", "-1"]).is_err());

        // Invalid pipeline k_x_raw=0
        assert!(dispatch(&[
            "spur_pipeline",
            "2",
            "0",
            "1",
            "1",
            "15",
            "100",
            "-1",
            "42",
            "-1",
            "_",
            "_",
            "d",
            "c",
            "t"
        ])
        .is_err());
    }

    #[test]
    fn build_x_in_and_cluster_normalization_match_stata_conventions() {
        let x_raw = [2.0, 3.0, 4.0, 5.0];
        let (x_with_int, k1) = build_x_in(&x_raw, 2, 2, true).unwrap();
        assert_eq!(k1, 3);
        assert_eq!(x_with_int, vec![1.0, 2.0, 3.0, 1.0, 4.0, 5.0]);

        let (x_only_int, k0) = build_x_in(&[], 3, 0, true).unwrap();
        assert_eq!(k0, 1);
        assert_eq!(x_only_int, vec![1.0, 1.0, 1.0]);

        let (x_no_int, k2) = build_x_in(&x_raw, 2, 2, false).unwrap();
        assert_eq!(k2, 2);
        assert_eq!(x_no_int, vec![2.0, 3.0, 4.0, 5.0]);

        // Gapped / negative cluster labels map densely while preserving equality groups.
        let cl = normalize_cluster_ids(&[10.0, -5.0, 10.0, 0.0, -0.0, -5.0]).unwrap();
        assert_eq!(cl, vec![0, 1, 0, 2, 2, 1]);
        assert!(normalize_cluster_ids(&[1.0, f64::NAN]).is_err());
    }
}
