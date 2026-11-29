//! Stata SPI v3 handlers for SPUR diagnostics, half-life CI, spatial transforms, and pipeline.

use crate::stata_spi::{
    active_obs, plugin_var_count, read_f64_bin_file, read_var_matrix, save_macro, save_scalar,
    save_scalar_or_missing, write_f64_bin_file, write_matrix_with_infinity, write_var_matrix,
};
use crate::{format_core_error, parse_bool_flag, parse_nthreads, parse_seed, parse_usize};
use spatial_core::{
    run_spur_halflife, run_spur_halflife_point_in_units, run_spur_i0, run_spur_i0_resid,
    run_spur_i1, run_spur_i1_resid, run_spur_pipeline, run_spur_transform_detailed, DistanceUnits,
    HalfLifeDraws, Metric, SpurDraws, SpurHalfLifePointRequest, SpurHalfLifeRequest,
    SpurPipelineRequest, SpurRequest, SpurTransformKind, SpurTransformRequest,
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
        100_000
    } else if nrep_tune_raw >= 19 {
        nrep_tune_raw as usize
    } else {
        return Err(format!(
            "nrep_tune must be -1 or >= 19, got {nrep_tune_raw}"
        ));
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
            Self::Seeded { seed, b } => HalfLifeDraws::Seeded { seed: *seed, b: *b },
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
    info: [f64; 9],
    cal_status: &'static str,
    tune_status: &'static str,
    mesh_rows: Vec<f64>,
    tune_rows: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn diagnostic_info(
    tied: bool,
    all: bool,
    best: Option<f64>,
    adv: u32,
    exc: Option<usize>,
    r01: bool,
    r05: bool,
    r10: bool,
    worst_idx_1b: Option<usize>,
) -> [f64; 9] {
    [
        f64::from(tied),
        f64::from(all),
        best.unwrap_or(f64::INFINITY),
        f64::from(adv),
        exc.map_or(f64::INFINITY, |c| c as f64),
        f64::from(r01),
        f64::from(r05),
        f64::from(r10),
        worst_idx_1b.map_or(f64::INFINITY, |idx| idx as f64),
    ]
}

fn summarize_i0(out: spatial_core::SpurI0Output, need_tables: bool) -> SpurTestSummary {
    let worst = out
        .mesh_exceedances
        .is_some()
        .then(|| out.worst_mesh_index.first().copied().map(|i| i + 1))
        .flatten();
    let mesh_rows = if need_tables {
        out.mesh_exceedances.as_ref().map_or_else(Vec::new, |exc| {
            let fin = out.mesh_rates_norm.len();
            exc.iter()
                .enumerate()
                .take(out.rho_grid.len())
                .flat_map(|(ir, &count)| {
                    let exact = out.mesh_is_exact_limit.get(ir).copied().unwrap_or(false);
                    let inf = exact || ir >= fin;
                    [
                        if inf {
                            f64::INFINITY
                        } else {
                            out.mesh_rates_norm[ir]
                        },
                        if inf {
                            f64::INFINITY
                        } else {
                            out.mesh_rates_phys[ir]
                        },
                        out.rho_grid[ir],
                        count as f64,
                        out.pvalue_mat[ir],
                        f64::from(exact),
                    ]
                })
                .collect()
        })
    } else {
        Vec::new()
    };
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
            out.max_exceedance_count
                .as_deref()
                .and_then(|v| v.first().copied()),
            out.reject_01[0],
            out.reject_05[0],
            out.reject_10[0],
            worst,
        ),
        cal_status: out.calibration_status.as_str(),
        tune_status: out.tuning_status.as_str(),
        mesh_rows,
        tune_rows: if need_tables {
            out.tuning_evaluations
                .iter()
                .flat_map(|&(s, p)| [s, p])
                .collect()
        } else {
            Vec::new()
        },
    }
}

fn summarize_i1(out: spatial_core::SpurI1Output, need_tables: bool) -> SpurTestSummary {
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
            out.exceedance_count
                .as_deref()
                .and_then(|v| v.first().copied()),
            out.reject_01[0],
            out.reject_05[0],
            out.reject_10[0],
            None,
        ),
        cal_status: out.calibration_status.as_str(),
        tune_status: out.tuning_status.as_str(),
        mesh_rows: Vec::new(),
        tune_rows: if need_tables {
            out.tuning_evaluations
                .iter()
                .flat_map(|&(s, p)| [s, p])
                .collect()
        } else {
            Vec::new()
        },
    }
}

fn check_args<'a>(
    args: &'a [&'a str],
    expected: usize,
    ctx: &str,
) -> Result<&'a [&'a str], String> {
    if args.len() != expected {
        return Err(format!(
            "{ctx} expects {expected} arguments after subcommand, got {}",
            args.len()
        ));
    }
    Ok(args)
}

fn check_plugin_vars(expected: usize, ctx: &str) -> Result<Vec<i32>, String> {
    let actual = plugin_var_count();
    if actual != expected {
        return Err(format!(
            "{ctx} expected {expected} variables in plugin varlist, got {actual}"
        ));
    }
    let obs = active_obs();
    if obs.len() < 3 {
        return Err(format!(
            "too few active observations ({}) for {ctx}",
            obs.len()
        ));
    }
    Ok(obs)
}

fn require_non_empty_all(items: &[(&str, &str)], ctx: &str) -> Result<(), String> {
    for &(val, name) in items {
        require_non_empty(val, name, ctx)?;
    }
    Ok(())
}

fn save_finite_scalar(name: &str, v: f64) -> Result<(), String> {
    save_scalar_or_missing(name, v.is_finite().then_some(v))
}

pub(crate) fn handle_spur_test(args: &[&str], flavor: SpurTestFlavor) -> Result<(), String> {
    let ctx = flavor.label();
    let args = check_args(args, 18, ctx)?;
    let d = parse_usize(args[0], "d")?;
    let k_x_raw = parse_usize(args[1], "k_x_raw")?;
    let include_intercept = parse_bool_flag(args[2], "include_intercept")?;
    let latlong = parse_bool_flag(args[3], "latlong")?;
    let q = parse_usize(args[4], "q")?;
    let nrep = parse_usize(args[5], "nrep")?;
    let nrep_tune_raw = args[6]
        .parse::<isize>()
        .map_err(|_| format!("invalid nrep_tune argument '{}'", args[6]))?;
    let nthreads = parse_nthreads(args[8])?;

    let metric = parse_spur_metric(d, latlong)?;
    if q == 0 || nrep == 0 {
        return Err(format!("invalid simulation dimensions: q={q}, nrep={nrep}"));
    }
    if !flavor.is_residual() && (k_x_raw != 0 || include_intercept) {
        return Err(format!("{ctx} requires k_x_raw=0 and include_intercept=0"));
    }
    let k_x_checked = k_x_raw
        .checked_add(usize::from(include_intercept))
        .ok_or_else(|| format!("{ctx} regressor count overflow"))?;
    if flavor.is_residual() && k_x_checked == 0 {
        return Err(format!(
            "{ctx} requires at least one regressor or intercept"
        ));
    }
    require_non_empty_all(
        &[
            (args[9], "emat_path"),
            (args[10], "tune_path"),
            (args[11], "cv_mat_name"),
            (args[12], "stat_scal_name"),
            (args[13], "p_scal_name"),
            (args[14], "ha_scal_name"),
            (args[15], "info_mat_name"),
            (args[16], "mesh_path"),
            (args[17], "tune_eval_path"),
        ],
        ctx,
    )?;

    let expected_vars = d
        .checked_add(1)
        .and_then(|v| v.checked_add(k_x_raw))
        .ok_or_else(|| format!("{ctx} varlist count overflow"))?;
    let obs = check_plugin_vars(expected_vars, ctx)?;
    let n = obs.len();
    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let y = read_var_matrix(&obs, 1 + d, 1, "response (y)")?;
    let (x_in_buf, k_x) = if flavor.is_residual() {
        let x_raw = if k_x_raw > 0 {
            read_var_matrix(&obs, 2 + d, k_x_raw, "regressors (X)")?
        } else {
            Vec::new()
        };
        let (buf, kx) = build_x_in(&x_raw, n, k_x_raw, include_intercept)?;
        (Some(buf), kx)
    } else {
        (None, 0)
    };
    let draws = resolve_stata_spur_draws(q, nrep, nrep_tune_raw, args[7], args[9], args[10])?;

    let req = SpurRequest {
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
        SpurTestFlavor::I0 => summarize_i0(run_spur_i0(&req).map_err(format_core_error)?, true),
        SpurTestFlavor::I1 => summarize_i1(run_spur_i1(&req).map_err(format_core_error)?, true),
        SpurTestFlavor::I0Resid => {
            summarize_i0(run_spur_i0_resid(&req).map_err(format_core_error)?, true)
        }
        SpurTestFlavor::I1Resid => {
            summarize_i1(run_spur_i1_resid(&req).map_err(format_core_error)?, true)
        }
    };

    write_matrix_with_infinity(args[15], 1, 9, &summary.info)?;
    write_matrix_with_infinity(args[11], 3, 1, &summary.cvalue)?;
    save_finite_scalar(args[12], summary.lr)?;
    save_finite_scalar(args[13], summary.pvalue)?;
    save_finite_scalar(args[14], summary.ha_param)?;
    write_f64_bin_file(args[16], summary.mesh_rows.len() / 6, 6, &summary.mesh_rows)?;
    write_f64_bin_file(args[17], summary.tune_rows.len() / 2, 2, &summary.tune_rows)?;
    save_macro("_native_cal_status", summary.cal_status)?;
    save_macro("_native_tune_status", summary.tune_status)
}

struct HlCommon {
    n: usize,
    d: usize,
    metric: Metric,
    q: usize,
    level_pct: f64,
    nthreads: Option<usize>,
    coords: Vec<f64>,
    y: Vec<f64>,
    draws: StataHlDraws,
}

#[allow(clippy::too_many_arguments)]
fn parse_hl_common(
    ctx: &str,
    d_s: &str,
    ll_s: &str,
    q_s: &str,
    nrep_s: &str,
    seed_str: &str,
    level_s: &str,
    nthreads_s: &str,
    emat_path: &str,
) -> Result<HlCommon, String> {
    let d = parse_usize(d_s, "d")?;
    let latlong = parse_bool_flag(ll_s, "latlong")?;
    let q = parse_usize(q_s, "q")?;
    if q > 100 {
        return Err(format!(
            "q={q} exceeds the validated half-life quadrature limit of 100"
        ));
    }
    let nrep = parse_usize(nrep_s, "nrep")?;
    let level_pct = level_s
        .parse::<f64>()
        .map_err(|_| format!("invalid level '{level_s}'"))?;
    let nthreads = parse_nthreads(nthreads_s)?;
    let metric = parse_spur_metric(d, latlong)?;
    if q == 0 || nrep == 0 {
        return Err(format!("invalid simulation dimensions: q={q}, nrep={nrep}"));
    }
    if !level_pct.is_finite() || level_pct <= 0.0 || level_pct >= 100.0 {
        return Err(format!(
            "level must lie strictly in (0, 100), got {level_pct}"
        ));
    }
    require_non_empty(emat_path, "emat_path", ctx)?;
    let expected_vars = d
        .checked_add(1)
        .ok_or_else(|| format!("{ctx} varlist count overflow"))?;
    let obs = check_plugin_vars(expected_vars, ctx)?;
    let n = obs.len();
    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let y = read_var_matrix(&obs, 1 + d, 1, "response (y)")?;
    let draws = resolve_stata_hl_draws(q, nrep, seed_str, emat_path)?;
    Ok(HlCommon {
        n,
        d,
        metric,
        q,
        level_pct,
        nthreads,
        coords,
        y,
        draws,
    })
}

pub(crate) fn handle_spur_halflife(args: &[&str]) -> Result<(), String> {
    const CTX: &str = "spur_halflife";
    let args = check_args(args, 18, CTX)?;
    let hl = parse_hl_common(
        CTX, args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
    )?;
    let normdist = parse_bool_flag(args[15], "normdist")?;
    require_non_empty_all(
        &[
            (args[8], "ci_l_scal_name"),
            (args[9], "ci_u_scal_name"),
            (args[10], "max_dist_scal_name"),
            (args[11], "info_mat_name"),
            (args[14], "ep_mat_name"),
            (args[16], "trace_path"),
            (args[17], "brackets_path"),
        ],
        CTX,
    )?;

    let out = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &hl.coords,
        n: hl.n,
        d: hl.d,
        metric: hl.metric,
        y: &hl.y,
        draws: hl.draws.as_core(),
        q: hl.q,
        level: hl.level_pct / 100.0,
        nthreads: hl.nthreads,
    })
    .map_err(format_core_error)?;

    let bounds = out.component_bounds(normdist);
    if bounds.len() > HALF_LIFE_COMPONENT_ROWS {
        return Err(format!(
            "detected {} half-life components, exceeding Stata's output capacity of {HALF_LIFE_COMPONENT_ROWS}",
            bounds.len()
        ));
    }
    let (ci_lower, ci_upper) = bounds
        .first()
        .map_or((f64::NAN, f64::NAN), |c| (c[0], bounds.last().unwrap()[1]));
    let (exact_inf, advisories) = out.resolved_inf(normdist);
    write_matrix_with_infinity(
        args[11],
        1,
        3,
        &[
            f64::from(out.tied),
            f64::from(out.all_directions),
            f64::from(advisories.0),
        ],
    )?;
    save_scalar(args[10], out.max_dist)?;
    save_finite_scalar(args[8], ci_lower)?;
    save_finite_scalar(args[9], ci_upper)?;
    save_scalar(args[13], bounds.len() as f64)?;
    write_matrix_with_infinity(
        args[14],
        1,
        9,
        &[
            f64::from(out.exact_zero.evaluated),
            f64::from(out.exact_zero.accepted),
            f64::from(out.exact_zero.bound_is_extreme),
            f64::from(exact_inf.evaluated),
            f64::from(exact_inf.accepted),
            f64::from(exact_inf.bound_is_extreme),
            out.quadrature_panels as f64,
            out.quadrature_nodes as f64,
            f64::from(advisories.0),
        ],
    )?;
    save_macro("_native_hl_status", out.status.as_str())?;
    save_macro("_native_dist_units", out.distance_units.as_str())?;
    let mut data = vec![f64::INFINITY; HALF_LIFE_COMPONENT_ROWS * 4];
    for ((row, comp), &[lo, hi]) in data
        .chunks_exact_mut(4)
        .zip(&out.component_details)
        .zip(&bounds)
    {
        row[0] = lo;
        row[1] = hi;
        row[2] = f64::from(comp.lower_closed);
        row[3] = f64::from(comp.upper_closed);
    }
    write_matrix_with_infinity(args[12], HALF_LIFE_COMPONENT_ROWS, 4, &data)?;

    let trace_rows: Vec<f64> = out
        .trace
        .iter()
        .flat_map(|e| {
            [
                e.t,
                e.h_norm,
                e.h_phys,
                e.exceedance_count.map_or(f64::INFINITY, |c| c as f64),
                e.b_draws as f64,
                e.pvalue.unwrap_or(f64::INFINITY),
                f64::from(e.accepted),
                (e.stage as u32) as f64,
            ]
        })
        .collect();
    write_f64_bin_file(args[16], out.trace.len(), 8, &trace_rows)?;
    let bracket_rows: Vec<f64> = out
        .brackets
        .iter()
        .flat_map(|br| {
            [
                br.initial_t_lo,
                br.initial_t_hi,
                br.final_t_lo,
                br.final_t_hi,
                br.h_lo_norm,
                br.h_hi_norm,
                br.h_lo_phys,
                br.h_hi_phys,
                f64::from(br.left_accepted),
                br.bisection_steps as f64,
            ]
        })
        .collect();
    write_f64_bin_file(args[17], out.brackets.len(), 10, &bracket_rows)
}

pub(crate) fn handle_spur_halflife_point(args: &[&str]) -> Result<(), String> {
    const CTX: &str = "spur_halflife_point";
    let args = check_args(args, 11, CTX)?;
    let normdist = parse_bool_flag(args[5], "normdist")?;
    let h0_raw = args[6].trim().to_ascii_lowercase();
    let h0_val = if matches!(h0_raw.as_str(), "inf" | "+inf" | "infinity" | ".") {
        f64::INFINITY
    } else {
        args[6]
            .parse::<f64>()
            .map_err(|_| format!("invalid h0 '{}'", args[6]))?
    };
    let out_mat_name = args[10];
    require_non_empty(out_mat_name, "out_mat_name", CTX)?;
    let hl = parse_hl_common(
        CTX, args[0], args[1], args[2], args[3], args[4], args[7], args[8], args[9],
    )?;

    let out = run_spur_halflife_point_in_units(
        &SpurHalfLifePointRequest {
            coords: &hl.coords,
            n: hl.n,
            d: hl.d,
            metric: hl.metric,
            y: &hl.y,
            draws: hl.draws.as_core(),
            q: hl.q,
            h0_norm: h0_val,
            level: hl.level_pct / 100.0,
            nthreads: hl.nthreads,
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
    save_macro("_native_hl_bypass", out.bypass_reason.as_str())?;
    save_macro("_native_dist_units", out.distance_units.as_str())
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
    let expected_vars = n_y
        .checked_mul(2)
        .and_then(|v| v.checked_add(cl_vars))
        .and_then(|v| v.checked_add(d))
        .ok_or_else(|| format!("{CTX} varlist count overflow"))?;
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
    save_macro(
        "_native_dist_units",
        if latlong {
            DistanceUnits::Meters
        } else {
            DistanceUnits::InputUnits
        }
        .as_str(),
    )?;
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
    let args = check_args(args, 14, CTX)?;
    let d = parse_usize(args[0], "d")?;
    let k_x_raw = parse_usize(args[1], "k_x_raw")?;
    let include_intercept = parse_bool_flag(args[2], "include_intercept")?;
    let latlong = parse_bool_flag(args[3], "latlong")?;
    let q = parse_usize(args[4], "q")?;
    let nrep = parse_usize(args[5], "nrep")?;
    let nrep_tune_raw = args[6]
        .parse::<isize>()
        .map_err(|_| format!("invalid nrep_tune argument '{}'", args[6]))?;
    let nthreads = parse_nthreads(args[8])?;

    let metric = parse_spur_metric(d, latlong)?;
    if k_x_raw == 0 || q == 0 || nrep == 0 {
        return Err(format!(
            "invalid pipeline dimensions: k_x_raw={k_x_raw}, q={q}, nrep={nrep}"
        ));
    }
    require_non_empty_all(
        &[
            (args[9], "emat_path"),
            (args[10], "tune_path"),
            (args[11], "diag_mat_name"),
            (args[12], "cvs_mat_name"),
            (args[13], "info_mat_name"),
        ],
        CTX,
    )?;

    let n_vars_tr = 1usize
        .checked_add(k_x_raw)
        .ok_or_else(|| format!("{CTX} regressor count overflow"))?;
    let expected_vars = n_vars_tr
        .checked_mul(2)
        .and_then(|v| d.checked_add(v))
        .ok_or_else(|| format!("{CTX} varlist count overflow"))?;
    let obs = check_plugin_vars(expected_vars, CTX)?;
    let n = obs.len();
    let coords = read_var_matrix(&obs, 1, d, "coordinates (s_*)")?;
    let y_and_x = read_var_matrix(&obs, 1 + d, n_vars_tr, "spur variables (depvar indepvars)")?;
    let draws = resolve_stata_spur_draws(q, nrep, nrep_tune_raw, args[7], args[9], args[10])?;

    let k_x = k_x_raw
        .checked_add(usize::from(include_intercept))
        .ok_or_else(|| format!("{CTX} regressor count overflow"))?;
    let x_len = n
        .checked_mul(k_x)
        .ok_or_else(|| format!("{CTX} regressor matrix dimensions overflow"))?;
    let mut y = Vec::with_capacity(n);
    let mut x_in = Vec::with_capacity(x_len);
    for row in y_and_x.chunks_exact(n_vars_tr) {
        y.push(row[0]);
        if include_intercept {
            x_in.push(1.0);
        }
        x_in.extend_from_slice(&row[1..]);
    }

    let out = run_spur_pipeline(&SpurPipelineRequest {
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

    let summaries = [
        summarize_i0(out.i0, false),
        summarize_i1(out.i1, false),
        summarize_i0(out.i0resid, false),
        summarize_i1(out.i1resid, false),
    ];
    let info: Vec<f64> = summaries
        .iter()
        .flat_map(|s| s.info[..8].iter().copied())
        .collect();
    let to_storable = |v: f64| if v.is_finite() { v } else { f64::INFINITY };
    let diag: Vec<f64> = summaries
        .iter()
        .flat_map(|s| {
            [
                to_storable(s.lr),
                to_storable(s.pvalue),
                to_storable(s.ha_param),
            ]
        })
        .collect();
    let cvs: Vec<f64> = summaries
        .iter()
        .flat_map(|s| s.cvalue.iter().copied())
        .collect();
    write_matrix_with_infinity(args[13], 4, 8, &info)?;
    write_matrix_with_infinity(args[11], 4, 3, &diag)?;
    write_matrix_with_infinity(args[12], 4, 3, &cvs)?;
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
            "p", "ha", "t", "m.bin", "tu.bin"
        ])
        .unwrap_err()
        .contains("requires k_x_raw=0"));
        assert!(dispatch(&[
            "spur_i1", "2", "0", "1", "1", "15", "100", "-1", "42", "-1", "_", "_", "cv", "st",
            "p", "ha", "t", "m.bin", "tu.bin"
        ])
        .unwrap_err()
        .contains("requires k_x_raw=0"));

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
            "t",
            "m.bin",
            "tu.bin"
        ])
        .unwrap_err()
        .contains("requires at least one regressor"));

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
            "ep",
            "1",
            "t.bin",
            "b.bin"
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

        assert!(dispatch(&[
            "spur_halflife_point",
            "18446744073709551615",
            "0",
            "15",
            "100",
            "42",
            "1",
            "0.5",
            "95",
            "-1",
            "_",
            "out"
        ])
        .unwrap_err()
        .contains("overflow"));

        // Invalid transform combinations
        assert!(dispatch(&["spur_transform", "2", "iso", "1", "0", "0", "1", "-1"]).is_err());
        assert!(dispatch(&["spur_transform", "2", "cluster", "0", "-1", "0", "1", "-1"]).is_err());
        assert!(dispatch(&["spur_transform", "2", "bogus", "0", "-1", "0", "1", "-1"]).is_err());

        // Invalid pipeline k_x_raw=0 or overflowing usize::MAX
        for bad_kx in ["0", "18446744073709551615"] {
            assert!(dispatch(&[
                "spur_pipeline",
                "2",
                bad_kx,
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
