//! Stata postestimation adapter. Stata supplies the active estimation sample,
//! materialized model columns and structural residuals.

use std::fs::File;
use std::io::{BufWriter, Write};

use spatial_core::distance::canonical_coordinates;
use spatial_core::preparation::{regression_scores_with_directions, weighted_regression_scores};
use spatial_core::{
    run_fitted_scpc, Metric, ScpcGeometry, ScpcInference, ScpcOptions, ScpcPreparation,
    WeightBenchmark,
};

use crate::stata_spi::{
    active_obs, plugin_var_count, read_matrix_row, read_var_matrix, save_macro, write_matrix,
};
use crate::{
    cluster_coordinates, format_core_error, parse_bool_flag, parse_nthreads, parse_seed,
    parse_usize, StataDesign,
};

pub(crate) struct LoadedRegression {
    pub(crate) d: usize,
    pub(crate) endog: usize,
    pub(crate) n_obs: usize,
    pub(crate) n_sites: usize,
    pub(crate) k: usize,
    pub(crate) p: usize,
    pub(crate) metric: Metric,
    pub(crate) coords: Vec<f64>,
    pub(crate) membership: Option<Vec<usize>>,
    pub(crate) design: StataDesign,
    pub(crate) scores: Vec<f64>,
    pub(crate) bread: Vec<f64>,
    pub(crate) direction_sq_sums: Vec<f64>,
    pub(crate) estimates: Vec<f64>,
    pub(crate) weights: Option<Vec<f64>>,
}

pub(crate) fn load_fitted_regression(
    header: &[&str],
    estimates_name: &str,
    y_scale_hint: &str,
    has_weights: bool,
) -> Result<LoadedRegression, String> {
    let &[d, regressors, report, has_cons, endog, excluded, cluster, geographic] = header else {
        return Err("invalid fitted header argument count".into());
    };
    let d_val = parse_usize(d, "coordinate width")?;
    let p = parse_usize(regressors, "regressor count")?;
    let k = parse_usize(report, "coefficient count")?;
    let has_cons = parse_bool_flag(has_cons, "constant")?;
    let endog = parse_usize(endog, "endogenous columns")?;
    let excluded = parse_usize(excluded, "excluded instruments")?;
    let cluster = parse_bool_flag(cluster, "cluster")?;
    let geographic = parse_bool_flag(geographic, "latlong")?;
    let y_scale_hint: f64 = y_scale_hint.parse().map_err(|_| "invalid outcome scale")?;
    if !y_scale_hint.is_finite() || y_scale_hint < 0.0 {
        return Err("invalid outcome scale".into());
    }
    let metric = if geographic {
        Metric::GreatCircleLatLon
    } else {
        Metric::Euclidean
    };

    let rows = active_obs();
    if d_val == 0 || k == 0 || k > p || p > rows.len() {
        return Err("invalid fitted dimensions".into());
    }
    let n_obs = rows.len();
    let nx = p - usize::from(has_cons);
    let cluster_cols = usize::from(cluster);
    let weight_cols = usize::from(has_weights);
    if has_weights && (endog > 0 || excluded > 0) {
        return Err("weighted SCPC supports non-absorbed WLS fits only".into());
    }
    let expected_vars = d_val
        .checked_add(1)
        .and_then(|v| v.checked_add(cluster_cols))
        .and_then(|v| v.checked_add(weight_cols))
        .and_then(|v| v.checked_add(nx))
        .and_then(|v| v.checked_add(excluded))
        .ok_or_else(|| "fitted input variable count overflow".to_string())?;
    if plugin_var_count() != expected_vars {
        return Err("fitted input variables and regression columns disagree".into());
    }
    let coords = read_var_matrix(&rows, 1, d_val, "spatial coordinates")?;
    let residuals = read_var_matrix(&rows, d_val + 1, 1, "fitted residuals")?;
    let (n_sites, membership, coords) = if cluster {
        let ids = read_var_matrix(&rows, d_val + 2, 1, "spatial cluster index")?;
        let coords = if geographic {
            canonical_coordinates(&coords, n_obs, d_val, metric).map_err(format_core_error)?
        } else {
            coords
        };
        let (n, ids, coords) = cluster_coordinates(&ids, &coords, d_val)?;
        (n, Some(ids), coords)
    } else {
        (n_obs, None, coords)
    };
    let weights = if has_weights {
        Some(read_var_matrix(
            &rows,
            d_val + 2 + cluster_cols,
            1,
            "regression weights",
        )?)
    } else {
        None
    };
    let x = read_var_matrix(
        &rows,
        d_val + 2 + cluster_cols + weight_cols,
        nx,
        "structural regressors",
    )?;
    let z_excl = read_var_matrix(
        &rows,
        d_val + 2 + cluster_cols + weight_cols + nx,
        excluded,
        "excluded instruments",
    )?;
    let design = StataDesign::from_columns(n_obs, p, has_cons, endog, excluded, &x, &z_excl)?;
    let (scores, bread, direction_sq_sums) = if let Some(ref w) = weights {
        let (scores, bread) =
            weighted_regression_scores(&design.x, &residuals, w, p).map_err(format_core_error)?;
        (scores, bread, Vec::new())
    } else {
        let reg = regression_scores_with_directions(
            &design.x,
            &residuals,
            p,
            design.z.as_deref().map(|z| (z, design.z_cols)),
        )
        .map_err(format_core_error)?;
        (reg.scores, reg.bread, reg.direction_sq_sums)
    };
    let estimates = read_matrix_row(estimates_name, p)?;
    verify_normal_equations(
        &scores,
        &residuals,
        &design.x,
        &estimates,
        endog > 0,
        weights.as_deref(),
        y_scale_hint,
    )?;

    Ok(LoadedRegression {
        d: d_val,
        endog,
        n_obs,
        n_sites,
        k,
        p,
        metric,
        coords,
        membership,
        design,
        scores,
        bread,
        direction_sq_sums,
        estimates,
        weights,
    })
}

pub(crate) fn site_scores_subset(loaded: &LoadedRegression) -> Result<Vec<f64>, String> {
    let k = loaded.k;
    let p = loaded.p;
    let total = loaded
        .n_sites
        .checked_mul(k)
        .ok_or_else(|| "site score size overflow".to_string())?;
    let mut out = vec![0.0_f64; total];
    if let Some(ids) = &loaded.membership {
        for (row, &g) in loaded.scores.chunks_exact(p).zip(ids) {
            let dst = &mut out[g * k..(g + 1) * k];
            for (d, &s) in dst.iter_mut().zip(&row[..k]) {
                *d += s;
            }
        }
    } else {
        for (dst, row) in out.chunks_exact_mut(k).zip(loaded.scores.chunks_exact(p)) {
            dst.copy_from_slice(&row[..k]);
        }
    }
    Ok(out)
}

pub fn run_scpc(args: &[&str]) -> Result<(), String> {
    let [_, _, _, _, _, _, _, _, avc, uncond, cvs, nthreads, method, seed, landmarks, samples, tolerance, estimates, table, cutoffs, effective, meta, weights_file, y_scale_hint, has_weights, wbenchmark] =
        *args
    else {
        return Err("invalid fitted SCPC plugin argument count".into());
    };
    let avc = avc.parse().map_err(|_| "invalid avc")?;
    let uncond = parse_bool_flag(uncond, "unconditional")?;
    let cvs = parse_bool_flag(cvs, "cvs")?;
    let has_weights = parse_bool_flag(has_weights, "has_weights")?;
    let benchmark = WeightBenchmark::parse(wbenchmark)
        .ok_or_else(|| "wbenchmark must be both, raw, or precision".to_string())?;
    let nthreads = parse_nthreads(nthreads)?;
    let geometry = match method {
        "exact" => ScpcGeometry::Exact,
        "nystrom" => ScpcGeometry::Nystrom {
            seed: parse_seed(seed)?,
            landmarks: parse_usize(landmarks, "landmarks")?,
            samples: parse_usize(samples, "landmark samples")?,
        },
        _ => return Err("method must be exact or nystrom".into()),
    };
    let cv_tolerance = tolerance
        .parse()
        .map_err(|_| "invalid critical-value tolerance")?;
    let loaded = load_fitted_regression(&args[..8], estimates, y_scale_hint, has_weights)?;
    let d_val = loaded.d;
    let inference = if uncond {
        ScpcInference::Unconditional
    } else if loaded.endog > 0 {
        ScpcInference::ConditionalTwoStageLeastSquares
    } else if loaded.weights.is_some() {
        ScpcInference::ConditionalWls(benchmark)
    } else {
        ScpcInference::ConditionalOls
    };
    let k = loaded.k;
    let p = loaded.p;
    let n_obs = loaded.n_obs;
    let n_sites = loaded.n_sites;
    let output = run_fitted_scpc(
        ScpcPreparation {
            n_sites,
            n_obs,
            n_scores: p,
            coefficients: &loaded.estimates[..k],
            bread: &loaded.bread[..k * p],
            scores: &loaded.scores,
            design: Some(&loaded.design.x),
            design_cols: p,
            instruments: loaded.design.z.as_deref(),
            instrument_cols: loaded.design.z_cols,
            direction_design: None,
            cluster_ids: loaded.membership.as_deref(),
            fixed_effects: None,
            weights: loaded.weights.as_deref(),
        },
        &loaded.coords,
        d_val,
        loaded.metric,
        ScpcOptions {
            inference,
            geometry,
            avc,
            cvs,
            cv_tolerance,
            nthreads,
        },
        true,
        None,
    )
    .map_err(format_core_error)?;
    write_matrix(table, k, 6, &output.scpcstats)?;
    if let Some(cvs) = &output.scpccvs {
        write_matrix(cutoffs, k, 4, cvs)?;
    }
    write_matrix(effective, k, 1, &output.critical_95)?;
    let calibration = output
        .mesh_summary
        .calibration
        .ok_or("SCPC decay calibration is missing")?;
    write_matrix(
        meta,
        1,
        19,
        &[
            output.c0,
            output.cmax,
            output.cvfin,
            output.q as f64,
            if output.tied { 1.0 } else { 0.0 },
            n_obs as f64,
            n_sites as f64,
            output.distance_scale,
            output.diameter,
            output.colocation_fraction,
            output.d_min_norm,
            f64::from(output.calibration_status as u32),
            f64::from(output.advisory_flags.0),
            calibration.residual,
            calibration.bracket_norm[0],
            calibration.bracket_norm[1],
            output.basis_metadata.retained_tie_count as f64,
            calibration.achieved_avc,
            calibration.iterations as f64,
        ],
    )?;
    save_macro("_native_cal_status", output.calibration_status.as_str())?;
    save_macro("_native_cal_criterion", calibration.criterion.as_str())?;
    save_macro("_native_dist_units", output.distance_units.as_str())?;
    save_macro("_native_rate_units", output.rate_units.as_str())?;
    if weights_file != "_" {
        write_f64(weights_file, &output.wfin)
            .map_err(|error| format!("cannot write spatial weights: {error}"))?;
    }
    Ok(())
}

fn write_f64(path: &str, values: &[f64]) -> std::io::Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()
}

/// Confirm the supplied observations still satisfy `direction' * u == 0`.
pub(crate) fn verify_normal_equations(
    scores: &[f64],
    residuals: &[f64],
    design_x: &[f64],
    estimates: &[f64],
    is_iv: bool,
    weights: Option<&[f64]>,
    y_scale_hint: f64,
) -> Result<(), String> {
    let p = estimates.len();
    let y_hat_max = design_x
        .chunks_exact(p)
        .map(|row| {
            row.iter()
                .zip(estimates)
                .map(|(x, b)| x * b)
                .sum::<f64>()
                .abs()
        })
        .fold(0.0_f64, f64::max);
    let u_max = residuals.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let y_scale = y_scale_hint.max(y_hat_max + u_max);
    let n_root = (residuals.len() as f64).sqrt();
    let sqrt_max_w = weights
        .map(|w| w.iter().copied().fold(0.0_f64, f64::max).sqrt())
        .filter(|&m| m > 0.0)
        .unwrap_or(1.0);
    for j in 0..p {
        let abs_x = || design_x.chunks_exact(p).map(|row| row[j].abs());
        let d_l1 = if let Some(w) = weights {
            abs_x()
                .zip(w)
                .map(|(x, &wi)| {
                    let sw = wi.sqrt() / sqrt_max_w;
                    (x * sw) * sw
                })
                .sum::<f64>()
        } else if is_iv {
            let x_max = abs_x().fold(0.0_f64, f64::max);
            if x_max == 0.0 {
                continue;
            }
            x_max * abs_x().map(|x| (x / x_max).powi(2)).sum::<f64>().sqrt() * n_root
        } else {
            abs_x().sum::<f64>()
        };
        if !d_l1.is_finite() || d_l1 == 0.0 {
            continue;
        }
        let (sum, l1) = scores.chunks_exact(p).fold((0.0, 0.0), |(sum, l1), row| {
            (sum + row[j], l1 + row[j].abs())
        });
        let mean_score = (sum / d_l1).abs();
        let mean_abs_score = l1 / d_l1;
        let tol = 1e-6 * mean_abs_score + 64.0 * f64::EPSILON * y_scale;
        if mean_score > tol {
            return Err(
                "current observations no longer satisfy the fitted normal equations".into(),
            );
        }
    }
    Ok(())
}
