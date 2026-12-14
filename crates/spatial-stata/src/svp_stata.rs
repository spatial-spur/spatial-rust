//! Stata postestimation adapters for `svptest` and `svpscale`.

use spatial_core::svp_op::SVP_SCALE_GRID_LEN;
use spatial_core::{run_svp_scale, run_svp_test, SvpGeometry, SvpScaleRequest, SvpTestRequest};

use crate::fitted::{load_fitted_regression, site_scores_subset};
use crate::stata_spi::{
    read_matrix_row, save_macro, save_scalar_or_missing, write_f64_bin_file, write_matrix,
};
use crate::{format_core_error, parse_nthreads, parse_seed, parse_usize};

fn parse_svp_geometry(
    method: &str,
    seed: &str,
    landmarks: &str,
    samples: &str,
) -> Result<SvpGeometry, String> {
    match method {
        "exact" => Ok(SvpGeometry::Exact),
        "nystrom" => Ok(SvpGeometry::Nystrom {
            seed: parse_seed(seed)?,
            landmarks: parse_usize(landmarks, "landmarks")?,
            samples: parse_usize(samples, "landmark samples")?,
        }),
        _ => Err("method must be exact or nystrom".into()),
    }
}

fn parse_optional_q(raw: &str) -> Result<Option<usize>, String> {
    if raw == "0" || raw == "-1" {
        Ok(None)
    } else {
        let q = parse_usize(raw, "q")?;
        if q < 2 {
            return Err("q must be an integer >= 2".into());
        }
        Ok(Some(q))
    }
}

pub fn run_svp_test_cmd(args: &[&str]) -> Result<(), String> {
    let [_, _, _, _, _, _, _, _, avc, q_arg, alpha, cv_tolerance, method, seed, landmarks, samples, nthreads, estimates, y_scale_hint, table, meta, eigs_file, qsearch_file] =
        *args
    else {
        return Err("invalid SVP test plugin argument count".into());
    };
    let avc: f64 = avc.parse().map_err(|_| "invalid avc")?;
    let alpha: f64 = alpha.parse().map_err(|_| "invalid alpha")?;
    let cv_tolerance: f64 = cv_tolerance.parse().map_err(|_| "invalid cv_tolerance")?;
    let q_opt = parse_optional_q(q_arg)?;
    let geometry = parse_svp_geometry(method, seed, landmarks, samples)?;
    let nthreads = parse_nthreads(nthreads)?;
    let loaded = load_fitted_regression(&args[..8], estimates, y_scale_hint, false)?;
    let site_scores = site_scores_subset(&loaded)?;

    let out = run_svp_test(&SvpTestRequest {
        coords: &loaded.coords,
        n_sites: loaded.n_sites,
        d: loaded.d,
        metric: loaded.metric,
        site_scores: &site_scores,
        k_coef: loaded.k,
        avc,
        q: q_opt,
        alpha,
        cv_tolerance,
        geometry,
        nthreads,
    })
    .map_err(format_core_error)?;

    let table_cap = loaded
        .k
        .checked_mul(7)
        .ok_or_else(|| "SVP table size overflow".to_string())?;
    let mut table_rows = Vec::with_capacity(table_cap);
    for j in 0..loaded.k {
        table_rows.extend_from_slice(&[
            out.statistic[j],
            out.pvalue[j],
            out.cv_10,
            out.cv_05,
            out.cv_01,
            if out.reject_05[j] { 1.0 } else { 0.0 },
            (out.worst_mesh_index[j] + 1) as f64,
        ]);
    }
    write_matrix(table, loaded.k, 7, &table_rows)?;
    write_matrix(
        meta,
        1,
        12,
        &[
            out.q as f64,
            if out.q_auto { 1.0 } else { 0.0 },
            avc,
            out.alpha,
            out.cv_10,
            out.cv_05,
            out.cv_01,
            out.cv_alpha,
            out.diameter,
            loaded.n_obs as f64,
            loaded.n_sites as f64,
            f64::from(out.advisory_flags.0),
        ],
    )?;
    write_f64_bin_file(eigs_file, out.eigenvalues.iter().map(|&v| [v]))?;
    write_f64_bin_file(
        qsearch_file,
        (0..out.q_candidates.len()).map(|i| {
            [
                out.q_candidates[i] as f64,
                out.q_kappa_50.get(i).copied().unwrap_or(f64::NAN),
            ]
        }),
    )?;
    save_macro("_native_dist_units", out.distance_units.as_str())?;
    save_macro("_native_rate_units", out.rate_units.as_str())
}

pub fn run_svp_scale_cmd(args: &[&str]) -> Result<(), String> {
    let [_, _, _, _, _, _, _, _, avc, q_arg, ref_dist, seed, nrep, max_iter, mult_in, method, large_n_seed, landmarks, samples, nthreads, estimates, y_scale_hint, table, meta, max_viol_scal, mult_out, cgrid_out, psigrid_out] =
        *args
    else {
        return Err("invalid SVP scale plugin argument count".into());
    };
    let avc: f64 = avc.parse().map_err(|_| "invalid avc")?;
    let q_opt = parse_optional_q(q_arg)?;
    let ref_opt = if ref_dist == "_" {
        None
    } else {
        let val: f64 = ref_dist.parse().map_err(|_| "invalid reference_distance")?;
        if val.is_finite() && val > 0.0 {
            Some(val)
        } else {
            return Err("invalid reference_distance".into());
        }
    };
    let seed = parse_seed(seed)?;
    let nrep = parse_usize(nrep, "nrep")?;
    let max_iter = parse_usize(max_iter, "max_iter")?;
    if max_iter < 1 {
        return Err("max_iter must be a positive integer".into());
    }
    let geometry = parse_svp_geometry(method, large_n_seed, landmarks, samples)?;
    let nthreads = parse_nthreads(nthreads)?;
    let loaded = load_fitted_regression(&args[..8], estimates, y_scale_hint, false)?;
    let mult_buf = if mult_in == "_" {
        None
    } else {
        Some(read_matrix_row(mult_in, SVP_SCALE_GRID_LEN)?)
    };
    let site_scores = site_scores_subset(&loaded)?;

    let out = run_svp_scale(&SvpScaleRequest {
        coords: &loaded.coords,
        n_sites: loaded.n_sites,
        d: loaded.d,
        metric: loaded.metric,
        site_scores: &site_scores,
        direction_sq_sums: &loaded.regression.direction_sq_sums[..loaded.k],
        k_coef: loaded.k,
        avc,
        q: q_opt,
        reference_distance: ref_opt,
        seed,
        nrep,
        max_iter,
        multipliers: mult_buf.as_deref(),
        geometry,
        nthreads,
    })
    .map_err(format_core_error)?;

    let table_cap = loaded
        .k
        .checked_mul(4)
        .ok_or_else(|| "SVP table size overflow".to_string())?;
    let mut table_rows = Vec::with_capacity(table_cap);
    for j in 0..loaded.k {
        table_rows.extend_from_slice(&[
            out.kappa_unit[j],
            out.kappa_phys[j],
            out.sigma_delta_beta[j],
            out.psi_hat[j],
        ]);
    }
    write_matrix(table, loaded.k, 4, &table_rows)?;
    write_matrix(
        meta,
        1,
        10,
        &[
            out.q as f64,
            if out.q_auto { 1.0 } else { 0.0 },
            avc,
            out.reference_distance,
            out.diameter,
            out.iterations as f64,
            if out.converged { 1.0 } else { 0.0 },
            loaded.n_obs as f64,
            loaded.n_sites as f64,
            f64::from(out.advisory_flags.0),
        ],
    )?;
    save_scalar_or_missing(
        max_viol_scal,
        out.max_constraint_violation
            .is_finite()
            .then_some(out.max_constraint_violation),
    )?;
    write_matrix(mult_out, 1, SVP_SCALE_GRID_LEN, &out.multipliers)?;
    write_matrix(cgrid_out, 1, out.c_grid.len(), &out.c_grid)?;
    write_matrix(psigrid_out, 1, out.psi_grid.len(), &out.psi_grid)?;
    save_macro("_native_dist_units", out.distance_units.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitted::LoadedRegression;
    use crate::StataDesign;
    use spatial_core::Metric;

    #[test]
    fn parse_optional_q_and_site_scores_subset_behave_consistently() {
        assert_eq!(parse_optional_q("0").unwrap(), None);
        assert_eq!(parse_optional_q("-1").unwrap(), None);
        assert_eq!(parse_optional_q("5").unwrap(), Some(5));
        assert!(parse_optional_q("1").is_err());

        let loaded = LoadedRegression {
            d: 2,
            endog: 0,
            n_obs: 3,
            n_sites: 2,
            k: 2,
            p: 3,
            metric: Metric::Euclidean,
            coords: vec![0.0, 0.0, 1.0, 1.0],
            membership: Some(vec![0, 1, 0]),
            design: StataDesign {
                x: vec![0.0; 9],
                z: None,
                z_cols: 0,
            },
            regression: spatial_core::preparation::RegressionScores {
                scores: vec![1.0, 2.0, 99.0, 3.0, 4.0, 88.0, 5.0, 6.0, 77.0],
                ..Default::default()
            },
            estimates: vec![0.0; 3],
            residuals: vec![0.0; 3],
            weights: None,
        };
        assert_eq!(
            site_scores_subset(&loaded).unwrap(),
            vec![6.0, 8.0, 3.0, 4.0]
        );
    }
}
