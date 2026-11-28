use std::panic::{catch_unwind, AssertUnwindSafe};

use spatial_core::{
    run_fitted_scpc, run_spur_halflife_point_in_units, run_spur_halflife_v06,
    run_spur_i0_resid_v06, run_spur_i0_v06, run_spur_i1_resid_v06, run_spur_i1_v06,
    run_spur_pipeline_v06, run_spur_transform_detailed, BasisMetadata, DecayMeshSummary,
    DrawProvenance, HalfLifeDraws, HalfLifeEndpointState, Metric, ScpcGeometry, ScpcInference,
    ScpcOptions, ScpcOutput, ScpcPreparation, SpurDraws, SpurHalfLifeOutput,
    SpurHalfLifePointOutput, SpurHalfLifePointRequest, SpurHalfLifeV06Request, SpurI0Output,
    SpurI1Output, SpurPipelineV06Request, SpurTransformKind, SpurTransformRequest, SpurV06Request,
};

use crate::r_ffi::{
    as_bool, as_f64, as_f64_matrix, as_f64_slice, as_i32, as_opt_f64, as_opt_f64_matrix,
    as_opt_function, as_opt_i32, as_opt_i32_slice, as_opt_uint32, as_str, call_residualizer,
    make_bool_vec, make_error_obj, make_int_matrix_col_major_from_row_major, make_int_vec,
    make_named_list, make_real_matrix_col_major_from_row_major, make_real_vec, make_scalar_bool,
    make_scalar_int, make_scalar_real, make_scalar_str, make_str_vec, make_unnamed_list, r_nil,
    ProtectGuard, SEXP,
};
use crate::{col_major_to_row_major, parse_r_index_slice, parse_r_nthreads, ScpcError};

unsafe fn wrap_call(body: impl FnOnce() -> Result<SEXP, ScpcError>) -> SEXP {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(res)) => res,
        Ok(Err(err)) => make_error_obj(&err.message, err.class),
        Err(_) => make_error_obj("native spatial Rust call panicked", None),
    }
}

fn usize_to_i32(v: usize, label: &str) -> Result<i32, String> {
    i32::try_from(v).map_err(|_| format!("{label} exceeds 32-bit R integer"))
}

fn usize_slice_to_i32(values: &[usize], label: &str, one_based: bool) -> Result<Vec<i32>, String> {
    values
        .iter()
        .map(|&v| usize_to_i32(v + usize::from(one_based), label))
        .collect()
}

unsafe fn opt_usize_sexp(
    guard: &mut ProtectGuard,
    v: Option<usize>,
    label: &str,
) -> Result<SEXP, String> {
    match v {
        Some(n) => Ok(guard.protect(make_scalar_int(usize_to_i32(n, label)?))),
        None => Ok(r_nil()),
    }
}

unsafe fn opt_bool_sexp(guard: &mut ProtectGuard, v: Option<bool>) -> SEXP {
    match v {
        Some(b) => guard.protect(make_scalar_bool(b)),
        None => r_nil(),
    }
}

unsafe fn opt_f64_sexp(guard: &mut ProtectGuard, v: Option<f64>) -> SEXP {
    match v {
        Some(x) => guard.protect(make_scalar_real(x)),
        None => r_nil(),
    }
}

unsafe fn build_r_basis_metadata(meta: &BasisMetadata) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let kind = guard.protect(make_scalar_str(meta.kind.as_str())?);
    let q_req = guard.protect(make_scalar_int(usize_to_i32(meta.q_requested, "q_requested")?));
    let q_eff = guard.protect(make_scalar_int(usize_to_i32(meta.q_effective, "q_effective")?));
    let lb = guard.protect(make_scalar_int(usize_to_i32(
        meta.positive_rank_lower_bound,
        "positive_rank_lower_bound",
    )?));
    let total = opt_usize_sexp(&mut guard, meta.total_positive_rank, "total_positive_rank")?;
    let all_used = opt_bool_sexp(&mut guard, meta.all_positive_directions_used);
    let ties = guard.protect(make_scalar_int(usize_to_i32(
        meta.retained_tie_count,
        "retained_tie_count",
    )?));
    make_named_list(&[
        ("kind", kind),
        ("q_requested", q_req),
        ("q_effective", q_eff),
        ("positive_rank_lower_bound", lb),
        ("total_positive_rank", total),
        ("all_positive_directions_used", all_used),
        ("retained_tie_count", ties),
    ])
}

unsafe fn build_r_draw_provenance(prov: &DrawProvenance) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let seeded = guard.protect(make_scalar_bool(prov.source_is_seeded));
    let seed = match prov.seed {
        Some(s) => guard.protect(make_scalar_real(f64::from(s))),
        None => r_nil(),
    };
    let b_inf = guard.protect(make_scalar_int(usize_to_i32(prov.b_inference, "b_inference")?));
    let b_tune = opt_usize_sexp(&mut guard, prov.b_tuning, "b_tuning")?;
    let rng_id = if prov.source_is_seeded {
        guard.protect(make_scalar_str(spatial_core::RNG_ID)?)
    } else {
        r_nil()
    };
    make_named_list(&[
        ("source_is_seeded", seeded),
        ("seed", seed),
        ("b_inference", b_inf),
        ("b_tuning", b_tune),
        ("rng_id", rng_id),
    ])
}

unsafe fn build_r_mesh_summary(s: &DecayMeshSummary) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let cal = guard.protect(make_scalar_str(s.calibration_status.as_str())?);
    let target = guard.protect(make_scalar_real(s.target_correlation));
    let col = guard.protect(make_scalar_real(s.colocation_fraction));
    let dmin = guard.protect(make_scalar_real(s.d_min_norm));
    let diam = guard.protect(make_scalar_real(s.diameter));
    let du = guard.protect(make_scalar_str(s.distance_units.as_str())?);
    let ru = guard.protect(make_scalar_str(s.rate_units.as_str())?);
    let c0_n = opt_f64_sexp(&mut guard, s.c0_norm);
    let c0_p = opt_f64_sexp(&mut guard, s.c0_phys);
    let cend_n = opt_f64_sexp(&mut guard, s.c_end_norm);
    let cend_p = opt_f64_sexp(&mut guard, s.c_end_phys);
    let npts = guard.protect(make_scalar_int(usize_to_i32(s.n_finite_points, "n_finite_points")?));
    let inc = guard.protect(make_scalar_bool(s.include_exact_limit));
    make_named_list(&[
        ("calibration_status", cal),
        ("target_correlation", target),
        ("colocation_fraction", col),
        ("d_min_norm", dmin),
        ("diameter", diam),
        ("distance_units", du),
        ("rate_units", ru),
        ("c0_norm", c0_n),
        ("c0_phys", c0_p),
        ("c_end_norm", cend_n),
        ("c_end_phys", cend_p),
        ("n_finite_points", npts),
        ("include_exact_limit", inc),
    ])
}

unsafe fn build_r_endpoint_state(ep: &HalfLifeEndpointState) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let evaluated = guard.protect(make_scalar_bool(ep.evaluated));
    let bypass = guard.protect(make_scalar_str(ep.bypass_reason.as_str())?);
    let has_count = guard.protect(make_scalar_bool(ep.has_count));
    let ex_cnt = opt_usize_sexp(&mut guard, ep.exceedance_count, "exceedance_count")?;
    let b_draws = guard.protect(make_scalar_int(usize_to_i32(ep.b_draws, "b_draws")?));
    let pval = opt_f64_sexp(&mut guard, ep.pvalue);
    let accepted = guard.protect(make_scalar_bool(ep.accepted));
    let extreme = guard.protect(make_scalar_bool(ep.bound_is_extreme));
    let overflow = guard.protect(make_scalar_bool(ep.inf_from_overflow));
    let closed = guard.protect(make_scalar_bool(ep.endpoint_closed));
    make_named_list(&[
        ("evaluated", evaluated),
        ("bypass_reason", bypass),
        ("has_count", has_count),
        ("exceedance_count", ex_cnt),
        ("b_draws", b_draws),
        ("pvalue", pval),
        ("accepted", accepted),
        ("bound_is_extreme", extreme),
        ("inf_from_overflow", overflow),
        ("endpoint_closed", closed),
    ])
}

unsafe fn build_r_scpc_list(out: ScpcOutput, n: usize, k_use: usize) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let scpcstats = guard.protect(make_real_matrix_col_major_from_row_major(
        &out.scpcstats,
        k_use,
        6,
    )?);
    let scpccvs = match out.scpccvs {
        Some(ref cvs_rm) => guard.protect(make_real_matrix_col_major_from_row_major(
            cvs_rm, k_use, 4,
        )?),
        None => r_nil(),
    };
    let wfin = guard.protect(make_real_matrix_col_major_from_row_major(
        &out.wfin,
        n,
        out.q + 1,
    )?);
    let q_i32 = usize_to_i32(out.q, "q")?;
    let c0 = guard.protect(make_scalar_real(out.c0));
    let cmax = guard.protect(make_scalar_real(out.cmax));
    let cvfin = guard.protect(make_scalar_real(out.cvfin));
    let critical_95 = guard.protect(make_real_vec(&out.critical_95)?);
    let distance_scale = guard.protect(make_scalar_real(out.distance_scale));
    let q_sexp = guard.protect(make_scalar_int(q_i32));
    let tied_sexp = guard.protect(make_scalar_bool(out.tied));
    let diameter = guard.protect(make_scalar_real(out.diameter));
    let c0_norm = guard.protect(make_scalar_real(out.c0_norm));
    let c_end_norm = guard.protect(make_scalar_real(out.c_end_norm));
    let col_frac = guard.protect(make_scalar_real(out.colocation_fraction));
    let d_min_norm = guard.protect(make_scalar_real(out.d_min_norm));
    let dist_units = guard.protect(make_scalar_str(out.distance_units.as_str())?);
    let rate_units = guard.protect(make_scalar_str(out.rate_units.as_str())?);
    let mesh_norm = guard.protect(make_real_vec(&out.mesh_rates_norm)?);
    let mesh_phys = guard.protect(make_real_vec(&out.mesh_rates_phys)?);
    let cal_status = guard.protect(make_scalar_str(out.calibration_status.as_str())?);
    let basis_meta = guard.protect(build_r_basis_metadata(&out.basis_metadata)?);
    let mesh_summary = guard.protect(build_r_mesh_summary(&out.mesh_summary)?);
    let adv_flags = guard.protect(make_scalar_real(f64::from(out.advisory_flags.0)));
    let adv_labels = guard.protect(make_str_vec(&out.advisory_flags.labels())?);
    let reject_95 = guard.protect(make_bool_vec(&out.reject_95)?);
    let cv_bracket = guard.protect(make_real_vec(&out.cv_loc_bracket)?);
    let worst_loc = guard.protect(make_scalar_int(usize_to_i32(
        out.worst_mesh_index_loc + 1,
        "worst_mesh_index_loc",
    )?));
    let worst_coef = guard.protect(make_int_vec(&usize_slice_to_i32(
        &out.worst_mesh_index_coef,
        "worst_mesh_index_coef",
        true,
    )?)?);

    make_named_list(&[
        ("scpcstats", scpcstats),
        ("scpccvs", scpccvs),
        ("wfin", wfin),
        ("c0", c0),
        ("cmax", cmax),
        ("c_end", cmax),
        ("cvfin", cvfin),
        ("critical_95", critical_95),
        ("distance_scale", distance_scale),
        ("q", q_sexp),
        ("tied", tied_sexp),
        ("diameter", diameter),
        ("c0_norm", c0_norm),
        ("c_end_norm", c_end_norm),
        ("colocation_fraction", col_frac),
        ("d_min_norm", d_min_norm),
        ("distance_units", dist_units),
        ("rate_units", rate_units),
        ("mesh_rates_norm", mesh_norm),
        ("mesh_rates_phys", mesh_phys),
        ("calibration_status", cal_status),
        ("basis_metadata", basis_meta),
        ("mesh_summary", mesh_summary),
        ("advisory_flags", adv_flags),
        ("advisories", adv_labels),
        ("reject_95", reject_95),
        ("cv_loc_bracket", cv_bracket),
        ("worst_mesh_index_loc", worst_loc),
        ("worst_mesh_index_coef", worst_coef),
    ])
}

unsafe fn build_r_spur_i0_list(out: SpurI0Output, n_y: usize) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let n_rho = out.rho_grid.len();
    let lr = guard.protect(make_real_vec(&out.lr)?);
    let pvalue = guard.protect(make_real_vec(&out.pvalue)?);
    let cvalue = guard.protect(make_real_vec(&out.cvalue)?);
    let ha_parm = guard.protect(make_scalar_real(out.ha_param));
    let best_tuning_power = opt_f64_sexp(&mut guard, out.best_tuning_power);
    let cvalue_mat = guard.protect(make_real_matrix_col_major_from_row_major(
        &out.cvalue_mat,
        n_rho,
        3,
    )?);
    let pvalue_mat = guard.protect(make_real_matrix_col_major_from_row_major(
        &out.pvalue_mat,
        n_rho,
        n_y,
    )?);
    let rho_grid = guard.protect(make_real_vec(&out.rho_grid)?);
    let tied = guard.protect(make_scalar_bool(out.tied));
    let all_directions = guard.protect(make_scalar_bool(out.all_directions));
    let mesh_norm = guard.protect(make_real_vec(&out.mesh_rates_norm)?);
    let mesh_phys = guard.protect(make_real_vec(&out.mesh_rates_phys)?);
    let mesh_exact = guard.protect(make_bool_vec(&out.mesh_is_exact_limit)?);
    let mesh_exc = guard.protect(make_int_matrix_col_major_from_row_major(
        &usize_slice_to_i32(&out.mesh_exceedances, "mesh_exceedances", false)?,
        n_rho,
        n_y,
    )?);
    let max_exc = guard.protect(make_int_vec(&usize_slice_to_i32(
        &out.max_exceedance_count,
        "max_exceedance_count",
        false,
    )?)?);
    let r10 = guard.protect(make_bool_vec(&out.reject_10)?);
    let r05 = guard.protect(make_bool_vec(&out.reject_05)?);
    let r01 = guard.protect(make_bool_vec(&out.reject_01)?);
    let worst = guard.protect(make_int_vec(&usize_slice_to_i32(
        &out.worst_mesh_index,
        "worst_mesh_index",
        true,
    )?)?);
    let alt_str = guard.protect(make_scalar_real(out.alternative_strength));
    let ref_c_n = guard.protect(make_scalar_real(out.reference_c_star_norm));
    let ref_c_p = guard.protect(make_scalar_real(out.reference_c_star_phys));
    let ref_inf = guard.protect(make_scalar_bool(out.reference_is_exact_limit));
    let cal_status = guard.protect(make_scalar_str(out.calibration_status.as_str())?);
    let tune_status = guard.protect(make_scalar_str(out.tuning_status.as_str())?);
    let tune_evals = guard.protect(make_scalar_int(usize_to_i32(
        out.tuning_candidates_evaluated,
        "tuning_candidates_evaluated",
    )?));
    let basis_meta = guard.protect(build_r_basis_metadata(&out.basis_metadata)?);
    let draw_prov = guard.protect(build_r_draw_provenance(&out.draw_provenance)?);
    let diam = guard.protect(make_scalar_real(out.mesh_summary.diameter));
    let du = guard.protect(make_scalar_str(out.mesh_summary.distance_units.as_str())?);
    let ru = guard.protect(make_scalar_str(out.mesh_summary.rate_units.as_str())?);
    let mesh_sum = guard.protect(build_r_mesh_summary(&out.mesh_summary)?);
    let adv_flags = guard.protect(make_scalar_real(f64::from(out.advisory_flags.0)));
    let adv_labels = guard.protect(make_str_vec(&out.advisory_flags.labels())?);

    make_named_list(&[
        ("LR", lr),
        ("lr", lr),
        ("pvalue", pvalue),
        ("cvalue", cvalue),
        ("ha_parm", ha_parm),
        ("ha_param", ha_parm),
        ("best_tuning_power", best_tuning_power),
        ("reference_tuning_power", best_tuning_power),
        ("cvalue_mat", cvalue_mat),
        ("pvalue_mat", pvalue_mat),
        ("rho_grid", rho_grid),
        ("tied", tied),
        ("all_directions", all_directions),
        ("mesh_rates_norm", mesh_norm),
        ("mesh_rates_phys", mesh_phys),
        ("mesh_is_exact_limit", mesh_exact),
        ("mesh_exceedances", mesh_exc),
        ("max_exceedance_count", max_exc),
        ("reject_10", r10),
        ("reject_05", r05),
        ("reject_01", r01),
        ("worst_mesh_index", worst),
        ("alternative_strength", alt_str),
        ("reference_c_star_norm", ref_c_n),
        ("reference_c_star_phys", ref_c_p),
        ("reference_is_exact_limit", ref_inf),
        ("calibration_status", cal_status),
        ("tuning_status", tune_status),
        ("tuning_candidates_evaluated", tune_evals),
        ("basis_metadata", basis_meta),
        ("draw_provenance", draw_prov),
        ("diameter", diam),
        ("distance_units", du),
        ("rate_units", ru),
        ("mesh_summary", mesh_sum),
        ("advisory_flags", adv_flags),
        ("advisories", adv_labels),
    ])
}

unsafe fn build_r_spur_i1_list(out: SpurI1Output) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let lr = guard.protect(make_real_vec(&out.lr)?);
    let pvalue = guard.protect(make_real_vec(&out.pvalue)?);
    let cv_vec = guard.protect(make_real_vec(&out.cvalue)?);
    let ha_parm = guard.protect(make_scalar_real(out.ha_param));
    let best_tuning_power = opt_f64_sexp(&mut guard, out.best_tuning_power);
    let tied = guard.protect(make_scalar_bool(out.tied));
    let all_directions = guard.protect(make_scalar_bool(out.all_directions));
    let ex_cnt = guard.protect(make_int_vec(&usize_slice_to_i32(
        &out.exceedance_count,
        "exceedance_count",
        false,
    )?)?);
    let r10 = guard.protect(make_bool_vec(&out.reject_10)?);
    let r05 = guard.protect(make_bool_vec(&out.reject_05)?);
    let r01 = guard.protect(make_bool_vec(&out.reject_01)?);
    let alt_str = guard.protect(make_scalar_real(out.alternative_strength));
    let c_ref_n = guard.protect(make_scalar_real(out.c_ref_norm));
    let c_ref_p = guard.protect(make_scalar_real(out.c_ref_phys));
    let c_a_n = guard.protect(make_scalar_real(out.c_a_norm));
    let c_a_p = guard.protect(make_scalar_real(out.c_a_phys));
    let ach_avc = opt_f64_sexp(&mut guard, out.achieved_avc);
    let alt_inf = guard.protect(make_scalar_bool(out.alternative_is_exact_limit));
    let cal_status = guard.protect(make_scalar_str(out.calibration_status.as_str())?);
    let tune_status = guard.protect(make_scalar_str(out.tuning_status.as_str())?);
    let tune_evals = guard.protect(make_scalar_int(usize_to_i32(
        out.tuning_candidates_evaluated,
        "tuning_candidates_evaluated",
    )?));
    let basis_meta = guard.protect(build_r_basis_metadata(&out.basis_metadata)?);
    let draw_prov = guard.protect(build_r_draw_provenance(&out.draw_provenance)?);
    let diam = guard.protect(make_scalar_real(out.diameter));
    let du = guard.protect(make_scalar_str(out.distance_units.as_str())?);
    let ru = guard.protect(make_scalar_str(out.rate_units.as_str())?);
    let adv_flags = guard.protect(make_scalar_real(f64::from(out.advisory_flags.0)));
    let adv_labels = guard.protect(make_str_vec(&out.advisory_flags.labels())?);

    make_named_list(&[
        ("LR", lr),
        ("lr", lr),
        ("pvalue", pvalue),
        ("cv_vec", cv_vec),
        ("cvalue", cv_vec),
        ("ha_parm", ha_parm),
        ("ha_param", ha_parm),
        ("best_tuning_power", best_tuning_power),
        ("reference_tuning_power", best_tuning_power),
        ("tied", tied),
        ("all_directions", all_directions),
        ("exceedance_count", ex_cnt),
        ("reject_10", r10),
        ("reject_05", r05),
        ("reject_01", r01),
        ("alternative_strength", alt_str),
        ("c_ref_norm", c_ref_n),
        ("c_ref_phys", c_ref_p),
        ("c_a_norm", c_a_n),
        ("c_a_phys", c_a_p),
        ("achieved_avc", ach_avc),
        ("alternative_is_exact_limit", alt_inf),
        ("calibration_status", cal_status),
        ("tuning_status", tune_status),
        ("tuning_candidates_evaluated", tune_evals),
        ("basis_metadata", basis_meta),
        ("draw_provenance", draw_prov),
        ("diameter", diam),
        ("distance_units", du),
        ("rate_units", ru),
        ("advisory_flags", adv_flags),
        ("advisories", adv_labels),
    ])
}

unsafe fn build_r_spur_hl_list(out: SpurHalfLifeOutput) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let n_components = out.components.len();
    let bounds = out.components.into_iter().flatten().collect::<Vec<_>>();
    let hl_ci_lower = guard.protect(make_scalar_real(out.ci_lower));
    let hl_ci_upper = guard.protect(make_scalar_real(out.ci_upper));
    let max_dist = guard.protect(make_scalar_real(out.max_dist));
    let pv_mat = guard.protect(make_real_vec(&out.pv_mat)?);
    let hl_grid_ho = guard.protect(make_real_vec(&out.hl_grid_ho)?);
    let components = guard.protect(make_real_matrix_col_major_from_row_major(
        &bounds,
        n_components,
        2,
    )?);
    let tied = guard.protect(make_scalar_bool(out.tied));
    let all_directions = guard.protect(make_scalar_bool(out.all_directions));
    let status = guard.protect(make_scalar_str(out.status.as_str())?);
    let level = guard.protect(make_scalar_real(out.level));
    let dist_units = guard.protect(make_scalar_str(out.distance_units.as_str())?);
    let panels = guard.protect(make_scalar_int(usize_to_i32(
        out.quadrature_panels,
        "quadrature_panels",
    )?));
    let nodes = guard.protect(make_scalar_int(usize_to_i32(
        out.quadrature_nodes,
        "quadrature_nodes",
    )?));
    let basis_meta = guard.protect(build_r_basis_metadata(&out.basis_metadata)?);
    let draw_prov = guard.protect(build_r_draw_provenance(&out.draw_provenance)?);
    let ex_zero = guard.protect(build_r_endpoint_state(&out.exact_zero)?);
    let ex_inf = guard.protect(build_r_endpoint_state(&out.exact_inf)?);
    let ex_inf_acc = guard.protect(make_scalar_bool(out.exact_inf.accepted));
    let ub_is_inf = guard.protect(make_scalar_bool(out.exact_inf.bound_is_extreme));

    let mut comp_items = Vec::with_capacity(out.component_details.len());
    for comp in &out.component_details {
        let mut cg = ProtectGuard::new();
        let t_lo = cg.protect(make_scalar_real(comp.t_lo));
        let t_hi = cg.protect(make_scalar_real(comp.t_hi));
        let hln = cg.protect(make_scalar_real(comp.h_lo_norm));
        let hhn = cg.protect(make_scalar_real(comp.h_hi_norm));
        let hlp = cg.protect(make_scalar_real(comp.h_lo_phys));
        let hhp = cg.protect(make_scalar_real(comp.h_hi_phys));
        let l0 = cg.protect(make_scalar_bool(comp.lower_is_zero));
        let lc = cg.protect(make_scalar_bool(comp.lower_closed));
        let ui = cg.protect(make_scalar_bool(comp.upper_is_inf));
        let uo = cg.protect(make_scalar_bool(comp.upper_inf_from_overflow));
        let uc = cg.protect(make_scalar_bool(comp.upper_closed));
        let item = guard.protect(make_named_list(&[
            ("t_lo", t_lo),
            ("t_hi", t_hi),
            ("h_lo_norm", hln),
            ("h_hi_norm", hhn),
            ("h_lo_phys", hlp),
            ("h_hi_phys", hhp),
            ("lower_is_zero", l0),
            ("lower_closed", lc),
            ("upper_is_inf", ui),
            ("upper_inf_from_overflow", uo),
            ("upper_closed", uc),
        ])?);
        comp_items.push(item);
    }
    let comp_details = guard.protect(make_unnamed_list(&comp_items)?);

    let trace_len = out.trace.len();
    let mut t_vec = Vec::with_capacity(trace_len);
    let mut hn_vec = Vec::with_capacity(trace_len);
    let mut hp_vec = Vec::with_capacity(trace_len);
    let mut exc_vec = Vec::with_capacity(trace_len);
    let mut b_vec = Vec::with_capacity(trace_len);
    let mut pv_vec = Vec::with_capacity(trace_len);
    let mut acc_vec = Vec::with_capacity(trace_len);
    let mut st_vec = Vec::with_capacity(trace_len);
    for e in &out.trace {
        t_vec.push(e.t);
        hn_vec.push(e.h_norm);
        hp_vec.push(e.h_phys);
        exc_vec.push(match e.exceedance_count {
            Some(c) => usize_to_i32(c, "exceedance_count")?,
            None => i32::MIN,
        });
        b_vec.push(usize_to_i32(e.b_draws, "b_draws")?);
        pv_vec.push(e.pvalue.unwrap_or(f64::NAN));
        acc_vec.push(e.accepted);
        st_vec.push(e.stage.as_str());
    }
    let tr_t = guard.protect(make_real_vec(&t_vec)?);
    let tr_hn = guard.protect(make_real_vec(&hn_vec)?);
    let tr_hp = guard.protect(make_real_vec(&hp_vec)?);
    let tr_exc = guard.protect(make_int_vec(&exc_vec)?);
    let tr_b = guard.protect(make_int_vec(&b_vec)?);
    let tr_pv = guard.protect(make_real_vec(&pv_vec)?);
    let tr_acc = guard.protect(make_bool_vec(&acc_vec)?);
    let tr_st = guard.protect(make_str_vec(&st_vec)?);
    let trace = guard.protect(make_named_list(&[
        ("t", tr_t),
        ("h_norm", tr_hn),
        ("h_phys", tr_hp),
        ("exceedance_count", tr_exc),
        ("b_draws", tr_b),
        ("pvalue", tr_pv),
        ("accepted", tr_acc),
        ("stage", tr_st),
    ])?);

    let mut bracket_items = Vec::with_capacity(out.brackets.len());
    for br in &out.brackets {
        let mut bg = ProtectGuard::new();
        let itl = bg.protect(make_scalar_real(br.initial_t_lo));
        let ith = bg.protect(make_scalar_real(br.initial_t_hi));
        let ftl = bg.protect(make_scalar_real(br.final_t_lo));
        let fth = bg.protect(make_scalar_real(br.final_t_hi));
        let hln = bg.protect(make_scalar_real(br.h_lo_norm));
        let hhn = bg.protect(make_scalar_real(br.h_hi_norm));
        let hlp = bg.protect(make_scalar_real(br.h_lo_phys));
        let hhp = bg.protect(make_scalar_real(br.h_hi_phys));
        let la = bg.protect(make_scalar_bool(br.left_accepted));
        let bs = bg.protect(make_scalar_int(usize_to_i32(
            br.bisection_steps,
            "bisection_steps",
        )?));
        let item = guard.protect(make_named_list(&[
            ("initial_t_lo", itl),
            ("initial_t_hi", ith),
            ("final_t_lo", ftl),
            ("final_t_hi", fth),
            ("h_lo_norm", hln),
            ("h_hi_norm", hhn),
            ("h_lo_phys", hlp),
            ("h_hi_phys", hhp),
            ("left_accepted", la),
            ("bisection_steps", bs),
        ])?);
        bracket_items.push(item);
    }
    let brackets = guard.protect(make_unnamed_list(&bracket_items)?);
    let adv_flags = guard.protect(make_scalar_real(f64::from(out.advisory_flags.0)));
    let adv_labels = guard.protect(make_str_vec(&out.advisory_flags.labels())?);

    make_named_list(&[
        ("hl_ci_lower", hl_ci_lower),
        ("hl_ci_upper", hl_ci_upper),
        ("max_dist", max_dist),
        ("pv_mat", pv_mat),
        ("hl_grid_ho", hl_grid_ho),
        ("components", components),
        ("tied", tied),
        ("all_directions", all_directions),
        ("status", status),
        ("level", level),
        ("distance_units", dist_units),
        ("quadrature_panels", panels),
        ("quadrature_nodes", nodes),
        ("basis_metadata", basis_meta),
        ("draw_provenance", draw_prov),
        ("exact_zero", ex_zero),
        ("exact_inf", ex_inf),
        ("exact_inf_accepted", ex_inf_acc),
        ("upper_bound_is_inf", ub_is_inf),
        ("component_details", comp_details),
        ("trace", trace),
        ("brackets", brackets),
        ("advisory_flags", adv_flags),
        ("advisories", adv_labels),
    ])
}

unsafe fn build_r_spur_hl_point_list(out: SpurHalfLifePointOutput) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let h0n = guard.protect(make_scalar_real(out.h0_norm));
    let h0p = guard.protect(make_scalar_real(out.h0_phys));
    let t0 = guard.protect(make_scalar_real(out.t0));
    let has_c = guard.protect(make_scalar_bool(out.has_count));
    let exc = opt_usize_sexp(&mut guard, out.exceedance_count, "exceedance_count")?;
    let bd = guard.protect(make_scalar_int(usize_to_i32(out.b_draws, "b_draws")?));
    let pval = guard.protect(make_scalar_real(out.pvalue));
    let acc = guard.protect(make_scalar_bool(out.accepted));
    let lvl = guard.protect(make_scalar_real(out.level));
    let diam = guard.protect(make_scalar_real(out.diameter));
    let du = guard.protect(make_scalar_str(out.distance_units.as_str())?);
    let qp = guard.protect(make_scalar_int(usize_to_i32(
        out.quadrature_panels,
        "quadrature_panels",
    )?));
    let qn = guard.protect(make_scalar_int(usize_to_i32(
        out.quadrature_nodes,
        "quadrature_nodes",
    )?));
    let bm = guard.protect(build_r_basis_metadata(&out.basis_metadata)?);
    let dp = guard.protect(build_r_draw_provenance(&out.draw_provenance)?);
    let br = guard.protect(make_scalar_str(out.bypass_reason.as_str())?);
    let af = guard.protect(make_scalar_real(f64::from(out.advisory_flags.0)));
    let al = guard.protect(make_str_vec(&out.advisory_flags.labels())?);
    make_named_list(&[
        ("h0_norm", h0n),
        ("h0_phys", h0p),
        ("t0", t0),
        ("has_count", has_c),
        ("exceedance_count", exc),
        ("b_draws", bd),
        ("pvalue", pval),
        ("accepted", acc),
        ("level", lvl),
        ("diameter", diam),
        ("distance_units", du),
        ("quadrature_panels", qp),
        ("quadrature_nodes", qn),
        ("basis_metadata", bm),
        ("draw_provenance", dp),
        ("bypass_reason", br),
        ("advisory_flags", af),
        ("advisories", al),
    ])
}

enum RSpurDraws {
    Seeded {
        seed: u32,
        b_inf: usize,
        b_tune: usize,
    },
    Supplied {
        inf: Vec<f64>,
        b_inf: usize,
        tune: Vec<f64>,
        b_tune: usize,
    },
}

impl RSpurDraws {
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
            Self::Supplied {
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

unsafe fn resolve_r_spur_draws(
    q: usize,
    nrep: Option<i32>,
    nrep_tune: Option<i32>,
    seed: Option<u32>,
    draws: SEXP,
    tuning_draws: SEXP,
) -> Result<RSpurDraws, String> {
    let draws_m = as_opt_f64_matrix(draws, "draws")?;
    let tune_m = as_opt_f64_matrix(tuning_draws, "tuning_draws")?;
    match (draws_m, tune_m) {
        (None, Some(_)) => Err("Supply both inference and tuning draws".to_string()),
        (Some(_), None) => Err("Diagnostics require a separate tuning draw block".to_string()),
        (None, None) => {
            let s = seed.ok_or_else(|| {
                "seed = NULL is unsupported in 0.6.0; supply an integer seed in [0, 2^32 - 1] or explicit draws".to_string()
            })?;
            let b_inf = match nrep {
                None => 100_000,
                Some(nr) if nr >= 1 => nr as usize,
                Some(_) => return Err("nrep must be a positive integer".to_string()),
            };
            let b_tune = match nrep_tune {
                None => b_inf,
                Some(nt) if nt >= 19 => nt as usize,
                Some(_) => return Err("nrep_tune must be an integer >= 19".to_string()),
            };
            Ok(RSpurDraws::Seeded {
                seed: s,
                b_inf,
                b_tune,
            })
        }
        (Some(d_m), Some(t_m)) => {
            if d_m.nrows != q {
                return Err("Inference draws must have q rows".to_string());
            }
            if let Some(nr) = nrep {
                if nr <= 0 || nr as usize != d_m.ncols {
                    return Err("nrep does not match supplied draws columns".to_string());
                }
            }
            if t_m.nrows != q {
                return Err("Tuning draws must have q rows".to_string());
            }
            if let Some(nt) = nrep_tune {
                if nt < 19 || nt as usize != t_m.ncols {
                    return Err("nrep_tune does not match supplied tuning_draws columns".to_string());
                }
            }
            Ok(RSpurDraws::Supplied {
                inf: col_major_to_row_major(d_m.data, q, d_m.ncols)?,
                b_inf: d_m.ncols,
                tune: col_major_to_row_major(t_m.data, q, t_m.ncols)?,
                b_tune: t_m.ncols,
            })
        }
    }
}

enum RHalfLifeDraws {
    Seeded { seed: u32, b: usize },
    Supplied { emat: Vec<f64>, b: usize },
}

impl RHalfLifeDraws {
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

unsafe fn resolve_r_halflife_draws(
    q: usize,
    nrep: Option<i32>,
    seed: Option<u32>,
    draws: SEXP,
) -> Result<RHalfLifeDraws, String> {
    match as_opt_f64_matrix(draws, "draws")? {
        None => {
            let s = seed.ok_or_else(|| {
                "seed = NULL is unsupported in 0.6.0; supply an integer seed in [0, 2^32 - 1] or explicit draws".to_string()
            })?;
            let b = match nrep {
                None => 100_000,
                Some(nr) if nr >= 1 => nr as usize,
                Some(_) => return Err("nrep must be a positive integer".to_string()),
            };
            Ok(RHalfLifeDraws::Seeded { seed: s, b })
        }
        Some(d_m) => {
            if d_m.nrows != q {
                return Err("Half-life draws must have q rows".to_string());
            }
            if let Some(nr) = nrep {
                if nr <= 0 || nr as usize != d_m.ncols {
                    return Err("nrep does not match supplied draws columns".to_string());
                }
            }
            Ok(RHalfLifeDraws::Supplied {
                emat: col_major_to_row_major(d_m.data, q, d_m.ncols)?,
                b: d_m.ncols,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_spur_test_r_impl(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    x_in: Option<SEXP>,
    q: SEXP,
    nrep: SEXP,
    nrep_tune: SEXP,
    seed: SEXP,
    draws: SEXP,
    tuning_draws: SEXP,
    nthreads: SEXP,
    is_i0: bool,
) -> Result<SEXP, ScpcError> {
    let coords = as_f64_matrix(coords, "coords")?;
    let latlong = as_bool(latlong, "latlong")?;
    let y = as_f64_matrix(y, "y")?;
    let q_i32 = as_i32(q, "q")?;
    let q_usize = usize::try_from(q_i32).map_err(|_| "q must be a positive integer".to_string())?;
    let nrep_opt = as_opt_i32(nrep, "nrep")?;
    let nrep_tune_opt = as_opt_i32(nrep_tune, "nrep_tune")?;
    let seed_opt = as_opt_uint32(seed, "seed")?;
    let nthreads_usize = parse_r_nthreads(as_opt_i32(nthreads, "nthreads")?)?;

    let n = coords.nrows;
    let d = coords.ncols;
    if y.nrows != n || y.ncols == 0 {
        return Err(format!(
            "Y dimensions ({} x {}) incompatible with coords rows n = {n}",
            y.nrows, y.ncols
        )
        .into());
    }
    let n_y = y.ncols;
    let metric = if latlong {
        Metric::GreatCircleLonLat
    } else {
        Metric::Euclidean
    };

    let coords_rm = col_major_to_row_major(coords.data, n, d)?;
    let y_rm = col_major_to_row_major(y.data, n, n_y)?;
    let r_draws = resolve_r_spur_draws(
        q_usize,
        nrep_opt,
        nrep_tune_opt,
        seed_opt,
        draws,
        tuning_draws,
    )?;
    let (x_rm, k_x) = match x_in {
        None => (None, 0usize),
        Some(xs) => {
            let xm = as_f64_matrix(xs, "x_in")?;
            if xm.nrows != n || xm.ncols == 0 {
                return Err(format!(
                    "X_in dimensions ({} x {}) incompatible with n = {n}",
                    xm.nrows, xm.ncols
                )
                .into());
            }
            let kx = xm.ncols;
            (Some(col_major_to_row_major(xm.data, n, kx)?), kx)
        }
    };

    let req = SpurV06Request {
        coords: &coords_rm,
        n,
        d,
        metric,
        y: &y_rm,
        n_y,
        x_in: x_rm.as_deref(),
        k_x,
        draws: r_draws.as_core(),
        q: q_usize,
        nthreads: nthreads_usize,
    };

    if is_i0 {
        let out = if req.x_in.is_some() {
            run_spur_i0_resid_v06(&req)
        } else {
            run_spur_i0_v06(&req)
        }?;
        Ok(build_r_spur_i0_list(out, n_y)?)
    } else {
        let out = if req.x_in.is_some() {
            run_spur_i1_resid_v06(&req)
        } else {
            run_spur_i1_v06(&req)
        }?;
        Ok(build_r_spur_i1_list(out)?)
    }
}

#[no_mangle]
pub unsafe extern "C" fn wrap__rust_build_info() -> SEXP {
    wrap_call(|| {
        let mut guard = ProtectGuard::new();
        let version = guard.protect(make_scalar_str(spatial_core::VERSION)?);
        let package_version = guard.protect(make_scalar_str(env!("CARGO_PKG_VERSION"))?);
        let spec_version = guard.protect(make_scalar_str(spatial_core::SPEC_VERSION)?);
        let profile_id = guard.protect(make_scalar_str(spatial_core::PROFILE_ID)?);
        let rng_id = guard.protect(make_scalar_str(spatial_core::RNG_ID)?);
        let precision = guard.protect(make_scalar_str("f64")?);
        let earth_circumference_m =
            guard.protect(make_scalar_real(spatial_core::EARTH_CIRCUMFERENCE_M));
        let os = guard.protect(make_scalar_str(std::env::consts::OS)?);
        let arch = guard.protect(make_scalar_str(std::env::consts::ARCH)?);
        let linalg_provider = guard.protect(make_scalar_str(spatial_core::linalg_provider())?);
        let accel = guard.protect(make_scalar_bool(
            spatial_core::threads::inherited_accelerate_state(),
        ));
        let scpc_api_version =
            guard.protect(make_scalar_int(spatial_core::SCPC_API_VERSION as i32));
        let spur_api_version =
            guard.protect(make_scalar_int(spatial_core::SPUR_API_VERSION as i32));

        Ok(make_named_list(&[
            ("version", version),
            ("package_version", package_version),
            ("spec_version", spec_version),
            ("profile_id", profile_id),
            ("rng_id", rng_id),
            ("precision", precision),
            ("earth_circumference_m", earth_circumference_m),
            ("os", os),
            ("arch", arch),
            ("linalg_provider", linalg_provider),
            ("inherited_accelerate_state", accel),
            ("scpc_api_version", scpc_api_version),
            ("spur_api_version", spur_api_version),
        ])?)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_spur_i0(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    q: SEXP,
    nrep: SEXP,
    nrep_tune: SEXP,
    seed: SEXP,
    draws: SEXP,
    tuning_draws: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        run_spur_test_r_impl(
            coords,
            latlong,
            y,
            None,
            q,
            nrep,
            nrep_tune,
            seed,
            draws,
            tuning_draws,
            nthreads,
            true,
        )
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_spur_i1(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    q: SEXP,
    nrep: SEXP,
    nrep_tune: SEXP,
    seed: SEXP,
    draws: SEXP,
    tuning_draws: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        run_spur_test_r_impl(
            coords,
            latlong,
            y,
            None,
            q,
            nrep,
            nrep_tune,
            seed,
            draws,
            tuning_draws,
            nthreads,
            false,
        )
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_spur_i0_resid(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    x_in: SEXP,
    q: SEXP,
    nrep: SEXP,
    nrep_tune: SEXP,
    seed: SEXP,
    draws: SEXP,
    tuning_draws: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        run_spur_test_r_impl(
            coords,
            latlong,
            y,
            Some(x_in),
            q,
            nrep,
            nrep_tune,
            seed,
            draws,
            tuning_draws,
            nthreads,
            true,
        )
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_spur_i1_resid(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    x_in: SEXP,
    q: SEXP,
    nrep: SEXP,
    nrep_tune: SEXP,
    seed: SEXP,
    draws: SEXP,
    tuning_draws: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        run_spur_test_r_impl(
            coords,
            latlong,
            y,
            Some(x_in),
            q,
            nrep,
            nrep_tune,
            seed,
            draws,
            tuning_draws,
            nthreads,
            false,
        )
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_spur_halflife(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    q: SEXP,
    nrep: SEXP,
    seed: SEXP,
    draws: SEXP,
    level: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        let coords = as_f64_matrix(coords, "coords")?;
        let latlong = as_bool(latlong, "latlong")?;
        let y_slice = as_f64_slice(y, "y")?;
        let q_i32 = as_i32(q, "q")?;
        let q_usize = usize::try_from(q_i32).map_err(|_| "q must be a positive integer".to_string())?;
        let nrep_opt = as_opt_i32(nrep, "nrep")?;
        let seed_opt = as_opt_uint32(seed, "seed")?;
        let level = as_f64(level, "level")?;
        let nthreads_usize = parse_r_nthreads(as_opt_i32(nthreads, "nthreads")?)?;

        let n = coords.nrows;
        let d = coords.ncols;
        if y_slice.len() != n {
            return Err(format!(
                "y length {} does not match coords rows n = {n}",
                y_slice.len()
            )
            .into());
        }
        let metric = if latlong {
            Metric::GreatCircleLonLat
        } else {
            Metric::Euclidean
        };
        let coords_rm = col_major_to_row_major(coords.data, n, d)?;
        let r_draws = resolve_r_halflife_draws(q_usize, nrep_opt, seed_opt, draws)?;
        let out = run_spur_halflife_v06(&SpurHalfLifeV06Request {
            coords: &coords_rm,
            n,
            d,
            metric,
            y: y_slice,
            draws: r_draws.as_core(),
            q: q_usize,
            level,
            nthreads: nthreads_usize,
        })?;
        Ok(build_r_spur_hl_list(out)?)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_spur_halflife_point(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    q: SEXP,
    nrep: SEXP,
    seed: SEXP,
    draws: SEXP,
    h0: SEXP,
    normdist: SEXP,
    level: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        let coords = as_f64_matrix(coords, "coords")?;
        let latlong = as_bool(latlong, "latlong")?;
        let y_slice = as_f64_slice(y, "y")?;
        let q_i32 = as_i32(q, "q")?;
        let q_usize = usize::try_from(q_i32).map_err(|_| "q must be a positive integer".to_string())?;
        let nrep_opt = as_opt_i32(nrep, "nrep")?;
        let seed_opt = as_opt_uint32(seed, "seed")?;
        let h0_val = as_f64(h0, "h0")?;
        let normdist = as_bool(normdist, "normdist")?;
        let level = as_f64(level, "level")?;
        let nthreads_usize = parse_r_nthreads(as_opt_i32(nthreads, "nthreads")?)?;

        let n = coords.nrows;
        let d = coords.ncols;
        if y_slice.len() != n {
            return Err(format!(
                "y length {} does not match coords rows n = {n}",
                y_slice.len()
            )
            .into());
        }
        let metric = if latlong {
            Metric::GreatCircleLonLat
        } else {
            Metric::Euclidean
        };
        let coords_rm = col_major_to_row_major(coords.data, n, d)?;
        let r_draws = resolve_r_halflife_draws(q_usize, nrep_opt, seed_opt, draws)?;
        let out = run_spur_halflife_point_in_units(
            &SpurHalfLifePointRequest {
                coords: &coords_rm,
                n,
                d,
                metric,
                y: y_slice,
                draws: r_draws.as_core(),
                q: q_usize,
                h0_norm: h0_val,
                level,
                nthreads: nthreads_usize,
            },
            normdist,
        )?;
        Ok(build_r_spur_hl_point_list(out)?)
    })
}

#[no_mangle]
pub unsafe extern "C" fn wrap__rust_run_spur_transform(
    kind: SEXP,
    n: SEXP,
    y: SEXP,
    coords: SEXP,
    latlong: SEXP,
    radius: SEXP,
    cluster_id: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        let kind = as_str(kind, "kind")?;
        let n = as_i32(n, "n")?;
        let n_usize = usize::try_from(n)
            .map_err(|_| "transform requires a nonnegative sample size".to_string())?;
        let y = as_f64_matrix(y, "y")?;
        let coords_opt = as_opt_f64_matrix(coords, "coords")?;
        let latlong = as_bool(latlong, "latlong")?;
        let radius_opt = as_opt_f64(radius, "radius")?;
        let cluster_slice = as_opt_i32_slice(cluster_id, "cluster_id")?;
        let nthreads_usize = parse_r_nthreads(as_opt_i32(nthreads, "nthreads")?)?;

        let tr_kind = match kind {
            "nn" => SpurTransformKind::Nn,
            "iso" => {
                let r = radius_opt.ok_or_else(|| "iso transform requires radius".to_string())?;
                SpurTransformKind::Iso { radius: r }
            }
            "cluster" => SpurTransformKind::Cluster,
            "lbmgls" => SpurTransformKind::LbmGls,
            other => {
                return Err(format!(
                    "unknown transform kind '{other}' (expected nn, iso, cluster, or lbmgls)"
                )
                .into());
            }
        };

        let (coords_rm, d, metric) = match coords_opt {
            None => (None, 0usize, Metric::Euclidean),
            Some(cm) => {
                if cm.nrows != n_usize {
                    return Err(format!(
                        "coords rows {} does not match expected n = {n_usize}",
                        cm.nrows
                    )
                    .into());
                }
                let dc = cm.ncols;
                let met = if latlong {
                    Metric::GreatCircleLonLat
                } else {
                    Metric::Euclidean
                };
                (Some(col_major_to_row_major(cm.data, n_usize, dc)?), dc, met)
            }
        };

        let cluster_vec = parse_r_index_slice(cluster_slice, n_usize, "cluster_id", "observations")?;
        let n_y = y.ncols;
        if y.nrows != n_usize || n_y == 0 {
            return Err(format!(
                "Y dimensions ({} x {n_y}) incompatible with n = {n_usize}",
                y.nrows
            )
            .into());
        }
        let y_rm = col_major_to_row_major(y.data, n_usize, n_y)?;

        let out = run_spur_transform_detailed(&SpurTransformRequest {
            coords: coords_rm.as_deref(),
            n: n_usize,
            d,
            metric,
            kind: tr_kind,
            cluster_id: cluster_vec.as_deref(),
            y: &y_rm,
            n_y,
            nthreads: nthreads_usize,
        })?;

        let mut guard = ProtectGuard::new();
        let transformed =
            guard.protect(make_real_matrix_col_major_from_row_major(&out.values, n_usize, n_y)?);
        let rank_sexp = opt_usize_sexp(&mut guard, out.whitening_rank, "whitening_rank")?;
        let isolated = guard.protect(make_int_vec(&usize_slice_to_i32(
            &out.isolated_rows,
            "isolated_rows",
            true,
        )?)?);
        Ok(make_named_list(&[
            ("transformed", transformed),
            ("whitening_rank", rank_sexp),
            ("isolated_rows", isolated),
        ])?)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_spur_pipeline(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    x_in: SEXP,
    q: SEXP,
    nrep: SEXP,
    nrep_tune: SEXP,
    seed: SEXP,
    draws: SEXP,
    tuning_draws: SEXP,
    transform_vars: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        let coords = as_f64_matrix(coords, "coords")?;
        let latlong = as_bool(latlong, "latlong")?;
        let y_slice = as_f64_slice(y, "y")?;
        let x_in = as_f64_matrix(x_in, "x_in")?;
        let q_i32 = as_i32(q, "q")?;
        let q_usize = usize::try_from(q_i32).map_err(|_| "q must be a positive integer".to_string())?;
        let nrep_opt = as_opt_i32(nrep, "nrep")?;
        let nrep_tune_opt = as_opt_i32(nrep_tune, "nrep_tune")?;
        let seed_opt = as_opt_uint32(seed, "seed")?;
        let transform_vars = as_f64_matrix(transform_vars, "transform_vars")?;
        let nthreads_usize = parse_r_nthreads(as_opt_i32(nthreads, "nthreads")?)?;

        let n = coords.nrows;
        let d = coords.ncols;
        if y_slice.len() != n {
            return Err(format!(
                "y length {} does not match coords rows n = {n}",
                y_slice.len()
            )
            .into());
        }
        if x_in.nrows != n || x_in.ncols == 0 {
            return Err(format!(
                "X_in dimensions ({} x {}) incompatible with n = {n}",
                x_in.nrows, x_in.ncols
            )
            .into());
        }
        if transform_vars.nrows != n || transform_vars.ncols == 0 {
            return Err(format!(
                "transform_vars dimensions ({} x {}) incompatible with n = {n}",
                transform_vars.nrows, transform_vars.ncols
            )
            .into());
        }
        let k_x = x_in.ncols;
        let n_tr = transform_vars.ncols;
        let metric = if latlong {
            Metric::GreatCircleLonLat
        } else {
            Metric::Euclidean
        };

        let coords_rm = col_major_to_row_major(coords.data, n, d)?;
        let x_rm = col_major_to_row_major(x_in.data, n, k_x)?;
        let r_draws = resolve_r_spur_draws(
            q_usize,
            nrep_opt,
            nrep_tune_opt,
            seed_opt,
            draws,
            tuning_draws,
        )?;
        let tr_rm = col_major_to_row_major(transform_vars.data, n, n_tr)?;

        let out = run_spur_pipeline_v06(&SpurPipelineV06Request {
            coords: &coords_rm,
            n,
            d,
            metric,
            y: y_slice,
            x_in: &x_rm,
            k_x,
            draws: r_draws.as_core(),
            q: q_usize,
            transform_vars: &tr_rm,
            n_transform_vars: n_tr,
            nthreads: nthreads_usize,
        })?;

        let mut guard = ProtectGuard::new();
        let i0 = guard.protect(build_r_spur_i0_list(out.i0, 1)?);
        let i1 = guard.protect(build_r_spur_i1_list(out.i1)?);
        let i0resid = guard.protect(build_r_spur_i0_list(out.i0resid, 1)?);
        let i1resid = guard.protect(build_r_spur_i1_list(out.i1resid)?);
        let tr_mat = guard.protect(make_real_matrix_col_major_from_row_major(
            &out.transformed_vars,
            n,
            n_tr,
        )?);
        let rank_sexp = guard.protect(make_scalar_int(usize_to_i32(
            out.whitening_rank,
            "whitening_rank",
        )?));
        Ok(make_named_list(&[
            ("i0", i0),
            ("i1", i1),
            ("i0resid", i0resid),
            ("i1resid", i1resid),
            ("transformed_vars", tr_mat),
            ("whitening_rank", rank_sexp),
        ])?)
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn wrap__rust_run_model_scpc(
    coords: SEXP,
    latlong: SEXP,
    avc: SEXP,
    cvs: SEXP,
    coef: SEXP,
    scores: SEXP,
    bread: SEXP,
    design: SEXP,
    instruments: SEXP,
    cluster_id: SEXP,
    fe_id: SEXP,
    nthreads: SEXP,
    inference: SEXP,
    method: SEXP,
    seed: SEXP,
    landmarks: SEXP,
    samples: SEXP,
    cv_tolerance: SEXP,
    residualizer: SEXP,
) -> SEXP {
    wrap_call(|| {
        let coords = as_f64_matrix(coords, "coords")?;
        let latlong = as_bool(latlong, "latlong")?;
        let avc = as_f64(avc, "avc")?;
        let cvs = as_bool(cvs, "cvs")?;
        let coefficients = as_f64_slice(coef, "coef")?;
        let scores = as_f64_matrix(scores, "scores")?;
        let bread = as_f64_matrix(bread, "bread")?;
        let design = as_opt_f64_matrix(design, "design")?;
        let instruments = as_opt_f64_matrix(instruments, "instruments")?;
        let cluster_slice = as_opt_i32_slice(cluster_id, "cluster_id")?;
        let fe_slice = as_opt_i32_slice(fe_id, "fe_id")?;
        let nthreads = as_opt_i32(nthreads, "nthreads")?;
        let inference = as_str(inference, "inference")?;
        let method = as_str(method, "method")?;
        let seed = as_opt_f64(seed, "seed")?;
        let landmarks = as_i32(landmarks, "landmarks")?;
        let samples = as_i32(samples, "samples")?;
        let cv_tolerance = as_f64(cv_tolerance, "cv_tolerance")?;
        let residualizer_fn = as_opt_function(residualizer, "residualizer")?;

        let n = coords.nrows;
        let d = coords.ncols;
        let p = scores.ncols;
        let k = coefficients.len();
        if bread.nrows != k || bread.ncols != p {
            return Err("score or bread dimensions do not match the model".into());
        }
        let cluster = parse_r_index_slice(cluster_slice, n, "cluster_id", "clusters")?;
        let n_obs = cluster.as_ref().map_or(n, Vec::len);
        if scores.nrows != n_obs {
            return Err("scores must have one row per observation".into());
        }
        let fe = parse_r_index_slice(fe_slice, n_obs, "fe_id", "observations")?;
        let read_design =
            |matrix: Option<crate::r_ffi::RealMatrixView<'_>>| -> Result<(Option<Vec<f64>>, usize), String> {
                match matrix {
                    None => Ok((None, 0)),
                    Some(m) => {
                        if m.nrows != n_obs {
                            return Err(
                                "a model matrix has the wrong number of observations".to_string()
                            );
                        }
                        Ok((Some(col_major_to_row_major(m.data, n_obs, m.ncols)?), m.ncols))
                    }
                }
            };
        let (x, design_cols) = read_design(design)?;
        let (z, instrument_cols) = read_design(instruments)?;
        if !cv_tolerance.is_finite() || cv_tolerance <= 0.0 {
            return Err("cv_tolerance must be finite and strictly positive".into());
        }
        let seed = match seed {
            None => None,
            Some(s) if (0.0..4_294_967_296.0).contains(&s) && s.fract() == 0.0 => Some(s as u32),
            _ => return Err("seed must be an integer in [0, 2^32)".into()),
        };
        let inference = match inference {
            "conditional_ols" => ScpcInference::ConditionalOls,
            "conditional_2sls" => ScpcInference::ConditionalTwoStageLeastSquares,
            "unconditional" => ScpcInference::Unconditional,
            _ => return Err("unknown SCPC inference procedure".into()),
        };
        let geometry = match (method, seed) {
            ("exact", None) => ScpcGeometry::Exact,
            ("nystrom", Some(seed)) if landmarks >= 2 && samples >= 1 => ScpcGeometry::Nystrom {
                seed,
                landmarks: landmarks as usize,
                samples: samples as usize,
            },
            _ => return Err("invalid SCPC method or approximation settings".into()),
        };
        let coord_data = col_major_to_row_major(coords.data, n, d)?;
        let obs_scores = col_major_to_row_major(scores.data, n_obs, p)?;
        let bread_rows = col_major_to_row_major(bread.data, k, p)?;
        let model = ScpcPreparation {
            n_sites: n,
            n_obs,
            n_scores: p,
            coefficients,
            bread: &bread_rows,
            scores: &obs_scores,
            design: x.as_deref(),
            design_cols,
            instruments: z.as_deref(),
            instrument_cols,
            direction_design: None,
            cluster_ids: cluster.as_deref(),
            fixed_effects: fe.as_deref(),
        };
        let project = |values: &mut [f64], width| {
            let func = residualizer_fn.expect("validated callback");
            let projected = call_residualizer(func, values, n_obs, width).map_err(|error| {
                spatial_core::CoreError::invalid_input("fixed-effect projection failed")
                    .with_message(format!("Fixed-effect projection failed: {error}"))
            })?;
            values.copy_from_slice(&projected);
            Ok(())
        };
        let out = run_fitted_scpc(
            model,
            &coord_data,
            d,
            if latlong {
                Metric::GreatCircleLonLat
            } else {
                Metric::Euclidean
            },
            ScpcOptions {
                avc,
                cvs,
                nthreads: parse_r_nthreads(nthreads)?,
                geometry,
                inference,
                cv_tolerance,
            },
            true,
            residualizer_fn.map(|_| &project as &spatial_core::Residualize<'_>),
        )?;
        Ok(build_r_scpc_list(out, n, k)?)
    })
}
