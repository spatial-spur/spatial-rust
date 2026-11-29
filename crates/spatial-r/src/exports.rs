use std::panic::{catch_unwind, AssertUnwindSafe};

use spatial_core::{
    run_fitted_scpc, run_spur_halflife, run_spur_halflife_point_in_units, run_spur_i0,
    run_spur_i0_resid, run_spur_i1, run_spur_i1_resid, run_spur_pipeline,
    run_spur_transform_detailed, BasisMetadata, DecayMeshSummary, DistanceUnits, DrawProvenance,
    HalfLifeBracket, HalfLifeComponent, HalfLifeDraws, HalfLifeEndpointState, Metric, ScpcGeometry,
    ScpcInference, ScpcOptions, ScpcOutput, ScpcPreparation, SpurDraws, SpurHalfLifeOutput,
    SpurHalfLifePointOutput, SpurHalfLifePointRequest, SpurHalfLifeRequest, SpurI0Output,
    SpurI1Output, SpurPipelineRequest, SpurRequest, SpurTransformKind, SpurTransformRequest,
};

use crate::r_ffi::{
    as_bool, as_f64, as_f64_matrix, as_f64_slice, as_i32, as_opt_f64, as_opt_f64_matrix,
    as_opt_function, as_opt_i32, as_opt_i32_slice, as_opt_uint32, as_str, call_residualizer,
    has_unwound, make_bool_vec, make_error_obj, make_int_matrix_col_major_from_row_major,
    make_int_vec, make_named_list, make_real_matrix_col_major_from_row_major, make_real_vec,
    make_scalar_bool, make_scalar_int, make_scalar_real, make_scalar_str, make_str_vec,
    make_unnamed_list, r_nil, ProtectGuard, SEXP,
};
use crate::{col_major_to_row_major, parse_r_index_slice, parse_r_nthreads, ScpcError};

unsafe fn wrap_call(body: impl FnOnce() -> Result<SEXP, ScpcError>) -> SEXP {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(res)) if !has_unwound() => res,
        Ok(Ok(_)) => r_nil(),
        Ok(Err(err)) if !has_unwound() => make_error_obj(&err.message, err.class),
        Ok(Err(_)) => r_nil(),
        Err(_) if !has_unwound() => make_error_obj("native spatial Rust call panicked", None),
        Err(_) => r_nil(),
    }
}

fn metric_from_latlong(latlong: bool) -> Metric {
    if latlong {
        Metric::GreatCircleLonLat
    } else {
        Metric::Euclidean
    }
}

fn distance_units_from_latlong(latlong: bool) -> &'static str {
    if latlong {
        DistanceUnits::Meters
    } else {
        DistanceUnits::InputUnits
    }
    .as_str()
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

fn opt_usize_slice_to_i32(
    values: &Option<Vec<usize>>,
    len_if_none: usize,
    label: &str,
) -> Result<Vec<i32>, String> {
    match values {
        Some(v) => usize_slice_to_i32(v, label, false),
        None => Ok(vec![i32::MIN; len_if_none]),
    }
}

struct RListBuilder {
    guard: ProtectGuard,
    items: Vec<(&'static str, SEXP)>,
    err: Option<String>,
}

impl RListBuilder {
    unsafe fn new() -> Self {
        Self {
            guard: ProtectGuard::new(),
            items: Vec::new(),
            err: None,
        }
    }
    unsafe fn push(&mut self, key: &'static str, sexp: SEXP) -> SEXP {
        if self.err.is_some() || has_unwound() {
            return r_nil();
        }
        match self.guard.protect(sexp) {
            Ok(p) => {
                self.items.push((key, p));
                p
            }
            Err(e) => {
                self.err = Some(e);
                r_nil()
            }
        }
    }
    unsafe fn real(&mut self, key: &'static str, v: f64) -> SEXP {
        if self.err.is_some() || has_unwound() {
            return r_nil();
        }
        match make_scalar_real(v) {
            Ok(s) => self.push(key, s),
            Err(e) => {
                self.err = Some(e);
                r_nil()
            }
        }
    }
    unsafe fn bool(&mut self, key: &'static str, v: bool) {
        if self.err.is_some() || has_unwound() {
            return;
        }
        match make_scalar_bool(v) {
            Ok(s) => {
                self.push(key, s);
            }
            Err(e) => self.err = Some(e),
        }
    }
    unsafe fn int(&mut self, key: &'static str, v: i32) {
        if self.err.is_some() || has_unwound() {
            return;
        }
        match make_scalar_int(v) {
            Ok(s) => {
                self.push(key, s);
            }
            Err(e) => self.err = Some(e),
        }
    }
    unsafe fn usize(&mut self, key: &'static str, v: usize) -> Result<(), String> {
        self.int(key, usize_to_i32(v, key)?);
        self.check_err()
    }
    unsafe fn str(&mut self, key: &'static str, v: &str) -> Result<(), String> {
        self.push(key, make_scalar_str(v)?);
        self.check_err()
    }
    unsafe fn real_vec(&mut self, key: &'static str, v: &[f64]) -> Result<(), String> {
        self.push(key, make_real_vec(v)?);
        self.check_err()
    }
    unsafe fn bool_vec(&mut self, key: &'static str, v: &[bool]) -> Result<(), String> {
        self.push(key, make_bool_vec(v)?);
        self.check_err()
    }
    unsafe fn int_vec(&mut self, key: &'static str, v: &[i32]) -> Result<(), String> {
        self.push(key, make_int_vec(v)?);
        self.check_err()
    }
    unsafe fn str_vec(&mut self, key: &'static str, v: &[&str]) -> Result<(), String> {
        self.push(key, make_str_vec(v)?);
        self.check_err()
    }
    unsafe fn real_mat(
        &mut self,
        key: &'static str,
        v: &[f64],
        r: usize,
        c: usize,
    ) -> Result<(), String> {
        self.push(key, make_real_matrix_col_major_from_row_major(v, r, c)?);
        self.check_err()
    }
    unsafe fn opt_usize(&mut self, key: &'static str, v: Option<usize>) -> Result<(), String> {
        if let Some(n) = v {
            self.usize(key, n)?;
        } else {
            self.items.push((key, r_nil()));
        }
        self.check_err()
    }
    unsafe fn opt_f64(&mut self, key: &'static str, v: Option<f64>) -> SEXP {
        if let Some(x) = v {
            self.real(key, x)
        } else {
            self.items.push((key, r_nil()));
            r_nil()
        }
    }
    unsafe fn opt_bool(&mut self, key: &'static str, v: Option<bool>) {
        if let Some(b) = v {
            self.bool(key, b);
        } else {
            self.items.push((key, r_nil()));
        }
    }
    unsafe fn check_err(&self) -> Result<(), String> {
        if let Some(ref e) = self.err {
            return Err(e.clone());
        }
        if has_unwound() {
            return Err("R execution unwound".to_string());
        }
        Ok(())
    }
    unsafe fn finish(self) -> Result<SEXP, String> {
        self.check_err()?;
        make_named_list(&self.items)
    }
}

unsafe fn build_r_basis_metadata(meta: &BasisMetadata) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.str("kind", meta.kind.as_str())?;
    b.usize("q_requested", meta.q_requested)?;
    b.usize("q_effective", meta.q_effective)?;
    b.usize("positive_rank_lower_bound", meta.positive_rank_lower_bound)?;
    b.opt_usize("total_positive_rank", meta.total_positive_rank)?;
    b.opt_bool(
        "all_positive_directions_used",
        meta.all_positive_directions_used,
    );
    b.usize("retained_tie_count", meta.retained_tie_count)?;
    b.finish()
}

unsafe fn build_r_draw_provenance(prov: &DrawProvenance) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.bool("source_is_seeded", prov.source_is_seeded);
    b.opt_f64("seed", prov.seed.map(f64::from));
    b.usize("b_inference", prov.b_inference)?;
    b.opt_usize("b_tuning", prov.b_tuning)?;
    if prov.source_is_seeded {
        b.str("rng_id", spatial_core::RNG_ID)?;
    } else {
        b.items.push(("rng_id", r_nil()));
    }
    b.finish()
}

unsafe fn build_r_mesh_summary(s: &DecayMeshSummary) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.str("calibration_status", s.calibration_status.as_str())?;
    if let Some(cal) = s.calibration {
        let mut diagnostics = RListBuilder::new();
        diagnostics.real("achieved_avc", cal.achieved_avc);
        diagnostics.real("residual", cal.residual);
        diagnostics.real_vec("bracket_norm", &cal.bracket_norm)?;
        diagnostics.usize("iterations", cal.iterations)?;
        diagnostics.str("criterion", cal.criterion.as_str())?;
        b.push("calibration", diagnostics.finish()?);
    } else {
        b.items.push(("calibration", r_nil()));
    }
    b.real("target_correlation", s.target_correlation);
    b.real("colocation_fraction", s.colocation_fraction);
    b.real("d_min_norm", s.d_min_norm);
    b.real("diameter", s.diameter);
    b.str("distance_units", s.distance_units.as_str())?;
    b.str("rate_units", s.rate_units.as_str())?;
    b.opt_f64("c0_norm", s.c0_norm);
    b.opt_f64("c0_phys", s.c0_phys);
    b.opt_f64("c_end_norm", s.c_end_norm);
    b.opt_f64("c_end_phys", s.c_end_phys);
    b.usize("n_finite_points", s.n_finite_points)?;
    b.bool("include_exact_limit", s.include_exact_limit);
    b.finish()
}

unsafe fn build_r_endpoint_state(ep: &HalfLifeEndpointState) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.bool("evaluated", ep.evaluated);
    b.str("bypass_reason", ep.bypass_reason.as_str())?;
    b.bool("has_count", ep.has_count);
    b.opt_usize("exceedance_count", ep.exceedance_count)?;
    b.usize("b_draws", ep.b_draws)?;
    b.opt_f64("pvalue", ep.pvalue);
    b.bool("accepted", ep.accepted);
    b.bool("bound_is_extreme", ep.bound_is_extreme);
    b.bool("inf_from_overflow", ep.inf_from_overflow);
    b.bool("endpoint_closed", ep.endpoint_closed);
    b.finish()
}

unsafe fn build_r_scpc_list(out: ScpcOutput, n: usize, k_use: usize) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.real_mat("scpcstats", &out.scpcstats, k_use, 6)?;
    match out.scpccvs {
        Some(ref cvs_rm) => b.real_mat("scpccvs", cvs_rm, k_use, 4)?,
        None => b.items.push(("scpccvs", r_nil())),
    }
    b.real_mat("wfin", &out.wfin, n, out.q + 1)?;
    b.real("c0", out.c0);
    let cmax = b.real("cmax", out.cmax);
    b.items.push(("c_end", cmax));
    b.real("cvfin", out.cvfin);
    b.real_vec("critical_95", &out.critical_95)?;
    b.real("distance_scale", out.distance_scale);
    b.usize("q", out.q)?;
    b.bool("tied", out.tied);
    b.real("diameter", out.diameter);
    b.real("c0_norm", out.c0_norm);
    b.real("c_end_norm", out.c_end_norm);
    b.real("colocation_fraction", out.colocation_fraction);
    b.real("d_min_norm", out.d_min_norm);
    b.str("distance_units", out.distance_units.as_str())?;
    b.str("rate_units", out.rate_units.as_str())?;
    b.real_vec("mesh_rates_norm", &out.mesh_rates_norm)?;
    b.real_vec("mesh_rates_phys", &out.mesh_rates_phys)?;
    b.str("calibration_status", out.calibration_status.as_str())?;
    b.push(
        "basis_metadata",
        build_r_basis_metadata(&out.basis_metadata)?,
    );
    b.push("mesh_summary", build_r_mesh_summary(&out.mesh_summary)?);
    b.real("advisory_flags", f64::from(out.advisory_flags.0));
    b.str_vec("advisories", &out.advisory_flags.labels())?;
    b.bool_vec("reject_95", &out.reject_95)?;
    b.real_vec("cv_loc_bracket", &out.cv_loc_bracket)?;
    b.usize("worst_mesh_index_loc", out.worst_mesh_index_loc + 1)?;
    b.int_vec(
        "worst_mesh_index_coef",
        &usize_slice_to_i32(&out.worst_mesh_index_coef, "worst_mesh_index_coef", true)?,
    )?;
    b.finish()
}

macro_rules! push_r_spur_common {
    ($b:expr, $out:expr, $du:expr, $ru:expr, $diam:expr) => {{
        let lr = $b.push("LR", make_real_vec(&$out.lr)?);
        $b.items.push(("lr", lr));
        $b.real_vec("pvalue", &$out.pvalue)?;
        let ha = $b.real("ha_parm", $out.ha_param);
        $b.items.push(("ha_param", ha));
        let btp = $b.opt_f64("best_tuning_power", $out.best_tuning_power);
        $b.items.push(("reference_tuning_power", btp));
        $b.bool("tied", $out.tied);
        $b.bool("all_directions", $out.all_directions);
        $b.bool_vec("reject_10", &$out.reject_10)?;
        $b.bool_vec("reject_05", &$out.reject_05)?;
        $b.bool_vec("reject_01", &$out.reject_01)?;
        $b.real("alternative_strength", $out.alternative_strength);
        $b.str("calibration_status", $out.calibration_status.as_str())?;
        $b.str("tuning_status", $out.tuning_status.as_str())?;
        $b.usize(
            "tuning_candidates_evaluated",
            $out.tuning_candidates_evaluated,
        )?;
        let mut rm = Vec::with_capacity($out.tuning_evaluations.len() * 2);
        for &(param, power) in &$out.tuning_evaluations {
            rm.push(param);
            rm.push(power);
        }
        $b.real_mat("tuning_evaluations", &rm, $out.tuning_evaluations.len(), 2)?;
        $b.push(
            "basis_metadata",
            build_r_basis_metadata(&$out.basis_metadata)?,
        );
        $b.push(
            "draw_provenance",
            build_r_draw_provenance(&$out.draw_provenance)?,
        );
        $b.real("diameter", $diam);
        $b.str("distance_units", $du.as_str())?;
        $b.str("rate_units", $ru.as_str())?;
        $b.real("advisory_flags", f64::from($out.advisory_flags.0));
        $b.str_vec("advisories", &$out.advisory_flags.labels())?;
    }};
}

unsafe fn build_r_spur_i0_list(out: SpurI0Output, n_y: usize) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    let n_rho = out.rho_grid.len();
    push_r_spur_common!(
        b,
        out,
        out.mesh_summary.distance_units,
        out.mesh_summary.rate_units,
        out.mesh_summary.diameter
    );
    b.real_vec("cvalue", &out.cvalue)?;
    b.real_mat("cvalue_mat", &out.cvalue_mat, n_rho, 3)?;
    b.real_mat("pvalue_mat", &out.pvalue_mat, n_rho, n_y)?;
    b.real_vec("rho_grid", &out.rho_grid)?;
    b.real_vec("mesh_rates_norm", &out.mesh_rates_norm)?;
    b.real_vec("mesh_rates_phys", &out.mesh_rates_phys)?;
    b.bool_vec("mesh_is_exact_limit", &out.mesh_is_exact_limit)?;
    b.push(
        "mesh_exceedances",
        make_int_matrix_col_major_from_row_major(
            &opt_usize_slice_to_i32(&out.mesh_exceedances, n_rho * n_y, "mesh_exceedances")?,
            n_rho,
            n_y,
        )?,
    );
    b.int_vec(
        "max_exceedance_count",
        &opt_usize_slice_to_i32(&out.max_exceedance_count, n_y, "max_exceedance_count")?,
    )?;
    b.int_vec(
        "worst_mesh_index",
        &usize_slice_to_i32(&out.worst_mesh_index, "worst_mesh_index", true)?,
    )?;
    b.real("reference_c_star_norm", out.reference_c_star_norm);
    b.real("reference_c_star_phys", out.reference_c_star_phys);
    b.bool("reference_is_exact_limit", out.reference_is_exact_limit);
    b.push("mesh_summary", build_r_mesh_summary(&out.mesh_summary)?);
    b.finish()
}

unsafe fn build_r_spur_i1_list(out: SpurI1Output) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    push_r_spur_common!(b, out, out.distance_units, out.rate_units, out.diameter);
    let cv = b.push("cv_vec", make_real_vec(&out.cvalue)?);
    b.items.push(("cvalue", cv));
    b.int_vec(
        "exceedance_count",
        &opt_usize_slice_to_i32(&out.exceedance_count, out.lr.len(), "exceedance_count")?,
    )?;
    b.real("c_ref_norm", out.c_ref_norm);
    b.real("c_ref_phys", out.c_ref_phys);
    b.real("c_a_norm", out.c_a_norm);
    b.real("c_a_phys", out.c_a_phys);
    b.opt_f64("achieved_avc", out.achieved_avc);
    b.bool("alternative_is_exact_limit", out.alternative_is_exact_limit);
    b.finish()
}

unsafe fn build_r_hl_component(comp: &HalfLifeComponent) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.real("t_lo", comp.t_lo);
    b.real("t_hi", comp.t_hi);
    b.real("h_lo_norm", comp.h_lo_norm);
    b.real("h_hi_norm", comp.h_hi_norm);
    b.real("h_lo_phys", comp.h_lo_phys);
    b.real("h_hi_phys", comp.h_hi_phys);
    b.bool("lower_is_zero", comp.lower_is_zero);
    b.bool("lower_closed", comp.lower_closed);
    b.bool("upper_is_inf", comp.upper_is_inf);
    b.bool("upper_inf_from_overflow", comp.upper_inf_from_overflow);
    b.bool("upper_closed", comp.upper_closed);
    b.finish()
}

unsafe fn build_r_hl_bracket(br: &HalfLifeBracket) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.real("initial_t_lo", br.initial_t_lo);
    b.real("initial_t_hi", br.initial_t_hi);
    b.real("final_t_lo", br.final_t_lo);
    b.real("final_t_hi", br.final_t_hi);
    b.real("h_lo_norm", br.h_lo_norm);
    b.real("h_hi_norm", br.h_hi_norm);
    b.real("h_lo_phys", br.h_lo_phys);
    b.real("h_hi_phys", br.h_hi_phys);
    b.bool("left_accepted", br.left_accepted);
    b.usize("bisection_steps", br.bisection_steps)?;
    b.finish()
}

unsafe fn build_r_spur_hl_list(out: SpurHalfLifeOutput, normdist: bool) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    let comp_bounds = out.component_bounds(normdist);
    let (ci_lower, ci_upper) = comp_bounds.first().map_or((f64::NAN, f64::NAN), |c| {
        (c[0], comp_bounds.last().unwrap()[1])
    });
    let n_components = comp_bounds.len();
    let bounds: Vec<f64> = comp_bounds.into_iter().flatten().collect();
    let (hl_grid, pv_mat) = out.initial_grid(normdist);
    let (exact_zero, exact_inf, advisories) = out.resolved_endpoints(normdist);
    b.real("hl_ci_lower", ci_lower);
    b.real("hl_ci_upper", ci_upper);
    b.real("max_dist", out.max_dist);
    b.real_vec("pv_mat", &pv_mat)?;
    b.real_vec("hl_grid_ho", &hl_grid)?;
    b.real_mat("components", &bounds, n_components, 2)?;
    b.bool("tied", out.tied);
    b.bool("all_directions", out.all_directions);
    b.str("status", out.status.as_str())?;
    b.real("level", out.level);
    b.str("distance_units", out.distance_units.as_str())?;
    b.usize("quadrature_panels", out.quadrature_panels)?;
    b.usize("quadrature_nodes", out.quadrature_nodes)?;
    b.push(
        "basis_metadata",
        build_r_basis_metadata(&out.basis_metadata)?,
    );
    b.push(
        "draw_provenance",
        build_r_draw_provenance(&out.draw_provenance)?,
    );
    b.push("exact_zero", build_r_endpoint_state(&exact_zero)?);
    b.push("exact_inf", build_r_endpoint_state(&exact_inf)?);
    b.bool("exact_inf_accepted", exact_inf.accepted);
    b.bool("upper_bound_is_inf", exact_inf.bound_is_extreme);

    let comp_items: Vec<SEXP> = out
        .component_details
        .iter()
        .map(|c| b.guard.protect(build_r_hl_component(c)?))
        .collect::<Result<_, String>>()?;
    b.push("component_details", make_unnamed_list(&comp_items)?);

    let mut tb = RListBuilder::new();
    let n_tr = out.trace.len();
    let (mut t_v, mut hn_v, mut hp_v, mut exc_v, mut b_v, mut pv_v, mut acc_v, mut st_v) = (
        Vec::with_capacity(n_tr),
        Vec::with_capacity(n_tr),
        Vec::with_capacity(n_tr),
        Vec::with_capacity(n_tr),
        Vec::with_capacity(n_tr),
        Vec::with_capacity(n_tr),
        Vec::with_capacity(n_tr),
        Vec::with_capacity(n_tr),
    );
    for e in &out.trace {
        t_v.push(e.t);
        hn_v.push(e.h_norm);
        hp_v.push(e.h_phys);
        exc_v.push(match e.exceedance_count {
            Some(c) => usize_to_i32(c, "exceedance_count")?,
            None => i32::MIN,
        });
        b_v.push(usize_to_i32(e.b_draws, "b_draws")?);
        pv_v.push(e.pvalue.unwrap_or(f64::NAN));
        acc_v.push(e.accepted);
        st_v.push(e.stage.as_str());
    }
    tb.real_vec("t", &t_v)?;
    tb.real_vec("h_norm", &hn_v)?;
    tb.real_vec("h_phys", &hp_v)?;
    tb.int_vec("exceedance_count", &exc_v)?;
    tb.int_vec("b_draws", &b_v)?;
    tb.real_vec("pvalue", &pv_v)?;
    tb.bool_vec("accepted", &acc_v)?;
    tb.str_vec("stage", &st_v)?;
    b.push("trace", tb.finish()?);

    let br_items: Vec<SEXP> = out
        .brackets
        .iter()
        .map(|br| b.guard.protect(build_r_hl_bracket(br)?))
        .collect::<Result<_, String>>()?;
    b.push("brackets", make_unnamed_list(&br_items)?);
    b.real("advisory_flags", f64::from(advisories.0));
    b.str_vec("advisories", &advisories.labels())?;
    b.finish()
}

unsafe fn build_r_spur_hl_point_list(out: SpurHalfLifePointOutput) -> Result<SEXP, String> {
    let mut b = RListBuilder::new();
    b.real("h0_norm", out.h0_norm);
    b.real("h0_phys", out.h0_phys);
    b.real("t0", out.t0);
    b.bool("has_count", out.has_count);
    b.opt_usize("exceedance_count", out.exceedance_count)?;
    b.usize("b_draws", out.b_draws)?;
    b.real("pvalue", out.pvalue);
    b.bool("accepted", out.accepted);
    b.real("level", out.level);
    b.real("diameter", out.diameter);
    b.str("distance_units", out.distance_units.as_str())?;
    b.usize("quadrature_panels", out.quadrature_panels)?;
    b.usize("quadrature_nodes", out.quadrature_nodes)?;
    b.push(
        "basis_metadata",
        build_r_basis_metadata(&out.basis_metadata)?,
    );
    b.push(
        "draw_provenance",
        build_r_draw_provenance(&out.draw_provenance)?,
    );
    b.str("bypass_reason", out.bypass_reason.as_str())?;
    b.real("advisory_flags", f64::from(out.advisory_flags.0));
    b.str_vec("advisories", &out.advisory_flags.labels())?;
    b.finish()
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
                None => 100_000,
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
                    return Err(
                        "nrep_tune does not match supplied tuning_draws columns".to_string()
                    );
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
            Self::Seeded { seed, b } => HalfLifeDraws::Seeded { seed: *seed, b: *b },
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
    let metric = metric_from_latlong(latlong);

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

    let req = SpurRequest {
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
            run_spur_i0_resid(&req)
        } else {
            run_spur_i0(&req)
        }?;
        Ok(build_r_spur_i0_list(out, n_y)?)
    } else {
        let out = if req.x_in.is_some() {
            run_spur_i1_resid(&req)
        } else {
            run_spur_i1(&req)
        }?;
        Ok(build_r_spur_i1_list(out)?)
    }
}

#[no_mangle]
pub unsafe extern "C" fn wrap__rust_canonical_lonlat(coords: SEXP) -> SEXP {
    wrap_call(|| {
        let coords = as_f64_matrix(coords, "coords")?;
        let (n, d) = (coords.nrows, coords.ncols);
        let rows = col_major_to_row_major(coords.data, n, d)?;
        let canonical =
            spatial_core::distance::canonical_coordinates(&rows, n, d, Metric::GreatCircleLonLat)?;
        Ok(make_real_matrix_col_major_from_row_major(&canonical, n, d)?)
    })
}

#[no_mangle]
pub unsafe extern "C" fn wrap__rust_build_info() -> SEXP {
    wrap_call(|| {
        let mut b = RListBuilder::new();
        b.str("version", spatial_core::VERSION)?;
        b.str("package_version", env!("CARGO_PKG_VERSION"))?;
        b.str("spec_version", spatial_core::SPEC_VERSION)?;
        b.str("profile_id", spatial_core::PROFILE_ID)?;
        b.str("rng_id", spatial_core::RNG_ID)?;
        b.str("precision", "f64")?;
        b.real("earth_circumference_m", spatial_core::EARTH_CIRCUMFERENCE_M);
        b.str("os", std::env::consts::OS)?;
        b.str("arch", std::env::consts::ARCH)?;
        b.str("linalg_provider", spatial_core::linalg_provider())?;
        b.bool(
            "inherited_accelerate_state",
            spatial_core::threads::inherited_accelerate_state(),
        );
        b.int("scpc_api_version", spatial_core::SCPC_API_VERSION as i32);
        b.int("spur_api_version", spatial_core::SPUR_API_VERSION as i32);
        Ok(b.finish()?)
    })
}

macro_rules! wrap_r_spur_test {
    ($fn_name:ident, no_x, $is_i0:expr) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $fn_name(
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
                    $is_i0,
                )
            })
        }
    };
    ($fn_name:ident, with_x, $is_i0:expr) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $fn_name(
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
                    $is_i0,
                )
            })
        }
    };
}

wrap_r_spur_test!(wrap__rust_run_spur_i0, no_x, true);
wrap_r_spur_test!(wrap__rust_run_spur_i1, no_x, false);
wrap_r_spur_test!(wrap__rust_run_spur_i0_resid, with_x, true);
wrap_r_spur_test!(wrap__rust_run_spur_i1_resid, with_x, false);

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
unsafe fn parse_r_hl_common(
    coords: SEXP,
    latlong: SEXP,
    y: SEXP,
    q: SEXP,
    nrep: SEXP,
    seed: SEXP,
    draws: SEXP,
    level: SEXP,
    nthreads: SEXP,
) -> Result<
    (
        Vec<f64>,
        usize,
        usize,
        Metric,
        Vec<f64>,
        usize,
        RHalfLifeDraws,
        f64,
        Option<usize>,
    ),
    ScpcError,
> {
    let coords = as_f64_matrix(coords, "coords")?;
    let latlong = as_bool(latlong, "latlong")?;
    let y_slice = as_f64_slice(y, "y")?;
    let q_i32 = as_i32(q, "q")?;
    let q_usize = usize::try_from(q_i32).map_err(|_| "q must be a positive integer".to_string())?;
    let nrep_opt = as_opt_i32(nrep, "nrep")?;
    let seed_opt = as_opt_uint32(seed, "seed")?;
    let level = as_f64(level, "level")?;
    let nthreads_usize = parse_r_nthreads(as_opt_i32(nthreads, "nthreads")?)?;
    let (n, d) = (coords.nrows, coords.ncols);
    if y_slice.len() != n {
        return Err(format!(
            "y length {} does not match coords rows n = {n}",
            y_slice.len()
        )
        .into());
    }
    let metric = metric_from_latlong(latlong);
    let coords_rm = col_major_to_row_major(coords.data, n, d)?;
    let r_draws = resolve_r_halflife_draws(q_usize, nrep_opt, seed_opt, draws)?;
    Ok((
        coords_rm,
        n,
        d,
        metric,
        y_slice.to_vec(),
        q_usize,
        r_draws,
        level,
        nthreads_usize,
    ))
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
    normdist: SEXP,
    nthreads: SEXP,
) -> SEXP {
    wrap_call(|| {
        let (coords_rm, n, d, metric, y_vec, q_usize, r_draws, level, nthreads_usize) =
            parse_r_hl_common(coords, latlong, y, q, nrep, seed, draws, level, nthreads)?;
        let normdist = as_bool(normdist, "normdist")?;
        let out = run_spur_halflife(&SpurHalfLifeRequest {
            coords: &coords_rm,
            n,
            d,
            metric,
            y: &y_vec,
            draws: r_draws.as_core(),
            q: q_usize,
            level,
            nthreads: nthreads_usize,
        })?;
        Ok(build_r_spur_hl_list(out, normdist)?)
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
        let h0_val = as_f64(h0, "h0")?;
        let normdist = as_bool(normdist, "normdist")?;
        let (coords_rm, n, d, metric, y_vec, q_usize, r_draws, level, nthreads_usize) =
            parse_r_hl_common(coords, latlong, y, q, nrep, seed, draws, level, nthreads)?;
        let out = run_spur_halflife_point_in_units(
            &SpurHalfLifePointRequest {
                coords: &coords_rm,
                n,
                d,
                metric,
                y: &y_vec,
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
                (
                    Some(col_major_to_row_major(cm.data, n_usize, dc)?),
                    dc,
                    metric_from_latlong(latlong),
                )
            }
        };

        let cluster_vec =
            parse_r_index_slice(cluster_slice, n_usize, "cluster_id", "observations")?;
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

        let mut b = RListBuilder::new();
        b.real_mat("transformed", &out.values, n_usize, n_y)?;
        b.opt_usize("whitening_rank", out.whitening_rank)?;
        b.int_vec(
            "isolated_rows",
            &usize_slice_to_i32(&out.isolated_rows, "isolated_rows", true)?,
        )?;
        b.str("distance_units", distance_units_from_latlong(latlong))?;
        Ok(b.finish()?)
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
        let q_usize =
            usize::try_from(q_i32).map_err(|_| "q must be a positive integer".to_string())?;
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
        let metric = metric_from_latlong(latlong);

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

        let out = run_spur_pipeline(&SpurPipelineRequest {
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

        let mut b = RListBuilder::new();
        b.push("i0", build_r_spur_i0_list(out.i0, 1)?);
        b.push("i1", build_r_spur_i1_list(out.i1)?);
        b.push("i0resid", build_r_spur_i0_list(out.i0resid, 1)?);
        b.push("i1resid", build_r_spur_i1_list(out.i1resid)?);
        b.real_mat("transformed_vars", &out.transformed_vars, n, n_tr)?;
        b.usize("whitening_rank", out.whitening_rank)?;
        Ok(b.finish()?)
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
        let coefficients = as_f64_slice(coef, "coef")?.to_vec();
        let scores = as_f64_matrix(scores, "scores")?;
        let bread = as_f64_matrix(bread, "bread")?;
        let design = as_opt_f64_matrix(design, "design")?;
        let instruments = as_opt_f64_matrix(instruments, "instruments")?;
        let cluster_slice = as_opt_i32_slice(cluster_id, "cluster_id")?;
        let fe_slice = as_opt_i32_slice(fe_id, "fe_id")?;
        let nthreads = as_opt_i32(nthreads, "nthreads")?;
        let inference = as_str(inference, "inference")?;
        let method = as_str(method, "method")?;
        let seed = as_opt_uint32(seed, "seed")?;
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
            coefficients: &coefficients,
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
