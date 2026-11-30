//! 0.6.0 SPUR half-life point-null test, uniform log-h grid, and 20-step t-bisection.

use super::{
    center_columns, factor_omega_spectral, prepare_y_projections, select_leading_basis,
    shape_frob_distance, SpectralFactor, SpurGeometry, SHAPE_FROB_TOL, TILE_COLS,
};
use crate::contract::{
    accept_halflife_level, halflife_level_unattainable, AdvisoryFlags, BasisMetadata, BypassReason,
    DistanceUnits, DrawProvenance, HalfLifeStatus,
};
use crate::covariance::Kernel;
use crate::distance::Metric;
use crate::rng::{draw_standard_normal_matrix, validate_and_normalize_draws, RngStream};
use crate::threads::{check_native_process, run_with_threads, use_parallel};
use crate::{linalg, CoreError};
use rayon::prelude::*;
use std::collections::BTreeMap;

pub(super) const MAX_HALFLIFE_TILE_BYTES: usize = 4 * 1024 * 1024;
const HALFLIFE_MAX_PANELS: usize = 64;
const HALFLIFE_MIN_D_EXPONENT: i32 = -58;
const HALFLIFE_PROBES_PER_DOUBLING: f64 = 8.0;
const HALFLIFE_H_MAX: f64 = 1e6;
const HALFLIFE_BISECTION_STEPS: usize = 20;

#[derive(Clone, Copy, Debug)]
pub enum HalfLifeDraws<'a> {
    Seeded { seed: u32, b: usize },
    Supplied { emat: &'a [f64], b: usize },
}

/// Canonical 0.6.0 half-life confidence-set request (seeded or supplied draws).
#[derive(Clone, Copy, Debug)]
pub struct SpurHalfLifeRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub y: &'a [f64],
    pub draws: HalfLifeDraws<'a>,
    pub q: usize,
    pub level: f64,
    pub nthreads: Option<usize>,
}

/// Canonical 0.6.0 stateless point-null test request for `h0` (normalized by sample diameter).
#[derive(Clone, Copy, Debug)]
pub struct SpurHalfLifePointRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub y: &'a [f64],
    pub draws: HalfLifeDraws<'a>,
    pub q: usize,
    pub h0_norm: f64,
    pub level: f64,
    pub nthreads: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HalfLifeTraceStage {
    EndpointZero = 0,
    InitialGrid = 1,
    EndpointInf = 2,
    Bisection = 3,
}

impl HalfLifeTraceStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EndpointZero => "endpoint_zero",
            Self::InitialGrid => "initial_grid",
            Self::EndpointInf => "endpoint_inf",
            Self::Bisection => "bisection",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HalfLifeTraceEntry {
    pub t: f64,
    pub h_norm: f64,
    pub h_phys: f64,
    pub exceedance_count: Option<usize>,
    pub b_draws: usize,
    pub pvalue: Option<f64>,
    pub accepted: bool,
    pub stage: HalfLifeTraceStage,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HalfLifeBracket {
    pub initial_t_lo: f64,
    pub initial_t_hi: f64,
    pub final_t_lo: f64,
    pub final_t_hi: f64,
    pub h_lo_norm: f64,
    pub h_hi_norm: f64,
    pub h_lo_phys: f64,
    pub h_hi_phys: f64,
    pub left_accepted: bool,
    pub bisection_steps: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HalfLifeComponent {
    pub t_lo: f64,
    pub t_hi: f64,
    pub h_lo_norm: f64,
    pub h_hi_norm: f64,
    pub h_lo_phys: f64,
    pub h_hi_phys: f64,
    pub lower_is_zero: bool,
    pub lower_closed: bool,
    pub upper_is_inf: bool,
    pub upper_inf_from_overflow: bool,
    pub upper_closed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfLifeEndpointState {
    pub evaluated: bool,
    pub bypass_reason: BypassReason,
    pub has_count: bool,
    pub exceedance_count: Option<usize>,
    pub b_draws: usize,
    pub pvalue: Option<f64>,
    pub accepted: bool,
    pub bound_is_extreme: bool,
    pub inf_from_overflow: bool,
    pub endpoint_closed: bool,
}

#[derive(Clone, Debug)]
pub struct SpurHalfLifePointOutput {
    pub h0_norm: f64,
    pub h0_phys: f64,
    pub t0: f64,
    pub has_count: bool,
    pub exceedance_count: Option<usize>,
    pub b_draws: usize,
    pub pvalue: f64,
    pub accepted: bool,
    pub level: f64,
    pub diameter: f64,
    pub distance_units: DistanceUnits,
    pub quadrature_panels: usize,
    pub quadrature_nodes: usize,
    pub basis_metadata: BasisMetadata,
    pub draw_provenance: DrawProvenance,
    pub bypass_reason: BypassReason,
    pub advisory_flags: AdvisoryFlags,
}

#[derive(Clone, Debug)]
pub struct SpurHalfLifeOutput {
    pub max_dist: f64,
    pub tied: bool,
    pub all_directions: bool,
    // ---- 0.6.0 canonical confidence-set & audit metadata ----
    pub status: HalfLifeStatus,
    pub level: f64,
    pub distance_units: DistanceUnits,
    pub quadrature_panels: usize,
    pub quadrature_nodes: usize,
    pub basis_metadata: BasisMetadata,
    pub draw_provenance: DrawProvenance,
    pub exact_zero: HalfLifeEndpointState,
    pub exact_inf: HalfLifeEndpointState,
    pub component_details: Vec<HalfLifeComponent>,
    pub trace: Vec<HalfLifeTraceEntry>,
    pub brackets: Vec<HalfLifeBracket>,
    pub advisory_flags: AdvisoryFlags,
}

impl SpurHalfLifeOutput {
    pub fn component_bounds(&self, normdist: bool) -> Vec<[f64; 2]> {
        self.component_details
            .iter()
            .map(|c| {
                if normdist {
                    [c.h_lo_norm, c.h_hi_norm]
                } else {
                    [c.h_lo_phys, c.h_hi_phys]
                }
            })
            .collect()
    }

    pub fn initial_grid(&self, normdist: bool) -> (Vec<f64>, Vec<f64>) {
        self.trace
            .iter()
            .filter(|e| e.stage != HalfLifeTraceStage::Bisection)
            .map(|e| {
                (
                    if normdist { e.h_norm } else { e.h_phys },
                    e.pvalue.unwrap_or(f64::NAN),
                )
            })
            .unzip()
    }

    /// Resolve numeric endpoint bounds and the corresponding advisories in the requested units.
    pub fn resolved_endpoints(
        &self,
        normdist: bool,
    ) -> (HalfLifeEndpointState, HalfLifeEndpointState, AdvisoryFlags) {
        let mut zero = self.exact_zero;
        let mut inf = self.exact_inf;
        if !normdist {
            zero.bound_is_extreme |= self
                .component_details
                .first()
                .is_some_and(|c| c.h_lo_phys == 0.0);
            inf.bound_is_extreme |= inf.inf_from_overflow;
        }
        let mut flags = self.advisory_flags;
        if (zero.bound_is_extreme && !zero.accepted) || (inf.bound_is_extreme && !inf.accepted) {
            flags.insert(AdvisoryFlags::ENDPOINT_RESOLUTION_LIMIT);
        }
        (zero, inf, flags)
    }

    pub fn resolved_inf(&self, normdist: bool) -> (HalfLifeEndpointState, AdvisoryFlags) {
        let (_, inf, flags) = self.resolved_endpoints(normdist);
        (inf, flags)
    }
}

#[inline(always)]
pub(super) fn half_power(x: f64, q: usize) -> f64 {
    let mut m = q >> 1;
    let mut acc = 1.0_f64;
    let mut base = x;
    while m > 0 {
        if (m & 1) != 0 {
            acc *= base;
        }
        base *= base;
        m >>= 1;
    }
    if (q & 1) != 0 {
        acc *= x.sqrt();
    }
    acc
}

pub(super) fn halflife_tile_size(
    q: usize,
    p_pairs: usize,
    n_alternatives: usize,
    nrep: usize,
) -> (usize, bool) {
    let base_per_draw = 2 * q;
    let budget = MAX_HALFLIFE_TILE_BYTES / size_of::<f64>();
    let packed_width = base_per_draw + p_pairs + n_alternatives + 2;
    let packed = p_pairs <= budget / n_alternatives && packed_width <= budget;
    let per_draw = if packed { packed_width } else { base_per_draw };
    ((budget / per_draw).clamp(1, TILE_COLS).min(nrep), packed)
}

struct HalfLifeScratch {
    tile_e: Vec<f64>,
    e_tile: Vec<f64>,
    u_tile: Vec<f64>,
    q_tile: Vec<f64>,
    sum_ha_over_ho: Vec<f64>,
    col_sq: Vec<f64>,
    xc_obs: Vec<f64>,
    log_ha: Vec<f64>,
    det_ratios: Vec<f64>,
}

impl HalfLifeScratch {
    fn new(q: usize, n_alternatives: usize, max_tile: usize, packed_pairs: Option<usize>) -> Self {
        Self {
            tile_e: vec![0.0; q * max_tile],
            e_tile: vec![0.0; q * max_tile],
            u_tile: vec![0.0; packed_pairs.unwrap_or(0) * max_tile],
            q_tile: vec![0.0; packed_pairs.map_or(0, |_| n_alternatives * max_tile)],
            sum_ha_over_ho: vec![0.0; packed_pairs.map_or(0, |_| max_tile)],
            col_sq: vec![0.0; packed_pairs.map_or(0, |_| max_tile)],
            xc_obs: vec![0.0; q],
            log_ha: vec![0.0; n_alternatives],
            det_ratios: vec![0.0; n_alternatives],
        }
    }
}

pub(super) fn halflife_cancellation_bound(matrix: &[f64], p_pairs: usize) -> f64 {
    let scale = matrix.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let scaled_frobenius = matrix
        .iter()
        .map(|v| (v / scale).powi(2))
        .sum::<f64>()
        .sqrt();
    scale * (8.0e5 * f64::EPSILON * (p_pairs as f64) * scaled_frobenius)
}

#[inline(always)]
pub(super) fn add_halflife_likelihood_terms(
    sum: &mut [f64],
    forms: &[f64],
    inv_norms: &[f64],
    determinant_ratio: f64,
    power: impl Fn(f64) -> f64,
) {
    for ((total, &form), &inv_norm) in sum.iter_mut().zip(forms).zip(inv_norms) {
        let denominator = power(form * inv_norm);
        let term = if denominator <= f64::MIN_POSITIVE.recip() {
            determinant_ratio * denominator.recip()
        } else {
            f64::NAN
        };
        *total += term;
    }
}

pub(super) fn quadratic_form_from_sym_factor(
    sym_inv_sqrt: &[f64],
    draws: &[f64],
    cols: usize,
    c: usize,
) -> f64 {
    let q = draws.len() / cols;
    sym_inv_sqrt
        .chunks_exact(q)
        .map(|row| {
            (0..q)
                .map(|j| row[j] * draws[j * cols + c])
                .sum::<f64>()
                .powi(2)
        })
        .sum()
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn halflife_log_draw_sum(
    alternatives: &[SpectralFactor],
    log_weights: &[f64],
    packed_forms: &[f64],
    draws: &[f64],
    cols: usize,
    c: usize,
    q: f64,
    log_null_density: f64,
    log_ha: &mut [f64],
) -> Result<f64, CoreError> {
    for (j, ha) in alternatives.iter().enumerate() {
        let form = if packed_forms.is_empty() {
            let value = quadratic_form_from_sym_factor(&ha.sym_inv_sqrt, draws, cols, c);
            if !value.is_finite() || value <= 0.0 {
                return Err(CoreError::degenerate(
                    "half-life simulation draw has an invalid covariance quadratic form",
                ));
            }
            value
        } else {
            packed_forms[j * cols + c]
        };
        log_ha[j] = log_weights[j] + ha.log_inv_sqrt_det - 0.5 * q * form.ln();
    }
    Ok(log_sum_exp(log_ha) - log_null_density)
}

pub(super) fn log_sum_exp(terms: &[f64]) -> f64 {
    let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let scaled_sum = terms.iter().map(|&term| (term - max).exp()).sum::<f64>();
    max + scaled_sum.ln()
}

fn half_life_quadrature_preflight(
    min_distance: f64,
    diameter: f64,
) -> Result<(f64, usize), CoreError> {
    if !min_distance.is_finite() || min_distance <= 0.0 {
        return Err(CoreError::numerical_accuracy(
            "invalid minimum normalized distance for half-life quadrature",
        ));
    }
    // Halve in distance units so the diagnostic count is accurate even when
    // the first half-life panel would underflow in binary64.
    let mut first_distance = 32.0 / 512.0;
    let mut panels = 10;
    while first_distance > min_distance {
        first_distance *= 0.5;
        panels += 1;
    }
    if panels > HALFLIFE_MAX_PANELS {
        let min_allowed = 2.0_f64.powi(HALFLIFE_MIN_D_EXPONENT);
        return Err(CoreError::resource_limit("half-life quadrature exceeds 64-panel cap").with_message(format!(
            "Half-life quadrature requires d_min_norm >= 2^{HALFLIFE_MIN_D_EXPONENT} (~{min_allowed:.3e}); got d_min_norm={min_distance:.3e} (diameter={diameter:.3e}, required panels={panels}, cap={HALFLIFE_MAX_PANELS})."
        )));
    }
    Ok((first_distance / 32.0, panels))
}

/// Composite ten-point Gauss--Legendre quadrature for uniform half-life on `[0, 1]`,
/// enforcing the normative 64-panel cap (`d_min_norm >= 2^-58`) at preflight (`§4`).
pub(super) fn half_life_mixture_checked(
    min_distance: f64,
    diameter: f64,
) -> Result<(Vec<f64>, Vec<f64>, usize), CoreError> {
    const NODES: [f64; 10] = [
        -0.9739065285171717,
        -0.8650633666889844,
        -0.6794095682990244,
        -0.4333953941292472,
        -0.1488743389816312,
        0.1488743389816312,
        0.4333953941292472,
        0.6794095682990244,
        0.8650633666889844,
        0.9739065285171717,
    ];
    const WEIGHTS: [f64; 10] = [
        0.06667134430868787,
        0.14945134915058075,
        0.2190863625159821,
        0.2692667193099964,
        0.295524224714753,
        0.295524224714753,
        0.2692667193099964,
        0.2190863625159821,
        0.14945134915058075,
        0.06667134430868787,
    ];
    let (mut right, panels) = half_life_quadrature_preflight(min_distance, diameter)?;
    let mut half_lives = Vec::with_capacity(10 * panels);
    let mut masses = Vec::with_capacity(10 * panels);
    let mut left = 0.0;
    for _ in 0..panels {
        let half_width = (right - left) * 0.5;
        for j in 0..10 {
            half_lives.push(left + half_width * (1.0 + NODES[j]));
            masses.push(half_width * WEIGHTS[j]);
        }
        left = right;
        right *= 2.0;
    }
    Ok((half_lives, masses, panels))
}

/// 0.6.0 uniform log-`h` initial grid (`§5.2`):
/// `{0} U { h_min * (h_max / h_min)^(k/M) : k = 0..M } U {inf}` mapped to `t = h/(1+h)`,
/// with `h_min = d_min / 32`, `h_max = 10^6`, `M = ceil(8 * log2(h_max / h_min))` (`<= 664`).
pub(super) fn half_life_search_grid_060(
    min_distance: f64,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let h_min = min_distance / 32.0;
    let h_max = HALFLIFE_H_MAX;
    if !h_min.is_finite() || h_min <= 0.0 || h_min >= h_max {
        return Err(CoreError::numerical_accuracy(
            "invalid half-life initial grid endpoints",
        ));
    }
    let m_f = (HALFLIFE_PROBES_PER_DOUBLING * (h_max / h_min).log2()).ceil();
    let m = m_f as usize;
    let log_lo = h_min.ln();
    let log_hi = h_max.ln();
    let span = log_hi - log_lo;

    let mut t_grid = Vec::with_capacity(m + 3);
    let mut h_grid = Vec::with_capacity(m + 3);
    t_grid.push(0.0);
    h_grid.push(0.0);
    for k in 0..=m {
        let h = if k == 0 {
            h_min
        } else if k == m {
            h_max
        } else {
            (log_lo + (k as f64 / m as f64) * span).exp()
        };
        let t = h / (1.0 + h);
        if let Some(&prev_t) = t_grid.last() {
            if t <= prev_t || t >= 1.0 {
                return Err(CoreError::numerical_accuracy(
                    "half-life initial grid failed strict monotonicity in t",
                ));
            }
        }
        t_grid.push(t);
        h_grid.push(h);
    }
    t_grid.push(1.0);
    h_grid.push(f64::INFINITY);
    Ok((t_grid, h_grid))
}

fn canonical_h_bits(h_norm: f64) -> u64 {
    if h_norm == 0.0 {
        0.0_f64.to_bits()
    } else {
        h_norm.to_bits()
    }
}

fn kernel_for_half_life_norm(h_norm: f64, d_min_norm: f64) -> Option<Kernel> {
    if h_norm == 0.0 {
        None
    } else if h_norm.is_infinite() {
        Some(Kernel::Brownian)
    } else if h_norm <= d_min_norm {
        Some(Kernel::HalfLifeShort(h_norm))
    } else {
        Some(Kernel::HalfLifeDirect(h_norm))
    }
}

pub(super) fn half_life_covariances_from_h(
    geom: &SpurGeometry<'_>,
    mr: &[f64],
    q: usize,
    half_lives_norm: &[f64],
) -> Result<Vec<Vec<f64>>, CoreError> {
    let d_min_norm = geom.inner.d_min_norm;
    let mut finite_kernels = Vec::new();
    for &h in half_lives_norm {
        if let Some(k) = kernel_for_half_life_norm(h, d_min_norm) {
            finite_kernels.push(k);
        }
    }
    let mut projected = geom.projected_kernels(&finite_kernels, mr, q)?.into_iter();
    half_lives_norm
        .iter()
        .map(|&h| {
            if h == 0.0 {
                geom.independence_limit(mr, q)
            } else {
                Ok(projected
                    .next()
                    .expect("finite/brownian half-life covariance"))
            }
        })
        .collect()
}

struct PreparedDrawsHL {
    emat: Vec<f64>,
    emat_sq: Vec<f64>,
    emat_inv: Vec<f64>,
    b_draws: usize,
    provenance: DrawProvenance,
}

fn prepare_hl_draws(
    raw: Vec<f64>,
    sq: Vec<f64>,
    b_draws: usize,
    seed: Option<u32>,
) -> PreparedDrawsHL {
    let emat_inv = sq.iter().map(|v| v.recip()).collect();
    PreparedDrawsHL {
        emat: raw,
        emat_sq: sq,
        emat_inv,
        b_draws,
        provenance: DrawProvenance {
            source_is_seeded: seed.is_some(),
            seed,
            b_inference: b_draws,
            b_tuning: None,
        },
    }
}

fn base_halflife_advisories(meta: &BasisMetadata, extra_flag: Option<u32>) -> AdvisoryFlags {
    let mut advisories = AdvisoryFlags::empty();
    if meta.q_effective >= 40 {
        advisories.insert(AdvisoryFlags::LARGE_Q);
    }
    if meta.all_positive_directions_used == Some(true) {
        advisories.insert(AdvisoryFlags::ALL_POSITIVE_DIRECTIONS);
    }
    if let Some(flag) = extra_flag {
        advisories.insert(flag);
    }
    advisories
}

fn t_to_h(t: f64) -> f64 {
    if t >= 1.0 {
        f64::INFINITY
    } else {
        t / (1.0 - t)
    }
}

fn h_to_phys(h: f64, diameter: f64) -> f64 {
    if h.is_infinite() {
        f64::INFINITY
    } else {
        h * diameter
    }
}

fn make_component(
    t_lo: f64,
    t_hi: f64,
    lower_closed: bool,
    upper_closed: bool,
    diameter: f64,
) -> HalfLifeComponent {
    let h_lo_norm = t_to_h(t_lo);
    let h_hi_norm = t_to_h(t_hi);
    let h_lo_phys = h_to_phys(h_lo_norm, diameter);
    let h_hi_phys = h_to_phys(h_hi_norm, diameter);
    let upper_is_inf = t_hi >= 1.0;
    HalfLifeComponent {
        t_lo,
        t_hi,
        h_lo_norm,
        h_hi_norm,
        h_lo_phys,
        h_hi_phys,
        lower_is_zero: t_lo == 0.0,
        lower_closed,
        upper_is_inf,
        upper_inf_from_overflow: !upper_is_inf && h_hi_phys.is_infinite(),
        upper_closed,
    }
}

#[allow(clippy::too_many_arguments)]
fn make_endpoint(
    evaluated: bool,
    bypass_reason: BypassReason,
    exceedance_count: Option<usize>,
    b_draws: usize,
    pvalue: Option<f64>,
    accepted: bool,
    bound_is_extreme: bool,
    inf_from_overflow: bool,
    endpoint_closed: bool,
) -> HalfLifeEndpointState {
    HalfLifeEndpointState {
        evaluated,
        bypass_reason,
        has_count: exceedance_count.is_some(),
        exceedance_count,
        b_draws,
        pvalue,
        accepted,
        bound_is_extreme,
        inf_from_overflow,
        endpoint_closed,
    }
}

#[allow(clippy::too_many_arguments)]
fn bypass_halflife_output(
    level: f64,
    diameter: f64,
    distance_units: DistanceUnits,
    panels: usize,
    n_alternatives: usize,
    basis_metadata: BasisMetadata,
    tied: bool,
    draw_provenance: DrawProvenance,
    status: HalfLifeStatus,
    bypass_reason: BypassReason,
    pvalue: Option<f64>,
    advisory_flags: AdvisoryFlags,
) -> SpurHalfLifeOutput {
    let bypass = make_endpoint(
        false,
        bypass_reason,
        None,
        draw_provenance.b_inference,
        pvalue,
        true,
        true,
        false,
        true,
    );
    SpurHalfLifeOutput {
        max_dist: diameter,
        tied,
        all_directions: basis_metadata.all_positive_directions_used.unwrap_or(false),
        status,
        level,
        distance_units,
        quadrature_panels: panels,
        quadrature_nodes: n_alternatives,
        basis_metadata,
        draw_provenance,
        exact_zero: bypass,
        exact_inf: bypass,
        component_details: vec![make_component(0.0, 1.0, true, true, diameter)],
        trace: Vec::new(),
        brackets: Vec::new(),
        advisory_flags,
    }
}

/// Reusable prepared half-life evaluator separating geometry/basis/mixture construction
/// from point-null or grid evaluations (`spec/0.6.0/half-life-and-transforms.md` §6).
pub struct PreparedHalfLife<'a> {
    geom: SpurGeometry<'a>,
    basis_metadata: BasisMetadata,
    tied: bool,
    mr: Vec<f64>,
    p_vec: Vec<f64>,
    draws: PreparedDrawsHL,
    panels: usize,
    n_alternatives: usize,
    weights: Vec<f64>,
    log_weights: Vec<f64>,
    ha_factors: Vec<SpectralFactor>,
    ha_x_log: Vec<f64>,
    w_ha: Vec<f64>,
    cancellation_scale: Vec<f64>,
    max_tile: usize,
    packed: bool,
    uninformative_within_profile: bool,
    // Reuse factors from preparation's shape comparison until their counts are cached.
    pending_factors: BTreeMap<u64, SpectralFactor>,
    point_cache: BTreeMap<u64, usize>,
    #[cfg(test)]
    evaluations_performed: usize,
}

enum ValidatedDrawsHL {
    Seeded {
        seed: u32,
        b: usize,
        provenance: DrawProvenance,
    },
    Prepared(PreparedDrawsHL),
}

impl ValidatedDrawsHL {
    fn b_draws(&self) -> usize {
        match self {
            Self::Seeded { b, .. } => *b,
            Self::Prepared(p) => p.b_draws,
        }
    }

    fn provenance(&self) -> DrawProvenance {
        match self {
            Self::Seeded { provenance, .. } => *provenance,
            Self::Prepared(p) => p.provenance,
        }
    }

    fn into_prepared(self, q: usize) -> Result<PreparedDrawsHL, CoreError> {
        match self {
            Self::Seeded { seed, b, .. } => {
                let raw = draw_standard_normal_matrix(q, b, seed, RngStream::SpurHalfLife)?;
                let mut sq = vec![0.0_f64; b];
                for r in 0..q {
                    let row = &raw[r * b..(r + 1) * b];
                    for c in 0..b {
                        sq[c] += row[c] * row[c];
                    }
                }
                Ok(prepare_hl_draws(raw, sq, b, Some(seed)))
            }
            Self::Prepared(p) => Ok(p),
        }
    }
}

struct ValidatedHalfLife<'a> {
    geom: SpurGeometry<'a>,
    basis_r: Vec<f64>,
    basis_metadata: BasisMetadata,
    tied: bool,
    p_vec: Vec<f64>,
    validated_draws: ValidatedDrawsHL,
}

fn validate_halflife_eligibility<'a>(
    coords: &'a [f64],
    n: usize,
    d: usize,
    metric: Metric,
    y: &[f64],
    draws_spec: HalfLifeDraws<'_>,
    q: usize,
) -> Result<ValidatedHalfLife<'a>, CoreError> {
    if q < 2 || q >= n || q > 100 {
        return Err(CoreError::invalid_input("invalid half-life q dimension"));
    }
    if y.len() != n || y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "response y must have length n with finite values",
        ));
    }
    let (ymn, ymx) = y
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    if ymx == ymn {
        return Err(CoreError::degenerate(
            "response y is constant; half-life inference requires variation in y",
        ));
    }

    let validated_draws = match draws_spec {
        HalfLifeDraws::Seeded { seed, b } => {
            if b == 0 {
                return Err(CoreError::invalid_input(
                    "half-life draw count B must be at least 1",
                ));
            }
            ValidatedDrawsHL::Seeded {
                seed,
                b,
                provenance: DrawProvenance {
                    source_is_seeded: true,
                    seed: Some(seed),
                    b_inference: b,
                    b_tuning: None,
                },
            }
        }
        HalfLifeDraws::Supplied { emat, b } => {
            let (norm_e, sq) =
                validate_and_normalize_draws(emat, q, b, 1, "half-life simulation draws")?;
            ValidatedDrawsHL::Prepared(prepare_hl_draws(norm_e, sq, b, None))
        }
    };

    let geom = SpurGeometry::from_coords(coords, n, d, metric)?;
    half_life_quadrature_preflight(geom.inner.d_min_norm, geom.inner.diameter)?;
    let sigdm_bm = geom.sigma_lbm_dm()?;
    let (basis_r, basis_metadata, tied) = select_leading_basis(&sigdm_bm, &geom, q)?;
    let p_vec = prepare_y_projections(y, n, 1, &basis_r, q, None)?;
    Ok(ValidatedHalfLife {
        geom,
        basis_r,
        basis_metadata,
        tied,
        p_vec,
        validated_draws,
    })
}

fn factor_omegas(oms: &[Vec<f64>], q: usize) -> Result<Vec<SpectralFactor>, CoreError> {
    if !use_parallel() {
        oms.iter().map(|om| factor_omega_spectral(om, q)).collect()
    } else {
        oms.par_iter()
            .map(|om| factor_omega_spectral(om, q))
            .collect()
    }
}

fn dedup_missing(hs: &[f64], map: &BTreeMap<u64, usize>) -> Vec<f64> {
    let mut missing = Vec::new();
    for &h in hs {
        let bits = canonical_h_bits(h);
        if !map.contains_key(&bits) && !missing.iter().any(|&x| canonical_h_bits(x) == bits) {
            missing.push(h);
        }
    }
    missing
}

impl<'a> PreparedHalfLife<'a> {
    #[cfg(test)]
    pub(crate) fn evaluations_performed(&self) -> usize {
        self.evaluations_performed
    }

    #[cfg(test)]
    pub(super) fn cached_factor_count(&self) -> usize {
        self.pending_factors.len()
    }

    pub fn prepare(
        coords: &'a [f64],
        n: usize,
        d: usize,
        metric: Metric,
        y: &'a [f64],
        draws_spec: HalfLifeDraws<'a>,
        q: usize,
    ) -> Result<Self, CoreError> {
        check_native_process()?;
        let v = validate_halflife_eligibility(coords, n, d, metric, y, draws_spec, q)?;
        let q_eff = v.basis_metadata.q_effective;
        let draws = v.validated_draws.into_prepared(q_eff)?;
        Self::prepare_validated(v.geom, v.basis_r, v.basis_metadata, v.tied, v.p_vec, draws)
    }

    fn prepare_validated(
        geom: SpurGeometry<'a>,
        basis_r: Vec<f64>,
        basis_metadata: BasisMetadata,
        tied: bool,
        p_vec: Vec<f64>,
        draws: PreparedDrawsHL,
    ) -> Result<Self, CoreError> {
        let q = basis_metadata.q_effective;
        let n = geom.n;
        let (half_lives, weights, panels) =
            half_life_mixture_checked(geom.inner.d_min_norm, geom.inner.diameter)?;

        let mut mr = basis_r;
        center_columns(&mut mr, n, q);

        // Check uninformative within profile over endpoints + mixture nodes.
        let om_zero = geom.independence_limit(&mr, q)?;
        let om_zero_f = factor_omega_spectral(&om_zero, q)?;
        let om_inf = geom
            .projected_kernels(&[Kernel::Brownian], &mr, q)?
            .remove(0);
        let om_inf_f = factor_omega_spectral(&om_inf, q)?;

        let om_ha = half_life_covariances_from_h(&geom, &mr, q, &half_lives)?;
        let ha_factors = factor_omegas(&om_ha, q)?;

        let mut pending_factors = BTreeMap::new();
        let cheap_informative = shape_frob_distance(&om_zero_f.shape, &om_inf_f.shape)
            > SHAPE_FROB_TOL
            || ha_factors
                .iter()
                .any(|ha| shape_frob_distance(&om_zero_f.shape, &ha.shape) > SHAPE_FROB_TOL);
        let informative = if cheap_informative {
            true
        } else {
            let (_, h_init) = half_life_search_grid_060(geom.inner.d_min_norm)?;
            let finite_init: Vec<f64> = h_init
                .into_iter()
                .filter(|&h| h > 0.0 && h.is_finite())
                .collect();
            let grid_factors = factor_omegas(
                &half_life_covariances_from_h(&geom, &mr, q, &finite_init)?,
                q,
            )?;
            let any_info = grid_factors
                .iter()
                .any(|f| shape_frob_distance(&om_zero_f.shape, &f.shape) > SHAPE_FROB_TOL);
            if any_info {
                pending_factors.extend(
                    finite_init
                        .into_iter()
                        .map(canonical_h_bits)
                        .zip(grid_factors),
                );
            }
            any_info
        };
        if informative {
            pending_factors.insert(canonical_h_bits(0.0), om_zero_f);
            pending_factors.insert(canonical_h_bits(f64::INFINITY), om_inf_f);
        }

        let log_weights: Vec<f64> = weights.iter().map(|w| w.ln()).collect();
        let q_f = q as f64;
        let mut xc = vec![0.0_f64; q];
        let mut ha_x_log = Vec::with_capacity(ha_factors.len());
        for (ha, log_w) in ha_factors.iter().zip(&log_weights) {
            linalg::multiply(&ha.sym_inv_sqrt, &p_vec, &mut xc, q, q, 1, false);
            let qnorm: f64 = xc.iter().map(|&v| v * v).sum();
            if !qnorm.is_finite() || qnorm <= 0.0 {
                return Err(CoreError::degenerate(
                    "projected SPUR vector has zero quadratic form",
                ));
            }
            ha_x_log.push(log_w + ha.log_inv_sqrt_det - 0.5 * q_f * qnorm.ln());
        }

        let p_pairs = q * (q + 1) / 2;
        let n_alternatives = weights.len();
        let (max_tile, packed) = halflife_tile_size(q, p_pairs, n_alternatives, draws.b_draws);
        let mut w_ha = Vec::new();
        let mut cancellation_scale = Vec::new();
        if packed {
            w_ha.resize(n_alternatives * p_pairs, 0.0);
            let mut precision = vec![0.0_f64; q * q];
            for (j, ha) in ha_factors.iter().enumerate() {
                linalg::multiply(
                    &ha.sym_inv_sqrt,
                    &ha.sym_inv_sqrt,
                    &mut precision,
                    q,
                    q,
                    q,
                    true,
                );
                let mut kp = 0usize;
                for b in 0..q {
                    for a in 0..=b {
                        let val = precision[a * q + b];
                        w_ha[j * p_pairs + kp] = if a == b { val } else { 2.0 * val };
                        kp += 1;
                    }
                }
                cancellation_scale.push(halflife_cancellation_bound(&precision, p_pairs));
            }
        }

        Ok(Self {
            geom,
            basis_metadata,
            tied,
            mr,
            p_vec,
            draws,
            panels,
            n_alternatives,
            weights,
            log_weights,
            ha_factors,
            ha_x_log,
            w_ha,
            cancellation_scale,
            max_tile,
            packed,
            uninformative_within_profile: !informative,
            pending_factors,
            point_cache: BTreeMap::new(),
            #[cfg(test)]
            evaluations_performed: 0,
        })
    }

    fn eval_null_factor(
        &self,
        scratch: &mut HalfLifeScratch,
        ho: &SpectralFactor,
    ) -> Result<usize, CoreError> {
        let q = self.basis_metadata.q_effective;
        let q_f = q as f64;
        let nrep = self.draws.b_draws;
        let p_pairs = q * (q + 1) / 2;

        let HalfLifeScratch {
            tile_e,
            e_tile,
            u_tile,
            q_tile,
            sum_ha_over_ho,
            col_sq,
            xc_obs,
            log_ha,
            det_ratios,
        } = scratch;

        linalg::multiply(&ho.sym_inv_sqrt, &self.p_vec, xc_obs, q, q, 1, false);
        let qnorm_obs: f64 = xc_obs.iter().map(|&v| v * v).sum();
        if !qnorm_obs.is_finite() || qnorm_obs <= 0.0 {
            return Err(CoreError::degenerate(
                "projected SPUR vector has zero quadratic form",
            ));
        }
        let log_ho_obs = ho.log_inv_sqrt_det - 0.5 * q_f * qnorm_obs.ln();
        let log_obs_sum = log_sum_exp(&self.ha_x_log) - log_ho_obs;
        let obs_sum = log_obs_sum.exp();

        for ((dst, &weight), ha) in det_ratios
            .iter_mut()
            .zip(&self.weights)
            .zip(&self.ha_factors)
        {
            *dst = weight * (ha.log_inv_sqrt_det - ho.log_inv_sqrt_det).exp();
        }
        let use_fast_pow = self.packed
            && q <= 60
            && obs_sum.is_finite()
            && obs_sum >= f64::MIN_POSITIVE
            && det_ratios
                .iter()
                .all(|&v| v.is_finite() && v > 1e-150 && v < 1e150);

        let mut exceed = 0usize;
        for start in (0..nrep).step_by(self.max_tile) {
            let cols = (nrep - start).min(self.max_tile);
            let e_tile = &mut e_tile[..q * cols];
            for (dst, row) in tile_e[..q * cols]
                .chunks_exact_mut(cols)
                .zip(self.draws.emat.chunks_exact(nrep))
            {
                dst.copy_from_slice(&row[start..start + cols]);
            }

            // Color draws using unique symmetric square root H_0^{1/2}.
            linalg::multiply(&ho.sym_sqrt, &tile_e[..q * cols], e_tile, q, q, cols, false);

            let emat_inv = &self.draws.emat_inv[start..start + cols];
            if self.packed {
                col_sq[..cols].fill(0.0);
                let mut product_rows = u_tile[..p_pairs * cols].chunks_exact_mut(cols);
                for (b, row_b) in e_tile.chunks_exact(cols).enumerate() {
                    for (a, row_a) in e_tile.chunks_exact(cols).take(b + 1).enumerate() {
                        let dst = product_rows.next().unwrap();
                        for ((product, &left), &right) in dst.iter_mut().zip(row_a).zip(row_b) {
                            *product = left * right;
                        }
                        if a == b {
                            for (sq, &term) in col_sq[..cols].iter_mut().zip(dst.iter()) {
                                *sq += term;
                            }
                        }
                    }
                }
                linalg::multiply(
                    &self.w_ha,
                    &u_tile[..p_pairs * cols],
                    &mut q_tile[..self.n_alternatives * cols],
                    self.n_alternatives,
                    p_pairs,
                    cols,
                    false,
                );
                if use_fast_pow {
                    sum_ha_over_ho[..cols].fill(0.0);
                }
                let max_norm = col_sq[..cols].iter().fold(0.0_f64, |max, &norm| {
                    if norm > 0.0 {
                        max.max(norm)
                    } else {
                        f64::INFINITY
                    }
                });
                for (j, row) in q_tile[..self.n_alternatives * cols]
                    .chunks_exact_mut(cols)
                    .enumerate()
                {
                    let thresh = self.cancellation_scale[j];
                    let bound = thresh * max_norm;
                    let needs_repair = row.iter().fold(false, |bad, &form| {
                        bad | !form.is_finite() | (form <= bound)
                    });
                    if needs_repair {
                        for (c, (form, &norm)) in row.iter_mut().zip(col_sq.iter()).enumerate() {
                            if !form.is_finite() || !(norm > 0.0 && *form > thresh * norm) {
                                *form = quadratic_form_from_sym_factor(
                                    &self.ha_factors[j].sym_inv_sqrt,
                                    e_tile,
                                    cols,
                                    c,
                                );
                                if !form.is_finite() || *form <= 0.0 {
                                    return Err(CoreError::degenerate(
                                        "half-life simulation draw has an invalid covariance quadratic form",
                                    ));
                                }
                            }
                        }
                    }
                    if use_fast_pow {
                        let sum = &mut sum_ha_over_ho[..cols];
                        let coeff = det_ratios[j];
                        match q {
                            8 => add_halflife_likelihood_terms(sum, row, emat_inv, coeff, |x| {
                                let x2 = x * x;
                                x2 * x2
                            }),
                            15 => add_halflife_likelihood_terms(sum, row, emat_inv, coeff, |x| {
                                let x2 = x * x;
                                let x4 = x2 * x2;
                                let x7 = x4 * x2 * x;
                                x7 * x.sqrt()
                            }),
                            _ => add_halflife_likelihood_terms(sum, row, emat_inv, coeff, |x| {
                                half_power(x, q)
                            }),
                        }
                    }
                }
            }

            let q_tile = &q_tile[..if self.packed {
                self.n_alternatives * cols
            } else {
                0
            }];
            for (c, &norm) in self.draws.emat_sq[start..start + cols].iter().enumerate() {
                let exceeds = if use_fast_pow
                    && sum_ha_over_ho[c].is_finite()
                    && sum_ha_over_ho[c] >= f64::MIN_POSITIVE
                    && emat_inv[c].is_finite()
                {
                    sum_ha_over_ho[c] >= obs_sum
                } else {
                    let log_ho = ho.log_inv_sqrt_det - 0.5 * q_f * norm.ln();
                    halflife_log_draw_sum(
                        &self.ha_factors,
                        &self.log_weights,
                        q_tile,
                        e_tile,
                        cols,
                        c,
                        q_f,
                        log_ho,
                        log_ha,
                    )? >= log_obs_sum
                };
                if exceeds {
                    exceed += 1;
                }
            }
        }
        Ok(exceed)
    }

    fn ensure_cached(&mut self, hs: &[f64]) -> Result<(), CoreError> {
        let missing = dedup_missing(hs, &self.point_cache);
        if missing.is_empty() {
            return Ok(());
        }

        let q = self.basis_metadata.q_effective;
        let to_project: Vec<_> = missing
            .iter()
            .copied()
            .filter(|&h| !self.pending_factors.contains_key(&canonical_h_bits(h)))
            .collect();
        let projected = half_life_covariances_from_h(&self.geom, &self.mr, q, &to_project)?;
        let covariances: BTreeMap<_, _> = to_project
            .into_iter()
            .map(canonical_h_bits)
            .zip(projected)
            .collect();
        let make_scratch = || {
            HalfLifeScratch::new(
                q,
                self.n_alternatives,
                self.max_tile,
                self.packed.then_some(q * (q + 1) / 2),
            )
        };
        let eval_one = |scratch: &mut HalfLifeScratch, h: &f64| {
            let key = canonical_h_bits(*h);
            if let Some(factor) = self.pending_factors.get(&key) {
                self.eval_null_factor(scratch, factor)
            } else {
                let factor = factor_omega_spectral(&covariances[&key], q)?;
                self.eval_null_factor(scratch, &factor)
            }
        };
        let counts: Result<Vec<_>, _> = if !use_parallel() {
            let mut scratch = make_scratch();
            missing.iter().map(|h| eval_one(&mut scratch, h)).collect()
        } else {
            missing
                .par_iter()
                .with_min_len(4)
                .map_init(make_scratch, eval_one)
                .collect()
        };
        for (h, count) in missing.iter().zip(counts?) {
            let key = canonical_h_bits(*h);
            self.point_cache.insert(key, count);
            self.pending_factors.remove(&key);
        }
        #[cfg(test)]
        {
            self.evaluations_performed += missing.len();
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn evaluate_h_batch(&mut self, hs: &[f64]) -> Result<Vec<usize>, CoreError> {
        self.ensure_cached(hs)?;
        Ok(hs
            .iter()
            .map(|&h| self.point_cache[&canonical_h_bits(h)])
            .collect())
    }

    fn bypass_output(
        &self,
        level: f64,
        status: HalfLifeStatus,
        bypass_reason: BypassReason,
        pvalue: Option<f64>,
        advisory_flags: AdvisoryFlags,
    ) -> SpurHalfLifeOutput {
        bypass_halflife_output(
            level,
            self.geom.inner.diameter,
            self.geom.inner.metric().distance_units(),
            self.panels,
            self.n_alternatives,
            self.basis_metadata,
            self.tied,
            self.draws.provenance,
            status,
            bypass_reason,
            pvalue,
            advisory_flags,
        )
    }

    /// Evaluate a point-null test at `h0_norm in [0, infinity]`, reusing prepared state.
    pub fn evaluate_point(
        &mut self,
        h0_norm: f64,
        level: f64,
    ) -> Result<SpurHalfLifePointOutput, CoreError> {
        check_native_process()?;
        if h0_norm.is_nan() || h0_norm < 0.0 {
            return Err(CoreError::invalid_input(
                "point-null half-life h0 must be in [0, +infinity]",
            ));
        }
        if !level.is_finite() || level <= 0.0 || level >= 1.0 {
            return Err(CoreError::invalid_input(
                "confidence level must lie strictly in (0, 1)",
            ));
        }
        let diameter = self.geom.inner.diameter;
        let t0 = if h0_norm.is_infinite() {
            1.0
        } else {
            h0_norm / (1.0 + h0_norm)
        };
        let h0_phys = h_to_phys(h0_norm, diameter);
        let b = self.draws.b_draws;
        let (exceedance_count, pvalue, accepted, bypass_reason, extra_flag) =
            if self.uninformative_within_profile {
                (
                    None,
                    1.0,
                    true,
                    BypassReason::UninformativeWithinProfile,
                    Some(AdvisoryFlags::UNINFORMATIVE_WITHIN_PROFILE),
                )
            } else {
                self.ensure_cached(&[h0_norm])?;
                let count = self.point_cache[&canonical_h_bits(h0_norm)];
                (
                    Some(count),
                    (count + 1) as f64 / (b + 1) as f64,
                    accept_halflife_level(count, b, level),
                    BypassReason::None,
                    None,
                )
            };
        Ok(SpurHalfLifePointOutput {
            h0_norm,
            h0_phys,
            t0,
            has_count: exceedance_count.is_some(),
            exceedance_count,
            b_draws: b,
            pvalue,
            accepted,
            level,
            diameter,
            distance_units: self.geom.inner.metric().distance_units(),
            quadrature_panels: self.panels,
            quadrature_nodes: self.n_alternatives,
            basis_metadata: self.basis_metadata,
            draw_provenance: self.draws.provenance,
            bypass_reason,
            advisory_flags: base_halflife_advisories(&self.basis_metadata, extra_flag),
        })
    }

    pub fn search(&mut self, level: f64) -> Result<SpurHalfLifeOutput, CoreError> {
        check_native_process()?;
        if !level.is_finite() || level <= 0.0 || level >= 1.0 {
            return Err(CoreError::invalid_input(
                "confidence level must lie strictly in (0, 1)",
            ));
        }

        let b = self.draws.b_draws;
        let diameter = self.geom.inner.diameter;
        let units = self.geom.inner.metric().distance_units();
        if self.uninformative_within_profile {
            return Ok(self.bypass_output(
                level,
                HalfLifeStatus::UninformativeWithinProfile,
                BypassReason::UninformativeWithinProfile,
                Some(1.0),
                base_halflife_advisories(
                    &self.basis_metadata,
                    Some(AdvisoryFlags::UNINFORMATIVE_WITHIN_PROFILE),
                ),
            ));
        }
        if halflife_level_unattainable(b, level) {
            return Ok(self.bypass_output(
                level,
                HalfLifeStatus::UnattainableRankLevel,
                BypassReason::UnattainableRankLevel,
                None,
                base_halflife_advisories(&self.basis_metadata, None),
            ));
        }
        let mut advisories = base_halflife_advisories(
            &self.basis_metadata,
            Some(AdvisoryFlags::HEURISTIC_CONFIDENCE_SET),
        );

        let (t_init, h_init) = half_life_search_grid_060(self.geom.inner.d_min_norm)?;
        self.ensure_cached(&h_init)?;

        let mut trace_map: BTreeMap<u64, HalfLifeTraceEntry> = BTreeMap::new();
        let to_entry =
            |t: f64, h_norm: f64, count: usize, stage: HalfLifeTraceStage| HalfLifeTraceEntry {
                t,
                h_norm,
                h_phys: h_to_phys(h_norm, diameter),
                exceedance_count: Some(count),
                b_draws: b,
                pvalue: Some((count + 1) as f64 / (b + 1) as f64),
                accepted: accept_halflife_level(count, b, level),
                stage,
            };

        let mut init_accepted = Vec::with_capacity(t_init.len());
        for (i, (&t, &h)) in t_init.iter().zip(&h_init).enumerate() {
            let stage = if i == 0 {
                HalfLifeTraceStage::EndpointZero
            } else if i + 1 == t_init.len() {
                HalfLifeTraceStage::EndpointInf
            } else {
                HalfLifeTraceStage::InitialGrid
            };
            let cnt = self.point_cache[&canonical_h_bits(h)];
            let entry = to_entry(t, h, cnt, stage);
            init_accepted.push(entry.accepted);
            trace_map.insert(t.to_bits(), entry);
        }

        // Locate every adjacent acceptance sign change and run 20-step bisection in t.
        let mut transitions: Vec<(f64, f64, f64, f64, bool)> = t_init
            .windows(2)
            .zip(init_accepted.windows(2))
            .filter(|(_, a)| a[0] != a[1])
            .map(|(pts, a)| (pts[0], pts[1], pts[0], pts[1], a[0]))
            .collect();

        for _step in 0..HALFLIFE_BISECTION_STEPS {
            let mut step_hs = Vec::with_capacity(transitions.len());
            for &mut (_, _, lo, hi, _) in &mut transitions {
                let mid = 0.5 * (lo + hi);
                if mid <= lo || mid >= hi || !mid.is_finite() {
                    return Err(CoreError::numerical_accuracy(
                        "half-life t-bisection midpoint collapsed before 20 steps",
                    ));
                }
                step_hs.push(t_to_h(mid));
            }
            self.ensure_cached(&step_hs)?;
            for &mut (_, _, ref mut lo, ref mut hi, left_acc) in &mut transitions {
                let mid = 0.5 * (*lo + *hi);
                let h_mid = t_to_h(mid);
                let cnt = self.point_cache[&canonical_h_bits(h_mid)];
                trace_map
                    .entry(mid.to_bits())
                    .or_insert_with(|| to_entry(mid, h_mid, cnt, HalfLifeTraceStage::Bisection));
                if accept_halflife_level(cnt, b, level) == left_acc {
                    *lo = mid;
                } else {
                    *hi = mid;
                }
            }
        }

        let brackets: Vec<HalfLifeBracket> = transitions
            .iter()
            .map(|&(init_lo, init_hi, fin_lo, fin_hi, left_acc)| {
                let (h_lo_norm, h_hi_norm) = (t_to_h(fin_lo), t_to_h(fin_hi));
                HalfLifeBracket {
                    initial_t_lo: init_lo,
                    initial_t_hi: init_hi,
                    final_t_lo: fin_lo,
                    final_t_hi: fin_hi,
                    h_lo_norm,
                    h_hi_norm,
                    h_lo_phys: h_to_phys(h_lo_norm, diameter),
                    h_hi_phys: h_to_phys(h_hi_norm, diameter),
                    left_accepted: left_acc,
                    bisection_steps: HALFLIFE_BISECTION_STEPS,
                }
            })
            .collect();

        let exact_zero_entry = trace_map[&0.0_f64.to_bits()].clone();
        let exact_inf_entry = trace_map[&1.0_f64.to_bits()].clone();

        // Construct outward-rounded components separately preserving endpoint membership.
        let mut component_details = Vec::new();
        let mut open_t_lo = exact_zero_entry.accepted.then_some((0.0, true));
        for br in &brackets {
            if br.left_accepted {
                let (t_lo, lower_closed) = open_t_lo.take().unwrap();
                component_details.push(make_component(
                    t_lo,
                    br.final_t_hi,
                    lower_closed,
                    false,
                    diameter,
                ));
            } else {
                open_t_lo = Some((br.final_t_lo, false));
            }
        }
        if let Some((t_lo, lower_closed)) = open_t_lo {
            component_details.push(make_component(
                t_lo,
                1.0,
                lower_closed,
                exact_inf_entry.accepted,
                diameter,
            ));
        }

        let lower_is_zero = component_details.first().is_some_and(|c| c.lower_is_zero);
        let upper_is_inf = component_details.last().is_some_and(|c| c.upper_is_inf);
        let upper_inf_overflow = component_details
            .last()
            .is_some_and(|c| c.upper_inf_from_overflow);
        let lower_closed = component_details.first().is_some_and(|c| c.lower_closed);
        let upper_closed = component_details.last().is_some_and(|c| c.upper_closed);

        if (lower_is_zero && !exact_zero_entry.accepted)
            || (upper_is_inf && !exact_inf_entry.accepted)
        {
            advisories.insert(AdvisoryFlags::ENDPOINT_RESOLUTION_LIMIT);
        }

        let ep_from = |entry: &HalfLifeTraceEntry, extreme: bool, overflow: bool, closed: bool| {
            make_endpoint(
                true,
                BypassReason::None,
                entry.exceedance_count,
                b,
                entry.pvalue,
                entry.accepted,
                extreme,
                overflow,
                closed,
            )
        };
        let exact_zero = ep_from(&exact_zero_entry, lower_is_zero, false, lower_closed);
        let exact_inf = ep_from(
            &exact_inf_entry,
            upper_is_inf,
            upper_inf_overflow,
            upper_closed,
        );

        let trace: Vec<HalfLifeTraceEntry> = trace_map.into_values().collect();
        Ok(SpurHalfLifeOutput {
            max_dist: diameter,
            tied: self.tied,
            all_directions: self
                .basis_metadata
                .all_positive_directions_used
                .unwrap_or(false),
            status: HalfLifeStatus::HeuristicComplete,
            level,
            distance_units: units,
            quadrature_panels: self.panels,
            quadrature_nodes: self.n_alternatives,
            basis_metadata: self.basis_metadata,
            draw_provenance: self.draws.provenance,
            exact_zero,
            exact_inf,
            component_details,
            trace,
            brackets,
            advisory_flags: advisories,
        })
    }
}

/// Execute canonical 0.6.0 half-life confidence-set inference with unattainable-rank-level
/// short-circuiting before quadrature or simulations (`spec/0.6.0/half-life-and-transforms.md` §3.3).
pub fn run_spur_halflife(req: &SpurHalfLifeRequest<'_>) -> Result<SpurHalfLifeOutput, CoreError> {
    if !req.level.is_finite() || req.level <= 0.0 || req.level >= 1.0 {
        return Err(CoreError::invalid_input(
            "confidence level must lie strictly in (0, 1)",
        ));
    }

    run_with_threads(req.nthreads, || {
        let v = validate_halflife_eligibility(
            req.coords, req.n, req.d, req.metric, req.y, req.draws, req.q,
        )?;

        if halflife_level_unattainable(v.validated_draws.b_draws(), req.level) {
            let draw_provenance = v.validated_draws.provenance();
            let advisories = base_halflife_advisories(&v.basis_metadata, None);
            return Ok(bypass_halflife_output(
                req.level,
                v.geom.inner.diameter,
                v.geom.inner.metric().distance_units(),
                0,
                0,
                v.basis_metadata,
                v.tied,
                draw_provenance,
                HalfLifeStatus::UnattainableRankLevel,
                BypassReason::UnattainableRankLevel,
                None,
                advisories,
            ));
        }

        let draws = v
            .validated_draws
            .into_prepared(v.basis_metadata.q_effective)?;
        let mut prepared = PreparedHalfLife::prepare_validated(
            v.geom,
            v.basis_r,
            v.basis_metadata,
            v.tied,
            v.p_vec,
            draws,
        )?;
        prepared.search(req.level)
    })?
}

pub fn run_spur_halflife_point(
    req: &SpurHalfLifePointRequest<'_>,
) -> Result<SpurHalfLifePointOutput, CoreError> {
    run_spur_halflife_point_in_units(req, true)
}

/// Evaluate a point-null half-life test, interpreting `req.h0_norm` as normalized by the
/// sample diameter when `h0_is_normalized` is true or in physical units when false.
pub fn run_spur_halflife_point_in_units(
    req: &SpurHalfLifePointRequest<'_>,
    h0_is_normalized: bool,
) -> Result<SpurHalfLifePointOutput, CoreError> {
    if req.h0_norm.is_nan() || req.h0_norm < 0.0 {
        return Err(CoreError::invalid_input(
            "point-null half-life h0 must be in [0, +infinity]",
        ));
    }
    run_with_threads(req.nthreads, || {
        let mut prepared = PreparedHalfLife::prepare(
            req.coords, req.n, req.d, req.metric, req.y, req.draws, req.q,
        )?;
        let h0_norm = if h0_is_normalized || req.h0_norm == 0.0 || req.h0_norm.is_infinite() {
            req.h0_norm
        } else {
            let scaled = req.h0_norm / prepared.geom.inner.diameter;
            if !scaled.is_finite() || scaled == 0.0 {
                return Err(CoreError::numerical_accuracy(
                    "point-null half-life h0 underflows or overflows upon diameter normalization",
                ));
            }
            scaled
        };
        let mut out = prepared.evaluate_point(h0_norm, req.level)?;
        if !h0_is_normalized && !req.h0_norm.is_infinite() {
            out.h0_phys = req.h0_norm;
        }
        Ok(out)
    })?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halflife_reports_physically_underflowed_lower_bound() {
        let tiny = f64::from_bits(1);
        let coords = [0.0, tiny, 2.0 * tiny, 3.0 * tiny, 4.0 * tiny];
        let out = run_spur_halflife(&SpurHalfLifeRequest {
            coords: &coords,
            n: coords.len(),
            d: 1,
            metric: Metric::Euclidean,
            y: &[0.0, 1.0, 0.0, 0.0, 1.0],
            draws: HalfLifeDraws::Seeded { seed: 1, b: 99 },
            q: 2,
            level: 0.4,
            nthreads: Some(1),
        })
        .unwrap();
        assert_eq!(out.component_bounds(false)[0][0], 0.0);
        assert!(out.component_bounds(true)[0][0] > 0.0);
        let (zero_norm, _, adv_norm) = out.resolved_endpoints(true);
        assert!(!zero_norm.accepted && !zero_norm.endpoint_closed && !zero_norm.bound_is_extreme);
        assert!(!adv_norm.contains(AdvisoryFlags::ENDPOINT_RESOLUTION_LIMIT));
        let (zero_phys, _, adv_phys) = out.resolved_endpoints(false);
        assert!(!zero_phys.accepted && !zero_phys.endpoint_closed && zero_phys.bound_is_extreme);
        assert!(adv_phys.contains(AdvisoryFlags::ENDPOINT_RESOLUTION_LIMIT));
    }

    #[test]
    fn halflife_preflight_reports_required_quadrature_panels() {
        let err = run_spur_halflife(&SpurHalfLifeRequest {
            coords: &[0.0, 2.0_f64.powi(-59), 0.5, 1.0],
            n: 4,
            d: 1,
            metric: Metric::Euclidean,
            y: &[0.0, 1.0, -0.5, 0.3],
            draws: HalfLifeDraws::Seeded { seed: 7, b: 99 },
            q: 2,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap_err();
        assert_eq!(err.kind(), crate::ErrorKind::ResourceLimit);
        let details = err.to_string();
        assert!(details.contains("required panels=65"), "{details}");
        assert!(details.contains("d_min_norm=") && details.contains("diameter="));
        assert!(details.contains("cap=64"));
    }

    #[test]
    fn halflife_retains_only_counts_after_search() {
        let mut prep = PreparedHalfLife::prepare(
            &[0.0, 1.0, 2.0, 3.0, 4.0],
            5,
            1,
            Metric::Euclidean,
            &[0.0, 1.0, 0.0, 0.0, 1.0],
            HalfLifeDraws::Seeded { seed: 1, b: 99 },
            2,
        )
        .unwrap();
        let first = prep.search(0.4).unwrap();
        assert!(!first.trace.is_empty());
        assert_eq!(prep.evaluations_performed(), first.trace.len());
        assert_eq!(prep.cached_factor_count(), 0);
        assert_eq!(prep.search(0.4).unwrap().trace, first.trace);
        assert_eq!(prep.evaluations_performed(), first.trace.len());
    }
}
