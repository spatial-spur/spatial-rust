//! 0.6.0 exact and Nyström SCPC inference pipeline.

use crate::basis::{scpc_basis_with_op_size, ScpcBasis};
use crate::contract::{
    AdvisoryFlags, BasisMetadata, CalibrationStatus, DecayMeshSummary, DistanceUnits, RateUnits,
};
use crate::covariance;
use crate::distance::{Locations, Metric, UnitDiameterGeometry};
use crate::linalg::{self, TailKind};
use crate::mesh::DecayMesh;
use crate::nystrom::{generate_landmarks, landmark_basis_prepared};
use crate::threads::{run_with_threads, use_parallel};
use crate::{checked_len, CoreError};
use rayon::prelude::*;

mod probability;
use probability::{CriticalSolution, ProbabilityWorkspace};

const EXTRA_CV_LEVELS: [f64; 3] = [0.32, 0.10, 0.01];
const SCALE_REL_TOL: f64 = 1e-12;
const INITIAL_PREFIX_LIMIT: usize = 20;

/// Complete input bundle for one exact SCPC inference call.
///
/// All two-dimensional arrays are contiguous and row-major.
pub struct ExactScpcRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub avc: f64,
    pub uncond: bool,
    pub cvs: bool,
    /// Estimated regression coefficients (`k_use`).
    pub coef: &'a [f64],
    /// Coefficient influence contributions, scaled by the site count (`n x k_use`).
    pub wj: &'a [f64],
    /// Cluster membership indices in `0..n` for `m_obs` observations when clustered,
    /// or `None` when spatial sites equal observations (`m_obs == n`).
    pub cluster_id: Option<&'a [usize]>,
    /// Optional 1-way absorbed fixed-effect membership indices in `0..n_fe` for `m_obs`
    /// observations when `uncond == false`, or `None` when not demeaning by a 1-way FE.
    pub fe_id: Option<&'a [usize]>,
    /// Conditional regressor direction (`m_obs x k_use`): required when `uncond == false`.
    pub xj: Option<&'a [f64]>,
    /// Conditional scaling direction (`m_obs x k_use`): required when `uncond == false`.
    pub xjs: Option<&'a [f64]>,
    pub proj_u: Option<&'a [f64]>,
    pub proj_v: Option<&'a [f64]>,
    pub proj_rank: usize,
    /// Critical value solver tolerance in ordinary t-units (default `0.001`).
    pub cv_tolerance: f64,
    /// Optional thread budget (`Some(1)` runs sequentially on caller thread).
    pub nthreads: Option<usize>,
}

/// Complete input bundle for one approximate (Nyström) SCPC inference call.
pub struct ApproxScpcRequest<'a> {
    pub coords: &'a [f64],
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub avc: f64,
    pub uncond: bool,
    pub cvs: bool,
    pub coef: &'a [f64],
    pub wj: &'a [f64],
    pub cluster_id: Option<&'a [usize]>,
    pub fe_id: Option<&'a [usize]>,
    pub xj: Option<&'a [f64]>,
    pub xjs: Option<&'a [f64]>,
    pub proj_u: Option<&'a [f64]>,
    pub proj_v: Option<&'a [f64]>,
    pub proj_rank: usize,
    pub cv_tolerance: f64,
    pub nthreads: Option<usize>,
    pub seed: u32,
    pub landmarks: usize,
    pub samples: usize,
}

/// Output of exact and approximate SCPC inference.
#[derive(Debug, Clone)]
pub struct ScpcOutput {
    /// Row-major `k_use x 6`: `[coef, se, tstat, pvalue, ci_lower, ci_upper]`.
    pub scpcstats: Vec<f64>,
    /// Optional row-major `k_use x 4`: two-sided critical values at `[32%, 10%, 5%, 1%]`.
    pub scpccvs: Option<Vec<f64>>,
    /// Effective coefficient-specific critical values for the reported 95% intervals.
    pub critical_95: Vec<f64>,
    /// Selected spatial basis `n x (q + 1)` in row-major order.
    pub wfin: Vec<f64>,
    /// Coordinate/diameter normalization scale (legacy Nyström compatibility + physical diameter).
    pub distance_scale: f64,
    /// Physical `c0` in declared rate units (`1/m` for geographic 0.6.0, `1/input_units` for Euclidean).
    pub c0: f64,
    /// Physical upper mesh decay rate `c_end` in declared rate units.
    pub cmax: f64,
    /// Location-only 5% critical value for the selected `q`.
    pub cvfin: f64,
    pub q: usize,
    pub tied: bool,
    // ---- 0.6.0 canonical result & reproducibility metadata ----
    pub diameter: f64,
    pub c0_norm: f64,
    pub c_end_norm: f64,
    pub colocation_fraction: f64,
    pub d_min_norm: f64,
    pub distance_units: DistanceUnits,
    pub rate_units: RateUnits,
    pub mesh_rates_norm: Vec<f64>,
    pub mesh_rates_phys: Vec<f64>,
    pub calibration_status: CalibrationStatus,
    pub basis_metadata: BasisMetadata,
    pub mesh_summary: DecayMeshSummary,
    pub advisory_flags: AdvisoryFlags,
    /// Operational 5% rejection indicator (`|T_j| > critical_95[j]`).
    pub reject_95: Vec<bool>,
    pub cv_loc_bracket: [f64; 2],
    pub worst_mesh_index_loc: usize,
    pub worst_mesh_index_coef: Vec<usize>,
}

fn map_indices<T: Send>(
    len: usize,
    f: impl Fn(usize) -> Result<T, CoreError> + Send + Sync,
) -> Result<Vec<T>, CoreError> {
    if !use_parallel() || len <= 1 {
        (0..len).map(f).collect()
    } else {
        (0..len).into_par_iter().map(f).collect()
    }
}

/// Exact two-step recurrence for `cv * Gamma((q+1)/2) / (sqrt(q) * Gamma(q/2))`,
/// requiring no general log-gamma function (`spec/0.6.0/scpc.md` §6).
pub(crate) fn expected_length_objective(q: usize, cv: f64) -> f64 {
    let pi = std::f64::consts::PI;
    let mut k = if q % 2 == 1 { 1 } else { 2 };
    let mut r_q = if k == 1 {
        pi.sqrt().recip()
    } else {
        0.5 * pi.sqrt()
    };
    while k < q {
        r_q *= ((k + 1) as f64) / (k as f64);
        k += 2;
    }
    cv * r_q / (q as f64).sqrt()
}

fn project_mesh_omegas(
    geom: &UnitDiameterGeometry<'_>,
    weights: &[&[f64]],
    widths: &[usize],
    rates_norm: &[f64],
) -> Result<Vec<Vec<f64>>, CoreError> {
    let n = geom.n();
    let mut grid = covariance::project(n, weights, widths, rates_norm, |i, j, ni, nj, tile| {
        geom.fill_tile_norm(i, j, ni, nj, tile);
    })?;
    let locations = geom.locations();
    for ((values, basis), &width) in grid.iter_mut().zip(weights).zip(widths) {
        values.extend(covariance::independence_limit(locations, basis, width)?);
    }
    Ok(grid)
}

fn select_final_q(
    oms: &[f64],
    width: usize,
    candidates: &[usize],
    tolerance: f64,
) -> Result<Option<(usize, CriticalSolution)>, CoreError> {
    if candidates.is_empty() {
        return Ok(None);
    }
    let mut best: Option<(usize, CriticalSolution, f64)> = None;
    let results = map_indices(candidates.len(), |idx| {
        let q = candidates[idx];
        let mut ws = ProbabilityWorkspace::new(q);
        let sol = ws.critical_with_hint(oms, width, q, 0.05, tolerance, None)?;
        let len_obj = expected_length_objective(q, sol.cv);
        Ok((q, sol, len_obj))
    })?;
    for (q, sol, len_obj) in results {
        let replace = match &best {
            None => true,
            Some((bq, _, bl)) => len_obj < *bl || (len_obj == *bl && q < *bq),
        };
        if replace {
            best = Some((q, sol, len_obj));
        }
    }
    Ok(best.map(|(q, sol, _)| (q, sol)))
}

fn scaled_norm(values: impl Iterator<Item = f64> + Clone) -> f64 {
    let scale = values.clone().map(f64::abs).fold(0.0_f64, f64::max);
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    scale
        * values
            .map(|value| (value / scale).powi(2))
            .sum::<f64>()
            .sqrt()
}

/// SCPC probabilities are homogeneous in all columns of a coefficient's W.
fn normalize_covariance_basis(mut weights: Vec<f64>) -> Vec<f64> {
    let scale = weights
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max);
    if scale > 0.0 {
        for value in &mut weights {
            *value /= scale;
        }
    }
    weights
}

#[allow(clippy::too_many_arguments)]
pub type Residualize<'a> = dyn Fn(&mut [f64], usize) -> Result<(), CoreError> + 'a;

struct ScpcCommon<'a> {
    coords: &'a [f64],
    n: usize,
    d: usize,
    metric: Metric,
    avc: f64,
    uncond: bool,
    cvs: bool,
    coef: &'a [f64],
    wj: &'a [f64],
    cluster_id: Option<&'a [usize]>,
    fe_id: Option<&'a [usize]>,
    xj: Option<&'a [f64]>,
    xjs: Option<&'a [f64]>,
    proj_u: Option<&'a [f64]>,
    proj_v: Option<&'a [f64]>,
    proj_rank: usize,
    raw_ols: Option<(&'a [f64], usize, &'a [f64])>,
    cv_tolerance: f64,
    nthreads: Option<usize>,
}

macro_rules! scpc_common_from {
    ($r:expr) => {
        Self {
            coords: $r.coords,
            n: $r.n,
            d: $r.d,
            metric: $r.metric,
            avc: $r.avc,
            uncond: $r.uncond,
            cvs: $r.cvs,
            coef: $r.coef,
            wj: $r.wj,
            cluster_id: $r.cluster_id,
            fe_id: $r.fe_id,
            xj: $r.xj,
            xjs: $r.xjs,
            proj_u: $r.proj_u,
            proj_v: $r.proj_v,
            proj_rank: $r.proj_rank,
            raw_ols: None,
            cv_tolerance: $r.cv_tolerance,
            nthreads: $r.nthreads,
        }
    };
}

impl<'a> From<&'a ExactScpcRequest<'a>> for ScpcCommon<'a> {
    fn from(r: &'a ExactScpcRequest<'a>) -> Self {
        scpc_common_from!(r)
    }
}

impl<'a> From<&'a ApproxScpcRequest<'a>> for ScpcCommon<'a> {
    fn from(r: &'a ApproxScpcRequest<'a>) -> Self {
        scpc_common_from!(r)
    }
}

#[derive(Clone, Copy)]
enum ScpcMode {
    Exact,
    Nystrom {
        seed: u32,
        landmarks: usize,
        samples: usize,
    },
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn build_conditional_basis(
    wfin: &[f64],
    n: usize,
    q: usize,
    cluster_id: Option<&[usize]>,
    fe_id: Option<&[usize]>,
    xj: &[f64],
    xjs: &[f64],
    k_use: usize,
    col_j: usize,
    proj_u: Option<&[f64]>,
    proj_v: Option<&[f64]>,
    proj_rank: usize,
) -> Result<Vec<f64>, CoreError> {
    let common = ScpcCommon {
        coords: &[],
        n,
        d: 1,
        metric: Metric::Euclidean,
        avc: 0.03,
        uncond: false,
        cvs: false,
        coef: &xjs[..k_use],
        wj: &[],
        cluster_id,
        fe_id,
        xj: Some(xj),
        xjs: Some(xjs),
        proj_u,
        proj_v,
        proj_rank,
        raw_ols: None,
        cv_tolerance: 0.001,
        nthreads: None,
    };
    conditional_basis(wfin, q, &common, xj, xjs, col_j, None)
}

#[allow(clippy::too_many_arguments)]
fn conditional_basis(
    wfin: &[f64],
    q: usize,
    common: &ScpcCommon<'_>,
    xj: &[f64],
    xjs: &[f64],
    col_j: usize,
    residualize: Option<&Residualize<'_>>,
) -> Result<Vec<f64>, CoreError> {
    let n = common.n;
    let k_use = common.coef.len();
    let cluster_id = common.cluster_id;
    let fe_id = common.fe_id;
    let proj_u = common.proj_u;
    let proj_v = common.proj_v;
    let proj_rank = common.proj_rank;
    let width = q + 1;
    let mut wx = vec![0.0; checked_len(&[n, width])?];
    let m_obs = xj.len() / k_use;
    let site = |i| cluster_id.map_or(i, |ids| ids[i]);
    let mut diag_g = vec![0.0_f64; n];
    for i in 0..m_obs {
        diag_g[site(i)] += xj[i * k_use + col_j] * xjs[i * k_use + col_j];
    }
    for g in 0..n {
        wx[g * width] = diag_g[g] * wfin[g * width];
    }
    let pre_frob;

    if fe_id.is_some() || residualize.is_some() {
        let mut weighted = crate::zeroed(&[m_obs, q], "fixed-effect spatial directions")?;
        for i in 0..m_obs {
            let g = site(i);
            let x = xj[i * k_use + col_j];
            for c in 0..q {
                weighted[i * q + c] = wfin[g * width + 1 + c] * x;
            }
        }
        pre_frob = {
            let diag = diag_g.as_slice();
            scaled_norm((0..n).flat_map(|g| (0..q).map(move |c| diag[g] * wfin[g * width + 1 + c])))
        };
        if let Some(project) = residualize {
            project(&mut weighted, q)?;
            if weighted.iter().any(|v| !v.is_finite()) {
                return Err(CoreError::invalid_input(
                    "fixed-effect projection returned non-finite directions",
                ));
            }
        } else if let Some(ids) = fe_id {
            crate::preparation::within(&mut weighted, q, ids, false)?;
        }
        if proj_rank > 0 {
            let u = proj_u.expect("validated projection U");
            let v = proj_v.expect("validated projection V");
            let mut vtw = crate::zeroed(&[proj_rank, q], "fixed-effect score projection")?;
            let mut adjustment = crate::zeroed(&[m_obs, q], "fixed-effect score adjustment")?;
            linalg::multiply(v, &weighted, &mut vtw, proj_rank, m_obs, q, true);
            linalg::multiply(u, &vtw, &mut adjustment, m_obs, proj_rank, q, false);
            for (value, adj) in weighted.iter_mut().zip(adjustment) {
                *value -= adj;
            }
        }
        for (i, row) in weighted.chunks_exact(q).enumerate() {
            let g = site(i);
            for c in 0..q {
                wx[g * width + 1 + c] += xjs[i * k_use + col_j] * row[c];
            }
        }
    } else if q > 0 {
        let mut b_q = vec![0.0_f64; checked_len(&[n, q])?];
        for g in 0..n {
            b_q[g * q..(g + 1) * q].copy_from_slice(&wfin[g * width + 1..g * width + 1 + q]);
            for c in 0..q {
                wx[g * width + 1 + c] = diag_g[g] * b_q[g * q + c];
            }
        }
        pre_frob = {
            let wx_ref = wx.as_slice();
            scaled_norm((0..n).flat_map(|g| (1..width).map(move |c| wx_ref[g * width + c])))
        };

        if proj_rank > 0 {
            let u = proj_u.ok_or(CoreError::invalid_input(
                "missing conditional projection U factor",
            ))?;
            let v = proj_v.ok_or(CoreError::invalid_input(
                "missing conditional projection V factor",
            ))?;
            let mut u_cl = vec![0.0_f64; checked_len(&[n, proj_rank])?];
            let mut v_cl = vec![0.0_f64; checked_len(&[n, proj_rank])?];
            for i in 0..m_obs {
                let g = site(i);
                let xj_i = xj[i * k_use + col_j];
                let xjs_i = xjs[i * k_use + col_j];
                let u_row = &u[i * proj_rank..(i + 1) * proj_rank];
                let v_row = &v[i * proj_rank..(i + 1) * proj_rank];
                let uc_row = &mut u_cl[g * proj_rank..(g + 1) * proj_rank];
                let vc_row = &mut v_cl[g * proj_rank..(g + 1) * proj_rank];
                for l in 0..proj_rank {
                    uc_row[l] += xjs_i * u_row[l];
                    vc_row[l] += xj_i * v_row[l];
                }
            }
            let mut vt_bq = vec![0.0_f64; checked_len(&[proj_rank, q])?];
            let mut corr = vec![0.0_f64; checked_len(&[n, q])?];
            linalg::multiply(&v_cl, &b_q, &mut vt_bq, proj_rank, n, q, true);
            linalg::multiply(&u_cl, &vt_bq, &mut corr, n, proj_rank, q, false);
            for g in 0..n {
                for c in 0..q {
                    wx[g * width + 1 + c] -= corr[g * q + c];
                }
            }
        }
    } else {
        pre_frob = 0.0;
    }

    if wx.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::degenerate(
            "conditional projection produced non-finite W values",
        ));
    }
    if width > 1 {
        // Rotation-invariant Frobenius norm check (`spec/0.6.0/numerics.md#21`).
        let wx_ref = wx.as_slice();
        let post_frob =
            scaled_norm((0..n).flat_map(|i| (1..width).map(move |c| wx_ref[i * width + c])));
        if !pre_frob.is_finite()
            || pre_frob == 0.0
            || !post_frob.is_finite()
            || post_frob <= SCALE_REL_TOL * pre_frob
        {
            return Err(CoreError::degenerate(
                "conditional projection collapsed the retained denominator subspace",
            ));
        }
    }
    Ok(wx)
}

#[derive(Clone, Copy)]
struct Dd(f64, f64);

impl Dd {
    const ZERO: Self = Self(0.0, 0.0);
    #[inline]
    fn add(self, o: Self) -> Self {
        let s = self.0 + o.0;
        let v = s - self.0;
        let e = (self.0 - (s - v)) + (o.0 - v) + self.1 + o.1;
        let z = s + e;
        Self(z, e - (z - s))
    }
    #[inline]
    fn neg(self) -> Self {
        Self(-self.0, -self.1)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p) + self.0 * o.1 + self.1 * o.0;
        let z = p + e;
        Self(z, e - (z - p))
    }
    #[inline]
    fn div(self, o: Self) -> Self {
        let q1 = self.0 / o.0;
        let r = self.add(o.neg().mul(Self(q1, 0.0)));
        Self(q1, 0.0).add(Self(r.0 / o.0, 0.0))
    }
}

fn dd_orth_col(
    q_dd: &[Dd],
    p: usize,
    col_limit: usize,
    v: &mut [Dd],
    mut r_col: Option<&mut [Dd]>,
) {
    for prev in 0..col_limit {
        let mut dot = Dd::ZERO;
        for i in 0..v.len() {
            dot = dot.add(q_dd[i * p + prev].mul(v[i]));
        }
        if let Some(ref mut r) = r_col {
            r[prev * p] = dot;
        }
        for i in 0..v.len() {
            v[i] = v[i].add(q_dd[i * p + prev].mul(dot).neg());
        }
    }
}

fn dd_exact_colocation_zero(
    wfin: &[f64],
    common: &ScpcCommon<'_>,
    locations: &Locations,
    col_j: usize,
    x_raw: &[f64],
    p: usize,
    bread: &[f64],
) -> Option<bool> {
    let xjs = common.xjs?;
    let k_use = common.coef.len();
    let n = locations.ids.len();
    let d_loc = locations.distinct_count();
    let q = wfin.len().checked_div(n)?.checked_sub(1)?;
    if x_raw.len() != n * p || bread.len() != k_use * p {
        return None;
    }
    // Group-average B_q to remove binary64 eigensolver noise among co-located rows.
    let width = q + 1;
    let mut b_grp = vec![0.0_f64; d_loc * q];
    let mut g_cnt = vec![0usize; d_loc];
    for (i, &g) in locations.ids.iter().enumerate() {
        g_cnt[g] += 1;
        for c in 0..q {
            b_grp[g * q + c] += wfin[i * width + 1 + c];
        }
    }
    for g in 0..d_loc {
        for c in 0..q {
            b_grp[g * q + c] /= g_cnt[g] as f64;
        }
    }
    // Modified Gram-Schmidt QR of X in double-double precision.
    let mut q_dd = vec![Dd::ZERO; n * p];
    let mut r_dd = vec![Dd::ZERO; p * p];
    for col in 0..p {
        let mut v: Vec<Dd> = (0..n).map(|i| Dd(x_raw[i * p + col], 0.0)).collect();
        dd_orth_col(&q_dd, p, col, &mut v, Some(&mut r_dd[col..]));
        let ss = v.iter().fold(Dd::ZERO, |a, &x| a.add(x.mul(x)));
        let norm_hi = (ss.0 + ss.1).sqrt();
        if !norm_hi.is_finite() || norm_hi == 0.0 {
            return None;
        }
        let n0 = Dd(norm_hi, 0.0);
        let norm = n0.add(ss.add(Dd(-n0.mul(n0).0, -n0.mul(n0).1)).div(n0.add(n0)));
        r_dd[col * p + col] = norm;
        for i in 0..n {
            q_dd[i * p + col] = v[i].div(norm);
        }
    }
    // Recover exact OLS direction X (X^T X)^{-1} e_c from bread_j.
    let b_row = &bread[col_j * p..(col_j + 1) * p];
    let xtxb: Vec<f64> = (0..p)
        .map(|k| {
            (0..n)
                .map(|i| {
                    x_raw[i * p + k] * (0..p).map(|m| x_raw[i * p + m] * b_row[m]).sum::<f64>()
                })
                .sum()
        })
        .collect();
    let best_c = (0..p).max_by(|&a, &b| xtxb[a].abs().total_cmp(&xtxb[b].abs()))?;
    if !xtxb
        .iter()
        .enumerate()
        .all(|(k, &v)| (v - f64::from(k == best_c)).abs() < 1e-6)
    {
        return None;
    }
    let mut z = vec![Dd::ZERO; p];
    for i in 0..p {
        let mut s = if i == best_c { Dd(1.0, 0.0) } else { Dd::ZERO };
        for k in 0..i {
            s = s.add(r_dd[k * p + i].mul(z[k]).neg());
        }
        z[i] = s.div(r_dd[i * p + i]);
    }
    for i in (0..p).rev() {
        for k in (i + 1)..p {
            z[i] = z[i].add(r_dd[i * p + k].mul(z[k]).neg());
        }
        z[i] = z[i].div(r_dd[i * p + i]);
    }
    let xj_dd: Vec<Dd> = (0..n)
        .map(|i| (0..p).fold(Dd::ZERO, |a, k| a.add(Dd(x_raw[i * p + k], 0.0).mul(z[k]))))
        .collect();

    let mut grp_sums = vec![Dd::ZERO; d_loc * q];
    let mut raw_sq = 0.0_f64;
    for c in 0..q {
        let mut v: Vec<Dd> = (0..n)
            .map(|i| xj_dd[i].mul(Dd(b_grp[locations.ids[i] * q + c], 0.0)))
            .collect();
        dd_orth_col(&q_dd, p, p, &mut v, None);
        for (i, &g) in locations.ids.iter().enumerate() {
            let wx = v[i].mul(Dd(xjs[i * k_use + col_j], 0.0));
            let val = wx.0 + wx.1;
            raw_sq += val * val;
            grp_sums[g * q + c] = grp_sums[g * q + c].add(wx);
        }
    }
    Some(scaled_norm(grp_sums.iter().map(|d| (d.0 + d.1).abs())) <= 1e-26 * raw_sq.sqrt())
}

/// Detect algebraic co-location group cancellation in conditional weights before root finding
/// or covariance projection (`spec/0.6.0/scpc.md` §5, `verification.md` V02).
#[allow(clippy::too_many_arguments)]
fn check_colocation_group_degeneracy(
    wx: &[f64],
    wfin: &[f64],
    common: &ScpcCommon<'_>,
    col_j: usize,
    locations: &Locations,
    width: usize,
) -> Result<(), CoreError> {
    if width <= 1 {
        return Ok(());
    }
    let n = common.n;
    let d_loc = locations.distinct_count();
    let mut group_sums = vec![0.0_f64; d_loc * width];
    for (i, &g) in locations.ids.iter().enumerate() {
        for c in 0..width {
            group_sums[g * width + c] += wx[i * width + c];
        }
    }
    let num_group_norm = scaled_norm((0..d_loc).map(|g| group_sums[g * width]));
    let gs_ref = group_sums.as_slice();
    let den_group_frob =
        scaled_norm((0..d_loc).flat_map(|g| (1..width).map(move |c| gs_ref[g * width + c])));
    let den_raw_frob = scaled_norm((0..n).flat_map(|i| (1..width).map(move |c| wx[i * width + c])));
    if num_group_norm > 0.0
        && den_group_frob <= 64.0 * f64::EPSILON * (n as f64).sqrt() * den_raw_frob
    {
        let algebraically_zero = match common.raw_ols {
            Some((x_raw, p, bread)) => {
                dd_exact_colocation_zero(wfin, common, locations, col_j, x_raw, p, bread)
            }
            None => Some(den_group_frob == 0.0),
        };
        if algebraically_zero == Some(true) {
            return Err(CoreError::calibration("SCPC conditional benchmark has zero denominator variance and positive numerator variance").with_message(format!(
                "Coefficient {col_j}: conditional denominator weights sum to zero within every co-location group (positive numerator variance, zero denominator variance across all decays)."
            )));
        }
        return Err(CoreError::numerical_accuracy(
            "conditional denominator variance at co-location limit is too small to resolve in binary64",
        ).with_message(format!(
            "Coefficient {col_j}: co-location group denominator sums are nonzero or unresolved within binary64 tolerance (ratio {:.3e}).",
            den_group_frob / den_raw_frob.max(f64::MIN_POSITIVE)
        )));
    }
    Ok(())
}

fn validate_common_inputs(common: &ScpcCommon<'_>) -> Result<f64, CoreError> {
    let (n, d, avc, coef, wj, cv_tolerance) = (
        common.n,
        common.d,
        common.avc,
        common.coef,
        common.wj,
        common.cv_tolerance,
    );
    if n < 2 || d == 0 || coef.is_empty() {
        return Err(CoreError::invalid_input(
            "invalid SCPC sample or coefficient dimensions",
        ));
    }
    let k_use = coef.len();
    if common.coords.len() != checked_len(&[n, d])? || wj.len() != checked_len(&[n, k_use])? {
        return Err(CoreError::invalid_input(
            "SCPC input array dimensions do not match",
        ));
    }
    if coef.iter().any(|v| !v.is_finite()) || wj.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input("SCPC inputs must be finite"));
    }
    if !avc.is_finite() || avc <= 0.0 || avc >= 1.0 {
        return Err(CoreError::calibration(
            "avc must lie strictly in (0, 1) and exceed the co-location fraction",
        ));
    }
    if !cv_tolerance.is_finite() || cv_tolerance <= 0.0 {
        return Err(CoreError::invalid_input(
            "cv_tolerance must be finite and strictly positive",
        ));
    }
    let m_obs = if let Some(cl) = common.cluster_id {
        if cl.len() < n {
            return Err(CoreError::invalid_input(
                "cluster_id length must be at least the number of clusters n",
            ));
        }
        let mut counts = vec![0usize; n];
        for &g in cl {
            if g >= n {
                return Err(CoreError::invalid_input(
                    "cluster_id entry is out of bounds for n clusters",
                ));
            }
            counts[g] += 1;
        }
        if counts.contains(&0) {
            return Err(CoreError::invalid_input(
                "every cluster index in 0..n must appear in cluster_id",
            ));
        }
        cl.len()
    } else {
        n
    };
    if common.uncond {
        if common.fe_id.is_some() {
            return Err(CoreError::invalid_input(
                "unconditional SCPC does not accept absorbed fe_id",
            ));
        }
    } else {
        if let Some(fe) = common.fe_id {
            if fe.len() != m_obs {
                return Err(CoreError::invalid_input(
                    "fe_id length must match the number of model observations",
                ));
            }
            let max_fe = *fe.iter().max().ok_or(CoreError::invalid_input(
                "fe_id must contain at least one element",
            ))?;
            if max_fe >= m_obs {
                return Err(CoreError::invalid_input(
                    "fe_id entry is out of bounds for observation count",
                ));
            }
            let mut fe_counts = vec![0usize; max_fe + 1];
            for &f in fe {
                fe_counts[f] += 1;
            }
            if fe_counts.contains(&0) {
                return Err(CoreError::invalid_input(
                    "every fixed-effect index in 0..n_fe must appear in fe_id",
                ));
            }
        }
        let xj = common.xj.ok_or(CoreError::invalid_input(
            "conditional SCPC requires xj direction matrix",
        ))?;
        let xjs = common.xjs.ok_or(CoreError::invalid_input(
            "conditional SCPC requires xjs scaling matrix",
        ))?;
        if xj.len() != checked_len(&[m_obs, k_use])? || xjs.len() != checked_len(&[m_obs, k_use])? {
            return Err(CoreError::invalid_input(
                "SCPC conditional xj/xjs dimensions do not match",
            ));
        }
        if xj.iter().any(|v| !v.is_finite()) || xjs.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input(
                "SCPC conditional directions must be finite",
            ));
        }
        if common.proj_rank > 0 {
            let expected = checked_len(&[m_obs, common.proj_rank])?;
            let u = common.proj_u.ok_or(CoreError::invalid_input(
                "conditional SCPC requires projection U factor",
            ))?;
            let v = common.proj_v.ok_or(CoreError::invalid_input(
                "conditional SCPC requires projection V factor",
            ))?;
            if u.len() != expected || v.len() != expected {
                return Err(CoreError::invalid_input(
                    "conditional projection factor dimensions do not match",
                ));
            }
            if u.iter().any(|val| !val.is_finite()) || v.iter().any(|val| !val.is_finite()) {
                return Err(CoreError::invalid_input(
                    "conditional projection factors must be finite",
                ));
            }
        }
    }
    Ok(cv_tolerance)
}

fn trim_basis_columns(
    weights: &[f64],
    n: usize,
    full_width: usize,
    width: usize,
) -> Result<Vec<f64>, CoreError> {
    let mut wfin = vec![0.0; checked_len(&[n, width])?];
    for (dst, src) in wfin
        .chunks_exact_mut(width)
        .zip(weights.chunks_exact(full_width))
    {
        dst.copy_from_slice(&src[..width]);
    }
    Ok(wfin)
}

// SCPC weights are homogeneous within each coefficient. Work in bounded units
// before projections and restore the score column's units only on its SE.
fn normalized_columns(values: &[f64], width: usize) -> (Vec<f64>, Vec<f64>) {
    let mut scales = vec![0.0_f64; width];
    for row in values.chunks_exact(width) {
        for (scale, &value) in scales.iter_mut().zip(row) {
            *scale = scale.max(value.abs());
        }
    }
    let mut normalized = values.to_vec();
    for row in normalized.chunks_exact_mut(width) {
        for (value, &scale) in row.iter_mut().zip(&scales) {
            if scale > 0.0 {
                *value /= scale;
            }
        }
    }
    (normalized, scales)
}

fn compute_uncond_stats(
    wfin: &[f64],
    wj: &[f64],
    n: usize,
    q: usize,
    coef: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    let k_use = coef.len();
    let width = q + 1;
    let mut projected = vec![0.0; checked_len(&[width, k_use])?];
    let (mut wj, scales) = normalized_columns(wj, k_use);
    let mut means = vec![0.0; k_use];
    for row in wj.chunks_exact(k_use) {
        for (mean, &value) in means.iter_mut().zip(row) {
            *mean += value;
        }
    }
    for mean in &mut means {
        *mean /= n as f64;
    }
    for row in wj.chunks_exact_mut(k_use) {
        for (value, mean) in row.iter_mut().zip(&means) {
            *value -= mean;
        }
    }
    linalg::multiply(wfin, &wj, &mut projected, width, n, k_use, true);
    let q_root = (q as f64).sqrt();
    let se_denom = q_root * (n as f64).sqrt();

    let mut se_vec = Vec::with_capacity(k_use);
    let mut tau_vec = Vec::with_capacity(k_use);
    for j in 0..k_use {
        let wj_norm = scaled_norm((0..n).map(|i| wj[i * k_use + j]));
        let norm = scaled_norm((1..width).map(|row| projected[row * k_use + j]));
        let se = (norm / se_denom) * scales[j];
        if norm <= SCALE_REL_TOL * wj_norm {
            return Err(CoreError::degenerate(
                "SCPC variance projection is degenerate",
            ));
        }
        if !se.is_finite() || se == 0.0 {
            return Err(CoreError::degenerate(
                "SCPC standard error is outside the floating-point range",
            ));
        }
        let tau = coef[j] / se;
        if !tau.is_finite() {
            return Err(CoreError::degenerate(
                "SCPC t-statistic is outside the floating-point range",
            ));
        }
        tau_vec.push(tau);
        se_vec.push(se);
    }
    Ok((se_vec, tau_vec))
}

#[allow(clippy::too_many_arguments)]
fn finalize_scpc_output(
    k_use: usize,
    q: usize,
    width: usize,
    oms_full: &[f64],
    full_width: usize,
    cv_loc_sol: CriticalSolution,
    coef: &[f64],
    se_vec: &[f64],
    tau_vec: &[f64],
    omsx_list: Option<&[Vec<f64>]>,
    cvs: bool,
    cv_tolerance: f64,
    wfin: Vec<f64>,
    mesh: DecayMesh,
    tied: bool,
    basis_metadata: BasisMetadata,
    is_nystrom: bool,
) -> Result<ScpcOutput, CoreError> {
    let q_root = (q as f64).sqrt();
    let cvfin = cv_loc_sol.cv;

    // Observed two-sided p-values MUST use inclusive tails at genuine atoms (`scpc.md` §5).
    let p_u = map_indices(k_use, |j| {
        let mut ws = ProbabilityWorkspace::new(q);
        ws.maximum(
            oms_full,
            full_width,
            tau_vec[j].abs() / q_root,
            TailKind::Inclusive,
            None,
        )
    })?;

    let cvs_uncond: Option<[f64; 4]> = if cvs {
        let vals = map_indices(EXTRA_CV_LEVELS.len(), |idx| {
            let mut ws = ProbabilityWorkspace::new(q);
            ws.critical_with_hint(
                oms_full,
                full_width,
                q,
                EXTRA_CV_LEVELS[idx],
                cv_tolerance,
                Some(cvfin),
            )
            .map(|sol| sol.cv)
        })?;
        Some([vals[0], vals[1], cvfin, vals[2]])
    } else {
        None
    };

    let mut scpcstats = vec![0.0; checked_len(&[k_use, 6])?];
    let mut critical_95 = vec![cvfin; k_use];
    let mut reject_95 = vec![false; k_use];
    let mut worst_mesh_index_coef: Vec<usize> = p_u.iter().map(|&(_, idx)| idx).collect();
    let mut scpccvs = if cvs {
        Some(vec![0.0; checked_len(&[k_use, 4])?])
    } else {
        None
    };

    if let Some(omsx_list) = omsx_list {
        let cond_results = map_indices(k_use, |j| {
            let omsx = &omsx_list[j];
            let mut ws = ProbabilityWorkspace::new(q);
            let cvx_sol = ws.critical_with_hint(omsx, width, q, 0.05, cv_tolerance, Some(cvfin))?;
            let (p_c, p_idx) = ws.maximum(
                omsx,
                width,
                tau_vec[j].abs() / q_root,
                TailKind::Inclusive,
                None,
            )?;
            let cond_cvs = if cvs {
                let extra = map_indices(EXTRA_CV_LEVELS.len(), |idx| {
                    let mut inner = ProbabilityWorkspace::new(q);
                    inner
                        .critical_with_hint(
                            omsx,
                            width,
                            q,
                            EXTRA_CV_LEVELS[idx],
                            cv_tolerance,
                            Some(cvx_sol.cv),
                        )
                        .map(|sol| sol.cv)
                })?;
                Some([extra[0], extra[1], cvx_sol.cv, extra[2]])
            } else {
                None
            };
            Ok((p_c, p_idx, cvx_sol.cv, cond_cvs))
        })?;

        for j in 0..k_use {
            let (p_c, p_c_idx, cvx, cond_cvs) = cond_results[j];
            let (p_final, worst_idx) = if p_c > p_u[j].0 {
                (p_c, p_c_idx)
            } else {
                p_u[j]
            };
            worst_mesh_index_coef[j] = worst_idx;
            let cv = cvfin.max(cvx);
            critical_95[j] = cv;
            reject_95[j] = tau_vec[j].abs() > cv;
            let row = &mut scpcstats[j * 6..(j + 1) * 6];
            row[0] = coef[j];
            row[1] = se_vec[j];
            row[2] = tau_vec[j];
            row[3] = p_final;
            row[4] = coef[j] - cv * se_vec[j];
            row[5] = coef[j] + cv * se_vec[j];

            if let (Some(out_cvs), Some(uncond_cvs), Some(c_cvs)) =
                (scpccvs.as_mut(), cvs_uncond.as_ref(), cond_cvs.as_ref())
            {
                let row = &mut out_cvs[j * 4..(j + 1) * 4];
                for idx in 0..4 {
                    row[idx] = uncond_cvs[idx].max(c_cvs[idx]);
                }
            }
        }
    } else {
        for j in 0..k_use {
            reject_95[j] = tau_vec[j].abs() > cvfin;
            let row = &mut scpcstats[j * 6..(j + 1) * 6];
            row[0] = coef[j];
            row[1] = se_vec[j];
            row[2] = tau_vec[j];
            row[3] = p_u[j].0;
            row[4] = coef[j] - cvfin * se_vec[j];
            row[5] = coef[j] + cvfin * se_vec[j];
        }
        if let (Some(out_cvs), Some(uncond_cvs)) = (scpccvs.as_mut(), cvs_uncond.as_ref()) {
            for row in out_cvs.chunks_exact_mut(4) {
                row.copy_from_slice(uncond_cvs);
            }
        }
    }

    let mut advisory_flags = AdvisoryFlags::empty().with(AdvisoryFlags::FINITE_MESH_CALIBRATION);
    if basis_metadata.q_effective >= 40 {
        advisory_flags.insert(AdvisoryFlags::LARGE_Q);
    }
    if basis_metadata.all_positive_directions_used == Some(true) {
        advisory_flags.insert(AdvisoryFlags::ALL_POSITIVE_DIRECTIONS);
    }
    if is_nystrom {
        advisory_flags.insert(AdvisoryFlags::NYSTROM_APPROXIMATION);
    }

    Ok(ScpcOutput {
        scpcstats,
        scpccvs,
        critical_95,
        distance_scale: 1.0,
        wfin,
        c0: mesh.summary.c0_phys.expect("calibrated physical c0"),
        cmax: mesh.summary.c_end_phys.expect("physical mesh end"),
        cvfin,
        q,
        tied,
        diameter: mesh.summary.diameter,
        c0_norm: mesh.summary.c0_norm.expect("normalized c0"),
        c_end_norm: mesh.summary.c_end_norm.expect("normalized c_end"),
        colocation_fraction: mesh.summary.colocation_fraction,
        d_min_norm: mesh.summary.d_min_norm,
        distance_units: mesh.summary.distance_units,
        rate_units: mesh.summary.rate_units,
        mesh_rates_norm: mesh.rates_norm,
        mesh_rates_phys: mesh.rates_phys,
        calibration_status: CalibrationStatus::FiniteGrid,
        basis_metadata,
        mesh_summary: mesh.summary,
        advisory_flags,
        reject_95,
        cv_loc_bracket: cv_loc_sol.bracket,
        worst_mesh_index_loc: cv_loc_sol.max_index,
        worst_mesh_index_coef,
    })
}

struct ScpcPhaseOne<'a> {
    geom: UnitDiameterGeometry<'a>,
    mesh: DecayMesh,
    oms_full: Vec<f64>,
    full_width: usize,
    q: usize,
    cv_loc_sol: CriticalSolution,
    wfin: Vec<f64>,
    basis_metadata: BasisMetadata,
    tied: bool,
    approx: bool,
}

fn project_conditional_weights(
    geom: &UnitDiameterGeometry<'_>,
    wfin: &[f64],
    q: usize,
    common: &ScpcCommon<'_>,
    residualize: Option<&Residualize<'_>>,
) -> Result<Vec<Vec<f64>>, CoreError> {
    let k_use = common.coef.len();
    let (xj, _) = normalized_columns(common.xj.expect("validated conditional xj"), k_use);
    let xjs = common.xjs.expect("validated conditional xjs");
    let width = q + 1;
    let project_col = |j, host: Option<&Residualize<'_>>| {
        let wx = conditional_basis(wfin, q, common, &xj, xjs, j, host)?;
        check_colocation_group_degeneracy(&wx, wfin, common, j, geom.locations(), width)?;
        Ok(normalize_covariance_basis(wx))
    };
    if residualize.is_some() {
        (0..k_use).map(|j| project_col(j, residualize)).collect()
    } else {
        map_indices(k_use, |j| project_col(j, None))
    }
}

fn finish_scpc_pipeline(
    phase1: ScpcPhaseOne<'_>,
    common: &ScpcCommon<'_>,
    residualize: Option<&Residualize<'_>>,
) -> Result<ScpcOutput, CoreError> {
    let k_use = common.coef.len();
    let width = phase1.q + 1;
    // Host fixed-effect callbacks execute strictly on the initiating thread without requiring Sync.
    let precomputed_wx = (!common.uncond && residualize.is_some())
        .then(|| {
            project_conditional_weights(&phase1.geom, &phase1.wfin, phase1.q, common, residualize)
        })
        .transpose()?;

    run_with_threads(common.nthreads, || {
        let wx_list = if common.uncond {
            None
        } else if precomputed_wx.is_some() {
            precomputed_wx
        } else {
            Some(project_conditional_weights(
                &phase1.geom,
                &phase1.wfin,
                phase1.q,
                common,
                None,
            )?)
        };

        let (se_vec, tau_vec) =
            compute_uncond_stats(&phase1.wfin, common.wj, common.n, phase1.q, common.coef)?;
        let omsx_list = wx_list
            .map(|wx| {
                let wx_refs: Vec<&[f64]> = wx.iter().map(Vec::as_slice).collect();
                let widths = vec![width; k_use];
                project_mesh_omegas(&phase1.geom, &wx_refs, &widths, &phase1.mesh.rates_norm)
            })
            .transpose()?;

        finalize_scpc_output(
            k_use,
            phase1.q,
            width,
            &phase1.oms_full,
            phase1.full_width,
            phase1.cv_loc_sol,
            common.coef,
            &se_vec,
            &tau_vec,
            omsx_list.as_deref(),
            common.cvs,
            common.cv_tolerance,
            phase1.wfin,
            phase1.mesh,
            phase1.tied,
            phase1.basis_metadata,
            phase1.approx,
        )
    })?
}

fn run_scpc_with_projection(
    common: ScpcCommon<'_>,
    mode: ScpcMode,
    residualize: Option<&Residualize<'_>>,
) -> Result<ScpcOutput, CoreError> {
    validate_common_inputs(&common)?;
    let n = common.n;
    if let ScpcMode::Nystrom {
        landmarks, samples, ..
    } = mode
    {
        if landmarks < 2 || samples == 0 {
            return Err(CoreError::invalid_input(
                "invalid Nystrom landmark or sampling parameters",
            ));
        }
    }
    let (exact, q_limit, subsets_opt) = match mode {
        ScpcMode::Exact => (true, n - 1, None),
        ScpcMode::Nystrom {
            seed,
            landmarks,
            samples,
        } => {
            let m = landmarks.min(n);
            (false, m - 1, Some(generate_landmarks(n, m, samples, seed)?))
        }
    };

    let phase1 = run_with_threads(
        common.nthreads,
        || -> Result<ScpcPhaseOne<'_>, CoreError> {
            let geom = UnitDiameterGeometry::new(common.coords, n, common.d, common.metric, exact)?;
            let mesh = DecayMesh::build(&geom, common.avc, false)?;
            let c0_norm = mesh.summary.c0_norm.expect("calibrated normalized c0");
            let c0_phys = mesh.summary.c0_phys.expect("calibrated physical c0");
            let distmat = exact.then(|| geom.dense_norm_matrix()).transpose()?;

            let mut qmax = q_limit.min(INITIAL_PREFIX_LIMIT);
            let (weights, candidates, tied, mut basis_metadata, oms_full, q, cv_loc_sol) = loop {
                qmax = qmax.min(q_limit);
                let (weights, candidates, cutoff_tied, more_positive, tied, meta) =
                    match (distmat.as_deref(), subsets_opt.as_deref()) {
                        (Some(dm), None) => {
                            let b: ScpcBasis = scpc_basis_with_op_size(dm, n, c0_norm, qmax, n)?;
                            let meta = b.metadata(qmax, qmax);
                            (
                                b.weights,
                                b.candidates,
                                b.cutoff_tied,
                                b.more_positive,
                                b.tied,
                                meta,
                            )
                        }
                        (None, Some(subsets)) => {
                            let lb = landmark_basis_prepared(
                                &geom, subsets, c0_norm, c0_phys, qmax, true,
                            )?;
                            (
                                lb.weights,
                                lb.candidates,
                                lb.cutoff_tied,
                                lb.more_positive,
                                lb.tied,
                                lb.metadata,
                            )
                        }
                        _ => unreachable!(),
                    };
                if cutoff_tied {
                    if qmax < q_limit {
                        qmax = q_limit.min(qmax * 2);
                        continue;
                    }
                    return Err(if exact {
                        CoreError::tied("requested prefix splits a positive block within SCPC dimension limit")
                        .with_message(format!(
                            "SCPC prefix q={qmax} splits a tied positive eigenspace at the sample dimension limit."
                        ))
                    } else {
                        CoreError::tied("Nyström component limit splits the leading eigenspace; increase landmarks or request exact SCPC")
                    });
                }
                let full_width = qmax + 1;
                let oms = project_mesh_omegas(&geom, &[&weights], &[full_width], &mesh.rates_norm)?
                    .remove(0);
                let Some((q_opt, cv_sol)) =
                    select_final_q(&oms, full_width, &candidates, common.cv_tolerance)?
                else {
                    let tau = crate::basis::tau_floor(n);
                    return Err(CoreError::degenerate(
                        "SCPC has no complete positive spatial eigenspace",
                    )
                    .with_message(format!(
                        "SCPC has no complete positive spatial block (tau_floor={tau:.3e})."
                    )));
                };
                let max_cand = *candidates.last().unwrap();
                if q_opt == max_cand && more_positive && qmax < q_limit {
                    qmax = q_limit.min(qmax * 2);
                    continue;
                }
                break (weights, candidates, tied, meta, oms, q_opt, cv_sol);
            };
            drop(distmat);

            basis_metadata.q_effective = q;
            if exact {
                let max_pos = *candidates.last().unwrap();
                if basis_metadata.total_positive_rank.is_some() {
                    basis_metadata.all_positive_directions_used = Some(q == max_pos);
                }
            } else {
                basis_metadata.all_positive_directions_used =
                    basis_metadata.total_positive_rank.map(|r| q == r);
            }
            let full_width = qmax + 1;
            let wfin = trim_basis_columns(&weights, n, full_width, q + 1)?;
            Ok(ScpcPhaseOne {
                geom,
                mesh,
                oms_full,
                full_width,
                q,
                cv_loc_sol,
                wfin,
                basis_metadata,
                tied,
                approx: !exact,
            })
        },
    )??;

    finish_scpc_pipeline(phase1, &common, residualize)
}

#[cfg(test)]
pub fn run_exact_scpc(req: &ExactScpcRequest<'_>) -> Result<ScpcOutput, CoreError> {
    run_scpc_with_projection(req.into(), ScpcMode::Exact, None)
}

pub(crate) fn run_exact_scpc_prepared(
    req: &ExactScpcRequest<'_>,
    residualize: Option<&Residualize<'_>>,
    raw_ols: Option<(&[f64], usize, &[f64])>,
) -> Result<ScpcOutput, CoreError> {
    let mut common: ScpcCommon<'_> = req.into();
    common.raw_ols = raw_ols;
    run_scpc_with_projection(common, ScpcMode::Exact, residualize)
}

#[cfg(test)]
pub fn run_approx_scpc(req: &ApproxScpcRequest<'_>) -> Result<ScpcOutput, CoreError> {
    run_approx_scpc_prepared(req, None, None)
}

pub(crate) fn run_approx_scpc_prepared(
    req: &ApproxScpcRequest<'_>,
    residualize: Option<&Residualize<'_>>,
    raw_ols: Option<(&[f64], usize, &[f64])>,
) -> Result<ScpcOutput, CoreError> {
    let mut common: ScpcCommon<'_> = req.into();
    common.raw_ols = raw_ols;
    run_scpc_with_projection(
        common,
        ScpcMode::Nystrom {
            seed: req.seed,
            landmarks: req.landmarks,
            samples: req.samples,
        },
        residualize,
    )
}

#[cfg(test)]
mod tests;
