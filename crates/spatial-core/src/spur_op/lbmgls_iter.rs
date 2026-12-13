//! Matrix-free large-N LBM-GLS whitening via Hale-Higham-Trefethen rational
//! quadrature and simultaneous active-set block-PCG with shifted Vecchia
//! preconditioning (`spec/0.6.0/half-life-and-transforms.md` §7.2).

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::f64::consts::PI;

use rayon::prelude::*;

use crate::covariance::{self, Kernel};
use crate::distance::{Metric, UnitDiameterGeometry};
use crate::preparation::center_scaled;
use crate::spur_op::center_columns;
use crate::spur_op::transform::LBM_GLS_EIG_TOL;
use crate::threads::{collect_mapped, use_parallel};
use crate::{checked_len, CoreError};

const K_VECCHIA: usize = 16;
const VP_BATCH: usize = 256;
const MAX_PCG_ITERS: usize = 250;
const PCG_REL_TOL: f64 = 1e-11;
const HHT_REL_TOL: f64 = 1e-11;
const MIN_NEAR_CUTOFF: f64 = 1e-8;

#[derive(Debug)]
pub(super) enum IterativeLbmGlsOutcome {
    Solved {
        values: Vec<f64>,
        whitening_rank: usize,
    },
    NearCutoff,
}

fn extract_unique_coords(geom: &UnitDiameterGeometry<'_>) -> Result<Vec<f64>, CoreError> {
    let locations = geom.locations();
    let d = geom.dim();
    let coords = geom.coordinates();
    let mut out = Vec::with_capacity(checked_len(&[locations.distinct_count(), d])?);
    for &rep in &locations.representatives {
        out.extend_from_slice(&coords[rep * d..(rep + 1) * d]);
    }
    Ok(out)
}

/// Exact observation-to-unique-site projection (`Q^T Q = I_m`, `n` obs -> `m` sites).
pub(super) struct UniqueSiteReduction<'a> {
    n_obs: usize,
    pub(super) m: usize,
    pub(super) unweighted: bool,
    site_of_obs: &'a [usize],
    counts: Vec<f64>,
    pub(super) sqrt_w: Vec<f64>,
    inv_sqrt_w: Vec<f64>,
    pub(super) geom: &'a UnitDiameterGeometry<'a>,
}

impl<'a> UniqueSiteReduction<'a> {
    fn new(n_obs: usize, site_of_obs: &'a [usize], geom: &'a UnitDiameterGeometry<'a>) -> Self {
        let m = geom.n();
        let unweighted = m == n_obs;
        let mut counts = vec![0.0_f64; m];
        if unweighted {
            counts.fill(1.0);
        } else {
            for &site in site_of_obs {
                counts[site] += 1.0;
            }
        }
        let mut sqrt_w = Vec::with_capacity(m);
        let mut inv_sqrt_w = Vec::with_capacity(m);
        for &c in &counts {
            let sw = c.sqrt();
            sqrt_w.push(sw);
            inv_sqrt_w.push(sw.recip());
        }
        Self {
            n_obs,
            m,
            unweighted,
            site_of_obs,
            counts,
            sqrt_w,
            inv_sqrt_w,
            geom,
        }
    }

    /// Apply `M_w = I_m - sqrt(w) sqrt(w)^T / n_obs` in-place on `m x cols` row-major buffer.
    pub(super) fn project_mw(&self, buf: &mut [f64], cols: usize) {
        if self.unweighted {
            center_columns(buf, self.m, cols);
            return;
        }
        let inv_n = (self.n_obs as f64).recip();
        if cols == 1 {
            let mean: f64 = buf
                .iter()
                .zip(&self.sqrt_w)
                .map(|(&val, &sw)| sw * val)
                .sum::<f64>()
                * inv_n;
            for (val, &sw) in buf.iter_mut().zip(&self.sqrt_w) {
                *val -= sw * mean;
            }
            return;
        }
        let mut means = vec![0.0_f64; cols];
        for (row, &sw) in buf.chunks_exact(cols).zip(&self.sqrt_w) {
            for (acc, &val) in means.iter_mut().zip(row) {
                *acc += sw * val;
            }
        }
        for acc in &mut means {
            *acc *= inv_n;
        }
        for (row, &sw) in buf.chunks_exact_mut(cols).zip(&self.sqrt_w) {
            for (val, &mu) in row.iter_mut().zip(&means) {
                *val -= sw * mu;
            }
        }
    }

    /// Form `B = M_w (Q^T Y_c)` (`m x cols`) from observation-centered `Y_c`.
    pub(super) fn reduce_rhs(
        &self,
        centered_y: &[f64],
        cols: usize,
    ) -> Result<Vec<f64>, CoreError> {
        if self.unweighted {
            let mut b = centered_y.to_vec();
            self.project_mw(&mut b, cols);
            return Ok(b);
        }
        let mut b = crate::zeroed(&[self.m, cols], "LBM-GLS reduced RHS")?;
        for (obs_row, &site) in centered_y.chunks_exact(cols).zip(self.site_of_obs) {
            let dst = &mut b[site * cols..(site + 1) * cols];
            for (d, &s) in dst.iter_mut().zip(obs_row) {
                *d += s;
            }
        }
        for (row, &isw) in b.chunks_exact_mut(cols).zip(&self.inv_sqrt_w) {
            for v in row {
                *v *= isw;
            }
        }
        self.project_mw(&mut b, cols);
        Ok(b)
    }

    /// Lift reduced solution `x_sum` (`m x cols`) back via `Q` (`n_obs x cols`).
    pub(super) fn lift_output(&self, x_sum: &[f64], cols: usize) -> Result<Vec<f64>, CoreError> {
        if self.unweighted {
            let mut out = x_sum.to_vec();
            center_columns(&mut out, self.n_obs, cols);
            return Ok(out);
        }
        let mut out = crate::zeroed(&[self.n_obs, cols], "LBM-GLS output")?;
        for (dst, &site) in out.chunks_exact_mut(cols).zip(self.site_of_obs) {
            let src = &x_sum[site * cols..(site + 1) * cols];
            let isw = self.inv_sqrt_w[site];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = s * isw;
            }
        }
        center_columns(&mut out, self.n_obs, cols);
        Ok(out)
    }

    /// Compute `AP = Sigma_w P` (`m x total_cols`) using a single tiled kernel pass.
    fn apply_sigma_w(
        &self,
        p: &[f64],
        total_cols: usize,
        out: &mut [f64],
    ) -> Result<(), CoreError> {
        let expected = checked_len(&[self.m, total_cols])?;
        if p.len() != expected || out.len() != expected {
            return Err(CoreError::invalid_input(
                "Sigma_w multiply buffer length mismatch",
            ));
        }
        let mut rhs = p.to_vec();
        self.project_mw(&mut rhs, total_cols);
        if !self.unweighted {
            for (row, &sw) in rhs.chunks_exact_mut(total_cols).zip(&self.sqrt_w) {
                for v in row {
                    *v *= sw;
                }
            }
        }
        covariance::multiply_kernel_tiles(
            self.m,
            Kernel::Brownian,
            &rhs,
            total_cols,
            |r0, r1, nr, nc, tile| self.geom.fill_tile_norm(r0, r1, nr, nc, tile),
            out,
        )?;
        if !self.unweighted {
            for (row, &sw) in out.chunks_exact_mut(total_cols).zip(&self.sqrt_w) {
                for v in row {
                    *v *= sw;
                }
            }
        }
        self.project_mw(out, total_cols);
        Ok(())
    }
}

/// Hale-Higham-Trefethen (2008, Method 3) rational quadrature nodes and weights
/// for `z^{-1/2} ≈ sum_j w_j / (z + s_j)` over `z in [lam_min, lam_max]`.
pub(super) fn hht_inv_sqrt_quadrature(
    lam_min: f64,
    lam_max: f64,
    rel_tol: f64,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    if !lam_min.is_finite() || !lam_max.is_finite() || lam_min <= 0.0 || lam_max < lam_min {
        return Err(CoreError::invalid_input(
            "invalid spectral bracket for rational quadrature",
        ));
    }
    if lam_max <= lam_min * (1.0 + 1e-12) {
        return Ok((vec![lam_min], vec![2.0 * lam_min.sqrt()]));
    }
    let kp = (lam_min / lam_max).sqrt();
    if kp == 0.0 {
        return Err(CoreError::numerical_accuracy(
            "spectral condition number exceeds f64 range for HHT quadrature",
        ));
    }
    let k2 = 1.0 - lam_min / lam_max;
    let mut a = 1.0_f64;
    let mut b = kp;
    let mut ratios = Vec::with_capacity(24);
    while (a - b).abs() > 1e-15 * a {
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        let c_next = 0.5 * (a - b);
        ratios.push(c_next / a_next);
        a = a_next;
        b = b_next;
    }
    let big_k = 0.5 * PI / a;
    let scale = (2.0_f64).powi(ratios.len() as i32) * a;
    let eval_small = |u: f64| -> (f64, f64, f64) {
        let mut phi = scale * u;
        for &r in ratios.iter().rev() {
            phi = 0.5 * (phi + (r * phi.sin()).clamp(-1.0, 1.0).asin());
        }
        let sn = phi.sin();
        let cn = phi.cos();
        let dn = (kp * kp + k2 * cn * cn).sqrt();
        (sn, cn, dn)
    };
    let build_rule = |nq: usize| -> (Vec<f64>, Vec<f64>) {
        let mut shifts = Vec::with_capacity(nq);
        let mut weights = Vec::with_capacity(nq);
        let root_m = lam_min.sqrt();
        let pref = 2.0 * root_m * big_k / (PI * (nq as f64));
        for j in 0..nq {
            let u = ((j as f64) + 0.5) * big_k / (nq as f64);
            let (sn, cn, dn) = if u <= 0.5 * big_k {
                eval_small(u)
            } else {
                let (sc, cc, dc) = eval_small(big_k - u);
                (cc / dc, kp * sc / dc, kp / dc)
            };
            let t = sn / cn;
            shifts.push(lam_min * t * t);
            weights.push(pref * dn / (cn * cn));
        }
        (shifts, weights)
    };

    let ratio = lam_max / lam_min;
    for nq in (12..=64).step_by(2) {
        let (shifts, weights) = build_rule(nq);
        let mut max_err = 0.0_f64;
        for i in 0..=256 {
            let z = lam_min * ratio.powf((i as f64) / 256.0);
            let approx: f64 = weights
                .iter()
                .zip(&shifts)
                .map(|(&w, &s)| w / (z + s))
                .sum();
            let err = (approx * z.sqrt() - 1.0).abs();
            if err > max_err {
                max_err = err;
            }
        }
        if max_err < rel_tol {
            return Ok((shifts, weights));
        }
    }
    Err(CoreError::numerical_accuracy(
        "HHT rational quadrature did not achieve target accuracy",
    ))
}

#[derive(Clone, Copy)]
struct HeapEntry {
    dist: f64,
    canon_rank: usize,
    site: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.canon_rank == other.canon_rank
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.dist
            .total_cmp(&other.dist)
            .then_with(|| self.canon_rank.cmp(&other.canon_rank))
    }
}

fn sphere_antipodal_norm(geom: &UnitDiameterGeometry<'_>) -> Option<f64> {
    let radius = match geom.metric() {
        Metric::Euclidean => return None,
        Metric::GreatCircleLatLon | Metric::GreatCircleLonLat => crate::EARTH_RADIUS_M,
        Metric::GreatCircle { radius } => radius,
    };
    let pi_norm = (PI * radius) / geom.diameter;
    (pi_norm < 2.0).then_some(pi_norm)
}

#[inline]
fn graph_dist(
    geom: &UnitDiameterGeometry<'_>,
    antipodal_norm: Option<f64>,
    i: usize,
    j: usize,
) -> f64 {
    let d = geom.dist_norm(i, j);
    if let Some(pi_norm) = antipodal_norm {
        d.min((pi_norm - d).max(0.0))
    } else {
        d
    }
}

struct VpNode {
    site: usize,
    canon_rank: usize,
    split: f64,
    near: Option<Box<VpNode>>,
    far: Option<Box<VpNode>>,
}

impl VpNode {
    fn build(
        points: &mut [(usize, usize)],
        geom: &UnitDiameterGeometry<'_>,
        antipodal_norm: Option<f64>,
    ) -> Option<Box<Self>> {
        let (last, children) = points.split_last_mut()?;
        let (site, canon_rank) = *last;
        let mut node = Self {
            site,
            canon_rank,
            split: 0.0,
            near: None,
            far: None,
        };
        if !children.is_empty() {
            let mut ranked: Vec<(usize, usize, f64)> = children
                .iter()
                .map(|&(j, cr)| (j, cr, graph_dist(geom, antipodal_norm, site, j)))
                .collect();
            let mid = ranked.len() / 2;
            ranked.select_nth_unstable_by(mid, |a, b| a.2.total_cmp(&b.2).then(a.1.cmp(&b.1)));
            node.split = ranked[mid].2;
            for (dst, (j, cr, _)) in children.iter_mut().zip(ranked) {
                *dst = (j, cr);
            }
            let (near, far) = children.split_at_mut(mid);
            node.near = Self::build(near, geom, antipodal_norm);
            node.far = Self::build(far, geom, antipodal_norm);
        }
        Some(Box::new(node))
    }

    fn search(
        &self,
        geom: &UnitDiameterGeometry<'_>,
        antipodal_norm: Option<f64>,
        query: usize,
        k: usize,
        heap: &mut BinaryHeap<HeapEntry>,
    ) {
        let dist = graph_dist(geom, antipodal_norm, query, self.site);
        push_candidate(
            heap,
            k,
            HeapEntry {
                dist,
                canon_rank: self.canon_rank,
                site: self.site,
            },
        );
        let (first, second) = if dist <= self.split {
            (&self.near, &self.far)
        } else {
            (&self.far, &self.near)
        };
        if let Some(first) = first {
            first.search(geom, antipodal_norm, query, k, heap);
        }
        let limit = if heap.len() < k {
            f64::INFINITY
        } else {
            heap.peek().map_or(f64::INFINITY, |e| e.dist)
        };
        let margin = 4.0 * f64::EPSILON.sqrt() * dist.max(self.split);
        if (dist - self.split).abs() <= limit + margin {
            if let Some(second) = second {
                second.search(geom, antipodal_norm, query, k, heap);
            }
        }
    }
}

#[inline]
fn push_candidate(heap: &mut BinaryHeap<HeapEntry>, k: usize, entry: HeapEntry) {
    if heap.len() < k {
        heap.push(entry);
    } else if let Some(&worst) = heap.peek() {
        if entry < worst {
            heap.pop();
            heap.push(entry);
        }
    }
}

/// Deterministic canonical-order greedy maximin ordering + exact `k_nn` predecessors.
/// For global spherical data (`antipodal_norm.is_some()`), uses the projective-plane
/// distance `min(d, pi_norm - d)` so antipodal couplings are preconditioned directly.
fn build_maximin_vecchia_graph(
    reduction: &UniqueSiteReduction<'_>,
    k_nn: usize,
) -> (Vec<usize>, Vec<Vec<usize>>, f64) {
    let m = reduction.m;
    let geom = reduction.geom;
    let antipodal_norm = sphere_antipodal_norm(geom);
    let canon = geom.coordinate_order();
    let mut canon_rank = vec![0usize; m];
    for (rank, &site) in canon.iter().enumerate() {
        canon_rank[site] = rank;
    }

    let mut order = Vec::with_capacity(m);
    let mut used = vec![false; m];
    let first = canon[0];
    order.push(first);
    used[first] = true;

    let par = use_parallel() && m >= 1024;
    let mut min_d: Vec<f64> = collect_mapped(0..m, par, |j| {
        if j == first {
            0.0
        } else {
            graph_dist(geom, antipodal_norm, first, j)
        }
    });

    let better = |a: (f64, usize, usize), b: (f64, usize, usize)| -> (f64, usize, usize) {
        match a.0.total_cmp(&b.0) {
            Ordering::Greater => a,
            Ordering::Less => b,
            Ordering::Equal => {
                if a.1 <= b.1 {
                    a
                } else {
                    b
                }
            }
        }
    };

    for _pos in 1..m {
        let next = if par {
            min_d
                .par_iter()
                .zip(used.par_iter())
                .zip(canon_rank.par_iter())
                .enumerate()
                .filter(|(_, ((_, &u), _))| !u)
                .map(|(idx, ((&d, _), &cr))| (d, cr, idx))
                .reduce(|| (-1.0_f64, usize::MAX, 0usize), better)
                .2
        } else {
            (0..m)
                .filter(|&idx| !used[idx])
                .map(|idx| (min_d[idx], canon_rank[idx], idx))
                .fold((-1.0_f64, usize::MAX, 0usize), better)
                .2
        };
        used[next] = true;
        order.push(next);
        let update_slot = |(j, (slot, &u)): (usize, (&mut f64, &bool))| {
            if !u {
                let d = graph_dist(geom, antipodal_norm, next, j);
                if d < *slot {
                    *slot = d;
                }
            }
        };
        if par {
            min_d
                .par_iter_mut()
                .zip(used.par_iter())
                .enumerate()
                .for_each(update_slot);
        } else {
            min_d
                .iter_mut()
                .zip(used.iter())
                .enumerate()
                .for_each(update_slot);
        }
    }

    // Build exact k_nn nearest predecessors in chunks using VP-tree + intra-batch linear scan.
    let mut preds = vec![Vec::new(); m];
    let mut min_local_wd = f64::INFINITY;
    let mut anti_min1 = f64::INFINITY;
    let mut anti_min2 = f64::INFINITY;
    let mut start = 0usize;
    while start < m {
        let end = (start + VP_BATCH).min(m);
        let tree = if start > 0 {
            let mut prev: Vec<(usize, usize)> =
                order[..start].iter().map(|&s| (s, canon_rank[s])).collect();
            VpNode::build(&mut prev, geom, antipodal_norm)
        } else {
            None
        };
        let query_pos = |pos: usize| -> (Vec<usize>, f64, f64) {
            if pos == 0 {
                return (Vec::new(), f64::INFINITY, f64::INFINITY);
            }
            let site_i = order[pos];
            let mut heap = BinaryHeap::with_capacity(k_nn + 1);
            if let Some(ref root) = tree {
                root.search(geom, antipodal_norm, site_i, k_nn, &mut heap);
            }
            for &site_p in &order[start..pos] {
                push_candidate(
                    &mut heap,
                    k_nn,
                    HeapEntry {
                        dist: graph_dist(geom, antipodal_norm, site_i, site_p),
                        canon_rank: canon_rank[site_p],
                        site: site_p,
                    },
                );
            }
            let mut items: Vec<HeapEntry> = heap.into_vec();
            items.sort_unstable();
            let wi = reduction.counts[site_i];
            let mut edge_local_min = f64::INFINITY;
            let mut edge_anti_min = f64::INFINITY;
            let mut nbrs = Vec::with_capacity(items.len());
            for item in items {
                let eff_w = (wi * reduction.counts[item.site]) / (wi + reduction.counts[item.site]);
                let d_true = geom.dist_norm(site_i, item.site);
                if let Some(pi_norm) = antipodal_norm.filter(|&pn| d_true > 0.5 * pn) {
                    edge_anti_min = edge_anti_min.min(eff_w * (pi_norm - d_true).max(0.0));
                } else {
                    edge_local_min = edge_local_min.min(eff_w * d_true);
                }
                nbrs.push(item.site);
            }
            (nbrs, edge_local_min, edge_anti_min)
        };
        let batch_out: Vec<(Vec<usize>, f64, f64)> = if use_parallel() && (end - start) >= 32 {
            (start..end).into_par_iter().map(query_pos).collect()
        } else {
            (start..end).map(query_pos).collect()
        };
        for (pos, (nbrs, edge_local_min, edge_anti_min)) in (start..end).zip(batch_out) {
            if edge_local_min < min_local_wd {
                min_local_wd = edge_local_min;
            }
            if edge_anti_min < anti_min1 {
                anti_min2 = anti_min1;
                anti_min1 = edge_anti_min;
            } else if edge_anti_min < anti_min2 {
                anti_min2 = edge_anti_min;
            }
            preds[pos] = nbrs;
        }
        start = end;
    }

    (order, preds, min_local_wd.min(anti_min2))
}

struct ShiftedVecchiaPrec {
    m: usize,
    u_row_ptr: Vec<usize>,
    u_col_idx: Vec<usize>,
    u_vals: Vec<f64>,
    ut_row_ptr: Vec<usize>,
    ut_col_idx: Vec<usize>,
    ut_vals: Vec<f64>,
    g: Vec<f64>,
    inv_gamma: f64,
}

impl ShiftedVecchiaPrec {
    fn build(
        reduction: &UniqueSiteReduction<'_>,
        order: &[usize],
        preds: &[Vec<usize>],
        sigma: f64,
    ) -> Result<Self, CoreError> {
        let m = reduction.m;
        let geom = reduction.geom;
        let c_val = sphere_antipodal_norm(geom).map_or(1.0, |pi_norm| 0.25 * pi_norm);
        let compute_row = |pos_i: usize| -> Vec<(usize, f64)> {
            let i = order[pos_i];
            let nb = &preds[pos_i];
            let k = nb.len();
            debug_assert!(k <= K_VECCHIA);
            let s_ii = c_val * reduction.counts[i] + sigma;
            if k == 0 {
                return vec![(i, s_ii.sqrt().recip())];
            }
            let sw_i = reduction.sqrt_w[i];
            let mut mat = [0.0_f64; K_VECCHIA * K_VECCHIA];
            let mut rhs = [0.0_f64; K_VECCHIA];
            for a in 0..k {
                let sa = nb[a];
                let sw_a = reduction.sqrt_w[sa];
                rhs[a] = sw_a * sw_i * (c_val - 0.5 * geom.dist_norm(sa, i));
                for b in 0..=a {
                    let sb = nb[b];
                    let sw_b = reduction.sqrt_w[sb];
                    let mut val = sw_a * sw_b * (c_val - 0.5 * geom.dist_norm(sa, sb));
                    if a == b {
                        val += sigma;
                    }
                    mat[a * k + b] = val;
                }
            }
            let s_ni = rhs;
            // Inline Cholesky L L^T = mat.
            for r in 0..k {
                for c in 0..r {
                    let mut dot = mat[r * k + c];
                    for t in 0..c {
                        dot -= mat[r * k + t] * mat[c * k + t];
                    }
                    mat[r * k + c] = dot / mat[c * k + c];
                }
                let mut diag = mat[r * k + r];
                for t in 0..r {
                    let v = mat[r * k + t];
                    diag -= v * v;
                }
                if !diag.is_finite() || diag <= 0.0 {
                    diag = (0.5 * sigma).max(1e-18);
                }
                mat[r * k + r] = diag.sqrt();
            }
            // Forward solve L y = rhs, then backward solve L^T w = y (stored in rhs).
            for r in 0..k {
                let mut sum = rhs[r];
                for c in 0..r {
                    sum -= mat[r * k + c] * rhs[c];
                }
                rhs[r] = sum / mat[r * k + r];
            }
            let mut s_ni_dot_w = 0.0_f64;
            for r in (0..k).rev() {
                let mut sum = rhs[r];
                for c in (r + 1)..k {
                    sum -= mat[c * k + r] * rhs[c];
                }
                let w_r = sum / mat[r * k + r];
                rhs[r] = w_r;
                s_ni_dot_w += w_r * s_ni[r];
            }
            let cond_var = (s_ii - s_ni_dot_w).max(0.5 * sigma).max(1e-18);
            let inv_sd = cond_var.sqrt().recip();
            let mut entries = Vec::with_capacity(k + 1);
            entries.push((i, inv_sd));
            for a in 0..k {
                entries.push((nb[a], -inv_sd * rhs[a]));
            }
            entries
        };

        let row_entries: Vec<Vec<(usize, f64)>> =
            collect_mapped(0..m, use_parallel() && m >= 512, compute_row);

        let mut u_row_ptr = Vec::with_capacity(m + 1);
        let mut total_nnz = 0usize;
        u_row_ptr.push(0);
        for entries in &row_entries {
            total_nnz += entries.len();
            u_row_ptr.push(total_nnz);
        }
        let mut u_col_idx = Vec::with_capacity(total_nnz);
        let mut u_vals = Vec::with_capacity(total_nnz);
        let mut col_counts = vec![0usize; m];
        for entries in &row_entries {
            for &(col, val) in entries {
                u_col_idx.push(col);
                u_vals.push(val);
                col_counts[col] += 1;
            }
        }

        // Build deterministic CSR of U^T.
        let mut ut_row_ptr = Vec::with_capacity(m + 1);
        ut_row_ptr.push(0);
        let mut acc = 0usize;
        for &cnt in &col_counts {
            acc += cnt;
            ut_row_ptr.push(acc);
        }
        let mut ut_col_idx = vec![0usize; total_nnz];
        let mut ut_vals = vec![0.0_f64; total_nnz];
        let mut cursor = ut_row_ptr[..m].to_vec();
        for row in 0..m {
            for idx in u_row_ptr[row]..u_row_ptr[row + 1] {
                let col = u_col_idx[idx];
                let dst = cursor[col];
                ut_col_idx[dst] = row;
                ut_vals[dst] = u_vals[idx];
                cursor[col] = dst + 1;
            }
        }

        let mut prec = Self {
            m,
            u_row_ptr,
            u_col_idx,
            u_vals,
            ut_row_ptr,
            ut_col_idx,
            ut_vals,
            g: vec![0.0_f64; m],
            inv_gamma: 0.0,
        };
        let mut tmp = vec![0.0_f64; m];
        let mut g = vec![0.0_f64; m];
        prec.apply_utu(&reduction.sqrt_w, 1, &mut tmp, &mut g);
        prec.g = g;
        let gamma: f64 = reduction
            .sqrt_w
            .iter()
            .zip(&prec.g)
            .map(|(&sw, &gi)| sw * gi)
            .sum();
        if !gamma.is_finite() || gamma <= 0.0 {
            return Err(CoreError::numerical_accuracy(
                "Vecchia Schur complement factor became non-positive",
            ));
        }
        prec.inv_gamma = gamma.recip();
        Ok(prec)
    }

    fn apply_utu(&self, rhs: &[f64], cols: usize, tmp: &mut [f64], out: &mut [f64]) {
        let parallel = use_parallel() && self.m >= 1024;
        csr_mul(
            &self.u_row_ptr,
            &self.u_col_idx,
            &self.u_vals,
            rhs,
            cols,
            tmp,
            parallel,
        );
        csr_mul(
            &self.ut_row_ptr,
            &self.ut_col_idx,
            &self.ut_vals,
            tmp,
            cols,
            out,
            parallel,
        );
    }

    fn apply(
        &self,
        reduction: &UniqueSiteReduction<'_>,
        rhs: &[f64],
        cols: usize,
        tmp: &mut [f64],
        out: &mut [f64],
    ) {
        self.apply_utu(rhs, cols, tmp, out);
        let mut dots = vec![0.0_f64; cols];
        for (row, &gi) in rhs.chunks_exact(cols).zip(&self.g) {
            for (acc, &r) in dots.iter_mut().zip(row) {
                *acc += gi * r;
            }
        }
        for acc in &mut dots {
            *acc *= self.inv_gamma;
        }
        for (row, &gi) in out.chunks_exact_mut(cols).zip(&self.g) {
            for (dst, &d) in row.iter_mut().zip(&dots) {
                *dst -= gi * d;
            }
        }
        reduction.project_mw(out, cols);
    }
}

fn csr_mul(
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[f64],
    rhs: &[f64],
    cols: usize,
    out: &mut [f64],
    parallel: bool,
) {
    let apply_row = |(row, dst): (usize, &mut [f64])| {
        dst.fill(0.0);
        for idx in row_ptr[row]..row_ptr[row + 1] {
            let c = col_idx[idx];
            let w = vals[idx];
            let src = &rhs[c * cols..(c + 1) * cols];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += w * s;
            }
        }
    };
    if parallel {
        out.par_chunks_exact_mut(cols)
            .enumerate()
            .for_each(apply_row);
    } else {
        out.chunks_exact_mut(cols).enumerate().for_each(apply_row);
    }
}

fn dot_columns(a: &[f64], b: &[f64], cols: usize, out: &mut [f64]) {
    out.fill(0.0);
    for (ra, rb) in a.chunks_exact(cols).zip(b.chunks_exact(cols)) {
        for (acc, (&va, &vb)) in out.iter_mut().zip(ra.iter().zip(rb)) {
            *acc += va * vb;
        }
    }
}

fn normalize_vector(v: &mut [f64]) -> f64 {
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 && norm.is_finite() {
        let inv = norm.recip();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm
}

fn splitmix64_signed(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 11) as f64) * (2.0 / ((1u64 << 53) as f64)) - 1.0
}

fn estimate_spectrum_bounds(
    reduction: &UniqueSiteReduction<'_>,
    order: &[usize],
    preds: &[Vec<usize>],
    min_weighted_d: f64,
    lam_max_hint: Option<f64>,
) -> Result<Option<(f64, f64)>, CoreError> {
    if !min_weighted_d.is_finite() || min_weighted_d <= MIN_NEAR_CUTOFF {
        return Ok(None);
    }
    let m = reduction.m;
    let canon = reduction.geom.coordinate_order();
    let mut v = vec![0.0_f64; m];
    let mut w = vec![0.0_f64; m];

    let lam_max = if let Some(hint) = lam_max_hint.filter(|&x| x.is_finite() && x > LBM_GLS_EIG_TOL)
    {
        hint
    } else {
        for (rank, &site) in canon.iter().enumerate() {
            v[site] = splitmix64_signed(rank as u64);
        }
        reduction.project_mw(&mut v, 1);
        if normalize_vector(&mut v) == 0.0 {
            return Err(CoreError::degenerate(
                "LBM-GLS covariance has no positive spatial directions",
            ));
        }
        let mut prev_est = 0.0_f64;
        let mut best_est = 0.0_f64;
        for iter in 0..12 {
            reduction.apply_sigma_w(&v, 1, &mut w)?;
            let est = normalize_vector(&mut w);
            best_est = est;
            if est == 0.0 || (iter >= 3 && prev_est > 0.0 && (est - prev_est).abs() <= 1e-2 * est) {
                break;
            }
            prev_est = est;
            v.copy_from_slice(&w);
        }
        if !best_est.is_finite() || best_est <= LBM_GLS_EIG_TOL {
            return Ok(None);
        }
        best_est
    };

    // Estimate smallest eigenvalue on M_w using 24 sparse preconditioner power steps (+ 1 final kernel scan).
    let prec_shift = (1e-12 * lam_max).min(1e-11);
    let prec_zero = ShiftedVecchiaPrec::build(reduction, order, preds, prec_shift)?;
    for (rank, &site) in canon.iter().enumerate() {
        v[site] = ((rank + 1) as f64).sin();
    }
    reduction.project_mw(&mut v, 1);
    let _ = normalize_vector(&mut v);
    let mut tmp = vec![0.0_f64; m];
    for _ in 0..24 {
        prec_zero.apply(reduction, &v, 1, &mut tmp, &mut w);
        if normalize_vector(&mut w) == 0.0 {
            break;
        }
        v.copy_from_slice(&w);
    }
    reduction.apply_sigma_w(&v, 1, &mut w)?;
    let rq_min: f64 = v.iter().zip(&w).map(|(&vi, &wi)| vi * wi).sum();
    let lam_min_est = rq_min.min(min_weighted_d);
    if !lam_min_est.is_finite() || lam_min_est <= MIN_NEAR_CUTOFF {
        return Ok(None);
    }
    Ok(Some((lam_min_est, lam_max)))
}

pub(super) fn with_unique_site_reduction<T>(
    geom: &UnitDiameterGeometry<'_>,
    y: &[f64],
    n_y: usize,
    solve: impl FnOnce(&UniqueSiteReduction<'_>, &[f64], &[f64]) -> Result<T, CoreError>,
) -> Result<T, CoreError> {
    let n_obs = geom.n();
    let locations = geom.locations();
    let m = locations.distinct_count();
    if m < 2 {
        return Err(CoreError::degenerate(
            "LBM-GLS covariance has no eigenvalues above 1e-10",
        ));
    }
    if n_y == 0 || y.len() != checked_len(&[n_obs, n_y])? {
        return Err(CoreError::invalid_input(
            "invalid Y dimensions for LBM-GLS whitening",
        ));
    }

    let unweighted = m == n_obs;
    let unique_coords = if unweighted {
        Vec::new()
    } else {
        extract_unique_coords(geom)?
    };
    let unique_geom_owned = if unweighted {
        None
    } else {
        Some(UnitDiameterGeometry::new(
            &unique_coords,
            m,
            geom.dim(),
            geom.metric(),
            false,
        )?)
    };
    let ugeom = unique_geom_owned.as_ref().unwrap_or(geom);
    let reduction = UniqueSiteReduction::new(n_obs, &locations.ids, ugeom);

    let mut centered_y = y.to_vec();
    let scales = center_scaled(&mut centered_y, n_y)?;
    let b = reduction.reduce_rhs(&centered_y, n_y)?;
    drop(centered_y);

    solve(&reduction, &b, &scales)
}

pub(super) fn finish_lbmgls_output(out: &mut [f64], scales: &[f64]) -> Result<(), CoreError> {
    let n_y = scales.len();
    for row in out.chunks_exact_mut(n_y) {
        for (val, &scale) in row.iter_mut().zip(scales) {
            *val *= scale;
        }
    }
    if out.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::numerical_accuracy(
            "LBM-GLS whitening produced non-finite contrast entries",
        ));
    }
    Ok(())
}

pub(super) fn apply_lbmgls_iterative(
    geom: &UnitDiameterGeometry<'_>,
    y: &[f64],
    n_y: usize,
    lam_max_hint: Option<f64>,
) -> Result<IterativeLbmGlsOutcome, CoreError> {
    let n_obs = geom.n();
    with_unique_site_reduction(geom, y, n_y, |reduction, b, scales| {
        let m = reduction.m;
        let (order, preds, min_weighted_d) = build_maximin_vecchia_graph(reduction, K_VECCHIA);
        let Some((lam_min_est, lam_max)) =
            estimate_spectrum_bounds(reduction, &order, &preds, min_weighted_d, lam_max_hint)?
        else {
            return Ok(IterativeLbmGlsOutcome::NearCutoff);
        };

        let mut b_norm_sq = vec![0.0_f64; n_y];
        dot_columns(b, b, n_y, &mut b_norm_sq);
        let b_norms: Vec<f64> = b_norm_sq.iter().map(|&v| v.sqrt()).collect();
        let active_cols: Vec<bool> = b_norms
            .iter()
            .map(|&bn| bn > 0.0 && bn.is_finite())
            .collect();
        if !active_cols.iter().any(|&a| a) {
            let values = crate::zeroed(&[n_obs, n_y], "LBM-GLS zero output")?;
            return Ok(IterativeLbmGlsOutcome::Solved {
                values,
                whitening_rank: m - 1,
            });
        }

        let stride = checked_len(&[m, n_y])?;
        // `lam_min_est > MIN_NEAR_CUTOFF = 1e-8`, so `0.25 * lam_min_est > 2.5e-9 > LBM_GLS_EIG_TOL`.
        let lo_bound = 0.25 * lam_min_est;
        let hi_bound = (2.0 * lam_max).max(lo_bound);
        let (shifts, weights) = hht_inv_sqrt_quadrature(lo_bound, hi_bound, HHT_REL_TOL)?;
        let nq = shifts.len();

        let mut precs = Vec::with_capacity(nq);
        for &sigma in &shifts {
            precs.push(ShiftedVecchiaPrec::build(reduction, &order, &preds, sigma)?);
        }

        let mut x_all = Vec::with_capacity(nq);
        let mut r_all = Vec::with_capacity(nq);
        let mut p_all = Vec::with_capacity(nq);
        for _ in 0..nq {
            x_all.push(crate::zeroed(&[stride], "LBM-GLS shift X")?);
            let mut r = crate::zeroed(&[stride], "LBM-GLS shift R")?;
            r.copy_from_slice(b);
            r_all.push(r);
            p_all.push(crate::zeroed(&[stride], "LBM-GLS shift P")?);
        }
        let mut col_active = vec![active_cols; nq];
        let mut rz_all = vec![vec![0.0_f64; n_y]; nq];
        let mut tmp = crate::zeroed(&[stride], "LBM-GLS prec scratch")?;
        let mut z_s = crate::zeroed(&[stride], "LBM-GLS shift Z")?;
        for s in 0..nq {
            precs[s].apply(reduction, &r_all[s], n_y, &mut tmp, &mut z_s);
            for (p_row, z_row) in p_all[s].chunks_exact_mut(n_y).zip(z_s.chunks_exact(n_y)) {
                for c in 0..n_y {
                    p_row[c] = if col_active[s][c] { z_row[c] } else { 0.0 };
                }
            }
            reduction.project_mw(&mut p_all[s], n_y);
            dot_columns(&r_all[s], &z_s, n_y, &mut rz_all[s]);
        }

        // Keep packed output <= 8 MiB per kernel pass so multiply_kernel_tiles keeps 8-shard parallelism.
        let max_shifts_per_chunk = (1_048_576 / stride).clamp(1, nq);
        let mut active_shifts: Vec<usize> = (0..nq).collect();
        let mut p_pack = crate::zeroed(&[max_shifts_per_chunk, stride], "LBM-GLS packed P")?;
        let mut ap_pack = crate::zeroed(&[max_shifts_per_chunk, stride], "LBM-GLS packed AP")?;
        let mut col_tmp = vec![0.0_f64; n_y];
        let mut alpha = vec![0.0_f64; n_y];
        let mut beta = vec![0.0_f64; n_y];
        let mut ap_s = crate::zeroed(&[stride], "LBM-GLS shift AP")?;

        for _iter in 0..MAX_PCG_ITERS {
            let na = active_shifts.len();
            if na == 0 {
                break;
            }
            let mut next_active = Vec::with_capacity(na);
            for shift_chunk in active_shifts.chunks(max_shifts_per_chunk) {
                let nc_shifts = shift_chunk.len();
                let width = nc_shifts * n_y;
                let pack_len = m * width;
                let p_slice = &mut p_pack[..pack_len];
                let ap_slice = &mut ap_pack[..pack_len];

                for row in 0..m {
                    let sw = if reduction.unweighted {
                        1.0
                    } else {
                        reduction.sqrt_w[row]
                    };
                    let dst_row = &mut p_slice[row * width..(row + 1) * width];
                    for (slot_idx, &s) in shift_chunk.iter().enumerate() {
                        let src = &p_all[s][row * n_y..(row + 1) * n_y];
                        let dst = &mut dst_row[slot_idx * n_y..(slot_idx + 1) * n_y];
                        for (d, &val) in dst.iter_mut().zip(src) {
                            *d = sw * val;
                        }
                    }
                }

                covariance::multiply_kernel_tiles(
                    m,
                    Kernel::Brownian,
                    p_slice,
                    width,
                    |r0, r1, nr, nc, tile| reduction.geom.fill_tile_norm(r0, r1, nr, nc, tile),
                    ap_slice,
                )?;

                for (slot_idx, &s) in shift_chunk.iter().enumerate() {
                    let sigma = shifts[s];
                    for row in 0..m {
                        let sw = if reduction.unweighted {
                            1.0
                        } else {
                            reduction.sqrt_w[row]
                        };
                        let src_ap = &ap_slice
                            [row * width + slot_idx * n_y..row * width + (slot_idx + 1) * n_y];
                        let dst = &mut ap_s[row * n_y..(row + 1) * n_y];
                        for (d, &v) in dst.iter_mut().zip(src_ap) {
                            *d = sw * v;
                        }
                    }
                    reduction.project_mw(&mut ap_s, n_y);
                    for (dst, &p_val) in ap_s.iter_mut().zip(&p_all[s]) {
                        *dst += sigma * p_val;
                    }

                    dot_columns(&p_all[s], &ap_s, n_y, &mut col_tmp);
                    for c in 0..n_y {
                        alpha[c] = if col_active[s][c] && col_tmp[c] > 0.0 && col_tmp[c].is_finite()
                        {
                            rz_all[s][c] / col_tmp[c]
                        } else {
                            0.0
                        };
                    }
                    for ((x_row, r_row), (p_row, ap_row)) in x_all[s]
                        .chunks_exact_mut(n_y)
                        .zip(r_all[s].chunks_exact_mut(n_y))
                        .zip(p_all[s].chunks_exact(n_y).zip(ap_s.chunks_exact(n_y)))
                    {
                        for c in 0..n_y {
                            if col_active[s][c] {
                                x_row[c] += alpha[c] * p_row[c];
                                r_row[c] -= alpha[c] * ap_row[c];
                            }
                        }
                    }
                    reduction.project_mw(&mut r_all[s], n_y);

                    dot_columns(&r_all[s], &r_all[s], n_y, &mut col_tmp);
                    let mut shift_converged = true;
                    for c in 0..n_y {
                        if col_active[s][c] {
                            let rel = col_tmp[c].sqrt() / b_norms[c];
                            if !rel.is_finite() {
                                return Err(CoreError::numerical_accuracy(
                                    "LBM-GLS iterative solver produced non-finite residual",
                                ));
                            }
                            if rel < PCG_REL_TOL {
                                col_active[s][c] = false;
                            } else {
                                shift_converged = false;
                            }
                        }
                    }
                    if !shift_converged {
                        precs[s].apply(reduction, &r_all[s], n_y, &mut tmp, &mut z_s);
                        dot_columns(&r_all[s], &z_s, n_y, &mut col_tmp);
                        for c in 0..n_y {
                            beta[c] = if col_active[s][c]
                                && rz_all[s][c] > 0.0
                                && col_tmp[c].is_finite()
                                && col_tmp[c] > 0.0
                            {
                                col_tmp[c] / rz_all[s][c]
                            } else {
                                0.0
                            };
                        }
                        for (p_row, z_row) in
                            p_all[s].chunks_exact_mut(n_y).zip(z_s.chunks_exact(n_y))
                        {
                            for c in 0..n_y {
                                p_row[c] = if col_active[s][c] {
                                    z_row[c] + beta[c] * p_row[c]
                                } else {
                                    0.0
                                };
                            }
                        }
                        reduction.project_mw(&mut p_all[s], n_y);
                        rz_all[s].copy_from_slice(&col_tmp);
                        next_active.push(s);
                    }
                }
            }
            active_shifts = next_active;
        }

        if !active_shifts.is_empty() {
            return Err(CoreError::numerical_accuracy(
                "LBM-GLS iterative solver did not converge within iteration limit",
            ));
        }

        let mut x_sum = crate::zeroed(&[stride], "LBM-GLS weighted sum")?;
        for (s, &wt) in weights.iter().enumerate() {
            for (dst, &val) in x_sum.iter_mut().zip(&x_all[s]) {
                *dst += wt * val;
            }
        }
        let mut out = reduction.lift_output(&x_sum, n_y)?;
        finish_lbmgls_output(&mut out, scales)?;

        Ok(IterativeLbmGlsOutcome::Solved {
            values: out,
            whitening_rank: m - 1,
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spur_op::transform::{
        apply_lbmgls_eigen_with_rank, apply_reduced_dense_lbmgls, run_spur_transform_detailed,
        SpurTransformKind, SpurTransformRequest,
    };
    use crate::spur_op::{
        prepare_lbm_basis, run_spur_i0, run_spur_i0_from_basis, run_spur_i1,
        run_spur_i1_from_basis, run_spur_pipeline, select_lbm_leading_basis, SpurPipelineRequest,
        SpurRequest,
    };
    use crate::{basis, linalg, ErrorKind, Metric};
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha20Rng;
    use rand_distr::StandardNormal;

    fn dense_lbmgls_reference(
        geom: &UnitDiameterGeometry<'_>,
        y: &[f64],
        n_y: usize,
    ) -> (Vec<f64>, usize) {
        let mut sigdm = geom.sigma_lbm_dm().unwrap();
        let pairs = basis::dense_eigen(&mut sigdm, geom.n(), geom.n()).unwrap();
        apply_lbmgls_eigen_with_rank(&pairs, geom.n(), y, n_y).unwrap()
    }

    fn max_rel_vec_diff(actual: &[f64], expected: &[f64]) -> f64 {
        let num = actual
            .iter()
            .zip(expected)
            .map(|(&a, &b)| {
                let d = a - b;
                d * d
            })
            .sum::<f64>()
            .sqrt();
        let den = expected
            .iter()
            .map(|&b| b * b)
            .sum::<f64>()
            .sqrt()
            .max(1e-30);
        num / den
    }

    #[test]
    fn hht_quadrature_hits_1e11_across_ten_orders_of_magnitude() {
        for kappa in [1e3_f64, 1e5, 1e7, 1e9, 1e10, 1e11, 1e13, 1e14] {
            let lam_min = 1.0 / kappa;
            let lam_max = 1.0;
            let (shifts, weights) = hht_inv_sqrt_quadrature(lam_min, lam_max, 1e-11).unwrap();
            assert_eq!(shifts.len(), weights.len());
            assert!(!shifts.is_empty());
            assert!(shifts.iter().all(|&s| s.is_finite() && s > 0.0));
            assert!(weights.iter().all(|&w| w.is_finite() && w > 0.0));
            for i in 0..=400 {
                let t = (i as f64) / 400.0;
                let z = lam_min * (lam_max / lam_min).powf(t);
                let approx: f64 = weights
                    .iter()
                    .zip(&shifts)
                    .map(|(&w, &s)| w / (z + s))
                    .sum();
                let rel_err = (approx * z.sqrt() - 1.0).abs();
                assert!(
                    rel_err < 1e-11,
                    "kappa={kappa:.0e} z={z:.3e} rel_err={rel_err:.3e}"
                );
            }
        }
        // Single-point degenerate bracket [c, c].
        let (sh, wt) = hht_inv_sqrt_quadrature(4.0, 4.0, 1e-11).unwrap();
        let val: f64 = wt.iter().zip(&sh).map(|(&w, &s)| w / (4.0 + s)).sum();
        assert!((val - 0.5).abs() < 1e-13);
    }

    #[test]
    fn iterative_lbmgls_matches_dense_on_uniform_clustered_geographic_and_duplicates() {
        let mut rng = ChaCha20Rng::seed_from_u64(2026);
        let m = 240_usize;
        let mut coords_euc = Vec::with_capacity(m * 2);
        for i in 0..m {
            if i < m / 2 {
                coords_euc.push(rng.gen_range(0.0..20.0));
                coords_euc.push(rng.gen_range(0.0..20.0));
            } else {
                let s1: f64 = rng.sample(StandardNormal);
                let s2: f64 = rng.sample(StandardNormal);
                coords_euc.push(5.0 + 0.05 * s1);
                coords_euc.push(12.0 + 0.05 * s2);
            }
        }
        let n_y = 3_usize;
        let y_euc: Vec<f64> = (0..m * n_y).map(|_| rng.sample(StandardNormal)).collect();
        let geom_euc =
            UnitDiameterGeometry::new(&coords_euc, m, 2, Metric::Euclidean, false).unwrap();
        let (ref_euc, ref_rank) = dense_lbmgls_reference(&geom_euc, &y_euc, n_y);
        let (out_euc, rank_euc) =
            match apply_lbmgls_iterative(&geom_euc, &y_euc, n_y, None).unwrap() {
                IterativeLbmGlsOutcome::Solved {
                    values,
                    whitening_rank,
                } => (values, whitening_rank),
                IterativeLbmGlsOutcome::NearCutoff => panic!("unexpected NearCutoff on euclidean"),
            };
        assert_eq!(rank_euc, ref_rank);
        assert!(max_rel_vec_diff(&out_euc, &ref_euc) < 1e-9);

        let mut coords_lonlat = Vec::with_capacity(m * 2);
        for i in 0..m {
            if i < m / 2 {
                coords_lonlat.push(rng.gen_range(-124.0..-67.0));
                coords_lonlat.push(rng.gen_range(25.0..49.0));
            } else if i < 3 * (m / 4) {
                let dlon: f64 = rng.sample(StandardNormal);
                let dlat: f64 = rng.sample(StandardNormal);
                coords_lonlat.push(-90.0 + 0.2 * dlon);
                coords_lonlat.push(40.0 + 0.2 * dlat);
            } else {
                let dlon: f64 = rng.sample(StandardNormal);
                let dlat: f64 = rng.sample(StandardNormal);
                coords_lonlat.push(-75.0 + 0.05 * dlon);
                coords_lonlat.push(41.0 + 0.05 * dlat);
            }
        }
        let n_dup = m + 40;
        let mut coords_dup = coords_lonlat.clone();
        for _ in 0..40 {
            let pick = rng.gen_range(0..m);
            coords_dup.push(coords_lonlat[2 * pick]);
            coords_dup.push(coords_lonlat[2 * pick + 1]);
        }
        let y_dup: Vec<f64> = (0..n_dup * 2).map(|_| rng.sample(StandardNormal)).collect();
        let geom_ll =
            UnitDiameterGeometry::new(&coords_dup, n_dup, 2, Metric::GreatCircleLonLat, false)
                .unwrap();
        let (ref_ll, ref_ll_rank) = dense_lbmgls_reference(&geom_ll, &y_dup, 2);
        assert_eq!(ref_ll_rank, m - 1);

        let res_1t = crate::threads::run_with_threads(Some(1), || {
            apply_lbmgls_iterative(&geom_ll, &y_dup, 2, None)
        })
        .unwrap()
        .unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: v1,
            whitening_rank: r1,
        } = res_1t
        else {
            panic!("unexpected NearCutoff on clustered geographic");
        };
        assert_eq!(r1, ref_ll_rank);
        assert!(max_rel_vec_diff(&v1, &ref_ll) < 1e-9);

        let res_4t = crate::threads::run_with_threads(Some(4), || {
            apply_lbmgls_iterative(&geom_ll, &y_dup, 2, None)
        })
        .unwrap()
        .unwrap();
        let IterativeLbmGlsOutcome::Solved { values: v4, .. } = res_4t else {
            panic!("unexpected NearCutoff on 4t");
        };
        assert!(max_rel_vec_diff(&v4, &v1) < 1e-12);

        let y_big: Vec<f64> = y_dup.iter().map(|&v| v * 1e100).collect();
        let IterativeLbmGlsOutcome::Solved { values: v_big, .. } =
            apply_lbmgls_iterative(&geom_ll, &y_big, 2, None).unwrap()
        else {
            panic!("unexpected NearCutoff on scaled y");
        };
        let v1_big: Vec<f64> = v1.iter().map(|&v| v * 1e100).collect();
        assert!(max_rel_vec_diff(&v_big, &v1_big) < 1e-11);

        let coords_rev: Vec<f64> = coords_dup
            .as_chunks::<2>()
            .0
            .iter()
            .rev()
            .flatten()
            .copied()
            .collect();
        let y_rev: Vec<f64> = y_dup
            .as_chunks::<2>()
            .0
            .iter()
            .rev()
            .flatten()
            .copied()
            .collect();
        let coords_latlon_rev: Vec<f64> = coords_rev
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[lon, lat]| [lat, lon])
            .collect();
        let geom_latlon_rev = UnitDiameterGeometry::new(
            &coords_latlon_rev,
            n_dup,
            2,
            Metric::GreatCircleLatLon,
            false,
        )
        .unwrap();
        let IterativeLbmGlsOutcome::Solved { values: v_rev, .. } =
            apply_lbmgls_iterative(&geom_latlon_rev, &y_rev, 2, None).unwrap()
        else {
            panic!("unexpected NearCutoff on reversed lat/lon");
        };
        let v_unrev: Vec<f64> = v_rev
            .as_chunks::<2>()
            .0
            .iter()
            .rev()
            .flatten()
            .copied()
            .collect();
        assert!(max_rel_vec_diff(&v_unrev, &v1) < 1e-9);
    }

    #[test]
    fn iterative_lbmgls_near_duplicate_guard_detects_cutoff_proximity() {
        let mut coords = vec![0.0_f64, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        coords.extend_from_slice(&[0.5, 0.5, 0.5 + 1e-10, 0.5]);
        let mut dup_coords = coords.clone();
        dup_coords.extend_from_slice(&[0.0, 0.0, 0.5, 0.5, 0.5, 0.5]);
        let n = dup_coords.len() / 2;
        let y: Vec<f64> = (0..n).map(|i| (i as f64) + 1.0).collect();
        let geom = UnitDiameterGeometry::new(&dup_coords, n, 2, Metric::Euclidean, false).unwrap();
        let outcome = apply_lbmgls_iterative(&geom, &y, 1, None).unwrap();
        assert!(matches!(outcome, IterativeLbmGlsOutcome::NearCutoff));
        let (fallback, fallback_rank) = apply_reduced_dense_lbmgls(&geom, &y, 1).unwrap();
        let (dense_ref, dense_rank) = dense_lbmgls_reference(&geom, &y, 1);
        assert_eq!(fallback_rank, dense_rank);
        assert!(max_rel_vec_diff(&fallback, &dense_ref) < 1e-10);
    }

    #[test]
    fn reduced_dense_lbmgls_matches_full_dense_with_unequal_duplicates() {
        let mut rng = ChaCha20Rng::seed_from_u64(777);
        for (metric, c0, c1) in [
            (Metric::Euclidean, (0.0_f64, 15.0_f64), (0.0_f64, 15.0_f64)),
            (
                Metric::GreatCircleLonLat,
                (-120.0_f64, -70.0_f64),
                (26.0_f64, 48.0_f64),
            ),
        ] {
            let m = 45_usize;
            let mut unique = Vec::with_capacity(m * 2);
            for _ in 0..m {
                unique.push(rng.gen_range(c0.0..c0.1));
                unique.push(rng.gen_range(c1.0..c1.1));
            }
            let mut coords = Vec::new();
            for s in 0..m {
                let reps = match s % 4 {
                    0 => 1,
                    1 => 2,
                    2 => 5,
                    _ => 3,
                };
                for _ in 0..reps {
                    coords.push(unique[2 * s]);
                    coords.push(unique[2 * s + 1]);
                }
            }
            let n = coords.len() / 2;
            let n_y = 3_usize;
            let y: Vec<f64> = (0..n * n_y).map(|_| rng.sample(StandardNormal)).collect();
            let geom = UnitDiameterGeometry::new(&coords, n, 2, metric, false).unwrap();
            let (reduced, r_rank) = apply_reduced_dense_lbmgls(&geom, &y, n_y).unwrap();
            let (dense_ref, d_rank) = dense_lbmgls_reference(&geom, &y, n_y);
            assert_eq!(r_rank, d_rank);
            let rel = max_rel_vec_diff(&reduced, &dense_ref);
            assert!(rel < 1e-11, "metric={metric:?} rel={rel:.3e}");
        }
    }

    #[test]
    fn large_n_pipeline_path_matches_dense_reference() {
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        let n = 420_usize;
        let q = 8_usize;
        let mut coords = Vec::with_capacity(2 * n);
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        for _ in 0..n {
            let c1: f64 = rng.gen_range(0.0..10.0);
            let c2: f64 = rng.gen_range(0.0..10.0);
            let xi: f64 = rng.sample(StandardNormal);
            let ei: f64 = rng.sample(StandardNormal);
            coords.push(c1);
            coords.push(c2);
            x.push(xi);
            y.push(1.0 + 0.5 * xi + 0.4 * (c1 / 3.0).sin() + ei);
        }
        let mut x_in = Vec::with_capacity(2 * n);
        let mut t_vars = Vec::with_capacity(2 * n);
        for i in 0..n {
            x_in.extend_from_slice(&[1.0, x[i]]);
            t_vars.extend_from_slice(&[y[i], x[i]]);
        }
        let draws_cfg = crate::SpurDraws::Seeded {
            b_inf: 200,
            b_tune: 100,
            seed: 42,
        };
        let dense = run_spur_pipeline(&SpurPipelineRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            x_in: &x_in,
            k_x: 2,
            transform_vars: &t_vars,
            n_transform_vars: 2,
            q,
            draws: draws_cfg,
            nthreads: Some(1),
        })
        .unwrap();

        let geom = UnitDiameterGeometry::for_spur(&coords, n, 2, Metric::Euclidean).unwrap();
        let lbm = prepare_lbm_basis(&geom, select_lbm_leading_basis(&geom, q).unwrap()).unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: iter_vars,
            whitening_rank: iter_rank,
        } = apply_lbmgls_iterative(&geom, &t_vars, 2, Some(lbm.om_bm[0])).unwrap()
        else {
            panic!("unexpected NearCutoff in pipeline check");
        };
        assert_eq!(iter_rank, dense.whitening_rank);
        assert!(max_rel_vec_diff(&iter_vars, &dense.transformed_vars) < 1e-9);
        let i0_cal = super::super::prepare_i0_cal(&geom).unwrap();
        let p_vec =
            super::super::prepare_y_projections(&y, n, 1, &lbm.basis_r, q, None, None).unwrap();
        let draws = super::super::resolve_draws(draws_cfg, n, q).unwrap();
        let i0 = run_spur_i0_from_basis(&geom, &lbm, &p_vec, &draws, i0_cal).unwrap();
        let i1 = run_spur_i1_from_basis(&geom, &lbm, &p_vec, &draws).unwrap();
        let standalone_req = SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: None,
            k_x: 0,
            cluster_id: None,
            q,
            draws: draws_cfg,
            nthreads: Some(1),
        };
        let ref_i0 = run_spur_i0(&standalone_req).unwrap();
        let ref_i1 = run_spur_i1(&standalone_req).unwrap();
        assert!((i0.lr[0] - ref_i0.lr[0]).abs() < 1e-12);
        assert!((i1.lr[0] - ref_i1.lr[0]).abs() < 1e-12);
        assert!(linalg::column_means(&iter_vars, n, 2)
            .iter()
            .all(|&m| m.abs() < 1e-11));
    }

    #[test]
    fn symmetric_two_row_lattice_and_constant_near_cutoff_behave_accurately() {
        let mut rng = ChaCha20Rng::seed_from_u64(314);
        let nx = 150_usize;
        let n = 2 * nx;
        let mut coords = Vec::with_capacity(2 * n);
        let mut y = Vec::with_capacity(2 * n);
        for ix in 0..nx {
            let x = ix as f64;
            for iy in 0..2 {
                coords.push(x);
                coords.push((iy as f64) * 5.0);
                let s0: f64 = rng.sample(StandardNormal);
                let s1: f64 = rng.sample(StandardNormal);
                y.push(0.5 * (x / 20.0).sin() + s0);
                y.push(-0.3 * (x / 15.0).cos() + s1);
            }
        }
        let geom = UnitDiameterGeometry::new(&coords, n, 2, Metric::Euclidean, false).unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: iter_out,
            whitening_rank: iter_rank,
        } = apply_lbmgls_iterative(&geom, &y, 2, None).unwrap()
        else {
            panic!("unexpected NearCutoff on symmetric lattice");
        };
        let (dense_ref, dense_rank) = dense_lbmgls_reference(&geom, &y, 2);
        assert_eq!(iter_rank, dense_rank);
        assert!(max_rel_vec_diff(&iter_out, &dense_ref) < 1e-9);

        let near_coords = vec![
            0.0_f64,
            0.0,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            0.5,
            0.5,
            0.5 + 1e-10,
            0.5,
        ];
        let near_geom = UnitDiameterGeometry::new(
            &near_coords,
            near_coords.len() / 2,
            2,
            Metric::Euclidean,
            false,
        )
        .unwrap();
        let const_y = vec![42.0_f64; near_coords.len() / 2];
        let near_outcome = apply_lbmgls_iterative(&near_geom, &const_y, 1, None).unwrap();
        assert!(matches!(near_outcome, IterativeLbmGlsOutcome::NearCutoff));
    }

    #[test]
    fn large_n_public_dispatch_handles_iterative_reduced_dense_and_resource_limit() {
        let mut rng = ChaCha20Rng::seed_from_u64(5150);
        let n = 4_200_usize;
        let mut coords = Vec::with_capacity(2 * n);
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut x_in = Vec::with_capacity(2 * n);
        let mut t_vars = Vec::with_capacity(2 * n);
        for _ in 0..n {
            let lon: f64 = rng.gen_range(-124.0..-67.0);
            let lat: f64 = rng.gen_range(25.0..49.0);
            let xi: f64 = rng.sample(StandardNormal);
            let yi =
                1.0 + 0.5 * xi + 0.3 * (lon / 10.0).sin() + rng.sample::<f64, _>(StandardNormal);
            coords.extend_from_slice(&[lon, lat]);
            x.push(xi);
            y.push(yi);
            x_in.extend_from_slice(&[1.0, xi]);
            t_vars.extend_from_slice(&[yi, xi]);
        }

        // Distinct sites n > 4,096 -> iterative LBM-GLS via run_spur_transform_detailed & run_spur_pipeline.
        let tr = run_spur_transform_detailed(&SpurTransformRequest {
            coords: Some(&coords),
            n,
            d: 2,
            metric: Metric::GreatCircleLonLat,
            kind: SpurTransformKind::LbmGls,
            cluster_id: None,
            y: &t_vars,
            n_y: 2,
            nthreads: None,
        })
        .unwrap();
        assert_eq!(tr.whitening_rank, Some(n - 1));
        assert!(linalg::column_means(&tr.values, n, 2)
            .iter()
            .all(|&m| m.abs() < 1e-11));

        let pipe = run_spur_pipeline(&SpurPipelineRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::GreatCircleLonLat,
            y: &y,
            x_in: &x_in,
            k_x: 2,
            transform_vars: &t_vars,
            n_transform_vars: 2,
            q: 6,
            draws: crate::SpurDraws::Seeded {
                b_inf: 80,
                b_tune: 40,
                seed: 7,
            },
            nthreads: None,
        })
        .unwrap();
        assert_eq!(pipe.whitening_rank, n - 1);
        assert!(max_rel_vec_diff(&pipe.transformed_vars, &tr.values) < 1e-11);

        // Duplicated n > 4,096 with m = 60 <= 4,096 -> reduced dense dispatch.
        let m = 60_usize;
        let mut dup_coords = Vec::with_capacity(2 * n);
        for i in 0..n {
            let s = i % m;
            dup_coords.extend_from_slice(&coords[2 * s..2 * s + 2]);
        }
        let dup_tr = run_spur_transform_detailed(&SpurTransformRequest {
            coords: Some(&dup_coords),
            n,
            d: 2,
            metric: Metric::GreatCircleLonLat,
            kind: SpurTransformKind::LbmGls,
            cluster_id: None,
            y: &t_vars,
            n_y: 2,
            nthreads: Some(1),
        })
        .unwrap();
        assert_eq!(dup_tr.whitening_rank, Some(m - 1));
        assert!(linalg::column_means(&dup_tr.values, n, 2)
            .iter()
            .all(|&mean| mean.abs() < 1e-11));

        // Distinct sites m = 4,200 > 4,096 with a near-duplicate 1e-10 pair -> ResourceLimit.
        let m_lim = 4_200_usize;
        let mut lim_coords = Vec::with_capacity(2 * m_lim);
        for i in 0..(m_lim - 1) {
            let gx = (i % 65) as f64;
            let gy = (i / 65) as f64;
            lim_coords.extend_from_slice(&[gx, gy]);
        }
        lim_coords.extend_from_slice(&[0.0 + 1e-10, 0.0]);
        let lim_y: Vec<f64> = (0..m_lim).map(|i| (i as f64).sin()).collect();
        let err = run_spur_transform_detailed(&SpurTransformRequest {
            coords: Some(&lim_coords),
            n: m_lim,
            d: 2,
            metric: Metric::Euclidean,
            kind: SpurTransformKind::LbmGls,
            cluster_id: None,
            y: &lim_y,
            n_y: 1,
            nthreads: None,
        })
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ResourceLimit);
    }

    #[test]
    fn global_sphere_antipodal_and_single_pair_handling() {
        let mut rng = ChaCha20Rng::seed_from_u64(9001);

        // 1a. Global random sphere N = 400 vs dense reference.
        let n_small = 400_usize;
        let mut g_coords = Vec::with_capacity(2 * n_small);
        for _ in 0..n_small {
            let lon = rng.gen_range(-180.0_f64..180.0_f64);
            let sin_lat = rng.gen_range(-1.0_f64..1.0_f64);
            let lat = sin_lat.asin().to_degrees();
            g_coords.extend_from_slice(&[lon, lat]);
        }
        let g_y: Vec<f64> = (0..n_small * 2)
            .map(|_| rng.sample(StandardNormal))
            .collect();
        let g_geom =
            UnitDiameterGeometry::new(&g_coords, n_small, 2, Metric::GreatCircleLonLat, false)
                .unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: g_iter,
            whitening_rank: g_rank,
        } = apply_lbmgls_iterative(&g_geom, &g_y, 2, None).unwrap()
        else {
            panic!("unexpected NearCutoff on global random sphere");
        };
        let (g_dense, g_dense_rank) = dense_lbmgls_reference(&g_geom, &g_y, 2);
        assert_eq!(g_rank, g_dense_rank);
        assert!(max_rel_vec_diff(&g_iter, &g_dense) < 1e-9);

        // 1b. Global random sphere N = 2,600 iterative convergence & column-mean sanity.
        let n_big = 2_600_usize;
        let mut big_coords = Vec::with_capacity(2 * n_big);
        for _ in 0..n_big {
            let lon = rng.gen_range(-180.0_f64..180.0_f64);
            let lat = rng.gen_range(-1.0_f64..1.0_f64).asin().to_degrees();
            big_coords.extend_from_slice(&[lon, lat]);
        }
        let big_y: Vec<f64> = (0..n_big).map(|_| rng.sample(StandardNormal)).collect();
        let big_geom =
            UnitDiameterGeometry::new(&big_coords, n_big, 2, Metric::GreatCircleLonLat, false)
                .unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: big_out,
            whitening_rank: big_rank,
        } = apply_lbmgls_iterative(&big_geom, &big_y, 1, None).unwrap()
        else {
            panic!("unexpected NearCutoff on global sphere N=2600");
        };
        assert_eq!(big_rank, n_big - 1);
        assert!(linalg::column_means(&big_out, n_big, 1)[0].abs() < 1e-11);

        // 2. Symmetric global antipodal grid -> NearCutoff in iterative, exact reduced rank in fallback.
        let mut grid_coords = Vec::new();
        for lat in [-75.0_f64, -45.0, -15.0, 15.0, 45.0, 75.0] {
            for k in 0..12 {
                let lon = -165.0 + (k as f64) * 30.0;
                grid_coords.extend_from_slice(&[lon, lat]);
            }
        }
        let ng = grid_coords.len() / 2;
        let gy: Vec<f64> = (0..ng).map(|_| rng.sample(StandardNormal)).collect();
        let grid_geom =
            UnitDiameterGeometry::new(&grid_coords, ng, 2, Metric::GreatCircleLonLat, false)
                .unwrap();
        let grid_out = apply_lbmgls_iterative(&grid_geom, &gy, 1, None).unwrap();
        assert!(matches!(grid_out, IterativeLbmGlsOutcome::NearCutoff));
        let (fb, fb_rank) = apply_reduced_dense_lbmgls(&grid_geom, &gy, 1).unwrap();
        let (gd, gd_rank) = dense_lbmgls_reference(&grid_geom, &gy, 1);
        assert_eq!(fb_rank, gd_rank);
        assert!(fb_rank < ng - 1);
        assert!(max_rel_vec_diff(&fb, &gd) < 1e-10);

        // 3. Single antipodal pair (poles) + northern hemisphere points -> full rank m - 1, solved cleanly.
        let mut pole_coords = vec![0.0_f64, 90.0, 0.0, -90.0];
        for _ in 0..250 {
            pole_coords.push(rng.gen_range(-100.0_f64..-60.0_f64));
            pole_coords.push(rng.gen_range(25.0_f64..55.0_f64));
        }
        let np = pole_coords.len() / 2;
        let py: Vec<f64> = (0..np).map(|_| rng.sample(StandardNormal)).collect();
        let pole_geom =
            UnitDiameterGeometry::new(&pole_coords, np, 2, Metric::GreatCircleLonLat, false)
                .unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: pole_iter,
            whitening_rank: pole_rank,
        } = apply_lbmgls_iterative(&pole_geom, &py, 1, None).unwrap()
        else {
            panic!("unexpected NearCutoff with single antipodal pair");
        };
        let (pole_dense, pole_dense_rank) = dense_lbmgls_reference(&pole_geom, &py, 1);
        assert_eq!(pole_rank, np - 1);
        assert_eq!(pole_rank, pole_dense_rank);
        assert!(max_rel_vec_diff(&pole_iter, &pole_dense) < 1e-9);
    }

    #[test]
    fn elongated_dimensions_mixed_cancellation_and_heavy_dup_m_op() {
        let mut rng = ChaCha20Rng::seed_from_u64(4242);

        // Secondary-axis elongated domain (y spans 30x, x spans 2x) with lam_max_hint = None.
        let n_el = 300_usize;
        let mut el_coords = Vec::with_capacity(2 * n_el);
        for _ in 0..n_el {
            el_coords.push(rng.gen_range(0.0_f64..2.0_f64));
            el_coords.push(rng.gen_range(0.0_f64..30.0_f64));
        }
        let el_y: Vec<f64> = el_coords
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| 0.7 * (c[1] / 6.0).sin() + rng.sample::<f64, _>(StandardNormal))
            .collect();
        let el_geom =
            UnitDiameterGeometry::new(&el_coords, n_el, 2, Metric::Euclidean, false).unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: el_iter,
            whitening_rank: el_rank,
        } = apply_lbmgls_iterative(&el_geom, &el_y, 1, None).unwrap()
        else {
            panic!("unexpected NearCutoff on elongated domain");
        };
        let (el_dense, el_dense_rank) = dense_lbmgls_reference(&el_geom, &el_y, 1);
        assert_eq!(el_rank, el_dense_rank);
        assert!(max_rel_vec_diff(&el_iter, &el_dense) < 1e-9);

        // 1D and 3D Euclidean geometries.
        for (dim, n_d) in [(1_usize, 180_usize), (3_usize, 200_usize)] {
            let dc: Vec<f64> = (0..n_d * dim).map(|_| rng.gen_range(-5.0..5.0)).collect();
            let dy: Vec<f64> = (0..n_d).map(|_| rng.sample(StandardNormal)).collect();
            let dg = UnitDiameterGeometry::new(&dc, n_d, dim, Metric::Euclidean, false).unwrap();
            let IterativeLbmGlsOutcome::Solved {
                values: di,
                whitening_rank: dr,
            } = apply_lbmgls_iterative(&dg, &dy, 1, None).unwrap()
            else {
                panic!("unexpected NearCutoff on dim={dim}");
            };
            let (dd, ddr) = dense_lbmgls_reference(&dg, &dy, 1);
            assert_eq!(dr, ddr);
            assert!(max_rel_vec_diff(&di, &dd) < 1e-9);
        }

        // Mixed constant + within-site contrast + O(1) active + 1e-300 tiny scale.
        let mut mx_coords = vec![0.0_f64, 0.0, 0.0, 0.0];
        for _ in 0..178 {
            mx_coords.push(rng.gen_range(0.5..10.0));
            mx_coords.push(rng.gen_range(0.5..10.0));
        }
        let n_mx = mx_coords.len() / 2;
        let mut mx_y = vec![0.0_f64; n_mx * 4];
        mx_y[0] = 5.0;
        mx_y[1] = 10.0;
        mx_y[2] = rng.sample(StandardNormal);
        mx_y[3] = 0.0;
        mx_y[4] = 5.0;
        mx_y[5] = -10.0;
        mx_y[6] = rng.sample(StandardNormal);
        mx_y[7] = 0.0;
        for row in 2..n_mx {
            mx_y[row * 4] = 5.0;
            mx_y[row * 4 + 1] = 0.0;
            mx_y[row * 4 + 2] = rng.sample(StandardNormal);
            mx_y[row * 4 + 3] = 1e-300 * rng.sample::<f64, _>(StandardNormal);
        }
        let mx_geom =
            UnitDiameterGeometry::new(&mx_coords, n_mx, 2, Metric::Euclidean, false).unwrap();
        let IterativeLbmGlsOutcome::Solved {
            values: mx_iter,
            whitening_rank: mx_rank,
        } = apply_lbmgls_iterative(&mx_geom, &mx_y, 4, None).unwrap()
        else {
            panic!("unexpected NearCutoff on mixed columns");
        };
        let (mx_dense, mx_dense_rank) = dense_lbmgls_reference(&mx_geom, &mx_y, 4);
        assert_eq!(mx_rank, mx_dense_rank);
        for c in 0..4 {
            let col_i: Vec<f64> = mx_iter.as_chunks::<4>().0.iter().map(|r| r[c]).collect();
            let col_d: Vec<f64> = mx_dense.as_chunks::<4>().0.iter().map(|r| r[c]).collect();
            if c < 2 {
                assert!(col_i.iter().all(|&v| v.abs() < 1e-12));
            } else {
                assert!(
                    max_rel_vec_diff(&col_i, &col_d) < 1e-9,
                    "col {c} mismatch rel={:.3e}",
                    max_rel_vec_diff(&col_i, &col_d)
                );
            }
        }

        // Heavily duplicated m << n (m = 30, n = 1,200) verifying m_op = n_obs handling in reduced dense.
        let m_small = 30_usize;
        let u_small: Vec<f64> = (0..m_small * 2).map(|_| rng.gen_range(0.0..10.0)).collect();
        let mut heavy_coords = Vec::with_capacity(1_200 * 2);
        for i in 0..1_200_usize {
            let site = if i < 900 { 0 } else { (i - 900) % m_small };
            heavy_coords.extend_from_slice(&u_small[2 * site..2 * site + 2]);
        }
        let heavy_y: Vec<f64> = (0..1_200).map(|_| rng.sample(StandardNormal)).collect();
        let heavy_geom =
            UnitDiameterGeometry::new(&heavy_coords, 1_200, 2, Metric::Euclidean, false).unwrap();
        let (h_red, h_rank) = apply_reduced_dense_lbmgls(&heavy_geom, &heavy_y, 1).unwrap();
        let (h_dense, hd_rank) = dense_lbmgls_reference(&heavy_geom, &heavy_y, 1);
        assert_eq!(h_rank, m_small - 1);
        assert_eq!(h_rank, hd_rank);
        assert!(max_rel_vec_diff(&h_red, &h_dense) < 1e-11);
    }
}
