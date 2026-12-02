//! Spatial transformations: NN, ISO, Cluster, and centered LBM-GLS (`spec/0.6.0/half-life-and-transforms.md` §7).

use super::center_columns;
use super::lbmgls_iter::{
    apply_lbmgls_iterative, finish_lbmgls_output, with_unique_site_reduction,
    IterativeLbmGlsOutcome,
};
use crate::basis::{self, eigen_gap_tolerance};
use crate::distance::{Distances, UnitDiameterGeometry};
use crate::neighbors::NeighborIndex;
use crate::threads::{run_with_threads, use_parallel};
use crate::{checked_len, linalg, CoreError, Metric};
use rayon::prelude::*;
use std::collections::HashMap;

pub const LBM_GLS_EIG_TOL: f64 = 1e-10;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpurTransformKind {
    Nn,
    Iso { radius: f64 },
    Cluster,
    LbmGls,
}

#[derive(Clone, Copy, Debug)]
pub struct SpurTransformRequest<'a> {
    pub coords: Option<&'a [f64]>,
    pub n: usize,
    pub d: usize,
    pub metric: Metric,
    pub kind: SpurTransformKind,
    pub cluster_id: Option<&'a [usize]>,
    pub y: &'a [f64],
    pub n_y: usize,
    pub nthreads: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct SpurTransformOutput {
    pub values: Vec<f64>,
    pub whitening_rank: Option<usize>,
    pub isolated_rows: Vec<usize>,
}

fn transform_by_neighbors(
    req: &SpurTransformRequest<'_>,
    select: impl Fn(usize, &mut Vec<usize>) -> Result<(), CoreError> + Sync,
) -> Result<(Vec<f64>, Vec<usize>), CoreError> {
    let width = req.n_y;
    let mut values = crate::zeroed(&[req.n, width], "neighbor transform output")?;
    let mut isolated_flags = vec![false; req.n];
    let write_row =
        |neighbors: &mut Vec<usize>,
         (i, (row, isolated_flag)): (usize, (&mut [f64], &mut bool))| {
            neighbors.clear();
            select(i, neighbors)?;
            if neighbors.is_empty() {
                *isolated_flag = true;
                return Ok(());
            }
            let weight = (neighbors.len() as f64).recip();
            for (col, out) in row.iter_mut().enumerate() {
                let center = req.y[i * width + col];
                let mut correction = 0.0;
                for &j in neighbors.iter() {
                    let other = req.y[j * width + col];
                    let diff = center - other;
                    let scaled = if diff.is_finite() {
                        diff * weight
                    } else {
                        center * weight - other * weight
                    };
                    let term = scaled - correction;
                    let next = *out + term;
                    correction = (next - *out) - term;
                    *out = next;
                }
                if !out.is_finite() {
                    let scale = neighbors
                        .iter()
                        .map(|&j| req.y[j * width + col].abs())
                        .fold(center.abs(), f64::max);
                    let origin = center / scale;
                    *out = scale
                        * neighbors
                            .iter()
                            .map(|&j| (origin - req.y[j * width + col] / scale) * weight)
                            .sum::<f64>();
                }
                if !out.is_finite() {
                    return Err(CoreError::numerical_accuracy(
                        "neighbor contrast exceeds the floating-point range",
                    ));
                }
            }
            Ok(())
        };

    if !use_parallel() || req.n < 64 {
        let mut neighbors = Vec::new();
        for entry in values
            .chunks_exact_mut(width)
            .zip(isolated_flags.iter_mut())
            .enumerate()
        {
            write_row(&mut neighbors, entry)?;
        }
    } else {
        values
            .par_chunks_mut(width)
            .zip(isolated_flags.par_iter_mut())
            .enumerate()
            .try_for_each_init(Vec::new, write_row)?;
    }

    let isolated = isolated_flags
        .into_iter()
        .enumerate()
        .filter_map(|(i, f)| f.then_some(i))
        .collect();
    Ok((values, isolated))
}

fn neighbor_transform(
    req: &SpurTransformRequest<'_>,
    radius: Option<f64>,
) -> Result<SpurTransformOutput, CoreError> {
    if radius.is_some_and(|r| !r.is_finite() || r <= 0.0) {
        return Err(CoreError::invalid_input(
            "iso transform radius must be positive and finite",
        ));
    }
    let coords = req.coords.ok_or_else(|| {
        CoreError::invalid_input(if radius.is_some() {
            "iso transform requires coordinates"
        } else {
            "nn transform requires coordinates"
        })
    })?;
    // Standalone NN/ISO NEVER constructs UnitDiameterGeometry (local physical units only).
    let index = NeighborIndex::new(Distances::new(coords, req.n, req.d, req.metric)?)?;
    let (values, isolated_rows) = if let Some(radius) = radius {
        transform_by_neighbors(req, |i, neighbors| index.within(i, radius, neighbors))?
    } else {
        let (values, _) = transform_by_neighbors(req, |i, neighbors| index.nearest(i, neighbors))?;
        (values, Vec::new())
    };
    Ok(SpurTransformOutput {
        values,
        whitening_rank: None,
        isolated_rows,
    })
}

fn cluster_transform(req: &SpurTransformRequest<'_>) -> Result<Vec<f64>, CoreError> {
    let cid = req
        .cluster_id
        .ok_or_else(|| CoreError::invalid_input("cluster transformation requires cluster_id"))?;
    if cid.len() != req.n {
        return Err(CoreError::invalid_input("cluster_id length mismatch"));
    }
    let mut group_map = HashMap::new();
    let mut group_idx = Vec::with_capacity(req.n);
    for &raw_id in cid {
        let next_idx = group_map.len();
        let idx = *group_map.entry(raw_id).or_insert(next_idx);
        group_idx.push(idx);
    }
    let mut out = req.y.to_vec();
    crate::preparation::within(&mut out, req.n_y, &group_idx, false)?;
    Ok(out)
}

/// Transform the response/design columns and return rich 0.6.0 metadata
/// (whitening rank for LBM-GLS, isolated rows for ISO).
pub fn run_spur_transform_detailed(
    req: &SpurTransformRequest<'_>,
) -> Result<SpurTransformOutput, CoreError> {
    let n = req.n;
    let min_n = if matches!(req.kind, SpurTransformKind::Cluster) {
        1
    } else {
        2
    };
    if n < min_n {
        return Err(CoreError::invalid_input(if min_n == 1 {
            "cluster transform requires at least one observation"
        } else {
            "spatial transform requires at least 2 observations"
        }));
    }
    if req.n_y == 0 || req.y.len() != checked_len(&[n, req.n_y])? {
        return Err(CoreError::invalid_input(
            "invalid Y dimensions for transform",
        ));
    }
    if req.y.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input("Y values must be finite"));
    }

    run_with_threads(req.nthreads, || match req.kind {
        SpurTransformKind::Cluster => Ok(SpurTransformOutput {
            values: cluster_transform(req)?,
            whitening_rank: None,
            isolated_rows: Vec::new(),
        }),
        SpurTransformKind::Nn => neighbor_transform(req, None),
        SpurTransformKind::Iso { radius } => neighbor_transform(req, Some(radius)),
        SpurTransformKind::LbmGls => {
            let coords = req
                .coords
                .ok_or_else(|| CoreError::invalid_input("lbmgls transform requires coordinates"))?;
            let geom = UnitDiameterGeometry::new(coords, n, req.d, req.metric, false)?;
            let (values, rank) = run_lbmgls_whitening(&geom, req.y, req.n_y, None)?;
            Ok(SpurTransformOutput {
                values,
                whitening_rank: Some(rank),
                isolated_rows: Vec::new(),
            })
        }
    })?
}

/// Apply LBM-GLS whitening using full dense eigendecomposition (`dsyevd_` on
/// macOS/Accelerate, `faer` elsewhere or under `portable`) for `N <= 4,096`
/// (and reduced dense `m x m` for duplicated datasets with `m <= 4,096`), and
/// matrix-free HHT rational quadrature (`~1e-11` accuracy) with Vecchia-PCG above `4,096`.
pub(super) fn run_lbmgls_whitening(
    geom: &UnitDiameterGeometry<'_>,
    y: &[f64],
    n_y: usize,
    lam_max_hint: Option<f64>,
) -> Result<(Vec<f64>, usize), CoreError> {
    let n = geom.n();
    if n <= basis::DENSE_EIGEN_LIMIT {
        let mut sigdm = geom.sigma_lbm_dm()?;
        let pairs = basis::dense_eigen(&mut sigdm, n, n)?;
        drop(sigdm);
        return apply_lbmgls_eigen_with_rank(&pairs, n, y, n_y);
    }
    let m = geom.distinct_locations();
    if m <= basis::DENSE_EIGEN_LIMIT {
        return apply_reduced_dense_lbmgls(geom, y, n_y);
    }
    match apply_lbmgls_iterative(geom, y, n_y, lam_max_hint)? {
        IterativeLbmGlsOutcome::Solved {
            values,
            whitening_rank,
        } => Ok((values, whitening_rank)),
        IterativeLbmGlsOutcome::NearCutoff => Err(CoreError::resource_limit(
            "LBM-GLS whitening encountered near-duplicate or antipodal locations close to the 1e-10 eigenvalue cutoff at large N; use transformation = \"cluster\", \"nn\", or \"iso\"",
        )),
    }
}

pub(super) fn apply_reduced_dense_lbmgls(
    geom: &UnitDiameterGeometry<'_>,
    y: &[f64],
    n_y: usize,
) -> Result<(Vec<f64>, usize), CoreError> {
    with_unique_site_reduction(geom, y, n_y, |reduction, b, scales| {
        let m = reduction.m;
        let mut sig_w = reduction.geom.dense_brownian()?;
        if !reduction.unweighted {
            for r in 0..m {
                let sw_r = reduction.sqrt_w[r];
                for c in 0..m {
                    sig_w[r * m + c] *= sw_r * reduction.sqrt_w[c];
                }
            }
            reduction.project_mw(&mut sig_w, m);
            for row in sig_w.chunks_exact_mut(m) {
                reduction.project_mw(row, 1);
            }
            linalg::symmetrize(&mut sig_w, m, |a, b| 0.5 * (a + b));
        } else {
            super::double_demean(&mut sig_w, m);
        }

        let pairs = basis::dense_eigen(&mut sig_w, m, m)?;
        drop(sig_w);

        let (x_sum, rank) = whiten_reduced_with_pairs(&pairs, b, m, geom.n(), n_y)?;
        let mut out = reduction.lift_output(&x_sum, n_y)?;
        finish_lbmgls_output(&mut out, scales)?;
        Ok((out, rank))
    })
}

/// Transform the response columns and return them in row-major order.
pub fn run_spur_transform(req: &SpurTransformRequest<'_>) -> Result<Vec<f64>, CoreError> {
    run_spur_transform_detailed(req).map(|out| out.values)
}

pub(super) fn apply_lbmgls_eigen_with_rank(
    pairs: &basis::Eigenpairs,
    n: usize,
    y: &[f64],
    n_y: usize,
) -> Result<(Vec<f64>, usize), CoreError> {
    // Apply V diag(lambda^-1/2) V' M Y without materializing any dense n x n matrix.
    let mut centered = y.to_vec();
    // Intermediate centered values, projections and sums may exceed the final contrast's range.
    let scales = crate::preparation::center_scaled(&mut centered, n_y)?;
    let (mut out, rank) = whiten_reduced_with_pairs(pairs, &centered, n, n, n_y)?;
    center_columns(&mut out, n, n_y);
    finish_lbmgls_output(&mut out, &scales)?;
    Ok((out, rank))
}

fn whiten_reduced_with_pairs(
    pairs: &basis::Eigenpairs,
    rhs: &[f64],
    m: usize,
    m_op: usize,
    n_y: usize,
) -> Result<(Vec<f64>, usize), CoreError> {
    let rank = pairs
        .values
        .iter()
        .take_while(|&&value| value > LBM_GLS_EIG_TOL)
        .count()
        .min(m.saturating_sub(1));
    if rank == 0 {
        return Err(CoreError::degenerate(
            "LBM-GLS covariance has no eigenvalues above 1e-10",
        ));
    }
    if rank + 1 < m && pairs.values[rank] > basis::tau_floor(m_op) {
        let gap_tol = eigen_gap_tolerance(pairs.values[0], m_op);
        if (pairs.values[rank - 1] - pairs.values[rank]).abs() <= gap_tol {
            return Err(CoreError::tied(
                "LBM-GLS 1e-10 whitening cutoff falls inside a tied eigenvalue block",
            ));
        }
    }
    let mut vt_y = crate::zeroed(&[rank, n_y], "LBM-GLS eigen projections")?;
    linalg::multiply(
        &pairs.vectors[..rank * m],
        rhs,
        &mut vt_y,
        rank,
        m,
        n_y,
        false,
    );
    for (j, &value) in pairs.values[..rank].iter().enumerate() {
        let inv_sqrt = value.sqrt().recip();
        for v in &mut vt_y[j * n_y..(j + 1) * n_y] {
            *v *= inv_sqrt;
        }
    }
    let mut out = crate::zeroed(&[m, n_y], "LBM-GLS output")?;
    linalg::multiply(
        &pairs.vectors[..rank * m],
        &vt_y,
        &mut out,
        m,
        rank,
        n_y,
        true,
    );
    Ok((out, rank))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn nn_distinguishes_near_antipodal_points() {
        let values = run_spur_transform(&SpurTransformRequest {
            coords: Some(&[0.0, 0.0, 0.0, 180.0, 0.0, 179.999_999_9]),
            n: 3,
            d: 2,
            metric: Metric::GreatCircleLatLon,
            kind: SpurTransformKind::Nn,
            cluster_id: None,
            y: &[0.0, 2.0, 10.0],
            n_y: 1,
            nthreads: Some(1),
        })
        .unwrap();
        assert_eq!(values, [-10.0, -8.0, 8.0]);
    }

    #[test]
    fn lbmgls_whitens_columns_with_extreme_scales() {
        let n = 12;
        let coords: Vec<_> = (0..n).map(|i| i as f64).collect();
        let first_mode: Vec<_> = coords
            .iter()
            .map(|&i| ((i + 0.5) * PI / n as f64).cos())
            .collect();
        let scales = [1e308, 1e-308];
        let y: Vec<_> = first_mode
            .iter()
            .flat_map(|&value| scales.map(|scale| scale * value))
            .collect();
        let out = run_spur_transform_detailed(&SpurTransformRequest {
            coords: Some(&coords),
            n,
            d: 1,
            metric: Metric::Euclidean,
            kind: SpurTransformKind::LbmGls,
            cluster_id: None,
            y: &y,
            n_y: scales.len(),
            nthreads: Some(1),
        })
        .unwrap();

        // On equally spaced sites, the centered Brownian kernel's leading
        // eigenvector is the first cosine mode of the path graph Laplacian.
        let gain = 2.0 * ((n - 1) as f64).sqrt() * (PI / (2.0 * n as f64)).sin();
        assert_eq!(out.whitening_rank, Some(n - 1));
        for (row, mode) in out.values.chunks_exact(scales.len()).zip(first_mode) {
            for (&actual, scale) in row.iter().zip(scales) {
                assert!((actual / scale - gain * mode).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn lbmgls_keeps_centered_values_scaled_until_after_whitening() {
        let n = 40;
        let coords: Vec<_> = (0..n).map(|i| i as f64).collect();
        let angles: Vec<_> = coords.iter().map(|&i| (i + 0.5) * PI / n as f64).collect();
        let scale = 1.3e308;
        let y: Vec<_> = angles
            .iter()
            .map(|&t| scale * (t.cos() + 0.5 * (2.0 * t).cos() - 0.375))
            .collect();
        let out = run_spur_transform(&SpurTransformRequest {
            coords: Some(&coords),
            n,
            d: 1,
            metric: Metric::Euclidean,
            kind: SpurTransformKind::LbmGls,
            cluster_id: None,
            y: &y,
            n_y: 1,
            nthreads: Some(1),
        })
        .unwrap();
        let gain = |k: f64| 2.0 * ((n - 1) as f64).sqrt() * (k * PI / (2.0 * n as f64)).sin();
        for (actual, theta) in out.into_iter().zip(angles) {
            let expected = gain(1.0) * theta.cos() + 0.5 * gain(2.0) * (2.0 * theta).cos();
            assert!((actual / scale - expected).abs() < 1e-12);
        }
    }
}
