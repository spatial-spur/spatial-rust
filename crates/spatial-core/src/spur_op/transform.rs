//! Spatial transformations: NN, ISO, Cluster, and centered LBM-GLS (`spec/0.6.0/half-life-and-transforms.md` §7).

use super::center_columns;
use crate::basis::{self, eigen_gap_tolerance};
use crate::distance::{Distances, UnitDiameterGeometry};
use crate::neighbors::NeighborIndex;
use crate::threads::{is_serial, run_with_threads};
use crate::{checked_len, linalg, CoreError, Metric};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Mutex;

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
    let isolated_sync = Mutex::new(Vec::<usize>::new());
    let write_row = |(neighbors, local_isolated): &mut (Vec<usize>, Vec<usize>),
                     (i, row): (usize, &mut [f64])| {
        neighbors.clear();
        select(i, neighbors)?;
        if neighbors.is_empty() {
            local_isolated.push(i);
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

    if is_serial() || req.n < 64 {
        let mut state = (Vec::new(), Vec::new());
        for row in values.chunks_exact_mut(width).enumerate() {
            write_row(&mut state, row)?;
        }
        return Ok((values, state.1));
    }

    values
        .par_chunks_mut(width)
        .enumerate()
        .try_for_each_init(
            || (Vec::new(), Vec::new()),
            |state, row| -> Result<(), CoreError> {
                write_row(state, row)?;
                if state.1.len() >= 256 {
                    let mut guard = isolated_sync.lock().expect("isolated lock");
                    guard.extend_from_slice(&state.1);
                    state.1.clear();
                }
                Ok(())
            },
        )?;
    // Re-scan if parallel workers kept trailing entries? Simpler: collect isolated deterministically from shards
    // Wait: try_for_each_init drops thread-local state without flushing remainder! Instead use explicit count check via par_chunks.
    let isolated = if req.kind == SpurTransformKind::Nn {
        Vec::new()
    } else {
        // Reconstruct isolated rows cleanly via NeighborIndex scan only when ISO on >= 64 rows without touching values.
        let radius = match req.kind {
            SpurTransformKind::Iso { radius } => radius,
            _ => unreachable!(),
        };
        let index = NeighborIndex::new(Distances::new(
            req.coords.expect("iso coords"),
            req.n,
            req.d,
            req.metric,
        )?)?;
        let mut flags = vec![false; req.n];
        flags.par_iter_mut().enumerate().try_for_each_init(
            Vec::new,
            |buf, (i, isolated_flag)| -> Result<(), CoreError> {
                buf.clear();
                index.within(i, radius, buf)?;
                *isolated_flag = buf.is_empty();
                Ok(())
            },
        )?;
        flags
            .into_iter()
            .enumerate()
            .filter_map(|(i, f)| f.then_some(i))
            .collect()
    };
    let _ = isolated_sync;
    Ok((values, isolated))
}

fn neighbor_transform(
    req: &SpurTransformRequest<'_>,
    coords: &[f64],
) -> Result<(Vec<f64>, Vec<usize>), CoreError> {
    // Standalone NN/ISO NEVER constructs UnitDiameterGeometry (local physical units only).
    let index = NeighborIndex::new(Distances::new(coords, req.n, req.d, req.metric)?)?;
    match req.kind {
        SpurTransformKind::Nn => {
            let (values, _) =
                transform_by_neighbors(req, |i, neighbors| index.nearest(i, neighbors))?;
            Ok((values, Vec::new()))
        }
        SpurTransformKind::Iso { radius } => {
            transform_by_neighbors(req, |i, neighbors| index.within(i, radius, neighbors))
        }
        _ => unreachable!("neighbor transform requires NN or ISO"),
    }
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
        SpurTransformKind::Nn => {
            let coords = req
                .coords
                .ok_or_else(|| CoreError::invalid_input("nn transform requires coordinates"))?;
            let (values, isolated_rows) = neighbor_transform(req, coords)?;
            Ok(SpurTransformOutput {
                values,
                whitening_rank: None,
                isolated_rows,
            })
        }
        SpurTransformKind::Iso { radius } => {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(CoreError::invalid_input(
                    "iso transform radius must be positive and finite",
                ));
            }
            let coords = req
                .coords
                .ok_or_else(|| CoreError::invalid_input("iso transform requires coordinates"))?;
            let (values, isolated_rows) = neighbor_transform(req, coords)?;
            Ok(SpurTransformOutput {
                values,
                whitening_rank: None,
                isolated_rows,
            })
        }
        SpurTransformKind::LbmGls => {
            let coords = req
                .coords
                .ok_or_else(|| CoreError::invalid_input("lbmgls transform requires coordinates"))?;
            let geom = UnitDiameterGeometry::new(coords, n, req.d, req.metric, false)?;
            let mut sigdm = geom.dense_brownian()?;
            super::double_demean(&mut sigdm, n);
            let pairs = basis::dense_eigenpairs(&mut sigdm, n, n)?;
            drop(sigdm);
            let (values, rank) = apply_lbmgls_eigen_with_rank(&pairs, n, req.y, req.n_y)?;
            Ok(SpurTransformOutput {
                values,
                whitening_rank: Some(rank),
                isolated_rows: Vec::new(),
            })
        }
    })?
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
    let rank = pairs
        .values
        .iter()
        .take_while(|&&value| value > LBM_GLS_EIG_TOL)
        .count();
    if rank == 0 {
        return Err(CoreError::degenerate(
            "LBM-GLS covariance has no eigenvalues above 1e-10",
        ));
    }
    if rank < n && pairs.values[rank] > basis::tau_floor(n) {
        let gap_tol = eigen_gap_tolerance(pairs.values[0], n);
        if (pairs.values[rank - 1] - pairs.values[rank]).abs() <= gap_tol {
            return Err(CoreError::tied(
                "LBM-GLS 1e-10 whitening cutoff falls inside a tied eigenvalue block",
            ));
        }
    }

    // Apply V diag(lambda^-1/2) V' M Y without materializing any dense n x n matrix.
    let mut centered = y.to_vec();
    crate::preparation::within(&mut centered, n_y, &vec![0; n], false)?;
    let mut vt_y = crate::zeroed(&[rank, n_y], "LBM-GLS eigen projections")?;
    linalg::multiply(
        &pairs.vectors[..rank * n],
        &centered,
        &mut vt_y,
        rank,
        n,
        n_y,
        false,
    );
    let mut v_scaled = crate::zeroed(&[n, rank], "LBM-GLS scaled factors")?;
    for (j, &value) in pairs.values[..rank].iter().enumerate() {
        let inv_sqrt = value.sqrt().recip();
        for i in 0..n {
            v_scaled[i * rank + j] = pairs.vectors[j * n + i] * inv_sqrt;
        }
    }
    let mut out = crate::zeroed(&[n, n_y], "LBM-GLS output")?;
    linalg::multiply(&v_scaled, &vt_y, &mut out, n, rank, n_y, false);
    center_columns(&mut out, n, n_y);
    if out.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::numerical_accuracy(
            "LBM-GLS whitening produced non-finite contrast entries",
        ));
    }
    Ok((out, rank))
}
