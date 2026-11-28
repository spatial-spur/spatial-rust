//! 0.6.0 Landmark Nyström basis construction with shared `ChaCha20Rng` subsets
//! and actual symmetric `A_r^{-1/2}` weighting (`spec/0.6.0/scpc.md` §7).

use crate::basis::{self, positive_blocks, PositiveBlocks};
use crate::contract::{BasisKind, BasisMetadata};
use crate::distance::{Distances, Metric, UnitDiameterGeometry};
use crate::rng::{rng_for_stream, sample_without_replacement, RngStream};
use crate::{checked_len, linalg, CoreError};
use rayon::prelude::*;

const ROW_TILE: usize = 128;

/// Put sites in canonical order before seeded landmark sampling. For Euclidean
/// inputs, a common translation and scale condition the arithmetic without
/// changing distance ratios. The return value also records the scale divisor.
pub fn normalize_coords(
    coords: &[f64],
    n: usize,
    d: usize,
    metric: Metric,
) -> Result<(Vec<f64>, Vec<usize>, f64), CoreError> {
    let distance = Distances::new(coords, n, d, metric)?;
    let (mut values, scale) = if let Some(canonical) = distance.canonical_coordinates() {
        (canonical, 1.0)
    } else {
        let mut bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); d];
        for row in coords.chunks_exact(d) {
            for (&value, (min, max)) in row.iter().zip(&mut bounds) {
                *min = min.min(value);
                *max = max.max(value);
            }
        }
        let center: Vec<_> = bounds.iter().map(|(a, b)| a.midpoint(*b)).collect();
        let scaled: Vec<_> = coords
            .chunks_exact(d)
            .flat_map(|row| row.iter().zip(&center).map(|(x, c)| x - c))
            .collect();
        let divisor = scaled.iter().copied().map(f64::abs).fold(0.0, f64::max);
        (scaled, if divisor == 0.0 { 1.0 } else { divisor })
    };
    for value in &mut values {
        *value = if *value == 0.0 { 0.0 } else { *value / scale };
    }
    let order = distance.coordinate_order();
    let sorted = order
        .iter()
        .flat_map(|&i| values[i * d..(i + 1) * d].iter().copied())
        .collect();
    Ok((sorted, order, scale))
}

/// Generate `samples` independent without-replacement landmark subsets of size `size`
/// from `0..n` using core-owned `ChaCha20Rng` (`RngStream::NystromSubsets`).
pub(crate) fn generate_landmarks(
    n: usize,
    size: usize,
    samples: usize,
    seed: u32,
) -> Vec<Vec<usize>> {
    if size >= n {
        return vec![(0..n).collect()];
    }
    let mut rng = rng_for_stream(seed, RngStream::NystromSubsets);
    (0..samples)
        .map(|_| sample_without_replacement(n, size, &mut rng))
        .collect()
}

/// Controls the landmark Nyström approximation.
pub struct LandmarkRequest {
    pub avc: f64,
    pub components: usize,
    pub landmarks: usize,
    pub samples: usize,
    pub seed: u32,
}

/// Row-major Nyström basis (`n x (q + 1)`), and normalized/physical c0 & rank metadata.
pub struct LandmarkBasis {
    pub weights: Vec<f64>,
    pub c0_norm: f64,
    pub c0_phys: f64,
    pub candidates: Vec<usize>,
    pub tied: bool,
    pub cutoff_tied: bool,
    pub more_positive: bool,
    pub metadata: BasisMetadata,
}

/// Embed complete local eigenspaces via actual symmetric `A_r^{-1/2}`, then extract the
/// leading eigenspace of the pooled operator using unified `0.6.0` rank/gap rules.
pub fn landmark_basis(
    coords: &[f64],
    n: usize,
    width: usize,
    metric: Metric,
    request: &LandmarkRequest,
) -> Result<LandmarkBasis, CoreError> {
    let geom = UnitDiameterGeometry::new(coords, n, width, metric, false)?;
    let cal = crate::calibration::calibrate_geometry(&geom, request.avc)?;
    let l = request.landmarks.min(n);
    let subsets = generate_landmarks(n, l, request.samples, request.seed);
    landmark_basis_prepared(
        &geom,
        &subsets,
        cal.c_norm,
        cal.c_phys,
        request.components,
        true,
    )
}

/// Compute Nyström basis using precomputed full-site geometry, `c0_norm`, and landmark subsets
/// so geometry/calibration/sampling are never repeated during `q` expansion.
pub(crate) fn landmark_basis_prepared(
    geom: &UnitDiameterGeometry<'_>,
    subsets: &[Vec<usize>],
    c0_norm: f64,
    c0_phys: f64,
    q: usize,
    allow_exact_shortcut: bool,
) -> Result<LandmarkBasis, CoreError> {
    let n = geom.n();
    if subsets.is_empty() || q == 0 {
        return Err(CoreError::invalid_input(
            "invalid Nystrom landmark parameters",
        ));
    }
    let m = subsets[0].len();
    if q >= m || m > n || m < 2 || n > i32::MAX as usize {
        return Err(CoreError::invalid_input("invalid SCPC landmark dimensions"));
    }
    if subsets.iter().any(|s| s.len() != m) {
        return Err(CoreError::invalid_input(
            "landmark subsets must have identical size",
        ));
    }

    // Complete-sample shortcut when ell == m (single subset containing all sites).
    if allow_exact_shortcut && m == n {
        let dmat = geom.dense_norm_matrix()?;
        let exact = basis::scpc_basis_with_op_size(&dmat, n, c0_norm, q, n)?;
        let mut metadata = exact.metadata(q, q);
        metadata.kind = BasisKind::Nystrom;
        return Ok(LandmarkBasis {
            weights: exact.weights,
            c0_norm,
            c0_phys,
            candidates: exact.candidates,
            tied: exact.tied,
            cutoff_tied: exact.cutoff_tied,
            more_positive: exact.more_positive,
            metadata,
        });
    }

    let pairs = checked_len(&[m, m - 1])? / 2;
    let samples = subsets.len();
    let mut sub_distances = vec![0.0; checked_len(&[samples, pairs])?];
    if crate::threads::is_serial() || samples == 1 {
        for (block, subset) in sub_distances.chunks_exact_mut(pairs).zip(subsets) {
            let mut k = 0;
            for j in 0..m - 1 {
                for i in j + 1..m {
                    block[k] = geom.dist_norm(subset[i], subset[j]);
                    k += 1;
                }
            }
        }
    } else {
        sub_distances
            .par_chunks_exact_mut(pairs)
            .zip(subsets)
            .for_each(|(block, subset)| {
                let mut k = 0;
                for j in 0..m - 1 {
                    for i in j + 1..m {
                        block[k] = geom.dist_norm(subset[i], subset[j]);
                        k += 1;
                    }
                }
            });
    }

    let extend_one =
        |(idx, (triangle, subset)): (usize, (&[f64], &Vec<usize>))| -> Result<(Vec<f64>, usize, bool), CoreError> {
            let mut dense = crate::zeroed(&[m, m], "landmark distances")?;
            let mut k = 0;
            for j in 0..m - 1 {
                for i in j + 1..m {
                    dense[i * m + j] = triangle[k];
                    dense[j * m + i] = triangle[k];
                    k += 1;
                }
            }
            // Local Nystrom operator H_r uses m_op = m (= ell).
            let mut requested = q;
            let (local, retained) = loop {
                let local = basis::scpc_basis_with_op_size(&dense, m, c0_norm, requested, m)?;
                if local.cutoff_tied && requested < m - 1 {
                    requested = (requested * 2).min(m - 1);
                    continue;
                }
                let Some(&retained) = local.candidates.last() else {
                    let lmax = local.eigenvalues.first().copied().unwrap_or(0.0);
                    let tau = basis::tau_floor(m);
                    return Err(CoreError::calibration("unusable Nyström landmark subset").with_message(format!(
                        "Landmark sample {idx} (l={m}) yielded no complete positive spatial block (lambda_max={lmax:.3e}, tau_floor={tau:.3e}); increase landmarks or use exact SCPC geometry."
                    )));
                };
                break (local, retained);
            };

            // Compute U_r A_r^{-1/2} directly from the local eigenbasis (`A_r = diag(lambda_r)`).
            let weights = scale_local_eigenvectors(
                m,
                &local.weights,
                &local.eigenvalues,
                requested + 1,
                retained,
            )?;

            let projected = project_landmarks(geom, n, subset, &weights, retained, c0_norm, idx)?;
            Ok((projected, retained, local.more_positive))
        };

    let projected: Vec<(Vec<f64>, usize, bool)> = if crate::threads::is_serial() || samples == 1 {
        sub_distances
            .chunks_exact(pairs)
            .zip(subsets)
            .enumerate()
            .map(extend_one)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        sub_distances
            .par_chunks_exact(pairs)
            .zip(subsets)
            .enumerate()
            .map(extend_one)
            .collect::<Result<Vec<_>, _>>()?
    };
    drop(sub_distances);

    let any_local_more_positive = projected.iter().any(|(_, _, more)| *more);
    let total_columns = projected.iter().map(|(_, width, _)| width).sum();
    let mut wall = crate::zeroed(&[n, total_columns], "embedded landmark directions")?;
    let mut offset = 0;
    for (projection, width, _) in projected {
        for (destination, source) in wall
            .chunks_exact_mut(total_columns)
            .zip(projection.chunks_exact(width))
        {
            destination[offset..offset + width].copy_from_slice(source);
        }
        offset += width;
    }

    let (weights, blocks, meta) =
        combine_landmarks(&wall, n, q, total_columns, any_local_more_positive)?;
    Ok(LandmarkBasis {
        weights,
        c0_norm,
        c0_phys,
        candidates: blocks.ends,
        tied: blocks.tied,
        cutoff_tied: blocks.cutoff_tied,
        more_positive: blocks.more_positive,
        metadata: meta,
    })
}

/// Scale local orthonormal eigenvectors `U_r` by `A_r^{-1/2} = diag(lambda_r^{-1/2})`,
/// preserving exact invariance under orthogonal rotations of complete tied blocks.
fn scale_local_eigenvectors(
    m: usize,
    local_weights: &[f64],
    local_eigenvalues: &[f64],
    local_stride: usize,
    r: usize,
) -> Result<Vec<f64>, CoreError> {
    let threshold = basis::positive_eigen_threshold(local_eigenvalues[0], m);
    let mut inv_sqrt = Vec::with_capacity(r);
    for &lam in &local_eigenvalues[..r] {
        if !lam.is_finite() || lam <= threshold {
            return Err(CoreError::calibration(
                "local Nyström operator A_r is not strictly positive definite",
            ));
        }
        inv_sqrt.push(lam.sqrt().recip());
    }
    let mut weights = crate::zeroed(&[m, r], "A_r^{-1/2} weighted eigenvectors")?;
    for (src_row, dst_row) in local_weights
        .chunks_exact(local_stride)
        .zip(weights.chunks_exact_mut(r))
    {
        for (k, &scale) in inv_sqrt.iter().enumerate() {
            dst_row[k] = src_row[1 + k] * scale;
        }
    }
    Ok(weights)
}

fn project_landmarks(
    geom: &UnitDiameterGeometry<'_>,
    n: usize,
    subset: &[usize],
    weights: &[f64],
    q: usize,
    decay: f64,
    sample_idx: usize,
) -> Result<Vec<f64>, CoreError> {
    let m = subset.len();
    let mut projected = crate::zeroed(&[n, q], "projected Nystrom sample")?;
    let mut d = vec![0.0; ROW_TILE.min(n) * m];
    let mut kernel = d.clone();
    for (block_index, output) in projected.chunks_mut(ROW_TILE * q).enumerate() {
        let rows = output.len() / q;
        for (row, distances) in d[..rows * m].chunks_exact_mut(m).enumerate() {
            let i = block_index * ROW_TILE + row;
            for (value, &j) in distances.iter_mut().zip(subset) {
                let dij = geom.dist_norm(i, j);
                if !dij.is_finite() {
                    return Err(CoreError::numerical_accuracy(
                        "non-finite pairwise distance in Nystrom landmark projection",
                    ));
                }
                *value = dij;
            }
        }
        if decay < 0.01 {
            // Since U_r' 1 = 0, K_r - 1 has the exact same embedded column space without 1 - exp cancellation.
            for (dst, &dist) in kernel[..rows * m].iter_mut().zip(&d[..rows * m]) {
                *dst = (-decay * dist).exp_m1();
            }
        } else {
            linalg::exp_scaled(&d[..rows * m], -decay, &mut kernel[..rows * m]);
        }
        linalg::multiply(&kernel[..rows * m], weights, output, rows, m, q, false);
    }
    // Center and apply one Frobenius scale per landmark sample (preserves tied-block rotation invariance).
    let mut scale_squared = 0.0;
    for j in 0..q {
        let mean = projected.chunks_exact(q).map(|row| row[j]).sum::<f64>() / n as f64;
        for row in projected.chunks_exact_mut(q) {
            row[j] -= mean;
            scale_squared += row[j] * row[j];
        }
    }
    if !scale_squared.is_finite() || scale_squared <= 0.0 {
        return Err(CoreError::calibration("Nyström landmark sample produced zero embedded norm").with_message(format!(
            "Landmark sample {sample_idx} produced zero or non-finite embedded Frobenius norm; increase landmarks or use exact geometry."
        )));
    }
    let scale = scale_squared.sqrt().recip();
    for value in &mut projected {
        *value *= scale;
    }
    if projected.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::calibration(
            "Nyström landmark sample produced non-finite embedded entries; increase landmarks or use exact geometry",
        ));
    }
    Ok(projected)
}

pub(crate) fn combine_landmarks(
    wall: &[f64],
    n: usize,
    q: usize,
    columns: usize,
    any_local_more_positive: bool,
) -> Result<(Vec<f64>, PositiveBlocks, BasisMetadata), CoreError> {
    let mut gram = crate::zeroed(&[columns, columns], "landmark Gram matrix")?;
    linalg::multiply(wall, wall, &mut gram, columns, n, columns, true);
    let retained = q.min(columns);
    // Pooled operator H_pool = E E^T has operator size m_op = n!
    let eigen = basis::symmetric_eigenpairs_with_op_size(&gram, columns, retained, n)?;
    let mut blocks = positive_blocks(&eigen.values, eigen.next_value, n);
    let rank = blocks.ends.last().copied().unwrap_or(0);
    let mut weights = vec![(n as f64).sqrt().recip(); checked_len(&[n, q + 1])?];
    for row in weights.chunks_exact_mut(q + 1) {
        row[1..].fill(0.0);
    }
    if rank == 0 {
        if blocks.cutoff_tied {
            let meta = BasisMetadata {
                kind: BasisKind::Nystrom,
                q_requested: q,
                q_effective: 0,
                positive_rank_lower_bound: 1,
                total_positive_rank: None,
                all_positive_directions_used: Some(false),
                retained_tie_count: usize::from(blocks.tied),
            };
            return Ok((weights, blocks, meta));
        }
        let lmax = eigen.values.first().copied().unwrap_or(0.0);
        let tau = basis::tau_floor(n);
        return Err(CoreError::calibration("pooled Nyström operator has no complete positive spatial block").with_message(format!(
            "Pooled Nyström operator has no complete positive spatial block (lambda_max={lmax:.3e}, tau_floor={tau:.3e}); increase landmarks or use exact geometry."
        )));
    }

    let mut right = crate::zeroed(&[columns, rank], "right landmark directions")?;
    for (j, vector) in eigen.vectors[..rank * columns]
        .chunks_exact(columns)
        .enumerate()
    {
        let inverse = eigen.values[j].sqrt().recip();
        for (row, value) in right.chunks_exact_mut(rank).zip(vector) {
            row[j] = value * inverse;
        }
    }
    let mut directions = crate::zeroed(&[n, rank], "pooled landmark basis")?;
    linalg::multiply(wall, &right, &mut directions, n, columns, rank, false);

    // Forming W'W squares condition number; re-center and run two-pass MGS on site rows.
    let mut ortho_cols: Vec<Vec<f64>> = (0..rank)
        .map(|c| {
            let mut col: Vec<f64> = directions.chunks_exact(rank).map(|r| r[c]).collect();
            let mean = col.iter().sum::<f64>() / n as f64;
            for v in &mut col {
                *v -= mean;
            }
            col
        })
        .collect();
    let mut kept = 0usize;
    for c in 0..rank {
        let mut col = std::mem::take(&mut ortho_cols[c]);
        for _ in 0..2 {
            let mean = col.iter().sum::<f64>() / n as f64;
            for v in &mut col {
                *v -= mean;
            }
            for prev in &ortho_cols[..kept] {
                let dot: f64 = prev.iter().zip(&col).map(|(a, b)| a * b).sum();
                for (v, &p) in col.iter_mut().zip(prev) {
                    *v -= dot * p;
                }
            }
        }
        let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            break;
        }
        for v in &mut col {
            *v /= norm;
        }
        ortho_cols[kept] = col;
        kept += 1;
    }
    let final_rank = if kept < rank {
        blocks.ends.retain(|&end| end <= kept);
        blocks.cutoff_tied = blocks.ends.is_empty();
        blocks.more_positive = false;
        blocks.ends.last().copied().unwrap_or(0)
    } else {
        if rank == q && any_local_more_positive {
            blocks.more_positive = true;
        }
        rank
    };
    if final_rank == 0 && blocks.cutoff_tied {
        let meta = BasisMetadata {
            kind: BasisKind::Nystrom,
            q_requested: q,
            q_effective: 0,
            positive_rank_lower_bound: 1,
            total_positive_rank: None,
            all_positive_directions_used: Some(false),
            retained_tie_count: usize::from(blocks.tied),
        };
        return Ok((weights, blocks, meta));
    }
    for (i, row) in weights.chunks_exact_mut(q + 1).enumerate() {
        for (c, col) in ortho_cols[..final_rank].iter().enumerate() {
            row[1 + c] = col[i];
        }
    }

    let max_pos = blocks.ends.last().copied().unwrap_or(0);
    let meta = BasisMetadata {
        kind: BasisKind::Nystrom,
        q_requested: q,
        q_effective: final_rank,
        positive_rank_lower_bound: if blocks.more_positive {
            max_pos + 1
        } else {
            max_pos
        },
        total_positive_rank: if blocks.more_positive {
            None
        } else {
            Some(max_pos)
        },
        all_positive_directions_used: Some(!blocks.more_positive && final_rank == max_pos),
        retained_tie_count: usize::from(blocks.tied),
    };
    Ok((weights, blocks, meta))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::solve_c0_from_avc;
    use crate::distance::{distance_matrix, lower_triangle};

    #[test]
    fn landmark_sampling_is_reproducible_and_without_replacement() {
        let subsets = generate_landmarks(16, 8, 3, 42);
        assert_eq!(subsets, generate_landmarks(16, 8, 3, 42));
        assert_ne!(subsets, generate_landmarks(16, 8, 3, 43));
        for subset in subsets {
            assert_eq!(
                subset
                    .iter()
                    .copied()
                    .collect::<std::collections::HashSet<_>>()
                    .len(),
                8
            );
        }
    }

    #[test]
    fn pooled_landmarks_recover_left_singular_directions() {
        let wall = [1., 0., -1., 0., 0., 3., 0., -3., 0., 0.];
        let (out, blocks, _) = combine_landmarks(&wall, 5, 2, 2, false).unwrap();
        assert_eq!(blocks.ends, [1, 2]);
        let large = [0., 0., 1. / 2.0_f64.sqrt(), -1. / 2.0_f64.sqrt(), 0.];
        let small = [1. / 2.0_f64.sqrt(), -1. / 2.0_f64.sqrt(), 0., 0., 0.];
        for (column, expected) in [(1, large), (2, small)] {
            let dot: f64 = out
                .as_chunks::<3>()
                .0
                .iter()
                .zip(expected)
                .map(|(r, e)| r[column] * e)
                .sum();
            assert!((dot.abs() - 1.0).abs() < 1e-14);
        }
    }

    #[test]
    fn full_geographic_landmark_extension_spans_exact_subspace() {
        let n = 36;
        let mut coords = Vec::with_capacity(n * 2);
        for i in 0..n {
            let fi = i as f64;
            coords.push(-170.0 + (fi * 37.3).rem_euclid(340.0));
            coords.push(-65.0 + (fi * 19.7).rem_euclid(130.0));
        }
        let geom =
            UnitDiameterGeometry::new(&coords, n, 2, Metric::GreatCircleLonLat, true).unwrap();
        let cal = crate::calibration::calibrate_geometry(&geom, 0.1).unwrap();
        let subsets = generate_landmarks(n, n, 1, 7);
        let lb =
            landmark_basis_prepared(&geom, &subsets, cal.c_norm, cal.c_phys, 3, false).unwrap();
        let dm = geom.dense_norm_matrix().unwrap();
        let exact = basis::scpc_basis(&dm, n, lb.c0_norm, 3).unwrap();
        let mut p_approx = vec![0.0; n * n];
        let mut p_exact = vec![0.0; n * n];
        let a_sub: Vec<f64> = lb
            .weights
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|r| r[1..].iter().copied())
            .collect();
        let e_sub: Vec<f64> = exact
            .weights
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|r| r[1..].iter().copied())
            .collect();
        let mut a_sub_t = vec![0.0; 3 * n];
        let mut e_sub_t = vec![0.0; 3 * n];
        for i in 0..n {
            for c in 0..3 {
                a_sub_t[c * n + i] = a_sub[i * 3 + c];
                e_sub_t[c * n + i] = e_sub[i * 3 + c];
            }
        }
        linalg::multiply(&a_sub, &a_sub_t, &mut p_approx, n, 3, n, false);
        linalg::multiply(&e_sub, &e_sub_t, &mut p_exact, n, 3, n, false);
        for (a, b) in p_approx.iter().zip(&p_exact) {
            assert!((a - b).abs() < 1e-7, "projector diff a={a}, b={b}");
        }
    }

    #[test]
    fn unusable_colocated_landmark_subset_fails_clearly_without_skipping() {
        // 8 co-located sites out of 9 (floor = 28/36 < 0.9), landmarks = 4.
        // With seed = 1, subset draws may include an all-colocated 4-tuple and MUST fail clearly
        // rather than silently skipping subsets!
        let mut coords = vec![0.0_f64; 16];
        coords.extend_from_slice(&[1.0, 0.0]);
        let geom = UnitDiameterGeometry::new(&coords, 9, 2, Metric::Euclidean, true).unwrap();
        let subset_zero_rank = vec![vec![0, 1, 2, 3], vec![0, 1, 2, 8]];
        let err = landmark_basis_prepared(&geom, &subset_zero_rank, 1.0, 1.0, 1, false)
            .err()
            .expect("all-colocated landmark sample must fail without skipping");
        assert!(
            matches!(
                err.kind(),
                crate::ErrorKind::CalibrationFailed | crate::ErrorKind::InvalidInput
            ),
            "unexpected err: {err:?}"
        );
    }

    #[test]
    fn single_sample_nystrom_preserves_more_positive_and_matches_full_decay() {
        let n = 48;
        let coords: Vec<f64> = (0..n)
            .flat_map(|i| {
                let f = i as f64;
                [-105.0 + 0.31 * f + (f * 0.7).sin(), 30.0 + 0.19 * f]
            })
            .collect();
        let lb = landmark_basis(
            &coords,
            n,
            2,
            Metric::GreatCircleLonLat,
            &LandmarkRequest {
                avc: 0.03,
                components: 10,
                landmarks: 27,
                samples: 1,
                seed: 7,
            },
        )
        .unwrap();
        assert!(lb.more_positive);
        let dm = distance_matrix(&coords, n, 2, Metric::GreatCircleLonLat).unwrap();
        let full_c0_phys = solve_c0_from_avc(&lower_triangle(&dm, n), 0.03).unwrap();
        assert!((lb.c0_phys - full_c0_phys).abs() <= 1e-10 * full_c0_phys);
    }

    #[test]
    fn geographic_nystrom_lonlat_and_latlon_orderings_agree_exactly() {
        let n = 36;
        let lonlat: Vec<f64> = (0..n)
            .flat_map(|i| {
                let f = i as f64;
                [-120.0 + (f * 23.0) % 45.0, 25.0 + (f * 13.0) % 30.0]
            })
            .collect();
        let (norm_lonlat, perm_lonlat, _) =
            normalize_coords(&lonlat, n, 2, Metric::GreatCircleLonLat).unwrap();
        let latlon: Vec<f64> = lonlat
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|pair| [pair[1], pair[0]])
            .collect();
        let (norm_latlon, perm_latlon, _) =
            normalize_coords(&latlon, n, 2, Metric::GreatCircleLatLon).unwrap();
        assert_eq!(perm_lonlat, perm_latlon);
        let req = LandmarkRequest {
            avc: 0.05,
            components: 8,
            landmarks: 20,
            samples: 4,
            seed: 42,
        };
        let b1 = landmark_basis(&norm_lonlat, n, 2, Metric::GreatCircleLonLat, &req).unwrap();
        let b2 = landmark_basis(&norm_latlon, n, 2, Metric::GreatCircleLatLon, &req).unwrap();
        assert_eq!(b1.candidates, b2.candidates);
        assert_eq!(b1.c0_phys, b2.c0_phys);
        for (a, b) in b1.weights.iter().zip(&b2.weights) {
            assert!((a - b).abs() < 1e-12, "a={a}, b={b}");
        }
    }

    #[test]
    fn combine_landmarks_returns_cutoff_tied_zero_rank_so_scpc_can_double() {
        let n = 8usize;
        // Two orthonormal centered columns -> Gram matrix = I_2 (tied eigenvalues [1.0, 1.0]).
        let mut wall = vec![0.0_f64; n * 2];
        let s = (n as f64).sqrt().recip();
        for i in 0..n {
            let sign0 = if i < n / 2 { 1.0 } else { -1.0 };
            let sign1 = if (i % 2) == 0 { 1.0 } else { -1.0 };
            wall[i * 2] = sign0 * s;
            wall[i * 2 + 1] = sign1 * s;
        }
        // Request q=1 when next eigenvalue ties at 1.0 -> zero complete block, cutoff_tied=true, Ok(...) returned.
        let (_, blocks, meta) = combine_landmarks(&wall, n, 1, 2, true).unwrap();
        assert!(blocks.ends.is_empty());
        assert!(blocks.cutoff_tied);
        assert_eq!(meta.q_effective, 0);

        // Expanding to q=2 retains the complete tied block.
        let (_, blocks2, meta2) = combine_landmarks(&wall, n, 2, 2, false).unwrap();
        assert_eq!(blocks2.ends, vec![2]);
        assert!(!blocks2.cutoff_tied);
        assert_eq!(meta2.q_effective, 2);
    }
}
