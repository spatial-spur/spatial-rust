//! Exact and pooled Nyström demeaned Lévy–Brownian motion eigenbasis (`SVP.pdf` §2, §4.1).

use crate::basis::{self, positive_blocks, PositiveBlocks};
use crate::contract::{BasisKind, BasisMetadata};
use crate::distance::{symmetric_distances, Metric, UnitDiameterGeometry};
use crate::nystrom::{generate_landmarks, normalize_coords};
use crate::spur_op::double_demean;
use crate::threads::{collect_mapped, use_parallel};
use crate::{linalg, CoreError};

const ROW_TILE: usize = 128;

#[derive(Clone, Debug)]
pub(crate) struct LbmBasis {
    /// Raw descending positive eigenvalues `tilde_lambda` of `M_1 (-0.5 d) M_1` (`lambda_paper = tilde_lambda / m`).
    pub(crate) eigenvalues_raw: Vec<f64>,
    /// Row-major `m x q` orthonormal centered eigenvectors `U_q` (`U_q' U_q = I_q`, `U_q' 1 = 0`).
    pub(crate) vectors: Vec<f64>,
    pub(crate) blocks: PositiveBlocks,
    pub(crate) metadata: BasisMetadata,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SvpGeometry {
    Exact,
    Nystrom {
        seed: u32,
        landmarks: usize,
        samples: usize,
    },
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_lbm_basis(
    coords: &[f64],
    m: usize,
    d: usize,
    metric: Metric,
    geom: &UnitDiameterGeometry<'_>,
    q_fixed: Option<usize>,
    q_cap: usize,
    geometry: SvpGeometry,
) -> Result<LbmBasis, CoreError> {
    if m < 3 {
        return Err(CoreError::invalid_input(
            "SVP requires at least 3 spatial sites",
        ));
    }
    let max_rank = m - 1;
    let q_target = match q_fixed {
        Some(q) => {
            if q < 2 || q > max_rank {
                return Err(CoreError::invalid_input(
                    "requested q is outside supported SVP range [2, n_sites - 1]",
                )
                .with_message(format!(
                    "Requested q={q} must lie in [2, {max_rank}] for {m} spatial sites."
                )));
            }
            q
        }
        None => q_cap.min(max_rank).max(2),
    };

    match geometry {
        SvpGeometry::Exact => exact_lbm_basis(geom, q_fixed, q_target, BasisKind::Exact),
        SvpGeometry::Nystrom {
            seed,
            landmarks,
            samples,
        } => {
            if landmarks < 3 {
                return Err(CoreError::invalid_input(
                    "Nyström SVP requires at least 3 landmarks",
                ));
            }
            if samples == 0 {
                return Err(CoreError::invalid_input(
                    "Nyström SVP requires at least 1 landmark sample",
                ));
            }
            if landmarks >= m {
                return exact_lbm_basis(geom, q_fixed, q_target, BasisKind::Nystrom);
            }
            if let Some(q) = q_fixed {
                if q >= landmarks {
                    return Err(CoreError::invalid_input(
                        "requested q exceeds Nyström landmark capacity",
                    )
                    .with_message(format!(
                        "Requested q={q} must be strictly less than landmarks={landmarks}."
                    )));
                }
            }
            nystrom_lbm_basis(
                coords, m, d, metric, q_fixed, q_target, seed, landmarks, samples,
            )
        }
    }
}

fn exact_lbm_basis(
    geom: &UnitDiameterGeometry<'_>,
    q_fixed: Option<usize>,
    q_target: usize,
    kind: BasisKind,
) -> Result<LbmBasis, CoreError> {
    let m = geom.n();
    let mut sigdm = geom.dense_brownian()?;
    double_demean(&mut sigdm, m);

    let eigen = basis::symmetric_eigenpairs_with_op_size(&sigdm, m, q_target, m)?;
    let blocks = positive_blocks(&eigen.values, eigen.next_value, m);
    let q_avail = finalize_q_selection(q_fixed, &eigen.values, eigen.next_value, &blocks, m)?;

    let mut vectors = crate::zeroed(&[m, q_avail], "SVP exact LBM eigenvectors")?;
    for (col_idx, vec_col) in eigen.vectors.chunks_exact(m).take(q_avail).enumerate() {
        for (i, &val) in vec_col.iter().enumerate() {
            vectors[i * q_avail + col_idx] = val;
        }
    }
    // Re-center and MGS-orthonormalize retained columns to eliminate O(sqrt(m)*eps) drift.
    let kept = orthonormalize_centered(&mut vectors, m, q_avail);
    if kept < q_avail {
        return Err(CoreError::numerical_accuracy(
            "LBM eigenvector orthonormalization lost rank",
        ));
    }

    let n_eigen = eigen.values.len();
    let mut eigenvalues_raw = eigen.values;
    eigenvalues_raw.truncate(q_avail);
    let metadata = basis::rank_metadata(
        kind,
        q_target,
        q_avail,
        q_avail,
        blocks.more_positive || (q_avail < n_eigen.min(blocks.ends.last().copied().unwrap_or(0))),
        &blocks.ends,
    );
    Ok(LbmBasis {
        eigenvalues_raw,
        vectors,
        blocks,
        metadata,
    })
}

#[allow(clippy::too_many_arguments)]
fn nystrom_lbm_basis(
    coords: &[f64],
    m: usize,
    d: usize,
    metric: Metric,
    q_fixed: Option<usize>,
    q_target: usize,
    seed: u32,
    landmarks: usize,
    samples: usize,
) -> Result<LbmBasis, CoreError> {
    let (canon_coords, order) = normalize_coords(coords, m, d, metric)?;
    let canon_geom = UnitDiameterGeometry::new(&canon_coords, m, d, metric, false)?;
    let subsets = generate_landmarks(m, landmarks, samples, seed)?;
    let k_local = (q_target + 10).min(landmarks - 1);

    let extend_one = |idx: usize| -> Result<(Vec<f64>, usize, bool), CoreError> {
        let subset = &subsets[idx];
        let mut b_rr = symmetric_distances(
            landmarks,
            "SVP Nyström landmark Brownian",
            false,
            |i, j| -0.5 * canon_geom.dist_norm(subset[i], subset[j]),
        )?;
        double_demean(&mut b_rr, landmarks);

        let local = basis::symmetric_eigenpairs_with_op_size(&b_rr, landmarks, k_local, landmarks)?;
        let local_blocks = positive_blocks(&local.values, local.next_value, landmarks);
        let r_kept = local_blocks.retained_rank();
        if r_kept == 0 {
            let lmax = local.values.first().copied().unwrap_or(0.0);
            let tau = basis::tau_floor(landmarks);
            return Err(CoreError::calibration("unusable Nyström landmark subset").with_message(
                format!(
                    "SVP landmark sample {idx} (l={landmarks}) yielded no complete positive LBM block (lambda_max={lmax:.3e}, tau_floor={tau:.3e}); increase landmarks or use exact geometry."
                ),
            ));
        }

        // Form W_r = V_r * diag(mu_r^{-1/2}) (centered, size l x r_kept).
        let mut weights = crate::zeroed(&[landmarks, r_kept], "SVP landmark weights")?;
        for col in 0..r_kept {
            let inv_sqrt = local.values[col].sqrt().recip();
            let v_col = &local.vectors[col * landmarks..(col + 1) * landmarks];
            let mean = v_col.iter().sum::<f64>() / landmarks as f64;
            for (row, &val) in v_col.iter().enumerate() {
                weights[row * r_kept + col] = (val - mean) * inv_sqrt;
            }
        }

        // Stream m x l Brownian tiles and accumulate Phi_r = M_{1,m} (-0.5 d_{mr}) W_r.
        let mut phi = crate::zeroed(&[m, r_kept], "SVP projected landmark sample")?;
        let mut tile = vec![0.0_f64; ROW_TILE.min(m) * landmarks];
        for (block_idx, out_block) in phi.chunks_mut(ROW_TILE * r_kept).enumerate() {
            let rows = out_block.len() / r_kept;
            for (r, row_buf) in tile[..rows * landmarks]
                .chunks_exact_mut(landmarks)
                .enumerate()
            {
                let gi = block_idx * ROW_TILE + r;
                for (val, &sj) in row_buf.iter_mut().zip(subset) {
                    *val = -0.5 * canon_geom.dist_norm(gi, sj);
                }
            }
            linalg::multiply(
                &tile[..rows * landmarks],
                &weights,
                out_block,
                rows,
                landmarks,
                r_kept,
                false,
            );
        }
        linalg::center_columns(&mut phi, m, r_kept);
        let frob_sq: f64 = phi.iter().map(|v| v * v).sum();
        if !frob_sq.is_finite() || frob_sq <= 0.0 {
            return Err(CoreError::calibration(
                "SVP Nyström landmark sample produced zero embedded norm",
            )
            .with_message(format!(
                "SVP landmark sample {idx} produced zero or non-finite embedded norm; increase landmarks or use exact geometry."
            )));
        }
        Ok((phi, r_kept, local_blocks.more_positive))
    };

    let extended = collect_mapped::<_, _, _, Result<Vec<_>, CoreError>>(
        0..samples,
        use_parallel() && samples > 1,
        extend_one,
    )?;

    let any_local_more = extended.iter().any(|(_, _, more)| *more);
    let total_cols: usize = extended.iter().map(|(_, w, _)| *w).sum();
    let inv_root_m = (samples as f64).sqrt().recip();
    let mut psi = crate::zeroed(&[m, total_cols], "SVP pooled landmark matrix")?;
    let mut col_offset = 0usize;
    for (phi, width, _) in extended {
        for (dst_row, src_row) in psi
            .chunks_exact_mut(total_cols)
            .zip(phi.chunks_exact(width))
        {
            for (dst, &src) in dst_row[col_offset..col_offset + width]
                .iter_mut()
                .zip(src_row)
            {
                *dst = src * inv_root_m;
            }
        }
        col_offset += width;
    }

    let mut gram = crate::zeroed(&[total_cols, total_cols], "SVP pooled landmark Gram")?;
    linalg::multiply(&psi, &psi, &mut gram, total_cols, m, total_cols, true);
    let fetch = q_target.min(total_cols);
    let eigen = basis::symmetric_eigenpairs_with_op_size(&gram, total_cols, fetch, m)?;
    let mut blocks = positive_blocks(&eigen.values, eigen.next_value, m);
    if blocks.retained_rank() == fetch && any_local_more {
        blocks.more_positive = true;
    }
    let q_avail = finalize_q_selection(q_fixed, &eigen.values, eigen.next_value, &blocks, m)?;

    // Right map R = G_V * diag(tilde_lambda^{-1/2}) of size total_cols x q_avail.
    let mut right = crate::zeroed(&[total_cols, q_avail], "SVP pooled right factor")?;
    for col in 0..q_avail {
        let inv_sqrt = eigen.values[col].sqrt().recip();
        let g_vec = &eigen.vectors[col * total_cols..(col + 1) * total_cols];
        for (row, &val) in g_vec.iter().enumerate() {
            right[row * q_avail + col] = val * inv_sqrt;
        }
    }
    let mut u_canon = crate::zeroed(&[m, q_avail], "SVP pooled canonical basis")?;
    linalg::multiply(&psi, &right, &mut u_canon, m, total_cols, q_avail, false);
    drop(psi);
    drop(right);

    let kept = orthonormalize_centered(&mut u_canon, m, q_avail);
    if kept < q_avail {
        return Err(CoreError::calibration(
            "pooled Nyström LBM basis lost orthogonality",
        ));
    }

    // Restore caller site order: canonical row `c` came from original row `order[c]`.
    let mut vectors = crate::zeroed(&[m, q_avail], "SVP pooled LBM basis")?;
    for (canon_idx, &orig_idx) in order.iter().enumerate() {
        vectors[orig_idx * q_avail..(orig_idx + 1) * q_avail]
            .copy_from_slice(&u_canon[canon_idx * q_avail..(canon_idx + 1) * q_avail]);
    }

    let mut eigenvalues_raw = eigen.values;
    eigenvalues_raw.truncate(q_avail);
    let metadata = basis::rank_metadata(
        BasisKind::Nystrom,
        q_target,
        q_avail,
        q_avail,
        blocks.more_positive || any_local_more,
        &blocks.ends,
    );
    Ok(LbmBasis {
        eigenvalues_raw,
        vectors,
        blocks,
        metadata,
    })
}

fn finalize_q_selection(
    q_fixed: Option<usize>,
    values: &[f64],
    next_val: Option<f64>,
    blocks: &PositiveBlocks,
    m: usize,
) -> Result<usize, CoreError> {
    let lead = values.first().copied().unwrap_or(0.0);
    let thresh = basis::positive_eigen_threshold(lead, m);
    let observed_pos = values.iter().take_while(|&&v| v > thresh).count();

    if let Some(q) = q_fixed {
        if observed_pos < q {
            return Err(CoreError::invalid_input("insufficient positive LBM rank").with_message(
                format!(
                    "SVP LBM basis has insufficient positive rank for requested q={q} (positive rank {observed_pos}, lambda_max={lead:.3e}, tau_floor={:.3e}).",
                    basis::tau_floor(m)
                ),
            ));
        }
        let q_blocks = positive_blocks(&values[..q], values.get(q).copied().or(next_val), m);
        if q_blocks.cutoff_tied {
            return Err(
                CoreError::tied("requested q splits a tied LBM eigenspace").with_message(format!(
                    "Requested q={q} splits a tied LBM eigenspace; eligible complete block boundaries: {:?}.",
                    blocks.ends
                )),
            );
        }
        Ok(q)
    } else {
        let rank = blocks.retained_rank();
        if rank < 2 {
            return Err(CoreError::calibration(
                "SVP LBM basis has fewer than 2 complete positive directions",
            )
            .with_message(format!(
                "SVP LBM basis yielded {rank} complete positive directions (< 2 required); complete blocks={:?}.",
                blocks.ends
            )));
        }
        Ok(rank)
    }
}

/// Center each column and run two-pass Modified Gram–Schmidt on row-major `m x width` matrix.
fn orthonormalize_centered(mat: &mut [f64], m: usize, width: usize) -> usize {
    let mut cols: Vec<Vec<f64>> = (0..width)
        .map(|c| mat.chunks_exact(width).map(|row| row[c]).collect())
        .collect();
    let mut kept = width;
    for c in 0..width {
        let (prevs, rest) = cols.split_at_mut(c);
        let col = &mut rest[0];
        for _ in 0..2 {
            let mean = col.iter().sum::<f64>() / m as f64;
            for v in col.iter_mut() {
                *v -= mean;
            }
            for prev in &*prevs {
                let dot: f64 = prev.iter().zip(col.iter()).map(|(a, b)| a * b).sum();
                for (v, &p) in col.iter_mut().zip(prev) {
                    *v -= dot * p;
                }
            }
        }
        let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= 1e-12 {
            kept = c;
            break;
        }
        for v in col.iter_mut() {
            *v /= norm;
        }
    }
    for (i, row) in mat.chunks_exact_mut(width).enumerate() {
        for (c, col) in cols[..kept].iter().enumerate() {
            row[c] = col[i];
        }
    }
    kept
}
