//! Core-owned deterministic RNG streams and draw validation for 0.6.0.

use crate::{checked_len, CoreError, HalfLifeDraws, SpurDraws};
use rand::seq::index;
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, StandardNormal};

pub const DEFAULT_SEED: u32 = 42;
pub const DEFAULT_NYSTROM_SEED: u32 = 1;
pub const MIN_TUNING_DRAWS: usize = 19;
pub const RNG_ID: &str = "rand_chacha::ChaCha20Rng/0.3+rand_distr::StandardNormal/0.4";

/// SPUR draws with owned row-major buffers for host adapters.
pub enum OwnedSpurDraws {
    Seeded {
        seed: u32,
        b_inf: usize,
        b_tune: usize,
    },
    SuppliedCombined {
        emat: Vec<f64>,
        nrep: usize,
    },
    SuppliedSeparate {
        emat_inf: Vec<f64>,
        b_inf: usize,
        emat_tune: Vec<f64>,
        b_tune: usize,
    },
}

impl OwnedSpurDraws {
    /// Borrow the draw buffers for a core SPUR request.
    pub fn as_borrowed(&self) -> SpurDraws<'_> {
        match *self {
            Self::Seeded {
                seed,
                b_inf,
                b_tune,
            } => SpurDraws::Seeded {
                seed,
                b_inf,
                b_tune,
            },
            Self::SuppliedCombined { ref emat, nrep } => SpurDraws::SuppliedCombined { emat, nrep },
            Self::SuppliedSeparate {
                ref emat_inf,
                b_inf,
                ref emat_tune,
                b_tune,
            } => SpurDraws::SuppliedSeparate {
                emat_inf,
                b_inf,
                emat_tune,
                b_tune,
            },
        }
    }
}

/// Half-life draws with an owned row-major buffer for host adapters.
pub enum OwnedHalfLifeDraws {
    Seeded { seed: u32, b: usize },
    Supplied { emat: Vec<f64>, b: usize },
}

impl OwnedHalfLifeDraws {
    /// Borrow the draw buffer for a core half-life request.
    pub fn as_borrowed(&self) -> HalfLifeDraws<'_> {
        match *self {
            Self::Seeded { seed, b } => HalfLifeDraws::Seeded { seed, b },
            Self::Supplied { ref emat, b } => HalfLifeDraws::Supplied { emat, b },
        }
    }
}

/// Domain-separated streams keyed from one caller `uint32` seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum RngStream {
    SpurInference = 1,
    SpurTuning = 2,
    SpurHalfLife = 3,
    NystromSubsets = 4,
}

/// Construct a deterministic `ChaCha20Rng` for `(seed, stream)`.
pub fn rng_for_stream(seed: u32, stream: RngStream) -> ChaCha20Rng {
    let mut key = [0u8; 32];
    key[0..4].copy_from_slice(&seed.to_le_bytes());
    let tag = b"SPATIAL-SPUR-0.6.0-RNG-STREAM";
    // Fill remaining 28 bytes deterministically from domain tag.
    key[4..32].copy_from_slice(&tag[..28]);
    let mut rng = ChaCha20Rng::from_seed(key);
    rng.set_stream(stream as u64);
    rng
}

/// Draw a `rows x cols` contiguous row-major matrix of independent `N(0, 1)` variates.
pub fn draw_standard_normal_matrix(
    rows: usize,
    cols: usize,
    seed: u32,
    stream: RngStream,
) -> Result<Vec<f64>, CoreError> {
    let len = checked_len(&[rows, cols])?;
    let mut rng = rng_for_stream(seed, stream);
    let mut out = crate::zeroed(&[len], "standard normal draw matrix")?;
    for v in &mut out {
        *v = StandardNormal.sample(&mut rng);
    }
    Ok(out)
}

/// Unbiased without-replacement sample of `k` distinct indices from `0..n`, sorted ascending
/// for deterministic subset storage while preserving canonical-order identity.
pub fn sample_without_replacement(n: usize, k: usize, rng: &mut ChaCha20Rng) -> Vec<usize> {
    if k == 0 || n == 0 {
        return Vec::new();
    }
    let take = k.min(n);
    let mut chosen = index::sample(rng, n, take).into_vec();
    chosen.sort_unstable();
    chosen
}

/// Normalize a supplied `rows x cols` draw matrix by column max-abs entry, verifying finite
/// values and strictly positive column norms. Returns the normalized matrix and squared L2 norms.
pub fn validate_and_normalize_draws(
    matrix: &[f64],
    rows: usize,
    cols: usize,
    min_cols: usize,
    label: &str,
) -> Result<(Vec<f64>, Vec<f64>), CoreError> {
    if rows == 0 || cols < min_cols {
        return Err(
            CoreError::invalid_input("invalid draw count").with_message(format!(
                "{label} requires rows >= 1 and at least {min_cols} columns (got {rows} x {cols})."
            )),
        );
    }
    let expected = checked_len(&[rows, cols])?;
    if matrix.len() != expected {
        return Err(
            CoreError::invalid_input("draw matrix dimension mismatch").with_message(format!(
                "{label} length {} does not match expected {rows} x {cols} ({expected}).",
                matrix.len()
            )),
        );
    }
    if matrix.iter().any(|v| !v.is_finite()) {
        return Err(CoreError::invalid_input(
            "simulation draw matrix must contain only finite entries",
        ));
    }
    let mut normalized = crate::zeroed(&[expected], "normalized simulation draws")?;
    let mut sq_norms = vec![0.0_f64; cols];
    for c in 0..cols {
        let mut max_abs = 0.0_f64;
        for r in 0..rows {
            max_abs = max_abs.max(matrix[r * cols + c].abs());
        }
        if !max_abs.is_finite() || max_abs == 0.0 {
            return Err(CoreError::invalid_input(
                "simulation draws must have finite positive column norms",
            ));
        }
        let mut sq = 0.0_f64;
        for r in 0..rows {
            let scaled = matrix[r * cols + c] / max_abs;
            normalized[r * cols + c] = scaled;
            sq += scaled * scaled;
        }
        if !sq.is_finite() || sq <= 0.0 {
            return Err(CoreError::invalid_input(
                "simulation draws must have finite positive column norms",
            ));
        }
        sq_norms[c] = sq;
    }
    Ok((normalized, sq_norms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn streams_are_deterministic_and_independent_across_domain_and_seed_boundaries() {
        for seed in [0_u32, 1, DEFAULT_SEED, u32::MAX] {
            let a1 = draw_standard_normal_matrix(4, 500, seed, RngStream::SpurInference).unwrap();
            let a2 = draw_standard_normal_matrix(4, 500, seed, RngStream::SpurInference).unwrap();
            assert_eq!(a1, a2);

            let t = draw_standard_normal_matrix(4, 500, seed, RngStream::SpurTuning).unwrap();
            let hl = draw_standard_normal_matrix(4, 500, seed, RngStream::SpurHalfLife).unwrap();
            assert_ne!(a1, t);
            assert_ne!(a1, hl);
            assert_ne!(t, hl);

            // Check empirical correlation between inference and tuning streams is near zero.
            let n = a1.len() as f64;
            let dot: f64 = a1.iter().zip(&t).map(|(x, y)| x * y).sum::<f64>() / n;
            assert!(dot.abs() < 0.1, "unexpected cross-stream corr {dot}");
        }
        let s0 = draw_standard_normal_matrix(2, 50, 0, RngStream::SpurInference).unwrap();
        let s1 = draw_standard_normal_matrix(2, 50, 1, RngStream::SpurInference).unwrap();
        assert_ne!(s0, s1);
    }

    #[test]
    fn normal_draws_have_expected_standard_moments() {
        let draws =
            draw_standard_normal_matrix(1, 20_000, DEFAULT_SEED, RngStream::SpurInference).unwrap();
        let mean = draws.iter().sum::<f64>() / draws.len() as f64;
        let var = draws.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / draws.len() as f64;
        assert!(mean.abs() < 0.03, "mean={mean}");
        assert!((var - 1.0).abs() < 0.04, "var={var}");
    }

    #[test]
    fn subset_sampler_is_unbiased_and_duplicate_free() {
        let mut rng = rng_for_stream(DEFAULT_NYSTROM_SEED, RngStream::NystromSubsets);
        let mut counts = [0usize; 10];
        for _ in 0..2000 {
            let sub = sample_without_replacement(10, 4, &mut rng);
            assert_eq!(sub.len(), 4);
            let uniq: HashSet<_> = sub.iter().copied().collect();
            assert_eq!(uniq.len(), 4);
            for idx in sub {
                counts[idx] += 1;
            }
        }
        // Expected count per index = 2000 * 4 / 10 = 800.
        for &c in &counts {
            assert!((c as f64 - 800.0).abs() < 90.0, "counts={counts:?}");
        }
    }
}
