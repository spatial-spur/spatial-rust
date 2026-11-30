use crate::threads::{collect_mapped, use_parallel};
use crate::{checked_len, linalg, CoreError};

const TILE: usize = 256;

/// Stable evaluation of `phi(x) = -expm1(-x) / x` with `phi(0) = 1`.
#[inline]
pub(crate) fn phi_neg_exp(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else if x.abs() < 1e-8 {
        1.0 - 0.5 * x + (x * x) * (1.0 / 6.0)
    } else if x > 745.0 {
        // (-x).exp_m1() saturates cleanly at -1.0 without overflow or NaN.
        x.recip()
    } else {
        -(-x).exp_m1() / x
    }
}

/// The exponential family at infinite decay. Combine rows at identical
/// coordinates before forming the Gram matrix, including different declared sites.
pub(crate) fn independence_limit(
    locations: &crate::distance::Locations,
    basis: &[f64],
    width: usize,
) -> Result<Vec<f64>, CoreError> {
    let n = locations.representatives.len();
    let mut sums = crate::zeroed(&[n, width], "co-location projection")?;
    for (&g, row) in locations.ids.iter().zip(basis.chunks_exact(width)) {
        for (total, &value) in sums[g * width..(g + 1) * width].iter_mut().zip(row) {
            *total += value;
        }
    }
    let mut grid = crate::zeroed(&[width, width], "infinite-decay covariance")?;
    linalg::multiply(&sums, &sums, &mut grid, width, n, width, true);
    for i in 0..width {
        for j in 0..i {
            let value = grid[i * width + j].midpoint(grid[j * width + i]);
            grid[i * width + j] = value;
            grid[j * width + i] = value;
        }
    }
    Ok(grid)
}

/// The supported covariance kernel families on normalized distances `d in [0, 1]`.
/// Infinite decay `K(infinity)` is handled algebraically via `independence_limit`.
#[derive(Clone, Copy)]
pub(crate) enum Kernel {
    Exponential(f64),
    /// Stable constant-annihilating representative `-0.5 * d * phi(c * d)` (= expm1(-c*d)/(2*c)).
    /// Valid ONLY for contrasts R with `R' 1 = 0`.
    ProjectedSmallDecay(f64),
    /// Short-scale half-life kernel `exp(-ln(2) * d / h)` with `d == 0 -> 1.0`, avoiding
    /// subnormal underflow of `0.5 * h / ln(2)` when `h` is tiny.
    HalfLifeShort(f64),
    /// Long-scale half-life kernel `-0.5 * d * phi(ln(2) * d / h)` for finite positive `h`.
    HalfLifeDirect(f64),
    Brownian,
}

impl Kernel {
    fn fill(self, distance: &[f64], out: &mut [f64]) {
        match self {
            Self::Exponential(rate) => linalg::exp_scaled(distance, -rate, out),
            Self::ProjectedSmallDecay(rate) => {
                for (value, &d) in out.iter_mut().zip(distance) {
                    *value = -0.5 * d * phi_neg_exp(rate * d);
                }
            }
            Self::HalfLifeShort(half_life) => {
                let ln2 = std::f64::consts::LN_2;
                for (value, &d) in out.iter_mut().zip(distance) {
                    if d == 0.0 {
                        *value = 1.0;
                    } else {
                        let x = ln2 * (d / half_life);
                        *value = if !x.is_finite() || x > 745.0 {
                            0.0
                        } else {
                            (-x).exp()
                        };
                    }
                }
            }
            Self::HalfLifeDirect(half_life) => {
                // Target: -0.5 * d * phi(ln(2) * d / h) = (h / (2 ln 2)) * expm1(-ln(2) * d / h).
                let ln2 = std::f64::consts::LN_2;
                let asymp_scale = 0.5 * half_life / ln2;
                for (value, &d) in out.iter_mut().zip(distance) {
                    if d == 0.0 {
                        *value = 0.0;
                    } else {
                        let ratio = d / half_life;
                        let x = ln2 * ratio;
                        *value = if !x.is_finite() || x > 700.0 {
                            -asymp_scale
                        } else {
                            -0.5 * d * phi_neg_exp(x)
                        };
                    }
                }
            }
            Self::Brownian => {
                for (value, &d) in out.iter_mut().zip(distance) {
                    *value = -0.5 * d;
                }
            }
        }
    }
}

/// Project the exponential mesh across bases, appending each infinite-decay covariance.
pub(crate) fn project_mesh(
    bases: &[&[f64]],
    width: usize,
    scales: &[f64],
    locations: &crate::distance::Locations,
    fill_tile: impl Fn(usize, usize, usize, usize, &mut [f64]) + Sync,
) -> Result<Vec<Vec<f64>>, CoreError> {
    if scales
        .iter()
        .any(|&scale| !scale.is_finite() || scale < 0.0)
    {
        return Err(CoreError::invalid_input(
            "covariance scales must be finite and nonnegative",
        ));
    }
    let kernels = scales
        .iter()
        .copied()
        .map(Kernel::Exponential)
        .collect::<Vec<_>>();
    let mut grid = project_kernels(locations.ids.len(), bases, width, &kernels, fill_tile)?;
    for (&basis, values) in bases.iter().zip(&mut grid) {
        values.extend(independence_limit(locations, basis, width)?);
    }
    Ok(grid)
}

/// Tile pairwise distances strictly ONCE per tile across all kernels and bases, preserving
/// deterministic tile-ordered summation independent of worker thread count.
pub(crate) fn project_kernels(
    n: usize,
    bases: &[&[f64]],
    width: usize,
    kernels: &[Kernel],
    fill_tile: impl Fn(usize, usize, usize, usize, &mut [f64]) + Sync,
) -> Result<Vec<Vec<f64>>, CoreError> {
    if n == 0 || bases.is_empty() || kernels.is_empty() {
        return Err(CoreError::invalid_input(
            "expected positive covariance-grid dimensions",
        ));
    }
    let basis_len = checked_len(&[n, width])?;
    for &basis in bases {
        if width == 0 || basis.len() != basis_len {
            return Err(CoreError::invalid_input(
                "covariance-grid basis dimensions do not match",
            ));
        }
        if basis.iter().any(|v| !v.is_finite()) {
            return Err(CoreError::invalid_input(
                "covariance-grid basis must be finite",
            ));
        }
    }
    let basis_stride = checked_len(&[kernels.len(), width, width])?;
    let size = checked_len(&[bases.len(), basis_stride])?;
    let blocks = n.div_ceil(TILE);
    let mut tiles = Vec::with_capacity(blocks * (blocks + 1) / 2);
    for i in 0..blocks {
        for j in i..blocks {
            tiles.push((i * TILE, j * TILE));
        }
    }
    let evaluate = |tiles: &[(usize, usize)], output: &mut [f64]| {
        accumulate_tiles(n, bases, width, kernels, &fill_tile, tiles, output);
    };

    let mut result = crate::zeroed(&[size], "projected covariance grid")?;
    // Partition into fixed deterministic tile shards (always outer-loop over tiles so each
    // tile's distances are computed once) with identical reduction order in serial and parallel.
    let max_shards = (32 * 1024 * 1024 / (size * size_of::<f64>()).max(1)).clamp(1, 8);
    if tiles.len() <= 1 || max_shards == 1 {
        evaluate(&tiles, &mut result);
    } else {
        let stride = tiles.len().div_ceil(max_shards);
        let shards: Vec<_> = collect_mapped(0..tiles.len().div_ceil(stride), use_parallel(), |i| {
            let start = i * stride;
            let mut shard = vec![0.0_f64; size];
            evaluate(&tiles[start..(start + stride).min(tiles.len())], &mut shard);
            shard
        });
        for shard in shards {
            for (total, value) in result.iter_mut().zip(shard) {
                *total += value;
            }
        }
    }

    Ok(result
        .chunks_exact(basis_stride)
        .map(<[f64]>::to_vec)
        .collect())
}

fn accumulate_tiles(
    n: usize,
    bases: &[&[f64]],
    q: usize,
    kernels: &[Kernel],
    fill_tile: &impl Fn(usize, usize, usize, usize, &mut [f64]),
    tiles: &[(usize, usize)],
    output: &mut [f64],
) {
    let matrix_len = q * q;
    let basis_stride = kernels.len() * matrix_len;
    let block_size = n.min(TILE);
    let mut distance = vec![0.0; block_size * block_size];
    let mut kernel = vec![0.0; block_size * block_size];
    let mut product = vec![0.0; block_size * q];
    let mut contribution = vec![0.0; matrix_len];

    for &(i, j) in tiles {
        let ni = (n - i).min(TILE);
        let nj = (n - j).min(TILE);
        let distance = &mut distance[..ni * nj];
        let kernel = &mut kernel[..ni * nj];
        fill_tile(i, j, ni, nj, distance);
        for (k, &scale) in kernels.iter().enumerate() {
            scale.fill(distance, kernel);
            for (&basis, values) in bases.iter().zip(output.chunks_exact_mut(basis_stride)) {
                let out = &mut values[k * matrix_len..(k + 1) * matrix_len];
                linalg::multiply(
                    kernel,
                    &basis[j * q..(j + nj) * q],
                    &mut product,
                    ni,
                    nj,
                    q,
                    false,
                );
                linalg::multiply(
                    &basis[i * q..(i + ni) * q],
                    &product,
                    &mut contribution,
                    q,
                    ni,
                    q,
                    true,
                );
                for a in 0..q {
                    for b in a..q {
                        let ab = a * q + b;
                        let ba = b * q + a;
                        let value = if i == j {
                            0.5 * (contribution[ab] + contribution[ba])
                        } else {
                            contribution[ab] + contribution[ba]
                        };
                        out[ab] += value;
                        if ab != ba {
                            out[ba] += value;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::threads::run_with_threads;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    #[test]
    fn grouped_covariance_projection_preserves_each_basis() {
        let mut rng = ChaCha20Rng::seed_from_u64(1533);
        for n in [24, TILE + 3, 2 * TILE + 5] {
            let width = rng.gen_range(2..10);
            let kernels = [
                Kernel::Exponential(rng.gen_range(0.1..5.0)),
                Kernel::Brownian,
                Kernel::ProjectedSmallDecay(1e-4),
            ];
            let bases: Vec<Vec<f64>> = (0..3)
                .map(|_| (0..n * width).map(|_| rng.gen_range(-1.0..1.0)).collect())
                .collect();
            let bases: Vec<&[f64]> = bases.iter().map(Vec::as_slice).collect();
            let fill = |i: usize, j: usize, ni, nj, tile: &mut [f64]| {
                for a in 0..ni {
                    for b in 0..nj {
                        tile[a * nj + b] = (i + a).abs_diff(j + b) as f64 / n as f64;
                    }
                }
            };
            let project = |bases: &[&[f64]], kernels: &[Kernel], threads| {
                run_with_threads(Some(threads), || {
                    project_kernels(n, bases, width, kernels, fill)
                })
                .unwrap()
                .unwrap()
            };
            let grouped = project(&bases, &kernels, 4);
            assert_eq!(grouped, project(&bases, &kernels, 1));
            for (&basis, result) in bases.iter().zip(grouped) {
                for (kernel, matrix) in kernels.into_iter().zip(result.chunks_exact(width * width))
                {
                    assert_eq!(matrix, project(&[basis], &[kernel], 1)[0]);
                }
            }
        }
    }
}
