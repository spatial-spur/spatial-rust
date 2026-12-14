use super::halflife::{
    add_halflife_likelihood_terms, half_life_covariances_from_h, half_life_mixture_checked,
    half_life_search_grid_060, half_power, halflife_cancellation_bound, halflife_tile_size,
    quadratic_form_from_sym_factor, MAX_HALFLIFE_TILE_BYTES,
};
use super::*;
use crate::contract::accept_halflife_level;
use crate::distance::distance_matrix;
use crate::{ErrorKind, HalfLifeDraws};

fn load_bench_200_spur() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/bench_200.csv"
    ))
    .expect("fixture csv");
    let mut y = Vec::new();
    let mut x_in = Vec::new();
    let mut coords = Vec::new();
    for line in text.lines().skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        let cols: Vec<f64> = line
            .split(',')
            .map(|s| s.trim().parse::<f64>().unwrap())
            .collect();
        y.push(cols[1]);
        x_in.extend_from_slice(&[1.0, cols[2], cols[3]]);
        // (s_1, s_2)
        coords.extend_from_slice(&[cols[6], cols[7]]);
    }
    (y, x_in, coords)
}

#[test]
fn brownian_basis_counts_multiple_retained_tied_blocks() {
    let n = 12;
    let coords: Vec<_> = (0..n)
        .flat_map(|i| {
            let theta = std::f64::consts::TAU * i as f64 / n as f64;
            [theta.cos(), theta.sin()]
        })
        .collect();
    let geom = UnitDiameterGeometry::for_spur(&coords, n, 2, Metric::Euclidean).unwrap();
    let (_, meta) = select_leading_basis(&geom.sigma_lbm_dm().unwrap(), &geom, 4).unwrap();
    assert_eq!(meta.retained_tie_count, 2);
}

// Build an explicit transformation matrix as an independent reference for
// the streamed NN/ISO operations, including their parallel path.
fn dense_neighbor_reference(req: &SpurTransformRequest<'_>) -> Vec<f64> {
    let n = req.n;
    let distances = distance_matrix(req.coords.unwrap(), n, req.d, req.metric).unwrap();
    let mut contrast = vec![0.0; n * n];
    for (i, (dst, src)) in contrast
        .chunks_exact_mut(n)
        .zip(distances.chunks_exact(n))
        .enumerate()
    {
        let radius = match req.kind {
            SpurTransformKind::Nn => src
                .iter()
                .copied()
                .filter(|&d| d > 0.0)
                .fold(f64::INFINITY, f64::min),
            SpurTransformKind::Iso { radius } => radius,
            _ => unreachable!(),
        };
        let selected = |j: usize, d: f64| match req.kind {
            SpurTransformKind::Nn => d > 0.0 && d == radius,
            _ => i != j && d < radius,
        };
        let count = src
            .iter()
            .enumerate()
            .filter(|&(j, &d)| selected(j, d))
            .count();
        if count > 0 {
            for (j, (cell, &d)) in dst.iter_mut().zip(src).enumerate() {
                if selected(j, d) {
                    *cell = -1.0 / count as f64;
                }
            }
            dst[i] = 1.0;
        }
    }
    let mut out = vec![0.0; req.y.len()];
    linalg::multiply(&contrast, req.y, &mut out, n, n, req.n_y, false);
    out
}

#[test]
fn streamed_neighbor_transforms_match_dense_reference() {
    let coords = [0.0, 0.0, 1.0, 2.0, 6.0];
    let y = [1.0, 3.0, 5.0, 7.0, 9.0];
    let nn = SpurTransformKind::Nn;
    let iso = SpurTransformKind::Iso { radius: 1.0 };
    let base = SpurTransformRequest {
        coords: Some(&coords),
        n: coords.len(),
        d: 1,
        metric: Metric::Euclidean,
        kind: nn,
        cluster_id: None,
        y: &y,
        n_y: 1,
        nthreads: Some(1),
    };
    let compare = |req: SpurTransformRequest<'_>| {
        let expected = dense_neighbor_reference(&req);
        let values = run_spur_transform(&req).unwrap();
        for (&actual, expected) in values.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
        values
    };
    for (kind, expected) in [
        (nn, [-4.0, -2.0, 4.0 / 3.0, 2.0, 2.0]),
        (iso, [-2.0, 2.0, 0.0, 0.0, 0.0]),
    ] {
        let values = compare(SpurTransformRequest { kind, ..base });
        for (actual, expected) in values.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
    }
    let err = run_spur_transform(&SpurTransformRequest {
        coords: Some(&[5.0; 3]),
        n: 3,
        y: &[1.0, 3.0, 5.0],
        ..base
    })
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    assert_eq!(
        compare(SpurTransformRequest {
            coords: Some(&[0.0, 1e-200, 1e160]),
            n: 3,
            y: &[1.0, 3.0, 5.0],
            ..base
        }),
        vec![-2.0, 2.0, 3.0]
    );
    let coords_many: Vec<f64> = (0..80).flat_map(|i| [i as f64, (i % 5) as f64]).collect();
    let y_many: Vec<f64> = (0..160).map(|i| (i as f64).sin()).collect();
    for kind in [nn, SpurTransformKind::Iso { radius: 0.01 }] {
        compare(SpurTransformRequest {
            coords: Some(&coords_many),
            n: 80,
            d: 2,
            metric: Metric::GreatCircleLatLon,
            kind,
            y: &y_many,
            n_y: 2,
            nthreads: Some(4),
            ..base
        });
    }
}

#[test]
fn cluster_transform_allows_one_observation() {
    let result = run_spur_transform(&SpurTransformRequest {
        coords: None,
        n: 1,
        d: 0,
        metric: Metric::Euclidean,
        kind: SpurTransformKind::Cluster,
        cluster_id: Some(&[0]),
        y: &[2.0, -3.0],
        n_y: 2,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(result, [0.0; 2]);
}

#[test]
fn spur_basis_subspace_retains_orthonormal_leading_eigendirection() {
    for offset in [5e-13, 2e-12] {
        let a = -1.0;
        let b = 1.0 + offset;
        let covariance = [a * a, a * b, a * b, b * b];
        let geom = UnitDiameterGeometry::for_spur(&[0.0, 1.0], 2, 1, Metric::Euclidean).unwrap();
        let (basis, info) = select_leading_basis(&covariance, &geom, 1).unwrap();
        assert_eq!(info.retained_tie_count, 0);
        assert!(basis[0] * basis[1] < 0.0);
        assert!(((basis[0] * basis[0] + basis[1] * basis[1]) - 1.0).abs() < 1e-14);
    }
}

#[test]
fn halflife_worker_scratch_and_likelihood_terms_are_stable() {
    let n_alternatives = 165;
    for q in [4, 64, 500, 1000, 1200] {
        let pairs = q * (q + 1) / 2;
        let (cols, packed) = halflife_tile_size(q, pairs, n_alternatives, 10_000);
        assert!(cols <= TILE_COLS);
        assert_eq!(packed, q <= 64);
        if packed {
            assert!(pairs * n_alternatives * size_of::<f64>() <= MAX_HALFLIFE_TILE_BYTES);
        }
        let tile_doubles = cols
            * (2 * q
                + if packed {
                    pairs + n_alternatives + 2
                } else {
                    0
                });
        assert!(tile_doubles * size_of::<f64>() <= MAX_HALFLIFE_TILE_BYTES);
    }
    let lower = [1e-7, 0.0, -1.0, 1.0];
    let draws = [1.0, 2.0, 1.0, 3.0];
    let form = quadratic_form_from_sym_factor(&lower, &draws, 2, 0).unwrap();
    assert!((form / 1e-14 - 1.0).abs() < 4.0 * f64::EPSILON);
    let log_total = linalg::log_sum_exp([1000.0, 1000.0].into_iter());
    assert!((log_total - 1000.0 - 2.0_f64.ln()).abs() < 1e-13);
    assert!(halflife_cancellation_bound(&[1e308, 1e308], 1).is_finite());
}

#[test]
fn halflife_confidence_set_excludes_exact_monte_carlo_boundaries() {
    for (level, boundary) in [(0.90, 9), (0.95, 4)] {
        assert!(!accept_halflife_level(boundary - 1, 99, level));
        assert!(!accept_halflife_level(boundary, 99, level));
        assert!(accept_halflife_level(boundary + 1, 99, level));
    }
}

fn make_deterministic_emat(q: usize, nrep: usize) -> Vec<f64> {
    // Box-Muller from deterministic LCG for self-contained Rust tests.
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next_u = || -> f64 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (state >> 11) as f64 * (1.0 / (1_u64 << 53) as f64);
        bits.clamp(1e-12, 1.0 - 1e-12)
    };
    let mut out = vec![0.0_f64; q * nrep];
    for chunk in out.chunks_mut(2) {
        let u1 = next_u();
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        chunk[0] = r * th.cos();
        if chunk.len() > 1 {
            chunk[1] = r * th.sin();
        }
    }
    out
}

#[test]
fn spur_decay_brackets_large_roots_and_checks_the_colocation_floor() {
    let coords: Vec<f64> = (0..10).map(|i| i as f64 * 1e-8).chain([1.0]).collect();
    let geom = UnitDiameterGeometry::for_spur(&coords, coords.len(), 1, Metric::Euclidean).unwrap();
    let targets = [0.03, 0.001, 0.0001];
    for &target in &targets {
        let cal = crate::calibration::calibrate_geometry(&geom, target).unwrap();
        let root = cal.c_norm;
        assert!(root > 10_240.0);
        assert!((crate::calibration::avg_correlation_geometry(&geom, root) - target).abs() < 1e-12);
    }
    let colocated =
        UnitDiameterGeometry::for_spur(&[0.0, 0.0, 1.0], 3, 1, Metric::Euclidean).unwrap();
    let err = crate::calibration::calibrate_geometry(&colocated, 1.0 / 3.0).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::CalibrationFailed);
    assert!(crate::calibration::calibrate_geometry(&colocated, 0.5).is_ok());
    assert!(crate::calibration::calibrate_geometry(&colocated, 0.1).is_err());
}

#[test]
fn residual_brownian_basis_preserves_orientation_at_paired_maxima() {
    let mut coords: Vec<f64> = (0..60).map(|i| i as f64 * (1.0 / 59.0)).collect();
    coords[59] = 1.0;
    let design: Vec<f64> = coords.iter().flat_map(|&s| [1.0, s - 0.5]).collect();
    let q = 15;
    let (design, _) = prepare_resid_design(&design, coords.len(), 2, q).unwrap();
    let geom = UnitDiameterGeometry::for_spur(&coords, coords.len(), 1, Metric::Euclidean).unwrap();
    let basis = prepare_resid_basis(&geom, &design, q).unwrap();

    // The second direction has opposite signs at its mirrored maxima.
    // The sign convention selects the earlier site when their magnitudes agree.
    let earlier = basis.basis_r[19 * q + 1];
    let later = basis.basis_r[40 * q + 1];
    assert!(earlier > 0.18 && (earlier + later).abs() < 1e-14);
}

#[test]
fn resolved_eigenvalue_gap_survives_projection_to_a_small_scale() {
    let coords = [0.0, 1e-12, 2e-12, 4e-12, 6e-12, 9e-12]
        .into_iter()
        .chain([0.0, 1e-12, 2e-12, 4e-12, 5e-12, 7e-12].map(|d| 1.0 + d))
        .collect::<Vec<_>>();
    let design: Vec<_> = (0..12)
        .flat_map(|i| if i < 6 { [1.0, 0.0] } else { [0.0, 1.0] })
        .collect();
    let geom = UnitDiameterGeometry::for_spur(&coords, 12, 1, Metric::Euclidean).unwrap();
    let (design, _) = prepare_resid_design(&design, 12, 2, 2).unwrap();
    let basis = prepare_resid_basis(&geom, &design, 2).unwrap();
    assert_eq!(basis.meta.retained_tie_count, 0);
}

#[test]
fn spur_cbar_and_diagnostics_are_deterministic_and_thread_invariant() {
    let (y, x_in, coords) = load_bench_200_spur();
    let n = y.len();
    let q = 8usize;
    let nrep = 1000usize;
    let emat = make_deterministic_emat(2 * q, nrep);

    let geom = UnitDiameterGeometry::for_spur(&coords, n, 2, Metric::Euclidean).unwrap();
    let c099 = crate::calibration::calibrate_geometry(&geom, 0.999).unwrap();
    let c099_repeat = crate::calibration::calibrate_geometry(&geom, 0.999).unwrap();
    assert_eq!(c099.c_norm.to_bits(), c099_repeat.c_norm.to_bits());
    let mean_rho = crate::calibration::avg_correlation_geometry(&geom, c099.c_norm);
    assert!((mean_rho - 0.999).abs() < 1e-12, "mean_rho={mean_rho}");

    // Pipeline vs individual tests match to machine precision and are thread invariant.
    let pipe_1 = run_spur_pipeline(&SpurPipelineRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        x_in: &x_in,
        k_x: 3,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        transform_vars: &x_in,
        n_transform_vars: 3,
        nthreads: Some(1),
    })
    .unwrap();
    let pipe_4 = run_spur_pipeline(&SpurPipelineRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        x_in: &x_in,
        k_x: 3,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        transform_vars: &x_in,
        n_transform_vars: 3,
        nthreads: Some(4),
    })
    .unwrap();
    let i0_ind = run_spur_i0(&SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        nthreads: Some(2),
    })
    .unwrap();
    let i0r_ind = run_spur_i0_resid(&SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x_in),
        k_x: 3,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        nthreads: Some(2),
    })
    .unwrap();

    // Finite Monte Carlo p-values are attainable ranks.
    for p in [
        &pipe_1.i0.pvalue,
        &pipe_1.i1.pvalue,
        &pipe_1.i0resid.pvalue,
        &pipe_1.i1resid.pvalue,
    ] {
        let rank = p[0] * (nrep + 1) as f64;
        assert!(rank >= 1.0 && (rank - rank.round()).abs() < 1e-12);
    }

    assert!((pipe_1.i0.lr[0] - i0_ind.lr[0]).abs() < 1e-12);
    assert!((pipe_1.i0.pvalue[0] - i0_ind.pvalue[0]).abs() < 1e-12);
    assert!((pipe_1.i0.ha_param - i0_ind.ha_param).abs() < 1e-12);
    assert!((pipe_1.i0resid.lr[0] - i0r_ind.lr[0]).abs() < 1e-12);
    assert!((pipe_1.i0resid.pvalue[0] - i0r_ind.pvalue[0]).abs() < 1e-12);
    let transform_ind = run_spur_transform(&SpurTransformRequest {
        coords: Some(&coords),
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &x_in,
        n_y: 3,
        kind: SpurTransformKind::LbmGls,
        cluster_id: None,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(pipe_1.transformed_vars, transform_ind);

    // Check I(0) grid maxima invariant
    assert!(!pipe_1.i0.rho_grid.is_empty());
    let max_p = pipe_1.i0.pvalue_mat.iter().copied().fold(0.0_f64, f64::max);
    assert!((pipe_1.i0.pvalue[0] - max_p).abs() < 1e-15);

    // Thread count invariance
    assert!((pipe_1.i0.lr[0] - pipe_4.i0.lr[0]).abs() < 1e-13);
    assert!((pipe_1.i1.lr[0] - pipe_4.i1.lr[0]).abs() < 1e-13);
    assert!((pipe_1.i0resid.lr[0] - pipe_4.i0resid.lr[0]).abs() < 1e-13);
    assert!((pipe_1.i1resid.lr[0] - pipe_4.i1resid.lr[0]).abs() < 1e-13);
    for (&a, &b) in pipe_1.transformed_vars.iter().zip(&pipe_4.transformed_vars) {
        assert!((a - b).abs() < 1e-13);
    }
}

#[test]
fn spur_halflife_and_lbmgls_invariance_and_colocation() {
    let (y, _, coords) = load_bench_200_spur();
    let n = y.len();
    let q = 8usize;
    let nrep = 300usize;
    let emat = make_deterministic_emat(q, nrep);

    let hl_1 = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat,
            b: nrep,
        },
        q,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    let hl_2 = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat,
            b: nrep,
        },
        q,
        level: 0.95,
        nthreads: Some(2),
    })
    .unwrap();
    let (hl1_grid, hl1_pv) = hl_1.initial_grid(true);
    let (_, hl2_pv) = hl_2.initial_grid(true);
    let bounds_1 = hl_1.component_bounds(true);
    assert!(hl1_pv.len() >= 20);
    assert_eq!(hl1_pv.len(), hl1_grid.len());
    assert!(bounds_1[0][0] > 0.0);
    assert_eq!(bounds_1.last().unwrap()[1], f64::INFINITY);
    assert_eq!(bounds_1, hl_2.component_bounds(true));
    for (&a, &b) in hl1_pv.iter().zip(&hl2_pv) {
        assert!((a - b).abs() < 1e-14);
    }

    // Affine invariance: y -> -2.5 * y + 17 preserves angular likelihood.
    let y_aff: Vec<f64> = y.iter().map(|&v| -2.5 * v + 17.0).collect();
    let hl_aff = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_aff,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat,
            b: nrep,
        },
        q,
        level: 0.95,
        nthreads: Some(2),
    })
    .unwrap();
    for (&a, &b) in hl1_pv.iter().zip(&hl_aff.initial_grid(true).1) {
        assert!((a - b).abs() < 1e-12, "p_orig={a}, p_aff={b}");
    }

    // Co-located LBM-GLS rank < n - 1 and zero constant vector action.
    let coords_col = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    // Pass the 5 x 2 row-major matrix [y, ones].
    let y_mat = [1.0, 1.0, 2.0, 1.0, -1.0, 1.0, 0.5, 1.0, 3.0, 1.0];
    let req = SpurTransformRequest {
        coords: Some(&coords_col),
        n: 5,
        d: 2,
        metric: Metric::Euclidean,
        kind: SpurTransformKind::LbmGls,
        cluster_id: None,
        y: &y_mat,
        n_y: 2,
        nthreads: Some(1),
    };
    let lbm = run_spur_transform(&req).unwrap();

    // Reference H = V diag(lambda^-1/2) V' for the centered covariance -P D P / 2.
    let geometry = UnitDiameterGeometry::for_spur(&coords_col, 5, 2, Metric::Euclidean).unwrap();
    let mut sigma: Vec<f64> = geometry.dense_brownian().unwrap();
    double_demean(&mut sigma, 5);
    let pairs = basis::dense_eigen(&mut sigma, 5, 5).unwrap();
    let mut h = [0.0; 25];
    let mut rank = 0;
    for (vector, &val) in pairs.vectors.as_chunks::<5>().0.iter().zip(&pairs.values) {
        if val > 1e-10 {
            rank += 1;
            for i in 0..5 {
                for j in 0..5 {
                    h[i * 5 + j] += vector[i] * vector[j] / val.sqrt();
                }
            }
        }
    }
    assert_eq!(rank, 3);
    let mut expected = [0.0; 10];
    linalg::multiply(&h, &y_mat, &mut expected, 5, 5, 2, false);
    center_columns(&mut expected, 5, 2);
    for (&actual, expected) in lbm.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-12);
    }
    for row in lbm.as_chunks::<2>().0 {
        assert!(row[1].abs() < 1e-12);
    }
    assert!((lbm[0] - lbm[2]).abs() < 1e-12);
    assert!(
        lbm.as_chunks::<2>()
            .0
            .iter()
            .map(|r| r[0])
            .sum::<f64>()
            .abs()
            < 1e-12
    );

    let iso = run_spur_transform(&SpurTransformRequest {
        kind: SpurTransformKind::Iso { radius: 0.5 },
        ..req
    })
    .unwrap();
    let delta = y_mat[0] - y_mat[2];
    assert_eq!(
        iso,
        vec![delta, 0.0, -delta, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn spur_validates_residual_and_halflife_dimensions_and_scales_invariantly() {
    let n = 12usize;
    let k_x = 3usize;
    let coords: Vec<f64> = (0..n)
        .flat_map(|i| {
            let fi = i as f64;
            [(fi * 0.7).sin() + 0.1 * fi, (fi * 1.1).cos()]
        })
        .collect();
    let y: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.53).sin() + 0.2).collect();
    let mut x_in = Vec::with_capacity(n * k_x);
    for i in 0..n {
        let fi = i as f64;
        x_in.extend_from_slice(&[1.0, (fi * 0.37).cos(), (fi * 0.89).sin() + 0.1 * fi]);
    }

    // Finding 3a: q > n - k_x is rejected cleanly (q=10, 11 for n=12, k_x=3 -> dof=9).
    for q_bad in [n - k_x + 1, n - 1] {
        let emat_bad = make_deterministic_emat(2 * q_bad, 50);
        let err0 = run_spur_i0_resid(&SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: Some(&x_in),
            k_x,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &emat_bad,
                nrep: 50,
            },
            q: q_bad,
            nthreads: Some(1),
        })
        .unwrap_err();
        assert_eq!(err0.kind(), ErrorKind::InvalidInput);
        let err1 = run_spur_i1_resid(&SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: Some(&x_in),
            k_x,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &emat_bad,
                nrep: 50,
            },
            q: q_bad,
            nthreads: Some(1),
        })
        .unwrap_err();
        assert_eq!(err1.kind(), ErrorKind::InvalidInput);
    }

    // Legal boundary q == n - k_x succeeds cleanly.
    let q_legal = n - k_x;
    let emat_legal = make_deterministic_emat(2 * q_legal, 60);
    let ok_res = run_spur_i0_resid(&SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x_in),
        k_x,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &emat_legal,
            nrep: 60,
        },
        q: q_legal,
        nthreads: Some(1),
    })
    .unwrap();
    assert!(ok_res.lr[0].is_finite() && ok_res.pvalue[0].is_finite());

    // Co-located points reducing covariance rank below q are rejected explicitly.
    let mut coords_col = Vec::with_capacity(n * 2);
    for i in 0..n {
        let site = (i % 6) as f64;
        coords_col.extend_from_slice(&[site, (site * 1.3).sin()]);
    }
    let emat_rank = make_deterministic_emat(2 * 7, 40);
    let err_rank = run_spur_i0_resid(&SpurRequest {
        coords: &coords_col,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x_in),
        k_x,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &emat_rank,
            nrep: 40,
        },
        q: 7,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_rank.kind(), ErrorKind::InvalidInput);

    // Finding 3b: Half-life rejects q=1, constant y, and zero projection, while accepting n=3, q=2.
    let emat_1 = make_deterministic_emat(1, 50);
    let err_q1 = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat_1,
            b: 50,
        },
        q: 1,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_q1.kind(), ErrorKind::InvalidInput);
    let q1_test = SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x_in),
        k_x,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &emat_1,
            nrep: 50,
        },
        q: 1,
        nthreads: Some(1),
    };
    assert_eq!(
        run_spur_i0(&q1_test).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        run_spur_i1(&q1_test).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        run_spur_i0_resid(&q1_test).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        run_spur_i1_resid(&q1_test).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let emat_2 = make_deterministic_emat(2, 50);
    // All centered covariance shapes on an equilateral triangle are scalar
    // multiples of the identity, despite retaining two positive directions.
    let equilateral = [0.0, 0.0, 1.0, 0.0, 0.5, 3.0_f64.sqrt() / 2.0];
    let equilateral_hl = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &equilateral,
        n: 3,
        d: 2,
        metric: Metric::Euclidean,
        y: &[0.0, 1.0, -0.5],
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat_2,
            b: 50,
        },
        q: 2,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(
        equilateral_hl.status,
        crate::contract::HalfLifeStatus::UninformativeWithinProfile
    );
    assert_eq!(
        equilateral_hl.component_bounds(true),
        vec![[0.0, f64::INFINITY]]
    );
    assert!(equilateral_hl.initial_grid(true).1.is_empty() && equilateral_hl.trace.is_empty());
    assert!(!equilateral_hl.exact_zero.has_count);
    let equilateral_y = [0.0, 1.0, -0.5];
    let intercept = [1.0, 1.0, 1.0];
    let diagnostic_draws = make_deterministic_emat(4, 50);
    let equilateral_test = SpurRequest {
        coords: &equilateral,
        n: 3,
        d: 2,
        metric: Metric::Euclidean,
        y: &equilateral_y,
        n_y: 1,
        x_in: Some(&intercept),
        k_x: 1,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &diagnostic_draws,
            nrep: 50,
        },
        q: 2,
        nthreads: Some(1),
    };
    for out_i0 in [
        run_spur_i0(&equilateral_test).unwrap(),
        run_spur_i0_resid(&equilateral_test).unwrap(),
    ] {
        assert_eq!(
            out_i0.calibration_status,
            crate::contract::CalibrationStatus::UninformativeWithinProfile
        );
        assert_eq!(out_i0.pvalue, vec![1.0]);
        assert_eq!(out_i0.cvalue, vec![f64::INFINITY; 3]);
    }
    for out_i1 in [
        run_spur_i1(&equilateral_test).unwrap(),
        run_spur_i1_resid(&equilateral_test).unwrap(),
    ] {
        assert_eq!(
            out_i1.calibration_status,
            crate::contract::CalibrationStatus::UninformativeWithinProfile
        );
        assert_eq!(out_i1.pvalue, vec![1.0]);
        assert_eq!(out_i1.cvalue, vec![f64::INFINITY; 3]);
    }
    let const_y = vec![5.0; n];
    let err_const = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &const_y,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat_2,
            b: 50,
        },
        q: 2,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_const.kind(), ErrorKind::DegenerateVariance);

    // 3-site legal half-life check (n=3, q=2).
    let coords_3 = [0.0, 0.0, 1.0, 0.0, 0.3, 0.9];
    let y_3 = [0.0, 1.0, -0.5];
    let hl_3 = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords_3,
        n: 3,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_3,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat_2,
            b: 50,
        },
        q: 2,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    let b3 = hl_3.component_bounds(true);
    assert!(b3[0][0].is_finite() && !b3.last().unwrap()[1].is_nan());

    // Finding 5: Column scaling of X_in (1e-12 and 1e12) leaves projection and inference invariant,
    // while true rank deficiency is still rejected.
    let (_, _, coords_200) = load_bench_200_spur();
    let n200 = 100usize;
    let coords_sub = &coords_200[..n200 * 2];
    let y_sub: Vec<f64> = (0..n200).map(|i| ((i as f64) * 0.31).sin()).collect();
    let mut x_orig = Vec::with_capacity(n200 * 2);
    let mut x_tiny = Vec::with_capacity(n200 * 2);
    let mut x_huge = Vec::with_capacity(n200 * 2);
    for i in 0..n200 {
        let v = ((i as f64) * 0.77).cos() + 0.1 * ((i as f64) * 0.13).sin();
        x_orig.extend_from_slice(&[1.0, v]);
        x_tiny.extend_from_slice(&[1.0, v * 1e-12]);
        x_huge.extend_from_slice(&[1.0, v * 1e12]);
    }
    let emat_s = make_deterministic_emat(2 * 8, 200);
    let run_scaled = |xm: &[f64]| {
        run_spur_i0_resid(&SpurRequest {
            coords: coords_sub,
            n: n200,
            d: 2,
            metric: Metric::Euclidean,
            y: &y_sub,
            n_y: 1,
            x_in: Some(xm),
            k_x: 2,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &emat_s,
                nrep: 200,
            },
            q: 8,
            nthreads: Some(1),
        })
        .unwrap()
    };
    let r_orig = run_scaled(&x_orig);
    let r_tiny = run_scaled(&x_tiny);
    let r_huge = run_scaled(&x_huge);
    assert!((r_orig.lr[0] - r_tiny.lr[0]).abs() < 1e-11);
    assert!((r_orig.lr[0] - r_huge.lr[0]).abs() < 1e-11);
    assert!((r_orig.ha_param - r_tiny.ha_param).abs() < 1e-12);
    assert!((r_orig.pvalue[0] - r_tiny.pvalue[0]).abs() < 1e-12);

    // Collinear and zero columns are projected out to the same column-space rank and test result.
    let mut x_dep = Vec::with_capacity(n200 * 4);
    for i in 0..n200 {
        let v = x_orig[i * 2 + 1];
        x_dep.extend_from_slice(&[1.0, v * 1e-12, v * 3e-12, 0.0]);
    }
    let (qx_dep, rank_dep, _) = orthonormal_design_basis(&x_dep, n200, 4).unwrap();
    assert_eq!(rank_dep, 2);
    assert_eq!(qx_dep.len(), n200 * 2);
    let r_dep = run_spur_i0_resid(&SpurRequest {
        coords: coords_sub,
        n: n200,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_sub,
        n_y: 1,
        x_in: Some(&x_dep),
        k_x: 4,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &emat_s,
            nrep: 200,
        },
        q: 8,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((r_orig.lr[0] - r_dep.lr[0]).abs() < 1e-11);
    assert!((r_orig.ha_param - r_dep.ha_param).abs() < 1e-12);
    assert!((r_orig.pvalue[0] - r_dep.pvalue[0]).abs() < 1e-12);

    // Wide redundant designs (k_x >= n with low rank) still succeed with accurate Q_X;
    // zero-rank, n = 0, saturated, and q > n - rank designs fail cleanly.
    let n_small = 12;
    let wide_cols = n_small + 4;
    let mut x_wide = Vec::with_capacity(n_small * wide_cols);
    for i in 0..n_small {
        let v = x_orig[i * 2 + 1];
        x_wide.push(1.0);
        x_wide.push(v);
        for c in 2..wide_cols {
            x_wide.push(if c % 2 == 0 { 1.0 } else { v } * (c as f64));
        }
    }
    let (qx_wide, wide_rank, _) = orthonormal_design_basis(&x_wide, n_small, wide_cols).unwrap();
    assert_eq!(wide_rank, 2);
    assert_eq!(qx_wide.len(), n_small * 2);
    let mut gram = vec![0.0_f64; 4];
    linalg::multiply(&qx_wide, &qx_wide, &mut gram, 2, n_small, 2, true);
    assert!((gram[0] - 1.0).abs() < 1e-12 && (gram[3] - 1.0).abs() < 1e-12);
    assert!(gram[1].abs() < 1e-12 && gram[2].abs() < 1e-12);
    let resid_wide = residual_project_matrix(&x_wide, &qx_wide, n_small, 2, wide_cols);
    let max_wide = x_wide.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    assert!(resid_wide.iter().all(|v| v.abs() <= 1e-11 * max_wide));
    let emat_small = make_deterministic_emat(2 * 4, 80);
    let run_small = |xm: &[f64], kx: usize, q_req: usize| {
        run_spur_i0_resid(&SpurRequest {
            coords: &coords_sub[..n_small * 2],
            n: n_small,
            d: 2,
            metric: Metric::Euclidean,
            y: &y_sub[..n_small],
            n_y: 1,
            x_in: Some(xm),
            k_x: kx,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &emat_small,
                nrep: 80,
            },
            q: q_req,
            nthreads: Some(1),
        })
    };
    let r_small_2 = run_small(&x_orig[..n_small * 2], 2, 4).unwrap();
    let r_small_wide = run_small(&x_wide, wide_cols, 4).unwrap();
    assert!((r_small_2.lr[0] - r_small_wide.lr[0]).abs() < 1e-11);
    assert!((r_small_2.pvalue[0] - r_small_wide.pvalue[0]).abs() < 1e-12);
    assert_eq!(
        prepare_resid_design(&x_wide, n_small, wide_cols, n_small - 1)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        orthonormal_design_basis(&[], 0, 5).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        orthonormal_design_basis(&vec![0.0; n_small * 2], n_small, 2)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let eye3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert_eq!(
        orthonormal_design_basis(&eye3, 3, 3).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    // Division by the column maximum remains valid even when its reciprocal
    // would overflow, and response location does not determine degeneracy.
    let tiny = [1e-320, 0.0, 0.0, 1e-320, -1e-320, -1e-320];
    assert_eq!(orthonormal_design_basis(&tiny, 3, 2).unwrap().1, 2);
    let basis = [1.0 / 2.0_f64.sqrt(), -1.0 / 2.0_f64.sqrt(), 0.0];
    let p = prepare_y_projections(&[1e13, 1e13 + 1.0, 1e13 - 1.0], 3, 1, &basis, 1, None, None)
        .unwrap();
    assert!(p[0].is_finite() && p[0] != 0.0);

    // Residual degeneracy is invariant to an additive offset when the design
    // spans constants, even with the constant represented by the column sum.
    let x: Vec<f64> = (0..3).flat_map(|i| [i as f64, (1 - i) as f64]).collect();
    let (design, cond) = prepare_resid_design(&x, 3, 2, 1).unwrap();
    let residual_projection =
        |y| prepare_y_projections(y, 3, 1, &basis, 1, Some((&design, cond)), None);
    let unshifted = residual_projection(&[-1.0, 1.0, 0.0]).unwrap();
    assert_eq!(
        residual_projection(&[1e13 - 1.0, 1e13 + 1.0, 1e13]).unwrap(),
        unshifted
    );
    assert_eq!(
        residual_projection(&[-f64::MAX, f64::MAX, 0.0]).unwrap(),
        unshifted
    );
}

#[test]
fn optimized_omega_grid_quantiles_halflife_and_tiny_coords_match_reference() {
    // 1. projected_omega_grid parity for n < 256 and n > 256 (serial & parallel)
    let (_, _, coords_200) = load_bench_200_spur();
    let geom_200 = UnitDiameterGeometry::for_spur(&coords_200, 200, 2, Metric::Euclidean).unwrap();
    let lbm_200 = prepare_lbm_basis(
        &geom_200,
        select_leading_basis(&geom_200.sigma_lbm_dm().unwrap(), &geom_200, 8).unwrap(),
    )
    .unwrap();
    let mr_200 = lbm_200.mr;
    let c_vals = [0.25, 1.5, 8.0, 42.0, 120.0];
    let grid_serial = run_with_threads(Some(1), || {
        geom_200.projected_omega_grid(&c_vals, &mr_200, 8).unwrap()
    })
    .unwrap();
    let grid_par = run_with_threads(Some(4), || {
        geom_200.projected_omega_grid(&c_vals, &mr_200, 8).unwrap()
    })
    .unwrap();
    for (idx, &c) in c_vals.iter().enumerate() {
        let ref_om = geom_200.projected_omega_from_mr(c, &mr_200, 8).unwrap();
        for k in 0..64 {
            assert!(
                (grid_serial[idx * 64 + k] - ref_om[k]).abs() < 1e-12,
                "n=200 serial diff at c={c}: {}",
                (grid_serial[idx * 64 + k] - ref_om[k]).abs()
            );
            assert_eq!(
                grid_serial[idx * 64 + k].to_bits(),
                grid_par[idx * 64 + k].to_bits()
            );
        }
    }
    let _ = lbm_200.basis_r;

    let n_big = 513usize;
    let coords_big: Vec<f64> = (0..n_big)
        .flat_map(|i| {
            let f = i as f64;
            [(f * 0.37).sin() + 0.05 * f, (f * 0.83).cos()]
        })
        .collect();
    let geom_big =
        UnitDiameterGeometry::for_spur(&coords_big, n_big, 2, Metric::Euclidean).unwrap();
    let lbm_big = prepare_lbm_basis(
        &geom_big,
        select_leading_basis(&geom_big.sigma_lbm_dm().unwrap(), &geom_big, 6).unwrap(),
    )
    .unwrap();
    let mr_big = lbm_big.mr;
    let big_serial = run_with_threads(Some(1), || {
        geom_big.projected_omega_grid(&c_vals, &mr_big, 6).unwrap()
    })
    .unwrap();
    let big_par = run_with_threads(Some(4), || {
        geom_big.projected_omega_grid(&c_vals, &mr_big, 6).unwrap()
    })
    .unwrap();
    for (idx, &c) in c_vals.iter().enumerate() {
        let ref_om = geom_big.projected_omega_from_mr(c, &mr_big, 6).unwrap();
        for k in 0..36 {
            assert!((big_serial[idx * 36 + k] - ref_om[k]).abs() < 1e-12);
            assert_eq!(
                big_serial[idx * 36 + k].to_bits(),
                big_par[idx * 36 + k].to_bits()
            );
        }
    }

    // Rank-test critical values use the corresponding null order statistics.
    let mut draws: Vec<_> = (1..=99).rev().map(f64::from).collect();
    assert_eq!(monte_carlo_cutoffs(&mut draws), vec![99.0, 95.0, 90.0]);
    assert_eq!(monte_carlo_count_ge(&draws, 99.0), 1);
    assert!(((monte_carlo_count_ge(&draws, 99.0) + 1) as f64 / 100.0 - 0.02).abs() < 1e-15);
    assert!(((monte_carlo_count_ge(&draws, 100.0) + 1) as f64 / 100.0 - 0.01).abs() < 1e-15);
    assert_eq!(monte_carlo_count_ge(&[5.0; 99], 5.0), 99);
    assert_eq!(monte_carlo_cutoffs(&mut [1.0; 8]), vec![f64::INFINITY; 3]);

    // 3. Compare both single- and multiple-tile, fast and log-scale
    // half-life paths to a spectral factor-based reference calculation.
    let n_hl = 64usize;
    let coords_hl = &coords_200[..n_hl * 2];
    let y_hl: Vec<f64> = (0..n_hl).map(|i| ((i as f64) * 0.41).sin() + 0.1).collect();
    for (q_hl, nrep_hl) in [(4, TILE_COLS + 3), (8, 80), (15, 80), (60, 7), (61, 7)] {
        let emat_hl = make_deterministic_emat(q_hl, nrep_hl);
        let out_fast = run_spur_halflife(&SpurHalfLifeRequest {
            coords: coords_hl,
            n: n_hl,
            d: 2,
            metric: Metric::Euclidean,
            y: &y_hl,
            cluster_id: None,
            draws: HalfLifeDraws::Supplied {
                emat: &emat_hl,
                b: nrep_hl,
            },
            q: q_hl,
            level: 0.80,
            nthreads: Some(1),
        })
        .unwrap();

        // Reference log-sum-exp evaluation without the packed fast path.
        let g = UnitDiameterGeometry::for_spur(coords_hl, n_hl, 2, Metric::Euclidean).unwrap();
        let sigdm_bm = g.sigma_lbm_dm().unwrap();
        let (basis_r, _) = select_leading_basis(&sigdm_bm, &g, q_hl).unwrap();
        let mut mr = basis_r.clone();
        center_columns(&mut mr, n_hl, q_hl);
        let p_vec = prepare_y_projections(&y_hl, n_hl, 1, &basis_r, q_hl, None, None).unwrap();
        let (_, compact_h) = half_life_search_grid_060(g.d_min_norm).unwrap();
        let mut omegas = g.independence_limit(&mr, q_hl).unwrap();
        omegas.extend(
            half_life_covariances_from_h(&g, &mr, q_hl, &compact_h[1..compact_h.len() - 1])
                .unwrap(),
        );
        omegas.extend(g.projected_kernels(&[Kernel::Brownian], &mr, q_hl).unwrap());
        let ho_f: Vec<_> = omegas
            .chunks_exact(q_hl * q_hl)
            .map(|omega| factor_omega_spectral(omega, q_hl).unwrap())
            .collect();
        let (half_lives, masses, _) = half_life_mixture_checked(g.d_min_norm, g.diameter).unwrap();
        let ha_f: Vec<_> = half_life_covariances_from_h(&g, &mr, q_hl, &half_lives)
            .unwrap()
            .chunks_exact(q_hl * q_hl)
            .map(|omega| factor_omega_spectral(omega, q_hl).unwrap())
            .collect();
        let q_f = q_hl as f64;
        let (_, fast_pvs) = out_fast.initial_grid(true);
        for (idx, ho) in ho_f.iter().enumerate() {
            if q_hl >= 60 && idx % 10 != 0 {
                continue;
            }
            let mut xc_obs = vec![0.0_f64; q_hl];
            linalg::multiply(&ho.sym_inv_sqrt, &p_vec, &mut xc_obs, q_hl, q_hl, 1, false);
            let log_ho_obs =
                ho.log_inv_sqrt_det - 0.5 * q_f * xc_obs.iter().map(|v| v * v).sum::<f64>().ln();
            let lr_obs: f64 = ha_f
                .iter()
                .zip(&masses)
                .map(|(ha, weight)| {
                    let mut xc = vec![0.0_f64; q_hl];
                    linalg::multiply(&ha.sym_inv_sqrt, &p_vec, &mut xc, q_hl, q_hl, 1, false);
                    let lha = ha.log_inv_sqrt_det
                        - 0.5 * q_f * xc.iter().map(|v| v * v).sum::<f64>().ln();
                    weight * (lha - log_ho_obs).exp()
                })
                .sum::<f64>();
            let mut exceed = 0usize;
            for c in 0..nrep_hl {
                let e_col: Vec<f64> = (0..q_hl).map(|r| emat_hl[r * nrep_hl + c]).collect();
                let mut x = vec![0.0_f64; q_hl];
                linalg::multiply(&ho.sym_sqrt, &e_col, &mut x, q_hl, q_hl, 1, false);
                let mut z0 = vec![0.0_f64; q_hl];
                linalg::multiply(&ho.sym_inv_sqrt, &x, &mut z0, q_hl, q_hl, 1, false);
                let log_ho =
                    ho.log_inv_sqrt_det - 0.5 * q_f * z0.iter().map(|v| v * v).sum::<f64>().ln();
                let avg: f64 = ha_f
                    .iter()
                    .zip(&masses)
                    .map(|(ha, weight)| {
                        let mut z1 = vec![0.0_f64; q_hl];
                        linalg::multiply(&ha.sym_inv_sqrt, &x, &mut z1, q_hl, q_hl, 1, false);
                        let lha = ha.log_inv_sqrt_det
                            - 0.5 * q_f * z1.iter().map(|v| v * v).sum::<f64>().ln();
                        weight * (lha - log_ho).exp()
                    })
                    .sum::<f64>();
                if avg >= lr_obs {
                    exceed += 1;
                }
            }
            let ref_p = (exceed + 1) as f64 / (nrep_hl + 1) as f64;
            let fast_p = fast_pvs[idx];
            assert!(
                (fast_p - ref_p).abs() < 1e-12,
                "q={q_hl} idx={idx}: fast={fast_p} ref={ref_p}",
            );
        }
    }

    // 4. Tiny positive coordinate scale invariance (coords * 1e-12)
    let coords_tiny: Vec<f64> = coords_hl.iter().map(|&v| v * 1e-12).collect();
    let emat_tiny = make_deterministic_emat(6, 100);
    let hl_orig = run_spur_halflife(&SpurHalfLifeRequest {
        coords: coords_hl,
        n: n_hl,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_hl,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat_tiny,
            b: 100,
        },
        q: 6,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    let hl_tiny = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords_tiny,
        n: n_hl,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_hl,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &emat_tiny,
            b: 100,
        },
        q: 6,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    let (bo, bt) = (
        hl_orig.component_bounds(true),
        hl_tiny.component_bounds(true),
    );
    assert!(
        (bo[0][0] - bt[0][0]).abs() < 1e-12
            && (bo.last().unwrap()[1] - bt.last().unwrap()[1]).abs() < 1e-12
    );
    assert!((hl_tiny.max_dist - hl_orig.max_dist * 1e-12).abs() < 1e-22);

    // A large ratio can underflow its reciprocal power despite a nonzero
    // weighted term. The fast path must mark that draw for log-space repair.
    let mut sums = [0.0_f64];
    add_halflife_likelihood_terms(&mut sums, &[1e11], &[1.0], 1e140, |x| half_power(x, 60));
    assert!(sums[0].is_nan());
    let dominant_log = 140.0_f64 * 10.0_f64.ln() - 30.0 * (1e11_f64).ln();
    let secondary_log = 0.0_f64 - 30.0 * (1e7_f64).ln();
    let true_log_sum = linalg::log_sum_exp([dominant_log, secondary_log].into_iter());
    assert!(true_log_sum > -200.0 * 10.0_f64.ln());
    assert!(true_log_sum - secondary_log > 40.0);

    // Sparse and extreme cluster IDs must map cleanly without OOM or overflow.
    let y_cl = [1.0, 3.0, 10.0, 20.0];
    let tr = run_spur_transform(&SpurTransformRequest {
        kind: SpurTransformKind::Cluster,
        n: 4,
        d: 0,
        metric: Metric::Euclidean,
        coords: None,
        y: &y_cl,
        n_y: 1,
        cluster_id: Some(&[usize::MAX, 1_000_000_000, usize::MAX, 1_000_000_000]),
        nthreads: Some(1),
    })
    .unwrap();
    assert!((tr[0] - (-4.5)).abs() < 1e-12);
    assert!((tr[1] - (-8.5)).abs() < 1e-12);
    assert!((tr[2] - 4.5).abs() < 1e-12);
    assert!((tr[3] - 8.5).abs() < 1e-12);
}

#[test]
fn residual_design_constant_span_enforces_projector_accuracy_bound() {
    let n = 60;
    let x_good: Vec<_> = (1..=n)
        .flat_map(|i| {
            let scaled = 2.0 * (i as f64 / n as f64);
            [scaled + 1.0, -scaled]
        })
        .collect();
    assert!(prepare_resid_design(&x_good, n, 2, 6).is_ok());

    let x_bad: Vec<_> = (1..=n)
        .flat_map(|i| {
            let scaled = 1e6 * i as f64;
            [scaled + 1.0, -scaled]
        })
        .collect();
    assert_eq!(
        prepare_resid_design(&x_bad, n, 2, 6)
            .err()
            .map(|e| e.kind()),
        Some(ErrorKind::InvalidInput)
    );
    // Residual norm (~1e-13) lies strictly between 64*eps*rank (1.42e-14) and 64*eps*k_x (2.86e-12),
    // verifying padding redundant zero columns cannot loosen the constant-span gate.
    let mean_i = 0.5 * (n as f64 + 1.0);
    let x_padded: Vec<f64> = (1..=n)
        .flat_map(|i| {
            std::iter::once(1.0 + 1e-13 * (i as f64 - mean_i)).chain(std::iter::repeat_n(0.0, 200))
        })
        .collect();
    assert_eq!(
        prepare_resid_design(&x_padded, n, 201, 6)
            .err()
            .map(|e| e.kind()),
        Some(ErrorKind::InvalidInput)
    );
}

#[test]
fn residual_tests_require_constant_span_and_are_invariant_to_x_beta_shifts() {
    let n = 40usize;
    let q = 6usize;
    let nrep = 120usize;
    let coords: Vec<f64> = (0..n)
        .flat_map(|i| [((i * 17) % 41) as f64 / 41.0, ((i * 29) % 43) as f64 / 43.0])
        .collect();
    let x: Vec<f64> = (0..n).map(|i| 1.5 + (i as f64 * 0.23).sin()).collect();
    let x_in: Vec<f64> = x.iter().flat_map(|&xi| [xi, 1.0 - xi]).collect();
    let eps: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.37).cos() + 0.1 * (i as f64))
        .collect();
    let shifted_y: Vec<f64> = eps.iter().zip(&x).map(|(&e, &x)| e + 1e6 * x).collect();
    let emat: Vec<f64> = (0..2 * q * nrep)
        .map(|k| (((k * 31 + 7) % 97) as f64 - 48.0) / 25.0)
        .collect();

    let req = SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &eps,
        n_y: 1,
        x_in: Some(&x),
        k_x: 1,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        nthreads: Some(1),
    };
    for err in [
        run_spur_i0_resid(&req).unwrap_err(),
        run_spur_i1_resid(&req).unwrap_err(),
        run_spur_pipeline(&SpurPipelineRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &eps,
            x_in: &x,
            k_x: 1,
            draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
            q,
            transform_vars: &x,
            n_transform_vars: 1,
            nthreads: Some(1),
        })
        .unwrap_err(),
    ] {
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            err.message(),
            "SPUR residual tests require a design spanning a constant vector"
        );
    }

    let req = SpurRequest {
        x_in: Some(&x_in),
        k_x: 2,
        ..req
    };
    let base_i0 = run_spur_i0_resid(&req).unwrap();
    let shift_i0 = run_spur_i0_resid(&SpurRequest {
        y: &shifted_y,
        ..req
    })
    .unwrap();
    assert!(
        (base_i0.lr[0] - shift_i0.lr[0]).abs() <= 1e-8 * base_i0.lr[0].abs().max(1.0),
        "base={}, shift={}",
        base_i0.lr[0],
        shift_i0.lr[0]
    );
    assert!((base_i0.pvalue[0] - shift_i0.pvalue[0]).abs() < 1e-12);

    let base_i1 = run_spur_i1_resid(&req).unwrap();
    let shift_i1 = run_spur_i1_resid(&SpurRequest {
        y: &shifted_y,
        ..req
    })
    .unwrap();
    assert!(
        (base_i1.lr[0] - shift_i1.lr[0]).abs() <= 1e-8 * base_i1.lr[0].abs().max(1.0),
        "base={}, shift={}",
        base_i1.lr[0],
        shift_i1.lr[0]
    );
    assert!((base_i1.pvalue[0] - shift_i1.pvalue[0]).abs() < 1e-12);

    // Response strictly inside span(X) must be rejected cleanly.
    let err = run_spur_i0_resid(&SpurRequest { y: &x, ..req }).unwrap_err();
    assert!(err.message().contains("zero variation"));
}

#[test]
fn half_life_mixture_has_exact_mean_and_weights() {
    let (half_lives, weights, panels) = half_life_mixture_checked(1e-8, 1.0).unwrap();
    assert!((1..=64).contains(&panels));
    assert!((weights.iter().sum::<f64>() - 1.0).abs() < 1e-15);
    // Rounding the outer weight differently can change near-tied Monte Carlo ranks.
    assert_eq!(weights.last(), Some(&(0.06667134430868787 / 4.0)));
    let mean = half_lives
        .iter()
        .zip(weights)
        .map(|(&h, w)| h * w)
        .sum::<f64>();
    assert!((mean - 0.5).abs() < 1e-14, "mean={mean}");
}

#[test]
fn half_life_mixture_resolves_the_close_pair_contrast() {
    let sites = [0.0, 1e-8, 0.3, 0.6, 1.0];
    let geom = UnitDiameterGeometry::for_spur(&sites, 5, 1, Metric::Euclidean).unwrap();
    // The four Helmert contrasts form an orthonormal basis of the centered space.
    let mut basis = [0.0; 5 * 4];
    for j in 0..4 {
        let span = (j + 1) as f64;
        let scale = (span * (span + 1.0)).sqrt().recip();
        for i in 0..=j {
            basis[i * 4 + j] = scale;
        }
        basis[(j + 1) * 4 + j] = -span * scale;
    }
    let observed = [2.0_f64.sqrt(), 0.0, 0.0, 0.0];
    let (half_lives, weights, _) =
        half_life_mixture_checked(geom.d_min_norm, geom.diameter).unwrap();
    let mixture: f64 = half_life_covariances_from_h(&geom, &basis, 4, &half_lives)
        .unwrap()
        .as_chunks::<16>()
        .0
        .iter()
        .zip(weights)
        .map(|(omega, weight)| {
            let factor = factor_omega_spectral(omega, 4).unwrap();
            let form =
                quadratic_form_from_sym_factor(&factor.sym_inv_sqrt, &observed, 1, 0).unwrap();
            weight * factor.log_inv_sqrt_det.exp() / form.powi(2)
        })
        .sum();
    // Independent adaptive integration of the angular Gaussian density in h.
    assert!((mixture / 3.632914971239679e-9 - 1.0).abs() < 1e-10);
}

#[test]
fn spur_rejects_zero_draws_reports_tuning_power_and_is_row_permutation_invariant() {
    let n = 24;
    // Symmetric 1D points (-1.0, ..., 1.0) so simple eigenvectors can flip signs under permutation
    // if eigenvectors are not anchored by canonical coordinate order.
    let coords: Vec<f64> = (0..n)
        .map(|i| -1.0 + 2.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let y: Vec<f64> = coords
        .iter()
        .enumerate()
        .map(|(i, &s)| s + 0.1 * ((i as f64 * 0.7).sin()))
        .collect();
    let q = 4;
    let nrep = 25;

    let zero_draws = vec![0.0_f64; 2 * q * nrep];
    for err in [
        run_spur_i0(&SpurRequest {
            coords: &coords,
            n,
            d: 1,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: None,
            k_x: 0,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &zero_draws,
                nrep,
            },
            q,
            nthreads: Some(1),
        })
        .unwrap_err(),
        run_spur_i1(&SpurRequest {
            coords: &coords,
            n,
            d: 1,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: None,
            k_x: 0,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &zero_draws,
                nrep,
            },
            q,
            nthreads: Some(1),
        })
        .unwrap_err(),
        run_spur_halflife(&SpurHalfLifeRequest {
            coords: &coords,
            n,
            d: 1,
            metric: Metric::Euclidean,
            y: &y,
            cluster_id: None,
            draws: HalfLifeDraws::Supplied {
                emat: &zero_draws[..q * nrep],
                b: nrep,
            },
            q,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap_err(),
    ] {
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert!(err.message().contains("positive column norms"));
    }

    let emat: Vec<f64> = (0..2 * q * nrep)
        .map(|k| (((k * 37 + 11) % 89) as f64 - 44.0) / 20.0)
        .collect();
    let out_orig_i0 = run_spur_i0(&SpurRequest {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let out_orig_i1 = run_spur_i1(&SpurRequest {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert!(out_orig_i0.best_tuning_power.is_some());
    assert!(out_orig_i1.best_tuning_power.is_some());

    // Reverse row order and verify fixed-draw diagnostics remain identical.
    let coords_rev: Vec<f64> = coords.iter().copied().rev().collect();
    let y_rev: Vec<f64> = y.iter().copied().rev().collect();
    let out_rev_i0 = run_spur_i0(&SpurRequest {
        coords: &coords_rev,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y_rev,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let out_rev_i1 = run_spur_i1(&SpurRequest {
        coords: &coords_rev,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y_rev,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined { emat: &emat, nrep },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((out_orig_i0.lr[0] - out_rev_i0.lr[0]).abs() < 1e-11);
    assert_eq!(out_orig_i0.pvalue, out_rev_i0.pvalue);
    assert!((out_orig_i0.ha_param - out_rev_i0.ha_param).abs() < 1e-11);
    assert!((out_orig_i1.lr[0] - out_rev_i1.lr[0]).abs() < 1e-11);
    assert_eq!(out_orig_i1.pvalue, out_rev_i1.pvalue);
    assert!((out_orig_i1.ha_param - out_rev_i1.ha_param).abs() < 1e-11);
}

#[test]
fn halflife_060_uniform_log_grid_and_bisection_work() {
    let (_, _, coords) = load_bench_200_spur();
    let geom = UnitDiameterGeometry::for_spur(&coords, 200, 2, Metric::Euclidean).unwrap();
    let (t_grid, h_grid) = half_life_search_grid_060(geom.d_min_norm).unwrap();
    assert!(!h_grid.is_empty() && h_grid.len() <= 667);
    assert_eq!(t_grid.len(), h_grid.len());
    assert!(h_grid.windows(2).all(|w| w[0] < w[1]));
    assert_eq!(h_grid[0], 0.0);
    assert!(h_grid[1] >= geom.d_min_norm / 32.0 * (1.0 - 1e-12));
    assert_eq!(h_grid.last(), Some(&f64::INFINITY));
}

#[test]
fn spur_explicit_draws_are_scale_invariant_across_extreme_magnitudes() {
    let n = 24usize;
    let coords: Vec<f64> = (0..n)
        .flat_map(|i| {
            let f = i as f64;
            [(f * 0.37).sin() + 0.1 * f, (f * 0.73).cos()]
        })
        .collect();
    let x_in: Vec<f64> = (0..n)
        .flat_map(|i| [1.0, (i as f64 * 0.29).sin()])
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 0.5 + 1.2 * x_in[2 * i + 1] + 0.3 * (i as f64 * 0.41).cos())
        .collect();
    let q = 4usize;
    let nrep = 100usize;
    let base_emat = make_deterministic_emat(2 * q, nrep);

    let ref_i0 = run_spur_i0(&SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &base_emat,
            nrep,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let ref_i1 = run_spur_i1(&SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &base_emat,
            nrep,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let ref_i0r = run_spur_i0_resid(&SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x_in),
        k_x: 2,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &base_emat,
            nrep,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let ref_i1r = run_spur_i1_resid(&SpurRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x_in),
        k_x: 2,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &base_emat,
            nrep,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let ref_pipe = run_spur_pipeline(&SpurPipelineRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        x_in: &x_in,
        k_x: 2,
        draws: SpurDraws::SuppliedCombined {
            emat: &base_emat,
            nrep,
        },
        q,
        transform_vars: &y,
        n_transform_vars: 1,
        nthreads: Some(1),
    })
    .unwrap();
    let ref_hl = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: HalfLifeDraws::Supplied {
            emat: &base_emat[..q * nrep],
            b: nrep,
        },
        q,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();

    for scale in [1e170_f64, 1e-170_f64, 1e-300_f64] {
        let scaled: Vec<f64> = base_emat.iter().map(|&v| v * scale).collect();
        let i0 = run_spur_i0(&SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: None,
            k_x: 0,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &scaled,
                nrep,
            },
            q,
            nthreads: Some(1),
        })
        .unwrap();
        let i1 = run_spur_i1(&SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: None,
            k_x: 0,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &scaled,
                nrep,
            },
            q,
            nthreads: Some(1),
        })
        .unwrap();
        let i0r = run_spur_i0_resid(&SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: Some(&x_in),
            k_x: 2,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &scaled,
                nrep,
            },
            q,
            nthreads: Some(1),
        })
        .unwrap();
        let i1r = run_spur_i1_resid(&SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: Some(&x_in),
            k_x: 2,
            cluster_id: None,
            draws: SpurDraws::SuppliedCombined {
                emat: &scaled,
                nrep,
            },
            q,
            nthreads: Some(1),
        })
        .unwrap();
        let pipe = run_spur_pipeline(&SpurPipelineRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            x_in: &x_in,
            k_x: 2,
            draws: SpurDraws::SuppliedCombined {
                emat: &scaled,
                nrep,
            },
            q,
            transform_vars: &y,
            n_transform_vars: 1,
            nthreads: Some(1),
        })
        .unwrap();
        let hl = run_spur_halflife(&SpurHalfLifeRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            cluster_id: None,
            draws: HalfLifeDraws::Supplied {
                emat: &scaled[..q * nrep],
                b: nrep,
            },
            q,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap();

        for (a, b) in [(&ref_i0, &i0), (&ref_i0r, &i0r), (&ref_pipe.i0, &pipe.i0)] {
            assert_eq!(a.pvalue, b.pvalue, "i0 pvalue changed at scale {scale}");
            assert!((a.ha_param - b.ha_param).abs() <= 1e-12 * a.ha_param.abs().max(1.0));
            assert!(b.cvalue.iter().all(|v| v.is_finite()));
            for (cv_a, cv_b) in a.cvalue.iter().zip(&b.cvalue) {
                assert!((cv_a - cv_b).abs() <= 1e-12 * cv_a.abs().max(1.0));
            }
        }
        for (a, b) in [(&ref_i1, &i1), (&ref_i1r, &i1r), (&ref_pipe.i1, &pipe.i1)] {
            assert_eq!(a.pvalue, b.pvalue, "i1 pvalue changed at scale {scale}");
            assert!((a.ha_param - b.ha_param).abs() <= 1e-12 * a.ha_param.abs().max(1.0));
            assert!(b.cvalue.iter().all(|v| v.is_finite()));
            for (cv_a, cv_b) in a.cvalue.iter().zip(&b.cvalue) {
                assert!((cv_a - cv_b).abs() <= 1e-12 * cv_a.abs().max(1.0));
            }
        }
        let comps_ref = ref_hl.component_bounds(true);
        let comps_cur = hl.component_bounds(true);
        assert_eq!(comps_ref.len(), comps_cur.len());
        for (c_a, c_b) in comps_ref.iter().zip(&comps_cur) {
            assert!((c_a[0] - c_b[0]).abs() <= 1e-12);
            if c_a[1].is_infinite() {
                assert!(c_b[1].is_infinite());
            } else {
                assert!((c_a[1] - c_b[1]).abs() <= 1e-12 * c_a[1].abs().max(1.0));
            }
        }
    }
}

#[test]
fn i0_resid_covers_small_correlation_tail_below_1e4_and_adaptive_halflife_refines_tails() {
    // 1. Multi-scale cluster with spacing ~1e-5 so active decay transition sits at rho < 1e-4.
    let m = 4usize;
    let n = 40usize;
    let mut coords = vec![0.0, 2.0e-6, 7.0e-6, 1.0e-5];
    for j in 1..=(n - m) {
        coords.push(j as f64);
    }
    let k_x = n - 2; // 2 residual directions: span constants + orthogonal to last (n-m) sites
    let mut x_in = vec![0.0_f64; n * k_x];
    // Columns 0..2 span [1,1,1,1] and [0,1,2,3] on the 4-site cluster; columns 2..38 are I_36 on m..n.
    for i in 0..m {
        x_in[i * k_x] = 1.0;
        x_in[i * k_x + 1] = i as f64;
    }
    for j in m..n {
        x_in[j * k_x + (j - m) + 2] = 1.0;
    }
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.63).sin()).collect();
    let emat = make_deterministic_emat(4, 100);
    let out = run_spur_i0_resid(&SpurRequest {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x_in),
        k_x,
        cluster_id: None,
        draws: SpurDraws::SuppliedCombined {
            emat: &emat,
            nrep: 100,
        },
        q: 2,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((out.rho_grid[0] - 0.03).abs() < 1e-9);
    assert!(out.rho_grid.windows(2).all(|w| w[0] >= w[1]));
    assert!(
        out.rho_grid.iter().any(|&r| r > 0.0 && r < 1e-4),
        "rho_grid must probe (0, 1e-4), got {:?}",
        &out.rho_grid[..out.rho_grid.len().min(10)]
    );
    assert_eq!(out.rho_grid.last(), Some(&0.0));
}

#[test]
fn v06_joint_rotation_invariance_37_deg_under_tied_eigenspace() {
    let angle = 37.0_f64.to_radians();
    let (sa, ca) = angle.sin_cos();
    let pts = [
        (-1.0, -1.0),
        (1.0, -1.0),
        (1.0, 1.0),
        (-1.0, 1.0),
        (-2.5, 0.0),
        (2.5, 0.0),
        (0.0, -2.5),
        (0.0, 2.5),
    ];
    let n = pts.len();
    let mut coords_a = Vec::with_capacity(n * 2);
    let mut coords_b = Vec::with_capacity(n * 2);
    for &(px, py) in &pts {
        coords_a.extend_from_slice(&[px, py]);
        coords_b.extend_from_slice(&[ca * px - sa * py, sa * px + ca * py]);
    }
    let y = [1.0, -0.5, 0.8, -0.3, 1.7, -1.4, 0.6, -0.9];
    // q = 3 includes the tied 2D rotational irrep PLUS the radial mode 3 so H_B and H* are NOT proportional,
    // exercising genuine non-trivial 2D orthogonal rotation O = R_A^T R_B across tuning, I(1), I(0), and half-life!
    let q = 3usize;

    let ga = UnitDiameterGeometry::for_spur(&coords_a, n, 2, Metric::Euclidean).unwrap();
    let gb = UnitDiameterGeometry::for_spur(&coords_b, n, 2, Metric::Euclidean).unwrap();
    let (ra, _) = select_leading_basis(&ga.sigma_lbm_dm().unwrap(), &ga, q).unwrap();
    let (rb, _) = select_leading_basis(&gb.sigma_lbm_dm().unwrap(), &gb, q).unwrap();
    let mut o_mat = vec![0.0_f64; q * q];
    linalg::multiply(&ra, &rb, &mut o_mat, q, n, q, true);
    let mut o_tr = vec![0.0_f64; q * q];
    let mut oto = vec![0.0_f64; q * q];
    linalg::multiply(&o_mat, &o_mat, &mut oto, q, q, q, true);
    let mut max_off = 0.0_f64;
    for r in 0..q {
        for c in 0..q {
            let err = (oto[r * q + c] - if r == c { 1.0 } else { 0.0 }).abs();
            assert!(err < 1e-12, "O is not orthogonal at ({r},{c}): err={err}");
            if r != c {
                max_off = max_off.max(o_mat[r * q + c].abs());
            }
            o_tr[c * q + r] = o_mat[r * q + c];
        }
    }
    assert!(
        max_off > 0.1,
        "rotation O must be non-trivial, max_off={max_off}"
    );

    let b_inf = 99usize;
    let b_tune = 39usize;
    let e_inf_a =
        crate::rng::draw_standard_normal_matrix(q, b_inf, 123, crate::RngStream::SpurInference)
            .unwrap();
    let e_tune_a =
        crate::rng::draw_standard_normal_matrix(q, b_tune, 123, crate::RngStream::SpurTuning)
            .unwrap();
    let mut e_inf_b = vec![0.0_f64; q * b_inf];
    let mut e_tune_b = vec![0.0_f64; q * b_tune];
    linalg::multiply(&o_tr, &e_inf_a, &mut e_inf_b, q, q, b_inf, false);
    linalg::multiply(&o_tr, &e_tune_a, &mut e_tune_b, q, q, b_tune, false);

    let i1_a = run_spur_i1(&SpurRequest {
        coords: &coords_a,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf_a,
            b_inf,
            emat_tune: &e_tune_a,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let i1_b = run_spur_i1(&SpurRequest {
        coords: &coords_b,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf_b,
            b_inf,
            emat_tune: &e_tune_b,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((i1_a.lr[0] - i1_b.lr[0]).abs() < 1e-11);
    assert_eq!(i1_a.exceedance_count, i1_b.exceedance_count);
    assert!((i1_a.alternative_strength - i1_b.alternative_strength).abs() < 1e-11);

    let i0_a = run_spur_i0(&SpurRequest {
        coords: &coords_a,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf_a,
            b_inf,
            emat_tune: &e_tune_a,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let i0_b = run_spur_i0(&SpurRequest {
        coords: &coords_b,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf_b,
            b_inf,
            emat_tune: &e_tune_b,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(
        i0_a.calibration_status,
        crate::CalibrationStatus::FiniteGrid
    );
    assert!((i0_a.lr[0] - i0_b.lr[0]).abs() < 1e-11);
    assert_eq!(i0_a.max_exceedance_count, i0_b.max_exceedance_count);
    assert!((i0_a.alternative_strength - i0_b.alternative_strength).abs() < 1e-11);

    let hl_a = crate::run_spur_halflife(&crate::SpurHalfLifeRequest {
        coords: &coords_a,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: crate::HalfLifeDraws::Supplied {
            emat: &e_inf_a,
            b: b_inf,
        },
        q,
        level: 0.90,
        nthreads: Some(1),
    })
    .unwrap();
    let hl_b = crate::run_spur_halflife(&crate::SpurHalfLifeRequest {
        coords: &coords_b,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: crate::HalfLifeDraws::Supplied {
            emat: &e_inf_b,
            b: b_inf,
        },
        q,
        level: 0.90,
        nthreads: Some(1),
    })
    .unwrap();
    let comps_a = hl_a.component_bounds(true);
    let comps_b = hl_b.component_bounds(true);
    assert_eq!(comps_a.len(), comps_b.len());
    for (ca, cb) in comps_a.iter().zip(&comps_b) {
        assert!((ca[0] - cb[0]).abs() <= 1e-11 * ca[0].max(1.0));
        if ca[1].is_infinite() {
            assert!(cb[1].is_infinite());
        } else {
            assert!((ca[1] - cb[1]).abs() <= 1e-11 * ca[1].max(1.0));
        }
    }
}

#[test]
fn halflife_physical_overflow_and_initial_grid_cache() {
    // 1. Finite normalized upper bound overflowing in physical units sets extreme + advisory flags.
    let n = 48usize;
    let coords: Vec<f64> = (0..n)
        .map(|i| ((i as f64) / ((n - 1) as f64) * 2.0 - 1.0) * 0.85e308)
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| ((i as f64) / ((n - 1) as f64) * 12.0).sin())
        .collect();
    let out = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: HalfLifeDraws::Seeded { seed: 42, b: 4999 },
        q: 8,
        level: 0.85,
        nthreads: Some(1),
    })
    .unwrap();
    let hi_norm = out.component_bounds(true).last().unwrap()[1];
    let hi_phys = out.component_bounds(false).last().unwrap()[1];
    assert!(hi_norm.is_finite() && hi_phys.is_infinite() && !out.exact_inf.accepted);
    assert!(!out.resolved_inf(true).0.bound_is_extreme);
    let (ep_inf, adv_phys) = out.resolved_inf(false);
    assert!(ep_inf.bound_is_extreme && adv_phys.contains(AdvisoryFlags::ENDPOINT_RESOLUTION_LIMIT));

    // 2. Full initial-grid uninformative check can discard the screened factors.
    let eq = [0.0, 0.0, 1.0, 0.0, 0.5, 0.75_f64.sqrt()];
    let mut eq_prep = PreparedHalfLife::prepare(
        &eq,
        3,
        2,
        Metric::Euclidean,
        &[0.0, 1.0, -0.5],
        HalfLifeDraws::Seeded { seed: 5, b: 99 },
        2,
    )
    .unwrap();
    assert_eq!(eq_prep.cached_factor_count(), 0);
    let eq_out = eq_prep.search(0.95).unwrap();
    assert_eq!(
        eq_out.status,
        crate::contract::HalfLifeStatus::UninformativeWithinProfile
    );
    assert_eq!(eq_out.component_bounds(false), vec![[0.0, f64::INFINITY]]);

    // 3. Large-n (n >= 256) pipeline shares full eigensolve and matches standalone LBM under basis rotation.
    let (n_big, q_big, b_inf, b_tune) = (260usize, 3usize, 60usize, 39usize);
    let coords_big: Vec<f64> = (0..n_big)
        .flat_map(|i| {
            let t = i as f64 / n_big as f64;
            [t, (t * 4.0).sin() * 0.4]
        })
        .collect();
    let y_big: Vec<f64> = (0..n_big).map(|i| (i as f64 * 0.21).sin()).collect();
    let x_big: Vec<f64> = (0..n_big)
        .flat_map(|i| [1.0, i as f64 / n_big as f64])
        .collect();
    let e_inf =
        crate::rng::draw_standard_normal_matrix(q_big, b_inf, 77, crate::RngStream::SpurInference)
            .unwrap();
    let e_tune =
        crate::rng::draw_standard_normal_matrix(q_big, b_tune, 77, crate::RngStream::SpurTuning)
            .unwrap();
    let geom_big =
        UnitDiameterGeometry::for_spur(&coords_big, n_big, 2, Metric::Euclidean).unwrap();
    let decomp =
        crate::basis::dense_eigen(&mut geom_big.sigma_lbm_dm().unwrap(), n_big, n_big).unwrap();
    let (r_pipe, _) =
        select_leading_subspace(&decomp.values, &decomp.vectors, None, &geom_big, q_big).unwrap();
    let (r_ind, _) =
        select_leading_basis(&geom_big.sigma_lbm_dm().unwrap(), &geom_big, q_big).unwrap();
    let (mut o_mat, mut e_inf_ind, mut e_tune_ind) = (
        vec![0.0; q_big * q_big],
        vec![0.0; q_big * b_inf],
        vec![0.0; q_big * b_tune],
    );
    linalg::multiply(&r_pipe, &r_ind, &mut o_mat, q_big, n_big, q_big, true);
    linalg::multiply(&o_mat, &e_inf, &mut e_inf_ind, q_big, q_big, b_inf, true);
    linalg::multiply(&o_mat, &e_tune, &mut e_tune_ind, q_big, q_big, b_tune, true);
    let pipe = run_spur_pipeline(&SpurPipelineRequest {
        coords: &coords_big,
        n: n_big,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_big,
        x_in: &x_big,
        k_x: 2,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf,
            b_inf,
            emat_tune: &e_tune,
            b_tune,
        },
        q: q_big,
        transform_vars: &y_big,
        n_transform_vars: 1,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(pipe.i0.basis_metadata.total_positive_rank, Some(n_big - 1));
    assert_eq!(pipe.i1.basis_metadata.positive_rank_lower_bound, n_big - 1);
    let i0_ind = run_spur_i0(&SpurRequest {
        coords: &coords_big,
        n: n_big,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_big,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: None,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf_ind,
            b_inf,
            emat_tune: &e_tune_ind,
            b_tune,
        },
        q: q_big,
        nthreads: Some(1),
    })
    .unwrap();
    assert!(
        (pipe.i0.lr[0] - i0_ind.lr[0]).abs() < 1e-11
            && pipe.i0.max_exceedance_count == i0_ind.max_exceedance_count
    );
    assert!(
        (pipe.i0.pvalue[0] - i0_ind.pvalue[0]).abs() < 1e-12
            && (pipe.i0.ha_param - i0_ind.ha_param).abs() < 1e-11
    );
}

mod v08;

#[test]
fn prepared_halflife_counts_unique_evaluations() {
    let coords: Vec<f64> = (0..16).map(|i| i as f64 / 15.0).collect();
    let y: Vec<f64> = (0..16).map(|i| (i as f64 * 0.4).sin()).collect();
    let draws = HalfLifeDraws::Seeded { seed: 42, b: 39 };
    let mut prep =
        PreparedHalfLife::prepare(&coords, 16, 1, Metric::Euclidean, &y, draws, 4).unwrap();
    let _ = (
        prep.evaluate_point(0.0, 0.95).unwrap(),
        prep.evaluate_point(0.0, 0.95).unwrap(),
        prep.evaluate_point(f64::INFINITY, 0.95).unwrap(),
    );
    assert_eq!(prep.evaluations_performed(), 2);
    let hl = prep.search(0.95).unwrap();
    assert_eq!(prep.evaluations_performed(), hl.trace.len());
}

#[test]
fn seeded_diagnostics_use_the_design_only_for_residual_tests() {
    let n = 24;
    for seed in [13, 57, 103] {
        let coords = draw_standard_normal_matrix(n, 2, seed, RngStream::SpurInference).unwrap();
        let y = draw_standard_normal_matrix(n, 1, seed, RngStream::SpurTuning).unwrap();
        let x: Vec<_> = coords
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|row| [1.0, row[0]])
            .collect();
        let req = SpurRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: Some(&x),
            k_x: 2,
            cluster_id: None,
            draws: SpurDraws::Seeded {
                seed,
                b_inf: 101,
                b_tune: 99,
            },
            q: 4,
            nthreads: Some(1),
        };
        let pipeline = run_spur_pipeline(&SpurPipelineRequest {
            coords: &coords,
            n,
            d: 2,
            metric: req.metric,
            y: &y,
            x_in: &x,
            k_x: 2,
            draws: req.draws,
            q: req.q,
            transform_vars: &x,
            n_transform_vars: 2,
            nthreads: Some(2),
        })
        .unwrap();
        let level_req = SpurRequest {
            x_in: None,
            k_x: 0,
            ..req
        };
        let i0 = run_spur_i0(&req).unwrap();
        let i1 = run_spur_i1(&req).unwrap();
        let i0resid = run_spur_i0_resid(&req).unwrap();
        let i1resid = run_spur_i1_resid(&req).unwrap();
        let level_i0 = run_spur_i0(&level_req).unwrap();
        let level_i1 = run_spur_i1(&level_req).unwrap();
        assert_eq!(i0.lr, level_i0.lr);
        assert_eq!(i0.mesh_exceedances, level_i0.mesh_exceedances);
        assert_eq!(i1.lr, level_i1.lr);
        assert_eq!(i1.exceedance_count, level_i1.exceedance_count);
        assert_eq!(pipeline.i0resid.lr, i0resid.lr);
        assert_eq!(pipeline.i0resid.mesh_exceedances, i0resid.mesh_exceedances);
        assert_eq!(pipeline.i1resid.lr, i1resid.lr);
        assert_eq!(pipeline.i1resid.exceedance_count, i1resid.exceedance_count);
    }
}

#[test]
fn tiled_residual_and_levels_lbm_match_dense() {
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    let n = 300usize;
    let q = 12usize;
    let mut rng = ChaCha20Rng::seed_from_u64(9001);
    let coords: Vec<f64> = (0..n * 2).map(|_| rng.gen_range(-3.0..3.0)).collect();
    let x_in: Vec<f64> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|c| [1.0, c[0], c[1]])
        .collect();
    let geom = UnitDiameterGeometry::for_spur(&coords, n, 2, Metric::Euclidean).unwrap();
    let (qx, _, _) = orthonormal_design_basis(&x_in, n, 3).unwrap();

    // Dense residual basis
    let sig_res = geom.residual_sigma_bm(&qx, 3).unwrap();
    let (r_dense, _) = select_leading_basis(&sig_res, &geom, q).unwrap();
    let mr_dense = residual_project_matrix(&r_dense, &qx, n, 3, q);
    let mut sig_r = vec![0.0_f64; n * q];
    linalg::multiply(&sig_res, &r_dense, &mut sig_r, n, n, q, false);
    let mut om_dense = vec![0.0_f64; q * q];
    linalg::multiply(&r_dense, &sig_r, &mut om_dense, q, n, q, true);
    linalg::symmetrize(&mut om_dense, q, |a, b| 0.5 * (a + b));

    // Tiled residual basis
    let mut proj_scratch = (Vec::new(), Vec::new());
    let eigen = basis::projected_kernel_eigenpairs(&geom, Kernel::Brownian, q, n, |block, cols| {
        residual_project_twice_in_place(block, &qx, n, 3, cols, &mut proj_scratch)
    })
    .unwrap();
    let (r_tiled, _) =
        select_leading_subspace(&eigen.values, &eigen.vectors, eigen.next_value, &geom, q).unwrap();
    let mr_tiled = residual_project_matrix(&r_tiled, &qx, n, 3, q);
    let mut om_tiled = geom
        .projected_kernels(&[Kernel::Brownian], &mr_tiled, q)
        .unwrap();
    linalg::symmetrize(&mut om_tiled, q, |a, b| 0.5 * (a + b));

    // Verify residualized subspaces agree up to orthogonal basis rotation `O = mr_dense^T mr_tiled`.
    let mut o_mat = vec![0.0_f64; q * q];
    linalg::multiply(&mr_dense, &mr_tiled, &mut o_mat, q, n, q, true);
    let mut gram = vec![0.0_f64; q * q];
    linalg::multiply(&o_mat, &o_mat, &mut gram, q, q, q, true);
    for i in 0..q {
        for j in 0..q {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (gram[i * q + j] - expected).abs() < 1e-10,
                "residual subspace orthogonality diff at ({i},{j}): {}",
                gram[i * q + j] - expected
            );
        }
    }

    // Verify O^T om_dense O matches om_tiled.
    let mut om_o = vec![0.0_f64; q * q];
    let mut ot_om_o = vec![0.0_f64; q * q];
    linalg::multiply(&om_dense, &o_mat, &mut om_o, q, q, q, false);
    linalg::multiply(&o_mat, &om_o, &mut ot_om_o, q, q, q, true);
    let max_om_diff = ot_om_o
        .iter()
        .zip(&om_tiled)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_om_diff < 1e-10, "residual Omega diff={max_om_diff}");

    // Verify levels projected_kernel_eigenpairs also matches dense sigma_lbm_dm.
    let (r_lvl_dense, _) = select_leading_basis(&geom.sigma_lbm_dm().unwrap(), &geom, q).unwrap();
    let lvl_eigen =
        basis::projected_kernel_eigenpairs(&geom, Kernel::Brownian, q, n, |block, k| {
            center_columns(block, n, k);
            Ok(())
        })
        .unwrap();
    let (r_lvl_tiled, _) = select_leading_subspace(
        &lvl_eigen.values,
        &lvl_eigen.vectors,
        lvl_eigen.next_value,
        &geom,
        q,
    )
    .unwrap();
    linalg::multiply(&r_lvl_dense, &r_lvl_tiled, &mut o_mat, q, n, q, true);
    linalg::multiply(&o_mat, &o_mat, &mut gram, q, q, q, true);
    for i in 0..q {
        for j in 0..q {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!(
                (gram[i * q + j] - expected).abs() < 1e-10,
                "levels subspace diff at ({i},{j})"
            );
        }
    }

    // Exact residual_df boundary (n = 80, k_x = 76 -> residual_df = 4, q = 4).
    let n_res = 80usize;
    let k_x = 76usize;
    let q_res = 4usize;
    let coords_res: Vec<f64> = (0..n_res * 2).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let geom_res =
        UnitDiameterGeometry::for_spur(&coords_res, n_res, 2, Metric::Euclidean).unwrap();
    let mut x_res = vec![0.0_f64; n_res * k_x];
    for r in 0..n_res {
        x_res[r * k_x] = 1.0;
        for c in 1..k_x {
            x_res[r * k_x + c] = if r + 1 == c {
                1.0
            } else {
                rng.gen_range(-0.1..0.1)
            };
        }
    }
    let (qx_res, _, _) = orthonormal_design_basis(&x_res, n_res, k_x).unwrap();
    let mut scratch = (Vec::new(), Vec::new());
    let eigen_res = basis::projected_kernel_eigenpairs(
        &geom_res,
        Kernel::Brownian,
        q_res,
        n_res,
        |blk, cols| residual_project_twice_in_place(blk, &qx_res, n_res, k_x, cols, &mut scratch),
    )
    .unwrap();
    assert_eq!(eigen_res.values.len(), q_res);
    assert_eq!(eigen_res.next_value, Some(0.0));
}

#[test]
fn clustered_spur_identities_colocation_duplication_rank_and_tiled_parity() {
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(314_159);
    let m = 24usize;
    let coords: Vec<f64> = (0..m * 2).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let y: Vec<f64> = (0..m)
        .map(|i| coords[2 * i] + rng.gen_range(-0.5..0.5))
        .collect();
    let x: Vec<f64> = (0..m)
        .flat_map(|i| [1.0, coords[2 * i + 1] + rng.gen_range(-0.4..0.4)])
        .collect();
    let q = 4usize;
    let draws = SpurDraws::Seeded {
        seed: 19,
        b_inf: 120,
        b_tune: 40,
    };
    let hl_draws = HalfLifeDraws::Seeded { seed: 19, b: 120 };

    // 1. Singleton clusters (1 obs per site) match unclustered identically across all procedures.
    let singletons: Vec<usize> = (0..m).collect();
    let req_u = SpurRequest {
        coords: &coords,
        n: m,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: Some(&x),
        k_x: 2,
        cluster_id: None,
        draws,
        q,
        nthreads: Some(1),
    };
    let req_c = SpurRequest {
        cluster_id: Some(&singletons),
        ..req_u
    };
    for (a, b) in [
        (
            run_spur_i0(&req_u).unwrap().lr[0],
            run_spur_i0(&req_c).unwrap().lr[0],
        ),
        (
            run_spur_i1(&req_u).unwrap().lr[0],
            run_spur_i1(&req_c).unwrap().lr[0],
        ),
        (
            run_spur_i0_resid(&req_u).unwrap().lr[0],
            run_spur_i0_resid(&req_c).unwrap().lr[0],
        ),
        (
            run_spur_i1_resid(&req_u).unwrap().lr[0],
            run_spur_i1_resid(&req_c).unwrap().lr[0],
        ),
    ] {
        assert!((a - b).abs() < 1e-11, "singleton mismatch: {a} vs {b}");
    }
    let hl_u = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n: m,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: None,
        draws: hl_draws,
        q,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    let hl_c = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n: m,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        cluster_id: Some(&singletons),
        draws: hl_draws,
        q,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(hl_u.trace, hl_c.trace);

    // 2. Uniform 4x duplication (96 obs across 24 sites -> obs coloc = 3/95 > 0.03 while site coloc == 0).
    let k_rep = 4usize;
    let n_dup = m * k_rep;
    let mut dup_ids = Vec::with_capacity(n_dup);
    let mut dup_coords = Vec::with_capacity(n_dup * 2);
    let mut dup_y = Vec::with_capacity(n_dup);
    let mut dup_x = Vec::with_capacity(n_dup * 2);
    for g in 0..m {
        for _ in 0..k_rep {
            dup_ids.push(g);
            dup_coords.extend_from_slice(&coords[g * 2..(g + 1) * 2]);
            dup_y.push(y[g]);
            dup_x.extend_from_slice(&x[g * 2..(g + 1) * 2]);
        }
    }
    // Unclustered I(0) on duplicated obs exceeds 0.03 colocation floor and fails.
    let err_uncl = run_spur_i0_resid(&SpurRequest {
        coords: &dup_coords,
        n: n_dup,
        d: 2,
        metric: Metric::Euclidean,
        y: &dup_y,
        n_y: 1,
        x_in: Some(&dup_x),
        k_x: 2,
        cluster_id: None,
        draws,
        q,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_uncl.kind(), ErrorKind::CalibrationFailed);

    // Clustered I(0), I(1), I(0)resid, I(1)resid, and half-life are exactly invariant to uniform duplication.
    let req_dup = SpurRequest {
        coords: &coords,
        n: n_dup,
        d: 2,
        metric: Metric::Euclidean,
        y: &dup_y,
        n_y: 1,
        x_in: Some(&dup_x),
        k_x: 2,
        cluster_id: Some(&dup_ids),
        draws,
        q,
        nthreads: Some(1),
    };
    let i0_dup = run_spur_i0(&req_dup).unwrap();
    let i1_dup = run_spur_i1(&req_dup).unwrap();
    let i0r_dup = run_spur_i0_resid(&req_dup).unwrap();
    let i1r_dup = run_spur_i1_resid(&req_dup).unwrap();
    let i0_ref = run_spur_i0(&req_u).unwrap();
    let i1_ref = run_spur_i1(&req_u).unwrap();
    let i0r_ref = run_spur_i0_resid(&req_u).unwrap();
    let i1r_ref = run_spur_i1_resid(&req_u).unwrap();
    assert_eq!(i0r_dup.mesh_summary.colocation_fraction, 0.0);
    assert!((i0_dup.lr[0] - i0_ref.lr[0]).abs() < 1e-11);
    assert!((i1_dup.lr[0] - i1_ref.lr[0]).abs() < 1e-11);
    assert!((i0r_dup.lr[0] - i0r_ref.lr[0]).abs() < 1e-11);
    assert!((i1r_dup.lr[0] - i1r_ref.lr[0]).abs() < 1e-11);
    assert!((i1r_dup.c_ref_norm - i1r_ref.c_ref_norm).abs() < 1e-11);
    assert_eq!(i0r_dup.pvalue, i0r_ref.pvalue);
    assert_eq!(i0r_dup.reject_05, i0r_ref.reject_05);
    assert_eq!(i1r_dup.pvalue, i1r_ref.pvalue);
    assert_eq!(i1r_dup.reject_05, i1r_ref.reject_05);
    let hl_dup = run_spur_halflife(&SpurHalfLifeRequest {
        coords: &coords,
        n: n_dup,
        d: 2,
        metric: Metric::Euclidean,
        y: &dup_y,
        cluster_id: Some(&dup_ids),
        draws: hl_draws,
        q,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(hl_dup.trace, hl_u.trace);

    // 3. Low residual site rank (Pandey shape: 10 sites, 3 block FEs -> residual site rank 7 < q = 8).
    let m_low = 10usize;
    let n_low = 50usize;
    let low_coords = &coords[..m_low * 2];
    let low_ids: Vec<usize> = (0..n_low).map(|i| i % m_low).collect();
    let low_y: Vec<f64> = (0..n_low).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let mut low_x = Vec::with_capacity(n_low * 4);
    for (i, &g) in low_ids.iter().enumerate() {
        let block = if g < 3 {
            0
        } else if g < 6 {
            1
        } else {
            2
        };
        low_x.extend_from_slice(&[
            1.0,
            if block == 1 { 1.0 } else { 0.0 },
            if block == 2 { 1.0 } else { 0.0 },
            (i as f64) * 0.1,
        ]);
    }
    let err_rank = run_spur_i0_resid(&SpurRequest {
        coords: low_coords,
        n: n_low,
        d: 2,
        metric: Metric::Euclidean,
        y: &low_y,
        n_y: 1,
        x_in: Some(&low_x),
        k_x: 4,
        cluster_id: Some(&low_ids),
        draws,
        q: 8,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert!(err_rank.message().contains("insufficient positive rank"));

    // 4. Unbalanced cluster sizes + within-site varying X and y:
    //    (a) Dense SVD basis matches tiled Krylov basis AND unclustered obs-level M_X B_obs M_X.
    //    (b) Clustered i1resid c_ref_norm and LR match exact unclustered obs-level i1resid.
    //    (c) Overflow-safe site_mean_responses handles [-1e308, 1e308] + non-constant within-site y.
    //    (d) Exact site FEs (G = 0) return InvalidInput on both dense and Krylov paths.
    //    (e) Clustered halflife point-null supports h0 = 0 / Inf and rejects invalid cluster_id.
    let m_t = 48usize;
    let coords_t: Vec<f64> = (0..m_t * 2).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let mut ids_t = Vec::new();
    let mut counts_t = vec![0usize; m_t];
    for (g, slot) in counts_t.iter_mut().enumerate() {
        let cnt = 1 + (g % 5); // unbalanced cluster sizes 1..=5 -> n_t = 144
        *slot = cnt;
        for _ in 0..cnt {
            ids_t.push(g);
        }
    }
    let n_t = ids_t.len();
    let x_t: Vec<f64> = (0..n_t)
        .flat_map(|i| [1.0, rng.gen_range(-1.0..1.0), (i as f64) * 0.01])
        .collect();
    let y_t: Vec<f64> = (0..n_t).map(|_| rng.gen_range(-2.0..2.0)).collect();
    let obs_coords_t: Vec<f64> = ids_t
        .iter()
        .flat_map(|&g| coords_t[g * 2..(g + 1) * 2].iter().copied())
        .collect();
    let (qx_t, _) = prepare_resid_design(&x_t, n_t, 3, q).unwrap();
    let geom_t = UnitDiameterGeometry::for_spur(&coords_t, m_t, 2, Metric::Euclidean).unwrap();
    let obs_geom_t =
        UnitDiameterGeometry::for_spur(&obs_coords_t, n_t, 2, Metric::Euclidean).unwrap();
    let dense_basis =
        prepare_clustered_resid_basis(&geom_t, &qx_t, n_t, &ids_t, &counts_t, q).unwrap();
    let obs_basis = prepare_resid_basis(&obs_geom_t, &qx_t, q).unwrap();
    let mut scratch_t = (Vec::new(), Vec::new());
    let eigen_t = basis::clustered_projected_kernel_eigenpairs(
        &geom_t,
        n_t,
        &ids_t,
        Kernel::Brownian,
        q,
        |block, cols| residual_project_twice_in_place(block, &qx_t, n_t, 3, cols, &mut scratch_t),
    )
    .unwrap();
    let (r_tiled, _) = select_leading_subspace_with_dim(
        &eigen_t.values,
        &eigen_t.vectors,
        eigen_t.next_value,
        &geom_t,
        n_t,
        n_t,
        q,
    )
    .unwrap();
    for other_r in [&r_tiled, &obs_basis.basis_r] {
        let mut rot = vec![0.0_f64; q * q];
        linalg::multiply(&dense_basis.basis_r, other_r, &mut rot, q, n_t, q, true);
        let mut gram = vec![0.0_f64; q * q];
        linalg::multiply(&rot, &rot, &mut gram, q, q, q, true);
        for i in 0..q {
            for j in 0..q {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((gram[i * q + j] - target).abs() < 1e-9);
            }
        }
    }

    // Unbalanced clustered i1resid matches exact obs-level i1resid on c_ref_norm and LR.
    let draws_unbal = SpurDraws::Seeded {
        seed: 23,
        b_inf: 200,
        b_tune: 500,
    };
    let i1r_cl_unbal = run_spur_i1_resid(&SpurRequest {
        coords: &coords_t,
        n: n_t,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_t,
        n_y: 1,
        x_in: Some(&x_t),
        k_x: 3,
        cluster_id: Some(&ids_t),
        draws: draws_unbal,
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let i1r_obs_unbal = run_spur_i1_resid(&SpurRequest {
        coords: &obs_coords_t,
        n: n_t,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_t,
        n_y: 1,
        x_in: Some(&x_t),
        k_x: 3,
        cluster_id: None,
        draws: draws_unbal,
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((i1r_cl_unbal.c_ref_norm - i1r_obs_unbal.c_ref_norm).abs() < 1e-11);
    assert!((i1r_cl_unbal.lr[0] - i1r_obs_unbal.lr[0]).abs() < 1e-10);

    // Extreme finite response span [-1e308, 1e308] does not overflow centered_site_mean_responses.
    let mut y_extreme = vec![0.0_f64; n_t];
    for (i, &g) in ids_t.iter().enumerate() {
        y_extreme[i] = if g == 0 {
            if i % 2 == 0 {
                1.0e308
            } else {
                -1.0e308
            }
        } else {
            ((g as f64) - 24.0) * 1.0e306 + (i as f64) * 1.0e304
        };
    }
    let ext_means = site_mean_responses(&y_extreme, n_t, 1, m_t, &ids_t, &counts_t)
        .unwrap()
        .0;
    assert!(ext_means.iter().all(|v| v.is_finite()));
    let i0_ext = run_spur_i0(&SpurRequest {
        coords: &coords_t,
        n: n_t,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_extreme,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: Some(&ids_t),
        draws,
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert!(i0_ext.lr[0].is_finite());

    // Exact site FEs (G = 0) return InvalidInput on both dense and Krylov paths.
    let mut x_site_fe = vec![0.0_f64; n_t * m_t];
    for (i, &g) in ids_t.iter().enumerate() {
        x_site_fe[i * m_t + g] = 1.0;
    }
    let (qx_fe, _) = prepare_resid_design(&x_site_fe, n_t, m_t, q).unwrap();
    let err_fe_dense = prepare_clustered_resid_basis(&geom_t, &qx_fe, n_t, &ids_t, &counts_t, q)
        .err()
        .expect("site FE design should fail dense path");
    assert_eq!(err_fe_dense.kind(), ErrorKind::InvalidInput);
    let mut scratch_fe = (Vec::new(), Vec::new());
    let err_fe_krylov = basis::clustered_projected_kernel_eigenpairs(
        &geom_t,
        n_t,
        &ids_t,
        Kernel::Brownian,
        q,
        |block, cols| {
            residual_project_twice_in_place(block, &qx_fe, n_t, m_t, cols, &mut scratch_fe)
        },
    )
    .err()
    .expect("site FE design should fail Krylov path");
    assert_eq!(err_fe_krylov.kind(), ErrorKind::InvalidInput);

    // Clustered half-life point-null endpoints (0 and Inf) and invalid cluster_id errors.
    for h0 in [0.0, f64::INFINITY] {
        let pt_u = run_spur_halflife_point(&SpurHalfLifePointRequest {
            coords: &coords,
            n: m,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            cluster_id: None,
            draws: hl_draws,
            q,
            h0_norm: h0,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap();
        let pt_d = run_spur_halflife_point(&SpurHalfLifePointRequest {
            coords: &coords,
            n: n_dup,
            d: 2,
            metric: Metric::Euclidean,
            y: &dup_y,
            cluster_id: Some(&dup_ids),
            draws: hl_draws,
            q,
            h0_norm: h0,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap();
        assert_eq!(pt_u.pvalue, pt_d.pvalue);
        assert_eq!(pt_u.accepted, pt_d.accepted);
    }

    // 5. Invalid cluster_id cases fail cleanly for both SPUR diagnostics and half-life.
    let mut missing_site = singletons.clone();
    missing_site[0] = 1;
    assert_eq!(
        run_spur_i0(&SpurRequest {
            cluster_id: Some(&missing_site),
            ..req_u
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        run_spur_halflife(&SpurHalfLifeRequest {
            coords: &coords,
            n: m,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            cluster_id: Some(&missing_site),
            draws: hl_draws,
            q,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    let mut oob_site = singletons;
    oob_site[0] = m;
    assert_eq!(
        run_spur_i0(&SpurRequest {
            cluster_id: Some(&oob_site),
            ..req_u
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        run_spur_halflife(&SpurHalfLifeRequest {
            coords: &coords,
            n: m,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            cluster_id: Some(&oob_site),
            draws: hl_draws,
            q,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn site_mean_responses_preserves_duplicates_shifts_and_rejects_averaging_noise() {
    // Within-site order independence, realistic cancellation, and overflow-safe sums.
    let ids = [0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2];
    let counts = [4, 5, 3];
    let y_a = [
        1e8, -1e8, 1.0, 0.0, 3e8, -2e8, -1e8, 1.0, 0.0, 1e308, -1e308, 3e306,
    ];
    let y_b = [
        0.0, -1e8, 1.0, 1e8, 1.0, -2e8, 3e8, 0.0, -1e8, -1e308, 3e306, 1e308,
    ];
    let (m_a, _) = site_mean_responses(&y_a, y_a.len(), 1, 3, &ids, &counts).unwrap();
    let (m_b, _) = site_mean_responses(&y_b, y_b.len(), 1, 3, &ids, &counts).unwrap();
    assert_eq!(m_a, m_b);
    assert!((m_a[0] - 0.25).abs() < 1e-12);
    assert!((m_a[1] - 0.2).abs() < 1e-12);
    assert!((m_a[2] - 1e306).abs() <= 1e294);

    // Common large offset (1e12) preserves exact representable site-mean variation identically.
    let s12: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let ids2: Vec<usize> = (0..12).flat_map(|g| [g, g]).collect();
    let counts2 = [2usize; 12];
    let y_base: Vec<f64> = (0..12)
        .flat_map(|g| {
            let m = (g as f64) / 16.0;
            [m - 0.25, m + 0.25]
        })
        .collect();
    let y_off: Vec<f64> = y_base.iter().map(|&v| v + 1e12).collect();
    let (m_base, _) = site_mean_responses(&y_base, y_base.len(), 1, 12, &ids2, &counts2).unwrap();
    let (m_off, _) = site_mean_responses(&y_off, y_off.len(), 1, 12, &ids2, &counts2).unwrap();
    assert_eq!(m_base, m_off);

    // S2: Asymmetric within-site offsets around exact affine site means must reject as degenerate
    // orthogonal to [1, g] (propagating averaging uncertainty into residualization).
    let mut y_aff = Vec::with_capacity(60);
    let mut ids_aff = Vec::with_capacity(60);
    let mut x_aff = Vec::with_capacity(120);
    for g in 0..12usize {
        let m = 1.625 + (2.0_f64.powi(-20) + 2.0_f64.powi(-52)) * (g as f64);
        for &d in &[-1.25, 0.3125, 0.3125, 0.3125, 0.3125] {
            y_aff.push(m + d);
            ids_aff.push(g);
            x_aff.extend_from_slice(&[1.0, g as f64]);
        }
    }
    let err_aff = run_spur_i1_resid(&SpurRequest {
        coords: &s12,
        n: y_aff.len(),
        d: 1,
        metric: Metric::Euclidean,
        y: &y_aff,
        n_y: 1,
        x_in: Some(&x_aff),
        k_x: 2,
        cluster_id: Some(&ids_aff),
        draws: SpurDraws::Seeded {
            seed: 19,
            b_inf: 199,
            b_tune: 60,
        },
        q: 2,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_aff.kind(), ErrorKind::DegenerateVariance);

    // S6: Exact constant-within-site uniform duplication preserves near-linear response bit-for-bit.
    let g8: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let noise8 = [-1.0, 2.0, -1.0, -3.0, 3.0, -1.0, 0.0, -1.0];
    let y8: Vec<f64> = (0..8)
        .map(|i| 1.5 + 0.01 * (i as f64) + 4e-14 * noise8[i])
        .collect();
    let x8: Vec<f64> = (0..8).flat_map(|i| [1.0, i as f64]).collect();
    let ids8_dup: Vec<usize> = (0..8).flat_map(|g| [g, g]).collect();
    let y8_dup: Vec<f64> = ids8_dup.iter().map(|&g| y8[g]).collect();
    let x8_dup: Vec<f64> = ids8_dup.iter().flat_map(|&g| [1.0, g as f64]).collect();
    let draws8 = SpurDraws::Seeded {
        seed: 19,
        b_inf: 199,
        b_tune: 60,
    };
    let s6_site = run_spur_i1_resid(&SpurRequest {
        coords: &g8,
        n: 8,
        d: 1,
        metric: Metric::Euclidean,
        y: &y8,
        n_y: 1,
        x_in: Some(&x8),
        k_x: 2,
        cluster_id: None,
        draws: draws8,
        q: 2,
        nthreads: Some(1),
    })
    .unwrap();
    let s6_dup = run_spur_i1_resid(&SpurRequest {
        coords: &g8,
        n: 16,
        d: 1,
        metric: Metric::Euclidean,
        y: &y8_dup,
        n_y: 1,
        x_in: Some(&x8_dup),
        k_x: 2,
        cluster_id: Some(&ids8_dup),
        draws: draws8,
        q: 2,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(s6_site.lr[0].to_bits(), s6_dup.lr[0].to_bits());
    assert_eq!(s6_site.pvalue, s6_dup.pvalue);

    // S4: Dense clustered residual basis checks the implicit zero successor when q == rank(G).
    let g4 = [0.0, 1.0, 2.0];
    let ids4 = [0usize, 1, 2, 2];
    let y4 = [1.0, -1.0, 2.0, 2.0];
    let x4 = [1.0, 0.0, 1.0, 0.0, 1.0, 0.999999, 1.0, 1.000001];
    let err_s4 = run_spur_i1_resid(&SpurRequest {
        coords: &g4,
        n: 4,
        d: 1,
        metric: Metric::Euclidean,
        y: &y4,
        n_y: 1,
        x_in: Some(&x4),
        k_x: 2,
        cluster_id: Some(&ids4),
        draws: draws8,
        q: 2,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_s4.kind(), ErrorKind::TiedEigenspace);

    // Catastrophic within-site cancellation (variation <= 1e-12 * summed_scale) errors cleanly.
    let y_cancel = [1e16, -1e16, 1.0, 0.0, 0.0, 0.0];
    let err_cancel = site_mean_responses(
        &y_cancel,
        y_cancel.len(),
        1,
        2,
        &[0, 0, 0, 1, 1, 1],
        &[3, 3],
    )
    .unwrap_err();
    assert_eq!(err_cancel.kind(), ErrorKind::DegenerateVariance);

    // Constant exact site mean across mixed cluster sizes must not suffer 1-ulp
    // rounding drift that turns a constant response into a spurious rejection.
    let c = 2.0_f64 - f64::EPSILON;
    let step = f64::EPSILON;
    let n_sites_c = 12usize;
    let coords_c: Vec<f64> = (0..n_sites_c)
        .flat_map(|g| [g as f64, (g as f64 * 0.7).sin()])
        .collect();
    let mut y_const = Vec::new();
    let mut ids_const = Vec::new();
    let mut counts_const = Vec::new();
    for g in 0..n_sites_c {
        if g < n_sites_c / 2 {
            y_const.push(c);
            ids_const.push(g);
            counts_const.push(1);
        } else {
            // Exact sum is 5 * c, while round(5 * c) / 5 differs from c by 1 ulp.
            y_const.extend_from_slice(&[c + step, c - step, c, c, c]);
            ids_const.extend(std::iter::repeat_n(g, 5));
            counts_const.push(5);
        }
    }
    let err_means = site_mean_responses(
        &y_const,
        y_const.len(),
        1,
        n_sites_c,
        &ids_const,
        &counts_const,
    )
    .unwrap_err();
    assert_eq!(err_means.kind(), ErrorKind::DegenerateVariance);
    let err_const = run_spur_i0(&SpurRequest {
        coords: &coords_c,
        n: y_const.len(),
        d: 2,
        metric: Metric::Euclidean,
        y: &y_const,
        n_y: 1,
        x_in: None,
        k_x: 0,
        cluster_id: Some(&ids_const),
        draws: SpurDraws::Seeded {
            seed: 19,
            b_inf: 99,
            b_tune: 40,
        },
        q: 4,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_const.kind(), ErrorKind::DegenerateVariance);

    // Exact linear fit inside an ill-conditioned rank-deficient design must report
    // DegenerateVariance rather than testing SVD reconstruction noise.
    let m_ef = 12usize;
    let c_ef: Vec<f64> = (0..m_ef).map(|g| g as f64).collect();
    let y_ef = [
        -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0,
    ];
    let step = 2.0_f64.powi(-18);
    let x_ef: Vec<f64> = (0..m_ef)
        .flat_map(|g| {
            let gf = g as f64;
            [1.0, gf, gf + step * y_ef[g], gf]
        })
        .collect();
    let draws_ef = SpurDraws::Seeded {
        seed: 7,
        b_inf: 99,
        b_tune: 40,
    };
    let req_ef = SpurRequest {
        coords: &c_ef,
        n: m_ef,
        d: 1,
        metric: Metric::Euclidean,
        y: &y_ef,
        n_y: 1,
        x_in: Some(&x_ef),
        k_x: 4,
        cluster_id: None,
        draws: draws_ef,
        q: 3,
        nthreads: Some(1),
    };
    assert_eq!(
        run_spur_i0_resid(&req_ef).unwrap_err().kind(),
        ErrorKind::DegenerateVariance
    );
    assert_eq!(
        run_spur_i1_resid(&req_ef).unwrap_err().kind(),
        ErrorKind::DegenerateVariance
    );
    let ids_ef: Vec<usize> = (0..m_ef).flat_map(|g| [g, g]).collect();
    let y_ef_cl: Vec<f64> = ids_ef.iter().map(|&g| y_ef[g]).collect();
    let x_ef_cl: Vec<f64> = ids_ef
        .iter()
        .flat_map(|&g| x_ef[g * 4..(g + 1) * 4].iter().copied())
        .collect();
    let req_ef_cl = SpurRequest {
        n: 2 * m_ef,
        y: &y_ef_cl,
        x_in: Some(&x_ef_cl),
        cluster_id: Some(&ids_ef),
        ..req_ef
    };
    assert_eq!(
        run_spur_i0_resid(&req_ef_cl).unwrap_err().kind(),
        ErrorKind::DegenerateVariance
    );
    assert_eq!(
        run_spur_i1_resid(&req_ef_cl).unwrap_err().kind(),
        ErrorKind::DegenerateVariance
    );
}

#[test]
fn uniform_site_duplication_preserves_seeded_decision_under_tied_and_close_gap_eigenspace() {
    // 12-site residual design whose 3D residual Brownian subspace has an exact tied
    // pair plus a near-tied third direction separated by 1.2e-12 (just above the tie
    // tolerance). On pre-collapse builds, 4x uniform duplication flipped the 5%
    // seeded decision on both `y_i0` and `y_i1`; exact site-constant reduction keeps
    // both `i0resid` and `i1resid` bit-identical.
    let m = 12usize;
    let q = 3usize;
    let coords = [
        0.11091035840930463,
        -0.08375769594672197,
        -0.8041596859989614,
        -2.152156973707075,
        1.211851924859549,
        -0.4819630916623945,
        -0.19475656213058412,
        -0.8827952607688715,
        -0.583277694449213,
        -1.0455274159276913,
        -0.07403175667327891,
        0.10986769342382098,
        -0.257886512137008,
        0.5992956320640536,
        -1.4281201843514357,
        0.9088111939869595,
        -0.9984345675491672,
        -0.4145439417098055,
        -0.9017781974178344,
        -0.5302005179717931,
        -0.45441891242345855,
        0.46161358504494177,
        2.4270129877820423,
        -1.0220786630667467,
    ];
    let geom = UnitDiameterGeometry::for_spur(&coords, m, 2, Metric::Euclidean).unwrap();
    let mut b_site = geom.sigma_lbm_dm().unwrap();
    let eig = basis::dense_eigen(&mut b_site, m, m).unwrap();
    let target = 0.5 * (eig.values[4] + eig.values[5]);
    // Build 3 orthonormal-to-X residual directions spanning two tied eigenvalues at
    // `target` and one near-tied eigenvalue at `target + 1.2e-12`.
    let mut dirs = vec![0.0_f64; q * m];
    for (row, &(a, b, gap)) in [(0usize, 8usize, 0.0), (1, 9, 0.0), (2, 10, 1.2e-12)]
        .iter()
        .enumerate()
    {
        let w = ((target + gap) - eig.values[b]) / (eig.values[a] - eig.values[b]);
        let ca = w.sqrt();
        let cb = (1.0 - w).sqrt();
        let va = &eig.vectors[a * m..(a + 1) * m];
        let vb = &eig.vectors[b * m..(b + 1) * m];
        for i in 0..m {
            dirs[row * m + i] = ca * va[i] + cb * vb[i];
        }
    }
    // Design X spans the 9D orthogonal complement of `dirs` (including the constant
    // because every positive eigenvector of sigma_lbm_dm is orthogonal to 1_m).
    let svd = crate::preparation::thin_svd(&dirs, q, m, true).unwrap();
    let mut proj_i = vec![0.0_f64; m * m];
    for i in 0..m {
        proj_i[i * m + i] = 1.0;
    }
    let k_x = m - q;
    let mut x = vec![0.0_f64; m * k_x];
    let mut col = 0usize;
    for candidate in 0..m {
        if col == k_x {
            break;
        }
        let mut v: Vec<f64> = (0..m).map(|r| proj_i[r * m + candidate]).collect();
        for d_row in 0..q {
            let u = &svd.vt[d_row * m..(d_row + 1) * m];
            let dot: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
            for (vi, &ui) in v.iter_mut().zip(u) {
                *vi -= dot * ui;
            }
        }
        for prev in 0..col {
            let dot: f64 = (0..m).map(|r| v[r] * x[r * k_x + prev]).sum();
            for r in 0..m {
                v[r] -= dot * x[r * k_x + prev];
            }
        }
        let norm = v.iter().map(|z| z * z).sum::<f64>().sqrt();
        if norm > 1e-8 {
            for r in 0..m {
                x[r * k_x + col] = v[r] / norm;
            }
            col += 1;
        }
    }
    assert_eq!(col, k_x);
    let y_i0 = [
        0.9861238668356772,
        -0.9650331623413264,
        0.8211521300181094,
        -2.4671193355069976,
        1.0183480123109612,
        1.3805068954511721,
        0.9921284559212604,
        -0.07174039228917577,
        0.18358994244804147,
        1.8301607330313465,
        -0.16506971738083606,
        0.7895031034266363,
    ];
    let y_i1 = [
        0.8323890351503537,
        -1.342663827431335,
        -0.1928109122735142,
        -1.9967816895684716,
        -0.5518470124186787,
        0.439954788581949,
        1.2082436557620215,
        -0.10796207979132914,
        1.0236056772651412,
        0.5495808795850579,
        2.42749382014078,
        0.6953629389644361,
    ];
    let mult = 4usize;
    let dup_ids: Vec<usize> = (0..m * mult).map(|i| i % m).collect();
    let dup_y_i0: Vec<f64> = dup_ids.iter().map(|&g| y_i0[g]).collect();
    let dup_y_i1: Vec<f64> = dup_ids.iter().map(|&g| y_i1[g]).collect();
    let mut dup_x = Vec::with_capacity(m * mult * k_x);
    for &g in &dup_ids {
        dup_x.extend_from_slice(&x[g * k_x..(g + 1) * k_x]);
    }
    let draws = SpurDraws::Seeded {
        seed: 19,
        b_inf: 199,
        b_tune: 60,
    };
    let req_u0 = SpurRequest {
        coords: &coords,
        n: m,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_i0,
        n_y: 1,
        x_in: Some(&x),
        k_x,
        cluster_id: None,
        draws,
        q,
        nthreads: Some(1),
    };
    let req_d0 = SpurRequest {
        coords: &coords,
        n: m * mult,
        d: 2,
        metric: Metric::Euclidean,
        y: &dup_y_i0,
        n_y: 1,
        x_in: Some(&dup_x),
        k_x,
        cluster_id: Some(&dup_ids),
        draws,
        q,
        nthreads: Some(1),
    };
    let u0 = run_spur_i0_resid(&req_u0).unwrap();
    let d0 = run_spur_i0_resid(&req_d0).unwrap();
    assert!(u0.tied && d0.tied);
    assert!((u0.lr[0] - d0.lr[0]).abs() < 1e-11);
    assert_eq!(u0.pvalue, d0.pvalue);
    assert_eq!(u0.reject_05, d0.reject_05);

    let u1 = run_spur_i1_resid(&SpurRequest { y: &y_i1, ..req_u0 }).unwrap();
    let d1 = run_spur_i1_resid(&SpurRequest {
        y: &dup_y_i1,
        ..req_d0
    })
    .unwrap();
    assert!(u1.tied && d1.tied);
    assert!((u1.lr[0] - d1.lr[0]).abs() < 1e-11);
    assert_eq!(u1.pvalue, d1.pvalue);
    assert_eq!(u1.reject_05, d1.reject_05);
}

#[test]
fn pipeline_enforces_full_rank_and_krylov_capacity_reports_numerical_accuracy() {
    let n = 24usize;
    let coords: Vec<f64> = (0..n)
        .flat_map(|i| [(i as f64) * 0.13, ((i * 7) % n) as f64 * 0.11])
        .collect();
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
    let x_collinear: Vec<f64> = (0..n)
        .flat_map(|i| {
            let x = (i as f64 * 0.23).cos();
            [1.0, x, 2.0 * x]
        })
        .collect();
    let err_pipe = run_spur_pipeline(&SpurPipelineRequest {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        x_in: &x_collinear,
        k_x: 3,
        draws: SpurDraws::Seeded {
            seed: 7,
            b_inf: 80,
            b_tune: 31,
        },
        q: 4,
        transform_vars: &y,
        n_transform_vars: 1,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_pipe.kind(), ErrorKind::InvalidInput);

    // Krylov capacity refusal reports NumericalAccuracy rather than zero residual rank.
    let geom = UnitDiameterGeometry::for_spur(&coords, n, 2, Metric::Euclidean).unwrap();
    let ids: Vec<usize> = (0..n).collect();
    let err_cap = basis::clustered_projected_kernel_eigenpairs(
        &geom,
        n,
        &ids,
        Kernel::Brownian,
        n - 1,
        |_, _| Ok(()),
    )
    .err()
    .expect("oversized q should exceed Krylov capacity");
    assert_eq!(err_cap.kind(), ErrorKind::NumericalAccuracy);
}
