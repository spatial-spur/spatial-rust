use super::imhof::imhof_prob;
use super::scale::{regularized_gamma_p, GammaTable};
use super::*;
use crate::{ErrorKind, Metric};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

fn synthetic_sites(n: usize) -> Vec<f64> {
    let mut coords = Vec::with_capacity(n * 2);
    for i in 0..n {
        let fi = i as f64;
        coords.push((fi * 0.61803398875).fract() * 10.0);
        coords.push((fi * 0.38196601125 + (fi * 0.13).sin()).fract() * 10.0);
    }
    coords
}

#[test]
fn imhof_matches_closed_form_chi2_and_f_laws() {
    // 1. All positive / all negative weights.
    assert_eq!(imhof_prob(&[1.0, 2.0, 3.0]).unwrap().0, 1.0);
    assert_eq!(imhof_prob(&[-1.0, -2.0]).unwrap().0, 0.0);

    // 2. Exact 2-weight case: P(a Z_1^2 - b Z_2^2 > 0) = (2/pi) atan(sqrt(a/b)).
    let (p2, _) = imhof_prob(&[3.0, -1.0]).unwrap();
    assert!((p2 - (2.0 / 3.0)).abs() < 1e-13, "p2={p2}");

    // 3. Equal positive & equal negative weights: F_{k, m} distribution.
    // Specifically P((sum_{i=1}^2 Z_i^2) / (sum_{j=1}^2 W_j^2) > c) = P(F_{2,2} > c) = 1 / (1 + c).
    for c in [0.25, 1.0, 3.0, 9.0] {
        let (p, _) = imhof_prob(&[1.0, 1.0, -c, -c]).unwrap();
        let exact = 1.0 / (1.0 + c);
        assert!((p - exact).abs() < 1e-8, "c={c}, p={p}, exact={exact}");
    }

    // 4. F_{4, 2}: P(sum_{i=1}^4 Z_i^2 > r sum_{j=1}^2 W_j^2) = (1 + 2r) / (1 + r)^2.
    for r in [0.5, 1.0, 2.5, 5.0] {
        let (p, _) = imhof_prob(&[1.0, 1.0, 1.0, 1.0, -r, -r]).unwrap();
        let exact = (1.0 + 2.0 * r) / (1.0 + r).powi(2);
        assert!((p - exact).abs() < 1e-8, "r={r}, p={p}, exact={exact}");
    }
}

#[test]
fn svptest_respects_invariances_and_exact_nystrom_equivalence() {
    let n = 40;
    let coords = synthetic_sites(n);
    let mut rng = ChaCha20Rng::seed_from_u64(123);
    let mut scores = Vec::with_capacity(n * 2);
    for i in 0..n {
        let drift = (coords[2 * i] - 5.0) * 0.4;
        scores.push(drift + rng.gen_range(-0.3..0.3));
        scores.push(rng.gen_range(-1.0..1.0));
    }

    let base_req = SvpTestRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &scores,
        k_coef: 2,
        avc: 0.01,
        q: None,
        alpha: 0.05,
        cv_tolerance: 1e-5,
        geometry: SvpGeometry::Exact,
        nthreads: Some(1),
    };
    let res1 = run_svp_test(&base_req).unwrap();
    let res4 = run_svp_test(&SvpTestRequest {
        nthreads: Some(4),
        ..base_req
    })
    .unwrap();
    assert_eq!(res1.q, res4.q);
    assert!(
        (res1.eigenvalues[0] - 1.0 / (std::f64::consts::PI * std::f64::consts::PI)).abs() < 1e-14
    );
    assert_eq!(res1.statistic, res4.statistic);
    assert_eq!(res1.pvalue, res4.pvalue);
    assert_eq!(res1.cv_05, res4.cv_05);

    // Coordinate & score scale invariance (including extreme 1e160 / 1e-160 score magnitudes).
    let scaled_coords: Vec<f64> = coords.iter().map(|v| v * 7.5).collect();
    let scaled_scores: Vec<f64> = scores
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|r| [r[0] * 1e160, r[1] * 1e-160])
        .collect();
    let res_scaled = run_svp_test(&SvpTestRequest {
        coords: &scaled_coords,
        site_scores: &scaled_scores,
        ..base_req
    })
    .unwrap();
    assert_eq!(res1.q, res_scaled.q);
    for j in 0..2 {
        assert!((res1.statistic[j] - res_scaled.statistic[j]).abs() < 1e-11);
        assert!((res1.pvalue[j] - res_scaled.pvalue[j]).abs() < 1e-9);
    }

    // Row permutation invariance.
    let perm: Vec<usize> = (0..n).rev().collect();
    let perm_coords: Vec<f64> = perm
        .iter()
        .flat_map(|&i| [coords[2 * i], coords[2 * i + 1]])
        .collect();
    let perm_scores: Vec<f64> = perm
        .iter()
        .flat_map(|&i| [scores[2 * i], scores[2 * i + 1]])
        .collect();
    let res_perm = run_svp_test(&SvpTestRequest {
        coords: &perm_coords,
        site_scores: &perm_scores,
        ..base_req
    })
    .unwrap();
    assert_eq!(res1.q, res_perm.q);
    for j in 0..2 {
        assert!((res1.statistic[j] - res_perm.statistic[j]).abs() < 1e-11);
        assert!((res1.pvalue[j] - res_perm.pvalue[j]).abs() < 1e-9);
    }

    // Nystrom with landmarks == n matches exact identically.
    let res_nys_full = run_svp_test(&SvpTestRequest {
        geometry: SvpGeometry::Nystrom {
            seed: 1,
            landmarks: n,
            samples: 5,
        },
        ..base_req
    })
    .unwrap();
    assert_eq!(res1.q, res_nys_full.q);
    assert!((res1.statistic[0] - res_nys_full.statistic[0]).abs() < 1e-11);

    // Nystrom with landmarks < n produces close basis, statistic, and p-value.
    let n_big = 160;
    let coords_big = synthetic_sites(n_big);
    let scores_big: Vec<f64> = (0..n_big)
        .map(|i| (coords_big[2 * i] - 5.0) * 0.4 + ((i as f64) * 1.7).sin() * 0.2)
        .collect();
    let req_big = SvpTestRequest {
        coords: &coords_big,
        n_sites: n_big,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &scores_big,
        k_coef: 1,
        avc: 0.01,
        q: Some(15),
        alpha: 0.05,
        cv_tolerance: 1e-5,
        geometry: SvpGeometry::Exact,
        nthreads: Some(2),
    };
    let ex_big = run_svp_test(&req_big).unwrap();
    let ny_big = run_svp_test(&SvpTestRequest {
        geometry: SvpGeometry::Nystrom {
            seed: 1,
            landmarks: 120,
            samples: 20,
        },
        ..req_big
    })
    .unwrap();
    assert!(
        (ex_big.statistic[0] - ny_big.statistic[0]).abs() / ex_big.statistic[0] < 0.05,
        "ex={} ny={}",
        ex_big.statistic[0],
        ny_big.statistic[0]
    );
    assert!((ex_big.cv_05 - ny_big.cv_05).abs() / ex_big.cv_05 < 0.05);
}

#[test]
fn svptest_rejects_tied_cutoff_and_degenerate_scores() {
    // 3D unit cube (8 corners) has a 3-way leading LBM eigenvalue tie (x, y, z symmetry),
    // so q = 2 splits the tied block.
    let mut cube = Vec::with_capacity(8 * 3);
    for x in [0.0, 1.0] {
        for y in [0.0, 1.0] {
            for z in [0.0, 1.0] {
                cube.extend_from_slice(&[x, y, z]);
            }
        }
    }
    let scores: Vec<f64> = (0..8).map(|i| (i as f64) - 3.5).collect();
    let err_tie = run_svp_test(&SvpTestRequest {
        coords: &cube,
        n_sites: 8,
        d: 3,
        metric: Metric::Euclidean,
        site_scores: &scores,
        k_coef: 1,
        avc: 0.01,
        q: Some(2),
        alpha: 0.05,
        cv_tolerance: 1e-5,
        geometry: SvpGeometry::Exact,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_tie.kind(), ErrorKind::TiedEigenspace);

    // Constant score vector has zero centered projection -> DegenerateVariance.
    let coords = synthetic_sites(12);
    let const_scores = vec![3.5; 12];
    let err_deg = run_svp_test(&SvpTestRequest {
        coords: &coords,
        n_sites: 12,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &const_scores,
        k_coef: 1,
        avc: 0.01,
        q: Some(4),
        alpha: 0.05,
        cv_tolerance: 1e-5,
        geometry: SvpGeometry::Exact,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_deg.kind(), ErrorKind::DegenerateVariance);
}

#[test]
fn incomplete_gamma_and_table_match_closed_forms() {
    for x in [0.0, 0.01, 0.5, 1.0, 5.0, 20.0] {
        // P(1, x) = 1 - exp(-x)
        let p1 = regularized_gamma_p(1.0, x).unwrap();
        assert!((p1 - (-x).exp_m1().abs()).abs() < 1e-14);
        // P(2, x) = 1 - (1 + x) exp(-x)
        let p2 = regularized_gamma_p(2.0, x).unwrap();
        let ex2 = 1.0 - (1.0 + x) * (-x).exp();
        assert!((p2 - ex2).abs() < 1e-14);
        // P(0.5, x) = erf(sqrt(x))
        let p_half = regularized_gamma_p(0.5, x).unwrap();
        let ex_half = libm::erf(x.sqrt());
        assert!((p_half - ex_half).abs() < 1e-14);
    }

    for a in [1.0, 4.5, 12.0, 25.0] {
        let tab = GammaTable::new(a).unwrap();
        for k in 0..200 {
            let t = 10.0_f64.powf(-4.0 + 6.0 * (k as f64) / 199.0);
            let exact = regularized_gamma_p(a, t).unwrap();
            let interp = tab.eval(t);
            assert!(
                (exact - interp).abs() < 1e-10,
                "a={a} t={t} exact={exact} interp={interp}"
            );
        }
    }
}

#[test]
fn svpscale_converges_reuses_multipliers_and_respects_equivariance() {
    let n = 36;
    let coords = synthetic_sites(n);
    let mut rng = ChaCha20Rng::seed_from_u64(99);
    let mut x = Vec::with_capacity(n);
    let mut scores = Vec::with_capacity(n);
    for i in 0..n {
        let xi = 1.0 + 0.5 * ((i as f64) * 0.7).cos();
        let beta_i = 0.6 * (coords[2 * i] - 5.0) / 10.0;
        let ei = beta_i * xi + rng.gen_range(-0.2..0.2);
        x.push(xi);
        scores.push(xi * ei);
    }
    let dir_sq: f64 = x.iter().map(|v| v * v).sum();

    let req = SvpScaleRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &scores,
        direction_sq_sums: &[dir_sq],
        k_coef: 1,
        avc: 0.01,
        q: Some(6),
        reference_distance: Some(2.0),
        seed: 42,
        nrep: 4000,
        max_iter: 200,
        multipliers: None,
        geometry: SvpGeometry::Exact,
        nthreads: Some(1),
    };
    let out1 = run_svp_scale(&req).unwrap();
    assert!(out1.converged);
    assert!((out1.psi_grid[0] - 0.1).abs() < 1e-14);
    assert!(out1.kappa_unit[0] > 0.0);

    // Thread invariance.
    let out4 = run_svp_scale(&SvpScaleRequest {
        nthreads: Some(4),
        ..req
    })
    .unwrap();
    assert_eq!(out1.multipliers, out4.multipliers);
    assert!((out1.kappa_unit[0] - out4.kappa_unit[0]).abs() < 1e-13);

    // Multiplier reuse reproduces exact same kappa_unit and respects y -> b*y, x -> c*x, coords -> a*coords.
    let b = 3.5;
    let c = 2.0;
    let a = 5.0;
    let scaled_coords: Vec<f64> = coords.iter().map(|v| v * a).collect();
    // Under y -> b*y and x -> c*x: residuals scale by b, directions scale by c -> scores scale by b*c, dir_sq by c^2.
    let scaled_scores: Vec<f64> = scores.iter().map(|v| v * b * c).collect();
    let out_reuse = run_svp_scale(&SvpScaleRequest {
        coords: &scaled_coords,
        site_scores: &scaled_scores,
        direction_sq_sums: &[dir_sq * c * c],
        reference_distance: Some(2.0 * a),
        multipliers: Some(&out1.multipliers),
        ..req
    })
    .unwrap();
    let expected_ku = (b / c) * out1.kappa_unit[0];
    assert!(
        (out_reuse.kappa_unit[0] - expected_ku).abs() < 1e-11 * expected_ku,
        "got={} expected={}",
        out_reuse.kappa_unit[0],
        expected_ku
    );
    assert!(
        (out_reuse.sigma_delta_beta[0] - (b / c) * out1.sigma_delta_beta[0]).abs()
            < 1e-11 * (b / c) * out1.sigma_delta_beta[0]
    );

    // Row-permutation invariance: reversing site order leaves multipliers and kappa_unit invariant.
    let perm_coords: Vec<f64> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .rev()
        .flatten()
        .copied()
        .collect();
    let perm_scores: Vec<f64> = scores.iter().rev().copied().collect();
    let out_perm = run_svp_scale(&SvpScaleRequest {
        coords: &perm_coords,
        site_scores: &perm_scores,
        ..req
    })
    .unwrap();
    for (m1, m2) in out1.multipliers.iter().zip(&out_perm.multipliers) {
        assert!((m1 - m2).abs() < 1e-11, "multiplier mismatch: {m1} vs {m2}");
    }
    assert!(
        (out1.kappa_unit[0] - out_perm.kappa_unit[0]).abs() < 1e-11 * out1.kappa_unit[0],
        "permuted kappa mismatch: {} vs {}",
        out1.kappa_unit[0],
        out_perm.kappa_unit[0]
    );
}

#[test]
fn svp_edge_cases_subnormal_tiny_weights_and_nystrom_cap() {
    // 1. Extreme weight ratio (1e-14): 2-mode atan formula matches O(10^-7), not silently dropped.
    let (p_extreme, err_extreme) = imhof_prob(&[1.0, -1e-14]).unwrap();
    let expected = std::f64::consts::FRAC_2_PI * (1e7_f64).atan();
    assert!((p_extreme - expected).abs() < 1e-12 && err_extreme < 1e-12);
    // 3-mode extreme weight stays within truncation_limit without dropping -1e-14.
    let (p_3mode, _) = imhof_prob(&[1.0, -1e-14, -1e-14]).unwrap();
    assert!(p_3mode < 1.0 - 1e-8, "p_3mode={p_3mode} dropped -1e-14");

    // 2. Subnormal site_scores stay scale-invariant rather than overflowing s_max.recip() to inf.
    let n = 24;
    let coords = synthetic_sites(n);
    let base_scores: Vec<f64> = (0..n).map(|i| (coords[2 * i] - 5.0) * 0.4).collect();
    let subnormal_scores: Vec<f64> = base_scores.iter().map(|&v| v * 1e-314).collect();
    let req_base = SvpTestRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &base_scores,
        k_coef: 1,
        avc: 0.01,
        q: Some(4),
        alpha: 0.05,
        cv_tolerance: 1e-5,
        geometry: SvpGeometry::Exact,
        nthreads: Some(1),
    };
    let out_base = run_svp_test(&req_base).unwrap();
    let out_sub = run_svp_test(&SvpTestRequest {
        site_scores: &subnormal_scores,
        ..req_base
    })
    .unwrap();
    assert!((out_base.statistic[0] - out_sub.statistic[0]).abs() < 1e-12);
    assert!((out_base.pvalue[0] - out_sub.pvalue[0]).abs() < 1e-10);

    // 3. Auto-q Nystrom caps q* < landmarks so svptest -> svpscale round-trips cleanly.
    let test_ny = run_svp_test(&SvpTestRequest {
        q: None,
        geometry: SvpGeometry::Nystrom {
            seed: 1,
            landmarks: 12,
            samples: 4,
        },
        ..req_base
    })
    .unwrap();
    assert!(test_ny.q < 12, "auto q={} must stay < 12", test_ny.q);
    let scale_ny = run_svp_scale(&SvpScaleRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &base_scores,
        direction_sq_sums: &[n as f64],
        k_coef: 1,
        avc: 0.01,
        q: Some(test_ny.q),
        reference_distance: None,
        seed: 42,
        nrep: 550,
        max_iter: 200,
        multipliers: None,
        geometry: SvpGeometry::Nystrom {
            seed: 1,
            landmarks: 12,
            samples: 4,
        },
        nthreads: Some(2),
    })
    .unwrap();
    assert!(scale_ny.kappa_unit[0].is_finite() && scale_ny.kappa_unit[0] > 0.0);

    // 4. Invalid max_iter=0 and all-zero multipliers are rejected immediately.
    let zero_mult = [0.0_f64; SVP_SCALE_GRID_LEN];
    let scale_base = SvpScaleRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &base_scores,
        direction_sq_sums: &[n as f64],
        k_coef: 1,
        avc: 0.01,
        q: Some(4),
        reference_distance: None,
        seed: 42,
        nrep: 550,
        max_iter: 0,
        multipliers: None,
        geometry: SvpGeometry::Exact,
        nthreads: Some(1),
    };
    assert_eq!(
        run_svp_scale(&scale_base).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        run_svp_scale(&SvpScaleRequest {
            max_iter: 10,
            multipliers: Some(&zero_mult),
            ..scale_base
        })
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
}
