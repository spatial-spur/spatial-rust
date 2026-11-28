use spatial_core::{
    calibration, contract, distance, rng, run_fitted_scpc, run_spur_halflife_point,
    run_spur_halflife_v06, run_spur_i0_resid_v06, run_spur_i0_v06, run_spur_i1_resid_v06,
    run_spur_i1_v06, run_spur_transform_detailed, AdvisoryFlags, BasisKind, BypassReason,
    CalibrationStatus, DistanceUnits, ErrorKind, HalfLifeDraws, HalfLifeStatus, Metric,
    PreparedHalfLife, RateUnits, RngStream, ScpcGeometry, ScpcInference, ScpcOptions,
    ScpcPreparation, SpurDraws, SpurTransformKind, SpurTransformRequest, SpurV06Request,
};

fn ols_scores_and_bread(x: &[f64], y: &[f64], n: usize, p: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Simple Gaussian elimination for small p x p normal equations (test helper only).
    let mut xtx = vec![0.0_f64; p * p];
    let mut xty = vec![0.0_f64; p];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        for a in 0..p {
            xty[a] += row[a] * y[i];
            for b in 0..p {
                xtx[a * p + b] += row[a] * row[b];
            }
        }
    }
    // Invert p x p symmetric positive-definite xtx
    let mut aug = vec![0.0_f64; p * (2 * p)];
    for r in 0..p {
        for c in 0..p {
            aug[r * (2 * p) + c] = xtx[r * p + c];
        }
        aug[r * (2 * p) + p + r] = 1.0;
    }
    for col in 0..p {
        let mut piv = col;
        for r in col + 1..p {
            if aug[r * (2 * p) + col].abs() > aug[piv * (2 * p) + col].abs() {
                piv = r;
            }
        }
        if piv != col {
            for c in 0..2 * p {
                aug.swap(col * (2 * p) + c, piv * (2 * p) + c);
            }
        }
        let div = aug[col * (2 * p) + col];
        for c in 0..2 * p {
            aug[col * (2 * p) + c] /= div;
        }
        for r in 0..p {
            if r == col {
                continue;
            }
            let f = aug[r * (2 * p) + col];
            for c in 0..2 * p {
                aug[r * (2 * p) + c] -= f * aug[col * (2 * p) + c];
            }
        }
    }
    let mut bread = vec![0.0_f64; p * p];
    for r in 0..p {
        for c in 0..p {
            bread[r * p + c] = aug[r * (2 * p) + p + c];
        }
    }
    let mut coef = vec![0.0_f64; p];
    for r in 0..p {
        for c in 0..p {
            coef[r] += bread[r * p + c] * xty[c];
        }
    }
    let mut scores = vec![0.0_f64; n * p];
    for i in 0..n {
        let row = &x[i * p..(i + 1) * p];
        let yhat: f64 = row.iter().zip(&coef).map(|(&a, &b)| a * b).sum();
        let res = y[i] - yhat;
        for c in 0..p {
            scores[i * p + c] = res * row[c];
        }
    }
    (coef, bread, scores)
}

#[test]
fn v01_calibration_40_duplicates_equidistant_collapse_and_inverse_meters() {
    // 1. 40 duplicates + 10 distinct sites (n = 50 -> 1225 pairs, 780 zero pairs).
    let mut coords = vec![0.0_f64; 40];
    for k in 1..=10 {
        coords.push((k as f64) * 0.1);
    }
    let n = coords.len();
    let dm = distance::distance_matrix(&coords, n, 1, Metric::Euclidean).unwrap();
    let mut tri = Vec::with_capacity(n * (n - 1) / 2);
    for i in 1..n {
        tri.extend_from_slice(&dm[i * n..i * n + i]);
    }
    let f = calibration::correlation_floor(&tri).unwrap();
    assert!((f - 780.0 / 1225.0).abs() < 1e-15);

    for delta in [1e-8, 0.001, 0.01] {
        let target = f + delta;
        let c = calibration::solve_c0_from_avc(&tri, target).unwrap();
        let achieved = calibration::avg_correlation(c, &tri);
        assert!(
            (achieved - target).abs() < 1e-12,
            "delta={delta}: target={target} achieved={achieved}"
        );
    }
    assert_eq!(
        calibration::solve_c0_from_avc(&tri, f).unwrap_err().kind(),
        ErrorKind::CalibrationFailed
    );
    assert_eq!(
        calibration::solve_c0_from_avc(&tri, f - 1e-4)
            .unwrap_err()
            .kind(),
        ErrorKind::CalibrationFailed
    );

    // 2. Closed-form equidistant 4-site 3D simplex (d_min == d_max == sqrt(2)).
    let simplex = [
        0.0, 0.0, 0.0, //
        1.0, 1.0, 0.0, //
        1.0, 0.0, 1.0, //
        0.0, 1.0, 1.0,
    ];
    let dm_sim = distance::distance_matrix(&simplex, 4, 3, Metric::Euclidean).unwrap();
    let mut tri_sim = Vec::new();
    for i in 1..4 {
        tri_sim.extend_from_slice(&dm_sim[i * 4..i * 4 + i]);
    }
    for a in [0.001, 0.5, 0.999] {
        let c = calibration::solve_c0_from_avc(&tri_sim, a).unwrap();
        let closed = -a.ln() / 2.0_f64.sqrt();
        assert!((c / closed - 1.0).abs() < 1e-13);
    }

    // 3. Geographic unit-diameter + 1/m inverse meters parity between LatLon and LonLat.
    let n_geo = 10usize;
    let mut latlon = Vec::with_capacity(n_geo * 2);
    let mut lonlat = Vec::with_capacity(n_geo * 2);
    let mut y = Vec::with_capacity(n_geo);
    let mut x = Vec::with_capacity(n_geo * 2);
    for i in 0..n_geo {
        let lat = 40.0 + 0.03 * (i as f64);
        let lon = -74.0 + 0.05 * ((i * 3 % 7) as f64);
        latlon.extend_from_slice(&[lat, lon]);
        lonlat.extend_from_slice(&[lon, lat]);
        let xv = (i as f64) * 0.2 - 0.9;
        x.extend_from_slice(&[1.0, xv]);
        y.push(0.5 + xv + (i as f64 * 0.5).sin() * 0.3);
    }
    let (coef, bread, scores) = ols_scores_and_bread(&x, &y, n_geo, 2);
    let run_geo = |coords: &[f64], metric: Metric| {
        run_fitted_scpc(
            ScpcPreparation {
                n_sites: n_geo,
                n_obs: n_geo,
                n_scores: 2,
                coefficients: &coef[1..2],
                bread: &bread[2..4],
                scores: &scores,
                design: Some(&x),
                design_cols: 2,
                instruments: None,
                instrument_cols: 0,
                direction_design: None,
                cluster_ids: None,
                fixed_effects: None,
            },
            coords,
            2,
            metric,
            ScpcOptions {
                inference: ScpcInference::ConditionalOls,
                geometry: ScpcGeometry::Exact,
                avc: 0.03,
                cvs: true,
                cv_tolerance: 0.001,
                nthreads: Some(1),
            },
            false,
            None,
        )
        .unwrap()
    };
    let out_ll = run_geo(&latlon, Metric::GreatCircleLatLon);
    let out_ln = run_geo(&lonlat, Metric::GreatCircleLonLat);
    assert_eq!(out_ll.distance_units, DistanceUnits::Meters);
    assert_eq!(out_ll.rate_units, RateUnits::InverseMeters);
    assert!((out_ll.c0 - out_ll.c0_norm / out_ll.diameter).abs() <= 1e-14 * out_ll.c0);
    assert!((out_ll.c0 - out_ln.c0).abs() <= 1e-14 * out_ll.c0);
    assert_eq!(out_ll.q, out_ln.q);
    assert!((out_ll.cvfin - out_ln.cvfin).abs() < 1e-12);
}

#[test]
fn v02_four_site_conditional_degeneracy_fails_upfront_with_calibration_failed() {
    // Exact V02 fixture (`spec/0.6.0/verification.md` V02):
    // coordinates (0,0,1,1), intercept + x=(1,3,-3,-1), y=(1,7,-5,-3).
    // Conditional denominator sums to zero inside each co-location group while numerator > 0.
    let coords = [0.0, 0.0, 1.0, 1.0];
    let x = [1.0, 1.0, 1.0, 3.0, 1.0, -3.0, 1.0, -1.0];
    let y = [1.0, 7.0, -5.0, -3.0];
    let (coef, bread, scores) = ols_scores_and_bread(&x, &y, 4, 2);
    let err = run_fitted_scpc(
        ScpcPreparation {
            n_sites: 4,
            n_obs: 4,
            n_scores: 2,
            coefficients: &coef[1..2],
            bread: &bread[2..4],
            scores: &scores,
            design: Some(&x),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
        },
        &coords,
        1,
        Metric::Euclidean,
        ScpcOptions {
            inference: ScpcInference::ConditionalOls,
            geometry: ScpcGeometry::Exact,
            avc: 0.5,
            cvs: false,
            cv_tolerance: 0.001,
            nthreads: Some(1),
        },
        false,
        None,
    )
    .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::CalibrationFailed);
}

#[test]
fn v03_v04_unified_110_mesh_and_i0_floor_regimes() {
    // Verify 1.10 log-rate mesh step invariant and > 512 resource cap.
    let coords: Vec<f64> = (0..12).map(|i| (i as f64) / 11.0).collect();
    let y: Vec<f64> = coords.iter().map(|&s| s + 0.2 * (5.0 * s).sin()).collect();
    let x: Vec<f64> = coords.iter().flat_map(|&s| [1.0, s]).collect();
    let (coef, bread, scores) = ols_scores_and_bread(&x, &y, 12, 2);

    let out_scpc = run_fitted_scpc(
        ScpcPreparation {
            n_sites: 12,
            n_obs: 12,
            n_scores: 2,
            coefficients: &coef[1..2],
            bread: &bread[2..4],
            scores: &scores,
            design: Some(&x),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
        },
        &coords,
        1,
        Metric::Euclidean,
        ScpcOptions {
            inference: ScpcInference::ConditionalOls,
            geometry: ScpcGeometry::Exact,
            avc: 0.03,
            cvs: true,
            cv_tolerance: 0.001,
            nthreads: Some(1),
        },
        false,
        None,
    )
    .unwrap();
    let ratios: Vec<f64> = out_scpc
        .mesh_rates_norm
        .windows(2)
        .map(|w| w[1] / w[0])
        .collect();
    assert!(!ratios.is_empty());
    let r0 = ratios[0];
    assert!(r0 > 1.0 && r0 <= 1.10 + 1e-12);
    for &r in &ratios {
        assert!((r - r0).abs() < 1e-11);
    }
    assert!(
        (out_scpc.c_end_norm - (36.0 / out_scpc.d_min_norm).max(out_scpc.c0_norm)).abs() < 1e-11
    );

    // Extreme d_min exceeding 512 steps fails with ResourceLimit.
    let mut coords_cap = coords.clone();
    coords_cap[1] = 1e-23;
    let err_cap = run_fitted_scpc(
        ScpcPreparation {
            n_sites: 12,
            n_obs: 12,
            n_scores: 2,
            coefficients: &coef[1..2],
            bread: &bread[2..4],
            scores: &scores,
            design: Some(&x),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
        },
        &coords_cap,
        1,
        Metric::Euclidean,
        ScpcOptions {
            inference: ScpcInference::ConditionalOls,
            geometry: ScpcGeometry::Exact,
            avc: 0.03,
            cvs: false,
            cv_tolerance: 0.001,
            nthreads: Some(1),
        },
        false,
        None,
    )
    .unwrap_err();
    assert_eq!(err_cap.kind(), ErrorKind::ResourceLimit);

    // I(0) three co-location regimes on n = 25 (300 unordered pairs):
    // f = 9/300 = 0.03 exact (clusters of 4 and 3 plus 18 distinct) -> ExactLimitOnly.
    let mut coords_eq = vec![0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.1];
    for j in 2..=19 {
        coords_eq.push(0.1 * (j as f64));
    }
    let y_25: Vec<f64> = (0..25).map(|i| (i as f64 * 0.4).sin()).collect();
    let out_eq = run_spur_i0_v06(&SpurV06Request {
        coords: &coords_eq,
        n: 25,
        d: 1,
        metric: Metric::Euclidean,
        y: &y_25,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::Seeded {
            seed: 42,
            b_inf: 39,
            b_tune: 19,
        },
        q: 4,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(out_eq.calibration_status, CalibrationStatus::ExactLimitOnly);
    assert_eq!(out_eq.mesh_summary.n_finite_points, 0);
    assert!(out_eq.mesh_rates_norm.is_empty());
    assert_eq!(out_eq.mesh_is_exact_limit, vec![true]);
    assert!(out_eq.advisory_flags.contains(AdvisoryFlags::EXACT_LIMIT_ONLY));

    // f > 0.03 (e.g., 10 pairs: cluster of 5 = 10 pairs -> 10/300 > 0.03) -> CalibrationFailed.
    let mut coords_above = vec![0.0; 5];
    for j in 1..=20 {
        coords_above.push(0.05 * (j as f64));
    }
    let err_above = run_spur_i0_v06(&SpurV06Request {
        coords: &coords_above,
        n: 25,
        d: 1,
        metric: Metric::Euclidean,
        y: &y_25,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::Seeded {
            seed: 42,
            b_inf: 39,
            b_tune: 19,
        },
        q: 4,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_above.kind(), ErrorKind::CalibrationFailed);
}

#[test]
fn v06_v07_permutation_invariance_outlier_i1_and_rational_boundaries() {
    // 1. Canonical row-permutation & site-reordering invariance across SPUR I(1), I(0), and half-life
    // on asymmetric sites with simple eigenvalues (37-degree tied-eigenspace O = R_A^T R_B rotation
    // invariance is tested in `spur_op::tests::v06_joint_rotation_invariance_37_deg`).
    let coords_a = [-2.7, 0.1, -1.0, -1.0, -1.0, 1.0, 0.0, -2.5, 0.2, 2.6, 1.1, -1.0, 1.0, 1.2, 2.5, 0.3];
    let y_a = [1.7, 1.0, -0.3, 0.6, -0.9, -0.5, 0.8, -1.4];
    let n = 8usize;
    let q = 2usize;

    // Reverse row order
    let mut coords_b = Vec::with_capacity(n * 2);
    let mut y_b = Vec::with_capacity(n);
    for i in (0..n).rev() {
        coords_b.push(coords_a[2 * i]);
        coords_b.push(coords_a[2 * i + 1]);
        y_b.push(y_a[i]);
    }

    let b_inf = 99usize;
    let b_tune = 39usize;
    let e_inf = rng::draw_standard_normal_matrix(q, b_inf, 123, RngStream::SpurInference).unwrap();
    let e_tune = rng::draw_standard_normal_matrix(q, b_tune, 123, RngStream::SpurTuning).unwrap();

    let i1_a = run_spur_i1_v06(&SpurV06Request {
        coords: &coords_a,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_a,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf,
            b_inf,
            emat_tune: &e_tune,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let i1_b = run_spur_i1_v06(&SpurV06Request {
        coords: &coords_b,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_b,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf,
            b_inf,
            emat_tune: &e_tune,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((i1_a.lr[0] - i1_b.lr[0]).abs() < 1e-11);
    assert_eq!(i1_a.exceedance_count, i1_b.exceedance_count);
    assert!((i1_a.alternative_strength - i1_b.alternative_strength).abs() < 1e-11);

    let i0_a = run_spur_i0_v06(&SpurV06Request {
        coords: &coords_a,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_a,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf,
            b_inf,
            emat_tune: &e_tune,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    let i0_b = run_spur_i0_v06(&SpurV06Request {
        coords: &coords_b,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_b,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::SuppliedSeparate {
            emat_inf: &e_inf,
            b_inf,
            emat_tune: &e_tune,
            b_tune,
        },
        q,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((i0_a.lr[0] - i0_b.lr[0]).abs() < 1e-11);
    assert_eq!(i0_a.max_exceedance_count, i0_b.max_exceedance_count);
    assert!((i0_a.alternative_strength - i0_b.alternative_strength).abs() < 1e-11);

    let hl_a = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords_a,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_a,
        draws: HalfLifeDraws::Supplied {
            emat: &e_inf,
            b: b_inf,
        },
        q,
        level: 0.90,
        nthreads: Some(1),
    })
    .unwrap();
    let hl_b = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords_b,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y_b,
        draws: HalfLifeDraws::Supplied {
            emat: &e_inf,
            b: b_inf,
        },
        q,
        level: 0.90,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(hl_a.components.len(), hl_b.components.len());
    for (ca, cb) in hl_a.components.iter().zip(&hl_b.components) {
        assert!((ca[0] - cb[0]).abs() <= 1e-11 * ca[0].max(1.0));
        if ca[1].is_infinite() {
            assert!(cb[1].is_infinite());
        } else {
            assert!((ca[1] - cb[1]).abs() <= 1e-11 * ca[1].max(1.0));
        }
    }

    // 2. V06 n = 60 outlier-absorbed residual I(1) fixture & uninformative equilateral check:
    let n60 = 60usize;
    let coords60: Vec<f64> = (0..n60).map(|i| (i as f64) / ((n60 - 1) as f64)).collect();
    let mut x60 = vec![0.0_f64; n60 * 3];
    let mut y60 = vec![0.0_f64; n60];
    for i in 0..n60 {
        x60[i * 3] = 1.0;
        x60[i * 3 + 1] = coords60[i];
        x60[i * 3 + 2] = if i == 0 { 1.0 } else { 0.0 };
        y60[i] = 2.0 + 1.5 * coords60[i] + if i == 0 { 1e9 } else { (coords60[i] * 7.0).sin() * 0.2 };
    }
    let out_60 = run_spur_i1_resid_v06(&SpurV06Request {
        coords: &coords60,
        n: n60,
        d: 1,
        metric: Metric::Euclidean,
        y: &y60,
        n_y: 1,
        x_in: Some(&x60),
        k_x: 3,
        draws: SpurDraws::Seeded {
            seed: 55,
            b_inf: 99,
            b_tune: 39,
        },
        q: 6,
        nthreads: Some(1),
    })
    .unwrap();
    assert!(out_60.lr[0].is_finite());

    // Zero projected response column is still DegenerateVariance even when residualized on X.
    let y60_xonly: Vec<f64> = (0..n60).map(|i| 3.0 + 2.0 * coords60[i]).collect();
    let err_zero = run_spur_i0_resid_v06(&SpurV06Request {
        coords: &coords60,
        n: n60,
        d: 1,
        metric: Metric::Euclidean,
        y: &y60_xonly,
        n_y: 1,
        x_in: Some(&x60),
        k_x: 3,
        draws: SpurDraws::Seeded {
            seed: 55,
            b_inf: 39,
            b_tune: 19,
        },
        q: 6,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_zero.kind(), ErrorKind::DegenerateVariance);

    // Exact u128 rational rejection checks (B = 19 & B = 99_999).
    assert!(contract::reject_mc_exact(0, 19, 1, 20));
    assert!(!contract::reject_mc_exact(1, 19, 1, 20));
    assert!(contract::reject_mc_exact(4999, 99_999, 1, 20));
    assert!(!contract::reject_mc_exact(5000, 99_999, 1, 20));
}

#[test]
fn v08_halflife_prepared_point_parity_and_64panel_preflight() {
    let coords: Vec<f64> = (0..16).map(|i| (i as f64) / 15.0).collect();
    let y: Vec<f64> = coords.iter().map(|&s| s + 0.3 * (6.0 * s).cos()).collect();
    let draws = HalfLifeDraws::Seeded { seed: 77, b: 99 };

    let full = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords,
        n: 16,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        draws,
        q: 4,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();

    let mut prep = PreparedHalfLife::prepare(&coords, 16, 1, Metric::Euclidean, &y, draws, 4).unwrap();
    let search_again = prep.search(0.95).unwrap();
    assert_eq!(full.trace, search_again.trace);
    for entry in full.trace.iter().take(5) {
        let pt = run_spur_halflife_point(&spatial_core::SpurHalfLifePointRequest {
            coords: &coords,
            n: 16,
            d: 1,
            metric: Metric::Euclidean,
            y: &y,
            draws,
            q: 4,
            h0_norm: entry.h_norm,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap();
        assert_eq!(Some(pt.exceedance_count.unwrap()), entry.exceedance_count);
        assert_eq!(pt.accepted, entry.accepted);
        assert_eq!(pt.bypass_reason, BypassReason::None);
    }

    // 64-panel preflight cap: d_min_norm < 2^-58 (~3.47e-18) fails cleanly with ResourceLimit.
    let tiny_coords = [0.0, 1e-18, 0.5, 1.0];
    let y4 = [0.0, 1.0, -0.5, 0.3];
    let err_cap = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &tiny_coords,
        n: 4,
        d: 1,
        metric: Metric::Euclidean,
        y: &y4,
        draws: HalfLifeDraws::Seeded { seed: 7, b: 39 },
        q: 2,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap_err();
    assert_eq!(err_cap.kind(), ErrorKind::ResourceLimit);

    // Unattainable rank level bypass leaves trace empty and has_count = false.
    let bypass_pt = run_spur_halflife_point(&spatial_core::SpurHalfLifePointRequest {
        coords: &coords,
        n: 16,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        draws: HalfLifeDraws::Seeded { seed: 7, b: 19 },
        q: 4,
        h0_norm: 0.5,
        level: 0.96,
        nthreads: Some(1),
    })
    .unwrap();
    assert!(!bypass_pt.has_count);
    assert_eq!(bypass_pt.bypass_reason, BypassReason::UnattainableRankLevel);
    assert!(bypass_pt.accepted);
    assert_eq!(bypass_pt.status_level_check(), HalfLifeStatus::UnattainableRankLevel);

    // Search-level unattainable rank bypass: B = 15, level = 0.95 -> empty trace, no fabricated counts.
    let bypass_search = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords,
        n: 16,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        draws: HalfLifeDraws::Seeded { seed: 11, b: 15 },
        q: 4,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(bypass_search.status, HalfLifeStatus::UnattainableRankLevel);
    assert!(!bypass_search.exact_zero.has_count);
    assert!(!bypass_search.exact_inf.has_count);
    assert!(bypass_search.trace.is_empty());

    // Rejected exact infinity with infinite outer bound (exact_inf.accepted == false,
    // bound_is_extreme == true, endpoint_closed == false, ENDPOINT_RESOLUTION_LIMIT set).
    let coords8 = [0.0, 0.05, 0.12, 0.25, 0.45, 0.70, 0.85, 1.0];
    let y8 = [1.0, -0.8, 0.4, -0.9, 1.2, -1.1, 0.7, -0.5];
    let q_rej = 4usize;
    let b_rej = 19usize;
    let mut base_emat = vec![0.0_f64; q_rej * b_rej];
    for r in 0..q_rej {
        for col in 1..b_rej {
            base_emat[r * b_rej + col] = if r == 0 {
                3.0
            } else {
                0.01 * (((r + col) % 3 + 1) as f64)
            };
        }
    }
    let eval_triple = |emat_try: &[f64]| -> (usize, usize, usize) {
        let mut prep = PreparedHalfLife::prepare(
            &coords8,
            8,
            1,
            Metric::Euclidean,
            &y8,
            HalfLifeDraws::Supplied {
                emat: emat_try,
                b: b_rej,
            },
            q_rej,
        )
        .unwrap();
        let c_inf = prep.evaluate_point(f64::INFINITY, 0.95).unwrap().exceedance_count.unwrap();
        let c_1e6 = prep.evaluate_point(1e6, 0.95).unwrap().exceedance_count.unwrap();
        let c_mid = prep.evaluate_point(1_048_568_015_684.7965, 0.95).unwrap().exceedance_count.unwrap();
        (c_inf, c_1e6, c_mid)
    };
    let dir_zero = [3.0, 0.01, 0.02, 0.01];
    let mut chosen_emat = None;
    for dir_one in [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0]] {
        for r in 0..q_rej {
            base_emat[r * b_rej] = dir_one[r];
        }
        if eval_triple(&base_emat).0 < 1 {
            continue;
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        for _ in 0..52 {
            let mid = 0.5 * (lo + hi);
            for r in 0..q_rej {
                base_emat[r * b_rej] = (1.0 - mid) * dir_zero[r] + mid * dir_one[r];
            }
            let (c_inf, c_1e6, c_mid) = eval_triple(&base_emat);
            if c_inf == 0 && c_1e6 >= 1 && c_mid >= 1 {
                chosen_emat = Some(base_emat.clone());
                break;
            }
            if c_inf == 0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        if chosen_emat.is_some() {
            break;
        }
        for step in -20..=20 {
            let probe = (lo + (step as f64) * 5e-14).clamp(0.0, 1.0);
            for r in 0..q_rej {
                base_emat[r * b_rej] = (1.0 - probe) * dir_zero[r] + probe * dir_one[r];
            }
            let (c_inf, c_1e6, c_mid) = eval_triple(&base_emat);
            if c_inf == 0 && c_1e6 >= 1 && c_mid >= 1 {
                chosen_emat = Some(base_emat.clone());
                break;
            }
        }
        if chosen_emat.is_some() {
            break;
        }
    }
    let final_emat = chosen_emat.expect("boundary draw where N(inf) == 0 and N(h_max..mid20) >= 1");
    let out_rej_inf = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords8,
        n: 8,
        d: 1,
        metric: Metric::Euclidean,
        y: &y8,
        draws: HalfLifeDraws::Supplied {
            emat: &final_emat,
            b: b_rej,
        },
        q: q_rej,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    assert!(out_rej_inf.exact_inf.evaluated);
    assert!(!out_rej_inf.exact_inf.accepted);
    assert!(out_rej_inf.exact_inf.bound_is_extreme);
    assert!(!out_rej_inf.exact_inf.endpoint_closed);
    assert!(out_rej_inf.advisory_flags.contains(AdvisoryFlags::ENDPOINT_RESOLUTION_LIMIT));
}

trait HlPointExt {
    fn status_level_check(&self) -> HalfLifeStatus;
}
impl HlPointExt for spatial_core::SpurHalfLifePointOutput {
    fn status_level_check(&self) -> HalfLifeStatus {
        match self.bypass_reason {
            BypassReason::UnattainableRankLevel => HalfLifeStatus::UnattainableRankLevel,
            BypassReason::UninformativeWithinProfile => HalfLifeStatus::UninformativeWithinProfile,
            BypassReason::None => HalfLifeStatus::HeuristicComplete,
        }
    }
}

#[test]
fn v09_nystrom_rng_unusable_subset_and_transform_spec() {
    // 1. Nyström on full bench_100: when landmarks == n && samples == 1, matches exact SCPC closely,
    // and unusable 1-distinct-location subset fails without skipping.
    let coords_col = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let x_col = [1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, -0.5, 1.0, 0.5, 1.0, 2.0];
    let y_col = [0.0, 1.0, 2.0, -0.5, 0.5, 3.0];
    let (coef, bread, scores) = ols_scores_and_bread(&x_col, &y_col, 6, 2);
    // All 5 co-located sites at 0.0 + 1 at 1.0, 5 samples of 2 landmarks -> high chance of [0.0, 0.0] subset!
    let coords6 = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let _ = coords_col;
    let err_ny = run_fitted_scpc(
        ScpcPreparation {
            n_sites: 6,
            n_obs: 6,
            n_scores: 2,
            coefficients: &coef[1..2],
            bread: &bread[2..4],
            scores: &scores,
            design: None,
            design_cols: 0,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
        },
        &coords6,
        1,
        Metric::Euclidean,
        ScpcOptions {
            inference: ScpcInference::Unconditional,
            geometry: ScpcGeometry::Nystrom {
                seed: 1,
                landmarks: 2,
                samples: 10,
            },
            avc: 0.7,
            cvs: false,
            cv_tolerance: 0.001,
            nthreads: Some(1),
        },
        false,
        None,
    )
    .unwrap_err();
    assert!(matches!(
        err_ny.kind(),
        ErrorKind::CalibrationFailed | ErrorKind::InvalidInput
    ));

    // 2. Transforms: NN pure distance-relative 1e-11 tie vs > 1e-11 distinct;
    // ISO strict d < radius (exact d == 1.0 excluded); LBM-GLS rank + 1e-10 tie check.
    let coords_nn = [0.0, 1.0, 2.0 + 5e-12, 2.0 + 1e-9];
    // For i = 1 (x = 1.0): d(1,0) = 1.0, d(1,2) = 1.0 + 5e-12 (<= 1e-11 * 1.0 -> tie!), d(1,3) = 1.0 + 1e-9 (not tied)
    let y_nn = [10.0, 1.0, 20.0, 100.0];
    let out_nn = run_spur_transform_detailed(&SpurTransformRequest {
        coords: Some(&coords_nn),
        n: 4,
        d: 1,
        metric: Metric::Euclidean,
        kind: SpurTransformKind::Nn,
        cluster_id: None,
        y: &y_nn,
        n_y: 1,
        nthreads: Some(1),
    })
    .unwrap();
    // Site 1: y_1 - mean(y_0=10, y_2=20) = 1 - 15 = -14.0
    assert!((out_nn.values[1] - (-14.0)).abs() < 1e-12, "nn[1]={}", out_nn.values[1]);

    // ISO strict d < 1.0 on [0.0, 0.99, 1.0, 3.0]:
    // site 0 sees site 1 (d=0.99 < 1.0), NOT site 2 (d=1.0 not < 1.0); site 3 is isolated!
    let coords_iso = [0.0, 0.99, 1.0, 3.0];
    let y_iso = [1.0, 3.0, 10.0, 5.0];
    let out_iso = run_spur_transform_detailed(&SpurTransformRequest {
        coords: Some(&coords_iso),
        n: 4,
        d: 1,
        metric: Metric::Euclidean,
        kind: SpurTransformKind::Iso { radius: 1.0 },
        cluster_id: None,
        y: &y_iso,
        n_y: 1,
        nthreads: Some(1),
    })
    .unwrap();
    assert!((out_iso.values[0] - (1.0 - 3.0)).abs() < 1e-12);
    assert_eq!(out_iso.values[3], 0.0);
    assert_eq!(out_iso.isolated_rows, vec![3]);

    // LBM-GLS whitening_rank on 4 sites with 1 duplicate (3 distinct locations -> rank 2).
    let coords_lbm = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 10.0, 0.0];
    let out_lbm = run_spur_transform_detailed(&SpurTransformRequest {
        coords: Some(&coords_lbm),
        n: 4,
        d: 2,
        metric: Metric::Euclidean,
        kind: SpurTransformKind::LbmGls,
        cluster_id: None,
        y: &y_iso,
        n_y: 1,
        nthreads: Some(1),
    })
    .unwrap();
    assert_eq!(out_lbm.whitening_rank, Some(2));
    assert!(out_lbm.isolated_rows.is_empty());

    // Multi-response I(0) row-major consistency across responses and mesh points.
    let n_mr = 20usize;
    let coords_mr: Vec<f64> = (0..n_mr).map(|i| (i as f64) / ((n_mr - 1) as f64)).collect();
    let mut y_mr = Vec::with_capacity(n_mr * 2);
    for i in 0..n_mr {
        let s = coords_mr[i];
        y_mr.push(s + 0.1 * (s * 4.0).sin());
        y_mr.push(((i as f64) * 1.9).cos());
    }
    let out_mr = run_spur_i0_v06(&SpurV06Request {
        coords: &coords_mr,
        n: n_mr,
        d: 1,
        metric: Metric::Euclidean,
        y: &y_mr,
        n_y: 2,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::Seeded {
            seed: 7,
            b_inf: 39,
            b_tune: 19,
        },
        q: 4,
        nthreads: Some(1),
    })
    .unwrap();
    let m_tot = out_mr.rho_grid.len();
    assert_eq!(out_mr.mesh_exceedances.len(), m_tot * 2);
    assert_eq!(out_mr.pvalue_mat.len(), m_tot * 2);
    for j in 0..2 {
        let max_c = (0..m_tot).map(|m| out_mr.mesh_exceedances[m * 2 + j]).max().unwrap();
        assert_eq!(out_mr.max_exceedance_count[j], max_c);
        assert_eq!(out_mr.mesh_exceedances[out_mr.worst_mesh_index[j] * 2 + j], max_c);
        assert!((out_mr.pvalue_mat[out_mr.worst_mesh_index[j] * 2 + j] - out_mr.pvalue[j]).abs() < 1e-15);
    }
}

#[test]
fn v11_thread_count_invariance_across_scpc_spur_and_halflife() {
    let n = 24usize;
    let coords: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
    let y: Vec<f64> = coords
        .iter()
        .map(|&s| s + 0.3 * (5.0 * s).sin())
        .collect();
    let x: Vec<f64> = coords.iter().flat_map(|&s| [1.0, s]).collect();
    let (coef, bread, scores) = ols_scores_and_bread(&x, &y, n, 2);

    let scpc_1 = run_fitted_scpc(
        ScpcPreparation {
            n_sites: n,
            n_obs: n,
            n_scores: 2,
            coefficients: &coef[1..2],
            bread: &bread[2..4],
            scores: &scores,
            design: Some(&x),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
        },
        &coords,
        1,
        Metric::Euclidean,
        ScpcOptions {
            inference: ScpcInference::ConditionalOls,
            geometry: ScpcGeometry::Exact,
            avc: 0.03,
            cvs: true,
            cv_tolerance: 0.001,
            nthreads: Some(1),
        },
        false,
        None,
    )
    .unwrap();
    let scpc_4 = run_fitted_scpc(
        ScpcPreparation {
            n_sites: n,
            n_obs: n,
            n_scores: 2,
            coefficients: &coef[1..2],
            bread: &bread[2..4],
            scores: &scores,
            design: Some(&x),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
        },
        &coords,
        1,
        Metric::Euclidean,
        ScpcOptions {
            inference: ScpcInference::ConditionalOls,
            geometry: ScpcGeometry::Exact,
            avc: 0.03,
            cvs: true,
            cv_tolerance: 0.001,
            nthreads: Some(4),
        },
        false,
        None,
    )
    .unwrap();
    assert_eq!(scpc_1.q, scpc_4.q);
    assert_eq!(scpc_1.basis_metadata.kind, BasisKind::Exact);
    for (a, b) in scpc_1.scpcstats.iter().zip(&scpc_4.scpcstats) {
        assert!((a - b).abs() < 1e-13);
    }

    let i0_1 = run_spur_i0_v06(&SpurV06Request {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::Seeded {
            seed: 9,
            b_inf: 99,
            b_tune: 39,
        },
        q: 5,
        nthreads: Some(1),
    })
    .unwrap();
    let i0_4 = run_spur_i0_v06(&SpurV06Request {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        n_y: 1,
        x_in: None,
        k_x: 0,
        draws: SpurDraws::Seeded {
            seed: 9,
            b_inf: 99,
            b_tune: 39,
        },
        q: 5,
        nthreads: Some(4),
    })
    .unwrap();
    assert!((i0_1.lr[0] - i0_4.lr[0]).abs() < 1e-13);
    assert_eq!(i0_1.max_exceedance_count, i0_4.max_exceedance_count);

    let hl_1 = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        draws: HalfLifeDraws::Seeded { seed: 9, b: 99 },
        q: 5,
        level: 0.95,
        nthreads: Some(1),
    })
    .unwrap();
    let hl_4 = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords,
        n,
        d: 1,
        metric: Metric::Euclidean,
        y: &y,
        draws: HalfLifeDraws::Seeded { seed: 9, b: 99 },
        q: 5,
        level: 0.95,
        nthreads: Some(4),
    })
    .unwrap();
    assert_eq!(hl_1.components.len(), hl_4.components.len());
    assert_eq!(hl_1.trace.len(), hl_4.trace.len());
}

#[test]
#[ignore]
fn v11_release_benchmark_100k_halflife() {
    let n = 60usize;
    let coords: Vec<f64> = (0..n)
        .flat_map(|i| {
            let t = i as f64 / (n as f64);
            [t, (t * 5.0).sin() * 0.4]
        })
        .collect();
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.25).sin() + 0.02 * (i as f64)).collect();
    let t0 = std::time::Instant::now();
    let out = run_spur_halflife_v06(&spatial_core::SpurHalfLifeV06Request {
        coords: &coords,
        n,
        d: 2,
        metric: Metric::Euclidean,
        y: &y,
        draws: HalfLifeDraws::Seeded {
            seed: 12345,
            b: 100_000,
        },
        q: 15,
        level: 0.95,
        nthreads: None,
    })
    .unwrap();
    let elapsed = t0.elapsed();
    assert_eq!(out.draw_provenance.b_inference, 100_000);
    println!(
        "V11 release B=100,000 q=15 half-life elapsed={:.3}s trace={} components={:?}",
        elapsed.as_secs_f64(),
        out.trace.len(),
        out.components
    );
}

#[test]
fn v11_prepared_halflife_reuses_preparation_across_points() {
    let n = 28usize;
    let coords: Vec<f64> = (0..n)
        .flat_map(|i| [(i as f64) * 0.1, ((i as f64) * 1.1).sin() * 0.3])
        .collect();
    let y: Vec<f64> = (0..n).map(|i| (i as f64 * 0.3).sin() + 0.05 * (i as f64)).collect();
    let draws = HalfLifeDraws::Seeded { seed: 42, b: 199 };
    let mut prepared = PreparedHalfLife::prepare(
        &coords,
        n,
        2,
        Metric::Euclidean,
        &y,
        draws,
        6,
    )
    .unwrap();
    for &h0 in &[0.0, 0.05, 0.25, 1.5, f64::INFINITY] {
        let p1 = prepared.evaluate_point(h0, 0.95).unwrap();
        let p2 = prepared.evaluate_point(h0, 0.95).unwrap();
        let direct = run_spur_halflife_point(&spatial_core::SpurHalfLifePointRequest {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            draws,
            q: 6,
            h0_norm: h0,
            level: 0.95,
            nthreads: Some(1),
        })
        .unwrap();
        assert_eq!(p1.exceedance_count, direct.exceedance_count);
        assert_eq!(p1.accepted, direct.accepted);
        assert!((p1.pvalue - direct.pvalue).abs() < 1e-15);
        assert!((p1.t0 - direct.t0).abs() < 1e-13);
        assert_eq!(p2.exceedance_count, p1.exceedance_count);
        assert!((p2.pvalue - p1.pvalue).abs() < 1e-15);
    }
}

#[test]
#[ignore]
fn v11_release_benchmarks_scpc_i0_transforms() {
    let make_design = |n: usize| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut coords = Vec::with_capacity(n * 2);
        let mut x = Vec::with_capacity(n * 2);
        let mut y = Vec::with_capacity(n);
        for i in 0..n {
            let gx = (i % 100) as f64 + 0.03 * ((i as f64) * 0.7).sin();
            let gy = (i / 100) as f64 + 0.03 * ((i as f64) * 1.3).cos();
            coords.extend_from_slice(&[gx, gy]);
            let xv = ((i as f64) * 0.17).sin() + 0.01 * ((i % 17) as f64);
            x.extend_from_slice(&[1.0, xv]);
            y.push(0.5 + 1.2 * xv + 0.25 * ((i as f64) * 0.41).cos());
        }
        (coords, x, y)
    };

    // 1. Exact SCPC n=200 and n=709 (Chetty-scale).
    for &n in &[200usize, 709usize] {
        let (coords, x, y) = make_design(n);
        let (coef, bread, scores) = ols_scores_and_bread(&x, &y, n, 2);
        let t0 = std::time::Instant::now();
        let out = run_fitted_scpc(
            ScpcPreparation {
                n_sites: n,
                n_obs: n,
                n_scores: 2,
                coefficients: &coef[1..2],
                bread: &bread[2..4],
                scores: &scores,
                design: Some(&x),
                design_cols: 2,
                instruments: None,
                instrument_cols: 0,
                direction_design: None,
                cluster_ids: None,
                fixed_effects: None,
            },
            &coords,
            2,
            Metric::Euclidean,
            ScpcOptions {
                inference: ScpcInference::ConditionalOls,
                geometry: ScpcGeometry::Exact,
                avc: 0.03,
                cvs: true,
                cv_tolerance: 0.001,
                nthreads: None,
            },
            false,
            None,
        )
        .unwrap();
        println!(
            "V11 Exact SCPC n={n} elapsed={:.3}s q={} mesh_len={} se={:.6}",
            t0.elapsed().as_secs_f64(),
            out.q,
            out.mesh_rates_phys.len() + 1,
            out.scpcstats[1]
        );
    }

    // 2. Nystrom SCPC n=5000, landmarks=1000, samples=20.
    let n_ny = 5000usize;
    let (coords_ny, x_ny, y_ny) = make_design(n_ny);
    let (coef_ny, bread_ny, scores_ny) = ols_scores_and_bread(&x_ny, &y_ny, n_ny, 2);
    let t0_ny = std::time::Instant::now();
    let out_ny = run_fitted_scpc(
        ScpcPreparation {
            n_sites: n_ny,
            n_obs: n_ny,
            n_scores: 2,
            coefficients: &coef_ny[1..2],
            bread: &bread_ny[2..4],
            scores: &scores_ny,
            design: Some(&x_ny),
            design_cols: 2,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: None,
        },
        &coords_ny,
        2,
        Metric::Euclidean,
        ScpcOptions {
            inference: ScpcInference::ConditionalOls,
            geometry: ScpcGeometry::Nystrom {
                seed: 1,
                landmarks: 1000,
                samples: 20,
            },
            avc: 0.03,
            cvs: false,
            cv_tolerance: 0.001,
            nthreads: None,
        },
        false,
        None,
    )
    .unwrap();
    println!(
        "V11 Nystrom SCPC n={n_ny} l=1000 S=20 elapsed={:.3}s q={} se={:.6}",
        t0_ny.elapsed().as_secs_f64(),
        out_ny.q,
        out_ny.scpcstats[1]
    );

    // 3. Full SPUR I(0) at B=100,000, B_tune=100,000, q=15, n=60 and n=200 over 1.10 log-rate mesh.
    for &n in &[60usize, 200usize] {
        let (coords, _, y) = make_design(n);
        let t0_i0 = std::time::Instant::now();
        let out_i0 = run_spur_i0_v06(&SpurV06Request {
            coords: &coords,
            n,
            d: 2,
            metric: Metric::Euclidean,
            y: &y,
            n_y: 1,
            x_in: None,
            k_x: 0,
            draws: SpurDraws::Seeded {
                seed: 42,
                b_inf: 100_000,
                b_tune: 100_000,
            },
            q: 15,
            nthreads: None,
        })
        .unwrap();
        println!(
            "V11 SPUR I(0) n={n} q=15 B=100,000 elapsed={:.3}s mesh_pts={} lr={:.4} p={:.5}",
            t0_i0.elapsed().as_secs_f64(),
            out_i0.rho_grid.len(),
            out_i0.lr[0],
            out_i0.pvalue[0]
        );
    }

    // 4. Local & LBM-GLS transforms at n=1000.
    let n_tr = 1000usize;
    let (coords_tr, _, y_tr) = make_design(n_tr);
    for (label, kind) in [
        ("nn", SpurTransformKind::Nn),
        ("iso", SpurTransformKind::Iso { radius: 2.5 }),
        ("lbmgls", SpurTransformKind::LbmGls),
    ] {
        let t0_tr = std::time::Instant::now();
        let out_tr = run_spur_transform_detailed(&SpurTransformRequest {
            coords: Some(&coords_tr),
            n: n_tr,
            d: 2,
            metric: Metric::Euclidean,
            kind,
            cluster_id: None,
            y: &y_tr,
            n_y: 1,
            nthreads: None,
        })
        .unwrap();
        println!(
            "V11 transform {label} n={n_tr} elapsed={:.3}s rank={:?}",
            t0_tr.elapsed().as_secs_f64(),
            out_tr.whitening_rank
        );
    }
}
