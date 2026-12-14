use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use spatial_core::{
    calibration, contract, distance, rng, run_fitted_scpc, run_spur_halflife,
    run_spur_halflife_point, run_spur_halflife_point_in_units, run_spur_i0, run_spur_i0_resid,
    run_spur_i1, run_spur_i1_resid, run_spur_transform_detailed, run_svp_test, AdvisoryFlags,
    BasisKind, BypassReason, CalibrationStatus, DistanceUnits, ErrorKind, HalfLifeDraws,
    HalfLifeStatus, HalfLifeTraceStage, Metric, PreparedHalfLife, RateUnits, RngStream,
    ScpcGeometry, ScpcInference, ScpcOptions, ScpcPreparation, SpurDraws, SpurHalfLifePointRequest,
    SpurHalfLifeRequest, SpurRequest, SpurTransformKind, SpurTransformRequest, SvpGeometry,
    SvpTestRequest, TuningStatus, SPEC_VERSION,
};

fn jacobi_sym(mat: &mut [f64], n: usize, mut vecs: Option<&mut [f64]>) -> Vec<f64> {
    if let Some(ref mut v) = vecs {
        v.fill(0.0);
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
    }
    for _ in 0..80 * n * n {
        let (mut p, mut q, mut mx) = (0, 1, 0.0_f64);
        for i in 0..n {
            for j in (i + 1)..n {
                let v = mat[i * n + j].abs();
                if v > mx {
                    mx = v;
                    p = i;
                    q = j;
                }
            }
        }
        if mx < 1e-15 {
            break;
        }
        let (app, aqq, apq) = (mat[p * n + p], mat[q * n + q], mat[p * n + q]);
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        mat[p * n + p] = app - t * apq;
        mat[q * n + q] = aqq + t * apq;
        mat[p * n + q] = 0.0;
        mat[q * n + p] = 0.0;
        for r in 0..n {
            if r != p && r != q {
                let (arp, arq) = (mat[r * n + p], mat[r * n + q]);
                mat[r * n + p] = c * arp - s * arq;
                mat[p * n + r] = mat[r * n + p];
                mat[r * n + q] = s * arp + c * arq;
                mat[q * n + r] = mat[r * n + q];
            }
            if let Some(ref mut v) = vecs {
                let (vrp, vrq) = (v[r * n + p], v[r * n + q]);
                v[r * n + p] = c * vrp - s * vrq;
                v[r * n + q] = s * vrp + c * vrq;
            }
        }
    }
    (0..n).map(|i| mat[i * n + i]).collect()
}

fn independent_ratio_tail(omega: &[f64], width: usize, cv_norm: f64) -> f64 {
    let mut om = omega.to_vec();
    let mut vecs = vec![0.0_f64; width * width];
    let evals = jacobi_sym(&mut om, width, Some(&mut vecs));
    let mut root = vec![0.0_f64; width * width];
    for i in 0..width {
        for j in 0..width {
            root[i * width + j] = vecs[i * width + j] * evals[j].max(0.0).sqrt();
        }
    }
    let mut quad_mat = vec![0.0_f64; width * width];
    for r in 0..width {
        for c in 0..width {
            let mut acc = 0.0;
            for m in 0..width {
                let w = if m == 0 { 1.0 } else { -(cv_norm * cv_norm) };
                acc += w * root[m * width + r] * root[m * width + c];
            }
            quad_mat[r * width + c] = acc;
        }
    }
    let mut eigs = jacobi_sym(&mut quad_mat, width, None);
    let max_abs = eigs.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    if max_abs == 0.0 {
        return 1.0;
    }
    eigs.retain(|&v| (v / max_abs).abs() > 1e-13);
    for v in &mut eigs {
        *v /= max_abs;
    }
    if eigs.iter().all(|&v| v <= 0.0) {
        return 0.0;
    }
    if eigs.iter().all(|&v| v >= 0.0) {
        return 1.0;
    }
    let integrand = |u: f64| -> f64 {
        let mut phase = 0.0;
        let mut log_amp = 0.0;
        for &e in &eigs {
            let x = 2.0 * u * e;
            phase += 0.5 * x.atan();
            log_amp -= 0.25 * (x * x).ln_1p();
        }
        if u == 0.0 {
            eigs.iter().sum::<f64>()
        } else {
            log_amp.exp() * phase.sin() / u
        }
    };
    let n_steps = 4000usize;
    let max_s = 1.0 - 1e-6;
    let h = max_s / (n_steps as f64);
    let eval_s = |s: f64| -> f64 {
        let denom = 1.0 - s;
        let u = s / (denom * denom);
        let du = (1.0 + s) / (denom * denom * denom);
        integrand(u) * du
    };
    let mut sum = eval_s(0.0) + eval_s(max_s);
    for i in 1..n_steps {
        let coeff = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += coeff * eval_s((i as f64) * h);
    }
    (0.5 + (sum * h / 3.0) / std::f64::consts::PI).clamp(0.0, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn scpc_ols(
    coords: &[f64],
    d: usize,
    metric: Metric,
    x: &[f64],
    y: &[f64],
    avc: f64,
    geometry: ScpcGeometry,
    inference: ScpcInference,
    fe: Option<&[usize]>,
    cvs: bool,
    nthreads: Option<usize>,
) -> Result<spatial_core::ScpcOutput, spatial_core::CoreError> {
    let n = y.len();
    let n_scores = x.len() / n;
    let (coef, bread, scores) = ols_scores_and_bread(x, y, n, n_scores);
    let design = (!matches!(inference, ScpcInference::Unconditional)).then_some(x);
    run_fitted_scpc(
        ScpcPreparation {
            n_sites: n,
            n_obs: n,
            n_scores,
            coefficients: &coef[1..],
            bread: &bread[n_scores..],
            bread_scales: &[],
            scores: &scores,
            design,
            design_cols: usize::from(design.is_some()) * n_scores,
            instruments: None,
            instrument_cols: 0,
            direction_design: None,
            cluster_ids: None,
            fixed_effects: fe,
            wls: None,
        },
        coords,
        d,
        metric,
        ScpcOptions {
            inference,
            geometry,
            avc,
            cvs,
            cv_tolerance: 0.001,
            nthreads,
        },
        false,
        None,
    )
}

fn scpc_exact_ols(
    coords: &[f64],
    d: usize,
    x: &[f64],
    y: &[f64],
    avc: f64,
    cvs: bool,
) -> Result<spatial_core::ScpcOutput, spatial_core::CoreError> {
    scpc_ols(
        coords,
        d,
        Metric::Euclidean,
        x,
        y,
        avc,
        ScpcGeometry::Exact,
        ScpcInference::ConditionalOls,
        None,
        cvs,
        Some(1),
    )
}

fn lower_tri(dm: &[f64], n: usize) -> Vec<f64> {
    (1..n)
        .flat_map(|i| dm[i * n..i * n + i].iter().copied())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn spur_req<'a>(
    coords: &'a [f64],
    n: usize,
    d: usize,
    y: &'a [f64],
    n_y: usize,
    x_in: Option<(&'a [f64], usize)>,
    draws: SpurDraws<'a>,
    q: usize,
    nthreads: Option<usize>,
) -> SpurRequest<'a> {
    SpurRequest {
        coords,
        n,
        d,
        metric: Metric::Euclidean,
        y,
        n_y,
        x_in: x_in.map(|v| v.0),
        k_x: x_in.map_or(0, |v| v.1),
        cluster_id: None,
        draws,
        q,
        nthreads,
    }
}

#[allow(clippy::too_many_arguments)]
fn hl_req<'a>(
    coords: &'a [f64],
    n: usize,
    d: usize,
    y: &'a [f64],
    draws: HalfLifeDraws<'a>,
    q: usize,
    level: f64,
    nthreads: Option<usize>,
) -> SpurHalfLifeRequest<'a> {
    SpurHalfLifeRequest {
        coords,
        n,
        d,
        metric: Metric::Euclidean,
        y,
        cluster_id: None,
        draws,
        q,
        level,
        nthreads,
    }
}

#[allow(clippy::too_many_arguments)]
fn hl_pt_req<'a>(
    coords: &'a [f64],
    n: usize,
    d: usize,
    y: &'a [f64],
    draws: HalfLifeDraws<'a>,
    q: usize,
    h0_norm: f64,
    level: f64,
) -> SpurHalfLifePointRequest<'a> {
    SpurHalfLifePointRequest {
        coords,
        n,
        d,
        metric: Metric::Euclidean,
        y,
        cluster_id: None,
        draws,
        q,
        h0_norm,
        level,
        nthreads: Some(1),
    }
}

fn ols_scores_and_bread(
    x: &[f64],
    y: &[f64],
    n: usize,
    p: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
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
fn randomized_scpc_coefficient_results() {
    let mut saw_conditional_increase = false;
    for seed in 0..12 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = rng.gen_range(12..21);
        let mut coords = Vec::with_capacity(2 * n);
        let mut design = Vec::with_capacity(3 * n);
        let mut response = Vec::with_capacity(n);
        for i in 0..n {
            coords.extend([
                i as f64 / n as f64 + rng.gen_range(0.0..0.03),
                rng.gen_range(0.0..0.7),
            ]);
            let x = rng.gen_range(-2.0..2.0);
            let z = rng.gen_range(-2.0..2.0);
            design.extend([1.0, x, z]);
            response.push(1.3 * x - 0.7 * z + rng.gen_range(-3.0..3.0));
        }
        let geometry = if seed % 2 == 0 {
            ScpcGeometry::Exact
        } else {
            ScpcGeometry::Nystrom {
                seed: seed as u32,
                landmarks: n - 2,
                samples: 2,
            }
        };
        let avc = rng.gen_range(0.22..0.44);
        let run = |inference, cvs| {
            scpc_ols(
                &coords,
                2,
                Metric::Euclidean,
                &design,
                &response,
                avc,
                geometry,
                inference,
                None,
                cvs,
                Some(1 + seed as usize % 2),
            )
            .unwrap_or_else(|err| panic!("seed {seed}, {inference:?}, cvs={cvs}: {err:?}"))
        };

        let unconditional = run(ScpcInference::Unconditional, true);
        let conditional = run(ScpcInference::ConditionalOls, true);
        assert_eq!(unconditional.cvfin, conditional.cvfin, "seed {seed}");
        assert_eq!(unconditional.q, conditional.q, "seed {seed}");
        for (inference, full) in [
            (ScpcInference::Unconditional, &unconditional),
            (ScpcInference::ConditionalOls, &conditional),
        ] {
            let plain = run(inference, false);
            assert!(plain.scpccvs.is_none());
            assert_eq!(plain.scpcstats, full.scpcstats, "seed {seed}");
            assert_eq!(plain.critical_95, full.critical_95, "seed {seed}");
            assert_eq!(plain.reject_95, full.reject_95, "seed {seed}");
            assert_eq!(plain.worst_mesh_index_coef, full.worst_mesh_index_coef);
            let cutoffs = full.scpccvs.as_deref().unwrap();
            assert_eq!(full.scpcstats.len(), 12);
            assert_eq!(cutoffs.len(), 8);
            for (j, row) in full.scpcstats.as_chunks::<6>().0.iter().enumerate() {
                let cv = full.critical_95[j];
                assert_eq!(&row[..3], &unconditional.scpcstats[j * 6..j * 6 + 3]);
                assert!((unconditional.scpcstats[j * 6 + 3]..=1.0).contains(&row[3]));
                if inference == ScpcInference::Unconditional {
                    assert_eq!(cv, full.cvfin);
                } else {
                    assert!(cv >= full.cvfin);
                    saw_conditional_increase |= cv > full.cvfin;
                }
                assert_eq!(row[4], row[0] - cv * row[1]);
                assert_eq!(row[5], row[0] + cv * row[1]);
                assert_eq!(full.reject_95[j], row[2].abs() > cv);
                let nominal = &cutoffs[j * 4..j * 4 + 4];
                assert_eq!(nominal[2], cv);
                assert!(nominal.windows(2).all(|pair| pair[0] <= pair[1]));
                let uncond_nominal = &unconditional.scpccvs.as_ref().unwrap()[j * 4..j * 4 + 4];
                assert!(nominal.iter().zip(uncond_nominal).all(|(a, b)| a >= b));
            }
        }
    }
    assert!(saw_conditional_increase);
}

#[test]
fn randomized_regression_scores_match_orthogonal_projection() {
    for seed in 0..24 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = 4 * rng.gen_range(4..10);
        let redundant = seed % 2 == 0;
        let width = if redundant { 4 } else { 3 };
        let mut instruments = Vec::with_capacity(n * width);
        let mut design = Vec::with_capacity(n * 3);
        let mut residuals = Vec::with_capacity(n);
        for i in 0..n {
            let z1 = if i & 1 == 0 { 1.0 } else { -1.0 };
            let z2 = if i & 2 == 0 { 1.0 } else { -1.0 };
            instruments.extend([1.0, z1, z2]);
            if redundant {
                instruments.push(z1 + z2);
            }
            design.extend([
                1.0,
                z1 + 0.25 * z2 + rng.gen_range(-0.4..0.4),
                0.15 * z1 + z2 + rng.gen_range(-0.4..0.4),
            ]);
            residuals.push(rng.gen_range(-2.0..2.0));
        }

        // The first three instrument columns are orthogonal, with norm sqrt(n).
        let mut projection = [[0.0; 3]; 3];
        for (z, x) in instruments
            .chunks_exact(width)
            .zip(design.as_chunks::<3>().0.iter())
        {
            for j in 0..3 {
                for k in 0..3 {
                    projection[j][k] += z[j] * x[k] / n as f64;
                }
            }
        }
        let projected: Vec<_> = instruments
            .chunks_exact(width)
            .flat_map(|z| (0..3).map(move |k| (0..3).map(|j| z[j] * projection[j][k]).sum()))
            .collect();
        for (instrument, fitted) in [
            (None, &design),
            (Some((instruments.as_slice(), width)), &projected),
        ] {
            let (scores, bread) =
                spatial_core::preparation::regression_scores(&design, &residuals, 3, instrument)
                    .unwrap();
            let (_, expected_bread, _) = ols_scores_and_bread(fitted, &residuals, n, 3);
            assert_eq!(bread.len(), expected_bread.len());
            assert_eq!(scores.len(), fitted.len());
            for (value, expected) in bread.iter().zip(expected_bread) {
                assert!((value - expected).abs() < 1e-13, "seed {seed}");
            }
            for (j, (value, fitted)) in scores.iter().zip(fitted).enumerate() {
                assert!(
                    (value - fitted * residuals[j / 3]).abs() < 1e-13,
                    "seed {seed}"
                );
            }
        }
    }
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
    let tri = lower_tri(&dm, n);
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
    let tri_sim = lower_tri(&dm_sim, 4);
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
    let run_geo = |coords: &[f64], metric: Metric| {
        scpc_ols(
            coords,
            2,
            metric,
            &x,
            &y,
            0.03,
            ScpcGeometry::Exact,
            ScpcInference::ConditionalOls,
            None,
            true,
            Some(1),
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

    // 4. Full V01 fixture: n=100, 40 zeros + 1..60, deterministic seeded y, avc = f+0.001 / f+1e-8 / f+0.01 / 0.03.
    let n100 = 100usize;
    let mut coords100 = vec![0.0_f64; 40];
    for k in 1..=60 {
        coords100.push(k as f64);
    }
    let dm100 = distance::distance_matrix(&coords100, n100, 1, Metric::Euclidean).unwrap();
    let f100 = (40.0 * 39.0) / (100.0 * 99.0);
    let x100: Vec<f64> = (0..n100)
        .flat_map(|i| [1.0, ((i as f64) * 0.23).sin()])
        .collect();
    let e100 = rng::draw_standard_normal_matrix(1, n100, 101, RngStream::SpurInference).unwrap();
    let y100: Vec<f64> = (0..n100)
        .map(|i| 0.4 + 0.05 * x100[2 * i + 1] + 2.0 * e100[i])
        .collect();
    for &avc_req in &[f100 + 1e-8, f100 + 0.001, f100 + 0.01] {
        let out = scpc_exact_ols(&coords100, 1, &x100, &y100, avc_req, true).unwrap();
        let width = out.q + 1;
        let q = out.q;
        let mut rates = out.mesh_rates_phys.clone();
        rates.push(f64::INFINITY);
        let mut p_ind = 0.0_f64;
        let t_obs = out.scpcstats[0] / out.scpcstats[1];
        let mut om_loc = vec![0.0_f64; width * width];
        for &rate in &rates {
            let kmat: Vec<f64> = dm100
                .iter()
                .map(|&d| {
                    if rate.is_infinite() {
                        f64::from(d == 0.0)
                    } else {
                        (-rate * d).exp()
                    }
                })
                .collect();
            let mut tmp = vec![0.0_f64; n100 * width];
            for r in 0..n100 {
                for c in 0..width {
                    tmp[r * width + c] = (0..n100)
                        .map(|m| kmat[r * n100 + m] * out.wfin[m * width + c])
                        .sum();
                }
            }
            for r in 0..width {
                for c in 0..width {
                    om_loc[r * width + c] = (0..n100)
                        .map(|m| out.wfin[m * width + r] * tmp[m * width + c])
                        .sum();
                }
            }
            p_ind = p_ind.max(independent_ratio_tail(
                &om_loc,
                width,
                t_obs.abs() / (q as f64).sqrt(),
            ));
        }
        assert!(out.critical_95[0] >= out.cv_loc_bracket[0] - 1e-12);
        assert!(out.reject_95[0] == (t_obs.abs() > out.critical_95[0]));
        assert!(out.scpcstats[4] < out.scpcstats[5]);
        assert!(out.scpcstats[3] >= p_ind - 1e-6);
    }
}

#[test]
fn v02_four_site_colocation_cancellation_fails_upfront() {
    let coords = [0.0, 0.0, 1.0, 1.0];
    let x = [1.0, 1.0, 1.0, 3.0, 1.0, -3.0, 1.0, -1.0];
    let y = [1.0, 7.0, -5.0, -3.0];
    let err = scpc_exact_ols(&coords, 1, &x, &y, 0.5, false).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NumericalAccuracy);
    assert!(err
        .to_string()
        .contains("co-location group denominator sums are zero or unresolved"));

    // A perturbation gives nonzero group sums close to the precision threshold.
    let mut x_pert = x;
    x_pert[1] = 1.0 + 2.0_f64.powi(-45);
    let res_pert = scpc_exact_ols(&coords, 1, &x_pert, &y, 0.5, false);
    if let Err(ref e) = res_pert {
        assert_eq!(e.kind(), ErrorKind::NumericalAccuracy);
    }

    // Blocker #1 regression: 7 Euclidean sites with 1e-17 separation must keep all 7 distinct sites in Nystrom.
    let coords7 = [0.0, 1e-17, 0.2, 0.4, 0.6, 0.8, 1.0];
    let x7: Vec<f64> = coords7.iter().flat_map(|&s| [1.0, s]).collect();
    let y7: Vec<f64> = coords7
        .iter()
        .enumerate()
        .map(|(i, &s)| 0.5 + 1.1 * s + 0.1 * ((i as f64) * 1.7).sin())
        .collect();
    let out_ex = scpc_exact_ols(&coords7, 1, &x7, &y7, 0.03, false).unwrap();
    let out_ny = scpc_ols(
        &coords7,
        1,
        Metric::Euclidean,
        &x7,
        &y7,
        0.03,
        ScpcGeometry::Nystrom {
            seed: 1,
            landmarks: 7,
            samples: 1,
        },
        ScpcInference::ConditionalOls,
        None,
        false,
        Some(1),
    )
    .unwrap();
    assert!((out_ex.scpcstats[1] - out_ny.scpcstats[1]).abs() < 1e-12);
    assert!((out_ex.cvfin - out_ny.cvfin).abs() < 1e-12);
}

#[test]
fn v02_colocation_preflight_error_is_invariant_to_site_order() {
    let coords = [0.0, 0.0, 1.0, 1.0];
    let x = [1.0, 3.0, -3.0, -1.0];
    let y = [1.0, 0.0, 0.0, 0.0];
    for geometry in [
        ScpcGeometry::Exact,
        ScpcGeometry::Nystrom {
            seed: 1,
            landmarks: 4,
            samples: 1,
        },
    ] {
        for first in 0..4 {
            for second in (0..4).filter(|&i| i != first) {
                for third in (0..4).filter(|&i| i != first && i != second) {
                    let order = [first, second, third, 6 - first - second - third];
                    let ordered_x: Vec<_> = order.into_iter().flat_map(|i| [1.0, x[i]]).collect();
                    let err = scpc_ols(
                        &order.map(|i| coords[i]),
                        1,
                        Metric::Euclidean,
                        &ordered_x,
                        &order.map(|i| y[i]),
                        0.5,
                        geometry,
                        ScpcInference::ConditionalOls,
                        None,
                        false,
                        Some(1),
                    )
                    .unwrap_err();
                    assert_eq!(
                        err.kind(),
                        ErrorKind::NumericalAccuracy,
                        "{geometry:?} {order:?}: {err}"
                    );
                }
            }
        }
    }
}

#[test]
fn v02_colocation_rejects_shifted_and_balanced_moment_groups() {
    for (x, y, left_size, avc) in [
        (
            [5.0, 7.0, 1.0, 3.0].as_slice(),
            [1.0, 7.0, -5.0, -3.0].as_slice(),
            2,
            0.5,
        ),
        (
            [1.0, 4.0, 4.0, -2.0, -2.0, -5.0].as_slice(),
            [2.0, 3.0, 0.0, 8.0, 1.0, 4.0].as_slice(),
            3,
            0.6,
        ),
        (
            [2.0, 4.0, -1.0, -1.0, -2.0, -2.0].as_slice(),
            [2.0, 3.0, 0.0, 8.0, 1.0, 4.0].as_slice(),
            2,
            0.6,
        ),
    ] {
        let n = x.len();
        let coords: Vec<_> = (0..n).map(|i| f64::from(i < left_size)).collect();
        let design: Vec<_> = x.iter().flat_map(|&x| [1.0, x]).collect();
        for geometry in [
            ScpcGeometry::Exact,
            ScpcGeometry::Nystrom {
                seed: 1,
                landmarks: n,
                samples: 1,
            },
        ] {
            let err = scpc_ols(
                &coords,
                1,
                Metric::Euclidean,
                &design,
                y,
                avc,
                geometry,
                ScpcInference::ConditionalOls,
                None,
                false,
                Some(1),
            )
            .unwrap_err();
            assert_eq!(
                err.kind(),
                ErrorKind::NumericalAccuracy,
                "{geometry:?} {x:?}: {err}"
            );
        }
    }
}

#[test]
fn v02_small_positive_colocation_variance_has_an_accuracy_error() {
    let coords = [0.0, 0.0, 1.0, 1.0];
    // At x_0 = 0 the centered regressor is (1, 3, -3, -1). The
    // nonzero x_0 here breaks the exact symmetry before binary64 centering.
    let x = [1.0, 2.0_f64.powi(-85), 1.0, 2.0, 1.0, -4.0, 1.0, -2.0];
    let y = [1.0, 0.0, 0.0, 0.0];
    let err = scpc_exact_ols(&coords, 1, &x, &y, 0.5, false).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NumericalAccuracy, "{err}");
    assert!(err
        .to_string()
        .contains("co-location group denominator sums are zero or unresolved"));
}

#[test]
fn v02_colocation_rejects_an_unresolved_perturbed_score_direction() {
    let coords = [0.0, 0.0, 1.0, 1.0];
    let x = [1.0, 1.0, 1.0, 3.0, 1.0, -3.0, 1.0, -1.0];
    let (coef, mut bread, scores) = ols_scores_and_bread(&x, &[1.0, 7.0, -5.0, -3.0], 4, 2);
    bread[2] = -2.0_f64.powi(-55);
    let prep = ScpcPreparation {
        n_sites: 4,
        n_obs: 4,
        n_scores: 2,
        coefficients: &coef[1..2],
        bread: &bread[2..4],
        bread_scales: &[],
        scores: &scores,
        design: Some(&x),
        design_cols: 2,
        instruments: None,
        instrument_cols: 0,
        direction_design: None,
        cluster_ids: None,
        fixed_effects: None,
        wls: None,
    };
    let options = ScpcOptions {
        inference: ScpcInference::ConditionalOls,
        geometry: ScpcGeometry::Exact,
        avc: 0.5,
        cvs: false,
        cv_tolerance: 0.001,
        nthreads: Some(1),
    };
    let err =
        run_fitted_scpc(prep, &coords, 1, Metric::Euclidean, options, false, None).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NumericalAccuracy, "{err}");
}

#[test]
fn v02_reflected_colocation_groups_can_have_more_than_two_sites() {
    let coords = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let x = [
        1.0, 1.0, 1.0, 3.0, 1.0, 4.0, 1.0, -4.0, 1.0, -1.0, 1.0, -3.0,
    ];
    let y = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let err = scpc_exact_ols(&coords, 1, &x, &y, 0.5, false).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NumericalAccuracy, "{err}");
}

#[test]
fn fitted_scpc_checks_fixed_effect_ids_with_stored_within_designs() {
    let mut rng = ChaCha8Rng::seed_from_u64(60_202);
    let n = rng.gen_range(6..16);
    let membership: Vec<_> = (0..n).rev().map(|i| i % (n - 2)).collect();
    let design: Vec<f64> = (0..n).map(|_| rng.gen_range(-1.0..1.0)).collect();
    let mut skipped_group: Vec<_> = (0..n).map(|_| 2 * rng.gen_range(0..2)).collect();
    skipped_group[..2].copy_from_slice(&[0, 2]);
    for (ids, message) in [
        (
            vec![0; n - 1],
            "fe_id length must match the number of model observations",
        ),
        (
            vec![n; n],
            "fe_id entry is out of bounds for observation count",
        ),
        (
            skipped_group,
            "every fixed-effect index in 0..n_fe must appear in fe_id",
        ),
    ] {
        let err = run_fitted_scpc(
            ScpcPreparation {
                n_sites: n - 2,
                n_obs: n,
                n_scores: 1,
                coefficients: &[0.25],
                bread: &[1.0],
                bread_scales: &[],
                scores: &design,
                design: Some(&design),
                design_cols: 1,
                instruments: None,
                instrument_cols: 0,
                direction_design: None,
                cluster_ids: Some(&membership),
                fixed_effects: Some(&ids),
                wls: None,
            },
            &design[..n - 2],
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
            true,
            None,
        )
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
        assert_eq!(err.to_string(), message);
    }
}

#[test]
fn v03_v04_unified_110_mesh_and_i0_floor_regimes() {
    let coords: Vec<f64> = (0..12).map(|i| (i as f64) / 11.0).collect();
    let y: Vec<f64> = coords.iter().map(|&s| s + 0.2 * (5.0 * s).sin()).collect();
    let x: Vec<f64> = coords.iter().flat_map(|&s| [1.0, s]).collect();
    let out_scpc = scpc_exact_ols(&coords, 1, &x, &y, 0.03, true).unwrap();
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

    let mut coords_cap = coords;
    coords_cap[1] = 1e-23;
    let err_cap = scpc_exact_ols(&coords_cap, 1, &x, &y, 0.03, false).unwrap_err();
    assert_eq!(err_cap.kind(), ErrorKind::ResourceLimit);

    let mut coords_eq = vec![0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.1];
    for j in 2..=19 {
        coords_eq.push(0.1 * (j as f64));
    }
    let y_25: Vec<f64> = (0..25).map(|i| (i as f64 * 0.4).sin()).collect();
    let draws25 = SpurDraws::Seeded {
        seed: 42,
        b_inf: 39,
        b_tune: 19,
    };
    let out_eq = run_spur_i0(&spur_req(
        &coords_eq,
        25,
        1,
        &y_25,
        1,
        None,
        draws25,
        4,
        Some(1),
    ))
    .unwrap();
    assert_eq!(out_eq.calibration_status, CalibrationStatus::ExactLimitOnly);
    assert_eq!(out_eq.mesh_summary.n_finite_points, 0);
    assert!(out_eq.mesh_rates_norm.is_empty());
    assert_eq!(out_eq.mesh_is_exact_limit, vec![true]);
    assert!(out_eq
        .advisory_flags
        .contains(AdvisoryFlags::EXACT_LIMIT_ONLY));

    let mut coords_above = vec![0.0; 5];
    for j in 1..=20 {
        coords_above.push(0.05 * (j as f64));
    }
    let err_above = run_spur_i0(&spur_req(
        &coords_above,
        25,
        1,
        &y_25,
        1,
        None,
        draws25,
        4,
        Some(1),
    ))
    .unwrap_err();
    assert_eq!(err_above.kind(), ErrorKind::CalibrationFailed);

    let n500 = 500usize;
    let mut coords500 = vec![0.0_f64; n500];
    for (i, c) in coords500.iter_mut().enumerate() {
        *c = if i < 10 {
            (i as f64) * 5e-5
        } else {
            ((i - 9) as f64) / ((n500 - 10) as f64)
        };
    }
    let mut x500 = Vec::with_capacity(n500 * 2);
    let mut y500 = Vec::with_capacity(n500);
    for i in 0..n500 {
        let xv = if i == 0 {
            8.0
        } else {
            ((i as f64) * 0.13).sin()
        };
        x500.extend_from_slice(&[1.0, xv]);
        y500.push(0.5 + 0.3 * xv + ((i as f64) * 0.37).cos());
    }
    let out500 = scpc_exact_ols(&coords500, 1, &x500, &y500, 0.03, false).unwrap();
    assert!(out500.c_end_norm >= 44_603.48665508749);
    assert!(out500.mesh_rates_norm.len() <= 513);
}

#[test]
fn v06_v07_permutation_invariance_outlier_i1_and_rational_boundaries() {
    let coords_a = [
        -2.7, 0.1, -1.0, -1.0, -1.0, 1.0, 0.0, -2.5, 0.2, 2.6, 1.1, -1.0, 1.0, 1.2, 2.5, 0.3,
    ];
    let y_a = [1.7, 1.0, -0.3, 0.6, -0.9, -0.5, 0.8, -1.4];
    let (n, q, b_inf, b_tune) = (8usize, 2usize, 99usize, 39usize);
    let mut coords_b = Vec::with_capacity(n * 2);
    let mut y_b = Vec::with_capacity(n);
    for i in (0..n).rev() {
        coords_b.extend_from_slice(&[coords_a[2 * i], coords_a[2 * i + 1]]);
        y_b.push(y_a[i]);
    }
    let e_inf = rng::draw_standard_normal_matrix(q, b_inf, 123, RngStream::SpurInference).unwrap();
    let e_tune = rng::draw_standard_normal_matrix(q, b_tune, 123, RngStream::SpurTuning).unwrap();
    let draws = SpurDraws::SuppliedSeparate {
        emat_inf: &e_inf,
        b_inf,
        emat_tune: &e_tune,
        b_tune,
    };
    let i1_a = run_spur_i1(&spur_req(&coords_a, n, 2, &y_a, 1, None, draws, q, Some(1))).unwrap();
    let i1_b = run_spur_i1(&spur_req(&coords_b, n, 2, &y_b, 1, None, draws, q, Some(1))).unwrap();
    assert!((i1_a.lr[0] - i1_b.lr[0]).abs() < 1e-11);
    assert_eq!(i1_a.exceedance_count, i1_b.exceedance_count);
    assert!((i1_a.alternative_strength - i1_b.alternative_strength).abs() < 1e-11);
    assert!(!i1_a.tuning_evaluations.is_empty());

    let i0_a = run_spur_i0(&spur_req(&coords_a, n, 2, &y_a, 1, None, draws, q, Some(1))).unwrap();
    let i0_b = run_spur_i0(&spur_req(&coords_b, n, 2, &y_b, 1, None, draws, q, Some(1))).unwrap();
    assert!((i0_a.lr[0] - i0_b.lr[0]).abs() < 1e-11);
    assert_eq!(i0_a.max_exceedance_count, i0_b.max_exceedance_count);
    assert!((i0_a.alternative_strength - i0_b.alternative_strength).abs() < 1e-11);
    assert!(!i0_a.tuning_evaluations.is_empty());

    let hl_draws = HalfLifeDraws::Supplied {
        emat: &e_inf,
        b: b_inf,
    };
    let hl_a =
        run_spur_halflife(&hl_req(&coords_a, n, 2, &y_a, hl_draws, q, 0.90, Some(1))).unwrap();
    let hl_b =
        run_spur_halflife(&hl_req(&coords_b, n, 2, &y_b, hl_draws, q, 0.90, Some(1))).unwrap();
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

    let n60 = 60usize;
    let mut coords60 = Vec::with_capacity(n60 * 2);
    for idx in 0..59 {
        coords60.extend_from_slice(&[
            ((idx / 8) as f64) * 1e-6 / 7.0,
            ((idx % 8) as f64) * 1e-6 / 7.0,
        ]);
    }
    coords60.extend_from_slice(&[1.0, 0.0]);
    let mut x60 = vec![0.0_f64; n60 * 2];
    let mut y60 = vec![0.0_f64; n60];
    for i in 0..n60 {
        x60[i * 2] = 1.0;
        x60[i * 2 + 1] = if i + 1 == n60 { 1.0 } else { 0.0 };
        y60[i] = 2.0
            + if i + 1 == n60 {
                1e9
            } else {
                (i as f64 * 0.43).sin() * 0.2
            };
    }
    let out_60 = run_spur_i1_resid(&spur_req(
        &coords60,
        n60,
        2,
        &y60,
        1,
        Some((&x60, 2)),
        SpurDraws::Seeded {
            seed: 55,
            b_inf: 199,
            b_tune: 199,
        },
        15,
        Some(1),
    ))
    .unwrap();
    assert!(out_60.lr[0].is_finite() && out_60.c_ref_norm > 1.0e5 && out_60.c_ref_norm < 1.0e7);
    assert!(
        out_60.tuning_candidates_evaluated <= 21
            && out_60.tuning_status == TuningStatus::TargetAttained
    );

    let y60_xonly: Vec<f64> = (0..n60).map(|i| 3.0 + 2.0 * x60[i * 2 + 1]).collect();
    let err_zero = run_spur_i0_resid(&spur_req(
        &coords60,
        n60,
        2,
        &y60_xonly,
        1,
        Some((&x60, 2)),
        SpurDraws::Seeded {
            seed: 55,
            b_inf: 39,
            b_tune: 19,
        },
        15,
        Some(1),
    ))
    .unwrap_err();
    assert_eq!(err_zero.kind(), ErrorKind::DegenerateVariance);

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

    let full = run_spur_halflife(&hl_req(&coords, 16, 1, &y, draws, 4, 0.95, Some(1))).unwrap();
    let mut prep =
        PreparedHalfLife::prepare(&coords, 16, 1, Metric::Euclidean, &y, draws, 4).unwrap();
    let search_again = prep.search(0.95).unwrap();
    assert_eq!(full.trace, search_again.trace);
    for entry in full.trace.iter().take(5) {
        let pt =
            run_spur_halflife_point(&hl_pt_req(&coords, 16, 1, &y, draws, 4, entry.h_norm, 0.95))
                .unwrap();
        assert_eq!(pt.exceedance_count, entry.exceedance_count);
        assert_eq!(pt.accepted, entry.accepted);
        assert_eq!(pt.bypass_reason, BypassReason::None);
    }

    let tiny_coords = [0.0, 1e-18, 0.5, 1.0];
    let y4 = [0.0, 1.0, -0.5, 0.3];
    let err_cap = run_spur_halflife(&hl_req(
        &tiny_coords,
        4,
        1,
        &y4,
        HalfLifeDraws::Seeded { seed: 7, b: 39 },
        2,
        0.95,
        Some(1),
    ))
    .unwrap_err();
    assert_eq!(err_cap.kind(), ErrorKind::ResourceLimit);

    let pt_unatt = run_spur_halflife_point(&hl_pt_req(
        &coords,
        16,
        1,
        &y,
        HalfLifeDraws::Seeded { seed: 7, b: 19 },
        4,
        0.5,
        0.96,
    ))
    .unwrap();
    assert!(
        pt_unatt.has_count
            && pt_unatt.exceedance_count.is_some()
            && pt_unatt.bypass_reason == BypassReason::None
    );
    assert!(pt_unatt.accepted && pt_unatt.pvalue >= 1.0 / 20.0);

    let bypass_search = run_spur_halflife(&hl_req(
        &coords,
        16,
        1,
        &y,
        HalfLifeDraws::Seeded { seed: 11, b: 15 },
        4,
        0.95,
        Some(1),
    ))
    .unwrap();
    assert_eq!(bypass_search.status, HalfLifeStatus::UnattainableRankLevel);
    assert!(
        !bypass_search.exact_zero.has_count
            && !bypass_search.exact_inf.has_count
            && bypass_search.trace.is_empty()
    );

    let coords4 = [0.0, 0.05, 0.4, 1.0];
    let y4_rej = [1.0, -0.5, 0.2, -0.7];
    let (q_rej, b_rej) = (2usize, 19usize);
    let mut final_emat = vec![0.0_f64; q_rej * b_rej];
    'outer: for base_cos in [1.0_f64, 0.0] {
        let base_sin = 1.0 - base_cos;
        for col in 1..b_rej {
            final_emat[col] = base_cos + 0.01 * ((col % 3) as f64) * base_sin;
            final_emat[b_rej + col] = base_sin + 0.01 * ((col % 3) as f64) * base_cos;
        }
        let eval_th = |h: f64, th: f64| -> usize {
            let mut em = final_emat.clone();
            em[0] = th.cos();
            em[b_rej] = th.sin();
            PreparedHalfLife::prepare(
                &coords4,
                4,
                1,
                Metric::Euclidean,
                &y4_rej,
                HalfLifeDraws::Supplied {
                    emat: &em,
                    b: b_rej,
                },
                2,
            )
            .unwrap()
            .evaluate_point(h, 0.95)
            .unwrap()
            .exceedance_count
            .unwrap()
        };
        let mut prev = eval_th(f64::INFINITY, 0.0);
        for step in 1..=200 {
            let (th_a, th_b) = (
                (step - 1) as f64 * std::f64::consts::PI / 200.0,
                step as f64 * std::f64::consts::PI / 200.0,
            );
            let cur = eval_th(f64::INFINITY, th_b);
            if (prev == 0) != (cur == 0) {
                let edge = |h: f64| -> f64 {
                    let (mut lo, mut hi) = if prev == 0 {
                        (th_a, th_b)
                    } else {
                        (th_b, th_a)
                    };
                    for _ in 0..55 {
                        let m = 0.5 * (lo + hi);
                        if eval_th(h, m) == 0 {
                            lo = m;
                        } else {
                            hi = m;
                        }
                    }
                    0.5 * (lo + hi)
                };
                let th_mid = 0.5 * (edge(f64::INFINITY) + edge(1_048_575_000_000.0));
                if eval_th(f64::INFINITY, th_mid) == 0 && eval_th(1_048_575_000_000.0, th_mid) >= 1
                {
                    final_emat[0] = th_mid.cos();
                    final_emat[b_rej] = th_mid.sin();
                    break 'outer;
                }
            }
            prev = cur;
        }
    }
    let out_rej_inf = run_spur_halflife(&hl_req(
        &coords4,
        4,
        1,
        &y4_rej,
        HalfLifeDraws::Supplied {
            emat: &final_emat,
            b: b_rej,
        },
        q_rej,
        0.95,
        Some(1),
    ))
    .unwrap();
    assert!(
        out_rej_inf.exact_inf.evaluated
            && !out_rej_inf.exact_inf.accepted
            && out_rej_inf.exact_inf.bound_is_extreme
            && !out_rej_inf.exact_inf.endpoint_closed
    );
    assert!(out_rej_inf
        .advisory_flags
        .contains(AdvisoryFlags::ENDPOINT_RESOLUTION_LIMIT));
}

#[test]
fn v09_nystrom_rng_unusable_subset_and_transform_spec() {
    let x_col = [1.0, -1.0, 1.0, 0.0, 1.0, 1.0, 1.0, -0.5, 1.0, 0.5, 1.0, 2.0];
    let y_col = [0.0, 1.0, 2.0, -0.5, 0.5, 3.0];
    let coords6 = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let err_ny = scpc_ols(
        &coords6,
        1,
        Metric::Euclidean,
        &x_col,
        &y_col,
        0.7,
        ScpcGeometry::Nystrom {
            seed: 1,
            landmarks: 2,
            samples: 10,
        },
        ScpcInference::Unconditional,
        None,
        false,
        Some(1),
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
    assert!(
        (out_nn.values[1] - (-14.0)).abs() < 1e-12,
        "nn[1]={}",
        out_nn.values[1]
    );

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
    let coords_mr: Vec<f64> = (0..n_mr)
        .map(|i| (i as f64) / ((n_mr - 1) as f64))
        .collect();
    let mut y_mr = Vec::with_capacity(n_mr * 2);
    for (i, &s) in coords_mr.iter().enumerate() {
        y_mr.push(s + 0.1 * (s * 4.0).sin());
        y_mr.push(((i as f64) * 1.9).cos());
    }
    let draws_mr = SpurDraws::Seeded {
        seed: 7,
        b_inf: 39,
        b_tune: 19,
    };
    let out_mr = run_spur_i0(&spur_req(
        &coords_mr,
        n_mr,
        1,
        &y_mr,
        2,
        None,
        draws_mr,
        4,
        Some(1),
    ))
    .unwrap();
    let m_tot = out_mr.rho_grid.len();
    let mesh_exc = out_mr.mesh_exceedances.as_ref().unwrap();
    let max_exc = out_mr.max_exceedance_count.as_ref().unwrap();
    assert_eq!(mesh_exc.len(), m_tot * 2);
    assert_eq!(out_mr.pvalue_mat.len(), m_tot * 2);
    for j in 0..2 {
        let max_c = (0..m_tot).map(|m| mesh_exc[m * 2 + j]).max().unwrap();
        assert_eq!(max_exc[j], max_c);
        assert_eq!(mesh_exc[out_mr.worst_mesh_index[j] * 2 + j], max_c);
        assert!(
            (out_mr.pvalue_mat[out_mr.worst_mesh_index[j] * 2 + j] - out_mr.pvalue[j]).abs()
                < 1e-15
        );
    }
}

#[test]
fn v11_thread_count_invariance_across_scpc_spur_and_halflife() {
    let n = 24usize;
    let coords: Vec<f64> = (0..n).map(|i| (i as f64) / ((n - 1) as f64)).collect();
    let y: Vec<f64> = coords.iter().map(|&s| s + 0.3 * (5.0 * s).sin()).collect();
    let x: Vec<f64> = coords.iter().flat_map(|&s| [1.0, s]).collect();

    let scpc_1 = scpc_exact_ols(&coords, 1, &x, &y, 0.03, true).unwrap();
    let scpc_4 = scpc_ols(
        &coords,
        1,
        Metric::Euclidean,
        &x,
        &y,
        0.03,
        ScpcGeometry::Exact,
        ScpcInference::ConditionalOls,
        None,
        true,
        Some(4),
    )
    .unwrap();
    assert_eq!(scpc_1.q, scpc_4.q);
    assert_eq!(scpc_1.basis_metadata.kind, BasisKind::Exact);
    for (a, b) in scpc_1.scpcstats.iter().zip(&scpc_4.scpcstats) {
        assert!((a - b).abs() < 1e-13);
    }

    let draws = SpurDraws::Seeded {
        seed: 9,
        b_inf: 99,
        b_tune: 39,
    };
    let i0_1 = run_spur_i0(&spur_req(&coords, n, 1, &y, 1, None, draws, 5, Some(1))).unwrap();
    let i0_4 = run_spur_i0(&spur_req(&coords, n, 1, &y, 1, None, draws, 5, Some(4))).unwrap();
    assert!((i0_1.lr[0] - i0_4.lr[0]).abs() < 1e-13);
    assert_eq!(i0_1.max_exceedance_count, i0_4.max_exceedance_count);

    let hl_draws = HalfLifeDraws::Seeded { seed: 9, b: 99 };
    let hl_1 = run_spur_halflife(&hl_req(&coords, n, 1, &y, hl_draws, 5, 0.95, Some(1))).unwrap();
    let hl_4 = run_spur_halflife(&hl_req(&coords, n, 1, &y, hl_draws, 5, 0.95, Some(4))).unwrap();
    assert_eq!(
        hl_1.component_bounds(true).len(),
        hl_4.component_bounds(true).len()
    );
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
    let y: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.25).sin() + 0.02 * (i as f64))
        .collect();
    let t0 = std::time::Instant::now();
    let out = run_spur_halflife(&hl_req(
        &coords,
        n,
        2,
        &y,
        HalfLifeDraws::Seeded {
            seed: 12345,
            b: 100_000,
        },
        15,
        0.95,
        None,
    ))
    .unwrap();
    assert_eq!(out.draw_provenance.b_inference, 100_000);
    println!(
        "V11 release B=100,000 q=15 half-life elapsed={:.3}s trace={} components={:?}",
        t0.elapsed().as_secs_f64(),
        out.trace.len(),
        out.component_bounds(true)
    );
}

#[test]
fn v11_prepared_halflife_reuses_preparation_across_points() {
    let n = 28usize;
    let coords: Vec<f64> = (0..n)
        .flat_map(|i| [(i as f64) * 0.1, ((i as f64) * 1.1).sin() * 0.3])
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.3).sin() + 0.05 * (i as f64))
        .collect();
    let draws = HalfLifeDraws::Seeded { seed: 42, b: 199 };
    let mut prepared =
        PreparedHalfLife::prepare(&coords, n, 2, Metric::Euclidean, &y, draws, 6).unwrap();
    for &h0 in &[0.0, 0.05, 0.25, 1.5, f64::INFINITY] {
        let p1 = prepared.evaluate_point(h0, 0.95).unwrap();
        let p2 = prepared.evaluate_point(h0, 0.95).unwrap();
        let direct =
            run_spur_halflife_point(&hl_pt_req(&coords, n, 2, &y, draws, 6, h0, 0.95)).unwrap();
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
            coords.extend_from_slice(&[
                (i % 100) as f64 + 0.03 * ((i as f64) * 0.7).sin(),
                (i / 100) as f64 + 0.03 * ((i as f64) * 1.3).cos(),
            ]);
            let xv = ((i as f64) * 0.17).sin() + 0.01 * ((i % 17) as f64);
            x.extend_from_slice(&[1.0, xv]);
            y.push(0.5 + 1.2 * xv + 0.25 * ((i as f64) * 0.41).cos());
        }
        (coords, x, y)
    };

    for &n in &[200usize, 709usize] {
        let (coords, x, y) = make_design(n);
        let t0 = std::time::Instant::now();
        let out = scpc_ols(
            &coords,
            2,
            Metric::Euclidean,
            &x,
            &y,
            0.03,
            ScpcGeometry::Exact,
            ScpcInference::ConditionalOls,
            None,
            true,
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

    let n_ny = 5000usize;
    let (coords_ny, x_ny, y_ny) = make_design(n_ny);
    let t0_ny = std::time::Instant::now();
    let out_ny = scpc_ols(
        &coords_ny,
        2,
        Metric::Euclidean,
        &x_ny,
        &y_ny,
        0.03,
        ScpcGeometry::Nystrom {
            seed: 1,
            landmarks: 1000,
            samples: 20,
        },
        ScpcInference::ConditionalOls,
        None,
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

    for &n in &[60usize, 200usize] {
        let (coords, _, y) = make_design(n);
        let t0_i0 = std::time::Instant::now();
        let out_i0 = run_spur_i0(&spur_req(
            &coords,
            n,
            2,
            &y,
            1,
            None,
            SpurDraws::Seeded {
                seed: 42,
                b_inf: 100_000,
                b_tune: 100_000,
            },
            15,
            None,
        ))
        .unwrap();
        println!(
            "V11 SPUR I(0) n={n} q=15 B=100,000 elapsed={:.3}s mesh_pts={} lr={:.4} p={:.5}",
            t0_i0.elapsed().as_secs_f64(),
            out_i0.rho_grid.len(),
            out_i0.lr[0],
            out_i0.pvalue[0]
        );
    }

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

#[test]
fn regression_fixes_version_short_halflife_point_null_cache_and_unconditional_fe() {
    assert_eq!(SPEC_VERSION, "0.9.0");
    let coords: Vec<f64> = (0..16).map(|i| (i as f64) / 15.0).collect();
    let y: Vec<f64> = coords.iter().map(|&s| s + 0.3 * (6.0 * s).cos()).collect();
    let draws = HalfLifeDraws::Seeded { seed: 77, b: 99 };
    for &h0 in &[1e-12 * (1.0 / 15.0), 1e30] {
        let pt =
            run_spur_halflife_point(&hl_pt_req(&coords, 16, 1, &y, draws, 4, h0, 0.95)).unwrap();
        assert!(pt.pvalue.is_finite() && pt.has_count);
    }

    let coords_huge: Vec<f64> = coords.iter().map(|&v| v * 1e200).collect();
    let err_under = run_spur_halflife_point_in_units(
        &hl_pt_req(&coords_huge, 16, 1, &y, draws, 4, 1e-200, 0.95),
        false,
    )
    .unwrap_err();
    assert_eq!(err_under.kind(), ErrorKind::NumericalAccuracy);

    let mut prep =
        PreparedHalfLife::prepare(&coords, 16, 1, Metric::Euclidean, &y, draws, 4).unwrap();
    let _ = prep.evaluate_point(0.0, 0.95).unwrap();
    let _ = prep.evaluate_point(f64::INFINITY, 0.95).unwrap();
    let hl = prep.search(0.95).unwrap();
    assert_eq!(
        hl.trace
            .iter()
            .filter(|e| e.stage == HalfLifeTraceStage::Bisection)
            .count(),
        hl.brackets.len() * 20
    );

    let eq_coords = [0.0, 0.0, 1.0, 0.0, 0.5, 0.75_f64.sqrt()];
    let eq_y = [0.0, 1.0, -0.5];
    let eq_draws = SpurDraws::Seeded {
        seed: 5,
        b_inf: 39,
        b_tune: 19,
    };
    let eq_i0 = run_spur_i0(&spur_req(
        &eq_coords,
        3,
        2,
        &eq_y,
        1,
        None,
        eq_draws,
        2,
        Some(1),
    ))
    .unwrap();
    assert_eq!(
        eq_i0.calibration_status,
        CalibrationStatus::UninformativeWithinProfile
    );
    assert!(eq_i0.max_exceedance_count.is_none() && eq_i0.mesh_exceedances.is_none());
    assert!(!eq_i0
        .advisory_flags
        .contains(AdvisoryFlags::LOW_TUNING_POWER | AdvisoryFlags::REFERENCE_POWER_UNATTAINED));

    let eq_i1 = run_spur_i1(&spur_req(
        &eq_coords,
        3,
        2,
        &eq_y,
        1,
        None,
        eq_draws,
        2,
        Some(1),
    ))
    .unwrap();
    assert!(eq_i1.exceedance_count.is_none());
    assert!(!eq_i1
        .advisory_flags
        .contains(AdvisoryFlags::LOW_TUNING_POWER | AdvisoryFlags::REFERENCE_POWER_UNATTAINED));

    let eq_hl = run_spur_halflife(&hl_req(
        &eq_coords,
        3,
        2,
        &eq_y,
        HalfLifeDraws::Seeded { seed: 5, b: 39 },
        2,
        0.95,
        Some(1),
    ))
    .unwrap();
    assert_eq!(eq_hl.status, HalfLifeStatus::UninformativeWithinProfile);
    assert!(eq_hl
        .advisory_flags
        .contains(AdvisoryFlags::UNINFORMATIVE_WITHIN_PROFILE));
    assert!(!eq_hl
        .advisory_flags
        .contains(AdvisoryFlags::HEURISTIC_CONFIDENCE_SET));

    let x_uncond: Vec<f64> = coords.iter().flat_map(|&s| [1.0, s]).collect();
    let fe_ids: Vec<usize> = (0..16).map(|i| i % 4).collect();
    let scpc_no_fe = scpc_ols(
        &coords,
        1,
        Metric::Euclidean,
        &x_uncond,
        &y,
        0.03,
        ScpcGeometry::Exact,
        ScpcInference::Unconditional,
        None,
        false,
        Some(1),
    )
    .unwrap();
    let scpc_with_fe = scpc_ols(
        &coords,
        1,
        Metric::Euclidean,
        &x_uncond,
        &y,
        0.03,
        ScpcGeometry::Exact,
        ScpcInference::Unconditional,
        Some(&fe_ids),
        false,
        Some(1),
    )
    .unwrap();
    assert_eq!(scpc_no_fe.scpcstats, scpc_with_fe.scpcstats);
}

#[test]
#[ignore]
fn tiled_large_n_5000_spur_svp_and_scpc_exact() {
    use std::time::Instant;

    let n = 5_000usize;
    let mut rng = ChaCha8Rng::seed_from_u64(5000);
    let coords: Vec<f64> = (0..n * 2).map(|_| rng.gen_range(-10.0..10.0)).collect();
    let x: Vec<f64> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|c| [1.0, c[0] + 0.1 * rng.gen_range(-1.0..1.0)])
        .collect();
    let y: Vec<f64> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .enumerate()
        .map(|(i, c)| 1.0 + 0.5 * x[i * 2 + 1] + (0.2 * c[0]).sin() + rng.gen_range(-0.5..0.5))
        .collect();

    let t0 = Instant::now();
    let i1 = run_spur_i1(&spur_req(
        &coords,
        n,
        2,
        &y,
        1,
        None,
        SpurDraws::Seeded {
            seed: 11,
            b_inf: 99,
            b_tune: 49,
        },
        15,
        None,
    ))
    .unwrap();
    let t_i1 = t0.elapsed().as_secs_f64();
    assert_eq!(i1.basis_metadata.kind, BasisKind::Exact);
    assert!(i1.pvalue[0].is_finite() && (0.0..=1.0).contains(&i1.pvalue[0]));

    let t1 = Instant::now();
    let i0r = run_spur_i0_resid(&spur_req(
        &coords,
        n,
        2,
        &y,
        1,
        Some((&x, 2)),
        SpurDraws::Seeded {
            seed: 12,
            b_inf: 99,
            b_tune: 49,
        },
        15,
        None,
    ))
    .unwrap();
    let t_i0r = t1.elapsed().as_secs_f64();
    assert_eq!(i0r.basis_metadata.kind, BasisKind::Exact);
    assert!(i0r.pvalue[0].is_finite() && (0.0..=1.0).contains(&i0r.pvalue[0]));

    let site_scores: Vec<f64> = (0..n).map(|i| y[i] * x[i * 2 + 1]).collect();
    let t2 = Instant::now();
    let svp = run_svp_test(&SvpTestRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &site_scores,
        k_coef: 1,
        avc: 0.01,
        q: Some(15),
        alpha: 0.05,
        cv_tolerance: 1e-4,
        geometry: SvpGeometry::Exact,
        nthreads: None,
    })
    .unwrap();
    let t_svp = t2.elapsed().as_secs_f64();
    assert_eq!(svp.basis_metadata.kind, BasisKind::Exact);
    assert_eq!(svp.q, 15);
    assert!(svp.pvalue[0].is_finite() && (0.0..=1.0).contains(&svp.pvalue[0]));

    let t3 = Instant::now();
    let scpc = scpc_ols(
        &coords,
        2,
        Metric::Euclidean,
        &x,
        &y,
        0.03,
        ScpcGeometry::Exact,
        ScpcInference::Unconditional,
        None,
        false,
        None,
    )
    .unwrap();
    let t_scpc = t3.elapsed().as_secs_f64();
    assert_eq!(scpc.basis_metadata.kind, BasisKind::Exact);
    assert!(scpc.scpcstats[3].is_finite() && (0.0..=1.0).contains(&scpc.scpcstats[3]));

    eprintln!(
        "n={n} tiled timings: spur_i1={t_i1:.2}s, spur_i0_resid={t_i0r:.2}s, svptest_exact={t_svp:.2}s, scpc_exact={t_scpc:.2}s"
    );
}
