//! Spec 0.7.0 SVP verification: empirical null size, alternative power, median-unbiasedness,
//! and large-n (21,194-site) benchmark.

use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use rand_distr::{Distribution, StandardNormal};
use spatial_core::{
    distance::distance_matrix, run_svp_scale, run_svp_test, Metric, SvpGeometry, SvpScaleRequest,
    SvpTestRequest, SPEC_VERSION,
};
use std::time::Instant;

fn make_map(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let mut coords = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let u1: f64 = rand::Rng::gen_range(&mut rng, 0.0..10.0);
        let u2: f64 = rand::Rng::gen_range(&mut rng, 0.0..10.0);
        coords.push(u1);
        coords.push(u2);
    }
    coords
}

fn symmetric_sqrt_pd(cov: &[f64], n: usize) -> Vec<f64> {
    // Power-free Cholesky with zero jitter on strictly PD covariance matrices.
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = cov[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                assert!(
                    sum > 0.0,
                    "covariance not positive definite at i={i}: {sum}"
                );
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    l
}

#[test]
fn svp_null_size_and_alternative_power() {
    assert_eq!(SPEC_VERSION, "0.7.0");
    let m = 56usize;
    let r = 300usize;
    let coords = make_map(m, 2025);
    let dmat = distance_matrix(&coords, m, 2, Metric::Euclidean).unwrap();
    let diam = dmat.iter().copied().fold(0.0_f64, f64::max);

    // Solve c_{0.01} for the test map and form OU covariance K(c_{0.01}).
    let cal_dummy = vec![0.1; m];
    let probe = run_svp_test(&SvpTestRequest {
        coords: &coords,
        n_sites: m,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &coords
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0] - 5.0)
            .collect::<Vec<_>>(),
        k_coef: 1,
        avc: 0.01,
        q: None,
        alpha: 0.05,
        cv_tolerance: 1e-5,
        geometry: SvpGeometry::Exact,
        nthreads: Some(2),
    })
    .unwrap();
    let c0_norm = probe.mesh_summary.c0_norm.unwrap();
    let _ = cal_dummy;

    let mut cov_ou = vec![0.0_f64; m * m];
    let mut cov_lbm = vec![0.0_f64; m * m];
    let norms: Vec<f64> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0] / diam).hypot(p[1] / diam))
        .collect();
    for i in 0..m {
        for j in 0..m {
            let d = dmat[i * m + j] / diam;
            cov_ou[i * m + j] = (-c0_norm * d).exp();
            // Add tiny baseline variance at origin if any point is at (0,0) (here positive).
            cov_lbm[i * m + j] = 0.5 * (norms[i] + norms[j] - d) + 1e-10 * f64::from(i == j);
        }
    }
    let chol_ou = symmetric_sqrt_pd(&cov_ou, m);
    let chol_lbm = symmetric_sqrt_pd(&cov_lbm, m);

    let mut rng = ChaCha20Rng::seed_from_u64(777);
    let mut scores_iid = vec![0.0_f64; m * r];
    let mut scores_ou = vec![0.0_f64; m * r];
    let mut scores_lbm = vec![0.0_f64; m * r];
    let mut scores_break = vec![0.0_f64; m * r];

    for col in 0..r {
        let z: Vec<f64> = (0..m).map(|_| StandardNormal.sample(&mut rng)).collect();
        let z_lbm: Vec<f64> = (0..m).map(|_| StandardNormal.sample(&mut rng)).collect();
        for i in 0..m {
            let mut ou_val = 0.0;
            let mut lbm_val = 0.0;
            for k in 0..=i {
                ou_val += chol_ou[i * m + k] * z[k];
                lbm_val += chol_lbm[i * m + k] * z_lbm[k];
            }
            // Demeaned OLS residual e_hat = M_1 (u + beta_i * 1) has centered scores.
            scores_iid[i * r + col] = z[i];
            scores_ou[i * r + col] = ou_val;
            scores_lbm[i * r + col] = z[i] + 5.0 * lbm_val;
            let brk = if coords[2 * i] > 5.0 { 1.5 } else { -1.5 };
            scores_break[i * r + col] = z[i] + brk;
        }
    }

    let run_batch = |scores: &[f64]| {
        run_svp_test(&SvpTestRequest {
            coords: &coords,
            n_sites: m,
            d: 2,
            metric: Metric::Euclidean,
            site_scores: scores,
            k_coef: r,
            avc: 0.01,
            q: None,
            alpha: 0.05,
            cv_tolerance: 1e-5,
            geometry: SvpGeometry::Exact,
            nthreads: Some(2),
        })
        .unwrap()
    };

    let res_iid = run_batch(&scores_iid);
    let res_ou = run_batch(&scores_ou);
    let res_lbm = run_batch(&scores_lbm);
    let res_break = run_batch(&scores_break);

    let rate = |flags: &[bool]| flags.iter().filter(|&&b| b).count() as f64 / (r as f64);
    let size_iid = rate(&res_iid.reject_05);
    let size_ou = rate(&res_ou.reject_05);
    let pow_lbm = rate(&res_lbm.reject_05);
    let pow_break = rate(&res_break.reject_05);

    assert!(size_iid <= 0.06, "i.i.d. size too high: {size_iid}");
    assert!(
        (0.015..=0.09).contains(&size_ou),
        "OU size at avc=0.01 out of range: {size_ou}"
    );
    assert!(pow_lbm >= 0.70, "LBM power too low: {pow_lbm}");
    assert!(
        pow_break >= 0.70,
        "East-West break power too low: {pow_break}"
    );
}

#[test]
fn svpscale_empirical_median_unbiasedness_under_lbm() {
    let m = 48usize;
    let r = 150usize;
    let coords = make_map(m, 31415);
    let dmat = distance_matrix(&coords, m, 2, Metric::Euclidean).unwrap();
    let diam = dmat.iter().copied().fold(0.0_f64, f64::max);

    let norms: Vec<f64> = coords
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| (p[0] / diam).hypot(p[1] / diam))
        .collect();
    let mut cov_lbm = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            let d = dmat[i * m + j] / diam;
            cov_lbm[i * m + j] = 0.5 * (norms[i] + norms[j] - d) + 1e-10 * f64::from(i == j);
        }
    }
    let chol_lbm = symmetric_sqrt_pd(&cov_lbm, m);

    let kappa_true = 3.0_f64;
    let mut rng = ChaCha20Rng::seed_from_u64(4242);
    let mut scores = vec![0.0_f64; m * r];
    for col in 0..r {
        let z_u: Vec<f64> = (0..m).map(|_| StandardNormal.sample(&mut rng)).collect();
        let z_l: Vec<f64> = (0..m).map(|_| StandardNormal.sample(&mut rng)).collect();
        let mut raw = vec![0.0_f64; m];
        for i in 0..m {
            let mut lbm_val = 0.0;
            for k in 0..=i {
                lbm_val += chol_lbm[i * m + k] * z_l[k];
            }
            raw[i] = z_u[i] + kappa_true * lbm_val;
        }
        // OLS with intercept: e_hat = raw - mean(raw), x = 1.
        let mean = raw.iter().sum::<f64>() / (m as f64);
        for i in 0..m {
            scores[i * r + col] = raw[i] - mean;
        }
    }

    let dir_sq_sums = vec![m as f64; r];
    let out = run_svp_scale(&SvpScaleRequest {
        coords: &coords,
        n_sites: m,
        d: 2,
        metric: Metric::Euclidean,
        site_scores: &scores,
        direction_sq_sums: &dir_sq_sums,
        k_coef: r,
        avc: 0.01,
        q: None,
        reference_distance: Some(diam),
        seed: 42,
        nrep: 8000,
        max_iter: 200,
        multipliers: None,
        geometry: SvpGeometry::Exact,
        nthreads: Some(2),
    })
    .unwrap();
    assert!(out.converged);
    let exceed_frac =
        out.kappa_unit.iter().filter(|&&k| k > kappa_true).count() as f64 / (r as f64);
    assert!(
        exceed_frac <= 0.60,
        "exceed_frac={exceed_frac} exceeded median-unbiased bound"
    );
    let mut sorted = out.kappa_unit;
    sorted.sort_by(f64::total_cmp);
    let median = sorted[r / 2];
    assert!(
        median > 0.3 * kappa_true && median < 1.8 * kappa_true,
        "median={median} vs kappa_true={kappa_true}"
    );
}

#[test]
#[ignore]
fn svp_large_n_benchmark() {
    let n = 21_194usize;
    let mut rng = ChaCha20Rng::seed_from_u64(202510);
    let mut coords = Vec::with_capacity(n * 2);
    let mut scores = Vec::with_capacity(n);
    for _ in 0..n {
        let lon = rand::Rng::gen_range(&mut rng, -124.0..-67.0);
        let lat = rand::Rng::gen_range(&mut rng, 25.0..49.0);
        coords.push(lon);
        coords.push(lat);
        let z: f64 = StandardNormal.sample(&mut rng);
        scores.push((lon + 95.0) * 0.02 + z);
    }

    let t0 = Instant::now();
    let test_out = run_svp_test(&SvpTestRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::GreatCircleLonLat,
        site_scores: &scores,
        k_coef: 1,
        avc: 0.01,
        q: Some(35),
        alpha: 0.05,
        cv_tolerance: 1e-5,
        geometry: SvpGeometry::Nystrom {
            seed: 1,
            landmarks: 1000,
            samples: 20,
        },
        nthreads: None,
    })
    .unwrap();
    let t_test = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let scale_out = run_svp_scale(&SvpScaleRequest {
        coords: &coords,
        n_sites: n,
        d: 2,
        metric: Metric::GreatCircleLonLat,
        site_scores: &scores,
        direction_sq_sums: &[n as f64],
        k_coef: 1,
        avc: 0.01,
        q: Some(test_out.q),
        reference_distance: None,
        seed: 42,
        nrep: 10_000,
        max_iter: 150,
        multipliers: None,
        geometry: SvpGeometry::Nystrom {
            seed: 1,
            landmarks: 1000,
            samples: 20,
        },
        nthreads: None,
    })
    .unwrap();
    let t_scale = t1.elapsed().as_secs_f64();

    println!(
        "Large-n SVP benchmark (n={n}): svptest={t_test:.2}s (stat={:.5}, p={:.5}), svpscale={t_scale:.2}s (sigma_1000km={:.5}, conv={})",
        test_out.statistic[0],
        test_out.pvalue[0],
        scale_out.sigma_delta_beta[0],
        scale_out.converged,
    );
}
