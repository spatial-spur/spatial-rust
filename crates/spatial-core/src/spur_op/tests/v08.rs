use super::*;
use std::time::Instant;

#[test]
#[ignore]
#[allow(clippy::type_complexity)]
fn v08_release_gate_060_vs_050_vs_oracle() {
    let next_u = |s: &mut u64| -> f64 {
        *s = s.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let next_n = |s: &mut u64| -> f64 {
        let (u1, u2) = (next_u(s).max(1e-15), next_u(s));
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    let (n, q, b, seed, level) = (80, 15, 100_000, 42, 0.95);
    let mut rs = 101u64;
    let c_ord: Vec<f64> = (0..n * 2).map(|_| next_u(&mut rs)).collect();
    let x_ord: Vec<f64> = (0..n).map(|_| next_n(&mut rs)).collect();
    let y_ord: Vec<f64> = (0..n)
        .map(|i| 0.5 * x_ord[i] + 0.8 * next_n(&mut rs))
        .collect();
    let mut c_cl: Vec<f64> = (0..8)
        .flat_map(|_| {
            let (cx, cy) = (0.1 + 0.8 * next_u(&mut rs), 0.1 + 0.8 * next_u(&mut rs));
            (0..10).flat_map(move |_| [cx, cy]).collect::<Vec<_>>()
        })
        .collect();
    for v in &mut c_cl {
        *v += 0.02 * next_n(&mut rs);
    }
    let mut y_cl: Vec<f64> = (0..8)
        .flat_map(|_| {
            let m = next_n(&mut rs);
            vec![m; 10]
        })
        .collect();
    for v in &mut y_cl {
        *v += 0.25 * next_n(&mut rs);
    }
    let mut c_cp = c_ord.clone();
    c_cp[2] = c_cp[0] + 1e-4;
    c_cp[3] = c_cp[1];
    let mut y_cp: Vec<f64> = (0..n)
        .map(|i| (c_cp[i * 2] * 6.0).sin() + 0.15 * next_n(&mut rs))
        .collect();
    y_cp[1] = y_cp[0] + 0.02;
    let dmat_ord = distance_matrix(&c_ord, n, 2, Metric::Euclidean).unwrap();
    let diam_ord = dmat_ord.iter().copied().fold(0.0_f64, f64::max);
    let mut k_mat: Vec<f64> = dmat_ord
        .iter()
        .map(|&d| {
            let r = d / (0.18 * diam_ord);
            (-r).exp() * (1.0 + r)
        })
        .collect();
    for i in 0..n {
        k_mat[i * n + i] += 1e-8;
    }
    let k_sqrt = factor_omega_spectral(&k_mat, n).unwrap().sym_sqrt;
    let z_b: Vec<f64> = (0..n).map(|_| next_n(&mut rs)).collect();
    let mut y_b = vec![0.0_f64; n];
    linalg::multiply(&k_sqrt, &z_b, &mut y_b, n, n, 1, false);
    let ch_txt = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../python/spatial_spur/data/chetty.csv"
    ))
    .unwrap();
    let (mut c_ch, mut y_ch) = (Vec::new(), Vec::new());
    for line in ch_txt.lines().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if let (Ok(lat), Ok(lon), Ok(am), Ok(_)) = (
            cols[3].parse::<f64>(),
            cols[4].parse::<f64>(),
            cols[6].parse::<f64>(),
            cols[12].parse::<f64>(),
        ) {
            c_ch.extend_from_slice(&[lon, lat]);
            y_ch.push(am);
        }
    }
    let ch_n = y_ch.len();
    assert_eq!(ch_n, 709);
    let cases: [(&str, &[f64], usize, Metric, &[f64]); 5] = [
        ("ordinary_n80", &c_ord, n, Metric::Euclidean, &y_ord),
        ("clustered_n80", &c_cl, n, Metric::Euclidean, &y_cl),
        ("close_pair_n80", &c_cp, n, Metric::Euclidean, &y_cp),
        (
            "borderline_matern_exp_n80",
            &c_ord,
            n,
            Metric::Euclidean,
            &y_b,
        ),
        ("chetty_n709", &c_ch, ch_n, Metric::GreatCircleLonLat, &y_ch),
    ];

    for (name, coords, cn, metric, y) in cases {
        let req = SpurHalfLifeRequest {
            coords,
            n: cn,
            d: 2,
            metric,
            y,
            cluster_id: None,
            draws: HalfLifeDraws::Seeded { seed, b },
            q,
            level,
            nthreads: None,
        };
        let d_min = UnitDiameterGeometry::for_spur(coords, cn, 2, metric)
            .unwrap()
            .d_min_norm;
        let t0 = Instant::now();
        let current = run_spur_halflife(&req).unwrap();
        let current_secs = t0.elapsed().as_secs_f64();
        let current_components: Vec<_> = current
            .component_details
            .iter()
            .map(|c| [c.t_lo, c.t_hi])
            .collect();
        let current_brackets: Vec<_> = current
            .brackets
            .iter()
            .map(|br| [br.final_t_lo, br.final_t_hi])
            .collect();
        let legacy = replay(&req, d_min, true);
        let dense = replay(&req, d_min, false);
        let compare = |components: &[[f64; 2]]| {
            let mut omitted = 0;
            let mut gaps = 0;
            for &(t, count) in &dense.probes {
                let inside = components.iter().any(|&[lo, hi]| lo <= t && t <= hi);
                match (accept_halflife_level(count, b, level), inside) {
                    (true, false) => omitted += 1,
                    (false, true) => gaps += 1,
                    _ => (),
                }
            }
            (omitted, gaps)
        };
        let (omit, gaps) = compare(&current_components);
        let (legacy_omit, legacy_gaps) = compare(&legacy.components);
        println!(
            "{name:26} 0.6.0={} {current_secs:.2}s {omit}/{gaps} | 0.5.0={} {:.2}s {legacy_omit}/{legacy_gaps} | dense={} {:.2}s",
            current.trace.len(), legacy.evaluations, legacy.seconds, dense.evaluations, dense.seconds,
        );
        println!(
            "  components(t): 0.6.0={current_components:?} 0.5.0={:?} dense={:?}",
            legacy.components, dense.components,
        );
        println!(
            "  brackets(t): 0.6.0={current_brackets:?} 0.5.0={:?} dense={:?}",
            legacy.brackets, dense.brackets,
        );
        for (unit, scale) in [("h_norm", 1.0), ("h_phys", current.max_dist)] {
            let map_brackets = |brackets: &[[f64; 2]]| -> Vec<_> {
                brackets
                    .iter()
                    .map(|bracket| bracket.map(|t| t / (1.0 - t) * scale))
                    .collect()
            };
            println!(
                "  brackets({unit}): 0.6.0={:?} 0.5.0={:?} dense={:?}",
                map_brackets(&current_brackets),
                map_brackets(&legacy.brackets),
                map_brackets(&dense.brackets),
            );
        }
        assert_eq!(current_components.len(), dense.components.len(), "{name}");
        assert_eq!((omit, gaps), (0, 0), "{name}");
    }
}

// The legacy search is pinned to c41aaaca. Only point-null evaluation and the
// exact Monte Carlo acceptance rule come from the current implementation.
fn legacy_grid(d_min: f64) -> Vec<f64> {
    let mut ts = Vec::from([0.0, 1.0]);
    let near_zero = (d_min / 32.0).max(f64::MIN_POSITIVE);
    let mut h = 1.0 / 255.0;
    while h > near_zero {
        h *= 0.9170040432046712;
        ts.push(h / (1.0 + h));
    }
    ts.extend((1..256).map(|i| f64::from(i) / 256.0));
    let h_max = (1.0 / (d_min.max(f64::MIN_POSITIVE) * 1e-4)).clamp(1024.0, 1e8);
    let mut h = 255.0 * 1.189207115002721;
    while h < h_max {
        ts.push(h / (1.0 + h));
        h *= 1.189207115002721;
    }
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|p, prev| *p - *prev <= 1e-12 * p.min(1.0 - *prev));
    ts
}

fn dense_grid(d_min: f64) -> Vec<f64> {
    let h_min = d_min / 32.0;
    let h_max = 1e6;
    let steps = (24.0 * (h_max / h_min).log2()).ceil() as usize;
    let mut ts: Vec<_> = (0..=256).map(|i| f64::from(i) / 256.0).collect();
    ts.extend((0..=steps).map(|i| {
        let h = h_min * (h_max / h_min).powf(i as f64 / steps as f64);
        h / (1.0 + h)
    }));
    ts.sort_by(f64::total_cmp);
    ts.dedup();
    ts
}

fn legacy_midpoints(points: &[(f64, usize)], b: usize, level: f64) -> Vec<f64> {
    let alpha = 1.0 - level;
    let p = |i: usize| (points[i].1 + 1) as f64 / (b + 1) as f64;
    points
        .windows(2)
        .enumerate()
        .filter_map(|(i, w)| {
            let [(lo, c_lo), (hi, c_hi)] = [w[0], w[1]];
            let edge_scale = lo.min(1.0 - hi);
            let min_width = if edge_scale > 0.0 {
                1e-4 * edge_scale
            } else {
                1e-12 * hi.min(1.0 - lo).max(f64::MIN_POSITIVE)
            };
            let accepted = accept_halflife_level(c_lo, b, level);
            if hi - lo <= min_width || accepted != accept_halflife_level(c_hi, b, level) {
                return None;
            }
            let interior = i > 0 && i + 2 < points.len();
            let refine = if accepted {
                p(i).min(p(i + 1)) <= (alpha * 6.0).max(alpha + 0.05)
                    || (interior && p(i) < p(i - 1) && p(i + 1) < p(i + 2))
            } else {
                p(i).max(p(i + 1)) >= 0.2 * alpha
                    || (interior && p(i) > p(i - 1) && p(i + 1) > p(i + 2))
            };
            refine.then_some((lo + hi) / 2.0)
        })
        .collect()
}

struct Replay {
    probes: Vec<(f64, usize)>,
    components: Vec<[f64; 2]>,
    brackets: Vec<[f64; 2]>,
    evaluations: usize,
    seconds: f64,
}

fn replay(req: &SpurHalfLifeRequest<'_>, d_min: f64, legacy: bool) -> Replay {
    let t0 = Instant::now();
    let mut prep = PreparedHalfLife::prepare(
        req.coords, req.n, req.d, req.metric, req.y, req.draws, req.q,
    )
    .unwrap();
    let HalfLifeDraws::Seeded { b, .. } = req.draws else {
        unreachable!()
    };
    let accept = |c| accept_halflife_level(c, b, req.level);
    let mut eval = |ts: &[f64]| {
        let hs: Vec<_> = ts.iter().map(|&t| t / (1.0 - t)).collect();
        prep.evaluate_h_batch(&hs).unwrap()
    };

    let ts = if legacy {
        legacy_grid(d_min)
    } else {
        dense_grid(d_min)
    };
    let mut probes: Vec<_> = ts.iter().copied().zip(eval(&ts)).collect();
    if legacy {
        for _ in 0..3 {
            let mids = legacy_midpoints(&probes, b, req.level);
            if mids.is_empty() {
                break;
            }
            probes.extend(mids.iter().copied().zip(eval(&mids)));
            probes.sort_by(|a, b| a.0.total_cmp(&b.0));
            probes.dedup_by(|p, prev| p.0 - prev.0 <= 1e-12 * p.0.min(1.0 - prev.0));
        }
    }

    let mut transitions: Vec<_> = probes
        .windows(2)
        .filter_map(|w| {
            let ((lo, left), (hi, right)) = (w[0], w[1]);
            (accept(left) != accept(right)).then_some((
                [lo, hi],
                accept(left),
                if legacy {
                    (1e-5 * (hi - lo)).min(1e-7)
                } else {
                    0.0
                },
            ))
        })
        .collect();
    // The legacy stopping test is bracket-width based. The dense schedule runs 24 steps.
    for _ in 0..if legacy { usize::MAX } else { 24 } {
        let active = |lo: f64, hi: f64, tolerance: f64| hi - lo > tolerance;
        let mids: Vec<_> = transitions
            .iter()
            .filter_map(|&([lo, hi], _, tolerance)| {
                active(lo, hi, tolerance).then_some((lo + hi) / 2.0)
            })
            .collect();
        if mids.is_empty() {
            break;
        }
        for ((bounds, left, _), (t, count)) in transitions
            .iter_mut()
            .filter(|(bounds, _, tol)| active(bounds[0], bounds[1], *tol))
            .zip(mids.iter().copied().zip(eval(&mids)))
        {
            bounds[usize::from(accept(count) != *left)] = t;
        }
    }
    let mut components = Vec::new();
    let mut start = 0.0;
    for &([lo, hi], left, _) in &transitions {
        if left {
            components.push([start, hi]);
        } else {
            start = lo;
        }
    }
    if accept(probes.last().unwrap().1) {
        components.push([start, 1.0]);
    }

    Replay {
        probes,
        components,
        brackets: transitions
            .into_iter()
            .map(|(bounds, _, _)| bounds)
            .collect(),
        evaluations: prep.evaluations_performed(),
        seconds: t0.elapsed().as_secs_f64(),
    }
}
