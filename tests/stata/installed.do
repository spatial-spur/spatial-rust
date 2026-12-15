clear all
set more off
args package plus
sysdir set PLUS "`plus'"
net install spatial_spur, from("`package'") replace

mata:
void spatial_spur_test_weights() {
  real matrix X, W, V
  real colvector y
  real rowvector s
  X = st_data(., "x"), J(st_nobs(),1,1)
  y = st_data(., st_local("epsilon"))
  W = st_matrix("W")
  W = W[,2..cols(W)]
  V = W' * ((X :* y) * invsym(quadcross(X,X)))
  s = sqrt(st_nobs()/st_numscalar("n_q")) :* sqrt(colsum(V:^2))
  assert(max(abs(s' - st_matrix("table")[,2])) < 1e-10)
}
end
set obs 96
set seed 9082
gen double s_1 = runiform()
gen double s_2 = runiform()
gen int g = mod(_n, 8)
gen int h = ceil(_n/16)
gen double z = rnormal()
gen double x = z + rnormal()
gen double y = x + rnormal() + g + h
gen byte h_yy = 7
set varabbrev on

local state `"`c(rngstate)'"'
spurtest i0 y, q(4) nrep(200) backend(rust)
assert "`r(backend)'" == "rust"
assert "`r(calibration_status)'" != ""
assert "`r(tuning_status)'" != ""
assert `"`c(rngstate)'"' == `"`state'"'
spurtest i0 y, q(4) nrep(80) nrep_tune(25) seed(3000000000) backend(rust)
assert r(tuning_draws) == 25
assert `"`c(rngstate)'"' == `"`state'"'

// Rank-tolerant residual SPUR with collinear and zero regressors
preserve
gen double x_alias = 2.5 * x
gen double x_zero = 0
spurtest i0resid y x, q(4) nrep(80) nrep_tune(25) seed(7) backend(rust) nthreads(1)
scalar _lr_ref = r(teststat)
scalar _p_ref = r(p)
spurtest i0resid y x x_alias x_zero, q(4) nrep(80) nrep_tune(25) seed(7) backend(rust) nthreads(1)
assert abs(r(teststat) - scalar(_lr_ref)) < 1e-11
assert abs(r(p) - scalar(_p_ref)) < 1e-12
// Collinear design with k_x > N - q (true rank = 2 << N - q) still succeeds
forvalues j = 1/10 {
    gen double x_dup`j' = `j' * x
}
spurtest i0resid y x x_dup1-x_dup10 if _n <= 12, q(4) nrep(80) nrep_tune(25) seed(7) backend(rust) nthreads(1)
scalar _lr_w12 = r(teststat)
spurtest i0resid y x if _n <= 12, q(4) nrep(80) nrep_tune(25) seed(7) backend(rust) nthreads(1)
assert abs(r(teststat) - scalar(_lr_w12)) < 1e-11
restore
tempfile draw_inf draw_tune
mata:
    _fh = fopen(st_local("draw_inf"), "w")
    for (_i = 1; _i <= 4 * 20; _i++) fwrite(_fh, char(0) + char(0) + char(0) + char(0) + char(0) + char(0) + char(240) + char(63))
    fclose(_fh)
    _fh = fopen(st_local("draw_tune"), "w")
    _blk = J(1, 1000, char(0) + char(0) + char(0) + char(0) + char(0) + char(0) + char(240) + char(63))
    _s = ""
    for (_j = 1; _j <= 1000; _j++) _s = _s + _blk[1, _j]
    for (_k = 1; _k <= 400; _k++) fwrite(_fh, _s)
    fclose(_fh)
    rmexternal("_fh"); rmexternal("_i"); rmexternal("_blk"); rmexternal("_s"); rmexternal("_j"); rmexternal("_k")
end
spurtest i0 y, q(4) nrep(20) drawfile("`draw_inf'") tunefile("`draw_tune'") backend(rust) nthreads(1)
assert r(tuning_draws) == 100000
spur y x, q(4) nrep(20) drawfile("`draw_inf'") tunefile("`draw_tune'") replace backend(rust) nthreads(1)
assert r(tuning_draws) == 100000
spurhalflife y, q(4) nrep(200) h0(0.25) backend(rust) nthreads(1)
assert inrange(r(p), 0, 1)
assert "`r(bypass_reason)'" != ""
assert `"`c(rngstate)'"' == `"`state'"'
spurhalflife y, q(4) nrep(200) h0(inf) backend(rust) nthreads(1)
assert r(t0) == 1
assert "`r(bypass_reason)'" != ""
gen double const = 1
capture quietly spurtest i0 const, q(4) nrep(200)
assert _rc == 198
assert `"`c(rngstate)'"' == `"`state'"'
drop const
spurhalflife y, q(4) nrep(200) normdist backend(rust) nthreads(1)
assert r(normdist) == 1
assert r(n_components) > 0
assert "`r(distance_units)'" == "input_units"
assert "`r(status)'" != ""
assert `"`c(rngstate)'"' == `"`state'"'

scalar _native_tr_rank = 4123
scalar _native_tr_iso_cnt = 5123
scalar _native_pipe_rank = 6123
spurtransform y, prefix(h_) replace transformation(nn) nthreads(1)
assert r(isolated_count) == 0
assert scalar(_native_tr_rank) == 4123 & scalar(_native_tr_iso_cnt) == 5123
assert h_yy == 7
assert !missing(h_y)
spur y x, q(4) nrep(200) replace avc(.999) nthreads(1)
assert r(whitening_rank) > 1
assert scalar(_native_pipe_rank) == 6123
assert !missing(h_x)
quietly datasignature
local before = r(datasignature)
capture quietly spur y x, q(4) nrep(200) replace avc(1.0) nthreads(1)
assert _rc == 198
quietly datasignature
assert "`r(datasignature)'" == "`before'"
assert `"`c(rngstate)'"' == `"`state'"'
gen double abcdefghijklmnopqrstuvwxyzabcdef = y
quietly datasignature
local before = r(datasignature)
capture quietly spurtransform y abcdefghijklmnopqrstuvwxyzabcdef, prefix(h_) replace transformation(nn)
assert _rc == 198
quietly datasignature
assert "`r(datasignature)'" == "`before'"

quietly regress y x
spur y x, q(4) nrep(200) replace cvs nthreads(1)
assert "`e(cmd)'" == "regress"
assert "`r(backend)'" == "rust"
assert colsof(r(levels_scpcstats)) == 6
assert rowsof(r(levels_scpcstats)) == 2
assert rowsof(r(transformed_scpcstats)) == 1
assert !missing(h_x)
assert h_yy == 7
assert `"`c(rngstate)'"' == `"`state'"'

quietly regress y x
preserve
quietly replace y = y + 1
capture quietly scpc
assert _rc == 198
restore

quietly regress y x
preserve
tempvar u_orig
quietly predict double `u_orig', residuals
quietly replace y = _b[_cons] + _b[x] * x + `u_orig'[cond(mod(_n,2)==1, _n+1, _n-1)]
capture quietly scpc
assert _rc != 0
restore

preserve
gen double y_tiny = 1e-12 * y
quietly regress y_tiny x
tempvar u_tiny
quietly predict double `u_tiny', residuals
quietly replace y_tiny = _b[_cons] + _b[x] * x + `u_tiny'[cond(mod(_n,2)==1, _n+1, _n-1)]
capture quietly scpc, uncond nthreads(1)
assert _rc != 0
restore

foreach offset in 1e11 1e13 {
    preserve
    gen double y_big = `offset' + y
    quietly regress y_big x
    scpc, uncond nthreads(1)
    restore
}

foreach offset in 1e11 1e13 {
    preserve
    gen double y_areg_big = `offset' + y
    quietly areg y_areg_big x, absorb(g)
    scpc, uncond nthreads(1)
    restore
}

preserve
gen double y_areg_fe_big = 1e5 + g * 1e5 + y
quietly areg y_areg_fe_big x, absorb(g)
scpc, uncond nthreads(1)
restore

quietly areg y x, absorb(g)
capture quietly scpc
assert _rc == 198
quietly scpc, uncond nthreads(1)
assert abs(e(calibration_residual)) < 1e-12
assert abs(e(calibration_achieved_avc) - e(avc) - e(calibration_residual)) < 1e-14
assert !missing(e(calibration_iterations)) & e(calibration_iterations) > 0
assert e(calibration_iterations) == floor(e(calibration_iterations))
assert "`e(calibration_criterion)'" != ""
matrix cal_bracket = e(calibration_bracket_norm)
assert inrange(e(c0)*e(diameter), cal_bracket[1,1] - 1e-12, cal_bracket[1,2] + 1e-12)
matrix slopes = e(scpcstats)
matrix slopes_cv = e(critical_95)
quietly regress y x i.g
quietly scpc, uncond k(1) nthreads(1)
matrix dummy = e(scpcstats)
assert mreldif(dummy, slopes) < 1e-11
assert mreldif(e(critical_95), slopes_cv) < 1e-11

capture quietly areg y x, absorb(g h)
if !_rc {
    capture quietly scpc, uncond
    assert _rc == 198
}
capture quietly ivregress 2sls y (x=z), absorb(g)
if !_rc {
    capture quietly scpc, uncond
    assert _rc == 198
}
quietly ivregress 2sls y (x=z)
quietly scpc, cvs nthreads(1)
assert "`e(inference)'" == "conditional_2sls"
assert "`e(calibration_status)'" != ""
assert "`e(distance_units)'" != ""
assert "`e(rate_units)'" != ""
matrix iv = e(scpcstats)
assert abs(iv[1,1] - _b[x]) < 1e-14

quietly regress y x
quietly scpc, method(nystrom) landmarks(52) samples(4) seed(7) weights nthreads(1)
assert "`e(method)'" == "nystrom"
assert e(seed) == 7
assert rowsof(e(W)) == _N
assert colsof(e(W)) == e(q) + 1
matrix W = e(W)
matrix b = e(b)
matrix table = e(scpcstats)
scalar n_q = e(q)
tempvar epsilon
quietly predict double `epsilon', residuals
mata: spatial_spur_test_weights()
drop `epsilon'

preserve
replace s_1 = g / 8
replace s_2 = g^2 / 64
quietly regress y x if _n > 2
quietly scpc, cluster(g) uncond weights nthreads(1)
assert rowsof(e(W)) == 8
assert colsof(e(W)) == e(q) + 1
tempname representatives
matrix `representatives' = e(site_rows)
mata: assert(all(st_matrix("`representatives'") :== (8, 9, 10, 3, 4, 5, 6, 7)))
restore

preserve
clear
set obs 17
gen double s_1 = 0
gen double s_2 = -120 + (_n-1)/4
gen double y = _n
spurtransform y, prefix(h_) transformation(nn) latlong nthreads(1)
assert h_y == 0 if inrange(_n,2,16)
assert h_y == -1 if _n == 1
assert h_y == 1 if _n == 17
replace y = 1e12
spurtransform y, prefix(h_) transformation(iso) latlong radius(1000000) nthreads(1) replace
assert h_y == 0
restore

scpc, capabilities
assert "`r(specification)'" == "0.9.0"
assert "`r(profile)'" == "spatial-spur-finite-mesh-0.9.0"
assert "`r(rng_id)'" != ""
assert "`r(backend)'" == "rust"

spurhalflife y, q(4) nrep(200) normdist backend(rust) nthreads(1)
matrix comp_norm = r(components)
matrix tr_norm = r(trace)
assert rowsof(tr_norm) >= 20
assert colsof(tr_norm) == 8
capture confirm matrix r(brackets)
if !_rc assert colsof(r(brackets)) == 10
local max_d = r(max_dist)
spurhalflife y, q(4) nrep(200) backend(rust) nthreads(1)
assert r(normdist) == 0
assert r(n_components) > 0
matrix comp_raw = r(components)
matrix comp_scaled = comp_norm * `max_d'
assert mreldif(comp_raw, comp_scaled) < 1e-12

mata: mata clear
mata: _sp_fd = 12345
mata: __000000 = 123; __000001 = 198
mata: st_local("mata_globals", invtokens(direxternal("*")'))
spurtest i0 y, q(4) nrep(200) backend(rust) nthreads(1)
matrix m_i0 = r(mesh)
matrix t_i0 = r(tuning_evaluations)
matrix cv_i0 = r(cv)
assert rowsof(m_i0) >= 2 & colsof(m_i0) == 9
local mesh_columns : colnames m_i0
assert "`mesh_columns'" == "c_norm c_phys achieved_avc exceedance_count p exact_limit cv01 cv05 cv10"
assert rowsof(t_i0) >= 2 & colsof(t_i0) == 2
assert inrange(r(worst_mesh_index), 1, rowsof(m_i0))
assert m_i0[r(worst_mesh_index), 4] == r(exceedance_count)
mata: assert(max(abs(colmax(st_matrix("m_i0")[,7..9])' - st_matrix("cv_i0"))) < 1e-12)
mata: assert(invtokens(direxternal("*")') == st_local("mata_globals"))

preserve
clear
set obs 3
gen double s_1 = cond(_n == 1, 0, cond(_n == 2, 1, 0.5))
gen double s_2 = cond(_n == 3, sqrt(3) / 2, 0)
gen double y = _n
quietly spurtest i0 y, q(2) nrep(99) nthreads(1)
assert r(p) == 1 & missing(r(exceedance_count))
mata: assert(length(st_matrix("r(mesh)")) == 0)
restore

tempfile truncated_mesh
tempname bad_file bad_matrix
file open `bad_file' using "`truncated_mesh'", write binary
file write `bad_file' %8z (1) %8z (2)
file close `bad_file'
capture _spatial_spur loadmat, matrix(`bad_matrix') file("`truncated_mesh'")
assert _rc != 0
mata: assert(invtokens(direxternal("*")') == st_local("mata_globals"))
mata: assert(__000000 == 123 & __000001 == 198)
mata: rmexternal("__000000"); rmexternal("__000001")

preserve
clear
set obs 48
gen double s_1 = ((_n - 1) / 47 * 2 - 1) * 4e307
gen double u = (_n - 1) / 47
gen double y = sin(u * 10)
spurhalflife y, q(8) nrep(4999) level(85) normdist backend(rust) nthreads(1)
assert !missing(r(ci_u)) & r(upper_bound_is_inf) == 0
local adv_norm = r(advisory_flags)
spurhalflife y, q(8) nrep(4999) level(85) backend(rust) nthreads(1)
assert missing(r(ci_u)) & r(upper_bound_is_inf) == 1 & r(exact_inf_accepted) == 0
assert r(advisory_flags) > `adv_norm'
assert rowsof(r(brackets)) >= 1 & colsof(r(brackets)) == 10
restore
spurhalflife y, q(4) nrep(200) backend(rust) nthreads(1)
quietly regress y x
scpc, cvs method(nystrom) landmarks(52) samples(4) seed(7) weights nthreads(1)
mata: assert(_sp_fd == 12345)
mata: mata drop _sp_fd
assert colsof(e(scpccvs)) == 4
assert e(seed) == 7
scpc, method(exact) nthreads(1)
assert "`e(cmd)'" == "regress"
capture confirm matrix e(scpccvs)
assert _rc != 0
capture confirm matrix e(W)
assert _rc != 0
capture confirm scalar e(seed)
assert _rc != 0

preserve
gen str4 sg = string(g)
quietly areg y x, absorb(g)
quietly scpc, uncond nthreads(1)
matrix slopes_num = e(scpcstats)
quietly areg y x, absorb(sg)
quietly scpc, uncond nthreads(1)
matrix slopes_str = e(scpcstats)
assert mreldif(slopes_num, slopes_str) < 1e-12
restore

preserve
replace g = . in 1/3
capture quietly spurtransform y in 1/3, prefix(cl_) transformation(cluster) clustvar(g) replace
assert _rc == 2001
// Transform sample expressions can observe the metadata in r().
capture quietly spurtransform y x if missing(r(specification)) in 2/10, ///
    prefix(empty_) transformation(nn) separately nthreads(1)
assert _rc == 2001
restore

spurtransform y, prefix(h_) replace transformation(lbmgls) latlong nthreads(1)
assert r(whitening_rank) > 1
assert "`r(distance_units)'" == "meters"
preserve
clear
set obs 3
gen double s_1 = 0
replace s_1 = 1 in 2
replace s_1 = 17/8 in 3
replace s_1 = s_1 + 1e15
gen double y = 0
replace y = 1 in 2
replace y = 4 in 3
spurtransform y, prefix(h_) transformation(nn) nthreads(1)
assert h_y[1] == -1 & h_y[2] == 1 & h_y[3] == 3
restore

capture quietly spur y x, q(4) nrep(200) replace method(bogus)
assert _rc == 198

// SVP stability test (svptest) and variation scale (svpscale)
local rng_before "`c(rngstate)'"
quietly regress y x z
matrix orig_b = e(b)
svptest, q(6) nthreads(1)
assert "`e(cmd)'" == "regress"
assert mreldif(e(b), orig_b) == 0
assert r(q) == 6 & r(q_auto) == 0
assert rowsof(r(stats)) == 3 & colsof(r(stats)) == 7
assert rowsof(r(eigenvalues)) == 6 & colsof(r(eigenvalues)) == 1
assert "`c(rngstate)'" == "`rng_before'"

svptest, k(2) nthreads(1)
assert r(q_auto) == 1 & inrange(r(q), 2, 50)
assert rowsof(r(stats)) == 2
assert rowsof(r(q_search)) >= 2 & colsof(r(q_search)) == 2

svpscale, k(2) q(6) nrep(5000) seed(42) refdist(2) nthreads(1)
assert "`e(cmd)'" == "regress"
assert r(q) == 6 & r(converged) == 1
assert r(seed) == 42 & r(nrep) == 5000 & r(max_iter) == 200
assert "`c(rngstate)'" == "`rng_before'"
matrix svp_stats1 = r(stats)
matrix svp_mult = r(multipliers)
assert rowsof(svp_mult) == 1 & colsof(svp_mult) == 100
assert abs(svp_stats1[1, 3] - svp_stats1[1, 1] * sqrt(2 / r(diameter))) < 1e-12
svpscale, k(2) q(6) multipliers(svp_mult) refdist(2) nthreads(1)
assert mreldif(r(stats), svp_stats1) < 1e-12
assert r(iterations) == 0 & missing(r(max_constraint_violation))
assert missing(r(seed))

// Auto-q, Nystrom, and unconverged warning in svpscale
svpscale, k(1) nrep(600) seed(42) nthreads(1)
assert r(q_auto) == 1 & inrange(r(q), 2, 50)
svpscale, k(1) q(5) method(nystrom) landmarks(40) samples(4) largenseed(7) nrep(600) nthreads(1)
assert "`r(method)'" == "nystrom" & r(landmarks) == 40
svpscale, k(1) q(5) nrep(500) maxiter(1) nthreads(1)
assert r(converged) == 0

// Clustered, Nystrom, areg (matching dummy OLS), and 2SLS coverage for svptest / svpscale
preserve
replace s_1 = g / 8
replace s_2 = g^2 / 64
quietly regress y x
quietly svptest, cluster(g) q(4) nthreads(1)
assert r(n_sites) == 8 & r(q) == 4
restore

quietly regress y x
quietly svptest, method(nystrom) landmarks(40) samples(4) seed(7) q(5) nthreads(1)
assert "`r(method)'" == "nystrom" & r(landmarks) == 40

preserve
quietly egen double _mx = mean(x), by(g)
quietly egen double _mz = mean(z), by(g)
quietly gen double x_w = x - _mx
quietly gen double z_w = z - _mz
quietly regress y x_w z_w i.g
svptest, k(2) q(4) nthreads(1)
matrix dum_svp = r(stats)
restore
quietly areg y x z, absorb(g)
svptest, q(4) nthreads(1)
assert rowsof(r(stats)) == 2 & "`r(estimator)'" == "ols"
assert mreldif(r(stats), dum_svp) < 1e-10
svpscale, q(4) nrep(1500) seed(7) nthreads(1)
assert rowsof(r(stats)) == 2

quietly ivregress 2sls y (x = z)
svptest, q(4) nthreads(1)
assert "`r(estimator)'" == "2sls" & rowsof(r(stats)) == 2
svpscale, q(4) nrep(1500) seed(7) nthreads(1)
assert "`r(estimator)'" == "2sls" & rowsof(r(stats)) == 2

// Posting a fitted model preserves the selected sample, design and IV score directions.
preserve
gen double fit_w = 1 + g
quietly areg y x [aw=fit_w], absorb(g)
capture quietly scpc, uncond
assert _rc == 198
foreach kind in ols wls iv {
    local postopts
    if "`kind'" == "iv" {
        quietly ivregress 2sls y (x = z) if _n > 4
        local postopts endogenous(x) instruments(z)
    }
    else if "`kind'" == "wls" {
        quietly regress y x if _n > 4 [aw=fit_w]
        local postopts weights(fit_w)
    }
    else quietly regress y x if _n > 4
    matrix fitted_b = e(b)
    quietly predict double fit_u if e(sample), residuals
    quietly scpc, nthreads(1)
    matrix direct_scpc = e(scpcstats)
    matrix direct_cv = e(critical_95)
    if "`kind'" != "wls" {
        quietly svptest, q(4) nthreads(1)
        matrix direct_svp = r(stats)
    }
    spatial_fit if e(sample), coefficients(fitted_b) residuals(fit_u) `postopts'
    quietly scpc, nthreads(1)
    assert "`e(cmd)'" == "spatial_fit" & e(N) == _N - 4
    assert mreldif(direct_scpc, e(scpcstats)) < 1e-10
    assert mreldif(direct_cv, e(critical_95)) < 1e-10
    if "`kind'" != "wls" {
        quietly svptest, q(4) nthreads(1)
        assert mreldif(direct_svp, r(stats)) < 1e-10
    }
    else {
        capture quietly svptest, q(4) nthreads(1)
        assert _rc == 198
    }
    capture spatial_fit, coefficients(fitted_b) residuals(fit_u) `postopts'
    assert _rc == 198
    quietly replace fit_u = fit_u + 1 in 10
    capture quietly scpc, nthreads(1)
    assert _rc != 0
    drop fit_u
}
capture spatial_fit, coefficients(fitted_b) residuals(y) weights(fit_w) endogenous(x) instruments(z)
assert _rc == 198
replace fit_w = 0 in 1
capture spatial_fit, coefficients(fitted_b) residuals(y) weights(fit_w)
assert _rc == 198
matrix wrong_order = (1,2,3)
matrix colnames wrong_order = g x _cons
capture spatial_fit, coefficients(wrong_order) residuals(y) endogenous(x) instruments(z)
assert _rc == 198
// Reject malformed declarations before replacing active estimates.
quietly regress y g x
matrix bad_b = e(b)
matrix coleq bad_b = first second second
capture spatial_fit, coefficients(bad_b) residuals(y)
assert _rc == 198 & "`e(cmd)'" == "regress"
matrix bad_b = e(b)
capture spatial_fit, coefficients(bad_b) residuals(y) endogenous(g x) instruments(z z)
assert _rc == 198 & "`e(cmd)'" == "regress"
matrix colnames bad_b = g _cons x
capture spatial_fit, coefficients(bad_b) residuals(y)
assert _rc == 198 & "`e(cmd)'" == "regress"
quietly regress y x
quietly scpc, nthreads(1)
matrix raw_stats = e(scpcstats)
gen double huge_x = x * 1e170
quietly predict double raw_u, residuals
matrix huge_b = (_b[x] / 1e170, _b[_cons])
matrix colnames huge_b = huge_x _cons
spatial_fit, coefficients(huge_b) residuals(raw_u)
quietly scpc, nthreads(1)
matrix scaled_stats = e(scpcstats)
assert reldif(scaled_stats[1,2] * 1e170, raw_stats[1,2]) < 1e-10
quietly regress y x
matrix small_b = 1e-12 * e(b)
matrix coleq small_b = outcome outcome
quietly predict double fit_u, residuals
quietly replace fit_u = 1e-12 * fit_u
spatial_fit, coefficients(small_b) residuals(fit_u)
quietly scpc, nthreads(1)
quietly replace fit_u = fit_u * 2
capture quietly scpc, nthreads(1)
assert _rc == 198
capture quietly svptest, q(4) nthreads(1)
assert _rc == 198
assert `"`c(rngstate)'"' == `"`state'"'
restore

// Native WLS SCPC: aweight and pweight, both/raw/precision, w=1 == OLS, fweight rejected.
preserve
gen double w_const = 3.25
gen double w_var = exp(-1.2 + 3.0 * (_n - 1) / (_N - 1))
quietly regress y x
quietly scpc, cvs nthreads(1)
matrix ols_ref = e(scpcstats)
capture quietly scpc, wbenchmark(raw) nthreads(1)
assert _rc == 198
quietly regress y x [aw=w_const]
quietly scpc, cvs nthreads(1)
assert "`e(inference)'" == "conditional_wls" & "`e(weight_benchmark)'" == "both"
assert mreldif(e(scpcstats), ols_ref) < 1e-10
quietly regress y x [aw=w_var]
quietly scpc, cvs nthreads(1)
matrix wls_both = e(scpcstats)
matrix wls_c95_both = e(critical_95)
quietly scpc, cvs wbenchmark(raw) nthreads(1)
matrix wls_raw = e(scpcstats)
matrix wls_c95_raw = e(critical_95)
quietly scpc, cvs wbenchmark(precision) nthreads(1)
matrix wls_prec = e(scpcstats)
matrix wls_c95_prec = e(critical_95)
assert abs(wls_both[1, 4] - max(wls_raw[1, 4], wls_prec[1, 4])) < 1e-12
assert abs(wls_both[2, 4] - max(wls_raw[2, 4], wls_prec[2, 4])) < 1e-12
assert abs(wls_c95_both[1, 1] - max(wls_c95_raw[1, 1], wls_c95_prec[1, 1])) < 1e-12
quietly regress y x [pw=w_var]
quietly scpc, cvs nthreads(1)
assert "`e(inference)'" == "conditional_wls" & "`e(weight_benchmark)'" == "both"
assert mreldif(e(scpcstats), wls_both) < 1e-10
quietly scpc, uncond nthreads(1)
assert "`e(inference)'" == "unconditional" & "`e(weight_benchmark)'" == ""
capture quietly scpc, uncond wbenchmark(raw) nthreads(1)
assert _rc == 198
// Rescaling fitted slope units preserves WLS inference; stale mutated weights fail normal equations.
gen double x_scaled = x * 1e12
quietly regress y x_scaled [aw=w_var]
quietly scpc, cvs nthreads(1)
matrix wls_scaled = e(scpcstats)
assert abs(wls_scaled[1, 3] - wls_both[1, 3]) < 1e-10 & abs(wls_scaled[1, 4] - wls_both[1, 4]) < 1e-10
// Perturb weights while preserving weighted mean and e(rss) so the Rust weighted normal-equation check rejects.
tempvar r_w
quietly predict double `r_w' if e(sample), residuals
scalar _r1 = `r_w'[1]^2
scalar _r2 = `r_w'[2]^2
scalar _r3 = `r_w'[3]^2
scalar _d1 = _r2 - _r3
scalar _d2 = _r3 - _r1
scalar _d3 = _r1 - _r2
scalar _step = 0.25 * min(w_var[1], w_var[2], w_var[3]) / max(abs(_d1), abs(_d2), abs(_d3))
replace w_var = w_var + _step * _d1 in 1
replace w_var = w_var + _step * _d2 in 2
replace w_var = w_var + _step * _d3 in 3
capture quietly scpc, nthreads(1)
assert _rc != 0
gen int fw = 1 + mod(_n, 3)
quietly regress y x [fw=fw]
capture quietly scpc, nthreads(1)
assert _rc == 198
// H2: Non-variable weight expressions (including wildcard-like multiplication) are rejected without mutating c(rngstate).
gen double w_var2 = cond(_n <= 4, 100, 1)
quietly regress y x [aw=w_var*2]
capture quietly scpc, nthreads(1)
assert _rc == 198
quietly regress y x [pw=w_var*2]
capture quietly scpc, nthreads(1)
assert _rc == 198
quietly regress y x [aw=cond(_n<=4,100,1)]
capture quietly scpc, nthreads(1)
assert _rc == 198
quietly regress y x [aw=1+runiform()]
local rng_before `"`c(rngstate)'"'
capture quietly scpc, nthreads(1)
assert _rc == 198 & `"`c(rngstate)'"' == `"`rng_before'"'
// Clustered WLS with zero per-site residual sums rejects degenerate variance cleanly.
clear
set obs 40
gen int site = ceil(_n / 2)
gen double s_1 = site - 1
gen double y = cond(mod(_n, 2) == 1, 0, 2)
gen double w1 = 1
quietly regress y [aw=w1]
capture quietly scpc, cluster(site) nthreads(1)
assert _rc != 0
restore

// Site-clustered SPUR diagnostics and half-life (uniform 4x duplication & colocation relief).
preserve
clear
set seed 2027
set obs 24
gen int site = _n
gen double s_1 = runiform(0, 4)
gen double s_2 = runiform(0, 4)
gen double x = rnormal()
gen double y = rnormal()
quietly spurtest i0 y, q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
local ref_i0_stat = r(teststat)
local ref_i0_p = r(p)
quietly spurtest i1 y, q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
local ref_i1_stat = r(teststat)
quietly spurtest i0resid y x, q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
local ref_i0r_stat = r(teststat)
local ref_i0r_p = r(p)
quietly spurtest i1resid y x, q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
local ref_i1r_stat = r(teststat)
quietly spurhalflife y, q(4) nrep(120) seed(19) nthreads(1)
local ref_hl_l = r(ci_l)
local ref_hl_u = r(ci_u)
quietly spurhalflife y, h0(0.5) q(4) nrep(120) seed(19) nthreads(1)
local ref_pt_p = r(p)

expand 4
capture quietly spurtest i0resid y x, q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
assert _rc != 0

quietly spurtest i0 y, cluster(site) q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
assert abs(r(teststat) - `ref_i0_stat') < 1e-11 & abs(r(p) - `ref_i0_p') < 1e-12
assert r(n_obs) == 96 & r(n_sites) == 24 & "`r(spatial_cluster)'" == "site"
quietly spurtest i1 y, cluster(site) q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
assert abs(r(teststat) - `ref_i1_stat') < 1e-11 & r(n_obs) == 96 & r(n_sites) == 24
quietly spurtest i0resid y x, cluster(site) q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
assert abs(r(teststat) - `ref_i0r_stat') < 1e-11 & abs(r(p) - `ref_i0r_p') < 1e-12
assert r(n_obs) == 96 & r(n_sites) == 24 & "`r(spatial_cluster)'" == "site"
quietly spurtest i1resid y x, cluster(site) q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
assert abs(r(teststat) - `ref_i1r_stat') < 1e-11 & r(n_obs) == 96 & r(n_sites) == 24
quietly spurhalflife y, cluster(site) q(4) nrep(120) seed(19) nthreads(1)
assert r(n_obs) == 96 & r(n_sites) == 24 & "`r(spatial_cluster)'" == "site"
assert (missing(`ref_hl_l') & missing(r(ci_l))) | abs(r(ci_l) - `ref_hl_l') < 1e-12
assert (missing(`ref_hl_u') & missing(r(ci_u))) | abs(r(ci_u) - `ref_hl_u') < 1e-12
quietly spurhalflife y, h0(0.5) cluster(site) q(4) nrep(120) seed(19) nthreads(1)
assert abs(r(p) - `ref_pt_p') < 1e-12 & r(n_obs) == 96 & r(n_sites) == 24 & "`r(spatial_cluster)'" == "site"
quietly spurhalflife y, h0(inf) cluster(site) q(4) nrep(120) seed(19) nthreads(1)
assert r(n_obs) == 96 & r(n_sites) == 24 & r(t0) == 1

// String cluster(), if-sample filtering with missing cluster outside sample, and missing inside sample.
gen str8 cl_site = "site_" + string(site)
quietly spurtest i0 y, cluster(cl_site) q(4) nrep(120) nrep_tune(40) seed(19) nthreads(1)
assert abs(r(teststat) - `ref_i0_stat') < 1e-11 & "`r(spatial_cluster)'" == "cl_site"
replace cl_site = "" in 1
capture quietly spurtest i0 y, cluster(cl_site) q(4) nrep(60) nrep_tune(31) seed(19) nthreads(1)
assert _rc == 198
quietly spurtest i0 y if _n > 1, cluster(cl_site) q(4) nrep(60) nrep_tune(31) seed(19) nthreads(1)
assert r(n_obs) == 95 & r(n_sites) == 24

// Non-constant coordinates within cluster rejected; latlong ±180 seam canonicalized within cluster.
replace s_1 = s_1 + 0.25 in 25
capture quietly spurtest i0 y, cluster(site) q(4) nrep(60) nrep_tune(31) seed(19) nthreads(1)
assert _rc != 0
clear
set obs 36
gen int site = ceil(_n / 3)
gen double s_1 = -30 + (site - 1) * 5
gen double s_2 = -180 + (site - 1) * 30
replace s_2 = 180 in 2
gen double y = rnormal()
quietly spurtest i0 y, latlong cluster(site) q(4) nrep(60) nrep_tune(31) seed(7) nthreads(1)
assert r(n_obs) == 36 & r(n_sites) == 12
restore

di "Stata installed integration checks passed"
