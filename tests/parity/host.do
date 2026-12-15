clear all
set more off
args package plus
sysdir set PLUS "`plus'"
net install spatial_spur, from("`package'") replace
import delimited using "common.csv", asdouble clear
gen double s_1 = lat
gen double s_2 = lon
spur y x x2, q(6) nrep(400) drawfile("diagnostics.bin") latlong cvs backend(rust) nthreads(1)
assert "`r(backend)'" == "rust"

tempname stats levels adjusted cvlevels cvadjusted cvs_levels cvs_adjusted diagnostics cuts handles
matrix `levels' = r(levels_scpcstats)
matrix `adjusted' = r(transformed_scpcstats)
matrix `cvlevels' = r(levels_critical_95)
matrix `cvadjusted' = r(transformed_critical_95)
matrix `cvs_levels' = r(levels_scpccvs)
matrix `cvs_adjusted' = r(transformed_scpccvs)
matrix `diagnostics' = r(diagnostics)
matrix `cuts' = r(diagnostic_cutoffs)
local q_levels = r(levels_q)
local q_adjusted = r(transformed_q)
local n_common = r(n_obs)
postfile `stats' str20 case str9 stage str10 term int n int q double(coef se t p lo hi cv) using scpc-stata.dta
postfile `handles' str9 stage str10 term double(cv32 cv10 cv05 cv01) using cvs-stata.dta
forvalues j = 1/3 {
    local term : word `j' of x x2 _cons
    post `stats' ("common") ("levels") ("`term'") (`n_common') (`q_levels') ///
       (`levels'[`j',1]) (`levels'[`j',2]) (`levels'[`j',3]) (`levels'[`j',4]) ///
       (`levels'[`j',5]) (`levels'[`j',6]) (`cvlevels'[`j',1])
    post `handles' ("levels") ("`term'") ///
       (`cvs_levels'[`j',1]) (`cvs_levels'[`j',2]) (`cvs_levels'[`j',3]) (`cvs_levels'[`j',4])
}
forvalues j = 1/2 {
    local term : word `j' of x x2
    post `stats' ("common") ("adjusted") ("`term'") (`n_common') (`q_adjusted') ///
       (`adjusted'[`j',1]) (`adjusted'[`j',2]) (`adjusted'[`j',3]) (`adjusted'[`j',4]) ///
       (`adjusted'[`j',5]) (`adjusted'[`j',6]) (`cvadjusted'[`j',1])
    post `handles' ("adjusted") ("`term'") ///
       (`cvs_adjusted'[`j',1]) (`cvs_adjusted'[`j',2]) (`cvs_adjusted'[`j',3]) (`cvs_adjusted'[`j',4])
}
foreach case in nystrom_geo wls_indicators {
    if "`case'" == "nystrom_geo" {
        quietly regress y x x2
        quietly scpc, method(nystrom) landmarks(40) samples(4) seed(7) latlong backend(rust) nthreads(1)
    }
    else {
        quietly regress y x x2 i.g i.h [aw=wt]
        quietly scpc, k(2) wbenchmark(precision) latlong backend(rust) nthreads(1)
    }
    matrix `levels' = e(scpcstats)
    matrix `cvlevels' = e(critical_95)
    local terms : rownames `levels'
    forvalues j = 1/`=rowsof(`levels')' {
        local term : word `j' of `terms'
        post `stats' ("`case'") ("levels") ("`term'") (e(n_obs)) (e(q)) ///
           (`levels'[`j',1]) (`levels'[`j',2]) (`levels'[`j',3]) (`levels'[`j',4]) ///
           (`levels'[`j',5]) (`levels'[`j',6]) (`cvlevels'[`j',1])
    }
}
postclose `handles'
postfile `handles' str20 test double(statistic p ha cv01 cv05 cv10) using diagnostics-stata.dta
local j = 0
foreach test in i0 i1 i0resid i1resid {
    local ++j
    post `handles' ("`test'") (`diagnostics'[`j',1]) (`diagnostics'[`j',2]) (`diagnostics'[`j',3]) ///
      (`cuts'[`j',1]) (`cuts'[`j',2]) (`cuts'[`j',3])
}

spur y x x2, q(6) nrep(400) nrep_tune(250) seed(42) latlong cvs replace backend(rust) nthreads(1)
matrix `levels' = r(levels_scpcstats)
matrix `adjusted' = r(transformed_scpcstats)
matrix `cvlevels' = r(levels_critical_95)
matrix `cvadjusted' = r(transformed_critical_95)
matrix `diagnostics' = r(diagnostics)
matrix `cuts' = r(diagnostic_cutoffs)
local q_levels = r(levels_q)
local q_adjusted = r(transformed_q)
local n_common = r(n_obs)
forvalues j = 1/3 {
    local term : word `j' of x x2 _cons
    post `stats' ("common_seeded") ("levels") ("`term'") (`n_common') (`q_levels') ///
       (`levels'[`j',1]) (`levels'[`j',2]) (`levels'[`j',3]) (`levels'[`j',4]) ///
       (`levels'[`j',5]) (`levels'[`j',6]) (`cvlevels'[`j',1])
}
forvalues j = 1/2 {
    local term : word `j' of x x2
    post `stats' ("common_seeded") ("adjusted") ("`term'") (`n_common') (`q_adjusted') ///
       (`adjusted'[`j',1]) (`adjusted'[`j',2]) (`adjusted'[`j',3]) (`adjusted'[`j',4]) ///
       (`adjusted'[`j',5]) (`adjusted'[`j',6]) (`cvadjusted'[`j',1])
}
local j = 0
foreach test in i0 i1 i0resid i1resid {
    local ++j
    post `handles' ("`test'_seeded") (`diagnostics'[`j',1]) (`diagnostics'[`j',2]) (`diagnostics'[`j',3]) ///
      (`cuts'[`j',1]) (`cuts'[`j',2]) (`cuts'[`j',3])
}
postclose `handles'

spurhalflife y, q(6) nrep(400) drawfile("halflife.bin") latlong normdist backend(rust) nthreads(1)
local components = r(n_components)
postfile `handles' double(lower upper) using halflife-stata.dta
if `components' > 0 {
    matrix bounds = r(components)
    forvalues i = 1/`components' {
        post `handles' (bounds[`i',1]) (bounds[`i',2])
    }
}
postclose `handles'

spurhalflife y, q(6) nrep(400) drawfile("halflife.bin") latlong backend(rust) nthreads(1)
local components_raw = r(n_components)
postfile `handles' double(lower upper) using halflife_raw-stata.dta
if `components_raw' > 0 {
    matrix bounds = r(components)
    forvalues i = 1/`components_raw' {
        post `handles' (bounds[`i',1]) (bounds[`i',2])
    }
}
postclose `handles'

spurhalflife y, q(6) nrep(400) seed(42) latlong normdist backend(rust) nthreads(1)
local components_s = r(n_components)
postfile `handles' double(lower upper) using halflife_seeded-stata.dta
if `components_s' > 0 {
    matrix bounds = r(components)
    forvalues i = 1/`components_s' {
        post `handles' (bounds[`i',1]) (bounds[`i',2])
    }
}
postclose `handles'

spurhalflife y, q(6) nrep(400) seed(42) h0(0.25) latlong normdist backend(rust) nthreads(1)
postfile `handles' double(p) using halflife_pt-stata.dta
post `handles' (r(p))
postclose `handles'

preserve
spurtransform y, prefix(h_) transformation(nn) latlong backend(rust) nthreads(1) replace
keep h_y
save tr_nn_stata.dta, replace
restore
preserve
spurtransform y, prefix(h_) transformation(iso) radius(500000) latlong backend(rust) nthreads(1) replace
keep h_y
save tr_iso_stata.dta, replace
restore

import delimited using "clustered.csv", asdouble clear
gen double s_1 = lat
gen double s_2 = lon
quietly regress y x
quietly scpc, cluster(cl) latlong backend(rust) nthreads(1)
matrix `levels' = e(scpcstats)
matrix `cvlevels' = e(critical_95)
forvalues j = 1/2 {
    local term : word `j' of x _cons
    post `stats' ("clustered") ("levels") ("`term'") (e(n_obs)) (e(q)) ///
      (`levels'[`j',1]) (`levels'[`j',2]) (`levels'[`j',3]) (`levels'[`j',4]) ///
      (`levels'[`j',5]) (`levels'[`j',6]) (`cvlevels'[`j',1])
}
preserve
spurtransform y, prefix(h_) transformation(cluster) clustvar(cl) backend(rust) nthreads(1)
keep h_y
save tr_cl_stata.dta, replace
restore
tempname svp_h svp_tbl sc_h mult_m
postfile `svp_h' str20 case str10 term int q double(statistic pvalue cv_10 cv_05 cv_01) using svptest-stata.dta
postfile `sc_h' str20 case str10 term int q double(kappa_unit kappa_phys sigma_delta_beta psi_hat) using svpscale-stata.dta

quietly svptest, cluster(cl) q(4) latlong backend(rust) nthreads(1)
matrix `svp_tbl' = r(stats)
local q_cl_val = r(q)
forvalues j = 1/2 {
    local term : word `j' of x _cons
    post `svp_h' ("clustered") ("`term'") (`q_cl_val') (`svp_tbl'[`j',1]) (`svp_tbl'[`j',2]) (`svp_tbl'[`j',3]) (`svp_tbl'[`j',4]) (`svp_tbl'[`j',5])
}
quietly svpscale, cluster(cl) q(4) seed(42) nrep(1500) latlong backend(rust) nthreads(1)
matrix `svp_tbl' = r(stats)
local q_cl_sc = r(q)
forvalues j = 1/2 {
    local term : word `j' of x _cons
    post `sc_h' ("clustered") ("`term'") (`q_cl_sc') (`svp_tbl'[`j',1]) (`svp_tbl'[`j',2]) (`svp_tbl'[`j',3]) (`svp_tbl'[`j',4])
}

import delimited using "common.csv", asdouble clear
gen double s_1 = lat
gen double s_2 = lon

quietly regress y x x2
quietly svptest, latlong backend(rust) nthreads(1)
matrix `svp_tbl' = r(stats)
local q_auto_val = r(q)
forvalues j = 1/3 {
    local term : word `j' of x x2 _cons
    post `svp_h' ("common_auto") ("`term'") (`q_auto_val') (`svp_tbl'[`j',1]) (`svp_tbl'[`j',2]) (`svp_tbl'[`j',3]) (`svp_tbl'[`j',4]) (`svp_tbl'[`j',5])
}
quietly svptest, q(6) latlong backend(rust) nthreads(1)
matrix `svp_tbl' = r(stats)
local q_fix_val = r(q)
forvalues j = 1/3 {
    local term : word `j' of x x2 _cons
    post `svp_h' ("common_q6") ("`term'") (`q_fix_val') (`svp_tbl'[`j',1]) (`svp_tbl'[`j',2]) (`svp_tbl'[`j',3]) (`svp_tbl'[`j',4]) (`svp_tbl'[`j',5])
}
quietly svptest, q(6) method(nystrom) landmarks(40) samples(4) seed(7) latlong backend(rust) nthreads(1)
matrix `svp_tbl' = r(stats)
local q_ny_val = r(q)
forvalues j = 1/3 {
    local term : word `j' of x x2 _cons
    post `svp_h' ("nystrom_geo") ("`term'") (`q_ny_val') (`svp_tbl'[`j',1]) (`svp_tbl'[`j',2]) (`svp_tbl'[`j',3]) (`svp_tbl'[`j',4]) (`svp_tbl'[`j',5])
}
postclose `svp_h'

quietly svpscale, q(6) seed(42) nrep(5000) refdist(1000000) latlong backend(rust) nthreads(1)
matrix `svp_tbl' = r(stats)
local q_sc_val = r(q)
matrix `mult_m' = r(multipliers)
forvalues j = 1/3 {
    local term : word `j' of x x2 _cons
    post `sc_h' ("common_q6") ("`term'") (`q_sc_val') (`svp_tbl'[`j',1]) (`svp_tbl'[`j',2]) (`svp_tbl'[`j',3]) (`svp_tbl'[`j',4])
}
quietly svpscale, q(6) seed(42) nrep(1500) refdist(1000000) method(nystrom) landmarks(40) samples(4) largenseed(7) latlong backend(rust) nthreads(1)
matrix `svp_tbl' = r(stats)
local q_ny_sc = r(q)
forvalues j = 1/3 {
    local term : word `j' of x x2 _cons
    post `sc_h' ("nystrom_geo") ("`term'") (`q_ny_sc') (`svp_tbl'[`j',1]) (`svp_tbl'[`j',2]) (`svp_tbl'[`j',3]) (`svp_tbl'[`j',4])
}
postclose `sc_h'
postfile `sc_h' double(m) using svpscale_mult-stata.dta
forvalues i = 1/100 {
    post `sc_h' (`mult_m'[1, `i'])
}
postclose `sc_h'

capture confirm file "chetty-cases.csv"
if !_rc {
    import delimited using "chetty-cases.csv", asdouble clear
    gen double s_1 = lat
    gen double s_2 = lon
    levelsof term, local(keys) clean
    foreach key of local keys {
        quietly regress y x if term == "`key'", nocons
        quietly scpc, latlong nthreads(1)
        matrix `levels' = e(scpcstats)
        matrix `cvlevels' = e(critical_95)
        post `stats' ("`key'") ("levels") ("x") (e(n_obs)) (e(q)) ///
          (`levels'[1,1]) (`levels'[1,2]) (`levels'[1,3]) (`levels'[1,4]) ///
          (`levels'[1,5]) (`levels'[1,6]) (`cvlevels'[1,1])
        quietly spurtransform y x if term == "`key'", prefix(h_) replace latlong nthreads(1)
        quietly regress h_y h_x if term == "`key'", nocons
        quietly scpc, latlong nthreads(1)
        matrix `adjusted' = e(scpcstats)
        matrix `cvadjusted' = e(critical_95)
        post `stats' ("`key'") ("adjusted") ("x") (e(n_obs)) (e(q)) ///
          (`adjusted'[1,1]) (`adjusted'[1,2]) (`adjusted'[1,3]) (`adjusted'[1,4]) ///
          (`adjusted'[1,5]) (`adjusted'[1,6]) (`cvadjusted'[1,1])
    }
}
postclose `stats'
di "Stata parity completed"
