*! Spatial coefficient variability test (Müller & Watson 2025)
program svptest, rclass sortpreserve
    version 16.0
    syntax , [K(integer -1) AVC(real .01) Q(integer -1) ALpha(real .05) LATlong ///
        EXACT APPROX METHOD(string) SEED(real 1) LANDmarks(integer 1000) ///
        SAMples(integer 20) TOLerance(real 1e-5) CLuster(varname) ///
        BACKend(string) NThreads(integer -1)]

    local estimator "`e(cmd)'"
    if !inlist("`estimator'", "regress", "areg", "ivregress") {
        di as error "svptest supports unweighted regress, one-way areg, and ivregress 2sls"
        exit 198
    }
    if "`e(wtype)'" != "" {
        di as error "svptest requires an unweighted fit"
        exit 198
    }
    if `"`e(offset)'"' != "" | `"`e(offset1)'"' != "" {
        di as error "svptest does not support regression offsets"
        exit 198
    }
    if "`estimator'" == "ivregress" {
        if "`e(absvar)'" != "" {
            di as error "svptest does not support ivregress with absorb()"
            exit 198
        }
        if "`e(estimator)'" != "2sls" {
            di as error "svptest supports ordinary ivregress 2sls"
            exit 198
        }
    }
    if "`estimator'" == "areg" {
        local fe "`e(absvar)'"
        local count : word count `fe'
        if `count' != 1 {
            di as error "svptest supports areg with one plain categorical absorb() variable"
            exit 198
        }
        capture confirm variable `fe', exact
        if _rc {
            di as error "svptest supports areg with one plain categorical absorb() variable"
            exit 198
        }
    }

    local method = lower(trim(`"`method'"'))
    if ("`exact'" != "" & "`approx'" != "") | ///
        ("`method'" != "" & ("`exact'" != "" | "`approx'" != "")) {
        di as error "Specify the geometry method once"
        exit 198
    }
    if "`exact'" != "" local method exact
    if "`approx'" != "" local method nystrom
    if "`method'" == "approx" local method nystrom
    if "`method'" == "" local method auto
    if !inlist("`method'", "auto", "exact", "nystrom") | `k' == 0 | `k' < -1 {
        di as error "Use method(auto), method(exact), or method(nystrom) and a positive k()"
        exit 198
    }
    if !(`avc' > 0 & `avc' < 1) {
        di as error "avc() must be strictly between 0 and 1"
        exit 198
    }
    if !(`alpha' > 0 & `alpha' < 1) {
        di as error "alpha() must be strictly between 0 and 1"
        exit 198
    }
    if `q' != -1 & `q' < 2 {
        di as error "q() must be an integer >= 2"
        exit 198
    }
    if !(`tolerance' > 0 & `tolerance' < .) | `landmarks' < 3 | `samples' < 1 {
        di as error "Require tolerance() > 0, landmarks() >= 3, and samples() >= 1"
        exit 198
    }
    if !inrange(`seed', 0, 4294967295) | `seed' != floor(`seed') {
        di as error "seed() must be an integer in [0, 2^32)"
        exit 198
    }

    _spatial_spur load, backend(`"`backend'"') nthreads(`nthreads')
    foreach key in provider specification rng_id {
        local `key' "`r(`key')'"
    }
    local profile_id "`r(profile)'"

    tempvar esample residual
    quietly gen byte `esample' = e(sample)
    _spatial_spur coords, sample(`esample') `latlong' minobs(3)
    local coords `r(coords)'
    local d = r(d)
    local n_sites = r(n)
    if "`cluster'" == "" {
        local cluster `e(clustvar)'
        if `: word count `cluster'' > 1 {
            di as error "Supply one actual spatial site identifier using cluster()"
            exit 198
        }
    }
    local groups
    if "`cluster'" != "" {
        tempvar group_id
        quietly count if `esample' & missing(`cluster')
        if r(N) {
            di as error "Cluster labels must be present for all fitted observations"
            exit 198
        }
        quietly egen long `group_id' = group(`cluster') if `esample'
        quietly summarize `group_id', meanonly
        local n_sites = r(max)
        local groups `group_id'
    }
    if "`method'" == "auto" local method = cond(`n_sites' >= 4500, "nystrom", "exact")
    quietly predict double `residual' if `esample', residuals
    tempvar squared_residual
    quietly gen double `squared_residual' = `residual'^2 if `esample'
    quietly summarize `squared_residual', meanonly
    if r(N) != e(N) | reldif(r(sum), e(rss)) > 1e-9 {
        di as error "The current observations no longer reproduce the fitted regression residuals"
        exit 198
    }

    tempname estimates omitted subset
    matrix `estimates' = e(b)
    quietly _ms_omit_info `estimates'
    matrix `omitted' = r(omit)
    local columns : colnames `estimates'
    local indices
    local actual_names
    local regressors
    local has_cons = 0
    local j = 0
    local endog_count = 0
    local endog `"`e(instd)'"'
    local endog : subinstr local endog "bn." ".", all
    local exog_terms
    foreach term of local columns {
        local ++j
        if `omitted'[1,`j'] != 0 continue
        if `has_cons' {
            di as error "_cons must be the last fitted column"
            exit 198
        }
        if "`term'" == "_cons" {
            if "`estimator'" == "areg" continue
            local has_cons = 1
        }
        else {
            local normalized : subinstr local term "bn." ".", all
            local is_endog : list normalized in endog
            if `is_endog' {
                if "`exog_terms'" != "" {
                    di as error "Fitted endogenous and exogenous columns cannot be aligned"
                    exit 198
                }
                local ++endog_count
            }
            else local exog_terms `exog_terms' `normalized'
            quietly fvrevar `term' if `esample'
            local materialized `r(varlist)'
            if `: word count `materialized'' != 1 {
                di as error "Cannot identify fitted regressor `term'"
                exit 198
            }
            local regressors `regressors' `materialized'
        }
        local indices `indices' `j'
        local actual_names `actual_names' `term'
    }
    local p : word count `indices'
    if `p' == 0 {
        di as error "svptest requires at least one estimable coefficient"
        exit 198
    }
    local report = cond(`k' == -1, `p', min(`k', `p'))
    mata: st_matrix("`subset'", st_matrix("`estimates'")[1, strtoreal(tokens("`indices'"))])

    local excluded
    if "`estimator'" == "ivregress" {
        if `endog_count' == 0 {
            di as error "Cannot identify fitted endogenous regressors"
            exit 198
        }
        local instruments `"`e(insts)'"'
        foreach term of local instruments {
            quietly _ms_parse_parts `term'
            if r(omit) continue
            local normalized : subinstr local term "bn." ".", all
            local is_exog : list normalized in exog_terms
            if `is_exog' continue
            quietly fvrevar `term' if `esample'
            local materialized `r(varlist)'
            if `: word count `materialized'' != 1 {
                di as error "Cannot identify excluded instrument `term'"
                exit 198
            }
            local excluded `excluded' `materialized'
        }
    }
    if "`estimator'" == "areg" {
        local within
        foreach var of local regressors {
            tempvar mean centered
            quietly egen double `mean' = mean(`var') if `esample', by(`fe')
            quietly gen double `centered' = `var' - `mean' if `esample'
            local within `within' `centered'
        }
        local regressors `within'
    }

    local nz : word count `excluded'
    local ll = "`latlong'" != ""
    local cl = "`groups'" != ""
    local q_arg = cond(`q' == -1, 0, `q')
    local seed_arg = trim(string(`seed', "%15.0f"))
    local avc_arg = trim(string(`avc', "%21.16g"))
    local alpha_arg = trim(string(`alpha', "%21.16g"))
    local tol_arg = trim(string(`tolerance', "%21.16g"))
    quietly fvrevar `e(depvar)' if `esample'
    local depvar_mat `r(varlist)'
    quietly summarize `depvar_mat' if `esample', meanonly
    local y_scale = cond(missing(r(min)) | missing(r(max)), 0, max(abs(r(min)), abs(r(max))))
    local y_scale_arg = trim(string(`y_scale', "%21.16g"))

    tempname table meta eigs qsearch
    matrix `table' = J(`report', 7, .)
    matrix `meta' = J(1, 12, .)
    tempfile eigs_file qsearch_file
    _spatial_spur invoke, vars("`coords' `residual' `groups' `regressors' `excluded'") sample(`esample') ///
        command(`"svp_test `d' `p' `report' `has_cons' `endog_count' `nz' `cl' `ll' `avc_arg' `q_arg' `alpha_arg' `tol_arg' `method' `seed_arg' `landmarks' `samples' "`nthreads'" `subset' `y_scale_arg' `table' `meta' "`eigs_file'" "`qsearch_file'""')
    local native_dist_units "`r(dist_units)'"
    local native_rate_units "`r(rate_units)'"

    _spatial_spur loadmat, matrix(`eigs') file("`eigs_file'") colnames("eigenvalue")
    _spatial_spur loadmat, matrix(`qsearch') file("`qsearch_file'") colnames("q kappa_50")

    local labels
    forvalues j = 1/`report' {
        local name : word `j' of `actual_names'
        local labels `labels' `name'
    }
    matrix rownames `table' = `labels'
    matrix colnames `table' = statistic pvalue cv10 cv05 cv01 reject_05 worst_mesh_index

    local est_label = cond(`endog_count' > 0, "2sls", "ols")
    local summary_q = `meta'[1, 1]
    local summary_q_auto = `meta'[1, 2]
    local q_disp = cond(`summary_q_auto' == 1, "`summary_q' (auto)", "`summary_q'")
    local summary_n_obs = `meta'[1, 10]
    local summary_n_sites = `meta'[1, 11]

    matlist `table', title("SVP stability test (`est_label', `method'), q = `q_disp'")
    di as text "n_obs = " as result `summary_n_obs' ///
        as text "  n_sites = " as result `summary_n_sites' ///
        as text "  avc = " as result %6.4g `avc' ///
        as text "  alpha = " as result %6.4g `alpha' ///
        as text "  diameter = " as result %9.4g `meta'[1, 9] " `native_dist_units'"
    if "`method'" == "nystrom" {
        local used_landmarks = min(`landmarks', `summary_n_sites')
        di as text "Nystrom: seed = " as result `seed' ///
            as text "  landmarks = " as result `used_landmarks' ///
            as text "  samples = " as result `samples'
    }

    return matrix stats = `table'
    return matrix eigenvalues = `eigs'
    return matrix q_search = `qsearch'
    return scalar q = `meta'[1, 1]
    return scalar q_auto = `meta'[1, 2]
    return scalar avc = `meta'[1, 3]
    return scalar alpha = `meta'[1, 4]
    return scalar cv_10 = `meta'[1, 5]
    return scalar cv_05 = `meta'[1, 6]
    return scalar cv_01 = `meta'[1, 7]
    return scalar cv_alpha = `meta'[1, 8]
    return scalar diameter = `meta'[1, 9]
    return scalar n_obs = `meta'[1, 10]
    return scalar n_sites = `meta'[1, 11]
    return scalar advisory_flags = `meta'[1, 12]
    return scalar cv_tolerance = `tolerance'
    return scalar nthreads_requested = `nthreads'
    if "`method'" == "nystrom" {
        return scalar large_n_seed = `seed'
        return scalar landmarks = min(`landmarks', `summary_n_sites')
        return scalar landmark_samples = `samples'
    }
    local units = cond(`ll', "meters", "coordinate units")
    return local estimator "`est_label'"
    return local method "`method'"
    return local backend "rust"
    return local specification "`specification'"
    return local profile_id "`profile_id'"
    return local provider "`provider'"
    return local distance_units "`native_dist_units'"
    return local rate_units "`native_rate_units'"
    return local spatial_cluster "`cluster'"
    return local coordinate_units "`units'"
end
