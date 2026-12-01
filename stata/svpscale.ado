*! Spatial variation scale estimator (Müller & Watson 2025; Müller & Wang 2019)
program svpscale, rclass sortpreserve
    version 16.0
    syntax , [K(integer -1) AVC(real .01) Q(integer -1) REFdist(real -1) ///
        SEED(real 42) NRep(integer 100000) MAXiter(integer 200) ///
        MULTipliers(name) LATlong EXACT APPROX METHOD(string) ///
        LARGEnseed(real 1) LANDmarks(integer 1000) SAMples(integer 20) ///
        CLuster(varname) BACKend(string) NThreads(integer -1)]

    local estimator "`e(cmd)'"
    if !inlist("`estimator'", "regress", "areg", "ivregress") {
        di as error "svpscale supports unweighted regress, one-way areg, and ivregress 2sls"
        exit 198
    }
    if "`e(wtype)'" != "" {
        di as error "svpscale requires an unweighted fit"
        exit 198
    }
    if `"`e(offset)'"' != "" | `"`e(offset1)'"' != "" {
        di as error "svpscale does not support regression offsets"
        exit 198
    }
    if "`estimator'" == "ivregress" {
        if "`e(absvar)'" != "" {
            di as error "svpscale does not support ivregress with absorb()"
            exit 198
        }
        if "`e(estimator)'" != "2sls" {
            di as error "svpscale supports ordinary ivregress 2sls"
            exit 198
        }
    }
    if "`estimator'" == "areg" {
        local fe "`e(absvar)'"
        local count : word count `fe'
        if `count' != 1 {
            di as error "svpscale supports areg with one plain categorical absorb() variable"
            exit 198
        }
        capture confirm variable `fe', exact
        if _rc {
            di as error "svpscale supports areg with one plain categorical absorb() variable"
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
    if `q' != -1 & `q' < 2 {
        di as error "q() must be an integer >= 2"
        exit 198
    }
    if `refdist' != -1 & (!(`refdist' > 0 & `refdist' < .)) {
        di as error "refdist() must be strictly positive"
        exit 198
    }
    if !inrange(`seed', 0, 4294967295) | `seed' != floor(`seed') {
        di as error "seed() must be an integer in [0, 2^32)"
        exit 198
    }
    if `nrep' < 1 | `maxiter' < 1 {
        di as error "nrep() and maxiter() must be positive integers"
        exit 198
    }
    if `landmarks' < 3 | `samples' < 1 {
        di as error "Require landmarks() >= 3 and samples() >= 1"
        exit 198
    }
    if !inrange(`largenseed', 0, 4294967295) | `largenseed' != floor(`largenseed') {
        di as error "largenseed() must be an integer in [0, 2^32)"
        exit 198
    }

    local mult_in _
    if "`multipliers'" != "" {
        confirm matrix `multipliers'
        local mrows = rowsof(`multipliers')
        local mcols = colsof(`multipliers')
        if `mrows' == 1 & `mcols' == 100 {
            local mult_in `multipliers'
        }
        else if `mrows' == 100 & `mcols' == 1 {
            tempname mult_in_row
            matrix `mult_in_row' = `multipliers''
            local mult_in `mult_in_row'
        }
        else {
            di as error "multipliers() must be a 1x100 or 100x1 matrix"
            exit 198
        }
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
        di as error "svpscale requires at least one estimable coefficient"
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
    local ref_arg = cond(`refdist' == -1, "_", trim(string(`refdist', "%21.16g")))
    local seed_arg = trim(string(`seed', "%15.0f"))
    local lseed_arg = trim(string(`largenseed', "%15.0f"))
    local avc_arg = trim(string(`avc', "%21.16g"))
    quietly fvrevar `e(depvar)' if `esample'
    local depvar_mat `r(varlist)'
    quietly summarize `depvar_mat' if `esample', meanonly
    local y_scale = cond(missing(r(min)) | missing(r(max)), 0, max(abs(r(min)), abs(r(max))))
    local y_scale_arg = trim(string(`y_scale', "%21.16g"))

    tempname table meta max_viol mult_out cgrid_out psigrid_out
    matrix `table' = J(`report', 4, .)
    matrix `meta' = J(1, 10, .)
    matrix `mult_out' = J(1, 100, .)
    matrix `cgrid_out' = J(1, 5, .)
    matrix `psigrid_out' = J(1, 20, .)
    scalar `max_viol' = .

    capture noisily _spatial_spur invoke, vars("`coords' `residual' `groups' `regressors' `excluded'") sample(`esample') ///
        command(`"svp_scale `d' `p' `report' `has_cons' `endog_count' `nz' `cl' `ll' `avc_arg' `q_arg' "`ref_arg'" `seed_arg' `nrep' `maxiter' `mult_in' `method' `lseed_arg' `landmarks' `samples' "`nthreads'" `subset' `y_scale_arg' `table' `meta' `max_viol' `mult_out' `cgrid_out' `psigrid_out'"')
    local rc = _rc
    local max_viol_val = `max_viol'
    capture scalar drop `max_viol'
    if `rc' exit `rc'

    local native_dist_units "`r(dist_units)'"
    local labels
    forvalues j = 1/`report' {
        local name : word `j' of `actual_names'
        local labels `labels' `name'
    }
    matrix rownames `table' = `labels'
    matrix colnames `table' = kappa_unit kappa_phys sigma_delta_beta psi_hat

    local est_label = cond(`endog_count' > 0, "2sls", "ols")
    local summary_q = `meta'[1, 1]
    local summary_q_auto = `meta'[1, 2]
    local q_disp = cond(`summary_q_auto' == 1, "`summary_q' (auto)", "`summary_q'")
    local summary_n_obs = `meta'[1, 8]
    local summary_n_sites = `meta'[1, 9]
    local converged_val = `meta'[1, 7]

    if `converged_val' == 0 {
        di as text "Warning: svpscale Lagrange multipliers did not reach full convergence tolerance (max violation = " ///
            as result %9.4g `max_viol_val' as text ")."
    }
    matlist `table', title("SVP variation scale (`est_label', `method'), q = `q_disp'")
    di as text "n_obs = " as result `summary_n_obs' ///
        as text "  n_sites = " as result `summary_n_sites' ///
        as text "  avc = " as result %6.4g `avc' ///
        as text "  ref_dist = " as result %9.4g `meta'[1, 4] " `native_dist_units'" ///
        as text "  converged = " as result `converged_val' " (iters = " `meta'[1, 6] ")"
    if "`method'" == "nystrom" {
        local used_landmarks = min(`landmarks', `summary_n_sites')
        di as text "Nystrom: seed = " as result `largenseed' ///
            as text "  landmarks = " as result `used_landmarks' ///
            as text "  samples = " as result `samples'
    }

    return matrix stats = `table'
    return matrix multipliers = `mult_out'
    return matrix c_grid = `cgrid_out'
    return matrix psi_grid = `psigrid_out'
    return scalar q = `meta'[1, 1]
    return scalar q_auto = `meta'[1, 2]
    return scalar avc = `meta'[1, 3]
    return scalar reference_distance = `meta'[1, 4]
    return scalar diameter = `meta'[1, 5]
    return scalar max_constraint_violation = `max_viol_val'
    return scalar iterations = `meta'[1, 6]
    return scalar converged = `meta'[1, 7]
    return scalar n_obs = `meta'[1, 8]
    return scalar n_sites = `meta'[1, 9]
    return scalar advisory_flags = `meta'[1, 10]
    return scalar seed = `seed'
    return scalar nrep = `nrep'
    return scalar max_iter = `maxiter'
    return scalar nthreads_requested = `nthreads'
    if "`method'" == "nystrom" {
        return scalar large_n_seed = `largenseed'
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
    return local rng_id "`rng_id'"
    return local distance_units "`native_dist_units'"
    return local spatial_cluster "`cluster'"
    return local coordinate_units "`units'"
end
