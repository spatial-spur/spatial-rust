*! Spatial SPUR shared Stata adapter
program _spatial_spur, rclass
    version 16.0
    gettoken operation 0 : 0, parse(" ,")

    if "`operation'" == "load" {
        syntax [, BACKend(string) nthreads(integer -1) PROFILEID]
        local backend = lower(trim(`"`backend'"'))
        if !inlist("`backend'", "", "auto", "rust") {
            di as error "backend() must be rust or auto"
            exit 198
        }
        if `nthreads' < 1 & `nthreads' != -1 {
            di as error "nthreads() must be positive"
            exit 198
        }
        capture plugin call _spatial_spur_plugin, ping_unified_v1
        if _rc {
            capture findfile spatial_spur.plugin
            if _rc {
                di as error "Install the matching spatial_spur.plugin for this Stata platform"
                exit 199
            }
            capture program _spatial_spur_plugin, plugin using("`r(fn)'")
            capture plugin call _spatial_spur_plugin, ping_unified_v1
            if _rc {
                di as error "The installed spatial_spur.plugin is incompatible"
                exit 199
            }
        }
        capture plugin call _spatial_spur_plugin, require_spec 0.6.0
        if _rc {
            di as error "The installed spatial_spur.plugin does not match specification 0.6.0"
            exit 199
        }
        quietly plugin call _spatial_spur_plugin, result_metadata
        return local backend "rust"
        if "`profileid'" == "" return local provider "`native_provider'"
        return local specification "`native_methods'"
        local profile_name = cond("`profileid'" == "", "profile", "profile_id")
        return local `profile_name' "`native_profile'"
        return local rng_id "`native_rng'"
        if "`profileid'" != "" return local provider "`native_provider'"
        exit
    }

    if "`operation'" == "invoke" {
        syntax , VARS(string) SAMPLE(varname) COMMAND(string)
        plugin call _spatial_spur_plugin `vars' if `sample', `command'
        if "`native_cal_status'" != "" return local cal_status "`native_cal_status'"
        if "`native_cal_criterion'" != "" return local cal_criterion "`native_cal_criterion'"
        if "`native_tune_status'" != "" return local tune_status "`native_tune_status'"
        if "`native_dist_units'" != "" return local dist_units "`native_dist_units'"
        if "`native_rate_units'" != "" return local rate_units "`native_rate_units'"
        if "`native_hl_status'" != "" return local hl_status "`native_hl_status'"
        if "`native_hl_bypass'" != "" return local hl_bypass "`native_hl_bypass'"
        exit
    }

    if "`operation'" == "loadmat" {
        syntax , MATRIX(name) FILE(string)
        // Stata tempnames can coincide with existing Mata variables.
        local occupied 1
        while `occupied' {
            tempname m_fd m_fmt m_hdr
            mata: st_local("occupied", strofreal(findexternal("`m_fd'") != NULL | ///
                findexternal("`m_fmt'") != NULL | findexternal("`m_hdr'") != NULL))
        }
        capture noisily mata: `m_fd' = fopen(st_local("file"), "r"); ///
            `m_fmt' = bufio(); bufbyteorder(`m_fmt', 2); ///
            `m_hdr' = bufget(`m_fmt', fread(`m_fd', 16), 0, "%8z", 2); ///
            if (`m_hdr'[1] > 0 & `m_hdr'[2] > 0) ///
                st_matrix(st_local("matrix"), bufget(`m_fmt', fread(`m_fd', 8 * `m_hdr'[1] * `m_hdr'[2]), ///
                    0, "%8z", `m_hdr'[1], `m_hdr'[2])); ///
            fclose(`m_fd')
        local rc = _rc
        if `rc' capture mata: fclose(`m_fd')
        mata: rmexternal("`m_hdr'"); rmexternal("`m_fmt'"); rmexternal("`m_fd'")
        exit `rc'
    }

    if "`operation'" == "coords" {
        syntax , SAMPLE(varname) [latlong MINobs(integer 2)]
        quietly count if `sample'
        local n = r(N)
        if `n' < `minobs' {
            di as error "Too few observations in the selected sample"
            exit 2001
        }
        capture unab vars : s_*
        if _rc {
            di as error "Supply coordinates in s_1, s_2, and so on"
            exit 111
        }
        local d : word count `vars'
        local coords
        forvalues j = 1/`d' {
            capture confirm numeric variable s_`j', exact
            if _rc {
                di as error "Spatial coordinates must be consecutively named numeric variables starting with s_1"
                exit 198
            }
            quietly count if `sample' & missing(s_`j')
            if r(N) > 0 {
                di as error "Coordinate s_`j' contains missing fitted observations"
                exit 198
            }
            local coords `coords' s_`j'
        }
        if "`latlong'" != "" {
            if `d' != 2 {
                di as error "latlong requires s_1 latitude and s_2 longitude"
                exit 198
            }
            quietly count if `sample' & !inrange(s_1,-90,90)
            if r(N) > 0 {
                di as error "Latitude s_1 must be between -90 and 90 degrees"
                exit 198
            }
        }
        return scalar n = `n'
        return scalar d = `d'
        return local coords "`coords'"
        exit
    }

    if "`operation'" == "advisory" {
        syntax , Q(integer) NRep(integer) [LEVEL(real -1) ALLdir(integer 0) POWer(real -1) TESTname(string) FLAGS(integer 0)]
        local flag_large = mod(floor(`flags' / 4), 2)
        local flag_alldir = mod(floor(`flags' / 8), 2)
        local flag_lowpow = mod(floor(`flags' / 16), 2)
        local flag_uninf = mod(floor(`flags' / 64), 2)
        local flag_ep = mod(floor(`flags' / 128), 2)
        if `q' >= 40 | `alldir' == 1 | `flag_large' == 1 | `flag_alldir' == 1 {
            local scope = cond(`alldir' == 1 | `flag_alldir' == 1, " uses all positive directions and", "")
            di as text "Note: q=`q'`scope' retains higher spatial frequencies. Results can be sensitive to local noise."
        }
        if `level' < 0 {
            local unatt
            foreach alpha in 1 5 10 {
                if `nrep' + 1 < floor(100 / `alpha') {
                    local unatt `unatt' `alpha'%
                }
            }
            if "`unatt'" != "" {
                local minp = trim(string(1 / (`nrep' + 1), "%8.4g"))
                di as text "Note: With nrep=`nrep', minimum p-value is `minp'. Rejection is unattainable at `unatt'."
            }
            if `flag_lowpow' == 1 & `power' < . {
                local pct = trim(string(100 * `power', "%5.1f"))
                di as text "Note: `testname' did not reach the 50% tuning target (best estimated power `pct'%)."
            }
        }
        else {
            if `q' <= 5 {
                di as text "Note: q=`q' provides few spatial contrasts for estimating the half-life."
            }
            if (`nrep' / (`nrep' + 1)) < (`level' / 100) {
                local minp = trim(string(1 / (`nrep' + 1), "%8.4g"))
                di as text "Note: With nrep=`nrep', minimum p-value is `minp'. The `level'% confidence set covers [0, infinity]."
            }
            if `flag_ep' == 1 {
                di as text "Note: Numeric bracket reaches an extreme boundary where the exact endpoint null was rejected."
            }
        }
        if `flag_uninf' == 1 {
            di as text "Note: Model covariance is numerically indistinguishable under this profile; results reflect conservative full-domain behavior."
        }
        exit
    }

    if inlist("`operation'", "validate", "commit") {
        syntax , OUTPUTS(string) [SOURCE(string) REPLACE]
        local seen
        foreach name of local outputs {
            if `: list name in seen' {
                di as error "Duplicate output variable name `name'"
                exit 198
            }
            local seen `seen' `name'
            capture confirm name `name'
            if _rc | strlen("`name'") > 32 {
                di as error "Invalid output variable name `name'"
                exit 198
            }
            capture confirm variable `name', exact
            if !_rc & "`replace'" == "" {
                di as error "Output variable `name' already exists"
                exit 110
            }
        }
        if "`operation'" == "commit" {
            preserve
            foreach name of local outputs {
                capture confirm variable `name', exact
                if !_rc quietly drop `name'
            }
            rename (`source') (`outputs')
            restore, not
        }
        exit
    }

    di as error "Unknown spatialSpur adapter operation `operation'"
    exit 198
end
