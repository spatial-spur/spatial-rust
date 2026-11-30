/* Stata initializes the SPI callback table through stplugin.c. */
#include "stplugin.h"

extern int rs_stata_call(int argc, char *argv[]);

STDLL stata_call(int argc, char *argv[])
{
    if (!_stata_) return 198;
    return rs_stata_call(argc, argv);
}

#define STATA_FORWARD(type, name, params, callback) \
    type name params \
    { \
        return callback; \
    }

STATA_FORWARD(int, st_error, (const char *message), SF_error((char *)message))
STATA_FORWARD(int, st_display, (const char *message), SF_display((char *)message))
STATA_FORWARD(ST_int, st_in1, (void), SF_in1())
STATA_FORWARD(ST_int, st_in2, (void), SF_in2())
STATA_FORWARD(ST_int, st_nvars, (void), SF_nvars())
STATA_FORWARD(ST_boolean, st_ifobs, (ST_int obs), SF_ifobs(obs))
STATA_FORWARD(ST_boolean, st_is_missing, (ST_double z), SF_is_missing(z))
STATA_FORWARD(ST_double, st_missval, (void), SV_missval)
STATA_FORWARD(ST_retcode, st_vdata, (ST_int var, ST_int obs, ST_double *z), SF_vdata(var, obs, z))
STATA_FORWARD(ST_retcode, st_vstore, (ST_int var, ST_int obs, ST_double z), SF_vstore(var, obs, z))
STATA_FORWARD(ST_int, st_row, (const char *mat), SF_row((char *)mat))
STATA_FORWARD(ST_int, st_col, (const char *mat), SF_col((char *)mat))
STATA_FORWARD(ST_retcode, st_mat_el, (const char *mat, ST_int row, ST_int col, ST_double *z),
              SF_mat_el((char *)mat, row, col, z))
STATA_FORWARD(ST_retcode, st_mat_store, (const char *mat, ST_int row, ST_int col, ST_double z),
              SF_mat_store((char *)mat, row, col, z))
STATA_FORWARD(ST_retcode, st_scal_save, (const char *scal, ST_double z),
              SF_scal_save((char *)scal, z))
STATA_FORWARD(int, st_macro_save, (const char *name, const char *value),
              SF_macro_save((char *)name, (char *)value))
