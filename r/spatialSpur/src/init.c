#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <setjmp.h>

extern SEXP wrap__rust_build_info(void);
extern SEXP wrap__rust_canonical_lonlat(SEXP coords);

extern SEXP wrap__rust_run_spur_i0(
    SEXP coords,
    SEXP latlong,
    SEXP y,
    SEXP q,
    SEXP nrep,
    SEXP nrep_tune,
    SEXP seed,
    SEXP draws,
    SEXP tuning_draws,
    SEXP nthreads
);

extern SEXP wrap__rust_run_spur_i1(
    SEXP coords,
    SEXP latlong,
    SEXP y,
    SEXP q,
    SEXP nrep,
    SEXP nrep_tune,
    SEXP seed,
    SEXP draws,
    SEXP tuning_draws,
    SEXP nthreads
);

extern SEXP wrap__rust_run_spur_i0_resid(
    SEXP coords,
    SEXP latlong,
    SEXP y,
    SEXP x_in,
    SEXP q,
    SEXP nrep,
    SEXP nrep_tune,
    SEXP seed,
    SEXP draws,
    SEXP tuning_draws,
    SEXP nthreads
);

extern SEXP wrap__rust_run_spur_i1_resid(
    SEXP coords,
    SEXP latlong,
    SEXP y,
    SEXP x_in,
    SEXP q,
    SEXP nrep,
    SEXP nrep_tune,
    SEXP seed,
    SEXP draws,
    SEXP tuning_draws,
    SEXP nthreads
);

extern SEXP wrap__rust_run_spur_halflife(
    SEXP coords,
    SEXP latlong,
    SEXP y,
    SEXP q,
    SEXP nrep,
    SEXP seed,
    SEXP draws,
    SEXP level,
    SEXP normdist,
    SEXP nthreads
);

extern SEXP wrap__rust_run_spur_halflife_point(
    SEXP coords,
    SEXP latlong,
    SEXP y,
    SEXP q,
    SEXP nrep,
    SEXP seed,
    SEXP draws,
    SEXP h0,
    SEXP normdist,
    SEXP level,
    SEXP nthreads
);

extern SEXP wrap__rust_run_spur_transform(
    SEXP kind,
    SEXP n,
    SEXP y,
    SEXP coords,
    SEXP latlong,
    SEXP radius,
    SEXP cluster_id,
    SEXP nthreads
);

extern SEXP wrap__rust_run_spur_pipeline(
    SEXP coords,
    SEXP latlong,
    SEXP y,
    SEXP x_in,
    SEXP q,
    SEXP nrep,
    SEXP nrep_tune,
    SEXP seed,
    SEXP draws,
    SEXP tuning_draws,
    SEXP transform_vars,
    SEXP nthreads
);

extern SEXP wrap__rust_run_model_scpc(
    SEXP coords, SEXP latlong, SEXP avc, SEXP cvs, SEXP coef, SEXP scores,
    SEXP bread, SEXP design, SEXP instruments, SEXP cluster_id, SEXP fe_id, SEXP nthreads,
    SEXP inference, SEXP method, SEXP seed, SEXP landmarks, SEXP samples,
    SEXP cv_tolerance, SEXP residualizer
);

static SEXP sp_r_active_cont = NULL;
static int sp_r_did_unwind = 0;

typedef struct {
    SEXP (*fn)(void *);
    void *arg;
    jmp_buf env;
} sp_r_unwind_ctx;

static SEXP sp_r_invoke(void *data) {
    sp_r_unwind_ctx *ctx = (sp_r_unwind_ctx *) data;
    return ctx->fn(ctx->arg);
}

static void sp_r_cleanup(void *data, Rboolean jump) {
    if (jump) {
        sp_r_unwind_ctx *ctx = (sp_r_unwind_ctx *) data;
        longjmp(ctx->env, 1);
    }
}

static SEXP sp_r_protected_call(SEXP (*fn)(void *), void *arg, int *jumped) {
    if (sp_r_did_unwind || sp_r_active_cont == NULL) {
        *jumped = 1;
        return R_NilValue;
    }
    sp_r_unwind_ctx ctx;
    ctx.fn = fn;
    ctx.arg = arg;
    if (setjmp(ctx.env) == 0) {
        SEXP res = R_UnwindProtect(sp_r_invoke, &ctx, sp_r_cleanup, &ctx, sp_r_active_cont);
        *jumped = 0;
        return res;
    }
    sp_r_did_unwind = 1;
    *jumped = 1;
    return R_NilValue;
}

int sp_r_has_unwound(void) { return sp_r_did_unwind; }

typedef struct { SEXPTYPE tp; R_xlen_t n; } sp_alloc_vec_args;
static SEXP sp_thunk_alloc_vector(void *p) {
    sp_alloc_vec_args *a = (sp_alloc_vec_args *) p;
    return Rf_allocVector(a->tp, a->n);
}
SEXP sp_r_alloc_vector(SEXPTYPE tp, R_xlen_t n, int *jumped) {
    sp_alloc_vec_args a = { tp, n };
    return sp_r_protected_call(sp_thunk_alloc_vector, &a, jumped);
}

typedef struct { SEXPTYPE tp; int nrow; int ncol; } sp_alloc_mat_args;
static SEXP sp_thunk_alloc_matrix(void *p) {
    sp_alloc_mat_args *a = (sp_alloc_mat_args *) p;
    return Rf_allocMatrix(a->tp, a->nrow, a->ncol);
}
SEXP sp_r_alloc_matrix(SEXPTYPE tp, int nrow, int ncol, int *jumped) {
    sp_alloc_mat_args a = { tp, nrow, ncol };
    return sp_r_protected_call(sp_thunk_alloc_matrix, &a, jumped);
}

static SEXP sp_thunk_scalar_real(void *p) { return Rf_ScalarReal(*(double *) p); }
SEXP sp_r_scalar_real(double v, int *jumped) { return sp_r_protected_call(sp_thunk_scalar_real, &v, jumped); }

static SEXP sp_thunk_scalar_int(void *p) { return Rf_ScalarInteger(*(int *) p); }
SEXP sp_r_scalar_int(int v, int *jumped) { return sp_r_protected_call(sp_thunk_scalar_int, &v, jumped); }

static SEXP sp_thunk_scalar_lgl(void *p) { return Rf_ScalarLogical(*(int *) p); }
SEXP sp_r_scalar_lgl(int v, int *jumped) { return sp_r_protected_call(sp_thunk_scalar_lgl, &v, jumped); }

static SEXP sp_thunk_scalar_str(void *p) { return Rf_ScalarString(*(SEXP *) p); }
SEXP sp_r_scalar_str(SEXP ch, int *jumped) { return sp_r_protected_call(sp_thunk_scalar_str, &ch, jumped); }

typedef struct { const char *s; int len; } sp_mk_char_args;
static SEXP sp_thunk_mk_char(void *p) {
    sp_mk_char_args *a = (sp_mk_char_args *) p;
    return Rf_mkCharLenCE(a->s, a->len, CE_UTF8);
}
SEXP sp_r_mk_char_utf8(const char *s, int len, int *jumped) {
    sp_mk_char_args a = { s, len };
    return sp_r_protected_call(sp_thunk_mk_char, &a, jumped);
}

typedef struct { SEXP vec; SEXP name; SEXP val; } sp_set_attrib_args;
static SEXP sp_thunk_set_attrib(void *p) {
    sp_set_attrib_args *a = (sp_set_attrib_args *) p;
    return Rf_setAttrib(a->vec, a->name, a->val);
}
SEXP sp_r_set_attrib(SEXP vec, SEXP name, SEXP val, int *jumped) {
    sp_set_attrib_args a = { vec, name, val };
    return sp_r_protected_call(sp_thunk_set_attrib, &a, jumped);
}

static SEXP sp_thunk_protect(void *p) { return Rf_protect(*(SEXP *) p); }
SEXP sp_r_protect(SEXP x, int *jumped) { return sp_r_protected_call(sp_thunk_protect, &x, jumped); }

typedef struct { SEXP fun; SEXP arg1; } sp_lang2_args;
static SEXP sp_thunk_lang2(void *p) {
    sp_lang2_args *a = (sp_lang2_args *) p;
    return Rf_lang2(a->fun, a->arg1);
}
SEXP sp_r_lang2(SEXP fun, SEXP arg1, int *jumped) {
    sp_lang2_args a = { fun, arg1 };
    return sp_r_protected_call(sp_thunk_lang2, &a, jumped);
}

typedef struct { SEXP expr; SEXP env; int *err; } sp_eval_args;
static SEXP sp_thunk_try_eval_silent(void *p) {
    sp_eval_args *a = (sp_eval_args *) p;
    return R_tryEvalSilent(a->expr, a->env, a->err);
}
SEXP sp_r_try_eval_silent(SEXP expr, SEXP env, int *err_flag, int *jumped) {
    sp_eval_args a = { expr, env, err_flag };
    return sp_r_protected_call(sp_thunk_try_eval_silent, &a, jumped);
}

typedef struct { SEXP x; R_xlen_t i; SEXP v; } sp_str_elt_args;
static SEXP sp_thunk_string_elt(void *p) {
    sp_str_elt_args *a = (sp_str_elt_args *) p;
    return STRING_ELT(a->x, a->i);
}
SEXP sp_r_string_elt(SEXP x, R_xlen_t i, int *jumped) {
    sp_str_elt_args a = { x, i, R_NilValue };
    return sp_r_protected_call(sp_thunk_string_elt, &a, jumped);
}
static SEXP sp_thunk_set_string_elt(void *p) {
    sp_str_elt_args *a = (sp_str_elt_args *) p;
    SET_STRING_ELT(a->x, a->i, a->v);
    return R_NilValue;
}
void sp_r_set_string_elt(SEXP x, R_xlen_t i, SEXP v, int *jumped) {
    sp_str_elt_args a = { x, i, v };
    sp_r_protected_call(sp_thunk_set_string_elt, &a, jumped);
}

#define SP_DEF_GETTER(fn_name, ret_ty, r_fn, err_val) \
    typedef struct { SEXP x; ret_ty out; } sp_##fn_name##_args; \
    static SEXP sp_thunk_##fn_name(void *p) { \
        sp_##fn_name##_args *a = (sp_##fn_name##_args *) p; \
        a->out = r_fn(a->x); \
        return R_NilValue; \
    } \
    ret_ty fn_name(SEXP x, int *jumped) { \
        sp_##fn_name##_args a = { x, err_val }; \
        sp_r_protected_call(sp_thunk_##fn_name, &a, jumped); \
        return *jumped ? (err_val) : a.out; \
    }

SP_DEF_GETTER(sp_r_real_ro, const double *, REAL_RO, NULL)
SP_DEF_GETTER(sp_r_real, double *, REAL, NULL)
SP_DEF_GETTER(sp_r_integer_ro, const int *, INTEGER_RO, NULL)
SP_DEF_GETTER(sp_r_integer, int *, INTEGER, NULL)
SP_DEF_GETTER(sp_r_logical_ro, const int *, LOGICAL_RO, NULL)
SP_DEF_GETTER(sp_r_logical, int *, LOGICAL, NULL)
SP_DEF_GETTER(sp_r_xlength, R_xlen_t, Rf_xlength, 0)
SP_DEF_GETTER(sp_r_is_matrix, Rboolean, Rf_isMatrix, 0)
SP_DEF_GETTER(sp_r_nrows, int, Rf_nrows, 0)
SP_DEF_GETTER(sp_r_ncols, int, Rf_ncols, 0)

#define SP_UNWIND_CALL(call_expr) \
    do { \
        SEXP prev_cont = sp_r_active_cont; \
        int prev_did = sp_r_did_unwind; \
        SEXP cont = PROTECT(R_MakeUnwindCont()); \
        sp_r_active_cont = cont; \
        sp_r_did_unwind = 0; \
        SEXP sp_res = (call_expr); \
        int sp_did = sp_r_did_unwind; \
        sp_r_active_cont = prev_cont; \
        sp_r_did_unwind = prev_did; \
        if (sp_did) R_ContinueUnwind(cont); \
        UNPROTECT(1); \
        return sp_res; \
    } while (0)

static SEXP c_wrap__rust_build_info(void) { SP_UNWIND_CALL(wrap__rust_build_info()); }
static SEXP c_wrap__rust_canonical_lonlat(SEXP coords) { SP_UNWIND_CALL(wrap__rust_canonical_lonlat(coords)); }
static SEXP c_wrap__rust_run_spur_i0(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9) {
    SP_UNWIND_CALL(wrap__rust_run_spur_i0(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9));
}
static SEXP c_wrap__rust_run_spur_i1(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9) {
    SP_UNWIND_CALL(wrap__rust_run_spur_i1(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9));
}
static SEXP c_wrap__rust_run_spur_i0_resid(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9, SEXP a10) {
    SP_UNWIND_CALL(wrap__rust_run_spur_i0_resid(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10));
}
static SEXP c_wrap__rust_run_spur_i1_resid(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9, SEXP a10) {
    SP_UNWIND_CALL(wrap__rust_run_spur_i1_resid(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10));
}
static SEXP c_wrap__rust_run_spur_halflife(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9) {
    SP_UNWIND_CALL(wrap__rust_run_spur_halflife(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9));
}
static SEXP c_wrap__rust_run_spur_halflife_point(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9, SEXP a10) {
    SP_UNWIND_CALL(wrap__rust_run_spur_halflife_point(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10));
}
static SEXP c_wrap__rust_run_spur_transform(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7) {
    SP_UNWIND_CALL(wrap__rust_run_spur_transform(a0, a1, a2, a3, a4, a5, a6, a7));
}
static SEXP c_wrap__rust_run_spur_pipeline(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9, SEXP a10, SEXP a11) {
    SP_UNWIND_CALL(wrap__rust_run_spur_pipeline(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11));
}
static SEXP c_wrap__rust_run_model_scpc(SEXP a0, SEXP a1, SEXP a2, SEXP a3, SEXP a4, SEXP a5, SEXP a6, SEXP a7, SEXP a8, SEXP a9, SEXP a10, SEXP a11, SEXP a12, SEXP a13, SEXP a14, SEXP a15, SEXP a16, SEXP a17, SEXP a18) {
    SP_UNWIND_CALL(wrap__rust_run_model_scpc(a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18));
}

static const R_CallMethodDef CallEntries[] = {
    {"wrap__rust_run_model_scpc", (DL_FUNC) &c_wrap__rust_run_model_scpc, 19},
    {"wrap__rust_build_info", (DL_FUNC) &c_wrap__rust_build_info, 0},
    {"wrap__rust_canonical_lonlat", (DL_FUNC) &c_wrap__rust_canonical_lonlat, 1},
    {"wrap__rust_run_spur_i0", (DL_FUNC) &c_wrap__rust_run_spur_i0, 10},
    {"wrap__rust_run_spur_i1", (DL_FUNC) &c_wrap__rust_run_spur_i1, 10},
    {"wrap__rust_run_spur_i0_resid", (DL_FUNC) &c_wrap__rust_run_spur_i0_resid, 11},
    {"wrap__rust_run_spur_i1_resid", (DL_FUNC) &c_wrap__rust_run_spur_i1_resid, 11},
    {"wrap__rust_run_spur_halflife", (DL_FUNC) &c_wrap__rust_run_spur_halflife, 10},
    {"wrap__rust_run_spur_halflife_point", (DL_FUNC) &c_wrap__rust_run_spur_halflife_point, 11},
    {"wrap__rust_run_spur_transform", (DL_FUNC) &c_wrap__rust_run_spur_transform, 8},
    {"wrap__rust_run_spur_pipeline", (DL_FUNC) &c_wrap__rust_run_spur_pipeline, 12},
    {NULL, NULL, 0}
};

SEXP sp_r_nil(void) { return R_NilValue; }
SEXP sp_r_names_sym(void) { return R_NamesSymbol; }
SEXP sp_r_class_sym(void) { return R_ClassSymbol; }
SEXP sp_r_global_env(void) { return R_GlobalEnv; }

/* Some macOS R builds leave attribute_visible empty even under Clang. */
#if defined(__GNUC__) && !defined(_WIN32) && !defined(HAVE_VISIBILITY_ATTRIBUTE)
__attribute__((visibility("default")))
#endif
void attribute_visible R_init_spatialSpur(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
