#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#include <setjmp.h>

static SEXP sp_r_active_cont = NULL;
static int sp_r_did_unwind = 0;

static void sp_r_cleanup(void *data, Rboolean jump) {
    if (jump) {
        longjmp(*(jmp_buf *) data, 1);
    }
}

static SEXP sp_r_protected_call(SEXP (*fn)(void *), void *arg, int *jumped) {
    if (sp_r_did_unwind || sp_r_active_cont == NULL) {
        *jumped = 1;
        return R_NilValue;
    }
    jmp_buf env;
    if (setjmp(env) == 0) {
        SEXP res = R_UnwindProtect(fn, arg, sp_r_cleanup, &env, sp_r_active_cont);
        *jumped = 0;
        return res;
    }
    sp_r_did_unwind = 1;
    *jumped = 1;
    return R_NilValue;
}

int sp_r_has_unwound(void) { return sp_r_did_unwind; }

#define SP_ARGS(...) __VA_ARGS__
#define SP_DEF_SEXP_CALL(name, fields, params, values, call) \
    typedef struct { SP_ARGS fields } name##_args; \
    static SEXP name##_thunk(void *p) { \
        const name##_args *a = p; \
        return call; \
    } \
    SEXP name(SP_ARGS params, int *jumped) { \
        name##_args a = { SP_ARGS values }; \
        return sp_r_protected_call(name##_thunk, &a, jumped); \
    }

#define SP_SEXP1(name, t1, call) \
    SP_DEF_SEXP_CALL(name, (t1 x;), (t1 x), (x), call)
#define SP_SEXP2(name, t1, t2, call) \
    SP_DEF_SEXP_CALL(name, (t1 x; t2 y;), (t1 x, t2 y), (x, y), call)
#define SP_SEXP3(name, t1, t2, t3, call) \
    SP_DEF_SEXP_CALL(name, (t1 x; t2 y; t3 z;), (t1 x, t2 y, t3 z), (x, y, z), call)

SP_SEXP1(sp_r_scalar_real, double, Rf_ScalarReal(a->x))
SP_SEXP1(sp_r_scalar_int, int, Rf_ScalarInteger(a->x))
SP_SEXP1(sp_r_scalar_lgl, int, Rf_ScalarLogical(a->x))
SP_SEXP1(sp_r_scalar_str, SEXP, Rf_ScalarString(a->x))
SP_SEXP1(sp_r_protect, SEXP, Rf_protect(a->x))
SP_SEXP2(sp_r_alloc_vector, SEXPTYPE, R_xlen_t, Rf_allocVector(a->x, a->y))
SP_SEXP3(sp_r_alloc_matrix, SEXPTYPE, int, int, Rf_allocMatrix(a->x, a->y, a->z))
SP_SEXP2(sp_r_mk_char_utf8, const char *, int, Rf_mkCharLenCE(a->x, a->y, CE_UTF8))
SP_SEXP3(sp_r_set_attrib, SEXP, SEXP, SEXP, Rf_setAttrib(a->x, a->y, a->z))
SP_SEXP2(sp_r_lang2, SEXP, SEXP, Rf_lang2(a->x, a->y))
SP_SEXP3(sp_r_try_eval_silent, SEXP, SEXP, int *, R_tryEvalSilent(a->x, a->y, a->z))
SP_SEXP2(sp_r_string_elt, SEXP, R_xlen_t, STRING_ELT(a->x, a->y))

typedef struct { SEXP x; R_xlen_t i; SEXP v; } sp_str_elt_args;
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

/* Reuse each arity's argument list for the declaration and forwarding call. */
#define SP_CALL_ARGS_0(type, empty) empty
#define SP_CALL_ARGS_1(type, empty) type a0
#define SP_CALL_ARGS_4(type, empty) SP_CALL_ARGS_1(type, empty), type a1, type a2, type a3
#define SP_CALL_ARGS_6(type, empty) SP_CALL_ARGS_4(type, empty), type a4, type a5
#define SP_CALL_ARGS_8(type, empty) SP_CALL_ARGS_6(type, empty), type a6, type a7
#define SP_CALL_ARGS_10(type, empty) SP_CALL_ARGS_8(type, empty), type a8, type a9
#define SP_CALL_ARGS_11(type, empty) SP_CALL_ARGS_10(type, empty), type a10
#define SP_CALL_ARGS_12(type, empty) SP_CALL_ARGS_11(type, empty), type a11
#define SP_CALL_ARGS_16(type, empty) \
    SP_CALL_ARGS_12(type, empty), type a12, type a13, type a14, type a15
#define SP_CALL_ARGS_19(type, empty) \
    SP_CALL_ARGS_16(type, empty), type a16, type a17, type a18
#define SP_CALL_ARGS_21(type, empty) \
    SP_CALL_ARGS_19(type, empty), type a19, type a20
#define SP_CALL_ARGS_24(type, empty) \
    SP_CALL_ARGS_21(type, empty), type a21, type a22, type a23

#define SP_CALL_ENTRIES(entry) \
    entry(wrap__rust_fitted_regression, 6) \
    entry(wrap__rust_run_model_scpc, 24) \
    entry(wrap__rust_build_info, 0) \
    entry(wrap__rust_canonical_lonlat, 1) \
    entry(wrap__rust_run_spur_i0, 11) \
    entry(wrap__rust_run_spur_i1, 11) \
    entry(wrap__rust_run_spur_i0_resid, 12) \
    entry(wrap__rust_run_spur_i1_resid, 12) \
    entry(wrap__rust_run_spur_halflife, 11) \
    entry(wrap__rust_run_spur_halflife_point, 12) \
    entry(wrap__rust_run_spur_transform, 8) \
    entry(wrap__rust_run_spur_pipeline, 12) \
    entry(wrap__rust_run_svp_test, 12) \
    entry(wrap__rust_run_svp_scale, 16)

#define SP_DEFINE_CALL(name, arity) \
    extern SEXP name(SP_CALL_ARGS_##arity(SEXP, void)); \
    static SEXP c_##name(SP_CALL_ARGS_##arity(SEXP, void)) { \
        SP_UNWIND_CALL(name(SP_CALL_ARGS_##arity(,))); \
    }
SP_CALL_ENTRIES(SP_DEFINE_CALL)

#define SP_REGISTER_CALL(name, arity) {#name, (DL_FUNC) &c_##name, arity},
static const R_CallMethodDef CallEntries[] = {
    SP_CALL_ENTRIES(SP_REGISTER_CALL)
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
