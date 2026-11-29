//! Minimal direct R C-API bindings using only official public `<Rinternals.h>` symbols.
#![allow(clippy::upper_case_acronyms)]

use std::ffi::{c_char, c_int, c_uint, CStr};
use std::slice;

/// Opaque pointer to an R `SEXPREC`.
#[repr(C)]
pub struct SEXPREC {
    _private: [u8; 0],
}

pub type SEXP = *mut SEXPREC;
type Rboolean = c_int;
#[allow(non_camel_case_types)]
type R_xlen_t = isize;
type SEXPTYPE = c_uint;

const NILSXP: c_int = 0;
const LGLSXP: SEXPTYPE = 10;
const INTSXP: SEXPTYPE = 13;
const REALSXP: SEXPTYPE = 14;
const STRSXP: SEXPTYPE = 16;
const VECSXP: SEXPTYPE = 19;

extern "C" {
    fn TYPEOF(x: SEXP) -> c_int;
    fn Rf_isFunction(x: SEXP) -> Rboolean;
    fn R_CHAR(x: SEXP) -> *const c_char;
    fn SET_VECTOR_ELT(x: SEXP, i: R_xlen_t, v: SEXP) -> SEXP;
    fn Rf_unprotect(count: c_int);

    fn sp_r_has_unwound() -> c_int;
    fn sp_r_xlength(x: SEXP, jumped: *mut c_int) -> R_xlen_t;
    fn sp_r_is_matrix(x: SEXP, jumped: *mut c_int) -> Rboolean;
    fn sp_r_nrows(x: SEXP, jumped: *mut c_int) -> c_int;
    fn sp_r_ncols(x: SEXP, jumped: *mut c_int) -> c_int;
    fn sp_r_alloc_vector(tp: SEXPTYPE, n: R_xlen_t, jumped: *mut c_int) -> SEXP;
    fn sp_r_alloc_matrix(tp: SEXPTYPE, nrow: c_int, ncol: c_int, jumped: *mut c_int) -> SEXP;
    fn sp_r_scalar_real(v: f64, jumped: *mut c_int) -> SEXP;
    fn sp_r_scalar_int(v: i32, jumped: *mut c_int) -> SEXP;
    fn sp_r_scalar_lgl(v: c_int, jumped: *mut c_int) -> SEXP;
    fn sp_r_scalar_str(s: SEXP, jumped: *mut c_int) -> SEXP;
    fn sp_r_mk_char_utf8(s: *const c_char, len: c_int, jumped: *mut c_int) -> SEXP;
    fn sp_r_set_attrib(vec: SEXP, name: SEXP, val: SEXP, jumped: *mut c_int) -> SEXP;
    fn sp_r_protect(x: SEXP, jumped: *mut c_int) -> SEXP;
    fn sp_r_lang2(fun: SEXP, arg1: SEXP, jumped: *mut c_int) -> SEXP;
    fn sp_r_try_eval_silent(
        expr: SEXP,
        env: SEXP,
        error_occurred: *mut c_int,
        jumped: *mut c_int,
    ) -> SEXP;
    fn sp_r_string_elt(x: SEXP, i: R_xlen_t, jumped: *mut c_int) -> SEXP;
    fn sp_r_set_string_elt(x: SEXP, i: R_xlen_t, v: SEXP, jumped: *mut c_int);
    fn sp_r_real_ro(x: SEXP, jumped: *mut c_int) -> *const f64;
    fn sp_r_real(x: SEXP, jumped: *mut c_int) -> *mut f64;
    fn sp_r_integer_ro(x: SEXP, jumped: *mut c_int) -> *const i32;
    fn sp_r_integer(x: SEXP, jumped: *mut c_int) -> *mut i32;
    fn sp_r_logical_ro(x: SEXP, jumped: *mut c_int) -> *const i32;
    fn sp_r_logical(x: SEXP, jumped: *mut c_int) -> *mut c_int;

    fn sp_r_nil() -> SEXP;
    fn sp_r_names_sym() -> SEXP;
    fn sp_r_class_sym() -> SEXP;
    fn sp_r_global_env() -> SEXP;
}

pub unsafe fn has_unwound() -> bool {
    sp_r_has_unwound() != 0
}

#[inline]
unsafe fn guard_call<T>(op: impl FnOnce(&mut c_int) -> T) -> Result<T, String> {
    let mut jumped: c_int = 0;
    let out = op(&mut jumped);
    if jumped != 0 {
        Err("R execution unwound".to_string())
    } else {
        Ok(out)
    }
}

/// Stack-based RAII protection guard ensuring balanced `Rf_unprotect` even if an early return or panic happens.
pub struct ProtectGuard {
    count: c_int,
}

impl ProtectGuard {
    pub fn new() -> Self {
        Self { count: 0 }
    }

    pub unsafe fn protect(&mut self, sexp: SEXP) -> Result<SEXP, String> {
        let protected = guard_call(|j| sp_r_protect(sexp, j))?;
        self.count = self.count.saturating_add(1);
        Ok(protected)
    }
}

impl Drop for ProtectGuard {
    fn drop(&mut self) {
        if self.count > 0 {
            unsafe { Rf_unprotect(self.count) };
        }
    }
}

pub unsafe fn r_nil() -> SEXP {
    sp_r_nil()
}

pub unsafe fn is_null(sexp: SEXP) -> bool {
    sexp.is_null() || TYPEOF(sexp) == NILSXP
}

pub struct RealMatrixView<'a> {
    pub data: &'a [f64],
    pub nrows: usize,
    pub ncols: usize,
}

pub unsafe fn as_f64_matrix<'a>(sexp: SEXP, name: &str) -> Result<RealMatrixView<'a>, String> {
    if TYPEOF(sexp) != REALSXP as c_int || guard_call(|j| sp_r_is_matrix(sexp, j))? == 0 {
        return Err(format!(
            "`{name}` must be a double-precision numeric matrix"
        ));
    }
    let nrows = guard_call(|j| sp_r_nrows(sexp, j))?;
    let ncols = guard_call(|j| sp_r_ncols(sexp, j))?;
    if nrows < 0 || ncols < 0 {
        return Err(format!("`{name}` has invalid matrix dimensions"));
    }
    let len = guard_call(|j| sp_r_xlength(sexp, j))?;
    let nrows_usize = nrows as usize;
    let ncols_usize = ncols as usize;
    let expected = nrows_usize
        .checked_mul(ncols_usize)
        .ok_or_else(|| format!("`{name}` matrix dimensions overflow"))?;
    if len != expected as R_xlen_t {
        return Err(format!("`{name}` length does not match matrix dimensions"));
    }
    let ptr = guard_call(|j| sp_r_real_ro(sexp, j))?;
    let data = if expected == 0 {
        &[]
    } else {
        if ptr.is_null() {
            return Err(format!("`{name}` data pointer is null"));
        }
        slice::from_raw_parts(ptr, expected)
    };
    Ok(RealMatrixView {
        data,
        nrows: nrows_usize,
        ncols: ncols_usize,
    })
}

pub unsafe fn as_opt_f64_matrix<'a>(
    sexp: SEXP,
    name: &str,
) -> Result<Option<RealMatrixView<'a>>, String> {
    if is_null(sexp) {
        Ok(None)
    } else {
        Ok(Some(as_f64_matrix(sexp, name)?))
    }
}

pub unsafe fn as_f64_slice<'a>(sexp: SEXP, name: &str) -> Result<&'a [f64], String> {
    if TYPEOF(sexp) != REALSXP as c_int {
        return Err(format!("`{name}` must be a double-precision vector"));
    }
    let len = guard_call(|j| sp_r_xlength(sexp, j))?;
    if len < 0 {
        return Err(format!("`{name}` has negative length"));
    }
    let len_usize = len as usize;
    if len_usize == 0 {
        return Ok(&[]);
    }
    let ptr = guard_call(|j| sp_r_real_ro(sexp, j))?;
    if ptr.is_null() {
        return Err(format!("`{name}` data pointer is null"));
    }
    Ok(slice::from_raw_parts(ptr, len_usize))
}

pub unsafe fn as_opt_i32_slice<'a>(sexp: SEXP, name: &str) -> Result<Option<&'a [i32]>, String> {
    if is_null(sexp) {
        return Ok(None);
    }
    if TYPEOF(sexp) != INTSXP as c_int {
        return Err(format!("`{name}` must be an integer vector"));
    }
    let len = guard_call(|j| sp_r_xlength(sexp, j))?;
    if len < 0 {
        return Err(format!("`{name}` has negative length"));
    }
    let len_usize = len as usize;
    if len_usize == 0 {
        return Ok(Some(&[]));
    }
    let ptr = guard_call(|j| sp_r_integer_ro(sexp, j))?;
    if ptr.is_null() {
        return Err(format!("`{name}` data pointer is null"));
    }
    Ok(Some(slice::from_raw_parts(ptr, len_usize)))
}

pub unsafe fn as_bool(sexp: SEXP, name: &str) -> Result<bool, String> {
    if TYPEOF(sexp) != LGLSXP as c_int || guard_call(|j| sp_r_xlength(sexp, j))? != 1 {
        return Err(format!("`{name}` must be a scalar logical"));
    }
    let val = *guard_call(|j| sp_r_logical_ro(sexp, j))?;
    if val == i32::MIN {
        return Err(format!("`{name}` must not be NA"));
    }
    Ok(val != 0)
}

pub unsafe fn as_f64(sexp: SEXP, name: &str) -> Result<f64, String> {
    if TYPEOF(sexp) != REALSXP as c_int || guard_call(|j| sp_r_xlength(sexp, j))? != 1 {
        return Err(format!("`{name}` must be a scalar numeric value"));
    }
    Ok(*guard_call(|j| sp_r_real_ro(sexp, j))?)
}

pub unsafe fn as_opt_f64(sexp: SEXP, name: &str) -> Result<Option<f64>, String> {
    if is_null(sexp) {
        Ok(None)
    } else {
        Ok(Some(as_f64(sexp, name)?))
    }
}

pub unsafe fn as_i32(sexp: SEXP, name: &str) -> Result<i32, String> {
    if TYPEOF(sexp) != INTSXP as c_int || guard_call(|j| sp_r_xlength(sexp, j))? != 1 {
        return Err(format!("`{name}` must be a scalar integer"));
    }
    let val = *guard_call(|j| sp_r_integer_ro(sexp, j))?;
    if val == i32::MIN {
        return Err(format!("`{name}` must not be NA"));
    }
    Ok(val)
}

pub unsafe fn as_opt_i32(sexp: SEXP, name: &str) -> Result<Option<i32>, String> {
    if is_null(sexp) {
        Ok(None)
    } else {
        Ok(Some(as_i32(sexp, name)?))
    }
}

pub unsafe fn as_opt_uint32(sexp: SEXP, name: &str) -> Result<Option<u32>, String> {
    if is_null(sexp) {
        return Ok(None);
    }
    if TYPEOF(sexp) == INTSXP as c_int {
        if guard_call(|j| sp_r_xlength(sexp, j))? != 1 {
            return Err(format!(
                "`{name}` must be a scalar integer in [0, 2^32 - 1]"
            ));
        }
        let val = *guard_call(|j| sp_r_integer_ro(sexp, j))?;
        if val == i32::MIN || val < 0 {
            return Err(format!(
                "`{name}` must be a non-NA integer in [0, 2^32 - 1]"
            ));
        }
        return Ok(Some(val as u32));
    }
    if TYPEOF(sexp) == REALSXP as c_int {
        if guard_call(|j| sp_r_xlength(sexp, j))? != 1 {
            return Err(format!(
                "`{name}` must be a scalar numeric integer in [0, 2^32 - 1]"
            ));
        }
        let val = *guard_call(|j| sp_r_real_ro(sexp, j))?;
        if !val.is_finite() || val.fract() != 0.0 || !(0.0..=f64::from(u32::MAX)).contains(&val) {
            return Err(format!("`{name}` must be an integer in [0, 2^32 - 1]"));
        }
        return Ok(Some(val as u32));
    }
    Err(format!(
        "`{name}` must be a scalar integer in [0, 2^32 - 1]"
    ))
}

pub unsafe fn as_str<'a>(sexp: SEXP, name: &str) -> Result<&'a str, String> {
    if TYPEOF(sexp) != STRSXP as c_int || guard_call(|j| sp_r_xlength(sexp, j))? != 1 {
        return Err(format!("`{name}` must be a single character string"));
    }
    let elt = guard_call(|j| sp_r_string_elt(sexp, 0, j))?;
    let cptr = R_CHAR(elt);
    if cptr.is_null() {
        return Err(format!("`{name}` string pointer is null"));
    }
    CStr::from_ptr(cptr)
        .to_str()
        .map_err(|_| format!("`{name}` is not valid UTF-8"))
}

pub unsafe fn as_opt_function(sexp: SEXP, name: &str) -> Result<Option<SEXP>, String> {
    if is_null(sexp) {
        return Ok(None);
    }
    if Rf_isFunction(sexp) == 0 {
        return Err(format!("`{name}` must be a function"));
    }
    Ok(Some(sexp))
}

pub unsafe fn call_residualizer(
    func: SEXP,
    row_major: &[f64],
    nrows: usize,
    ncols: usize,
) -> Result<Vec<f64>, String> {
    let mut guard = ProtectGuard::new();
    let mat = guard.protect(make_real_matrix_col_major_from_row_major(
        row_major, nrows, ncols,
    )?)?;
    let call = guard.protect(guard_call(|j| sp_r_lang2(func, mat, j))?)?;
    let mut err_flag: c_int = 0;
    let res = guard_call(|j| sp_r_try_eval_silent(call, sp_r_global_env(), &mut err_flag, j))?;
    if err_flag != 0 {
        return Err("host residualizer evaluation failed".to_string());
    }
    let res = guard.protect(res)?;
    let view = as_f64_matrix(res, "within directions")?;
    if view.nrows != nrows || view.ncols != ncols {
        return Err("host residualizer changed the dimensions of its input".to_string());
    }
    crate::col_major_to_row_major(view.data, nrows, ncols)
}

unsafe fn mk_charsxp(s: &str) -> Result<SEXP, String> {
    let len = c_int::try_from(s.len()).map_err(|_| "string length exceeds R limit".to_string())?;
    guard_call(|j| sp_r_mk_char_utf8(s.as_ptr().cast::<c_char>(), len, j))
}

pub unsafe fn make_scalar_str(s: &str) -> Result<SEXP, String> {
    let mut guard = ProtectGuard::new();
    let ch = guard.protect(mk_charsxp(s)?)?;
    guard_call(|j| sp_r_scalar_str(ch, j))
}

pub unsafe fn make_scalar_real(v: f64) -> Result<SEXP, String> {
    guard_call(|j| sp_r_scalar_real(v, j))
}

pub unsafe fn make_scalar_int(v: i32) -> Result<SEXP, String> {
    guard_call(|j| sp_r_scalar_int(v, j))
}

pub unsafe fn make_scalar_bool(v: bool) -> Result<SEXP, String> {
    guard_call(|j| sp_r_scalar_lgl(c_int::from(v), j))
}

pub unsafe fn make_real_vec(values: &[f64]) -> Result<SEXP, String> {
    let len = R_xlen_t::try_from(values.len())
        .map_err(|_| "vector length exceeds R limit".to_string())?;
    let mut guard = ProtectGuard::new();
    let vec = guard.protect(guard_call(|j| sp_r_alloc_vector(REALSXP, len, j))?)?;
    if !values.is_empty() {
        let ptr = guard_call(|j| sp_r_real(vec, j))?;
        slice::from_raw_parts_mut(ptr, values.len()).copy_from_slice(values);
    }
    Ok(vec)
}

pub unsafe fn make_int_vec(values: &[i32]) -> Result<SEXP, String> {
    let len = R_xlen_t::try_from(values.len())
        .map_err(|_| "vector length exceeds R limit".to_string())?;
    let mut guard = ProtectGuard::new();
    let vec = guard.protect(guard_call(|j| sp_r_alloc_vector(INTSXP, len, j))?)?;
    if !values.is_empty() {
        let ptr = guard_call(|j| sp_r_integer(vec, j))?;
        slice::from_raw_parts_mut(ptr, values.len()).copy_from_slice(values);
    }
    Ok(vec)
}

pub unsafe fn make_bool_vec(values: &[bool]) -> Result<SEXP, String> {
    let len = R_xlen_t::try_from(values.len())
        .map_err(|_| "vector length exceeds R limit".to_string())?;
    let mut guard = ProtectGuard::new();
    let vec = guard.protect(guard_call(|j| sp_r_alloc_vector(LGLSXP, len, j))?)?;
    if !values.is_empty() {
        let ptr = guard_call(|j| sp_r_logical(vec, j))?;
        let dst = slice::from_raw_parts_mut(ptr, values.len());
        for (slot, &val) in dst.iter_mut().zip(values) {
            *slot = c_int::from(val);
        }
    }
    Ok(vec)
}

pub unsafe fn make_int_matrix_col_major_from_row_major(
    row_major: &[i32],
    nrows: usize,
    ncols: usize,
) -> Result<SEXP, String> {
    let expected = nrows
        .checked_mul(ncols)
        .ok_or_else(|| "matrix dimensions overflow usize".to_string())?;
    if row_major.len() != expected {
        return Err(format!(
            "row-major buffer length {} does not match {} x {}",
            row_major.len(),
            nrows,
            ncols
        ));
    }
    let nr = c_int::try_from(nrows)
        .map_err(|_| "matrix row count exceeds 32-bit R integer".to_string())?;
    let nc = c_int::try_from(ncols)
        .map_err(|_| "matrix column count exceeds 32-bit R integer".to_string())?;
    let mut guard = ProtectGuard::new();
    let mat = guard.protect(guard_call(|j| sp_r_alloc_matrix(INTSXP, nr, nc, j))?)?;
    if expected > 0 {
        let ptr = guard_call(|j| sp_r_integer(mat, j))?;
        let dst = slice::from_raw_parts_mut(ptr, expected);
        for col in 0..ncols {
            let dst_col = &mut dst[col * nrows..(col + 1) * nrows];
            for row in 0..nrows {
                dst_col[row] = row_major[row * ncols + col];
            }
        }
    }
    Ok(mat)
}

pub unsafe fn make_unnamed_list(items: &[SEXP]) -> Result<SEXP, String> {
    let len =
        R_xlen_t::try_from(items.len()).map_err(|_| "list length exceeds R limit".to_string())?;
    let mut guard = ProtectGuard::new();
    let list = guard.protect(guard_call(|j| sp_r_alloc_vector(VECSXP, len, j))?)?;
    for (idx, &val) in items.iter().enumerate() {
        SET_VECTOR_ELT(list, idx as R_xlen_t, val);
    }
    Ok(list)
}

pub unsafe fn make_real_matrix_col_major_from_row_major(
    row_major: &[f64],
    nrows: usize,
    ncols: usize,
) -> Result<SEXP, String> {
    let expected = nrows
        .checked_mul(ncols)
        .ok_or_else(|| "matrix dimensions overflow usize".to_string())?;
    if row_major.len() != expected {
        return Err(format!(
            "row-major buffer length {} does not match {} x {}",
            row_major.len(),
            nrows,
            ncols
        ));
    }
    let nr = c_int::try_from(nrows)
        .map_err(|_| "matrix row count exceeds 32-bit R integer".to_string())?;
    let nc = c_int::try_from(ncols)
        .map_err(|_| "matrix column count exceeds 32-bit R integer".to_string())?;
    let mut guard = ProtectGuard::new();
    let mat = guard.protect(guard_call(|j| sp_r_alloc_matrix(REALSXP, nr, nc, j))?)?;
    if expected > 0 {
        let ptr = guard_call(|j| sp_r_real(mat, j))?;
        let dst = slice::from_raw_parts_mut(ptr, expected);
        for col in 0..ncols {
            let dst_col = &mut dst[col * nrows..(col + 1) * nrows];
            for row in 0..nrows {
                dst_col[row] = row_major[row * ncols + col];
            }
        }
    }
    Ok(mat)
}

pub unsafe fn make_str_vec(items: &[&str]) -> Result<SEXP, String> {
    let len =
        R_xlen_t::try_from(items.len()).map_err(|_| "vector length exceeds R limit".to_string())?;
    let mut guard = ProtectGuard::new();
    let vec = guard.protect(guard_call(|j| sp_r_alloc_vector(STRSXP, len, j))?)?;
    for (idx, item) in items.iter().enumerate() {
        let ch = mk_charsxp(item)?;
        guard_call(|j| sp_r_set_string_elt(vec, idx as R_xlen_t, ch, j))?;
    }
    Ok(vec)
}

pub unsafe fn set_class(obj: SEXP, classes: &[&str]) -> Result<(), String> {
    let mut guard = ProtectGuard::new();
    let cls_vec = guard.protect(make_str_vec(classes)?)?;
    guard_call(|j| sp_r_set_attrib(obj, sp_r_class_sym(), cls_vec, j))?;
    Ok(())
}

/// Build an R named list. Caller is responsible for protecting elements passed inside `entries` if
/// constructed prior to this call, or better yet build entries inside a single `ProtectGuard` before assembling.
pub unsafe fn make_named_list(entries: &[(&str, SEXP)]) -> Result<SEXP, String> {
    let len =
        R_xlen_t::try_from(entries.len()).map_err(|_| "list length exceeds R limit".to_string())?;
    let mut guard = ProtectGuard::new();
    let list = guard.protect(guard_call(|j| sp_r_alloc_vector(VECSXP, len, j))?)?;
    let names = guard.protect(guard_call(|j| sp_r_alloc_vector(STRSXP, len, j))?)?;
    for (idx, &(key, val)) in entries.iter().enumerate() {
        SET_VECTOR_ELT(list, idx as R_xlen_t, val);
        let ch = guard.protect(mk_charsxp(key)?)?;
        guard_call(|j| sp_r_set_string_elt(names, idx as R_xlen_t, ch, j))?;
    }
    guard_call(|j| sp_r_set_attrib(list, sp_r_names_sym(), names, j))?;
    Ok(list)
}

pub unsafe fn make_error_obj(message: &str, class: Option<&str>) -> SEXP {
    let mut guard = ProtectGuard::new();
    let Ok(msg_sexp) = make_scalar_str(message).and_then(|s| guard.protect(s)) else {
        return r_nil();
    };
    let cls_sexp = match class {
        Some(c) => match make_scalar_str(c).and_then(|s| guard.protect(s)) {
            Ok(s) => s,
            Err(_) => return r_nil(),
        },
        None => r_nil(),
    };
    let Ok(obj) = make_named_list(&[("message", msg_sexp), ("class", cls_sexp)]) else {
        return r_nil();
    };
    let Ok(obj) = guard.protect(obj) else {
        return r_nil();
    };
    let _ = set_class(obj, &["spatial_native_error"]);
    obj
}
