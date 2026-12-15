//! CFFI global-variable support — PyPy: `pypy/module/_cffi_backend/cglob.py`.

use pyre_interpreter::PyError;
use pyre_object::PyObjectRef;

use super::{cdataobj, ctypeobj, ffi_obj, newtype};

/// `W_GlobSupport`.
#[pyre_interpreter::pyre_class("_cffi_backend.__FFIGlobSupport")]
/// `W_GlobSupport._immutable_fields_` names `w_ctype`, `ptr`, `fetch_addr`.
/// `ptr` is `rffi.CCHARP` and `fetch_addr` is `rffi.VOIDP`: both are
/// integer-kind addresses, same bank as `W_CData._ptr`, so a Getfield of
/// either is `GetfieldGcI` and the optimizer can `make_equal_to` them.
#[majit_macros::jit_immutable_fields("w_ctype", "ptr", "fetch_addr")]
#[derive(Default)]
pub struct W_GlobSupport {
    pub w_name: PyObjectRef,
    pub w_ctype: PyObjectRef,
    /// `W_GlobSupport.ptr` — `rffi.CCHARP`. Stored as `usize` so a null
    /// test is `== 0` (`GetfieldGcI`) rather than `is_null()` on `*mut u8`
    /// (`GetfieldGcR`), which panics `make_equal_to` against the integer
    /// load used as the raw store/load address.
    pub ptr: usize,
    /// `W_GlobSupport.fetch_addr` — `rffi.VOIDP`.
    pub fetch_addr: usize,
}

/// `@unwrap_spec(w_glob=W_GlobSupport)` miss — `oefmt`.
#[majit_macros::dont_look_inside]
fn pyerror_expected_glob_to_exc_object(_w_got: PyObjectRef) -> PyObjectRef {
    PyError::type_error("expected an FFI global-variable support object").to_exc_object()
}

fn glob_arg(w_glob: PyObjectRef) -> Result<&'static mut W_GlobSupport, PyError> {
    match W_GlobSupport::from_obj(w_glob) {
        Some(glob) => Ok(glob),
        None => {
            Err(unsafe { PyError::from_exc_object(pyerror_expected_glob_to_exc_object(w_glob)) })
        }
    }
}

pub fn new_glob(
    name: &str,
    w_ctype: PyObjectRef,
    ptr: *mut u8,
    fetch_addr: *mut u8,
) -> PyObjectRef {
    let _ = glob_type();
    let roots = pyre_object::gc_roots::push_roots();
    let ctype_slot = roots.base();
    let _ = roots.pin_root(w_ctype);
    let name_slot = ctype_slot + 1;
    let _ = roots.pin_root(pyre_object::w_str_new(name));
    let obj = W_GlobSupport::allocate_stable(W_GlobSupport {
        ptr: ptr as usize,
        fetch_addr: fetch_addr as usize,
        ..Default::default()
    });
    let glob = W_GlobSupport::from_obj(obj).expect("allocate_stable returns this layout");
    glob.w_name = roots.get(name_slot);
    glob.w_ctype = roots.get(ctype_slot);
    pyre_object::gc_hook::try_gc_write_barrier_managed(obj as pyre_object::gc_hook::GCREF);
    obj
}

/// `pypy__cffi_fetch_var`: GIL-releasing call through the fetch-addr
/// function pointer. `dont_look_inside` keeps the `extern "C"` dyn call
/// out of `fetch_global_var_addr`'s JitCode (`llexternal`).
#[majit_macros::dont_look_inside]
fn pypy_cffi_fetch_var(fetch_addr: *mut u8) -> *mut u8 {
    type FetchAddr = unsafe extern "C" fn() -> *mut u8;
    let fetch_addr: FetchAddr = unsafe { core::mem::transmute(fetch_addr) };
    let _blocked = pyre_interpreter::module::thread::before_external_block();
    unsafe { fetch_addr() }
}

/// `oefmt(..., "global variable '%s' is at address NULL")`.
#[majit_macros::dont_look_inside]
fn null_global_var_error(w_name: PyObjectRef) -> PyError {
    let name = pyre_interpreter::baseobjspace::text_w(w_name)
        .map(|s| s.to_string())
        .unwrap_or_else(|_| "?".to_string());
    ffi_obj::ffi_error(format!("global variable '{name}' is at address NULL"))
}

/// `W_GlobSupport.fetch_global_var_addr`.
pub fn fetch_global_var_addr(w_glob: PyObjectRef) -> Result<*mut u8, PyError> {
    let glob = glob_arg(w_glob)?;
    let result = if glob.ptr != 0 {
        glob.ptr as *mut u8
    } else {
        pypy_cffi_fetch_var(glob.fetch_addr as *mut u8)
    };
    if result.is_null() {
        return Err(null_global_var_error(glob.w_name));
    }
    Ok(result)
}

/// `W_GlobSupport.read_global_var`.
pub fn read_global_var(w_glob: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let glob_slot = roots.base();
    let _ = roots.pin_root(w_glob);
    let glob = glob_arg(roots.get(glob_slot))?;
    // `fetch_global_var_addr`: `if self.ptr` is the traced arm; the
    // `pypy__cffi_fetch_var` llexternal stays on the null arm (`cglob.py`).
    // Joining that residual into `convert_to_object` is
    // `blocker_after_effect` (`analyze_direct_call`), so the null arm
    // returns through a `dont_look_inside` helper the way `_build_attr`
    // does for `_get_attr`.
    if glob.ptr == 0 {
        return read_global_var_via_fetch(roots.get(glob_slot));
    }
    let ptr = glob.ptr;
    let ct = ctypeobj::ctype_arg(glob.w_ctype)?;
    unsafe { ctypeobj::convert_to_object(ct, ptr) }
}

/// Null-`ptr` arm of [`read_global_var`] — `pypy__cffi_fetch_var` then convert.
#[majit_macros::dont_look_inside]
fn read_global_var_via_fetch(w_glob: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let glob_slot = roots.base();
    let _ = roots.pin_root(w_glob);
    let ptr = fetch_global_var_addr(roots.get(glob_slot))?;
    let ct = ctypeobj::ctype_arg(glob_arg(roots.get(glob_slot))?.w_ctype)?;
    unsafe { ctypeobj::convert_to_object(ct, ptr as usize) }
}

/// `W_GlobSupport.write_global_var`.
pub fn write_global_var(w_glob: PyObjectRef, w_newvalue: PyObjectRef) -> Result<(), PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let glob_slot = roots.base();
    let _ = roots.pin_root(w_glob);
    let value_slot = glob_slot + 1;
    let _ = roots.pin_root(w_newvalue);
    let glob = glob_arg(roots.get(glob_slot))?;
    if glob.ptr == 0 {
        return write_global_var_via_fetch(roots.get(glob_slot), roots.get(value_slot));
    }
    let ptr = glob.ptr;
    let ct = ctypeobj::ctype_arg(glob.w_ctype)?;
    unsafe { ctypeobj::convert_from_object(ct, ptr, roots.get(value_slot)) }
}

/// Null-`ptr` arm of [`write_global_var`] — `pypy__cffi_fetch_var` then convert.
#[majit_macros::dont_look_inside]
fn write_global_var_via_fetch(w_glob: PyObjectRef, w_newvalue: PyObjectRef) -> Result<(), PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let glob_slot = roots.base();
    let _ = roots.pin_root(w_glob);
    let value_slot = glob_slot + 1;
    let _ = roots.pin_root(w_newvalue);
    let ptr = fetch_global_var_addr(roots.get(glob_slot))?;
    let ct = ctypeobj::ctype_arg(glob_arg(roots.get(glob_slot))?.w_ctype)?;
    unsafe { ctypeobj::convert_from_object(ct, ptr as usize, roots.get(value_slot)) }
}

/// `W_GlobSupport.address`.
pub fn address(w_glob: PyObjectRef) -> Result<PyObjectRef, PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let glob_slot = roots.base();
    let _ = roots.pin_root(w_glob);
    let ptr = fetch_global_var_addr(roots.get(glob_slot))?;
    let w_ctypeptr = newtype::new_pointer_type(glob_arg(roots.get(glob_slot))?.w_ctype)?;
    Ok(cdataobj::new_cdata(ptr as usize, w_ctypeptr))
}

static GLOB_TYPE_OBJ: pyre_object::gc_roots::RootedOnceRef =
    pyre_object::gc_roots::RootedOnceRef::new();

/// `_cffi_backend.__FFIGlobSupport`.
pub fn glob_type() -> PyObjectRef {
    GLOB_TYPE_OBJ.get_or_init(|| {
        let tp = pyre_interpreter::typedef::make_builtin_type_with_layout(
            "_cffi_backend.__FFIGlobSupport",
            |_| {},
            pyre_interpreter::typedef::w_object(),
            <W_GlobSupport as pyre_object::lltype::PyreClassPyTypeOf>::PYTYPE,
        );
        pyre_object::pyobject::set_instantiate(
            unsafe { &*<W_GlobSupport as pyre_object::lltype::PyreClassPyTypeOf>::PYTYPE },
            tp,
        );
        unsafe {
            pyre_object::w_type_set_disallow_instantiation(tp);
            pyre_object::w_type_set_acceptable_as_base_class(tp, false);
        }
        tp
    })
}
