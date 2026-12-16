//! CFFI object handles — PyPy: `pypy/module/_cffi_backend/handle.py`.

use pyre_interpreter::PyError;
use pyre_object::PyObjectRef;

use super::cdataobj;
use super::ctypeobj;

/// `handle.py newp_handle`.
pub fn newp_handle(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(args);
    let ct = ctypeobj::ctype_arg(roots.get(base))?;
    if ct.kind != ctypeobj::KIND_POINTER || !ct.has(ctypeobj::CTypeFlags::VOID_PTR) {
        return Err(PyError::type_error(format!(
            "needs 'void *', got '{}'",
            ct.name()
        )));
    }
    Ok(cdataobj::new_cdata_handle(
        roots.get(base),
        roots.get(base + 1),
    ))
}

/// `handle.py from_handle` and `_reveal`.
pub fn from_handle(args: &[PyObjectRef]) -> Result<PyObjectRef, PyError> {
    let cdata = cdataobj::cdata_arg(args[0])?;
    let ct = ctypeobj::ctype_at(cdata.ctype)
        .ok_or_else(|| PyError::system_error("cdata without a ctype"))?;
    if ct.kind != ctypeobj::KIND_POINTER || !ct.has(ctypeobj::CTypeFlags::VOIDCHAR_PTR) {
        return Err(PyError::type_error(format!(
            "expected a 'cdata' object with a 'void *' out of new_handle(), got '{}'",
            ct.name()
        )));
    }
    if cdata.ptr == 0 {
        return Err(PyError::runtime_error(
            "cannot use from_handle() on NULL pointer",
        ));
    }
    let Some(w_handle) = super::hide_reveal::reveal_object(cdata.ptr as *mut u8) else {
        return Err(PyError::system_error(
            "ffi.from_handle(): dead or bogus object handle",
        ));
    };
    Ok(cdataobj::cdata_arg(w_handle)?.w_keepalive)
}
