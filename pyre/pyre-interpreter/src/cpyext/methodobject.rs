//! The `PyCFunction` carrier -- PyPy `cpyext/methodobject.py`.
//!
//! `W_PyCFunctionObject` is the interp-level class holding the `PyMethodDef`
//! pointer, the bound `self` and the defining module.  `W_PyCBuiltinMethodObject`
//! is the bound `builtin_method` a `METH_METHOD` row is handed; `W_PyCMethodObject`
//! / `W_PyCClassMethodObject` are the unbound `tp_methods` descriptors.

use super::pyobject::{self, CPyObject};
use pyre_object::lltype::PyreClassPyTypeOf;
use pyre_object::{PyObject, PyObjectRef};
use std::ffi::{CStr, c_char, c_int, c_void};

bitflags::bitflags! {
    /// The `methodobject.h` flags a `PyMethodDef` row carries in `ml_flags`.
    ///
    /// Two places spell this table: the header an extension compiles against
    /// and this declaration.  `every_meth_flag_is_the_bit_the_header_gives_it`
    /// compares the two, walking `Flags::FLAGS` rather than a list somebody
    /// has to remember to extend.
    ///
    /// Four of them name a calling convention rather than a property --
    /// `METH_VARARGS`, `METH_NOARGS`, `METH_O`, `METH_FASTCALL` -- and a row
    /// may name exactly one; the rest modify it.
    #[repr(transparent)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct MethFlags: c_int {
        const METH_VARARGS = 0x0001;
        const METH_KEYWORDS = 0x0002;
        const METH_NOARGS = 0x0004;
        const METH_O = 0x0008;
        const METH_CLASS = 0x0010;
        const METH_STATIC = 0x0020;
        const METH_COEXIST = 0x0040;
        const METH_FASTCALL = 0x0080;
        /// The method is handed the class defining it beside its receiver, and
        /// so carries a `PyCMethodObject` rather than a `PyCFunctionObject`.
        const METH_METHOD = 0x0200;
    }
}

/// C writes `ml_flags` through its own `int` declaration, so the field the
/// mirror hands it has to be that word and nothing wider or narrower.
const _: () = assert!(size_of::<MethFlags>() == size_of::<c_int>());
const _: () = assert!(align_of::<MethFlags>() == align_of::<c_int>());

/// One row of a `PyMethodDef` table.
#[repr(C)]
pub struct CPyMethodDef {
    pub ml_name: *const c_char,
    pub ml_meth: *const c_void,
    pub ml_flags: MethFlags,
    pub ml_doc: *const c_char,
}

/// `methodobject.py W_PyCFunctionObject`.
///
/// Fields follow upstream (`ml`, `flags` are `_immutable_fields_`, `w_self`,
/// `w_module`).  A typed payload is not reachable from Python, so the row is
/// held by pointer the way upstream holds it.
#[crate::pyre_class("builtin_function_or_method")]
pub struct W_PyCFunctionObject {
    /// `W_PyCFunctionObject.ml`
    pub ml: *mut CPyMethodDef,
    /// `W_PyCFunctionObject.flags`
    pub flags: MethFlags,
    /// `W_PyCFunctionObject.w_self`
    pub w_self: PyObjectRef,
    /// `W_PyCFunctionObject.w_module`
    pub w_module: PyObjectRef,
    /// `W_PyCFunctionObject.name` — `charp2str(ml.c_ml_name)` in `__init__`.
    pub name: PyObjectRef,
    /// `W_PyCFunctionObject.qualname`
    pub qualname: PyObjectRef,
}

/// The `builtin_method` carrier `PyCMethod_New` returns; upstream returns
/// `W_PyCMethodObject` itself, split here because the bound object's type is
/// `builtin_method`.
#[crate::pyre_class("builtin_method")]
pub struct W_PyCBuiltinMethodObject {
    /// `W_PyCFunctionObject.ml`
    pub ml: *mut CPyMethodDef,
    /// `W_PyCFunctionObject.flags`
    pub flags: MethFlags,
    /// `W_PyCFunctionObject.w_self`
    pub w_self: PyObjectRef,
    /// `W_PyCFunctionObject.w_module`
    pub w_module: PyObjectRef,
    /// `W_PyCFunctionObject.name` — `charp2str(ml.c_ml_name)` in `__init__`.
    pub name: PyObjectRef,
    /// `W_PyCFunctionObject.qualname`
    pub qualname: PyObjectRef,
    /// `W_PyCMethodObject.w_objclass`
    pub w_objclass: PyObjectRef,
}

/// `methodobject.py W_PyCMethodObject` — the `method_descriptor` a `tp_methods`
/// row becomes.  The function-carrier prefix is stored so a bind can copy it.
#[crate::pyre_class("method_descriptor")]
pub struct W_PyCMethodObject {
    /// `W_PyCFunctionObject.ml`
    pub ml: *mut CPyMethodDef,
    /// `W_PyCFunctionObject.flags`
    pub flags: MethFlags,
    /// `W_PyCFunctionObject.w_self` — null on an unbound descriptor.
    pub w_self: PyObjectRef,
    /// `W_PyCFunctionObject.w_module` — null on an unbound descriptor.
    pub w_module: PyObjectRef,
    /// `W_PyCFunctionObject.name` — `charp2str(ml.c_ml_name)` in `__init__`.
    pub name: PyObjectRef,
    /// `descr_get_qualname` cache (`d_qualname`); null until first read.
    pub qualname: PyObjectRef,
    /// `W_PyCMethodObject.w_objclass`
    pub w_objclass: PyObjectRef,
}

/// `methodobject.py W_PyCClassMethodObject` — the `classmethod_descriptor` a
/// `METH_CLASS` row becomes.
#[crate::pyre_class("classmethod_descriptor")]
pub struct W_PyCClassMethodObject {
    /// `W_PyCFunctionObject.ml`
    pub ml: *mut CPyMethodDef,
    /// `W_PyCFunctionObject.flags`
    pub flags: MethFlags,
    /// `W_PyCFunctionObject.w_self` — null on an unbound descriptor.
    pub w_self: PyObjectRef,
    /// `W_PyCFunctionObject.w_module` — null on an unbound descriptor.
    pub w_module: PyObjectRef,
    /// `W_PyCFunctionObject.name` — `charp2str(ml.c_ml_name)` in `__init__`.
    pub name: PyObjectRef,
    /// `descr_get_qualname` cache (`d_qualname`); null until first read.
    pub qualname: PyObjectRef,
    /// `W_PyCClassMethodObject.w_objclass`
    pub w_objclass: PyObjectRef,
}

const _: () = {
    assert!(
        std::mem::offset_of!(W_PyCBuiltinMethodObject, ml)
            == std::mem::offset_of!(W_PyCFunctionObject, ml)
    );
    assert!(
        std::mem::offset_of!(W_PyCBuiltinMethodObject, flags)
            == std::mem::offset_of!(W_PyCFunctionObject, flags)
    );
    assert!(
        std::mem::offset_of!(W_PyCBuiltinMethodObject, w_self)
            == std::mem::offset_of!(W_PyCFunctionObject, w_self)
    );
    assert!(
        std::mem::offset_of!(W_PyCBuiltinMethodObject, w_module)
            == std::mem::offset_of!(W_PyCFunctionObject, w_module)
    );
    assert!(
        std::mem::offset_of!(W_PyCBuiltinMethodObject, name)
            == std::mem::offset_of!(W_PyCFunctionObject, name)
    );
    assert!(
        std::mem::offset_of!(W_PyCBuiltinMethodObject, qualname)
            == std::mem::offset_of!(W_PyCFunctionObject, qualname)
    );
    assert!(
        std::mem::offset_of!(W_PyCMethodObject, ml)
            == std::mem::offset_of!(W_PyCFunctionObject, ml)
    );
    assert!(
        std::mem::offset_of!(W_PyCMethodObject, flags)
            == std::mem::offset_of!(W_PyCFunctionObject, flags)
    );
    assert!(
        std::mem::offset_of!(W_PyCMethodObject, w_self)
            == std::mem::offset_of!(W_PyCFunctionObject, w_self)
    );
    assert!(
        std::mem::offset_of!(W_PyCMethodObject, w_module)
            == std::mem::offset_of!(W_PyCFunctionObject, w_module)
    );
    assert!(
        std::mem::offset_of!(W_PyCMethodObject, name)
            == std::mem::offset_of!(W_PyCFunctionObject, name)
    );
    assert!(
        std::mem::offset_of!(W_PyCMethodObject, qualname)
            == std::mem::offset_of!(W_PyCFunctionObject, qualname)
    );
    assert!(
        std::mem::offset_of!(W_PyCClassMethodObject, ml)
            == std::mem::offset_of!(W_PyCFunctionObject, ml)
    );
    assert!(
        std::mem::offset_of!(W_PyCClassMethodObject, flags)
            == std::mem::offset_of!(W_PyCFunctionObject, flags)
    );
    assert!(
        std::mem::offset_of!(W_PyCClassMethodObject, w_self)
            == std::mem::offset_of!(W_PyCFunctionObject, w_self)
    );
    assert!(
        std::mem::offset_of!(W_PyCClassMethodObject, w_module)
            == std::mem::offset_of!(W_PyCFunctionObject, w_module)
    );
    assert!(
        std::mem::offset_of!(W_PyCClassMethodObject, name)
            == std::mem::offset_of!(W_PyCFunctionObject, name)
    );
    assert!(
        std::mem::offset_of!(W_PyCClassMethodObject, qualname)
            == std::mem::offset_of!(W_PyCFunctionObject, qualname)
    );
};

impl W_PyCMethodObject {
    /// Unbound `method_descriptor` for a `tp_methods` row.  The type must
    /// already have been minted so `allocate` can read `get_instantiate`.
    pub(super) fn new_unbound(ml: *mut CPyMethodDef, w_objclass: PyObjectRef) -> PyObjectRef {
        let flags = unsafe { (*ml).ml_flags };
        let _roots = pyre_object::gc_roots::push_roots();
        let class_slot = pyre_object::gc_roots::pin_roots(&[w_objclass]);
        let name = snapshot_ml_name(ml);
        let slot = pyre_object::gc_roots::pin_roots(&[
            pyre_object::gc_roots::shadow_stack_get(class_slot),
            name,
        ]);
        let _ = super::typeobject::method_descriptor_type();
        Self::allocate(Self {
            ob: PyObject::EMPTY,
            ml,
            flags,
            w_self: pyre_object::PY_NULL,
            w_module: pyre_object::PY_NULL,
            name: pyre_object::gc_roots::shadow_stack_get(slot + 1),
            qualname: pyre_object::PY_NULL,
            w_objclass: pyre_object::gc_roots::shadow_stack_get(slot),
        })
    }
}

impl W_PyCClassMethodObject {
    /// Unbound `classmethod_descriptor` for a `METH_CLASS` row.  The type must
    /// already have been minted so `allocate` can read `get_instantiate`.
    pub(super) fn new_unbound(ml: *mut CPyMethodDef, w_objclass: PyObjectRef) -> PyObjectRef {
        let flags = unsafe { (*ml).ml_flags };
        let _roots = pyre_object::gc_roots::push_roots();
        let class_slot = pyre_object::gc_roots::pin_roots(&[w_objclass]);
        let name = snapshot_ml_name(ml);
        let slot = pyre_object::gc_roots::pin_roots(&[
            pyre_object::gc_roots::shadow_stack_get(class_slot),
            name,
        ]);
        let _ = super::typeobject::classmethod_descriptor_type();
        Self::allocate(Self {
            ob: PyObject::EMPTY,
            ml,
            flags,
            w_self: pyre_object::PY_NULL,
            w_module: pyre_object::PY_NULL,
            name: pyre_object::gc_roots::shadow_stack_get(slot + 1),
            qualname: pyre_object::PY_NULL,
            w_objclass: pyre_object::gc_roots::shadow_stack_get(slot),
        })
    }
}

static PYCFUNCTION_TYPE_OBJ: pyre_object::gc_roots::RootedOnceRef =
    pyre_object::gc_roots::RootedOnceRef::new();
static PYCMETHOD_TYPE_OBJ: pyre_object::gc_roots::RootedOnceRef =
    pyre_object::gc_roots::RootedOnceRef::new();

/// `typeobject.py SIGNATURE_MARKER`.
const SIGNATURE_MARKER: &str = ")\n--\n\n";

fn undotted_name(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

/// `typeobject.py extract_doc`.
pub(super) fn extract_doc<'a>(raw_doc: &'a str, name: &str) -> Option<&'a str> {
    let name = undotted_name(name);
    let mut doc = raw_doc;
    let prefix = format!("{name}(");
    if raw_doc.starts_with(&prefix)
        && let Some(end_sig) = raw_doc.find(SIGNATURE_MARKER)
        && end_sig > 0
    {
        doc = &raw_doc[end_sig + SIGNATURE_MARKER.len()..];
    }
    if doc.is_empty() { None } else { Some(doc) }
}

/// `typeobject.py extract_txtsig`.
pub(super) fn extract_txtsig<'a>(raw_doc: &'a str, name: &str) -> Option<&'a str> {
    let name = undotted_name(name);
    let prefix = format!("{name}(");
    if raw_doc.starts_with(&prefix)
        && let Some(end_sig) = raw_doc.find(SIGNATURE_MARKER)
        && end_sig > 0
    {
        return Some(&raw_doc[name.len()..end_sig + 1]);
    }
    None
}

/// Copied-out view of the function fields, from either carrier layout.
#[derive(Clone, Copy)]
struct CFunctionView {
    ml: *mut CPyMethodDef,
    w_self: PyObjectRef,
    w_module: PyObjectRef,
    w_objclass: Option<PyObjectRef>,
    name: PyObjectRef,
    qualname: PyObjectRef,
}

fn cfunction_view(obj: PyObjectRef) -> Option<CFunctionView> {
    if let Some(function) = W_PyCFunctionObject::from_obj(obj) {
        return Some(CFunctionView {
            ml: function.ml,
            w_self: function.w_self,
            w_module: function.w_module,
            w_objclass: None,
            name: function.name,
            qualname: function.qualname,
        });
    }
    let method = W_PyCBuiltinMethodObject::from_obj(obj)?;
    let class = method.w_objclass;
    let w_objclass = if !class.is_null() && unsafe { pyre_object::is_type(class) } {
        Some(class)
    } else {
        None
    };
    Some(CFunctionView {
        ml: method.ml,
        w_self: method.w_self,
        w_module: method.w_module,
        w_objclass,
        name: method.name,
        qualname: method.qualname,
    })
}

fn self_or_none(w_self: PyObjectRef) -> PyObjectRef {
    if w_self.is_null() {
        pyre_object::w_none()
    } else {
        w_self
    }
}

fn module_or_none(w_module: PyObjectRef) -> PyObjectRef {
    if w_module.is_null() {
        pyre_object::w_none()
    } else {
        w_module
    }
}

/// `W_PyCFunctionObject.fset_module` / `fdel_module`.
fn set_w_module(obj: PyObjectRef, w_module: PyObjectRef) {
    if let Some(function) = W_PyCFunctionObject::from_obj(obj) {
        function.w_module = w_module;
    } else if let Some(method) = W_PyCBuiltinMethodObject::from_obj(obj) {
        method.w_module = w_module;
    } else {
        return;
    }
    pyre_object::gc_hook::try_gc_write_barrier(obj as pyre_object::gc_hook::GCREF);
}

fn stored_or_none(value: PyObjectRef) -> PyObjectRef {
    if value.is_null() {
        pyre_object::w_none()
    } else {
        value
    }
}

fn ml_raw_doc(ml: *mut CPyMethodDef) -> Option<String> {
    if ml.is_null() {
        return None;
    }
    let pointer = unsafe { (*ml).ml_doc };
    if pointer.is_null() {
        return None;
    }
    Some(
        unsafe { CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned(),
    )
}

fn fget_name(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[1]) else {
        return Err(crate::PyError::type_error(
            "descriptor '__name__' requires a 'builtin_function_or_method' object",
        ));
    };
    Ok(stored_or_none(view.name))
}

fn fget_qualname(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[1]) else {
        return Err(crate::PyError::type_error(
            "descriptor '__qualname__' requires a 'builtin_function_or_method' object",
        ));
    };
    Ok(stored_or_none(view.qualname))
}

/// `W_PyCFunctionObject.get_doc`
fn fget_doc(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[1]) else {
        return Err(crate::PyError::type_error(
            "descriptor '__doc__' requires a 'builtin_function_or_method' object",
        ));
    };
    let Some(raw) = ml_raw_doc(view.ml) else {
        return Ok(pyre_object::w_none());
    };
    let name = name_text(view.name);
    match extract_doc(&raw, &name) {
        Some(doc) => Ok(pyre_object::w_str_new_managed(doc)),
        None => Ok(pyre_object::w_none()),
    }
}

/// `W_PyCFunctionObject.get_txtsig`
fn fget_txtsig(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[1]) else {
        return Err(crate::PyError::type_error(
            "descriptor '__text_signature__' requires a 'builtin_function_or_method' object",
        ));
    };
    let Some(raw) = ml_raw_doc(view.ml) else {
        return Ok(pyre_object::w_none());
    };
    let name = name_text(view.name);
    match extract_txtsig(&raw, &name) {
        Some(sig) => Ok(pyre_object::w_str_new_managed(sig)),
        None => Ok(pyre_object::w_none()),
    }
}

fn fget_self(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[1]) else {
        return Err(crate::PyError::type_error(
            "descriptor '__self__' requires a 'builtin_function_or_method' object",
        ));
    };
    Ok(self_or_none(view.w_self))
}

/// `W_PyCFunctionObject.fget_module`
fn fget_module(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[1]) else {
        return Err(crate::PyError::type_error(
            "descriptor '__module__' requires a 'builtin_function_or_method' object",
        ));
    };
    Ok(module_or_none(view.w_module))
}

/// `W_PyCFunctionObject.fset_module`
fn fset_module(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    if cfunction_view(args[1]).is_none() {
        return Err(crate::PyError::type_error(
            "descriptor '__module__' requires a 'builtin_function_or_method' object",
        ));
    }
    set_w_module(args[1], args[2]);
    Ok(pyre_object::w_none())
}

/// `W_PyCFunctionObject.fdel_module`
fn fdel_module(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    if cfunction_view(args[1]).is_none() {
        return Err(crate::PyError::type_error(
            "descriptor '__module__' requires a 'builtin_function_or_method' object",
        ));
    }
    set_w_module(args[1], pyre_object::w_none());
    Ok(pyre_object::w_none())
}

pub(super) fn install_named_getset(
    ns_slot: usize,
    name: &'static str,
    getter: fn(&[PyObjectRef]) -> Result<PyObjectRef, crate::PyError>,
) {
    let _roots = pyre_object::gc_roots::push_roots();
    let get = crate::make_builtin_function_with_arity(name, getter, 2);
    let get_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(get);
    unsafe {
        crate::__pyre_put_new!(
            ns_slot,
            name,
            crate::typedef::make_getset_descriptor_named(
                pyre_object::gc_roots::shadow_stack_get(get_slot),
                name,
            )
        );
    }
}

fn install_module_getset(ns_slot: usize) {
    let _roots = pyre_object::gc_roots::push_roots();
    let get = crate::make_builtin_function_with_arity("__module__", fget_module, 2);
    let get_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(get);
    let set = crate::make_builtin_function_with_arity("__module__", fset_module, 3);
    let set_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(set);
    let del = crate::make_builtin_function_with_arity("__module__", fdel_module, 2);
    let del_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(del);
    unsafe {
        crate::__pyre_put_new!(
            ns_slot,
            "__module__",
            crate::typedef::make_getset_property_named(
                pyre_object::gc_roots::shadow_stack_get(get_slot),
                pyre_object::gc_roots::shadow_stack_get(set_slot),
                pyre_object::gc_roots::shadow_stack_get(del_slot),
                "__module__",
            )
        );
    }
}

fn fill_pycfunction_ns(ns: PyObjectRef) {
    let _root_scope = pyre_object::gc_roots::push_roots();
    let ns_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(ns);
    unsafe {
        crate::__pyre_put_new!(
            ns_slot,
            "__call__",
            crate::gateway::make_builtin_function_passthrough1(
                "__call__",
                descr_call,
                descr_call_args,
            )
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__repr__",
            crate::make_builtin_function_with_arity("__repr__", descr_repr, 1)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__reduce__",
            crate::make_builtin_function_with_arity("__reduce__", descr_reduce, 1)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__eq__",
            crate::make_builtin_function_with_arity("__eq__", descr_eq, 2)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__ne__",
            crate::make_builtin_function_with_arity("__ne__", descr_ne, 2)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__lt__",
            crate::make_builtin_function_with_arity("__lt__", descr_order, 2)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__le__",
            crate::make_builtin_function_with_arity("__le__", descr_order, 2)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__gt__",
            crate::make_builtin_function_with_arity("__gt__", descr_order, 2)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__ge__",
            crate::make_builtin_function_with_arity("__ge__", descr_order, 2)
        );
        crate::__pyre_put_new!(
            ns_slot,
            "__hash__",
            crate::make_builtin_function_with_arity("__hash__", descr_hash, 1)
        );
    }
    install_named_getset(ns_slot, "__name__", fget_name);
    install_named_getset(ns_slot, "__qualname__", fget_qualname);
    install_named_getset(ns_slot, "__doc__", fget_doc);
    install_named_getset(ns_slot, "__text_signature__", fget_txtsig);
    install_named_getset(ns_slot, "__self__", fget_self);
    install_module_getset(ns_slot);
}

/// The carrier type, named as upstream names its typedef.
///
/// This is what `PyCFunction_Type` names, and so what `PyCFunction_Check`
/// answers for.  An interpreter builtin such as `len` is a *different*
/// `builtin_function_or_method` and answers no: it carries no `PyMethodDef`,
/// so an entry point that agreed it was one would then have nothing to hand
/// back from `PyCFunction_GetFunction` but an error, which a caller spelling
/// the two as one expression does not look for.
pub fn pycfunction_type() -> PyObjectRef {
    PYCFUNCTION_TYPE_OBJ.get_or_init(new_pycfunction_type)
}

fn new_pycfunction_type() -> PyObjectRef {
    // [3.15-spec] The typedefs of `W_PyCFunctionObject` and
    // `BuiltinFunction` are unrelated, and `inspect.py` asks
    // `is_cpyext_builtin_function` beside `types.BuiltinFunctionType`.
    // `PyCFunction_Type` is the type of both kinds, so `isinstance` with
    // `types.BuiltinFunctionType` has to hold. The `isbuiltin` cases of
    // `cpyext/test_type_dict.py`, measured on 3.15t, require that. No JIT
    // hint reads the base.
    let tp = crate::typedef::builtin_type_or_alloc_failed(
        crate::typedef::make_builtin_type_with_layout(
            "builtin_function_or_method",
            fill_pycfunction_ns,
            crate::typedef::gettypeobject(&crate::function::BUILTIN_FUNCTION_TYPE),
            <W_PyCFunctionObject as PyreClassPyTypeOf>::PYTYPE,
        ),
    );
    pyre_object::pyobject::set_instantiate(&PYCFUNCTIONOBJECT_TYPE, tp);
    unsafe { pyre_object::w_type_set_acceptable_as_base_class(tp, false) };
    // The payload has no lifeline.
    unsafe { pyre_object::typeobject::w_type_set_weakrefable(tp, false) };
    tp
}

/// The carrier a `METH_METHOD` row gets, which is everything `pycfunction_type`
/// carries plus the class the definition was declared in.
///
/// This is what `PyCMethod_Type` names, and it derives from
/// `PyCFunction_Type`, so `PyCFunction_Check` answers yes for one.
pub fn pycmethod_type() -> PyObjectRef {
    PYCMETHOD_TYPE_OBJ.get_or_init(new_pycmethod_type)
}

fn new_pycmethod_type() -> PyObjectRef {
    let tp = crate::typedef::builtin_type_or_alloc_failed(
        crate::typedef::make_builtin_type_with_layout(
            "builtin_method",
            |_ns| {},
            pycfunction_type(),
            <W_PyCBuiltinMethodObject as PyreClassPyTypeOf>::PYTYPE,
        ),
    );
    pyre_object::pyobject::set_instantiate(&PYCBUILTINMETHODOBJECT_TYPE, tp);
    unsafe { pyre_object::w_type_set_acceptable_as_base_class(tp, false) };
    unsafe { pyre_object::typeobject::w_type_set_weakrefable(tp, false) };
    tp
}

/// Whether `carrier` is one of this module's own typed payloads.
fn is_carrier(carrier: PyObjectRef) -> bool {
    W_PyCFunctionObject::from_obj(carrier).is_some()
        || W_PyCBuiltinMethodObject::from_obj(carrier).is_some()
}

/// The `PyMethodDef` behind `object`, or NULL with a `SystemError` when
/// nothing is.
///
/// The type is checked before the payload is read: `space.interp_w(
/// W_PyCFunctionObject, w_obj)` is what upstream's accessors open with, and
/// without it any object would be asked for a C function pointer.
fn checked_method_def(object: *mut CPyObject) -> Option<*mut CPyMethodDef> {
    let object = unsafe { pyobject::from_ref(object) };
    let definition = is_carrier(object).then(|| method_def(object)).flatten();
    if definition.is_none() {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            "bad argument to internal function",
        ));
    }
    definition
}

/// `methodobject.py PyCFunction_GetFunction(object)` — the C function the
/// carrier calls.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyCFunction_GetFunction(object: *mut CPyObject) -> *mut c_void {
    match checked_method_def(object) {
        Some(definition) => (unsafe { (*definition).ml_meth }) as *mut c_void,
        None => std::ptr::null_mut(),
    }
}

/// `PyCFunction_GetFlags(object)` — the `METH_*` set the definition carries.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyCFunction_GetFlags(object: *mut CPyObject) -> c_int {
    match checked_method_def(object) {
        Some(definition) => unsafe { (*definition).ml_flags }.bits(),
        None => -1,
    }
}

/// `PyCFunction_GetSelf(object)` — the receiver the carrier was bound to,
/// borrowed, and NULL for a definition declared `METH_STATIC`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyCFunction_GetSelf(object: *mut CPyObject) -> *mut CPyObject {
    let Some(definition) = checked_method_def(object) else {
        return std::ptr::null_mut();
    };
    if unsafe { (*definition).ml_flags }.contains(MethFlags::METH_STATIC) {
        return std::ptr::null_mut();
    }
    let carrier = unsafe { pyobject::from_ref(object) };
    match cfunction_view(carrier) {
        Some(view) if !view.w_self.is_null() => pyobject::borrow_from(object, view.w_self),
        _ => std::ptr::null_mut(),
    }
}

/// `PyMethodDescr_Check(op)` — a descriptor built from a `PyMethodDef` row.
///
/// # Safety
/// `object` must be null or a live reference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyMethodDescr_Check(object: *mut CPyObject) -> c_int {
    let object = unsafe { pyobject::from_ref(object) };
    (!object.is_null()
        && unsafe {
            crate::baseobjspace::issubtype_w(
                crate::objspace::std::mapdict::instance_getclass(object),
                super::typeobject::method_descriptor_type(),
            )
        }) as c_int
}

/// `PyMethodDescr_CheckExact(op)`.
///
/// # Safety
/// `object` must be null or a live reference.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyMethodDescr_CheckExact(object: *mut CPyObject) -> c_int {
    let object = unsafe { pyobject::from_ref(object) };
    (!object.is_null()
        && unsafe { crate::objspace::std::mapdict::instance_getclass(object) }
            == super::typeobject::method_descriptor_type()) as c_int
}

/// `methodobject.py PyDescr_NewMethod(type, method)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyDescr_NewMethod(
    tp: *mut super::typeobject::CPyTypeObject,
    method: *mut CPyMethodDef,
) -> *mut CPyObject {
    unsafe {
        descriptor_over(
            super::typeobject::method_descriptor_type(),
            tp,
            method,
            "PyDescr_NewMethod",
        )
    }
}

/// `methodobject.py PyDescr_NewClassMethod(type, method)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyDescr_NewClassMethod(
    tp: *mut super::typeobject::CPyTypeObject,
    method: *mut CPyMethodDef,
) -> *mut CPyObject {
    unsafe {
        descriptor_over(
            super::typeobject::classmethod_descriptor_type(),
            tp,
            method,
            "PyDescr_NewClassMethod",
        )
    }
}

/// The descriptor `carrier_type` makes of `method` declared in `tp`, which is
/// everything the two entry points above share.
///
/// # Safety
/// `tp` must be null or a live type mirror, and `method` null or a live row.
unsafe fn descriptor_over(
    carrier_type: PyObjectRef,
    tp: *mut super::typeobject::CPyTypeObject,
    method: *mut CPyMethodDef,
    entry_point: &str,
) -> *mut CPyObject {
    let w_type = unsafe { pyobject::from_ref(tp as *mut CPyObject) };
    if method.is_null() || w_type.is_null() || !unsafe { pyre_object::is_type(w_type) } {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            format!("bad argument to {entry_point}"),
        ));
        return std::ptr::null_mut();
    }
    pyobject::make_ref(super::typeobject::new_method_descriptor(
        carrier_type,
        w_type,
        method,
    ))
}

/// `methodobject.py PyClassMethod_New(f)` — `classmethod(f)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyClassMethod_New(function: *mut CPyObject) -> *mut CPyObject {
    unsafe { wrapped_in(function, &pyre_object::function::CLASSMETHOD_TYPE) }
}

/// `methodobject.py PyStaticMethod_New(f)` — `staticmethod(f)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyStaticMethod_New(function: *mut CPyObject) -> *mut CPyObject {
    unsafe { wrapped_in(function, &pyre_object::function::STATICMETHOD_TYPE) }
}

/// `wrapper(function)` — the two above differ only in which class wraps.
///
/// # Safety
/// `function` must be null or a live reference.
unsafe fn wrapped_in(
    function: *mut CPyObject,
    wrapper: &'static pyre_object::pyobject::PyType,
) -> *mut CPyObject {
    let Some(function) = super::object::argument(function) else {
        return std::ptr::null_mut();
    };
    let wrapper = crate::typedef::gettypeobject(wrapper);
    super::object::result(crate::call::call_function_impl_result(wrapper, &[function]))
}

/// `PyCFunction_New(ml, self)` — the callable a `PyMethodDef` row describes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyCFunction_New(
    method: *mut CPyMethodDef,
    receiver: *mut CPyObject,
) -> *mut CPyObject {
    unsafe { PyCFunction_NewEx(method, receiver, std::ptr::null_mut()) }
}

/// `PyCFunction_NewEx(ml, self, module)` — the same, naming the module the
/// definition came from.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyCFunction_NewEx(
    method: *mut CPyMethodDef,
    receiver: *mut CPyObject,
    module: *mut CPyObject,
) -> *mut CPyObject {
    if method.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    unsafe { PyCMethod_New(method, receiver, module, std::ptr::null_mut()) }
}

/// `methodobject.py PyCMethod_New(ml, self, module, cls)` — the same,
/// naming the class a `METH_METHOD` definition was declared in.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyCMethod_New(
    method: *mut CPyMethodDef,
    receiver: *mut CPyObject,
    module: *mut CPyObject,
    class: *mut super::typeobject::CPyTypeObject,
) -> *mut CPyObject {
    if method.is_null() {
        unsafe { super::pyerrors::PyErr_BadInternalCall() };
        return std::ptr::null_mut();
    }
    let class = class as *mut CPyObject;
    super::object::realize_all([receiver, module, class]);
    let receiver = unsafe { pyobject::from_ref(receiver) };
    let module = unsafe { pyobject::from_ref(module) };
    let class = unsafe { pyobject::from_ref(class) };
    if !class.is_null() && !unsafe { pyre_object::is_type(class) } {
        super::pyerrors::set_pending_error(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            "bad argument to PyCMethod_New",
        ));
        return std::ptr::null_mut();
    }
    let module = if module.is_null() {
        pyre_object::w_none()
    } else {
        module
    };
    let class = (!class.is_null()).then_some(class);
    super::object::result(new_pycfunction_in_class(
        method, receiver, module, class, None,
    ))
}

/// `methodobject.py call_noargs PyCMethod_GetClass(op)` — the class a `METH_METHOD`
/// definition was declared in, borrowed, and NULL for one that is not.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn PyCMethod_GetClass(
    object: *mut CPyObject,
) -> *mut super::typeobject::CPyTypeObject {
    let Some(definition) = checked_method_def(object) else {
        return std::ptr::null_mut();
    };
    if !unsafe { (*definition).ml_flags }.contains(MethFlags::METH_METHOD) {
        return std::ptr::null_mut();
    }
    let carrier = unsafe { pyobject::from_ref(object) };
    match cfunction_view(carrier).and_then(|view| view.w_objclass) {
        Some(class) => {
            pyobject::borrow_from(object, class) as *mut super::typeobject::CPyTypeObject
        }
        None => std::ptr::null_mut(),
    }
}

fn text_or_none(pointer: *const c_char) -> PyObjectRef {
    if pointer.is_null() {
        return pyre_object::w_none();
    }
    pyre_object::w_str_new_managed(&unsafe { CStr::from_ptr(pointer) }.to_string_lossy())
}

/// `W_PyCFunctionObject.__init__` copies `charp2str(ml.c_ml_name)`.
fn snapshot_ml_name(ml: *mut CPyMethodDef) -> PyObjectRef {
    if ml.is_null() {
        return pyre_object::w_none();
    }
    text_or_none(unsafe { (*ml).ml_name })
}

fn name_text(name: PyObjectRef) -> String {
    if !name.is_null() && unsafe { pyre_object::unicodeobject::is_str(name) } {
        unsafe { pyre_object::w_str_get_wtf8(name) }.to_string()
    } else {
        String::new()
    }
}

fn method_name_from_obj(name: PyObjectRef) -> String {
    let text = name_text(name);
    if text.is_empty() {
        "?".to_string()
    } else {
        text
    }
}

/// `methodobject.py:W_PyCFunctionObject.__init__`.
///
/// `w_self` is the bound receiver a module-level function is called with —
/// the module object itself — and `w_module` the `__module__` string.
pub fn new_pycfunction(
    method: *mut CPyMethodDef,
    w_self: PyObjectRef,
    w_module: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    new_pycfunction_in_class(method, w_self, w_module, None, None)
}

/// [`new_pycfunction`] naming the class a `METH_METHOD` definition was
/// declared in, whose carrier is `pycmethod_type` rather than
/// `pycfunction_type`.
///
/// `w_qualname` is the bound carrier's `__qualname__` when a descriptor
/// bind copies its own; module functions and `PyCMethod_New` leave it
/// unset so the name snapshot is stored.
pub fn new_pycfunction_in_class(
    method: *mut CPyMethodDef,
    w_self: PyObjectRef,
    w_module: PyObjectRef,
    w_class: Option<PyObjectRef>,
    w_qualname: Option<PyObjectRef>,
) -> Result<PyObjectRef, crate::PyError> {
    // The flag and the class have to agree, and every carrier is built here:
    // a module table reaches this with no class, which is what makes a
    // `METH_METHOD` row in one an error at module creation.
    let message = match (
        unsafe { (*method).ml_flags }.contains(MethFlags::METH_METHOD),
        w_class.is_some(),
    ) {
        (true, false) => {
            Some("attempting to create PyCMethod with a METH_METHOD flag but no class")
        }
        (false, true) => {
            Some("attempting to create PyCFunction with class but no METH_METHOD flag")
        }
        _ => None,
    };
    if let Some(message) = message {
        return Err(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            message,
        ));
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let incoming = pyre_object::gc_roots::pin_roots(&[
        w_self,
        w_module,
        w_class.unwrap_or_else(pyre_object::w_none),
        w_qualname.unwrap_or(pyre_object::PY_NULL),
    ]);
    let name = snapshot_ml_name(method);
    let given_qualname = pyre_object::gc_roots::shadow_stack_get(incoming + 3);
    let qualname = if given_qualname.is_null() {
        name
    } else {
        given_qualname
    };
    let slot = pyre_object::gc_roots::pin_roots(&[
        pyre_object::gc_roots::shadow_stack_get(incoming),
        pyre_object::gc_roots::shadow_stack_get(incoming + 1),
        pyre_object::gc_roots::shadow_stack_get(incoming + 2),
        name,
        qualname,
    ]);
    // Stamp the W_TypeObject on the static PyType before allocate reads
    // `get_instantiate`.  The live set is already on the shadow stack.
    let _ = if w_class.is_some() {
        pycmethod_type()
    } else {
        pycfunction_type()
    };
    let flags = unsafe { (*method).ml_flags };
    let w_self = pyre_object::gc_roots::shadow_stack_get(slot);
    let w_module = pyre_object::gc_roots::shadow_stack_get(slot + 1);
    let w_objclass = pyre_object::gc_roots::shadow_stack_get(slot + 2);
    let name = pyre_object::gc_roots::shadow_stack_get(slot + 3);
    let qualname = pyre_object::gc_roots::shadow_stack_get(slot + 4);
    if w_class.is_some() {
        Ok(W_PyCBuiltinMethodObject::allocate(
            W_PyCBuiltinMethodObject {
                ob: PyObject::EMPTY,
                ml: method,
                flags,
                w_self,
                w_module,
                name,
                qualname,
                w_objclass,
            },
        ))
    } else {
        Ok(W_PyCFunctionObject::allocate(W_PyCFunctionObject {
            ob: PyObject::EMPTY,
            ml: method,
            flags,
            w_self,
            w_module,
            name,
            qualname,
        }))
    }
}

/// C-visible `PyCFunctionObject`, the twin of the struct in
/// `include/pyre3.15t/methodobject.h`.
///
/// cffi reads `m_ml` and `m_module` off the block rather than through an entry
/// point (`lib_obj.c _cpyextfunc_get`), and the module read is an identity
/// test against the reference the caller passed to `PyCFunction_NewEx`.
#[repr(C)]
pub struct CPyCFunctionObject {
    pub ob_base: CPyObject,
    pub m_ml: *mut CPyMethodDef,
    pub m_self: *mut CPyObject,
    pub m_module: *mut CPyObject,
    pub m_weakreflist: *mut CPyObject,
    pub vectorcall: *mut c_void,
}

/// C-visible `PyCMethodObject` — a `METH_METHOD` carrier, which holds the
/// defining class past everything the function carrier holds.
#[repr(C)]
pub struct CPyCMethodObject {
    pub func: CPyCFunctionObject,
    pub mm_class: *mut super::typeobject::CPyTypeObject,
}

/// The layouts are written out twice -- here and in the header -- so a field
/// added to one without the other stops compiling rather than writing
/// somewhere unclaimed.
const _: () = {
    assert!(std::mem::offset_of!(CPyCFunctionObject, ob_base) == 0);
    assert!(std::mem::offset_of!(CPyCFunctionObject, m_ml) == size_of::<CPyObject>());
    assert!(
        std::mem::offset_of!(CPyCFunctionObject, m_self)
            == size_of::<CPyObject>() + size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(CPyCFunctionObject, m_module)
            == size_of::<CPyObject>() + 2 * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(CPyCFunctionObject, m_weakreflist)
            == size_of::<CPyObject>() + 3 * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(CPyCFunctionObject, vectorcall)
            == size_of::<CPyObject>() + 4 * size_of::<usize>()
    );
    assert!(
        std::mem::offset_of!(CPyCMethodObject, mm_class)
            == size_of::<CPyObject>() + 5 * size_of::<usize>()
    );
};

/// A carrier type that has been built, and null before it has.
///
/// [`pycfunction_type`] mints its type on first call, and this runs from
/// inside the mint of some other type's mirror; a type that does not exist yet
/// has no instances, so the answer for one is the same either way.
fn built_carrier_type(tp: &pyre_object::PyType) -> PyObjectRef {
    pyre_object::pyobject::get_instantiate(tp)
}

/// What `tp_basicsize` a synthesized mirror of `w_type` carries --
/// `methodobject.py basestruct=PyCFunctionObject.TO` for a function carrier
/// and `PyCMethodObject.TO` for a `METH_METHOD` one, and 0 for every other
/// type, which asks for the plain header.
pub(super) fn basicsize(w_type: PyObjectRef) -> isize {
    if w_type.is_null() {
        return 0;
    }
    let derived_from = |carrier: PyObjectRef| {
        !carrier.is_null() && unsafe { crate::baseobjspace::issubtype_w(w_type, carrier) }
    };
    if derived_from(built_carrier_type(&PYCBUILTINMETHODOBJECT_TYPE)) {
        return size_of::<CPyCMethodObject>() as isize;
    }
    match derived_from(built_carrier_type(&PYCFUNCTIONOBJECT_TYPE)) {
        true => size_of::<CPyCFunctionObject>() as isize,
        false => 0,
    }
}

/// Fill a freshly allocated mirror -- `methodobject.py cfunction_attach`, and
/// `cmethod_attach` for the one field past it.
pub(super) fn attach(raw: *mut CPyObject, w_obj: PyObjectRef) {
    // `from_obj` reads the static `PyType` and does not mint the W_TypeObject.
    // This runs inside another mirror's fill, whose caller is holding raw
    // reads of objects a collection would move.
    let Some(view) = cfunction_view(w_obj) else {
        return;
    };
    let tp = unsafe { (*raw).ob_type };
    if tp.is_null() || unsafe { (*tp).tp_basicsize } < size_of::<CPyCFunctionObject>() as isize {
        return;
    }
    let ml = view.ml;
    let roots = pyre_object::gc_roots::push_roots();
    let self_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(self_or_none(view.w_self));
    let module_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(module_or_none(view.w_module));
    let class_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(view.w_objclass.unwrap_or(pyre_object::PY_NULL));
    let reload = |slot| pyre_object::gc_roots::shadow_stack_get(slot);
    let m_self = pyobject::make_ref(reload(self_slot));
    let m_module = pyobject::make_ref(reload(module_slot));
    let block = raw as *mut CPyCFunctionObject;
    unsafe {
        (*block).m_ml = ml;
        (*block).m_self = m_self;
        (*block).m_module = m_module;
    }
    if unsafe { (*tp).tp_basicsize } < size_of::<CPyCMethodObject>() as isize {
        return;
    }
    let mm_class = pyobject::make_ref(reload(class_slot)) as *mut super::typeobject::CPyTypeObject;
    unsafe { (*(raw as *mut CPyCMethodObject)).mm_class = mm_class };
}

/// Release the references a carrier mirror owns -- `methodobject.py
/// cfunction_dealloc` and `cmethod_dealloc`.
pub(super) fn forget_block(raw: *mut CPyObject) {
    if raw.is_null() {
        return;
    }
    let tp = unsafe { (*raw).ob_type } as usize;
    // `as_pyobj` rather than a realizing read: this runs while a mirror is
    // being deallocated, where nothing may build an interpreter object.  The
    // type decides it rather than the size, as it does for a slice mirror: a
    // C-defined type whose own storage reaches this far fills and frees these
    // words itself.
    let carrier = |tp| pyobject::as_pyobj_existing(built_carrier_type(tp)) as usize;
    let function = carrier(&PYCFUNCTIONOBJECT_TYPE);
    let method = carrier(&PYCBUILTINMETHODOBJECT_TYPE);
    if tp == 0 || (tp != function && tp != method) {
        return;
    }
    let block = raw as *mut CPyCFunctionObject;
    unsafe {
        pyobject::decref((*block).m_self);
        pyobject::decref((*block).m_module);
        (*block).m_self = std::ptr::null_mut();
        (*block).m_module = std::ptr::null_mut();
        (*block).m_ml = std::ptr::null_mut();
    }
    if tp != method {
        return;
    }
    let block = raw as *mut CPyCMethodObject;
    unsafe {
        pyobject::decref((*block).mm_class as *mut CPyObject);
        (*block).mm_class = std::ptr::null_mut();
    }
}

/// C references owned by `methodobject.py cfunction_attach` / `cmethod_attach`.
///
/// These carrier types do not declare `Py_TPFLAGS_HAVE_GC`, so `tp_traverse`
/// cannot report their `m_self`, `m_module`, and `mm_class` fields. They still
/// belong to the rawrefcount C graph: treating a short-lived bound method's
/// `m_self` as an outside reference keeps its receiver alive for an extra
/// collection, which is observable for `_cffi_backend.FFI` and its type cache.
pub(super) fn mirror_edges(blocks: &[usize], edges: &mut Vec<(usize, Vec<usize>)>) {
    // `c_edges` holds the collector. `as_pyobj` would `create_ref` the
    // carrier types and allocate their `tp_mro` tuples
    // (`describe_interpreter_type`). incminimark.py
    // `rrc_minor_collection_trace` only walks mirrors that already exist.
    let carrier = |tp| pyobject::as_pyobj_existing(built_carrier_type(tp)) as usize;
    let function = carrier(&PYCFUNCTIONOBJECT_TYPE);
    let method = carrier(&PYCBUILTINMETHODOBJECT_TYPE);
    if function == 0 && method == 0 {
        return;
    }
    for &address in blocks {
        let raw = address as *mut CPyObject;
        let tp = unsafe { (*raw).ob_type } as usize;
        if tp != function && tp != method {
            continue;
        }
        let block = raw as *mut CPyCFunctionObject;
        let mut referents = Vec::with_capacity(if tp == method { 3 } else { 2 });
        for referent in unsafe { [(*block).m_self, (*block).m_module] } {
            if !referent.is_null() {
                referents.push(referent as usize);
            }
        }
        if tp == method {
            let class = unsafe { (*(raw as *mut CPyCMethodObject)).mm_class };
            if !class.is_null() {
                referents.push(class as usize);
            }
        }
        if !referents.is_empty() {
            edges.push((address, referents));
        }
    }
}

fn method_def(carrier: PyObjectRef) -> Option<*mut CPyMethodDef> {
    cfunction_view(carrier)
        .map(|view| view.ml)
        .filter(|ml| !ml.is_null())
}

fn method_name(carrier: PyObjectRef) -> String {
    cfunction_view(carrier)
        .map(|view| method_name_from_obj(view.name))
        .unwrap_or_else(|| "?".to_string())
}

/// `meth_repr`.
fn descr_repr(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let name = method_name(args[0]);
    let w_self = cfunction_view(args[0]).map_or(pyre_object::PY_NULL, |view| view.w_self);
    Ok(pyre_object::w_str_new_managed(&unsafe {
        crate::function::builtin_function_repr_text(&name, w_self)
    }))
}

/// `methodobject.py W_PyCFunctionObject.descr_reduce`.
fn descr_reduce(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[0]) else {
        return Err(crate::PyError::type_error("__reduce__ requires self"));
    };
    let name = method_name_from_obj(view.name);
    // [3.15-spec] `W_PyCFunctionObject.descr_reduce` needs a `__module__`.
    // `meth_reduce` names a function bound to an object other than a module
    // through that object. The `__reduce__` case of
    // `cpyext/test_type_dict.py`, measured on 3.15t, requires that.
    let w_self = view.w_self;
    if !w_self.is_null()
        && !unsafe { pyre_object::is_none(w_self) }
        && !unsafe { pyre_object::is_module(w_self) }
    {
        return reduce_through(w_self, &name);
    }
    let w_mod = view.w_module;
    if w_mod.is_null() || unsafe { pyre_object::is_none(w_mod) } {
        return Err(crate::PyError::type_error(format!(
            "cannot pickle built-in function '{name}': no __module__"
        )));
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let mod_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_mod);
    let w_mod = pyre_object::gc_roots::shadow_stack_get(mod_slot);
    let w_mod = if unsafe { pyre_object::unicodeobject::is_str(w_mod) } {
        let text = unsafe { pyre_object::w_str_get_wtf8(w_mod) }.to_string();
        match crate::importing::sys_modules_entry(&text) {
            Some(found) => found,
            None => {
                return Err(crate::PyError::type_error(format!(
                    "cannot pickle built-in function '{name}': module not in sys.modules"
                )));
            }
        }
    } else {
        w_mod
    };
    reduce_through(w_mod, &name)
}

fn reduce_through(w_owner: PyObjectRef, name: &str) -> Result<PyObjectRef, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let resolved_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_owner);
    let w_builtins =
        crate::importing::get_builtin_module("builtins").unwrap_or_else(pyre_object::w_none);
    let w_getattr = crate::baseobjspace::getattr_str(w_builtins, "getattr")?;
    let getattr_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_getattr);
    let w_name = pyre_object::w_str_new_managed(name);
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_name);
    let inner = pyre_object::wraptuple2(
        pyre_object::gc_roots::shadow_stack_get(resolved_slot),
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    );
    let inner_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(inner);
    Ok(pyre_object::wraptuple2(
        pyre_object::gc_roots::shadow_stack_get(getattr_slot),
        pyre_object::gc_roots::shadow_stack_get(inner_slot),
    ))
}

/// `meth_richcompare`: the same C function bound to the same object. `None` for
/// an operand of another type.
fn same_function(args: &[PyObjectRef]) -> Option<bool> {
    let (a, b) = (cfunction_view(args[0])?, cfunction_view(args[1])?);
    let function = |view: &CFunctionView| match view.ml.is_null() {
        true => std::ptr::null(),
        false => unsafe { (*view.ml).ml_meth },
    };
    Some(std::ptr::eq(a.w_self, b.w_self) && std::ptr::eq(function(&a), function(&b)))
}

fn descr_eq(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    Ok(same_function(args).map_or_else(pyre_object::w_not_implemented, pyre_object::w_bool_from))
}

fn descr_ne(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    Ok(
        same_function(args).map_or_else(pyre_object::w_not_implemented, |same| {
            pyre_object::w_bool_from(!same)
        }),
    )
}

fn descr_order(_args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    Ok(pyre_object::w_not_implemented())
}

/// `meth_hash`.
fn descr_hash(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    let Some(view) = cfunction_view(args[0]) else {
        return Err(crate::PyError::type_error("__hash__ requires self"));
    };
    let function = match view.ml.is_null() {
        true => 0,
        false => (unsafe { (*view.ml).ml_meth }) as usize,
    };
    let receiver = match view.w_self.is_null() {
        true => 0,
        false => pyre_object::gc_hook::gc_id(view.w_self as usize),
    };
    let value = (receiver ^ function) as i64;
    Ok(pyre_object::w_int_new(if value == -1 { -2 } else { value }))
}

/// `W_PyCFunctionObject.fget_module` for the member descriptor of
/// `types.BuiltinFunctionType`, which reaches a carrier through the base type.
pub(crate) fn carrier_module(obj: PyObjectRef) -> Option<PyObjectRef> {
    cfunction_view(obj).map(|view| module_or_none(view.w_module))
}

pub(crate) fn set_carrier_module(obj: PyObjectRef, w_module: PyObjectRef) -> bool {
    if cfunction_view(obj).is_none() {
        return false;
    }
    set_w_module(obj, w_module);
    true
}

/// `methodobject.py:W_PyCFunctionObject.descr_call`.
fn descr_call(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    if args.is_empty() {
        return Err(crate::PyError::type_error("__call__ requires self"));
    }
    let carrier = args[0];
    descr_call_method(carrier, &args[1..], None)
}

/// Keyword path: names stay on `Arguments` (`func__args__`).
fn descr_call_args(
    carrier: PyObjectRef,
    args: *mut crate::argument::Arguments,
) -> Result<PyObjectRef, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let (carrier_slot, args) = crate::root_arguments!(carrier, args);
    let (pos, kwargs) = crate::builtins::arguments_pos_and_kwargs(args)?;
    descr_call_method(
        pyre_object::gc_roots::shadow_stack_get(carrier_slot),
        &pos,
        kwargs,
    )
}

fn descr_call_method(
    carrier: PyObjectRef,
    positional: &[PyObjectRef],
    kwargs: Option<PyObjectRef>,
) -> Result<PyObjectRef, crate::PyError> {
    if let Some(function) = W_PyCFunctionObject::from_obj(carrier) {
        return function.call(positional, kwargs);
    }
    if let Some(method) = W_PyCBuiltinMethodObject::from_obj(carrier) {
        return method.call(positional, kwargs);
    }
    Err(crate::PyError::new(
        crate::PyErrorKind::SystemError,
        "cpyext function carrier lost its method definition",
    ))
}

fn stripped_flags(flags: MethFlags) -> MethFlags {
    flags & !(MethFlags::METH_CLASS | MethFlags::METH_STATIC | MethFlags::METH_COEXIST)
}

fn invoke_ml(
    ml: *mut CPyMethodDef,
    flags: MethFlags,
    w_self: PyObjectRef,
    defining_class: Option<PyObjectRef>,
    positional: &[PyObjectRef],
    keywords: &[(PyObjectRef, PyObjectRef)],
) -> Result<PyObjectRef, crate::PyError> {
    if ml.is_null() {
        return Err(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            "cpyext function carrier lost its method definition",
        ));
    }
    super::call_cfunction_in_class(
        unsafe { (*ml).ml_meth },
        flags,
        w_self,
        defining_class,
        positional,
        keywords,
    )
}

/// `name` runs only when an error message is formatted; the success path
/// does not build the C name string.
fn check_method_call(
    name: impl Fn() -> String,
    flags: MethFlags,
    positional: &[PyObjectRef],
    kwargs: Option<PyObjectRef>,
) -> Result<(MethFlags, Vec<(PyObjectRef, PyObjectRef)>), crate::PyError> {
    let flags = stripped_flags(flags);
    let keywords: Vec<(PyObjectRef, PyObjectRef)> = match kwargs {
        Some(dict) => unsafe { pyre_object::dictmultiobject::w_dict_items(dict) },
        None => Vec::new(),
    };
    if !keywords.is_empty() && !flags.contains(MethFlags::METH_KEYWORDS) {
        return Err(crate::PyError::type_error(format!(
            "{}() takes no keyword arguments",
            name()
        )));
    }
    if flags.contains(MethFlags::METH_NOARGS) && !positional.is_empty() {
        return Err(crate::PyError::type_error(format!(
            "{}() takes no arguments ({} given)",
            name(),
            positional.len()
        )));
    }
    if flags.contains(MethFlags::METH_O) && positional.len() != 1 {
        return Err(crate::PyError::type_error(format!(
            "{}() takes exactly one argument ({} given)",
            name(),
            positional.len()
        )));
    }
    // Exactly one, not at least one: the flags select which signature
    // `ml_meth` has, so a table declaring two of them names no signature at
    // all and would otherwise be dispatched through whichever this layer
    // happens to test for first.
    if (flags
        & (MethFlags::METH_NOARGS
            | MethFlags::METH_O
            | MethFlags::METH_VARARGS
            | MethFlags::METH_FASTCALL))
        .bits()
        .count_ones()
        != 1
    {
        return Err(crate::PyError::runtime_error(format!(
            "{}() uses an unknown calling convention",
            name()
        )));
    }
    // `METH_METHOD` widens the fastcall-with-keywords signature by one
    // argument rather than naming a signature of its own, so it is the only
    // combination it may appear in; in any other it would select a transmute
    // whose arity the callee does not have.
    if flags.contains(MethFlags::METH_METHOD)
        && flags & (MethFlags::METH_FASTCALL | MethFlags::METH_KEYWORDS)
            != (MethFlags::METH_FASTCALL | MethFlags::METH_KEYWORDS)
    {
        return Err(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            format!("{}() method: bad call flags", name()),
        ));
    }
    Ok((flags, keywords))
}

fn resolve_defining_class(
    name: impl Fn() -> String,
    flags: MethFlags,
    defining_class: Option<PyObjectRef>,
) -> Result<Option<PyObjectRef>, crate::PyError> {
    match (flags.contains(MethFlags::METH_METHOD), defining_class) {
        (false, _) => Ok(None),
        (true, Some(class)) => Ok(Some(class)),
        (true, None) => Err(crate::PyError::new(
            crate::PyErrorKind::SystemError,
            format!("{}() method: no defining class", name()),
        )),
    }
}

impl W_PyCFunctionObject {
    /// `methodobject.py W_PyCFunctionObject.call`
    fn call(
        &self,
        positional: &[PyObjectRef],
        kwargs: Option<PyObjectRef>,
    ) -> Result<PyObjectRef, crate::PyError> {
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.publish(positional);
        let self_slot = roots.publish(&[self as *const Self as PyObjectRef]);
        roots.normalize(base, positional.len() + 1);
        // Reading the keywords can collect, which moves this object too.
        let live = || unsafe { &*(roots.get(self_slot) as *const Self) };
        let (flags, keywords) = check_method_call(
            || method_name_from_obj(live().name),
            self.flags,
            positional,
            kwargs,
        )?;
        let mut moved = Vec::new();
        let positional = if kwargs.is_some() {
            moved.extend_from_slice(positional);
            pyre_object::gc_roots::shadow_stack_copy_range(base, &mut moved);
            &moved
        } else {
            positional
        };
        let this = live();
        invoke_ml(this.ml, flags, this.w_self, None, positional, &keywords)
    }
}

impl W_PyCBuiltinMethodObject {
    /// `methodobject.py W_PyCFunctionObject.call` with `w_objclass`.
    fn call(
        &self,
        positional: &[PyObjectRef],
        kwargs: Option<PyObjectRef>,
    ) -> Result<PyObjectRef, crate::PyError> {
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.publish(positional);
        let self_slot = roots.publish(&[self as *const Self as PyObjectRef]);
        roots.normalize(base, positional.len() + 1);
        // Reading the keywords can collect, which moves this object too.
        let live = || unsafe { &*(roots.get(self_slot) as *const Self) };
        let (flags, keywords) = check_method_call(
            || method_name_from_obj(live().name),
            self.flags,
            positional,
            kwargs,
        )?;
        let mut moved = Vec::new();
        let positional = if kwargs.is_some() {
            moved.extend_from_slice(positional);
            pyre_object::gc_roots::shadow_stack_copy_range(base, &mut moved);
            &moved
        } else {
            positional
        };
        let this = live();
        let class =
            if !this.w_objclass.is_null() && unsafe { pyre_object::is_type(this.w_objclass) } {
                Some(this.w_objclass)
            } else {
                None
            };
        let defining_class =
            resolve_defining_class(|| method_name_from_obj(this.name), flags, class)?;
        invoke_ml(
            this.ml,
            flags,
            this.w_self,
            defining_class,
            positional,
            &keywords,
        )
    }
}

/// Validate one call against its `ml_flags` and hand it to the bridge, naming
/// the class a `METH_METHOD` row is handed beside its receiver.
///
/// Shared with the `tp_methods` descriptor, whose receiver is the instance the
/// attribute was read through rather than a bound `__self__`.
pub(super) fn call_method_def_in_class(
    method: *mut CPyMethodDef,
    name: PyObjectRef,
    w_self: PyObjectRef,
    defining_class: Option<PyObjectRef>,
    positional: &[PyObjectRef],
    kwargs: Option<PyObjectRef>,
) -> Result<PyObjectRef, crate::PyError> {
    let _roots = pyre_object::gc_roots::push_roots();
    let name_slot = pyre_object::gc_roots::pin_roots(&[name]);
    let (flags, keywords) = check_method_call(
        || method_name_from_obj(pyre_object::gc_roots::shadow_stack_get(name_slot)),
        unsafe { (*method).ml_flags },
        positional,
        kwargs,
    )?;
    let defining_class = resolve_defining_class(
        || method_name_from_obj(pyre_object::gc_roots::shadow_stack_get(name_slot)),
        flags,
        defining_class,
    )?;
    invoke_ml(method, flags, w_self, defining_class, positional, &keywords)
}

pub(super) fn ensure_linked() {
    std::hint::black_box(PyMethodDescr_Check as *const ());
    std::hint::black_box(PyMethodDescr_CheckExact as *const ());
    std::hint::black_box(PyDescr_NewMethod as *const ());
    std::hint::black_box(PyDescr_NewClassMethod as *const ());
    std::hint::black_box(PyClassMethod_New as *const ());
    std::hint::black_box(PyStaticMethod_New as *const ());
}

/// The GC types this module owns, in `build_gc` registration order.
///
/// Function carriers stay first so their tids do not move; the two unbound
/// descriptors append after them.  `module_gc_types` registers the list after
/// the interpreter classes.
pub(super) fn gc_types(types: &mut Vec<crate::importing::ModuleGcType>) {
    use crate::importing::{ModuleGcLayout, ModuleGcType};
    types.push(ModuleGcType {
        descriptor: <W_PyCFunctionObject as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <W_PyCBuiltinMethodObject as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <W_PyCMethodObject as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
    types.push(ModuleGcType {
        descriptor: <W_PyCClassMethodObject as PyreClassPyTypeOf>::DESCRIPTOR,
        layout: ModuleGcLayout::PyreClass {
            memory_pressure_offset: None,
        },
        destructor: None,
    });
}

#[cfg(test)]
mod tests {
    /// `ml_flags` is one word two places spell: an extension compiled against
    /// `include/pyre3.15t/methodobject.h` puts bits into it, and this file
    /// reads them.  Nothing tied the two together -- upstream has no such
    /// pair, because `api.py` reads each value out of the real header with
    /// `rffi_platform.ConstantInteger` -- so this walks the header and rejects
    /// any flag whose bit the Rust side spells differently.
    ///
    /// `MethFlags::FLAGS` is what makes the walk complete: it carries every
    /// constant the `bitflags!` block declares, so a flag added there is
    /// compared here without anyone remembering to list it.
    #[test]
    fn every_meth_flag_is_the_bit_the_header_gives_it() {
        use bitflags::Flags as _;

        const HEADER: &str = include_str!("../../../../include/pyre3.15t/methodobject.h");

        let mut header: Vec<(&str, std::ffi::c_int)> = Vec::new();
        for line in HEADER.lines() {
            let Some(rest) = line.strip_prefix("#define METH_") else {
                continue;
            };
            let Some((name, body)) = rest.split_once(' ') else {
                continue;
            };
            let Some(digits) = body.trim().strip_prefix("0x") else {
                continue;
            };
            let Ok(value) = std::ffi::c_int::from_str_radix(digits, 16) else {
                continue;
            };
            header.push((name, value));
        }

        // A parser that read nothing would agree with every flag below, so the
        // floor comes first.  The header declares nine.
        assert_eq!(
            header.len(),
            9,
            "methodobject.h declares {} METH_ flags, not the 9 this read",
            header.len()
        );

        for flag in super::MethFlags::FLAGS {
            let name = flag
                .name()
                .strip_prefix("METH_")
                .expect("every flag is declared under the header's own name");
            let ours = flag.value().bits();
            let (_, theirs) = header
                .iter()
                .find(|(known, _)| *known == name)
                .unwrap_or_else(|| panic!("methodobject.h declares no METH_{name}"));
            assert_eq!(
                ours, *theirs,
                "METH_{name} is {theirs:#x} in methodobject.h and {ours:#x} here"
            );
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__cpyext__methodobject.rs"
    ));
}
