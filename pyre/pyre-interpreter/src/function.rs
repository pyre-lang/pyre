//! Function object.
#![allow(non_snake_case)]
//!
//! Wraps a code object pointer, a function name, a pointer to the
//! defining module's globals namespace, and an optional closure list.
//! When called, the interpreter creates a new PyFrame that *shares*
//! the globals pointer (no clone).

use pyre_object::FixedObjectArray;
use pyre_object::pyobject::*;
use pyre_object::quasiimmut::{
    QuasiImmut, QuasiImmutField, QuasiImmutLock, null_mutate_lock, null_mutate_word,
};
use pyre_object::unicodeobject::{
    UnicodeValueStorage, Utf8Str, alloc_utf8_payload, as_str_unchecked, utf8_payload_bytes,
    utf8_payload_wtf8, w_str_is_utf8, w_str_storage,
};
use rustpython_wtf8::Wtf8Buf;
use std::sync::atomic::AtomicPtr;

/// `Function._empty_defs` — one shared empty `defs_w` list. Identity does
/// not matter (`Function.__init__`).
#[inline]
pub fn empty_defs_w() -> *mut FixedObjectArray {
    pyre_object::prebuilt_empty_object_array()
}

/// Length of a `Function.defs_w` / `Function.closure` list. Null is 0.
#[inline]
pub unsafe fn function_list_len(arr: *mut FixedObjectArray) -> usize {
    if arr.is_null() {
        0
    } else {
        unsafe { (&*arr).len() }
    }
}

/// `self.defs_w[i]` / `self.closure[i]`. Null list yields `PY_NULL`.
#[inline]
pub unsafe fn function_list_getitem(arr: *mut FixedObjectArray, i: usize) -> PyObjectRef {
    if arr.is_null() {
        PY_NULL
    } else {
        unsafe { (&*arr)[i] }
    }
}

/// `None in values_w` for interp-level `PY_NULL` slots (`fget_func_defaults`).
#[inline]
unsafe fn function_list_contains_null(arr: *mut FixedObjectArray) -> bool {
    if arr.is_null() {
        return false;
    }
    unsafe { (&*arr).as_slice().iter().any(|slot| slot.is_null()) }
}

/// `space.fixedview(w_seq)` as a `GcArray(OBJECTPTR)`. Empty becomes
/// [`empty_defs_w`]. `w_seq` is a tuple (MAKE_FUNCTION / `fset_func_defaults`).
///
/// `W_TupleObject.tolist` returns `self.wrappeditems`, so an array-backed
/// tuple shares its block. The arity-2 specialised tuples build a list, which
/// allocates and can collect. Null with MemoryError pending is a refused
/// allocation.
///
/// A tuple subclass is read by its stored items too. `StdObjSpace.fixedview`
/// calls an overridden `__iter__` instead (`_uses_tuple_iter`);
/// `f.__defaults__ = sub((1, 2))` binds `(1, 2)` on 3.15 whatever
/// `sub.__iter__` returns.
pub unsafe fn function_fixedview(w_seq: PyObjectRef) -> *mut FixedObjectArray {
    unsafe {
        if w_seq.is_null() || pyre_object::is_none(w_seq) {
            return empty_defs_w();
        }
        let n = pyre_object::w_tuple_len(w_seq);
        if n == 0 {
            return empty_defs_w();
        }
        if let Some(block) = pyre_object::tupleobject::w_tuple_wrappeditems(w_seq) {
            return block as *mut FixedObjectArray;
        }
        // `specialisedtupleobject.py tolist`: `[wraps[i](value_i) ...]`, two
        // items. Reading an item can box it, so the first is rooted across
        // the second.
        debug_assert_eq!(n, 2);
        let roots = pyre_object::gc_roots::push_roots();
        let seq_slot = roots.pin_roots(&[w_seq]);
        let first = pyre_object::w_tuple_getitem(roots.get(seq_slot), 0).unwrap_or(PY_NULL);
        if first.is_null() {
            return std::ptr::null_mut();
        }
        let first_slot = roots.pin_roots(&[first]);
        let second = pyre_object::w_tuple_getitem(roots.get(seq_slot), 1).unwrap_or(PY_NULL);
        if second.is_null() {
            return std::ptr::null_mut();
        }
        pyre_object::alloc_mro_block_young_gc(&[roots.get(first_slot), second])
    }
}

/// `space.fixedview` of a slice already on the shadow stack (`interp2app`
/// `_getdefaults` → `Function.defs_w`).
pub unsafe fn function_fixedview_from_slice(values: &[PyObjectRef]) -> *mut FixedObjectArray {
    if values.is_empty() {
        return empty_defs_w();
    }
    unsafe { pyre_object::alloc_mro_block_young_gc(values) }
}

/// `space.newtuple(values_w[:])` from a `defs_w` / `closure` list. Null with
/// MemoryError pending is a refused allocation.
pub unsafe fn function_list_as_tuple(arr: *mut FixedObjectArray) -> PyObjectRef {
    unsafe {
        let n = function_list_len(arr);
        let roots = pyre_object::gc_roots::push_roots();
        let arr_slot = roots.pin_roots(&[arr as PyObjectRef]);
        let block = crate::baseobjspace::tuple_ll_newlist(n as i64);
        if pyre_object::gc_hook::gc_alloc_failed_pending() && block.is_null() {
            return PY_NULL;
        }
        let block_slot = roots.pin_roots(&[block as PyObjectRef]);
        for i in 0..n {
            pyre_object::object_array::items_block_set_ref(
                roots.get(block_slot) as *mut pyre_object::object_array::ItemsBlock,
                i,
                function_list_getitem(roots.get(arr_slot) as *mut FixedObjectArray, i),
            );
        }
        pyre_object::wraptuple(roots.get(block_slot) as *mut pyre_object::object_array::ItemsBlock)
    }
}

/// `Function.__init__` `closure`: `None` stays null; a tuple of cells becomes
/// the list `MAKE_FUNCTION` stores (`space.fixedview` of the freevar tuple).
/// `MAKE_FUNCTION` copies that view once more only for the annotator; both
/// lists are immutable (`closure?[*]`).
pub unsafe fn function_closure_from_tuple(w_closure: PyObjectRef) -> *mut FixedObjectArray {
    unsafe {
        if w_closure.is_null() || pyre_object::is_none(w_closure) {
            return std::ptr::null_mut();
        }
        function_fixedview(w_closure)
    }
}

/// Type descriptor for user-defined functions.
pub static FUNCTION_TYPE: PyType = pyre_object::pyobject::new_pytype_with_weakref(
    "function",
    std::mem::offset_of!(Function, lifeline),
);
/// Type descriptor for module-level builtins.
pub static BUILTIN_FUNCTION_TYPE: PyType = pyre_object::pyobject::new_pytype_with_weakref(
    "builtin_function_or_method",
    std::mem::offset_of!(Function, lifeline),
);
/// CPython-compatible interp-level method descriptor.
///
/// PyPy represents these as `FunctionWithFixedCode`; the separate public
/// type preserves that payload and call ABI while exposing CPython's
/// `method_descriptor` surface.  Staying distinct from a user `function` is
/// load-bearing: the stdlib reducers classify descriptors by this type.
pub static METHOD_DESCRIPTOR_TYPE: PyType = pyre_object::pyobject::new_pytype("method_descriptor");
/// CPython-compatible slot wrapper descriptor.
///
/// The public type is distinct from PyPy's `FunctionWithFixedCode`, while the
/// payload deliberately reuses [`Function`]: both are immutable BuiltinCode
/// carriers and therefore have identical GC edges and call ABI.
pub static SLOT_WRAPPER_TYPE: PyType = pyre_object::pyobject::new_pytype("wrapper_descriptor");
/// The bound form of a slot wrapper — `descrobject.c PyMethodWrapper_Type`.
///
/// A `wrapper_descriptor` accessed on an instance yields this, the way a
/// `method_descriptor` yields a `builtin_function_or_method`.  Like that pair
/// the payload stays PyPy's [`Method`], so only the public class differs; the
/// separate type is what lets `inspect.ismethodwrapper` and `inspect.isbuiltin`
/// tell the two bound forms apart.
pub static METHOD_WRAPPER_TYPE: PyType = pyre_object::pyobject::new_pytype("method-wrapper");
/// A `METH_CLASS` entry of a builtin type — `descrobject.c
/// PyClassMethodDescr_Type`.
///
/// `type_ready_fill_dict` wraps such an entry in the same [`ClassMethod`]
/// carrier a `@classmethod` uses, so the payload is shared and only the public
/// class differs.  Keeping the two apart is what makes `dict.fromkeys` a
/// descriptor while a user `@classmethod` stays an ordinary wrapper, which
/// `inspect._signature_get_user_defined_method` relies on to decide whether a
/// `__init__` / `__new__` / `__call__` was written in Python.
///
/// [`ClassMethod`]: pyre_object::function::ClassMethod
pub static CLASSMETHOD_DESCRIPTOR_TYPE: PyType =
    pyre_object::pyobject::new_pytype("classmethod_descriptor");

/// User-defined function object.
///
/// Layout: `[ob_type | code | can_change_code | name_ptr | w_name | closure]`
/// - `code`: pointer to a Code object (PyCode for user funcs, BuiltinCode for builtins).
///   `Function._immutable_fields_` `code?`
/// - `can_change_code`: True by default; False for `FunctionWithFixedCode`
///   (used by builtins).
/// - `name_ptr`: rstr `STR` (`Function.name = forcename or code.co_name`)
/// - `closure`: list of cell objects (`closure?[*]`), or null if no closure
/// - `w_func_globals_obj`: the module namespace dict object (`__globals__`)
///
/// `function.py Function._immutable_fields_` is declared here. Two pyre
/// field names differ from upstream because the struct already spelled
/// them that way: `w_func_globals` → `w_func_globals_obj`, `qualname` →
/// `w_qualname`. Suffixes (`?`, `?[*]`) match upstream.
#[repr(C)]
#[majit_macros::jit_immutable_fields(
    "code?",
    "w_func_globals_obj?",
    "closure?[*]",
    "defs_w?[*]",
    "name?",
    "w_qualname?",
    "w_objclass?",
    "w_text_signature?",
    "w_kw_defs?"
)]
pub struct Function {
    pub ob: PyObject,
    /// Pointer to a Code object (PyCode or BuiltinCode).
    /// function.py:47 — `_immutable_fields_ = ['code?', ...]`
    pub code: *const (),
    /// function.py — `can_change_code = True`
    /// False for FunctionWithFixedCode subclass.
    pub can_change_code: bool,
    /// Function name — rstr `STR` (`function.py self.name`).
    pub name: *mut UnicodeValueStorage,
    /// Application-level `__name__` object.
    ///
    /// The raw `name` pointer remains the canonical fast text carrier for
    /// frames/repr/tracebacks, while this slot preserves object identity across
    /// repeated `function.__name__` reads. `PY_NULL` means a legacy construction
    /// path has not stamped it yet.
    pub w_name: PyObjectRef,
    /// Closure: list of cell objects from the enclosing scope
    /// (`Function.closure?[*]`), or null if this function has no free
    /// variables (`Function.__init__` `closure=None`).
    pub closure: *mut FixedObjectArray,
    /// Default argument values (`Function.defs_w?[*]`). Empty is
    /// [`empty_defs_w`], never null after construction.
    pub defs_w: *mut FixedObjectArray,
    /// Keyword-only default values.
    /// PyPy: Function.w_kw_defs
    pub w_kw_defs: PyObjectRef,
    /// function.py — `self.w_module = None`
    pub w_module: PyObjectRef,
    /// PyPy: Function.w_func_globals — the module namespace dict object.
    ///
    /// `function.py self.w_func_globals = w_globals` stores the dict
    /// object directly; this is the function's sole globals carrier, so
    /// `function.__globals__` returns the same identity as the module's
    /// `__dict__` and frames built from this function share globals.
    /// `PY_NULL` for globals-less carriers (gateway builtins).
    pub w_func_globals_obj: PyObjectRef,
    /// CPython 3.14 `PyFunctionObject.func_builtins` — resolved once from
    /// globals at function construction and then exposed by the direct
    /// read-only `__builtins__` member.  This is intentionally distinct from
    /// frame builtin selection: replacing `globals['__builtins__']` later
    /// does not change `function.__builtins__`.
    pub w_builtins: PyObjectRef,
    /// `function.py w_ann=None` constructor default plus
    /// `function.py fget_func_annotations` lazy-init shape:
    /// PyPy stores the annotations dict directly on the function and
    /// allocates an empty dict on first read when none was set.
    /// Pyre mirrors that by keeping the slot `PY_NULL` until either
    /// `MAKE_FUNCTION ANNOTATIONS` flag stamps the compile-time dict
    /// (`function.py fset_func_annotations`) or the getter
    /// lazy-fills with `w_dict_new()`.  `f.__annotations__ is
    /// f.__annotations__` identity holds because both reads see the
    /// cached slot after the first allocation.
    pub w_ann: PyObjectRef,
    /// PEP 649 `__annotate__` callable (CPython 3.14 `func_annotate`
    /// slot; `MAKE_FUNCTION` `Annotate` flag) — evaluated with
    /// `format=1` by the `__annotations__` getter when `w_ann` is
    /// still unset, then discarded in favour of the stamped dict.
    /// `PY_NULL` when the compiler emitted eager annotations or none.
    /// No PyPy counterpart (upstream function.py targets 3.11, before
    /// PEP 649); the typed slot mirrors how `w_ann` sits on the
    /// function object rather than a side table.
    pub w_annotate: PyObjectRef,
    /// `function.py self.w_func_dict = None` — lazily allocated
    /// per-function attribute dictionary.  This is a field on the function,
    /// not mapdict side storage, matching PyPy's `Function.getdict`.
    pub w_func_dict: PyObjectRef,
    /// CPython 3.14 `PyFunctionObject.func_typeparams` — the declared type
    /// parameters tuple.  `PY_NULL` represents the default empty tuple.
    pub w_typeparams: PyObjectRef,
    /// `function.py:375 self.w_doc = w_doc` constructor slot plus
    /// `function.py fget_func_doc` cache:
    ///
    /// ```python
    /// def fget_func_doc(self, space):
    ///     if self.w_doc is None:
    ///         self.w_doc = self.code.getdocstring(space)
    ///     return self.w_doc
    /// ```
    ///
    /// `PY_NULL` means "not yet resolved" (PyPy `None`); first reader
    /// caches `code.getdocstring()` here so subsequent
    /// `f.__doc__ is f.__doc__` holds.  `function_del_doc` writes
    /// `w_none()` to make the deleted state sticky against the lazy
    /// fallback (`function.py fdel_func_doc`).
    pub w_doc: PyObjectRef,
    /// `function.py self.qualname = qualname or self.name` slot —
    /// PyPy stores the qualified name as a regular field on the
    /// function object.  `PY_NULL` means "not explicitly set"; the
    /// getter falls back to `code.co_qualname` then `name` to mirror
    /// the constructor's `qualname or self.name` short-circuit when
    /// the compile path did not stamp a value at MAKE_FUNCTION time.
    pub w_qualname: PyObjectRef,
    /// `function.py fget_func_objclass / set_objclass` slot —
    /// PyPy stores the bound class on the function for descriptor
    /// introspection (`inspect.getfullargspec` etc.).  `PY_NULL`
    /// means "not bound to a class" and the getter raises
    /// AttributeError per `function.py:500`.
    pub w_objclass: PyObjectRef,
    /// `function.py fget_func_text_signature /
    /// fset_func_text_signature` slot — PyPy stores the text
    /// signature (the docstring-prefix `(...)` line that PEP 437
    /// describes for builtins) directly on the function.  `PY_NULL`
    /// means "no signature recorded" and the getter returns
    /// `space.w_None` per `function.py:488`.
    pub w_text_signature: PyObjectRef,
    /// `__self__` of a builtin `__new__` descriptor — the type whose
    /// `tp_new` this function wraps.  `typeobject.c add_tp_new_wrapper`
    /// binds `int.__new__.__self__ is int`, so `copyreg._reduce_ex`
    /// can ask `base.__new__.__self__ is base` to find the defining
    /// type.  `PY_NULL` for every ordinary function (a plain `def`
    /// has no `__self__`); only stamped on the per-type builtin
    /// `__new__` carriers at type-finalisation time.
    pub w_new_self: PyObjectRef,
    /// function.py `BuiltinFunction.w_moduleobj` — the module object
    /// bound as `__self__` for an interp-level module function. PyPy stores
    /// this on each BuiltinFunction; CPython 3.14 likewise exposes the
    /// defining module object from `PyCFunction_GET_SELF`.
    pub w_moduleobj: PyObjectRef,
    /// Hidden `mutate_<name>` fields `quasiimmut.py get_mutate_field_name`
    /// names and `rclass.py _setup_repr` adds as `('mutate_' + name, OBJECTPTR)`
    /// per `function.py Function._immutable_fields_` `?` entry. Null means
    /// nothing folded the field (`quasiimmut.py`). Both words of each pair
    /// are declared `Type::Ref` in `FUNCTION_DESCR_GROUP`
    /// so `rewrite.py clear_gc_fields` NULLs them on a JIT allocation
    /// (incminimark does not zero-fill), while [`FUNCTION_GC_PTR_OFFSETS`]
    /// omits them so the collector never traces them.
    pub mutate_code: AtomicPtr<QuasiImmut>,
    pub mutate_code_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_w_func_globals_obj: AtomicPtr<QuasiImmut>,
    pub mutate_w_func_globals_obj_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_closure: AtomicPtr<QuasiImmut>,
    pub mutate_closure_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_defs_w: AtomicPtr<QuasiImmut>,
    pub mutate_defs_w_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_name: AtomicPtr<QuasiImmut>,
    pub mutate_name_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_w_qualname: AtomicPtr<QuasiImmut>,
    pub mutate_w_qualname_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_w_objclass: AtomicPtr<QuasiImmut>,
    pub mutate_w_objclass_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_w_text_signature: AtomicPtr<QuasiImmut>,
    pub mutate_w_text_signature_lock: AtomicPtr<QuasiImmutLock>,
    pub mutate_w_kw_defs: AtomicPtr<QuasiImmut>,
    pub mutate_w_kw_defs_lock: AtomicPtr<QuasiImmutLock>,
    /// `function.py` `make_weakref_descr(Function)` `_lifeline_`.
    /// `builtin_function_or_method` shares this payload.
    pub lifeline: PyObjectRef,
}

pyre_object::quasi_immut_words!(Function, mutate_code, mutate_code_lock);
pyre_object::quasi_immut_words!(
    Function,
    mutate_w_func_globals_obj,
    mutate_w_func_globals_obj_lock
);
pyre_object::quasi_immut_words!(Function, mutate_closure, mutate_closure_lock);
pyre_object::quasi_immut_words!(Function, mutate_defs_w, mutate_defs_w_lock);
pyre_object::quasi_immut_words!(Function, mutate_name, mutate_name_lock);
pyre_object::quasi_immut_words!(Function, mutate_w_qualname, mutate_w_qualname_lock);
pyre_object::quasi_immut_words!(Function, mutate_w_objclass, mutate_w_objclass_lock);
pyre_object::quasi_immut_words!(
    Function,
    mutate_w_text_signature,
    mutate_w_text_signature_lock
);
pyre_object::quasi_immut_words!(Function, mutate_w_kw_defs, mutate_w_kw_defs_lock);

/// Number of `?` entries in `function.py:34-42 _immutable_fields_`.
///
/// Anchored on the highest-numbered [`QuasiImmutSlot`] variant, so an entry
/// added at the end of that enum extends the bound rather than needing the
/// count restated here.
pub const QUASI_IMMUT_SLOT_COUNT: usize = (QuasiImmutSlot::WKwDefs as usize) + 1;

/// Which `_immutable_fields_` `?` entry a quasi-immutable operation names.
///
/// `quasiimmut.py` keys everything off the mutate-field *name*. The tag
/// names which embedded `mutate_<name>` a setter stores under
/// (`quasi_immut_store!`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, majit_macros::FieldlessEnumArg)]
pub enum QuasiImmutSlot {
    Code,
    WFuncGlobalsObj,
    Closure,
    DefsW,
    Name,
    WQualname,
    WObjclass,
    WTextSignature,
    WKwDefs,
}

impl QuasiImmutSlot {
    /// Every `?` entry in `_immutable_fields_` order.
    pub const ALL: [QuasiImmutSlot; QUASI_IMMUT_SLOT_COUNT] = [
        QuasiImmutSlot::Code,
        QuasiImmutSlot::WFuncGlobalsObj,
        QuasiImmutSlot::Closure,
        QuasiImmutSlot::DefsW,
        QuasiImmutSlot::Name,
        QuasiImmutSlot::WQualname,
        QuasiImmutSlot::WObjclass,
        QuasiImmutSlot::WTextSignature,
        QuasiImmutSlot::WKwDefs,
    ];

    /// Discriminant order is the `_immutable_fields_` order, so `as usize` is
    /// the index.
    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    /// The slot `quasiimmut.py get_mutate_field_name` spells as `name`.
    pub fn from_mutate_field_name(name: &str) -> Self {
        match name {
            "mutate_code" => QuasiImmutSlot::Code,
            "mutate_w_func_globals_obj" => QuasiImmutSlot::WFuncGlobalsObj,
            "mutate_closure" => QuasiImmutSlot::Closure,
            "mutate_defs_w" => QuasiImmutSlot::DefsW,
            "mutate_name" => QuasiImmutSlot::Name,
            "mutate_w_qualname" => QuasiImmutSlot::WQualname,
            "mutate_w_objclass" => QuasiImmutSlot::WObjclass,
            "mutate_w_text_signature" => QuasiImmutSlot::WTextSignature,
            "mutate_w_kw_defs" => QuasiImmutSlot::WKwDefs,
            _ => panic!("unknown mutate field name {name:?}"),
        }
    }
}

impl Function {
    #[inline]
    pub fn mutate_code(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(&self.mutate_code, &self.mutate_code_lock)
    }

    #[inline]
    pub fn mutate_w_func_globals_obj(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(
            &self.mutate_w_func_globals_obj,
            &self.mutate_w_func_globals_obj_lock,
        )
    }

    #[inline]
    pub fn mutate_closure(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(&self.mutate_closure, &self.mutate_closure_lock)
    }

    #[inline]
    pub fn mutate_defs_w(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(&self.mutate_defs_w, &self.mutate_defs_w_lock)
    }

    #[inline]
    pub fn mutate_name(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(&self.mutate_name, &self.mutate_name_lock)
    }

    #[inline]
    pub fn mutate_w_qualname(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(&self.mutate_w_qualname, &self.mutate_w_qualname_lock)
    }

    #[inline]
    pub fn mutate_w_objclass(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(&self.mutate_w_objclass, &self.mutate_w_objclass_lock)
    }

    #[inline]
    pub fn mutate_w_text_signature(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(
            &self.mutate_w_text_signature,
            &self.mutate_w_text_signature_lock,
        )
    }

    #[inline]
    pub fn mutate_w_kw_defs(&self) -> QuasiImmutField<'_> {
        QuasiImmutField::new(&self.mutate_w_kw_defs, &self.mutate_w_kw_defs_lock)
    }

    /// The inline `mutate_<name>` field `quasiimmut.py get_mutate_field_name`
    /// names for `slot`.
    #[inline]
    pub fn mutate_field(&self, slot: QuasiImmutSlot) -> QuasiImmutField<'_> {
        match slot {
            QuasiImmutSlot::Code => self.mutate_code(),
            QuasiImmutSlot::WFuncGlobalsObj => self.mutate_w_func_globals_obj(),
            QuasiImmutSlot::Closure => self.mutate_closure(),
            QuasiImmutSlot::DefsW => self.mutate_defs_w(),
            QuasiImmutSlot::Name => self.mutate_name(),
            QuasiImmutSlot::WQualname => self.mutate_w_qualname(),
            QuasiImmutSlot::WObjclass => self.mutate_w_objclass(),
            QuasiImmutSlot::WTextSignature => self.mutate_w_text_signature(),
            QuasiImmutSlot::WKwDefs => self.mutate_w_kw_defs(),
        }
    }
}

/// The `mutate_<name>` field for one `?` entry, or `None` when `obj` does not
/// carry the `Function` layout the slot lives in.
///
/// Reaching a slot casts `obj` to `*const Function`, so the carrier test is the
/// precondition for the cast, not a convenience. `is_function_carrier` is the
/// right predicate rather than a bare `FUNCTION_TYPE` comparison: the four
/// types `function_new_impl` stamps — `function`, `builtin_function_or_method`,
/// `method_descriptor`, `wrapper_descriptor` — all allocate a real `Function`
/// whose slots are initialised, and skipping any of them would leave a write
/// unannounced. Under-invalidation is the unsound direction; over-invalidation
/// is not (`quasiimmut.py`).
///
/// Answers `None` only for a non-carrier. A carrier's inline field is always
/// present; a still-null `mutate_<name>` is `quasiimmut.py`'s "nothing folded
/// the field", not an absent block.
///
/// # Safety
/// `obj` must be null or point at a live `PyObject`.
pub unsafe fn function_quasi_immut_field<'a>(
    obj: PyObjectRef,
    slot: QuasiImmutSlot,
) -> Option<QuasiImmutField<'a>> {
    if obj.is_null() || !unsafe { is_function_carrier(obj) } {
        return None;
    }
    let f = obj as *const Function;
    Some(unsafe { (*f).mutate_field(slot) })
}

/// `quasiimmut.py get_current_qmut_instance` — resolve the instance
/// while the read is still being recorded, so a write reached later in the same
/// trace sees a non-null mutate field and aborts the attempt, and the recording
/// can carry the instance to `compile.py:204-207`.
///
/// # Safety
/// `obj` must be null or point at a live `PyObject`.
pub unsafe fn function_current_qmut_instance(
    obj: PyObjectRef,
    slot: QuasiImmutSlot,
) -> Option<std::sync::Arc<pyre_object::quasiimmut::QuasiImmut>> {
    if obj.is_null() || !unsafe { is_function_carrier(obj) } {
        return None;
    }
    let f = obj as *const Function;
    Some(unsafe { (*f).mutate_field(slot).get_current_qmut_instance() })
}

/// Drop glue for the inline `mutate_<name>` fields, registered on
/// `FUNCTION_GC_TYPE_ID`.
///
/// Touches only those fields. The `name` box is its own allocation — a GC
/// storage box when the collector owns the function, `malloc_raw` on the
/// pre-hook fallback — reclaimed by that box's drop glue when it is managed,
/// so this must not reach it. A holder destructor that did would double-free
/// a box swept before its owner.
///
/// [`QuasiImmutField::reclaim`] swaps each word to null before freeing it, so a `Function` reached twice
/// frees once. A still-null field (nothing folded it, including on a function `emit_make_function_inline`
/// allocated) frees nothing.
///
/// # Safety
/// `addr` must point at a live `Function` the collector is reclaiming, exactly
/// once.
pub unsafe fn function_destructor(addr: usize) {
    let f = addr as *mut Function;
    for slot in QuasiImmutSlot::ALL {
        unsafe { (*f).mutate_field(slot).reclaim() };
    }
}

/// function.py — `class BuiltinFunction(Function): can_change_code = False`
pub type BuiltinFunction = Function;
/// function.py — `class FunctionWithFixedCode(Function): can_change_code = False`
pub type FunctionWithFixedCode = Function;
pub type Method = pyre_object::function::Method;
pub type StaticMethod = pyre_object::function::StaticMethod;
pub type ClassMethod = pyre_object::function::ClassMethod;

/// The write barrier of a `Function` field store.
///
/// A trace records the store as `setfield_gc`, whose own barrier the backend
/// emits (`rewrite.py handle_write_barrier_setfield`), and a residual call on
/// the function would force a virtual one. A `def` (`can_change_code`) is
/// always collector-owned (`function_new_impl`), so a trace makes no call for
/// it. A builtin carrier can be Box-immortal and keeps the call.
#[inline]
fn function_write_barrier(obj: PyObjectRef) {
    if majit_metainterp::jit::we_are_jitted()
        && unsafe { (*(obj as *const Function)).can_change_code }
    {
        return;
    }
    pyre_object::gc_hook::try_gc_write_barrier(obj as pyre_object::gc_hook::GCREF);
    // A Box-immortal function's children are reached only through
    // `walk_raw_function_roots`, which clean minor collections skip;
    // record every field store (gc_roots.rs prebuilt-root tracking).
    // RPython's GC transform inserts the old-to-young `write_barrier`
    // (minimark.py) after such post-alloc field stores; pyre has no
    // transform pass, so callers run it by hand through this helper.
    pyre_object::gc_roots::mark_prebuilt_roots_dirty();
}

/// Field offset of `code` within `Function`, for JIT field access.
pub const FUNCTION_CODE_OFFSET: usize = std::mem::offset_of!(Function, code);
/// Field offset of `name` within `Function`.
pub const FUNCTION_NAME_OFFSET: usize = std::mem::offset_of!(Function, name);
/// Field offset of wrapped `__name__` within `Function`.
pub const FUNCTION_W_NAME_OFFSET: usize = std::mem::offset_of!(Function, w_name);
/// Field offset of `closure` within `Function`.
pub const FUNCTION_CLOSURE_OFFSET: usize = std::mem::offset_of!(Function, closure);
/// Field offset of `defs_w` within `Function`.
pub const FUNCTION_DEFS_W_OFFSET: usize = std::mem::offset_of!(Function, defs_w);
/// Field offset of `w_kw_defs` within `Function`.
pub const FUNCTION_W_KW_DEFS_OFFSET: usize = std::mem::offset_of!(Function, w_kw_defs);
/// Field offset of `w_module` within `Function`.
pub const FUNCTION_W_MODULE_OFFSET: usize = std::mem::offset_of!(Function, w_module);
/// Field offset of `w_func_globals_obj` within `Function` — the
/// lazy-cached canonical W_DictObject for `w_func_globals`.
pub const FUNCTION_W_FUNC_GLOBALS_OBJ_OFFSET: usize =
    std::mem::offset_of!(Function, w_func_globals_obj);
/// Field offset of CPython 3.14 `func_builtins`.
pub const FUNCTION_W_BUILTINS_OFFSET: usize = std::mem::offset_of!(Function, w_builtins);
/// Field offset of `w_ann` within `Function` — the
/// `function.py:50 w_ann` annotations dict slot.
pub const FUNCTION_W_ANN_OFFSET: usize = std::mem::offset_of!(Function, w_ann);
/// Field offset of `w_annotate` within `Function` — the PEP 649
/// `__annotate__` callable slot.
pub const FUNCTION_W_ANNOTATE_OFFSET: usize = std::mem::offset_of!(Function, w_annotate);
/// Field offset of PyPy `Function.w_func_dict`.
pub const FUNCTION_W_FUNC_DICT_OFFSET: usize = std::mem::offset_of!(Function, w_func_dict);
/// Field offset of CPython 3.14 `func_typeparams`.
pub const FUNCTION_W_TYPEPARAMS_OFFSET: usize = std::mem::offset_of!(Function, w_typeparams);
/// Field offset of `w_doc` within `Function` — the
/// `function.py:375 w_doc` docstring cache slot.
pub const FUNCTION_W_DOC_OFFSET: usize = std::mem::offset_of!(Function, w_doc);
/// Field offset of `w_qualname` within `Function` — the
/// `function.py:54 qualname` slot.
pub const FUNCTION_W_QUALNAME_OFFSET: usize = std::mem::offset_of!(Function, w_qualname);
/// Field offset of `w_objclass` within `Function` — the
/// `function.py:498-504 w_objclass` slot.
pub const FUNCTION_W_OBJCLASS_OFFSET: usize = std::mem::offset_of!(Function, w_objclass);
/// Field offset of `w_text_signature` within `Function` — the
/// `function.py:487-496 w_text_signature` slot.
pub const FUNCTION_W_TEXT_SIGNATURE_OFFSET: usize =
    std::mem::offset_of!(Function, w_text_signature);
/// Field offset of `w_new_self` within `Function` — the builtin
/// `__new__` descriptor's `__self__` (defining type).
pub const FUNCTION_W_NEW_SELF_OFFSET: usize = std::mem::offset_of!(Function, w_new_self);
/// Field offset of PyPy `BuiltinFunction.w_moduleobj`.
pub const FUNCTION_W_MODULEOBJ_OFFSET: usize = std::mem::offset_of!(Function, w_moduleobj);
/// Field offset of the `make_weakref_descr` `_lifeline_` slot.
pub const FUNCTION_LIFELINE_OFFSET: usize = std::mem::offset_of!(Function, lifeline);
/// Field offsets of the inline `mutate_<name>` words within `Function`.
/// Declared `Type::Ref` on `FUNCTION_DESCR_GROUP` so `clear_gc_fields` NULLs
/// both words of each [`QuasiImmutField`] behind a JIT allocation; absent from
/// [`FUNCTION_GC_PTR_OFFSETS`] so the collector never traces them.
pub const FUNCTION_MUTATE_CODE_OFFSET: usize = std::mem::offset_of!(Function, mutate_code);
pub const FUNCTION_MUTATE_W_FUNC_GLOBALS_OBJ_OFFSET: usize =
    std::mem::offset_of!(Function, mutate_w_func_globals_obj);
pub const FUNCTION_MUTATE_CLOSURE_OFFSET: usize = std::mem::offset_of!(Function, mutate_closure);
pub const FUNCTION_MUTATE_DEFS_W_OFFSET: usize = std::mem::offset_of!(Function, mutate_defs_w);
pub const FUNCTION_MUTATE_NAME_OFFSET: usize = std::mem::offset_of!(Function, mutate_name);
pub const FUNCTION_MUTATE_W_QUALNAME_OFFSET: usize =
    std::mem::offset_of!(Function, mutate_w_qualname);
pub const FUNCTION_MUTATE_W_OBJCLASS_OFFSET: usize =
    std::mem::offset_of!(Function, mutate_w_objclass);
pub const FUNCTION_MUTATE_W_TEXT_SIGNATURE_OFFSET: usize =
    std::mem::offset_of!(Function, mutate_w_text_signature);
pub const FUNCTION_MUTATE_W_KW_DEFS_OFFSET: usize =
    std::mem::offset_of!(Function, mutate_w_kw_defs);

/// Byte offset of the inline `mutate_<name>` field for `slot`.
pub const fn function_mutate_field_offset(slot: QuasiImmutSlot) -> usize {
    match slot {
        QuasiImmutSlot::Code => FUNCTION_MUTATE_CODE_OFFSET,
        QuasiImmutSlot::WFuncGlobalsObj => FUNCTION_MUTATE_W_FUNC_GLOBALS_OBJ_OFFSET,
        QuasiImmutSlot::Closure => FUNCTION_MUTATE_CLOSURE_OFFSET,
        QuasiImmutSlot::DefsW => FUNCTION_MUTATE_DEFS_W_OFFSET,
        QuasiImmutSlot::Name => FUNCTION_MUTATE_NAME_OFFSET,
        QuasiImmutSlot::WQualname => FUNCTION_MUTATE_W_QUALNAME_OFFSET,
        QuasiImmutSlot::WObjclass => FUNCTION_MUTATE_W_OBJCLASS_OFFSET,
        QuasiImmutSlot::WTextSignature => FUNCTION_MUTATE_W_TEXT_SIGNATURE_OFFSET,
        QuasiImmutSlot::WKwDefs => FUNCTION_MUTATE_W_KW_DEFS_OFFSET,
    }
}

/// GC type id assigned to `Function` at JitDriver init time. Held as
/// a constant alongside the struct (rather than runtime-queried) so
/// the allocation hook can reach it without a back-channel, mirroring
/// `W_INT_GC_TYPE_ID` / `W_FLOAT_GC_TYPE_ID` / `BUILTIN_CODE_GC_TYPE_ID`.
/// `pyre/pyre-jit/src/eval.rs` asserts the same id is returned by
/// `gc.register_type(...)` so any drift panics on startup.
///
/// `BuiltinFunction` (gateway.py module-level builtins) and
/// `FunctionWithFixedCode` are Rust type aliases of `Function`, so
/// instances of those PyTypes share this tid via the
/// `register_vtable_for_type` mapping.
pub const FUNCTION_GC_TYPE_ID: u32 = 14;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `Function`.
pub static FUNCTION_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::with(FUNCTION_GC_TYPE_ID);

/// Fixed payload size used by `gct_fv_gc_malloc`'s `c_size`
/// (`framework.py:811`).
pub const FUNCTION_OBJECT_SIZE: usize = std::mem::size_of::<Function>();

/// Byte offsets of the inline `PyObjectRef`-shaped fields the GC must
/// trace during minor collection. `code` is included because
/// `BuiltinCode` is now allocated through `malloc_typed`
/// (`gateway.rs`'s `builtin_code_new_full`) and therefore lives in the GC
/// heap; `PyCode` is likewise a normal movable GC object, so tracing this slot
/// is what forwards it when a minor collection moves it.
/// `function.py:47 _immutable_fields_ = ['code?', ...]` matches PyPy's
/// Function.code? — an immutable GC reference traced as part of the
/// closure / defs_w / w_kw_defs / w_module set.
///
/// `can_change_code` is a `bool` and thus non-GC. `name` is an rstr `STR`
/// (`function.py self.name = forcename or code.co_name`): a GC-managed
/// payload when the collector owns the function, an immortal leaf
/// (`init_gc_object_immortal`) otherwise. Either form carries a readable
/// `GcHeader`.
///
/// `ob.w_class` is intentionally absent, mirroring how W_IntObject /
/// W_FloatObject leave the typeptr-shaped header field out of their
/// `gc_ptr_offsets`. W_TypeObject instances are static-region and
/// not subject to nursery relocation.
pub const FUNCTION_GC_PTR_OFFSETS: [usize; 19] = [
    FUNCTION_CODE_OFFSET,
    // `name` — rstr `STR` (`function.py self.name`).
    FUNCTION_NAME_OFFSET,
    // `function.py:51 self.name` — wrapped `__name__` stamped at construction
    // or via `f.__name__ = ...`.
    FUNCTION_W_NAME_OFFSET,
    FUNCTION_CLOSURE_OFFSET,
    FUNCTION_DEFS_W_OFFSET,
    FUNCTION_W_KW_DEFS_OFFSET,
    FUNCTION_W_MODULE_OFFSET,
    // `function.py:57 w_func_globals` — the module namespace dict object,
    // the function's sole globals carrier; traced for the lifetime of the
    // function so its `__globals__` identity survives minor collection.
    FUNCTION_W_FUNC_GLOBALS_OBJ_OFFSET,
    // CPython 3.14 `func_builtins` — frozen at Function construction.
    FUNCTION_W_BUILTINS_OFFSET,
    // `function.py:50 w_ann` — annotations dict, allocated lazily on
    // first read by the getter or stamped at MAKE_FUNCTION time.
    FUNCTION_W_ANN_OFFSET,
    // PEP 649 `__annotate__` callable stamped by MAKE_FUNCTION's
    // Annotate flag; live until the first `__annotations__` read
    // materialises `w_ann`.
    FUNCTION_W_ANNOTATE_OFFSET,
    // `function.py:68 w_func_dict` — lazily allocated instance dict.
    FUNCTION_W_FUNC_DICT_OFFSET,
    // CPython 3.14 `func_typeparams` — tuple or null for the empty default.
    FUNCTION_W_TYPEPARAMS_OFFSET,
    // `function.py:375 w_doc` — docstring slot cached on first read.
    FUNCTION_W_DOC_OFFSET,
    // `function.py:54 qualname` — qualified name slot stamped at
    // construction or via `f.__qualname__ = ...`.
    FUNCTION_W_QUALNAME_OFFSET,
    // `function.py:498-504 w_objclass` — bound class for descriptor
    // introspection (`inspect.getfullargspec` etc.).
    FUNCTION_W_OBJCLASS_OFFSET,
    // `function.py:487-496 w_text_signature` — PEP 437 text signature
    // line stripped from the docstring.
    FUNCTION_W_TEXT_SIGNATURE_OFFSET,
    // `w_new_self` is intentionally absent: it holds the defining type
    // of a builtin `__new__` carrier, a static-region W_TypeObject that
    // is never nursery-relocated (same reasoning as `ob.w_class`).
    // PyPy `BuiltinFunction.w_moduleobj` is an ordinary GC module reference.
    FUNCTION_W_MODULEOBJ_OFFSET,
    FUNCTION_LIFELINE_OFFSET,
];

impl pyre_object::lltype::GcType for Function {
    fn type_id() -> u32 {
        FUNCTION_GC_TYPE_ID
    }
    const SIZE: usize = FUNCTION_OBJECT_SIZE;
}

/// Allocate a new `Function`.
///
/// `code` is a pointer to a Code object (PyCode) cast to `*const ()`.
/// `name` is the function name (`function.py self.name`, an rstr `STR`).
/// `w_func_globals_obj` is the defining module's namespace dict object
/// (shared), or `PY_NULL` for a globals-less carrier.
pub fn function_new(code: *const (), name: String, w_func_globals_obj: PyObjectRef) -> PyObjectRef {
    function_new_with_closure(code, name, w_func_globals_obj, PY_NULL)
}

/// Allocate a new `Function` with a closure.
///
/// `Function.__init__` —
/// `self.w_func_globals = w_globals` stores the user-visible
/// `__globals__` dict object directly, so the function's `__globals__`
/// identity IS the supplied `PyObjectRef`.  `closure` is a tuple of cell
/// objects, or PY_NULL if no closure; stored as the `closure?[*]` list.
pub fn function_new_with_closure(
    code: *const (),
    name: String,
    w_func_globals_obj: PyObjectRef,
    closure: PyObjectRef,
) -> PyObjectRef {
    // The closure list is a collecting allocation; the code object and the
    // globals are read back from their roots after it.
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[code as PyObjectRef, w_func_globals_obj, closure]);
    let closure_list = unsafe { function_closure_from_tuple(roots.get(base + 2)) };
    if closure_list.is_null()
        && !roots.get(base + 2).is_null()
        && !unsafe { pyre_object::is_none(roots.get(base + 2)) }
        && pyre_object::gc_hook::gc_alloc_failed_pending()
    {
        return PY_NULL;
    }
    function_new_impl_from_host_name(
        &FUNCTION_TYPE,
        roots.get(base) as *const (),
        &name,
        roots.get(base + 1),
        closure_list,
        true,
    )
}

/// Host `String` / `&str` name → one managed rstr `STR`, then [`function_new_impl`].
///
/// `function.py self.name = forcename or code.co_name` is an RPython `str`:
/// the `_utf8` of a fresh wrapper (`space.newtext(name)`), the same `STR` a
/// `co_name` object hands [`function_new_from_code`].  The wrapper is what
/// rides the shadow stack.  Runtime names are not interned
/// (`CONST_STR_CACHE` / `prebuilt_str_storage`).
fn function_new_impl_from_host_name(
    ob_type: &'static PyType,
    code: *const (),
    name: &str,
    w_func_globals_obj: PyObjectRef,
    closure: *mut FixedObjectArray,
    can_change_code: bool,
) -> PyObjectRef {
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[
        code as PyObjectRef,
        w_func_globals_obj,
        closure as PyObjectRef,
    ]);
    let w_name = pyre_object::w_str_new_managed(name);
    if w_name.is_null() {
        return pyre_object::PY_NULL;
    }
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_name);
    function_new_impl(
        ob_type,
        pyre_object::gc_roots::shadow_stack_get(base) as *const (),
        unsafe { w_str_storage(pyre_object::gc_roots::shadow_stack_get(name_slot)) },
        pyre_object::gc_roots::shadow_stack_get(base + 1),
        pyre_object::gc_roots::shadow_stack_get(base + 2) as *mut FixedObjectArray,
        can_change_code,
    )
}

/// `pyopcode.py MAKE_FUNCTION` construction: both the name and the
/// qualified name come off the code object, so neither allocates.
///
/// `function.py:51-54`:
///
/// ```python
/// self.name = forcename or code.co_name
/// self.qualname = qualname or self.name
/// ```
///
/// `w_code` is the code wrapper the new function keeps in its `code` slot; it
/// owns the borrowed `co_name` and the shared realized `co_qualname`.
pub fn function_new_from_code(w_code: PyObjectRef, w_func_globals_obj: PyObjectRef) -> PyObjectRef {
    // `PyCode` is a normal movable `W_Root` in `pycode.py`. Keep both inputs
    // in the shadow stack across lazy name/qualname realization and Function
    // allocation, and reload the code pointer before every use.
    let roots = pyre_object::gc_roots::push_roots();
    let root_base = roots.publish(&[w_code, w_func_globals_obj]);
    roots.normalize(root_base, 2);
    let w_code = roots.get(root_base);
    // `Function.__init__` sets `self.name = code.co_name`; realize the shared
    // wrapped name first so Function.name can name its `STR` payload (a
    // header-bearing rstr leaf), not an interior pointer into
    // `CodeObject.obj_name`. `w_code_qualname_obj` may collect, so the
    // `w_str_storage` read below reloads the wrapper and reads `_utf8` off
    // that forwarded object.
    let _ = unsafe { crate::pycode::w_code_name_obj(w_code) };
    // `function.py self.qualname = qualname or self.name`.  The code object
    // realizes one wrapped qualname and every function built from it names that
    // object, so a later `__code__ = new_code` assignment leaves
    // `__qualname__` alone (`pyopcode.py:1457` stamps it at construction).
    // Realize it BEFORE the function so the one allocation that can collect
    // runs while no unrooted function is live.
    unsafe { crate::pycode::w_code_qualname_obj(roots.get(root_base)) };
    let w_code = roots.get(root_base);
    let w_name = unsafe { crate::pycode::w_code_name_obj(w_code) };
    // `Function.name` is an rstr `STR` (`function.py self.name = code.co_name`).
    // UTF-8 wrappers share `_utf8`; a lone-surrogate `co_name` stays on `w_name`
    // as the exact wrapper and the payload is a lossy mirror. `function_new_impl`
    // pins the header-bearing STR across its collecting calls. A missing or
    // lone-surrogate `co_name` takes the `_utf8` of a fresh wrapper around the
    // empty name or the mirror, so every arm yields the same rstr `STR`.
    let name = if !w_name.is_null() && unsafe { w_str_is_utf8(w_name) } {
        unsafe { w_str_storage(w_name) }
    } else {
        let mirror = if w_name.is_null() {
            String::new()
        } else {
            unsafe { name_utf8_mirror(w_name) }
        };
        let w_mirror = pyre_object::w_str_new_managed(&mirror);
        if w_mirror.is_null() {
            return pyre_object::PY_NULL;
        }
        unsafe { w_str_storage(w_mirror) }
    };
    let func = function_new_impl(
        &FUNCTION_TYPE,
        roots.get(root_base) as *const (),
        name,
        roots.get(root_base + 1),
        std::ptr::null_mut(),
        true,
    );
    if func.is_null() {
        return PY_NULL;
    }
    // `malloc_fixedsize` births the Function in the nursery; pin it before
    // the construction-time name/qualname stamps, which may collect.
    let func_slot = roots.publish(&[func]);
    // `pick_builtin_obj` inside the constructor is a collection point, so read
    // the realized values back through the forwarded code root rather than a
    // stale pre-call copy. These calls are plain cache hits.
    let w_name = unsafe { crate::pycode::w_code_name_obj(roots.get(root_base)) };
    if !w_name.is_null() {
        unsafe { function_set_name_obj(roots.get(func_slot), w_name) };
    }
    let w_qualname = unsafe { crate::pycode::w_code_qualname_obj(roots.get(root_base)) };
    if !w_qualname.is_null() {
        unsafe { function_set_qualname(roots.get(func_slot), w_qualname) };
    }
    roots.get(func_slot)
}

/// Field block `function_new_impl` publishes for a new `Function`.
///
/// `Function.__init__` leaves the attribute slots null. Each `mutate_<name>`
/// is a fresh null mutate-word pair — `quasiimmut` `mutate_<name>` stays
/// null until the first read is recorded — so a caller that wraps an existing
/// function must assign copied slots afterwards. Copying that function by
/// value would share its watchers.
fn function_object_value(
    ob_type: &'static PyType,
    code: *const (),
    name: *mut UnicodeValueStorage,
    w_func_globals_obj: PyObjectRef,
    closure: *mut FixedObjectArray,
    w_builtins: PyObjectRef,
    can_change_code: bool,
) -> Function {
    Function {
        ob: PyObject {
            ob_type: ob_type as *const PyType,
            w_class: pyre_object::pyobject::get_instantiate(ob_type),
        },
        code,
        can_change_code,
        name,
        w_name: PY_NULL,
        closure,
        defs_w: empty_defs_w(),
        w_kw_defs: PY_NULL,
        w_module: PY_NULL,
        w_func_globals_obj,
        w_builtins,
        w_ann: PY_NULL,
        w_annotate: PY_NULL,
        w_func_dict: PY_NULL,
        w_typeparams: PY_NULL,
        w_doc: PY_NULL,
        w_qualname: PY_NULL,
        w_objclass: PY_NULL,
        w_text_signature: PY_NULL,
        w_new_self: PY_NULL,
        w_moduleobj: PY_NULL,
        mutate_code: null_mutate_word(),
        mutate_code_lock: null_mutate_lock(),
        mutate_w_func_globals_obj: null_mutate_word(),
        mutate_w_func_globals_obj_lock: null_mutate_lock(),
        mutate_closure: null_mutate_word(),
        mutate_closure_lock: null_mutate_lock(),
        mutate_defs_w: null_mutate_word(),
        mutate_defs_w_lock: null_mutate_lock(),
        mutate_name: null_mutate_word(),
        mutate_name_lock: null_mutate_lock(),
        mutate_w_qualname: null_mutate_word(),
        mutate_w_qualname_lock: null_mutate_lock(),
        mutate_w_objclass: null_mutate_word(),
        mutate_w_objclass_lock: null_mutate_lock(),
        mutate_w_text_signature: null_mutate_word(),
        mutate_w_text_signature_lock: null_mutate_lock(),
        mutate_w_kw_defs: null_mutate_word(),
        mutate_w_kw_defs_lock: null_mutate_lock(),
        lifeline: PY_NULL,
    }
}

/// Allocate a `Function` object.
///
/// `function.py` `class Function(W_Root)` — one GC object for builtin and
/// user code. `malloc_typed_managed` is `malloc_fixedsize` (`incminimark.py`):
/// ordinary instances of this size are born in the nursery and may move.
/// Compiled loops keep a Function as a `gcrefs` / `load_from_gc_table`
/// constant (`rewrite.py` `remove_constptr`); the GC updates the slot, so
/// a move is not a loop invalidation.
/// `lltype::malloc_typed` is only the pre-hook fallback.
/// The tracer cannot model either call, so the JIT residualises this function
/// (`@dont_look_inside`, `rlib/jit.py`), the `box_str_constant` /
/// `try_gc_add_root` twin.
#[majit_macros::dont_look_inside]
pub(crate) fn function_new_impl(
    ob_type: &'static PyType,
    code: *const (),
    name: *mut Utf8Str,
    w_func_globals_obj: PyObjectRef,
    closure: *mut FixedObjectArray,
    can_change_code: bool,
) -> PyObjectRef {
    // `gct_fv_gc_malloc` bracket pattern (`framework.py`) for
    // `malloc_typed_managed` / `malloc_fixedsize` (`incminimark.py`).
    // `closure`, `code`, `w_func_globals_obj`, and the name `STR`
    // (`function.py self.name = forcename or code.co_name`) are GCREF roots
    // across the alloc — `BuiltinCode` lives in the GC heap (`gateway.rs`'s
    // `builtin_code_new_full` malloc_typed) and `PyCode` is movable; the
    // walker's `is_in_nursery` filter (`majit-gc/src/collector.rs`)
    // is what makes the heterogeneous case safe. The name `STR` is a
    // residual argument (`Ptr(STR)`); `malloc_typed_managed` may collect,
    // so every pinned input is reloaded after the allocation before it is
    // stored.
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[
        name as PyObjectRef,
        closure as PyObjectRef,
        code as PyObjectRef,
        w_func_globals_obj,
    ]);
    // CPython 3.14 `_PyDict_LoadBuiltinsFromGlobals` at function construction:
    // retain the selected mapping identity even if the globals entry changes
    // later.  Its `_Py_dict_lookup_threadsafe_stackref` reads the native dict
    // backing directly (including for a dict subclass), and a missing key
    // inherits `PyEval_GetBuiltins()` from the live caller frame.  This differs
    // from PyPy's `pick_builtin`, whose missing-key result is a fresh anonymous
    // module containing only `None`; 3.14 is pyre's compatibility target for
    // the observable `function.__builtins__` field.
    //
    // Builtin/gateway carriers have no globals and keep a null slot.
    let w_func_globals_obj = pyre_object::gc_roots::shadow_stack_get(base + 3);
    let w_builtins = if w_func_globals_obj.is_null() {
        PY_NULL
    } else {
        let globals_backing = crate::type_methods::resolve_dict_backing(w_func_globals_obj);
        let selected = if globals_backing.is_null() {
            None
        } else {
            unsafe { pyre_object::w_dict_getitem_str(globals_backing, "__builtins__") }
        }
        .unwrap_or_else(|| {
            let exec_ctx = crate::call::take_last_exec_ctx();
            if exec_ctx.is_null() {
                return PY_NULL;
            }
            let frame = unsafe { (*exec_ctx).gettopframe_raw() };
            if frame.is_null() {
                crate::baseobjspace::space_builtin_dict()
            } else {
                unsafe { (*frame).fget_f_builtins() }
            }
        });
        if !selected.is_null() && unsafe { pyre_object::is_module(selected) } {
            unsafe { pyre_object::w_module_get_w_dict(selected) }
        } else {
            selected
        }
    };
    let builtins_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_builtins);

    // Resolving builtins may collect. Reload every pinned input before
    // embedding it in the new Function; the original raw locals are not
    // rewritten when the shadow-stack slots are forwarded.
    let name_ptr = pyre_object::gc_roots::shadow_stack_get(base) as *mut UnicodeValueStorage;
    let closure = pyre_object::gc_roots::shadow_stack_get(base + 1) as *mut FixedObjectArray;
    let code = pyre_object::gc_roots::shadow_stack_get(base + 2) as *const ();
    let w_func_globals_obj = pyre_object::gc_roots::shadow_stack_get(base + 3);
    let w_builtins = pyre_object::gc_roots::shadow_stack_get(builtins_slot);

    // `function.py` `Function` is one GC object whether or not its code is a
    // `BuiltinCode`. `malloc_typed_managed` returns null when
    // `_ll_malloc_fixedsize` stored MemoryError.
    let obj = pyre_object::lltype::malloc_typed_managed(function_object_value(
        ob_type,
        code,
        name_ptr,
        w_func_globals_obj,
        closure,
        w_builtins,
        can_change_code,
    )) as PyObjectRef;
    if obj.is_null() {
        return PY_NULL;
    }
    // `malloc_fixedsize` may collect. Store the forwarded inputs into the
    // new Function; the payload `malloc_typed_managed` wrote can still name
    // pre-forwarding addresses.
    unsafe {
        let func = obj as *mut Function;
        (*func).name = pyre_object::gc_roots::shadow_stack_get(base) as *mut UnicodeValueStorage;
        (*func).closure =
            pyre_object::gc_roots::shadow_stack_get(base + 1) as *mut FixedObjectArray;
        (*func).code = pyre_object::gc_roots::shadow_stack_get(base + 2) as *const ();
        (*func).w_func_globals_obj = pyre_object::gc_roots::shadow_stack_get(base + 3);
        (*func).w_builtins = pyre_object::gc_roots::shadow_stack_get(builtins_slot);
    }
    // Nursery birth ignores the barrier. A nursery-full spill is old-gen
    // with `TRACK_YOUNG_PTRS` and must join the remembered set so a minor
    // forwards the young children. The setters barrier just ahead of their
    // single store; a bulk write has no such point, so barrier once behind
    // it for the whole initial set.
    function_write_barrier(obj);
    obj
}

/// function.py — `class FunctionWithFixedCode(Function): can_change_code = False`
/// Allocate a function whose code pointer the JIT can treat as immutable.
pub fn function_new_with_fixed_code(
    code: *const (),
    name: String,
    w_func_globals_obj: PyObjectRef,
) -> PyObjectRef {
    function_new_impl_from_host_name(
        &FUNCTION_TYPE,
        code,
        &name,
        w_func_globals_obj,
        std::ptr::null_mut(),
        false,
    )
}

/// Expose a type-owned `FunctionWithFixedCode` as a method descriptor.
///
/// PyPy performs the ownership step in `TypeCache.build`, where it finds
/// `FunctionWithFixedCode` values in a `TypeDef` and stamps their
/// `objclass`/qualified name.  A fixed-code function can also be a standalone
/// callable (for example `itertools.chain`), so allocation alone cannot decide
/// its public descriptor kind.  Retag it only when that same TypeCache step
/// establishes a defining type.
///
/// The payload and GC layout are unchanged: `METHOD_DESCRIPTOR_TYPE` is an
/// alias of the `Function` GC type, just as `SLOT_WRAPPER_TYPE` is.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_mark_method_descriptor(function: PyObjectRef) {
    unsafe {
        (*function).ob_type = &METHOD_DESCRIPTOR_TYPE;
        (*function).w_class = pyre_object::get_instantiate(&METHOD_DESCRIPTOR_TYPE);
    }
}

/// function.py — `class BuiltinFunction(Function): can_change_code = False`
/// Allocate a module builtin whose typedef intentionally omits `__get__`.
pub fn function_new_builtin(
    code: *const (),
    name: String,
    w_func_globals_obj: PyObjectRef,
) -> PyObjectRef {
    function_new_impl_from_host_name(
        &BUILTIN_FUNCTION_TYPE,
        code,
        &name,
        w_func_globals_obj,
        std::ptr::null_mut(),
        false,
    )
}

/// Allocate an immutable slot-wrapper descriptor backed by `BuiltinCode`.
pub fn function_new_slot_wrapper(code: *const (), name: String) -> PyObjectRef {
    function_new_impl_from_host_name(
        &SLOT_WRAPPER_TYPE,
        code,
        &name,
        PY_NULL,
        std::ptr::null_mut(),
        false,
    )
}

/// Retag a freshly materialised `FunctionWithFixedCode` as the public
/// method-descriptor carrier. TypeDef builds its namespace before the owner
/// type exists, so this is deliberately performed during materialisation.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_retag_method_descriptor(obj: PyObjectRef) {
    unsafe {
        (*obj).ob_type = &METHOD_DESCRIPTOR_TYPE as *const PyType;
        (*obj).w_class = get_instantiate(&METHOD_DESCRIPTOR_TYPE);
    }
}

/// Retag a freshly materialised `FunctionWithFixedCode` as the public
/// slot-wrapper carrier — the `add_operators` half of the same namespace sweep
/// [`function_retag_method_descriptor`] serves.
///
/// # Safety
/// `obj` must be a valid, live `FunctionWithFixedCode` carrier.
pub unsafe fn function_retag_slot_wrapper(obj: PyObjectRef) {
    unsafe {
        (*obj).ob_type = &SLOT_WRAPPER_TYPE as *const PyType;
        (*obj).w_class = get_instantiate(&SLOT_WRAPPER_TYPE);
    }
}

/// Allocate an immutable ordinary method descriptor backed by `BuiltinCode`.
pub fn function_new_method_descriptor(code: *const (), name: String) -> PyObjectRef {
    function_new_impl_from_host_name(
        &METHOD_DESCRIPTOR_TYPE,
        code,
        &name,
        PY_NULL,
        std::ptr::null_mut(),
        false,
    )
}

/// function.py — `_check_code_mutable(attr)`:
///
/// ```python
/// def _check_code_mutable(self, attr):
///     if not self.can_change_code:
///         raise oefmt(self.space.w_AttributeError,
///                     "Cannot change %s attribute of builtin functions", attr)
/// ```
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn _check_code_mutable(func: PyObjectRef, attr: &str) -> Result<(), crate::PyError> {
    unsafe {
        if (*(func as *const Function)).can_change_code {
            Ok(())
        } else {
            Err(crate::PyError::attribute_error(format!(
                "Cannot change {} attribute of builtin functions",
                attr
            )))
        }
    }
}

/// function.py — `@jit.elidable_promote()`
/// Only valid when `can_change_code == false`.
#[majit_macros::elidable_promote]
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn _get_immutable_code(func: PyObjectRef) -> PyObjectRef {
    // function.py:25
    debug_assert!(
        !unsafe { (*(func as *const Function)).can_change_code },
        "_get_immutable_code called on function with can_change_code=true"
    );
    unsafe { (*(func as *const Function)).code as PyObjectRef }
}

/// Check if an object is a user-defined function.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_function(obj: PyObjectRef) -> bool {
    unsafe {
        py_type_check(obj, &FUNCTION_TYPE)
            || py_type_check(obj, &BUILTIN_FUNCTION_TYPE)
            || py_type_check(obj, &METHOD_DESCRIPTOR_TYPE)
    }
}

/// Whether `obj` is a CPython-compatible slot-wrapper descriptor.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_slot_wrapper(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &SLOT_WRAPPER_TYPE) }
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_method_descriptor(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &METHOD_DESCRIPTOR_TYPE) }
}

/// PyPy `_Method(w_function, w_instance)` binding, restamped so the binding
/// publishes `public_class` instead of the `Method` typedef and carries
/// `m_module = None`.
///
/// The two `get` arms that restamp differ only in `public_class`, so both go
/// through here.  The tracer's `super` fold reproduces this call with the same
/// argument once it has chosen the class, which keeps the value it records and
/// the value the emitted stores build identical by construction.
pub fn restamped_bound_method_new(
    descr: PyObjectRef,
    obj: PyObjectRef,
    w_class: PyObjectRef,
    public_class: PyObjectRef,
) -> PyObjectRef {
    let method = pyre_object::w_method_new(descr, obj, w_class);
    unsafe {
        pyre_object::function::w_method_set_public_class(method, public_class);
        pyre_object::function::w_method_set_module(method, pyre_object::w_none());
    }
    method
}

/// PyPy `_Method(w_function, w_instance)` binding with CPython 3.14's
/// `builtin_function_or_method` public surface and `m_module = None`.
pub fn builtin_bound_method_new(
    descr: PyObjectRef,
    obj: PyObjectRef,
    w_class: PyObjectRef,
) -> PyObjectRef {
    restamped_bound_method_new(
        descr,
        obj,
        w_class,
        crate::typedef::gettypeobject(&BUILTIN_FUNCTION_TYPE),
    )
}

/// `descrobject.c PyWrapper_New` — bind a slot wrapper to its receiver.
///
/// Same `Method` payload as [`builtin_bound_method_new`]; only the public class
/// differs, so `type(object().__str__)` reports `method-wrapper` while
/// `type([].append)` reports `builtin_function_or_method`.  `PyMethodWrapper_Type`
/// has no `__module__`, but the field is part of the shared payload, so it is
/// filled the same way and simply left unpublished by the typedef.
pub fn method_wrapper_new(
    descr: PyObjectRef,
    obj: PyObjectRef,
    w_class: PyObjectRef,
) -> PyObjectRef {
    restamped_bound_method_new(
        descr,
        obj,
        w_class,
        crate::typedef::gettypeobject(&METHOD_WRAPPER_TYPE),
    )
}

/// Publish a `ClassMethod` carrier built for a `METH_CLASS` entry as
/// [`CLASSMETHOD_DESCRIPTOR_TYPE`].
///
/// The `ob_type` stays `CLASSMETHOD_TYPE`, so `is_classmethod` and every
/// binding path that reads the payload keep working; only the type the
/// namespace publishes changes.
///
/// A namespace swept before the type object exists is retagged again by the
/// closing pass of `init_typeobjects`, so this is a no-op until then.
pub fn classmethod_retag_descriptor(obj: PyObjectRef) {
    let w_class = get_instantiate(&CLASSMETHOD_DESCRIPTOR_TYPE);
    if w_class.is_null() {
        return;
    }
    unsafe {
        pyre_object::gc_hook::try_gc_write_barrier(obj as pyre_object::gc_hook::GCREF);
        (*obj).w_class = w_class;
    }
}

/// Whether `obj` is a `ClassMethod` carrier published as a
/// `classmethod_descriptor` rather than as an ordinary `classmethod`.
pub fn is_classmethod_descriptor(obj: PyObjectRef) -> bool {
    !obj.is_null()
        && unsafe { pyre_object::function::is_classmethod(obj) }
        && std::ptr::eq(
            unsafe { crate::objspace::std::mapdict::instance_getclass(obj) },
            get_instantiate(&CLASSMETHOD_DESCRIPTOR_TYPE),
        )
}

/// Function-layout carriers accepted by the interpreter call machinery.
///
/// Keep this separate from [`is_function`]: wrapper descriptors must not
/// expose Python-function metadata such as `__code__` or `__globals__`.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_function_carrier(obj: PyObjectRef) -> bool {
    unsafe { is_function(obj) || is_slot_wrapper(obj) || is_method_descriptor(obj) }
}

/// Whether this Function carrier wraps an interp-level BuiltinCode rather
/// than Python bytecode.  PyPy uses FunctionWithFixedCode for these objects,
/// but CPython-only function metadata such as PEP 649 `__annotate__` must not
/// leak onto their public surface.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_has_builtin_code(obj: PyObjectRef) -> bool {
    if obj.is_null() {
        return false;
    }
    let code = unsafe { (*(obj as *const Function)).code } as PyObjectRef;
    !code.is_null() && unsafe { crate::gateway::is_builtin_code(code) }
}

/// Stamp a module-level builtin function's `__module__` with its
/// containing module at install time — `MixedModule` registration sets
/// `func.w_module = w(modulename)` for each interp-level definition.
/// Touches `BUILTIN_FUNCTION_TYPE` objects (the `py_module!`
/// `inline_functions` / `functions` / `module_functions` carriers) and any
/// globals-less `FUNCTION_TYPE` object whose module is still unset.
/// App-level functions carry globals and derive `__module__` lazily from
/// `globals['__name__']`, so a function with globals is left alone.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
pub unsafe fn builtin_function_set_module(obj: PyObjectRef, w_module: PyObjectRef) {
    unsafe {
        let stampable = py_type_check(obj, &BUILTIN_FUNCTION_TYPE)
            || (py_type_check(obj, &FUNCTION_TYPE)
                && (*(obj as *const Function)).w_func_globals_obj.is_null());
        if stampable {
            let func = obj as *mut Function;
            if (*func).w_module.is_null() {
                function_write_barrier(obj);
                (*func).w_module = w_module;
            }
        }
    }
}

/// CPython 3.14 `PyCFunctionObject.m_module` member assignment. Unlike
/// PyPy's shared Function getset, builtin `__module__` is a writable direct
/// member and accepts any object; deletion stores `None`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn builtin_function_set_module_attr(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_module = value;
    }
}

/// mixedmodule.py:_load_lazily — "all functions that are directly in a
/// mixed-module are 'builtin', e.g. they get a special type without a
/// `__get__`".  A module dict entry that is a globals-less
/// `FunctionWithFixedCode` is retagged in place to `BuiltinFunction`
/// (`BUILTIN_FUNCTION_TYPE`, whose typedef omits `__get__`) so storing it on a
/// user class and reading it through an instance does not synthesize a bound
/// method (`typedef.py del BuiltinFunction.typedef.rawdict['__get__']`).
///
/// Both PyTypes share the `Function` layout and GC type id
/// (`eval.rs` maps both to `function_tid`), so only `ob_type` (the binding
/// dispatch tag read by `getdescriptor`) and `w_class` (the Python-visible
/// `type()`) are retagged — code, name, and every other field are preserved
/// and object identity is kept, so two dict keys aliasing one function stay
/// identical.  Callers pass module dict values only; builtin-type methods live
/// in type dicts, never reach this, and keep `Function.__get__` to bind as
/// methods.  App-level functions carry globals and are left alone.
///
/// A function carrying instance attributes (`w_func_dict` populated) is also
/// left alone: `BUILTIN_FUNCTION_TYPE` has no instance `__dict__` surface, so
/// retagging would hide those attributes.  `itertools.chain` is a function-
/// shaped constructor whose `from_iterable` alternate constructor is attached
/// as an attribute (`itertools::register_module`), so demoting it would drop
/// `chain.from_iterable` — kept binding here rather than lose the attribute.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
pub unsafe fn demote_module_function_to_builtin(obj: PyObjectRef) {
    unsafe {
        if py_type_check(obj, &FUNCTION_TYPE)
            && (*(obj as *const Function)).w_func_globals_obj.is_null()
            && (*(obj as *const Function)).w_func_dict.is_null()
        {
            (*obj).ob_type = &BUILTIN_FUNCTION_TYPE as *const PyType;
            (*obj).w_class = pyre_object::pyobject::get_instantiate(&BUILTIN_FUNCTION_TYPE);
        }
    }
}

/// GC-managed `BuiltinFunction.__init__` for `MixedModule._load_lazily`.
///
/// `_load_lazily` does not retag the module's function in place. It builds a
/// new `BuiltinFunction(func)` and stores that object in the module dict, so
/// the function is traced from the dict and dies with the module.
/// `BuiltinFunction.__init__` copies `code`, `w_func_globals`, `defs_w`,
/// `closure`, and `name` through `Function.__init__`, then copies `w_doc`,
/// `w_func_dict`, `w_module`, `w_kw_defs`, and `w_text_signature`. pyre also
/// copies `w_name`, the wrapped text kept beside `name`. `w_moduleobj` stays
/// null; the caller binds the module once it exists. `w_qualname` stays null,
/// the representation `function_new_impl` uses when a builtin's qualname is
/// derived from `name` (`_load_lazily` sets `qualname = name`).
///
/// The value is a fresh `Function`: `can_change_code` is false
/// (`BuiltinFunction`) and each `mutate_<name>` is a new
/// null mutate-word pair. A bytewise copy of `func` would share its
/// quasi-immutable watchers. `ob_type`
/// and `w_class` are tagged `BUILTIN_FUNCTION_TYPE` the same way
/// `demote_module_function_to_builtin` tags them. Allocation is the
/// GC-managed arm of `function_new_impl` (`malloc_typed_managed` /
/// `malloc_fixedsize` of `FUNCTION_GC_TYPE_ID` / `FUNCTION_OBJECT_SIZE`,
/// then the forwarded source slots and `function_write_barrier`).
/// `GcAllocOutcome::Failed` already stored MemoryError
/// (`_ll_malloc_fixedsize`); this returns `PY_NULL`.
///
/// # Safety
/// `func` must be a live `Function` carrier (`FUNCTION_TYPE` or
/// `BUILTIN_FUNCTION_TYPE`).
#[majit_macros::dont_look_inside]
pub unsafe fn builtin_function_new_managed(func: PyObjectRef) -> PyObjectRef {
    // `malloc_typed_managed` / `malloc_fixedsize` may collect. Pin the
    // source Function and reload every copied slot after the allocation.
    let _roots = pyre_object::gc_roots::push_roots();
    let func_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(func);
    // Copy slots into locals, then drop the `&Function` before
    // `malloc_typed_managed` so a collection cannot leave a live
    // reference into a moved source.
    let (
        code,
        name,
        w_name,
        closure,
        defs_w,
        w_func_globals_obj,
        w_doc,
        w_func_dict,
        w_module,
        w_kw_defs,
        w_text_signature,
    ) = {
        let src =
            unsafe { &*(pyre_object::gc_roots::shadow_stack_get(func_slot) as *const Function) };
        (
            src.code,
            src.name,
            src.w_name,
            src.closure,
            src.defs_w,
            src.w_func_globals_obj,
            src.w_doc,
            src.w_func_dict,
            src.w_module,
            src.w_kw_defs,
            src.w_text_signature,
        )
    };
    let mut function = function_object_value(
        &BUILTIN_FUNCTION_TYPE,
        code,
        name,
        w_func_globals_obj,
        closure,
        PY_NULL,
        false,
    );
    function.w_name = w_name;
    function.defs_w = defs_w;
    function.w_doc = w_doc;
    function.w_func_dict = w_func_dict;
    function.w_module = w_module;
    function.w_kw_defs = w_kw_defs;
    function.w_text_signature = w_text_signature;

    let obj = pyre_object::lltype::malloc_typed_managed(function) as PyObjectRef;
    if obj.is_null() {
        return pyre_object::PY_NULL;
    }
    unsafe {
        let src = &*(pyre_object::gc_roots::shadow_stack_get(func_slot) as *const Function);
        let dst = obj as *mut Function;
        (*dst).code = src.code;
        (*dst).name = src.name;
        (*dst).w_name = src.w_name;
        (*dst).closure = src.closure;
        (*dst).defs_w = src.defs_w;
        (*dst).w_func_globals_obj = src.w_func_globals_obj;
        (*dst).w_doc = src.w_doc;
        (*dst).w_func_dict = src.w_func_dict;
        (*dst).w_module = src.w_module;
        (*dst).w_kw_defs = src.w_kw_defs;
        (*dst).w_text_signature = src.w_text_signature;
    }
    // Same bulk-write barrier as `function_new_impl`: the restamp publishes
    // every slot before any setter runs.
    function_write_barrier(obj);
    obj
}

/// `mixedmodule.py _load_lazily` after `BuiltinFunction(func)`:
/// `w_module` is the module name, and `name` / `qualname` are the name
/// the module dict stores. `w_moduleobj` stays null until the module
/// object exists (`builtin_function_set_module_obj`).
///
/// Install runs once per name, so the `_builtinversion_` cache is not kept.
/// `Failed` returns `PY_NULL`.
///
/// # Safety
/// `func` must be a live plain `Function`. `w_module` must be the module-name
/// string, kept alive by the caller for the duration of the call.
pub unsafe fn builtin_function_from_function(
    func: PyObjectRef,
    name: &str,
    w_module: PyObjectRef,
) -> PyObjectRef {
    let _roots = pyre_object::gc_roots::push_roots();
    let func_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(func);
    let module_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_module);
    let bltin = builtin_function_new_managed(pyre_object::gc_roots::shadow_stack_get(func_slot));
    if pyre_object::gc_hook::gc_alloc_failed_pending() && bltin.is_null() {
        return pyre_object::PY_NULL;
    }
    if !py_type_check(bltin, &BUILTIN_FUNCTION_TYPE) {
        return pyre_object::gc_roots::shadow_stack_get(func_slot);
    }
    let bltin_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(bltin);
    let w_name = pyre_object::w_str_new_managed(name);
    if w_name.is_null() {
        return pyre_object::PY_NULL;
    }
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_name);
    function_set_func_name(
        pyre_object::gc_roots::shadow_stack_get(bltin_slot),
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    );
    function_set_qualname(
        pyre_object::gc_roots::shadow_stack_get(bltin_slot),
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    );
    builtin_function_set_module_attr(
        pyre_object::gc_roots::shadow_stack_get(bltin_slot),
        pyre_object::gc_roots::shadow_stack_get(module_slot),
    );
    pyre_object::gc_roots::shadow_stack_get(bltin_slot)
}

/// Stamp the `__self__` of a builtin `__new__` carrier — the defining
/// type whose `tp_new` it wraps (`typeobject.c add_tp_new_wrapper`).
/// Only touches functions whose `w_new_self` is still unset, so an
/// inherited `__new__` keeps the ancestor that defined it.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `Function`.
pub unsafe fn function_set_new_self(obj: PyObjectRef, w_type: PyObjectRef) {
    unsafe {
        let func = obj as *mut Function;
        if (*func).w_new_self.is_null() {
            function_write_barrier(obj);
            (*func).w_new_self = w_type;
        }
    }
}

/// `__self__` getter for the builtin-function type.  Returns the
/// stamped `w_new_self` (the defining type) for a builtin `__new__`
/// carrier, else `None` — `typedef.py GetSetProperty(always_none,
/// cls=BuiltinFunction)` returns `None` for an ordinary builtin.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `Function`.
pub unsafe fn function_get_self_or_none(obj: PyObjectRef) -> PyObjectRef {
    let func = unsafe { &*(obj as *const Function) };
    let w_self = if !func.w_moduleobj.is_null() {
        func.w_moduleobj
    } else {
        func.w_new_self
    };
    if w_self.is_null() {
        pyre_object::w_none()
    } else {
        w_self
    }
}

/// `meth_repr` — the receiver decides the wording, not how the carrier is
/// spelled: a null or module `m_self` reports as a plain function, anything
/// else as a method of that receiver.  A `__new__` entry carries its owning
/// type, so it reads `<built-in method __new__ of type object at 0x...>`.
///
/// # Safety
/// `w_self` must be null or a valid object pointer.
pub unsafe fn builtin_function_repr_text(name: &str, w_self: PyObjectRef) -> String {
    // A managed `Function.name` `STR` is nursery-born and moves; copy before
    // `r#type` which can collect.
    let name = name.to_string();
    let bound = !w_self.is_null()
        && !unsafe { pyre_object::is_none(w_self) }
        && !unsafe { pyre_object::is_module(w_self) };
    if !bound {
        return format!("<built-in function {name}>");
    }
    // `r#type` walks the class and can allocate; the bound receiver is the
    // address `getaddrstring` prints, so keep it live until that id is taken.
    let _roots = pyre_object::gc_roots::push_roots();
    let self_slot = pyre_object::gc_roots::shadow_stack_len();
    let w_self = pyre_object::gc_roots::pin_root(w_self);
    let type_name = crate::typedef::r#type(w_self)
        .map(|tp| unsafe { pyre_object::w_type_get_name(tp.as_ptr()) })
        .unwrap_or("object")
        .to_string();
    let w_self = pyre_object::gc_roots::shadow_stack_get(self_slot);
    format!(
        "<built-in method {name} of {type_name} object at {}>",
        crate::display::repr_gc_addr(w_self)
    )
}

/// CPython 3.14 `meth_reduce`: type-bound builtins reconstruct through
/// `getattr(__self__, __name__)`; module-level builtins reduce by qualname.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_builtin_function_reduce(obj: PyObjectRef) -> crate::PyResult {
    let _roots = pyre_object::gc_roots::push_roots();
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(obj);
    let obj = || pyre_object::gc_roots::shadow_stack_get(obj_slot);
    let w_self = unsafe { function_get_self_or_none(obj()) };
    if !w_self.is_null()
        && !unsafe { pyre_object::is_none(w_self) }
        && !unsafe { pyre_object::is_module(w_self) }
    {
        let self_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_self);
        let name_slot = pyre_object::gc_roots::shadow_stack_len();
        let name = unsafe { crate::function_get_name(obj()) }.to_string();
        let w_name = pyre_object::w_str_new_managed(&name);
        if w_name.is_null() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        let _ = pyre_object::gc_roots::pin_root(w_name);
        let args = pyre_object::w_tuple_new(vec![
            pyre_object::gc_roots::shadow_stack_get(self_slot),
            pyre_object::gc_roots::shadow_stack_get(name_slot),
        ]);
        let args_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(args);
        let getattr_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(crate::baseobjspace::builtin_callable("getattr"));
        return Ok(pyre_object::w_tuple_new(vec![
            pyre_object::gc_roots::shadow_stack_get(getattr_slot),
            pyre_object::gc_roots::shadow_stack_get(args_slot),
        ]));
    }
    let w_qualname = pyre_object::w_str_from_wtf8_managed(unsafe { function_get_qualname(obj()) });
    if w_qualname.is_null() {
        return Err(crate::runtime_ops::fetch_memory_error());
    }
    Ok(w_qualname)
}

/// CPython `methodobject.c:meth_reduce` / `descrobject.c` reduction shape for
/// an unbound builtin method or slot descriptor:
/// `(<builtins.getattr>, (__objclass__, __name__))`.
///
/// PyPy represents these descriptors as `FunctionWithFixedCode`; its
/// `w_objclass` field is stamped by `TypeCache.build`, so use that existing
/// owner instead of inventing a descriptor side table.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_fixed_code_reduce(obj: PyObjectRef) -> crate::PyResult {
    let owner = unsafe { fget_func_objclass(obj)? };
    let _roots = pyre_object::gc_roots::push_roots();
    let owner_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(owner);
    let name = unsafe { function_get_name(obj) }.to_string();
    let name = pyre_object::w_str_new_managed(&name);
    if name.is_null() {
        return Err(crate::runtime_ops::fetch_memory_error());
    }
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(name);
    let getattr = crate::baseobjspace::builtin_callable("getattr");
    let getattr_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(getattr);
    let args = pyre_object::w_tuple_new(vec![
        pyre_object::gc_roots::shadow_stack_get(owner_slot),
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    ]);
    let _ = pyre_object::gc_roots::pin_root(args);
    let args_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
    Ok(pyre_object::w_tuple_new(vec![
        pyre_object::gc_roots::shadow_stack_get(getattr_slot),
        pyre_object::gc_roots::shadow_stack_get(args_slot),
    ]))
}

/// Stamp PyPy `BuiltinFunction.w_moduleobj` after the defining module object
/// has been created. The module name is installed first through
/// `builtin_function_set_module`; this second field preserves the distinct
/// `__module__` (string) / `__self__` (module object) identities.
///
/// # Safety
/// `obj` must be a valid PyObjectRef. Non-builtin functions are ignored.
pub unsafe fn builtin_function_set_module_obj(obj: PyObjectRef, w_module: PyObjectRef) {
    unsafe {
        if py_type_check(obj, &BUILTIN_FUNCTION_TYPE) {
            let func = obj as *mut Function;
            function_write_barrier(obj);
            (*func).w_moduleobj = w_module;
        }
    }
}

/// `isinstance(obj, FunctionWithFixedCode)` parity.
///
/// function.py — `class FunctionWithFixedCode(Function):
///     can_change_code = False`.  Pyre encodes the `Function`
/// vs `FunctionWithFixedCode` distinction through the
/// `can_change_code` flag (true for user `def`s built via
/// `function_new_with_closure`, false for gateway-built builtins
/// via `function_new_with_fixed_code`).  `BuiltinFunction` has its
/// own `BUILTIN_FUNCTION_TYPE`, so a strict `FUNCTION_TYPE` check
/// excludes it (function.py makes BuiltinFunction a sibling
/// subclass of Function, not a subclass of FunctionWithFixedCode).
/// `METHOD_DESCRIPTOR_TYPE` is the public retag a type-owned fixed-code
/// function receives in `function_mark_method_descriptor`; it does not
/// change what the object is, so it stays inside this check.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_function_with_fixed_code(obj: PyObjectRef) -> bool {
    unsafe {
        (py_type_check(obj, &FUNCTION_TYPE) || py_type_check(obj, &METHOD_DESCRIPTOR_TYPE))
            && !(*(obj as *const Function)).can_change_code
    }
}

/// function.py — `getcode(self)`: three-way dispatch.
///   - JIT + immutable code → _get_immutable_code (elidable_promote)
///   - JIT + mutable code  → promote(self.code)
///   - interpreter         → self.code
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn getcode(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let func = obj as *const Function;
        if majit_metainterp::jit::we_are_jitted() {
            if !(*func).can_change_code {
                // function.py `Function.getcode`: the immutable-code arm.
                return _get_immutable_code(obj);
            }
            // function.py `Function.getcode`: `jit.promote(self.code)`.
            // Promote the pointer, not its address bits: a GuardValue on
            // the integer is a baked immediate the collector cannot forward.
            return majit_metainterp::jit::promote((*func).code) as PyObjectRef;
        }
        // function.py `Function.getcode`: the untraced `return self.code`.
        (*func).code as PyObjectRef
    }
}

/// Get the Code object pointer from a function object.
///
/// Returns a pointer to the Code-level object (PyCode or BuiltinCode).
///
/// # Safety
/// `obj` must point to a valid `Function`.
/// NOTE: NOT elidable — code field can change (can_change_code).
/// Use _get_immutable_code() for the elidable path.
#[inline]
pub unsafe fn function_get_code(obj: PyObjectRef) -> *const () {
    unsafe { (*(obj as *const Function)).code }
}

/// Extract the raw bytecode CodeObject pointer from a user function.
///
/// Equivalent to accessing `self.getcode().code_ptr` in PyPy terms:
/// `getcode()` returns the Code wrapper (PyCode), and this
/// dereferences through it to the underlying CodeObject.
///
/// # Safety
/// `obj` must point to a valid `Function` whose `code` field is a `PyCode`
/// (i.e., NOT a BuiltinCode). Only call on user-defined functions.
#[inline]
pub unsafe fn get_pycode(obj: PyObjectRef) -> *const crate::CodeObject {
    unsafe {
        let code = getcode(obj);
        debug_assert!(
            !crate::is_builtin_code(code as PyObjectRef),
            "get_pycode called on a builtin function"
        );
        crate::w_code_get_ptr(code as PyObjectRef)
    }
}

/// Get the function name.
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn function_get_name(obj: PyObjectRef) -> &'static str {
    // `W_UnicodeObject._utf8` readers (`w_str_get_wtf8` / `w_str_get_value_opt`)
    // go through `utf8_payload_wtf8` + `as_str_unchecked` so the result is the
    // rstr `STR` itself (`Function.name`), not a byte-list view of it.
    unsafe { as_str_unchecked(utf8_payload_wtf8((*(obj as *const Function)).name)) }
}

/// `function.py fset_func_qualname` parity:
///
/// ```python
/// def fset_func_qualname(self, space, w_name):
///     self._check_code_mutable("__qualname__")
///     try:
///         qualname = space.realutf8_w(w_name)
///     except OperationError as e:
///         if e.match(space, space.w_TypeError):
///             raise oefmt(space.w_TypeError,
///                         "__qualname__ must be set to a string object")
///         raise
///     self.set_qualname(qualname)
/// ```
///
/// `space.realutf8_w` accepts any `isinstance_w(w_name, w_text)` —
/// `str` and its subclasses.  `isinstance_str_w` mirrors that.
///
/// # Safety
/// `obj` must point to a valid `Function`.
pub unsafe fn fset_func_qualname(
    obj: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__qualname__")?; // function.py:477
        if !crate::baseobjspace::isinstance_str_w(value) {
            return Err(crate::PyError::type_error(
                "__qualname__ must be set to a string object",
            ));
        }
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_w_qualname() =>
            (*(obj as *mut Function)).w_qualname = value;
        );
        Ok(())
    }
}

/// Return the function-owned qualified-name object.
///
/// `function.py fget_func_qualname` parity:
///
/// ```python
/// def fget_func_qualname(self, space):
///     return space.newtext(self.qualname)
/// ```
///
/// `self.qualname` is initialised from `qualname or self.name` at
/// `function.py __init__`.  MAKE_FUNCTION
/// (`runtime_ops::make_function_from_code_obj_with_globals_obj`) stamps `w_qualname`
/// from `codeobj.co_qualname` at construction, so subsequent
/// `__code__ = new_code` assignments do NOT alter `__qualname__`
/// (matching `pypy/interpreter/pyopcode.py` + `function.py:54`).  allow-line-citation
/// Pyre keeps the wrapped text object in `w_qualname`, the direct equivalent
/// of that object-owned PyPy field.  Returning it directly preserves the
/// identity installed by `f.__qualname__ = value`, which `update_wrapper`
/// observes.  When the field is still `PY_NULL` (legacy gateway/unit-test
/// callers), materialise the `qualname or self.name` fallback once and cache
/// it on the function instead of manufacturing a fresh string per read.
///
/// # Safety
/// `obj` must point to a valid `Function`.
pub unsafe fn fget_func_qualname(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let func = &*(obj as *const Function);
        let cached = func.w_qualname;
        if !cached.is_null() && pyre_object::is_str(cached) {
            return cached;
        }
        // CPython methodobject.c exposes a type-bound builtin's qualified
        // name as `<self type>.<name>` (`object.__new__`), which is also what
        // pickle.save_global needs in order to reconstruct the carrier via
        // `getattr(object, "__new__")`.  `w_new_self` is the defining type
        // stamped by type finalisation; ordinary/module builtins retain the
        // plain-name fallback.
        let qualname =
            if !func.w_new_self.is_null() && pyre_object::typeobject::is_type(func.w_new_self) {
                format!(
                    "{}.{}",
                    pyre_object::w_type_get_qualname(func.w_new_self),
                    function_get_name(obj)
                )
            } else {
                function_get_name(obj).to_owned()
            };
        let _roots = pyre_object::gc_roots::push_roots();
        let _ = pyre_object::gc_roots::pin_root(obj);
        let obj_slot = pyre_object::gc_roots::shadow_stack_len() - 1;
        let value = pyre_object::w_str_new_managed(&qualname);
        if value.is_null() {
            return value;
        }
        function_set_qualname(pyre_object::gc_roots::shadow_stack_get(obj_slot), value);
        value
    }
}

/// Get the qualified-name text for formatting/error-reporting paths.
///
/// Attribute access itself uses [`fget_func_qualname`] so it returns the
/// function-owned Python object rather than a re-wrapped copy.
/// `function.py` reads the name with `space.realutf8_w`, the
/// surrogate-preserving spelling, and `:283` interpolates it into the repr
/// verbatim; `argument.py` builds its TypeErrors from the same string. So the
/// text a lone surrogate is set into has to come back out of here intact --
/// every consumer either mints a `str` from it or puts it in `e.args[0]`.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_qualname(obj: PyObjectRef) -> Wtf8Buf {
    unsafe { pyre_object::w_str_get_wtf8(fget_func_qualname(obj)).to_wtf8_buf() }
}

/// Return the application-level `__qualname__` object.
///
/// PyPy keeps the qualified name on the `Function` itself rather than in a
/// side table.  CPython 3.14 additionally preserves the exact unicode object:
/// `func_get_qualname` returns `func_qualname`, and `func_set_qualname` stores
/// the supplied object with `Py_NewRef`.  Thus, after `f.__qualname__ = value`,
/// `f.__qualname__ is value` must hold, including for a `str` subclass.
///
/// Legacy construction paths leave `w_qualname` as `PY_NULL`; materialise the
/// `qualname or self.name` fallback once and retain it in the same owner field.
///
/// # Safety
/// `obj` must point to a valid `Function`.
pub unsafe fn function_get_qualname_obj(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        if !(*(obj as *const Function)).w_qualname.is_null() {
            return (*(obj as *const Function)).w_qualname;
        }
        // `w_str_new` is a collection point that can relocate the function, so
        // pin the receiver and reload it before storing through it.  Copy the
        // name first: a managed `STR` is nursery-born and moves.
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let obj = pyre_object::gc_roots::pin_root(obj);
        let name = function_get_name(obj).to_string();
        let w_qualname = pyre_object::w_str_new_managed(&name);
        if w_qualname.is_null() {
            return w_qualname;
        }
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_w_qualname() =>
            (*(obj as *mut Function)).w_qualname = w_qualname;
        );
        w_qualname
    }
}

/// `function.py self.qualname = qualname or self.name` setter —
/// used by MAKE_FUNCTION (`runtime_ops::make_function_from_code_obj_with_globals_obj`)
/// to freeze the qualified name immediately after `function_new`.
/// Bypasses `_check_code_mutable` because this is the construction
/// path; user code goes through `fset_func_qualname` instead.
///
/// # Safety
/// `obj` must point to a valid `Function`; `value` must be a string
/// `PyObjectRef`.
#[inline]
pub unsafe fn function_set_qualname(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_w_qualname() =>
            (*(obj as *mut Function)).w_qualname = value;
        );
    }
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn _eq(_obj: PyObjectRef, other: PyObjectRef) -> bool {
    _obj == other
}

/// PyPy-compatible descriptor accessor for function name.
///
/// CPython 3.14 stores and returns `func_name` directly, so repeated
/// `f.__name__` reads preserve object identity.  Pyre keeps the raw `name`
/// pointer for fast internal `&str` users and mirrors the application-level
/// owner with `w_name`.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fget_func_name(obj: PyObjectRef) -> PyObjectRef {
    unsafe { function_get_name_obj(obj) }
}

/// Return the application-level `__name__` object, materialising a legacy
/// fallback exactly once from the raw name pointer.
///
/// # Safety
/// `obj` must point to a valid `Function`.
pub unsafe fn function_get_name_obj(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        if !(*(obj as *const Function)).w_name.is_null() {
            return (*(obj as *const Function)).w_name;
        }
        // `w_str_new` is a collection point that can relocate the function, so
        // pin the receiver and reload it before storing through it.  Copy the
        // name first: a managed `STR` is nursery-born and moves.
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let obj = pyre_object::gc_roots::pin_root(obj);
        let name = function_get_name(obj).to_string();
        let w_name = pyre_object::w_str_new_managed(&name);
        if w_name.is_null() {
            return w_name;
        }
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        function_set_name_obj(obj, w_name);
        w_name
    }
}

/// Return the canonical W_DictObject stored as `function.w_func_globals`.
///
/// `function.py self.w_func_globals = w_globals` stores the dict
/// object directly; this is a plain field load.  Returns `PY_NULL` for
/// a globals-less carrier (gateway builtins).
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn function_get_globals_obj(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const Function)).w_func_globals_obj }
}

/// CPython 3.14 `PyFunctionObject.func_builtins`, resolved once during
/// construction. Returns `PY_NULL` for globals-less builtin carriers.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_builtins(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const Function)).w_builtins }
}

/// Get the closure list from a function object (`Function.closure?[*]`).
/// Returns null if the function has no closure (`None`).
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn function_get_closure(obj: PyObjectRef) -> *mut FixedObjectArray {
    unsafe { (*(obj as *const Function)).closure }
}

/// Set the closure list on a function object.
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn function_set_closure(obj: PyObjectRef, closure: *mut FixedObjectArray) {
    unsafe {
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_closure() =>
            (*(obj as *mut Function)).closure = closure;
        );
    }
}

/// Get the positional-defaults list (`Function.defs_w?[*]`).
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_defaults(obj: PyObjectRef) -> *mut FixedObjectArray {
    unsafe { (*(obj as *const Function)).defs_w }
}

/// Set the positional-defaults list.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_defaults(obj: PyObjectRef, defaults: *mut FixedObjectArray) {
    unsafe {
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_defs_w() =>
            (*(obj as *mut Function)).defs_w = defaults;
        );
    }
}

/// Get kwdefaults dict.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_kwdefaults(obj: PyObjectRef) -> PyObjectRef {
    unsafe { (*(obj as *const Function)).w_kw_defs }
}

/// Set kwdefaults dict.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_kwdefaults(obj: PyObjectRef, kwdefaults: PyObjectRef) {
    unsafe {
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_w_kw_defs() =>
            (*(obj as *mut Function)).w_kw_defs = kwdefaults;
        );
    }
}

/// `function.py Function.init_kwdefaults_dict` — a definition's keyword-only
/// defaults are rebuilt into the namespace mapping, whose entries carry a
/// version a trace can pin, so filling one reads a normally-constant entry
/// rather than probing an ordinary dict on every call.
///
/// Upstream consumes the `(name, value)` pairs `MAKE_FUNCTION` unpacks and
/// never sees the mapping the bytecode built.  The 3.14 opcode hands that
/// mapping over already built, so the rebuild reads it back out here instead.
///
/// Only a definition converts.  `f.__kwdefaults__ = d` stores `d` itself, as
/// `fset_func_kwdefaults` does, which is why this cannot move into
/// `function_set_kwdefaults` — both paths share that sink.  Rebuilding twice is
/// a no-op: what comes back is no longer an exact `dict` and returns unchanged.
///
/// A mapping holding a key that is not an exact `str` is returned as it
/// arrived; the namespace storage would only switch back to the general one.
///
/// # Safety
/// `w_kw_defs` must be null, `None`, or a live mapping.
pub unsafe fn init_kwdefaults_dict(w_kw_defs: PyObjectRef) -> PyObjectRef {
    unsafe {
        if w_kw_defs.is_null()
            || pyre_object::is_none(w_kw_defs)
            || !pyre_object::is_exact_type(w_kw_defs, &pyre_object::DICT_TYPE)
        {
            return w_kw_defs;
        }
        // `for w_name, w_value in kw_defs_w`. Every store mints a cell, so the
        // pairs are published before the mapping is allocated, and both they
        // and the receiver are re-read from the shadow stack after each store.
        let items = pyre_object::dictmultiobject::w_dict_items(w_kw_defs);
        let n = items.len();
        let mut flat = Vec::with_capacity(n.saturating_mul(2));
        for (key, value) in items {
            if !pyre_object::is_exact_type(key, &pyre_object::STR_TYPE) {
                return w_kw_defs;
            }
            flat.push(key);
            flat.push(value);
        }
        let roots = pyre_object::gc_roots::push_roots();
        let pairs_base = roots.publish(&flat);
        let dict_slot = roots.publish(&[pyre_object::dictmultiobject::w_module_dict_new()]);
        for index in 0..n {
            pyre_object::dictmultiobject::w_dict_store(
                roots.get(dict_slot),
                roots.get(pairs_base + index * 2),
                roots.get(pairs_base + index * 2 + 1),
            );
        }
        roots.get(dict_slot)
    }
}

/// Store the keyword-only defaults a definition installs, rebuilding them
/// through [`init_kwdefaults_dict`] on the way in.  The rebuild allocates, so
/// the function is published across it.
///
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_kwdefaults_from_definition(obj: PyObjectRef, kwdefaults: PyObjectRef) {
    unsafe {
        let roots = pyre_object::gc_roots::push_roots();
        let obj_slot = roots.publish(&[obj]);
        let w_kw_defs = init_kwdefaults_dict(kwdefaults);
        function_set_kwdefaults(roots.get(obj_slot), w_kw_defs);
    }
}

// Function.getdict / fget_func_annotations / fget_func_doc run under PyPy's GIL
// (`pypy/interpreter/function.py`). The stripe covers a mutator that has
// dropped the GIL. `LockFamily::acquire` keys on MiniMark `gc_id`, which
// stays put when a nursery Function moves (`malloc_fixedsize`).
static FUNCTION_ATTR_LOCKS: pyre_object::objlock::LockFamily =
    pyre_object::objlock::LockFamily::new();

/// The guard is the zero word while `gil_ready` is unpublished.
unsafe fn function_attr_lock(obj: PyObjectRef) -> pyre_object::objlock::ObjectLockGuard {
    let ready = pyre_object::gil_ready::gil_ready_word();
    let lock = if ready != 0 {
        unsafe { function_attr_lock_acquire(obj) }
    } else {
        0
    };
    unsafe { pyre_object::objlock::ObjectLockGuard::from_word(lock) }
}

/// # Safety
/// `obj` must be a live Function. The caller must release the returned handle
/// exactly once on the acquiring thread.
#[majit_macros::dont_look_inside]
unsafe fn function_attr_lock_acquire(obj: PyObjectRef) -> usize {
    FUNCTION_ATTR_LOCKS.acquire(obj as usize)
}

pub fn function_attr_locks_after_fork_child() {
    FUNCTION_ATTR_LOCKS.after_fork_child();
}

/// PyPy-compatible `__dict__` storage field alias.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_getdict(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let func = obj as *mut Function;
        if (*func).w_func_dict.is_null() {
            // Allocate before the barrier: `w_dict_new` can collect, and that
            // collection consumes the prebuilt-dirty bit this store needs.
            // Marking first would leave the young dict stored under a clean
            // bit, so the next minor walk skips the slot and the dict goes
            // stale (`walk_raw_function_roots` then drags a dead pointer).
            let _roots = pyre_object::gc_roots::push_roots();
            let obj_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(obj);
            let w_dict = crate::objspace::std::mapdict::make_instance_dict();
            let dict_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(w_dict);
            let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
            let func = pyre_object::gc_roots::shadow_stack_get(obj_slot) as *mut Function;
            if !(*func).w_func_dict.is_null() {
                return (*func).w_func_dict;
            }
            function_write_barrier(pyre_object::gc_roots::shadow_stack_get(obj_slot));
            let func = pyre_object::gc_roots::shadow_stack_get(obj_slot) as *mut Function;
            (*func).w_func_dict = pyre_object::gc_roots::shadow_stack_get(dict_slot);
            return pyre_object::gc_roots::shadow_stack_get(dict_slot);
        }
        (*func).w_func_dict
    }
}

/// `function.py Function.setdict` — replace the function's instance
/// dict, raising `TypeError` when `value` is not a dict.  Routes through
/// `setdict` (the wholesale dict replacement), not `setattr_str(obj,
/// "__dict__", ..)` which would store a literal `"__dict__"` dict entry.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_setdict(obj: PyObjectRef, value: PyObjectRef) -> Result<(), crate::PyError> {
    crate::baseobjspace::require_dict_for_setdict(value)?;
    unsafe {
        // Contended stripe wait may collect: the stored value is rooted across it and reloaded.
        let _roots = pyre_object::gc_roots::push_roots();
        let pair = pyre_object::gc_roots::pin_roots(&[obj, value]);
        let obj_slot = pair;
        let value_slot = pair + 1;
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        let value = pyre_object::gc_roots::shadow_stack_get(value_slot);
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_func_dict = value;
    }
    Ok(())
}

/// CPython 3.14 `function.__annotate__` getter.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_annotate(obj: PyObjectRef) -> PyObjectRef {
    let value = unsafe { (*(obj as *const Function)).w_annotate };
    if value.is_null() {
        pyre_object::w_none()
    } else {
        value
    }
}

/// CPython 3.14 `function.__annotate__` setter.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_annotate(
    obj: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), crate::PyError> {
    if value.is_null() {
        return Err(crate::PyError::type_error("__annotate__ cannot be deleted"));
    }
    if !pyre_object::is_none(value) && !crate::baseobjspace::callable_w(value) {
        return Err(crate::PyError::type_error(
            "__annotate__ must be callable or None",
        ));
    }
    unsafe {
        function_set_annotate_unchecked(obj, value);
    }
    Ok(())
}

/// MAKE_FUNCTION helper for the compiler-provided PEP 649 callable.  The
/// callable is already validated by bytecode construction, but the GC write
/// barrier is still required: a Function that spilled out of the nursery
/// (or a prebuilt one) is old, and the annotate function may be young.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_annotate_unchecked(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        let _roots = pyre_object::gc_roots::push_roots();
        let pair = pyre_object::gc_roots::pin_roots(&[obj, value]);
        let obj_slot = pair;
        let value_slot = pair + 1;
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        let value = pyre_object::gc_roots::shadow_stack_get(value_slot);
        function_write_barrier(obj);
        let func = obj as *mut Function;
        (*func).w_annotate = value;
        if !pyre_object::is_none(value) {
            (*func).w_ann = PY_NULL;
        }
    }
}

/// CPython 3.14 `function.__type_params__` getter.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_typeparams(obj: PyObjectRef) -> PyObjectRef {
    let value = unsafe { (*(obj as *const Function)).w_typeparams };
    if value.is_null() {
        pyre_object::w_tuple_new(vec![])
    } else {
        value
    }
}

/// CPython 3.14 `function.__type_params__` setter and
/// `_Py_set_function_type_params` opcode helper.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_typeparams(
    obj: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), crate::PyError> {
    if value.is_null() || !pyre_object::is_tuple(value) {
        return Err(crate::PyError::type_error(
            "__type_params__ must be set to a tuple",
        ));
    }
    unsafe {
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_typeparams = value;
    }
    Ok(())
}

/// PyPy-compatible `getdict()` descriptor helper.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn getdict(obj: PyObjectRef) -> PyObjectRef {
    unsafe { function_getdict(obj) }
}

/// PyPy-compatible `setdict()` helper.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn setdict(obj: PyObjectRef, value: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe { function_setdict(obj, value) }
}

/// `function.py fget_func_doc` parity:
///
/// ```python
/// def fget_func_doc(self, space):
///     if self.w_doc is None:
///         self.w_doc = self.code.getdocstring(space)
///     return self.w_doc
/// ```
///
/// `(*func).w_doc == PY_NULL` mirrors PyPy's `self.w_doc is None`
/// (the unset / not-yet-cached state).  First reader resolves
/// `code.getdocstring(space)` and stamps the result back so subsequent
/// `f.__doc__ is f.__doc__` holds; `function_del_doc` writes
/// `w_none()` to make the deleted state sticky against the lazy
/// fallback (`function.py fdel_func_doc`).
///
/// `code.getdocstring(space)` has two shapes in pyre:
///   - `BuiltinCode`: stores `docstring` directly (`gateway.rs`'s
///     `BuiltinCode.docstring`).
///   - `PyCode`: docstring is the first const when `code.flags`
///     has `HAS_DOCSTRING` set, mirroring `pycode.py
///     PyCode.getdocstring`.
pub fn function_get_doc(mut obj: PyObjectRef) -> PyObjectRef {
    if obj.is_null() {
        return pyre_object::w_none();
    }
    let func = obj as *mut Function;
    let cached = unsafe { (*func).w_doc };
    if !cached.is_null() {
        return cached;
    }
    // Lazy fallback: `code.getdocstring(space)` (function.py).
    let resolved = pyre_object::with_roots!(obj => code_getdocstring(obj));
    let _roots = pyre_object::gc_roots::push_roots();
    let base = pyre_object::gc_roots::pin_roots(&[obj, resolved]);
    let _guard = unsafe { function_attr_lock(pyre_object::gc_roots::shadow_stack_get(base)) };
    let obj = pyre_object::gc_roots::shadow_stack_get(base);
    let cached = unsafe { (*(obj as *mut Function)).w_doc };
    if !cached.is_null() {
        return cached;
    }
    let resolved = pyre_object::gc_roots::shadow_stack_get(base + 1);
    unsafe {
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_doc = resolved;
    }
    resolved
}

/// `pycode.py PyCode.getdocstring(space)` parity for the two code
/// shapes pyre carries — extracted out of `function_get_doc` so
/// `fset_func_code`'s pre-assignment cache step
/// (`function.py self.fget_func_doc(space)`) can reach the same
/// path without going through the cache write.
fn code_getdocstring(obj: PyObjectRef) -> PyObjectRef {
    let code = unsafe { function_get_code(obj) } as PyObjectRef;
    if code.is_null() {
        return pyre_object::w_none();
    }
    if unsafe { crate::gateway::is_builtin_code(code) } {
        return unsafe { crate::gateway::builtin_code_get_docstring(code) };
    }
    if unsafe { crate::pycode::is_code(code) } {
        let raw = unsafe { crate::pycode::w_code_get_ptr(code) };
        if !raw.is_null() {
            let code_ref = unsafe { &*raw };
            if code_ref.flags.contains(crate::CodeFlags::HAS_DOCSTRING)
                && !code_ref.constants.is_empty()
            {
                let first = unsafe { crate::pycode::w_code_const(code, 0) };
                if !first.is_null() && unsafe { pyre_object::is_str(first) } {
                    return first;
                }
            }
        }
    }
    pyre_object::w_none()
}

/// `function.py fset_func_doc` parity:
///
/// ```python
/// def fset_func_doc(self, space, w_doc):
///     self._check_code_mutable("__doc__")
///     self.w_doc = w_doc
/// ```
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_doc(obj: PyObjectRef, value: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__doc__")?; // function.py:452
        if obj.is_null() {
            return Ok(());
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let pair = pyre_object::gc_roots::pin_roots(&[obj, value]);
        let obj_slot = pair;
        let value_slot = pair + 1;
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        let value = pyre_object::gc_roots::shadow_stack_get(value_slot);
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_doc = value;
        Ok(())
    }
}

/// `function.py fdel_func_doc` parity:
///
/// ```python
/// def fdel_func_doc(self, space):
///     self._check_code_mutable("__doc__")
///     self.w_doc = space.w_None
/// ```
///
/// Stamps `w_none()` so the next `function_get_doc` short-circuits
/// the lazy `code.getdocstring(space)` fallback — `w_doc` is no
/// longer null, so the cache hit returns `w_none()` directly.
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_del_doc(obj: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__doc__")?; // function.py:456
        if obj.is_null() {
            return Ok(());
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(obj);
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_doc = pyre_object::w_none();
        Ok(())
    }
}

/// `function.py fget_func_annotations` parity — returns the
/// stored annotations dict, lazily allocating an empty dict on the
/// first read when none was set.  PyPy mutates `self.w_ann = space
/// .newdict()` in place so subsequent reads return the same dict
/// (`f.__annotations__ is f.__annotations__`); pyre stamps the slot
/// the same way through `function_set_annotations`.
///
/// PEP 649 lazy annotations (no PyPy counterpart — upstream targets
/// 3.11): when `w_ann` is unset but a `w_annotate` callable was
/// stamped at MAKE_FUNCTION time, evaluate it with `format=1` and
/// stamp the resulting dict, mirroring CPython 3.14
/// `func_get_annotations`.
///
/// Errors raised by the annotation thunk propagate without caching.  This is
/// required by annotationlib's FORWARDREF path, which retries a VALUE
/// `NameError` in a Stringifier globals environment.
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn function_get_annotations(obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    unsafe {
        if obj.is_null() {
            return Ok(pyre_object::w_dict_new());
        }
        let func = obj as *mut Function;
        let cached = (*func).w_ann;
        if !cached.is_null() {
            return Ok(cached);
        }
        let annotate_fn = (*func).w_annotate;
        if !annotate_fn.is_null() && !pyre_object::is_none(annotate_fn) {
            let _roots = pyre_object::gc_roots::push_roots();
            let obj_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(obj);
            let annotate_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(annotate_fn);
            let idx_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(pyre_object::w_int_new(1));
            let dict = crate::call::call_function_impl_result(
                pyre_object::gc_roots::shadow_stack_get(annotate_slot),
                &[pyre_object::gc_roots::shadow_stack_get(idx_slot)],
            )?;
            if !pyre_object::is_dict(dict) {
                return Err(crate::PyError::type_error(crate::display::wtf8_format!(
                    "__annotate__() must return a dict, not ",
                    unsafe { crate::display::type_fully_qualified_name_of(dict) },
                )));
            }
            let dict_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(dict);
            let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
            let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
            let dict = pyre_object::gc_roots::shadow_stack_get(dict_slot);
            let func = obj as *mut Function;
            // The callback's validated result is stored and returned unconditionally, even if the callback itself rebound `__annotations__`.
            function_write_barrier(obj);
            (*func).w_ann = dict;
            return Ok(dict);
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(obj);
        let fresh = pyre_object::w_dict_new();
        let dict_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(fresh);
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        let func = obj as *mut Function;
        if !(*func).w_ann.is_null() {
            return Ok((*func).w_ann);
        }
        function_write_barrier(obj);
        (*func).w_ann = pyre_object::gc_roots::shadow_stack_get(dict_slot);
        Ok(pyre_object::gc_roots::shadow_stack_get(dict_slot))
    }
}

/// MAKE_FUNCTION ANNOTATIONS opcode helper — stamps the
/// compile-time annotations dict directly into `Function.w_ann`
/// without running `function.py fset_func_annotations`'s
/// type validation.  The compiler always emits a real dict here, so
/// the `isinstance(w_new, dict)` check would never fail; bypassing
/// it keeps the opcode hot path free of error-handling overhead.
///
/// User-level `f.__annotations__ = X` writes go through
/// `fset_func_annotations` (typedef getset descriptor) instead.
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn function_set_annotations(obj: PyObjectRef, w_ann: PyObjectRef) {
    unsafe {
        if obj.is_null() {
            return;
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let pair = pyre_object::gc_roots::pin_roots(&[obj, w_ann]);
        let obj_slot = pair;
        let value_slot = pair + 1;
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        let w_ann = pyre_object::gc_roots::shadow_stack_get(value_slot);
        function_write_barrier(obj);
        let func = obj as *mut Function;
        (*func).w_ann = w_ann;
        (*func).w_annotate = PY_NULL;
    }
}

/// `function.py fset_func_annotations` parity:
///
/// ```python
/// def fset_func_annotations(self, space, w_new):
///     self._check_code_mutable("__annotations__")
///     if space.is_w(w_new, space.w_None):
///         w_new = None
///     elif not space.isinstance_w(w_new, space.w_dict):
///         raise oefmt(space.w_TypeError, "__annotations__ must be a dict")
///     self.w_ann = w_new
/// ```
///
/// # Safety
/// `obj` must point to a valid `Function`.
pub unsafe fn fset_func_annotations(
    obj: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__annotations__")?; // function.py:554
        if obj.is_null() {
            return Ok(());
        }
        // function.py:555-558 — None clears the slot, anything else
        // must be a dict.
        let stored = if value.is_null() || pyre_object::is_none(value) {
            PY_NULL
        } else if pyre_object::is_dict(value) {
            value
        } else {
            return Err(crate::PyError::type_error("__annotations__ must be a dict"));
        };
        let _roots = pyre_object::gc_roots::push_roots();
        let pair = pyre_object::gc_roots::pin_roots(&[obj, stored]);
        let obj_slot = pair;
        let stored_slot = pair + 1;
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        let stored = pyre_object::gc_roots::shadow_stack_get(stored_slot);
        function_write_barrier(obj);
        let func = obj as *mut Function;
        (*func).w_ann = stored;
        // CPython 3.14 function___annotations___set_impl clears the lazy
        // annotation callable whenever eager annotations are assigned.
        (*func).w_annotate = PY_NULL;
        Ok(())
    }
}

/// `function.py fdel_func_annotations` parity:
///
/// ```python
/// def fdel_func_annotations(self, space):
///     self._check_code_mutable("__annotations__")
///     self.w_ann = None
/// ```
///
/// # Safety
/// `obj` must point to a valid `Function`.
pub unsafe fn fdel_func_annotations(obj: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__annotations__")?; // function.py:562
        if obj.is_null() {
            return Ok(());
        }
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(obj);
        let _guard = function_attr_lock(pyre_object::gc_roots::shadow_stack_get(obj_slot));
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        function_write_barrier(obj);
        let func = obj as *mut Function;
        (*func).w_ann = PY_NULL;
        (*func).w_annotate = PY_NULL;
        Ok(())
    }
}

/// `Function.fget_func_defaults`: empty list or a `None` slot hides
/// interp-level defaults; otherwise `space.newtuple(values_w)`.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fget_func_defaults(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let values_w = function_get_defaults(obj);
        if function_list_len(values_w) == 0 || function_list_contains_null(values_w) {
            pyre_object::w_none()
        } else {
            function_list_as_tuple(values_w)
        }
    }
}

/// `Function.fset_func_defaults`:
///
/// ```python
/// def fset_func_defaults(self, space, w_defaults):
///     self._check_code_mutable("__defaults__")
///     if space.is_w(w_defaults, space.w_None):
///         self.defs_w = []
///         return
///     if not space.isinstance_w(w_defaults, space.w_tuple):
///         raise oefmt(space.w_TypeError,
///                     "__defaults__ must be set to a tuple object or None")
///     self.defs_w = space.fixedview(w_defaults)
/// ```
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fset_func_defaults(
    obj: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__defaults__")?;
        if value.is_null() || pyre_object::is_none(value) {
            function_set_defaults(obj, empty_defs_w());
            return Ok(());
        }
        if !pyre_object::is_tuple(value) {
            return Err(crate::PyError::type_error(
                "__defaults__ must be set to a tuple object or None",
            ));
        }
        // The defaults list is a collecting allocation; the function is read
        // back from its root before the store.
        let roots = pyre_object::gc_roots::push_roots();
        let obj_slot = roots.pin_roots(&[obj]);
        let defs_w = function_fixedview(value);
        if defs_w.is_null() && pyre_object::gc_hook::gc_alloc_failed_pending() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        function_set_defaults(roots.get(obj_slot), defs_w);
        Ok(())
    }
}

/// `Function.fdel_func_defaults`:
///
/// ```python
/// def fdel_func_defaults(self, space):
///     self._check_code_mutable("__defaults__")
///     self.defs_w = []
/// ```
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fdel_func_defaults(obj: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__defaults__")?;
        function_set_defaults(obj, empty_defs_w());
        Ok(())
    }
}

/// PyPy `fget_func_kwdefaults` accessor.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fget_func_kwdefaults(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let value = function_get_kwdefaults(obj);
        if value.is_null() {
            pyre_object::w_none()
        } else {
            value
        }
    }
}

/// `function.py fset_func_kwdefaults` parity:
///
/// ```python
/// def fset_func_kwdefaults(self, space, w_new):
///     if space.is_w(w_new, space.w_None):
///         self.w_kw_defs = None
///     else:
///         if not space.isinstance_w(w_new, space.w_dict):
///             raise oefmt(space.w_TypeError, "__kwdefaults__ must be a dict")
///         self.w_kw_defs = w_new
/// ```
///
/// PyPy intentionally omits `_check_code_mutable` here — `__kwdefaults__`
/// is settable on builtins too.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fset_func_kwdefaults(
    obj: PyObjectRef,
    value: PyObjectRef,
) -> Result<(), crate::PyError> {
    unsafe {
        if value.is_null() || pyre_object::is_none(value) {
            function_set_kwdefaults(obj, pyre_object::PY_NULL);
            return Ok(());
        }
        // `isinstance_dict_w` walks `__bases__`. Pin both words and read
        // them back after the call.
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::pin_roots(&[obj, value]);
        if !crate::baseobjspace::isinstance_dict_w(pyre_object::gc_roots::shadow_stack_get(
            base + 1,
        )) {
            return Err(crate::PyError::type_error("__kwdefaults__ must be a dict"));
        }
        function_set_kwdefaults(
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1),
        );
        Ok(())
    }
}

/// `function.py fdel_func_kwdefaults` parity:
///
/// ```python
/// def fdel_func_kwdefaults(self, space):
///     self.w_kw_defs = None
/// ```
///
/// PyPy intentionally omits `_check_code_mutable` here — symmetric
/// with `fset_func_kwdefaults` at function.py.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fdel_func_kwdefaults(obj: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        function_set_kwdefaults(obj, pyre_object::PY_NULL);
        Ok(())
    }
}

/// function.py — `fget_func_code(self, space): return self.getcode()`
/// Uses getcode() for JIT elidable_promote / promote path.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_func_code(obj: PyObjectRef) -> PyObjectRef {
    unsafe { getcode(obj) }
}

/// PyPy-compatible `__code__` setter.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_func_code(obj: PyObjectRef, code: *const ()) {
    unsafe {
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_code() =>
            (*(obj as *mut Function)).code = code;
        );
    }
}

/// PyPy-compatible `__name__` getter alias.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_func_name(obj: PyObjectRef) -> &'static str {
    unsafe { function_get_name(obj) }
}

/// UTF-8 mirror of a lone-surrogate name (`function.py self.name`).
///
/// `W_UnicodeObject.text_w` returns `self._utf8` including surrogates.
/// `function_get_name` hands the stored STR out as `&str`, so a name that
/// carries a lone surrogate — `surrogateescape` for a byte an OS name failed
/// to decode — is rewritten with U+FFFD. The `w_name` slot keeps the object
/// the caller supplied. `codepoint_at_pos` / `next_codepoint_pos` walk the
/// existing `_utf8`; non-surrogate runs are `&str` views of that payload
/// (`from_utf8_unchecked` / `utf8_payload_bytes`). The UTF-8 setter path
/// never reaches here.
pub unsafe fn name_utf8_mirror(w_name: PyObjectRef) -> String {
    let storage = unsafe { w_str_storage(w_name) };
    let wtf8 = unsafe { utf8_payload_wtf8(storage) };
    let bytes = unsafe { utf8_payload_bytes(storage) };
    let mut out = String::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let next = pyre_object::rutf8::next_codepoint_pos(wtf8, pos);
        let cp = pyre_object::rutf8::codepoint_at_pos(wtf8, pos);
        if cp >= 0xD800 && cp <= 0xDFFF {
            out.push_str("\u{FFFD}");
        } else {
            out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes[pos..next]) });
        }
        pos = next;
    }
    out
}

/// PyPy-compatible `__name__` setter.
///
/// `function.py fset_func_name` stores `space.text_w(w_name)` — an rstr `STR`.
/// `W_UnicodeObject.text_w` returns `self._utf8` directly, so a valid-UTF-8
/// wrapper shares that payload (`w_str_storage`). A lone surrogate
/// has no UTF-8 form and allocates the lossy mirror instead. The old payload
/// is not freed here: a GC `STR` is reclaimed on sweep once unreachable, and
/// an immortal leaf was never collector-freed.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_set_func_name(obj: PyObjectRef, name: PyObjectRef) {
    unsafe {
        if !crate::baseobjspace::isinstance_str_w(name) {
            return;
        }
        // Root `obj` and `name` across any collecting call
        // (`alloc_utf8_payload` / `FrameworkGCTransformer.gct_fv_gc_malloc`,
        // `QuasiImmutField.invalidate`). `quasi_immut_store!` runs
        // before the barrier. `transform_generic_set` puts the barrier at the
        // pointer store, with no collecting call between barrier and stores.
        let _roots = pyre_object::gc_roots::push_roots();
        let obj_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(obj);
        let name_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(name);
        let payload_slot = if w_str_is_utf8(name) {
            usize::MAX
        } else {
            let raw_name = name_utf8_mirror(name);
            let managed =
                pyre_object::gc_hook::try_gc_owns_object(obj as pyre_object::gc_hook::GCREF);
            let payload = alloc_utf8_payload(raw_name.as_bytes(), managed);
            if payload.is_null() {
                return;
            }
            let slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(payload as PyObjectRef);
            slot
        };
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_name() =>
            let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
            let name = pyre_object::gc_roots::shadow_stack_get(name_slot);
            let payload = if payload_slot == usize::MAX {
                w_str_storage(name)
            } else {
                pyre_object::gc_roots::shadow_stack_get(payload_slot) as *mut UnicodeValueStorage
            };
            function_write_barrier(obj);
            (*(obj as *mut Function)).w_name = name;
            (*(obj as *mut Function)).name = payload;
        );
    }
}

/// Construction-time `__name__` stamp from the code object's shared wrapped
/// `co_name`. The raw `name` `STR` is set separately from that object.
///
/// # Safety
/// `obj` must point to a valid `Function`; `value` must be a string object.
#[inline]
pub unsafe fn function_set_name_obj(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_name = value;
    }
}

/// `function.py fget_func_objclass` parity:
///
/// ```python
/// def fget_func_objclass(self, space):
///     if self.w_objclass is None:
///         raise oefmt(space.w_AttributeError, "__objclass__")
///     return self.w_objclass
/// ```
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn fget_func_objclass(obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    unsafe {
        let value = (*(obj as *const Function)).w_objclass;
        if value.is_null() {
            return Err(crate::PyError::attribute_error("__objclass__"));
        }
        Ok(value)
    }
}

/// `function.py set_objclass(w_type)` parity — direct field
/// write used by descriptor-bind helpers.
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn function_set_objclass(obj: PyObjectRef, w_type: PyObjectRef) {
    unsafe {
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_w_objclass() =>
            (*(obj as *mut Function)).w_objclass = w_type;
        );
    }
}

/// `function.py fget_func_text_signature` parity:
///
/// ```python
/// def fget_func_text_signature(self, space):
///     if self.w_text_signature is None:
///         raise oefmt(space.w_AttributeError, "__text_signature__")
///     return self.w_text_signature
/// ```
///
/// PyPy distinguishes the RPython-level `None` (unset, raises
/// `AttributeError`) from `space.w_None` (explicitly stored). Pyre
/// uses `PY_NULL` for the former; `space.w_None` survives as a
/// real PyObjectRef.
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn fget_func_text_signature(obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    unsafe {
        let value = (*(obj as *const Function)).w_text_signature;
        if value.is_null() {
            return Err(crate::PyError::attribute_error("__text_signature__"));
        }
        Ok(value)
    }
}

/// `function.py fset_func_text_signature` parity:
///
/// ```python
/// def fset_func_text_signature(self, space, w_value):
///     self.w_text_signature = w_value
/// ```
///
/// Direct field write — even `space.w_None` is preserved as a real
/// value (only the RPython-level `None`, i.e. `PY_NULL`, is treated
/// as "unset" by `fget_func_text_signature`).
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn fset_func_text_signature(obj: PyObjectRef, value: PyObjectRef) {
    unsafe {
        function_write_barrier(obj);
        pyre_object::quasi_immut_store!((*(obj as *const Function)).mutate_w_text_signature() =>
            (*(obj as *mut Function)).w_text_signature = value;
        );
    }
}

/// `function.py fset_func_name` parity:
///
/// ```python
/// def fset_func_name(self, space, w_name):
///     self._check_code_mutable("__name__")
///     if space.isinstance_w(w_name, space.w_text):
///         self.name = space.text_w(w_name)
///     else:
///         raise oefmt(space.w_TypeError,
///                     "__name__ must be set to a string object")
/// ```
///
/// `isinstance_str_w` mirrors `space.isinstance_w(w_name, space.w_text)`
/// — accepts `str` and any `str` subclass.
///
/// # Safety
/// `obj` must point to a valid `Function`.
#[inline]
pub unsafe fn fset_func_name(obj: PyObjectRef, name: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__name__")?; // function.py:463
        if !crate::baseobjspace::isinstance_str_w(name) {
            return Err(crate::PyError::type_error(
                "__name__ must be set to a string object",
            ));
        }
        function_set_func_name(obj, name);
        if pyre_object::gc_hook::gc_alloc_failed_pending() {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        Ok(())
    }
}

// _check_code_mutable is defined above (function.py parity).

/// `function.py fset_func_code` parity:
///
/// ```python
/// def fset_func_code(self, space, w_code):
///     from pypy.interpreter.pycode import PyCode
///     if not self.can_change_code:
///         raise oefmt(space.w_AttributeError,
///                     "Cannot change code attribute of builtin functions")
///     code = space.interp_w(Code, w_code)
///     closure_len = 0
///     if self.closure:
///         closure_len = len(self.closure)
///     if isinstance(code, PyCode) and closure_len != len(code.co_freevars):
///         raise oefmt(space.w_ValueError,
///                     "%N() requires a code object with %d free vars, not "
///                     "%d", self, closure_len, len(code.co_freevars))
///     self.code = code
/// ```
///
/// `w_code` is the user-provided value as a `PyObjectRef`; this
/// helper enforces the `is_code(...)` (interp_w PyCode) check and
/// the closure / freevar arity invariant before reaching for the
/// inner code pointer.  Without these checks the previous setter
/// would happily reinterpret arbitrary objects as `*const CodeObject`
/// and corrupt the function's internal pointer (worse than main's
/// pre-fix shadowing-via-instance-dict regression).
///
/// # Safety
/// `obj` must point to a valid `Function`.
pub unsafe fn fset_func_code(obj: PyObjectRef, w_code: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        // function.py:527-529 — `can_change_code = False` on
        // BuiltinFunction / FunctionWithFixedCode.  pyre exposes
        // this via `_check_code_mutable` which raises the same
        // AttributeError.
        _check_code_mutable(obj, "__code__")?;
        // function.py:530 — `space.interp_w(Code, w_code)` raises
        // TypeError when `w_code` is not a `PyCode` instance.
        if w_code.is_null() || !crate::pycode::is_code(w_code) {
            return Err(crate::PyError::type_error(
                "__code__ must be set to a code object",
            ));
        }
        // function.py:531-537 — closure-vs-freevars arity check.
        // PyPy raises ValueError if the function has N closure cells
        // and the new code object declares M co_freevars with N != M;
        // mismatch leaves dangling cells / unbound freevars at runtime.
        let closure = function_get_closure(obj);
        let closure_len = function_list_len(closure);
        let raw_code = crate::pycode::w_code_get_ptr(w_code);
        let freevars_len = if raw_code.is_null() {
            0
        } else {
            (&(*raw_code).freevars).len()
        };
        if closure_len != freevars_len {
            let name = function_get_name(obj);
            return Err(crate::PyError::value_error(format!(
                "{name}() requires a code object with {closure_len} free vars, not {freevars_len}"
            )));
        }
        // CPython 3.14 `func_set_code`: changing between a plain function,
        // generator, coroutine, and async generator remains permitted for
        // compatibility, but warns because the callable's result protocol
        // changes underneath existing references.
        let kind_mask = crate::astcompiler::consts::CO_GENERATOR
            | crate::astcompiler::consts::CO_COROUTINE
            | crate::astcompiler::consts::CO_ASYNC_GENERATOR;
        let old_flags = (*(getcode(obj) as *const crate::pycode::PyCode)).co_flags;
        let new_flags = (*(w_code as *const crate::pycode::PyCode)).co_flags;
        // `warn_deprecation` runs the app-level warnings machinery and
        // `function_get_doc` realizes the docstring; both allocate, so publish
        // the two operands and read them back from their root slots rather
        // than storing through a pre-move address.
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::pin_roots(&[obj, w_code]);
        if old_flags & kind_mask != new_flags & kind_mask {
            crate::warn::warn_deprecation(
                "Assigning a code object of non-matching type is deprecated (e.g., from a generator to a plain function)",
            )?;
        }
        // function.py self.fget_func_doc(space) — see test_issue1293.
        // Resolves the OLD code's docstring into `w_doc` *before* the
        // pointer flip so the cached value reflects the function's
        // original docstring, not the new code's first const.
        let _ = function_get_doc(pyre_object::gc_roots::shadow_stack_get(base));
        function_set_func_code(
            pyre_object::gc_roots::shadow_stack_get(base),
            pyre_object::gc_roots::shadow_stack_get(base + 1) as *const (),
        );
        Ok(())
    }
}

/// PyPy-compatible `__closure__` getter alias.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn function_get_func_closure(obj: PyObjectRef) -> *mut FixedObjectArray {
    unsafe { function_get_closure(obj) }
}

/// `Function.fget_func_closure`: `space.newtuple([cell for cell in self.closure])`
/// or `None`.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fget_func_closure(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let value = function_get_func_closure(obj);
        if value.is_null() {
            pyre_object::w_none()
        } else {
            function_list_as_tuple(value)
        }
    }
}

/// Store a `closure?[*]` list. Applevel `__closure__` is read-only; this is
/// the MAKE_FUNCTION / constructor sink.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fset_func_closure(obj: PyObjectRef, closure: *mut FixedObjectArray) {
    unsafe {
        function_set_closure(obj, closure);
    }
}

/// `function.py fget___module__`:
///
/// ```python
/// def fget___module__(self, space):
///     if self.w_module is None:
///         if self.w_func_globals is not None and not space.is_w(
///                 self.w_func_globals, space.w_None):
///             self.w_module = space.call_method(
///                 self.w_func_globals, "get", space.newtext("__name__"))
///         else:
///             self.w_module = space.w_None
///     return self.w_module
/// ```
///
/// Caches on first read: if w_module is PY_NULL (RPython-level None,
/// unset), computes from globals["__name__"] and stores into
/// self.w_module.  PY_NULL = RPython `None`, w_none() = space.w_None.
/// After fdel___module__ writes w_none(), subsequent reads return
/// None without re-computing from globals.
///
/// Routes through `w_func_globals_obj` (the canonical PyObjectRef the
/// user sees via `__globals__`) and dispatches `dict.get` so dict
/// subclasses that override `get` are observed.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fget___module__(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let func = obj as *mut Function;
        // function.py:504: if self.w_module is None
        if (*func).w_module.is_null() {
            // function.py:505-506: space.call_method(self.w_func_globals,
            // "get", space.newtext("__name__"))
            let _roots = pyre_object::gc_roots::push_roots();
            let obj_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(obj);
            let name_key = pyre_object::unicodeobject::intern_str_value("__name__");
            let func = pyre_object::gc_roots::shadow_stack_get(obj_slot) as *mut Function;
            let w_globals = (*func).w_func_globals_obj;
            if !w_globals.is_null() && !pyre_object::is_none(w_globals) {
                // Dispatch through `dict.get` so dict subclasses that
                // override `get` are observed.  When the lookup yields
                // PY_NULL we fall back to `space.w_None` per the
                // upstream attribute-not-found branch.
                //
                // `call_method` is a collection point.  Pin the function, the
                // globals dict, the interned key, and the returned name, then
                // reload each after the call — a raw `w_globals` across that
                // call is the dict's pre-move address, and storing the
                // unrooted result writes an interior word into `w_module`
                // that the next minor copies as a root.
                let pair = pyre_object::gc_roots::pin_roots(&[w_globals, name_key]);
                let result = crate::baseobjspace::call_method(
                    pyre_object::gc_roots::shadow_stack_get(pair),
                    "get",
                    &[pyre_object::gc_roots::shadow_stack_get(pair + 1)],
                );
                let stored = if result.is_null() {
                    pyre_object::w_none()
                } else {
                    result
                };
                let stored_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = pyre_object::gc_roots::pin_root(stored);
                let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
                function_write_barrier(obj);
                let func = obj as *mut Function;
                (*func).w_module = pyre_object::gc_roots::shadow_stack_get(stored_slot);
                return (*func).w_module;
            }
            // function.py `fget___module__`: self.w_module = space.w_None
            function_write_barrier(pyre_object::gc_roots::shadow_stack_get(obj_slot));
            let func = pyre_object::gc_roots::shadow_stack_get(obj_slot) as *mut Function;
            (*func).w_module = pyre_object::w_none();
            return (*func).w_module;
        }
        // function.py:509: return self.w_module
        let func = obj as *mut Function;
        (*func).w_module
    }
}

/// PyPy-compatible `descr_function__new__` helper.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_function__new__(
    code: *const (),
    w_globals: PyObjectRef,
    w_name: PyObjectRef,
    _argdefs: PyObjectRef,
    w_closure: PyObjectRef,
) -> PyObjectRef {
    unsafe {
        let _ = _argdefs;
        let name = if !w_name.is_null() && !pyre_object::is_none(w_name) {
            name_utf8_mirror(w_name)
        } else {
            String::new()
        };
        let closure = if w_closure.is_null() || pyre_object::is_none(w_closure) {
            pyre_object::PY_NULL
        } else {
            w_closure
        };
        let _roots = pyre_object::gc_roots::push_roots();
        let base = pyre_object::gc_roots::pin_roots(&[w_name, w_globals, closure]);
        let func = function_new_with_closure(
            code,
            name,
            pyre_object::gc_roots::shadow_stack_get(base + 1),
            pyre_object::gc_roots::shadow_stack_get(base + 2),
        );
        let func_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(func);
        let w_name = pyre_object::gc_roots::shadow_stack_get(base);
        // `name` above is only the UTF-8 mirror. The object the caller passed
        // is what `__name__` must answer with, so store it: otherwise the
        // getter rebuilds one from the mirror and a name carrying a lone
        // surrogate comes back escaped instead of equal to what went in.
        if !w_name.is_null() && !pyre_object::is_none(w_name) {
            function_set_name_obj(
                pyre_object::gc_roots::shadow_stack_get(func_slot),
                pyre_object::gc_roots::shadow_stack_get(base),
            );
        }
        pyre_object::gc_roots::shadow_stack_get(func_slot)
    }
}

/// `function.py fset___module__` parity:
///
/// ```python
/// def fset___module__(self, space, w_module):
///     self._check_code_mutable("__module__")
///     self.w_module = w_module
/// ```
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fset___module__(obj: PyObjectRef, value: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__module__")?; // function.py:512
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_module = value;
        Ok(())
    }
}

/// `function.py fdel___module__` parity:
///
/// ```python
/// def fdel___module__(self, space):
///     self._check_code_mutable("__module__")
///     self.w_module = space.w_None
/// ```
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fdel___module__(obj: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe {
        _check_code_mutable(obj, "__module__")?; // function.py:516
        // function.py:517: self.w_module = space.w_None
        function_write_barrier(obj);
        (*(obj as *mut Function)).w_module = pyre_object::w_none();
        Ok(())
    }
}

/// PyPy-compatible `descr_function__new__` overload.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn _cleanup_(_obj: PyObjectRef) -> bool {
    true
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_builtinfunction__new__(
    code: *const (),
    w_globals: PyObjectRef,
    w_name: PyObjectRef,
    _argdefs: PyObjectRef,
    w_closure: PyObjectRef,
) -> PyObjectRef {
    unsafe { descr_function__new__(code, w_globals, w_name, _argdefs, w_closure) }
}

/// `funcobject.c func_new_impl` — `FunctionType(code, globals,
/// name=None, argdefs=None, closure=None, kwdefaults=None)`.
///
/// `args[0]` is the class (the `function` type); the remaining
/// positional args supply the constructor parameters, so both
/// `FunctionType(code, g)` and `FunctionType(code, g, closure=c,
/// kwdefaults=k)` reach the same slot resolution. Keyword names stay on
/// `Arguments` for `descr_function_new_args`.
pub fn descr_function_new(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    // `args[0]` is `cls`; the constructor parameters start at index 1. All six
    // are positional-or-keyword, so the shared binder owns the arity count,
    // the by-name-and-position duplicate, and the missing-required report —
    // resolving each slot by hand let the positional value win a duplicate and
    // let a seventh argument through.
    let scope = crate::builtins::bind_builtin_kwargs(
        args.get(1..).unwrap_or(&[]),
        &[
            "code",
            "globals",
            "name",
            "argdefs",
            "closure",
            "kwdefaults",
        ],
        &[true, true, false, false, false, false],
        "function",
    )?;
    let w_code = scope[0];
    let w_globals = scope[1];
    let w_name = scope[2];
    let w_argdefs = scope[3];
    let w_closure = scope[4];
    let w_kwdefaults = scope[5];

    if w_code.is_null() || !unsafe { crate::pycode::is_code(w_code) } {
        return Err(crate::PyError::type_error(
            "function() argument 'code' must be code, not ...",
        ));
    }
    // `PyDict_Check` accepts dict subclasses (annotationlib hands a
    // `_StringifierDict`); resolve the backing storage rather than
    // demanding an exact `dict`. The closure is addressed later as a
    // tuple, so publish it before this call and read it back after.
    let _closure_roots = pyre_object::gc_roots::push_roots();
    // All six words exist. `RootScope::pin_roots` publishes them once;
    // each `pin_root` would normalize after the first write.
    let base = pyre_object::gc_roots::pin_roots(&[
        w_code,
        w_globals,
        w_name,
        w_argdefs,
        w_kwdefaults,
        w_closure,
    ]);
    let closure_slot = base + 5;
    let w_globals = pyre_object::gc_roots::shadow_stack_get(base + 1);
    if crate::type_methods::resolve_dict_backing(w_globals).is_null() {
        return Err(crate::PyError::type_error(
            "function() argument 'globals' must be dict, not ...",
        ));
    }
    // `pop_roots` writes every live local. `resolve_dict_backing` can collect,
    // so the words below are the slots, not the pre-pin copies.
    let w_code = pyre_object::gc_roots::shadow_stack_get(base);
    let w_name = pyre_object::gc_roots::shadow_stack_get(base + 2);
    let code_ptr = unsafe { crate::w_code_get_ptr(w_code) };
    let name = if w_name.is_null() || unsafe { pyre_object::is_none(w_name) } {
        unsafe { (*code_ptr).obj_name.to_string() }
    } else if unsafe { pyre_object::is_str(w_name) } {
        unsafe { name_utf8_mirror(w_name) }
    } else {
        return Err(crate::PyError::type_error(
            "arg 3 (name) must be None or string",
        ));
    };
    // `name_utf8_mirror` can collect. Reload before the defaults and closure
    // reads (`ShadowStackFrameworkGCTransformer.pop_roots`).
    let w_code = pyre_object::gc_roots::shadow_stack_get(base);
    let w_argdefs = pyre_object::gc_roots::shadow_stack_get(base + 3);
    let code_ptr = unsafe { crate::w_code_get_ptr(w_code) };
    // [3.14-spec] PyPy `Function.descr_function__new__` calls
    // `space.fixedview(argdefs)` before it inspects `closure`, but that accepts
    // lists and then reports PyPy's `TypeError("invalid closure")` for
    // `FunctionType(code, {}, None, [], object())`.  CPython 3.14.2 instead
    // reports `TypeError("arg 4 (defaults) must be None or tuple")`: validate
    // the public defaults contract at the same PyPy-shaped constructor site,
    // before the unchanged closure processing below.
    if !w_argdefs.is_null()
        && !unsafe { pyre_object::is_none(w_argdefs) }
        && !unsafe { pyre_object::is_tuple(w_argdefs) }
    {
        return Err(crate::PyError::type_error(
            "arg 4 (defaults) must be None or tuple",
        ));
    }
    // [3.14-spec] `function.py Function.descr_function__new__` derives the
    // closure contract from `PyCode.co_freevars`, then refuses anything but an
    // exact tuple (`TypeError("invalid closure")`) and refuses a closure at all
    // for a code object with no free variables (`ValueError("no closure
    // needed")`).  Measured on 3.14.2: `FunctionType(f.__code__, {}, None,
    // None, ())` returns a function whose `__closure__` reads back as `()`, and
    // a `tuple` subclass is accepted and read back as that subclass.  The two
    // widenings only decide what may be stored once, at construction; the
    // `closure?[*]` hint (function.py) governs rebinding the field and the
    // immutability of the cells it holds, and every accepted element is still
    // checked to be a `Cell` below.
    let nfreevars = unsafe { (&(*code_ptr).freevars).len() };
    let w_closure = pyre_object::gc_roots::shadow_stack_get(closure_slot);
    let closure = if w_closure.is_null() || unsafe { pyre_object::is_none(w_closure) } {
        if nfreevars != 0 {
            return Err(crate::PyError::type_error("arg 5 (closure) must be tuple"));
        }
        PY_NULL
    } else {
        if !unsafe { pyre_object::is_tuple(w_closure) } {
            return Err(crate::PyError::type_error(
                "arg 5 (closure) must be None or tuple",
            ));
        }
        let nclosure = unsafe { pyre_object::w_tuple_len(w_closure) };
        if nclosure != nfreevars {
            let w_shown = unsafe { crate::pycode::w_code_name_obj(w_code) };
            let mut msg = rustpython_wtf8::Wtf8Buf::new();
            if !w_shown.is_null() {
                msg.push_wtf8(unsafe { pyre_object::w_str_get_wtf8(w_shown) });
            }
            msg.push_str(" requires closure of length ");
            msg.push_str(&nfreevars.to_string());
            msg.push_str(", not ");
            msg.push_str(&nclosure.to_string());
            return Err(crate::PyError::value_error(msg));
        }
        for index in 0..nclosure {
            let cell = unsafe { pyre_object::w_tuple_getitem(w_closure, index as i64) }
                .expect("closure tuple index is in bounds");
            if !unsafe { pyre_object::is_cell(cell) } {
                return Err(crate::PyError::type_error(format!(
                    "arg 5 (closure) expected cell, found {}",
                    crate::type_methods::arg_type_name(cell)
                )));
            }
        }
        w_closure
    };
    // `function.py self.w_func_globals = w_globals` stores the dict
    // object itself as the function's sole globals carrier.  Preserving a
    // dict subclass here is observable: annotationlib's `_StringifierDict`
    // supplies unresolved names through `__missing__` when it clones a PEP
    // 649 annotate function with `types.FunctionType`.
    let w_code = pyre_object::gc_roots::shadow_stack_get(base);
    let w_globals = pyre_object::gc_roots::shadow_stack_get(base + 1);
    let closure = if closure.is_null() {
        PY_NULL
    } else {
        pyre_object::gc_roots::shadow_stack_get(closure_slot)
    };
    let func = function_new_with_closure(w_code as *const (), name, w_globals, closure);
    // `function.py` `self.name = forcename or code.co_name`. The raw `name`
    // mirror cannot hold a lone surrogate, so `__name__` reads the str object.
    let _qual_roots = pyre_object::gc_roots::push_roots();
    let code_slot =
        pyre_object::gc_roots::pin_roots(&[pyre_object::gc_roots::shadow_stack_get(base), func]);
    let func_slot = code_slot + 1;
    let w_name = pyre_object::gc_roots::shadow_stack_get(base + 2);
    let name_obj = if !w_name.is_null() && !unsafe { pyre_object::is_none(w_name) } {
        w_name
    } else {
        unsafe {
            crate::pycode::w_code_name_obj(pyre_object::gc_roots::shadow_stack_get(code_slot))
        }
    };
    if !name_obj.is_null() {
        unsafe {
            function_set_name_obj(pyre_object::gc_roots::shadow_stack_get(func_slot), name_obj)
        };
    }
    let qualname_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(unsafe {
        crate::pycode::w_code_qualname_obj(pyre_object::gc_roots::shadow_stack_get(code_slot))
    });
    unsafe {
        function_set_qualname(
            pyre_object::gc_roots::shadow_stack_get(func_slot),
            pyre_object::gc_roots::shadow_stack_get(qualname_slot),
        )
    };
    let w_argdefs = pyre_object::gc_roots::shadow_stack_get(base + 3);
    if !w_argdefs.is_null() && !unsafe { pyre_object::is_none(w_argdefs) } {
        let defs_w = unsafe { function_fixedview(w_argdefs) };
        if defs_w.is_null() && unsafe { pyre_object::gc_hook::gc_alloc_failed_pending() } {
            return Err(crate::runtime_ops::fetch_memory_error());
        }
        unsafe {
            function_set_defaults(pyre_object::gc_roots::shadow_stack_get(func_slot), defs_w)
        };
    }
    let w_kwdefaults = pyre_object::gc_roots::shadow_stack_get(base + 4);
    if !w_kwdefaults.is_null() && !unsafe { pyre_object::is_none(w_kwdefaults) } {
        if !unsafe { pyre_object::is_dict(w_kwdefaults) } {
            return Err(crate::PyError::type_error(
                "arg 6 (kwdefaults) must be None or dict",
            ));
        }
        unsafe {
            function_set_kwdefaults(
                pyre_object::gc_roots::shadow_stack_get(func_slot),
                w_kwdefaults,
            )
        };
    }
    Ok(pyre_object::gc_roots::shadow_stack_get(func_slot))
}

/// PyPy-compatible static registry hook.
#[inline]
pub fn add_to_table() {}

/// PyPy-compatible `__doc__` getter.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fget_func_doc(obj: PyObjectRef) -> PyObjectRef {
    function_get_doc(obj)
}

/// function.py — `fset_func_doc` descriptor.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fset_func_doc(obj: PyObjectRef, value: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe { function_set_doc(obj, value) }
}

/// function.py — `fdel_func_doc` descriptor.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fdel_func_doc(obj: PyObjectRef) -> Result<(), crate::PyError> {
    unsafe { function_del_doc(obj) }
}

/// `pypy/objspace/std/util.py:6-13` — `id()` of a plain `int` / `float`
/// / `complex` is its value tagged `(value << IDTAG_SHIFT) | IDTAG_*`;
/// the unique-ified immutables (empty/short `bytes`/`str`, empty
/// `tuple`/`frozenset`) use `IDTAG_SPECIAL`.
const IDTAG_SHIFT: i64 = 4;
const IDTAG_INT: i64 = 1;
const IDTAG_ALT_UID: i64 = 2;
const IDTAG_FLOAT: i64 = 5;
const IDTAG_SPECIAL: i64 = 11;

#[inline]
pub fn immutable_unique_id(obj: PyObjectRef) -> Option<PyObjectRef> {
    // `W_AbstractIntObject.immutable_unique_id` (intobject.py): a
    // plain `int` — `W_IntObject` or the BigInt-backed `W_LongObject` —
    // has a value-derived id `(bigint_w << IDTAG_SHIFT) | IDTAG_INT`,
    // wrapped as an `int` (a `long` when it overflows i64).
    // `W_FloatObject.immutable_unique_id` (floatobject.py) does
    // the same with the float bit pattern (`float2longlong`) and
    // `IDTAG_FLOAT`. `bool` (`W_BoolObject.immutable_unique_id` returns
    // None, boolobject.py) and `int`/`float` subclasses
    // (`user_overridden_class`) return `None`, so `space.id` falls back
    // to the address-based uid.
    unsafe {
        // `ObjSpace.id` dispatches to `w_obj.immutable_unique_id(self)` — a
        // virtual call that promotes `w_obj.__class__` (`ob_type`) once rather
        // than emitting six unpromoted `is_exact_type` checks.
        if !obj.is_null()
            && !(pyre_object::tagged_int::CAN_BE_TAGGED
                && pyre_object::tagged_int::is_tagged_int(obj))
        {
            let _ = majit_metainterp::jit::promote((*obj).ob_type);
        }
        if is_exact_type(obj, &INT_TYPE) {
            // `b.lshift(IDTAG_SHIFT).int_or_(IDTAG_INT)`.
            let b = (pyre_object::functional::range_obj_to_bigint(obj) << IDTAG_SHIFT as usize)
                .int_or_(IDTAG_INT);
            return Some(pyre_object::functional::range_bigint_to_obj(b));
        }
        if is_exact_type(obj, &FLOAT_TYPE) {
            // `float2longlong(float_w(self))` reinterprets the f64 bits as
            // a signed i64, then `lshift(IDTAG_SHIFT).int_or_(IDTAG_FLOAT)`.
            // NaNs use the address uid, matching `is_w`'s pointer identity.
            let value = pyre_object::floatobject::w_float_get_value(obj);
            if value.is_nan() {
                return None;
            }
            let bits = value.to_bits() as i64;
            let b = (majit_rlib::rbigint::RBigInt::from(bits) << IDTAG_SHIFT as usize)
                .int_or_(IDTAG_FLOAT);
            return Some(pyre_object::functional::range_bigint_to_obj(b));
        }
        // Unlike `W_ComplexObject.immutable_unique_id` (complexobject.py),
        // CPython 3.14 complex identity is address-based, so there is no
        // IDTAG_COMPLEX branch.
        if is_exact_type(obj, &TUPLE_TYPE) {
            // `W_AbstractTupleObject.immutable_unique_id`
            // (tupleobject.py:57-62): only the empty tuple is unique-ified
            // — a non-empty tuple (`length() > 0`) returns `None` and
            // `space.id` falls back to the address-based uid. `tuple`
            // subclasses (`user_overridden_class`) also return `None`; the
            // exact-type gate excludes them. The empty tuple has base value
            // 258: `(258 << IDTAG_SHIFT) | IDTAG_SPECIAL`; the shifted value
            // has low 4 bits clear, so `| IDTAG_SPECIAL` == `+`. The uid
            // fits i64, so it is wrapped with `w_int_new` (`space.newint`).
            if pyre_object::tupleobject::w_tuple_len(obj) > 0 {
                return None;
            }
            let uid = (258i64 << IDTAG_SHIFT) + IDTAG_SPECIAL;
            return Some(pyre_object::intobject::w_int_new(uid));
        }
        if is_exact_type(obj, &pyre_object::bytesobject::BYTES_TYPE) {
            // `W_AbstractBytesObject.immutable_unique_id`
            // (bytesobject.py): `len(s) > 1` is `compute_unique_id(s)` — the
            // id of the STORAGE, which is what `is_w` compares at that length.
            // BytesListStrategy re-wraps one erased rpython string, so the
            // wrapper address would answer a fresh value per read and make
            // `id(a) == id(b)` disagree with `a is b`. `len(s) <= 1` is
            // unique-ified: `base = ord(s[0])` (0..255) for one byte,
            // `base = 256` for the empty bytes,
            // `uid = (base << IDTAG_SHIFT) | IDTAG_SPECIAL`.
            let len = pyre_object::bytesobject::w_bytes_len(obj);
            if len > 1 {
                let block = pyre_object::bytesobject::w_bytes_block(obj);
                return Some(pyre_object::intobject::w_int_new(
                    pyre_object::gc_hook::gc_id(block as usize) as i64,
                ));
            }
            let base: i64 = if len == 1 {
                pyre_object::bytesobject::w_bytes_getitem(obj, 0) as i64
            } else {
                256
            };
            let uid = (base << IDTAG_SHIFT) + IDTAG_SPECIAL;
            return Some(pyre_object::intobject::w_int_new(uid));
        }
        if is_exact_type(obj, &STR_TYPE) {
            // `W_UnicodeObject.immutable_unique_id` (unicodeobject.py): more
            // than one code point uses the `_utf8` storage identity, which
            // AsciiListStrategy preserves across wrapper allocation. Empty
            // and one-code-point strings are unique-ified from the code point.
            let len = pyre_object::unicodeobject::w_str_len(obj);
            if len > 1 {
                let storage = pyre_object::unicodeobject::w_str_storage(obj);
                return Some(pyre_object::intobject::w_int_new(
                    pyre_object::gc_hook::gc_id(storage as usize) as i64 + IDTAG_ALT_UID,
                ));
            }
            let base: i64 = if len == 1 {
                let cp = pyre_object::rutf8::codepoint_at_pos(
                    pyre_object::unicodeobject::w_str_get_wtf8(obj),
                    0,
                );
                // `(neg << IDTAG_SHIFT) | IDTAG_SPECIAL` == `+` (low 4 bits 0).
                !cp
            } else {
                257
            };
            let uid = (base << IDTAG_SHIFT) + IDTAG_SPECIAL;
            return Some(pyre_object::intobject::w_int_new(uid));
        }
        if is_exact_type(obj, &pyre_object::setobject::FROZENSET_TYPE) {
            // `W_FrozensetObject.immutable_unique_id` (setobject.py):
            // a non-empty frozenset (`length() > 0`) and `frozenset`
            // subclasses (excluded by the exact-type gate) return `None`.
            // The empty frozenset is unique-ified with base value 259. The
            // mutable `set` has its own type and does not override this, so
            // the `FROZENSET_TYPE` gate does not match it.
            if pyre_object::setobject::w_set_len(obj) > 0 {
                return None;
            }
            let uid = (259i64 << IDTAG_SHIFT) + IDTAG_SPECIAL;
            return Some(pyre_object::intobject::w_int_new(uid));
        }
    }
    None
}

/// PyPy-compatible `find` helper.
#[inline]
pub fn find(_identifier: &str) -> PyObjectRef {
    let _ = _identifier;
    pyre_object::PY_NULL
}

/// function.py `is_builtin_code`: unwrap a `_Method`, take the function's
/// code, and report whether that code is a `BuiltinCode`.
///
/// Not the same predicate as `gateway::is_builtin_code`, which asks whether
/// the object handed to it *is* a builtin code.  This one is asked about a
/// callable, which is why it has to reach the code through `getcode` first.
///
/// `getcode`, not the `code` field: it is the accessor that promotes a
/// changeable code and takes the elidable one otherwise, and a profiled call
/// reaches this while a trace records.
#[inline]
pub fn is_builtin_code(w_func: PyObjectRef) -> bool {
    unsafe {
        let mut w_func = w_func;
        if !w_func.is_null() && pyre_object::is_method(w_func) {
            w_func = pyre_object::w_method_get_func(w_func);
        }
        if w_func.is_null() || !crate::is_function(w_func) {
            return false;
        }
        let code = crate::getcode(w_func) as PyObjectRef;
        !code.is_null() && crate::gateway::is_builtin_code(code)
    }
}

#[inline]
pub fn descr_init() {}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_staticmethod__new__(
    _subtype: PyObjectRef,
    w_function: PyObjectRef,
) -> PyObjectRef {
    let _ = _subtype;
    if w_function.is_null() {
        pyre_object::w_none()
    } else {
        pyre_object::function::w_staticmethod_new(w_function)
    }
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_staticmethod_get(
    obj: PyObjectRef,
    _obj: PyObjectRef,
    _cls: PyObjectRef,
) -> PyObjectRef {
    unsafe {
        let _ = (_obj, _cls);
        if obj.is_null() {
            pyre_object::w_none()
        } else {
            pyre_object::w_staticmethod_get_func(obj)
        }
    }
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method__new__(
    _subtype: PyObjectRef,
    w_function: PyObjectRef,
    w_instance: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let _ = _subtype;
    if w_function.is_null() || !crate::baseobjspace::callable_w(w_function) {
        return Err(crate::PyError::type_error(
            "first argument must be callable",
        ));
    }
    if w_instance.is_null() || unsafe { pyre_object::is_none(w_instance) } {
        return Err(crate::PyError::type_error("instance must not be None"));
    }
    let w_class = crate::typedef::r#type(w_instance).map_or(pyre_object::PY_NULL, |p| p.as_ptr());
    Ok(pyre_object::w_method_new(w_function, w_instance, w_class))
}

/// `interp2app` unwraps the receiver as `Method` before entering PyPy's
/// method bodies.  Reproduce that gateway contract before reading the Rust
/// payload, including for direct descriptor calls with a foreign receiver.
#[inline]
pub fn require_method(method: PyObjectRef, name: &str) -> Result<PyObjectRef, crate::PyError> {
    if method.is_null() || !unsafe { pyre_object::function::is_method(method) } {
        let received = crate::typedef::r#type(method)
            .map(|tp| unsafe { pyre_object::w_type_get_name(tp.as_ptr()) })
            .unwrap_or("object");
        return Err(crate::PyError::type_error(format!(
            "descriptor '{name}' requires a 'method' object but received a '{received}'"
        )));
    }
    Ok(method)
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method_get(
    method: PyObjectRef,
    obj: PyObjectRef,
    cls: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let method = require_method(method, "__get__")?;
    let obj_is_none = obj.is_null() || unsafe { pyre_object::is_none(obj) };
    let cls_is_none = cls.is_null() || unsafe { pyre_object::is_none(cls) };
    if obj_is_none && cls_is_none {
        return Err(crate::PyError::type_error("__get__(None, None) is invalid"));
    }
    Ok(method)
}

#[inline]
pub fn descr_method_call(args: &[PyObjectRef]) -> crate::PyResult {
    let method = require_method(
        args.first().copied().unwrap_or(pyre_object::PY_NULL),
        "__call__",
    )?;
    crate::call::call_function_impl_result(method, args.get(1..).unwrap_or(&[]))
}

/// `function.py Method.descr_call` keyword path — `space.call_args`.
pub fn descr_method_call_args(
    method: PyObjectRef,
    args: &crate::argument::Arguments,
) -> crate::PyResult {
    let method = require_method(method, "__call__")?;
    crate::call::call_args(method, args)
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method_eq(
    this: PyObjectRef,
    other: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let this = require_method(this, "__eq__")?;
    if !unsafe { pyre_object::is_method(other) } {
        return Ok(pyre_object::special::w_not_implemented());
    }
    let _roots = pyre_object::gc_roots::push_roots();
    let pair = pyre_object::gc_roots::pin_roots(&[this, other]);
    let fa =
        unsafe { pyre_object::w_method_get_func(pyre_object::gc_roots::shadow_stack_get(pair)) };
    let fb = unsafe {
        pyre_object::w_method_get_func(pyre_object::gc_roots::shadow_stack_get(pair + 1))
    };
    let funcs = pyre_object::gc_roots::pin_roots(&[fa, fb]);
    let funcs_equal = crate::baseobjspace::eq_w(
        pyre_object::gc_roots::shadow_stack_get(funcs),
        pyre_object::gc_roots::shadow_stack_get(funcs + 1),
    )?;
    let selves_identical = unsafe {
        pyre_object::w_method_get_self(pyre_object::gc_roots::shadow_stack_get(pair))
            == pyre_object::w_method_get_self(pyre_object::gc_roots::shadow_stack_get(pair + 1))
    };
    Ok(pyre_object::w_bool_from(funcs_equal && selves_identical))
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method_ne(
    this: PyObjectRef,
    other: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    require_method(this, "__ne__")?;
    let equal = unsafe { descr_method_eq(this, other)? };
    if unsafe { pyre_object::is_not_implemented(equal) } {
        Ok(equal)
    } else {
        Ok(pyre_object::w_bool_from(!unsafe {
            pyre_object::w_bool_get_value(equal)
        }))
    }
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method_repr(obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    let obj = require_method(obj, "__repr__")?;
    let mut function = unsafe { pyre_object::w_method_get_func(obj) };
    let mut instance = unsafe { pyre_object::w_method_get_self(obj) };
    let w_name = match pyre_object::with_roots!(function, instance =>
        crate::baseobjspace::getattr_str(function, "__qualname__")
    ) {
        Ok(value) => Some(value),
        Err(err) if err.kind == crate::PyErrorKind::AttributeError => {
            match pyre_object::with_roots!(instance =>
                crate::baseobjspace::getattr_str(function, "__name__")
            ) {
                Ok(value) => Some(value),
                Err(err) if err.kind == crate::PyErrorKind::AttributeError => None,
                Err(err) => return Err(err),
            }
        }
        Err(err) => return Err(err),
    };
    // The name is spliced in as itself, so a lone surrogate in a `__qualname__`
    // reaches the repr rather than collapsing the whole name to the placeholder.
    // The `is_str` filter is what makes the unchecked WTF-8 read sound.
    let name = w_name
        .filter(|&value| unsafe { pyre_object::is_str(value) })
        .map(|value| unsafe { pyre_object::w_str_get_wtf8(value) }.to_wtf8_buf())
        .unwrap_or_else(|| Wtf8Buf::from_string("?".to_owned()));
    let instance_repr = unsafe { crate::display::py_repr_wtf8(instance)? };
    Ok(pyre_object::w_str_from_wtf8_managed(
        crate::display::wtf8_format!("<bound method ", name, " of ", instance_repr, ">"),
    ))
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method_getattribute(
    obj: PyObjectRef,
    name: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let mut obj = require_method(obj, "__getattribute__")?;
    if !unsafe { pyre_object::is_str(name) } {
        return Err(crate::PyError::type_error("attribute name must be string"));
    }
    let Some(name) = (unsafe { pyre_object::w_str_get_value_opt(name) }) else {
        return Err(crate::PyError::type_error("attribute name must be string"));
    };
    let mut function = unsafe { pyre_object::w_method_get_func(obj) };
    // function.py _Method.descr_method_getattribute — method attributes win,
    // except `__doc__`; an AttributeError falls back to the wrapped function.
    if name != "__doc__" {
        match pyre_object::with_roots!(function =>
            crate::baseobjspace::object_getattribute(obj, name)
        ) {
            Ok(value) => return Ok(value),
            Err(err) if err.kind == crate::PyErrorKind::AttributeError => {}
            Err(err) => return Err(err),
        }
    }
    crate::baseobjspace::getattr_str(function, name)
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method_hash(obj: PyObjectRef) -> Result<i64, crate::PyError> {
    let obj = require_method(obj, "__hash__")?;
    let function = unsafe { pyre_object::w_method_get_func(obj) };
    let instance = unsafe { pyre_object::w_method_get_self(obj) };
    let _roots = pyre_object::gc_roots::push_roots();
    let pair = pyre_object::gc_roots::pin_roots(&[function, instance]);
    let function_hash =
        crate::baseobjspace::hash_w_strict(pyre_object::gc_roots::shadow_stack_get(pair))?;
    let instance_id =
        pyre_object::gc_hook::gc_id(pyre_object::gc_roots::shadow_stack_get(pair + 1) as usize)
            as i64;
    let value = function_hash ^ instance_id;
    Ok(if value == -1 { -2 } else { value })
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_method__reduce__(obj: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    let obj = require_method(obj, "__reduce__")?;
    let _roots = pyre_object::gc_roots::push_roots();
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(obj);
    let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
    let function = unsafe { pyre_object::w_method_get_func(obj) };
    let instance = unsafe { pyre_object::w_method_get_self(obj) };
    let pair = pyre_object::gc_roots::pin_roots(&[function, instance]);
    let name = crate::baseobjspace::getattr_str(
        pyre_object::gc_roots::shadow_stack_get(pair),
        "__name__",
    )?;
    let name_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(name);
    // `method___reduce___impl`: a private `__name` is mangled with
    // `_Py_IsPrivateName` + `_Py_Mangle` against `PyType_GetName(im_self)`
    // when `im_self` is a type (classmethod) and `Py_TYPE(im_self)` otherwise.
    let ident = unsafe {
        pyre_object::unicodeobject::w_str_get_value_opt(pyre_object::gc_roots::shadow_stack_get(
            name_slot,
        ))
    }
    .map(str::to_string);
    let name_slot = match ident.as_deref() {
        Some(ident) => {
            let instance = pyre_object::gc_roots::shadow_stack_get(pair + 1);
            let type_obj = if unsafe { pyre_object::is_type(instance) } {
                instance
            } else {
                crate::typedef::r#type(instance)
                    .map(|tp| tp.as_ptr())
                    .unwrap_or(pyre_object::PY_NULL)
            };
            let mangled = if type_obj.is_null() {
                None
            } else {
                let classname = unsafe { pyre_object::w_type_get_name(type_obj) };
                Some(crate::call::mangle(ident, classname)).filter(|m| m != ident)
            };
            match mangled {
                Some(mangled) => {
                    let w_mangled = pyre_object::w_str_new_managed(&mangled);
                    if w_mangled.is_null() {
                        return Err(crate::runtime_ops::fetch_memory_error());
                    }
                    let _ = pyre_object::gc_roots::pin_root(w_mangled);
                    pyre_object::gc_roots::shadow_stack_len() - 1
                }
                None => name_slot,
            }
        }
        None => name_slot,
    };
    let args = pyre_object::w_tuple_new(vec![
        pyre_object::gc_roots::shadow_stack_get(pair + 1),
        pyre_object::gc_roots::shadow_stack_get(name_slot),
    ]);
    let args_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(args);
    let getattr_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(crate::baseobjspace::builtin_callable("getattr"));
    Ok(pyre_object::w_tuple_new(vec![
        pyre_object::gc_roots::shadow_stack_get(getattr_slot),
        pyre_object::gc_roots::shadow_stack_get(args_slot),
    ]))
}

#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn is_w(_obj: PyObjectRef, _other: PyObjectRef) -> bool {
    _obj == _other
}

/// PyPy-compatible `descr_function_call` helper.
#[inline]
pub fn descr_function_call(args: &[PyObjectRef]) -> PyObjectRef {
    if args.is_empty() {
        pyre_object::PY_NULL
    } else {
        call_args(args[0], &args[1..])
    }
}

/// PyPy-compatible `descr_function_get` helper.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_function_get(
    _func: PyObjectRef,
    obj: PyObjectRef,
    cls: PyObjectRef,
) -> PyObjectRef {
    let _ = cls;
    if obj.is_null() || unsafe { pyre_object::is_none(obj) } {
        _func
    } else {
        pyre_object::w_method_new(_func, obj, cls)
    }
}

/// PyPy-compatible `descr_function_repr` helper.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn descr_function_repr(obj: PyObjectRef) -> PyObjectRef {
    unsafe {
        let name = function_get_name(obj);
        pyre_object::w_str_new_managed(&format!("function {name}"))
    }
}

/// PyPy-compatible `__code__` getter for direct descriptors.
#[inline]
/// # Safety
/// The caller must uphold every validity, runtime-type, aliasing, and lifetime
/// invariant required by the object and pointer arguments for the entire call.
pub unsafe fn fget_func_code(obj: PyObjectRef) -> *const () {
    unsafe { function_get_code(obj) }
}

/// PyPy-compatible `descr__reduce__` helper.
#[inline]
pub fn descr_function__reduce__(_obj: PyObjectRef) -> PyObjectRef {
    // Empty tuples are nursery-allocated; pin each inner one before the
    // next constructor, then build the outer tuple from the reloaded slots.
    let mut fields = pyre_object::gc_roots::RootedItems::new();
    fields.push(pyre_object::w_tuple_new(vec![]));
    fields.push(pyre_object::w_tuple_new(vec![]));
    pyre_object::w_tuple_new(fields.take())
}

/// PyPy-compatible `descr__setstate__` helper.
#[inline]
pub fn descr_function__setstate__(_obj: PyObjectRef, _state: PyObjectRef) {
    let _ = _state;
}

#[inline]
pub fn __init__() {}

#[inline]
pub fn __repr__() -> String {
    "function".to_string()
}

/// PyPy-compatible `__call__` alias helper.
#[inline]
pub fn call(frame: PyObjectRef, args: &[PyObjectRef]) -> PyObjectRef {
    call_args(frame, args)
}

/// PyPy-compatible call fast-path hooks.
#[inline]
pub fn call_args(func: PyObjectRef, args: &[PyObjectRef]) -> PyObjectRef {
    crate::call_function(func, args)
}

/// PyPy-compatible `call_obj_args` helper.
#[inline]
pub fn call_obj_args(func: PyObjectRef, obj: PyObjectRef, args: &[PyObjectRef]) -> PyObjectRef {
    crate::baseobjspace::call_obj_args(func, obj, args)
}

/// PyPy-compatible `call_args` instance method.
#[inline]
pub fn function_call_args(func: PyObjectRef, args: &[PyObjectRef]) -> PyObjectRef {
    call_args(func, args)
}

/// `function.py Function.funccall` — the Result-returning body.
///
/// Fixed-arity 0..=4 builtins go through `BuiltinCodeN.fastcall_N`:
/// `getcode()` then `code.fastfunc_N(...)`.  `builtin_code_call` is the
/// gateway that holds that function-pointer field; the caller's live
/// arguments are pinned here because that gateway roots nothing of its
/// own (`funccall_valuestack`'s same pin).
///
/// `funccall_valuestack` uses this same `BuiltinCodeN.fastcall_N` arm
/// whether or not a trace is recording: the CALL walker intercepts the
/// `CallFn` residual, and after `abort: force quasi-immut` the regular
/// interpreter still wants the gateway rather than `space.call_function`.
/// `function.py Function.funccall`: `*args_w` has a length fixed per call site.
#[majit_macros::unroll_safe]
pub fn funccall_result(
    func: PyObjectRef,
    args: &[PyObjectRef],
) -> Result<PyObjectRef, crate::PyError> {
    let code = unsafe { crate::getcode(func) };
    let nargs = args.len();
    let fast_natural_arity =
        unsafe { crate::pycode::code_get_fast_natural_arity(code as PyObjectRef) } as usize;
    if nargs == fast_natural_arity
        && nargs <= 4
        && unsafe { crate::gateway::is_builtin_code(code as PyObjectRef) }
    {
        // Copy slice elements into locals before the first pin, then one
        // 6-slot `pin_roots` of `[code, func, a0, a1, a2, a3]` (absent args
        // are `PY_NULL`, matching `funccall_flat_from_args`). A per-arity
        // `pin_roots` or capturing closure merges different pin depths /
        // borrows `_roots` and prevents `shadow_stack_erase` from erasing the
        // bracket.
        // `fastcall_N` pins `[code, w_func, w1..wN]`; include `func` here so
        // that first publish cannot leave `w_func` from-space.
        let a0 = if nargs > 0 {
            args[0]
        } else {
            pyre_object::PY_NULL
        };
        let a1 = if nargs > 1 {
            args[1]
        } else {
            pyre_object::PY_NULL
        };
        let a2 = if nargs > 2 {
            args[2]
        } else {
            pyre_object::PY_NULL
        };
        let a3 = if nargs > 3 {
            args[3]
        } else {
            pyre_object::PY_NULL
        };
        let _roots = pyre_object::gc_roots::push_roots();
        let root_base = _roots.pin_roots(&[code as PyObjectRef, func, a0, a1, a2, a3]);
        let code = _roots.get(root_base);
        let func = _roots.get(root_base + 1);
        // `function.py Function.funccall`: `code.fastcall_N(space, self, ...)`.
        return match nargs {
            0 => unsafe { crate::gateway::builtin_code_fastcall_0(code, func) },
            1 => unsafe {
                crate::gateway::builtin_code_fastcall_1(code, func, _roots.get(root_base + 2))
            },
            2 => unsafe {
                crate::gateway::builtin_code_fastcall_2(
                    code,
                    func,
                    _roots.get(root_base + 2),
                    _roots.get(root_base + 3),
                )
            },
            3 => unsafe {
                crate::gateway::builtin_code_fastcall_3(
                    code,
                    func,
                    _roots.get(root_base + 2),
                    _roots.get(root_base + 3),
                    _roots.get(root_base + 4),
                )
            },
            4 => unsafe {
                crate::gateway::builtin_code_fastcall_4(
                    code,
                    func,
                    _roots.get(root_base + 2),
                    _roots.get(root_base + 3),
                    _roots.get(root_base + 4),
                    _roots.get(root_base + 5),
                )
            },
            _ => unreachable!(),
        };
    }
    // function.py `Function.funccall`:
    //   elif (nargs | PyCode.FLATPYCALL) == fast_natural_arity:
    //       assert isinstance(code, PyCode)
    //       if nargs < 5:
    //           createframe; funccallunrolling local copy; new_frame.run
    // A user dunder (`__add__` and the rest) has `fast_natural_arity =
    // FLATPYCALL | co_argcount`, so the builtin arm above does not match
    // and this arm is what looks inside to `PyFrame.run` instead of
    // residualising `call_args` / `fill_user_function_args`.
    if (nargs | crate::BuiltinCodeFlags::FLATPYCALL.bits() as usize) == fast_natural_arity
        && nargs < 5
    {
        return funccall_flat_from_args(func, code, args);
    }
    // function.py `Function.funccall` PASSTHROUGHARGS1:
    //   elif nargs >= 1 and fast_natural_arity == Code.PASSTHROUGHARGS1:
    //       return code.funcrun_obj(self, args_w[0], Arguments(..., list(args_w[1:])))
    // BuiltinCodePassThroughArguments1.funcrun_obj calls
    // `self.func__args__(space, w_obj, args)` with the receiver separate
    // from the Arguments rest. It prepends the receiver only on
    // DescrMismatch (`args.prepend(w_obj)`). Pyre's BuiltinCodeFn takes a
    // flat slice, so the call is `[args[0], ...args[1:]]`.
    if nargs >= 1 && fast_natural_arity == crate::BuiltinCodeFlags::PASSTHROUGHARGS1.bits() as usize
    {
        return passthrough_args1_funcrun_obj(code as PyObjectRef, args);
    }
    crate::call::call_function_impl_result(func, args)
}

/// `Function.funccall(w_obj)` — the arity-1 graph `hash_w` reaches through
/// `get_and_call_function(w_hash, w_obj)`. Upstream specialises `*args_w`,
/// so that call is two word arguments and no slice. One helper is that
/// specialised graph.
pub fn funccall_1(func: PyObjectRef, arg0: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    let code = unsafe { crate::getcode(func) };
    let fast_natural_arity =
        unsafe { crate::pycode::code_get_fast_natural_arity(code as PyObjectRef) } as usize;
    if fast_natural_arity == 1 && unsafe { crate::gateway::is_builtin_code(code as PyObjectRef) } {
        return unsafe { crate::gateway::builtin_code_fastcall_1(code as PyObjectRef, func, arg0) };
    }
    if (1 | crate::BuiltinCodeFlags::FLATPYCALL.bits() as usize) == fast_natural_arity {
        return funccall_flat_1(func, code, arg0);
    }
    if fast_natural_arity == crate::BuiltinCodeFlags::PASSTHROUGHARGS1.bits() as usize {
        return funccall_passthrough_1(code as PyObjectRef, arg0);
    }
    funccall_1_slow(func, arg0)
}

#[majit_macros::dont_look_inside]
fn funccall_1_slow(func: PyObjectRef, arg0: PyObjectRef) -> Result<PyObjectRef, crate::PyError> {
    crate::call::call_function_impl_result(func, &[arg0])
}

/// `Function.funccall(w1, w2)` — the arity-2 graph `call_method_add`
/// reaches through `funccall_2(w_descr, w_obj, w_item)`. Upstream
/// specialises `*args_w`, so that call is three word arguments and no
/// slice.
pub fn funccall_2(
    func: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let code = unsafe { crate::getcode(func) };
    let fast_natural_arity =
        unsafe { crate::pycode::code_get_fast_natural_arity(code as PyObjectRef) } as usize;
    if fast_natural_arity == 2 && unsafe { crate::gateway::is_builtin_code(code as PyObjectRef) } {
        return unsafe {
            crate::gateway::builtin_code_fastcall_2(code as PyObjectRef, func, a0, a1)
        };
    }
    if (2 | crate::BuiltinCodeFlags::FLATPYCALL.bits() as usize) == fast_natural_arity {
        return funccall_flat_2(func, code, a0, a1);
    }
    if fast_natural_arity == crate::BuiltinCodeFlags::PASSTHROUGHARGS1.bits() as usize {
        return funccall_passthrough_2(code as PyObjectRef, a0, a1);
    }
    funccall_2_slow(func, a0, a1)
}

#[majit_macros::dont_look_inside]
fn funccall_2_slow(
    func: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    crate::call::call_function_impl_result(func, &[a0, a1])
}

/// `Function.funccall` FLATPYCALL arm at `nargs == 1`.
///
/// `function.py Function.funccall` FLATPYCALL: `createframe`, the locals writes, then
/// `new_frame.run()` -> `pyframe.py execute_frame` -> `interp_jit.py PyFrame.dispatch`.
fn funccall_flat_1(
    func: PyObjectRef,
    code: PyObjectRef,
    arg0: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    debug_assert!(
        !unsafe { crate::gateway::is_builtin_code(code) },
        "function.py funccall FLATPYCALL arm is PyCode only"
    );
    let (mut new_frame, mut func) = {
        let _roots = pyre_object::gc_roots::push_roots();
        let root_base = _roots.pin_roots(&[func, code, arg0]);
        let func = _roots.get(root_base);
        let w_globals = unsafe { function_get_globals_obj(func) };
        let closure = unsafe { function_get_closure(func) };
        let env_base = _roots.pin_roots(&[w_globals, closure as PyObjectRef]);

        let mut new_frame =
            crate::pyframe::FrameBox::new(crate::pyframe::PyFrame::try_createframe(
                _roots.get(root_base + 1) as *const (),
                _roots.get(env_base),
                crate::call::getexecutioncontext(),
                _roots.get(env_base + 1),
                crate::pyframe::FrameLocalsArrayAllocation::NurseryGc,
            )?)?;

        new_frame.set_locals_w(0, _roots.get(root_base + 2));
        crate::pyframe::remember_frame_locals(&new_frame);
        new_frame.fix_array_ptrs();
        (new_frame, _roots.get(root_base))
    };
    if new_frame._is_generator_or_coroutine() {
        crate::call::frame_into_generator_for_function(new_frame, func)
    } else {
        pyre_object::with_roots!(func => new_frame.run())
    }
}

/// `Function.funccall` FLATPYCALL arm at `nargs == 2`.
///
/// `function.py Function.funccall` FLATPYCALL: `createframe`, the locals writes, then
/// `new_frame.run()` -> `pyframe.py execute_frame` -> `interp_jit.py PyFrame.dispatch`.
fn funccall_flat_2(
    func: PyObjectRef,
    code: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    debug_assert!(
        !unsafe { crate::gateway::is_builtin_code(code) },
        "function.py funccall FLATPYCALL arm is PyCode only"
    );
    let (mut new_frame, mut func) = {
        let _roots = pyre_object::gc_roots::push_roots();
        let root_base = _roots.pin_roots(&[func, code, a0, a1]);
        let func = _roots.get(root_base);
        let w_globals = unsafe { function_get_globals_obj(func) };
        let closure = unsafe { function_get_closure(func) };
        let env_base = _roots.pin_roots(&[w_globals, closure as PyObjectRef]);

        let mut new_frame =
            crate::pyframe::FrameBox::new(crate::pyframe::PyFrame::try_createframe(
                _roots.get(root_base + 1) as *const (),
                _roots.get(env_base),
                crate::call::getexecutioncontext(),
                _roots.get(env_base + 1),
                crate::pyframe::FrameLocalsArrayAllocation::NurseryGc,
            )?)?;

        new_frame.set_locals_w(0, _roots.get(root_base + 2));
        new_frame.set_locals_w(1, _roots.get(root_base + 3));
        crate::pyframe::remember_frame_locals(&new_frame);
        new_frame.fix_array_ptrs();
        (new_frame, _roots.get(root_base))
    };
    if new_frame._is_generator_or_coroutine() {
        crate::call::frame_into_generator_for_function(new_frame, func)
    } else {
        pyre_object::with_roots!(func => new_frame.run())
    }
}

/// `function.py Function.funccall` PASSTHROUGHARGS1 arm.
#[majit_macros::dont_look_inside]
fn funccall_passthrough_1(
    code: PyObjectRef,
    arg0: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    passthrough_args1_funcrun_obj(code, &[arg0])
}

/// `function.py Function.funccall` PASSTHROUGHARGS1 arm.
#[majit_macros::dont_look_inside]
fn funccall_passthrough_2(
    code: PyObjectRef,
    a0: PyObjectRef,
    a1: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    passthrough_args1_funcrun_obj(code, &[a0, a1])
}

/// `BuiltinCodePassThroughArguments1.funcrun_obj` (`gateway.py`).
///
/// `Function.funccall` PASSTHROUGHARGS1 is the call
/// `code.funcrun_obj(self, args_w[0], Arguments(self.space, list(args_w[1:])))`.
#[majit_macros::dont_look_inside]
fn passthrough_args1_funcrun_obj(
    code: PyObjectRef,
    args: &[PyObjectRef],
) -> Result<PyObjectRef, crate::PyError> {
    let nargs = args.len();
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = _roots.publish(&[code]);
    let args_base = _roots.publish(args);
    _roots.normalize(root_base, 1 + nargs);
    let arr = crate::argument::alloc_args_array(nargs)?;
    let arr = _roots.pin_root(arr as PyObjectRef) as *mut pyre_object::FixedObjectArray;
    for i in 0..nargs {
        unsafe { (*arr).set_ref(i, _roots.get(args_base + i)) }
    }
    unsafe { crate::builtin_code_call(_roots.get(root_base), (*arr).as_slice()) }
}

/// function.py `Function.funccall` FLATPYCALL arm (`nargs < 5`).
///
/// `space.createframe(code, self.w_func_globals, self)` then
/// `funccallunrolling` writes `args_w[i]` into
/// `locals_cells_stack_w[i]`, then `new_frame.run`.
///
/// `funccallunrolling = unrolling_iterable(range(4))` expands the copy in
/// flowspace, so the graph has no loop and `Function.funccall` carries no
/// `@jit.unroll_safe`. The `match nargs` below is that expansion. Each
/// store is `setarrayitem` (`FixedObjectArray::set_ref`: write barrier,
/// then the ref). Pyre is 3.14t, so the converted `PyObjectRef`s stay
/// pinned across `createframe` with one 6-slot `pin_roots` of
/// `[func, code, a0, a1, a2, a3]`.

fn funccall_flat_from_args(
    func: PyObjectRef,
    code: PyObjectRef,
    args: &[PyObjectRef],
) -> Result<PyObjectRef, crate::PyError> {
    let nargs = args.len();
    debug_assert!(
        !unsafe { crate::gateway::is_builtin_code(code) },
        "function.py funccall FLATPYCALL arm is PyCode only"
    );
    // Copy slice elements into locals before the first pin, then one 6-slot
    // `pin_roots` of `[func, code, a0, a1, a2, a3]` (absent args are
    // `PY_NULL`). A per-arity `pin_roots` would merge different depths and
    // the erase pass would leave the `push_roots` residual.
    let a0 = if nargs > 0 {
        args[0]
    } else {
        pyre_object::PY_NULL
    };
    let a1 = if nargs > 1 {
        args[1]
    } else {
        pyre_object::PY_NULL
    };
    let a2 = if nargs > 2 {
        args[2]
    } else {
        pyre_object::PY_NULL
    };
    let a3 = if nargs > 3 {
        args[3]
    } else {
        pyre_object::PY_NULL
    };
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = _roots.pin_roots(&[func, code, a0, a1, a2, a3]);
    let func = _roots.get(root_base);
    let w_globals = unsafe { function_get_globals_obj(func) };
    let closure = unsafe { function_get_closure(func) };
    // Pin globals/closure on the same scope as func/code/args so
    // `createframe` / `getexecutioncontext` / `FrameBox::new` /
    // `frame_into_generator_for_function` / `new_frame.run` stay under one
    // `push_roots`, matching `_flat_pycall_defaults`.
    let env_base = _roots.pin_roots(&[w_globals, closure as PyObjectRef]);
    let mut func = _roots.get(root_base);

    let mut new_frame = crate::pyframe::FrameBox::new(pyre_object::with_roots!(func => {
        crate::pyframe::PyFrame::try_createframe(
            _roots.get(root_base + 1) as *const (),
            _roots.get(env_base),
            crate::call::getexecutioncontext(),
            _roots.get(env_base + 1),
            crate::pyframe::FrameLocalsArrayAllocation::NurseryGc,
        )
    })?)?;

    // funccallunrolling: `for i in unrolling_iterable(range(4)): if i < nargs`
    // `locals_cells_stack_w[i] = args_w[i]` — barrier then store.
    match nargs {
        0 => {}
        1 => new_frame.set_locals_w(0, _roots.get(root_base + 2)),
        2 => {
            new_frame.set_locals_w(0, _roots.get(root_base + 2));
            new_frame.set_locals_w(1, _roots.get(root_base + 3));
        }
        3 => {
            new_frame.set_locals_w(0, _roots.get(root_base + 2));
            new_frame.set_locals_w(1, _roots.get(root_base + 3));
            new_frame.set_locals_w(2, _roots.get(root_base + 4));
        }
        4 => {
            new_frame.set_locals_w(0, _roots.get(root_base + 2));
            new_frame.set_locals_w(1, _roots.get(root_base + 3));
            new_frame.set_locals_w(2, _roots.get(root_base + 4));
            new_frame.set_locals_w(3, _roots.get(root_base + 5));
        }
        _ => unreachable!(),
    }
    // function.py `Function.funccall` — `new_frame.run(self.name, self.qualname)`
    // → `initialize_as_generator(name, qualname)` / `GeneratorIterator`.
    // Same arm as `_flat_pycall`: transfer the owned `FrameBox`, do not
    // snapshot through `run` / `initialize_as_generator`. Re-read
    // `func` off the live publish the way `_flat_pycall_defaults` does.
    let mut func = _roots.get(root_base);
    if new_frame._is_generator_or_coroutine() {
        pyre_object::with_roots!(func => {
            crate::call::frame_into_generator_for_function(new_frame, func)
        })
    } else {
        pyre_object::with_roots!(func => new_frame.run())
    }
}

/// PyPy-compatible `funccall` helper.
#[inline]
pub fn funccall(func: PyObjectRef, args: &[PyObjectRef]) -> PyObjectRef {
    match funccall_result(func, args) {
        Ok(v) => v,
        Err(e) => {
            crate::call::set_call_error(e);
            pyre_object::PY_NULL
        }
    }
}

/// baseobjspace.py: `space._code_of_sys_exc_info` — the BuiltinCode object
/// backing `sys.exc_info`, captured at sys-module init time so the JIT
/// fast-path in `funccall_valuestack` can recognize this specific call and
/// inline `exc_info_direct` without going through the regular dispatch.
///
/// PyPy stores this on the shared object space. Pyre's process-global slots
/// preserve the same identity across execution contexts and OS threads. The
/// paired `direct_fn` returns the same `(type, value, traceback)` tuple as the
/// regular closure but skips the builtin-call setup.
type ExcInfoDirectFn = fn(&mut crate::pyframe::PyFrame) -> PyObjectRef;
#[majit_macros::prebuilt_static]
static SYS_EXC_INFO_CODE: std::sync::atomic::AtomicPtr<PyObject> =
    std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
majit_gc::oncelock_fn_static!(
    static SYS_EXC_INFO_DIRECT_FN: std::sync::OnceLock<ExcInfoDirectFn>
);

/// Register the BuiltinCode pointer + direct helper for `sys.exc_info`.
///
/// Called once during sys module init (after the builtin is created). The
/// `code` pointer is the BuiltinCode object underlying the `exc_info`
/// builtin function; `direct_fn` is the JIT-direct equivalent of the
/// closure body. `funccall_valuestack` consults both to take the fast path.
pub fn register_sys_exc_info_path(code: PyObjectRef, direct_fn: ExcInfoDirectFn) {
    SYS_EXC_INFO_CODE.store(code, std::sync::atomic::Ordering::Release);
    // Reinitializing the sys module may replace its BuiltinCode object, but
    // every instance is backed by the same `exc_info_direct` symbol. Preserve
    // the object-space-wide helper installed by the first initialization.
    let _ = SYS_EXC_INFO_DIRECT_FN.set(direct_fn);
}

/// The slot is only compared by identity against a function's code and never
/// dereferenced through, so the read is a plain `Relaxed` load of the
/// space-wide attribute (`space._code_of_sys_exc_info`).
#[inline]
pub(crate) fn sys_exc_info_code() -> PyObjectRef {
    SYS_EXC_INFO_CODE.load(std::sync::atomic::Ordering::Relaxed)
}

#[inline]
fn sys_exc_info_direct_fn() -> Option<ExcInfoDirectFn> {
    SYS_EXC_INFO_DIRECT_FN.get().copied()
}

/// function.py `funccall_valuestack` — fast-path call dispatcher.
///
/// Dispatches based on `code.fast_natural_arity`:
/// - nargs == arity (0-4): direct builtin fastcall from stack (no Vec alloc)
/// - (nargs | FLATPYCALL) == arity: _flat_pycall (user code, exact arity)
/// - FLATPYCALL + defaults: _flat_pycall_defaults
/// - Fallback: allocate Vec via peekvalues + generic call path
///
/// `function.py funccall_valuestack` has no loop and no `@jit.unroll_safe`.
/// The PASSTHROUGHARGS1 rest is published inside `funcrun_obj`
/// (`framework.py push_roots` / `pop_roots`).
pub fn funccall_valuestack(
    func: PyObjectRef,
    nargs: usize,
    frame: &mut crate::pyframe::PyFrame,
    dropvalues: usize,
    methodcall: bool,
) -> PyObjectRef {
    // Root the caller before any allocation in this dispatcher.  `_flat_pycall`
    // `space.createframe` is a nursery safepoint; RPython's GC transform then
    // reloads `frame` for the peek/dropvalues that follow.  The raw `&mut`
    // would otherwise name the abandoned copy, so dropvalues would miss the
    // live valuestackdepth and the CALL result push would write past the
    // array.  `OpcodeStepExecutor::call` already holds an outer FrameAnchor
    // for that push; this inner one is what the peek/dropvalues after
    // createframe read through.
    let caller = crate::eval::FrameAnchor::new(frame);
    // `func` is a Copy the caller read before this CALL was recorded; keep
    // it on the shadow stack beside the anchored frame.
    let _entry_roots = pyre_object::gc_roots::push_roots();
    let func = _entry_roots.pin_root(func);
    // `function.py funccall_valuestack` does not register an extra root: the
    // caller frame is already a GC object kept live by `FrameAnchor` and the
    // execution-context chain, and `pyframe_object_custom_trace` visits
    // `locals_cells_stack_w`. Value-stack stores can still leave a young
    // pointer in an old array, so the write barrier runs before anything allocates.
    crate::pyframe::remember_frame_locals(frame);
    // A compiled callee prologue can publish an overflow before control
    // returns to this dispatcher.  The fresh stack check belongs to the
    // Python frame entry (`PyFrame.execute_frame.insert_stack_check_here`),
    // not to every CALL: builtin calls do not create a recursive frame.
    if let Err(e) = crate::stack_check::drain_jit_pending_exception() {
        crate::call::set_call_error(e);
        return pyre_object::PY_NULL;
    }

    let code = unsafe { crate::getcode(func) };

    // function.py:146-150 — JIT direct path for `sys.exc_info()` with no
    // arguments: skip the builtin call entirely and inline the tuple
    // construction. PyPy uses `space._code_of_sys_exc_info`; pyre uses the
    // shared cache populated during sys module init.
    if nargs == 0
        && majit_metainterp::jit::we_are_jitted()
        && std::ptr::eq(code, sys_exc_info_code())
        && let Some(direct_fn) = sys_exc_info_direct_fn()
    {
        let frame = unsafe { &mut *caller.live() };
        frame.dropvalues(dropvalues);
        return direct_fn(frame);
    }

    let fast_natural_arity =
        unsafe { crate::pycode::code_get_fast_natural_arity(code as PyObjectRef) } as usize;

    // function.py:153-199 — the four fast-path arms are an `elif` chain, so an
    // arm whose *outer* test matches consumes the call even when its inner
    // dispatch declines: `function.py:154-184` dispatches only arities 0..=4,
    // and a natural-arity call above that falls out of the whole chain to
    // `make_arguments` below rather than into a later arm.  The exclusivity is
    // load-bearing, not stylistic — `fast_natural_arity` carries FLATPYCALL in
    // its 0x100 bit, so an `nargs` equal to it also satisfies the next arm's
    // `nargs | FLATPYCALL == fast_natural_arity` and would enter `_flat_pycall`
    // with 0x100 more arguments than the callee has local slots.
    let natural_arity_call = nargs == fast_natural_arity;

    // function.py:153-184 — nargs == fast_natural_arity: builtin fast path
    // baseobjspace.py call_valuestack — skip when profiling (c_call/c_return events)
    if natural_arity_call && nargs <= 4 && !frame.get_is_being_profiled() {
        debug_assert!(
            (fast_natural_arity & crate::BuiltinCodeFlags::FLATPYCALL.bits() as usize) == 0,
            "BuiltinCodeFlags::FLATPYCALL.bits() bit set on arity {fast_natural_arity} — not a builtin code"
        );
        // function.py:154-184 — BuiltinCodeN.fastcall_N dispatch.
        // RPython translation keeps the BuiltinCode and each peeked argument
        // live across dropvalues() and the gateway call.  The Python frame
        // slots cease to be roots when dropvalues() clears them, so publish
        // the same live-variable set on pyre's shadow stack before doing so.
        // `function.py Function.funccall_valuestack`: `code.fastcall_N`.
        let result = match nargs {
            0 => {
                let roots = pyre_object::gc_roots::push_roots();
                let base = roots.pin_roots(&[code as PyObjectRef, func]);
                unsafe { &mut *caller.live() }.dropvalues(dropvalues);
                unsafe {
                    crate::gateway::builtin_code_fastcall_0(roots.get(base), roots.get(base + 1))
                }
            }
            1 => {
                let roots = pyre_object::gc_roots::push_roots();
                let base = roots.pin_roots(&[
                    code as PyObjectRef,
                    func,
                    unsafe { &*caller.live() }.peekvalue(0),
                ]);
                unsafe { &mut *caller.live() }.dropvalues(dropvalues);
                unsafe {
                    crate::gateway::builtin_code_fastcall_1(
                        roots.get(base),
                        roots.get(base + 1),
                        roots.get(base + 2),
                    )
                }
            }
            2 => {
                let roots = pyre_object::gc_roots::push_roots();
                let base = roots.pin_roots(&[
                    code as PyObjectRef,
                    func,
                    unsafe { &*caller.live() }.peekvalue(1),
                    unsafe { &*caller.live() }.peekvalue(0),
                ]);
                unsafe { &mut *caller.live() }.dropvalues(dropvalues);
                unsafe {
                    crate::gateway::builtin_code_fastcall_2(
                        roots.get(base),
                        roots.get(base + 1),
                        roots.get(base + 2),
                        roots.get(base + 3),
                    )
                }
            }
            3 => {
                let roots = pyre_object::gc_roots::push_roots();
                let base = roots.pin_roots(&[
                    code as PyObjectRef,
                    func,
                    unsafe { &*caller.live() }.peekvalue(2),
                    unsafe { &*caller.live() }.peekvalue(1),
                    unsafe { &*caller.live() }.peekvalue(0),
                ]);
                unsafe { &mut *caller.live() }.dropvalues(dropvalues);
                unsafe {
                    crate::gateway::builtin_code_fastcall_3(
                        roots.get(base),
                        roots.get(base + 1),
                        roots.get(base + 2),
                        roots.get(base + 3),
                        roots.get(base + 4),
                    )
                }
            }
            4 => {
                let roots = pyre_object::gc_roots::push_roots();
                let base = roots.pin_roots(&[
                    code as PyObjectRef,
                    func,
                    unsafe { &*caller.live() }.peekvalue(3),
                    unsafe { &*caller.live() }.peekvalue(2),
                    unsafe { &*caller.live() }.peekvalue(1),
                    unsafe { &*caller.live() }.peekvalue(0),
                ]);
                unsafe { &mut *caller.live() }.dropvalues(dropvalues);
                unsafe {
                    crate::gateway::builtin_code_fastcall_4(
                        roots.get(base),
                        roots.get(base + 1),
                        roots.get(base + 2),
                        roots.get(base + 3),
                        roots.get(base + 4),
                        roots.get(base + 5),
                    )
                }
            }
            _ => unreachable!(),
        };
        return match result {
            Ok(v) => v,
            Err(e) => {
                crate::call::set_call_error(e);
                pyre_object::PY_NULL
            }
        };
    }

    // function.py:185-187 — (nargs | FLATPYCALL) == fast_natural_arity
    if !natural_arity_call
        && (nargs | crate::BuiltinCodeFlags::FLATPYCALL.bits() as usize) == fast_natural_arity
    {
        return _flat_pycall(
            func,
            code,
            nargs,
            unsafe { &mut *caller.live() },
            dropvalues,
        );
    }

    // function.py:188-193 — FLATPYCALL bit set + nargs within defaults range
    if !natural_arity_call
        && (fast_natural_arity & crate::BuiltinCodeFlags::FLATPYCALL.bits() as usize) != 0
    {
        let natural_arity = fast_natural_arity & 0xff;
        if nargs < natural_arity {
            let defs = unsafe { crate::function_get_defaults(func) };
            let defs_len = unsafe { function_list_len(defs) };
            if nargs >= natural_arity.saturating_sub(defs_len) {
                return _flat_pycall_defaults(
                    func,
                    code,
                    nargs,
                    unsafe { &mut *caller.live() },
                    defs,
                    natural_arity - nargs,
                    dropvalues,
                );
            }
        }
    }

    // function.py:194-199 — PASSTHROUGHARGS1 dispatch.
    // BuiltinCodePassThroughArguments1.funcrun_obj calls
    // `self.func__args__(space, w_obj, args)` with the receiver separate
    // from the Arguments rest. It prepends the receiver only on
    // DescrMismatch (`args.prepend(w_obj)`). Pyre's BuiltinCodeFn takes a
    // flat slice, so the peek/Arguments split is structural — the closure
    // sees `[w_obj, ...rest]`.
    if !natural_arity_call
        && fast_natural_arity == crate::BuiltinCodeFlags::PASSTHROUGHARGS1.bits() as usize
        && nargs >= 1
    {
        // Two `pin_root` calls, not `pin_roots(&[code, w_obj])`: that
        // temporary array lowers as `newlist` and the annotator then casts
        // the list to RootScope. `make_arguments` and `dropvalues` do not
        // allocate, and `funcrun_obj` publishes the rest before its first
        // collecting call, so the argument array needs no loop here
        // (`function.py funccall_valuestack` has none; a pin loop in this
        // graph is `loop-without-unroll_safe` under `access_directly`).
        let pair_base = pyre_object::gc_roots::shadow_stack_len();
        let _ = _entry_roots.pin_root(code as PyObjectRef);
        let _ = _entry_roots.pin_root(unsafe { &*caller.live() }.peekvalue(nargs - 1));
        let args = match unsafe { &*caller.live() }.make_arguments(nargs - 1, false, func) {
            Ok(args) => args,
            Err(e) => {
                crate::call::set_call_error(e);
                return pyre_object::PY_NULL;
            }
        };
        let code = _entry_roots.get(pair_base);
        let w_obj = _entry_roots.get(pair_base + 1);
        unsafe { &mut *caller.live() }.dropvalues(dropvalues);
        return crate::gateway::BuiltinCodePassThroughArguments1::funcrun_obj(
            code,
            w_obj,
            args.arguments_w_gc,
        );
    }

    // function.py:201-203 — fallback: build Arguments via make_arguments
    // (carries methodcall + w_function for diagnostics) and dispatch through
    // Function.call_args (`getcode().funcrun`).
    // HOPELESS builtins (`make_builtin_function`, arity 0x400) always land
    // here because `nargs == 0x400` never matches `fastcall_N`.
    let _roots = pyre_object::gc_roots::push_roots();
    let root_base = _roots.base();
    let _ = _roots.pin_root(func);
    let args =
        match unsafe { &*caller.live() }.make_arguments(nargs, methodcall, _roots.get(root_base)) {
            Ok(args) => args,
            Err(e) => {
                crate::call::set_call_error(e);
                return pyre_object::PY_NULL;
            }
        };
    unsafe { &mut *caller.live() }.dropvalues(dropvalues);
    match crate::call::function_call_args(_roots.get(root_base), &args) {
        Ok(v) => v,
        Err(e) => {
            crate::call::set_call_error(e);
            pyre_object::PY_NULL
        }
    }
}

/// function.py `_flat_pycall` — create frame directly from stack.
///
/// For user functions with exact arity match (no defaults needed).
/// Copies args from caller's value stack into the new frame's locals
/// without intermediate Vec allocation.
/// `function.py _flat_pycall` is `@jit.unroll_safe`.
#[majit_macros::unroll_safe]
fn _flat_pycall(
    mut func: PyObjectRef,
    code: PyObjectRef,
    nargs: usize,
    frame: &mut crate::pyframe::PyFrame,
    dropvalues: usize,
) -> PyObjectRef {
    let caller = crate::eval::FrameAnchor::new(frame);
    // The frame is re-anchored here so reads after `createframe` go through
    // `caller.live()`. `function.py _flat_pycall` copies positional arguments
    // off the caller value stack after `space.createframe`.
    let w_globals = unsafe { function_get_globals_obj(func) };
    let closure = unsafe { function_get_closure(func) };

    // function.py `_flat_pycall` — createframe(code, w_func_globals, self)
    // FrameBox: the callee runs through the JIT, so it must be a
    // header-bearing heap frame (write barrier reads a valid header at
    // frame - GC_HEADER_SIZE) rather than a bare interpreter-stack frame.
    // `shadowstack.py` `push_roots` / `pop_roots` across `FrameBox::new`.
    let mut new_frame = match pyre_object::with_roots!(func => {
        let inner = match crate::pyframe::PyFrame::try_createframe(
            code as *const (),
            w_globals,
            crate::call::getexecutioncontext(),
            closure as PyObjectRef,
            crate::pyframe::FrameLocalsArrayAllocation::NurseryGc,
        ) {
            Ok(f) => f,
            Err(e) => {
                crate::call::set_call_error(e);
                return pyre_object::PY_NULL;
            }
        };
        crate::pyframe::FrameBox::new(inner)
    }) {
        Ok(f) => f,
        Err(e) => {
            crate::call::set_call_error(e);
            return pyre_object::PY_NULL;
        }
    };

    // createframe is a nursery safepoint.  RPython reloads `frame` here via
    // the GC transform; read the forwarded caller for peekvalue / dropvalues
    // so those writes land on the live valuestackdepth.
    let frame = unsafe { &mut *caller.live() };
    // function.py `_flat_pycall` — `locals_cells_stack_w[i] = peekvalue(...)`
    // peekvalue(nargs-1-i) gives bottom-to-top order (matching local slot order)
    for i in 0..nargs {
        new_frame.set_locals_w(i, frame.peekvalue(nargs - 1 - i));
    }
    let frame = unsafe { &mut *caller.live() };
    frame.dropvalues(dropvalues);

    // function.py `_flat_pycall` — return new_frame.run(self.name, self.qualname)
    // Generator/coroutine: wrap the frame in a generator object and hand it
    // ownership (no execution). The callee `FrameBox` keeps a GC frame live
    // through `OwnerRootGuard`; `pyframe_object_custom_trace` visits its
    // locals array, so eval does not register that slot again.
    if new_frame._is_generator_or_coroutine() {
        match crate::call::frame_into_generator_for_function(new_frame, func) {
            Ok(v) => v,
            Err(e) => {
                crate::call::set_call_error(e);
                pyre_object::PY_NULL
            }
        }
    } else {
        match new_frame.run() {
            Ok(v) => v,
            Err(e) => {
                crate::call::set_call_error(e);
                pyre_object::PY_NULL
            }
        }
    }
}

/// function.py `_flat_pycall_defaults` — flat call with defaults.
///
/// Same as `_flat_pycall` but also fills missing positional args from
/// `self.defs_w[ndefs - defs_to_load ..]`.
/// `defs` is the `defs_w?[*]` list (`funccall_valuestack` already checked
/// the live length against `natural_arity`).
/// `function.py _flat_pycall_defaults` is `@jit.unroll_safe`.
#[majit_macros::unroll_safe]
fn _flat_pycall_defaults(
    func: PyObjectRef,
    code: PyObjectRef,
    nargs: usize,
    frame: &mut crate::pyframe::PyFrame,
    defs: *mut FixedObjectArray,
    defs_to_load: usize,
    dropvalues: usize,
) -> PyObjectRef {
    let caller = crate::eval::FrameAnchor::new(frame);
    // The frame is re-anchored here so reads after `createframe` go through
    // `caller.live()`. Positional stack entries are copied only after the
    // callee allocation returns. Normalizing a published root is a safepoint,
    // so every call input goes out in one publish and is read back from its
    // slot before use.
    //
    // Free-function `pin_roots`: `_roots.publish(&[func, code, defs])`
    // lowers the temporary array as `newlist` and the annotator then casts
    // that list to RootScope, which skips `funccall_valuestack` and leaves
    // `funcrun_obj`'s Vec argument typed Ref.
    let _roots = pyre_object::gc_roots::push_roots();
    let inputs_base = pyre_object::gc_roots::pin_roots(&[func, code, defs as PyObjectRef]);
    let func = _roots.get(inputs_base);
    let code = _roots.get(inputs_base + 1);
    let defs_idx = inputs_base + 2;
    let w_globals = unsafe { function_get_globals_obj(func) };
    let closure = unsafe { function_get_closure(func) };

    // FrameBox: header-bearing heap frame for the JIT write barrier.
    let inner = match crate::pyframe::PyFrame::try_createframe(
        code as *const (),
        w_globals,
        crate::call::getexecutioncontext(),
        closure as PyObjectRef,
        crate::pyframe::FrameLocalsArrayAllocation::NurseryGc,
    ) {
        Ok(f) => f,
        Err(e) => {
            crate::call::set_call_error(e);
            return pyre_object::PY_NULL;
        }
    };
    let mut new_frame = match crate::pyframe::FrameBox::new(inner) {
        Ok(f) => f,
        Err(e) => {
            crate::call::set_call_error(e);
            return pyre_object::PY_NULL;
        }
    };

    // createframe is a nursery safepoint; reload the caller the way the GC
    // transform reloads `frame` after `space.createframe` in
    // `function.py _flat_pycall_defaults`.
    let frame = unsafe { &mut *caller.live() };
    // function.py `_flat_pycall_defaults` — `locals_cells_stack_w[i] = peekvalue(...)`
    for i in 0..nargs {
        new_frame.set_locals_w(i, frame.peekvalue(nargs - 1 - i));
    }

    // function.py `_flat_pycall_defaults` — remaining slots from `self.defs_w`
    let defs = pyre_object::gc_roots::shadow_stack_get(defs_idx) as *mut FixedObjectArray;
    let ndefs = unsafe { function_list_len(defs) };
    if ndefs > 0 {
        let start = ndefs - defs_to_load;
        let mut i = nargs;
        for j in start..ndefs {
            new_frame.set_locals_w(i, unsafe { function_list_getitem(defs, j) });
            i += 1;
        }
    }

    let frame = unsafe { &mut *caller.live() };
    frame.dropvalues(dropvalues);

    // function.py `_flat_pycall_defaults` — return new_frame.run.
    // Same callee root as `_flat_pycall`: `FrameBox`'s `OwnerRootGuard`.
    // `shadowstack.py` `push_roots` / `pop_roots`: reload after `FrameBox::new`.
    if new_frame._is_generator_or_coroutine() {
        let func = _roots.get(inputs_base);
        match crate::call::frame_into_generator_for_function(new_frame, func) {
            Ok(v) => v,
            Err(e) => {
                crate::call::set_call_error(e);
                pyre_object::PY_NULL
            }
        }
    } else {
        match new_frame.run() {
            Ok(v) => v,
            Err(e) => {
                crate::call::set_call_error(e);
                pyre_object::PY_NULL
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_unique_id_matches_pypy_storage_and_codepoint_rules() {
        crate::test_hooks::install_hash_hook();

        let ascii = pyre_object::unicodeobject::w_str_new_managed("ascii");
        let ascii_uid = immutable_unique_id(ascii).expect("exact str has a unique id");
        let storage = unsafe { pyre_object::unicodeobject::w_str_storage(ascii) };
        assert_eq!(
            unsafe { pyre_object::intobject::w_int_get_value(ascii_uid) },
            pyre_object::gc_hook::gc_id(storage as usize) as i64 + IDTAG_ALT_UID
        );

        // The branch is based on `_len()`, so one non-ASCII code point uses
        // the value-derived special id even though UTF-8 encodes it in bytes.
        let one = pyre_object::unicodeobject::w_str_new_managed("é");
        let one_uid = immutable_unique_id(one).expect("exact str has a unique id");
        assert_eq!(
            unsafe { pyre_object::intobject::w_int_get_value(one_uid) },
            (!(0xe9_i64) << IDTAG_SHIFT) + IDTAG_SPECIAL
        );
    }

    #[test]
    fn from_mutate_field_name_round_trips_every_slot() {
        crate::test_hooks::install_hash_hook();
        let raw_code = 0xDEAD_BEEF as *const ();
        let w_code = crate::w_code_new(raw_code).unwrap();
        let w_globals = pyre_object::w_module_dict_new();
        let obj = function_new(w_code as *const (), "myfunc".to_string(), w_globals);
        let names = [
            (QuasiImmutSlot::Code, "mutate_code"),
            (QuasiImmutSlot::WFuncGlobalsObj, "mutate_w_func_globals_obj"),
            (QuasiImmutSlot::Closure, "mutate_closure"),
            (QuasiImmutSlot::DefsW, "mutate_defs_w"),
            (QuasiImmutSlot::Name, "mutate_name"),
            (QuasiImmutSlot::WQualname, "mutate_w_qualname"),
            (QuasiImmutSlot::WObjclass, "mutate_w_objclass"),
            (QuasiImmutSlot::WTextSignature, "mutate_w_text_signature"),
            (QuasiImmutSlot::WKwDefs, "mutate_w_kw_defs"),
        ];
        assert_eq!(names.len(), QuasiImmutSlot::ALL.len());
        unsafe {
            let f = &*(obj as *const Function);
            for (slot, name) in names {
                assert_eq!(QuasiImmutSlot::from_mutate_field_name(name), slot);
                let word = match slot {
                    QuasiImmutSlot::Code => std::ptr::addr_of!(f.mutate_code),
                    QuasiImmutSlot::WFuncGlobalsObj => {
                        std::ptr::addr_of!(f.mutate_w_func_globals_obj)
                    }
                    QuasiImmutSlot::Closure => std::ptr::addr_of!(f.mutate_closure),
                    QuasiImmutSlot::DefsW => std::ptr::addr_of!(f.mutate_defs_w),
                    QuasiImmutSlot::Name => std::ptr::addr_of!(f.mutate_name),
                    QuasiImmutSlot::WQualname => std::ptr::addr_of!(f.mutate_w_qualname),
                    QuasiImmutSlot::WObjclass => std::ptr::addr_of!(f.mutate_w_objclass),
                    QuasiImmutSlot::WTextSignature => {
                        std::ptr::addr_of!(f.mutate_w_text_signature)
                    }
                    QuasiImmutSlot::WKwDefs => std::ptr::addr_of!(f.mutate_w_kw_defs),
                };
                let offset = word as usize - (f as *const Function as usize);
                assert_eq!(offset, function_mutate_field_offset(slot), "{name}");
                let _ = f.mutate_field(slot);
            }
        }
    }

    #[test]
    fn test_function_create() {
        crate::test_hooks::install_hash_hook();
        // Function.code now stores a Code-level wrapper (PyCode).
        let raw_code = 0xDEAD_BEEF as *const ();
        let w_code = crate::w_code_new(raw_code).unwrap();
        let w_globals = pyre_object::w_module_dict_new();
        let obj = function_new(w_code as *const (), "myfunc".to_string(), w_globals);
        unsafe {
            assert!(is_function(obj));
            assert!(!is_int(obj));
            assert_eq!(function_get_code(obj), w_code as *const ());
            assert_eq!(function_get_name(obj), "myfunc");
            assert_eq!(function_get_globals_obj(obj), w_globals);
            assert!(function_get_closure(obj).is_null());
        }
    }

    #[test]
    fn function_qualname_getter_preserves_the_stored_object() {
        crate::test_hooks::install_hash_hook();
        let raw_code = 0xDEAD_BEEF as *const ();
        let w_code = crate::w_code_new(raw_code).unwrap();
        let w_globals = pyre_object::w_module_dict_new();
        let obj = function_new(w_code as *const (), "myfunc".to_string(), w_globals);
        let w_qualname = pyre_object::w_str_new("pkg.myfunc");

        unsafe {
            function_set_qualname(obj, w_qualname);
            assert_eq!(function_get_qualname_obj(obj), w_qualname);
            assert_eq!(function_get_qualname_obj(obj), w_qualname);
        }
    }

    #[test]
    fn function_name_getter_preserves_the_stored_object() {
        crate::test_hooks::install_hash_hook();
        let raw_code = 0xDEAD_BEEF as *const ();
        let w_code = crate::w_code_new(raw_code).unwrap();
        let w_globals = pyre_object::w_module_dict_new();
        let obj = function_new(w_code as *const (), "myfunc".to_string(), w_globals);
        let w_name = pyre_object::w_str_new("renamed");

        unsafe {
            function_set_func_name(obj, w_name);
            assert_eq!(function_get_name_obj(obj), w_name);
            assert_eq!(function_get_name_obj(obj), w_name);
            assert_eq!(function_get_name(obj), "renamed");
            assert_eq!(
                (*(obj as *const Function)).name,
                pyre_object::unicodeobject::w_str_storage(w_name)
            );
        }
    }

    #[test]
    fn function_name_slot_is_header_bearing_str() {
        crate::test_hooks::install_hash_hook();
        let w_code = crate::w_code_new(0xDEAD_BEEF as *const ()).unwrap();
        let w_globals = pyre_object::w_module_dict_new();
        let obj = function_new(w_code as *const (), "myfunc".to_string(), w_globals);
        unsafe {
            let name = (*(obj as *const Function)).name;
            assert!(!name.is_null());
            let hdr = majit_gc::header::header_of(name as usize);
            assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_NO_HEAP_PTRS));
            assert!((*hdr).has_flag(majit_gc::GcFlags::GCFLAG_TRACK_YOUNG_PTRS));
            assert_eq!(function_get_name(obj), "myfunc");
        }
    }

    #[test]
    fn test_function_field_offsets() {
        assert_eq!(FUNCTION_CODE_OFFSET, 16); // after PyObject { ob_type(8) + w_class(8) }
        assert_eq!(FUNCTION_NAME_OFFSET, 32); // after code(8) + can_change_code(1) + padding(7)
        assert_eq!(FUNCTION_W_NAME_OFFSET, 40); // after name
        assert_eq!(FUNCTION_CLOSURE_OFFSET, 48); // after w_name
    }

    /// Guard against drift between the constant colocated with
    /// `Function` and the id that `pyre-jit/src/eval.rs` asserts at
    /// JitDriver init. Mirror of the W_INT/W_FLOAT/BuiltinCode
    /// trip-wire tests.
    #[test]
    fn function_gc_type_id_matches_descr() {
        assert_eq!(FUNCTION_GC_TYPE_ID, 14);
        assert_eq!(
            <Function as pyre_object::lltype::GcType>::type_id(),
            FUNCTION_GC_TYPE_ID
        );
        assert_eq!(
            <Function as pyre_object::lltype::GcType>::SIZE,
            std::mem::size_of::<Function>()
        );
    }

    /// `argument.py ArgErrTooManyMethod.getmsg` is reached from
    /// `function.py funccall_valuestack` via `pyframe.py make_arguments`
    /// storing `methodcall` on `Arguments`. A bound-method arity error
    /// whose first parameter is not named `self` appends the forgotten-self
    /// hint; a matching `self` parameter, and a plain function call, do not.
    #[test]
    fn funccall_valuestack_methodcall_arity_error_carries_self_hint() {
        crate::test_hooks::install_hash_hook();
        let source = "\
class A:
    def f0():
        pass
    def f1(x):
        pass
    def fself(self):
        pass
def g0():
    pass
try:
    A().f0()
except TypeError as e:
    r_f0 = str(e)
try:
    A().f1(1)
except TypeError as e:
    r_f1 = str(e)
try:
    A().fself(1)
except TypeError as e:
    r_fself = str(e)
try:
    g0(1)
except TypeError as e:
    r_g0 = str(e)
";
        let code = crate::compile_exec(source).expect("compile");
        let mut frame = crate::pyframe::PyFrame::new(code).expect("frame allocation");
        frame.execute_frame(None).expect("methodcall arity snippet");
        let w_globals = frame.get_w_globals();
        let get = |name: &str| {
            let value = unsafe { pyre_object::w_dict_getitem_str(w_globals, name) }.expect(name);
            unsafe { pyre_object::w_str_get_wtf8(value) }
                .as_str()
                .expect(name)
                .to_string()
        };
        let r_f0 = get("r_f0");
        let r_f1 = get("r_f1");
        let r_fself = get("r_fself");
        let r_g0 = get("r_g0");
        assert!(
            r_f0.contains("Did you forget 'self' in the function definition?"),
            "f0: {r_f0}"
        );
        assert!(
            r_f1.contains("Did you forget 'self' in the function definition?"),
            "f1: {r_f1}"
        );
        assert!(
            !r_fself.contains("Did you forget 'self'"),
            "fself: {r_fself}"
        );
        assert!(!r_g0.contains("Did you forget 'self'"), "g0: {r_g0}");
        assert_eq!(
            r_f0,
            "A.f0() takes 0 positional arguments but 1 was given. Did you forget 'self' in the function definition?"
        );
        assert_eq!(
            r_f1,
            "A.f1() takes 1 positional argument but 2 were given. Did you forget 'self' in the function definition?"
        );
        assert_eq!(
            r_fself,
            "A.fself() takes 1 positional argument but 2 were given"
        );
        assert_eq!(r_g0, "g0() takes 0 positional arguments but 1 was given");
    }

    /// `callmethod.py CALL_METHOD_KW` stores `Arguments.methodcall`;
    /// `argument.py ArgErrTooManyMethod.getmsg` appends the forgotten-self
    /// hint on that keyword path. A bound-method object plus keywords, and a
    /// first parameter already named `self`, do not.
    #[test]
    fn call_kw_methodcall_arity_error_carries_self_hint() {
        crate::test_hooks::install_hash_hook();
        let source = "\
class A:
    def g(a, *, k):
        pass
    def gself(self, *, k):
        pass
m = A().g
try:
    A().g(1, k=2)
except TypeError as e:
    r_call_kw_self = str(e)
try:
    m(1, k=2)
except TypeError as e:
    r_bound_kw = str(e)
try:
    A().gself(1, k=2)
except TypeError as e:
    r_self_named = str(e)
";
        let code = crate::compile_exec(source).expect("compile");
        let mut frame = crate::pyframe::PyFrame::new(code).expect("frame allocation");
        frame
            .execute_frame(None)
            .expect("CALL_KW methodcall arity snippet");
        let w_globals = frame.get_w_globals();
        let get = |name: &str| {
            let value = unsafe { pyre_object::w_dict_getitem_str(w_globals, name) }.expect(name);
            unsafe { pyre_object::w_str_get_wtf8(value) }
                .as_str()
                .expect(name)
                .to_string()
        };
        let r_call_kw_self = get("r_call_kw_self");
        let r_bound_kw = get("r_bound_kw");
        let r_self_named = get("r_self_named");
        assert_eq!(
            r_call_kw_self,
            "A.g() takes 1 positional argument but 2 positional arguments (and 1 keyword-only argument) were given. Did you forget 'self' in the function definition?"
        );
        assert_eq!(
            r_bound_kw,
            "A.g() takes 1 positional argument but 2 positional arguments (and 1 keyword-only argument) were given"
        );
        assert!(
            !r_self_named.contains("Did you forget 'self'"),
            "gself: {r_self_named}"
        );
    }

    /// `FUNCTION_GC_PTR_OFFSETS` must list every inline
    /// `PyObjectRef`-shaped field the GC traces (`code` is `*const ()`
    /// but points at a `[ob: PyObject, ...]`-prefixed Code object so
    /// the walker can interpret it as a typed reference). If a new GC
    /// field is added to `Function` (or one of these fields is removed)
    /// the array has to follow — this test makes the change a
    /// compile-time failure rather than a silent traversal gap.
    #[test]
    fn function_gc_ptr_offsets_cover_inline_pyobjectref_fields() {
        assert_eq!(
            FUNCTION_GC_PTR_OFFSETS,
            [
                std::mem::offset_of!(Function, code),
                std::mem::offset_of!(Function, name),
                std::mem::offset_of!(Function, w_name),
                std::mem::offset_of!(Function, closure),
                std::mem::offset_of!(Function, defs_w),
                std::mem::offset_of!(Function, w_kw_defs),
                std::mem::offset_of!(Function, w_module),
                std::mem::offset_of!(Function, w_func_globals_obj),
                std::mem::offset_of!(Function, w_builtins),
                std::mem::offset_of!(Function, w_ann),
                std::mem::offset_of!(Function, w_annotate),
                std::mem::offset_of!(Function, w_func_dict),
                std::mem::offset_of!(Function, w_typeparams),
                std::mem::offset_of!(Function, w_doc),
                std::mem::offset_of!(Function, w_qualname),
                std::mem::offset_of!(Function, w_objclass),
                std::mem::offset_of!(Function, w_text_signature),
                std::mem::offset_of!(Function, w_moduleobj),
                std::mem::offset_of!(Function, lifeline),
            ]
        );
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__function.rs"
    ));
}
