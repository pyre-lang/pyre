//! Built-in function objects.
#![allow(non_camel_case_types)]
//!
//! A `BuiltinCode` wraps a Rust function pointer that implements
//! a Python builtin like `print`, `len`, etc.

use std::borrow::Cow;

use pyre_object::pyobject::*;
use rustpython_wtf8::Wtf8;

/// pypy/interpreter/gateway.py `class SignatureBuilder`.
///
/// ```python
/// class SignatureBuilder(object):
///     def __init__(self, ...):
///         ...
///         self.posonlyargcount = 0
///         self.kwonlystartindex = -1
///
///     def append(self, argname):
///         self.argnames.append(argname)
///
///     def marker_posonly(self):
///         assert self.posonlyargcount == 0
///         assert self.kwonlystartindex == -1
///         self.posonlyargcount = len(self.argnames)
///
///     def marker_kwonly(self):
///         assert self.kwonlystartindex == -1
///         self.kwonlystartindex = len(self.argnames)
///
///     def signature(self):
///         if self.kwonlystartindex == -1:
///             kwonlyargcount = 0
///         else:
///             kwonlyargcount = len(self.argnames) - self.kwonlystartindex
///         return Signature(self.argnames,
///                          self.varargname, self.kwargname,
///                          kwonlyargcount, self.posonlyargcount)
/// ```
///
/// Pyre carries `kwonlystartindex` rather than `kwonlyargcount`
/// directly so the marker-driven build (`marker_kwonly()` records
/// where the kw-only tail starts; `signature()` derives the count at
/// build time) matches PyPy 1:1.  The `-1` sentinel encodes "no
/// `marker_kwonly` call seen yet".
#[derive(Debug, Clone)]
pub struct SignatureBuilder {
    pub name: &'static str,
    pub argnames: Vec<&'static str>,
    pub varargname: Option<&'static str>,
    pub kwargname: Option<&'static str>,
    pub posonlyargcount: usize,
    pub kwonlystartindex: isize,
}

impl Default for SignatureBuilder {
    fn default() -> Self {
        Self {
            name: "",
            argnames: Vec::new(),
            varargname: None,
            kwargname: None,
            posonlyargcount: 0,
            kwonlystartindex: -1,
        }
    }
}

impl SignatureBuilder {
    /// gateway.py `append`.
    pub fn append(&mut self, argname: &'static str) {
        self.argnames.push(argname);
    }

    /// gateway.py `marker_posonly`.  PyPy asserts the marker is
    /// emitted at most once and before `marker_kwonly`.
    pub fn marker_posonly(&mut self) {
        assert!(self.posonlyargcount == 0);
        assert!(self.kwonlystartindex == -1);
        self.posonlyargcount = self.argnames.len();
    }

    /// gateway.py `marker_kwonly`.  PyPy asserts the marker is
    /// emitted at most once.
    pub fn marker_kwonly(&mut self) {
        assert!(self.kwonlystartindex == -1);
        self.kwonlystartindex = self.argnames.len() as isize;
    }

    /// gateway.py `signature`.  Derives `kwonlyargcount` from
    /// the argname list length minus the `marker_kwonly` index, or 0
    /// if the marker never fired.
    pub fn signature(&self) -> Signature {
        let kwonlyargcount = if self.kwonlystartindex == -1 {
            0
        } else {
            self.argnames.len() - self.kwonlystartindex as usize
        };
        // `Signature.__init__` owns the names. Builder inputs are
        // builtin literals, so they stay `Cow::Borrowed`.
        Signature {
            argnames: self.argnames.iter().copied().map(Cow::Borrowed).collect(),
            varargname: self.varargname.map(Cow::Borrowed),
            kwargname: self.kwargname.map(Cow::Borrowed),
            kwonlyargcount,
            posonlyargcount: self.posonlyargcount,
        }
    }
}

/// pypy/interpreter/signature.py `class Signature`.
///
/// ```python
/// class Signature(object):
///     _immutable_ = True
///     _immutable_fields_ = ["argnames[*]"]
///     __slots__ = ("argnames", "posonlyargcount", "kwonlyargcount",
///                  "varargname", "kwargname")
/// ```
///
/// `argnames` contains both the positional-only and the positional
/// arguments; the count of positional-only arguments is
/// `posonlyargcount`.  Keyword-only argument names live at the tail
/// of `argnames` and are counted by `kwonlyargcount`.
///
/// `Signature.__init__` owns `argnames`, `varargname`, and `kwargname`.
/// `Signature::new` borrows builtin literals (`Cow::Borrowed`).
/// `pycode.py` `make_signature` owns names taken from `co_varnames`
/// (`Cow::Owned`) and `PyCode.__init__` stores that value on
/// `PyCode._signature`.
#[derive(Debug, Clone, PartialEq)]
pub struct Signature {
    pub argnames: Vec<Cow<'static, str>>,
    pub varargname: Option<Cow<'static, str>>,
    pub kwargname: Option<Cow<'static, str>>,
    pub posonlyargcount: usize,
    pub kwonlyargcount: usize,
}

/// Host box stored in `PyCode._signature` is `Box::into_raw` memory, not
/// a GC object. `rclass.py` `getgcflavor` / `classdesc.py`
/// `ClassDesc.get_param` read `_alloc_flavor_`.
#[doc(hidden)]
#[allow(non_upper_case_globals)]
pub const _alloc_flavor_Signature: &str = "raw";

impl Signature {
    /// `signature.py` `Signature.__init__`.
    ///
    /// The parameters stay `&'static str` so each builtin `Signature::new`
    /// call site is unchanged. The stored names are `Cow::Borrowed`.
    pub fn new(
        argnames: Vec<&'static str>,
        varargname: Option<&'static str>,
        kwargname: Option<&'static str>,
        kwonlyargcount: usize,
        posonlyargcount: usize,
    ) -> Self {
        Self {
            argnames: argnames.into_iter().map(Cow::Borrowed).collect(),
            varargname: varargname.map(Cow::Borrowed),
            kwargname: kwargname.map(Cow::Borrowed),
            posonlyargcount,
            kwonlyargcount,
        }
    }

    /// pypy/interpreter/signature.py `find_argname`:
    /// ```python
    /// @jit.elidable
    /// def find_argname(self, name):
    ///     try:
    ///         return self.argnames.index(name)
    ///     except ValueError:
    ///         pass
    ///     return -1
    /// ```
    #[majit_macros::elidable]
    pub fn find_argname(&self, name: &str) -> isize {
        for (i, arg) in self.argnames.iter().enumerate() {
            if arg.as_ref() == name {
                return i as isize;
            }
        }
        -1
    }

    /// pypy/interpreter/signature.py `find_w_argname`:
    /// ```python
    /// @jit.elidable
    /// def find_w_argname(self, w_name):
    ///     for i, name in enumerate(self.argnames):
    ///         if w_name.eq_unwrapped(name):
    ///             return i
    ///     return -1
    /// ```
    ///
    /// `w_name.eq_unwrapped(name)` compares the wrapped string with a
    /// raw `&str`; pyre delegates to `find_argname` after unwrapping the
    /// PyObject via `w_str_get_value`.  Non-string `w_name` returns `-1`
    /// (matches PyPy's RPython unwrap-or-fail semantics for strings).
    #[majit_macros::elidable]
    pub fn find_w_argname(&self, w_name: PyObjectRef) -> isize {
        if w_name.is_null() {
            return -1;
        }
        unsafe {
            if !pyre_object::is_str(w_name) {
                return -1;
            }
            // A lone surrogate matches no `&str` parameter name.
            let Some(name) = pyre_object::w_str_get_value_opt(w_name) else {
                return -1;
            };
            self.find_argname(name)
        }
    }

    /// One-word ABI of `signature.argnames[i]`
    /// (`signature.py` `_immutable_fields_ = ["argnames[*]"]`).
    ///
    /// Host `Vec<Cow<str>>::index` is two words per element, so the
    /// look-inside kwonly loop cannot read it as `getarrayitem`. This
    /// elidable only forwards to `unicodeobject::prebuilt_str_storage`
    /// (`BaseLLStringRepr.convert_const`); the result is the immortal
    /// rstr `STR` the trace already uses for a `&str` key.
    #[majit_macros::elidable]
    pub fn argname_at(&self, index: usize) -> *mut pyre_object::unicodeobject::UnicodeValueStorage {
        pyre_object::unicodeobject::prebuilt_str_storage(self.argnames[index].as_ref())
    }

    /// pypy/interpreter/signature.py `num_argnames`:
    /// ```python
    /// def num_argnames(self):
    ///     return len(self.argnames) - self.kwonlyargcount
    /// ```
    pub fn num_argnames(&self) -> usize {
        self.argnames.len() - self.kwonlyargcount
    }

    /// pypy/interpreter/signature.py `num_posonlyargnames`:
    /// ```python
    /// def num_posonlyargnames(self):
    ///     return self.posonlyargcount
    /// ```
    pub fn num_posonlyargnames(&self) -> usize {
        self.posonlyargcount
    }

    /// pypy/interpreter/signature.py `num_kwonlyargnames`:
    /// ```python
    /// def num_kwonlyargnames(self):
    ///     return self.kwonlyargcount
    /// ```
    pub fn num_kwonlyargnames(&self) -> usize {
        self.kwonlyargcount
    }

    /// pypy/interpreter/signature.py `has_vararg`:
    /// ```python
    /// def has_vararg(self):
    ///     return self.varargname is not None
    /// ```
    ///
    /// Host `Option<Cow<str>>` is a 24-byte niche (`None` =
    /// `usize::MAX - 1`), not a null pointer. A `match` on the field
    /// keeps `Discriminant` on the field place so the translator emits
    /// `GETFIELD_RAW_I` of the first word plus the host-tag decode
    /// (`operation.rs` Cow-option arm). A constant `_immutable_`
    /// Signature then folds the same way PyPy's `is not None` does.
    /// `is_some()` residualizes as `is_some__spec_Cow` and never sees
    /// that field.
    pub fn has_vararg(&self) -> bool {
        match &self.varargname {
            Some(_) => true,
            None => false,
        }
    }

    /// pypy/interpreter/signature.py `has_kwarg`:
    /// ```python
    /// def has_kwarg(self):
    ///     return self.kwargname is not None
    /// ```
    pub fn has_kwarg(&self) -> bool {
        match &self.kwargname {
            Some(_) => true,
            None => false,
        }
    }

    /// pypy/interpreter/signature.py `scope_length`:
    /// ```python
    /// def scope_length(self):
    ///     scopelen = len(self.argnames)
    ///     scopelen += self.has_vararg()
    ///     scopelen += self.has_kwarg()
    ///     return scopelen
    /// ```
    pub fn scope_length(&self) -> usize {
        let mut scopelen = self.argnames.len();
        if self.has_vararg() {
            scopelen += 1;
        }
        if self.has_kwarg() {
            scopelen += 1;
        }
        scopelen
    }
}

impl Signature {
    /// pypy/interpreter/signature.py `getallvarnames`:
    /// ```python
    /// def getallvarnames(self):
    ///     argnames = self.argnames
    ///     if self.varargname is not None:
    ///         argnames = argnames + [self.varargname]
    ///     if self.kwargname is not None:
    ///         argnames = argnames + [self.kwargname]
    ///     return argnames
    /// ```
    pub fn getallvarnames(&self) -> Vec<&str> {
        let mut argnames = Vec::with_capacity(self.scope_length());
        for name in &self.argnames {
            argnames.push(name.as_ref());
        }
        if let Some(name) = self.varargname.as_deref() {
            argnames.push(name);
        }
        if let Some(name) = self.kwargname.as_deref() {
            argnames.push(name);
        }
        argnames
    }
}

#[derive(Debug, Clone)]
pub struct Unwrapper;

impl Unwrapper {
    pub fn unwrap(&self, _space: PyObjectRef, _value: PyObjectRef) -> PyObjectRef {
        let _ = (_space, _value);
        std::ptr::null_mut()
    }
}

#[derive(Debug, Clone)]
pub struct UnwrapSpecRecipe {
    pub miniglobals: Vec<PyObjectRef>,
}

impl UnwrapSpecRecipe {
    pub fn dispatch<T>(&self, _el: T, _args: &mut Vec<PyObjectRef>) {
        let _ = (&self.miniglobals, _el, _args);
    }

    pub fn apply_over(&self, _unwrap_spec: &[&str], _space: PyObjectRef, _name: &str) {
        let _ = (_unwrap_spec, _space, _name);
    }
}

#[derive(Debug, Clone)]
pub struct UnwrapSpecEmit;

impl Default for UnwrapSpecEmit {
    fn default() -> Self {
        Self::new()
    }
}

impl UnwrapSpecEmit {
    pub fn new() -> Self {
        Self
    }

    pub fn succ(&mut self) -> usize {
        0
    }

    pub fn use_name(&mut self, obj: &'static str) -> &'static str {
        obj
    }
}

#[derive(Debug, Clone)]
pub struct UnwrapSpec_Check {
    pub func: PyObjectRef,
}

impl UnwrapSpec_Check {
    pub fn new(func: PyObjectRef, _argnames: &[&'static str]) -> Self {
        Self { func }
    }
}

#[derive(Debug, Clone)]
pub struct UnwrapSpec_EmitRun;

#[derive(Debug, Clone)]
pub struct UnwrapSpec_EmitShortcut;

#[derive(Debug, Clone)]
pub struct UnwrapSpec_FastFunc_Unwrap;

#[derive(Debug, Clone)]
pub struct FastFuncNotSupported;

/// Generated `_run(self, space, scope_w)` FunDecl. The formal is the
/// `_parse` / `parse_obj` `FixedObjectArray` header as one GCREF, not a
/// host slice. Pyre wrappers do not take `space` (TLS / implicit).
pub type BuiltinActivationRunFn = fn(scope_w: PyObjectRef) -> Result<PyObjectRef, crate::PyError>;

/// PyPy's per-unwrap-spec activation class (`UnwrapSpec_EmitRun._make_unwrap_activation_class`)
/// plus its `behavior` field are one generated function per builtin here:
/// each Rust behaviour is a distinct typed fn item, so `run` is that
/// FunDecl (`BuiltinActivation._run`) rather than a `dyn` vtable.
///
/// `gateway.py BuiltinActivation._immutable_ = True` and the generated
/// `activation_cls._immutable_ = True`. `run` is stamped once in the
/// static `BuiltinActivation { run: __run_*, ... }` and never written
/// again, so a constant activation folds `(*activation).run` to that
/// FunDecl.
#[repr(C)]
#[majit_macros::jit_immutable_fields("run")]
pub struct BuiltinActivation {
    pub run: BuiltinActivationRunFn,
}

pub struct GatewayCache {
    base: crate::baseobjspace::SpaceCache<usize, usize, crate::baseobjspace::SpaceHandle>,
}

impl GatewayCache {
    pub const fn new(space: crate::baseobjspace::SpaceHandle) -> Self {
        Self {
            base: crate::baseobjspace::SpaceCache::new(space),
        }
    }

    pub fn getorbuild(&self, gateway: PyObjectRef) -> PyObjectRef {
        assert!(unsafe { pyre_object::gateway::is_interp2app(gateway) });
        // The constructor allocates an immortal gateway. Its address is
        // object identity, never a Rust function-address identity surrogate.
        self.base
            .getorbuild(gateway as usize, self)
            .expect("recursive gateway construction") as PyObjectRef
    }

    pub fn walk_roots(&self, forward: &mut dyn FnMut(&mut PyObjectRef)) {
        self.base.visit_values_mut(|value| {
            let mut w_value = *value as PyObjectRef;
            forward(&mut w_value);
            *value = w_value as usize;
        });
    }

    /// `gateway.py GatewayCache.build`: materialize the Function from a
    /// prebuilt gateway, rather than treating the gateway itself as Code.
    /// The current declaration constructor admits no host default arguments;
    /// `_getdefaults` for host default arguments remains to be wired.
    #[majit_macros::not_rpython]
    pub fn build(&self, gateway: PyObjectRef) -> PyObjectRef {
        assert!(unsafe { pyre_object::gateway::is_interp2app(gateway) });
        let gateway = unsafe { &*(gateway as *const interp2app) };
        let code = gateway._code;
        assert!(unsafe { is_builtin_code(code) });
        let _roots = pyre_object::gc_roots::push_roots();
        let slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(crate::function_new_with_fixed_code(
            code as *const (),
            gateway.name.to_string(),
            pyre_object::PY_NULL,
        ));
        if let Some(text_sig) = gateway._explicit_text_sig {
            let w_text_sig = pyre_object::w_str_new(text_sig);
            let function = pyre_object::gc_roots::shadow_stack_get(slot);
            unsafe { crate::function::fset_func_text_signature(function, w_text_sig) };
        }
        let function = pyre_object::gc_roots::shadow_stack_get(slot);
        if gateway.as_classmethod {
            pyre_object::function::w_classmethod_new(function)
        } else {
            function
        }
    }
}

impl crate::baseobjspace::SpaceCacheBuild<usize, usize> for GatewayCache {
    type Error = std::convert::Infallible;

    fn build(&self, key: &usize) -> Result<usize, majit_rlib::cache::CacheError<Self::Error>> {
        Ok(GatewayCache::build(self, *key as PyObjectRef) as usize)
    }

    fn ready(&self, _result: &usize) -> Result<(), majit_rlib::cache::CacheError<Self::Error>> {
        pyre_object::gc_roots::mark_prebuilt_roots_dirty();
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct BuiltinCodePassThroughArguments0 {
    pub code: PyObjectRef,
}

/// `gateway.py` `BuiltinCode0.fastfunc_0` — `make_fastfunc` body taking no
/// wrapped arguments. Pyre omits `space`; unwraps are free functions.
pub type BuiltinFastFn0 = fn() -> Result<PyObjectRef, crate::PyError>;

/// `gateway.py` `BuiltinCode1.fastfunc_1`.
pub type BuiltinFastFn1 = fn(PyObjectRef) -> Result<PyObjectRef, crate::PyError>;

/// `gateway.py` `BuiltinCode2.fastfunc_2`.
pub type BuiltinFastFn2 = fn(PyObjectRef, PyObjectRef) -> Result<PyObjectRef, crate::PyError>;

/// `gateway.py` `BuiltinCode3.fastfunc_3`.
pub type BuiltinFastFn3 =
    fn(PyObjectRef, PyObjectRef, PyObjectRef) -> Result<PyObjectRef, crate::PyError>;

/// `gateway.py` `BuiltinCode4.fastfunc_4`.
pub type BuiltinFastFn4 =
    fn(PyObjectRef, PyObjectRef, PyObjectRef, PyObjectRef) -> Result<PyObjectRef, crate::PyError>;

#[derive(Debug, Clone)]
pub struct WrappedDefault;

#[derive(Debug, Clone)]
pub struct ApplevelClass {
    pub source: Option<PyObjectRef>,
}

pub struct ApplevelCache {
    pub base: GatewayCache,
}

pub use pyre_object::gateway::interp2app;

#[allow(non_camel_case_types)]
pub type interp2app_temp = interp2app;

#[allow(non_camel_case_types)]
pub type applevel_temp = ApplevelClass;

pub fn build_applevel_dict(_space: PyObjectRef) -> PyObjectRef {
    std::ptr::null_mut()
}

pub fn build_unwrap_spec(
    _func: PyObjectRef,
    _argnames: &[&str],
    _self_type: Option<&str>,
) -> UnwrapSpecRecipe {
    let _ = (_func, _argnames, _self_type);
    UnwrapSpecRecipe {
        miniglobals: Vec::new(),
    }
}

pub fn int_unwrapping_space_method<T>(_typ: T) -> &'static str {
    let _ = _typ;
    "int"
}

pub fn interp2app(func: PyObjectRef) -> PyObjectRef {
    // gateway.py interp2app.__new__: retain the real Code object. Rust
    // callers supply the BuiltinCode produced by the typed constructor;
    // they must not pass an app-level Function in its place.
    assert!(
        unsafe { is_builtin_code(func) },
        "interp2app requires a BuiltinCode"
    );
    let name = unsafe { (*(func as *const BuiltinCode)).name };
    unsafe { interp2app::new(func, name) }
}

/// gateway.py interp2app.spacebind/get_function/getcache. Wrapping binds a
/// declaration to its object space; it does not allocate a new Code object.
pub fn interp2app_spacebind(
    gateway: PyObjectRef,
    space: &crate::baseobjspace::ObjSpace,
) -> PyObjectRef {
    space.gateway_cache().getorbuild(gateway)
}

#[cfg(test)]
mod gateway_cache_tests {
    use super::*;

    fn answer(_args: &[PyObjectRef]) -> crate::PyResult {
        Ok(pyre_object::w_int_new(42))
    }

    #[test]
    fn declaration_binds_the_real_code_once_per_space() {
        crate::typedef::init_typeobjects();
        let a = crate::baseobjspace::ObjSpace::new();
        let b = crate::baseobjspace::ObjSpace::new();
        let code = builtin_code_new_with_arity("answer", answer, 0);
        let gateway = interp2app(code);
        unsafe {
            (*(gateway as *mut interp2app))._explicit_text_sig = Some("()");
            assert_eq!((*(gateway as *const interp2app))._code, code);
        }
        let first = interp2app_spacebind(gateway, &a);
        assert_eq!(first, interp2app_spacebind(gateway, &a));
        let other = interp2app_spacebind(gateway, &b);
        assert_ne!(first, other);
        unsafe {
            assert_eq!(crate::function::getcode(first), code);
            let result = ((*(code as *const BuiltinCode)).func)(&[]).unwrap();
            assert_eq!(pyre_object::w_int_get_value(result), 42);
        }
        // Native Cache.content, not a duplicate table, supplies the GC root.
        let mut seen = false;
        a.walk_cache_roots(&mut |slot| {
            if *slot == first {
                seen = true;
                *slot = other;
            }
        });
        assert!(seen);
        assert_eq!(interp2app_spacebind(gateway, &a), other);
    }

    #[test]
    fn classmethod_gateway_caches_the_wrapper() {
        crate::typedef::init_typeobjects();
        let space = crate::baseobjspace::ObjSpace::new();
        let gateway = interp2app(builtin_code_new("answer", answer));
        unsafe { (*(gateway as *mut interp2app)).as_classmethod = true };
        let wrapped = interp2app_spacebind(gateway, &space);
        assert!(unsafe { pyre_object::function::is_classmethod(wrapped) });
        assert_eq!(wrapped, interp2app_spacebind(gateway, &space));
    }

    #[test]
    fn escaped_cache_keeps_space_alive_until_finish() {
        use crate::baseobjspace::{ObjSpace, SpaceCacheClass, SpaceCacheInstance};
        let space = ObjSpace::new();
        let weak = std::sync::Arc::downgrade(&space);
        let SpaceCacheInstance::ClassDictStrategy(cache) =
            space.fromcache(SpaceCacheClass::ClassDictStrategy)
        else {
            unreachable!()
        };
        drop(space);
        assert!(
            weak.upgrade().is_some(),
            "escaped fromcache object owns IsolatedStrong (`self.space`)"
        );
        let space = weak.upgrade().expect("escaped cache still owns the space");
        space.finish();
        drop(cache);
        drop(space);
        assert!(
            weak.upgrade().is_none(),
            "finish() clears fromcache so dropping the escaped entry drops the space"
        );
    }
}

pub fn interp2app_temp(func: PyObjectRef) -> PyObjectRef {
    interp2app(func)
}

pub fn interpindirect2app(
    unbound_meth: PyObjectRef,
    _unwrap_spec: Option<&UnwrapSpecRecipe>,
) -> PyObjectRef {
    let _ = _unwrap_spec;
    interp2app(unbound_meth)
}

pub fn unwrap_spec(_spec: &[&'static str]) -> PyObjectRef {
    let _ = _spec;
    make_builtin_function("unwrap", |_| Ok(std::ptr::null_mut()))
}

pub fn appdef(
    source: &'static str,
    _applevel: ApplevelClass,
    _filename: Option<&str>,
) -> PyObjectRef {
    let _ = (source, _filename);
    std::ptr::null_mut()
}

pub fn app2interp_temp(func: PyObjectRef, _filename: Option<&str>) -> PyObjectRef {
    let _ = _filename;
    interp2app(func)
}

pub fn app2interp(func: PyObjectRef, _filename: Option<&str>) -> PyObjectRef {
    app2interp_temp(func, _filename)
}

pub fn applevel_temp(_func: PyObjectRef, _filename: Option<&str>) -> PyObjectRef {
    let _ = _filename;
    std::ptr::null_mut()
}

impl UnwrapSpec_FastFunc_Unwrap {
    pub fn visit_nonnegint(&mut self) {}
}

impl UnwrapSpec_EmitShortcut {
    pub fn handle(self) {}
}

/// Type descriptor for built-in code objects.
///
/// PyPy typedef.py: BuiltinCode.typedef = TypeDef('builtin-code', ...)
pub static BUILTIN_CODE_TYPE: PyType = pyre_object::pyobject::new_pytype("builtin-code");

/// GC type id assigned to `BuiltinCode` at JitDriver init time. Held
/// as a constant alongside the struct (rather than runtime-queried) so
/// the allocation hook can reach it without a back-channel, mirroring
/// `W_INT_GC_TYPE_ID` / `W_FLOAT_GC_TYPE_ID`. `pyre/pyre-jit/src/eval.rs`
/// asserts the same id is returned by `gc.register_type(...)` so any
/// drift panics on startup.
pub const BUILTIN_CODE_GC_TYPE_ID: u32 = 13;
/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for `BuiltinCode`.
pub static BUILTIN_CODE_GC_TYPE_ID_CELL: pyre_object::lltype::TypeIdCell =
    pyre_object::lltype::TypeIdCell::with(BUILTIN_CODE_GC_TYPE_ID);

/// Signature of a built-in function.
///
/// PyPy: all interp-level functions can raise OperationError.
/// pyre equivalent: returns Result so errors propagate through the call stack.
pub type BuiltinCodeFn = fn(&[PyObjectRef]) -> Result<PyObjectRef, crate::PyError>;

/// `gateway.py BuiltinCodePassThroughArguments0.func__args__(space, args)`.
///
/// Kind-(c) builtins receive `Arguments` out of band (`keyword_names_w` /
/// `keywords_w` parallel lists). Invoked only from residual
/// `call_with_kwargs` / `funcrun`; the traced wrapper ABI stays
/// `BuiltinCodeFn`.
pub type BuiltinCodePassThroughFn0 =
    fn(&crate::argument::Arguments) -> Result<PyObjectRef, crate::PyError>;

/// `gateway.py BuiltinCodePassThroughArguments1.func__args__(space, w_obj, args)`.
pub type BuiltinCodePassThroughFn1 =
    fn(PyObjectRef, &crate::argument::Arguments) -> Result<PyObjectRef, crate::PyError>;

/// Cold interp2app arity-error formatter.
///
/// RPython's gateway constructs this exception only on the rejected-call
/// branch.  Keep formatting out of generated wrapper JitCodes; valid calls
/// retain the argument-count guards but never execute this residual helper.
#[majit_macros::dont_look_inside]
pub fn method_arity_failure(
    name: &str,
    expected: &str,
    given: i64,
) -> Result<PyObjectRef, crate::PyError> {
    Err(crate::PyError::type_error(format!(
        "{name}() takes {expected} ({given} given)"
    )))
}

/// Cold zero-user-argument gateway failure.
///
/// Valid generated wrappers guard their exact total arity before entering
/// this helper.  The rejected branch still distinguishes CALL_KW's trailing
/// marker from surplus positional arguments, preserving the public gateway
/// error while keeping keyword classification out of the hot JitCode.
#[majit_macros::dont_look_inside]
pub fn method_noarg_failure(
    args: &[PyObjectRef],
    name: &str,
    receiver_slots: i64,
) -> Result<PyObjectRef, crate::PyError> {
    method_arity_failure(
        name,
        "no arguments",
        (args.len() as i64 - receiver_slots).max(0),
    )
}

/// Surplus-argument refusal whose message is `{name}() takes no arguments`
/// with no `(N given)` tail.  `_PyArg_NoPositional` and clinic no-parameter
/// METH_FASTCALL wrappers share this wording; extra positionals and extra
/// keywords are the same error (`_sre_SRE_Scanner_prefixmatch`).
#[majit_macros::dont_look_inside]
pub fn method_takes_no_arguments(name: &str) -> Result<PyObjectRef, crate::PyError> {
    Err(crate::PyError::type_error(format!(
        "{name}() takes no arguments"
    )))
}

/// Cold `_PyArg_CheckPositional` exact-count failure.
///
/// The wording [`arity_mismatch`] gives a fixed-arity builtin of two or more
/// arguments.  A hand-written `__majit_wrap_builtin_*` gateway never reaches
/// `arity_mismatch`: the walker enters the wrapper directly, so the wrapper's
/// own length test is what rejects the call, and the fallback it routes to has
/// to report the same wording.  `dont_look_inside` for the reason
/// [`method_arity_failure`] carries -- the rejected branch is cold, and its
/// message names a runtime count, so building it in walked code drags
/// formatting machinery into the JitCode.
#[majit_macros::dont_look_inside]
pub fn method_exact_arity_failure(
    name: &str,
    expected: usize,
    given: usize,
) -> Result<PyObjectRef, crate::PyError> {
    Err(crate::PyError::type_error(format!(
        "{name} expected {expected} arguments, got {given}"
    )))
}

/// Cold gateway failure for a missing required argument.
///
/// A wrapper whose optional trailing parameters turn the accepted count into a
/// range reports the PyArg_UnpackTuple `expected at least N arguments, got M`
/// form.  The wrapper keeps the count guard; the message is built only here.
#[majit_macros::dont_look_inside]
pub fn method_min_arity_failure(
    name: &str,
    min: i64,
    given: i64,
) -> Result<PyObjectRef, crate::PyError> {
    Err(crate::PyError::type_error(format!(
        "{name} expected at least {min} argument{}, got {given}",
        if min == 1 { "" } else { "s" },
    )))
}

/// Translation-visible registry of generated interp2app gateway bodies.
///
/// RPython's `BuiltinCode.func` is a PBC whose possible function values are
/// discovered by the annotator and become the candidate graph list on the
/// eventual `indirect_call`.  Rust erases that family to the bare
/// [`BuiltinCodeFn`] type, so `#[pyre_methods]` publishes the same set here.
/// The registry is process-global, matching the immutable generated function
/// objects; it is not runtime interpreter state.
#[derive(Clone, Copy)]
pub struct BuiltinWrapperDescriptor {
    pub path: &'static str,
    pub func: BuiltinCodeFn,
}

/// `distributed_slice` rejects wasm32, which carries the same set in
/// [`WASM_BUILTIN_WRAPPER_DESCRIPTORS`]; read both through
/// [`for_each_builtin_wrapper_descriptor`].
#[cfg(not(target_arch = "wasm32"))]
#[linkme::distributed_slice]
pub static BUILTIN_WRAPPER_DESCRIPTORS: [BuiltinWrapperDescriptor];

/// The same registry on wasm32, populated at constructor time.
///
/// `linkme` has no wasm32 arm: a static with a custom `link_section` must be
/// a plain list of bytes there, with no relocation for a pointer field, and a
/// descriptor holds a path and a function pointer. A constructor runs before
/// any exported function of the module, so the set is complete by the time
/// `jit_trace_fnaddrs` binds addresses, and it is emitted beside the wrapper
/// so it inherits that module's `cfg` gates.
#[cfg(target_arch = "wasm32")]
pub static WASM_BUILTIN_WRAPPER_DESCRIPTORS: std::sync::Mutex<Vec<BuiltinWrapperDescriptor>> =
    std::sync::Mutex::new(Vec::new());

/// Append one interp2app wrapper to [`WASM_BUILTIN_WRAPPER_DESCRIPTORS`].
///
/// Called only from the constructor `#[pyre_methods]` and the hand-written
/// wrapper sites emit. An entry appended after `jit_trace_fnaddrs` has been
/// read is not published.
#[cfg(target_arch = "wasm32")]
pub fn register_builtin_wrapper_descriptor(path: &'static str, func: BuiltinCodeFn) {
    WASM_BUILTIN_WRAPPER_DESCRIPTORS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(BuiltinWrapperDescriptor { path, func });
}

/// Publish one hand-written interp2app wrapper on both targets.
///
/// Native builds append a `linkme` slice element. wasm32 has no
/// `distributed_slice`, so the same name is a constructor that calls
/// [`register_builtin_wrapper_descriptor`]. The two `cfg`s are exclusive, so
/// the static and the constructor share `$target`. The path is
/// `concat!(module_path!(), "::", stringify!($func))`, the string every
/// hand-written site already published.
#[macro_export]
macro_rules! builtin_wrapper_descriptor {
    ($target:ident, $func:ident) => {
        #[cfg(not(target_arch = "wasm32"))]
        #[linkme::distributed_slice($crate::gateway::BUILTIN_WRAPPER_DESCRIPTORS)]
        #[allow(non_upper_case_globals)]
        static $target: $crate::gateway::BuiltinWrapperDescriptor =
            $crate::gateway::BuiltinWrapperDescriptor {
                path: concat!(module_path!(), "::", stringify!($func)),
                func: $func,
            };

        #[cfg(target_arch = "wasm32")]
        #[ctor::ctor(unsafe)]
        fn $target() {
            $crate::gateway::register_builtin_wrapper_descriptor(
                concat!(module_path!(), "::", stringify!($func)),
                $func,
            );
        }
    };
}

/// Visit every registered interp2app wrapper, whichever population the
/// target carries.
pub fn for_each_builtin_wrapper_descriptor(mut visit: impl FnMut(&BuiltinWrapperDescriptor)) {
    #[cfg(not(target_arch = "wasm32"))]
    for descr in BUILTIN_WRAPPER_DESCRIPTORS {
        visit(&descr);
    }
    #[cfg(target_arch = "wasm32")]
    for descr in WASM_BUILTIN_WRAPPER_DESCRIPTORS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
    {
        visit(descr);
    }
}

#[derive(Clone, Copy)]
pub struct BuiltinFastFunc2Descriptor {
    pub path: &'static str,
    pub func: BuiltinFastFn2,
}

#[cfg(not(target_arch = "wasm32"))]
#[linkme::distributed_slice]
pub static BUILTIN_FASTFUNC_2_DESCRIPTORS: [BuiltinFastFunc2Descriptor];

/// The same registry on wasm32, populated at constructor time.
///
/// `linkme` has no wasm32 arm: a static with a custom `link_section` must be
/// a plain list of bytes there, with no relocation for a pointer field, and a
/// descriptor holds a path and a function pointer. A constructor runs before
/// any exported function of the module, so the set is complete by the time
/// `jit_trace_fnaddrs` binds addresses, and it is emitted beside the wrapper
/// so it inherits that module's `cfg` gates.
#[cfg(target_arch = "wasm32")]
pub static WASM_BUILTIN_FASTFUNC_2_DESCRIPTORS: std::sync::Mutex<Vec<BuiltinFastFunc2Descriptor>> =
    std::sync::Mutex::new(Vec::new());

/// Append one `BuiltinCode2.fastfunc_2` body to
/// [`WASM_BUILTIN_FASTFUNC_2_DESCRIPTORS`].
///
/// Called only from the constructor the hand-written fastfunc_2 sites emit.
/// An entry appended after `jit_trace_fnaddrs` has been read is not published.
#[cfg(target_arch = "wasm32")]
pub fn register_builtin_fastfunc_2_descriptor(path: &'static str, func: BuiltinFastFn2) {
    WASM_BUILTIN_FASTFUNC_2_DESCRIPTORS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(BuiltinFastFunc2Descriptor { path, func });
}

/// Publish one typed two-word builtin entry on both targets.
///
/// Native builds append a `linkme` slice element. wasm32 has no
/// `distributed_slice`, so the same name is a constructor that calls
/// [`register_builtin_fastfunc_2_descriptor`]. The two `cfg`s are exclusive, so
/// the static and the constructor share `$target`. The path is
/// `concat!(module_path!(), "::", stringify!($func))`.
#[macro_export]
macro_rules! builtin_fastfunc_2_descriptor {
    ($target:ident, $func:ident) => {
        #[cfg(not(target_arch = "wasm32"))]
        #[linkme::distributed_slice($crate::gateway::BUILTIN_FASTFUNC_2_DESCRIPTORS)]
        #[allow(non_upper_case_globals)]
        static $target: $crate::gateway::BuiltinFastFunc2Descriptor =
            $crate::gateway::BuiltinFastFunc2Descriptor {
                path: concat!(module_path!(), "::", stringify!($func)),
                func: $func,
            };

        #[cfg(target_arch = "wasm32")]
        #[ctor::ctor(unsafe)]
        fn $target() {
            $crate::gateway::register_builtin_fastfunc_2_descriptor(
                concat!(module_path!(), "::", stringify!($func)),
                $func,
            );
        }
    };
}

/// Visit every registered `BuiltinCode2.fastfunc_2` body, whichever
/// population the target carries.
pub fn for_each_builtin_fastfunc_2_descriptor(mut visit: impl FnMut(&BuiltinFastFunc2Descriptor)) {
    #[cfg(not(target_arch = "wasm32"))]
    for descr in BUILTIN_FASTFUNC_2_DESCRIPTORS {
        visit(&descr);
    }
    #[cfg(target_arch = "wasm32")]
    for descr in WASM_BUILTIN_FASTFUNC_2_DESCRIPTORS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
    {
        visit(descr);
    }
}

/// Translation-visible registry of generated `BuiltinActivation._run` bodies.
///
/// RPython's `BuiltinActivation._run` is a PBC whose possible function values
/// are discovered by the annotator and become the candidate graph list on the
/// eventual `indirect_call`. Rust erases that family to
/// [`BuiltinActivationRunFn`], so `#[pyre_function]` publishes the same set
/// here. The registry is process-global, matching the immutable generated
/// function objects; it is not runtime interpreter state.
#[derive(Clone, Copy)]
pub struct BuiltinActivationDescriptor {
    pub path: &'static str,
    pub run: BuiltinActivationRunFn,
}

/// `distributed_slice` rejects wasm32, which carries the same set in
/// [`WASM_BUILTIN_ACTIVATION_DESCRIPTORS`]; read both through
/// [`for_each_builtin_activation_descriptor`].
#[cfg(not(target_arch = "wasm32"))]
#[linkme::distributed_slice]
pub static BUILTIN_ACTIVATION_DESCRIPTORS: [BuiltinActivationDescriptor];

/// The same registry on wasm32, populated at constructor time.
///
/// `linkme` has no wasm32 arm: a static with a custom `link_section` must be
/// a plain list of bytes there, with no relocation for a pointer field, and a
/// descriptor holds a path and a function pointer. A constructor runs before
/// any exported function of the module, so the set is complete by the time
/// `jit_trace_fnaddrs` binds addresses, and it is emitted beside the
/// activation so it inherits that module's `cfg` gates.
#[cfg(target_arch = "wasm32")]
pub static WASM_BUILTIN_ACTIVATION_DESCRIPTORS: std::sync::Mutex<Vec<BuiltinActivationDescriptor>> =
    std::sync::Mutex::new(Vec::new());

/// Append one generated `_run` body to [`WASM_BUILTIN_ACTIVATION_DESCRIPTORS`].
///
/// Called only from the constructor `#[pyre_function]` emits. An entry
/// appended after `jit_trace_fnaddrs` has been read is not published.
#[cfg(target_arch = "wasm32")]
pub fn register_builtin_activation_descriptor(path: &'static str, run: BuiltinActivationRunFn) {
    WASM_BUILTIN_ACTIVATION_DESCRIPTORS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(BuiltinActivationDescriptor { path, run });
}

/// Visit every registered `BuiltinActivation._run` body, whichever
/// population the target carries.
pub fn for_each_builtin_activation_descriptor(mut visit: impl FnMut(&BuiltinActivationDescriptor)) {
    #[cfg(not(target_arch = "wasm32"))]
    for descr in BUILTIN_ACTIVATION_DESCRIPTORS {
        visit(&descr);
    }
    #[cfg(target_arch = "wasm32")]
    for descr in WASM_BUILTIN_ACTIVATION_DESCRIPTORS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
    {
        visit(descr);
    }
}

/// The type a method descriptor belongs to, and the layout test its receiver
/// must satisfy — `PyDescrObject.d_type`, and the `self` entry of PyPy's
/// `interp2app` unwrap_spec.
///
/// An unbound descriptor validates its receiver against this before the
/// implementation runs, so a foreign object can never reach an accessor that
/// reads the receiver's payload at the owning type's layout.  Without it,
/// `str.split(x)` on an `x` whose `__class__` merely claims to be `str`
/// reaches `w_str_get_wtf8` and dereferences arbitrary memory.
pub struct MethodOwner {
    /// The owning type's name as it appears in the mismatch message.
    pub type_name: &'static str,
    /// Layout membership, true for instances of subclasses as well.  `None`
    /// for a type with no layout test written yet: the receiver still has to
    /// be *present*, and the owner still names the descriptor in every error
    /// it raises, but a foreign object of the right shape is not rejected.
    /// The function is unsafe to call because it reads the object: the argument must be a live object.
    pub is_instance: Option<unsafe fn(PyObjectRef) -> bool>,
}

/// The C function a slot wrapper routes to, and the body that calls it.
///
/// `W_PyCWrapperObject.func` and `get_func_to_call`.  A wrapper is published
/// on the type whose slot it names and carries that type's function however
/// it is later reached, so a call that named a base reaches the base's
/// implementation rather than being redirected to whatever the receiver's own
/// type carries.
/// `W_PyCWrapperObject.descr_call(self, space, w_self, __args__)`.
pub type WrapperCallArgsFn = fn(
    *const std::ffi::c_void,
    PyObjectRef,
    &crate::argument::Arguments,
) -> Result<PyObjectRef, crate::PyError>;

pub struct WrapperCall {
    pub slot: *const std::ffi::c_void,
    pub call: fn(*const std::ffi::c_void, &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError>,
    /// Keyword path: `descr_call(..., w_self, __args__)`. None for a
    /// wrapper whose call shape takes no keywords (`__repr__`, `__hash__`).
    pub call_args: Option<WrapperCallArgsFn>,
}

/// A built-in function object.
///
/// `docstring` mirrors PyPy `BuiltinCode.docstring` (gateway.py
/// `self.docstring = doc or func.__doc__`). It is consulted by
/// `BuiltinCode::getdocstring`, which is the lazy fallback used by
/// `Function.fget_func_doc` (function.py).
///
/// `gateway.py BuiltinCode._immutable_ = True` (the class flag, not
/// `_immutable_fields_`). The listed fields are written during
/// registration — `builtin_code_new_full` plus the `builtin_code_set_*`
/// / `stamp_method_owners` stamps — before the Function is published.
/// `Function.getcode` then `_get_immutable_code` promotes the code object,
/// and these loads become constants (`activation` and then
/// `(*activation).run`). `ob` is the object header, not listed.
/// `module` (`with_module`) and `new_self` (`builtin_code_set_new_self`
/// from `ensure_static_new`, which also runs when a user class is built)
/// are first-writer stamps that can land after the function is reachable,
/// so they stay ordinary fields.
#[repr(C)]
#[majit_macros::jit_immutable_fields(
    "name",
    "func",
    "func_args0",
    "func_args1",
    "fastfunc_0",
    "fastfunc_1",
    "fastfunc_2",
    "fastfunc_3",
    "fastfunc_4",
    "docstring",
    "fast_natural_arity",
    "sig",
    "owner",
    "wrapper",
    "activation"
)]
pub struct BuiltinCode {
    pub ob: PyObject,
    pub name: &'static str,
    pub func: BuiltinCodeFn,
    /// `BuiltinCodePassThroughArguments0.func__args__`.  Null for every
    /// builtin that is not a no-receiver passthrough (`__build_class__`,
    /// `min`/`max`).  A function pointer is not a GC pointer.
    pub func_args0: Option<BuiltinCodePassThroughFn0>,
    /// `BuiltinCodePassThroughArguments1.func__args__`.  Null for every
    /// builtin that is not a receiver passthrough (`dict.__init__`,
    /// `str.format`, `type.__new__`).
    pub func_args1: Option<BuiltinCodePassThroughFn1>,
    /// `BuiltinCode0.fastfunc_0`. Stamped by `BuiltinCode.__init__`
    /// `make_fastfunc` on a qualifying arity-0 builtin; `None` otherwise.
    pub fastfunc_0: Option<BuiltinFastFn0>,
    /// `BuiltinCode1.fastfunc_1`. Stamped by `BuiltinCode.__init__`
    /// `make_fastfunc`.
    pub fastfunc_1: Option<BuiltinFastFn1>,
    /// `BuiltinCode2.fastfunc_2`. Stamped by `BuiltinCode.__init__`
    /// `make_fastfunc`.
    pub fastfunc_2: Option<BuiltinFastFn2>,
    /// `BuiltinCode3.fastfunc_3`. Stamped by `BuiltinCode.__init__`
    /// `make_fastfunc`.
    pub fastfunc_3: Option<BuiltinFastFn3>,
    /// `BuiltinCode4.fastfunc_4`. Stamped by `BuiltinCode.__init__`
    /// `make_fastfunc`.
    pub fastfunc_4: Option<BuiltinFastFn4>,
    pub docstring: Option<&'static str>,

    /// eval.py:16-23 — `fast_natural_arity`. For builtins with fixed
    /// positional arity 0-4, this equals the arity directly (`BuiltinCodeN`).
    /// Variadic / keyword-only / more-than-4 signatures use
    /// HOPELESS (0x400). Defaults do not disqualify
    /// (`BuiltinCode.__init__` `make_fastfunc`). Signature positional-only
    /// names do not disqualify; the unwrap-spec marker
    /// (`UnwrapSpec_FastFunc_Unwrap.visit_posonly`) is `__posonly__: ()` on the
    /// macro path and `builtin_code_new_with_signature_posonly_marker` on
    /// the hand-registration path.
    pub fast_natural_arity: u16,
    /// gateway.py `BuiltinCode.sig` — the argument `Signature`
    /// (named params, `*args`/`**kwargs`, kw-only tail) used to bind
    /// keyword arguments into positional order before the function runs.
    /// `null` means no declared signature: keywords are rejected
    /// (arity 0..=4 and remaining HOPELESS alike).  The pointee is leaked
    /// to `'static` so the raw pointer
    /// carries no Drop obligation and is not a GC pointer, matching the
    /// `func` function-pointer convention.
    pub sig: *const Signature,
    /// The type this code object is a descriptor of, or null for a builtin
    /// with no receiver to check (a module-level function, a `__new__`
    /// carrier, a class or static method).  `stamp_method_owners` fills it
    /// in once a type's namespace is fully populated, mirroring
    /// `PyType_Ready` handing each `PyMethodDef` to `PyDescr_NewMethod`.
    /// The pointee is `'static`, so it carries no Drop obligation and is not
    /// a GC pointer.
    pub owner: *const MethodOwner,
    /// The module this function is defined in — `PyCFunctionObject.m_module`.
    /// Empty for a builtin that is not a module-level function, and for
    /// `builtins` itself, which is the module `_PyObject_FunctionStr` leaves
    /// off (`len()`, not `builtins.len()`).  `'static` like `name`, so it is
    /// neither a Drop obligation nor a GC pointer.
    pub module: &'static str,
    /// The slot a wrapper was published with, or null for every builtin that
    /// is not one.  `'static` like the rest, so it is neither a Drop
    /// obligation nor a GC pointer.
    pub wrapper: *const WrapperCall,
    /// `UnwrapSpec_EmitRun.make_activation` / `BuiltinCode.activation`.
    /// Null until a fastfunc-eligible registration stamps it. The pointee
    /// is a leaked `'static` `BuiltinActivation`, so the raw pointer
    /// carries no Drop obligation and is not a GC pointer, matching `sig`
    /// / `wrapper`.
    pub activation: *const BuiltinActivation,
    /// `tp_new_wrapper`'s `self` — the type whose `tp_new` this code is, or
    /// null for every builtin that is not a `__new__` carrier.  It is the same
    /// value `Function::w_new_self` holds, stamped from the same place, and it
    /// sits outside `gc_ptr_offsets` for the same reason that one does: a
    /// defining type is a static-region `W_TypeObject` that is never
    /// nursery-relocated.
    pub new_self: PyObjectRef,
}

/// Fixed payload size used by `gct_fv_gc_malloc`'s `c_size`
/// (`framework.py:811`). The payload has no inline GC pointers (`name`
/// / `docstring` are `'static` slices, `func` is a function pointer,
/// `ob.w_class` follows the existing W_IntObject / W_FloatObject
/// convention of leaving typeptr fixups out of `gc_ptr_offsets`).
pub const BUILTIN_CODE_OBJECT_SIZE: usize = std::mem::size_of::<BuiltinCode>();

impl pyre_object::lltype::GcType for BuiltinCode {
    fn type_id() -> u32 {
        BUILTIN_CODE_GC_TYPE_ID
    }
    const SIZE: usize = BUILTIN_CODE_OBJECT_SIZE;
}

bitflags::bitflags! {
    /// eval.py fast-path markers packed into `BuiltinCode` arity.
    #[repr(transparent)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct BuiltinCodeFlags: u16 {
        const FLATPYCALL = 0x100;
        const PASSTHROUGHARGS1 = 0x200;
        const HOPELESS = 0x400;
    }
}

/// eval.py `Code.HOPELESS = 0x400` — class attribute on `Code`, not a
/// module-level name. A standalone integer so `immutablevalue` reads a
/// prebuilt Constant; the `bitflags!` associated const has an Opaque
/// initializer and becomes an unregistered nullary Call.
pub const HOPELESS: u16 = 0x400;

/// Allocate a new `BuiltinCode` with no docstring.
/// `fast_natural_arity` defaults to HOPELESS (no fast path).
pub fn builtin_code_new(name: &'static str, func: BuiltinCodeFn) -> PyObjectRef {
    builtin_code_new_with_doc(name, func, None)
}

/// Allocate a new `BuiltinCode` with known fixed arity (0-4).
/// gateway.py — `self.__class__ = globals()['BuiltinCode%d' % arity]`
pub fn builtin_code_new_with_arity(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
) -> PyObjectRef {
    debug_assert!(
        arity <= 4,
        "builtin arity {arity} for {name} exceeds fast-path max 4"
    );
    builtin_code_new_full(name, func, None, arity, std::ptr::null())
}

/// Allocate a new `BuiltinCode` with an explicit docstring.
///
/// PyPy gateway.py — `self.docstring = doc or func.__doc__`. Pyre has
/// no introspection of `func.__doc__`, so callers must pass the docstring
/// explicitly when registering a builtin.
pub fn builtin_code_new_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: Option<&'static str>,
) -> PyObjectRef {
    builtin_code_new_full(name, func, docstring, HOPELESS, std::ptr::null())
}

/// `BuiltinCodePassThroughArguments0`: keyword calls invoke `func_args`
/// with an `Arguments` object (`gateway.py` `funcrun` → `func__args__`).
/// Positional calls keep `func` so a no-keyword `dict()` / `min(a, b)`
/// stays on today's traced slice ABI.
pub fn builtin_code_new_passthrough0(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn0,
) -> PyObjectRef {
    let code = builtin_code_new(name, func);
    unsafe {
        (*(code as *mut BuiltinCode)).func_args0 = Some(func_args);
    }
    code
}

/// `BuiltinCodePassThroughArguments1`: `func_args` is
/// `func__args__(space, w_obj, args)`, called by
/// [`builtin_code_passthrough1_funcrun_obj`] and by keyword calls. `func` takes the flat
/// slice of a call that arrives without an `Arguments`.
pub fn builtin_code_new_passthrough1(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn1,
) -> PyObjectRef {
    let code = builtin_code_new_full(
        name,
        func,
        None,
        BuiltinCodeFlags::PASSTHROUGHARGS1.bits(),
        std::ptr::null(),
    );
    unsafe {
        (*(code as *mut BuiltinCode)).func_args1 = Some(func_args);
    }
    code
}

/// Stamp `BuiltinCode1.fastfunc_1` on a function object whose code is
/// already a `BuiltinCode`.  Called right after
/// `make_builtin_function_with_arity` for a builtin that provides one.
/// `gateway.py BuiltinCode.__init__` `UnwrapSpec_FastFunc_Unwrap.make_fastfunc`.
pub fn builtin_function_set_fastfunc_1(function: PyObjectRef, func_args: BuiltinFastFn1) {
    let code = unsafe { crate::function_get_code(function) } as PyObjectRef;
    debug_assert!(
        unsafe { is_builtin_code(code) },
        "fastfunc_1 is a BuiltinCode field"
    );
    unsafe {
        builtin_code_set_fastfunc_1(code, func_args);
    }
}

/// Stamp `BuiltinCode2.fastfunc_2` on a function object whose code is
/// already a `BuiltinCode`.  Called right after
/// `make_builtin_function_with_arity` for a builtin that provides one.
pub fn builtin_function_set_fastfunc_2(function: PyObjectRef, func_args: BuiltinFastFn2) {
    let code = unsafe { crate::function_get_code(function) } as PyObjectRef;
    debug_assert!(
        unsafe { is_builtin_code(code) },
        "fastfunc_2 is a BuiltinCode field"
    );
    unsafe {
        builtin_code_set_fastfunc_2(code, func_args);
    }
}

/// Full constructor for `BuiltinCode`.  `sig` is a `*const Signature`
/// (null for positional-only builtins); the pointee must outlive the
/// object — callers leak it to `'static`.
///
/// `#[dont_look_inside]` (`@jit.dont_look_inside`, `rlib/jit.py`), the
/// `w_dict_new` twin: residualise the whole constructor — the JIT models it by
/// signature as a plain `PyObjectRef` GCREF and emits a residual call. Every
/// `builtin_code_new*` / `make_builtin_function_with_arity` head bottoms out
/// here.
///
/// The allocation is not what the marker is for, unlike its
/// `w_exception_new_empty_impl` twin: `ob_type` here is `&BUILTIN_CODE_TYPE`,
/// a constant, so `fuse_boxing_alloc` would take this cluster onto a
/// `NewWithVtable` like any other.
#[majit_macros::dont_look_inside]
fn builtin_code_new_full(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: Option<&'static str>,
    fast_natural_arity: u16,
    sig: *const Signature,
) -> PyObjectRef {
    let obj = pyre_object::lltype::malloc_typed(BuiltinCode {
        ob: PyObject {
            ob_type: &BUILTIN_CODE_TYPE,
            w_class: pyre_object::pyobject::get_instantiate(&BUILTIN_CODE_TYPE),
        },
        name,
        func,
        func_args0: None,
        func_args1: None,
        fastfunc_0: None,
        fastfunc_1: None,
        fastfunc_2: None,
        fastfunc_3: None,
        fastfunc_4: None,
        docstring,
        fast_natural_arity,
        sig,
        owner: std::ptr::null(),
        module: "",
        wrapper: std::ptr::null(),
        activation: std::ptr::null(),
        new_self: pyre_object::PY_NULL,
    }) as PyObjectRef;
    // `fastfunc_N` stays `None` here. `BuiltinCode.__init__` `make_fastfunc`
    // runs at the registration that builds the code object
    // (`stamp_after_make` / `<name>_pyre_apply_kwonly_defaults`).
    obj
}

/// Record the module a function object was defined in and hand the object
/// back, so a registration table can wrap its constructor in place.  A
/// non-`BuiltinCode` callable (an app-level def installed by the same table)
/// passes through untouched.
///
/// The first writer wins: a module registered under two names, or one whose
/// namespace is swept after the table already stamped it, keeps the module
/// that defined the function rather than the one that re-exported it.
pub fn with_module(module: &'static str, func: PyObjectRef) -> PyObjectRef {
    unsafe {
        // A module namespace holds every kind of value, so the callable check
        // has to come before `getcode` reads a `Function` field off it.
        if func.is_null() || !crate::function::is_function(func) {
            return func;
        }
        let code = crate::function::getcode(func) as PyObjectRef;
        if !code.is_null() && is_builtin_code(code) {
            let code = code as *mut BuiltinCode;
            if std::ptr::read(&raw const (*code).module).is_empty() {
                (*code).module = module;
            }
        }
    }
    func
}

/// Allocate a `BuiltinCode` carrying an argument `Signature`.  The
/// signature is leaked to `'static` so the raw pointer stored on the
/// object has no Drop obligation, matching the `func`/`name` convention.
/// `BuiltinCode.__init__`'s speed hack: a signature of at most four
/// positional arguments with no `*args`, `**kwargs` or keyword-only
/// arguments also records that count as `fast_natural_arity`
/// (`BuiltinCode0`..`BuiltinCode4`), so an exact positional call takes
/// `fastcall_N`.  Defaults do not disqualify.  Signature positional-only
/// names do not disqualify; the unwrap-spec marker
/// (`UnwrapSpec_FastFunc_Unwrap.visit_posonly`) is `__posonly__: ()` on the
/// macro path and [`builtin_code_new_with_signature_posonly_marker`] on
/// the hand-registration path.  Any other call still binds through the
/// signature.
pub fn builtin_code_new_with_signature(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: Option<&'static str>,
    signature: Signature,
) -> PyObjectRef {
    let arity = if signature.has_vararg()
        || signature.has_kwarg()
        || signature.num_kwonlyargnames() > 0
        || signature.num_argnames() > 4
    {
        HOPELESS
    } else {
        signature.num_argnames() as u16
    };
    let sig: *const Signature = Box::into_raw(Box::new(signature));
    builtin_code_new_full(name, func, docstring, arity, sig)
}

/// Hand-registration twin of [`builtin_code_new_with_signature`] for a
/// builtin whose unwrap spec carries `__posonly__`.
/// `UnwrapSpec_FastFunc_Unwrap.visit_posonly` raises `FastFuncNotSupported`,
/// so `fast_natural_arity` stays `HOPELESS` and the call binds through
/// `Arguments`. Signature positional-only names (a method receiver) stay on
/// [`builtin_code_new_with_signature`].
pub fn builtin_code_new_with_signature_posonly_marker(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: Option<&'static str>,
    signature: Signature,
) -> PyObjectRef {
    let sig: *const Signature = Box::into_raw(Box::new(signature));
    builtin_code_new_full(name, func, docstring, HOPELESS, sig)
}

/// Check if an object is a built-in function.
///
/// # Safety
/// `obj` must be a valid, non-null pointer to a `PyObject`.
#[inline]
pub unsafe fn is_builtin_code(obj: PyObjectRef) -> bool {
    unsafe { py_type_check(obj, &BUILTIN_CODE_TYPE) }
}

/// Get the function pointer from a built-in function object.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_get(obj: PyObjectRef) -> BuiltinCodeFn {
    let func_obj = obj as *const BuiltinCode;
    unsafe { (*func_obj).func }
}

/// Whether two builtin implementations are the same function.
///
/// `std::ptr::fn_addr_eq` is bound on the `core::marker::FnPtr` lang item,
/// which Charon does not model — every call site it appears in resolves to
/// `Error during trait resolution` and leaves a hole in the extracted body.
/// Both operands are already the same fn-pointer type here, so their
/// addresses answer the question without the trait.
#[inline]
pub fn builtin_code_fn_eq(a: BuiltinCodeFn, b: BuiltinCodeFn) -> bool {
    a as usize == b as usize
}

/// Stamp `BuiltinCode.$field` (`gateway.py` `BuiltinCode.__init__`
/// `make_fastfunc`). The stored value is a typed fn item so the
/// annotator PBC of the field is the FunDecl set (`FunctionReprBase.call`
/// `descs = list(s_pbc.descriptions)`).
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
macro_rules! builtin_code_set_fastfunc_n {
    ($name:ident, $field:ident, $ty:ty) => {
        pub unsafe fn $name(code: PyObjectRef, ptr: $ty) {
            unsafe {
                (*(code as *mut BuiltinCode)).$field = Some(ptr);
            }
        }
    };
}

builtin_code_set_fastfunc_n!(builtin_code_set_fastfunc_0, fastfunc_0, BuiltinFastFn0);
builtin_code_set_fastfunc_n!(builtin_code_set_fastfunc_1, fastfunc_1, BuiltinFastFn1);
builtin_code_set_fastfunc_n!(builtin_code_set_fastfunc_2, fastfunc_2, BuiltinFastFn2);
builtin_code_set_fastfunc_n!(builtin_code_set_fastfunc_3, fastfunc_3, BuiltinFastFn3);
builtin_code_set_fastfunc_n!(builtin_code_set_fastfunc_4, fastfunc_4, BuiltinFastFn4);

/// Stamp `BuiltinCode.activation` (`gateway.py` `BuiltinCode.__init__`
/// `UnwrapSpec_EmitRun.make_activation`). The stored value is a `'static`
/// `BuiltinActivation` whose `run` field is a typed fn item so the
/// annotator PBC of the field is the FunDecl set (`FunctionReprBase.call`
/// `descs = list(s_pbc.descriptions)`).
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub unsafe fn builtin_code_set_activation(
    code: PyObjectRef,
    activation: &'static BuiltinActivation,
) {
    unsafe {
        (*(code as *mut BuiltinCode)).activation = activation;
    }
}

/// `BuiltinCode0.fastcall_0`.
///
/// Receiver presence and `__new__` (`new_self`) are tested here
/// ([`builtin_code_check_receiver_present`]). The owner layout test lives in
/// the generated `__fastfunc_0` (`descr_self_interp_w`); the fallback arm
/// reaches [`builtin_code_call`], which runs the full check.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub unsafe fn builtin_code_fastcall_0(
    code: PyObjectRef,
    w_func: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[code, w_func]);
    let code = roots.get(base);
    unsafe { builtin_code_check_receiver_present(code as *const BuiltinCode, &[]) }?;
    let code = roots.get(base);
    let bc = code as *const BuiltinCode;
    // pyre-only fallback: PyPy `BuiltinCode0` always has `fastfunc_0`.
    match unsafe { ((*bc).fastfunc_0, (*bc).wrapper.is_null()) } {
        // The closure calls the slot's value; passing the pointer itself
        // leaves the call inside the generic helper, away from the slot.
        #[allow(clippy::redundant_closure)]
        (Some(fastfunc), true) => crate::host_seam::catch_sandbox_stub(|| fastfunc()),
        _ => unsafe { builtin_code_call(code, &[]) },
    }
}

/// `BuiltinCode1.fastcall_1`.
///
/// Receiver presence and `__new__` (`new_self`) are tested here
/// ([`builtin_code_check_receiver_present`]). The owner layout test lives in
/// the generated `__fastfunc_1` (`descr_self_interp_w`); the fallback arm
/// reaches [`builtin_code_call`], which runs the full check.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub unsafe fn builtin_code_fastcall_1(
    code: PyObjectRef,
    w_func: PyObjectRef,
    w1: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[code, w_func, w1]);
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    unsafe { builtin_code_check_receiver_present(code as *const BuiltinCode, &[w1]) }?;
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    let bc = code as *const BuiltinCode;
    // pyre-only fallback: PyPy `BuiltinCode1` always has `fastfunc_1`.
    match unsafe { ((*bc).fastfunc_1, (*bc).wrapper.is_null()) } {
        (Some(fastfunc), true) => crate::host_seam::catch_sandbox_stub(|| fastfunc(w1)),
        _ => unsafe { builtin_code_call(code, &[w1]) },
    }
}

/// `BuiltinCode2.fastcall_2`.
///
/// Receiver presence and `__new__` (`new_self`) are tested here
/// ([`builtin_code_check_receiver_present`]). The owner layout test lives in
/// the generated `__fastfunc_2` (`descr_self_interp_w`); the fallback arm
/// reaches [`builtin_code_call`], which runs the full check.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub unsafe fn builtin_code_fastcall_2(
    code: PyObjectRef,
    w_func: PyObjectRef,
    w1: PyObjectRef,
    w2: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[code, w_func, w1, w2]);
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    let w2 = roots.get(base + 3);
    unsafe { builtin_code_check_receiver_present(code as *const BuiltinCode, &[w1, w2]) }?;
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    let w2 = roots.get(base + 3);
    let bc = code as *const BuiltinCode;
    // pyre-only fallback: PyPy `BuiltinCode2` always has `fastfunc_2`.
    match unsafe { ((*bc).fastfunc_2, (*bc).wrapper.is_null()) } {
        (Some(fastfunc), true) => crate::host_seam::catch_sandbox_stub(|| fastfunc(w1, w2)),
        _ => unsafe { builtin_code_call(code, &[w1, w2]) },
    }
}

/// `BuiltinCode3.fastcall_3`.
///
/// Receiver presence and `__new__` (`new_self`) are tested here
/// ([`builtin_code_check_receiver_present`]). The owner layout test lives in
/// the generated `__fastfunc_3` (`descr_self_interp_w`); the fallback arm
/// reaches [`builtin_code_call`], which runs the full check.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub unsafe fn builtin_code_fastcall_3(
    code: PyObjectRef,
    w_func: PyObjectRef,
    w1: PyObjectRef,
    w2: PyObjectRef,
    w3: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[code, w_func, w1, w2, w3]);
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    let w2 = roots.get(base + 3);
    let w3 = roots.get(base + 4);
    unsafe { builtin_code_check_receiver_present(code as *const BuiltinCode, &[w1, w2, w3]) }?;
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    let w2 = roots.get(base + 3);
    let w3 = roots.get(base + 4);
    let bc = code as *const BuiltinCode;
    // pyre-only fallback: PyPy `BuiltinCode3` always has `fastfunc_3`.
    match unsafe { ((*bc).fastfunc_3, (*bc).wrapper.is_null()) } {
        (Some(fastfunc), true) => crate::host_seam::catch_sandbox_stub(|| fastfunc(w1, w2, w3)),
        _ => unsafe { builtin_code_call(code, &[w1, w2, w3]) },
    }
}

/// `BuiltinCode4.fastcall_4`.
///
/// Receiver presence and `__new__` (`new_self`) are tested here
/// ([`builtin_code_check_receiver_present`]). The owner layout test lives in
/// the generated `__fastfunc_4` (`descr_self_interp_w`); the fallback arm
/// reaches [`builtin_code_call`], which runs the full check.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub unsafe fn builtin_code_fastcall_4(
    code: PyObjectRef,
    w_func: PyObjectRef,
    w1: PyObjectRef,
    w2: PyObjectRef,
    w3: PyObjectRef,
    w4: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let base = roots.pin_roots(&[code, w_func, w1, w2, w3, w4]);
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    let w2 = roots.get(base + 3);
    let w3 = roots.get(base + 4);
    let w4 = roots.get(base + 5);
    unsafe { builtin_code_check_receiver_present(code as *const BuiltinCode, &[w1, w2, w3, w4]) }?;
    let code = roots.get(base);
    let w1 = roots.get(base + 2);
    let w2 = roots.get(base + 3);
    let w3 = roots.get(base + 4);
    let w4 = roots.get(base + 5);
    let bc = code as *const BuiltinCode;
    // pyre-only fallback: PyPy `BuiltinCode4` always has `fastfunc_4`.
    match unsafe { ((*bc).fastfunc_4, (*bc).wrapper.is_null()) } {
        (Some(fastfunc), true) => crate::host_seam::catch_sandbox_stub(|| fastfunc(w1, w2, w3, w4)),
        _ => unsafe { builtin_code_call(code, &[w1, w2, w3, w4]) },
    }
}

/// Record the type whose namespace this code object was installed in, so its
/// receiver is checked before the implementation runs.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
pub unsafe fn builtin_code_set_owner(obj: PyObjectRef, owner: &'static MethodOwner) {
    unsafe { (*(obj as *mut BuiltinCode)).owner = owner };
}

/// Record the type a `__new__` carrier belongs to, so the call path can run
/// `tp_new_wrapper`'s tests against it.  Stamped beside
/// `function_set_new_self`, from which it takes both its value and its
/// first-writer rule: an inherited `__new__` keeps the ancestor's stamp.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`; `w_type` to a valid type.
pub unsafe fn builtin_code_set_new_self(obj: PyObjectRef, w_type: PyObjectRef) {
    unsafe {
        let code = &mut *(obj as *mut BuiltinCode);
        if code.new_self.is_null() {
            code.new_self = w_type;
        }
    }
}

/// `tp_new_wrapper`'s tests for a first argument that is not the defining type.
///
/// The arity refusal is the wrapper's own; the two that follow it — non-type
/// and not-a-subtype — are `check_new_subtype`, where PyPy keeps them and
/// which `object.__new__` and `int.__new__` already reach.
///
/// The layout test that closes `object.__new__(dict)` is deliberately not run
/// here.  `type_call` reaches `type->tp_new` directly rather than through the
/// `__new__` descriptor, so an ordinary `T(...)` never meets it, and pyre
/// routes construction through this very carrier.  The constructors that need
/// it keep calling `check_user_subclass` themselves.  The exceptions are tested
/// here, by `tp_new` instead of the layout: `which_new_to_call` has selected
/// the `__new__` that an ordinary `T(...)` runs, so the test accepts it.
///
/// Looked inside like `check_user_subclass`: the answer folds on the trace,
/// and only the refusal is an opaque call.
pub(crate) fn tp_new_wrapper_check(
    new_self: PyObjectRef,
    cls: PyObjectRef,
) -> Result<(), crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let self_slot = roots.pin_roots(&[new_self, cls]);
    let cls_slot = self_slot + 1;
    if !cls.is_null()
        && unsafe { pyre_object::is_type(roots.get(cls_slot)) }
        && tp_new_accepts(roots.get(self_slot), roots.get(cls_slot))
    {
        return Ok(());
    }
    tp_new_wrapper_refuse(roots.get(self_slot), roots.get(cls_slot))?;
    Ok(())
}

/// Whether `new_self.__new__` may allocate `cls`. Both types are promoted, and
/// a pair with version tags goes through [`pure_tp_new_accepts`] under the JIT,
/// as in `W_TypeObject.issubtype`.
fn tp_new_accepts(new_self: PyObjectRef, cls: PyObjectRef) -> bool {
    let new_self = majit_metainterp::jit::promote(new_self);
    let cls = majit_metainterp::jit::promote(cls);
    if majit_metainterp::jit::we_are_jitted() {
        let version_tag1 = unsafe { crate::baseobjspace::w_type_version_tag(new_self) };
        let version_tag2 = unsafe { crate::baseobjspace::w_type_version_tag(cls) };
        if version_tag1 != 0 && version_tag2 != 0 {
            return pure_tp_new_accepts(new_self, cls, version_tag1, version_tag2);
        }
    }
    tp_new_accepts_uncached(new_self, cls)
}

/// [`tp_new_accepts_uncached`], keyed on both version tags. Changes of
/// `__bases__` anywhere on the MRO change the tag.
#[inline(never)]
#[majit_macros::elidable]
fn pure_tp_new_accepts(
    new_self: PyObjectRef,
    cls: PyObjectRef,
    _version_tag1: u64,
    _version_tag2: u64,
) -> bool {
    tp_new_accepts_uncached(new_self, cls)
}

/// Whether the `__new__` of `new_self` may allocate `cls`, a type: `cls` is a
/// subtype, and an exception class also inherits the same `tp_new`.
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn tp_new_accepts_uncached(new_self: PyObjectRef, cls: PyObjectRef) -> bool {
    use pyre_object::interp_exceptions as exc;
    if exc::inherits_tp_new_directly(new_self, cls) {
        return true;
    }
    if !unsafe { pyre_object::w_type_issubtype(cls, new_self) } {
        return false;
    }
    let base_exception = exc::lookup_exc_class_for_kind(exc::ExcKind::BaseException);
    !unsafe { pyre_object::w_type_issubtype(new_self, base_exception) }
        || exc::exc_shares_tp_new(new_self, cls)
}

/// The error for a `cls` that [`tp_new_wrapper_check`] does not accept.
#[cold]
#[majit_macros::dont_look_inside]
fn tp_new_wrapper_refuse(
    new_self: PyObjectRef,
    cls: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let self_slot = roots.pin_roots(&[new_self, cls]);
    let cls_slot = self_slot + 1;
    if cls.is_null() {
        let self_name = unsafe { pyre_object::w_type_get_name(roots.get(self_slot)) };
        return Err(crate::PyError::type_error(format!(
            "{self_name}.__new__(): not enough arguments"
        )));
    }
    crate::typedef::check_new_subtype(roots.get(self_slot), roots.get(cls_slot))?;
    let static_base = crate::call::static_new_base(roots.get(cls_slot));
    let static_name = unsafe { pyre_object::w_type_get_name(static_base) };
    let self_name = unsafe { pyre_object::w_type_get_name(roots.get(self_slot)) };
    let name = unsafe { pyre_object::w_type_get_name(roots.get(cls_slot)) };
    Err(crate::PyError::type_error(format!(
        "{self_name}.__new__({name}) is not safe, use {static_name}.__new__()"
    )))
}

/// Receiver presence and `__new__` (`tp_new_wrapper`) half of
/// `method_check_args`'s `descr_check`. Does not read `owner.is_instance`:
/// that layout test lives in the generated `__fastfunc_*` body
/// (`descr_self_interp_w`) and in [`builtin_code_check_receiver`].
///
/// It runs ahead of the clinic's argument parsing, so a call that is wrong in
/// both respects reports the receiver — `deque.appendleft(x=1)` reports the
/// missing receiver rather than the keyword. A `*args` signature would bind
/// an absent receiver successfully, so presence stays in the dispatcher.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub(crate) unsafe fn builtin_code_check_receiver_present(
    code: *const BuiltinCode,
    positional: &[PyObjectRef],
) -> Result<(), crate::PyError> {
    // A `__new__` carrier takes the class to instantiate where a method takes
    // its receiver, so it is `tp_new_wrapper`'s tests that apply, not
    // `descr_check`'s.  The two are exclusive: `stamp_method_owners` leaves a
    // carrier's `owner` null.
    let new_self = unsafe { (*code).new_self };
    if !new_self.is_null() {
        let cls = positional.first().copied().unwrap_or(pyre_object::PY_NULL);
        // Constructing the defining type itself is the common call and passes
        // every test, so it answers on a pointer compare and never reaches the
        // walks below.  `check_user_subclass` early-returns on the same
        // identity; the test is repeated here to keep the whole cold path,
        // messages included, behind one opaque call.
        if !std::ptr::eq(cls, new_self) {
            tp_new_wrapper_check(new_self, cls)?;
        }
        return Ok(());
    }
    let owner = unsafe { (*code).owner };
    if owner.is_null() {
        return Ok(());
    }
    // `Arguments::_parse` lays out every declared slot and leaves the
    // ones the call did not fill as `PY_NULL`, so a descriptor invoked with no
    // receiver at all arrives with its `self` slot present but empty.  Reading
    // that slot as an argument reported a missing receiver as a foreign one,
    // and let a receiverless call past an owner carrying no layout test.
    let receiver = positional.first().copied().filter(|r| !r.is_null());
    if receiver.is_none() {
        let owner = unsafe { &*owner };
        receiver_mismatch(owner.type_name, unsafe { (*code).name }, None)?;
    }
    Ok(())
}

/// `method_check_args`'s `descr_check` half: the receiver a descriptor was
/// published for has to be present and of the owning type.
///
/// Presence and `__new__` are [`builtin_code_check_receiver_present`]. This
/// function then runs `owner.is_instance`. Look-inside dispatchers call only
/// the presence half; the generated `__fastfunc_*` body runs the layout test.
/// Residual paths ([`builtin_code_call`], keyword dispatch,
/// [`builtin_code_binding_error`]) still run the full check here.
///
/// A call that is wrong in both respects reports the receiver —
/// `BytesIO.seek(1, 2, 3, 4)` names the `int`, not the count.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
pub(crate) unsafe fn builtin_code_check_receiver(
    code: *const BuiltinCode,
    positional: &[PyObjectRef],
) -> Result<(), crate::PyError> {
    unsafe { builtin_code_check_receiver_present(code, positional) }?;
    let owner = unsafe { (*code).owner };
    if owner.is_null() {
        return Ok(());
    }
    let receiver = positional.first().copied().filter(|r| !r.is_null());
    let owner = unsafe { &*owner };
    if let Some(receiver) = receiver {
        // The call reads its function from the `is_instance` field, so the
        // call family is that field's value set (`rpbc.py
        // FunctionReprBase.call`).
        let accepted = match owner.is_instance {
            Some(is_instance) => unsafe { is_instance(receiver) },
            None => true,
        };
        if accepted {
            return Ok(());
        }
    }
    receiver_mismatch(owner.type_name, unsafe { (*code).name }, receiver)?;
    Ok(())
}

/// Invoke a `BuiltinCode` after applying the receiver and arity checks its
/// registration requires.  Every dispatch path — the interpreter's call paths,
/// the JIT's residual call, and the bound-method fast paths — goes through
/// here, so a call can never reach the implementation with an unchecked
/// receiver or a slice the implementation is not written for.
///
/// Roots nothing of its own: `args` is a native slice the collector does not
/// update, and the implementation it dispatches to runs Python.  Every caller
/// therefore has to publish `[obj, args...]` on the shadow stack and read the
/// slice back from it, so the set stays live for the whole body and the slice
/// is current at entry.  `dropvalues()` retires the frame slots that would
/// otherwise root a peeked argument, so a frame dispatch has to publish before
/// it drops, not after.
///
/// Residual in the JIT: its body hands `args` to the builtin's Rust-ABI
/// `func` / `wrapper.call` through an indirect call, and a slice argument
/// through an indirect call has no word-ABI lowering. `gateway.py
/// BuiltinCode.funcrun` is traced upstream and only the fastcall itself is
/// a residual call; that shape needs the builtin bodies to expose word-ABI
/// entry points.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
///
/// `gateway.py` `interp_internal_space_call` / `BuiltinCode.__call__`.
/// The body calls `self.func` (or `wrapper.call`) through a runtime
/// pointer inside `host_seam::catch_sandbox_stub`. `func_args0` /
/// `func_args1` are not read here. `fastfunc_N` is the `make_fastfunc`
/// family used by `fastcall_N`; this slow path stays residual.
#[majit_macros::dont_look_inside]
#[inline(never)]
pub unsafe fn builtin_code_call(
    obj: PyObjectRef,
    args: &[PyObjectRef],
) -> Result<PyObjectRef, crate::PyError> {
    // `blackhole.py` `registers_r` are GC fields rewritten in place. The
    // `&[PyObjectRef]` the caller formed is a Copy of those words; a
    // Trace-pool collect that recorded this CALL leaves the slice
    // from-space. Publish before any check that can allocate, then reread
    // for the body.
    let n = args.len();
    let roots = pyre_object::gc_roots::push_roots();
    // `ShadowStackFrameworkGCTransformer.push_roots` writes the whole
    // livevar set before the safepoint: publish `obj` and `args` as one
    // run, then normalize once.
    let obj_slot = roots.publish(&[obj]);
    let args_base = roots.publish(args);
    roots.normalize(obj_slot, 1 + n);
    let mut live_args = Vec::with_capacity(n);
    for i in 0..n {
        live_args.push(roots.get(args_base + i));
    }
    // `publish` / the Vec can allocate; re-read the BuiltinCode from its
    // slot so `check_receiver` sees a to-space pointer.
    let code = roots.get(obj_slot) as *const BuiltinCode;
    // Wrap is positional. Keywords stay on `Arguments` for passthrough /
    // Signature entries; remaining HOPELESS CALL_KW already rejects them.
    unsafe { builtin_code_check_receiver(code, &live_args) }?;
    for i in 0..n {
        live_args[i] = roots.get(args_base + i);
    }
    let code = roots.get(obj_slot) as *const BuiltinCode;
    let positional: &[PyObjectRef] = &live_args;
    // The receiver the two argument refusals below name, read the same way
    // the check above reads it: an unfilled `self` slot is `PY_NULL`, not an
    // argument the call supplied.
    let receiver = positional.first().copied().filter(|r| !r.is_null());
    // eval.py:16-23 — a `fast_natural_arity` of 0..=4 is the exact positional
    // count the implementation was registered for; `HOPELESS`,
    // `PASSTHROUGHARGS1` and the `FLATPYCALL` bit all exceed 4.  A body with a
    // fixed arity indexes its slice directly, so a call that supplies a
    // different number of arguments is rejected before the body runs.
    let arity = unsafe { (*code).fast_natural_arity } as usize;
    if arity <= 4 && positional.len() != arity {
        // A keyword call binds through `parse_obj` first and then hands this
        // function the filled scope (`scope_length` slots, omitted kw-only as
        // `PY_NULL`).  `fast_natural_arity` is the no-keyword `fastcall_N`
        // count, so it does not match that bound slice; the binder already
        // rejected a surplus positional.
        let already_bound = unsafe {
            (*code)
                .sig
                .as_ref()
                .is_some_and(|sig| positional.len() == sig.scope_length())
        };
        if !already_bound {
            return Err(arity_mismatch(
                unsafe { &*code },
                receiver,
                arity,
                arity,
                positional.len(),
            ));
        }
    }
    // `get_func_to_call`: a wrapper answers with the slot it was published
    // with, and every other builtin with the body it was registered with.
    for i in 0..n {
        live_args[i] = roots.get(args_base + i);
    }
    let code = roots.get(obj_slot) as *const BuiltinCode;
    let wrapper = unsafe { (*code).wrapper };
    if wrapper.is_null() {
        return crate::host_seam::catch_sandbox_stub(|| unsafe { ((*code).func)(&live_args) });
    }
    let wrapper = unsafe { &*wrapper };
    crate::host_seam::catch_sandbox_stub(|| (wrapper.call)(wrapper.slot, &live_args))
}

/// Whether [`builtin_code_call`] would dispatch straight to `((*code).func)(args)`
/// rather than `wrapper.call`. Passthrough `func_args0` / `func_args1` are
/// not read by [`builtin_code_call`]; they override `funcrun_obj` upstream
/// (`BuiltinCodePassThroughArguments0.funcrun` / `Arguments1.funcrun_obj`)
/// and need an `Arguments` object, not a bound scope.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode`.
#[inline]
unsafe fn builtin_code_activation_can_run(code: *const BuiltinCode) -> bool {
    let activation = unsafe { (*code).activation };
    !activation.is_null()
        && unsafe { (*code).wrapper }.is_null()
        && unsafe { (*code).func_args0 }.is_none()
        && unsafe { (*code).func_args1 }.is_none()
}

/// `gateway.py BuiltinCode.funcrun_obj`:
/// `scope_w = args.parse_obj(w_obj, func.qualname, self.sig, func.defs_w,
/// func.w_kw_defs, self.minargs)`, then `activation._run(space, scope_w)`.
/// `w_obj` is null for upstream's None.
///
/// A bind that fails is reported by [`builtin_code_binding_error`]. The
/// presence of a receiver ([`builtin_code_check_receiver_present`]) is the
/// caller's check, before this call.
///
/// # Safety
/// `func` must point to a valid `Function` whose code is a `BuiltinCode` with
/// a `sig`.
pub unsafe fn builtin_code_funcrun_obj(
    func: PyObjectRef,
    w_obj: PyObjectRef,
    args: &crate::argument::Arguments,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let func_slot = roots.publish(&[
        func,
        w_obj,
        args.arguments_w as PyObjectRef,
        args.keyword_names_w as PyObjectRef,
        args.keywords_w as PyObjectRef,
    ]);
    roots.normalize(func_slot, 5);
    let func = roots.get(func_slot);
    let w_obj = roots.get(func_slot + 1);
    let args = &crate::argument::Arguments {
        arguments_w: roots.get(func_slot + 2) as *mut pyre_object::FixedObjectArray,
        keyword_names_w: roots.get(func_slot + 3) as *mut pyre_object::FixedObjectArray,
        keywords_w: roots.get(func_slot + 4) as *mut pyre_object::FixedObjectArray,
        jit_few_keywords: args.jit_few_keywords,
        methodcall: args.methodcall,
    };
    let obj = unsafe { crate::getcode(func) } as PyObjectRef;
    let sig = unsafe { builtin_code_get_signature(obj) }.expect("BuiltinCode.sig");
    let defs_w = unsafe { crate::function_get_defaults(func) };
    let ndef = unsafe { crate::function::function_list_len(defs_w) };
    let w_kw_defs = unsafe { crate::function_get_kwdefaults(func) };
    let bound = args._parse(w_obj, sig, defs_w, w_kw_defs, 0);
    let obj = unsafe { crate::getcode(roots.get(func_slot)) } as PyObjectRef;
    match bound {
        Ok(scope_w) => unsafe { builtin_code_run_scope(obj, scope_w) },
        Err(err) => Err(unsafe {
            builtin_code_binding_error(
                obj,
                sig,
                roots.get(func_slot + 1),
                roots.get(func_slot + 2),
                roots.get(func_slot + 3),
                ndef,
                err,
            )
        }),
    }
}

/// `gateway.py BuiltinCode.funcrun_obj` after its `args.parse_obj`:
/// `activation._run(space, scope_w)`. Look-inside (no `dont_look_inside`,
/// no `not_rpython`). `scope_w` is the bound `_parse` array as one GCREF.
///
/// The run route is taken only when [`builtin_code_call`] would go
/// straight to `func`: a stamped `activation`, no slot `wrapper`, no
/// passthrough `func_args0`/`func_args1`. Those leftover shapes need a
/// host slice of the bound scope (`wrapper.call`, arity-on-slice) and stay
/// on [`builtin_code_call_scope`]. Receiver / `new_self` checks already ran
/// on the positional bind path (`builtin_code_check_receiver_present`); a
/// generated `run` body does the owner `descr_check` on named slots. The `run`
/// call sits inside `host_seam::catch_sandbox_stub`, the same closure shape
/// `builtin_code_fastcall_1` uses around `fastfunc`. Nothing between entry
/// and `run` / `call_scope` can collect (`BuiltinCode.funcrun_obj` holds no
/// roots there).
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`. `scope_w` is null or a
/// `FixedObjectArray`.
pub unsafe fn builtin_code_run_scope(
    obj: PyObjectRef,
    scope_w: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let code = obj as *const BuiltinCode;
    if unsafe { builtin_code_activation_can_run(code) } {
        let activation = unsafe { (*code).activation };
        crate::host_seam::catch_sandbox_stub(|| unsafe { ((*activation).run)(scope_w) })
    } else {
        unsafe { builtin_code_call_scope(obj, scope_w) }
    }
}

/// `gateway.py BuiltinCode.funcrun_obj`: `scope_w = args.parse_obj(...)`;
/// `activation._run(space, scope_w)`.
///
/// Bind-path sibling of [`builtin_code_call`]. The `_parse` array is one
/// GC word. The host `&[PyObjectRef]` view is formed only in this
/// `not_rpython` helper and is never returned; [`builtin_code_call`] then
/// copies the items into the rooted `live_args` buffer the `BuiltinCodeFn`
/// reads. A moving collection cannot relocate that buffer, so the callee
/// does not hold an interior view of the array across a collect.
#[majit_macros::not_rpython]
pub unsafe fn builtin_code_call_scope(
    obj: PyObjectRef,
    scope_w: PyObjectRef,
) -> Result<PyObjectRef, crate::PyError> {
    let roots = pyre_object::gc_roots::push_roots();
    let obj_slot = roots.publish(&[obj]);
    let arr_slot = roots.publish(&[scope_w]);
    roots.normalize(obj_slot, 2);
    let obj = roots.get(obj_slot);
    let arr = roots.get(arr_slot);
    let args: &[PyObjectRef] = if arr.is_null() {
        &[]
    } else {
        unsafe { (*(arr as *const pyre_object::FixedObjectArray)).as_slice() }
    };
    unsafe { builtin_code_call(obj, args) }
}

/// One-word residual ABI for [`builtin_code_call_scope`]. `PyResult` is a
/// nullable object plus `ResidualError`.
pub extern "C" fn builtin_code_call_scope_jit_abi(obj: PyObjectRef, scope_w: PyObjectRef) -> i64 {
    crate::jit_word_adapter::JitWordRet::into_reg(unsafe { builtin_code_call_scope(obj, scope_w) })
}

/// The `BuiltinCodeFn` a builtin function object was registered with, when
/// calling it *is* invoking that function and nothing else: no receiver
/// `owner` to typecheck, no slot `wrapper` standing in for the body, and a
/// declared arity of exactly `arity`.  For that shape
/// [`builtin_code_call`] reduces to `((*code).func)(args)`, and
/// `builtin_code_call_positional` binds nothing because the arity is not
/// `HOPELESS`.
///
/// The gateway's receiver / arity / keyword checks stand in front of a body
/// for a caller that could get any of them wrong, which a Python caller can.
/// An interp-level caller that already holds the arguments in the order the
/// body declares them is the case `typedef.py` spells as a direct RPython
/// call — `self.fget(self, space, w_obj)` — where pyre would otherwise route
/// through `space.call_function`.  Everything else answers `None` and stays on
/// the dispatcher.
///
/// # Safety
/// `callable` must be a live object.
pub unsafe fn builtin_fixed_arity_fn(callable: PyObjectRef, arity: u16) -> Option<BuiltinCodeFn> {
    if !unsafe { crate::is_function(callable) } {
        return None;
    }
    let code = unsafe { crate::function_get_code(callable) } as PyObjectRef;
    if !unsafe { is_builtin_code(code) } {
        return None;
    }
    let code = code as *const BuiltinCode;
    // SAFETY: `is_builtin_code` proved the layout.
    unsafe {
        if (*code).fast_natural_arity != arity
            || !(*code).owner.is_null()
            || !(*code).wrapper.is_null()
        {
            return None;
        }
        Some((*code).func)
    }
}

/// Wording for a keyword passed to a positional-only builtin.  A slot wrapper
/// reports itself as `wrapper NAME()`; everything else uses its qualified
/// name, the same split [`arity_mismatch`] draws.
#[cold]
#[inline(never)]
fn no_keyword_arguments(code: &BuiltinCode, receiver: Option<PyObjectRef>) -> crate::PyError {
    let (owner, qualname) = builtin_names(code, receiver);
    let name = code.name;
    let subject = match owner {
        Some(owner) if is_slot_wrapper(owner.type_name, name) => format!("wrapper {name}"),
        _ => qualname,
    };
    crate::PyError::type_error(format!("{subject}() takes no keyword arguments"))
}

/// The name a builtin reports itself under: a module-level builtin
/// `module.name` — bare for `builtins`, whose module prefix is left off — and
/// a descriptor `TYPE.name`.
///
/// TYPE is the receiver itself when the receiver IS a type: `int.mro` is a
/// bound `builtin_function_or_method` over a method of `type`, and a bound
/// builtin reports the qualname of the class it is bound to
/// (`int.mro() takes no arguments`).
///
/// Otherwise TYPE is the class that *declares* the method, which is what a
/// `method_descriptor` reports — `MyList([1]).append()` is `list.append()`,
/// naming `list` and not the receiver's own class.  Binding a method to a
/// name first (`f = MyList([1]).append`) produces the other callable kind and
/// reports `MyList.append()`; pyre hands out one callable kind and so takes
/// the declaring class, the form both call syntaxes reach.
/// The qualifier a descriptor of `type_name` reports itself under.
///
/// `type_ready_fill_dict` names a static type's methods after the last
/// component of `tp_name`, so `array.array.tolist.__qualname__` is
/// `array.tolist` and `_io.BytesIO.getvalue.__qualname__` is
/// `BytesIO.getvalue`.  The wordings that name the *type* rather than the
/// callable keep the whole `tp_name` instead — `descriptor 'tolist' for
/// 'array.array' objects` — so only the qualified-name forms come through
/// here.  Undotted names pass through unchanged.
///
/// Only a `tp_name` is shortened this way.  A class object read off the
/// receiver already carries its own `__qualname__`, whose dots are part of
/// the name.
/// `dont_look_inside`: the suffix is a `str` index, which has no
/// registered graph. The result is the same `&str` either way.
#[majit_macros::dont_look_inside]
#[inline(never)]
fn method_qualifier(type_name: &str) -> &str {
    let bytes = type_name.as_bytes();
    let mut i = bytes.len();
    while i > 0 {
        i -= 1;
        if bytes[i] == b'.' {
            return &type_name[i + 1..];
        }
    }
    type_name
}

fn builtin_names(
    code: &BuiltinCode,
    receiver: Option<PyObjectRef>,
) -> (Option<&'static MethodOwner>, String) {
    let owner = unsafe { code.owner.as_ref() };
    let qualname = match owner {
        None if code.module.is_empty() || code.module == "builtins" => code.name.to_string(),
        None => format!("{}.{}", code.module, code.name),
        Some(owner) => {
            // `meth_get__qualname__` reads the receiver class's own
            // `__qualname__`, which keeps every dot a nested or dotted class
            // name carries; only a static type's `tp_name` is shortened.
            let ty = match receiver {
                Some(r) if unsafe { pyre_object::typeobject::is_type(r) } => unsafe {
                    pyre_object::w_type_get_qualname(r)
                },
                _ => Wtf8::new(method_qualifier(owner.type_name)),
            };
            format!("{ty}.{}", code.name)
        }
    };
    (owner, qualname)
}

/// Wording for a call whose positional count does not match the
/// implementation's.  A builtin is reported under the convention its C
/// counterpart is written in, which for a fixed-arity implementation follows
/// from the argument count alone once the receiver is discounted:
///
/// - two or more arguments is argument-clinic's `_PyArg_CheckPositional`:
///   `NAME expected N arguments, got M`, under the BARE name — this is the
///   form for slot wrappers too (`__setitem__ expected 2 arguments, got 0`);
/// - one argument on a slot wrapper drops the name entirely
///   (`expected 1 argument, got 2`), because the wrapper stands in front of
///   every type's slot;
/// - otherwise no arguments is `METH_NOARGS`
///   (`NAME() takes no arguments (M given)`) and exactly one is `METH_O`
///   (`NAME() takes exactly one argument (M given)`).
///
/// With `required < total` the message names the bound the call missed
/// (`crc32 expected at most 2 arguments, got 3`), and the ternary power slots
/// name both (`expected 1 or 2 arguments, got 3`).  The buffer slots are
/// `PyArg_UnpackTuple` parses, which keep the name for one argument as well.
#[cold]
#[inline(never)]
fn arity_mismatch(
    code: &BuiltinCode,
    receiver: Option<PyObjectRef>,
    required: usize,
    total: usize,
    given: usize,
) -> crate::PyError {
    let (owner, qualname) = builtin_names(code, receiver);
    // A descriptor's slice leads with the receiver; every wording below counts
    // the arguments after it.
    let skip = usize::from(owner.is_some());
    let least = required.saturating_sub(skip);
    let declared = total.saturating_sub(skip);
    let supplied = given.saturating_sub(skip);
    let name = code.name;
    let slot = owner.is_some_and(|owner| is_slot_wrapper(owner.type_name, name));
    let message = if least < declared && slot && matches!(name, "__pow__" | "__rpow__") {
        format!("expected {least} or {declared} arguments, got {supplied}")
    } else if least < declared {
        let (at, bound) = if supplied > declared {
            ("at most", declared)
        } else {
            ("at least", least)
        };
        let plural = if bound == 1 { "" } else { "s" };
        format!("{name} expected {at} {bound} argument{plural}, got {supplied}")
    } else if declared >= 2 {
        format!("{name} expected {declared} arguments, got {supplied}")
    } else if matches!(name, "__buffer__" | "__release_buffer__") {
        format!("{name} expected 1 argument, got {supplied}")
    } else if slot {
        format!(
            "expected {declared} argument{}, got {supplied}",
            if declared == 1 { "" } else { "s" }
        )
    } else if declared == 0 {
        format!("{qualname}() takes no arguments ({supplied} given)")
    } else {
        format!("{qualname}() takes exactly one argument ({supplied} given)")
    };
    crate::PyError::type_error(message)
}

/// A `Signature` binding error for a method descriptor whose receiver is its
/// only positional parameter and whose other parameters are keyword-only
/// (`list.sort($self, /, *, key=None, reverse=False)`).  Such a method is an
/// argument-clinic `_PyArg_UnpackKeywords` parse under its bare name, so its
/// errors take that wording.
///
/// A signature with positional-only parameters alone states a count and no
/// name, so its errors are the ones a fixed arity gives: [`arity_mismatch`],
/// and [`no_keyword_arguments`] whatever the count is. `ndef` is the length of
/// `Function.defs_w`.
///
/// `[3.15-spec]` `ArgErrTooMany` / `ArgErrMissing` (`argument.py`) word these
/// `takes N positional arguments but M were given` / `missing N required
/// positional arguments`; 3.15t prints `get_ident() takes no arguments (1
/// given)`, `Random.getstate() takes no arguments (1 given)` and `crc32
/// expected at most 2 arguments, got 3`.
///
/// Every other shape, a constructor's `cls` included, keeps the wording
/// `call::rewrite_builtin_binding_error` gives.  A method's arguments lead with
/// the receiver.
///
/// The bind path tests only presence before `_parse`. A foreign receiver is
/// still reported before the binding error, so the full owner layout test
/// ([`builtin_code_check_receiver`]) runs here first.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[cold]
#[inline(never)]
#[majit_macros::dont_look_inside]
pub unsafe fn builtin_code_binding_error(
    obj: PyObjectRef,
    sig: &Signature,
    w_obj: PyObjectRef,
    arguments_w: PyObjectRef,
    keyword_names_w: PyObjectRef,
    ndef: usize,
    err: crate::PyError,
) -> crate::PyError {
    let roots = pyre_object::gc_roots::push_roots();
    let obj_slot = roots.publish(&[obj, w_obj, arguments_w, keyword_names_w, err.as_gc_ref()]);
    let w_obj_slot = obj_slot + 1;
    let arguments_slot = obj_slot + 2;
    let keyword_names_slot = obj_slot + 3;
    let err_slot = obj_slot + 4;
    roots.normalize(obj_slot, 5);
    let obj = roots.get(obj_slot);
    let w_obj = roots.get(w_obj_slot);
    let arguments_w = roots.get(arguments_slot);
    let mut pos_args = crate::call::fixed_array_items(arguments_w);
    if !w_obj.is_null() {
        pos_args.insert(0, w_obj);
    }
    if let Err(e) = unsafe { builtin_code_check_receiver(obj as *const BuiltinCode, &pos_args) } {
        return e;
    }
    // `w_obj`, or the first positional argument.
    let receiver = || {
        let w_obj = roots.get(w_obj_slot);
        if w_obj.is_null() {
            crate::call::fixed_array_items(roots.get(arguments_slot))
                .first()
                .copied()
        } else {
            Some(w_obj)
        }
    };
    let npos = pos_args.len();
    let fname = unsafe { builtin_code_call_name(roots.get(obj_slot), receiver()) };
    let mut err = err;
    err.reload(&roots, err_slot);
    let names_now = crate::call::fixed_array_items(roots.get(keyword_names_slot));
    let nkw = names_now.len();
    let mut err =
        crate::call::rewrite_builtin_binding_error(sig, &fname, npos, nkw, ndef, &names_now, err);
    let err_slot = err.pin(&roots);
    let obj = roots.get(obj_slot);
    let code = unsafe { &*(obj as *const BuiltinCode) };
    let total = sig.num_argnames();
    let positional_only = sig.varargname.is_none()
        && sig.kwargname.is_none()
        && sig.kwonlyargcount == 0
        && sig.posonlyargcount == total
        && sig.argnames.first().map(|name| name.as_ref()) != Some("cls");
    if positional_only && matches!(err.kind, crate::PyErrorKind::TypeError) {
        let required = total.saturating_sub(ndef);
        if nkw > 0 {
            return no_keyword_arguments(code, receiver());
        }
        if npos < required || npos > total {
            return arity_mismatch(code, receiver(), required, total, npos);
        }
        err.reload(&roots, err_slot);
        return err;
    }
    let keyword_only_method = !code.owner.is_null()
        && sig.varargname.is_none()
        && sig.kwargname.is_none()
        && sig.posonlyargcount == 1
        && sig.num_argnames() == 1
        && sig.kwonlyargcount > 0;
    if !keyword_only_method {
        err.reload(&roots, err_slot);
        return err;
    }
    let kw_names: Vec<rustpython_wtf8::Wtf8Buf> =
        crate::call::fixed_array_items(roots.get(keyword_names_slot))
            .into_iter()
            .map(crate::call::keyword_name_text)
            .collect();
    let obj = roots.get(obj_slot);
    err.reload(&roots, err_slot);
    let code = unsafe { &*(obj as *const BuiltinCode) };
    let kwonly: Vec<&str> = sig.argnames[1..].iter().map(|name| name.as_ref()).collect();
    crate::builtins::clinic_keyword_only_error(
        code.name,
        &kwonly,
        npos.saturating_sub(1),
        &kw_names,
    )
    .unwrap_or(err)
}

/// Build the keyword-rejection error for a fixed-count BuiltinCode, for a
/// caller that rejects the keyword before it reaches [`builtin_code_call`].
/// `receiver` is the call's first positional argument, if any.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_no_keyword_arguments(
    obj: PyObjectRef,
    receiver: Option<PyObjectRef>,
) -> crate::PyError {
    unsafe { no_keyword_arguments(&*(obj as *const BuiltinCode), receiver) }
}

/// Python 3.14 fills a type's slots with `wrapper_descriptor`s and its
/// `tp_methods` with `method_descriptor`s, and the two kinds word their
/// receiver errors differently, so only the slot names need listing — every
/// other name is an ordinary method.  `__contains__` and `__getitem__` are
/// slots everywhere except on the types that expose them through `tp_methods`.
pub(crate) fn is_slot_wrapper(type_name: &str, name: &str) -> bool {
    match name {
        "__contains__" => !matches!(
            type_name,
            "dict" | "frozendict" | "set" | "frozenset" | "FrameLocalsProxy"
        ),
        "__getitem__" => !matches!(
            type_name,
            "dict" | "frozendict" | "list" | "FrameLocalsProxy"
        ),
        _ => matches!(
            name,
            "__abs__"
                | "__add__"
                | "__aiter__"
                | "__and__"
                | "__anext__"
                | "__await__"
                | "__bool__"
                | "__buffer__"
                | "__call__"
                | "__del__"
                | "__delattr__"
                | "__delete__"
                | "__delitem__"
                | "__divmod__"
                | "__eq__"
                | "__float__"
                | "__floordiv__"
                | "__ge__"
                | "__get__"
                | "__getattribute__"
                | "__gt__"
                | "__hash__"
                | "__iadd__"
                | "__iand__"
                | "__ifloordiv__"
                | "__ilshift__"
                | "__imatmul__"
                | "__imod__"
                | "__imul__"
                | "__index__"
                | "__init__"
                | "__int__"
                | "__invert__"
                | "__ior__"
                | "__ipow__"
                | "__irshift__"
                | "__isub__"
                | "__iter__"
                | "__itruediv__"
                | "__ixor__"
                | "__le__"
                | "__len__"
                | "__lshift__"
                | "__lt__"
                | "__matmul__"
                | "__mod__"
                | "__mul__"
                | "__ne__"
                | "__neg__"
                | "__next__"
                | "__or__"
                | "__pos__"
                | "__pow__"
                | "__radd__"
                | "__rand__"
                | "__rdivmod__"
                | "__release_buffer__"
                | "__repr__"
                | "__rfloordiv__"
                | "__rlshift__"
                | "__rmatmul__"
                | "__rmod__"
                | "__rmul__"
                | "__ror__"
                | "__rpow__"
                | "__rrshift__"
                | "__rshift__"
                | "__rsub__"
                | "__rtruediv__"
                | "__rxor__"
                | "__set__"
                | "__setattr__"
                | "__setitem__"
                | "__str__"
                | "__sub__"
                | "__truediv__"
                | "__xor__"
        ),
    }
}

/// Build the TypeError an unbound descriptor raises for a missing or
/// foreign receiver.  Cold: it runs only on the failing call.
///
/// `ty` is the owning type's `tp_name`, which `descr_check` spells whole
/// while `_PyObject_FunctionStr` shortens it to the last component, so
/// `_io.BytesIO.getvalue` reports `unbound method BytesIO.getvalue() needs
/// an argument` but `descriptor 'getvalue' for '_io.BytesIO' objects`.
///
/// A `getset_descriptor` refuses through `descr_check` as well, and its
/// property name is not a slot name, so it takes the same two method
/// wordings rather than the slot-wrapper pair.
///
/// `dont_look_inside` for the reason `method_arity_failure` and
/// `method_noarg_failure` carry it: the four wordings are built here so that
/// none of the formatting reaches a generated wrapper's JitCode, and the
/// residual reports its refusal through its own exception link rather than
/// handing the caller a `PyError` to materialise.  The refusal is the only
/// answer, so the `Ok` half is unreachable and the callers spell it `?`.
#[cold]
#[inline(never)]
#[majit_macros::dont_look_inside]
pub fn receiver_mismatch(
    ty: &str,
    name: &str,
    receiver: Option<PyObjectRef>,
) -> Result<PyObjectRef, crate::PyError> {
    let slot_wrapper = is_slot_wrapper(ty, name);
    let message = match receiver {
        None if slot_wrapper => format!("descriptor '{name}' of '{ty}' object needs an argument"),
        None => format!(
            "unbound method {}.{name}() needs an argument",
            method_qualifier(ty)
        ),
        Some(receiver) => {
            let received = crate::baseobjspace::object_functionstr_type_name(receiver);
            if slot_wrapper {
                format!("descriptor '{name}' requires a '{ty}' object but received a '{received}'")
            } else {
                format!(
                    "descriptor '{name}' for '{ty}' objects doesn't apply to a '{received}' object"
                )
            }
        }
    };
    Err(crate::PyError::type_error(message))
}

/// eval.py:16-23 — read `fast_natural_arity` from a BuiltinCode.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_get_fast_natural_arity(obj: PyObjectRef) -> u16 {
    unsafe { (*(obj as *const BuiltinCode)).fast_natural_arity }
}

/// Read the declared argument `Signature` from a BuiltinCode, or `None`
/// when the builtin is positional-only (`sig` is null — every builtin
/// today).  The pointee is leaked to `'static`, so the borrow is sound.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_get_signature(obj: PyObjectRef) -> Option<&'static Signature> {
    unsafe { (*(obj as *const BuiltinCode)).sig.as_ref() }
}

/// `BuiltinCodePassThroughArguments0.func__args__`, if this code is one.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_passthrough0(obj: PyObjectRef) -> Option<BuiltinCodePassThroughFn0> {
    unsafe { (*(obj as *const BuiltinCode)).func_args0 }
}

/// `BuiltinCodePassThroughArguments1.func__args__`, if this code is one.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_passthrough1(obj: PyObjectRef) -> Option<BuiltinCodePassThroughFn1> {
    unsafe { (*(obj as *const BuiltinCode)).func_args1 }
}

/// `gateway.py BuiltinCodePassThroughArguments1.funcrun_obj`:
/// `self.func__args__(space, w_obj, args)`. The receiver is checked here, as
/// the `except DescrMismatch` arm does upstream: a body reads the layout of
/// `w_obj` without testing it.
///
/// # Safety
/// `code` must point to a valid `BuiltinCode` whose `func_args1` is set.
#[pyre_macros::gc_roots]
pub unsafe fn builtin_code_passthrough1_funcrun_obj(
    code: PyObjectRef,
    w_obj: PyObjectRef,
    args: &crate::argument::Arguments,
) -> Result<PyObjectRef, crate::PyError> {
    unsafe { builtin_code_check_receiver(code as *const BuiltinCode, &[w_obj]) }?;
    match unsafe { (*(code as *const BuiltinCode)).func_args1 } {
        Some(func_args) => func_args(w_obj, args),
        None => {
            unreachable!("builtin_code_passthrough1_funcrun_obj on a non-passthrough BuiltinCode")
        }
    }
}

/// `W_PyCWrapperObject.func` plus `descr_call(..., __args__)`, when this
/// code is a keyword-accepting slot wrapper.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_wrapper_call_args(
    obj: PyObjectRef,
) -> Option<(*const std::ffi::c_void, WrapperCallArgsFn)> {
    let wrapper = unsafe { (*(obj as *const BuiltinCode)).wrapper };
    if wrapper.is_null() {
        return None;
    }
    let wrapper = unsafe { &*wrapper };
    wrapper.call_args.map(|call_args| (wrapper.slot, call_args))
}

/// Get the name of a built-in function.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_name(obj: PyObjectRef) -> &'static str {
    let func_obj = obj as *const BuiltinCode;
    unsafe { (*func_obj).name }
}

/// PyPy `Function.name` as presented to `Arguments.parse_obj`: a builtin
/// descriptor is qualified by the type that owns it, while a module builtin
/// uses the module spelling.  Signature binding happens before the generated
/// wrapper runs, so its error path must obtain the same name here rather than
/// falling back to `BuiltinCode.name` (`"__init__"`).
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_call_name(obj: PyObjectRef, receiver: Option<PyObjectRef>) -> String {
    let code = unsafe { &*(obj as *const BuiltinCode) };
    // `descr_init(self, space, args_w)` / `descr_new(space, w_subtype, args_w)`
    // reject keywords before the body. `_PyArg_NoKeywords` names the
    // receiver's own type (`ValueError()`, not `BaseException.__init__()`).
    if let Some(name) = starargs_constructor_type_name(code, receiver) {
        return name;
    }
    if let Some(name) = new_constructor_type_name(code, receiver) {
        return name;
    }
    builtin_names(code, receiver).1
}

/// Type name a `(self|cls, *args)` constructor reports in a keyword error.
///
/// The binder's ordinary qualname is `Type.__init__`. These two signatures
/// have no `**kwargs`, so the rejection is the type's own, and a subclass
/// that inherits the method reports its own name.
fn starargs_constructor_type_name(
    code: &BuiltinCode,
    receiver: Option<PyObjectRef>,
) -> Option<String> {
    let sig = unsafe { code.sig.as_ref() }?;
    let vararg_is_args = sig.varargname.as_deref() == Some("args");
    if !vararg_is_args
        || sig.kwargname.is_some()
        || sig.num_kwonlyargnames() != 0
        || sig.argnames.len() != 1
    {
        return None;
    }
    let arg0 = sig.argnames.first().map(|name| name.as_ref())?;
    if arg0 != "self" && arg0 != "cls" {
        return None;
    }
    let receiver = receiver.filter(|receiver| !receiver.is_null())?;
    if unsafe { pyre_object::typeobject::is_type(receiver) } {
        return Some(unsafe { pyre_object::w_type_get_qualname(receiver) }.to_string());
    }
    crate::typedef::r#type(receiver)
        .map(|tp| unsafe { pyre_object::w_type_get_name(tp.as_ptr()) }.to_string())
}

/// Clinic `tp_new` wrapper names the type (`int()`, not `int.__new__()`).
/// [3.14-spec] vs PyPy `descr_new` reporting `int.__new__()`.
fn new_constructor_type_name(code: &BuiltinCode, receiver: Option<PyObjectRef>) -> Option<String> {
    if code.name != "__new__" {
        return None;
    }
    let sig = unsafe { code.sig.as_ref() }?;
    if sig.argnames.first().map(|name| name.as_ref()) != Some("cls") {
        return None;
    }
    let receiver = receiver.filter(|receiver| !receiver.is_null())?;
    if unsafe { pyre_object::typeobject::is_type(receiver) } {
        return Some(unsafe { pyre_object::w_type_get_qualname(receiver) }.to_string());
    }
    crate::typedef::r#type(receiver)
        .map(|tp| unsafe { pyre_object::w_type_get_name(tp.as_ptr()) }.to_string())
}

/// `objspace.py` `ObjSpace.newtext_or_none`.
fn newtext_or_none(s: Option<&str>) -> PyObjectRef {
    match s {
        None => pyre_object::w_none(),
        Some(s) => pyre_object::w_str_new_managed(s),
    }
}

/// gateway.py `BuiltinCode.getdocstring` — `space.newtext_or_none(self.docstring)`.
///
/// # Safety
/// `obj` must point to a valid `BuiltinCode`.
#[inline]
pub unsafe fn builtin_code_get_docstring(obj: PyObjectRef) -> PyObjectRef {
    let code = unsafe { &*(obj as *const BuiltinCode) };
    newtext_or_none(code.docstring)
}

/// gateway.py GatewayCache.build() parity — wrap a BuiltinCodeFn as FunctionWithFixedCode.
///
/// Creates a BuiltinCode (Code object) and wraps it in a Function with
/// `can_change_code = false`, matching PyPy's:
///   `fn = FunctionWithFixedCode(space, code, None, defs, forcename=gateway.name)`
pub fn make_builtin_function(name: &'static str, func: BuiltinCodeFn) -> PyObjectRef {
    let code = builtin_code_new(name, func);
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `make_builtin_function` carrying the interpreter-level function's
/// docstring.  PyPy's `interp2app` reads this from `func.__doc__`; Rust
/// functions have no app-visible function object, so typedef registrations
/// pass the upstream literal explicitly.
pub fn make_builtin_function_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_with_doc(name, func, Some(docstring));
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `make_builtin_function_with_doc` for a caller that only sometimes has a
/// docstring to attach -- `None` leaves the code object without one, the way
/// `interp2app` does for a function whose `__doc__` is empty.
pub fn make_builtin_function_with_opt_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: Option<&'static str>,
) -> PyObjectRef {
    let code = builtin_code_new_with_doc(name, func, docstring);
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// GatewayCache.build parity for an interp2app carrying the text signature
/// produced by `interp2app._generate_text_signature`.
pub fn make_builtin_function_with_text_signature(
    name: &'static str,
    func: BuiltinCodeFn,
    text_signature: &'static str,
) -> PyObjectRef {
    // `gateway.py GatewayCache.build`: `fn.w_text_signature = space.newtext(text_sig)`.
    // `newtext` allocates; `ShadowStackFrameworkGCTransformer.push_roots` keeps
    // the newborn Function across it (`function_set_text_signature`).
    function_set_text_signature(make_builtin_function(name, func), Some(text_signature))
}

/// `make_builtin_function_with_text_signature` that also records an argument
/// `Signature` (`Some` routes through the keyword-binding constructor; `None`
/// falls back to the positional-only one).
pub fn make_builtin_function_with_text_signature_and_sig(
    name: &'static str,
    func: BuiltinCodeFn,
    text_signature: &'static str,
    signature: Option<Signature>,
) -> PyObjectRef {
    function_set_text_signature(
        make_builtin_function_maybe_sig(name, func, signature),
        Some(text_signature),
    )
}

/// Fixed-arity twin of `make_builtin_function_with_text_signature`.
pub fn make_builtin_function_with_arity_and_text_signature(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    text_signature: &'static str,
) -> PyObjectRef {
    function_set_text_signature(
        make_builtin_function_with_arity(name, func, arity),
        Some(text_signature),
    )
}

/// `GatewayCache.build`: `fn.w_text_signature = space.newtext(text_sig)` when
/// `_generate_text_signature` produced one.  The registrars of
/// `#[pyre_function]` module functions pass its `<name>_pyre_text_sig()`.
pub fn function_set_text_signature(
    function: PyObjectRef,
    text_signature: Option<&'static str>,
) -> PyObjectRef {
    let Some(text_signature) = text_signature else {
        return function;
    };
    let _roots = pyre_object::gc_roots::push_roots();
    let function_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(function);
    let w_text_signature = pyre_object::w_str_new(text_signature);
    let function = pyre_object::gc_roots::shadow_stack_get(function_slot);
    unsafe { crate::function::fset_func_text_signature(function, w_text_signature) };
    function
}

/// Like `make_builtin_function` but tagged as `BuiltinFunction`
/// (the `builtin_function` type) rather than `FunctionWithFixedCode`.
/// Used for builtin `__new__` carriers so `type(int.__new__)` is the
/// builtin-function type — distinct from a user `def`'s `function` — so
/// `copyreg._reduce_ex`'s `isinstance(new, type(int.__new__))` matches
/// only C-level `tp_new` wrappers, mirroring the
/// `builtin_function_or_method` type.
pub fn make_builtin_function_as_builtin(name: &'static str, func: BuiltinCodeFn) -> PyObjectRef {
    let code = builtin_code_new(name, func);
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// Docstring-carrying [`make_builtin_function_as_builtin`].  PyPy's
/// `interp2app` keeps the app-visible docstring on the gateway `BuiltinCode`;
/// builtin `__new__` carriers need the same storage while retaining their
/// `BuiltinFunction` identity for `copyreg` parity.
pub fn make_builtin_function_as_builtin_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_with_doc(name, func, Some(docstring));
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `interp2app._getdefaults` / `GatewayCache.build`: keyword-only defaults
/// live on `Function.w_kw_defs`. Required kw-only names stay absent so
/// `_match_signature` raises `ArgErrMissing`. Declared defaults are
/// installed by [`function_set_kwonly_default_pairs`].
pub(crate) fn with_registered_kwonly_defaults(function: PyObjectRef) -> PyObjectRef {
    function
}

/// Store positional defaults on `function` (`interp2app._getdefaults` →
/// `Function.defs_w`). Trailing omitted slots take these values;
/// required slots stay absent so `_match_signature` raises `ArgErrMissing`.
///
/// Allocating default words (`w_int_new`) must already be live; pin the
/// function first and push each value through `RootedItems` before calling.
pub fn function_set_positional_defaults(
    function: PyObjectRef,
    defaults: &[PyObjectRef],
) -> PyObjectRef {
    if defaults.is_empty() {
        return function;
    }
    let roots = pyre_object::gc_roots::push_roots();
    let fn_slot = roots.publish(&[function]);
    let def_base = roots.publish(defaults);
    let values: Vec<PyObjectRef> = (0..defaults.len())
        .map(|i| roots.get(def_base + i))
        .collect();
    let defs_w = unsafe { crate::function::function_fixedview_from_slice(&values) };
    if defs_w.is_null() {
        return roots.get(fn_slot);
    }
    unsafe {
        crate::function::function_set_defaults(roots.get(fn_slot), defs_w);
    }
    roots.get(fn_slot)
}

/// Store `n` PY_NULL positional defaults on `function`.
///
/// `unicodeobject.py` `descr_new` / `bytesobject.py` `descr_new` default
/// `w_object`/`w_source`, `w_encoding`, and `w_errors` to `None`. The binder
/// fills omitted slots from `Function.defs_w` (`interp2app` `_getdefaults`);
/// PY_NULL keeps those slots distinct from an explicit `None`.
pub fn function_set_null_positional_defaults(function: PyObjectRef, n: usize) -> PyObjectRef {
    if n == 0 {
        return function;
    }
    function_set_positional_defaults(function, &vec![pyre_object::PY_NULL; n])
}

/// Replace `Function.w_kw_defs` with `pairs` (`init_kwdefaults_dict`).
/// Used when a kw-only default is not `None` (`isclose` `rel_tol=1e-09`).
///
/// Each value must already be live (an immortal singleton such as
/// `w_none` / `w_bool_from`, or a word still on the shadow stack).
/// A slice that allocates (`w_int_new`, `w_float_new`, `w_tuple_new`,
/// `w_str_new_managed`) can move an earlier word before this function
/// publishes it; store those through [`function_set_kwonly_default_pair`]
/// with the function already in a root slot.
pub fn function_set_kwonly_default_pairs(
    function: PyObjectRef,
    pairs: &[(&'static str, PyObjectRef)],
) -> PyObjectRef {
    if pairs.is_empty() {
        return function;
    }
    let roots = pyre_object::gc_roots::push_roots();
    let fn_slot = roots.publish(&[function]);
    let values: Vec<PyObjectRef> = pairs.iter().map(|(_, value)| *value).collect();
    let val_base = roots.publish(&values);
    let dict_slot = roots.publish(&[pyre_object::w_dict_new()]);
    for (i, (name, _)) in pairs.iter().enumerate() {
        unsafe {
            pyre_object::dictmultiobject::w_dict_setitem_str(
                roots.get(dict_slot),
                name,
                roots.get(val_base + i),
            );
        }
    }
    unsafe {
        crate::function::function_set_kwdefaults_from_definition(
            roots.get(fn_slot),
            roots.get(dict_slot),
        );
    }
    roots.get(fn_slot)
}

/// Store one keyword-only default on the function already published at
/// `fn_slot`. Pins `value` before any further allocation, then writes it
/// into `Function.w_kw_defs` (`interp2app._getdefaults` /
/// `function.py init_kwdefaults_dict`).
pub fn function_set_kwonly_default_pair(fn_slot: usize, name: &'static str, value: PyObjectRef) {
    let roots = pyre_object::gc_roots::push_roots();
    let val_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(value);
    let function = pyre_object::gc_roots::shadow_stack_get(fn_slot);
    let existing = unsafe { crate::function::function_get_kwdefaults(function) };
    let created = existing.is_null() || unsafe { pyre_object::is_none(existing) };
    let dict_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = roots.pin_root(if created {
        pyre_object::w_dict_new()
    } else {
        existing
    });
    unsafe {
        pyre_object::dictmultiobject::w_dict_setitem_str(
            roots.get(dict_slot),
            name,
            roots.get(val_slot),
        );
    }
    if created {
        unsafe {
            crate::function::function_set_kwdefaults_from_definition(
                pyre_object::gc_roots::shadow_stack_get(fn_slot),
                roots.get(dict_slot),
            );
        }
    }
}

/// Signature-aware [`make_builtin_function_as_builtin`].  Builtin `__new__`
/// descriptors need the builtin-function carrier for `copyreg` parity while
/// still routing keyword-only arguments through the gateway binder.
pub fn make_builtin_function_as_builtin_with_signature(
    name: &'static str,
    func: BuiltinCodeFn,
    signature: Signature,
) -> PyObjectRef {
    make_builtin_function_as_builtin_with_signature_and_opt_doc(name, func, signature, None)
}

/// [`make_builtin_function_as_builtin_with_signature`] carrying
/// `BuiltinCode.docstring`.  `interp2app` keeps the app-visible `__doc__`
/// on the gateway code; a `Signature` constructor that also needs the
/// `tp_new` wrapper text (`tp_new_doc`) uses this path.
pub fn make_builtin_function_as_builtin_with_signature_and_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    signature: Signature,
    docstring: &'static str,
) -> PyObjectRef {
    make_builtin_function_as_builtin_with_signature_and_opt_doc(
        name,
        func,
        signature,
        Some(docstring),
    )
}

fn make_builtin_function_as_builtin_with_signature_and_opt_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    signature: Signature,
    docstring: Option<&'static str>,
) -> PyObjectRef {
    let code = builtin_code_new_with_signature(name, func, docstring, signature);
    with_registered_kwonly_defaults(crate::function_new_builtin(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// Like [`make_builtin_function_as_builtin_with_signature`], but keep
/// `arity` as `fast_natural_arity`.  A no-keyword call of exactly that
/// many positionals stays on `fastcall_N` (`function.py`
/// `nargs == fast_natural_arity`); other counts and keywords still bind
/// through `parse_obj`.  `int.__new__(cls, x, /, base=None)` is that
/// shape: two positionals, optional `base`, and `int(x)` must not enter
/// `parse_obj`.
pub fn make_builtin_function_as_builtin_with_fast_arity_and_signature(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    signature: Signature,
) -> PyObjectRef {
    let sig: *const Signature = Box::into_raw(Box::new(signature));
    let code = builtin_code_new_full(name, func, None, arity, sig);
    with_registered_kwonly_defaults(crate::function_new_builtin(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// `make_builtin_function` for a builtin with a declared argument
/// `Signature`, so the call path binds keyword arguments into positional
/// order before the function runs (see `Arguments::_parse`).
pub fn make_builtin_function_with_signature(
    name: &'static str,
    func: BuiltinCodeFn,
    signature: Signature,
) -> PyObjectRef {
    let code = builtin_code_new_with_signature(name, func, None, signature);
    with_registered_kwonly_defaults(crate::function_new_with_fixed_code(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// [`make_builtin_function_with_signature`] for a hand-registered builtin
/// whose unwrap spec carries `__posonly__`.
/// `UnwrapSpec_FastFunc_Unwrap.visit_posonly` raises `FastFuncNotSupported`,
/// so `fast_natural_arity` is `HOPELESS`.
pub fn make_builtin_function_with_signature_posonly_marker(
    name: &'static str,
    func: BuiltinCodeFn,
    signature: Signature,
) -> PyObjectRef {
    let code = builtin_code_new_with_signature_posonly_marker(name, func, None, signature);
    with_registered_kwonly_defaults(crate::function_new_with_fixed_code(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// Module-level twin of [`make_builtin_function_with_signature_posonly_marker`]
/// (`function_new_builtin`, so storing the result on a class does not
/// synthesize a bound method).
pub fn make_module_builtin_function_with_signature_posonly_marker(
    name: &'static str,
    func: BuiltinCodeFn,
    signature: Signature,
) -> PyObjectRef {
    let code = builtin_code_new_with_signature_posonly_marker(name, func, None, signature);
    with_registered_kwonly_defaults(crate::function_new_builtin(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// `make_builtin_function`, optionally carrying a `Signature`.  `Some`
/// routes through `make_builtin_function_with_signature` (keyword-aware
/// binding); `None` falls back to the positional-only constructor.
/// Hand-registered builtins pass a `Signature` here.  A `#[pyre_function]`
/// item keeps the arity from `<name>_pyre_arity()` through
/// `make_builtin_function_with_arity_and_maybe_sig` (or the module twin),
/// so an unwrap-spec `__posonly__` marker stays `HOPELESS`.
pub fn make_builtin_function_maybe_sig(
    name: &'static str,
    func: BuiltinCodeFn,
    signature: Option<Signature>,
) -> PyObjectRef {
    match signature {
        Some(signature) => make_builtin_function_with_signature(name, func, signature),
        None => make_builtin_function(name, func),
    }
}

/// `make_builtin_function` recording both a fixed `fast_natural_arity`
/// and an optional argument `Signature`.  The arity preserves the fast
/// positional dispatch path; the `Some` signature additionally lets the
/// keyword-call path bind arguments by name.  Used by the
/// `inline_functions:` arm so a `#[pyre_function]` builtin keeps its
/// derived arity while gaining keyword / kw-only binding.
///
/// A `*args` / `**kwargs` / keyword-only parameter makes the passed
/// fixed `arity` meaningless (the raw param count over-counts the
/// variadic slots and the kw-only tail cannot be filled positionally),
/// so any such signature is demoted to `HOPELESS` — the call always
/// takes the keyword-binding slow path.
pub fn make_builtin_function_with_arity_and_maybe_sig(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    signature: Option<Signature>,
) -> PyObjectRef {
    let arity = match &signature {
        Some(s) if s.has_vararg() || s.has_kwarg() || s.num_kwonlyargnames() > 0 => HOPELESS,
        _ => arity,
    };
    let sig: *const Signature = match signature {
        Some(signature) => Box::into_raw(Box::new(signature)),
        None => std::ptr::null(),
    };
    let code = builtin_code_new_full(name, func, None, arity, sig);
    with_registered_kwonly_defaults(crate::function_new_with_fixed_code(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// `gateway.py BuiltinCode.funcrun` reaches the unwrapped body through
/// `Arguments.parse_obj`, which rejects a call whose positional count does not
/// fit the signature.  A builtin registered with a declared count carries no
/// `Signature` to parse against and its body indexes those slots directly, so
/// the positional count is checked before the body runs.
pub fn check_declared_arity(name: &str, arity: usize, given: usize) -> Result<(), crate::PyError> {
    if given == arity {
        return Ok(());
    }
    let message = match arity {
        0 => format!("{name}() takes no arguments ({given} given)"),
        1 => format!("{name}() takes exactly one argument ({given} given)"),
        n => format!("{name} expected {n} arguments, got {given}"),
    };
    Err(crate::PyError::type_error(message))
}

/// Check the declared arity as positional-only. Wrap is positional;
/// keywords stay on `Arguments` for the `*_args` path.
pub fn check_declared_positional_arity(
    name: &str,
    arity: usize,
    args: &[PyObjectRef],
) -> Result<(), crate::PyError> {
    check_declared_arity(name, arity, args.len())
}

/// `make_builtin_function` with known fixed arity for fast-path dispatch.
pub fn make_builtin_function_with_arity(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
) -> PyObjectRef {
    let code = builtin_code_new_with_arity(name, func, arity);
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// The body a wrapper's own `func` field carries.  A wrapper answers through
/// its captured slot instead; reaching this means one was built without one.
fn wrapper_without_a_slot(_args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
    Err(crate::PyError::new(
        crate::PyErrorKind::SystemError,
        "a slot wrapper was called without the slot it was published with",
    ))
}

/// `PyDescr_NewWrapper` — a callable that routes to `wrapper`'s captured slot.
///
/// `arity` counts the receiver, as it does for every other fixed-arity
/// builtin; a wrapper whose call shape has no fixed count passes `HOPELESS`.
pub fn make_wrapper_over_slot(
    name: &'static str,
    arity: u16,
    wrapper: &'static WrapperCall,
) -> PyObjectRef {
    let code = match arity <= 4 {
        true => builtin_code_new_with_arity(name, wrapper_without_a_slot, arity),
        false => builtin_code_new(name, wrapper_without_a_slot),
    };
    unsafe { (*(code as *mut BuiltinCode)).wrapper = wrapper };
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// Fixed-arity builtin carrying the app-visible docstring that PyPy normally
/// obtains from the wrapped interpreter-level function's `__doc__`.
pub fn make_builtin_function_with_arity_and_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    docstring: &'static str,
) -> PyObjectRef {
    debug_assert!(arity <= 4);
    let code = builtin_code_new_full(name, func, Some(docstring), arity, std::ptr::null());
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// Build a CPython-compatible slot-wrapper descriptor with a fixed arity.
pub fn make_slot_wrapper_with_arity(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
) -> PyObjectRef {
    let code = builtin_code_new_with_arity(name, func, arity);
    crate::function_new_slot_wrapper(code as *const (), name.to_string())
}

/// Fixed-arity [`make_slot_wrapper`] carrying the app-visible docstring from
/// PyPy's `interp2app` function.  Slot-wrapper carriers use the same
/// `BuiltinCode.docstring` storage as ordinary gateway functions.
pub fn make_slot_wrapper_with_arity_and_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    docstring: &'static str,
) -> PyObjectRef {
    debug_assert!(arity <= 4);
    let code = builtin_code_new_full(name, func, Some(docstring), arity, std::ptr::null());
    crate::function_new_slot_wrapper(code as *const (), name.to_string())
}

/// Build a CPython-compatible variadic slot-wrapper descriptor.
pub fn make_slot_wrapper(name: &'static str, func: BuiltinCodeFn) -> PyObjectRef {
    let code = builtin_code_new(name, func);
    crate::function_new_slot_wrapper(code as *const (), name.to_string())
}

/// Build a CPython-compatible ordinary method descriptor with fixed arity.
pub fn make_method_descriptor_with_arity(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
) -> PyObjectRef {
    let code = builtin_code_new_with_arity(name, func, arity);
    crate::function_new_method_descriptor(code as *const (), name.to_string())
}

/// Fixed-arity [`make_method_descriptor_with_doc`].  This keeps the
/// CPython-compatible `method_descriptor` carrier while preserving the
/// docstring that PyPy's `interp2app` reads from the wrapped function.
pub fn make_method_descriptor_with_arity_and_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    docstring: &'static str,
) -> PyObjectRef {
    debug_assert!(arity <= 4);
    let code = builtin_code_new_full(name, func, Some(docstring), arity, std::ptr::null());
    crate::function_new_method_descriptor(code as *const (), name.to_string())
}

/// Build a CPython-compatible variadic method descriptor carrying the
/// app-visible docstring supplied by PyPy's `interp2app` registration.
pub fn make_method_descriptor_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_with_doc(name, func, Some(docstring));
    crate::function_new_method_descriptor(code as *const (), name.to_string())
}

/// Method-descriptor `PassThroughArguments1` carrying a docstring.
pub fn make_method_descriptor_passthrough1_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn1,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough1(name, func, func_args);
    unsafe {
        (*(code as *mut BuiltinCode)).docstring = Some(docstring);
    }
    crate::function_new_method_descriptor(code as *const (), name.to_string())
}

/// Module-level `BuiltinCodePassThroughArguments0` (`funcrun` → `func__args__`).
pub fn make_module_builtin_function_passthrough0(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn0,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough0(name, func, func_args);
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `make_builtin_function` carrying `BuiltinCodePassThroughArguments0`.
///
/// Used for module-namespace functions that were already registered as
/// `Function` (not `BuiltinFunction`) and must keep that carrier while
/// keyword calls go through `func_args`.
pub fn make_builtin_function_passthrough0(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn0,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough0(name, func, func_args);
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// Module-level passthrough0 carrying `BuiltinCode.docstring`.
pub fn make_module_builtin_function_passthrough0_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn0,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_with_doc(name, func, Some(docstring));
    unsafe {
        (*(code as *mut BuiltinCode)).func_args0 = Some(func_args);
    }
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `make_builtin_function_as_builtin` carrying `PassThroughArguments1`.
///
/// Builtin `__new__` stays a `BuiltinFunction` (`copyreg` identity) while
/// keyword calls take `Arguments` out of band.
pub fn make_builtin_function_as_builtin_passthrough1(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn1,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough1(name, func, func_args);
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// [`make_builtin_function_as_builtin_passthrough1`] carrying `BuiltinCode.docstring`.
pub fn make_builtin_function_as_builtin_passthrough1_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn1,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough1(name, func, func_args);
    unsafe {
        (*(code as *mut BuiltinCode)).docstring = Some(docstring);
    }
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// Slot-wrapper `PassThroughArguments1`.
pub fn make_slot_wrapper_passthrough1(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn1,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough1(name, func, func_args);
    crate::function_new_slot_wrapper(code as *const (), name.to_string())
}

/// Method-descriptor `BuiltinCodePassThroughArguments1`.
pub fn make_builtin_function_passthrough1(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn1,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough1(name, func, func_args);
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// [`make_builtin_function_passthrough1`] carrying `BuiltinCode.docstring`.
pub fn make_builtin_function_passthrough1_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    func_args: BuiltinCodePassThroughFn1,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_passthrough1(name, func, func_args);
    unsafe {
        (*(code as *mut BuiltinCode)).docstring = Some(docstring);
    }
    crate::function_new_with_fixed_code(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// mixedmodule.py:116 parity — wrap a BuiltinCodeFn as BuiltinFunction.
///
/// Module-level builtins are not descriptors: storing them on a user class
/// must not synthesize a bound method.
pub fn make_module_builtin_function(name: &'static str, func: BuiltinCodeFn) -> PyObjectRef {
    let code = builtin_code_new(name, func);
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `make_module_builtin_function` carrying PyPy `BuiltinCode.docstring`.
///
/// PyPy's gateway derives this from the wrapped interpreter function's
/// `__doc__`; Rust functions have no runtime doc attribute, so line-by-line
/// ports pass the upstream literal at registration.
pub fn make_module_builtin_function_with_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    docstring: &'static str,
) -> PyObjectRef {
    let code = builtin_code_new_with_doc(name, func, Some(docstring));
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `make_module_builtin_function` with known fixed arity for fast-path dispatch.
pub fn make_module_builtin_function_with_arity(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
) -> PyObjectRef {
    let code = builtin_code_new_with_arity(name, func, arity);
    crate::function_new_builtin(code as *const (), name.to_string(), pyre_object::PY_NULL)
}

/// `make_module_builtin_function_with_arity` additionally carrying an argument
/// `Signature` so the keyword-call path binds arguments by name at the call
/// site — the builtin then receives only positional slots. A
/// `*args`/`**kwargs`/kw-only signature is demoted to `HOPELESS` (as in
/// `make_builtin_function_with_arity_and_maybe_sig`).
pub fn make_module_builtin_function_with_arity_and_sig(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    signature: Signature,
) -> PyObjectRef {
    let arity =
        if signature.has_vararg() || signature.has_kwarg() || signature.num_kwonlyargnames() > 0 {
            HOPELESS
        } else {
            arity
        };
    let sig: *const Signature = Box::into_raw(Box::new(signature));
    let code = builtin_code_new_full(name, func, None, arity, sig);
    with_registered_kwonly_defaults(crate::function_new_builtin(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// `make_module_builtin_function_with_arity_and_sig` additionally carrying an
/// explicit `__doc__` string.
pub fn make_module_builtin_function_with_arity_sig_and_doc(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    signature: Signature,
    docstring: &'static str,
) -> PyObjectRef {
    let arity =
        if signature.has_vararg() || signature.has_kwarg() || signature.num_kwonlyargnames() > 0 {
            HOPELESS
        } else {
            arity
        };
    let sig: *const Signature = Box::into_raw(Box::new(signature));
    let code = builtin_code_new_full(name, func, Some(docstring), arity, sig);
    with_registered_kwonly_defaults(crate::function_new_builtin(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

/// Non-binding (`BuiltinFunction`) twin of
/// `make_builtin_function_with_arity_and_maybe_sig`, used by the
/// `py_module!` `inline_functions:` arm.  A module-level `#[pyre_function]`
/// builtin must be a `BuiltinFunction` (typedef omits `__get__`) rather than
/// a `FunctionWithFixedCode`: `mixedmodule.py:_load_lazily` gives every
/// function directly in a mixed-module a builtin type without `__get__`, so
/// storing one on a user class does not synthesize a bound method.  `None`
/// keeps the positional-only fast path; `Some` records the argument
/// `Signature` for keyword binding and demotes a `*args`/`**kwargs`/kw-only
/// signature to `HOPELESS`.
pub fn make_module_builtin_function_with_arity_and_maybe_sig(
    name: &'static str,
    func: BuiltinCodeFn,
    arity: u16,
    signature: Option<Signature>,
) -> PyObjectRef {
    let arity = match &signature {
        Some(s) if s.has_vararg() || s.has_kwarg() || s.num_kwonlyargnames() > 0 => HOPELESS,
        _ => arity,
    };
    let sig: *const Signature = match signature {
        Some(signature) => Box::into_raw(Box::new(signature)),
        None => std::ptr::null(),
    };
    let code = builtin_code_new_full(name, func, None, arity, sig);
    with_registered_kwonly_defaults(crate::function_new_builtin(
        code as *const (),
        name.to_string(),
        pyre_object::PY_NULL,
    ))
}

// ── fsencode_bytes_w ─────────────────────────────────────────────────
/// `baseobjspace.py fsencode_w` accepts str, bytes, or an object
/// implementing `__fspath__`, and answers with the filesystem-encoded bytes.
///
/// Bytes, not text: a path byte with no UTF-8 spelling has to reach the syscall
/// as itself. Folding it into a Rust `String` first replaces it with U+FFFD,
/// which both loses the name and makes distinct names alias onto one another.
pub fn fsencode_bytes_w(obj: pyre_object::PyObjectRef) -> Result<Vec<u8>, crate::PyError> {
    Ok(fsencode_path_w(obj)?.as_bytes)
}

/// `objspace.py:438 newfilename(s) = fsdecode(newbytes(s))`: expose the
/// application-level filename spelling derived from its filesystem bytes.
pub fn fsdecode_filename_bytes(data: &[u8]) -> pyre_object::PyObjectRef {
    pyre_object::w_str_from_wtf8_managed(fsdecode_filename_wtf8(data))
}

/// [`fsdecode_filename_bytes`]'s buffer, for a caller that assembles the
/// filename into a larger piece of text rather than handing it out as an
/// object. A Rust `String` cannot hold the lone surrogate a non-UTF-8 path byte
/// decodes to, so that text has to be built as WTF-8 throughout.
pub fn fsdecode_filename_wtf8(data: &[u8]) -> rustpython_wtf8::Wtf8Buf {
    crate::typedef::fsdecode_wtf8_total(data)
}

/// [`fsdecode_filename_bytes`] where the caller can still report a failure:
/// the point a filename first crosses from bytes into text. Under
/// `surrogatepass` a byte with no UTF-8 spelling has nowhere to go, and the
/// call that supplied it is the place that says so.
pub fn fsdecode_filename_checked(data: &[u8]) -> Result<(), crate::PyError> {
    crate::typedef::fsdecode_wtf8(data).map(|_| ())
}

/// The application-level spelling of a string the host handed us, for a caller
/// holding an `OsString` rather than the bytes behind it — a command-line
/// argument, where `targetpypystandalone.py` builds `sys.argv` out of
/// `space.newfilename` for exactly this reason.
///
/// The two arms are the host's two spellings, not a portability shim. Where the
/// argument is bytes it takes the filesystem decode, so a byte with no UTF-8
/// form comes back as the surrogate escape that re-encodes to itself. Where it
/// is UTF-16 the host already has the code units, and `from_wide` carries them
/// across losslessly; routing those through the byte decode instead would turn
/// an unpaired surrogate into three escapes and stop it round-tripping.
pub fn fsdecode_os_str(name: &std::ffi::OsStr) -> pyre_object::PyObjectRef {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let units: Vec<u16> = name.encode_wide().collect();
        pyre_object::w_str_from_wtf8_managed(rustpython_wtf8::Wtf8Buf::from_wide(&units))
    }
    #[cfg(not(windows))]
    {
        fsdecode_filename_bytes(name.as_encoded_bytes())
    }
}

/// [`fsdecode_os_str`]'s buffer, for a caller that needs the spelling as text
/// rather than as an object — a `dict` key it has to hash, say. Pairs with
/// [`fsdecode_os_str`] the way [`fsdecode_filename_wtf8`] pairs with
/// [`fsdecode_filename_bytes`], and for the same reason: a Rust `String`
/// cannot hold the lone surrogate an undecodable byte becomes.
pub fn fsdecode_os_str_wtf8(name: &std::ffi::OsStr) -> rustpython_wtf8::Wtf8Buf {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let units: Vec<u16> = name.encode_wide().collect();
        rustpython_wtf8::Wtf8Buf::from_wide(&units)
    }
    #[cfg(not(windows))]
    {
        fsdecode_filename_wtf8(name.as_encoded_bytes())
    }
}

/// The filesystem bytes behind a host `OsStr` — [`fsdecode_os_str_wtf8`]'s
/// inverse, for a caller that has to retain the name as bytes rather than as
/// text: `co_filename`'s stored spelling, which `pycode.py:431
/// filename='fsencode'` names in the same units the syscall took.
///
/// Total, unlike [`fsencode`]: the host handed us this name, so it is already
/// in the filesystem's own units and there is nothing left to reject.
pub fn fsencode_os_str(name: &std::ffi::OsStr) -> Vec<u8> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let units: Vec<u16> = name.encode_wide().collect();
        // `FS_ERRORS` is `surrogatepass` here, so a string's own WTF-8
        // spelling is its filesystem encoding.
        rustpython_wtf8::Wtf8Buf::from_wide(&units)
            .as_bytes()
            .to_vec()
    }
    #[cfg(not(windows))]
    {
        name.as_encoded_bytes().to_vec()
    }
}

/// A path argument the caller spelled as `bytes`, in the units the
/// interpreter carries a name in.
///
/// `path_converter` decodes such an argument with `PyUnicode_DecodeFSDefault`
/// and keeps only the wide string it produced, so the code page pair
/// `sys._enablelegacywindowsfsencoding` installs is read here, at the
/// boundary, and never again downstream: everything past this point — the
/// stored `co_filename`, the `wide_path` each syscall takes — holds the one
/// spelling a `str` argument already arrives in.  The two spellings coincide
/// outside that mode, where the bytes are their own answer.
pub fn fs_arg_bytes(data: Vec<u8>) -> Result<Vec<u8>, crate::PyError> {
    #[cfg(all(windows, feature = "host_env"))]
    if crate::typedef::legacy_windows_fs_encoding() {
        return crate::unicodehelper_win32::decode_code_page(
            rustpython_host_env::windows::CP_ACP,
            &data,
            "replace",
            true,
        )
        .map(|(text, _)| text.as_bytes().to_vec());
    }
    Ok(data)
}

/// [`fs_arg_bytes`]'s other direction: a host name handed back to a caller
/// that asked for its path in `bytes`, which each of those sites spells with
/// `PyUnicode_EncodeFSDefault` over the name it read as wide.
///
/// Total, like [`fsencode_os_str`]: the name came from the host, and the
/// substitution `replace` makes is the answer rather than a failure.  Only a
/// Win32 error ends the encode, and there is no caller here to report one to,
/// so the interpreter's own spelling stands in for it.
pub fn fs_result_bytes(data: &[u8]) -> Vec<u8> {
    fsencode_wtf8_total(&crate::typedef::fsdecode_wtf8_total(data))
}

/// [`fs_result_bytes`] for a caller holding the name as text rather than as
/// the bytes it decoded from — a path the interpreter folded or split before
/// handing it back, where re-deriving the bytes would mean encoding the text
/// itself.
///
/// Total for the same reason: every caller reached this text through the
/// filesystem decode, so each escape in it folds back to the byte it stood
/// for and no code point is left that the codec cannot spell.
pub fn fsencode_wtf8_total(text: &rustpython_wtf8::Wtf8) -> Vec<u8> {
    #[cfg(all(windows, feature = "host_env"))]
    if crate::typedef::legacy_windows_fs_encoding()
        && let Ok(bytes) = crate::unicodehelper_win32::encode_code_page_replace(
            rustpython_host_env::windows::CP_ACP,
            text,
        )
    {
        return bytes;
    }
    if crate::typedef::FS_ERRORS == "surrogatepass" {
        // The text's own WTF-8 spelling is the encoding: a surrogate keeps its
        // three bytes rather than folding to the one byte an escape names.
        return text.as_bytes().to_vec();
    }
    let mut out = Vec::with_capacity(text.len());
    for cp in text.code_points() {
        if let Some(ch) = cp.to_char() {
            let mut buf = [0; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            continue;
        }
        let code = cp.to_u32();
        if (0xDC80..=0xDCFF).contains(&code) {
            out.push((code - 0xDC00) as u8);
        } else {
            // A surrogate outside the escape range has no byte under
            // `surrogateescape`, and no caller can reach one: the text came
            // from the decode, which produces no others. Carry its own
            // spelling rather than inventing a failure with nobody to report
            // it to.
            let mut buf = [0; 4];
            out.extend_from_slice(cp.encode_wtf8(&mut buf).as_bytes());
        }
    }
    out
}

/// [`fsencode_os_str`]'s other direction: the host name filesystem bytes
/// spell, for a caller that has to hand them to an API taking an `OsStr`.
pub fn os_string_from_fs_bytes(data: &[u8]) -> std::ffi::OsString {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStringExt;
        let units: Vec<u16> = fsdecode_filename_wtf8(data).encode_wide().collect();
        std::ffi::OsString::from_wide(&units)
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        std::ffi::OsString::from_vec(data.to_vec())
    }
    #[cfg(not(any(unix, windows)))]
    {
        // SAFETY: outside Windows an `OsStr` IS the byte string, on wasm32 as
        // much as on unix, so any byte sequence is a valid encoding and these
        // bytes survive the round trip `as_encoded_bytes` makes on the way
        // back out.  Carrying them whole is what lets a name `listdir` reports
        // be a name `stat` can be called with again; the safe `from_vec`
        // constructor that says the same thing is offered only under
        // `std::os::unix` and `std::os::wasi`, neither of which this target
        // has, so the unchecked call is the only spelling available here.
        unsafe { std::ffi::OsStr::from_encoded_bytes_unchecked(data) }.to_os_string()
    }
}

/// `interp_posix.py Path`: the syscall spelling and the resolved path
/// object travel together. For `os.PathLike`, `w_path` is the result of the
/// single `__fspath__` call, not the wrapper that supplied it.
pub struct FsEncodedPath {
    /// `Path.as_fd`.  PyPy uses `-1` as the path sentinel, but CPython 3.14
    /// exposes `-1` itself as a descriptor at every path-or-fd boundary.  Keep
    /// the upstream field and carry its discriminant separately so the public
    /// fd value is not conflated with the implementation sentinel.
    pub as_fd: i32,
    pub is_fd: bool,
    pub as_bytes: Vec<u8>,
    w_path_slot: usize,
    _roots: pyre_object::gc_roots::RootScope,
}

impl FsEncodedPath {
    pub fn w_path(&self) -> pyre_object::PyObjectRef {
        pyre_object::gc_roots::shadow_stack_get(self.w_path_slot)
    }

    /// # Safety
    /// The caller must uphold every validity, runtime-type, aliasing, and lifetime
    /// invariant required by the object and pointer arguments for the entire call.
    pub unsafe fn is_bytes(&self) -> bool {
        unsafe { pyre_object::bytesobject::is_bytes(self.w_path()) }
    }
}

/// The caller-less conversion, which names neither a function nor an argument.
/// It is what `os.fspath`, `os.fsencode` and the builtin `open` report, and what
/// a boundary spelling its path some other way than `path_converter` — Windows'
/// `os.system`, whose argument is text rather than a path — falls back to.
pub fn fsencode_path_w(obj: pyre_object::PyObjectRef) -> Result<FsEncodedPath, crate::PyError> {
    path_or_fd_w(obj, None, false, false, false)
}

/// [`fsencode_path_w`] for a path-only boundary that names itself. The argument
/// name is the second half: `path_converter` fills `function_name` and
/// `argument_name` from the argument clinic, so `link` rejects its first
/// argument as `src` and its second as `dst` rather than calling both `path`.
pub fn fsencode_path_named_w(
    obj: pyre_object::PyObjectRef,
    funcname: &str,
    argname: &str,
) -> Result<FsEncodedPath, crate::PyError> {
    path_or_fd_w(obj, Some((funcname, argname)), false, false, false)
}

/// [`fsencode_path_named_w`] for a boundary declaring `path_t(nonstrict=True)`
/// — `_path_normpath` and `_path_splitroot_ex`, which fold and split the name
/// as text and hand it to nobody. A null is a character like any other there,
/// so the rejection every other boundary takes is lifted and the name comes
/// back carrying it.
pub fn fsencode_path_nonstrict_w(
    obj: pyre_object::PyObjectRef,
    funcname: &str,
    argname: &str,
) -> Result<FsEncodedPath, crate::PyError> {
    path_or_fd_w(obj, Some((funcname, argname)), false, false, true)
}

/// [`fsencode_path_w`] for a boundary that also takes an open file descriptor —
/// `interp_posix.py path=path_or_fd(allow_fd=True)`. `funcname` names the
/// caller in the type error, whose allowed-type list widens with `allow_fd`:
/// `stat` answers "string, bytes, os.PathLike or integer" where `lstat`, which
/// takes no descriptor, answers "string, bytes or os.PathLike".
pub fn fsencode_path_or_fd_w(
    obj: pyre_object::PyObjectRef,
    funcname: &str,
    allow_fd: bool,
) -> Result<FsEncodedPath, crate::PyError> {
    path_or_fd_w(obj, Some((funcname, "path")), allow_fd, false, false)
}

/// [`fsencode_path_or_fd_w`] for a boundary whose path argument also takes
/// `None` — `interp_scandir.py:20 path_or_fd(allow_fd=…, nullable=True)`, which
/// `listdir` and `scandir` declare. `None` itself is the caller's to resolve
/// (both spell it `"."` and report no filename); what the flag carries here is
/// the allowed-type list, which names `None` alongside the rest.
pub fn fsencode_path_or_fd_nullable_w(
    obj: pyre_object::PyObjectRef,
    funcname: &str,
    allow_fd: bool,
) -> Result<FsEncodedPath, crate::PyError> {
    path_or_fd_w(obj, Some((funcname, "path")), allow_fd, true, false)
}

/// `_PyType_Name` — the type's own name, with any module that qualifies it
/// dropped. The path boundaries report a rejected argument this way, where the
/// rest of the interpreter reports the qualified name (`array.array` becomes
/// `array` here and stays `array.array` in, say, a concatenation error).
pub fn short_type_name(obj: pyre_object::PyObjectRef) -> String {
    let name = crate::type_methods::arg_type_name(obj);
    match name.rfind('.') {
        Some(dot) => name[dot + 1..].to_string(),
        None => name,
    }
}

fn path_or_fd_w(
    obj: pyre_object::PyObjectRef,
    caller: Option<(&str, &str)>,
    allow_fd: bool,
    nullable: bool,
    nonstrict: bool,
) -> Result<FsEncodedPath, crate::PyError> {
    // interp_posix.py:170-180 builds this list from the same two flags. The
    // caller pair is `path_converter`'s `function_name` and `argument_name`;
    // the entry points that convert on someone else's behalf carry neither.
    let allowed_types = match (nullable, allow_fd) {
        (true, true) => "string, bytes, os.PathLike, integer or None",
        (true, false) => "string, bytes, os.PathLike or None",
        (false, true) => "string, bytes, os.PathLike or integer",
        (false, false) => "string, bytes or os.PathLike",
    };
    let reject = |obj: pyre_object::PyObjectRef| -> crate::PyError {
        let tp = short_type_name(obj);
        match caller {
            Some((name, arg)) => crate::PyError::type_error(format!(
                "{name}: {arg} should be {allowed_types}, not {tp}"
            )),
            None => crate::PyError::type_error(format!(
                "expected str, bytes or os.PathLike object, not {tp}"
            )),
        }
    };
    let roots = pyre_object::gc_roots::push_roots();
    let obj_slot = pyre_object::gc_roots::shadow_stack_len();
    let obj = pyre_object::gc_roots::pin_root(obj);
    let (data, w_path_slot, as_fd, is_fd) = unsafe {
        let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
        if nullable && pyre_object::is_none(obj) {
            // `_unwrap_path` answers the omitted argument itself, with the
            // directory it stands for (`interp_posix.py` `Path(-1, '.',
            // None, w_None)`), so no boundary has to spell that default again.
            // `None` is not bytes-like, so the names still come back as `str`.
            (b".".to_vec(), obj_slot, -1, false)
        } else if pyre_object::bytesobject::is_bytes(obj) {
            // Only `bytes` itself. `_unwrap_path`'s buffer arm
            // (`interp_posix.py`) takes any readable buffer and reports
            // it as deprecated; 3.14 completed that deprecation, so a
            // `bytearray` is now turned away by the same message every other
            // rejected type gets.
            (
                fs_arg_bytes(pyre_object::bytesobject::w_bytes_data(obj).to_vec())?,
                obj_slot,
                -1,
                false,
            )
        } else if pyre_object::is_str(obj) {
            (fsencode(obj)?, obj_slot, -1, false)
        } else if allow_fd
            && (pyre_object::pyobject::is_int_or_long(obj)
                || crate::baseobjspace::lookup(obj, "__index__").is_some())
        {
            // interp_posix.py:201-210 — the descriptor case is probed with
            // `__index__` and sits BEFORE the PathLike case, so an object
            // carrying both is taken as a descriptor and its `__fspath__` is
            // never called.
            //
            // Where `:202-207` wraps the probe in `except OperationError:
            // pass` and falls through to `__fspath__`, 3.14 lets an
            // `__index__` that raises propagate — measured, an object with a
            // raising `__index__` and a working `__fspath__` reports that
            // exception rather than being statted. The parity suite's oracle
            // is CPython.
            //
            // A bool is an integer, so it reaches this arm and names
            // descriptor 0 or 1; the warning says so before it is used.
            if pyre_object::is_bool(obj) {
                crate::warn::warn_category(
                    "bool is used as a file descriptor",
                    "RuntimeWarning",
                    1,
                )?;
            }
            // The warning runs the installed filters, which are Python, so the
            // argument is read back off the shadow stack the same way the
            // `__fspath__` arm reads it after its call.
            let fd =
                crate::baseobjspace::c_int_w(pyre_object::gc_roots::shadow_stack_get(obj_slot))?;
            // [3.14-spec] PyPy `Path.as_fd` reserves -1 as the path sentinel.
            // CPython 3.14's `path_converter` instead passes every integer,
            // including -1, to the fd syscall and exposes its EBADF.  The
            // separate `is_fd` discriminant preserves PyPy's storage shape
            // without losing that observable descriptor value.
            (Vec::new(), obj_slot, fd, true)
        } else {
            let Some(fspath_descr) = crate::typedef::r#type(obj)
                .and_then(|pt| crate::baseobjspace::lookup_in_type(pt.as_ptr(), "__fspath__"))
            else {
                return Err(reject(obj));
            };
            let fspath_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(fspath_descr);
            let path_type =
                crate::typedef::r#type(pyre_object::gc_roots::shadow_stack_get(obj_slot))
                    .expect("a path argument has a type");
            // PyPy's `interp_posix._fspath` binds `__fspath__` before calling
            // it; a non-descriptor is its own bound value.
            let fspath_fn = crate::baseobjspace::get(
                pyre_object::gc_roots::shadow_stack_get(fspath_slot),
                pyre_object::gc_roots::shadow_stack_get(obj_slot),
                path_type.as_ptr(),
            )?
            .unwrap_or_else(|| pyre_object::gc_roots::shadow_stack_get(fspath_slot));
            let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
            // A `None` left on the type switches the protocol off the way
            // `__hash__ = None` does, so the object is turned away as not
            // path-like and named by its own type.  `_unwrap_path` instead
            // calls what it found, which reports `NoneType` as not callable.
            if pyre_object::is_none(fspath_fn) {
                return Err(reject(obj));
            }
            pyre_object::gc_roots::shadow_stack_set(fspath_slot, fspath_fn);
            let result = crate::call::call_function_impl_result(
                pyre_object::gc_roots::shadow_stack_get(fspath_slot),
                &[],
            )?;
            let result_slot = pyre_object::gc_roots::shadow_stack_len();
            let result = pyre_object::gc_roots::pin_root(result);
            // interp_posix.py:3049-3051 accepts only `str` or `bytes` back from
            // `__fspath__`; a `bytearray` is a readable buffer but not a path.
            if pyre_object::bytesobject::is_bytes(result) {
                (
                    fs_arg_bytes(pyre_object::bytesobject::w_bytes_data(result).to_vec())?,
                    result_slot,
                    -1,
                    false,
                )
            } else if pyre_object::is_str(result) {
                (fsencode(result)?, result_slot, -1, false)
            } else {
                // interp_posix.py:3053-3058 names both the object that was asked
                // and the type its `__fspath__` answered with.
                let obj = pyre_object::gc_roots::shadow_stack_get(obj_slot);
                return Err(crate::PyError::type_error(format!(
                    "expected {}.__fspath__() to return str or bytes, not {}",
                    short_type_name(obj),
                    short_type_name(result)
                )));
            }
        }
    };
    // baseobjspace.py `bytesbuf0_w` rejects embedded nulls. A
    // descriptor carries no bytes to check.
    //
    // `path_converter` names itself and the argument it was reading, so
    // `link` reports a null in its first argument as `src` and in its second
    // as `dst`. A boundary converting on nobody's behalf has neither to give
    // and reports the character alone, the way `PyUnicode_FSConverter` does
    // for the builtin `open`.
    if !is_fd && !nonstrict && data.contains(&0) {
        let text = match caller {
            Some((name, arg)) => format!("{name}: embedded null character in {arg}"),
            None => "embedded null byte".to_string(),
        };
        return Err(crate::PyError::value_error(text));
    }
    // Where the filesystem encoding is `surrogatepass`, the byte spelling of a
    // path is UTF-8 and a byte that begins no sequence names nothing at all.
    // Report it here, at the call that supplied it: the host takes UTF-16, so
    // carrying such bytes further would mean inventing a spelling for them and
    // addressing some other file.
    #[cfg(windows)]
    fsdecode_filename_checked(&data)?;
    Ok(FsEncodedPath {
        as_fd,
        is_fd,
        as_bytes: data,
        w_path_slot,
        _roots: roots,
    })
}

/// `baseobjspace.py space.fsencode` — the plain filesystem encode of a
/// `str`, with no argument conversion, `DeprecationWarning`, or embedded-null
/// rejection. The caller must already have established that `obj` is a `str`.
pub fn fsencode(obj: pyre_object::PyObjectRef) -> Result<Vec<u8>, crate::PyError> {
    let wtf8 = unsafe { pyre_object::w_str_get_wtf8(obj) };
    if crate::typedef::FS_ERRORS == "surrogatepass" {
        // The string's own WTF-8 spelling is the encoding: a surrogate keeps
        // its three bytes instead of folding to the one byte an escape names,
        // and nothing is out of range, so no `str` fails to encode.
        return Ok(wtf8.as_bytes().to_vec());
    }
    let mut out = Vec::with_capacity(wtf8.len());
    let mut pos = 0usize;
    for cp in wtf8.code_points() {
        if let Some(ch) = cp.to_char() {
            let mut buf = [0; 4];
            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        } else {
            let code = cp.to_u32();
            if (0xDC80..=0xDCFF).contains(&code) {
                out.push((code - 0xDC00) as u8);
            } else {
                return Err(crate::typedef::unicode_encode_error(
                    "utf-8",
                    obj,
                    pos as i64,
                    (pos + 1) as i64,
                    "surrogates not allowed",
                ));
            }
        }
        pos += 1;
    }
    Ok(out)
}

/// The host `PathBuf` a `str` names, taking the filesystem encoding.
///
/// A name that came back from `readdir` carries the surrogate escapes
/// [`fsdecode_filename_bytes`] produced, and those have no `&str` spelling —
/// building the path with `w_str_get_value` aborts the process. Route through
/// [`fsencode`] so the escapes fold back to the original bytes and the path
/// names the same file it was read from.
///
/// A str the filesystem encoding cannot spell raises rather than resolving to
/// some other path: under `surrogateescape`, `sys.path.insert(0, '\ud800')`
/// followed by an import answers `UnicodeEncodeError: surrogates not allowed`,
/// and dropping the entry instead would search on and report the wrong failure.
/// Under `surrogatepass` every `str` has a spelling, so the same entry reaches
/// the host as itself and names a file that is simply not there.
pub fn fspath_buf(obj: pyre_object::PyObjectRef) -> Result<std::path::PathBuf, crate::PyError> {
    // Every target outside Windows spells an `OsStr` as the bytes themselves,
    // so the filesystem bytes are the name and the escapes fold back into it.
    #[cfg(not(windows))]
    {
        Ok(std::path::PathBuf::from(os_string_from_fs_bytes(
            &fsencode(obj)?,
        )))
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStringExt;
        // The host takes UTF-16, and an unpaired surrogate is a code unit it
        // carries: hand the name over as spelled. Going through `str_utf8_w`
        // would reject it, and a lossy re-decode would substitute U+FFFD,
        // which addresses a different name and aliases distinct entries.
        let units: Vec<u16> = unsafe { pyre_object::w_str_get_wtf8(obj) }
            .encode_wide()
            .collect();
        Ok(std::path::PathBuf::from(std::ffi::OsString::from_wide(
            &units,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guard against drift between the constant colocated with
    /// `BuiltinCode` and the id that `pyre-jit/src/eval.rs` asserts at
    /// JitDriver init. Mirror of the W_INT/W_FLOAT trip-wire tests.
    #[test]
    fn builtin_code_gc_type_id_matches_descr() {
        assert_eq!(BUILTIN_CODE_GC_TYPE_ID, 13);
        assert_eq!(
            <BuiltinCode as pyre_object::lltype::GcType>::type_id(),
            BUILTIN_CODE_GC_TYPE_ID
        );
        assert_eq!(
            <BuiltinCode as pyre_object::lltype::GcType>::SIZE,
            std::mem::size_of::<BuiltinCode>()
        );
    }

    /// pypy/interpreter/signature.py num_argnames accessor parity:
    /// `def f(a, b, /, c, d, *args, e, f, **kwargs): ...`
    /// → argnames=[a,b,c,d,e,f], varargname=args, kwargname=kwargs,
    /// posonlyargcount=2, kwonlyargcount=2.
    #[test]
    fn signature_accessor_parity() {
        let sig = Signature::new(
            vec!["a", "b", "c", "d", "e", "f"],
            Some("args"),
            Some("kwargs"),
            2,
            2,
        );
        // num_argnames = len(argnames) - kwonlyargcount = 6 - 2 = 4
        assert_eq!(sig.num_argnames(), 4);
        assert_eq!(sig.num_posonlyargnames(), 2);
        assert_eq!(sig.num_kwonlyargnames(), 2);
        assert!(sig.has_vararg());
        assert!(sig.has_kwarg());
        // scope_length = len(argnames) + has_vararg + has_kwarg = 6 + 1 + 1 = 8
        assert_eq!(sig.scope_length(), 8);
        // find_argname returns -1 for unknown
        assert_eq!(sig.find_argname("a"), 0);
        assert_eq!(sig.find_argname("e"), 4);
        assert_eq!(sig.find_argname("missing"), -1);
        assert!(matches!(sig.argnames[0], std::borrow::Cow::Borrowed("a")));
        assert!(matches!(sig.varargname.as_deref(), Some("args")));
        assert!(matches!(sig.kwargname.as_deref(), Some("kwargs")));
        // getallvarnames appends varargname + kwargname
        assert_eq!(
            sig.getallvarnames(),
            vec!["a", "b", "c", "d", "e", "f", "args", "kwargs"],
        );
    }

    /// `def f(a, b): ...` — no *args / **kwargs / kwonly.
    #[test]
    fn signature_minimal_no_extras() {
        let sig = Signature::new(vec!["a", "b"], None, None, 0, 0);
        assert_eq!(sig.num_argnames(), 2);
        assert_eq!(sig.num_kwonlyargnames(), 0);
        assert!(!sig.has_vararg());
        assert!(!sig.has_kwarg());
        assert_eq!(sig.scope_length(), 2);
        assert!(matches!(sig.argnames[0], std::borrow::Cow::Borrowed("a")));
        assert!(sig.varargname.is_none());
        assert_eq!(sig.getallvarnames(), vec!["a", "b"]);
    }

    /// Host niche of `Option<Cow<str>>`: None's first word is
    /// `usize::MAX - 1`, Borrowed is `usize::MAX`, Owned empty is `0`.
    #[test]
    fn optional_cow_str_niche_first_word_is_none_tag() {
        let none_tag = usize::MAX - 1;
        let none: Option<Cow<'static, str>> = None;
        let borrowed = Some(Cow::Borrowed("kwargs"));
        let owned_empty = Some(Cow::<str>::Owned(String::new()));
        unsafe {
            assert_eq!(std::ptr::from_ref(&none).cast::<usize>().read(), none_tag);
            assert_eq!(
                std::ptr::from_ref(&borrowed).cast::<usize>().read(),
                usize::MAX
            );
            assert_eq!(std::ptr::from_ref(&owned_empty).cast::<usize>().read(), 0);
        }
        let empty = Signature::new(vec!["a"], None, None, 0, 0);
        let full = Signature::new(vec!["a"], Some("args"), Some("kwargs"), 0, 0);
        assert!(!empty.has_vararg());
        assert!(!empty.has_kwarg());
        assert!(full.has_vararg());
        assert!(full.has_kwarg());
        unsafe {
            let empty_var = std::ptr::from_ref(&empty)
                .cast::<u8>()
                .add(std::mem::offset_of!(Signature, varargname))
                .cast::<usize>()
                .read();
            let full_kw = std::ptr::from_ref(&full)
                .cast::<u8>()
                .add(std::mem::offset_of!(Signature, kwargname))
                .cast::<usize>()
                .read();
            assert_eq!(empty_var, none_tag);
            assert_eq!(full_kw, usize::MAX);
        }
    }

    /// `str.split` records `self` as a Signature positional-only name.
    /// `BuiltinCode.__init__` `make_fastfunc` still yields `BuiltinCodeN`
    /// (`UnwrapSpec_FastFunc_Unwrap.visit_posonly` is the unwrap-spec marker).
    #[test]
    fn str_split_fast_natural_arity_is_signature_num_argnames() {
        crate::typedef::init_typeobjects();
        let w_str_type = crate::typedef::gettypeobject(&pyre_object::STR_TYPE);
        let split = unsafe {
            pyre_object::w_dict_getitem_str(
                pyre_object::w_type_get_dict_ptr(w_str_type) as PyObjectRef,
                "split",
            )
            .expect("str.split declaration")
        };
        let code = unsafe { crate::function::getcode(split) };
        assert!(unsafe { is_builtin_code(code) });
        let arity = unsafe { builtin_code_get_fast_natural_arity(code) };
        let sig = unsafe { builtin_code_get_signature(code) }.expect("str.split Signature");
        assert_eq!(arity, sig.num_argnames() as u16);
        assert_ne!(arity, HOPELESS);
    }

    /// `operation.py id(space, w_object, __posonly__=None)` is
    /// hand-registered through
    /// `builtin_code_new_with_signature_posonly_marker`.
    /// `UnwrapSpec_FastFunc_Unwrap.visit_posonly` keeps the arity
    /// `HOPELESS`.
    #[test]
    fn id_posonly_unwrap_marker_is_hopeless() {
        crate::typedef::init_typeobjects();
        let _roots = pyre_object::gc_roots::push_roots();
        let ns_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_dict_new());
        crate::builtins::install_default_builtins(pyre_object::gc_roots::shadow_stack_get(ns_slot));
        let id_fn = unsafe {
            pyre_object::w_dict_getitem_str(pyre_object::gc_roots::shadow_stack_get(ns_slot), "id")
        }
        .expect("id");
        let code = unsafe { crate::function::getcode(id_fn) };
        assert!(unsafe { is_builtin_code(code) });
        assert_eq!(
            unsafe { builtin_code_get_fast_natural_arity(code) },
            HOPELESS
        );
    }

    /// `interp_struct.py unpack_from(space, w_format, w_buffer, offset=0)`
    /// has no `__posonly__` and is a `BuiltinCode3`. The 3.15 signature
    /// `unpack_from(format, /, buffer, offset=0)` is spelled `__slash__`,
    /// which leaves the unwrap spec and so `BuiltinCode3` alone.
    #[test]
    fn unpack_from_slash_marker_keeps_builtincode3() {
        crate::typedef::init_typeobjects();
        crate::builtins::install_default_builtins(pyre_object::w_dict_new());
        let _roots = pyre_object::gc_roots::push_roots();
        let ns_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_dict_new());
        crate::module::r#struct::init(pyre_object::gc_roots::shadow_stack_get(ns_slot))
            .expect("_struct init");
        let unpack_from = unsafe {
            pyre_object::w_dict_getitem_str(
                pyre_object::gc_roots::shadow_stack_get(ns_slot),
                "unpack_from",
            )
            .expect("_struct.unpack_from")
        };
        let code = unsafe { crate::function::getcode(unpack_from) };
        assert!(unsafe { is_builtin_code(code) });
        assert_eq!(unsafe { builtin_code_get_fast_natural_arity(code) }, 3);
        let sig = unsafe { builtin_code_get_signature(code) }.expect("unpack_from Signature");
        assert_eq!(sig.posonlyargcount, 1);
    }

    /// `interp2app._getdefaults` stores wrapped positional defaults on
    /// `Function.defs_w`. `_codecs.ascii_encode` wraps `w_str_new("strict")`;
    /// `_codecs.encode`'s `Option` errors slot stays `PY_NULL`.
    #[test]
    fn ascii_encode_defs_w_holds_wrapped_strict_and_encode_keeps_null_errors() {
        crate::typedef::init_typeobjects();
        let _roots = pyre_object::gc_roots::push_roots();
        let ns_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_dict_new());
        crate::module::_codecs::init(pyre_object::gc_roots::shadow_stack_get(ns_slot))
            .expect("_codecs init");
        let ascii_encode = unsafe {
            pyre_object::w_dict_getitem_str(
                pyre_object::gc_roots::shadow_stack_get(ns_slot),
                "ascii_encode",
            )
            .expect("_codecs.ascii_encode")
        };
        let ascii_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(ascii_encode);
        let defs = unsafe {
            crate::function::function_get_defaults(pyre_object::gc_roots::shadow_stack_get(
                ascii_slot,
            ))
        };
        let defs_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(defs as PyObjectRef);
        assert_eq!(
            unsafe {
                crate::function::function_list_len(pyre_object::gc_roots::shadow_stack_get(
                    defs_slot,
                )
                    as *mut pyre_object::FixedObjectArray)
            },
            1
        );
        let errors = unsafe {
            crate::function::function_list_getitem(
                pyre_object::gc_roots::shadow_stack_get(defs_slot)
                    as *mut pyre_object::FixedObjectArray,
                0,
            )
        };
        assert!(!errors.is_null(), "ascii_encode errors default");
        let errors_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(errors);
        let expected = pyre_object::w_str_new("strict");
        assert!(unsafe {
            pyre_object::is_str(pyre_object::gc_roots::shadow_stack_get(errors_slot))
        });
        assert!(unsafe {
            pyre_object::w_str_eq_w(
                pyre_object::gc_roots::shadow_stack_get(errors_slot),
                expected,
            )
        });

        let encode = unsafe {
            pyre_object::w_dict_getitem_str(
                pyre_object::gc_roots::shadow_stack_get(ns_slot),
                "encode",
            )
            .expect("_codecs.encode")
        };
        let encode_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(encode);
        let encode_defs = unsafe {
            crate::function::function_get_defaults(pyre_object::gc_roots::shadow_stack_get(
                encode_slot,
            ))
        };
        assert_eq!(
            unsafe { crate::function::function_list_len(encode_defs) },
            2
        );
        let encode_errors = unsafe { crate::function::function_list_getitem(encode_defs, 1) };
        assert!(encode_errors.is_null());
    }

    #[crate::pyre_function]
    fn g234_pair(a: i64, #[default(2i64)] b: i64) -> i64 {
        a + b
    }

    fn register_g234_pair() -> PyObjectRef {
        g234_pair_pyre_apply_kwonly_defaults(function_set_null_positional_defaults(
            make_builtin_function_with_arity_and_maybe_sig(
                "g234_pair",
                g234_pair,
                g234_pair_pyre_arity(),
                g234_pair_pyre_sig(),
            ),
            g234_pair_pyre_ndef(),
        ))
    }

    fn activation_ptr(func: PyObjectRef) -> *const BuiltinActivation {
        let code = unsafe { crate::function::getcode(func) } as PyObjectRef;
        unsafe { (*(code as *const BuiltinCode)).activation }
    }

    /// A stamped fastfunc builtin called through the HOPELESS/arity-mismatch
    /// bind path with an omitted default returns the same result as the
    /// wrapper filling that slot.
    #[test]
    fn stamped_fastfunc_bind_path_fills_omitted_default() {
        crate::typedef::init_typeobjects();
        let func = register_g234_pair();
        assert!(!activation_ptr(func).is_null());
        let result = crate::call::builtin_code_call_positional(func, &[pyre_object::w_int_new(40)])
            .expect("bind path with omitted default");
        assert_eq!(unsafe { pyre_object::w_int_get_value(result) }, 42);
        let both = crate::call::builtin_code_call_positional(
            func,
            &[pyre_object::w_int_new(40), pyre_object::w_int_new(3)],
        )
        .expect("exact arity still works");
        assert_eq!(unsafe { pyre_object::w_int_get_value(both) }, 43);
    }

    /// `funcrun_obj` puts `w_obj` before the arguments, in the bind and in the
    /// count an argument error reports.
    #[test]
    fn funcrun_obj_binds_w_obj_before_the_arguments() {
        crate::typedef::init_typeobjects();
        let func = register_g234_pair();
        let run = |w_obj, args: &[PyObjectRef]| {
            let args = crate::argument::Arguments::positional_only(args).unwrap();
            unsafe { builtin_code_funcrun_obj(func, w_obj, &args) }
        };
        let (w_40, w_3) = (pyre_object::w_int_new(40), pyre_object::w_int_new(3));
        for (w_obj, args, expected) in [
            (w_40, &[][..], 42),
            (w_40, &[w_3][..], 43),
            (pyre_object::PY_NULL, &[w_40, w_3][..], 43),
        ] {
            let result = run(w_obj, args).expect("the call binds");
            assert_eq!(unsafe { pyre_object::w_int_get_value(result) }, expected);
        }
        let with_obj = run(w_40, &[w_3, w_3]).expect_err("one argument too many");
        let without = run(pyre_object::PY_NULL, &[w_40, w_3, w_3]).expect_err("the same call");
        assert_eq!(with_obj.kind, crate::PyErrorKind::TypeError);
        assert_eq!(with_obj.to_string(), without.to_string());
    }

    /// An unstamped builtin still goes through `builtin_code_call_scope`
    /// (`activation` stays null; the bind path still returns).
    #[test]
    fn unstamped_builtin_bind_path_uses_call_scope() {
        crate::typedef::init_typeobjects();
        fn body(args: &[PyObjectRef]) -> Result<PyObjectRef, crate::PyError> {
            Ok(args.first().copied().unwrap_or(pyre_object::PY_NULL))
        }
        let func = make_builtin_function_with_arity_and_maybe_sig(
            "g234_unstamped",
            body,
            HOPELESS,
            Some(Signature::new(vec!["x"], None, None, 0, 0)),
        );
        assert!(activation_ptr(func).is_null());
        let result = crate::call::builtin_code_call_positional(func, &[pyre_object::w_int_new(7)])
            .expect("unstamped bind path");
        assert_eq!(unsafe { pyre_object::w_int_get_value(result) }, 7);
    }

    /// A stamped `__run_*` body refuses a foreign receiver with the
    /// `receiver_mismatch` wording. The look-inside dispatcher no longer
    /// reads `owner.is_instance`; this is the test that path now relies on.
    #[test]
    fn stamped_activation_run_rejects_foreign_receiver() {
        crate::test_hooks::install_hash_hook();
        crate::typedef::init_typeobjects();

        let _roots = pyre_object::gc_roots::push_roots();
        let float_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(pyre_object::w_float_new(1.5));

        let mut type_slots: Vec<usize> = Vec::new();
        if let Some(cache) = crate::typedef::TYPEOBJECT_CACHE.get() {
            for &addr in cache.values() {
                let tp = addr as PyObjectRef;
                if tp.is_null() || !unsafe { pyre_object::is_type(tp) } {
                    continue;
                }
                let slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = pyre_object::gc_roots::pin_root(tp);
                type_slots.push(slot);
            }
        }
        pyre_object::lltype::for_each_type_object_fnaddr(|_, func| {
            let tp = func();
            if tp.is_null() || !unsafe { pyre_object::is_type(tp) } {
                return;
            }
            if type_slots
                .iter()
                .any(|&slot| std::ptr::eq(pyre_object::gc_roots::shadow_stack_get(slot), tp))
            {
                return;
            }
            let slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(tp);
            type_slots.push(slot);
        });

        let mut saw_bytesio = false;
        let mut saw_stringio = false;
        let mut saw_deque = false;
        let mut checked = 0usize;

        for &tp_slot in &type_slots {
            let tp = pyre_object::gc_roots::shadow_stack_get(tp_slot);
            let ns = unsafe { pyre_object::w_type_get_dict_ptr(tp) } as PyObjectRef;
            if ns.is_null() {
                continue;
            }
            let ns_slot = pyre_object::gc_roots::shadow_stack_len();
            let _ = pyre_object::gc_roots::pin_root(ns);
            let entries = unsafe {
                pyre_object::w_dict_items(pyre_object::gc_roots::shadow_stack_get(ns_slot))
            };
            let entry_slots: Vec<usize> = entries
                .iter()
                .map(|(_, entry)| {
                    let slot = pyre_object::gc_roots::shadow_stack_len();
                    let _ = pyre_object::gc_roots::pin_root(*entry);
                    slot
                })
                .collect();
            for entry_slot in entry_slots {
                let entry = pyre_object::gc_roots::shadow_stack_get(entry_slot);
                if entry.is_null() {
                    continue;
                }
                let descr = unsafe {
                    if pyre_object::function::is_classmethod(entry) {
                        pyre_object::function::w_classmethod_get_func(entry)
                    } else if pyre_object::function::is_staticmethod(entry) {
                        pyre_object::function::w_staticmethod_get_func(entry)
                    } else {
                        entry
                    }
                };
                if descr.is_null() || !unsafe { crate::function::is_function_carrier(descr) } {
                    continue;
                }
                let descr_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = pyre_object::gc_roots::pin_root(descr);
                let descr = pyre_object::gc_roots::shadow_stack_get(descr_slot);
                let code = unsafe { crate::function::getcode(descr) } as PyObjectRef;
                if code.is_null() || !unsafe { is_builtin_code(code) } {
                    continue;
                }
                let code_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = pyre_object::gc_roots::pin_root(code);
                let code = pyre_object::gc_roots::shadow_stack_get(code_slot);
                let bc = code as *const BuiltinCode;
                let activation = unsafe { (*bc).activation };
                if activation.is_null() {
                    continue;
                }
                let owner_ptr = unsafe { (*bc).owner };
                if owner_ptr.is_null() {
                    continue;
                }
                let owner = unsafe { &*owner_ptr };
                if owner.is_instance.is_none() {
                    continue;
                }
                let n = match unsafe { (*bc).sig.as_ref() } {
                    Some(sig) => sig.scope_length().max(1),
                    None => 1,
                };
                let arr = crate::argument::alloc_scope_array(n).expect("scope array");
                let arr_slot = pyre_object::gc_roots::shadow_stack_len();
                let _ = pyre_object::gc_roots::pin_root(arr as PyObjectRef);
                let float = pyre_object::gc_roots::shadow_stack_get(float_slot);
                unsafe {
                    (*(pyre_object::gc_roots::shadow_stack_get(arr_slot)
                        as *mut pyre_object::FixedObjectArray))
                        .set_ref(0, float);
                }
                let float = pyre_object::gc_roots::shadow_stack_get(float_slot);
                let code = pyre_object::gc_roots::shadow_stack_get(code_slot);
                let bc = code as *const BuiltinCode;
                let owner = unsafe { &*(*bc).owner };
                let name = unsafe { (*bc).name };
                let type_name = owner.type_name;
                let expected = receiver_mismatch(type_name, name, Some(float))
                    .expect_err("receiver_mismatch is a TypeError");
                let expected_text = expected.message_text();
                let activation = unsafe { (*bc).activation };
                let scope = pyre_object::gc_roots::shadow_stack_get(arr_slot);
                match unsafe { ((*activation).run)(scope) } {
                    Ok(_) => panic!("{type_name}.{name} accepted a float receiver"),
                    Err(err) => {
                        let got = err.message_text();
                        assert_eq!(
                            got, expected_text,
                            "{type_name}.{name} foreign-receiver error"
                        );
                    }
                }
                match type_name {
                    "_io.BytesIO" => saw_bytesio = true,
                    "_io.StringIO" => saw_stringio = true,
                    "collections.deque" => saw_deque = true,
                    _ => {}
                }
                checked += 1;
            }
        }
        assert!(
            checked > 0,
            "no stamped method with a layout test was found"
        );
        assert!(saw_bytesio, "no stamped _io.BytesIO method was checked");
        assert!(saw_stringio, "no stamped _io.StringIO method was checked");
        assert!(saw_deque, "no stamped collections.deque method was checked");
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__gateway.rs"
    ));
}
