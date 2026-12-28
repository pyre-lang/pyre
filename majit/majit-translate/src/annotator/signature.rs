//! Signature / annotation-spec helpers.
//!
//! RPython upstream: `rpython/annotator/signature.py` (184 LOC).
//!
//! Ports `annotation`, `annotationoftype`, `_compute_annotation`,
//! `_validate_annotation_size`, `Sig`, `SignatureError`,
//! `finish_type`, `enforce_signature_args`, and
//! `enforce_signature_return`.
//!
//! ## TODO: AnnotationSpec enum
//!
//! Upstream `annotation(t, bookkeeper=None)` accepts a polymorphic
//! Python `t` value — a type object, list, dict, tuple, `SomeObject`
//! instance, `lltype.LowLevelType`, or extregistry entry. Rust has no
//! dynamic-type equivalent, so the input is modelled as the
//! [`AnnotationSpec`] enum. Each enum variant maps to one branch of
//! upstream's `isinstance(t, …)` dispatch.
//!
//! ## Dependency-blocked paths
//!
//! * `extregistry` value-level branch (`_compute_annotation`
//!   signature.py:25-26, 73-76) — wired in
//!   [`crate::annotator::bookkeeper::Bookkeeper::immutablevalue`] via
//!   [`crate::translator::rtyper::extregistry::is_registered`]; per-entry
//!   coverage extends as registrations land.
//! * `extregistry` type-level branch (`annotationoftype`
//!   signature.py) — wired below in [`annotationoftype`] via
//!   [`crate::translator::rtyper::extregistry::is_registered_type`] /
//!   `lookup_type`.
//! * `lltype.LowLevelType` branch (`_compute_annotation`
//!   signature.py:59-60) — `lltype.py` is now ported under
//!   [`crate::translator::rtyper::lltypesystem::lltype`]; the
//!   signature.py:59-60 dispatch (build a `SomeLowLevelType` from a
//!   `LowLevelType` instance) still needs the matching
//!   `SomeLowLevelType` variant on [`super::model::SomeValue`] before
//!   wire-up.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use super::bookkeeper::Bookkeeper;
use super::dictdef::DictDef;
use super::listdef::ListDef;
use super::model::{
    AnnotatorError, SomeBool, SomeDict, SomeFloat, SomeInstance, SomeInteger, SomeList,
    SomeObjectTrait, SomeString, SomeTuple, SomeType, SomeUnicodeString, SomeValue, s_none, union,
};
use crate::flowspace::model::{ConstValue, HOST_ENV, HostObject, host_class_mro_lookup};
use crate::translator::rtyper::extregistry;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

/// Polymorphic input to [`annotation`] / [`annotationoftype`].
///
/// Matches upstream `t` parameter shape (signature.py:30, :80). Each
/// variant maps to one branch of upstream's dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AnnotationSpec {
    /// `bool` type object — upstream `t is bool`.
    Bool,
    /// `int` type object — upstream `t is int`.
    Int,
    /// `float` type object — upstream `t is float`.
    Float,
    /// `str` type object (or subclass per upstream `issubclass(t, str)`).
    Str,
    /// `unicode` type object — upstream `t is unicode`.
    Unicode,
    /// `types.NoneType` / `None` — upstream `t is types.NoneType`.
    NoneType,
    /// `type` type object — upstream `t is type`.
    Type,
    /// User class passed as a host class object. Upstream
    /// `elif bookkeeper and not hasattr(t, '_freeze_'): return
    /// SomeInstance(bookkeeper.getuniqueclassdef(t))`
    /// (signature.py:103-104). The qualified name is preserved by the
    /// carried [`HostObject`] (`.qualname()`).
    UserClass(HostObject),
    /// `[X]` — list-of-X annotation (signature.py).
    List(Box<AnnotationSpec>),
    /// `{K: V}` — dict-with-K-keys-and-V-values annotation
    /// (signature.py:67-70).
    Dict(Box<AnnotationSpec>, Box<AnnotationSpec>),
    /// `(X, Y, ...)` — tuple annotation (signature.py).
    Tuple(Vec<AnnotationSpec>),
    /// Already-computed `SomeValue` — upstream `isinstance(t,
    /// SomeObject)` short-circuit (signature.py:57-58). The `Rc` is the
    /// identity of the object in `_annotation_key`.
    Already(Rc<SomeValue>),
    /// An item of a container, classified by [`AnnotationSpec::from_const`]
    /// when `annotation(item)` reaches it.
    Const(ConstValue),
    /// `extregistry.is_registered(t)`: the entry's
    /// `compute_result_annotation()`.
    Registered(ConstValue),
}

impl AnnotationSpec {
    /// The `t` argument of `annotation(t)` (`_compute_annotation`,
    /// signature.py) as a constant.
    pub fn from_const(t: &ConstValue) -> Result<Self, AnnotatorError> {
        // `_validate_annotation_size`, then the read of `t[0]`.
        let one = |len: usize, type_: &str| match len {
            0 => Err(AnnotatorError::new(format!(
                "IndexError: {type_} index out of range"
            ))),
            1 => Ok(()),
            _ => Err(AnnotatorError::new(format!(
                "TypeError: Cannot specify multiple types in a {type_} (try using tuple)"
            ))),
        };
        let item = |t: &ConstValue| Box::new(AnnotationSpec::Const(t.clone()));
        match t {
            ConstValue::LowLevelType(t) => Ok(AnnotationSpec::Already(Rc::new(
                crate::translator::rtyper::llannotation::lltype_to_annotation((**t).clone()),
            ))),
            ConstValue::List(items) => {
                one(items.len(), "list")?;
                Ok(AnnotationSpec::List(item(&items[0])))
            }
            ConstValue::Tuple(items) => Ok(AnnotationSpec::Tuple(
                items.iter().cloned().map(AnnotationSpec::Const).collect(),
            )),
            ConstValue::Dict(items) => {
                one(items.len(), "dict")?;
                let (key, value) = items.get_index(0).expect("one item");
                Ok(AnnotationSpec::Dict(item(key), item(value)))
            }
            ConstValue::ModuleDict(dict) => {
                let items = dict.items();
                one(items.len(), "dict")?;
                Ok(AnnotationSpec::Dict(item(&items[0].0), item(&items[0].1)))
            }
            ConstValue::None => Ok(AnnotationSpec::NoneType),
            t if extregistry::is_registered(t) => Ok(AnnotationSpec::Registered(t.clone())),
            t => super::binaryop::host_to_annotation_spec(t).ok_or_else(|| {
                AnnotatorError::new(format!("TypeError: Annotation of type {t:?} not supported"))
            }),
        }
    }
}

/// RPython `class SignatureError(AnnotatorError)` (signature.py).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignatureError(pub String);

impl SignatureError {
    pub fn new(msg: impl Into<String>) -> Self {
        SignatureError(msg.into())
    }
}

impl std::fmt::Display for SignatureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SignatureError: {}", self.0)
    }
}

impl std::error::Error for SignatureError {}

impl From<SignatureError> for AnnotatorError {
    fn from(e: SignatureError) -> Self {
        AnnotatorError::new(e.0)
    }
}

/// RPython `_validate_annotation_size(t)` (signature.py).
///
/// Upstream rejects multi-element lists / dicts (which indicate an
/// ill-formed annotation spec); tuples are always accepted regardless
/// of length. The Rust [`AnnotationSpec`] already enforces the
/// single-element invariant structurally (`List(Box<..>)`,
/// `Dict(K, V)`), so this function is a no-op kept for structural
/// parity with the upstream call sites in `_compute_annotation`.
fn validate_annotation_size(_spec: &AnnotationSpec) -> Result<(), SignatureError> {
    Ok(())
}

/// The value of `_annotation_key(t)` (signature.py).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum AnnotationKey {
    /// A tuple, `('list', _annotation_key(t[0]))` or
    /// `('dict', _annotation_key(t.items()[0]))`.
    Tuple(Vec<AnnotationKey>),
    /// A `SomeObject`. It defines `__eq__` alone, so its hash is its
    /// identity.
    Annotation(AnnotationId),
    /// Any other `t`, itself.
    Other(ConstValue),
}

/// A `SomeObject` keyed by its identity. The key keeps the object alive.
#[derive(Clone, Debug)]
struct AnnotationId(Rc<SomeValue>);

impl PartialEq for AnnotationId {
    fn eq(&self, other: &Self) -> bool {
        Rc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for AnnotationId {}

impl std::hash::Hash for AnnotationId {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Rc::as_ptr(&self.0).hash(state);
    }
}

thread_local! {
    /// `_annotation_cache = {}` (signature.py). An annotation holds `Rc`
    /// cells (`ListDef`, `DictDef`), so a [`SomeValue`] never leaves the
    /// thread that built it. No other thread can hold a cached annotation,
    /// or an annotation to compare with one.
    static _ANNOTATION_CACHE: RefCell<HashMap<AnnotationKey, SomeValue>> =
        RefCell::new(HashMap::new());
}

/// RPython `_annotation_key(t)` (signature.py).
fn annotation_key(spec: &AnnotationSpec) -> Result<AnnotationKey, SignatureError> {
    let tagged = |tag: &str, key: AnnotationKey| {
        AnnotationKey::Tuple(vec![AnnotationKey::Other(ConstValue::byte_str(tag)), key])
    };
    let constant = |t: &ConstValue| AnnotationSpec::Const(t.clone());
    let builtin = |name: &str| AnnotationKey::Other(ConstValue::builtin(name));
    Ok(match spec {
        AnnotationSpec::List(item) => tagged("list", annotation_key(item)?),
        AnnotationSpec::Dict(key, value) => {
            let item = vec![annotation_key(key)?, annotation_key(value)?];
            tagged("dict", AnnotationKey::Tuple(item))
        }
        AnnotationSpec::Tuple(items) => {
            AnnotationKey::Tuple(items.iter().map(annotation_key).collect::<Result<_, _>>()?)
        }
        AnnotationSpec::Already(s_obj) => AnnotationKey::Annotation(AnnotationId(s_obj.clone())),
        AnnotationSpec::UserClass(cls) => AnnotationKey::Other(ConstValue::HostObject(cls.clone())),
        AnnotationSpec::Registered(t) => AnnotationKey::Other(t.clone()),
        AnnotationSpec::Const(t) => {
            let one = |len: usize| match len {
                1 => Ok(()),
                _ => Err(SignatureError::new(format!(
                    "AssertionError: annotation {t:?} must have one item"
                ))),
            };
            let dict = |key: &ConstValue, value: &ConstValue| {
                AnnotationSpec::Dict(Box::new(constant(key)), Box::new(constant(value)))
            };
            let container = match t {
                ConstValue::List(items) => {
                    one(items.len())?;
                    AnnotationSpec::List(Box::new(constant(&items[0])))
                }
                ConstValue::Dict(items) => {
                    one(items.len())?;
                    let (key, value) = items.get_index(0).expect("one item");
                    dict(key, value)
                }
                ConstValue::ModuleDict(items) => {
                    let items = items.items();
                    one(items.len())?;
                    dict(&items[0].0, &items[0].1)
                }
                ConstValue::Tuple(items) => {
                    AnnotationSpec::Tuple(items.iter().map(constant).collect())
                }
                // `return t`: a type object is keyed by itself, so a `str`
                // subclass is not `str`.
                _ => return Ok(AnnotationKey::Other(t.clone())),
            };
            annotation_key(&container)?
        }
        AnnotationSpec::Bool => builtin("bool"),
        AnnotationSpec::Int => builtin("int"),
        AnnotationSpec::Float => builtin("float"),
        AnnotationSpec::Str => builtin("str"),
        AnnotationSpec::Unicode => builtin("unicode"),
        AnnotationSpec::NoneType => builtin("NoneType"),
        AnnotationSpec::Type => builtin("type"),
    })
}

/// RPython `annotation(t, bookkeeper=None)` (signature.py).
pub fn annotation(
    spec: &AnnotationSpec,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<SomeValue, SignatureError> {
    if bookkeeper.is_none() {
        let key = annotation_key(spec)?;
        if let Some(t) = _ANNOTATION_CACHE.with(|cache| cache.borrow().get(&key).cloned()) {
            return Ok(t);
        }
        let t = compute_annotation(spec, bookkeeper)?;
        _ANNOTATION_CACHE.with(|cache| cache.borrow_mut().insert(key, t.clone()));
        return Ok(t);
    }
    compute_annotation(spec, bookkeeper)
}

/// RPython `_compute_annotation(t, bookkeeper=None)` (signature.py).
fn compute_annotation(
    spec: &AnnotationSpec,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<SomeValue, SignatureError> {
    validate_annotation_size(spec)?;
    match spec {
        AnnotationSpec::Const(t) => {
            let spec = AnnotationSpec::from_const(t)
                .map_err(|e| SignatureError::new(e.msg.unwrap_or_default()))?;
            compute_annotation(&spec, bookkeeper)
        }
        // upstream: `if isinstance(t, SomeObject): return t`.
        AnnotationSpec::Already(sv) => Ok(sv.as_ref().clone()),
        // upstream: `elif isinstance(t, list): return SomeList(
        //     ListDef(bookkeeper, annotation(t[0]), mutated=True, resized=True))`.
        AnnotationSpec::List(inner) => {
            let s_inner = annotation(inner, None)?;
            Ok(SomeValue::List(SomeList::new(ListDef::new(
                bookkeeper.cloned(),
                s_inner,
                true,
                true,
            ))))
        }
        // upstream: `elif isinstance(t, tuple): return SomeTuple(tuple([annotation(i) ...]))`.
        AnnotationSpec::Tuple(items) => {
            let items_s = items
                .iter()
                .map(|i| annotation(i, None))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(SomeValue::Tuple(SomeTuple::new(items_s)))
        }
        // upstream: `elif isinstance(t, dict): return SomeDict(
        //     DictDef(bookkeeper, annotation(t.keys()[0]), annotation(t.values()[0])))`.
        AnnotationSpec::Dict(k_spec, v_spec) => {
            let s_k = annotation(k_spec, None)?;
            let s_v = annotation(v_spec, None)?;
            Ok(SomeValue::Dict(SomeDict::new(DictDef::new(
                bookkeeper.cloned(),
                s_k,
                s_v,
                false,
                false,
                false,
            ))))
        }
        // upstream: `elif type(t) is types.NoneType: return s_None`.
        AnnotationSpec::NoneType => Ok(s_none()),
        // upstream: `elif extregistry.is_registered(t): entry =
        //     extregistry.lookup(t); entry.bookkeeper = bookkeeper;
        //     return entry.compute_result_annotation()`.
        AnnotationSpec::Registered(t) => extregistry::lookup(t)
            .ok_or_else(|| SignatureError(format!("KeyError: {t:?}")))?
            .compute_result_annotation(bookkeeper, &[], &Default::default())
            .map_err(|e| SignatureError(e.to_string())),
        // upstream: everything else delegates to annotationoftype.
        _ => annotationoftype(spec, bookkeeper),
    }
}

/// RPython `annotationoftype(t, bookkeeper=False)` (signature.py).
///
/// Builds the most-precise [`SomeValue`] for a plain Python type
/// object. `bookkeeper` is `Some` when the caller has a live
/// bookkeeper — upstream guards `extregistry` / user-class paths
/// behind that truthiness.
pub fn annotationoftype(
    spec: &AnnotationSpec,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<SomeValue, SignatureError> {
    match spec {
        AnnotationSpec::Bool => Ok(SomeValue::Bool(SomeBool::new())),
        AnnotationSpec::Int => Ok(SomeValue::Integer(SomeInteger::default())),
        AnnotationSpec::Float => Ok(SomeValue::Float(SomeFloat::new())),
        AnnotationSpec::Str => Ok(SomeValue::String(SomeString::default())),
        AnnotationSpec::Unicode => Ok(SomeValue::UnicodeString(SomeUnicodeString::default())),
        AnnotationSpec::NoneType => Ok(s_none()),
        AnnotationSpec::Type => Ok(SomeValue::Type(SomeType::new())),
        AnnotationSpec::UserClass(cls) => {
            // upstream signature.py:98-100:
            //     elif bookkeeper and extregistry.is_registered_type(t):
            //         return (extregistry.lookup_type(t)
            //                 .compute_annotation_bk(bookkeeper))
            //
            // HostObject type entries are registered in extregistry's
            // EXT_REGISTRY_BY_TYPE analogue; misses fall through to
            // the `getuniqueclassdef` UserClass path below.
            if let Some(bk) = bookkeeper
                && crate::translator::rtyper::extregistry::is_registered_type(cls)
            {
                let entry = crate::translator::rtyper::extregistry::lookup_type(cls).expect(
                    "annotationoftype: extregistry.lookup_type must succeed after \
                     is_registered_type",
                );
                return entry.compute_annotation_bk(bk).map_err(|e| {
                    SignatureError::new(format!(
                        "Annotation of registered type {:?}: {}",
                        cls.qualname(),
                        e
                    ))
                });
            }
            // upstream signature.py:103-104:
            //     elif bookkeeper and not hasattr(t, '_freeze_'):
            //         return SomeInstance(bookkeeper.getuniqueclassdef(t))
            if let Some(bk) = bookkeeper
                && host_class_mro_lookup(cls, "_freeze_").is_none()
            {
                let classdef = bk.getuniqueclassdef(cls).map_err(|e| {
                    SignatureError::new(format!(
                        "Annotation of user class {:?}: {}",
                        cls.qualname(),
                        e
                    ))
                })?;
                Ok(SomeValue::Instance(SomeInstance::new(
                    Some(classdef),
                    false,
                    std::collections::BTreeMap::new(),
                )))
            } else {
                // upstream signature.py:106 — `raise TypeError("Annotation
                // of type %r not supported" % (t,))`.
                Err(SignatureError(format!(
                    "Annotation of type {:?} not supported",
                    cls.qualname()
                )))
            }
        }
        // List / Dict / Tuple / Already fall through here when the
        // caller entered via `annotationoftype` directly rather than
        // through `annotation`. Upstream's assertion at
        // signature.py — `assert isinstance(t, (type, types.ClassType))`
        // — rules out containers; map to SignatureError.
        _ => Err(SignatureError(format!(
            "annotationoftype: spec {spec:?} is not a type object"
        ))),
    }
}

/// Upstream `Sig.argtypes[i]` element taxonomy (signature.py).
///
/// Each variant maps to one branch of upstream's dispatch loop:
///
/// | Upstream predicate                                    | Rust variant           |
/// |-------------------------------------------------------|------------------------|
/// | `isinstance(argtype, (FunctionType, MethodType))`     | `DynamicCallable`      |
/// | `argtype is lltype.Void`                              | `Void`                 |
/// | `argtype is None`                                     | `PassThrough`          |
/// | `argtype is NOT_CONSTANT`                             | `NotConstant`          |
/// | `else` (type object / `AnnotationSpec`)               | `Spec(AnnotationSpec)` |
///
/// Keeping the variants distinct preserves upstream's assertions
/// (e.g. `Void` requires the inputcell to be a constant `SomePBC` /
/// `SomeNone`) and the `NOT_CONSTANT → not_const` semantics.
#[derive(Clone)]
pub enum SigArgType {
    /// `types.FunctionType` / `types.MethodType` — upstream invokes
    /// `argtype = argtype(*inputcells)` (signature.py) to
    /// resolve the real argtype at call time. The Rust port models
    /// the callable as a [`SigArgFn`].
    DynamicCallable(SigArgFn),
    /// `lltype.Void` — upstream requires the inputcell to be a
    /// constant `SomePBC` / `SomeNone`; passes the inputcell through
    /// unchanged (signature.py:121-127).
    Void,
    /// `argtype is None` — "no change", pass the inputcell through
    /// unchanged (signature.py:128-129).
    PassThrough,
    /// `NOT_CONSTANT` sentinel — upstream drops the `const` tag on
    /// the inputcell via `not_const` (signature.py:130-132).
    NotConstant,
    /// An `argtype` object, classified by [`SigArgType::from_const`] when
    /// `Sig.__call__` reaches it, after the calls of the functions before it.
    Const(ConstValue),
    /// Plain type object / `AnnotationSpec` — upstream's `else`
    /// branch dispatches to `annotation(argtype, bookkeeper=...)`
    /// (signature.py:134).
    Spec(AnnotationSpec),
}

impl std::fmt::Debug for SigArgType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SigArgType::DynamicCallable(_) => f.write_str("DynamicCallable(<closure>)"),
            SigArgType::Void => f.write_str("Void"),
            SigArgType::PassThrough => f.write_str("PassThrough"),
            SigArgType::NotConstant => f.write_str("NotConstant"),
            SigArgType::Const(value) => write!(f, "Const({value:?})"),
            SigArgType::Spec(s) => write!(f, "Spec({s:?})"),
        }
    }
}

impl PartialEq for SigArgType {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (SigArgType::Void, SigArgType::Void) => true,
            (SigArgType::PassThrough, SigArgType::PassThrough) => true,
            (SigArgType::NotConstant, SigArgType::NotConstant) => true,
            (SigArgType::Const(a), SigArgType::Const(b)) => a == b,
            (SigArgType::Spec(a), SigArgType::Spec(b)) => a == b,
            // `DynamicCallable` closures are opaque — match upstream
            // `types.FunctionType` identity by Arc pointer equality.
            (SigArgType::DynamicCallable(a), SigArgType::DynamicCallable(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl Eq for SigArgType {}

impl From<AnnotationSpec> for SigArgType {
    fn from(spec: AnnotationSpec) -> Self {
        SigArgType::Spec(spec)
    }
}

/// RPython `class Sig` (signature.py).
///
/// Carries the list of argument types declared via `@signature(...)`.
/// [`Self::call`] walks `inputcells` against `argtypes`, branching per
/// [`SigArgType`] variant (signature.py:118-134).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sig {
    pub argtypes: Vec<SigArgType>,
}

/// `rpython.rlib.objectmodel.NOT_CONSTANT`.
fn not_constant() -> HostObject {
    HOST_ENV
        .import_module("rpython.rlib.objectmodel")
        .and_then(|module| module.module_get("NOT_CONSTANT"))
        .expect("objectmodel.NOT_CONSTANT")
}

/// A function of the input annotations that computes an `argtype`
/// (`argtype(*inputcells)` in `Sig.__call__`). It takes and returns
/// annotations, so it is host code: a Rust function, not a flow-space one.
pub type SigArgFn = Arc<dyn Fn(&[SomeValue]) -> Result<SigArgType, SignatureError> + Send + Sync>;

/// One item of a function's `_annenforceargs_`.
#[derive(Clone)]
pub enum EnforcedArg {
    Const(ConstValue),
    /// A `SomeObject`, or a container of one, such as `[s_Str0]`. Host
    /// functions are shared between threads and annotations are not, so this
    /// builds the object for the thread that annotates.
    Spec(Arc<dyn Fn() -> AnnotationSpec + Send + Sync>),
    Function(SigArgFn),
}

impl std::fmt::Debug for EnforcedArg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EnforcedArg::Const(value) => value.fmt(f),
            EnforcedArg::Spec(_) => f.write_str("<annotation>"),
            EnforcedArg::Function(_) => f.write_str("<function>"),
        }
    }
}

/// A function's `_annenforceargs_`: the `types` that `enforceargs` stores, or
/// a callable, which upstream always is a `Sig`. An empty `types` enforces
/// nothing, and `Sig()` enforces that there is no argument.
#[derive(Clone, Debug)]
pub enum EnforceArgs {
    Types(Vec<EnforcedArg>),
    Sig(Vec<EnforcedArg>),
}

impl EnforceArgs {
    /// The items of `enforceargs`, or `None` where `if enforceargs:` is false.
    pub fn truthy(&self) -> Option<&[EnforcedArg]> {
        match self {
            EnforceArgs::Types(types) if types.is_empty() => None,
            EnforceArgs::Types(types) | EnforceArgs::Sig(types) => Some(types),
        }
    }
}

impl From<Vec<EnforcedArg>> for EnforceArgs {
    fn from(types: Vec<EnforcedArg>) -> Self {
        EnforceArgs::Types(types)
    }
}

impl From<ConstValue> for EnforcedArg {
    fn from(value: ConstValue) -> Self {
        EnforcedArg::Const(value)
    }
}

impl EnforcedArg {
    /// The `argtype` that `Sig(*self.pyobj._annenforceargs_)` holds.
    pub fn argtype(&self) -> SigArgType {
        match self {
            EnforcedArg::Const(value) => SigArgType::Const(value.clone()),
            EnforcedArg::Spec(spec) => SigArgType::Spec(spec()),
            EnforcedArg::Function(f) => SigArgType::DynamicCallable(f.clone()),
        }
    }
}

impl SigArgType {
    /// A constant `argtype` of `Sig(*argtypes)`.
    pub fn from_const(argtype: &ConstValue) -> Result<Self, AnnotatorError> {
        match argtype {
            ConstValue::None => Ok(SigArgType::PassThrough),
            ConstValue::LowLevelType(t) if **t == LowLevelType::Void => Ok(SigArgType::Void),
            ConstValue::HostObject(obj) if *obj == not_constant() => Ok(SigArgType::NotConstant),
            argtype => AnnotationSpec::from_const(argtype).map(SigArgType::Spec),
        }
    }
}

impl Sig {
    /// RPython `Sig.__init__(*argtypes)` (signature.py:110-111).
    pub fn new(argtypes: Vec<SigArgType>) -> Self {
        Sig { argtypes }
    }

    /// Convenience constructor for the common case where every
    /// argtype is a plain [`AnnotationSpec`]. Equivalent to
    /// `Sig::new(specs.into_iter().map(SigArgType::Spec).collect())`.
    pub fn from_specs(specs: Vec<AnnotationSpec>) -> Self {
        Sig {
            argtypes: specs.into_iter().map(SigArgType::Spec).collect(),
        }
    }

    /// RPython `Sig.__call__(self, funcdesc, inputcells)`
    /// (signature.py:113-147).
    ///
    /// ```python
    /// def __call__(self, funcdesc, inputcells):
    ///     args_s = []
    ///     for i, argtype in enumerate(self.argtypes):
    ///         if isinstance(argtype, (types.FunctionType, types.MethodType)):
    ///             argtype = argtype(*inputcells)
    ///         if argtype is lltype.Void: ...
    ///         elif argtype is None:
    ///             args_s.append(inputcells[i])
    ///         elif argtype is NOT_CONSTANT:
    ///             args_s.append(not_const(inputcells[i]))
    ///         else:
    ///             args_s.append(annotation(argtype, bookkeeper=funcdesc.bookkeeper))
    ///     if len(inputcells) != len(args_s):
    ///         raise SignatureError(...)
    ///     for i, (s_arg, s_input) in enumerate(zip(args_s, inputcells)):
    ///         s_input = unionof(s_input, s_arg)
    ///         if not s_arg.contains(s_input):
    ///             raise SignatureError(...)
    ///     inputcells[:] = args_s
    /// ```
    pub fn call(
        &self,
        funcname: &str,
        bookkeeper: &Rc<Bookkeeper>,
        inputcells: &mut [SomeValue],
    ) -> Result<(), SignatureError> {
        // upstream: `args_s = []; for i, argtype in enumerate(self.argtypes):`.
        let mut args_s: Vec<SomeValue> = Vec::with_capacity(self.argtypes.len());
        for (i, argtype_slot) in self.argtypes.iter().enumerate() {
            // upstream signature.py:119-120 — a callable argtype
            // resolves to the real argtype by invoking `argtype(*inputcells)`.
            // Resolve the callable once so the subsequent branches can
            // treat the result uniformly.
            let resolved: SigArgType = match argtype_slot {
                SigArgType::DynamicCallable(f) => f(inputcells)?,
                // The body of a flow-space function has no host evaluator, so
                // `argtype(*inputcells)` needs `EnforcedArg::Function`.
                SigArgType::Const(ConstValue::HostObject(f))
                    if f.is_user_function() || f.is_bound_method() =>
                {
                    return Err(SignatureError::new(format!(
                        "{funcname}: cannot call argtype {i}, {f:?}: it has no host-level body",
                    )));
                }
                other => other.clone(),
            };
            let resolved = match resolved {
                SigArgType::Const(value) => SigArgType::from_const(&value)
                    .map_err(|e| SignatureError::new(e.msg.unwrap_or_default()))?,
                other => other,
            };
            match resolved {
                // upstream signature.py — `lltype.Void` branch:
                // assert the inputcell is a constant SomePBC/SomeNone,
                // pass it through unchanged.
                SigArgType::Void => {
                    let Some(s_input) = inputcells.get(i) else {
                        return Err(SignatureError::new(format!(
                            "{funcname}: Void argtype at index {i} has no inputcell",
                        )));
                    };
                    let is_pbc_or_none = matches!(s_input, SomeValue::PBC(_) | SomeValue::None_(_));
                    if !(is_pbc_or_none && s_input.is_constant()) {
                        return Err(SignatureError::new(format!(
                            "{funcname}: Void argtype at index {i} expects a constant SomePBC/SomeNone, got {s_input:?}",
                        )));
                    }
                    args_s.push(s_input.clone());
                }
                // upstream signature.py — `argtype is None`:
                // pass the inputcell through unchanged.
                SigArgType::PassThrough => {
                    args_s.push(inputcells.get(i).cloned().unwrap_or(SomeValue::Impossible));
                }
                // upstream signature.py — `argtype is NOT_CONSTANT`:
                // drop the constant tag via `not_const`.
                SigArgType::NotConstant => {
                    let s_input = inputcells.get(i).cloned().unwrap_or(SomeValue::Impossible);
                    args_s.push(super::model::not_const(&s_input));
                }
                // upstream signature.py:134 — `else: args_s.append(
                // annotation(argtype, bookkeeper=funcdesc.bookkeeper))`.
                SigArgType::Spec(spec) => {
                    args_s.push(annotation(&spec, Some(bookkeeper))?);
                }
                // `DynamicCallable` was resolved above; if `f` returns
                // another `DynamicCallable` we reject to match upstream's
                // `argtype(*inputcells)` returning a callable being the
                // caller's programming error.
                SigArgType::DynamicCallable(_) | SigArgType::Const(_) => {
                    return Err(SignatureError::new(format!(
                        "{funcname}: DynamicCallable at index {i} returned another DynamicCallable",
                    )));
                }
            }
        }
        // upstream: `if len(inputcells) != len(args_s): raise SignatureError`.
        if inputcells.len() != args_s.len() {
            return Err(SignatureError::new(format!(
                "{}: expected {} args, got {}",
                funcname,
                args_s.len(),
                inputcells.len()
            )));
        }
        // upstream: `for i, (s_arg, s_input) in enumerate(zip(args_s, inputcells)):
        //             s_input = unionof(s_input, s_arg);
        //             if not s_arg.contains(s_input): raise SignatureError`.
        for (i, (s_arg, s_input)) in args_s.iter().zip(inputcells.iter()).enumerate() {
            let s_merged =
                super::model::union(s_input, s_arg).map_err(|e| SignatureError::new(e.msg))?;
            if !s_arg.contains(&s_merged) {
                return Err(SignatureError::new(format!(
                    "{} argument {}:\nexpected {:?},\n     got {:?}",
                    funcname,
                    i + 1,
                    s_arg,
                    s_merged
                )));
            }
        }
        // upstream: `inputcells[:] = args_s`.
        for (slot, new_s) in inputcells.iter_mut().zip(args_s) {
            *slot = new_s;
        }
        Ok(())
    }
}

/// Marker types from `rpython/rlib/types.py` referenced by
/// [`finish_type`]. Upstream carries `SelfTypeMarker` and
/// `AnyTypeMarker` classes; Rust collapses them into a single enum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeMarker {
    /// RPython `class SelfTypeMarker` — declared via
    /// `annotation.types.self()`. Upstream raises SignatureError
    /// during `finish_type` unless the enclosing class used
    /// `@rlib.signature.finishsigs()`.
    SelfType,
    /// RPython `class AnyTypeMarker` — "no specific type required".
    /// `finish_type` returns None for this marker.
    AnyType,
}

/// One entry in `enforce_signature_args.paramtypes` — the three
/// shapes upstream `finish_type` dispatches on (signature.py).
pub enum ParamType {
    /// Already a `SomeObject` instance — upstream `isinstance(paramtype,
    /// SomeObject)` branch.
    Annotation(Box<SomeValue>),
    /// `SelfTypeMarker` / `AnyTypeMarker`.
    Marker(TypeMarker),
    /// A callable that takes the bookkeeper and returns a SomeValue.
    /// Upstream: `return paramtype(bookkeeper)` — the callable
    /// pattern used by `rlib/types.py` type factories.
    Builder(fn(&Rc<Bookkeeper>) -> Result<SomeValue, SignatureError>),
}

impl std::fmt::Debug for ParamType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParamType::Annotation(v) => write!(f, "ParamType::Annotation({v:?})"),
            ParamType::Marker(m) => write!(f, "ParamType::Marker({m:?})"),
            ParamType::Builder(_) => write!(f, "ParamType::Builder(<fn>)"),
        }
    }
}

/// RPython `finish_type(paramtype, bookkeeper, func)` (signature.py).
///
/// Returns `Some(s)` when the paramtype resolves to a concrete
/// annotation, `None` when it is an "any" marker (per upstream
/// `return None` for `AnyTypeMarker`).
pub fn finish_type(
    paramtype: &ParamType,
    bookkeeper: &Rc<Bookkeeper>,
    func_name: &str,
) -> Result<Option<SomeValue>, SignatureError> {
    match paramtype {
        ParamType::Annotation(sv) => Ok(Some(sv.as_ref().clone())),
        ParamType::Marker(TypeMarker::SelfType) => Err(SignatureError(format!(
            "{func_name:?} argument declared as annotation.types.self(); class needs decorator \
             rlib.signature.finishsigs()"
        ))),
        ParamType::Marker(TypeMarker::AnyType) => Ok(None),
        ParamType::Builder(build) => Ok(Some(build(bookkeeper)?)),
    }
}

/// RPython `enforce_signature_args(funcdesc, paramtypes, actualtypes)`
/// (signature.py:163-176).
///
/// Walks `paramtypes` and `actualtypes` in lockstep: for each declared
/// parameter, verify the inferred annotation is contained in the
/// declared one, then overwrite the actual with the declared.
/// `AnyType` markers are skipped. Upstream reads `funcdesc.bookkeeper`
/// / `funcdesc.pyobj` to format the error message; the Rust port
/// takes the bookkeeper + a display name directly so it can run
/// without a `funcdesc` port.
pub fn enforce_signature_args(
    func_name: &str,
    bookkeeper: &Rc<Bookkeeper>,
    paramtypes: &[ParamType],
    actualtypes: &mut [SomeValue],
) -> Result<(), SignatureError> {
    assert_eq!(paramtypes.len(), actualtypes.len());
    let params_s = paramtypes
        .iter()
        .map(|pt| finish_type(pt, bookkeeper, func_name))
        .collect::<Result<Vec<_>, _>>()?;
    for (i, (s_param, s_actual)) in params_s.iter().zip(actualtypes.iter()).enumerate() {
        match s_param {
            None => continue,
            Some(s_param) => {
                if !s_param.contains(s_actual) {
                    return Err(SignatureError(format!(
                        "{func_name:?} argument {pos}:\nexpected {expected:?},\n     got {got:?}",
                        pos = i + 1,
                        expected = s_param,
                        got = s_actual
                    )));
                }
            }
        }
    }
    for (i, s_param) in params_s.iter().enumerate() {
        if let Some(sv) = s_param {
            actualtypes[i] = sv.clone();
        }
    }
    Ok(())
}

/// RPython `enforce_signature_return(funcdesc, sigtype, inferredtype)`
/// (signature.py:178-184).
pub fn enforce_signature_return(
    func_name: &str,
    bookkeeper: &Rc<Bookkeeper>,
    sigtype: &ParamType,
    inferredtype: &SomeValue,
) -> Result<Option<SomeValue>, SignatureError> {
    let s_sigret = finish_type(sigtype, bookkeeper, func_name)?;
    if let Some(ref s_sig) = s_sigret
        && !s_sig.contains(inferredtype)
    {
        return Err(SignatureError(format!(
            "{func_name:?} return value:\nexpected {expected:?},\n     got {got:?}",
            expected = s_sig,
            got = inferredtype
        )));
    }
    Ok(s_sigret)
}

// Keep the unused `union` import doc-visible so future callsites that
// land with the Sig.__call__ port can pick it up without re-adding
// the use statement.
fn _union_hold(a: &SomeValue, b: &SomeValue) -> Result<SomeValue, super::model::UnionError> {
    union(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::model::{SomeInteger, SomeValue};

    fn bk() -> Rc<Bookkeeper> {
        Rc::new(Bookkeeper::new())
    }

    #[test]
    fn sig_argtypes_from_constants() {
        let class = |name: &str| ConstValue::HostObject(HostObject::new_class(name, vec![]));
        let lltype = |t| ConstValue::LowLevelType(Box::new(t));
        let not_constant = ConstValue::HostObject(not_constant());
        let list = |items| ConstValue::List(std::sync::Arc::new(items));
        let builtin = |name: &str| ConstValue::HostObject(HOST_ENV.lookup_builtin(name).unwrap());
        let int = builtin("int");
        for (argtype, expected) in [
            (ConstValue::None, SigArgType::PassThrough),
            (lltype(LowLevelType::Void), SigArgType::Void),
            (not_constant, SigArgType::NotConstant),
            (builtin("bool"), SigArgType::Spec(AnnotationSpec::Bool)),
            (
                lltype(LowLevelType::Signed),
                SigArgType::Spec(AnnotationSpec::Already(Rc::new(
                    crate::translator::rtyper::llannotation::lltype_to_annotation(
                        LowLevelType::Signed,
                    ),
                ))),
            ),
            (
                list(vec![int.clone()]),
                SigArgType::Spec(AnnotationSpec::List(Box::new(AnnotationSpec::Const(int)))),
            ),
            (
                ConstValue::tuple(vec![ConstValue::Int(3), ConstValue::None]),
                SigArgType::Spec(AnnotationSpec::Tuple(vec![
                    AnnotationSpec::Const(ConstValue::Int(3)),
                    AnnotationSpec::Const(ConstValue::None),
                ])),
            ),
        ] {
            assert_eq!(SigArgType::from_const(&argtype), Ok(expected));
        }
        for (argtype, error) in [
            (list(vec![builtin("int"), builtin("str")]), "TypeError"),
            (list(Vec::new()), "IndexError"),
            (ConstValue::Int(3), "TypeError"),
            // Only `objectmodel.NOT_CONSTANT` itself is the marker.
            (
                ConstValue::HostObject(HostObject::new_opaque("objectmodel.NOT_CONSTANT")),
                "TypeError",
            ),
        ] {
            let err = SigArgType::from_const(&argtype).expect_err("not an argtype");
            assert!(
                err.msg.as_deref().unwrap_or("").starts_with(error),
                "{err:?}"
            );
        }
        // `annotation(i)` of an item precedes the read of the next item.
        let t = ConstValue::tuple(vec![class("C"), ConstValue::Int(3)]);
        let err = annotation(&AnnotationSpec::from_const(&t).unwrap(), None).unwrap_err();
        assert!(err.0.contains('C'), "{err:?}");
        // `annotation(t)` computes `_annotation_key(t)` first, on the whole `t`.
        let two = list(vec![ConstValue::None, ConstValue::None]);
        let t = AnnotationSpec::Const(ConstValue::tuple(vec![class("C"), two]));
        for (bookkeeper, error) in [
            (None, "AssertionError"),
            (Some(&bk()), "Annotation of type"),
        ] {
            let err = annotation(&t, bookkeeper).unwrap_err();
            assert!(err.0.starts_with(error), "{err:?}");
        }
        let module_dict = crate::flowspace::model::ModuleDict::default();
        module_dict.set("x", ConstValue::None);
        assert!(matches!(
            AnnotationSpec::from_const(&ConstValue::ModuleDict(module_dict)),
            Ok(AnnotationSpec::Dict(..))
        ));
        let t = ConstValue::tuple(vec![builtin("str"), ConstValue::None]);
        assert_eq!(
            annotation(&AnnotationSpec::from_const(&t).unwrap(), None),
            annotation(
                &AnnotationSpec::Tuple(vec![AnnotationSpec::Str, AnnotationSpec::NoneType]),
                None
            )
        );
        // `extregistry.lookup(StringBuilder).compute_result_annotation()`.
        let builder = HOST_ENV
            .import_module("rpython.rlib.rstring")
            .and_then(|module| module.module_get("StringBuilder"))
            .expect("rstring.StringBuilder");
        assert!(builder.is_class());
        let Ok(SigArgType::Spec(spec)) = SigArgType::from_const(&ConstValue::HostObject(builder))
        else {
            panic!("StringBuilder is an annotation");
        };
        for bookkeeper in [None, Some(&bk())] {
            assert!(matches!(
                annotation(&spec, bookkeeper),
                Ok(SomeValue::StringBuilder(_))
            ));
        }
        // `PrebuiltStringBuilderEntry` / `PrebuiltUnicodeBuilderEntry`.
        let rstring = HOST_ENV.import_module("rpython.rlib.rstring").unwrap();
        let prebuilt = |name: &str| {
            let class = rstring.module_get(name).unwrap();
            let instance = ConstValue::HostObject(HostObject::new_instance(class, vec![]));
            extregistry::lookup(&instance).unwrap().compute_annotation()
        };
        assert!(matches!(
            prebuilt("StringBuilder"),
            Ok(SomeValue::StringBuilder(_))
        ));
        assert!(matches!(
            prebuilt("UnicodeBuilder"),
            Ok(SomeValue::UnicodeBuilder(_))
        ));
        // `ForTypeEntry.compute_result_annotation` reads no bookkeeper; the
        // `ForValuesEntry` of an instance has no result annotation.
        let r_uint = HOST_ENV
            .import_module("rpython.rlib.rarithmetic")
            .and_then(|module| module.module_get("r_uint"))
            .expect("rarithmetic.r_uint");
        let spec = AnnotationSpec::from_const(&ConstValue::HostObject(r_uint)).expect("r_uint");
        assert!(matches!(
            annotation(&spec, None),
            Ok(SomeValue::Integer(s)) if s.unsigned
        ));
        let entry = extregistry::ExtRegistryEntry::ForValues {
            knowntype: crate::annotator::model::KnownType::Ruint,
            instance: None,
        };
        assert!(
            entry
                .compute_result_annotation(Some(&bk()), &[], &Default::default())
                .is_err()
        );
        // Entries whose result depends on their one argument.
        use extregistry::ExtRegistryEntry as Entry;
        let result = |entry: &Entry, s_arg: SomeValue| {
            entry.compute_result_annotation(None, &[Some(s_arg)], &Default::default())
        };
        let s_float = SomeValue::Float(SomeFloat::new());
        let s_longlong = result(&Entry::Float2LongLong, s_float.clone()).unwrap();
        assert!(matches!(&s_longlong, SomeValue::Integer(s) if !s.unsigned));
        assert_eq!(
            result(&Entry::LongLong2Float, s_longlong.clone()),
            Ok(s_float.clone())
        );
        let s_str = SomeValue::String(SomeString::default());
        assert!(result(&Entry::Float2LongLong, s_str.clone()).is_err());
        assert!(result(&Entry::LongLong2Float, s_str.clone()).is_err());
        // `ExtRegistryEntry.compute_annotation` is the function itself, and
        // `SomeBuiltin.call` runs its analyser without a bookkeeper.
        let longlong2float = HOST_ENV.import_module("longlong2float").unwrap();
        for (entry, name, s_arg, s_result) in [
            (
                Entry::Float2LongLong,
                "float2longlong",
                &s_float,
                &s_longlong,
            ),
            (
                Entry::LongLong2Float,
                "longlong2float",
                &s_longlong,
                &s_float,
            ),
        ] {
            let Ok(SomeValue::Builtin(mut s_func)) = entry.compute_annotation() else {
                panic!("{name} is a builtin");
            };
            assert_eq!(s_func.methodname.as_deref(), Some(name));
            s_func.base.const_box = Some(crate::flowspace::model::Constant::new(
                ConstValue::HostObject(longlong2float.module_get(name).unwrap()),
            ));
            let args = crate::annotator::argument::simple_args(vec![s_arg.clone()]);
            assert_eq!(
                SomeValue::Builtin(s_func).call(&args),
                Ok(Some(s_result.clone()))
            );
        }
        for (entry, name, s_arg) in [
            (Entry::Float2LongLong, "s_float", &s_float),
            (Entry::LongLong2Float, "s_longlong", &s_longlong),
            (Entry::NonConstant, "s_arg", &s_str),
            (Entry::AssertNotNone, "s_x", &s_str),
        ] {
            let by_keyword = |name: &str| {
                let kwds_s = [(name.to_string(), Some(s_arg.clone()))].into();
                entry.compute_result_annotation(None, &[], &kwds_s)
            };
            assert_eq!(by_keyword(name), result(&entry, s_arg.clone()));
            assert!(by_keyword(name).is_ok());
            assert!(by_keyword("s_other").is_err());
        }
        let record = |s_val: &SomeValue, s_const_val: &SomeValue| {
            let args_s = [Some(s_val.clone()), Some(s_const_val.clone())];
            Entry::RecordExactValue.compute_result_annotation(None, &args_s, &HashMap::new())
        };
        assert_eq!(record(&s_longlong, &s_longlong), Ok(s_longlong.clone()));
        assert!(record(&s_longlong, &s_str).is_err());
        assert_eq!(
            result(&Entry::NonConstant, s_str.clone()),
            Ok(s_str.clone())
        );
        assert_eq!(
            result(&Entry::AssertNotNone, s_str.clone()),
            Ok(s_str.nonnoneify())
        );
        // An unrelated object of the same name has no entry.
        let namesake = HostObject::new_opaque("rpython.rlib.rstring.StringBuilder");
        assert!(SigArgType::from_const(&ConstValue::HostObject(namesake)).is_err());
    }

    #[test]
    fn annotation_of_int_is_someinteger() {
        let s = annotation(&AnnotationSpec::Int, None).unwrap();
        assert!(matches!(s, SomeValue::Integer(_)));
    }

    #[test]
    fn annotation_of_bool_is_somebool() {
        let s = annotation(&AnnotationSpec::Bool, None).unwrap();
        assert!(matches!(s, SomeValue::Bool(_)));
    }

    #[test]
    fn annotation_of_float_str_unicode() {
        assert!(matches!(
            annotation(&AnnotationSpec::Float, None).unwrap(),
            SomeValue::Float(_)
        ));
        assert!(matches!(
            annotation(&AnnotationSpec::Str, None).unwrap(),
            SomeValue::String(_)
        ));
        assert!(matches!(
            annotation(&AnnotationSpec::Unicode, None).unwrap(),
            SomeValue::UnicodeString(_)
        ));
    }

    #[test]
    fn annotation_of_none_is_somenone() {
        let s = annotation(&AnnotationSpec::NoneType, None).unwrap();
        assert!(matches!(s, SomeValue::None_(_)));
    }

    #[test]
    fn annotation_of_type_is_sometype() {
        let s = annotation(&AnnotationSpec::Type, None).unwrap();
        assert!(matches!(s, SomeValue::Type(_)));
    }

    #[test]
    fn annotation_of_list_wraps_element() {
        // [int] → SomeList(ListDef(_, SomeInteger, mutated=True, resized=True))
        let s = annotation(
            &AnnotationSpec::List(Box::new(AnnotationSpec::Int)),
            Some(&bk()),
        )
        .unwrap();
        match s {
            SomeValue::List(l) => {
                assert!(matches!(l.listdef.s_value(), SomeValue::Integer(_)));
            }
            other => panic!("expected SomeList, got {other:?}"),
        }

        // `_annotation_cache`: without a bookkeeper one `t` has one
        // annotation, and `annotation(t[0])` passes none. `ListDef`
        // equality is the identity of its `ListItem`.
        let int = ConstValue::HostObject(HOST_ENV.lookup_builtin("int").expect("int"));
        let list = |item: ConstValue| ConstValue::List(Arc::new(vec![item]));
        let inner = AnnotationSpec::Const(list(int.clone()));
        let cached = annotation(&inner, None).unwrap();
        assert_eq!(annotation(&inner, None).unwrap(), cached);
        let spelled = AnnotationSpec::List(Box::new(AnnotationSpec::Int));
        assert_eq!(annotation(&spelled, None).unwrap(), cached);
        let bk = bk();
        assert_ne!(annotation(&inner, Some(&bk)).unwrap(), cached);
        let nested = AnnotationSpec::Const(list(list(int)));
        let [first, second] = [(), ()].map(|()| annotation(&nested, Some(&bk)).unwrap());
        assert_ne!(first, second);
        for s_list in [first, second] {
            let SomeValue::List(s_list) = s_list else {
                panic!("expected a list, got {s_list:?}");
            };
            assert_eq!(s_list.listdef.s_value(), cached);
        }
        // A `SomeObject` in the key is that object, not an equal one.
        let of_object = |s_obj: &Rc<SomeValue>| {
            AnnotationSpec::List(Box::new(AnnotationSpec::Already(s_obj.clone())))
        };
        let [s_obj, s_equal] = [(), ()].map(|()| Rc::new(cached.clone()));
        let of_s_obj = annotation(&of_object(&s_obj), None).unwrap();
        assert_eq!(annotation(&of_object(&s_obj), None).unwrap(), of_s_obj);
        assert_ne!(annotation(&of_object(&s_equal), None).unwrap(), of_s_obj);
        // `[StrSubclass]` and `[str]` have a `ListDef` each.
        let str_ = HOST_ENV.lookup_builtin("str").unwrap();
        let subclass = HostObject::new_class("pkg.Text", vec![str_.clone()]);
        let [of_str, of_subclass] = [str_, subclass].map(|cls| {
            let t = ConstValue::List(Arc::new(vec![ConstValue::HostObject(cls)]));
            annotation(&AnnotationSpec::Const(t), None).unwrap()
        });
        assert_ne!(of_str, of_subclass);
        let str_spec = AnnotationSpec::List(Box::new(AnnotationSpec::Str));
        assert_eq!(annotation(&str_spec, None).unwrap(), of_str);
    }

    #[test]
    fn annotation_of_tuple_walks_items() {
        let s = annotation(
            &AnnotationSpec::Tuple(vec![AnnotationSpec::Int, AnnotationSpec::Str]),
            None,
        )
        .unwrap();
        match s {
            SomeValue::Tuple(t) => {
                assert_eq!(t.items.len(), 2);
                assert!(matches!(t.items[0], SomeValue::Integer(_)));
                assert!(matches!(t.items[1], SomeValue::String(_)));
            }
            other => panic!("expected SomeTuple, got {other:?}"),
        }
    }

    #[test]
    fn annotation_of_dict_walks_key_and_value() {
        let s = annotation(
            &AnnotationSpec::Dict(Box::new(AnnotationSpec::Str), Box::new(AnnotationSpec::Int)),
            Some(&bk()),
        )
        .unwrap();
        match s {
            SomeValue::Dict(d) => {
                assert!(matches!(d.dictdef.s_key(), SomeValue::String(_)));
                assert!(matches!(d.dictdef.s_value(), SomeValue::Integer(_)));
            }
            other => panic!("expected SomeDict, got {other:?}"),
        }
    }

    #[test]
    fn annotation_passes_through_already_somevalue() {
        // upstream: `if isinstance(t, SomeObject): return t`.
        let existing = SomeValue::Integer(SomeInteger::new(true, false));
        let s = annotation(&AnnotationSpec::Already(Rc::new(existing.clone())), None).unwrap();
        assert_eq!(s, existing);
    }

    #[test]
    fn annotationoftype_rejects_container_spec() {
        // upstream `annotationoftype` asserts `isinstance(t, type)`.
        let err = annotationoftype(&AnnotationSpec::Tuple(vec![AnnotationSpec::Int]), None)
            .expect_err("container spec must not resolve through annotationoftype");
        assert!(err.0.contains("not a type object"));
    }

    #[test]
    fn user_class_without_bookkeeper_errors() {
        let cls = HostObject::new_class("Foo", vec![]);
        let err = annotationoftype(&AnnotationSpec::UserClass(cls), None)
            .expect_err("user class without bookkeeper must error");
        assert!(err.0.contains("not supported"));
    }

    #[test]
    fn user_class_with_bookkeeper_returns_someinstance() {
        // upstream signature.py:103-104 — `SomeInstance(
        // bookkeeper.getuniqueclassdef(t))`.
        let cls = HostObject::new_class("Foo", vec![]);
        let bk = bk();
        let s = annotation(&AnnotationSpec::UserClass(cls), Some(&bk))
            .expect("user class annotation must resolve");
        match s {
            SomeValue::Instance(inst) => {
                assert!(
                    inst.classdef.is_some(),
                    "SomeInstance must carry a classdef"
                );
                assert!(!inst.can_be_none);
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
    }

    #[test]
    fn annotationoftype_uses_registered_extregistry_type_before_classdef() {
        let cls = HostObject::new_class("pkg.signature.RegisteredType", vec![]);
        crate::translator::rtyper::extregistry::register_host_type(
            cls.clone(),
            crate::translator::rtyper::extregistry::ExtRegistryEntry::HostTypeAnnotation {
                type_obj: cls.clone(),
                instance: None,
                annotation: crate::translator::rtyper::extregistry::RegisteredAnnotation::Int,
            },
        )
        .expect("register extregistry type");
        let bk = bk();
        let s = annotationoftype(&AnnotationSpec::UserClass(cls), Some(&bk))
            .expect("registered type should resolve via extregistry");
        assert!(matches!(s, SomeValue::Integer(_)));
    }

    #[test]
    fn finish_type_handles_annotation_marker_builder() {
        let bk = bk();

        // ParamType::Annotation
        let sv = SomeValue::Integer(SomeInteger::default());
        let out = finish_type(&ParamType::Annotation(Box::new(sv.clone())), &bk, "f").unwrap();
        assert_eq!(out, Some(sv));

        // ParamType::Marker(AnyType)
        let out = finish_type(&ParamType::Marker(TypeMarker::AnyType), &bk, "f").unwrap();
        assert_eq!(out, None);

        // ParamType::Marker(SelfType) — error
        let err = finish_type(&ParamType::Marker(TypeMarker::SelfType), &bk, "f").unwrap_err();
        assert!(err.0.contains("annotation.types.self()"));

        // ParamType::Builder
        fn build_int(_: &Rc<Bookkeeper>) -> Result<SomeValue, SignatureError> {
            Ok(SomeValue::Integer(SomeInteger::default()))
        }
        let out = finish_type(&ParamType::Builder(build_int), &bk, "f").unwrap();
        assert!(matches!(out, Some(SomeValue::Integer(_))));
    }

    #[test]
    fn enforce_signature_args_rejects_mismatched_param() {
        // Declared: Integer. Actual: String. → SignatureError.
        let bk = bk();
        let paramtypes = vec![ParamType::Annotation(Box::new(SomeValue::Integer(
            SomeInteger::default(),
        )))];
        let mut actualtypes = vec![SomeValue::String(super::super::model::SomeString::default())];
        let err = enforce_signature_args("f", &bk, &paramtypes, &mut actualtypes).unwrap_err();
        assert!(err.0.contains("argument 1"));
    }

    #[test]
    fn enforce_signature_args_overwrites_actual_with_declared() {
        let bk = bk();
        // Declared: nonneg Integer. Actual: signed Integer (contained
        // in nonneg? depends; upstream overwrites with declared).
        let nonneg = SomeInteger::new(true, false);
        let signed = SomeInteger::new(false, false);
        // To avoid SomeInteger containment detail dependence, use a
        // container that unambiguously contains the actual: unspec
        // Integer contains nonneg Integer.
        let paramtypes = vec![ParamType::Annotation(Box::new(SomeValue::Integer(
            SomeInteger::default(),
        )))];
        let mut actualtypes = vec![SomeValue::Integer(nonneg.clone())];
        let _ = signed;
        enforce_signature_args("f", &bk, &paramtypes, &mut actualtypes).unwrap();
        // actualtypes[0] is overwritten with the declared annotation.
        assert_eq!(actualtypes[0], SomeValue::Integer(SomeInteger::default()));
    }

    #[test]
    fn enforce_signature_args_skips_any_marker() {
        let bk = bk();
        let paramtypes = vec![ParamType::Marker(TypeMarker::AnyType)];
        let mut actualtypes = vec![SomeValue::String(super::super::model::SomeString::default())];
        // AnyType must NOT overwrite the actual.
        enforce_signature_args("f", &bk, &paramtypes, &mut actualtypes).unwrap();
        assert!(matches!(actualtypes[0], SomeValue::String(_)));
    }

    #[test]
    fn enforce_signature_return_rejects_mismatched() {
        let bk = bk();
        let sigtype = ParamType::Annotation(Box::new(SomeValue::Integer(SomeInteger::default())));
        let inferred = SomeValue::String(super::super::model::SomeString::default());
        let err = enforce_signature_return("f", &bk, &sigtype, &inferred).unwrap_err();
        assert!(err.0.contains("return value"));
    }

    #[test]
    fn enforce_signature_return_passes_through_any() {
        let bk = bk();
        let sigtype = ParamType::Marker(TypeMarker::AnyType);
        let inferred = SomeValue::String(super::super::model::SomeString::default());
        let out = enforce_signature_return("f", &bk, &sigtype, &inferred).unwrap();
        assert_eq!(out, None);
    }

    #[test]
    fn sig_call_rewrites_inputcells_to_declared_types() {
        // upstream signature.py — Sig.__call__ rebuilds inputcells
        // from annotation(argtype, ...) when the arg contains the input.
        let bk = bk();
        let sig = Sig::from_specs(vec![AnnotationSpec::Int, AnnotationSpec::Bool]);
        let mut inputs = vec![
            SomeValue::Integer(SomeInteger::new(true, false)),
            SomeValue::Bool(super::super::model::SomeBool::new()),
        ];
        sig.call("f", &bk, &mut inputs)
            .expect("sig.call must succeed");
        // args_s is built from annotation; inputcells are overwritten.
        assert!(matches!(inputs[0], SomeValue::Integer(_)));
        assert!(matches!(inputs[1], SomeValue::Bool(_)));
    }

    #[test]
    fn sig_call_rejects_wrong_length() {
        let bk = bk();
        let sig = Sig::from_specs(vec![AnnotationSpec::Int, AnnotationSpec::Int]);
        let mut inputs = vec![SomeValue::Integer(SomeInteger::new(true, false))];
        let err = sig.call("f", &bk, &mut inputs).unwrap_err();
        assert!(err.0.contains("expected 2 args"));
    }

    #[test]
    fn sig_call_passthrough_leaves_inputcell_untouched() {
        // upstream signature.py — `argtype is None`: inputcell
        // passes through unchanged. The Rust port models this as
        // `SigArgType::PassThrough` (distinct from Spec(Already(X))).
        let bk = bk();
        let sig = Sig::new(vec![SigArgType::PassThrough]);
        let original = SomeValue::String(super::super::model::SomeString::default());
        let mut inputs = vec![original.clone()];
        sig.call("f", &bk, &mut inputs).expect("pass-through");
        assert_eq!(inputs[0], original);
    }

    #[test]
    fn sig_call_not_constant_drops_const_box() {
        // upstream signature.py — `argtype is NOT_CONSTANT`:
        // route the inputcell through `not_const`. For a constant
        // SomeInteger, the const_box should be cleared.
        let bk = bk();
        let mut s_one = SomeInteger::default();
        s_one.base.const_box = Some(super::super::super::flowspace::model::Constant::new(
            super::super::super::flowspace::model::ConstValue::Int(1),
        ));
        let sig = Sig::new(vec![SigArgType::NotConstant]);
        let mut inputs = vec![SomeValue::Integer(s_one)];
        sig.call("f", &bk, &mut inputs).expect("not-constant");
        // Post-call: inputcell is still SomeInteger but non-constant.
        match &inputs[0] {
            SomeValue::Integer(v) => assert!(v.base.const_box.is_none()),
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn sig_call_dynamic_callable_resolves_argtype() {
        // upstream signature.py — `argtype(*inputcells)` is
        // invoked when the argtype is a FunctionType/MethodType. The
        // resolved argtype then drives the normal Spec/Void/… dispatch.
        let bk = bk();
        let resolve: SigArgFn = Arc::new(|_inputcells| Ok(SigArgType::Spec(AnnotationSpec::Int)));
        let sig = Sig::new(vec![SigArgType::DynamicCallable(resolve)]);
        let mut inputs = vec![SomeValue::Integer(SomeInteger::new(true, false))];
        sig.call("f", &bk, &mut inputs).expect("dynamic callable");
        assert!(matches!(inputs[0], SomeValue::Integer(_)));
    }

    #[test]
    fn sig_call_rejects_type_mismatch() {
        // upstream: `if not s_arg.contains(s_input): raise SignatureError`.
        // If unionof(s_input, s_arg) fails structurally, the union error
        // is surfaced via SignatureError (instead of the downstream
        // `.contains()` check) — matches upstream because Python's
        // `unionof(Int, Str)` raises UnionError which propagates up.
        let bk = bk();
        let sig = Sig::from_specs(vec![AnnotationSpec::Int]);
        let mut inputs = vec![SomeValue::String(super::super::model::SomeString::default())];
        let err = sig.call("f", &bk, &mut inputs).unwrap_err();
        // Either the upstream 'argument' message or the union error
        // surfaces — both signal rejection.
        assert!(
            err.0.contains("argument 1") || err.0.contains("pair"),
            "unexpected error message: {}",
            err.0
        );
    }
}
