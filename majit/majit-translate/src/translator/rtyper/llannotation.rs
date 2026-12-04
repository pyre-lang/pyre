//! `rpython/rtyper/llannotation.py` port.
//!
//! Carries the scalar / pointer branches that `SomePtr`,
//! `SomeInteriorPtr`, `SomeLLADTMeth`, `_ptrEntry.compute_annotation()`,
//! and low-level call-site annotation need. Address-family support
//! still lands in later line-by-line ports.
//!
//! Upstream, this module hosts:
//!
//! * `annotation_to_lltype` / `lltype_to_annotation` / `ll_to_annotation`
//!   (llannotation.py).
//! * `class SomeInteriorPtr(SomePtr)` (llannotation.py).
//! * `class SomeLLADTMeth(SomeObject)` (llannotation.py).
//! * `pairtype(SomePtr, SomeInteger)` / `pairtype(SomePtr, SomeObject)`
//!   binary dispatch (llannotation.py).
//!
//! In addition, upstream's `class SomePtr` (lltype.py) hosts
//! its own `getattr` / `setattr` / `len` / `bool` / `call` methods —
//! the Rust port re-homes those methods here next to `SomeInteriorPtr`
//! so every pointer-annotation surface sits in a single file. The
//! `SomePtr` struct itself mirrors its upstream home at
//! `lltypesystem/lltype.rs` and is re-exported from `annotator/model.rs`
//! so the `SomeValue::Ptr` variant keeps using the annotator-model path.

use std::collections::HashMap;

use super::lltypesystem::lltype;
use crate::annotator::argument::ArgumentsForTranslation;
use crate::annotator::bookkeeper;
use crate::annotator::model::{
    AnnotatorError, KnownType, SomeAddress, SomeBool, SomeBuiltinMethod, SomeChar, SomeFloat,
    SomeInstance, SomeInteger, SomeLongFloat, SomeObject, SomeObjectTrait, SomePtr, SomeRustVec,
    SomeSingleFloat, SomeUnicodeCodePoint, SomeValue, SomeValueTag, s_bool, s_none, s_str0, union,
};
use crate::flowspace::model::{ConstValue, Constant};
use crate::flowspace::operation::{CanOnlyThrow, HLOperation, OpKind, Specialization, pure};
use crate::tool::pairtype::DoubleDispatchRegistry;

// llannotation.py annotation_to_lltype — annotation ⇄ lltype helpers.

/// RPython `annotation_to_ll_map` (llannotation.py).
fn annotation_to_ll_map() -> Vec<(SomeValue, lltype::LowLevelType)> {
    vec![
        (
            SomeValue::SingleFloat(SomeSingleFloat::new()),
            lltype::LowLevelType::SingleFloat,
        ),
        (s_none(), lltype::LowLevelType::Void),
        (s_bool(), lltype::LowLevelType::Bool),
        (
            SomeValue::Float(SomeFloat::new()),
            lltype::LowLevelType::Float,
        ),
        (
            SomeValue::LongFloat(SomeLongFloat::new()),
            lltype::LowLevelType::LongFloat,
        ),
        (
            SomeValue::Char(SomeChar::new(false)),
            lltype::LowLevelType::Char,
        ),
        (
            SomeValue::UnicodeCodePoint(SomeUnicodeCodePoint::new(false)),
            lltype::LowLevelType::UniChar,
        ),
        (
            SomeValue::Address(SomeAddress::new()),
            lltype::LowLevelType::Address,
        ),
    ]
}

/// RPython `annotation_to_lltype(s_val, info=None)` (llannotation.py).
pub fn annotation_to_lltype(
    s_val: &SomeValue,
    info: Option<&str>,
) -> Result<lltype::LowLevelType, AnnotatorError> {
    if let SomeValue::InteriorPtr(s_ptr) = s_val {
        let p = &s_ptr.ll_ptrtype;
        if p.offsets
            .iter()
            .any(|offset| matches!(offset, lltype::InteriorOffset::Index(0)))
        {
            let zero_count = p
                .offsets
                .iter()
                .filter(|offset| matches!(offset, lltype::InteriorOffset::Index(0)))
                .count();
            assert_eq!(zero_count, 1);
            let parent_ptr = lltype::Ptr {
                TO: match &*p.PARENTTYPE {
                    lltype::LowLevelType::Struct(t) => lltype::PtrTarget::Struct((**t).clone()),
                    lltype::LowLevelType::Array(t) => lltype::PtrTarget::Array((**t).clone()),
                    lltype::LowLevelType::FixedSizeArray(t) => {
                        lltype::PtrTarget::FixedSizeArray((**t).clone())
                    }
                    lltype::LowLevelType::Opaque(t) => lltype::PtrTarget::Opaque((**t).clone()),
                    other => panic!("SomeInteriorPtr parent must be container type, got {other:?}"),
                },
            };
            return Ok(lltype::LowLevelType::Ptr(Box::new(lltype::Ptr {
                TO: lltype::PtrTarget::Struct(
                    parent_ptr._example()._interior_ptr_type_with_index(&p.TO),
                ),
            })));
        }
        return Ok(lltype::LowLevelType::Ptr(Box::new(lltype::Ptr {
            TO: match &*p.PARENTTYPE {
                lltype::LowLevelType::Struct(t) => lltype::PtrTarget::Struct((**t).clone()),
                lltype::LowLevelType::Array(t) => lltype::PtrTarget::Array((**t).clone()),
                lltype::LowLevelType::FixedSizeArray(t) => {
                    lltype::PtrTarget::FixedSizeArray((**t).clone())
                }
                lltype::LowLevelType::Opaque(t) => lltype::PtrTarget::Opaque((**t).clone()),
                other => panic!("SomeInteriorPtr parent must be container type, got {other:?}"),
            },
        })));
    }
    if let SomeValue::Ptr(s_ptr) = s_val {
        return Ok(lltype::LowLevelType::from(s_ptr.ll_ptrtype.clone()));
    }
    if let SomeValue::Integer(s_int) = s_val {
        return lltype::build_number(None, s_int.knowntype()).map_err(AnnotatorError::new);
    }

    for (witness, ty) in annotation_to_ll_map() {
        if witness.contains(s_val) {
            return Ok(ty);
        }
    }

    let prefix = info.map(|s| format!("{s}: ")).unwrap_or_default();
    Err(AnnotatorError::new(format!(
        "{prefix}should return a low-level type,\ngot instead {s_val:?}"
    )))
}

/// RPython `lltype_to_annotation(T)` (llannotation.py).
///
/// Upstream falls back to `SomePtr(T)` / `SomeInteriorPtr(T)` for the
/// non-primitive cases — `SomePtr.__init__` asserts `isinstance(T,
/// Ptr)`, so bare `Struct`/`Array`/`Func`/`Opaque`/`ForwardReference`
/// would raise `AssertionError` at construction. The Rust port makes
/// that rejection explicit: callers must hand in `Ptr(T)` or
/// `InteriorPtr` rather than the bare container type.
pub fn lltype_to_annotation<T>(t: T) -> SomeValue
where
    T: Into<lltype::LowLevelType>,
{
    let ty = t.into();
    for (ann, mapped_ty) in annotation_to_ll_map() {
        if mapped_ty == ty {
            return ann;
        }
    }
    match ty {
        lltype::LowLevelType::Signed => {
            SomeValue::Integer(SomeInteger::new_with_knowntype(false, KnownType::Int))
        }
        lltype::LowLevelType::Unsigned => {
            SomeValue::Integer(SomeInteger::new_with_knowntype(false, KnownType::Ruint))
        }
        lltype::LowLevelType::SignedLongLong => {
            SomeValue::Integer(SomeInteger::new_with_knowntype(false, KnownType::LongLong))
        }
        lltype::LowLevelType::SignedLongLongLong => SomeValue::Integer(
            SomeInteger::new_with_knowntype(false, KnownType::LongLongLong),
        ),
        lltype::LowLevelType::UnsignedLongLong => {
            SomeValue::Integer(SomeInteger::new_with_knowntype(false, KnownType::ULongLong))
        }
        lltype::LowLevelType::UnsignedLongLongLong => SomeValue::Integer(
            SomeInteger::new_with_knowntype(false, KnownType::ULongLongLong),
        ),
        lltype::LowLevelType::Number(n) => SomeValue::Integer(SomeInteger::new_with_knowntype(
            false,
            KnownType::RInt(n._type),
        )),
        lltype::LowLevelType::InteriorPtr(t) => SomeValue::InteriorPtr(SomeInteriorPtr::new(*t)),
        lltype::LowLevelType::Ptr(t) => SomeValue::Ptr(SomePtr::new(*t)),
        other => {
            debug_assert!(other.is_container_type());
            panic!(
                "lltype_to_annotation: container type {:?} must be wrapped in Ptr(T) or \
                 InteriorPtr — upstream SomePtr.__init__ asserts isinstance(T, Ptr)",
                other
            )
        }
    }
}

/// `lltype.py` `ann_malloc`: `SomePtr(Ptr(s_T.const))`. `s_T.const` is
/// the allocated container (`Array` / `Struct`); wrap it in `Ptr`. A
/// `Ptr` already is that result lltype. Flavor `'raw'` is included —
/// `history.py` `getkind` of a raw `Ptr` is `'int'` later, at the
/// codewriter, not here.
#[allow(non_snake_case)]
pub fn ann_malloc_result_annotation(TYPE: lltype::LowLevelType) -> SomeValue {
    match TYPE {
        lltype::LowLevelType::Ptr(ptr_ty) => SomeValue::Ptr(SomePtr::new(*ptr_ty)),
        other => {
            let ptr = lltype::Ptr::from_container_type(other)
                .unwrap_or_else(|e| panic!("ann_malloc: {e}"));
            SomeValue::Ptr(SomePtr::new(ptr))
        }
    }
}

/// RPython `ll_to_annotation(v)` (llannotation.py).
pub fn ll_to_annotation(v: lltype::LowLevelValue) -> SomeValue {
    if let lltype::LowLevelValue::InteriorPtr(ptr) = v {
        return SomeValue::InteriorPtr(SomeInteriorPtr::new(ptr._TYPE()));
    }
    lltype_to_annotation(lltype::typeOf_value(&v))
}

// lltype.py — SomePtr pointer-specific methods.

impl SomePtr {
    /// RPython `SomePtr.bool(self)` (lltype.py).
    pub fn bool(&self) -> SomeValue {
        let mut result = SomeBool::new();
        if self.is_constant()
            && let Some(c) = &self.base.const_box
            && let Some(truthy) = c.value.truthy()
        {
            result.base.const_box = Some(Constant::new(ConstValue::Bool(truthy)));
        }
        SomeValue::Bool(result)
    }

    /// RPython `SomePtr.len(self)` (lltype.py). Propagates the
    /// `TypeError` upstream raises from `_fixedlength` on non-array
    /// pointers as an `AnnotatorError`.
    pub fn len(&self) -> Result<SomeValue, AnnotatorError> {
        let length = self
            .ll_ptrtype
            ._example()
            ._fixedlength()
            .map_err(AnnotatorError::new)?;
        if let Some(length) = length {
            bookkeeper::immutablevalue(&ConstValue::Int(length))
        } else {
            Ok(SomeValue::Integer(SomeInteger::new(true, false)))
        }
    }

    /// RPython `SomePtr.getattr(self, s_attr)` (lltype.py).
    pub fn getattr(&self, s_attr: &SomeValue) -> Result<SomeValue, AnnotatorError> {
        if !s_attr.is_constant() {
            return Err(AnnotatorError::new(format!(
                "getattr on ptr {:?} with non-constant field-name",
                self.ll_ptrtype
            )));
        }
        // lltype.py `SomePtr.getattr` — upstream guards on
        // `s_attr.is_constant()` only and forwards `s_attr.const`
        // straight into `_lookup_adtmeth` / `getattr(example, ...)`
        // with no `isinstance(..., str)` gate. Use [`ConstValue::as_text`]
        // for the same `ByteStr`-or-`UniStr` acceptance as the
        // sibling `setattr` / `bool` / `len` arms below at lines 273 /
        // 340 / 388 — keeps the four ll field-name paths consistent.
        let Some(attr) = s_attr.const_().and_then(ConstValue::as_text) else {
            panic!(
                "SomePtr.getattr expects a constant string field-name, got {:?}",
                s_attr.const_()
            );
        };
        let example = self.ll_ptrtype._example();
        match example._lookup_adtmeth(attr) {
            Err(lltype::AttributeError) => {
                // `direct_ptradd` stamps `CArrayPtr(item)` so
                // `rewrite_op_direct_ptradd` can read `sizeof(TO.OF)`.
                // Field getattr of a named struct item reads `Array.OF`
                // (`_example()` of a length-0 array cannot `getitem(0)`).
                if let Some((_, field_t)) = carray_item_struct_field(&self.ll_ptrtype, attr) {
                    return Ok(carray_item_field_annotation(field_t));
                }
                match example.getattr(attr) {
                    Ok(v) => Ok(ll_to_annotation(v)),
                    // A raw-pointer `p.is_null()` whose receiver keeps its
                    // `SomePtr` tag (e.g. the `*mut u8` opaque GCREF from
                    // `try_gc_alloc_stable_raw`, `TO: Opaque(GCREF)`) reaches
                    // this `SomePtr.getattr` rather than the `SomeObject` /
                    // `SomeInstance` `is_null` arms.  `front::mir` already
                    // routed it as `CallTarget::Method { name: "is_null",
                    // receiver_root: "mut_ptr"/"const_ptr" }`, which
                    // `jtransform` lowers to `ptr_iszero` regardless of the
                    // receiver repr; answer the getattr with the same
                    // `ptr_method_is_null` bound method so the result types as
                    // `SomeBool`.  Last-resort after both `_lookup_adtmeth` and
                    // the struct-field `getattr`, so a real `is_null` adt
                    // member or field is never shadowed.
                    Err(_) if attr == "is_null" => {
                        Ok(SomeValue::BuiltinMethod(SomeBuiltinMethod::new(
                            "ptr_method_is_null",
                            SomeValue::Ptr(self.clone()),
                            "is_null",
                        )))
                    }
                    // `Option<RawStruct>::as_ref` / `<*mut T>::as_ref`: the
                    // receiver is already the nullable pointer word
                    // (`raw_struct_ptr_annotation`). Identity, same as
                    // `front::mir` `is_raw_ptr_as_ref`.
                    Err(_) if attr == "as_ref" || attr == "as_mut" => {
                        Ok(SomeValue::BuiltinMethod(SomeBuiltinMethod::new(
                            "ptr_method_as_ref",
                            SomeValue::Ptr(self.clone()),
                            attr,
                        )))
                    }
                    Err(e) => {
                        // `heaptracker.py` `all_fielddescrs` flattens an
                        // inlined `lltype.Struct` into a dotted leaf
                        // (`key.hash`, `key.__pos_0`) on the outer pointer.
                        // `_ptr.getattr` looks up one name (`lltype.py`).
                        if let Some(s) = named_ptr_field_annotation(&self.ll_ptrtype, attr) {
                            return Ok(s);
                        }
                        if let Some(parent) = self.ll_ptrtype.first_struct_ptr() {
                            return SomePtr::new(parent).getattr(s_attr);
                        }
                        Err(AnnotatorError::new(e))
                    }
                }
            }
            Ok(lltype::LowLevelAdtMember::Method { ll_ptrtype, func }) => {
                Ok(SomeValue::LLADTMeth(SomeLLADTMeth::new(ll_ptrtype, func)))
            }
            Ok(lltype::LowLevelAdtMember::Value(v)) => bookkeeper::immutablevalue(&v),
        }
    }

    /// RPython `SomePtr.call(self, args)` (lltype.py).
    pub fn call(&self, args: &ArgumentsForTranslation) -> Result<SomeValue, AnnotatorError> {
        let (args_s_opt, kwds_s) = args
            .unpack()
            .map_err(|err| AnnotatorError::new(err.getmsg()))?;
        if !kwds_s.is_empty() {
            return Err(AnnotatorError::new(
                "keyword arguments to call to a low-level fn ptr",
            ));
        }
        let info = "argument to ll function pointer call";
        // `lltype.py SomePtr.call`: `[annotation_to_lltype(
        // s_arg, info)._defl() for s_arg in args_s]` — touches every
        // slot once via the list comprehension; `annotation_to_lltype`
        // raises `AttributeError` on `None.knowntype` at the first slot
        // that is unbound.  Mirror via per-touch [`arg_at`] so an
        // unannotated slot panics with the call boundary name + slot
        // index at the same iteration upstream would raise.
        let llargs = (0..args_s_opt.len())
            .map(|i| {
                let s_arg = crate::annotator::builtin::arg_at(&args_s_opt, i, "SomePtr.call");
                annotation_to_lltype(s_arg, Some(info)).map(|t| t._defl())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let v = self.ll_ptrtype._example().call(&llargs);
        Ok(ll_to_annotation(v))
    }

    /// RPython `SomePtr.setattr(self, s_attr, s_value)` (lltype.py).
    pub fn setattr(
        &self,
        s_attr: &SomeValue,
        s_value: &SomeValue,
    ) -> Result<SomeValue, AnnotatorError> {
        if !s_attr.is_constant() {
            return Err(AnnotatorError::new(format!(
                "setattr on ptr {:?} with non-constant field-name",
                self.ll_ptrtype
            )));
        }
        let Some(attr) = s_attr.const_().and_then(ConstValue::as_text) else {
            panic!(
                "SomePtr.setattr expects a constant string field-name, got {:?}",
                s_attr.const_()
            );
        };
        if let Some((struct_t, field_t)) = carray_item_struct_field(&self.ll_ptrtype, attr) {
            if field_t != lltype::LowLevelType::Void
                && !carray_item_struct_field_accepts(&field_t, s_value)
            {
                let v_lltype = annotation_to_lltype(s_value, None).ok();
                return Err(AnnotatorError::new(format!(
                    "{} instance field {:?}:\nexpects {:?}\n    got {:?}",
                    struct_t._name,
                    attr,
                    field_t,
                    v_lltype.unwrap_or(lltype::LowLevelType::Void)
                )));
            }
            return Ok(SomeValue::Impossible);
        }
        // Layout type-check first: a dotted inlined leaf (`key.hash`)
        // is not a `_ptr.getattr` name (`lltype.py` `SomePtr.setattr`
        // is "just doing checking"). Walking `first_struct_ptr` would
        // otherwise report the nested struct as missing that dotted name.
        if let Some(field_t) = named_ptr_field_type(&self.ll_ptrtype, attr) {
            if field_t != lltype::LowLevelType::Void {
                let v_lltype = lltype_for_ptr_field_store(s_value, Some(&field_t))?;
                setattr_ptr_field_lltype_fits(attr, &v_lltype, &field_t)?;
            }
            return Ok(SomeValue::Impossible);
        }
        let mut example = self.ll_ptrtype._example();
        match example.getattr(attr) {
            Ok(v) => {
                if v != lltype::LowLevelValue::Void {
                    let v_lltype = annotation_to_lltype(s_value, None)?;
                    example
                        .setattr(attr, v_lltype._defl())
                        .map_err(AnnotatorError::new)?;
                }
                Ok(SomeValue::Impossible)
            }
            Err(_) => {
                if let Some(parent) = self.ll_ptrtype.first_struct_ptr() {
                    return SomePtr::new(parent).setattr(s_attr, s_value);
                }
                Err(AnnotatorError::new(self.ll_ptrtype._nofield(attr)))
            }
        }
    }
}

/// High-level spelling applied by `SomeInteriorPtr.load_through_ptr`
/// and `interior_leaf_store_value_fits`, not by `SomePtr.getattr`.
/// `project_struct_field_type` of `rstr.STRPTR` is nullable SomeString;
/// a registered class-root `Ptr(GcStruct)` is the nullable instance.
/// `llannotation.py` `lltype_to_annotation` of `Ptr` is SomePtr; the
/// class-root arm is the same adaptation as
/// [`gc_class_root_ptr_as_instance`].
///
/// `SomePtr.getattr` (`lltype.py`) of a `STRPTR` field stays
/// `SomePtr(Ptr(STR))`. The mix-level load is `hlstr`
/// (`annlowlevel.py` `HLStrEntry`); the mix-level store is `llstr`
/// (`LLStrEntry`). An `OBJECTPTR` field stays SomePtr; mix-level code
/// converts with `cast_base_ptr_to_instance`
/// (`CastBasePtrToInstanceEntry`).
fn highlevel_of_ptr_field_annotation(s: SomeValue) -> SomeValue {
    if let Some(s_str) = strptr_as_somestring(&s) {
        return s_str;
    }
    if let Some(inst) = gc_class_root_ptr_as_instance(&s) {
        return inst;
    }
    s
}

/// `heaptracker.py` `all_fielddescrs` / `lltype.Struct._note_inlined_into`:
/// a by-value nested struct is flattened to a dotted leaf on the outer
/// owner (`key.hash`, `key.__pos_0`). `_ptr.getattr` looks up one name.
/// A `repr(transparent)` wrapper interned as its payload word
/// (`celldict.py` `StrKey(*mut Utf8Str)`, `dictmultiobject.py`
/// `BytesKey(*mut BytesBlock)`) still writes `key.__pos_0`; the outer
/// field is already that word.
fn struct_field_type_at_path(st: &lltype::Struct, attr: &str) -> Option<lltype::LowLevelType> {
    if let Some(t) = st.getattr_field_type(attr) {
        return Some(t);
    }
    let (head, rest) = attr.split_once('.')?;
    match st.getattr_field_type(head)? {
        lltype::LowLevelType::Struct(inner) => struct_field_type_at_path(&inner, rest),
        lltype::LowLevelType::Ptr(p) => {
            let walked = match &p.TO {
                lltype::PtrTarget::Struct(inner) => struct_field_type_at_path(inner, rest),
                _ => None,
            };
            walked.or_else(|| transparent_pos0_payload(rest, lltype::LowLevelType::Ptr(p)))
        }
        other if is_pointer_word_lltype(&other) => transparent_pos0_payload(rest, other),
        _ => None,
    }
}

fn transparent_pos0_payload(
    rest: &str,
    payload: lltype::LowLevelType,
) -> Option<lltype::LowLevelType> {
    (rest == "__pos_0").then_some(payload)
}

fn named_ptr_field_type(ptr: &lltype::Ptr, attr: &str) -> Option<lltype::LowLevelType> {
    match &ptr.TO {
        lltype::PtrTarget::Struct(st) => struct_field_type_at_path(st, attr),
        _ => carray_item_struct(ptr).and_then(|st| struct_field_type_at_path(st, attr)),
    }
}

fn interior_ptr_field_type(ip: &lltype::InteriorPtr, attr: &str) -> Option<lltype::LowLevelType> {
    match ip.TO.as_ref() {
        lltype::LowLevelType::Struct(st) => struct_field_type_at_path(st, attr),
        lltype::LowLevelType::Ptr(p) => named_ptr_field_type(p, attr),
        _ => match ip.PARENTTYPE.as_ref() {
            lltype::LowLevelType::Struct(st) => struct_field_type_at_path(st, attr),
            lltype::LowLevelType::Ptr(p) => named_ptr_field_type(p, attr),
            _ => None,
        },
    }
}

/// `llannotation.py` `SomePtr.setattr` assigns `v_lltype._defl()` onto
/// the example; `lltype.py` `_struct._setattr` raises when
/// `typeOf(val) != T`. Exact `LowLevelType` equality, no widening.
fn setattr_ptr_field_lltype_fits(
    attr: &str,
    v_lltype: &lltype::LowLevelType,
    field_t: &lltype::LowLevelType,
) -> Result<(), AnnotatorError> {
    if v_lltype != field_t {
        return Err(AnnotatorError::new(format!(
            "setattr {attr}: {v_lltype:?} does not fit field type {field_t:?}"
        )));
    }
    Ok(())
}

fn named_ptr_field_annotation(ptr: &lltype::Ptr, attr: &str) -> Option<SomeValue> {
    let field_t = named_ptr_field_type(ptr, attr)?;
    if field_t.is_container_type() {
        return None;
    }
    Some(lltype_to_annotation(field_t))
}

fn interior_ptr_field_annotation(ip: &lltype::InteriorPtr, attr: &str) -> Option<SomeValue> {
    let field_t = interior_ptr_field_type(ip, attr)?;
    if field_t.is_container_type() {
        return None;
    }
    Some(lltype_to_annotation(field_t))
}

/// `annotation_to_lltype` has no SomeInstance / SomeString case
/// (`llannotation.py`). A store of SomeInstance into a pointer-word
/// field, or into a one-field inlined wrapper whose payload is that
/// word (`identitydict.py` `IdentityKey`), is that layout
/// (`InstanceRepr.lowleveltype` is `Ptr(GcStruct)`; the same
/// `carray_item_struct_field_accepts` / `SomePtr.call` adaptation).
/// A store of SomeString into `rstr.STRPTR` is that pointer
/// (`rstr.py` `STRPTR`).
fn lltype_for_ptr_field_store(
    s_value: &SomeValue,
    field_t: Option<&lltype::LowLevelType>,
) -> Result<lltype::LowLevelType, AnnotatorError> {
    match annotation_to_lltype(s_value, None) {
        Ok(ty) => Ok(ty),
        Err(e) => {
            if matches!(s_value, SomeValue::Instance(_))
                && let Some(field_t) = field_t
                && instance_fits_ptr_field(field_t)
            {
                Ok(field_t.clone())
            } else if matches!(s_value, SomeValue::String(_))
                && let Some(field_t) = field_t
                && lltype_is_strptr(field_t)
            {
                Ok(field_t.clone())
            } else {
                Err(e)
            }
        }
    }
}

/// Interior-load spelling of a field whose lltype is `rstr.STRPTR`
/// (`Ptr(GcStruct('rpy_string'))`): nullable SomeString, what
/// [`highlevel_of_ptr_field_annotation`] returns for
/// `SomeInteriorPtr.load_through_ptr`. `project_struct_field_type` of
/// `*mut Utf8Str` / `*mut BytesBlock` is that annotation; wrap
/// (`BytesDictStrategy.wrap` / `newbytes`) takes the STR, not a W_Root.
/// `SomePtr.getattr` (`lltype.py`) of the same field stays
/// `SomePtr(Ptr(STR))`; the mix-level load is `hlstr`
/// (`annlowlevel.py` `HLStrEntry`).
fn strptr_as_somestring(s: &SomeValue) -> Option<SomeValue> {
    let SomeValue::Ptr(p) = s else {
        return None;
    };
    let ty = lltype::LowLevelType::from(p.ll_ptrtype.clone());
    if !lltype_is_strptr(&ty) {
        return None;
    }
    s_str0().noneify().ok()
}

fn lltype_is_strptr(ty: &lltype::LowLevelType) -> bool {
    if ty == &*crate::translator::rtyper::lltypesystem::rstr::STRPTR {
        return true;
    }
    let lltype::LowLevelType::Ptr(p) = ty else {
        return false;
    };
    match &p.TO {
        lltype::PtrTarget::Struct(st) => st._name == "rpy_string",
        lltype::PtrTarget::ForwardReference(fwd) => fwd.resolved().is_some_and(|resolved| {
            matches!(resolved, lltype::LowLevelType::Struct(st) if st._name == "rpy_string")
        }),
        _ => false,
    }
}

/// A field read off a raw struct whose value points at a GC struct that is
/// a class root (`Terminator.w_cls: *mut PyObject` in the raw `MapNode`)
/// reads as that class's nullable instance. It is the annotation
/// `project_struct_field_type` gives the same field type on a GC owner, so
/// the value meets the owner-side reads of that class at a merge.
fn gc_class_root_ptr_as_instance(s: &SomeValue) -> Option<SomeValue> {
    let SomeValue::Ptr(p) = s else {
        return None;
    };
    if let lltype::PtrTarget::Struct(st) = &p.ll_ptrtype.TO {
        let leaf = st._name.rsplit("::").next().unwrap_or(&st._name);
        // `ObjectKey` is a Rust-repr aggregate (`rclass.py` `getinstancerepr`).
        // Raw gckind intern is SomePtr (`raw_struct_ptr_annotation`); leftover
        // FieldRead dest Ref writes SomeInstance. Surface the classed Instance
        // so getattr / setattr / mergeinputargs share one kind.
        if leaf == "ObjectKey" {
            let bk = bookkeeper::getbookkeeper()?;
            let classdef = bk.getuniqueclassdef_for_struct_root(&st._name).ok()?;
            return Some(SomeValue::Instance(SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            )));
        }
    }
    let classdef = gc_class_root_classdef(&p.ll_ptrtype)?;
    Some(SomeValue::Instance(SomeInstance::new(
        Some(classdef),
        true,
        std::collections::BTreeMap::new(),
    )))
}

/// Classdef whose `InstanceRepr.lowleveltype` is `ptrtype`: the pointee is
/// a GC struct registered as a class root.
fn gc_class_root_classdef(
    ptrtype: &lltype::Ptr,
) -> Option<std::rc::Rc<std::cell::RefCell<crate::annotator::classdesc::ClassDef>>> {
    let lltype::PtrTarget::Struct(st) = &ptrtype.TO else {
        return None;
    };
    if st._gckind != lltype::GcKind::Gc {
        return None;
    }
    let bk = bookkeeper::getbookkeeper()?;
    let registered = bk
        .struct_fields
        .borrow()
        .as_ref()
        .is_some_and(|reg| reg.fields.contains_key(st._name.as_str()));
    if !registered {
        return None;
    }
    bk.getuniqueclassdef_for_struct_root(&st._name).ok()
}

/// `SomePtr.setattr` stores a value only when its lowleveltype is the
/// field type. A `SomeInstance` lowers to its classdef's
/// `InstanceRepr.lowleveltype`, so it fits the GC class-root pointer field
/// whose root is that classdef. `SomePtr.getattr` (`lltype.py`) of that
/// field stays `SomePtr`; the mix-level recast is
/// `cast_base_ptr_to_instance` (`annlowlevel.py`
/// `CastBasePtrToInstanceEntry`).
///
/// A `GCREF` field takes only a `SomePtr(GCREF)`: an instance is erased
/// first by an explicit `cast_instance_to_gcref` (`annlowlevel.py`), as
/// its `getattr` reads back `SomePtr(GCREF)`, not the instance. Raw,
/// function-pointer and other class-root fields reject an instance too.
fn instance_is_class_root_field_type(field_t: &lltype::LowLevelType, s_value: &SomeValue) -> bool {
    let (lltype::LowLevelType::Ptr(ptrtype), SomeValue::Instance(inst)) = (field_t, s_value) else {
        return false;
    };
    let Some(classdef) = &inst.classdef else {
        return false;
    };
    gc_class_root_classdef(ptrtype)
        .is_some_and(|field_classdef| std::rc::Rc::ptr_eq(classdef, &field_classdef))
}

/// Item struct of `CArrayPtr(Struct)`.
/// `direct_ptradd` stamps the array wrapper so `rewrite_op_direct_ptradd`
/// can scale `TO.OF`; field getattr/setattr reads that item layout.
/// `FixedSizeArray` fields are `itemN` (`FixedSizeArray.__init__`),
/// not this `Array.OF` walk.
fn carray_item_struct(ptr: &lltype::Ptr) -> Option<&lltype::Struct> {
    let lltype::PtrTarget::Array(arr) = &ptr.TO else {
        return None;
    };
    match &arr.OF {
        lltype::LowLevelType::Struct(st) => Some(st.as_ref()),
        _ => None,
    }
}

/// Address-typed item fields are GC pointer words whose overlay missed
/// `GCREF`. Annotate them as classdef-less instances so they union with
/// `SomeInstance(PyObject)`.
fn carray_item_field_annotation(field_t: lltype::LowLevelType) -> SomeValue {
    if matches!(field_t, lltype::LowLevelType::Address) {
        return SomeValue::Instance(crate::annotator::model::SomeInstance::new(
            None,
            true,
            std::collections::BTreeMap::new(),
        ));
    }
    lltype_to_annotation(field_t)
}

fn is_pointer_word_lltype(ty: &lltype::LowLevelType) -> bool {
    matches!(
        ty,
        lltype::LowLevelType::Ptr(_) | lltype::LowLevelType::Address
    )
}

fn carray_item_struct_field<'a>(
    ptr: &'a lltype::Ptr,
    attr: &str,
) -> Option<(&'a lltype::Struct, lltype::LowLevelType)> {
    let st = carray_item_struct(ptr)?;
    let field_t = struct_field_type_at_path(st, attr)?;
    Some((st, field_t))
}

/// `InstanceRepr.lowleveltype` is `Ptr(GcStruct)`. A store of
/// `SomeInstance` into an item-struct pointer or Address field is that word.
/// A one-field inlined wrapper around a pointer word is the same store
/// (`identitydict.py` `IdentityKey`). SomeString into `rstr.STRPTR` is
/// that pointer.
fn carray_item_struct_field_accepts(field_t: &lltype::LowLevelType, s_value: &SomeValue) -> bool {
    match annotation_to_lltype(s_value, None) {
        Ok(v_lltype) if v_lltype == *field_t => true,
        Ok(v_lltype) if integer_number_lltype(&v_lltype) && integer_number_lltype(field_t) => true,
        Ok(v_lltype) if is_pointer_word_lltype(&v_lltype) && is_pointer_word_lltype(field_t) => {
            true
        }
        Err(_) if matches!(s_value, SomeValue::Instance(_)) && instance_fits_ptr_field(field_t) => {
            true
        }
        Err(_) if matches!(s_value, SomeValue::String(_)) && lltype_is_strptr(field_t) => true,
        _ => false,
    }
}

/// A GC instance pointer word, or a `repr(transparent)` inlined struct
/// whose only field is that word (`identitydict.py` `IdentityKey`).
fn instance_fits_ptr_field(ty: &lltype::LowLevelType) -> bool {
    if is_pointer_word_lltype(ty) {
        return true;
    }
    let lltype::LowLevelType::Struct(st) = ty else {
        return false;
    };
    if st._names.len() != 1 {
        return false;
    }
    st.getattr_field_type(&st._names[0])
        .is_some_and(|inner| is_pointer_word_lltype(&inner))
}

/// Named scalar fields of `rust_vec_lltype`'s `Struct(raw) "RustVec"`
/// header (`ptr`, `len`, `cap`). Only `len` is a field getattr/setattr:
/// it is the word `Vec::set_len` writes and the word `len()` reads.
/// `ptr` is a container (`Ptr(Array(ITEM, hints={nolength}))`); `cap`
/// is `Signed` but the front never lowers a store of it.
fn rust_vec_header_field_type(attr: &str) -> Option<lltype::LowLevelType> {
    match attr {
        "len" => Some(lltype::LowLevelType::Signed),
        _ => None,
    }
}

/// Integer `Number` primitives (`lltype.py`). `Vec::set_len` takes
/// `usize` (`Unsigned` / `r_uint`) while the header `len` word is
/// `Signed` (`rlist.py` `l.length`). `RustVecRepr.rtype_setattr`
/// already `ConvertedTo` `Signed`; the annotator accepts the same
/// family so the store is not rejected before that conversion.
fn integer_number_lltype(ty: &lltype::LowLevelType) -> bool {
    matches!(
        ty,
        lltype::LowLevelType::Signed
            | lltype::LowLevelType::Unsigned
            | lltype::LowLevelType::SignedLongLong
            | lltype::LowLevelType::SignedLongLongLong
            | lltype::LowLevelType::UnsignedLongLong
            | lltype::LowLevelType::UnsignedLongLongLong
            | lltype::LowLevelType::Number(_)
    )
}

impl SomeRustVec {
    /// `SomePtr.getattr` (lltype.py) for a pointer to the raw
    /// `{ptr, len, cap}` header. Methods (`append`, …) resolve through
    /// `find_method` first, the way `SomeObject.getattr` (unaryop.py)
    /// does, then the `len` field is `lltype_to_annotation(Signed)`.
    pub fn getattr(&self, s_attr: &SomeValue) -> Result<SomeValue, AnnotatorError> {
        if !s_attr.is_constant() {
            return Err(AnnotatorError::new(
                "getattr on RustVec with non-constant field-name",
            ));
        }
        let Some(attr) = s_attr.const_().and_then(ConstValue::as_text) else {
            panic!(
                "SomeRustVec.getattr expects a constant string field-name, got {:?}",
                s_attr.const_()
            );
        };
        if let Some(s_method) = SomeValue::RustVec(self.clone()).find_method(attr) {
            return Ok(s_method);
        }
        // `emit_gc_mut_ref_field_read` getattr of `value` on a
        // `&mut Vec<T>` interned as the payload `SomeRustVec`
        // (`Bookkeeper::project_rust_vec`). The cell is already the
        // payload; identity is that intern (`unaryop.py`
        // `SomeObject.getattr` of a payload interned as itself).
        if attr == "value" {
            return Ok(SomeValue::RustVec(self.clone()));
        }
        let Some(field_t) = rust_vec_header_field_type(attr) else {
            return Err(AnnotatorError::new(format!(
                "struct RustVec has no field {attr:?}"
            )));
        };
        Ok(lltype_to_annotation(field_t))
    }

    /// `SomePtr.setattr` (lltype.py): constant name, the field exists
    /// on the pointed-to header, and `s_value` fits its lowleveltype.
    /// Only `len` is settable (`Vec::set_len` → `FieldWrite` of `len`).
    pub fn setattr(
        &self,
        s_attr: &SomeValue,
        s_value: &SomeValue,
    ) -> Result<SomeValue, AnnotatorError> {
        if !s_attr.is_constant() {
            return Err(AnnotatorError::new(
                "setattr on RustVec with non-constant field-name",
            ));
        }
        let Some(attr) = s_attr.const_().and_then(ConstValue::as_text) else {
            panic!(
                "SomeRustVec.setattr expects a constant string field-name, got {:?}",
                s_attr.const_()
            );
        };
        let Some(field_t) = rust_vec_header_field_type(attr) else {
            return Err(AnnotatorError::new(format!(
                "struct RustVec has no field {attr:?}"
            )));
        };
        let v_lltype = annotation_to_lltype(s_value, None)?;
        if v_lltype != field_t
            && !(integer_number_lltype(&v_lltype) && integer_number_lltype(&field_t))
        {
            return Err(AnnotatorError::new(format!(
                "RustVec instance field {attr:?}:\nexpects {field_t:?}\n    got {v_lltype:?}"
            )));
        }
        Ok(SomeValue::Impossible)
    }
}

// llannotation.py — class SomeInteriorPtr(SomePtr)

/// RPython `class SomeInteriorPtr(SomePtr)` (llannotation.py).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomeInteriorPtr {
    pub base: SomeObject,
    pub ll_ptrtype: lltype::InteriorPtr,
}

impl SomeInteriorPtr {
    pub fn new(ll_ptrtype: lltype::InteriorPtr) -> Self {
        SomeInteriorPtr {
            base: SomeObject::new(KnownType::LlPtr, true),
            ll_ptrtype,
        }
    }

    pub fn bool(&self) -> SomeValue {
        let mut result = SomeBool::new();
        if self.is_constant()
            && let Some(c) = &self.base.const_box
            && let Some(truthy) = c.value.truthy()
        {
            result.base.const_box = Some(Constant::new(ConstValue::Bool(truthy)));
        }
        SomeValue::Bool(result)
    }

    pub fn len(&self) -> Result<SomeValue, AnnotatorError> {
        let length = self
            .ll_ptrtype
            ._example()
            ._fixedlength()
            .map_err(AnnotatorError::new)?;
        if let Some(length) = length {
            bookkeeper::immutablevalue(&ConstValue::Int(length))
        } else {
            Ok(SomeValue::Integer(SomeInteger::new(true, false)))
        }
    }

    pub fn getattr(&self, s_attr: &SomeValue) -> Result<SomeValue, AnnotatorError> {
        if !s_attr.is_constant() {
            return Err(AnnotatorError::new(format!(
                "getattr on ptr {:?} with non-constant field-name",
                self.ll_ptrtype
            )));
        }
        let Some(attr) = s_attr.const_().and_then(ConstValue::as_text) else {
            panic!(
                "SomeInteriorPtr.getattr expects a constant string field-name, got {:?}",
                s_attr.const_()
            );
        };
        let example = self.ll_ptrtype._example();
        match example._lookup_adtmeth(attr) {
            Err(lltype::AttributeError) => match example.getattr(attr) {
                Ok(v) => Ok(ll_to_annotation(v)),
                Err(e) => {
                    if let Some(s) = interior_ptr_field_annotation(&self.ll_ptrtype, attr) {
                        return Ok(s);
                    }
                    Err(AnnotatorError::new(e))
                }
            },
            Ok(lltype::LowLevelAdtMember::Method { ll_ptrtype, func }) => {
                Ok(SomeValue::LLADTMeth(SomeLLADTMeth::new(ll_ptrtype, func)))
            }
            Ok(lltype::LowLevelAdtMember::Value(v)) => bookkeeper::immutablevalue(&v),
        }
    }

    pub fn call(&self, args: &ArgumentsForTranslation) -> Result<SomeValue, AnnotatorError> {
        let (args_s_opt, kwds_s) = args
            .unpack()
            .map_err(|err| AnnotatorError::new(err.getmsg()))?;
        if !kwds_s.is_empty() {
            return Err(AnnotatorError::new(
                "keyword arguments to call to a low-level fn ptr",
            ));
        }
        let info = "argument to ll function pointer call";
        // `lltype.py SomePtr.call`: list comprehension touches
        // every slot once via `annotation_to_lltype(s_arg, info)._defl()`;
        // `annotation_to_lltype` raises `AttributeError` on
        // `None.knowntype` at the first slot that is unbound.  Per-touch
        // [`arg_at`] mirror so an unannotated slot panics with the call
        // boundary name + slot index at the same iteration upstream
        // would raise (`unaryop.py simple_call_SomeBuiltin` bind-
        // then-body sequence).
        let llargs = (0..args_s_opt.len())
            .map(|i| {
                let s_arg = crate::annotator::builtin::arg_at(&args_s_opt, i, "SomeLLPtr.call");
                annotation_to_lltype(s_arg, Some(info)).map(|t| t._defl())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let v = self.ll_ptrtype._example().call(&llargs);
        Ok(ll_to_annotation(v))
    }

    pub fn setattr(
        &self,
        s_attr: &SomeValue,
        s_value: &SomeValue,
    ) -> Result<SomeValue, AnnotatorError> {
        if !s_attr.is_constant() {
            return Err(AnnotatorError::new(format!(
                "setattr on ptr {:?} with non-constant field-name",
                self.ll_ptrtype
            )));
        }
        let Some(attr) = s_attr.const_().and_then(ConstValue::as_text) else {
            panic!(
                "SomeInteriorPtr.setattr expects a constant string field-name, got {:?}",
                s_attr.const_()
            );
        };
        if let Some(field_t) = interior_ptr_field_type(&self.ll_ptrtype, attr) {
            if field_t != lltype::LowLevelType::Void {
                // `llannotation.py` `SomePtr.setattr` checks
                // `annotation_to_lltype(s_value)`. A `SomeInstance` projected
                // for a GC class-root field stands for that field's pointer
                // type; any other instance goes through the plain check.
                let v_lltype = match s_value {
                    SomeValue::Instance(_)
                        if instance_is_class_root_field_type(&field_t, s_value) =>
                    {
                        field_t.clone()
                    }
                    SomeValue::Instance(_) => annotation_to_lltype(s_value, None)?,
                    _ => lltype_for_ptr_field_store(s_value, Some(&field_t))?,
                };
                setattr_ptr_field_lltype_fits(attr, &v_lltype, &field_t)?;
            }
            return Ok(SomeValue::Impossible);
        }
        let mut example = self.ll_ptrtype._example();
        if example.getattr(attr).map_err(AnnotatorError::new)? != lltype::LowLevelValue::Void {
            // A GC class-root pointer field stores the
            // `InstanceRepr.lowleveltype` of that class. `SomePtr.getattr`
            // (`lltype.py`) of the field stays `SomePtr`; the stored word
            // is that pointer.
            if matches!(s_value, SomeValue::Instance(_)) {
                let field_t = interior_ptr_struct_field_type(&self.ll_ptrtype.TO, attr)?;
                if instance_is_class_root_field_type(&field_t, s_value) {
                    return Ok(SomeValue::Impossible);
                }
            }
            let v_lltype = annotation_to_lltype(s_value, None)?;
            example
                .setattr(attr, v_lltype._defl())
                .map_err(AnnotatorError::new)?;
        }
        Ok(SomeValue::Impossible)
    }

    /// Address-of a field of this interior pointer.
    ///
    /// `_interior_ptr._expose` wraps a nested container and returns a
    /// GCREF/primitive field as a value. Rust takes the address of that
    /// field: offsets carry `Field(name)` and `TO` is the field type.
    pub fn interior_ptr_expose(&self, s_attr: &SomeValue) -> Result<SomeValue, AnnotatorError> {
        if !s_attr.is_constant() {
            return Err(AnnotatorError::new(format!(
                "interior_ptr_expose on ptr {:?} with non-constant field-name",
                self.ll_ptrtype
            )));
        }
        let Some(attr) = s_attr.const_().and_then(ConstValue::as_text) else {
            return Err(AnnotatorError::new(format!(
                "interior_ptr_expose expects a constant string field-name, got {:?}",
                s_attr.const_()
            )));
        };
        let field_t = interior_ptr_struct_field_type(&self.ll_ptrtype.TO, attr)?;
        let mut offsets = self.ll_ptrtype.offsets.clone();
        offsets.push(lltype::InteriorOffset::Field(attr.to_owned()));
        Ok(SomeValue::InteriorPtr(SomeInteriorPtr::new(
            lltype::InteriorPtr {
                PARENTTYPE: self.ll_ptrtype.PARENTTYPE.clone(),
                TO: Box::new(field_t),
                offsets,
            },
        )))
    }

    /// Store through a leaf-TO interior pointer. The field name already
    /// lives in `offsets`; `s_value` must fit `annotation_to_lltype(TO)`.
    /// Void, like `SomePtr.setattr`.
    pub fn store_through_ptr(&self, s_value: &SomeValue) -> Result<SomeValue, AnnotatorError> {
        if self.ll_ptrtype.TO.is_container_type() {
            return Err(AnnotatorError::new(format!(
                "store_through_ptr requires a leaf-TO interior pointer, got TO {:?}",
                self.ll_ptrtype.TO
            )));
        }
        interior_leaf_store_value_fits(&self.ll_ptrtype.TO, s_value)?;
        Ok(SomeValue::Impossible)
    }

    /// Load through a leaf-TO interior pointer. The field type already
    /// lives in `TO`.
    pub fn load_through_ptr(&self) -> Result<SomeValue, AnnotatorError> {
        if self.ll_ptrtype.TO.is_container_type() {
            return Err(AnnotatorError::new(format!(
                "load_through_ptr requires a leaf-TO interior pointer, got TO {:?}",
                self.ll_ptrtype.TO
            )));
        }
        Ok(highlevel_of_ptr_field_annotation(lltype_to_annotation(
            (*self.ll_ptrtype.TO).clone(),
        )))
    }
}

fn interior_ptr_struct_field_type(
    to: &lltype::LowLevelType,
    attr: &str,
) -> Result<lltype::LowLevelType, AnnotatorError> {
    match to {
        lltype::LowLevelType::Struct(st) => st.getattr_field_type(attr).ok_or_else(|| {
            AnnotatorError::new(format!("struct {} has no field {:?}", st._name, attr))
        }),
        lltype::LowLevelType::ForwardReference(fwd) => match fwd.resolved() {
            Some(lltype::LowLevelType::Struct(st)) => {
                st.getattr_field_type(attr).ok_or_else(|| {
                    AnnotatorError::new(format!("struct {} has no field {:?}", st._name, attr))
                })
            }
            other => Err(AnnotatorError::new(format!(
                "interior_ptr_expose on non-struct TO {other:?}"
            ))),
        },
        other => Err(AnnotatorError::new(format!(
            "interior_ptr_expose on non-struct TO {other:?}"
        ))),
    }
}

/// `_abstract_ptr.__setattr__` requires `T1 == T2` (`typeOf(val)` vs the
/// field type). `SomePtr.setattr` feeds `annotation_to_lltype(s_value)`
/// into that check. The high-level spelling of a pointer field is
/// accepted the same way the field read produces it.
fn interior_leaf_store_value_fits(
    expected: &lltype::LowLevelType,
    s_value: &SomeValue,
) -> Result<(), AnnotatorError> {
    if let lltype::LowLevelType::Ptr(_) = expected {
        let s_hl = highlevel_of_ptr_field_annotation(lltype_to_annotation(expected.clone()));
        if !matches!(s_hl, SomeValue::Ptr(_))
            && let Ok(merged) = union(&s_hl, s_value)
            && merged == s_hl
        {
            return Ok(());
        }
    }
    match annotation_to_lltype(s_value, None) {
        Ok(got) if got == *expected => Ok(()),
        Ok(got) => Err(AnnotatorError::new(format!(
            "store through interior ptr:\nexpects {expected:?}\n    got {got:?}"
        ))),
        Err(err) => Err(err),
    }
}

impl SomeObjectTrait for SomeInteriorPtr {
    fn knowntype(&self) -> KnownType {
        KnownType::LlPtr
    }
    fn immutable(&self) -> bool {
        true
    }
    fn is_constant(&self) -> bool {
        self.base.const_box.is_some()
    }
    fn can_be_none(&self) -> bool {
        false
    }
}

// llannotation.py — class SomeLLADTMeth(SomeObject)

/// RPython `class SomeLLADTMeth(SomeObject)` (llannotation.py).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomeLLADTMeth {
    pub base: SomeObject,
    pub ll_ptrtype: lltype::LowLevelPointerType,
    pub func: ConstValue,
}

impl SomeLLADTMeth {
    pub fn new(ll_ptrtype: lltype::LowLevelPointerType, func: ConstValue) -> Self {
        SomeLLADTMeth {
            base: SomeObject::new(KnownType::Object, true),
            ll_ptrtype,
            func,
        }
    }

    /// RPython `SomeLLADTMeth.call(self, args)` (llannotation.py).
    pub fn call(&self, args: &ArgumentsForTranslation) -> Result<SomeValue, AnnotatorError> {
        let s_func = bookkeeper::immutablevalue(&self.func)?;
        // A low-level adt-method callee always yields a concrete annotation
        // (`ll_to_annotation(FUNCTYPE.RESULT)` / a function-result PBC), never
        // the void `None` that a builtin method analyser produces, so the
        // collapse is a guard rather than a behaviour change.
        Ok(s_func
            .call(&args.prepend(lltype_to_annotation(self.ll_ptrtype.clone())))?
            .unwrap_or(SomeValue::Impossible))
    }
}

impl SomeObjectTrait for SomeLLADTMeth {
    fn knowntype(&self) -> KnownType {
        KnownType::Object
    }
    fn immutable(&self) -> bool {
        true
    }
    fn is_constant(&self) -> bool {
        self.base.const_box.is_some()
    }
    fn can_be_none(&self) -> bool {
        false
    }
}

// llannotation.py __extend__ — pairtype(SomePtr, SomeInteger/Object)

/// Register the `SomePtr`/`SomeInteger` and `SomePtr`/`SomeObject`
/// pair dispatch tables. Invoked from `annotator::binaryop::init` at
/// `_REGISTRY_DOUBLE` construction time; upstream runs as the `class
/// __extend__(pairtype(...))` module-import side effect.
pub(crate) fn init_pairtypes(
    reg: &mut HashMap<OpKind, DoubleDispatchRegistry<SomeValueTag, SomeValueTag, Specialization>>,
) {
    init_ptr_integer_pairtype(reg);
    init_ptr_object_pairtype(reg);
    init_address_pairtypes(reg);
}

fn register(
    reg: &mut HashMap<OpKind, DoubleDispatchRegistry<SomeValueTag, SomeValueTag, Specialization>>,
    op: OpKind,
    tag1: SomeValueTag,
    tag2: SomeValueTag,
    spec: Specialization,
) {
    reg.entry(op).or_default().set((tag1, tag2), spec);
}

fn init_ptr_integer_pairtype(
    reg: &mut HashMap<OpKind, DoubleDispatchRegistry<SomeValueTag, SomeValueTag, Specialization>>,
) {
    register(
        reg,
        OpKind::GetItem,
        SomeValueTag::Ptr,
        SomeValueTag::Integer,
        Specialization {
            apply: Box::new(ptr_integer_getitem),
            can_only_throw: CanOnlyThrow::List(vec![]),
        },
    );
    register(
        reg,
        OpKind::SetItem,
        SomeValueTag::Ptr,
        SomeValueTag::Integer,
        Specialization {
            apply: Box::new(ptr_integer_setitem),
            can_only_throw: CanOnlyThrow::List(vec![]),
        },
    );
}

fn ptr_integer_getitem(
    ann: &crate::annotator::annrpython::RPythonAnnotator,
    hl: &HLOperation,
) -> Option<SomeValue> {
    // llannotation.py — `getitem`: on IndexError (e.g.
    // FixedSizeArray(0)) returns None (void → result bound to Impossible
    // without blocking); otherwise returns the item annotation.
    match ann.annotation(&hl.args[0]).unwrap_or(SomeValue::Impossible) {
        SomeValue::Ptr(p) => match p.ll_ptrtype._example().getitem(0) {
            Ok(v) => Some(ll_to_annotation(v)),
            Err(err) if err.contains("out of bounds") => None,
            Err(err) => panic!("{err}"),
        },
        SomeValue::InteriorPtr(p) => match p.ll_ptrtype._example().getitem(0) {
            Ok(v) => Some(ll_to_annotation(v)),
            Err(err) if err.contains("out of bounds") => None,
            Err(err) => panic!("{err}"),
        },
        _ => panic!("ptr_integer_getitem: arg 0 not ptr-like"),
    }
}

fn ptr_integer_setitem(
    ann: &crate::annotator::annrpython::RPythonAnnotator,
    hl: &HLOperation,
) -> Option<SomeValue> {
    let s_value = ann
        .annotation(&hl.args[2])
        .expect("ptr_integer_setitem: missing value arg");
    match ann.annotation(&hl.args[0]).unwrap_or(SomeValue::Impossible) {
        SomeValue::Ptr(p) => {
            let mut example = p.ll_ptrtype._example();
            match example.getitem(0) {
                Ok(lltype::LowLevelValue::Void) => {}
                Ok(_) => {
                    let v_lltype = annotation_to_lltype(&s_value, None)
                        .expect("ptr_integer_setitem: annotation_to_lltype failed");
                    example
                        .setitem(0, v_lltype._defl())
                        .unwrap_or_else(|err| panic!("{err}"));
                }
                Err(err) => panic!("{err}"),
            }
        }
        SomeValue::InteriorPtr(p) => {
            let mut example = p.ll_ptrtype._example();
            match example.getitem(0) {
                Ok(lltype::LowLevelValue::Void) => {}
                Ok(_) => {
                    let v_lltype = annotation_to_lltype(&s_value, None)
                        .expect("ptr_integer_setitem: annotation_to_lltype failed");
                    example
                        .setitem(0, v_lltype._defl())
                        .unwrap_or_else(|err| panic!("{err}"));
                }
                Err(err) => panic!("{err}"),
            }
        }
        _ => panic!("ptr_integer_setitem: arg 0 not ptr-like"),
    }
    // llannotation.py — setitem "just doing checking", returns None.
    None
}

fn init_ptr_object_pairtype(
    reg: &mut HashMap<OpKind, DoubleDispatchRegistry<SomeValueTag, SomeValueTag, Specialization>>,
) {
    register(
        reg,
        OpKind::GetItem,
        SomeValueTag::Ptr,
        SomeValueTag::Object,
        Specialization {
            apply: pure(|ann, hl| {
                let p = ann.annotation(&hl.args[0]).unwrap_or(SomeValue::Impossible);
                let obj = ann.annotation(&hl.args[1]).unwrap_or(SomeValue::Impossible);
                panic!(
                    "AnnotatorError: ptr {:?} getitem index not an int: {:?}",
                    match p {
                        SomeValue::Ptr(p) => lltype::LowLevelType::from(p.ll_ptrtype),
                        SomeValue::InteriorPtr(p) => lltype::LowLevelType::from(p.ll_ptrtype),
                        _ => panic!("ptr_object_getitem: arg 0 not ptr-like"),
                    },
                    obj
                );
            }),
            can_only_throw: CanOnlyThrow::Absent,
        },
    );
    register(
        reg,
        OpKind::SetItem,
        SomeValueTag::Ptr,
        SomeValueTag::Object,
        Specialization {
            apply: pure(|ann, hl| {
                let p = ann.annotation(&hl.args[0]).unwrap_or(SomeValue::Impossible);
                let obj = ann.annotation(&hl.args[1]).unwrap_or(SomeValue::Impossible);
                panic!(
                    "AnnotatorError: ptr {:?} setitem index not an int: {:?}",
                    match p {
                        SomeValue::Ptr(p) => lltype::LowLevelType::from(p.ll_ptrtype),
                        SomeValue::InteriorPtr(p) => lltype::LowLevelType::from(p.ll_ptrtype),
                        _ => panic!("ptr_object_setitem: arg 0 not ptr-like"),
                    },
                    obj
                );
            }),
            can_only_throw: CanOnlyThrow::Absent,
        },
    );
}

// llannotation.py __extend__ — address-family pair dispatch.

/// Register the `SomeTypedAddressAccess`/`SomeInteger` getitem/setitem,
/// `SomeAddress`/`SomeInteger` add/sub, and `SomeAddress`/`SomeAddress`
/// sub dispatch tables (llannotation.py).
fn init_address_pairtypes(
    reg: &mut HashMap<OpKind, DoubleDispatchRegistry<SomeValueTag, SomeValueTag, Specialization>>,
) {
    // llannotation.py `getitem.can_only_throw = []`.
    register(
        reg,
        OpKind::GetItem,
        SomeValueTag::TypedAddressAccess,
        SomeValueTag::Integer,
        Specialization {
            apply: pure(typed_address_access_integer_getitem),
            can_only_throw: CanOnlyThrow::List(vec![]),
        },
    );
    // llannotation.py `setitem.can_only_throw = []`.
    register(
        reg,
        OpKind::SetItem,
        SomeValueTag::TypedAddressAccess,
        SomeValueTag::Integer,
        Specialization {
            apply: Box::new(typed_address_access_integer_setitem),
            can_only_throw: CanOnlyThrow::List(vec![]),
        },
    );
    // llannotation.py `def add((s_addr, s_int)): return SomeAddress()`.
    register(
        reg,
        OpKind::Add,
        SomeValueTag::Address,
        SomeValueTag::Integer,
        Specialization {
            apply: pure(|_ann, _hl| SomeValue::Address(SomeAddress::new())),
            can_only_throw: CanOnlyThrow::Absent,
        },
    );
    // llannotation.py `def sub((s_addr, s_int)): return SomeAddress()`.
    register(
        reg,
        OpKind::Sub,
        SomeValueTag::Address,
        SomeValueTag::Integer,
        Specialization {
            apply: pure(|_ann, _hl| SomeValue::Address(SomeAddress::new())),
            can_only_throw: CanOnlyThrow::Absent,
        },
    );
    // llannotation.py `def sub((s_addr1, s_addr2))`.
    register(
        reg,
        OpKind::Sub,
        SomeValueTag::Address,
        SomeValueTag::Address,
        Specialization {
            apply: pure(address_address_sub),
            can_only_throw: CanOnlyThrow::Absent,
        },
    );
    // llannotation.py `def is_((s_addr1, s_addr2)): assert False,
    // "comparisons with is not supported by addresses"`. A more specific
    // (Address, Address) entry shadows the (Object, Object) `is__default`.
    register(
        reg,
        OpKind::Is,
        SomeValueTag::Address,
        SomeValueTag::Address,
        Specialization {
            apply: pure(|_ann, _hl| panic!("comparisons with is not supported by addresses")),
            can_only_throw: CanOnlyThrow::List(vec![]),
        },
    );
}

/// llannotation.py `def getitem((s_taa, s_int)): return
/// lltype_to_annotation(s_taa.type)`.
fn typed_address_access_integer_getitem(
    ann: &crate::annotator::annrpython::RPythonAnnotator,
    hl: &HLOperation,
) -> SomeValue {
    match ann.annotation(&hl.args[0]).unwrap_or(SomeValue::Impossible) {
        SomeValue::TypedAddressAccess(taa) => lltype_to_annotation(taa.access_type),
        _ => panic!("typed_address_access_integer_getitem: arg 0 not TypedAddressAccess"),
    }
}

/// llannotation.py `def setitem((s_taa, s_int), s_value): assert
/// annotation_to_lltype(s_value) is s_taa.type`.
fn typed_address_access_integer_setitem(
    ann: &crate::annotator::annrpython::RPythonAnnotator,
    hl: &HLOperation,
) -> Option<SomeValue> {
    let s_value = ann
        .annotation(&hl.args[2])
        .expect("typed_address_access_integer_setitem: missing value arg");
    match ann.annotation(&hl.args[0]).unwrap_or(SomeValue::Impossible) {
        SomeValue::TypedAddressAccess(taa) => {
            let v_lltype = annotation_to_lltype(&s_value, None)
                .expect("typed_address_access_integer_setitem: annotation_to_lltype failed");
            assert_eq!(
                v_lltype, taa.access_type,
                "setitem value lltype must match the address access type",
            );
        }
        _ => panic!("typed_address_access_integer_setitem: arg 0 not TypedAddressAccess"),
    }
    // llannotation.py — setitem asserts the value type, returns None.
    None
}

/// llannotation.py sub — `addr - addr`. Both null-address constants
/// fold to the constant `0`; otherwise a plain `SomeInteger`.
fn address_address_sub(
    ann: &crate::annotator::annrpython::RPythonAnnotator,
    hl: &HLOperation,
) -> SomeValue {
    let s0 = ann.annotation(&hl.args[0]).unwrap_or(SomeValue::Impossible);
    let s1 = ann.annotation(&hl.args[1]).unwrap_or(SomeValue::Impossible);
    if let (SomeValue::Address(a0), SomeValue::Address(a1)) = (&s0, &s1)
        && a0.is_null_address()
        && a1.is_null_address()
    {
        return bookkeeper::immutablevalue(&ConstValue::Int(0))
            .expect("immutablevalue(0) must succeed");
    }
    SomeValue::Integer(SomeInteger::new(false, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::model::{KnownType, SomeBool};

    #[test]
    fn init_address_pairtypes_registers_getitem_setitem_add_sub() {
        use crate::flowspace::operation::OpKind;
        let mut reg: HashMap<
            OpKind,
            DoubleDispatchRegistry<SomeValueTag, SomeValueTag, Specialization>,
        > = HashMap::new();
        init_address_pairtypes(&mut reg);

        let taa = SomeValueTag::TypedAddressAccess;
        let int = SomeValueTag::Integer;
        let addr = SomeValueTag::Address;

        assert!(
            reg[&OpKind::GetItem]
                .get((taa, int), taa.mro(), int.mro())
                .is_some()
        );
        assert!(
            reg[&OpKind::SetItem]
                .get((taa, int), taa.mro(), int.mro())
                .is_some()
        );
        assert!(
            reg[&OpKind::Add]
                .get((addr, int), addr.mro(), int.mro())
                .is_some()
        );
        assert!(
            reg[&OpKind::Sub]
                .get((addr, int), addr.mro(), int.mro())
                .is_some()
        );
        assert!(
            reg[&OpKind::Sub]
                .get((addr, addr), addr.mro(), addr.mro())
                .is_some()
        );
        // llannotation.py — (Address, Address) `is_` is registered
        // (and shadows the (Object, Object) `is__default`), so that
        // comparing two addresses with `is` reaches the asserting arm.
        assert!(
            reg[&OpKind::Is]
                .get((addr, addr), addr.mro(), addr.mro())
                .is_some()
        );
    }

    #[test]
    fn annotation_to_ll_map_exposes_upstream_witness_order() {
        let mapped: Vec<lltype::LowLevelType> = annotation_to_ll_map()
            .into_iter()
            .map(|(_ann, ty)| ty)
            .collect();
        assert_eq!(
            mapped,
            vec![
                lltype::LowLevelType::SingleFloat,
                lltype::LowLevelType::Void,
                lltype::LowLevelType::Bool,
                lltype::LowLevelType::Float,
                lltype::LowLevelType::LongFloat,
                lltype::LowLevelType::Char,
                lltype::LowLevelType::UniChar,
                lltype::LowLevelType::Address,
            ]
        );
    }

    #[test]
    fn annotation_to_lltype_maps_scalar_and_pointer_annotations() {
        let signed = annotation_to_lltype(
            &SomeValue::Integer(SomeInteger::new_with_knowntype(false, KnownType::Int)),
            None,
        )
        .unwrap();
        assert_eq!(signed, lltype::LowLevelType::Signed);

        let unsigned = annotation_to_lltype(
            &SomeValue::Integer(SomeInteger::new_with_knowntype(false, KnownType::Ruint)),
            None,
        )
        .unwrap();
        assert_eq!(unsigned, lltype::LowLevelType::Unsigned);

        let ptr = lltype::Ptr {
            TO: lltype::PtrTarget::Func(lltype::FuncType {
                args: vec![lltype::LowLevelType::Signed],
                result: lltype::LowLevelType::Void,
            }),
        };
        let s_ptr = SomeValue::Ptr(SomePtr::new(ptr.clone()));
        assert_eq!(
            annotation_to_lltype(&s_ptr, None).unwrap(),
            lltype::LowLevelType::from(ptr)
        );
        assert_eq!(
            annotation_to_lltype(&SomeValue::Bool(SomeBool::new()), None).unwrap(),
            lltype::LowLevelType::Bool
        );
        assert_eq!(
            annotation_to_lltype(&SomeValue::Address(SomeAddress::new()), None).unwrap(),
            lltype::LowLevelType::Address
        );

        let s_interior = SomeValue::InteriorPtr(SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                "S",
                vec![("x".into(), lltype::LowLevelType::Signed)],
            )))),
            TO: Box::new(lltype::LowLevelType::Signed),
            offsets: vec![lltype::InteriorOffset::Field("x".into())],
        }));
        assert!(matches!(
            annotation_to_lltype(&s_interior, None).unwrap(),
            lltype::LowLevelType::Ptr(_)
        ));

        let err = annotation_to_lltype(
            &SomeValue::Instance(SomeInstance::new(
                None,
                true,
                std::collections::BTreeMap::new(),
            )),
            Some("argument to ll function pointer call"),
        )
        .expect_err("annotation_to_lltype has no SomeInstance case (llannotation.py)");
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("argument to ll function pointer call"),
            "ValueError keeps the info prefix"
        );
    }

    #[test]
    fn annotation_to_lltype_fn_ptr_arg_accepts_instance() {
        use crate::annotator::model::SomeInstance;
        let inst = SomeValue::Instance(SomeInstance::new(None, true, Default::default()));
        assert!(
            annotation_to_lltype(&inst, None).is_err(),
            "a high-level instance is not an lltype outside a fn-ptr call"
        );
        let err = annotation_to_lltype(&inst, Some("argument to ll function pointer call"))
            .expect_err("annotation_to_lltype has no instance arm");
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("should return a low-level type"),
            "upstream annotation_to_lltype rejects a high-level instance"
        );
    }

    fn classdef_for_fn_ptr_call_test(
        name: &str,
    ) -> (
        std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        std::rc::Rc<std::cell::RefCell<crate::annotator::classdesc::ClassDef>>,
    ) {
        use crate::annotator::classdesc::ClassDesc;
        use crate::annotator::description::DescEntry;
        use crate::flowspace::model::HostObject;
        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let host = HostObject::new_class(name, vec![]);
        let entry = ann.bookkeeper.getdesc(&host).unwrap();
        let DescEntry::Class(class_rc) = &entry else {
            panic!("expected Class desc for {name}");
        };
        let classdef = ClassDesc::getuniqueclassdef(class_rc).unwrap();
        (ann, classdef)
    }

    #[test]
    fn someptr_call_rejects_instance_as_objectptr_fn_ptr_arg() {
        use crate::annotator::argument::ArgumentsForTranslation;
        use crate::annotator::model::SomeInstance;
        let (_ann, classdef) = classdef_for_fn_ptr_call_test("MatchingFnPtrInst");
        let inst =
            SomeValue::Instance(SomeInstance::new(Some(classdef), false, Default::default()));
        let s_ptr = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Func(lltype::FuncType {
                args: vec![crate::translator::rtyper::rclass::OBJECTPTR.clone()],
                result: lltype::LowLevelType::Void,
            }),
        });
        let args = ArgumentsForTranslation::new(vec![Some(inst)], None, None);
        let err = s_ptr
            .call(&args)
            .expect_err("SomeInstance against OBJECTPTR ARGS[i] is annotation_to_lltype");
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("should return a low-level type"),
            "lltype.py SomePtr.call has no SomeInstance arm, got {err:?}"
        );
    }

    #[test]
    fn someptr_call_rejects_mismatched_instance_as_fn_ptr_arg() {
        use crate::annotator::argument::ArgumentsForTranslation;
        use crate::annotator::model::SomeInstance;
        let (_ann, classdef) = classdef_for_fn_ptr_call_test("MismatchedFnPtrInst");
        let inst =
            SomeValue::Instance(SomeInstance::new(Some(classdef), false, Default::default()));
        let unrelated = lltype::LowLevelType::Ptr(Box::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::new("UnrelatedFnPtrArg", vec![])),
        }));
        let s_ptr = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Func(lltype::FuncType {
                args: vec![unrelated],
                result: lltype::LowLevelType::Void,
            }),
        });
        let args = ArgumentsForTranslation::new(vec![Some(inst)], None, None);
        let err = s_ptr
            .call(&args)
            .expect_err("mismatched instance is not a cast to ARGS[i]");
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("should return a low-level type"),
            "mismatched instance keeps the upstream annotation_to_lltype message"
        );
    }

    #[test]
    fn someptr_call_maps_s_none_to_fn_ptr_ptr_arg() {
        use crate::annotator::argument::ArgumentsForTranslation;
        let s_ptr = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Func(lltype::FuncType {
                args: vec![crate::translator::rtyper::rclass::OBJECTPTR.clone()],
                result: lltype::LowLevelType::Void,
            }),
        });
        let args = ArgumentsForTranslation::new(vec![Some(s_none())], None, None);
        s_ptr
            .call(&args)
            .expect("s_None is the null pointer constant of a Ptr ARGS slot");
    }

    #[test]
    fn lltype_to_annotation_maps_scalars_and_ptrs() {
        assert!(matches!(
            lltype_to_annotation(lltype::LowLevelType::Void),
            SomeValue::None_(_)
        ));
        assert!(matches!(
            lltype_to_annotation(lltype::LowLevelType::Signed),
            SomeValue::Integer(_)
        ));
        let SomeValue::Integer(i) = lltype_to_annotation(lltype::LowLevelType::SignedLongLong)
        else {
            panic!("expected SomeInteger");
        };
        assert_eq!(i.knowntype(), KnownType::LongLong);
        let SomeValue::Integer(i) = lltype_to_annotation(lltype::LowLevelType::UnsignedLongLong)
        else {
            panic!("expected SomeInteger");
        };
        assert_eq!(i.knowntype(), KnownType::ULongLong);
        assert!(i.unsigned);
        assert!(matches!(
            lltype_to_annotation(lltype::LowLevelType::Bool),
            SomeValue::Bool(_)
        ));
        assert!(matches!(
            lltype_to_annotation(lltype::LowLevelType::UniChar),
            SomeValue::UnicodeCodePoint(_)
        ));
        assert!(matches!(
            lltype_to_annotation(lltype::LowLevelType::Address),
            SomeValue::Address(_)
        ));

        let ptr = lltype::Ptr {
            TO: lltype::PtrTarget::Func(lltype::FuncType {
                args: vec![],
                result: lltype::LowLevelType::Void,
            }),
        };
        let SomeValue::Ptr(s_ptr) = lltype_to_annotation(ptr.clone()) else {
            panic!("expected SomePtr");
        };
        assert_eq!(s_ptr.ll_ptrtype, ptr);

        let interior = lltype::InteriorPtr {
            PARENTTYPE: Box::new(lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                "S",
                vec![("x".into(), lltype::LowLevelType::Signed)],
            )))),
            TO: Box::new(lltype::LowLevelType::Signed),
            offsets: vec![lltype::InteriorOffset::Field("x".into())],
        };
        let SomeValue::InteriorPtr(s_ptr) = lltype_to_annotation(
            lltype::LowLevelType::InteriorPtr(Box::new(interior.clone())),
        ) else {
            panic!("expected SomeInteriorPtr");
        };
        assert_eq!(s_ptr.ll_ptrtype, interior);
    }

    #[test]
    fn ann_malloc_result_annotation_is_someptr_of_ptr_type() {
        use crate::translator::rtyper::lltypesystem::lltype::{Array, Ptr, PtrTarget, Struct};

        let st = lltype::LowLevelType::Struct(Box::new(Struct::new(
            "Tuple<i64>",
            vec![("item0".into(), lltype::LowLevelType::Signed)],
        )));
        let SomeValue::Ptr(p) = ann_malloc_result_annotation(st.clone()) else {
            panic!("ann_malloc of a Struct is SomePtr");
        };
        assert_eq!(
            p.ll_ptrtype,
            Ptr::from_container_type(st).expect("Struct ptr")
        );
        assert!(matches!(p.ll_ptrtype.TO, PtrTarget::Struct(_)));

        let arr = lltype::LowLevelType::Array(Box::new(Array::new(lltype::LowLevelType::Char)));
        let SomeValue::Ptr(p) = ann_malloc_result_annotation(arr.clone()) else {
            panic!("ann_malloc of Array(Char) is SomePtr");
        };
        assert_eq!(
            p.ll_ptrtype,
            Ptr::from_container_type(arr).expect("Array ptr")
        );
        assert!(matches!(
            p.ll_ptrtype.TO,
            PtrTarget::Array(ref a) if matches!(a.OF, lltype::LowLevelType::Char)
        ));
        assert_eq!(
            crate::model::getkind(&lltype::LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone()))),
            crate::model::ConcreteType::Signed
        );
    }

    #[test]
    fn lltype_to_annotation_rejects_bare_compounds() {
        let cases = [
            (
                "struct",
                lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                    "S",
                    vec![("x".into(), lltype::LowLevelType::Signed)],
                ))),
            ),
            (
                "func",
                lltype::LowLevelType::Func(Box::new(lltype::FuncType {
                    args: vec![],
                    result: lltype::LowLevelType::Void,
                })),
            ),
            (
                "array",
                lltype::LowLevelType::Array(Box::new(lltype::Array::new(
                    lltype::LowLevelType::Signed,
                ))),
            ),
        ];
        for (name, ty) in cases {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = lltype_to_annotation(ty);
            }));
            let Err(payload) = result else {
                panic!("case {name}: expected panic");
            };
            let msg = if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else {
                "assertion failed".to_string()
            };
            assert!(
                msg.contains("must be wrapped in Ptr(T)"),
                "case {name}: {msg}"
            );
        }
    }

    #[test]
    fn some_rust_vec_getattr_setattr_len_mirrors_someptr() {
        use crate::annotator::model::SomeInteger;
        use majit_ir::rvec::VecItemKind;

        let s_vec = SomeRustVec::for_kind(VecItemKind::Int);
        let s_len = {
            let mut s = crate::annotator::model::SomeString::new(false, false);
            s.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("len")));
            SomeValue::String(s)
        };
        let s_cap = {
            let mut s = crate::annotator::model::SomeString::new(false, false);
            s.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("cap")));
            SomeValue::String(s)
        };
        let s_n = SomeValue::Integer(SomeInteger::new_with_knowntype(true, KnownType::Ruint));
        assert!(matches!(
            s_vec.getattr(&s_len).unwrap(),
            SomeValue::Integer(_)
        ));
        assert!(s_vec.setattr(&s_len, &s_n).is_ok());
        let err = s_vec.setattr(&s_cap, &s_n).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("no field \"cap\""),
            "got {err:?}"
        );
        let SomeValue::BuiltinMethod(bound) = s_vec
            .getattr(&{
                let mut s = crate::annotator::model::SomeString::new(false, false);
                s.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("append")));
                SomeValue::String(s)
            })
            .unwrap()
        else {
            panic!("append must resolve through find_method");
        };
        assert_eq!(bound.analyser_name, "rustvec_method_append");
    }

    #[test]
    fn ll_to_annotation_maps_low_level_values() {
        assert!(matches!(
            ll_to_annotation(lltype::LowLevelValue::Void),
            SomeValue::None_(_)
        ));
        assert!(matches!(
            ll_to_annotation(lltype::LowLevelValue::Signed(0)),
            SomeValue::Integer(_)
        ));
        assert!(matches!(
            ll_to_annotation(lltype::LowLevelValue::Bool(false)),
            SomeValue::Bool(_)
        ));
        assert!(matches!(
            ll_to_annotation(lltype::LowLevelValue::Char('\0')),
            SomeValue::Char(_)
        ));

        let interior = lltype::_interior_ptr {
            _T: lltype::LowLevelType::Signed,
            _parent: lltype::LowLevelValue::Struct(Box::new(
                lltype::Struct::new("S", vec![("x".into(), lltype::LowLevelType::Signed)])
                    ._container_example(),
            )),
            _offsets: vec![lltype::InteriorOffset::Field("x".into())],
        };
        assert!(matches!(
            ll_to_annotation(lltype::LowLevelValue::InteriorPtr(Box::new(interior))),
            SomeValue::InteriorPtr(_)
        ));
    }

    #[test]
    fn someinteriorptr_expose_extends_offsets_and_field_to() {
        let parent = lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
            lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                "Entry",
                vec![("value".into(), lltype::LowLevelType::Signed)],
            ))),
        )));
        let ptr = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                "Entry",
                vec![("value".into(), lltype::LowLevelType::Signed)],
            )))),
            offsets: vec![lltype::InteriorOffset::Index(0)],
        });
        let mut s_attr = crate::annotator::model::SomeString::new(false, false);
        s_attr.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("value")));
        let SomeValue::InteriorPtr(exposed) = ptr
            .interior_ptr_expose(&SomeValue::String(s_attr))
            .expect("expose of a struct field")
        else {
            panic!("expose must return SomeInteriorPtr");
        };
        assert_eq!(
            exposed.ll_ptrtype.offsets,
            vec![
                lltype::InteriorOffset::Index(0),
                lltype::InteriorOffset::Field("value".into()),
            ]
        );
        assert_eq!(*exposed.ll_ptrtype.TO, lltype::LowLevelType::Signed);
    }

    #[test]
    fn someinteriorptr_store_through_ptr_on_leaf_to_is_impossible() {
        use crate::annotator::model::SomeInteger;

        let parent = lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
            lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                "Entry",
                vec![("value".into(), lltype::LowLevelType::Signed)],
            ))),
        )));
        let ptr = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(lltype::LowLevelType::Signed),
            offsets: vec![
                lltype::InteriorOffset::Index(0),
                lltype::InteriorOffset::Field("value".into()),
            ],
        });
        let result = ptr
            .store_through_ptr(&SomeValue::Integer(SomeInteger::new(false, false)))
            .expect("leaf-TO store-through");
        assert!(matches!(result, SomeValue::Impossible));
    }

    #[test]
    fn interior_leaf_store_rejects_integer_width_mismatch() {
        use crate::annotator::model::SomeInteger;

        let parent = lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
            lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                "Entry",
                vec![("value".into(), lltype::LowLevelType::Signed)],
            ))),
        )));
        let ptr = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(lltype::LowLevelType::Signed),
            offsets: vec![
                lltype::InteriorOffset::Index(0),
                lltype::InteriorOffset::Field("value".into()),
            ],
        });
        let err = ptr
            .store_through_ptr(&SomeValue::Integer(SomeInteger::new(false, true)))
            .expect_err("Unsigned into Signed leaf is T1 == T2 failure");
        let msg = err.msg.as_deref().unwrap_or("");
        assert!(
            msg.contains("store through interior ptr") && msg.contains("Signed"),
            "got {err:?}"
        );
    }

    #[test]
    fn interior_leaf_store_rejects_instance_into_unrelated_gc_ptr() {
        use crate::annotator::model::SomeInstance;

        let parent = lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
            lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                "Entry",
                vec![("value".into(), lltype::GCREF.clone())],
            ))),
        )));
        let ptr = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(lltype::GCREF.clone()),
            offsets: vec![
                lltype::InteriorOffset::Index(0),
                lltype::InteriorOffset::Field("value".into()),
            ],
        });
        let s_inst = SomeValue::Instance(SomeInstance::new(
            None,
            false,
            std::collections::BTreeMap::new(),
        ));
        let err = ptr
            .store_through_ptr(&s_inst)
            .expect_err("SomeInstance into GCREF leaf is T1 == T2 failure");
        let msg = err.msg.as_deref().unwrap_or("");
        assert!(
            msg.contains("should return a low-level type")
                || msg.contains("store through interior ptr"),
            "got {err:?}"
        );
    }

    /// `mark_deleted` stores `V::dummy()` (a nullable `SomeInstance`) into
    /// `entry.value` through `entry_at_mut`'s interior pointer; the field's
    /// getattr annotation is that instance, so the setattr accepts it.
    #[test]
    fn interior_setattr_accepts_only_the_class_root_instance_of_the_field() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::model::{SomeInstance, SomeString};
        use crate::front::StructFieldRegistry;

        let root = "test::WRoot";
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(root.to_string(), vec![("x".into(), "i64".into())]);
        let bk = std::rc::Rc::new(Bookkeeper::new());
        bk.set_struct_fields(std::rc::Rc::new(reg));
        let classdef = bk
            .getuniqueclassdef_for_struct_root(root)
            .expect("registered struct root has a classdef");

        let root_ptr = lltype::LowLevelType::Ptr(Box::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::gc(
                root,
                vec![("x".into(), lltype::LowLevelType::Signed)],
            )),
        }));
        let entry = lltype::Struct::new(
            "Entry",
            vec![
                ("value".into(), root_ptr),
                ("gcref".into(), lltype::GCREF.clone()),
                (
                    "raw".into(),
                    lltype::LowLevelType::Ptr(Box::new(lltype::Ptr {
                        TO: lltype::PtrTarget::Struct(lltype::Struct::new(
                            "RawS",
                            vec![("y".into(), lltype::LowLevelType::Signed)],
                        )),
                    })),
                ),
            ],
        );
        let ptr = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
                lltype::LowLevelType::Struct(Box::new(entry.clone())),
            )))),
            TO: Box::new(lltype::LowLevelType::Struct(Box::new(entry))),
            offsets: vec![lltype::InteriorOffset::Index(0)],
        });
        let attr = |name: &str| {
            let mut s_attr = SomeString::new(false, false);
            s_attr.inner.base.const_box = Some(Constant::new(ConstValue::byte_str(name)));
            SomeValue::String(s_attr)
        };
        let instance = |classdef| {
            SomeValue::Instance(SomeInstance::new(
                classdef,
                true,
                std::collections::BTreeMap::new(),
            ))
        };

        bk.enter(None);
        let same_class = ptr.setattr(&attr("value"), &instance(Some(classdef.clone())));
        let no_class = ptr.setattr(&attr("value"), &instance(None));
        let into_gcref = ptr.setattr(&attr("gcref"), &instance(Some(classdef.clone())));
        let object_into_gcref = ptr.setattr(&attr("gcref"), &instance(None));
        let into_raw = ptr.setattr(&attr("raw"), &instance(Some(classdef)));
        let gcref = ptr.setattr(&attr("gcref"), &lltype_to_annotation(lltype::GCREF.clone()));
        bk.leave();

        assert!(matches!(same_class, Ok(SomeValue::Impossible)));
        assert!(no_class.is_err(), "instance without the field's classdef");
        assert!(
            into_gcref.is_err(),
            "an instance into GCREF needs cast_instance_to_gcref first"
        );
        assert!(
            object_into_gcref.is_err(),
            "classdef-less instance into GCREF"
        );
        assert!(into_raw.is_err(), "instance into a raw pointer field");
        assert!(matches!(gcref, Ok(SomeValue::Impossible)));
    }

    #[test]
    fn interior_leaf_store_accepts_somestring_into_strptr_field() {
        use crate::annotator::model::SomeString;

        let s_value = SomeValue::String(SomeString::new(true, true));
        interior_leaf_store_value_fits(
            &*crate::translator::rtyper::lltypesystem::rstr::STRPTR,
            &s_value,
        )
        .expect("nullable SomeString into STRPTR");
    }

    #[test]
    fn unionof_equal_interior_ptrs_keeps_interior() {
        use crate::annotator::model::unionof;

        let interior = lltype::InteriorPtr {
            PARENTTYPE: Box::new(lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
                lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                    "Entry",
                    vec![("value".into(), lltype::LowLevelType::Signed)],
                ))),
            )))),
            TO: Box::new(lltype::LowLevelType::Signed),
            offsets: vec![
                lltype::InteriorOffset::Index(0),
                lltype::InteriorOffset::Field("value".into()),
            ],
        };
        let a = SomeValue::InteriorPtr(SomeInteriorPtr::new(interior.clone()));
        let b = SomeValue::InteriorPtr(SomeInteriorPtr::new(interior));
        let merged = unionof([&a, &b]).expect("equal-ll_ptrtype interiors union");
        assert!(
            matches!(merged, SomeValue::InteriorPtr(_)),
            "unionof of two SomeInteriorPtr with equal ll_ptrtype must stay InteriorPtr, got {merged:?}"
        );
    }

    #[test]
    fn none_of_interior_ptr_unions_with_equal_some_interior_ptr() {
        // Remaining-pointer Option None is `lltype.nullptr` of
        // `InteriorPtrRepr.lowleveltype` (`ann_cast_int_to_ptr`), dest
        // overlay `lltype_to_annotation(InteriorPtr)`. Both arms are
        // `SomeInteriorPtr` of the same `ll_ptrtype`; there is no
        // `SomeNone ∪ SomeInteriorPtr` arm (`llannotation.py`
        // `pairtype(SomePtr, SomeObject).union`).
        use crate::annotator::model::unionof;

        let interior = lltype::InteriorPtr {
            PARENTTYPE: Box::new(lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
                lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                    "Entry",
                    vec![("value".into(), lltype::LowLevelType::Signed)],
                ))),
            )))),
            TO: Box::new(lltype::LowLevelType::Signed),
            offsets: vec![
                lltype::InteriorOffset::Index(0),
                lltype::InteriorOffset::Field("value".into()),
            ],
        };
        let none_arm = lltype_to_annotation(lltype::LowLevelType::InteriorPtr(Box::new(
            interior.clone(),
        )));
        let some_arm = SomeValue::InteriorPtr(SomeInteriorPtr::new(interior));
        let merged = unionof([&none_arm, &some_arm]).expect("None of InteriorPtr unions with Some");
        assert!(
            matches!(merged, SomeValue::InteriorPtr(_)),
            "both arms stay SomeInteriorPtr, got {merged:?}"
        );
    }

    #[test]
    fn classdef_less_instance_does_not_union_with_interior_ptr() {
        // `model.py` `union` classdef-less Instance ∪ Ptr is a pyre
        // special case; it must not widen to InteriorPtr. Orthodox
        // nullable spelling is nullptr of the payload ll type at the
        // producer (`ann_cast_int_to_ptr`).
        use crate::annotator::model::{SomeInstance, union};

        let inst = SomeValue::Instance(SomeInstance::new(
            None,
            true,
            std::collections::BTreeMap::new(),
        ));
        let interior = SomeValue::InteriorPtr(SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(lltype::LowLevelType::Array(Box::new(lltype::Array::gc(
                lltype::LowLevelType::Struct(Box::new(lltype::Struct::new(
                    "Entry",
                    vec![("value".into(), lltype::LowLevelType::Signed)],
                ))),
            )))),
            TO: Box::new(lltype::LowLevelType::Signed),
            offsets: vec![
                lltype::InteriorOffset::Index(0),
                lltype::InteriorOffset::Field("value".into()),
            ],
        }));
        assert!(
            union(&inst, &interior).is_err(),
            "classdef-less Instance ∪ InteriorPtr must stay UnionError"
        );
    }

    #[test]
    #[should_panic(expected = "must be wrapped in Ptr(T)")]
    fn ll_to_annotation_rejects_bare_struct_value() {
        let value = lltype::LowLevelValue::Struct(Box::new(
            lltype::Struct::new("S", vec![("x".into(), lltype::LowLevelType::Signed)])
                ._container_example(),
        ));
        let _ = ll_to_annotation(value);
    }

    /// A raw struct field pointing at a registered GC class root stays
    /// `SomePtr` (`lltype.py` `SomePtr.getattr` / `ll_to_annotation`).
    /// Mix-level code converts with `cast_base_ptr_to_instance`.
    #[test]
    fn raw_struct_field_to_gc_class_root_reads_as_someptr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use std::rc::Rc;
        let bk = Rc::new(Bookkeeper::new());
        let mut reg = crate::front::StructFieldRegistry::default();
        reg.fields.insert(
            "PyObject".to_string(),
            vec![("w_class".to_string(), "*mut PyObject".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let _pos = bk.at_position(None);

        let gc_ptr = |name: &str| {
            lltype::LowLevelType::Ptr(Box::new(lltype::Ptr {
                TO: lltype::PtrTarget::Struct(lltype::Struct::gc(
                    name,
                    vec![("w_class".into(), lltype::LowLevelType::Signed)],
                )),
            }))
        };
        let terminator = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::new(
                "Terminator",
                vec![
                    ("w_cls".into(), gc_ptr("PyObject")),
                    ("other".into(), gc_ptr("Unregistered")),
                ],
            )),
        });
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };

        assert!(
            matches!(
                terminator.getattr(&attr("w_cls")).unwrap(),
                SomeValue::Ptr(_)
            ),
            "w_cls stays SomePtr (`lltype.py` SomePtr.getattr)"
        );

        assert!(matches!(
            terminator.getattr(&attr("other")).unwrap(),
            SomeValue::Ptr(_)
        ));
    }

    /// `FixedSizeArray.__init__` fields are `item0..itemN-1`.
    /// `SomePtr.getattr` (`lltype.py`) of an item field is
    /// `AttributeError` (`_ptr.__getattr__` / `Ptr._nofield`).
    /// `item0` is `Ptr(ITEM)` (`_ptr._expose` of a raw parent).
    /// `Ptr(ITEM).getattr` of `key` stays `SomePtr(Ptr(STR))`.
    #[test]
    fn direct_arrayitems_fixed_size_array_struct_getattr_matches_item() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::translator::rtyper::lltypesystem::lltype::{
            FixedSizeArray, Ptr, PtrTarget, Struct,
        };
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use std::rc::Rc;

        let bk = Rc::new(Bookkeeper::new());
        let _pos = bk.at_position(None);
        let item = Struct::new(
            "direct_arrayitems_fixture::Entry",
            vec![("key".into(), STRPTR.clone())],
        );
        let item_ptr = Ptr {
            TO: PtrTarget::Struct(item.clone()),
        };
        let arr_ptr = Ptr {
            TO: PtrTarget::FixedSizeArray(FixedSizeArray::new(
                lltype::LowLevelType::Struct(Box::new(item)),
                1,
            )),
        };
        let key_attr = bookkeeper::immutablevalue(&ConstValue::byte_str("key")).unwrap();
        let err = SomePtr::new(arr_ptr.clone())
            .getattr(&key_attr)
            .unwrap_err();
        assert!(
            err.msg.as_deref().unwrap_or("").contains("no field"),
            "item field on Ptr(FixedSizeArray) is AttributeError, got {err:?}"
        );
        let item0 = bookkeeper::immutablevalue(&ConstValue::byte_str("item0")).unwrap();
        let from_item0 = SomePtr::new(arr_ptr).getattr(&item0).unwrap();
        let SomeValue::Ptr(got) = &from_item0 else {
            panic!("item0 is Ptr(ITEM) (`_ptr._expose`), got {from_item0:?}");
        };
        assert_eq!(
            lltype::LowLevelType::from(got.ll_ptrtype.clone()),
            lltype::LowLevelType::Ptr(Box::new(item_ptr.clone())),
        );
        let from_item = SomePtr::new(item_ptr).getattr(&key_attr).unwrap();
        let SomeValue::Ptr(key) = &from_item else {
            panic!("STRPTR key stays SomePtr (`lltype.py` SomePtr.getattr), got {from_item:?}");
        };
        assert_eq!(
            lltype::LowLevelType::from(key.ll_ptrtype.clone()),
            *STRPTR,
            "STRPTR key is Ptr(STR)"
        );
    }

    /// `FixedSizeArray.__init__` fields are `item0..itemN-1`.
    /// `SomePtr.getattr` / `setattr` (`lltype.py`) of `hash` is
    /// `AttributeError` (`_ptr.__getattr__` / `Ptr._nofield`).
    /// `FixedSizeArray._first_struct` is `(None, None)`, so the offset-0
    /// inlined struct is not a field of `Ptr(FixedSizeArray(ITEM, 1))`.
    /// `item0` is `Ptr(ITEM)` (`_ptr._expose` of a raw parent).
    /// `Ptr(ITEM).getattr` of `hash` walks `Struct._first_struct` and
    /// stays `SomeInteger`.
    #[test]
    fn direct_arrayitems_item0_first_struct_field_is_integer() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::model::SomeInteger;
        use crate::translator::rtyper::lltypesystem::lltype::{
            FixedSizeArray, Ptr, PtrTarget, Struct,
        };
        use std::rc::Rc;

        let bk = Rc::new(Bookkeeper::new());
        let _pos = bk.at_position(None);
        let key = Struct::new(
            "direct_arrayitems_fixture::Key",
            vec![("hash".into(), lltype::LowLevelType::Signed)],
        );
        let item = Struct::new(
            "direct_arrayitems_fixture::Entry",
            vec![("key".into(), lltype::LowLevelType::Struct(Box::new(key)))],
        );
        let item_ptr = Ptr {
            TO: PtrTarget::Struct(item.clone()),
        };
        let arr_ptr = Ptr {
            TO: PtrTarget::FixedSizeArray(FixedSizeArray::new(
                lltype::LowLevelType::Struct(Box::new(item)),
                1,
            )),
        };
        let hash_attr = bookkeeper::immutablevalue(&ConstValue::byte_str("hash")).unwrap();
        let err = SomePtr::new(arr_ptr.clone())
            .getattr(&hash_attr)
            .unwrap_err();
        assert!(
            err.msg.as_deref().unwrap_or("").contains("no field"),
            "hash on Ptr(FixedSizeArray) is AttributeError, got {err:?}"
        );
        let stored = SomeValue::Integer(SomeInteger::new(false, false));
        let set_err = SomePtr::new(arr_ptr.clone())
            .setattr(&hash_attr, &stored)
            .unwrap_err();
        assert!(
            set_err.msg.as_deref().unwrap_or("").contains("no field"),
            "setattr hash on Ptr(FixedSizeArray) is AttributeError, got {set_err:?}"
        );
        let item0 = bookkeeper::immutablevalue(&ConstValue::byte_str("item0")).unwrap();
        let from_item0 = SomePtr::new(arr_ptr).getattr(&item0).unwrap();
        let SomeValue::Ptr(got) = &from_item0 else {
            panic!("item0 is Ptr(ITEM) (`_ptr._expose`), got {from_item0:?}");
        };
        assert_eq!(
            lltype::LowLevelType::from(got.ll_ptrtype.clone()),
            lltype::LowLevelType::Ptr(Box::new(item_ptr.clone())),
        );
        let from_item = SomePtr::new(got.ll_ptrtype.clone())
            .getattr(&hash_attr)
            .unwrap();
        assert!(
            matches!(from_item, SomeValue::Integer(_)),
            "first-struct hash reads as SomeInteger, got {from_item:?}"
        );
        SomePtr::new(item_ptr)
            .setattr(&hash_attr, &stored)
            .expect("setattr hash through Ptr(ITEM)");
    }

    /// An ENTRY-shaped raw struct whose `key` field is `rstr.STRPTR`
    /// stays SomePtr (`lltype.py` `SomePtr.getattr` / `ll_to_annotation`).
    /// Mix-level code converts with `hlstr`.
    #[test]
    fn raw_struct_strptr_field_reads_as_someptr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rclass::OBJECTPTR;
        use std::rc::Rc;

        let bk = Rc::new(Bookkeeper::new());
        let _pos = bk.at_position(None);

        let entry = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::new(
                "Entry",
                vec![
                    ("key".into(), STRPTR.clone()),
                    ("value".into(), OBJECTPTR.clone()),
                ],
            )),
        });
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };

        let SomeValue::Ptr(key) = entry.getattr(&attr("key")).unwrap() else {
            panic!("STRPTR key stays SomePtr (`lltype.py` SomePtr.getattr)");
        };
        assert_eq!(lltype::LowLevelType::from(key.ll_ptrtype.clone()), *STRPTR);

        let value = entry.getattr(&attr("value")).unwrap();
        assert!(
            matches!(value, SomeValue::Ptr(_)),
            "OBJECTPTR value stays SomePtr, got {value:?}"
        );
    }

    fn assert_no_lltype(err: &AnnotatorError) {
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("should return a low-level type"),
            "annotation_to_lltype rejects a high-level value, got {err:?}"
        );
    }

    fn assert_item_objectptr(got: &SomeValue) {
        let SomeValue::Ptr(p) = got else {
            panic!("item OBJECTPTR field is SomePtr(OBJECTPTR), got {got:?}");
        };
        assert_eq!(
            lltype::LowLevelType::from(p.ll_ptrtype.clone()),
            crate::translator::rtyper::rclass::OBJECTPTR.clone()
        );
    }

    fn note_entry_item_wrapper(reg: &mut crate::front::StructFieldRegistry) {
        reg.fields.insert(
            "storage::Entries".to_string(),
            vec![
                ("length".to_string(), "usize".to_string()),
                ("items".to_string(), "[storage::Entry; 0]".to_string()),
            ],
        );
        reg.note_declared_gc_name("storage::Entries");
    }

    /// Reading a `STRPTR` item field stays `SomePtr(Ptr(STR))`
    /// (`lltype.py` `SomePtr.getattr`). The mix-level load is `hlstr`
    /// (`annlowlevel.py` `HLStrEntry`); the mix-level store is `llstr`
    /// (`LLStrEntry`). `annotation_to_lltype` has no `SomeString` case
    /// (`llannotation.py`), so a store of `s_Str0`, that nullable
    /// string, `SomeString(no_nul=False)`, or a `SomeInteger` fails.
    /// `LLStrEntry.compute_result_annotation` is `SomePtr(Ptr(STR))`,
    /// which `SomePtr.setattr` accepts.
    #[test]
    fn strptr_field_setattr_rejects_somestring() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::model::SomeString;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use std::rc::Rc;

        let mut reg = crate::front::StructFieldRegistry::default();
        reg.fields.insert(
            "storage::Entry".to_string(),
            vec![
                ("key".to_string(), "*mut unicodeobject::Utf8Str".to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), "i64".to_string()),
                ("f_hash".to_string(), "u64".to_string()),
            ],
        );
        note_entry_item_wrapper(&mut reg);
        let reg = Rc::new(reg);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::clone(&reg));
        let _pos = bk.at_position(None);

        let ptr_ty = crate::front::mir::gcarray_item_struct_ptr_lltype(
            reg.as_ref(),
            "storage::Entry<*mut unicodeobject::Utf8Str,i64>",
        )
        .expect("item pointer");
        let LowLevelType::Ptr(built) = ptr_ty else {
            panic!("item pointer is Ptr");
        };
        let lltype::PtrTarget::Struct(item_st) = &built.TO else {
            panic!("item pointer targets a Struct, got {:?}", built.TO);
        };
        assert_eq!(
            item_st.getattr_field_type("key"),
            Some(STRPTR.clone()),
            "str-family item field is STRPTR"
        );
        let entry = SomePtr::new(*built);
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };
        let key = attr("key");
        let SomeValue::Ptr(read) = entry.getattr(&key).unwrap() else {
            panic!(
                "STRPTR item field stays SomePtr (`lltype.py` SomePtr.getattr), got {:?}",
                entry.getattr(&key)
            );
        };
        assert_eq!(LowLevelType::from(read.ll_ptrtype.clone()), STRPTR.clone());

        let bare = entry.setattr(&key, &s_str0()).unwrap_err();
        assert_no_lltype(&bare);
        let nullable = s_str0().noneify().expect("nullable SomeString");
        let nullable_err = entry.setattr(&key, &nullable).unwrap_err();
        assert_no_lltype(&nullable_err);
        let widened = entry
            .setattr(&key, &SomeValue::String(SomeString::new(false, false)))
            .unwrap_err();
        assert_no_lltype(&widened);
        assert!(
            entry
                .setattr(&key, &SomeValue::Integer(SomeInteger::new(false, false)),)
                .is_err()
        );

        // The writer crosses with `llstr` (`LLStrEntry`). Its annotation
        // is `SomePtr(Ptr(STR))`, which `SomePtr.setattr` accepts.
        let nullable = s_str0().noneify().expect("nullable SomeString");
        let s_ll = crate::translator::rtyper::annlowlevel::LLStrEntry {
            helper: crate::translator::rtyper::annlowlevel::llstr,
        }
        .compute_result_annotation(&nullable);
        let SomeValue::Ptr(p) = &s_ll else {
            panic!("llstr annotates as SomePtr(Ptr(STR)), got {s_ll:?}");
        };
        assert_eq!(
            LowLevelType::from(p.ll_ptrtype.clone()),
            STRPTR.clone(),
            "llstr result is Ptr(STR)"
        );
        entry
            .setattr(&key, &s_ll)
            .expect("STRPTR item field accepts llstr's SomePtr");
    }

    /// A struct that is not a gcarray item keeps `lltype.py`
    /// `SomePtr.getattr` / `SomePtr.setattr`. The registry publishes the
    /// declared row `*mut owner::GcClass`, and the field lltype is
    /// `GCREF`. The read stays `SomePtr`. Storing that class's
    /// `SomeInstance` fails in `annotation_to_lltype`.
    #[test]
    fn non_item_gcref_field_rejects_someinstance_store() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        use std::rc::Rc;

        let root_name = "owner::GcClass";
        let mut reg = crate::front::StructFieldRegistry::default();
        let id = majit_ir::descr::StructId::from_canonical(root_name);
        reg.class_identity.insert(
            root_name.to_string(),
            Some(crate::front::semantic::ClassIdentity {
                id,
                spelling: root_name.to_string(),
                layout_kind: crate::front::semantic::LayoutKind::ObjectHeaded,
            }),
        );
        reg.note_declared_gc_name(root_name);
        reg.fields.insert(
            root_name.to_string(),
            vec![("w_class".to_string(), format!("*mut {root_name}"))],
        );
        reg.fields.insert(
            "host::Holder".to_string(),
            vec![("value".to_string(), format!("*mut {root_name}"))],
        );
        let reg = Rc::new(reg);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::clone(&reg));
        let _pos = bk.at_position(None);

        let holder = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::new(
                "host::Holder",
                vec![("value".into(), (*GCREF).clone())],
            )),
        });
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };
        let read = holder.getattr(&attr("value")).unwrap();
        assert!(
            matches!(read, SomeValue::Ptr(_)),
            "non-item GCREF read stays SomePtr, got {read:?}"
        );
        let root = bk
            .getuniqueclassdef_for_struct_root(root_name)
            .expect("class root");
        let inst = SomeValue::Instance(SomeInstance::new(
            Some(root),
            true,
            std::collections::BTreeMap::new(),
        ));
        let err = holder.setattr(&attr("value"), &inst).unwrap_err();
        assert!(
            err.msg
                .as_deref()
                .unwrap_or("")
                .contains("should return a low-level type"),
            "non-item GCREF store of SomeInstance must fail, got {err:?}"
        );
    }

    #[test]
    fn interior_ptr_strptr_field_reads_as_someptr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rclass::OBJECTPTR;
        use std::rc::Rc;

        let bk = Rc::new(Bookkeeper::new());
        let _pos = bk.at_position(None);

        let entry = lltype::Struct::new(
            "Entry",
            vec![
                ("key".into(), STRPTR.clone()),
                ("value".into(), OBJECTPTR.clone()),
            ],
        );
        let interior = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(lltype::LowLevelType::Struct(Box::new(entry.clone()))),
            TO: Box::new(lltype::LowLevelType::Struct(Box::new(entry))),
            offsets: vec![],
        });
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };

        let SomeValue::Ptr(key) = interior.getattr(&attr("key")).unwrap() else {
            panic!("interior STRPTR key stays SomePtr (`lltype.py` SomePtr.getattr)");
        };
        assert_eq!(lltype::LowLevelType::from(key.ll_ptrtype.clone()), *STRPTR);

        let value = interior.getattr(&attr("value")).unwrap();
        assert!(
            matches!(value, SomeValue::Ptr(_)),
            "interior OBJECTPTR value stays SomePtr, got {value:?}"
        );
    }

    /// `Entry<i64, *mut class-root>` (`rordereddict.py` `DICTENTRY`):
    /// the value field's internal lltype is `rclass.OBJECTPTR`
    /// (`rmodel.py` `externalvsinternal`, `gcref=False`).
    /// `lltype.py` `SomePtr.getattr` is `SomePtr(OBJECTPTR)`. A
    /// `SomeInstance` store fails in `annotation_to_lltype`
    /// (`lltype.py` `SomePtr.setattr`); `rdict.py` `recast_value` is
    /// the separate `llops.convertvar`.
    #[test]
    fn gcarray_item_class_root_value_getattr_is_objectptr_setattr_rejects_instance() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::classdesc::ClassDef;
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        use crate::translator::rtyper::rclass::OBJECTPTR;
        use std::rc::Rc;

        let root_name = "owner::GcClass";
        let mut reg = crate::front::StructFieldRegistry::default();
        let id = majit_ir::descr::StructId::from_canonical(root_name);
        reg.class_identity.insert(
            root_name.to_string(),
            Some(crate::front::semantic::ClassIdentity {
                id,
                spelling: root_name.to_string(),
                layout_kind: crate::front::semantic::LayoutKind::ObjectHeaded,
            }),
        );
        reg.note_declared_gc_name(root_name);
        reg.fields.insert(
            root_name.to_string(),
            vec![("w_class".to_string(), format!("*mut {root_name}"))],
        );
        reg.fields.insert(
            "owner::Other".to_string(),
            vec![("n".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "storage::Entry".to_string(),
            vec![
                ("key".to_string(), "i64".to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), format!("*mut {root_name}")),
                ("f_hash".to_string(), "u64".to_string()),
            ],
        );
        note_entry_item_wrapper(&mut reg);
        let reg = Rc::new(reg);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::clone(&reg));
        let _pos = bk.at_position(None);

        let item = format!("storage::Entry<i64,*mut {root_name}>");
        let ptr_ty = crate::front::mir::gcarray_item_struct_ptr_lltype(reg.as_ref(), &item)
            .expect("item pointer");
        let LowLevelType::Ptr(built) = ptr_ty else {
            panic!("item pointer is Ptr");
        };
        let lltype::PtrTarget::Struct(item_st) = &built.TO else {
            panic!("item pointer targets a Struct, got {:?}", built.TO);
        };
        assert_eq!(
            item_st.getattr_field_type("value"),
            Some(OBJECTPTR.clone()),
            "declared-GC class-root value is OBJECTPTR"
        );
        let entry = SomePtr::new(*built);
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };

        assert_item_objectptr(&entry.getattr(&attr("value")).unwrap());
        let root = bk
            .getuniqueclassdef_for_struct_root(root_name)
            .expect("class root");
        let same = SomeValue::Instance(SomeInstance::new(
            Some(Rc::clone(&root)),
            true,
            std::collections::BTreeMap::new(),
        ));
        assert_no_lltype(&entry.setattr(&attr("value"), &same).unwrap_err());

        let sub = ClassDef::new_standalone("owner::Sub", Some(&root));
        let sub_value = SomeValue::Instance(SomeInstance::new(
            Some(sub),
            true,
            std::collections::BTreeMap::new(),
        ));
        assert_no_lltype(&entry.setattr(&attr("value"), &sub_value).unwrap_err());

        let other = bk
            .getuniqueclassdef_for_struct_root("owner::Other")
            .expect("unrelated class");
        let other_value = SomeValue::Instance(SomeInstance::new(
            Some(other),
            true,
            std::collections::BTreeMap::new(),
        ));
        assert_no_lltype(&entry.setattr(&attr("value"), &other_value).unwrap_err());

        let PtrTarget::Struct(st) = &entry.ll_ptrtype.TO else {
            panic!("item pointer targets a Struct");
        };
        let interior = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(LowLevelType::Struct(Box::new(st.clone()))),
            TO: Box::new(LowLevelType::Struct(Box::new(st.clone()))),
            offsets: vec![],
        });
        assert_item_objectptr(&interior.getattr(&attr("value")).unwrap());
        assert_no_lltype(&interior.setattr(&attr("value"), &same).unwrap_err());
        assert_no_lltype(&interior.setattr(&attr("value"), &other_value).unwrap_err());
    }

    /// An item struct's inlined two-field key reads as
    /// `ll_to_annotation` of the sub-struct pointer `_ptr._expose`
    /// returns (`lltype.py` `SomePtr.getattr`). The item pointer is
    /// raw, so that is `SomePtr` of the key struct. A scalar field
    /// stays an integer. A declared-GC class-root field is `OBJECTPTR`
    /// internally and stays `SomePtr(OBJECTPTR)`. `SomeInteriorPtr.getattr`
    /// exposes the same key as `SomeInteriorPtr`
    /// (`_interior_ptr._expose`).
    #[test]
    fn gcarray_item_inlined_by_value_key_getattr_is_instance() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        use crate::translator::rtyper::rclass::OBJECTPTR;
        use std::rc::Rc;

        let root_name = "owner::GcClass";
        let key_name = "host::TwoFieldKey";
        let mut reg = crate::front::StructFieldRegistry::default();
        let root_id = majit_ir::descr::StructId::from_canonical(root_name);
        reg.class_identity.insert(
            root_name.to_string(),
            Some(crate::front::semantic::ClassIdentity {
                id: root_id,
                spelling: root_name.to_string(),
                layout_kind: crate::front::semantic::LayoutKind::ObjectHeaded,
            }),
        );
        reg.note_declared_gc_name(root_name);
        reg.fields.insert(
            root_name.to_string(),
            vec![("w_class".to_string(), format!("*mut {root_name}"))],
        );
        let key_id = majit_ir::descr::StructId::from_canonical(key_name);
        reg.class_identity.insert(
            key_name.to_string(),
            Some(crate::front::semantic::ClassIdentity {
                id: key_id,
                spelling: key_name.to_string(),
                layout_kind: crate::front::semantic::LayoutKind::ObjectHeaded,
            }),
        );
        reg.fields.insert(
            key_name.to_string(),
            vec![
                ("hash".to_string(), "i64".to_string()),
                ("obj".to_string(), "i64".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::Entry".to_string(),
            vec![
                ("key".to_string(), key_name.to_string()),
                ("count".to_string(), "i64".to_string()),
                ("value".to_string(), format!("*mut {root_name}")),
            ],
        );
        note_entry_item_wrapper(&mut reg);
        let reg = Rc::new(reg);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::clone(&reg));
        let _pos = bk.at_position(None);

        let item = format!("storage::Entry<{key_name},*mut {root_name}>");
        let ptr_ty = crate::front::mir::gcarray_item_struct_ptr_lltype(reg.as_ref(), &item)
            .expect("item pointer");
        let LowLevelType::Ptr(built) = ptr_ty else {
            panic!("item pointer is Ptr");
        };
        let item_struct = match &built.TO {
            PtrTarget::Struct(st) => st.clone(),
            other => panic!("item pointer targets a Struct, got {other:?}"),
        };
        let key_field = item_struct
            .getattr_field_type("key")
            .expect("inlined key field");
        let LowLevelType::Struct(key_st) = &key_field else {
            panic!("two-field key stays an inlined Struct, got {key_field:?}");
        };
        assert_eq!(key_st._name, key_name);
        assert_eq!(
            item_struct.getattr_field_type("value"),
            Some(OBJECTPTR.clone()),
            "declared-GC class-root value is OBJECTPTR"
        );
        let entry = SomePtr::new(*built);
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };
        let got_key = entry.getattr(&attr("key")).unwrap();
        let SomeValue::Ptr(key_ptr) = &got_key else {
            panic!("inlined key must read as SomePtr of the sub-struct, got {got_key:?}");
        };
        match &key_ptr.ll_ptrtype.TO {
            PtrTarget::Struct(st) => assert_eq!(st._name, key_name),
            other => panic!("sub-struct pointer must target the key Struct, got {other:?}"),
        }

        let count = entry.getattr(&attr("count")).unwrap();
        assert!(
            matches!(count, SomeValue::Integer(_)),
            "scalar field stays an integer, got {count:?}"
        );

        assert_item_objectptr(&entry.getattr(&attr("value")).unwrap());

        let interior = SomeInteriorPtr::new(lltype::InteriorPtr {
            PARENTTYPE: Box::new(LowLevelType::Struct(Box::new(item_struct.clone()))),
            TO: Box::new(LowLevelType::Struct(Box::new(item_struct))),
            offsets: vec![],
        });
        let got_interior_key = interior.getattr(&attr("key")).unwrap();
        let SomeValue::InteriorPtr(key_interior) = &got_interior_key else {
            panic!("interior inlined key must read as SomeInteriorPtr, got {got_interior_key:?}");
        };
        match key_interior.ll_ptrtype.TO.as_ref() {
            LowLevelType::Struct(st) => assert_eq!(st._name, key_name),
            other => panic!("interior sub-struct must target the key Struct, got {other:?}"),
        }
        let interior_count = interior.getattr(&attr("count")).unwrap();
        assert!(
            matches!(interior_count, SomeValue::Integer(_)),
            "interior scalar field stays an integer, got {interior_count:?}"
        );
        assert_item_objectptr(&interior.getattr(&attr("value")).unwrap());
    }

    /// Offset-0 inlined struct (`lltype.py` `Struct._first_struct`):
    /// the pointer leaf's lltype is `OBJECTPTR`. `SomePtr.getattr` of the
    /// parent is `SomePtr(OBJECTPTR)` for an item and for a non-item shell.
    /// A `SomeInstance` store fails `annotation_to_lltype`. The scalar
    /// `hash` leaf stays `SomeInteger` and accepts an integer.
    #[test]
    fn gcarray_item_offset0_inlined_pointer_leaf_stays_someptr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::classdesc::ClassDef;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::rclass::OBJECTPTR;
        use std::rc::Rc;

        let root_name = "owner::GcClass";
        let key_name = "host::TwoFieldKey";
        let mut reg = crate::front::StructFieldRegistry::default();
        let root_id = majit_ir::descr::StructId::from_canonical(root_name);
        reg.class_identity.insert(
            root_name.to_string(),
            Some(crate::front::semantic::ClassIdentity {
                id: root_id,
                spelling: root_name.to_string(),
                layout_kind: crate::front::semantic::LayoutKind::ObjectHeaded,
            }),
        );
        reg.note_declared_gc_name(root_name);
        reg.fields.insert(
            root_name.to_string(),
            vec![("w_class".to_string(), format!("*mut {root_name}"))],
        );
        reg.fields.insert(
            key_name.to_string(),
            vec![
                ("hash".to_string(), "i64".to_string()),
                ("obj".to_string(), format!("*mut {root_name}")),
            ],
        );
        reg.fields.insert(
            "storage::Entry".to_string(),
            vec![
                ("key".to_string(), key_name.to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), "i64".to_string()),
                ("f_hash".to_string(), "u64".to_string()),
            ],
        );
        reg.fields.insert(
            "host::Shell".to_string(),
            vec![
                ("key".to_string(), key_name.to_string()),
                ("extra".to_string(), "i64".to_string()),
            ],
        );
        note_entry_item_wrapper(&mut reg);
        let reg = Rc::new(reg);
        let bk = Rc::new(Bookkeeper::new());
        bk.set_struct_fields(Rc::clone(&reg));
        let _pos = bk.at_position(None);

        let item = format!("storage::Entry<{key_name},i64>");
        let ptr_ty = crate::front::mir::gcarray_item_struct_ptr_lltype(reg.as_ref(), &item)
            .expect("item pointer");
        let LowLevelType::Ptr(built) = ptr_ty else {
            panic!("item pointer is Ptr");
        };
        let lltype::PtrTarget::Struct(item_st) = &built.TO else {
            panic!("item pointer targets a Struct, got {:?}", built.TO);
        };
        assert!(
            item_st.getattr_field_type("obj").is_none(),
            "the pointer leaf is not a direct item field"
        );
        let key_field = item_st.getattr_field_type("key").expect("inlined key");
        let LowLevelType::Struct(key_st) = &key_field else {
            panic!("two-field key stays an inlined Struct, got {key_field:?}");
        };
        assert_eq!(
            key_st.getattr_field_type("obj"),
            Some(OBJECTPTR.clone()),
            "declared-GC pointer leaf is OBJECTPTR"
        );
        let entry = SomePtr::new(*built);
        let attr = |name: &str| {
            crate::annotator::bookkeeper::immutablevalue(&ConstValue::byte_str(name)).unwrap()
        };
        assert_item_objectptr(&entry.getattr(&attr("obj")).unwrap());
        let root = bk
            .getuniqueclassdef_for_struct_root(root_name)
            .expect("class root");
        let hash = entry.getattr(&attr("hash")).unwrap();
        assert!(
            matches!(hash, SomeValue::Integer(_)),
            "offset-0 scalar leaf stays an integer, got {hash:?}"
        );
        entry
            .setattr(
                &attr("hash"),
                &SomeValue::Integer(SomeInteger::new(false, false)),
            )
            .expect("store an integer into the scalar leaf");

        let same = SomeValue::Instance(SomeInstance::new(
            Some(Rc::clone(&root)),
            true,
            std::collections::BTreeMap::new(),
        ));
        assert_no_lltype(&entry.setattr(&attr("obj"), &same).unwrap_err());
        let sub = ClassDef::new_standalone("owner::Sub", Some(&root));
        let sub_value = SomeValue::Instance(SomeInstance::new(
            Some(sub),
            true,
            std::collections::BTreeMap::new(),
        ));
        assert_no_lltype(&entry.setattr(&attr("obj"), &sub_value).unwrap_err());
        let other = bk
            .getuniqueclassdef_for_struct_root("owner::Other")
            .expect("unrelated class");
        let other_value = SomeValue::Instance(SomeInstance::new(
            Some(other),
            true,
            std::collections::BTreeMap::new(),
        ));
        assert_no_lltype(&entry.setattr(&attr("obj"), &other_value).unwrap_err());

        let shell_ty =
            crate::front::mir::gcarray_item_struct_ptr_lltype(reg.as_ref(), "host::Shell")
                .expect("non-item shell pointer");
        let LowLevelType::Ptr(shell_built) = shell_ty else {
            panic!("shell pointer is Ptr");
        };
        let shell = SomePtr::new(*shell_built);
        assert_item_objectptr(&shell.getattr(&attr("obj")).unwrap());
        assert_no_lltype(&shell.setattr(&attr("obj"), &same).unwrap_err());
    }

    fn attr_name(name: &str) -> SomeValue {
        let mut s = crate::annotator::model::SomeString::new(false, false);
        s.inner.base.const_box = Some(Constant::new(ConstValue::byte_str(name)));
        SomeValue::String(s)
    }

    /// `RDict::mark_deleted` of ObjectKey writes `dummy.hash` through
    /// the flattened leaf `key.hash` (`heaptracker.py` `all_fielddescrs`).
    #[test]
    fn setattr_dotted_inlined_objectkey_hash_is_int() {
        use crate::annotator::model::SomeInteger;

        let object_key = lltype::Struct::registry_fields(
            "ObjectKey",
            vec![
                ("hash".into(), lltype::LowLevelType::Signed),
                ("obj".into(), (*lltype::GCREF).clone()),
            ],
            lltype::GcKind::Raw,
        );
        let entry = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::registry_fields(
                "rordereddict_entries::Entry<ObjectKey,*mut PyObject>",
                vec![
                    (
                        "key".into(),
                        lltype::LowLevelType::Struct(Box::new(object_key)),
                    ),
                    ("value".into(), (*lltype::GCREF).clone()),
                    ("f_valid".into(), lltype::LowLevelType::Bool),
                ],
                lltype::GcKind::Raw,
            )),
        });
        let s_hash = SomeValue::Integer(SomeInteger::new(false, false));
        entry
            .setattr(&attr_name("key.hash"), &s_hash)
            .expect("setattr key.hash of Signed");
        let s_obj = SomeValue::Instance(SomeInstance::new(
            None,
            true,
            std::collections::BTreeMap::new(),
        ));
        entry
            .setattr(&attr_name("key.obj"), &s_obj)
            .expect("setattr key.obj of Instance");
        let got = entry
            .getattr(&attr_name("key.hash"))
            .expect("getattr key.hash");
        assert!(
            matches!(got, SomeValue::Integer(_)),
            "getattr key.hash is Integer, got {got:?}"
        );
    }

    #[test]
    fn setattr_dotted_leaf_rejects_mismatched_lltype() {
        let object_key = lltype::Struct::registry_fields(
            "ObjectKey",
            vec![
                ("hash".into(), lltype::LowLevelType::Signed),
                ("obj".into(), (*lltype::GCREF).clone()),
            ],
            lltype::GcKind::Raw,
        );
        let entry = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::registry_fields(
                "rordereddict_entries::Entry<ObjectKey,*mut PyObject>",
                vec![
                    (
                        "key".into(),
                        lltype::LowLevelType::Struct(Box::new(object_key)),
                    ),
                    ("value".into(), (*lltype::GCREF).clone()),
                    ("f_valid".into(), lltype::LowLevelType::Bool),
                ],
                lltype::GcKind::Raw,
            )),
        });
        let s_ptr = lltype_to_annotation((*lltype::GCREF).clone());
        assert!(
            entry.setattr(&attr_name("key.hash"), &s_ptr).is_err(),
            "setattr key.hash of GCREF Ptr is rejected"
        );
    }

    /// `IdentityKey` is `repr(transparent)` over `PyObjectRef`.
    /// `mark_deleted` stores `dummy()` (Instance(PyObject)) onto `key`.
    #[test]
    fn setattr_identity_key_instance_onto_transparent_wrapper() {
        let identity_key = lltype::Struct::registry_fields(
            "identitydict::IdentityKey",
            vec![("__pos_0".into(), (*lltype::GCREF).clone())],
            lltype::GcKind::Raw,
        );
        let entry = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::registry_fields(
                "rordereddict_entries::Entry<IdentityKey,*mut PyObject>",
                vec![
                    (
                        "key".into(),
                        lltype::LowLevelType::Struct(Box::new(identity_key)),
                    ),
                    ("value".into(), (*lltype::GCREF).clone()),
                ],
                lltype::GcKind::Raw,
            )),
        });
        let s_key = SomeValue::Instance(SomeInstance::new(
            None,
            true,
            std::collections::BTreeMap::new(),
        ));
        entry
            .setattr(&attr_name("key"), &s_key)
            .expect("setattr IdentityKey of Instance(PyObject)");
    }

    /// `StrKey` dummy writes the inner STR through `key.__pos_0`.
    #[test]
    fn setattr_dotted_strkey_pos0_getattr_is_someptr() {
        use crate::annotator::model::SomeString;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

        let str_key = lltype::Struct::registry_fields(
            "celldict::StrKey",
            vec![("__pos_0".into(), STRPTR.clone())],
            lltype::GcKind::Raw,
        );
        let entry = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::registry_fields(
                "rordereddict_entries::Entry<StrKey,*mut PyObject>",
                vec![(
                    "key".into(),
                    lltype::LowLevelType::Struct(Box::new(str_key)),
                )],
                lltype::GcKind::Raw,
            )),
        });
        let s_str = SomeValue::String(SomeString::new(true, true));
        entry
            .setattr(&attr_name("key.__pos_0"), &s_str)
            .expect("setattr key.__pos_0 of SomeString");
        let SomeValue::Ptr(got) = entry
            .getattr(&attr_name("key.__pos_0"))
            .expect("getattr key.__pos_0")
        else {
            panic!("getattr key.__pos_0 stays SomePtr (`llannotation.py` `SomePtr.getattr`)");
        };
        assert_eq!(lltype::LowLevelType::from(got.ll_ptrtype), *STRPTR);
    }

    /// Production intern of `StrKey(*mut Utf8Str)` is the payload word
    /// on `Entry.key`, while MIR flatten still writes `key.__pos_0`.
    #[test]
    fn setattr_dotted_strkey_pos0_on_payload_word() {
        use crate::annotator::model::SomeString;
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

        let entry = SomePtr::new(lltype::Ptr {
            TO: lltype::PtrTarget::Struct(lltype::Struct::registry_fields(
                "rordereddict_entries::Entry<StrKey,*mut PyObject>",
                vec![("key".into(), STRPTR.clone())],
                lltype::GcKind::Raw,
            )),
        });
        let s_str = SomeValue::String(SomeString::new(true, true));
        entry
            .setattr(&attr_name("key.__pos_0"), &s_str)
            .expect("setattr key.__pos_0 onto payload-word key");
    }

    #[test]
    fn rustvec_getattr_value_is_identity() {
        // `emit_gc_mut_ref_field_read` getattr of `value` on a
        // `&mut Vec<T>` interned as the payload `SomeRustVec`
        // (`Bookkeeper::project_rust_vec`). Identity is that intern.
        use crate::annotator::model::SomeString;
        use crate::flowspace::model::{ConstValue, Constant};

        let s_vec = SomeRustVec::for_kind(majit_ir::rvec::VecItemKind::Ref);
        let mut s_attr = SomeString::new(false, false);
        s_attr.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("value")));
        let got = s_vec
            .getattr(&SomeValue::String(s_attr))
            .expect("getattr value on SomeRustVec");
        assert!(
            matches!(got, SomeValue::RustVec(_)),
            "getattr value is identity SomeRustVec, got {got:?}"
        );
    }
}
