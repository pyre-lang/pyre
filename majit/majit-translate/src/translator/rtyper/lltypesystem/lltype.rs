//! RPython `rpython/rtyper/lltypesystem/lltype.py`.
#![allow(non_camel_case_types, non_snake_case)]
//!
//! Currently ports two surfaces:
//! * Function-pointer surface consumed by `translator/simplify.py:get_graph`:
//!   [`_ptr`], [`_func`], [`FuncType`], [`functionptr`], [`getfunctionptr`],
//!   [`_getconcretetype`].
//! * [`LowLevelType`] primitive enum consumed by `rmodel.py`'s
//!   `Repr.lowleveltype` attribute and by `inputconst(reqtype, value)`.
//!   The Rust adaptation collapses upstream's class hierarchy
//!   (`LowLevelType` → `Primitive` / `Number` / `Ptr` / `Struct` / `Array`
//!   at `lltype.py,...`) into an enum so `Repr`
//!   implementations can pattern-match on kind without Rust trait-object
//!   downcasts. The three variants currently populated (`Void`, `Bool`,
//!   `Signed`, `Float`, `Char`, `UniChar`, `Unsigned`, `SingleFloat`,
//!   `LongFloat`, `SignedLongLong`, `UnsignedLongLong`, `Ptr`) cover every
//!   type used by `rpbc.py FunctionRepr` / `rclass.py InstanceRepr` /
//!   `FunctionReprBase.call` — additional container kinds (`Struct`,
//!   `Array`, `ForwardReference`) are not yet populated.

use parking_lot::Mutex;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};
use std::thread::ThreadId;

use crate::annotator::model::{KnownType, RIntClass};
use crate::flowspace::model::{
    ConcretetypePlaceholder, ConstValue, FunctionGraph, GraphKey, GraphRef, Hlvalue,
};
use crate::rlib::rarithmetic::{
    RIntValue, mask_bigint, normalizedinttype, r_longlong, rint_new, rint_value,
    signed_int_overflow_message,
};
use crate::tool::leakfinder;
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::rffi;
use crate::translator::rtyper::rclass::{FieldListAccessor, ImmutableRanking};
use malachite_bigint::BigInt;

thread_local! {
    /// RPython `_ptr._become()` mutates the pointer object in place so
    /// every alias starts resolving to the real target. Rust `_ptr`
    /// values are plain cloned structs, so the narrow annlowlevel port
    /// records the post-`_become` target by pointer identity here and
    /// routes read-side operations through the redirect.
    static PTR_BECOME_TARGETS: RefCell<HashMap<u64, _ptr>> = RefCell::new(HashMap::new());

    /// `TLS.seeing` of `saferecursive`: the calls that are running.
    static TLS_SEEING: RefCell<Vec<(&'static str, u64)>> = const { RefCell::new(Vec::new()) };

    /// `TLS.seeing_eq` of `safe_equal`: the pairs that are being compared.
    static TLS_SEEING_EQ: RefCell<HashSet<(u64, u64)>> = RefCell::new(HashSet::new());
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DelayedPointer;

/// RPython `class State(object)` (`lltype.py`) backing the module-level
/// recursion guard state.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct State;

/// RPython `class _uninitialized(object)` (`lltype.py`) sentinel for
/// uninitialized low-level memory.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct _uninitialized {
    pub TYPE: LowLevelType,
}

/// RPython `NFOUND = object()` (`lltype.py`) sentinel.
pub static NFOUND: LazyLock<&'static str> = LazyLock::new(|| "NFOUND");

/// RPython `Typedef(LowLevelType)` (`lltype.py`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Typedef {
    pub OF: LowLevelType,
    pub c_name: Option<String>,
}

impl Typedef {
    pub fn new(OF: LowLevelType, c_name: Option<String>) -> Self {
        Typedef { OF, c_name }
    }
}

/// RPython `STRUCT_BY_FLAVOR` (`lltype.py`).
///
/// Upstream uses a dict keyed by allocation flavor. Keep the same shape
/// instead of routing through a Rust enum table.
pub static STRUCT_BY_FLAVOR: LazyLock<HashMap<&'static str, &'static str>> =
    LazyLock::new(|| HashMap::from([("raw", "Struct"), ("gc", "GcStruct")]));

/// RPython `FORWARDREF_BY_FLAVOR` (`lltype.py`).
///
/// Upstream uses a dict keyed by allocation flavor. Keep the same dict-like
/// surface for line-by-line ports that look up the constructor by flavor.
pub static FORWARDREF_BY_FLAVOR: LazyLock<HashMap<&'static str, &'static str>> =
    LazyLock::new(|| {
        HashMap::from([
            ("raw", "ForwardReference"),
            ("gc", "GcForwardReference"),
            ("prebuilt", "FuncForwardReference"),
        ])
    });

/// RPython `class Number(Primitive)` (`lltype.py`) for a `build_int` class
/// other than the predefined `Signed` / `Unsigned` / longlong singletons:
/// `rffi.UCHAR`, `USHORT`, `UINT`, ...
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Number {
    pub _name: String,
    pub _type: RIntClass,
}

impl Number {
    /// RPython `Number.normalized` (`lltype.py`):
    /// `return build_number(None, normalizedinttype(self._type))`.
    pub fn normalized(&self) -> LowLevelType {
        build_normalized_number(KnownType::RInt(self._type))
    }
}

/// RPython `_numbertypes` (`lltype.py`): keyed by the Python integer
/// class (`int`, `r_uint`, a `build_int` class, …). Seeded with the
/// predefined Number singletons; `build_number` inserts further
/// `LowLevelType::Number` entries.
fn seed_numbertypes() -> HashMap<KnownType, LowLevelType> {
    let mut map = HashMap::from([
        (KnownType::Int, LowLevelType::Signed),
        // `_numbertypes[r_int] = _numbertypes[int]` (`lltype.py`):
        // `r_int` shares the Signed low-level type with builtin `int`.
        (KnownType::Rint, LowLevelType::Signed),
        (KnownType::Ruint, LowLevelType::Unsigned),
        (KnownType::LongLongLong, LowLevelType::SignedLongLongLong),
        (KnownType::ULongLongLong, LowLevelType::UnsignedLongLongLong),
    ]);
    // `if r_longlong is not r_int` (`lltype.py`): seed a distinct
    // `Number("SignedLongLong", r_longlong, …)`. On a 64-bit word
    // `r_longlong is r_int`, so `SignedLongLong = build_number(
    // "SignedLongLong", r_longlong)` is `Signed`. The Rust
    // `KnownType::LongLong` variant of that same class maps to
    // `Signed` too; likewise `ULongLong` → `Unsigned`.
    if r_longlong() != KnownType::Rint {
        map.insert(KnownType::LongLong, LowLevelType::SignedLongLong);
        map.insert(KnownType::ULongLong, LowLevelType::UnsignedLongLong);
    } else {
        map.insert(KnownType::LongLong, LowLevelType::Signed);
        map.insert(KnownType::ULongLong, LowLevelType::Unsigned);
    }
    map
}

#[allow(non_upper_case_globals)]
pub static _numbertypes: LazyLock<Mutex<HashMap<KnownType, LowLevelType>>> =
    LazyLock::new(|| Mutex::new(seed_numbertypes()));

/// RPython `SignedLongLong = build_number("SignedLongLong", r_longlong)`
/// (`lltype.py`). `if r_longlong is not r_int` is the only seed of a
/// distinct Number; on a 64-bit word this is `Signed`.
pub fn signed_long_long() -> LowLevelType {
    signed_long_long_for(crate::layout::target_signed_size())
}

/// `scalar_lltype_for(_, signed_size)` pattern: a 4-byte Signed word
/// keeps a distinct `SignedLongLong`.
pub fn signed_long_long_for(signed_size: usize) -> LowLevelType {
    if signed_size == 8 {
        LowLevelType::Signed
    } else {
        LowLevelType::SignedLongLong
    }
}

/// RPython `UnsignedLongLong = build_number("UnsignedLongLong", r_ulonglong)`
/// (`lltype.py`). On a 64-bit word `r_ulonglong is r_uint`, so this is
/// `Unsigned`.
pub fn unsigned_long_long() -> LowLevelType {
    unsigned_long_long_for(crate::layout::target_signed_size())
}

/// `scalar_lltype_for(_, signed_size)` pattern: a 4-byte Signed word
/// keeps a distinct `UnsignedLongLong`.
pub fn unsigned_long_long_for(signed_size: usize) -> LowLevelType {
    if signed_size == 8 {
        LowLevelType::Unsigned
    } else {
        LowLevelType::UnsignedLongLong
    }
}

/// RPython `_to_primitive` (`lltype.py`): low-level primitive token
/// name to the conversion routine name used by `cast_primitive`.
#[allow(non_upper_case_globals)]
pub static _to_primitive: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    HashMap::from([
        ("Char", "chr"),
        ("UniChar", "unichr"),
        ("Float", "float"),
        ("Signed", "int"),
        ("Unsigned", "r_uint"),
        ("SignedLongLong", "r_longlong"),
        ("SignedLongLongLong", "r_longlonglong"),
        ("UnsignedLongLong", "r_ulonglong"),
        ("UnsignedLongLongLong", "r_ulonglonglong"),
    ])
});

/// The `uninitialized_ok` argument of `_array.getitem` (`lltype.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UninitializedOk {
    False,
    True,
    /// `uninitialized_ok=2`: the extra item past the end of an
    /// `extra_item_after_alloc` array reads as uninitialized too.
    ExtraItem,
}

/// RPython `UninitializedMemoryAccess` (`lltype.py`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UninitializedMemoryAccess;

impl std::fmt::Display for UninitializedMemoryAccess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UninitializedMemoryAccess")
    }
}

/// The `initialization` argument of `LowLevelType._allocate` and of the
/// container constructors (`lltype.py`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Initialization {
    /// `'raw'`: every primitive and pointer cell is uninitialized.
    Raw,
    /// `'malloc'`: as `'raw'`, but GC pointers are null.
    Malloc,
    /// `'example'`: every cell holds its `_defl()`.
    Example,
}

/// RPython `_ptrEntry(ExtRegistryEntry)` (`lltype.py`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct _ptrEntry;

/// RPython `staticAdtMethod` (`lltype.py`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct staticAdtMethod<T> {
    pub obj: T,
}

impl<T> staticAdtMethod<T> {
    pub fn new(obj: T) -> Self {
        staticAdtMethod { obj }
    }

    pub fn get(&self) -> &T {
        &self.obj
    }
}

fn deferred(name: &str) -> TyperError {
    TyperError::missing_rtype_operation(format!(
        "lltypesystem.lltype.{name} — lltype helper deferred"
    ))
}

pub fn constPtr() -> Result<(), TyperError> {
    Err(deferred("constPtr"))
}

/// RPython `ann_typeOf(s_val)` (`lltype.py`).
pub fn ann_typeOf(
    bk: &Rc<crate::annotator::bookkeeper::Bookkeeper>,
    args_s: &[Option<crate::annotator::model::SomeValue>],
    kwds: &HashMap<String, Option<crate::annotator::model::SomeValue>>,
) -> Result<crate::annotator::model::SomeValue, crate::annotator::model::AnnotatorError> {
    let (([Some(s_val)], None) | ([], Some(Some(s_val)))) = (args_s, kwds.get("s_val")) else {
        use crate::annotator::model::AnnotatorError;
        return Err(AnnotatorError::new("ann_typeOf: expected (s_val)"));
    };
    let lltype = crate::translator::rtyper::llannotation::annotation_to_lltype(
        s_val,
        Some("in typeOf(): "),
    )?;
    bk.immutablevalue(&ConstValue::LowLevelType(Box::new(lltype)))
}

pub fn ann_cast_primitive() -> Result<(), TyperError> {
    Err(deferred("ann_cast_primitive"))
}

/// RPython `lltype._castdepth(outside, inside)` — signed parent-chain
/// distance used by `jtransform.py Transformer._is_rclass_instance`.
pub fn _castdepth(outside: &Struct, inside: &Struct) -> i32 {
    castdepth(outside, inside)
}

pub fn ann_cast_pointer() -> Result<(), TyperError> {
    Err(deferred("ann_cast_pointer"))
}

pub fn ann_cast_opaque_ptr() -> Result<(), TyperError> {
    Err(deferred("ann_cast_opaque_ptr"))
}

pub fn ann_length_of_simple_gcarray_from_opaque() -> Result<(), TyperError> {
    Err(deferred("ann_length_of_simple_gcarray_from_opaque"))
}

pub fn ann_direct_fieldptr() -> Result<(), TyperError> {
    Err(deferred("ann_direct_fieldptr"))
}

pub fn ann_direct_arrayitems() -> Result<(), TyperError> {
    Err(deferred("ann_direct_arrayitems"))
}

pub fn ann_direct_ptradd() -> Result<(), TyperError> {
    Err(deferred("ann_direct_ptradd"))
}

pub fn _struct_variety() -> Result<(), TyperError> {
    Err(deferred("_struct_variety"))
}

pub fn _get_empty_instance_of_struct_variety() -> Result<(), TyperError> {
    Err(deferred("_get_empty_instance_of_struct_variety"))
}

/// RPython `ann_malloc(s_T, s_n=None, s_flavor=None, s_immortal=None,
/// s_zero=None, s_track_allocation=None, s_add_memory_pressure=None,
/// s_nonmovable=None)` (`lltype.py`).
#[expect(non_snake_case, reason = "`s_T` is the upstream parameter name")]
pub fn ann_malloc(
    _bk: &Rc<crate::annotator::bookkeeper::Bookkeeper>,
    args_s: &[Option<crate::annotator::model::SomeValue>],
    kwds: &HashMap<String, Option<crate::annotator::model::SomeValue>>,
) -> Result<crate::annotator::model::SomeValue, crate::annotator::model::AnnotatorError> {
    use crate::annotator::model::{AnnotatorError, SomeObjectTrait, SomeValue};

    // Python's signature binding.
    const NAMES: [&str; 8] = [
        "s_T",
        "s_n",
        "s_flavor",
        "s_immortal",
        "s_zero",
        "s_track_allocation",
        "s_add_memory_pressure",
        "s_nonmovable",
    ];
    if args_s.len() > NAMES.len() {
        return Err(AnnotatorError::new(format!(
            "ann_malloc() takes at most {} arguments ({} given)",
            NAMES.len(),
            args_s.len()
        )));
    }
    let mut bound: [Option<&SomeValue>; 8] = [None; 8];
    for (index, name) in NAMES.into_iter().enumerate() {
        bound[index] = match (args_s.get(index), kwds.get(name)) {
            (Some(_), Some(_)) => {
                return Err(AnnotatorError::new(format!(
                    "ann_malloc() got multiple values for keyword argument {name:?}"
                )));
            }
            (Some(s), None) | (None, Some(s)) => s.as_ref(),
            (None, None) => None,
        };
    }
    let [
        s_T,
        s_n,
        s_flavor,
        _s_immortal,
        s_zero,
        s_track_allocation,
        s_add_memory_pressure,
        s_nonmovable,
    ] = bound;
    if s_n.is_some_and(|s_n| !matches!(s_n, SomeValue::Integer(_))) {
        return Err(AnnotatorError::new("ann_malloc: n is not an integer"));
    }
    let assert_constant = |s: Option<&SomeValue>, name: &str| match s {
        Some(s) if !s.is_constant() => Err(AnnotatorError::new(format!(
            "ann_malloc: {name} is not constant"
        ))),
        _ => Ok(()),
    };
    let Some(ConstValue::LowLevelType(t)) = s_T.and_then(SomeValue::const_) else {
        return Err(AnnotatorError::new(
            "ann_malloc: T is not a constant LowLevelType",
        ));
    };
    assert_constant(s_zero, "s_zero")?;
    if s_flavor.is_some() {
        assert_constant(s_flavor, "s_flavor")?;
        assert_constant(s_track_allocation, "s_track_allocation")?;
        assert_constant(s_add_memory_pressure, "s_add_memory_pressure")?;
        assert_constant(s_nonmovable, "s_nonmovable")?;
    }
    let ptrtype = if s_flavor.is_none() {
        let p = malloc((**t).clone(), s_n.map(|_| 1), MallocFlavor::Gc, false)
            .map_err(AnnotatorError::new)?;
        typeOf(&p)
    } else {
        Ptr::from_container_type((**t).clone()).map_err(AnnotatorError::new)?
    };
    Ok(SomeValue::Ptr(SomePtr::new(ptrtype)))
}

pub fn ann_free() -> Result<(), TyperError> {
    Err(deferred("ann_free"))
}

pub fn render_immortal() -> Result<(), TyperError> {
    Err(deferred("render_immortal"))
}

pub fn ann_render_immortal() -> Result<(), TyperError> {
    Err(deferred("ann_render_immortal"))
}

pub fn _make_scoped_allocator() -> Result<(), TyperError> {
    Err(deferred("_make_scoped_allocator"))
}

pub fn scoped_alloc() -> Result<(), TyperError> {
    Err(deferred("scoped_alloc"))
}

pub fn ann_nullptr() -> Result<(), TyperError> {
    Err(deferred("ann_nullptr"))
}

pub fn ann_cast_ptr_to_int() -> Result<(), TyperError> {
    Err(deferred("ann_cast_ptr_to_int"))
}

pub fn ann_cast_int_to_ptr() -> Result<(), TyperError> {
    Err(deferred("ann_cast_int_to_ptr"))
}

pub fn ann_getRuntimeTypeInfo() -> Result<(), TyperError> {
    Err(deferred("ann_getRuntimeTypeInfo"))
}

pub fn ann_runtime_type_info() -> Result<(), TyperError> {
    Err(deferred("ann_runtime_type_info"))
}

pub fn ann_identityhash() -> Result<(), TyperError> {
    Err(deferred("ann_identityhash"))
}

pub fn typeMethod<F>(func: F) -> F {
    func
}

pub fn dissect_ll_instance() -> Result<(), TyperError> {
    Err(deferred("dissect_ll_instance"))
}

/// RPython `frozendict` (`lltype.py`): a dict whose hash is
/// computed from sorted items. This keeps `_flds` / `_adtmeths` /
/// `_hints` order-insensitive for equality and hashing while `_names`
/// carries the explicit field order, as in upstream `Struct.__init__`.
#[derive(Clone, Debug)]
pub struct frozendict<V> {
    items: Arc<[(String, V)]>,
}

impl<V> frozendict<V> {
    pub fn new(items: Vec<(String, V)>) -> Self {
        let mut seen: Vec<String> = Vec::with_capacity(items.len());
        for (key, _) in &items {
            if seen.iter().any(|existing| existing == key) {
                panic!("frozendict duplicate key {:?}", key);
            }
            seen.push(key.clone());
        }
        frozendict {
            items: items.into(),
        }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn get(&self, key: &str) -> Option<&V> {
        self.items
            .iter()
            .find(|(existing, _)| existing == key)
            .map(|(_, value)| value)
    }

    pub fn first(&self) -> Option<(&String, &V)> {
        self.items.first().map(|(key, value)| (key, value))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        self.items.iter().map(|(key, value)| (key, value))
    }

    pub fn to_vec(&self) -> Vec<(String, V)>
    where
        V: Clone,
    {
        self.items.to_vec()
    }
}

impl<V> From<Vec<(String, V)>> for frozendict<V> {
    fn from(value: Vec<(String, V)>) -> Self {
        frozendict::new(value)
    }
}

impl<'a, V> IntoIterator for &'a frozendict<V> {
    type Item = (&'a String, &'a V);
    type IntoIter =
        std::iter::Map<std::slice::Iter<'a, (String, V)>, fn(&(String, V)) -> (&String, &V)>;

    fn into_iter(self) -> Self::IntoIter {
        fn as_refs<V>((key, value): &(String, V)) -> (&String, &V) {
            (key, value)
        }
        self.items.iter().map(as_refs::<V>)
    }
}

impl<V: PartialEq> PartialEq for frozendict<V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self.items.iter().all(|(key, value)| {
                other
                    .get(key)
                    .is_some_and(|other_value| other_value == value)
            })
    }
}

impl<V: Eq> Eq for frozendict<V> {}

impl<V: Hash> Hash for frozendict<V> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut items: Vec<(&String, &V)> = self.iter().collect();
        items.sort_by_key(|(left_key, _)| *left_key);
        items.len().hash(state);
        for (key, value) in items {
            key.hash(state);
            value.hash(state);
        }
    }
}

/// RPython `lltype.Void` singleton surface. Pure re-export of the enum
/// variant so `rmodel.rs` / `rpbc.rs` / `rclass.rs` ports can mirror
/// upstream `from rpython.rtyper.lltypesystem.lltype import Void` reads.
pub const VOID: LowLevelType = LowLevelType::Void;
/// RPython `lltype.Bool` singleton surface.
pub const BOOL: LowLevelType = LowLevelType::Bool;
/// RPython `lltype.Signed` singleton surface.
pub const SIGNED: LowLevelType = LowLevelType::Signed;
/// RPython `lltype.Float` singleton surface.
pub const FLOAT: LowLevelType = LowLevelType::Float;
/// RPython `lltype.Char` singleton surface.
pub const CHAR: LowLevelType = LowLevelType::Char;
/// RPython `lltype.UniChar` singleton surface.
pub const UNICHAR: LowLevelType = LowLevelType::UniChar;

impl LowLevelType {
    /// RPython `isinstance(self, Primitive)` — true for the scalar
    /// types Number / Bool / Float / Char / UniChar / Void / Address
    /// (`llmemory.py` `Address = lltype.Primitive("Address", NULL)`).
    /// `Ptr` is NOT a Primitive in upstream's class hierarchy.
    pub fn is_primitive(&self) -> bool {
        matches!(
            self,
            LowLevelType::Void
                | LowLevelType::Signed
                | LowLevelType::Unsigned
                | LowLevelType::SignedLongLong
                | LowLevelType::SignedLongLongLong
                | LowLevelType::UnsignedLongLong
                | LowLevelType::UnsignedLongLongLong
                | LowLevelType::Bool
                | LowLevelType::Float
                | LowLevelType::SingleFloat
                | LowLevelType::LongFloat
                | LowLevelType::Char
                | LowLevelType::UniChar
                | LowLevelType::Address
                | LowLevelType::Number(_)
        )
    }

    /// RPython `isinstance(self, Number)` — the `build_number` primitives.
    pub fn is_number(&self) -> bool {
        matches!(
            self,
            LowLevelType::Signed
                | LowLevelType::Unsigned
                | LowLevelType::SignedLongLong
                | LowLevelType::SignedLongLongLong
                | LowLevelType::UnsignedLongLong
                | LowLevelType::UnsignedLongLongLong
                | LowLevelType::Number(_)
        )
    }

    /// RPython `Number._type` (`lltype.py`): the rarithmetic class this
    /// Number wraps. Signed / Unsigned / longlong singletons are Number
    /// instances upstream.
    fn number_rclass(&self) -> KnownType {
        match self {
            LowLevelType::Signed => KnownType::Int,
            LowLevelType::Unsigned => KnownType::Ruint,
            LowLevelType::SignedLongLong => KnownType::LongLong,
            LowLevelType::UnsignedLongLong => KnownType::ULongLong,
            LowLevelType::SignedLongLongLong => KnownType::LongLongLong,
            LowLevelType::UnsignedLongLongLong => KnownType::ULongLongLong,
            LowLevelType::Number(n) => KnownType::RInt(n._type),
            other => panic!("{other:?} is not a Number"),
        }
    }

    /// RPython `Number.normalized` (`lltype.py`):
    /// `return build_number(None, normalizedinttype(self._type))`.
    pub fn normalized(&self) -> LowLevelType {
        match self {
            LowLevelType::Number(n) => n.normalized(),
            _ => build_normalized_number(self.number_rclass()),
        }
    }

    /// RPython `LowLevelType._contains_value(value)` — used by
    /// `Repr.convert_const` (`rmodel.py`) and by `inputconst`
    /// (`rmodel.py`) as the "does this low-level type admit this
    /// Python value as a prebuilt constant" check.
    ///
    /// Upstream dispatches through each subclass's `_enforce` /
    /// `_contains_value` implementation; the Rust port pattern-matches
    /// on variant + [`ConstValue`]. Returns `true` if `value` is a
    /// valid constant of kind `self`. Unsupported variants (e.g. rich
    /// container wrappers outside the covered set) conservatively
    /// accept [`ConstValue::Placeholder`] and reject everything else,
    /// matching upstream's TyperError raising surface downstream.
    pub fn contains_value(&self, value: &ConstValue) -> bool {
        // Upstream special-cases `Placeholder` (used by normalizecalls
        // sentinel `description.NODEFAULT`) as a universally acceptable
        // constant while its holder recomputes the real type. Mirror
        // that tolerance so the normalizecalls rewrite branch does not
        // trip convert_const validation during mid-pipeline rewrites.
        if matches!(value, ConstValue::Placeholder) {
            return true;
        }
        match self {
            // upstream `lltype.py` — `Void._contains_value`
            // returns True for *any* value, not only None. Repr.py's
            // convert_const path relies on this to allow Void slots to
            // carry arbitrary Python sentinels during constant folding.
            LowLevelType::Void => true,
            // upstream `Bool = Primitive("Bool", False)`.
            LowLevelType::Bool => matches!(value, ConstValue::Bool(_)),
            // upstream `Signed` also accepts Symbolic values whose
            // `lltype()` is Signed; `llmemory.sizeof(TYPE)` returns an
            // `ItemOffset(TYPE)` symbolic on the typed-address path.
            LowLevelType::Signed => {
                matches!(
                    value,
                    ConstValue::Int(_)
                        | ConstValue::AddressOffset(_)
                        | ConstValue::InheritanceId { .. }
                        | ConstValue::Vtable { .. }
                        | ConstValue::AddressAsInt(_)
                )
            }
            // Upstream checks `typeOf(value)` against the exact Number
            // primitive (`lltype.py` `_contains_value` →
            // `isCompatibleType(typeOf(value), self)`). `Unsigned =
            // build_number("Unsigned", r_uint)` so the constant is
            // `ConstValue::UInt`. On a 64-bit host `r_ulonglong is
            // r_uint`, so `UnsignedLongLong` is the same type.
            // `_numbertypes[r_int] = _numbertypes[int]`: `SignedLongLong`
            // is `Signed` and its constants stay `Int`.
            LowLevelType::Unsigned | LowLevelType::UnsignedLongLong => {
                matches!(value, ConstValue::UInt(_))
            }
            LowLevelType::SignedLongLong => matches!(value, ConstValue::Int(_)),
            // `lltype.py` `_contains_value` → `isCompatibleType(typeOf(value),
            // self)`. `typeOf(r_longlonglong)` is `SignedLongLongLong`;
            // `typeOf` of a Python `int` is `Signed`.
            LowLevelType::SignedLongLongLong => matches!(value, ConstValue::Int128(_)),
            // `typeOf(r_ulonglonglong)` is `UnsignedLongLongLong`.
            LowLevelType::UnsignedLongLongLong => matches!(value, ConstValue::UInt128(_)),
            // `isCompatibleType(typeOf(value), self)`: `typeOf` of a
            // `build_int` instance is the Number registered for that class.
            LowLevelType::Number(n) => {
                matches!(value, ConstValue::RInt(c, _, _) if *c == n._type)
            }
            LowLevelType::Float => matches!(value, ConstValue::Float(_)),
            LowLevelType::SingleFloat => matches!(value, ConstValue::SingleFloat(_)),
            LowLevelType::LongFloat => matches!(value, ConstValue::LongFloat(_)),
            LowLevelType::Char => matches!(value, ConstValue::ByteStr(s) if s.len() == 1),
            LowLevelType::UniChar => {
                matches!(value, ConstValue::UniChar(_))
                    || matches!(value, ConstValue::UniStr(s) if s.chars().count() == 1)
            }
            // Address is a Primitive with `_defl = NULL`. Concrete
            // values are llmemory.fakeaddress instances; pyre carries
            // them as `ConstValue::LLAddress`.
            LowLevelType::Address => matches!(value, ConstValue::LLAddress(_)),
            // upstream `Ptr(FuncType)` accepts `_ptr` instances — pyre's
            // `ConstValue::LLPtr` is the direct equivalent.
            LowLevelType::Ptr(_) => matches!(value, ConstValue::LLPtr(_)),
            LowLevelType::Struct(_)
            | LowLevelType::Array(_)
            | LowLevelType::FixedSizeArray(_)
            | LowLevelType::Opaque(_)
            | LowLevelType::Func(_)
            | LowLevelType::ForwardReference(_)
            | LowLevelType::InteriorPtr(_) => false,
        }
    }

    /// RPython `LowLevelType._short_name` (`lltype.py` default,
    /// `lltype.py` FuncType override, `lltype.py` Ptr
    /// override). Used by Repr's diagnostic messages (`rmodel.py`).
    /// Primitive types fall back to their class name; FuncType composes
    /// args/result recursively; Ptr prefixes with `"Ptr "` (not `"* "`,
    /// which is `Ptr.__str__`).
    pub fn short_name(&self) -> String {
        match self {
            LowLevelType::Void => "Void".to_string(),
            LowLevelType::Bool => "Bool".to_string(),
            LowLevelType::Signed => "Signed".to_string(),
            LowLevelType::Unsigned => "Unsigned".to_string(),
            LowLevelType::SignedLongLong => "SignedLongLong".to_string(),
            LowLevelType::SignedLongLongLong => "SignedLongLongLong".to_string(),
            LowLevelType::UnsignedLongLong => "UnsignedLongLong".to_string(),
            LowLevelType::UnsignedLongLongLong => "UnsignedLongLongLong".to_string(),
            LowLevelType::Float => "Float".to_string(),
            LowLevelType::SingleFloat => "SingleFloat".to_string(),
            LowLevelType::LongFloat => "LongFloat".to_string(),
            LowLevelType::Char => "Char".to_string(),
            LowLevelType::UniChar => "UniChar".to_string(),
            LowLevelType::Address => "Address".to_string(),
            // `Primitive.__str__` / `_short_name` is `self._name`.
            LowLevelType::Number(n) => n._name.clone(),
            LowLevelType::Struct(t) => t._short_name(),
            LowLevelType::Array(t) => t._short_name(),
            LowLevelType::FixedSizeArray(t) => t._short_name(),
            LowLevelType::Opaque(t) => t.tag.clone(),
            LowLevelType::Func(t) => t._short_name(),
            LowLevelType::ForwardReference(t) => t
                .resolved()
                .map_or_else(|| "ForwardReference".to_string(), |real| real.short_name()),
            // upstream `Ptr._short_name = "Ptr %s" % (self.TO._short_name(),)`
            // (`lltype.py`). Ptr.__str__ is `"* %s"` — a different
            // method, not used here.
            LowLevelType::Ptr(ptr) => format!("Ptr {}", ptr._to_short_name()),
            // upstream `_InteriorPtr._short_name` is not directly
            // defined — falls back to `LowLevelType._short_name` =
            // `str(self)` = class name. Match with `"InteriorPtr"`.
            LowLevelType::InteriorPtr(_) => "InteriorPtr".to_string(),
        }
    }
}

/// The `id` of a container type. A clone is the same upstream object, so it
/// keeps the id. Equality and hashing of the type do not read it.
#[derive(Clone)]
pub struct ContainerId(u64);

impl Default for ContainerId {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        ContainerId(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

impl PartialEq for ContainerId {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for ContainerId {}

impl Hash for ContainerId {
    fn hash<H: Hasher>(&self, _state: &mut H) {}
}

impl fmt::Debug for ContainerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("_")
    }
}

/// `saferecursive(func, '...')` of the functions below.
fn saferecursive(func: &'static str, id: u64, body: impl FnOnce() -> String) -> String {
    /// The `finally` of `saferecursive`.
    struct Seeing;
    impl Drop for Seeing {
        fn drop(&mut self) {
            TLS_SEEING.with(|seeing| seeing.borrow_mut().pop());
        }
    }
    let seeingkey = (func, id);
    let seen = TLS_SEEING.with(|seeing| seeing.borrow().contains(&seeingkey));
    if seen {
        return "...".to_string();
    }
    TLS_SEEING.with(|seeing| seeing.borrow_mut().push(seeingkey));
    let _seeing = Seeing;
    body()
}

/// `safe_equal` (`lltype.py`): a comparison of the same two containers that is
/// already running answers true, which ends the walk of a cyclic type.
fn safe_equal(left: &ContainerId, right: &ContainerId, body: impl FnOnce() -> bool) -> bool {
    /// The `finally` of `safe_equal`.
    struct Seeing((u64, u64));
    impl Drop for Seeing {
        fn drop(&mut self) {
            TLS_SEEING_EQ.with(|seeing| seeing.borrow_mut().remove(&self.0));
        }
    }
    let seeingkey = (left.0, right.0);
    if !TLS_SEEING_EQ.with(|seeing| seeing.borrow_mut().insert(seeingkey)) {
        return true;
    }
    let _seeing = Seeing(seeingkey);
    body()
}

/// `str(T)`.
impl fmt::Display for LowLevelType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LowLevelType::Func(t) => t.fmt(f),
            LowLevelType::Struct(t) => t.fmt(f),
            LowLevelType::Array(t) => t.fmt(f),
            LowLevelType::FixedSizeArray(t) => t.fmt(f),
            LowLevelType::Opaque(t) => t.fmt(f),
            LowLevelType::ForwardReference(t) => match t.resolved() {
                Some(real) => real.fmt(f),
                None => f.write_str(match t._gckind {
                    GcKind::Raw => "ForwardReference",
                    GcKind::Gc => "GcForwardReference",
                    GcKind::Prebuilt => "FuncForwardReference",
                }),
            },
            LowLevelType::Ptr(t) => write!(f, "* {}", t.TO),
            LowLevelType::InteriorPtr(t) => {
                let offsets = t.offsets.iter().map(|offset| match offset {
                    InteriorOffset::Field(name) => name.clone(),
                    InteriorOffset::Index(index) => index.to_string(),
                });
                let offsets = offsets.collect::<Vec<_>>().join(".");
                write!(f, "InteriorPtr ({}).{offsets}", t.PARENTTYPE.short_name())
            }
            // `Primitive.__str__` is `_name`.
            primitive => f.write_str(&primitive.short_name()),
        }
    }
}

impl fmt::Display for PtrTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        LowLevelType::from(self.clone()).fmt(f)
    }
}

/// `FuncType.__str__`.
impl fmt::Display for FuncType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&saferecursive("FuncType.__str__", self._id.0, || {
            let args: Vec<String> = self.args.iter().map(ToString::to_string).collect();
            format!("Func ( {} ) -> {}", args.join(", "), self.result)
        }))
    }
}

impl Struct {
    fn _str_fields(&self) -> String {
        let id = self._id.0;
        saferecursive("Struct._str_fields", id, || {
            let field = |name: &String| format!("{name}: {}", self._flds.get(name).unwrap());
            self._names.iter().map(field).collect::<Vec<_>>().join(", ")
        })
    }
}

/// `Struct.__str__`, the short version.
impl fmt::Display for Struct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, names) = (&self._name, self._names.join(", "));
        write!(f, "{} {name} {{ {names} }}", self._class_name())
    }
}

impl Array {
    fn _str_fields(&self) -> String {
        let id = self._id.0;
        saferecursive("Array._str_fields", id, || {
            let of = match &self.OF {
                LowLevelType::ForwardReference(t) => t.resolved(),
                _ => None,
            };
            match of.as_ref().unwrap_or(&self.OF) {
                LowLevelType::Struct(of) if self._anonym_struct => {
                    format!("{{ {} }}", of._str_fields())
                }
                LowLevelType::Struct(of) => format!("{} {{ {} }}", of._name, of._str_fields()),
                LowLevelType::FixedSizeArray(of) => {
                    format!("array{} {{ {} }}", of.length, of._str_fields())
                }
                _ if self
                    ._hints
                    .get("render_as_void")
                    .and_then(ConstValue::truthy)
                    == Some(true) =>
                {
                    "void".to_string()
                }
                of => of.to_string(),
            }
        })
    }
}

/// `Array.__str__`.
impl fmt::Display for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hints = if self._hints.is_empty() {
            String::new()
        } else {
            format!(" {}", str_hints(&self._hints))
        };
        let class_name = match self._gckind {
            GcKind::Gc => "GcArray",
            _ => "Array",
        };
        write!(f, "{class_name} of {}{hints} ", self._str_fields())
    }
}

impl FixedSizeArray {
    fn _str_fields(&self) -> String {
        let id = self._id.0;
        saferecursive("FixedSizeArray._str_fields", id, || self.OF.to_string())
    }
}

/// `FixedSizeArray.__str__`.
impl fmt::Display for FixedSizeArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (length, fields) = (self.length, self._str_fields());
        write!(f, "FixedSizeArray of {length} {fields} ")
    }
}

/// `OpaqueType.__str__` / `GcOpaqueType.__str__`, and `_WeakRefType.__str__`.
impl fmt::Display for OpaqueType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self._gckind {
            _ if self._is_weakref => f.write_str("WeakRef"),
            GcKind::Gc => write!(f, "{} (gcopaque)", self.tag),
            _ => write!(f, "{} (opaque)", self.tag),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AttributeError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GcKind {
    Raw,
    Gc,
    Prebuilt,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowLevelValue {
    Void,
    Signed(i64),
    Unsigned(u64),
    /// RPython `r_longlonglong`.
    SignedLongLongLong(i128),
    /// RPython `r_ulonglonglong`.
    UnsignedLongLongLong(u128),
    Bool(bool),
    Float(u64),
    SingleFloat(u32),
    LongFloat(u64),
    Char(char),
    /// The code point. A surrogate is a valid `UniChar`, so it is no `char`.
    UniChar(u32),
    /// Heap cell of a [`LowLevelType::Number`]: the `build_int` class
    /// constructor applied to 0 (`Primitive._defl` is `_type()`).
    Number(Box<Number>, i128),
    /// RPython `llmemory.Address` values — `fakeaddress(ptr)` / `NULL`.
    /// The NULL sentinel is [`_address::Null`]; richer `fakeaddress`
    /// bodies will extend [`_address`] as llmemory wrappers land.
    Address(_address),
    Struct(Box<_struct>),
    Array(Box<_array>),
    Opaque(Box<_opaque>),
    Ptr(Box<_ptr>),
    /// Shared, so that a copy of the value is the same `_interior_ptr` object.
    InteriorPtr(Arc<_interior_ptr>),
    /// A cell of a container allocated without `zero`, before its first
    /// write. Only the containers hold it: a read through a pointer raises
    /// [`UninitializedMemoryAccess`].
    Uninitialized(Box<_uninitialized>),
}

/// RPython `_fakeaddress(self, ptr)` (`llmemory.py:441-570`).
///
/// Upstream carries the underlying `_ptr` (or `None` for NULL) and
/// exposes `_cast_to_ptr` / `_cast_to_int` / dereference helpers.
/// Pyre carries the two arms consumers actually hit today — the NULL
/// sentinel + a `Fake(_ptr)` wrapper produced by
/// [`MultipleUnrelatedFrozenPBCRepr.convert_pbc`] via
/// `llmemory.fakeaddress(pbcptr)`. Cast / dereference helpers extend
/// `_address` later as further consumers land.
#[derive(Clone, Debug)]
pub enum _address {
    /// `NULL = fakeaddress(None)` (`llmemory.py`).
    Null,
    /// `fakeaddress(ptr)` — wraps a live `_ptr` so it can flow
    /// through `Address`-typed slots (e.g. `MUFrozenPBCRepr` whose
    /// lowleveltype is `llmemory.Address`). Upstream stores this on
    /// the dict-by-identity `converted_pbc_cache`; pyre keys the same
    /// cache by `DescKey` and stores the [`_address::Fake`] payload
    /// directly.
    ///
    /// `_address` no longer derives `Hash` because `_ptr` does not
    /// have a stable structural hash; the `Fake` arm carries a Box
    /// to keep the variant fixed-size.
    Fake(Box<_ptr>),
    /// Pyre's carrier for an `OpKind::ConstRefAddr` — a `Ref`-typed static
    /// constant whose host-evaluator value is a raw pointer **integer**, with
    /// no live `_ptr`/container to wrap. Upstream's rtyper holds the prebuilt
    /// object's real `_ptr` (via `convert_const`); pyre has only the integer,
    /// so it carries it directly.
    ///
    /// This is **not** the `cast_int_to_adr` tagged-integer fakeaddress: that
    /// path builds a proper `_NONGCREF` `_ptr` and wraps it as [`Fake`]
    /// (llmemory.py, `cast_int_to_ptr`). A `ConstRefAddr` raw pointer is
    /// typically aligned (even), which `cast_int_to_ptr` rejects, so it never
    /// reaches `Fake`; it flows only as a `Ref` constant and is never re-cast
    /// to a pointer through `cast_adr_to_ptr`.
    IntCast(i64),
}

impl PartialEq for _address {
    fn eq(&self, other: &Self) -> bool {
        self._eq(other)
    }
}

impl Eq for _address {}

impl _address {
    /// `fakeaddress.__eq__` (`llmemory.py`), with the name of the exception
    /// class, `": "` and `str(e)` for what it raises. The containers are
    /// compared (`None` for NULL), so pointers of different types to one
    /// object make equal addresses.
    ///
    /// `_fixup()` finds the arena address of a freed container. `llarena` is
    /// not ported, so no container has an `__arena_location__`, and a freed one
    /// raises `RuntimeError` as `_oldobj_to_address` does for such a container.
    pub(crate) fn _try_eq(&self, other: &_address) -> Result<bool, String> {
        // A `ConstRefAddr` raw-pointer carrier compares by its raw integer —
        // two `Ref` statics are the same iff their prebuilt addresses match.
        // It is never equal to a NULL or container-backed address.
        match (self, other) {
            (_address::IntCast(a), _address::IntCast(b)) => return Ok(a == b),
            (_address::IntCast(_), _) | (_, _address::IntCast(_)) => return Ok(false),
            _ => {}
        }
        let obj = |a: &_address| match a {
            _address::Null => Ok(Ok(None)),
            _address::Fake(p) => p._try_getobj(true),
            _address::IntCast(_) => unreachable!("int-cast handled above"),
        };
        if let Ok(obj1) = obj(self)?
            && let Ok(obj2) = obj(other)?
        {
            return Ok(obj1 == obj2);
        }
        // `except lltype.DelayedPointer: return self.ptr is other.ptr`
        Ok(match (self, other) {
            (_address::Fake(p1), _address::Fake(p2)) => p1._identity == p2._identity,
            _ => false,
        })
    }

    /// `fakeaddress.__eq__` (`llmemory.py`).
    pub fn _eq(&self, other: &_address) -> bool {
        self._try_eq(other)
            .unwrap_or_else(|exception| panic!("{exception}"))
    }

    /// `fakeaddress.__ne__` (`llmemory.py`): `not (self == other)`.
    pub fn _ne(&self, other: &_address) -> bool {
        !self._eq(other)
    }

    /// `fakeaddress.__nonzero__` (`llmemory.py`): `self.ptr is not
    /// None`. `Fake` wraps a live pointer. `IntCast(0)` is NULL
    /// (`fakeaddress._cast_to_int` returns 0); a nonzero `IntCast` is a
    /// raw address.
    pub fn nonzero(&self) -> bool {
        match self {
            _address::Null => false,
            _address::Fake(_) => true,
            _address::IntCast(n) => *n != 0,
        }
    }

    /// `fakeaddress.__lt__` (`llmemory.py`). For the convenience of
    /// debugging the GCs, NULL is the smallest address; two non-NULL
    /// fakeaddresses cannot be ordered (upstream `TypeError`, surfaced here
    /// as `Err` so the fold declines).
    pub fn _lt(&self, other: &_address) -> Result<bool, String> {
        if !other.nonzero() {
            return Ok(false); // self < NULL => False
        }
        if !self.nonzero() {
            return Ok(true); // NULL < non-null-other => True
        }
        Err("cannot compare non-NULL fakeaddresses with '<'".to_string())
    }

    /// `fakeaddress.__le__` (`llmemory.py`): `self == other or self
    /// < other`.
    pub fn _le(&self, other: &_address) -> Result<bool, String> {
        Ok(self._try_eq(other)? || self._lt(other)?)
    }

    /// `fakeaddress.__gt__` (`llmemory.py`): `not (self == other or
    /// self < other)`.
    pub fn _gt(&self, other: &_address) -> Result<bool, String> {
        Ok(!(self._try_eq(other)? || self._lt(other)?))
    }

    /// `fakeaddress.__ge__` (`llmemory.py`): `not (self < other)`.
    pub fn _ge(&self, other: &_address) -> Result<bool, String> {
        Ok(!self._lt(other)?)
    }

    /// `fakeaddress.__sub__` (`llmemory.py`), the
    /// `isinstance(other, fakeaddress)` arm: `addr1 - addr2` is `0` when the
    /// two addresses are equal, otherwise `TypeError("cannot subtract
    /// fakeaddresses in general")` (surfaced as `Err` so the fold declines).
    ///
    /// The other two arms of `__sub__` are not reachable through `op_adr_delta`
    /// (`opimpl.py` passes two checked addresses): the
    /// `isinstance(other, AddressOffset)` arm (`self + (-other)`) belongs to
    /// `op_adr_sub`, and the integer arm is rejected upstream.
    pub fn _delta(&self, other: &_address) -> Result<i64, String> {
        if self._try_eq(other)? {
            Ok(0)
        } else {
            Err("cannot subtract fakeaddresses in general".to_string())
        }
    }

    /// `fakeaddress._cast_to_int(symbolic=False)` (`llmemory.py`).
    /// Null is 0; a tagged-integer `_obj0` keeps that integer; otherwise
    /// the normalized container's `_getid` (`_ptr._cast_to_int`).
    /// `symbolic=True` is `AddressAsInt` upstream; the integer that
    /// `rffi.cast(Signed, …)` then yields for `"forced"` is the same
    /// container id.
    pub fn _cast_to_int(&self, _symbolic: bool) -> Result<i64, String> {
        match self {
            _address::Null => Ok(0),
            _address::IntCast(n) => Ok(*n),
            _address::Fake(p) => match p._obj0_value() {
                Ok(Some(_ptr_obj::IntCast(n))) => Ok(n),
                Ok(None) => Ok(0),
                Err(_) => Err("DelayedPointer".into()),
                Ok(Some(_)) => p._cast_to_int(false),
            },
        }
    }
}

#[derive(Clone, Debug)]
pub enum LowLevelType {
    Void,
    Signed,
    Unsigned,
    SignedLongLong,
    SignedLongLongLong,
    UnsignedLongLong,
    UnsignedLongLongLong,
    Bool,
    Float,
    SingleFloat,
    LongFloat,
    Char,
    UniChar,
    /// RPython `Address = lltype.Primitive("Address", NULL)`
    /// (`llmemory.py`). Represents the primitive address type used
    /// by `MultipleUnrelatedFrozenPBCRepr.lowleveltype` and `adr_eq` /
    /// `adr_ne` operations. Values are [`LowLevelValue::Address`].
    Address,
    /// RPython `class Number(Primitive)` (`lltype.py`) for a `build_int`
    /// class other than the predefined Signed / Unsigned / longlong
    /// singletons (`rffi.UCHAR`, `USHORT`, `UINT`, ...).
    Number(Box<Number>),
    Func(Box<FuncType>),
    Struct(Box<Struct>),
    Array(Box<Array>),
    FixedSizeArray(Box<FixedSizeArray>),
    Opaque(Box<OpaqueType>),
    ForwardReference(Box<ForwardReference>),
    Ptr(Box<Ptr>),
    InteriorPtr(Box<InteriorPtr>),
}

impl PartialEq for LowLevelType {
    fn eq(&self, other: &Self) -> bool {
        if let (LowLevelType::ForwardReference(left), LowLevelType::ForwardReference(right)) =
            (self, other)
        {
            return left == right;
        }
        // A resolved forward reference is its real container.
        if let LowLevelType::ForwardReference(left) = self
            && let Some(real) = left.resolved()
        {
            return real == *other;
        }
        if let LowLevelType::ForwardReference(right) = other
            && let Some(real) = right.resolved()
        {
            return *self == real;
        }
        match (self, other) {
            (LowLevelType::Void, LowLevelType::Void)
            | (LowLevelType::Signed, LowLevelType::Signed)
            | (LowLevelType::Unsigned, LowLevelType::Unsigned)
            | (LowLevelType::SignedLongLong, LowLevelType::SignedLongLong)
            | (LowLevelType::SignedLongLongLong, LowLevelType::SignedLongLongLong)
            | (LowLevelType::UnsignedLongLong, LowLevelType::UnsignedLongLong)
            | (LowLevelType::UnsignedLongLongLong, LowLevelType::UnsignedLongLongLong)
            | (LowLevelType::Bool, LowLevelType::Bool)
            | (LowLevelType::Float, LowLevelType::Float)
            | (LowLevelType::SingleFloat, LowLevelType::SingleFloat)
            | (LowLevelType::LongFloat, LowLevelType::LongFloat)
            | (LowLevelType::Char, LowLevelType::Char)
            | (LowLevelType::UniChar, LowLevelType::UniChar)
            | (LowLevelType::Address, LowLevelType::Address) => true,
            (LowLevelType::Number(left), LowLevelType::Number(right)) => left == right,
            (LowLevelType::Func(left), LowLevelType::Func(right)) => {
                safe_equal(&left._id, &right._id, || left == right)
            }
            (LowLevelType::Struct(left), LowLevelType::Struct(right)) => {
                safe_equal(&left._id, &right._id, || left == right)
            }
            (LowLevelType::Array(left), LowLevelType::Array(right)) => {
                safe_equal(&left._id, &right._id, || left == right)
            }
            (LowLevelType::FixedSizeArray(left), LowLevelType::FixedSizeArray(right)) => {
                safe_equal(&left._id, &right._id, || left == right)
            }
            (LowLevelType::Opaque(left), LowLevelType::Opaque(right)) => left == right,
            (LowLevelType::Ptr(left), LowLevelType::Ptr(right)) => left == right,
            (LowLevelType::InteriorPtr(left), LowLevelType::InteriorPtr(right)) => left == right,
            _ => false,
        }
    }
}

impl Eq for LowLevelType {}

/// `LowLevelType.__hash__` (`lltype.py`): the fields of a type are hashed
/// down to the third nested type, below which every type hashes to 0. That
/// ends the walk of a cyclic type, and equal types hash alike wherever a
/// `ForwardReference` stands in them.
impl Hash for LowLevelType {
    fn hash<H: Hasher>(&self, state: &mut H) {
        /// The `finally` of `LowLevelType.__hash__`.
        struct Nested(u32);
        impl Drop for Nested {
            fn drop(&mut self) {
                NESTED_HASH_LEVEL.set(self.0);
            }
        }
        if let LowLevelType::ForwardReference(t) = self {
            return t.hash(state);
        }
        let hash_level = NESTED_HASH_LEVEL.get();
        if hash_level >= MAX_NESTED_HASH_LEVEL {
            return 0_u8.hash(state);
        }
        let _nested = Nested(hash_level);
        NESTED_HASH_LEVEL.set(hash_level + 1);
        match self {
            LowLevelType::Void => 0_u8.hash(state),
            LowLevelType::Signed => 1_u8.hash(state),
            LowLevelType::Unsigned => 2_u8.hash(state),
            LowLevelType::SignedLongLong => 3_u8.hash(state),
            LowLevelType::SignedLongLongLong => 4_u8.hash(state),
            LowLevelType::UnsignedLongLong => 5_u8.hash(state),
            LowLevelType::UnsignedLongLongLong => 6_u8.hash(state),
            LowLevelType::Bool => 7_u8.hash(state),
            LowLevelType::Float => 8_u8.hash(state),
            LowLevelType::SingleFloat => 9_u8.hash(state),
            LowLevelType::LongFloat => 10_u8.hash(state),
            LowLevelType::Char => 11_u8.hash(state),
            LowLevelType::UniChar => 12_u8.hash(state),
            LowLevelType::Func(t) => {
                13_u8.hash(state);
                t.hash(state);
            }
            LowLevelType::Struct(t) => {
                14_u8.hash(state);
                t.hash(state);
            }
            LowLevelType::Array(t) => {
                15_u8.hash(state);
                t.hash(state);
            }
            LowLevelType::FixedSizeArray(t) => {
                16_u8.hash(state);
                t.hash(state);
            }
            LowLevelType::Opaque(t) => {
                17_u8.hash(state);
                t.hash(state);
            }
            LowLevelType::ForwardReference(_) => unreachable!("hashed as the real container"),
            LowLevelType::Ptr(t) => {
                19_u8.hash(state);
                t.hash(state);
            }
            LowLevelType::InteriorPtr(t) => {
                20_u8.hash(state);
                t.hash(state);
            }
            LowLevelType::Address => 21_u8.hash(state),
            LowLevelType::Number(n) => {
                22_u8.hash(state);
                n.hash(state);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FuncType {
    pub args: Vec<ConcretetypePlaceholder>,
    pub result: ConcretetypePlaceholder,
    pub _id: ContainerId,
}

/// RPython `Struct`/`GcStruct` (`lltype.py`).
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Struct {
    pub _name: String,
    pub _flds: frozendict<ConcretetypePlaceholder>,
    pub _names: Vec<String>,
    pub _adtmeths: frozendict<ConstValue>,
    pub _hints: frozendict<ConstValue>,
    pub _arrayfld: Option<String>,
    pub _gckind: GcKind,
    /// RPython `RttiStruct._runtime_type_info` (`lltype.py`).
    /// `None` for plain `Struct`/`GcStruct` without rtti; populated by
    /// `Struct::gc_rtti` (or a later `_install_extras(rtti=True)`
    /// port) with a freshly-minted opaque whose identity distinguishes
    /// two structurally-equal `GcStruct(..., rtti=True)` builds — the
    /// same distinction upstream Python makes via per-instance
    /// `_runtime_type_info` attrs.
    pub _runtime_type_info: Option<Box<_opaque>>,
    pub _id: ContainerId,
}

impl std::fmt::Debug for Struct {
    /// Parity with `Struct.__str__` short form (lltype.py):
    /// `"%s %s { %s }" % (self.__class__.__name__, self._name,
    /// ', '.join(self._names))` — the class name (`Struct`/`GcStruct`) and
    /// field NAMES only, never the field TYPES in `_flds`. Descending into
    /// `_flds` re-expands recursive / DAG-shared struct graphs (e.g.
    /// `pyframe::PyFrame` reached through a `Ptr` in its own fields) into a
    /// combinatorially huge string, overflowing the stack when a
    /// `where_info` diagnostic formats a variable's concretetype.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

/// RPython `Array`/`GcArray` (`lltype.py`).
/// `ContainerType._install_extras` stores `_adtmeths` and `_hints` on
/// Array the same way as Struct (`Array.__init__` forwards `**kwds`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Array {
    pub OF: ConcretetypePlaceholder,
    pub _adtmeths: frozendict<ConstValue>,
    pub _hints: frozendict<ConstValue>,
    pub _gckind: GcKind,
    /// `Array(*fields)` made the item struct itself.
    pub _anonym_struct: bool,
    pub _id: ContainerId,
}

/// RPython `FixedSizeArray` (`lltype.py`) — a `Struct` whose fields are
/// `item0..itemN-1` (`FixedSizeArray.__init__`). The port stores `OF`
/// and `length`; `itemN` is that field.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FixedSizeArray {
    pub OF: ConcretetypePlaceholder,
    pub length: usize,
    pub _hints: frozendict<ConstValue>,
    pub _gckind: GcKind,
    pub _id: ContainerId,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OpaqueType {
    pub tag: String,
    pub _gckind: GcKind,
    /// `llmemory._WeakRefType`, a class of its own upstream.
    _is_weakref: bool,
}

/// Flattens upstream's three sibling classes
/// `ForwardReference(_gckind='raw')`, `GcForwardReference(_gckind='gc')`,
/// and `FuncForwardReference(_gckind='prebuilt')` (`lltype.py`)
/// into one struct with an explicit `_gckind` field. Upstream `become()`
/// rebinds `self.__class__` / `self.__dict__` to the realcontainertype
/// (`lltype.py`) so every pointer to the same `ForwardReference`
/// observes the resolved type. Rust cannot re-tag enum variants in place,
/// so clones share a mutable target cell and pointer-op sites unwrap it.
#[derive(Clone)]
pub struct ForwardReference {
    pub _gckind: GcKind,
    target: Arc<Mutex<Option<LowLevelType>>>,
}

impl std::fmt::Debug for ForwardReference {
    /// The resolved type sits in `target` and can point back at this same
    /// forward ref (`OBJECT_VTABLE` → `instantiate` → … → `OBJECT_VTABLE`).
    /// Derived `Debug` follows that arc and overflows the stack, or builds
    /// one combinatorial string, the same reason [`Struct`]'s `Debug` does
    /// not print `_flds`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A resolved struct prints its short name (`GcStruct PyFrame { … }`).
        // `Struct`'s `Debug` lists field names only, so this does not follow
        // a pointer back into this forward ref. Any other target stays a flag:
        // printing it would walk the cycle this impl exists to cut.
        let slot = self.target.try_lock();
        if let Some(LowLevelType::Struct(resolved)) = slot.as_ref().and_then(|slot| slot.as_ref()) {
            return write!(
                f,
                "ForwardReference {{ _gckind: {:?}, resolved: {resolved:?} }}",
                self._gckind
            );
        }
        let resolved = slot.is_some_and(|slot| slot.is_some());
        write!(
            f,
            "ForwardReference {{ _gckind: {:?}, resolved: {resolved} }}",
            self._gckind
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum InteriorOffset {
    Field(String),
    /// Signed as the operand of `LLFrame.getinneraddr`; the ones of a
    /// `_interior_ptr` come from a `getitem` and are not negative.
    Index(i64),
}

/// An index as `_array.getitem` takes it.
fn array_index(index: i64) -> Result<usize, String> {
    usize::try_from(index).map_err(|_| format!("array index out of bounds: {index}"))
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct InteriorPtr {
    pub PARENTTYPE: Box<LowLevelType>,
    pub TO: Box<LowLevelType>,
    pub offsets: Vec<InteriorOffset>,
}

#[derive(Clone, Debug)]
pub enum PtrTarget {
    Func(FuncType),
    Struct(Struct),
    Array(Array),
    FixedSizeArray(FixedSizeArray),
    Opaque(OpaqueType),
    ForwardReference(ForwardReference),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ptr {
    pub TO: PtrTarget,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LowLevelPointerType {
    Ptr(Ptr),
    InteriorPtr(InteriorPtr),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LowLevelAdtMember {
    Value(ConstValue),
    Method {
        ll_ptrtype: LowLevelPointerType,
        func: ConstValue,
    },
}

impl From<Ptr> for LowLevelType {
    fn from(value: Ptr) -> Self {
        LowLevelType::Ptr(Box::new(value))
    }
}

impl From<InteriorPtr> for LowLevelType {
    fn from(value: InteriorPtr) -> Self {
        LowLevelType::InteriorPtr(Box::new(value))
    }
}

impl From<LowLevelPointerType> for LowLevelType {
    fn from(value: LowLevelPointerType) -> Self {
        match value {
            LowLevelPointerType::Ptr(ptr) => LowLevelType::Ptr(Box::new(ptr)),
            LowLevelPointerType::InteriorPtr(ptr) => LowLevelType::InteriorPtr(Box::new(ptr)),
        }
    }
}

impl From<PtrTarget> for LowLevelType {
    fn from(value: PtrTarget) -> Self {
        match value {
            PtrTarget::Func(func) => LowLevelType::Func(Box::new(func)),
            PtrTarget::Struct(t) => LowLevelType::Struct(Box::new(t)),
            PtrTarget::Array(t) => LowLevelType::Array(Box::new(t)),
            PtrTarget::FixedSizeArray(t) => LowLevelType::FixedSizeArray(Box::new(t)),
            PtrTarget::Opaque(t) => LowLevelType::Opaque(Box::new(t)),
            PtrTarget::ForwardReference(t) => LowLevelType::ForwardReference(Box::new(t)),
        }
    }
}

impl PartialEq for PtrTarget {
    fn eq(&self, other: &Self) -> bool {
        LowLevelType::from(self.clone()) == LowLevelType::from(other.clone())
    }
}

impl Eq for PtrTarget {}

impl Hash for PtrTarget {
    fn hash<H: Hasher>(&self, state: &mut H) {
        LowLevelType::from(self.clone()).hash(state);
    }
}

/// Owning `GraphRef` stored on `_func` (`lltype.py _func.graph = graph`).
///
/// `GraphRef` is `Rc<RefCell<FunctionGraph>>`. Putting it on `_func` makes
/// `_ptr` / `ConstValue` `!Send`/`!Sync`, and rustc rejects
/// `static HOST_ENV: LazyLock<HostEnv>` (`E0277`: `Rc<RefCell<FunctionGraph>>`
/// cannot be sent/shared between threads). There is no `Arc` graph handle:
/// `FunctionGraph` itself contains `Rc` blocks. This wrapper keeps the `Rc`
/// strong count via `into_raw` / `from_raw` and records the creating thread
/// (`Fragile`): Clone/`graph_ref` may touch the count only on that thread;
/// Drop on any other thread leaks. Not an integer resurrection of a dangling
/// graph.
struct OwnedGraph {
    ptr: *const RefCell<FunctionGraph>,
    owner: ThreadId,
}

// SAFETY: the `Rc` count is only touched on `owner`. Other threads may read
// the address (`as_usize`) or leak the handle on Drop; they must not clone
// or `graph_ref()`. `_func` still has to live in `ConstValue` / `HOST_ENV`
// (`LazyLock<HostEnv>: Sync`).
unsafe impl Send for OwnedGraph {}
unsafe impl Sync for OwnedGraph {}

impl OwnedGraph {
    fn new(graph: GraphRef) -> Self {
        OwnedGraph {
            ptr: Rc::into_raw(graph),
            owner: std::thread::current().id(),
        }
    }

    fn as_usize(&self) -> usize {
        self.ptr as usize
    }

    fn assert_owner_thread(&self) {
        assert_eq!(
            std::thread::current().id(),
            self.owner,
            "graph handle belongs to the translator thread that created it"
        );
    }

    fn graph_ref(&self) -> GraphRef {
        self.assert_owner_thread();
        // SAFETY: `ptr` came from `Rc::into_raw`; Clone/Drop keep the strong
        // count above zero for the lifetime of this handle. Count access is
        // only on `owner`.
        unsafe {
            Rc::increment_strong_count(self.ptr);
            Rc::from_raw(self.ptr)
        }
    }
}

impl Clone for OwnedGraph {
    fn clone(&self) -> Self {
        self.assert_owner_thread();
        // SAFETY: same invariant as `graph_ref`.
        unsafe {
            Rc::increment_strong_count(self.ptr);
        }
        OwnedGraph {
            ptr: self.ptr,
            owner: self.owner,
        }
    }
}

impl Drop for OwnedGraph {
    fn drop(&mut self) {
        if std::thread::current().id() != self.owner {
            // Other thread: leak the Rc. Leaking is safe; a count race is not.
            return;
        }
        // SAFETY: one strong count belongs to this handle.
        unsafe {
            drop(Rc::from_raw(self.ptr));
        }
    }
}

#[derive(Clone)]
pub struct _func {
    pub TYPE: FuncType,
    pub _name: String,
    /// Graph identity (`GraphKey::of` / `Rc::as_ptr`). Equality and hash
    /// use this integer (`lltype.py _func.__eq__` / `__hash__` on
    /// `self.graph`); existing readers (`rptr`, `rstr`, `rffi`) match it.
    pub graph: Option<usize>,
    /// Owning graph handle (`lltype.py _func.graph = graph`).
    graph_owned: Option<OwnedGraph>,
    /// Shared callable object (`lltype.py _func._callable`). `Arc` so a
    /// `_ptr` clone keeps `id(self._callable)` (`_func._getid` arm 3).
    pub _callable: Option<std::sync::Arc<str>>,
    /// `id(self)` of this `_func` container; clones of one `_ptr` share it.
    _identity: usize,
    pub attrs: HashMap<String, ConstValue>,
}

impl fmt::Debug for _func {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("_func")
            .field("TYPE", &self.TYPE)
            .field("_name", &self._name)
            .field("graph", &self.graph)
            .field("_callable", &self._callable)
            .field("_identity", &self._identity)
            .field("attrs", &self.attrs)
            .finish()
    }
}

impl _func {
    pub fn new<C>(
        TYPE: FuncType,
        _name: String,
        graph: Option<usize>,
        _callable: Option<C>,
        attrs: HashMap<String, ConstValue>,
    ) -> Self
    where
        C: Into<std::sync::Arc<str>>,
    {
        Self::new_owning_graph(TYPE, _name, graph, None, _callable, attrs)
    }

    fn new_owning_graph<C>(
        TYPE: FuncType,
        _name: String,
        graph: Option<usize>,
        graph_owned: Option<GraphRef>,
        _callable: Option<C>,
        attrs: HashMap<String, ConstValue>,
    ) -> Self
    where
        C: Into<std::sync::Arc<str>>,
    {
        let graph_owned = graph_owned.map(OwnedGraph::new);
        let graph = match &graph_owned {
            Some(g) => Some(GraphKey::of(&g.graph_ref()).as_usize()),
            None => graph,
        };
        _func {
            TYPE,
            _name,
            graph,
            graph_owned,
            _callable: _callable.map(Into::into),
            _identity: fresh_low_level_container_identity(),
            attrs,
        }
    }

    /// `fobj.graph` (`llinterp.py` `perform_call`). Clone of the owned
    /// `GraphRef` stored by [`functionptr_for_graph_with_type`].
    pub fn graph_ref(&self) -> Option<GraphRef> {
        self.graph_owned.as_ref().map(OwnedGraph::graph_ref)
    }

    /// `fobj.graph = graph`.
    pub(crate) fn set_graph(&mut self, graph: &GraphRef) {
        self.graph = Some(GraphKey::of(graph).as_usize());
        self.graph_owned = Some(OwnedGraph::new(graph.clone()));
    }

    /// `_func._getid` (`lltype.py`): `id(self.graph)` when a graph is
    /// present, else `id(self._callable)`, else `id(self)`. These ids are
    /// stable across clones of one `_ptr`.
    fn _getid(&self) -> i64 {
        if let Some(g) = &self.graph_owned {
            return g.as_usize() as i64;
        }
        if let Some(id) = self.graph {
            return id as i64;
        }
        if let Some(name) = &self._callable {
            return std::sync::Arc::as_ptr(name) as *const u8 as i64;
        }
        self._identity as i64
    }
}

/// `_struct._fields` is wrapped in `Arc<Mutex<...>>` so a `_struct`
/// `#[derive(Clone)]` shares its field storage with its clones.
/// Mirrors RPython's pointer-by-identity semantics on Python objects:
/// `iprebuiltinstances[value] = result; init(value, result)` (rclass.py
/// :799-800) requires that mutations to `result` mid-init are visible
/// to recursive `convert_const(value)` cache hits.
///
/// Without the Arc-share, `_ptr.clone()` deep-copies `_obj0` →
/// `_struct.clone()` → `_fields.clone()` (owned `Vec`), so two clones
/// of the same prebuilt instance carry independent field storage and
/// intra-class circular prebuilt instances (`a.b.back == a`) wire
/// `back` to a stale snapshot rather than the in-progress `a`. This
/// is the structural pre-requisite for
/// `InstanceRepr::convert_const_exact` byte-for-byte parity with
/// `rclass.py`.
///
/// `Arc<Mutex<>>` (rather than `Rc<RefCell<>>`) because
/// `LowLevelValue` carriers (e.g. `static LazyLock<LowLevelType>` for
/// `STR`/`UNICODE`) traverse the Send/Sync boundary; `_struct` itself
/// must therefore be Send+Sync. Single-threaded RPython has no need
/// for the lock; pyre's lock acquisitions are uncontended in practice
/// (the tracer/codewriter share the per-process repr cache without
/// concurrent mutation of any single `_struct`).
#[derive(Debug)]
pub struct StructCore {
    pub TYPE: Struct,
    pub _fields: Mutex<Vec<(String, LowLevelValue)>>,
    /// `_parentable` state — `_storage`/`_wrparent`/… on the container
    /// object (lltype.py). Owned inline by the Core.
    pub(crate) _parentable: Parentable,
}

#[derive(Clone, Debug)]
pub struct _struct(pub(crate) Arc<StructCore>);

impl std::ops::Deref for _struct {
    type Target = StructCore;
    fn deref(&self) -> &StructCore {
        &self.0
    }
}

impl _struct {
    /// `_struct.__init__` (lltype.py): fresh container, live storage.
    pub(crate) fn from_parts(TYPE: Struct, fields: Vec<(String, LowLevelValue)>) -> Self {
        _struct(Arc::new(StructCore {
            TYPE,
            _fields: Mutex::new(fields),
            _parentable: Parentable::new_inline(),
        }))
    }

    /// `id(self)` / `is` container identity (lltype.py _identityhash) — the
    /// `Arc` allocation address. Stable for the lifetime of the `Arc`;
    /// every value-clone shares the same `Arc`, hence the same identity.
    pub fn identity(&self) -> usize {
        Arc::as_ptr(&self.0) as *const () as usize
    }
}

/// `_array.items` is wrapped in `Arc<Mutex<...>>` for the same shared-
/// storage discipline as `_struct._fields` — see the `_struct` doc
/// above for the parity rationale.
#[derive(Debug)]
pub struct ArrayCore {
    pub TYPE: ArrayContainer,
    pub items: Mutex<Vec<LowLevelValue>>,
    /// `_parentable` state (lltype.py). Owned inline by the Core.
    pub(crate) _parentable: Parentable,
}

#[derive(Clone, Debug)]
pub struct _array(pub(crate) Arc<ArrayCore>);

impl std::ops::Deref for _array {
    type Target = ArrayCore;
    fn deref(&self) -> &ArrayCore {
        &self.0
    }
}

impl _array {
    /// `_array.__init__` (lltype.py): fresh container, live storage.
    pub(crate) fn from_parts(TYPE: ArrayContainer, items: Vec<LowLevelValue>) -> Self {
        _array(Arc::new(ArrayCore {
            TYPE,
            items: Mutex::new(items),
            _parentable: Parentable::new_inline(),
        }))
    }

    /// `id(self)` / `is` container identity (lltype.py _identityhash) — the
    /// `Arc` allocation address. Stable for the lifetime of the `Arc`;
    /// every value-clone shares the same `Arc`, hence the same identity.
    pub fn identity(&self) -> usize {
        Arc::as_ptr(&self.0) as *const () as usize
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ArrayContainer {
    Array(Array),
    FixedSizeArray(FixedSizeArray),
}

/// `repr` of a string given as its characters: the quote is `'`, or `"`
/// around a string with a `'` and no `"`.
fn repr_str(prefix: &str, codes: &[u32]) -> String {
    let has = |quote: char| codes.contains(&quote.into());
    let quote = if has('\'') && !has('"') { '"' } else { '\'' };
    let mut body = String::new();
    for &code in codes {
        body += &match code {
            0x09 => "\\t".to_string(),
            0x0a => "\\n".to_string(),
            0x0d => "\\r".to_string(),
            0x5c => "\\\\".to_string(),
            _ if code == u32::from(quote) => format!("\\{quote}"),
            0x20..=0x7e => char::from_u32(code).unwrap().to_string(),
            0..=0xff => format!("\\x{code:02x}"),
            0x100..=0xffff => format!("\\u{code:04x}"),
            _ => format!("\\U{code:08x}"),
        };
    }
    format!("{prefix}{quote}{body}{quote}")
}

/// `r_longfloat` has no `__repr__`, so this is `object`'s.
fn repr_longfloat(value: &u64) -> String {
    format!("<rpython.rlib.rarithmetic.r_longfloat object at {value:p}>")
}

/// `repr` of a constant: the containers show the `repr` of their items.
fn repr_const(value: &ConstValue) -> String {
    let all = |items: &[ConstValue]| items.iter().map(repr_const).collect::<Vec<_>>().join(", ");
    match value {
        ConstValue::Bool(true) => "True".to_string(),
        ConstValue::Bool(false) => "False".to_string(),
        ConstValue::UInt(_)
        | ConstValue::Int128(_)
        | ConstValue::UInt128(_)
        | ConstValue::Long(_)
        | ConstValue::RInt(..) => format!("{value}L"),
        ConstValue::Float(bits) => repr_float(f64::from_bits(*bits)),
        ConstValue::SingleFloat(bits) => {
            format!("r_singlefloat({})", str_float(f32::from_bits(*bits).into()))
        }
        ConstValue::LongFloat(value) => repr_longfloat(value),
        ConstValue::ByteStr(value) => {
            repr_str("", &value.iter().map(|&c| c.into()).collect::<Vec<_>>())
        }
        ConstValue::UniStr(value) => {
            repr_str("u", &value.chars().map(u32::from).collect::<Vec<_>>())
        }
        ConstValue::UniChar(code) => repr_str("u", &[*code]),
        ConstValue::Tuple(items) if items.len() == 1 => format!("({},)", all(items)),
        ConstValue::Tuple(items) => format!("({})", all(items)),
        ConstValue::List(items) => format!("[{}]", all(items)),
        ConstValue::Dict(items) => {
            let item = |(key, value)| format!("{}: {}", repr_const(key), repr_const(value));
            format!(
                "{{{}}}",
                items.iter().map(item).collect::<Vec<_>>().join(", ")
            )
        }
        ConstValue::ModuleDict(dict) => repr_const(&ConstValue::Dict(Arc::new(
            dict.items().into_iter().collect(),
        ))),
        ConstValue::LowLevelType(T) => format!("<{T}>"),
        ConstValue::LLPtr(ptr) => format!("<{ptr}>"),
        ConstValue::Repr(repr) => repr.as_repr().repr_string(),
        value => value.to_string(),
    }
}

/// `str(_hints)`: the `repr` of a dict.
fn str_hints(hints: &frozendict<ConstValue>) -> String {
    let items = hints.iter();
    let items = items.map(|(name, value)| (ConstValue::byte_str(name.as_str()), value.clone()));
    repr_const(&ConstValue::Dict(Arc::new(items.collect())))
}

/// `repr` of a float: the shortest digits, and a signed exponent of at least
/// two digits.
fn repr_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    let digits = format!("{value:?}");
    match digits.split_once('e') {
        Some((mantissa, exponent)) => {
            let exponent: i32 = exponent.parse().expect("an exponent");
            let sign = if exponent < 0 { '-' } else { '+' };
            format!("{mantissa}e{sign}{:02}", exponent.abs())
        }
        None => digits,
    }
}

/// `str` of a float: `'%.12g'`, with `.0` after an integer.
fn str_float(value: f64) -> String {
    if !value.is_finite() {
        return repr_float(value);
    }
    let short = |digits: &str| {
        let digits = digits.trim_end_matches('0');
        digits.strip_suffix('.').unwrap_or(digits).to_string()
    };
    let digits = format!("{value:.11e}");
    let (mantissa, exponent) = digits.split_once('e').expect("an exponent");
    let exponent: i32 = exponent.parse().expect("an exponent");
    match exponent {
        -4..=10 => {
            let digits = short(&format!("{value:.*}", (11 - exponent) as usize));
            let point = if digits.contains('.') { "" } else { ".0" };
            format!("{digits}{point}")
        }
        11 => format!("{value:.0}.0"),
        _ => {
            let sign = if exponent < 0 { '-' } else { '+' };
            format!("{}e{sign}{:02}", short(mantissa), exponent.abs())
        }
    }
}

impl LowLevelValue {
    /// `repr(value)` of a container cell.
    fn _repr(&self) -> String {
        match self {
            LowLevelValue::Void => "None".to_string(),
            LowLevelValue::Signed(n) => n.to_string(),
            // `base_int` is a `long`.
            LowLevelValue::Unsigned(n) => format!("{n}L"),
            LowLevelValue::SignedLongLongLong(n) => format!("{n}L"),
            LowLevelValue::UnsignedLongLongLong(n) => format!("{n}L"),
            LowLevelValue::Number(_, n) => format!("{n}L"),
            LowLevelValue::Bool(true) => "True".to_string(),
            LowLevelValue::Bool(false) => "False".to_string(),
            LowLevelValue::Float(bits) => repr_float(f64::from_bits(*bits)),
            LowLevelValue::SingleFloat(bits) => {
                format!("r_singlefloat({})", str_float(f32::from_bits(*bits).into()))
            }
            LowLevelValue::LongFloat(value) => repr_longfloat(value),
            LowLevelValue::Char(c) => repr_str("", &[(*c).into()]),
            LowLevelValue::UniChar(code) => repr_str("u", &[*code]),
            LowLevelValue::Uninitialized(cell) => format!("<Uninitialized <{}>>", cell.TYPE),
            LowLevelValue::Struct(obj) => format!("<{obj}>"),
            LowLevelValue::Array(obj) => format!("<{obj}>"),
            LowLevelValue::Opaque(obj) => format!("<{obj}>"),
            LowLevelValue::Ptr(ptr) => format!("<{ptr}>"),
            LowLevelValue::Address(_address::Null) => "<fakeaddr NULL>".to_string(),
            LowLevelValue::Address(_address::Fake(ptr)) => format!("<fakeaddr {ptr}>"),
            LowLevelValue::Address(_address::IntCast(n)) => format!("<fakeaddr {n}>"),
            LowLevelValue::InteriorPtr(ptr) => format!("{ptr:?}"),
        }
    }
}

/// The shared shape of `_struct._str_fields` and `_array.__str__`: past
/// `max` items, the first `head` and the last `tail` around a `(...)`.
fn str_items<T>(
    items: &[T],
    (max, head, tail): (usize, usize, usize),
    item: impl Fn(&T) -> String,
) -> String {
    let shown: Vec<String> = if items.len() > max {
        let (first, last) = (&items[..head], &items[items.len() - tail..]);
        let skipped = std::iter::once("(...)".to_string());
        let first = first.iter().map(&item);
        first.chain(skipped).chain(last.iter().map(&item)).collect()
    } else {
        items.iter().map(&item).collect()
    };
    shown.join(", ")
}

/// `_struct._str_fields`: a field that is no primitive is `...`.
fn str_fields(fields: &[(String, LowLevelValue)], is_primitive: impl Fn(&str) -> bool) -> String {
    str_items(fields, (10, 5, 1), |(name, value)| {
        let value = if is_primitive(name) {
            value._repr()
        } else {
            "...".to_string()
        };
        format!("{name}={value}")
    })
}

impl _struct {
    fn _str_fields(&self) -> String {
        let fields = self._fields.lock().clone();
        str_fields(&fields, |name| {
            self.TYPE._flds.get(name).is_some_and(|T| T.is_primitive())
        })
    }
}

/// `_struct.__str__`.
impl fmt::Display for _struct {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "struct {} {{ {} }}", self.TYPE._name, self._str_fields())
    }
}

impl _array {
    /// `_struct._str_fields` of a `_fixedsizearray`.
    fn _str_fields(&self, array_t: &FixedSizeArray) -> String {
        let items = self.items.lock().clone();
        let named = |(i, value)| (format!("item{i}"), value);
        let fields: Vec<_> = items.into_iter().enumerate().map(named).collect();
        str_fields(&fields, |_| array_t.OF.is_primitive())
    }
}

/// `_array.__str__`, and `_struct.__str__` of a `_fixedsizearray`.
impl fmt::Display for _array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let array_t = match &self.TYPE {
            ArrayContainer::Array(array_t) => array_t,
            ArrayContainer::FixedSizeArray(array_t) => {
                let fields = self._str_fields(array_t);
                return write!(f, "struct array{} {{ {fields} }}", array_t.length);
            }
        };
        let items = self.items.lock().clone();
        let items = str_items(&items, (20, 12, 5), |item| match item {
            LowLevelValue::Uninitialized(_) => "#".to_string(),
            LowLevelValue::Struct(item) if array_t._anonym_struct => {
                format!("{{{}}}", item._str_fields())
            }
            LowLevelValue::Struct(item) => {
                format!("{} {{{}}}", item.TYPE._name, item._str_fields())
            }
            LowLevelValue::Array(item) => match &item.TYPE {
                ArrayContainer::FixedSizeArray(of) => {
                    format!("array{} {{{}}}", of.length, item._str_fields(of))
                }
                ArrayContainer::Array(_) => format!("<{item}>"),
            },
            item => item._repr(),
        });
        write!(f, "array [ {items} ]")
    }
}

/// `_opaque.__str__`: `OpaqueType.__name__` is the tag.
impl fmt::Display for _opaque {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = self._name.as_deref().unwrap_or("?");
        write!(f, "{} {name}", self.TYPE.tag)
    }
}

/// `_subarray.__str__`.
impl fmt::Display for _subarray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let link = self._parentable.parent.lock();
        let link = link.as_ref().expect("a _subarray always has a parent");
        let alive = link.wrparent.upgrade().is_some();
        let index = match &link.parent_index {
            ParentIndex::Item(index) => index.to_string(),
            ParentIndex::Field(name) if alive => {
                repr_str("", &name.chars().map(u32::from).collect::<Vec<_>>())
            }
            ParentIndex::Field(name) => name.clone(),
        };
        if alive {
            write!(f, "_subarray at {index} in {}", link.parent_type)
        } else {
            write!(f, "_subarray at {index} in already freed")
        }
    }
}

/// `_struct.__str__` of an `_endmarker_struct`, which never holds a field.
impl fmt::Display for _endmarker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fields = str_items(&self.TYPE._names, (10, 5, 1), |name| {
            let primitive = self.TYPE._flds.get(name).is_some_and(|T| T.is_primitive());
            let value = if primitive {
                "'<uninitialized>'"
            } else {
                "..."
            };
            format!("{name}={value}")
        });
        write!(f, "struct {} {{ {fields} }}", self.TYPE._name)
    }
}

/// `_wref.__str__`.
impl fmt::Display for _wref {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let obj = match &*self._obref {
            PtrObj::Strong(obj) => Some(obj.clone()),
            PtrObj::Weak(obj) => obj.upgrade(),
            PtrObj::Null | PtrObj::Delayed(_) => None,
        };
        match obj {
            Some(obj) => write!(f, "wref -> {obj}"),
            None => f.write_str("wref -> None"),
        }
    }
}

/// `str` of the containers. `_arraylenref` defines no `__str__`: the text of
/// a plain object.
impl fmt::Display for _ptr_obj {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            _ptr_obj::Struct(obj) => obj.fmt(f),
            _ptr_obj::Array(obj) => obj.fmt(f),
            _ptr_obj::Opaque(obj) => obj.fmt(f),
            _ptr_obj::Func(func) => write!(f, "fn {}", func._name),
            _ptr_obj::Wref(wref) => wref.fmt(f),
            _ptr_obj::Subarray(obj) => obj.fmt(f),
            _ptr_obj::ArrayLenRef(obj) => {
                write!(
                    f,
                    "<rpython.rtyper.lltypesystem.lltype._arraylenref object at {:#x}>",
                    obj._identity
                )
            }
            _ptr_obj::EndMarker(obj) => obj.fmt(f),
            _ptr_obj::IntCast(n) => n.fmt(f),
        }
    }
}

/// `_ptr.__str__`.
impl fmt::Display for _ptr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let obj = match self._resolved_ptr()._obj0 {
            PtrObj::Null => return f.write_str("* None"),
            PtrObj::Delayed(_) => return f.write_str("* delayed!"),
            PtrObj::Strong(obj) => Some(obj),
            PtrObj::Weak(obj) => obj.upgrade(),
        };
        // `self._obj` raises `RuntimeError` for a container that was freed or
        // whose parent was collected.
        match obj.filter(|obj| obj._try_check().is_ok()) {
            Some(obj) => write!(f, "* {obj}"),
            None => write!(f, "* DEAD {}", self._TYPE.TO),
        }
    }
}

/// `id(obj)` of a container `malloc` returned.
impl leakfinder::Tracked for _ptr_obj {
    fn id(&self) -> usize {
        match self {
            _ptr_obj::Struct(s) => s.identity(),
            _ptr_obj::Array(a) => a.identity(),
            _ptr_obj::Opaque(o) => o.identity(),
            other => panic!("{other:?} is not a malloc'ed container"),
        }
    }

    fn eq_object(&self, other: &dyn leakfinder::Tracked) -> bool {
        (other as &dyn std::any::Any).downcast_ref::<Self>() == Some(self)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum _ptr_obj {
    Func(_func),
    Struct(_struct),
    Array(_array),
    Opaque(_opaque),
    Wref(_wref),
    /// `_subarray` interior view (lltype.py), built by
    /// `direct_fieldptr`/`direct_arrayitems`/`direct_ptradd`.
    Subarray(_subarray),
    /// `_arraylenref` array-length pseudo-reference (lltype.py), built by
    /// `ArrayLengthOffset.ref`.
    ArrayLenRef(_arraylenref),
    /// `_endmarker_struct` end-of-array sentinel (lltype.py:168), built by
    /// `ItemOffset.ref` for a reference exactly to the array end.
    EndMarker(_endmarker),
    /// Tagged-integer pointer payload — `_ptr(PTRTYPE, oddint, solid=True)`
    /// stores the bare odd integer in `_obj0` (lltype.py,
    /// `cast_int_to_ptr`). Upstream `_obj0` is a plain `int` here; modeled as
    /// a dedicated variant since the int is not a container. Consumed by
    /// `_cast_to_int` (lltype.py) and round-tripped through
    /// `cast_adr_to_ptr` of a `cast_int_to_adr` tagged address.
    IntCast(i64),
}

/// `_parentable._wrparent = weakref.ref(parent)` (lltype.py). A weak
/// handle to a parent container — one of the three `_parentable` subclasses
/// (`_struct`/`_array`/`_opaque`). Held weak so the child→parent link does
/// not keep the parent alive; `_parentstructure`/`_was_freed` upgrade it and
/// raise "already garbage collected parent" when it is gone (lltype.py).
#[derive(Clone, Debug)]
pub enum WeakContainer {
    Struct(std::sync::Weak<StructCore>),
    Array(std::sync::Weak<ArrayCore>),
    Opaque(std::sync::Weak<OpaqueCore>),
    /// The `_parentable` state is what the clones of a `_subarray` share.
    Subarray {
        identity: usize,
        TYPE: FixedSizeArray,
        parentable: std::sync::Weak<Parentable>,
    },
}

impl WeakContainer {
    /// `weakref.ref(parent)` — downgrade a strong container handle.
    /// `CONST_STR_CACHE` / `CONST_UNICODE_CACHE` store this weak value
    /// (`WeakValueDictionary`, `BaseLLStringRepr.convert_const`).
    pub(crate) fn downgrade(obj: &_ptr_obj) -> Option<WeakContainer> {
        match obj {
            _ptr_obj::Struct(s) => Some(WeakContainer::Struct(Arc::downgrade(&s.0))),
            _ptr_obj::Array(a) => Some(WeakContainer::Array(Arc::downgrade(&a.0))),
            _ptr_obj::Opaque(o) => Some(WeakContainer::Opaque(Arc::downgrade(&o.0))),
            _ptr_obj::Subarray(s) => Some(WeakContainer::Subarray {
                identity: s._identity,
                TYPE: s.TYPE.clone(),
                parentable: Arc::downgrade(&s._parentable),
            }),
            _ => None,
        }
    }

    /// Upgrade back to the strong container, or `None` if collected.
    /// A `None` upgrade is `WeakValueDictionary`'s `KeyError`.
    pub(crate) fn upgrade(&self) -> Option<_ptr_obj> {
        match self {
            WeakContainer::Struct(w) => w.upgrade().map(|c| _ptr_obj::Struct(_struct(c))),
            WeakContainer::Array(w) => w.upgrade().map(|c| _ptr_obj::Array(_array(c))),
            WeakContainer::Opaque(w) => w.upgrade().map(|c| _ptr_obj::Opaque(_opaque(c))),
            WeakContainer::Subarray {
                identity,
                TYPE,
                parentable,
            } => parentable.upgrade().map(|parentable| {
                _ptr_obj::Subarray(_subarray {
                    _identity: *identity,
                    TYPE: TYPE.clone(),
                    _parentable: parentable,
                })
            }),
        }
    }
}

/// `weakref.WeakKeyDictionary` with containers as keys, which compare by
/// identity.
///
/// A `Weak` runs nothing when its target dies, so the entries of dead keys go
/// at the next growth. An entry of a freed key goes then too, as in
/// `_subarray._cleanup_cache`: every use of a freed container raises.
pub(crate) struct WeakKeyDictionary<V> {
    /// The `Weak` keeps the address that is the identity from being reused.
    data: HashMap<usize, (WeakContainer, V)>,
    /// The number of entries at which the dead ones are looked for.
    limit: usize,
}

impl<V> Default for WeakKeyDictionary<V> {
    fn default() -> Self {
        WeakKeyDictionary {
            data: HashMap::new(),
            limit: 16,
        }
    }
}

impl<V> WeakKeyDictionary<V> {
    /// `self.setdefault(key, make())`.
    pub(crate) fn setdefault(&mut self, key: &_ptr_obj, make: impl FnOnce() -> V) -> &mut V {
        let identity = match key {
            _ptr_obj::Struct(s) => s.identity(),
            _ptr_obj::Array(a) => a.identity(),
            _ptr_obj::Subarray(s) => s._identity,
            other => panic!("{other:?} is not the parent of an interior container"),
        };
        if self.data.len() >= self.limit && !self.data.contains_key(&identity) {
            self.remove_dead();
            self.limit = (self.data.len() * 2).max(16);
        }
        let entry = self.data.entry(identity).or_insert_with(|| {
            let key = WeakContainer::downgrade(key).expect("a parent has a weak form");
            (key, make())
        });
        &mut entry.1
    }

    fn remove_dead(&mut self) {
        self.data.retain(|_, (key, _)| {
            key.upgrade()
                .is_some_and(|container| container._try_check().is_ok())
        });
    }
}

/// `_ptr._obj0` slot (lltype.py `_obj0` attribute). `_setobj`
/// (lltype.py) classifies the target into one of these forms when
/// a pointer is set:
/// * `Null` — `pointing_to is None`.
/// * `Strong(obj)` — solid pointer, or `_T._gckind != 'raw'`, or a
///   `FuncType` pointer; `_obj0 = pointing_to` keeps the container alive.
/// * `Weak(wref)` — a raw, non-solid, non-func container; `_obj0 =
///   weakref.ref(pointing_to)` so the pointer does not keep it alive.
/// * `Delayed` — a forward `DelayedPointer` whose target is not yet known.
#[derive(Clone, Debug)]
pub enum PtrObj {
    Null,
    Strong(_ptr_obj),
    Weak(WeakContainer),
    Delayed(DelayedPointer),
}

#[derive(Debug)]
pub struct OpaqueCore {
    pub TYPE: OpaqueType,
    /// Optional human-readable name — `_opaque(TYPE, _name=name, **attrs)`
    /// kwarg upstream (used by `opaqueptr` to mint named containers such
    /// as `GCSTRUCT._runtime_type_info`). Plain `_opaque(TYPE)` defaults
    /// to the upstream `"?"` marker.
    pub _name: Option<String>,
    /// Upstream `opaqueptr(..., about=self)` stores the source type on
    /// the opaque itself (`lltype.py`).
    pub about: Option<LowLevelType>,
    /// Upstream `_attach_runtime_type_info_funcptr()` stores validated
    /// helper pointers directly on the RTTI opaque (`lltype.py`):
    /// `self._runtime_type_info.query_funcptr = funcptr`. The store mutates
    /// the existing opaque in place, so these are `Mutex` cells behind the
    /// shared `Arc<OpaqueCore>` — the funcptr attach keeps the opaque's
    /// `Arc::as_ptr` identity, matching `id(self._runtime_type_info)`.
    pub query_funcptr: Mutex<Option<Box<_ptr>>>,
    pub destructor_funcptr: Mutex<Option<Box<_ptr>>>,
    /// `cast_opaque_ptr(..., 'hidden', container=..., ORIGTYPE=...,
    /// solid=...)` stores the original container and its pointer type on
    /// the opaque so a later opaque→concrete cast can rebuild the real
    /// pointer (`lltype.py`). `None` on every other opaque.
    pub container: Option<Box<_ptr_obj>>,
    pub ORIGTYPE: Option<LowLevelType>,
    pub solid: bool,
    /// `_parentable` state (lltype.py); `_opaque` is a
    /// `_parentable` (lltype.py). Owned inline by the Core.
    pub(crate) _parentable: Parentable,
}

#[derive(Clone, Debug)]
pub struct _opaque(pub(crate) Arc<OpaqueCore>);

impl std::ops::Deref for _opaque {
    type Target = OpaqueCore;
    fn deref(&self) -> &OpaqueCore {
        &self.0
    }
}

impl _opaque {
    /// `_opaque.__init__` (lltype.py): fresh container, live storage.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_parts(
        TYPE: OpaqueType,
        _name: Option<String>,
        about: Option<LowLevelType>,
        query_funcptr: Option<Box<_ptr>>,
        destructor_funcptr: Option<Box<_ptr>>,
        container: Option<Box<_ptr_obj>>,
        ORIGTYPE: Option<LowLevelType>,
        solid: bool,
    ) -> Self {
        _opaque(Arc::new(OpaqueCore {
            TYPE,
            _name,
            about,
            query_funcptr: Mutex::new(query_funcptr),
            destructor_funcptr: Mutex::new(destructor_funcptr),
            container,
            ORIGTYPE,
            solid,
            _parentable: Parentable::new_inline(),
        }))
    }
}

#[derive(Clone, Debug)]
pub struct _interior_ptr {
    pub _T: LowLevelType,
    pub _parent: LowLevelValue,
    pub _offsets: Vec<InteriorOffset>,
}

impl PartialEq for _interior_ptr {
    fn eq(&self, other: &Self) -> bool {
        self._try_eq(other)
            .unwrap_or_else(|exception| panic!("{exception}"))
    }
}

impl Eq for _interior_ptr {}

impl _func {
    /// RPython `_abstract_ptr.__call__` / `_func` arg validation
    /// (`lltype.py`). Arity mismatch and per-arg type
    /// mismatch raise `TypeError`; a None `_callable` raises
    /// `RuntimeError`. The Rust port models `_callable` as an optional
    /// shared name (`Arc<str>`) rather than a real closure, so the
    /// return value is the result type's default — matching the
    /// `_container_example` closure `def ex(*args): return self.RESULT._defl()`.
    pub fn call(&self, args: &[LowLevelValue]) -> LowLevelValue {
        if args.len() != self.TYPE.args.len() {
            panic!(
                "calling {:?} with wrong argument number: got {}, expected {}",
                self.TYPE,
                args.len(),
                self.TYPE.args.len(),
            );
        }
        for (i, (arg, expected)) in args.iter().zip(self.TYPE.args.iter()).enumerate() {
            let got = typeOf_value(arg);
            if got == *expected {
                continue;
            }
            // upstream lltype.py:1357-1376 special cases:
            // - Void arg: `ARG == Void` accepts any value.
            // - Pointer arg expected, None actual: accepted.
            // - ContainerType expected, Ptr(ContainerType) actual:
            //   accepted (backends unwrap).
            if matches!(expected, LowLevelType::Void) {
                continue;
            }
            if matches!(expected, LowLevelType::Ptr(_)) && matches!(arg, LowLevelValue::Void) {
                continue;
            }
            if expected.is_container_type()
                && let LowLevelValue::Ptr(ptr) = arg
            {
                let expected_ptr = LowLevelType::Ptr(Box::new(Ptr {
                    TO: match expected {
                        LowLevelType::Func(t) => PtrTarget::Func((**t).clone()),
                        LowLevelType::Struct(t) => PtrTarget::Struct((**t).clone()),
                        LowLevelType::Array(t) => PtrTarget::Array((**t).clone()),
                        LowLevelType::FixedSizeArray(t) => PtrTarget::FixedSizeArray((**t).clone()),
                        LowLevelType::Opaque(t) => PtrTarget::Opaque((**t).clone()),
                        LowLevelType::ForwardReference(t) => {
                            PtrTarget::ForwardReference((**t).clone())
                        }
                        _ => unreachable!(),
                    },
                }));
                if expected_ptr == LowLevelType::Ptr(Box::new(ptr._TYPE.clone())) {
                    continue;
                }
            }
            panic!(
                "calling {:?} with wrong argument type at index {}: expected {:?}, got {:?}",
                self.TYPE, i, expected, got
            );
        }
        if self._callable.is_none() {
            panic!("calling undefined function {:?}", self._name);
        }
        self.TYPE.result._defl()
    }
}

/// Upstream `_container` inherits Python `object`'s identity-based
/// `__eq__` / `__hash__` (`lltype.py`); two containers compare
/// equal iff they are the same Python object (`id(self) == id(other)`).
/// The `Arc`-backed containers (`_struct` / `_array` / `_opaque`) derive
/// `is`-identity from `Arc::as_ptr` directly (see `_struct::identity`),
/// matching `lltype.py`. This counter only serves the remaining
/// `#[derive(Clone)]` value containers (`_subarray`, `_arraylenref`,
/// `_endmarker`, `_wref`) that are not yet behind an `Arc`: cloning such a
/// value must keep the same identity, which a stored counter (not the
/// address of a freely-duplicated body) provides.
fn fresh_low_level_container_identity() -> usize {
    static NEXT_LOW_LEVEL_CONTAINER_ID: AtomicUsize = AtomicUsize::new(1);
    NEXT_LOW_LEVEL_CONTAINER_ID.fetch_add(1, Ordering::Relaxed)
}

fn fresh_low_level_pointer_identity() -> u64 {
    static NEXT_LOW_LEVEL_POINTER_ID: AtomicUsize = AtomicUsize::new(1);
    NEXT_LOW_LEVEL_POINTER_ID.fetch_add(1, Ordering::Relaxed) as u64
}

/// Shared, clone-aliased `_parentable` state — upstream
/// `class _parentable(_container)` slots `_storage`, `_wrparent`,
/// `_parent_type`, `_parent_index` (lltype.py). Held behind an
/// `Arc` so every value-clone of a container observes `_free` and the
/// parent link, exactly the way Python's reference objects share one
/// `__dict__`. `_struct`/`_array`/`_opaque` each embed one — they are the
/// three `_parentable` subclasses (`_func`/`_wref` are plain
/// `_container`s, lltype.py, and carry no `Parentable`).
#[derive(Debug)]
pub struct Parentable {
    /// `_storage` (lltype.py:1663): `true` = live (upstream "use default
    /// storage"), `false` = freed (upstream `None`). The ctypes-object
    /// variant is not modeled (ll2ctypes is dead in pyre). `AtomicBool`
    /// keeps the hot `_check`/`_was_freed` read off a mutex.
    storage_live: std::sync::atomic::AtomicBool,
    /// `_wrparent`/`_parent_type`/`_parent_index`/`_keepparent`
    /// (lltype.py), installed by `_setparentstructure`.
    parent: Mutex<Option<ParentLink>>,
}

/// `_parentable._wrparent` + `_parent_type` + `_parent_index` + `_keepparent`
/// (lltype.py).
struct ParentLink {
    /// `_wrparent = weakref.ref(parent)` (lltype.py) — a weak handle to
    /// the parent *container object* (`_struct`/`_array`/`_opaque`), upgraded
    /// by `_parentstructure()` (lltype.py) so `parentlink` /
    /// `_normalizedcontainer` / `_cast_to` up-casts can re-point at its
    /// inlined fields. `None` after the parent is collected.
    wrparent: WeakContainer,
    /// `_parent_type` (lltype.py) — `typeOf(parent)`. Read by the
    /// `_cast_to` up-cast walk (the widened-to type check) and the
    /// error-message/normalizedcontainer hints.
    parent_type: LowLevelType,
    /// `_parent_index` (lltype.py:1696) — the field name or item index that
    /// holds this sub-container inside the parent.
    parent_index: ParentIndex,
    /// `_keepparent` (lltype.py:1697-1702) — a strong ref to the parent kept
    /// only when this child is the parent's first inlined field of matching
    /// `_gckind`, so the shared allocation stays alive as long as the child.
    /// `None` otherwise.
    keepparent: Option<_ptr_obj>,
}

impl std::fmt::Debug for ParentLink {
    /// Non-recursive: `wrparent` is a `Weak` so printing it does not recurse
    /// into the target. `keepparent` (when `Some`) is a strong `_ptr_obj` to
    /// the parent container; that container's own `ParentLink` could chain
    /// further up, making the depth unbounded for deep struct hierarchies.
    /// Show only the type/index slots, like upstream's `_parent_type`/
    /// `_parent_index`; omit `wrparent`/`keepparent`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParentLink")
            .field("parent_type", &self.parent_type)
            .field("parent_index", &self.parent_index)
            .finish_non_exhaustive()
    }
}

/// `_parent_index` (lltype.py:1696): a struct field name or an array item
/// index. Inner values are read by the deferred `_parentstructure()` walk
/// (see [`ParentLink::parent_index`]). The item index is signed: a
/// `direct_ptradd` backward shift produces a `_subarray` at `base + n < 0`
/// (lltype.py), which only fails when actually dereferenced out of
/// bounds, not when the interior pointer is built.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ParentIndex {
    Field(String),
    Item(i64),
}

impl Parentable {
    /// `_parentable.__init__` (lltype.py) — fresh container,
    /// live storage, no parent.
    fn new() -> Arc<Self> {
        Arc::new(Self::new_inline())
    }

    /// Inline (non-Arc) ctor — the Core now owns the `Parentable` directly.
    fn new_inline() -> Self {
        Parentable {
            storage_live: std::sync::atomic::AtomicBool::new(true),
            parent: Mutex::new(None),
        }
    }

    /// `_parentable._was_freed` (lltype.py): freed iff this
    /// container's own storage was freed, or — walking `_wrparent` — its
    /// parent structure is freed. Raises if the `_wrparent` weakref was
    /// garbage collected.
    fn was_freed(&self) -> bool {
        if !self.storage_live.load(Ordering::Relaxed) {
            return true;
        }
        match &*self.parent.lock() {
            None => false,
            Some(link) => match link.wrparent.upgrade() {
                None => panic!(
                    "accessing sub-container, but already garbage collected parent {:?}",
                    link.parent_type
                ),
                Some(parent) => parentable_of_obj(&parent)
                    .expect("a parent container is always a `_parentable`")
                    .was_freed(),
            },
        }
    }

    /// `_parentable._check` (lltype.py), with the `RuntimeError` it raises as
    /// a result: this container or one around it was freed, or a parent was
    /// collected.
    fn try_check(&self) -> Result<(), String> {
        if !self.storage_live.load(Ordering::Relaxed) {
            return Err("accessing freed container".to_string());
        }
        match &*self.parent.lock() {
            None => Ok(()),
            Some(link) => match link.wrparent.upgrade() {
                None => Err(format!(
                    "accessing sub-container, but already garbage collected parent {:?}",
                    link.parent_type
                )),
                Some(parent) => parent._try_check(),
            },
        }
    }

    /// `_parentable._check` (lltype.py): raises.
    fn check(&self) {
        self.try_check().unwrap_or_else(|err| panic!("{err}"));
    }

    /// `_parentable._free` (lltype.py): `self._check()` (no
    /// double-frees) then `self._storage = None`.
    ///
    /// `_protect`/`_unprotect` (lltype.py) are intentionally not
    /// ported — their sole consumer is `ll2ctypes` (dead in pyre) and the
    /// freed-bit model carries no `_storage` object to round-trip.
    fn free(&self) {
        self.check();
        self.storage_live.store(false, Ordering::Relaxed);
    }

    /// `_parentable._setparentstructure(parent, parentindex)`
    /// (lltype.py). `parent` is the parent container object;
    /// `_wrparent = weakref.ref(parent)`, `_parent_type = typeOf(parent)`.
    /// `_keepparent` keeps a strong ref to the parent only when this child
    /// (`child_type` = `self._TYPE`) is the parent struct's first inlined
    /// field of matching `_gckind`.
    fn set_parent_structure(
        &self,
        child_type: &LowLevelType,
        parent_container: _ptr_obj,
        parent_type: LowLevelType,
        parent_index: ParentIndex,
    ) {
        let wrparent = WeakContainer::downgrade(&parent_container)
            .expect("a parent container is always Struct/Array/Opaque/Subarray");
        // `_keepparent` (lltype.py:1697-1702): keep a strong ref only when the
        // parent is a Struct with names, this child is its first field
        // (`parentindex in (names[0], 0)`), and child and parent share the
        // same `_gckind`. `FixedSizeArray(Struct)` (lltype.py) is a Struct
        // subclass with synthetic field names `item0, item1, …`, so a child
        // inlined as `item0` (`_names[0]`) of a matching-`_gckind` fixedsize
        // array parent also qualifies.
        let same_gckind = child_type._gckind() == parent_type._gckind();
        let is_first_field = match &parent_type {
            // Plain Struct: first field is `_names[0]` (non-empty).
            LowLevelType::Struct(st) => {
                !st._names.is_empty() && parent_first_field_match(&st._names, &parent_index)
            }
            // FixedSizeArray: a real parent always has at least `item0`
            // (`length > 0`); the first item is field `item0`, i.e. the
            // integer-`0` disjunct of upstream `(names[0], 0)`.
            LowLevelType::FixedSizeArray(arr) => {
                arr.length > 0 && parent_index == ParentIndex::Field("item0".to_string())
            }
            _ => false,
        };
        let keepparent = if is_first_field && same_gckind {
            Some(parent_container.clone())
        } else {
            None
        };
        *self.parent.lock() = Some(ParentLink {
            wrparent,
            parent_type,
            parent_index,
            keepparent,
        });
    }

    /// `_parentable._parentstructure(check=True)` (lltype.py): hand
    /// back the parent container object, running its `_check()` first when
    /// `check`. `None` for a container with no parent link.
    fn parentstructure(&self, check: bool) -> Option<_ptr_obj> {
        let guard = self.parent.lock();
        let link = guard.as_ref()?;
        let parent = match link.wrparent.upgrade() {
            None => panic!(
                "accessing sub-container, but already garbage collected parent {:?}",
                link.parent_type
            ),
            Some(parent) => parent,
        };
        if check {
            parentable_of_obj(&parent)
                .expect("a parent container is always a `_parentable`")
                .check();
        }
        Some(parent)
    }

    /// `container._keepparent = container._parentstructure()` (constfold.py:
    /// 137, `fixup_solid`). Forces a strong ref to the (upgraded) parent
    /// regardless of the first-field/`_gckind` rule `set_parent_structure`
    /// applies, so a pointer to an inlined part keeps the whole parent alive.
    /// No-op when the container has no parent link (`_parentstructure()` is
    /// `None`), matching `_keepparent = None`.
    fn force_keepparent(&self) {
        let parent = self.parentstructure(false);
        if let Some(link) = self.parent.lock().as_mut() {
            link.keepparent = parent;
        }
    }

    /// `_parentable._parent_index` (lltype.py) — `self`'s field name or
    /// item index inside its parent, or `None` when unparented.
    fn parent_index(&self) -> Option<ParentIndex> {
        self.parent.lock().as_ref().map(|l| l.parent_index.clone())
    }

    /// `_parentable._parent_type` (lltype.py) — `typeOf(parent)`, or
    /// `None` when unparented. Read by the `_cast_to` up-cast walk to check
    /// the widened-to type against `PTRTYPE.TO`.
    fn parent_type(&self) -> Option<LowLevelType> {
        self.parent.lock().as_ref().map(|l| l.parent_type.clone())
    }
}

/// The shared `_parentable` state of a container *object* (`_struct`/
/// `_array`/`_opaque`), or `None` for the non-parentable `_func`/`_wref`.
/// Companion to [`parentable_of`] for the `_ptr_obj` (pointed-to container)
/// representation that `_parentstructure` hands back.
/// `parentindex in (self._parent_type._names[0], 0)` (lltype.py): the
/// child is the parent struct's first field — either its first named field,
/// or item index 0. `names` is the parent struct's `_names` (non-empty).
fn parent_first_field_match(names: &[String], parent_index: &ParentIndex) -> bool {
    match parent_index {
        ParentIndex::Field(name) => name == &names[0],
        ParentIndex::Item(i) => *i == 0,
    }
}

fn parentable_of_obj(obj: &_ptr_obj) -> Option<&Parentable> {
    match obj {
        _ptr_obj::Struct(s) => Some(&s._parentable),
        _ptr_obj::Array(a) => Some(&a._parentable),
        _ptr_obj::Opaque(o) => Some(&o._parentable),
        _ptr_obj::Subarray(s) => Some(&*s._parentable),
        _ptr_obj::EndMarker(e) => Some(&*e._parentable),
        // `_arraylenref` is a `_parentable` upstream (lltype.py) but is
        // modeled here without one: it never sets a parent link and is never
        // itself a parent of inlined children, so the parent-chain walk would
        // see an empty link either way. STRUCTURAL DEVIATION (not functional):
        // converging means adding an empty `_parentable` and reconciling the
        // explicit `_ptr_obj::ArrayLenRef` arms that currently assume it is not
        // a parentable (`arraylenref has no container parent`). A tagged-int
        // payload (`cast_int_to_ptr`) is a bare integer, not a container.
        _ptr_obj::Func(_) | _ptr_obj::Wref(_) | _ptr_obj::ArrayLenRef(_) | _ptr_obj::IntCast(_) => {
            None
        }
    }
}

/// `getattr(parent, name)` reinterpreted as the inlined sub-container object
/// it holds — the first-field identity probe for the `_cast_to` up-cast
/// (`getattr(parent, PARENTTYPE._names[0]) != struc`, lltype.py). `None`
/// when `parent` is not a `_struct` or the field is not an inlined container.
fn first_field_container(parent: &_ptr_obj, name: &str) -> Option<_ptr_obj> {
    let _ptr_obj::Struct(s) = parent else {
        return None;
    };
    match s._getattr(name, false).ok()? {
        LowLevelValue::Struct(c) => Some(_ptr_obj::Struct(*c)),
        LowLevelValue::Array(c) => Some(_ptr_obj::Array(*c)),
        LowLevelValue::Opaque(c) => Some(_ptr_obj::Opaque(*c)),
        _ => None,
    }
}

/// `top_container(container)` (lltype.py): walk the parent chain to
/// the outermost container that owns the shared allocation. A container with
/// no `_parentable` or no parent link is already the top. Uses `check=false`
/// on the walk — the decision it feeds (`_subarray`'s raw keepalive) only
/// reads the top container's `_gckind`, so a freed-storage check here would be
/// spurious.
pub fn top_container(container: &_ptr_obj) -> _ptr_obj {
    let mut top = container.clone();
    loop {
        let parent = parentable_of_obj(&top).and_then(|p| p.parentstructure(false));
        match parent {
            Some(p) => top = p,
            None => break,
        }
    }
    top
}

/// `parentlink(container)` (lltype.py): the parent container object
/// and the index of `container` within it, or `(None, None)` when `container`
/// has no parent (top-level allocation) or is not a `_parentable`.
pub fn parentlink(container: &_ptr_obj) -> (Option<_ptr_obj>, Option<ParentIndex>) {
    let Some(p) = parentable_of_obj(container) else {
        return (None, None);
    };
    match p.parentstructure(true) {
        Some(parent) => (Some(parent), p.parent_index()),
        None => (None, None),
    }
}

/// The shared `_parentable` state of a `LowLevelValue` that is itself an
/// inlined container (`_struct`/`_array`/`_opaque`), or `None` for a
/// primitive / pointer field. Used to wire `_setparentstructure` at
/// materialization (`_struct`/`_array.__init__` pass `parent=self`).
fn parentable_of(value: &LowLevelValue) -> Option<&Parentable> {
    match value {
        LowLevelValue::Struct(s) => Some(&s._parentable),
        LowLevelValue::Array(a) => Some(&a._parentable),
        LowLevelValue::Opaque(o) => Some(&o._parentable),
        _ => None,
    }
}

/// `typeOf(value)` for a `LowLevelValue` that is itself an inlined container
/// (`_struct`/`_array`/`_opaque`) — the child's `_TYPE`, passed to
/// `_setparentstructure` so the `_keepparent` `_gckind` comparison can run.
/// `None` for a primitive / pointer field.
fn child_container_type(value: &LowLevelValue) -> Option<LowLevelType> {
    match value {
        LowLevelValue::Struct(s) => Some(LowLevelType::Struct(Box::new(s.TYPE.clone()))),
        LowLevelValue::Array(a) => Some(match &a.TYPE {
            ArrayContainer::Array(t) => LowLevelType::Array(Box::new(t.clone())),
            ArrayContainer::FixedSizeArray(t) => LowLevelType::FixedSizeArray(Box::new(t.clone())),
        }),
        LowLevelValue::Opaque(o) => Some(LowLevelType::Opaque(Box::new(o.TYPE.clone()))),
        _ => None,
    }
}

/// `_container._as_ptr(self)` (lltype.py): `_ptr(Ptr(self._TYPE),
/// self, solid)` for an inlined container value (`_struct`/`_array`/
/// `_opaque`). `None` for a non-container `LowLevelValue`. Used by
/// `AddressOffset::ref` to hand back a pointer to a navigated sub-container.
pub(crate) fn container_value_as_ptr(value: &LowLevelValue, solid: bool) -> Option<_ptr> {
    let (obj, target) = match value {
        LowLevelValue::Struct(s) => (
            _ptr_obj::Struct((**s).clone()),
            PtrTarget::Struct(s.TYPE.clone()),
        ),
        LowLevelValue::Array(a) => {
            let target = match &a.TYPE {
                ArrayContainer::Array(t) => PtrTarget::Array(t.clone()),
                ArrayContainer::FixedSizeArray(t) => PtrTarget::FixedSizeArray(t.clone()),
            };
            (_ptr_obj::Array((**a).clone()), target)
        }
        LowLevelValue::Opaque(o) => (
            _ptr_obj::Opaque((**o).clone()),
            PtrTarget::Opaque(o.TYPE.clone()),
        ),
        _ => return None,
    };
    Some(_ptr::new_with_solid(
        Ptr { TO: target },
        Ok(Some(obj)),
        solid,
    ))
}

/// `_struct.__init__` (lltype.py) — build a `_struct` whose
/// inlined sub-container fields link back to it as their `_wrparent`
/// (`parent=self, parentindex=fld`). Single construction path so both
/// `_container_example` and `malloc` wire parent links identically.
fn build_struct(type_: Struct, fields: Vec<(String, LowLevelValue)>) -> _struct {
    // Upstream `_setparentstructure(parent=self, ...)` passes the parent
    // container object, which exists (has identity) before `__init__` runs.
    // Build the `_struct` first, then link each inlined sub-container to it;
    // the clone shares `_fields`/`_parentable` so it is an identity alias.
    let s = _struct::from_parts(type_, fields);
    let parent_obj = _ptr_obj::Struct(s.clone());
    let parent_type = LowLevelType::Struct(Box::new(s.TYPE.clone()));
    for (name, value) in s._fields.lock().iter() {
        if let Some(child) = parentable_of(value) {
            let child_type = child_container_type(value)
                .expect("a `_parentable` field is always a container value");
            child.set_parent_structure(
                &child_type,
                parent_obj.clone(),
                parent_type.clone(),
                ParentIndex::Field(name.clone()),
            );
        }
    }
    s
}

/// `_array.__init__` (lltype.py) and `_fixedsizearray.__init__`
/// (lltype.py) — build an `_array` whose inlined item slots link
/// back to it as their `_wrparent`. A plain `_array` passes the integer
/// item index as `parentindex` (`parent=self, parentindex=j`,
/// lltype.py); a `_fixedsizearray` passes the synthesized field name
/// `"item%d" % j` (`parentindex=fld`, lltype.py).
fn build_array(type_: ArrayContainer, items: Vec<LowLevelValue>) -> _array {
    // Same construction order as `build_struct`: materialize the `_array`,
    // then link each inlined item to the (identity-aliased) parent object.
    let a = _array::from_parts(type_, items);
    let parent_obj = _ptr_obj::Array(a.clone());
    let parent_type = match &a.TYPE {
        ArrayContainer::Array(arr) => LowLevelType::Array(Box::new(arr.clone())),
        ArrayContainer::FixedSizeArray(arr) => LowLevelType::FixedSizeArray(Box::new(arr.clone())),
    };
    let fixedsize = matches!(&a.TYPE, ArrayContainer::FixedSizeArray(_));
    for (j, item) in a.items.lock().iter().enumerate() {
        if let Some(child) = parentable_of(item) {
            let child_type = child_container_type(item)
                .expect("a `_parentable` item is always a container value");
            let parent_index = if fixedsize {
                ParentIndex::Field(format!("item{j}"))
            } else {
                ParentIndex::Item(j as i64)
            };
            child.set_parent_structure(
                &child_type,
                parent_obj.clone(),
                parent_type.clone(),
                parent_index,
            );
        }
    }
    a
}

/// `_subarray._cache`: `TYPE -> weak{ parentarray -> {subarrays} }`.
static SUBARRAY_CACHE: LazyLock<Mutex<HashMap<LowLevelType, WeakKeyDictionary<Subarrays>>>> =
    LazyLock::new(Mutex::default);

type Subarrays = HashMap<ParentIndex, _subarray>;

/// `_arraylenref._cache`: `array -> _arraylenref`.
static ARRAYLENREF_CACHE: LazyLock<Mutex<WeakKeyDictionary<_arraylenref>>> =
    LazyLock::new(Mutex::default);

impl _subarray {
    /// `_parentable._was_freed` (lltype.py) — delegates to the
    /// shared `_parentable`, which walks the parent chain.
    pub fn _was_freed(&self) -> bool {
        self._parentable.was_freed()
    }

    /// `_subarray.getlength` (lltype.py) — the `_TYPE` is always a
    /// `FixedSizeArray`, so its declared `.length` (1).
    pub fn getlength(&self) -> usize {
        self.TYPE.length
    }

    /// `_subarray.getbounds` (lltype.py): a struct-field subarray
    /// spans `(0, 1)`; an array subarray shifts the parent array's bounds by
    /// `-baseoffset`, so a backward `direct_ptradd` base makes index 0 fall
    /// below `start` (the `_ptr.__getitem__` bounds check then rejects it as an
    /// out-of-bounds read instead of reaching a negative parent index).
    pub fn getbounds(&self) -> (i64, i64) {
        match self
            ._parentable
            .parent_index()
            .expect("a _subarray always has a parent index")
        {
            ParentIndex::Field(_) => (0, 1),
            ParentIndex::Item(base) => {
                let (start, stop) = self
                    ._parentable
                    .parentstructure(true)
                    .and_then(|parent| parent.container_getbounds())
                    .expect("the parent of a _subarray over an array item is an array");
                (start - base, stop - base)
            }
        }
    }

    /// `_subarray.getitem` (lltype.py): redirect into the parent at
    /// `base + index`. A struct-field subarray (`_parent_index` is a name)
    /// reads the field (index must be 0); an array subarray (`_parent_index`
    /// is the integer base) reads the parent item at `base + index`.
    pub fn getitem(
        &self,
        index: i64,
        uninitialized_ok: UninitializedOk,
    ) -> Result<LowLevelValue, String> {
        let parent = self
            ._parentable
            .parentstructure(true)
            .expect("a _subarray always has a parent");
        match self
            ._parentable
            .parent_index()
            .expect("a _subarray always has a parent index")
        {
            ParentIndex::Field(fieldname) => {
                assert_eq!(index, 0);
                // `getattr(parent, fieldname)` returns the cell unchecked.
                match parent {
                    _ptr_obj::Struct(s) => s._getattr(&fieldname, true),
                    _ptr_obj::Array(a) => {
                        a.getitem(fixed_size_item(&a, &fieldname)?, UninitializedOk::True)
                    }
                    _ => panic!("_subarray over a struct field expects a Struct parent"),
                }
            }
            // `self._parentstructure().getitem(baseoffset + index)`: the index
            // can be negative in a parent that is itself a `_subarray`.
            // `_ptr.__getitem__` has checked it against `getbounds()`.
            ParentIndex::Item(base) => match parent {
                _ptr_obj::Array(a) => {
                    let index = usize::try_from(base + index)
                        .expect("out-of-bounds read of a backward _subarray");
                    a.getitem(index, uninitialized_ok)
                }
                _ptr_obj::Subarray(s) => s.getitem(base + index, uninitialized_ok),
                _ => panic!("_subarray over an array item expects an Array parent"),
            },
        }
    }

    /// `_subarray.setitem` (lltype.py): write back into the parent
    /// at `base + index`. A struct-field subarray (`_parent_index` a name)
    /// sets the field (index must be 0); an array subarray (`_parent_index`
    /// the integer base) sets the parent item at `base + index`.
    pub fn setitem(&self, index: i64, value: LowLevelValue) -> bool {
        let parent = self
            ._parentable
            .parentstructure(true)
            .expect("a _subarray always has a parent");
        match self
            ._parentable
            .parent_index()
            .expect("a _subarray always has a parent index")
        {
            ParentIndex::Field(fieldname) => {
                assert_eq!(index, 0);
                match parent {
                    _ptr_obj::Struct(s) => s._setattr(&fieldname, value),
                    _ptr_obj::Array(a) => {
                        fixed_size_item(&a, &fieldname).is_ok_and(|item| a.setitem(item, value))
                    }
                    _ => panic!("_subarray over a struct field expects a Struct parent"),
                }
            }
            // As in `getitem`.
            ParentIndex::Item(base) => match parent {
                _ptr_obj::Array(a) => {
                    let index = usize::try_from(base + index)
                        .expect("out-of-bounds write of a backward _subarray");
                    a.setitem(index, value)
                }
                _ptr_obj::Subarray(s) => s.setitem(base + index, value),
                _ => panic!("_subarray over an array item expects an Array parent"),
            },
        }
    }

    /// `_subarray._makeptr(parent, baseoffset_or_fieldname, solid)`
    /// (lltype.py). `ITEMTYPE` is the parent struct field type
    /// (`direct_fieldptr`, `_parent_index` a name) or the parent array `OF`
    /// (`direct_arrayitems`/`direct_ptradd`, `_parent_index` an integer); the
    /// subarray `_TYPE` is `FixedSizeArray(ITEMTYPE, 1)`. The `_subarray` is
    /// memoized per `(parent, baseoffset_or_fieldname)` in [`SUBARRAY_CACHE`],
    /// so re-deriving the same interior pointer reuses one container identity.
    fn _makeptr(parent: &_ptr_obj, key: ParentIndex, solid: bool) -> Result<_ptr, String> {
        if !matches!(
            parent,
            _ptr_obj::Struct(_) | _ptr_obj::Array(_) | _ptr_obj::Subarray(_)
        ) {
            return Err("_subarray._makeptr: parent must be a struct or array".into());
        }
        let mut caches = SUBARRAY_CACHE.lock();
        let d = caches.entry(parent._container_type()).or_default();
        let cache = d.setdefault(parent, HashMap::new);
        let sub = match cache.get(&key) {
            Some(sub) => sub.clone(),
            None => {
                let item_type = match (&key, parent) {
                    (ParentIndex::Field(name), _ptr_obj::Struct(_) | _ptr_obj::Array(_)) => {
                        let parent_type = parent._container_type();
                        parent_type
                            .struct_field_type(name)
                            .ok_or_else(|| format!("{parent_type:?} has no field {name:?}"))?
                    }
                    (ParentIndex::Item(_), _ptr_obj::Array(a)) => match &a.TYPE {
                        ArrayContainer::Array(t) => t.OF.clone(),
                        ArrayContainer::FixedSizeArray(t) => t.OF.clone(),
                    },
                    (ParentIndex::Item(_), _ptr_obj::Subarray(s)) => s.TYPE.OF.clone(),
                    _ => return Err("_subarray._makeptr: parent/index kind mismatch".into()),
                };
                let arraytype = FixedSizeArray::new(item_type, 1);
                let sub = _subarray {
                    _identity: fresh_low_level_container_identity(),
                    TYPE: arraytype,
                    _parentable: Parentable::new(),
                };
                let child_type = LowLevelType::FixedSizeArray(Box::new(sub.TYPE.clone()));
                sub._parentable.set_parent_structure(
                    &child_type,
                    parent.clone(),
                    parent._container_type(),
                    key.clone(),
                );
                // `_subarray.__init__` (lltype.py): also keep the
                // parent strongly when the top container is `raw` — the
                // subarray shares its allocation, so it must keep it alive;
                // inside a gc object it is someone else's job. The `ll2ctypes`
                // `_storage.contents` disjunct is dead in pyre.
                if top_container(parent)._container_type()._gckind() == GcKind::Raw {
                    sub._parentable.force_keepparent();
                }
                cache.insert(key, sub.clone());
                sub
            }
        };
        Ok(_ptr::new_with_solid(
            Ptr {
                TO: PtrTarget::FixedSizeArray(sub.TYPE.clone()),
            },
            Ok(Some(_ptr_obj::Subarray(sub))),
            solid,
        ))
    }
}

/// `class _arraylenref(_parentable)` (lltype.py) — a pseudo-reference
/// to the length field of an array, used only internally by `llmemory` to
/// implement `ArrayLengthOffset`. Its `_TYPE` is always `FixedSizeArray(Signed,
/// 1)` and `getitem(0)` reads the parent array's current length.
///
/// `setitem` (in-place shrink, lltype.py) is ported in full.
#[derive(Clone, Debug)]
pub struct _arraylenref {
    pub _identity: usize,
    /// `self.array` (lltype.py:2072) — the parent array container whose length
    /// this pseudo-reference projects.
    pub array: Box<_array>,
}

impl PartialEq for _arraylenref {
    fn eq(&self, other: &Self) -> bool {
        self._identity == other._identity
    }
}

impl Eq for _arraylenref {}

impl Hash for _arraylenref {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self._identity.hash(state);
    }
}

impl _arraylenref {
    /// `_arraylenref.getlength` (lltype.py) — always 1.
    pub fn getlength(&self) -> usize {
        1
    }

    /// `_arraylenref.getbounds` (lltype.py) — always `(0, 1)`.
    pub fn getbounds(&self) -> (i64, i64) {
        (0, 1)
    }

    /// `_arraylenref.getitem` (lltype.py): `assert index == 0;
    /// return self.array.getlength()`.
    pub fn getitem(
        &self,
        index: usize,
        _uninitialized_ok: UninitializedOk,
    ) -> Result<LowLevelValue, String> {
        assert_eq!(index, 0);
        Ok(LowLevelValue::Signed(self.array.getlength() as i64))
    }

    /// `_arraylenref.setitem` (lltype.py): `assert index == 0`;
    /// writing a length smaller than the array's current length shrinks it in
    /// place, an equal length is a no-op, and growing is rejected.
    pub fn setitem(&self, index: usize, value: LowLevelValue) -> bool {
        assert_eq!(index, 0);
        let LowLevelValue::Signed(newlen) = value else {
            panic!("_arraylenref.setitem expects a Signed length, got {value:?}");
        };
        let cur = self.array.getlength() as i64;
        if newlen != cur {
            if newlen > cur {
                panic!("can't grow an array in-place");
            }
            self.array.shrinklength(newlen as usize);
        }
        true
    }

    /// `_arraylenref._makeptr(array, solid)` (lltype.py) —
    /// `_ptr(Ptr(FixedSizeArray(Signed, 1)), lenref, solid)`. The `lenref` is
    /// memoized in [`ARRAYLENREF_CACHE`], so re-deriving the length pointer of
    /// one array reuses its identity.
    pub(crate) fn _makeptr(array: Box<_array>, solid: bool) -> _ptr {
        let arraytype = FixedSizeArray::new(LowLevelType::Signed, 1);
        let key = _ptr_obj::Array((*array).clone());
        let lenref = ARRAYLENREF_CACHE
            .lock()
            .setdefault(&key, || _arraylenref {
                _identity: fresh_low_level_container_identity(),
                array,
            })
            .clone();
        _ptr::new_with_solid(
            Ptr {
                TO: PtrTarget::FixedSizeArray(arraytype),
            },
            Ok(Some(_ptr_obj::ArrayLenRef(lenref))),
            solid,
        )
    }
}

/// `class _endmarker_struct(lltype._struct)` (lltype.py) — the sentinel
/// `_struct` `ItemOffset.ref` returns for a reference *exactly* to the end of an
/// array. Its `_TYPE` is the array item struct type `A`; it carries a parent
/// link back to the array at the end index but exposes no fields — every field
/// access raises (`__getattr__`, lltype.py).
#[derive(Clone, Debug)]
pub struct _endmarker {
    pub _identity: usize,
    pub TYPE: Struct,
    /// Shared `_parentable` state — `_endmarker_struct` is a `_struct`, hence a
    /// `_parentable`, linked to the parent array at the end index.
    _parentable: Arc<Parentable>,
}

impl PartialEq for _endmarker {
    fn eq(&self, other: &Self) -> bool {
        self._identity == other._identity
    }
}

impl Eq for _endmarker {}

impl Hash for _endmarker {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self._identity.hash(state);
    }
}

impl _endmarker {
    /// `_parentable._was_freed` — delegates to the shared `_parentable`.
    pub fn _was_freed(&self) -> bool {
        self._parentable.was_freed()
    }

    /// `_endmarker_struct(A, parent=array, parentindex=index)`
    /// (llmemory.py) — the sentinel `_struct` linked to the parent array
    /// at the end index. `A` is the array item struct type. The caller looks it
    /// up in `_end_markers`, which is in `llmemory`.
    pub(crate) fn new(item_type: &Struct, parent: &_ptr_obj, index: usize) -> _endmarker {
        let endmarker = _endmarker {
            _identity: fresh_low_level_container_identity(),
            TYPE: item_type.clone(),
            _parentable: Parentable::new(),
        };
        let child_type = LowLevelType::Struct(Box::new(endmarker.TYPE.clone()));
        endmarker._parentable.set_parent_structure(
            &child_type,
            parent.clone(),
            parent._container_type(),
            ParentIndex::Item(index as i64),
        );
        endmarker
    }

    /// `_endmarker_struct(...)._as_ptr()` (llmemory.py) — a `Ptr(A)` to
    /// this sentinel.
    pub(crate) fn _as_ptr(&self, solid: bool) -> _ptr {
        _ptr::new_with_solid(
            Ptr {
                TO: PtrTarget::Struct(self.TYPE.clone()),
            },
            Ok(Some(_ptr_obj::EndMarker(self.clone()))),
            solid,
        )
    }
}

/// `direct_fieldptr(structptr, fieldname)` (lltype.py) — a
/// `Ptr(FixedSizeArray(FIELD, 1))` interior pointer to `structptr.fieldname`,
/// usable in `getarrayitem(0)`/`setarrayitem(0)`.
pub fn direct_fieldptr(structptr: &_ptr, fieldname: &str) -> Result<_ptr, String> {
    let curtype: LowLevelType = structptr._TYPE.TO.clone().into();
    if !matches!(
        curtype,
        LowLevelType::Struct(_) | LowLevelType::FixedSizeArray(_)
    ) {
        return Err("direct_fieldptr: not a struct".into());
    }
    if curtype.struct_field_type(fieldname).is_none() {
        return Err(structptr._TYPE._nofield(fieldname));
    }
    if !structptr.nonzero() {
        return Err("direct_fieldptr: NULL argument".into());
    }
    let obj = structptr
        ._obj()
        .map_err(|_| "direct_fieldptr: delayed pointer".to_string())?;
    _subarray::_makeptr(
        &obj,
        ParentIndex::Field(fieldname.to_string()),
        structptr._solid,
    )
}

/// `direct_arrayitems(arrayptr)` (lltype.py) — a
/// `Ptr(FixedSizeArray(ITEM, 1))` interior pointer to the array's first item,
/// usable in `getarrayitem(n)`/`direct_ptradd(n)`.
pub fn direct_arrayitems(arrayptr: &_ptr) -> Result<_ptr, String> {
    let curtype: LowLevelType = arrayptr._TYPE.TO.clone().into();
    if !matches!(
        curtype,
        LowLevelType::Array(_) | LowLevelType::FixedSizeArray(_)
    ) {
        return Err("direct_arrayitems: not an array".into());
    }
    if !arrayptr.nonzero() {
        return Err("direct_arrayitems: NULL argument".into());
    }
    let obj = arrayptr
        ._obj()
        .map_err(|_| "direct_arrayitems: delayed pointer".to_string())?;
    _subarray::_makeptr(&obj, ParentIndex::Item(0), arrayptr._solid)
}

/// `direct_ptradd(ptr, n)` (lltype.py) — shift an interior pointer
/// built by `direct_arrayitems()` forward/backward by `n` items, re-resolving
/// it as `parent[base + n]`. The non-`_subarray` case (a bare nolength C-like
/// array) delegates upstream to `rffi.ptradd`, which is
/// `ll2ctypes.force_ptradd` (rffi.py, ll2ctypes.py) — runtime ctypes
/// pointer arithmetic over a real `_rctypes` object. ll2ctypes is dead at fold
/// time (no live ctypes object backs a fold constant), so there is no
/// constant-fold value to produce and the fold declines, exactly as upstream
/// would have nothing to compute without the runtime pointer. A backward shift
/// can make `base + n` negative — upstream builds the `_subarray` regardless
/// and only errors on an out-of-bounds dereference, so the signed index is
/// threaded straight through.
pub fn direct_ptradd(ptr: &_ptr, n: i64) -> Result<_ptr, String> {
    if !ptr.nonzero() {
        return Err("direct_ptradd: NULL argument".into());
    }
    let obj = ptr
        ._obj()
        .map_err(|_| "direct_ptradd: delayed pointer".to_string())?;
    if !matches!(&obj, _ptr_obj::Subarray(_)) {
        return Err(
            "direct_ptradd: non-_subarray delegates to rffi.ptradd (ll2ctypes runtime), \
             which has no constant-fold value"
                .into(),
        );
    }
    let (parent, base) = parentlink(&obj);
    let parent = parent.ok_or_else(|| "direct_ptradd: subarray has no parent".to_string())?;
    let base = match base {
        Some(ParentIndex::Item(j)) => j,
        Some(ParentIndex::Field(_)) => {
            return Err("direct_ptradd: cannot shift a struct-field subarray".into());
        }
        None => return Err("direct_ptradd: subarray has no parent index".into()),
    };
    _subarray::_makeptr(&parent, ParentIndex::Item(base + n), ptr._solid)
}

/// RPython `fixup_solid(p)` (`constfold.py`):
///
/// ```python
/// def fixup_solid(p):
///     container = p._obj
///     assert isinstance(container, lltype._parentable)
///     container._keepparent = container._parentstructure()
///     return container._as_ptr()
/// ```
///
/// Pins the parent of an inlined sub-pointer so the parent keeps the inlined
/// part alive. `_setparentstructure` stores the parent as a `Weak`
/// (`ParentLink::wrparent`, lltype.py) and keeps it strong only when the
/// `_gckind` / first-field rule applies (`ParentLink::keepparent`,
/// lltype.py). `fixup_solid` forces `keepparent` to the parent
/// regardless of that rule (`Parentable::force_keepparent`), so an interior
/// part that is *not* the parent's first field — a non-first struct field, an
/// array item, a subarray — still keeps its (otherwise weakly-held) parent
/// alive. The body validates the container is a
/// `_parentable` and returns `container._as_ptr()`: a fresh solid pointer to
/// the container (`_ptr(Ptr(typeOf(container)), container, solid=True)`,
/// `_container._as_ptr`, lltype.py). `_ptr` equality is by container
/// identity, so the result still equals the input pointer.
pub fn fixup_solid(p: &ConstValue) -> Result<_ptr, String> {
    let container = match p {
        ConstValue::LLPtr(ptr) => ptr
            ._obj()
            .map_err(|_| "fixup_solid: delayed pointer".to_string())?,
        ConstValue::LLInteriorPtr(ptr) => match ptr._try_obj()? {
            LowLevelValue::Struct(s) => _ptr_obj::Struct(*s),
            LowLevelValue::Array(a) => _ptr_obj::Array(*a),
            LowLevelValue::Opaque(o) => _ptr_obj::Opaque(*o),
            other => return Err(format!("fixup_solid: {other:?} is not a container")),
        },
        other => return Err(format!("fixup_solid: {other:?} is not a pointer")),
    };
    let Some(parentable) = parentable_of_obj(&container) else {
        return Err(format!("fixup_solid: {container:?} is not a _parentable"));
    };
    // `container._keepparent = container._parentstructure()` (constfold.py):
    // pin the parent strongly so the inlined part keeps the whole object alive,
    // independent of the first-field/`_gckind` rule. With the weak `_wrparent`
    // (lltype.py) this is load-bearing — an interior part returned as a
    // constant would otherwise let its parent drop.
    parentable.force_keepparent();
    Ok(_ptr::new_with_solid(
        Ptr::from_container_type(container._container_type())?,
        Ok(Some(container)),
        true,
    ))
}

impl PartialEq for _struct {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for _struct {}

impl Hash for _struct {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.identity().hash(state);
    }
}

impl PartialEq for _array {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for _array {}

impl Hash for _array {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.identity().hash(state);
    }
}

/// `_subarray` (lltype.py) — a `_parentable` view over one slot of
/// a parent array or struct field, built only by [`direct_fieldptr`] /
/// [`direct_arrayitems`]. Its `_TYPE` is always `FixedSizeArray(ITEMTYPE, 1)`,
/// and its `_parent_index` is the parent field name (`direct_fieldptr`) or the
/// item base offset (`direct_arrayitems`); `getitem(i)` redirects into the
/// parent at `base + i`.
#[derive(Clone, Debug)]
pub struct _subarray {
    pub _identity: usize,
    pub TYPE: FixedSizeArray,
    /// Shared `_parentable` state (lltype.py); `_subarray` is a
    /// `_parentable` (lltype.py).
    _parentable: Arc<Parentable>,
}

impl PartialEq for _subarray {
    fn eq(&self, other: &Self) -> bool {
        self._identity == other._identity
    }
}

impl Eq for _subarray {}

impl Hash for _subarray {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self._identity.hash(state);
    }
}

impl PartialEq for _opaque {
    /// `_opaque.__eq__` (lltype.py). A `'hidden'` opaque carries
    /// a `container`; two such opaques are equal iff their normalized
    /// containers are equal (so two casts of the same allocation match),
    /// regardless of `_identity`. Any other opaque compares by identity
    /// (`self is other`).
    fn eq(&self, other: &Self) -> bool {
        match (&self.container, &other.container) {
            (Some(_), Some(_)) => self._normalizedcontainer() == other._normalizedcontainer(),
            _ => self.identity() == other.identity(),
        }
    }
}

impl Eq for _opaque {}

impl Hash for _opaque {
    /// `_opaque.__hash__` (lltype.py) — hash by the normalized
    /// container when present, else by identity (`_parentable.__hash__`).
    /// Consistent with [`PartialEq`].
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.container {
            Some(c) => c._normalizedcontainer().hash(state),
            None => self.identity().hash(state),
        }
    }
}

impl _opaque {
    /// `id(self)` / `is` container identity (lltype.py _identityhash) — the
    /// `Arc` allocation address. Stable for the lifetime of the `Arc`;
    /// every value-clone shares the same `Arc`, hence the same identity.
    pub fn identity(&self) -> usize {
        Arc::as_ptr(&self.0) as *const () as usize
    }

    /// `_parentable._free` (lltype.py) — `_opaque` is a `_parentable`;
    /// delegates to the shared `_parentable` state.
    pub fn _free(&self) {
        self._parentable.free();
    }

    /// `_parentable._was_freed` (lltype.py) — delegates to the
    /// shared `_parentable`, which walks the `_wrparent` chain.
    pub fn _was_freed(&self) -> bool {
        self._parentable.was_freed()
    }

    /// `_opaque._normalizedcontainer` (lltype.py): a `'hidden'`
    /// opaque normalizes to its stowed container's normal form (the int /
    /// `_carry_around_for_tests` short-circuits are not modeled in pyre).
    /// A container-less opaque would fall to `_parentable._normalizedcontainer`
    /// (the first-inlined-field walk), which needs the deferred
    /// object-returning `_parentstructure()`; it is already normal here.
    fn _normalizedcontainer(&self) -> _ptr_obj {
        match &self.container {
            Some(c) => c._normalizedcontainer(),
            None => _ptr_obj::Opaque(self.clone()),
        }
    }
}

/// llmemory.py — `class _wref(lltype._container)`. A gc-managed
/// container holding a weak reference to another gc container;
/// `_TYPE = WeakRef`, `_gckind = 'gc'`.
///
/// Upstream stores `weakref.ref(normalizeptr(ptarget)._obj)` (or
/// `lambda: None` for a dead wref) and `_dereference` returns
/// `obj._as_ptr()` unless `obj is None or obj._was_freed()` (llmemory.py:
/// 865-879). `_obref` reuses the same [`PtrObj`] classification as
/// `_ptr._obj0`: `Weak` for an `Arc<XCore>` container (`_struct`/`_array`/
/// `_opaque`, where `std::sync::Weak` is the direct analog of
/// `weakref.ref`), `Null` for the `lambda: None` dead wref, and `Delayed`
/// when the target was delayed at construction (upstream raises it out of
/// `normalizeptr(ptarget)._obj`).
///
/// `weakref.ref` upstream accepts *any* container; the not-yet-`Arc`
/// interior containers (`_subarray`/`_arraylenref`/`_endmarker`/`_wref`)
/// have no weak form here, so they are held `Strong` instead of rejected —
/// the same fallback `_ptr._setobj` uses, observationally identical under
/// pyre's never-free model (a strongly-held referent never reports
/// `_was_freed`, so `_dereference` returns it just like a live weakref).
///
/// The `Weak` referent stays alive only through its other strong holders,
/// exactly like a Python weakref. Translation-time gc containers are held
/// strongly by the database / prebuilt-constant tables for the whole
/// translation, so the upgrade resolves alive in practice; should a referent
/// ever be reclaimed, `_dereference` returns null — the faithful weakref
/// result. `_was_freed()` (the second null path) only fires once `_free`
/// has run on the container; pyre has no arena that nulls a central storage
/// slot, so it stays false unless an `llinterp`-style `_free` caller runs.
#[derive(Clone, Debug)]
pub struct _wref {
    pub _identity: usize,
    // `Box` breaks the `_wref` → `PtrObj::Strong(_ptr_obj)` →
    // `_ptr_obj::Wref(_wref)` size cycle (a wref can name a wref).
    pub _obref: Box<PtrObj>,
}

impl PartialEq for _wref {
    fn eq(&self, other: &Self) -> bool {
        self._identity == other._identity
    }
}

impl Eq for _wref {}

impl Hash for _wref {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self._identity.hash(state);
    }
}

impl _wref {
    /// llmemory.py `_wref.__init__(self, ptarget)`:
    ///
    /// ```python
    /// if ptarget is None:
    ///     self._obref = lambda: None
    /// else:
    ///     obj = lltype.normalizeptr(ptarget)._obj
    ///     self._obref = weakref.ref(obj)
    /// ```
    ///
    /// `obj = normalizeptr(ptarget)._obj` resolves the referent container;
    /// `weakref.ref(obj)` keeps a weak handle. A `None` target is the
    /// `lambda: None` dead wref (`PtrObj::Null`); a delayed target carries
    /// its `DelayedPointer` through (upstream raises it).
    pub fn new(ptarget: Option<&_ptr>) -> Self {
        let obref = match ptarget {
            None => PtrObj::Null,
            Some(p) => match p._getobj(true) {
                // A target delayed at construction propagates its
                // `DelayedPointer` (upstream raises it out of `._obj`).
                Err(delayed) => PtrObj::Delayed(delayed),
                // A null target has no `_obj`; treat as the dead wref.
                Ok(None) => PtrObj::Null,
                Ok(Some(obj)) => {
                    // `obj = normalizeptr(ptarget)._obj` (llmemory.py __init__):
                    // un-hide an opaque and promote to the normalized
                    // container before `weakref.ref(obj)`. `weakref.ref`
                    // accepts any container; an `Arc<XCore>` referent
                    // downgrades to a real `Weak`, and so does a `_subarray`,
                    // while a not-yet-`Arc` container (`_arraylenref`/
                    // `_endmarker`/`_wref`) has no weak form and is held
                    // `Strong` — the same fallback `_setobj` uses, never-free
                    // so observationally a live weakref.
                    let container = obj._normalizedcontainer();
                    WeakContainer::downgrade(&container)
                        .map(PtrObj::Weak)
                        .unwrap_or(PtrObj::Strong(container))
                }
            },
        };
        _wref {
            _identity: fresh_low_level_container_identity(),
            _obref: Box::new(obref),
        }
    }

    /// llmemory.py `_wref._dereference(self)`:
    ///
    /// ```python
    /// def _dereference(self):
    ///     obj = self._obref()
    ///     if obj is None or obj._was_freed():
    ///         return None
    ///     else:
    ///         return obj._as_ptr()
    /// ```
    ///
    /// `obj = self._obref()` upgrades the weakref; a collected referent
    /// (`None`) and the `lambda: None` dead wref both yield null, as does a
    /// container reporting `_was_freed()` (false unless a `_free` caller has
    /// run, e.g. from `llinterp`). A `Strong` fallback referent (a non-`Arc`
    /// interior container) is never collected, so it dereferences unless it
    /// reports `_was_freed()`. A target that was delayed at construction
    /// propagates `DelayedPointer`, exactly as upstream lets it escape.
    pub fn _dereference(&self) -> Result<Option<_ptr>, DelayedPointer> {
        match &*self._obref {
            PtrObj::Delayed(_) => Err(DelayedPointer),
            PtrObj::Null => Ok(None),
            PtrObj::Weak(wref) => match wref.upgrade() {
                None => Ok(None),
                Some(obj) if obj._was_freed() => Ok(None),
                Some(obj) => Ok(Some(obj._as_ptr(true))),
            },
            PtrObj::Strong(obj) if obj._was_freed() => Ok(None),
            PtrObj::Strong(obj) => Ok(Some(obj._as_ptr(true))),
        }
    }

    /// `_container._as_ptr(self)` — `_ptr(Ptr(self._TYPE), self, solid=True)`
    /// with `self._TYPE == WeakRef`.
    pub fn _as_ptr(self) -> _ptr {
        _ptr::new_with_solid(
            Ptr {
                TO: PtrTarget::Opaque(OpaqueType::weakref()),
            },
            Ok(Some(_ptr_obj::Wref(self))),
            true,
        )
    }
}

impl _struct {
    /// `_parentable._free` (lltype.py) — delegates to the shared
    /// `_parentable` state.
    pub fn _free(&self) {
        self._parentable.free();
    }

    /// `_parentable._was_freed` (lltype.py) — delegates to the
    /// shared `_parentable`, which walks the `_wrparent` chain.
    pub fn _was_freed(&self) -> bool {
        self._parentable.was_freed()
    }

    /// `_struct._fields` is an `Arc<Mutex<...>>`-shared cell so the
    /// returned value must be cloned out of the lock guard. Cheap for
    /// the primitive variants of `LowLevelValue`; `Struct`/`Array`
    /// variants Clone the inner `_struct`/`_array` (which themselves
    /// share their inner `_fields`/`items` via `Arc::clone` per the
    /// shared-storage discipline).
    pub fn _getattr(
        &self,
        field_name: &str,
        uninitialized_ok: bool,
    ) -> Result<LowLevelValue, String> {
        let r = self
            ._fields
            .lock()
            .iter()
            .find(|(name, _)| name == field_name)
            .map(|(_, value)| value.clone())
            .ok_or_else(|| self.TYPE._nofield(field_name))?;
        if uninitialized_ok {
            return Ok(r);
        }
        r.initialized(|| format!("<{self}>.{field_name}"))
    }

    pub fn _setattr(&self, field_name: &str, value: LowLevelValue) -> bool {
        let mut fields = self._fields.lock();
        let Some((_, slot)) = fields.iter_mut().find(|(name, _)| name == field_name) else {
            return false;
        };
        *slot = value;
        true
    }

    /// Recursively descend through nested Struct fields named by `path`
    /// and `_setattr(field, value)` at the bottom. Returns `false` when
    /// any path step is not a Struct field. Used by
    /// [`_ptr::setattr_at_path`] to mutate vtable substructs in place
    /// without going through `_ptr.getattr` (which returns a detached
    /// copy for non-Gc Struct fields).
    pub fn _setattr_descending(&self, path: &[&str], field: &str, value: LowLevelValue) -> bool {
        if path.is_empty() {
            return self._setattr(field, value);
        }
        // Pull the inner Struct out of the lock guard before recursing
        // so the outer guard is released — the inner `_struct` carries
        // its own `Arc<Mutex<_fields>>` cell, and `LowLevelValue::Struct`
        // Clone shares the same Arc storage by `Arc::clone`.
        let inner = {
            let fields = self._fields.lock();
            let Some((_, slot)) = fields.iter().find(|(name, _)| name == path[0]) else {
                return false;
            };
            let LowLevelValue::Struct(inner) = slot else {
                return false;
            };
            (**inner).clone()
        };
        inner._setattr_descending(&path[1..], field, value)
    }
}

impl _array {
    /// `_parentable._free` (lltype.py) — delegates to the shared
    /// `_parentable` state.
    pub fn _free(&self) {
        self._parentable.free();
    }

    /// `_parentable._was_freed` (lltype.py) — delegates to the
    /// shared `_parentable`, which walks the `_wrparent` chain.
    pub fn _was_freed(&self) -> bool {
        self._parentable.was_freed()
    }

    /// `_array._check_range` (lltype.py): whether an array of size `n` is a
    /// reasonable amount of memory.
    fn _check_range(n: usize) -> Result<(), String> {
        if n > 1 << 30 {
            return Err("MemoryError: 8 GiB should be enough for tests".to_string());
        }
        Ok(())
    }

    pub fn getlength(&self) -> usize {
        self.items.lock().len()
    }

    pub fn getbounds(&self) -> (usize, usize) {
        (0, self.items.lock().len())
    }

    /// `_array.shrinklength` (lltype.py): `del self.items[newlength:]`.
    pub fn shrinklength(&self, newlength: usize) {
        self.items.lock().truncate(newlength);
    }

    /// Cloned out of the lock guard — same rationale as `_struct::_getattr`.
    pub fn getitem(
        &self,
        index: usize,
        uninitialized_ok: UninitializedOk,
    ) -> Result<LowLevelValue, String> {
        let (v, length) = {
            let items = self.items.lock();
            (items.get(index).cloned(), items.len())
        };
        let Some(v) = v else {
            if index == length
                && uninitialized_ok == UninitializedOk::ExtraItem
                && self.extra_item_after_alloc()
            {
                // special case: reading the extra final char returns an
                // uninitialized
                return Ok(LowLevelValue::Uninitialized(Box::new(_uninitialized {
                    TYPE: self.OF(),
                })));
            }
            return Err(format!("array index out of bounds: {index}"));
        };
        // `_fixedsizearray.getitem` returns the cell unchecked.
        if uninitialized_ok != UninitializedOk::False
            || matches!(self.TYPE, ArrayContainer::FixedSizeArray(_))
        {
            return Ok(v);
        }
        v.initialized(|| format!("<{self}>[{index}]"))
    }

    pub fn setitem(&self, index: usize, value: LowLevelValue) -> bool {
        // `assert typeOf(value) == self._TYPE.OF` (lltype.py) — the
        // element-type invariant guards every `_array.setitem`, not just the
        // `_ptr.__setitem__` path.
        assert_eq!(
            typeOf_value(&value),
            self.OF(),
            "{:?} items: expect {:?} got {:?}",
            self.TYPE,
            self.OF(),
            typeOf_value(&value)
        );
        let mut items = self.items.lock();
        let Some(slot) = items.get_mut(index) else {
            // `_array.setitem` special case (lltype.py): writing
            // `'\x00'` to the one slot past the end of an
            // `extra_item_after_alloc` array (the trailing NUL of a STR)
            // is a no-op, not an out-of-bounds error.
            if index == items.len()
                && matches!(value, LowLevelValue::Char('\0'))
                && self.extra_item_after_alloc()
            {
                return true;
            }
            return false;
        };
        *slot = value;
        true
    }

    /// `self._TYPE.OF` — the array element type, shared by both the
    /// variable-length `Array` and the `FixedSizeArray` carriers.
    fn OF(&self) -> ConcretetypePlaceholder {
        match &self.TYPE {
            ArrayContainer::Array(t) => t.OF.clone(),
            ArrayContainer::FixedSizeArray(t) => t.OF.clone(),
        }
    }

    /// `self._TYPE._hints.get('extra_item_after_alloc')` — checked for
    /// truthiness, not mere presence (a `0`/`False` hint is falsy in
    /// upstream). Only a variable-length `Array` (e.g. `STR.chars`) carries
    /// it; a `FixedSizeArray` never does.
    fn extra_item_after_alloc(&self) -> bool {
        match &self.TYPE {
            ArrayContainer::Array(t) => match t._hints.get("extra_item_after_alloc") {
                Some(ConstValue::Int(n)) => *n != 0,
                Some(ConstValue::Bool(b)) => *b,
                _ => false,
            },
            ArrayContainer::FixedSizeArray(_) => false,
        }
    }
}

/// RPython `_func.__eq__` (`lltype.py`) overrides `_container`'s
/// identity default with structural comparison on `self.__dict__ ==
/// other.__dict__`. Two `_func`s from separate `functionptr()` /
/// `_container_example()` calls that share `_TYPE`/`_name`/`_callable`/
/// `graph` compare equal — this is how `build_concrete_calltable`'s
/// `lookup` merges rows pointing at the same graph.
impl PartialEq for _func {
    fn eq(&self, other: &Self) -> bool {
        self.TYPE == other.TYPE
            && self._name == other._name
            && self._callable == other._callable
            && self.graph == other.graph
            && self.attrs == other.attrs
    }
}

impl Eq for _func {}

impl Hash for _func {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.TYPE.hash(state);
        self._name.hash(state);
        self._callable.hash(state);
        self.graph.hash(state);
        let mut attrs: Vec<_> = self.attrs.iter().collect();
        attrs.sort_by_key(|(a, _)| *a);
        for (key, value) in attrs {
            key.hash(state);
            value.hash(state);
        }
    }
}

#[derive(Clone, Debug)]
pub struct _ptr {
    pub _identity: u64,
    pub _TYPE: Ptr,
    pub _solid: bool,
    /// `_ptr._obj0` (lltype.py). `_setobj` (lltype.py)
    /// classifies the target as `Null`/`Strong`/`Weak`/`Delayed`; the
    /// weak form is `weakref.ref(pointing_to)` for raw, non-solid,
    /// non-func containers, so `_weak` state is `matches!(_obj0,
    /// PtrObj::Weak(_))` (lltype.py `_set_weak`).
    pub _obj0: PtrObj,
}

/// RPython `_abstract_ptr.__eq__` (`lltype.py`). Order:
/// 1. `_TYPE` mismatch → `TypeError` (Rust panic).
/// 2. Either side `DelayedPointer` → fall back to pointer identity.
/// 3. Otherwise compare `_obj0` values directly — null-null is equal,
///    null-nonnull is unequal, and non-null values use `_ptr_obj` eq
///    (which respects `_container` identity for Struct/Array/Opaque
///    and `_func.__eq__`'s structural dict comparison for Func).
impl PartialEq for _ptr {
    fn eq(&self, other: &Self) -> bool {
        self._try_eq(other)
            .unwrap_or_else(|exception| panic!("{exception}"))
    }
}

impl Eq for _ptr {}

impl _ptr {
    /// `_abstract_ptr.__eq__`, with the name of the exception class, `": "`
    /// and `str(e)` for what it raises.
    pub(crate) fn _try_eq(&self, other: &Self) -> Result<bool, String> {
        let self_resolved = self._resolved_ptr();
        let other_resolved = other._resolved_ptr();
        if self_resolved._TYPE != other_resolved._TYPE {
            return Err(format!(
                "TypeError: comparing {:?} and {:?}",
                self_resolved._TYPE, other_resolved._TYPE
            ));
        }
        // `self._obj == other._obj` (lltype.py): `_obj` is `_getobj(
        // check=True)`, so the freed-storage `_check()` runs as part of the
        // comparison. A `DelayedPointer` on either side falls back to `_ptr`
        // identity (`return self is other`, lltype.py); one on the left leaves
        // the right one unread.
        if let Ok(a) = self_resolved._try_getobj(true)?
            && let Ok(b) = other_resolved._try_getobj(true)?
        {
            return Ok(a == b);
        }
        Ok(self._identity == other._identity)
    }

    pub fn new(_TYPE: Ptr, _obj0: Result<Option<_ptr_obj>, DelayedPointer>) -> Self {
        Self::new_with_solid(_TYPE, _obj0, false)
    }

    pub fn new_with_solid(
        _TYPE: Ptr,
        _obj0: Result<Option<_ptr_obj>, DelayedPointer>,
        _solid: bool,
    ) -> Self {
        // RPython `_ptr.__init__` (lltype.py): `_set_weak(False)`
        // then `_setobj(pointing_to, solid)`. A `DelayedPointer` target is
        // stored verbatim as the delayed `_obj0` form.
        let mut p = _ptr {
            _identity: fresh_low_level_pointer_identity(),
            _TYPE,
            _solid: false,
            _obj0: PtrObj::Null,
        };
        match _obj0 {
            Ok(pointing_to) => p._setobj(pointing_to, _solid),
            Err(delayed) => {
                p._obj0 = PtrObj::Delayed(delayed);
                p._solid = _solid;
            }
        }
        p
    }

    /// Rebuild a `_ptr` that is the object `WeakValueDictionary` stored.
    ///
    /// The weak value stands for the `_ptr` object that
    /// `WeakValueDictionary` holds, so a hit keeps its identity.
    /// [`Self::new_with_solid`] follows `_ptr.__init__` and mints a fresh
    /// `_identity`; this constructor then writes the recorded one back.
    /// `ConstValue::LLPtr` hashes `_hashable_identity` and
    /// `PTR_BECOME_TARGETS` is keyed by it, so the rebuilt pointer is a
    /// clone of the cached `_ptr` (`_identity`, `_TYPE`, `_solid`, container).
    pub(crate) fn new_with_solid_identity(
        _TYPE: Ptr,
        _obj0: Result<Option<_ptr_obj>, DelayedPointer>,
        _solid: bool,
        _identity: u64,
    ) -> Self {
        let mut p = Self::new_with_solid(_TYPE, _obj0, _solid);
        p._identity = _identity;
        p
    }

    /// RPython `_ptr._setobj(self, pointing_to, solid=False)`
    /// (lltype.py). A `None` target is null; a solid pointer,
    /// a non-raw `_gckind`, or a `FuncType` pointer keeps a `Strong`
    /// reference (`_obj0 = pointing_to`); otherwise the raw, non-solid
    /// container is held weakly (`_obj0 = weakref.ref(pointing_to)`).
    /// Non-container raw targets (the tagged-int `IntCast` carrier, `Func`)
    /// have no weak form and stay `Strong`.
    ///
    /// PRE-EXISTING-ADAPTATION (blocker: `_arraylenref` not yet
    /// `Arc`-backed). Upstream `weakref.ref(pointing_to)` weakens any
    /// `_parentable`, including the interior `_arraylenref`
    /// containers; those are still `#[derive(Clone)]` value types keyed by a
    /// `_identity` counter, so `WeakContainer::downgrade` (which needs an
    /// `Arc<XCore>`) returns `None` and the `unwrap_or` keeps them `Strong`.
    /// This matches the pre-`Arc` behaviour (all `_obj0` were strong), so it
    /// is no regression, but a raw non-solid pointer to such an interior
    /// container is strong where upstream is weak. Converging needs the
    /// interior containers moved behind `Arc`, like `_struct`/`_array`/
    /// `_opaque`.
    pub fn _setobj(&mut self, pointing_to: Option<_ptr_obj>, solid: bool) {
        self._obj0 = match pointing_to {
            None => PtrObj::Null,
            Some(obj) => {
                let is_func = matches!(self._TYPE.TO, PtrTarget::Func(_));
                if solid || self._TYPE._gckind() != GcKind::Raw || is_func {
                    PtrObj::Strong(obj)
                } else {
                    // Struct/Array/Opaque/Subarray downgrade to a real weak
                    // ref; the not-yet-`Arc` interior container
                    // (`_arraylenref`) and the non-container `IntCast`/`Func`
                    // carriers have no weak form and stay `Strong`.
                    WeakContainer::downgrade(&obj)
                        .map(PtrObj::Weak)
                        .unwrap_or(PtrObj::Strong(obj))
                }
            }
        };
        self._solid = solid;
    }

    pub fn _hashable_identity(&self) -> u64 {
        self._identity
    }

    pub fn _togckind(&self) -> GcKind {
        self._TYPE._gckind()
    }

    pub fn _needsgc(&self) -> bool {
        self._TYPE._needsgc()
    }

    fn _resolved_ptr(&self) -> _ptr {
        let mut current = self.clone();
        loop {
            let next = PTR_BECOME_TARGETS
                .with(|targets| targets.borrow().get(&current._identity).cloned());
            match next {
                Some(target) => current = target,
                None => return current,
            }
        }
    }

    /// RPython `_ptr._become(self, other)` (`lltype.py`).
    ///
    /// ```python
    /// def _become(self, other):
    ///     assert self._TYPE == other._TYPE
    ///     assert not self._weak
    ///     self._setobj(other._obj, other._solid)
    /// ```
    ///
    /// The Python object mutates in place. Rust `_ptr` values are copied
    /// by clone, so this records the resolved target by `_identity` and
    /// read-side operations consult the redirect table.
    pub fn _become(&self, other: &_ptr) {
        assert_eq!(
            self._TYPE, other._TYPE,
            "_ptr._become: type mismatch (self={:?}, other={:?})",
            self._TYPE, other._TYPE,
        );
        // `assert not self._weak` (lltype.py): `_setobj` updates `_weak`
        // in place on each `_become`, so the guard must read self's *current*
        // weak state. Pyre records becomes in a redirect table instead of
        // mutating `_obj0`, so the live state is the resolved target's `_obj0`;
        // a fresh `self` resolves to itself. This rejects a second `_become`
        // after self has been pointed at a weak target.
        assert!(
            !matches!(self._resolved_ptr()._obj0, PtrObj::Weak(_)),
            "_ptr._become: cannot reassign a weak pointer",
        );
        // `self._setobj(other._obj, ...)`: `other._obj` is `_getobj(check=True)`
        // (lltype.py), so a dead weak referent or freed storage raises
        // here at `_become` time, not at a later dereference. A null or delayed
        // `other` resolves without error and stays lazy through the redirect.
        let _ = other._getobj(true);
        let resolved = other._resolved_ptr();
        PTR_BECOME_TARGETS.with(|targets| {
            targets.borrow_mut().insert(self._identity, resolved);
        });
    }

    /// RPython `_abstract_ptr._getobj(self, check=True)`
    /// (`lltype.py`). Resolves `_obj0`, running `obj._check()`
    /// (which raises on access to freed storage) when `check`. A null
    /// pointer is `Ok(None)`; a delayed pointer is `Err(DelayedPointer)`.
    /// The `_obj` property is `_getobj(check=True)`.
    fn _getobj(&self, check: bool) -> Result<Option<_ptr_obj>, DelayedPointer> {
        self._try_getobj(check)
            .unwrap_or_else(|exception| panic!("{exception}"))
    }

    /// [`Self::_getobj`] with the `RuntimeError` as a result.
    fn _try_getobj(&self, check: bool) -> Result<Result<Option<_ptr_obj>, DelayedPointer>, String> {
        let resolved = self._resolved_ptr();
        let obj = match resolved._obj0 {
            PtrObj::Null => return Ok(Ok(None)),
            PtrObj::Delayed(_) => return Ok(Err(DelayedPointer)),
            PtrObj::Strong(obj) => obj,
            // `obj = obj()` upgrades the weakref; a `None` upgrade is
            // `RuntimeError("accessing already garbage collected %r")`.
            PtrObj::Weak(w) => w.upgrade().ok_or_else(|| {
                format!(
                    "RuntimeError: accessing already garbage collected {:?}",
                    resolved._TYPE
                )
            })?,
        };
        if check {
            obj._try_check()
                .map_err(|message| format!("RuntimeError: {message}"))?;
        }
        Ok(Ok(Some(obj)))
    }

    /// The resolved `_obj0` in the old `Result<Option<_ptr_obj>,
    /// DelayedPointer>` shape (`_getobj(check=False)`): a weak slot is
    /// upgraded to its strong container without running the freed-storage
    /// check. Used by readers that previously matched `_obj0` directly.
    pub fn _obj0_value(&self) -> Result<Option<_ptr_obj>, DelayedPointer> {
        self._getobj(false)
    }

    /// The `_obj` property (`_getobj(check=True)`, lltype.py). Returns
    /// the underlying container; null pointers panic at the dereference
    /// site (upstream raises `AttributeError` on `self._obj.getattr(...)`
    /// implicitly, so either outcome is a programmer error).
    pub fn _obj(&self) -> Result<_ptr_obj, DelayedPointer> {
        match self._getobj(true)? {
            Some(obj) => Ok(obj),
            None => panic!("null low-level pointer has no underlying object"),
        }
    }

    /// RPython `_ptr._was_freed` (lltype.py):
    ///
    /// ```python
    /// def _was_freed(self):
    ///     return (type(self._obj0) not in (type(None), int) and
    ///             self._getobj(check=False)._was_freed())
    /// ```
    ///
    /// A null pointer (`_obj0 == None`) and a tagged int are never freed;
    /// a real container delegates to its own `_was_freed`. A delayed
    /// pointer surfaces as `Err(DelayedPointer)` because `_getobj`
    /// (lltype.py) raises on it — this propagates to the caller
    /// (`_wref._dereference`) rather than masquerading as not-freed. Uses
    /// `check=False` to avoid recursing into `_check`.
    pub fn _was_freed(&self) -> Result<bool, DelayedPointer> {
        match self._getobj(false)? {
            Some(obj) => Ok(obj._was_freed()),
            None => Ok(false),
        }
    }

    /// RPython `_abstract_ptr._same_obj` (`lltype.py`):
    /// `self._obj == other._obj`. Both sides go through `_getobj(check=True)`
    /// so a freed pointer raises; null-null compares equal; a delayed
    /// pointer on either side surfaces as `Err(DelayedPointer)` (the caller
    /// `__eq__` falls back to `self is other`).
    pub fn _same_obj(&self, other: &_ptr) -> Result<bool, DelayedPointer> {
        let a = self._getobj(true)?;
        let b = other._getobj(true)?;
        Ok(a == b)
    }

    /// RPython `_abstract_ptr.__nonzero__` (`lltype.py`):
    /// `self._obj is not None`, i.e. `_getobj(check=True)` — a freed pointer
    /// raises; a delayed pointer is assumed non-null.
    pub fn nonzero(&self) -> bool {
        match self._getobj(true) {
            Ok(Some(_)) => true,
            Ok(None) => false,
            Err(DelayedPointer) => true,
        }
    }

    /// RPython `_ptr._cast_to(self, PTRTYPE)` (`lltype.py`).
    ///
    /// Walks the struct super-chain to produce a re-typed pointer that
    /// aliases the same underlying allocation. Down-casts (positive
    /// `castable` depth) walk via the first field name (`super`);
    /// up-casts via `_parentstructure()`.
    ///
    /// Down-casts and identity casts re-point through the first field name.
    /// Null casts return `Ptr(target)._defl()`. Up-casts walk up the parent
    /// chain via `_parentstructure()` ([`Parentable::parentstructure`]),
    /// checking at each step that `struc` is the parent's first inlined field
    /// (`getattr(parent, PARENTTYPE._names[0]) != struc`) and then verifying
    /// the widened-to type equals `PTRTYPE.TO`.
    pub fn _cast_to(&self, ptrtype: &Ptr) -> Result<_ptr, CastWhateverError> {
        let down_or_up = castable(ptrtype, &self._TYPE).map_err(CastWhateverError::type_error)?;
        if down_or_up == 0 {
            return Ok(self.clone());
        }
        // upstream: `if not self: return PTRTYPE._defl()`.
        if !self.nonzero() {
            return Ok(ptrtype._defl());
        }
        // `if isinstance(self._obj, int): return _ptr(PTRTYPE, self._obj, solid=True)`
        if let Ok(Some(_ptr_obj::IntCast(n))) = self._obj0_value() {
            return Ok(_ptr::new_with_solid(
                ptrtype.clone(),
                Ok(Some(_ptr_obj::IntCast(n))),
                true,
            ));
        }
        if down_or_up < 0 {
            let mut u = -down_or_up;
            let mut struc = self._obj().map_err(|_| CastWhateverError::DelayedPointer)?;
            let mut parent_type: Option<LowLevelType> = None;
            while u > 0 {
                let parentable = parentable_of_obj(&struc).ok_or_else(|| {
                    CastWhateverError::type_error(format!(
                        "_ptr._cast_to: {struc:?} is not a _parentable"
                    ))
                })?;
                let parent = parentable.parentstructure(true).ok_or_else(|| {
                    CastWhateverError::runtime_error(format!("widening to trash: {self:?}"))
                })?;
                let ptype = parentable
                    .parent_type()
                    .expect("a parented container always records its parent type");
                let LowLevelType::Struct(ps) = &ptype else {
                    return Err(CastWhateverError::type_error(format!(
                        "_ptr._cast_to: up-cast parent {ptype:?} is not a struct"
                    )));
                };
                let first_name = ps._names.first().ok_or_else(|| {
                    CastWhateverError::type_error(format!(
                        "_ptr._cast_to: parent struct {:?} has no fields",
                        ps._name
                    ))
                })?;
                match first_field_container(&parent, first_name) {
                    Some(fc) if fc == struc => {}
                    _ => {
                        // `InvalidCast(CURTYPE, PTRTYPE)` is a TypeError.
                        return Err(CastWhateverError::type_error(format!(
                            "InvalidCast: {:?} to {:?}",
                            self._TYPE, ptrtype
                        )));
                    }
                }
                struc = parent;
                parent_type = Some(ptype);
                u -= 1;
            }
            let parent_type = parent_type.expect("an up-cast walks at least once");
            let target_type: LowLevelType = ptrtype.TO.clone().into();
            if parent_type != target_type {
                return Err(CastWhateverError::runtime_error(format!(
                    "widening {:?} inside {parent_type:?} instead of {target_type:?}",
                    self._TYPE
                )));
            }
            return Ok(_ptr::new_with_solid(
                ptrtype.clone(),
                Ok(Some(struc)),
                self._solid,
            ));
        }
        let mut current = self.clone();
        let mut steps = down_or_up;
        while steps > 0 {
            let to_struct = match &current._TYPE.TO {
                PtrTarget::Struct(s) => s.clone(),
                PtrTarget::ForwardReference(fwd) => match fwd.resolved() {
                    Some(LowLevelType::Struct(s)) => *s,
                    _ => {
                        return Err(CastWhateverError::type_error(format!(
                            "_ptr._cast_to: ForwardReference {fwd:?} did not \
                             resolve to a Struct"
                        )));
                    }
                },
                _ => {
                    return Err(CastWhateverError::type_error(format!(
                        "_ptr._cast_to: cast walk requires Struct target, got {:?}",
                        current._TYPE
                    )));
                }
            };
            let first_name = to_struct._names.first().ok_or_else(|| {
                CastWhateverError::type_error(format!(
                    "_ptr._cast_to: struct {:?} has no fields to walk",
                    to_struct._name
                ))
            })?;
            let lv = current
                .getattr(first_name)
                .map_err(CastWhateverError::type_error)?;
            let LowLevelValue::Ptr(next) = lv else {
                return Err(CastWhateverError::type_error(format!(
                    "_ptr._cast_to: vtable.{first_name} did not yield a Ptr value"
                )));
            };
            current = *next;
            steps -= 1;
        }
        let obj0 = current._obj0_value();
        Ok(_ptr::new_with_solid(ptrtype.clone(), obj0, self._solid))
    }

    pub fn _identityhash(&self) -> i64 {
        // `_abstract_ptr._identityhash` (`lltype.py`): `p = normalizeptr(self)`
        // then `hash(p._obj)` of the normalized container, not the `_ptr`
        // wrapper. `assert self._T._gckind == 'gc'` / `assert self` stay on
        // the original pointer.
        let p = normalizeptr(self, true)
            .expect("identityhash normalizeptr")
            .expect("gc identityhash requires a concrete underlying object");
        assert_eq!(self._TYPE._gckind(), GcKind::Gc);
        assert!(self.nonzero());
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        p._obj()
            .expect("gc identityhash requires a concrete underlying object")
            .hash(&mut hasher);
        hasher.finish() as i64
    }

    /// `_ptr._cast_to_int(check=True)` (`lltype.py`). Null is 0; a
    /// tagged-integer `_obj0` keeps that integer; otherwise
    /// `intmask(normalizeptr(self)._obj._getid())`.
    pub fn _cast_to_int(&self, check: bool) -> Result<i64, String> {
        let obj = self
            ._getobj(check)
            .map_err(|_| "DelayedPointer".to_string())?;
        let Some(obj) = obj else {
            return Ok(0);
        };
        if let _ptr_obj::IntCast(n) = obj {
            return Ok(n);
        }
        let Some(normalized) = normalizeptr(self, check)? else {
            return Ok(0);
        };
        let obj = normalized
            ._getobj(check)
            .map_err(|_| "DelayedPointer".to_string())?;
        let Some(obj) = obj else {
            return Ok(0);
        };
        if let _ptr_obj::IntCast(n) = obj {
            return Ok(n);
        }
        let result = obj._getid()?;
        if self._TYPE._gckind() == GcKind::Gc {
            assert!(result != 0 && (result & 3) == 0);
        }
        Ok(result)
    }

    pub fn call(&self, args: &[LowLevelValue]) -> LowLevelValue {
        match self
            ._obj()
            .expect("low-level function pointer example must expose an underlying object")
        {
            _ptr_obj::Func(func) => func.call(args),
            _ptr_obj::Struct(_) => panic!("{:?} instance is not callable", self._TYPE),
            _ptr_obj::Array(_) => panic!("{:?} instance is not callable", self._TYPE),
            _ptr_obj::Opaque(_) => panic!("{:?} instance is not callable", self._TYPE),
            _ptr_obj::Wref(_) => panic!("{:?} instance is not callable", self._TYPE),
            _ptr_obj::Subarray(_) => panic!("{:?} instance is not callable", self._TYPE),
            _ptr_obj::ArrayLenRef(_) => panic!("{:?} instance is not callable", self._TYPE),
            _ptr_obj::EndMarker(_) => panic!("{:?} instance is not callable", self._TYPE),
            _ptr_obj::IntCast(_) => panic!("{:?} instance is not callable", self._TYPE),
        }
    }

    /// RPython `_abstract_ptr._fixedlength` (`lltype.py`).
    /// Always calls `len(self)` first, which raises `TypeError` for
    /// non-array pointers (so `_fixedlength` cannot silently succeed
    /// on a struct/function/opaque pointer). Returns `Ok(Some(n))` for
    /// FixedSizeArray and `Ok(None)` for plain `Array`.
    pub fn _fixedlength(&self) -> Result<Option<i64>, String> {
        let length = self.len()?;
        let is_fixed_size = match &self._TYPE.TO {
            PtrTarget::FixedSizeArray(_) => true,
            PtrTarget::ForwardReference(forward_ref) => matches!(
                forward_ref.resolved(),
                Some(LowLevelType::FixedSizeArray(_))
            ),
            _ => false,
        };
        Ok(if is_fixed_size {
            Some(length as i64)
        } else {
            None
        })
    }

    fn _as_parent_value(&self) -> LowLevelValue {
        match self
            ._obj()
            .expect("low-level pointer example must expose an underlying object")
        {
            _ptr_obj::Func(_) => panic!("function pointer has no container parent"),
            _ptr_obj::Struct(obj) => LowLevelValue::Struct(Box::new(obj.clone())),
            _ptr_obj::Array(obj) => LowLevelValue::Array(Box::new(obj.clone())),
            _ptr_obj::Opaque(obj) => LowLevelValue::Opaque(Box::new(obj.clone())),
            _ptr_obj::Wref(_) => panic!("weakref has no container parent"),
            _ptr_obj::Subarray(_) => panic!("subarray has no container parent"),
            _ptr_obj::ArrayLenRef(_) => panic!("arraylenref has no container parent"),
            _ptr_obj::EndMarker(_) => panic!("endmarker has no container parent"),
            _ptr_obj::IntCast(_) => panic!("tagged-int pointer has no container parent"),
        }
    }

    /// Delegate to [`Ptr::_interior_ptr_type_with_index`] — the method
    /// is defined on the pointer *type* upstream; the value wrapper is
    /// kept here so existing `_ptr`-side call sites stay ergonomic.
    pub fn _interior_ptr_type_with_index(&self, to: &LowLevelType) -> Struct {
        self._TYPE._interior_ptr_type_with_index(to)
    }

    pub fn _expose(
        &self,
        offset: InteriorOffset,
        value: LowLevelValue,
    ) -> Result<LowLevelValue, String> {
        // `T = typeOf(val)` raises for an uninitialized cell, such as one of a
        // `_fixedsizearray`.
        let value = value.initialized(|| "typeOf uninitialized value".to_string())?;
        let wrap_as_interior_ptr = self._TYPE._gckind() == GcKind::Gc;
        Ok(match value {
            LowLevelValue::Struct(obj) => {
                if wrap_as_interior_ptr && obj.TYPE._gckind == GcKind::Raw {
                    LowLevelValue::InteriorPtr(Arc::new(_interior_ptr {
                        _T: LowLevelType::Struct(Box::new(obj.TYPE.clone())),
                        _parent: self._as_parent_value(),
                        _offsets: vec![offset],
                    }))
                } else {
                    LowLevelValue::Ptr(Box::new(_ptr::new_with_solid(
                        Ptr {
                            TO: PtrTarget::Struct(obj.TYPE.clone()),
                        },
                        Ok(Some(_ptr_obj::Struct(*obj))),
                        self._solid,
                    )))
                }
            }
            LowLevelValue::Array(obj) => {
                let target = match &obj.TYPE {
                    ArrayContainer::Array(array_t) => PtrTarget::Array(array_t.clone()),
                    ArrayContainer::FixedSizeArray(array_t) => {
                        PtrTarget::FixedSizeArray(array_t.clone())
                    }
                };
                if wrap_as_interior_ptr && target._gckind() == GcKind::Raw {
                    LowLevelValue::InteriorPtr(Arc::new(_interior_ptr {
                        _T: LowLevelType::from(target.clone()),
                        _parent: self._as_parent_value(),
                        _offsets: vec![offset],
                    }))
                } else {
                    LowLevelValue::Ptr(Box::new(_ptr::new_with_solid(
                        Ptr { TO: target },
                        Ok(Some(_ptr_obj::Array(*obj))),
                        self._solid,
                    )))
                }
            }
            LowLevelValue::Opaque(obj) => LowLevelValue::Ptr(Box::new(_ptr::new_with_solid(
                Ptr {
                    TO: PtrTarget::Opaque(obj.TYPE.clone()),
                },
                Ok(Some(_ptr_obj::Opaque(*obj))),
                self._solid,
            ))),
            other => other,
        })
    }

    pub fn _lookup_adtmeth(&self, member_name: &str) -> Result<LowLevelAdtMember, AttributeError> {
        // `_ptr._lookup_adtmeth` (`lltype.py`): any `ContainerType`,
        // including Array, looks up `self._T._adtmeths`.
        let ptrtype = LowLevelPointerType::Ptr(self._TYPE.clone());
        match &self._TYPE.TO {
            PtrTarget::Struct(struct_t) => struct_t._lookup_adtmeth(member_name, &ptrtype),
            PtrTarget::Array(array_t) => array_t._lookup_adtmeth(member_name, &ptrtype),
            PtrTarget::ForwardReference(forward_ref) => match forward_ref.resolved() {
                Some(LowLevelType::Struct(struct_t)) => {
                    struct_t._lookup_adtmeth(member_name, &ptrtype)
                }
                Some(LowLevelType::Array(array_t)) => {
                    array_t._lookup_adtmeth(member_name, &ptrtype)
                }
                _ => Err(AttributeError),
            },
            _ => Err(AttributeError),
        }
    }

    pub fn getattr(&self, field_name: &str) -> Result<LowLevelValue, String> {
        // `FixedSizeArray` is a `Struct` whose `_flds` are `itemN`
        // (`FixedSizeArray.__init__`). The port stores the items in an
        // `_array`, so the field read is `getitem` then `_expose`
        // (`_ptr.__getattr__`). `FixedSizeArray._first_struct` is
        // `(None, None)`.
        if let Some(index) = self._TYPE.TO.fixed_size_item_index(field_name) {
            let index = index as i64;
            let obj = self._container("_getattr")?;
            if let Some((start, stop)) = obj.container_getbounds() {
                if !(start <= index && index < stop) {
                    return Err(self._TYPE._nofield(field_name));
                }
            }
            // `_struct._getattr` checks the cell `_fixedsizearray.getitem`
            // hands out.
            let value = obj
                .container_getitem(index)?
                .initialized(|| format!("<{obj}>.{field_name}"))?;
            return self._expose(InteriorOffset::Field(field_name.to_owned()), value);
        }
        if (matches!(&self._TYPE.TO, PtrTarget::Struct(_))
            || matches!(
                &self._TYPE.TO,
                PtrTarget::ForwardReference(forward_ref)
                    if matches!(forward_ref.resolved(), Some(LowLevelType::Struct(_)))
            ))
            && let _ptr_obj::Struct(obj) = self._container("_getattr")?
            && obj.TYPE.getattr_field_type(field_name).is_some()
        {
            let value = obj._getattr(field_name, false)?;
            return self._expose(InteriorOffset::Field(field_name.to_owned()), value);
        }
        match self._lookup_adtmeth(field_name) {
            Ok(_) => panic!("{ADT_MEMBER_READ}"),
            Err(AttributeError) => Err(self._TYPE._nofield(field_name)),
        }
    }

    pub fn getitem(&self, index: i64) -> Result<LowLevelValue, String> {
        if self._TYPE.TO.array_of_length().is_some() {
            // `o = self._obj.getitem(i)` (lltype.py) — dispatched to the
            // container, so `_subarray`/`_arraylenref` interior pointers (from
            // `direct_fieldptr`/`direct_arrayitems`/`ArrayLengthOffset`) read
            // through too, not only `_array`.
            let obj = self._container("getbounds")?;
            // `start, stop = self._obj.getbounds(); if not (start <= i < stop):
            // raise IndexError("array index out of bounds")` (lltype.py-
            // 1293) — the bounds check happens at the pointer level, ahead of
            // the container `getitem`, so an out-of-range index (a backward
            // `_subarray`, a non-zero `_arraylenref`) is an array-index error
            // rather than a container panic.
            if let Some((start, stop)) = obj.container_getbounds() {
                if !(start <= index && index < stop) {
                    return Err(format!("array index out of bounds: {index}"));
                }
            }
            let value = obj.container_getitem(index)?;
            return self._expose(InteriorOffset::Index(index), value);
        }
        Err(format!("{:?} instance is not an array", self._TYPE))
    }

    pub fn setattr(&mut self, field_name: &str, val: LowLevelValue) -> Result<(), String> {
        // `itemN` is a field of `FixedSizeArray` (`FixedSizeArray.__init__`,
        // `_ptr.__setattr__`). The port's items live in the `_array`.
        if let Some(index) = self._TYPE.TO.fixed_size_item_index(field_name) {
            let field_t = self._TYPE.TO.array_of_length().map(|(OF, _)| OF);
            let got_t = try_typeOf_value(&val)?;
            if field_t.as_ref() != Some(&got_t) {
                return Err(format!(
                    "{:?} instance field {field_name:?}:\nexpects {field_t:?}\n    got {got_t:?}",
                    self._TYPE
                ));
            }
            return self.setitem(index as i64, val);
        }
        let struct_t = match &self._TYPE.TO {
            PtrTarget::Struct(struct_t) => Some(struct_t.clone()),
            PtrTarget::ForwardReference(forward_ref) => match forward_ref.resolved() {
                Some(LowLevelType::Struct(struct_t)) => Some(*struct_t),
                _ => None,
            },
            _ => None,
        };
        if let Some(struct_t) = &struct_t
            && let Some(field_t) = struct_t.getattr_field_type(field_name)
        {
            let got_t = try_typeOf_value(&val)?;
            if field_t != got_t {
                return Err(format!(
                    "{} instance field {:?}:\nexpects {:?}\n    got {:?}",
                    struct_t._name, field_name, field_t, got_t
                ));
            }
            let obj = self
                ._obj0_value()
                .map_err(|_| {
                    format!(
                        "delayed pointer {:?} has no field {:?}",
                        self._TYPE, field_name
                    )
                })?
                .expect("non-null struct pointer must expose an underlying object");
            let _ptr_obj::Struct(obj) = obj else {
                panic!("struct pointer must expose a struct object");
            };
            if !obj._setattr(field_name, val) {
                panic!("struct object must expose declared field {field_name:?}");
            }
            return Ok(());
        }
        Err(self._TYPE._nofield(field_name))
    }

    /// Variant of [`Self::setattr`] that descends through nested Struct
    /// fields named by `path` before writing `field`. The pointer
    /// continues to alias the same underlying allocation (unlike
    /// `_ptr.getattr("super")` which returns a detached copy of the
    /// substruct). Required by `ClassRepr.init_vtable` to write
    /// `subclassrange_min/max` / `rtti` on the OBJECT_VTABLE substruct
    /// nested inside a per-class vtable allocation.
    pub fn setattr_at_path(
        &mut self,
        path: &[&str],
        field: &str,
        val: LowLevelValue,
    ) -> Result<(), String> {
        let obj = self
            ._obj0_value()
            .map_err(|_| {
                format!(
                    "delayed pointer {:?} has no nested field {:?}",
                    self._TYPE, field
                )
            })?
            .expect("non-null struct pointer must expose an underlying object");
        let _ptr_obj::Struct(obj) = obj else {
            return Err(format!(
                "setattr_at_path: pointer {:?} does not target a Struct",
                self._TYPE
            ));
        };
        if !obj._setattr_descending(path, field, val) {
            return Err(format!(
                "setattr_at_path: nested write at path={:?} field={:?} failed",
                path, field
            ));
        }
        Ok(())
    }

    pub fn setitem(&mut self, index: i64, val: LowLevelValue) -> Result<(), String> {
        let Some((OF, _)) = self._TYPE.TO.array_of_length() else {
            return Err(format!("{:?} instance is not an array", self._TYPE));
        };
        let val = array_item_value(&self._TYPE.TO, &OF, val)?;
        // `self._obj.setitem(i, val)` (lltype.py) — dispatched to the
        // container so `_subarray` interior pointers (from `direct_fieldptr`/
        // `direct_arrayitems`) write back through their parent, not only
        // `_array`. Element-type validity is checked above and re-asserted by
        // the container's own `setitem`.
        let obj = self._container("getbounds")?;
        // `start, stop = self._obj.getbounds(); if not (start <= i < stop):
        // raise IndexError` (lltype.py) — bounds-check at the pointer
        // level before dispatching, mirroring `__getitem__`.
        if let Some((start, stop)) = obj.container_getbounds() {
            if !(start <= index && index < stop) {
                return Err(format!("array index out of bounds: {index}"));
            }
        }
        if !obj.container_setitem(index, val) {
            return Err(format!("array index out of bounds: {index}"));
        }
        Ok(())
    }

    /// `_abstract_ptr.__len__` (`lltype.py`).
    pub fn len(&self) -> Result<usize, String> {
        match self._TYPE.TO.array_of_length() {
            Some((_, has_length)) => match has_length? {
                HasLength::Yes => self._container("getlength")?.container_getlength(),
                HasLength::No => Err(no_length_attribute(&self._TYPE.TO)),
            },
            None => Err(format!("{:?} instance is not an array", self._TYPE)),
        }
    }

    /// `self._obj`, of which the caller reads `attribute`: `None` and the
    /// integer of a cast pointer have none, and a container that was freed or
    /// collected raises.
    fn _container(&self, attribute: &str) -> Result<_ptr_obj, String> {
        let type_name = match self._try_getobj(true)? {
            Ok(Some(_ptr_obj::IntCast(_))) => "int",
            Ok(Some(obj)) => return Ok(obj),
            Ok(None) => "NoneType",
            Err(_) => return Err(format!("DelayedPointer: {:?}", self._TYPE)),
        };
        Err(format!(
            "AttributeError: '{type_name}' object has no attribute '{attribute}'"
        ))
    }

    pub fn is_empty(&self) -> Result<bool, String> {
        self.len().map(|len| len == 0)
    }
}

impl _interior_ptr {
    pub fn _togckind(&self) -> GcKind {
        self._T._gckind()
    }

    pub fn nonzero(&self) -> bool {
        panic!("do not test an interior pointer for nullity")
    }

    pub fn _same_obj(&self, other: &_interior_ptr) -> bool {
        self._obj() == other._obj()
    }

    /// `_interior_ptr._get_obj` (`lltype.py`).
    pub fn _obj(&self) -> LowLevelValue {
        self._try_obj().unwrap_or_else(|e| panic!("{e}"))
    }

    /// [`Self::_obj`] with what it raises as a result.
    fn _try_obj(&self) -> Result<LowLevelValue, String> {
        if matches!(self._parent, LowLevelValue::Void) {
            return Err(NO_PARENT.to_string());
        }
        if let Some(parentable) = parentable_of(&self._parent) {
            parentable
                .try_check()
                .map_err(|message| format!("RuntimeError: {message}"))?;
        }
        let mut ob = self._parent.clone();
        for offset in &self._offsets {
            ob = match (offset, &ob) {
                (InteriorOffset::Field(name), _) => container_getattr(&ob, name)?,
                (InteriorOffset::Index(index), LowLevelValue::Array(obj)) => {
                    obj.getitem(array_index(*index)?, UninitializedOk::False)?
                }
                (offset, other) => {
                    return Err(format!(
                        "invalid interior ptr offset {offset:?} on {other:?}"
                    ));
                }
            };
        }
        Ok(ob)
    }

    /// `_abstract_ptr.__eq__` of two interior pointers, as [`_ptr::_try_eq`]:
    /// `_interior_ptr` has no `_TYPE`, so reading it raises.
    pub(crate) fn _try_eq(&self, _other: &Self) -> Result<bool, String> {
        Err(format!(
            "AttributeError: {:?} instance has no field '_TYPE'",
            self._T
        ))
    }

    /// `_interior_ptr._get_TYPE` (`lltype.py`), which no property exposes.
    pub fn _TYPE(&self) -> InteriorPtr {
        if matches!(self._parent, LowLevelValue::Void) {
            panic!("{NO_PARENT}");
        }
        InteriorPtr {
            PARENTTYPE: Box::new(typeOf_value(&self._parent)),
            TO: Box::new(self._T.clone()),
            offsets: self._offsets.clone(),
        }
    }

    pub fn _lookup_adtmeth(&self, member_name: &str) -> Result<LowLevelAdtMember, AttributeError> {
        let adtmeths = match &self._T {
            LowLevelType::Struct(t) => &t._adtmeths,
            LowLevelType::Array(t) => &t._adtmeths,
            _ => return Err(AttributeError),
        };
        // `_TYPE` needs the parent, which only a member that exists asks for.
        if adtmeths.get(member_name).is_none() {
            return Err(AttributeError);
        }
        let ptrtype = LowLevelPointerType::InteriorPtr(self._TYPE());
        lookup_adtmeth_member(adtmeths, member_name, &ptrtype)
    }

    /// RPython `_abstract_ptr._fixedlength` (`lltype.py`),
    /// inherited by `_interior_ptr`. Always runs `len()` first so
    /// non-array interior pointers surface the upstream `TypeError`.
    pub fn _fixedlength(&self) -> Result<Option<i64>, String> {
        let length = self.len()?;
        Ok(matches!(self._T, LowLevelType::FixedSizeArray(_)).then_some(length as i64))
    }

    pub fn _expose(
        &self,
        offset: InteriorOffset,
        value: LowLevelValue,
    ) -> Result<LowLevelValue, String> {
        // `T = typeOf(val)` raises for an uninitialized cell, such as one of a
        // `_fixedsizearray`.
        let value = value.initialized(|| "typeOf uninitialized value".to_string())?;
        let typ = typeOf_value(&value);
        Ok(match typ {
            LowLevelType::Struct(_)
            | LowLevelType::Array(_)
            | LowLevelType::FixedSizeArray(_)
            | LowLevelType::Opaque(_) => {
                assert_eq!(typ._gckind(), GcKind::Raw);
                let mut offsets = self._offsets.clone();
                offsets.push(offset);
                LowLevelValue::InteriorPtr(Arc::new(_interior_ptr {
                    _T: typ,
                    _parent: self._parent.clone(),
                    _offsets: offsets,
                }))
            }
            _ => value,
        })
    }

    pub fn getattr(&self, field_name: &str) -> Result<LowLevelValue, String> {
        if self._T.struct_field_type(field_name).is_none() {
            return match self._lookup_adtmeth(field_name) {
                Ok(_) => panic!("{ADT_MEMBER_READ}"),
                Err(AttributeError) => Err(self._nofield(field_name)),
            };
        }
        let value = container_getattr(&self._try_obj()?, field_name)?;
        self._expose(InteriorOffset::Field(field_name.to_owned()), value)
    }

    fn _nofield(&self, field_name: &str) -> String {
        format!("{:?} instance has no field {:?}", self._T, field_name)
    }

    pub fn setitem(&self, index: i64, val: LowLevelValue) -> Result<(), String> {
        let Some((OF, _)) = self._T.array_of_length() else {
            return Err(format!("{:?} instance is not an array", self._T));
        };
        let val = array_item_value(&self._T, &OF, val)?;
        if !self._array()?.setitem(array_index(index)?, val) {
            return Err(format!("array index out of bounds: {index}"));
        }
        Ok(())
    }

    /// `self._obj` of an array.
    fn _array(&self) -> Result<Box<_array>, String> {
        match self._try_obj()? {
            LowLevelValue::Array(obj) => Ok(obj),
            _ => Err(format!("{:?} instance is not an array", self._T)),
        }
    }

    pub fn getitem(&self, index: i64) -> Result<LowLevelValue, String> {
        let value = self
            ._array()?
            .getitem(array_index(index)?, UninitializedOk::False)?;
        self._expose(InteriorOffset::Index(index), value)
    }

    pub fn setattr(&self, field_name: &str, val: LowLevelValue) -> Result<(), String> {
        let Some(field_t) = self._T.struct_field_type(field_name) else {
            return Err(self._nofield(field_name));
        };
        let got_t = try_typeOf_value(&val)?;
        if field_t != got_t {
            return Err(format!(
                "{:?} instance field {:?}:\nexpects {:?}\n    got {:?}",
                self._T, field_name, field_t, got_t
            ));
        }
        if !container_setattr(&self._try_obj()?, field_name, val) {
            return Err(self._nofield(field_name));
        }
        Ok(())
    }

    /// `_abstract_ptr.__len__` (`lltype.py`).
    pub fn len(&self) -> Result<usize, String> {
        if let Some((_, has_length)) = self._T.array_of_length()
            && has_length? == HasLength::No
        {
            return Err(no_length_attribute(&self._T));
        }
        Ok(self._array()?.getlength())
    }

    pub fn is_empty(&self) -> Result<bool, String> {
        self.len().map(|len| len == 0)
    }

    pub fn call(&self, _args: &[LowLevelValue]) -> LowLevelValue {
        panic!("{:?} instance is not callable", self._TYPE())
    }
}

/// `_interior_ptr._get_obj` and `_get_TYPE` without a parent: `raise
/// RuntimeError`.
const NO_PARENT: &str = "RuntimeError: ";

/// The annotator resolves an ADT member before anything reads it as a value.
const ADT_MEMBER_READ: &str =
    "_abstract_ptr.__getattr__ adtmethod path must be handled by SomePtr.getattr first";

/// The truth value of `T._hints.get(name, False)`, with what the truth test
/// raises as a result.
pub(crate) fn try_hint(hints: &frozendict<ConstValue>, name: &str) -> Result<bool, String> {
    let Some(value) = hints.get(name) else {
        return Ok(false);
    };
    value.try_truthy()
}

/// [`try_hint`] where nothing catches the exception.
fn has_hint(hints: &frozendict<ConstValue>, name: &str) -> bool {
    try_hint(hints, name).unwrap_or_else(|exception| panic!("{exception}"))
}

/// `Struct._immutable_field` (`lltype.py`) for the `_hints` of the struct
/// `name`, with the `AttributeError` of a `FieldListAccessor` that is not
/// initialized as a result.
fn struct_immutable_field(
    hints: &frozendict<ConstValue>,
    name: &str,
    field: Option<&str>,
) -> Result<ImmutableField, String> {
    if try_hint(hints, "immutable")? {
        return Ok(ImmutableField::True);
    }
    match hints.get("immutable_fields") {
        Some(ConstValue::Opaque(opaque)) => {
            if let Some(accessor) = opaque.downcast_ref::<Mutex<FieldListAccessor>>() {
                let accessor = accessor.lock();
                // `Struct._immutable_field` reads `accessor.fields[field]`
                // and catches `KeyError`. `FieldListAccessor.initialize`
                // has not run when `TYPE` is None.
                if accessor.TYPE.is_none() {
                    let field = field.unwrap_or("None");
                    return Err(format!(
                        "AttributeError: FieldListAccessor not initialized: STRUCT {name} field {field}"
                    ));
                }
                // No string key equals an index.
                if let Some(field) = field
                    && let Some(rank) = accessor.fields.get(field)
                {
                    return Ok(ImmutableField::Rank(*rank));
                }
            }
        }
        Some(ConstValue::Dict(fields)) => {
            if let Some(field) = field
                && let Some(value) = fields.get(&ConstValue::byte_str(field))
            {
                let Some(name) = value.as_pystr() else {
                    panic!(
                        "_hints['immutable_fields'][{field:?}] is not a rank name, got {value:?}"
                    );
                };
                let Some(rank) = ImmutableRanking::by_name(name) else {
                    panic!("unknown ImmutableRanking name {name:?}");
                };
                return Ok(ImmutableField::Rank(rank));
            }
        }
        _ => {}
    }
    Ok(ImmutableField::False)
}

/// The negation of `T._hints.get('nolength', False)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HasLength {
    Yes,
    No,
}

impl HasLength {
    fn of(hints: &frozendict<ConstValue>) -> Result<Self, String> {
        try_hint(hints, "nolength").map(|nolength| match nolength {
            true => Self::No,
            false => Self::Yes,
        })
    }
}

impl LowLevelType {
    /// `isinstance(T, (Array, FixedSizeArray))`: the item type `T.OF`, and
    /// whether the array has a length.
    fn array_of_length(&self) -> Option<(LowLevelType, Result<HasLength, String>)> {
        match self {
            LowLevelType::Array(t) => Some((t.OF.clone(), HasLength::of(&t._hints))),
            LowLevelType::FixedSizeArray(t) => Some((t.OF.clone(), HasLength::of(&t._hints))),
            LowLevelType::ForwardReference(t) => t.resolved()?.array_of_length(),
            _ => None,
        }
    }
}

impl PtrTarget {
    /// [`LowLevelType::array_of_length`] of the pointed-to type.
    fn array_of_length(&self) -> Option<(LowLevelType, Result<HasLength, String>)> {
        match self {
            PtrTarget::Array(t) => Some((t.OF.clone(), HasLength::of(&t._hints))),
            PtrTarget::FixedSizeArray(t) => Some((t.OF.clone(), HasLength::of(&t._hints))),
            PtrTarget::ForwardReference(t) => t.resolved()?.array_of_length(),
            _ => None,
        }
    }
}

fn no_length_attribute(T: &impl fmt::Debug) -> String {
    format!("TypeError: {T:?} instance has no length attribute")
}

/// The value that `_abstract_ptr.__setitem__` (`lltype.py`) stores in an item
/// of type `OF` of the array `T`.
fn array_item_value(
    T: &impl fmt::Debug,
    OF: &LowLevelType,
    val: LowLevelValue,
) -> Result<LowLevelValue, String> {
    if OF.is_container_type() {
        return Err("TypeError: cannot directly assign to container array items".to_string());
    }
    let got = try_typeOf_value(&val)?;
    if got == *OF {
        return Ok(val);
    }
    // Any pointer is convertible to void*.
    if let LowLevelValue::Ptr(_) = &val
        && *OF == *rffi::VOIDP
    {
        let ConstValue::LLPtr(p) =
            rffi::cast_value(OF, &val.to_constvalue()?).map_err(|e| e.to_string())?
        else {
            unreachable!("a cast to a pointer type gives a pointer");
        };
        return Ok(LowLevelValue::Ptr(p));
    }
    Err(format!("{T:?} items:\nexpect {OF:?}\n   got {got:?}"))
}

/// `getattr(container, name)` of a `_struct`, or of a `_fixedsizearray`, whose
/// fields are its items (`FixedSizeArray.__init__`).
pub(crate) fn container_getattr(
    container: &LowLevelValue,
    name: &str,
) -> Result<LowLevelValue, String> {
    match container {
        LowLevelValue::Struct(obj) => obj._getattr(name, false),
        LowLevelValue::Array(obj) => {
            obj.getitem(fixed_size_item(obj, name)?, UninitializedOk::False)
        }
        other => Err(format!("{other:?} has no field {name:?}")),
    }
}

/// `setattr(container, name, value)`, as [`container_getattr`]. `false` when
/// there is no such field.
fn container_setattr(container: &LowLevelValue, name: &str, value: LowLevelValue) -> bool {
    match container {
        LowLevelValue::Struct(obj) => obj._setattr(name, value),
        LowLevelValue::Array(obj) => {
            fixed_size_item(obj, name).is_ok_and(|index| obj.setitem(index, value))
        }
        _ => false,
    }
}

/// The index of the field `itemN` of a `_fixedsizearray`.
fn fixed_size_item(array: &_array, name: &str) -> Result<usize, String> {
    match &array.TYPE {
        ArrayContainer::FixedSizeArray(t) => t.item_index(name),
        ArrayContainer::Array(_) => None,
    }
    .ok_or_else(|| format!("{:?} has no field {name:?}", array.TYPE))
}

impl LowLevelValue {
    /// `if isinstance(r, _uninitialized) and not uninitialized_ok: raise
    /// UninitializedMemoryAccess(...)` of `_struct._getattr` and
    /// `_array.getitem` (`lltype.py`).
    fn initialized(self, what: impl FnOnce() -> String) -> Result<LowLevelValue, String> {
        match self {
            LowLevelValue::Uninitialized(_) => {
                Err(format!("{UninitializedMemoryAccess}: {}", what()))
            }
            value => Ok(value),
        }
    }
}

impl LowLevelType {
    /// RPython `LowLevelType._allocate(self, initialization, parent=None,
    /// parentindex=None)` (`lltype.py`) with the overrides of `Struct`,
    /// `Primitive` and `Ptr`. The container constructors link the parent.
    pub fn _allocate(&self, initialization: Initialization) -> LowLevelValue {
        let uninitialized =
            || LowLevelValue::Uninitialized(Box::new(_uninitialized { TYPE: self.clone() }));
        match self {
            LowLevelType::Struct(t) => {
                LowLevelValue::Struct(Box::new(t._allocate_container(None, initialization)))
            }
            LowLevelType::FixedSizeArray(t) => {
                LowLevelValue::Array(Box::new(t._allocate_container(initialization)))
            }
            LowLevelType::ForwardReference(fwd) => fwd
                .resolved()
                .expect("ForwardReference must be resolved before _allocate()")
                ._allocate(initialization),
            // The base method raises `NotImplementedError`. An array needs a
            // length, so it is not a field or an item by itself.
            LowLevelType::Func(_) | LowLevelType::Array(_) | LowLevelType::InteriorPtr(_) => {
                panic!("NotImplementedError: _allocate of {self:?}")
            }
            _ if initialization == Initialization::Example => self._defl(),
            LowLevelType::Ptr(ptr)
                if initialization == Initialization::Malloc && ptr._needsgc() =>
            {
                self._defl()
            }
            LowLevelType::Void | LowLevelType::Opaque(_) => self._defl(),
            _ => uninitialized(),
        }
    }

    pub fn _defl(&self) -> LowLevelValue {
        match self {
            LowLevelType::Void => LowLevelValue::Void,
            LowLevelType::Signed => LowLevelValue::Signed(0),
            LowLevelType::Unsigned => LowLevelValue::Unsigned(0),
            LowLevelType::SignedLongLong => LowLevelValue::Signed(0),
            LowLevelType::SignedLongLongLong => LowLevelValue::SignedLongLongLong(0),
            LowLevelType::UnsignedLongLong => LowLevelValue::Unsigned(0),
            LowLevelType::UnsignedLongLongLong => LowLevelValue::UnsignedLongLongLong(0),
            LowLevelType::Bool => LowLevelValue::Bool(false),
            LowLevelType::Float => LowLevelValue::Float(0.0f64.to_bits()),
            LowLevelType::SingleFloat => LowLevelValue::SingleFloat(0.0f32.to_bits()),
            LowLevelType::LongFloat => LowLevelValue::LongFloat(0.0f64.to_bits()),
            LowLevelType::Char => LowLevelValue::Char('\0'),
            LowLevelType::UniChar => LowLevelValue::UniChar(0),
            // upstream `Address = Primitive("Address", NULL)` with
            // `NULL = fakeaddress(None)` — `_defl` returns the NULL
            // sentinel.
            LowLevelType::Address => LowLevelValue::Address(_address::Null),
            // `Primitive._defl` is `_type()` = 0 for a Number.
            LowLevelType::Number(n) => LowLevelValue::Number(n.clone(), 0),
            LowLevelType::Func(_) => {
                panic!("FuncType has no standalone low-level value default")
            }
            LowLevelType::Struct(struct_t) => {
                LowLevelValue::Struct(Box::new(struct_t._container_example()))
            }
            LowLevelType::Array(array_t) => {
                LowLevelValue::Array(Box::new(array_t._container_example()))
            }
            LowLevelType::FixedSizeArray(array_t) => {
                LowLevelValue::Array(Box::new(array_t._container_example()))
            }
            LowLevelType::Opaque(opaque_t) => {
                LowLevelValue::Opaque(Box::new(opaque_t._container_example()))
            }
            LowLevelType::ForwardReference(fwd) => match fwd.resolved() {
                // Once a ForwardReference has `become` its real type, its
                // `_defl()` must mirror the resolved container — upstream
                // mutates `fwd.__class__` / `fwd.__dict__` at `become` so the
                // `_defl` lookup dispatches through the real type directly
                // (lltype.py). Pyre carries the `ForwardReference`
                // wrapper, so resolve explicitly here.
                Some(resolved) => resolved._defl(),
                None => panic!("ForwardReference must be resolved before _defl()"),
            },
            LowLevelType::Ptr(ptr) => LowLevelValue::Ptr(Box::new(ptr._defl())),
            LowLevelType::InteriorPtr(ptr) => LowLevelValue::InteriorPtr(Arc::new(ptr._example())),
        }
    }
}

pub fn typeOf(ptr: &_ptr) -> Ptr {
    ptr._TYPE.clone()
}

pub fn identityhash(p: &_ptr) -> i64 {
    assert!(p.nonzero());
    p._identityhash()
}

/// RPython `free(p, flavor, track_allocation=True)` (`lltype.py`).
pub fn free(p: &_ptr, flavor: &str, track_allocation: bool) -> Result<(), String> {
    if flavor.starts_with("gc") {
        return Err("gc flavor free".to_string());
    }
    if p._togckind() != GcKind::Raw {
        return Err("free(): only for pointers to non-gc containers".to_string());
    }
    let obj = p
        ._obj()
        .map_err(|_| "free(): delayed pointer has no concrete container".to_string())?;
    if track_allocation {
        leakfinder::remember_free(&obj)?;
    }
    obj._free()
}

impl LowLevelValue {
    /// The unicode `Constant` value of a `UniChar`: one-character text, or
    /// the bare code point for a surrogate, which no `String` holds.
    pub(crate) fn unichar_constvalue(cp: u32) -> ConstValue {
        match char::from_u32(cp) {
            Some(ch) => ConstValue::uni_str(ch.to_string()),
            None => ConstValue::UniChar(cp),
        }
    }

    /// The `ConstValue` that carries this value: the one `typeOf_const` gives
    /// the same type for. A container is no value of a constant.
    pub(crate) fn to_constvalue(&self) -> Result<ConstValue, String> {
        match self {
            LowLevelValue::Void => Ok(ConstValue::None),
            LowLevelValue::Signed(n) => Ok(ConstValue::Int(*n)),
            LowLevelValue::Unsigned(u) => Ok(ConstValue::UInt(*u)),
            LowLevelValue::Number(n, v) => Ok(ConstValue::rint(n._type, *v)),
            LowLevelValue::SignedLongLongLong(n) => Ok(ConstValue::Int128(*n)),
            LowLevelValue::UnsignedLongLongLong(u) => Ok(ConstValue::UInt128(*u)),
            LowLevelValue::Bool(b) => Ok(ConstValue::Bool(*b)),
            LowLevelValue::Float(bits) => Ok(ConstValue::Float(*bits)),
            LowLevelValue::SingleFloat(bits) => Ok(ConstValue::SingleFloat(*bits)),
            LowLevelValue::LongFloat(bits) => Ok(ConstValue::LongFloat(*bits)),
            LowLevelValue::Char(c) => Ok(ConstValue::ByteStr(vec![*c as u8])),
            LowLevelValue::UniChar(c) => Ok(LowLevelValue::unichar_constvalue(*c)),
            LowLevelValue::Ptr(p) => Ok(ConstValue::LLPtr(p.clone())),
            LowLevelValue::InteriorPtr(p) => Ok(ConstValue::LLInteriorPtr(p.clone())),
            LowLevelValue::Address(a) => Ok(ConstValue::LLAddress(a.clone())),
            LowLevelValue::Struct(_)
            | LowLevelValue::Array(_)
            | LowLevelValue::Opaque(_)
            | LowLevelValue::Uninitialized(_) => {
                Err(format!("cannot convert {self:?} to a ConstValue"))
            }
        }
    }
}

/// `typeOf(value)` (`lltype.py`).
pub fn typeOf_value(value: &LowLevelValue) -> ConcretetypePlaceholder {
    try_typeOf_value(value).unwrap_or_else(|exception| panic!("{exception}"))
}

/// The exception of `typeOf` for an interior pointer.
const TYPEOF_INTERIOR_PTR: &str = "typeOf('_interior_ptr' object)";

/// [`typeOf_value`] with what it raises as a result.
pub(crate) fn try_typeOf_value(value: &LowLevelValue) -> Result<ConcretetypePlaceholder, String> {
    Ok(match value {
        LowLevelValue::Void => LowLevelType::Void,
        LowLevelValue::Signed(_) => LowLevelType::Signed,
        LowLevelValue::Unsigned(_) => LowLevelType::Unsigned,
        LowLevelValue::SignedLongLongLong(_) => LowLevelType::SignedLongLongLong,
        LowLevelValue::UnsignedLongLongLong(_) => LowLevelType::UnsignedLongLongLong,
        LowLevelValue::Bool(_) => LowLevelType::Bool,
        LowLevelValue::Float(_) => LowLevelType::Float,
        LowLevelValue::SingleFloat(_) => LowLevelType::SingleFloat,
        LowLevelValue::LongFloat(_) => LowLevelType::LongFloat,
        LowLevelValue::Char(_) => LowLevelType::Char,
        LowLevelValue::UniChar(_) => LowLevelType::UniChar,
        LowLevelValue::Address(_) => LowLevelType::Address,
        LowLevelValue::Number(n, _) => LowLevelType::Number(n.clone()),
        LowLevelValue::Struct(obj) => LowLevelType::Struct(Box::new(obj.TYPE.clone())),
        LowLevelValue::Array(obj) => match &obj.TYPE {
            ArrayContainer::Array(array_t) => LowLevelType::Array(Box::new(array_t.clone())),
            ArrayContainer::FixedSizeArray(array_t) => {
                LowLevelType::FixedSizeArray(Box::new(array_t.clone()))
            }
        },
        LowLevelValue::Opaque(obj) => LowLevelType::Opaque(Box::new(obj.TYPE.clone())),
        LowLevelValue::Ptr(ptr) => LowLevelType::Ptr(Box::new(typeOf(ptr))),
        LowLevelValue::InteriorPtr(_) => return Err(format!("TypeError: {TYPEOF_INTERIOR_PTR}")),
        LowLevelValue::Uninitialized(_) => {
            return Err(format!(
                "{UninitializedMemoryAccess}: typeOf uninitialized value"
            ));
        }
    })
}

/// RPython `isCompatibleType(TYPE1, TYPE2)` (`lltype.py`):
/// dispatches to `TYPE1._is_compatible(TYPE2)`. The Rust port folds
/// `LowLevelType._is_compatible = __eq__` into [`PartialEq`].
pub fn isCompatibleType(TYPE1: &LowLevelType, TYPE2: &LowLevelType) -> bool {
    TYPE1 == TYPE2
}

/// RPython `enforce(TYPE, value)` (`lltype.py`): return `value`
/// if `typeOf(value) == TYPE`, otherwise raise `TypeError`.
pub fn enforce(TYPE: &LowLevelType, value: LowLevelValue) -> Result<LowLevelValue, String> {
    let got = try_typeOf_value(&value)?;
    if isCompatibleType(&got, TYPE) {
        Ok(value)
    } else {
        Err(format!("expected {TYPE:?}, got {got:?}"))
    }
}

/// RPython `normalizeptr(p, check=True)` (`lltype.py`): cast a
/// pointer to the largest containing structure, unwrapping hidden opaques.
/// Null pointers return `None`; tagged integer pointers and special
/// carry-around-for-tests pointers are already normalized.
pub fn normalizeptr(p: &_ptr, check: bool) -> Result<Option<_ptr>, String> {
    let Some(obj) = p
        ._getobj(check)
        .map_err(|_| "normalizeptr() cannot resolve delayed pointer".to_string())?
    else {
        return Ok(None);
    };
    if matches!(p._obj0_value(), Ok(Some(_ptr_obj::IntCast(_)))) {
        return Ok(Some(p.clone()));
    }
    let container = obj._normalizedcontainer();
    if container == obj {
        return Ok(Some(p.clone()));
    }
    let ptr_t = Ptr::from_container_type(container._container_type())?;
    Ok(Some(_ptr::new_with_solid(
        ptr_t,
        Ok(Some(container)),
        p._solid,
    )))
}

impl FuncType {
    pub fn _container_example(&self) -> _func {
        // upstream `FuncType._container_example` (lltype.py)
        // constructs `_func(self, _callable=ex)` where `ex` is a fresh
        // closure returning `self.RESULT._defl()`. Rust stores
        // `_callable` as an `Option<Arc<str>>`; the marker `"<example>"`
        // keeps `_func.call` from tripping the "undefined function"
        // raise while the arg validation still runs.
        _func::new(
            self.clone(),
            "<example>".into(),
            None,
            Some("<example>"),
            HashMap::new(),
        )
    }

    /// RPython `FuncType._short_name` (`lltype.py`) — composes
    /// args/result short-names into `"Func(arg1, arg2, ...)->result"`.
    /// `saferecursive` guard is approximated by not recursing through
    /// `LowLevelType::Func` (returns bare `"Func(...)"`); the full
    /// TLS-backed recursion guard isn't needed until a downstream caller
    /// builds mutually-recursive FuncTypes.
    pub fn _short_name(&self) -> String {
        let args: Vec<String> = self.args.iter().map(LowLevelType::short_name).collect();
        format!("Func({})->{}", args.join(", "), self.result.short_name())
    }
}

/// Three-way answer of `lltype.py Struct._immutable_field`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImmutableField {
    /// Python `False`.
    False,
    /// Python `True` (`_hints['immutable']`).
    True,
    /// `_hints['immutable_fields'].fields[field]` (`ImmutableRanking`).
    Rank(ImmutableRanking),
}

impl ImmutableField {
    /// Python 2 truthiness of the result (`rclass.py ImmutableRanking.__nonzero__`).
    pub fn is_truthy(&self) -> bool {
        match self {
            Self::True => true,
            Self::Rank(r) => r.is_immutable,
            Self::False => false,
        }
    }

    /// `descr.py get_field_descr`: `STRUCT._immutable_field(fieldname) != False`.
    pub fn is_declared(&self) -> bool {
        !matches!(self, Self::False)
    }

    /// `lltype.py Struct._immutable_field` ranking object for this field.
    pub fn ranking(&self) -> Option<ImmutableRanking> {
        match self {
            Self::Rank(r) => Some(*r),
            _ => None,
        }
    }
}

impl Struct {
    pub fn new(name: &str, fields: Vec<(String, ConcretetypePlaceholder)>) -> Self {
        Self::_build(name, fields, GcKind::Raw, vec![], vec![], true)
    }

    pub fn gc(name: &str, fields: Vec<(String, ConcretetypePlaceholder)>) -> Self {
        Self::_build(name, fields, GcKind::Gc, vec![], vec![], true)
    }

    /// Struct whose field names are registry spellings. Synthetic positional
    /// names (`__pos_0`) are the getattr key, so the leading-`_` `NameError`
    /// in `Struct.__init__` does not apply to them.
    pub fn registry_fields(
        name: &str,
        fields: Vec<(String, ConcretetypePlaceholder)>,
        gckind: GcKind,
    ) -> Self {
        Self::_build(name, fields, gckind, vec![], vec![], false)
    }

    pub fn with_adtmeths(
        name: &str,
        fields: Vec<(String, ConcretetypePlaceholder)>,
        adtmeths: Vec<(String, ConstValue)>,
    ) -> Self {
        Self::_build(name, fields, GcKind::Raw, adtmeths, vec![], true)
    }

    /// Raw `Struct(name, *fields, hints={...})`. Upstream
    /// `rpython/rtyper/lltypesystem/lltype.py Struct.__init__`
    /// forwards the `hints` kwarg through `_install_extras`.
    pub fn with_hints(
        name: &str,
        fields: Vec<(String, ConcretetypePlaceholder)>,
        hints: Vec<(String, ConstValue)>,
    ) -> Self {
        Self::_build(name, fields, GcKind::Raw, vec![], hints, true)
    }

    /// `GcStruct(name, *fields, hints={...})`. Same as
    /// [`Struct::gc`] plus the `hints` dict upstream passes through
    /// `Struct.__init__` kwargs.
    pub fn gc_with_hints(
        name: &str,
        fields: Vec<(String, ConcretetypePlaceholder)>,
        hints: Vec<(String, ConstValue)>,
    ) -> Self {
        Self::_build(name, fields, GcKind::Gc, vec![], hints, true)
    }

    /// `GcStruct(name, *fields, adtmeths={...}, hints={...})`.
    /// `get_ll_dict` (`rordereddict.py`) installs both the `dict` hint
    /// and the `keyhash` / `keyeq` / `r_rdict_eqfn` / `r_rdict_hashfn` /
    /// `paranoia` adtmeths on the same `dicttable` struct.
    pub fn gc_with_adtmeths_and_hints(
        name: &str,
        fields: Vec<(String, ConcretetypePlaceholder)>,
        adtmeths: Vec<(String, ConstValue)>,
        hints: Vec<(String, ConstValue)>,
    ) -> Self {
        Self::_build(name, fields, GcKind::Gc, adtmeths, hints, true)
    }

    /// `GcStruct(name, *fields, rtti=True)` — upstream
    /// `RttiStruct._install_extras(rtti=True)` (`lltype.py`) mints
    /// an `_opaque` of type `RuntimeTypeInfo` with `_name` = the struct
    /// name and stores it under `_runtime_type_info`. `getRuntimeTypeInfo`
    /// / `attachRuntimeTypeInfo` later surface it wrapped in
    /// `Ptr(RuntimeTypeInfo)`. Must be called on a fresh struct-type —
    /// the opaque's `_identity` is per-call and therefore per struct.
    pub fn gc_rtti(name: &str, fields: Vec<(String, ConcretetypePlaceholder)>) -> Self {
        Self::gc_rtti_with_hints(name, fields, vec![])
    }

    /// `GcStruct(name, *fields, hints=hints, rtti=True)` — upstream
    /// funnels both options through `Struct.__init__(**kwds)` so they
    /// compose freely (`lltype.py`). Used e.g. for
    /// `OBJECT = GcStruct('object', ('typeptr', CLASSTYPE),
    /// hints={...}, rtti=True)` (`rclass.py`).
    pub fn gc_rtti_with_hints(
        name: &str,
        fields: Vec<(String, ConcretetypePlaceholder)>,
        hints: Vec<(String, ConstValue)>,
    ) -> Self {
        let mut result = Self::_build(name, fields, GcKind::Gc, vec![], hints, true);
        result.install_rtti();
        result
    }

    /// `RttiStruct._install_extras(rtti=True)` (`lltype.py`): mints the
    /// `RuntimeTypeInfo` opaque of this GcStruct and stores it in
    /// `_runtime_type_info`.
    pub fn install_rtti(&mut self) {
        let rtti_ptr = opaqueptr_with_attrs(
            RUNTIME_TYPE_INFO.clone(),
            &self._name,
            Some(LowLevelType::Struct(Box::new(self.clone()))),
        )
        .expect("opaqueptr(RuntimeTypeInfo, ...) must succeed for install_rtti()");
        let Ok(Some(_ptr_obj::Opaque(rtti_opaque))) = rtti_ptr._obj0_value() else {
            panic!("opaqueptr(RuntimeTypeInfo, ...) must yield an opaque container");
        };
        self._runtime_type_info = Some(Box::new(rtti_opaque));
    }

    /// Unified constructor mirroring RPython `Struct.__init__` /
    /// `Struct._install_extras` (`lltype.py, 208-210`). Enforces:
    /// * field names must not begin with `_` (`NameError` upstream);
    /// * repeated field names are rejected (`TypeError` upstream);
    /// * a non-raw container type can only be inlined as the first
    ///   field of a struct with matching `_gckind`;
    /// * the last field is allowed to be varsize (recorded in
    ///   `_arrayfld`).
    fn _build(
        name: &str,
        fields: Vec<(String, ConcretetypePlaceholder)>,
        gckind: GcKind,
        adtmeths: Vec<(String, ConstValue)>,
        hints: Vec<(String, ConstValue)>,
        reject_underscore_names: bool,
    ) -> Self {
        let mut seen: Vec<String> = Vec::with_capacity(fields.len());
        let first_name = fields.first().map(|(n, _)| n.clone());
        for (i, (fname, ftyp)) in fields.iter().enumerate() {
            if reject_underscore_names && fname.starts_with('_') {
                panic!(
                    "{}: field name {:?} should not start with an underscore",
                    name, fname
                );
            }
            if seen.iter().any(|existing| existing == fname) {
                panic!("{}: repeated field name", name);
            }
            seen.push(fname.clone());
            if ftyp.is_container_type() {
                let child_gc = ftyp._gckind();
                if child_gc != GcKind::Raw {
                    let is_first = i == 0;
                    let same_gc = child_gc == gckind;
                    if !is_first || !same_gc {
                        panic!(
                            "{}: cannot inline {:?} container {:?}",
                            name, child_gc, ftyp
                        );
                    }
                }
            }
        }
        let _ = first_name;
        let _arrayfld = fields.last().and_then(|(n, t)| {
            if t._is_varsize() {
                Some(n.clone())
            } else {
                None
            }
        });
        let names = fields.iter().map(|(n, _)| n.clone()).collect();
        let result = Struct {
            _name: name.into(),
            _flds: frozendict::new(fields),
            _names: names,
            _adtmeths: frozendict::new(adtmeths),
            _hints: frozendict::new(hints),
            _arrayfld,
            _gckind: gckind,
            _runtime_type_info: None,
            _id: ContainerId::default(),
        };
        let parent = LowLevelType::Struct(Box::new(result.clone()));
        for (i, (_, typ)) in result._flds.iter().enumerate() {
            typ._note_inlined_into(&parent, i == 0, i + 1 == result._flds.len())
                .unwrap_or_else(|err| panic!("{err}"));
        }
        result
    }

    /// RPython `Struct._is_varsize` (`lltype.py`) — a struct is
    /// varsize iff its last field is a varsize container recorded in
    /// `_arrayfld`.
    pub fn _is_varsize(&self) -> bool {
        self._arrayfld.is_some()
    }

    /// Upstream `self.__class__.__name__` for the `Struct`/`GcStruct` pair:
    /// `GcStruct` when gc-kinded, else `Struct`. The Rust port collapses the
    /// `Struct`/`RttiStruct`/`GcStruct` class hierarchy into one type, so the
    /// class name is recovered from `_gckind`.
    fn _class_name(&self) -> &'static str {
        match self._gckind {
            GcKind::Gc => "GcStruct",
            _ => "Struct",
        }
    }

    /// RPython `Struct._short_name` (`lltype.py`) —
    /// `"<class_name> <struct_name>"` where `class_name` is `Struct` or
    /// `GcStruct` depending on `_gckind`.
    pub fn _short_name(&self) -> String {
        format!("{} {}", self._class_name(), self._name)
    }

    /// RPython `Struct._first_struct` (`lltype.py`). Returns the
    /// leading field name and type iff it is a struct of matching
    /// `_gckind`; used by rtyper to walk gc-inlined struct chains.
    pub fn _first_struct(&self) -> Option<(String, &Struct)> {
        let first_name = self._names.first()?;
        let first_type = self._flds.get(first_name)?;
        let LowLevelType::Struct(first_struct) = first_type else {
            return None;
        };
        if self._gckind != first_struct._gckind {
            return None;
        }
        Some((first_name.clone(), first_struct.as_ref()))
    }

    /// Owned variant of [`Self::_first_struct`] that resolves a
    /// leading `ForwardReference` field by cloning out the resolved
    /// struct body. Required by `castdepth` to walk the inheritance
    /// chain produced by `InstanceRepr._setup_repr` (where the
    /// immediate parent is wrapped in `ForwardReference` to support
    /// `_become`-style late resolution).
    pub fn _first_struct_owned(&self) -> Option<(String, Struct)> {
        let first_name = self._names.first()?.clone();
        let first_type = self._flds.get(&first_name)?.clone();
        let first_struct: Struct = match first_type {
            LowLevelType::Struct(boxed) => *boxed,
            LowLevelType::ForwardReference(fwd) => match fwd.resolved()? {
                LowLevelType::Struct(boxed) => *boxed,
                _ => return None,
            },
            _ => return None,
        };
        if self._gckind != first_struct._gckind {
            return None;
        }
        Some((first_name, first_struct))
    }

    /// RPython `Struct._is_atomic` (`lltype.py`). All fields must
    /// themselves be atomic (primitive or opaque-with-no-gc-children).
    pub fn _is_atomic(&self) -> bool {
        self._flds.iter().all(|(_, typ)| typ._is_atomic())
    }

    /// RPython `Struct._names_without_voids` (`lltype.py`).
    /// Returns field names whose type is not `Void`.
    pub fn _names_without_voids(&self) -> Vec<String> {
        self._names
            .iter()
            .filter(|name| {
                self._flds
                    .get(name)
                    .is_some_and(|typ| !matches!(typ, LowLevelType::Void))
            })
            .cloned()
            .collect()
    }

    /// RPython `Struct._note_inlined_into` (`lltype.py`). Checks
    /// structural rules at the parent container's inlining call site.
    /// Varsize structs cannot be inlined; gc structs can only be
    /// inlined as the first field of another gc struct.
    pub fn _note_inlined_into(&self, parent: &LowLevelType, first: bool) -> Result<(), String> {
        if self._arrayfld.is_some() {
            return Err("cannot inline a var-sized struct inside another container".to_string());
        }
        if self._gckind == GcKind::Gc {
            let parent_is_gc_struct = matches!(
                parent,
                LowLevelType::Struct(parent_t) if parent_t._gckind == GcKind::Gc
            );
            if !first || !parent_is_gc_struct {
                return Err(
                    "a GcStruct can only be inlined as the first field of another GcStruct"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    /// RPython `Struct._immutable_field(field)` (`lltype.py`).
    /// `True` if `_hints['immutable']`, else the accessor ranking for
    /// `field`, else `False`.
    pub fn _immutable_field(&self, field: &str) -> ImmutableField {
        self._try_immutable_field(Some(field))
            .unwrap_or_else(|exception| panic!("{exception}"))
    }

    /// [`Self::_immutable_field`] with what it raises as a result.
    /// `None` is an index: no string key equals it.
    pub(crate) fn _try_immutable_field(
        &self,
        field: Option<&str>,
    ) -> Result<ImmutableField, String> {
        struct_immutable_field(&self._hints, &self._name, field)
    }

    /// RPython `Struct._container_example` (`lltype.py`).
    pub fn _container_example(&self) -> _struct {
        let n = self._arrayfld.is_some().then_some(1);
        self._allocate_container(n, Initialization::Example)
    }

    /// RPython `_struct(TYPE, n, initialization=...)` (`lltype.py`
    /// `_struct.__init__`).
    fn _allocate_container(&self, n: Option<usize>, initialization: Initialization) -> _struct {
        assert_eq!(
            n.is_some(),
            self._arrayfld.is_some(),
            "{:?}: a length goes with a variable-sized struct",
            self._name
        );
        let fields = self
            ._names
            .iter()
            .map(|name| {
                let typ = self
                    ._flds
                    .get(name)
                    .expect("Struct._names entry must exist in _flds");
                let value = match (typ, n) {
                    (LowLevelType::Array(array_t), Some(n))
                        if Some(name) == self._arrayfld.as_ref() =>
                    {
                        LowLevelValue::Array(Box::new(
                            array_t._allocate_container(n, initialization),
                        ))
                    }
                    _ => typ._allocate(initialization),
                };
                (name.clone(), value)
            })
            .collect();
        build_struct(self.clone(), fields)
    }

    pub fn getattr_field_type(&self, field_name: &str) -> Option<ConcretetypePlaceholder> {
        self._flds.get(field_name).cloned()
    }

    pub fn _lookup_adtmeth(
        &self,
        member_name: &str,
        ll_ptrtype: &LowLevelPointerType,
    ) -> Result<LowLevelAdtMember, AttributeError> {
        lookup_adtmeth_member(&self._adtmeths, member_name, ll_ptrtype)
    }

    pub fn _nofield(&self, name: &str) -> String {
        format!("struct {} has no field {:?}", self._name, name)
    }
}

/// `_ptr._lookup_adtmeth` (`lltype.py`): `self._T._adtmeths[member_name]`,
/// shared by Struct and Array (`ContainerType._adtmeths`).
fn lookup_adtmeth_member(
    adtmeths: &frozendict<ConstValue>,
    member_name: &str,
    ll_ptrtype: &LowLevelPointerType,
) -> Result<LowLevelAdtMember, AttributeError> {
    let Some(adtmember) = adtmeths.get(member_name) else {
        return Err(AttributeError);
    };
    match adtmember {
        ConstValue::HostObject(_) => Ok(LowLevelAdtMember::Method {
            ll_ptrtype: ll_ptrtype.clone(),
            func: adtmember.clone(),
        }),
        _ => Ok(LowLevelAdtMember::Value(adtmember.clone())),
    }
}

impl Array {
    pub fn new(of: ConcretetypePlaceholder) -> Self {
        Self::_build(of, GcKind::Raw, vec![], vec![])
    }

    pub fn gc(of: ConcretetypePlaceholder) -> Self {
        Self::_build(of, GcKind::Gc, vec![], vec![])
    }

    /// Raw `Array(OF, hints={...})`. Upstream
    /// `rpython.rtyper.lltypesystem.lltype.Array.__init__`
    /// + `_install_extras` forwards the `hints` kwarg to
    ///   `self._hints`. Used by
    ///   `SmallFunctionSetPBCRepr._setup_repr`, which
    ///   builds `Array(self.pointer_repr.lowleveltype,
    ///                hints={'nolength': True, 'immutable': True,
    ///                       'static_immutable': True})`.
    pub fn with_hints(of: ConcretetypePlaceholder, hints: Vec<(String, ConstValue)>) -> Self {
        Self::_build(of, GcKind::Raw, vec![], hints)
    }

    /// Raw `Array(OF, adtmeths={...})`. `ContainerType._install_extras`
    /// (`lltype.py`) stores the dict on `_adtmeths`.
    pub fn with_adtmeths(of: ConcretetypePlaceholder, adtmeths: Vec<(String, ConstValue)>) -> Self {
        Self::_build(of, GcKind::Raw, adtmeths, vec![])
    }

    /// `GcArray(OF, hints={...})`. Same as [`Array::gc`] plus a
    /// `hints` dict mirrored from upstream `_install_extras`.
    pub fn gc_with_hints(of: ConcretetypePlaceholder, hints: Vec<(String, ConstValue)>) -> Self {
        Self::_build(of, GcKind::Gc, vec![], hints)
    }

    /// `GcArray(OF, adtmeths={...})`. `get_ll_dict` (`rordereddict.py`)
    /// stamps `entrymeths` on `GcArray(DICTENTRY, adtmeths=entrymeths)`.
    pub fn gc_with_adtmeths(
        of: ConcretetypePlaceholder,
        adtmeths: Vec<(String, ConstValue)>,
    ) -> Self {
        Self::_build(of, GcKind::Gc, adtmeths, vec![])
    }

    /// `Array(*fields)` / `GcArray(*fields)`: the items are structs of these
    /// fields.
    pub fn with_fields(gckind: GcKind, fields: Vec<(String, LowLevelType)>) -> Self {
        let OF = LowLevelType::Struct(Box::new(Struct::new("<arrayitem>", fields)));
        Array {
            _anonym_struct: true,
            ..Self::_build(OF, gckind, vec![], vec![])
        }
    }

    /// Unified constructor mirroring `Array.__init__` / `_install_extras`
    /// (`lltype.py`). Rejects any non-raw container as the item
    /// type (`lltype.py`) — a gc array-of-gc-containers would
    /// double-manage lifetimes.
    fn _build(
        of: ConcretetypePlaceholder,
        gckind: GcKind,
        adtmeths: Vec<(String, ConstValue)>,
        hints: Vec<(String, ConstValue)>,
    ) -> Self {
        if of.is_container_type() && of._gckind() != GcKind::Raw {
            panic!(
                "cannot have a {:?} container as array item type",
                of._gckind()
            );
        }
        let result = Array {
            OF: of,
            _adtmeths: frozendict::new(adtmeths),
            _hints: frozendict::new(hints),
            _gckind: gckind,
            _anonym_struct: false,
            _id: ContainerId::default(),
        };
        let parent = LowLevelType::Array(Box::new(result.clone()));
        result
            .OF
            ._note_inlined_into(&parent, false, false)
            .unwrap_or_else(|err| panic!("{err}"));
        result
    }

    pub fn _lookup_adtmeth(
        &self,
        member_name: &str,
        ll_ptrtype: &LowLevelPointerType,
    ) -> Result<LowLevelAdtMember, AttributeError> {
        lookup_adtmeth_member(&self._adtmeths, member_name, ll_ptrtype)
    }

    /// RPython `Array._container_example` (`lltype.py`).
    pub fn _container_example(&self) -> _array {
        self._allocate_container(1, Initialization::Example)
    }

    /// RPython `_array(TYPE, n, initialization=...)` (`lltype.py`
    /// `_array.__init__`).
    fn _allocate_container(&self, n: usize, initialization: Initialization) -> _array {
        let items = (0..n).map(|_| self.OF._allocate(initialization)).collect();
        build_array(ArrayContainer::Array(self.clone()), items)
    }

    /// RPython `Array._is_atomic` (`lltype.py`) — an array is
    /// atomic iff its item type is atomic.
    pub fn _is_atomic(&self) -> bool {
        self.OF._is_atomic()
    }

    /// RPython `Array._short_name` (`lltype.py`). Includes
    /// `_gckind`-derived class prefix and the item short name.
    pub fn _short_name(&self) -> String {
        let kind = match self._gckind {
            GcKind::Gc => "GcArray",
            _ => "Array",
        };
        format!("{} {}", kind, self.OF.short_name())
    }

    /// RPython `Array._note_inlined_into` (`lltype.py`). Arrays
    /// only inline as the *last* field of a `Struct`; gc arrays cannot
    /// inline at all; no-length arrays cannot inline inside a GcStruct.
    pub fn _note_inlined_into(&self, parent: &LowLevelType, last: bool) -> Result<(), String> {
        let parent_is_struct = matches!(parent, LowLevelType::Struct(_));
        if !last || !parent_is_struct {
            return Err(
                "cannot inline an array in another container unless as the last field of a structure"
                    .to_string(),
            );
        }
        if self._gckind == GcKind::Gc {
            return Err("cannot inline a GC array inside a structure".to_string());
        }
        let parent_is_gc_struct = matches!(
            parent,
            LowLevelType::Struct(parent_t) if parent_t._gckind == GcKind::Gc
        );
        // `Array._note_inlined_into`: the hint is read only for a GC struct.
        if parent_is_gc_struct && try_hint(&self._hints, "nolength")? {
            return Err("cannot inline a no-length array inside a GcStruct".to_string());
        }
        Ok(())
    }

    /// RPython `Array._immutable_field` (`lltype.py`). Returns
    /// the `immutable` hint flag.
    pub fn _immutable_field(&self) -> bool {
        has_hint(&self._hints, "immutable")
    }

    /// [`Self::_immutable_field`] with what it raises as a result.
    pub(crate) fn _try_immutable_field(&self) -> Result<bool, String> {
        try_hint(&self._hints, "immutable")
    }
}

impl FixedSizeArray {
    /// RPython `Struct._immutable_field(field)` (`lltype.py`), inherited.
    pub fn _immutable_field(&self, field: &str) -> ImmutableField {
        self._try_immutable_field(Some(field))
            .unwrap_or_else(|exception| panic!("{exception}"))
    }

    /// [`Self::_immutable_field`] with what it raises as a result.
    /// `None` is an index: no string key equals it.
    pub(crate) fn _try_immutable_field(
        &self,
        field: Option<&str>,
    ) -> Result<ImmutableField, String> {
        struct_immutable_field(&self._hints, "array_of_length", field)
    }

    pub fn new(of: ConcretetypePlaceholder, length: usize) -> Self {
        Self::_build(of, length, GcKind::Raw, vec![])
    }

    /// Unified constructor mirroring `FixedSizeArray.__init__`
    /// (`lltype.py`) — same item-type restrictions as `Array`
    /// apply (`lltype.py`).
    fn _build(
        of: ConcretetypePlaceholder,
        length: usize,
        gckind: GcKind,
        hints: Vec<(String, ConstValue)>,
    ) -> Self {
        if of.is_container_type() && of._gckind() != GcKind::Raw {
            panic!(
                "cannot have a {:?} container as array item type",
                of._gckind()
            );
        }
        let result = FixedSizeArray {
            OF: of,
            length,
            _hints: frozendict::new(hints),
            _gckind: gckind,
            _id: ContainerId::default(),
        };
        let parent = LowLevelType::FixedSizeArray(Box::new(result.clone()));
        result
            .OF
            ._note_inlined_into(&parent, false, false)
            .unwrap_or_else(|err| panic!("{err}"));
        result
    }

    pub fn _container_example(&self) -> _array {
        self._allocate_container(Initialization::Example)
    }

    /// RPython `_fixedsizearray(TYPE, initialization=...)` (`lltype.py`
    /// `_fixedsizearray.__init__`).
    fn _allocate_container(&self, initialization: Initialization) -> _array {
        let items = (0..self.length)
            .map(|_| self.OF._allocate(initialization))
            .collect();
        build_array(ArrayContainer::FixedSizeArray(self.clone()), items)
    }

    /// RPython `FixedSizeArray._short_name` (`lltype.py`).
    pub fn _short_name(&self) -> String {
        format!("FixedSizeArray {} {}", self.length, self.OF.short_name())
    }

    /// RPython `FixedSizeArray._is_atomic` — inherited from Struct;
    /// because every `item%d` field shares `OF`, the test reduces to
    /// `OF._is_atomic()`.
    pub fn _is_atomic(&self) -> bool {
        self.OF._is_atomic()
    }

    /// Field type of `itemN` (`FixedSizeArray.__init__`: `('item%d' % i, OF)`).
    pub fn item_field_type(&self, name: &str) -> Option<ConcretetypePlaceholder> {
        self.item_index(name).map(|_| self.OF.clone())
    }

    /// `N` of the field `itemN`.
    pub(crate) fn item_index(&self, name: &str) -> Option<usize> {
        fixed_size_array_item_index(name).filter(|index| *index < self.length)
    }
}

/// Index of `('item%d' % i, OF)` (`FixedSizeArray.__init__`).
/// `item0` is index 0. A longer numeral with a leading zero is not
/// that spelling.
fn fixed_size_array_item_index(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("item")?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if rest.len() > 1 && rest.as_bytes()[0] == b'0' {
        return None;
    }
    rest.parse().ok()
}

impl OpaqueType {
    /// `llmemory._WeakRefType()`.
    fn weakref() -> Self {
        OpaqueType {
            _is_weakref: true,
            ..OpaqueType::gc("WeakRef")
        }
    }

    pub fn new(tag: &str) -> Self {
        OpaqueType {
            tag: tag.into(),
            _gckind: GcKind::Raw,
            _is_weakref: false,
        }
    }

    pub fn gc(tag: &str) -> Self {
        OpaqueType {
            tag: tag.into(),
            _gckind: GcKind::Gc,
            _is_weakref: false,
        }
    }

    pub fn _container_example(&self) -> _opaque {
        _opaque::from_parts(
            self.clone(),
            Some("?".to_string()),
            None,
            None,
            None,
            None,
            None,
            false,
        )
    }

    /// RPython `OpaqueType._note_inlined_into` (`lltype.py`).
    /// Raw opaque values may be inlined; gc opaque values may not.
    pub fn _note_inlined_into(&self, parent: &LowLevelType) -> Result<(), String> {
        if self._gckind == GcKind::Gc {
            return Err(format!(
                "{:?} cannot be inlined in {:?}",
                self._short_name(),
                parent.short_name()
            ));
        }
        Ok(())
    }

    pub fn _short_name(&self) -> String {
        match self._gckind {
            GcKind::Gc => format!("{} (gcopaque)", self.tag),
            _ => format!("{} (opaque)", self.tag),
        }
    }
}

/// RPython `RuntimeTypeInfo = OpaqueType("RuntimeTypeInfo")` (lltype.py).
///
/// Module-level singleton opaque type token used as the target of
/// `Ptr(RuntimeTypeInfo)` for GC-tracked instances. R3 helpers
/// (`attachRuntimeTypeInfo`, `getRuntimeTypeInfo`, `ClassRepr::fill_vtable_root`'s
/// `rtti` slot) consume this as the well-known opaque type.
pub static RUNTIME_TYPE_INFO: LazyLock<LowLevelType> =
    LazyLock::new(|| LowLevelType::Opaque(Box::new(OpaqueType::new("RuntimeTypeInfo"))));

/// `_WeakRefType(_gckind='gc')` (llmemory.py).
pub static WEAKREF: LazyLock<LowLevelType> =
    LazyLock::new(|| LowLevelType::Opaque(Box::new(OpaqueType::weakref())));

/// `WeakRefPtr = Ptr(WeakRef)` (llmemory.py).
pub static WEAKREF_PTR: LazyLock<LowLevelType> = LazyLock::new(|| {
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Opaque(OpaqueType::weakref()),
    }))
});

/// `_NONGCREF = lltype.Ptr(lltype.OpaqueType('NONGCREF'))` (llmemory.py).
/// The raw opaque pointer type `cast_int_to_adr` casts a tagged integer
/// through.
pub static NONGCREF: LazyLock<Ptr> = LazyLock::new(|| Ptr {
    TO: PtrTarget::Opaque(OpaqueType::new("NONGCREF")),
});

/// `GCREF = lltype.Ptr(lltype.GcOpaqueType('GCREF'))` (llmemory.py) — the
/// element type of the `GCARRAY_OF_PTR` placeholder array (`array_type_match`).
pub static GCREF: LazyLock<LowLevelType> = LazyLock::new(|| {
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Opaque(OpaqueType::gc("GCREF")),
    }))
});

fn new_opaque_container(TYPE: OpaqueType, name: &str, about: Option<LowLevelType>) -> _opaque {
    _opaque::from_parts(
        TYPE,
        Some(name.to_string()),
        about,
        None,
        None,
        None,
        None,
        false,
    )
}

/// `opaqueptr(PTRTYPE.TO, 'hidden', container=container, ORIGTYPE=...,
/// solid=...)` — a `'hidden'` opaque produced by `cast_opaque_ptr` that
/// stows the original container so the inverse cast can recover it
/// (`lltype.py`).
fn opaqueptr_hidden(
    TYPE: OpaqueType,
    container: _ptr_obj,
    origtype: Option<LowLevelType>,
    solid: bool,
) -> Result<_ptr, String> {
    let obj = _opaque::from_parts(
        TYPE.clone(),
        Some("hidden".to_string()),
        None,
        None,
        None,
        Some(Box::new(container)),
        origtype,
        solid,
    );
    let ptr_t = Ptr::from_container_type(LowLevelType::Opaque(Box::new(TYPE)))?;
    // `opaqueptr` always returns `_ptr(Ptr(TYPE), o, solid=True)`
    // (lltype.py) — the pointer to a hidden opaque is itself always
    // solid, independent of the `solid` attr recorded on the `_opaque`
    // (which carries the original cast pointer's solidity).
    Ok(_ptr::new_with_solid(
        ptr_t,
        Ok(Some(_ptr_obj::Opaque(obj))),
        true,
    ))
}

fn expect_rtti_struct(T: &LowLevelType) -> Result<&Struct, String> {
    match T {
        LowLevelType::Struct(struct_t) if struct_t._gckind == GcKind::Gc => Ok(struct_t.as_ref()),
        _ => Err(format!("expected a RttiStruct: {}", T.short_name())),
    }
}

fn expect_rtti_struct_mut(T: &mut LowLevelType) -> Result<&mut Struct, String> {
    let short_name = T.short_name();
    match T {
        LowLevelType::Struct(struct_t) if struct_t._gckind == GcKind::Gc => Ok(struct_t.as_mut()),
        _ => Err(format!("expected a RttiStruct: {}", short_name)),
    }
}

fn attach_runtime_type_info_missing_error(struct_t: &Struct) -> String {
    format!(
        "attachRuntimeTypeInfo: {} must have been built with the rtti=True argument",
        struct_t._short_name()
    )
}

fn castdepth(outside: &Struct, inside: &Struct) -> i32 {
    if outside == inside {
        return 0;
    }
    let mut dwn = 0;
    // Walk an owned chain so we can resolve `ForwardReference` parents
    // produced by `_setup_repr` for the inheritance hierarchy.
    let mut current_owned = outside.clone();
    loop {
        let Some((_, first_type)) = current_owned._first_struct_owned() else {
            break;
        };
        dwn += 1;
        if &first_type == inside {
            return dwn;
        }
        current_owned = first_type;
    }
    -1
}

/// RPython `castable(PTRTYPE, CURTYPE)` (`lltype.py`). Returns
/// the signed depth distance between two `Ptr` types: positive when
/// `PTRTYPE` is reached by walking inward (through `_first_struct`),
/// negative when reached outward (parent), zero when identical. Errors
/// when the types are not castable (gc-status mismatch / non-Struct
/// targets / no chain).
pub fn castable(ptrtype: &Ptr, curtype: &Ptr) -> Result<i32, String> {
    castable_ptr_types(ptrtype, curtype)
}

fn castable_ptr_types(ptrtype: &Ptr, curtype: &Ptr) -> Result<i32, String> {
    if curtype._gckind() != ptrtype._gckind() {
        return Err(format!(
            "cast_pointer() cannot change the gc status: {:?} to {:?}",
            curtype, ptrtype
        ));
    }
    if curtype == ptrtype {
        return Ok(0);
    }
    let cur_to = LowLevelType::from(curtype.TO.clone()).become_container();
    let ptr_to = LowLevelType::from(ptrtype.TO.clone()).become_container();
    let (LowLevelType::Struct(curstruc), LowLevelType::Struct(ptrstruc)) = (cur_to, ptr_to) else {
        return Err(format!(
            "invalid cast between {:?} and {:?}",
            curtype, ptrtype
        ));
    };
    let d = castdepth(&curstruc, &ptrstruc);
    if d >= 0 {
        return Ok(d);
    }
    let u = castdepth(&ptrstruc, &curstruc);
    if u == -1 {
        return Err(format!(
            "invalid cast between {:?} and {:?}",
            curtype, ptrtype
        ));
    }
    Ok(-u)
}

fn validate_rtti_helper_ptr(
    funcptr: &_ptr,
    gcstruct: &Struct,
    result_type: &LowLevelType,
    error_label: &str,
) -> Result<(), String> {
    let T = typeOf(funcptr);
    let PtrTarget::Func(func_t) = &T.TO else {
        return Err(format!(
            "expected a {} function implementation, got: {:?}",
            error_label, funcptr
        ));
    };
    let expected_self_ptr =
        Ptr::from_container_type(LowLevelType::Struct(Box::new(gcstruct.clone())))
            .expect("Ptr(GcStruct) must be constructible for RTTI helper validation");
    let arg_ok = func_t.args.len() == 1
        && matches!(
            func_t.args.first(),
            Some(LowLevelType::Ptr(arg_ptr))
                if matches!(castable_ptr_types(arg_ptr, &expected_self_ptr), Ok(depth) if depth >= 0)
        );
    if !(arg_ok && func_t.result == *result_type) {
        return Err(format!(
            "expected a {} function implementation, got: {:?}",
            error_label, funcptr
        ));
    }
    Ok(())
}

impl Default for ForwardReference {
    fn default() -> Self {
        Self::new()
    }
}

impl ForwardReference {
    pub fn new() -> Self {
        ForwardReference {
            _gckind: GcKind::Raw,
            target: Arc::new(Mutex::new(None)),
        }
    }

    pub fn gc() -> Self {
        ForwardReference {
            _gckind: GcKind::Gc,
            target: Arc::new(Mutex::new(None)),
        }
    }

    pub fn prebuilt() -> Self {
        ForwardReference {
            _gckind: GcKind::Prebuilt,
            target: Arc::new(Mutex::new(None)),
        }
    }

    /// The forward reference takes over the content of the real type and
    /// stays an object of its own, so the target gets a new id.
    pub fn r#become(&self, mut realcontainertype: LowLevelType) -> Result<(), String> {
        if !realcontainertype.is_container_type() {
            return Err(format!(
                "ForwardReference can only be to a container, not {realcontainertype:?}"
            ));
        }
        if realcontainertype._gckind() != self._gckind {
            return Err(
                "become() gives conflicting gckind, use the correct XxForwardReference".to_string(),
            );
        }
        // A resolved forward reference is its real container. An unresolved one
        // has no content to take over, which leaves this one unresolved too.
        if let LowLevelType::ForwardReference(other) = &realcontainertype {
            let Some(real) = other.resolved() else {
                return Ok(());
            };
            realcontainertype = real;
        }
        match &mut realcontainertype {
            LowLevelType::Func(t) => t._id = ContainerId::default(),
            LowLevelType::Struct(t) => t._id = ContainerId::default(),
            LowLevelType::Array(t) => t._id = ContainerId::default(),
            LowLevelType::FixedSizeArray(t) => t._id = ContainerId::default(),
            _ => {}
        }
        *self.target.lock() = Some(realcontainertype);
        Ok(())
    }

    pub fn resolved(&self) -> Option<LowLevelType> {
        self.target.lock().clone()
    }

    /// Pointer identity of the shared `become()` target cell. Stable and
    /// unique per forward reference (clones share the `Arc`), and read
    /// without locking the `Mutex` — usable as a deterministic key
    /// component even while another thread holds the lock.
    pub fn target_id(&self) -> usize {
        Arc::as_ptr(&self.target) as *const () as usize
    }
}

impl PartialEq for ForwardReference {
    fn eq(&self, other: &Self) -> bool {
        // Clones of one forward reference are the same upstream object.
        if Arc::ptr_eq(&self.target, &other.target) {
            return true;
        }
        match (self.resolved(), other.resolved()) {
            (Some(left), Some(right)) => left == right,
            (Some(_), None) | (None, Some(_)) => false,
            (None, None) => self._gckind == other._gckind,
        }
    }
}

impl Eq for ForwardReference {}

thread_local! {
    /// `TLS.nested_hash_level` (`lltype.py`).
    static NESTED_HASH_LEVEL: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// The `nested_hash_level` from which `LowLevelType.__hash__` returns 0.
const MAX_NESTED_HASH_LEVEL: u32 = 3;

impl Hash for ForwardReference {
    /// `become()` turns a forward reference into the real container, so a
    /// resolved one hashes as that container. `ForwardReference.__hash__`
    /// raises for an unresolved one at every nesting level.
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.resolved()
            .expect("ForwardReference object is not hashable")
            .hash(state);
    }
}

/// Hash of `array` that is the same in every process. It reads the fields
/// `LowLevelType.__hash__` reads, to the same nesting depth, except the ones
/// that are identities of this process: an ADT method or a hint object counts
/// by its name, and a `_runtime_type_info` by its presence.
pub(crate) fn hash_array_across_processes<H: Hasher>(array: &Array, state: &mut H) {
    hash_array_fields_across_processes(array, 0, state);
}

fn hash_array_fields_across_processes<H: Hasher>(array: &Array, level: u32, state: &mut H) {
    hash_lltype_across_processes(&array.OF, level, state);
    hash_extras_across_processes(&array._adtmeths, state);
    hash_extras_across_processes(&array._hints, state);
    array._gckind.hash(state);
    array._anonym_struct.hash(state);
}

fn hash_extras_across_processes<H: Hasher>(extras: &frozendict<ConstValue>, state: &mut H) {
    let mut items: Vec<(&String, &ConstValue)> = extras.iter().collect();
    items.sort_by_key(|(key, _)| *key);
    items.len().hash(state);
    for (key, value) in items {
        key.hash(state);
        std::mem::discriminant(value).hash(state);
        if matches!(
            value,
            ConstValue::Int(_)
                | ConstValue::UInt(_)
                | ConstValue::Bool(_)
                | ConstValue::ByteStr(_)
                | ConstValue::UniStr(_)
        ) {
            value.hash(state);
        }
    }
}

fn hash_lltype_across_processes<H: Hasher>(t: &LowLevelType, level: u32, state: &mut H) {
    if let LowLevelType::ForwardReference(fwd) = t {
        let resolved = fwd
            .resolved()
            .expect("ForwardReference object is not hashable");
        hash_lltype_across_processes(&resolved, level, state);
        return;
    }
    if level >= MAX_NESTED_HASH_LEVEL {
        0_u8.hash(state);
        return;
    }
    std::mem::discriminant(t).hash(state);
    match t {
        LowLevelType::Func(f) => {
            f.args.len().hash(state);
            for arg in &f.args {
                hash_lltype_across_processes(arg, level + 1, state);
            }
            hash_lltype_across_processes(&f.result, level + 1, state);
        }
        LowLevelType::Struct(s) => {
            s._name.hash(state);
            s._names.hash(state);
            for name in &s._names {
                if let Some(field_type) = s._flds.get(name) {
                    hash_lltype_across_processes(field_type, level + 1, state);
                }
            }
            hash_extras_across_processes(&s._adtmeths, state);
            hash_extras_across_processes(&s._hints, state);
            s._arrayfld.hash(state);
            s._gckind.hash(state);
            s._runtime_type_info.is_some().hash(state);
        }
        LowLevelType::Array(a) => {
            hash_array_fields_across_processes(a, level + 1, state);
        }
        LowLevelType::FixedSizeArray(a) => {
            hash_lltype_across_processes(&a.OF, level + 1, state);
            a.length.hash(state);
            hash_extras_across_processes(&a._hints, state);
            a._gckind.hash(state);
        }
        LowLevelType::Opaque(o) => {
            o.hash(state);
        }
        LowLevelType::Ptr(p) => {
            hash_lltype_across_processes(&LowLevelType::from(p.TO.clone()), level + 1, state);
        }
        LowLevelType::InteriorPtr(p) => {
            hash_lltype_across_processes(&p.PARENTTYPE, level + 1, state);
            hash_lltype_across_processes(&p.TO, level + 1, state);
            p.offsets.hash(state);
        }
        LowLevelType::Number(n) => {
            n._name.hash(state);
            n._type.sign.hash(state);
            n._type.bits.hash(state);
        }
        LowLevelType::ForwardReference(_) => unreachable!("hashed as the resolved container"),
        LowLevelType::Void
        | LowLevelType::Signed
        | LowLevelType::Unsigned
        | LowLevelType::SignedLongLong
        | LowLevelType::SignedLongLongLong
        | LowLevelType::UnsignedLongLong
        | LowLevelType::UnsignedLongLongLong
        | LowLevelType::Bool
        | LowLevelType::Float
        | LowLevelType::SingleFloat
        | LowLevelType::LongFloat
        | LowLevelType::Char
        | LowLevelType::UniChar
        | LowLevelType::Address => {}
    }
}

impl LowLevelType {
    pub fn is_container_type(&self) -> bool {
        matches!(
            self,
            LowLevelType::Func(_)
                | LowLevelType::Struct(_)
                | LowLevelType::Array(_)
                | LowLevelType::FixedSizeArray(_)
                | LowLevelType::Opaque(_)
                | LowLevelType::ForwardReference(_)
        )
    }

    /// Real container after `ForwardReference.become` (`lltype.py`).
    /// The enum variant stays `ForwardReference`; `isinstance(TO, Struct)`
    /// after become is this projection. An unresolved forward reference
    /// stays itself.
    pub fn become_container(&self) -> LowLevelType {
        match self {
            LowLevelType::ForwardReference(fwd) => fwd.resolved().unwrap_or_else(|| self.clone()),
            other => other.clone(),
        }
    }

    /// RPython `LowLevelType._is_varsize` (`lltype.py`). Default
    /// is `False`; only `Array` and `Struct` with a trailing varsize
    /// field report `True`.
    pub fn _is_varsize(&self) -> bool {
        match self {
            LowLevelType::Array(_) => true,
            LowLevelType::Struct(t) => t._is_varsize(),
            LowLevelType::ForwardReference(t) => t.resolved().is_some_and(|t| t._is_varsize()),
            _ => false,
        }
    }

    /// RPython `LowLevelType._is_atomic` (`lltype.py`). Default
    /// is `False`; primitives report `True` and `Struct` is atomic iff
    /// all fields are atomic.
    pub fn _is_atomic(&self) -> bool {
        match self {
            LowLevelType::Void
            | LowLevelType::Bool
            | LowLevelType::Signed
            | LowLevelType::Unsigned
            | LowLevelType::SignedLongLong
            | LowLevelType::SignedLongLongLong
            | LowLevelType::UnsignedLongLong
            | LowLevelType::UnsignedLongLongLong
            | LowLevelType::Float
            | LowLevelType::SingleFloat
            | LowLevelType::LongFloat
            | LowLevelType::Char
            | LowLevelType::UniChar
            | LowLevelType::Address
            | LowLevelType::Number(_) => true,
            LowLevelType::Struct(t) => t._is_atomic(),
            _ => false,
        }
    }

    /// RPython `LowLevelType._note_inlined_into` / container overrides
    /// (`lltype.py, 305-312, 441-448, 592-596`).
    pub fn _note_inlined_into(
        &self,
        parent: &LowLevelType,
        first: bool,
        last: bool,
    ) -> Result<(), String> {
        match self {
            LowLevelType::Void
            | LowLevelType::Signed
            | LowLevelType::Unsigned
            | LowLevelType::SignedLongLong
            | LowLevelType::SignedLongLongLong
            | LowLevelType::UnsignedLongLong
            | LowLevelType::UnsignedLongLongLong
            | LowLevelType::Bool
            | LowLevelType::Float
            | LowLevelType::SingleFloat
            | LowLevelType::LongFloat
            | LowLevelType::Char
            | LowLevelType::UniChar
            | LowLevelType::Address
            | LowLevelType::Number(_)
            | LowLevelType::Ptr(_)
            | LowLevelType::InteriorPtr(_) => Ok(()),
            LowLevelType::Struct(t) => t._note_inlined_into(parent, first),
            LowLevelType::FixedSizeArray(t) => {
                if t._gckind == GcKind::Gc {
                    let parent_is_gc_struct = matches!(
                        parent,
                        LowLevelType::Struct(parent_t) if parent_t._gckind == GcKind::Gc
                    );
                    if !first || !parent_is_gc_struct {
                        return Err(
                            "a GcStruct can only be inlined as the first field of another GcStruct"
                                .to_string(),
                        );
                    }
                }
                Ok(())
            }
            LowLevelType::Array(t) => t._note_inlined_into(parent, last),
            LowLevelType::Opaque(t) => t._note_inlined_into(parent),
            LowLevelType::Func(_) => Err(format!(
                "FuncType cannot be inlined in {:?}",
                parent.short_name()
            )),
            LowLevelType::ForwardReference(t) => match t.resolved() {
                Some(real) => real._note_inlined_into(parent, first, last),
                None => Err(format!(
                    "ForwardReference cannot be inlined in {:?}",
                    parent.short_name()
                )),
            },
        }
    }
}

impl Ptr {
    pub fn _defl(&self) -> _ptr {
        _ptr::new(self.clone(), Ok(None))
    }

    /// RPython `Ptr.__new__(cls, TO)` validation + construction
    /// (`lltype.py`). Takes a container-kind `LowLevelType`
    /// variant and packs it into the matching `PtrTarget` arm. The
    /// upstream `WeakValueDictionary` cache is omitted — Rust
    /// `PartialEq` derives structural equality that covers the identity
    /// role of the cache.
    pub fn from_container_type(T: LowLevelType) -> Result<Self, String> {
        let TO = match T {
            LowLevelType::Func(t) => PtrTarget::Func(*t),
            LowLevelType::Struct(t) => PtrTarget::Struct(*t),
            LowLevelType::Array(t) => PtrTarget::Array(*t),
            LowLevelType::FixedSizeArray(t) => PtrTarget::FixedSizeArray(*t),
            LowLevelType::Opaque(t) => PtrTarget::Opaque(*t),
            LowLevelType::ForwardReference(t) => PtrTarget::ForwardReference(*t),
            other => {
                return Err(format!(
                    "can only point to a Container type, not to {other:?}"
                ));
            }
        };
        Ok(Ptr { TO })
    }

    /// Short-name of the pointer's target container type. Called by
    /// `LowLevelType::short_name` for `"Ptr %s"` formatting (upstream
    /// `lltype.py`).
    pub fn _to_short_name(&self) -> String {
        match &self.TO {
            PtrTarget::Func(t) => t._short_name(),
            PtrTarget::Struct(t) => t._short_name(),
            PtrTarget::Array(t) => t._short_name(),
            PtrTarget::FixedSizeArray(t) => t._short_name(),
            PtrTarget::Opaque(t) => t.tag.clone(),
            PtrTarget::ForwardReference(t) => t
                .resolved()
                .map_or_else(|| "ForwardReference".to_string(), |real| real.short_name()),
        }
    }

    pub fn _example(&self) -> _ptr {
        _ptr::new_with_solid(
            self.clone(),
            Ok(Some(match &self.TO {
                PtrTarget::Func(func_t) => _ptr_obj::Func(func_t._container_example()),
                PtrTarget::Struct(struct_t) => _ptr_obj::Struct(struct_t._container_example()),
                PtrTarget::Array(array_t) => _ptr_obj::Array(array_t._container_example()),
                PtrTarget::FixedSizeArray(array_t) => _ptr_obj::Array(array_t._container_example()),
                PtrTarget::Opaque(opaque_t) => _ptr_obj::Opaque(opaque_t._container_example()),
                PtrTarget::ForwardReference(forward_ref) => {
                    match forward_ref
                        .resolved()
                        .expect("ForwardReference must be resolved before _example()")
                    {
                        LowLevelType::Func(func_t) => _ptr_obj::Func(func_t._container_example()),
                        LowLevelType::Struct(struct_t) => {
                            _ptr_obj::Struct(struct_t._container_example())
                        }
                        LowLevelType::Array(array_t) => {
                            _ptr_obj::Array(array_t._container_example())
                        }
                        LowLevelType::FixedSizeArray(array_t) => {
                            _ptr_obj::Array(array_t._container_example())
                        }
                        LowLevelType::Opaque(opaque_t) => {
                            _ptr_obj::Opaque(opaque_t._container_example())
                        }
                        LowLevelType::ForwardReference(_) => {
                            panic!("ForwardReference target must resolve to a concrete container")
                        }
                        LowLevelType::Ptr(_)
                        | LowLevelType::InteriorPtr(_)
                        | LowLevelType::Void
                        | LowLevelType::Signed
                        | LowLevelType::Unsigned
                        | LowLevelType::SignedLongLong
                        | LowLevelType::SignedLongLongLong
                        | LowLevelType::UnsignedLongLong
                        | LowLevelType::UnsignedLongLongLong
                        | LowLevelType::Bool
                        | LowLevelType::Float
                        | LowLevelType::SingleFloat
                        | LowLevelType::LongFloat
                        | LowLevelType::Char
                        | LowLevelType::UniChar
                        | LowLevelType::Address
                        | LowLevelType::Number(_) => {
                            panic!("ForwardReference target must resolve to a container type")
                        }
                    }
                }
            })),
            true,
        )
    }

    pub fn _nofield(&self, name: &str) -> String {
        match &self.TO {
            PtrTarget::Struct(struct_t) => struct_t._nofield(name),
            PtrTarget::Func(_)
            | PtrTarget::Array(_)
            | PtrTarget::FixedSizeArray(_)
            | PtrTarget::Opaque(_)
            | PtrTarget::ForwardReference(_) => {
                format!("{:?} instance has no field {:?}", self, name)
            }
        }
    }

    /// Pointer to the inlined `_first_struct` parent. Intern of a
    /// harvested owner subclasses that first field (`intern_class_by_qualname`
    /// header chain); `cast_pointer` to this type is the rclass
    /// `force_cast` step for an inherited field.
    pub fn first_struct_ptr(&self) -> Option<Ptr> {
        let st = match &self.TO {
            PtrTarget::Struct(s) => s.clone(),
            PtrTarget::ForwardReference(fwd) => match fwd.resolved()? {
                LowLevelType::Struct(s) => *s,
                _ => return None,
            },
            _ => return None,
        };
        let (_, first) = st._first_struct_owned()?;
        Some(Ptr {
            TO: PtrTarget::Struct(first),
        })
    }

    pub fn _gckind(&self) -> GcKind {
        self.TO._gckind()
    }

    pub fn _needsgc(&self) -> bool {
        !matches!(self.TO._gckind(), GcKind::Raw | GcKind::Prebuilt)
    }

    /// RPython `Ptr._interior_ptr_type_with_index(TO)` (`lltype.py`).
    /// Builds the GcStruct that represents an interior-pointer-with-index
    /// into a gc array. Invariants:
    /// * `self.TO._gckind` must be `gc` (upstream asserts this);
    /// * the resulting struct is a GcStruct, not a raw Struct;
    /// * the `interior_ptr_type` hint flags the struct as synthetic;
    /// * when `TO` is a Struct, its `_adtmeths` are copied.
    pub fn _interior_ptr_type_with_index(&self, to: &LowLevelType) -> Struct {
        assert_eq!(
            self.TO._gckind(),
            GcKind::Gc,
            "interior_ptr_type_with_index requires gc parent, got {:?}",
            self.TO._gckind()
        );
        let adtmeths = match to {
            LowLevelType::Struct(struct_t) => struct_t._adtmeths.to_vec(),
            _ => vec![],
        };
        let hints = vec![("interior_ptr_type".into(), ConstValue::Bool(true))];
        Struct::_build(
            "Interior",
            vec![
                ("ptr".into(), LowLevelType::Ptr(Box::new(self.clone()))),
                ("index".into(), LowLevelType::Signed),
            ],
            GcKind::Gc,
            adtmeths,
            hints,
            true,
        )
    }
}

/// RPython `nullptr(T)` (`lltype.py`):
///
/// ```python
/// def nullptr(T):
///     return Ptr(T)._defl()
/// ```
///
/// Returns a null pointer value whose `Ptr` type wraps the given container
/// `T`. Upstream uses `_ptr(self, None)` directly in `Ptr._defl`; the Rust
/// port follows the same two-step `Ptr::from_container_type(T)?._defl()`.
pub fn nullptr(T: LowLevelType) -> Result<_ptr, String> {
    Ok(Ptr::from_container_type(T)?._defl())
}

/// RPython `cast_ptr_to_int(ptr)` (`lltype.py`): delegate to
/// `_ptr._cast_to_int`. Null pointers become 0, tagged integer pointers keep
/// their payload, and ordinary pointers use the normalized container's
/// `_getid`.
pub fn cast_ptr_to_int(ptr: &_ptr) -> Result<i64, String> {
    ptr._cast_to_int(true)
}

/// RPython `cast_int_to_ptr(PTRTYPE, oddint)` (`lltype.py`):
///
/// ```python
/// def cast_int_to_ptr(PTRTYPE, oddint):
///     if oddint == 0:
///         return nullptr(PTRTYPE.TO)
///     if not (oddint & 1):
///         raise ValueError("only odd integers can be cast back to ptr")
///     return _ptr(PTRTYPE, oddint, solid=True)
/// ```
///
/// Builds a tagged-integer pointer whose `_obj0` is the bare odd integer
/// ([`_ptr_obj::IntCast`]). `cast_int_to_adr` casts a raw integer through
/// `_NONGCREF` with this.
pub fn cast_int_to_ptr(PTRTYPE: &Ptr, oddint: i64) -> Result<_ptr, String> {
    if oddint == 0 {
        return nullptr(PTRTYPE.TO.clone().into());
    }
    if oddint & 1 == 0 {
        return Err("only odd integers can be cast back to ptr".into());
    }
    Ok(_ptr::new_with_solid(
        PTRTYPE.clone(),
        Ok(Some(_ptr_obj::IntCast(oddint))),
        true,
    ))
}

/// RPython exception kinds from `cast_primitive` / `_cast_whatever` /
/// `_ptr._cast_to`. `optimize_block.do_rename` swallows only
/// `RuntimeError` (`except RuntimeError: return`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CastWhateverError {
    TypeError(String),
    RuntimeError(String),
    ValueError(String),
    OverflowError(String),
    DelayedPointer,
}

impl CastWhateverError {
    fn type_error(msg: impl Into<String>) -> Self {
        Self::TypeError(msg.into())
    }

    fn runtime_error(msg: impl Into<String>) -> Self {
        Self::RuntimeError(msg.into())
    }

    fn value_error(msg: impl Into<String>) -> Self {
        Self::ValueError(msg.into())
    }

    fn overflow_error(msg: impl Into<String>) -> Self {
        Self::OverflowError(msg.into())
    }
}

impl std::fmt::Display for CastWhateverError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TypeError(msg)
            | Self::RuntimeError(msg)
            | Self::ValueError(msg)
            | Self::OverflowError(msg) => f.write_str(msg),
            Self::DelayedPointer => f.write_str("DelayedPointer"),
        }
    }
}

/// RPython `lltype.typeOf` for a flow-graph `Constant.value`.
pub fn typeOf_const(value: &ConstValue) -> Result<LowLevelType, CastWhateverError> {
    match value {
        ConstValue::Int(_)
        | ConstValue::AddressOffset(_)
        | ConstValue::InheritanceId { .. }
        | ConstValue::Vtable { .. } => Ok(LowLevelType::Signed),
        ConstValue::Long(n) => Err(typeof_prebuilt_long_overflow(n)),
        ConstValue::UInt(_) => Ok(LowLevelType::Unsigned),
        ConstValue::Int128(_) => Ok(LowLevelType::SignedLongLongLong),
        ConstValue::UInt128(_) => Ok(LowLevelType::UnsignedLongLongLong),
        // `issubclass(tp, base_int): return build_number(None, tp)`.
        ConstValue::RInt(c, _, _) => {
            build_number(None, KnownType::RInt(*c)).map_err(CastWhateverError::type_error)
        }
        ConstValue::Bool(_) => Ok(LowLevelType::Bool),
        ConstValue::Float(_) => Ok(LowLevelType::Float),
        ConstValue::SingleFloat(_) => Ok(LowLevelType::SingleFloat),
        ConstValue::LongFloat(_) => Ok(LowLevelType::LongFloat),
        ConstValue::ByteStr(bytes) => {
            assert!(bytes.len() == 1, "len(val) == 1");
            Ok(LowLevelType::Char)
        }
        ConstValue::UniStr(s) => {
            assert!(s.chars().count() == 1, "len(val) == 1");
            Ok(LowLevelType::UniChar)
        }
        ConstValue::UniChar(_) => Ok(LowLevelType::UniChar),
        ConstValue::None => Ok(LowLevelType::Void),
        ConstValue::LLPtr(ptr) => Ok(LowLevelType::Ptr(Box::new(ptr._TYPE.clone()))),
        ConstValue::LLInteriorPtr(_) => Err(CastWhateverError::type_error(
            TYPEOF_INTERIOR_PTR.to_string(),
        )),
        ConstValue::LLAddress(_) => Ok(LowLevelType::Address),
        ConstValue::AddressAsInt(_) => Ok(LowLevelType::Signed),
        other => Err(CastWhateverError::type_error(format!(
            "typeOf('{} object')",
            const_value_type_name(other)
        ))),
    }
}

fn const_value_type_name(value: &ConstValue) -> &'static str {
    match value {
        ConstValue::Placeholder => "Placeholder",
        ConstValue::Atom(_) => "Atom",
        ConstValue::Dict(_) | ConstValue::ModuleDict(_) => "dict",
        ConstValue::Tuple(_) => "tuple",
        ConstValue::List(_) => "list",
        ConstValue::Code(_) => "code",
        ConstValue::Function(_) => "function",
        ConstValue::Graphs(_) => "list",
        ConstValue::LowLevelType(_) => "LowLevelType",
        ConstValue::HostObject(_) => "object",
        ConstValue::SpecTag(_) => "SpecTag",
        ConstValue::Opaque(_) | ConstValue::Repr(_) => "object",
        _ => "object",
    }
}

/// Truncated integer of unbounded magnitude, with the low 128 bits for
/// wrapping integer destinations. `cast_primitive` converts a float to
/// `long` first (`lltype.py` `cast_primitive`, Float source only);
/// Bool/Char/UniChar use the exact value, wrapping applies only to
/// `Number._cast`. `force_cast` integer dests (`ll2ctypes.force_cast`)
/// take `low` for the ctypes wrap.
pub(crate) struct TruncatedInt {
    pub(crate) low: u128,
    is_zero: bool,
    fits_i128: bool,
    /// Truncated integer-valued f64 when `long(value)` does not fit
    /// i128 (`cast_primitive` Float source). `None` for integer sources.
    float_exact: Option<f64>,
    /// `long(value)` when the source is `ConstValue::Long`.
    exact_bigint: Option<BigInt>,
}

impl TruncatedInt {
    fn new(low: u128, is_zero: bool, fits_i128: bool, float_exact: Option<f64>) -> Self {
        Self {
            low,
            is_zero,
            fits_i128,
            float_exact,
            exact_bigint: None,
        }
    }

    fn from_bigint(n: BigInt) -> Self {
        let masked = &n & mask_bigint(128);
        let low = u128::try_from(&masked)
            .unwrap_or_else(|_| unreachable!("mask_bigint(128) is in 0..=u128::MAX"));
        let fits_i128 = i128::try_from(&n).is_ok();
        Self {
            low,
            is_zero: n == BigInt::from(0),
            fits_i128,
            float_exact: None,
            exact_bigint: Some(n),
        }
    }

    pub(crate) fn from_i128(n: i128) -> Self {
        Self::new(n as u128, n == 0, true, None)
    }

    pub(crate) fn from_u128(n: u128) -> Self {
        Self::new(n, n == 0, n <= i128::MAX as u128, None)
    }

    pub(crate) fn as_i128(&self) -> Option<i128> {
        if self.fits_i128 {
            Some(self.low as i128)
        } else {
            None
        }
    }

    /// Exact decimal of `long(value)` for `signed_int.__new__`
    /// OverflowError (`rarithmetic.py`). A Float source is the truncated
    /// integer-valued f64; an integer source is the value itself.
    pub(crate) fn exact_int_display(&self) -> String {
        if let Some(n) = self.as_i128() {
            n.to_string()
        } else if let Some(n) = &self.exact_bigint {
            n.to_string()
        } else if let Some(f) = self.float_exact {
            format!("{:.0}", f)
        } else {
            self.low.to_string()
        }
    }
}

/// `lltype.typeOf` `tp is long` (`lltype.py`). Never returns Signed.
fn typeof_prebuilt_long_overflow(n: &BigInt) -> CastWhateverError {
    // `longlongmask(val) == val` (`rarithmetic.longlongmask`).
    if i64::try_from(n).is_ok() {
        CastWhateverError::overflow_error(format!(
            "integer {n} is out of bounds for Signed (it would fit SignedLongLong, but we won't implicitly return SignedLongLong for typeOf({n}) where type({n}) is long)"
        ))
    } else {
        CastWhateverError::overflow_error(format!("integer {n} is out of bounds"))
    }
}

/// `signed_int.__new__` OverflowError payload (`rarithmetic.py`).
/// `val` is `long(value)`: the source integer, or the truncated float.
pub(crate) fn signed_int_overflow_from_truncated(t: &TruncatedInt, bits: u16) -> String {
    signed_int_overflow_message(t.exact_int_display(), bits)
}

pub(crate) fn truncated_from_const(value: &ConstValue) -> Result<TruncatedInt, CastWhateverError> {
    match value {
        ConstValue::Bool(true) => Ok(TruncatedInt::from_i128(1)),
        ConstValue::Bool(false) => Ok(TruncatedInt::from_i128(0)),
        ConstValue::Int(n) => Ok(TruncatedInt::from_i128(*n as i128)),
        ConstValue::UInt(n) => Ok(TruncatedInt::from_u128(*n as u128)),
        ConstValue::Int128(n) => Ok(TruncatedInt::from_i128(*n)),
        ConstValue::UInt128(n) => Ok(TruncatedInt::from_u128(*n)),
        ConstValue::Long(n) => Ok(TruncatedInt::from_bigint(n.clone())),
        ConstValue::RInt(c, n, _) => Ok(match rint_value(*c, n) {
            RIntValue::Signed(v) => TruncatedInt::from_i128(v),
            RIntValue::Unsigned(v) => TruncatedInt::from_u128(v),
            RIntValue::SignedBig(_) | RIntValue::UnsignedBig(_) => {
                unreachable!("wider than 128 bits never reaches the rtyper")
            }
        }),
        // `cast_primitive`: `value = long(value)` only when `ORIG == Float`.
        // `r_singlefloat` / `r_longfloat` have no integer conversion.
        ConstValue::Float(bits) => f64_trunc_toward_zero(f64::from_bits(*bits)),
        ConstValue::ByteStr(bytes) if bytes.len() == 1 => {
            Ok(TruncatedInt::from_i128(bytes[0] as i128))
        }
        ConstValue::UniStr(s) => {
            let mut chars = s.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) => Ok(TruncatedInt::from_i128(u32::from(ch) as i128)),
                _ => Err(CastWhateverError::type_error("unsupported cast")),
            }
        }
        ConstValue::UniChar(cp) => Ok(TruncatedInt::from_i128(*cp as i128)),
        _ => Err(CastWhateverError::type_error("unsupported cast")),
    }
}

fn const_as_i128(value: &ConstValue) -> Result<i128, CastWhateverError> {
    truncated_from_const(value)?
        .as_i128()
        .ok_or_else(|| CastWhateverError::overflow_error("integer too large for signed 128-bit"))
}

/// Python 2 `long(float)`: NaN is `ValueError`, infinity is `OverflowError`,
/// a finite value truncates toward zero to an arbitrary-precision integer.
pub(crate) fn f64_trunc_toward_zero(f: f64) -> Result<TruncatedInt, CastWhateverError> {
    if f.is_nan() {
        return Err(CastWhateverError::value_error(
            "cannot convert float NaN to integer",
        ));
    }
    if f.is_infinite() {
        return Err(CastWhateverError::overflow_error(
            "cannot convert float infinity to integer",
        ));
    }
    let bits = f.to_bits();
    let sign = (bits >> 63) != 0;
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exp < 0 {
        return Ok(TruncatedInt::from_i128(0));
    }
    let mantissa = (bits & ((1u64 << 52) - 1)) | (1u64 << 52);
    let shift = exp - 52;
    let mantissa_u128 = mantissa as u128;
    let (mag, mag_overflow) = if shift >= 128 {
        (0u128, true)
    } else if shift >= 0 {
        let overflow = mantissa_u128 > (u128::MAX >> shift as u32);
        (mantissa_u128.wrapping_shl(shift as u32), overflow)
    } else if shift > -64 {
        (mantissa_u128 >> ((-shift) as u32), false)
    } else {
        (0u128, false)
    };
    let is_zero = mag == 0 && !mag_overflow;
    let fits_i128 = if mag_overflow {
        false
    } else if sign {
        mag <= (1u128 << 127)
    } else {
        mag <= i128::MAX as u128
    };
    let low = if sign { mag.wrapping_neg() } else { mag };
    let float_exact = if fits_i128 { None } else { Some(f.trunc()) };
    Ok(TruncatedInt::new(low, is_zero, fits_i128, float_exact))
}

pub(crate) fn const_as_f64(value: &ConstValue) -> Result<f64, CastWhateverError> {
    match value {
        ConstValue::Float(bits) | ConstValue::LongFloat(bits) => Ok(f64::from_bits(*bits)),
        ConstValue::SingleFloat(bits) => Ok(f32::from_bits(*bits) as f64),
        ConstValue::Bool(true) => Ok(1.0),
        ConstValue::Bool(false) => Ok(0.0),
        ConstValue::Int(n) => Ok(*n as f64),
        ConstValue::UInt(n) => Ok(*n as f64),
        ConstValue::Int128(n) => Ok(*n as f64),
        ConstValue::UInt128(n) => Ok(*n as f64),
        ConstValue::RInt(c, n, _) => Ok(rint_value(*c, n).as_f64()),
        ConstValue::ByteStr(bytes) if bytes.len() == 1 => Ok(bytes[0] as f64),
        ConstValue::UniStr(s) => {
            let mut chars = s.chars();
            match (chars.next(), chars.next()) {
                (Some(ch), None) => Ok(u32::from(ch) as f64),
                _ => Err(CastWhateverError::type_error("unsupported cast")),
            }
        }
        ConstValue::UniChar(cp) => Ok(*cp as f64),
        _ => Err(CastWhateverError::type_error("unsupported cast")),
    }
}

fn number_cast(tgt: &LowLevelType, value: &ConstValue) -> Result<ConstValue, CastWhateverError> {
    number_cast_truncated(tgt, truncated_from_const(value)?)
}

fn number_cast_truncated(
    tgt: &LowLevelType,
    t: TruncatedInt,
) -> Result<ConstValue, CastWhateverError> {
    match tgt {
        // `Number._cast` for Signed is `intmask` (`LONG_BIT` =
        // `target_signed_size * 8`).
        LowLevelType::Signed => {
            let n = if crate::layout::target_signed_size() == 8 {
                t.low as i64
            } else {
                t.low as u32 as i32 as i64
            };
            Ok(ConstValue::Int(n))
        }
        // `Unsigned = build_number("Unsigned", r_uint)`: wrap to `LONG_BIT`.
        LowLevelType::Unsigned => {
            let n = if crate::layout::target_signed_size() == 8 {
                t.low as u64
            } else {
                t.low as u32 as u64
            };
            Ok(ConstValue::UInt(n))
        }
        // `longlongmask` / `r_longlong` are 64-bit.
        LowLevelType::SignedLongLong => Ok(ConstValue::Int(t.low as i64)),
        LowLevelType::UnsignedLongLong => Ok(ConstValue::UInt(t.low as u64)),
        // `signed_int.__new__` / `r_longlonglong`: range check, no wrap.
        LowLevelType::SignedLongLongLong => {
            let Some(n) = t.as_i128() else {
                return Err(CastWhateverError::overflow_error(
                    signed_int_overflow_from_truncated(&t, 128),
                ));
            };
            Ok(ConstValue::Int128(n))
        }
        LowLevelType::UnsignedLongLongLong => Ok(ConstValue::UInt128(t.low)),
        // `TGT._cast(value)` is the `build_int` class constructor
        // (`Number._cast` → `signed_int.__new__` / `unsigned_int.__new__`).
        // Signed uses the original integer; wrapping `t.low as i128` first
        // would turn `UInt128(u128::MAX)` into `-1` and pass SIGNEDCHAR.
        LowLevelType::Number(n) => {
            let value = if n._type.sign {
                match t.as_i128() {
                    Some(v) => v,
                    None => {
                        return Err(CastWhateverError::overflow_error(
                            signed_int_overflow_from_truncated(&t, n._type.bits),
                        ));
                    }
                }
            } else {
                t.low as i128
            };
            rint_new(n._type, value).map_err(CastWhateverError::overflow_error)
        }
        _ => Err(CastWhateverError::type_error("unsupported cast")),
    }
}

fn chr_or_unichr_from_truncated(
    t: TruncatedInt,
    max: i128,
    range_msg: &str,
) -> Result<i128, CastWhateverError> {
    match t.as_i128() {
        Some(n) if (0..=max).contains(&n) => Ok(n),
        Some(_) => Err(CastWhateverError::value_error(range_msg.to_string())),
        None => Err(CastWhateverError::overflow_error(
            "Python int too large to convert to C long",
        )),
    }
}

/// RPython `lltype.cast_primitive(TGT, value)`.
pub fn cast_primitive(
    tgt: &LowLevelType,
    value: &ConstValue,
) -> Result<ConstValue, CastWhateverError> {
    let orig = typeOf_const(value)?;
    if !tgt.is_primitive() || !orig.is_primitive() {
        return Err(CastWhateverError::type_error(
            "can only primitive to primitive",
        ));
    }
    if orig == *tgt {
        return Ok(value.clone());
    }
    let mut work = value.clone();
    if orig == LowLevelType::Char || orig == LowLevelType::UniChar {
        work = ConstValue::Int(const_as_i128(&work)? as i64);
    } else if orig == LowLevelType::Float {
        if *tgt == LowLevelType::SingleFloat {
            let bits = crate::rlib::rarithmetic::r_singlefloat_bits(const_as_f64(&work)?)
                .map_err(CastWhateverError::overflow_error)?;
            return Ok(ConstValue::SingleFloat(bits));
        }
        if *tgt == LowLevelType::LongFloat {
            return Ok(ConstValue::LongFloat(
                crate::rlib::rarithmetic::r_longfloat_bits(const_as_f64(&work)?),
            ));
        }
        // `value = long(value)` — keep unbounded; wrap only at Number dests.
    }
    // `_to_primitive = {Char: chr, UniChar: unichr, Float: float, Bool: bool}`
    match tgt {
        LowLevelType::Char => {
            let n = chr_or_unichr_from_truncated(
                truncated_from_const(&work)?,
                255,
                "chr() arg not in range(256)",
            )?;
            return Ok(ConstValue::ByteStr(vec![n as u8]));
        }
        LowLevelType::UniChar => {
            let n = chr_or_unichr_from_truncated(
                truncated_from_const(&work)?,
                0x10FFFF,
                "unichr() arg not in range(0x110000) (wide Python)",
            )?;
            return Ok(ConstValue::UniChar(n as u32));
        }
        LowLevelType::Float => {
            return Ok(ConstValue::float(const_as_f64(&work)?));
        }
        LowLevelType::Bool => {
            if orig == LowLevelType::Float {
                let t = truncated_from_const(&work)?;
                return Ok(ConstValue::Bool(!t.is_zero));
            }
            let truthy = work
                .truthy()
                .ok_or_else(|| CastWhateverError::type_error("unsupported cast"))?;
            return Ok(ConstValue::Bool(truthy));
        }
        _ => {}
    }
    if tgt.is_number() {
        return number_cast(tgt, &work);
    }
    if orig == LowLevelType::SingleFloat && *tgt == LowLevelType::Float {
        return Ok(ConstValue::float(const_as_f64(&work)?));
    }
    if orig == LowLevelType::LongFloat && *tgt == LowLevelType::Float {
        return Ok(ConstValue::float(const_as_f64(&work)?));
    }
    Err(CastWhateverError::type_error("unsupported cast"))
}

fn dont_know_how_to_cast(orig: &LowLevelType, tgt: &LowLevelType) -> CastWhateverError {
    CastWhateverError::type_error(format!("don't know how to cast from {orig:?} to {tgt:?}"))
}

fn ptr_cast_value(
    tgt: &Ptr,
    orig: &Ptr,
    value: &ConstValue,
) -> Result<ConstValue, CastWhateverError> {
    let ConstValue::LLPtr(ptr) = value else {
        return Err(dont_know_how_to_cast(
            &LowLevelType::Ptr(Box::new(orig.clone())),
            &LowLevelType::Ptr(Box::new(tgt.clone())),
        ));
    };
    let orig_opaque = matches!(orig.TO, PtrTarget::Opaque(_));
    let tgt_opaque = matches!(tgt.TO, PtrTarget::Opaque(_));
    let casted = if orig_opaque || tgt_opaque {
        if let Err(DelayedPointer) = ptr._obj() {
            return Err(CastWhateverError::DelayedPointer);
        }
        cast_opaque_ptr(tgt, ptr).map_err(|msg| opaque_cast_error(ptr, &msg))?
    } else {
        ptr._cast_to(tgt)?
    };
    Ok(ConstValue::LLPtr(Box::new(casted)))
}

fn opaque_cast_error(ptr: &_ptr, msg: &str) -> CastWhateverError {
    if let Err(DelayedPointer) = ptr._obj() {
        CastWhateverError::DelayedPointer
    } else {
        CastWhateverError::type_error(msg.to_string())
    }
}

/// RPython `lltype._cast_whatever(TGT, value)`. Branch order matches
/// `_cast_whatever`: same type, Primitive→Primitive, Ptr→Ptr (opaque vs
/// `cast_pointer`), Address→Ptr, VOIDP+Unsigned, Signed→Ptr, Ptr→Address,
/// raw Ptr→Signed, then TypeError.
pub fn _cast_whatever(
    tgt: &LowLevelType,
    value: &ConstValue,
) -> Result<ConstValue, CastWhateverError> {
    let orig = typeOf_const(value)?;
    _cast_whatever_from(tgt, &orig, value)
}

/// ORIG is `typeOf(value)` (`value._TYPE`); a caller whose value has no
/// intrinsic lltype passes the `Constant.concretetype` that carries `_TYPE`.
pub fn _cast_whatever_from(
    tgt: &LowLevelType,
    orig: &LowLevelType,
    value: &ConstValue,
) -> Result<ConstValue, CastWhateverError> {
    if orig == tgt {
        return Ok(value.clone());
    }
    // `isinstance(TGT, Primitive) and isinstance(ORIG, Primitive)`.
    // `llmemory.Address = lltype.Primitive("Address", NULL)`.
    if tgt.is_primitive() && orig.is_primitive() {
        return cast_primitive(tgt, value);
    } else if let LowLevelType::Ptr(tgt_ptr) = tgt {
        if let LowLevelType::Ptr(orig_ptr) = orig {
            return ptr_cast_value(tgt_ptr, orig_ptr, value);
        } else if *orig == LowLevelType::Address {
            let addr = match value {
                ConstValue::LLAddress(addr) => addr,
                _ => return Err(dont_know_how_to_cast(orig, tgt)),
            };
            let casted = super::llmemory::cast_adr_to_ptr(addr, tgt_ptr).map_err(|msg| {
                if let Err(DelayedPointer) = match addr {
                    _address::Fake(ptr) => ptr._obj().map(|_| ()),
                    _ => Ok(()),
                } {
                    CastWhateverError::DelayedPointer
                } else {
                    CastWhateverError::type_error(msg)
                }
            })?;
            return Ok(ConstValue::LLPtr(Box::new(casted)));
        } else if *orig == LowLevelType::Unsigned && tgt == &*super::rffi::VOIDP {
            return super::rffi::cast_value(tgt, value);
        } else if *orig == LowLevelType::Signed {
            let n = const_as_i128(value)? as i64;
            let casted = match cast_int_to_ptr(tgt_ptr, n) {
                Ok(p) => p,
                Err(msg) if n != 0 && n & 1 == 0 => {
                    return Err(CastWhateverError::value_error(msg));
                }
                Err(msg) => return Err(CastWhateverError::type_error(msg)),
            };
            return Ok(ConstValue::LLPtr(Box::new(casted)));
        }
    } else if *tgt == LowLevelType::Address {
        if let LowLevelType::Ptr(_) = orig {
            let ConstValue::LLPtr(ptr) = value else {
                return Err(dont_know_how_to_cast(orig, tgt));
            };
            return Ok(ConstValue::LLAddress(super::llmemory::cast_ptr_to_adr(ptr)));
        }
    } else if *tgt == LowLevelType::Signed
        && let LowLevelType::Ptr(orig_ptr) = orig
        && orig_ptr.TO._gckind() == GcKind::Raw
    {
        let ConstValue::LLPtr(ptr) = value else {
            return Err(dont_know_how_to_cast(orig, tgt));
        };
        let adr = super::llmemory::cast_ptr_to_adr(ptr);
        return super::llmemory::cast_adr_to_int_value(&adr, Some("symbolic"));
    }
    Err(dont_know_how_to_cast(orig, tgt))
}

/// RPython `cast_pointer(PTRTYPE, ptr)` (`lltype.py`):
///
/// ```python
/// def cast_pointer(PTRTYPE, ptr):
///     CURTYPE = typeOf(ptr)
///     if not isinstance(CURTYPE, Ptr) or not isinstance(PTRTYPE, Ptr):
///         raise TypeError("can only cast pointers to other pointers")
///     return ptr._cast_to(PTRTYPE)
/// ```
///
/// Ports the entry point used by `ll_cast_to_object` (`rclass.py`)
/// and other repr-side static-cast call sites. The actual chain walk
/// lives on [`_ptr::_cast_to`].
pub fn cast_pointer(ptrtype: &Ptr, ptr: &_ptr) -> Result<_ptr, String> {
    ptr._cast_to(ptrtype).map_err(|e| e.to_string())
}

impl _ptr_obj {
    /// `self._obj.getitem(i)` for the array-like containers `_ptr.__getitem__`
    /// reaches (lltype.py): `_array`, plus the `_subarray` /
    /// `_arraylenref` interior containers built by `direct_fieldptr` /
    /// `direct_arrayitems` / `ArrayLengthOffset`. Non-array containers (and an
    /// `_endmarker`, which exposes no items) have no such index.
    fn container_getitem(&self, index: i64) -> Result<LowLevelValue, String> {
        match self {
            _ptr_obj::Array(a) => a.getitem(array_index(index)?, UninitializedOk::False),
            _ptr_obj::Subarray(s) => s.getitem(index, UninitializedOk::False),
            _ptr_obj::ArrayLenRef(l) => l.getitem(array_index(index)?, UninitializedOk::False),
            _ => Err(format!("array index out of bounds: {index}")),
        }
    }

    /// `self._obj.setitem(i, val)` (lltype.py). `_arraylenref.setitem` is
    /// the in-place length shrink (lltype.py); the field-less
    /// `_endmarker` exposes no items, so it declines.
    fn container_setitem(&self, index: i64, value: LowLevelValue) -> bool {
        let at = array_index(index);
        match (self, at) {
            (_ptr_obj::Subarray(s), _) => s.setitem(index, value),
            (_ptr_obj::Array(a), Ok(at)) => a.setitem(at, value),
            (_ptr_obj::ArrayLenRef(l), Ok(at)) => l.setitem(at, value),
            _ => false,
        }
    }

    /// `container.getlength()` (`lltype.py length_of_simple_gcarray_from_opaque`).
    fn container_getlength(&self) -> Result<usize, String> {
        match self {
            _ptr_obj::Array(a) => Ok(a.getlength()),
            _ptr_obj::Subarray(s) => Ok(s.getlength()),
            _ptr_obj::ArrayLenRef(l) => Ok(l.getlength()),
            other => Err(format!("{other:?} has no getlength")),
        }
    }

    /// `self._obj.getbounds()` (lltype.py, :1314) — the `(start, stop)`
    /// the `_ptr.__getitem__`/`__setitem__` bounds check consults before
    /// dispatching to `getitem`/`setitem`. Non-array containers yield `None`.
    fn container_getbounds(&self) -> Option<(i64, i64)> {
        match self {
            _ptr_obj::Array(a) => {
                let (start, stop) = a.getbounds();
                Some((start as i64, stop as i64))
            }
            _ptr_obj::Subarray(s) => Some(s.getbounds()),
            _ptr_obj::ArrayLenRef(l) => Some(l.getbounds()),
            _ => None,
        }
    }

    /// `lltype.typeOf(container)` — the container's `LowLevelType`.
    fn _container_type(&self) -> LowLevelType {
        match self {
            _ptr_obj::Func(f) => LowLevelType::Func(Box::new(f.TYPE.clone())),
            _ptr_obj::Struct(s) => LowLevelType::Struct(Box::new(s.TYPE.clone())),
            _ptr_obj::Array(a) => match &a.TYPE {
                ArrayContainer::Array(t) => LowLevelType::Array(Box::new(t.clone())),
                ArrayContainer::FixedSizeArray(t) => {
                    LowLevelType::FixedSizeArray(Box::new(t.clone()))
                }
            },
            _ptr_obj::Opaque(o) => LowLevelType::Opaque(Box::new(o.TYPE.clone())),
            _ptr_obj::Wref(_) => WEAKREF.clone(),
            _ptr_obj::Subarray(s) => LowLevelType::FixedSizeArray(Box::new(s.TYPE.clone())),
            _ptr_obj::ArrayLenRef(_) => {
                LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(LowLevelType::Signed, 1)))
            }
            _ptr_obj::EndMarker(e) => LowLevelType::Struct(Box::new(e.TYPE.clone())),
            _ptr_obj::IntCast(_) => panic!("tagged-int pointer has no container type"),
        }
    }

    /// `_container._as_ptr(self)` (lltype.py) — `_ptr(Ptr(typeOf
    /// (self)), self, solid)`. The upstream base method works for *every*
    /// `_container`, so this dispatches across all container variants: a
    /// `_wref` strong-fallback referent dereferences through here
    /// (`_wref._dereference`), and a weakref-to-weakref lands on the `Wref`
    /// arm. The `PtrTarget` per variant matches each container's own
    /// `_makeptr`/`_as_ptr`. Only the tagged-int `IntCast` carrier is not a
    /// container.
    fn _as_ptr(&self, solid: bool) -> _ptr {
        let target = match self {
            _ptr_obj::Struct(s) => PtrTarget::Struct(s.TYPE.clone()),
            _ptr_obj::Array(a) => match &a.TYPE {
                ArrayContainer::Array(t) => PtrTarget::Array(t.clone()),
                ArrayContainer::FixedSizeArray(t) => PtrTarget::FixedSizeArray(t.clone()),
            },
            _ptr_obj::Opaque(o) => PtrTarget::Opaque(o.TYPE.clone()),
            _ptr_obj::Func(f) => PtrTarget::Func(f.TYPE.clone()),
            // `_subarray._makeptr`: `Ptr(FixedSizeArray(ITEMTYPE, 1))`.
            _ptr_obj::Subarray(s) => PtrTarget::FixedSizeArray(s.TYPE.clone()),
            // `_arraylenref._makeptr`: `Ptr(FixedSizeArray(Signed, 1))`.
            _ptr_obj::ArrayLenRef(_) => {
                PtrTarget::FixedSizeArray(FixedSizeArray::new(LowLevelType::Signed, 1))
            }
            // `_endmarker_struct._as_ptr`: `Ptr(A)` (the item struct type).
            _ptr_obj::EndMarker(e) => PtrTarget::Struct(e.TYPE.clone()),
            // `_wref._as_ptr`: `Ptr(WeakRef)`.
            _ptr_obj::Wref(_) => PtrTarget::Opaque(OpaqueType::weakref()),
            _ptr_obj::IntCast(_) => {
                panic!("tagged-int pointer has no container to take _as_ptr of")
            }
        };
        _ptr::new_with_solid(Ptr { TO: target }, Ok(Some(self.clone())), solid)
    }

    /// `_container._getid` (`lltype.py`): `id(self)` of the container.
    /// `_func._getid` uses `id(self.graph)` when a graph is present.
    /// `_subarray._getid` / `_arraylenref._getid` raise `NotImplementedError`.
    fn _getid(&self) -> Result<i64, String> {
        match self {
            _ptr_obj::Struct(s) => Ok(s.identity() as i64),
            _ptr_obj::Array(a) => Ok(a.identity() as i64),
            _ptr_obj::Opaque(o) => Ok(o.identity() as i64),
            _ptr_obj::Subarray(_) => Err("NotImplementedError: _subarray._getid()".into()),
            _ptr_obj::ArrayLenRef(_) => Err("NotImplementedError: _arraylenref._getid()".into()),
            _ptr_obj::EndMarker(e) => Ok(e._identity as i64),
            _ptr_obj::Wref(w) => Ok(w._identity as i64),
            _ptr_obj::Func(f) => Ok(f._getid()),
            _ptr_obj::IntCast(n) => Ok(*n),
        }
    }

    /// The container's `_was_freed()`. `_struct`/`_array`/`_opaque` are
    /// `_parentable` and consult their shared `_parentable` state;
    /// `_func`/`_wref` are plain `_container`s whose `_was_freed` is always
    /// `False` (lltype.py).
    fn _was_freed(&self) -> bool {
        match self {
            _ptr_obj::Struct(s) => s._was_freed(),
            _ptr_obj::Array(a) => a._was_freed(),
            _ptr_obj::Opaque(o) => o._was_freed(),
            _ptr_obj::Subarray(s) => s._was_freed(),
            _ptr_obj::EndMarker(e) => e._was_freed(),
            _ptr_obj::Func(_)
            | _ptr_obj::Wref(_)
            | _ptr_obj::ArrayLenRef(_)
            | _ptr_obj::IntCast(_) => false,
        }
    }

    /// `_container._free()` for variants that carry `_parentable` storage.
    /// Plain `_container` values (`_func`, `_wref`) have no storage slot to
    /// clear; tagged integer carriers are not freeable containers.
    pub(crate) fn _free(&self) -> Result<(), String> {
        match self {
            _ptr_obj::Struct(s) => {
                s._free();
                Ok(())
            }
            _ptr_obj::Array(a) => {
                a._free();
                Ok(())
            }
            _ptr_obj::Opaque(o) => {
                o._free();
                Ok(())
            }
            _ptr_obj::Subarray(s) => {
                s._parentable.free();
                Ok(())
            }
            _ptr_obj::EndMarker(e) => {
                e._parentable.free();
                Ok(())
            }
            _ptr_obj::Func(_) | _ptr_obj::Wref(_) | _ptr_obj::ArrayLenRef(_) => Ok(()),
            _ptr_obj::IntCast(_) => Err("free(): tagged integer pointer has no container".into()),
        }
    }

    /// `_container._check()` dispatched per variant. The `_parentable`
    /// containers raise on access to freed storage (lltype.py);
    /// `_func`/`_wref` are plain `_container`s whose `_check` is a no-op
    /// (lltype.py). Called by `_ptr._getobj(check=True)`.
    fn _check(&self) {
        self._try_check().unwrap_or_else(|err| panic!("{err}"));
    }

    /// [`Self::_check`] with the `RuntimeError` as a result.
    fn _try_check(&self) -> Result<(), String> {
        parentable_of_obj(self).map_or(Ok(()), Parentable::try_check)
    }

    /// `_container._normalizedcontainer()` — `_opaque` rewrites itself
    /// (lltype.py), otherwise `_parentable._normalizedcontainer`
    /// (lltype.py) walks `_struct`/`_array` up to the enclosing
    /// struct while this container is the parent's first inlined struct field,
    /// returning the promoted parent container object.
    fn _normalizedcontainer(&self) -> _ptr_obj {
        if let _ptr_obj::Opaque(o) = self {
            return o._normalizedcontainer();
        }
        let mut container = self.clone();
        while let Some(parentable) = parentable_of_obj(&container) {
            // `parent = container._parentstructure(check); if parent is None:
            //  break; index = container._parent_index; T = typeOf(parent)`.
            let Some(parent) = parentable.parentstructure(true) else {
                break;
            };
            // `if not isinstance(T, Struct) or T._first_struct()[0] != index
            //  or isinstance(T, FixedSizeArray): break`. A `FixedSizeArray`
            // parent is a distinct lltype here, so the `Struct` match already
            // excludes it.
            let Some(LowLevelType::Struct(parent_struct)) = parentable.parent_type() else {
                break;
            };
            let Some((first_name, _)) = parent_struct._first_struct_owned() else {
                break;
            };
            if parentable.parent_index() != Some(ParentIndex::Field(first_name)) {
                break;
            }
            container = parent;
        }
        container
    }
}

/// RPython `cast_opaque_ptr(PTRTYPE, ptr)` (`lltype.py`) — casts
/// between an `OpaqueType` pointer and a concrete container pointer (or
/// between two opaque pointers), keeping the gc kind. A concrete→opaque
/// cast mints a `'hidden'` opaque that stows the original container so the
/// inverse cast can rebuild the real pointer.
///
/// Two upstream branches are not modelled:
/// - the `_cast_to_ptr` (lltype.py) / `_cast_to_opaque` (lltype.py)
///   container hooks are `hasattr`-guarded and no pyre container defines
///   them, so those branches are dead exactly as the `hasattr` checks make
///   them dead upstream;
/// - the tagged-int container case (`isinstance(container, int)`,
///   lltype.py) maps to pyre's `_ptr_obj::IntCast` carrier and is
///   handled below.
pub fn cast_opaque_ptr(PTRTYPE: &Ptr, ptr: &_ptr) -> Result<_ptr, String> {
    let curtype = ptr._TYPE.clone();
    if curtype == *PTRTYPE {
        return Ok(ptr.clone());
    }
    if curtype._gckind() != PTRTYPE._gckind() {
        return Err(format!(
            "cast_opaque_ptr() cannot change the gc status: {} to {}",
            LowLevelType::Ptr(Box::new(curtype)).short_name(),
            LowLevelType::Ptr(Box::new(PTRTYPE.clone())).short_name(),
        ));
    }
    let cur_opaque = matches!(curtype.TO, PtrTarget::Opaque(_));
    let exp_opaque = matches!(PTRTYPE.TO, PtrTarget::Opaque(_));
    let expected_to = || LowLevelType::from(PTRTYPE.TO.clone());

    if cur_opaque && !exp_opaque {
        // opaque -> concrete
        if !ptr.nonzero() {
            return nullptr(expected_to());
        }
        let _ptr_obj::Opaque(opaque) = obj_of(ptr)? else {
            return Err(format!("{ptr:?} does not come from a container"));
        };
        let container = opaque
            .container
            .clone()
            .ok_or_else(|| format!("{ptr:?} does not come from a container"))?;
        // upstream (lltype.py:998): `if isinstance(container, int): return
        // _ptr(PTRTYPE, container, solid=True)` — a hidden opaque holding a
        // tagged-integer container re-tags it to the target type.
        if let _ptr_obj::IntCast(n) = *container {
            return Ok(_ptr::new_with_solid(
                PTRTYPE.clone(),
                Ok(Some(_ptr_obj::IntCast(n))),
                true,
            ));
        }
        let p = _ptr::new_with_solid(
            Ptr::from_container_type(container._container_type())?,
            Ok(Some(*container)),
            opaque.solid,
        );
        cast_pointer(PTRTYPE, &p)
    } else if !cur_opaque && exp_opaque {
        // concrete -> opaque
        let PtrTarget::Opaque(opaque_t) = &PTRTYPE.TO else {
            unreachable!()
        };
        if !ptr.nonzero() {
            return nullptr(expected_to());
        }
        let container = obj_of(ptr)?;
        opaqueptr_hidden(
            opaque_t.clone(),
            container,
            Some(LowLevelType::Ptr(Box::new(curtype))),
            ptr._solid,
        )
    } else if cur_opaque && exp_opaque {
        // opaque -> opaque
        let PtrTarget::Opaque(opaque_t) = &PTRTYPE.TO else {
            unreachable!()
        };
        if !ptr.nonzero() {
            return nullptr(expected_to());
        }
        let _ptr_obj::Opaque(opaque) = obj_of(ptr)? else {
            return Err(format!("{ptr:?} does not come from a container"));
        };
        let container = opaque
            .container
            .clone()
            .ok_or_else(|| format!("{ptr:?} does not come from a container"))?;
        opaqueptr_hidden(opaque_t.clone(), *container, None, opaque.solid)
    } else {
        Err(format!(
            "invalid cast_opaque_ptr(): {} -> {}",
            LowLevelType::Ptr(Box::new(curtype)).short_name(),
            LowLevelType::Ptr(Box::new(PTRTYPE.clone())).short_name(),
        ))
    }
}

/// RPython `length_of_simple_gcarray_from_opaque(opaque_ptr)` (`lltype.py`):
///
/// ```python
/// def length_of_simple_gcarray_from_opaque(opaque_ptr):
///     CURTYPE = typeOf(opaque_ptr)
///     if not isinstance(CURTYPE, Ptr):
///         raise TypeError("can only cast pointers to other pointers")
///     if not isinstance(CURTYPE.TO, GcOpaqueType):
///         raise TypeError("expected a GcOpaqueType")
///     try:
///         c = opaque_ptr._obj.container
///     except AttributeError:
///         from rpython.rtyper.lltypesystem import rffi
///         p = rffi.cast(Ptr(GcArray(Signed)), opaque_ptr)
///         return len(p)
///     else:
///         return c.getlength()
/// ```
///
/// `typeOf` on a `_ptr` is always a `Ptr`; the observable guard is that
/// `TO` is a `GcOpaqueType` (`OpaqueType` with `_gckind = 'gc'`). A hidden
/// opaque from `cast_opaque_ptr` stows the original array as `.container`;
/// the AttributeError path recasts to `Ptr(GcArray(Signed))` and takes
/// `len`, matching the `_llgcopaque` fallback.
pub fn length_of_simple_gcarray_from_opaque(opaque_ptr: &_ptr) -> Result<i64, String> {
    let CURTYPE = typeOf(opaque_ptr);
    match &CURTYPE.TO {
        PtrTarget::Opaque(opaque_t) if opaque_t._gckind == GcKind::Gc => {}
        _ => return Err("expected a GcOpaqueType".to_string()),
    }
    let obj = obj_of(opaque_ptr)?;
    if let _ptr_obj::Opaque(opaque) = &obj
        && let Some(container) = &opaque.container
    {
        return container.container_getlength().map(|n| n as i64);
    }
    let array_ptr_t = Ptr {
        TO: PtrTarget::Array(Array::gc(LowLevelType::Signed)),
    };
    let recast = _ptr::new_with_solid(array_ptr_t, Ok(Some(obj)), opaque_ptr._solid);
    recast.len().map(|n| n as i64)
}

/// `ptr._obj` for a cast — surfaces a delayed pointer as an error rather
/// than panicking, matching the `try/except AttributeError` upstream uses
/// to detect a container-less pointer.
fn obj_of(ptr: &_ptr) -> Result<_ptr_obj, String> {
    ptr._obj()
        .map_err(|_| format!("{ptr:?} is a delayed pointer"))
}

/// RPython `getRuntimeTypeInfo(GCSTRUCT)` (`lltype.py`):
///
/// ```python
/// def getRuntimeTypeInfo(GCSTRUCT):
///     if not isinstance(GCSTRUCT, RttiStruct):
///         raise TypeError(...)
///     if GCSTRUCT._runtime_type_info is None:
///         raise ValueError("no attached runtime type info for GcStruct %s" % GCSTRUCT._name)
///     return _ptr(Ptr(RuntimeTypeInfo), GCSTRUCT._runtime_type_info)
/// ```
///
/// Returns a `Ptr(RuntimeTypeInfo)` pointing at the struct's pre-attached
/// opaque. Errors if the struct was built without `gc_rtti` (no opaque)
/// or if a non-Struct `LowLevelType` is passed. Both conditions match
/// upstream's `TypeError` / `ValueError`.
pub fn getRuntimeTypeInfo(T: &LowLevelType) -> Result<_ptr, String> {
    let struct_t = expect_rtti_struct(T)?;
    let Some(rtti_opaque) = &struct_t._runtime_type_info else {
        return Err(format!(
            "no attached runtime type info for GcStruct {}",
            struct_t._name
        ));
    };
    let ptr_t = Ptr::from_container_type(RUNTIME_TYPE_INFO.clone())?;
    Ok(_ptr::new(
        ptr_t,
        Ok(Some(_ptr_obj::Opaque((**rtti_opaque).clone()))),
    ))
}

/// RPython `runtime_type_info(p)` (`lltype.py`): find the top
/// container's RTTI, then validate an attached query funcptr when present.
pub fn runtime_type_info(p: &_ptr) -> Result<_ptr, String> {
    let LowLevelType::Ptr(ptr_t) = typeOf_value(&LowLevelValue::Ptr(Box::new(p.clone()))) else {
        return Err(format!(
            "runtime_type_info on non-RttiStruct pointer: {p:?}"
        ));
    };
    let PtrTarget::Struct(static_struct) = &ptr_t.TO else {
        return Err(format!(
            "runtime_type_info on non-RttiStruct pointer: {p:?}"
        ));
    };
    if static_struct._gckind != GcKind::Gc {
        return Err(format!(
            "runtime_type_info on non-RttiStruct pointer: {p:?}"
        ));
    }
    let struct_obj = p
        ._obj()
        .map_err(|_| "runtime_type_info() cannot resolve delayed pointer".to_string())?;
    let top_parent = top_container(&struct_obj);
    let result = getRuntimeTypeInfo(&top_parent._container_type())?;
    let static_info = getRuntimeTypeInfo(&LowLevelType::Struct(Box::new(static_struct.clone())))?;
    let _ptr_obj::Opaque(static_rtti) = static_info._obj().map_err(|_| {
        "runtime_type_info() static RuntimeTypeInfo pointer resolved as delayed".to_string()
    })?
    else {
        return Err("runtime_type_info() static RuntimeTypeInfo is not opaque".to_string());
    };
    let query_funcptr = static_rtti.query_funcptr.lock().clone();
    if let Some(query_funcptr) = query_funcptr {
        let PtrTarget::Func(func_t) = &query_funcptr._TYPE.TO else {
            return Err("runtime_type_info query_funcptr is not a function pointer".to_string());
        };
        let Some(LowLevelType::Ptr(query_arg_t)) = func_t.args.first() else {
            return Err("runtime_type_info query_funcptr has no pointer argument".to_string());
        };
        let casted = cast_pointer(query_arg_t, p)?;
        let LowLevelValue::Ptr(result2) =
            query_funcptr.call(&[LowLevelValue::Ptr(Box::new(casted))])
        else {
            return Err("runtime_type_info query_funcptr did not return a pointer".to_string());
        };
        if result != *result2 {
            return Err(format!(
                "runtime type-info function for {p:?} returned {result2:?}, should have been {result:?}"
            ));
        }
    }
    Ok(result)
}

/// RPython `attachRuntimeTypeInfo(GCSTRUCT, funcptr=None, destrptr=None)`
/// (`lltype.py`):
///
/// ```python
/// def attachRuntimeTypeInfo(GCSTRUCT, funcptr=None, destrptr=None):
///     if not isinstance(GCSTRUCT, RttiStruct):
///         raise TypeError(...)
///     GCSTRUCT._attach_runtime_type_info_funcptr(funcptr, destrptr)
///     return _ptr(Ptr(RuntimeTypeInfo), GCSTRUCT._runtime_type_info)
/// ```
///
/// Rust keeps the no-extra-args wrapper for existing call sites and
/// exposes the full mutable port in
/// [`attachRuntimeTypeInfo_with_ptrs`], which stores helper pointers on
/// the `_runtime_type_info` opaque just like upstream.
pub fn attachRuntimeTypeInfo(T: &LowLevelType) -> Result<_ptr, String> {
    let struct_t = expect_rtti_struct(T)?;
    let Some(rtti_opaque) = &struct_t._runtime_type_info else {
        return Err(attach_runtime_type_info_missing_error(struct_t));
    };
    let ptr_t = Ptr::from_container_type(RUNTIME_TYPE_INFO.clone())?;
    Ok(_ptr::new(
        ptr_t,
        Ok(Some(_ptr_obj::Opaque((**rtti_opaque).clone()))),
    ))
}

pub fn attachRuntimeTypeInfo_with_ptrs(
    T: &mut LowLevelType,
    funcptr: Option<_ptr>,
    destrptr: Option<_ptr>,
) -> Result<_ptr, String> {
    let struct_t = expect_rtti_struct_mut(T)?;
    let struct_snapshot = struct_t.clone();
    if struct_t._runtime_type_info.is_none() {
        return Err(attach_runtime_type_info_missing_error(&struct_snapshot));
    }
    let runtime_type_info_ptr = LowLevelType::Ptr(Box::new(Ptr::from_container_type(
        RUNTIME_TYPE_INFO.clone(),
    )?));
    if let Some(funcptr) = funcptr.as_ref() {
        validate_rtti_helper_ptr(
            funcptr,
            &struct_snapshot,
            &runtime_type_info_ptr,
            "runtime type info",
        )?;
    }
    if let Some(destrptr) = destrptr.as_ref() {
        validate_rtti_helper_ptr(
            destrptr,
            &struct_snapshot,
            &LowLevelType::Void,
            "destructor",
        )?;
    }
    // `self._runtime_type_info.query_funcptr = funcptr` (lltype.py):
    // mutate the existing RTTI opaque in place through its `Mutex` cells, so
    // its `Arc::as_ptr` identity is unchanged across the attach. A `None`
    // argument leaves the existing value, matching the `if ... is not None`
    // guards upstream.
    let rtti_opaque = struct_t._runtime_type_info.as_ref().expect("checked above");
    if let Some(funcptr) = funcptr {
        *rtti_opaque.query_funcptr.lock() = Some(Box::new(funcptr));
    }
    if let Some(destrptr) = destrptr {
        *rtti_opaque.destructor_funcptr.lock() = Some(Box::new(destrptr));
    }
    let ptr_t = Ptr::from_container_type(RUNTIME_TYPE_INFO.clone())?;
    Ok(_ptr::new(
        ptr_t,
        Ok(Some(_ptr_obj::Opaque((**rtti_opaque).clone()))),
    ))
}

/// RPython `opaqueptr(TYPE, name, **attrs)` (`lltype.py`):
///
/// ```python
/// def opaqueptr(TYPE, name, **attrs):
///     if not isinstance(TYPE, OpaqueType):
///         raise TypeError("opaqueptr() for OpaqueTypes only")
///     o = _opaque(TYPE, _name=name, **attrs)
///     return _ptr(Ptr(TYPE), o, solid=True)
/// ```
///
/// Mints a pointer to a freshly-constructed `_opaque` container stamped
/// with the given human-readable `name`. Used by
/// `RttiStruct._install_extras(rtti=True)` to register the struct's
/// `_runtime_type_info` opaque (`lltype.py`). The helper keeps
/// the public two-arg surface for existing Rust callers and routes the
/// actual construction through a private attrs-aware helper.
pub fn opaqueptr(TYPE: LowLevelType, name: &str) -> Result<_ptr, String> {
    opaqueptr_with_attrs(TYPE, name, None)
}

fn opaqueptr_with_attrs(
    TYPE: LowLevelType,
    name: &str,
    about: Option<LowLevelType>,
) -> Result<_ptr, String> {
    let LowLevelType::Opaque(opaque_t) = &TYPE else {
        return Err(format!("opaqueptr() for OpaqueTypes only, got {TYPE:?}"));
    };
    let obj = new_opaque_container((**opaque_t).clone(), name, about);
    let ptr_t = Ptr::from_container_type(TYPE)?;
    Ok(_ptr::new_with_solid(
        ptr_t,
        Ok(Some(_ptr_obj::Opaque(obj))),
        true,
    ))
}

/// Allocation flavor for `malloc(T, ..., flavor=...)`, mirroring upstream
/// `lltype.py` string kwarg (`'gc'` | `'raw'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MallocFlavor {
    Gc,
    Raw,
}

/// RPython `lltype.malloc(T, n=None, flavor='gc', immortal=False, ...)`
/// (`lltype.py`).
///
/// ```python
/// def malloc(T, n=None, flavor='gc', immortal=False, zero=False, ...):
///     ...
///     if isinstance(T, Struct):
///         o = _struct(T, n, initialization=initialization)
///     elif isinstance(T, Array):
///         o = _array(T, n, initialization=initialization)
///     elif isinstance(T, OpaqueType):
///         assert n is None
///         o = _opaque(T, initialization=initialization)
///     ...
///     return _ptr(Ptr(T), o, solid)
/// ```
///
/// `zero=False, track_allocation=True`; [`malloc_with_kwds`] takes the two.
/// `add_memory_pressure` and `nonmovable` select nothing in the upstream
/// body.
pub fn malloc(
    T: LowLevelType,
    n: Option<usize>,
    flavor: MallocFlavor,
    immortal: bool,
) -> Result<_ptr, String> {
    _malloc(T, n, flavor, immortal, false, true)
}

/// [`malloc`] with its `zero` and `track_allocation` keywords.
pub fn malloc_with_kwds(
    T: LowLevelType,
    n: Option<usize>,
    flavor: MallocFlavor,
    immortal: bool,
    zero: bool,
    track_allocation: bool,
) -> Result<_ptr, String> {
    _malloc(T, n, flavor, immortal, zero, track_allocation)
}

/// The body shared by [`malloc`] and [`malloc_with_kwds`].
#[inline(never)]
fn _malloc(
    T: LowLevelType,
    n: Option<usize>,
    flavor: MallocFlavor,
    immortal: bool,
    zero: bool,
    track_allocation: bool,
) -> Result<_ptr, String> {
    let initialization = if zero || immortal {
        Initialization::Example
    } else if flavor == MallocFlavor::Raw {
        Initialization::Raw
    } else {
        Initialization::Malloc
    };
    let o = match &T.become_container() {
        LowLevelType::Struct(struct_t) => {
            if struct_t._arrayfld.is_some() && n.is_none() {
                return Err(format!(
                    "malloc: varsize struct {:?} requires n",
                    struct_t._name
                ));
            }
            if struct_t._arrayfld.is_none() && n.is_some() {
                return Err(format!(
                    "malloc: non-varsize struct {:?} got n={n:?}",
                    struct_t._name
                ));
            }
            if let Some(n) = n {
                _array::_check_range(n)?;
            }
            _ptr_obj::Struct(struct_t._allocate_container(n, initialization))
        }
        LowLevelType::FixedSizeArray(array_t) => {
            if n.is_some() {
                return Err(format!("malloc: {array_t:?} is not variable-sized"));
            }
            _ptr_obj::Array(array_t._allocate_container(initialization))
        }
        LowLevelType::Array(array_t) => {
            let n = n.ok_or("array length must be an int")?;
            _array::_check_range(n)?;
            _ptr_obj::Array(array_t._allocate_container(n, initialization))
        }
        LowLevelType::Opaque(opaque_t) => {
            if n.is_some() {
                return Err("malloc: OpaqueType does not accept n".to_string());
            }
            _ptr_obj::Opaque(opaque_t._container_example())
        }
        other => {
            return Err(format!("malloc: unmallocable type {other:?}"));
        }
    };
    if flavor == MallocFlavor::Gc && !immortal && T._gckind() != GcKind::Gc {
        return Err(format!(
            "gc flavor malloc of a non-GC non-immortal structure {:?}",
            T.short_name()
        ));
    }
    if flavor == MallocFlavor::Raw && !immortal && track_allocation {
        // Depth 1 is this function. A call from `malloc` may be a tail call,
        // which leaves no frame, so depth 2 is the first that never skips the
        // caller of `malloc`.
        leakfinder::remember_malloc(&o, 2);
    }
    let solid = immortal || flavor == MallocFlavor::Raw;
    let ptr_t = Ptr::from_container_type(T)?;
    Ok(_ptr::new_with_solid(ptr_t, Ok(Some(o)), solid))
}

impl InteriorPtr {
    pub fn _example(&self) -> _interior_ptr {
        let parent = match &*self.PARENTTYPE {
            LowLevelType::Struct(struct_t) => {
                LowLevelValue::Struct(Box::new(struct_t._container_example()))
            }
            LowLevelType::Array(array_t) => {
                LowLevelValue::Array(Box::new(array_t._container_example()))
            }
            LowLevelType::FixedSizeArray(array_t) => {
                LowLevelValue::Array(Box::new(array_t._container_example()))
            }
            LowLevelType::Opaque(opaque_t) => {
                LowLevelValue::Opaque(Box::new(opaque_t._container_example()))
            }
            other => panic!("InteriorPtr parent must be container, got {other:?}"),
        };
        _interior_ptr {
            _T: (*self.TO).clone(),
            _parent: parent,
            _offsets: self.offsets.clone(),
        }
    }

    /// `Ptr(PARENTTYPE)` (`rptr.py` `InteriorPtrRepr.__init__`
    /// `parentptrtype`).
    pub fn parent_ptr(&self) -> Option<Ptr> {
        Some(Ptr {
            TO: match &*self.PARENTTYPE {
                LowLevelType::Struct(t) => PtrTarget::Struct((**t).clone()),
                LowLevelType::Array(t) => PtrTarget::Array((**t).clone()),
                LowLevelType::FixedSizeArray(t) => PtrTarget::FixedSizeArray((**t).clone()),
                LowLevelType::Opaque(t) => PtrTarget::Opaque((**t).clone()),
                LowLevelType::ForwardReference(t) => PtrTarget::ForwardReference((**t).clone()),
                _ => return None,
            },
        })
    }

    /// `rptr.py` `InteriorPtrRepr.__init__` `self.lowleveltype`: an
    /// Index offset is `Ptr({ptr, index})`
    /// (`Ptr._interior_ptr_type_with_index`); otherwise `Ptr(PARENTTYPE)`.
    pub fn repr_lowleveltype(&self) -> Option<LowLevelType> {
        let parent_ptr = self.parent_ptr()?;
        if self
            .offsets
            .iter()
            .any(|offset| matches!(offset, InteriorOffset::Index(_)))
        {
            if parent_ptr.TO._gckind() != GcKind::Gc {
                return None;
            }
            Some(LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::Struct(parent_ptr._interior_ptr_type_with_index(&self.TO)),
            })))
        } else {
            Some(LowLevelType::Ptr(Box::new(parent_ptr)))
        }
    }
}

pub fn functionptr<C>(
    TYPE: FuncType,
    name: &str,
    graph: Option<usize>,
    _callable: Option<C>,
) -> _ptr
where
    C: Into<std::sync::Arc<str>>,
{
    functionptr_with_attrs(TYPE, name, graph, None, _callable, HashMap::new())
}

/// `rpython/rtyper/extfunc.py:72-74, 87-89`
/// `functionptr(FT, name, _external_name=name, _callable=...)`.
pub fn functionptr_with_external_name<C>(TYPE: FuncType, name: &str, _callable: Option<C>) -> _ptr
where
    C: Into<std::sync::Arc<str>>,
{
    let mut attrs = HashMap::new();
    attrs.insert("_external_name".to_string(), ConstValue::byte_str(name));
    functionptr_with_attrs(TYPE, name, None, None, _callable, attrs)
}

fn functionptr_with_attrs<C>(
    TYPE: FuncType,
    name: &str,
    graph: Option<usize>,
    graph_owned: Option<GraphRef>,
    _callable: Option<C>,
    attrs: HashMap<String, ConstValue>,
) -> _ptr
where
    C: Into<std::sync::Arc<str>>,
{
    _ptr::new(
        Ptr {
            TO: PtrTarget::Func(TYPE.clone()),
        },
        Ok(Some(_ptr_obj::Func(_func::new_owning_graph(
            TYPE,
            name.to_string(),
            graph,
            graph_owned,
            _callable,
            attrs,
        )))),
    )
}

/// `build_number(None, normalizedinttype(self._type))` (`Number.normalized`).
fn build_normalized_number(t: KnownType) -> LowLevelType {
    build_number(None, normalizedinttype(t)).unwrap_or_else(|e| panic!("{e}"))
}

/// RPython `lltype.build_number(name, type)` (`lltype.py`).
pub fn build_number(name: Option<&str>, knowntype: KnownType) -> Result<LowLevelType, String> {
    build_number_for(name, knowntype, crate::layout::target_signed_size())
}

/// `build_number` for a chosen Signed width (`scalar_lltype_for(_, signed_size)`).
/// `KnownType::LongLong` / `ULongLong` follow `signed_long_long_for` /
/// `unsigned_long_long_for`, so a 4-byte Signed word keeps a distinct
/// `SignedLongLong` (`if r_longlong is not r_int` in `lltype.py`).
pub fn build_number_for(
    name: Option<&str>,
    knowntype: KnownType,
    signed_size: usize,
) -> Result<LowLevelType, String> {
    match knowntype {
        KnownType::LongLong => Ok(signed_long_long_for(signed_size)),
        KnownType::ULongLong => Ok(unsigned_long_long_for(signed_size)),
        _ => lookup_or_insert_numbertype(name, knowntype),
    }
}

fn lookup_or_insert_numbertype(
    name: Option<&str>,
    knowntype: KnownType,
) -> Result<LowLevelType, String> {
    let mut map = _numbertypes.lock();
    if let Some(ty) = map.get(&knowntype) {
        return Ok(ty.clone());
    }
    let Some(name) = name else {
        return Err(format!(
            "ValueError: No matching lowlevel type for {knowntype:?}"
        ));
    };
    let KnownType::RInt(c) = knowntype else {
        return Err(format!(
            "ValueError: No matching lowlevel type for {knowntype:?}"
        ));
    };
    let number = LowLevelType::Number(Box::new(Number {
        _name: name.into(),
        _type: c,
    }));
    map.insert(knowntype, number.clone());
    Ok(number)
}

impl LowLevelType {
    /// `getattr(TYPE, name)` of a `Struct` (`Struct.__getattr__`), so of a
    /// `FixedSizeArray` too. `None` is its `AttributeError`.
    pub fn struct_field_type(&self, name: &str) -> Option<LowLevelType> {
        match self {
            LowLevelType::Struct(t) => t.getattr_field_type(name),
            LowLevelType::FixedSizeArray(t) => t.item_field_type(name),
            LowLevelType::ForwardReference(t) => t.resolved()?.struct_field_type(name),
            _ => None,
        }
    }

    pub fn _gckind(&self) -> GcKind {
        match self {
            LowLevelType::Func(_) => GcKind::Raw,
            LowLevelType::Struct(t) => t._gckind,
            LowLevelType::Array(t) => t._gckind,
            LowLevelType::FixedSizeArray(t) => t._gckind,
            LowLevelType::Opaque(t) => t._gckind,
            LowLevelType::ForwardReference(t) => t._gckind,
            LowLevelType::Ptr(t) => t._gckind(),
            LowLevelType::InteriorPtr(t) => t.TO._gckind(),
            other => panic!("{other:?} is not a container type"),
        }
    }
}

impl PtrTarget {
    pub fn _gckind(&self) -> GcKind {
        match self {
            PtrTarget::Func(_) => GcKind::Raw,
            PtrTarget::Struct(t) => t._gckind,
            PtrTarget::Array(t) => t._gckind,
            PtrTarget::FixedSizeArray(t) => t._gckind,
            PtrTarget::Opaque(t) => t._gckind,
            PtrTarget::ForwardReference(t) => t._gckind,
        }
    }

    fn fixed_size_array(&self) -> Option<FixedSizeArray> {
        match self {
            PtrTarget::FixedSizeArray(array) => Some(array.clone()),
            PtrTarget::ForwardReference(fwd) => match fwd.resolved() {
                Some(LowLevelType::FixedSizeArray(array)) => Some(*array),
                _ => None,
            },
            _ => None,
        }
    }

    /// Index of `itemN` when `self` is a `FixedSizeArray`
    /// (`FixedSizeArray.__init__`), including a resolved forward ref.
    pub fn fixed_size_item_index(&self, name: &str) -> Option<usize> {
        self.fixed_size_array()?.item_index(name)
    }

    /// `OF` of `itemN` (`FixedSizeArray.__init__`).
    pub fn fixed_size_item_field_type(&self, name: &str) -> Option<LowLevelType> {
        self.fixed_size_array()?.item_field_type(name)
    }
}

pub fn _getconcretetype(v: &Hlvalue) -> Result<ConcretetypePlaceholder, TyperError> {
    // RPython `rtyper.py getcallable.getconcretetype` does not
    // invent a fallback type: the callable path obtains
    // `self.bindingrepr(v).lowleveltype`. This helper mirrors the raw
    // `v.concretetype` lookup used by lltype-level tests and fails when
    // the rtyper has not assigned a concrete type yet.
    let concretetype = match v {
        Hlvalue::Variable(v) => v.concretetype(),
        Hlvalue::Constant(c) => c.concretetype.clone(),
    };
    concretetype.ok_or_else(|| TyperError::message("missing concretetype for getfunctionptr"))
}

pub fn getfunctionptr<F>(graph: &GraphRef, getconcretetype: F) -> Result<_ptr, TyperError>
where
    F: Fn(&Hlvalue) -> Result<ConcretetypePlaceholder, TyperError>,
{
    let ft = {
        let graph_b = graph.borrow();
        let mut llinputs = Vec::new();
        for arg in graph_b.getargs() {
            llinputs.push(getconcretetype(&arg)?);
        }
        let lloutput = getconcretetype(&graph_b.getreturnvar())?;
        FuncType {
            args: llinputs,
            result: lloutput,
            _id: Default::default(),
        }
    };
    Ok(functionptr_for_graph_with_type(graph, ft))
}

/// Build a function pointer for `graph` from an explicitly supplied
/// `FuncType` instead of walking the graph's args for their (possibly
/// not-yet-assigned) concretetypes.
///
/// [`getfunctionptr`] delegates here after deriving the `FuncType` from
/// the rtyped args; the fn-const materialisation fallback
/// (`flowspace_adapter::translate_op`) calls this directly with the
/// callee's DECLARED LLBC signature when the callee's pygraph is lifted
/// but not yet rtyped (populate-time, before Phase B), where every arg's
/// `concretetype` is still `None`.  The name / `_callable` / attrs /
/// graph-backlink are resolved identically to `getfunctionptr`, so the
/// pointer differs from a rtyped one only in the arg/result placeholders.
pub fn functionptr_for_graph_with_type(graph: &GraphRef, TYPE: FuncType) -> _ptr {
    let graph_b = graph.borrow();
    let mut name = graph_b.name.clone();
    let mut callable = graph_b.func.as_ref().map(|func| func.name.clone());
    let mut attrs = HashMap::new();
    if let Some(func) = &graph_b.func {
        attrs = func._llfnobjattrs_.clone();
        if let Some(forced_name) = attrs.remove("_name").and_then(ConstValue::into_text) {
            name = forced_name;
        }
        if let Some(forced_callable) = attrs.remove("_callable") {
            callable = Some(match forced_callable {
                ConstValue::ByteStr(name) => {
                    String::from_utf8(name).unwrap_or_else(|err| format!("{:?}", err.into_bytes()))
                }
                ConstValue::UniStr(name) => name,
                ConstValue::Function(func) => func.name,
                ConstValue::HostObject(obj) => obj.qualname().to_string(),
                other => format!("{other:?}"),
            });
        }
    }
    drop(graph_b);
    functionptr_with_attrs(TYPE, &name, None, Some(graph.clone()), callable, attrs)
}

/// RPython `class SomePtr(SomeObject)` (lltype.py).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SomePtr {
    pub base: crate::annotator::model::SomeObject,
    pub ll_ptrtype: Ptr,
}

impl SomePtr {
    pub fn new(ll_ptrtype: Ptr) -> Self {
        SomePtr {
            base: crate::annotator::model::SomeObject::new(KnownType::LlPtr, true),
            ll_ptrtype,
        }
    }
}

impl crate::annotator::model::SomeObjectTrait for SomePtr {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flowspace::model::{Block, ConstValue, Constant, FunctionGraph, GraphFunc};
    use crate::test_support::rtyping::typed_var;
    use std::cell::RefCell;
    use std::rc::Rc;

    #[test]
    fn runtime_type_info_singleton_is_raw_opaque_with_upstream_tag() {
        let LowLevelType::Opaque(inner) = &*RUNTIME_TYPE_INFO else {
            panic!("RUNTIME_TYPE_INFO must resolve to LowLevelType::Opaque");
        };
        assert_eq!(inner.tag, "RuntimeTypeInfo");
        assert_eq!(inner._gckind, GcKind::Raw);
    }

    fn fwd_ptr_to_named_struct(name: &str) -> LowLevelType {
        let body = Struct::gc_with_hints(name, vec![("hash".into(), LowLevelType::Signed)], vec![]);
        let fwd = ForwardReference::gc();
        fwd.r#become(LowLevelType::Struct(Box::new(body))).unwrap();
        LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::ForwardReference(fwd),
        }))
    }

    #[test]
    fn distinct_resolved_forward_reference_pointers_compare_unequal() {
        // rptr.py SomePtr.rtyper_makekey keys ll_ptrtype by value, so two
        // differently-named resolved forward-reference pointers must land in
        // distinct rtyper repr-cache buckets. `LowLevelType`'s structural
        // `Eq` (lltype.py `__eq__`) resolves each forward reference
        // through `become()` before comparing `__dict__`.
        let a = fwd_ptr_to_named_struct("rpy_a");
        let b = fwd_ptr_to_named_struct("rpy_b");
        assert_ne!(a, b);
    }

    #[test]
    fn runtime_type_info_is_stable_across_lookups() {
        let first: *const LowLevelType = &*RUNTIME_TYPE_INFO;
        let second: *const LowLevelType = &*RUNTIME_TYPE_INFO;
        assert_eq!(first, second);
    }

    #[test]
    fn ptr_from_container_type_packs_struct_into_ptr_target_struct() {
        let s = Struct::_build(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let T = LowLevelType::Struct(Box::new(s));
        let p = Ptr::from_container_type(T).unwrap();
        assert!(matches!(p.TO, PtrTarget::Struct(_)));
    }

    #[test]
    fn ptr_from_container_type_rejects_primitive_types() {
        let err = Ptr::from_container_type(LowLevelType::Signed).unwrap_err();
        assert!(
            err.contains("can only point to a Container type"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn nullptr_of_runtime_type_info_is_null_ptr_to_opaque_target() {
        let p = nullptr(RUNTIME_TYPE_INFO.clone()).unwrap();
        assert!(matches!(p._TYPE.TO, PtrTarget::Opaque(_)));
        assert!(matches!(&p._obj0, PtrObj::Null));
    }

    #[test]
    fn nullptr_rejects_non_container_type() {
        let err = nullptr(LowLevelType::Float).unwrap_err();
        assert!(
            err.contains("can only point to a Container type"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn cast_pointer_identity_returns_same_pointer_value() {
        let s = Struct::_build(
            "vtable",
            vec![("super".into(), LowLevelType::Signed)],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let T = LowLevelType::Struct(Box::new(s));
        let p = malloc(T.clone(), None, MallocFlavor::Gc, true).unwrap();
        let ptr_T = Ptr::from_container_type(T).unwrap();
        let q = cast_pointer(&ptr_T, &p).unwrap();
        // Identity cast preserves both _identity (same allocation) and
        // _TYPE.
        assert_eq!(p._hashable_identity(), q._hashable_identity());
    }

    #[test]
    fn cast_pointer_downcast_walks_first_field_super_chain() {
        // Build a parent gc struct (rtti=true by `gc_rtti`) and a
        // sub-struct whose first field is `("super", parent)`. cast
        // from sub→parent should yield a pointer whose _TYPE matches
        // parent and which aliases the same allocation.
        let parent = Struct::gc_rtti("parent", vec![("typeptr".into(), LowLevelType::Signed)]);
        let parent_T = LowLevelType::Struct(Box::new(parent.clone()));
        let sub = Struct::gc_rtti(
            "sub",
            vec![
                ("super".into(), parent_T.clone()),
                ("data".into(), LowLevelType::Signed),
            ],
        );
        let sub_T = LowLevelType::Struct(Box::new(sub));
        let sub_ptr = malloc(sub_T, None, MallocFlavor::Gc, true).unwrap();

        let parent_ptr_T = Ptr::from_container_type(parent_T).unwrap();
        let cast = cast_pointer(&parent_ptr_T, &sub_ptr).unwrap();
        // The cast result's `_TYPE` is `Ptr(parent)`.
        let PtrTarget::Struct(s) = &cast._TYPE.TO else {
            panic!("cast result must be Ptr(Struct)");
        };
        assert_eq!(s._name, "parent");
    }

    #[test]
    fn cast_pointer_null_yields_null_of_target_type() {
        let parent = Struct::gc_rtti("parent_n", vec![]);
        let parent_T = LowLevelType::Struct(Box::new(parent));
        let parent_ptr_T = Ptr::from_container_type(parent_T.clone()).unwrap();
        let null = nullptr(parent_T).unwrap();
        let cast = cast_pointer(&parent_ptr_T, &null).unwrap();
        assert!(!cast.nonzero(), "null cast must remain null");
    }

    #[test]
    fn malloc_immortal_gc_struct_produces_live_struct_container() {
        let s = Struct::_build(
            "vtable",
            vec![("super".into(), LowLevelType::Signed)],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let T = LowLevelType::Struct(Box::new(s));
        let p = malloc(T, None, MallocFlavor::Gc, true).unwrap();
        let Ok(Some(_ptr_obj::Struct(inner))) = p._obj0_value() else {
            panic!("malloc(Struct, immortal=true) must produce Struct container");
        };
        assert_eq!(inner.TYPE._name, "vtable");
        assert!(inner._getattr("super", false).is_ok());
    }

    #[test]
    fn malloc_immortal_gc_opaque_allocates_opaque_container() {
        let T = RUNTIME_TYPE_INFO.clone();
        let p = malloc(T, None, MallocFlavor::Gc, true).unwrap();
        assert!(matches!(p._obj0_value(), Ok(Some(_ptr_obj::Opaque(_)))));
        assert!(p._solid);
    }

    /// `test_uninitialized_malloc` / `test_malloc_struct_with_ptr` of
    /// `test_lltype.py`: `initialization` selects which cells `malloc` fills.
    #[test]
    fn malloc_without_zero_leaves_primitives_uninitialized() {
        let array = LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed)));
        for initialization in [Initialization::Example, Initialization::Raw] {
            let allocate = std::panic::AssertUnwindSafe(|| array._allocate(initialization));
            assert!(std::panic::catch_unwind(allocate).is_err());
        }
        let raw_ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(Array::new(LowLevelType::Char)),
        }));
        let gc_ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Char)),
        }));
        let inner = LowLevelType::Struct(Box::new(Struct::new(
            "inner",
            vec![("y".into(), LowLevelType::Float)],
        )));
        let S = LowLevelType::Struct(Box::new(Struct::gc(
            "S",
            vec![
                ("x".into(), LowLevelType::Signed),
                ("v".into(), LowLevelType::Void),
                ("raw".into(), raw_ptr),
                ("gc".into(), gc_ptr),
                ("inner".into(), inner),
                (
                    "items".into(),
                    LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(
                        LowLevelType::Signed,
                        2,
                    ))),
                ),
            ],
        )));
        let read_inner = |p: &_ptr| match p.getattr("inner").unwrap() {
            LowLevelValue::InteriorPtr(inner) => inner.getattr("y"),
            other => panic!("expected an interior pointer, got {other:?}"),
        };
        let uninitialized = |value: Result<LowLevelValue, String>| {
            assert!(
                matches!(&value, Err(e) if e.starts_with("UninitializedMemoryAccess")),
                "{value:?}"
            );
        };

        let mut p = malloc(S.clone(), None, MallocFlavor::Gc, false).unwrap();
        uninitialized(p.getattr("x"));
        uninitialized(p.getattr("raw"));
        uninitialized(read_inner(&p));
        assert_eq!(p.getattr("v"), Ok(LowLevelValue::Void));
        assert!(matches!(p.getattr("gc"), Ok(LowLevelValue::Ptr(gc)) if !gc.nonzero()));
        p.setattr("x", LowLevelValue::Signed(3)).unwrap();
        assert_eq!(p.getattr("x"), Ok(LowLevelValue::Signed(3)));

        // `flavor='raw'` leaves a GC pointer uninitialized as well.
        let p = malloc(S.clone(), None, MallocFlavor::Raw, false).unwrap();
        uninitialized(p.getattr("gc"));

        let zeroed = malloc_with_kwds(S.clone(), None, MallocFlavor::Gc, false, true, true);
        for p in [
            zeroed.unwrap(),
            malloc(S, None, MallocFlavor::Gc, true).unwrap(),
        ] {
            assert_eq!(p.getattr("x"), Ok(LowLevelValue::Signed(0)));
            assert_eq!(read_inner(&p), Ok(LowLevelValue::Float(0)));
        }

        let A = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Char)));
        let mut a = malloc(A, Some(2), MallocFlavor::Gc, false).unwrap();
        a.setitem(1, LowLevelValue::Char('b')).unwrap();
        uninitialized(a.getitem(0));
        assert_eq!(a.getitem(1), Ok(LowLevelValue::Char('b')));
    }

    /// `track_allocation` of `malloc` and `free` drives `leakfinder.py`. The
    /// tracking covers the whole process, so the body runs in a process of
    /// its own, away from the concurrent tests.
    #[test]
    fn raw_malloc_is_tracked_until_freed() {
        const ALONE: &str = "MAJIT_TEST_LEAKFINDER_ALONE";
        if std::env::var_os(ALONE).is_none() {
            let thread = std::thread::current();
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", thread.name().unwrap(), "--nocapture"])
                .env(ALONE, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }
        let A = || LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed)));
        let new = || malloc(A(), Some(1), MallocFlavor::Raw, false).unwrap();
        assert!(leakfinder::start_tracking_allocations().is_none());
        let leaked = new();
        // A nested start hands the outer allocations back to its caller.
        let prev = leakfinder::start_tracking_allocations();
        // The tracking is not a thread's: another one may free.
        let freed = new();
        std::thread::scope(|scope| {
            scope.spawn(|| free(&freed, "raw", true).unwrap());
        });
        let untracked =
            malloc_with_kwds(A(), Some(1), MallocFlavor::Raw, false, false, false).unwrap();
        assert!(free(&untracked, "raw", true).is_err());
        free(&untracked, "raw", false).unwrap();
        // Two opaque wrappers of one container are equal, not identical.
        let hidden = |container: &_ptr| {
            let container = Some(Box::new(container._obj().unwrap()));
            let hidden = OpaqueType::new("hidden");
            _ptr_obj::Opaque(_opaque::from_parts(
                hidden, None, None, None, None, container, None, false,
            ))
        };
        let (remembered, other) = (hidden(&leaked), hidden(&leaked));
        leakfinder::remember_malloc(&remembered, 1);
        leakfinder::remember_free(&other).unwrap();
        assert!(leakfinder::remember_free(&other).is_err());
        assert!(leakfinder::stop_tracking_allocations(true, prev, leakfinder::gc_collect).is_ok());

        let mismatch =
            leakfinder::stop_tracking_allocations(true, None, leakfinder::gc_collect).unwrap_err();
        assert_eq!(mismatch.0.len(), 1);
        let (_, traceback) = &mismatch.0[0];
        assert!(!traceback.contains("remember_malloc"), "{traceback}");
        assert!(traceback.lines().count() > 8, "{traceback}");
        let report = mismatch.to_string();
        let shown = report
            .split_once("    ...\n")
            .expect("a shortened traceback")
            .1;
        assert_eq!(shown.lines().count(), 6 + 1, "{report}");
        assert!(report.starts_with("{\n\narray [ # ]:\n"), "{report}");
        free(&leaked, "raw", true).unwrap();

        // Any object is tracked by identity. `framedepth` selects the first
        // frame of the traceback.
        #[inline(never)]
        fn remember_at(x: &Arc<i64>, framedepth: usize) {
            leakfinder::remember_malloc(x, framedepth);
            // Not a tail call: the frame stays.
            std::hint::black_box(x);
        }
        let start = leakfinder::start_tracking_allocations;
        let x = Arc::new(1234);
        for (framedepth, shown) in [(1, true), (2, false)] {
            assert!(start().is_none());
            remember_at(&x, framedepth);
            let allocated =
                leakfinder::stop_tracking_allocations(false, None, leakfinder::gc_collect).unwrap();
            assert_eq!(allocated.len(), 1);
            let (_, traceback) = &allocated[&Arc::as_ptr(&x).addr()];
            assert_eq!(traceback.contains("remember_at"), shown, "{traceback}");
            assert!(traceback.contains("raw_malloc_is_tracked"), "{traceback}");
        }
        // The operations of a tracked object may use the tracker.
        struct Reentrant(Arc<i64>);
        impl Reentrant {
            fn track(&self) {
                leakfinder::remember_malloc(&self.0, 1);
                leakfinder::remember_free(&self.0).unwrap();
            }
        }
        impl Clone for Reentrant {
            fn clone(&self) -> Self {
                self.track();
                Reentrant(self.0.clone())
            }
        }
        impl Drop for Reentrant {
            fn drop(&mut self) {
                self.track();
            }
        }
        impl fmt::Display for Reentrant {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.track();
                f.write_str("reentrant")
            }
        }
        impl leakfinder::Tracked for Reentrant {
            fn id(&self) -> usize {
                self.track();
                std::ptr::from_ref(self).addr()
            }
            fn eq_object(&self, other: &dyn leakfinder::Tracked) -> bool {
                self.track();
                let other = (other as &dyn std::any::Any).downcast_ref::<Self>();
                other.is_some_and(|other| Arc::ptr_eq(&self.0, &other.0))
            }
        }
        assert!(start().is_none());
        let [one, same, other] = [&x, &x, &Arc::new(5)].map(|x| Reentrant(x.clone()));
        leakfinder::remember_malloc(&one, 1);
        assert_eq!(
            leakfinder::remember_free(&other).unwrap_err(),
            "KeyError: reentrant"
        );
        leakfinder::remember_free(&same).unwrap();
        drop((one, same, other));
        leakfinder::stop_tracking_allocations(true, None, leakfinder::gc_collect).unwrap();
        // `do_collection` runs until nothing is left, at most five times.
        for (freed_at, calls) in [(3, 3), (9, 5)] {
            assert!(start().is_none());
            remember_at(&x, 1);
            let mut seen = 0;
            let result = leakfinder::stop_tracking_allocations(true, None, || {
                seen += 1;
                if seen == freed_at {
                    leakfinder::remember_free(&x).unwrap();
                }
            });
            assert_eq!((seen, result.is_ok()), (calls, freed_at == calls));
        }
    }

    /// `__str__` of the containers, which a leak report shows.
    #[test]
    fn containers_have_their_string_form() {
        let array = |OF: LowLevelType, n: usize, values: &[LowLevelValue]| {
            let T = LowLevelType::Array(Box::new(Array::new(OF)));
            let mut a = malloc(T, Some(n), MallocFlavor::Raw, false).unwrap();
            for (i, value) in values.iter().enumerate() {
                a.setitem(i as i64, value.clone()).unwrap();
            }
            a
        };
        let signed: Vec<_> = (0..21).map(LowLevelValue::Signed).collect();
        let a = array(LowLevelType::Signed, 3, &signed[..2]);
        assert_eq!(a._obj().unwrap().to_string(), "array [ 0, 1, # ]");
        assert_eq!(a.to_string(), "* array [ 0, 1, # ]");
        let long = array(LowLevelType::Signed, 21, &signed);
        assert_eq!(
            long.to_string(),
            "* array [ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, (...), 16, 17, 18, 19, 20 ]"
        );
        let chars = ['a', '\'', '\n', '\\', '\u{e9}'].map(LowLevelValue::Char);
        assert_eq!(
            array(LowLevelType::Char, 5, &chars).to_string(),
            r#"* array [ 'a', "'", '\n', '\\', '\xe9' ]"#
        );
        let unichars = [0x61, 0xd800, 0x1f600].map(LowLevelValue::UniChar);
        assert_eq!(
            array(LowLevelType::UniChar, 3, &unichars).to_string(),
            r"* array [ u'a', u'\ud800', u'\U0001f600' ]"
        );
        let floats = [1.0, 0.1, 1e16, 1e-7].map(|x: f64| LowLevelValue::Float(x.to_bits()));
        assert_eq!(
            array(LowLevelType::Float, 4, &floats).to_string(),
            "* array [ 1.0, 0.1, 1e+16, 1e-07 ]"
        );
        // `r_singlefloat.__repr__` formats with `%s`.
        let singles = [0.1f32, 3.0, 1e-5, 1e11, 1e12, 1e16];
        let singles = singles.map(|x| LowLevelValue::SingleFloat(x.to_bits()));
        let text = [
            "0.10000000149",
            "3.0",
            "9.99999974738e-06",
            "99999997952.0",
            "999999995904.0",
            "1.00000002726e+16",
        ];
        let text = text.map(|x| format!("r_singlefloat({x})")).join(", ");
        assert_eq!(
            array(LowLevelType::SingleFloat, 6, &singles).to_string(),
            format!("* array [ {text} ]")
        );
        let unsigned = [LowLevelValue::Unsigned(7)];
        assert_eq!(
            array(LowLevelType::Unsigned, 1, &unsigned).to_string(),
            "* array [ 7L ]"
        );

        let ptr_a = LowLevelType::Ptr(Box::new(a._TYPE.clone()));
        let fields = [
            ("x", LowLevelType::Signed),
            ("p", ptr_a.clone()),
            ("y", LowLevelType::Bool),
        ];
        let fields = fields.map(|(name, T)| (name.to_string(), T)).to_vec();
        let S = LowLevelType::Struct(Box::new(Struct::new("S", fields)));
        let mut s = malloc(S.clone(), None, MallocFlavor::Raw, false).unwrap();
        s.setattr("y", LowLevelValue::Bool(true)).unwrap();
        assert_eq!(
            s.to_string(),
            "* struct S { x=<Uninitialized <Signed>>, p=..., y=True }"
        );
        assert_eq!(
            array(S, 1, &[]).to_string(),
            "* array [ S {x=<Uninitialized <Signed>>, p=..., y=<Uninitialized <Bool>>} ]"
        );
        let wide = (0..11).map(|i| (format!("f{i}"), LowLevelType::Void));
        let wide = LowLevelType::Struct(Box::new(Struct::new("W", wide.collect())));
        assert_eq!(
            malloc(wide, None, MallocFlavor::Raw, false)
                .unwrap()
                .to_string(),
            "* struct W { f0=None, f1=None, f2=None, f3=None, f4=None, (...), f10=None }"
        );
        let holder = array(ptr_a, 1, &[LowLevelValue::Ptr(Box::new(a.clone()))]);
        assert_eq!(holder.to_string(), "* array [ <* array [ 0, 1, # ]> ]");
        free(&a, "raw", true).unwrap();
        assert_eq!(a.to_string(), "* DEAD Array of Signed ");
        assert_eq!(holder.to_string(), "* array [ <* DEAD Array of Signed > ]");

        // `Array(*fields)` marks its item struct; the name does not.
        let x = || vec![("x".to_string(), LowLevelType::Signed)];
        let anonymous = Array::with_fields(GcKind::Raw, x());
        let named = Struct::new("<arrayitem>", x());
        let named = Array::new(LowLevelType::Struct(Box::new(named)));
        assert_ne!(anonymous, named);
        for (T, text, item) in [
            (&anonymous, "Array of { x: Signed } ", "{x=1}"),
            (
                &named,
                "Array of <arrayitem> { x: Signed } ",
                "<arrayitem> {x=1}",
            ),
        ] {
            assert_eq!(T.to_string(), text);
            let T = LowLevelType::Array(Box::new(T.clone()));
            let p = malloc(T, Some(1), MallocFlavor::Raw, false).unwrap();
            let _ptr_obj::Array(items) = p._obj().unwrap() else {
                panic!("an array");
            };
            let LowLevelValue::Struct(first) = items.getitem(0, UninitializedOk::False).unwrap()
            else {
                panic!("a struct item");
            };
            assert!(first._setattr("x", LowLevelValue::Signed(1)));
            assert_eq!(p.to_string(), format!("* array [ {item} ]"));
        }
        let pair =
            LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(LowLevelType::Signed, 2)));
        assert_eq!(
            array(pair, 1, &[]).to_string(),
            "* array [ array2 {item0=<Uninitialized <Signed>>, item1=<Uninitialized <Signed>>} ]"
        );

        // Interior views name their place in the parent.
        let numbers = array(LowLevelType::Signed, 3, &signed[..3]);
        assert_eq!(
            direct_arrayitems(&numbers).unwrap().to_string(),
            "* _subarray at 0 in Array of Signed "
        );
        assert_eq!(
            direct_fieldptr(&s, "x").unwrap().to_string(),
            "* _subarray at 'x' in Struct S { x, p, y }"
        );
        // A container outlives its parent: the pointer is dead.
        let inner = LowLevelType::Struct(Box::new(Struct::new("inner", x())));
        let outer = vec![
            ("first".to_string(), LowLevelType::Signed),
            ("sub".to_string(), inner),
        ];
        let outer = LowLevelType::Struct(Box::new(Struct::new("outer", outer)));
        let outer = malloc(outer, None, MallocFlavor::Raw, false).unwrap();
        let _ptr_obj::Struct(container) = outer._obj().unwrap() else {
            panic!("a struct");
        };
        let Ok(LowLevelValue::Struct(sub)) = container._getattr("sub", false) else {
            panic!("an inlined struct");
        };
        let sub = _ptr_obj::Struct(*sub)._as_ptr(true);
        assert_eq!(
            sub.to_string(),
            "* struct inner { x=<Uninitialized <Signed>> }"
        );
        drop((outer, container));
        assert_eq!(sub.to_string(), "* DEAD Struct inner { x }");
    }

    #[test]
    fn types_have_their_string_form() {
        let boxed = |T: Array| LowLevelType::Array(Box::new(T));
        let ptr =
            |T: LowLevelType| LowLevelType::Ptr(Box::new(Ptr::from_container_type(T).unwrap()));
        let hints = |names: &[&str]| {
            let hint = |name: &&str| (name.to_string(), ConstValue::Bool(true));
            names.iter().map(hint).collect::<Vec<_>>()
        };
        let chars = Array::with_hints(LowLevelType::Char, hints(&["nolength", "immutable"]));
        let void = Array::with_hints(LowLevelType::Char, hints(&["render_as_void"]));
        let list = ConstValue::List(Arc::new(vec![ConstValue::None]));
        let module_dict = crate::flowspace::model::ModuleDict::default();
        module_dict.set("x", ConstValue::Int(3));
        let string_repr = crate::flowspace::model::ReprConst::new_shared(
            crate::translator::rtyper::rstr::string_repr(),
        );
        let others = [
            ("render_as_void", ConstValue::Int(1)),
            ("a", ConstValue::Float(1.0f64.to_bits())),
            (
                "b",
                ConstValue::tuple(vec![ConstValue::byte_str("x"), list]),
            ),
            ("c", ConstValue::tuple(vec![ConstValue::UInt(2)])),
            ("d", ConstValue::ModuleDict(module_dict)),
            ("e", ConstValue::Repr(string_repr)),
        ];
        let others = others
            .map(|(name, value)| (name.to_string(), value))
            .to_vec();
        let others = Array::with_hints(LowLevelType::Char, others);
        let func = FuncType {
            args: vec![LowLevelType::Signed, ptr(boxed(chars.clone()))],
            result: LowLevelType::Void,
            _id: Default::default(),
        };
        let fixed = FixedSizeArray::new(LowLevelType::Float, 2);
        for (T, text) in [
            (
                boxed(chars),
                "Array of Char {'nolength': True, 'immutable': True} ",
            ),
            (boxed(void), "Array of void {'render_as_void': True} "),
            (
                boxed(others),
                "Array of void {'render_as_void': 1, 'a': 1.0, 'b': ('x', [None]), 'c': (2L,), 'd': {'x': 3}, 'e': <StringRepr * GcStruct rpy_string { hash, chars }>} ",
            ),
            (boxed(Array::gc(LowLevelType::Signed)), "GcArray of Signed "),
            (
                LowLevelType::Func(Box::new(func)),
                "Func ( Signed, * Array of Char {'nolength': True, 'immutable': True}  ) -> Void",
            ),
            (
                boxed(Array::new(LowLevelType::FixedSizeArray(Box::new(fixed)))),
                "Array of array2 { Float } ",
            ),
            (RUNTIME_TYPE_INFO.clone(), "RuntimeTypeInfo (opaque)"),
            (WEAKREF.clone(), "WeakRef"),
            (
                LowLevelType::Opaque(Box::new(OpaqueType::gc("WeakRef"))),
                "WeakRef (gcopaque)",
            ),
            (
                LowLevelType::ForwardReference(Box::new(ForwardReference::gc())),
                "GcForwardReference",
            ),
        ] {
            assert_eq!(T.to_string(), text);
        }
        // A type that reaches itself stops at `...`. The forward reference and
        // the type it becomes are two objects, and so are two equal types.
        let forward = || {
            let forward = ForwardReference::new();
            let this = LowLevelType::ForwardReference(Box::new(forward.clone()));
            (forward, this)
        };
        let nested = |levels: usize| {
            let (arrays, spaces) = ("Array of * ".repeat(levels - 1), " ".repeat(levels));
            format!("{arrays}Array of ...{spaces}")
        };
        let array = |T: &LowLevelType| boxed(Array::new(ptr(T.clone())));

        let (become_real, this) = forward();
        let real = array(&this);
        become_real.r#become(real.clone()).unwrap();
        assert_eq!(real.to_string(), nested(3));
        assert_eq!(this.to_string(), nested(2));

        let ((become_a, forward_a), (become_b, forward_b)) = (forward(), forward());
        let (a, b) = (array(&forward_b), array(&forward_a));
        become_a.r#become(a.clone()).unwrap();
        become_b.r#become(b.clone()).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.to_string(), nested(4));
        assert_eq!(forward_a.to_string(), nested(3));

        let (become_real, this) = forward();
        let (inner, other) = (array(&this), array(&this));
        become_real.r#become(array(&inner)).unwrap();
        assert_eq!(inner, other);
        assert_eq!(inner.to_string(), nested(3));
        assert_eq!(other.to_string(), nested(4));

        let func = |T: &LowLevelType| {
            LowLevelType::Func(Box::new(FuncType {
                args: vec![ptr(T.clone())],
                result: LowLevelType::Void,
                _id: Default::default(),
            }))
        };
        let (become_real, this) = forward();
        let real = func(&this);
        become_real.r#become(real.clone()).unwrap();
        let text = "Func ( * Func ( * ... ) -> Void ) -> Void";
        assert_eq!(real.to_string(), text);
        assert_eq!(this.to_string(), "Func ( * ... ) -> Void");
        let (become_real, this) = forward();
        let real = func(&this);
        become_real.r#become(array(&real)).unwrap();
        let other = func(&this);
        assert_eq!(real, other);
        assert_eq!(real.to_string(), "Func ( * Array of * ...  ) -> Void");
        assert_eq!(
            other.to_string(),
            "Func ( * Array of * Func ( * Array of ...  ) -> Void  ) -> Void"
        );
    }

    /// `_struct._getattr` and `_array.getitem` check the cell unless
    /// `uninitialized_ok`; `_array.__init__` checks the length.
    #[test]
    fn container_reads_check_uninitialized_cells() {
        let unread = |v: Result<LowLevelValue, String>| {
            assert!(
                matches!(&v, Err(e) if e.starts_with("UninitializedMemoryAccess")),
                "{v:?}"
            );
        };
        let sentinel =
            |v: Result<LowLevelValue, String>| matches!(v, Ok(LowLevelValue::Uninitialized(_)));
        let S = Struct::new("S", vec![("x".to_string(), LowLevelType::Signed)]);
        let S = LowLevelType::Struct(Box::new(S));
        let err = malloc(S.clone(), Some((1 << 30) + 1), MallocFlavor::Raw, false).unwrap_err();
        assert!(err.contains("non-varsize"), "{err}");
        let s = malloc(S, None, MallocFlavor::Raw, false).unwrap();
        let x = direct_fieldptr(&s, "x").unwrap();
        unread(x.getitem(0));
        let _ptr_obj::Subarray(x) = x._obj().unwrap() else {
            panic!("a subarray");
        };
        assert!(sentinel(x.getitem(0, UninitializedOk::False)));
        let p = s;
        let _ptr_obj::Struct(s) = p._obj().unwrap() else {
            panic!("a struct");
        };
        assert_eq!(
            s._getattr("x", false).unwrap_err(),
            "UninitializedMemoryAccess: <struct S { x=<Uninitialized <Signed>> }>.x"
        );
        let pair = FixedSizeArray::new(LowLevelType::Signed, 2);
        let pair = LowLevelType::FixedSizeArray(Box::new(pair));
        let pair = malloc(pair, None, MallocFlavor::Raw, false).unwrap();
        assert_eq!(
            pair.getitem(1).unwrap_err(),
            "UninitializedMemoryAccess: typeOf uninitialized value"
        );
        assert!(sentinel(s._getattr("x", true)));
        assert!(s._getattr("y", true).is_err());
        // `_expose` takes the type of the value first.
        let cell = s._getattr("x", true).unwrap();
        let expose = |value| p._expose(InteriorOffset::Field("x".to_string()), value);
        unread(expose(cell));
        let one = LowLevelValue::Signed(1);
        assert_eq!(expose(one.clone()), Ok(one));

        let chars = |hints| {
            let A = Array::with_hints(LowLevelType::Char, hints);
            let a = malloc(
                LowLevelType::Array(Box::new(A)),
                Some(1),
                MallocFlavor::Raw,
                false,
            )
            .unwrap();
            let _ptr_obj::Array(a) = a._obj().unwrap() else {
                panic!("an array");
            };
            a
        };
        let extra = "extra_item_after_alloc".to_string();
        let a = chars(vec![(extra, ConstValue::Bool(true))]);
        unread(a.getitem(0, UninitializedOk::False));
        assert!(sentinel(a.getitem(0, UninitializedOk::True)));
        assert!(a.getitem(1, UninitializedOk::True).is_err());
        assert!(sentinel(a.getitem(1, UninitializedOk::ExtraItem)));
        assert!(
            chars(vec![])
                .getitem(1, UninitializedOk::ExtraItem)
                .is_err()
        );

        let A = LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed)));
        let malloc = |n| malloc(A.clone(), n, MallocFlavor::Gc, false);
        assert_eq!(malloc(None).unwrap_err(), "array length must be an int");
        assert!(
            malloc(Some((1 << 30) + 1))
                .unwrap_err()
                .starts_with("MemoryError")
        );
    }

    #[test]
    fn malloc_rejects_non_container_type() {
        let err = malloc(LowLevelType::Signed, None, MallocFlavor::Gc, true).unwrap_err();
        assert!(err.contains("unmallocable type"), "unexpected error: {err}");
    }

    #[test]
    fn malloc_of_a_forward_reference_needs_the_real_type() {
        let forward = ForwardReference::gc();
        let T = LowLevelType::ForwardReference(Box::new(forward.clone()));
        let malloc_t = || malloc(T.clone(), None, MallocFlavor::Gc, false);
        let err = malloc_t().unwrap_err();
        assert!(err.contains("unmallocable type"), "unexpected error: {err}");
        let S = Struct::gc("S", vec![("x".into(), LowLevelType::Signed)]);
        let S = LowLevelType::Struct(Box::new(S));
        forward.r#become(S.clone()).expect("become");
        let p = malloc_t().expect("malloc of the resolved type");
        assert_eq!(p._TYPE, Ptr::from_container_type(S).unwrap());
    }

    #[test]
    fn malloc_varsize_struct_initialises_trailing_array_to_requested_length() {
        let s = Struct::_build(
            "S",
            vec![
                ("x".into(), LowLevelType::Signed),
                (
                    "items".into(),
                    LowLevelType::Array(Box::new(Array::new(LowLevelType::Char))),
                ),
            ],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            Some(3),
            MallocFlavor::Gc,
            true,
        )
        .unwrap();
        let Ok(Some(_ptr_obj::Struct(s))) = p._obj0_value() else {
            panic!("malloc should return a live Struct pointer");
        };
        let items_value = s
            ._getattr("items", false)
            .expect("varsize Struct must expose 'items' field");
        let LowLevelValue::Array(items) = items_value else {
            panic!("varsize array field should be initialised as an Array");
        };
        assert_eq!(items.getlength(), 3);
    }

    #[test]
    fn malloc_rejects_gc_flavor_non_immortal_on_non_gc_struct() {
        let s = Struct::_build(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
            GcKind::Raw,
            vec![],
            vec![],
            true,
        );
        let err = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Gc,
            false,
        )
        .unwrap_err();
        assert!(
            err.contains("gc flavor malloc of a non-GC"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn public_type_helpers_follow_upstream_names() {
        assert!(isCompatibleType(
            &LowLevelType::Signed,
            &LowLevelType::Signed
        ));
        assert!(!isCompatibleType(
            &LowLevelType::Signed,
            &LowLevelType::Bool
        ));

        let value = LowLevelValue::Signed(7);
        assert_eq!(
            enforce(&LowLevelType::Signed, value.clone()).unwrap(),
            value
        );
        assert!(enforce(&LowLevelType::Bool, LowLevelValue::Signed(7)).is_err());
    }

    #[test]
    fn normalizeptr_null_pointer_returns_none() {
        let T = LowLevelType::Struct(Box::new(Struct::new(
            "thing",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let p = nullptr(T).unwrap();
        assert!(normalizeptr(&p, true).unwrap().is_none());
    }

    /// `InstanceRepr._setup_repr` types the `super` field of an instance with
    /// a resolved `ForwardReference`; the walk to the largest containing
    /// structure goes through it as through the struct itself.
    #[test]
    fn normalizeptr_walks_through_a_forward_reference_header() {
        let nested = |name: &str, header: LowLevelType| {
            LowLevelType::Struct(Box::new(Struct::gc(name, vec![("super".into(), header)])))
        };
        let base = LowLevelType::Struct(Box::new(Struct::gc(
            "base",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let forward = ForwardReference::gc();
        forward.r#become(nested("middle", base.clone())).unwrap();
        let derived = nested("derived", LowLevelType::ForwardReference(Box::new(forward)));
        let p = malloc(derived.clone(), None, MallocFlavor::Gc, true).unwrap();
        let header = cast_pointer(&Ptr::from_container_type(base).unwrap(), &p).unwrap();
        let normalized = normalizeptr(&header, true).unwrap().unwrap();
        assert_eq!(normalized, p);
        assert_eq!(normalized._TYPE, Ptr::from_container_type(derived).unwrap());
    }

    #[test]
    fn free_top_level_surface_marks_raw_container_freed() {
        let s = Struct::new("thing", vec![("x".into(), LowLevelType::Signed)]);
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Raw,
            false,
        )
        .unwrap();
        free(&p, "raw", true).unwrap();
        assert!(p._was_freed().unwrap());
    }

    #[test]
    fn runtime_type_info_top_level_surface_returns_attached_rtti() {
        let s = Struct::gc_rtti("R", vec![("x".into(), LowLevelType::Signed)]);
        let T = LowLevelType::Struct(Box::new(s));
        let expected = getRuntimeTypeInfo(&T).unwrap();
        let p = malloc(T, None, MallocFlavor::Gc, true).unwrap();
        assert_eq!(runtime_type_info(&p).unwrap(), expected);
    }

    #[test]
    fn opaqueptr_mints_named_opaque_container_and_wraps_in_ptr() {
        let p = opaqueptr(RUNTIME_TYPE_INFO.clone(), "ExceptionFoo").unwrap();
        let Ok(Some(_ptr_obj::Opaque(inner))) = p._obj0_value() else {
            panic!("opaqueptr must produce an Opaque container");
        };
        assert_eq!(inner._name.as_deref(), Some("ExceptionFoo"));
        assert!(inner.about.is_none());
        assert_eq!(inner.TYPE.tag, "RuntimeTypeInfo");
        assert!(matches!(p._TYPE.TO, PtrTarget::Opaque(_)));
        assert!(p._solid);
    }

    #[test]
    fn opaqueptr_rejects_non_opaque_type() {
        let err = opaqueptr(LowLevelType::Signed, "x").unwrap_err();
        assert!(
            err.contains("opaqueptr() for OpaqueTypes only"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn signed_contains_address_offset_symbolic() {
        let offset = ConstValue::address_offset(
            crate::translator::rtyper::lltypesystem::llmemory::AddressOffset::ItemOffset(
                crate::translator::rtyper::lltypesystem::llmemory::ItemOffset {
                    TYPE: LowLevelType::Signed,
                    repeat: 1,
                },
            ),
        );
        assert!(LowLevelType::Signed.contains_value(&offset));
        assert!(!LowLevelType::Unsigned.contains_value(&offset));
    }

    #[test]
    fn gc_rtti_struct_has_runtime_type_info_opaque_named_after_struct() {
        let s = Struct::gc_rtti("ExceptionFoo", vec![("msg".into(), LowLevelType::Signed)]);
        let rtti = s
            ._runtime_type_info
            .as_ref()
            .expect("gc_rtti must attach _runtime_type_info");
        assert_eq!(rtti.TYPE.tag, "RuntimeTypeInfo");
        assert_eq!(rtti._name.as_deref(), Some("ExceptionFoo"));
        let Some(LowLevelType::Struct(about)) = rtti.about.as_ref() else {
            panic!("gc_rtti must record about=self on the opaque");
        };
        assert_eq!(about._name, "ExceptionFoo");
    }

    #[test]
    fn gc_struct_without_rtti_leaves_runtime_type_info_none() {
        let s = Struct::gc("PlainStruct", vec![("x".into(), LowLevelType::Signed)]);
        assert!(s._runtime_type_info.is_none());
    }

    #[test]
    fn get_runtime_type_info_returns_ptr_to_attached_opaque() {
        let s = Struct::gc_rtti("ExceptionBar", vec![("msg".into(), LowLevelType::Signed)]);
        let T = LowLevelType::Struct(Box::new(s));
        let p = getRuntimeTypeInfo(&T).unwrap();
        assert!(matches!(p._TYPE.TO, PtrTarget::Opaque(_)));
        let Ok(Some(_ptr_obj::Opaque(inner))) = p._obj0_value() else {
            panic!("getRuntimeTypeInfo must produce an Opaque container");
        };
        assert_eq!(inner._name.as_deref(), Some("ExceptionBar"));
    }

    #[test]
    fn get_runtime_type_info_errors_when_struct_lacks_rtti() {
        let s = Struct::gc("NoRttiStruct", vec![("x".into(), LowLevelType::Signed)]);
        let err = getRuntimeTypeInfo(&LowLevelType::Struct(Box::new(s))).unwrap_err();
        assert!(
            err.contains("no attached runtime type info"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn get_runtime_type_info_rejects_raw_structs() {
        let s = Struct::new("RawStruct", vec![("x".into(), LowLevelType::Signed)]);
        let err = getRuntimeTypeInfo(&LowLevelType::Struct(Box::new(s))).unwrap_err();
        assert!(
            err.contains("expected a RttiStruct"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn get_runtime_type_info_errors_on_non_struct_type() {
        let err = getRuntimeTypeInfo(&LowLevelType::Signed).unwrap_err();
        assert!(
            err.contains("expected a RttiStruct"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn attach_runtime_type_info_returns_same_opaque_as_get() {
        let s = Struct::gc_rtti("AttachedStruct", vec![("x".into(), LowLevelType::Signed)]);
        let T = LowLevelType::Struct(Box::new(s));
        let from_attach = attachRuntimeTypeInfo(&T).unwrap();
        let from_get = getRuntimeTypeInfo(&T).unwrap();
        let (Ok(Some(_ptr_obj::Opaque(a))), Ok(Some(_ptr_obj::Opaque(b)))) =
            (from_attach._obj0_value(), from_get._obj0_value())
        else {
            panic!("both helpers must produce Opaque containers");
        };
        assert_eq!(a.identity(), b.identity());
        assert_eq!(a._name, b._name);
    }

    #[test]
    fn attach_runtime_type_info_errors_when_gc_struct_lacks_rtti() {
        let s = Struct::gc("AttachedStruct", vec![("x".into(), LowLevelType::Signed)]);
        let T = LowLevelType::Struct(Box::new(s));
        let err = attachRuntimeTypeInfo(&T).unwrap_err();
        assert!(
            err.contains("must have been built with the rtti=True argument"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn attach_runtime_type_info_with_ptrs_stores_query_and_destructor() {
        let mut T = LowLevelType::Struct(Box::new(Struct::gc_rtti(
            "AttachedStruct",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let self_ptr_t = Ptr::from_container_type(T.clone()).unwrap();
        let rtti_ptr_t = Ptr::from_container_type(RUNTIME_TYPE_INFO.clone()).unwrap();
        let query = functionptr(
            FuncType {
                args: vec![LowLevelType::Ptr(Box::new(self_ptr_t.clone()))],
                result: LowLevelType::Ptr(Box::new(rtti_ptr_t)),
                _id: Default::default(),
            },
            "query",
            None,
            Some("<query>".to_string()),
        );
        let destr = functionptr(
            FuncType {
                args: vec![LowLevelType::Ptr(Box::new(self_ptr_t))],
                result: LowLevelType::Void,
                _id: Default::default(),
            },
            "destr",
            None,
            Some("<destr>".to_string()),
        );
        let attached =
            attachRuntimeTypeInfo_with_ptrs(&mut T, Some(query.clone()), Some(destr.clone()))
                .unwrap();
        let LowLevelType::Struct(struct_t) = &T else {
            panic!("attachRuntimeTypeInfo_with_ptrs must keep T as a struct");
        };
        let rtti = struct_t
            ._runtime_type_info
            .as_ref()
            .expect("rtti opaque must still be present");
        assert_eq!(
            rtti.query_funcptr
                .lock()
                .as_ref()
                .map(|ptr| ptr._hashable_identity()),
            Some(query._hashable_identity())
        );
        assert_eq!(
            rtti.destructor_funcptr
                .lock()
                .as_ref()
                .map(|ptr| ptr._hashable_identity()),
            Some(destr._hashable_identity())
        );
        let Ok(Some(_ptr_obj::Opaque(attached_rtti))) = attached._obj0_value() else {
            panic!("attachRuntimeTypeInfo_with_ptrs must return the RTTI opaque pointer");
        };
        assert!(attached_rtti.query_funcptr.lock().is_some());
        assert!(attached_rtti.destructor_funcptr.lock().is_some());
    }

    #[test]
    fn functionptr_keeps_graph_on_funcobj() {
        let start = Rc::new(RefCell::new(Block::new(vec![])));
        let ret = typed_var(LowLevelType::Void);
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "f",
            start,
            Hlvalue::Variable(ret),
        )));
        let ptr = getfunctionptr(&graph, _getconcretetype).unwrap();
        let funcobj = ptr._obj().unwrap();
        let _ptr_obj::Func(funcobj) = funcobj else {
            panic!("functionptr must expose a function object");
        };
        assert_eq!(funcobj.graph, Some(GraphKey::of(&graph).as_usize()));
        assert!(
            Rc::ptr_eq(&funcobj.graph_ref().expect("owned graph"), &graph),
            "functionptr stores an owning GraphRef"
        );
    }

    #[test]
    fn funcptr_owns_graph_after_local_graph_owner_is_dropped() {
        // `_func` stores `self.graph = graph` (`lltype.py _func`). A
        // funcptr whose translator/graph owner has been dropped still
        // yields the graph via `graph_ref()`.
        let ptr = {
            let start = Rc::new(RefCell::new(Block::new(vec![])));
            let ret = typed_var(LowLevelType::Void);
            let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
                "owned_after_drop",
                start,
                Hlvalue::Variable(ret),
            )));
            getfunctionptr(&graph, _getconcretetype).unwrap()
        };
        let funcobj = ptr._obj().unwrap();
        let _ptr_obj::Func(funcobj) = funcobj else {
            panic!("functionptr must expose a function object");
        };
        let graph = funcobj
            .graph_ref()
            .expect("funcptr must own the graph after the local GraphRef is dropped");
        assert_eq!(graph.borrow().name, "owned_after_drop");
    }

    fn void_funcptr_with_graph(name: &str) -> _ptr {
        let start = Rc::new(RefCell::new(Block::new(vec![])));
        let ret = typed_var(LowLevelType::Void);
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            name,
            start,
            Hlvalue::Variable(ret),
        )));
        getfunctionptr(&graph, _getconcretetype).unwrap()
    }

    #[test]
    fn funcptr_owned_graph_drop_on_other_thread_leaks() {
        let ptr = void_funcptr_with_graph("cross_thread_drop");
        let join = std::thread::spawn(move || drop(ptr)).join();
        assert!(
            join.is_ok(),
            "dropping a funcptr on another thread must leak, not crash"
        );
    }

    #[test]
    fn funcptr_owned_graph_ref_on_other_thread_panics() {
        let ptr = void_funcptr_with_graph("cross_thread_graph_ref");
        let funcobj = ptr._obj().unwrap();
        let _ptr_obj::Func(funcobj) = funcobj else {
            panic!("functionptr must expose a function object");
        };
        let join = std::thread::spawn(move || {
            let _ = funcobj.graph_ref();
        })
        .join();
        assert!(join.is_err(), "graph_ref on another thread must panic");
    }

    #[test]
    fn funcptr_owned_graph_same_thread_clone_graph_ref_drop() {
        let ptr = void_funcptr_with_graph("same_thread");
        let cloned = ptr.clone();
        let funcobj = ptr._obj().unwrap();
        let _ptr_obj::Func(funcobj) = funcobj else {
            panic!("functionptr must expose a function object");
        };
        let graph = funcobj.graph_ref().expect("same-thread graph_ref");
        assert_eq!(graph.borrow().name, "same_thread");
        drop(cloned);
        drop(ptr);
    }

    #[test]
    fn getfunctionptr_calls_getconcretetype_for_args_and_result() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static CALLS: AtomicUsize = AtomicUsize::new(0);

        fn counting_getconcretetype(v: &Hlvalue) -> Result<ConcretetypePlaceholder, TyperError> {
            let _ = v;
            CALLS.fetch_add(1, Ordering::Relaxed);
            Ok(LowLevelType::Void)
        }

        let a0 = typed_var(LowLevelType::Signed);
        let a1 = typed_var(LowLevelType::Bool);
        let ret = typed_var(LowLevelType::Void);
        let start = Rc::new(RefCell::new(Block::new(vec![
            Hlvalue::Variable(a0),
            Hlvalue::Variable(a1),
        ])));
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "f",
            start,
            Hlvalue::Variable(ret),
        )));
        CALLS.store(0, Ordering::Relaxed);

        let _ = getfunctionptr(&graph, counting_getconcretetype).unwrap();

        assert_eq!(CALLS.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn getfunctionptr_rejects_missing_concretetype_instead_of_void_fallback() {
        let arg = Hlvalue::Variable(crate::flowspace::model::Variable::new());
        let start = Rc::new(RefCell::new(Block::new(vec![arg])));
        let graph = Rc::new(RefCell::new(FunctionGraph::new("f", start)));

        assert!(getfunctionptr(&graph, _getconcretetype).is_err());
    }

    #[test]
    fn getfunctionptr_copies_llfnobjattrs_from_graph_func() {
        let start = Rc::new(RefCell::new(Block::new(vec![])));
        let ret = typed_var(LowLevelType::Void);
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "graph_name",
            start,
            Hlvalue::Variable(ret),
        )));
        let mut func = GraphFunc::new(
            "py_func",
            Constant::new(ConstValue::Dict(std::sync::Arc::new(
                indexmap::IndexMap::new(),
            ))),
        );
        func._llfnobjattrs_
            .insert("_name".to_string(), ConstValue::byte_str("forced_name"));
        func._llfnobjattrs_.insert(
            "_callable".to_string(),
            ConstValue::byte_str("forced_callable"),
        );
        func._llfnobjattrs_
            .insert("extra".to_string(), ConstValue::Int(7));
        graph.borrow_mut().func = Some(func);

        let ptr = getfunctionptr(&graph, _getconcretetype).unwrap();
        let _ptr_obj::Func(funcobj) = ptr._obj().unwrap() else {
            panic!("functionptr must expose a function object");
        };
        assert_eq!(funcobj._name, "forced_name");
        assert_eq!(funcobj._callable.as_deref(), Some("forced_callable"));
        assert_eq!(funcobj.attrs.get("extra"), Some(&ConstValue::Int(7)));
    }

    #[test]
    fn func_getid_is_stable_across_clones() {
        let with_callable = functionptr(
            FuncType {
                args: vec![],
                result: LowLevelType::Void,
                _id: Default::default(),
            },
            "f",
            None,
            Some("f".to_string()),
        );
        let callable_id = with_callable._cast_to_int(false).expect("callable id");
        assert_eq!(
            callable_id,
            with_callable
                .clone()
                ._cast_to_int(false)
                .expect("callable id clone")
        );

        let no_callable = functionptr(
            FuncType {
                args: vec![],
                result: LowLevelType::Void,
                _id: Default::default(),
            },
            "g",
            None,
            None::<String>,
        );
        let none_id = no_callable._cast_to_int(false).expect("no-callable id");
        assert_eq!(
            none_id,
            no_callable
                .clone()
                ._cast_to_int(false)
                .expect("no-callable id clone")
        );

        let other = functionptr(
            FuncType {
                args: vec![],
                result: LowLevelType::Void,
                _id: Default::default(),
            },
            "h",
            None,
            None::<String>,
        );
        let other_id = other._cast_to_int(false).expect("other no-callable id");
        assert_ne!(none_id, other_id);
    }

    #[test]
    fn rebuilt_funcptr_shares_callable_id() {
        let ft = FuncType {
            args: vec![],
            result: LowLevelType::Void,
            _id: Default::default(),
        };
        let p1 = functionptr(ft.clone(), "f", None, Some("f".to_string()));
        let _ptr_obj::Func(func) = p1._obj().unwrap() else {
            panic!("functionptr must expose a function object");
        };
        let p2 = functionptr(ft, "f", None, func._callable.clone());
        assert_eq!(
            p1._cast_to_int(false).expect("p1 id"),
            p2._cast_to_int(false).expect("p2 id"),
        );
    }

    #[test]
    fn lowleveltype_primitive_contains_value_matches_upstream_enforce() {
        use crate::flowspace::model::ConstValue;

        // RPython `LowLevelType._contains_value` (`lltype.py`):
        // Void admits any value as a valid constant. Non-Void primitives
        // still dispatch through isCompatibleType.
        assert!(LowLevelType::Void.contains_value(&ConstValue::None));
        assert!(LowLevelType::Void.contains_value(&ConstValue::Bool(true)));
        assert!(LowLevelType::Void.contains_value(&ConstValue::Int(7)));

        // RPython `Bool` Primitive accepts bools.
        assert!(LowLevelType::Bool.contains_value(&ConstValue::Bool(false)));
        assert!(LowLevelType::Bool.contains_value(&ConstValue::Bool(true)));
        assert!(!LowLevelType::Bool.contains_value(&ConstValue::Int(0)));

        // RPython `Signed` / `SignedLongLong` accept Python `int`
        // (`typeOf(42) == Signed`; `SignedLongLong is Signed` on 64-bit).
        // `Unsigned` / `UnsignedLongLong` accept `r_uint`
        // (`typeOf(r_uint(42)) == Unsigned`).
        assert!(LowLevelType::Signed.contains_value(&ConstValue::Int(42)));
        assert!(LowLevelType::Unsigned.contains_value(&ConstValue::UInt(42)));
        assert!(!LowLevelType::Unsigned.contains_value(&ConstValue::Int(42)));
        assert!(LowLevelType::UnsignedLongLong.contains_value(&ConstValue::UInt(42)));
        assert!(LowLevelType::SignedLongLong.contains_value(&ConstValue::Int(42)));
        assert!(!LowLevelType::SignedLongLong.contains_value(&ConstValue::UInt(42)));
        assert!(LowLevelType::SignedLongLongLong.contains_value(&ConstValue::Int128(i128::MIN)));
        assert!(LowLevelType::UnsignedLongLongLong.contains_value(&ConstValue::UInt128(u128::MAX)));
        assert!(!LowLevelType::UnsignedLongLongLong.contains_value(&ConstValue::UInt(1)));
        assert!(!LowLevelType::SignedLongLongLong.contains_value(&ConstValue::UInt128(u128::MAX)));
        assert!(!LowLevelType::UnsignedLongLongLong.contains_value(&ConstValue::Int128(i128::MIN)));
        assert!(!LowLevelType::SignedLongLongLong.contains_value(&ConstValue::Int(1)));
        assert!(LowLevelType::SignedLongLongLong.contains_value(&ConstValue::Int128(1)));
        assert!(!LowLevelType::UnsignedLongLongLong.contains_value(&ConstValue::Int(1)));
        assert!(!LowLevelType::Signed.contains_value(&ConstValue::Bool(true)));

        // `typeOf(float) == Float`, `r_singlefloat._TYPE == SingleFloat`,
        // `typeOf(r_longfloat) == LongFloat`.
        assert!(LowLevelType::Float.contains_value(&ConstValue::Float(0)));
        assert!(LowLevelType::SingleFloat.contains_value(&ConstValue::SingleFloat(0)));
        assert!(LowLevelType::LongFloat.contains_value(&ConstValue::LongFloat(0)));
        assert!(!LowLevelType::SingleFloat.contains_value(&ConstValue::Float(0)));
        assert!(!LowLevelType::LongFloat.contains_value(&ConstValue::Float(0)));
        assert!(!LowLevelType::Float.contains_value(&ConstValue::Int(0)));
    }

    #[test]
    fn signedlonglonglong_contains_value_admits_int128_only() {
        use crate::flowspace::model::ConstValue;

        // `lltype.py` `_contains_value` / `typeOf`: Python `int` is `Signed`.
        assert!(!LowLevelType::SignedLongLongLong.contains_value(&ConstValue::Int(1)));
        assert!(LowLevelType::SignedLongLongLong.contains_value(&ConstValue::Int128(1)));
    }

    #[test]
    fn lowleveltype_char_unichar_contains_value_enforces_type_and_single_char_length() {
        use crate::flowspace::model::ConstValue;
        assert!(LowLevelType::Char.contains_value(&ConstValue::byte_str(b"a")));
        assert!(!LowLevelType::Char.contains_value(&ConstValue::byte_str(b"ab")));
        assert!(!LowLevelType::Char.contains_value(&ConstValue::byte_str(b"")));
        assert!(!LowLevelType::Char.contains_value(&ConstValue::uni_str("a")));

        assert!(LowLevelType::UniChar.contains_value(&ConstValue::uni_str("a")));
        assert!(LowLevelType::UniChar.contains_value(&ConstValue::uni_str("π")));
        assert!(LowLevelType::UniChar.contains_value(&ConstValue::UniChar(0xD800)));
        assert!(!LowLevelType::UniChar.contains_value(&ConstValue::uni_str("πi")));
        assert!(!LowLevelType::UniChar.contains_value(&ConstValue::uni_str("")));
        assert!(!LowLevelType::UniChar.contains_value(&ConstValue::byte_str(b"a")));

        // Non-string variants stay rejected.
        assert!(!LowLevelType::Char.contains_value(&ConstValue::Int(0)));
        assert!(!LowLevelType::UniChar.contains_value(&ConstValue::Bool(false)));
    }

    #[test]
    fn lowleveltype_placeholder_value_is_universally_accepted() {
        use crate::flowspace::model::ConstValue;

        // Placeholder sentinel (`description.NODEFAULT` upstream) must
        // pass `_contains_value` so the normalizecalls rewrite branch
        // can stash it as a transient row-level padding without
        // tripping convert_const validation. See rmodel.rs's
        // inputconst port for the load-bearing use.
        for lltype in [
            LowLevelType::Void,
            LowLevelType::Bool,
            LowLevelType::Signed,
            LowLevelType::Float,
            LowLevelType::Char,
            LowLevelType::UniChar,
            LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::Func(FuncType {
                    args: vec![],
                    result: LowLevelType::Void,
                    _id: Default::default(),
                }),
            })),
        ] {
            assert!(
                lltype.contains_value(&ConstValue::Placeholder),
                "Placeholder must be universally acceptable (lltype={lltype:?})"
            );
        }
    }

    #[test]
    fn lowleveltype_primitive_short_name_matches_upstream_class_name() {
        // rmodel.py `<%s %s>` formatter and rmodel.py
        // `compact_repr` both consume `lowleveltype._short_name()`
        // (Primitive) or `lowleveltype.__name__` (Ptr). Lock in the
        // upstream strings.
        assert_eq!(LowLevelType::Void.short_name(), "Void");
        assert_eq!(LowLevelType::Bool.short_name(), "Bool");
        assert_eq!(LowLevelType::Signed.short_name(), "Signed");
        assert_eq!(LowLevelType::Unsigned.short_name(), "Unsigned");
        assert_eq!(LowLevelType::SignedLongLong.short_name(), "SignedLongLong");
        assert_eq!(
            LowLevelType::UnsignedLongLong.short_name(),
            "UnsignedLongLong"
        );
        assert_eq!(LowLevelType::Float.short_name(), "Float");
        assert_eq!(LowLevelType::SingleFloat.short_name(), "SingleFloat");
        assert_eq!(LowLevelType::LongFloat.short_name(), "LongFloat");
        assert_eq!(LowLevelType::Char.short_name(), "Char");
        assert_eq!(LowLevelType::UniChar.short_name(), "UniChar");
        assert_eq!(LowLevelType::Address.short_name(), "Address");
    }

    #[test]
    fn lowleveltype_address_is_primitive_atomic_and_equal_to_self() {
        // rpython/rtyper/lltypesystem/llmemory.py:650 —
        // `Address = lltype.Primitive("Address", NULL)`. Address must
        // behave as an atomic primitive (is_primitive / _is_atomic) and
        // its default value is the NULL sentinel.
        assert!(LowLevelType::Address.is_primitive());
        assert!(LowLevelType::Address._is_atomic());
        assert_eq!(LowLevelType::Address, LowLevelType::Address);
        assert_ne!(LowLevelType::Address, LowLevelType::Signed);
    }

    #[test]
    fn lowleveltype_address_defl_returns_null_sentinel() {
        // upstream `NULL = fakeaddress(None)`; `Address._defl()` returns
        // NULL. Pyre models the NULL sentinel as `_address::Null` until
        // richer fakeaddress bodies land.
        match LowLevelType::Address._defl() {
            LowLevelValue::Address(_address::Null) => {}
            other => panic!("expected NULL address, got {other:?}"),
        }
    }

    #[test]
    fn typeof_value_address_round_trips_to_address_lowleveltype() {
        let v = LowLevelValue::Address(_address::Null);
        assert_eq!(typeOf_value(&v), LowLevelType::Address);
    }

    #[test]
    fn lowleveltype_address_contains_value_accepts_fakeaddress_constants() {
        use crate::flowspace::model::ConstValue;
        assert!(!LowLevelType::Address.contains_value(&ConstValue::Int(0)));
        assert!(!LowLevelType::Address.contains_value(&ConstValue::None));
        assert!(
            LowLevelType::Address.contains_value(&ConstValue::LLAddress(_address::Null)),
            "Address must accept llmemory.NULL fakeaddress"
        );
        assert!(LowLevelType::Address.contains_value(&ConstValue::Placeholder));
    }

    #[test]
    fn lowleveltype_ptr_short_name_follows_upstream_prefix() {
        // upstream `Ptr._short_name` (`lltype.py`):
        // `'Ptr %s' % self.TO._short_name()`. Note this is distinct
        // from `Ptr.__str__` which uses `"* %s"` prefix.
        let ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Func(FuncType {
                args: vec![LowLevelType::Void, LowLevelType::Void],
                result: LowLevelType::Void,
                _id: Default::default(),
            }),
        }));
        assert_eq!(ptr.short_name(), "Ptr Func(Void, Void)->Void");
    }

    #[test]
    fn lowleveltype_module_constants_match_variant_singletons() {
        // `VOID` / `BOOL` / `SIGNED` / `FLOAT` / `CHAR` / `UNICHAR` are
        // the pyre re-exports of upstream's `lltype.Void` / `lltype.Bool`
        // / ... (which are instance singletons). Lock the identity so
        // downstream `use lltype::{Void, Bool, ...}` imports see a
        // stable match source.
        assert_eq!(VOID, LowLevelType::Void);
        assert_eq!(BOOL, LowLevelType::Bool);
        assert_eq!(SIGNED, LowLevelType::Signed);
        assert_eq!(FLOAT, LowLevelType::Float);
        assert_eq!(CHAR, LowLevelType::Char);
        assert_eq!(UNICHAR, LowLevelType::UniChar);
    }

    #[test]
    fn delayed_pointer_raises_on_obj_access() {
        let ptr = _ptr::new(
            Ptr {
                TO: PtrTarget::Func(FuncType {
                    args: vec![],
                    result: LowLevelType::Void,
                    _id: Default::default(),
                }),
            },
            Err(DelayedPointer),
        );
        assert_eq!(ptr._obj(), Err(DelayedPointer));
    }

    #[test]
    fn delayed_pointer_equality_requires_same_ptr_instance() {
        let delayed1 = _ptr::new(
            Ptr {
                TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
            },
            Err(DelayedPointer),
        );
        let delayed2 = _ptr::new(delayed1._TYPE.clone(), Err(DelayedPointer));
        assert!(delayed1 == delayed1);
        assert!(delayed1 != delayed2);

        // The pointer on the right is not read after a delayed one.
        let S = LowLevelType::from(delayed1._TYPE.TO.clone());
        let freed = malloc(S, None, MallocFlavor::Raw, true).unwrap();
        free(&freed, "raw", true).unwrap();
        assert_eq!(delayed1._try_eq(&freed), Ok(false));
        assert!(freed._try_eq(&delayed1).is_err());
        let address = |p: &_ptr| _address::Fake(Box::new(p.clone()));
        assert_eq!(address(&delayed1)._try_eq(&address(&freed)), Ok(false));
        assert!(address(&freed)._try_eq(&address(&delayed1)).is_err());
    }

    #[test]
    #[should_panic(expected = "comparing")]
    fn ptr_equality_rejects_different_pointer_types() {
        let left = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        let right = Ptr {
            TO: PtrTarget::Struct(Struct::new("T", vec![("y".into(), LowLevelType::Signed)])),
        }
        ._example();
        let _ = left == right;
    }

    #[test]
    fn ptr_needsgc_tracks_target_gckind() {
        let raw_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        assert!(!raw_ptr._needsgc());

        let gc_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        assert!(gc_ptr._needsgc());
    }

    #[test]
    fn gc_ptr_identityhash_tracks_underlying_object_identity() {
        let ptr1 = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        // Independently built `_ptr` wrapper for the same container (different
        // `_identity` counter). `identityhash` hashes `normalizeptr(p)._obj`,
        // so the wrappers hash equal (`lltype.py _identityhash`).
        let ptr2 = _ptr::new_with_solid(ptr1._TYPE.clone(), ptr1._obj0_value(), ptr1._solid);
        assert_ne!(ptr1._hashable_identity(), ptr2._hashable_identity());
        let ptr3 = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        assert_eq!(identityhash(&ptr1), identityhash(&ptr2));
        assert_ne!(identityhash(&ptr1), identityhash(&ptr3));
    }

    #[test]
    #[should_panic(expected = "left: Raw")]
    fn raw_ptr_identityhash_rejects_non_gc_pointer() {
        let ptr = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        let _ = identityhash(&ptr);
    }

    #[test]
    fn ptr_same_obj_requires_same_underlying_object() {
        let ptr1 = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        let ptr2 = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        assert!(!ptr1._same_obj(&ptr2).unwrap());
        assert!(ptr1._same_obj(&ptr1).unwrap());
    }

    #[test]
    fn interior_ptr_same_obj_compares_current_target_object() {
        let iptr1 = _interior_ptr {
            _T: LowLevelType::Signed,
            _parent: LowLevelValue::Struct(Box::new(
                Struct::new("S", vec![("x".into(), LowLevelType::Signed)])._container_example(),
            )),
            _offsets: vec![InteriorOffset::Field("x".into())],
        };
        let iptr2 = iptr1.clone();
        assert!(iptr1._same_obj(&iptr2));
    }

    /// As on PyPy 2.7: `_interior_ptr` has no `_TYPE`, which `__eq__` and
    /// `typeOf` need, and a copy of the value is the same object.
    #[test]
    fn interior_ptr_has_no_type_and_keeps_its_identity() {
        use crate::flowspace::model::Constant;
        let inner = LowLevelType::Struct(Box::new(Struct::new(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let outer = LowLevelType::Struct(Box::new(Struct::gc("T", vec![("s".into(), inner)])));
        let mut p = malloc(outer, None, MallocFlavor::Gc, false).unwrap();
        let value = p.getattr("s").unwrap();
        let other = p.getattr("s").unwrap();
        let (LowLevelValue::InteriorPtr(a), LowLevelValue::InteriorPtr(b)) = (&value, &other)
        else {
            panic!("expected interior pointers, got {value:?} and {other:?}");
        };
        for right in [a, b] {
            let raised = a._try_eq(right).unwrap_err();
            assert!(raised.starts_with("AttributeError: "), "{raised}");
            assert!(
                raised.ends_with(" instance has no field '_TYPE'"),
                "{raised}"
            );
        }
        let raised = "TypeError: typeOf('_interior_ptr' object)";
        assert_eq!(try_typeOf_value(&value), Err(raised.to_string()));
        assert_eq!(p.setattr("s", value.clone()), Err(raised.to_string()));

        let constant = |v: &LowLevelValue| Constant::new(v.to_constvalue().unwrap());
        assert!(typeOf_const(&constant(&value).value).is_err());
        assert_eq!(constant(&value), constant(&value.clone()));
        assert_ne!(constant(&value), constant(&other));
    }

    /// `_abstract_ptr.__len__`, `__setitem__` and `__getattr__`, and what
    /// `_interior_ptr` raises without a parent.
    #[test]
    fn pointer_item_access_follows_the_type_of_the_array() {
        let array = |t: Array| LowLevelType::Array(Box::new(t));
        let alloc = |t: LowLevelType, n: usize| {
            malloc(t, Some(n), MallocFlavor::Raw, true).expect("malloc")
        };

        let nolength = vec![("nolength".to_string(), ConstValue::Bool(true))];
        let nolength = array(Array::with_hints(LowLevelType::Char, nolength));
        let chars = alloc(nolength.clone(), 2);
        let raised = chars.len().unwrap_err();
        assert!(raised.ends_with("no length attribute"), "{raised}");

        let S = LowLevelType::Struct(Box::new(Struct::new(
            "S",
            vec![("a".into(), nolength.clone())],
        )));
        let Ok(_ptr_obj::Struct(s)) = alloc(S, 1)._obj() else {
            panic!("the container is a struct");
        };
        let interior = _interior_ptr {
            _T: nolength,
            _parent: LowLevelValue::Struct(Box::new(s)),
            _offsets: vec![InteriorOffset::Field("a".into())],
        };
        let raised = interior.len().unwrap_err();
        assert!(raised.ends_with("no length attribute"), "{raised}");
        let raised = interior.getattr("zz").unwrap_err();
        assert!(
            raised.ends_with(" instance has no field \"zz\""),
            "{raised}"
        );

        let item = LowLevelType::Struct(Box::new(Struct::new(
            "I",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let mut structs = alloc(array(Array::new(item)), 2);
        for value in [structs.getitem(1).unwrap(), LowLevelValue::Signed(1)] {
            let raised = structs.setitem(0, value).unwrap_err();
            assert!(raised.contains("cannot directly assign"), "{raised}");
        }

        let mut voids = alloc(array(Array::new(rffi::VOIDP.clone())), 1);
        let null = nullptr(array(Array::gc(LowLevelType::Signed))).unwrap();
        voids
            .setitem(0, LowLevelValue::Ptr(Box::new(null)))
            .unwrap();
        let LowLevelValue::Ptr(stored) = voids.getitem(0).unwrap() else {
            panic!("the item is a pointer");
        };
        assert!(!stored.nonzero());
        assert_eq!(LowLevelType::from(stored._TYPE), *rffi::VOIDP);
        let raised = voids.setitem(0, LowLevelValue::Signed(5)).unwrap_err();
        assert!(raised.contains(" items:\nexpect "), "{raised}");

        let orphan = _interior_ptr {
            _T: interior._T.clone(),
            _parent: LowLevelValue::Void,
            _offsets: vec![],
        };
        let raised = orphan.getitem(0).unwrap_err();
        assert!(raised.starts_with("RuntimeError"), "{raised}");
        // `_TYPE` is read for a member that exists only.
        let raised = orphan.getattr("zz").unwrap_err();
        assert!(
            raised.ends_with(" instance has no field \"zz\""),
            "{raised}"
        );
        let get_type = std::panic::AssertUnwindSafe(|| orphan._TYPE());
        assert!(std::panic::catch_unwind(get_type).is_err());
    }

    #[test]
    fn forward_reference_become_rejects_non_container() {
        let forward_ref = ForwardReference::new();
        let err = forward_ref
            .r#become(LowLevelType::Signed)
            .expect_err("ForwardReference must reject non-container targets");
        assert!(err.contains("can only be to a container"));
    }

    #[test]
    fn forward_reference_become_rejects_conflicting_gckind() {
        let forward_ref = ForwardReference::gc();
        let err = forward_ref
            .r#become(LowLevelType::Struct(Box::new(Struct::new(
                "S",
                vec![("x".into(), LowLevelType::Signed)],
            ))))
            .expect_err("GcForwardReference must reject raw targets");
        assert!(err.contains("conflicting gckind"));
    }

    #[test]
    fn forward_reference_become_allows_resolved_struct_example() {
        let forward_ref = ForwardReference::new();
        forward_ref
            .r#become(LowLevelType::Struct(Box::new(Struct::new(
                "S",
                vec![("x".into(), LowLevelType::Signed)],
            ))))
            .unwrap();
        let ptr = Ptr {
            TO: PtrTarget::ForwardReference(forward_ref),
        }
        ._example();
        assert_eq!(ptr.getattr("x").unwrap(), LowLevelValue::Signed(0));
    }

    #[test]
    fn forward_reference_clones_observe_become() {
        // lltype.py mutates the ForwardReference object in place;
        // all aliases must observe the resolved container.
        let forward_ref = ForwardReference::new();
        let alias = forward_ref.clone();
        forward_ref
            .r#become(LowLevelType::Struct(Box::new(Struct::new(
                "S",
                vec![("x".into(), LowLevelType::Signed)],
            ))))
            .unwrap();

        let ptr = Ptr {
            TO: PtrTarget::ForwardReference(alias),
        }
        ._example();
        assert_eq!(ptr.getattr("x").unwrap(), LowLevelValue::Signed(0));
    }

    #[test]
    fn resolved_forward_reference_compares_as_real_container() {
        // lltype.py rebinds __class__/__dict__; after become(),
        // the forward reference participates in LowLevelType equality/hash
        // as the real container type.
        let real = LowLevelType::Struct(Box::new(Struct::new(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let forward_ref = ForwardReference::new();
        forward_ref.r#become(real.clone()).unwrap();
        let resolved = LowLevelType::ForwardReference(Box::new(forward_ref));

        assert_eq!(resolved, real);

        let mut left = std::collections::hash_map::DefaultHasher::new();
        resolved.hash(&mut left);
        let mut right = std::collections::hash_map::DefaultHasher::new();
        real.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }

    #[test]
    fn castable_accepts_resolved_forward_reference_like_its_struct() {
        // `castable` (`lltype.py`) does `isinstance(TO, Struct)` after
        // `ForwardReference.become`. A `Ptr(ForwardReference)` source that
        // resolved to Outer must cast to Inner along `_first_struct` at
        // the same depth as `Ptr(Struct(Outer))`.
        let inner = Struct::new("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let outer = Struct::new(
            "Outer",
            vec![
                ("x".into(), LowLevelType::Struct(Box::new(inner.clone()))),
                ("z".into(), LowLevelType::Signed),
            ],
        );
        let dest = Ptr {
            TO: PtrTarget::Struct(inner),
        };
        let src_struct = Ptr {
            TO: PtrTarget::Struct(outer.clone()),
        };
        let fwd = ForwardReference::new();
        fwd.r#become(LowLevelType::Struct(Box::new(outer))).unwrap();
        let src_fwd = Ptr {
            TO: PtrTarget::ForwardReference(fwd),
        };
        let expected = castable(&dest, &src_struct).expect("Struct parent is castable");
        assert_eq!(
            castable(&dest, &src_fwd).expect("resolved ForwardReference must cast like its Struct"),
            expected
        );
        assert!(expected > 0);
    }

    #[test]
    fn cyclic_forward_reference_hash_uses_zero_on_re_entry_so_isomorphic_cycles_match() {
        // Companion to the eq cycle test: hash and eq must agree
        // (Eq+Hash contract). Two distinct ForwardReferences with
        // self-referential isomorphic Struct shapes compare equal,
        // therefore must hash equal. RPython `saferecursive(get_hash,
        // 0)` (lltype.py) yields 0 on re-entry; hashing the Arc
        // identity instead would diverge per allocation.
        let fwd_a = ForwardReference::gc();
        let s_a = Struct::gc(
            "S",
            vec![(
                "next".into(),
                LowLevelType::Ptr(Box::new(Ptr {
                    TO: PtrTarget::ForwardReference(fwd_a.clone()),
                })),
            )],
        );
        fwd_a.r#become(LowLevelType::Struct(Box::new(s_a))).unwrap();

        let fwd_b = ForwardReference::gc();
        let s_b = Struct::gc(
            "S",
            vec![(
                "next".into(),
                LowLevelType::Ptr(Box::new(Ptr {
                    TO: PtrTarget::ForwardReference(fwd_b.clone()),
                })),
            )],
        );
        fwd_b.r#become(LowLevelType::Struct(Box::new(s_b))).unwrap();

        assert!(!Arc::ptr_eq(&fwd_a.target, &fwd_b.target));
        let lhs = LowLevelType::ForwardReference(Box::new(fwd_a));
        let rhs = LowLevelType::ForwardReference(Box::new(fwd_b));

        let mut left_hasher = std::collections::hash_map::DefaultHasher::new();
        lhs.hash(&mut left_hasher);
        let mut right_hasher = std::collections::hash_map::DefaultHasher::new();
        rhs.hash(&mut right_hasher);
        assert_eq!(left_hasher.finish(), right_hasher.finish());
    }

    #[test]
    fn hashing_self_referential_gcstruct_ptr_and_gcarray_terminates() {
        // `LowLevelType.__hash__`: hashing `Ptr` of a recursive GcStruct
        // (built through `GcForwardReference.become`) and `GcArray` of
        // that Ptr must terminate, and the same value hashes equally twice.
        let fwd = ForwardReference::gc();
        let body = Struct::gc(
            "T",
            vec![(
                "next".into(),
                LowLevelType::Ptr(Box::new(Ptr {
                    TO: PtrTarget::ForwardReference(fwd.clone()),
                })),
            )],
        );
        fwd.r#become(LowLevelType::Struct(Box::new(body))).unwrap();
        let ptr_ty = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::ForwardReference(fwd),
        }));

        let mut first = std::collections::hash_map::DefaultHasher::new();
        ptr_ty.hash(&mut first);
        let ptr_hash = first.finish();
        let mut second = std::collections::hash_map::DefaultHasher::new();
        ptr_ty.hash(&mut second);
        assert_eq!(ptr_hash, second.finish());

        let arr = Array::gc(ptr_ty);
        let mut first = std::collections::hash_map::DefaultHasher::new();
        arr.hash(&mut first);
        let arr_hash = first.finish();
        let mut second = std::collections::hash_map::DefaultHasher::new();
        arr.hash(&mut second);
        assert_eq!(arr_hash, second.finish());
    }

    #[test]
    fn separately_constructed_gcarray_char_eq_and_hash() {
        let a = Array::gc(LowLevelType::Char);
        let b = Array::gc(LowLevelType::Char);
        assert_eq!(a, b);
        let mut left = std::collections::hash_map::DefaultHasher::new();
        a.hash(&mut left);
        let mut right = std::collections::hash_map::DefaultHasher::new();
        b.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }

    #[test]
    fn gcarray_eq_distinguishes_item_type_and_struct_identity() {
        assert_ne!(
            Array::gc(LowLevelType::Signed),
            Array::gc(LowLevelType::Unsigned)
        );
        let ptr_t = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(Struct::gc("T", vec![("x".into(), LowLevelType::Signed)])),
        }));
        let ptr_u = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(Struct::gc("U", vec![("x".into(), LowLevelType::Signed)])),
        }));
        assert_ne!(Array::gc(ptr_t), Array::gc(ptr_u));
        let named_signed = Array::gc(LowLevelType::Struct(Box::new(Struct::new(
            "x",
            vec![("v".into(), LowLevelType::Signed)],
        ))));
        let named_float = Array::gc(LowLevelType::Struct(Box::new(Struct::new(
            "x",
            vec![("v".into(), LowLevelType::Float)],
        ))));
        assert_ne!(named_signed, named_float);
    }

    #[test]
    fn debug_of_recursive_struct_type_terminates() {
        // A recursive struct type — a struct with a `Ptr` field pointing
        // back to itself, e.g. `pyframe::PyFrame` — is legal. Formatting
        // its `LowLevelType` must terminate instead of recursing forever:
        // `Struct`'s `Debug` prints field NAMES only (`Struct.__str__`
        // short form, lltype.py), so it never descends into
        // `f_back`'s self-referential pointer type.
        let fwd = ForwardReference::gc();
        let s = Struct::gc(
            "PyFrame",
            vec![(
                "f_back".into(),
                LowLevelType::Ptr(Box::new(Ptr {
                    TO: PtrTarget::ForwardReference(fwd.clone()),
                })),
            )],
        );
        fwd.r#become(LowLevelType::Struct(Box::new(s.clone())))
            .unwrap();

        // Must format without overflowing the stack, both directly and
        // through the resolved forward reference.
        let via_struct = format!("{:?}", LowLevelType::Struct(Box::new(s)));
        // `Struct::gc` is gc-kinded, so the class name is `GcStruct`
        // (upstream `self.__class__.__name__`), not the base `Struct`.
        assert!(via_struct.contains("GcStruct PyFrame"), "{via_struct}");
        assert!(via_struct.contains("f_back"), "{via_struct}");

        let via_fwd = format!("{:?}", LowLevelType::ForwardReference(Box::new(fwd)));
        assert!(via_fwd.contains("PyFrame"), "{via_fwd}");
    }

    #[test]
    fn cyclic_forward_reference_equality_short_circuits_to_true_on_re_entry() {
        // Two distinct ForwardReferences fwd_a and fwd_b, each
        // resolved to a Struct containing a Ptr looping back to
        // itself. Comparing them recursively re-enters the same
        // ForwardReference comparison; lltype.py
        // `saferecursive(safe_equal, True)` short-circuits to True
        // on re-entry so structurally identical cyclic types compare
        // equal. Returning False there would propagate up through
        // the Struct field comparison and report unequal.
        let fwd_a = ForwardReference::gc();
        let s_a = Struct::gc(
            "S",
            vec![(
                "next".into(),
                LowLevelType::Ptr(Box::new(Ptr {
                    TO: PtrTarget::ForwardReference(fwd_a.clone()),
                })),
            )],
        );
        fwd_a.r#become(LowLevelType::Struct(Box::new(s_a))).unwrap();

        let fwd_b = ForwardReference::gc();
        let s_b = Struct::gc(
            "S",
            vec![(
                "next".into(),
                LowLevelType::Ptr(Box::new(Ptr {
                    TO: PtrTarget::ForwardReference(fwd_b.clone()),
                })),
            )],
        );
        fwd_b.r#become(LowLevelType::Struct(Box::new(s_b))).unwrap();

        assert!(!Arc::ptr_eq(&fwd_a.target, &fwd_b.target));
        let lhs = LowLevelType::ForwardReference(Box::new(fwd_a));
        let rhs = LowLevelType::ForwardReference(Box::new(fwd_b));
        assert_eq!(lhs, rhs);
    }

    /// `safe_equal` answers true only for the pair that is being compared: the
    /// same type against another partner is compared for real.
    #[test]
    fn a_cyclic_type_is_compared_again_with_another_partner() {
        let ptr_to = |fwd: &ForwardReference| {
            LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::ForwardReference(fwd.clone()),
            }))
        };
        let other = ForwardReference::gc();
        other
            .r#become(LowLevelType::Struct(Box::new(Struct::gc(
                "Other",
                vec![("x".into(), LowLevelType::Signed)],
            ))))
            .unwrap();
        let node = |second: Option<&ForwardReference>| {
            let fwd = ForwardReference::gc();
            let fields = vec![
                ("a".into(), ptr_to(&fwd)),
                ("b".into(), ptr_to(second.unwrap_or(&fwd))),
            ];
            fwd.r#become(LowLevelType::Struct(Box::new(Struct::gc("S", fields))))
                .unwrap();
            LowLevelType::ForwardReference(Box::new(fwd))
        };
        let same = node(None);
        let different = node(Some(&other));
        assert_eq!(same, node(None));
        assert_ne!(same, different);
        assert_ne!(different, same);
        assert_ne!(same.become_container(), different.become_container());
    }

    #[test]
    fn ptr_to_resolved_forward_reference_compares_as_ptr_to_real_container() {
        let real_struct = Struct::new("S", vec![("x".into(), LowLevelType::Signed)]);
        let forward_ref = ForwardReference::new();
        forward_ref
            .r#become(LowLevelType::Struct(Box::new(real_struct.clone())))
            .unwrap();

        let through_forward_ref = Ptr {
            TO: PtrTarget::ForwardReference(forward_ref),
        };
        let direct = Ptr {
            TO: PtrTarget::Struct(real_struct),
        };

        assert_eq!(through_forward_ref, direct);

        let mut left = std::collections::hash_map::DefaultHasher::new();
        through_forward_ref.hash(&mut left);
        let mut right = std::collections::hash_map::DefaultHasher::new();
        direct.hash(&mut right);
        assert_eq!(left.finish(), right.finish());
    }

    /// `test_lltype.py test_hash`.
    #[test]
    fn hash_stops_at_the_third_nested_type() {
        let hash = |t: &LowLevelType| {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            t.hash(&mut hasher);
            hasher.finish()
        };
        let ptr = |forward: &ForwardReference| {
            LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::ForwardReference(forward.clone()),
            }))
        };
        let holder = |name: &str, forward: &ForwardReference| {
            LowLevelType::Struct(Box::new(Struct::gc(name, vec![("p".into(), ptr(forward))])))
        };

        let cyclic = ForwardReference::gc();
        cyclic.r#become(holder("S", &cyclic)).unwrap();
        let unrolled = holder("S", &cyclic);
        let cyclic = LowLevelType::ForwardReference(Box::new(cyclic));
        assert_eq!(cyclic, unrolled);
        assert_eq!(hash(&cyclic), hash(&unrolled));
    }

    /// `ForwardReference.become` takes over the content of its argument, so
    /// an unresolved reference, itself included, does not resolve it.
    #[test]
    fn become_of_an_unresolved_forward_reference_does_not_resolve() {
        let forward = ForwardReference::gc();
        let as_type =
            |forward: &ForwardReference| LowLevelType::ForwardReference(Box::new(forward.clone()));
        forward.r#become(as_type(&forward)).unwrap();
        assert!(forward.resolved().is_none());

        let real = LowLevelType::Struct(Box::new(Struct::gc(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let resolved = ForwardReference::gc();
        resolved.r#become(real.clone()).unwrap();
        forward.r#become(as_type(&resolved)).unwrap();
        assert!(matches!(forward.resolved(), Some(LowLevelType::Struct(_))));
        assert_eq!(as_type(&forward), real);
    }

    #[test]
    #[should_panic(expected = "ForwardReference object is not hashable")]
    fn unresolved_forward_reference_below_the_nesting_limit_is_not_hashable() {
        let ptr = |forward: &ForwardReference| {
            LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::ForwardReference(forward.clone()),
            }))
        };
        let outer = ForwardReference::gc();
        outer
            .r#become(LowLevelType::Struct(Box::new(Struct::gc(
                "outer",
                vec![("p".into(), ptr(&ForwardReference::gc()))],
            ))))
            .unwrap();
        ptr(&outer).hash(&mut std::collections::hash_map::DefaultHasher::new());
    }

    #[test]
    #[should_panic(expected = "ForwardReference object is not hashable")]
    fn unresolved_forward_reference_hash_panics() {
        // lltype.py — unresolved ForwardReference.__hash__ raises.
        let forward_ref = ForwardReference::new();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        forward_ref.hash(&mut hasher);
    }

    #[test]
    #[should_panic(expected = "_ptr._become: type mismatch")]
    fn ptr_become_panics_on_type_mismatch() {
        // lltype.py — `assert self._TYPE == other._TYPE` in `_become`.
        let self_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::gc("A", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        let other_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::gc("B", vec![("y".into(), LowLevelType::Signed)])),
        }
        ._example();
        self_ptr._become(&other_ptr);
    }

    #[test]
    #[should_panic(expected = "_ptr._become: cannot reassign a weak pointer")]
    fn ptr_become_panics_when_self_is_weak() {
        // lltype.py — `assert not self._weak` in `_become`.
        let mut self_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        // Force `self_ptr` into the weak `_obj0` form. `_keep` retains a
        // strong handle so the downgrade has a live referent.
        let _keep = self_ptr._obj0_value().unwrap().unwrap();
        self_ptr._obj0 = PtrObj::Weak(WeakContainer::downgrade(&_keep).unwrap());
        let other_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        self_ptr._become(&other_ptr);
    }

    #[test]
    fn struct_pointer_example_exposes_field_defaults() {
        let ptr_t = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        let ptr = ptr_t._example();
        assert_eq!(ptr.getattr("x").unwrap(), LowLevelValue::Signed(0));
    }

    #[test]
    fn struct_pointer_lookup_adtmeth_binds_to_same_ptrtype() {
        let ptr_t = Ptr {
            TO: PtrTarget::Struct(Struct::with_adtmeths(
                "S",
                vec![],
                vec![(
                    "f".into(),
                    ConstValue::HostObject(crate::flowspace::model::HostObject::new_user_function(
                        crate::flowspace::model::GraphFunc::new(
                            "f",
                            crate::flowspace::model::Constant::new(ConstValue::Dict(
                                Default::default(),
                            )),
                        ),
                    )),
                )],
            )),
        };
        let ptr = ptr_t._example();
        let LowLevelAdtMember::Method { ll_ptrtype, .. } = ptr._lookup_adtmeth("f").unwrap() else {
            panic!("expected bound adt method");
        };
        assert_eq!(ll_ptrtype, LowLevelPointerType::Ptr(ptr_t));
    }

    #[test]
    fn array_pointer_lookup_adtmeth_reads_array_adtmeths() {
        // `_ptr._lookup_adtmeth` (`lltype.py`) looks up ContainerType._adtmeths,
        // including Array.
        let ptr_t = Ptr {
            TO: PtrTarget::Array(Array::gc_with_adtmeths(
                LowLevelType::Signed,
                vec![("no_direct_compare".into(), ConstValue::Bool(true))],
            )),
        };
        let ptr = ptr_t._example();
        let LowLevelAdtMember::Value(value) = ptr._lookup_adtmeth("no_direct_compare").unwrap()
        else {
            panic!("expected adt value");
        };
        assert_eq!(value, ConstValue::Bool(true));
        assert!(ptr._lookup_adtmeth("missing").is_err());
    }

    #[test]
    fn struct_pointer_getattr_exposes_inlined_struct_field_as_pointer() {
        let inner = Struct::new("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let outer = Ptr {
            TO: PtrTarget::Struct(Struct::new(
                "Outer",
                vec![("x".into(), LowLevelType::Struct(Box::new(inner.clone())))],
            )),
        };
        let value = outer._example().getattr("x").unwrap();
        let LowLevelValue::Ptr(inner_ptr) = value else {
            panic!("expected nested struct field to be exposed as a pointer");
        };
        assert_eq!(inner_ptr._TYPE.TO, PtrTarget::Struct(inner));
    }

    #[test]
    fn gc_struct_pointer_getattr_exposes_raw_struct_field_as_interior_ptr() {
        let inner = Struct::new("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let outer = Ptr {
            TO: PtrTarget::Struct(Struct::gc(
                "Outer",
                vec![("x".into(), LowLevelType::Struct(Box::new(inner.clone())))],
            )),
        };
        let value = outer._example().getattr("x").unwrap();
        let LowLevelValue::InteriorPtr(inner_ptr) = value else {
            panic!("expected raw field of gc struct to be exposed as an interior ptr");
        };
        assert_eq!(
            inner_ptr._TYPE(),
            InteriorPtr {
                PARENTTYPE: Box::new(LowLevelType::Struct(Box::new(Struct::gc(
                    "Outer",
                    vec![("x".into(), LowLevelType::Struct(Box::new(inner.clone())))],
                ),))),
                TO: Box::new(LowLevelType::Struct(Box::new(inner))),
                offsets: vec![InteriorOffset::Field("x".into())],
            }
        );
    }

    #[test]
    fn array_pointer_len_and_getitem_follow_array_surface() {
        let ptr_t = Ptr {
            TO: PtrTarget::Array(Array::new(LowLevelType::Signed)),
        };
        let ptr = ptr_t._example();
        assert_eq!(ptr.len().unwrap(), 1);
        assert_eq!(ptr.getitem(0).unwrap(), LowLevelValue::Signed(0));
        assert_eq!(ptr._fixedlength(), Ok(None));
    }

    #[test]
    fn gc_array_pointer_getitem_exposes_raw_struct_item_as_interior_ptr() {
        let ptr_t = Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Struct(Box::new(Struct::new(
                "Item",
                vec![("x".into(), LowLevelType::Signed)],
            ))))),
        };
        let value = ptr_t._example().getitem(0).unwrap();
        let LowLevelValue::InteriorPtr(iptr) = value else {
            panic!("expected gc array item to be exposed as an interior ptr");
        };
        assert_eq!(iptr._offsets, vec![InteriorOffset::Index(0)]);
    }

    #[test]
    fn gc_struct_pointer_getattr_exposes_opaque_field_as_ptr_not_interior_ptr() {
        let outer = Ptr {
            TO: PtrTarget::Struct(Struct::gc(
                "Outer",
                vec![(
                    "x".into(),
                    LowLevelType::Opaque(Box::new(OpaqueType::new("OpaqueX"))),
                )],
            )),
        };
        let value = outer._example().getattr("x").unwrap();
        let LowLevelValue::Ptr(opaque_ptr) = value else {
            panic!("expected opaque field of gc struct to stay a plain ptr");
        };
        assert_eq!(
            opaque_ptr._TYPE.TO,
            PtrTarget::Opaque(OpaqueType::new("OpaqueX"))
        );
    }

    #[test]
    fn fixedsize_array_pointer_reports_fixed_length() {
        let ptr_t = Ptr {
            TO: PtrTarget::FixedSizeArray(FixedSizeArray::new(LowLevelType::Signed, 3)),
        };
        let ptr = ptr_t._example();
        assert_eq!(ptr.len().unwrap(), 3);
        assert_eq!(ptr._fixedlength(), Ok(Some(3)));
    }

    #[test]
    fn array_pointer_setitem_checks_item_type() {
        let mut ptr = Ptr {
            TO: PtrTarget::Array(Array::new(LowLevelType::Signed)),
        }
        ._example();
        ptr.setitem(0, LowLevelValue::Signed(7)).unwrap();
        assert_eq!(ptr.getitem(0).unwrap(), LowLevelValue::Signed(7));
        let err = ptr
            .setitem(0, LowLevelValue::Bool(false))
            .expect_err("array setitem must reject mismatched item types");
        assert!(err.contains("expect"));
    }

    #[test]
    fn fixedsize_array_pointer_getitem_reports_out_of_bounds() {
        let ptr = Ptr {
            TO: PtrTarget::FixedSizeArray(FixedSizeArray::new(LowLevelType::Signed, 0)),
        }
        ._example();
        let err = ptr
            .getitem(0)
            .expect_err("zero-length fixed-size array must reject index 0");
        assert!(err.contains("out of bounds"));
    }

    #[test]
    fn interior_ptr_obj_uses_actual_index_offset() {
        let parent = Struct::new(
            "S",
            vec![(
                "arr".into(),
                LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(
                    LowLevelType::Signed,
                    3,
                ))),
            )],
        )
        ._container_example();
        // The `_struct._fields` cell is shared via `Arc<Mutex<>>` so
        // modifying `arr.items` propagates back to `parent._fields`.
        let arr_value = parent
            ._getattr("arr", false)
            .expect("parent must expose 'arr' field");
        let LowLevelValue::Array(arr) = arr_value else {
            panic!("expected array field");
        };
        arr.setitem(1, LowLevelValue::Signed(7));
        let iptr = _interior_ptr {
            _T: LowLevelType::Signed,
            _parent: LowLevelValue::Struct(Box::new(parent)),
            _offsets: vec![
                InteriorOffset::Field("arr".into()),
                InteriorOffset::Index(1),
            ],
        };
        assert_eq!(iptr._obj(), LowLevelValue::Signed(7));
    }

    #[test]
    fn interior_ptr_setitem_updates_parent_storage() {
        let iptr = _interior_ptr {
            _T: LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed))),
            _parent: LowLevelValue::Struct(Box::new(
                Struct::new(
                    "S",
                    vec![(
                        "arr".into(),
                        LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed))),
                    )],
                )
                ._container_example(),
            )),
            _offsets: vec![InteriorOffset::Field("arr".into())],
        };
        iptr.setitem(0, LowLevelValue::Signed(9)).unwrap();
        let LowLevelValue::Array(arr) = iptr._obj() else {
            panic!("expected array after interior setitem");
        };
        assert_eq!(
            arr.getitem(0, UninitializedOk::False),
            Ok(LowLevelValue::Signed(9))
        );
    }

    #[test]
    fn interior_ptr_exposes_opaque_child_as_interior_ptr() {
        let iptr = _interior_ptr {
            _T: LowLevelType::Struct(Box::new(Struct::new(
                "S",
                vec![(
                    "x".into(),
                    LowLevelType::Opaque(Box::new(OpaqueType::new("OpaqueX"))),
                )],
            ))),
            _parent: LowLevelValue::Struct(Box::new(
                Struct::new(
                    "S",
                    vec![(
                        "x".into(),
                        LowLevelType::Opaque(Box::new(OpaqueType::new("OpaqueX"))),
                    )],
                )
                ._container_example(),
            )),
            _offsets: vec![],
        };
        let value = iptr.getattr("x").unwrap();
        let LowLevelValue::InteriorPtr(opaque_iptr) = value else {
            panic!("expected interior ptr to keep opaque child as interior ptr");
        };
        assert_eq!(
            opaque_iptr._TYPE(),
            InteriorPtr {
                PARENTTYPE: Box::new(LowLevelType::Struct(Box::new(Struct::new(
                    "S",
                    vec![(
                        "x".into(),
                        LowLevelType::Opaque(Box::new(OpaqueType::new("OpaqueX"))),
                    )],
                )))),
                TO: Box::new(LowLevelType::Opaque(Box::new(OpaqueType::new("OpaqueX")))),
                offsets: vec![InteriorOffset::Field("x".into())],
            }
        );
    }

    #[test]
    #[should_panic(expected = "do not test an interior pointer for nullity")]
    fn interior_ptr_nonzero_panics() {
        let iptr = _interior_ptr {
            _T: LowLevelType::Signed,
            _parent: LowLevelValue::Struct(Box::new(
                Struct::new("S", vec![("x".into(), LowLevelType::Signed)])._container_example(),
            )),
            _offsets: vec![InteriorOffset::Field("x".into())],
        };
        let _ = iptr.nonzero();
    }

    #[test]
    #[should_panic(expected = "field name")]
    fn struct_new_rejects_underscore_prefix_field() {
        // lltype.py:267-269 — NameError on leading underscore.
        let _ = Struct::new("S", vec![("_hidden".into(), LowLevelType::Signed)]);
    }

    #[test]
    #[should_panic(expected = "repeated field name")]
    fn struct_new_rejects_repeated_field_name() {
        // lltype.py:271-272 — TypeError on repeated field.
        let _ = Struct::new(
            "S",
            vec![
                ("x".into(), LowLevelType::Signed),
                ("x".into(), LowLevelType::Bool),
            ],
        );
    }

    #[test]
    #[should_panic(expected = "cannot inline")]
    fn struct_new_rejects_gc_container_inlined_past_first_field() {
        // lltype.py:274-279 — a gc container can only be inlined as the
        // first field of a struct with matching gckind.
        let gc_inner = Struct::gc("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let _ = Struct::gc(
            "Outer",
            vec![
                ("first".into(), LowLevelType::Signed),
                ("bad".into(), LowLevelType::Struct(Box::new(gc_inner))),
            ],
        );
    }

    #[test]
    fn struct_new_allows_gc_first_field_of_matching_gckind() {
        // lltype.py:275-276 — ok to inline XxContainer as first field of
        // XxStruct when _gckinds match.
        let gc_inner = Struct::gc("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let outer = Struct::gc(
            "Outer",
            vec![
                (
                    "head".into(),
                    LowLevelType::Struct(Box::new(gc_inner.clone())),
                ),
                ("x".into(), LowLevelType::Signed),
            ],
        );
        assert_eq!(outer._names, vec!["head".to_string(), "x".to_string()]);
    }

    #[test]
    fn struct_short_name_prefixes_with_kind() {
        // lltype.py _short_name.
        let raw = Struct::new("S", vec![("x".into(), LowLevelType::Signed)]);
        assert_eq!(raw._short_name(), "Struct S");
        let gc = Struct::gc("S", vec![("x".into(), LowLevelType::Signed)]);
        assert_eq!(gc._short_name(), "GcStruct S");
    }

    #[test]
    fn struct_is_atomic_walks_fields() {
        // lltype.py _is_atomic.
        let plain = Struct::new(
            "S",
            vec![
                ("a".into(), LowLevelType::Signed),
                ("b".into(), LowLevelType::Bool),
            ],
        );
        assert!(plain._is_atomic());
        let with_opaque = Struct::new(
            "S",
            vec![(
                "o".into(),
                LowLevelType::Opaque(Box::new(OpaqueType::new("T"))),
            )],
        );
        assert!(!with_opaque._is_atomic());
    }

    #[test]
    fn struct_names_without_voids_filters_voids() {
        // lltype.py _names_without_voids.
        let s = Struct::new(
            "S",
            vec![
                ("keep".into(), LowLevelType::Signed),
                ("drop".into(), LowLevelType::Void),
            ],
        );
        assert_eq!(s._names_without_voids(), vec!["keep".to_string()]);
    }

    #[test]
    fn frozendict_fields_are_order_insensitive_for_extras() {
        // lltype.py, 208-210 — _adtmeths/_hints are frozendict,
        // so dict item order must not affect type equality or hash.
        let left = Struct::_build(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
            GcKind::Raw,
            vec![
                ("a".into(), ConstValue::Bool(true)),
                ("b".into(), ConstValue::Bool(false)),
            ],
            vec![
                ("immutable".into(), ConstValue::Bool(true)),
                ("render_as_void".into(), ConstValue::Bool(false)),
            ],
            true,
        );
        let right = Struct::_build(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
            GcKind::Raw,
            vec![
                ("b".into(), ConstValue::Bool(false)),
                ("a".into(), ConstValue::Bool(true)),
            ],
            vec![
                ("render_as_void".into(), ConstValue::Bool(false)),
                ("immutable".into(), ConstValue::Bool(true)),
            ],
            true,
        );

        assert_eq!(left, right);

        let mut left_hash = std::collections::hash_map::DefaultHasher::new();
        left.hash(&mut left_hash);
        let mut right_hash = std::collections::hash_map::DefaultHasher::new();
        right.hash(&mut right_hash);
        assert_eq!(left_hash.finish(), right_hash.finish());
    }

    #[test]
    fn struct_first_struct_matches_leading_gc_child() {
        // lltype.py _first_struct.
        let inner = Struct::gc("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let outer = Struct::gc(
            "Outer",
            vec![
                ("head".into(), LowLevelType::Struct(Box::new(inner.clone()))),
                ("x".into(), LowLevelType::Signed),
            ],
        );
        let (name, child) = outer._first_struct().expect("leading gc struct expected");
        assert_eq!(name, "head");
        assert_eq!(child._name, "Inner");
        assert_eq!(_castdepth(&outer, &inner), 1);
        assert_eq!(_castdepth(&outer, &outer), 0);
        assert_eq!(_castdepth(&inner, &outer), -1);
    }

    #[test]
    fn struct_is_varsize_tracks_trailing_array_field() {
        // lltype.py — trailing Array field sets _arrayfld;
        // FixedSizeArray does not.
        let varsize = Struct::new(
            "Vs",
            vec![
                ("len".into(), LowLevelType::Signed),
                (
                    "items".into(),
                    LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed))),
                ),
            ],
        );
        assert!(varsize._is_varsize());
        assert_eq!(varsize._arrayfld.as_deref(), Some("items"));

        let fixed = Struct::new(
            "Fs",
            vec![(
                "items".into(),
                LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(
                    LowLevelType::Signed,
                    4,
                ))),
            )],
        );
        assert!(!fixed._is_varsize());
        assert_eq!(fixed._arrayfld, None);
    }

    #[test]
    fn struct_note_inlined_into_rejects_gc_past_first_field() {
        // lltype.py — _note_inlined_into guard.
        let gc_child = Struct::gc("Child", vec![("x".into(), LowLevelType::Signed)]);
        let gc_parent = LowLevelType::Struct(Box::new(Struct::gc("Parent", vec![])));
        assert!(gc_child._note_inlined_into(&gc_parent, true).is_ok());
        let err = gc_child
            ._note_inlined_into(&gc_parent, false)
            .expect_err("gc struct inlined past first field must be rejected");
        assert!(err.contains("GcStruct can only be inlined"));
    }

    #[test]
    #[should_panic(expected = "last field")]
    fn struct_new_rejects_array_in_non_last_field() {
        // lltype.py calls Array._note_inlined_into for each field.
        let _ = Struct::new(
            "S",
            vec![
                (
                    "items".into(),
                    LowLevelType::Array(Box::new(Array::new(LowLevelType::Signed))),
                ),
                ("tail".into(), LowLevelType::Signed),
            ],
        );
    }

    #[test]
    #[should_panic(expected = "cannot be inlined")]
    fn struct_new_rejects_gc_opaque_even_as_first_gc_field() {
        // lltype.py — GcOpaqueType is never inlineable.
        let _ = Struct::gc(
            "S",
            vec![(
                "opaque".into(),
                LowLevelType::Opaque(Box::new(OpaqueType::gc("O"))),
            )],
        );
    }

    #[test]
    #[should_panic(expected = "cannot have")]
    fn array_new_rejects_gc_container_item() {
        // lltype.py — Array cannot have a gc container item.
        let gc_inner = Struct::gc("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let _ = Array::new(LowLevelType::Struct(Box::new(gc_inner)));
    }

    #[test]
    #[should_panic(expected = "last field")]
    fn array_new_rejects_raw_array_item() {
        // lltype.py calls OF._note_inlined_into(self, first=False, last=False).
        let inner = Array::new(LowLevelType::Signed);
        let _ = Array::new(LowLevelType::Array(Box::new(inner)));
    }

    #[test]
    #[should_panic(expected = "cannot have")]
    fn fixedsize_array_new_rejects_gc_container_item() {
        // lltype.py — same restriction on FixedSizeArray.
        let gc_inner = Struct::gc("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let _ = FixedSizeArray::new(LowLevelType::Struct(Box::new(gc_inner)), 4);
    }

    #[test]
    #[should_panic(expected = "last field")]
    fn fixedsize_array_new_rejects_raw_array_item() {
        // lltype.py:521 applies the same inline-position check to OF.
        let inner = Array::new(LowLevelType::Signed);
        let _ = FixedSizeArray::new(LowLevelType::Array(Box::new(inner)), 4);
    }

    #[test]
    fn array_new_allows_raw_struct_item() {
        // lltype.py __init__ — raw container items are fine.
        let raw_inner = Struct::new("Inner", vec![("y".into(), LowLevelType::Signed)]);
        let arr = Array::new(LowLevelType::Struct(Box::new(raw_inner)));
        assert_eq!(arr._gckind, GcKind::Raw);
    }

    #[test]
    fn array_adtmeths_are_kept_and_participate_in_equality() {
        // `ContainerType._install_extras` (`lltype.py`) stores `_adtmeths`
        // on Array; two Arrays that differ only there are unequal.
        let adtmeths = vec![("no_direct_compare".into(), ConstValue::Bool(true))];
        let with = Array::gc_with_adtmeths(LowLevelType::Signed, adtmeths.clone());
        assert_eq!(
            with._adtmeths.get("no_direct_compare"),
            Some(&ConstValue::Bool(true))
        );
        let without = Array::gc(LowLevelType::Signed);
        assert!(without._adtmeths.is_empty());
        assert_ne!(with, without);
        let mut hasher_with = std::collections::hash_map::DefaultHasher::new();
        let mut hasher_without = std::collections::hash_map::DefaultHasher::new();
        with.hash(&mut hasher_with);
        without.hash(&mut hasher_without);
        assert_ne!(hasher_with.finish(), hasher_without.finish());
        let with_again = Array::gc_with_adtmeths(LowLevelType::Signed, adtmeths);
        assert_eq!(with, with_again);
        let raw = Array::with_adtmeths(
            LowLevelType::Signed,
            vec![("no_direct_compare".into(), ConstValue::Bool(true))],
        );
        assert_ne!(raw, with);
        assert_eq!(
            raw._adtmeths.get("no_direct_compare"),
            Some(&ConstValue::Bool(true))
        );
    }

    #[test]
    fn array_short_name_prefixes_with_kind() {
        // lltype.py — Array/GcArray _short_name.
        assert_eq!(
            Array::new(LowLevelType::Signed)._short_name(),
            "Array Signed"
        );
        assert_eq!(
            Array::gc(LowLevelType::Signed)._short_name(),
            "GcArray Signed"
        );
    }

    #[test]
    fn fixedsize_array_short_name_carries_length_and_item() {
        // lltype.py _short_name.
        assert_eq!(
            FixedSizeArray::new(LowLevelType::Signed, 3)._short_name(),
            "FixedSizeArray 3 Signed"
        );
    }

    #[test]
    fn array_is_atomic_walks_item_type() {
        assert!(Array::new(LowLevelType::Signed)._is_atomic());
        let with_opaque = Array::new(LowLevelType::Opaque(Box::new(OpaqueType::new("T"))));
        assert!(!with_opaque._is_atomic());
    }

    #[test]
    fn array_note_inlined_into_requires_last_struct_slot() {
        // lltype.py — last field of a Struct only.
        let arr = Array::new(LowLevelType::Signed);
        let parent_struct = LowLevelType::Struct(Box::new(Struct::new("S", vec![])));
        assert!(arr._note_inlined_into(&parent_struct, true).is_ok());
        let err = arr
            ._note_inlined_into(&parent_struct, false)
            .expect_err("array inlined in non-last position must be rejected");
        assert!(err.contains("last field"));
        // `nolength` is read only when the parent is a GC struct.
        let nolength = Array::with_hints(
            LowLevelType::Signed,
            vec![(
                "nolength".to_string(),
                ConstValue::SingleFloat(1.0f32.to_bits()),
            )],
        );
        assert!(nolength._note_inlined_into(&parent_struct, true).is_ok());
        let gc_struct = LowLevelType::Struct(Box::new(Struct::gc("G", vec![])));
        let err = nolength
            ._note_inlined_into(&gc_struct, true)
            .expect_err("the hint has no truth value");
        assert!(err.contains("r_singlefloat"), "{err}");
    }

    #[test]
    fn array_note_inlined_into_rejects_gc_array() {
        // lltype.py:445-446 — gc arrays never inline.
        let gc_arr = Array::gc(LowLevelType::Signed);
        let parent_struct = LowLevelType::Struct(Box::new(Struct::new("S", vec![])));
        let err = gc_arr
            ._note_inlined_into(&parent_struct, true)
            .expect_err("gc array must not inline");
        assert!(err.contains("GC array"));
    }

    #[test]
    fn null_ptr_equality_handles_both_sides_null() {
        // lltype.py:1185-1195 — pointer equality should handle null-null
        // (equal) and null-nonnull (unequal) without panicking at _obj().
        let ptr_t = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        let null_a = _ptr::new(ptr_t.clone(), Ok(None));
        let null_b = _ptr::new(ptr_t.clone(), Ok(None));
        assert!(
            null_a == null_b,
            "two null pointers of same type compare equal"
        );
        let nonnull = ptr_t._example();
        assert!(null_a != nonnull, "null vs nonnull must be unequal");
        assert!(null_a._same_obj(&null_b).unwrap());
        assert!(!null_a._same_obj(&nonnull).unwrap());
    }

    #[test]
    #[should_panic(expected = "wrong argument number")]
    fn func_call_rejects_wrong_arity() {
        // lltype.py:1352-1354.
        let f = _func::new(
            FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Signed,
                _id: Default::default(),
            },
            "f".into(),
            None,
            Some("impl"),
            HashMap::new(),
        );
        let _ = f.call(&[]);
    }

    #[test]
    #[should_panic(expected = "wrong argument type")]
    fn func_call_rejects_wrong_arg_type() {
        // lltype.py:1355-1380 — per-arg type mismatch raises TypeError.
        let f = _func::new(
            FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Signed,
                _id: Default::default(),
            },
            "f".into(),
            None,
            Some("impl"),
            HashMap::new(),
        );
        let _ = f.call(&[LowLevelValue::Bool(true)]);
    }

    #[test]
    #[should_panic(expected = "undefined function")]
    fn func_call_rejects_none_callable() {
        // lltype.py:1381-1383 — RuntimeError on None _callable.
        let f = _func::new(
            FuncType {
                args: vec![],
                result: LowLevelType::Signed,
                _id: Default::default(),
            },
            "f".into(),
            None,
            None::<String>,
            HashMap::new(),
        );
        let _ = f.call(&[]);
    }

    #[test]
    fn func_call_accepts_matching_args() {
        let f = _func::new(
            FuncType {
                args: vec![LowLevelType::Signed],
                result: LowLevelType::Bool,
                _id: Default::default(),
            },
            "f".into(),
            None,
            Some("impl"),
            HashMap::new(),
        );
        let result = f.call(&[LowLevelValue::Signed(42)]);
        assert_eq!(result, LowLevelValue::Bool(false));
    }

    #[test]
    fn ptr_fixedlength_rejects_non_array_ptr() {
        // lltype.py — _fixedlength calls len() first, which
        // raises TypeError for non-array pointers. Rust port surfaces
        // this as Err(String).
        let struct_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        }
        ._example();
        let err = struct_ptr
            ._fixedlength()
            .expect_err("_fixedlength on struct ptr must error");
        assert!(err.ends_with("is not an array"), "{err}");
    }

    #[test]
    fn interior_ptr_type_with_index_is_gcstruct_with_interior_hint() {
        // lltype.py — result is GcStruct, not raw Struct, and
        // carries the interior_ptr_type hint.
        let gc_parent_ptr = Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Struct(Box::new(Struct::new(
                "Item",
                vec![("x".into(), LowLevelType::Signed)],
            ))))),
        };
        let interior_struct =
            gc_parent_ptr._interior_ptr_type_with_index(&LowLevelType::Struct(Box::new(
                Struct::new("Item", vec![("x".into(), LowLevelType::Signed)]),
            )));
        assert_eq!(
            interior_struct._gckind,
            GcKind::Gc,
            "interior_ptr_type_with_index must produce GcStruct"
        );
        assert!(
            interior_struct
                ._hints
                .get("interior_ptr_type")
                .is_some_and(|v| matches!(v, ConstValue::Bool(true))),
            "interior_ptr_type hint must be present"
        );
        assert_eq!(
            interior_struct._names,
            vec!["ptr".to_string(), "index".to_string()]
        );
    }

    #[test]
    #[should_panic(expected = "requires gc parent")]
    fn interior_ptr_type_with_index_rejects_raw_parent() {
        // lltype.py — `assert self.TO._gckind == 'gc'`.
        let raw_ptr = Ptr {
            TO: PtrTarget::Struct(Struct::new("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        let _ = raw_ptr._interior_ptr_type_with_index(&LowLevelType::Signed);
    }

    #[test]
    fn interior_ptr_type_with_index_copies_struct_adtmeths() {
        // lltype.py — when TO is a Struct, _adtmeths propagates.
        let meth_name = "adt_probe".to_string();
        let adtmeths = vec![(meth_name.clone(), ConstValue::Bool(true))];
        let to_struct = Struct::with_adtmeths(
            "Item",
            vec![("x".into(), LowLevelType::Signed)],
            adtmeths.clone(),
        );
        let gc_parent_ptr = Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Struct(Box::new(to_struct.clone())))),
        };
        let interior =
            gc_parent_ptr._interior_ptr_type_with_index(&LowLevelType::Struct(Box::new(to_struct)));
        assert_eq!(interior._adtmeths, frozendict::new(adtmeths));
    }

    #[test]
    fn interior_ptr_type_with_index_leaves_array_adtmeths_on_array() {
        // `Ptr._interior_ptr_type_with_index` copies `_adtmeths` only
        // when TO is a Struct; an Array keeps them on itself.
        let adtmeths = vec![("no_direct_compare".into(), ConstValue::Bool(true))];
        let to_array = Array::gc_with_adtmeths(LowLevelType::Signed, adtmeths.clone());
        let gc_parent_ptr = Ptr {
            TO: PtrTarget::Array(Array::gc(LowLevelType::Signed)),
        };
        let interior = gc_parent_ptr
            ._interior_ptr_type_with_index(&LowLevelType::Array(Box::new(to_array.clone())));
        assert!(interior._adtmeths.is_empty());
        assert_eq!(to_array._adtmeths, frozendict::new(adtmeths));
    }

    #[test]
    fn freed_container_reports_was_freed_and_kills_wref_deref() {
        // `_free` flips the container's shared `_parentable`
        // storage; `_was_freed` (lltype.py) and `_wref._dereference`
        // (llmemory.py) observe it. Before `_free` the referent is
        // live; after, the weakref dereferences to `None`.
        let s = Struct::_build(
            "gcthing",
            vec![("x".into(), LowLevelType::Signed)],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let target = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();
        let wref = _wref::new(Some(&target));

        assert!(!target._was_freed().unwrap());
        assert!(wref._dereference().unwrap().is_some());

        let _ptr_obj::Struct(container) = target._obj().unwrap() else {
            panic!("gc struct ptr must hold a Struct container");
        };
        container._free();

        assert!(target._was_freed().unwrap());
        assert!(wref._dereference().unwrap().is_none());
    }

    #[test]
    fn inlined_sub_container_is_freed_when_parent_is_freed() {
        // `_struct.__init__` wires `_setparentstructure`
        // on each inlined sub-container (lltype.py); `_was_freed`
        // walks the `_wrparent` chain (lltype.py), so freeing the
        // parent makes the inlined sub-struct report freed too.
        let inner = Struct::new("inner", vec![("x".into(), LowLevelType::Signed)]);
        let outer = Struct::_build(
            "outer",
            vec![("sub".into(), LowLevelType::Struct(Box::new(inner)))],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let parent = malloc(
            LowLevelType::Struct(Box::new(outer)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();

        let _ptr_obj::Struct(parent_container) = parent._obj().unwrap() else {
            panic!("gc struct ptr must hold a Struct container");
        };
        let Ok(LowLevelValue::Struct(sub)) = parent_container._getattr("sub", false) else {
            panic!("inlined sub field must hold a Struct container");
        };

        assert!(!sub._was_freed());
        parent_container._free();
        // The sub-container's own storage was never freed; it reports freed
        // only by walking `_wrparent` to the freed parent.
        assert!(sub._was_freed());
    }

    #[test]
    fn parentlink_returns_parent_container_and_field_index() {
        // `_parentstructure()` / `parentlink` (lltype.py, 1123-1128):
        // an inlined sub-container hands back its enclosing container *object*
        // and the field index it occupies; a top-level allocation has no
        // parent.
        let inner = Struct::new("inner", vec![("x".into(), LowLevelType::Signed)]);
        let outer = Struct::_build(
            "outer",
            vec![("sub".into(), LowLevelType::Struct(Box::new(inner)))],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let parent = malloc(
            LowLevelType::Struct(Box::new(outer)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();
        let parent_obj = parent._obj().unwrap();
        let _ptr_obj::Struct(parent_container) = parent_obj.clone() else {
            panic!("gc struct ptr must hold a Struct container");
        };
        let Ok(LowLevelValue::Struct(sub)) = parent_container._getattr("sub", false) else {
            panic!("inlined sub field must hold a Struct container");
        };

        // A top-level allocation is unparented.
        assert!(matches!(parentlink(&parent_obj), (None, None)));

        // The inlined sub-struct points back at `outer` via field "sub", and
        // the returned parent is the same container object (by identity).
        let (got_parent, got_index) = parentlink(&_ptr_obj::Struct(*sub));
        assert_eq!(got_parent, Some(parent_obj));
        match got_index {
            Some(ParentIndex::Field(name)) => assert_eq!(name, "sub"),
            other => panic!("expected Field(\"sub\"), got {other:?}"),
        }
    }

    #[test]
    fn direct_fieldptr_makes_subarray_over_struct_field() {
        // `direct_fieldptr(structptr, "x")` (lltype.py) → a
        // `Ptr(FixedSizeArray(Signed, 1))` interior pointer whose `getitem(0)`
        // reads the named field; a missing field declines.
        let s = Struct::gc(
            "point",
            vec![
                ("x".into(), LowLevelType::Signed),
                ("y".into(), LowLevelType::Signed),
            ],
        );
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();
        let _ptr_obj::Struct(container) = p._obj().unwrap() else {
            panic!("gc struct ptr must hold a Struct container");
        };
        container._setattr("x", LowLevelValue::Signed(7));

        let fieldptr = direct_fieldptr(&p, "x").unwrap();
        let _ptr_obj::Subarray(sub) = fieldptr._obj().unwrap() else {
            panic!("direct_fieldptr yields a _subarray interior pointer");
        };
        assert_eq!(
            sub.getitem(0, UninitializedOk::False),
            Ok(LowLevelValue::Signed(7))
        );

        assert!(direct_fieldptr(&p, "z").is_err());
    }

    #[test]
    fn subarray_getid_raises() {
        // `_subarray._getid` / `_arraylenref._getid` (lltype.py).
        let s = Struct::gc(
            "point",
            vec![
                ("x".into(), LowLevelType::Signed),
                ("y".into(), LowLevelType::Signed),
            ],
        );
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();
        let fieldptr = direct_fieldptr(&p, "x").unwrap();
        let err = fieldptr
            ._cast_to_int(true)
            .expect_err("subarray _getid raises");
        assert!(err.contains("NotImplementedError"), "{err}");

        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let _ptr_obj::Array(arr) = arrayptr._obj().unwrap() else {
            panic!("array ptr must hold an Array container");
        };
        let lenptr = _arraylenref::_makeptr(Box::new(arr), true);
        let err = lenptr
            ._cast_to_int(true)
            .expect_err("arraylenref _getid raises");
        assert!(err.contains("NotImplementedError"), "{err}");
    }

    #[test]
    fn subarray_makeptr_memoizes_per_parent_and_offset() {
        // `_subarray._cache` (lltype.py): re-deriving the same
        // interior pointer reuses one `_subarray` (so the two fakeaddresses
        // would compare equal); a different field is a distinct container.
        let s = Struct::gc(
            "point",
            vec![
                ("x".into(), LowLevelType::Signed),
                ("y".into(), LowLevelType::Signed),
            ],
        );
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();
        let x1 = direct_fieldptr(&p, "x").unwrap();
        let x2 = direct_fieldptr(&p, "x").unwrap();
        let y1 = direct_fieldptr(&p, "y").unwrap();
        assert_eq!(x1._obj().unwrap(), x2._obj().unwrap());
        assert_ne!(x1._obj().unwrap(), y1._obj().unwrap());
    }

    #[test]
    fn interior_containers_are_shared_and_go_with_their_parent() {
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let mut arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        arrayptr.setitem(0, LowLevelValue::Signed(7)).unwrap();
        // A pointer that is not solid does not keep the subarray. The array
        // does, also after the end of the thread that made the pointer.
        let derive = |arrayptr: &_ptr| {
            let array = arrayptr._obj().unwrap()._as_ptr(false);
            let derived = std::thread::spawn(move || direct_arrayitems(&array).unwrap());
            derived.join().unwrap()
        };
        let items = derive(&arrayptr);
        assert!(!items._solid);
        assert_eq!(items.getitem(0), Ok(LowLevelValue::Signed(7)));
        assert_eq!(items._obj().unwrap(), derive(&arrayptr)._obj().unwrap());

        let _ptr_obj::Array(array) = arrayptr._obj().unwrap() else {
            panic!("array ptr must hold an Array container");
        };
        let lenref = |array: _array| _arraylenref::_makeptr(Box::new(array), true);
        let other = array.clone();
        let made = std::thread::spawn(move || lenref(other)).join().unwrap();
        assert_eq!(made._obj().unwrap(), lenref(array)._obj().unwrap());

        // The subarray goes with an array that nothing else keeps.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let items = direct_arrayitems(&arrayptr).unwrap()._obj().unwrap();
        let weak = WeakContainer::downgrade(&items).unwrap();
        drop(items);
        assert!(weak.upgrade().is_some());
        drop(arrayptr);
        for d in SUBARRAY_CACHE.lock().values_mut() {
            d.remove_dead();
        }
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn weak_key_dictionary_drops_dead_and_freed_keys_when_it_grows() {
        let array = |flavor| {
            let array = match flavor {
                MallocFlavor::Gc => Array::gc(LowLevelType::Signed),
                MallocFlavor::Raw => Array::new(LowLevelType::Signed),
            };
            malloc(LowLevelType::Array(Box::new(array)), Some(1), flavor, true).unwrap()
        };
        let mut d = WeakKeyDictionary::default();
        let kept = array(MallocFlavor::Gc);
        let freed = array(MallocFlavor::Raw);
        *d.setdefault(&kept._obj().unwrap(), || 0) = 7;
        d.setdefault(&freed._obj().unwrap(), || 8);
        free(&freed, "raw", true).unwrap();
        for i in 0..1000 {
            d.setdefault(&array(MallocFlavor::Gc)._obj().unwrap(), || i);
            assert!(d.data.len() <= 16);
        }
        assert_eq!(*d.setdefault(&kept._obj().unwrap(), || 9), 7);
        assert!(d.data.values().all(|(_, value)| *value != 8));
    }

    #[test]
    fn arraylenref_makeptr_memoizes_per_array() {
        // `_arraylenref._cache` (lltype.py): the length pointer of
        // one array is the same container on re-derivation.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let _ptr_obj::Array(arr) = arrayptr._obj().unwrap() else {
            panic!("array ptr must hold an Array container");
        };
        let l1 = _arraylenref::_makeptr(Box::new(arr.clone()), true);
        let l2 = _arraylenref::_makeptr(Box::new(arr), true);
        assert_eq!(l1._obj().unwrap(), l2._obj().unwrap());
    }

    #[test]
    fn ptr_getitem_setitem_through_subarray_interior_pointer() {
        // `_ptr.__getitem__/__setitem__` delegate to `self._obj.getitem/
        // setitem` (lltype.py/1320), so a `direct_fieldptr` _subarray
        // pointer both reads and writes the parent struct field.
        let s = Struct::gc("point", vec![("x".into(), LowLevelType::Signed)]);
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();
        let _ptr_obj::Struct(container) = p._obj().unwrap() else {
            panic!("gc struct ptr must hold a Struct container");
        };
        container._setattr("x", LowLevelValue::Signed(5));

        let mut fieldptr = direct_fieldptr(&p, "x").unwrap();
        assert_eq!(fieldptr.getitem(0).unwrap(), LowLevelValue::Signed(5));
        fieldptr.setitem(0, LowLevelValue::Signed(9)).unwrap();
        // The write lands in the parent struct field, visible both through
        // the parent container and a re-read of the interior pointer.
        assert_eq!(container._getattr("x", false), Ok(LowLevelValue::Signed(9)));
        assert_eq!(fieldptr.getitem(0).unwrap(), LowLevelValue::Signed(9));
    }

    #[test]
    fn direct_ptradd_shifts_backward_into_range() {
        // `direct_ptradd(ptr, n)` (lltype.py) builds a `_subarray`
        // at `base + n` for any sign of the shift; only an out-of-bounds
        // dereference errors. Shift forward to base 2 then back to base 1.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let _ptr_obj::Array(arr) = arrayptr._obj().unwrap() else {
            panic!("array ptr must hold an Array container");
        };
        assert!(arr.setitem(1, LowLevelValue::Signed(20)));

        let items = direct_arrayitems(&arrayptr).unwrap();
        let fwd = direct_ptradd(&items, 2).unwrap();
        let back = direct_ptradd(&fwd, -1).unwrap();
        let _ptr_obj::Subarray(sub) = back._obj().unwrap() else {
            panic!("direct_ptradd yields a _subarray interior pointer");
        };
        assert_eq!(
            sub.getitem(0, UninitializedOk::False),
            Ok(LowLevelValue::Signed(20))
        );
    }

    #[test]
    fn fixup_solid_returns_solid_pointer_to_same_container() {
        // `fixup_solid(p)` (constfold.py) pins the parent of an inlined
        // sub-pointer and returns `container._as_ptr()` — a solid pointer.
        // `_setparentstructure` already applies the `_keepparent` rule
        // (lltype.py) on construction, so the keepalive is already
        // in place; `fixup_solid`'s observable effect here is the solid flag.
        // `_ptr` equality is by container identity, so the result still equals
        // the input. Both a plain array container and a `direct_arrayitems`
        // `_subarray` interior pointer are `_parentable`.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let fixed = fixup_solid(&ConstValue::LLPtr(Box::new(arrayptr.clone()))).unwrap();
        assert_eq!(fixed, arrayptr);
        assert!(fixed._solid);
        let items = direct_arrayitems(&arrayptr).unwrap();
        let fixed_items = fixup_solid(&ConstValue::LLPtr(Box::new(items.clone()))).unwrap();
        assert_eq!(fixed_items, items);
        assert!(fixed_items._solid);
    }

    #[test]
    fn arraylenref_setitem_shrinks_parent_array() {
        // `_arraylenref.setitem(0, smaller)` (lltype.py) shrinks the
        // parent array in place; the length pointer then reads the new length.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let _ptr_obj::Array(arr) = arrayptr._obj().unwrap() else {
            panic!("array ptr must hold an Array container");
        };
        let mut lenptr = _arraylenref::_makeptr(Box::new(arr.clone()), true);
        assert_eq!(lenptr.getitem(0).unwrap(), LowLevelValue::Signed(3));
        lenptr.setitem(0, LowLevelValue::Signed(1)).unwrap();
        assert_eq!(lenptr.getitem(0).unwrap(), LowLevelValue::Signed(1));
        // The shrink is visible through the shared parent container.
        assert_eq!(arr.getlength(), 1);
    }

    #[test]
    fn ptr_getitem_arraylenref_out_of_bounds_errs_not_panics() {
        // `_ptr.__getitem__` bounds-checks via `getbounds()` (lltype.py-
        // 1293) ahead of the container. An `_arraylenref` spans `(0, 1)`, so
        // index 1 is an out-of-bounds error, not the `assert index == 0` panic.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let _ptr_obj::Array(arr) = arrayptr._obj().unwrap() else {
            panic!("array ptr must hold an Array container");
        };
        let lenptr = _arraylenref::_makeptr(Box::new(arr), true);
        assert!(lenptr.getitem(0).is_ok());
        assert!(lenptr.getitem(1).is_err());
    }

    #[test]
    fn ptr_getitem_backward_subarray_index_zero_errs_not_panics() {
        // A backward `direct_ptradd` base shifts the `_subarray` bounds so that
        // index 0 falls below `start` (lltype.py); `_ptr.__getitem__`
        // reports an out-of-bounds error rather than reaching the negative
        // parent index that would panic the container `getitem`.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(3), MallocFlavor::Gc, true).unwrap();
        let items = direct_arrayitems(&arrayptr).unwrap();
        let back = direct_ptradd(&items, -1).unwrap();
        // bounds = (0 - (-1), 3 - (-1)) = (1, 4): index 0 is below start.
        assert!(back.getitem(0).is_err());
        // index 1 reads the parent's item 0 (effective = -1 + 1 = 0).
        assert!(back.getitem(1).is_ok());
        // The items of a pointer into the array are a `_subarray` of a
        // `_subarray`: -1 in the outer one is item 0 of the array.
        let second = direct_ptradd(&items, 1).unwrap();
        let nested = direct_arrayitems(&second).unwrap();
        let mut first = direct_ptradd(&nested, -1).unwrap();
        first.setitem(0, LowLevelValue::Signed(5)).unwrap();
        assert_eq!(arrayptr.getitem(0), Ok(LowLevelValue::Signed(5)));
        assert_eq!(nested.getitem(0), arrayptr.getitem(1));
        assert_eq!(first.getitem(2), arrayptr.getitem(2));
        assert!(first.getitem(3).is_err());
    }

    #[test]
    fn cast_pointer_up_cast_round_trips_through_first_field() {
        // A `GcStruct` whose first inlined field is the base struct models the
        // rclass inheritance layout. A pointer down-cast to the base field
        // up-casts back to the original container (lltype.py).
        let object_t = Struct::gc("object", vec![("typeptr".into(), LowLevelType::Signed)]);
        let sub_t = Struct::gc(
            "subclass",
            vec![
                (
                    "super".into(),
                    LowLevelType::Struct(Box::new(object_t.clone())),
                ),
                ("x".into(), LowLevelType::Signed),
            ],
        );
        let subptr = malloc(
            LowLevelType::Struct(Box::new(sub_t.clone())),
            None,
            MallocFlavor::Gc,
            true,
        )
        .unwrap();

        let object_ptrtype =
            Ptr::from_container_type(LowLevelType::Struct(Box::new(object_t))).unwrap();
        let sub_ptrtype = Ptr::from_container_type(LowLevelType::Struct(Box::new(sub_t))).unwrap();

        // down-cast to the base field, then up-cast back to the subclass.
        let objptr = cast_pointer(&object_ptrtype, &subptr).unwrap();
        let back = cast_pointer(&sub_ptrtype, &objptr).unwrap();
        assert_eq!(back, subptr);
    }

    #[test]
    #[should_panic(expected = "accessing freed container")]
    fn double_free_panics() {
        // `_free` calls `_check` first, so a second `_free`
        // on the same container raises (lltype.py).
        let s = Struct::new("thing", vec![("x".into(), LowLevelType::Signed)]);
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Raw,
            false,
        )
        .unwrap();
        let _ptr_obj::Struct(container) = p._obj().unwrap() else {
            panic!("struct ptr must hold a Struct container");
        };
        container._free();
        container._free();
    }

    #[test]
    #[should_panic(expected = "accessing freed container")]
    fn nonzero_on_freed_pointer_raises() {
        // `__nonzero__` is `_getobj(check=True)` (lltype.py), so a
        // freed pointer raises on truthiness like every other dereference,
        // rather than silently testing not-null.
        let s = Struct::new("thing", vec![("x".into(), LowLevelType::Signed)]);
        let p = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Raw,
            false,
        )
        .unwrap();
        let _ptr_obj::Struct(container) = p._obj().unwrap() else {
            panic!("struct ptr must hold a Struct container");
        };
        container._free();
        let _ = p.nonzero();
    }

    #[test]
    fn array_setitem_trailing_nul_special_case() {
        use crate::flowspace::model::ConstValue;
        // `Array(Char, hints={'extra_item_after_alloc': 1})` like STR.chars:
        // writing '\x00' to the one slot past the end is a no-op success;
        // any other out-of-bounds write fails (lltype.py).
        let with_extra = Array::with_hints(
            LowLevelType::Char,
            vec![("extra_item_after_alloc".into(), ConstValue::Int(1))],
        );
        let arr = build_array(
            ArrayContainer::Array(with_extra),
            vec![LowLevelValue::Char('a'), LowLevelValue::Char('b')],
        );
        assert!(arr.setitem(2, LowLevelValue::Char('\0')));
        assert!(!arr.setitem(2, LowLevelValue::Char('z')));
        assert!(!arr.setitem(3, LowLevelValue::Char('\0')));
        assert!(arr.setitem(1, LowLevelValue::Char('c')));

        // Without the hint, the trailing NUL write is a plain out-of-bounds
        // failure.
        let plain = build_array(
            ArrayContainer::Array(Array::new(LowLevelType::Char)),
            vec![LowLevelValue::Char('a')],
        );
        assert!(!plain.setitem(1, LowLevelValue::Char('\0')));

        // A falsy `extra_item_after_alloc` hint (`0`) does not enable the
        // special case — `.get(...)` truthiness, not key presence.
        let falsy_hint = Array::with_hints(
            LowLevelType::Char,
            vec![("extra_item_after_alloc".into(), ConstValue::Int(0))],
        );
        let falsy = build_array(
            ArrayContainer::Array(falsy_hint),
            vec![LowLevelValue::Char('a')],
        );
        assert!(!falsy.setitem(1, LowLevelValue::Char('\0')));
    }

    #[test]
    #[should_panic(expected = "items: expect")]
    fn array_setitem_rejects_mismatched_item_type() {
        // `assert typeOf(value) == self._TYPE.OF` (lltype.py) — a
        // `Char` write to a `Signed`/`extra_item_after_alloc` array fails the
        // element-type invariant rather than slipping through the trailing-NUL
        // special case.
        use crate::flowspace::model::ConstValue;
        let signed_extra = Array::with_hints(
            LowLevelType::Signed,
            vec![("extra_item_after_alloc".into(), ConstValue::Int(1))],
        );
        let arr = build_array(
            ArrayContainer::Array(signed_extra),
            vec![LowLevelValue::Signed(1)],
        );
        arr.setitem(1, LowLevelValue::Char('\0'));
    }

    #[test]
    fn fakeaddress_eq_compares_underlying_container() {
        // `fakeaddress.__eq__` (llmemory.py): NULL == NULL, NULL is
        // unequal to a live address, and two `Fake` addresses are equal iff
        // they wrap the same underlying container.
        let ptr_t = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        let p = ptr_t._example();
        let same = p.clone(); // same container identity
        let other = ptr_t._example(); // fresh _container_example → distinct identity

        let null = _address::Null;
        let fake = _address::Fake(Box::new(p));
        let fake_same = _address::Fake(Box::new(same));
        let fake_other = _address::Fake(Box::new(other));

        assert!(null._eq(&_address::Null));
        assert!(!null._eq(&fake));
        assert!(!fake._eq(&null));
        assert!(fake._eq(&fake_same));
        assert!(!fake._eq(&fake_other));

        // `__ne__` is the negation of `__eq__`.
        assert!(null._ne(&fake));
        assert!(!fake._ne(&fake_same));
        assert!(fake._ne(&fake_other));
    }

    #[test]
    fn fakeaddress_ordering_null_is_smallest() {
        // `fakeaddress.__lt__`/`__le__`/`__gt__`/`__ge__` (llmemory.py):
        // NULL is the smallest address; two non-NULL addresses cannot be
        // ordered (TypeError → `Err`).
        let ptr_t = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        let null = _address::Null;
        let fake = _address::Fake(Box::new(ptr_t._example()));
        let fake2 = _address::Fake(Box::new(ptr_t._example()));

        assert!(!null.nonzero());
        assert!(fake.nonzero());

        assert_eq!(null._lt(&fake), Ok(true)); // NULL < non-null
        assert_eq!(fake._lt(&null), Ok(false)); // non-null < NULL
        assert_eq!(null._lt(&null), Ok(false)); // NULL < NULL
        assert!(fake._lt(&fake2).is_err()); // two non-NULL → TypeError

        assert_eq!(fake._ge(&null), Ok(true)); // not (non-null < NULL)
        assert_eq!(null._le(&fake), Ok(true)); // NULL <= non-null
        assert_eq!(fake._gt(&null), Ok(true)); // non-null > NULL
        assert!(fake._le(&fake2).is_err()); // composes the un-orderable `<`
    }

    #[test]
    fn fakeaddress_delta_zero_when_equal_else_typeerror() {
        // `fakeaddress.__sub__` (llmemory.py), fakeaddress arm: equal
        // addresses subtract to 0; distinct addresses raise TypeError (`Err`).
        let ptr_t = Ptr {
            TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
        };
        let p = ptr_t._example();
        let fake = _address::Fake(Box::new(p.clone()));
        let fake_same = _address::Fake(Box::new(p));
        let fake_other = _address::Fake(Box::new(ptr_t._example()));

        assert_eq!(_address::Null._delta(&_address::Null), Ok(0));
        assert_eq!(fake._delta(&fake_same), Ok(0));
        assert!(fake._delta(&fake_other).is_err());
    }

    #[test]
    fn hidden_opaque_eq_hash_by_normalized_container() {
        // lltype.py __eq__ — two `'hidden'` opaques wrapping the same
        // allocation compare equal and hash equal despite distinct opaque
        // `_identity`; a different allocation is unequal.
        use std::collections::hash_map::DefaultHasher;
        let opaque_hash = |o: &_opaque| {
            let mut h = DefaultHasher::new();
            o.hash(&mut h);
            h.finish()
        };
        let s = Struct::_build(
            "gcs",
            vec![("x".into(), LowLevelType::Signed)],
            GcKind::Gc,
            vec![],
            vec![],
            true,
        );
        let LowLevelType::Ptr(opaque_ptr_t) = WEAKREF_PTR.clone() else {
            panic!("WEAKREF_PTR must be a Ptr");
        };
        let make_hidden = |ty: &LowLevelType| {
            let p = malloc(ty.clone(), None, MallocFlavor::Gc, true).unwrap();
            let op = cast_opaque_ptr(&opaque_ptr_t, &p).unwrap();
            let _ptr_obj::Opaque(o) = op._obj().unwrap() else {
                panic!("cast_opaque_ptr must yield an opaque container");
            };
            o
        };

        let struct_ty = LowLevelType::Struct(Box::new(s));
        let p = malloc(struct_ty.clone(), None, MallocFlavor::Gc, true).unwrap();
        let o1 = {
            let _ptr_obj::Opaque(o) = cast_opaque_ptr(&opaque_ptr_t, &p).unwrap()._obj().unwrap()
            else {
                panic!("opaque");
            };
            o
        };
        let o2 = {
            let _ptr_obj::Opaque(o) = cast_opaque_ptr(&opaque_ptr_t, &p).unwrap()._obj().unwrap()
            else {
                panic!("opaque");
            };
            o
        };
        // Distinct opaque objects, same underlying allocation.
        assert_ne!(o1.identity(), o2.identity());
        assert_eq!(o1, o2);
        assert_eq!(opaque_hash(&o1), opaque_hash(&o2));

        // A separate allocation normalizes to a different container.
        let o3 = make_hidden(&struct_ty);
        assert_ne!(o1, o3);
    }

    #[test]
    fn length_of_simple_gcarray_from_opaque_reads_hidden_array_length() {
        // `lltype.py length_of_simple_gcarray_from_opaque`: a GcArray
        // hidden behind GCREF reports `container.getlength()`; a non-opaque
        // pointer is rejected.
        let array_ty = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let arrayptr = malloc(array_ty, Some(8), MallocFlavor::Gc, true).unwrap();
        let LowLevelType::Ptr(gcref_t) = &*GCREF else {
            panic!("GCREF must be a Ptr");
        };
        let opaque = cast_opaque_ptr(gcref_t, &arrayptr).unwrap();
        assert_eq!(length_of_simple_gcarray_from_opaque(&opaque).unwrap(), 8);

        let err = length_of_simple_gcarray_from_opaque(&arrayptr).unwrap_err();
        assert!(
            err.contains("expected a GcOpaqueType"),
            "non-opaque pointer must be rejected, got {err}"
        );
    }

    #[test]
    fn module_level_parity_maps_keep_upstream_names() {
        assert_eq!(*NFOUND, "NFOUND");
        assert_eq!(STRUCT_BY_FLAVOR.get("raw"), Some(&"Struct"));
        assert_eq!(STRUCT_BY_FLAVOR.get("gc"), Some(&"GcStruct"));
        assert_eq!(FORWARDREF_BY_FLAVOR.get("raw"), Some(&"ForwardReference"));
        assert_eq!(
            FORWARDREF_BY_FLAVOR.get("prebuilt"),
            Some(&"FuncForwardReference")
        );
        assert_eq!(
            _numbertypes.lock().get(&KnownType::Int),
            Some(&LowLevelType::Signed)
        );
        assert_eq!(
            _numbertypes.lock().get(&KnownType::Rint),
            Some(&LowLevelType::Signed)
        );
        assert_eq!(
            build_number(None, KnownType::Rint).unwrap(),
            LowLevelType::Signed
        );
        assert_eq!(
            build_number(None, KnownType::Rint).unwrap(),
            build_number(None, KnownType::Int).unwrap()
        );
        assert_eq!(
            _numbertypes.lock().get(&KnownType::Ruint),
            Some(&LowLevelType::Unsigned)
        );
        assert_eq!(_to_primitive.get("Char"), Some(&"chr"));
        assert_eq!(_to_primitive.get("Signed"), Some(&"int"));

        let _state = State;
        let _uninit = _uninitialized {
            TYPE: LowLevelType::Signed,
        };
        let typedef = Typedef::new(LowLevelType::Signed, Some("SignedAlias".into()));
        assert_eq!(typedef.OF, LowLevelType::Signed);
        let _err = UninitializedMemoryAccess;
        let _entry = _ptrEntry;
        let method = staticAdtMethod::new("adt");
        assert_eq!(method.get(), &"adt");
        assert_eq!(typeMethod(7), 7);
    }

    #[test]
    fn longlong_is_signed_when_the_word_is_64_bit() {
        assert_eq!(crate::rlib::rarithmetic::long_bit(), 64);
        assert_eq!(signed_long_long(), LowLevelType::Signed);
        assert_eq!(unsigned_long_long(), LowLevelType::Unsigned);
        assert_eq!(signed_long_long_for(8), LowLevelType::Signed);
        assert_eq!(unsigned_long_long_for(8), LowLevelType::Unsigned);
        assert_eq!(
            _numbertypes.lock().get(&KnownType::LongLong),
            Some(&LowLevelType::Signed)
        );
        assert_eq!(
            _numbertypes.lock().get(&KnownType::ULongLong),
            Some(&LowLevelType::Unsigned)
        );
        assert_eq!(
            build_number(None, KnownType::LongLong).unwrap(),
            LowLevelType::Signed
        );
        assert_eq!(
            build_number(None, crate::rlib::rarithmetic::r_longlong()).unwrap(),
            LowLevelType::Signed
        );
        assert_eq!(
            build_number(None, crate::rlib::rarithmetic::r_ulonglong()).unwrap(),
            LowLevelType::Unsigned
        );
    }

    #[test]
    fn longlong_is_a_distinct_number_when_the_word_is_32_bit() {
        assert_eq!(signed_long_long_for(4), LowLevelType::SignedLongLong);
        assert_eq!(unsigned_long_long_for(4), LowLevelType::UnsignedLongLong);
    }

    #[test]
    fn deferred_lltype_helpers_name_the_original_surface() {
        let err = ann_cast_primitive().expect_err("ann_cast_primitive lowering is deferred");
        assert!(err.is_missing_rtype_operation());
        assert!(err.to_string().contains("ann_cast_primitive"));

        let err = ann_runtime_type_info().expect_err("runtime analyzer is deferred");
        assert!(err.is_missing_rtype_operation());
        assert!(err.to_string().contains("ann_runtime_type_info"));

        let err = dissect_ll_instance().expect_err("dissection helper is deferred");
        assert!(err.is_missing_rtype_operation());
        assert!(err.to_string().contains("dissect_ll_instance"));
    }

    #[test]
    fn cast_whatever_bool_true_to_signed_is_one() {
        let got = _cast_whatever(&LowLevelType::Signed, &ConstValue::Bool(true))
            .expect("Bool → Signed is cast_primitive");
        assert_eq!(got, ConstValue::Int(1));
    }

    #[test]
    fn cast_whatever_signed_minus_one_to_unsigned_is_u64_max() {
        let got = _cast_whatever(&LowLevelType::Unsigned, &ConstValue::Int(-1))
            .expect("Signed → Unsigned is r_uint wrap");
        assert_eq!(got, ConstValue::UInt(u64::MAX));
    }

    #[test]
    fn cast_ptr_to_int_handles_null_tagged_and_live_pointer() {
        let s = Struct::new("thing", vec![("x".into(), LowLevelType::Signed)]);
        let ptr_t = Ptr {
            TO: PtrTarget::Struct(s.clone()),
        };

        let null = nullptr(LowLevelType::Struct(Box::new(s.clone()))).unwrap();
        assert_eq!(cast_ptr_to_int(&null), Ok(0));

        let tagged = cast_int_to_ptr(&ptr_t, 17).unwrap();
        assert_eq!(cast_ptr_to_int(&tagged), Ok(17));

        let live = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Raw,
            false,
        )
        .unwrap();
        let _ptr_obj::Struct(s) = live._obj().unwrap() else {
            panic!("live pointer must expose a struct container");
        };
        assert_eq!(cast_ptr_to_int(&live), Ok(s.identity() as i64));

        let live2 = _ptr::new_with_solid(live._TYPE.clone(), live._obj0_value(), live._solid);
        assert_ne!(live._hashable_identity(), live2._hashable_identity());
        assert_eq!(cast_ptr_to_int(&live), cast_ptr_to_int(&live2));
    }

    fn standalone_child_and_parent_ptr() -> (_ptr, Ptr, Ptr) {
        let child = Struct::gc_rtti("child_cast", vec![("x".into(), LowLevelType::Signed)]);
        let child_t = LowLevelType::Struct(Box::new(child));
        let parent = Struct::gc_rtti(
            "parent_cast",
            vec![
                ("super".into(), child_t.clone()),
                ("y".into(), LowLevelType::Signed),
            ],
        );
        let parent_t = LowLevelType::Struct(Box::new(parent));
        let child_ptr = Ptr::from_container_type(child_t.clone()).unwrap();
        let parent_ptr = Ptr::from_container_type(parent_t).unwrap();
        let live = malloc(child_t, None, MallocFlavor::Gc, true).unwrap();
        (live, child_ptr, parent_ptr)
    }

    #[test]
    fn cast_to_standalone_child_widens_to_trash_as_runtime_error() {
        let (live, _child_ptr, parent_ptr) = standalone_child_and_parent_ptr();
        let err = live
            ._cast_to(&parent_ptr)
            .expect_err("up-cast needs a parent");
        assert!(
            matches!(err, CastWhateverError::RuntimeError(ref msg) if msg.contains("widening to trash")),
            "standalone child up-cast is RuntimeError, got {err:?}"
        );
    }

    #[test]
    fn cast_to_delayed_pointer_is_delayed_pointer_error() {
        let (_live, child_ptr, parent_ptr) = standalone_child_and_parent_ptr();
        let delayed = _ptr::new(child_ptr, Err(DelayedPointer));
        let err = delayed
            ._cast_to(&parent_ptr)
            .expect_err("delayed _obj raises DelayedPointer");
        assert_eq!(err, CastWhateverError::DelayedPointer);
    }

    #[test]
    fn type_error_and_value_error_are_distinct_cast_errors() {
        let type_err = _cast_whatever(&LowLevelType::Signed, &ConstValue::None)
            .expect_err("None is not a primitive");
        assert!(
            matches!(type_err, CastWhateverError::TypeError(_)),
            "None → Signed is TypeError, got {type_err:?}"
        );
        let value_err = cast_primitive(&LowLevelType::Char, &ConstValue::Int(256))
            .expect_err("chr(256) is out of range");
        assert!(
            matches!(value_err, CastWhateverError::ValueError(_)),
            "chr(256) is ValueError, got {value_err:?}"
        );
        assert_ne!(
            std::mem::discriminant(&type_err),
            std::mem::discriminant(&value_err)
        );
    }

    #[test]
    fn cast_primitive_float_to_singlefloat_round_trips() {
        let res = cast_primitive(&LowLevelType::SingleFloat, &ConstValue::float(2.1))
            .expect("Float → SingleFloat");
        let ConstValue::SingleFloat(bits) = res else {
            panic!("expected r_singlefloat, got {res:?}");
        };
        assert_eq!(
            bits,
            crate::rlib::rarithmetic::r_singlefloat_bits(2.1).expect("2.1 packs"),
            "struct.pack('f', 2.1) bits"
        );
        assert_eq!(typeOf_const(&res).unwrap(), LowLevelType::SingleFloat);
        let back = cast_primitive(&LowLevelType::Float, &res).expect("SingleFloat → Float");
        assert_eq!(
            back,
            ConstValue::float(f32::from_bits(bits) as f64),
            "float(r_singlefloat(2.1))"
        );
        let long = cast_primitive(&LowLevelType::LongFloat, &ConstValue::float(2.1))
            .expect("Float → LongFloat");
        assert_eq!(long, ConstValue::LongFloat(2.1f64.to_bits()));
        assert_eq!(typeOf_const(&long).unwrap(), LowLevelType::LongFloat);
    }

    #[test]
    fn cast_primitive_float_to_signed_uses_long_then_mask() {
        let two_pow_128 =
            cast_primitive(&LowLevelType::Signed, &ConstValue::float(2.0f64.powi(128)))
                .expect("2.0**128 → Signed");
        assert_eq!(two_pow_128, ConstValue::Int(0));
        let neg =
            cast_primitive(&LowLevelType::Signed, &ConstValue::float(-1.5)).expect("-1.5 → Signed");
        assert_eq!(neg, ConstValue::Int(-1));
        let nan = cast_primitive(&LowLevelType::Signed, &ConstValue::float(f64::NAN))
            .expect_err("NaN raises");
        assert!(
            matches!(nan, CastWhateverError::ValueError(_)),
            "long(NaN) is ValueError, got {nan:?}"
        );
        let inf = cast_primitive(&LowLevelType::Signed, &ConstValue::float(f64::INFINITY))
            .expect_err("inf raises");
        assert!(
            matches!(inf, CastWhateverError::OverflowError(_)),
            "long(inf) is OverflowError, got {inf:?}"
        );
    }

    #[test]
    fn cast_primitive_singlefloat_to_signed_is_error() {
        // `cast_primitive`: `long(value)` only for a Float source.
        // `r_singlefloat` has no integer conversion.
        let err = cast_primitive(
            &LowLevelType::Signed,
            &ConstValue::SingleFloat(1.5f32.to_bits()),
        )
        .expect_err("cast_primitive(Signed, r_singlefloat(1.5))");
        assert!(
            matches!(err, CastWhateverError::TypeError(_)),
            "r_singlefloat → Signed is TypeError, got {err:?}"
        );
    }

    #[test]
    fn cast_primitive_char_out_of_range_is_value_error() {
        let err = cast_primitive(&LowLevelType::Char, &ConstValue::Int(-1))
            .expect_err("chr(-1) is out of range");
        assert!(
            matches!(err, CastWhateverError::ValueError(ref msg) if msg.contains("chr()")),
            "got {err:?}"
        );
        let err = cast_primitive(&LowLevelType::UniChar, &ConstValue::Int(0x110000))
            .expect_err("unichr(0x110000) is out of range");
        assert!(
            matches!(err, CastWhateverError::ValueError(ref msg) if msg.contains("unichr()")),
            "got {err:?}"
        );
    }

    #[test]
    fn cast_primitive_huge_float_bool_is_true_and_char_raises() {
        let huge = ConstValue::float(2.0f64.powi(128));
        let b = cast_primitive(&LowLevelType::Bool, &huge).expect("bool(long(2.0**128))");
        assert_eq!(b, ConstValue::Bool(true));
        let err = cast_primitive(&LowLevelType::Char, &huge).expect_err("chr(2**128)");
        assert!(
            matches!(
                err,
                CastWhateverError::OverflowError(_) | CastWhateverError::ValueError(_)
            ),
            "chr of a huge long raises, got {err:?}"
        );
        let err = cast_primitive(&LowLevelType::UniChar, &huge).expect_err("unichr(2**128)");
        assert!(
            matches!(
                err,
                CastWhateverError::OverflowError(_) | CastWhateverError::ValueError(_)
            ),
            "unichr of a huge long raises, got {err:?}"
        );
    }

    #[test]
    fn number_cast_signed_size_follows_signed_and_longlong() {
        let u32max = ConstValue::UInt(0xffff_ffff);
        let signed = cast_primitive(&LowLevelType::Signed, &u32max).expect("Unsigned → Signed");
        if crate::layout::target_signed_size() == 4 {
            assert_eq!(signed, ConstValue::Int(-1));
        } else {
            assert_eq!(signed, ConstValue::Int(0xffff_ffff));
        }
        let longlong =
            cast_primitive(&LowLevelType::SignedLongLong, &u32max).expect("→ SignedLongLong");
        assert_eq!(longlong, ConstValue::Int(0xffff_ffff));
        let signed_max = cast_primitive(&LowLevelType::Signed, &ConstValue::UInt(u64::MAX))
            .expect("u64::MAX → Signed");
        let expect = if crate::layout::target_signed_size() == 8 {
            u64::MAX as i64
        } else {
            -1
        };
        assert_eq!(signed_max, ConstValue::Int(expect));
    }

    #[test]
    fn signed_longlonglong_rejects_unsigned_two_pow_127() {
        let err = cast_primitive(
            &LowLevelType::SignedLongLongLong,
            &ConstValue::UInt128(1u128 << 127),
        )
        .expect_err("2**127 does not fit in signed 128-bit");
        assert!(
            matches!(err, CastWhateverError::OverflowError(_)),
            "signed_int.__new__ is OverflowError, got {err:?}"
        );
        let min = cast_primitive(
            &LowLevelType::SignedLongLongLong,
            &ConstValue::Int128(i128::MIN),
        )
        .expect("i128::MIN fits");
        assert_eq!(min, ConstValue::Int128(i128::MIN));
    }

    #[test]
    fn r_singlefloat_overflow_is_overflow_error() {
        let err = cast_primitive(&LowLevelType::SingleFloat, &ConstValue::float(1e300))
            .expect_err("struct.pack('f', 1e300)");
        assert!(
            matches!(err, CastWhateverError::OverflowError(_)),
            "r_singlefloat overflow is OverflowError, got {err:?}"
        );
        let inf = cast_primitive(
            &LowLevelType::SingleFloat,
            &ConstValue::float(f64::INFINITY),
        )
        .expect("inf packs");
        let ConstValue::SingleFloat(bits) = inf else {
            panic!("expected SingleFloat, got {inf:?}");
        };
        assert!(f32::from_bits(bits).is_infinite());
    }

    #[test]
    fn cast_primitive_unichar_accepts_surrogate() {
        let res = cast_primitive(&LowLevelType::UniChar, &ConstValue::Int(0xD800))
            .expect("unichr(0xD800) is a surrogate code point");
        assert_eq!(res, ConstValue::UniChar(0xD800));
        assert_eq!(typeOf_const(&res).unwrap(), LowLevelType::UniChar);
    }

    #[test]
    #[should_panic(expected = "len(val) == 1")]
    fn typeof_byte_string_asserts_length_one() {
        let _ = typeOf_const(&ConstValue::ByteStr(b"ab".to_vec()));
    }

    #[test]
    #[should_panic(expected = "len(val) == 1")]
    fn typeof_unicode_string_asserts_length_one() {
        let _ = typeOf_const(&ConstValue::UniStr("ab".into()));
    }

    #[test]
    fn typeof_fallback_formats_type_name() {
        let err =
            typeOf_const(&ConstValue::Dict(Default::default())).expect_err("a dict has no lltype");
        assert_eq!(err.to_string(), "typeOf('dict object')");
    }

    #[test]
    fn cast_whatever_bool_of_null_address_is_false() {
        let got = _cast_whatever(&LowLevelType::Bool, &ConstValue::LLAddress(_address::Null))
            .expect("Address is a Primitive; bool(NULL) is False");
        assert_eq!(got, ConstValue::Bool(false));
    }

    #[test]
    fn cast_whatever_unsigned_zero_to_voidp_is_null() {
        let got = _cast_whatever(&*super::super::rffi::VOIDP, &ConstValue::UInt(0))
            .expect("rffi.cast(VOIDP, 0) is nullptr");
        let ConstValue::LLPtr(ptr) = got else {
            panic!("expected a VOIDP pointer, got {got:?}");
        };
        assert!(!ptr.nonzero(), "unsigned 0 → VOIDP is null");
        assert_eq!(
            LowLevelType::Ptr(Box::new(ptr._TYPE.clone())),
            *super::super::rffi::VOIDP
        );
    }

    #[test]
    fn cast_whatever_raw_ptr_to_signed_is_address_as_int() {
        use super::super::llmemory::{cast_int_value_to_adr, cast_ptr_to_adr};
        let s = Struct::new("raw_thing", vec![("x".into(), LowLevelType::Signed)]);
        let live = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Raw,
            false,
        )
        .unwrap();
        let got = _cast_whatever(
            &LowLevelType::Signed,
            &ConstValue::LLPtr(Box::new(live.clone())),
        )
        .expect("raw Ptr → Signed is cast_adr_to_int(..., 'symbolic')");
        let ConstValue::AddressAsInt(adr) = &got else {
            panic!("expected AddressAsInt, got {got:?}");
        };
        assert_eq!(**adr, cast_ptr_to_adr(&live));
        assert_eq!(cast_int_value_to_adr(&got).as_ref(), Some(&**adr));
    }

    #[test]
    fn cast_whatever_ptr_to_address_normalizes() {
        use super::super::llmemory::cast_ptr_to_adr;
        let s = Struct::new("adr_thing", vec![("x".into(), LowLevelType::Signed)]);
        let live = malloc(
            LowLevelType::Struct(Box::new(s)),
            None,
            MallocFlavor::Raw,
            false,
        )
        .unwrap();
        let got = _cast_whatever(
            &LowLevelType::Address,
            &ConstValue::LLPtr(Box::new(live.clone())),
        )
        .expect("Ptr → Address is _cast_to_adr");
        assert_eq!(got, ConstValue::LLAddress(cast_ptr_to_adr(&live)));
    }

    #[test]
    fn cast_whatever_null_and_intcast_address_to_ptr() {
        let s = Struct::new("from_adr", vec![("x".into(), LowLevelType::Signed)]);
        let t = LowLevelType::Struct(Box::new(s));
        let ptr_t = Ptr::from_container_type(t.clone()).unwrap();
        let tgt = LowLevelType::Ptr(Box::new(ptr_t));
        let null = _cast_whatever(&tgt, &ConstValue::LLAddress(_address::Null))
            .expect("NULL address → nullptr");
        let ConstValue::LLPtr(p) = null else {
            panic!("expected nullptr, got {null:?}");
        };
        assert!(!p.nonzero());
        let zero = _cast_whatever(&tgt, &ConstValue::LLAddress(_address::IntCast(0)))
            .expect("IntCast(0) rebuilds NULL then nullptr");
        let ConstValue::LLPtr(p0) = zero else {
            panic!("expected nullptr from IntCast(0), got {zero:?}");
        };
        assert!(!p0.nonzero());
    }

    #[test]
    fn number_build_cast_contains_and_defl() {
        let uchar = crate::rlib::rarithmetic::built_rint("r_uchar", false, 8);
        let schar = crate::rlib::rarithmetic::built_rint("r_schar", true, 8);
        let bits24 = match crate::rlib::rarithmetic::build_int(Some("r_uint24"), false, 24, true)
            .unwrap_or_else(|e| panic!("{e}"))
        {
            KnownType::RInt(c) => c,
            other => panic!("expected RInt, got {other:?}"),
        };

        let uchar_ty = build_number(Some("UCHAR"), KnownType::RInt(uchar)).unwrap();
        match &uchar_ty {
            LowLevelType::Number(n) => assert_eq!(n._name, "UCHAR"),
            other => panic!("expected Number, got {other:?}"),
        }
        let again = build_number(None, KnownType::RInt(uchar)).unwrap();
        assert_eq!(uchar_ty, again);
        assert_ne!(uchar_ty, LowLevelType::Unsigned);

        let err = build_number(None, KnownType::RInt(bits24)).unwrap_err();
        assert!(err.contains("ValueError"), "unregistered Number: {err}");

        assert_eq!(
            cast_primitive(&uchar_ty, &ConstValue::Int(-1)).unwrap(),
            ConstValue::rint(uchar, 255)
        );
        assert_eq!(
            cast_primitive(&LowLevelType::Signed, &ConstValue::rint(uchar, 200)).unwrap(),
            ConstValue::Int(200)
        );

        let schar_ty = build_number(Some("SCHAR"), KnownType::RInt(schar)).unwrap();
        let overflow = cast_primitive(&schar_ty, &ConstValue::Int(128)).unwrap_err();
        assert_eq!(
            overflow.to_string(),
            "128 does not fit in signed 8-bit integer"
        );

        assert_eq!(uchar_ty.normalized(), LowLevelType::Unsigned);
        assert_eq!(schar_ty.normalized(), LowLevelType::Signed);
        assert_eq!(LowLevelType::Signed.normalized(), LowLevelType::Signed);
        match &uchar_ty {
            LowLevelType::Number(n) => {
                assert_eq!(n.normalized(), LowLevelType::Unsigned);
            }
            other => panic!("expected Number, got {other:?}"),
        }

        assert!(uchar_ty.contains_value(&ConstValue::rint(uchar, 1)));
        assert!(!uchar_ty.contains_value(&ConstValue::Int(1)));

        match uchar_ty._defl() {
            LowLevelValue::Number(n, 0) => assert_eq!(n._name, "UCHAR"),
            other => panic!("expected Number(_, 0), got {other:?}"),
        }
    }

    #[test]
    fn cast_primitive_signed_number_keeps_uint128_magnitude() {
        let schar_ty = (*crate::translator::rtyper::lltypesystem::rffi::SIGNEDCHAR).clone();
        let err = cast_primitive(&schar_ty, &ConstValue::UInt128(u128::MAX))
            .expect_err("u128::MAX does not fit in SIGNEDCHAR");
        assert_eq!(
            err.to_string(),
            format!("{u} does not fit in signed 8-bit integer", u = u128::MAX)
        );
        let minus_one =
            cast_primitive(&schar_ty, &ConstValue::Int(-1)).expect("-1 fits SIGNEDCHAR");
        match (&schar_ty, minus_one) {
            (LowLevelType::Number(n), ConstValue::RInt(c, v, _)) => {
                assert_eq!(c, n._type);
                assert_eq!(v, crate::rlib::rarithmetic::RIntPayload::Small(-1));
            }
            other => panic!("expected RInt(-1), got {other:?}"),
        }
    }

    #[test]
    fn typeof_const_long_raises_overflow_error() {
        let fits_longlong = ConstValue::Long(BigInt::from(1i64 << 62));
        let err = typeOf_const(&fits_longlong).expect_err("typeOf long that fits longlongmask");
        assert_eq!(
            err.to_string(),
            "integer 4611686018427387904 is out of bounds for Signed (it would fit SignedLongLong, but we won't implicitly return SignedLongLong for typeOf(4611686018427387904) where type(4611686018427387904) is long)"
        );
        let huge: BigInt = BigInt::from(1) << 200;
        let err = typeOf_const(&ConstValue::Long(huge.clone())).expect_err("typeOf huge long");
        assert_eq!(err.to_string(), format!("integer {huge} is out of bounds"));
    }

    #[test]
    fn truncated_from_const_long_overflow_uses_destination_bits() {
        let schar = crate::rlib::rarithmetic::built_rint("r_schar_long_trunc", true, 8);
        let ty = build_number(Some("SCHAR_LONG_TRUNC"), KnownType::RInt(schar))
            .unwrap_or_else(|e| panic!("{e}"));
        let n: BigInt = BigInt::from(1) << 200;
        let value = ConstValue::Long(n.clone());
        truncated_from_const(&value).expect("Long truncates as unbounded long(value)");
        let err = number_cast(&ty, &value).expect_err("signed_int.__new__ OverflowError");
        assert_eq!(
            err.to_string(),
            crate::rlib::rarithmetic::signed_int_overflow_message(&n, 8)
        );
    }

    #[test]
    fn unsigned_128_forced_number_reads_as_unsigned() {
        let class =
            match crate::rlib::rarithmetic::build_int(Some("r_u128_forced"), false, 128, true)
                .unwrap_or_else(|e| panic!("{e}"))
            {
                KnownType::RInt(c) => c,
                other => panic!("expected RInt, got {other:?}"),
            };
        let ty = build_number(Some("U128FORCED"), KnownType::RInt(class))
            .unwrap_or_else(|e| panic!("{e}"));
        let held = ConstValue::rint(class, u128::MAX as i128);
        assert_eq!(typeOf_const(&held).unwrap(), ty);

        let as_float =
            cast_primitive(&LowLevelType::Float, &held).expect("unsigned Number → Float");
        assert_eq!(as_float, ConstValue::float(u128::MAX as f64));
        assert_eq!(u128::MAX as f64, 3.402823669209385e38);

        let as_unsigned =
            cast_primitive(&LowLevelType::Unsigned, &held).expect("truncated_from_const unsigned");
        assert_eq!(as_unsigned, ConstValue::UInt(u128::MAX as usize as u64));
    }

    #[test]
    fn number_normalized_widens_uchar_to_unsigned() {
        use crate::translator::rtyper::lltypesystem::rffi;
        assert_eq!(rffi::UCHAR.normalized(), LowLevelType::Unsigned);
        assert_eq!(rffi::SIGNEDCHAR.normalized(), LowLevelType::Signed);
        assert_eq!(LowLevelType::Signed.normalized(), LowLevelType::Signed);
    }

    #[test]
    fn cast_primitive_float_pow128_to_short_reports_full_integer() {
        let short = (*crate::translator::rtyper::lltypesystem::rffi::SHORT).clone();
        let bits = match &short {
            LowLevelType::Number(n) => n._type.bits,
            other => panic!("SHORT is a Number, got {other:?}"),
        };
        let t = f64_trunc_toward_zero(2.0f64.powi(128)).expect("2**128 truncates");
        assert_eq!(
            t.exact_int_display(),
            "340282366920938463463374607431768211456"
        );
        let err = cast_primitive(&short, &ConstValue::float(2.0f64.powi(128)))
            .expect_err("2**128 → SHORT");
        assert_eq!(
            err.to_string(),
            format!(
                "340282366920938463463374607431768211456 does not fit in signed {bits}-bit integer"
            )
        );
        let neg = cast_primitive(&short, &ConstValue::float(-(2.0f64.powi(128))))
            .expect_err("-2**128 → SHORT");
        assert_eq!(
            neg.to_string(),
            format!(
                "-340282366920938463463374607431768211456 does not fit in signed {bits}-bit integer"
            )
        );
    }

    #[test]
    fn struct_immutable_field_returns_ranking_union() {
        use crate::translator::rtyper::rclass::{
            FieldListAccessor, IR_IMMUTABLE, IR_IMMUTABLE_ARRAY, IR_QUASIIMMUTABLE,
        };
        use std::collections::HashMap;
        use std::sync::Arc;

        let mut body = Struct::gc(
            "S",
            vec![
                ("a".into(), LowLevelType::Signed),
                ("q".into(), LowLevelType::Signed),
                ("arr".into(), LowLevelType::Signed),
            ],
        );
        let mut fields = HashMap::new();
        fields.insert("a".into(), IR_IMMUTABLE);
        fields.insert("q".into(), IR_QUASIIMMUTABLE);
        fields.insert("arr".into(), IR_IMMUTABLE_ARRAY);
        let accessor = Arc::new(parking_lot::Mutex::new(FieldListAccessor::default()));
        body._hints = frozendict::new(vec![(
            "immutable_fields".into(),
            ConstValue::Opaque(crate::flowspace::model::OpaqueConst::from_arc(Arc::clone(
                &accessor,
            ))),
        )]);
        accessor
            .lock()
            .initialize(LowLevelType::Struct(Box::new(body.clone())), fields);

        let a = body._immutable_field("a");
        assert!(a.is_truthy() && a.is_declared());
        assert_eq!(a.ranking(), Some(IR_IMMUTABLE));

        let q = body._immutable_field("q");
        assert!(!q.is_truthy() && q.is_declared());
        assert_eq!(q.ranking(), Some(IR_QUASIIMMUTABLE));

        let arr = body._immutable_field("arr");
        assert!(arr.is_truthy() && arr.is_declared());
        assert_eq!(arr.ranking(), Some(IR_IMMUTABLE_ARRAY));

        let missing = body._immutable_field("missing");
        assert!(matches!(missing, ImmutableField::False));
        assert!(!missing.is_truthy() && !missing.is_declared());
    }

    #[test]
    fn struct_immutable_field_reads_dict_rank_names() {
        use crate::translator::rtyper::rclass::{
            IR_IMMUTABLE, IR_IMMUTABLE_ARRAY, IR_QUASIIMMUTABLE,
        };

        let mut body = Struct::gc(
            "S",
            vec![
                ("a".into(), LowLevelType::Signed),
                ("q".into(), LowLevelType::Signed),
                ("arr".into(), LowLevelType::Signed),
            ],
        );
        let mut dict = indexmap::IndexMap::new();
        dict.insert(ConstValue::byte_str("a"), ConstValue::byte_str("immutable"));
        dict.insert(
            ConstValue::byte_str("q"),
            ConstValue::byte_str("quasiimmutable"),
        );
        dict.insert(
            ConstValue::byte_str("arr"),
            ConstValue::byte_str("immutable_array"),
        );
        body._hints = frozendict::new(vec![(
            "immutable_fields".into(),
            ConstValue::Dict(std::sync::Arc::new(dict)),
        )]);

        let a = body._immutable_field("a");
        assert!(a.is_truthy() && a.is_declared());
        assert_eq!(a.ranking(), Some(IR_IMMUTABLE));

        let q = body._immutable_field("q");
        assert!(!q.is_truthy() && q.is_declared());
        assert_eq!(q.ranking(), Some(IR_QUASIIMMUTABLE));

        let arr = body._immutable_field("arr");
        assert!(arr.is_truthy() && arr.is_declared());
        assert_eq!(arr.ranking(), Some(IR_IMMUTABLE_ARRAY));

        let missing = body._immutable_field("missing");
        assert!(matches!(missing, ImmutableField::False));
        assert!(!missing.is_truthy() && !missing.is_declared());
    }

    #[test]
    fn struct_immutable_hint_is_true_for_any_field() {
        let body = Struct::gc_with_hints(
            "S",
            vec![("x".into(), LowLevelType::Signed)],
            vec![("immutable".into(), ConstValue::Bool(true))],
        );
        for name in ["x", "absent"] {
            let answer = body._immutable_field(name);
            assert!(matches!(answer, ImmutableField::True));
            assert!(answer.is_truthy() && answer.is_declared());
        }
    }
}
