//! Bookkeeper — central state carrier for the annotator.
//!
//! RPython upstream: `rpython/annotator/bookkeeper.py` (614 LOC).
//!
//! Structural port of `immutablevalue` / `newlist` / `newdict` and the
//! descriptor / class machinery (`descs`, `classdefs`, `methoddescs`,
//! `emulated_pbc_calls`, `frozenpbc_attr_families`, …). Fields not yet
//! landed are documented at the site that still dispatches through the
//! deferred branch.
//!
//! ## Dependency-blocked paths
//!
//! * `immutablevalue(HostObject)` — the `extregistry.is_registered(x)`
//!   branch (bookkeeper.py) is wired in
//!   [`Self::immutablevalue_hostobject`] via
//!   [`crate::translator::rtyper::extregistry::is_registered`]; per-entry
//!   value-level coverage extends as registrations land.
//! * `BUILTIN_ANALYZERS` registry — ported in [`super::builtin`].
//!   `SomeBuiltin.analyser_name` is seeded from the host qualname;
//!   `SomeValue::call()` for `Builtin(_)` dispatches through
//!   [`super::builtin::call_builtin`]. Only registered builtins route
//!   through `SomeBuiltin`, matching upstream
//!   `bookkeeper.py`.
//! * `classpbc_attr_families` / `all_specializations` — not yet
//!   mirrored on the Rust bookkeeper; reachable only from rtyper-phase
//!   consumers.

use indexmap::{IndexMap, IndexSet};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::argument::{ArgumentsForTranslation, simple_args};
use super::classdesc::{ClassDef, ClassDesc};
use super::description::{
    CallFamily, ClassAttrFamily, ClassDefKey, DescEntry, DescKey, FrozenAttrFamily, FrozenDesc,
    FunctionDesc, MethodDesc, desc_as_host_instance,
};
use super::dictdef::{DictDef, DictKey};
use super::listdef::ListDef;
use super::model::{
    AnnotatorError, SomeBool, SomeBuiltin, SomeChar, SomeDict, SomeFloat, SomeInteger, SomeList,
    SomeLongFloat, SomeOrderedDict, SomePBC, SomeSingleFloat, SomeString, SomeTuple, SomeType,
    SomeUnicodeCodePoint, SomeUnicodeString, SomeValue, s_impossible_value, s_none, union,
};
use super::policy::AnnotatorPolicy;
use crate::flowspace::argument::CallShape;
use crate::flowspace::argument::Signature;
use crate::flowspace::bytecode::cpython_code_signature;
use crate::flowspace::model::{BlockRef, ConstValue, Constant, GraphKey, GraphRef, HostObject};
use crate::model::IndirectFamilyKey;
use crate::tool::algo::unionfind::UnionFind;

/// Key of `Bookkeeper.immutable_cache` (`bookkeeper.py`).
///
/// `Constant(x)` is `Hashable` (`uid.py`): a hashable value uses
/// `(type(x), x)`, an unhashable `r_dict` / `dict` / `list` uses
/// `id(x)`. The list arm keys by the list object
/// ([`ImmutableCacheKey::PrebuiltList`]), the dict arm by the dict
/// object ([`ImmutableCacheKey::PrebuiltDict`]), and a prebuilt
/// `objectmodel.r_dict` host instance by
/// [`ImmutableCacheKey::HostObject`].
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ImmutableCacheKey {
    HostObject(HostObject),
    PrebuiltDict(ArcIdentity),
    PrebuiltList(ListArcIdentity),
}

/// `Hashable.key = id(value)` for an unhashable prebuilt dict: the `Arc`
/// allocation is the dict object. Holding the `Arc` keeps that identity
/// from being reused while the cache entry lives.
#[derive(Clone, Debug)]
pub struct ArcIdentity(Arc<IndexMap<ConstValue, ConstValue>>);

impl PartialEq for ArcIdentity {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.0, &o.0)
    }
}

impl Eq for ArcIdentity {}

impl std::hash::Hash for ArcIdentity {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (Arc::as_ptr(&self.0) as usize).hash(h);
    }
}

/// `Hashable.key = id(value)` for an unhashable prebuilt list: the `Arc`
/// allocation is the list object. Holding the `Arc` keeps that identity
/// from being reused while the cache entry lives.
#[derive(Clone, Debug)]
pub struct ListArcIdentity(Arc<Vec<ConstValue>>);

impl PartialEq for ListArcIdentity {
    fn eq(&self, o: &Self) -> bool {
        Arc::ptr_eq(&self.0, &o.0)
    }
}

impl Eq for ListArcIdentity {}

impl std::hash::Hash for ListArcIdentity {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        (Arc::as_ptr(&self.0) as usize).hash(h);
    }
}

// Exists to localise prepass nondeterminism (gh#1139).
static REFLOW_FROM_ATTR: AtomicU64 = AtomicU64::new(0);

// Exists to localise prepass nondeterminism (gh#1139).
pub fn reflow_from_attr_count() -> u64 {
    REFLOW_FROM_ATTR.load(Ordering::Relaxed)
}

// Exists to localise prepass nondeterminism (gh#1139).
static REFLOW_FROM_PBC: AtomicU64 = AtomicU64::new(0);

// Exists to localise prepass nondeterminism (gh#1139).
pub fn reflow_from_pbc_count() -> u64 {
    REFLOW_FROM_PBC.load(Ordering::Relaxed)
}

/// RPython `bookkeeper.position_key` (bookkeeper.py) — the tuple
/// identifying "where in the flow graph the annotator is currently
/// reading/writing a value".
///
/// Upstream stores `(FunctionGraph, Block, operation_index)` directly.
/// The Rust port carries the identity-hash values of the first two
/// components so the struct stays:
///   * cheap to clone / hash (no flowspace import cycle),
///   * free of borrow-lifetime issues inside `read_locations:
///     HashSet<PositionKey>`,
///   * still upstream-shaped as a 3-tuple that `ListItem.read_locations
///     |= other.read_locations` can merge without loss.
///
/// Callers obtain the identity hashes via
/// `Rc::as_ptr(&graph) as usize` / `Rc::as_ptr(&block) as usize`. The
/// `graph_ref` / `block_ref` slots carry the actual `Weak` refs when
/// production code constructs the key via [`Self::from_refs`];
/// upstream `reflowfromposition(position_key)` unpacks `graph, block,
/// index = position_key` and needs those references back.
///
/// Test constructors use [`Self::new`] and leave the weak slots
/// dangling — downstream consumers that need the graph/block refs
/// detect this via `Weak::upgrade()` returning `None`.
///
/// Hash / Eq always use the three integer identities, so synthetic
/// test keys and production keys with equal hashes are
/// indistinguishable (mirroring upstream's Python tuple equality via
/// `id()`).
#[derive(Clone, Debug)]
pub struct PositionKey {
    /// Identity hash of the enclosing `FunctionGraph` — upstream
    /// `position_key[0]`.
    pub(crate) graph_id: usize,
    /// Identity hash of the enclosing `Block` — upstream
    /// `position_key[1]`.
    pub(crate) block_id: usize,
    /// Operation index inside the block — upstream `position_key[2]`.
    pub(crate) op_index: usize,
    /// Weak reference to the enclosing `FunctionGraph`. Populated by
    /// [`Self::from_refs`]; `None` for test-only synthetic keys.
    pub(crate) graph_ref:
        Option<std::rc::Weak<std::cell::RefCell<crate::flowspace::model::FunctionGraph>>>,
    /// Weak reference to the enclosing `Block`. Populated by
    /// [`Self::from_refs`]; `None` for test-only synthetic keys.
    pub(crate) block_ref: Option<std::rc::Weak<std::cell::RefCell<crate::flowspace::model::Block>>>,
}

impl PartialEq for PositionKey {
    fn eq(&self, other: &Self) -> bool {
        self.graph_id == other.graph_id
            && self.block_id == other.block_id
            && self.op_index == other.op_index
    }
}

impl Eq for PositionKey {}

impl std::hash::Hash for PositionKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.graph_id.hash(state);
        self.block_id.hash(state);
        self.op_index.hash(state);
    }
}

/// Upstream `analyzer_for(func)` decorator (bookkeeper.py).
pub fn analyzer_for(
    reg: &mut HashMap<String, super::builtin::BuiltinAnalyzer>,
    qualname: &str,
    analyser: super::builtin::BuiltinAnalyzer,
) {
    if reg.insert(qualname.to_string(), analyser).is_some() {
        panic!("bookkeeper.rs: duplicate BUILTIN_ANALYZERS entry for {qualname}");
    }
}

impl PositionKey {
    /// Synthetic constructor — test-only. Fills the identity triple
    /// directly and leaves the Weak refs empty.
    #[cfg(test)]
    pub(crate) fn new(graph_id: usize, block_id: usize, op_index: usize) -> Self {
        PositionKey {
            graph_id,
            block_id,
            op_index,
            graph_ref: None,
            block_ref: None,
        }
    }

    /// Production constructor — derives the identity hashes from
    /// `Rc::as_ptr` (matches upstream's Python tuple identity via
    /// `id()`), and retains `Weak` refs so consumers like
    /// `reflowfromposition` can upgrade back to the live
    /// `FunctionGraph` / `Block`.
    pub(crate) fn from_refs(graph: &GraphRef, block: &BlockRef, op_index: usize) -> Self {
        PositionKey {
            graph_id: Rc::as_ptr(graph) as usize,
            block_id: Rc::as_ptr(block) as usize,
            op_index,
            graph_ref: Some(Rc::downgrade(graph)),
            block_ref: Some(Rc::downgrade(block)),
        }
    }

    /// Upgrade the weak graph reference, if the key carries one and
    /// the target is still alive. Mirrors upstream's `graph, _, _ =
    /// position_key` tuple unpack.
    pub(crate) fn graph(&self) -> Option<GraphRef> {
        self.graph_ref.as_ref().and_then(|w| w.upgrade())
    }

    /// Upgrade the weak block reference. Mirrors upstream's `_, block,
    /// _ = position_key` unpack.
    pub(crate) fn block(&self) -> Option<BlockRef> {
        self.block_ref.as_ref().and_then(|w| w.upgrade())
    }
}

/// `rerased.py` `IdentityDesc`. One desc per erasing-pair identity;
/// `rerased.py` `_get_desc` stores them on `bk._erasing_pairs_descs`.
/// The identity here is the dest list spelling the front emits
/// (`[str]`, `[PyObject]`, `[i64]`, ...).
pub(crate) struct IdentityDesc {
    /// `IdentityDesc.s_input`. Starts as `s_ImpossibleValue`.
    pub(crate) s_input: SomeValue,
    /// `IdentityDesc.reflowpositions`. Positions that `leave_tunnel`'d
    /// this pair; a later `enter_tunnel` that widens `s_input` reflows them.
    pub(crate) reflowpositions: IndexMap<Option<PositionKey>, ()>,
}

impl IdentityDesc {
    pub(crate) fn new() -> Self {
        IdentityDesc {
            s_input: s_impossible_value(),
            reflowpositions: IndexMap::new(),
        }
    }

    /// Union `s_obj` into `s_input`. When the annotation widens, return
    /// the positions that already `leave_tunnel`'d so the caller can
    /// `reflowfromposition` after dropping `erasing_pairs_descs`.
    fn collect_enter_tunnel_reflows(
        &mut self,
        s_obj: &SomeValue,
    ) -> Result<Vec<PositionKey>, AnnotatorError> {
        let new = union(&self.s_input, s_obj).map_err(|e| AnnotatorError::new(e.msg))?;
        if new != self.s_input {
            self.s_input = new;
            Ok(self.reflowpositions.keys().cloned().flatten().collect())
        } else {
            Ok(Vec::new())
        }
    }

    fn reflow_positions(bk: &Bookkeeper, positions: Vec<PositionKey>) {
        if positions.is_empty() {
            return;
        }
        let Some(ann) = bk.try_annotator() else {
            return;
        };
        for pk in positions {
            ann.reflowfromposition(&pk);
        }
    }

    /// `IdentityDesc.enter_tunnel`. Union `s_obj` into `s_input`; if it
    /// changed, `annotator.reflowfromposition` every recorded leave.
    #[cfg(test)]
    pub(crate) fn enter_tunnel(
        &mut self,
        bk: &Bookkeeper,
        s_obj: &SomeValue,
    ) -> Result<(), AnnotatorError> {
        let positions = self.collect_enter_tunnel_reflows(s_obj)?;
        Self::reflow_positions(bk, positions);
        Ok(())
    }

    /// `IdentityDesc.leave_tunnel`. Record the current `position_key` and
    /// return `s_input`.
    pub(crate) fn leave_tunnel(&mut self, bk: &Bookkeeper) -> SomeValue {
        self.reflowpositions.insert(bk.current_position_key(), ());
        self.s_input.clone()
    }
}

/// RPython `class Bookkeeper` (bookkeeper.py).
pub struct Bookkeeper {
    /// RPython `self.annotator = annotator` (bookkeeper.py). A weak
    /// backlink to the owning `RPythonAnnotator`; stored as
    /// `Weak<RPythonAnnotator>` to break the Rc cycle (annotator owns
    /// the bookkeeper via `Rc`). Upgraded on demand via
    /// [`Self::annotator`].
    ///
    /// Test-only `Bookkeeper::new()` leaves this slot empty (the tests
    /// never call into annotator-dependent code paths).
    pub annotator: RefCell<Weak<crate::annotator::annrpython::RPythonAnnotator>>,
    /// RPython `self.policy = annotator.policy` (bookkeeper.py).
    pub policy: AnnotatorPolicy,
    /// RPython `self.position_key = None` initial (bookkeeper.py:147).
    /// The annotator driver (`RPythonAnnotator.reflow`) writes into
    /// this slot around each reflow block so `read_item` / `agree`
    /// pick it up. Interior mutability because callers hold
    /// `Rc<Bookkeeper>` sharers.
    pub(crate) position_key: RefCell<Option<PositionKey>>,
    /// RPython `self.listdefs = {}` (bookkeeper.py). Keyed by
    /// position — callers hitting the same position twice share the
    /// ListDef so merging re-entries stay identity-equal. The key is
    /// `Option<PositionKey>` because upstream uses `self.position_key`
    /// directly as the dict key (bookkeeper.py:180
    /// `self.listdefs[self.position_key]`); when `position_key` is
    /// `None`, upstream still caches under the `None` key — so we do
    /// the same rather than building a fresh ListDef per call outside
    /// a reflow frame.
    pub(crate) listdefs: RefCell<HashMap<Option<PositionKey>, ListDef>>,
    /// Whole projected value of one `__cast_instance_intrinsic` root at
    /// the current position. `getlistdef` (`bookkeeper.py`) keeps one
    /// `ListDef` per position so a reflow `setbinding` sees the same
    /// object. A tuple root contains two lists, so the cache stores the
    /// projected value, not one shared `ListDef`. Class-attribute seeding
    /// still calls [`Self::project_struct_field_type`] directly.
    pub(crate) projected_roots: RefCell<HashMap<(Option<PositionKey>, String), SomeValue>>,
    /// RPython `self.dictdefs = {}` (bookkeeper.py). Same
    /// `Option<PositionKey>` key semantics as `listdefs`.
    pub(crate) dictdefs: RefCell<HashMap<Option<PositionKey>, DictDef>>,
    /// RPython `self.descs = {}` (bookkeeper.py). Maps
    /// `Constant(pyobj)` to a FunctionDesc / ClassDesc / FrozenDesc /
    /// MethodDesc / MethodOfFrozenDesc per bookkeeper.py getdesc.
    /// Keys are [`ConstValue`] (`Constant(pyobj)`): HostObject entries
    /// use `ConstValue::HostObject` (Arc identity), and a frozen Repr
    /// uses `ConstValue::Repr` (the repr `Arc` data pointer).
    /// `IndexMap`, not `HashMap`: `normalize_class_pbcs` iterates
    /// `descs.values()` to resolve DescKeys back to `ClassDesc`s and folds
    /// them into a `commonbase`, feeding classdef numbering.  The key is a
    /// pointer identity, so only insertion order (IndexMap) is
    /// reproducible — a `HashMap` would number classdefs run-varyingly.
    pub(crate) descs: RefCell<DescMap>,
    /// RPython `self.classdefs = []` (bookkeeper.py). Populated by
    /// `ClassDesc._init_classdef` (classdesc.py). ClassDef
    /// identity is Rc pointer equality — matches upstream's Python
    /// `cls is other` comparisons.
    pub classdefs: RefCell<Vec<Rc<RefCell<ClassDef>>>>,
    /// RPython `self.methoddescs = {}` (bookkeeper.py). Keyed by
    /// `(funcdesc, originclassdef, selfclassdef, name, flags)` tuple
    /// so repeated `getmethoddesc(...)` calls with the same inputs
    /// share identity, per bookkeeper.py.
    pub(crate) methoddescs: RefCell<HashMap<MethodDescKey, Rc<RefCell<MethodDesc>>>>,
    /// RPython `self.frozenpbc_attr_families = UnionFind(FrozenAttrFamily)`
    /// (bookkeeper.py:63).
    pub(crate) frozenpbc_attr_families: RefCell<UnionFind<DescKey, Rc<RefCell<FrozenAttrFamily>>>>,
    /// RPython `self.classpbc_attr_families = {}` (bookkeeper.py) —
    /// lazy `attrname -> UnionFind(ClassAttrFamily)` map materialised by
    /// `get_classpbc_attr_families(attrname)` (bookkeeper.py).
    /// `IndexMap`: `normalize_class_pbcs` iterates this map to build the
    /// commonbase/access-set numbering; upstream is a Python dict.
    pub(crate) classpbc_attr_families:
        RefCell<IndexMap<String, UnionFind<DescKey, Rc<RefCell<ClassAttrFamily>>>>>,
    /// RPython `self.pbc_maximal_call_families = UnionFind(CallFamily)`
    /// (bookkeeper.py:64).
    pub(crate) pbc_maximal_call_families: RefCell<UnionFind<DescKey, Rc<RefCell<CallFamily>>>>,
    /// RPython `self.emulated_pbc_calls = {}` (bookkeeper.py:66).
    /// `IndexMap`, not `HashMap`: `compute_at_fixpoint` iterates
    /// `.values()` to drive `consider_call_site`, and upstream walks
    /// `emulated_pbc_calls.itervalues()` in dict insertion order.  A
    /// `HashMap` would consider the emulated calls in a run-varying order,
    /// perturbing union-seed order and which callee fails first.
    pub(crate) emulated_pbc_calls: RefCell<IndexMap<EmulatedPbcCallKey, (SomePBC, Vec<SomeValue>)>>,
    /// RPython `bookkeeper._jit_annotation_cache = {}`
    /// (rlib/jit.py:903-914), populated lazily by
    /// `ExtEnterLeaveMarker.compute_result_annotation`.
    ///
    /// Outer key: JitDriver `HostObject` identity — RPython keys on
    /// the driver object directly (`cache = self.bookkeeper.
    /// _jit_annotation_cache[driver]`), so the Rust port keys on the
    /// `HostObject` whose `Hash` / `Eq` already match upstream's
    /// `id(driver)` semantics. Storing the `HostObject` (not just
    /// `usize`) preserves the strong reference upstream holds via the
    /// dict, avoiding identity reuse if the underlying object is
    /// dropped. Inner map: kwarg name → merged annotation across all
    /// `jit_merge_point` / `can_enter_jit` call sites for that
    /// driver. Upstream merges via `annmodel.unionof`; the Rust port
    /// uses [`super::model::union`] with
    /// [`super::model::s_impossible_value`] as the
    /// seed for the first hit.
    pub _jit_annotation_cache: RefCell<HashMap<HostObject, HashMap<String, SomeValue>>>,
    /// `rerased.py` `_get_desc` / `bk._erasing_pairs_descs`. Keyed by
    /// `ErasingPairIdentity`, which here is the dest list spelling
    /// (`[str]`, `[PyObject]`, `[i64]`, ...). `IndexMap` matches the
    /// insertion-ordered Python dict `_get_desc` attaches.
    pub(crate) erasing_pairs_descs: RefCell<IndexMap<String, IdentityDesc>>,
    /// RPython `self.immutable_cache = {}` (bookkeeper.py).
    /// Upstream's cache memoises the returned `SomeList` / `SomeDict` so
    /// downstream `generalize_key` / `generalize` mutations on the
    /// cached `DictDef` / `ListDef` persist across calls.
    ///
    /// `transform_list_contains` (translator/transform.py)
    /// relies on this: it calls `self.annotation(Constant(dict))` after
    /// rewriting the contains lhs, then mutates the returned SomeDict's
    /// dictdef via `generalize_key`. Without the cache the second
    /// `annotation()` call builds a fresh DictDef and the mutation
    /// dissolves.
    ///
    /// `Hashable` (`uid.py`) uses `id(x)` for an unhashable list /
    /// dict / `r_dict`. Two `Constant` wrappers of the same list object
    /// share [`ImmutableCacheKey::PrebuiltList`]; of the same dict
    /// object, [`ImmutableCacheKey::PrebuiltDict`]; an `r_dict` host
    /// instance shares [`ImmutableCacheKey::HostObject`].
    pub immutable_cache: RefCell<HashMap<ImmutableCacheKey, SomeValue>>,
    /// RPython `self.pending_specializations = []` (bookkeeper.py).
    ///
    /// List of callbacks drained by
    /// `AnnotatorPolicy.no_more_blocks_to_annotate` before the final
    /// annotation fixpoint. Each callback (e.g. `MemoTable.finish`) is
    /// fallible; upstream lets the exception propagate, so the drain
    /// surfaces the first `Err` instead of swallowing or panicking on it.
    pub pending_specializations: RefCell<Vec<Box<dyn Fn() -> Result<(), AnnotatorError>>>>,
    /// RPython `self.all_specializations = {}` (bookkeeper.py); `memo`
    /// stores one `UnionFind(compute_one_result)` family
    /// ([`super::specialize::MemoFamily`]) per funcdesc, shared by
    /// reference (`Rc<RefCell<_>>`) so `find`/`union` run without holding
    /// this registry. Consumed by [`super::specialize::memo`] and
    /// [`super::specialize::memotable_for_args`].
    pub all_specializations: RefCell<IndexMap<DescKey, Rc<RefCell<super::specialize::MemoFamily>>>>,
    /// RPython `hasattr(self, 'position_key')` (bookkeeper.py:99).
    ///
    /// Upstream distinguishes "no position entered" (attribute absent)
    /// from "entered with position_key = None" (attribute present but
    /// None). Rust carries [`Self::position_key`] as `Option<_>` in both
    /// cases, so this flag tracks the enter/leave invariant explicitly.
    pub position_entered: std::cell::Cell<bool>,
    /// RPython `self.needs_generic_instantiate = {}` (bookkeeper.py).
    ///
    /// Populated by `merge_classpbc_getattr_into_classdef`
    /// (normalizecalls.py) for every class-PBC call family that
    /// spans more than one class — `ClassesPBCRepr.call()` needs the
    /// generic instantiator. Drained by
    /// `create_instantiate_functions` (normalizecalls.py).
    ///
    /// Upstream is a `{}` dict keyed by `ClassDef` identity with every
    /// value set to `True` — i.e. used as a set with upstream's
    /// insertion-order iteration. Pyre mirrors the dict shape via a
    /// `BTreeMap<ClassDefKey, Rc<RefCell<ClassDef>>>`: keys are the
    /// `ClassDefKey` pointer-identity wrapper (matching upstream's
    /// `id(classdef)` hash) and the value retains the `Rc` needed by
    /// consumers. Iteration order is deterministic (sorted by the
    /// pointer-derived key) which differs from upstream's insertion
    /// order, but the consumer
    /// ([`crate::translator::rtyper::normalizecalls::create_instantiate_functions`])
    /// processes each classdef independently so iteration order is not
    /// observable.
    pub(crate) needs_generic_instantiate:
        RefCell<std::collections::BTreeMap<ClassDefKey, Rc<RefCell<ClassDef>>>>,
    /// TODO: no upstream equivalent.  Pyre-only struct-field
    /// metadata snapshot (`struct_name -> [(field_name, type_string)]`)
    /// used by [`Self::getuniqueclassdef_for_struct_root`] to project the
    /// registered `ClassDef.attrs`.  `None` for unit-test fixtures that
    /// build the bookkeeper directly, in which case
    /// `getuniqueclassdef_for_struct_root` leaves `attrs` empty.
    pub struct_fields: RefCell<Option<Rc<crate::front::StructFieldRegistry>>>,
    /// TODO: no upstream equivalent (RPython has no Rust enums).  Enum
    /// type-root name (dual-keyed: qualified path and bare leaf) →
    /// `discriminant value → variant name` table.  Consulted by
    /// [`Self::enum_variant_narrowing_knowntypedata`] to build the
    /// discriminant→variant narrowing `knowntypedata` the `__discriminant`
    /// getattr attaches.  `None` for unit-test fixtures that build the
    /// bookkeeper directly.
    pub enum_variant_by_discriminant: RefCell<Option<Rc<HashMap<String, HashMap<i64, String>>>>>,
    /// TODO: no upstream equivalent.  The keys of
    /// `enum_variant_by_discriminant` with their crate prefix stripped
    /// (`strip_crate_prefix`), sorted and deduplicated, so
    /// `intern_class_by_qualname` can binary-search a crate-stripped
    /// spelling instead of scanning every key.
    enum_variant_stripped_keys: RefCell<Vec<String>>,
    /// TODO: no upstream equivalent.  Interning table mapping a struct
    /// type-root name to its canonical host class `HostObject`.  Because
    /// `HostObject` equality is `Arc` pointer identity (`impl PartialEq for
    /// HostObject` in `flowspace/model.rs`),
    /// two `HostObject::new_class(name, ...)` calls produce distinct
    /// descs/classdefs; interning resolves a type-root string to one
    /// class OBJECT exactly once so subsequent `getuniqueclassdef`
    /// lookups key the same `ClassDef` by identity — the pyre analog of
    /// `annotationoftype(t) -> getuniqueclassdef(t)` (signature.py)
    /// where `t` is the already-resolved class object.  Used by
    /// [`Self::getuniqueclassdef_for_struct_root`].
    struct_root_classes: RefCell<HashMap<String, HostObject>>,
    /// Class key (`canonical_struct_name`) of the interpreter's error
    /// carrier object, the `Deref::Target` of the `E` of `Result<T, E>`.
    /// The object is what the program raises, so it is minted as an
    /// `Exception` subclass — `class OperationError(Exception)`
    /// (`pypy/interpreter/error.py`).
    exception_carrier: RefCell<Option<String>>,
    /// Canonical key of the transparent handle (`carrier_path`) when it
    /// differs from [`Self::exception_carrier`]. The handle intern's as
    /// a subclass of the object class so each keeps its own layout.
    exception_carrier_handle: RefCell<Option<String>>,
    /// TODO: no upstream equivalent.  Qualified trait path → owner
    /// root of its only concrete impl in the analyzed LLBC world
    /// (computed in `lib.rs` from `concrete_trait_methods`; multi-impl
    /// traits are absent).  The key is the trait's full `name_path()`
    /// so leaf-name collisions between distinct traits cannot pool
    /// impl owners.  `derive_subject_inputcells` consults this when a
    /// `Ref` parameter's `class_root` is a bound-trait path (generic
    /// receiver) — the unique impl's struct root then seeds the
    /// receiver's `ClassDef` through
    /// [`Self::getuniqueclassdef_for_struct_root`].
    /// RPython's annotator never needs this: it sees the concrete
    /// receiver class at every call site (`classdesc.py lookup`).
    pub trait_unique_impls: RefCell<HashMap<String, String>>,
    /// Shared `CallControl` layout table. The raw-pointer seed builds an
    /// `lltype.Struct` from these records and caches it on `StructLayout.ll_struct`.
    /// `None` for unit-test fixtures that never register a layout.
    pub struct_layouts: RefCell<Option<crate::codewriter::call::StructLayoutTable>>,
    /// By-value field-0 parents (`DeclaredGcFacts::field0_parent_ids`).
    /// Empty for unit-test fixtures that never harvest the relation.
    pub field0_parents: RefCell<HashSet<majit_ir::descr::StructId>>,
    /// Trait qualified-path (`name_path()`) → base `HostObject` for a
    /// receiver-driven method-dispatch family registered through
    /// [`Self::register_trait_family`] (receiver-dispatch configuration).
    /// `derive_subject_inputcells` seeds a `dyn Trait` receiver whose
    /// `class_root` is a key here with the base `ClassDef`, so
    /// `getattr(receiver, method)` resolves the impl-subclass
    /// `MethodDesc` family (attrfamily merge) rather than blocking on
    /// the classdef-less shell.  Empty unless a consumer opts a trait
    /// in; pyre production registers none.
    pub trait_family_bases: RefCell<HashMap<String, HostObject>>,
    /// TODO: no upstream equivalent.  Struct names first interned by
    /// [`Self::project_struct_field_type`]'s bare-name arm whose
    /// registry rows have not been projected yet — drained at the end
    /// of [`Self::getuniqueclassdef_for_struct_root`] so a class
    /// never exposes its untyped FORCE shells to subject flow (a
    /// later projection would be a non-monotonic attr flip).
    pub(crate) pending_struct_row_projection: RefCell<Vec<String>>,
    /// Canonical struct names whose rows [`Self::project_struct_rows`]
    /// already projected (dedups the pending drain and the bare-name
    /// arm's first-sight detection).
    pub(crate) projected_struct_rows: RefCell<std::collections::HashSet<String>>,
    /// TODO: no upstream equivalent.  Roots whose struct-field graph
    /// [`Self::getuniqueclassdef_for_struct_root`] walked and projected
    /// under the current registry.  A later call for such a root finds
    /// every reachable class interned and every row in
    /// `projected_struct_rows`, so it skips both passes.
    pub(crate) struct_roots_projected: RefCell<std::collections::BTreeSet<String>>,
    /// Structs whose `_alloc_flavor_<Struct>` marker is `"raw"`.
    /// `rclass.py getgcflavor` reads `_alloc_flavor_` off the classdesc;
    /// intern stamps that param onto matching hosts.
    raw_alloc_flavor_structs: RefCell<HashSet<String>>,
    /// Harvested `_immutable_fields_` ranks, keyed by intern spelling.
    /// `classdesc.py ClassDesc.__init__` reads `cls.__dict__['_immutable_fields_']`;
    /// intern stamps that list onto matching hosts.
    immutable_fields_structs: RefCell<HashMap<String, Vec<(String, crate::model::ImmutableRank)>>>,
    /// Hierarchies minted from `_exception_class_<Enum>`. A `Vec`: a
    /// program declares a handful, and lookup walks it. Lives on the
    /// bookkeeper next to `exception_carrier`.
    exception_class_hierarchies: RefCell<Vec<MintedExceptionHierarchy>>,
    /// `FunctionDesc`s of the closed `ProfileFunc` family stored into
    /// `ExecutionContext.profilefunc` (`executioncontext.py` `setllprofile`).
    /// Empty until [`Self::set_profilefunc_family`]. The field annotates as
    /// a nullable `SomePBC` of these descs (`description.py` `CallFamily`).
    profilefunc_family: RefCell<Vec<super::description::DescEntry>>,
    /// Crate-stripped call paths of [`Self::profilefunc_family`].
    profilefunc_paths: RefCell<Vec<String>>,
    /// Type spellings of that slot (`ProfileFunc`, `Option<ProfileFunc>`,
    /// expanded `fn(...)` after alias peel).
    profilefunc_spellings: RefCell<Vec<String>>,
    /// Harvested FnPtr-field families (`IndirectFamilyKey::FnPtrField`).
    ///
    /// The family object is the key (`FunctionReprBase.call` /
    /// `description.py FunctionDesc`). Intern of a family field does not
    /// project `SomePtr(FuncType)` (`project_struct_rows`); the attribute
    /// starts as `s_ImpossibleValue` (`classdesc.py Attribute.__init__`).
    fnptr_family_fields: RefCell<HashSet<IndirectFamilyKey>>,
    /// Function objects that are members of a harvested FnPtr-field
    /// family (`CallControl.fnptr_field_family_impls`). The set is the
    /// `Bookkeeper.getdesc` domain (`bookkeeper.py`), not a field-keyed
    /// table: `immutablevalue` of a FunDecl constant of a member is
    /// `SomePBC([self.getdesc(x)])`.
    fnptr_family_functions: RefCell<HashSet<HostObject>>,
}

/// One `_exception_class_<Enum>` hierarchy after mint.
///
/// `variants` is mint order: a parent variant precedes its child so
/// `ClassDef.basedef` is already wired.
#[derive(Clone)]
struct MintedExceptionHierarchy {
    enum_path: String,
    base: Rc<RefCell<ClassDef>>,
    variants: Vec<(String, Rc<RefCell<ClassDef>>)>,
}

fn classdef_pyobj(classdef: &Rc<RefCell<ClassDef>>) -> HostObject {
    classdef.borrow().classdesc.borrow().pyobj.clone()
}

fn minted_hierarchy_matches_hint(
    stored: &MintedExceptionHierarchy,
    hint: &crate::front::llbc_hints::ExceptionClassHint,
) -> bool {
    if classdef_pyobj(&stored.base) != hint.classes.base {
        return false;
    }
    stored.variants.len() == hint.classes.variants.len()
        && stored.variants.iter().zip(&hint.classes.variants).all(
            |((name, classdef), (hint_name, host))| {
                name == hint_name && classdef_pyobj(classdef) == *host
            },
        )
}

impl std::fmt::Debug for Bookkeeper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bookkeeper")
            .field("position_key", &self.position_key.borrow())
            .field("listdefs_len", &self.listdefs.borrow().len())
            .field("dictdefs_len", &self.dictdefs.borrow().len())
            .field("descs_len", &self.descs.borrow().len())
            .field("classdefs_len", &self.classdefs.borrow().len())
            .field("methoddescs_len", &self.methoddescs.borrow().len())
            .finish()
    }
}

/// `Bookkeeper.descs` keyed like upstream `Constant(pyobj)`
/// (`bookkeeper.py` `getdesc`). HostObject insert/get keep the
/// existing call-site API; a Repr constant (`Repr._freeze_`) is
/// stored under `ConstValue::Repr`.
#[derive(Default)]
pub(crate) struct DescMap {
    inner: IndexMap<ConstValue, DescEntry>,
}

impl DescMap {
    pub(crate) fn new() -> Self {
        Self {
            inner: IndexMap::new(),
        }
    }

    pub(crate) fn insert(&mut self, pyobj: HostObject, entry: DescEntry) -> Option<DescEntry> {
        self.insert_const(ConstValue::HostObject(pyobj), entry)
    }

    pub(crate) fn get(&self, pyobj: &HostObject) -> Option<&DescEntry> {
        self.get_const(&ConstValue::HostObject(pyobj.clone()))
    }

    pub(crate) fn insert_const(&mut self, key: ConstValue, entry: DescEntry) -> Option<DescEntry> {
        self.inner.insert(key, entry)
    }

    pub(crate) fn get_const(&self, key: &ConstValue) -> Option<&DescEntry> {
        self.inner.get(key)
    }

    pub(crate) fn values(&self) -> indexmap::map::Values<'_, ConstValue, DescEntry> {
        self.inner.values()
    }

    pub(crate) fn len(&self) -> usize {
        self.inner.len()
    }
}

/// Key for the `Bookkeeper.methoddescs` cache. Upstream uses a tuple
/// `(funcdesc, originclassdef, selfclassdef, name, tuple(flags.items()))`
/// — Python hashes on object identity for `funcdesc` / `classdef`, and
/// on value for the rest. The Rust port mirrors that by keying on the
/// pointer identity of the two descriptor Rcs plus the stringified
/// name + flags.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct MethodDescKey {
    /// RPython `funcdesc` — pointer identity via [`DescKey::from_rc`].
    pub(crate) funcdesc_id: DescKey,
    /// RPython `originclassdef` — `ClassDefKey` already carries the
    /// pointer identity.
    pub(crate) originclassdef: ClassDefKey,
    /// RPython `selfclassdef` — `None` for unbound methods.
    pub(crate) selfclassdef: Option<ClassDefKey>,
    /// RPython `name`.
    pub(crate) name: String,
    /// RPython `tuple(flags.items())` — flattened sort-stable flag
    /// entries.
    pub(crate) flags: Vec<(String, bool)>,
}

/// Hashable identity for `Bookkeeper.emulated_pbc_calls`.
///
/// Upstream accepts any hashable Python object. The currently-ported
/// callers need a stable position key plus the r_dict eq/hash
/// pseudo-call identities.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EmulatedPbcCallKey {
    Position(PositionKey),
    Graph(GraphKey),
    ClassDef(ClassDefKey),
    RDictCall {
        item_id: usize,
        role: &'static str,
    },
    Text(String),
    /// RPython `('sandboxing', s_func.const)` tuple (policy.py). The
    /// inner identity is the `HostObject` pointer for the external
    /// callable being sandboxed.
    Sandboxing {
        callable_id: usize,
    },
    /// RPython `annlowlevel.py` key `(llhelper, desc.pyobj)`.
    LLHelper {
        callable_id: usize,
    },
}

/// RPython `Bookkeeper.pbc_call`'s `emulated` parameter
/// (bookkeeper.py). Encodes the Python-side three-state
/// polymorphism (`None` / `True` / `<position_key>`) as a Rust enum:
///
/// * `None` — real call: use `self.position_key`; pull
///   `s_previous_result` from the current op's annotation.
/// * `True` — fully emulated: `whence=None`, `op=None`,
///   `s_previous_result=s_ImpossibleValue`.
/// * `Callback(position)` — callback-style: `whence=position`, same
///   `op=None` / `s_previous_result=s_ImpossibleValue` as `True`.
#[derive(Clone, Debug)]
pub(crate) enum PbcCallEmulated {
    None,
    True,
    Callback(PositionKey),
}

impl EmulatedPbcCallKey {
    /// Build the sandbox-trampoline key used by
    /// `AnnotatorPolicy::no_more_blocks_to_annotate` (policy.py).
    pub(crate) fn sandboxing(func_const: &crate::flowspace::model::ConstValue) -> Self {
        use crate::flowspace::model::ConstValue;
        let callable_id = match func_const {
            ConstValue::HostObject(obj) => obj.identity_id(),
            // Non-HostObject consts reach here only if the policy walker
            // stumbles over a non-sandboxable callable; fall back to the
            // pointer of the enum discriminant so two such entries stay
            // distinct yet the key remains stable for that
            // call site.
            _ => std::ptr::addr_of!(*func_const) as usize,
        };
        EmulatedPbcCallKey::Sandboxing { callable_id }
    }
}

/// Variant wrapper over the two concrete attribute-family types that
/// `pbc_getattr` (bookkeeper.py) consumes polymorphically —
/// `ClassAttrFamily` for ClassDesc PBCs, `FrozenAttrFamily` for
/// FrozenDesc PBCs. Exposes the exact trio upstream touches:
/// `read_locations`, `get_s_value(attr)`, `set_s_value(attr, ...)`.
enum PbcAttrFamily {
    Class(Rc<RefCell<ClassAttrFamily>>),
    Frozen(Rc<RefCell<FrozenAttrFamily>>),
}

impl PbcAttrFamily {
    fn add_read_location(&self, pos: PositionKey) {
        match self {
            PbcAttrFamily::Class(rc) => {
                rc.borrow_mut().read_locations.insert(pos, ());
            }
            PbcAttrFamily::Frozen(rc) => {
                rc.borrow_mut().read_locations.insert(pos, ());
            }
        }
    }

    fn read_locations(&self) -> Vec<PositionKey> {
        match self {
            PbcAttrFamily::Class(rc) => rc.borrow().read_locations.keys().cloned().collect(),
            PbcAttrFamily::Frozen(rc) => rc.borrow().read_locations.keys().cloned().collect(),
        }
    }

    fn get_s_value(&self, attr: &str) -> SomeValue {
        match self {
            PbcAttrFamily::Class(rc) => rc.borrow().get_s_value(attr),
            PbcAttrFamily::Frozen(rc) => rc.borrow().get_s_value(attr),
        }
    }

    fn set_s_value(&self, attr: &str, v: SomeValue) {
        match self {
            PbcAttrFamily::Class(rc) => rc.borrow_mut().set_s_value(attr, v),
            PbcAttrFamily::Frozen(rc) => rc.borrow_mut().set_s_value(attr, v),
        }
    }
}

/// `SomePtr(Ptr(Struct raw))` for `class_root`, or `None` when that owner
/// is not a Raw struct with registry rows.
pub(crate) fn raw_struct_ptr_from_layout(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    class_root: &str,
) -> Option<super::model::SomeValue> {
    use crate::translator::rtyper::lltypesystem::lltype::{
        ForwardReference, GcKind, LowLevelType, Ptr, PtrTarget,
    };

    // A fieldless enum value is the integer tag. A payload enum's address
    // is `Ptr` of the raw struct; the base still carries only
    // `__discriminant` (`rclass.py` `getinstancerepr`).
    let lookup = generic_owner_lookup(class_root);
    if registry.is_enum_base(lookup) && !registry.enum_base_has_payload(lookup) {
        return None;
    }
    // A closure env is not a C raw struct. `tyref_input_class_root` keeps
    // the full `name_path` so capture fields project through SomeInstance
    // getattr (`project_struct_field_type`). Seeding SomePtr made
    // getattr(`__pos_0`) use the lltype row, which spells a captured
    // `&usize` as Address (`pointer_field_lltype` of a scalar pointee).
    // `base + 1` then became Address+Int, and `shadow_stack_get` merged
    // r_uint ∪ Address. RPython forbids closures; the env stays the
    // instance whose capture rows `project_struct_field_type` already
    // peels to the integer word.
    let leaf = class_root.rsplit("::").next().unwrap_or(class_root);
    if majit_charon_reader::ullbc::is_closure_leaf(leaf) {
        return None;
    }
    // A transparent scalar is the inner word, not a pointer to a C
    // struct. Minting SomePtr unioned Integer ∪ Ptr at a call that
    // takes the wrapper (`mergeinputargs`).
    if registry.transparent_scalar_kind(class_root).is_some() {
        return None;
    }
    // Only lltype raw storage (`rffi.py` `CStruct`) is `SomePtr`. A
    // Rust-repr class is `rclass.py` `getinstancerepr`. An empty set is
    // a fixture that never harvested owners, so the gckind test below
    // stays in force.
    if !registry.raw_word_owners.is_empty() && !registry.raw_word_owner_contains(class_root) {
        return None;
    }
    // A `#[repr(transparent)]` wrapper is the inner field's repr
    // (`TypeDecl::is_repr_transparent`), never a headerless raw ADT.
    // `BytesKey(*mut BytesBlock)` is a STR-family GC ref, not Int.
    if layout_for_owner(layouts, lookup).is_some_and(|(_, layout)| layout.repr_transparent) {
        return None;
    }
    let mut building: HashMap<String, ForwardReference> = HashMap::new();
    let container = owner_ll_container(registry, layouts, class_root, &mut building)?;
    let LowLevelType::Struct(st) = container else {
        return None;
    };
    if st._gckind != GcKind::Raw {
        return None;
    }
    let ptr = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(*st),
    }));
    Some(crate::translator::rtyper::llannotation::lltype_to_annotation(ptr))
}

/// Interned `Ptr(Struct raw)` of a harvested storage-raw enum base.
///
/// `derive_subject_inputcells` seeds `&CStruct` (`rffi.py` `CStruct`)
/// through [`raw_struct_ptr_from_layout`] → [`owner_ll_container`] once
/// CallControl layouts exist. An enum base's only harvest row is
/// `__discriminant` (`derive_program_metadata`). Lowering holds that
/// registry and not the layout table, so the intern is the tag row and
/// `GcKind::Raw`. A Rust-repr enum is `rclass.py` `getinstancerepr`.
pub(crate) fn raw_enum_base_ptr_lltype(
    registry: &crate::front::StructFieldRegistry,
    class_root: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, Ptr, Struct};

    let lookup = generic_owner_lookup(class_root);
    if !registry.is_enum_base(lookup) || !registry.enum_base_has_payload(lookup) {
        return None;
    }
    let rows = registry.field_rows(lookup)?;
    let [row] = rows else {
        return None;
    };
    if row.name != "__discriminant" {
        return None;
    }
    let tag = scalar_lltype(&row.ty)?;
    let body = Struct::registry_fields(
        class_root,
        vec![("__discriminant".to_string(), tag)],
        GcKind::Raw,
    );
    let ptr = Ptr::from_container_type(LowLevelType::Struct(Box::new(body))).ok()?;
    Some(LowLevelType::Ptr(Box::new(ptr)))
}

/// MiniMark varsize container: last field is a varsize Array
/// (`lltype.py` `Struct._arrayfld` / `Struct._is_varsize`) or a
/// C flexible-array tail spelled `[T; 0]` (`rstr.py` `STR.chars`,
/// `TypedItemsBlock.items`). `field_spelling_lltype` maps `[T; 0]`
/// to Address, so `_is_varsize()` is false for those layouts and
/// the registry spelling is the declaration. An interp `GcType`
/// class with ordinary pointer fields is `SomeInstance`
/// (`annmodel.SomeInstance`, `rclass.getinstancerepr`);
/// `pairtype(SomePtr, SomeObject).union` (`llannotation.py`) refuses
/// the mix.
fn gc_layout_has_varsize_array_tail(
    st: &crate::translator::rtyper::lltypesystem::lltype::Struct,
    registry: &crate::front::StructFieldRegistry,
    owner: &str,
) -> bool {
    if st._is_varsize() {
        return true;
    }
    let lookup = generic_owner_lookup(owner);
    let Some(rows) = registry.field_rows(lookup) else {
        return false;
    };
    let Some(last) = rows.iter().rev().find(|row| !row.name.is_empty()) else {
        return false;
    };
    matches!(
        crate::front::mir::shaped_array_parts(last.ty.trim()),
        Some((_, 0))
    )
}

/// `Ptr` of a declared-Gc layout Struct that is not an rclass instance.
///
/// Same producer as [`pointer_field_lltype`]: `owner_ll_container` plus a
/// `Ptr` wrap. That is the Call dest of `ll_prebuilt_empty_int_items_block`
/// (`Ptr(GcStruct TypedItemsBlock)`). `layout.gckind` is `Gc` from a
/// `GcType` impl (or the field-0 closure). An rclass instance inlines
/// field 0 as the parent (`Struct._first_struct`); the instance root
/// (`PyObject`) is in `field0_parents` (`DeclaredGcFacts::record_field0`),
/// so this returns `None` for `getinstancerepr` → `OBJECT`.
/// A MiniMark container has a varsize array tail and no owner inlines it,
/// so `_castdepth` of `OBJECT` is negative and `getrepr` is the `Ptr`
/// itself (`rptr.py` `PtrRepr`). Interp `GcType` classes without that
/// tail stay `SomeInstance`.
pub(crate) fn gc_struct_ptr_lltype_from_layout(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    field0_parents: &HashSet<majit_ir::descr::StructId>,
    class_root: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{ForwardReference, GcKind, LowLevelType};

    let mut building: HashMap<String, ForwardReference> = HashMap::new();
    let container = owner_ll_container(registry, layouts, class_root, &mut building)?;
    let LowLevelType::Struct(st) = &container else {
        return None;
    };
    if st._gckind != GcKind::Gc {
        return None;
    }
    if st._first_struct().is_some() {
        return None;
    }
    if let Some(sid) = majit_ir::descr::struct_id_for_name(generic_owner_lookup(class_root))
        && crate::front::mir::struct_id_is_field0_parent(field0_parents, sid, class_root)
    {
        return None;
    }
    if !gc_layout_has_varsize_array_tail(st, registry, class_root) {
        return None;
    }
    Some(pointer_field_lltype(
        registry,
        layouts,
        class_root,
        &mut building,
    ))
}

fn layout_for_owner(
    layouts: &crate::codewriter::call::StructLayoutTable,
    name: &str,
) -> Option<(
    majit_ir::descr::StructId,
    std::rc::Rc<crate::codewriter::call::StructLayout>,
)> {
    let sid = majit_ir::descr::struct_id_for_name(name)?;
    let layout = layouts.borrow().get(&sid)?.clone();
    Some((sid, layout))
}

/// True when `pointee` has a harvested layout whose gckind is Gc.
/// No layout is not GC.
pub(crate) fn owner_layout_gckind_is_gc_with(
    layouts: &crate::codewriter::call::StructLayoutTable,
    pointee: &str,
) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::GcKind;
    layout_for_owner(layouts, generic_owner_lookup(pointee))
        .is_some_and(|(_, lo)| lo.gckind == GcKind::Gc)
}

/// True when `pointee` has a harvested owner layout.
///
/// Same table as [`owner_layout_gckind_is_gc_with`]. No layout is
/// unknown (`lltype.py` `Struct._first_struct`).
pub(crate) fn owner_layout_is_declared_with(
    layouts: &crate::codewriter::call::StructLayoutTable,
    pointee: &str,
) -> bool {
    layout_for_owner(layouts, generic_owner_lookup(pointee)).is_some()
}

/// Pointee of `*mut T` / `*const T` when T has a harvested owner layout.
///
/// `llannotation.py` `lltype_to_annotation` of `lltype.Ptr` of a
/// declared struct / Opaque. A non-ADT pointee (str-family, GCREF,
/// list, fn-ptr, primitive) is not this intern. No layout is unknown:
/// the caller takes its non-classed fallback.
pub(crate) fn raw_ptr_declared_owner_pointee<'a>(
    layouts: &crate::codewriter::call::StructLayoutTable,
    class_root: &'a str,
) -> Option<&'a str> {
    let t = class_root.trim();
    let pointee = raw_ptr_adt_pointee(t)?;
    owner_layout_is_declared_with(layouts, pointee).then_some(pointee)
}

/// Pointee of `*mut T` / `*const T` when T is ADT-shaped and has no
/// harvested owner layout.
///
/// `llannotation.py` `lltype_to_annotation` of
/// `lltype.Ptr(lltype.OpaqueType(T))` (`rffi.py` `COpaquePtr`) is
/// `SomePtr`. A missing layout does not prove the pointer is non-null.
pub(crate) fn raw_ptr_undeclared_opaque_pointee<'a>(
    layouts: Option<&crate::codewriter::call::StructLayoutTable>,
    class_root: &'a str,
) -> Option<&'a str> {
    let t = class_root.trim();
    let pointee = raw_ptr_adt_pointee(t)?;
    match layouts {
        Some(layouts) if owner_layout_is_declared_with(layouts, pointee) => None,
        _ => Some(pointee),
    }
}

/// Classdef-less `SomeInstance(can_be_None=True)` for a `*mut T` /
/// `*const T` Input with no layout table. `None` when `class_root` is
/// not that spelling.
pub(crate) fn undeclared_raw_ptr_nullable_annotation(
    class_root: &str,
) -> Option<super::model::SomeValue> {
    raw_ptr_undeclared_opaque_pointee(None, class_root)?;
    Some(undeclared_raw_ptr_nullable_instance())
}

fn undeclared_raw_ptr_nullable_instance() -> super::model::SomeValue {
    super::model::SomeValue::Instance(super::model::SomeInstance::new(
        None,
        true,
        std::collections::BTreeMap::new(),
    ))
}

fn raw_ptr_adt_pointee(class_root: &str) -> Option<&str> {
    let t = class_root.trim();
    let pointee = t
        .strip_prefix("*const ")
        .or_else(|| t.strip_prefix("*mut "))
        .map(str::trim)?;
    if crate::front::mir::raw_ptr_pointee_is_non_adt_spelling(t, pointee) {
        return None;
    }
    Some(pointee)
}

/// Intern residual of `*mut T` / `*const T` banks as Int when the
/// field projector of that spelling is `SomePtr` (`history.getkind`;
/// `llannotation.py` `lltype_to_annotation` of `lltype.Ptr` of a raw
/// struct). The frontend token stays `"ref"`; `CallControl` remaps that
/// Ref to Int so `getcalldescr` FUNC.RESULT matches the annotator.
/// A classed T stays `SomeInstance` (`rclass.py` `getgcflavor` /
/// `InstanceRepr`) and stays Ref, even when its harvested layout
/// gckind is not GC. No harvested layout is unknown.
pub(crate) fn intern_nongc_raw_ptr_result_is_int_bank(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    class_root: &str,
) -> bool {
    let Some(pointee) = raw_ptr_declared_owner_pointee(layouts, class_root) else {
        return false;
    };
    raw_struct_ptr_from_layout(registry, layouts, pointee).is_some()
}

/// Container lltype of `name`: a finished `Struct`, or the `ForwardReference`
/// already being built for a pointer back to it.
fn owner_ll_container(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    name: &str,
    building: &mut HashMap<
        String,
        crate::translator::rtyper::lltypesystem::lltype::ForwardReference,
    >,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{ForwardReference, GcKind, LowLevelType};

    // Field rows and layouts are registered under the bare owner. The
    // `<...>` suffix is only the concrete arguments for field spellings.
    // A generic instantiation must not reuse the bare owner's one
    // `ll_struct`: `Raw<f64>` and `Raw<usize>` share that slot.
    let lookup = generic_owner_lookup(name);
    let generic = name.contains('<');
    let (_sid, layout) = layout_for_owner(layouts, lookup)?;
    if generic {
        if let Some(st) = layout.ll_struct_by_args.borrow().get(name).cloned() {
            return Some(LowLevelType::Struct(Box::new(st)));
        }
    } else if let Some(st) = layout.ll_struct.borrow().clone() {
        return Some(LowLevelType::Struct(Box::new(st)));
    }
    if let Some(fwd) = building.get(name) {
        return Some(LowLevelType::ForwardReference(Box::new(fwd.clone())));
    }
    let rows = registry.field_rows(lookup)?;
    if rows.is_empty() {
        return None;
    }
    let gckind = layout.gckind;
    let fwd = if gckind == GcKind::Gc {
        ForwardReference::gc()
    } else {
        ForwardReference::new()
    };
    building.insert(name.to_string(), fwd.clone());
    let mut fields = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        if row.name.is_empty() {
            continue;
        }
        let concrete = instantiate_field_spelling(registry, name, &row.ty);
        // Harvest spells a fieldless-enum field as its discriminant
        // scalar (`u8`). FORCE / `s_int` of that field stay Signed;
        // the lltype row must match so SomePtr setattr/getattr share
        // that intern. `usize` save_point is not this flag.
        let field_t = if row.is_fieldless_enum {
            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed
        } else {
            field_spelling_lltype(registry, layouts, &concrete, gckind, index, building)
        };
        fields.push((row.name.clone(), field_t));
    }
    if fields.is_empty() {
        building.remove(name);
        return None;
    }
    let st = crate::translator::rtyper::lltypesystem::lltype::Struct::registry_fields(
        name, fields, gckind,
    );
    fwd.r#become(LowLevelType::Struct(Box::new(st.clone())))
        .expect("registry struct gckind matches its ForwardReference");
    if generic {
        layout
            .ll_struct_by_args
            .borrow_mut()
            .insert(name.to_string(), st.clone());
    } else {
        *layout.ll_struct.borrow_mut() = Some(st.clone());
    }
    building.remove(name);
    Some(LowLevelType::Struct(Box::new(st)))
}

/// Registry and layout keys drop the argument list (`Raw<f64>` → `Raw`).
fn generic_owner_lookup(name: &str) -> &str {
    name.split_once('<').map(|(bare, _)| bare).unwrap_or(name)
}

/// Layout spelling of `owner.field` after the same exact-key overlay and
/// `??TypeVar#N` substitution [`Bookkeeper::project_struct_rows`] applies
/// before [`Bookkeeper::project_struct_field_type`].
///
/// `StructFieldRegistry::field_type` strips `<…>` (`lookup_fields`), so a
/// generic `&B` payload stays `&??TypeVar#0` there while this path keeps
/// the declared `Ref` wrapper (`PtrRepr.rtype_getattr`) and substitutes
/// only the type variable (`&B` with `B = [u8]` is `&[u8]`,
/// `rffi.get_nonmovingbuffer`).
pub(crate) fn projected_field_layout_spelling(
    registry: &crate::front::StructFieldRegistry,
    owner: &str,
    field: &str,
) -> Option<String> {
    let exact = registry
        .fields
        .get(owner)
        .and_then(|rows| rows.iter().find(|row| row.name == field))
        .map(|row| row.ty.clone());
    let mut ty = match exact {
        Some(ty) => ty,
        None => registry.field_type(owner, field)?.to_string(),
    };
    if ty.contains("??TypeVar") {
        ty = instantiate_field_spelling(registry, owner, &ty);
    }
    Some(ty)
}

/// A template row spells a parameter as `??TypeVar#N` (declaration index)
/// or, for one argument, as a bare name such as `T`.
fn instantiate_field_spelling(
    registry: &crate::front::StructFieldRegistry,
    owner: &str,
    spelling: &str,
) -> String {
    let args = owner_type_args(owner);
    if spelling.contains("??TypeVar") {
        return substitute_typevar_markers(spelling, &args);
    }
    if spelling.contains(['<', ':', '*', '[', '&'])
        || scalar_lltype(spelling).is_some()
        || registry.field_rows(spelling).is_some()
    {
        return spelling.to_string();
    }
    if args.len() == 1 {
        return args[0].to_string();
    }
    spelling.to_string()
}

fn owner_type_args(owner: &str) -> Vec<&str> {
    let Some(start) = owner.find('<') else {
        return Vec::new();
    };
    // Match the owner's `<…>` span. A variant class
    // (`Option<(K, V)>::Some`) keeps `::Some` after that `>`;
    // `strip_suffix('>')` cannot see it. Nested `Raw<Option<f64>>`
    // still keeps the inner `>`.
    let rest = &owner[start + 1..];
    let mut depth = 1i32;
    for (i, &b) in rest.as_bytes().iter().enumerate() {
        match b {
            b'<' => depth += 1,
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    return split_generic_args(rest[..i].trim());
                }
            }
            _ => {}
        }
    }
    Vec::new()
}

/// `??TypeVar#N` is declaration parameter `N`. A bare `??TypeVar` is
/// parameter 0 when the owner has one argument.
fn substitute_typevar_markers(spelling: &str, args: &[&str]) -> String {
    let mut out = String::new();
    let mut rest = spelling;
    while let Some(idx) = rest.find("??TypeVar") {
        out.push_str(&rest[..idx]);
        rest = &rest[idx + "??TypeVar".len()..];
        if let Some(digits) = rest.strip_prefix('#') {
            let nlen = digits.chars().take_while(|c| c.is_ascii_digit()).count();
            if nlen > 0 {
                let n: usize = digits[..nlen].parse().unwrap_or(usize::MAX);
                match args.get(n) {
                    Some(arg) => out.push_str(arg),
                    None => {
                        out.push_str("??TypeVar#");
                        out.push_str(&digits[..nlen]);
                    }
                }
                rest = &digits[nlen..];
                continue;
            }
        }
        if args.len() == 1 {
            out.push_str(args[0]);
        } else {
            out.push_str("??TypeVar");
        }
    }
    out.push_str(rest);
    out
}

/// Lltype of a nested enum-base field: Ptr of the interned Raw struct
/// when the base has payload, Signed when it is fieldless.
///
/// The field row carries the TypeDecl `name_path()` identity
/// (`field_row_struct_identity`), so intern looks up that path
/// (`module::struct::Code`) rather than the ADT leaf. setattr of
/// instantiate shares the cached `StructLayout.ll_struct`.
fn enum_base_field_lltype(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    spelling: &str,
    building: &mut HashMap<
        String,
        crate::translator::rtyper::lltypesystem::lltype::ForwardReference,
    >,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};

    let lookup = generic_owner_lookup(spelling.trim());
    if lookup.is_empty() {
        return None;
    }
    if let Some(intern) = payload_enum_layout_intern(registry, layouts, lookup) {
        let container = owner_ll_container(registry, layouts, &intern, building)?;
        let to = match container {
            LowLevelType::Struct(st) => PtrTarget::Struct(*st),
            LowLevelType::ForwardReference(fwd) => PtrTarget::ForwardReference(*fwd),
            _ => return None,
        };
        return Some(LowLevelType::Ptr(Box::new(Ptr { TO: to })));
    }
    let intern_key = intern_class_key_from_registry(registry, lookup, true);
    if registry.is_enum_base(&intern_key) || registry.is_enum_base(lookup) {
        if !(registry.enum_base_has_payload(&intern_key) || registry.enum_base_has_payload(lookup))
        {
            return Some(LowLevelType::Signed);
        }
    }
    if let Some(key) = registry.enum_base_registry_key(lookup)
        && !registry.enum_base_has_payload(&key)
    {
        return Some(LowLevelType::Signed);
    }
    None
}

/// Registry spelling of the cached Raw struct instantiate /
/// `by_value_payload_annotation` intern. The field row is the TypeDecl
/// `name_path()` identity, so intern_key / lookup / the enum-base
/// registry key name that layout.
fn payload_enum_layout_intern(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    lookup: &str,
) -> Option<String> {
    let intern_key = intern_class_key_from_registry(registry, lookup, true);
    if let Some(name) = intern_if_payload_enum_layout(registry, layouts, &intern_key) {
        return Some(name);
    }
    if intern_key != lookup
        && let Some(name) = intern_if_payload_enum_layout(registry, layouts, lookup)
    {
        return Some(name);
    }
    if let Some(key) = registry.enum_base_registry_key(lookup)
        && let Some(name) = intern_if_payload_enum_layout(registry, layouts, &key)
    {
        return Some(name);
    }
    None
}

fn intern_if_payload_enum_layout(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    key: &str,
) -> Option<String> {
    if !registry.is_enum_base(key) || !registry.enum_base_has_payload(key) {
        return None;
    }
    intern_name_for_payload_enum_key(registry, layouts, key).map(|(_, name)| name)
}

fn intern_name_for_payload_enum_key(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    key: &str,
) -> Option<(majit_ir::descr::StructId, String)> {
    let intern = intern_class_key_from_registry(registry, key, true);
    if let Some((sid, _)) = layout_for_owner(layouts, generic_owner_lookup(&intern)) {
        return Some((sid, intern));
    }
    if let Some(Some(ci)) = registry.class_identity.get(key)
        && let Some((sid, _)) = layout_for_owner(layouts, generic_owner_lookup(&ci.spelling))
    {
        return Some((sid, ci.spelling.clone()));
    }
    if intern != key
        && let Some((sid, _)) = layout_for_owner(layouts, generic_owner_lookup(key))
    {
        return Some((sid, key.to_string()));
    }
    None
}

fn field_spelling_lltype(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    spelling: &str,
    parent_gckind: crate::translator::rtyper::lltypesystem::lltype::GcKind,
    field_index: usize,
    building: &mut HashMap<
        String,
        crate::translator::rtyper::lltypesystem::lltype::ForwardReference,
    >,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType};

    let spelling = spelling.trim();
    // `Box<[T]>` / `Box<str>` / `Box<dyn Trait>` is two words. Peeling it
    // like a thin `Box<T>` leaves `pointer_field_lltype` with an unsized
    // pointee, which collapses to one `Address` and drops `.len()`.
    if let Some(fat) = fat_box_field_lltype(spelling) {
        return fat;
    }
    // `*mut dyn Trait` / `*const [T]` / `&dyn Trait` / `Option<*mut dyn ..>`
    // is two words (data + metadata). A one-word Address places later
    // fields one word early (`lltype` models the fat pointer as a struct).
    if let Some(fat) = fat_dyn_pointer_field_lltype(spelling) {
        return fat;
    }
    if let Some(pointee) = peel_one_pointer(spelling) {
        // `rffi.py` `CCHARP`: a raw `*u8` field is `Ptr(Array(Char,
        // nolength))` in any owner. A GC struct may hold a raw `char *`.
        // Size stays one word. `*mut i8` inside a Raw owner stays Address
        // (`addrinfo.ai_canonname`).
        if pointee == "u8" {
            return crate::translator::rtyper::lltypesystem::rffi::CCHARP.clone();
        }
        if pointee == "i8" && (spelling.starts_with("*const ") || parent_gckind == GcKind::Raw) {
            return LowLevelType::Address;
        }
        return pointer_field_lltype(registry, layouts, &pointee, building);
    }
    if let Some(scalar) = scalar_lltype(spelling) {
        return scalar;
    }
    // `Option<NonZeroUsize>` is the niche word, not an Option container.
    if let Some(niche) = niche_word_lltype(spelling) {
        return niche;
    }
    if is_string_spelling(spelling) {
        return crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone();
    }
    // `Option<T>` of a harvested raw-word owner is the nullable interior
    // `Ptr(T)` (`lltype.py` interior pointer / `_interior_ptr`). By-value
    // `T` is inline storage or its own raw-malloc intern; `&T` is that
    // pointer. Intern of the Option field must share the intern ROW of
    // `Option<&T>` (`peel_one_pointer` of the latter already returns `T`).
    // A fieldless enum intern is the integer tag, not `Ptr`.
    if let Some(pointee) = option_raw_word_payload_pointee(registry, spelling) {
        return pointer_field_lltype(registry, layouts, &pointee, building);
    }
    // Nested payload-enum field: Ptr of the same intern instantiate /
    // `by_value_payload_annotation` mint (`lltype.malloc` flavor='raw').
    // Inlining the discriminant Struct or falling to Address made
    // setattr of that intern fail. A registered fieldless-enum
    // spelling (not the u8 layout flattening) is Signed (`s_int`).
    // RootScope-style raw structs fall through and stay inlined.
    if let Some(enum_t) = enum_base_field_lltype(registry, layouts, spelling, building) {
        return enum_t;
    }
    let Some(container) = owner_ll_container(registry, layouts, spelling, building) else {
        return LowLevelType::Address;
    };
    // A by-value field is the container itself. An unresolved forward
    // reference cannot be inlined (`_note_inlined_into`), and a Gc container
    // can only be inlined as field 0 of a Gc struct.
    let child_gc = container._gckind();
    let unresolved =
        matches!(container, LowLevelType::ForwardReference(ref fwd) if fwd.resolved().is_none());
    let can_inline = !unresolved
        && (child_gc == GcKind::Raw
            || (child_gc == GcKind::Gc && parent_gckind == GcKind::Gc && field_index == 0));
    if can_inline && container.is_container_type() {
        container
    } else {
        LowLevelType::Address
    }
}

/// Payload pointee of `Option<T>` when `T` is a harvested raw-word owner.
///
/// Strips one `&` / `&mut` so `Option<&T>` (already handled by
/// [`peel_one_pointer`] when the inner is a pointer word) and
/// `Option<T>` share `Ptr(T)`. A fieldless enum is the integer tag
/// (`enum_base_field_lltype` Signed), not an interior pointer.
fn option_raw_word_payload_pointee(
    registry: &crate::front::StructFieldRegistry,
    spelling: &str,
) -> Option<String> {
    let inner = angle_wrapper_inner(spelling, &["Option"])?;
    let pointee = inner
        .strip_prefix("&mut ")
        .map(str::trim)
        .or_else(|| inner.strip_prefix('&').map(str::trim))
        .unwrap_or(inner.as_str())
        .trim();
    if !registry.raw_word_owner_contains(pointee) {
        return None;
    }
    if registry.is_enum_base(pointee) && !registry.enum_base_has_payload(pointee) {
        return None;
    }
    Some(pointee.to_string())
}

fn pointer_field_lltype(
    registry: &crate::front::StructFieldRegistry,
    layouts: &crate::codewriter::call::StructLayoutTable,
    pointee: &str,
    building: &mut HashMap<
        String,
        crate::translator::rtyper::lltypesystem::lltype::ForwardReference,
    >,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};

    let pointee = pointee.trim();
    if is_string_spelling(pointee) {
        return crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone();
    }
    // `*mut i8` in a managed owner stays the Ref erasure. `*mut u8` is
    // `rffi.py` `CCHARP` in `field_spelling_lltype` for any owner.
    // A wider scalar pointer is the raw address word.
    if pointee == "i8" {
        return crate::translator::rtyper::lltypesystem::lltype::GCREF.clone();
    }
    if let Some(scalar) = scalar_lltype(pointee) {
        let _ = scalar;
        return LowLevelType::Address;
    }
    let Some(container) = owner_ll_container(registry, layouts, pointee, building) else {
        return LowLevelType::Address;
    };
    let to = match container {
        LowLevelType::Struct(st) => PtrTarget::Struct(*st),
        LowLevelType::ForwardReference(fwd) => PtrTarget::ForwardReference(*fwd),
        _ => return LowLevelType::Address,
    };
    LowLevelType::Ptr(Box::new(Ptr { TO: to }))
}

/// `Option<NonZeroUsize>` / `Option<NonZero<usize>>` is one integer word.
fn niche_word_lltype(
    spelling: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    let spelling = spelling.trim();
    let start = spelling.rfind("Option<")?;
    let prefix = &spelling[..start];
    if prefix.contains(['<', '>']) || !(prefix.is_empty() || prefix.ends_with("::")) {
        return None;
    }
    let inner = spelling[start + "Option<".len()..]
        .strip_suffix('>')?
        .trim();
    let inner_leaf = inner.rsplit("::").next().unwrap_or(inner).trim();
    let word = if let Some(arg) = inner_leaf
        .strip_prefix("NonZero<")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        arg.trim()
    } else {
        let rest = inner_leaf.strip_prefix("NonZero")?;
        match rest {
            "Usize" => "usize",
            "Isize" => "isize",
            "U8" => "u8",
            "U16" => "u16",
            "U32" => "u32",
            "U64" => "u64",
            "U128" => "u128",
            "I8" => "i8",
            "I16" => "i16",
            "I32" => "i32",
            "I64" => "i64",
            "I128" => "i128",
            _ => return None,
        }
    };
    scalar_lltype(word)
}

pub(crate) fn scalar_lltype(
    spelling: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    scalar_lltype_for(spelling, crate::layout::target_signed_size())
}

pub(crate) fn scalar_lltype_for(
    spelling: &str,
    signed_size: usize,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    Some(match spelling {
        "i8" | "i16" | "i32" | "isize" => LowLevelType::Signed,
        "u8" | "u16" | "u32" | "usize" => LowLevelType::Unsigned,
        // SignedLongLong is used only when the target's Signed is 4 bytes.
        "i64" if signed_size == 4 => LowLevelType::SignedLongLong,
        "u64" if signed_size == 4 => LowLevelType::UnsignedLongLong,
        "i64" => LowLevelType::Signed,
        "u64" => LowLevelType::Unsigned,
        "i128" => LowLevelType::SignedLongLongLong,
        "u128" => LowLevelType::UnsignedLongLongLong,
        "f64" => LowLevelType::Float,
        "f32" => LowLevelType::SingleFloat,
        "bool" => LowLevelType::Bool,
        // Rust `char` is a Unicode scalar (`SomeUnicodeCodePoint`).
        // `*mut u8` is spelled `u8` (`rffi.py` CCHARP), not `char`.
        "char" => LowLevelType::UniChar,
        "()" => LowLevelType::Void,
        _ => return None,
    })
}

/// `lltype_to_annotation` of [`scalar_lltype_for`]. `SignedLongLong` is
/// `SomeInteger(knowntype=r_longlong)`; `Signed` is `knowntype=int`.
pub(crate) fn integer_annotation_for_spelling(
    spelling: &str,
    signed_size: usize,
) -> Option<crate::annotator::model::SomeValue> {
    let ll = scalar_lltype_for(spelling, signed_size)?;
    if !ll.is_number() {
        return None;
    }
    Some(crate::translator::rtyper::llannotation::lltype_to_annotation(ll))
}

fn is_string_spelling(spelling: &str) -> bool {
    matches!(
        spelling,
        "str" | "String" | "std::string::String" | "alloc::string::String" | "Utf8Str"
    ) || spelling.ends_with("::Utf8Str")
}

/// One pointer word: `&T` / `&mut T` / `*const T` / `*mut T` / `Box<T>` /
/// `NonNull<T>`, plus `Option` of one of those (the null niche).
fn peel_one_pointer(spelling: &str) -> Option<String> {
    let t = spelling.trim();
    if crate::fat_ptr_layout::spelling_is_fat_ptr(t) {
        return None;
    }
    if let Some(rest) = t
        .strip_prefix("*const ")
        .or_else(|| t.strip_prefix("*mut "))
    {
        return Some(rest.trim().to_string());
    }
    if let Some(rest) = t.strip_prefix("&mut ") {
        return Some(rest.trim().to_string());
    }
    if let Some(rest) = t.strip_prefix('&') {
        let rest = rest.trim();
        if let Some(after_life) = rest.strip_prefix('\'') {
            let rest = after_life
                .split_once(char::is_whitespace)
                .map(|(_, rhs)| rhs.trim())
                .unwrap_or(after_life);
            return Some(rest.to_string());
        }
        return Some(rest.to_string());
    }
    if let Some(inner) = angle_wrapper_inner(t, &["Box", "NonNull"]) {
        if angle_wrapper_inner(t, &["Box"]).is_some() && is_fat_pointee(&inner) {
            return None;
        }
        return Some(inner);
    }
    if let Some(inner) = angle_wrapper_inner(t, &["Option"])
        && peel_one_pointer(&inner).is_some()
    {
        return peel_one_pointer(&inner);
    }
    None
}

/// Payload of `Option<P>` that is itself one pointer word (`&T` /
/// `*mut T` / `Box<T>` / `NonNull<T>`). `peel_one_pointer` of a nested
/// `Option<&T>` is also a pointer word as a *type*; as a payload of
/// another Option that inner niche has no null left
/// (`model.py` `SomeObject.noneify`).
fn is_direct_pointer_word_spelling(spelling: &str) -> bool {
    let t = spelling.trim();
    if angle_wrapper_inner(t, &["Option"]).is_some() {
        return false;
    }
    peel_one_pointer(t).is_some()
}

/// `Box<[T]>`, `Box<str>`, and `Box<dyn Trait>`: data word then length word
/// (`fat_ptr_layout`). A thin `Box<T>` stays on `peel_one_pointer`.
fn fat_box_field_lltype(
    spelling: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    let inner = angle_wrapper_inner(spelling, &["Box"])?;
    if !is_fat_pointee(&inner) {
        return None;
    }
    two_word_fat_struct(spelling)
}

/// A `Box<[T]>` field of an `_alloc_flavor_ = "raw"` owner, annotated as
/// the two words [`fat_box_field_lltype`] lays out (`two_word_fat_struct`),
/// in `fat_ptr_layout::probe()` order. The data word is a raw nolength
/// `Ptr(Array(ITEM))` (`rlist.rs` `rust_vec_items_array_ptr_lltype`), which
/// `history.getkind` reads as `'int'`; the length word is a non-negative
/// Signed, as `len()` of a list is. A raw struct holds no GC array
/// (`rclass.py` `getgcflavor`), so the `SomeList` → `GcArray` projection
/// of a GC owner's field does not apply. `None` for an item with no
/// scalar lltype: a raw `Ptr(Array(STRPTR))` item would annotate as
/// `SomePtr`, not the `SomeString` its readers union with, and no
/// `annlowlevel.hlstr` conversion is ported, so a `String` item keeps
/// the list projection.
pub(crate) fn raw_owner_boxed_slice_annotation(spelling: &str) -> Option<SomeValue> {
    fat_box_field_lltype(spelling)?;
    let inner = angle_wrapper_inner(spelling, &["Box"])?;
    let item_spelling = inner
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .map(str::trim)?;
    let item = scalar_lltype(item_spelling)?;
    let data = crate::translator::rtyper::llannotation::lltype_to_annotation(
        crate::translator::rtyper::rlist::rust_vec_items_array_ptr_lltype(&item),
    );
    let len = SomeValue::Integer(SomeInteger::new(true, false));
    let layout = crate::fat_ptr_layout::probe();
    let items = if layout.len_offset < layout.data_offset {
        vec![len, data]
    } else {
        vec![data, len]
    };
    Some(SomeValue::Tuple(super::model::SomeTuple::new(items)))
}

/// `*mut dyn Trait` / `*const [T]` / `&dyn Trait` / `Option<*mut dyn ..>`:
/// data + metadata. `Box<[T]>` stays on `fat_box_field_lltype`.
fn fat_dyn_pointer_field_lltype(
    spelling: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    if !crate::fat_ptr_layout::spelling_is_fat_ptr(spelling) {
        return None;
    }
    if angle_wrapper_inner(spelling, &["Box"]).is_some() {
        return None;
    }
    two_word_fat_struct(spelling)
}

pub(crate) fn two_word_fat_struct(
    spelling: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType};

    let data = LowLevelType::Address;
    let len = LowLevelType::Signed;
    let layout = crate::fat_ptr_layout::probe();
    let fields = if layout.len_offset < layout.data_offset {
        vec![("len".to_string(), len), ("data".to_string(), data)]
    } else {
        vec![("data".to_string(), data), ("len".to_string(), len)]
    };
    Some(LowLevelType::Struct(Box::new(
        crate::translator::rtyper::lltypesystem::lltype::Struct::registry_fields(
            spelling,
            fields,
            GcKind::Raw,
        ),
    )))
}

/// Window shell of a shared `&[u8]` / `*const [u8]`.
/// `{data: CCHARP, len: Signed}` (`rffi.get_nonmovingbuffer`). Upstream
/// `SomePtr` is nullable, so `Option<&[u8]>` is the same pair (`None` is a
/// null data word).
pub(crate) fn dyn_fat_window_annotation() -> SomeValue {
    let data = crate::translator::rtyper::llannotation::lltype_to_annotation(
        crate::translator::rtyper::lltypesystem::rffi::CCHARP.clone(),
    );
    let len = SomeValue::Integer(SomeInteger::new(true, false));
    let layout = crate::fat_ptr_layout::probe();
    let items = if layout.len_offset < layout.data_offset {
        vec![len, data]
    } else {
        vec![data, len]
    };
    SomeValue::Tuple(SomeTuple::new(items))
}

/// Inner `dyn Trait` spelling of a fat dyn pointer field, after stripping
/// `&` / `*mut` / `Box<>` / a leading `'lifetime`.
fn is_dyn_trait_spelling(s: &str) -> bool {
    s == "dyn" || s.starts_with("dyn ") || s.starts_with("(dyn ")
}

fn is_fat_pointee(inner: &str) -> bool {
    let inner = inner.trim();
    if inner == "str" || inner.ends_with("::str") || is_dyn_trait_spelling(inner) {
        return true;
    }
    inner
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .is_some_and(|body| !body.contains(';'))
}

fn angle_wrapper_inner(spelling: &str, leaves: &[&str]) -> Option<String> {
    let t = spelling.trim();
    let (head, rest) = t.split_once('<')?;
    if !rest.ends_with('>') {
        return None;
    }
    let leaf = head.trim().rsplit("::").next().unwrap_or(head.trim());
    if !leaves.contains(&leaf) {
        return None;
    }
    let inner = &rest[..rest.len() - 1];
    if top_level_comma(inner) {
        return None;
    }
    Some(inner.trim().to_string())
}

fn top_level_comma(spelling: &str) -> bool {
    let mut depth = 0i32;
    for ch in spelling.chars() {
        match ch {
            '<' => depth += 1,
            '>' => depth -= 1,
            ',' if depth == 0 => return true,
            _ => {}
        }
    }
    false
}

fn projected_contains_list(value: &SomeValue) -> bool {
    match value {
        // `DictDef` equality is the identity of its key and value cells
        // (`dictdef.py` `same_as`). A fresh `SomeDict` on reflow fails
        // `setbinding` the same way a fresh `ListDef` does, so a dict
        // root is cached in the same `projected_roots` map.
        SomeValue::List(_) | SomeValue::Dict(_) => true,
        SomeValue::Tuple(tuple) => tuple.items.iter().any(projected_contains_list),
        _ => false,
    }
}

/// Last declared field when it is a flexible array (`[T; 0]` /
/// `Array<T; 0>`), the `GcStruct._arrayfld` fact (`lltype.py`). The
/// field *name* is whatever the declaration wrote; a renamed struct
/// with the same tail shape answers the same way, and a same-leaf
/// struct whose last field is not a flexible array does not.
/// The owner stays a struct unless [`flexible_gcarray_wrapper_items_field`]
/// matches the two-field `GcArray` layout.
#[cfg(test)]
pub(super) fn flexible_gcarray_items_field(
    reg: &crate::front::StructFieldRegistry,
    owner: &str,
) -> Option<(String, String)> {
    let rows = reg.field_rows(owner)?;
    let last = rows.last()?;
    let (_, 0) = crate::front::mir::shaped_array_parts(&last.ty)? else {
        return None;
    };
    Some((last.name.clone(), last.ty.clone()))
}

/// Integer-word field type. The `GcArray` length header is a word
/// (`lltype.py` Array length is Signed). Layout of the field, not its
/// declared name.
fn field_ty_is_integer_word(ty: &str) -> bool {
    matches!(
        ty.trim().rsplit("::").next().unwrap_or(ty.trim()),
        "i8" | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
    )
}

/// Last field of a `GcArray` wrapper: exactly two fields, an integer
/// word then `[T; 0]`. `lltype.py` `GcArray` is this layout; a
/// `GcStruct` with `_arrayfld` keeps every other name in `_flds`
/// (`Struct.__init__`).
fn flexible_gcarray_wrapper_items_field(
    rows: &[crate::front::FieldRow],
) -> Option<(String, String)> {
    let [header, items] = rows else {
        return None;
    };
    if !field_ty_is_integer_word(&header.ty) {
        return None;
    }
    let (_, 0) = crate::front::mir::shaped_array_parts(&items.ty)? else {
        return None;
    };
    Some((items.name.clone(), items.ty.clone()))
}

/// Primitive `ITEM` of an `_arrayfld` tail (`rlist.py`
/// `get_itemarray_lowleveltype`). Word integers follow
/// [`scalar_lltype`] (`lltype.py` `Number` by sign and width); `f64`
/// maps to Float. Object and struct items stay off this path so the
/// owner can keep `FixedSizeListRepr`.
pub(crate) fn flexible_gcarray_primitive_item(
    items_ty: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    let (item, 0) = crate::front::mir::shaped_array_parts(items_ty)? else {
        return None;
    };
    match item {
        "i64" | "u64" | "isize" | "usize" | "f64" => scalar_lltype(item),
        _ => None,
    }
}

/// `[u8; 0]` / `[i8; 0]` is the erased array-helper tail
/// (`GcTypedArray.items`): ITEM is the wrapper's ArrayKind / a later
/// slice cast (`gcarray_from_pyobject_vec` → `[PyObject]`), not
/// Unsigned. Projecting the block as `SomeList` of the storage byte
/// made that residual declare List(r_uint) and
/// `__cast_instance_intrinsic` onto `[PyObject]` pass the integer
/// list through (`cast_instance_intrinsic` List-to-List identity).
fn flexible_gcarray_erased_byte_tail(items_ty: &str) -> bool {
    let Some((item, 0)) = crate::front::mir::shaped_array_parts(items_ty) else {
        return false;
    };
    matches!(item, "u8" | "i8")
}

/// `SomePtr(GcArray(ITEM))` for a scalar `_arrayfld` block
/// (`lltype.py` `GcArray`, `llannotation.py` `lltype_to_annotation`).
fn flexible_gcarray_block_annotation(items_ty: &str) -> Option<SomeValue> {
    use crate::translator::rtyper::lltypesystem::lltype::{Array, Ptr, PtrTarget};
    let item = flexible_gcarray_primitive_item(items_ty)?;
    Some(
        crate::translator::rtyper::llannotation::lltype_to_annotation(Ptr {
            TO: PtrTarget::Array(Array::gc(item)),
        }),
    )
}

/// Resolve harvested `_immutable_fields_` for an intern key.
///
/// Exact key wins when other spellings resolve to different lists. Remaining
/// lookup is `alloc_flavor_raw_identity_matches` (canonical name, crate-stripped
/// key) plus the generic peel `key.split('<').next()` used by
/// `alloc_flavor_raw_contains`. No enum `X::Variant` → `X` fallback:
/// `_immutable_fields_` is per class and `ClassDesc.add_mixins` / base
/// inheritance already unions a base's set.
fn lookup_immutable_fields_entries<'a>(
    map: &'a HashMap<String, Vec<(String, crate::model::ImmutableRank)>>,
    key: &str,
) -> Option<&'a [(String, crate::model::ImmutableRank)]> {
    if let Some(entries) = map.get(key) {
        return (!entries.is_empty()).then_some(entries.as_slice());
    }
    if let Some(entries) = lookup_immutable_fields_identity(map, key) {
        return Some(entries);
    }
    let peeled = key.split('<').next().unwrap_or(key);
    if peeled != key {
        if let Some(entries) = map.get(peeled) {
            return (!entries.is_empty()).then_some(entries.as_slice());
        }
        return lookup_immutable_fields_identity(map, peeled);
    }
    None
}

fn lookup_immutable_fields_identity<'a>(
    map: &'a HashMap<String, Vec<(String, crate::model::ImmutableRank)>>,
    path: &str,
) -> Option<&'a [(String, crate::model::ImmutableRank)]> {
    let identity = majit_ir::descr::canonical_struct_name(path);
    if identity != path
        && let Some(entries) = map.get(&identity)
        && !entries.is_empty()
    {
        return Some(entries.as_slice());
    }
    let stripped = crate::front::mir::strip_crate_prefix(path);
    if stripped != path
        && let Some(entries) = map.get(&stripped)
        && !entries.is_empty()
    {
        return Some(entries.as_slice());
    }
    None
}

impl Bookkeeper {
    /// RPython `Bookkeeper.__init__(self, annotator)` (bookkeeper.py).
    /// Once the annotator driver lands, this constructor takes an
    /// `annotator` backlink; for now it just initialises the bare
    /// storage slots.
    pub fn new() -> Self {
        Self::new_with_policy(AnnotatorPolicy::new())
    }

    pub fn new_with_policy(policy: AnnotatorPolicy) -> Self {
        Bookkeeper {
            annotator: RefCell::new(Weak::new()),
            policy,
            position_key: RefCell::new(None),
            listdefs: RefCell::new(HashMap::new()),
            projected_roots: RefCell::new(HashMap::new()),
            dictdefs: RefCell::new(HashMap::new()),
            descs: RefCell::new(DescMap::new()),
            classdefs: RefCell::new(Vec::new()),
            methoddescs: RefCell::new(HashMap::new()),
            frozenpbc_attr_families: RefCell::new(UnionFind::new(|desc: &DescKey| {
                Rc::new(RefCell::new(FrozenAttrFamily::new(*desc)))
            })),
            classpbc_attr_families: RefCell::new(IndexMap::new()),
            pbc_maximal_call_families: RefCell::new(UnionFind::new(|desc: &DescKey| {
                Rc::new(RefCell::new(CallFamily::new(*desc)))
            })),
            emulated_pbc_calls: RefCell::new(IndexMap::new()),
            _jit_annotation_cache: RefCell::new(HashMap::new()),
            erasing_pairs_descs: RefCell::new(IndexMap::new()),
            immutable_cache: RefCell::new(HashMap::new()),
            pending_specializations: RefCell::new(Vec::new()),
            all_specializations: RefCell::new(IndexMap::new()),
            position_entered: std::cell::Cell::new(false),
            needs_generic_instantiate: RefCell::new(std::collections::BTreeMap::new()),
            struct_fields: RefCell::new(None),
            enum_variant_by_discriminant: RefCell::new(None),
            enum_variant_stripped_keys: RefCell::new(Vec::new()),
            struct_root_classes: RefCell::new(HashMap::new()),
            exception_carrier: RefCell::new(None),
            exception_carrier_handle: RefCell::new(None),
            trait_unique_impls: RefCell::new(HashMap::new()),
            struct_layouts: RefCell::new(None),
            field0_parents: RefCell::new(HashSet::new()),
            trait_family_bases: RefCell::new(HashMap::new()),
            pending_struct_row_projection: RefCell::new(Vec::new()),
            projected_struct_rows: RefCell::new(std::collections::HashSet::new()),
            struct_roots_projected: RefCell::new(std::collections::BTreeSet::new()),
            raw_alloc_flavor_structs: RefCell::new(HashSet::new()),
            immutable_fields_structs: RefCell::new(HashMap::new()),
            exception_class_hierarchies: RefCell::new(Vec::new()),
            profilefunc_family: RefCell::new(Vec::new()),
            profilefunc_paths: RefCell::new(Vec::new()),
            profilefunc_spellings: RefCell::new(Vec::new()),
            fnptr_family_fields: RefCell::new(HashSet::new()),
            fnptr_family_functions: RefCell::new(HashSet::new()),
        }
    }

    /// TODO: no upstream equivalent.  Wire the pyre-only
    /// `StructFieldRegistry` so [`Self::getuniqueclassdef_for_struct_root`]
    /// can project the registered `ClassDef.attrs` from struct-field
    /// metadata.
    ///
    /// May be called before or after roots are interned.
    /// [`Self::getuniqueclassdef_for_struct_root`] re-traverses and
    /// re-projects on every call, so a root cached before the registry
    /// arrived has its attrs back-filled on the next lookup (RPython grows
    /// class attrs as annotation proceeds).  A host interned before this
    /// call stays reachable under the registry's resolved identity:
    /// `bookkeeper.py` `Bookkeeper.getdesc` returns the existing
    /// descriptor for that class object forever.  The host keeps the
    /// name it was minted with.  Idempotent: a second call overwrites
    /// the previous registry.
    pub fn set_struct_fields(&self, registry: Rc<crate::front::StructFieldRegistry>) {
        *self.struct_fields.borrow_mut() = Some(registry.clone());
        // A root walked under the previous registry (or under none) has
        // to be walked again under this one.
        self.struct_roots_projected.borrow_mut().clear();
        let old_keys: Vec<(String, HostObject)> = self
            .struct_root_classes()
            .iter()
            .map(|(k, h)| (k.clone(), h.clone()))
            .collect();
        for (old_key, host) in old_keys {
            let resolved = intern_class_key_from_registry(&registry, &old_key, true);
            if resolved == old_key {
                continue;
            }
            if !self.struct_root_classes.borrow().contains_key(&resolved) {
                self.insert_struct_root_class(resolved, host);
            }
        }
    }

    /// Thread harvested `_alloc_flavor_ = raw` structs and stamp already
    /// interned hosts (`rclass.py getgcflavor` / `classdesc.get_param`).
    /// Order-independent with intern: a host minted before this call is
    /// restamped on the next set.
    pub fn set_raw_alloc_flavor_structs(&self, names: HashSet<String>) {
        *self.raw_alloc_flavor_structs.borrow_mut() = names;
        let hosts: Vec<(String, HostObject)> = self
            .struct_root_classes
            .borrow()
            .iter()
            .map(|(k, h)| (k.clone(), h.clone()))
            .collect();
        for (key, host) in hosts {
            self.stamp_raw_alloc_flavor(&host, &key);
        }
    }

    /// The harvested `_alloc_flavor_ = raw` identities, for the legacy
    /// resolver's comparison baseline.
    pub fn raw_alloc_flavor_structs(&self) -> HashSet<String> {
        self.raw_alloc_flavor_structs.borrow().clone()
    }

    /// `rclass.py getgcflavor(classdef) == 'raw'` for a struct path, over
    /// the harvested `_alloc_flavor_ = raw` set.
    pub(crate) fn is_raw_alloc_flavor(&self, path: &str) -> bool {
        crate::front::llbc_hints::alloc_flavor_raw_contains(
            &self.raw_alloc_flavor_structs.borrow(),
            path,
        )
    }

    /// `classdesc.get_param('_alloc_flavor_')` carrier on the interned class.
    fn stamp_raw_alloc_flavor(&self, host: &HostObject, key: &str) {
        if self.is_raw_alloc_flavor(key) {
            host.class_set("_alloc_flavor_", ConstValue::byte_str("raw"));
        }
    }

    /// Thread harvested `_immutable_fields_` declarations and stamp already
    /// interned hosts (`classdesc.py ClassDesc.__init__` reads `cls.__dict__['_immutable_fields_']`).
    pub fn set_immutable_fields_structs(
        &self,
        by_struct: HashMap<String, Vec<(String, crate::model::ImmutableRank)>>,
    ) {
        *self.immutable_fields_structs.borrow_mut() = by_struct;
        let hosts: Vec<(String, HostObject)> = self
            .struct_root_classes
            .borrow()
            .iter()
            .map(|(k, h)| (k.clone(), h.clone()))
            .collect();
        for (key, host) in hosts {
            self.stamp_immutable_fields(&host, &key);
        }
    }

    fn stamp_immutable_fields(&self, host: &HostObject, key: &str) {
        let map = self.immutable_fields_structs.borrow();
        let Some(entries) = lookup_immutable_fields_entries(&map, key) else {
            return;
        };
        if entries.is_empty() {
            return;
        }
        let items: Vec<ConstValue> = entries
            .iter()
            .map(|(field, rank)| ConstValue::byte_str(format!("{field}{}", rank.suffix())))
            .collect();
        host.class_set("_immutable_fields_", ConstValue::List(Arc::new(items)));
    }

    /// Install the closed `ProfileFunc` family (`setllprofile` /
    /// `_trace`). `descriptions` are the interned `FunctionDesc`s
    /// `CallRegistry` already holds for those paths — a second
    /// `HostObject::new_user_function` would be a distinct callable
    /// (`HostObject` Arc identity).
    pub fn set_profilefunc_family(
        &self,
        descriptions: Vec<super::description::DescEntry>,
        paths: Vec<String>,
        spellings: Vec<String>,
    ) {
        *self.profilefunc_family.borrow_mut() = descriptions;
        *self.profilefunc_paths.borrow_mut() = paths;
        *self.profilefunc_spellings.borrow_mut() = spellings;
    }

    /// Nullable PBC of the published `ProfileFunc` family, or `s_None`
    /// when no member is interned yet so a later store can union in.
    pub(crate) fn profilefunc_pbc_or_none(&self) -> SomeValue {
        let descs = self.profilefunc_family.borrow().clone();
        if descs.is_empty() {
            super::model::s_none()
        } else {
            SomeValue::PBC(super::model::SomePBC::new(descs, true))
        }
    }

    /// Whether `spelling` names the `ProfileFunc` slot. Matches the alias
    /// leaf and published expanded `fn(...)` spellings; generic `fn` /
    /// `Option<fn>` stay `SomePtr`.
    pub(crate) fn is_profilefunc_type_spelling(&self, spelling: &str) -> bool {
        if crate::profilefunc_family::spelling_is_profilefunc(spelling) {
            return true;
        }
        let inner = strip_generic_leaf(spelling.trim(), "Option")
            .map(str::trim)
            .unwrap_or(spelling.trim());
        self.profilefunc_spellings.borrow().iter().any(|known| {
            let known_inner = strip_generic_leaf(known.trim(), "Option")
                .map(str::trim)
                .unwrap_or(known.trim());
            known == spelling
                || known == inner
                || known_inner == inner
                || known_inner == spelling.trim()
        })
    }

    /// Whether `segments` name a published `ProfileFunc` family member.
    pub(crate) fn is_profilefunc_graph_path(&self, segments: &[String]) -> bool {
        if crate::profilefunc_family::is_profilefunc_graph_path(segments) {
            return true;
        }
        if segments.is_empty() {
            return false;
        }
        let key = segments.join("::");
        self.profilefunc_paths.borrow().iter().any(|path| {
            path == &key
                || path.ends_with(&format!("::{key}"))
                || key.ends_with(&format!("::{path}"))
        })
    }

    /// Name the interpreter's error carrier object (see the
    /// `exception_carrier` field doc).  An empty path names none.
    /// First mint of this key receives base `Exception` via
    /// [`Self::default_class_bases`]. Call this before the struct-root
    /// prologue so a later `intern_class_by_qualname` header walk cannot
    /// freeze a different base.
    pub fn set_exception_carrier(&self, carrier_path: &str) {
        *self.exception_carrier.borrow_mut() =
            (!carrier_path.is_empty()).then(|| self.intern_class_key(carrier_path));
    }

    /// Intern the transparent handle as a subclass of the object class.
    /// Identity-aliasing the two spellings onto one `ClassDef` made
    /// getattr of the handle's `.0` / a `MutRef<Handle>.value` resolve
    /// on the payload, which has no such field. The handle keeps its
    /// own layout (`ClassDesc._init_classdef`); `issubclass` still
    /// reaches `Exception` through the object. No-op when no object
    /// class is named or the handle is the same key.
    pub fn alias_exception_carrier_handle(self: &Rc<Self>, handle_path: &str) {
        if handle_path.is_empty() {
            return;
        }
        let handle_key = self.intern_class_key(handle_path);
        let Some(class_host) = self.exception_carrier_class() else {
            return;
        };
        let class_key = self.exception_carrier.borrow().clone().unwrap_or_default();
        if handle_key == class_key {
            return;
        }
        *self.exception_carrier_handle.borrow_mut() = Some(handle_key.clone());
        let _ = self.intern_class_by_qualname_with_bases(&handle_key, vec![class_host]);
    }

    /// The error carrier's class object, minted on first request.  `None`
    /// when no carrier is named. Empty `__bases__` so
    /// [`Self::default_class_bases`] attaches `Exception` on first mint.
    pub fn exception_carrier_class(self: &Rc<Self>) -> Option<HostObject> {
        let key = self.exception_carrier.borrow().clone()?;
        Some(self.intern_class_by_qualname_with_bases(&key, vec![]))
    }

    pub(crate) fn exception_carrier_handle_key(&self, root: &str) -> bool {
        let key = self.intern_class_key(root);
        self.exception_carrier_handle.borrow().as_deref() == Some(key.as_str())
    }

    /// Whether `spelling` names the registered exception carrier handle or
    /// object class. `tyref_is_result_of_carrier` compares the error ADT
    /// to `ErrorCarrierSpec.carrier_path`; this is that compare on a
    /// Charon type string.
    fn exception_carrier_type_spelling(&self, spelling: &str) -> bool {
        exception_carrier_type_spelling_keys(
            spelling,
            self.exception_carrier.borrow().as_deref(),
            self.exception_carrier_handle.borrow().as_deref(),
        )
    }

    /// `Result::Err` of `Result<Never, E>` / `Result<Infallible, E>` whose
    /// `E` is the exception carrier is the carrier ClassDef
    /// (`result_exc.rs` `peel_infallible_result`). A `Result<(), E>` match
    /// keeps both variants as the Result ADT so `Ok` ∪ `Err` is
    /// `result::Result` (`bookkeeper.py` `getuniqueclassdef(cls)`).
    fn carrier_result_err_is_exception(&self, enum_root: &str) -> bool {
        if self.exception_carrier.borrow().is_none() {
            return false;
        }
        let lookup = normalize_class_qualname(enum_root);
        let template = majit_ir::descr::strip_generic_args(&lookup);
        let leaf = template.rsplit("::").next().unwrap_or(template.as_ref());
        if leaf != "Result" {
            return false;
        }
        match result_generic_args(&lookup) {
            Some(args) if args.len() == 2 => {
                let ok = args[0].trim();
                self.exception_carrier_type_spelling(args[1].trim())
                    && (crate::front::result_exc::type_spelling_is_uninhabited(ok)
                        || ok == "??scalar")
            }
            _ => false,
        }
    }

    /// The `__bases__` a first mint of class `key` receives when nothing
    /// else supplies one: `Exception` for the error carrier, none otherwise.
    fn default_class_bases(&self, key: &str) -> Vec<HostObject> {
        if self.exception_carrier.borrow().as_deref() == Some(key) {
            let exception = crate::flowspace::model::HOST_ENV
                .lookup_exception_class("Exception")
                .expect("HOST_ENV missing builtin Exception");
            return vec![exception];
        }
        if self.exception_carrier_handle_key(key)
            && let Some(object_key) = self.exception_carrier.borrow().clone()
            && let Some(host) = self.struct_root_classes.borrow().get(&object_key)
        {
            return vec![host.clone()];
        }
        Vec::new()
    }

    /// Share `CallControl`'s layout table. The handle is the existing map,
    /// not a copy of the built lltypes.
    pub fn set_struct_layouts(&self, layouts: crate::codewriter::call::StructLayoutTable) {
        *self.struct_layouts.borrow_mut() = Some(layouts);
    }

    /// Thread [`crate::front::mir::DeclaredGcFacts::field0_parent_ids`].
    pub fn set_field0_parents(&self, ids: HashSet<majit_ir::descr::StructId>) {
        *self.field0_parents.borrow_mut() = ids;
    }

    /// `SomePtr(Ptr(Struct))` for a pointer to the Raw owner `class_root`.
    /// `None` when the owner is not a registered Raw struct with field rows
    /// (a fieldless enum stays the integer shell).
    pub fn raw_struct_ptr_annotation(&self, class_root: &str) -> Option<super::model::SomeValue> {
        let registry = self.struct_fields.borrow();
        let registry = registry.as_ref()?;
        let layouts = self.struct_layouts.borrow().clone()?;
        raw_struct_ptr_from_layout(registry, &layouts, class_root)
    }

    /// True when `pointee` has a harvested layout whose gckind is Gc
    /// (`gc_struct_ids` / first-field ancestor). No layout is not GC.
    pub fn owner_layout_gckind_is_gc(&self, pointee: &str) -> bool {
        let layouts = self.struct_layouts.borrow();
        let Some(layouts) = layouts.as_ref() else {
            return false;
        };
        owner_layout_gckind_is_gc_with(layouts, pointee)
    }

    /// True when `pointee` has a harvested owner layout
    /// (`lltype.py` `Struct._first_struct`). No layout is unknown.
    pub fn owner_layout_is_declared(&self, pointee: &str) -> bool {
        let layouts = self.struct_layouts.borrow();
        let Some(layouts) = layouts.as_ref() else {
            return false;
        };
        owner_layout_is_declared_with(layouts, pointee)
    }

    /// Pointee of `*mut T` / `*const T` when T has a harvested owner
    /// layout, or is a declared-Gc two-field `{integer, [T; 0]}`
    /// wrapper (`lltype.py` `GcArray`). ArrayLen of that wrapper does
    /// not install a Struct row (`rptr.py` `PtrRepr.rtype_len`,
    /// `rlist.py` `ll_length`), so a layout-table miss is not unknown.
    pub fn raw_ptr_declared_owner_pointee<'a>(&self, class_root: &'a str) -> Option<&'a str> {
        let pointee = raw_ptr_adt_pointee(class_root)?;
        if self.owner_layout_is_declared(pointee) {
            return Some(pointee);
        }
        let fields = self.struct_fields.borrow();
        if struct_root_is_gcarray_ptr_wrapper(pointee, fields.as_deref()) {
            return Some(pointee);
        }
        None
    }

    /// Classdef-less `SomeInstance(can_be_None=True)` for a `*mut T` /
    /// `*const T` whose pointee has no harvested owner layout.
    ///
    /// `llannotation.py` `lltype_to_annotation` of
    /// `lltype.Ptr(lltype.OpaqueType(T))` (`rffi.py` `COpaquePtr`) is
    /// `SomePtr`. That intern's `can_be_none` is False (`lltype.py`
    /// `SomePtr.can_be_none`), so `binaryop.py` `is__default` folds
    /// `is_(p, None)` and `None ∪ Ptr` fails convert. Field projection
    /// of the same undeclared spelling is already this classdef-less
    /// instance (`project_struct_field_type` Impossible pointee).
    pub fn undeclared_raw_ptr_nullable_annotation(
        &self,
        class_root: &str,
    ) -> Option<super::model::SomeValue> {
        let layouts = self.struct_layouts.borrow();
        raw_ptr_undeclared_opaque_pointee(layouts.as_ref(), class_root)?;
        let pointee = raw_ptr_adt_pointee(class_root)?;
        let fields = self.struct_fields.borrow();
        if struct_root_is_gcarray_ptr_wrapper(pointee, fields.as_deref()) {
            return None;
        }
        Some(undeclared_raw_ptr_nullable_instance())
    }

    /// Intern predicate for a niche `Option<P>` of a GC instance or
    /// str-family pointee. GC instance-ness is the pointee's harvested
    /// layout gckind (`lltype.py` `Struct._first_struct`), never the
    /// spelling. No layouts answers not-GC for the instance arm.
    /// A by-value one-field rustc pointer-niche payload is reconstructed
    /// from the owner's declared field row.
    pub fn is_niche_option_gc_payload_spelling(&self, ty: &str) -> bool {
        {
            let layouts = self.struct_layouts.borrow();
            if crate::front::mir::is_niche_option_gc_payload_spelling(ty, layouts.as_ref()) {
                return true;
            }
        }
        let Some(inner) = majit_ir::descr::option_payload_spelling(ty.trim()) else {
            return false;
        };
        if inner.starts_with("*mut ")
            || inner.starts_with("*const ")
            || inner.starts_with('&')
            || crate::front::mir::is_rustc_pointer_niche_spelling(inner)
        {
            return false;
        }
        let Some(row_ty) = self.niche_option_one_field_pointer_payload(inner) else {
            return false;
        };
        let layouts = self.struct_layouts.borrow();
        crate::front::mir::is_niche_option_gc_payload_spelling(
            &format!("Option<{}>", row_ty.trim()),
            layouts.as_ref(),
        )
    }

    /// Stamp `registered_gc_ptr_payload_root` peels one
    /// `#[repr(transparent)]` rustc pointer-niche field so a by-value
    /// `Option` of that newtype is the nullable GC word. Intern
    /// reconstructs that from the payload's declared field row.
    /// Harvest may re-spell a transparent GC handle's `NonNull<PyObject>`
    /// as `*mut {Deref::Target}`; `FieldRow.is_rustc_pointer_niche` is the
    /// declared-type identity that spelling drops. A genuine `*mut T` field
    /// has no niche. `rclass.py` `InstanceRepr.convert_const(None)` is
    /// `null_instance`.
    fn niche_option_one_field_pointer_payload(&self, inner: &str) -> Option<String> {
        let key = self.intern_class_key(inner);
        let (row_ty, is_declared_pointer_niche) = {
            let guard = self.struct_fields.borrow();
            let rows = guard.as_ref()?.fields.get(&key)?;
            if rows.len() != 1 {
                return None;
            }
            (rows[0].ty.clone(), rows[0].is_rustc_pointer_niche)
        };
        (is_declared_pointer_niche || crate::front::mir::is_rustc_pointer_niche_spelling(&row_ty))
            .then_some(row_ty)
    }

    /// Intern of a by-value payload of type `ty`.
    ///
    /// Dest of `__cast_instance_intrinsic(x, ty)`, a positional payload
    /// field of type `ty`, and `robjmodel_instantiate` of a harvested
    /// `raw_word_owner` share this so they cannot drift. A harvested
    /// `raw_word_owner` stays `SomePtr` (one machine word,
    /// `history.getkind` `'int'`). A classed scalar that is not a
    /// raw-word owner promotes the named-field `SomePtr` to the
    /// `SomeInstance` `robjmodel_instantiate` writes for that class.
    pub fn by_value_payload_annotation(self: &Rc<Self>, ty: &str) -> SomeValue {
        let pointee = Self::pointee_spelling(ty);
        if self.record_declaration(pointee).is_some()
            && let Some(classdef) = self.classdef_for_known_struct_root(pointee)
        {
            return SomeValue::Instance(super::model::SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            ));
        }
        let s_value = self.project_struct_field_type(ty);
        if self.payload_ptr_promotes_to_instance(ty, &s_value) {
            self.struct_instance_annotation(ty).unwrap_or(s_value)
        } else {
            s_value
        }
    }

    /// Intern of `objectmodel.instantiate` of `class_name`.
    ///
    /// A harvested `raw_word_owner` (or a variant whose enum base is
    /// one) is the same `SomePtr` [`Self::by_value_payload_annotation`]
    /// gives that type. A variant spelling uses the enum base's intern
    /// so it unions with dest / payload of the base — one lltype, no
    /// second intern. `None` keeps the `SomeInstance` shell.
    pub fn instantiate_annotation(self: &Rc<Self>, class_name: &str) -> Option<SomeValue> {
        let intern_root = self.raw_word_owner_instantiate_root(class_name)?;
        let s = self.by_value_payload_annotation(&intern_root);
        matches!(s, SomeValue::Ptr(_)).then_some(s)
    }

    /// Registry spelling whose `SomePtr` intern `instantiate` of
    /// `class_name` must share. Membership is
    /// [`crate::front::StructFieldRegistry::raw_word_owner_contains`];
    /// `Enum::V` uses the enum base's membership (`is_enum_base` /
    /// `enum_base_registry_key`). Closures and `module::struct::Fmt`
    /// fail the enum-base gate on the parent.
    fn raw_word_owner_instantiate_root(&self, class_name: &str) -> Option<String> {
        let lookup = normalize_class_qualname(class_name);
        if lookup.is_empty() {
            return None;
        }
        let intern_key = self.intern_class_key(&lookup);
        let guard = self.struct_fields.borrow();
        let reg = guard.as_ref()?;
        if reg.raw_word_owner_contains(&intern_key) || reg.raw_word_owner_contains(&lookup) {
            return Some(intern_key);
        }
        let (parent, _) = intern_key.rsplit_once("::")?;
        let parent_key = reg.enum_base_registry_key(parent).or_else(|| {
            if reg.is_enum_base(parent) {
                Some(parent.to_string())
            } else {
                None
            }
        })?;
        if reg.raw_word_owner_contains(&parent_key) {
            Some(parent_key)
        } else {
            None
        }
    }

    /// Inner-word shell of a harvested `#[repr(transparent)]` scalar.
    /// `None` when `class_root` is not one of those wrappers.
    pub fn transparent_scalar_annotation(
        &self,
        class_root: &str,
    ) -> Option<super::model::SomeValue> {
        let registry = self.struct_fields.borrow();
        let kind = registry.as_ref()?.transparent_scalar_kind(class_root)?;
        crate::codewriter::annotation_state::valuetype_to_someshell(&kind)
    }

    /// Inner field-row layout of a harvested by-value
    /// `#[repr(transparent)]` ADT, or `None`.
    pub fn transparent_inner_field(&self, class_root: &str) -> Option<String> {
        self.struct_fields
            .borrow()
            .as_ref()?
            .transparent_inner_field(class_root)
    }

    /// Dest class-root of `__cast_instance_intrinsic` onto `root`.
    ///
    /// A by-value `#[repr(transparent)]` wrapper chain whose innermost
    /// payload is exactly one pointer onto a struct root this registry
    /// knows (`*mut X` / `*const X` / `&mut X` / `&X`) is the cast onto
    /// `X` (`rclass.py` `ll_cast_to_object`; `lltype.py` `cast_pointer` /
    /// `ann_cast_pointer` / `castable`). `GCREF` is kept as-is
    /// (`llmemory.py` `GCREF`). Nested by-value wrappers walk until that
    /// payload; a cycle of root spellings returns the named root. The
    /// wrapper itself has no ClassDef
    /// ([`Self::getuniqueclassdef_for_struct_root`]).
    ///
    /// Harvest peels `type T = U` (`type_node_peel_aliases`) before
    /// recording the inner (`note_transparent_inner`), so a
    /// `PyObjectRef` payload is already `*mut pyobject::PyObject`.
    ///
    /// A scalar inner (`TypeIdCell` → `AtomicU32`), a pointer onto a
    /// scalar (`*mut u8`), a pointer-to-pointer, or a pointee this
    /// registry does not know, keeps the named root: that dest has a
    /// ClassDef, and peeling it would retarget `GcType::type_id`'s CAST.
    pub fn peel_transparent_cast_root(&self, root: &str) -> String {
        let named = root.trim().to_string();
        let registry = self.struct_fields.borrow();
        let Some(reg) = registry.as_ref() else {
            return named;
        };
        let mut current = named.clone();
        let mut visited = HashSet::new();
        loop {
            if !visited.insert(current.clone()) {
                return named;
            }
            let Some(inner) = reg.transparent_inner_field(&current) else {
                return named;
            };
            if inner == current {
                return named;
            }
            if let Some(dest) = pointer_cast_dest(reg, &inner) {
                return dest;
            }
            if crate::front::typestr::peel_pointer_prefix(&inner).is_some() {
                return named;
            }
            current = inner;
        }
    }

    /// `getrepr` of a declared-Gc MiniMark container `Ptr` (`rptr.py` `PtrRepr`).
    pub fn gc_struct_ptr_lltype(
        &self,
        class_root: &str,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
        let registry = self.struct_fields.borrow();
        let registry = registry.as_ref()?;
        let layouts = self.struct_layouts.borrow().clone()?;
        let field0_parents = self.field0_parents.borrow();
        gc_struct_ptr_lltype_from_layout(registry, &layouts, &field0_parents, class_root)
    }

    /// `SomePtr` of [`Self::gc_struct_ptr_lltype`].
    pub fn gc_struct_ptr_annotation(&self, class_root: &str) -> Option<super::model::SomeValue> {
        let ptr = self.gc_struct_ptr_lltype(class_root)?;
        Some(crate::translator::rtyper::llannotation::lltype_to_annotation(ptr))
    }

    /// Field type spelling with its reference / raw-pointer prefix
    /// removed, naming the pointed-to struct.
    fn pointee_spelling(field_ty: &str) -> &str {
        field_ty
            .trim()
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim_start_matches("*const ")
            .trim_start_matches("*mut ")
            .trim()
    }

    /// SomeInstance of a registered named struct — the shell
    /// `robjmodel_instantiate` writes for a class that is not a
    /// `raw_word_owner`. Variant payloads (`__pos_N`) of such a class
    /// use this so the constructor does not union Instance with the
    /// SomePtr `project_struct_field_type` would mint.
    fn struct_instance_annotation(self: &Rc<Self>, field_ty: &str) -> Option<SomeValue> {
        let stripped = Self::pointee_spelling(field_ty);
        let named_root = majit_ir::descr::strip_generic_args(stripped);
        if crate::front::semantic::is_list_family_spelling(stripped)
            || crate::front::semantic::is_list_family_spelling(named_root.as_ref())
        {
            // rlist.py ListRepr / listdef.py ListDef: a list is not a
            // class instance (`bookkeeper.py` `getdesc`).
            return None;
        }
        let registered = {
            let guard = self.struct_fields.borrow();
            guard
                .as_ref()
                .map(|r| r.fields.contains_key(named_root.as_ref()))
                .unwrap_or(false)
        };
        if !registered {
            return None;
        }
        {
            let intern_key = self.intern_class_key(named_root.as_ref());
            if !self.projected_struct_rows.borrow().contains(&intern_key) {
                self.pending_struct_row_projection
                    .borrow_mut()
                    .push(intern_key);
            }
        }
        let host = self.intern_class_by_qualname(named_root.as_ref());
        match self.getuniqueclassdef(&host) {
            Ok(classdef) => Some(SomeValue::Instance(super::model::SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            ))),
            Err(_) => None,
        }
    }

    /// True when `field_ty` is a stored raw pointer, or a named struct
    /// whose stored fields include one. A zero-sized field occupies no
    /// word (`StructLayout.fields[..].size`, Charon layout size 0), so a
    /// marker ADT is not a stored pointer. Variant payloads of
    /// stored-pointer owners stay SomePtr so `getfield_raw` matches the
    /// named-field projection. Promote of a classed scalar is gated
    /// separately by `payload_ptr_promotes_to_instance`.
    pub(crate) fn struct_ty_has_raw_pointer_field(&self, field_ty: &str) -> bool {
        let stripped = field_ty
            .trim()
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim();
        if registry_ty_is_raw_ptr(stripped) {
            return true;
        }
        let named_root = majit_ir::descr::strip_generic_args(stripped);
        self.named_ty_has_stored_raw_pointer(named_root.as_ref())
    }

    /// A named ADT stores a raw pointer when a layout field of size > 0
    /// has a `RawPtr` registry type. Size-0 fields are omitted from
    /// `StructLayout.fields` (and Charon reports size 0), so they are
    /// not stored. Without a layout, only `RawPtr` registry rows count —
    /// a marker ADT is a different constructor, not `*mut`/`*const`.
    fn named_ty_has_stored_raw_pointer(&self, named: &str) -> bool {
        let guard = self.struct_fields.borrow();
        let Some(reg) = guard.as_ref() else {
            return false;
        };
        let Some(rows) = reg.field_rows(named) else {
            return false;
        };
        if let Some(layout) = self.layout_of_named(named) {
            return layout.fields.iter().any(|field| {
                field.size > 0
                    && rows
                        .iter()
                        .any(|row| row.name == field.name && registry_ty_is_raw_ptr(&row.ty))
            });
        }
        rows.iter().any(|row| registry_ty_is_raw_ptr(&row.ty))
    }

    fn layout_of_named(
        &self,
        name: &str,
    ) -> Option<std::rc::Rc<crate::codewriter::call::StructLayout>> {
        let layouts = self.struct_layouts.borrow();
        let layouts = layouts.as_ref()?;
        layout_for_owner(layouts, generic_owner_lookup(name)).map(|(_, layout)| layout)
    }

    /// Promote a positional payload SomePtr to SomeInstance only for a
    /// classed scalar that is not a harvested raw-word owner. A
    /// `raw_word_owner` is a machine word (`history.getkind` `'int'`),
    /// interned as SomePtr at every by-value site. A closure capture
    /// and a nullable pointer word keep the SomePtr the writer stores.
    /// Positional origin is the harvested `FieldDecl::name == None` flag
    /// on the registry row, not the `__pos_N` spelling.
    fn payload_ptr_promotes_to_instance(&self, ty: &str, s_value: &SomeValue) -> bool {
        matches!(s_value, SomeValue::Ptr(_))
            && !self.field_ty_is_nullable_ptr(ty)
            && !self.struct_ty_has_raw_pointer_field(ty)
            && !self.ty_is_raw_word_owner(ty)
            && !self.struct_fields.borrow().as_ref().is_some_and(|reg| {
                struct_root_is_gcarray_item(reg, ty)
                    || struct_root_template_is_gcarray_item(reg, ty)
            })
    }

    fn ty_is_raw_word_owner(&self, ty: &str) -> bool {
        let stripped = ty
            .trim()
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim();
        self.struct_fields
            .borrow()
            .as_ref()
            .is_some_and(|reg| reg.raw_word_owner_contains(stripped))
    }

    /// A niche-optimized pointer-sized enum is the nullable `lltype.Ptr`
    /// (`None` is the null niche), not a classed instance. Decided from
    /// the registered layout (size == pointer word and the host tag is
    /// `TagEncoding::Niche`) or, when that host fact is absent, from a
    /// fieldless enum base (`is_enum_base && !enum_base_has_payload`):
    /// intern would mint `Instance(enum)` over the already-collapsed Ptr.
    /// Every payload enum's base is also `__discriminant` only — the
    /// variants hold the payload (`rclass.py` variant subclass) — so
    /// `is_enum_base` alone is not this fact.
    ///
    /// The generic `Option` template often carries `TagEncoding::Direct`
    /// at size 16; that host is not `Option<&T>` / `Option<*mut T>` /
    /// `Option<Box<T>>` / `Option<NonNull<T>>` / `Option<fn(..)>` (one
    /// nullable pointer word, `model.py` `SomeObject.noneify`). Gate
    /// those on the payload spelling being that word, the same
    /// `is_direct_pointer_word_spelling` / `is_fn_type_spelling` test
    /// `project_struct_field_type` uses, so dest CAST of the niche
    /// does not promote the SomePtr to a tagged Instance.
    fn field_ty_is_nullable_ptr(&self, field_ty: &str) -> bool {
        let stripped = field_ty
            .trim()
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim();
        if let Some(inner) = strip_generic_leaf(stripped, "Option") {
            let inner = inner.trim();
            if is_direct_pointer_word_spelling(inner) || is_fn_type_spelling(inner) {
                return true;
            }
        }
        let named = majit_ir::descr::strip_generic_args(stripped);
        if let Some(layout) = self.layout_of_named(named.as_ref())
            && layout.size == crate::layout::target_word_size()
            && layout.host.as_ref().is_some_and(|host| {
                matches!(
                    host.tag.as_ref(),
                    Some(tag) if matches!(
                        tag.encoding,
                        majit_charon_reader::ullbc::TagEncoding::Niche { .. }
                    )
                )
            })
        {
            return true;
        }
        self.struct_fields.borrow().as_ref().is_some_and(|reg| {
            reg.is_enum_base(named.as_ref()) && !reg.enum_base_has_payload(named.as_ref())
        })
    }

    /// TODO: no upstream equivalent.  Wire the enum
    /// `discriminant → variant` tables consumed by
    /// [`Self::enum_variant_narrowing_knowntypedata`].  Idempotent: a
    /// second call overwrites the previous map.
    pub fn set_enum_variant_by_discriminant(&self, map: Rc<HashMap<String, HashMap<i64, String>>>) {
        let mut stripped: Vec<String> = map
            .keys()
            .map(|k| crate::front::mir::strip_crate_prefix(k))
            .collect();
        stripped.sort_unstable();
        stripped.dedup();
        *self.enum_variant_stripped_keys.borrow_mut() = stripped;
        *self.enum_variant_by_discriminant.borrow_mut() = Some(map);
    }

    /// True when `ty` is a harvested enum whose TypeDecl has zero
    /// variants (`enum Infallible {}`). Lookup is the exact registered
    /// key (qualified path, crate-stripped path, or the dual-published
    /// leaf): a same-leaf enum with variants, or a struct that merely
    /// shares the leaf, does not match.
    #[cfg(test)]
    fn enum_decl_has_zero_variants(&self, ty: &str) -> bool {
        let t = majit_ir::descr::strip_generic_args(ty.trim());
        let t = t.as_ref();
        let guard = self.enum_variant_by_discriminant.borrow();
        let Some(map) = guard.as_ref() else {
            return false;
        };
        map.get(t).is_some_and(HashMap::is_empty)
    }

    /// TODO: no upstream equivalent.  Wire the trait →
    /// unique-concrete-impl-owner map (see
    /// [`Self::trait_unique_impls`]).  Idempotent: a second call
    /// overwrites the previous map.
    pub fn set_trait_unique_impls(&self, map: HashMap<String, String>) {
        *self.trait_unique_impls.borrow_mut() = map;
    }

    /// Registry keys that name a class to pre-mint.
    ///
    /// `bookkeeper.py` `Bookkeeper.getdesc` keys a class by the class object
    /// and `getuniqueclassdef(cls)` is one `ClassDef` per class, so a
    /// bare-leaf registry alias of a qualified declaration is a lookup
    /// spelling, not a class to pre-mint. A Vec list-family key
    /// (`rlist.py` `ListRepr` / `listdef.py` `ListDef`) is also not a
    /// class. The session-prologue inheritance-id
    /// pass (`CallRegistry::ensure_session`) iterates these to eagerly
    /// pre-register the build-time-closed `W_*` struct hierarchy before
    /// running [`crate::translator::rtyper::normalizecalls::assign_inheritance_ids`].
    /// Returns owned `String`s (not an iterator) so the registry borrow
    /// is released before the caller re-borrows it through
    /// [`Self::getuniqueclassdef_for_struct_root`].  Empty when no
    /// registry is set (unit-test fixtures), degrading the pass to a
    /// no-op over whatever classdefs already exist.
    pub fn struct_root_names(&self) -> Vec<String> {
        let mut roots: Vec<String> = self
            .struct_fields
            .borrow()
            .as_ref()
            .map(|reg| {
                let index = QualifiedKeys::new(&reg.fields, &reg.class_identity);
                reg.fields
                    .keys()
                    .filter(|k| {
                        !is_bare_leaf_alias(k, &index)
                            && !crate::front::semantic::is_list_family_spelling(k)
                    })
                    .cloned()
                    .collect()
            })
            .unwrap_or_default();
        // `reg.fields` is a `HashMap`, so its `keys()` order varies
        // run-to-run.  This Vec drives `getuniqueclassdef_for_struct_root`
        // in `ensure_session`, whose first-touch order assigns the global
        // `NEXT_CLASSDEF_ID` counter (`get_unique_cdef_id`), and those ids
        // are the sort witness for the inheritance-id markers.  An unsorted
        // order therefore makes classdef numbering — and the downstream
        // annotate/rtype classification — nondeterministic.  Sort for a
        // stable mint order, matching `pre_register_enum_variant_classes`.
        roots.sort();
        roots
    }

    /// True when `leaf` is the trait-leaf of a registered dispatch family
    /// ([`Self::trait_family_bases`], keyed by the trait's full
    /// `name_path()`).  A method call lowered as `FunctionPath [<leaf>,
    /// method]` (`front::mir`'s `CallKind::Trait` arm spells the trait by
    /// leaf) routes through the receiver's getattr when this matches and
    /// the direct-path registry has no entry (the required-method,
    /// `>=2`-impl case).  Empty unless a consumer opts a trait in.
    pub fn is_registered_trait_family_leaf(&self, leaf: &str) -> bool {
        self.trait_family_bases
            .borrow()
            .keys()
            .any(|path| path.rsplit("::").next().unwrap_or(path) == leaf)
    }

    /// Resolve a bare trait `leaf` to the unique registered dispatch-family
    /// base spelling ([`Self::trait_family_bases`] key = the trait's
    /// full `name_path()`).  The inline-Field `IndirectCall.family_key` carries
    /// the trait by leaf (`dyn_indirect_target` strips the vtable path to its
    /// leaf, matching `register_trait_method`), but the receiver-narrowing
    /// cast (`__cast_instance_intrinsic`) and the family base mint both key on the
    /// qualified spelling — so the leaf must map back to it.  Returns `None`
    /// when the leaf matches no family or matches more than one qualified
    /// path (ambiguous — the caller then keeps the classdef-less receiver
    /// rather than casting to an arbitrary base).
    pub fn registered_trait_family_base_root(&self, leaf: &str) -> Option<String> {
        let bases = self.trait_family_bases.borrow();
        let mut matches = bases
            .keys()
            .filter(|path| path.rsplit("::").next().unwrap_or(path) == leaf);
        let first = matches.next()?.clone();
        match matches.next() {
            Some(_) => None,
            None => Some(first),
        }
    }

    /// No upstream equivalent — forced by pyre's numbering order, not a
    /// casual workaround.  Upstream runs `assign_inheritance_ids` ONCE
    /// inside `RPythonTyper.specialize`, AFTER `annotator.complete()`
    /// reaches its fixpoint, when every instantiated class — variant
    /// classes included — already exists; the single numbering pass sees
    /// the complete set and needs no pre-mint.  pyre cannot follow that
    /// order: it runs incremental per-subject `specialize_more_blocks`
    /// (no single post-annotation driver), and `ClassRepr.fill_vtable_root`
    /// bakes `minid`/`maxid` as eager `Signed` constants into the
    /// cross-graph-cached vtable, so the ids must be stable in the session
    /// prologue — before any per-subject annotation discovers a
    /// lazily-minted variant class.  This pre-mint is the prologue-time
    /// analogue of upstream's "all classes exist before numbering"
    /// invariant, restricted to the enum-variant subtrees that would
    /// otherwise be minted lazily mid-session: it pre-mints the variant
    /// subclasses of every registered enum so the session-prologue
    /// [`crate::translator::rtyper::normalizecalls::assign_inheritance_ids`]
    /// pass numbers each `enum-base + variant-children` subtree as one
    /// contiguous bracket.  Called from `CallRegistry::ensure_session`
    /// AFTER the struct-root loop (so the enum-base classdefs already
    /// exist, UNNUMBERED) and BEFORE the single `assign_inheritance_ids`.
    ///
    /// A variant ctor instantiation (`PyError::type_error` →
    /// `PyErrorKind::TypeError`) mints its variant class LAZILY during
    /// annotation, after the prologue numbering has already baked the
    /// enum base's `[minid,maxid]` bracket.  An on-demand
    /// `assign_inheritance_ids` re-run then cannot number the fresh
    /// child (its bracket would have to nest inside the parent's baked
    /// range — not append-safe), so `ClassesPBCRepr.redispatch_call`
    /// Skip-classifies the instantiation.  Pre-minting the whole subtree
    /// here leaves every member UNNUMBERED at the single numbering pass,
    /// so the contiguous bracket is assigned once and never shifts.
    ///
    /// Spelling MUST match the annotation path or the pre-mint is a
    /// phantom that never matches the lazily-minted class, so each variant
    /// is interned through the SAME [`Self::intern_enum_variant_host`]
    /// primitive the discriminant-narrowing resolver
    /// ([`Self::getuniqueclassdef_for_enum_variant`]) and the variant ctor
    /// arm (`flowspace_adapter`'s `SyntheticTransparentCtor`) route through:
    /// base = `intern_class_by_qualname(canonical_struct_name(root))`,
    /// variant = `intern_class_by_qualname_with_bases(
    /// "{canon_root}::{variant}", [base])`.  All three sites thus resolve
    /// one `HostObject` per variant under the `::`-qualified key.
    /// `enum_variant_by_discriminant` dual-publishes each enum under both
    /// its `::`-qualified path and its bare leaf; iterate the qualified
    /// keys only.  Gated on the same `is_enum_base` predicate the ctor arm
    /// uses (a flat class whose sole row is the synthetic `__discriminant`
    /// tag), so the pre-mint covers exactly the variant subclasses the
    /// adapter can mint — payload-bearing enums included, since their
    /// payloads live under `{enum}::{variant}` keys, not on the base.
    pub fn pre_register_enum_variant_classes(self: &Rc<Self>) {
        // Collect (qualified_root, [variant names]) for every enum base,
        // releasing both registry borrows before minting (the intern /
        // getuniqueclassdef calls re-borrow `struct_fields` and
        // `struct_root_classes`).  Sorted for a deterministic mint
        // order so the numbering bracket is reproducible.
        let mut pairs: Vec<(String, Vec<String>)> = {
            let variant_guard = self.enum_variant_by_discriminant.borrow();
            let fields_guard = self.struct_fields.borrow();
            let (Some(variants), Some(reg)) = (variant_guard.as_ref(), fields_guard.as_ref())
            else {
                return;
            };
            variants
                .iter()
                // A `::`-qualified template root (`module::Enum`) or a
                // per-instantiation root (`Result<Tuple>`, #100) — both
                // name a real enum base.  The bare leaf duplicate
                // (`Enum`) is the other key the registration publishes,
                // skipped here so the subtree numbers once.
                .filter(|(root, _)| root.contains("::") || root.contains('<'))
                .filter_map(|(root, by_discr)| {
                    let leaf = root.rsplit("::").next().unwrap_or(root);
                    // The bare leaf is the usual enum-base alias. Harden
                    // withdraws it when another declaration shares the leaf
                    // (`eval::Code` beside `module::struct::Code`); the
                    // qualified row is still the discriminant-only base, so
                    // a miss on the leaf must not skip the subtree.
                    let stripped = crate::front::mir::strip_crate_prefix(root);
                    let is_base = reg.is_enum_base(leaf)
                        || reg.is_enum_base(root)
                        || (stripped.as_str() != root && reg.is_enum_base(&stripped));
                    is_base.then(|| {
                        let mut names: Vec<String> = by_discr.values().cloned().collect();
                        names.sort();
                        names.dedup();
                        (root.clone(), names)
                    })
                })
                .collect()
        };
        pairs.sort();

        for (root, variant_names) in pairs {
            // Each variant is resolved through the canonical resolver, which
            // materializes the discriminant-only base first
            // ([`Self::getuniqueclassdef_for_struct_root`]) before interning
            // the variant subclass — so the pre-mint and the
            // discriminant-narrowing resolver share one base lineage and the
            // variant subtree still numbers as one contiguous bracket.
            for variant in &variant_names {
                // Resolve each variant through the canonical resolver rather
                // than a bare intern.  It mints the discriminant-only base,
                // interns the variant subclass under the same `::`-qualified
                // key the discriminant-narrowing resolver and the variant ctor
                // arm use (so all three resolve ONE variant classdef, no
                // `.`-vs-`::` sibling split the single numbering pass misses),
                // AND projects the variant's payload rows — draining any
                // struct the payload first reaches — before it returns.
                //
                // The payload projection is what a bare intern skipped: a
                // variant field typed `*mut PyObject` would otherwise stay an
                // untyped FORCE shell until subject-flow narrowing first
                // resolves it (`enum_variant_narrowing_knowntypedata` ->
                // `getuniqueclassdef_for_enum_variant`), where a first-intern
                // of the pointee struct mid-fixpoint generalises an
                // already-annotated cell.  Projecting here — at prologue time,
                // before `assign_inheritance_ids` and any subject flow, with
                // the pending drain inside the call — makes the variant's
                // payload classdefs order-independent, the same contract the
                // struct-root loop above relies on.
                let _ = self.getuniqueclassdef_for_enum_variant(&root, variant);
            }
        }
    }

    /// Push a classdef into [`Self::needs_generic_instantiate`] unless
    /// it is already present (upstream `dict[cdef] = True` idempotence).
    pub fn push_needs_generic_instantiate(&self, classdef: &Rc<RefCell<ClassDef>>) {
        self.needs_generic_instantiate
            .borrow_mut()
            .entry(ClassDefKey::from_classdef(classdef))
            .or_insert_with(|| classdef.clone());
    }

    /// Wire up the `self.annotator` backlink. Invoked from
    /// [`RPythonAnnotator::new`] via `Rc::new_cyclic` so the
    /// bookkeeper's weak reference points to the final `Rc<Self>`.
    pub fn set_annotator(&self, ann: Weak<crate::annotator::annrpython::RPythonAnnotator>) {
        *self.annotator.borrow_mut() = ann;
    }

    /// RPython `self.annotator` attribute access — upgrades the weak
    /// backlink to an `Rc<RPythonAnnotator>`. Panics if the backlink
    /// is absent or the annotator has been dropped; both are programmer
    /// errors mirroring upstream's assumption that `self.annotator`
    /// is always live.
    pub fn annotator(&self) -> Rc<crate::annotator::annrpython::RPythonAnnotator> {
        self.annotator
            .borrow()
            .upgrade()
            .expect("Bookkeeper.annotator backlink is absent or dropped")
    }

    /// Non-panicking variant of [`Self::annotator`].  Returns `None`
    /// when the backlink is absent (test fixtures that wire the
    /// bookkeeper without an `RPythonAnnotator`) or when the
    /// `Rc<RPythonAnnotator>` has been dropped.  Production callers
    /// that need the annotator should prefer [`Self::annotator`];
    /// this variant is for diagnostic side-channels that should
    /// degrade gracefully when the annotator is not yet attached
    /// (e.g. lift-error recording from a registry pre-pass that may
    /// also be exercised in standalone fixture setups).
    pub fn try_annotator(&self) -> Option<Rc<crate::annotator::annrpython::RPythonAnnotator>> {
        self.annotator.borrow().upgrade()
    }

    /// RPython `Bookkeeper.warning(self, msg)` (bookkeeper.py).
    ///
    /// ```python
    /// def warning(self, msg):
    ///     return self.annotator.warning(msg)
    /// ```
    pub fn warning(&self, msg: impl Into<String>) {
        let msg = msg.into();
        self.annotator().warning(&msg);
    }

    /// RPython `bookkeeper.position_key = ...` assignment. Returns the
    /// previous value so callers can restore it around a nested reflow
    /// (matches upstream bookkeeper.py:278 `@contextmanager
    /// position()`).
    #[cfg(test)]
    pub(crate) fn set_position_key(&self, pk: Option<PositionKey>) -> Option<PositionKey> {
        self.position_key.replace(pk)
    }

    /// Current `bookkeeper.position_key`. Returns `None` when no
    /// reflow frame is active (upstream's initial
    /// `self.position_key = None`).
    pub(crate) fn current_position_key(&self) -> Option<PositionKey> {
        self.position_key.borrow().clone()
    }

    /// `rerased.py` `_get_desc`. Inserts an `IdentityDesc` for `identity`
    /// on first use (`bk._erasing_pairs_descs`).
    fn get_erasing_pair_desc<R>(
        &self,
        identity: &str,
        f: impl FnOnce(&mut IdentityDesc) -> R,
    ) -> R {
        let mut descs = self.erasing_pairs_descs.borrow_mut();
        let desc = descs
            .entry(identity.to_string())
            .or_insert_with(IdentityDesc::new);
        f(desc)
    }

    /// `IdentityDesc.enter_tunnel`. Drops `erasing_pairs_descs` before
    /// `reflowfromposition` so a re-entry cannot `BorrowMutError`.
    pub(crate) fn erasing_pair_enter_tunnel(
        &self,
        identity: &str,
        s_obj: &SomeValue,
    ) -> Result<(), AnnotatorError> {
        let positions =
            self.get_erasing_pair_desc(identity, |desc| desc.collect_enter_tunnel_reflows(s_obj))?;
        IdentityDesc::reflow_positions(self, positions);
        Ok(())
    }

    /// `IdentityDesc.leave_tunnel`.
    pub(crate) fn erasing_pair_leave_tunnel(&self, identity: &str) -> SomeValue {
        self.get_erasing_pair_desc(identity, |desc| desc.leave_tunnel(self))
    }

    /// Different-family list unerase: the operand is erased storage of
    /// another pair and is not unioned in. If `s_input` is still
    /// Impossible, `enter_tunnel(projected)` seeds the dest SomeList,
    /// then `leave_tunnel` returns that shared ListDef.
    pub(crate) fn leave_erasing_pair_list_tunnel(
        &self,
        identity: &str,
        projected: &SomeValue,
    ) -> Result<SomeValue, AnnotatorError> {
        let seed = self.get_erasing_pair_desc(identity, |desc| {
            matches!(desc.s_input, SomeValue::Impossible)
        });
        if seed {
            self.erasing_pair_enter_tunnel(identity, projected)?;
        }
        Ok(self.erasing_pair_leave_tunnel(identity))
    }

    /// RPython `Bookkeeper.enter(self, position_key)` (bookkeeper.py).
    ///
    /// Installs the position and registers `self` as the thread-local
    /// bookkeeper so [`getbookkeeper`] returns it. Asserts that no
    /// `enter` is currently active — matches upstream's `not hasattr`
    /// check.
    pub(crate) fn enter(self: &Rc<Self>, position_key: Option<PositionKey>) {
        assert!(!self.position_entered.get(), "don't call enter() nestedly");
        self.position_entered.set(true);
        self.position_key.replace(position_key);
        // Upstream: `TLS.bookkeeper = self` (bookkeeper.py).
        super::model::TLS.with(|state| state.borrow_mut().bookkeeper = Some(Rc::clone(self)));
    }

    /// RPython `Bookkeeper.leave(self)` (bookkeeper.py).
    ///
    /// Clears both the position slot and the thread-local bookkeeper
    /// hook. Safe to call only after a matching [`Self::enter`].
    pub(crate) fn leave(&self) {
        self.position_entered.set(false);
        self.position_key.replace(None);
        // Upstream: `del TLS.bookkeeper` (bookkeeper.py).
        super::model::TLS.with(|state| state.borrow_mut().bookkeeper = None);
    }

    /// RPython `Bookkeeper.at_position(self, pos)` (bookkeeper.py).
    ///
    /// RAII port of the upstream `@contextmanager`. The `pos=None`
    /// fast-path (line 99-101) short-circuits the enter/leave pair when
    /// the bookkeeper is already inside a reflow frame — used by
    /// `compute_at_fixpoint` to let nested callers reuse the ambient
    /// position.
    pub(crate) fn at_position(self: &Rc<Self>, pos: Option<PositionKey>) -> PositionGuard {
        if self.position_entered.get() && pos.is_none() {
            // Upstream: `if hasattr(self, 'position_key') and pos is None: yield; return`
            PositionGuard {
                bk: Rc::clone(self),
                skip_leave: true,
            }
        } else {
            self.enter(pos);
            PositionGuard {
                bk: Rc::clone(self),
                skip_leave: false,
            }
        }
    }

    /// RPython `Bookkeeper.check_no_flags_on_instances(self)`
    /// (bookkeeper.py) — post-annotation sanity check invoked
    /// by `RPythonAnnotator.validate()`.
    ///
    /// Upstream body:
    ///
    /// ```python
    /// def check_no_flags_on_instances(self):
    ///     seen = set()
    ///     def check_no_flags(s_value_or_def):
    ///         if isinstance(s_value_or_def, SomeInstance):
    ///             assert not s_value_or_def.flags, ...
    ///             check_no_flags(s_value_or_def.classdef)
    ///         elif isinstance(s_value_or_def, SomeList):
    ///             check_no_flags(s_value_or_def.listdef.listitem)
    ///         elif isinstance(s_value_or_def, SomeDict):
    ///             check_no_flags(s_value_or_def.dictdef.dictkey)
    ///             check_no_flags(s_value_or_def.dictdef.dictvalue)
    ///         elif isinstance(s_value_or_def, SomeTuple):
    ///             for s_item in s_value_or_def.items:
    ///                 check_no_flags(s_item)
    ///         elif isinstance(s_value_or_def, ClassDef):
    ///             if s_value_or_def in seen: return
    ///             seen.add(s_value_or_def)
    ///             for attr in s_value_or_def.attrs.itervalues():
    ///                 check_no_flags(attr.s_value)
    ///         elif isinstance(s_value_or_def, ListItem):
    ///             if s_value_or_def in seen: return
    ///             seen.add(s_value_or_def)
    ///             check_no_flags(s_value_or_def.s_value)
    ///
    ///     for clsdef in self.classdefs:
    ///         check_no_flags(clsdef)
    /// ```
    pub fn check_no_flags_on_instances(&self) {
        let mut seen_classdefs: HashSet<ClassDefKey> = HashSet::new();
        let mut seen_listitems: HashSet<usize> = HashSet::new();
        for clsdef in self.classdefs.borrow().iter() {
            check_no_flags_classdef(clsdef, &mut seen_classdefs, &mut seen_listitems);
        }
    }

    /// RPython `Bookkeeper.compute_at_fixpoint(self)`
    /// (bookkeeper.py) — invoked at the tail of
    /// `RPythonAnnotator.simplify()`.
    ///
    /// ```python
    /// def compute_at_fixpoint(self):
    ///     # getbookkeeper() needs to work during this function, so provide
    ///     # one with a dummy position
    ///     with self.at_position(None):
    ///         for call_op in self.annotator.call_sites():
    ///             self.consider_call_site(call_op)
    ///         for pbc, args_s in self.emulated_pbc_calls.itervalues():
    ///             args = simple_args(args_s)
    ///             pbc.consider_call_site(args, s_ImpossibleValue, None)
    ///         self.emulated_pbc_calls = {}
    /// ```
    ///
    /// Structural 1:1 port. `SomePBC::consider_call_site` currently
    /// routes through `DescKind.consider_call_site` with a bridging
    /// gap (see that method's doc); the outer scaffolding — at_position
    /// guard, call_sites drain, emulated_pbc_calls drain + clear — is
    /// parity-faithful.
    ///
    /// Errors from `consider_call_site` propagate verbatim: upstream
    /// `bookkeeper.py` runs both inner loops without a
    /// `try`/`except`, so a raised exception terminates
    /// `compute_at_fixpoint` and unwinds out of
    /// `RPythonAnnotator.simplify`.  Pyre's port mirrors this with
    /// early `?`-propagation; callers that previously ignored the
    /// `Result` (the `let _ = ...` shape that Issue 3.1 flagged) are
    /// migrated to propagate or to panic on uncaught errors,
    /// matching upstream's Python-exception semantics.
    pub fn compute_at_fixpoint(self: &Rc<Self>) -> Result<(), AnnotatorError> {
        let _guard = self.at_position(None);
        let ann = self.annotator();
        for (call_op, op_key) in ann.call_sites_with_positions() {
            self.consider_call_site(&call_op, Some(op_key))?;
        }
        // Snapshot values so we can mutate emulated_pbc_calls inside the
        // loop (upstream does `for pbc, args_s in
        // self.emulated_pbc_calls.itervalues()` while not mutating).
        let emulated: Vec<(SomePBC, Vec<SomeValue>)> =
            self.emulated_pbc_calls.borrow().values().cloned().collect();
        for (pbc, args_s) in emulated {
            // upstream: `args = simple_args(args_s)`;
            //            `pbc.consider_call_site(args, s_ImpossibleValue, None)`.
            let args = simple_args(args_s);
            pbc.consider_call_site(&args, &SomeValue::Impossible, None)?;
        }
        // upstream: `self.emulated_pbc_calls = {}`.
        self.emulated_pbc_calls.borrow_mut().clear();
        Ok(())
    }

    /// RPython `Bookkeeper.consider_call_site(self, call_op)`
    /// (bookkeeper.py).
    ///
    /// ```python
    /// def consider_call_site(self, call_op):
    ///     from rpython.rtyper.llannotation import SomeLLADTMeth, lltype_to_annotation
    ///     annotation = self.annotator.annotation
    ///     s_callable = annotation(call_op.args[0])
    ///     args_s = [annotation(arg) for arg in call_op.args[1:]]
    ///     if isinstance(s_callable, SomeLLADTMeth):
    ///         adtmeth = s_callable
    ///         s_callable = self.immutablevalue(adtmeth.func)
    ///         args_s = [lltype_to_annotation(adtmeth.ll_ptrtype)] + args_s
    ///     if isinstance(s_callable, SomePBC):
    ///         s_result = annotation(call_op.result)
    ///         if s_result is None:
    ///             s_result = s_ImpossibleValue
    ///         args = call_op.build_args(args_s)
    ///         s_callable.consider_call_site(args, s_result, call_op)
    /// ```
    ///
    /// `call_op.build_args`
    /// is opname-sensitive (`simple_call` →
    /// `ArgumentsForTranslation(list(args_s))`, `call_args` →
    /// `fromshape`); the simple_call path uses [`simple_args`].
    pub(crate) fn consider_call_site(
        self: &Rc<Self>,
        call_op: &crate::flowspace::model::SpaceOperation,
        op_key: Option<PositionKey>,
    ) -> Result<(), AnnotatorError> {
        let ann = self.annotator();
        let Some(mut s_callable) = ann.annotation(&call_op.args[0]) else {
            return Ok(());
        };
        // upstream `args_s = [annotation(arg) for arg in call_op.args[1:]]`
        // (`bookkeeper.py:156`) preserves positional arity *and* the
        // `None` sentinel for not-yet-annotated args (Python list of
        // `SomeValue or None`).  Pyre's `arguments_w:
        // Vec<Option<SomeValue>>` carries None unchanged so downstream
        // `pbc_call → FunctionDesc.pycall → recursivecall` can route
        // through unbound positions exactly as upstream
        // `description.py` does (each unbound position skips
        // its `binding_join` until the fixpoint round populates it).
        let mut args_s: Vec<Option<SomeValue>> = call_op
            .args
            .iter()
            .skip(1)
            .map(|a| ann.annotation(a))
            .collect();
        if let SomeValue::LLADTMeth(adtmeth) = &s_callable {
            let func = adtmeth.func.clone();
            let ll_ptrtype = adtmeth.ll_ptrtype.clone();
            s_callable = self.immutablevalue(&func)?;
            // upstream `bookkeeper.py:158`: args_s = [lltype_to_
            // annotation(adtmeth.ll_ptrtype)] + args_s — the prepended
            // ll_ptrtype is always concrete.
            args_s.insert(
                0,
                Some(crate::translator::rtyper::llannotation::lltype_to_annotation(ll_ptrtype)),
            );
        }
        if let SomeValue::PBC(pbc) = &s_callable {
            let s_result = ann
                .annotation(&call_op.result)
                .unwrap_or(SomeValue::Impossible);
            // upstream: `args = call_op.build_args(args_s)` —
            // opname-sensitive: `simple_call` → `ArgumentsForTranslation
            // (list(args_s))`, `call_args` → `fromshape(args_s[0].const,
            // args_s[1:])`.
            let args = build_args_for_op(&call_op.opname, &args_s)?;
            pbc.consider_call_site(&args, &s_result, op_key)?;
        }
        Ok(())
    }

    /// RPython `Bookkeeper.getattr_locations(self, clsdesc, attrname)`
    /// (bookkeeper.py).
    ///
    /// ```python
    /// def getattr_locations(self, clsdesc, attrname):
    ///     attrdef = clsdesc.classdef.find_attribute(attrname)
    ///     return attrdef.read_locations
    /// ```
    ///
    /// Returns a snapshot of the attribute's read locations — callers
    /// iterate + reflow outside the borrow so [`ClassDef::find_attribute`]
    /// can reacquire the RefCell if it generalizes the attribute.
    pub(crate) fn getattr_locations(
        &self,
        classdesc: &Rc<RefCell<ClassDesc>>,
        attrname: &str,
    ) -> Result<IndexSet<PositionKey>, AnnotatorError> {
        // upstream: `attrdef = clsdesc.classdef.find_attribute(attrname)`
        let classdef = classdesc
            .borrow()
            .classdef
            .clone()
            .and_then(|w| w.upgrade())
            .ok_or_else(|| {
                AnnotatorError::new(
                    "Bookkeeper.getattr_locations: classdesc.classdef is not set \
                     (requires ClassDesc.getuniqueclassdef — classdesc.py:699-702)"
                        .to_string(),
                )
            })?;
        // `find_attribute` may `generalize_attr` as a side effect; run
        // it outside any borrow of `classdef`.
        let _ = ClassDef::find_attribute(&classdef, attrname)?;
        // Now re-lookup the attribute to read its read_locations.
        let attr = classdef.borrow();
        let attrdef = attr.attrs.get(attrname).ok_or_else(|| {
            AnnotatorError::new(format!(
                "Bookkeeper.getattr_locations: attribute {:?} missing on {:?}",
                attrname, attr.name
            ))
        })?;
        Ok(attrdef.read_locations.clone())
    }

    /// RPython `Bookkeeper.record_getattr(self, clsdesc, attrname)`
    /// (bookkeeper.py).
    ///
    /// ```python
    /// def record_getattr(self, clsdesc, attrname):
    ///     locations = self.getattr_locations(clsdesc, attrname)
    ///     locations.add(self.position_key)
    /// ```
    ///
    /// The Rust port cannot return the mutable set by reference without
    /// extending the RefCell borrow across the caller's chain, so it
    /// inserts directly into the attribute's `read_locations`.
    pub fn record_getattr(
        &self,
        classdesc: &Rc<RefCell<ClassDesc>>,
        attrname: &str,
    ) -> Result<(), AnnotatorError> {
        let classdef = classdesc
            .borrow()
            .classdef
            .clone()
            .and_then(|w| w.upgrade())
            .ok_or_else(|| {
                AnnotatorError::new(
                    "Bookkeeper.record_getattr: classdesc.classdef is not set".to_string(),
                )
            })?;
        // Ensure the attribute exists (upstream's
        // `clsdesc.classdef.find_attribute(attrname)` side effect).
        let _ = ClassDef::find_attribute(&classdef, attrname)?;
        // upstream: `locations.add(self.position_key)`
        if let Some(pk) = self.current_position_key() {
            let mut classdef_mut = classdef.borrow_mut();
            let trace_class_name =
                crate::determinism_trace_enabled().then(|| classdef_mut.name.clone());
            if let Some(attrdef) = classdef_mut.attrs.get_mut(attrname)
                && attrdef.read_locations.insert(pk)
                && let Some(class_name) = trace_class_name
            {
                eprintln!(
                    "[DTRACE-ATTR] record_getattr class={class_name} attr={attrname} nloc={}",
                    attrdef.read_locations.len()
                );
            }
        }
        Ok(())
    }

    /// RPython `Bookkeeper.update_attr(self, clsdef, attrdef)`
    /// (bookkeeper.py).
    ///
    /// ```python
    /// def update_attr(self, clsdef, attrdef):
    ///     locations = self.getattr_locations(clsdef.classdesc, attrdef.name)
    ///     for position in locations:
    ///         self.annotator.reflowfromposition(position)
    ///     attrdef.validate(homedef=clsdef)
    /// ```
    ///
    /// Rust signature takes the attribute name (rather than an
    /// `&mut Attribute`) because the attribute lives inside
    /// `clsdef.borrow_mut().attrs`; validate is executed after a
    /// `remove`/`insert` cycle so the attribute is the exclusive mutator
    /// while the `homedef` is borrowed read-only.
    pub fn update_attr(
        &self,
        clsdef: &Rc<RefCell<ClassDef>>,
        attr_name: &str,
    ) -> Result<(), AnnotatorError> {
        let classdesc = clsdef.borrow().classdesc.clone();
        // upstream: `locations = self.getattr_locations(clsdef.classdesc, attrdef.name)`
        let locations = self.getattr_locations(&classdesc, attr_name)?;
        if crate::determinism_trace_enabled() {
            eprintln!(
                "[DTRACE-ATTR] update_attr class={} attr={attr_name} nloc={}",
                clsdef.borrow().name,
                locations.len()
            );
        }
        // upstream: `for position in locations: self.annotator.reflowfromposition(position)`
        let Some(ann) = self.annotator.borrow().upgrade() else {
            // upstream always has `self.annotator`; if the backlink is
            // not wired yet (tests constructing a Bookkeeper without an
            // annotator) skip reflow silently — same effect as upstream
            // when the pending-block queue is empty.
            return Ok(());
        };
        for position in locations {
            REFLOW_FROM_ATTR.fetch_add(1, Ordering::Relaxed);
            ann.reflowfromposition(&position);
        }
        // upstream: `attrdef.validate(homedef=clsdef)`
        let taken = clsdef.borrow_mut().attrs.remove(attr_name);
        if let Some(mut attrdef) = taken {
            let result = attrdef.validate(clsdef);
            clsdef
                .borrow_mut()
                .attrs
                .insert(attr_name.to_string(), attrdef);
            result.map_err(|e| AnnotatorError::new(e.to_string()))?;
        }
        Ok(())
    }

    /// RPython `Bookkeeper.valueoftype(self, t)` (bookkeeper.py).
    ///
    /// Thin wrapper around [`crate::annotator::signature::annotationoftype`]
    /// used by `binaryop.is_` and the PBC-call site machinery to seed
    /// annotations for type-level constants.
    pub fn valueoftype(
        self: &Rc<Self>,
        spec: &crate::annotator::signature::AnnotationSpec,
    ) -> Result<SomeValue, crate::annotator::signature::SignatureError> {
        crate::annotator::signature::annotationoftype(spec, Some(self))
    }

    /// RPython `Bookkeeper.getlistdef(**flags_if_new)` (bookkeeper.py).
    ///
    /// Returns the (cached or freshly constructed) ListDef for the
    /// bookkeeper's current position. Upstream stores flags inside the
    /// `listitem.__dict__`; Rust carries the `range_step` flag
    /// explicitly (the only non-default flag any caller passes — see
    /// bookkeeper.py).
    ///
    /// The current position — including `None` — is used as the cache
    /// key directly, matching upstream's `self.listdefs[self.position_
    /// key]` indexing. Two calls with no active position share the
    /// same ListDef just like two calls inside the same reflow frame
    /// would.
    pub fn getlistdef(self: &Rc<Self>, range_step: Option<i64>) -> ListDef {
        let pk = self.current_position_key();
        let mut listdefs = self.listdefs.borrow_mut();
        if let Some(existing) = listdefs.get(&pk) {
            return existing.clone();
        }
        let new_ld = ListDef::new(Some(self.clone()), SomeValue::Impossible, false, false);
        if let Some(step) = range_step {
            let li = new_ld.inner.listitem.borrow().clone();
            li.borrow_mut().range_step = Some(step);
        }
        listdefs.insert(pk, new_ld.clone());
        new_ld
    }

    /// Bind a list-typed spelling (`Vec<T>`, `VecDeque<T>`, `[T; N]`) to
    /// the `ListDef` of the current `position_key`.
    ///
    /// Field rows mint a fresh `ListDef` into `ClassDef.attrs[name].s_value`
    /// (`Attribute.s_value`). `__cast_instance_intrinsic` / FUNC.ARGS
    /// re-project the same spelling at an operation, and that site is
    /// `Bookkeeper.getlistdef` — two analyses of one op share the ListDef
    /// so `setbinding` / `SomeObject.contains` can succeed under
    /// `TLS.no_side_effects_in_union`. Named structs that *model* as a
    /// list (`FixedObjectArray._items`) keep the attribute identity:
    /// this only rebinds spellings `is_list_container_spelling` accepts.
    pub fn project_list_spelling_at_position(self: &Rc<Self>, spelling: &str) -> SomeValue {
        let projected = self.project_struct_field_type(spelling);
        if !majit_ir::descr::is_list_container_spelling(spelling) {
            return projected;
        }
        let SomeValue::List(list) = projected else {
            return projected;
        };
        let listdef = self.getlistdef(None);
        let _ = listdef.generalize(&list.listdef.s_value());
        SomeValue::List(SomeList::new(listdef))
    }

    /// Project `root` once per `(position_key, root)`.
    ///
    /// `__cast_instance_intrinsic` re-runs on reflow. A fresh `ListDef::new`
    /// fails `setbinding` (`annrpython.py`): list equality is listitem
    /// identity. The cached value is the one `getlistdef` would have built
    /// at this position (`bookkeeper.py`). Two `Vec`s inside one tuple stay
    /// distinct because only the outer root is cached.
    pub fn stable_projected_root(self: &Rc<Self>, root: &str) -> SomeValue {
        let key = (self.current_position_key(), root.to_string());
        if let Some(existing) = self.projected_roots.borrow().get(&key) {
            return existing.clone();
        }
        // Only the insert/get cast root is the ordered dict. A field
        // whose type is `RDict<K, V, S>` stays the struct the other
        // casts produce (`SomeInstance`); painting every field would
        // store that instance into a dict-typed `Option` payload.
        let projected = if majit_ir::descr::is_shaped_tuple_name(root) {
            self.project_shaped_tuple(root)
        } else if let Some(dict) = self.project_ordered_dict_root(root) {
            dict
        } else {
            self.project_struct_field_type(root)
        };
        if projected_contains_list(&projected) {
            self.projected_roots
                .borrow_mut()
                .insert(key, projected.clone());
        }
        projected
    }

    /// `RDict<K, V>` / `RDict<K, V, S>` at an insert/get cast
    /// (`rordereddict.py` `OrderedDictRepr`). The hasher is not a
    /// lattice type. `is_r_dict` stays false: a custom eq/hash dict
    /// is `r_dict`, and that key function is not wired.
    fn project_ordered_dict_root(self: &Rc<Self>, root: &str) -> Option<SomeValue> {
        if !is_ordered_dict_root(root) {
            return None;
        }
        let inner = strip_generic_one(root.trim(), "RDict<")?;
        let parts = split_generic_args(inner);
        if parts.len() < 2 {
            return None;
        }
        let s_key = self.project_struct_field_type(parts[0]);
        let s_val = self.project_struct_field_type(parts[1]);
        let dictdef =
            super::dictdef::DictDef::new(Some(self.clone()), s_key, s_val, false, false, false);
        Some(SomeValue::Dict(super::model::SomeDict::new(dictdef)))
    }

    /// RPython `Bookkeeper.newlist(*s_values, **flags)` (bookkeeper.py).
    pub fn newlist(
        self: &Rc<Self>,
        s_values: &[SomeValue],
        range_step: Option<i64>,
    ) -> Result<SomeList, AnnotatorError> {
        let listdef = self.getlistdef(range_step);
        for s_value in s_values {
            listdef
                .generalize(s_value)
                .map_err(|e| AnnotatorError::new(e.msg))?;
        }
        if let Some(step) = range_step {
            listdef
                .generalize_range_step(Some(step))
                .map_err(|e| AnnotatorError::new(e.msg))?;
        }
        Ok(SomeList::new(listdef))
    }

    /// RPython `Bookkeeper.getdictdef(is_r_dict=False,
    /// force_non_null=False, simple_hash_eq=False)` (bookkeeper.py).
    ///
    /// `None` position caches just like `Some(pk)`, matching upstream's
    /// `self.dictdefs[self.position_key]` indexing. See [`Self::
    /// getlistdef`] for the rationale.
    pub fn getdictdef(
        self: &Rc<Self>,
        is_r_dict: bool,
        force_non_null: bool,
        simple_hash_eq: bool,
    ) -> DictDef {
        let pk = self.current_position_key();
        let mut dictdefs = self.dictdefs.borrow_mut();
        if let Some(existing) = dictdefs.get(&pk) {
            return existing.clone();
        }
        let new_dd = DictDef::new(
            Some(self.clone()),
            SomeValue::Impossible,
            SomeValue::Impossible,
            is_r_dict,
            force_non_null,
            simple_hash_eq,
        );
        dictdefs.insert(pk, new_dd.clone());
        new_dd
    }

    /// RPython `Bookkeeper.newdict()` (bookkeeper.py).
    pub fn newdict(self: &Rc<Self>) -> SomeDict {
        SomeDict::new(self.getdictdef(false, false, false))
    }

    /// RPython `Bookkeeper.getdesc(pyobj)` (bookkeeper.py).
    ///
    /// Returns the cached [`DescEntry`] for `pyobj`, or constructs a
    /// fresh one per upstream's `isinstance` dispatch. Cached under
    /// `ConstValue::HostObject` in [`Self::descs`] (`obj_key =
    /// Constant(pyobj)`). The Rust port branches on [`HostObject`] kind:
    ///   * `UserFunction` → [`Self::newfuncdesc`]
    ///   * `Class` → `ClassDesc` (c1 shell — c2c replaces this with the
    ///     full `ClassDesc::__init__` body; the shell still satisfies
    ///     identity-caching so basedesc lookups land in a shared Rc)
    ///   * `BoundMethod` → `MethodDesc` / `MethodOfFrozenDesc`
    ///   * `Instance` / `BuiltinCallable` / `Module` / `Opaque` →
    ///     [`Self::getfrozen`] (upstream's `_freeze_` fallback)
    pub(crate) fn getdesc(
        self: &Rc<Self>,
        pyobj: &HostObject,
    ) -> Result<DescEntry, AnnotatorError> {
        if let Some(existing) = self.descs.borrow().get(pyobj) {
            return Ok(existing.clone());
        }
        let entry = if pyobj.is_user_function() {
            // upstream `newfuncdesc` already returns a MemoDesc or
            // FunctionDesc per the specializer.
            self.newfuncdesc(pyobj)?
        } else if pyobj.is_class() {
            // upstream bookkeeper.py:367-373 — pyobj is `object` check
            // raises, and `__builtin__` module check routes to
            // `getfrozen`. The Rust port currently treats every non-
            // builtin HostObject-class as a ClassDesc; builtin types
            // aren't modelled as HostObject::Class yet (they show up as
            // BuiltinCallable / primitive ConstValue), so the branch
            // isn't reachable. `object` identity isn't materialised
            // either.
            let name = pyobj.qualname().to_string();
            // rlist.py ListRepr / listdef.py ListDef: a list is not a
            // class object (`bookkeeper.py` `getdesc`).
            if crate::front::semantic::is_list_family_spelling(&name) {
                return Err(AnnotatorError::new(format!(
                    "Bookkeeper.getdesc({name:?}): list is not a class"
                )));
            }
            let desc_rc = ClassDesc::new(self, pyobj.clone(), Some(name), None, None)?;
            DescEntry::Class(desc_rc)
        } else if pyobj.is_bound_method() {
            let self_obj = pyobj.bound_method_self().ok_or_else(|| {
                AnnotatorError::new("Bookkeeper.getdesc(bound method): missing __self__")
            })?;
            let func = pyobj.bound_method_func().ok_or_else(|| {
                AnnotatorError::new("Bookkeeper.getdesc(bound method): missing __func__")
            })?;
            // Keep the whole `FuncDescEntry` (not `as_function()`, which
            // unwraps a memo to its base) so a bound memo method's
            // `MethodDesc.funcdesc` retains the exact MemoDesc identity.
            let funcdesc = self
                .getdesc(func)?
                .as_func_entry()
                .cloned()
                .ok_or_else(|| {
                    AnnotatorError::new(
                        "Bookkeeper.getdesc(bound method): __func__ is not a function",
                    )
                })?;

            if self_obj.is_instance() {
                call_cleanup_method(self_obj)?;
            }
            if self_obj.is_instance() && call_freeze_method(self_obj)? {
                let frozendesc = self.getdesc(self_obj)?.as_frozen().ok_or_else(|| {
                    AnnotatorError::new(
                        "Bookkeeper.getdesc(bound method): frozen self did not produce FrozenDesc",
                    )
                })?;
                DescEntry::MethodOfFrozen(Rc::new(RefCell::new(
                    super::description::MethodOfFrozenDesc::new(self.clone(), funcdesc, frozendesc),
                )))
            } else {
                let (origin_class, name) = origin_of_meth(pyobj)?;
                let self_class = if self_obj.is_class() {
                    self_obj.clone()
                } else {
                    self_obj.instance_class().cloned().ok_or_else(|| {
                        AnnotatorError::new(
                            "Bookkeeper.getdesc(bound method): regular method self has no class",
                        )
                    })?
                };
                let classdef = self.getuniqueclassdef(&self_class)?;
                if self_obj.is_instance() {
                    super::classdesc::ClassDef::see_instance(&classdef, self_obj)?;
                }
                let _ = super::classdesc::ClassDef::find_attribute(&classdef, &name)?;
                DescEntry::Method(self.getmethoddesc(
                    &funcdesc,
                    ClassDefKey::from_classdef(&self.getuniqueclassdef(origin_class)?),
                    Some(ClassDefKey::from_classdef(&classdef)),
                    &name,
                    std::collections::BTreeMap::new(),
                ))
            }
        } else if pyobj.is_builtin_callable()
            || pyobj.is_instance()
            || pyobj.is_module()
            || pyobj.is_opaque()
        {
            DescEntry::Frozen(self.getfrozen(pyobj)?)
        } else {
            return Err(AnnotatorError::new(format!(
                "Bookkeeper.getdesc({:?}): unexpected prebuilt constant",
                pyobj.qualname()
            )));
        };
        self.descs.borrow_mut().insert(pyobj.clone(), entry.clone());
        Ok(entry)
    }

    /// `Bookkeeper.getdesc` for a [`ConstValue`] key (`bookkeeper.py`
    /// `obj_key = Constant(pyobj)`). HostObject constants reuse
    /// [`Self::getdesc`]; a `Repr` constant (`Repr._freeze_`) is the
    /// frozen-PBC fallback, cached under `ConstValue::Repr`.
    /// `ConstValue::Function` is cached under that same `descs` map
    /// keyed by the Function constant (`GraphFunc.id` via
    /// `_hashable_identity`). A Charon `__fn_const` must reuse
    /// `CallRegistry.entry.host_object` instead of this arm — two
    /// HostObjects for one GraphStore funcobj are two `FunctionDesc`s.
    pub(crate) fn getdesc_for_const(
        self: &Rc<Self>,
        x: &ConstValue,
    ) -> Result<DescEntry, AnnotatorError> {
        match x {
            ConstValue::HostObject(obj) => self.getdesc(obj),
            ConstValue::Function(func) => {
                // bookkeeper.py `getdesc`: `obj_key = Constant(pyobj)` then
                // `self.descs[obj_key]`. One Python function object is one
                // desc. `ConstValue::Function` equality/hash is `GraphFunc.id`
                // (`_hashable_identity`), the stable function-object identity
                // (same path / same graph). Populate `descs` under that
                // ConstValue so two requests share one FunctionDesc. A fresh
                // `HostObject::new_user_function` per call would not:
                // HostObject equality is allocation identity.
                if let Some(existing) = self.descs.borrow().get_const(x) {
                    return Ok(existing.clone());
                }
                let host = HostObject::new_user_function((**func).clone());
                let entry = self.getdesc(&host)?;
                self.descs
                    .borrow_mut()
                    .insert_const(x.clone(), entry.clone());
                Ok(entry)
            }
            ConstValue::Repr(_) => {
                if let Some(existing) = self.descs.borrow().get_const(x) {
                    return Ok(existing.clone());
                }
                let entry = DescEntry::Frozen(Rc::new(RefCell::new(FrozenDesc::prebuilt(
                    self.clone(),
                    x.clone(),
                ))));
                self.descs
                    .borrow_mut()
                    .insert_const(x.clone(), entry.clone());
                Ok(entry)
            }
            other => Err(AnnotatorError::new(format!(
                "Bookkeeper.getdesc({other:?}): unexpected prebuilt constant"
            ))),
        }
    }

    /// RPython `Bookkeeper.newfuncdesc(pyfunc)` (bookkeeper.py).
    ///
    /// Rust port: pull signature / defaults from the HostObject's
    /// [`crate::flowspace::model::GraphFunc`], and request a
    /// specializer from `AnnotatorPolicy.get_specializer(tag)`. When the
    /// specializer is `memo`, return a [`DescEntry::Memo`] wrapping the
    /// `FunctionDesc` (upstream `if specializer is memo: return MemoDesc(
    /// ...)`, bookkeeper.py); otherwise a [`DescEntry::Function`].
    pub(crate) fn newfuncdesc(
        self: &Rc<Self>,
        pyfunc: &HostObject,
    ) -> Result<DescEntry, AnnotatorError> {
        let gf = pyfunc.user_function().ok_or_else(|| {
            AnnotatorError::new(format!(
                "newfuncdesc({:?}) called on non-user-function HostObject",
                pyfunc.qualname()
            ))
        })?;
        // upstream bookkeeper.py `signature = cpython_code_signature(pyfunc.__code__)`.
        let signature = match gf.code.as_ref() {
            Some(code) => cpython_code_signature(code),
            // No HostCode attached — upstream hits the
            // `_generator_next_method_of_` branch (bookkeeper.py)
            // or fails. The Rust port defaults to the single-arg
            // `Signature(['entry'])` matching upstream's generator
            // fallback so tests that wire GraphFunc without a HostCode
            // still traverse.
            None => Signature::new(vec!["entry".to_string()], None, None),
        };
        self.newfuncdesc_with_signature(pyfunc, signature)
    }

    /// The native-source adapter supplies the signature read from its own
    /// code object (the LLBC declaration), instead of fabricating HostCode
    /// bytecode. All callable attributes, policy selection and MemoDesc
    /// construction still follow Bookkeeper.newfuncdesc's single path.
    pub(crate) fn newfuncdesc_with_signature(
        self: &Rc<Self>,
        pyfunc: &HostObject,
        signature: Signature,
    ) -> Result<DescEntry, AnnotatorError> {
        let gf = pyfunc.user_function().ok_or_else(|| {
            AnnotatorError::new("native function descriptor requires a user function")
        })?;
        let name = gf.name.clone();
        let defaults = if gf.defaults.is_empty() {
            None
        } else {
            Some(gf.defaults.clone())
        };
        // Prefer the live annotator policy (respects `using_policy`
        // swap) when the backlink is present; fall back to the
        // bookkeeper-owned static `policy` slot in unit-test
        // configurations that construct `Bookkeeper::new()` without
        // attaching an annotator.
        let specializer = match self.annotator.borrow().upgrade() {
            Some(ann) => ann
                .policy
                .borrow()
                .get_specializer(gf.annspecialcase.as_deref())
                .map_err(|e| AnnotatorError::new(e.to_string()))?,
            None => self
                .policy
                .get_specializer(gf.annspecialcase.as_deref())
                .map_err(|e| AnnotatorError::new(e.to_string()))?,
        };
        let fd = Rc::new(RefCell::new(FunctionDesc::new(
            self.clone(),
            Some(pyfunc.clone()),
            name,
            signature,
            defaults,
            Some(specializer),
        )));
        // upstream: `if specializer is memo: return MemoDesc(...) else:
        // return FunctionDesc(...)`.
        if fd.borrow().is_memo() {
            Ok(DescEntry::memo(Rc::new(RefCell::new(
                super::description::MemoDesc::new(fd),
            ))))
        } else {
            Ok(DescEntry::function(fd))
        }
    }

    /// RPython `Bookkeeper.getfrozen(pyobj)` (bookkeeper.py).
    pub fn getfrozen(
        self: &Rc<Self>,
        pyobj: &HostObject,
    ) -> Result<Rc<RefCell<FrozenDesc>>, AnnotatorError> {
        let fd = FrozenDesc::new(self.clone(), pyobj.clone())?;
        Ok(Rc::new(RefCell::new(fd)))
    }

    /// RPython `Bookkeeper.getmethoddesc(funcdesc, originclassdef,
    /// selfclassdef, name, flags={})` (bookkeeper.py).
    ///
    /// Caches MethodDescs by the `(funcdesc-id, origindef-id,
    /// selfdef-id, name, flags)` tuple — upstream's Python tuple hash
    /// keyed on identity for the descriptor / classdef entries.
    pub(crate) fn getmethoddesc(
        self: &Rc<Self>,
        funcdesc: &super::description::FuncDescEntry,
        originclassdef: ClassDefKey,
        selfclassdef: Option<ClassDefKey>,
        name: &str,
        flags: std::collections::BTreeMap<String, bool>,
    ) -> Rc<RefCell<MethodDesc>> {
        let flags_vec: Vec<(String, bool)> = flags.iter().map(|(k, v)| (k.clone(), *v)).collect();
        let key = MethodDescKey {
            // `FuncDescEntry::desc_key()` is the memo wrapper's identity
            // for a memo (the base FunctionDesc's for a plain function),
            // so a memo method keys to the same identity the PBC set
            // carries.
            funcdesc_id: funcdesc.desc_key(),
            originclassdef,
            selfclassdef,
            name: name.to_string(),
            flags: flags_vec,
        };
        if let Some(existing) = self.methoddescs.borrow().get(&key) {
            return existing.clone();
        }
        let md = MethodDesc::new(
            self.clone(),
            funcdesc.clone(),
            originclassdef,
            selfclassdef,
            name,
            flags,
        );
        let rc = Rc::new(RefCell::new(md));
        self.methoddescs.borrow_mut().insert(key, rc.clone());
        rc
    }

    /// Codewriter-time method-desc discovery.
    ///
    /// Walks `receiver_classdef`'s MRO for the first `SomePBC` attr
    /// under `name`, then applies `classdesc.py:344-365` filtering
    /// rules inline to collect all qualifying MethodDescs.
    ///
    /// Classdef-attrs read-only: uses `get_owner` / `attrs.get`
    /// instead of `find_attribute` (which calls `locate_attribute`
    /// → `generalize_attr_internal` mutating classdef attrs — a
    /// phase violation at codewriter time). Does prime the
    /// `Bookkeeper.methoddescs` cache via `getmethoddesc` calls.
    pub fn getmethoddesc_for_attribute(
        self: &Rc<Self>,
        receiver_classdef: &Rc<RefCell<super::classdesc::ClassDef>>,
        name: &str,
    ) -> Vec<Rc<RefCell<super::description::MethodDesc>>> {
        use super::description::DescEntry;
        use super::model::SomeValue;
        let receiver_key = super::description::ClassDefKey::from_classdef(receiver_classdef);
        let mro = super::classdesc::ClassDef::getmro(receiver_classdef);
        for cdef in mro {
            let s_value = cdef.borrow().attrs.get(name).map(|a| a.s_value.clone());
            let Some(SomeValue::PBC(pbc)) = s_value else {
                continue;
            };
            // classdesc.py:344-365 filtering rules applied inline.
            // Does not call ClassDef::lookup_filter (which calls
            // bind_self); instead calls getmethoddesc directly to
            // prime the methoddescs cache.
            let mut d: Vec<Rc<RefCell<super::description::MethodDesc>>> = Vec::new();
            let mut uplookup: Option<Rc<RefCell<super::classdesc::ClassDef>>> = None;
            let mut up_md: Option<Rc<RefCell<super::description::MethodDesc>>> = None;
            for entry in pbc.descriptions.values() {
                let DescEntry::Method(md) = entry else {
                    continue;
                };
                let (funcdesc, originclassdef, name_owned, flags, existing_self) = {
                    let md_borrow = md.borrow();
                    (
                        md_borrow.funcdesc.clone(),
                        md_borrow.originclassdef,
                        md_borrow.name.clone(),
                        md_borrow.flags.clone(),
                        md_borrow.selfclassdef,
                    )
                };
                if existing_self.is_some() {
                    // Already-bound: kept verbatim (classdesc.py:347).
                    d.push(self.getmethoddesc(
                        &funcdesc,
                        originclassdef,
                        existing_self,
                        &name_owned,
                        flags,
                    ));
                    continue;
                }
                let Some(methclassdef) = self.lookup_classdef(originclassdef) else {
                    continue;
                };
                let methclassdef_is_receiver = Rc::ptr_eq(&methclassdef, receiver_classdef);
                let meth_issub_receiver = methclassdef.borrow().issubclass(receiver_classdef);
                let receiver_issub_meth = receiver_classdef.borrow().issubclass(&methclassdef);
                if !methclassdef_is_receiver && meth_issub_receiver {
                    // Subclass-origin: bind to methclassdef
                    // (classdesc.py:349-364).
                    let methclassdef_key =
                        super::description::ClassDefKey::from_classdef(&methclassdef);
                    d.push(self.getmethoddesc(
                        &funcdesc,
                        originclassdef,
                        Some(methclassdef_key),
                        &name_owned,
                        flags,
                    ));
                } else if receiver_issub_meth {
                    // Upward: track best (classdesc.py:351-356).
                    let promote = match &uplookup {
                        None => true,
                        Some(cur) => methclassdef.borrow().issubclass(cur),
                    };
                    if promote {
                        uplookup = Some(methclassdef.clone());
                        up_md = Some(md.clone());
                    }
                }
            }
            // Upward best-match bound to receiver
            // (classdesc.py:366-367).
            if let Some(up_md_rc) = up_md {
                let (funcdesc, originclassdef, name_owned, flags) = {
                    let b = up_md_rc.borrow();
                    (
                        b.funcdesc.clone(),
                        b.originclassdef,
                        b.name.clone(),
                        b.flags.clone(),
                    )
                };
                d.push(self.getmethoddesc(
                    &funcdesc,
                    originclassdef,
                    Some(receiver_key),
                    &name_owned,
                    flags,
                ));
            }
            // classdesc.py:369-374 — once the owner's PBC is found,
            // return the filtered result even if empty. Does not
            // continue to parent attrs.
            return d;
        }
        Vec::new()
    }

    /// RPython `Bookkeeper.get_classpbc_attr_families(attrname)`
    /// (bookkeeper.py).
    ///
    /// ```python
    /// def get_classpbc_attr_families(self, attrname):
    ///     map = self.classpbc_attr_families
    ///     try:
    ///         access_sets = map[attrname]
    ///     except KeyError:
    ///         access_sets = map[attrname] = UnionFind(description.ClassAttrFamily)
    ///     return access_sets
    /// ```
    ///
    /// Rust exposes the lookup via a closure so the returned mutable
    /// handle doesn't escape the `RefCell::borrow_mut()` borrow. The
    /// attrname's UnionFind is materialised on first access with the
    /// `ClassAttrFamily`-factory, matching upstream's lazy creation.
    pub(crate) fn with_classpbc_attr_families<T>(
        &self,
        attrname: &str,
        f: impl FnOnce(&mut UnionFind<DescKey, Rc<RefCell<ClassAttrFamily>>>) -> T,
    ) -> T {
        let mut map = self.classpbc_attr_families.borrow_mut();
        let entry = map.entry(attrname.to_string()).or_insert_with(|| {
            UnionFind::new(|desc: &DescKey| Rc::new(RefCell::new(ClassAttrFamily::new(*desc))))
        });
        f(entry)
    }

    /// RPython `bookkeeper.classdefs.append(classdef)` — invoked from
    /// `ClassDesc._init_classdef` (classdesc.py). Callers hand over
    /// the fresh `Rc<RefCell<ClassDef>>` so the bookkeeper retains the
    /// identity alongside every other reachable classdef.
    pub fn register_classdef(self: &Rc<Self>, classdef: Rc<RefCell<ClassDef>>) {
        self.classdefs.borrow_mut().push(classdef);
    }

    pub(crate) fn lookup_classdef(&self, key: ClassDefKey) -> Option<Rc<RefCell<ClassDef>>> {
        self.classdefs
            .borrow()
            .iter()
            .find(|classdef| ClassDefKey::from_raw(Rc::as_ptr(classdef) as usize) == key)
            .cloned()
    }

    /// Snapshot of every registered classdef — test helper + upstream
    /// `bookkeeper.classdefs` read access.
    pub fn classdef_snapshot(&self) -> Vec<Rc<RefCell<ClassDef>>> {
        self.classdefs.borrow().clone()
    }

    /// Redirect a bare-leaf `root` whose field alias was withdrawn by
    /// `harden_duplicate_leaf_metadata` (a cross-namespace leaf collision —
    /// e.g. a struct leaf colliding with an enum variant of the same name) to
    /// the unique surviving *qualified* struct key that carries that leaf.
    /// A withdrawn bare leaf has no `fields` entry, so `project_struct_rows`
    /// finds nothing and the classdef stays attrs-empty (every field getattr
    /// on the cast result then blocks). The qualified key survives hardening
    /// (only the bare alias is removed), so resolving through it projects the
    /// struct's rows. Returns `None` — leaving the current bare-leaf behaviour
    /// — unless there is exactly one surviving non-enum-variant qualified
    /// identity with this leaf. Crate-prefix dual-publish
    /// (`pyframe::PyFrame` and `pyre_interpreter::pyframe::PyFrame`) is one
    /// identity (`intern_class_by_qualname`); a genuinely ambiguous leaf
    /// (two module paths that are not prefixes of each other) stays
    /// unresolved, and an unwithdrawn leaf is untouched.
    fn redirect_withdrawn_struct_leaf(self: &Rc<Self>, root: &str) -> Option<String> {
        // Only a bare leaf can be a withdrawal victim; a qualified or
        // per-instantiation spelling already survives hardening.
        if root.contains("::") || root.contains('<') {
            return None;
        }
        let guard = self.struct_fields.borrow();
        let reg = guard.as_ref()?;
        if reg.fields.contains_key(root) {
            return None;
        }
        let mut hits: Vec<String> = Vec::new();
        for k in reg.with_keys_by_last_segment(root, |keys| keys.to_vec()) {
            let Some((head, _leaf)) = k.rsplit_once("::") else {
                continue;
            };
            // An `{Enum}::{Variant}` key's tail is a variant name, not a
            // struct leaf — the enum base carries the `__discriminant` row.
            if reg.is_enum_base(head) {
                continue;
            }
            hits.push(k.to_string());
        }
        if hits.is_empty() {
            return None;
        }
        hits.sort_by_key(|k| k.len());
        let shortest = &hits[0];
        if hits.iter().all(|k| crate_prefix_struct_alias(k, shortest)) {
            return Some(shortest.clone());
        }
        None
    }

    /// Registry key for a struct-root spelling, if one is published.
    ///
    /// `derive_subject_inputcells` and `getuniqueclassdef_for_struct_root`
    /// must agree: a bare driver red-type (`PYPYJIT_RED_TYPES` `PyFrame`)
    /// is not a `fields` key when `harden_duplicate_leaf_metadata` withdrew
    /// the leaf alias. `canonical_struct_name` recovers the origin module
    /// path; `redirect_withdrawn_struct_leaf` recovers a unique qualified
    /// survivor. Either key is what `intern_class_by_qualname` already
    /// projects.
    pub(crate) fn registered_struct_root_key(self: &Rc<Self>, root: &str) -> Option<String> {
        {
            let guard = self.struct_fields.borrow();
            let reg = guard.as_ref()?;
            if reg.fields.contains_key(root) {
                return Some(root.to_string());
            }
            let canon = majit_ir::descr::canonical_struct_name(root);
            if canon != root && reg.fields.contains_key(&canon) {
                return Some(canon);
            }
            let normalized = normalize_class_qualname(root);
            if normalized != root && reg.fields.contains_key(&normalized) {
                return Some(normalized);
            }
            let normalized_canon = normalize_class_qualname(&canon);
            if normalized_canon != root && reg.fields.contains_key(&normalized_canon) {
                return Some(normalized_canon);
            }
        }
        self.redirect_withdrawn_struct_leaf(root)
    }

    /// `SomeInstance(classdef)` for a struct root already interned, present
    /// in the field registry, or harvested `_alloc_flavor_ = raw`. Unknown
    /// names stay unresolved so the classdef-less `Ref` fallback remains
    /// (`valuetype_to_someshell`); `bookkeeper.py getuniqueclassdef` keys
    /// identity on a live class object, not a fabricated bare name.
    pub fn classdef_for_known_struct_root(
        self: &Rc<Self>,
        root: &str,
    ) -> Option<Rc<RefCell<ClassDef>>> {
        let registry = self.struct_fields.borrow().clone();
        if struct_root_refuses_classdef_intern(root, registry.as_deref()) {
            return None;
        }
        if !self.struct_root_is_known(root) {
            return None;
        }
        self.getuniqueclassdef_for_struct_root(root).ok()
    }

    fn struct_root_is_known(&self, root: &str) -> bool {
        let canonical = majit_ir::descr::canonical_struct_name(root);
        {
            let classes = self.struct_root_classes.borrow();
            if classes.contains_key(root) || classes.contains_key(&canonical) {
                return true;
            }
        }
        {
            let fields = self.struct_fields.borrow();
            if let Some(reg) = fields.as_ref()
                && (reg.struct_root_rows_known(root) || reg.struct_root_rows_known(&canonical))
            {
                return true;
            }
        }
        crate::front::llbc_hints::alloc_flavor_raw_contains(
            &self.raw_alloc_flavor_structs.borrow(),
            root,
        )
    }

    /// Mark an enum base's `__discriminant` as a mutable instance attribute.
    ///
    /// The tag lives in the Rust value, so `InstanceRepr._setup_repr`
    /// (`rclass.py`) must place it on the instance STRUCT rather than the
    /// vtable. `Attribute.modified` (`classdesc.py`) must precede that
    /// setup; pyre pre-mints enum classdefs before any tag write is
    /// annotated — the same attrs-before-repr ordering
    /// [`Self::getuniqueclassdef_for_enum_variant`] already applies to
    /// variant payload rows. A niche `Option<&T>` / nullable-pointer Option
    /// stores no tag field (`rtype_getattr` `ptr_nonzero`); skip those.
    fn mark_enum_base_discriminant_instance_attr(
        classdef: &Rc<RefCell<ClassDef>>,
        root: &str,
    ) -> Result<(), AnnotatorError> {
        let name = classdef.borrow().name.clone();
        let is_nullable_pointer_option = |spelling: &str| {
            strip_generic_leaf(spelling, "Option").is_some_and(|inner| {
                let inner = inner.trim();
                is_direct_pointer_word_spelling(inner) || is_fn_type_spelling(inner)
            })
        };
        if is_nullable_pointer_option(root) || is_nullable_pointer_option(&name) {
            return Ok(());
        }
        let mut classdef_mut = classdef.borrow_mut();
        if let Some(attr) = classdef_mut.attrs.get_mut("__discriminant") {
            attr.modified(Some(classdef))?;
        }
        Ok(())
    }

    /// Resolve a struct type-root name to its canonical, bookkeeper-
    /// REGISTERED `ClassDef`, with instance attributes projected from
    /// the threaded `StructFieldRegistry`.
    ///
    /// pyre's `W_IntObject` /
    /// `PyFrame` / `W_DictObject` Rust structs are ports of RPython
    /// classes (`W_Root` subclasses), so their annotation is
    /// `SomeInstance(classdef)` — `InstanceRepr._setup_repr`
    /// (`rclass.py`) later lowers `classdef.attrs` into
    /// `Ptr(GcStruct(OBJECT, inst_<field>...))`.  RPython derives a
    /// `ClassDef` ONLY by class-object identity
    /// (`getuniqueclassdef(cls)` -> `getdesc(cls)` -> id() key,
    /// `bookkeeper.py`, `uid.py`); there is no
    /// name->classdef path.  Pyre mirrors this by resolving the
    /// type-root string to a host class OBJECT exactly once
    /// ([`Self::intern_class_by_qualname`]), then routing through the
    /// existing [`Self::getuniqueclassdef`] so the `ClassDef` lands in
    /// `descs`/`classdefs` keyed by identity.
    ///
    /// The struct fields are instance attributes: RPython discovers them
    /// by annotating `setattr`/`__init__`, but pyre has no such pass for
    /// host structs, so the registry projection (via
    /// [`Self::project_struct_field_type`]) stands in.  The whole reachable
    /// struct-field graph is registered and projected — an explicit
    /// work-list bounds recursion at the reachable-struct count — so a
    /// field typed as another struct resolves to a fully populated inner
    /// `SomeInstance(classdef)`, not an attrs-empty inner stub.
    ///
    /// Order-independent w.r.t. [`Self::set_struct_fields`]: a root walked
    /// before the field registry arrived is walked again after it
    /// (`set_struct_fields` clears `struct_roots_projected`), so its (and
    /// its transitive structs') attrs are back-filled on that later call
    /// — RPython grows class attrs as annotation proceeds.  Identity is
    /// stable across calls (the host class is interned once), so the
    /// back-fill mutates the already-published `ClassDef` rather than
    /// minting a fresh one.
    pub fn getuniqueclassdef_for_struct_root(
        self: &Rc<Self>,
        root: &str,
    ) -> Result<Rc<RefCell<ClassDef>>, AnnotatorError> {
        let registry = self.struct_fields.borrow().clone();
        // By-value `#[repr(transparent)]` is the unique non-ZST field
        // (`transparent_nonzst_field`). A pointer inner has no ClassDef
        // (`llmemory.py` `GCREF`; `lltype.py` `Ptr`). Recurse only when
        // the inner is itself a struct root.
        if let Some(reg) = registry.as_ref()
            && let Some(inner) = reg.transparent_inner_field(root)
            && inner != root
        {
            if crate::front::typestr::peel_pointer_prefix(&inner).is_some()
                || is_gcref_type_spelling(&inner)
            {
                return Err(AnnotatorError::new(format!(
                    "repr(transparent) pointer wrapper has no ClassDef: {root}"
                )));
            }
            return self.getuniqueclassdef_for_struct_root(&inner);
        }
        // `lltype.GcOpaqueType('GCREF')` has no ClassDef (`llmemory.py`
        // `GCREF`). A minted `SomeInstance(GCREFOpaque)` unions with
        // `SomePtr(GCREF)` and raises (`llannotation.py`
        // `pairtype(SomePtr, SomeObject).union`).
        if is_gcref_type_spelling(root) {
            return Err(AnnotatorError::new(format!(
                "lltype.GcOpaqueType has no ClassDef: {root}"
            )));
        }
        if struct_root_refuses_classdef_new(root, registry.as_deref()) {
            return Err(AnnotatorError::new(format!(
                "struct root {root} is not a ClassDef intern"
            )));
        }
        // rlist.py ListRepr / listdef.py ListDef: a list is not a
        // class (`bookkeeper.py` `getdesc` / `getuniqueclassdef`).
        if crate::front::semantic::is_list_family_spelling(root) {
            return Err(AnnotatorError::new(format!(
                "listdef.py ListDef has no ClassDef: {root}"
            )));
        }

        let determinism_trace = crate::determinism_trace_enabled();
        if determinism_trace {
            eprintln!("[DTRACE-CLASS] struct_root root={root}");
        }
        // Pass 1 — traverse the registry's struct-field graph from `root`,
        // registering an identity-keyed `ClassDef` in `descs` for every
        // reachable struct (via `intern_class_by_qualname` ->
        // `getuniqueclassdef`).  `project_struct_field_type`'s bare-name arm
        // resolves inner struct references through the same identity path,
        // so it sees the registered classdef.  Registration is idempotent
        // (the identity cache is the memo), so a root reached before the
        // field registry arrived still has its transitive structs
        // discovered — and its attrs re-projected in pass 2 — on a later
        // call.  Cycles are broken by testing membership against `graph`
        // itself (the
        // insertion-order result list): the reachable-struct count is small
        // (bounded by the registry, not the 200+ struct-chain depth that
        // would overflow a recursive walk), so a linear scan over `graph`
        // needs no parallel hash index and lets every node move into
        // `graph` without a clone.
        // A root that already completed both passes under this registry
        // starts with an empty worklist: every class it reaches is
        // interned and its rows are in `projected_struct_rows`.
        let already_projected = self.struct_roots_projected.borrow().contains(root);
        let mut worklist: Vec<String> = if already_projected {
            Vec::new()
        } else {
            vec![root.to_string()]
        };
        let mut graph: Vec<String> = Vec::new();
        while let Some(n) = worklist.pop() {
            if graph.contains(&n) {
                continue;
            }
            if struct_root_refuses_classdef_new(&n, registry.as_deref()) {
                continue;
            }
            if crate::front::semantic::is_list_family_spelling(&n) {
                continue;
            }
            // Register the node's identity ClassDef in `descs` (RPython's
            // HostObject-identity cache, bookkeeper.py:361) via
            // `intern_class_by_qualname` -> `getuniqueclassdef`.  Idempotent:
            // interning resolves the type-root name to one stable
            // `HostObject`, so `getuniqueclassdef` returns the same
            // `ClassDef` on every call — the identity cache is the memo, no
            // name-keyed side table needed.
            let host = self.intern_class_by_qualname(&n);
            // Materialise the classdef lineage base-most first:
            // `getdesc` and `ClassDef::new` each recurse into their
            // base (classdesc.py / :672) and both memoise, so
            // pre-seeding every base keeps the native recursion depth
            // at one frame even when the embedded-header chain is
            // registry-deep (same worklist discipline as `graph`).
            let mut lineage: Vec<HostObject> = vec![host];
            while let Some(base) = lineage
                .last()
                .and_then(|h| h.class_bases().and_then(|b| b.first().cloned()))
            {
                lineage.push(base);
            }
            for h in lineage.iter().rev() {
                self.getuniqueclassdef(h)?;
            }
            let referenced: Vec<String> = {
                let guard = self.struct_fields.borrow();
                if let Some(reg) = guard.as_ref() {
                    if let Some(fields) = reg.intern_field_rows(&n) {
                        let mut out: Vec<String> = Vec::new();
                        for row in fields {
                            if row.name == "__class__" {
                                continue;
                            }
                            collect_referenced_struct_names(&row.ty, reg, &mut out);
                        }
                        out
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                }
            };
            for r in referenced {
                if !graph.contains(&r) {
                    worklist.push(r);
                }
            }
            // `n` is no longer borrowed (registry lookup done); move it into
            // the ordered result list without a clone.
            graph.push(n);
        }
        if determinism_trace {
            eprintln!(
                "[DTRACE-CLASS] struct_graph root={root} n={} structs={}",
                graph.len(),
                graph.join(",")
            );
        }
        // Pass 2 — project each reachable node's fields into its
        // `classdef.attrs`.  All nodes are published from pass 1, so a
        // field referencing another struct resolves to the registered
        // inner classdef.  Idempotent: the `Impossible` guard fills an attr
        // exactly once, so re-running after the field registry arrives
        // back-fills a root that was cached attrs-empty without disturbing
        // attrs already set (RPython grows class attrs as annotation
        // proceeds).
        for n in &graph {
            self.project_struct_rows(n)?;
        }
        // Drain structs first interned by `project_struct_field_type`'s
        // bare-name arm during the loop above.  Pass-1's
        // `collect_referenced_struct_names` string parser and the
        // projector resolve type strings independently; a name only
        // the projector reaches would otherwise keep its untyped
        // FORCE shells until a LATER root intern projects it — a
        // non-monotonic mid-session attr flip for any block that
        // already read the shell (`setbinding: new value does not
        // contain old`).  Projecting here closes the window: rows
        // land before this struct_root call returns, i.e. before any
        // subject flow can read the class's attrs.
        loop {
            let next = self.pending_struct_row_projection.borrow_mut().pop();
            let Some(n) = next else { break };
            self.project_struct_rows(&n)?;
        }
        if !already_projected {
            self.struct_roots_projected
                .borrow_mut()
                .insert(root.to_string());
        }
        let host = self.intern_class_by_qualname(root);
        let classdef = self.getuniqueclassdef(&host)?;
        if self
            .struct_fields
            .borrow()
            .as_ref()
            .is_some_and(|reg| reg.is_enum_base(root))
        {
            Self::mark_enum_base_discriminant_instance_attr(&classdef, root)?;
        }
        Ok(classdef)
    }

    /// Class object for a generic core enum receiver whose annotation reads
    /// the declaration's discriminant (`Bookkeeper.getuniqueclassdef` and
    /// `ClassRepr.getclsfield`).
    ///
    /// Option/Result values normally have no instance `ClassDef`: a pointer
    /// niche is `SomeInstance(can_be_None=True)`, and a tagged value is its
    /// low-level struct.  A generic method receiver is different: Charon has
    /// already resolved its `class_root` to the enum declaration, and the
    /// class operation needs that declaration's discriminant-only vtable.
    /// Select it by the harvested TypeDecl identity, never by its path.
    pub fn getuniqueclassdef_for_core_enum_decl_receiver(
        self: &Rc<Self>,
        root: &str,
    ) -> Option<Rc<RefCell<ClassDef>>> {
        let identity = {
            let registry = self.struct_fields.borrow();
            let reg = registry.as_ref()?;
            let identity = struct_root_declaration_identity(reg, root)?;
            if !reg.option_struct_ids.contains(&identity.id)
                && !reg.result_struct_ids.contains(&identity.id)
            {
                return None;
            }
            if !reg.is_enum_base(&identity.spelling) {
                return None;
            }
            identity.clone()
        };
        let host = self.intern_class_by_qualname(&identity.spelling);
        let classdef = self.getuniqueclassdef(&host).ok()?;
        self.project_struct_rows(&identity.spelling).ok()?;
        Self::mark_enum_base_discriminant_instance_attr(&classdef, &identity.spelling).ok()?;
        Some(classdef)
    }

    /// TODO: no upstream equivalent.  The closest thing upstream,
    /// `Bookkeeper.getdesc` / `getuniqueclassdef` (`bookkeeper.py`,
    /// `:353-363`), keys identity on the Python object; pyre has no such
    /// object and keys on a qualname.
    /// Resolve the subclass `ClassDef` for one variant of a Rust enum —
    /// a subclass of the enum's discriminant-only base. Composes the canonical
    /// interning primitives rather than minting a parallel enum-class
    /// registry: the base is the struct-root `ClassDef`
    /// ([`Self::getuniqueclassdef_for_struct_root`]); the variant is
    /// interned with that base as its sole `__bases__`
    /// ([`Self::intern_class_by_qualname_with_bases`]), so the resulting
    /// `ClassDef.basedef` chains through the base. That makes
    /// `commonbase(base, variant) == base`, which is exactly what
    /// `pairtype(SomeInstance, SomeInstance).improve` (binaryop.py)
    /// needs to narrow a `SomeInstance(base)` to `SomeInstance(variant)`.
    /// Identity is the struct-root cache keyed by [`Self::intern_class_key`];
    /// the base `enum_root` and the interned `{root}::{variant}` path
    /// ([`Self::intern_enum_variant_host`]) each resolve to one stable
    /// `HostObject`, so repeated calls return the same `Rc` — and the
    /// variant `Rc` is the very one the prologue pre-mint numbered.
    pub fn getuniqueclassdef_for_enum_variant(
        self: &Rc<Self>,
        enum_root: &str,
        variant_name: &str,
    ) -> Result<Rc<RefCell<ClassDef>>, AnnotatorError> {
        // Base first — registers the discriminant-only root and publishes
        // its identity-keyed HostObject in the struct-root cache.
        // A generic core enum receiver uses the declaration class object
        // (`Bookkeeper.getuniqueclassdef`); its variant still subclasses
        // that object for `ClassRepr.getclsfield` knowntypedata narrowing.
        let base = self
            .getuniqueclassdef_for_struct_root(enum_root)
            .ok()
            .or_else(|| self.getuniqueclassdef_for_core_enum_decl_receiver(enum_root))
            .ok_or_else(|| {
                AnnotatorError::new(format!("struct root {enum_root} is not a ClassDef intern"))
            })?;
        Self::mark_enum_base_discriminant_instance_attr(&base, enum_root)?;
        // Variant subclass — interned WITH the base so ClassDesc::new
        // wires basedef. The SAME interning primitive the variant
        // CONSTRUCTOR path uses ([`Self::intern_enum_variant_host`]), so
        // both sides resolve one class object. Must precede any plain
        // intern of this path (intern_*_with_bases returns the
        // first-minted class verbatim).
        let variant_host = self.intern_enum_variant_host(enum_root, variant_name);
        // Project the variant's OWN payload rows onto the subclass —
        // the RPython sum-type layout where each subclass carries its
        // own fields (`rclass.py:499-518`), the base only the discriminant.
        // A getattr on a narrowed `SomeInstance(variant)` then resolves
        // the payload on the variant via the MRO (variant → base), with
        // the variant's own field type.  The rows are registered under
        // the interned variant key, the same spelling `intern_enum_variant_host`
        // stored (`bookkeeper.py` `getuniqueclassdef` is one class object).
        let variant_path = variant_host.qualname().to_string();
        self.project_struct_rows(&variant_path)?;
        // A variant payload can be the first place a dependency struct is
        // reached (`ConstantData::Complex.value: Complex<f64>`).  The payload
        // projector queues that struct to avoid recursively borrowing the
        // registry, just like an ordinary struct row does.  Drain it before
        // publishing the variant classdef; otherwise the variant's `value`
        // attr may be classed while `value.re` / `value.im` still see the
        // FORCE shell.  This is the variant counterpart of the pending drain
        // in `getuniqueclassdef_for_struct_root`.
        loop {
            let next = self.pending_struct_row_projection.borrow_mut().pop();
            let Some(n) = next else { break };
            self.project_struct_rows(&n)?;
        }
        let classdef = self.getuniqueclassdef(&variant_host)?;
        // Every payload row on a Rust enum variant is assigned by that
        // variant's constructor. In RPython terms these are mutable instance
        // attributes, not readonly class attributes: `Attribute.modified`
        // runs during annotation before `InstanceRepr._setup_repr` builds its
        // field table. Pyre pre-mints variants at session start so inheritance
        // ids stay stable; mark the projected payload rows at that same point
        // to preserve RPython's attrs-before-repr ordering even when another
        // subject caches the repr before this constructor is annotated.
        {
            let mut classdef_mut = classdef.borrow_mut();
            for attr in classdef_mut.attrs.values_mut() {
                attr.modified(Some(&classdef))?;
            }
        }
        Ok(classdef)
    }

    /// Register a trait family for receiver-driven method dispatch: a base
    /// `ClassDef` `base_root` with each `(impl_root, members)` interned as a
    /// subclass, carrying method MEMBERS so `getattr(instance, method)`
    /// resolves to a `MethodDesc` PBC family — the RPython instance-method
    /// [`MethodsPBCRepr`](crate::translator::rtyper::rpbc::MethodsPBCRepr)
    /// dispatch path.
    ///
    /// Mirrors [`Self::getuniqueclassdef_for_enum_variant`] (a base plus
    /// subclasses interned WITH that base as their sole `__bases__`, so
    /// `ClassDef.basedef`/`subdefs`/`getmro` chain), but seeds method members
    /// through [`HostObject::new_class_with_members`].  Plain pyre struct
    /// classdefs are minted member-less by
    /// [`Self::intern_class_by_qualname`] (`HostObject::new_class`) and carry
    /// only fields (`project_struct_rows`); a `dyn Trait` receiver therefore
    /// annotates to a classdef-less shell and every `getattr` on it fails.
    /// The members seeded here are what `ClassDesc::find_source_for` reads via
    /// `pyobj.class_get(name)` → `add_source_attribute`, so the trait methods
    /// become classdict attributes and `s_getattr` yields the PBC family.
    ///
    /// `base_members` (trait default-body methods) attach to the base;
    /// each impl's `members` (its required-method overrides) attach to that
    /// subclass — mirroring the trait's default-vs-required split, so the MRO
    /// getattr binds each method to its correct owner.
    ///
    /// An impl already interned with a non-empty `__bases__` keeps that class
    /// object (`bookkeeper.py` `getuniqueclassdef(cls)`: one class per class
    /// object, one `__bases__`).
    ///
    /// OPT-IN: only a trait registered through this entry point gets a
    /// member-carrying host in `struct_root_classes`.  Every other
    /// (unregistered) multi-impl trait keeps its current classdef-less /
    /// fail-loud disposition, so this cannot perturb the annotation of pyre
    /// production dispatch that was never registered.
    ///
    /// Returns the base `ClassDef`.
    pub fn register_trait_family(
        self: &Rc<Self>,
        base_root: &str,
        // The ordered containers preserve the host class-dict insertion order.
        base_members: IndexMap<String, ConstValue>,
        impls: Vec<(String, IndexMap<String, ConstValue>)>,
    ) -> Result<Rc<RefCell<ClassDef>>, AnnotatorError> {
        // Base first — its identity-keyed HostObject must be published in
        // `struct_root_classes` before the subclasses intern, so each
        // subclass's `__bases__` resolves to this exact base host (the same
        // discipline `getuniqueclassdef_for_enum_variant` relies on).
        let base_key = majit_ir::descr::canonical_struct_name(base_root);
        let base_host = crate::flowspace::model::HostObject::new_class_with_members(
            base_key.clone(),
            Vec::new(),
            base_members,
        );
        self.insert_struct_root_class(base_key, base_host.clone());
        // Index the base by the raw `base_root` spelling too, so the
        // receiver seed (`derive_subject_inputcells`) can match a
        // `dyn Trait` receiver's `class_root` (the trait's `name_path()`)
        // directly without re-canonicalising.
        self.trait_family_bases
            .borrow_mut()
            .insert(base_root.to_string(), base_host.clone());
        let base_cd = self.getuniqueclassdef(&base_host)?;
        // Subclasses — interned WITH the base host so `ClassDesc::new` wires
        // `basedef` and `_init_classdef` pushes each into `base.subdefs`.
        for (impl_root, members) in impls {
            let impl_key = majit_ir::descr::canonical_struct_name(&impl_root);
            // `getuniqueclassdef(cls)` keys one ClassDesc per class object;
            // a class already interned with a base keeps that `__bases__`.
            if self
                .struct_root_classes
                .borrow()
                .get(&impl_key)
                .is_some_and(|host| host.class_bases().is_some_and(|bases| !bases.is_empty()))
            {
                continue;
            }
            let impl_host = crate::flowspace::model::HostObject::new_class_with_members(
                impl_key.clone(),
                vec![base_host.clone()],
                members,
            );
            self.insert_struct_root_class(impl_key, impl_host.clone());
            self.getuniqueclassdef(&impl_host)?;
        }
        Ok(base_cd)
    }

    /// Intern (first-mint-wins) and return the canonical variant-subclass
    /// `HostObject` for `{enum_root}::{variant_name}`, wiring the enum's
    /// discriminant-only base as its sole `__bases__` (`rclass.py:517-518`:
    /// `self.rbase = getinstancerepr(rtyper, self.classdef.basedef, ...)`).
    ///
    /// Both the discriminant-narrowing path
    /// ([`Self::getuniqueclassdef_for_enum_variant`]) and the variant
    /// CONSTRUCTOR path (`flowspace_adapter`'s `SyntheticTransparentCtor`
    /// arm) intern through here, so a constructed `Some(x)` and a matched
    /// `Some(x)` resolve to ONE class object — the single-class-per-variant
    /// identity RPython gets from one Python class object
    /// (`bookkeeper.py` keys `getuniqueclassdef` by the class object,
    /// not a name string).  Splitting them into sibling classdefs would
    /// union to the base (losing the payload narrowing) and disagree on
    /// the payload attr/field owner.
    ///
    /// The cache key is `{intern_class_key(enum_root)}::{variant_name}`.
    /// A leaf `enum_root` (`"Color"`, the ctor side, which carries the
    /// enum leaf as its owner tail) and a qualified `enum_root`
    /// (`"module::Color"`, the narrowing side) normalise to the same key
    /// because [`Self::intern_class_key`] resolves both against this
    /// bookkeeper's `StructFieldRegistry` / `struct_root_classes`
    /// (`bookkeeper.py` `getdesc` keys `descs` on `Constant(pyobj)`).
    /// A name is never identity; `STRUCT_ID_BY_NAME` is an `lltype.Struct`
    /// analog, not a class-identity source.
    ///
    /// `enum_root` must carry the LLBC instantiation suffix when the ADT
    /// is generic (`Option<i64>`, not `Option`). [`Self::intern_class_key`]
    /// returns the declaration identity spelling; two instantiations of
    /// the bare template stay distinct (`bookkeeper.py`
    /// `getuniqueclassdef(cls)` — one class per class).
    pub fn intern_enum_variant_host(
        self: &Rc<Self>,
        enum_root: &str,
        variant_name: &str,
    ) -> HostObject {
        // `Try::branch` Break of `Result<Never, E>` is the error
        // (`result_exc.rs` `peel_infallible_result`). Interning that
        // `Err` as `result::Result::Err` left `Exception ∪ result::Result`
        // at `mergeinputargs`. A `Result<(), E>` match keeps the ADT so
        // `Ok` ∪ `Err` is `result::Result` (`bookkeeper.py`
        // `getuniqueclassdef(cls)`).
        if variant_name == "Err"
            && self.carrier_result_err_is_exception(enum_root)
            && let Some(host) = self.exception_carrier_class()
        {
            return host;
        }
        let canon_root = self.intern_class_key(enum_root);
        // Field reads intern the crate-stripped template
        // (`pyopcode::StepResult`). `intern_class_key` reduces a
        // still-prefixed spelling against this bookkeeper's registry
        // (`bookkeeper.py` `getuniqueclassdef(cls)` — one class per class).
        let template = self.intern_class_key(&majit_ir::descr::strip_generic_args(&canon_root));
        let template_host = self.intern_class_by_qualname(&template);
        let enum_host = if canon_root == template {
            template_host
        } else {
            self.intern_class_by_qualname_with_bases(&canon_root, vec![template_host])
        };
        let variant_path = format!("{canon_root}::{variant_name}");
        let variant_host = self.intern_class_by_qualname_with_bases(&variant_path, vec![enum_host]);
        // `InstanceRepr.new_instance` (rclass.py) initializes instance
        // attributes from class-level defaults via
        // `ClassDesc.read_attribute` (classdesc.py). A payload variant is
        // interned with an empty class dict, so the tag is skipped unless
        // it is a class-level default here — the same
        // `class Some(Option): __discriminant = 1` entry
        // `unit_variant_fold` stamps on unit variants. Stamp at first
        // mint, before any `getuniqueclassdef` of the variant.
        if variant_host.class_get("__discriminant").is_none() {
            let tag = {
                let guard = self.enum_variant_by_discriminant.borrow();
                guard.as_ref().and_then(|map| {
                    let leaf = template.rsplit("::").next().unwrap_or(template.as_str());
                    map.get(template.as_str())
                        .or_else(|| map.get(leaf))
                        .and_then(|by_discr| {
                            by_discr.iter().find_map(|(tag, name)| {
                                (name.as_str() == variant_name).then_some(*tag)
                            })
                        })
                })
            };
            if let Some(tag) = tag {
                variant_host.class_set("__discriminant", ConstValue::Int(tag));
            }
        }
        variant_host
    }

    /// Build the discriminant→variant narrowing `knowntypedata` for a
    /// Rust enum's `__discriminant` read.  Each entry is keyed by the
    /// integer tag value and narrows the `receiver` variable to the
    /// variant subclass ([`Self::getuniqueclassdef_for_enum_variant`]),
    /// so a `match disc { k => ... }` switch refines `SomeInstance(base)`
    /// to `SomeInstance(variant_k)` in arm `k` through `follow_link`'s
    /// `improve` (binaryop.py).  `enum_root` is the receiver class
    /// name; the variant table is dual-keyed by qualified path and bare
    /// leaf, so either spelling resolves.  A receiver already narrowed to
    /// a variant subclass (`importing::GcdCache::Miss`) has no `<…>` for
    /// [`majit_ir::descr::strip_instantiation_suffix`] to cut, and its
    /// final segment is the variant, not the enum leaf — walk each `::`
    /// parent (and that parent's bare leaf) so the read resolves the same
    /// table as the base.  Returns `Ok(None)` when the class is not a
    /// registered enum root (the read then stays a plain `SomeInteger`).
    /// Once a registered root's table is found, a variant classdef that
    /// cannot be built is an [`AnnotatorError`], not a silent `None`.
    pub fn enum_variant_narrowing_knowntypedata(
        self: &Rc<Self>,
        enum_root: &str,
        receiver: &Rc<crate::flowspace::model::Variable>,
    ) -> Result<Option<super::model::KnownTypeData>, AnnotatorError> {
        let by_discr = {
            // The discriminant→variant table is keyed by the bare
            // charon-template root (one template per generic ADT), so a
            // per-instantiation receiver name (`Result<bool>`) must drop
            // its `<…>` suffix to resolve.  Bare names pass through
            // unchanged.  A variant-qualified name with no `<…>`
            // (`module::Enum::Variant`) is not reduced by that cut; each
            // `::` parent is tried, exact key then bare leaf, until a
            // registered root hits.
            let lookup_root = majit_ir::descr::strip_instantiation_suffix(enum_root);
            let guard = self.enum_variant_by_discriminant.borrow();
            let Some(map) = guard.as_ref() else {
                return Ok(None);
            };
            let mut cursor = lookup_root;
            let found = loop {
                if let Some(hit) = map.get(cursor) {
                    break Some(hit);
                }
                if let Some(leaf) = cursor.rsplit("::").next()
                    && leaf != cursor
                    && let Some(hit) = map.get(leaf)
                {
                    break Some(hit);
                }
                let Some((parent, _)) = cursor.rsplit_once("::") else {
                    break None;
                };
                cursor = parent;
            };
            let Some(found) = found else {
                return Ok(None);
            };
            found.clone()
        };
        // A receiver already narrowed to a variant subclass
        // (`Option<T>::None`) reaches this read with `enum_root` carrying
        // the `::variant` tail; appending another variant
        // (`Option<T>::None::None`) deepens the per-instantiation classdef
        // every pass, so the lattice never reaches a fixpoint.  Re-narrow
        // against the base enum — strip a trailing `::<variant>` segment so
        // the discriminant maps back to the SAME variant subclasses
        // (idempotent on re-read).
        let base_enum_root: &str = {
            let mut base = enum_root;
            for variant_name in by_discr.values() {
                if let Some(stripped) = base.strip_suffix(&format!("::{variant_name}")) {
                    base = stripped;
                    break;
                }
            }
            base
        };
        let mut ktd = super::model::KnownTypeData::new();
        for (discr, variant_name) in &by_discr {
            let variant_cd =
                self.getuniqueclassdef_for_enum_variant(base_enum_root, variant_name)?;
            let s_variant = SomeValue::Instance(super::model::SomeInstance::new(
                Some(variant_cd),
                false,
                std::collections::BTreeMap::new(),
            ));
            super::model::add_knowntypedata(
                &mut ktd,
                super::model::ExitCaseKey::Int(i128::from(*discr)),
                std::slice::from_ref(receiver),
                s_variant,
            );
        }
        Ok(Some(ktd))
    }

    /// TODO: no upstream equivalent.  The closest thing upstream,
    /// `Bookkeeper.getdesc` / `getuniqueclassdef` (`bookkeeper.py`,
    /// `:353-363`), keys identity on the Python object; pyre has no such
    /// object and keys on a qualname.
    /// Project one struct's registry rows into its `ClassDef.attrs`
    /// — the pass-2 body of [`Self::getuniqueclassdef_for_struct_root`].
    fn project_struct_rows(self: &Rc<Self>, n: &str) -> Result<(), AnnotatorError> {
        // A monomorphised generic spelling (`Option<*mut PyObject>`,
        // `Result<Tuple>`) normally shares the bare template's rows. A
        // payload variant is different: `register_ref_enum_instantiation_rows`
        // publishes an exact suffixed key with its substituted payload type.
        // Consult that exact key first, then strip the `<…>` argument span
        // only as the template fallback — matching
        // `StructFieldRegistry::lookup_fields` while preserving the concrete
        // variant row RPython's completed ClassDef would carry.
        //
        // A per-shape positional aggregate (`Tuple<FrameDebugData>` or
        // `Array<PyObjectRef;2>`) is the exception: it has no template — its
        // concrete element spellings are registered under the full shaped
        // key, and stripping would look up a bare root that carries no rows.
        // Without the exact lookup every `__pos_N` keeps the untyped FORCE shell
        // (`valuetype_to_someshell(Ref) -> SomeInstance(classdef=None)`), which
        // `generalize_attr` can only widen, so a reference-typed tuple element
        // stays classdef-less however precisely its writers are annotated.
        let filtered_nullable_fields: Vec<String> = {
            if !majit_ir::descr::is_shaped_tuple_name(n)
                && !majit_ir::descr::is_shaped_array_name(n)
            {
                Vec::new()
            } else {
                let guard = self.struct_fields.borrow();
                guard
                    .as_ref()
                    .and_then(|r| r.fields.get(n))
                    .into_iter()
                    .flat_map(|fields| fields.iter())
                    .filter(|row| is_nullable_sum_spelling(&row.ty))
                    .map(|row| row.name.clone())
                    .collect()
            }
        };
        let mut fields: Vec<crate::front::semantic::FieldRow> = {
            if let Some(rows) = crate::front::mir::mut_ref_shape_rows(n) {
                rows.clone()
            } else {
                let guard = self.struct_fields.borrow();
                match guard.as_ref().and_then(|r| {
                    if majit_ir::descr::is_shaped_tuple_name(n)
                        || majit_ir::descr::is_shaped_array_name(n)
                    {
                        r.fields.get(n).cloned()
                    } else {
                        r.intern_field_rows(n).map(|rows| rows.to_vec())
                    }
                }) {
                    Some(f) => f,
                    None => return Ok(()),
                }
            }
        };
        if majit_ir::descr::is_shaped_tuple_name(n) || majit_ir::descr::is_shaped_array_name(n) {
            // Every `__pos_N` of a shaped positional aggregate is written by
            // the frontend's constructor sequence (synthetic ctor then one
            // `setattr` per element), so a projected row has to agree with the
            // value that sequence produces. A sum-typed element does not: the
            // constructor materializes a variant INSTANCE, while
            // `project_struct_field_type` models the spelling as the nullable
            // payload — `Option<Vec<*mut PyObject>>` projects to list-or-none
            // and then fails `generalize_attr` against
            // `Instance(Option<Vec<*mut PyObject>>::None)`.  Leave those rows
            // to the constructor.
            fields.retain(|row| !is_nullable_sum_spelling(&row.ty));
        }
        // A per-instantiation variant carries concrete payload rows keyed
        // under its full `<…>`-suffixed spelling
        // (`Option<Vec<u8>>::Some` → `__pos_0: Vec<u8>`, registered by
        // `register_ref_enum_instantiation_rows`), while the stripped
        // template row is the generic `??TypeVar` that projects to
        // `Impossible`. Substitute that unresolved template field with the
        // exact row. The registrar has already rejected unresolved,
        // multi-word, and layout-ambiguous payloads, so every row reaching
        // this point is safe to project.
        //
        // This ordering is load-bearing parity with RPython:
        // `RPythonTyper.specialize` runs only after annotation has completed
        // every `ClassDef.attrs` entry. Pyre's incremental session can cache
        // an `InstanceRepr` before a later constructor flows its `setattr`;
        // pre-projecting the concrete row keeps repr setup independent of
        // subject order instead of relying on that constructor side effect.
        {
            let guard = self.struct_fields.borrow();
            if let Some(reg) = guard.as_ref() {
                let exact = reg.fields.get(n);
                for row in &mut fields {
                    if let Some(exact_row) =
                        exact.and_then(|rows| rows.iter().find(|er| er.name == row.name))
                        && row.ty.contains("??")
                        && !exact_row.ty.contains("??")
                    {
                        row.ty = exact_row.ty.clone();
                        continue;
                    }
                    // Template `??TypeVar#N` on a suffixed owner
                    // (`Option<(K, V)>::Some`) substitutes from the
                    // owner's type args (`instantiate_field_spelling`).
                    if row.ty.contains("??TypeVar") {
                        row.ty = instantiate_field_spelling(reg, n, &row.ty);
                    }
                }
            }
        }
        // Bare and qualified spellings of one struct intern to the
        // same class — project its rows once onto that interned host.
        let intern_key = self.intern_class_key(n);
        if !self.projected_struct_rows.borrow_mut().insert(intern_key) {
            return Ok(());
        }
        let host = self.intern_class_by_qualname(n);
        let classdef = self.getuniqueclassdef(&host)?;
        // The constructor materializes the nullable sum variant in each
        // filtered tuple field.  `register_struct_fields` may already have
        // seeded that same slot with the untyped Ref force shell, but the
        // constructor's `generalize_attr` must start from lattice bottom or
        // the classless shell wins the union and discards the variant
        // ClassDef.  Reset ONLY rows removed by the nullable-sum retain;
        // real annotation flow remains monotonic.
        if !filtered_nullable_fields.is_empty() {
            let mut classdef_mut = classdef.borrow_mut();
            for field_name in &filtered_nullable_fields {
                let Some(attr) = classdef_mut.attrs.get_mut(field_name) else {
                    continue;
                };
                let is_untyped_force_shell = matches!(
                    &attr.s_value,
                    SomeValue::Instance(inst)
                        if inst.classdef.is_none()
                            && !inst.can_be_none
                            && inst.flags.is_empty()
                            && inst.base.const_box.is_none()
                );
                if is_untyped_force_shell {
                    attr.s_value = SomeValue::Impossible;
                }
            }
        }
        for row in &fields {
            if row.name == "__class__" {
                continue;
            }
            // A variant payload (`FieldDecl::name == None`) is written by
            // `robjmodel_instantiate` + setattr. Intern that cell through
            // `by_value_payload_annotation` so dest of
            // `__cast_instance_intrinsic` and instantiate of a
            // `raw_word_owner` onto the same type cannot drift.
            // A payload whose rows include a raw pointer (PosixMap.ptr:
            // `*mut u8`) stays SomePtr so `getfield_raw` matches the
            // named-field projection. Named raw fields (`mapped`,
            // `sin_addr`) and FUNC.ARGS `&Raw` are not positional and
            // stay SomePtr either way.
            // Named `rffi.py` `CStruct` fields and FUNC.ARGS `&CStruct`
            // stay SomePtr. A Rust-repr aggregate is `rclass.py`
            // `getinstancerepr` (SomeInstance).
            //
            // A closure capture is the captured value, not a variant
            // constructor: `__cast_instance_intrinsic` / FUNC.ARGS of a
            // raw owner write SomePtr (`push_roots` RootScope). Promoting
            // that slot to Instance made setattr refuse Ptr ∪ Instance.
            let owner_leaf = n.rsplit("::").next().unwrap_or(n);
            let s_value =
                if row.is_positional && !majit_charon_reader::ullbc::is_closure_leaf(owner_leaf) {
                    self.by_value_payload_annotation(&row.ty)
                } else {
                    self.project_struct_field_type(&row.ty)
                };
            // A raw owner's `Box<[T]>` is the raw two-word pair, not a list
            // (`raw_owner_boxed_slice_annotation`).
            let raw_owner_boxed_slice = !row.is_positional && self.is_raw_alloc_flavor(n);
            let (s_value, substituted_pair) = match raw_owner_boxed_slice
                .then(|| raw_owner_boxed_slice_annotation(&row.ty))
                .flatten()
            {
                Some(s_pair) => (s_pair, true),
                None => (s_value, false),
            };
            // `rlist.py` `ll_length` is `return l.length`. A Vec field's
            // length word is the parent `{name}.len` Signed getfield
            // (`assembler` suffixes `.len`); getattr of that name must
            // annotate without unioning Integer onto the Vec field itself.
            let field_is_vec = matches!(&s_value, SomeValue::RustVec(_) | SomeValue::List(_));
            let mut classdef_mut = classdef.borrow_mut();
            {
                let attr = classdef_mut
                    .attrs
                    .entry(row.name.clone())
                    .or_insert_with(|| super::classdesc::Attribute::new(row.name.clone()));
                // The slot may also hold the untyped FORCE_ATTRIBUTES
                // shell: `register_struct_fields` seeds Ref-typed rows
                // through `valuetype_to_someshell`, which renders every
                // `ValueType::Ref(_)` as the bare
                // `SomeInstance(classdef=None)` before this projection
                // runs (`_init_classdef` applies the force list
                // eagerly).  That shell carries strictly less
                // information than this registry projection (typed
                // lists, dicts, strings, classed instances), so
                // replace it the same way the `Impossible` placeholder
                // is filled — but ONLY that exact shell; any other
                // value was produced by real annotation flow and stays
                // (RPython grows class attrs monotonically).
                let is_untyped_force_shell = matches!(
                    &attr.s_value,
                    SomeValue::Instance(inst)
                        if inst.classdef.is_none()
                            && !inst.can_be_none
                            && inst.flags.is_empty()
                            && inst.base.const_box.is_none()
                );
                // `tyref_to_attr_value_type` banks a raw-storage pointer
                // (`*mut T` / `ty_is_raw_address`) and `Ptr(FuncType)` as
                // Int, so FORCE shells `SomeInteger`. Intern is SomePtr
                // (`raw_struct_ptr_annotation` / `history.getkind` of
                // `Ptr`). Replace ONLY that exact FORCE shell: leaving it
                // unions `Integer ∪ Ptr(T)` at setattr of a capture of
                // the same field. A scalar Int field intern is Integer
                // and stays. A `fn` / `Option<fn>` field projects
                // `Impossible` (no declared field seed; setattr unions), so
                // the Int FORCE shell of a function-pointer spelling is
                // replaced too.
                let is_ptr_integer_force_shell = (matches!(&s_value, SomeValue::Ptr(_))
                    || fn_ptr_somevalue_for_spelling_in(&row.ty, Some(self)).is_some())
                    && crate::codewriter::annotation_state::valuetype_to_someshell(
                        &crate::model::ValueType::Int,
                    )
                    .is_some_and(|shell| shell == attr.s_value);
                // `ProfileFunc` / `Option<ProfileFunc>` may still FORCE as
                // the Int-bank shell (`Ptr(FuncType)` getkind) or the
                // untyped instance shell. Replace with the PBC projection.
                let is_profilefunc_force_shell = self.is_profilefunc_type_spelling(&row.ty)
                    && (is_untyped_force_shell
                        || crate::codewriter::annotation_state::valuetype_to_someshell(
                            &crate::model::ValueType::Int,
                        )
                        .is_some_and(|shell| shell == attr.s_value));
                // `tyref_to_attr_value_type` banks `&[u8]` as Int, so FORCE
                // shells a window field as the Int-bank shell. The layout
                // spelling is still `{data: CCHARP, len: Signed}`
                // (`rffi.get_nonmovingbuffer`), and `project_struct_field_type`
                // answers `dyn_fat_window_annotation`. Replace ONLY that
                // exact FORCE shell on a window spelling.
                let is_window_integer_force_shell =
                    (majit_ir::descr::is_shared_u8_slice_spelling(&row.ty)
                        || majit_ir::descr::is_option_of_u8_window_spelling(&row.ty))
                        && crate::codewriter::annotation_state::valuetype_to_someshell(
                            &crate::model::ValueType::Int,
                        )
                        .is_some_and(|shell| shell == attr.s_value);
                // `tyref_to_attr_value_type` banks a raw owner's `Box<[T]>`
                // data word as Int, so FORCE may shell the field as the
                // Int-bank shell. Replace ONLY that exact shell with the pair.
                let is_raw_boxed_slice_integer_force_shell =
                    matches!(&s_value, SomeValue::Tuple(_))
                        && substituted_pair
                        && crate::codewriter::annotation_state::valuetype_to_someshell(
                            &crate::model::ValueType::Int,
                        )
                        .is_some_and(|shell| shell == attr.s_value);
                // A transparent scalar is the inner word. Intern of the
                // wrapper leaf (`&Wrapper`) is `Instance` of that wrapper
                // while a borrowed wrapper local is the inner word. Replace
                // that Instance the same way the fn-integer FORCE shell is
                // replaced, so setattr of the inner word does not union
                // Integer ∪ Instance.
                let is_transparent_scalar_instance_shell =
                    self.transparent_scalar_annotation(&row.ty).is_some()
                        && matches!(&attr.s_value, SomeValue::Instance(_))
                        && matches!(s_value, SomeValue::Integer(_));
                // A harvested FnPtr-field family does not intern a field
                // type (`project_struct_field_type`). The attribute starts
                // as `s_ImpossibleValue` (`classdesc.py Attribute.__init__`);
                // `ClassDef.add_source_for_attribute` unions sources onto it.
                // Drop only the FORCE Int-bank / untyped `SomePtr(FuncType)`
                // shell of a `fn` spelling — not a real annotation.
                if self.is_fnptr_family_field(n, &row.name) {
                    let is_int_force_shell =
                        crate::codewriter::annotation_state::valuetype_to_someshell(
                            &crate::model::ValueType::Int,
                        )
                        .is_some_and(|shell| shell == attr.s_value);
                    if is_int_force_shell || is_fnptr_type_intern(&attr.s_value) {
                        attr.s_value = SomeValue::Impossible;
                    }
                } else if matches!(attr.s_value, SomeValue::Impossible)
                    || (is_untyped_force_shell && !matches!(s_value, SomeValue::Impossible))
                    || is_ptr_integer_force_shell
                    || is_profilefunc_force_shell
                    || is_window_integer_force_shell
                    || is_raw_boxed_slice_integer_force_shell
                    || is_transparent_scalar_instance_shell
                {
                    attr.s_value = s_value;
                }
                // A shaped aggregate's `__pos_N` is written by the constructor
                // (`generalize_attr` of the element annotation). An untyped
                // `Ref` force shell contains every instance, so that write
                // cannot install the element's classdef. Drop the shell back
                // to lattice bottom and let the constructor's value be the
                // item annotation `SomeIterator.next` reads.
                if (majit_ir::descr::is_shaped_tuple_name(n)
                    || majit_ir::descr::is_shaped_array_name(n))
                    && row.is_positional
                    && matches!(
                        &attr.s_value,
                        SomeValue::Instance(inst)
                            if inst.classdef.is_none()
                                && !inst.can_be_none
                                && inst.flags.is_empty()
                                && inst.base.const_box.is_none()
                    )
                {
                    attr.s_value = SomeValue::Impossible;
                }
            }
            if field_is_vec {
                let len_name = format!("{}.len", row.name);
                let len_attr = classdef_mut
                    .attrs
                    .entry(len_name.clone())
                    .or_insert_with(|| super::classdesc::Attribute::new(len_name.clone()));
                let len_is_untyped_force_shell = matches!(
                    &len_attr.s_value,
                    SomeValue::Instance(inst)
                        if inst.classdef.is_none()
                            && !inst.can_be_none
                            && inst.flags.is_empty()
                            && inst.base.const_box.is_none()
                );
                if matches!(len_attr.s_value, SomeValue::Impossible) || len_is_untyped_force_shell {
                    // Signed and nonneg: `ListRepr.length` is the count.
                    len_attr.s_value = SomeValue::Integer(SomeInteger::new(true, false));
                }
            }
        }
        // Flattened nested storage leaves (`W_ListObject.int_items.block`)
        // are the same `{name}.{leaf}` getfields a Vec field seeds as
        // `{name}.len`. The nested `block` is the `_arrayfld` pointer
        // (`SomePtr(GcArray(ITEM))`); `len` is the Signed count.
        let nested_leaves: Vec<(String, String)> = {
            let guard = self.struct_fields.borrow();
            let Some(reg) = guard.as_ref() else {
                return Ok(());
            };
            let mut leaves = Vec::new();
            for row in &fields {
                let Some(nested_rows) = reg.field_rows(&row.ty) else {
                    continue;
                };
                for nested in nested_rows {
                    if crate::front::mir::is_flattened_storage_leaf(n, &row.name, &nested.name) {
                        leaves.push((format!("{}.{}", row.name, nested.name), nested.ty.clone()));
                    }
                }
            }
            leaves
        };
        for (leaf_name, leaf_ty) in nested_leaves {
            let s_value = if leaf_name.rsplit('.').next() == Some("len") {
                SomeValue::Integer(SomeInteger::new(true, false))
            } else {
                self.project_struct_field_type(&leaf_ty)
            };
            let mut classdef_mut = classdef.borrow_mut();
            let attr = classdef_mut
                .attrs
                .entry(leaf_name.clone())
                .or_insert_with(|| super::classdesc::Attribute::new(leaf_name.clone()));
            let is_untyped_force_shell = matches!(
                &attr.s_value,
                SomeValue::Instance(inst)
                    if inst.classdef.is_none()
                        && !inst.can_be_none
                        && inst.flags.is_empty()
                        && inst.base.const_box.is_none()
            );
            if matches!(attr.s_value, SomeValue::Impossible) || is_untyped_force_shell {
                attr.s_value = s_value;
            }
        }
        Ok(())
    }

    /// TODO: no upstream equivalent.  The closest thing upstream,
    /// `Bookkeeper.getdesc` / `getuniqueclassdef` (`bookkeeper.py`,
    /// `:353-363`), keys identity on the Python object; pyre has no such
    /// object and keys on a qualname.
    /// Resolve a struct type-root name to its canonical host class
    /// `HostObject`, minting it on first sight and caching by name in
    /// [`Self::struct_root_classes`].  Because `HostObject`
    /// equality is `Arc` pointer identity, this interning is what makes
    /// `getuniqueclassdef` return the SAME `ClassDef` for repeated
    /// lookups of one type-root — the pyre analog of resolving a type
    /// name to one class object before `getuniqueclassdef(cls)`.
    ///
    /// Embedded-header subclassing: a struct whose FIRST field embeds
    /// another registered type root BY VALUE (`W_IntObject { ob_header:
    /// PyObject, intval: i64 }`, `LoopBlock { base: FrameBlock }`) is
    /// the Rust spelling of upstream's class hierarchy
    /// (`W_IntObject(W_Root)`, `LoopBlock(FrameBlock)`) — base the
    /// minted class on the header root's class, the same shared-Arc
    /// shape [`Self::intern_class_by_qualname_with_bases`] uses for
    /// enum variants, so `ClassDef::commonbase` unions siblings to the
    /// header root and `cast_pointer`-style refinement connects the
    /// `InstanceRepr`s.  The base is interned under the registered
    /// header type (crate-stripped `module::Type`, the spelling
    /// `tyref_class_root` seeds params with) so the subclass points at
    /// the same class Arc the rest of the session uses.
    ///
    /// Each chain node's cache key is [`Self::intern_class_key`], so the
    /// bare and qualified spellings of one struct intern to one
    /// `HostObject` — name strings are a resolution input, never the
    /// identity itself (`getuniqueclassdef(cls)` keys by class object,
    /// bookkeeper.py).  Crate-included `::` names and dotted constructor
    /// qualnames converge on this bookkeeper's unique registry key
    /// before this walk; a bare leaf that is not a unique suffix of a
    /// registered key stays unresolved and keeps an attrs-empty classdef.
    ///
    /// The header chain is collected iteratively with a revisit guard:
    /// registry field-type strings strip references
    /// (`tyref_to_ast_string` renders `&T` as `T`), so a reference
    /// cycle (`A.next: &B`, `B.prev: &A`) is indistinguishable from
    /// by-value embedding here — a revisited identity ends the chain (a
    /// reference loop is linkage, not a header hierarchy), and a
    /// pathological registry chain must not exhaust the native stack
    /// (same O(reachable)-heap discipline as
    /// [`Self::getuniqueclassdef_for_struct_root`]'s worklist).
    pub fn intern_class_by_qualname(self: &Rc<Self>, name: &str) -> HostObject {
        // Collect `name`'s embedded-header chain, outermost first,
        // stopping at an already-interned class (its Arc becomes the
        // deepest base) or at a chain end (scalar / unregistered /
        // revisited first field).  The class-cache key is
        // [`Self::intern_class_key`]; the field-registry lookup uses
        // that same spelling (the registry carries both qualified and
        // bare keys).
        let mut chain: Vec<String> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut base_host: Option<HostObject> = None;
        let mut cur = self.intern_class_key(name);
        // rlist.py ListRepr / listdef.py ListDef: a list is not a class
        // object (`bookkeeper.py` `getdesc` / `getuniqueclassdef`). Do
        // not mint; callers project SomeList.
        if crate::front::semantic::is_list_family_spelling(name)
            || crate::front::semantic::is_list_family_spelling(&cur)
        {
            return crate::flowspace::model::HostObject::new_opaque(cur);
        }
        // `rordereddict.py` `DICTENTRY` is `lltype.py` `Struct`, not a
        // class (`bookkeeper.py` `getdesc`). An instantiation of that
        // ITEM is the same Struct (`llannotation.py`
        // `lltype_to_annotation` of `Ptr(DICTENTRY)` is SomePtr): mix-level
        // `cast_instance_to_base_ptr` / `llstr` stores (`annlowlevel.py`)
        // setattr through `SomePtr.setattr` (`lltype.py`). A ClassDef intern
        // of the `<…>` key made `SomeInstance.setattr` union `Ptr ∪ Instance`.
        if self.struct_fields.borrow().as_ref().is_some_and(|reg| {
            struct_root_is_gcarray_item(reg, name)
                || struct_root_is_gcarray_item(reg, &cur)
                || struct_root_template_is_gcarray_item(reg, name)
                || struct_root_template_is_gcarray_item(reg, &cur)
        }) {
            return crate::flowspace::model::HostObject::new_opaque(cur);
        }
        loop {
            let key = cur.clone();
            if let Some(existing) = self.struct_root_classes.borrow().get(&key) {
                if chain.is_empty() {
                    return existing.clone();
                }
                base_host = Some(existing.clone());
                break;
            }
            // `seen` holds resolved intern keys (`Bookkeeper.getdesc`).
            // Insert before descending; a self-header or reference cycle
            // re-resolves to a key already here and ends the walk.
            if !seen.insert(cur.clone()) {
                break;
            }
            chain.push(cur.clone());
            let next = self.struct_fields.borrow().as_ref().and_then(|reg| {
                // Constructor, crate-included, and crate-relative spellings
                // have already converged before entering the walk.  Keep this
                // reduction local too because subsequent header/enum links
                // can still be emitted as dotted registry names.
                let lookup = cur.replace('.', "::");
                // An enum-variant key `{enum_base}::{variant}` subclasses its
                // enum base — the discriminant-only sum-type root
                // (`rclass.py:499-518`).  Checked before the header convention
                // because a variant's first field is its payload, not a
                // header: without this the session prologue
                // (`CallRegistry::ensure_session`), which pre-mints every
                // `struct_fields` key including the variant keys, would mint
                // the variant base-less, and first-mint-wins would freeze
                // that, dropping the subclass link the narrowing relies on.
                //
                // A monomorphized variant (`Result<i32,E>::Ok`,
                // `StepResult<*mut PyObject>::Continue`) subclasses the
                // instantiation, which then subclasses the template —
                // the same chain [`Self::intern_enum_variant_host`]
                // wires (`bookkeeper.py` `getuniqueclassdef` is one
                // class object per variant).  The registry keys the
                // template, so strip `<…>` for the parent *test*, but
                // return the instantiated parent when `lookup` still
                // carries it.  Returning the template here freezes
                // `Ok → Result` beside `Result<T,E> → Result`;
                // `ClassDef::commonbase` of those two is the template
                // (neither `ca` nor `cb`) and `binaryop.py` `improve`
                // returns `s_ImpossibleValue`.  `annrpython.py`
                // `follow_link` then ignores the discriminant-narrowed
                // success successor.
                let lookup_for_enum = majit_ir::descr::strip_generic_args(&lookup);
                if let Some((parent, variant)) = lookup_for_enum.rsplit_once("::") {
                    let parent_leaf = parent.rsplit("::").next().unwrap_or(parent);
                    if !seen.contains(parent_leaf) {
                        // The ctor spells the crate (`pyre_interpreter::pyopcode::
                        // StepResult`); the registry often has only the
                        // crate-relative key (`pyopcode::StepResult`) or the
                        // bare leaf.  Parent to that registered key, not the
                        // longer spelling, or the two intern as distinct classes.
                        let inst_parent = lookup.strip_suffix(&format!("::{variant}"));
                        let mut candidate = parent;
                        loop {
                            let spelled = if candidate.starts_with("pyre_interpreter::")
                                || candidate.starts_with("pyre_object::")
                                || candidate.starts_with("pyre_module::")
                                || candidate.starts_with("pyre_jit::")
                            {
                                crate::front::mir::strip_crate_prefix(candidate)
                            } else {
                                candidate.to_string()
                            };
                            // The field annotation interns the crate-stripped
                            // spelling.  Parent to that string, not the longer
                            // registry key, or the two ClassDefs stay siblings.
                            let in_variant_table = self
                                .enum_variant_by_discriminant
                                .borrow()
                                .as_ref()
                                .is_some_and(|map| {
                                    map.contains_key(candidate)
                                        || map.contains_key(spelled.as_str())
                                        || self
                                            .enum_variant_stripped_keys
                                            .borrow()
                                            .binary_search(&spelled)
                                            .is_ok()
                                });
                            if in_variant_table
                                || reg.enum_base_registry_key(candidate).is_some()
                                || reg.is_enum_base(candidate)
                                || reg.is_enum_base(&spelled)
                            {
                                // Parent the variant to the registered enum
                                // base (`enum_base_registry_key`), not a
                                // crate-stripped leaf. `Bookkeeper.getdesc`
                                // keys identity on the class object, not a
                                // name spelling.
                                let parent_key = reg
                                    .enum_base_registry_key(candidate)
                                    .or_else(|| reg.enum_base_registry_key(&spelled))
                                    .unwrap_or_else(|| spelled.clone());
                                if let Some(inst_parent) = inst_parent
                                    && inst_parent.contains('<')
                                {
                                    let inst_suffix = inst_parent
                                        .find('<')
                                        .map(|i| &inst_parent[i..])
                                        .unwrap_or("");
                                    return Some(format!("{parent_key}{inst_suffix}"));
                                }
                                return Some(parent_key);
                            }
                            match candidate.split_once("::") {
                                Some((_, rest)) => candidate = rest,
                                None => break,
                            }
                        }
                    }
                }
                // A generic enum instantiation (`option::Option<X>`) subclasses
                // the crate-stripped template (`option::Option`) so sibling
                // instantiations share a base and `commonbase` at a phi merge
                // (`bookkeeper.py` `getuniqueclassdef(cls)`). The template is
                // the discriminant-only root (its only row is
                // `__discriminant`), so it carries no payload attr the
                // per-instantiation `__pos_N` writes could conflict on.
                if lookup.contains('<') {
                    let stripped = majit_ir::descr::strip_generic_args(&lookup);
                    // Field annotations intern the crate-relative template
                    // (`pyopcode::StepResult`).  Strip only a local-crate
                    // first segment (`pyre_interpreter::…`), matching the
                    // variant-parent walk above: `strip_crate_prefix` of
                    // an already crate-relative name would drop
                    // `pyopcode::` and parent the instantiation to the
                    // bare leaf, so `improve(Instance(template),
                    // Instance(variant))` never sees the template in the
                    // variant MRO.
                    let spelled = if stripped.starts_with("pyre_interpreter::")
                        || stripped.starts_with("pyre_object::")
                        || stripped.starts_with("pyre_module::")
                        || stripped.starts_with("pyre_jit::")
                    {
                        crate::front::mir::strip_crate_prefix(stripped.as_ref())
                    } else {
                        stripped.to_string()
                    };
                    let spelled_leaf = spelled.rsplit("::").next().unwrap_or(&spelled);
                    let is_enum = reg.is_enum_base(stripped.as_ref())
                        || reg.is_enum_base(&spelled)
                        || reg.enum_base_registry_key(stripped.as_ref()).is_some();
                    if is_enum && spelled != lookup && !seen.contains(spelled_leaf) {
                        return Some(spelled);
                    }
                }
                // A foreign generic struct whose type args include a
                // scalar (`RangeInclusive<u8>`) is its own class
                // (`bookkeeper.py` `getuniqueclassdef`). Interning a
                // template parent lets `ClassDef.generalize_attr` locate
                // attrs on the template and merge every subclass write.
                // Named-ADT instantiations intern as their own spelling.
                if lookup.contains('<') {
                    let stripped = majit_ir::descr::strip_generic_args(&lookup);
                    let is_enum_variant = stripped.rsplit_once("::").is_some_and(|(parent, _)| {
                        reg.is_enum_base(parent) || reg.enum_base_registry_key(parent).is_some()
                    });
                    if !reg.is_enum_base(&lookup)
                        && !is_enum_variant
                        && reg.owner_in_foreign_body_crate(&lookup)
                        && crate::front::semantic::instantiation_has_scalar_layout_arg(&lookup)
                    {
                        return None;
                    }
                }
                // A `GcArray` ITEM template is `lltype.py` `Struct`
                // (`rordereddict.py` `DICTENTRY`), not a class. Parenting
                // a monomorph to it intern's `SomeInstance` of the same
                // spelling dest stamps as `SomePtr`
                // (`llannotation.py` `lltype_to_annotation`), and
                // `mergeinputargs` raises Instance ∪ Ptr.
                let stripped = majit_ir::descr::strip_generic_args(&lookup);
                if stripped.as_ref() != lookup.as_str()
                    && struct_root_is_gcarray_item(reg, stripped.as_ref())
                {
                    return None;
                }
                // The registry publishes a full declaration path and a bare
                // convenience alias.  `harden_duplicate_leaf_metadata`
                // withdraws the latter when it is not injective, so falling
                // back to it is the name-carrier equivalent of resolving one
                // live class object and fails closed on duplicate leaves.
                let rows = reg.fields.get(&lookup).or_else(|| {
                    let leaf = lookup.rsplit("::").next()?;
                    reg.fields.get(leaf)
                })?;
                let first = rows.first()?;
                // Only header-conventional first fields mark subclassing
                // (`ob_header: PyObject` / `base: FrameBlock`).  A
                // by-value first field of another registered type is
                // otherwise plain composition (`PyError { kind:
                // PyErrorKind, … }`), not a class hierarchy.
                if first.name != "ob_header" && first.name != "base" {
                    return None;
                }
                let parent = first
                    .ty
                    .trim_start_matches('&')
                    .trim_start_matches("*mut ")
                    .trim_start_matches("*const ")
                    .trim();
                let parent = majit_ir::descr::strip_generic_args(parent);
                if registry_declares_spelling(reg, parent.as_ref()) {
                    return Some(parent.into_owned());
                }
                let leaf = parent.rsplit("::").next().unwrap_or(parent.as_ref());
                if registry_declares_spelling(reg, leaf) {
                    return Some(leaf.to_string());
                }
                None
            });
            match next {
                Some(n) => {
                    cur = self.intern_class_key(&n);
                    if crate::front::semantic::is_list_family_spelling(&cur) {
                        break;
                    }
                    if seen.contains(&cur) {
                        break;
                    }
                }
                None => break,
            }
        }
        // Mint base-most first so each class links its base's Arc.
        // ClassDesc.__init__ names the class from the defining class
        // object; the intern key is that object (`Bookkeeper.getdesc`).
        for node in chain.iter().rev() {
            let key = node.clone();
            let bases = match &base_host {
                Some(base) => vec![base.clone()],
                None => self.default_class_bases(&key),
            };
            let host = crate::flowspace::model::HostObject::new_class(key.clone(), bases);
            crate::virtualizable_decl::stamp_host_virtualizable(&host, &key);
            self.stamp_raw_alloc_flavor(&host, &key);
            self.stamp_immutable_fields(&host, &key);
            self.insert_struct_root_class(key, host.clone());
            base_host = Some(host);
        }
        base_host.expect("chain holds at least `name` itself")
    }

    /// TODO: no upstream equivalent.  The closest thing upstream,
    /// `Bookkeeper.getdesc` / `getuniqueclassdef` (`bookkeeper.py`),
    /// keys identity on the Python object; pyre has no such
    /// object and keys on a qualname.
    /// [`Self::intern_class_by_qualname`] with explicit `__bases__` for
    /// the first mint.  First-mint wins: a cache hit returns the
    /// existing class regardless of `bases`, so every site minting a
    /// given qualname must derive the same bases (the variant-ctor arm
    /// in `flowspace_adapter::translate_op` derives them from the
    /// ctor's own `owner_path`, which is identical at every site).
    pub fn intern_class_by_qualname_with_bases(
        self: &Rc<Self>,
        name: &str,
        bases: Vec<HostObject>,
    ) -> HostObject {
        // Same intern key as [`Self::intern_class_by_qualname`]: both
        // entry points answer one identity question, so they must derive one
        // key.  Keying only the base through the strip splits every enum
        // variant in two — `pyre_object::m::E` and `m::E` intern to one base
        // but to `pyre_object::m::E::Some` and `m::E::Some` — which is the
        // sibling-classdef split `intern_enum_variant_host`'s contract
        // forbids.
        let key = self.intern_class_key(name);
        // rlist.py ListRepr / listdef.py ListDef: a list is not a class
        // object (`bookkeeper.py` `getdesc` / `getuniqueclassdef`).
        if crate::front::semantic::is_list_family_spelling(name)
            || crate::front::semantic::is_list_family_spelling(&key)
        {
            return crate::flowspace::model::HostObject::new_opaque(key);
        }
        if let Some(existing) = self.struct_root_classes.borrow().get(&key) {
            return existing.clone();
        }
        let bases = if bases.is_empty() {
            self.default_class_bases(&key)
        } else {
            bases
        };
        let host = crate::flowspace::model::HostObject::new_class(key.clone(), bases);
        crate::virtualizable_decl::stamp_host_virtualizable(&host, &key);
        self.stamp_raw_alloc_flavor(&host, &key);
        self.stamp_immutable_fields(&host, &key);
        self.insert_struct_root_class(key, host.clone());
        host
    }

    /// Record a harvested FnPtr-field family (`IndirectFamilyKey::FnPtrField`)
    /// and the member function objects (`Bookkeeper.getdesc` domain).
    ///
    /// Intern of this field does not project a field type
    /// (`project_struct_rows`). A FunDecl constant of a member annotates
    /// as `SomePBC([getdesc(func)])` (`bookkeeper.py immutablevalue`).
    pub(crate) fn register_fnptr_family_field(
        &self,
        struct_path: &str,
        field: &str,
        hosts: Vec<HostObject>,
    ) {
        let mut spellings = vec![struct_path.to_string()];
        let intern = self.intern_class_key(struct_path);
        if intern != struct_path {
            spellings.push(intern);
        }
        let dotted = struct_path.replace("::", ".");
        if dotted != struct_path {
            let intern_dotted = self.intern_class_key(&dotted);
            if !spellings.contains(&intern_dotted) {
                spellings.push(intern_dotted);
            }
        }
        let mut fields = self.fnptr_family_fields.borrow_mut();
        for spelling in spellings {
            fields.insert(IndirectFamilyKey::fnptr_field(spelling, field));
        }
        let mut functions = self.fnptr_family_functions.borrow_mut();
        for host in hosts {
            functions.insert(host);
        }
    }

    /// Whether `(owner, field)` is a harvested FnPtr-field family slot.
    pub(crate) fn is_fnptr_family_field(&self, owner: &str, field: &str) -> bool {
        let key = IndirectFamilyKey::fnptr_field(owner, field);
        if self.fnptr_family_fields.borrow().contains(&key) {
            return true;
        }
        let intern = self.intern_class_key(owner);
        intern != owner
            && self
                .fnptr_family_fields
                .borrow()
                .contains(&IndirectFamilyKey::fnptr_field(intern, field))
    }

    /// `Bookkeeper.getdesc` of a FunDecl constant that is a harvested
    /// family member (`bookkeeper.py immutablevalue` callable arm).
    fn fnptr_family_member_host(
        &self,
        llptr: &crate::translator::rtyper::lltypesystem::lltype::_ptr,
    ) -> Option<HostObject> {
        use crate::translator::rtyper::lltypesystem::lltype::{_ptr_obj, PtrObj};
        let PtrObj::Strong(_ptr_obj::Func(func)) = &llptr._obj0 else {
            return None;
        };
        let members = self.fnptr_family_functions.borrow();
        if members.is_empty() {
            return None;
        }
        if let Some(gid) = func.graph {
            let mut graph_hits = Vec::new();
            for host in members.iter() {
                if let Some(entry) = self.descs.borrow().get(host)
                    && function_desc_has_graph_id(entry, gid)
                {
                    graph_hits.push(host.clone());
                }
            }
            if graph_hits.len() == 1 {
                return Some(graph_hits[0].clone());
            }
        }
        let name = func._name.as_str();
        let last = name.rsplit("::").next().unwrap_or(name);
        let mut exact = Vec::new();
        let mut last_hits = Vec::new();
        for host in members.iter() {
            let q = host.qualname();
            if q == name || name.strip_suffix(q).is_some_and(|p| p.ends_with("::")) {
                exact.push(host.clone());
            }
            if q == last {
                last_hits.push(host.clone());
            }
        }
        if exact.len() == 1 {
            return Some(exact[0].clone());
        }
        if last_hits.len() == 1 {
            return Some(last_hits[0].clone());
        }
        None
    }

    /// Intern the harvested class object under its declaration key.
    ///
    /// `host` is the object the harvest created.
    /// [`Self::intern_class_key`] is the resolution
    /// [`Self::intern_class_by_qualname`] uses, so the minted host and
    /// the value ADT's class are one [`Self::struct_root_classes`] entry.
    /// The same arc is returned. A different arc under that key panics.
    /// A different base chain panics first, with the chain text: a plain
    /// class interned before the hierarchy is not reused.
    fn intern_exception_class(&self, host: &HostObject) -> HostObject {
        let key = self.intern_class_key(host.qualname());
        let want = host.class_bases().unwrap_or(&[]);
        if let Some(existing) = self.struct_root_classes.borrow().get(&key).cloned() {
            if existing == *host {
                return existing;
            }
            let actual = existing.class_bases().map(|got| got.to_vec());
            let matches = actual.as_ref().is_some_and(|got| {
                got.len() == want.len() && got.iter().zip(want).all(|(got, want)| got == want)
            });
            if !matches {
                let got = actual
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|base| base.qualname().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let want_text = want
                    .iter()
                    .map(|base| base.qualname().to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                panic!(
                    "exception class `{key}` is already interned with bases [{got}], expected [{want_text}]"
                );
            }
            panic!("exception class `{key}` is already interned as a different class object");
        }
        crate::virtualizable_decl::stamp_host_virtualizable(host, &key);
        self.stamp_raw_alloc_flavor(host, &key);
        self.stamp_immutable_fields(host, &key);
        self.insert_struct_root_class(key, host.clone());
        host.clone()
    }

    /// Mint each `_exception_class_<Enum>` hierarchy.
    ///
    /// The hosts are the hint's. The base subclasses the host
    /// `Exception`. Each variant subclasses its parent exception class,
    /// not the Rust enum variant. `getuniqueclassdef` runs here so
    /// `basedef` is wired. `assign_inheritance_ids` does not:
    /// `run_two_phase_prepass` numbers classdefs after phase A and
    /// before phase B, `CallRegistry::ensure_session` numbers the
    /// session prefix, and `RPythonTyper::convert_helper_exception_links`
    /// numbers again after `finish_exceptiondata` and before
    /// `_convert_link`. `getclassrepr` stays demand-driven
    /// (`rclass::getclassrepr`) and must follow those ids before
    /// `exception_class_llexitcase`.
    ///
    /// A hierarchy whose intern key is already recorded is left as it
    /// is (`exception_class_enum_path_matches`). The arriving hosts
    /// must be those recorded class objects; a different object panics
    /// in every build, including release.
    pub fn mint_exception_class_hierarchies(
        self: &Rc<Self>,
        hints: &[crate::front::llbc_hints::ExceptionClassHint],
    ) {
        for hint in hints {
            if let Some(stored) = self.matched_exception_hierarchy(&hint.enum_path) {
                let enum_name = crate::front::llbc_hints::exception_class_leaf(&hint.enum_path);
                assert!(
                    minted_hierarchy_matches_hint(&stored, hint),
                    "_exception_class_ {enum_name}: hierarchy `{}` arrived with a different class object",
                    hint.enum_path
                );
                continue;
            }
            self.mint_one_exception_hierarchy(hint);
        }
    }

    fn mint_one_exception_hierarchy(
        self: &Rc<Self>,
        hint: &crate::front::llbc_hints::ExceptionClassHint,
    ) {
        let enum_name = crate::front::llbc_hints::exception_class_leaf(&hint.enum_path);
        let base_name = hint.classes.base.qualname();
        let base_host = self.intern_exception_class(&hint.classes.base);
        let base = self.getuniqueclassdef(&base_host).unwrap_or_else(|err| {
            panic!("_exception_class_ {enum_name}: getuniqueclassdef({base_name}): {err}")
        });
        let mut variants = Vec::with_capacity(hint.classes.variants.len());
        for (variant, host) in &hint.classes.variants {
            let class_name = host.qualname();
            let interned = self.intern_exception_class(host);
            let classdef = self.getuniqueclassdef(&interned).unwrap_or_else(|err| {
                panic!("_exception_class_ {enum_name}: getuniqueclassdef({class_name}): {err}")
            });
            let project = {
                let guard = self.struct_fields.borrow();
                guard
                    .as_ref()
                    .is_some_and(|reg| reg.fields.contains_key(class_name))
            };
            if project {
                self.project_struct_rows(class_name).unwrap_or_else(|err| {
                    panic!("_exception_class_ {enum_name}: project {class_name}: {err}")
                });
            }
            variants.push((variant.clone(), classdef));
        }
        self.exception_class_hierarchies
            .borrow_mut()
            .push(MintedExceptionHierarchy {
                enum_path: hint.enum_path.clone(),
                base,
                variants,
            });
    }

    fn matched_exception_hierarchy(&self, enum_path: &str) -> Option<MintedExceptionHierarchy> {
        let hierarchies = self.exception_class_hierarchies.borrow();
        let mut found: Option<MintedExceptionHierarchy> = None;
        for stored in hierarchies.iter() {
            if !crate::front::llbc_hints::exception_class_enum_path_matches(
                &stored.enum_path,
                enum_path,
            ) {
                continue;
            }
            if found.is_some() {
                panic!(
                    "_exception_class_ {}: ambiguous hierarchy",
                    crate::front::llbc_hints::exception_class_leaf(enum_path)
                );
            }
            found = Some(stored.clone());
        }
        found
    }

    /// The base class of the hierarchy `enum_path` names.
    ///
    /// `enum_path` is the harvested intern key, or a spelling
    /// `exception_class_enum_path_matches` accepts (the query's
    /// `canonical_struct_name`, or the crate-stripped query). `None`
    /// when no hierarchy matches.
    pub fn exception_class_base(&self, enum_path: &str) -> Option<Rc<RefCell<ClassDef>>> {
        self.matched_exception_hierarchy(enum_path)
            .map(|hierarchy| hierarchy.base)
    }

    /// The variant class `{enum_path}::{variant}` of the hierarchy `enum_path` names.
    ///
    /// `None` when the hierarchy or the variant is absent.
    pub fn exception_class_variant(
        &self,
        enum_path: &str,
        variant: &str,
    ) -> Option<Rc<RefCell<ClassDef>>> {
        self.matched_exception_hierarchy(enum_path)
            .and_then(|hierarchy| {
                hierarchy
                    .variants
                    .into_iter()
                    .find(|(name, _)| name == variant)
                    .map(|(_, classdef)| classdef)
            })
    }

    /// Whether `classdef` is a minted exception base or variant class.
    pub fn classdef_is_exception_class(&self, classdef: &Rc<RefCell<ClassDef>>) -> bool {
        let ptr = Rc::as_ptr(classdef);
        self.exception_class_hierarchies
            .borrow()
            .iter()
            .any(|hierarchy| {
                Rc::as_ptr(&hierarchy.base) == ptr
                    || hierarchy
                        .variants
                        .iter()
                        .any(|(_, variant)| Rc::as_ptr(variant) == ptr)
            })
    }

    /// Whether `name` is a class of a minted `_exception_class_` hierarchy.
    ///
    /// The same spellings as [`crate::front::llbc_hints::exception_class_name_belongs`]:
    /// the base qualname, a variant qualname, an enum path
    /// [`crate::front::llbc_hints::exception_class_enum_path_matches`]
    /// accepts, and `owner::variant` for a declared variant. Empty when
    /// nothing has been minted.
    pub fn exception_class_name_belongs(&self, name: &str) -> bool {
        let hierarchies = self.exception_class_hierarchies.borrow();
        hierarchies.iter().any(|hierarchy| {
            let variants: Vec<&str> = hierarchy
                .variants
                .iter()
                .map(|(variant, _)| variant.as_str())
                .collect();
            crate::front::llbc_hints::exception_class_variants_belong(
                &hierarchy.enum_path,
                &variants,
                name,
            )
        })
    }

    /// Variant class keys of the hierarchy `enum_path` names.
    ///
    /// Empty when no hierarchy matches. The strings are
    /// `exception_class_key` (`synth::E::A`), not the variant leaves.
    pub fn exception_variant_class_names(&self, enum_path: &str) -> Vec<String> {
        self.matched_exception_hierarchy(enum_path)
            .map(|hierarchy| {
                hierarchy
                    .variants
                    .iter()
                    .map(|(variant, _)| {
                        crate::front::llbc_hints::exception_class_key(
                            &hierarchy.enum_path,
                            Some(variant),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Prebuilt singleton instance of the interned class for `qualname`.
    ///
    /// RPython `InstanceRepr.get_reusable_prebuilt_instance` caches one
    /// instance per classdef on the rtyper; here the instance lives on
    /// the interned class object (`HostObject::reusable_prebuilt_instance`)
    /// in [`Self::struct_root_classes`]. A synthetic unit-variant path
    /// interns through [`Self::intern_enum_variant_host`] so the instance's
    /// `__class__` is the variant ClassDef (Continue → StepResult<..> →
    /// StepResult). `getuniqueclassdef(value.__class__)` then returns that
    /// ClassDef (`classdesc.py getuniqueclassdef`, `rclass.py
    /// InstanceRepr.convert_const`). The declared discriminant is a
    /// class-dict constant on that host (`ClassDesc.classdict`).
    pub fn intern_unit_variant_prebuilt_instance(
        self: &Rc<Self>,
        qualname: &str,
        tag: Option<i64>,
    ) -> Option<HostObject> {
        crate::translator::rtyper::unit_variant_fold::intern_unit_variant_prebuilt_instance(
            self, qualname, tag,
        )
    }

    /// True when `name` is a type-root key in the snapshot
    /// struct-field registry ([`Self::struct_fields`]).  Enums and
    /// structs both register under their qualified path AND bare leaf
    /// (`front/mir.rs` `TypeDeclKind::Enum` / `Struct` arms), so a
    /// ctor's `owner_path` last segment answers true exactly when the
    /// owner is itself an ADT (an enum-variant ctor) rather than a
    /// module (a struct ctor).
    pub fn is_known_struct_root(&self, name: &str) -> bool {
        self.struct_fields
            .borrow()
            .as_ref()
            .is_some_and(|reg| reg.fields.contains_key(name))
    }

    /// TODO: no upstream equivalent.  The closest thing upstream,
    /// `Bookkeeper.getdesc` / `getuniqueclassdef` (`bookkeeper.py`,
    /// `:353-363`), keys identity on the Python object; pyre has no such
    /// object and keys on a qualname.
    /// True when type-root `root` OWNS a field named `name`, or when any
    /// variant of it does — the enum sum-type layout puts a payload row on
    /// the variant, not on the discriminant-only base, so an owner-only test
    /// would miss it (`owner_or_variant_has_field`, `front/semantic.rs`).
    /// The cutover's class-dict method population consults this so a method
    /// member never shadows a same-named instance field — a function source
    /// for a field attribute would union-conflict in `generalize_attr`.
    pub fn struct_root_has_field(&self, root: &str, name: &str) -> bool {
        self.struct_root_field_type(root, name).is_some()
    }

    /// Harvested type of `name` on type-root `root` or on a variant of
    /// it (`owner_or_variant_field_type`, `front/semantic.rs`). The
    /// string is copied so the registry borrow can drop before
    /// [`Self::project_struct_field_type`].
    pub fn struct_root_field_type(&self, root: &str, name: &str) -> Option<String> {
        self.struct_fields.borrow().as_ref().and_then(|reg| {
            reg.owner_or_variant_field_type(root, name)
                .map(str::to_string)
        })
    }

    /// A Rust tuple of shape `Tuple<A,B>` is the RPython tuple `(A,B)`:
    /// the `SomeTuple` of its projected items.
    pub fn project_shaped_tuple(self: &Rc<Self>, shape: &str) -> SomeValue {
        let items = shape
            .strip_prefix("Tuple<")
            .and_then(|rest| rest.strip_suffix('>'))
            .unwrap_or_default();
        self.project_struct_field_type(&format!("({items})"))
    }

    /// The `SomeRustVec` a `Vec<T>` spelling projects to — by value, behind a
    /// borrow or behind a raw pointer, all of which carry the header address
    /// — when its item is one word
    /// (`majit_ir::rvec::rust_vec_item_kind_for_spelling`).  Every other
    /// spelling answers `None`.
    ///
    /// Signedness is the item lltype, not the register kind. `usize` and
    /// `u64` are `SomeInteger(unsigned=True)` (`rint.py` `unsigned_repr`,
    /// the type `descr.py` `get_type_flag` reads as FLAG_UNSIGNED).
    /// `isize` and `i64` stay signed. Float and reference items still come
    /// from `SomeRustVec::for_kind`.
    pub fn project_rust_vec(&self, ty: &str) -> Option<SomeValue> {
        use majit_ir::rvec::VecItemKind;
        let kind =
            majit_ir::rvec::rust_vec_item_kind_for_spelling(ty, crate::layout::target_word_size())?;
        let s_vec = match kind {
            VecItemKind::Int => {
                let item = majit_ir::rvec::vec_item_spelling(ty)?.trim();
                let unsigned = matches!(item, "usize" | "u64");
                super::model::SomeRustVec::new(SomeValue::Integer(super::model::SomeInteger::new(
                    false, unsigned,
                )))
            }
            VecItemKind::Float | VecItemKind::Ref => super::model::SomeRustVec::for_kind(kind),
        };
        Some(SomeValue::RustVec(s_vec))
    }

    /// Stored raw pointers (`*mut T` / `*const T`) and the `PyObjectRef`
    /// alias (`*mut pyobject::PyObject`) can be null. RPython
    /// `SomeInstance.__init__(classdef, can_be_None=True)` and
    /// `SomeString.__init__(can_be_None)` (`annotator/model.py`);
    /// `noneify` is that constructor for Instance and String.
    /// `binaryop.py` `is__default` const-folds `is_(p, None)` to False
    /// unless `can_be_None`. A Rust `&T` / owned `String` never reaches
    /// this helper.
    pub(crate) fn nullable_raw_ptr_annotation(s: SomeValue) -> SomeValue {
        match &s {
            SomeValue::Instance(_) | SomeValue::String(_) => s.noneify().unwrap_or(s),
            _ => s,
        }
    }

    /// Annotation of a niche `Option<P>` of a GC instance or str-family
    /// pointee. A niche `Option<P>` is one word whose None is the NULL
    /// payload. RPython `annotator/model.py`
    /// `SomeInstance.noneify` / `SomeString.noneify`;
    /// `binaryop.py` `is__default` const-folds `is_(opt, None)` unless
    /// `can_be_None`. Field projection already unions the payload with
    /// `s_None`; an unregistered payload is a classdef-less instance
    /// (or `s_str0`) then noneified. The intern gate is
    /// [`Self::is_niche_option_gc_payload_spelling`].
    pub(crate) fn niche_option_gc_payload_annotation(
        bookkeeper: Option<&Rc<Self>>,
        root: &str,
    ) -> SomeValue {
        let inner = majit_ir::descr::option_payload_spelling(root).unwrap_or(root);
        let from_option = bookkeeper.map(|bk| bk.project_struct_field_type(root));
        let from_inner = bookkeeper.map(|bk| bk.project_struct_field_type(inner));
        let s = match from_option {
            Some(s @ (SomeValue::Instance(_) | SomeValue::String(_))) => s,
            _ => match from_inner {
                Some(s @ (SomeValue::Instance(_) | SomeValue::String(_))) => s,
                _ => {
                    let pointee = inner
                        .strip_prefix("*mut ")
                        .or_else(|| inner.strip_prefix("*const "))
                        .or_else(|| inner.strip_prefix("&mut "))
                        .or_else(|| inner.strip_prefix('&'))
                        .unwrap_or(inner)
                        .trim();
                    if crate::front::mir::is_str_family_class_root(inner)
                        || crate::front::mir::is_str_family_class_root(pointee)
                        || crate::front::mir::is_cow_str_family_class_root(inner)
                        || crate::front::mir::is_cow_str_family_class_root(pointee)
                        || crate::front::mir::is_raw_ptr_to_str_family_spelling(inner)
                    {
                        super::model::s_str0()
                    } else {
                        SomeValue::Instance(super::model::SomeInstance::new(
                            None,
                            false,
                            std::collections::BTreeMap::new(),
                        ))
                    }
                }
            },
        };
        Self::nullable_raw_ptr_annotation(s)
    }

    /// A stored tagged `Option`/`Result` is the instantiation class
    /// (`InstanceRepr._setup_repr` / `getuniqueclassdef`), not a union of
    /// variant payloads. Unregistered instantiations stay lattice bottom.
    fn project_tagged_enum_instantiation(self: &Rc<Self>, stripped: &str) -> SomeValue {
        let root = majit_ir::descr::canonical_struct_name(stripped);
        let template = majit_ir::descr::strip_generic_args(stripped);
        let root_template = majit_ir::descr::strip_generic_args(&root);
        let template_leaf = majit_ir::descr::class_root_leaf(template.as_ref());
        let registered = self.struct_fields.borrow().as_ref().is_some_and(|reg| {
            reg.fields.contains_key(stripped)
                || reg.fields.contains_key(root.as_str())
                || reg.fields.contains_key(template.as_ref())
                || reg.fields.contains_key(root_template.as_ref())
                || (!template_leaf.is_empty()
                    && reg.fields.keys().any(|k| {
                        !k.contains('<') && majit_ir::descr::class_root_leaf(k) == template_leaf
                    }))
        });
        if !registered {
            return SomeValue::Impossible;
        }
        match self.getuniqueclassdef_for_struct_root(&root) {
            Ok(classdef) => SomeValue::Instance(super::model::SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            )),
            Err(_) => SomeValue::Impossible,
        }
    }

    /// TODO: no upstream equivalent.  Project a Rust type
    /// string (`"Vec<i32>"`, `"Option<PyFrame>"`, `"HashMap<String,
    /// Box<W_Obj>>"`, …) into a `SomeValue` matching what RPython
    /// `s_getattr` would observe for a class attribute seeded with a
    /// value of that type.  Used by
    /// [`Self::getuniqueclassdef_for_struct_root`] to project the
    /// registered `ClassDef.attrs`.  Bare named types
    /// (`PyFrame`, `W_DictObject`) resolve to
    /// `SomeInstance(stub)` only when the registry contains a matching
    /// entry; unknown bare names fall to `Impossible`.
    pub fn project_struct_field_type(self: &Rc<Self>, field_ty: &str) -> SomeValue {
        let t = field_ty.trim();
        // rlist.py ListRepr / listdef.py ListDef: every Vec spelling
        // (bare `Vec<…>` and `vec::Vec<…>` / `alloc::vec::Vec<…>`) is
        // one list projector. Rewrite the qualified template onto the
        // bare `Vec` spelling the `Vec<` branch below already handles
        // (`bookkeeper.py` `getlistdef` / `newlist`). One-word items
        // share `project_rust_vec` the same way.
        let list_family_owned = crate::front::semantic::list_family_bare_vec_spelling(t);
        let t = list_family_owned.as_deref().unwrap_or(t);
        // rffi.py `CArrayPtr`: a one-level bool / GCREF cell-pointer field is
        // the same `Ptr(CArray(T))` a callback formal of that spelling is
        // (`fn_ptr_cell_pointer_lltype`); `rffi.CStruct` keeps the field type.
        if let Some(llty) = fn_ptr_cell_pointer_lltype(t) {
            return crate::translator::rtyper::llannotation::lltype_to_annotation(llty);
        }
        // Fat `&dyn Trait` is `two_word_fat_struct` (`{data, len}`), not a
        // classdef-less instance. `getitem` of that pair is FatData / FatLen.
        if crate::fat_ptr_layout::spelling_is_dyn_fat_ptr(t) {
            return super::classdesc::dyn_fat_field_annotation();
        }
        // A `Vec` of one-word items is the raw `{ptr, len, cap}` header
        // `RustVecRepr` lowers, not an RPython list.
        if let Some(s_vec) = self.project_rust_vec(t) {
            return s_vec;
        }
        // `pyre_object::PyObjectRef` is a Rust type alias for
        // `*mut pyobject::PyObject`.  Charon expands aliases in MIR type
        // nodes, but the source-derived struct-field registry deliberately
        // keeps the source spelling, so flexible-array tails such as
        // `FixedObjectArray._items: [PyObjectRef; 0]` reach this projector
        // with the alias still intact.  RPython has no alias object at this
        // point: the corresponding `W_Root` array item is the root instance
        // annotation itself.  Resolve the alias before the ordinary named
        // struct arm so list item repr construction sees that same root
        // `ClassDef`, rather than minting a classdef-less placeholder.
        // The alias is a raw pointer, so the instance is nullable
        // (`PY_NULL`): `SomeInstance.__init__(…, can_be_None=True)`.
        if t == "PyObjectRef" || t.ends_with("::PyObjectRef") {
            return Self::nullable_raw_ptr_annotation(
                self.project_struct_field_type("pyobject::PyObject"),
            );
        }
        // `executioncontext.py` `profilefunc`: a nullable PBC of the closed
        // function family `setllprofile` stores (`description.py`
        // `CallFamily`).
        if self.is_profilefunc_type_spelling(t) {
            return self.profilefunc_pbc_or_none();
        }
        // A function-pointer field is lattice bottom. RPython does not
        // seed a function-typed attr from the declared type;
        // `ClassDef.generalize_attr` unions setattr sources / prebuilt
        // instances (`classdesc.py`). Seeding `SomePtr(FuncType)` here
        // unions `SomePtr ∪ SomePBC` (`llannotation.py`
        // `pairtype(SomePtr, SomeObject).union`). `fn` and `Option<fn>`
        // stay Impossible until a store (`ExecutionContext.__init__`
        // writes None; `setllprofile` writes the trampoline).
        if fn_ptr_somevalue_for_spelling_in(t, Some(self)).is_some() {
            return SomeValue::Impossible;
        }
        // A FrameAnchor field is the frame pointer (`rclass.py`
        // `InstanceRepr` field reprs; `classdesc.py` `ClassDef.generalize_attr`).
        if let Some(frame_ptr) = crate::front::mir::frame_anchor::field_spelling_frame_ptr(t) {
            return self.project_struct_field_type(&frame_ptr);
        }
        // A transparent scalar field is the inner word
        // (`discover_transparent_scalar_kinds`). SomePtr of the wrapper
        // unioned Integer ∪ Ptr at a call that takes the wrapper.
        if let Some(cell) = self.transparent_scalar_annotation(t) {
            return cell;
        }
        // By-value `#[repr(transparent)]` is the unique non-ZST field
        // (`transparent_nonzst_field`). The wrapper intern is the inner
        // intern (`rordereddict.py` `get_ll_dict`; `lltype.py`
        // `_interior_ptr._expose` of a Ptr field is that pointer).
        if let Some(inner) = self.transparent_inner_field(t)
            && inner != t
        {
            return self.project_struct_field_type(&inner);
        }
        // A shared `&[u8]` / `*const [u8]` is the two-word fat window
        // `{data: CCHARP, len: Signed}` (`rffi.get_nonmovingbuffer`). Peel of
        // `&` / `*const` would otherwise collapse it onto `[u8]` and seed
        // a list of unsigned (`rlist.py` `Array(Char)`). `dyn Trait` fat
        // pointers stay on `dyn_fat_field_annotation`.
        if majit_ir::descr::is_shared_u8_slice_spelling(t) {
            return dyn_fat_window_annotation();
        }
        // A raw-pointer field (`*const T` / `*mut T`) holds a one-word
        // pointer, not a `T`. Projecting the pointee is right for an
        // aggregate target (`*mut Vec<T>` / `*mut Struct`): the structural
        // shell is already GcRef-kind and downstream element/field access
        // relies on it.
        //
        // `history.py` `getkind` of a raw `Ptr` whose pointee is a
        // non-byte primitive is `'int'`. `raw_load` (`rtyper.rs`)
        // `inputargs(Signed, Signed)` reads that address word;
        // `mapdict.rs` `slots` returns `(*mut usize, *mut *mut ItemsBlock)`
        // and `_get_mapdict_map` `raw_load`s item 0. A classdef-less
        // Instance here made `getitem` of that tuple feed `SomeInstance`
        // into `raw_load`, and `pairtype.rs` has no InstanceRepr→Signed
        // convert.
        // `rffi.py` `CCHARP`: a raw `*u8` / `CCHARP` field is
        // `lltype_to_annotation(CCHARP)`, same seed `derive_subject_inputcells`
        // uses for a CCHARP Input.
        if t == "CCHARP" || t.ends_with("::CCHARP") || t == "*mut u8" || t == "*const u8" {
            return crate::translator::rtyper::llannotation::lltype_to_annotation(
                crate::translator::rtyper::lltypesystem::rffi::CCHARP.clone(),
            );
        }
        if let Some(pointee) = t
            .strip_prefix("*const ")
            .or_else(|| t.strip_prefix("*mut "))
        {
            let pointee = pointee.trim();
            if matches!(
                pointee,
                "bool"
                    | "char"
                    | "i16"
                    | "i32"
                    | "i64"
                    | "isize"
                    | "u16"
                    | "u32"
                    | "u64"
                    | "usize"
                    | "f32"
                    | "f64"
            ) {
                return super::model::s_int();
            }
            let s_pointee = self.project_struct_field_type(pointee);
            if matches!(
                s_pointee,
                SomeValue::Integer(_)
                    | SomeValue::Bool(_)
                    | SomeValue::Float(_)
                    | SomeValue::SingleFloat(_)
                    | SomeValue::Char(_)
                    | SomeValue::None_(_)
                    // Opaque C pointee (`*mut TlsConnection`, `rffi.py`
                    // Address of a type with no ClassDef). Impossible
                    // here Blocks `getattr` of `Result::Ok.__pos_0`
                    // (`native_result`).
                    | SomeValue::Impossible
            ) {
                crate::codewriter::annotation_state::record_classdef_less_mint(
                    "project_struct_field_type.raw_ptr_scalar",
                    t,
                );
                return SomeValue::Instance(super::model::SomeInstance::new(
                    None,
                    true,
                    std::collections::BTreeMap::new(),
                ));
            }
            return Self::nullable_raw_ptr_annotation(s_pointee);
        }
        let stripped = t
            .trim_start_matches('&')
            .trim_start_matches("mut ")
            .trim_start_matches("*const ")
            .trim_start_matches("*mut ")
            .trim();
        // `charon_adt_to_ast_string` still emits the TypeDecl leaf for a
        // CAST tuple / Result payload (`Tuple<ConstIdx>`, `Tuple<PathBuf>`
        // from `option_payload_tuple_suffix`). `canonical_struct_name`
        // prepends the module harvested from `item_meta.name_path`
        // (`derive_program_metadata` `struct_origins`) so the existing
        // `tyref_is_oparg` / `is_os_path_family_root` spellings see
        // `bytecode::oparg::ConstIdx` / `path::PathBuf`. A bare leaf
        // with no origin stays the leaf and is rejected.
        let resolved = majit_ir::descr::canonical_struct_name(stripped);
        // `rstring.py` `StringBuilder` (`pyre_object::rstring`): the
        // `rutf8.py` `Utf8StringBuilder._s` attribute is `SomeStringBuilder`.
        if stripped == "StringBuilder" || stripped.ends_with("rstring::StringBuilder") {
            return SomeValue::StringBuilder(super::model::SomeStringBuilder::new());
        }
        // `lltype.GCREF` (`llannotation.py` `lltype_to_annotation`).
        // `GCREFOpaque` is the Rust pointee of `*mut GCREFOpaque` (= GCREF).
        // An Input named `"GCREF"` is already seeded as that SomePtr
        // (`derive_subject_inputcells`); a tuple item of the same spelling
        // must project the same way, or `getitem` of a `call_once` args
        // tuple Blocks (`binaryop.py` `tuple_integer_getitem` on Impossible).
        if is_gcref_type_spelling(stripped) {
            return gcref_ptr_annotation();
        }
        match stripped {
            // `lltype_to_annotation(scalar_lltype(spelling))`. `i64` is
            // `SignedLongLong` (`r_longlong`) when `Signed` is 4 bytes.
            "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize" => {
                return integer_annotation_for_spelling(
                    stripped,
                    crate::layout::target_signed_size(),
                )
                .unwrap_or_else(|| panic!("scalar_lltype({stripped})"));
            }
            // `newtype_oparg!` wrappers are `#[repr(transparent)] struct
            // Name(u32)` (`OpArg`, `ConstIdx`, `LoadAttr`, …). Interning
            // the name as a Ptr struct made `Result<ConstIdx, Never>::Ok`
            // `__pos_0` fail to union with the Integer `Into<ConstIdx>`
            // result (`core::convert` `TryFrom` blanket `Ok(U::into(value))`;
            // `annotator/model.py` `SomeInteger`). A CAST leaf is
            // `resolved` above.
            _ if crate::front::mir::is_oparg_newtype_spelling(stripped)
                || crate::front::mir::is_oparg_newtype_spelling(&resolved) =>
            {
                return super::model::s_uint();
            }
            "f32" => return SomeValue::SingleFloat(super::model::SomeSingleFloat::new()),
            "f64" => return SomeValue::Float(super::model::SomeFloat::new()),
            "bool" => return super::model::s_bool(),
            // Rust `String`/`str` fields are byte string values: string
            // literals lower through `__str_const` into
            // `ConstValue::ByteStr` constants (stamped `Ptr(STR)`, the
            // rtyper's byte `StringRepr`), so the field projection must
            // meet the same `SomeString` — projecting `s_unicode0` here
            // raised `str ∪ unicode` where a literal merged into a
            // String-typed attr cell.
            // RustPython's compiler constants store strings in the
            // dependency-owned `Wtf8Buf` newtype.  The MIR front already
            // erases `Wtf8`/`Wtf8Buf` to the same immutable byte-string
            // value as `String`/`str` (their methods are view adapters over
            // that value), so a struct payload row must project to that
            // exact annotation too.  Leaving the dependency-opaque name to
            // the registered-struct arm below produces `Impossible` and
            // blocks `ConstantData::Str.value`.
            // `BytesBlock` is pyre's concrete storage port of RPython `STR`:
            // a `hash` header (`STR.become(GcStruct('rpy_string', ('hash', Signed), ...)`, `rstr.py`) followed by the `chars` array, whose length is the array's own length word.
            // `bytes_block_chars` folds the Rust raw-slice view back to this
            // owner, so the owner must carry the same `SomeString` annotation
            // as the slice it represents, not a nominal Rust-struct class.
            // `BytesKey` / `StrKey` are those block pointers
            // (`repr(transparent)` over `*mut BytesBlock` /
            // `*mut Utf8Str`). The dict stores the str and `RDict::get`
            // queries it with the slice, so the key cell is the same
            // `SomeString`. A nominal key instance cannot union with
            // that slice.
            // The `{hash, len}` overlay is the same rstr `STR` layout
            // (`is_rstr_str_layout_declaration`); dest-Str restore
            // (`op_gc_restore_root`) and `LLHelpers.ll_strlen` read it as
            // the string itself.
            _ if crate::front::mir::is_str_family_class_root(stripped)
                || crate::front::mir::is_str_family_class_root(&resolved)
                || crate::front::mir::is_rstr_str_layout_declaration(stripped)
                || crate::front::mir::is_cow_str_family_class_root(stripped) =>
            {
                return super::model::s_str0();
            }
            // `malachite_bigint::BigInt` is deliberately foreign and opaque
            // to translation.  Its sanctioned conversion seam is a residual
            // call, but the value occupying `ConstantData::Integer.value`
            // still has RPython's one-GC-reference shape.  Match the
            // `BigInt.from` builtin analyzer and foreign-method cutover:
            // retain a classdef-less `SomeInstance`, never lattice bottom.
            "BigInt" => {
                crate::codewriter::annotation_state::record_classdef_less_mint(
                    "project_struct_field_type.BigInt",
                    "BigInt",
                );
                return SomeValue::Instance(super::model::SomeInstance::new(
                    None,
                    false,
                    std::collections::BTreeMap::new(),
                ));
            }
            "char" => {
                return SomeValue::UnicodeCodePoint(super::model::SomeUnicodeCodePoint::new(false));
            }
            "()" => return super::model::s_none(),
            _ => {}
        }
        // Unresized list of str (`FixedSizeListRepr`, `Ptr(GcArray(GCREF))`
        // after `externalvsinternal` wraps `Ptr(STR)`). A marked exception
        // class stores a by-value `Vec<String>` as this one word.
        // `HighLevelOp.convertvar` is the repr conversion at the store.
        if stripped == crate::front::mir::RPY_LIST_OF_STR {
            let listdef = super::listdef::ListDef::new(
                Some(self.clone()),
                super::model::s_str0(),
                false,
                false,
            );
            return SomeValue::List(super::model::SomeList::new(listdef));
        }
        for list_wrapper in ["Vec<", "VecDeque<", "Slice<"] {
            if let Some(inner) = strip_generic_one(stripped, list_wrapper) {
                let s_inner = self.project_struct_field_type(inner);
                // A projected field list is a fresh `ListDef` stored on
                // `ClassDef.attrs[name].s_value` (`Attribute.s_value`).
                // `Bookkeeper.getlistdef` keys by allocation site, not
                // item type; two fields with the same item spelling stay
                // distinct until `ListDef.agree` / `union` join values
                // that actually flow together.
                let listdef =
                    super::listdef::ListDef::new(Some(self.clone()), s_inner, false, false);
                return SomeValue::List(super::model::SomeList::new(listdef));
            }
        }
        if let Some(rest) = stripped.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let inner = match rest.find(';') {
                Some(semi) => rest[..semi].trim(),
                None => rest.trim(),
            };
            let s_inner = self.project_struct_field_type(inner);
            let listdef = super::listdef::ListDef::new(Some(self.clone()), s_inner, false, false);
            return SomeValue::List(super::model::SomeList::new(listdef));
        }
        if crate::front::semantic::is_list_family_spelling(stripped) {
            // Template without `<…>`: the `Vec<` arm is the list
            // projector. Do not intern a ClassDef
            // (`bookkeeper.py` `getdesc`).
            return SomeValue::Impossible;
        }
        if let Some(inner) = strip_generic_leaf(stripped, "Option") {
            // `executioncontext.py` `profilefunc`: `Option<ProfileFunc>` is a nullable PBC.
            if self.is_profilefunc_type_spelling(inner.trim())
                || self.is_profilefunc_type_spelling(stripped)
            {
                return self.profilefunc_pbc_or_none();
            }
            // `Option<fn>` field is Impossible until setattr /
            // `see_instance` unions (`classdesc.py ClassDef.generalize_attr`).
            // Do not seed `SomePtr` or `s_None`
            // (`pairtype(SomePtr, SomeObject).union`).
            if fn_ptr_somevalue_for_spelling_in(inner.trim(), Some(self)).is_some() {
                return SomeValue::Impossible;
            }
            // Charon spells `Option<&[u8]>` as `Option<[u8]>` / `Option<Slice<u8>>`.
            // The payload is a nullable window: `None` is a null data word,
            // not `SomeString(can_be_None)`. Bare `[u8]` outside Option
            // stays a list.
            let inner = inner.trim();
            if inner == "[u8]"
                || inner == "Slice<u8>"
                || majit_ir::descr::is_shared_u8_slice_spelling(inner)
            {
                return dyn_fat_window_annotation();
            }
            let s_inner = self.project_struct_field_type(inner);
            // Null-niche: `Option<&T>` / `Option<*mut T>` /
            // `Option<NonNull<T>>` / `Option<Box<T>>` are one nullable
            // pointer word. A by-value raw_word_owner struct is SomePtr
            // at every site without being a pointer; `Option` of it has
            // no null niche (`model.py` `SomeObject.noneify` —
            // `binaryop.py` `pairtype(SomeObject, SomeNone).union`)
            // and stays the tagged ADT whose `__pos_0` is that intern.
            // Gate on the payload spelling being that pointer word, not
            // on the payload annotation being SomePtr, and not through
            // a nested Option: `Option<Option<&T>>` is a tagged ADT
            // whose payload is the inner niche (`peel_one_pointer`
            // of `Option<&T>` is a pointer word as a type).
            if is_direct_pointer_word_spelling(inner)
                && matches!(s_inner, SomeValue::Ptr(_) | SomeValue::InteriorPtr(_))
            {
                return s_inner;
            }
            // `Option<T>`, `option::Option<T>`, and `core::option::Option<T>`
            // share one intern via `strip_generic_leaf`. The Option is the
            // one-word nullable payload exactly when `union(payload, s_None)`
            // succeeds (`model.py` `SomeObject.noneify` raising `UnionError`
            // for annotations that cannot hold None); otherwise it is a
            // low-level tagged struct value, not an instance ClassDef.
            let s_none = super::model::s_none();
            match super::model::unionof([&s_inner, &s_none]) {
                Ok(s) => return s,
                Err(_) => {
                    if let Some(s_ptr) = self.raw_struct_ptr_annotation(stripped) {
                        return s_ptr;
                    }
                    return self.project_tagged_enum_instantiation(stripped);
                }
            }
        }
        // `Result<Never, E>` is still the Result ADT on a field
        // (`Try::branch` stores `Result::Err` in `ControlFlow::Break`).
        // Peeling the field to `E` unions `Result::Err ∪ PyErrorObject`.
        if strip_generic_leaf(stripped, "Result").is_some() {
            let is_core_result = self
                .struct_fields
                .borrow()
                .as_ref()
                .is_some_and(|reg| struct_root_is_core_result(stripped, reg));
            if is_core_result {
                if let Some(s_ptr) = self.raw_struct_ptr_annotation(stripped) {
                    return s_ptr;
                }
            }
            return self.project_tagged_enum_instantiation(stripped);
        }
        for dict_wrapper in ["HashMap<", "BTreeMap<", "IndexMap<"] {
            if let Some(inner) = strip_generic_one(stripped, dict_wrapper) {
                let parts = split_generic_args(inner);
                if parts.len() == 2 {
                    let s_key = self.project_struct_field_type(parts[0]);
                    let s_val = self.project_struct_field_type(parts[1]);
                    let dictdef = super::dictdef::DictDef::new(
                        Some(self.clone()),
                        s_key,
                        s_val,
                        false,
                        false,
                        false,
                    );
                    return SomeValue::Dict(super::model::SomeDict::new(dictdef));
                }
            }
        }
        for set_wrapper in ["HashSet<", "BTreeSet<", "IndexSet<"] {
            if let Some(inner) = strip_generic_one(stripped, set_wrapper) {
                let s_key = self.project_struct_field_type(inner);
                let s_val = super::model::s_none();
                let dictdef = super::dictdef::DictDef::new(
                    Some(self.clone()),
                    s_key,
                    s_val,
                    false,
                    false,
                    false,
                );
                return SomeValue::Dict(super::model::SomeDict::new(dictdef));
            }
        }
        if let Some(inner) = stripped.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
            let parts = split_generic_args(inner);
            if !parts.is_empty() {
                let items: Vec<SomeValue> = parts
                    .iter()
                    .map(|p| self.project_struct_field_type(p))
                    .collect();
                return SomeValue::Tuple(super::model::SomeTuple::new(items));
            }
        }
        // `AtomicPtr<T>` is layout-identical `*mut T`
        // (`llannotation.py lltype_to_annotation` keeps a pointer a
        // pointer). Peeling to `T` would annotate `AtomicPtr<f64>` as a
        // float.
        if let Some(inner) = crate::fat_ptr_layout::wrapper_inner(stripped, &["AtomicPtr"]) {
            return self.project_struct_field_type(&format!("*mut {inner}"));
        }
        // `Cell<T>` / `UnsafeCell<T>` are the slot, not a nested class
        // (`nestedscope.py CellFamily.ever_mutated`). Charon spells the
        // wrapper as `cell::UnsafeCell<RBigInt>`; a prefix-only peel
        // intern's that name as ClassDef and setattr of the cell word
        // unions `RBigInt ∪ UnsafeCell`. A layout-present `RefCell<T>`
        // is the cell class (`MutRef<T>` intern shape): `RefCell::borrow`
        // FieldRead of `value` (`std_identity.rs`) resolves on it. An
        // opaque or pointer-valued std cell occupies T's bank
        // (`tyref_std_cell_payload_value_type`).
        if let Some(inner) = peel_transparent_slot_wrapper(stripped) {
            return self.project_struct_field_type(inner);
        }
        let fields_guard = self.struct_fields.borrow();
        let peeled_cell =
            peel_std_cell_payload_if_not_layout_present(stripped, fields_guard.as_deref());
        if let Some(inner) = peeled_cell {
            return self.project_struct_field_type(inner);
        }
        if let Some(inner) = strip_generic_one(stripped, "Cow<") {
            let parts = split_generic_args(inner);
            if parts.len() == 2 {
                return self.project_struct_field_type(parts[1]);
            }
        }
        // `Bookkeeper.getdesc` keys on the class object: a GcArray
        // (`ItemsBlock` ↔ `object_array::ItemsBlock`) is resolved
        // through `intern_class_key`. Other registered-struct lookups
        // keep the harvested spelling (a withdrawn duplicate leaf such
        // as `RDict` stays unresolved there).
        let interned = self.intern_class_key(stripped);
        let gcarray_root = if interned != stripped
            && !interned.is_empty()
            && stripped
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
        {
            interned.as_str()
        } else {
            stripped
        };
        // A declared two-field `{integer, [T; 0]}` is `GcArray` itself
        // (`lltype.py` `GcArray`): `rlist.py` `l.items`,
        // `rordereddict.py` `DICTENTRYARRAY = GcArray(DICTENTRY)`.
        // A scalar-item tail (`TypedItemsBlock` `[u64; 0]`) is
        // `SomePtr(GcArray(ITEM))` so `len` is `getarraysize` and
        // `getitem` is `getarrayitem` (`rptr.py` `PtrRepr.rtype_len`,
        // `llannotation.py` `pairtype(SomePtr, IntegerRepr)`). Projecting
        // the whole block as `SomeList` made `getattr` of the length
        // header die and shared one `ListDef` of the storage word
        // (`index_at` Integer∪PyObject, `float_array` Float vs Signed).
        // A raw STRUCT ITEM is `GcArray(DICTENTRY)`: intern is
        // `SomePtr(Ptr(GcArray(ITEM_STRUCT)))` so getattr, setattr, and
        // rtype_getattr share one annotation (`llannotation.py` `SomePtr`).
        // Object-item tails (`ItemsBlock` `[PyObjectRef; 0]`) keep the
        // `FixedSizeListRepr` list whose `ll_items` is identity. That
        // list identity is `ClassDef.attrs[items_field].s_value`; a
        // SomePtr owner must not reuse it.
        // A `GcStruct` whose last field is an `Array` (`_arrayfld`)
        // still keeps every other name in `_flds` (`Struct.__init__`);
        // `PtrRepr.rtype_getattr` reads them as ordinary fields. Only
        // the declared two-field wrapper replaces the owner. Shape
        // alone is not a `GcArray`. The tail field is read from the
        // declared rows, not from an owner-leaf allowlist.
        let items_field = {
            let guard = self.struct_fields.borrow();
            gcarray_wrapper_items_field(gcarray_root, guard.as_deref())
        };
        if let Some((items_field, items_ty)) = items_field {
            if let Some(s_ptr) = flexible_gcarray_block_annotation(&items_ty) {
                return s_ptr;
            }
            if let Some(s_ptr) = {
                let guard = self.struct_fields.borrow();
                guard.as_ref().and_then(|reg| {
                    crate::front::mir::struct_item_flexible_gcarray_block_annotation(
                        reg,
                        gcarray_root,
                        &items_ty,
                    )
                })
            } {
                return s_ptr;
            }
            // A byte tail is not `FixedSizeListRepr` of Unsigned: ITEM
            // is supplied by the wrapper (`object_array.rs` `ArrayKind`),
            // not the storage word. Fall through and intern the block
            // as `SomeInstance` so a later `__cast_instance_intrinsic`
            // onto `[PyObject]` / `[i64]` can install the real item.
            if !flexible_gcarray_erased_byte_tail(&items_ty) {
                if let Ok(classdef) = self.getuniqueclassdef_for_struct_root(gcarray_root)
                    && let Some(s_items) =
                        super::classdesc::ClassDef::about_attribute(&classdef, &items_field)
                    && matches!(s_items, SomeValue::List(_))
                {
                    return s_items;
                }
                return self.project_struct_field_type(&items_ty);
            }
        }
        // Named generic structs in Charon's registry are stored under their
        // declaration template (`CodeObject`), while a concrete field row can
        // spell the use-site instantiation (`CodeObject<ConstantData>`).
        // RPython has no generic class instantiations: both spellings denote
        // the same classdef.  This is distinct from Option/Result and
        // container wrappers handled above, and from per-shape tuple/enum
        // classes whose dedicated paths never reach this arm.
        let named_root = if strip_generic_one(stripped, "Complex<").is_some()
            && self
                .struct_fields
                .borrow()
                .as_ref()
                .is_some_and(|r| r.fields.contains_key("num_complex::Complex"))
        {
            // Charon renders compiler-core's `Complex64` alias payload as
            // the unqualified `Complex<f64>`, while the opaque dependency
            // declaration is registered under `num_complex::Complex`.
            // Resolve that exact generic spelling to its declaration
            // identity; an unrelated local `Complex` is untouched unless
            // the real dependency root is present in this program.
            std::borrow::Cow::Borrowed("num_complex::Complex")
        } else {
            majit_ir::descr::strip_generic_args(stripped)
        };
        let registered = {
            let guard = self.struct_fields.borrow();
            guard
                .as_ref()
                .map(|r| r.fields.contains_key(named_root.as_ref()))
                .unwrap_or(false)
        };
        if !registered {
            return SomeValue::Impossible;
        }
        // A by-value `rffi.py` `CStruct` is Ptr of a Raw Struct
        // (`lltype.Struct._gckind = 'raw'`):
        // `history.getkind` Ptr(raw) → "int";
        // `jtransform.rewrite_op_getfield` `_gckind=='raw'` → getfield_raw;
        // `rewrite_op_getsubstruct` → int_add(ptr, ofs).
        // A Rust-repr aggregate is `rclass.py` `getinstancerepr` (default gc).
        if let Some(s_ptr) = self.raw_struct_ptr_annotation(named_root.as_ref()) {
            return s_ptr;
        }
        // `rordereddict.py` `DICTENTRY` is `lltype.py` `Struct` inlined in
        // `GcArray` (`get_ll_dict`); `llannotation.py` `lltype_to_annotation`
        // of `lltype.Ptr(DICTENTRY)` is SomePtr. A ClassDef intern of the
        // unsuffixed template projects a `??TypeVar` field as Impossible
        // (`ClassDef.about_attribute`).
        {
            let guard = self.struct_fields.borrow();
            if let Some(reg) = guard.as_ref()
                && (struct_root_is_gcarray_item(reg, stripped)
                    || struct_root_template_is_gcarray_item(reg, stripped))
            {
                if let Some(s_ptr) =
                    crate::front::mir::gcarray_item_struct_ptr_annotation(reg, stripped)
                {
                    return s_ptr;
                }
                return SomeValue::Impossible;
            }
        }
        {
            let guard = self.struct_fields.borrow();
            if let Some(reg) = guard.as_ref() {
                let lookup = named_root.as_ref();
                if reg.is_enum_base(lookup) && !reg.enum_base_has_payload(lookup) {
                    // Fieldless enum value is the integer tag
                    // (`rclass.py` getinstancerepr of a discriminant-only base).
                    return super::model::s_int();
                }
            }
        }
        // Resolve the struct-typed field to its identity-registered
        // `ClassDef` through `descs` (`intern_class_by_qualname` ->
        // `getuniqueclassdef`), the same identity path
        // `getuniqueclassdef_for_struct_root` registers it on.  Pass-1 of
        // that method has already registered every reachable struct, so this
        // returns the same `ClassDef` Rc whose `attrs` pass-2 fills in place.
        //
        // Pass-1's string parser may MISS a name this arm resolves
        // (the two walk type strings independently); queue such a
        // first-sight struct so the enclosing struct_root call's
        // pending drain projects its rows before any subject flow can
        // read the class's untyped FORCE shells.
        //
        // A struct whose template field names the split entry family
        // parametrized by its own type variables is one class per
        // instantiation (`get_ll_dict` builds one `DICT` per key/value
        // holding `Ptr(DICTENTRYARRAY)`; `bookkeeper.py`
        // `getuniqueclassdef`). Keep the substituted spelling so the
        // field resolves to that classdef. A layout-present std cell
        // (`is_std_cell_wrapper_path` and a `value` row that holds T
        // inline; MutRef intern shape) is the same: template rows name
        // `??TypeVar`, and `project_struct_rows` substitutes from the
        // suffix. Every other registered struct still interns the bare
        // template.
        let class_spelling = if stripped.contains('<')
            && !spelled_instantiation_is_template(stripped)
            && self.struct_fields.borrow().as_ref().is_some_and(|reg| {
                reg.template_holds_split_entry_family(stripped)
                    || intern_rows_declare_value_field(Some(reg), stripped)
            }) {
            std::borrow::Cow::Borrowed(stripped)
        } else {
            named_root
        };
        {
            let intern_key = self.intern_class_key(class_spelling.as_ref());
            if !self.projected_struct_rows.borrow().contains(&intern_key) {
                self.pending_struct_row_projection
                    .borrow_mut()
                    .push(intern_key);
            }
        }
        let host = self.intern_class_by_qualname(class_spelling.as_ref());
        match self.getuniqueclassdef(&host) {
            Ok(classdef) => SomeValue::Instance(super::model::SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            )),
            Err(_) => SomeValue::Impossible,
        }
    }

    /// RPython `Bookkeeper.getuniqueclassdef(cls)` (bookkeeper.py):
    ///
    /// ```python
    /// def getuniqueclassdef(self, cls):
    ///     assert not isinstance(cls, type(Exception)) or cls is type(Exception)
    ///     desc = self.getdesc(cls)
    ///     return desc.getuniqueclassdef()
    /// ```
    ///
    /// The `type(Exception)` assertion guards against PyPy's old-style
    /// exception metaclass trap; the Rust port doesn't model old-style
    /// classes so the assertion is omitted.
    pub fn getuniqueclassdef(
        self: &Rc<Self>,
        cls: &HostObject,
    ) -> Result<Rc<RefCell<ClassDef>>, AnnotatorError> {
        let entry = self.getdesc(cls)?;
        match entry {
            DescEntry::Class(cd_rc) => ClassDesc::getuniqueclassdef(&cd_rc),
            _ => Err(AnnotatorError::new(format!(
                "Bookkeeper.getuniqueclassdef({:?}): not a class",
                cls.qualname()
            ))),
        }
    }

    /// RPython `Bookkeeper.new_exception(self, exc_classes)`
    /// (bookkeeper.py).
    ///
    /// ```python
    /// def new_exception(self, exc_classes):
    ///     clsdefs = {self.getuniqueclassdef(cls) for cls in exc_classes}
    ///     return SomeException(clsdefs)
    /// ```
    pub fn new_exception(
        self: &Rc<Self>,
        exc_classes: &[HostObject],
    ) -> Result<super::model::SomeException, super::model::AnnotatorError> {
        let mut clsdefs: Vec<Rc<RefCell<ClassDef>>> = Vec::new();
        for cls in exc_classes {
            let cd = self.getuniqueclassdef(cls)?;
            clsdefs.push(cd);
        }
        Ok(super::model::SomeException::new(clsdefs))
    }

    /// RPython `Bookkeeper.pbc_call(self, pbc, args, emulated=None)`
    /// (bookkeeper.py).
    ///
    /// ```python
    /// def pbc_call(self, pbc, args, emulated=None):
    ///     if emulated is None:
    ///         whence = self.position_key
    ///         fn, block, i = self.position_key
    ///         op = block.operations[i]
    ///         s_previous_result = self.annotator.annotation(op.result)
    ///         if s_previous_result is None:
    ///             s_previous_result = s_ImpossibleValue
    ///     else:
    ///         if emulated is True:
    ///             whence = None
    ///         else:
    ///             whence = emulated
    ///         op = None
    ///         s_previous_result = s_ImpossibleValue
    ///     results = []
    ///     for desc in pbc.descriptions:
    ///         results.append(desc.pycall(whence, args, s_previous_result, op))
    ///     s_result = unionof(*results)
    ///     return s_result
    /// ```
    ///
    /// RPython `Bookkeeper.pbc_getattr(pbc, s_attr)` (bookkeeper.py).
    ///
    /// ```python
    /// def pbc_getattr(self, pbc, s_attr):
    ///     assert s_attr.is_constant()
    ///     attr = s_attr.const
    ///     descs = list(pbc.descriptions)
    ///     first = descs[0]
    ///     if len(descs) == 1:
    ///         return first.s_read_attribute(attr)
    ///     change = first.mergeattrfamilies(descs[1:], attr)
    ///     attrfamily = first.getattrfamily(attr)
    ///     position = self.position_key
    ///     attrfamily.read_locations[position] = True
    ///     actuals = []
    ///     for desc in descs:
    ///         actuals.append(desc.s_read_attribute(attr))
    ///     s_result = unionof(*actuals)
    ///     s_oldvalue = attrfamily.get_s_value(attr)
    ///     attrfamily.set_s_value(attr, unionof(s_result, s_oldvalue))
    ///     if change:
    ///         for position in attrfamily.read_locations:
    ///             self.annotator.reflowfromposition(position)
    ///     if isinstance(s_result, SomeImpossibleValue):
    ///         for desc in descs:
    ///             try:
    ///                 attrs = desc.read_attribute('_attrs_')
    ///             except AttributeError:
    ///                 continue
    ///             if isinstance(attrs, Constant):
    ///                 attrs = attrs.value
    ///             if attr in attrs:
    ///                 raise HarmlesslyBlocked("getattr on enforced attr")
    ///     return s_result
    /// ```
    pub fn pbc_getattr(
        self: &Rc<Self>,
        pbc: &SomePBC,
        s_attr: &SomeValue,
    ) -> Result<SomeValue, super::model::AnnotatorException> {
        use super::classdesc::{ClassDesc, ClassDictEntry};
        use super::description::FrozenDesc;
        use super::model::{AnnotatorException, HarmlesslyBlocked, unionof};

        // upstream: `assert s_attr.is_constant(); attr = s_attr.const`.
        let Some(attr_const) = s_attr.const_() else {
            return Err(AnnotatorError::new(format!(
                "pbc_getattr: s_attr must be constant, got {s_attr:?}"
            ))
            .into());
        };
        // bookkeeper.py `pbc_getattr(self, pbc, s_attr)` —
        // upstream `attr = s_attr.const` with no `isinstance(...,
        // str)` gate. Use [`as_text`] so both `ByteStr` and `UniStr`
        // pass through, mirroring the upstream constant-only check
        // (string equality and the s_read_attribute lookup work
        // across Python 2's bytes/unicode boundary).
        let Some(attr_name) = attr_const.as_text().map(str::to_owned) else {
            return Err(AnnotatorError::new(format!(
                "pbc_getattr: attr must be a string, got {attr_const:?}"
            ))
            .into());
        };

        // upstream: `descs = list(pbc.descriptions); first = descs[0]`.
        let descs: Vec<DescEntry> = pbc.descriptions.values().cloned().collect();
        let first = descs[0].clone();

        // upstream: `if len(descs) == 1: return first.s_read_attribute(attr)`.
        if descs.len() == 1 {
            return Ok(first.s_read_attribute(&attr_name)?);
        }

        // upstream multi-desc path — mergeattrfamilies + getattrfamily +
        // attrfamily bookkeeping. Dispatch by Desc kind, since ClassDesc
        // and FrozenDesc each own their own UnionFind (bookkeeper.py:62-63).
        let (change, pbc_family) = match &first {
            DescEntry::Class(first_cd) => {
                let others_cd: Vec<Rc<RefCell<ClassDesc>>> =
                    descs[1..].iter().filter_map(|d| d.as_class()).collect();
                let change = ClassDesc::mergeattrfamilies(first_cd, &others_cd, &attr_name);
                let family = ClassDesc::getattrfamily(first_cd, &attr_name).ok_or_else(|| {
                    AnnotatorError::new(
                        "pbc_getattr: ClassDesc.getattrfamily unavailable (bookkeeper dropped)",
                    )
                })?;
                (change, PbcAttrFamily::Class(family))
            }
            DescEntry::Frozen(first_fd) => {
                let others_refs: Vec<Rc<RefCell<FrozenDesc>>> =
                    descs[1..].iter().filter_map(|d| d.as_frozen()).collect();
                let borrows: Vec<_> = others_refs.iter().map(|rc| rc.borrow()).collect();
                let others_ptrs: Vec<&FrozenDesc> = borrows.iter().map(|b| &**b).collect();
                let change = first_fd.borrow().mergeattrfamilies(&others_ptrs)?;
                let family = first_fd.borrow().getattrfamily()?;
                (change, PbcAttrFamily::Frozen(family))
            }
            _ => {
                return Err(AnnotatorError::new(format!(
                    "pbc_getattr: multi-desc PBC of kind {:?} has no attrfamily support",
                    first.kind()
                ))
                .into());
            }
        };

        // upstream: `position = self.position_key;
        //            attrfamily.read_locations[position] = True`.
        if let Some(pos) = self.position_key.borrow().clone() {
            pbc_family.add_read_location(pos);
        }

        // upstream: `actuals = [desc.s_read_attribute(attr) for desc in descs]
        //            s_result = unionof(*actuals)`.
        let mut actuals: Vec<SomeValue> = Vec::with_capacity(descs.len());
        for d in &descs {
            actuals.push(d.s_read_attribute(&attr_name)?);
        }
        let s_result = unionof(actuals.iter())
            .map_err(|e| AnnotatorError::new(format!("pbc_getattr unionof failed: {e:?}")))?;

        // upstream: `s_oldvalue = attrfamily.get_s_value(attr);
        //            attrfamily.set_s_value(attr, unionof(s_result, s_oldvalue))`.
        let s_old = pbc_family.get_s_value(&attr_name);
        let merged = unionof([&s_result, &s_old])
            .map_err(|e| AnnotatorError::new(format!("pbc_getattr merge unionof failed: {e:?}")))?;
        pbc_family.set_s_value(&attr_name, merged);

        // upstream: `if change: for position in read_locations: reflowfromposition`.
        if change {
            let positions = pbc_family.read_locations();
            if let Some(ann) = self.annotator.borrow().upgrade() {
                for pos in positions {
                    REFLOW_FROM_PBC.fetch_add(1, Ordering::Relaxed);
                    ann.reflowfromposition(&pos);
                }
            }
        }

        // upstream: HarmlesslyBlocked when s_result is Impossible and
        // attr is in some desc's enforced `_attrs_` set.
        if matches!(s_result, SomeValue::Impossible) {
            for d in &descs {
                let Some(cdesc) = d.as_class() else {
                    continue;
                };
                let attrs_entry = ClassDesc::read_attribute(&cdesc, "_attrs_");
                let Some(ClassDictEntry::Constant(c)) = attrs_entry else {
                    continue;
                };
                let contains = match &c.value {
                    // upstream `_attrs_` is typically a tuple of strings.
                    ConstValue::Tuple(vs) => {
                        vs.iter().any(|v| v.as_text() == Some(attr_name.as_str()))
                    }
                    ConstValue::List(vs) => {
                        vs.iter().any(|v| v.as_text() == Some(attr_name.as_str()))
                    }
                    _ => false,
                };
                if contains {
                    return Err(AnnotatorException::Harmless(HarmlesslyBlocked));
                }
            }
        }

        Ok(s_result)
    }

    /// Python's three-state `emulated` parameter (`None` / `True` /
    /// `<position_key>`) maps onto [`PbcCallEmulated`] in Rust.
    pub(crate) fn pbc_call(
        self: &Rc<Self>,
        pbc: &SomePBC,
        args: &super::argument::ArgumentsForTranslation,
        emulated: PbcCallEmulated,
    ) -> Result<SomeValue, AnnotatorError> {
        use super::model::s_impossible_value;
        // upstream bookkeeper.py:516-531 — 3-way branch on `emulated`.
        let (whence, op_key, s_previous_result) = match &emulated {
            PbcCallEmulated::None => {
                // upstream: `whence = self.position_key;
                //            op = block.operations[i];
                //            s_previous_result = annotation(op.result)
                //                                 or s_ImpossibleValue`.
                let pk = self.current_position_key();
                let whence: Option<(
                    crate::flowspace::model::GraphRef,
                    crate::flowspace::model::BlockRef,
                    usize,
                )> = pk.as_ref().and_then(|p| match (p.graph(), p.block()) {
                    (Some(g), Some(b)) => Some((g, b, p.op_index)),
                    _ => None,
                });
                let s_prev = if let Some(pk_ref) = pk.as_ref() {
                    if let (Some(block), Some(ann)) =
                        (pk_ref.block(), self.annotator.borrow().upgrade())
                    {
                        let i = pk_ref.op_index;
                        let block_borrow = block.borrow();
                        if i < block_borrow.operations.len() {
                            let result_var = block_borrow.operations[i].result.clone();
                            ann.annotation(&result_var)
                                .unwrap_or_else(s_impossible_value)
                        } else {
                            s_impossible_value()
                        }
                    } else {
                        s_impossible_value()
                    }
                } else {
                    s_impossible_value()
                };
                (whence, pk, s_prev)
            }
            PbcCallEmulated::True => {
                // upstream: `whence = None; op = None;
                //            s_previous_result = s_ImpossibleValue`.
                (None, None, s_impossible_value())
            }
            PbcCallEmulated::Callback(callback) => {
                // upstream: `whence = emulated; op = None;
                //            s_previous_result = s_ImpossibleValue`.
                let whence = match (callback.graph(), callback.block()) {
                    (Some(g), Some(b)) => Some((g, b, callback.op_index)),
                    _ => None,
                };
                (whence, None, s_impossible_value())
            }
        };

        // upstream: `for desc in pbc.descriptions:
        //             results.append(desc.pycall(whence, args, s_previous_result, op))`.
        let mut results: Vec<SomeValue> = Vec::with_capacity(pbc.descriptions.len());
        for entry in pbc.descriptions.values() {
            let r = match entry {
                // upstream `desc.pycall` virtual dispatch: a memo desc
                // runs `MemoDesc.pycall` (union-of-results annotation, or
                // the dispatch graph's return var); a plain function runs
                // `FunctionDesc.pycall`.
                super::description::DescEntry::Func(fe) => {
                    if let Some(md) = fe.as_memo() {
                        md.borrow().pycall(
                            whence.clone(),
                            args,
                            &s_previous_result,
                            op_key.clone(),
                        )?
                    } else {
                        fe.func().borrow().pycall(
                            whence.clone(),
                            args,
                            &s_previous_result,
                            op_key.clone(),
                        )?
                    }
                }
                super::description::DescEntry::Method(md) => {
                    md.borrow()
                        .pycall(whence.clone(), args, &s_previous_result, op_key.clone())?
                }
                super::description::DescEntry::MethodOfFrozen(mfd) => {
                    mfd.borrow()
                        .pycall(whence.clone(), args, &s_previous_result, op_key.clone())?
                }
                super::description::DescEntry::Class(cd) => super::classdesc::ClassDesc::pycall(
                    cd,
                    whence.clone(),
                    args,
                    &s_previous_result,
                    op_key.clone(),
                )?,
                super::description::DescEntry::Frozen(_) => {
                    return Err(AnnotatorError::new("pbc_call: FrozenDesc is not callable"));
                }
            };
            results.push(r);
        }
        // upstream: `s_result = unionof(*results)`.
        super::model::unionof(results.iter())
            .map_err(|e| AnnotatorError::new(format!("pbc_call unionof: {}", e)))
    }

    /// rlib/jit.py:903-914 — fold `kwds_s` into
    /// [`Self::_jit_annotation_cache`] under `driver`, unioning
    /// against any previous annotation seen for the same kwarg key.
    ///
    /// Upstream:
    ///
    /// ```python
    /// for key, s_value in kwds_s.items():
    ///     s_previous = cache.get(key, annmodel.s_ImpossibleValue)
    ///     s_value = annmodel.unionof(s_previous, s_value)
    ///     cache[key] = s_value
    /// ```
    ///
    /// `kwds_s` keys carry the upstream `'s_'` prefix (rlib/jit.py:895
    /// `expected = ['s_' + name for name in ...]`), so callers must
    /// preserve the prefix to keep the cache shape line-by-line with
    /// upstream.
    pub fn union_jit_annotation_kwds(
        self: &Rc<Self>,
        driver: &HostObject,
        kwds_s: &HashMap<String, Option<SomeValue>>,
    ) -> Result<(), AnnotatorError> {
        let mut cache_outer = self._jit_annotation_cache.borrow_mut();
        let cache = cache_outer.entry(driver.clone()).or_default();
        for (key, s_value) in kwds_s {
            // upstream `bookkeeper.py union_jit_annotation_kwds` iterates
            // `kwds_s.items()` and `union`s each `s_value` into the cache.
            // A `None` value (unbound annotation, mirroring
            // `annotator.annotation(v) is None`) contributes nothing to
            // the union — preserve the previous cache entry verbatim
            // instead of widening it through `union(prev, None)`.
            let Some(s_value) = s_value else { continue };
            let s_previous = cache.remove(key).unwrap_or_else(s_impossible_value);
            let s_unioned = union(&s_previous, s_value).map_err(|e| {
                AnnotatorError::new(format!(
                    "_jit_annotation_cache union for key {key:?}: {e:?}"
                ))
            })?;
            cache.insert(key.clone(), s_unioned);
        }
        Ok(())
    }

    /// RPython `Bookkeeper.emulate_pbc_call(self, unique_key, pbc,
    /// args_s, replace=[], callback=None)` (bookkeeper.py).
    ///
    /// ```python
    /// def emulate_pbc_call(self, unique_key, pbc, args_s,
    ///                      replace=[], callback=None):
    ///     with self.at_position(None):
    ///         emulated_pbc_calls = self.emulated_pbc_calls
    ///         prev = [unique_key]
    ///         prev.extend(replace)
    ///         for other_key in prev:
    ///             if other_key in emulated_pbc_calls:
    ///                 del emulated_pbc_calls[other_key]
    ///         emulated_pbc_calls[unique_key] = pbc, args_s
    ///
    ///         args = simple_args(args_s)
    ///         if callback is None:
    ///             emulated = True
    ///         else:
    ///             emulated = callback
    ///         return self.pbc_call(pbc, args, emulated=emulated)
    /// ```
    pub(crate) fn emulate_pbc_call(
        self: &Rc<Self>,
        unique_key: EmulatedPbcCallKey,
        pbc: &SomeValue,
        args_s: &[SomeValue],
        replace: &[EmulatedPbcCallKey],
        callback: Option<PositionKey>,
    ) -> Result<SomeValue, AnnotatorError> {
        let SomeValue::PBC(pbc) = pbc else {
            return Err(AnnotatorError::new(format!(
                "Bookkeeper.emulate_pbc_call expects SomePBC, got {pbc:?}"
            )));
        };
        // upstream: `with self.at_position(None):`
        let _guard = self.at_position(None);
        {
            let mut emulated_map = self.emulated_pbc_calls.borrow_mut();
            // upstream: `prev = [unique_key]; prev.extend(replace);
            //            for other_key in prev:
            //                if other_key in emulated_pbc_calls:
            //                    del emulated_pbc_calls[other_key]`.
            // `shift_remove`, not `remove`/`swap_remove`: preserve the
            // insertion order of the surviving entries so the fixpoint
            // `values()` walk stays deterministic.
            emulated_map.shift_remove(&unique_key);
            for key in replace {
                emulated_map.shift_remove(key);
            }
            // upstream: `emulated_pbc_calls[unique_key] = pbc, args_s`.
            emulated_map.insert(unique_key, (pbc.clone(), args_s.to_vec()));
        }
        // upstream: `args = simple_args(args_s)`.
        let args = simple_args(args_s.to_vec());
        // upstream: `emulated = True if callback is None else callback`.
        let emulated = match callback {
            None => PbcCallEmulated::True,
            Some(cb) => PbcCallEmulated::Callback(cb),
        };
        // upstream: `return self.pbc_call(pbc, args, emulated=emulated)`.
        self.pbc_call(pbc, &args, emulated)
    }

    /// RPython `Bookkeeper.immutablevalue(x)` (bookkeeper.py).
    ///
    /// "The most precise SomeValue instance that contains the
    /// immutable value x."
    ///
    fn immutable_list_with_key(
        self: &Rc<Self>,
        key: Option<&Constant>,
        x: &ConstValue,
        items: &[ConstValue],
    ) -> Result<SomeValue, AnnotatorError> {
        // `bookkeeper.py Bookkeeper.immutablevalue` list arm:
        // `key = Constant(x)` then `immutable_cache[key]`. Unhashable
        // lists key by `id(x)` (`uid.py Hashable`); the Arc allocation
        // is that list object.
        let cache_key = prebuilt_dict_cache_key(x);
        if let Some(cache_key) = &cache_key
            && let Some(hit) = self.immutable_cache.borrow().get(cache_key).cloned()
        {
            return Ok(hit);
        }
        let listdef = ListDef::new(Some(self.clone()), SomeValue::Impossible, false, false);
        let mut result = SomeList::new(listdef.clone());
        if let Some(cache_key) = &cache_key {
            self.immutable_cache
                .borrow_mut()
                .insert(cache_key.clone(), SomeValue::List(result.clone()));
        }
        for e in items {
            let s_e = self.immutablevalue(e)?;
            listdef
                .generalize(&s_e)
                .map_err(|e| AnnotatorError::new(e.msg))?;
        }
        result.base.const_box = Some(key.cloned().unwrap_or_else(|| Constant::new(x.clone())));
        if let Some(cache_key) = cache_key {
            self.immutable_cache
                .borrow_mut()
                .insert(cache_key, SomeValue::List(result.clone()));
        }
        Ok(SomeValue::List(result))
    }

    /// RPython `Bookkeeper.immutablevalue` dict arm (`bookkeeper.py`):
    /// `tp is dict or tp is r_dict or tp is OrderedDict or tp is r_ordereddict`.
    fn immutable_dict_with_key(
        self: &Rc<Self>,
        key: Option<&Constant>,
        x: &ConstValue,
    ) -> Result<SomeValue, AnnotatorError> {
        let cache_key = prebuilt_dict_cache_key(x);
        if let Some(cache_key) = &cache_key
            && let Some(hit) = self.immutable_cache.borrow().get(cache_key).cloned()
        {
            return Ok(hit);
        }
        // `if tp is OrderedDict or tp is r_ordereddict: cls = SomeOrderedDict
        //  else: cls = SomeDict`. `SomeDict = SomeOrderedDict` (`model.py`).
        let is_ordered = is_prebuilt_ordered_dict_tp(x);
        let is_r_dict = is_prebuilt_r_dict_tp(x);
        let dictdef = DictDef::new(
            Some(self.clone()),
            SomeValue::Impossible,
            SomeValue::Impossible,
            is_r_dict,
            false,
            false,
        );
        let mut result = if is_ordered {
            SomeOrderedDict::new(dictdef.clone())
        } else {
            SomeDict::new(dictdef.clone())
        };
        if let Some(cache_key) = &cache_key {
            self.immutable_cache
                .borrow_mut()
                .insert(cache_key.clone(), SomeValue::Dict(result.clone()));
        }
        if is_r_dict {
            let obj = match x {
                ConstValue::HostObject(obj) => obj,
                other => {
                    return Err(AnnotatorError::new(format!(
                        "Bookkeeper.immutablevalue(r_dict): expected host instance, got {other:?}"
                    )));
                }
            };
            let key_eq = host_instance_attr(obj, "key_eq")?;
            let key_hash = host_instance_attr(obj, "key_hash")?;
            let s_eqfn = self.immutablevalue(&key_eq)?;
            let s_hashfn = self.immutablevalue(&key_hash)?;
            DictKey::update_rdict_annotations(&dictdef.dictkey_rc(), s_eqfn, s_hashfn)
                .map_err(|e| AnnotatorError::new(e.msg))?;
        }
        let mut seen_elements = 0usize;
        while seen_elements != prebuilt_dict_len(x)? {
            let items = prebuilt_dict_items(x)?;
            for (ek, ev) in &items {
                let s_k = self.immutablevalue(ek)?;
                let s_v = self.immutablevalue(ev)?;
                dictdef
                    .generalize_key(&s_k)
                    .map_err(|e| AnnotatorError::new(e.msg))?;
                dictdef
                    .generalize_value(&s_v)
                    .map_err(|e| AnnotatorError::new(e.msg))?;
            }
            seen_elements = items.len();
            // if the dictionary grew during the iteration, start over
        }
        result.base.const_box = Some(key.cloned().unwrap_or_else(|| Constant::new(x.clone())));
        if let Some(cache_key) = cache_key {
            self.immutable_cache
                .borrow_mut()
                .insert(cache_key, SomeValue::Dict(result.clone()));
        }
        Ok(SomeValue::Dict(result))
    }

    /// RPython `Bookkeeper.immutablevalue(Constant(x))` for callers that
    /// still have the original `Constant` object. List/dict branches
    /// key the cache by `id(x)` (`uid.py Hashable`) and store that
    /// wrapper on `const_box`.
    pub fn immutableconstant(self: &Rc<Self>, c: &Constant) -> Result<SomeValue, AnnotatorError> {
        match &c.value {
            ConstValue::List(items) => {
                self.immutable_list_with_key(Some(c), &c.value, items.as_slice())
            }
            ConstValue::Dict(_) => self.immutable_dict_with_key(Some(c), &c.value),
            // Legacy `ConstUInt` stored as `ConstValue::Int` with
            // `concretetype = Unsigned`. Prefer `ConstValue::UInt`; this
            // arm still annotates leftover Int+Unsigned stamps as
            // `SomeInteger(unsigned=True)` (`bookkeeper.immutablevalue`
            // for an `r_uint`).
            ConstValue::Int(i)
                if matches!(
                    c.concretetype,
                    Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Unsigned)
                        | Some(
                            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::UnsignedLongLong
                        )
                ) =>
            {
                let mut s = SomeInteger::new(true, true);
                s.base.const_box = Some(Constant::with_concretetype(
                    ConstValue::UInt(*i as u64),
                    crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Unsigned,
                ));
                Ok(SomeValue::Integer(s))
            }
            _ => self.immutablevalue(&c.value),
        }
    }

    /// Input is a flowspace [`ConstValue`] — the Rust-side counterpart
    /// to upstream's Python constant. Primitive branches (bool / int /
    /// float / str / char / unicode / bytearray / tuple / None) are
    /// ported line-by-line. Callers that still have the original
    /// [`Constant`] object should use [`Self::immutableconstant`] so
    /// list/dict branches can store that wrapper on `const_box`.
    ///
    /// The function / class / bound-method / weakref / frozen-PBC /
    /// property / instance branches (bookkeeper.py:218-348) route
    /// through [`Self::immutablevalue_hostobject`]. The `_ptr`
    /// extregistry branch (bookkeeper.py:312-314 via lltype.py:_ptrEntry)
    /// routes through `translator/rtyper/extregistry.rs`.
    pub fn immutablevalue(self: &Rc<Self>, x: &ConstValue) -> Result<SomeValue, AnnotatorError> {
        match x {
            ConstValue::Bool(b) => {
                let mut s = SomeBool::new();
                s.base.const_box = Some(Constant::new(ConstValue::Bool(*b)));
                Ok(SomeValue::Bool(s))
            }
            ConstValue::Int(i) => {
                // upstream: `result = SomeInteger(nonneg = x>=0)`.
                let mut s = SomeInteger::new(*i >= 0, false);
                s.base.const_box = Some(Constant::new(ConstValue::Int(*i)));
                Ok(SomeValue::Integer(s))
            }
            ConstValue::UInt(i) => {
                // `rarithmetic.build_int` `ForValuesEntry.compute_annotation`:
                // `SomeInteger(knowntype=r_uint)`. `bookkeeper.immutablevalue`
                // reaches that via `extregistry` on the `r_uint` instance.
                let mut s = SomeInteger::new(true, true);
                s.base.const_box = Some(Constant::new(ConstValue::UInt(*i)));
                Ok(SomeValue::Integer(s))
            }
            ConstValue::Int128(i) => {
                let mut s = SomeInteger::new_with_knowntype(
                    *i >= 0,
                    crate::annotator::model::KnownType::LongLongLong,
                );
                s.base.const_box = Some(Constant::new(ConstValue::Int128(*i)));
                Ok(SomeValue::Integer(s))
            }
            ConstValue::UInt128(i) => {
                let mut s = SomeInteger::new_with_knowntype(
                    true,
                    crate::annotator::model::KnownType::ULongLongLong,
                );
                s.base.const_box = Some(Constant::new(ConstValue::UInt128(*i)));
                Ok(SomeValue::Integer(s))
            }
            ConstValue::Long(i) => {
                // `Bookkeeper.immutablevalue` `tp is long`: a value
                // outside `[-sys.maxint-1, sys.maxint]` raises
                // `ValueError("seeing a prebuilt long (value %s)" % hex(x))`.
                // `ConstValue::Long` is that case by construction.
                Err(AnnotatorError::new(format!(
                    "seeing a prebuilt long (value {})",
                    python_hex_long(i)
                )))
            }
            ConstValue::RInt(_, _, _) => {
                // `immutablevalue` consults `extregistry.is_registered(x)`
                // (`bookkeeper.py`); `ForValuesEntry.compute_annotation`
                // (`build_int`) returns `SomeInteger(knowntype=int_type)`.
                assert!(
                    crate::translator::rtyper::extregistry::is_registered(x),
                    "Bookkeeper.immutablevalue(RInt): ForValuesEntry must be registered"
                );
                let entry = crate::translator::rtyper::extregistry::lookup(x).expect(
                    "Bookkeeper.immutablevalue(RInt): extregistry.lookup must succeed after \
                     is_registered",
                );
                let mut result = entry.compute_annotation_bk(self)?;
                result.set_const_box(Constant::new(x.clone()));
                Ok(result)
            }
            ConstValue::Float(_) => {
                let mut s = SomeFloat::new();
                s.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::Float(s))
            }
            ConstValue::SingleFloat(_) => {
                let mut s = SomeSingleFloat::new();
                s.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::SingleFloat(s))
            }
            ConstValue::LongFloat(_) => {
                let mut s = SomeLongFloat::new();
                s.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::LongFloat(s))
            }
            ConstValue::ByteStr(s) => {
                let no_nul = !s.contains(&0);
                let result = if s.len() == 1 {
                    // upstream: `result = SomeChar(no_nul=no_nul)`.
                    let mut ch = SomeChar::new(no_nul);
                    ch.inner.base.const_box = Some(Constant::new(x.clone()));
                    SomeValue::Char(ch)
                } else {
                    // upstream: `result = SomeString(no_nul=no_nul)`.
                    let mut st = SomeString::new(false, no_nul);
                    st.inner.base.const_box = Some(Constant::new(x.clone()));
                    SomeValue::String(st)
                };
                Ok(result)
            }
            ConstValue::UniStr(s) => {
                let no_nul = !s.contains('\x00');
                let result = if s.chars().count() == 1 {
                    let mut ch = SomeUnicodeCodePoint::new(no_nul);
                    ch.inner.base.const_box = Some(Constant::new(x.clone()));
                    SomeValue::UnicodeCodePoint(ch)
                } else {
                    let mut st = SomeUnicodeString::new(false, no_nul);
                    st.inner.base.const_box = Some(Constant::new(x.clone()));
                    SomeValue::UnicodeString(st)
                };
                Ok(result)
            }
            ConstValue::UniChar(cp) => {
                let no_nul = *cp != 0;
                let mut ch = SomeUnicodeCodePoint::new(no_nul);
                ch.inner.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::UnicodeCodePoint(ch))
            }
            ConstValue::None => Ok(s_none()),
            ConstValue::Tuple(items) => {
                let items_s = items
                    .iter()
                    .map(|v| self.immutablevalue(v))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(SomeValue::Tuple(SomeTuple::new(items_s)))
            }
            ConstValue::List(items) => self.immutable_list_with_key(None, x, items.as_slice()),
            ConstValue::Dict(_) => self.immutable_dict_with_key(None, x),
            ConstValue::HostObject(obj) => self.immutablevalue_hostobject(obj, x),
            ConstValue::Function(_) => {
                // Same `descs` cache as `getdesc_for_const` (`bookkeeper.py`
                // `getdesc`): one `GraphFunc.id` → one FunctionDesc. Minting
                // a HostObject here would allocate a second desc.
                let entry = self.getdesc_for_const(x)?;
                Ok(SomeValue::PBC(SomePBC::new(vec![entry], false)))
            }
            ConstValue::LLPtr(llptr) => {
                // bookkeeper.py `immutablevalue`: `callable(x)` →
                // `SomePBC([self.getdesc(x)])`. A FunDecl constant of a
                // harvested family member is that function object
                // (`CallControl.fnptr_field_family_impls`).
                if let Some(host) = self.fnptr_family_member_host(llptr)
                    && let Ok(desc) = self.getdesc(&host)
                {
                    let mut pbc = SomePBC::new(vec![desc], false);
                    pbc.base.const_box = Some(Constant::new(x.clone()));
                    return Ok(SomeValue::PBC(pbc));
                }
                assert!(crate::translator::rtyper::extregistry::is_registered(x));
                let entry = crate::translator::rtyper::extregistry::lookup(x).expect(
                    "Bookkeeper.immutablevalue(LLPtr): extregistry.lookup must succeed after \
                     is_registered",
                );
                let mut result = entry.compute_annotation_bk(self)?;
                // bookkeeper.py:350 — after the extregistry branch,
                // upstream falls through to the common `result.const = x`.
                // Keep that const_box on the SomePtr itself; otherwise
                // SomePtr.bool/is_immutable_constant diverge from RPython.
                match &mut result {
                    SomeValue::Ptr(ptr) => {
                        ptr.base.const_box = Some(Constant::new(x.clone()));
                    }
                    other => panic!(
                        "Bookkeeper.immutablevalue(LLPtr): _ptrEntry must return SomePtr, got {other:?}"
                    ),
                }
                Ok(result)
            }
            ConstValue::AddressOffset(_) | ConstValue::AddressAsInt(_) => {
                // AddressOffset.annotation() / AddressAsInt.annotation()
                // return SomeInteger().
                let mut s = SomeInteger::new(false, false);
                s.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::Integer(s))
            }
            ConstValue::InheritanceId { .. } | ConstValue::Vtable { .. } => {
                // A symbolic inheritance id is a Signed integer marker.
                // A vtable word is `inputconst(CLASSTYPE, getvtable())`.
                let mut s = SomeInteger::new(false, false);
                s.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::Integer(s))
            }
            ConstValue::LLAddress(_) => {
                // `isinstance(x, llmemory.fakeaddress)` arm of
                // `bookkeeper.py immutablevalue` — a prebuilt address
                // constant annotates as `SomeAddress()`; the const_box
                // keeps the concrete address so `is_null_address` and
                // constant folding can read it back.
                let mut s = super::model::SomeAddress::new();
                s.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::Address(s))
            }
            ConstValue::Repr(_) => {
                // `Repr._freeze_` returns true, so this is the `_freeze_`
                // arm: `SomePBC([getdesc(x)])` (bookkeeper.py
                // immutablevalue). getdesc caches one FrozenDesc per
                // object; Repr identity is the carrier's Arc data pointer.
                let entry = self.getdesc_for_const(x)?;
                Ok(SomeValue::PBC(SomePBC::new(vec![entry], false)))
            }
            ConstValue::LowLevelType(_) => {
                // `LowLevelType._freeze_()` (`lltype.py`). `ann_cast_int_to_ptr`
                // reads `PtrT.const` (`lltype.py`). SomeType so `is_constant()`
                // holds and `getrepr` is `get_type_repr` (`rclass.py`).
                let mut s = SomeType::new();
                s.base.const_box = Some(Constant::new(x.clone()));
                Ok(SomeValue::Type(s))
            }
            ConstValue::Code(_)
            | ConstValue::Graphs(_)
            | ConstValue::SpecTag(_)
            | ConstValue::Atom(_)
            | ConstValue::Placeholder
            | ConstValue::Opaque(_) => {
                // Code / Graphs / SpecTag / Atom / Placeholder / Opaque
                // cover internal flowspace / host-carrier values that
                // upstream never feeds into immutablevalue. Keep the
                // fail-fast stub so any unexpected call-site surfaces
                // a clear error rather than silent stub-SomePBC.
                Err(AnnotatorError::new(format!(
                    "Bookkeeper.immutablevalue({x:?}): internal ConstValue variant \
                     has no upstream immutablevalue branch"
                )))
            }
            ConstValue::Desc(d) => {
                // `bookkeeper.py` `immutablevalue` user-instance arm.
                let host = desc_as_host_instance(&d.as_desc());
                self.immutablevalue_hostobject(&host, x)
            }
        }
    }

    /// Narrow dispatch for the `ConstValue::HostObject` arm of
    /// [`Self::immutablevalue`]. Mirrors upstream
    /// `bookkeeper.py` — builtin-analyser / callable / class /
    /// frozen fallbacks.
    ///
    /// The user-function and class branches now route through
    /// [`Self::getdesc`], which produces the real
    /// [`DescEntry::Function`] / [`DescEntry::Class`] wrapping the
    /// shared `Rc<RefCell<…>>` instance from `self.descs`. The
    /// resulting [`SomePBC`] has `descriptions` populated with actual
    /// Desc objects (fix for reviewer pre-existing #1: SomePBC
    /// descriptions were just `kind+name` stubs).
    fn immutablevalue_hostobject(
        self: &Rc<Self>,
        obj: &HostObject,
        raw: &ConstValue,
    ) -> Result<SomeValue, AnnotatorError> {
        // `bookkeeper.py immutablevalue`: `tp is dict or tp is r_dict or
        // tp is OrderedDict or tp is r_ordereddict` sits immediately
        // before the weakref arm. The host-instance half of that
        // exact-type gate is [`is_prebuilt_dict_host_instance`].
        if is_prebuilt_dict_host_instance(obj) {
            return self.immutable_dict_with_key(None, raw);
        }
        // upstream bookkeeper.py — `tp is weakref.ReferenceType`:
        //   x1 = x()
        //   if x1 is None:
        //       result = SomeWeakRef(None)    # dead weakref
        //   else:
        //       s1 = self.immutablevalue(x1)
        //       assert isinstance(s1, SomeInstance)
        //       result = SomeWeakRef(s1.classdef)
        //
        // Upstream checks this FIRST (right after the dict cache
        // path), before property/callable/class — weakref objects
        // are themselves callable, so the order matters on upstream.
        // `HostObjectKind` variants are disjoint in the Rust port,
        // so the branches below are observationally order-
        // independent; the sequence here mirrors upstream anyway.
        if obj.is_weakref() {
            let mut wr = match obj.weakref_referent().flatten() {
                // dead weakref.
                None => super::model::SomeWeakRef::new(None),
                Some(referent) => {
                    let s1 = self.immutablevalue(&ConstValue::HostObject(referent.clone()))?;
                    let SomeValue::Instance(inst) = s1 else {
                        return Err(AnnotatorError::new(format!(
                            "Bookkeeper.immutablevalue(weakref): target {referent:?} does not \
                             annotate as SomeInstance (upstream asserts isinstance(s1, SomeInstance))"
                        )));
                    };
                    super::model::SomeWeakRef::new(inst.classdef.clone())
                }
            };
            wr.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::WeakRef(wr));
        }
        // upstream bookkeeper.py:307-308 — `elif tp is property: return SomeProperty(x)`.
        if obj.is_property() {
            return Ok(SomeValue::Property(super::model::SomeProperty::new(obj)));
        }
        // upstream bookkeeper.py — `elif ishashable(x) and x
        // in BUILTIN_ANALYZERS: result = SomeBuiltin(...)`.
        if ishashable(obj) && super::builtin::is_registered(obj.qualname()) {
            let module_name = match crate::flowspace::model::host_getattr(obj, "__module__") {
                Ok(value) => value.into_text().unwrap_or_else(|| "unknown".to_string()),
                Err(crate::flowspace::model::HostGetAttrError::Missing) => "unknown".to_string(),
                Err(crate::flowspace::model::HostGetAttrError::Unsupported) => {
                    return Err(AnnotatorError::new(format!(
                        "Bookkeeper.immutablevalue(SomeBuiltin): getattr({:?}, '__module__') unsupported",
                        obj.qualname()
                    )));
                }
            };
            let name = match crate::flowspace::model::host_getattr(obj, "__name__") {
                Ok(value) => value.as_text().map(str::to_owned).ok_or_else(|| {
                    AnnotatorError::new(format!(
                        "Bookkeeper.immutablevalue(SomeBuiltin): {:?}.__name__ is not a string: {value:?}",
                        obj.qualname()
                    ))
                })?,
                Err(err) => {
                    return Err(AnnotatorError::new(format!(
                        "Bookkeeper.immutablevalue(SomeBuiltin): getattr({:?}, '__name__') failed: {err:?}",
                        obj.qualname()
                    )));
                }
            };
            let mut sb = SomeBuiltin::new(
                obj.qualname().to_string(),
                None,
                Some(format!("{module_name}.{name}")),
            );
            sb.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::Builtin(sb));
        }
        // upstream bookkeeper.py:312-314:
        //
        //     elif extregistry.is_registered(x):
        //         entry = extregistry.lookup(x)
        //         result = entry.compute_annotation_bk(self)
        //
        // The HostObject side of the value-level registry currently has
        // no entries (see [`extregistry::is_registered`] doc) — adding
        // one means extending the match arm there, the call below
        // automatically picks it up. Until then this branch declines
        // and falls through to the is_class / is_user_function / etc.
        // checks just like upstream's `elif extregistry.is_registered`
        // declines when `x` is not registered.
        let host_const = ConstValue::HostObject(obj.clone());
        if crate::translator::rtyper::extregistry::is_registered(&host_const) {
            let entry = crate::translator::rtyper::extregistry::lookup(&host_const).expect(
                "Bookkeeper.immutablevalue_hostobject: extregistry.lookup must succeed after \
                 is_registered",
            );
            let mut result = entry.compute_annotation_bk(self)?;
            // upstream bookkeeper.py:347 — `try: result.const = x;
            // except AttributeError: pass`. SomeValue::set_const_box
            // mirrors the swallow contract.
            result.set_const_box(Constant::new(raw.clone()));
            return Ok(result);
        }
        // upstream bookkeeper.py:315-316 — `elif tp is type: result =
        // SomeConstantType(x, self)`. Implemented as a constant
        // SomePBC over the real [`ClassDesc`] returned by [`Self::getdesc`].
        if obj.is_class() {
            let entry = self.getdesc(obj)?;
            let mut pbc = SomePBC::new(vec![entry], false);
            pbc.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::PBC(pbc));
        }
        // upstream bookkeeper.py — `elif callable(x):` splits
        // into im_self/__self__ bound-method routing (→ find_method on
        // s_self) and the plain-callable fallback (→
        // SomePBC([getdesc(x)])). The Rust port encodes these as two
        // disjoint `HostObjectKind` variants that appear in the same
        // position as upstream's single `callable(x)` branch.
        if obj.is_bound_method() {
            let self_obj = obj.bound_method_self().ok_or_else(|| {
                AnnotatorError::new("Bookkeeper.immutablevalue(bound method): missing __self__")
            })?;
            let s_self = self.immutablevalue(&ConstValue::HostObject(self_obj.clone()))?;
            if let Some(name) = obj.bound_method_name()
                && let Some(result) = s_self.find_method(name)
            {
                return Ok(result);
            }
            let entry = self.getdesc(obj)?;
            let mut pbc = SomePBC::new(vec![entry], false);
            pbc.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::PBC(pbc));
        }
        if obj.is_user_function() {
            let entry = self.getdesc(obj)?;
            let mut pbc = SomePBC::new(vec![entry], false);
            // Keep explicit const_box for parity with upstream
            // `self.const = x` (bookkeeper.py's SomePBC callers pin
            // const with the raw HostObject); SomePBC::new's single-
            // desc hack already sets this to an equivalent value but
            // we retain the write for clarity when `raw != pyobj`.
            pbc.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::PBC(pbc));
        }
        // Fallback `callable(x)` arm for `BuiltinCallable` HostObjects
        // whose qualname is not registered in `BUILTIN_ANALYZERS`
        // (e.g. the bare `std.ptr.eq` / `std.mem.align_of` /
        // `std.alloc.dealloc` host stubs published by
        // `HostEnv::bootstrap`).  Mirrors upstream `bookkeeper.py`
        // `elif callable(x): result = SomePBC([self.getdesc(x)])`:
        // PyPy doesn't distinguish "analyzer-backed builtin" from
        // "bare-stub callable" at the immutablevalue boundary — both
        // route through the same `callable(x)` arm.  Pyre splits the
        // registered-analyzer path (returns `SomeBuiltin` with an
        // analyzer ref) from the unregistered fallback (returns
        // `SomeBuiltin` with `analyzer = None`), so a call-site
        // dispatch on this `SomeBuiltin` still fails loud when the
        // analyser is genuinely missing — but `immutablevalue` itself
        // succeeds, matching upstream's "annotate first, fail at the
        // call site only" lifecycle.
        if obj.is_builtin_callable() {
            let qualname = obj.qualname().to_string();
            let mut sb = SomeBuiltin::new(qualname.clone(), None, Some(qualname));
            sb.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::Builtin(sb));
        }
        // upstream bookkeeper.py:332-338 — `elif hasattr(x, '_freeze_'):
        // assert x._freeze_() is True; result = SomePBC([getdesc(x)])`.
        // Check BEFORE the instance branch so any HostObject carrying
        // a `_freeze_` member routes to the frozen-PBC path regardless
        // of its kind (Instance / Module / Opaque all surface their
        // attribute dict the same way).
        if call_freeze_method(obj)? {
            let entry = self.getdesc(obj)?;
            let mut pbc = SomePBC::new(vec![entry], false);
            pbc.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::PBC(pbc));
        }
        // upstream bookkeeper.py:339-345 — `hasattr(x, '__class__') and
        // x.__class__.__module__ != '__builtin__'` →
        // `getuniqueclassdef(x.__class__) + see_instance + SomeInstance`.
        if let Some(class_obj) = obj.instance_class() {
            // upstream bookkeeper.py:341-342:
            //     if hasattr(x, '_cleanup_'): x._cleanup_()
            call_cleanup_method(obj)?;
            // A unit-variant singleton is folded to a prebuilt instance whose
            // class host is interned through `intern_enum_variant_host`
            // (`unit_variant_fold::intern_unit_variant_prebuilt_instance`)
            // so `value.__class__` is the variant ClassDef.
            // `getuniqueclassdef(x.__class__)` (bookkeeper.py) then returns
            // that ClassDef (`rclass.py` `InstanceRepr.convert_const`).
            let classdef = self.getuniqueclassdef(class_obj)?;
            super::classdesc::ClassDef::see_instance(&classdef, obj)?;
            let mut inst = super::model::SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            );
            inst.base.const_box = Some(Constant::new(raw.clone()));
            return Ok(SomeValue::Instance(inst));
        }
        // upstream bookkeeper.py:349 — final `raise AnnotatorError("Don't
        // know how to represent %r" % (x,))`. Module / Opaque / weakref
        // / extregistry HostObject kinds without `_freeze_` land here
        // because upstream also raises for them.
        Err(AnnotatorError::new(format!(
            "Don't know how to represent {raw:?}"
        )))
    }
}

impl Default for Bookkeeper {
    fn default() -> Self {
        Self::new()
    }
}

/// Python `hex(x)` of a host integer (`Bookkeeper.immutablevalue` long arm).
fn python_hex_long(n: &malachite_bigint::BigInt) -> String {
    if n < &malachite_bigint::BigInt::from(0) {
        format!("-0x{:x}", -n.clone())
    } else {
        format!("0x{:x}", n)
    }
}

/// The `::`-qualified keys of a field registry, indexed for [`is_bare_leaf_alias`].
struct QualifiedKeys<'a> {
    /// `(struct id, key)` for qualified keys that have a struct id, sorted.
    by_id: Vec<(majit_ir::descr::StructId, &'a str)>,
    /// `(last path segment, key, has struct id)` for every qualified key, sorted.
    by_leaf: Vec<(&'a str, &'a str, bool)>,
    /// Registry declaration ids (`class_identity`), including bare leaves.
    identity: &'a HashMap<String, Option<crate::front::semantic::ClassIdentity>>,
}

impl<'a> QualifiedKeys<'a> {
    fn new(
        fields: &'a HashMap<String, Vec<crate::front::semantic::FieldRow>>,
        class_identity: &'a HashMap<String, Option<crate::front::semantic::ClassIdentity>>,
    ) -> Self {
        let mut by_id = Vec::new();
        let mut by_leaf = Vec::new();
        for key in fields.keys() {
            if !key.contains("::") {
                continue;
            }
            let id = class_identity
                .get(key)
                .and_then(|slot| slot.as_ref().map(|ci| ci.id));
            if let Some(id) = id {
                by_id.push((id, key.as_str()));
            }
            let leaf = key.rsplit("::").next().unwrap_or(key.as_str());
            by_leaf.push((leaf, key.as_str(), id.is_some()));
        }
        by_id.sort_unstable();
        by_leaf.sort_unstable();
        Self {
            by_id,
            by_leaf,
            identity: class_identity,
        }
    }
}

fn is_bare_leaf_alias(key: &str, index: &QualifiedKeys<'_>) -> bool {
    if key.contains("::") || key.contains('<') {
        return false;
    }
    let id_k = index
        .identity
        .get(key)
        .and_then(|slot| slot.as_ref().map(|ci| ci.id));
    let leaf_start = index.by_leaf.partition_point(|&(leaf, _, _)| leaf < key);
    let leaf_end = index.by_leaf.partition_point(|&(leaf, _, _)| leaf <= key);
    let leaf_eq = &index.by_leaf[leaf_start..leaf_end];
    let mut qualified: Vec<&str> = Vec::new();
    if let Some(id) = id_k {
        let start = index.by_id.partition_point(|&(sid, _)| sid < id);
        let end = index.by_id.partition_point(|&(sid, _)| sid <= id);
        qualified.extend(index.by_id[start..end].iter().map(|&(_, q)| q));
        qualified.extend(
            leaf_eq
                .iter()
                .filter(|&(_, _, has_id)| !has_id)
                .map(|&(_, q, _)| q),
        );
    } else {
        qualified.extend(leaf_eq.iter().map(|&(_, q, _)| q));
    }
    match qualified.as_slice() {
        [] => false,
        [one]
            if crate::front::mir::strip_crate_prefix(one) == key
                && one.matches("::").count() == 1 =>
        {
            false
        }
        _ => true,
    }
}

/// True when `a` and `b` name one declaration after normalising only
/// crate-root spelling (`crate::` vs a loaded LLBC crate name). A suffix
/// is not identity: `a::Frame` and `b::a::Frame` stay distinct.
/// `Bookkeeper.getdesc` keys by the class object.
fn crate_prefix_struct_alias(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    match (crate_kw_tail(a), crate_kw_tail(b)) {
        (Some(ta), Some(tb)) => ta == tb,
        (Some(ta), None) => is_crate_name_plus(b, ta),
        (None, Some(tb)) => is_crate_name_plus(a, tb),
        (None, None) => is_crate_name_plus(a, b) || is_crate_name_plus(b, a),
    }
}

fn crate_kw_tail(path: &str) -> Option<&str> {
    path.strip_prefix("crate::")
}

fn is_crate_name_plus(full: &str, tail: &str) -> bool {
    let Some((head, rest)) = full.split_once("::") else {
        return false;
    };
    // `Bookkeeper.getdesc` keys by the class object. A `crate::T` spelling
    // aliases `<crate_name>::T` only when `crate_name` is a loaded LLBC
    // crate (`local_crates::register_local_crate_roots` from
    // `extract-llbc.py` / Charon `crate_name()`), not a hand-written list.
    rest == tail && crate::local_crates::is_local_crate_root(head)
}

/// Dotted constructor qualnames become `::` path spellings.
///
/// Class intern keys are [`Bookkeeper::intern_class_key`]: this helper is
/// only the shared dots-to-`::` step (`bookkeeper.py` `getdesc` keys
/// `descs` on `Constant(pyobj)`; a name is never identity). Crate-prefix
/// resolution lives on the bookkeeper so it can suffix-match this
/// annotator's `StructFieldRegistry`, not `STRUCT_ID_BY_NAME`.
pub(crate) fn normalize_class_qualname(name: &str) -> String {
    name.replace('.', "::")
}

impl Bookkeeper {
    /// Read view of the struct-root class cache. Writers go through
    /// [`Self::insert_struct_root_class`].
    pub fn struct_root_classes(&self) -> std::cell::Ref<'_, HashMap<String, HostObject>> {
        self.struct_root_classes.borrow()
    }

    /// Insert into [`Self::struct_root_classes`].
    fn insert_struct_root_class(&self, key: String, host: HostObject) {
        // rlist.py ListRepr / listdef.py ListDef: a list is not a class
        // (`bookkeeper.py` `getdesc`). This is the struct-root intern funnel.
        if crate::front::semantic::is_list_family_spelling(&key) {
            return;
        }
        self.struct_root_classes.borrow_mut().insert(key, host);
    }

    /// Intern cache key for a host class spelling.
    ///
    /// RPython `Bookkeeper.getdesc` keys `descs` on `Constant(pyobj)` —
    /// the live class object — and `getuniqueclassdef` is `getdesc` then
    /// `ClassDesc.getuniqueclassdef`. A name is never identity. Already-
    /// interned classes are found by the key this returns; they are not
    /// consulted as identity. `STRUCT_ID_BY_NAME` is an `lltype.Struct`
    /// analog and is not read here.
    fn intern_class_key(&self, name: &str) -> String {
        let lookup = normalize_class_qualname(name);
        if lookup.is_empty() {
            return lookup;
        }
        // `MutRef<T>` is a synthetic cell spelling, not a Charon struct.
        // `unique_suffix_key_owned` takes the last `::` segment as the leaf,
        // so `MutRef<error::PyError>` would match interned `PyError` and
        // getattr of `.value` would land on the payload
        // (`alias_exception_carrier_handle`).
        if lookup.starts_with("MutRef<") && lookup.ends_with('>') {
            return lookup;
        }
        // A bare leaf in `STRUCT_ORIGIN_REGISTRY` is `module::Leaf`
        // (`canonical_struct_name`). Rewrite the leaf (and the
        // two-segment `Result::Err` alias) first so
        // `intern_enum_variant_host("Result", "Err")` shares the
        // `result::Result` ClassDesc (`bookkeeper.py`
        // `getuniqueclassdef(cls)`). A generic instantiation
        // (`Option<Vec<T>>`) has no `::` but must keep its spelled
        // fields key; `canonical_struct_name` would prefix the
        // template and miss `project_struct_rows`.
        if !lookup.contains('<') {
            if !lookup.contains("::") {
                let canonical = majit_ir::descr::canonical_struct_name(&lookup);
                if canonical != lookup {
                    return self.intern_class_key(&canonical);
                }
            } else if let Some((parent, variant)) = lookup.rsplit_once("::")
                && !parent.contains("::")
            {
                let canon_parent = self.intern_class_key(parent);
                if canon_parent != parent {
                    return self.intern_class_key(&format!("{canon_parent}::{variant}"));
                }
            }
        }
        // `Try::branch` puts `Result<Never, E>` in `ControlFlow::Break`
        // (`result_exc.rs` `peel_infallible_result` is the residual
        // *error type*, not the Break payload). Interning that Result
        // as `E` left `Result::Err ∪ PyErrorObject` on
        // `setattr(Break, __pos_0, instantiate(Result::Err))`. The
        // payload stays the Result ADT; `intern_enum_variant_host` of
        // `Result<Never, E>::Err` still peels the *variant* to the
        // carrier.
        let Some(reg) = self.struct_fields.borrow().clone() else {
            return lookup;
        };
        intern_class_key_from_registry(&reg, &lookup, true)
    }
}

fn intern_class_key_from_registry(
    reg: &crate::front::StructFieldRegistry,
    lookup: &str,
    allow_crate_strip: bool,
) -> String {
    // rlist.py ListRepr / listdef.py ListDef: a Vec spelling is a list,
    // not a class object. Return the lookup unchanged so harvest
    // class_identity of template Vec cannot rewrite it (`getdesc` /
    // `getuniqueclassdef`).
    if crate::front::semantic::is_list_family_spelling(lookup) {
        return lookup.to_string();
    }
    if let Some(Some(ci)) = reg.class_identity.get(lookup) {
        return ci.spelling.clone();
    }
    let template = majit_ir::descr::strip_generic_args(lookup);
    if template.as_ref() != lookup {
        // Bookkeeper.getdesc / getuniqueclassdef: one class object
        // per class; generic instantiations are distinct class
        // objects from the template. Resolve the template first,
        // then reattach `<…>` so every name of one instantiation
        // shares one ClassDesc. Runs before the exact-fields return
        // so a harvested instantiation fields key still shares that
        // object.
        let template_key = template.as_ref();
        let resolved = intern_class_key_from_registry(reg, template_key, allow_crate_strip);
        if resolved.as_str() != template_key
            || matches!(reg.class_identity.get(template_key), Some(Some(_)))
            || registry_declares_spelling(reg, template_key)
        {
            return reattach_instantiation_suffix(&resolved, lookup);
        }
    }
    if reg.fields.get_key_value(lookup).is_some() {
        // `Bookkeeper.getdesc` keys on the class object. A qualified
        // exact key is identity (`m::T` vs `outer::m::T`). A bare leaf
        // intern's as a qualified declaration only when harvest wrote
        // `class_identity[leaf] = Some(ClassIdentity { id, spelling })`
        // of that declaration (`front/mir.rs` crate-prefix
        // requalification). Function entry already returns
        // `ci.spelling` for any identity hit; this arm is the same
        // record with the fields-key gate.
        if !lookup.contains("::")
            && let Some(Some(ci)) = reg.class_identity.get(lookup)
            && ci.spelling != lookup
            && reg.fields.contains_key(&ci.spelling)
        {
            return reattach_instantiation_suffix(&ci.spelling, lookup);
        }
        return lookup.to_string();
    }
    if let Some(key) = unique_path_suffix_identity(reg, lookup) {
        return key;
    }
    if allow_crate_strip
        && let Some(rest) = strip_registry_crate_prefix(reg, lookup)
        && rest != lookup
    {
        // Bookkeeper.getdesc keys on the class object. A crate prefix is
        // dropped only when the remainder names a declaration this
        // registry knows; an unknown spelling keeps its own identity.
        if matches!(reg.class_identity.get(rest), Some(Some(_)))
            || registry_declares_spelling(reg, rest)
        {
            return intern_class_key_from_registry(reg, rest, false);
        }
    }
    lookup.to_string()
}

fn reattach_instantiation_suffix(registered_key: &str, spelled: &str) -> String {
    if registered_key.contains('<') || !spelled.contains('<') {
        return registered_key.to_string();
    }
    // Unsubstituted parameters are the template, not an instantiation
    // (`type_arg_is_concrete`; `bookkeeper.py` `getuniqueclassdef`).
    // A split-entry holder field row still spells `??TypeVar#N` when
    // the owner has no suffix; reattaching that marker minted a second
    // ClassDef beside the constructor's bare declaration.
    if spelled_instantiation_is_template(spelled) {
        return registered_key.to_string();
    }
    let Some(start) = spelled.find('<') else {
        return registered_key.to_string();
    };
    let stripped = majit_ir::descr::strip_generic_args(spelled);
    if stripped.len() >= spelled.len() {
        return registered_key.to_string();
    }
    let removed = spelled.len() - stripped.len();
    let inst = &spelled[start..start + removed];
    let after_generic = &spelled[start + removed..];
    if after_generic.starts_with("::") {
        if registered_key.ends_with(after_generic) {
            let base = &registered_key[..registered_key.len() - after_generic.len()];
            return format!("{base}{inst}{after_generic}");
        }
        return format!("{registered_key}{inst}{after_generic}");
    }
    format!("{registered_key}{inst}")
}

/// A top-level argument that is still a declaration parameter
/// (`type_arg_is_unsubstituted_typevar` of `TypeVar` / `??TypeVar`).
/// Nested spellings (`Result<??scalar, E>`, `(??TypeVar#0,??TypeVar#1)`)
/// stay instantiations; `??scalar` is Charon Never and is concrete.
fn spelled_instantiation_is_template(spelling: &str) -> bool {
    owner_type_args(spelling)
        .iter()
        .any(|arg| crate::front::typestr::type_arg_is_unsubstituted_typevar(arg.trim()))
}

fn unique_path_suffix_identity(
    reg: &crate::front::StructFieldRegistry,
    lookup: &str,
) -> Option<String> {
    let suffix = format!("::{lookup}");
    let leaf = lookup.rsplit("::").next().unwrap_or(lookup);
    // A key ending in `::{lookup}` shares `lookup`'s last `::` segment.
    reg.with_keys_by_last_segment(leaf, |keys| {
        let mut distinct: HashSet<String> = HashSet::new();
        let mut only: Option<String> = None;
        for key in keys {
            if !key.ends_with(&suffix) {
                continue;
            }
            let mapped = match reg.class_identity.get(&**key) {
                Some(Some(ci)) => ci.spelling.clone(),
                _ => key.to_string(),
            };
            if distinct.insert(mapped.clone()) {
                if only.is_some() {
                    return None;
                }
                only = Some(mapped);
            }
        }
        only.filter(|_| distinct.len() == 1)
    })
}

/// Crate roots this registry lists: `foreign_body_roots` plus the local
/// crate prefixes the header walk already strips (`pyre_interpreter` /
/// `pyre_object` / `pyre_module` / `pyre_jit`). A module segment of a
/// crate-relative key (`option` in `option::Option`) is not a crate root.
fn strip_registry_crate_prefix<'a>(
    reg: &'a crate::front::StructFieldRegistry,
    lookup: &'a str,
) -> Option<&'a str> {
    let (root, rest) = lookup.split_once("::")?;
    if rest.is_empty() {
        return None;
    }
    if reg.foreign_body_roots.iter().any(|r| r == root)
        || root == "pyre_interpreter"
        || root == "pyre_object"
        || root == "pyre_module"
        || root == "pyre_jit"
    {
        return Some(rest);
    }
    None
}

fn registry_declares_spelling(reg: &crate::front::StructFieldRegistry, lookup: &str) -> bool {
    if reg.fields.get_key_value(lookup).is_some() {
        return true;
    }
    unique_path_suffix_identity(reg, lookup).is_some()
}

/// `lltype.GCREF` (`llmemory.py` `GCREF = Ptr(GcOpaqueType('GCREF'))`)
/// and the Rust pointee `majit_gc::header::GCREFOpaque`
/// (`type GCREF = *mut GCREFOpaque`). Compared by declared path in
/// [`spelling_is_declared_path`], not by a leaf suffix.
///
/// Prefixes (`*mut`, `*const`, `&`) are peeled so one predicate covers
/// the alias, the pointee, and a pointer onto that pointee.
pub(crate) fn is_gcref_type_spelling(stripped: &str) -> bool {
    let stripped = peel_ref_and_ptr_prefixes(stripped);
    const DECLARED_OPAQUE: &str = "majit_gc::header::GCREFOpaque";
    const DECLARED_ALIAS: &str = "majit_gc::header::GCREF";
    stripped == "gcref"
        || spelling_is_declared_path(stripped, DECLARED_OPAQUE)
        || spelling_is_declared_path(stripped, DECLARED_ALIAS)
}

/// `llmemory.py` `GCREF = lltype.Ptr(lltype.GcOpaqueType('GCREF'))`.
pub(crate) fn gcref_ptr_annotation() -> super::model::SomeValue {
    crate::translator::rtyper::llannotation::lltype_to_annotation(
        crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
    )
}

/// rstr `STR` / WTF-8 string-family class roots. Interning these as
/// `SomeInstance(ClassDef)` makes `String ∪ Instance(Utf8Str)` fail
/// and `jtransform.py Transformer._handle_stroruni_call` reject the
/// receiver (`SoU.TO` must be `rstr.STR` or `UNICODE`).
pub(crate) fn struct_root_is_string_family(root: &str) -> bool {
    if is_string_spelling(root) {
        return true;
    }
    if crate::front::mir::is_str_family_class_root(root)
        || crate::front::mir::is_str_oopspec_class_root(root)
    {
        return true;
    }
    let canonical = majit_ir::descr::canonical_struct_name(root);
    crate::front::mir::is_str_family_class_root(&canonical)
        || crate::front::mir::is_str_oopspec_class_root(&canonical)
}

/// `spelling` is `declared` or a crate prefix of that path, or the intern
/// leaf of that one declaration (`lltype.GcOpaqueType` name / TypeDecl leaf).
fn spelling_is_declared_path(spelling: &str, declared: &str) -> bool {
    if spelling == declared {
        return true;
    }
    if spelling
        .strip_suffix(declared)
        .is_some_and(|prefix| prefix.ends_with("::"))
    {
        return true;
    }
    if spelling == declared.rsplit("::").next().unwrap_or(declared) {
        return true;
    }
    declared.split_once("::").is_some_and(|(_, rest)| {
        spelling == rest
            || spelling
                .strip_suffix(rest)
                .is_some_and(|prefix| prefix.ends_with("::"))
    })
}

/// GC-transform owner-root handle. Return dest and harvest skip ClassDef
/// intern; `New` interns via [`Bookkeeper::getuniqueclassdef_for_struct_root`].
fn is_owner_root_handle(root: &str) -> bool {
    crate::front::mir::owner_root_type_path(root)
        || root
            == crate::front::mir::OWNER_ROOT_DECLARED_PATH
                .rsplit("::")
                .next()
                .unwrap_or(crate::front::mir::OWNER_ROOT_DECLARED_PATH)
}

/// Harvested `StructId` of `root` when that spelling names a declaration
/// this registry intern's (`intern_class_key_from_registry` / template
/// peel). A hand-built fixture with no `class_identity` still matches
/// the harvested Option/Result `StructId` set via the intern key.
fn struct_root_declaration_id(
    reg: &crate::front::StructFieldRegistry,
    root: &str,
) -> Option<majit_ir::descr::StructId> {
    struct_root_declaration_identity(reg, root).map(|identity| identity.id)
}

fn struct_root_declaration_identity<'a>(
    reg: &'a crate::front::StructFieldRegistry,
    root: &str,
) -> Option<&'a crate::front::semantic::ClassIdentity> {
    let lookup = normalize_class_qualname(root);
    let key = intern_class_key_from_registry(reg, &lookup, true);
    if let Some(Some(ci)) = reg.class_identity.get(&key) {
        return Some(ci);
    }
    let template = majit_ir::descr::strip_generic_args(&key);
    if let Some(Some(ci)) = reg.class_identity.get(template.as_ref()) {
        return Some(ci);
    }
    if let Some(Some(ci)) = reg.class_identity.get(&lookup) {
        return Some(ci);
    }
    None
}

#[derive(Debug, Clone)]
pub(crate) struct RecordDeclaration {
    pub rows: Vec<crate::front::semantic::FieldRow>,
    pub object_type: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
}

impl Bookkeeper {
    /// Host declaration/layout category for a class intern spelling.
    ///
    /// This is deliberately a lazy read of `StructFieldRegistry` so a
    /// ClassDef minted before `set_struct_fields` sees the same structural
    /// declaration metadata on its next repr-selection lookup. No name-keyed
    /// layout-kind table and no mutable late-set ClassDef field is involved.
    pub(crate) fn class_layout_kind(
        &self,
        root: &str,
    ) -> Option<crate::front::semantic::LayoutKind> {
        let registry = self.struct_fields.borrow();
        let registry = registry.as_ref()?;
        struct_root_declaration_identity(registry, root).map(|identity| identity.layout_kind)
    }

    pub(crate) fn record_declaration(&self, root: &str) -> Option<RecordDeclaration> {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Struct};

        let registry_guard = self.struct_fields.borrow();
        let registry = registry_guard.as_ref()?;
        let identity = struct_root_declaration_identity(registry, root)?.clone();
        if identity.layout_kind != crate::front::semantic::LayoutKind::Record
            || !registry.has_exact_layout(identity.id)
        {
            return None;
        }
        let rows = registry.intern_field_rows(&identity.spelling)?.to_vec();
        let layouts_guard = self.struct_layouts.borrow();
        let layouts = layouts_guard.as_ref()?;
        let layout = layouts.borrow().get(&identity.id)?.clone();
        let object_type = if rows.is_empty() {
            LowLevelType::Struct(Box::new(Struct::registry_fields(
                &identity.spelling,
                Vec::new(),
                layout.gckind,
            )))
        } else {
            let mut building = Default::default();
            owner_ll_container(registry, layouts, &identity.spelling, &mut building)?
        };
        if !matches!(object_type, LowLevelType::Struct(_)) {
            return None;
        }
        Some(RecordDeclaration { rows, object_type })
    }
}

fn struct_root_matches_struct_ids(
    reg: &crate::front::StructFieldRegistry,
    root: &str,
    ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    if ids.is_empty() {
        return false;
    }
    if let Some(id) = struct_root_declaration_id(reg, root)
        && ids.contains(&id)
    {
        return true;
    }
    let lookup = normalize_class_qualname(root);
    let key = intern_class_key_from_registry(reg, &lookup, true);
    let template = majit_ir::descr::strip_generic_args(&key);
    ids.contains(&majit_ir::descr::StructId::from_canonical(
        template.as_ref(),
    )) || ids.contains(&majit_ir::descr::StructId::from_canonical(&key))
}

/// `core::option::Option` TypeDecl (`tyref_is_option`). Not a ClassDef.
fn struct_root_is_core_option(root: &str, reg: &crate::front::StructFieldRegistry) -> bool {
    struct_root_matches_struct_ids(reg, root, &reg.option_struct_ids)
}

/// `core::result::Result` TypeDecl (`tyref_is_result`). Not a ClassDef.
fn struct_root_is_core_result(root: &str, reg: &crate::front::StructFieldRegistry) -> bool {
    struct_root_matches_struct_ids(reg, root, &reg.result_struct_ids)
}

fn struct_root_is_core_option_or_result(
    root: &str,
    registry: Option<&crate::front::StructFieldRegistry>,
) -> bool {
    registry.is_some_and(|reg| {
        struct_root_is_core_option(root, reg) || struct_root_is_core_result(root, reg)
    })
}

/// Declaration template (`option::Option`, `result::Result`), not a
/// monomorph `Option<T>`. `CallRegistry::ensure_session` intern's
/// `struct_root_names` (the TypeDecl `name_path`, Instantiated dropped),
/// so refusing only this spelling keeps the prologue from minting one
/// payload ClassDef that every instantiation would share. An
/// instantiation intern's on first use; dest/harvest still refuse every
/// Option/Result spelling via [`struct_root_refuses_classdef_intern`].
fn struct_root_is_core_option_or_result_template(
    root: &str,
    registry: Option<&crate::front::StructFieldRegistry>,
) -> bool {
    registry.is_some_and(|reg| {
        if !struct_root_is_core_option(root, reg) && !struct_root_is_core_result(root, reg) {
            return false;
        }
        let lookup = normalize_class_qualname(root);
        let key = intern_class_key_from_registry(reg, &lookup, true);
        !key.contains('<')
    })
}

/// Declared two-field `{integer, [T; 0]}` (`lltype.py` `GcArray`).
/// A primitive ITEM is `Ptr(GcArray)`; an object/struct ITEM is the
/// `FixedSizeListRepr` list on `attrs[items]`. Neither is a ClassDef intern.
fn struct_root_is_gcarray_ptr_wrapper(
    root: &str,
    registry: Option<&crate::front::StructFieldRegistry>,
) -> bool {
    gcarray_wrapper_items_field(root, registry).is_some()
}

/// Harvested `{integer, [T; 0]}` rows for a declared-Gc wrapper
/// (`lltype.py` `GcArray`). A foreign-crate Opaque identity key can
/// land empty first (`register_ambiguous_opaque_or_union_identity`);
/// the leaf keeps the defining TypeDecl's `_flds`.
fn gcarray_wrapper_items_field(
    root: &str,
    registry: Option<&crate::front::StructFieldRegistry>,
) -> Option<(String, String)> {
    let reg = registry?;
    if !crate::front::mir::spelling_is_declared_gc(&reg.gc_struct_ids, root) {
        return None;
    }
    let try_spelling =
        |spelling: &str| flexible_gcarray_wrapper_items_field(reg.intern_field_rows(spelling)?);
    try_spelling(root).or_else(|| {
        let leaf = root.rsplit("::").next().unwrap_or(root);
        (leaf != root).then(|| try_spelling(leaf)).flatten()
    })
}

/// Non-GC `lltype.py` `Struct` inlined as `GcArray` ITEM (`rordereddict.py`
/// `DICTENTRY` in `get_ll_dict`). `bookkeeper.py` `getuniqueclassdef`
/// intern's classes; this layout is not one. A pointer ITEM stays the
/// `FixedSizeListRepr` list.
///
/// Harvest dual-publishes the TypeDecl `name_path`, the crate-stripped
/// identity, and the leaf (`derive_program_metadata`). Lookup uses
/// [`intern_class_key_from_registry`] (`bookkeeper.py` `getdesc` /
/// `getuniqueclassdef`) so those aliases share one ITEM key. Declared-GC
/// membership is this declaration's identity
/// ([`intern_key_is_declared_gc`]): `note_declared_gc_owner` also stores
/// the leaf `StructId`, which is not this TypeDecl.
///
/// A monomorph intern key carries `<…>` and is not this helper's
/// unsuffixed template. Intern still refuses that instantiation
/// ([`struct_root_template_is_gcarray_item`]): `rordereddict.py`
/// `DICTENTRY` is `lltype.py` `Struct` for the template and for a
/// monomorph (`bookkeeper.py` `getdesc` does not intern a Struct).
pub(crate) fn struct_root_is_gcarray_item(
    reg: &crate::front::StructFieldRegistry,
    root: &str,
) -> bool {
    let mut spelling = root.trim();
    if let Some(pointee) = crate::front::typestr::peel_pointer_prefix(spelling) {
        spelling = pointee.trim().trim_start_matches("mut ");
    }
    let interned = intern_class_key_from_registry(reg, spelling, true);
    if interned.contains('<') {
        return false;
    }
    let Some(item_key) = gcarray_item_identity_key(reg, root) else {
        return false;
    };
    gcarray_item_keys_contain(reg, &item_key)
}

/// Lowering recast skip: the unsuffixed template is ITEM, so an
/// instantiation is too (`rordereddict.py` `DICTENTRY` is `lltype.py`
/// `Struct` in `GcArray`). [`struct_root_is_gcarray_item`] is false
/// when the intern key carries `<…>`; unique-fill remaps the template
/// lookup to that monomorph spelling
/// (`unique_foreign_generic_struct_instantiation_suffix`). Identity is
/// the stripped key [`gcarray_item_identity_key`] already returns.
/// Intern of the instantiation is refused the same way as the template
/// (`llannotation.py` `lltype_to_annotation` of `Ptr(DICTENTRY)` is
/// SomePtr; a ClassDef intern unions `Instance ∪ Ptr`).
pub(crate) fn struct_root_template_is_gcarray_item(
    reg: &crate::front::StructFieldRegistry,
    root: &str,
) -> bool {
    let template = majit_ir::descr::strip_generic_args(root);
    let Some(item_key) = gcarray_item_identity_key(reg, template.as_ref()) else {
        return false;
    };
    gcarray_item_keys_contain(reg, &item_key)
}

/// Class-identity key of a non-GC `GcArray` ITEM spelling.
fn gcarray_item_identity_key(
    reg: &crate::front::StructFieldRegistry,
    spelling: &str,
) -> Option<String> {
    let mut spelling = spelling.trim();
    if let Some(pointee) = crate::front::typestr::peel_pointer_prefix(spelling) {
        spelling = pointee.trim().trim_start_matches("mut ");
    }
    if spelling.is_empty() || spelling.starts_with("??") || spelling.starts_with('[') {
        return None;
    }
    let key = intern_class_key_from_registry(reg, spelling, true);
    let key = majit_ir::descr::strip_generic_args(&key).into_owned();
    if key.starts_with("??") || key.starts_with('[') {
        return None;
    }
    if intern_key_is_declared_gc(reg, &key) {
        return None;
    }
    if reg.intern_field_rows(&key).is_none()
        && reg.resolved_owner_key(spelling).is_none()
        && !matches!(reg.class_identity.get(&key), Some(Some(_)))
        && !matches!(reg.class_identity.get(spelling), Some(Some(_)))
    {
        return None;
    }
    Some(key)
}

/// Declared-`Gc` of this intern key (`lltype.py` `GcStruct`). Harvest's
/// leaf `StructId` (`note_declared_gc_owner`) is another TypeDecl's
/// token and is not read here. A unique `class_identity` hit uses that
/// declaration's id; a clash (`None`) is not this TypeDecl. A miss uses
/// path-identity GC so a bare leaf that collides with a harvested
/// `StructId` is not this TypeDecl unless the spelling itself is that
/// path.
fn intern_key_is_declared_gc(reg: &crate::front::StructFieldRegistry, key: &str) -> bool {
    match reg.class_identity.get(key) {
        Some(Some(ci)) => {
            crate::front::mir::struct_id_is_declared_gc(&reg.gc_struct_ids, ci.id, &ci.spelling)
        }
        Some(None) => false,
        None => crate::front::mir::spelling_path_is_declared_gc(&reg.gc_struct_ids, key),
    }
}

fn gcarray_item_keys_contain(reg: &crate::front::StructFieldRegistry, item_key: &str) -> bool {
    let len = reg.fields.len();
    let key_fp = reg.fields.key_fp();
    let gc_len = reg.gc_struct_ids.len();
    let identity_len = reg.class_identity.len();
    {
        let guard = reg.gcarray_item_index.borrow();
        if let Some(idx) = guard.as_ref()
            && idx.len == len
            && idx.key_fp == key_fp
            && idx.gc_len == gc_len
            && idx.identity_len == identity_len
        {
            return idx.keys.contains(item_key);
        }
    }
    let keys = collect_gcarray_item_keys(reg);
    let hit = keys.contains(item_key);
    *reg.gcarray_item_index.borrow_mut() = Some(crate::front::semantic::GcArrayItemIndex {
        len,
        key_fp,
        gc_len,
        identity_len,
        keys,
    });
    hit
}

fn collect_gcarray_item_keys(
    reg: &crate::front::StructFieldRegistry,
) -> std::collections::HashSet<String> {
    let mut item_tys = Vec::new();
    for (owner, rows) in reg.fields.iter() {
        let Some((_, items_ty)) = flexible_gcarray_wrapper_items_field(rows) else {
            continue;
        };
        let owner_key = intern_class_key_from_registry(reg, owner, true);
        if !intern_key_is_declared_gc(reg, &owner_key) {
            continue;
        }
        item_tys.push(items_ty);
    }
    let mut keys = std::collections::HashSet::new();
    for items_ty in item_tys {
        let Some((elem, 0)) = crate::front::mir::shaped_array_parts(&items_ty) else {
            continue;
        };
        if crate::front::typestr::peel_pointer_prefix(elem).is_some() {
            continue;
        }
        if let Some(key) = gcarray_item_identity_key(reg, elem) {
            keys.insert(key);
        }
    }
    keys
}

/// Raw-word C struct with a layout (`ffi_cif`, `sem_t`). A ZST strategy
/// singleton is a prebuilt instance (`rclass.py` `convert_const`) and
/// intern's on New; dest/harvest still skip a laid-out raw-word owner.
fn struct_root_is_raw_word_c_struct(root: &str, reg: &crate::front::StructFieldRegistry) -> bool {
    if !reg.is_raw_word_struct_owner(root) {
        return false;
    }
    match reg.intern_field_rows(root) {
        Some(rows) if rows.is_empty() => false,
        Some(_) => true,
        None => true,
    }
}

/// Struct roots that must not intern a `ClassDef` as a return dest or
/// harvest: GCREF erasure, rstr `STR` / WTF-8 string family, owner-root
/// handles, raw-storage C structs,
/// core Option/Result, a `ListRepr.items` GcArray payload, a
/// declared `GcArray` wrapper, and a non-GC `GcArray` ITEM Struct
/// (`rordereddict.py` `DICTENTRY`, `lltype.py` `Struct`), including an
/// instantiation of that ITEM.
pub(crate) fn struct_root_refuses_classdef_intern(
    root: &str,
    registry: Option<&crate::front::StructFieldRegistry>,
) -> bool {
    is_gcref_type_spelling(root)
        || struct_root_is_string_family(root)
        || is_owner_root_handle(root)
        || struct_root_is_core_option_or_result(root, registry)
        || struct_root_is_gcarray_ptr_wrapper(root, registry)
        || registry.is_some_and(|reg| {
            struct_root_is_raw_word_c_struct(root, reg)
                || reg.is_list_items_gcarray_owner(root)
                || struct_root_is_gcarray_item(reg, root)
                || struct_root_template_is_gcarray_item(reg, root)
                || transparent_pointer_wrapper_root(reg, root)
        })
}

/// ClassDef intern of a `New` owner. Owner-root handles intern so
/// `OpKind::New` can `instantiate`; return-stamp and harvest skip them
/// via [`struct_root_refuses_classdef_intern`]. The Option/Result
/// *template* has no instance ClassDef (`ensure_session` would otherwise
/// mint one payload for every `T`); a monomorph intern's on first use
/// so `Option<i64>::Some.__pos_0` getattr is that instantiation's
/// ClassDef. A `GcArray` wrapper has no instance ClassDef on New either.
/// A non-GC `GcArray` ITEM (`rordereddict.py` `DICTENTRY`) is the same
/// for the template and for an instantiation: `ensure_session` must not
/// mint `SomeInstance` beside dest's `SomePtr`. A raw-word owner with
/// fields (`RootedSlotStore`, `PinnedResult`) intern's as a prebuilt
/// instance on New; dest/harvest still skip it.
fn struct_root_refuses_classdef_new(
    root: &str,
    registry: Option<&crate::front::StructFieldRegistry>,
) -> bool {
    is_gcref_type_spelling(root)
        || struct_root_is_string_family(root)
        || struct_root_is_core_option_or_result_template(root, registry)
        || struct_root_is_gcarray_ptr_wrapper(root, registry)
        || registry.is_some_and(|reg| {
            struct_root_is_gcarray_item(reg, root)
                || struct_root_template_is_gcarray_item(reg, root)
                || transparent_pointer_wrapper_root(reg, root)
        })
}

/// By-value `#[repr(transparent)]` over a pointer has no ClassDef
/// (`llmemory.py` `GCREF`; `lltype.py` `Ptr`). The wrapper intern is
/// the inner intern (`transparent_nonzst_field`).
fn transparent_pointer_wrapper_root(reg: &crate::front::StructFieldRegistry, root: &str) -> bool {
    reg.transparent_inner_field(root).is_some_and(|inner| {
        inner != root
            && (crate::front::typestr::peel_pointer_prefix(&inner).is_some()
                || is_gcref_type_spelling(&inner))
    })
}

/// Cast dest of a transparent wrapper's `inner`: `GCREF` as-is
/// (`llmemory.py` `GCREF`), or the pointee of exactly one pointer onto
/// a struct root `reg` knows (`lltype.py` `castable` requires
/// `isinstance(PTRTYPE.TO, Struct)`; `ann_cast_pointer`). `None` when
/// `inner` is not a `cast_pointer` payload.
fn pointer_cast_dest(reg: &crate::front::StructFieldRegistry, inner: &str) -> Option<String> {
    if is_gcref_type_spelling(inner) {
        return Some(inner.to_string());
    }
    let pointee = crate::front::typestr::peel_pointer_prefix(inner)?.trim();
    if crate::front::typestr::peel_pointer_prefix(pointee).is_some() {
        return None;
    }
    if scalar_lltype(pointee).is_some() {
        return None;
    }
    reg.field_rows(pointee)
        .is_some()
        .then(|| pointee.to_string())
}

/// Walk `field_ty`'s type-string structure and collect every bare-named
/// type that the `StructFieldRegistry` recognises.  Used by
/// [`Bookkeeper::getuniqueclassdef_for_struct_root`]'s pass-1 discovery
/// to register a ClassDef for every reachable struct before any
/// attribute is projected.  Recursion bound is type-string nesting
/// (Vec<Vec<…>>) which is shallow, NOT the registry's field-graph
/// depth.
fn collect_referenced_struct_names(
    field_ty: &str,
    reg: &crate::front::StructFieldRegistry,
    out: &mut Vec<String>,
) {
    let stripped = field_ty
        .trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim_start_matches("*const ")
        .trim_start_matches("*mut ")
        .trim();
    let list_family_owned = crate::front::semantic::list_family_bare_vec_spelling(stripped);
    let stripped = list_family_owned.as_deref().unwrap_or(stripped);
    match stripped {
        "i8" | "i16" | "i32" | "i64" | "isize" | "u8" | "u16" | "u32" | "u64" | "usize" | "f32"
        | "f64" | "bool" | "String" | "str" | "char" | "()" => return,
        _ => {}
    }
    if struct_root_refuses_classdef_intern(stripped, Some(reg)) {
        return;
    }
    if let Some(inner) = strip_generic_leaf(stripped, "Option") {
        collect_referenced_struct_names(inner, reg, out);
        return;
    }
    if let Some(inner) = strip_generic_leaf(stripped, "Result") {
        for part in split_generic_args(inner) {
            collect_referenced_struct_names(part, reg, out);
        }
        return;
    }
    if let Some(inner) = peel_transparent_slot_wrapper(stripped) {
        collect_referenced_struct_names(inner, reg, out);
        return;
    }
    // Layout-present std cell: std-cell path identity and a `value`
    // row that holds T inline (`tyref_std_cell_class_root` / MutRef
    // intern shape). Intern the cell; template rows name type vars, so
    // the type-string generic args still walk T. A pointer-valued
    // `value` (`Ref` / `RefMut`) occupies T's bank: walk T, do not
    // intern the guard.
    if collect_layout_present_cell_class(stripped, reg, out) {
        return;
    }
    // Opaque std cell: no intern rows, so the cell class path above
    // does not run. Walk T the way `tyref_std_cell_payload_value_type`
    // peels an Opaque cell (`bookkeeper.py` `immutablevalue` of the
    // payload).
    if let Some(inner) = peel_std_cell_payload_if_not_layout_present(stripped, Some(reg)) {
        collect_referenced_struct_names(inner, reg, out);
        return;
    }
    if let Some(inner) = reg.transparent_inner_field(stripped)
        && inner != stripped
    {
        collect_referenced_struct_names(&inner, reg, out);
        return;
    }
    for wrapper in ["Vec<", "VecDeque<", "HashSet<", "BTreeSet<", "IndexSet<"] {
        if let Some(inner) = strip_generic_one(stripped, wrapper) {
            collect_referenced_struct_names(inner, reg, out);
            return;
        }
    }
    for wrapper in ["HashMap<", "BTreeMap<", "IndexMap<", "Result<", "Cow<"] {
        if let Some(inner) = strip_generic_one(stripped, wrapper) {
            for part in split_generic_args(inner) {
                collect_referenced_struct_names(part, reg, out);
            }
            return;
        }
    }
    if let Some(rest) = stripped.strip_prefix('(').and_then(|s| s.strip_suffix(')')) {
        for part in split_generic_args(rest) {
            collect_referenced_struct_names(part, reg, out);
        }
        return;
    }
    if let Some(rest) = stripped.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        let inner = match rest.find(';') {
            Some(semi) => rest[..semi].trim(),
            None => rest.trim(),
        };
        collect_referenced_struct_names(inner, reg, out);
        return;
    }
    // rlist.py ListRepr / listdef.py ListDef: a list template is not a
    // class to intern (`bookkeeper.py` `getdesc`).
    if crate::front::semantic::is_list_family_spelling(stripped) {
        return;
    }
    if struct_root_refuses_classdef_intern(stripped, Some(reg)) {
        return;
    }

    if reg.fields.contains_key(stripped) {
        out.push(stripped.to_string());
    }
}

/// Ok-type of the `Try::branch` residual `Result<Infallible, E>`.
/// `!` / `Never` / `??scalar` are Charon Never *type-kind* spellings
/// (`result_exc::is_uninhabited_ok`). A user enum is uninhabited when
/// its declaration has zero variants (`enum Infallible {}`), not when
/// its leaf happens to be `Infallible`.
#[cfg(test)]
pub(super) fn is_uninhabited_ok_spelling(ty: &str, bk: &Bookkeeper) -> bool {
    let t = ty.trim();
    let leaf = t.rsplit("::").next().unwrap_or(t);
    if matches!(leaf, "!" | "Never" | "??scalar") {
        return true;
    }
    bk.enum_decl_has_zero_variants(t)
}

/// Whether a field-type spelling names a sum type that
/// [`Bookkeeper::project_struct_field_type`] models as its *payload* plus
/// `None` — the nullable-pointer shape (`Option<Vec<T>>` → list-or-none).
/// That model describes a field lowered to one nullable word; it does NOT
/// describe a slot the frontend fills with a materialized variant instance
/// (`simple_call(<host Option<Vec<*mut PyObject>>::None>)`), whose
/// annotation is `Instance(Option<…>::None)` and cannot union with the
/// payload.
fn is_nullable_sum_spelling(field_ty: &str) -> bool {
    let t = field_ty
        .trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim();
    strip_generic_leaf(t, "Option").is_some() || strip_generic_leaf(t, "Result").is_some()
}

/// `SomePtr(Ptr(FuncType([], Void)))` — the annotation of a raw function
/// pointer whose signature was erased to the coarse field-registry
/// spelling (`fn` / `Option<fn>`). Shared with an untyped `fn_null_constant`
/// so a coarse null `Option<fn>` and a coarse `fn` field read are one
/// `ll_ptrtype`.
pub(crate) fn raw_fn_ptr_somevalue() -> SomeValue {
    use crate::translator::rtyper::lltypesystem::lltype::{Ptr, PtrTarget};
    SomeValue::Ptr(super::model::SomePtr::new(Ptr {
        TO: PtrTarget::Func(empty_functype()),
    }))
}

/// Keys [`Bookkeeper::set_exception_carrier`] /
/// [`Bookkeeper::alias_exception_carrier_handle`] store for `spec`.
/// `classdef_path` is the object class; the handle is aliased only when
/// `carrier_class` names a distinct path.
pub(crate) fn exception_carrier_keys_from_spec(
    spec: crate::ErrorCarrierSpec<'_>,
) -> (Option<String>, Option<String>) {
    let classdef = spec.classdef_path();
    if classdef.is_empty() {
        return (None, None);
    }
    let carrier = majit_ir::descr::canonical_struct_name(&normalize_class_qualname(classdef));
    let handle = if spec.carrier_class.is_empty() || spec.carrier_path.is_empty() {
        None
    } else {
        let handle_key =
            majit_ir::descr::canonical_struct_name(&normalize_class_qualname(spec.carrier_path));
        if handle_key == carrier {
            None
        } else {
            Some(handle_key)
        }
    };
    (Some(carrier), handle)
}

/// Whether `spelling` names `carrier` or `handle` after
/// [`Bookkeeper::set_exception_carrier`] /
/// [`Bookkeeper::alias_exception_carrier_handle`].
pub(crate) fn exception_carrier_type_spelling_keys(
    spelling: &str,
    carrier: Option<&str>,
    handle: Option<&str>,
) -> bool {
    let t = peel_ref_and_ptr_prefixes(spelling);
    let key = majit_ir::descr::canonical_struct_name(&normalize_class_qualname(t));
    if handle == Some(key.as_str()) {
        return true;
    }
    if carrier == Some(key.as_str()) {
        return true;
    }
    let leaf = t.rsplit("::").next().unwrap_or(t);
    if handle.and_then(|k| k.rsplit("::").next()) == Some(leaf) {
        return true;
    }
    carrier.and_then(|k| k.rsplit("::").next()) == Some(leaf)
}

/// Recogniser / lltype helper: `SomePtr(FuncType)` when `spelling`
/// names a function pointer or a nullable `Option<fn>`. An *entry*
/// graph's declared `fn` / `Option<fn>` argument seeds this value
/// (`annrpython.py` `build_types` / `annlowlevel` `lltype_to_annotation`);
/// a field stays Impossible until setattr. A full `fn(inputs) -> output`
/// spelling yields the same `FuncType` as `getfunctionptr` /
/// `declared_funcptr_type_from_legacy` for that signature (`stamp_fn_ptr`).
#[cfg(test)]
pub(crate) fn fn_ptr_somevalue_for_spelling(spelling: &str) -> Option<SomeValue> {
    fn_ptr_somevalue_for_spelling_in(spelling, getbookkeeper().as_deref())
}

/// `SomePtr(FuncType)` with no constant — FORCE / field-type intern,
/// not a FunDecl store (`const_box` is the LLPtr).
fn is_fnptr_type_intern(s: &SomeValue) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
    matches!(
        s,
        SomeValue::Ptr(ptr)
            if matches!(ptr.ll_ptrtype.TO, PtrTarget::Func(_))
                && ptr.base.const_box.is_none()
    )
}

fn function_desc_has_graph_id(entry: &DescEntry, gid: usize) -> bool {
    let Some(fd) = entry.as_function() else {
        return false;
    };
    let fd = fd.borrow();
    let mut graphs = fd.getgraphs();
    if let Some(g) = fd.built_source_template() {
        graphs.push(g);
    }
    graphs
        .iter()
        .any(|g| GraphKey::of(&g.graph).as_usize() == gid)
}

pub(crate) fn fn_ptr_somevalue_for_spelling_in(
    spelling: &str,
    bk: Option<&Bookkeeper>,
) -> Option<SomeValue> {
    use crate::translator::rtyper::lltypesystem::lltype::{Ptr, PtrTarget};
    let ft = func_type_from_fn_spelling(
        spelling,
        &|e| bk.is_some_and(|bk| bk.exception_carrier_type_spelling(e)),
        &|_| false,
    )?;
    Some(SomeValue::Ptr(super::model::SomePtr::new(Ptr {
        TO: PtrTarget::Func(ft),
    })))
}

fn empty_functype() -> crate::translator::rtyper::lltypesystem::lltype::FuncType {
    use crate::translator::rtyper::lltypesystem::lltype::{FuncType, LowLevelType};
    FuncType {
        args: vec![],
        result: LowLevelType::Void,
    }
}

/// `FuncType` of a Rust fn-pointer spelling. One Rust `fn` type is one
/// `FuncType` (`lltype.py` `FuncType` / `getfunctionptr`), whether the
/// producer is a parameter seed, a field read, or a reified fn item.
/// `is_carrier` peels `Result<T, E>` when `E` is the exception carrier.
/// `is_exception_sum` peels when `E` is an exception sum. That predicate
/// is declaration identity (`exception_class_enum_path_matches`), the
/// comparison `names_declared_type` uses. A leaf compare is not it.
/// `FuncType.RESULT` is then `valuetype_to_lltype` of `T`
/// (`getfunctionptr` of `graph.getreturnvar().concretetype` after the
/// exception transform).
pub(crate) fn func_type_from_fn_spelling(
    spelling: &str,
    is_carrier: &dyn Fn(&str) -> bool,
    is_exception_sum: &dyn Fn(&str) -> bool,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::FuncType> {
    use crate::translator::rtyper::lltypesystem::lltype::FuncType;
    let t = spelling.trim();
    let inner = if let Some(inner) = strip_generic_leaf(t, "Option") {
        inner.trim()
    } else {
        t
    };
    if !is_fn_type_spelling(inner) {
        return None;
    }
    let rest = inner.strip_prefix("unsafe ").unwrap_or(inner).trim();
    let after_fn = rest.strip_prefix("fn")?.trim();
    if after_fn.is_empty() {
        return Some(empty_functype());
    }
    let Some((args_str, after_args)) = split_paren_group(after_fn) else {
        return Some(empty_functype());
    };
    let args = if args_str.trim().is_empty() {
        Vec::new()
    } else {
        split_generic_args(args_str)
            .into_iter()
            .map(fn_ptr_arg_lltype)
            .collect()
    };
    let after = after_args.trim();
    let result = if after.is_empty() {
        crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Void
    } else {
        let ret = after.strip_prefix("->")?;
        fn_ptr_result_lltype(ret.trim(), is_carrier, is_exception_sum)
    };
    Some(FuncType { args, result })
}

/// First parenthesized group of a `fn(...)` spelling, with nested
/// `()` / `<>` / `[]` depth. `None` when the group is unclosed.
fn split_paren_group(input: &str) -> Option<(&str, &str)> {
    let bytes = input.as_bytes();
    if bytes.first() != Some(&b'(') {
        return None;
    }
    let mut depth: i32 = 0;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' | b')' | b']' => {
                depth -= 1;
                if depth == 0 && b == b')' {
                    return Some((&input[1..i], &input[i + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

fn peel_ref_and_ptr_prefixes(spelling: &str) -> &str {
    let mut t = spelling.trim();
    loop {
        let next = t
            .strip_prefix('&')
            .or_else(|| t.strip_prefix("*const "))
            .or_else(|| t.strip_prefix("*mut "))
            .map(|s| s.trim_start_matches("mut ").trim());
        match next {
            Some(n) if n != t => t = n,
            _ => break,
        }
    }
    t
}

/// Ok payload of `Result<T, E>` when `E` is the exception carrier
/// (`tyref_is_result_of_carrier`) or an exception sum
/// (`tyref_lowers_as_result_exc`). `is_exception_sum` is declaration
/// identity, not a leaf compare. Any other `Result` stays the ADT;
/// `FuncType.RESULT` is then `valuetype_to_lltype` of that payload,
/// matching `getcallable` / `getfunctionptr`.
fn result_ok_of_exception_carrier<'a>(
    spelling: &'a str,
    is_carrier: &dyn Fn(&str) -> bool,
    is_exception_sum: &dyn Fn(&str) -> bool,
) -> Option<&'a str> {
    let args = spelling.trim().strip_prefix("Result<")?.strip_suffix('>')?;
    let parts = split_generic_args(args);
    if parts.len() != 2 {
        return None;
    }
    let err = parts[1].trim();
    if is_carrier(err) || is_exception_sum(err) {
        Some(parts[0].trim())
    } else {
        None
    }
}

/// One-level cell-pointer prefix: `&mut ` (reference) or `*mut ` / `*const `
/// (raw). Shared `&` is not a cell pointer (`tyref_cell_pointer_lltype`).
fn strip_one_level_cell_pointer_prefix(spelling: &str) -> Option<(&str, bool)> {
    let t = spelling.trim();
    if let Some(inner) = t.strip_prefix("&mut ") {
        return Some((inner.trim(), true));
    }
    t.strip_prefix("*mut ")
        .or_else(|| t.strip_prefix("*const "))
        .map(|inner| (inner.trim(), false))
}

/// A one-level pointer to `bool` or to the GCREF word is a C cell pointer
/// (`rffi.py` `CArrayPtr`). One mapping for argument and result positions,
/// matching `fn_ptr_tyref_to_lltype`, and the producer-side input
/// `class_root` (`"*mut bool"` / `"*mut GCREF"`).
pub(crate) fn fn_ptr_cell_pointer_lltype(
    spelling: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
    let (inner, is_ref) = strip_one_level_cell_pointer_prefix(spelling)?;

    if inner == "bool" {
        return Some(crate::translator::rtyper::lltypesystem::rffi::CArrayPtr(
            LowLevelType::Bool,
        ));
    }

    if !is_ref
        && (spelling_is_declared_path(inner, "majit_gc::header::GCREF")
            || inner == "GcRef"
            || inner.ends_with("::GcRef"))
    {
        return Some(crate::translator::rtyper::lltypesystem::rffi::CArrayPtr(
            GCREF.clone(),
        ));
    }
    None
}

/// Arg lltype of a fn-pointer spelling. Matches `fn_ptr_tyref_to_lltype`
/// of the Charon `FnPtr` skip_binder: integers / bool / float stay
/// primitive; `str` is `STRPTR`; a one-level pointer to `bool` or to the
/// GCREF word is `CArrayPtr(T)` (`rffi.py` `CArrayPtr`); `GCREF` /
/// `GCREFOpaque` is `GCREF`; everything else — slices, ADTs, `Result`,
/// class pointers, `()` — is `OBJECTPTR`.
fn fn_ptr_arg_lltype(
    spelling: &str,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
    if let Some(t) = fn_ptr_cell_pointer_lltype(spelling) {
        return t;
    }
    if is_gcref_type_spelling(spelling) {
        return GCREF.clone();
    }
    let t = peel_ref_and_ptr_prefixes(spelling);
    // `majit_ir::GcRef` is the GCREF word (`llmemory.GCREF`). A one-level
    // pointer to it is `CArrayPtr` above; a bare `GcRef` is the word itself.
    if t == "GcRef" || t.ends_with("::GcRef") {
        return GCREF.clone();
    }
    match t {
        "i8" | "i16" | "i32" | "i64" | "isize" | "char" => LowLevelType::Signed,
        "i128" => LowLevelType::SignedLongLongLong,
        "u8" | "u16" | "u32" | "u64" | "usize" => LowLevelType::Unsigned,
        "u128" => LowLevelType::UnsignedLongLongLong,
        "bool" => LowLevelType::Bool,
        "f32" => LowLevelType::SingleFloat,
        "f64" => LowLevelType::Float,
        "str" | "String" | "Wtf8" | "Wtf8Buf" => {
            crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone()
        }
        other
            if crate::front::mir::is_os_path_family_root(other)
                || crate::front::mir::is_os_path_family_root(
                    &majit_ir::descr::canonical_struct_name(other),
                ) =>
        {
            crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone()
        }
        "StringBuilder" => {
            crate::translator::rtyper::lltypesystem::rbuilder::STRINGBUILDERPTR.clone()
        }
        other if is_fn_type_spelling(other) => LowLevelType::Signed,
        _ => crate::translator::rtyper::rclass::OBJECTPTR.clone(),
    }
}

/// Result lltype of a fn-pointer spelling. `getfunctionptr` / `getcallable`
/// set `FuncType.RESULT` to the callee return variable's lltype
/// (`bindingrepr(v).lowleveltype`); `valuetype_to_lltype` is that
/// projection from the return `ValueType`. A `Result<T, E>` whose `E` is
/// the exception carrier or an exception sum is the residual-call payload
/// `T` (`tyref_lowers_as_result_exc`).
fn fn_ptr_result_lltype(
    spelling: &str,
    is_carrier: &dyn Fn(&str) -> bool,
    is_exception_sum: &dyn Fn(&str) -> bool,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::model::ValueType;
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
    if let Some(ok) = result_ok_of_exception_carrier(spelling, is_carrier, is_exception_sum) {
        return fn_ptr_result_lltype(ok, is_carrier, is_exception_sum);
    }
    let t = spelling.trim();
    if t == "()" {
        return LowLevelType::Void;
    }
    if let Some(cell) = fn_ptr_cell_pointer_lltype(t) {
        return cell;
    }
    if is_gcref_type_spelling(t) {
        return GCREF.clone();
    }
    let peeled = peel_ref_and_ptr_prefixes(t);
    // `majit_ir::GcRef` is the GCREF word (`llmemory.GCREF`).
    if peeled == "GcRef" || peeled.ends_with("::GcRef") {
        return GCREF.clone();
    }
    let vt = match peeled {
        "bool" => ValueType::Bool,
        "i8" | "i16" | "i32" | "i64" | "isize" | "char" => ValueType::Int,
        "i128" => ValueType::Int128,
        "u8" | "u16" | "u32" | "u64" | "usize" => ValueType::Unsigned,
        "u128" => ValueType::UInt128,
        "f32" => ValueType::SingleFloat,
        "f64" => ValueType::Float,
        "str" | "String" | "Wtf8" | "Wtf8Buf" => ValueType::Str,
        other
            if crate::front::mir::is_os_path_family_root(other)
                || crate::front::mir::is_os_path_family_root(
                    &majit_ir::descr::canonical_struct_name(other),
                ) =>
        {
            ValueType::Str
        }
        "StringBuilder" => ValueType::StringBuilder,
        other if is_fn_type_spelling(other) => ValueType::Int,
        _ => ValueType::Ref(None),
    };
    crate::translator::rtyper::cutover::valuetype_to_lltype(&vt)
        .unwrap_or_else(|| crate::translator::rtyper::rclass::OBJECTPTR.clone())
}

/// Charon spelling of a Rust function-pointer type (`fn`, `fn(…)`,
/// `unsafe fn(…)`).  Not a named struct.
pub(crate) fn is_fn_type_spelling(t: &str) -> bool {
    let t = t.trim();
    t == "fn" || t.starts_with("fn(") || t.starts_with("fn ") || t.starts_with("unsafe fn")
}

/// Unprefixed `RDict<K, V>` / `RDict<K, V, S>` spelling used by
/// `__cast_instance_intrinsic` (`rdict_insert_get_cast_root`) and by
/// `project_ordered_dict_root`. Qualified FieldRead `owner_root` values
/// (`rordereddict::RDict<…>`) stay outside this grammar so a field whose
/// type is that struct still intern as `SomeInstance`.
pub(crate) fn is_ordered_dict_root(root: &str) -> bool {
    let Some(inner) = strip_generic_one(root.trim(), "RDict<") else {
        return false;
    };
    split_generic_args(inner).len() >= 2
}

/// Strip `Wrapper<` prefix and matching `>` suffix from a type string,
/// returning the inner generic-args slice unchanged.  Returns `None` if
/// the prefix is absent OR the suffix is not `>`.
fn strip_generic_one<'a>(input: &'a str, prefix: &str) -> Option<&'a str> {
    input.strip_prefix(prefix).and_then(|s| s.strip_suffix('>'))
}

/// Inner of `Leaf<…>` or `path::Leaf<…>`. [`strip_generic_one`] only
/// matches an unqualified prefix; a Charon Result field is
/// `result::Result<T, E>` (`wrapper_inner` is the same leaf test and
/// rejects a comma, which Result always has).
fn strip_generic_leaf<'a>(input: &'a str, leaf: &str) -> Option<&'a str> {
    let (head, rest) = input.split_once('<')?;
    if !rest.ends_with('>') {
        return None;
    }
    let head_leaf = head.trim().rsplit("::").next().unwrap_or(head.trim());
    (head_leaf == leaf).then_some(&rest[..rest.len() - 1])
}

/// Type arguments of a `Result<T, E>` spelling, including
/// `result::Result<…>` / `core::result::Result<…>`. `None` when the
/// spelling is not that ADT.
fn result_generic_args(spelling: &str) -> Option<Vec<&str>> {
    adt_generic_args(spelling, "Result")
}

/// Type arguments of `Leaf<…>`, including `mod::Leaf<…>` /
/// `core::mod::Leaf<…>`. `None` when the spelling is not that ADT.
fn adt_generic_args<'a>(spelling: &'a str, leaf: &str) -> Option<Vec<&'a str>> {
    let t = spelling.trim();
    let mut search_from = 0usize;
    let start = loop {
        let rest = t.get(search_from..)?;
        let rel = rest.find(leaf)?;
        let start = search_from + rel;
        let after_leaf = start + leaf.len();
        if t.as_bytes().get(after_leaf) == Some(&b'<') && (start == 0 || t[..start].ends_with("::"))
        {
            break start;
        }
        search_from = start + 1;
    };
    let after = &t[start + leaf.len() + 1..];
    let bytes = after.as_bytes();
    let mut depth: i32 = 1;
    let mut end = None;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' | b')' | b']' => {
                if is_thin_arrow_gt(bytes, i) {
                    continue;
                }
                depth -= 1;
                if depth == 0 && b == b'>' {
                    end = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let end = end?;
    if !after[end + 1..].trim().is_empty() {
        return None;
    }
    Some(split_generic_args(&after[..end]))
}

/// `>` of a `->` token in a fn-pointer spelling, not a generic closer.
fn is_thin_arrow_gt(bytes: &[u8], i: usize) -> bool {
    bytes.get(i) == Some(&b'>') && i > 0 && bytes[i - 1] == b'-'
}

/// Inner of a one-arg transparent slot wrapper, including a qualified
/// path (`cell::UnsafeCell<RBigInt>`). The wrapper is the slot, not a
/// ClassDef (`nestedscope.py CellFamily.ever_mutated`). `RefCell<T>` is
/// not in this list: it is the cell class `RefCell::borrow` FieldReads
/// (`std_identity.rs` layout-present; same intern as `MutRef<T>`).
fn peel_transparent_slot_wrapper(field_ty: &str) -> Option<&str> {
    crate::fat_ptr_layout::wrapper_inner(
        field_ty,
        &[
            "Rc",
            "Arc",
            "Box",
            "Cell",
            "Pin",
            "NonNull",
            "NonZero",
            "MaybeUninit",
            "ManuallyDrop",
            "UnsafeCell",
            "Wrapping",
            "Reverse",
        ],
    )
}

/// Std-cell intern spelling whose harvested `value` row holds T inline
/// — [`crate::front::std_identity::std_cell_layout_present`], the same
/// verdict [`tyref_std_cell_class_root`] reads.
fn intern_rows_declare_value_field(
    reg: Option<&crate::front::StructFieldRegistry>,
    spelling: &str,
) -> bool {
    crate::front::std_identity::std_cell_layout_present(spelling, reg)
}

/// Payload T of a std cell that does not intern as the cell class:
/// no intern rows, or a pointer-valued `value` (`Ref` / `RefMut`).
/// Same layout verdict [`tyref_std_cell_payload_value_type`] uses:
/// intern rows of the nominal identity, not the TypeDecl kind. A
/// layout-present `RefCell` (inline `value`) returns None so the
/// caller intern's the cell class.
fn peel_std_cell_payload_if_not_layout_present<'a>(
    spelling: &'a str,
    reg: Option<&crate::front::StructFieldRegistry>,
) -> Option<&'a str> {
    if !crate::front::std_identity::is_std_cell_wrapper_path(spelling) {
        return None;
    }
    if intern_rows_declare_value_field(reg, spelling) {
        return None;
    }
    crate::fat_ptr_layout::wrapper_inner(spelling, &["RefCell", "RefMut", "Ref"])
}

/// `true` when intern rows include a `value` field that is T itself
/// (`UnsafeCell<T>` / T), not a pointer to T (`NonNull<T>`).
fn intern_rows_value_holds_payload_inline(rows: &[crate::front::semantic::FieldRow]) -> bool {
    crate::front::std_identity::intern_rows_hold_std_cell_payload_inline(Some(rows))
}

/// Intern a layout-present std cell (`is_std_cell_wrapper_path` and a
/// `value` field that holds T inline) and still walk T. A pointer-valued
/// `value` walks T without intern'ing the guard.
///
/// Harvest of the TypeDecl stores template rows whose payload is a type
/// var, so the type-string generic args are the instantiation T pass-1
/// must pre-intern.
fn collect_layout_present_cell_class(
    stripped: &str,
    reg: &crate::front::StructFieldRegistry,
    out: &mut Vec<String>,
) -> bool {
    if !crate::front::std_identity::is_std_cell_wrapper_path(stripped) {
        return false;
    }
    let Some(rows) = reg.intern_field_rows(stripped) else {
        return false;
    };
    if !rows.iter().any(|row| row.name == "value") {
        return false;
    }
    if intern_rows_value_holds_payload_inline(rows) {
        out.push(stripped.to_string());
    }
    for row in rows {
        collect_referenced_struct_names(&row.ty, reg, out);
    }
    let Some((_, rest)) = stripped.split_once('<') else {
        return true;
    };
    if !rest.ends_with('>') {
        return true;
    }
    for part in split_generic_args(&rest[..rest.len() - 1]) {
        collect_referenced_struct_names(part, reg, out);
    }
    true
}

/// The field-registry encoding of a Charon `RawPtr` node. A marker ADT
/// wrapping a pointer is a different constructor and does not match.
fn registry_ty_is_raw_ptr(ty: &str) -> bool {
    crate::front::std_identity::registry_ty_is_raw_ptr(ty)
}

/// Split a generic-args slice on top-level `,` boundaries, respecting
/// nested `<>` / `()` / `[]` depth.
fn split_generic_args(input: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::new();
    let mut depth: i32 = 0;
    let mut start: usize = 0;
    let bytes = input.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'<' | b'(' | b'[' => depth += 1,
            b'>' | b')' | b']' => {
                if is_thin_arrow_gt(bytes, i) {
                    continue;
                }
                depth -= 1;
            }
            b',' if depth == 0 => {
                let segment = input[start..i].trim();
                if !segment.is_empty() {
                    out.push(segment);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = input[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

/// RPython `hasattr(x, '_freeze_'); assert x._freeze_() is True`
/// (bookkeeper.py:332-333).
///
/// Returns `Ok(true)` when `_freeze_` is present and returns `True`;
/// `Ok(false)` when `_freeze_` is absent (caller falls through to the
/// instance / fallback branch); `Err` when `_freeze_` is present but
/// the invocation fails or returns something other than `True`
/// (mirrors the Python `assert x._freeze_() is True` AssertionError).
///
/// Upstream RPython runs the `_freeze_` body through real Python. The
/// Rust port routes through [`HostObject::call_host`], which handles
/// `NativeCallable` (test fixtures / bootstrap builtins register
/// these) directly and returns
/// [`HostCallError::RequiresFlowEvaluator`] for a `UserFunction`
/// body. The latter surfaces as an explicit
/// "host-graph evaluator not yet landed" `AnnotatorError`
/// rather than a generic call failure — this keeps the boundary
/// between host-executable and flowspace-required callables
/// discoverable at the callsite.
fn call_freeze_method(obj: &HostObject) -> Result<bool, AnnotatorError> {
    let method = match lookup_zero_arg_method(obj, "_freeze_")? {
        Some(m) => m,
        None => return Ok(false),
    };
    let result = method.call_host(&[]).map_err(|err| {
        AnnotatorError::new(match err {
            crate::flowspace::model::HostCallError::RequiresFlowEvaluator(q) => format!(
                "_freeze_() on {q:?} requires the host-graph evaluator \
                 (user function body cannot be executed host-side yet)"
            ),
            other => format!("_freeze_() call failed: {other}"),
        })
    })?;
    match result {
        ConstValue::Bool(true) => Ok(true),
        other => Err(AnnotatorError::new(format!(
            "_freeze_() must return True, got {other:?}"
        ))),
    }
}

/// RPython `if hasattr(x, '_cleanup_'): x._cleanup_()` (bookkeeper.py:341-342).
///
/// Fires the cleanup method for side-effects and ignores the return
/// value. Absence of `_cleanup_` is silently accepted. A `UserFunction`
/// body surfaces the same `host-graph evaluator` marker as
/// `call_freeze_method` so the two boundary limitations are visible
/// at a single grep point.
fn call_cleanup_method(obj: &HostObject) -> Result<(), AnnotatorError> {
    let Some(method) = lookup_zero_arg_method(obj, "_cleanup_")? else {
        return Ok(());
    };
    method.call_host(&[]).map(|_| ()).map_err(|err| {
        AnnotatorError::new(match err {
            crate::flowspace::model::HostCallError::RequiresFlowEvaluator(q) => format!(
                "_cleanup_() on {q:?} requires the host-graph evaluator \
                 (user function body cannot be executed host-side yet)"
            ),
            other => format!("_cleanup_() call failed: {other}"),
        })
    })
}

/// Helper: resolve a zero-arg method `name` on `obj`, binding `self`
/// where applicable (Instance / Module / Class host kinds).
///
/// Returns `Some(callable)` when the name is present and resolves to
/// a callable HostObject (BoundMethod or NativeCallable); `None`
/// otherwise. Non-callable attributes that would raise `TypeError`
/// at call time are deliberately returned as `Some` so
/// [`HostObject::call_host`] can surface the failure with the
/// upstream shape.
fn lookup_zero_arg_method(
    obj: &HostObject,
    name: &str,
) -> Result<Option<HostObject>, AnnotatorError> {
    use crate::flowspace::model::host_getattr;
    match host_getattr(obj, name) {
        Ok(ConstValue::HostObject(h)) => Ok(Some(h)),
        Ok(other) => Err(AnnotatorError::new(format!(
            "{} exists on {:?} but is not callable: {other:?}",
            name,
            obj.qualname()
        ))),
        Err(crate::flowspace::model::HostGetAttrError::Missing) => Ok(None),
        Err(crate::flowspace::model::HostGetAttrError::Unsupported) => Err(AnnotatorError::new(
            format!("{} lookup on {:?} is unsupported", name, obj.qualname()),
        )),
    }
}

/// RPython `CallOp.build_args(args_s)` dispatch by opname
/// (operation.py for `simple_call`, 699-701 for `call_args`).
///
/// `simple_call` wraps `args_s` in a flat `ArgumentsForTranslation`;
/// `call_args` reads the encoded call shape out of `args_s[0].const`
/// (`ConstValue::Tuple([Int(cnt), Tuple([Str(k0), …]), Bool(star)])`,
/// see `flowcontext::build_call_shape_constant`) and reconstructs a
/// CallShape + tail `args_s[1..]`.
// check_no_flags_on_instances walker (bookkeeper.py)

/// Entry point for the recursive sanity walk — inspects a `ClassDef`
/// and recurses through its attributes. `seen_classdefs` /
/// `seen_listitems` break cycles for attrs whose annotation cycles back.
fn check_no_flags_classdef(
    clsdef: &Rc<RefCell<ClassDef>>,
    seen_classdefs: &mut HashSet<ClassDefKey>,
    seen_listitems: &mut HashSet<usize>,
) {
    let key = ClassDefKey::from_classdef(clsdef);
    if !seen_classdefs.insert(key) {
        return;
    }
    let attrs_snapshot: Vec<SomeValue> = clsdef
        .borrow()
        .attrs
        .values()
        .map(|a| a.s_value.clone())
        .collect();
    for s_attr in attrs_snapshot {
        check_no_flags_value(&s_attr, seen_classdefs, seen_listitems);
    }
}

/// upstream `check_no_flags(SomeInstance | SomeList | SomeDict |
/// SomeTuple)` arms; recurses into container element types.
fn check_no_flags_value(
    s: &SomeValue,
    seen_classdefs: &mut HashSet<ClassDefKey>,
    seen_listitems: &mut HashSet<usize>,
) {
    match s {
        SomeValue::Instance(inst) => {
            assert!(
                inst.flags.is_empty(),
                "instance annotation with flags escaped to the heap"
            );
            if let Some(classdef) = &inst.classdef {
                check_no_flags_classdef(classdef, seen_classdefs, seen_listitems);
            }
        }
        SomeValue::List(list) => {
            let listitem = list.listdef.listitem_rc();
            check_no_flags_listitem(&listitem, seen_classdefs, seen_listitems);
        }
        SomeValue::Dict(dict) => {
            let dictkey = dict.dictdef.dictkey_rc();
            check_no_flags_listitem(&dictkey, seen_classdefs, seen_listitems);
            let dictvalue = dict.dictdef.dictvalue_rc();
            check_no_flags_listitem(&dictvalue, seen_classdefs, seen_listitems);
        }
        SomeValue::Tuple(tup) => {
            for item in &tup.items {
                check_no_flags_value(item, seen_classdefs, seen_listitems);
            }
        }
        _ => {}
    }
}

fn check_no_flags_listitem(
    li: &Rc<RefCell<super::listdef::ListItem>>,
    seen_classdefs: &mut HashSet<ClassDefKey>,
    seen_listitems: &mut HashSet<usize>,
) {
    let id = Rc::as_ptr(li) as usize;
    if !seen_listitems.insert(id) {
        return;
    }
    let s_value = li.borrow().s_value.clone();
    check_no_flags_value(&s_value, seen_classdefs, seen_listitems);
}

pub(crate) fn build_args_for_op(
    opname: &str,
    args_s: &[Option<SomeValue>],
) -> Result<ArgumentsForTranslation, AnnotatorError> {
    match opname {
        "simple_call" => Ok(super::argument::simple_args_opt(args_s.to_vec())),
        "call_args" => {
            if args_s.is_empty() {
                return Err(AnnotatorError::new(
                    "build_args_for_op(call_args): missing shape argument",
                ));
            }
            // RPython `call_args` puts a concrete shape Constant at
            // position 0; pyre's frontend mirrors this in
            // `flowcontext::build_call_shape_constant`, so position 0
            // is always bound (matched by the unwrap below — None
            // here is a producer bug).
            let shape_arg = args_s[0].as_ref().ok_or_else(|| {
                AnnotatorError::new("build_args_for_op(call_args): args_s[0] is unbound")
            })?;
            let shape_const = shape_arg.const_().ok_or_else(|| {
                AnnotatorError::new("build_args_for_op(call_args): args_s[0] is not a Constant")
            })?;
            let shape = call_shape_from_const(shape_const)?;
            // Position 0 was the shape Constant; remaining positions
            // may carry None for unbound caller args.
            let mut data_w: Vec<Option<SomeValue>> = Vec::with_capacity(args_s.len() - 1);
            data_w.extend_from_slice(&args_s[1..]);
            Ok(ArgumentsForTranslation::fromshape(&shape, data_w))
        }
        other => Err(AnnotatorError::new(format!(
            "build_args_for_op: unsupported call opname {other:?}"
        ))),
    }
}

/// Decode the `CallShape` tuple embedded in `call_args` operations.
/// Mirrors the encoding produced by
/// `flowcontext::build_call_shape_constant`:
/// `Tuple([Int(shape_cnt), Tuple([Str(key)*]), Bool(shape_star)])`.
fn call_shape_from_const(cv: &ConstValue) -> Result<CallShape, AnnotatorError> {
    let items = match cv {
        ConstValue::Tuple(items) => items,
        _ => {
            return Err(AnnotatorError::new(
                "call_shape_from_const: expected ConstValue::Tuple",
            ));
        }
    };
    if items.len() != 3 {
        return Err(AnnotatorError::new(
            "call_shape_from_const: tuple must have 3 elements",
        ));
    }
    let shape_cnt = match &items[0] {
        ConstValue::Int(n) => *n as usize,
        _ => {
            return Err(AnnotatorError::new(
                "call_shape_from_const: shape_cnt is not Int",
            ));
        }
    };
    let keys_tuple = match &items[1] {
        ConstValue::Tuple(k) => k,
        _ => {
            return Err(AnnotatorError::new(
                "call_shape_from_const: shape_keys is not Tuple",
            ));
        }
    };
    let mut shape_keys = Vec::with_capacity(keys_tuple.len());
    for k in keys_tuple {
        if let Some(s) = k.as_text() {
            shape_keys.push(s.to_string());
        } else {
            return Err(AnnotatorError::new(
                "call_shape_from_const: shape_keys element is not Str",
            ));
        }
    }
    let shape_star = match &items[2] {
        ConstValue::Bool(b) => *b,
        _ => {
            return Err(AnnotatorError::new(
                "call_shape_from_const: shape_star is not Bool",
            ));
        }
    };
    Ok(CallShape {
        shape_cnt,
        shape_keys,
        shape_star,
    })
}

/// RPython `getbookkeeper()` free function (bookkeeper.py).
///
/// ```python
/// def getbookkeeper():
///     try:
///         return TLS.bookkeeper
///     except AttributeError:
///         return None
/// ```
pub fn getbookkeeper() -> Option<Rc<Bookkeeper>> {
    super::model::TLS.with(|state| state.borrow().bookkeeper.clone())
}

/// RPython `immutablevalue(x)` free function (bookkeeper.py).
///
/// Delegates to [`Bookkeeper::immutablevalue`] on the thread-local
/// bookkeeper. Panics when called without a live bookkeeper — upstream
/// raises `AttributeError: 'NoneType' object has no attribute
/// 'immutablevalue'` in the same situation.
pub fn immutablevalue(x: &ConstValue) -> Result<SomeValue, AnnotatorError> {
    let bk = getbookkeeper().expect("immutablevalue() called without an active bookkeeper");
    bk.immutablevalue(x)
}

/// RPython `origin_of_meth(boundmeth)` (bookkeeper.py).
pub fn origin_of_meth(boundmeth: &HostObject) -> Result<(&HostObject, String), AnnotatorError> {
    let origin_class = boundmeth.bound_method_origin_class().ok_or_else(|| {
        AnnotatorError::new(format!(
            "could not match bound-method to attribute name: {boundmeth:?}"
        ))
    })?;
    let name = boundmeth.bound_method_name().ok_or_else(|| {
        AnnotatorError::new(format!(
            "could not match bound-method to attribute name: {boundmeth:?}"
        ))
    })?;
    Ok((origin_class, name.to_string()))
}

/// RPython `ishashable(x)` (bookkeeper.py).
pub fn ishashable(_x: &HostObject) -> bool {
    true
}

fn objectmodel_r_dict_class() -> Option<HostObject> {
    crate::flowspace::model::HOST_ENV.lookup_builtin("rpython.rlib.objectmodel.r_dict")
}

fn objectmodel_r_ordereddict_class() -> Option<HostObject> {
    crate::flowspace::model::HOST_ENV.lookup_builtin("rpython.rlib.objectmodel.r_ordereddict")
}

fn collections_ordered_dict_class() -> Option<HostObject> {
    crate::flowspace::model::HOST_ENV.lookup_builtin("OrderedDict")
}

/// `bookkeeper.py immutablevalue`: `is_r_dict = issubclass(tp, r_dict)` (r_ordereddict is a subclass).
fn is_objectmodel_r_dict_class(cls: &HostObject) -> bool {
    objectmodel_r_dict_class()
        .as_ref()
        .is_some_and(|r_dict| cls.is_subclass_of(r_dict))
}

/// `bookkeeper.py immutablevalue`: `tp is r_ordereddict`.
fn is_objectmodel_r_ordereddict_class(cls: &HostObject) -> bool {
    objectmodel_r_ordereddict_class()
        .as_ref()
        .is_some_and(|canonical| cls == canonical)
}

/// `issubclass(type(obj), r_dict)`; reached only after the exact-type gate.
pub(crate) fn is_objectmodel_r_dict_instance(obj: &HostObject) -> bool {
    obj.instance_class()
        .is_some_and(is_objectmodel_r_dict_class)
}

/// `bookkeeper.py immutablevalue`: `tp is r_dict or tp is OrderedDict or tp is r_ordereddict` (the host-instance half of the dict arm's exact-type gate).
fn is_prebuilt_dict_host_class(cls: &HostObject) -> bool {
    objectmodel_r_dict_class()
        .as_ref()
        .is_some_and(|canonical| cls == canonical)
        || objectmodel_r_ordereddict_class()
            .as_ref()
            .is_some_and(|canonical| cls == canonical)
        || collections_ordered_dict_class()
            .as_ref()
            .is_some_and(|canonical| cls == canonical)
}

/// Host instance whose type *is* `r_dict`, `OrderedDict`, or `r_ordereddict`.
pub(crate) fn is_prebuilt_dict_host_instance(obj: &HostObject) -> bool {
    obj.instance_class()
        .is_some_and(is_prebuilt_dict_host_class)
}

/// `bookkeeper.py immutablevalue`: `tp is OrderedDict or tp is r_ordereddict`.
fn is_prebuilt_ordered_dict_tp(x: &ConstValue) -> bool {
    match x {
        ConstValue::HostObject(obj) => obj.instance_class().is_some_and(|cls| {
            is_objectmodel_r_ordereddict_class(cls)
                || collections_ordered_dict_class()
                    .as_ref()
                    .is_some_and(|ordered| cls == ordered)
        }),
        _ => false,
    }
}

fn is_prebuilt_r_dict_tp(x: &ConstValue) -> bool {
    match x {
        ConstValue::HostObject(obj) => is_objectmodel_r_dict_instance(obj),
        _ => false,
    }
}

fn prebuilt_dict_cache_key(x: &ConstValue) -> Option<ImmutableCacheKey> {
    match x {
        ConstValue::List(l) => Some(ImmutableCacheKey::PrebuiltList(ListArcIdentity(l.clone()))),
        ConstValue::Dict(d) => Some(ImmutableCacheKey::PrebuiltDict(ArcIdentity(d.clone()))),
        ConstValue::HostObject(obj) => Some(ImmutableCacheKey::HostObject(obj.clone())),
        _ => None,
    }
}

fn host_instance_attr(obj: &HostObject, name: &str) -> Result<ConstValue, AnnotatorError> {
    obj.instance_get(name).map_err(|err| {
        AnnotatorError::new(format!(
            "Bookkeeper.immutablevalue(r_dict): getattr({name}) failed: {err:?}"
        ))
    })
}

fn r_dict_item_key(dictkeycontainer: &ConstValue) -> Result<ConstValue, AnnotatorError> {
    match dictkeycontainer {
        ConstValue::HostObject(container) => host_instance_attr(container, "key"),
        other => Err(AnnotatorError::new(format!(
            "Bookkeeper.immutablevalue(r_dict): _dict key is not _r_dictkey, got {other:?}"
        ))),
    }
}

fn prebuilt_dict_len(x: &ConstValue) -> Result<usize, AnnotatorError> {
    match x {
        ConstValue::Dict(items) => Ok(items.len()),
        ConstValue::HostObject(obj) if is_objectmodel_r_dict_instance(obj) => {
            match host_instance_attr(obj, "_dict")? {
                ConstValue::Dict(items) => Ok(items.len()),
                other => Err(AnnotatorError::new(format!(
                    "Bookkeeper.immutablevalue(r_dict): _dict is not a dict, got {other:?}"
                ))),
            }
        }
        other => Err(AnnotatorError::new(format!(
            "Bookkeeper.immutablevalue: expected a dict, got {other:?}"
        ))),
    }
}

fn prebuilt_dict_items(x: &ConstValue) -> Result<Vec<(ConstValue, ConstValue)>, AnnotatorError> {
    match x {
        ConstValue::Dict(items) => Ok(items.iter().map(|(k, v)| (k.clone(), v.clone())).collect()),
        ConstValue::HostObject(obj) if is_objectmodel_r_dict_instance(obj) => {
            let inner = host_instance_attr(obj, "_dict")?;
            let ConstValue::Dict(items) = inner else {
                return Err(AnnotatorError::new(format!(
                    "Bookkeeper.immutablevalue(r_dict): _dict is not a dict, got {inner:?}"
                )));
            };
            let mut out = Vec::with_capacity(items.len());
            for (dictkeycontainer, dictvalue) in items.iter() {
                out.push((r_dict_item_key(dictkeycontainer)?, dictvalue.clone()));
            }
            Ok(out)
        }
        other => Err(AnnotatorError::new(format!(
            "Bookkeeper.immutablevalue: expected a dict, got {other:?}"
        ))),
    }
}

/// RAII guard returned by [`Bookkeeper::at_position`]. Mirrors the
/// upstream `@contextmanager` exit — calls [`Bookkeeper::leave`] on
/// drop unless the fast-path at bookkeeper.py skipped the
/// initial enter.
pub(crate) struct PositionGuard {
    bk: Rc<Bookkeeper>,
    skip_leave: bool,
}

impl Drop for PositionGuard {
    fn drop(&mut self) {
        if !self.skip_leave {
            self.bk.leave();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::model::{SomeChar, SomeFloat, SomeValue};
    use crate::flowspace::model::GraphFunc;
    use rustpython_compiler::{Mode, compile as rp_compile};
    use rustpython_compiler_core::bytecode::ConstantData;

    fn bk() -> Rc<Bookkeeper> {
        Rc::new(Bookkeeper::new())
    }

    /// `listdef.py` `ListDef` / `bookkeeper.py` `getlistdef`: every Vec
    /// spelling projects as SomeList with the same item, and none mints
    /// a ClassDef (`getdesc` / `getuniqueclassdef`).
    fn assert_vec_u8_spellings_share_somelist(bk: &Rc<Bookkeeper>) {
        let spellings = ["Vec<u8>", "vec::Vec<u8>", "alloc::vec::Vec<u8>"];
        let items: Vec<SomeValue> = spellings
            .iter()
            .map(|spelling| match bk.project_struct_field_type(spelling) {
                SomeValue::List(list) => list.listdef.s_value(),
                other => panic!("{spelling} is SomeList (rlist ListDef), got {other:?}"),
            })
            .collect();
        assert!(
            matches!(&items[0], SomeValue::Integer(i) if i.unsigned),
            "Vec<u8> item is unsigned"
        );
        assert_eq!(items[0], items[1], "vec::Vec<u8> item matches Vec<u8>");
        assert_eq!(
            items[0], items[2],
            "alloc::vec::Vec<u8> item matches Vec<u8>"
        );
        for spelling in spellings {
            let _ = bk.intern_class_by_qualname(spelling);
        }
        assert!(
            bk.struct_root_classes()
                .keys()
                .all(|k| !crate::front::semantic::is_list_family_spelling(k)),
            "no interned class for a Vec list-family spelling"
        );
        assert!(
            bk.classdef_snapshot()
                .iter()
                .all(|cd| !crate::front::semantic::is_list_family_spelling(&cd.borrow().name)),
            "no ClassDef for a Vec list-family spelling (bookkeeper.py getdesc)"
        );
    }

    fn note_declared_gc(reg: &mut crate::front::StructFieldRegistry, names: &[&str]) {
        for name in names {
            reg.note_declared_gc_name(name);
        }
    }

    #[test]
    fn scalar_lltype_i64_follows_signed_size() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        assert_eq!(scalar_lltype_for("i64", 8), Some(LowLevelType::Signed));
        assert_eq!(
            scalar_lltype_for("i64", 4),
            Some(LowLevelType::SignedLongLong)
        );
        assert_eq!(scalar_lltype_for("u64", 8), Some(LowLevelType::Unsigned));
        assert_eq!(
            scalar_lltype_for("u64", 4),
            Some(LowLevelType::UnsignedLongLong)
        );
    }

    #[test]
    fn integer_annotation_for_spelling_carries_longlong_when_signed_is_four() {
        use crate::annotator::model::{KnownType, SomeValue};
        let SomeValue::Integer(i64_narrow) =
            integer_annotation_for_spelling("i64", 4).expect("i64")
        else {
            panic!("i64 is SomeInteger");
        };
        assert_eq!(i64_narrow.base.knowntype, KnownType::LongLong);
        assert!(!i64_narrow.unsigned);
        assert_eq!(
            integer_annotation_for_spelling("i64", 8).expect("i64"),
            crate::annotator::model::s_int()
        );
        assert_eq!(
            integer_annotation_for_spelling("isize", 4).expect("isize"),
            crate::annotator::model::s_int()
        );
        let SomeValue::Integer(u64_narrow) =
            integer_annotation_for_spelling("u64", 4).expect("u64")
        else {
            panic!("u64 is SomeInteger");
        };
        assert_eq!(u64_narrow.base.knowntype, KnownType::ULongLong);
        let book = bk();
        let signed_size = crate::layout::target_signed_size();
        assert_eq!(
            book.project_struct_field_type("i64"),
            integer_annotation_for_spelling("i64", signed_size).expect("i64")
        );
        assert_eq!(
            book.project_struct_field_type("u64"),
            integer_annotation_for_spelling("u64", signed_size).expect("u64")
        );
        assert_eq!(
            book.project_struct_field_type("isize"),
            crate::annotator::model::s_int()
        );
        assert_eq!(
            book.project_struct_field_type("usize"),
            crate::annotator::model::s_uint()
        );
    }

    #[test]
    fn flexible_gcarray_primitive_item_follows_scalar_lltype() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        assert_eq!(
            flexible_gcarray_primitive_item("[isize; 0]"),
            Some(LowLevelType::Signed)
        );
        assert_eq!(
            flexible_gcarray_primitive_item("[usize; 0]"),
            Some(LowLevelType::Unsigned)
        );
        assert_eq!(
            flexible_gcarray_primitive_item("[i64; 0]"),
            scalar_lltype("i64")
        );
        assert_eq!(
            flexible_gcarray_primitive_item("[u64; 0]"),
            scalar_lltype("u64")
        );
        assert_eq!(
            flexible_gcarray_primitive_item("[f64; 0]"),
            Some(LowLevelType::Float)
        );
    }

    #[test]
    fn set_immutable_fields_structs_stamps_interned_and_later_hosts() {
        use crate::annotator::classdesc::ClassDesc;
        use crate::model::ImmutableRank;

        let bk = bk();
        let interned = bk.intern_class_by_qualname("Q2ImmutHost");
        let mut by_struct = HashMap::new();
        let ranks = vec![
            ("code".to_string(), ImmutableRank::Immutable),
            ("name".to_string(), ImmutableRank::QuasiImmutable),
            ("closure".to_string(), ImmutableRank::ImmutableArray),
            ("defs_w".to_string(), ImmutableRank::QuasiImmutableArray),
        ];
        by_struct.insert("Q2ImmutHost".to_string(), ranks.clone());
        by_struct.insert("Q2ImmutHostLater".to_string(), ranks);
        bk.set_immutable_fields_structs(by_struct);

        fn stamped_texts(host: &HostObject) -> Vec<String> {
            match host.class_get("_immutable_fields_") {
                Some(ConstValue::List(items)) => items
                    .iter()
                    .map(|v| v.as_text().expect("byte str").to_string())
                    .collect(),
                other => panic!("expected ConstValue::List of byte strings, got {other:?}"),
            }
        }

        assert_eq!(
            stamped_texts(&interned),
            vec!["code", "name?", "closure[*]", "defs_w?[*]"]
        );

        let later = bk.intern_class_by_qualname("Q2ImmutHostLater");
        assert_eq!(
            stamped_texts(&later),
            vec!["code", "name?", "closure[*]", "defs_w?[*]"]
        );

        let desc = ClassDesc::new(&bk, interned, None, None, None).expect("ClassDesc");
        assert!(
            desc.borrow().immutable_fields.contains("name?"),
            "ClassDesc.immutable_fields={:?}",
            desc.borrow().immutable_fields
        );
    }

    #[test]
    fn atomic_ptr_projects_as_pointer_not_payload() {
        let bk = bk();
        assert!(
            matches!(
                bk.project_struct_field_type("AtomicPtr<f64>"),
                SomeValue::Integer(_)
            ),
            "AtomicPtr<f64> is *mut f64 (`llannotation.py lltype_to_annotation`)"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("std::sync::atomic::AtomicPtr<f64>"),
                SomeValue::Integer(_)
            ),
            "qualified AtomicPtr<f64> is *mut f64"
        );
    }

    #[test]
    fn project_struct_field_type_peels_qualified_cell_wrappers() {
        let bk = bk();
        assert!(
            matches!(
                bk.project_struct_field_type("Cell<bool>"),
                SomeValue::Bool(_)
            ),
            "Cell<bool> is the bool slot"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("cell::Cell<bool>"),
                SomeValue::Bool(_)
            ),
            "cell::Cell<bool> is the bool slot"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("core::cell::UnsafeCell<i64>"),
                SomeValue::Integer(_)
            ),
            "qualified UnsafeCell<i64> is the integer word"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("UnsafeCell<i64>"),
                SomeValue::Integer(_)
            ),
            "UnsafeCell<i64> is the integer word"
        );
    }

    #[test]
    fn collect_referenced_struct_names_reaches_payload_through_cell_value_row() {
        use crate::front::StructFieldRegistry;
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "cell::RefCell".to_string(),
            vec![
                ("borrow".to_string(), "i64".to_string()),
                (
                    "value".to_string(),
                    "cell::UnsafeCell<HiddenOnlyViaCell>".to_string(),
                ),
            ],
        );
        reg.fields.insert(
            "HiddenOnlyViaCell".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        let mut out = Vec::new();
        collect_referenced_struct_names("cell::RefCell<HiddenOnlyViaCell>", &reg, &mut out);
        assert!(
            out.iter().any(|n| n == "cell::RefCell<HiddenOnlyViaCell>"),
            "cell class intern's; out={out:?}"
        );
        assert!(
            out.iter().any(|n| n == "HiddenOnlyViaCell"),
            "value: UnsafeCell<T> peels to T; out={out:?}"
        );
    }

    #[test]
    fn collect_referenced_struct_names_reaches_payload_through_cell_type_args() {
        use crate::front::StructFieldRegistry;
        let mut reg = StructFieldRegistry::default();
        // Harvest of the generic TypeDecl stores type-var rows; T lives
        // only in the field spelling's instantiation suffix.
        reg.fields.insert(
            "cell::RefCell".to_string(),
            vec![
                ("borrow".to_string(), "i64".to_string()),
                ("value".to_string(), "cell::UnsafeCell<v0>".to_string()),
            ],
        );
        reg.fields.insert(
            "HiddenOnlyViaCellArgs".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        let mut out = Vec::new();
        collect_referenced_struct_names("cell::RefCell<HiddenOnlyViaCellArgs>", &reg, &mut out);
        assert!(
            out.iter()
                .any(|n| n == "cell::RefCell<HiddenOnlyViaCellArgs>"),
            "cell class intern's; out={out:?}"
        );
        assert!(
            out.iter().any(|n| n == "HiddenOnlyViaCellArgs"),
            "type-string generic args reach T when template rows name a type var; out={out:?}"
        );
    }

    #[test]
    fn collect_pointer_value_ref_walks_payload_without_interning_the_guard() {
        use crate::front::StructFieldRegistry;
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "cell::Ref".to_string(),
            vec![
                (
                    "value".to_string(),
                    "ptr::non_null::NonNull<HiddenOnlyViaRef>".to_string(),
                ),
                ("borrow".to_string(), "i64".to_string()),
            ],
        );
        reg.fields.insert(
            "HiddenOnlyViaRef".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        let mut out = Vec::new();
        collect_referenced_struct_names("cell::Ref<HiddenOnlyViaRef>", &reg, &mut out);
        assert!(
            !out.iter()
                .any(|n| n == "cell::Ref<HiddenOnlyViaRef>" || n.starts_with("cell::Ref<")),
            "pointer-valued Ref is not a cell class; out={out:?}"
        );
        assert!(
            out.iter().any(|n| n == "HiddenOnlyViaRef"),
            "NonNull<T> peels to T; out={out:?}"
        );
    }

    #[test]
    fn project_struct_field_type_does_not_keep_pointer_value_ref_instantiation() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "cell::Ref".to_string(),
            vec![
                (
                    "value".to_string(),
                    "ptr::non_null::NonNull<HiddenRefPayload>".to_string(),
                ),
                ("borrow".to_string(), "i64".to_string()),
            ],
        );
        reg.fields.insert(
            "HiddenRefPayload".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        match bk.project_struct_field_type("cell::Ref<HiddenRefPayload>") {
            SomeValue::Instance(inst) => {
                let name = inst
                    .classdef
                    .as_ref()
                    .expect("payload intern's")
                    .borrow()
                    .name
                    .clone();
                assert!(
                    name.contains("HiddenRefPayload") && !name.contains("cell::Ref"),
                    "pointer-valued Ref field is the payload, got {name}"
                );
            }
            other => panic!("pointer-valued Ref field projects the payload, got {other:?}"),
        }
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_interns_payload_reached_only_through_cell_field() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Owner".to_string(),
            vec![(
                "active".to_string(),
                "cell::RefCell<HiddenOnlyViaOwner>".to_string(),
            )],
        );
        reg.fields.insert(
            "cell::RefCell".to_string(),
            vec![
                ("borrow".to_string(), "i64".to_string()),
                ("value".to_string(), "cell::UnsafeCell<v0>".to_string()),
            ],
        );
        reg.fields.insert(
            "HiddenOnlyViaOwner".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        bk.getuniqueclassdef_for_struct_root("Owner")
            .expect("Owner intern's");
        let hidden = bk
            .getuniqueclassdef_for_struct_root("HiddenOnlyViaOwner")
            .expect("payload reachable only through the cell field intern's");
        assert!(
            hidden.borrow().attrs.contains_key("x"),
            "payload rows project after intern through the cell field"
        );
    }

    #[test]
    fn project_struct_field_type_keeps_layout_present_cell_class() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "cell::RefCell".to_string(),
            vec![
                ("borrow".to_string(), "i64".to_string()),
                (
                    "value".to_string(),
                    "cell::UnsafeCell<HiddenCellPayload>".to_string(),
                ),
            ],
        );
        reg.fields.insert(
            "HiddenCellPayload".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        match bk.project_struct_field_type("cell::RefCell<HiddenCellPayload>") {
            SomeValue::Instance(inst) => {
                let name = inst
                    .classdef
                    .as_ref()
                    .expect("cell class intern's")
                    .borrow()
                    .name
                    .clone();
                assert!(
                    name.contains("RefCell") && name.contains("HiddenCellPayload"),
                    "field of a layout-present cell is the cell class, got {name}"
                );
            }
            other => panic!("layout-present cell field intern's the cell class, got {other:?}"),
        }
    }

    #[test]
    fn project_struct_field_type_opaque_refcell_yields_payload_annotation() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // No RefCell rows: an opaque cell occupies T's bank
        // (`tyref_std_cell_payload_value_type`).
        reg.fields.insert(
            "HiddenOpaquePayload".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg.clone()));
        match bk.project_struct_field_type("cell::RefCell<Vec<u8>>") {
            SomeValue::List(_) | SomeValue::RustVec(_) => {}
            other => panic!("opaque RefCell<Vec<u8>> is the vec payload, got {other:?}"),
        }
        match bk.project_struct_field_type("cell::RefCell<HiddenOpaquePayload>") {
            SomeValue::Instance(inst) => {
                let name = inst
                    .classdef
                    .as_ref()
                    .expect("payload intern's")
                    .borrow()
                    .name
                    .clone();
                assert!(
                    name.contains("HiddenOpaquePayload") && !name.contains("RefCell"),
                    "opaque RefCell field is the payload, got {name}"
                );
            }
            other => panic!("opaque RefCell field is the payload, got {other:?}"),
        }
        let mut out = Vec::new();
        collect_referenced_struct_names("cell::RefCell<HiddenOpaquePayload>", &reg, &mut out);
        assert!(
            !out.iter().any(|n| n.contains("RefCell")),
            "opaque cell is not interned; out={out:?}"
        );
        assert!(
            out.iter().any(|n| n == "HiddenOpaquePayload"),
            "opaque cell collect reaches T; out={out:?}"
        );
    }

    #[test]
    fn generic_holder_with_value_field_keeps_template_intern_and_collect() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Holder".to_string(),
            vec![("value".to_string(), "v0".to_string())],
        );
        reg.fields.insert(
            "HolderPayload".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg.clone()));
        match bk.project_struct_field_type("Holder<HolderPayload>") {
            SomeValue::Instance(inst) => {
                let name = inst
                    .classdef
                    .as_ref()
                    .expect("template intern's")
                    .borrow()
                    .name
                    .clone();
                assert!(
                    name.contains("Holder") && !name.contains("HolderPayload"),
                    "non-std generic struct intern's the bare template, got {name}"
                );
            }
            other => panic!("expected Instance of Holder, got {other:?}"),
        }
        let mut out = Vec::new();
        collect_referenced_struct_names("Holder<HolderPayload>", &reg, &mut out);
        assert!(
            !out.iter()
                .any(|n| n.contains("HolderPayload") || n.contains('<')),
            "collect does not walk T through a non-std value field; out={out:?}"
        );
    }

    fn compiled_graph_func(src: &str, defaults: Vec<Constant>) -> GraphFunc {
        let code = rp_compile(src, Mode::Exec, "<test>", Default::default())
            .expect("compile should succeed");
        let inner = code
            .constants
            .iter()
            .find_map(|c| match c {
                ConstantData::Code { code } => Some(&**code),
                _ => None,
            })
            .expect("function body should be a code constant");
        GraphFunc::from_host_code(
            crate::flowspace::bytecode::HostCode::from_code(inner),
            Constant::new(ConstValue::Dict(Default::default())),
            defaults,
        )
    }

    #[test]
    fn check_no_flags_on_instances_accepts_empty_flags() {
        use crate::annotator::classdesc::{ClassDef, ClassDesc};
        let bk = bk();
        let pyobj = crate::flowspace::model::HostObject::new_class("pkg.A", vec![]);
        let desc = Rc::new(RefCell::new(ClassDesc::new_shell(
            &bk,
            pyobj,
            "pkg.A".into(),
        )));
        let classdef = ClassDef::new(&bk, &desc);
        bk.classdefs.borrow_mut().push(classdef);
        // No attrs, no SomeInstance carries flags — walker must not panic.
        bk.check_no_flags_on_instances();
    }

    #[test]
    fn crate_prefix_alias_uses_registered_llbc_crate_names() {
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            assert!(crate_prefix_struct_alias(
                "crate::pyframe::PyFrame",
                "pyre_interpreter::pyframe::PyFrame"
            ));
        });
        assert!(!crate_prefix_struct_alias("a::Frame", "b::a::Frame"));
        assert!(!crate_prefix_struct_alias(
            "crate::pyframe::PyFrame",
            "not_a_loaded_crate::pyframe::PyFrame"
        ));
    }

    #[test]
    fn immutablevalue_preserves_full_width_integer_known_types_and_constants() {
        use crate::annotator::model::{KnownType, SomeObjectTrait};

        for (value, expected_known, expected_nonneg) in [
            (
                ConstValue::Int128(i128::MIN),
                KnownType::LongLongLong,
                false,
            ),
            (ConstValue::Int128(i128::MAX), KnownType::LongLongLong, true),
            (
                ConstValue::UInt128(u128::MAX),
                KnownType::ULongLongLong,
                true,
            ),
            (ConstValue::UInt(u64::MAX), KnownType::Ruint, true),
        ] {
            let s = bk()
                .immutablevalue(&value)
                .expect("wide integer constant annotates");
            let SomeValue::Integer(integer) = s else {
                panic!("wide integer constant must annotate as SomeInteger")
            };
            assert_eq!(integer.knowntype(), expected_known);
            assert_eq!(integer.nonneg, expected_nonneg);
            assert_eq!(
                integer
                    .base
                    .const_box
                    .as_ref()
                    .map(|constant| &constant.value),
                Some(&value),
                "wide integer constant must remain lossless in the annotator"
            );
        }
    }

    #[test]
    #[should_panic(expected = "instance annotation with flags escaped to the heap")]
    fn check_no_flags_on_instances_panics_on_non_empty_flags() {
        use crate::annotator::classdesc::{ClassDef, ClassDesc};
        use crate::annotator::model::SomeInstance;
        let bk = bk();
        let pyobj = crate::flowspace::model::HostObject::new_class("pkg.A", vec![]);
        let desc = Rc::new(RefCell::new(ClassDesc::new_shell(
            &bk,
            pyobj,
            "pkg.A".into(),
        )));
        let classdef = ClassDef::new(&bk, &desc);
        // Plant an attribute whose value is a SomeInstance with
        // non-empty flags — upstream's assertion must fire.
        let mut flags = std::collections::BTreeMap::new();
        flags.insert("nonneg".to_string(), true);
        let bad = SomeValue::Instance(SomeInstance::new(Some(classdef.clone()), false, flags));
        let mut attrs_attr = crate::annotator::classdesc::Attribute::new("x");
        attrs_attr.s_value = bad;
        classdef
            .borrow_mut()
            .attrs
            .insert("x".to_string(), attrs_attr);
        bk.classdefs.borrow_mut().push(classdef);
        bk.check_no_flags_on_instances();
    }

    /// `class OperationError(Exception)`: the error carrier is minted as an
    /// `Exception` subclass whichever entry point mints it first, and a
    /// caught `Exception` narrowed to it and the carrier's own instances
    /// share one lattice.
    #[test]
    fn the_error_carrier_is_minted_as_an_exception_subclass() {
        for bases_entry in [false, true] {
            let bk = bk();
            bk.set_exception_carrier("error::PyErrorObject");
            let host = if bases_entry {
                bk.intern_class_by_qualname_with_bases("error::PyErrorObject", vec![])
            } else {
                bk.intern_class_by_qualname("error::PyErrorObject")
            };
            let carrier = bk.getuniqueclassdef(&host).expect("carrier classdef");
            let exception = bk
                .getuniqueclassdef(
                    &crate::flowspace::model::HOST_ENV
                        .lookup_exception_class("Exception")
                        .unwrap(),
                )
                .expect("Exception classdef");
            assert!(carrier.borrow().issubclass(&exception));
            let s_carrier = crate::annotator::model::SomeValue::Instance(
                crate::annotator::model::SomeInstance::new(
                    Some(carrier.clone()),
                    false,
                    Default::default(),
                ),
            );
            let s_exception = crate::annotator::model::SomeValue::Instance(
                crate::annotator::model::SomeInstance::new(
                    Some(exception.clone()),
                    false,
                    Default::default(),
                ),
            );
            assert_eq!(
                crate::annotator::model::unionof([&s_carrier, &s_exception]).unwrap(),
                s_exception
            );
        }
        // Another struct stays base-less.
        let bk = bk();
        bk.set_exception_carrier("error::PyErrorObject");
        let other = bk.intern_class_by_qualname("pyre_object::pyobject::PyObject");
        assert!(other.class_bases().map_or(true, |b| b.is_empty()));
    }

    #[test]
    fn the_error_carrier_handle_is_a_subclass_not_an_alias() {
        let bk = bk();
        bk.set_exception_carrier("error::PyErrorObject");
        bk.alias_exception_carrier_handle("error::PyError");
        let object = bk.exception_carrier_class().expect("object class");
        let handle = bk.intern_class_by_qualname("error::PyError");
        let handle_cd = bk.getuniqueclassdef(&handle).expect("handle classdef");
        let object_cd = bk.getuniqueclassdef(&object).expect("object classdef");
        assert!(
            !Rc::ptr_eq(&handle_cd, &object_cd),
            "the handle keeps its own ClassDef"
        );
        assert!(handle_cd.borrow().issubclass(&object_cd));
    }

    #[test]
    fn intern_class_stamps_the_declared_virtualizable_list() {
        crate::virtualizable_decl::register_virtualizable_declarations([(
            "Frame".to_string(),
            vec!["last_instr".to_string()],
        )]);
        let bk = bk();
        let host = bk.intern_class_by_qualname("Frame");
        let listed = host
            .class_get("_virtualizable_")
            .expect("the declared class carries _virtualizable_");
        let ConstValue::List(items) = listed else {
            panic!("_virtualizable_ must be a list");
        };
        assert!(
            items
                .iter()
                .any(|item| matches!(item, ConstValue::ByteStr(bytes) if bytes == b"last_instr"))
        );
        let classdesc = crate::annotator::classdesc::ClassDesc::new(
            &bk,
            host,
            Some("Frame".into()),
            None,
            None,
        )
        .expect("ClassDesc");
        assert!(
            !matches!(
                classdesc.borrow().get_param("_virtualizable_", None, true),
                ConstValue::None
            ),
            "classdesc.get_param('_virtualizable_') must see the class attribute"
        );
        crate::virtualizable_decl::register_virtualizable_declarations(std::iter::empty::<(
            String,
            Vec<String>,
        )>());
    }

    #[test]
    fn registered_struct_root_key_resolves_withdrawn_leaf() {
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            use crate::front::StructFieldRegistry;
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            let rows = vec![("last_instr".to_string(), "i64".to_string())];
            // Production dual-publishes the crate-relative and crate-included
            // spellings; counting them as two identities left the bare
            // `PYPYJIT_RED_TYPES` `PyFrame` unresolved. The crate name is
            // a loaded LLBC root (`register_local_crate_roots`), not a
            // hand-written list.
            reg.fields
                .insert("pyframe::PyFrame".to_string(), rows.clone());
            reg.fields
                .insert("pyre_interpreter::pyframe::PyFrame".to_string(), rows);
            bk.set_struct_fields(Rc::new(reg));
            assert_eq!(
                bk.registered_struct_root_key("PyFrame").as_deref(),
                Some("pyframe::PyFrame"),
                "bare PYPYJIT_RED_TYPES spelling must recover the unique qualified key"
            );
            assert_eq!(
                bk.registered_struct_root_key("pyframe::PyFrame").as_deref(),
                Some("pyframe::PyFrame")
            );
            assert_eq!(
                bk.registered_struct_root_key("pyre_interpreter::pyframe::PyFrame")
                    .as_deref(),
                Some("pyre_interpreter::pyframe::PyFrame")
            );
        });
    }

    #[test]
    fn gcref_type_spelling_is_the_declared_opaque_path() {
        assert!(is_gcref_type_spelling("GCREF"));
        assert!(is_gcref_type_spelling("GCREFOpaque"));
        assert!(is_gcref_type_spelling("*mut GCREFOpaque"));
        assert!(is_gcref_type_spelling("header::GCREFOpaque"));
        assert!(is_gcref_type_spelling("majit_gc::header::GCREF"));
        assert!(!is_gcref_type_spelling("gc_hook::GCREFOpaque"));
        assert!(!is_gcref_type_spelling("eval::GCREF"));
    }

    #[test]
    fn classdef_for_known_struct_root_interns_crate_stripped_against_crate_prefixed() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let rows = vec![("storage".to_string(), "i64".to_string())];
        reg.fields.insert(
            "pyre_object::celldict::ModuleDictStrategy".to_string(),
            rows.clone(),
        );
        reg.fields.insert("ModuleDictStrategy".to_string(), rows);
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .classdef_for_known_struct_root("celldict::ModuleDictStrategy")
            .expect("crate-stripped intern of crate-prefixed harvest");
        assert!(
            cd.borrow().attrs.contains_key("storage"),
            "intern_field_rows must project the crate-prefixed layout"
        );
    }

    #[test]
    fn classdef_for_known_struct_root_refuses_utf8str_harvest() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let str_rows = vec![
            ("hash".to_string(), "i64".to_string()),
            ("length".to_string(), "i64".to_string()),
        ];
        for root in [
            "unicodeobject::Utf8Str",
            "pyre_object::unicodeobject::Utf8Str",
            "Utf8Str",
            "bytesobject::BytesBlock",
            "pyre_object::bytesobject::BytesBlock",
        ] {
            reg.fields.insert(root.to_string(), str_rows.clone());
        }
        let owner_leaf = crate::front::mir::OWNER_ROOT_DECLARED_PATH
            .rsplit("::")
            .next()
            .unwrap();
        for root in [crate::front::mir::OWNER_ROOT_DECLARED_PATH, owner_leaf] {
            reg.fields.insert(
                root.to_string(),
                vec![("slot".to_string(), "usize".to_string())],
            );
        }
        let sum_roots = [
            "option::Option<NonNull<PyObject>>",
            "result::Result<*mut PyObject,PyError>",
        ];
        for root in sum_roots {
            reg.fields.insert(
                root.to_string(),
                vec![("__pos_0".to_string(), "i64".to_string())],
            );
        }
        reg.note_core_option_struct("option::Option");
        reg.note_core_result_struct("result::Result");
        let raw_roots = ["libffi::raw::ffi_cif", "libffi::raw::ffi_type"];
        for root in raw_roots {
            let leaf = root.rsplit("::").next().unwrap();
            reg.fields.insert(root.to_string(), str_rows.clone());
            reg.fields.insert(leaf.to_string(), str_rows.clone());
            reg.raw_word_owners.insert(root.to_string());
            reg.raw_word_owners.insert(leaf.to_string());
        }
        let items_root = "object_array::FixedObjectArray";
        {
            let leaf = items_root.rsplit("::").next().unwrap();
            let rows = vec![
                ("len".to_string(), "usize".to_string()),
                ("_items".to_string(), "[PyObjectRef; 0]".to_string()),
            ];
            reg.fields.insert(items_root.to_string(), rows.clone());
            reg.fields.insert(leaf.to_string(), rows);
        }
        bk.set_struct_fields(Rc::new(reg));
        let mut refused = vec![
            "unicodeobject::Utf8Str",
            "pyre_object::unicodeobject::Utf8Str",
            "Utf8Str",
            "bytesobject::BytesBlock",
            "pyre_object::bytesobject::BytesBlock",
            crate::front::mir::OWNER_ROOT_DECLARED_PATH,
            owner_leaf,
        ];
        for root in sum_roots
            .iter()
            .copied()
            .chain(raw_roots.iter().copied())
            .chain(std::iter::once(items_root))
        {
            refused.push(root);
            if let Some(leaf) = root.rsplit("::").next() {
                refused.push(leaf);
            }
        }
        for root in refused {
            assert!(
                bk.classdef_for_known_struct_root(root).is_none(),
                "{root} harvest rows must not intern a ClassDef"
            );
        }
    }

    #[test]
    fn classdef_intern_uses_declaration_kind_not_leaf_name() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // A GC instance whose intern leaf collides with a former name-list
        // entry still intern's: the declaration is not raw-word storage.
        reg.fields.insert(
            "eval::ffi_cif".to_string(),
            vec![
                ("header".to_string(), "i64".to_string()),
                ("storage".to_string(), "i64".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));
        assert!(
            bk.classdef_for_known_struct_root("eval::ffi_cif").is_some(),
            "a classed struct must intern even when its leaf matches a C type"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_interns_owner_root_new() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "rbigint::gc::RBigIntGcRoot".to_string(),
            vec![("slot".to_string(), "usize".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        assert!(
            bk.classdef_for_known_struct_root("rbigint::gc::RBigIntGcRoot")
                .is_none(),
            "return-stamp harvest must still refuse the owner-root handle"
        );
        let cd = bk
            .getuniqueclassdef_for_struct_root("rbigint::gc::RBigIntGcRoot")
            .expect("New of an owner-root handle interns a ClassDef");
        assert!(
            cd.borrow().attrs.contains_key("slot"),
            "New intern must project the owner-root layout"
        );
    }

    #[test]
    fn intern_owner_root_value_field_is_the_cell_word() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "rbigint::gc::RBigIntGcRoot".to_string(),
            vec![
                (
                    "value".to_string(),
                    "cell::UnsafeCell<rbigint::RBigInt>".to_string(),
                ),
                ("slot".to_string(), "usize".to_string()),
            ],
        );
        reg.fields.insert(
            "rbigint::RBigInt".to_string(),
            vec![
                ("_digits".to_string(), "*mut u8".to_string()),
                ("_size".to_string(), "i64".to_string()),
            ],
        );
        reg.fields.insert(
            "cell::UnsafeCell".to_string(),
            vec![("value".to_string(), "??TypeVar".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("rbigint::gc::RBigIntGcRoot")
            .expect("New of an owner-root handle interns a ClassDef");
        let s_value = cd
            .borrow()
            .attrs
            .get("value")
            .expect("value attr")
            .s_value
            .clone();
        let SomeValue::Instance(inst) = s_value else {
            panic!("value must be the cell word SomeInstance, got {s_value:?}");
        };
        let value_cd = inst
            .classdef
            .as_ref()
            .expect("cell word intern's RBigInt")
            .clone();
        let expected = bk
            .getuniqueclassdef_for_struct_root("rbigint::RBigInt")
            .expect("RBigInt intern");
        assert!(
            Rc::ptr_eq(&value_cd, &expected),
            "setattr of the cell word unions with interned RBigInt, got {}",
            value_cd.borrow().name
        );
        assert_ne!(
            value_cd.borrow().name,
            "cell::UnsafeCell",
            "UnsafeCell is the slot, not the interned field class"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_interns_fixed_object_array_new() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "object_array::FixedObjectArray".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                ("_items".to_string(), "[PyObjectRef; 0]".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));
        assert!(
            bk.classdef_for_known_struct_root("object_array::FixedObjectArray")
                .is_none(),
            "return-stamp harvest must still refuse FixedObjectArray"
        );
        let cd = bk
            .getuniqueclassdef_for_struct_root("object_array::FixedObjectArray")
            .expect("New of FixedObjectArray interns a ClassDef");
        assert!(
            cd.borrow().attrs.contains_key("len"),
            "New intern must project the FixedObjectArray layout"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_refuses_option_new() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option<NonNull<PyObject>>".to_string(),
            vec![("__pos_0".to_string(), "i64".to_string())],
        );
        harvest_class_identity(
            &mut reg,
            "option::Option",
            &["option::Option"],
            crate::front::semantic::LayoutKind::Record,
        );
        reg.note_core_option_struct("option::Option");
        bk.set_struct_fields(Rc::new(reg));
        assert!(
            bk.classdef_for_known_struct_root("option::Option")
                .is_none(),
            "return-stamp harvest must still refuse the Option template"
        );
        assert!(
            bk.classdef_for_known_struct_root("option::Option<NonNull<PyObject>>")
                .is_none(),
            "return-stamp harvest must still refuse an Option instantiation"
        );
        assert!(
            bk.getuniqueclassdef_for_struct_root("option::Option")
                .is_err(),
            "New of the Option template must not intern a ClassDef"
        );
        let declaration = bk
            .getuniqueclassdef_for_core_enum_decl_receiver("option::Option")
            .expect("the harvested TypeDecl identity resolves its declaration class");
        assert_eq!(declaration.borrow().name, "option::Option");
        assert!(declaration.borrow().attrs.contains_key("__discriminant"));
        let variant = bk
            .getuniqueclassdef_for_enum_variant("option::Option", "Some")
            .expect("the variant subclasses the declaration receiver");
        assert!(Rc::ptr_eq(
            variant.borrow().basedef.as_ref().expect("variant base"),
            &declaration,
        ));
        assert!(
            bk.getuniqueclassdef_for_struct_root("option::Option<NonNull<PyObject>>")
                .is_ok(),
            "New of an Option instantiation intern's a per-T ClassDef"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_refuses_typed_items_block() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "lltypesystem::rlist::TypedItemsBlock".to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        reg.note_declared_gc_name("lltypesystem::rlist::TypedItemsBlock");
        bk.set_struct_fields(Rc::new(reg));
        assert!(
            bk.getuniqueclassdef_for_struct_root("lltypesystem::rlist::TypedItemsBlock")
                .is_err(),
            "GcArray wrapper must not intern a ClassDef"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_refuses_object_items_block() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "object_array::ItemsBlock".to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[PyObjectRef; 0]".to_string()),
            ],
        );
        reg.note_declared_gc_name("object_array::ItemsBlock");
        bk.set_struct_fields(Rc::new(reg));
        assert!(
            bk.classdef_for_known_struct_root("object_array::ItemsBlock")
                .is_none(),
            "return-stamp harvest must not intern ItemsBlock"
        );
        assert!(
            bk.getuniqueclassdef_for_struct_root("object_array::ItemsBlock")
                .is_err(),
            "object-item GcArray wrapper must not intern a ClassDef"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_interior_index_is_plain_signed() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Interior".to_string(),
            vec![
                ("ptr".to_string(), "&()".to_string()),
                ("index".to_string(), "i64".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("Interior")
            .expect("Interior intern's a ClassDef");
        let s_index = super::super::classdesc::ClassDef::about_attribute(&cd, "index")
            .expect("Interior.index attr");
        match &s_index {
            SomeValue::Integer(i) => {
                assert!(!i.nonneg, "lltype index is Signed, unproved");
                assert!(!i.unsigned, "lltype index is Signed");
            }
            other => panic!("expected SomeInteger, got {other:?}"),
        }
        assert!(
            super::super::model::union(&s_index, &super::super::model::s_uint()).is_err(),
            "plain Signed does not unify with r_uint; writers convert first"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_interns_zst_strategy_singleton() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "dictmultiobject::EmptyDictStrategy".to_string(),
            Vec::<(String, String)>::new(),
        );
        reg.raw_word_owners
            .insert("dictmultiobject::EmptyDictStrategy".to_string());
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("dictmultiobject::EmptyDictStrategy")
            .expect("ZST strategy singleton intern's a prebuilt instance");
        assert_eq!(cd.borrow().name, "dictmultiobject::EmptyDictStrategy");
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_interns_raw_word_helper_new() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pycode::RootedSlotStore".to_string(),
            vec![
                ("scope".to_string(), "gc_roots::RootScope".to_string()),
                ("base".to_string(), "usize".to_string()),
            ],
        );
        reg.raw_word_owners
            .insert("pycode::RootedSlotStore".to_string());
        bk.set_struct_fields(Rc::new(reg));
        assert!(
            bk.classdef_for_known_struct_root("pycode::RootedSlotStore")
                .is_none(),
            "return-stamp harvest still skips a laid-out raw-word owner"
        );
        let cd = bk
            .getuniqueclassdef_for_struct_root("pycode::RootedSlotStore")
            .expect("New of RootedSlotStore intern's a ClassDef");
        assert!(
            cd.borrow().attrs.contains_key("base"),
            "New intern must project the RootedSlotStore layout"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_registers_by_identity_and_projects_fields() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "PyFrame".to_string(),
            vec![
                ("pycode".to_string(), "PyCode".to_string()),
                ("depth".to_string(), "i64".to_string()),
            ],
        );
        reg.fields.insert(
            "PyCode".to_string(),
            vec![("argcount".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let cd1 = bk
            .getuniqueclassdef_for_struct_root("PyFrame")
            .expect("PyFrame registers");
        // Identity: a second lookup returns the SAME ClassDef Rc — the
        // type-root string resolves to one interned host class object.
        let cd2 = bk
            .getuniqueclassdef_for_struct_root("PyFrame")
            .expect("PyFrame re-lookup");
        assert!(
            Rc::ptr_eq(&cd1, &cd2),
            "type-root resolves to one identity-keyed ClassDef"
        );

        // Orthodox registration: the ClassDef lands in
        // `bookkeeper.classdefs` (not a side-cache-only stub).
        let registered = bk.classdef_snapshot().iter().any(|c| Rc::ptr_eq(c, &cd1));
        assert!(
            registered,
            "ClassDef must be registered in bookkeeper.classdefs by identity"
        );

        // Instance attributes projected from the registry.
        {
            let g = cd1.borrow();
            let depth = g.attrs.get("depth").expect("depth attr projected");
            assert!(
                matches!(depth.s_value, SomeValue::Integer(_)),
                "i64 field -> SomeInteger"
            );
            let pycode = g.attrs.get("pycode").expect("pycode attr projected");
            assert!(
                matches!(pycode.s_value, SomeValue::Instance(_)),
                "struct-typed field -> SomeInstance(inner classdef)"
            );
        }

        // The transitively-referenced inner struct is ALSO registered
        // with its own fields projected (no attrs-empty inner stub).
        let inner = bk
            .getuniqueclassdef_for_struct_root("PyCode")
            .expect("PyCode registers");
        assert!(
            inner.borrow().attrs.contains_key("argcount"),
            "inner struct's own fields are projected too"
        );

        // Order-independent identity: the inner classdef reached through
        // `PyFrame.pycode` is the SAME Rc as the standalone `PyCode`
        // lookup.  With a single identity route there is no name-keyed
        // path that could mint a divergent unregistered stub.
        let pycode_via_field = {
            let g = cd1.borrow();
            match &g.attrs.get("pycode").expect("pycode attr").s_value {
                SomeValue::Instance(si) => si.classdef.clone(),
                _ => None,
            }
        };
        assert!(
            pycode_via_field
                .as_ref()
                .is_some_and(|c| Rc::ptr_eq(c, &inner)),
            "PyFrame.pycode inner classdef must be the same Rc as the standalone PyCode lookup"
        );
    }

    #[test]
    fn struct_root_names_skips_a_bare_leaf_alias_of_two_declarations() {
        use crate::front::StructFieldRegistry;

        let dup_a = majit_ir::descr::StructId::from_canonical("a::Dup");
        let dup_b = majit_ir::descr::StructId::from_canonical("b::Dup");
        let class_object = majit_ir::descr::StructId::from_canonical("charon_corpus::ClassObject");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                ("a::Dup".to_string(), Some(dup_a)),
                ("b::Dup".to_string(), Some(dup_b)),
                ("charon_corpus::ClassObject".to_string(), Some(class_object)),
                ("ClassObject".to_string(), Some(class_object)),
            ]));

        let dup_bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Dup".to_string(),
            vec![("left_f".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "b::Dup".to_string(),
            vec![("right_f".to_string(), "u64".to_string())],
        );
        reg.fields.insert(
            "Dup".to_string(),
            vec![("left_f".to_string(), "i64".to_string())],
        );
        dup_bk.set_struct_fields(Rc::new(reg));
        assert_eq!(
            dup_bk.struct_root_names(),
            vec!["a::Dup".to_string(), "b::Dup".to_string()]
        );

        let crate_root_bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "charon_corpus::ClassObject".to_string(),
            vec![("kind".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "ClassObject".to_string(),
            vec![("kind".to_string(), "i64".to_string())],
        );
        crate_root_bk.set_struct_fields(Rc::new(reg));
        let names = crate_root_bk.struct_root_names();
        assert!(
            names.iter().any(|n| n == "ClassObject"),
            "crate-root identity keeps the leaf, got {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "charon_corpus::ClassObject"),
            "crate-root qualified key is kept, got {names:?}"
        );
    }

    /// Harvest `class_identity` of one declaration: the crate-stripped
    /// `mapdict::AbstractAttribute`, its crate-prefix spelling, and the
    /// bare leaf intern as one ClassDef. `MapRef` = `*const
    /// AbstractAttribute`; `pbc_call` of the harvested `get_map` family
    /// unions those returns (`Bookkeeper.getdesc`).
    #[test]
    fn intern_class_unifies_abstract_attribute_spellings_via_class_identity() {
        use crate::front::StructFieldRegistry;

        let identity = "mapdict::AbstractAttribute";
        let aliases = [
            "AbstractAttribute",
            "mapdict::AbstractAttribute",
            "pyre_object::mapdict::AbstractAttribute",
        ];
        let rows = vec![("terminator".to_string(), "usize".to_string())];
        for order in [
            [aliases[0], aliases[1], aliases[2]],
            [aliases[1], aliases[2], aliases[0]],
            [aliases[2], aliases[0], aliases[1]],
        ] {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            for alias in aliases {
                reg.fields.insert(alias.to_string(), rows.clone());
            }
            harvest_class_identity(
                &mut reg,
                identity,
                &aliases,
                crate::front::semantic::LayoutKind::Record,
            );
            bk.set_struct_fields(Rc::new(reg));

            let first = bk.intern_class_by_qualname(order[0]);
            let second = bk.intern_class_by_qualname(order[1]);
            let third = bk.intern_class_by_qualname(order[2]);
            assert_eq!(first, second, "one host, intern order {:?}", order);
            assert_eq!(second, third, "one host, intern order {:?}", order);
            for alias in aliases {
                assert_eq!(
                    bk.intern_class_key(alias),
                    identity,
                    "{alias} intern key is the declaration spelling"
                );
            }
            let first_cd = bk.getuniqueclassdef(&first).expect("first classdef");
            let second_cd = bk.getuniqueclassdef(&second).expect("second classdef");
            let third_cd = bk.getuniqueclassdef(&third).expect("third classdef");
            assert!(
                Rc::ptr_eq(&first_cd, &second_cd) && Rc::ptr_eq(&second_cd, &third_cd),
                "pbc_call union of MapRef returns needs one AbstractAttribute ClassDef, order {:?}",
                order
            );
        }
    }

    /// Nested `module::struct::Code::Int` is a distinct declaration from
    /// bare `Int`. Harvest writes two identities; intern must not merge them.
    #[test]
    fn intern_class_keeps_nested_code_int_apart_from_bare_int() {
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let rows = vec![("n".to_string(), "i64".to_string())];
        reg.fields.insert("Int".to_string(), rows.clone());
        reg.fields
            .insert("module::struct::Code::Int".to_string(), rows);
        harvest_class_identity(
            &mut reg,
            "Int",
            &["Int"],
            crate::front::semantic::LayoutKind::Record,
        );
        harvest_class_identity(
            &mut reg,
            "module::struct::Code::Int",
            &["module::struct::Code::Int"],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));
        let bare = bk.intern_class_by_qualname("Int");
        let nested = bk.intern_class_by_qualname("module::struct::Code::Int");
        assert_ne!(bare, nested, "Code::Int must not steal Int");
        assert_eq!(bk.intern_class_key("Int"), "Int");
        assert_eq!(
            bk.intern_class_key("module::struct::Code::Int"),
            "module::struct::Code::Int"
        );
        let bare_cd = bk.getuniqueclassdef(&bare).expect("Int classdef");
        let nested_cd = bk.getuniqueclassdef(&nested).expect("Code::Int classdef");
        assert!(!Rc::ptr_eq(&bare_cd, &nested_cd));
    }

    #[test]
    fn range_inclusive_instantiations_keep_start_apart() {
        // Product prologue pre-mints the unsuffixed template, then
        // `new__spec_i64` / `new__spec_char` setattr `start`. Locating
        // `start` on a shared parent merges Integer ∪ UnicodeCodePoint
        // (`ClassDef.generalize_attr` / `locate_attribute`).
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInteger, SomeUnicodeCodePoint, SomeValue};
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let rows = vec![
            ("start".to_string(), "??TypeVar#0".to_string()),
            ("end".to_string(), "??TypeVar#0".to_string()),
            ("exhausted".to_string(), "bool".to_string()),
        ];
        reg.fields
            .insert("core::ops::range::RangeInclusive".to_string(), rows.clone());
        reg.fields.insert("RangeInclusive".to_string(), rows);
        reg.foreign_body_roots.push("core".to_string());
        bk.set_struct_fields(Rc::new(reg));

        {
            let _parent = bk
                .getuniqueclassdef_for_struct_root("RangeInclusive")
                .expect("RangeInclusive template");
            let cd_i64 = bk
                .getuniqueclassdef_for_struct_root("RangeInclusive<i64>")
                .expect("RangeInclusive<i64>");
            let cd_char = bk
                .getuniqueclassdef_for_struct_root("RangeInclusive<char>")
                .expect("RangeInclusive<char>");
            assert!(
                !Rc::ptr_eq(&cd_i64, &cd_char),
                "instantiations must not share one ClassDef"
            );
            let signed = SomeValue::Integer(SomeInteger::new(true, false));
            let ch = SomeValue::UnicodeCodePoint(SomeUnicodeCodePoint::new(false));
            ClassDef::generalize_attr(&cd_i64, "start", Some(signed)).expect("i64 start");
            ClassDef::generalize_attr(&cd_char, "start", Some(ch)).expect("char start");
            assert!(
                matches!(
                    cd_i64.borrow().attrs.get("start").map(|a| &a.s_value),
                    Some(SomeValue::Integer(_))
                ),
                "RangeInclusive<i64>.start must stay Integer"
            );
            assert!(
                matches!(
                    cd_char.borrow().attrs.get("start").map(|a| &a.s_value),
                    Some(SomeValue::UnicodeCodePoint(_))
                ),
                "RangeInclusive<char>.start must stay UnicodeCodePoint"
            );
        }
    }

    #[test]
    fn compiler_constant_payload_types_project_without_lattice_bottom() {
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "CodeObject".to_string(),
            vec![("max_stackdepth".to_string(), "u32".to_string())],
        );
        reg.fields.insert(
            "num_complex::Complex".to_string(),
            vec![
                ("re".to_string(), "f64".to_string()),
                ("im".to_string(), "f64".to_string()),
            ],
        );
        reg.fields.insert(
            "Complex".to_string(),
            reg.fields["num_complex::Complex"].clone(),
        );
        bk.set_struct_fields(Rc::new(reg));

        assert!(
            matches!(bk.project_struct_field_type("BigInt"), SomeValue::Instance(ref s) if s.classdef.is_none()),
            "dependency-opaque compiler BigInt remains one GC reference"
        );
        assert!(
            matches!(bk.project_struct_field_type("fn"), SomeValue::Impossible),
            "a bare fn field is lattice bottom, not SomePtr"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>"),
                SomeValue::Impossible
            ),
            "a Rust fn-pointer spelling seeds Impossible"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("Option<fn() -> i64>"),
                SomeValue::Impossible
            ),
            "Option<fn> field stays Impossible until setattr"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("option::Option<fn() -> i64>"),
                SomeValue::Impossible
            ),
            "option::Option<fn> field stays Impossible until setattr"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("Wtf8Buf"),
                SomeValue::String(_)
            ),
            "Wtf8Buf shares the immutable string annotation"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("dyn DictStrategy"),
                SomeValue::Tuple(_)
            ),
            "bare dyn Trait layout is two_word_fat_struct, not InstanceNone"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("&'static dyn DictStrategy"),
                SomeValue::Tuple(_)
            ),
            "fat &dyn Trait layout is two_word_fat_struct"
        );
        assert!(
            matches!(bk.project_struct_field_type("&dyn"), SomeValue::Tuple(_)),
            "unresolved-trait &dyn layout is two_word_fat_struct"
        );

        let SomeValue::Instance(complex) = bk.project_struct_field_type("Complex<f64>") else {
            panic!("Complex<f64> must project to its registered struct class")
        };
        let complex_cd = complex.classdef.expect("Complex classdef");
        let projected_complex = bk
            .getuniqueclassdef_for_struct_root("num_complex::Complex")
            .expect("Complex rows project");
        assert!(Rc::ptr_eq(&complex_cd, &projected_complex));
        let complex_attrs = &complex_cd.borrow().attrs;
        assert!(matches!(
            complex_attrs.get("re").map(|a| &a.s_value),
            Some(SomeValue::Float(_))
        ));
        assert!(matches!(
            complex_attrs.get("im").map(|a| &a.s_value),
            Some(SomeValue::Float(_))
        ));

        let SomeValue::Instance(code) =
            bk.project_struct_field_type("Box<CodeObject<ConstantData>>")
        else {
            panic!("concrete CodeObject instantiation must use the template class")
        };
        let code_cd = code.classdef.expect("CodeObject classdef");
        let template = bk
            .getuniqueclassdef_for_struct_root("CodeObject")
            .expect("CodeObject template classdef");
        assert!(
            code_cd.borrow().attrs.contains_key("max_stackdepth"),
            "template rows must be projected onto the concrete generic use"
        );
        assert!(
            Rc::ptr_eq(&code_cd, &template),
            "RPython has one CodeObject class, not per-generic classdefs"
        );
    }

    #[test]
    fn fn_ptr_spellings_of_one_rust_type_share_one_functype() {
        use crate::annotator::model::SomeValue;
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, PtrTarget};
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let with_ref = "fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>";
        let stripped = "fn([PyObjectRef]) -> Result<PyObjectRef, PyError>";
        let a = fn_ptr_somevalue_for_spelling(with_ref).expect("ref spelling is a fn pointer");
        let b = fn_ptr_somevalue_for_spelling(stripped).expect("stripped spelling is a fn pointer");
        let SomeValue::Ptr(pa) = &a else {
            panic!("ref spelling must seed SomePtr, got {a:?}");
        };
        let SomeValue::Ptr(pb) = &b else {
            panic!("stripped spelling must seed SomePtr, got {b:?}");
        };
        assert_eq!(
            pa.ll_ptrtype, pb.ll_ptrtype,
            "one Rust fn type is one FuncType (`getfunctionptr`)"
        );
        let expected = FuncType {
            args: vec![OBJECTPTR.clone()],
            result: OBJECTPTR.clone(),
        };
        assert_eq!(
            pa.ll_ptrtype.TO,
            PtrTarget::Func(expected),
            "BuiltinCodeFn args/result rtype as OBJECTPTR (`valuetype_to_lltype` / `return_token_to_lltype`)"
        );
        crate::annotator::model::union(&a, &b)
            .expect("equal FuncTypes union (`llannotation.py` SomePtr.union)");
        let option_spelling = "Option<fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>>";
        let c = fn_ptr_somevalue_for_spelling(option_spelling)
            .expect("Option of that fn type is the same pointer");
        let SomeValue::Ptr(pc) = &c else {
            panic!("Option<fn> spelling must seed SomePtr, got {c:?}");
        };
        assert_eq!(
            pa.ll_ptrtype, pc.ll_ptrtype,
            "Option wrapping does not change FuncType (`getfunctionptr`)"
        );
        crate::annotator::model::union(&a, &c)
            .expect("Option<fn(ARGS)->RET> unions with fn(ARGS)->RET");
        let empty = raw_fn_ptr_somevalue();
        assert!(
            crate::annotator::model::union(&empty, &a).is_err(),
            "distinct FuncTypes must not union; the seed is the signature, not a merge of pointer types"
        );
    }

    #[test]
    fn fn_ptr_result_lltype_follows_callee_return_valuetype() {
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, LowLevelType, PtrTarget};
        use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let math = fn_ptr_somevalue_for_spelling("fn(f64) -> Result<f64, MathError>")
            .expect("math Result is a fn pointer");
        let SomeValue::Ptr(p_math) = &math else {
            panic!("math spelling must seed SomePtr, got {math:?}");
        };
        assert_eq!(
            p_math.ll_ptrtype.TO,
            PtrTarget::Func(FuncType {
                args: vec![LowLevelType::Float],
                result: OBJECTPTR.clone(),
            }),
            "a non-carrier Result stays the ADT (`getfunctionptr` of that return annotation)"
        );

        let bk = bk();
        bk.set_exception_carrier("error::PyErrorObject");
        bk.alias_exception_carrier_handle("error::PyError");
        let unit = fn_ptr_somevalue_for_spelling_in("fn() -> Result<(), PyError>", Some(&bk))
            .expect("carrier Result is a fn pointer");
        let SomeValue::Ptr(p_unit) = &unit else {
            panic!("unit spelling must seed SomePtr, got {unit:?}");
        };
        assert_eq!(
            p_unit.ll_ptrtype.TO,
            PtrTarget::Func(FuncType {
                args: vec![],
                result: LowLevelType::Void,
            }),
            "carrier Result<(), E> is Void (`getcallable` of the success return)"
        );
        let signed =
            fn_ptr_somevalue_for_spelling_in("fn() -> Result<i64, error::PyError>", Some(&bk))
                .expect("carrier i64 Result is a fn pointer");
        let SomeValue::Ptr(p_signed) = &signed else {
            panic!("signed spelling must seed SomePtr, got {signed:?}");
        };
        assert_eq!(
            p_signed.ll_ptrtype.TO,
            PtrTarget::Func(FuncType {
                args: vec![],
                result: LowLevelType::Signed,
            }),
            "carrier Result<i64, E> is Signed (`valuetype_to_lltype` of the payload)"
        );

        let is_synth_s = |err: &str| {
            crate::front::llbc_hints::exception_class_enum_path_matches("synth::S", err)
        };
        let sum_signed = |spelling: &str| {
            func_type_from_fn_spelling(spelling, &|_| false, &is_synth_s)
                .unwrap_or_else(|| panic!("{spelling} is a fn pointer"))
                .result
        };
        assert_eq!(
            sum_signed("fn() -> Result<i64, synth::S>"),
            LowLevelType::Signed,
            "an exception sum returns the Ok payload (`getfunctionptr`)"
        );
        assert_eq!(
            sum_signed("fn() -> Result<i64, fixture::synth::S>"),
            LowLevelType::Signed,
            "the crate-qualified path is the same declaration"
        );
        assert_eq!(
            sum_signed("fn() -> Result<i64, other::S>"),
            OBJECTPTR.clone(),
            "another module's S is not this sum"
        );
        assert_eq!(
            func_type_from_fn_spelling("fn() -> Result<i64, Plain>", &|_| false, &|_| false)
                .expect("plain Result is a fn pointer")
                .result,
            OBJECTPTR.clone(),
            "a non-sum non-carrier ADT error stays OBJECTPTR"
        );
        assert_eq!(
            func_type_from_fn_spelling("fn() -> Result<i64, synth::S>", &|_| false, &|_| false)
                .expect("sum spelling without the predicate")
                .result,
            OBJECTPTR.clone(),
            "the carrier predicate does not treat a sum as the carrier"
        );

        let _path_origins = crate::test_support::register_struct_origins_serialized(
            std::collections::HashMap::new(),
        );
        for spelling in [
            "fn() -> path::PathBuf",
            "fn() -> std::path::PathBuf",
            "fn() -> std::ffi::OsString",
            "fn() -> std::ffi::os_str::OsString",
        ] {
            let s = fn_ptr_somevalue_for_spelling(spelling)
                .unwrap_or_else(|| panic!("{spelling}: fn-pointer spelling"));
            let SomeValue::Ptr(p) = &s else {
                panic!("{spelling}: must seed SomePtr, got {s:?}");
            };
            assert_eq!(
                p.ll_ptrtype.TO,
                PtrTarget::Func(FuncType {
                    args: vec![],
                    result: STRPTR.clone(),
                }),
                "{spelling}: FUNC.RESULT is STRPTR (`rpath.py` s_Str0 / `rstr.py` one string type)"
            );
        }
        assert_eq!(
            func_type_from_fn_spelling("fn() -> PathBuf", &|_| false, &|_| false)
                .expect("bare PathBuf is a fn pointer")
                .result,
            OBJECTPTR.clone(),
            "a bare PathBuf leaf is not rpath.py s_Str0"
        );
        majit_ir::descr::register_struct_origins(std::collections::HashMap::from([(
            "PathBuf".to_string(),
            "path".to_string(),
        )]));
        assert_eq!(
            func_type_from_fn_spelling("fn() -> PathBuf", &|_| false, &|_| false)
                .expect("resolved PathBuf is a fn pointer")
                .result,
            STRPTR.clone(),
            "a CAST PathBuf leaf resolves through TypeDecl struct_origins"
        );
        majit_ir::descr::register_struct_origins(std::collections::HashMap::new());
        let arg = fn_ptr_somevalue_for_spelling("fn(path::PathBuf) -> ()")
            .expect("PathBuf arg spelling is a fn pointer");
        let SomeValue::Ptr(p_arg) = &arg else {
            panic!("PathBuf arg must seed SomePtr, got {arg:?}");
        };
        assert_eq!(
            p_arg.ll_ptrtype.TO,
            PtrTarget::Func(FuncType {
                args: vec![STRPTR.clone()],
                result: LowLevelType::Void,
            }),
            "PathBuf arg is STRPTR (`rpath.py` s_Str0)"
        );
    }

    #[test]
    fn fn_ptr_spelling_gcrefopaque_result_is_gcref() {
        use crate::translator::rtyper::lltypesystem::lltype::{
            FuncType, GCREF, LowLevelType, PtrTarget,
        };

        let expected = FuncType {
            args: vec![LowLevelType::Unsigned, LowLevelType::Unsigned],
            result: GCREF.clone(),
        };
        for spelling in [
            "fn(u32, usize) -> *mut GCREFOpaque",
            "fn(u32, usize) -> *mut header::GCREFOpaque",
            "fn(u32, usize) -> *mut majit_gc::header::GCREFOpaque",
            "fn(u32, usize) -> GCREF",
            "unsafe fn(u32, usize) -> *mut GCREFOpaque",
        ] {
            let s = fn_ptr_somevalue_for_spelling(spelling)
                .unwrap_or_else(|| panic!("{spelling}: fn-pointer spelling"));
            let SomeValue::Ptr(p) = &s else {
                panic!("{spelling}: must seed SomePtr, got {s:?}");
            };
            assert_eq!(
                p.ll_ptrtype.TO,
                PtrTarget::Func(expected.clone()),
                "{spelling}: FUNC.RESULT is GCREF (`llmemory.py` GCREF = Ptr(GCREFOpaque))"
            );
        }

        let bool_slot =
            fn_ptr_somevalue_for_spelling("unsafe fn(u32, usize, *mut bool) -> *mut GCREFOpaque")
                .expect("*mut bool slot spelling is a fn pointer");
        let SomeValue::Ptr(p) = &bool_slot else {
            panic!("*mut bool slot must seed SomePtr, got {bool_slot:?}");
        };
        assert_eq!(
            p.ll_ptrtype.TO,
            PtrTarget::Func(FuncType {
                args: vec![
                    LowLevelType::Unsigned,
                    LowLevelType::Unsigned,
                    crate::translator::rtyper::lltypesystem::rffi::CArrayPtr(LowLevelType::Bool),
                ],
                result: GCREF.clone(),
            }),
            "*mut bool FUNC arg is CArrayPtr(Bool); RESULT GCREFOpaque is GCREF"
        );

        let cell = FuncType {
            args: vec![
                LowLevelType::Unsigned,
                LowLevelType::Unsigned,
                crate::translator::rtyper::lltypesystem::rffi::CArrayPtr(GCREF.clone()),
                crate::translator::rtyper::lltypesystem::rffi::CArrayPtr(LowLevelType::Bool),
            ],
            result: GCREF.clone(),
        };
        for spelling in [
            "unsafe fn(u32, usize, *mut GCREF, *mut bool) -> GCREF",
            "unsafe fn(u32, usize, *mut GcRef, *mut bool) -> GcRef",
        ] {
            let s = fn_ptr_somevalue_for_spelling(spelling)
                .unwrap_or_else(|| panic!("{spelling}: fn-pointer spelling"));
            let SomeValue::Ptr(p) = &s else {
                panic!("{spelling}: must seed SomePtr, got {s:?}");
            };
            assert_eq!(
                p.ll_ptrtype.TO,
                PtrTarget::Func(cell.clone()),
                "{spelling}: *mut GCREF / *mut GcRef FUNC arg is CArrayPtr(GCREF)"
            );
        }
        let opaque = fn_ptr_somevalue_for_spelling(
            "unsafe fn(u32, usize, *mut GCREFOpaque, *mut bool) -> *mut GCREFOpaque",
        )
        .expect("opaque spelling is a fn pointer");
        let SomeValue::Ptr(p_opaque) = &opaque else {
            panic!("*mut GCREFOpaque slot must seed SomePtr, got {opaque:?}");
        };
        assert_eq!(
            p_opaque.ll_ptrtype.TO,
            PtrTarget::Func(FuncType {
                args: vec![
                    LowLevelType::Unsigned,
                    LowLevelType::Unsigned,
                    GCREF.clone(),
                    crate::translator::rtyper::lltypesystem::rffi::CArrayPtr(LowLevelType::Bool),
                ],
                result: GCREF.clone(),
            }),
            "*mut GCREFOpaque FUNC arg is the GCREF word"
        );
    }

    #[test]
    fn fn_ptr_cell_pointer_spelling_matches_tyref_classifier() {
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
        use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;

        for spelling in ["&mut bool", "*mut bool", "*const bool"] {
            assert_eq!(
                fn_ptr_cell_pointer_lltype(spelling),
                Some(CArrayPtr(LowLevelType::Bool)),
                "{spelling} is CArrayPtr(Bool)"
            );
        }
        for spelling in [
            "*mut GCREF",
            "*const GCREF",
            "*mut GcRef",
            "*mut majit_ir::GcRef",
        ] {
            assert_eq!(
                fn_ptr_cell_pointer_lltype(spelling),
                Some(CArrayPtr(GCREF.clone())),
                "{spelling} is CArrayPtr(GCREF)"
            );
        }
        for spelling in ["&bool", "& GCREF", "&mut GCREF", "&GcRef", "&mut GcRef"] {
            assert_eq!(
                fn_ptr_cell_pointer_lltype(spelling),
                None,
                "{spelling} is not a cell pointer"
            );
        }
    }

    #[test]
    fn project_struct_field_type_cell_pointer_is_carrayptr() {
        use crate::translator::rtyper::llannotation::lltype_to_annotation;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;

        let bk = bk();
        assert_eq!(
            bk.project_struct_field_type("*mut bool"),
            lltype_to_annotation(CArrayPtr(LowLevelType::Bool)),
        );
        assert_eq!(
            bk.project_struct_field_type("*const bool"),
            lltype_to_annotation(CArrayPtr(LowLevelType::Bool)),
        );
        assert_eq!(
            bk.project_struct_field_type("*mut i32"),
            crate::annotator::model::s_int(),
        );
    }

    #[test]
    fn fn_spelling_out_param_pointers_are_carrayptr() {
        use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
        use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;

        let ft = func_type_from_fn_spelling(
            "fn(u32, usize, *mut majit_gc::header::GCREF, *mut bool) -> u64",
            &|_| false,
            &|_| false,
        )
        .expect("out-param spelling is a fn pointer");
        assert_eq!(
            ft.args,
            vec![
                LowLevelType::Unsigned,
                LowLevelType::Unsigned,
                CArrayPtr(GCREF.clone()),
                CArrayPtr(LowLevelType::Bool),
            ],
            "one-level pointer to the GCREF alias or bool is CArrayPtr(T) (`rffi.py` CArrayPtr)"
        );
        let opaque = func_type_from_fn_spelling(
            "fn(*mut majit_gc::header::GCREFOpaque)",
            &|_| false,
            &|_| false,
        )
        .expect("opaque spelling is a fn pointer");
        assert_eq!(
            opaque.args,
            vec![GCREF.clone()],
            "*mut GCREFOpaque is the GCREF word"
        );
        let bool_out = func_type_from_fn_spelling("fn() -> *mut bool", &|_| false, &|_| false)
            .expect("bool out-param result is a fn pointer");
        assert_eq!(
            bool_out.result,
            CArrayPtr(LowLevelType::Bool),
            "fn() -> *mut bool RESULT is CArrayPtr(Bool)"
        );
        let gcref_cell =
            func_type_from_fn_spelling("fn() -> *mut majit_gc::header::GCREF", &|_| false, &|_| {
                false
            })
            .expect("GCREF cell result is a fn pointer");
        assert_eq!(
            gcref_cell.result,
            CArrayPtr(GCREF.clone()),
            "fn() -> *mut majit_gc::header::GCREF RESULT is CArrayPtr(GCREF)"
        );
        let opaque_out = func_type_from_fn_spelling(
            "fn() -> *mut majit_gc::header::GCREFOpaque",
            &|_| false,
            &|_| false,
        )
        .expect("opaque result is a fn pointer");
        assert_eq!(
            opaque_out.result,
            GCREF.clone(),
            "fn() -> *mut majit_gc::header::GCREFOpaque RESULT is GCREF"
        );
    }

    #[test]
    fn project_struct_field_type_qualified_unsafecell_box_slice_is_somelist() {
        let bk = bk();
        for spelling in [
            "cell::UnsafeCell<Box<[CodePair]>>",
            "UnsafeCell<Box<[CodePair]>>",
        ] {
            match bk.project_struct_field_type(spelling) {
                SomeValue::List(_) => {}
                other => panic!("{spelling} must project to SomeList, got {other:?}"),
            }
        }
    }

    #[test]
    fn project_struct_field_type_qualified_utf8str_is_s_str0() {
        let bk = bk();
        assert_eq!(
            bk.project_struct_field_type("unicodeobject::Utf8Str"),
            crate::annotator::model::s_str0()
        );
        assert_eq!(
            bk.project_struct_field_type("unicodeobject::UnicodeValueStorage"),
            crate::annotator::model::s_str0()
        );
    }

    #[test]
    fn project_struct_field_type_raw_ptr_to_utf8str_is_nullable_somestring() {
        let bk = bk();
        let SomeValue::String(raw) = bk.project_struct_field_type("*mut unicodeobject::Utf8Str")
        else {
            panic!("*mut unicodeobject::Utf8Str must project to SomeString");
        };
        assert!(
            raw.inner.can_be_none,
            "a raw pointer to a str-family pointee can be NULL"
        );
        let SomeValue::String(raw_const) =
            bk.project_struct_field_type("*const unicodeobject::Utf8Str")
        else {
            panic!("*const unicodeobject::Utf8Str must project to SomeString");
        };
        assert!(raw_const.inner.can_be_none);
        let SomeValue::String(owned) = bk.project_struct_field_type("unicodeobject::Utf8Str")
        else {
            panic!("by-value Utf8Str is SomeString");
        };
        assert!(!owned.inner.can_be_none);
        let SomeValue::String(borrowed) = bk.project_struct_field_type("&unicodeobject::Utf8Str")
        else {
            panic!("&Utf8Str is SomeString");
        };
        assert!(!borrowed.inner.can_be_none);
        let SomeValue::String(raw_string) = bk.project_struct_field_type("*mut string::String")
        else {
            panic!("*mut string::String must project to SomeString");
        };
        assert!(raw_string.inner.can_be_none);
        let SomeValue::String(owned_string) = bk.project_struct_field_type("string::String") else {
            panic!("owned String is SomeString");
        };
        assert!(!owned_string.inner.can_be_none);
        let SomeValue::String(cow_str) = bk.project_struct_field_type("borrow::Cow<str>") else {
            panic!("borrow::Cow<str> is SomeString");
        };
        assert!(!cow_str.inner.can_be_none);
        let SomeValue::String(cow_static) = bk.project_struct_field_type("Cow<'static, str>")
        else {
            panic!("Cow<'static, str> is SomeString");
        };
        assert!(!cow_static.inner.can_be_none);
        let SomeValue::String(opt_cow) = bk.project_struct_field_type("Option<borrow::Cow<str>>")
        else {
            panic!("Option<borrow::Cow<str>> is nullable SomeString");
        };
        assert!(
            opt_cow.inner.can_be_none,
            "Option<Cow<str>> is SomeString(can_be_None=True)"
        );
        assert_ne!(
            bk.project_struct_field_type("borrow::Cow<[u8]>"),
            crate::annotator::model::s_str0(),
            "Cow<[u8]> is not rstr"
        );
        assert_ne!(
            bk.project_struct_field_type("Option<borrow::Cow<[u8]>>"),
            crate::annotator::model::s_str0(),
            "Option<Cow<[u8]>> is not rstr"
        );
    }

    #[test]
    fn project_struct_field_type_lookalike_utf8str_is_not_s_str0() {
        let bk = bk();
        assert_ne!(
            bk.project_struct_field_type("other::Utf8Str"),
            crate::annotator::model::s_str0(),
            "an unrelated Utf8Str declaration is not the rstr STR family"
        );
        assert_ne!(
            bk.project_struct_field_type("other::Wtf8Buf"),
            crate::annotator::model::s_str0(),
            "an unrelated Wtf8Buf declaration is not the rstr STR family"
        );
        assert_eq!(
            bk.project_struct_field_type("lowlevel_string::LowlevelStringHeader"),
            crate::annotator::model::s_str0(),
            "LowlevelStringHeader is the rstr STR overlay (`op_gc_restore_root`)"
        );
        assert_eq!(
            bk.project_struct_field_type("pyre_object::lowlevel_string::LowlevelStringHeader"),
            crate::annotator::model::s_str0(),
            "crate-prefixed overlay spelling is the same STR layout"
        );
        assert_eq!(
            bk.project_struct_field_type("LowlevelStringHeader"),
            crate::annotator::model::s_str0(),
            "crate-root overlay leaf is the same STR layout"
        );
        assert_ne!(
            bk.project_struct_field_type("other::LowlevelStringHeader"),
            crate::annotator::model::s_str0(),
            "an unrelated LowlevelStringHeader declaration is not rstr STR"
        );
    }

    #[test]
    fn project_struct_field_type_os_path_family_is_s_str0() {
        let _origins = crate::test_support::register_struct_origins_serialized(
            std::collections::HashMap::new(),
        );
        let bk = bk();
        assert_eq!(
            bk.project_struct_field_type("path::PathBuf"),
            crate::annotator::model::s_str0()
        );
        assert_eq!(
            bk.project_struct_field_type("std::path::PathBuf"),
            crate::annotator::model::s_str0()
        );
        assert_eq!(
            bk.project_struct_field_type("ffi::OsString"),
            crate::annotator::model::s_str0()
        );
        assert_eq!(
            bk.project_struct_field_type("std::ffi::os_str::OsString"),
            crate::annotator::model::s_str0()
        );
        assert_ne!(
            bk.project_struct_field_type("PathBuf"),
            crate::annotator::model::s_str0(),
            "a bare PathBuf leaf is not rpath.py s_Str0"
        );
        assert_ne!(
            bk.project_struct_field_type("other::PathBuf"),
            crate::annotator::model::s_str0(),
            "an unrelated PathBuf declaration is not rpath.py s_Str0"
        );
        assert_ne!(
            bk.project_struct_field_type("other::OsString"),
            crate::annotator::model::s_str0(),
            "an unrelated OsString declaration is not rpath.py s_Str0"
        );
        majit_ir::descr::register_struct_origins(std::collections::HashMap::from([(
            "PathBuf".to_string(),
            "path".to_string(),
        )]));
        assert_eq!(
            bk.project_struct_field_type("PathBuf"),
            crate::annotator::model::s_str0(),
            "a CAST PathBuf leaf resolves through TypeDecl struct_origins"
        );
        majit_ir::descr::register_struct_origins(std::collections::HashMap::new());
    }

    #[test]
    fn project_struct_field_type_oparg_newtype_is_s_uint() {
        let _origins = crate::test_support::register_struct_origins_serialized(
            std::collections::HashMap::new(),
        );
        let bk = bk();
        assert_eq!(
            bk.project_struct_field_type("bytecode::oparg::ConstIdx"),
            crate::annotator::model::s_uint()
        );
        assert_eq!(
            bk.project_struct_field_type("rustpython_compiler_core::bytecode::oparg::ConstIdx"),
            crate::annotator::model::s_uint()
        );
        assert_eq!(
            bk.project_struct_field_type("oparg::LoadAttr"),
            crate::annotator::model::s_uint()
        );
        assert_ne!(
            bk.project_struct_field_type("LoadAttr"),
            crate::annotator::model::s_uint(),
            "a bare LoadAttr leaf is not a newtype_oparg! wrapper"
        );
        assert_ne!(
            bk.project_struct_field_type("ConstIdx"),
            crate::annotator::model::s_uint(),
            "a bare ConstIdx leaf is not a newtype_oparg! wrapper"
        );
        assert_ne!(
            bk.project_struct_field_type("other::ConstIdx"),
            crate::annotator::model::s_uint(),
            "an unrelated ConstIdx declaration is not a newtype_oparg! wrapper"
        );
        majit_ir::descr::register_struct_origins(std::collections::HashMap::from([
            ("ConstIdx".to_string(), "bytecode::oparg".to_string()),
            ("LoadAttr".to_string(), "bytecode::oparg".to_string()),
        ]));
        assert_eq!(
            bk.project_struct_field_type("ConstIdx"),
            crate::annotator::model::s_uint(),
            "a CAST ConstIdx leaf resolves through TypeDecl struct_origins"
        );
        assert_eq!(
            bk.project_struct_field_type("LoadAttr"),
            crate::annotator::model::s_uint(),
            "a CAST LoadAttr leaf resolves through TypeDecl struct_origins"
        );
        majit_ir::descr::register_struct_origins(std::collections::HashMap::new());
    }

    #[test]
    fn project_struct_field_type_buffer_string_variant_is_not_s_str0() {
        let bk = bk();
        assert_ne!(
            bk.project_struct_field_type("buffer::Buffer::String"),
            crate::annotator::model::s_str0(),
            "Buffer::String is the enum variant class, not rust-heap String"
        );
        assert_eq!(
            bk.project_struct_field_type("unicodeobject::Utf8Str"),
            crate::annotator::model::s_str0()
        );
    }

    #[test]
    fn bytes_block_projects_to_rpython_string_storage() {
        use crate::annotator::model::SomeValue;

        let bk = bk();
        assert!(
            matches!(
                bk.project_struct_field_type("BytesBlock"),
                SomeValue::String(_)
            ),
            "BytesBlock is the owner of RPython STR.chars, not a nominal instance"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("*const BytesBlock"),
                SomeValue::String(_)
            ),
            "a BytesBlock pointer must keep the same string annotation"
        );
        fn assert_window_data_is_ccharp(bk: &Rc<Bookkeeper>, spelling: &str) {
            use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
            use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
            let projected = bk.project_struct_field_type(spelling);
            let SomeValue::Tuple(tuple) = &projected else {
                panic!("{spelling} is a window tuple, got {projected:?}");
            };
            let layout = crate::fat_ptr_layout::probe();
            let data = &tuple.items[layout.word_index(false) as usize];
            let SomeValue::Ptr(p) = data else {
                panic!("{spelling} data word is SomePtr, got {data:?}");
            };
            assert_eq!(
                LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone())),
                *CCHARP,
                "{spelling} data ll_ptrtype is CCHARP"
            );
        }
        assert_window_data_is_ccharp(&bk, "&[u8]");
        assert_window_data_is_ccharp(&bk, "*const [u8]");
        assert_window_data_is_ccharp(&bk, "Option<&[u8]>");
        assert!(
            matches!(
                bk.project_struct_field_type("&mut [u8]"),
                SomeValue::List(_)
            ),
            "a mutable &[u8] stays a list of unsigned"
        );
        assert!(
            matches!(bk.project_struct_field_type("Vec<u8>"), SomeValue::List(_)),
            "Vec<u8> stays a list of unsigned"
        );
        assert!(
            !matches!(
                bk.project_struct_field_type("Option<[u8]>"),
                SomeValue::String(_)
            ),
            "Option<[u8]> is Charon's Option<&[u8]>, a nullable window"
        );
        assert_window_data_is_ccharp(&bk, "Option<[u8]>");
        assert!(
            !matches!(
                bk.project_struct_field_type("Option<&[u8]>"),
                SomeValue::String(_)
            ),
            "Option<&[u8]> is a nullable window"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("Option<&mut [u8]>"),
                SomeValue::List(_)
            ),
            "Option<&mut [u8]> stays a nullable list of unsigned"
        );
        assert!(
            matches!(bk.project_struct_field_type("[u8]"), SomeValue::List(_)),
            "bare [u8] stays a list of unsigned"
        );
    }

    /// `StrKey(ptr)` / `BytesKey(ptr)` construction is the inner STR
    /// (`AbstractTypedStrategy.setitem` unwrap). `project_struct_field_type`
    /// already maps both to `s_str0()`; insert of that SomeString into the
    /// matching `RDict` must not UnionError. A leftover `Instance(StrKey)`
    /// still does — `DictDef::generalize_key` is unchanged.
    #[test]
    fn str_family_dict_key_newtype_inserts_as_somestring() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInstance, SomeValue, s_str0};

        let bk = bk();
        assert_eq!(
            bk.project_struct_field_type("celldict::StrKey"),
            s_str0(),
            "StrKey is the inner STR"
        );
        assert_eq!(
            bk.project_struct_field_type("pyre_object::celldict::StrKey"),
            s_str0()
        );
        assert_eq!(
            bk.project_struct_field_type("dictmultiobject::BytesKey"),
            s_str0(),
            "BytesKey is the inner STR"
        );
        assert_eq!(
            bk.project_struct_field_type("pyre_object::dictmultiobject::BytesKey"),
            s_str0()
        );

        fn assert_constructed_str_inserts(bk: &Rc<Bookkeeper>, root: &str, wrapper: &str) {
            let projected = bk.stable_projected_root(root);
            let SomeValue::Dict(dict) = projected else {
                panic!("{root} is SomeDict, got {projected:?}");
            };
            dict.dictdef
                .generalize_key(&s_str0())
                .expect("constructed SomeString inserts into the matching RDict");
            let leftover = SomeValue::Instance(SomeInstance::new(
                Some(ClassDef::new_standalone(wrapper, None)),
                false,
                Default::default(),
            ));
            dict.dictdef.generalize_key(&leftover).expect_err(
                "Instance(StrKey|BytesKey) still UnionError; generalize_key is unchanged",
            );
        }

        assert_constructed_str_inserts(
            &bk,
            "RDict<celldict::StrKey,PyObjectRef>",
            "celldict::StrKey",
        );
        assert_constructed_str_inserts(
            &bk,
            "RDict<dictmultiobject::BytesKey,PyObjectRef>",
            "dictmultiobject::BytesKey",
        );
    }

    #[test]
    fn option_and_result_spellings_peel_path_prefix_not_variant_suffix() {
        assert_eq!(
            strip_generic_leaf("Option<fn() -> i64>", "Option"),
            Some("fn() -> i64")
        );
        assert_eq!(
            strip_generic_leaf("option::Option<fn() -> i64>", "Option"),
            Some("fn() -> i64")
        );
        assert_eq!(
            strip_generic_leaf("core::option::Option<fn(&[u8]) -> i64>", "Option"),
            Some("fn(&[u8]) -> i64")
        );
        assert_eq!(
            strip_generic_leaf("core::option::Option<usize>", "Option"),
            Some("usize")
        );
        assert_eq!(
            strip_generic_leaf("option::Option<Vec<u8>>::Some", "Option"),
            None
        );
        assert!(result_generic_args("core::result::Result<(),PyError>").is_some());
        assert!(result_generic_args("core::result::Result<(),PyError>::Ok").is_none());
        fn_ptr_somevalue_for_spelling("Option<fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>>")
            .expect("Option wrapping a fn with a Result return peels to that FuncType");
    }

    #[test]
    fn tagged_option_of_scalar_projects_instantiation_classdef() {
        // `Option<usize>` is a tagged enum instance, not `uint ∪ None`.
        // The interned class is the same object `getuniqueclassdef`
        // returns for the instantiation root (`bookkeeper.py`).
        use crate::front::StructFieldRegistry;

        let _registry = crate::test_support::register_struct_origins_serialized(
            std::collections::HashMap::new(),
        );
        {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert(
                "Option".to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
            for (root, payload) in [
                ("Option<usize>", "usize"),
                ("Option<i64>", "i64"),
                ("Option<bool>", "bool"),
            ] {
                reg.fields.insert(
                    root.to_string(),
                    vec![("__discriminant".to_string(), "i64".to_string())],
                );
                reg.fields.insert(
                    format!("{root}::Some"),
                    vec![("__pos_0".to_string(), payload.to_string())],
                );
            }
            bk.set_struct_fields(Rc::new(reg));

            for (row, root) in [
                ("Option<usize>", "Option<usize>"),
                ("Option<i64>", "Option<i64>"),
                ("Option<bool>", "Option<bool>"),
            ] {
                assert_eq!(
                    majit_ir::descr::canonical_struct_name(row),
                    root,
                    "intern_class_by_qualname / canonical_struct_name of {row}"
                );
                let projected = bk.project_struct_field_type(row);
                let SomeValue::Instance(inst) = &projected else {
                    panic!("{row} must project to SomeInstance, got {projected:?}");
                };
                let classdef = inst
                    .classdef
                    .as_ref()
                    .expect("tagged Option must carry a classdef")
                    .clone();
                let expected = bk
                    .getuniqueclassdef_for_struct_root(root)
                    .unwrap_or_else(|_| panic!("{root} classdef"));
                assert!(
                    Rc::ptr_eq(&classdef, &expected),
                    "{row} classdef must be the {root} instantiation, got {}",
                    classdef.borrow().name
                );
                assert_eq!(classdef.borrow().name, root);
            }
        }

        let bk_path = bk();
        let mut path_reg = StructFieldRegistry::default();
        path_reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        path_reg.fields.insert(
            "option::Option<usize>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        bk_path.set_struct_fields(Rc::new(path_reg));
        let projected = bk_path.project_struct_field_type("option::Option<usize>");
        let SomeValue::Instance(inst) = &projected else {
            panic!("option::Option<usize> must project to SomeInstance, got {projected:?}");
        };
        let classdef = inst
            .classdef
            .as_ref()
            .expect("tagged option::Option<usize> must carry a classdef")
            .clone();
        let expected = bk_path
            .getuniqueclassdef_for_struct_root("option::Option<usize>")
            .expect("option::Option<usize> classdef");
        assert!(
            Rc::ptr_eq(&classdef, &expected),
            "option::Option<usize> classdef must be the instantiation, got {}",
            classdef.borrow().name
        );
        assert_eq!(classdef.borrow().name, "option::Option<usize>");
    }

    #[test]
    fn qualified_option_of_i64_some_payload_is_integer() {
        // After `field_row_struct_identity` remaps Enum to crate-stripped
        // `name_path()`, the field spelling is `option::Option<i64>`.
        // The Some payload is Integer (`s_int`), not the untyped FORCE
        // classdef-less shell (`valuetype_to_someshell(Ref)`).
        use crate::front::StructFieldRegistry;

        let _registry = crate::test_support::register_struct_origins_serialized(
            std::collections::HashMap::new(),
        );
        let bk = bk();
        crate::annotator::classdesc::register_struct_fields(
            "option::Option<i64>::Some",
            &[("__pos_0".to_string(), crate::model::ValueType::Ref(None))],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option<i64>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option<i64>::Some".to_string(),
            vec![("__pos_0".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let projected = bk.project_struct_field_type("option::Option<i64>");
        let SomeValue::Instance(inst) = &projected else {
            panic!("option::Option<i64> must project to SomeInstance, got {projected:?}");
        };
        assert!(
            inst.classdef.is_some(),
            "option::Option<i64> must carry a classdef, got {projected:?}"
        );

        let some_cd = bk
            .getuniqueclassdef_for_struct_root("option::Option<i64>::Some")
            .expect("option::Option<i64>::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Integer(_)),
            "option::Option<i64>::Some.__pos_0 is Integer, got {payload:?}"
        );
        assert!(
            !matches!(
                &payload,
                SomeValue::Instance(inst) if inst.classdef.is_none()
            ),
            "payload must not stay the classdef-less FORCE shell, got {payload:?}"
        );
    }

    #[test]
    fn tagged_result_projects_instantiation_classdef() {
        // A stored `Result<T, E>` is the tagged instantiation class, not
        // `union(T, E)`. `Result<i64, i64>` would otherwise collapse to
        // an integer and drop `__discriminant` (`InstanceRepr._setup_repr`
        // / `getuniqueclassdef`).
        use crate::front::StructFieldRegistry;

        let _registry = crate::test_support::register_struct_origins_serialized(
            std::collections::HashMap::new(),
        );
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        for (root, ok_ty, err_ty) in [
            ("Result<i64,i64>", "i64", "i64"),
            ("Result<usize,bool>", "usize", "bool"),
        ] {
            reg.fields.insert(
                root.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
            reg.fields.insert(
                format!("{root}::Ok"),
                vec![("__pos_0".to_string(), ok_ty.to_string())],
            );
            reg.fields.insert(
                format!("{root}::Err"),
                vec![("__pos_0".to_string(), err_ty.to_string())],
            );
        }
        bk.set_struct_fields(Rc::new(reg));

        for row in ["Result<i64,i64>", "Result<usize,bool>"] {
            assert_eq!(
                majit_ir::descr::canonical_struct_name(row),
                row,
                "intern_class_by_qualname / canonical_struct_name of {row}"
            );
            let projected = bk.project_struct_field_type(row);
            let SomeValue::Instance(inst) = &projected else {
                panic!("{row} must project to SomeInstance, got {projected:?}");
            };
            let classdef = inst
                .classdef
                .as_ref()
                .expect("tagged Result must carry a classdef")
                .clone();
            let expected = bk
                .getuniqueclassdef_for_struct_root(row)
                .unwrap_or_else(|_| panic!("{row} classdef"));
            assert!(
                Rc::ptr_eq(&classdef, &expected),
                "{row} classdef must be the instantiation, got {}",
                classdef.borrow().name
            );
            assert_eq!(classdef.borrow().name, row);
        }
        assert!(
            matches!(
                bk.project_struct_field_type("Result<UnregisteredA,UnregisteredB>"),
                SomeValue::Impossible
            ),
            "unregistered Result instantiation cannot mint a classdef"
        );
    }

    #[test]
    fn niche_option_payloads_keep_nullable_projection() {
        // Pointer-niche / noneable-instance Option rows keep the
        // nullable-payload model: a window stays a window, a Ptr stays
        // a Ptr, a classed instance stays that instance (`can_be_None`).
        use crate::annotator::model::{s_none, unionof};
        use crate::front::StructFieldRegistry;

        let bk = bk();
        assert!(
            matches!(
                bk.project_struct_field_type("Option<&[u8]>"),
                SomeValue::Tuple(_)
            ),
            "Option<&[u8]> stays a nullable window"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("Option<*mut GCREFOpaque>"),
                SomeValue::Ptr(_)
            ),
            "Option<*mut GCREFOpaque> stays the inner Ptr"
        );

        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "HostFrame".to_string(),
            vec![("depth".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let inner = bk.project_struct_field_type("HostFrame");
        let via_noneify = inner.noneify().expect("a classed instance admits None");
        let via_union = unionof([&inner, &s_none()]).expect("Instance ∪ None_ is noneify");
        assert_eq!(
            via_noneify, via_union,
            "noneify of a noneable payload equals unionof(_, s_none)"
        );
        let projected = bk.project_struct_field_type("Option<HostFrame>");
        let SomeValue::Instance(inner_inst) = &inner else {
            panic!("HostFrame projects to SomeInstance, got {inner:?}");
        };
        let SomeValue::Instance(opt_inst) = &projected else {
            panic!("Option<HostFrame> stays a nullable instance, got {projected:?}");
        };
        assert!(
            opt_inst.can_be_none,
            "Option of a classed instance is the noneable instance"
        );
        match (&inner_inst.classdef, &opt_inst.classdef) {
            (Some(a), Some(b)) => assert!(
                Rc::ptr_eq(a, b),
                "Option<HostFrame> keeps the HostFrame classdef, not an Option shell"
            ),
            other => panic!("both projections carry the HostFrame classdef, got {other:?}"),
        }

        let owned_string = bk.project_struct_field_type("string::String");
        let SomeValue::String(owned_s) = &owned_string else {
            panic!("string::String projects to SomeString, got {owned_string:?}");
        };
        assert!(!owned_s.inner.can_be_none);
        let opt_string = bk.project_struct_field_type("Option<string::String>");
        let SomeValue::String(opt_s) = &opt_string else {
            panic!("Option<string::String> stays a nullable string, got {opt_string:?}");
        };
        assert!(
            opt_s.inner.can_be_none,
            "Option of a str-family payload is SomeString(can_be_None=True)"
        );
        let via_string_union =
            unionof([&owned_string, &s_none()]).expect("String ∪ None_ is noneify");
        assert_eq!(
            opt_string, via_string_union,
            "Option<string::String> equals unionof(String, s_none)"
        );

        let unregistered = bk.project_struct_field_type("UnregisteredPayload");
        let unregistered_kind = match &unregistered {
            SomeValue::Impossible => "Impossible",
            other => panic!("unregistered named struct stays Impossible, got {other:?}"),
        };
        assert_eq!(unregistered_kind, "Impossible");
        assert_eq!(
            bk.project_struct_field_type("Option<UnregisteredPayload>"),
            s_none(),
            "Option of an unregistered payload is s_None"
        );
    }

    fn bk_with_owner_rows_and_pointee_layout(
        owner: &str,
        rows: Vec<crate::front::semantic::FieldRow>,
        pointee: &str,
        gc: bool,
    ) -> (Rc<Bookkeeper>, parking_lot::MutexGuard<'static, ()>) {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(owner.to_string(), rows);
        bk.set_struct_fields(Rc::new(reg));
        let (layouts, ids) = if gc {
            crate::test_support::gc_layout_table_for(&[pointee])
        } else {
            crate::test_support::raw_layout_table_for(&[pointee])
        };
        bk.set_struct_layouts(layouts);
        (bk, ids)
    }

    #[test]
    fn niche_option_one_field_pointer_payload_is_gc() {
        let owner = "error::PyError";
        let (bk, _ids) = bk_with_owner_rows_and_pointee_layout(
            owner,
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "NonNull<object::PyObject>",
            )],
            "object::PyObject",
            true,
        );
        assert!(bk.is_niche_option_gc_payload_spelling("Option<error::PyError>"));
    }

    #[test]
    fn niche_option_one_field_raw_ptr_payload_is_not_gc() {
        let owner = "error::PyError";
        let (bk, _ids) = bk_with_owner_rows_and_pointee_layout(
            owner,
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "*mut object::PyObject",
            )],
            "object::PyObject",
            true,
        );
        assert!(!bk.is_niche_option_gc_payload_spelling("Option<error::PyError>"));
    }

    #[test]
    fn niche_option_two_field_owner_is_not_gc() {
        let owner = "error::PyError";
        let (bk, _ids) = bk_with_owner_rows_and_pointee_layout(
            owner,
            vec![
                crate::front::semantic::FieldRow::positional(
                    "__pos_0",
                    "NonNull<object::PyObject>",
                ),
                crate::front::semantic::FieldRow::named("extra", "i64"),
            ],
            "object::PyObject",
            true,
        );
        assert!(!bk.is_niche_option_gc_payload_spelling("Option<error::PyError>"));
    }

    #[test]
    fn niche_option_one_field_pointer_payload_raw_layout_is_not_gc() {
        let owner = "error::PyError";
        let (bk, _ids) = bk_with_owner_rows_and_pointee_layout(
            owner,
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "NonNull<object::PyObject>",
            )],
            "object::PyObject",
            false,
        );
        assert!(!bk.is_niche_option_gc_payload_spelling("Option<error::PyError>"));
    }

    #[test]
    fn niche_option_of_respelled_pointer_niche_row() {
        {
            let (bk, _ids) = bk_with_owner_rows_and_pointee_layout(
                "m::Wrap",
                vec![
                    crate::front::semantic::FieldRow::positional("__pos_0", "*mut m::Obj")
                        .with_rustc_pointer_niche(true),
                ],
                "m::Obj",
                true,
            );
            assert!(bk.is_niche_option_gc_payload_spelling("Option<Wrap>"));
            assert!(bk.is_niche_option_gc_payload_spelling("option::Option<Wrap>"));
        }
        {
            let (bk, _ids) = bk_with_owner_rows_and_pointee_layout(
                "m::Wrap",
                vec![
                    crate::front::semantic::FieldRow::positional("__pos_0", "*mut m::Obj")
                        .with_rustc_pointer_niche(false),
                ],
                "m::Obj",
                true,
            );
            assert!(!bk.is_niche_option_gc_payload_spelling("Option<Wrap>"));
            assert!(!bk.is_niche_option_gc_payload_spelling("option::Option<Wrap>"));
        }
    }

    #[test]
    fn project_struct_field_type_infallible_result_is_result_class() {
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "error::PyError".to_string(),
            vec![("kind".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let mut enums: HashMap<String, HashMap<i64, String>> = HashMap::new();
        enums.insert("Infallible".to_string(), HashMap::new());
        enums.insert("core::convert::Infallible".to_string(), HashMap::new());
        enums.insert("convert::Infallible".to_string(), HashMap::new());
        bk.set_enum_variant_by_discriminant(Rc::new(enums));

        for spelling in [
            "Result<??scalar, error::PyError>",
            "Result<Never, error::PyError>",
            "Result<Infallible, error::PyError>",
            "result::Result<??scalar,error::PyError>",
            "core::result::Result<core::convert::Infallible, error::PyError>",
        ] {
            let projected = bk.project_struct_field_type(spelling);
            let SomeValue::Instance(inst) = &projected else {
                panic!("{spelling} must intern the Result class, got {projected:?}");
            };
            let name = inst
                .classdef
                .as_ref()
                .expect("Result classdef")
                .borrow()
                .name
                .clone();
            let leaf = majit_ir::descr::class_root_leaf(&name);
            assert!(
                leaf.starts_with("Result"),
                "{spelling} intern's Result, got {name}"
            );
        }

        let inhabited = bk.project_struct_field_type("Result<error::PyError, error::PyError>");
        let SomeValue::Instance(inst) = &inhabited else {
            panic!("inhabited Result intern's the tagged class, got {inhabited:?}");
        };
        let name = inst
            .classdef
            .as_ref()
            .expect("Result classdef")
            .borrow()
            .name
            .clone();
        assert!(
            majit_ir::descr::class_root_leaf(&name).starts_with("Result"),
            "tagged Result<E, E> intern's Result, got {name}"
        );
    }

    #[test]
    fn uninhabited_ok_is_zero_variant_enum_not_the_infallible_leaf() {
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "error::PyError".to_string(),
            vec![("kind".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let mut enums: HashMap<String, HashMap<i64, String>> = HashMap::new();
        enums.insert("Void".to_string(), HashMap::new());
        enums.insert("mymod::Void".to_string(), HashMap::new());
        let mut inhabited = HashMap::new();
        inhabited.insert(0i64, "Something".to_string());
        enums.insert("Infallible".to_string(), inhabited.clone());
        enums.insert("mymod::Infallible".to_string(), inhabited);
        bk.set_enum_variant_by_discriminant(Rc::new(enums));

        assert!(
            is_uninhabited_ok_spelling("Void", &bk),
            "a renamed zero-variant enum is uninhabited"
        );
        assert!(
            is_uninhabited_ok_spelling("mymod::Void", &bk),
            "the qualified zero-variant enum is uninhabited"
        );
        assert!(
            !is_uninhabited_ok_spelling("Infallible", &bk),
            "same leaf with a variant is not the never type"
        );
        assert!(
            !is_uninhabited_ok_spelling("mymod::Infallible", &bk),
            "a same-leaf inhabited enum is not the never type"
        );
        assert!(
            is_uninhabited_ok_spelling("??scalar", &bk),
            "Charon Never kind spelling stays uninhabited"
        );

        let SomeValue::Instance(renamed) =
            bk.project_struct_field_type("Result<mymod::Void, error::PyError>")
        else {
            panic!("Result of a renamed zero-variant Ok must intern the Result class")
        };
        let renamed_name = renamed
            .classdef
            .as_ref()
            .expect("Result classdef")
            .borrow()
            .name
            .clone();
        assert!(
            majit_ir::descr::class_root_leaf(&renamed_name).starts_with("Result"),
            "Result<Void, E> intern's Result, got {renamed_name}"
        );

        let inhabited = bk.project_struct_field_type("Result<mymod::Infallible, error::PyError>");
        let SomeValue::Instance(inst) = &inhabited else {
            panic!("inhabited Result intern's the tagged class, got {inhabited:?}");
        };
        let name = inst
            .classdef
            .as_ref()
            .expect("Result classdef")
            .borrow()
            .name
            .clone();
        assert!(
            majit_ir::descr::class_root_leaf(&name).starts_with("Result"),
            "tagged Result of an inhabited Ok intern's Result, got {name}"
        );
    }

    #[test]
    fn control_flow_break_infallible_result_payload_is_result_class() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "ControlFlow".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "ControlFlow::Break".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar#0".to_string())],
        );
        reg.fields.insert(
            "ControlFlow<Result<??scalar,error::PyError>,*mut PyObject>::Break".to_string(),
            vec![(
                "__pos_0".to_string(),
                "Result<??scalar,error::PyError>".to_string(),
            )],
        );
        reg.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "error::PyError".to_string(),
            vec![("kind".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let cd = bk
            .getuniqueclassdef_for_enum_variant(
                "ControlFlow<Result<??scalar,error::PyError>,*mut PyObject>",
                "Break",
            )
            .expect("Break variant");
        let payload = cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("Break.__pos_0")
            .s_value
            .clone();
        let SomeValue::Instance(inst) = payload else {
            panic!("Break.__pos_0 must be the Result class, got {payload:?}");
        };
        let name = inst
            .classdef
            .as_ref()
            .expect("Result classdef")
            .borrow()
            .name
            .clone();
        assert!(
            majit_ir::descr::class_root_leaf(&name).starts_with("Result"),
            "must not peel Result<Never, E> to E, got {name}"
        );
    }

    #[test]
    fn control_flow_break_template_typevar_instantiates_to_result_class() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "ControlFlow".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "ControlFlow::Break".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar#0".to_string())],
        );
        reg.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "error::PyError".to_string(),
            vec![("kind".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let cd = bk
            .getuniqueclassdef_for_enum_variant(
                "ControlFlow<Result<??scalar,error::PyError>,*mut PyObject>",
                "Break",
            )
            .expect("Break variant from template");
        let payload = cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("Break.__pos_0")
            .s_value
            .clone();
        let SomeValue::Instance(inst) = payload else {
            panic!("template TypeVar must instantiate to Result, got {payload:?}");
        };
        let name = inst
            .classdef
            .as_ref()
            .expect("Result classdef")
            .borrow()
            .name
            .clone();
        assert!(
            majit_ir::descr::class_root_leaf(&name).starts_with("Result"),
            "template fallback must not peel to PyError, got {name}"
        );
    }

    #[test]
    fn struct_root_alias_and_registered_root_share_one_classdef() {
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        reg.fields.insert(
            "PyObject".to_string(),
            reg.fields["pyobject::PyObject"].clone(),
        );
        bk.set_struct_fields(Rc::new(reg));

        let SomeValue::Instance(alias_item) = bk.project_struct_field_type("PyObjectRef") else {
            panic!("PyObjectRef must project to the PyObject instance annotation")
        };
        let alias_class = alias_item.classdef.expect("typed PyObjectRef classdef");
        let root_classdef = bk
            .getuniqueclassdef_for_struct_root("pyobject::PyObject")
            .expect("PyObject classdef");
        assert!(
            Rc::ptr_eq(&alias_class, &root_classdef),
            "the source alias and registered PyObject root must share one ClassDef"
        );
        assert!(
            alias_item.can_be_none,
            "PyObjectRef is *mut PyObject and can be PY_NULL"
        );

        let SomeValue::Instance(raw_ptr_item) =
            bk.project_struct_field_type("*mut pyobject::PyObject")
        else {
            panic!("*mut pyobject::PyObject must project to the PyObject instance")
        };
        assert!(
            raw_ptr_item.can_be_none,
            "*mut / *const of a classed pointee can be null"
        );
        assert!(
            raw_ptr_item
                .classdef
                .as_ref()
                .is_some_and(|classdef| Rc::ptr_eq(classdef, &root_classdef))
        );

        let SomeValue::Instance(borrowed_item) =
            bk.project_struct_field_type("&pyobject::PyObject")
        else {
            panic!("&pyobject::PyObject must project to the PyObject instance")
        };
        assert!(!borrowed_item.can_be_none, "&T is a non-null reference");

        let SomeValue::List(array) = bk.project_struct_field_type("[PyObjectRef; 0]") else {
            panic!("a PyObjectRef array tail must project to a list")
        };
        let SomeValue::Instance(array_item) = array.listdef.s_value() else {
            panic!("the projected array item must be a PyObject instance")
        };
        assert!(
            array_item
                .classdef
                .as_ref()
                .is_some_and(|classdef| Rc::ptr_eq(classdef, &root_classdef))
        );

        let SomeValue::List(qualified_array) =
            bk.project_struct_field_type("[pyre_object::PyObjectRef; 0]")
        else {
            panic!("a qualified PyObjectRef array tail must project to a list")
        };
        let SomeValue::Instance(qualified_item) = qualified_array.listdef.s_value() else {
            panic!("the qualified array item must be a PyObject instance")
        };
        assert!(
            qualified_item
                .classdef
                .as_ref()
                .is_some_and(|classdef| Rc::ptr_eq(classdef, &root_classdef))
        );
    }

    fn assert_struct_item_gcarray_ptr(s: &SomeValue, spelling: &str) {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        let SomeValue::Ptr(ptr) = s else {
            panic!("{spelling} must project to SomePtr(GcArray(STRUCT)), got {s:?}")
        };
        match &ptr.ll_ptrtype.TO {
            PtrTarget::Array(arr) => match &arr.OF {
                LowLevelType::Struct(st) => assert!(
                    st.getattr_field_type("f_valid").is_some(),
                    "{spelling} ITEM STRUCT must have f_valid"
                ),
                other => panic!("{spelling} ITEM must be STRUCT, got {other:?}"),
            },
            other => panic!("{spelling} must be Ptr(GcArray), got {other:?}"),
        }
    }

    #[test]
    fn project_struct_field_type_struct_item_flexible_gcarray_is_ptr() {
        // `DICTENTRYARRAY = GcArray(DICTENTRY)` (`rordereddict.py`).
        // A declared two-field `{integer, [STRUCT; 0]}` intern is
        // `SomePtr`, so `entries[i].f_valid` is SomePtr getitem then
        // getinteriorfield (`ll_valid_from_flag`).
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::SlotBlock".to_string(),
            vec![
                ("length".to_string(), "usize".to_string()),
                ("items".to_string(), "[storage::Slot; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::Slot".to_string(),
            vec![
                ("f_valid".to_string(), "bool".to_string()),
                ("key".to_string(), "i64".to_string()),
                ("value".to_string(), "*mut u8".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["storage::SlotBlock", "SlotBlock"]);
        bk.set_struct_fields(Rc::new(reg));

        for spelling in [
            "storage::SlotBlock",
            "*mut storage::SlotBlock",
            "SlotBlock",
            "*mut SlotBlock",
        ] {
            assert_struct_item_gcarray_ptr(&bk.project_struct_field_type(spelling), spelling);
        }
    }

    #[test]
    fn gc_entries_projects_to_dictentryarray_ptr() {
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "rordereddict_entries::GcEntries".to_string(),
            vec![
                ("length".to_string(), "usize".to_string()),
                (
                    "items".to_string(),
                    "[rordereddict_entries::Entry<i64, *mut PyObject>; 0]".to_string(),
                ),
            ],
        );
        reg.fields.insert(
            "rordereddict_entries::Entry".to_string(),
            vec![
                ("key".to_string(), "i64".to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), "*mut PyObject".to_string()),
                ("f_hash".to_string(), "u64".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["rordereddict_entries::GcEntries", "GcEntries"]);
        harvest_class_identity(
            &mut reg,
            "PyObject",
            &["PyObject"],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));

        for spelling in [
            "GcEntries<i64, *mut PyObject>",
            "*mut GcEntries<i64, *mut PyObject>",
            "rordereddict_entries::GcEntries<i64, *mut PyObject>",
            "*mut rordereddict_entries::GcEntries<i64, *mut PyObject>",
            "*mut rordereddict_entries::GcEntries",
        ] {
            assert_struct_item_gcarray_ptr(&bk.project_struct_field_type(spelling), spelling);
        }
    }

    #[test]
    fn unsuffixed_typevar_gc_entries_projects_to_gcarray_ptr() {
        // Harvest of `GcEntries<K,V>` stores TypeVar items
        // (`[Entry<??TypeVar#0,??TypeVar#1>;0]`). CAST dest of
        // `entries_item_ptr` and `RDict.entries` intern that unsuffixed
        // template. `rordereddict.py` `DICTENTRYARRAY` is
        // `GcArray(DICTENTRY)` / `llannotation.py` `SomePtr`, not
        // `FixedSizeListRepr`. A leftover `??` is one GCREF word
        // (`gcarray_item_struct_ptr_annotation`). Harvest also stores
        // the leaf `StructId` of every GC TypeDecl; a colliding `Entry`
        // leaf is not this ITEM (`spelling_path_is_declared_gc`).
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let gc_entries_rows = vec![
            ("length".to_string(), "usize".to_string()),
            (
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            ),
        ];
        for owner in [
            "pyre_object::rordereddict_entries::GcEntries",
            "rordereddict_entries::GcEntries",
            "GcEntries",
        ] {
            reg.fields
                .insert(owner.to_string(), gc_entries_rows.clone());
        }
        let entry_rows = vec![
            ("key".to_string(), "??TypeVar#0".to_string()),
            ("f_valid".to_string(), "bool".to_string()),
            ("value".to_string(), "??TypeVar#1".to_string()),
            ("f_hash".to_string(), "u64".to_string()),
        ];
        for owner in [
            "pyre_object::rordereddict_entries::Entry",
            "rordereddict_entries::Entry",
            "Entry",
        ] {
            reg.fields.insert(owner.to_string(), entry_rows.clone());
        }
        harvest_class_identity(
            &mut reg,
            "rordereddict_entries::GcEntries",
            &[
                "pyre_object::rordereddict_entries::GcEntries",
                "rordereddict_entries::GcEntries",
                "GcEntries",
            ],
            crate::front::semantic::LayoutKind::Record,
        );
        harvest_class_identity(
            &mut reg,
            "rordereddict_entries::Entry",
            &[
                "pyre_object::rordereddict_entries::Entry",
                "rordereddict_entries::Entry",
                "Entry",
            ],
            crate::front::semantic::LayoutKind::Record,
        );
        note_declared_gc(
            &mut reg,
            &[
                "pyre_object::rordereddict_entries::GcEntries",
                "rordereddict_entries::GcEntries",
                "GcEntries",
            ],
        );
        reg.gc_struct_ids
            .insert(majit_ir::descr::StructId::from_canonical("Entry"));
        // `entry_valid` is getattr(self, "entries") then getitem
        // (`ll_getitem_fast` / `ll_valid_from_flag`). The field intern
        // must be the same SomePtr, not SomeList of Impossible.
        reg.fields.insert(
            "rordereddict::RDict".to_string(),
            vec![
                (
                    "entries".to_string(),
                    "*mut rordereddict_entries::GcEntries".to_string(),
                ),
                ("num_live_items".to_string(), "usize".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["rordereddict::RDict", "RDict"]);
        bk.set_struct_fields(Rc::new(reg));

        for spelling in [
            "rordereddict_entries::GcEntries",
            "*mut rordereddict_entries::GcEntries",
            "GcEntries",
            "pyre_object::rordereddict_entries::GcEntries",
            "GcEntries<i64, *mut u8>",
            "*mut GcEntries<i64, *mut u8>",
            "rordereddict_entries::GcEntries<i64, *mut u8>",
        ] {
            assert_struct_item_gcarray_ptr(&bk.project_struct_field_type(spelling), spelling);
        }

        use crate::annotator::classdesc::ClassDef;
        let classdef = bk
            .getuniqueclassdef_for_struct_root("rordereddict::RDict")
            .expect("RDict intern");
        let interned = ClassDef::about_attribute(&classdef, "entries").expect("entries intern");
        assert_struct_item_gcarray_ptr(&interned, "RDict.entries intern");
    }

    #[test]
    fn entry_family_holder_projects_per_instantiation_class() {
        // `get_ll_dict` one `DICT` per key/value; `getuniqueclassdef`
        // one class object. A field typed as that struct keeps the
        // instantiated spelling. A local generic without the entry
        // family stays the bare template.
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pyre_object::rordereddict_entries::GcEntries".to_string(),
            vec![(
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            )],
        );
        reg.fields.insert(
            "fixture::Table".to_string(),
            vec![(
                "entries".to_string(),
                "*mut GcEntries<??TypeVar#0,??TypeVar#1>".to_string(),
            )],
        );
        reg.fields.insert(
            "Foo".to_string(),
            vec![("x".to_string(), "??TypeVar#0".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let classdef = |spelling: &str| {
            let value = bk.project_struct_field_type(spelling);
            let SomeValue::Instance(inst) = &value else {
                panic!("{spelling} must project to Instance, got {value:?}");
            };
            inst.classdef
                .clone()
                .unwrap_or_else(|| panic!("{spelling} has no classdef"))
        };
        let a = classdef("fixture::Table<u64,i64>");
        let b = classdef("fixture::Table<i64,i64>");
        assert!(
            !Rc::ptr_eq(&a, &b),
            "holder instantiations must not share one class"
        );
        assert!(
            a.borrow().name.contains("<u64,i64>"),
            "got {}",
            a.borrow().name
        );
        assert!(
            b.borrow().name.contains("<i64,i64>"),
            "got {}",
            b.borrow().name
        );
        let foo_a = classdef("Foo<i64>");
        let foo_b = classdef("Foo<u64>");
        assert!(Rc::ptr_eq(&foo_a, &foo_b));
        assert!(
            !foo_a.borrow().name.contains('<'),
            "got {}",
            foo_a.borrow().name
        );
    }

    #[test]
    fn gcarray_item_struct_projects_to_raw_ptr_and_getattr() {
        // `rordereddict.py` `DICTENTRY` is `lltype.py` `Struct` inlined in
        // `GcArray` (`get_ll_dict`); `bookkeeper.py` `getuniqueclassdef`
        // intern's classes. A ClassDef of the unsuffixed template projects
        // `??TypeVar` `key` as Impossible (`ClassDef.about_attribute`).
        use crate::flowspace::model::ConstValue;
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let gc_entries_rows = vec![
            ("length".to_string(), "usize".to_string()),
            (
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            ),
        ];
        // Harvest dual-publishes `name_path`, crate-stripped identity, and
        // the leaf (`derive_program_metadata`).
        for owner in [
            "pyre_object::rordereddict_entries::GcEntries",
            "rordereddict_entries::GcEntries",
            "GcEntries",
        ] {
            reg.fields
                .insert(owner.to_string(), gc_entries_rows.clone());
        }
        let entry_rows = vec![
            ("key".to_string(), "??TypeVar#0".to_string()),
            ("f_valid".to_string(), "bool".to_string()),
            ("value".to_string(), "??TypeVar#1".to_string()),
            ("f_hash".to_string(), "u64".to_string()),
        ];
        for owner in [
            "pyre_object::rordereddict_entries::Entry",
            "rordereddict_entries::Entry",
            "Entry",
        ] {
            reg.fields.insert(owner.to_string(), entry_rows.clone());
        }
        harvest_class_identity(
            &mut reg,
            "rordereddict_entries::GcEntries",
            &[
                "pyre_object::rordereddict_entries::GcEntries",
                "rordereddict_entries::GcEntries",
                "GcEntries",
            ],
            crate::front::semantic::LayoutKind::Record,
        );
        harvest_class_identity(
            &mut reg,
            "rordereddict_entries::Entry",
            &[
                "pyre_object::rordereddict_entries::Entry",
                "rordereddict_entries::Entry",
                "Entry",
            ],
            crate::front::semantic::LayoutKind::Record,
        );
        reg.fields.insert(
            "storage::SlotBlock".to_string(),
            vec![
                ("length".to_string(), "usize".to_string()),
                ("items".to_string(), "[storage::Slot; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::Slot".to_string(),
            vec![
                ("f_valid".to_string(), "bool".to_string()),
                ("key".to_string(), "i64".to_string()),
                ("value".to_string(), "*mut u8".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::Meta".to_string(),
            vec![("n".to_string(), "i64".to_string())],
        );
        note_declared_gc(
            &mut reg,
            &[
                "pyre_object::rordereddict_entries::GcEntries",
                "rordereddict_entries::GcEntries",
                "GcEntries",
                "storage::SlotBlock",
                "SlotBlock",
            ],
        );
        // `note_declared_gc_owner` also stores the leaf `StructId`. A
        // different GC TypeDecl that shares the leaf must not make this
        // ITEM a `GcStruct`.
        reg.gc_struct_ids
            .insert(majit_ir::descr::StructId::from_canonical("Entry"));
        let fields = Rc::new(reg);
        bk.set_struct_fields(Rc::clone(&fields));

        for root in [
            "rordereddict_entries::Entry",
            "pyre_object::rordereddict_entries::Entry",
            "Entry",
            "&rordereddict_entries::Entry",
            "*mut rordereddict_entries::Entry",
        ] {
            assert!(
                struct_root_refuses_classdef_intern(root, Some(fields.as_ref())),
                "{root} ITEM must refuse ClassDef intern"
            );
        }
        assert!(struct_root_refuses_classdef_intern(
            "storage::Slot",
            Some(fields.as_ref()),
        ));
        assert!(!struct_root_refuses_classdef_intern(
            "storage::Meta",
            Some(fields.as_ref()),
        ));
        assert!(
            struct_root_refuses_classdef_intern(
                "rordereddict_entries::Entry<StrKey, *mut PyObject>",
                Some(fields.as_ref()),
            ),
            "a monomorph ITEM is still DICTENTRY Struct"
        );

        let _pos = bk.at_position(None);
        let s_attr = bk
            .immutablevalue(&ConstValue::byte_str("key"))
            .expect("key const");
        for spelling in [
            "rordereddict_entries::Entry",
            "pyre_object::rordereddict_entries::Entry",
            "Entry",
            "*mut rordereddict_entries::Entry",
            "&rordereddict_entries::Entry",
            "*mut pyre_object::rordereddict_entries::Entry",
            "&pyre_object::rordereddict_entries::Entry",
            "storage::Slot",
            "*mut storage::Slot",
        ] {
            let SomeValue::Ptr(ptr) = bk.project_struct_field_type(spelling) else {
                panic!(
                    "{spelling} must be SomePtr of the inlined Struct, got {:?}",
                    bk.project_struct_field_type(spelling)
                );
            };
            match &ptr.ll_ptrtype.TO {
                PtrTarget::Struct(st) => {
                    assert_eq!(
                        st._gckind,
                        GcKind::Raw,
                        "{spelling} ITEM is lltype.Struct, not GcStruct"
                    );
                    assert!(
                        st.getattr_field_type("key").is_some(),
                        "{spelling} STRUCT must have key"
                    );
                }
                other => panic!("{spelling} must be Ptr(Struct), got {other:?}"),
            }
            let s_key = ptr
                .getattr(&s_attr)
                .unwrap_or_else(|err| panic!("{spelling}.key getattr: {err:?}"));
            assert!(
                !matches!(s_key, SomeValue::Impossible),
                "{spelling}.key must not be Impossible, got {s_key:?}"
            );
        }
        for root in [
            "rordereddict_entries::Entry",
            "pyre_object::rordereddict_entries::Entry",
            "Entry",
        ] {
            assert!(
                bk.classdef_for_known_struct_root(root).is_none(),
                "DICTENTRY must not intern a ClassDef ({root})"
            );
        }
        // The unsuffixed template is `lltype.py` `Struct`. `ensure_session`
        // must not mint a ClassDef (`Instance ∪ Ptr` at mergeinputargs).
        assert!(
            bk.getuniqueclassdef_for_struct_root("rordereddict_entries::Entry")
                .is_err(),
            "New intern of the unsuffixed ITEM must refuse"
        );
        // A monomorph is still `lltype.py` `Struct` (`rordereddict.py`
        // `DICTENTRY`). `bookkeeper.py` `getuniqueclassdef` intern's
        // classes, not that Struct.
        assert!(
            bk.getuniqueclassdef_for_struct_root(
                "rordereddict_entries::Entry<StrKey, *mut PyObject>"
            )
            .is_err(),
            "New intern of a monomorph ITEM must refuse"
        );
        assert!(
            bk.getuniqueclassdef_for_struct_root("rordereddict_entries::Entry")
                .is_err(),
            "intern of a monomorph must not mint the template ClassDef"
        );
        assert!(
            matches!(
                bk.project_struct_field_type("storage::Meta"),
                SomeValue::Instance(ref inst) if inst.classdef.is_some()
            ),
            "a non-GcArray-item Struct still intern's as ClassDef"
        );
    }

    #[test]
    fn production_dictentry_item_is_someptr_not_classdef() {
        // Production harvest of `rordereddict.py` `DICTENTRY` /
        // `DICTENTRYARRAY`. The fixture above seeds two-field `GcEntries`
        // rows by hand; Charon may add a header field, which would make
        // `flexible_gcarray_wrapper_items_field` miss and intern the
        // unsuffixed ITEM as SomeInstance beside dest's SomePtr
        // (`mergeinputargs` Instance ∪ Ptr on `RDict::entry_at`).
        use crate::annotator::model::SomeValue;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let Some(object) = crate::test_support::load_ullbc_if_present(
            crate::runtime_names::artifacts::OBJECT_ULLBC,
        ) else {
            return;
        };
        let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
            &[object],
            crate::HostStaticAddrs::default(),
            &[],
            &["entry_at", "get_slot"],
        )
        .expect("lower rordereddict entry_at/get_slot");

        let dump_owner = |needle: &str| -> String {
            let mut lines: Vec<String> = program
                .struct_fields
                .fields
                .iter()
                .filter(|(owner, _)| owner.contains(needle))
                .map(|(owner, rows)| {
                    let fields = rows
                        .iter()
                        .map(|row| format!("{}:{}", row.name, row.ty))
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{owner} [{fields}]")
                })
                .collect();
            lines.sort();
            if lines.is_empty() {
                format!("(no owner containing {needle})")
            } else {
                lines.join("\n")
            }
        };

        let gc_entries_rows = program
            .struct_fields
            .fields
            .iter()
            .filter(|(owner, _)| {
                majit_ir::descr::strip_generic_args(owner)
                    .rsplit("::")
                    .next()
                    == Some("GcEntries")
            })
            .map(|(owner, rows)| (owner.clone(), rows.clone()))
            .collect::<Vec<_>>();
        assert!(
            gc_entries_rows
                .iter()
                .any(|(_, rows)| { flexible_gcarray_wrapper_items_field(rows).is_some() }),
            "production GcEntries must be the two-field GcArray wrapper\n{}",
            dump_owner("GcEntries")
        );

        let fields = Rc::new(program.struct_fields.clone());
        assert!(
            struct_root_is_gcarray_item(fields.as_ref(), "rordereddict_entries::Entry"),
            "unsuffixed DICTENTRY must be the inlined ITEM\n{}\n{}",
            dump_owner("GcEntries"),
            dump_owner("Entry")
        );
        assert!(
            !struct_root_is_gcarray_item(
                fields.as_ref(),
                "rordereddict_entries::Entry<dictmultiobject::ObjectKey, ()>"
            ),
            "the unsuffixed intern-key helper rejects a <…> spelling"
        );
        assert!(
            struct_root_template_is_gcarray_item(
                fields.as_ref(),
                "rordereddict_entries::Entry<dictmultiobject::ObjectKey, ()>"
            ),
            "a monomorph is still the DICTENTRY Struct"
        );

        let bk = bk();
        bk.set_struct_fields(Rc::clone(&fields));
        assert!(
            struct_root_refuses_classdef_intern(
                "rordereddict_entries::Entry",
                Some(fields.as_ref())
            ),
            "unsuffixed ITEM must refuse ClassDef intern"
        );
        assert!(
            struct_root_refuses_classdef_intern(
                "rordereddict_entries::Entry<dictmultiobject::ObjectKey, ()>",
                Some(fields.as_ref())
            ),
            "a monomorph ITEM must refuse ClassDef intern"
        );
        assert!(
            bk.classdef_for_known_struct_root("rordereddict_entries::Entry")
                .is_none(),
            "unsuffixed ITEM must not intern a ClassDef"
        );
        let SomeValue::Ptr(ptr) = bk.project_struct_field_type("rordereddict_entries::Entry")
        else {
            panic!(
                "unsuffixed ITEM must project SomePtr, got {:?}",
                bk.project_struct_field_type("rordereddict_entries::Entry")
            );
        };
        match &ptr.ll_ptrtype.TO {
            PtrTarget::Struct(st) => {
                assert_eq!(st._gckind, GcKind::Raw, "DICTENTRY is lltype.Struct");
            }
            other => panic!("DICTENTRY SomePtr must point at a Struct, got {other:?}"),
        }

        assert_struct_item_gcarray_ptr(
            &bk.project_struct_field_type("rordereddict_entries::GcEntries"),
            "production unsuffixed GcEntries",
        );
        assert_struct_item_gcarray_ptr(
            &bk.project_struct_field_type("*mut rordereddict_entries::GcEntries"),
            "production *mut unsuffixed GcEntries",
        );
        let rdict_entries: Vec<(String, String)> = program
            .struct_fields
            .fields
            .iter()
            .filter(|(owner, _)| {
                majit_ir::descr::strip_generic_args(owner)
                    .rsplit("::")
                    .next()
                    == Some("RDict")
            })
            .filter_map(|(owner, rows)| {
                rows.iter()
                    .find(|row| row.name == "entries")
                    .map(|row| (owner.clone(), row.ty.clone()))
            })
            .collect();
        assert!(
            !rdict_entries.is_empty(),
            "production RDict must harvest an entries field\n{}",
            dump_owner("RDict")
        );
        for (owner, ty) in &rdict_entries {
            assert_struct_item_gcarray_ptr(
                &bk.project_struct_field_type(ty),
                &format!("{owner}.entries ({ty})"),
            );
        }

        let path_gc = crate::front::mir::spelling_path_is_declared_gc(
            &fields.gc_struct_ids,
            "rordereddict_entries::Entry",
        );
        let leaf_gc = crate::front::mir::spelling_is_declared_gc(
            &fields.gc_struct_ids,
            "rordereddict_entries::Entry",
        );
        let mut item_casts = Vec::new();
        for function in &program.functions {
            for (bi, block) in function.graph().blocks.iter().enumerate() {
                for (oi, op) in block.operations.iter().enumerate() {
                    let Some(root) = crate::model::cast_instance_root(&op.kind) else {
                        continue;
                    };
                    if struct_root_is_gcarray_item(fields.as_ref(), root) {
                        let prev = oi
                            .checked_sub(1)
                            .and_then(|i| block.operations.get(i))
                            .map(|prev| format!("{:?}", prev.kind))
                            .unwrap_or_else(|| "(first op)".into());
                        item_casts.push(format!(
                            "{}::{} self={:?} bb{bi} op{oi} -> {root}; prev={prev}",
                            function.module_path, function.name, function.self_ty_root
                        ));
                    }
                }
            }
        }
        assert!(
            item_casts.is_empty(),
            "call dest of *mut DICTENTRY must not emit cast_instance\n\
             path_gc={path_gc} leaf_gc={leaf_gc}\n{}",
            item_casts.join("\n")
        );
    }

    #[test]
    fn project_struct_field_type_object_item_flexible_gcarray_stays_list() {
        // `GcArray(ITEM)` of a GC object pointer (`rlist.py`
        // `FixedSizeListRepr`) stays a list. A primitive-item wrapper
        // stays `SomePtr` (`typed_items_block_projects_to_gcarray_ptr`).
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::ObjBlock".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                ("items".to_string(), "[PyObjectRef; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        note_declared_gc(&mut reg, &["storage::ObjBlock", "ObjBlock"]);
        bk.set_struct_fields(Rc::new(reg));

        for spelling in ["storage::ObjBlock", "*mut storage::ObjBlock"] {
            let got = bk.project_struct_field_type(spelling);
            let SomeValue::List(list) = got else {
                panic!("{spelling} must stay SomeList, got {got:?}")
            };
            assert!(
                matches!(list.listdef.s_value(), SomeValue::Instance(_)),
                "{spelling} object-item list must keep the instance item, got {:?}",
                list.listdef.s_value()
            );
        }
    }

    #[test]
    fn project_struct_field_type_items_block_leaf_ptr_matches_cast_root() {
        // Harvest dual-publishes full + crate-stripped keys; the Charon
        // field/tuple AST keeps the TypeDecl leaf (`ItemsBlock`) which
        // is not a `fields` alias after harden / leaf_free. CAST and
        // FUNC.ARGS use `class_identity_spelling` (`object_array::ItemsBlock`).
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let items_rows = vec![
            ("capacity".to_string(), "usize".to_string()),
            ("items".to_string(), "[PyObjectRef; 0]".to_string()),
        ];
        let identity = "object_array::ItemsBlock";
        let full = "pyre_object::object_array::ItemsBlock";
        for key in [full, identity] {
            reg.fields.insert(key.to_string(), items_rows.clone());
        }
        harvest_class_identity(
            &mut reg,
            identity,
            &[full, identity, "ItemsBlock"],
            crate::front::semantic::LayoutKind::Record,
        );
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        note_declared_gc(&mut reg, &[identity, "ItemsBlock"]);
        bk.set_struct_fields(Rc::new(reg));

        let from_leaf = bk.project_struct_field_type("*mut ItemsBlock");
        let from_ident = bk.project_struct_field_type("*mut object_array::ItemsBlock");
        let SomeValue::List(leaf_list) = &from_leaf else {
            panic!("*mut ItemsBlock must be SomeList, got {from_leaf:?}");
        };
        let SomeValue::List(ident_list) = &from_ident else {
            panic!("*mut object_array::ItemsBlock must be SomeList, got {from_ident:?}");
        };
        // A GcArray wrapper has no ClassDef (`lltype.py` `GcArray`), so
        // each projection is its own `ListDef`; both spellings resolve to
        // the same GcArray root and item annotation.
        assert_eq!(leaf_list.listdef.s_value(), ident_list.listdef.s_value());

        let SomeValue::Tuple(t) = bk.project_struct_field_type("(*mut ItemsBlock,bool)") else {
            panic!("tuple payload must be SomeTuple");
        };
        assert!(matches!(t.items[0], SomeValue::List(_)));
        assert!(matches!(t.items[1], SomeValue::Bool(_)));
    }

    #[test]
    fn project_struct_field_type_gcarray_wrapper_uses_leaf_when_qualified_empty() {
        // 5-crate join: a foreign Opaque identity key lands empty
        // (`register_ambiguous_opaque_or_union_identity`); the leaf
        // keeps the defining `{integer, [T; 0]}` rows. `intern_class_key`
        // still rewrites the leaf onto that identity spelling.
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let identity = "lltypesystem::rlist::TypedItemsBlock";
        let full = "majit_rlib::lltypesystem::rlist::TypedItemsBlock";
        let leaf = "TypedItemsBlock";
        let wrapper_rows = vec![
            ("capacity".to_string(), "usize".to_string()),
            ("items".to_string(), "[u64;0]".to_string()),
        ];
        reg.fields
            .insert(identity.to_string(), Vec::<(String, String)>::new());
        reg.fields
            .insert(full.to_string(), Vec::<(String, String)>::new());
        reg.fields.insert(leaf.to_string(), wrapper_rows);
        harvest_class_identity(
            &mut reg,
            identity,
            &[full, identity, leaf],
            crate::front::semantic::LayoutKind::Record,
        );
        note_declared_gc(&mut reg, &[full, identity, leaf]);
        let fields = Rc::new(reg);
        bk.set_struct_fields(Rc::clone(&fields));

        for spelling in [
            leaf,
            identity,
            full,
            "*mut TypedItemsBlock",
            "*mut lltypesystem::rlist::TypedItemsBlock",
        ] {
            let got = bk.project_struct_field_type(spelling);
            let SomeValue::Ptr(ptr) = got else {
                panic!("{spelling} must be SomePtr(GcArray), got {got:?}");
            };
            assert!(
                matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
                "{spelling} must be Ptr(GcArray), got {:?}",
                ptr.ll_ptrtype.TO
            );
        }
        assert!(
            struct_root_refuses_classdef_intern(identity, Some(fields.as_ref())),
            "empty identity key must still refuse ClassDef intern"
        );
    }

    #[test]
    fn project_struct_field_type_withdrawn_struct_leaf_is_not_interned() {
        // Harvest dual-publishes `class_identity[RDict]` onto
        // `rordereddict::RDict` while harden / leaf_free drops
        // `fields["RDict"]`. GcArray intern must not rebind that
        // withdrawn leaf into the registered-struct arm.
        use crate::front::StructFieldRegistry;

        let identity = "rordereddict::RDict";
        let rows = vec![
            ("num_items".to_string(), "usize".to_string()),
            ("resize_counter".to_string(), "usize".to_string()),
        ];
        let project = |with_leaf_identity: bool| {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert(identity.to_string(), rows.clone());
            let aliases: &[&str] = if with_leaf_identity {
                &[identity, "RDict"]
            } else {
                &[identity]
            };
            harvest_class_identity(
                &mut reg,
                identity,
                aliases,
                crate::front::semantic::LayoutKind::Record,
            );
            note_declared_gc(&mut reg, &[identity]);
            bk.set_struct_fields(Rc::new(reg));
            bk.project_struct_field_type("RDict")
        };

        let with_leaf = project(true);
        let without_leaf = project(false);
        assert_eq!(
            with_leaf, without_leaf,
            "GcArray intern must not change a withdrawn struct leaf, with={with_leaf:?} without={without_leaf:?}"
        );
        if let SomeValue::Instance(inst) = &with_leaf {
            let name = inst.classdef.as_ref().map(|cd| cd.borrow().name.clone());
            assert_ne!(
                name.as_deref(),
                Some(identity),
                "withdrawn RDict leaf must not intern as {identity}, got {with_leaf:?}"
            );
        }
    }

    #[test]
    fn project_struct_field_type_struct_item_gcarray_uses_qualified_item_rows() {
        // Harvest stores `[module::Entry<…>;0]`. Wrapper args substitute
        // the TypeVars; intern OF is that instantiation. A second same-leaf
        // `Entry` does not steal the rows.
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let gc_entries_rows = vec![
            ("length".to_string(), "usize".to_string()),
            (
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            ),
        ];
        reg.fields.insert(
            "rordereddict_entries::GcEntries".to_string(),
            gc_entries_rows.clone(),
        );
        reg.fields.insert("GcEntries".to_string(), gc_entries_rows);
        reg.fields.insert(
            "rordereddict_entries::Entry".to_string(),
            vec![
                ("key".to_string(), "??TypeVar#0".to_string()),
                ("f_valid".to_string(), "bool".to_string()),
                ("value".to_string(), "??TypeVar#1".to_string()),
                ("f_hash".to_string(), "u64".to_string()),
            ],
        );
        reg.fields.insert(
            "counter::Entry".to_string(),
            vec![("n".to_string(), "i64".to_string())],
        );
        note_declared_gc(&mut reg, &["rordereddict_entries::GcEntries", "GcEntries"]);
        bk.set_struct_fields(Rc::new(reg));

        for spelling in [
            "GcEntries<i64, *mut u8>",
            "*mut GcEntries<i64, *mut u8>",
            "rordereddict_entries::GcEntries<i64, *mut u8>",
        ] {
            let got = bk.project_struct_field_type(spelling);
            assert_struct_item_gcarray_ptr(&got, spelling);
            match &got {
                SomeValue::Ptr(ptr) => match &ptr.ll_ptrtype.TO {
                    crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Array(arr) => {
                        match &arr.OF {
                            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Struct(
                                st,
                            ) => assert_eq!(
                                st._name,
                                "rordereddict_entries::Entry<i64,*mut u8>",
                                "{spelling} ARRAY.OF must be the instantiated Entry"
                            ),
                            other => panic!("{spelling} ITEM must be STRUCT, got {other:?}"),
                        }
                    }
                    other => panic!("{spelling} must be Ptr(GcArray), got {other:?}"),
                },
                other => panic!("{spelling} must be SomePtr, got {other:?}"),
            }
        }
    }

    #[test]
    fn project_struct_field_type_struct_item_gcarray_undecidable_field_declines() {
        // A leftover `??` field cannot be guessed as a GC pointer. The
        // arm returns None and intern stays the wrapping instance.
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::SlotBlock".to_string(),
            vec![
                ("length".to_string(), "usize".to_string()),
                ("items".to_string(), "[storage::Slot; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::Slot".to_string(),
            vec![
                ("f_valid".to_string(), "bool".to_string()),
                ("payload".to_string(), "??unresolved".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["storage::SlotBlock", "SlotBlock"]);
        bk.set_struct_fields(Rc::new(reg));

        for spelling in ["storage::SlotBlock", "*mut storage::SlotBlock"] {
            let got = bk.project_struct_field_type(spelling);
            if let SomeValue::Ptr(ptr) = &got {
                assert!(
                    !matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
                    "{spelling} undecidable ITEM field must decline GcArray intern, got {got:?}"
                );
            }
        }
    }

    #[test]
    fn project_struct_field_type_entries_getitem_rtypes_interior_field() {
        // Intern, getattr, and rtype_getattr of the array field are the
        // same `Ptr(GcArray(STRUCT))`. getitem is `SomeInteriorPtr`;
        // `.f_valid` rtypes as `getinteriorfield` (`rptr.py`
        // `InteriorPtrRepr.rtype_getattr`, `ll_valid_from_flag`).
        use std::cell::RefCell;
        use std::sync::Arc;

        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInstance, SomeInteger, SomeString};
        use crate::flowspace::model::{Hlvalue, SpaceOperation, Variable};
        use crate::flowspace::operation::{HLOperation, OpKind};
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        use crate::translator::rtyper::rmodel::{InteriorPtrRepr, Repr};
        use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList, RPythonTyper};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::DictTable".to_string(),
            vec![("entries".to_string(), "*mut storage::SlotBlock".to_string())],
        );
        reg.fields.insert(
            "storage::SlotBlock".to_string(),
            vec![
                ("length".to_string(), "usize".to_string()),
                ("items".to_string(), "[storage::Slot; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::Slot".to_string(),
            vec![
                ("f_valid".to_string(), "bool".to_string()),
                ("key".to_string(), "i64".to_string()),
                ("value".to_string(), "*mut u8".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["storage::SlotBlock"]);
        ann.bookkeeper.set_struct_fields(Rc::new(reg));
        let classdef = ann
            .bookkeeper
            .getuniqueclassdef_for_struct_root("storage::DictTable")
            .expect("DictTable intern");
        let interned = ClassDef::about_attribute(&classdef, "entries").expect("entries intern");
        assert_struct_item_gcarray_ptr(&interned, "DictTable.entries intern");

        let mut table = Variable::named("table");
        ann.setbinding(
            &mut table,
            SomeValue::Instance(SomeInstance::new(
                Some(classdef),
                false,
                std::collections::BTreeMap::new(),
            )),
        );
        let hl_get = HLOperation::new(
            OpKind::GetAttr,
            vec![
                Hlvalue::Variable(table),
                Hlvalue::Constant(Constant::new(ConstValue::byte_str("entries"))),
            ],
        );
        let s_entries = hl_get.consider(&ann).expect("getattr entries").unwrap();
        match (&interned, &s_entries) {
            (SomeValue::Ptr(intern_ptr), SomeValue::Ptr(get_ptr)) => {
                assert_eq!(
                    intern_ptr.ll_ptrtype, get_ptr.ll_ptrtype,
                    "getattr of the interned field must be the interned SomePtr"
                );
            }
            _ => panic!(
                "intern and getattr must both be SomePtr, intern={interned:?} getattr={s_entries:?}"
            ),
        }
        assert_struct_item_gcarray_ptr(&s_entries, "getattr entries");

        let mut entries = Variable::named("entries");
        ann.setbinding(&mut entries, s_entries.clone());
        let mut idx = Variable::named("i");
        ann.setbinding(&mut idx, SomeValue::Integer(SomeInteger::new(true, true)));
        let hl_item = HLOperation::new(
            OpKind::GetItem,
            vec![Hlvalue::Variable(entries), Hlvalue::Variable(idx)],
        );
        let s_elem = hl_item.consider(&ann).expect("getitem entries").unwrap();
        let SomeValue::InteriorPtr(iptr) = &s_elem else {
            panic!("GcArray of STRUCT getitem must be SomeInteriorPtr, got {s_elem:?}");
        };

        let mut elem = Variable::named("elem");
        ann.setbinding(&mut elem, s_elem.clone());
        let hl_valid = HLOperation::new(
            OpKind::GetAttr,
            vec![
                Hlvalue::Variable(elem),
                Hlvalue::Constant(Constant::new(ConstValue::byte_str("f_valid"))),
            ],
        );
        let s_valid = hl_valid.consider(&ann).expect("getattr f_valid").unwrap();
        assert!(
            matches!(s_valid, SomeValue::Bool(_)),
            "interior field f_valid must be SomeBool, got {s_valid:?}"
        );

        let rtyper = Rc::new(RPythonTyper::new(&ann));
        let r_entries = rtyper
            .getrepr(&s_entries)
            .expect("rtype of interned entries");
        assert_eq!(r_entries.class_name(), "PtrRepr");
        match r_entries.lowleveltype() {
            LowLevelType::Ptr(ptr) => match &ptr.TO {
                PtrTarget::Array(arr) => match &arr.OF {
                    LowLevelType::Struct(st) => assert!(
                        st.getattr_field_type("f_valid").is_some(),
                        "rtype_getattr of entries must be Ptr(GcArray(ENTRY))"
                    ),
                    other => panic!("rtype ITEM must be STRUCT, got {other:?}"),
                },
                other => panic!("rtype must be Ptr(GcArray), got {other:?}"),
            },
            other => panic!("rtype must be Ptr, got {other:?}"),
        }

        let r_iptr = Arc::new(InteriorPtrRepr::new(iptr.ll_ptrtype.clone()));
        let r_iptr_dyn: Arc<dyn Repr> = r_iptr.clone();
        let r_bool = rtyper.getprimitiverepr(&LowLevelType::Bool).unwrap();
        let llops = Rc::new(RefCell::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(
            rtyper,
            SpaceOperation::new(
                "getattr".to_string(),
                Vec::new(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops,
        );
        let v_self = Variable::new();
        v_self.set_concretetype(Some(r_iptr.lowleveltype().clone()));
        let mut s_attr = SomeString::new(false, false);
        s_attr.inner.base.const_box = Some(Constant::new(ConstValue::byte_str("f_valid")));
        hop.args_v.borrow_mut().extend([
            Hlvalue::Variable(v_self),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::byte_str("f_valid"),
                LowLevelType::Void,
            )),
        ]);
        hop.args_s
            .borrow_mut()
            .extend([s_elem, SomeValue::String(s_attr)]);
        hop.args_r
            .borrow_mut()
            .extend([Some(r_iptr_dyn), Some(r_bool.clone())]);
        *hop.r_result.borrow_mut() = Some(r_bool);

        let result = r_iptr
            .rtype_getattr(&hop)
            .expect("InteriorPtrRepr.rtype_getattr")
            .expect("getinteriorfield result");
        assert!(matches!(result, Hlvalue::Variable(_)));
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().any(|op| op.opname == "getinteriorfield"),
            "entries[i].f_valid must rtype as getinteriorfield, ops={:?}",
            ops.ops
                .iter()
                .map(|op| op.opname.as_str())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn flexible_gcarray_items_field_is_the_declared_tail_not_the_leaf() {
        use crate::front::StructFieldRegistry;

        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::VarBuf".to_string(),
            vec![
                ("count".to_string(), "usize".to_string()),
                ("payload".to_string(), "[i64; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "GcEntries".to_string(),
            vec![("flag".to_string(), "bool".to_string())],
        );
        reg.fields.insert(
            "FixedObjectArray".to_string(),
            vec![("note".to_string(), "i64".to_string())],
        );

        assert_eq!(
            flexible_gcarray_items_field(&reg, "storage::VarBuf"),
            Some(("payload".to_string(), "[i64; 0]".to_string())),
            "a renamed struct whose last field is [T; 0] is the array"
        );
        assert_eq!(
            flexible_gcarray_items_field(&reg, "GcEntries"),
            None,
            "same leaf as DICTENTRYARRAY without a flexible tail is not the array"
        );
        assert_eq!(
            flexible_gcarray_items_field(&reg, "FixedObjectArray"),
            None,
            "same leaf as the object array without a flexible tail is not the array"
        );

        reg.fields.insert(
            "storage::FlaggedBuf".to_string(),
            vec![
                ("flag".to_string(), "bool".to_string()),
                ("count".to_string(), "usize".to_string()),
                ("payload".to_string(), "[i64; 0]".to_string()),
            ],
        );
        assert_eq!(
            flexible_gcarray_items_field(&reg, "storage::FlaggedBuf"),
            Some(("payload".to_string(), "[i64; 0]".to_string())),
            "a GcStruct with prefix fields still records _arrayfld as the tail"
        );
    }

    #[test]
    fn undeclared_two_field_flexible_tail_stays_struct() {
        // `lltype.py` `GcArray` is a declared type. A two-field
        // `{integer, [T; 0]}` without a `GcType` fact is a Struct with
        // `_arrayfld`; prefix reads stay getattr.
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::VarBuf".to_string(),
            vec![
                ("count".to_string(), "usize".to_string()),
                ("payload".to_string(), "[i64; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::MarkerBuf".to_string(),
            vec![
                ("marker".to_string(), "u8".to_string()),
                ("tail".to_string(), "[u64; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "GcEntries".to_string(),
            vec![("flag".to_string(), "bool".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        match bk.project_struct_field_type("storage::VarBuf") {
            SomeValue::Instance(_) => {}
            other => {
                panic!("undeclared two-field [T; 0] tail must stay SomeInstance, got {other:?}")
            }
        }
        match bk.project_struct_field_type("*mut storage::VarBuf") {
            SomeValue::Instance(_) => {}
            other => panic!(
                "pointer to an undeclared two-field [T; 0] tail must stay SomeInstance, got {other:?}"
            ),
        }
        match bk.project_struct_field_type("storage::MarkerBuf") {
            SomeValue::Instance(_) => {}
            other => panic!("undeclared {{u8, [T; 0]}} must stay SomeInstance, got {other:?}"),
        }
        match bk.project_struct_field_type("GcEntries") {
            SomeValue::List(_) => {
                panic!("same-leaf GcEntries without a flexible tail must not project as a list")
            }
            SomeValue::Instance(_) => {}
            other => panic!("expected the wrapping struct instance, got {other:?}"),
        }
    }

    #[test]
    fn flagged_flexible_tail_keeps_fixed_fields() {
        // Three-field `{flag, count, payload:[T;0]}` is a GcStruct with
        // `_arrayfld`, not GcArray. The two-field wrapper
        // `{count, payload}` is the array itself.
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::FlaggedBuf".to_string(),
            vec![
                ("flag".to_string(), "bool".to_string()),
                ("count".to_string(), "usize".to_string()),
                ("payload".to_string(), "[i64; 0]".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));

        match bk.project_struct_field_type("storage::FlaggedBuf") {
            SomeValue::Instance(inst) => {
                assert!(
                    inst.classdef.is_some(),
                    "a GcStruct with prefix fields keeps its ClassDef"
                );
            }
            other => panic!("three-field [T; 0] tail must stay SomeInstance, got {other:?}"),
        }
        match bk.project_struct_field_type("*mut storage::FlaggedBuf") {
            SomeValue::Instance(inst) => {
                assert!(
                    inst.classdef.is_some(),
                    "pointer to a GcStruct with prefix fields keeps its ClassDef"
                );
                assert!(inst.can_be_none, "*mut of a classed pointee can be null");
            }
            other => {
                panic!("pointer to a three-field [T; 0] tail must stay SomeInstance, got {other:?}")
            }
        }

        let classdef = bk
            .getuniqueclassdef_for_struct_root("storage::FlaggedBuf")
            .expect("FlaggedBuf registers");
        let guard = classdef.borrow();
        let flag = guard.attrs.get("flag").expect("flag field kept");
        assert!(
            matches!(flag.s_value, SomeValue::Bool(_)),
            "flag must stay a bool field, got {:?}",
            flag.s_value
        );
        let count = guard.attrs.get("count").expect("count field kept");
        assert!(
            matches!(count.s_value, SomeValue::Integer(_)),
            "count must stay an integer field, got {:?}",
            count.s_value
        );
    }

    #[test]
    fn typed_items_block_projects_to_gcarray_ptr() {
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "lltypesystem::rlist::TypedItemsBlock".to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        note_declared_gc(
            &mut reg,
            &["lltypesystem::rlist::TypedItemsBlock", "TypedItemsBlock"],
        );
        bk.set_struct_fields(Rc::new(reg));

        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
        let want_of = scalar_lltype("u64").expect("u64 is a Number");
        for spelling in [
            "lltypesystem::rlist::TypedItemsBlock",
            "*mut lltypesystem::rlist::TypedItemsBlock",
            "TypedItemsBlock",
            "*mut TypedItemsBlock",
        ] {
            let SomeValue::Ptr(ptr) = bk.project_struct_field_type(spelling) else {
                panic!("{spelling} must project to SomePtr(GcArray)")
            };
            match &ptr.ll_ptrtype.TO {
                PtrTarget::Array(arr) => assert_eq!(
                    arr.OF, want_of,
                    "{spelling} ITEM must follow scalar_lltype(u64), got {:?}",
                    arr.OF
                ),
                other => panic!("{spelling} must be Ptr(GcArray), got {other:?}"),
            }
        }
    }

    #[test]
    fn declared_flexible_gcarray_item_follows_of() {
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "storage::USizeBlock".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                ("items".to_string(), "[usize; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "storage::ISizeBlock".to_string(),
            vec![
                ("len".to_string(), "isize".to_string()),
                ("items".to_string(), "[isize; 0]".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["storage::USizeBlock", "storage::ISizeBlock"]);
        bk.set_struct_fields(Rc::new(reg));

        let of_of = |spelling: &str| -> LowLevelType {
            let SomeValue::Ptr(ptr) = bk.project_struct_field_type(spelling) else {
                panic!("{spelling} must project to SomePtr(GcArray)")
            };
            match ptr.ll_ptrtype.TO {
                PtrTarget::Array(arr) => arr.OF,
                other => panic!("{spelling} must be Ptr(GcArray), got {other:?}"),
            }
        };
        assert_eq!(of_of("storage::USizeBlock"), LowLevelType::Unsigned);
        assert_eq!(of_of("*mut storage::USizeBlock"), LowLevelType::Unsigned);
        assert_eq!(of_of("storage::ISizeBlock"), LowLevelType::Signed);
        assert_eq!(of_of("*mut storage::ISizeBlock"), LowLevelType::Signed);
    }

    #[test]
    fn erased_byte_tail_block_is_instance_not_list() {
        // `GcTypedArray { len, items: [u8; 0] }`: ITEM is ArrayKind, not
        // Unsigned. The block intern's as SomeInstance so a later cast
        // onto `[PyObject]` can install the object item (`rlist.py`
        // `AbstractBaseListRepr.recast`).
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "object_array::GcTypedArray".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                ("items".to_string(), "[u8; 0]".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["object_array::GcTypedArray", "GcTypedArray"]);
        bk.set_struct_fields(Rc::new(reg));

        for spelling in [
            "object_array::GcTypedArray",
            "*mut object_array::GcTypedArray",
        ] {
            let got = bk.project_struct_field_type(spelling);
            let SomeValue::Instance(inst) = got else {
                panic!("{spelling} must intern as SomeInstance, got {got:?}")
            };
            assert!(
                inst.classdef.is_some(),
                "{spelling} must keep its ClassDef, not collapse to a byte list"
            );
        }
    }

    #[test]
    fn w_list_object_seeds_flattened_int_items_block_as_gcarray_ptr() {
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "W_ListObject".to_string(),
            vec![
                ("length".to_string(), "i64".to_string()),
                ("int_items".to_string(), "IntArray".to_string()),
                ("float_items".to_string(), "FloatArray".to_string()),
            ],
        );
        reg.fields.insert(
            "IntArray".to_string(),
            vec![
                ("block".to_string(), "*mut TypedItemsBlock".to_string()),
                ("len".to_string(), "usize".to_string()),
            ],
        );
        reg.fields.insert(
            "FloatArray".to_string(),
            vec![
                ("block".to_string(), "*mut TypedItemsBlock".to_string()),
                ("len".to_string(), "usize".to_string()),
            ],
        );
        reg.fields.insert(
            "TypedItemsBlock".to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        note_declared_gc(&mut reg, &["TypedItemsBlock"]);
        bk.set_struct_fields(Rc::new(reg));

        let classdef = bk
            .getuniqueclassdef_for_struct_root("W_ListObject")
            .expect("W_ListObject registers");
        let guard = classdef.borrow();
        let block = guard
            .attrs
            .get("int_items.block")
            .expect("int_items.block attr projected");
        let SomeValue::Ptr(ptr) = &block.s_value else {
            panic!(
                "int_items.block must be SomePtr(GcArray), got {:?}",
                block.s_value
            );
        };
        assert!(
            matches!(ptr.ll_ptrtype.TO, PtrTarget::Array(_)),
            "int_items.block must be Ptr(GcArray), got {:?}",
            ptr.ll_ptrtype.TO
        );
        let len = guard
            .attrs
            .get("int_items.len")
            .expect("int_items.len attr projected");
        assert!(
            matches!(len.s_value, SomeValue::Integer(_)),
            "int_items.len must be Signed, got {:?}",
            len.s_value
        );
    }

    #[test]
    fn float_array_block_item_is_float() {
        use crate::annotator::model::SomeValue;

        let bk = bk();
        let SomeValue::List(array) = bk.project_struct_field_type("[f64]") else {
            panic!("FloatArray block spelling [f64] must project to a list")
        };
        assert!(
            matches!(array.listdef.s_value(), SomeValue::Float(_)),
            "FloatArray block item must be Float, not the storage word"
        );
    }

    #[test]
    fn qualified_fixed_object_array_projects_typed_instance_items() {
        use crate::annotator::model::SomeValue;
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pyre_object::object_array::FixedObjectArray".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                (
                    "_items".to_string(),
                    "[pyre_object::PyObjectRef; 0]".to_string(),
                ),
            ],
        );
        reg.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("type_ptr".to_string(), "usize".to_string())],
        );
        note_declared_gc(
            &mut reg,
            &[
                "pyre_object::object_array::FixedObjectArray",
                "FixedObjectArray",
            ],
        );
        bk.set_struct_fields(Rc::new(reg));

        let SomeValue::List(array) =
            bk.project_struct_field_type("*mut pyre_object::object_array::FixedObjectArray")
        else {
            panic!("qualified FixedObjectArray pointer must project to its item list")
        };
        let SomeValue::Instance(item) = array.listdef.s_value() else {
            panic!("FixedObjectArray item must be a PyObject instance")
        };
        assert!(
            item.classdef.is_some(),
            "PyObject item must keep its ClassDef"
        );
    }

    #[test]
    fn project_struct_field_type_raw_ptr_to_unregistered_pointee_is_classdef_less() {
        // `*mut TlsConnection` is rffi Address of an opaque C type
        // (`native_result` Ok payload). An unregistered pointee must not
        // stay Impossible: getattr of Result::Ok.__pos_0 would Block.
        use crate::annotator::model::SomeValue;
        let bk = bk();
        match bk.project_struct_field_type("*mut TlsConnection") {
            SomeValue::Instance(inst) => {
                assert!(
                    inst.classdef.is_none(),
                    "opaque C pointer is the classdef-less Ref fold"
                );
                assert!(inst.can_be_none, "a stored raw pointer can be null");
            }
            other => panic!("expected classdef-less instance, got {other:?}"),
        }
    }

    #[test]
    fn intern_nongc_raw_ptr_uses_harvested_layout_not_spelling() {
        use crate::front::StructFieldRegistry;

        let (layouts, _ids) =
            crate::test_support::raw_layout_table_for(&["foo::bar_state", "bar_state"]);
        let empty = StructFieldRegistry::default();
        assert!(!intern_nongc_raw_ptr_result_is_int_bank(
            &empty,
            &layouts,
            "*mut foo::bar_state"
        ));
        assert!(!intern_nongc_raw_ptr_result_is_int_bank(
            &empty,
            &layouts,
            "*const foo::bar_state"
        ));
        assert!(!intern_nongc_raw_ptr_result_is_int_bank(
            &empty,
            &layouts,
            "*mut SomeUndeclared"
        ));
        assert_eq!(
            raw_ptr_undeclared_opaque_pointee(Some(&layouts), "*mut SomeUndeclared"),
            Some("SomeUndeclared")
        );
        assert_eq!(
            raw_ptr_undeclared_opaque_pointee(Some(&layouts), "*mut foo::bar_state"),
            None
        );
        assert_eq!(raw_ptr_undeclared_opaque_pointee(None, "*mut u8"), None);
        assert!(!intern_nongc_raw_ptr_result_is_int_bank(
            &empty,
            &layouts,
            "PyObjectRef"
        ));
        assert!(!intern_nongc_raw_ptr_result_is_int_bank(
            &empty, &layouts, "*mut u8"
        ));
        assert!(owner_layout_is_declared_with(&layouts, "foo::bar_state"));
        assert!(!owner_layout_is_declared_with(&layouts, "SomeUndeclared"));
    }

    #[test]
    fn intern_nongc_raw_ptr_follows_projector() {
        use crate::front::StructFieldRegistry;

        let owner = "host::FrameDebugData";
        let word = "host::RawWord";
        let (layouts, _ids) = crate::test_support::raw_layout_table_for(&[owner, word]);
        let mut fields = StructFieldRegistry::default();
        fields.fields.insert(
            owner.to_string(),
            vec![("flag".to_string(), "u8".to_string())],
        );
        fields.fields.insert(
            word.to_string(),
            vec![("save_point".to_string(), "usize".to_string())],
        );
        fields.raw_word_owners.insert(word.to_string());
        assert!(!intern_nongc_raw_ptr_result_is_int_bank(
            &fields,
            &layouts,
            &format!("*mut {owner}")
        ));
        assert!(intern_nongc_raw_ptr_result_is_int_bank(
            &fields,
            &layouts,
            &format!("*mut {word}")
        ));
        assert!(intern_nongc_raw_ptr_result_is_int_bank(
            &fields,
            &layouts,
            &format!("*const {word}")
        ));
    }

    #[test]
    fn intern_nongc_raw_ptr_gc_layout_is_not_int_bank() {
        use crate::front::StructFieldRegistry;

        let (layouts, _ids) = crate::test_support::gc_layout_table_for(&["pyobject::PyObject"]);
        let mut fields = StructFieldRegistry::default();
        fields.fields.insert(
            "pyobject::PyObject".to_string(),
            vec![("ob_type".to_string(), "PyObjectRef".to_string())],
        );
        assert!(!intern_nongc_raw_ptr_result_is_int_bank(
            &fields,
            &layouts,
            "*mut pyobject::PyObject"
        ));
        assert!(raw_ptr_declared_owner_pointee(&layouts, "*mut pyobject::PyObject").is_some());
    }

    #[test]
    #[ignore]
    fn real_llbc_pyframe_locals_array_projects_typed_instance_items() {
        use crate::annotator::model::SomeValue;

        let interpreter_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/pyre-interpreter.ullbc"
        );
        let object_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../target/llbc/pyre-object.ullbc"
        );
        let interpreter = crate::test_support::load_ullbc(interpreter_path);
        let object = crate::test_support::load_ullbc(object_path);
        let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
            &[object, interpreter],
            crate::HostStaticAddrs::default(),
            &["pyframe"],
            &["__metadata_only__"],
        )
        .expect("derive real interpreter metadata");
        let field_ty = program
            .struct_fields
            .field_type("PyFrame", "locals_cells_stack_w")
            .expect("PyFrame locals array field")
            .to_string();
        let fixed_array_rows: Vec<_> = program
            .struct_fields
            .fields
            .iter()
            .filter(|(key, _)| key.ends_with("FixedObjectArray"))
            .map(|(key, rows)| (key.clone(), rows.clone()))
            .collect();
        let _registry =
            crate::test_support::register_struct_origins_serialized(program.struct_origins);

        let bk = bk();
        bk.set_struct_fields(Rc::new(program.struct_fields));
        let pyframe = bk
            .getuniqueclassdef_for_struct_root("PyFrame")
            .expect("PyFrame classdef");
        let locals = pyframe
            .borrow()
            .attrs
            .get("locals_cells_stack_w")
            .expect("locals array attr")
            .s_value
            .clone();
        let SomeValue::List(array) = locals else {
            panic!(
                "{field_ty} must project to a list, got {locals:?}; registry rows: {fixed_array_rows:?}"
            )
        };
        let SomeValue::Instance(item) = array.listdef.s_value() else {
            panic!("{field_ty} item must be an instance")
        };
        assert!(
            item.classdef.is_some(),
            "{field_ty} item must retain the PyObject ClassDef"
        );
    }

    #[test]
    #[ignore]
    fn real_merged_llbc_memoryview_closure_tuple_projects_instance_item() {
        use crate::annotator::model::SomeValue;
        use crate::translator::rtyper::rmodel::Repr;

        let object = crate::test_support::load_ullbc(crate::runtime_names::artifacts::OBJECT_ULLBC);
        let interpreter =
            crate::test_support::load_ullbc(crate::runtime_names::artifacts::INTERPRETER_ULLBC);
        let jit = crate::test_support::load_ullbc(crate::runtime_names::artifacts::JIT_ULLBC);
        let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
            &[object, interpreter, jit],
            crate::HostStaticAddrs::default(),
            &["builtins"],
            &["memoryview_is_native_release_descr", "call_once"],
        )
        .expect("derive merged production metadata");
        let tuple = "Tuple<*mut PyObject>";
        let target = program
            .functions
            .iter()
            .find(|function| function.name == "memoryview_is_native_release_descr")
            .expect("memoryview caller graph");
        let written = target
            .graph()
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| match &op.kind {
                crate::model::OpKind::FieldWrite { field, value, .. }
                    if field.owner_root.as_deref() == Some(tuple) =>
                {
                    value.as_variable().cloned()
                }
                _ => None,
            })
            .expect("memoryview closure Args tuple payload write");
        assert!(
            target
                .graph()
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(|op| {
                    op.result.as_ref() == Some(&written)
                        && matches!(
                            &op.kind,
                            crate::model::OpKind::Call {
                                target: crate::model::CallTarget::FunctionPath { segments, .. },
                                ..
                            } if crate::model::cast_instance_root(&op.kind) == Some("PyObject")
                        )
                }),
            "the tuple writer must preserve the source PyObject class"
        );
        let rows = program.struct_fields.fields.get(tuple).unwrap_or_else(|| {
            panic!(
                "missing {tuple}; matching keys: {:?}",
                program
                    .struct_fields
                    .fields
                    .keys()
                    .filter(|key| key.contains("Tuple<*mut PyObject"))
                    .collect::<Vec<_>>()
            )
        });
        assert_eq!(
            rows,
            &vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "*mut PyObject"
            )]
        );
        let _registry =
            crate::test_support::register_struct_origins_serialized(program.struct_origins.clone());
        for (qualified, fields) in &program.struct_field_attrs {
            crate::annotator::classdesc::register_struct_fields(qualified, fields);
        }

        let bk = bk();
        bk.set_struct_fields(Rc::new(program.struct_fields));
        let tuple_cd = bk
            .getuniqueclassdef_for_struct_root(tuple)
            .expect("closure Args tuple classdef");
        let item = tuple_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("closure Args item attr")
            .s_value
            .clone();
        let SomeValue::Instance(item) = item else {
            panic!("closure Args item must be an instance, got {item:?}")
        };
        let item_cd = item
            .classdef
            .expect("closure Args item must retain the PyObject classdef");

        let registry = crate::translator::rtyper::call_registry::CallRegistry::new(bk.clone());
        let (_, rtyper) = registry
            .ensure_session()
            .expect("create shared rtyper session");
        let tuple_repr = crate::translator::rtyper::rclass::getinstancerepr(
            &rtyper,
            Some(&tuple_cd),
            crate::translator::rtyper::rclass::Flavor::Gc,
        )
        .expect("closure Args tuple repr");
        crate::translator::rtyper::rmodel::Repr::setup(tuple_repr.as_ref())
            .expect("set up closure Args tuple repr");
        let item_repr = tuple_repr
            .fields()
            .get("__pos_0")
            .expect("closure Args item repr")
            .1
            .clone();
        let expected_repr = crate::translator::rtyper::rclass::getinstancerepr(
            &rtyper,
            Some(&item_cd),
            crate::translator::rtyper::rclass::Flavor::Gc,
        )
        .expect("PyObject repr");
        crate::translator::rtyper::rmodel::Repr::setup(expected_repr.as_ref())
            .expect("set up PyObject repr");
        assert_eq!(
            item_repr.lowleveltype(),
            expected_repr.lowleveltype(),
            "closure Args tuple field repr must be the concrete PyObject repr"
        );
    }

    #[test]
    fn nonheader_dotted_constructor_reuses_crate_relative_struct_identity() {
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // `celldict::StrKey(pub *mut Utf8Str)` remains a by-value positional
        // leaf after `VersionTag` became a header-bearing `W_Root`.
        let rows = vec![("__pos_0".to_string(), "*mut Utf8Str".to_string())];
        reg.fields
            .insert("pyre_object::celldict::StrKey".to_string(), rows.clone());
        reg.fields.insert("StrKey".to_string(), rows);
        bk.set_struct_fields(Rc::new(reg));

        let from_field = bk.intern_class_by_qualname("celldict::StrKey");
        let from_ctor = bk.intern_class_by_qualname("pyre_object.celldict.StrKey");
        assert_eq!(from_field, from_ctor);
        let field_class = bk
            .getuniqueclassdef(&from_field)
            .expect("field-side StrKey classdef");
        let ctor_class = bk
            .getuniqueclassdef(&from_ctor)
            .expect("constructor-side StrKey classdef");
        assert!(Rc::ptr_eq(&field_class, &ctor_class));
    }

    fn harvest_class_identity(
        reg: &mut crate::front::StructFieldRegistry,
        identity: &str,
        aliases: &[&str],
        layout_kind: crate::front::semantic::LayoutKind,
    ) {
        let id = majit_ir::descr::StructId::from_canonical(identity);
        for alias in aliases {
            reg.class_identity.insert(
                (*alias).to_string(),
                Some(crate::front::semantic::ClassIdentity::new(
                    id,
                    identity,
                    layout_kind,
                )),
            );
        }
    }

    #[test]
    fn intern_before_registry_alias_keeps_the_published_host() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let first = bk.intern_class_by_qualname("T");
        let first_cd = bk.getuniqueclassdef(&first).expect("ClassDef of T");
        let mut reg = StructFieldRegistry::default();
        let rows = vec![("x".to_string(), "i64".to_string())];
        reg.fields.insert("T".to_string(), rows.clone());
        reg.fields.insert("m::T".to_string(), rows);
        harvest_class_identity(
            &mut reg,
            "m::T",
            &["T", "m::T"],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));
        let again = bk.intern_class_by_qualname("T");
        let qualified = bk.intern_class_by_qualname("m::T");
        assert_eq!(first, again, "second intern of T keeps the published host");
        assert_eq!(first, qualified, "m::T aliases onto that host");
        let again_cd = bk
            .getuniqueclassdef(&again)
            .expect("ClassDef after registry");
        assert!(
            Rc::ptr_eq(&first_cd, &again_cd),
            "ClassDef stays the one published before the registry"
        );
    }

    #[test]
    fn intern_before_registry_distinct_declaration_keeps_its_own_host() {
        use crate::front::StructFieldRegistry;

        let longer = "outer::m::T";
        let shorter = "m::T";
        let bk = bk();
        let first_longer = bk.intern_class_by_qualname(longer);
        let first_shorter = bk.intern_class_by_qualname(shorter);
        assert_ne!(
            first_longer, first_shorter,
            "pre-registry intern of distinct spellings is two hosts"
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            longer.to_string(),
            vec![("left".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            shorter.to_string(),
            vec![("right".to_string(), "u8".to_string())],
        );
        harvest_class_identity(
            &mut reg,
            longer,
            &[longer],
            crate::front::semantic::LayoutKind::Record,
        );
        harvest_class_identity(
            &mut reg,
            shorter,
            &[shorter],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));

        let again_longer = bk.intern_class_by_qualname(longer);
        let again_shorter = bk.intern_class_by_qualname(shorter);
        let leaf = bk.intern_class_by_qualname("T");
        assert_eq!(
            first_longer, again_longer,
            "outer::m::T keeps its pre-registry host"
        );
        assert_eq!(
            first_shorter, again_shorter,
            "m::T keeps its pre-registry host"
        );
        assert_ne!(
            leaf, first_longer,
            "ambiguous T is not merged onto outer::m::T"
        );
        assert_ne!(leaf, first_shorter, "ambiguous T is not merged onto m::T");
        let longer_cd = bk
            .getuniqueclassdef(&again_longer)
            .expect("outer::m::T classdef");
        let shorter_cd = bk.getuniqueclassdef(&again_shorter).expect("m::T classdef");
        let leaf_cd = bk.getuniqueclassdef(&leaf).expect("T classdef");
        assert!(
            !Rc::ptr_eq(&longer_cd, &shorter_cd),
            "distinct declarations keep distinct ClassDefs"
        );
        assert!(
            !Rc::ptr_eq(&leaf_cd, &longer_cd) && !Rc::ptr_eq(&leaf_cd, &shorter_cd),
            "ambiguous T is not merged onto either ClassDef"
        );
    }

    #[test]
    fn intern_dual_exact_spellings_of_one_declaration_share_one_host() {
        use crate::front::StructFieldRegistry;

        let short = "celldict::StrKey";
        let long = "pyre_object::celldict::StrKey";
        let rows = vec![("__pos_0".to_string(), "*mut Utf8Str".to_string())];
        for order in [[short, long], [long, short]] {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert(short.to_string(), rows.clone());
            reg.fields.insert(long.to_string(), rows.clone());
            harvest_class_identity(
                &mut reg,
                short,
                &[short, long],
                crate::front::semantic::LayoutKind::Record,
            );
            bk.set_struct_fields(Rc::new(reg));

            let first = bk.intern_class_by_qualname(order[0]);
            let second = bk.intern_class_by_qualname(order[1]);
            assert_eq!(
                first, second,
                "one HostObject for both exact spellings, order {:?}",
                order
            );
            let first_cd = bk.getuniqueclassdef(&first).expect("first StrKey classdef");
            let second_cd = bk
                .getuniqueclassdef(&second)
                .expect("second StrKey classdef");
            assert!(
                Rc::ptr_eq(&first_cd, &second_cd),
                "one ClassDef for both exact spellings, order {:?}",
                order
            );
        }
    }

    #[test]
    fn intern_exact_shorter_declaration_stays_distinct_from_already_interned_longer() {
        use crate::front::StructFieldRegistry;

        let longer = "outer::m::T";
        let shorter = "m::T";
        for order in [[longer, shorter], [shorter, longer]] {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert(
                longer.to_string(),
                vec![("left".to_string(), "i64".to_string())],
            );
            reg.fields.insert(
                shorter.to_string(),
                vec![("right".to_string(), "u8".to_string())],
            );
            harvest_class_identity(
                &mut reg,
                longer,
                &[longer],
                crate::front::semantic::LayoutKind::Record,
            );
            harvest_class_identity(
                &mut reg,
                shorter,
                &[shorter],
                crate::front::semantic::LayoutKind::Record,
            );
            bk.set_struct_fields(Rc::new(reg));

            let first = bk.intern_class_by_qualname(order[0]);
            let second = bk.intern_class_by_qualname(order[1]);
            assert_ne!(
                first, second,
                "distinct declarations keep distinct hosts, order {:?}",
                order
            );
            let first_cd = bk.getuniqueclassdef(&first).expect("first T classdef");
            let second_cd = bk.getuniqueclassdef(&second).expect("second T classdef");
            assert!(
                !Rc::ptr_eq(&first_cd, &second_cd),
                "distinct declarations keep distinct ClassDefs, order {:?}",
                order
            );
        }
    }

    #[test]
    fn union_crate_prefixed_and_crate_relative_spellings_of_one_id() {
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;

        let short = "celldict::StrKey";
        let long = "pyre_object::celldict::StrKey";
        let rows = vec![("__pos_0".to_string(), "*mut Utf8Str".to_string())];
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(short.to_string(), rows.clone());
        reg.fields.insert(long.to_string(), rows);
        harvest_class_identity(
            &mut reg,
            short,
            &[short, long],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));

        let short_host = bk.intern_class_by_qualname(short);
        let long_host = bk.intern_class_by_qualname(long);
        let short_cd = bk
            .getuniqueclassdef(&short_host)
            .expect("crate-relative StrKey classdef");
        let long_cd = bk
            .getuniqueclassdef(&long_host)
            .expect("crate-prefixed StrKey classdef");
        let s_short = SomeValue::Instance(SomeInstance::new(
            Some(short_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_long = SomeValue::Instance(SomeInstance::new(
            Some(long_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        match union(&s_short, &s_long) {
            Ok(SomeValue::Instance(si)) => {
                assert!(
                    si.classdef
                        .as_ref()
                        .is_some_and(|c| Rc::ptr_eq(c, &short_cd) || Rc::ptr_eq(c, &long_cd)),
                    "union of one declaration must keep that class, got {:?}",
                    si.classdef.as_ref().map(|c| c.borrow().name.clone())
                );
            }
            other => panic!(
                "union of crate-prefixed and crate-relative spellings of one id must be Ok, got {other:?}"
            ),
        }
    }

    #[test]
    fn intern_self_header_pointer_does_not_reenter_seen() {
        use crate::front::StructFieldRegistry;

        let rows = vec![("base".to_string(), "*mut T".to_string())];
        {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert("m::T".to_string(), rows.clone());
            harvest_class_identity(
                &mut reg,
                "m::T",
                &["m::T"],
                crate::front::semantic::LayoutKind::Record,
            );
            bk.set_struct_fields(Rc::new(reg));
            let host = bk.intern_class_by_qualname("m::T");
            assert_eq!(
                bk.struct_root_classes.borrow().len(),
                1,
                "self-header pointer intern's one host, got {:?}",
                bk.struct_root_classes
                    .borrow()
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
            );
            let again = bk.intern_class_by_qualname("m::T");
            assert_eq!(host, again);
        }
        {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert("m::T".to_string(), rows.clone());
            reg.fields.insert("T".to_string(), rows);
            harvest_class_identity(
                &mut reg,
                "m::T",
                &["m::T", "T"],
                crate::front::semantic::LayoutKind::Record,
            );
            bk.set_struct_fields(Rc::new(reg));
            let host = bk.intern_class_by_qualname("m::T");
            let leaf = bk.intern_class_by_qualname("T");
            assert_eq!(host, leaf, "dual-published leaf is the same declaration");
            assert_eq!(
                bk.struct_root_classes.borrow().len(),
                1,
                "dual-published self-header intern's one host, got {:?}",
                bk.struct_root_classes
                    .borrow()
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn intern_unregistered_crate_prefixed_trait_keeps_full_spelling() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        bk.set_struct_fields(Rc::new(StructFieldRegistry::default()));
        let spelling = "pyre_object::dictmultiobject::DictStrategy";
        assert_eq!(bk.intern_class_key(spelling), spelling);
    }

    #[test]
    fn intern_unregistered_crate_prefixed_trait_matches_family_base_key() {
        use crate::front::StructFieldRegistry;
        use indexmap::IndexMap;
        let bk = bk();
        bk.set_struct_fields(Rc::new(StructFieldRegistry::default()));
        let spelling = "pyre_object::dictmultiobject::DictStrategy";
        bk.register_trait_family(spelling, IndexMap::new(), vec![])
            .unwrap();
        let family = bk
            .trait_family_bases
            .borrow()
            .get(spelling)
            .cloned()
            .expect("family base");
        let interned = bk.intern_class_by_qualname(spelling);
        assert_eq!(
            interned,
            family,
            "CAST intern must hit the family host; intern_key={:?}",
            bk.intern_class_key(spelling)
        );
    }

    #[test]
    fn intern_class_key_joins_crate_prefixed_and_stripped_registry_keys() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let rows = vec![("id".to_string(), "i64".to_string())];
        reg.fields.insert("cr::m::Key".to_string(), rows.clone());
        reg.fields.insert("m::Key".to_string(), rows);
        harvest_class_identity(
            &mut reg,
            "m::Key",
            &["cr::m::Key", "m::Key"],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));
        let prefixed = bk.intern_class_key("cr::m::Key");
        let stripped = bk.intern_class_key("m::Key");
        assert_eq!(prefixed, stripped);
        assert_eq!(prefixed, "m::Key");
    }

    #[test]
    fn intern_keeps_local_struct_instantiation_spelling_distinct() {
        // Distinct spellings intern separately (`bookkeeper.py`
        // `getuniqueclassdef`). Harvest omits the default type-arg suffix
        // so a field row and the template still name one class.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "bytecode::CodeObject".to_string(),
            vec![("flags".to_string(), "i32".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let template = bk.intern_class_by_qualname("bytecode::CodeObject");
        let inst = bk.intern_class_by_qualname("bytecode::CodeObject<ConstantData>");
        assert_ne!(template, inst);
        let cd_t = bk
            .getuniqueclassdef(&template)
            .expect("template CodeObject classdef");
        let cd_i = bk
            .getuniqueclassdef(&inst)
            .expect("instantiation CodeObject classdef");
        assert!(
            !Rc::ptr_eq(&cd_t, &cd_i),
            "instantiation spelling interned separately from the template"
        );
    }

    #[test]
    fn intern_unsubstituted_typevar_suffix_shares_template_classdef() {
        // `??TypeVar#N` is a declaration parameter (`type_arg_is_concrete`),
        // not an instantiation. intern_class_key reattach of that suffix
        // minted a second ClassDef beside the constructor's bare name
        // (`bookkeeper.py` `getuniqueclassdef`).
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "fixture::Inner".to_string(),
            vec![(
                "entries".to_string(),
                "*mut rordereddict_entries::GcEntries<??TypeVar#0,??TypeVar#1>".to_string(),
            )],
        );
        bk.set_struct_fields(Rc::new(reg));
        let template = bk.intern_class_by_qualname("fixture::Inner");
        let open = bk.intern_class_by_qualname("fixture::Inner<??TypeVar#0,??TypeVar#1>");
        assert_eq!(template, open);
        let cd_t = bk
            .getuniqueclassdef(&template)
            .expect("template Inner classdef");
        let cd_open = bk
            .getuniqueclassdef(&open)
            .expect("TypeVar-suffixed Inner classdef");
        assert!(
            Rc::ptr_eq(&cd_t, &cd_open),
            "unsubstituted TypeVar suffix interned as the declaration"
        );
        let concrete = bk.intern_class_by_qualname("fixture::Inner<u64,i64>");
        assert_ne!(template, concrete);
    }

    #[test]
    fn reattach_instantiation_suffix_keeps_a_typevarpayload_argument() {
        // `bookkeeper.py` `Bookkeeper.getdesc` keys by the class object:
        // a concrete ADT named `TypeVarPayload` is not an unsubstituted
        // parameter, so the instantiation suffix stays.
        assert_eq!(
            super::reattach_instantiation_suffix("Holder", "Holder<TypeVarPayload>"),
            "Holder<TypeVarPayload>"
        );
        assert_eq!(
            super::reattach_instantiation_suffix("Holder", "Holder<??TypeVar#0>"),
            "Holder"
        );
        assert_eq!(
            super::reattach_instantiation_suffix("Holder", "Holder<TypeVar>"),
            "Holder"
        );
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Holder".to_string(),
            vec![("value".to_string(), "??TypeVar#0".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let template = bk.intern_class_by_qualname("Holder");
        let payload = bk.intern_class_by_qualname("Holder<TypeVarPayload>");
        assert_ne!(template, payload);
        assert_eq!(
            bk.intern_class_key("Holder<TypeVarPayload>"),
            "Holder<TypeVarPayload>"
        );
        assert_eq!(
            bk.intern_class_key("Holder<??TypeVar#0>"),
            bk.intern_class_key("Holder")
        );
        assert_eq!(
            bk.intern_class_key("Holder<TypeVar>"),
            bk.intern_class_key("Holder")
        );
    }

    #[test]
    fn specialized_outer_setattr_inner_unions_instantiated_inner() {
        // Generic `Outer<K, V> { inner: Inner<K, V> }` constructed inside
        // a specialized graph: instantiate of the unsuffixed Outer (local
        // generic, no intern suffix) then setattr of a constructor-minted
        // Inner. Inner holds the split entry family so the field row
        // keeps `<??TypeVar…>` the way a dict iterator does; storing the
        // instantiated Inner must not UnionError
        // (`bookkeeper.py` `getuniqueclassdef`).
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::SomeInstance;
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "fixture::Inner".to_string(),
            vec![(
                "entries".to_string(),
                "*mut rordereddict_entries::GcEntries<??TypeVar#0,??TypeVar#1>".to_string(),
            )],
        );
        reg.fields.insert(
            "fixture::Outer".to_string(),
            vec![(
                "inner".to_string(),
                "fixture::Inner<??TypeVar#0,??TypeVar#1>".to_string(),
            )],
        );
        bk.set_struct_fields(Rc::new(reg));
        let outer_cd = bk
            .getuniqueclassdef_for_struct_root("fixture::Outer")
            .expect("Outer classdef");
        let inner_host = bk.intern_class_by_qualname("fixture::Inner");
        let inner_cd = bk.getuniqueclassdef(&inner_host).expect("Inner classdef");
        let s_stored = SomeValue::Instance(SomeInstance::new(
            Some(inner_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        ClassDef::generalize_attr(&outer_cd, "inner", Some(s_stored))
            .expect("setattr(inner) of instantiated Inner must unify with the field classdef");
    }

    #[test]
    fn intern_keeps_generic_enum_instantiations_distinct() {
        // Collapsing `Option<i64>::Some` onto `Option::Some` unions
        // every payload on `__pos_0` (`UnionError: int ∪ tuple`).
        // `bookkeeper.py` `getuniqueclassdef` keeps generic enum
        // instantiations distinct.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "u8".to_string())],
        );
        reg.fields.insert(
            "option::Option<i64>::Some".to_string(),
            vec![("__pos_0".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option<bool>::Some".to_string(),
            vec![("__pos_0".to_string(), "bool".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let some_i64 = bk.intern_class_by_qualname("option::Option<i64>::Some");
        let some_bool = bk.intern_class_by_qualname("option::Option<bool>::Some");
        assert_ne!(
            some_i64, some_bool,
            "generic Option::Some instantiations must not share a ClassDef"
        );
        let base_i64 = bk.intern_class_by_qualname("option::Option<i64>");
        let base_bool = bk.intern_class_by_qualname("option::Option<bool>");
        assert_ne!(
            base_i64, base_bool,
            "generic Option bases must not share a ClassDef"
        );
        let template = bk.intern_class_by_qualname("option::Option");
        assert_ne!(base_i64, template);
    }

    #[test]
    fn enum_instantiation_does_not_parent_to_a_bare_leaf_template() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let inst = bk.intern_class_by_qualname("option::Option<i64>");
        let mut names = Vec::new();
        let mut cur = Some(inst);
        while let Some(host) = cur {
            names.push(host.qualname().to_string());
            cur = host.class_bases().and_then(|b| b.first()).cloned();
        }
        assert!(
            names.iter().any(|n| n == "option::Option"),
            "instantiation must parent to option::Option, got {names:?}"
        );
        assert!(
            names.iter().all(|n| n != "Option"),
            "must not mint a bare-leaf Option class, got {names:?}"
        );
    }

    #[test]
    fn intern_keeps_foreign_generic_struct_instantiations_distinct() {
        // Crate-stripped intern names (`ops::range::RangeInclusive<u8>`)
        // must not collapse onto the template: `bookkeeper.py`
        // `getuniqueclassdef` keeps each monomorph its own class.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.foreign_body_roots.push("core".to_string());
        let rows = vec![
            ("start".to_string(), "i64".to_string()),
            ("end".to_string(), "i64".to_string()),
        ];
        reg.fields
            .insert("core::ops::range::RangeInclusive".to_string(), rows.clone());
        reg.fields.insert(
            "ops::range::RangeInclusive<u8>".to_string(),
            vec![
                ("start".to_string(), "u8".to_string()),
                ("end".to_string(), "u8".to_string()),
            ],
        );
        reg.fields
            .insert("ops::range::RangeInclusive<i64>".to_string(), rows);
        bk.set_struct_fields(Rc::new(reg));
        let u8_host = bk.intern_class_by_qualname("ops::range::RangeInclusive<u8>");
        let i64_host = bk.intern_class_by_qualname("ops::range::RangeInclusive<i64>");
        let template = bk.intern_class_by_qualname("ops::range::RangeInclusive");
        assert_ne!(u8_host, i64_host);
        assert_ne!(u8_host, template);
        assert_ne!(i64_host, template);
    }

    #[test]
    fn intern_keeps_foreign_named_adt_instantiation_spelling_distinct() {
        // Distinct spellings intern separately (`bookkeeper.py`
        // `getuniqueclassdef`). Harvest omits the default type-arg suffix.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.foreign_body_roots
            .push("rustpython_compiler_core".to_string());
        reg.fields.insert(
            "rustpython_compiler_core::bytecode::CodeObject".to_string(),
            vec![("flags".to_string(), "i32".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let template = bk.intern_class_by_qualname("bytecode::CodeObject");
        let inst = bk.intern_class_by_qualname("bytecode::CodeObject<ConstantData>");
        assert_ne!(template, inst);
        let cd_t = bk
            .getuniqueclassdef(&template)
            .expect("template CodeObject classdef");
        let cd_i = bk
            .getuniqueclassdef(&inst)
            .expect("instantiation CodeObject classdef");
        assert!(
            !Rc::ptr_eq(&cd_t, &cd_i),
            "instantiation spelling interned separately from the template"
        );
    }

    #[test]
    fn intern_keeps_instantiation_spelling_when_only_instantiation_is_registered() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "bytecode::CodeObject<ConstantData>".to_string(),
            vec![("flags".to_string(), "i32".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let template = bk.intern_class_by_qualname("bytecode::CodeObject");
        let inst = bk.intern_class_by_qualname("bytecode::CodeObject<ConstantData>");
        assert_ne!(template, inst);
    }

    #[test]
    fn intern_keeps_local_generic_struct_instantiations_with_param_fields_distinct() {
        // `Slot<i64>` and `Slot<f64>` are different classes: the field
        // type mentions the type argument (`bookkeeper.py`
        // `getuniqueclassdef`).
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "cell::Slot<i64>".to_string(),
            vec![("value".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "cell::Slot<f64>".to_string(),
            vec![("value".to_string(), "f64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let i64_host = bk.intern_class_by_qualname("cell::Slot<i64>");
        let f64_host = bk.intern_class_by_qualname("cell::Slot<f64>");
        assert_ne!(
            i64_host, f64_host,
            "generic Slot instantiations must not share a ClassDef"
        );
        let template = bk.intern_class_by_qualname("cell::Slot");
        assert_ne!(i64_host, template);
        assert_ne!(f64_host, template);
    }

    #[test]
    fn intern_core_prefixed_and_crate_relative_rangeinclusive_instantiation_share_one_key() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.foreign_body_roots.push("core".to_string());
        let rows = vec![
            ("start".to_string(), "i64".to_string()),
            ("end".to_string(), "i64".to_string()),
        ];
        reg.fields
            .insert("core::ops::range::RangeInclusive".to_string(), rows.clone());
        reg.fields
            .insert("ops::range::RangeInclusive".to_string(), rows);
        harvest_class_identity(
            &mut reg,
            "ops::range::RangeInclusive",
            &[
                "core::ops::range::RangeInclusive",
                "ops::range::RangeInclusive",
                "RangeInclusive",
            ],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));
        let core = bk.intern_class_key("core::ops::range::RangeInclusive<i64>");
        let rel = bk.intern_class_key("ops::range::RangeInclusive<i64>");
        assert_eq!(core, rel);
        assert_eq!(core, "ops::range::RangeInclusive<i64>");
        assert_ne!(
            core,
            bk.intern_class_key("ops::range::RangeInclusive"),
            "instantiation must not collapse onto the template"
        );
        let core_host = bk.intern_class_by_qualname("core::ops::range::RangeInclusive<i64>");
        let rel_host = bk.intern_class_by_qualname("ops::range::RangeInclusive<i64>");
        assert_eq!(core_host, rel_host);
    }

    #[test]
    fn intern_result_ok_leaf_and_crate_relative_instantiation_share_one_key() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.foreign_body_roots.push("core".to_string());
        for key in [
            "core::result::Result",
            "result::Result",
            "Result",
            "core::result::Result::Ok",
            "result::Result::Ok",
            "Result::Ok",
        ] {
            reg.fields.insert(
                key.to_string(),
                vec![("__pos_0".to_string(), "??TypeVar".to_string())],
            );
        }
        harvest_class_identity(
            &mut reg,
            "result::Result",
            &["core::result::Result", "result::Result", "Result"],
            crate::front::semantic::LayoutKind::Record,
        );
        harvest_class_identity(
            &mut reg,
            "result::Result::Ok",
            &[
                "core::result::Result::Ok",
                "result::Result::Ok",
                "Result::Ok",
            ],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));
        let leaf = bk.intern_class_key("Result<Vec<u8>,MemoryError>::Ok");
        let rel = bk.intern_class_key("result::Result<Vec<u8>,MemoryError>::Ok");
        let core = bk.intern_class_key("core::result::Result<Vec<u8>,MemoryError>::Ok");
        assert_eq!(leaf, rel);
        assert_eq!(core, rel);
        assert_eq!(rel, "result::Result<Vec<u8>,MemoryError>::Ok");
    }

    #[test]
    fn intern_class_key_does_not_rewrite_list_container_to_harvest_class() {
        // harvest as intern_alloc_prefixed_and_crate_relative_vec_instantiation_share_one_key
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.foreign_body_roots.push("alloc".to_string());
        let rows = vec![
            ("buf".to_string(), "*mut u8".to_string()),
            ("len".to_string(), "usize".to_string()),
        ];
        reg.fields
            .insert("alloc::vec::Vec".to_string(), rows.clone());
        reg.fields.insert("vec::Vec".to_string(), rows);
        harvest_class_identity(
            &mut reg,
            "vec::Vec",
            &["alloc::vec::Vec", "vec::Vec", "Vec"],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));

        // rlist.py ListRepr / listdef.py ListDef: a Vec spelling is not a ClassDef.
        // intern_class_key must not consult class_identity of template Vec.
        assert_eq!(bk.intern_class_key("Vec<u8>"), "Vec<u8>");
        assert_eq!(
            bk.intern_class_key("alloc::vec::Vec<u8>"),
            "alloc::vec::Vec<u8>"
        );
        assert_eq!(bk.intern_class_key("vec::Vec<u8>"), "vec::Vec<u8>");
        assert!(majit_ir::descr::is_list_container_spelling("Vec<u8>"));
        assert!(
            !majit_ir::descr::is_list_container_spelling("vec::Vec<u8>"),
            "harvest class identity is not a list spelling"
        );
        assert!(crate::front::semantic::is_list_family_spelling("Vec<u8>"));
        assert!(crate::front::semantic::is_list_family_spelling(
            "vec::Vec<u8>"
        ));
        assert!(crate::front::semantic::is_list_family_spelling(
            "alloc::vec::Vec<u8>"
        ));
        assert!(!crate::front::semantic::is_list_family_spelling(
            "rlist::TypedItemsBlock"
        ));
        assert!(
            matches!(
                bk.project_struct_field_type("Vec<u8>"),
                crate::annotator::model::SomeValue::List(_)
            ),
            "uninterned Vec<u8> is SomeList (rlist ListDef)"
        );
        assert_vec_u8_spellings_share_somelist(&bk);
    }

    #[test]
    fn intern_alloc_prefixed_and_crate_relative_vec_instantiation_share_one_key() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.foreign_body_roots.push("alloc".to_string());
        let rows = vec![
            ("buf".to_string(), "*mut u8".to_string()),
            ("len".to_string(), "usize".to_string()),
        ];
        reg.fields
            .insert("alloc::vec::Vec".to_string(), rows.clone());
        reg.fields.insert("vec::Vec".to_string(), rows);
        harvest_class_identity(
            &mut reg,
            "vec::Vec",
            &["alloc::vec::Vec", "vec::Vec", "Vec"],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));
        // rlist.py ListRepr / listdef.py ListDef: list spellings are not
        // class intern keys (`Bookkeeper.getdesc` / `getuniqueclassdef`).
        assert_eq!(bk.intern_class_key("Vec<u8>"), "Vec<u8>");
        assert_eq!(
            bk.intern_class_key("alloc::vec::Vec<u8>"),
            "alloc::vec::Vec<u8>"
        );
        assert_eq!(bk.intern_class_key("vec::Vec<u8>"), "vec::Vec<u8>");
        assert_vec_u8_spellings_share_somelist(&bk);
    }

    #[test]
    fn intern_generic_enum_base_aliases_share_one_key_when_instantiation_fields_exist() {
        // Bookkeeper.getdesc keys on the class object. Instantiation
        // identity is the template plus its args; harvest writes
        // suffixed enum-base fields without class_identity.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.foreign_body_roots.push("core".to_string());
        let disc = vec![("__discriminant".to_string(), "i64".to_string())];
        for t in ["core::option::Option", "option::Option", "Option"] {
            reg.fields.insert(t.to_string(), disc.clone());
        }
        harvest_class_identity(
            &mut reg,
            "option::Option",
            &["core::option::Option", "option::Option", "Option"],
            crate::front::semantic::LayoutKind::Record,
        );
        for inst in [
            "core::option::Option<i64>",
            "option::Option<i64>",
            "Option<i64>",
        ] {
            reg.fields.insert(inst.to_string(), disc.clone());
        }
        bk.set_struct_fields(Rc::new(reg));
        let core = bk.intern_class_key("core::option::Option<i64>");
        let rel = bk.intern_class_key("option::Option<i64>");
        let leaf = bk.intern_class_key("Option<i64>");
        assert_eq!(core, rel);
        assert_eq!(leaf, rel);
        assert_eq!(core, "option::Option<i64>");
        let core_host = bk.intern_class_by_qualname("core::option::Option<i64>");
        let rel_host = bk.intern_class_by_qualname("option::Option<i64>");
        let leaf_host = bk.intern_class_by_qualname("Option<i64>");
        assert_eq!(core_host, rel_host);
        assert_eq!(leaf_host, rel_host);
        let core_cd = bk
            .getuniqueclassdef(&core_host)
            .expect("core Option<i64> classdef");
        let rel_cd = bk
            .getuniqueclassdef(&rel_host)
            .expect("rel Option<i64> classdef");
        let leaf_cd = bk
            .getuniqueclassdef(&leaf_host)
            .expect("leaf Option<i64> classdef");
        assert!(Rc::ptr_eq(&core_cd, &rel_cd));
        assert!(Rc::ptr_eq(&leaf_cd, &rel_cd));
    }

    #[test]
    fn intern_cross_crate_generic_variants_stay_distinct() {
        // Two TypeDecls. Bookkeeper.getdesc keys on the class object;
        // instantiation identity is the template plus its args. Harvest
        // after the fix keeps instantiation fields and omits
        // class_identity derived from strip_crate_prefix.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let rows = vec![("__pos_0".to_string(), "i64".to_string())];
        for t in ["a::m::E::V", "b::m::E::V"] {
            reg.fields.insert(t.to_string(), rows.clone());
            harvest_class_identity(
                &mut reg,
                t,
                &[t],
                crate::front::semantic::LayoutKind::Record,
            );
        }
        for key in ["a::m::E<i64>::V", "b::m::E<i64>::V", "m::E<i64>::V"] {
            reg.fields.insert(key.to_string(), rows.clone());
        }
        bk.set_struct_fields(Rc::new(reg));
        let a_key = bk.intern_class_key("a::m::E<i64>::V");
        let b_key = bk.intern_class_key("b::m::E<i64>::V");
        assert_ne!(
            a_key, b_key,
            "distinct declarations must keep distinct intern keys"
        );
        let a = bk.intern_class_by_qualname("a::m::E<i64>::V");
        let b = bk.intern_class_by_qualname("b::m::E<i64>::V");
        assert_ne!(a, b, "distinct declarations must keep distinct hosts");
        let a_cd = bk.getuniqueclassdef(&a).expect("a::m::E<i64>::V classdef");
        let b_cd = bk.getuniqueclassdef(&b).expect("b::m::E<i64>::V classdef");
        assert!(
            !Rc::ptr_eq(&a_cd, &b_cd),
            "distinct declarations must keep distinct ClassDefs"
        );
    }

    #[test]
    fn intern_class_host_name_is_the_intern_key_not_the_requested_alias() {
        // ClassDesc.__init__ names the class from the defining class
        // object. The intern key is that object; a caller alias is not.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "m::T".to_string(),
            vec![("x".to_string(), "i64".to_string())],
        );
        harvest_class_identity(
            &mut reg,
            "m::T",
            &["m::T"],
            crate::front::semantic::LayoutKind::Record,
        );
        bk.set_struct_fields(Rc::new(reg));
        assert_eq!(bk.intern_class_key("T"), "m::T");
        let host = bk.intern_class_by_qualname("T");
        assert_eq!(host.qualname(), "m::T");
        let cd = bk.getuniqueclassdef(&host).expect("classdef");
        assert_eq!(cd.borrow().name, "m::T");
        let again = bk.intern_class_by_qualname("m::T");
        assert_eq!(host, again);
    }

    #[test]
    fn intern_bare_leaf_without_alias_record_stays_its_own_key() {
        // `Bookkeeper.getdesc` keys on the class object. A dual-publish
        // leaf without `class_identity` is not harvest's alias of the
        // qualified key; uniqueness of a path suffix is not proof.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "a::Dup".to_string(),
            vec![("left".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "Dup".to_string(),
            vec![("left".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        assert_eq!(bk.intern_class_key("Dup"), "Dup");
        let leaf = bk.intern_class_by_qualname("Dup");
        let qualified = bk.intern_class_by_qualname("a::Dup");
        assert_ne!(leaf, qualified);
        let leaf_cd = bk.getuniqueclassdef(&leaf).expect("Dup classdef");
        let qualified_cd = bk.getuniqueclassdef(&qualified).expect("a::Dup classdef");
        assert!(!Rc::ptr_eq(&leaf_cd, &qualified_cd));
    }

    #[test]
    fn header_struct_spellings_reuse_one_class_identity_and_base() {
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        let rows = vec![
            ("ob_header".to_string(), "PyObject".to_string()),
            ("value".to_string(), "*mut Wtf8Buf".to_string()),
        ];
        reg.fields.insert(
            "fixture_crate::unicodeobject::W_UnicodeObject".to_string(),
            rows.clone(),
        );
        reg.fields.insert("W_UnicodeObject".to_string(), rows);
        reg.fields.insert(
            "PyObject".to_string(),
            vec![("ob_type".to_string(), "*const PyType".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let from_field = bk.intern_class_by_qualname("unicodeobject::W_UnicodeObject");
        let from_ctor = bk.intern_class_by_qualname("fixture_crate.unicodeobject.W_UnicodeObject");
        assert_eq!(from_field, from_ctor);

        let classdef = bk.getuniqueclassdef(&from_field).expect("header classdef");
        assert!(
            classdef.borrow().basedef.is_some(),
            "normalizing the class identity must retain its embedded-header base"
        );
    }

    #[test]
    fn getuniqueclassdef_for_enum_variant_subclasses_the_base() {
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // Discriminant-only base; the variant carries its own payload.
        reg.fields.insert(
            "Color".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "Color::Rgb".to_string(),
            vec![("rgb".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let base = bk
            .getuniqueclassdef_for_struct_root("Color")
            .expect("base registers");
        let variant = bk
            .getuniqueclassdef_for_enum_variant("Color", "Rgb")
            .expect("variant registers");

        // The variant is a subclass of the base — its basedef chain
        // reaches the base, so commonbase(base, variant) == base.
        assert!(
            variant.borrow().issubclass(&base),
            "variant ClassDef must be a subclass of the base"
        );
        let common = crate::annotator::classdesc::ClassDef::commonbase(&base, &variant)
            .expect("commonbase exists");
        assert!(
            Rc::ptr_eq(&common, &base),
            "commonbase(base, variant) must be the base"
        );

        // Identity: a second call returns the same Rc (canonical cache).
        let variant2 = bk
            .getuniqueclassdef_for_enum_variant("Color", "Rgb")
            .expect("variant re-lookup");
        assert!(Rc::ptr_eq(&variant, &variant2), "variant identity stable");

        // The narrowing resolver, the prologue pre-mint, and the ctor arm
        // must all intern ONE variant classdef.  A `.`-vs-`::` split would
        // mint a second, distinct classdef that the single
        // `assign_inheritance_ids` pass never reaches; assert the resolver
        // returns the classdef the pre-mint / ctor obtain through the
        // shared `intern_enum_variant_host` primitive (the `::`-qualified
        // key).
        let premint_host = bk.intern_enum_variant_host("Color", "Rgb");
        let premint = bk
            .getuniqueclassdef(&premint_host)
            .expect("pre-mint variant classdef");
        assert!(
            Rc::ptr_eq(&variant, &premint),
            "narrowing variant must be the pre-mint/ctor classdef from intern_enum_variant_host"
        );

        // The payoff: improve() narrows SomeInstance(base) to
        // SomeInstance(variant) given the variant as the refinement —
        // exactly what the discriminant-keyed knowntypedata will feed it.
        let s_base = SomeValue::Instance(SomeInstance::new(
            Some(base.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_variant = SomeValue::Instance(SomeInstance::new(
            Some(variant.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let narrowed = crate::annotator::binaryop::improve(&s_base, &s_variant);
        match narrowed {
            SomeValue::Instance(si) => assert!(
                si.classdef
                    .as_ref()
                    .is_some_and(|c| Rc::ptr_eq(c, &variant)),
                "improve(base, variant) narrows to the variant classdef"
            ),
            other => panic!("expected SomeInstance(variant), got {other:?}"),
        }
    }

    #[test]
    fn enum_base_discriminant_is_an_instance_attribute_at_mint() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option<f64>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let classdef = bk
            .getuniqueclassdef_for_struct_root("option::Option<f64>")
            .expect("Option<f64> enum base classdef");
        let disc = classdef.borrow();
        let attr = disc
            .attrs
            .get("__discriminant")
            .expect("__discriminant projected at mint");
        assert!(
            !attr.readonly,
            "enum base __discriminant is an instance attribute at mint, before any setattr"
        );
    }

    #[test]
    fn generic_enum_variant_shares_a_base_with_the_unsuffixed_enum() {
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;
        let step = majit_ir::descr::StructId::from_canonical("pyopcode::StepResult");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                ("pyopcode::StepResult".to_string(), Some(step)),
                (
                    "pyre_interpreter::pyopcode::StepResult".to_string(),
                    Some(step),
                ),
            ]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // Only the crate-relative key is registered.  A bare `StepResult`
        // beside it would make the suffix match ambiguous.
        for base in ["pyopcode::StepResult"] {
            reg.fields.insert(
                base.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
        }
        reg.fields.insert(
            "pyre_interpreter::pyopcode::StepResult::Continue".to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }
        let variant_host = bk.intern_enum_variant_host(
            "pyre_interpreter::pyopcode::StepResult<*mut PyObject>",
            "Continue",
        );
        let variant = bk
            .getuniqueclassdef(&variant_host)
            .expect("generic Continue registers");
        let short = bk
            .getuniqueclassdef_for_struct_root("pyopcode::StepResult")
            .expect("unsuffixed StepResult registers");
        assert!(
            variant.borrow().issubclass(&short),
            "generic Continue must subclass the registered pyopcode::StepResult"
        );
        let dotted = bk.intern_class_by_qualname(
            "pyre_interpreter.pyopcode.StepResult<*mut PyObject>.Continue",
        );
        let dotted_cd = bk
            .getuniqueclassdef(&dotted)
            .expect("dotted Continue registers");
        assert!(
            dotted_cd.borrow().issubclass(&short),
            "dotted ctor spelling must subclass pyopcode::StepResult"
        );
        let common = crate::annotator::classdesc::ClassDef::commonbase(&variant, &short)
            .expect("Continue and pyopcode::StepResult share a base");
        assert!(
            Rc::ptr_eq(&common, &short),
            "common base must be the registered enum class"
        );
        let s_variant = SomeValue::Instance(SomeInstance::new(
            Some(variant),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_short = SomeValue::Instance(SomeInstance::new(
            Some(short),
            false,
            std::collections::BTreeMap::new(),
        ));
        assert!(
            crate::annotator::model::union(&s_variant, &s_short).is_ok(),
            "setattr of Continue onto the unsuffixed enum must union"
        );
    }

    #[test]
    fn generic_enum_instantiations_keep_distinct_payload_classdefs() {
        // Two Rust instantiations of one generic enum are two classes
        // (`bookkeeper.py` `getuniqueclassdef(cls)`). Their `Some.__pos_0`
        // attrs must not share one Attribute: a shared ClassDef unions
        // `r_uint` with `int`.
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        for (root, payload) in [
            ("option::Option<usize>", "usize"),
            ("option::Option<i64>", "i64"),
        ] {
            reg.fields.insert(
                root.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
            reg.fields.insert(
                format!("{root}::Some"),
                vec![("__pos_0".to_string(), payload.to_string())],
            );
        }
        bk.set_struct_fields(Rc::new(reg));

        let some_usize = bk
            .getuniqueclassdef_for_enum_variant("option::Option<usize>", "Some")
            .expect("Option<usize>::Some");
        let some_i64 = bk
            .getuniqueclassdef_for_enum_variant("option::Option<i64>", "Some")
            .expect("Option<i64>::Some");
        assert!(
            !Rc::ptr_eq(&some_usize, &some_i64),
            "Option<usize>::Some and Option<i64>::Some must be distinct ClassDefs, got {}",
            some_usize.borrow().name
        );
        assert_ne!(some_usize.borrow().name, some_i64.borrow().name);
        assert!(
            some_usize.borrow().name.contains("<usize>"),
            "usize instantiation must keep its suffix, got {}",
            some_usize.borrow().name
        );
        assert!(
            some_i64.borrow().name.contains("<i64>"),
            "i64 instantiation must keep its suffix, got {}",
            some_i64.borrow().name
        );

        let unsigned = SomeValue::Integer(SomeInteger::new(true, true));
        let signed = SomeValue::Integer(SomeInteger::new(true, false));
        ClassDef::generalize_attr(&some_usize, "__pos_0", Some(unsigned.clone()))
            .expect("usize Some payload");
        ClassDef::generalize_attr(&some_i64, "__pos_0", Some(signed.clone()))
            .expect("i64 Some payload");
        match &some_usize.borrow().attrs["__pos_0"].s_value {
            SomeValue::Integer(si) => assert!(si.unsigned, "usize payload must stay r_uint"),
            other => panic!("expected unsigned Integer, got {other:?}"),
        }
        match &some_i64.borrow().attrs["__pos_0"].s_value {
            SomeValue::Integer(si) => assert!(!si.unsigned, "i64 payload must stay signed"),
            other => panic!("expected signed Integer, got {other:?}"),
        }
    }

    #[test]
    fn intern_enum_variant_host_keeps_suffix_after_template_some() {
        // A template `Option::Some` interned first must not steal the
        // `Option<usize>::Some` key (`bookkeeper.py` `getuniqueclassdef(cls)`).
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option::Some".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        reg.fields.insert(
            "option::Option<usize>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option<usize>::Some".to_string(),
            vec![("__pos_0".to_string(), "usize".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let template = bk.intern_enum_variant_host("Option", "Some");
        let suffixed = bk.intern_enum_variant_host("core::option::Option<usize>", "Some");
        assert_ne!(
            template,
            suffixed,
            "template Some must not be the usize instantiation, template={} suffixed={}",
            template.qualname(),
            suffixed.qualname()
        );
        assert!(
            suffixed.qualname().contains("<usize>"),
            "ctor intern of Option<usize>::Some must keep the suffix, got {}",
            suffixed.qualname()
        );
        let cd = bk
            .getuniqueclassdef_for_enum_variant("core::option::Option<usize>", "Some")
            .expect("Option<usize>::Some classdef");
        assert!(
            cd.borrow().name.contains("<usize>"),
            "ClassDef name must keep the suffix, got {}",
            cd.borrow().name
        );
    }

    #[test]
    fn enum_variant_host_carries_its_discriminant_in_the_class_dict() {
        use crate::annotator::classdesc::ClassDictEntry;
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        for base in [
            "Option",
            "option::Option",
            "Option<i64>",
            "option::Option<i64>",
        ] {
            reg.fields.insert(
                base.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
        }
        for some in [
            "Option::Some",
            "option::Option::Some",
            "Option<i64>::Some",
            "option::Option<i64>::Some",
        ] {
            reg.fields.insert(
                some.to_string(),
                vec![("__pos_0".to_string(), "i64".to_string())],
            );
        }
        for none in [
            "Option::None",
            "option::Option::None",
            "Option<i64>::None",
            "option::Option<i64>::None",
        ] {
            reg.fields
                .insert(none.to_string(), Vec::<(String, String)>::new());
        }
        bk.set_struct_fields(Rc::new(reg));

        let mut by_discr: HashMap<i64, String> = HashMap::new();
        by_discr.insert(0, "None".to_string());
        by_discr.insert(1, "Some".to_string());
        let mut map: HashMap<String, HashMap<i64, String>> = HashMap::new();
        map.insert("Option".to_string(), by_discr.clone());
        map.insert("option::Option".to_string(), by_discr.clone());
        bk.set_enum_variant_by_discriminant(Rc::new(map));

        let tag_of = |variant: &str| -> i64 {
            by_discr
                .iter()
                .find_map(|(tag, name)| (name.as_str() == variant).then_some(*tag))
                .expect("registered table carries the variant")
        };
        let disc_of = |enum_root: &str, variant: &str| -> i64 {
            let host = bk.intern_enum_variant_host(enum_root, variant);
            let classdef = bk.getuniqueclassdef(&host).expect("variant ClassDef");
            let classdesc = classdef.borrow().classdesc.clone();
            match ClassDesc::read_attribute(&classdesc, "__discriminant") {
                Some(ClassDictEntry::Constant(c)) => match c.value {
                    ConstValue::Int(tag) => tag,
                    other => panic!("__discriminant is not Int: {other:?}"),
                },
                other => panic!("read_attribute(__discriminant) is {other:?}"),
            }
        };

        assert_eq!(
            disc_of("Option<i64>", "Some"),
            tag_of("Some"),
            "Option<i64>::Some class dict tag matches the registered table"
        );
        assert_eq!(
            disc_of("Option<i64>", "None"),
            tag_of("None"),
            "Option<i64>::None class dict tag matches the registered table"
        );
    }

    #[test]
    fn intern_enum_variant_host_bare_result_err_unions_with_instantiation_field() {
        // Dual-publish like `front/mir.rs` TypeDeclKind::Enum: the ctor
        // owner tail is the bare leaf (`Result`), the field spelling is
        // the crate-stripped instantiation. intern_class_key must rewrite
        // the leaf through the origin table before the convenience alias
        // freezes a sibling ClassDef (`bookkeeper.py` `getuniqueclassdef`).
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;
        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::from([(
            "Result".to_string(),
            "result".to_string(),
        )]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        for base in ["Result", "result::Result", "core::result::Result"] {
            reg.fields.insert(
                base.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
        }
        for variant in [
            "Result::Err",
            "result::Result::Err",
            "core::result::Result::Err",
        ] {
            reg.fields.insert(
                variant.to_string(),
                vec![("__pos_0".to_string(), "PyError".to_string())],
            );
        }
        let inst = "result::Result<Never,PyError>";
        reg.fields.insert(
            inst.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Err"),
            vec![("__pos_0".to_string(), "PyError".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }

        assert_eq!(bk.intern_class_key("Result"), "result::Result");
        assert_eq!(bk.intern_class_key("Result::Err"), "result::Result::Err");

        let err_host = bk.intern_enum_variant_host("Result", "Err");
        assert_eq!(err_host.qualname(), "result::Result::Err");
        let err_cd = bk
            .getuniqueclassdef(&err_host)
            .expect("Result::Err classdef");
        let inst_cd = bk
            .getuniqueclassdef_for_struct_root(inst)
            .expect("instantiation registers");
        assert!(
            err_cd.borrow().issubclass(&inst_cd)
                || inst_cd.borrow().issubclass(&err_cd)
                || crate::annotator::classdesc::ClassDef::commonbase(&err_cd, &inst_cd).is_some(),
            "Result::Err and {inst} must share a ClassDef/base, err={} inst={}",
            err_cd.borrow().name,
            inst_cd.borrow().name
        );
        let s_err = SomeValue::Instance(SomeInstance::new(
            Some(err_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_inst = SomeValue::Instance(SomeInstance::new(
            Some(inst_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        crate::annotator::model::union(&s_err, &s_inst).unwrap_or_else(|err| {
            panic!("setattr of Result::Err onto {inst} must union, got {err}")
        });
    }

    #[test]
    fn intern_carrier_result_err_unions_with_exception() {
        // `Try::branch` Break of `Result<Never, PyError>` stores
        // `Result::Err`. The field intern stays the Result ADT so that
        // setattr of `instantiate(Result::Err)` unions.
        // `Result<Never, E>::Err` still interned as the carrier. A
        // `Result<(), PyError>` match keeps the ADT
        // (`bookkeeper.py` `getuniqueclassdef(cls)`).
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;
        let _origins = crate::test_support::register_struct_origins_serialized(HashMap::from([(
            "Result".to_string(),
            "result".to_string(),
        )]));
        let bk = bk();
        bk.set_exception_carrier("error::PyErrorObject");
        bk.alias_exception_carrier_handle("error::PyError");
        let mut reg = StructFieldRegistry::default();
        for base in [
            "Result",
            "result::Result",
            "core::result::Result",
            "result::Result<(),PyError>",
            "result::Result<Never,PyError>",
        ] {
            reg.fields.insert(
                base.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
        }
        for variant in [
            "Result::Err",
            "result::Result::Err",
            "core::result::Result::Err",
        ] {
            reg.fields.insert(
                variant.to_string(),
                vec![("__pos_0".to_string(), "PyError".to_string())],
            );
        }
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }
        let carrier = bk.exception_carrier_class().expect("carrier");
        let bare_err = bk.intern_enum_variant_host("Result", "Err");
        assert_ne!(
            bare_err.qualname(),
            carrier.qualname(),
            "bare Result::Err stays the ADT variant"
        );
        assert_ne!(
            bk.intern_class_key("result::Result<Never,PyError>"),
            bk.intern_class_key("error::PyError"),
            "Result<Never,PyError> intern stays the Result ADT (Break payload)"
        );
        assert_ne!(
            bk.intern_class_key("result::Result<??scalar,PyError>"),
            bk.intern_class_key("error::PyError"),
            "Result<??scalar,PyError> intern stays the Result ADT (Break payload)"
        );
        let inst_err = bk.intern_enum_variant_host("result::Result<Never,PyError>", "Err");
        assert_eq!(inst_err.qualname(), carrier.qualname());
        let residual_err = bk.intern_enum_variant_host("result::Result<??scalar,PyError>", "Err");
        assert_eq!(residual_err.qualname(), carrier.qualname());
        let err_cd = bk.getuniqueclassdef(&inst_err).expect("Err classdef");
        let exception = bk
            .getuniqueclassdef(
                &crate::flowspace::model::HOST_ENV
                    .lookup_exception_class("Exception")
                    .unwrap(),
            )
            .expect("Exception");
        assert!(err_cd.borrow().issubclass(&exception));
        let s_err = SomeValue::Instance(SomeInstance::new(
            Some(err_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_exc = SomeValue::Instance(SomeInstance::new(
            Some(exception),
            false,
            std::collections::BTreeMap::new(),
        ));
        crate::annotator::model::union(&s_err, &s_exc)
            .unwrap_or_else(|err| panic!("carrier Result::Err ∪ Exception must union, got {err}"));
        // Break.__pos_0 is the Result ADT (`Try::branch` stores
        // `instantiate(Result::Err)`). Peeling the field to E unions
        // `result::Result::Err ∪ error::PyError` at setattr.
        let s_never = bk.project_struct_field_type("result::Result<Never,PyError>");
        let s_bare_err = SomeValue::Instance(SomeInstance::new(
            Some(
                bk.getuniqueclassdef(&bare_err)
                    .expect("bare Result::Err classdef"),
            ),
            false,
            std::collections::BTreeMap::new(),
        ));
        crate::annotator::model::union(&s_never, &s_bare_err).unwrap_or_else(|err| {
            panic!("Break payload Result ADT ∪ instantiate(Result::Err) must union, got {err}")
        });
        let ok_host = bk.intern_enum_variant_host("result::Result<(),PyError>", "Ok");
        let err_host = bk.intern_enum_variant_host("result::Result<(),PyError>", "Err");
        let ok_cd = bk.getuniqueclassdef(&ok_host).expect("Ok classdef");
        let inhabited_err_cd = bk.getuniqueclassdef(&err_host).expect("inhabited Err");
        let s_ok = SomeValue::Instance(SomeInstance::new(
            Some(ok_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_inhabited_err = SomeValue::Instance(SomeInstance::new(
            Some(inhabited_err_cd),
            false,
            std::collections::BTreeMap::new(),
        ));
        crate::annotator::model::union(&s_ok, &s_inhabited_err).unwrap_or_else(|err| {
            panic!("Result<(),PyError>::Ok ∪ Err must union as the ADT, got {err}")
        });
    }

    #[test]
    fn unit_variant_prebuilt_continue_unions_with_stepresult_field() {
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::flowspace::model::ConstValue;
        use crate::front::StructFieldRegistry;
        let step = majit_ir::descr::StructId::from_canonical("pyopcode::StepResult");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                ("pyopcode::StepResult".to_string(), Some(step)),
                (
                    "pyre_interpreter::pyopcode::StepResult".to_string(),
                    Some(step),
                ),
            ]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pyopcode::StepResult".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "pyopcode::StepResult<*mut PyObject>::Continue".to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }
        let instance = bk
            .intern_unit_variant_prebuilt_instance(
                "pyre_interpreter.pyopcode.StepResult<*mut PyObject>.Continue",
                Some(0),
            )
            .expect("prebuilt Continue");
        let s = bk
            .immutablevalue(&ConstValue::HostObject(instance))
            .expect("prebuilt Continue annotates");
        let short = bk
            .getuniqueclassdef_for_struct_root("pyopcode::StepResult")
            .expect("field class");
        let SomeValue::Instance(si) = s else {
            panic!("expected SomeInstance, got {s:?}");
        };
        let variant = si.classdef.expect("classdef");
        assert!(
            variant.borrow().issubclass(&short),
            "folded Continue must subclass pyopcode::StepResult"
        );
        let s_variant = SomeValue::Instance(SomeInstance::new(
            Some(variant),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_short = SomeValue::Instance(SomeInstance::new(
            Some(short),
            false,
            std::collections::BTreeMap::new(),
        ));
        assert!(
            crate::annotator::model::union(&s_variant, &s_short).is_ok(),
            "setattr of folded Continue onto the enum field must union"
        );
    }

    #[test]
    fn enum_variant_subclasses_base_even_when_struct_root_preregistered_first() {
        // The session prologue (`CallRegistry::ensure_session`) pre-mints
        // EVERY `struct_fields` key through `getuniqueclassdef_for_struct_root`
        // — including the variant keys — BEFORE any narrowing's
        // `getuniqueclassdef_for_enum_variant` runs.  Since
        // `intern_class_by_qualname` is first-mint-wins, the variant must
        // acquire its enum base on that first mint, not lose it.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Color".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "Color::Rgb".to_string(),
            vec![("rgb".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        // Prologue order: pre-register every struct root, variant keys first.
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }
        let base = bk
            .getuniqueclassdef_for_struct_root("Color")
            .expect("base registers");
        let variant = bk
            .getuniqueclassdef_for_enum_variant("Color", "Rgb")
            .expect("variant registers");
        assert!(
            variant.borrow().issubclass(&base),
            "variant must subclass the base even when pre-registered as a struct root first"
        );
    }

    #[test]
    fn prologue_minted_generic_result_ok_improves_from_instantiation() {
        // The session prologue (`CallRegistry::ensure_session`) pre-mints
        // every `struct_fields` key through `intern_class_by_qualname`
        // before `intern_enum_variant_host` runs.  A monomorphized
        // `Result<i32,E>::Ok` must parent to the instantiation
        // `Result<i32,E>` (then the template), matching
        // `intern_enum_variant_host`.  Parenting Ok to the template
        // makes `improve(Instance(Result<i32,E>), Instance(Ok))` return
        // `s_ImpossibleValue` (`ClassDef::commonbase` is the template,
        // neither ca nor cb — `binaryop.py` `improve`), so
        // `annrpython.py` `follow_link` ignores the Ok success successor.
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        let inst = "result::Result<i32,TryFromIntError>";
        reg.fields.insert(
            inst.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Ok"),
            vec![("__pos_0".to_string(), "i32".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Err"),
            vec![("__pos_0".to_string(), "TryFromIntError".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }

        let inst_cd = bk
            .getuniqueclassdef_for_struct_root(inst)
            .expect("instantiation registers");
        let ok_cd = bk
            .getuniqueclassdef_for_enum_variant(inst, "Ok")
            .expect("Ok registers");
        assert!(
            ok_cd.borrow().issubclass(&inst_cd),
            "prologue-minted Result<i32,E>::Ok must subclass the instantiation, Ok basedef={:?}",
            ok_cd
                .borrow()
                .basedef
                .as_ref()
                .map(|c| c.borrow().name.clone())
        );

        let s_inst = SomeValue::Instance(SomeInstance::new(
            Some(inst_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_ok = SomeValue::Instance(SomeInstance::new(
            Some(ok_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let narrowed = crate::annotator::binaryop::improve(&s_inst, &s_ok);
        match narrowed {
            SomeValue::Instance(si) => assert!(
                si.classdef.as_ref().is_some_and(|c| Rc::ptr_eq(c, &ok_cd)),
                "improve(Result<i32,E>, Ok) must narrow to Ok, got {:?}",
                si.classdef.as_ref().map(|c| c.borrow().name.clone())
            ),
            other => panic!("expected SomeInstance(Ok), got {other:?}"),
        }
    }

    #[test]
    fn prologue_minted_generic_result_ok_subclasses_instantiation_under_dual_publish_struct_ids() {
        // Dual-publish `Result::Ok` ≡ `result::Result::Ok` in
        // `STRUCT_ID_BY_NAME` with no `Result` origin. Class intern keys
        // come from this bookkeeper's registry (`Bookkeeper.getdesc`
        // keys `descs` on `Constant(pyobj)`), so Ok still subclasses the
        // instantiation when the layout-name table would have stripped
        // the intern parent to the bare leaf.
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;
        let ok_id = majit_ir::descr::StructId::from_canonical("result::Result::Ok");
        let enum_id = majit_ir::descr::StructId::from_canonical("result::Result");
        let _registry =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                ("result::Result".to_string(), Some(enum_id)),
                ("Result".to_string(), Some(enum_id)),
                ("result::Result::Ok".to_string(), Some(ok_id)),
                ("Result::Ok".to_string(), Some(ok_id)),
            ]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "result::Result".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        let inst = "result::Result<i32,TryFromIntError>";
        reg.fields.insert(
            inst.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Ok"),
            vec![("__pos_0".to_string(), "i32".to_string())],
        );
        reg.fields.insert(
            format!("{inst}::Err"),
            vec![("__pos_0".to_string(), "TryFromIntError".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }

        let inst_cd = bk
            .getuniqueclassdef_for_struct_root(inst)
            .expect("instantiation registers");
        let ok_cd = bk
            .getuniqueclassdef_for_enum_variant(inst, "Ok")
            .expect("Ok registers");
        assert!(
            ok_cd.borrow().issubclass(&inst_cd),
            "prologue-minted Result<i32,E>::Ok must subclass the instantiation under dual-publish StructId, Ok basedef={:?}",
            ok_cd
                .borrow()
                .basedef
                .as_ref()
                .map(|c| c.borrow().name.clone())
        );

        let s_inst = SomeValue::Instance(SomeInstance::new(
            Some(inst_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_ok = SomeValue::Instance(SomeInstance::new(
            Some(ok_cd.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let narrowed = crate::annotator::binaryop::improve(&s_inst, &s_ok);
        match narrowed {
            SomeValue::Instance(si) => assert!(
                si.classdef.as_ref().is_some_and(|c| Rc::ptr_eq(c, &ok_cd)),
                "improve(Result<i32,E>, Ok) must narrow to Ok, got {:?}",
                si.classdef.as_ref().map(|c| c.borrow().name.clone())
            ),
            other => panic!("expected SomeInstance(Ok), got {other:?}"),
        }
    }

    /// `Code` in `lookup_fmt` is a mixed enum: ten fieldless variants plus
    /// one payload variant (`Int { signed }`).  `front/mir.rs` dual-publishes
    /// the discriminant-only base and registers a payload-less variant with
    /// empty rows (a lone `__discriminant` row is the `is_enum_base`
    /// sentinel).  The session prologue first-mints every registry key
    /// through `intern_class_by_qualname`; if that walk skips an empty-row
    /// `{enum}::{variant}` key, the fieldless variant is frozen base-less,
    /// unioning it with `Code::Int` finds no common base, and the
    /// `__discriminant` getattr on `code` lands on the root instance.
    #[test]
    fn payload_less_enum_variant_subclasses_base_and_unions_to_discriminant_root() {
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // Dual-publish like `front/mir.rs` TypeDeclKind::Enum.
        for base in ["Code", "module::struct::Code"] {
            reg.fields.insert(
                base.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
        }
        for variant_key in [
            "Code::Int",
            "module::struct::Code::Int",
            "Code::FloatComplex",
            "module::struct::Code::FloatComplex",
            "Code::DoubleComplex",
            "module::struct::Code::DoubleComplex",
        ] {
            let rows = if variant_key.ends_with("::Int") {
                vec![("signed".to_string(), "bool".to_string())]
            } else {
                // Payload-less: empty rows, not a `__discriminant` sentinel.
                vec![]
            };
            reg.fields.insert(variant_key.to_string(), rows);
        }
        bk.set_struct_fields(Rc::new(reg));

        let mut by_discr: HashMap<i64, String> = HashMap::new();
        by_discr.insert(0, "FloatComplex".to_string());
        by_discr.insert(1, "DoubleComplex".to_string());
        by_discr.insert(2, "Int".to_string());
        let mut map: HashMap<String, HashMap<i64, String>> = HashMap::new();
        map.insert("module::struct::Code".to_string(), by_discr.clone());
        map.insert("Code".to_string(), by_discr);
        bk.set_enum_variant_by_discriminant(Rc::new(map));

        // Prologue order: every registry key, then the enum-variant pre-mint.
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }
        bk.pre_register_enum_variant_classes();

        let base = bk
            .getuniqueclassdef_for_struct_root("module::struct::Code")
            .expect("Code base registers");
        assert!(
            base.borrow().attrs.contains_key("__discriminant"),
            "enum base must carry the synthetic __discriminant row"
        );
        assert!(
            base.borrow().basedef.is_none(),
            "enum base is the discriminant-only root, not a further subclass"
        );

        let int_v = bk
            .getuniqueclassdef_for_enum_variant("module::struct::Code", "Int")
            .expect("Code::Int registers");
        let float_v = bk
            .getuniqueclassdef_for_enum_variant("module::struct::Code", "FloatComplex")
            .expect("Code::FloatComplex registers");
        let double_v = bk
            .getuniqueclassdef_for_enum_variant("module::struct::Code", "DoubleComplex")
            .expect("Code::DoubleComplex registers");

        let interned_float = bk.intern_class_by_qualname("module::struct::Code::FloatComplex");
        let interned_float_cd = bk
            .getuniqueclassdef(&interned_float)
            .expect("interned FloatComplex classdef");
        assert!(
            Rc::ptr_eq(&interned_float_cd, &float_v),
            "intern_class_by_qualname of the empty-row key must be the variant classdef"
        );

        assert!(
            int_v.borrow().issubclass(&base),
            "payload variant Code::Int must subclass Code"
        );
        assert!(
            float_v.borrow().issubclass(&base),
            "payload-less variant Code::FloatComplex must subclass Code \
             (empty rows are not a reason to mint it base-less)"
        );
        assert!(
            double_v.borrow().issubclass(&base),
            "payload-less variant Code::DoubleComplex must subclass Code"
        );

        let s_int = SomeValue::Instance(SomeInstance::new(
            Some(int_v),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_float = SomeValue::Instance(SomeInstance::new(
            Some(float_v),
            false,
            std::collections::BTreeMap::new(),
        ));
        let s_double = SomeValue::Instance(SomeInstance::new(
            Some(double_v),
            false,
            std::collections::BTreeMap::new(),
        ));
        let u = union(&s_float, &s_int).unwrap_or_else(|err| {
            panic!("union(FloatComplex, Int) must share the Code base, got {err}")
        });
        let u = union(&u, &s_double).unwrap_or_else(|err| {
            panic!("union(Code, DoubleComplex) must stay on the Code base, got {err}")
        });
        let SomeValue::Instance(inst) = u else {
            panic!("union of Code variants must stay an instance, got {u:?}");
        };
        assert!(
            inst.classdef.as_ref().is_some_and(|c| Rc::ptr_eq(c, &base)),
            "union of payload-less and payload Code variants must land on the \
             Code enum base (classdef={:?}), not the root instance",
            inst.classdef.as_ref().map(|c| c.borrow().name.clone())
        );
        assert!(!inst.can_be_none, "Code is a non-nullable sum type");
    }

    /// Harden withdraws the bare `Code` alias when `eval::Code` shares the
    /// leaf. The prologue must still mint `module::struct::Code`'s variant
    /// subclasses from the qualified `__discriminant` row.
    #[test]
    fn withdrawn_bare_enum_leaf_still_pre_registers_the_qualified_base() {
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let base = "pyre_interpreter::module::struct::Code";
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            base.to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            format!("{base}::Pad"),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        reg.fields.insert(
            format!("{base}::Int"),
            vec![("signed".to_string(), "bool".to_string())],
        );
        reg.fields.insert(
            "pyre_interpreter::eval::Code".to_string(),
            vec![("name".to_string(), "String".to_string())],
        );
        assert!(
            !reg.is_enum_base("Code"),
            "the bare leaf is withdrawn; the qualified path is the enum base"
        );
        bk.set_struct_fields(Rc::new(reg));

        let mut by_discr = HashMap::new();
        by_discr.insert(0, "Pad".to_string());
        by_discr.insert(1, "Int".to_string());
        let mut map = HashMap::new();
        map.insert(base.to_string(), by_discr);
        bk.set_enum_variant_by_discriminant(Rc::new(map));

        assert!(
            bk.classdef_snapshot().is_empty(),
            "the registry alone does not mint classdefs"
        );
        bk.pre_register_enum_variant_classes();
        let names: Vec<String> = bk
            .classdef_snapshot()
            .iter()
            .map(|classdef| classdef.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|name| name.ends_with("Code::Pad")),
            "qualified Code variants must be pre-minted, got {names:?}"
        );
        assert!(
            names.iter().any(|name| name.ends_with("Code::Int")),
            "the payload variant must be pre-minted with the fieldless one, got {names:?}"
        );
        let base_cd = bk
            .getuniqueclassdef_for_struct_root(base)
            .expect("qualified Code base");
        let pad = bk
            .getuniqueclassdef_for_enum_variant(base, "Pad")
            .expect("Pad");
        assert!(
            pad.borrow().issubclass(&base_cd),
            "Pad must subclass the discriminant-only Code base"
        );
        assert!(base_cd.borrow().attrs.contains_key("__discriminant"));
    }

    #[test]
    fn enum_variant_ctor_helper_and_narrowing_resolve_one_classdef_with_payload_attr() {
        // The variant CONSTRUCTOR path (`flowspace_adapter`, via
        // `intern_enum_variant_host`) and the discriminant-NARROWING path
        // (`getuniqueclassdef_for_enum_variant`) must resolve the SAME
        // class object — RPython's single-class-per-variant identity
        // (`ClassDesc.getuniqueclassdef`, `classdesc.py`) — and it
        // must carry the variant's payload
        // attr.  Before the unification the ctor minted a dotted-qualname
        // sibling classdef with no payload attrs.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        // Canonical `module::Enum` + `module::Enum::Variant` spellings —
        // already `::`-qualified, so `canonical_struct_name` passes them
        // through and the test never touches the process-global
        // `STRUCT_ORIGIN_REGISTRY`.
        reg.fields.insert(
            "shapes::Color".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "shapes::Color::Rgb".to_string(),
            vec![("rgb".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        // Constructor side: the adapter interns through this helper.
        let ctor_host = bk.intern_enum_variant_host("shapes::Color", "Rgb");
        let ctor_classdef = bk
            .getuniqueclassdef(&ctor_host)
            .expect("ctor variant classdef");
        // Narrowing side: the public API the discriminant read uses.
        let narrow_classdef = bk
            .getuniqueclassdef_for_enum_variant("shapes::Color", "Rgb")
            .expect("narrowing variant classdef");

        assert!(
            Rc::ptr_eq(&ctor_classdef, &narrow_classdef),
            "constructor and narrowing must resolve ONE variant class object"
        );
        assert!(
            narrow_classdef.borrow().attrs.contains_key("rgb"),
            "the unified variant class must carry its payload attr"
        );
        // And it subclasses the discriminant-only base.
        let base = bk
            .getuniqueclassdef_for_struct_root("shapes::Color")
            .expect("base registers");
        assert!(
            narrow_classdef.borrow().issubclass(&base),
            "variant subclasses the enum base"
        );
    }

    #[test]
    fn enum_variant_ctor_bare_leaf_canonicalises_to_one_classdef_with_narrowing() {
        // The production ctor side carries the enum's *bare leaf* as its
        // owner tail (`flowspace_adapter`), while the narrowing side reads
        // the base classdef's *canonical* `module::Enum` name
        // (`unaryop.rs`).  They unify only because `front::mir` registers
        // the leaf → module origin so `canonical_struct_name(leaf)` lands
        // on the same `module::Enum` spelling.  Without that origin the
        // bare leaf passes through and the two sides mint sibling
        // classdefs.
        //
        // The unique leaf below does NOT make the write below safe against a
        // concurrent test, and an earlier version of this comment claimed it
        // did. A unique KEY protects a concurrent reader looking up a
        // DIFFERENT key; `register_struct_origins` is `*guard = origins`, so it
        // discards the whole table, and what it destroys is whatever some other
        // test registered — a direction key uniqueness cannot reach.
        //
        // What actually holds today is narrower and needs re-checking before it
        // is relied on: this is the ONLY `#[test]` in the `majit-translate`
        // lib-test binary that writes `STRUCT_ORIGIN_REGISTRY`, so there is no
        // second writer to race. Adding one re-opens the hazard.
        //
        // Not hypothetical: the sibling registry `STRUCT_ID_BY_NAME` gained a
        // second lib-binary `#[test]` writer and the pair then failed 9 runs in
        // 12, while passing in isolation and under `--test-threads=1`. The
        // remedy used there is `register_struct_ids_serialized`
        // (`codewriter/assembler.rs`, in its `mod tests`); mirror it here
        // rather than reasoning about key collisions.
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "probemod::Newt".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "probemod::Newt::Eft".to_string(),
            vec![("eft".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        // The origin `front::mir` now registers for an enum leaf.
        let _registry = crate::test_support::register_struct_origins_serialized(
            [("Newt".to_string(), "probemod".to_string())].into(),
        );

        // Ctor side interns through `intern_enum_variant_host` with the
        // bare leaf as owner tail.
        let ctor_host = bk.intern_enum_variant_host("Newt", "Eft");
        let ctor_classdef = bk
            .getuniqueclassdef(&ctor_host)
            .expect("ctor variant classdef");
        // Narrowing side passes the base classdef's canonical name.
        let narrow_classdef = bk
            .getuniqueclassdef_for_enum_variant("probemod::Newt", "Eft")
            .expect("narrowing variant classdef");

        assert!(
            Rc::ptr_eq(&ctor_classdef, &narrow_classdef),
            "bare-leaf ctor and canonical narrowing must resolve ONE class object"
        );
        assert!(
            narrow_classdef.borrow().attrs.contains_key("eft"),
            "the unified variant class must carry its payload attr"
        );
    }

    #[test]
    fn enum_variant_narrowing_knowntypedata_keys_int_cases_to_variant_subclasses() {
        use crate::annotator::model::{ExitCaseKey, SomeInstance, SomeValue};
        use crate::flowspace::model::Variable;
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Color".to_string(),
            vec![
                ("__discriminant".to_string(), "i64".to_string()),
                ("rgb".to_string(), "i64".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));

        // discriminant 0 -> Rgb, 1 -> Named.
        let mut by_discr: HashMap<i64, String> = HashMap::new();
        by_discr.insert(0, "Rgb".to_string());
        by_discr.insert(1, "Named".to_string());
        let mut map: HashMap<String, HashMap<i64, String>> = HashMap::new();
        map.insert("Color".to_string(), by_discr);
        bk.set_enum_variant_by_discriminant(Rc::new(map));

        let base = bk
            .getuniqueclassdef_for_struct_root("Color")
            .expect("base registers");
        let receiver = Rc::new(Variable::new());
        let ktd = bk
            .enum_variant_narrowing_knowntypedata("Color", &receiver)
            .expect("variant classdefs build")
            .expect("enum root has a variant table");

        // One knowntypedata case per variant, keyed by the integer tag.
        assert_eq!(ktd.len(), 2, "one knowntypedata case per variant");
        for (discr, variant_name) in [(0, "Rgb"), (1, "Named")] {
            let constraints = ktd
                .get(&ExitCaseKey::Int(i128::from(discr)))
                .unwrap_or_else(|| panic!("missing Int({discr}) case"));
            let s_refined = constraints
                .get(&receiver)
                .expect("receiver variable is the narrowing key");
            let variant = bk
                .getuniqueclassdef_for_enum_variant("Color", variant_name)
                .expect("variant registers");
            // The refinement narrows SomeInstance(base) to the variant —
            // exactly what follow_link's improve does in arm `discr`.
            let s_base = SomeValue::Instance(SomeInstance::new(
                Some(base.clone()),
                false,
                std::collections::BTreeMap::new(),
            ));
            let narrowed = crate::annotator::binaryop::improve(&s_base, s_refined);
            match narrowed {
                SomeValue::Instance(si) => assert!(
                    si.classdef
                        .as_ref()
                        .is_some_and(|c| Rc::ptr_eq(c, &variant)),
                    "Int({discr}) narrows the receiver to {variant_name}"
                ),
                other => panic!("expected SomeInstance({variant_name}), got {other:?}"),
            }
        }

        // A class with no registered variant table yields no narrowing.
        let other_recv = Rc::new(Variable::new());
        assert!(
            bk.enum_variant_narrowing_knowntypedata("NotAnEnum", &other_recv)
                .expect("unregistered class is not an annotator error")
                .is_none(),
            "non-enum class yields no knowntypedata"
        );
    }

    #[test]
    fn enum_variant_narrowing_is_idempotent_on_already_narrowed_receiver() {
        // A `__discriminant` re-read on a receiver already narrowed to a
        // variant subclass reaches the narrowing with `enum_root` carrying
        // the `::variant` tail (`Opt<i64>::A`).  It must re-derive the base
        // enum's variant subclasses (idempotent), NOT append another variant
        // (`Opt<i64>::A::A`) — otherwise the per-instantiation classdef
        // deepens every annotation pass and never reaches a fixpoint.  The
        // generic `<…>` instantiation is required to reproduce: the table
        // lookup strips it (`strip_instantiation_suffix`), so the narrowed
        // root resolves the same variant table while the variant-build sees
        // the full narrowed name.
        use crate::annotator::model::{ExitCaseKey, SomeValue};
        use crate::flowspace::model::Variable;
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Opt<i64>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        // Table keyed by the bare template root (`strip_instantiation_suffix`
        // reduces both `Opt<i64>` and `Opt<i64>::A` to `Opt`).
        let mut by_discr: HashMap<i64, String> = HashMap::new();
        by_discr.insert(0, "A".to_string());
        by_discr.insert(1, "B".to_string());
        let mut map: HashMap<String, HashMap<i64, String>> = HashMap::new();
        map.insert("Opt".to_string(), by_discr);
        bk.set_enum_variant_by_discriminant(Rc::new(map));

        let receiver = Rc::new(Variable::new());
        let from_base = bk
            .enum_variant_narrowing_knowntypedata("Opt<i64>", &receiver)
            .expect("variant classdefs build")
            .expect("base enum resolves the variant table");
        let from_variant = bk
            .enum_variant_narrowing_knowntypedata("Opt<i64>::A", &receiver)
            .expect("variant classdefs build")
            .expect("an already-narrowed receiver still resolves the base table");

        let classdef_of = |ktd: &crate::annotator::model::KnownTypeData, discr: i64| match ktd
            .get(&ExitCaseKey::Int(i128::from(discr)))
            .and_then(|c| c.get(&receiver))
            .expect("case present")
        {
            SomeValue::Instance(si) => si.classdef.clone().expect("variant carries a classdef"),
            other => panic!("expected SomeInstance, got {other:?}"),
        };
        for discr in [0i64, 1i64] {
            assert!(
                Rc::ptr_eq(
                    &classdef_of(&from_base, discr),
                    &classdef_of(&from_variant, discr)
                ),
                "Int({discr}): narrowing an already-narrowed receiver must reuse \
                 the base variant classdef, not deepen it (::A::A)"
            );
        }
    }

    #[test]
    fn enum_variant_narrowing_resolves_module_qualified_variant_classdef() {
        // `importing::GcdCache::Miss` has no `<…>` for
        // `strip_instantiation_suffix` to cut, and the table is published
        // under the bare leaf `GcdCache` plus the crate-qualified root —
        // not under `Miss` or `importing::GcdCache`.  A `__discriminant`
        // read on the already-narrowed variant classdef must attach the
        // same knowntypedata as a read on the base.
        use crate::annotator::model::{ExitCaseKey, SomeValue};
        use crate::flowspace::model::Variable;
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        for name in [
            "GcdCache",
            "importing::GcdCache",
            "pyre_interpreter::importing::GcdCache",
        ] {
            reg.fields.insert(
                name.to_string(),
                vec![("__discriminant".to_string(), "i64".to_string())],
            );
        }
        bk.set_struct_fields(Rc::new(reg));

        let mut by_discr: HashMap<i64, String> = HashMap::new();
        by_discr.insert(0, "Miss".to_string());
        by_discr.insert(1, "Ready".to_string());
        by_discr.insert(2, "Initializing".to_string());
        let mut map: HashMap<String, HashMap<i64, String>> = HashMap::new();
        map.insert("GcdCache".to_string(), by_discr.clone());
        map.insert(
            "pyre_interpreter::importing::GcdCache".to_string(),
            by_discr,
        );
        bk.set_enum_variant_by_discriminant(Rc::new(map));

        let receiver = Rc::new(Variable::new());
        let from_base = bk
            .enum_variant_narrowing_knowntypedata("importing::GcdCache", &receiver)
            .expect("variant classdefs build")
            .expect("module-qualified base resolves via the bare leaf");
        let from_variant = bk
            .enum_variant_narrowing_knowntypedata("importing::GcdCache::Miss", &receiver)
            .expect("variant classdefs build")
            .expect("variant classdef resolves the same enum table");
        assert_eq!(from_base.len(), 3);
        assert_eq!(from_variant.len(), 3);
        for discr in [0i64, 1, 2] {
            let classdef_of = |ktd: &crate::annotator::model::KnownTypeData| match ktd
                .get(&ExitCaseKey::Int(i128::from(discr)))
                .and_then(|c| c.get(&receiver))
            {
                Some(SomeValue::Instance(si)) => si.classdef.clone().expect("classdef"),
                other => panic!("Int({discr}) expected SomeInstance, got {other:?}"),
            };
            assert!(
                Rc::ptr_eq(&classdef_of(&from_base), &classdef_of(&from_variant)),
                "Int({discr}): variant-qualified receiver must reuse the base variant classdef"
            );
        }
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_terminates_on_cyclic_graph() {
        // Localizes the route-b stack overflow: the seed fired
        // for `FixedObjectArray` (fields `len: usize`, `_items:
        // [PyObjectRef; 0]`) and the build aborted with a stack overflow.
        // Reproduce the real shape — an array struct referencing the
        // boxed-object root, which cycles back through the type object —
        // and assert transitive registration TERMINATES (returns a
        // populated classdef) rather than recursing forever.  If this test
        // overflows, the overflow is IN transitive registration; if it
        // passes, the overflow is downstream (rtyper repr setup).
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "FixedObjectArray".to_string(),
            vec![
                ("len".to_string(), "usize".to_string()),
                ("_items".to_string(), "[PyObjectRef; 0]".to_string()),
            ],
        );
        reg.fields.insert(
            "PyObjectRef".to_string(),
            vec![("typ".to_string(), "W_TypeObject".to_string())],
        );
        reg.fields.insert(
            "W_TypeObject".to_string(),
            vec![
                // cycle: W_TypeObject -> PyObjectRef -> W_TypeObject
                ("base".to_string(), "PyObjectRef".to_string()),
                // self-reference: W_TypeObject -> W_TypeObject
                ("mro".to_string(), "Vec<W_TypeObject>".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));

        let cd = bk
            .getuniqueclassdef_for_struct_root("FixedObjectArray")
            .expect("cyclic graph registers without overflow");
        // `_items` projects to a SomeList of the boxed-object instance.
        assert!(
            cd.borrow().attrs.contains_key("_items"),
            "array field projected"
        );
        // The cyclic inner structs are registered exactly once each.
        let ty = bk
            .getuniqueclassdef_for_struct_root("W_TypeObject")
            .expect("W_TypeObject registers");
        let ty2 = bk
            .getuniqueclassdef_for_struct_root("W_TypeObject")
            .expect("W_TypeObject re-lookup");
        assert!(
            Rc::ptr_eq(&ty, &ty2),
            "cycle node interned to one identity-keyed ClassDef"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_handles_deep_plus_cyclic_chain() {
        // Deep-chain regression gate for the iterative worklist.
        // The 2026-05-29 route-b measurement overflowed the native stack in
        // the RECURSIVE transitive walk of `FixedObjectArray`.  The walk now
        // drives an explicit `Vec` worklist (no native recursion over the
        // struct-field graph), so a chain far deeper than any native stack
        // can hold must register in O(reachable) heap without overflowing.
        // A back-edge from the tail to the head folds a cycle into the same
        // fixture, pinning depth and cycle handling together: if this test
        // ever overflows, the transitive registration regressed back to a
        // recursive walk.  `DEPTH` is chosen well past the frame budget a
        // recursive walk would exhaust on the default 8 MiB main stack.
        use crate::front::StructFieldRegistry;
        const DEPTH: usize = 2000;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        for i in 0..DEPTH {
            // `Si { next: S{i+1} }` — each link references the next struct.
            reg.fields.insert(
                format!("S{i}"),
                vec![("next".to_string(), format!("S{}", i + 1))],
            );
        }
        // Terminal node: a scalar leaf plus a back-edge to the head, so the
        // reachable graph is both `DEPTH`-deep and cyclic.
        reg.fields.insert(
            format!("S{DEPTH}"),
            vec![
                ("leaf".to_string(), "i64".to_string()),
                ("back".to_string(), "S0".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));

        // Registering from the head walks the full depth + the back-edge
        // cycle without overflowing.
        let head = bk
            .getuniqueclassdef_for_struct_root("S0")
            .expect("deep + cyclic graph registers without stack overflow");
        assert!(
            matches!(
                head.borrow().attrs.get("next").map(|a| &a.s_value),
                Some(SomeValue::Instance(_))
            ),
            "head's struct-typed field projects to SomeInstance"
        );

        // A node midway down the chain is registered with its field
        // projected — the worklist reached the full depth (a recursive walk
        // would have overflowed long before here).
        let mid = format!("S{}", DEPTH / 2);
        let mid_cd = bk
            .getuniqueclassdef_for_struct_root(&mid)
            .unwrap_or_else(|e| panic!("deep node {mid} registers: {e}"));
        assert!(
            mid_cd.borrow().attrs.contains_key("next"),
            "deep node's field is projected"
        );
        let mid_cd2 = bk
            .getuniqueclassdef_for_struct_root(&mid)
            .expect("deep node re-lookup");
        assert!(
            Rc::ptr_eq(&mid_cd, &mid_cd2),
            "deep node interned to one identity-keyed ClassDef"
        );

        // The scalar leaf at the tail projects as an integer — confirming
        // the worklist reached the terminal node past the cycle.
        let tail = bk
            .getuniqueclassdef_for_struct_root(&format!("S{DEPTH}"))
            .expect("tail registers");
        assert!(
            matches!(
                tail.borrow().attrs.get("leaf").map(|a| &a.s_value),
                Some(SomeValue::Integer(_))
            ),
            "tail scalar leaf projects to SomeInteger"
        );
    }

    #[test]
    fn a_raw_vec_pointer_field_projects_to_somerustvec() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "W_TypeObject".to_string(),
            vec![(
                "weak_subclasses".to_string(),
                "*mut Vec<*mut Weakref>".to_string(),
            )],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("W_TypeObject")
            .expect("W_TypeObject registers");
        let attr = cd
            .borrow()
            .attrs
            .get("weak_subclasses")
            .expect("weak_subclasses attr projected")
            .s_value
            .clone();
        assert!(
            matches!(attr, SomeValue::RustVec(_)),
            "a *mut Vec of one-word items is SomeRustVec, got {attr:?}"
        );
        let len_attr = cd
            .borrow()
            .attrs
            .get("weak_subclasses.len")
            .expect("weak_subclasses.len attr projected")
            .s_value
            .clone();
        assert!(
            matches!(len_attr, SomeValue::Integer(ref i) if i.nonneg && !i.unsigned),
            "rlist.py ll_length is return l.length (Signed nonneg), got {len_attr:?}"
        );
    }

    #[test]
    fn transparent_scalar_field_projects_to_the_inner_word() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let owner = "eval::ScalarWrapper";
        let parent = "eval::Handler";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(owner.to_string(), vec![("depth".into(), "usize".into())]);
        reg.fields
            .insert(parent.to_string(), vec![("anchor".into(), owner.into())]);
        reg.raw_word_owners.insert(owner.to_string());
        reg.transparent_scalar_kinds
            .insert(owner.to_string(), crate::model::ValueType::Unsigned);
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "depth".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            bk.raw_struct_ptr_annotation(owner).is_none(),
            "a transparent scalar must not mint SomePtr of the wrapper"
        );
        let projected = bk.project_struct_field_type(owner);
        let SomeValue::Integer(i) = projected else {
            panic!("ScalarWrapper field must project to the inner word, got {projected:?}");
        };
        assert!(i.unsigned, "ScalarWrapper.depth is usize");
        for spelling in ["&eval::ScalarWrapper", "ScalarWrapper", "&ScalarWrapper"] {
            let projected = bk.project_struct_field_type(spelling);
            assert!(
                matches!(projected, SomeValue::Integer(ref i) if i.unsigned),
                "Charon spells a capture as the ADT leaf; {spelling} is the inner word, got {projected:?}"
            );
        }
    }

    #[test]
    fn transparent_pointer_wrapper_projects_as_the_inner_field() {
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.note_transparent_inner(
            "identitydict::IdentityKey".to_string(),
            "*mut pyobject::PyObject".to_string(),
        );
        bk.set_struct_fields(Rc::new(reg));
        let s_key = bk.project_struct_field_type("identitydict::IdentityKey");
        let s_value = bk.project_struct_field_type("*mut pyobject::PyObject");
        assert_eq!(
            s_key.tag(),
            s_value.tag(),
            "transparent wrapper projects as the inner pointer, key={s_key:?} value={s_value:?}"
        );
        assert!(
            bk.getuniqueclassdef_for_struct_root("identitydict::IdentityKey")
                .is_err(),
            "pointer wrapper has no ClassDef"
        );
        for wrapper in ["identitydict::IdentityKey", "dictmultiobject::ObjectKey"] {
            let mut keyed = StructFieldRegistry::default();
            keyed.fields.insert(
                "pyobject::PyObject".to_string(),
                vec![("type_ptr".to_string(), "usize".to_string())],
            );
            keyed
                .note_transparent_inner(wrapper.to_string(), "*mut pyobject::PyObject".to_string());
            bk.set_struct_fields(Rc::new(keyed));
            assert_eq!(
                bk.peel_transparent_cast_root(wrapper),
                "pyobject::PyObject",
                "{wrapper} cast dest is the pointee"
            );
        }
        let mut scalar = StructFieldRegistry::default();
        scalar.note_transparent_inner(
            "lltype::TypeIdCell".to_string(),
            "core::sync::atomic::AtomicU32".to_string(),
        );
        bk.set_struct_fields(Rc::new(scalar));
        assert_eq!(
            bk.peel_transparent_cast_root("lltype::TypeIdCell"),
            "lltype::TypeIdCell",
            "scalar wrapper dest stays the named ClassDef"
        );
        let mut raw_byte = StructFieldRegistry::default();
        raw_byte.note_transparent_inner("RawByteKey".to_string(), "*mut u8".to_string());
        bk.set_struct_fields(Rc::new(raw_byte));
        assert_eq!(
            bk.peel_transparent_cast_root("RawByteKey"),
            "RawByteKey",
            "transparent wrapper over *mut u8 keeps the wrapper root"
        );
        let mut ptr_ptr = StructFieldRegistry::default();
        ptr_ptr
            .fields
            .insert("X".to_string(), vec![("f".to_string(), "i64".to_string())]);
        ptr_ptr.note_transparent_inner("PtrPtrKey".to_string(), "*mut *mut X".to_string());
        bk.set_struct_fields(Rc::new(ptr_ptr));
        assert_eq!(
            bk.peel_transparent_cast_root("PtrPtrKey"),
            "PtrPtrKey",
            "transparent wrapper over a pointer-to-pointer keeps the wrapper root"
        );
        let mut nested = StructFieldRegistry::default();
        nested
            .fields
            .insert("X".to_string(), vec![("f".to_string(), "i64".to_string())]);
        nested.note_transparent_inner("W0".to_string(), "*mut X".to_string());
        for i in 1..=8 {
            nested.note_transparent_inner(format!("W{i}"), format!("W{}", i - 1));
        }
        bk.set_struct_fields(Rc::new(nested));
        assert_eq!(
            bk.peel_transparent_cast_root("W8"),
            "X",
            "nine nested by-value transparent wrappers peel to the registered pointee"
        );
    }

    #[test]
    fn closure_capture_of_transparent_scalar_leaf_is_the_inner_word() {
        use crate::front::StructFieldRegistry;

        let owner = "eval::ScalarWrapper";
        let closure = "executioncontext::<Impl>::_trace::closure#2";
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(owner.to_string(), vec![("depth".into(), "usize".into())]);
        reg.fields.insert(
            closure.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_5",
                "&ScalarWrapper",
            )],
        );
        reg.transparent_scalar_kinds
            .insert(owner.to_string(), crate::model::ValueType::Unsigned);
        bk.set_struct_fields(Rc::new(reg));
        crate::annotator::classdesc::register_struct_fields(
            closure,
            &[("__pos_5".to_string(), crate::model::ValueType::Ref(None))],
        );
        let cd = bk
            .getuniqueclassdef_for_struct_root(closure)
            .expect("closure registers");
        let attr = cd
            .borrow()
            .attrs
            .get("__pos_5")
            .expect("__pos_5 attr projected")
            .s_value
            .clone();
        assert!(
            matches!(attr, SomeValue::Integer(ref i) if i.unsigned),
            "closure capture of the ScalarWrapper leaf is the inner word, got {attr:?}"
        );
    }

    #[test]
    fn closure_capture_of_frame_anchor_is_the_frame_pointer() {
        let bk = bk();
        let from_capture = bk.project_struct_field_type("&FrameAnchor");
        let from_frame_ptr = bk.project_struct_field_type("*mut pyframe::PyFrame");
        assert_eq!(from_capture, from_frame_ptr);
        assert!(
            !matches!(from_capture, SomeValue::Integer(_)),
            "closure capture of FrameAnchor is the frame pointer, got {from_capture:?}"
        );
    }

    #[test]
    fn named_raw_struct_field_projects_to_someptr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let inner = "rawproj::PosixMap";
        let parent = "rawproj::Mapped";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("ptr".into(), "*mut u8".into()),
                ("len".into(), "usize".into()),
            ],
        );
        reg.fields.insert(
            parent.to_string(),
            vec![("mapped".into(), inner.to_string())],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "ptr".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Signed,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "len".into(),
                        offset: 8,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let projected = bk.project_struct_field_type(inner);
        let SomeValue::Ptr(ptr) = projected else {
            panic!("raw nested struct must project to SomePtr, got {projected:?}");
        };
        let PtrTarget::Struct(st) = &ptr.ll_ptrtype.TO else {
            panic!("SomePtr target must be a Struct");
        };
        assert_eq!(st._gckind, GcKind::Raw);

        let parent_cd = bk
            .getuniqueclassdef_for_struct_root(parent)
            .expect("parent registers");
        let mapped = parent_cd
            .borrow()
            .attrs
            .get("mapped")
            .expect("mapped attr projected")
            .s_value
            .clone();
        assert!(
            matches!(mapped, SomeValue::Ptr(_)),
            "parent.mapped must be SomePtr, got {mapped:?}"
        );
    }

    /// A `#[repr(transparent)]` wrapper is the inner field, never a
    /// headerless raw ADT (`raw_struct_ptr_from_layout`).
    #[test]
    fn transparent_wrapper_is_not_a_raw_adt() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let owner = "dictmultiobject::BytesKey";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            owner.to_string(),
            vec![("__pos_0".into(), "*mut BytesBlock".into())],
        );
        reg.raw_word_owners.insert(owner.to_string());

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: true,
                fields: vec![crate::call::StructFieldLayout {
                    name: "__pos_0".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let layouts = cc.struct_layouts_handle();
        assert!(
            raw_struct_ptr_from_layout(&reg, &layouts, owner).is_none(),
            "repr(transparent) wrapper is the inner field, not a raw ADT"
        );
    }

    /// `PyObject` is the inlined field-0 parent of `W_IntObject`, so
    /// `gc_struct_ptr_lltype_from_layout` leaves it for `getinstancerepr`.
    /// `TypedItemsBlock` is a `GcType` seed that no owner inlines.
    #[test]
    fn gc_struct_ptr_declines_inlined_instance_root() {
        use crate::front::StructFieldRegistry;
        use crate::front::mir::DeclaredGcFacts;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let w_root = "pyobject::PyObject";
        let w_int = "intobject::W_IntObject";
        let items = "TypedItemsBlock";
        let w_root_id = majit_ir::descr::StructId::from_canonical(w_root);
        let w_int_id = majit_ir::descr::StructId::from_canonical(w_int);
        let items_id = majit_ir::descr::StructId::from_canonical(items);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (w_root.to_string(), Some(w_root_id)),
                (items.to_string(), Some(items_id)),
            ]));

        let mut facts = DeclaredGcFacts::default();
        facts.record_field0(w_int_id, w_root_id);
        let field0_parents = facts.field0_parent_ids();

        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            w_root.to_string(),
            vec![
                ("ob_type".into(), "*const PyType".into()),
                ("w_class".into(), "*mut pyobject::PyObject".into()),
            ],
        );
        reg.fields.insert(
            items.to_string(),
            vec![
                ("capacity".into(), "usize".into()),
                ("items".into(), "[u64; 0]".into()),
            ],
        );

        let mut cc = crate::call::CallControl::new();
        let gc_layout = |fields: Vec<crate::call::StructFieldLayout>| crate::call::StructLayout {
            size: 16,
            align: 8,
            gckind: GcKind::Gc,
            repr_transparent: false,
            fields,
            host: None,
            ll_struct: std::cell::RefCell::new(None),
            ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
        };
        cc.set_struct_layout(
            w_root_id,
            gc_layout(vec![
                crate::call::StructFieldLayout {
                    name: "ob_type".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                },
                crate::call::StructFieldLayout {
                    name: "w_class".into(),
                    offset: 8,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                },
            ]),
        );
        cc.set_struct_layout(
            items_id,
            gc_layout(vec![
                crate::call::StructFieldLayout {
                    name: "capacity".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                },
                crate::call::StructFieldLayout {
                    name: "items".into(),
                    offset: 8,
                    size: 0,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                },
            ]),
        );
        let layouts = cc.struct_layouts_handle();

        assert!(
            gc_struct_ptr_lltype_from_layout(&reg, &layouts, field0_parents, w_root).is_none(),
            "inlined instance root uses getinstancerepr, not Ptr(GcStruct PyObject)"
        );
        let items_ptr = gc_struct_ptr_lltype_from_layout(&reg, &layouts, field0_parents, items)
            .expect("MiniMark container is Ptr of the layout Struct");
        let crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(ptr) = items_ptr
        else {
            panic!("TypedItemsBlock must be a Ptr, got {items_ptr:?}");
        };
        let PtrTarget::Struct(st) = &ptr.TO else {
            panic!("TypedItemsBlock must point at a Struct");
        };
        assert_eq!(st._name, items);
        assert_eq!(st._gckind, GcKind::Gc);
    }

    /// A `GcType` interp class without a trailing `[T; 0]` / Array field
    /// is `SomeInstance` (`annmodel.SomeInstance`, `rclass.getinstancerepr`).
    /// MiniMark containers (`TypedItemsBlock.items`, `rstr.py` `STR.chars`)
    /// stay `Ptr(GcStruct)` (`rptr.py` `PtrRepr`).
    #[test]
    fn gc_struct_ptr_declines_gc_class_without_varsize_array_tail() {
        use crate::annotator::classdesc::{Attribute, ClassDef};
        use crate::annotator::model::{SomeInstance, SomeInteger, SomeValue, union};
        use crate::front::StructFieldRegistry;
        use crate::front::mir::DeclaredGcFacts;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        fn word_field(name: &str, offset: usize, size: usize) -> crate::call::StructFieldLayout {
            crate::call::StructFieldLayout {
                name: name.into(),
                offset,
                size,
                flag: majit_ir::descr::ArrayFlag::Unsigned,
                field_type: majit_ir::value::Type::Int,
                rank: None,
            }
        }
        fn gc_layout(fields: Vec<crate::call::StructFieldLayout>) -> crate::call::StructLayout {
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields,
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            }
        }

        let classes: &[(&str, &[(&str, &str)])] = &[
            (
                "executioncontext::ExecutionContext",
                &[
                    ("w_trace", "*mut pyobject::PyObject"),
                    ("root_stack_slot", "usize"),
                ],
            ),
            (
                "rbigint::RBigInt",
                &[("_digits", "*mut TypedItemsBlock"), ("_size", "i64")],
            ),
            (
                "rordereddict::RDict",
                &[
                    ("indexes", "*mut TypedItemsBlock"),
                    ("num_live_items", "usize"),
                ],
            ),
            (
                "dictmultiobject::DictStrategyRef",
                &[
                    ("kind", "i32"),
                    ("imp", "&dyn DictStrategy"),
                    ("owner", "GCREF"),
                ],
            ),
        ];
        let str_like = "rstr::STR";
        let mut id_table = std::collections::HashMap::new();
        for (name, _) in classes {
            id_table.insert(
                (*name).to_string(),
                Some(majit_ir::descr::StructId::from_canonical(name)),
            );
        }
        id_table.insert(
            str_like.to_string(),
            Some(majit_ir::descr::StructId::from_canonical(str_like)),
        );
        let _ids = crate::test_support::register_struct_ids_serialized(id_table);
        let facts = DeclaredGcFacts::default();
        let field0_parents = facts.field0_parent_ids();

        let mut reg = StructFieldRegistry::default();
        let mut cc = crate::call::CallControl::new();
        for (name, rows) in classes {
            let field_rows: Vec<(String, String)> = rows
                .iter()
                .map(|(n, ty)| ((*n).to_string(), (*ty).to_string()))
                .collect();
            reg.fields.insert((*name).to_string(), field_rows);
            let mut offset = 0usize;
            let mut layout_fields = Vec::new();
            for (n, _) in *rows {
                layout_fields.push(word_field(n, offset, 8));
                offset += 8;
            }
            cc.set_struct_layout(
                majit_ir::descr::StructId::from_canonical(name),
                gc_layout(layout_fields),
            );
        }
        reg.fields.insert(
            str_like.to_string(),
            vec![
                ("hash".into(), "isize".into()),
                ("length".into(), "usize".into()),
                ("chars".into(), "[u8; 0]".into()),
            ],
        );
        cc.set_struct_layout(
            majit_ir::descr::StructId::from_canonical(str_like),
            gc_layout(vec![
                word_field("hash", 0, 8),
                word_field("length", 8, 8),
                word_field("chars", 16, 0),
            ]),
        );
        let layouts = cc.struct_layouts_handle();

        for (name, _) in classes {
            assert!(
                gc_struct_ptr_lltype_from_layout(&reg, &layouts, field0_parents, name).is_none(),
                "{name} is an rclass instance, not Ptr(GcStruct)"
            );
        }
        let str_ptr = gc_struct_ptr_lltype_from_layout(&reg, &layouts, field0_parents, str_like)
            .expect("STR-like varsize tail is Ptr of the layout Struct");
        let crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(ptr) = str_ptr
        else {
            panic!("STR must be a Ptr, got {str_ptr:?}");
        };
        let PtrTarget::Struct(st) = &ptr.TO else {
            panic!("STR must point at a Struct");
        };
        assert_eq!(st._name, str_like);
        assert_eq!(st._gckind, GcKind::Gc);

        let bk = bk();
        bk.set_struct_fields(Rc::new(reg));
        bk.set_struct_layouts(layouts);
        let root = "executioncontext::ExecutionContext";
        assert!(
            bk.gc_struct_ptr_annotation(root).is_none(),
            "ExecutionContext input is not SomePtr"
        );
        let classdef = bk
            .getuniqueclassdef_for_struct_root(root)
            .expect("ExecutionContext ClassDef");
        let s_input = SomeValue::Instance(SomeInstance::new(
            Some(classdef.clone()),
            false,
            std::collections::BTreeMap::new(),
        ));
        let mut gettrace = Attribute::new("gettrace");
        gettrace.s_value = SomeValue::Integer(SomeInteger::new(false, false));
        classdef
            .borrow_mut()
            .attrs
            .insert("gettrace".into(), gettrace);
        let s_method =
            ClassDef::s_getattr(&classdef, "gettrace", &std::collections::BTreeMap::new())
                .expect("getattr(gettrace) on the instance ClassDef");
        assert!(
            matches!(s_method, SomeValue::Integer(_)),
            "methods live on ClassDef, got {s_method:?}"
        );
        let s_ctor = bk
            .struct_instance_annotation(root)
            .expect("constructor is SomeInstance");
        union(&s_input, &s_ctor).expect("constructor ∪ input cell is Instance ∪ Instance");
    }

    #[test]
    fn gc_owner_mut_u8_field_lays_out_as_ccharp() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType};
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;

        let owner = "c3survey::GcHolder";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields
            .insert(owner.to_string(), vec![("data".into(), "*mut u8".into())]);
        let registry = Rc::new(reg);
        bk.set_struct_fields(Rc::clone(&registry));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "data".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let layouts = cc.struct_layouts_handle();
        bk.set_struct_layouts(layouts.clone());

        let mut building = HashMap::new();
        let container = owner_ll_container(&registry, &layouts, owner, &mut building)
            .expect("GC owner lays out");
        let LowLevelType::Struct(st) = container else {
            panic!("GC owner is a Struct, got {container:?}");
        };
        assert_eq!(st._gckind, GcKind::Gc);
        assert_eq!(
            st.getattr_field_type("data").as_ref(),
            Some(&*CCHARP),
            "GC-owner *mut u8 field lays out as rffi.CCHARP"
        );

        let projected = bk.project_struct_field_type("*mut u8");
        let SomeValue::Ptr(p) = &projected else {
            panic!("*mut u8 annotates as SomePtr(CCHARP), got {projected:?}");
        };
        assert_eq!(
            LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone())),
            *CCHARP,
            "*mut u8 annotates as SomePtr(CCHARP)"
        );

        let cd = bk
            .getuniqueclassdef_for_struct_root(owner)
            .expect("GC owner registers");
        let attr = cd
            .borrow()
            .attrs
            .get("data")
            .expect("data attr")
            .s_value
            .clone();
        let SomeValue::Ptr(p) = &attr else {
            panic!("GC-owner data attr is SomePtr(CCHARP), got {attr:?}");
        };
        assert_eq!(
            LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone())),
            *CCHARP,
            "GC-owner data attr is SomePtr(CCHARP)"
        );
    }

    #[test]
    fn option_some_payload_of_pointer_raw_struct_stays_ptr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::PosixMap";
        let some = "Option<rawproj::PosixMap>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("ptr".into(), "*mut u8".into()),
                ("len".into(), "usize".into()),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "ptr".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Signed,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "len".into(),
                        offset: 8,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            matches!(bk.project_struct_field_type(inner), SomeValue::Ptr(_)),
            "by-value raw field type stays SomePtr"
        );

        let some_cd = bk
            .getuniqueclassdef_for_struct_root(some)
            .expect("Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "Option::Some.__pos_0 of a pointer-carrying raw struct stays SomePtr, got {payload:?}"
        );
    }

    #[test]
    fn option_some_payload_of_scalar_raw_struct_stays_someptr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::Fmt";
        let some = "Option<rawproj::Fmt>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("size".into(), "usize".into()),
                ("needcount".into(), "bool".into()),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "size".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "needcount".into(),
                        offset: 8,
                        size: 1,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            matches!(bk.project_struct_field_type(inner), SomeValue::Ptr(_)),
            "by-value scalar raw struct still projects SomePtr as a named field"
        );

        let some_cd = bk
            .getuniqueclassdef_for_struct_root(some)
            .expect("Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "Option::Some.__pos_0 of a raw_word_owner scalar bag stays SomePtr, got {payload:?}"
        );
        let dest = bk.by_value_payload_annotation(inner);
        crate::annotator::model::union(&dest, &payload)
            .expect("by_value_payload_annotation must match the positional field cell");
    }

    #[test]
    fn declared_pos_spelling_does_not_promote_to_instance() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::Fmt";
        let owner = "rawproj::NamedPos";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (owner.to_string(), Some(owner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("size".into(), "usize".into()),
                ("needcount".into(), "bool".into()),
            ],
        );
        reg.fields.insert(
            owner.to_string(),
            vec![crate::front::semantic::FieldRow::named("__pos_0", inner)],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "size".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "needcount".into(),
                        offset: 8,
                        size: 1,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let cd = bk
            .getuniqueclassdef_for_struct_root(owner)
            .expect("named owner registers");
        let payload = cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("declared attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "a declared field named __pos_0 is not a FieldDecl positional payload, got {payload:?}"
        );
    }

    #[test]
    fn option_some_payload_of_payload_enum_stays_someptr() {
        // `BuiltinEncoder` is a harvested raw_word_owner: the base is
        // `__discriminant` only, the `Utf16Or32` variant carries
        // `Utf16Or32Form`. Named-field projection is SomePtr
        // (`raw_struct_ptr_annotation`); Option::Some.__pos_0 stays
        // SomePtr, the same intern as dest / named / capture / declared
        // return.
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "type_methods::BuiltinEncoder";
        let variant = "type_methods::BuiltinEncoder::Utf16Or32";
        let form = "type_methods::Utf16Or32Form";
        let some = "Option<type_methods::BuiltinEncoder>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            variant.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", form,
            )],
        );
        reg.fields.insert(
            form.to_string(),
            vec![
                ("is32".into(), "bool".into()),
                ("order".into(), "ByteOrder".into()),
                ("bom".into(), "bool".into()),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "__discriminant".into(),
                    offset: 0,
                    size: 1,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            matches!(bk.project_struct_field_type(inner), SomeValue::Ptr(_)),
            "payload-enum named field still projects SomePtr"
        );

        let some_cd = bk
            .getuniqueclassdef_for_struct_root(some)
            .expect("Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "Option::Some.__pos_0 of a raw_word_owner payload enum stays SomePtr, got {payload:?}"
        );
        let dest = bk.by_value_payload_annotation(inner);
        crate::annotator::model::union(&dest, &payload)
            .expect("by_value_payload_annotation must match the positional field cell");
    }

    #[test]
    fn option_some_payload_of_rootscope_stays_someptr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::RootScope";
        let some = "Option<rawproj::RootScope>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("save_point".into(), "usize".into()),
                ("_not_send".into(), "PhantomData<*const ()>".into()),
            ],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "save_point".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let some_cd = bk
            .getuniqueclassdef_for_struct_root(some)
            .expect("Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "PhantomData<*const ()> is not a stored pointer; a raw_word_owner RootScope payload stays SomePtr, got {payload:?}"
        );
        let dest = bk.by_value_payload_annotation(inner);
        crate::annotator::model::union(&dest, &payload)
            .expect("by_value_payload_annotation must match the positional field cell");
    }

    #[test]
    fn closure_capture_of_raw_struct_stays_ptr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::RootScope";
        let owner = "eval::<Impl>::load_attr::closure";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (owner.to_string(), Some(owner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("save_point".into(), "usize".into()),
                ("_not_send".into(), "PhantomData<*const ()>".into()),
            ],
        );
        reg.fields.insert(
            owner.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "save_point".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let cd = bk
            .getuniqueclassdef_for_struct_root(owner)
            .expect("closure env registers");
        let capture = cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("capture attr projected")
            .s_value
            .clone();
        assert!(
            matches!(capture, SomeValue::Ptr(_)),
            "a closure capture of a raw owner stays SomePtr so setattr of the cast value unions, got {capture:?}"
        );
    }

    #[test]
    fn option_some_payload_of_option_raw_ptr_stays_ptr() {
        use crate::front::StructFieldRegistry;
        use crate::front::host_layout::HostLayout;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;
        use majit_charon_reader::ullbc::{TagEncoding, TagLayout};

        let inner = "rawproj::PosixMap";
        let option_root = "Option";
        let some = "Option<Option<rawproj::PosixMap>>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_root);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_root.to_string(), Some(option_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("ptr".into(), "*mut u8".into()),
                ("len".into(), "usize".into()),
            ],
        );
        // Enum-base row: intern would mint Instance(Option) if the payload
        // were promoted. The host layout is the niche-optimized pointer word.
        reg.fields.insert(
            option_root.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "Option<rawproj::PosixMap>",
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "ptr".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Signed,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "len".into(),
                        offset: 8,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let word = crate::layout::target_word_size();
        cc.set_struct_layout(
            option_id,
            crate::call::StructLayout {
                size: word,
                align: word,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: Some(HostLayout {
                    size: word as u64,
                    align: word as u64,
                    variant_field_offsets: vec![vec![], vec![0]],
                    tag: Some(TagLayout {
                        offset: 0,
                        signed: false,
                        bits: (word * 8) as u32,
                        encoding: TagEncoding::Niche {
                            untagged_variant: 1,
                            niche_variants: 0..=0,
                            niche_start: 0,
                        },
                    }),
                }),
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let some_cd = bk
            .getuniqueclassdef_for_struct_root(some)
            .expect("nested Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Instance(_)),
            "Option::Some.__pos_0 of by-value Option<Raw> is the tagged Option shell, got {payload:?}"
        );
        let SomeValue::Instance(inst) = &payload else {
            unreachable!("asserted Instance");
        };
        assert!(
            inst.classdef.is_some(),
            "by-value Option<Raw> payload must carry the Option classdef, got {payload:?}"
        );
    }

    #[test]
    fn tagged_option_of_raw_struct_is_tagged_shell() {
        use crate::front::StructFieldRegistry;
        use crate::front::host_layout::HostLayout;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;
        use majit_charon_reader::ullbc::{TagEncoding, TagLayout};

        let inner = "rawproj::PosixMap";
        let option_root = "Option";
        let option_ty = "Option<rawproj::PosixMap>";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_root);
        let option_inst = option_id.instantiate("<rawproj::PosixMap>");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_root.to_string(), Some(option_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("ptr".into(), "*mut u8".into()),
                ("len".into(), "usize".into()),
            ],
        );
        reg.fields.insert(
            option_root.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{option_root}::Some"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        // Inner is a word-storage ADT; Option of it is the tagged shell.
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "ptr".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Signed,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "len".into(),
                        offset: 8,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let tagged = crate::call::StructLayout {
            size: 24,
            align: 8,
            gckind: GcKind::Raw,
            repr_transparent: false,
            fields: vec![],
            host: Some(HostLayout {
                size: 24,
                align: 8,
                variant_field_offsets: vec![vec![], vec![8]],
                tag: Some(TagLayout {
                    offset: 0,
                    signed: false,
                    bits: 8,
                    encoding: TagEncoding::Direct { tags: vec![0, 1] },
                }),
            }),
            ll_struct: std::cell::RefCell::new(None),
            ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
        };
        cc.set_struct_layout(option_id, tagged.clone());
        cc.set_struct_layout(option_inst, tagged);
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            matches!(bk.project_struct_field_type(inner), SomeValue::Ptr(_)),
            "by-value raw struct stays SomePtr"
        );
        let projected = bk.project_struct_field_type(option_ty);
        let SomeValue::Instance(inst) = &projected else {
            panic!("by-value Option<RawStruct> is the tagged Option shell, got {projected:?}");
        };
        let classdef = inst
            .classdef
            .as_ref()
            .expect("tagged Option must carry a classdef");
        assert_eq!(classdef.borrow().name, option_ty);
        let some_cd = bk
            .getuniqueclassdef_for_struct_root(&format!("{option_root}::Some"))
            .expect("Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "Option::Some.__pos_0 of a by-value raw_word_owner stays SomePtr, got {payload:?}"
        );
    }

    #[test]
    fn tagged_option_of_raw_payload_enum_is_tagged_shell() {
        // Production `Option<MappedObj>`: MappedObj is a payload enum
        // harvested as a raw_word_owner, interned SomePtr at every site.
        // `Option` of that by-value ADT has no null niche, so the Option
        // arm keeps the tagged `Instance(option::Option)` shell whose
        // `__pos_0` is that intern (`model.py` `SomeObject.noneify`).
        use crate::front::StructFieldRegistry;
        use crate::front::host_layout::HostLayout;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;
        use majit_charon_reader::ullbc::{TagEncoding, TagLayout};

        let inner = "mmap::MappedObj";
        let option_root = "Option";
        let option_ty = "Option<mmap::MappedObj>";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_root);
        let option_inst = option_id.instantiate("<mmap::MappedObj>");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_root.to_string(), Some(option_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{inner}::Mapped"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "mmap::PosixMap",
            )],
        );
        reg.fields.insert(
            option_root.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{option_root}::Some"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        // Inner is harvested as a word-storage ADT; Option is not.
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 24,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let tagged = crate::call::StructLayout {
            size: 24,
            align: 8,
            gckind: GcKind::Raw,
            repr_transparent: false,
            fields: vec![],
            host: Some(HostLayout {
                size: 24,
                align: 8,
                variant_field_offsets: vec![vec![], vec![8]],
                tag: Some(TagLayout {
                    offset: 0,
                    signed: false,
                    bits: 8,
                    encoding: TagEncoding::Direct { tags: vec![0, 1] },
                }),
            }),
            ll_struct: std::cell::RefCell::new(None),
            ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
        };
        cc.set_struct_layout(option_id, tagged.clone());
        cc.set_struct_layout(option_inst, tagged);
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            matches!(bk.project_struct_field_type(inner), SomeValue::Ptr(_)),
            "raw payload enum stays SomePtr"
        );
        let projected = bk.project_struct_field_type(option_ty);
        let SomeValue::Instance(inst) = &projected else {
            panic!(
                "by-value Option of a raw payload enum is the tagged Option shell, got {projected:?}"
            );
        };
        let classdef = inst
            .classdef
            .as_ref()
            .expect("tagged Option must carry a classdef");
        assert_eq!(classdef.borrow().name, option_ty);
        let some_cd = bk
            .getuniqueclassdef_for_struct_root(&format!("{option_root}::Some"))
            .expect("Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "Option::Some.__pos_0 of a by-value raw payload enum stays SomePtr, got {payload:?}"
        );
    }

    #[test]
    fn option_of_ref_to_raw_payload_enum_stays_nullable_ptr() {
        // `Option<&MappedObj>` is the null-niche pointer word. The
        // generic Option template may inherit `TagEncoding::Direct`
        // (size 16); that host is not this instantiation's layout.
        use crate::front::StructFieldRegistry;
        use crate::front::host_layout::HostLayout;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};
        use majit_charon_reader::ullbc::{TagEncoding, TagLayout};

        let inner = "mmap::MappedObj";
        let option_root = "Option";
        let option_ty = "Option<&mmap::MappedObj>";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_root);
        let option_inst = option_id.instantiate("<&mmap::MappedObj>");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_root.to_string(), Some(option_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{inner}::Mapped"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                "mmap::PosixMap",
            )],
        );
        reg.fields.insert(
            option_root.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{option_root}::Some"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0",
                format!("&{inner}"),
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 24,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let template_direct = crate::call::StructLayout {
            size: 16,
            align: 8,
            gckind: GcKind::Raw,
            repr_transparent: false,
            fields: vec![],
            host: Some(HostLayout {
                size: 16,
                align: 8,
                variant_field_offsets: vec![vec![], vec![8]],
                tag: Some(TagLayout {
                    offset: 0,
                    signed: false,
                    bits: 8,
                    encoding: TagEncoding::Direct { tags: vec![0, 1] },
                }),
            }),
            ll_struct: std::cell::RefCell::new(None),
            ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
        };
        cc.set_struct_layout(option_id, template_direct.clone());
        cc.set_struct_layout(option_inst, template_direct);
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let projected = bk.project_struct_field_type(option_ty);
        let SomeValue::Ptr(ptr) = projected else {
            panic!("Option<&Raw> must project to the nullable inner Ptr, got {projected:?}");
        };
        let PtrTarget::Struct(st) = &ptr.ll_ptrtype.TO else {
            panic!("SomePtr target must be a Struct");
        };
        assert_eq!(st._gckind, GcKind::Raw);
        assert_eq!(
            st._name.as_str(),
            inner,
            "Option<&Raw> is the nullable Ptr of T, not a tagged Option shell"
        );
        assert!(
            matches!(bk.by_value_payload_annotation(option_ty), SomeValue::Ptr(_)),
            "dest CAST of Option<&Raw> intern's the same SomePtr"
        );
    }

    #[test]
    fn option_shell_without_host_tag_does_not_guess_nullable_ptr() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::PosixMap";
        let option_root = "Option";
        let option_ty = "Option<rawproj::PosixMap>";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_root);
        let option_inst = option_id.instantiate("<rawproj::PosixMap>");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_root.to_string(), Some(option_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("ptr".into(), "*mut u8".into()),
                ("len".into(), "usize".into()),
            ],
        );
        reg.fields.insert(
            option_root.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            format!("{option_root}::Some"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let shell = crate::call::StructLayout {
            size: 16,
            align: 8,
            gckind: GcKind::Raw,
            repr_transparent: false,
            fields: vec![],
            host: None,
            ll_struct: std::cell::RefCell::new(None),
            ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
        };
        cc.set_struct_layout(option_id, shell.clone());
        cc.set_struct_layout(option_inst, shell);
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let projected = bk.project_struct_field_type(option_ty);
        assert!(
            matches!(bk.project_struct_field_type(inner), SomeValue::Ptr(_)),
            "inner raw struct still projects to SomePtr"
        );
        let SomeValue::Instance(inst) = &projected else {
            panic!(
                "by-value Option<Raw> without a host tag is still the tagged Option shell, got {projected:?}"
            );
        };
        assert!(
            inst.classdef.is_some(),
            "tagged Option must carry a classdef, got {projected:?}"
        );
    }

    #[test]
    fn option_of_by_value_raw_word_owner_is_tagged_shell() {
        // `field_row_struct_identity` spells the Option as
        // `option::Option<T>`. T is a harvested raw_word_owner, interned
        // SomePtr; Option of that by-value ADT is not one pointer word
        // (`peel_one_pointer`), so the projection stays the tagged
        // Instance shell (`model.py` `SomeObject.noneify`).
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::PosixMap";
        let option_root = "option::Option";
        let option_ty = "option::Option<rawproj::PosixMap>";
        let some = "option::Option<rawproj::PosixMap>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_root);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_root.to_string(), Some(option_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("ptr".into(), "*mut u8".into()),
                ("len".into(), "usize".into()),
            ],
        );
        reg.fields.insert(
            option_root.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            matches!(bk.project_struct_field_type(inner), SomeValue::Ptr(_)),
            "by-value raw_word_owner stays SomePtr"
        );
        let projected = bk.project_struct_field_type(option_ty);
        let SomeValue::Instance(inst) = &projected else {
            panic!(
                "option::Option of a by-value raw_word_owner is the tagged shell, got {projected:?}"
            );
        };
        assert!(
            inst.classdef.is_some(),
            "tagged option::Option must carry a classdef, got {projected:?}"
        );
        assert!(
            bk.instantiate_annotation(option_ty).is_none(),
            "instantiate of Option of a raw_word_owner is the Instance shell, not the inner Ptr"
        );
        let some_cd = bk
            .getuniqueclassdef_for_struct_root(some)
            .expect("option::Option<T>::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "option::Option<T>::Some.__pos_0 of a raw_word_owner stays SomePtr, got {payload:?}"
        );
    }

    #[test]
    fn option_of_option_of_ref_to_raw_is_tagged_shell() {
        // `bool::then(|| mapped.as_ref())` returns `Option<Option<&T>>`.
        // The inner `Option<&T>` is the null-niche pointer word; the outer
        // Option has no niche left (`model.py` `SomeObject.noneify`) and
        // stays the tagged shell whose `__pos_0` is that pointer.
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let inner = "rawproj::PosixMap";
        let option_root = "option::Option";
        let inner_opt = "option::Option<&rawproj::PosixMap>";
        let outer_opt = "option::Option<option::Option<&rawproj::PosixMap>>";
        let outer_some = "option::Option<option::Option<&rawproj::PosixMap>>::Some";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_root);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_root.to_string(), Some(option_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![
                ("ptr".into(), "*mut u8".into()),
                ("len".into(), "usize".into()),
            ],
        );
        reg.fields.insert(
            option_root.to_string(),
            vec![("__discriminant".into(), "u8".into())],
        );
        reg.fields.insert(
            outer_some.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner_opt,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 16,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        assert!(
            matches!(bk.project_struct_field_type(inner_opt), SomeValue::Ptr(_)),
            "Option<&raw> is the inner niche pointer"
        );
        let projected = bk.project_struct_field_type(outer_opt);
        let SomeValue::Instance(inst) = &projected else {
            panic!("Option of a niche Option<&raw> is the tagged shell, got {projected:?}");
        };
        assert!(
            inst.classdef.is_some(),
            "tagged outer Option must carry a classdef, got {projected:?}"
        );
        let some_cd = bk
            .getuniqueclassdef_for_struct_root(outer_some)
            .expect("outer Option::Some registers");
        let payload = some_cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr projected")
            .s_value
            .clone();
        assert!(
            matches!(payload, SomeValue::Ptr(_)),
            "outer Some.__pos_0 is the inner niche pointer, got {payload:?}"
        );
    }

    #[test]
    fn closure_env_stays_instance_even_when_raw_word_owner() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;

        let owner = "descroperation::try_dispatch_ternary_pow_special::closure#2";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            owner.to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", "&usize",
            )],
        );
        reg.raw_word_owners.insert(owner.to_string());
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "__pos_0".into(),
                    offset: 0,
                    size: 8,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let projected = bk.project_struct_field_type(owner);
        assert!(
            matches!(projected, SomeValue::Instance(_)),
            "a closure env stays SomeInstance so capture getattr peels &usize to r_uint, got {projected:?}"
        );

        let cd = bk
            .getuniqueclassdef_for_struct_root(owner)
            .expect("closure env registers");
        let capture = cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("capture attr projected")
            .s_value
            .clone();
        match capture {
            SomeValue::Integer(i) => assert!(
                i.unsigned,
                "captured &usize must project r_uint, got signed"
            ),
            other => panic!("captured &usize must project SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn fieldless_enum_projects_to_signed_integer() {
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "rawproj::StrategyKind".to_string(),
            vec![("__discriminant".to_string(), "u8".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        match bk.project_struct_field_type("rawproj::StrategyKind") {
            SomeValue::Integer(i) => assert!(
                !i.unsigned,
                "fieldless enum must project Signed, got unsigned"
            ),
            other => panic!("fieldless enum must project SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn projected_field_listdefs_are_keyed_by_attribute_position() {
        // Two structs with the same item spelling keep distinct ListDefs
        // (`Attribute.s_value` / `Bookkeeper.getlistdef` by position).
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "OwnerDeque".to_string(),
            vec![("items".to_string(), "VecDeque<PyObjectRef>".to_string())],
        );
        reg.fields.insert(
            "OwnerArray".to_string(),
            vec![("items".to_string(), "[PyObjectRef; 4]".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        let deque_cd = bk
            .getuniqueclassdef_for_struct_root("OwnerDeque")
            .expect("OwnerDeque registers");
        let array_cd = bk
            .getuniqueclassdef_for_struct_root("OwnerArray")
            .expect("OwnerArray registers");

        let deque_list = match &deque_cd.borrow().attrs.get("items").expect("items").s_value {
            SomeValue::List(l) => l.listdef.clone(),
            other => panic!("OwnerDeque.items must be SomeList, got {other:?}"),
        };
        let array_list = match &array_cd.borrow().attrs.get("items").expect("items").s_value {
            SomeValue::List(l) => l.listdef.clone(),
            other => panic!("OwnerArray.items must be SomeList, got {other:?}"),
        };
        assert!(
            !deque_list.same_as(&array_list),
            "fields on different structs must not share a ListDef"
        );

        deque_list.resize().expect("resize OwnerDeque.items");
        assert!(
            deque_list.listitem_rc().borrow().resized,
            "resized flag lives on the deque field's ListDef"
        );
        assert!(
            !array_list.listitem_rc().borrow().resized,
            "resizing one field must leave the other unchanged"
        );

        let deque_again = bk
            .getuniqueclassdef_for_struct_root("OwnerDeque")
            .expect("OwnerDeque re-lookup");
        let deque_list_again = match &deque_again
            .borrow()
            .attrs
            .get("items")
            .expect("items")
            .s_value
        {
            SomeValue::List(l) => l.listdef.clone(),
            other => panic!("OwnerDeque.items must stay SomeList, got {other:?}"),
        };
        assert!(
            deque_list.same_as(&deque_list_again),
            "two reads of the same field must return the same ListDef"
        );
    }

    #[test]
    fn list_spelling_at_a_position_reuses_getlistdef() {
        // `__cast_instance_intrinsic` of `[T]` re-projects the spelling
        // at an op; identity is `Bookkeeper.getlistdef`, not the item type.
        let bk = bk();
        bk.set_position_key(Some(PositionKey::new(11, 22, 3)));
        let first = bk.project_list_spelling_at_position("[PyObjectRef]");
        let second = bk.project_list_spelling_at_position("[PyObjectRef]");
        let (SomeValue::List(a), SomeValue::List(b)) = (first, second) else {
            panic!("[PyObjectRef] must project to SomeList");
        };
        assert!(
            a.listdef.same_as(&b.listdef),
            "two projections of one list spelling at one position share a ListDef"
        );
        assert!(
            a.listdef.same_as(&bk.getlistdef(None)),
            "the bound ListDef is Bookkeeper.getlistdef of the current position"
        );

        bk.set_position_key(Some(PositionKey::new(11, 22, 4)));
        let other_pos = bk.project_list_spelling_at_position("[PyObjectRef]");
        let SomeValue::List(c) = other_pos else {
            panic!("[PyObjectRef] must project to SomeList at a second position");
        };
        assert!(
            !a.listdef.same_as(&c.listdef),
            "distinct positions keep distinct ListDefs"
        );
        a.listdef.resize().expect("resize first position");
        assert!(
            !c.listdef.listitem_rc().borrow().resized,
            "resizing one position must leave the other unchanged"
        );
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_reprojects_after_late_registry() {
        // Order-independence: a root resolved BEFORE the field registry
        // arrives is registered attrs-empty, then back-filled — at the SAME
        // identity — once the registry is supplied and the lookup re-runs.
        // RPython grows `classdef.attrs` as annotation proceeds; the same
        // `ClassDef` object accrues attributes, never a fresh divergent one.
        use crate::front::StructFieldRegistry;
        let bk = bk();

        // Registry-less lookup: identity-registered, but no fields to
        // project, so `attrs` stays empty.
        let early = bk
            .getuniqueclassdef_for_struct_root("PyFrame")
            .expect("PyFrame registers without a registry");
        assert!(
            bk.classdef_snapshot().iter().any(|c| Rc::ptr_eq(c, &early)),
            "registry-less root is still identity-registered"
        );
        assert!(
            !early.borrow().attrs.contains_key("depth"),
            "no registry -> no projected attrs"
        );

        // Registry arrives late.
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "PyFrame".to_string(),
            vec![
                ("pycode".to_string(), "PyCode".to_string()),
                ("depth".to_string(), "i64".to_string()),
            ],
        );
        reg.fields.insert(
            "PyCode".to_string(),
            vec![("argcount".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        // Re-lookup re-projects onto the SAME ClassDef Rc.
        let late = bk
            .getuniqueclassdef_for_struct_root("PyFrame")
            .expect("PyFrame re-lookup after registry");
        assert!(
            Rc::ptr_eq(&early, &late),
            "late re-projection keeps the original identity"
        );
        {
            let g = late.borrow();
            assert!(
                matches!(
                    g.attrs.get("depth").map(|a| &a.s_value),
                    Some(SomeValue::Integer(_))
                ),
                "depth back-filled after late registry"
            );
            assert!(
                matches!(
                    g.attrs.get("pycode").map(|a| &a.s_value),
                    Some(SomeValue::Instance(_))
                ),
                "pycode back-filled as SomeInstance after late registry"
            );
        }

        // The transitive inner struct discovered on the late pass is
        // registered with its own field projected too.
        let inner = bk
            .getuniqueclassdef_for_struct_root("PyCode")
            .expect("PyCode registers on the late pass");
        assert!(
            inner.borrow().attrs.contains_key("argcount"),
            "inner struct projected on the late pass"
        );
    }

    #[test]
    fn immutablevalue_rint_uchar_keeps_knowntype() {
        use crate::annotator::model::{KnownType, SomeObjectTrait};
        let uchar = crate::rlib::rarithmetic::built_rint("r_uchar", false, 8);
        let s = bk()
            .immutablevalue(&ConstValue::rint(uchar, 5))
            .expect("r_uchar constant annotates");
        match s {
            SomeValue::Integer(si) => {
                assert_eq!(si.knowntype(), KnownType::RInt(uchar));
                assert!(si.unsigned);
                assert!(si.nonneg);
                assert_eq!(
                    si.base.const_box.as_ref().map(|constant| &constant.value),
                    Some(&ConstValue::rint(uchar, 5))
                );
            }
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_rint_signed_constant_nonneg_is_false() {
        let signed = crate::rlib::rarithmetic::built_rint("r_short", true, 16);
        let s = bk()
            .immutablevalue(&ConstValue::rint(signed, 5))
            .expect("signed rint constant annotates");
        match s {
            SomeValue::Integer(si) => {
                assert!(!si.unsigned);
                assert!(!si.nonneg);
            }
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn r_uchar_call_annotates_someinteger_of_that_class() {
        use crate::annotator::model::{KnownType, SomeObjectTrait};
        let uchar = crate::rlib::rarithmetic::built_rint("r_uchar", false, 8);
        let host = crate::rlib::rarithmetic::rint_class_object(uchar);
        let bk = bk();
        let _guard = bk.at_position(None);
        let s_cls = bk
            .immutablevalue(&ConstValue::HostObject(host))
            .expect("r_uchar class annotates");
        let s_arg = bk
            .immutablevalue(&ConstValue::Int(5))
            .expect("int 5 annotates");
        let args = ArgumentsForTranslation::new(vec![Some(s_arg)], None, None);
        let result = s_cls
            .call(&args)
            .expect("r_uchar(5) annotates")
            .expect("non-void");
        match result {
            SomeValue::Integer(si) => {
                assert_eq!(si.knowntype(), KnownType::RInt(uchar));
                assert!(si.unsigned);
                assert!(si.nonneg);
            }
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn r_uint_call_still_annotates_ruint() {
        use crate::annotator::model::{KnownType, SomeObjectTrait};
        let r_uint = crate::flowspace::model::HOST_ENV
            .import_module("rpython.rlib.rarithmetic")
            .expect("rarithmetic")
            .module_get("r_uint")
            .expect("r_uint");
        let bk = bk();
        let _guard = bk.at_position(None);
        let s_cls = bk
            .immutablevalue(&ConstValue::HostObject(r_uint))
            .expect("r_uint class annotates");
        let s_arg = bk
            .immutablevalue(&ConstValue::Int(5))
            .expect("int 5 annotates");
        let args = ArgumentsForTranslation::new(vec![Some(s_arg)], None, None);
        let result = s_cls
            .call(&args)
            .expect("r_uint(5) annotates")
            .expect("non-void");
        match result {
            SomeValue::Integer(si) => {
                assert_eq!(si.knowntype(), KnownType::Ruint);
                assert!(si.unsigned);
                assert!(si.nonneg);
            }
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_long_raises_value_error() {
        let bk = bk();
        let n = malachite_bigint::BigInt::from(1) << 200;
        let err = bk
            .immutablevalue(&ConstValue::Long(n))
            .expect_err("Bookkeeper.immutablevalue long arm");
        assert_eq!(
            err.msg.as_deref(),
            Some(
                "seeing a prebuilt long (value 0x100000000000000000000000000000000000000000000000000)"
            )
        );
    }

    #[test]
    fn immutablevalue_int_sets_nonneg_when_ge_zero() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::Int(3)).unwrap();
        match s {
            SomeValue::Integer(si) => {
                assert!(si.nonneg);
                assert!(si.base.const_box.is_some());
            }
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_int_negative_not_nonneg() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::Int(-1)).unwrap();
        match s {
            SomeValue::Integer(si) => assert!(!si.nonneg),
            other => panic!("expected SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_bool() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::Bool(true)).unwrap();
        assert!(matches!(s, SomeValue::Bool(_)));
    }

    #[test]
    fn immutablevalue_single_char_str_is_somechar() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::byte_str("a")).unwrap();
        assert!(matches!(s, SomeValue::Char(_)));
    }

    #[test]
    fn immutablevalue_multichar_str_is_somestring() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::byte_str("hello")).unwrap();
        assert!(matches!(s, SomeValue::String(_)));
    }

    #[test]
    fn immutablevalue_str_with_nul_clears_no_nul() {
        let bk = bk();
        let with_nul = ConstValue::byte_str("a\x00b");
        let s = bk.immutablevalue(&with_nul).unwrap();
        match s {
            SomeValue::String(st) => assert!(!st.inner.no_nul),
            other => panic!("expected SomeString, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_float_is_somefloat() {
        let bk = bk();
        let s = bk
            .immutablevalue(&ConstValue::Float(1.5_f64.to_bits()))
            .unwrap();
        match s {
            SomeValue::Float(_) => {}
            other => panic!("expected SomeFloat, got {other:?}"),
        }
        let _ = SomeFloat::new();
    }

    #[test]
    fn immutablevalue_none_is_s_none() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::None).unwrap();
        assert!(matches!(s, SomeValue::None_(_)));
    }

    #[test]
    fn immutablevalue_tuple_walks_items() {
        let bk = bk();
        let s = bk
            .immutablevalue(&ConstValue::Tuple(vec![
                ConstValue::Int(1),
                ConstValue::Bool(false),
            ]))
            .unwrap();
        match s {
            SomeValue::Tuple(t) => {
                assert_eq!(t.items.len(), 2);
                assert!(matches!(t.items[0], SomeValue::Integer(_)));
                assert!(matches!(t.items[1], SomeValue::Bool(_)));
            }
            other => panic!("expected SomeTuple, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_list_generalizes_elements() {
        let bk = bk();
        let s = bk
            .immutablevalue(&ConstValue::List(Arc::new(vec![
                ConstValue::Int(1),
                ConstValue::Int(-1),
            ])))
            .unwrap();
        match s {
            SomeValue::List(sl) => {
                // Element type widened from {nonneg Int, signed Int}
                // to generic Int (nonneg=false after merge with -1).
                if let SomeValue::Integer(si) = sl.listdef.s_value() {
                    assert!(!si.nonneg);
                } else {
                    panic!("expected Int listdef s_value");
                }
                assert!(sl.base.const_box.is_some());
            }
            other => panic!("expected SomeList, got {other:?}"),
        }
    }

    #[test]
    fn immutableconstant_list_reuses_same_constant_identity() {
        let bk = bk();
        let key = Constant::new(ConstValue::List(Arc::new(vec![ConstValue::Int(1)])));
        let a = bk.immutableconstant(&key).unwrap();
        let b = bk.immutableconstant(&key).unwrap();
        let (SomeValue::List(a), SomeValue::List(b)) = (a, b) else {
            panic!("expected SomeList");
        };
        assert!(a.listdef.same_as(&b.listdef));
        assert_eq!(a.base.const_box.as_ref().map(|c| c.id), Some(key.id));
        assert_eq!(b.base.const_box.as_ref().map(|c| c.id), Some(key.id));
    }

    #[test]
    fn immutableconstant_list_distinguishes_equal_but_distinct_constants() {
        let bk = bk();
        let a_key = Constant::new(ConstValue::List(Arc::new(vec![ConstValue::Int(1)])));
        let b_key = Constant::new(ConstValue::List(Arc::new(vec![ConstValue::Int(1)])));
        let a = bk.immutableconstant(&a_key).unwrap();
        let b = bk.immutableconstant(&b_key).unwrap();
        let (SomeValue::List(a), SomeValue::List(b)) = (a, b) else {
            panic!("expected SomeList");
        };
        assert!(!a.listdef.same_as(&b.listdef));
        assert_eq!(a.base.const_box.as_ref().map(|c| c.id), Some(a_key.id));
        assert_eq!(b.base.const_box.as_ref().map(|c| c.id), Some(b_key.id));
    }

    /// `bookkeeper.py Bookkeeper.immutablevalue` list arm: `key = Constant(x)`
    /// then `immutable_cache[key]`. Unhashable lists key by `id(x)`
    /// (`uid.py Hashable`), so two wrappers of one list object share a
    /// ListDef; equal contents in distinct allocations do not.
    #[test]
    fn immutablevalue_same_list_object_shares_listdef() {
        let bk = bk();
        let items = Arc::new(vec![ConstValue::Int(1)]);
        let a_key = Constant::new(ConstValue::List(items.clone()));
        let b_key = Constant::new(ConstValue::List(items));
        assert_ne!(a_key.id, b_key.id);
        let a = bk.immutablevalue(&a_key.value).unwrap();
        let b = bk.immutablevalue(&b_key.value).unwrap();
        let (SomeValue::List(a), SomeValue::List(b)) = (a, b) else {
            panic!("expected SomeList");
        };
        assert!(
            a.listdef.same_as(&b.listdef),
            "two Constant wrappers of the same list share one ListDef"
        );

        let c_key = Constant::new(ConstValue::List(Arc::new(vec![ConstValue::Int(1)])));
        let d_key = Constant::new(ConstValue::List(Arc::new(vec![ConstValue::Int(1)])));
        let c = bk.immutablevalue(&c_key.value).unwrap();
        let d = bk.immutablevalue(&d_key.value).unwrap();
        let (SomeValue::List(c), SomeValue::List(d)) = (c, d) else {
            panic!("expected SomeList");
        };
        assert!(
            !c.listdef.same_as(&d.listdef),
            "equal contents in distinct list objects keep distinct ListDefs"
        );
    }

    #[test]
    fn immutableconstant_dict_distinguishes_equal_but_distinct_constants() {
        let bk = bk();
        let mut a_items = IndexMap::new();
        a_items.insert(ConstValue::Int(1), ConstValue::None);
        let mut b_items = IndexMap::new();
        b_items.insert(ConstValue::Int(1), ConstValue::None);
        let a_key = Constant::new(ConstValue::Dict(std::sync::Arc::new(a_items)));
        let b_key = Constant::new(ConstValue::Dict(std::sync::Arc::new(b_items)));
        let a = bk.immutableconstant(&a_key).unwrap();
        let b = bk.immutableconstant(&b_key).unwrap();
        let (SomeValue::Dict(a), SomeValue::Dict(b)) = (a, b) else {
            panic!("expected SomeDict");
        };
        assert_ne!(a.dictdef, b.dictdef);
        assert_eq!(a.base.const_box.as_ref().map(|c| c.id), Some(a_key.id));
        assert_eq!(b.base.const_box.as_ref().map(|c| c.id), Some(b_key.id));
    }

    /// `uid.py Hashable.__init__`: `Constant(x).key` is `id(x)` for an
    /// unhashable dict, so two `Constant` wrappers of the same dict
    /// object share `immutable_cache`.
    #[test]
    fn prebuilt_dict_rewrapped_in_two_constants_shares_one_dictdef() {
        let bk = bk();
        let mut items = IndexMap::new();
        items.insert(ConstValue::Int(1), ConstValue::Int(2));
        let dict = ConstValue::Dict(std::sync::Arc::new(items));
        let a_key = Constant::new(dict.clone());
        let b_key = Constant::new(dict);
        assert_ne!(a_key.id, b_key.id);
        let a = bk.immutableconstant(&a_key).unwrap();
        let b = bk.immutableconstant(&b_key).unwrap();
        let (SomeValue::Dict(a), SomeValue::Dict(b)) = (a, b) else {
            panic!("expected SomeDict");
        };
        assert!(
            a.dictdef.same_as(&b.dictdef),
            "two Constant wrappers of the same dict share one DictDef"
        );
    }

    fn canonical_r_dict_class() -> HostObject {
        crate::flowspace::model::HOST_ENV
            .lookup_builtin("rpython.rlib.objectmodel.r_dict")
            .expect("canonical r_dict class")
    }

    fn canonical_r_ordereddict_class() -> HostObject {
        crate::flowspace::model::HOST_ENV
            .lookup_builtin("rpython.rlib.objectmodel.r_ordereddict")
            .expect("canonical r_ordereddict class")
    }

    fn prebuilt_r_dict(
        key_eq: HostObject,
        key_hash: HostObject,
        pairs: &[(i64, i64)],
    ) -> HostObject {
        prebuilt_r_dict_on(canonical_r_dict_class(), key_eq, key_hash, pairs)
    }

    fn prebuilt_r_dict_on(
        cls: HostObject,
        key_eq: HostObject,
        key_hash: HostObject,
        pairs: &[(i64, i64)],
    ) -> HostObject {
        use crate::flowspace::model::HostObject as HO;
        let key_cls = HO::new_class("rpython.rlib.objectmodel._r_dictkey", vec![]);
        let r_dict = HO::new_instance(cls, vec![]);
        r_dict
            .instance_set("key_eq", ConstValue::HostObject(key_eq))
            .expect("key_eq");
        r_dict
            .instance_set("key_hash", ConstValue::HostObject(key_hash))
            .expect("key_hash");
        let mut inner = IndexMap::new();
        for &(k, v) in pairs {
            let dk = HO::new_instance(key_cls.clone(), vec![]);
            dk.instance_set("dic", ConstValue::HostObject(r_dict.clone()))
                .expect("dic");
            dk.instance_set("key", ConstValue::Int(k)).expect("key");
            dk.instance_set("hash", ConstValue::Int(k)).expect("hash");
            inner.insert(ConstValue::HostObject(dk), ConstValue::Int(v));
        }
        r_dict
            .instance_set("_dict", ConstValue::Dict(std::sync::Arc::new(inner)))
            .expect("_dict");
        r_dict
    }

    /// `bookkeeper.py immutablevalue`: a prebuilt `objectmodel.r_dict`
    /// annotates as SomeDict whose DictDef is `is_r_dict`, records
    /// eq/hash annotations, and is cached by host identity.
    #[test]
    fn immutablevalue_prebuilt_r_dict_is_r_dict_and_cached() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::HostObject;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let key_eq = HostObject::new_user_function(compiled_graph_func(
            "def key_eq(a, b):\n    return a == b\n",
            Vec::new(),
        ));
        let key_hash = HostObject::new_user_function(compiled_graph_func(
            "def key_hash(a):\n    return a\n",
            Vec::new(),
        ));
        let r_dict = prebuilt_r_dict(key_eq.clone(), key_hash.clone(), &[(1, 10), (2, 20)]);
        let s = bk
            .immutablevalue(&ConstValue::HostObject(r_dict.clone()))
            .expect("prebuilt r_dict immutablevalue");
        let SomeValue::Dict(sd) = s else {
            panic!("expected SomeDict, got {s:?}");
        };
        assert!(
            sd.dictdef.custom_eq_hash(),
            "DictDef is_r_dict / custom_eq_hash"
        );
        {
            let key = sd.dictdef.dictkey_rc();
            let kb = key.borrow();
            assert!(
                matches!(kb.s_rdict_eqfn, SomeValue::PBC(_)),
                "eq annotation recorded, got {:?}",
                kb.s_rdict_eqfn
            );
            assert!(
                matches!(kb.s_rdict_hashfn, SomeValue::PBC(_)),
                "hash annotation recorded, got {:?}",
                kb.s_rdict_hashfn
            );
        }
        let s2 = bk
            .immutablevalue(&ConstValue::HostObject(r_dict.clone()))
            .expect("cached r_dict");
        let SomeValue::Dict(sd2) = s2 else {
            panic!("expected SomeDict");
        };
        assert!(
            sd.dictdef.same_as(&sd2.dictdef),
            "same r_dict reuses the cached SomeDict / DictDef"
        );
        let other = prebuilt_r_dict(key_eq, key_hash, &[(1, 10), (2, 20)]);
        let s3 = bk
            .immutablevalue(&ConstValue::HostObject(other))
            .expect("other r_dict");
        let SomeValue::Dict(sd3) = s3 else {
            panic!("expected SomeDict");
        };
        assert!(
            !sd.dictdef.same_as(&sd3.dictdef),
            "equal contents on a distinct r_dict mint a fresh DictDef"
        );
    }

    /// `bookkeeper.py immutablevalue`: `tp is r_ordereddict` selects
    /// `SomeOrderedDict` (`SomeDict = SomeOrderedDict` in `model.py`)
    /// and `issubclass(tp, r_dict)` keeps `is_r_dict`.
    #[test]
    fn immutablevalue_prebuilt_r_ordereddict_selects_ordered_cls() {
        use crate::annotator::model::{SomeObjectTrait, SomeValue};
        use crate::flowspace::model::HostObject;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let key_eq = HostObject::new_user_function(compiled_graph_func(
            "def key_eq(a, b):\n    return a == b\n",
            Vec::new(),
        ));
        let key_hash = HostObject::new_user_function(compiled_graph_func(
            "def key_hash(a):\n    return a\n",
            Vec::new(),
        ));
        let r_dict = prebuilt_r_dict_on(
            canonical_r_ordereddict_class(),
            key_eq,
            key_hash,
            &[(1, 10)],
        );
        let s = bk
            .immutablevalue(&ConstValue::HostObject(r_dict))
            .expect("prebuilt r_ordereddict immutablevalue");
        let SomeValue::Dict(sd) = s else {
            panic!("expected SomeDict, got {s:?}");
        };
        assert!(
            sd.dictdef.custom_eq_hash(),
            "r_ordereddict is a subclass of r_dict"
        );
        assert_eq!(
            sd.knowntype(),
            crate::annotator::model::KnownType::OrderedDict
        );
    }

    /// `bookkeeper.py immutablevalue`: `tp is r_dict` is class identity.
    /// A distinct host class that only shares the qualname is an ordinary
    /// instance, not SomeDict.
    #[test]
    fn immutablevalue_lookalike_r_dict_qualname_is_ordinary_instance() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::HostObject;

        let bk = bk();
        let lookalike = HostObject::new_class("rpython.rlib.objectmodel.r_dict", vec![]);
        let inst = HostObject::new_instance(lookalike, vec![]);
        let s = bk
            .immutablevalue(&ConstValue::HostObject(inst))
            .expect("lookalike r_dict qualname");
        assert!(
            matches!(s, SomeValue::Instance(_)),
            "look-alike r_dict class is SomeInstance, got {s:?}"
        );
    }

    /// `bookkeeper.py immutablevalue`: `is_r_dict = issubclass(tp, r_dict)`
    /// is consulted only after the exact-type gate. A custom subclass
    /// still satisfies `issubclass`, but does not enter the dict arm.
    #[test]
    fn immutablevalue_r_dict_subclass_keeps_issubclass_but_skips_dict_arm() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::HostObject;

        let bk = bk();
        let key_eq = HostObject::new_user_function(compiled_graph_func(
            "def key_eq(a, b):\n    return a == b\n",
            Vec::new(),
        ));
        let key_hash = HostObject::new_user_function(compiled_graph_func(
            "def key_hash(a):\n    return a\n",
            Vec::new(),
        ));
        let subclass = HostObject::new_class("pkg.MyRDict", vec![canonical_r_dict_class()]);
        let r_dict = prebuilt_r_dict_on(subclass, key_eq, key_hash, &[(1, 10)]);
        assert!(
            is_objectmodel_r_dict_instance(&r_dict),
            "issubclass(MyRDict, r_dict)"
        );
        let s = bk.immutablevalue(&ConstValue::HostObject(r_dict));
        assert!(
            !matches!(s, Ok(SomeValue::Dict(_))),
            "subclass of r_dict is not the dict arm, got {s:?}"
        );
    }

    /// `bookkeeper.py immutablevalue`: the dict arm is `tp is dict or
    /// tp is r_dict or tp is OrderedDict or tp is r_ordereddict`.
    /// A subclass of `r_dict` that is not those types is an ordinary
    /// instance.
    #[test]
    fn prebuilt_r_dict_subclass_instance_is_ordinary_instance() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::HostObject;

        let bk = bk();
        let subclass = HostObject::new_class("pkg.MyRDict", vec![canonical_r_dict_class()]);
        let inst = HostObject::new_instance(subclass, vec![]);
        let s = bk.immutablevalue(&ConstValue::HostObject(inst));
        assert!(
            !matches!(s, Ok(SomeValue::Dict(_))),
            "MyRDict subclass of r_dict is not the dict arm, got {s:?}"
        );
    }

    /// `bookkeeper.py immutablevalue`: `while seen_elements != len(x)`
    /// re-reads the live `r_dict._dict` so entries added during
    /// recursive annotation are generalized.
    #[test]
    fn immutablevalue_r_dict_generalizes_entries_added_during_annotation() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::HostObject;
        use std::sync::Arc;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let key_eq = HostObject::new_user_function(compiled_graph_func(
            "def key_eq(a, b):\n    return a == b\n",
            Vec::new(),
        ));
        let key_hash = HostObject::new_user_function(compiled_graph_func(
            "def key_hash(a):\n    return a\n",
            Vec::new(),
        ));
        let r_dict = prebuilt_r_dict(key_eq, key_hash, &[]);
        let key_cls = HostObject::new_class("rpython.rlib.objectmodel._r_dictkey", vec![]);
        let extra_dk = HostObject::new_instance(key_cls.clone(), vec![]);
        extra_dk
            .instance_set("dic", ConstValue::HostObject(r_dict.clone()))
            .expect("dic");
        extra_dk
            .instance_set("key", ConstValue::Int(-5))
            .expect("key");
        extra_dk
            .instance_set("hash", ConstValue::Int(-5))
            .expect("hash");
        let grow_cls = HostObject::new_class("pkg.GrowDict", vec![]);
        let r_dict_for_freeze = r_dict.clone();
        let extra_dk_for_freeze = extra_dk.clone();
        grow_cls.class_set(
            "_freeze_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "pkg.GrowDict._freeze_",
                Arc::new(move |_args| {
                    let inner = r_dict_for_freeze.instance_get("_dict").expect("_dict");
                    let ConstValue::Dict(items) = inner else {
                        return Err("_dict is not a dict".into());
                    };
                    let mut grown = (*items).clone();
                    let first_value = items
                        .values()
                        .next()
                        .cloned()
                        .ok_or_else(|| "empty _dict".to_string())?;
                    grown.insert(
                        ConstValue::HostObject(extra_dk_for_freeze.clone()),
                        first_value,
                    );
                    r_dict_for_freeze
                        .instance_set("_dict", ConstValue::Dict(Arc::new(grown)))
                        .map_err(|err| format!("{err:?}"))?;
                    Ok(ConstValue::Bool(true))
                }),
            )),
        );
        let grow = HostObject::new_instance(grow_cls, vec![]);
        let first_dk = HostObject::new_instance(key_cls, vec![]);
        first_dk
            .instance_set("dic", ConstValue::HostObject(r_dict.clone()))
            .expect("dic");
        first_dk
            .instance_set("key", ConstValue::Int(1))
            .expect("key");
        first_dk
            .instance_set("hash", ConstValue::Int(1))
            .expect("hash");
        let mut inner = IndexMap::new();
        inner.insert(
            ConstValue::HostObject(first_dk),
            ConstValue::Tuple(vec![ConstValue::Int(10), ConstValue::HostObject(grow)]),
        );
        r_dict
            .instance_set("_dict", ConstValue::Dict(Arc::new(inner)))
            .expect("_dict");
        let s = bk
            .immutablevalue(&ConstValue::HostObject(r_dict))
            .expect("growing r_dict immutablevalue");
        let SomeValue::Dict(sd) = s else {
            panic!("expected SomeDict, got {s:?}");
        };
        match sd.dictdef.s_key() {
            SomeValue::Integer(si) => {
                assert!(
                    !si.nonneg,
                    "late key -5 must be generalized so s_key is not nonneg"
                );
            }
            other => panic!("expected integer keys, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_llptr_returns_someptr() {
        use crate::annotator::model::SomeObjectTrait;
        use crate::flowspace::model::{Block, FunctionGraph, Hlvalue, Variable};
        use crate::translator::rtyper::lltypesystem::lltype;
        use std::cell::RefCell;
        use std::rc::Rc;

        let bk = bk();
        let start = Rc::new(RefCell::new(Block::new(vec![])));
        let ret = Variable::new();
        ret.set_concretetype(Some(lltype::LowLevelType::Void));
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "f",
            start,
            Hlvalue::Variable(ret),
        )));
        let ptr = lltype::getfunctionptr(&graph, lltype::_getconcretetype).unwrap();
        let expected_type = lltype::typeOf(&ptr);

        let s = bk
            .immutablevalue(&ConstValue::LLPtr(Box::new(ptr)))
            .expect("LLPtr must route through extregistry SomePtr");

        match s {
            SomeValue::Ptr(p) => {
                assert_eq!(p.ll_ptrtype, expected_type);
                assert!(p.immutable());
                assert!(!p.can_be_none());
                assert!(p.is_constant());
                assert!(matches!(
                    p.base.const_box.as_ref().map(|c| &c.value),
                    Some(ConstValue::LLPtr(_))
                ));
            }
            other => panic!("expected SomePtr, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_class_returns_constant_pbc() {
        // upstream bookkeeper.py — `tp is type` produces
        // `SomeConstantType(x, self)`, a SomePBC subclass with
        // `const = x`. The Rust port emits a Class-kind `SomePBC`
        // with `const_box` set; `SomeConstantType` collapses into the
        // PBC subclass because our PBC doesn't carry a Python-class
        // inheritance shadow.
        use crate::annotator::model::{DescKind, SomeValue};
        use crate::flowspace::model::HostObject;
        let bk = bk();
        let class = HostObject::new_class("Foo", vec![]);
        let s = bk
            .immutablevalue(&ConstValue::HostObject(class))
            .expect("class HostObject must produce SomePBC");
        match s {
            SomeValue::PBC(pbc) => {
                assert_eq!(pbc.descriptions.len(), 1);
                assert_eq!(
                    pbc.descriptions.values().next().unwrap().kind(),
                    DescKind::Class
                );
                assert!(pbc.base.const_box.is_some());
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_user_function_returns_function_pbc() {
        // upstream bookkeeper.py — `callable(x)` falls into
        // `SomePBC([self.getdesc(x)])`. Narrow Rust port emits a
        // Function-kind Desc stub; real FunctionDesc wiring lands
        // when bookkeeper commit 2 ports getdesc.
        use crate::annotator::model::{DescKind, SomeValue};
        use crate::flowspace::model::HostObject;
        let bk = bk();
        let func = HostObject::new_user_function(compiled_graph_func(
            "def f(self):\n    return self\n",
            Vec::new(),
        ));
        let s = bk
            .immutablevalue(&ConstValue::HostObject(func))
            .expect("user-function HostObject must produce SomePBC");
        match s {
            SomeValue::PBC(pbc) => {
                assert_eq!(pbc.descriptions.len(), 1);
                assert_eq!(
                    pbc.descriptions.values().next().unwrap().kind(),
                    DescKind::Function
                );
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_const_function_returns_function_pbc() {
        use crate::annotator::model::{DescKind, SomeValue};
        use crate::flowspace::model::{Constant, GraphFunc};

        let bk = bk();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func = GraphFunc::new("f", globals);
        let s = bk
            .immutablevalue(&ConstValue::Function(Box::new(func)))
            .expect("ConstValue::Function must route to function SomePBC");

        match s {
            SomeValue::PBC(pbc) => {
                assert_eq!(pbc.descriptions.len(), 1);
                assert_eq!(
                    pbc.descriptions.values().next().unwrap().kind(),
                    DescKind::Function
                );
                assert!(pbc.base.const_box.is_some());
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_builtin_callable_returns_somebuiltin() {
        // upstream bookkeeper.py — BUILTIN_ANALYZERS lookup
        // produces SomeBuiltin with methodname
        // `getattr(x, "__module__", "unknown") + "." + x.__name__`.
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::HostObject;
        let bk = bk();
        let bltn = HostObject::new_builtin_callable("sys.getdefaultencoding");
        let s = bk
            .immutablevalue(&ConstValue::HostObject(bltn))
            .expect("builtin HostObject must produce SomeBuiltin");
        let SomeValue::Builtin(sb) = s else {
            panic!("expected SomeBuiltin");
        };
        assert_eq!(sb.methodname.as_deref(), Some("sys.getdefaultencoding"));
    }

    #[test]
    fn immutablevalue_builtin_class_uses_builtin_module_and_name_for_methodname() {
        use crate::annotator::model::SomeValue;
        let bk = bk();
        let int_cls = crate::flowspace::model::HOST_ENV
            .lookup_builtin("int")
            .expect("builtin int class");
        let s = bk
            .immutablevalue(&ConstValue::HostObject(int_cls))
            .expect("builtin class HostObject must produce SomeBuiltin");
        let SomeValue::Builtin(sb) = s else {
            panic!("expected SomeBuiltin");
        };
        assert_eq!(sb.methodname.as_deref(), Some("__builtin__.int"));
    }

    #[test]
    fn immutablevalue_property_returns_someproperty() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::{Constant, GraphFunc, HostObject};

        let bk = bk();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let fget = HostObject::new_user_function(GraphFunc::new("fget", globals));
        let prop = HostObject::new_property("pkg.C.x", Some(fget.clone()), None, None);

        let s = bk
            .immutablevalue(&ConstValue::HostObject(prop))
            .expect("property HostObject must produce SomeProperty");

        match s {
            SomeValue::Property(prop) => assert_eq!(prop.fget, Some(fget)),
            other => panic!("expected SomeProperty, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_bound_method_returns_method_pbc() {
        use crate::annotator::model::{DescKind, SomeValue};
        use crate::flowspace::model::{Constant, GraphFunc, HostObject};

        let bk = bk();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func = HostObject::new_user_function(GraphFunc::new("m", globals));
        let cls = HostObject::new_class("pkg.C", vec![]);
        cls.class_set("m", ConstValue::HostObject(func.clone()));
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        let meth = HostObject::new_bound_method("pkg.C.m", inst, func, "m", cls);

        let s = bk
            .immutablevalue(&ConstValue::HostObject(meth))
            .expect("bound method HostObject must produce SomePBC");

        match s {
            SomeValue::PBC(pbc) => assert_eq!(pbc.get_kind().unwrap(), DescKind::Method),
            other => panic!("expected method SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_dead_weakref_returns_none_classdef() {
        // upstream bookkeeper.py:300-302 — `x1 = x(); if x1 is None:
        // result = SomeWeakRef(None)`.
        use crate::flowspace::model::HostObject;
        let bk = bk();
        let dead = HostObject::new_weakref("weakref.ref", None);
        let s = bk
            .immutablevalue(&ConstValue::HostObject(dead))
            .expect("dead weakref must route to SomeWeakRef");
        match s {
            SomeValue::WeakRef(wr) => assert!(wr.classdef.is_none()),
            other => panic!("expected SomeWeakRef(None), got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_live_weakref_pulls_instance_classdef() {
        // upstream bookkeeper.py — `s1 = immutablevalue(x1);
        // assert isinstance(s1, SomeInstance); result = SomeWeakRef(s1.classdef)`.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::HostObject;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let cls = HostObject::new_class("pkg.Target", vec![]);
        let inst = HostObject::new_instance(cls, vec![]);
        let wref = HostObject::new_weakref("weakref.ref", Some(inst));
        let s = bk
            .immutablevalue(&ConstValue::HostObject(wref))
            .expect("live weakref must route to SomeWeakRef");
        match s {
            SomeValue::WeakRef(wr) => assert!(wr.classdef.is_some()),
            other => panic!("expected SomeWeakRef(Some(classdef)), got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_module_without_freeze_raises() {
        // upstream bookkeeper.py:349 — a raw Module hits the final
        // `raise AnnotatorError("Don't know how to represent %r")`
        // fallthrough because `module.__class__.__module__ ==
        // '__builtin__'` and it lacks `_freeze_`.
        use crate::flowspace::model::HostObject;
        let bk = bk();
        let mod_obj = HostObject::new_module("m");
        let err = bk
            .immutablevalue(&ConstValue::HostObject(mod_obj))
            .expect_err("raw module must raise AnnotatorError");
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("Don't know how to represent")
        );
    }

    #[test]
    fn immutablevalue_module_with_freeze_routes_to_some_pbc() {
        // upstream bookkeeper.py:332-338 — any host with `_freeze_`
        // routes through SomePBC([getdesc(x)]). Upstream first checks
        // `hasattr(x, '_freeze_')` then asserts `x._freeze_() is True`,
        // so the Rust port registers `_freeze_` as a NativeCallable
        // that returns `Bool(true)`.
        use crate::flowspace::model::HostObject;
        use std::sync::Arc;
        let bk = bk();
        let mod_obj = HostObject::new_module("m");
        mod_obj.module_set(
            "_freeze_",
            HostObject::new_native_callable(
                "m._freeze_",
                Arc::new(|_args| Ok(ConstValue::Bool(true))),
            ),
        );
        let s = bk
            .immutablevalue(&ConstValue::HostObject(mod_obj))
            .expect("module with _freeze_ must route to SomePBC");
        assert!(matches!(s, SomeValue::PBC(_)));
    }

    #[test]
    fn immutablevalue_user_class_instance_routes_to_some_instance() {
        // upstream bookkeeper.py:339-345 — user-class instance
        // (non-`_freeze_`, non-builtin class) routes to
        // `SomeInstance(getuniqueclassdef(x.__class__))` with the
        // instance recorded via `classdef.see_instance(x)`.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::HostObject;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let cls = HostObject::new_class("pkg.Holder", vec![]);
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        inst.instance_set("x", ConstValue::Int(42)).unwrap();
        let s = bk
            .immutablevalue(&ConstValue::HostObject(inst.clone()))
            .expect("user-class instance must route to SomeInstance");
        match s {
            SomeValue::Instance(si) => {
                assert!(si.classdef.is_some(), "classdef must be attached");
                // `see_instance` records the instance in classdef.instances_seen.
                let classdef = si.classdef.unwrap();
                assert!(
                    classdef
                        .borrow()
                        .instances_seen
                        .contains(&inst.identity_id())
                );
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_freeze_instance_routes_to_some_pbc() {
        // upstream bookkeeper.py — `hasattr(x, '_freeze_')` +
        // `assert x._freeze_() is True` routes to
        // `SomePBC([getdesc(x)])`. The Rust port registers `_freeze_`
        // as a NativeCallable on the class dict so the descriptor
        // protocol binds `self` and `call_host` executes it.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::HostObject;
        use std::sync::Arc;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let cls = HostObject::new_class("pkg.Frozen", vec![]);
        cls.class_set(
            "_freeze_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "pkg.Frozen._freeze_",
                Arc::new(|_args| Ok(ConstValue::Bool(true))),
            )),
        );
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        let s = bk
            .immutablevalue(&ConstValue::HostObject(inst))
            .expect("_freeze_ instance must route to SomePBC");
        match s {
            SomeValue::PBC(pbc) => {
                assert_eq!(pbc.descriptions.len(), 1);
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn immutablevalue_repr_reuses_frozen_desc_and_union_stays_constant() {
        // bookkeeper.py immutablevalue `_freeze_` arm:
        // `SomePBC([self.getdesc(x)])`. getdesc caches one descriptor
        // per object (`obj_key = Constant(pyobj)`). Repr identity is
        // the carrier's Arc data pointer (`ReprConst`).
        use crate::annotator::model::SomeObjectTrait;
        use crate::translator::rtyper::rmodel::VoidRepr;
        use std::sync::Arc;

        let bk = bk();
        let handle_a: Arc<dyn crate::translator::rtyper::rmodel::Repr> = Arc::new(VoidRepr::new());
        let handle_b: Arc<dyn crate::translator::rtyper::rmodel::Repr> = Arc::new(VoidRepr::new());
        let c1 = ConstValue::Repr(crate::flowspace::model::ReprConst::new(Arc::clone(
            &handle_a,
        )));
        let c1_again = ConstValue::Repr(crate::flowspace::model::ReprConst::new(Arc::clone(
            &handle_a,
        )));
        let c2 = ConstValue::Repr(crate::flowspace::model::ReprConst::new(Arc::clone(
            &handle_b,
        )));

        let s1 = bk.immutablevalue(&c1).expect("repr annotates");
        let s1b = bk.immutablevalue(&c1_again).expect("same repr annotates");
        let s2 = bk.immutablevalue(&c2).expect("other repr annotates");

        let SomeValue::PBC(p1) = &s1 else {
            panic!("expected SomePBC, got {s1:?}");
        };
        let SomeValue::PBC(p1b) = &s1b else {
            panic!("expected SomePBC, got {s1b:?}");
        };
        let SomeValue::PBC(p2) = &s2 else {
            panic!("expected SomePBC, got {s2:?}");
        };
        assert_eq!(p1.descriptions.len(), 1);
        assert_eq!(
            p1.descriptions.keys().next(),
            p1b.descriptions.keys().next(),
            "same repr must reuse one FrozenDesc"
        );
        assert!(p1.is_constant());
        assert_eq!(p1.base.const_box.as_ref().map(|c| &c.value), Some(&c1));

        let merged = union(&s1, &s1b).expect("same-repr PBC union");
        let SomeValue::PBC(merged_pbc) = &merged else {
            panic!("expected SomePBC, got {merged:?}");
        };
        assert_eq!(merged_pbc.descriptions.len(), 1);
        assert!(merged_pbc.is_constant());
        assert_eq!(
            merged_pbc.base.const_box.as_ref().map(|c| &c.value),
            Some(&c1)
        );
        assert_eq!(
            merged_pbc.descriptions.keys().next(),
            p1.descriptions.keys().next()
        );

        assert_ne!(
            p1.descriptions.keys().next(),
            p2.descriptions.keys().next(),
            "different reprs must mint two FrozenDescs"
        );
        let mixed = union(&s1, &s2).expect("distinct-repr PBC union");
        let SomeValue::PBC(mixed_pbc) = mixed else {
            panic!("expected SomePBC, got {mixed:?}");
        };
        assert_eq!(mixed_pbc.descriptions.len(), 2);
        assert!(!mixed_pbc.is_constant());
    }

    fn desc_const(entry: DescEntry) -> ConstValue {
        ConstValue::Desc(crate::flowspace::model::DescConst::new(entry))
    }

    fn function_desc_entry(bk: &Rc<Bookkeeper>, name: &str) -> DescEntry {
        DescEntry::function(Rc::new(RefCell::new(FunctionDesc::new(
            Rc::clone(bk),
            None,
            name,
            Signature::new(vec![], None, None),
            None,
            None,
        ))))
    }

    fn assert_immutablevalue_desc_user_instance(
        bk: &Rc<Bookkeeper>,
        entry: DescEntry,
        classdef_name: &str,
        basedef_name: &str,
    ) {
        use crate::annotator::description::{desc_as_host_instance, desc_host_class};

        let host_class = desc_host_class(&entry);
        let host_inst = desc_as_host_instance(&entry);
        let x = desc_const(entry);
        assert_eq!(x.class_of().as_ref(), Some(&host_class));
        assert!(!Constant::new(x.clone()).foldable());

        let s = bk.immutablevalue(&x).expect("Desc user-instance arm");
        assert!(
            !matches!(s, SomeValue::PBC(_)),
            "not the _freeze_ arm: {s:?}"
        );
        let SomeValue::Instance(si) = &s else {
            panic!("expected SomeInstance, got {s:?}");
        };
        assert_eq!(s.const_(), Some(&x));
        let classdef = si.classdef.as_ref().expect("classdef");
        assert_eq!(classdef.borrow().name, classdef_name);
        assert!(
            classdef
                .borrow()
                .instances_seen
                .contains(&host_inst.identity_id())
        );
        let basedef = classdef
            .borrow()
            .basedef
            .clone()
            .unwrap_or_else(|| panic!("{classdef_name} basedef"));
        assert_eq!(basedef.borrow().name, basedef_name);

        let s2 = bk
            .immutablevalue(&x)
            .expect("second immutablevalue of the same Desc");
        let SomeValue::Instance(si2) = &s2 else {
            panic!("expected SomeInstance, got {s2:?}");
        };
        assert!(Rc::ptr_eq(
            si2.classdef.as_ref().expect("classdef"),
            classdef
        ));
        assert_eq!(classdef.borrow().instances_seen.len(), 1);
    }

    #[test]
    fn immutablevalue_desc_routes_to_some_instance() {
        use crate::annotator::description::{MemoDesc, MethodOfFrozenDesc, desc_host_class};
        use crate::flowspace::model::HostObject;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();

        let function = function_desc_entry(&bk, "a");
        let memo = DescEntry::memo(Rc::new(RefCell::new(MemoDesc::new(
            function_desc_entry(&bk, "memo")
                .as_function()
                .expect("function desc"),
        ))));
        let method = {
            let fd = function
                .as_func_entry()
                .cloned()
                .expect("function FuncDescEntry");
            DescEntry::Method(bk.getmethoddesc(
                &fd,
                crate::annotator::description::ClassDefKey::from_raw(1),
                Some(crate::annotator::description::ClassDefKey::from_raw(2)),
                "m",
                Default::default(),
            ))
        };
        let frozen = DescEntry::Frozen(
            bk.getfrozen(&HostObject::new_module("mod"))
                .expect("FrozenDesc"),
        );
        let method_of_frozen = {
            let fd = function_desc_entry(&bk, "m")
                .as_func_entry()
                .cloned()
                .expect("function FuncDescEntry");
            let frozendesc = bk
                .getfrozen(&HostObject::new_module("frozen-mod"))
                .expect("FrozenDesc");
            DescEntry::MethodOfFrozen(Rc::new(RefCell::new(MethodOfFrozenDesc::new(
                Rc::clone(&bk),
                fd,
                frozendesc,
            ))))
        };
        let class = bk
            .getdesc(&HostObject::new_class("pkg.Holder", vec![]))
            .expect("ClassDesc for pkg.Holder");

        let desc_cls = desc_host_class(&function)
            .class_bases()
            .and_then(|bases| bases.first().cloned())
            .expect("FunctionDesc bases Desc");
        assert_eq!(desc_cls.qualname(), "rpython.annotator.description.Desc");
        assert!(desc_host_class(&function).is_subclass_of(&desc_cls));
        assert!(desc_host_class(&memo).is_subclass_of(&desc_host_class(&function)));

        assert_immutablevalue_desc_user_instance(
            &bk,
            function,
            "rpython.annotator.description.FunctionDesc",
            "rpython.annotator.description.Desc",
        );
        assert_immutablevalue_desc_user_instance(
            &bk,
            memo.clone(),
            "rpython.annotator.description.MemoDesc",
            "rpython.annotator.description.FunctionDesc",
        );
        let memo_s = bk
            .immutablevalue(&desc_const(memo))
            .expect("MemoDesc SomeInstance");
        let SomeValue::Instance(memo_si) = &memo_s else {
            panic!("expected SomeInstance, got {memo_s:?}");
        };
        let memo_function = memo_si
            .classdef
            .as_ref()
            .expect("MemoDesc classdef")
            .borrow()
            .basedef
            .clone()
            .expect("MemoDesc basedef FunctionDesc");
        assert_eq!(
            memo_function
                .borrow()
                .basedef
                .as_ref()
                .expect("FunctionDesc basedef")
                .borrow()
                .name,
            "rpython.annotator.description.Desc"
        );
        assert_immutablevalue_desc_user_instance(
            &bk,
            method,
            "rpython.annotator.description.MethodDesc",
            "rpython.annotator.description.Desc",
        );
        assert_immutablevalue_desc_user_instance(
            &bk,
            frozen,
            "rpython.annotator.description.FrozenDesc",
            "rpython.annotator.description.Desc",
        );
        assert_immutablevalue_desc_user_instance(
            &bk,
            method_of_frozen,
            "rpython.annotator.description.MethodOfFrozenDesc",
            "rpython.annotator.description.Desc",
        );
        assert_immutablevalue_desc_user_instance(
            &bk,
            class,
            "rpython.annotator.classdesc.ClassDesc",
            "rpython.annotator.description.Desc",
        );
    }

    #[test]
    fn getdesc_for_const_desc_is_unexpected_prebuilt_constant() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let x = desc_const(function_desc_entry(&bk, "a"));
        bk.getdesc_for_const(&x)
            .expect_err("unexpected prebuilt constant");
    }

    #[test]
    fn getdesc_for_const_function_routes_to_function_desc() {
        use crate::annotator::model::DescKind;
        use crate::flowspace::model::{Constant, GraphFunc};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let func = GraphFunc::new("f", Constant::new(ConstValue::Dict(Default::default())));
        let x = ConstValue::Function(Box::new(func));
        let entry = bk
            .getdesc_for_const(&x)
            .expect("ConstValue::Function routes to getdesc");
        assert_eq!(entry.kind(), DescKind::Function);
        // Bytecode MAKE_FUNCTION mints a HostObject per code object.
        // A Charon __fn_const must reuse CallRegistry.entry.host_object
        // so the desc is the same one direct calls already use.
    }

    #[test]
    fn getdesc_for_const_function_same_constant_reuses_function_desc() {
        use crate::annotator::model::DescKind;
        use crate::flowspace::model::{Constant, GraphFunc};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let func = GraphFunc::new("f", Constant::new(ConstValue::Dict(Default::default())));
        let x1 = ConstValue::Function(Box::new(func.clone()));
        let x2 = ConstValue::Function(Box::new(func));
        let d1 = bk
            .getdesc_for_const(&x1)
            .expect("first equal Function constant");
        let d2 = bk
            .getdesc_for_const(&x2)
            .expect("second equal Function constant");
        assert_eq!(d1.kind(), DescKind::Function);
        let f1 = d1.as_function().expect("FunctionDesc");
        let f2 = d2.as_function().expect("FunctionDesc");
        assert!(
            Rc::ptr_eq(&f1, &f2),
            "equal Function constants must share one FunctionDesc"
        );
    }

    #[test]
    fn immutablevalue_function_same_constant_reuses_function_desc() {
        use crate::flowspace::model::{Constant, GraphFunc};

        let bk = bk();
        let func = GraphFunc::new("f", Constant::new(ConstValue::Dict(Default::default())));
        let x = ConstValue::Function(Box::new(func));
        let s1 = bk
            .immutablevalue(&x)
            .expect("first immutablevalue of Function constant");
        let s2 = bk
            .immutablevalue(&x)
            .expect("second immutablevalue of Function constant");
        match (s1, s2) {
            (SomeValue::PBC(a), SomeValue::PBC(b)) => {
                let d1 = a
                    .descriptions
                    .values()
                    .next()
                    .expect("first SomePBC desc")
                    .as_function()
                    .expect("FunctionDesc");
                let d2 = b
                    .descriptions
                    .values()
                    .next()
                    .expect("second SomePBC desc")
                    .as_function()
                    .expect("FunctionDesc");
                assert!(
                    Rc::ptr_eq(&d1, &d2),
                    "immutablevalue twice on the same Function constant must share one FunctionDesc"
                );
            }
            other => panic!("expected two SomePBCs, got {other:?}"),
        }
    }

    #[test]
    fn getdesc_for_const_different_functions_get_different_descs() {
        use crate::flowspace::model::{Constant, GraphFunc};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        // Distinct GraphFunc::new allocations even with the same name:
        // identity is GraphFunc.id, not the function name.
        let x1 = ConstValue::Function(Box::new(GraphFunc::new("f", globals.clone())));
        let x2 = ConstValue::Function(Box::new(GraphFunc::new("f", globals)));
        let d1 = bk.getdesc_for_const(&x1).expect("first function");
        let d2 = bk.getdesc_for_const(&x2).expect("second function");
        let f1 = d1.as_function().expect("FunctionDesc");
        let f2 = d2.as_function().expect("FunctionDesc");
        assert!(
            !Rc::ptr_eq(&f1, &f2),
            "different GraphFunc objects must get different FunctionDescs"
        );
    }

    #[test]
    fn intern_mut_ref_cell_is_not_payload_subclass() {
        use crate::annotator::model::{SomeInstance, union};

        let bk = bk();
        let cell = bk.intern_class_by_qualname("MutRef<error::PyError>");
        assert_eq!(cell.qualname(), "MutRef<error::PyError>");
        assert!(
            cell.class_bases()
                .map(|bases| bases.is_empty())
                .unwrap_or(true),
            "MutRef must not subclass the payload"
        );
        let payload = bk.intern_class_by_qualname("pyre_interpreter::error::PyError");
        assert_ne!(cell, payload);
        let s_cell = SomeValue::Instance(SomeInstance::new(
            Some(bk.getuniqueclassdef(&cell).expect("cell classdef")),
            false,
            Default::default(),
        ));
        let s_payload = SomeValue::Instance(SomeInstance::new(
            Some(bk.getuniqueclassdef(&payload).expect("payload classdef")),
            false,
            Default::default(),
        ));
        let err = union(&s_cell, &s_payload).expect_err("interned MutRef<T> ∪ T");
        assert!(
            err.msg
                .contains("cannot unify instances with no common base class"),
            "union error: {}",
            err.msg
        );
    }

    #[test]
    fn fn_pbc_setattr_on_instance_unions_descs() {
        use crate::annotator::classdesc::{ClassDef, ClassDesc};
        use crate::annotator::model::{DescKind, SomePBC};
        use crate::flowspace::model::HostObject;

        let bk = bk();
        let pyobj = HostObject::new_class("FnPbcHolder", vec![]);
        let desc = Rc::new(RefCell::new(ClassDesc::new_shell(
            &bk,
            pyobj,
            "FnPbcHolder".into(),
        )));
        let cd = ClassDef::new(&bk, &desc);
        let f = function_desc_entry(&bk, "app_profile_call");
        let g = function_desc_entry(&bk, "lsprof_call");
        assert!(matches!(
            cd.borrow().attrs.get("profilefunc").map(|a| &a.s_value),
            None | Some(SomeValue::Impossible)
        ));
        ClassDef::generalize_attr(
            &cd,
            "profilefunc",
            Some(SomeValue::PBC(SomePBC::new(vec![f.clone()], false))),
        )
        .expect("setattr SomePBC(f)");
        ClassDef::generalize_attr(&cd, "profilefunc", Some(s_none())).expect("setattr s_None");
        ClassDef::generalize_attr(
            &cd,
            "profilefunc",
            Some(SomeValue::PBC(SomePBC::new(vec![g.clone()], false))),
        )
        .expect("setattr SomePBC(g)");
        let cd_borrow = cd.borrow();
        let slot = cd_borrow.attrs.get("profilefunc").expect("profilefunc");
        let SomeValue::PBC(pbc) = &slot.s_value else {
            panic!("expected SomePBC, got {:?}", slot.s_value);
        };
        assert!(pbc.can_be_none, "None ∪ PBC noneifies");
        assert_eq!(pbc.descriptions.len(), 2);
        assert!(
            pbc.descriptions
                .values()
                .all(|d| d.kind() == DescKind::Function)
        );
        assert!(pbc.descriptions.contains_key(&f.desc_key()));
        assert!(pbc.descriptions.contains_key(&g.desc_key()));
    }

    #[test]
    fn fn_pbc_simple_call_is_pbc_call() {
        use crate::annotator::argument::ArgumentsForTranslation;
        use crate::annotator::description::GraphCacheKey;
        use crate::annotator::model::{SomeInteger, SomePBC};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let sig = Signature::new(vec!["x".to_string()], None, None);
        let fd_f = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            None,
            "app_profile_call",
            sig.clone(),
            None,
            None,
        )));
        let fd_g = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            None,
            "lsprof_call",
            sig,
            None,
            None,
        )));
        for (desc, name) in [
            (&fd_f, "app_profile_call_graph"),
            (&fd_g, "lsprof_call_graph"),
        ] {
            desc.borrow().cache.borrow_mut().insert(
                GraphCacheKey::None,
                crate::translator::rtyper::rpbc::tests::make_pygraph(name),
            );
        }
        let args = ArgumentsForTranslation::new(
            vec![Some(SomeValue::Integer(SomeInteger::default()))],
            None,
            None,
        );
        FunctionDesc::consider_call_site(
            &[fd_f.clone(), fd_g.clone()],
            &args,
            &SomeValue::Impossible,
            None,
        )
        .expect("consider_call_site");
        let s_pbc = SomeValue::PBC(SomePBC::new(
            vec![
                DescEntry::function(fd_f.clone()),
                DescEntry::function(fd_g.clone()),
            ],
            true,
        ));
        bk.emulate_pbc_call(
            crate::annotator::bookkeeper::EmulatedPbcCallKey::Text("fn_pbc_simple_call".into()),
            &s_pbc,
            &[SomeValue::Integer(SomeInteger::default())],
            &[],
            None,
        )
        .expect("emulate_pbc_call / FunctionDesc.pycall");
        bk.compute_at_fixpoint()
            .expect("compute_at_fixpoint consider_call_site");
        assert!(
            fd_f.borrow()
                .base
                .getcallfamily()
                .unwrap()
                .borrow()
                .total_calltable_size
                > 0,
            "consider_call_site grows total_calltable_size"
        );
    }

    #[test]
    fn someptr_functype_union_pbc_is_union_error() {
        use crate::annotator::model::SomePBC;

        let bk = bk();
        let s_ptr = raw_fn_ptr_somevalue();
        let s_pbc = SomeValue::PBC(SomePBC::new(vec![function_desc_entry(&bk, "f")], false));
        union(&s_ptr, &s_pbc).expect_err("SomePtr ∪ SomePBC is UnionError");
        s_ptr.noneify().expect_err("SomePtr.noneify is UnionError");
    }

    #[test]
    fn const_value_desc_class_of_is_host_class() {
        use crate::annotator::description::desc_host_class;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let entry = function_desc_entry(&bk, "a");
        let x = desc_const(entry.clone());
        assert_eq!(x.class_of().as_ref(), Some(&desc_host_class(&entry)));
        assert!(!Constant::new(x).foldable());
    }

    #[test]
    fn immutablevalue_freeze_returning_false_raises_annotator_error() {
        // upstream bookkeeper.py `assert x._freeze_() is True` —
        // a `_freeze_` returning False triggers AssertionError. The
        // Rust port surfaces this as an `AnnotatorError`.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::HostObject;
        use std::sync::Arc;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let cls = HostObject::new_class("pkg.NotFrozen", vec![]);
        cls.class_set(
            "_freeze_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "pkg.NotFrozen._freeze_",
                Arc::new(|_args| Ok(ConstValue::Bool(false))),
            )),
        );
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        let err = bk
            .immutablevalue(&ConstValue::HostObject(inst))
            .expect_err("_freeze_ returning False must raise");
        assert!(
            err.msg
                .unwrap_or_default()
                .contains("_freeze_() must return True")
        );
    }

    #[test]
    fn immutablevalue_non_callable_freeze_raises_annotator_error() {
        // upstream bookkeeper.py performs `x._freeze_()`;
        // if `_freeze_` exists but is not callable, Python raises
        // `TypeError`. The Rust port surfaces that as an AnnotatorError.
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::HostObject;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let cls = HostObject::new_class("pkg.BadFrozen", vec![]);
        cls.class_set("_freeze_", ConstValue::Bool(true));
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        let err = bk
            .immutablevalue(&ConstValue::HostObject(inst))
            .expect_err("non-callable _freeze_ must raise");
        assert!(err.msg.unwrap_or_default().contains("_freeze_ exists on"));
    }

    #[test]
    fn immutablevalue_runs_cleanup_on_instance() {
        // upstream bookkeeper.py:341-342:
        //     if hasattr(x, '_cleanup_'): x._cleanup_()
        // The Rust port invokes `_cleanup_` for side effects. We verify
        // the call happens via an AtomicBool (HostCallableFn requires
        // `Send + Sync`, so a plain `Cell` is not shareable into the
        // closure).
        use crate::annotator::annrpython::RPythonAnnotator;
        use crate::flowspace::model::HostObject;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let cls = HostObject::new_class("pkg.Cleaned", vec![]);
        let called = Arc::new(AtomicBool::new(false));
        let called_cl = called.clone();
        cls.class_set(
            "_cleanup_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "pkg.Cleaned._cleanup_",
                Arc::new(move |_args| {
                    called_cl.store(true, Ordering::SeqCst);
                    Ok(ConstValue::None)
                }),
            )),
        );
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        let _ = bk
            .immutablevalue(&ConstValue::HostObject(inst))
            .expect("instance with _cleanup_ must not fail");
        assert!(
            called.load(Ordering::SeqCst),
            "_cleanup_ must have been invoked"
        );
    }

    #[test]
    fn getdesc_bound_method_of_frozen_instance_runs_cleanup_and_returns_method_of_frozen() {
        use crate::annotator::model::DescKind;
        use crate::flowspace::model::{Constant, GraphFunc, HostObject};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func = HostObject::new_user_function(GraphFunc::new("m", globals));
        let cls = HostObject::new_class("pkg.Frozen", vec![]);
        cls.class_set("m", ConstValue::HostObject(func.clone()));
        let cleaned = Arc::new(AtomicBool::new(false));
        let cleaned_cl = cleaned.clone();
        cls.class_set(
            "_cleanup_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "pkg.Frozen._cleanup_",
                Arc::new(move |_args| {
                    cleaned_cl.store(true, Ordering::SeqCst);
                    Ok(ConstValue::None)
                }),
            )),
        );
        cls.class_set(
            "_freeze_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "pkg.Frozen._freeze_",
                Arc::new(|_args| Ok(ConstValue::Bool(true))),
            )),
        );
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        let meth = HostObject::new_bound_method("pkg.Frozen.m", inst, func, "m", cls);

        let entry = bk.getdesc(&meth).expect("frozen bound method desc");

        assert_eq!(entry.kind(), DescKind::MethodOfFrozen);
        assert!(
            cleaned.load(Ordering::SeqCst),
            "_cleanup_ must run before frozen bound-method classification"
        );
    }

    #[test]
    fn getdesc_bound_method_freeze_returning_false_raises() {
        use crate::flowspace::model::{Constant, GraphFunc, HostObject};
        use std::sync::Arc;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let globals = Constant::new(ConstValue::Dict(Default::default()));
        let func = HostObject::new_user_function(GraphFunc::new("m", globals));
        let cls = HostObject::new_class("pkg.NotFrozen", vec![]);
        cls.class_set("m", ConstValue::HostObject(func.clone()));
        cls.class_set(
            "_freeze_",
            ConstValue::HostObject(HostObject::new_native_callable(
                "pkg.NotFrozen._freeze_",
                Arc::new(|_args| Ok(ConstValue::Bool(false))),
            )),
        );
        let inst = HostObject::new_instance(cls.clone(), vec![]);
        let meth = HostObject::new_bound_method("pkg.NotFrozen.m", inst, func, "m", cls);

        let err = bk
            .getdesc(&meth)
            .expect_err("_freeze_ returning False must raise");

        assert!(
            err.msg
                .unwrap_or_default()
                .contains("_freeze_() must return True")
        );
    }

    #[test]
    fn newlist_creates_somelist_and_generalizes() {
        // Two SomeInteger variants so the `Int ∪ Int` pair-union
        // widens them (signed `∪` nonneg → signed).
        let bk = bk();
        let s_nonneg = SomeValue::Integer(SomeInteger::new(true, false));
        let s_signed = SomeValue::Integer(SomeInteger::new(false, false));
        let out = bk.newlist(&[s_nonneg, s_signed], None).unwrap();
        // Element type is now signed Int (widened from nonneg).
        if let SomeValue::Integer(si) = out.listdef.s_value() {
            assert!(!si.nonneg);
        } else {
            panic!("expected SomeInteger listdef element");
        }
    }

    #[test]
    fn newdict_creates_someordicteddict_equivalent() {
        let bk = bk();
        let out = bk.newdict();
        // Fresh-position newdict without subsequent generalize_key /
        // generalize_value carries Impossible for both.
        assert!(matches!(out.dictdef.s_key(), SomeValue::Impossible));
        assert!(matches!(out.dictdef.s_value(), SomeValue::Impossible));
    }

    #[test]
    fn getlistdef_caches_on_same_position() {
        let bk = bk();
        bk.set_position_key(Some(PositionKey::new(1, 2, 0)));
        let ld1 = bk.getlistdef(None);
        let ld2 = bk.getlistdef(None);
        assert!(ld1.same_as(&ld2));
    }

    #[test]
    fn getdictdef_caches_on_same_position() {
        let bk = bk();
        bk.set_position_key(Some(PositionKey::new(3, 4, 0)));
        let dd1 = bk.getdictdef(false, false, false);
        let dd2 = bk.getdictdef(false, false, false);
        assert!(dd1.same_as(&dd2));
    }

    #[test]
    fn getlistdef_caches_under_none_position() {
        // upstream bookkeeper.py:180 indexes `self.listdefs[self.
        // position_key]` — when position_key is `None`, both calls
        // land on the same dict entry. Rust port mirrors this by
        // using `Option<PositionKey>` as the cache key; two `getlist
        // def` calls outside a reflow frame must share the same
        // ListDef.
        let bk = bk();
        assert_eq!(bk.current_position_key(), None);
        let ld1 = bk.getlistdef(None);
        let ld2 = bk.getlistdef(None);
        assert!(ld1.same_as(&ld2));
    }

    #[test]
    fn getdictdef_caches_under_none_position() {
        let bk = bk();
        assert_eq!(bk.current_position_key(), None);
        let dd1 = bk.getdictdef(false, false, false);
        let dd2 = bk.getdictdef(false, false, false);
        assert!(dd1.same_as(&dd2));
    }

    #[test]
    fn unicode_through_const_unistr() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::uni_str("abc")).unwrap();
        match s {
            SomeValue::UnicodeString(st) => assert!(st.inner.no_nul),
            other => panic!("expected SomeUnicodeString, got {other:?}"),
        }
    }

    #[test]
    fn char_has_no_nul() {
        let bk = bk();
        let s = bk.immutablevalue(&ConstValue::byte_str("x")).unwrap();
        match s {
            SomeValue::Char(_) => {
                let c = SomeChar::new(true);
                assert!(c.inner.no_nul);
            }
            other => panic!("expected SomeChar, got {other:?}"),
        }
    }

    // classdesc: descs / classdefs / getdesc

    #[test]
    fn getdesc_for_user_function_returns_function_entry() {
        let bk = bk();
        let gf = GraphFunc::new("f", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let entry = bk.getdesc(&host).unwrap();
        assert!(matches!(entry, DescEntry::Func(_)));
        let fd = entry.as_function().unwrap();
        assert_eq!(fd.borrow().name, "f");
    }

    #[test]
    fn getdesc_caches_same_pyobj() {
        // Two getdesc calls with the same HostObject return the same
        // Rc (identity equal).
        let bk = bk();
        let gf = GraphFunc::new("g", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let a = bk.getdesc(&host).unwrap();
        let b = bk.getdesc(&host).unwrap();
        assert_eq!(a, b);
        // Same underlying FunctionDesc Rc — pointer-identity.
        let a_fd = a.as_function().unwrap();
        let b_fd = b.as_function().unwrap();
        assert!(Rc::ptr_eq(&a_fd, &b_fd));
    }

    #[test]
    fn getdesc_for_class_returns_class_entry_shell() {
        let bk = bk();
        let cls = HostObject::new_class("pkg.Foo", vec![]);
        let entry = bk.getdesc(&cls).unwrap();
        assert!(matches!(entry, DescEntry::Class(_)));
        let cd = entry.as_class().unwrap();
        assert_eq!(cd.borrow().name, "pkg.Foo");
    }

    #[test]
    fn unit_variant_prebuilt_instance_is_of_interned_class() {
        // The prebuilt instance's `__class__` is the interned class
        // object (`rclass.py InstanceRepr.convert_const` /
        // `classdesc.py getuniqueclassdef`). getuniqueclassdef of that
        // class has the Continue → StepResult<*mut PyObject> →
        // StepResult chain.
        use crate::annotator::classdesc::ClassDef;
        use crate::front::StructFieldRegistry;
        let step = majit_ir::descr::StructId::from_canonical("pyopcode::StepResult");
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                ("pyopcode::StepResult".to_string(), Some(step)),
                (
                    "pyre_interpreter::pyopcode::StepResult".to_string(),
                    Some(step),
                ),
            ]));
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "pyopcode::StepResult".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "pyopcode::StepResult<*mut PyObject>::Continue".to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        bk.set_struct_fields(Rc::new(reg));
        for root in bk.struct_root_names() {
            let _ = bk.getuniqueclassdef_for_struct_root(&root);
        }
        let dotted = "pyre_interpreter.pyopcode.StepResult<*mut PyObject>.Continue";
        let interned = bk.intern_enum_variant_host(
            "pyre_interpreter::pyopcode::StepResult<*mut PyObject>",
            "Continue",
        );
        let instance = bk
            .intern_unit_variant_prebuilt_instance(dotted, Some(0))
            .expect("unit-variant prebuilt instance");
        let cls = instance.class_of().expect("instance class");
        assert_eq!(cls, interned);
        let cd = bk
            .getuniqueclassdef(&cls)
            .expect("getuniqueclassdef of the interned class");
        let mro: Vec<String> = ClassDef::getmro(&cd)
            .into_iter()
            .map(|c| c.borrow().name.clone())
            .collect();
        assert!(
            mro.iter().any(|n| n.contains("Continue")),
            "MRO must include Continue, got {mro:?}"
        );
        assert!(
            mro.iter().any(|n| n.contains("StepResult<*mut PyObject>")),
            "MRO must include StepResult<*mut PyObject>, got {mro:?}"
        );
        let short = bk
            .getuniqueclassdef_for_struct_root("pyopcode::StepResult")
            .expect("field class");
        assert!(
            cd.borrow().issubclass(&short),
            "Continue must subclass StepResult, MRO {mro:?}"
        );
        assert!(
            mro.iter().any(|n| {
                let leaf = n.rsplit("::").next().unwrap_or(n);
                leaf == "StepResult"
            }),
            "MRO must include StepResult, got {mro:?}"
        );
    }

    #[test]
    fn getdesc_for_instance_returns_frozen_entry() {
        let bk = bk();
        let cls = HostObject::new_class("pkg.Foo", vec![]);
        let inst = HostObject::new_instance(cls, vec![]);
        let entry = bk.getdesc(&inst).unwrap();
        assert!(matches!(entry, DescEntry::Frozen(_)));
    }

    #[test]
    fn getdesc_for_builtin_callable_returns_frozen_entry() {
        // bookkeeper.py treats builtin callables as frozen PBCs via
        // the _freeze_ fallback.
        let bk = bk();
        let obj = HostObject::new_builtin_callable("len");
        let entry = bk.getdesc(&obj).unwrap();
        assert!(matches!(entry, DescEntry::Frozen(_)));
    }

    #[test]
    fn getmethoddesc_caches_identity() {
        // Two calls with the same funcdesc/classdefs/name/flags
        // return the same MethodDesc Rc.
        let bk = bk();
        let gf = GraphFunc::new("m", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let fd = bk.getdesc(&host).unwrap().as_func_entry().cloned().unwrap();
        let origin = crate::annotator::description::ClassDefKey::from_raw(1);
        let self_def = Some(crate::annotator::description::ClassDefKey::from_raw(2));
        let flags = std::collections::BTreeMap::new();
        let a = bk.getmethoddesc(&fd, origin, self_def, "m", flags.clone());
        let b = bk.getmethoddesc(&fd, origin, self_def, "m", flags.clone());
        assert!(Rc::ptr_eq(&a, &b));
    }

    /// `getmethoddesc_for_attribute` mirrors the regular-method branch
    /// of `bookkeeper.py getdesc`: walks the receiver classdef's
    /// MRO read-only, picks the first Method PBC, and routes through
    /// `getmethoddesc` so the upstream `methoddescs` cache is primed.
    /// Missing attribute → `None`.
    #[test]
    fn getmethoddesc_for_attribute_walks_mro_and_primes_cache() {
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::{SomePBC, SomeValue};

        let bk = bk();
        let pyobj = HostObject::new_class("PyFrame", vec![]);
        let desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, pyobj, "PyFrame".into()),
        ));
        let classdef = crate::annotator::classdesc::ClassDef::new(&bk, &desc);
        let classdef_key = crate::annotator::description::ClassDefKey::from_classdef(&classdef);

        // Mint a MethodDesc via getmethoddesc and seed the attrs.
        let gf = GraphFunc::new("push", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let fd = bk.getdesc(&host).unwrap().as_func_entry().cloned().unwrap();
        let md = bk.getmethoddesc(
            &fd,
            classdef_key,
            Some(classdef_key),
            "push",
            std::collections::BTreeMap::new(),
        );
        let pbc = SomePBC::new([DescEntry::Method(md.clone())], false);
        let mut attr = Attribute::new("push");
        attr.s_value = SomeValue::PBC(pbc);
        classdef.borrow_mut().attrs.insert("push".into(), attr);

        // Idempotent on cache hit: returns the cached MethodDesc rc.
        let results = bk.getmethoddesc_for_attribute(&classdef, "push");
        assert_eq!(results.len(), 1, "expected single Method PBC under push");
        assert!(Rc::ptr_eq(&results[0], &md));

        // Missing attribute → empty Vec.
        assert!(
            bk.getmethoddesc_for_attribute(&classdef, "absent")
                .is_empty()
        );
    }

    /// `bookkeeper.py` getdesc bound-method branch and
    /// `description.py MethodDesc.bind_self` rebind the descriptor
    /// to the receiver classdef.  Walking from a subclass receiver
    /// must produce a MethodDesc whose `selfclassdef` is the receiver
    /// classdef key, even when the attr stores an unbound entry on a
    /// base class (`selfclassdef = None`).  `originclassdef` stays the
    /// base — that's where the method body lives.
    #[test]
    fn getmethoddesc_for_attribute_rebinds_unbound_to_receiver() {
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::{SomePBC, SomeValue};

        let bk = bk();

        // Base class carries the unbound MethodDesc in attrs.
        let base_pyobj = HostObject::new_class("Base", vec![]);
        let base_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, base_pyobj, "Base".into()),
        ));
        let base_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &base_desc);
        let base_key = crate::annotator::description::ClassDefKey::from_classdef(&base_classdef);
        bk.register_classdef(base_classdef.clone());

        // Derived class inherits from Base — MRO walks Derived → Base.
        let derived_pyobj =
            HostObject::new_class("Derived", vec![base_desc.borrow().pyobj.clone()]);
        let derived_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, derived_pyobj, "Derived".into()),
        ));
        derived_desc.borrow_mut().basedesc = Some(base_desc.clone());
        let derived_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &derived_desc);
        let derived_key =
            crate::annotator::description::ClassDefKey::from_classdef(&derived_classdef);
        bk.register_classdef(derived_classdef.clone());

        // Seed Base.attrs["m"] with an unbound MethodDesc
        // (selfclassdef = None) so the walker has to perform the bind.
        let gf = GraphFunc::new("m", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let fd = bk.getdesc(&host).unwrap().as_func_entry().cloned().unwrap();
        let unbound = bk.getmethoddesc(&fd, base_key, None, "m", std::collections::BTreeMap::new());
        assert_eq!(unbound.borrow().selfclassdef, None);
        let pbc = SomePBC::new([DescEntry::Method(unbound.clone())], false);
        let mut attr = Attribute::new("m");
        attr.s_value = SomeValue::PBC(pbc);
        base_classdef.borrow_mut().attrs.insert("m".into(), attr);

        // Walking from Derived must return a MethodDesc bound to
        // Derived (upward best-match branch — Derived.issubclass(Base))
        // with originclassdef preserved as Base.
        let results = bk.getmethoddesc_for_attribute(&derived_classdef, "m");
        assert_eq!(results.len(), 1, "expected single filtered MD");
        let bound = &results[0];
        assert_eq!(bound.borrow().originclassdef, base_key);
        assert_eq!(bound.borrow().selfclassdef, Some(derived_key));
        // The unbound carrier is untouched; the bound result is a
        // distinct MethodDesc rc (cache key differs by selfclassdef).
        assert!(!Rc::ptr_eq(bound, &unbound));
    }

    /// `classdesc.py lookup_filter` only rebinds MDs whose
    /// `selfclassdef is None`.  Already-bound MDs (from instance
    /// attribute origin) are appended with their existing
    /// `selfclassdef` preserved.  Walking from a derived receiver
    /// must NOT clobber a MD already bound to its origin classdef.
    #[test]
    fn getmethoddesc_for_attribute_preserves_already_bound_selfclassdef() {
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::{SomePBC, SomeValue};

        let bk = bk();

        let base_pyobj = HostObject::new_class("Base", vec![]);
        let base_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, base_pyobj, "Base".into()),
        ));
        let base_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &base_desc);
        let base_key = crate::annotator::description::ClassDefKey::from_classdef(&base_classdef);

        let derived_pyobj =
            HostObject::new_class("Derived", vec![base_desc.borrow().pyobj.clone()]);
        let derived_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, derived_pyobj, "Derived".into()),
        ));
        derived_desc.borrow_mut().basedesc = Some(base_desc.clone());
        let derived_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &derived_desc);
        let derived_key =
            crate::annotator::description::ClassDefKey::from_classdef(&derived_classdef);

        // Seed Base.attrs["m"] with a MethodDesc already bound to Base
        // (selfclassdef = Some(base_key)) — emulates an instance
        // attribute carrying a pre-bound bound-method object.
        let gf = GraphFunc::new("m", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let fd = bk.getdesc(&host).unwrap().as_func_entry().cloned().unwrap();
        let already_bound = bk.getmethoddesc(
            &fd,
            base_key,
            Some(base_key),
            "m",
            std::collections::BTreeMap::new(),
        );
        assert_eq!(already_bound.borrow().selfclassdef, Some(base_key));
        let pbc = SomePBC::new([DescEntry::Method(already_bound.clone())], false);
        let mut attr = Attribute::new("m");
        attr.s_value = SomeValue::PBC(pbc);
        base_classdef.borrow_mut().attrs.insert("m".into(), attr);

        // Walking from Derived must preserve the existing selfclassdef =
        // Some(base_key) — NOT rebind to Derived.
        let results = bk.getmethoddesc_for_attribute(&derived_classdef, "m");
        assert_eq!(results.len(), 1, "expected single filtered MD");
        let resolved = &results[0];
        assert_eq!(resolved.borrow().originclassdef, base_key);
        assert_eq!(
            resolved.borrow().selfclassdef,
            Some(base_key),
            "already-bound selfclassdef must be preserved, not rebound to receiver",
        );
        assert_ne!(derived_key, base_key, "fixture sanity: keys differ");
    }

    /// `classdesc.py lookup_filter` first branch: when an
    /// unbound MD's `originclassdef` is a strict subclass of the
    /// receiver, the method is kept and bound to `methclassdef`
    /// (NOT `receiver`).  Mirrors the comment:
    ///   "bind the method by giving it a selfclassdef.  Use the
    ///    more precise subclass that it's coming from."
    #[test]
    fn getmethoddesc_for_attribute_subclass_origin_binds_to_methclassdef() {
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::{SomePBC, SomeValue};

        let bk = bk();

        let base_pyobj = HostObject::new_class("Base", vec![]);
        let base_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, base_pyobj, "Base".into()),
        ));
        let base_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &base_desc);
        let base_key = crate::annotator::description::ClassDefKey::from_classdef(&base_classdef);
        bk.register_classdef(base_classdef.clone());

        let derived_pyobj =
            HostObject::new_class("Derived", vec![base_desc.borrow().pyobj.clone()]);
        let derived_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, derived_pyobj, "Derived".into()),
        ));
        derived_desc.borrow_mut().basedesc = Some(base_desc.clone());
        let derived_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &derived_desc);
        let derived_key =
            crate::annotator::description::ClassDefKey::from_classdef(&derived_classdef);
        bk.register_classdef(derived_classdef.clone());

        // Seed Base.attrs["m"] with an unbound MethodDesc whose
        // originclassdef is Derived (a strict subclass of the
        // receiver Base) — mimics a PBC union carrying a subclass
        // override under a base-class attribute name.
        let gf = GraphFunc::new("m", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let fd = bk.getdesc(&host).unwrap().as_func_entry().cloned().unwrap();
        let subclass_origin = bk.getmethoddesc(
            &fd,
            derived_key,
            None,
            "m",
            std::collections::BTreeMap::new(),
        );
        let pbc = SomePBC::new([DescEntry::Method(subclass_origin.clone())], false);
        let mut attr = Attribute::new("m");
        attr.s_value = SomeValue::PBC(pbc);
        base_classdef.borrow_mut().attrs.insert("m".into(), attr);

        // Walking from Base sees originclassdef = Derived as a strict
        // subclass — bind to Derived (methclassdef), not Base.
        let results = bk.getmethoddesc_for_attribute(&base_classdef, "m");
        assert_eq!(results.len(), 1, "expected single filtered MD");
        let bound = &results[0];
        assert_eq!(bound.borrow().originclassdef, derived_key);
        assert_eq!(
            bound.borrow().selfclassdef,
            Some(derived_key),
            "subclass-origin branch binds to methclassdef (Derived), not receiver (Base)",
        );
        assert_ne!(base_key, derived_key, "fixture sanity");
    }

    /// classdesc.py lookup_filter collects ALL matching descs
    /// into `d`, not just the first.  A PBC with both an already-bound
    /// MD and an unbound upward-match MD must return both entries.
    #[test]
    fn getmethoddesc_for_attribute_collects_multi_desc_pbc() {
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::description::DescEntry;
        use crate::annotator::model::{SomePBC, SomeValue};

        let bk = bk();

        let base_pyobj = HostObject::new_class("Base", vec![]);
        let base_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, base_pyobj, "Base".into()),
        ));
        let base_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &base_desc);
        let base_key = crate::annotator::description::ClassDefKey::from_classdef(&base_classdef);
        bk.register_classdef(base_classdef.clone());

        let derived_pyobj =
            HostObject::new_class("Derived", vec![base_desc.borrow().pyobj.clone()]);
        let derived_desc = Rc::new(RefCell::new(
            crate::annotator::classdesc::ClassDesc::new_shell(&bk, derived_pyobj, "Derived".into()),
        ));
        derived_desc.borrow_mut().basedesc = Some(base_desc.clone());
        let derived_classdef = crate::annotator::classdesc::ClassDef::new(&bk, &derived_desc);
        let derived_key =
            crate::annotator::description::ClassDefKey::from_classdef(&derived_classdef);
        bk.register_classdef(derived_classdef.clone());

        // Two FunctionDescs so the MDs have distinct cache keys.
        let gf1 = GraphFunc::new("m", Constant::new(ConstValue::Dict(Default::default())));
        let host1 = HostObject::new_user_function(gf1);
        let fd1 = bk
            .getdesc(&host1)
            .unwrap()
            .as_func_entry()
            .cloned()
            .unwrap();
        let gf2 = GraphFunc::new("m2", Constant::new(ConstValue::Dict(Default::default())));
        let host2 = HostObject::new_user_function(gf2);
        let fd2 = bk
            .getdesc(&host2)
            .unwrap()
            .as_func_entry()
            .cloned()
            .unwrap();

        // MD1: already-bound to Base (selfclassdef = Some(base_key)).
        let already_bound = bk.getmethoddesc(
            &fd1,
            base_key,
            Some(base_key),
            "m",
            std::collections::BTreeMap::new(),
        );
        // MD2: unbound, originclassdef = Base.
        // Walking from Derived → upward match → bound to Derived.
        let unbound =
            bk.getmethoddesc(&fd2, base_key, None, "m", std::collections::BTreeMap::new());

        let pbc = SomePBC::new(
            [
                DescEntry::Method(already_bound.clone()),
                DescEntry::Method(unbound.clone()),
            ],
            false,
        );
        let mut attr = Attribute::new("m");
        attr.s_value = SomeValue::PBC(pbc);
        base_classdef.borrow_mut().attrs.insert("m".into(), attr);

        // Walking from Derived: already-bound MD preserved +
        // unbound MD bound to Derived as upward best-match = 2 entries.
        let results = bk.getmethoddesc_for_attribute(&derived_classdef, "m");
        assert_eq!(
            results.len(),
            2,
            "multi-desc PBC must collect all matching MDs, not just the first",
        );
        // First entry: already-bound, selfclassdef preserved.
        assert_eq!(results[0].borrow().selfclassdef, Some(base_key));
        // Second entry: upward best-match, bound to receiver (Derived).
        assert_eq!(results[1].borrow().selfclassdef, Some(derived_key));
    }

    #[test]
    fn register_classdef_appends_to_snapshot() {
        let bk = bk();
        let cd_rc = ClassDef::new_standalone("pkg.C", None);
        bk.register_classdef(cd_rc.clone());
        let snap = bk.classdef_snapshot();
        assert_eq!(snap.len(), 1);
        assert!(Rc::ptr_eq(&snap[0], &cd_rc));
    }

    #[test]
    fn descentry_identity_eq() {
        let bk = bk();
        let gf = GraphFunc::new("h", Constant::new(ConstValue::Dict(Default::default())));
        let host = HostObject::new_user_function(gf);
        let a = bk.getdesc(&host).unwrap();
        let b = bk.getdesc(&host).unwrap();
        assert_eq!(a.desc_key(), b.desc_key());
    }

    #[test]
    fn enter_leave_registers_tls() {
        let bk = bk();
        assert!(getbookkeeper().is_none());
        bk.enter(Some(PositionKey::new(1, 1, 0)));
        assert!(getbookkeeper().is_some());
        assert!(bk.position_entered.get());
        assert_eq!(bk.current_position_key(), Some(PositionKey::new(1, 1, 0)));
        bk.leave();
        assert!(getbookkeeper().is_none());
        assert!(!bk.position_entered.get());
        assert!(bk.current_position_key().is_none());
    }

    #[test]
    #[should_panic(expected = "don't call enter() nestedly")]
    fn enter_twice_panics() {
        let bk = bk();
        bk.enter(Some(PositionKey::new(1, 1, 0)));
        // Second enter without leave — matches upstream's `assert not hasattr`.
        bk.enter(Some(PositionKey::new(2, 2, 0)));
    }

    #[test]
    fn at_position_raii_enters_and_leaves() {
        let bk = bk();
        {
            let _guard = bk.at_position(Some(PositionKey::new(3, 4, 0)));
            assert!(bk.position_entered.get());
            assert!(getbookkeeper().is_some());
        }
        assert!(!bk.position_entered.get());
        assert!(getbookkeeper().is_none());
    }

    #[test]
    fn at_position_none_fast_path_skips_when_entered() {
        let bk = bk();
        bk.enter(Some(PositionKey::new(5, 5, 0)));
        {
            // Upstream fast-path: hasattr(self, 'position_key') and pos is None
            let _guard = bk.at_position(None);
            assert!(bk.position_entered.get(), "outer enter stays active");
            // Fast-path does not clobber position.
            assert_eq!(bk.current_position_key(), Some(PositionKey::new(5, 5, 0)));
        }
        // Guard drop must NOT leave because we skipped the enter.
        assert!(bk.position_entered.get());
        bk.leave();
    }

    #[test]
    fn valueoftype_delegates_to_annotationoftype() {
        use crate::annotator::signature::AnnotationSpec;
        let bk = bk();
        let bool_ann = bk.valueoftype(&AnnotationSpec::Bool).unwrap();
        assert!(matches!(bool_ann, SomeValue::Bool(_)));
        let int_ann = bk.valueoftype(&AnnotationSpec::Int).unwrap();
        assert!(matches!(int_ann, SomeValue::Integer(_)));
    }

    #[test]
    fn consider_call_site_routes_lladtmeth_through_immutablevalue_and_prepends_ptr() {
        use crate::annotator::model::SomeLLADTMeth;
        use crate::flowspace::model::{Hlvalue, HostObject, SpaceOperation, Variable};
        use crate::flowspace::pygraph::PyGraph;
        use crate::translator::rtyper::llannotation::lltype_to_annotation;
        use crate::translator::rtyper::lltypesystem::lltype::{FuncType, LowLevelType, Ptr};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let _guard = ann.bookkeeper.at_position(None);

        let gf = compiled_graph_func("def f(self):\n    return self\n", Vec::new());
        let func = HostObject::new_user_function(gf.clone());
        let fd = ann
            .bookkeeper
            .getdesc(&func)
            .unwrap()
            .as_function()
            .unwrap();
        fd.borrow().cache.borrow_mut().insert(
            "".into(),
            Rc::new(PyGraph::new(gf.clone(), gf.code.as_ref().unwrap())),
        );
        let ll_ptrtype = Ptr {
            TO: crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Func(FuncType {
                args: vec![],
                result: LowLevelType::Void,
            }),
        };
        let mut v_callable = Variable::named("adtmeth");
        ann.setbinding(
            &mut v_callable,
            SomeValue::LLADTMeth(SomeLLADTMeth::new(
                crate::translator::rtyper::lltypesystem::lltype::LowLevelPointerType::Ptr(
                    ll_ptrtype.clone(),
                ),
                ConstValue::HostObject(func.clone()),
            )),
        );
        let call_op = SpaceOperation::new(
            "simple_call",
            vec![Hlvalue::Variable(v_callable)],
            Hlvalue::Variable(Variable::named("r")),
        );

        ann.bookkeeper
            .consider_call_site(&call_op, None)
            .expect("SomeLLADTMeth call site must flow through the wrapped function");

        let family = fd.borrow().base.getcallfamily().unwrap();
        let expected_shape =
            build_args_for_op("simple_call", &[Some(lltype_to_annotation(ll_ptrtype))])
                .unwrap()
                .rawshape();
        let family_ref = family.borrow();
        let table = family_ref
            .calltables
            .get(&expected_shape)
            .expect("SomeLLADTMeth must prepend ll_ptrtype to the call args");
        assert_eq!(table.len(), 1);
    }

    #[test]
    fn immutablevalue_free_function_uses_tls() {
        use crate::flowspace::model::ConstValue;
        let bk = bk();
        bk.enter(Some(PositionKey::new(1, 1, 0)));
        let s = immutablevalue(&ConstValue::Bool(true)).unwrap();
        assert!(matches!(s, SomeValue::Bool(_)));
        bk.leave();
    }

    #[test]
    fn annotator_backlink_upgrades_when_alive() {
        // bookkeeper.py — `self.annotator = annotator`. In Rust
        // the backlink is a Weak<RPythonAnnotator>; while the outer
        // `Rc<RPythonAnnotator>` is alive, `bookkeeper.annotator()`
        // must return a live Rc to the same driver.
        use crate::annotator::annrpython::RPythonAnnotator;
        let ann = RPythonAnnotator::new(None, None, None, false);
        let got = ann.bookkeeper.annotator();
        assert!(Rc::ptr_eq(&got, &ann));
    }

    #[test]
    #[should_panic(expected = "Bookkeeper.annotator backlink is absent or dropped")]
    fn annotator_backlink_panics_when_unwired() {
        // A bare Bookkeeper::new() (test-only constructor) leaves the
        // annotator slot empty; any attempt to upgrade panics.
        let bk = Bookkeeper::new();
        let _ = bk.annotator();
    }

    #[test]
    fn compute_at_fixpoint_enters_position_and_clears_emulated() {
        // bookkeeper.py — compute_at_fixpoint wraps the work
        // in `with self.at_position(None)` and clears
        // `emulated_pbc_calls` at the end. Both effects are
        // observable even when the inner loops find no work.
        use crate::annotator::annrpython::RPythonAnnotator;
        let ann = RPythonAnnotator::new(None, None, None, false);
        // Before: no position entered; emulated_pbc_calls starts empty.
        assert!(!ann.bookkeeper.position_entered.get());
        assert!(ann.bookkeeper.emulated_pbc_calls.borrow().is_empty());

        // Run — should not panic, should leave position_entered false
        // (at_position guard exits via Drop).
        ann.bookkeeper
            .compute_at_fixpoint()
            .expect("empty annotator state must not error");
        assert!(!ann.bookkeeper.position_entered.get());
        assert!(ann.bookkeeper.emulated_pbc_calls.borrow().is_empty());
    }

    #[test]
    fn struct_root_pass2_replaces_untyped_force_shell() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        // Production order (lib.rs registration): the FORCE table is
        // populated from ValueType rows BEFORE any classdef exists, so
        // `_init_classdef` seeds `varnames` with the classdef-less
        // `SomeInstance` shell (`valuetype_to_someshell(Ref)`).  Pass-2
        // of `getuniqueclassdef_for_struct_root` must replace that
        // shell with the registry-string projection (`Box<[String]>`
        // -> SomeList), not skip it as already-filled.
        crate::annotator::classdesc::register_struct_fields(
            "CodeObject",
            &[("varnames".to_string(), crate::model::ValueType::Ref(None))],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "PyFrame".to_string(),
            vec![("code".to_string(), "CodeObject".to_string())],
        );
        reg.fields.insert(
            "CodeObject".to_string(),
            vec![("varnames".to_string(), "Box<[String]>".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let _root = bk
            .getuniqueclassdef_for_struct_root("PyFrame")
            .expect("PyFrame registers");
        let cd = bk
            .getuniqueclassdef_for_struct_root("CodeObject")
            .expect("CodeObject registered");
        let g = cd.borrow();
        let varnames = g.attrs.get("varnames").expect("varnames attr present");
        assert!(
            matches!(varnames.s_value, SomeValue::List(_)),
            "varnames must project to SomeList, got {:?}",
            varnames.s_value
        );
    }

    #[test]
    fn raw_owner_boxed_slice_field_is_the_raw_word_pair() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let bk = bk();
        crate::annotator::classdesc::register_struct_fields(
            "CodeObject",
            &[
                ("varnames".to_string(), crate::model::ValueType::Ref(None)),
                ("localspluskinds".to_string(), crate::model::ValueType::Int),
            ],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "PyFrame".to_string(),
            vec![("code".to_string(), "CodeObject".to_string())],
        );
        reg.fields.insert(
            "CodeObject".to_string(),
            vec![
                ("varnames".to_string(), "Box<[String]>".to_string()),
                ("localspluskinds".to_string(), "Box<[u8]>".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));
        bk.set_raw_alloc_flavor_structs(["CodeObject".to_string()].into_iter().collect());
        let _root = bk
            .getuniqueclassdef_for_struct_root("PyFrame")
            .expect("PyFrame registers");
        let cd = bk
            .getuniqueclassdef_for_struct_root("CodeObject")
            .expect("CodeObject registered");
        let g = cd.borrow();
        let layout = crate::fat_ptr_layout::probe();
        let data_idx = layout.word_index(false) as usize;
        let len_idx = layout.word_index(true) as usize;
        let attr = g
            .attrs
            .get("localspluskinds")
            .expect("boxed-slice attr present");
        let SomeValue::Tuple(tuple) = &attr.s_value else {
            panic!(
                "localspluskinds must project to the raw two-word pair, got {:?}",
                attr.s_value
            );
        };
        assert_eq!(tuple.items.len(), 2, "localspluskinds pair is two words");
        let SomeValue::Ptr(ptr) = &tuple.items[data_idx] else {
            panic!(
                "localspluskinds data word is SomePtr, got {:?}",
                tuple.items[data_idx]
            );
        };
        let PtrTarget::Array(array) = &ptr.ll_ptrtype.TO else {
            panic!(
                "localspluskinds data word is Ptr(Array), got {:?}",
                ptr.ll_ptrtype.TO
            );
        };
        assert_eq!(
            array._gckind,
            GcKind::Raw,
            "localspluskinds items array is raw"
        );
        assert!(
            matches!(&tuple.items[len_idx], SomeValue::Integer(i) if i.nonneg),
            "length word is a non-negative Signed"
        );
        let varnames = g.attrs.get("varnames").expect("varnames attr present");
        assert!(
            matches!(varnames.s_value, SomeValue::List(_)),
            "a String item keeps the list projection"
        );
    }

    #[test]
    fn boxed_slice_field_keeps_its_length_word() {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        let got = fat_box_field_lltype("Box<[String]>").expect("Box<[String]> is fat");
        let LowLevelType::Struct(st) = got else {
            panic!("boxed slice must be the two-word value");
        };
        assert_eq!(st._names, vec!["data".to_string(), "len".to_string()]);
        assert!(matches!(st._flds.get("len"), Some(LowLevelType::Signed)));
        assert!(fat_box_field_lltype("Box<CodeObject>").is_none());
        assert!(peel_one_pointer("Box<CodeObject>").is_some());
        assert!(peel_one_pointer("Box<[String]>").is_none());
    }

    #[test]
    fn fat_raw_pointer_field_keeps_its_metadata_word() {
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType};

        let word = crate::layout::target_word_size();
        let spelling = "Option<*mut dyn AsyncActionOps>";
        let fat = fat_dyn_pointer_field_lltype(spelling).expect("unsized raw pointer is two words");
        assert!(peel_one_pointer(spelling).is_none());
        assert!(peel_one_pointer("&dyn Storage").is_none());
        assert!(peel_one_pointer("*const [u8]").is_none());
        assert!(fat_dyn_pointer_field_lltype("*const [u8]").is_some());
        assert!(fat_dyn_pointer_field_lltype("Box<[u8]>").is_none());
        let holder = crate::translator::rtyper::lltypesystem::lltype::Struct::registry_fields(
            "ExecutionContext",
            vec![
                ("check_signal_action".to_string(), fat),
                ("sys_exc_value".to_string(), LowLevelType::Address),
            ],
            GcKind::Gc,
        );
        // Charon `TypeLayout.variant_layouts[0].field_offsets` for a
        // fat pointer then a word field: the trailing field is two words
        // in (`std::mem::offset_of!` of the same layout).
        let llbc_offsets = [0usize, 2 * word];
        let mut computed = Vec::new();
        let mut offset = 0usize;
        for name in &holder._names {
            computed.push(offset);
            let field = holder._flds.get(name).expect("named field");
            offset += match field {
                LowLevelType::Struct(st) => st._names.len() * word,
                _ => word,
            };
        }
        assert_eq!(computed, llbc_offsets);
        assert_eq!(
            computed[1] - computed[0],
            2 * word,
            "later fields must keep the metadata word"
        );
    }

    #[test]
    fn struct_root_pass2_replaces_integer_force_shell_of_raw_ptr_field() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let inner = "rawforce::RawCell";
        let holder = "rawforce::Holder";
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
            ]));
        let bk = bk();
        crate::annotator::classdesc::register_struct_fields(
            holder,
            &[("backend".to_string(), crate::model::ValueType::Int)],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            holder.to_string(),
            vec![("backend".to_string(), format!("*mut {inner}"))],
        );
        reg.fields.insert(
            inner.to_string(),
            vec![("word".to_string(), "i32".to_string())],
        );
        reg.raw_word_owners.insert(inner.to_string());
        bk.set_struct_fields(Rc::new(reg));
        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 4,
                align: 4,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "word".into(),
                    offset: 0,
                    size: 4,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());
        let cd = bk
            .getuniqueclassdef_for_struct_root(holder)
            .expect("Holder registers");
        let g = cd.borrow();
        let slot = g.attrs.get("backend").expect("backend attr present");
        let SomeValue::Ptr(ptr) = &slot.s_value else {
            panic!(
                "*mut raw-storage field must replace the Int FORCE shell with SomePtr, got {:?}",
                slot.s_value
            );
        };
        let PtrTarget::Struct(st) = &ptr.ll_ptrtype.TO else {
            panic!(
                "*mut raw-storage intern is Ptr(Struct), got {:?}",
                ptr.ll_ptrtype.TO
            );
        };
        assert_eq!(st._name.as_str(), inner);
        assert_eq!(st._gckind, GcKind::Raw);
    }

    #[test]
    fn option_of_raw_word_owner_field_is_ptr_of_payload() {
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, PtrTarget};

        let inner = "rawopt::RawCell";
        let option_base = "option::Option";
        let bag = format!("{option_base}<{inner}>");
        let inner_id = majit_ir::descr::StructId::from_canonical(inner);
        let option_id = majit_ir::descr::StructId::from_canonical(option_base);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (inner.to_string(), Some(inner_id)),
                (option_base.to_string(), Some(option_id)),
            ]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            inner.to_string(),
            vec![("word".to_string(), "i32".to_string())],
        );
        reg.fields.insert(
            option_base.to_string(),
            vec![("__discriminant".to_string(), "u8".to_string())],
        );
        reg.fields.insert(
            format!("{option_base}::Some"),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", inner,
            )],
        );
        reg.raw_word_owners.insert(inner.to_string());
        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            inner_id,
            crate::call::StructLayout {
                size: 4,
                align: 4,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "word".into(),
                    offset: 0,
                    size: 4,
                    flag: majit_ir::descr::ArrayFlag::Signed,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        cc.set_struct_layout(
            option_id,
            crate::call::StructLayout {
                size: 1,
                align: 1,
                gckind: GcKind::Raw,
                repr_transparent: false,
                fields: vec![crate::call::StructFieldLayout {
                    name: "__discriminant".into(),
                    offset: 0,
                    size: 1,
                    flag: majit_ir::descr::ArrayFlag::Unsigned,
                    field_type: majit_ir::value::Type::Int,
                    rank: None,
                }],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        let layouts = cc.struct_layouts_handle();
        let mut building = std::collections::HashMap::new();
        let field_t = field_spelling_lltype(&reg, &layouts, &bag, GcKind::Raw, 0, &mut building);
        let LowLevelType::Ptr(ptr) = field_t else {
            panic!("Option of a raw-word owner must intern as Ptr of the payload, got {field_t:?}");
        };
        let PtrTarget::Struct(st) = ptr.TO else {
            panic!(
                "Option of a raw-word owner intern is Ptr(Struct), got {:?}",
                ptr.TO
            );
        };
        assert_eq!(st._name.as_str(), inner);
        assert!(
            !st._name.contains("Option"),
            "payload intern must not be the Option template, got {}",
            st._name
        );
        assert_eq!(st._gckind, GcKind::Raw);
    }

    #[test]
    fn dyn_trait_field_projects_to_tuple_not_classdef_less_instance() {
        let bk = bk();
        for spelling in [
            "&dyn SetStrategy",
            "&'static dyn SetStrategy",
            "dyn SetStrategy",
            "Box<dyn SetStrategy>",
            "*mut dyn SetStrategy",
            "*const dyn SetStrategy",
            // Charon `DynTrait { id }` with no resolved leaf renders `dyn`.
            "&dyn",
            "dyn",
        ] {
            let s = bk.project_struct_field_type(spelling);
            let SomeValue::Tuple(t) = s else {
                panic!("{spelling}: expected SomeTuple, got {s:?}");
            };
            assert_eq!(
                t.items.len(),
                2,
                "{spelling}: two_word_fat_struct is the data/len pair (`rtuple.py` rtype_getitem)"
            );
        }
        let list = bk.project_struct_field_type("&[PyObjectRef]");
        assert!(
            matches!(list, SomeValue::List(_)),
            "slice spelling must stay SomeList, got {list:?}"
        );
    }

    #[test]
    fn interned_dyn_imp_field_is_tuple_not_force_shell() {
        use crate::front::StructFieldRegistry;

        // Production `tyref_to_field_layout_string` keeps the `&` of a
        // `&'static dyn Trait` field. Charon `DynTrait { id }` without a
        // resolved leaf is the fallback spelling `&dyn`.
        for spelling in ["&dyn SetStrategy", "&dyn"] {
            let bk = bk();
            let mut reg = StructFieldRegistry::default();
            reg.fields.insert(
                "SetStrategyRef".to_string(),
                vec![("imp".to_string(), spelling.to_string())],
            );
            bk.set_struct_fields(Rc::new(reg));
            let cd = bk
                .getuniqueclassdef_for_struct_root("SetStrategyRef")
                .expect("SetStrategyRef registers");
            let g = cd.borrow();
            let imp = g.attrs.get("imp").expect("imp attr present");
            let SomeValue::Tuple(t) = &imp.s_value else {
                panic!("{spelling}: expected SomeTuple, got {:?}", imp.s_value);
            };
            assert_eq!(
                t.items.len(),
                2,
                "{spelling}: interned dyn-fat field is two_word_fat_struct, got {:?}",
                imp.s_value
            );
        }
    }

    #[test]
    fn struct_root_pass2_replaces_integer_force_shell_of_fn_field() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        // `tyref_to_attr_value_type` banks `Ptr(FuncType)` as Int, so FORCE
        // shells the field `SomeInteger`. Pass-2 must replace that with
        // lattice bottom (`project_struct_field_type("fn")` is Impossible).
        crate::annotator::classdesc::register_struct_fields(
            "CallbackHolder",
            &[("slot".to_string(), crate::model::ValueType::Int)],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "CallbackHolder".to_string(),
            vec![("slot".to_string(), "fn".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("CallbackHolder")
            .expect("CallbackHolder registers");
        let g = cd.borrow();
        let slot = g.attrs.get("slot").expect("slot attr present");
        assert!(
            matches!(slot.s_value, SomeValue::Impossible),
            "fn field must project to Impossible, got {:?}",
            slot.s_value
        );
    }

    #[test]
    fn struct_root_pass2_replaces_integer_force_shell_of_option_fn_field() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        // `tyref_to_attr_value_type` banks `Ptr(FuncType)` as Int, so FORCE
        // shells the field `SomeInteger`. Pass-2 must replace that with
        // Impossible (no declared `Option<fn>` field seed).
        crate::annotator::classdesc::register_struct_fields(
            "ProfileHolder",
            &[("profilefunc".to_string(), crate::model::ValueType::Int)],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "ProfileHolder".to_string(),
            vec![("profilefunc".to_string(), "Option<fn()>".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("ProfileHolder")
            .expect("ProfileHolder registers");
        let g = cd.borrow();
        let slot = g
            .attrs
            .get("profilefunc")
            .expect("profilefunc attr present");
        assert!(
            matches!(slot.s_value, SomeValue::Impossible),
            "Option<fn> field must project to Impossible, got {:?}",
            slot.s_value
        );
    }

    #[test]
    fn qualified_option_of_fn_ptr_field_is_impossible_not_integer() {
        // After `field_row_struct_identity` remaps Enum, `Option<fn>` is
        // `option::Option<fn(...)>`. `fn_ptr_somevalue_for_spelling` peels
        // that to `Ptr(FuncType)` (`lltype.py` `FuncType` / `getfunctionptr`).
        // A struct field of the same spelling is Impossible until setattr
        // (`classdesc.py` `ClassDef.generalize_attr`), not Integer and not
        // SomePtr, and not the Int-bank FORCE shell (`valuetype_to_someshell(Int)`).
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;

        let spelling = "option::Option<fn(PyObjectRef) -> Result<(), PyError>>";
        let s = fn_ptr_somevalue_for_spelling(spelling)
            .expect("qualified Option<fn> is a function pointer");
        let SomeValue::Ptr(p) = &s else {
            panic!("option::Option<fn> must seed SomePtr, got {s:?}");
        };
        assert!(
            matches!(p.ll_ptrtype.TO, PtrTarget::Func(_)),
            "option::Option<fn> is Ptr(FuncType), got {:?}",
            p.ll_ptrtype.TO
        );
        let bk = bk();
        let projected = bk.project_struct_field_type(spelling);
        assert!(
            matches!(projected, SomeValue::Impossible),
            "project_struct_field_type of option::Option<fn> is Impossible (not Integer, not SomePtr), got {projected:?}"
        );
        let dest = bk.by_value_payload_annotation(spelling);
        assert!(
            matches!(dest, SomeValue::Impossible),
            "by_value_payload_annotation of option::Option<fn> is Impossible (not Integer, not SomePtr), got {dest:?}"
        );

        crate::annotator::classdesc::register_struct_fields(
            "ProfileHolder",
            &[("profilefunc".to_string(), crate::model::ValueType::Int)],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "ProfileHolder".to_string(),
            vec![("profilefunc".to_string(), spelling.to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("ProfileHolder")
            .expect("ProfileHolder registers");
        let g = cd.borrow();
        let slot = g
            .attrs
            .get("profilefunc")
            .expect("profilefunc attr present");
        let force = crate::codewriter::annotation_state::valuetype_to_someshell(
            &crate::model::ValueType::Int,
        );
        assert!(
            matches!(slot.s_value, SomeValue::Impossible),
            "option::Option<fn> field is Impossible, not an Integer FORCE shell, got {:?}",
            slot.s_value
        );
        assert_ne!(
            Some(&slot.s_value),
            force.as_ref(),
            "option::Option<fn> field is not an Integer FORCE shell, got {:?}",
            slot.s_value
        );
    }

    #[test]
    fn struct_root_pass2_keeps_integer_force_shell_of_non_fn_int_field() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        // A non-fn Int-bank field (`usize`) is also FORCE-shelled as
        // `valuetype_to_someshell(Int)`. Pass-2 must leave that shell:
        // the Integer→Ptr replacement is only the exact FORCE shell of
        // a function-pointer spelling. Replacing it would install the
        // `usize` projection (`s_uint`, unsigned) over the FORCE shell.
        crate::annotator::classdesc::register_struct_fields(
            "LenHolder",
            &[("len".to_string(), crate::model::ValueType::Int)],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "LenHolder".to_string(),
            vec![("len".to_string(), "usize".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("LenHolder")
            .expect("LenHolder registers");
        let g = cd.borrow();
        let len = g.attrs.get("len").expect("len attr present");
        let force = crate::codewriter::annotation_state::valuetype_to_someshell(
            &crate::model::ValueType::Int,
        );
        assert_eq!(
            Some(&len.s_value),
            force.as_ref(),
            "non-fn Int field must keep the Int FORCE shell, got {:?}",
            len.s_value
        );
    }

    #[test]
    fn struct_root_pass2_replaces_integer_force_shell_of_window_field() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        // `tyref_to_attr_value_type` banks `&[u8]` as Int, so FORCE shells
        // the field `SomeInteger`. Pass-2 must replace that with
        // `dyn_fat_window_annotation` (`rffi.get_nonmovingbuffer`).
        crate::annotator::classdesc::register_struct_fields(
            "WindowHolder",
            &[("buf".to_string(), crate::model::ValueType::Int)],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "WindowHolder".to_string(),
            vec![("buf".to_string(), "&[u8]".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("WindowHolder")
            .expect("WindowHolder registers");
        let g = cd.borrow();
        let buf = g.attrs.get("buf").expect("buf attr present");
        assert_eq!(
            buf.s_value,
            dyn_fat_window_annotation(),
            "window field must project to dyn_fat_window_annotation, got {:?}",
            buf.s_value
        );
    }

    #[test]
    fn shaped_tuple_nullable_rows_keep_variant_classdefs_after_constructor_setattr() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInstance, SomeValue};
        use crate::front::StructFieldRegistry;

        let bk = bk();
        let tuple = "Tuple<Option<Vec<*mut PyObject>>,Result<Vec<*mut PyObject>,PyErr>>";
        crate::annotator::classdesc::register_struct_fields(
            tuple,
            &[
                ("__pos_0".to_string(), crate::model::ValueType::Ref(None)),
                ("__pos_1".to_string(), crate::model::ValueType::Ref(None)),
            ],
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            tuple.to_string(),
            vec![
                (
                    "__pos_0".to_string(),
                    "Option<Vec<*mut PyObject>>".to_string(),
                ),
                (
                    "__pos_1".to_string(),
                    "Result<Vec<*mut PyObject>,PyErr>".to_string(),
                ),
            ],
        );
        reg.fields.insert(
            "Option<Vec<*mut PyObject>>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "Option<Vec<*mut PyObject>>::Some".to_string(),
            vec![("__pos_0".to_string(), "Vec<*mut PyObject>".to_string())],
        );
        reg.fields.insert(
            "Result<Vec<*mut PyObject>,PyErr>".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "Result<Vec<*mut PyObject>,PyErr>::Ok".to_string(),
            vec![("__pos_0".to_string(), "Vec<*mut PyObject>".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));

        // Minting the shape class projects its rows (`_init_classdef`), so
        // the untyped force shell is already reset when the classdef is
        // returned; a later projection is a no-op.
        let tuple_host = bk.intern_class_by_qualname(tuple);
        let tuple_cd = bk.getuniqueclassdef(&tuple_host).expect("tuple classdef");
        bk.project_struct_rows(tuple).expect("tuple rows project");
        {
            let attrs = tuple_cd.borrow();
            for field in ["__pos_0", "__pos_1"] {
                assert!(
                    matches!(
                        attrs.attrs.get(field).expect("tuple field").s_value,
                        SomeValue::Impossible
                    ),
                    "{field} filtered row must reset its force shell before setattr"
                );
            }
        }

        let some_cd = bk
            .getuniqueclassdef_for_enum_variant("Option<Vec<*mut PyObject>>", "Some")
            .expect("Option::Some");
        let ok_cd = bk
            .getuniqueclassdef_for_enum_variant("Result<Vec<*mut PyObject>,PyErr>", "Ok")
            .expect("Result::Ok");
        for (name, classdef) in [("Option::Some", &some_cd), ("Result::Ok", &ok_cd)] {
            let payload = classdef.borrow().attrs["__pos_0"].s_value.clone();
            classdef
                .borrow_mut()
                .attrs
                .get_mut("__pos_0")
                .expect("variant payload")
                .modified(Some(classdef))
                .expect("constructor setattr marks payload mutable");
            ClassDef::generalize_attr(classdef, "__pos_0", Some(payload))
                .expect("constructor payload setattr");
            let attrs = classdef.borrow();
            assert!(
                matches!(
                    attrs.attrs.get("__pos_0").map(|attr| &attr.s_value),
                    Some(SomeValue::RustVec(_))
                ),
                "{name} concrete one-word-item Vec payload must be projected to the raw Vec \
                 header before repr setup"
            );
            assert!(
                !attrs.attrs["__pos_0"].readonly,
                "{name} constructor payload must be an instance field before repr setup"
            );
        }
        for (field, classdef) in [("__pos_0", some_cd.clone()), ("__pos_1", ok_cd.clone())] {
            ClassDef::generalize_attr(
                &tuple_cd,
                field,
                Some(SomeValue::Instance(SomeInstance::new(
                    Some(classdef),
                    false,
                    std::collections::BTreeMap::new(),
                ))),
            )
            .expect("constructor setattr");
        }
        let attrs = tuple_cd.borrow();
        for (field, expected) in [("__pos_0", some_cd), ("__pos_1", ok_cd)] {
            let value = &attrs.attrs.get(field).expect("tuple field").s_value;
            eprintln!("probe {field} after constructor setattr: {value:?}");
            assert!(
                matches!(value, SomeValue::Instance(inst)
                if inst.classdef.as_ref().is_some_and(|cd| Rc::ptr_eq(cd, &expected))),
                "{field} must retain variant ClassDef, got {value:?}"
            );
        }
    }

    /// Fixture for the methods-on-classdef capability that `dyn Trait`
    /// receiver-driven dispatch (receiver-dispatch configuration) needs.
    ///
    /// A ≥2-impl trait family registered through `register_trait_family`
    /// must (a) link a base ClassDef to its impl subclasses, (b) carry the
    /// trait methods as members so `getattr(instance, method)` annotates to
    /// a `MethodDesc` PBC family instead of a classdef-less shell, and
    /// (c) let the existing `MethodsPBCRepr` port lower that family to a
    /// vtable/method dispatch.  Plain pyre struct classdefs carry fields
    /// only, so this method-member path is exercised here for the first time.
    #[test]
    fn register_trait_family_getattr_yields_method_pbc_and_rtypes_via_methods_pbc_repr() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::SomeValue;
        use crate::translator::rtyper::rpbc::MethodsPBCRepr;
        use crate::translator::rtyper::rtyper::RPythonTyper;
        use indexmap::IndexMap;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();

        // A method member is a user function backed by a GraphFunc — the
        // same shape `HostObject::new_class`'s `__dict__` would carry, and
        // what `add_source_attribute` turns into a MethodDesc.
        let member = |name: &str| -> ConstValue {
            ConstValue::HostObject(HostObject::new_user_function(GraphFunc::new(
                name.to_string(),
                Constant::new(ConstValue::Dict(Default::default())),
            )))
        };

        // Base trait `T` with a default-body method `shared`; three impls
        // A/B/C each override `shared`.  This is the ≥2-impl multi-impl
        // family shape that annotates classdef-less today.
        // The ordered container preserves the host class-dict insertion order.
        let mut base_members = IndexMap::new();
        base_members.insert("shared".to_string(), member("T::shared"));
        let mut impls = Vec::new();
        for impl_name in ["A", "B", "C"] {
            let mut m = IndexMap::new();
            m.insert(
                "shared".to_string(),
                member(&format!("{impl_name}::shared")),
            );
            impls.push((impl_name.to_string(), m));
        }
        let base_cd = bk
            .register_trait_family("T", base_members, impls)
            .expect("register_trait_family must succeed");

        // (a) base ↔ subclass links.
        assert_eq!(
            base_cd.borrow().subdefs.len(),
            3,
            "base classdef must link 3 impl subclasses"
        );

        // (b) getattr(instance_of_T, "shared") resolves to a MethodDesc PBC
        // family — NOT `SomeInstance(classdef=None)`, NOT "attribute not
        // found".  `s_getattr` on the base ClassDef is exactly what
        // `SomeInstance.getattr` (in `unaryop.rs`) calls for an instance of
        // that classdef; populate the attr across the tree first (the
        // fixpoint analog).
        ClassDef::check_missing_attribute_update(&base_cd, "shared")
            .expect("attr population must succeed");
        let s_shared = ClassDef::s_getattr(&base_cd, "shared", &std::collections::BTreeMap::new())
            .expect("s_getattr(shared) must resolve");
        let pbc = match &s_shared {
            SomeValue::PBC(p) => p.clone(),
            other => panic!("expected a method PBC for `shared`, got {other:?}"),
        };
        let n_methods = pbc
            .descriptions
            .values()
            .filter(|d| d.as_method().is_some())
            .count();
        assert!(
            n_methods >= 3,
            "expected >=3 MethodDescs in the `shared` family (the subclass \
             overrides), got {n_methods}: {pbc:?}"
        );

        // (c) the `MethodsPBCRepr` port — possibly never exercised on a
        // pyre-synthesized method PBC — must accept the family and resolve
        // its owner + bound-`self` InstanceRepr (the vtable dispatch seed).
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper.initialize_exceptiondata().expect("rtyper init");
        let repr = MethodsPBCRepr::new(&rtyper, pbc)
            .expect("MethodsPBCRepr must accept the pyre-synthesized method family");
        assert_eq!(repr.methodname, "shared");
        assert!(
            Rc::ptr_eq(&repr.classdef, &base_cd),
            "MethodsPBCRepr must fold the family's owner to the base classdef"
        );
    }

    /// Diagnostic for the LinkedList wiring: the real dispatch blockers
    /// (`_get_2_values` / `head` / `dup`) are trait REQUIRED methods —
    /// declared on the trait, bodied only on the impl subclasses.  This
    /// probes a base-instance `getattr` of a method that exists ONLY on the
    /// subclasses (absent from the base member map).
    ///
    /// FINDING: it resolves to the full impl family anyway.  RPython's
    /// attrfamily merge homes a same-named attribute defined across sibling
    /// subclasses onto their common base, so `s_getattr(base, "req")` returns
    /// the {A,B,C}::req MethodDesc PBC even though the base declares no `req`.
    /// => piece-3 registration can seed the impls ONLY; it need NOT synthesize
    /// a base declaration for required (default-body-less) trait methods.
    #[test]
    fn register_trait_family_subclass_only_method_surfaces_on_base() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::SomeValue;
        use indexmap::IndexMap;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let member = |name: &str| -> ConstValue {
            ConstValue::HostObject(HostObject::new_user_function(GraphFunc::new(
                name.to_string(),
                Constant::new(ConstValue::Dict(Default::default())),
            )))
        };

        // Base `T` declares NO `req`; each impl bodies `req` — the
        // required-method-with-no-default-body shape.
        let mut impls = Vec::new();
        for impl_name in ["A", "B", "C"] {
            // The ordered container preserves the host class-dict insertion order.
            let mut m = IndexMap::new();
            m.insert("req".to_string(), member(&format!("{impl_name}::req")));
            impls.push((impl_name.to_string(), m));
        }
        let base_cd = bk
            .register_trait_family("T", IndexMap::new(), impls)
            .expect("register_trait_family must succeed");

        ClassDef::check_missing_attribute_update(&base_cd, "req").expect("attr population");
        let s_req = ClassDef::s_getattr(&base_cd, "req", &std::collections::BTreeMap::new())
            .expect("s_getattr(req) must not error");
        let n_methods = match &s_req {
            SomeValue::PBC(p) => p
                .descriptions
                .values()
                .filter(|d| d.as_method().is_some())
                .count(),
            other => panic!("expected a method PBC for subclass-only `req`, got {other:?}"),
        };
        // The attrfamily merge surfaces the subclass-only method on the base:
        // one MethodDesc per impl, so a base-typed / trait-object receiver
        // dispatches across all impls without a base declaration.
        assert_eq!(
            n_methods, 3,
            "subclass-only `req` must surface all 3 impl MethodDescs on the \
             base via attrfamily merge, got {n_methods}: {s_req:?}"
        );
    }

    /// An impl interned with a base (`alias_exception_carrier_handle`) keeps
    /// that class object when later registered as a trait impl
    /// (`bookkeeper.py` `getuniqueclassdef(cls)`).
    #[test]
    fn register_trait_family_keeps_an_impl_interned_with_a_base() {
        use crate::annotator::classdesc::ClassDef;
        use indexmap::IndexMap;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        bk.set_exception_carrier("error::PyErrorObject");
        bk.alias_exception_carrier_handle("error::PyError");

        let base_cd = bk
            .register_trait_family(
                "adapter::WordRet",
                IndexMap::new(),
                vec![
                    ("error::PyError".to_string(), IndexMap::new()),
                    ("other::Thing".to_string(), IndexMap::new()),
                ],
            )
            .expect("register_trait_family must succeed");

        let handle = bk.intern_class_by_qualname("error::PyError");
        let handle_cd = bk.getuniqueclassdef(&handle).expect("handle classdef");
        let carrier = bk.exception_carrier_class().expect("carrier class");
        let carrier_cd = bk.getuniqueclassdef(&carrier).expect("carrier classdef");
        assert!(
            handle_cd
                .borrow()
                .basedef
                .as_ref()
                .is_some_and(|b| Rc::ptr_eq(b, &carrier_cd)),
            "handle basedef is the carrier"
        );
        let exception = bk
            .getuniqueclassdef(
                &crate::flowspace::model::HOST_ENV
                    .lookup_exception_class("Exception")
                    .unwrap(),
            )
            .expect("Exception classdef");
        assert!(
            ClassDef::getmro(&handle_cd)
                .iter()
                .any(|cd| Rc::ptr_eq(cd, &exception)),
            "handle MRO reaches Exception"
        );

        let thing = bk.intern_class_by_qualname("other::Thing");
        let thing_cd = bk.getuniqueclassdef(&thing).expect("thing classdef");
        assert!(
            thing_cd
                .borrow()
                .basedef
                .as_ref()
                .is_some_and(|b| Rc::ptr_eq(b, &base_cd)),
            "Thing basedef is the trait base"
        );
    }

    #[test]
    fn owner_type_args_strips_variant_suffix() {
        assert_eq!(
            super::owner_type_args("option::Option<(??TypeVar#0,??TypeVar#1)>::Some"),
            vec!["(??TypeVar#0,??TypeVar#1)"]
        );
        assert_eq!(
            super::owner_type_args("option::Option<usize>::Some"),
            vec!["usize"]
        );
        assert_eq!(
            super::owner_type_args("Raw<Option<f64>>"),
            vec!["Option<f64>"]
        );
    }

    #[test]
    fn instantiate_field_spelling_option_some_of_typevar_tuple() {
        let reg = crate::front::StructFieldRegistry::default();
        let concrete = super::instantiate_field_spelling(
            &reg,
            "option::Option<(??TypeVar#0,??TypeVar#1)>::Some",
            "??TypeVar",
        );
        assert_eq!(concrete, "(??TypeVar#0,??TypeVar#1)");
    }

    #[test]
    fn instantiate_field_spelling_keeps_ref_wrapper_on_slice_arg() {
        let reg = crate::front::StructFieldRegistry::default();
        let concrete =
            super::instantiate_field_spelling(&reg, "borrow::Cow<[u8]>::Borrowed", "&??TypeVar#0");
        assert_eq!(concrete, "&[u8]");
    }

    #[test]
    fn projected_field_layout_spelling_instantiates_ref_typevar_slice() {
        let mut reg = crate::front::StructFieldRegistry::default();
        reg.fields.insert(
            "borrow::Cow::Borrowed".to_string(),
            vec![("__pos_0".to_string(), "&??TypeVar#0".to_string())],
        );
        let ty =
            super::projected_field_layout_spelling(&reg, "borrow::Cow<[u8]>::Borrowed", "__pos_0")
                .expect("template row instantiates");
        assert_eq!(ty, "&[u8]");
        assert!(majit_ir::descr::is_shared_u8_slice_spelling(&ty));
    }

    #[test]
    fn option_some_of_typevar_tuple_projects_payload_as_sometuple() {
        use crate::front::StructFieldRegistry;
        let bk = bk();
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "option::Option::Some".to_string(),
            vec![("__pos_0".to_string(), "??TypeVar".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_enum_variant("option::Option<(??TypeVar#0,??TypeVar#1)>", "Some")
            .expect("Option<(T0,T1)>::Some");
        let payload = cd
            .borrow()
            .attrs
            .get("__pos_0")
            .expect("payload attr")
            .s_value
            .clone();
        let SomeValue::Tuple(t) = payload else {
            panic!("Option<(T0,T1)>::Some.__pos_0 must be SomeTuple, got {payload:?}");
        };
        assert_eq!(t.items.len(), 2);
        assert!(
            matches!(t.items[0], SomeValue::Impossible),
            "unsubstituted item stays lattice bottom, got {:?}",
            t.items[0]
        );
        assert!(matches!(t.items[1], SomeValue::Impossible));
    }

    #[test]
    fn getuniqueclassdef_for_struct_root_gcref_has_no_classdef() {
        let bk = bk();
        let mut reg = crate::front::StructFieldRegistry::default();
        for root in [
            "header::GCREFOpaque",
            "GCREFOpaque",
            "majit_gc::header::GCREFOpaque",
            "GCREF",
        ] {
            reg.fields
                .insert(root.to_string(), Vec::<(String, String)>::new());
        }
        bk.set_struct_fields(Rc::new(reg));
        for root in [
            "header::GCREFOpaque",
            "GCREFOpaque",
            "*mut GCREFOpaque",
            "majit_gc::header::GCREFOpaque",
            "GCREF",
        ] {
            assert!(
                bk.getuniqueclassdef_for_struct_root(root).is_err(),
                "lltype.GcOpaqueType has no ClassDef: {root}"
            );
        }
    }

    #[test]
    fn project_gcref_and_gcrefopaque_as_someptr() {
        let bk = bk();
        for spelling in [
            "GCREF",
            "GCREFOpaque",
            "*mut GCREFOpaque",
            "*const GCREFOpaque",
            "header::GCREFOpaque",
        ] {
            let s = bk.project_struct_field_type(spelling);
            assert!(
                matches!(s, SomeValue::Ptr(_)),
                "{spelling} must project as SomePtr(GCREF), got {s:?}"
            );
        }
        let s = bk.project_shaped_tuple("Tuple<*mut GCREFOpaque>");
        let SomeValue::Tuple(t) = s else {
            panic!("Tuple<*mut GCREFOpaque> must project as SomeTuple, got {s:?}");
        };
        assert_eq!(t.items.len(), 1);
        assert!(
            matches!(t.items[0], SomeValue::Ptr(_)),
            "tuple item must be SomePtr(GCREF), got {:?}",
            t.items[0]
        );
    }

    #[test]
    fn raw_scalar_address_pointer_projects_as_integer() {
        let bk = bk();
        for spelling in ["*mut usize", "*const usize", "*mut i64", "*mut f64"] {
            assert!(
                matches!(
                    bk.project_struct_field_type(spelling),
                    SomeValue::Integer(_)
                ),
                "{spelling} is the address word (history.getkind of a raw Ptr), got {:?}",
                bk.project_struct_field_type(spelling)
            );
        }
        for spelling in ["*mut u8", "*const u8"] {
            use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
            use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
            let projected = bk.project_struct_field_type(spelling);
            let SomeValue::Ptr(p) = &projected else {
                panic!("{spelling} is CCHARP, got {projected:?}");
            };
            assert_eq!(
                LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone())),
                *CCHARP,
                "{spelling} is CCHARP"
            );
        }
        for spelling in ["*mut i8"] {
            assert!(
                matches!(
                    bk.project_struct_field_type(spelling),
                    SomeValue::Instance(ref inst) if inst.classdef.is_none()
                ),
                "{spelling} stays the GC-erasure instance, got {:?}",
                bk.project_struct_field_type(spelling)
            );
        }
        let s = bk.project_shaped_tuple("Tuple<*mut usize,*mut *mut ItemsBlock>");
        let SomeValue::Tuple(t) = s else {
            panic!("mapdict slots() tuple must project as SomeTuple, got {s:?}");
        };
        assert_eq!(t.items.len(), 2);
        assert!(
            matches!(t.items[0], SomeValue::Integer(_)),
            "slots().0 is *mut usize, got {:?}",
            t.items[0]
        );
    }

    #[test]
    fn profilefunc_field_projects_as_nullable_pbc_not_fn_ptr() {
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::HostObject;

        let bk = bk();
        let empty = bk.project_struct_field_type("Option<ProfileFunc>");
        assert!(
            matches!(empty, SomeValue::None_(_)),
            "empty family seeds s_None so a later store can union in, got {empty:?}"
        );

        let host = HostObject::new_user_function(compiled_graph_func(
            "def hook_a():\n    return None\n",
            Vec::new(),
        ));
        let desc = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            Some(host),
            "hook_a",
            Signature::new(Vec::<String>::new(), None, None),
            None,
            None,
        )));
        bk.set_profilefunc_family(
            vec![DescEntry::function(desc)],
            vec!["hook_a".into()],
            vec!["ProfileFunc".into(), "Option<ProfileFunc>".into()],
        );
        let SomeValue::PBC(pbc) = bk.project_struct_field_type("Option<ProfileFunc>") else {
            panic!(
                "executioncontext.py profilefunc is a nullable PBC, got {:?}",
                bk.project_struct_field_type("Option<ProfileFunc>")
            );
        };
        assert!(pbc.can_be_none, "Option<ProfileFunc> is can_be_None");
        assert_eq!(pbc.descriptions.len(), 1);
        let SomeValue::PBC(bare) = bk.project_struct_field_type("ProfileFunc") else {
            panic!(
                "ProfileFunc itself is the same family, got {:?}",
                bk.project_struct_field_type("ProfileFunc")
            );
        };
        assert!(bare.can_be_none);
        let builtin =
            bk.project_struct_field_type("fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>");
        assert!(
            matches!(builtin, SomeValue::Impossible),
            "a bare fn field is lattice bottom until a PBC store, got {builtin:?}"
        );
        let generic = bk.project_struct_field_type("Option<fn()>");
        assert!(
            matches!(generic, SomeValue::Impossible),
            "generic Option<fn> is lattice bottom until a PBC store, got {generic:?}"
        );
    }

    #[test]
    fn is_profilefunc_type_spelling_peels_qualified_option() {
        let bk = bk();
        bk.set_profilefunc_family(vec![], vec![], vec!["Option<fn(i64) -> i64>".into()]);
        assert!(bk.is_profilefunc_type_spelling("option::Option<fn(i64) -> i64>"));
    }
}
