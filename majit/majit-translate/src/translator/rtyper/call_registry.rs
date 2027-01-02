//! Pyre-side `FunctionPath → (HostObject, FunctionDesc)` registry.
//!
//! ## Role
//!
//! Upstream RPython's `rpython/annotator/bookkeeper.py getdesc
//! Bookkeeper.getdesc` looks up or creates a `FunctionDesc` keyed by
//! Python object identity (`id(pyobj)`).  The bookkeeper hosts the
//! `descs: dict[id, Desc]` map so any annotator pass can resolve a
//! `Constant(<function foo>)` argument in `simple_call` to the
//! `FunctionDesc` carrying `foo`'s signature, defaults, specializer,
//! and per-graph cache.
//!
//! Pyre's surface DSL has no Python callable objects — pyre's
//! frontend produces `OpKind::Call { target: CallTarget::FunctionPath
//! { segments }, .. }` (`crate::model`) carrying only the symbolic
//! path.  The line-by-line port wraps each pyre callee in a
//! synthetic `HostObject::UserFunction { graph_func }` whose
//! `(host_object, function_desc)` pair is pre-registered in
//! `Bookkeeper.descs` keyed by the host's Arc identity.  When
//! `getdesc` later looks up the host object, it short-circuits at
//! the cache lookup at upstream `bookkeeper.py`
//! (`try: return self.descs[obj_key]; except KeyError: ...`) and
//! returns the descriptor constructed through
//! `Bookkeeper::newfuncdesc_with_signature`. This is the native-source
//! signature boundary for upstream `Bookkeeper.newfuncdesc`: LLBC supplies
//! the signature instead of `cpython_code_signature(pyfunc.__code__)`, while
//! the bookkeeper still owns specialization policy and `MemoDesc` selection.
//! Source metadata and an optional native evaluator stay on the same
//! `GraphFunc`; memo functions do not pre-fill an ordinary body graph.
//!
//! ## Module ownership
//!
//! This module owns the surface for pyre's `FunctionPath`-keyed
//! callable identity:
//!
//! - The synthetic GraphFunc + HostObject construction (one Arc
//!   identity per FunctionPath).
//! - The FunctionDesc construction with pyre's authoritative
//!   `Signature`.
//! - The `bookkeeper.descs` pre-registration so any subsequent
//!   `getdesc(host_object)` hits the cache.
//! - The source-template install (via `install_source_template`) so
//!   `FunctionDesc.cachedgraph` copies the lifted leaf `PyGraph`
//!   (`translator.buildflowgraph` analogue) and skips `buildflowgraph`
//!   on a synthetic `GraphFunc` with no `HostCode`.
//! - The path → entry cache so repeat lookups (and the
//!   `translate_op` consumer) share one `Hlvalue::Constant` identity
//!   across all callsites of the same path.
//!
//! ## Position vs `Bookkeeper`
//!
//! The registry lives in `translator/rtyper/` rather than folded
//! into the upstream-mirrored `Bookkeeper` because pyre lacks the
//! `id(pyobj)` keying mechanism upstream uses; the
//! `FunctionPathKey`-keyed map is a peer to `Bookkeeper.descs`,
//! not a replacement.  Each `get_or_register` call writes the
//! resulting entry into `Bookkeeper.descs` so `getdesc(host_object)`
//! and the rtyper's downstream chain
//! (`pair_simple_call → FunctionDesc.specialize → cachedgraph →
//! FunctionRepr.call`) all see the registry's entries.

use indexmap::IndexMap;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::annotator::bookkeeper::Bookkeeper;
use crate::annotator::classdesc::{AttrSource, ClassDef, InstanceSource};
use crate::annotator::description::{AnnSignature, FunctionDesc, copy_or_mint_unique_graph};
use crate::annotator::model::{SomeInstance, SomeValue};
use crate::annotator::signature::{ParamType, TypeMarker};
use crate::codewriter::call::LookInsideFunction;
use crate::flowspace::argument::Signature;
use crate::flowspace::model::{ConstValue, Constant, GraphFunc, GraphKey, HostCall, HostObject};
use crate::flowspace::pygraph::PyGraph;
use crate::model::{FunctionGraph, OpKind, PrebuiltConst, PrebuiltGlobalKey};
use crate::parse::{CallPath, GraphSpecialization};
use crate::translator::rtyper::cutover::StubSpecialization;
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::unit_variant_fold::stamp_unit_variant_discriminant;

/// Stable hashable key for a function path.
///
/// Pyre's `CallTarget::FunctionPath { segments, .. }` uses `Vec<String>`;
/// the registry keys directly off that vector so equal paths share
/// the same entry without an intermediate hash truncation.
/// `specialization` is the `specialize.py default_specialize` cache key
/// (`description.py FunctionDesc.cachedgraph`); it is not parsed from
/// the display name.
#[derive(Clone, Debug)]
pub struct FunctionPathKey {
    /// Segment storage. Only `path.segments` is part of the key;
    /// `path.specialization` is not read (see `specialization`).
    path: Rc<CallPath>,
    pub specialization: GraphSpecialization,
}

impl PartialEq for FunctionPathKey {
    fn eq(&self, other: &Self) -> bool {
        self.specialization == other.specialization && self.path.segments == other.path.segments
    }
}

impl Eq for FunctionPathKey {}

impl std::hash::Hash for FunctionPathKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.path.segments, state);
        std::hash::Hash::hash(&self.specialization, state);
    }
}

impl FunctionPathKey {
    pub fn from_segments<I, S>(segments: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        FunctionPathKey {
            path: Rc::new(CallPath {
                segments: segments.into_iter().map(Into::into).collect::<Vec<_>>(),
                specialization: GraphSpecialization::Regular,
            }),
            specialization: GraphSpecialization::Regular,
        }
    }

    pub fn segments(&self) -> &[String] {
        &self.path.segments
    }

    /// The shared segment storage, for holders that keep the spelling
    /// alive without copying it.
    pub(crate) fn shared_path(&self) -> &Rc<CallPath> {
        &self.path
    }

    /// Last segment, or empty string when the path is empty.
    /// Used as the synthetic GraphFunc / FunctionDesc display name.
    pub fn name(&self) -> &str {
        self.path.segments.last().map(|s| s.as_str()).unwrap_or("")
    }

    pub fn to_call_path(&self) -> CallPath {
        CallPath {
            segments: self.path.segments.clone(),
            specialization: self.specialization,
        }
    }

    /// CallRegistry key of a FunDecl identity. AccessDirect is
    /// `description.py FunctionDesc.cachedgraph` on the Regular origin
    /// FunctionDesc, not a second funcobj. Populate never mints an
    /// AccessDirect canonical entry; copies created after populate
    /// (`ensure_access_directly_copy`) live in GraphStore only.
    /// Corpus: GraphStore copies are registered (`own_hit=356
    /// own_miss=0`); CallRegistry AccessDirect-spec keys of those
    /// identities are not. Derive the origin from specialization
    /// before lookup. An AccessDirect alias of the origin, when one
    /// exists, names the same FunctionDesc.
    pub fn for_call_registry(path: &CallPath) -> Self {
        let specialization = match path.specialization {
            GraphSpecialization::AccessDirect => GraphSpecialization::Regular,
            other => other,
        };
        FunctionPathKey {
            path: Rc::new(CallPath {
                segments: path.segments.clone(),
                specialization,
            }),
            specialization,
        }
    }

    pub fn with_segments<I, S>(&self, segments: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        FunctionPathKey {
            path: Rc::new(CallPath {
                segments: segments.into_iter().map(Into::into).collect::<Vec<_>>(),
                specialization: self.specialization,
            }),
            specialization: self.specialization,
        }
    }

    /// Key of a spelling GraphStore owns, sharing its storage.
    pub(crate) fn from_shared(path: &Rc<CallPath>) -> Self {
        FunctionPathKey {
            path: Rc::clone(path),
            specialization: path.specialization,
        }
    }
}

impl From<&CallPath> for FunctionPathKey {
    fn from(path: &CallPath) -> Self {
        FunctionPathKey {
            path: Rc::new(CallPath {
                segments: path.segments.clone(),
                specialization: path.specialization,
            }),
            specialization: path.specialization,
        }
    }
}

impl From<CallPath> for FunctionPathKey {
    fn from(path: CallPath) -> Self {
        let specialization = path.specialization;
        FunctionPathKey {
            path: Rc::new(path),
            specialization,
        }
    }
}

/// Binary `core::num::<Impl>::saturating_{add,sub,mul}` leaves.  The
/// residual result is `Self`, so signedness follows the receiver.
pub(crate) const CORE_NUM_SATURATING_ARITH_LEAVES: &[&str] =
    &["saturating_add", "saturating_sub", "saturating_mul"];

/// Charon renders every inherent integer impl as `<Impl>`
/// (`ItemMeta::render_name_path`), so an unspecialized
/// `saturating_mul` harvest is `["core", "num", "<Impl>", "saturating_mul"]`.
/// A Charon Instantiated copy occupies `spec_leaf`
/// (`FunctionDesc.cachedgraph`). This helper still splits the
/// unspecialized template by receiver knowntype.
pub(crate) fn is_core_num_saturating_arith(segments: &[String]) -> bool {
    let n = segments.len();
    n >= 3
        && segments[n - 2] == "<Impl>"
        && segments[n - 3] == "num"
        && CORE_NUM_SATURATING_ARITH_LEAVES.contains(&segments[n - 1].as_str())
}

/// `specialize.py specialize_argtype` keys a graph on
/// `args_s[i].knowntype`.  `SomeInteger(knowntype=int)` vs
/// `rarithmetic.r_uint` must not share a residual FunctionDesc: the
/// first-registered stub would annotate every caller with that
/// signedness (`r_uint ∪ int` in `mergeinputargs`).
///
/// Insert `int` / `r_uint` before the leaf so the CallRegistry key
/// carries the receiver knowntype while the MIR path (and unsigned
/// clamp-diamond matchers) stay the untyped `<Impl>` spelling.
pub(crate) fn saturating_arith_registry_key(
    segments: &[String],
    result_ty: &crate::model::ValueType,
) -> Option<FunctionPathKey> {
    if !is_core_num_saturating_arith(segments) {
        return None;
    }
    let knowntype = saturating_arith_knowntype(result_ty)?;
    let n = segments.len();
    let mut keyed = Vec::with_capacity(n + 1);
    keyed.extend_from_slice(&segments[..n - 1]);
    keyed.push(knowntype.to_string());
    keyed.push(segments[n - 1].clone());
    Some(FunctionPathKey::from_segments(keyed))
}

fn saturating_arith_knowntype(result_ty: &crate::model::ValueType) -> Option<&'static str> {
    match result_ty {
        crate::model::ValueType::Int | crate::model::ValueType::Int128 => Some("int"),
        crate::model::ValueType::Unsigned | crate::model::ValueType::UInt128 => Some("r_uint"),
        _ => None,
    }
}

/// `alloc::slice::<Impl>::to_vec` — Rust `<[T]>::to_vec`.
///
/// Charon renders every slice impl as `<Impl>`, so every item type shares
/// one MIR path. `extfunc.py register_external` declares one result
/// annotation per external; a one-word `Vec<T>` is `RustVecRepr`
/// (`rrustvec.rs rust_vec_lltype`) and its annotation is
/// `Bookkeeper::project_rust_vec`. The front stamps that header on the
/// call result (`front::mir stamp_rust_vec_header`). Insert the item
/// lowleveltype segment before the leaf, the way
/// [`saturating_arith_registry_key`] inserts `specialize.py
/// specialize_argtype`'s knowntype, so the MIR path — and the fnaddr it
/// residualizes — stays the untyped spelling. `rlist.py` `ll_copy`
/// specializes per LIST type; `llannotation.py` `lltype_to_annotation`
/// keeps `Signed` and `Unsigned` distinct.
pub(crate) fn is_alloc_slice_to_vec(segments: &[String]) -> bool {
    matches!(
        segments,
        [a, b, c, d] if a == "alloc" && b == "slice" && c == "<Impl>" && d == "to_vec"
    )
}

/// Registry key for a one-word `to_vec` result.
///
/// The extra segment is the header's item lowleveltype
/// ([`crate::translator::rtyper::rrustvec::rust_vec_item_key_segment`] of
/// [`crate::translator::rtyper::rrustvec::rust_vec_item_lltype`]).
/// `rlist.py` `ll_copy` specializes per LIST type, and
/// `llannotation.py` `lltype_to_annotation` keeps `Signed` and
/// `Unsigned` distinct. `None` when `segments` is not `<[T]>::to_vec`,
/// when the result lltype is not a
/// [`crate::translator::rtyper::rrustvec::rust_vec_lltype`] header, or
/// when the item lowleveltype has no segment. The untyped `GCREF` row
/// stays the fallback.
pub(crate) fn to_vec_registry_key(
    segments: &[String],
    result_concretetype: Option<&crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
) -> Option<FunctionPathKey> {
    if !is_alloc_slice_to_vec(segments) {
        return None;
    }
    let header = result_concretetype?;
    let item = crate::translator::rtyper::rrustvec::rust_vec_item_lltype(header)?;
    let segment = crate::translator::rtyper::rrustvec::rust_vec_item_key_segment(item)?;
    let n = segments.len();
    let mut keyed = Vec::with_capacity(n + 1);
    keyed.extend_from_slice(&segments[..n - 1]);
    keyed.push(segment.to_string());
    keyed.push(segments[n - 1].clone());
    Some(FunctionPathKey::from_segments(keyed))
}

/// Whether `key` identifies one of the residual ABI shims that materialises the
/// Python exception object carried by an `OperationError`.
///
/// Their Rust signatures use `*mut PyObject` so the residual trampoline stays
/// one-word-in/one-word-out, but the value visible to the translated
/// interpreter is an exception *instance*.  This is the same distinction
/// RPython's `_signature_` makes between a low-level ABI spelling and the
/// annotator-level result.
pub(crate) fn is_exception_object_materializer(key: &FunctionPathKey) -> bool {
    let segments = key.segments();
    let Some(leaf) = segments.last().map(String::as_str) else {
        return false;
    };
    if !matches!(
        leaf,
        "pyerror_to_exc_object"
            | "pyerror_type_error_to_exc_object"
            | "pyerror_zero_division_to_exc_object"
            | "pyerror_value_error_to_exc_object"
            | "pyerror_index_error_to_exc_object"
    ) {
        return false;
    }
    matches!(segments, [root, owner, _]
        if root == "pyre_interpreter" && owner == "error")
        // `populate_call_registry_from_call_graphs` canonicalizes local-crate
        // aliases by stripping the `pyre_interpreter` root, so the same source
        // function is also keyed as `error::<leaf>`.  This is not a fuzzy leaf
        // match: `other_module::error::<leaf>` remains a distinct 3-segment
        // path and is rejected below.
        || matches!(segments, [owner, _] if owner == "error")
        || matches!(segments, [root, _] if root == "pyre_interpreter")
}

/// The annotator-level result shared by the exception materialisers'
/// `_signature_` and their `dont_look_inside` stub graph.
pub(crate) fn exception_object_result_annotation() -> SomeValue {
    SomeValue::Instance(SomeInstance::new(None, false, Default::default()))
}

/// Publish a residual stub's declared result as the desc's `_signature_`
/// (`FunctionDesc.pycall` `_signature_` / `register_external` `s_result`).
/// Does not overwrite an `annsignature` already present.
pub(crate) fn publish_residual_result_signature(
    function_desc: &mut FunctionDesc,
    s_result: SomeValue,
) {
    if function_desc.annsignature.is_some() {
        return;
    }
    let signature_arg_count = function_desc.signature.argnames.len();
    function_desc.annsignature = Some(Rc::new(AnnSignature {
        params: (0..signature_arg_count)
            .map(|_| ParamType::Marker(TypeMarker::AnyType))
            .collect(),
        result: ParamType::Annotation(Box::new(s_result)),
    }));
}

fn publish_exception_object_result_signature(function_desc: &mut FunctionDesc) {
    publish_residual_result_signature(function_desc, exception_object_result_annotation());
}

/// Per-path registry entry.  Each entry owns:
///
/// - `host_object` — synthetic `HostObject::UserFunction` whose Arc
///   identity is the canonical callable token for the path.  Slice
///   A.3c's `translate_op` wraps a clone of this in
///   `Hlvalue::Constant { value: ConstValue::HostObject(host_object),
///   ... }`.
/// - `function_desc` — `FunctionDesc` carrying pyre's authoritative
///   `Signature`.  Pre-registered in `bookkeeper.descs` keyed by
///   `host_object`'s Arc identity so `Bookkeeper::getdesc(host_object)`
///   short-circuits at the cache.
pub struct FunctionEntry {
    pub host_object: HostObject,
    pub function_desc: Rc<RefCell<FunctionDesc>>,
    /// Declared LLBC fn-ptr signature, projected once at registry
    /// population from the callee's `FunctionGraph` startblock `Input`
    /// ValueTypes + return token.  Read by the fn-const materialisation
    /// fallback in `flowspace_adapter::translate_op`: at populate time no
    /// graph is rtyped yet, so `getfunctionptr` (which walks the callee's
    /// args for their `concretetype`, all `None`) fails on every fn-const.
    /// The declared signature lets an address-taken JIT-dead method-table
    /// entry materialise its fn-ptr from its faithful Rust signature (the
    /// same fidelity class as `FOREIGN_STDLIB_EXTERNALS`) instead of
    /// poisoning every attr-lookup caller.  `None` when the signature is
    /// not fully projectable — the fallback then declines and the site
    /// fails closed exactly as before.
    pub declared_funcptr_type:
        RefCell<Option<crate::translator::rtyper::lltypesystem::lltype::FuncType>>,
    /// The `entries` key this entry was registered under.
    pub(crate) canonical_key: FunctionPathKey,
}

impl FunctionEntry {
    /// Publish the annotator-level result of a source-identified exception
    /// materializer after GraphStore alias deduplication has selected this
    /// entry.  The source graph identity is the Rust-port equivalent of the
    /// Python callable identity used by `Bookkeeper.getdesc`; the registry's
    /// first alias key may legitimately be only the bare leaf and therefore
    /// cannot establish this semantic fact by itself.
    pub(crate) fn publish_exception_object_result_signature(&self) {
        publish_residual_result_signature(
            &mut self.function_desc.borrow_mut(),
            exception_object_result_annotation(),
        );
    }

    /// Install `pygraph` as this entry's source template (the code
    /// object `FunctionDesc.buildgraph` / `translator.buildflowgraph`
    /// reads). Does not write `_cache`; None enters `_cache` only when
    /// a specializer requests it (`FunctionDesc.cachedgraph`).
    ///
    /// The producer (a later follow-on, or a test fixture) is
    /// responsible for constructing `pygraph` from pyre's
    /// `model::FunctionGraph` for this callee — see
    /// `cutover::lift_callee_to_pygraph`.
    pub fn install_source_template(&self, pygraph: Rc<PyGraph>) {
        self.function_desc.borrow().install_source_template(pygraph);
    }

    /// Install a bodyless external (`register_external` /
    /// `SomeExternalFunction.call`) as this entry's source template.
    pub(crate) fn install_external_stub(
        &self,
        stub: Rc<PyGraph>,
        s_result: crate::annotator::model::SomeValue,
    ) {
        self.function_desc
            .borrow_mut()
            .install_external_stub(stub, s_result);
    }

    /// Record a per-entry lift failure so consumers surfacing through
    /// `cachedgraph` see the producer-side error instead of the
    /// generic `buildflowgraph: missing code object` fallback.
    pub fn record_lift_error(&self, message: String) {
        self.function_desc.borrow().record_lift_error(message);
    }

    /// Read-side twin of [`record_lift_error`]: the recorded pyre-side
    /// lift failure message, or `None` when the entry's body lifted
    /// cleanly. Asking runs [`FunctionDesc::source_template`].
    pub fn lift_error(&self) -> Option<String> {
        let fd = self.function_desc.borrow();
        let _ = fd.source_template();
        fd.lift_error_message()
    }

    /// Store the callee's declared LLBC fn-ptr signature (see
    /// [`FunctionEntry::declared_funcptr_type`]).
    pub fn set_declared_funcptr_type(
        &self,
        ft: crate::translator::rtyper::lltypesystem::lltype::FuncType,
    ) {
        *self.declared_funcptr_type.borrow_mut() = Some(ft);
    }

    /// Read the callee's declared LLBC fn-ptr signature, if one was
    /// projected at registry population.
    pub fn declared_funcptr_type(
        &self,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::FuncType> {
        self.declared_funcptr_type.borrow().clone()
    }
}

/// Per-subject result of the two-phase rtyper drive.
///
/// Phase A (annotate-all over the portal closure) populates `value_to_var` /
/// `constant_concretetypes` via the adapter + annotate-half and records the
/// flowspace `graph_key`. Phase B (rtype-all with per-graph isolation) writes
/// `Variable.concretetype` onto the `value_to_var` Variables in place, or
/// records the `graph_key` in [`TwoPhaseTypeCache::rtype_skipped`] on failure.
/// The per-graph publish reads this back instead of re-running the real path,
/// reproducing upstream's `translator.annotate()` → `rtyper.specialize()` →
/// `codewriter.make_jitcodes()` phase ordering (`driver.py:306/345/361`).
#[derive(Clone)]
pub struct TwoPhaseSubject {
    /// The lifted subject graph itself. Phase B rtypes this graph in place;
    /// retaining the `GraphRef` lets post-rtype consumers inspect the exact
    /// low-level operations that succeeded.
    pub graph: crate::flowspace::model::GraphRef,
    /// The annotator's `PyGraph` for a two-phase subject: AccessDirect
    /// uses `cachedgraph((AccessDirect, None))`; a regular subject uses
    /// `cachedgraph(None)` when that key holds this lift. Publish
    /// identity-checks this against the desc cache (`Rc::ptr_eq`).
    pub pygraph: Option<Rc<PyGraph>>,
    pub graph_key: crate::flowspace::model::GraphKey,
    pub value_to_var: crate::translator::rtyper::flowspace_adapter::LegacyToTyped,
    pub value_to_var_candidates:
        crate::translator::rtyper::flowspace_adapter::LegacyToTypedCandidates,
    pub constant_concretetypes: HashMap<
        crate::flowspace::model::Variable,
        crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
    >,
    pub constant_hlvalues:
        HashMap<crate::flowspace::model::Variable, crate::flowspace::model::Hlvalue>,
    /// `function_graph_to_flowspace_inner` `block_map`: GraphStore
    /// `BlockId` → flowspace `BlockRef`. 1:1, including the canonical
    /// return/except blocks. Phase B records the `transform_dead_code`
    /// cut from this map's origins. After simplify, a recorded plan
    /// applies when the graph is not `rtype_skipped`, the GraphStore
    /// key exists, the plan has work, and the key is not yet applied.
    pub block_map: HashMap<crate::model::BlockId, crate::flowspace::model::BlockRef>,
}

/// GraphStore view of `transform.py` `transform_dead_code` +
/// `cutoff_alwaysraising_block`, recorded from flowspace `Link.origin`
/// before `annotator.simplify` mutates the graph.
#[derive(Clone)]
pub struct GraphStoreTdcCut {
    /// GraphStore `(block, exit_index)` to drop: origins of unfollowed
    /// flowspace links (`transform.py` `transform_dead_code`), minus
    /// origins that a followed copy still carries (`Link.copy` keeps
    /// `origin`; `transform_dead_code` removes only the unfollowed
    /// link objects). Several in one block: apply highest index first.
    pub drop_exits: Vec<(crate::model::BlockId, usize)>,
    /// Remaining followed origins of the same flowspace block after
    /// `transform_dead_code` removed unfollowed links. Empty remaining
    /// means `cutoff_alwaysraising_block` `recloseblock(errlink)` only.
    pub keep_exits: Vec<(crate::model::BlockId, usize)>,
    pub cutoff: bool,
    pub cutoff_result: Option<crate::flowspace::model::Variable>,
}

/// Per-GraphStore-graph TDC plan, keyed on `GraphStore` identity.
#[derive(Clone)]
pub struct SubjectTdcPlan {
    pub cuts: Vec<GraphStoreTdcCut>,
    pub value_to_var: crate::translator::rtyper::flowspace_adapter::LegacyToTyped,
    /// Callee graphs of the raising op of each `cutoff` block, from
    /// `translator.callgraph` at the op's tag.
    pub cutoff_callees: Vec<crate::flowspace::model::GraphRef>,
}

/// Whole-program two-phase type cache, keyed by the GraphStore
/// representative of a subject graph (`GraphStore::canonical_path`).
/// AccessDirect and Regular of the same segments stay distinct via
/// [`GraphSpecialization`] (`specialize.py default_specialize`).
#[derive(Default)]
pub struct TwoPhaseTypeCache {
    pub subjects: HashMap<CallPath, TwoPhaseSubject>,
    /// Graph-identity key of `call.py CallControl.jitcodes` /
    /// `graphs_from`'s `funcobj.graph`; inverse of [`Self::subjects`],
    /// filled with it.
    pub subject_paths: IndexMap<GraphKey, CallPath>,
    /// `warmspot.py WarmRunnerDesc.prejit_optimizations` output: the graph
    /// `CodeWriter::drain_pending_graphs` writes a subject's JitCode from.
    /// Upstream optimizes `translator.graphs` in place; the legacy projection
    /// still binds its operations to [`TwoPhaseSubject::graph`] by index.
    pub prejit_graphs: HashMap<CallPath, crate::flowspace::model::GraphRef>,
    /// Flowspace graph keys whose Phase-B rtype failed → publish Skips them
    /// to the legacy walker (the migration-scaffold fallback).
    pub rtype_skipped: HashSet<crate::flowspace::model::GraphKey>,
    /// Subject paths whose Phase-A annotate failed. Publish Skips them as
    /// `two-phase-annotate-skipped` rather than `two-phase-never-a-subject`:
    /// they were prepass subjects, matching upstream `translator.graphs`
    /// membership (`driver.py` annotate then rtype). The value is the
    /// annotate-half reason.
    pub annotate_skipped: HashMap<CallPath, String>,
    /// Set once the prepass has run so publish consults the cache instead of
    /// re-running the real path. Cleared/absent ⟹ legacy per-graph behaviour.
    pub prepass_done: bool,
    /// `transform_dead_code` plans recorded before `annotator.simplify`.
    /// Applied after simplify when the graph is not `rtype_skipped`,
    /// the GraphStore key exists, the plan has work, and the key is
    /// not yet applied.
    pub tdc_plans: HashMap<crate::model::GraphKey, SubjectTdcPlan>,
    /// GraphStore keys whose recorded TDC plan was applied after simplify.
    pub tdc_cut_applied: HashSet<crate::model::GraphKey>,
    pub tdc_cut_links_removed: usize,
    /// Unresolved cutoff count (`unresolved=`). A plan with any
    /// unresolved cut is not recorded in `tdc_cut_applied`.
    pub tdc_cut_unresolved: usize,
}

impl TwoPhaseTypeCache {
    /// Record a subject and the inverse `graph → path` map
    /// (`call.py CallControl.jitcodes` / `graphs_from` `funcobj.graph`).
    /// `path` is the GraphStore representative (`GraphStore::canonical_path`).
    pub fn insert_subject(&mut self, path: CallPath, subject: TwoPhaseSubject) {
        self.subject_paths
            .insert(subject.graph_key.clone(), path.clone());
        self.subjects.insert(path, subject);
    }
}

/// Per-program registry. Constructed once per `analyze_program` /
/// `specialize_legacy_graph_with_registry_returning_value_to_var`
/// driver invocation; shares
/// its `Bookkeeper` with the `RPythonAnnotator` so pre-registered
/// entries are visible to the rtyper's `getdesc` lookup.
///
/// `entries` is the canonical `FunctionPathKey → Rc<FunctionEntry>`
/// table — one row per distinct callable identity.  Mirrors RPython
/// `Bookkeeper.descs[Constant(pyobj)] = Desc` (`bookkeeper.py`),
/// where the dict is keyed by Python function-object identity and
/// holds at most one `FunctionDesc` per callable.
///
/// `aliases` carries the alternate-spelling indirection (free function
/// registered under both `a::foo` and `crate::a::foo` keys).  Each
/// alias maps to the canonical `FunctionPathKey` whose entry the
/// caller wants.  Splitting this from `entries` keeps
/// [`Self::len`] (and any future canonical-entries iterator) free of
/// double-counting: the canonical entry appears exactly once even
/// when N aliases point at it.  RPython has no equivalent indirection
/// because Python callable identity gives `Bookkeeper.getdesc` direct
/// dedup; pyre's segment-key storage stands in for that until host
/// callable identity is available.
pub struct CallRegistry {
    bookkeeper: Rc<Bookkeeper>,
    entries: RefCell<rustc_hash::FxHashMap<FunctionPathKey, Rc<FunctionEntry>>>,
    aliases: RefCell<rustc_hash::FxHashMap<FunctionPathKey, FunctionPathKey>>,
    /// Whole-program two-phase type cache. Empty and
    /// `prepass_done = false` unless the two-phase prepass populated it.
    two_phase: RefCell<TwoPhaseTypeCache>,
    /// Lazily-constructed `(RPythonAnnotator, RPythonTyper)` pair
    /// shared by every per-session
    /// `specialize_legacy_graph_with_registry_returning_value_to_var`
    /// call against this
    /// registry.  RPython parity: `Translator.buildannotator()` /
    /// `:buildrtyper()` (`translator.py`) construct exactly one
    /// of each per Translator, and `RPythonTyper.specialize` runs
    /// exactly once per Translator (`driver.py:345`).  The per-graph
    /// subject is added through `addpendingblock` and rtyped via
    /// `specialize_more_blocks` (rtyper.py), which only
    /// touches blocks not yet in `already_seen`.
    session: RefCell<
        Option<(
            Rc<crate::annotator::annrpython::RPythonAnnotator>,
            Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
        )>,
    >,
    /// Makes the entry of a function object seen after the registry was
    /// populated, on its first lookup (`bookkeeper.py getdesc`: the
    /// descriptor is created the first time the object is seen).
    getdesc: RefCell<Option<Getdesc>>,
    /// Harvested struct FnPtr field families (`discover_fnptr_field_families`
    /// / `CallControl::register_fnptr_field_family_path`). Each member is
    /// an `Attribute` source (`ClassDef.add_source_for_attribute`) so the
    /// interned slot is a function `SomePBC` (`ClassRepr.getclsfield`)
    /// and `simple_call` of the loaded slot goes through `SomePBC.call` /
    /// `FunctionDesc.pycall`.
    fnptr_field_families: RefCell<Vec<(String, String, Vec<CallPath>)>>,
    /// Driver `specialize:memo` evaluator (`specialize.py memo` `func(*args)`).
    /// Attached only to the funcobj identities supplied by the driver, when
    /// the source callable has no evaluator of its own (`specialize.py` `memo`
    /// calls the selected funcobj, not any function sharing its memo policy).
    memo_host_call: RefCell<Option<(Vec<FunctionPathKey>, HostCall)>>,
    /// GraphStore of declared funcobjs. Lookup identity is this store's
    /// `GraphKey` (`bookkeeper.py Bookkeeper.getdesc`), not a recorded
    /// spelling. Empty until populate threads the store.
    graphs: RefCell<Option<crate::codewriter::call::GraphStore>>,
    /// One host `Constant` per immutable `NamedConst` global
    /// (`find_global` → `const(value)`). Keyed by artefact identity so
    /// the bookkeeper and reprs share that object.
    prebuilt_globals: RefCell<IndexMap<PrebuiltGlobalKey, ConstValue>>,
    /// Generic functions with no body in any artefact, with how their calls
    /// are specialized (`extregistry.py` `EXT_REGISTRY_BY_VALUE`).
    /// `cutover::generic_external_entry` makes the entry of a call.
    generic_externals: RefCell<IndexMap<FunctionPathKey, (Signature, bool, StubSpecialization)>>,
    /// `JitPolicy.look_inside_function`. A function `look_inside_graph` does
    /// not see gets no jitcode, so its body is not annotated either
    /// (`cutover::install_source_graph`). `None` until `find_all_graphs` has
    /// run.
    look_inside_function: RefCell<Option<LookInsideFunction>>,
}

/// [`CallRegistry::set_getdesc`]'s callback: the entry for a path the
/// registry has none for, or `None` when the path names no function object.
pub type Getdesc = Rc<dyn Fn(&FunctionPathKey) -> Option<Rc<FunctionEntry>>>;

/// A stripped spelling names `occupant` iff it is the same callable
/// (`bookkeeper.py Bookkeeper.getdesc`: one desc per function object).
///
/// GraphKeys known and equal → true; known and unequal → false even
/// when a spelling is recorded (`record_funcobj_key` also stores the
/// crate-stripped path). Query GraphKey with no occupant graph binds
/// only a recorded spelling (R3). Otherwise a recorded spelling, or
/// the occupant's own FunDecl crate + item path
/// ([`occupant_identity_matches_query`]). `crate::m::f` resolves
/// against that recorded crate. An occupant with no crate identity
/// is not a hit. A harvested foreign crate root is not a local-crate
/// alias.
pub(crate) fn occupant_is_same_callable(
    store: Option<&crate::codewriter::call::GraphStore>,
    query: &FunctionPathKey,
    occupant: &FunctionEntry,
    _occupant_lookup_key: &FunctionPathKey,
) -> bool {
    if let Some(store) = store {
        // `GraphStore::key_for` retries a crate-stripped spelling; that
        // is a lookup alias, not object identity. A named local crate
        // on the query must not inherit another crate's stored GraphKey
        // (`bookkeeper.py Bookkeeper.getdesc`).
        let query_gk = store.stored_key_for(&query.to_call_path());
        let occupant_gk = store.stored_key_for(&occupant.canonical_key.to_call_path());
        match (query_gk, occupant_gk) {
            (Some(q), Some(o)) => return q == o,
            // Query names a GraphStore funcobj; the occupant does not.
            // Missing occupant graph information is never a hit; only
            // a recorded spelling binds this pair (R3).
            (Some(_), None) => return occupant_records_query_spelling(occupant, query),
            (None, _) => {}
        }
    }
    occupant_records_query_spelling(occupant, query)
        || occupant_identity_matches_query(query, occupant)
}

fn occupant_records_query_spelling(occupant: &FunctionEntry, query: &FunctionPathKey) -> bool {
    occupant
        .function_desc
        .borrow()
        .funcobj_keys
        .iter()
        .any(|segs| segs.as_slice() == query.segments())
}

/// Occupant's FunDecl crate and item path (`bookkeeper.py
/// Bookkeeper.getdesc`: a spelling looks up an object; it is not
/// identity). Reads `FunctionDesc.funcobj_keys` and the crate of
/// `FunctionEntry.canonical_key`. Disagreeing crates fail closed.
fn occupant_recorded_crate_and_item(occupant: &FunctionEntry) -> Option<(String, Vec<String>)> {
    let mut found: Option<(String, Vec<String>)> = None;
    let consider =
        |found: &mut Option<(String, Vec<String>)>, crate_root: &str, item: &[String]| {
            if crate_root == "crate" {
                return true;
            }
            match found {
                None => {
                    *found = Some((crate_root.to_string(), item.to_vec()));
                    true
                }
                Some((c, i)) if c == crate_root && i.as_slice() == item => true,
                Some(_) => false,
            }
        };
    {
        let desc = occupant.function_desc.borrow();
        for key in &desc.funcobj_keys {
            let Some(crate_root) = key.crate_root() else {
                continue;
            };
            let Some(item) = key.item_after_crate() else {
                continue;
            };
            if !consider(&mut found, crate_root, item) {
                return None;
            }
        }
    }
    let canon = occupant.canonical_key.segments();
    if canon.len() >= 2 {
        let root = canon[0].as_str();
        if root != "crate" && crate::local_crates::is_crate_alias_root(root) {
            if !consider(&mut found, root, &canon[1..]) {
                return None;
            }
        }
    }
    found
}

/// Query names the occupant's recorded crate and item. `crate::m::f`
/// resolves against that crate only when the occupant recorded one.
fn occupant_identity_matches_query(query: &FunctionPathKey, occupant: &FunctionEntry) -> bool {
    let Some((crate_root, item)) = occupant_recorded_crate_and_item(occupant) else {
        return false;
    };
    let query_segs = query.segments();
    if query_segs.len() < 2 {
        return false;
    }
    if &query_segs[1..] != item.as_slice() {
        return false;
    }
    let query_root = query_segs[0].as_str();
    query_root == "crate" || query_root == crate_root
}

/// Rust path normalization of one item: `crate::m::f` /
/// `<localcrate>::m::f` / `m::f` inside that crate. A harvested
/// foreign crate root is not an alias root.
pub(crate) fn local_crate_same_item_path(
    query: &FunctionPathKey,
    occupant_lookup_key: &FunctionPathKey,
) -> bool {
    let query_segs = query.segments();
    let occupant_segs = occupant_lookup_key.segments();
    if query_segs.len() < 2 || occupant_segs.is_empty() {
        return false;
    }
    crate::local_crates::is_crate_alias_root(&query_segs[0]) && query_segs[1..] == occupant_segs[..]
}

impl CallRegistry {
    /// Construct an empty registry sharing `bookkeeper`.
    pub fn new(bookkeeper: Rc<Bookkeeper>) -> Self {
        CallRegistry {
            bookkeeper,
            entries: RefCell::new(rustc_hash::FxHashMap::default()),
            aliases: RefCell::new(rustc_hash::FxHashMap::default()),
            two_phase: RefCell::new(TwoPhaseTypeCache::default()),
            session: RefCell::new(None),
            getdesc: RefCell::new(None),
            fnptr_field_families: RefCell::new(Vec::new()),
            memo_host_call: RefCell::new(None),
            graphs: RefCell::new(None),
            prebuilt_globals: RefCell::new(IndexMap::new()),
            generic_externals: RefCell::new(IndexMap::new()),
            look_inside_function: RefCell::new(None),
        }
    }

    /// Take the policy `find_all_graphs` ran with. Set before the registry is
    /// populated.
    pub(crate) fn set_look_inside_function(
        &self,
        look_inside_function: Option<LookInsideFunction>,
    ) {
        *self.look_inside_function.borrow_mut() = look_inside_function;
    }

    /// Why the JIT policy does not see the function of `graph`, if it does
    /// not (`policy.py look_inside_graph`).
    pub(crate) fn see_function_refusal(&self, graph: &FunctionGraph) -> Option<&'static str> {
        crate::codewriter::call::see_function_refusal(
            self.look_inside_function.borrow().as_ref(),
            graph,
        )
    }

    /// One host object per `NamedConst` global (`find_global` → `const(value)`).
    pub(crate) fn materialize_prebuilt_global(
        &self,
        key: &PrebuiltGlobalKey,
        value: &PrebuiltConst,
    ) -> Result<ConstValue, TyperError> {
        if let Some(cached) = self.prebuilt_globals.borrow().get(key).cloned() {
            return Ok(cached);
        }
        let materialized = self.materialize_prebuilt_value(value)?;
        self.prebuilt_globals
            .borrow_mut()
            .insert(key.clone(), materialized.clone());
        Ok(materialized)
    }

    /// Give every definition of a prebuilt constant in `graph` the instance
    /// that annotation made of it, so the codewriter emits that constant.
    pub(crate) fn bind_prebuilt_variants(
        &self,
        graph: &mut FunctionGraph,
    ) -> Result<(), TyperError> {
        for op in graph.blocks.iter_mut().flat_map(|b| &mut b.operations) {
            if let OpKind::ConstPrebuilt { key, value } = &op.kind {
                let Some(result) = op.result.clone() else {
                    continue;
                };
                let value = self.materialize_prebuilt_global(key, value)?;
                // FixedSizeListRepr.convert_const keeps a single container.
                // Leave the list as the source operand of the copy so the
                // assembler can relocate its elements with the container.
                *op = crate::codewriter::jtransform::materialize_const_result(
                    result,
                    &Constant::new(value),
                );
            }
        }
        Ok(())
    }

    /// Map a prebuilt carrier onto a flowspace `ConstValue`.
    ///
    /// A `Struct` uses `intern_class_by_qualname` — the same class
    /// `objectmodel.instantiate` uses for a `SyntheticTransparentCtor`
    /// of that root — then `HostObject::new_instance` / `instance_set`
    /// so `ClassDef.see_instance` observes every field. A `Variant` is the
    /// same over the class its constructor interns.
    fn materialize_prebuilt_value(&self, value: &PrebuiltConst) -> Result<ConstValue, TyperError> {
        match value {
            PrebuiltConst::Int(n) => Ok(ConstValue::Int(*n)),
            PrebuiltConst::UInt(n) => Ok(ConstValue::UInt(*n)),
            PrebuiltConst::Bool(b) => Ok(ConstValue::Bool(*b)),
            PrebuiltConst::Float(bits) => Ok(ConstValue::Float(*bits)),
            PrebuiltConst::ByteStr(bytes) => Ok(ConstValue::ByteStr(bytes.clone())),
            PrebuiltConst::List(items) => {
                let mapped = items
                    .iter()
                    .map(|item| self.materialize_prebuilt_value(item))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(ConstValue::List(Arc::new(mapped)))
            }
            PrebuiltConst::Struct { class_root, fields } => {
                let class = self.bookkeeper.intern_class_by_qualname(class_root);
                self.materialize_prebuilt_instance(class, fields)
            }
            PrebuiltConst::Variant {
                enum_root,
                variant,
                tag,
                fields,
            } => {
                let class = self.bookkeeper.intern_enum_variant_host(enum_root, variant);
                stamp_unit_variant_discriminant(&class, *tag);
                self.materialize_prebuilt_instance(class, fields)
            }
        }
    }

    fn materialize_prebuilt_instance(
        &self,
        class: HostObject,
        fields: &[(String, PrebuiltConst)],
    ) -> Result<ConstValue, TyperError> {
        if self.bookkeeper.is_known_struct_root(class.qualname()) {
            let _ = self
                .bookkeeper
                .getuniqueclassdef_for_struct_root(class.qualname());
        }
        let instance = HostObject::new_instance(class, Vec::new());
        for (name, field_value) in fields {
            let field = self.materialize_prebuilt_value(field_value)?;
            instance.instance_set(name.clone(), field).map_err(|err| {
                TyperError::message(format!(
                    "materialize_prebuilt_value: instance_set({name:?}) failed: {err:?}"
                ))
            })?;
        }
        Ok(ConstValue::HostObject(instance))
    }

    /// Driver `specialize:memo` evaluator (`GraphFunc.host_call`).
    pub fn set_memo_host_call(&self, keys: Vec<FunctionPathKey>, hook: Option<HostCall>) {
        *self.memo_host_call.borrow_mut() = hook.map(|hook| (keys, hook));
    }

    /// Thread the codewriter GraphStore so lookup identity is the
    /// funcobj `GraphKey` (`bookkeeper.py Bookkeeper.getdesc`).
    pub fn set_function_graphs(&self, store: crate::codewriter::call::GraphStore) {
        *self.graphs.borrow_mut() = Some(store);
    }

    /// GraphStore threaded by [`Self::set_function_graphs`], if any.
    pub(crate) fn function_graphs(&self) -> Option<crate::codewriter::call::GraphStore> {
        self.graphs.borrow().clone()
    }

    /// Describe a function object the registry has no entry for through
    /// `getdesc`, on its first lookup.
    pub fn set_getdesc(&self, getdesc: Getdesc) {
        *self.getdesc.borrow_mut() = Some(getdesc);
    }

    /// Drop every pending lift whose graph was never asked for. A built
    /// template stays: it is the code object
    /// (`translator.buildflowgraph`). The annotator is complete; no
    /// graph is built after it, so the `getdesc` callback that describes
    /// a declared function object on its first lookup goes too, with the
    /// graph store it reads. Drop that store as well: `FunctionDesc.cachedgraph`
    /// owns the graph (`description.py`); a second `GraphStore` Rc
    /// (`set_function_graphs`) keeps `GraphSlot` handles alive across
    /// `CallControl::lower_registered_indirect_calls`, so
    /// `GraphStore::take_graph` `Rc::unwrap_or_clone` copies every body.
    pub fn release_source_graphs(&self) {
        for entry in self.entries.borrow().values() {
            entry.function_desc.borrow().release_source_graph();
        }
        self.getdesc.borrow_mut().take();
        self.graphs.borrow_mut().take();
    }

    /// Mutable access to the two-phase type cache.
    pub fn two_phase(&self) -> std::cell::RefMut<'_, TwoPhaseTypeCache> {
        self.two_phase.borrow_mut()
    }

    /// True once the two-phase prepass populated the cache; publish then reads
    /// cached types instead of re-running the real path.
    pub fn two_phase_prepass_done(&self) -> bool {
        self.two_phase.borrow().prepass_done
    }

    /// `graph.startblock in translator.rtyper.already_seen`
    /// (`simplify.py has_no_side_effects`) for the prepass subject that the
    /// GraphStore representative `path` names. An `rtype_skipped` subject
    /// is published to the legacy walker instead of the rtyper's graph, so
    /// it counts as unspecialized even when its start block was rtyped.
    pub fn rtyper_already_seen(&self, path: &CallPath) -> bool {
        let Some((_, rtyper)) = self.session.borrow().clone() else {
            return false;
        };
        let two_phase = self.two_phase.borrow();
        let Some(subject) = two_phase.subjects.get(path) else {
            return false;
        };
        if two_phase.rtype_skipped.contains(&subject.graph_key) {
            return false;
        }
        let startblock = subject.graph.borrow().startblock.clone();
        rtyper
            .already_seen
            .borrow()
            .contains_key(&crate::flowspace::model::BlockKey::of(&startblock))
    }

    /// Thread the program-wide `StructFieldRegistry` into the shared
    /// bookkeeper so `getuniqueclassdef_for_struct_root` /
    /// `project_struct_field_type` can project struct fields onto a classdef.  Called once from
    /// `dual_gate_registry` after `CallRegistry::new` with
    /// `CallControl::struct_fields().clone()`.
    pub fn set_struct_fields(&self, registry: Rc<crate::front::StructFieldRegistry>) {
        self.bookkeeper.set_struct_fields(registry);
    }

    /// Name the interpreter's error carrier to the shared bookkeeper
    /// ([`crate::annotator::bookkeeper::Bookkeeper::set_exception_carrier`]).
    pub fn set_exception_carrier(&self, carrier_path: &str) {
        self.bookkeeper.set_exception_carrier(carrier_path);
    }

    /// Redirect the transparent handle spelling onto the object class
    /// ([`crate::annotator::bookkeeper::Bookkeeper::alias_exception_carrier_handle`]).
    pub fn alias_exception_carrier_handle(&self, handle_path: &str) {
        self.bookkeeper.alias_exception_carrier_handle(handle_path);
    }

    /// Share the codewriter's struct-layout table with the bookkeeper so a
    /// raw-pointer input seeds `SomePtr` from the same records.
    pub fn set_struct_layouts(&self, layouts: crate::codewriter::call::StructLayoutTable) {
        self.bookkeeper.set_struct_layouts(layouts);
    }

    /// Thread the trait → unique-concrete-impl-owner map into the
    /// shared bookkeeper so `derive_subject_inputcells` can resolve a
    /// generic receiver's bound-trait `class_root` to the impl type's
    /// `ClassDef`.  Called once from `dual_gate_registry` with
    /// `CallControl::trait_unique_impls().clone()`.
    pub fn set_trait_unique_impls(&self, map: HashMap<String, String>) {
        self.bookkeeper.set_trait_unique_impls(map);
    }

    /// Mint each opt-in receiver-driven dispatch family's base
    /// `ClassDef` + impl subclasses (issue #346).  Called from
    /// `dual_gate_registry` BEFORE
    /// [`Self::seed_struct_root_method_members`], so that method seeding's
    /// `intern_class_by_qualname` of the qualified owner hits the
    /// subclass host minted here (first-mint wins) and attaches the
    /// impl methods onto the base-linked subclass; the attrfamily merge
    /// then surfaces them on the base for a `dyn Trait` receiver
    /// getattr.  The impl subclasses are minted member-less —
    /// `seed_struct_root_method_members` installs their methods.  A
    /// per-family registration error is reported and skipped (the block
    /// stays census-visible / fail-loud) rather than aborting the whole
    /// build.
    pub fn register_trait_families(
        &self,
        families: &[crate::codewriter::call::TraitFamilyRegistration],
    ) {
        for family in families {
            // The ordered container preserves the host class-dict insertion order.
            let impls: Vec<(String, IndexMap<String, ConstValue>)> = family
                .impl_roots
                .iter()
                .map(|root| (root.clone(), IndexMap::new()))
                .collect();
            if let Err(e) =
                self.bookkeeper
                    .register_trait_family(&family.base_root, IndexMap::new(), impls)
            {
                eprintln!(
                    "register_trait_families: base {:?} failed: {e:?}",
                    family.base_root
                );
            }
        }
    }

    /// Thread the enum `discriminant → variant` tables into the shared
    /// bookkeeper so the `__discriminant` getattr can attach
    /// discriminant→variant narrowing `knowntypedata`.  Called once from
    /// `dual_gate_registry` with
    /// `CallControl::enum_variant_by_discriminant().clone()`.
    pub fn set_enum_variant_by_discriminant(&self, map: Rc<HashMap<String, HashMap<i64, String>>>) {
        self.bookkeeper.set_enum_variant_by_discriminant(map);
    }

    /// Seed each struct-root class `HostObject`'s dict with its
    /// registered impl-method function hosts.
    ///
    /// A class's methods live in its class `__dict__`, so
    /// `SomeInstance.getattr(method)` resolves through
    /// `check_missing_attribute_update` → `find_source_for` →
    /// `s_get_value` (Constant function arm) → `bind_callables_under`
    /// to a bound-`MethodDesc` `SomePBC`.  Pyre's struct-root classes
    /// are interned from the field registry with an empty dict, so a
    /// method getattr found no source and the block stayed blocked
    /// forever.  Each method is installed on its declaration's class
    /// only (`classdesc.py ClassDesc.find_source_for` reads
    /// `cls.__dict__`); unrelated classes that share a leaf keep their
    /// own methods (`bookkeeper.py Bookkeeper.getdesc` keys by
    /// class-object identity).  No bare-leaf class is seeded.  Walk
    /// every registered spelling (canonical `entries` keys and
    /// `aliases`): a path `[.., Owner, method]` whose qualified owner
    /// is a struct-field-registry root names a method of that class —
    /// install the entry's function `HostObject` (Arc-identical to the
    /// one `bookkeeper.descs` already keys, so `getdesc` resolves to
    /// the same `FunctionDesc`/cachedgraph) under the method name on
    /// that interned class object.  A `cachedgraph` AccessDirect alias
    /// names a specialized graph on the desc, not a class attribute
    /// (`description.py FunctionDesc.cachedgraph`,
    /// `specialize.py default_specialize`); the alt_name is display-only
    /// (`classdesc.py ClassDesc.find_source_for`). Those aliases are
    /// skipped; canonical `entries` keys are walked unchanged.
    /// Free functions register as `[module, fn]` with a lowercase
    /// module segment that is never a registry root, so the
    /// membership gate filters them out.
    ///
    /// `populate_call_registry_from_call_graphs` calls this after
    /// registering every entry (stubs included).
    pub fn seed_struct_root_method_members(&self) {
        let guard = self.bookkeeper.struct_fields.borrow();
        let Some(reg) = guard.as_ref() else {
            return;
        };
        // Reverse index: crate-stripped impl path → full-crate
        // field-registry key.  Closure Fn-family methods register under
        // the crate-stripped `self_ty_root` (`for_impl_method`), but the
        // field registry and the closure receiver classdef both carry the
        // full-crate spelling, so the closure seed recovers it by keying
        // each registry root on its post-crate suffix.
        let mut full_by_stripped: std::collections::HashMap<&str, &str> =
            std::collections::HashMap::new();
        let mut field_keys: Vec<_> = reg.fields.keys().collect();
        // Pin HashMap order so first-writer-wins suffix resolution is stable.
        field_keys.sort();
        for key in field_keys {
            if let Some((_, rest)) = key.split_once("::") {
                full_by_stripped.entry(rest).or_insert(key.as_str());
            }
        }
        let entries = self.entries.borrow();
        let aliases = self.aliases.borrow();
        let mut sorted_entries: Vec<(&FunctionPathKey, &Rc<FunctionEntry>)> =
            Vec::with_capacity(entries.len() + aliases.len());
        sorted_entries.extend(entries.iter());
        for (alias_key, canonical_key) in aliases.iter() {
            // A `cachedgraph` AccessDirect key names a specialized graph
            // on the desc, not a class attribute
            // (`description.py FunctionDesc.cachedgraph`,
            // `specialize.py default_specialize`). The alt_name is
            // display-only.
            if alias_key.specialization == GraphSpecialization::AccessDirect {
                continue;
            }
            if let Some(entry) = entries.get(canonical_key) {
                sorted_entries.push((alias_key, entry));
            }
        }
        // Pin HashMap order because class_set preserves member insertion order.
        sorted_entries.sort_by_cached_key(|(key, _)| key.segments().join("::"));
        for (key, entry) in sorted_entries {
            let segs = key.segments();
            let [.., owner, method] = segs else {
                continue;
            };
            // Closure `Fn`/`FnMut`/`FnOnce` impl method.  Methods
            // register under the crate-stripped `self_ty_root`
            // (`for_impl_method`); the field registry and the receiver
            // classdef carry the full-crate spelling.  Recover that key
            // and seed onto both the `::` struct-root class and the
            // `.`-joined class the receiver getattr resolves to.
            // RPython forbids closures (`_assert_rpythonic`), so there
            // is no upstream analogue.
            if majit_charon_reader::ullbc::is_closure_leaf(owner)
                && matches!(method.as_str(), "call_once" | "call" | "call_mut")
            {
                let stripped = segs[..segs.len() - 1].join("::");
                let Some(&reg_key) = full_by_stripped.get(stripped.as_str()) else {
                    continue;
                };
                for qual in [reg_key.to_string(), reg_key.replace("::", ".")] {
                    let class_host = self.bookkeeper.intern_class_by_qualname(&qual);
                    class_host.class_set(
                        method.clone(),
                        ConstValue::HostObject(entry.host_object.clone()),
                    );
                }
                continue;
            }
            let qualified_owner = segs[..segs.len() - 1].join("::");
            // A marked enum's inherent methods live on the literal base
            // class, one function each. A variant field of the same
            // spelling is that attr, not a method.
            if let Some(base) = self
                .bookkeeper
                .exception_class_base(&qualified_owner)
                .or_else(|| self.bookkeeper.exception_class_base(owner))
            {
                let variant_names = self
                    .bookkeeper
                    .exception_variant_class_names(&qualified_owner);
                let clashes = variant_names.iter().any(|class_name| {
                    reg.fields
                        .get(class_name)
                        .is_some_and(|rows| rows.iter().any(|row| row.name == *method))
                });
                if !clashes {
                    let host = base.borrow().classdesc.borrow().pyobj.clone();
                    host.class_set(
                        method.clone(),
                        ConstValue::HostObject(entry.host_object.clone()),
                    );
                }
                continue;
            }
            if reg.fields.contains_key(&qualified_owner)
                && !reg.owner_or_variant_has_field(&qualified_owner, method)
            {
                // rlist.py ListRepr / listdef.py ListDef: Vec methods are
                // not class attributes (`newlist` / residual HostObject).
                if crate::front::semantic::is_list_family_spelling(&qualified_owner) {
                    continue;
                }
                let class_host = self.bookkeeper.intern_class_by_qualname(&qualified_owner);
                class_host.class_set(
                    method.clone(),
                    ConstValue::HostObject(entry.host_object.clone()),
                );
            }
        }
    }

    /// Populate each registered dispatch family's impl-subclass
    /// `ClassDef` attr sources from the method members seeded by
    /// [`Self::seed_struct_root_method_members`] (issue #346).
    ///
    /// A raw `class_set` on the subclass host (what the method seeding
    /// does) puts the method in the host `__dict__` but does NOT register
    /// it in the subclass `ClassDef`'s `attr_sources` — only
    /// `check_missing_attribute_update` → `check_attr_here` →
    /// `find_source_for` reads the host dict and records the source.
    /// Without that, a `getattr` on the FAMILY BASE
    /// (`ClassDef::generalize_attr` at `locate_attribute`) finds no
    /// subclass `attr_sources` to merge up and the block stays blocked
    /// ("no source").  Run the update for every seeded subclass method so
    /// a base-instance / `dyn Trait` receiver getattr resolves the impl
    /// `MethodDesc` family via the attrfamily merge.  Called from
    /// `dual_gate_registry` AFTER `seed_struct_root_method_members`.
    pub fn populate_trait_family_base_attrs(
        &self,
        families: &[crate::codewriter::call::TraitFamilyRegistration],
    ) {
        for family in families {
            for impl_root in &family.impl_roots {
                let key = majit_ir::descr::canonical_struct_name(impl_root);
                let host = self.bookkeeper.struct_root_classes().get(&key).cloned();
                let Some(host) = host else { continue };
                let Ok(cd) = self.bookkeeper.getuniqueclassdef(&host) else {
                    continue;
                };
                for method in host.class_dict_keys() {
                    let _ = crate::annotator::classdesc::ClassDef::check_missing_attribute_update(
                        &cd, &method,
                    );
                }
            }
        }
    }

    /// Feed each harvested FnPtr-field `FunctionDesc` through
    /// `ClassDef.add_source_for_attribute` (`classdesc.py
    /// ClassDef.add_source_for_attribute` / `Attribute.add_constant_source`).
    ///
    /// `families` is the FnPtr-field store
    /// (`CallControl::fnptr_field_family_impls`); dyn-trait families
    /// live on a separate map. A FunDecl constant of a family member
    /// annotates as `SomePBC([getdesc(func)])`
    /// (`bookkeeper.py Bookkeeper.immutablevalue`). `FunctionsPBCRepr`
    /// / `FunctionReprBase.call` emit `indirect_call` with `c_graphs`.
    pub fn seed_fnptr_field_pbc_attrs<V: AsRef<[CallPath]>>(
        &self,
        families: &HashMap<(String, String), V>,
    ) {
        let mut rows: Vec<(String, String, Vec<CallPath>)> = families
            .iter()
            .filter(|(_, members)| !members.as_ref().is_empty())
            .map(|((struct_path, field), members)| {
                (
                    struct_path.clone(),
                    field.clone(),
                    members.as_ref().to_vec(),
                )
            })
            .collect();
        rows.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
        *self.fnptr_field_families.borrow_mut() = rows;
        self.apply_fnptr_field_pbc_attrs();
    }

    fn apply_fnptr_field_pbc_attrs(&self) {
        let rows = self.fnptr_field_families.borrow().clone();
        for (struct_path, field, members) in rows {
            let mut hosts: Vec<HostObject> = Vec::new();
            let mut family_result: Option<crate::annotator::model::SomeValue> = None;
            let mut entries: Vec<Rc<FunctionEntry>> = Vec::new();
            for path in &members {
                let key = FunctionPathKey::from(path);
                let Some(entry) = self.lookup_existing(&key).or_else(|| self.lookup(&key)) else {
                    continue;
                };
                hosts.push(entry.host_object.clone());
                {
                    let fd = entry.function_desc.borrow();
                    if let Some(ft) = entry.declared_funcptr_type() {
                        // `stamp_fnptr_family_results` stamps a member that
                        // has a source graph.
                        if !fd.has_fnptr_type_result() {
                            fd.set_fnptr_type_result(
                                crate::translator::rtyper::llannotation::lltype_to_annotation(
                                    ft.result.clone(),
                                ),
                            );
                        }
                        fd.set_fnptr_declared_type(ft);
                    }
                    if family_result.is_none() && fd.has_fnptr_type_result() {
                        family_result = Some(fd.fnptr_signature_result());
                    }
                }
                entries.push(entry);
            }
            if hosts.is_empty() {
                continue;
            }
            if let Some(s_result) = family_result {
                for entry in &entries {
                    if !entry.function_desc.borrow().has_fnptr_type_result() {
                        entry
                            .function_desc
                            .borrow()
                            .set_fnptr_type_result(s_result.clone());
                    }
                }
            }
            self.bookkeeper
                .register_fnptr_family_field(&struct_path, &field, hosts.clone());
            let host = self.bookkeeper.intern_class_by_qualname(&struct_path);
            let Ok(cd) = self.bookkeeper.getuniqueclassdef(&host) else {
                continue;
            };
            // FORCE of `Ptr(FuncType)` is SomeInteger (`classdesc.py`
            // `FORCE_ATTRIBUTES_INTO_CLASSES`, process-global). Integer ∪
            // Function-PBC is swallowed (`let _ = add_source`); getattr
            // stays Integer. Drop only the recorded FORCE shell so the
            // family PBC lands (`ClassRepr.getclsfield`).
            {
                let mut cd_mut = cd.borrow_mut();
                if let Some(attr) = cd_mut.attrs.get_mut(&field) {
                    if matches!(attr.s_value, SomeValue::Impossible)
                        || (attr.holds_force_shell()
                            && matches!(attr.s_value, SomeValue::Integer(_)))
                    {
                        attr.s_value = SomeValue::Impossible;
                    }
                }
            }
            // `classdesc.py InstanceSource.s_get_value` answers
            // `immutablevalue(None)` = `s_None` for a prebuilt instance whose
            // accessor is absent; it unions into the family PBC as
            // `can_be_None`.
            // A payload projected out of Some may flow to a bare fn field.
            // Only an optional destination can retain an observed None.
            let saw_none =
                self.bookkeeper
                    .struct_fields
                    .borrow()
                    .as_ref()
                    .is_some_and(|registry| {
                        registry
                            .nullable_fnptr_fields
                            .contains(&(struct_path.clone(), field.clone()))
                    });
            let absent = (saw_none
                && self
                    .bookkeeper
                    .struct_field_type(&struct_path, &field)
                    .is_some_and(|ty| Self::harvested_fnptr_field_is_nullable(&ty)))
            .then_some(ConstValue::None);
            for value in hosts.into_iter().map(ConstValue::HostObject).chain(absent) {
                let inst = HostObject::new_instance(host.clone(), Vec::new());
                if inst.instance_set(field.clone(), value).is_err() {
                    continue;
                }
                let source = AttrSource::Instance(InstanceSource::new(&self.bookkeeper, inst));
                let _ = ClassDef::add_source_for_attribute(&cd, &field, source);
            }
        }
    }

    /// Declared `Option<fn(..)>` / `Option<fn-alias>`: the family PBC can be
    /// nullable. `spelling_is_fn_ptr_alias` peels `Option`, so a bare alias
    /// must not reach this path.
    fn harvested_fnptr_field_is_nullable(ty: &str) -> bool {
        crate::annotator::bookkeeper::is_option_fn_type_spelling(ty)
            || (majit_ir::descr::option_payload_spelling(ty).is_some()
                && majit_ir::descr::spelling_is_fn_ptr_alias(ty))
    }

    /// FnPtr-field families that leftover `pbc_call` substituted a failed
    /// member into. Not a parallel family table: the keys are the same
    /// `(struct, field)` pairs `fnptr_field_families` already stores, and
    /// the flag lives on each member `FunctionDesc`.
    pub fn open_fnptr_field_families(&self) -> HashSet<(String, String)> {
        let rows = self.fnptr_field_families.borrow();
        rows.iter()
            .filter(|(_, _, members)| {
                members.iter().any(|path| {
                    let key = FunctionPathKey::from(path);
                    self.lookup_existing(&key)
                        .or_else(|| self.lookup(&key))
                        .is_some_and(|entry| {
                            entry.function_desc.borrow().fnptr_member_substituted()
                        })
                })
            })
            .map(|(struct_path, field, _)| (struct_path.clone(), field.clone()))
            .collect()
    }

    /// Get-or-construct the shared `(annotator, rtyper)` pair.
    ///
    /// First call constructs both from `self.bookkeeper`; subsequent
    /// calls return the cached pair, mirroring RPython's
    /// `Translator.buildannotator()` / `:buildrtyper()` cache
    /// (`translator.py — assert self.annotator is None;
    /// self.annotator = RPythonAnnotator(self, ...)`).  The
    /// `RPythonTyper::initialize_exceptiondata()` setup runs on
    /// construction so the first per-session caller does not need to
    /// remember it.
    pub fn ensure_session(
        &self,
    ) -> Result<
        (
            Rc<crate::annotator::annrpython::RPythonAnnotator>,
            Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
        ),
        crate::translator::rtyper::error::TyperError,
    > {
        if let Some((ann, rt)) = self.session.borrow().as_ref() {
            return Ok((ann.clone(), rt.clone()));
        }
        // Mirror `TranslationContext.buildannotator()` /
        // `buildrtyper()` (`translator.py`) which both
        // construct the slot value and assign it onto the
        // context (`self.annotator = ...`, `self.rtyper = ...`).
        //
        // We cannot call `tc.buildannotator()` directly here because
        // pyre shares the registry-owned `Bookkeeper` with the
        // annotator (the registry pre-populates HostObjects /
        // FunctionDescs) and `buildannotator()` always constructs a
        // fresh bookkeeper.  TODO(buildannotator-bookkeeper-share):
        // manual construction here mirrors the upstream sequence —
        // assign `tc.annotator` / `tc.rtyper`
        // through `set_annotator` / `set_rtyper` so any downstream
        // caller observing `translator.annotator` /
        // `translator.rtyper` (e.g. `rpbc.py` / `rclass.py` policy
        // gating) sees the bound values.
        let translator = std::rc::Rc::new(crate::translator::translator::TranslationContext::new());
        let annotator = crate::annotator::annrpython::RPythonAnnotator::new_with_translator(
            Some(std::rc::Rc::clone(&translator)),
            None,
            Some(self.bookkeeper.clone()),
            false,
        );
        translator.set_annotator(std::rc::Rc::downgrade(&annotator));
        let rtyper = std::rc::Rc::new(crate::translator::rtyper::rtyper::RPythonTyper::new(
            &annotator,
        ));
        rtyper.initialize_exceptiondata()?;
        // rtyper.py — `self.exceptiondata.finish(self)` is the
        // prologue of `RPythonTyper.specialize()`.  In pyre's
        // incremental per-subject flow `specialize()` is not called as
        // a single driver; per-subject `specialize_more_blocks()` runs
        // instead (cutover.rs:specialize_legacy_graph_with_registry_
        // seed).  `finish_exceptiondata` registers the standard
        // exception class reprs once via `getclassrepr` (cached on
        // `rtyper.instance_reprs`), so we hoist it into the session
        // initializer here — the call is idempotent and must precede
        // the first per-subject specialize so exception types are
        // resolvable when block specialize hits a `raise` op.
        rtyper.finish_exceptiondata()?;
        // Session-prologue inheritance-id pass (rtyper.py:182 hoist,
        // analogue of the `rtype` task's `perform_normalizations` before
        // `specialize`).  Eagerly pre-register every registered
        // struct-root `ClassDef` — each call runs the full transitive
        // struct closure plus idempotent `Impossible`-guarded attr
        // projection, the same work the per-graph adapter front-runs via
        // `derive_subject_inputcells` — then run `assign_inheritance_ids`
        // ONCE so `classdef.minid`/`maxid` get a stable bracket BEFORE
        // any vtable materialises.  `ClassRepr.fill_vtable_root` bakes
        // `minid`/`maxid` as eager `Signed` constants into the
        // cross-graph-cached vtable, so the ids must never shift after
        // the first bake; a single pre-vtable pass over the complete
        // struct-root + standard-exception prefix (exceptions registered
        // by `finish_exceptiondata` just above) guarantees that for this
        // prefix.
        //
        // SCOPE LIMIT: this numbers ONLY the struct-root +
        // standard-exception prefix.  Classdefs minted mid-session
        // (`ClassDesc::pycall` instantiation, transitive base/call-family
        // `getuniqueclassdef`, exception exit-case classes,
        // `immutablevalue_hostobject`) are NOT numbered here.  An
        // append-safe such classdef (a baseless leaf — e.g. an
        // enum-variant transparent-ctor class) is numbered ON DEMAND by
        // `ClassesPBCRepr.redispatch_call` re-running
        // `assign_inheritance_ids`: that pass is now append-stable
        // (skip-if-numbered + append-only), so re-running it never re-sorts
        // or shifts an already-baked prefix id.  A fresh subclass of an
        // already-baked class is NOT append-safe (its bracket would need to
        // nest inside the parent's baked range); it stays unnumbered and
        // the per-graph path Skip-classifies it, exactly as before.
        for root in self.bookkeeper.struct_root_names() {
            // A malformed root must not abort the whole session — the
            // per-graph path Skip-classifies it later, mirroring the
            // populate path's `is_known_unported` tolerance.
            // The transparent handle is the same class as the object;
            // projecting its field row onto that classdef would mix the
            // handle layout with the payload.
            if self.bookkeeper.exception_carrier_handle_key(&root) {
                continue;
            }
            let _ = self.bookkeeper.getuniqueclassdef_for_struct_root(&root);
        }
        // Pre-mint enum variant subclasses so each `enum-base + variants`
        // subtree is numbered as one contiguous bracket by the single pass
        // below — a variant class minted lazily after the base's bracket is
        // baked would otherwise stay unnumbered (not append-safe) and
        // Skip-classify at its `ClassesPBCRepr` instantiation.
        self.bookkeeper.pre_register_enum_variant_classes();
        crate::translator::rtyper::normalizecalls::assign_inheritance_ids(&annotator);
        // After every struct-root `ClassDef` is interned, re-apply harvested
        // FnPtr-field `FunctionDesc` sources (`ClassDef.add_source_for_attribute`).
        // Intern of a family field leaves `s_ImpossibleValue`; a FunDecl
        // constant of a member annotates as `SomePBC([getdesc(func)])`.
        self.apply_fnptr_field_pbc_attrs();
        translator.set_rtyper(rtyper.clone());
        *self.session.borrow_mut() = Some((annotator.clone(), rtyper.clone()));
        Ok((annotator, rtyper))
    }

    /// The bookkeeper backing this registry — exposed so
    /// `specialize_legacy_graph_with_registry_returning_value_to_var`
    /// can pass the same bookkeeper to `RPythonAnnotator::new`, ensuring
    /// pre-registered entries are visible to the rtyper's `getdesc`
    /// lookup.
    pub fn bookkeeper(&self) -> &Rc<Bookkeeper> {
        &self.bookkeeper
    }

    /// Pure probe for identity questions.  Mirrors
    /// `extregistry.is_registered`, which never creates a desc.
    ///
    /// [`Self::lookup_same_callable`]: verbatim, then one crate-strip
    /// occupant iff that occupant is the same callable. Does not
    /// `materialize_residual_inst`, does not invoke `getdesc`, and
    /// does not fall back to leaf-match.
    pub fn lookup_existing(&self, key: &FunctionPathKey) -> Option<Rc<FunctionEntry>> {
        self.lookup_same_callable(key)
    }

    /// Interns the harvested family onto the bookkeeper
    /// (`executioncontext.py` `setllprofile`); each member goes through
    /// [`Self::lookup`], i.e. `bookkeeper.py` `getdesc`, so a funcobj the
    /// front end declared (registered on first lookup by `describe_declared_funcobj`)
    /// gets its one `FunctionDesc` rather than being dropped from the family.
    pub fn intern_profilefunc_family(&self) {
        let paths = crate::profilefunc_family::profilefunc_graphs();
        let spellings = crate::profilefunc_family::profilefunc_spellings();
        let mut descriptions = Vec::new();
        for path in &paths {
            let key = FunctionPathKey::from_segments(path.split("::").map(str::to_string));
            if let Some(entry) = self.lookup(&key) {
                descriptions.push(crate::annotator::description::DescEntry::function(
                    entry.function_desc.clone(),
                ));
            }
        }
        self.bookkeeper
            .set_profilefunc_family(descriptions, paths, spellings);
    }

    /// Look up an existing entry without creating one.  Returns
    /// `None` when the path has not yet been registered.
    ///
    /// First checks the canonical `entries` map; if that misses,
    /// resolves through `aliases` to the canonical key and re-reads.
    /// Mirrors RPython `Bookkeeper.getdesc(pyobj)`'s "obj_key direct
    /// lookup" plus alias indirection (`bookkeeper.py`).
    ///
    /// A path with no entry yet is handed to the [`Self::set_getdesc`]
    /// callback, which makes the entry of a function object seen after
    /// the registry was populated.  Identity questions that must not
    /// create a desc use [`Self::lookup_existing`].
    pub fn lookup(&self, key: &FunctionPathKey) -> Option<Rc<FunctionEntry>> {
        if let Some(entry) = self.lookup_same_callable(key) {
            return Some(entry);
        }
        // Identity miss: the stripped path is consulted only when it
        // names the same callable. `getdesc` / declared `f__inst_*`
        // keeps precedence (`describe_or_materialize_residual_inst`);
        // do not mint a template residual on the stripped spelling
        // ahead of that (`description.py FunctionDesc.cachedgraph`).
        if let Some(stripped) = self.strip_lookup_segments(key.segments()) {
            let stripped_key = key.with_segments(stripped);
            if stripped_key.segments() != key.segments()
                && self.stripped_names_same_callable(key, &stripped_key)
                && let Some(entry) = self.describe_or_materialize_residual_inst(&stripped_key)
            {
                return Some(entry);
            }
        }
        self.describe_or_materialize_residual_inst(key)
    }

    pub(crate) fn declare_generic_external(
        &self,
        key: FunctionPathKey,
        signature: Signature,
        can_be_none: bool,
        specialization: StubSpecialization,
    ) {
        self.generic_externals.borrow_mut().entry(key).or_insert((
            signature,
            can_be_none,
            specialization,
        ));
    }

    pub(crate) fn generic_external(
        &self,
        key: &FunctionPathKey,
    ) -> Option<(Signature, bool, StubSpecialization)> {
        self.generic_externals.borrow().get(key).cloned()
    }

    /// One identity rule for [`Self::lookup`] and [`Self::lookup_existing`].
    ///
    /// A stripped spelling hits an occupant iff
    /// [`occupant_is_same_callable`] (`bookkeeper.py Bookkeeper.getdesc`).
    fn lookup_same_callable(&self, key: &FunctionPathKey) -> Option<Rc<FunctionEntry>> {
        if let Some(entry) = self.lookup_registered(key) {
            return Some(entry);
        }
        let stripped = self.strip_lookup_segments(key.segments())?;
        if stripped.is_empty() || stripped.as_slice() == key.segments() {
            return None;
        }
        let stripped_key = key.with_segments(stripped);
        let occupant = self.lookup_registered(&stripped_key)?;
        self.strip_occupant_is_query_callable(key, &occupant, &stripped_key)
            .then_some(occupant)
    }

    fn strip_lookup_segments(&self, segments: &[String]) -> Option<Vec<String>> {
        let fields = self.bookkeeper.struct_fields.borrow();
        let callables = fields
            .as_ref()
            .map(|reg| reg.foreign_callables.as_slice())
            .unwrap_or(&[]);
        crate::local_crates::strip_alias_crate_prefix_with(segments, callables)
    }

    fn strip_occupant_is_query_callable(
        &self,
        query: &FunctionPathKey,
        occupant: &FunctionEntry,
        occupant_lookup_key: &FunctionPathKey,
    ) -> bool {
        let graphs = self.graphs.borrow();
        occupant_is_same_callable(graphs.as_ref(), query, occupant, occupant_lookup_key)
    }

    /// Stripped spelling names the query callable: an occupant that
    /// [`occupant_is_same_callable`] accepts, or an unregistered
    /// stripped path whose prefix is the local crate root of the same
    /// item (`crate::m::f` / `<localcrate>::m::f` / `m::f`).
    fn stripped_names_same_callable(
        &self,
        query: &FunctionPathKey,
        stripped_key: &FunctionPathKey,
    ) -> bool {
        if let Some(occupant) = self.lookup_registered(stripped_key) {
            let graphs = self.graphs.borrow();
            return occupant_is_same_callable(graphs.as_ref(), query, &occupant, stripped_key);
        }
        local_crate_same_item_path(query, stripped_key)
    }

    /// A declared `leaf__inst_*` funcobj (`FunctionDesc.cachedgraph`)
    /// wins over cloning the template stub (`annlowlevel.specialize` /
    /// `getfunctionptr`). `getdesc` is the exact path
    /// `describe_declared_funcobj` registered; a miss still copies the
    /// template so an inst key that GraphStore does not carry keeps a
    /// distinct callable.
    fn describe_or_materialize_residual_inst(
        &self,
        key: &FunctionPathKey,
    ) -> Option<Rc<FunctionEntry>> {
        if let Some(getdesc) = self.getdesc.borrow().clone()
            && let Some(entry) = getdesc(key)
        {
            return Some(entry);
        }
        self.materialize_residual_inst(key)
    }

    /// Bind a generic `dont_look_inside` residual instantiation to its
    /// own FunctionDesc.
    ///
    /// `residual_generic_fun_segments` names the call
    /// `leaf__inst_<types>` (`annlowlevel.specialize` /
    /// `getfunctionptr`); `collect_policy_opaque_fn_stubs_from_llbc`
    /// only registers the template FunDecl. Copy the template's
    /// residual signature, annotator stub graph, and funcobj onto this
    /// path so the caller can annotate, while the instantiation keeps a
    /// distinct callable identity.
    ///
    /// `func_with_new_name` copies `_annspecialcase_`. `newfuncdesc`
    /// then `FunctionDesc.specialize` / `pycall` still run
    /// `specialize_argtype` before the codewriter residualizes
    /// (`policy.py look_inside_graph`). Sharing the template stub
    /// `Rc` would `mergeinputargs` Instance ∪ Tuple on one startblock.
    ///
    /// `sourcetools.py func_with_new_name` copies `__dict__` (including
    /// `_jit_look_inside_`) onto the renamed function. `specialize.py
    /// default_specialize` then reads that attribute off
    /// `funcdesc.pyobj`. A blank `GraphFunc::new` would drop every hint
    /// and mint an `(AccessDirect, key)` graph for a
    /// `dont_look_inside` trait-default method.
    fn materialize_residual_inst(&self, key: &FunctionPathKey) -> Option<Rc<FunctionEntry>> {
        let template_segs = residual_inst_template_segments(key.segments())?;
        let template = self.lookup_residual_template(&template_segs)?;
        if let Some(existing) = self.lookup_registered(key) {
            return Some(existing);
        }
        let signature = template.function_desc.borrow().signature.clone();
        let pygraph = template.function_desc.borrow().source_template();
        let declared = template.declared_funcptr_type.borrow().clone();
        let annsignature = template.function_desc.borrow().annsignature.clone();
        let enforceargs = template.function_desc.borrow().declared_enforceargs();
        let residual_result = template.function_desc.borrow().residual_signature_result();
        let graph_func = template
            .host_object
            .user_function()?
            .with_new_name(key.name());
        let entry = self.get_or_register_with_func(key.clone(), signature.clone(), graph_func);
        if let Some(pygraph) = pygraph {
            // `copyvar` drops annotation. A bodyless external has no
            // body to re-flow (`register_external` /
            // `SomeExternalFunction.call`), so mint a fresh stub from
            // the template desc's `s_result` into the inst desc's
            // External slot.
            let minted =
                copy_or_mint_unique_graph(&pygraph, key.name(), signature, residual_result.clone());
            if let Some(s_result) = residual_result {
                entry.install_external_stub(minted, s_result);
            } else {
                entry.install_source_template(minted);
            }
        }
        *entry.declared_funcptr_type.borrow_mut() = declared;
        entry.function_desc.borrow_mut().annsignature = annsignature;
        if let Some(sig) = enforceargs {
            entry.function_desc.borrow().declare_enforceargs(sig);
        }
        Some(entry)
    }

    fn lookup_residual_template(&self, template_segs: &[String]) -> Option<Rc<FunctionEntry>> {
        let direct = FunctionPathKey::from_segments(template_segs.iter().cloned());
        if let Some(entry) = self.lookup_registered(&direct) {
            return Some(entry);
        }
        let mut roots = crate::local_crates::local_crate_roots();
        if !roots.iter().any(|root| root == "crate") {
            roots.push("crate".to_string());
        }
        for root in roots {
            let mut segs = Vec::with_capacity(template_segs.len() + 1);
            segs.push(root);
            segs.extend(template_segs.iter().cloned());
            if let Some(entry) = self.lookup_registered(&FunctionPathKey::from_segments(segs)) {
                return Some(entry);
            }
        }
        None
    }

    /// [`Self::lookup`] over the entries made so far.
    pub(crate) fn lookup_registered(&self, key: &FunctionPathKey) -> Option<Rc<FunctionEntry>> {
        let entry = self.entries.borrow().get(key).cloned();
        if entry.is_some() {
            return entry;
        }
        let canonical = self.aliases.borrow().get(key).cloned()?;
        self.entries.borrow().get(&canonical).cloned()
    }

    /// Already-registered GraphStore alias of `key`'s funcobj, if any.
    /// `Bookkeeper.getdesc(pyobj)`: every spelling of one GraphKey is
    /// one FunctionDesc. [`GraphStore::alias_paths`] is that set.
    /// Reuse only when the occupant is the same callable
    /// ([`occupant_is_same_callable`]).
    pub(crate) fn existing_graphstore_registered(
        &self,
        key: &FunctionPathKey,
    ) -> Option<Rc<FunctionEntry>> {
        let graphs = self.graphs.borrow();
        let store = graphs.as_ref()?;
        for alias in store.alias_paths(&key.to_call_path()) {
            let alias_key = FunctionPathKey::from(&alias);
            if let Some(entry) = self.lookup_registered(&alias_key)
                && occupant_is_same_callable(Some(store), key, &entry, &alias_key)
            {
                return Some(entry);
            }
        }
        None
    }

    /// The already-started session pair, without creating one.
    /// `None` until the first [`Self::ensure_session`] call.
    pub fn session_if_started(
        &self,
    ) -> Option<(
        Rc<crate::annotator::annrpython::RPythonAnnotator>,
        Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
    )> {
        self.session.borrow().clone()
    }

    /// Find the canonical entry whose `FunctionDesc.cache` or built
    /// source template holds a `PyGraph` wrapping exactly `graph`
    /// (flowspace graph identity). Used by the failed-subject-scope
    /// repair in `cutover` to map a poisoned shared callee graph back
    /// to its registry entry. Reads `_cache` (requested graphs) and the
    /// built code-object template; does not run a pending lift and does
    /// not insert `GraphCacheKey::None`.
    pub fn find_entry_with_cached_graph(
        &self,
        graph: &crate::flowspace::model::GraphRef,
    ) -> Option<(FunctionPathKey, Rc<FunctionEntry>)> {
        let entries = self.entries.borrow();
        let mut sorted_entries: Vec<_> = entries.iter().collect();
        // Pin HashMap order so the first matching cached graph is stable.
        sorted_entries.sort_by_cached_key(|(key, _)| key.segments().join("::"));
        for (key, entry) in sorted_entries {
            let fd = entry.function_desc.borrow();
            if fd
                .cache
                .borrow()
                .values()
                .any(|pg| Rc::ptr_eq(&pg.graph, graph))
            {
                return Some((key.clone(), entry.clone()));
            }
            if fd
                .built_source_template()
                .is_some_and(|pg| Rc::ptr_eq(&pg.graph, graph))
            {
                return Some((key.clone(), entry.clone()));
            }
        }
        None
    }

    /// Every key resolving to `canonical`'s entry: the canonical key
    /// itself plus all registered aliases pointing at it.
    pub fn keys_for_entry(&self, canonical: &FunctionPathKey) -> Vec<FunctionPathKey> {
        let mut aliases: Vec<FunctionPathKey> = self
            .aliases
            .borrow()
            .iter()
            .filter(|(_, c)| *c == canonical)
            .map(|(a, _)| a.clone())
            .collect();
        aliases.sort_by(|a, b| a.segments().cmp(b.segments()));
        let mut keys = vec![canonical.clone()];
        keys.extend(aliases);
        keys
    }

    /// The canonical `entries` key that owns `entry`, if this registry
    /// created it. Aliases resolve through [`Self::lookup_registered`];
    /// [`Self::alias`] needs the canonical key.
    pub(crate) fn canonical_key_of(&self, entry: &Rc<FunctionEntry>) -> Option<FunctionPathKey> {
        let entries = self.entries.borrow();
        let existing = entries.get(&entry.canonical_key)?;
        Rc::ptr_eq(existing, entry).then(|| entry.canonical_key.clone())
    }

    /// Same as [`Self::lookup`] with a narrowly-scoped cross-module
    /// leaf-match fallback for callsites whose verbatim path missed.
    ///
    /// Resolution order, in priority:
    ///
    /// 1. Verbatim literal lookup ([`Self::lookup`]) — the registered
    ///    `FunctionPathKey` hits this whenever the caller spelled the
    ///    callee under one of its registered aliases.
    /// 2. Cross-module leaf-match safety net — scan the registry for
    ///    free-function entries whose last segment equals the query
    ///    leaf.  A single match resolves; multiple matches resolve only
    ///    when they all point at the same `host_object` (alias cluster
    ///    of one source function).  PyPy has no equivalent of this
    ///    global scan — it is a PRE-EXISTING-ADAPTATION covering the
    ///    code paths where the caller spelled the alias under a
    ///    crate-level re-export threaded through `pub use`.  The
    ///    convergence check keeps the resolution unambiguous; the
    ///    `query_is_free_fn` filter keeps it from picking up
    ///    impl-method candidates that share the leaf.
    ///
    /// Restrictions match the codewriter-side leaf-match:
    ///
    /// - Only single-segment (`["bare"]`) or two-segment
    ///   (`["caller_module", "bare"]`) keys participate.  Three-plus-
    ///   segment paths are explicit qualifications and must NOT
    ///   fuzzy-match — they either resolve verbatim or surface as a
    ///   real registry miss.
    /// - Free-function entries only: the `HostObject` must satisfy
    ///   `is_user_function()`.  Method-shaped hosts (registered via
    ///   `[impl_type, method_name]` aliases) keep their identity
    ///   distinct from a same-leaf free function.
    /// - Multi-match aliases of the same source (identical
    ///   `host_object` Arc identity) converge on a single resolution.
    pub fn lookup_with_leaf_match(&self, key: &FunctionPathKey) -> Option<Rc<FunctionEntry>> {
        if let Some(entry) = self.lookup(key) {
            return Some(entry);
        }
        let segments = key.segments();
        if segments.is_empty() || segments.len() > 2 {
            return None;
        }
        let leaf = segments.last()?;
        // Free-fn vs impl-method shape disambiguator.  A free-fn query
        // path spells `[module_or_crate, fn_name]` where every pre-leaf
        // segment is snake_case (module conv); an impl-method path
        // spells `[..., ImplType, method_name]` where the segment
        // immediately preceding the leaf is the impl target type
        // (PascalCase by Rust naming conv).  When the query is a
        // free-fn shape but the registry has an unrelated impl-method
        // candidate sharing the leaf identifier (e.g. `OpRef::is_none`
        // colliding with free-fn `pyre_object::is_none`), the impl
        // candidate should be rejected — the callsite was already typed
        // by the caller as a non-method call.  Mirrors PyPy's bookkeeper
        // never confusing `is_none(obj)` with `obj.is_none()` because
        // `Constant.value` identity differs (free fn object vs bound
        // method object); pyre's segment-key carrier reproduces that
        // distinction structurally.
        let query_is_free_fn = segments
            .iter()
            .rev()
            .skip(1)
            .all(|s| !starts_with_uppercase(s));
        let entries_borrow = self.entries.borrow();
        let mut matches: Vec<(&FunctionPathKey, &Rc<FunctionEntry>)> = entries_borrow
            .iter()
            .filter(|(k, e)| {
                if !e.host_object.is_user_function() {
                    return false;
                }
                let cand_segs = k.segments();
                if cand_segs.last().map(|s| s != leaf).unwrap_or(true) {
                    return false;
                }
                if query_is_free_fn {
                    // Reject impl-method candidates: the segment
                    // immediately preceding the leaf is PascalCase
                    // (impl target type) while every earlier segment is
                    // snake_case (module path).
                    if cand_segs.len() >= 2
                        && let Some(impl_ty) = cand_segs.iter().rev().nth(1)
                        && starts_with_uppercase(impl_ty)
                    {
                        return false;
                    }
                } else {
                    // Impl-method-shaped query (`[Owner, leaf]`, pre-leaf
                    // PascalCase): the candidate must carry the query as
                    // a suffix.  Method resolution never crosses the
                    // owner-type boundary — upstream resolves through the
                    // receiver's `ClassDesc`, so a same-leaf method of a
                    // different type is a different desc.  Without this
                    // gate, an unregistered `[OwnerA, leaf]` query would
                    // capture the sole `[OwnerB, leaf]` registration.
                    if cand_segs.len() < segments.len()
                        || cand_segs[cand_segs.len() - segments.len()..] != *segments
                    {
                        return false;
                    }
                }
                true
            })
            .collect();
        // Pin HashMap order so a converged leaf match selects a stable entry.
        matches.sort_by_cached_key(|(key, _)| key.segments().join("::"));
        if matches.len() == 1 {
            return Some(matches[0].1.clone());
        }
        if !matches.is_empty() {
            // Multi-alias convergence: free-function registration
            // dual-publishes each graph under several segment-key
            // shapes (canonical + crate-stripped + alias).  When all
            // matches point at the same `host_object` identity
            // (`HostObject`'s `PartialEq` is Arc-pointer equality at
            // `flowspace/model.rs`), the alias cluster is
            // unambiguous.
            let first_host = matches[0].1.host_object.clone();
            let all_same = matches
                .iter()
                .all(|(_, entry)| entry.host_object == first_host);
            if all_same {
                return Some(matches[0].1.clone());
            }
        }
        None
    }

    /// Look up or insert. The first caller for a given path:
    ///
    /// 1. constructs a synthetic `GraphFunc` (`name` = `key.name()`,
    ///    empty Dict `globals` matching upstream `Constant(dict)`'s
    ///    "no globals attached" sentinel),
    /// 2. wraps it in `HostObject::new_user_function` so
    ///    `bookkeeper.getdesc` would dispatch through the
    ///    `is_user_function()` arm (`bookkeeper.rs`),
    /// 3. constructs `FunctionDesc::new(bookkeeper, Some(host),
    ///    name, signature, None, None)` with pyre's authoritative
    ///    parameter signature,
    /// 4. inserts `DescEntry::function(fd)` into `bookkeeper.descs`
    ///    keyed by `host_object`'s Arc identity so any later
    ///    `bookkeeper.getdesc(host_object)` short-circuits at the
    ///    cache lookup at upstream `bookkeeper.py`
    ///    (`try: return self.descs[obj_key]; except KeyError`).
    ///
    /// Subsequent callers receive the same `Rc<FunctionEntry>`
    /// (identity-cached, matching upstream `Bookkeeper.getdesc`'s
    /// "create once, share thereafter" contract at
    /// `bookkeeper.py`).
    ///
    /// Existing-entry identity is [`Self::lookup_registered`] (exact
    /// key plus `alias` rows), not the stripping [`Self::lookup`].
    /// `Bookkeeper.getdesc` keys by `Constant(pyobj)` identity; a
    /// `crate::m::f` spelling is the same callable only when populate
    /// registered it as an alias (`canonical_dedup_key` /
    /// `free_function_alias_paths`). Callsite resolution still uses
    /// [`Self::lookup`].
    ///
    /// Re-registration with a *different* `Signature` panics — upstream
    /// `description.py FunctionDesc.__init__` binds the signature
    /// to the underlying Python function object once at creation time,
    /// and a single `Constant(<function foo>)` cannot legally project
    /// to two distinct `FunctionDesc.signature` values.  Pyre's
    /// adapter must surface the conflict at the producer site rather
    /// than silently route the second caller through the first
    /// caller's signature.
    pub fn get_or_register(&self, key: FunctionPathKey, signature: Signature) -> Rc<FunctionEntry> {
        if let Some(existing) = self.lookup_registered(&key) {
            assert_eq!(
                existing.function_desc.borrow().signature,
                signature,
                "CallRegistry.get_or_register: conflicting signatures for \
                 FunctionPath {:?} — upstream description.py:205 \
                 FunctionDesc.__init__ binds the signature to the underlying \
                 Python function object once at creation time, so a single \
                 callable cannot legally project to two distinct signatures.",
                key.segments(),
            );
            existing
                .function_desc
                .borrow_mut()
                .record_funcobj_key(key.shared_path());
            return existing.clone();
        }
        // GraphStore aliases of one GraphKey are one funcobj
        // (`bookkeeper.py Bookkeeper.getdesc`). Harvest then Type-split
        // of the same GraphKey must reuse that FunctionDesc rather than
        // mint a second row.
        if let Some(existing) = self.existing_graphstore_registered(&key) {
            assert_eq!(
                existing.function_desc.borrow().signature,
                signature,
                "CallRegistry.get_or_register: conflicting signatures for \
                 FunctionPath {:?} — upstream description.py:205 \
                 FunctionDesc.__init__ binds the signature to the underlying \
                 Python function object once at creation time, so a single \
                 callable cannot legally project to two distinct signatures.",
                key.segments(),
            );
            if let Some(canonical) = self.canonical_key_of(&existing)
                && canonical != key
            {
                self.alias(key.clone(), &canonical);
            }
            existing
                .function_desc
                .borrow_mut()
                .record_funcobj_key(key.shared_path());
            return existing;
        }
        // `annlowlevel.specialize` / `getfunctionptr` name residual
        // instantiations `leaf__inst_<types>`. `lookup_registered` does
        // not strip a crate root (`bookkeeper.py` `getdesc` identity);
        // it also does not materialize. Minting `GraphFunc::new` would
        // drop `_annspecialcase_` (`specialize.py` `specialize_argtype`).
        if let Some(existing) = self.materialize_residual_inst(&key) {
            assert_eq!(
                existing.function_desc.borrow().signature,
                signature,
                "CallRegistry.get_or_register: conflicting signatures for \
                 FunctionPath {:?} — FunctionDesc.__init__ binds the \
                 signature to the underlying function object once at \
                 creation time, so a single callable cannot legally \
                 project to two distinct signatures.",
                key.segments(),
            );
            existing
                .function_desc
                .borrow_mut()
                .record_funcobj_key(key.shared_path());
            return existing;
        }
        // `bookkeeper.py Bookkeeper.getdesc`: a GraphStore funcobj already
        // has a FunctionDesc (`describe_declared_funcobj`). Minting
        // `GraphFunc::new(leaf)` here is a second pyobj; AccessDirect then
        // lands on a cache graph `warmspot.py check_access_directly_sanity`
        // does not put in `jit_graphs`.
        if let Some(getdesc) = self.getdesc.borrow().clone()
            && let Some(entry) = getdesc(&key)
        {
            assert_eq!(
                entry.function_desc.borrow().signature,
                signature,
                "CallRegistry.get_or_register: conflicting signatures for \
                 FunctionPath {:?} — FunctionDesc.__init__ binds the \
                 signature to the underlying function object once at \
                 creation time, so a single callable cannot legally \
                 project to two distinct signatures.",
                key.segments(),
            );
            entry
                .function_desc
                .borrow_mut()
                .record_funcobj_key(key.shared_path());
            return entry;
        }
        let name = key.name().to_string();
        // upstream `description.py FunctionDesc.__init__` reads
        // the signature directly; pyre's authoritative signature comes
        // from the `OpKind::Call` lowering site (function declaration's
        // parameter list).
        let graph_func = GraphFunc::new(
            name.clone(),
            // upstream `func.__globals__` defaults to an empty dict in
            // `description.py` test fixtures; pyre's synthetic
            // GraphFunc has no Python-runtime globals so we feed the
            // sentinel directly.
            Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
        );
        self.get_or_register_with_func(key, signature, graph_func)
    }

    /// Register the actual source callable metadata before annotating any
    /// caller. In particular `_annspecialcase_` and the native host evaluator
    /// belong to this canonical GraphFunc, not to an auxiliary result table
    /// or a second GraphFunc synthesized while lifting its body.
    pub fn get_or_register_with_func(
        &self,
        key: FunctionPathKey,
        signature: Signature,
        graph_func: GraphFunc,
    ) -> Rc<FunctionEntry> {
        if let Some(existing) = self.lookup_registered(&key) {
            assert_eq!(
                existing.function_desc.borrow().signature,
                signature,
                "conflicting source callable signatures"
            );
            assert_eq!(
                existing.host_object.user_function().map(|f| f.id),
                Some(graph_func.id),
                "source callable metadata must be installed before registration"
            );
            existing
                .function_desc
                .borrow_mut()
                .record_funcobj_key(key.shared_path());
            return existing;
        }
        let mut graph_func = graph_func;
        if graph_func.host_call.is_none()
            && graph_func.annspecialcase.as_deref() == Some("specialize:memo")
        {
            if let Some((keys, hook)) = self.memo_host_call.borrow().as_ref()
                && keys.iter().any(|identity| {
                    crate::local_crates::call_registry_funcobj_spellings_eq(
                        key.segments(),
                        identity.segments(),
                    )
                })
            {
                graph_func.host_call = Some(hook.clone());
            }
        }
        let host_object = HostObject::new_user_function(graph_func);
        let exception_object_result = is_exception_object_materializer(&key);
        let desc = self
            .bookkeeper
            .newfuncdesc_with_signature(&host_object, signature)
            .expect("invalid source callable descriptor metadata");
        let function_desc = desc.as_function().expect("function or memo descriptor");
        if exception_object_result {
            // These two `dont_look_inside` functions use raw pointers only
            // for Rust's one-word residual-call ABI.  Semantically they
            // return the normalized exception instance carried by
            // `OperationError`, which is an RPython `SomeInstance` and whose
            // low-level representation is still `OBJECTPTR`.
            //
            // Express that distinction through RPython's own `_signature_`
            // path (`description.py FunctionDesc.pycall`): arguments remain
            // unconstrained, while the result is the classdef-less root
            // instance.  This lets `op.type(evalue)` dispatch through
            // `InstanceRepr.rtype_type`, as it does upstream, without
            // inventing a `PtrRepr.rtype_type` operation that RPython does
            // not have.
            publish_exception_object_result_signature(&mut function_desc.borrow_mut());
        }
        // Pre-register in bookkeeper.descs so the rtyper's
        // getdesc(host_object) lookup short-circuits at the cache.
        self.bookkeeper
            .descs
            .borrow_mut()
            .insert(host_object.clone(), desc);
        function_desc
            .borrow_mut()
            .record_funcobj_key(key.shared_path());
        let entry = Rc::new(FunctionEntry {
            host_object,
            function_desc,
            declared_funcptr_type: RefCell::new(None),
            canonical_key: key.clone(),
        });
        self.entries.borrow_mut().insert(key, entry.clone());
        entry
    }

    /// Atomic register + source-template install — the contract pyre
    /// callsites actually require to reach the rtyper's `direct_call`
    /// chain without falling through to `FunctionDesc.buildgraph` /
    /// `translator.buildflowgraph` (which would fail on pyre's
    /// synthetic `GraphFunc`-without-`HostCode`).
    ///
    /// Bare `get_or_register` only inserts into `bookkeeper.descs`; a
    /// caller that forgets the matching `install_source_template` would
    /// register the FunctionDesc but leave `cachedgraph` without a
    /// code-object analogue, causing `pair_simple_call` to invoke
    /// `buildgraph` on the synthetic GraphFunc. Upstream's equivalent
    /// path (`Bookkeeper.getdesc(pyfunc) -> FunctionDesc`) guarantees
    /// the FunctionDesc is paired with a real Python `__code__` body
    /// that `buildflowgraph` can consume; pyre's port has no analogue
    /// so the template is mandatory. Producers should prefer this entry
    /// over the two-step pair to avoid the trap.
    ///
    /// `pygraph` is the lifted leaf body (`cutover::lift_callee_to_pygraph`).
    /// Re-registration with the same key replaces the source template
    /// and asserts on signature equality (same contract as
    /// [`Self::get_or_register`]).
    #[cfg(test)]
    pub fn register_callee(
        &self,
        key: FunctionPathKey,
        signature: Signature,
        pygraph: Rc<PyGraph>,
    ) -> Rc<FunctionEntry> {
        let entry = self.get_or_register(key, signature);
        entry.install_source_template(pygraph);
        entry
    }

    /// Register `alias_key` as an alternate spelling of `canonical_key`.
    ///
    /// RPython's `Bookkeeper.descs` is keyed by `Constant(<callable>)`
    /// identity (`bookkeeper.py`) — the same Python function
    /// object always yields the same `FunctionDesc` regardless of
    /// which `crate::foo` / `foo` addressing alias the caller spelled.
    /// Pyre's storage is keyed by `FunctionPathKey`, so when the
    /// producer (`lib.rs::analyze_*`) registers a free function under
    /// both its canonical path AND its `crate::`-prefixed alias, the
    /// populator must point both keys at the *same* canonical entry
    /// (otherwise the same callable acquires two `HostObject` Arc
    /// identities and two `FunctionDesc`s, which breaks upstream's
    /// "create once, share thereafter" contract at
    /// `bookkeeper.py`).
    ///
    /// `canonical_key` MUST already be registered (typically via
    /// [`Self::get_or_register`]).  Panics if the key is unknown, if
    /// `alias_key` is itself a canonical entry, or if `alias_key`
    /// already aliases to a different canonical key.
    pub fn alias(&self, alias_key: FunctionPathKey, canonical_key: &FunctionPathKey) {
        assert!(
            self.entries.borrow().contains_key(canonical_key),
            "CallRegistry.alias: canonical key {:?} is not registered",
            canonical_key.segments(),
        );
        assert!(
            !self.entries.borrow().contains_key(&alias_key),
            "CallRegistry.alias: alias key {:?} is already a canonical entry",
            alias_key.segments(),
        );
        if let Some(existing) = self.aliases.borrow().get(&alias_key) {
            assert_eq!(
                existing,
                canonical_key,
                "CallRegistry.alias: alias key {:?} already maps to a different canonical key",
                alias_key.segments(),
            );
            return;
        }
        if let Some(entry) = self.entries.borrow().get(canonical_key) {
            entry
                .function_desc
                .borrow_mut()
                .record_funcobj_key(alias_key.shared_path());
        }
        self.aliases
            .borrow_mut()
            .insert(alias_key, canonical_key.clone());
    }

    /// Number of canonical entries — one row per distinct callable
    /// identity.  Aliases do not count.  Diagnostic only.  Mirrors
    /// `len(Bookkeeper.descs)` (`bookkeeper.py`).
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.borrow().len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.entries.borrow().is_empty()
    }

    // `cached_pygraphs()` retired at Step 3 (2026-05-07).  The only
    // consumer was `seed_callee_blocks`, which itself was a
    // workaround for the missing `simple_call_SomeObject` dispatch.
    // RPython's annotator discovers callee bodies through `pycall ->
    // recursivecall -> addpendingblock` (description.py,
    // annrpython.py); pyre now matches that via Step 2's
    // dispatch registration.  Callers that need a callee's PyGraph
    // walk through `registry.lookup(key).function_desc.borrow().
    // cache.borrow()` directly.

    // The `value_to_var_by_key` and `constant_concretetypes_by_key`
    // side maps were retired at Issue 2.5 (2026-05-07).  They were
    // populated by `cutover::register_callees` / `populate_call_
    // registry_from_program` but had no production reader — the only
    // consumers were per-test invariants asserting the side-table
    // contents.  RPython parity: `Variable.concretetype` and
    // `Constant.concretetype` carry the per-variable / per-constant
    // LL type after specialise (`history.py` `same_constant`,
    // `model.py`); a parallel `FunctionPathKey -> Variable` side
    // map was a pyre-only divergence with no upstream peer.  Real
    // readers must consult `Variable.concretetype` directly through
    // the `PyGraph.graph` already cached on the `FunctionEntry.
    // function_desc.cache`.
}

/// Stem of a leaf produced by `residual_inst_suffix` (`helper_fnaddr.rs`).
///
/// `ll_dict_grow_trampoline__inst_K_V_S` → `Some("ll_dict_grow_trampoline")`.
/// The annotator looks up that template's residual stub
/// (`annlowlevel.specialize` shares the specialized graph's signature
/// with the declaration) and binds each instantiation to its own
/// FunctionDesc (`getfunctionptr`).
pub(crate) fn residual_inst_template_leaf(leaf: &str) -> Option<&str> {
    let (stem, rest) = leaf.split_once("__inst_")?;
    if stem.is_empty() || rest.is_empty() {
        return None;
    }
    Some(stem)
}

/// Rewrite a residual instantiation path to the template FunDecl path
/// `collect_policy_opaque_fn_stubs_from_llbc` registers.
fn residual_inst_template_segments(segments: &[String]) -> Option<Vec<String>> {
    let leaf = segments.last()?;
    let stem = residual_inst_template_leaf(leaf)?;
    let mut segs = segments.to_vec();
    *segs.last_mut()? = stem.to_string();
    Some(segs)
}

/// Rust naming convention shape check: PascalCase / leading-uppercase
/// idents are type / struct / enum names (impl method receivers); all-
/// snake_case idents are modules / functions / primitives.  Used by
/// [`CallRegistry::lookup_with_leaf_match`] to distinguish
/// `Type::method` candidates from `module::fn` candidates when the
/// query path's shape disagrees.
fn starts_with_uppercase(s: &str) -> bool {
    s.chars().next().is_some_and(|c| c.is_ascii_uppercase())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::description::GraphCacheKey;

    fn signature(arg_names: &[&str]) -> Signature {
        Signature::new(
            arg_names.iter().map(|s| s.to_string()).collect(),
            None,
            None,
        )
    }

    #[test]
    fn saturating_arith_registry_key_inserts_knowntype_before_leaf() {
        use crate::model::ValueType;
        let segs = ["core", "num", "<Impl>", "saturating_mul"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        let signed = saturating_arith_registry_key(&segs, &ValueType::Int)
            .expect("signed saturating_mul key");
        let unsigned = saturating_arith_registry_key(&segs, &ValueType::Unsigned)
            .expect("unsigned saturating_mul key");
        assert_eq!(
            signed.segments(),
            &["core", "num", "<Impl>", "int", "saturating_mul"]
        );
        assert_eq!(
            unsigned.segments(),
            &["core", "num", "<Impl>", "r_uint", "saturating_mul"]
        );
        assert_ne!(signed, unsigned);
        assert!(saturating_arith_registry_key(&segs, &ValueType::Bool).is_none());
        let other = ["core", "num", "<Impl>", "wrapping_mul"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        assert!(saturating_arith_registry_key(&other, &ValueType::Int).is_none());
    }

    #[test]
    fn lookup_returns_none_for_unregistered_path() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        assert!(
            registry
                .lookup(&FunctionPathKey::from_segments(["foo"]))
                .is_none(),
            "unregistered path must return None"
        );
        assert!(registry.is_empty());
    }

    #[test]
    fn lookup_existing_on_unregistered_key_returns_none_without_materializing() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let key = FunctionPathKey::from_segments(["foo"]);
        let before = registry.len();
        assert!(
            registry.lookup_existing(&key).is_none(),
            "unregistered path must return None"
        );
        assert_eq!(
            registry.len(),
            before,
            "lookup_existing must not create a registry entry"
        );
        assert!(registry.is_empty());
    }

    /// A crate-prefixed identity that is not registered must not bind to
    /// a stripped occupant of another callable (`Bookkeeper.getdesc`).
    #[test]
    fn lookup_existing_strip_does_not_bind_other_callable() {
        crate::local_crates::with_local_crate_root("c", || {
            let bk = Rc::new(Bookkeeper::new());
            let registry = CallRegistry::new(bk);
            let occupant_path = crate::parse::CallPath::from_segments(["mod", "f"]);
            let query_path = crate::parse::CallPath::from_segments(["c", "mod", "f"]);
            let mut store = crate::codewriter::call::GraphStore::default();
            store.insert(
                occupant_path.clone(),
                crate::model::FunctionGraph::new("f").with_funcobj_identity("mod::f"),
            );
            store.insert(
                query_path.clone(),
                crate::model::FunctionGraph::new("f").with_funcobj_identity("c::mod::f"),
            );
            registry.set_function_graphs(store);
            let occupant = registry.get_or_register(
                FunctionPathKey::from_segments(["mod", "f"]),
                signature(&["x"]),
            );
            let query = FunctionPathKey::from(&query_path);
            assert!(
                registry.lookup_existing(&query).is_none(),
                "unregistered crate-prefixed identity must not hit another callable's stripped occupant"
            );
            assert!(
                registry.lookup(&query).is_none(),
                "lookup must use the same identity rule as lookup_existing"
            );
            assert!(Rc::ptr_eq(
                &occupant,
                &registry
                    .lookup_registered(&FunctionPathKey::from_segments(["mod", "f"]))
                    .expect("occupant stays")
            ));
        });
    }

    /// `mod::f` registered, `crate::mod::f` the same GraphKey: both
    /// lookups hit (`Bookkeeper.getdesc`).
    #[test]
    fn lookup_crate_prefix_hits_same_graphkey() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let occupant_path = crate::parse::CallPath::from_segments(["mod", "f"]);
        let mut store = crate::codewriter::call::GraphStore::default();
        store.insert(
            occupant_path.clone(),
            crate::model::FunctionGraph::new("f").with_funcobj_identity("mod::f"),
        );
        registry.set_function_graphs(store);
        let occupant = registry.get_or_register(
            FunctionPathKey::from_segments(["mod", "f"]),
            signature(&["x"]),
        );
        let query = FunctionPathKey::from_segments(["crate", "mod", "f"]);
        occupant
            .function_desc
            .borrow_mut()
            .record_funcobj_key(query.shared_path());
        let existing = registry
            .lookup_existing(&query)
            .expect("same GraphKey must hit lookup_existing");
        let looked = registry
            .lookup(&query)
            .expect("same GraphKey must hit lookup");
        assert!(
            Rc::ptr_eq(&occupant, &existing) && Rc::ptr_eq(&occupant, &looked),
            "crate-prefixed spelling of the same GraphKey shares the FunctionDesc"
        );
    }

    /// GraphStore spelling `s` of function A, registry occupant B at `s`:
    /// registering A does not reuse B (`Bookkeeper.getdesc`).
    #[test]
    fn existing_graphstore_registered_does_not_reuse_unrelated_occupant() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let a_path = crate::parse::CallPath::from_segments(["mod", "a"]);
        let s_path = crate::parse::CallPath::from_segments(["mod", "s"]);
        let b_key = FunctionPathKey::from_segments(["mod", "b"]);
        let s_key = FunctionPathKey::from(&s_path);
        let a_key = FunctionPathKey::from(&a_path);
        let b = registry.get_or_register(b_key.clone(), signature(&["x"]));
        registry.alias(s_key.clone(), &b_key);
        let mut store = crate::codewriter::call::GraphStore::default();
        store.insert(
            a_path.clone(),
            crate::model::FunctionGraph::new("a").with_funcobj_identity("mod::a"),
        );
        store.share_path(s_path, &a_path);
        registry.set_function_graphs(store);
        assert!(
            Rc::ptr_eq(
                &b,
                &registry
                    .lookup_registered(&s_key)
                    .expect("B occupies spelling s")
            ),
            "s looks up B"
        );
        let a = registry.get_or_register(a_key.clone(), signature(&["x"]));
        assert!(
            !Rc::ptr_eq(&a, &b),
            "registering A must not reuse unrelated B at GraphStore spelling s"
        );
        assert!(Rc::ptr_eq(
            &a,
            &registry
                .lookup_registered(&a_key)
                .expect("A has its own entry")
        ));
    }

    /// `mod::f` is callable X, `crate::mod::f` is FunDecl Y's identity:
    /// both lookups miss X (`Bookkeeper.getdesc`).
    #[test]
    fn lookup_crate_prefix_misses_other_fun_decl_graphkey() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let x_path = crate::parse::CallPath::from_segments(["mod", "f"]);
        let y_path = crate::parse::CallPath::from_segments(["crate", "mod", "f"]);
        let mut store = crate::codewriter::call::GraphStore::default();
        store.insert(
            x_path.clone(),
            crate::model::FunctionGraph::new("f").with_funcobj_identity("mod::f"),
        );
        store.insert(
            y_path.clone(),
            crate::model::FunctionGraph::new("f").with_funcobj_identity("crate::mod::f"),
        );
        registry.set_function_graphs(store);
        let x = registry.get_or_register(
            FunctionPathKey::from_segments(["mod", "f"]),
            signature(&["x"]),
        );
        let occupant = x.clone();
        registry.set_getdesc(Rc::new(move |key| {
            // `describe_declared_funcobj` of the stripped occupant.
            // lookup must not consult getdesc on that stripped key
            // after an identity miss.
            (key.segments() == ["mod".to_string(), "f".to_string()].as_slice())
                .then(|| occupant.clone())
        }));
        let query = FunctionPathKey::from(&y_path);
        assert!(
            registry
                .lookup_existing(&query)
                .is_none_or(|entry| !Rc::ptr_eq(&entry, &x)),
            "Y's identity must not hit X through crate-strip"
        );
        assert!(
            registry
                .lookup(&query)
                .is_none_or(|entry| !Rc::ptr_eq(&entry, &x)),
            "lookup must use the same identity rule as lookup_existing"
        );
    }

    #[test]
    fn lookup_hits_a_stripped_local_crate_prefix() {
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let bk = Rc::new(Bookkeeper::new());
            let registry = CallRegistry::new(bk);
            let registered = registry.get_or_register(
                FunctionPathKey::from_segments(["call", "call_with_kwargs_in_ctx_impl"]),
                signature(&["ctx", "callable"]),
            );
            registered.function_desc.borrow_mut().record_funcobj_key(
                FunctionPathKey::from_segments([
                    "pyre_interpreter",
                    "call",
                    "call_with_kwargs_in_ctx_impl",
                ])
                .shared_path(),
            );
            let crate_hit = registry
                .lookup(&FunctionPathKey::from_segments([
                    "crate",
                    "call",
                    "call_with_kwargs_in_ctx_impl",
                ]))
                .expect("`crate::` callsite must share the stripped FunctionDesc");
            let local_hit = registry
                .lookup(&FunctionPathKey::from_segments([
                    "pyre_interpreter",
                    "call",
                    "call_with_kwargs_in_ctx_impl",
                ]))
                .expect("local-crate callsite must share the stripped FunctionDesc");
            assert!(
                Rc::ptr_eq(&registered, &crate_hit) && Rc::ptr_eq(&registered, &local_hit),
                "stripped lookup must return the same FunctionEntry"
            );
        });
    }

    #[test]
    fn residual_inst_template_leaf_strips_instantiation_suffix() {
        assert_eq!(
            residual_inst_template_leaf("ll_dict_grow_trampoline__inst_i64_PyObject_IntKeyHasher"),
            Some("ll_dict_grow_trampoline")
        );
        assert_eq!(residual_inst_template_leaf("ll_dict_grow_trampoline"), None);
        assert_eq!(residual_inst_template_leaf("__inst_i64"), None);
    }

    #[test]
    fn lookup_materializes_residual_inst_from_template_stub() {
        crate::local_crates::with_local_crate_root("pyre_object", || {
            let bk = Rc::new(Bookkeeper::new());
            let registry = CallRegistry::new(bk);
            let template_sig = signature(&["d"]);
            let template = registry.get_or_register(
                FunctionPathKey::from_segments([
                    "pyre_object",
                    "rordereddict",
                    "ll_dict_grow_trampoline",
                ]),
                template_sig.clone(),
            );
            let identity = registry
                .lookup(&FunctionPathKey::from_segments([
                    "rordereddict",
                    "ll_dict_grow_trampoline__inst_IdentityKey_PyObject_RandomState",
                ]))
                .expect("crate-stripped residual inst must bind the template stub");
            let ints = registry
                .lookup(&FunctionPathKey::from_segments([
                    "rordereddict",
                    "ll_dict_grow_trampoline__inst_i64_PyObject_IntKeyHasher",
                ]))
                .expect("second instantiation must bind its own FunctionDesc");
            assert_eq!(
                identity.function_desc.borrow().signature,
                template_sig,
                "instantiation shares the template residual signature"
            );
            assert!(
                !Rc::ptr_eq(&identity, &template) && !Rc::ptr_eq(&ints, &template),
                "getfunctionptr identity is per instantiation"
            );
            assert!(
                !Rc::ptr_eq(&identity, &ints),
                "distinct instantiations must not share a FunctionDesc"
            );
            let again = registry
                .lookup(&FunctionPathKey::from_segments([
                    "rordereddict",
                    "ll_dict_grow_trampoline__inst_IdentityKey_PyObject_RandomState",
                ]))
                .expect("repeat lookup");
            assert!(
                Rc::ptr_eq(&identity, &again),
                "repeat lookup must keep the instantiation FunctionDesc"
            );
            assert!(
                registry
                    .lookup(&FunctionPathKey::from_segments([
                        "rordereddict",
                        "missing_helper__inst_i64",
                    ]))
                    .is_none(),
                "a residual inst with no template stub stays unregistered"
            );
        });
    }

    /// `annlowlevel.specialize` / `getfunctionptr` mint a distinct
    /// FunctionDesc per residual instantiation. That copy must keep the
    /// template funcobj's `_jit_look_inside_` so `specialize.py
    /// default_specialize` strips `access_directly` instead of creating
    /// an `(AccessDirect, key)` graph.
    #[test]
    fn residual_inst_of_dont_look_inside_template_strips_access_directly() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let template_sig = signature(&["self"]);
        let mut template_func = GraphFunc::new(
            "dispatch",
            Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
        );
        template_func._jit_look_inside_ = Some(false);
        template_func._jit_unroll_safe_ = true;
        let template = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["TraitOps", "dispatch"]),
            template_sig.clone(),
            template_func,
        );
        template.install_source_template(make_pygraph("dispatch", template_sig.clone()));

        let inst = registry
            .lookup(&FunctionPathKey::from_segments([
                "TraitOps",
                "dispatch__inst_Receiver",
            ]))
            .expect("residual inst binds the template stub");
        let inst_func = inst
            .host_object
            .user_function()
            .expect("residual inst HostObject is a user function");
        assert_eq!(
            inst_func._jit_look_inside_,
            Some(false),
            "func_with_new_name copies `_jit_look_inside_` onto the inst desc"
        );
        assert!(
            inst_func._jit_unroll_safe_,
            "func_with_new_name copies every funcobj hint, not only look-inside"
        );

        let mut flags = std::collections::BTreeMap::new();
        flags.insert("access_directly".into(), true);
        let mut inputcells = vec![Some(SomeValue::Instance(SomeInstance::new(
            None, false, flags,
        )))];
        let graph = inst
            .function_desc
            .borrow()
            .specialize(&mut inputcells, None)
            .unwrap()
            .expect_graph()
            .unwrap();
        assert!(!graph.access_directly.get());
        assert!(
            inst.function_desc
                .borrow()
                .cached_access_direct_none()
                .is_none()
        );
        assert!(
            !inst
                .function_desc
                .borrow()
                .cache
                .borrow()
                .keys()
                .any(GraphCacheKey::is_access_direct)
        );
        match &inputcells[0] {
            Some(SomeValue::Instance(cell)) => {
                assert!(!cell.flags.contains_key("access_directly"))
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
    }

    #[test]
    fn lookup_hits_a_stripped_foreign_body_crate_prefix() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.note_foreign_body_callable("core", "num::<Impl>::div_ceil");
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);
        let occupant_path = crate::parse::CallPath::from_segments(["num", "<Impl>", "div_ceil"]);
        let query_path =
            crate::parse::CallPath::from_segments(["core", "num", "<Impl>", "div_ceil"]);
        let mut store = crate::codewriter::call::GraphStore::default();
        store.insert(
            occupant_path.clone(),
            crate::model::FunctionGraph::new("div_ceil")
                .with_funcobj_identity("num::<Impl>::div_ceil"),
        );
        store.share_path(query_path.clone(), &occupant_path);
        registry.set_function_graphs(store);
        let registered = registry.get_or_register(
            FunctionPathKey::from_segments(["num", "<Impl>", "div_ceil"]),
            signature(&["self", "rhs"]),
        );
        let crate_hit = registry
            .lookup(&FunctionPathKey::from_segments([
                "core", "num", "<Impl>", "div_ceil",
            ]))
            .expect("harvested foreign callable must share the stripped FunctionDesc");
        assert!(
            Rc::ptr_eq(&registered, &crate_hit),
            "stripped lookup must return the same FunctionEntry"
        );
    }

    /// Harvested foreign crate root is not a local-crate DefPath
    /// alias (`bookkeeper.py Bookkeeper.getdesc`). Missing GraphStore
    /// and an unrecorded identity are not a hit.
    #[test]
    fn lookup_stripped_harvested_foreign_prefix_misses_without_identity() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.note_foreign_body_callable("core", "num::<Impl>::div_ceil");
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);
        let _occupant = registry.get_or_register(
            FunctionPathKey::from_segments(["num", "<Impl>", "div_ceil"]),
            signature(&["self", "rhs"]),
        );
        assert!(
            registry
                .lookup_existing(&FunctionPathKey::from_segments([
                    "core", "num", "<Impl>", "div_ceil",
                ]))
                .is_none(),
            "harvested foreign strip without GraphKey or recorded identity must miss"
        );
        assert!(
            registry
                .lookup(&FunctionPathKey::from_segments([
                    "core", "num", "<Impl>", "div_ceil",
                ]))
                .is_none(),
            "lookup must use the same identity rule as lookup_existing"
        );
    }

    /// Declared `f__inst_*` from `getdesc` wins over cloning the
    /// template on a crate-stripped inst spelling
    /// (`describe_or_materialize_residual_inst`).
    #[test]
    fn lookup_declared_inst_wins_over_stripped_residual_template() {
        crate::local_crates::with_local_crate_root("c", || {
            let bk = Rc::new(Bookkeeper::new());
            let registry = CallRegistry::new(bk);
            let template_sig = signature(&["x"]);
            let _template = registry.get_or_register(
                FunctionPathKey::from_segments(["mod", "f"]),
                template_sig.clone(),
            );
            let declared = registry.get_or_register(
                FunctionPathKey::from_segments(["declared", "f__inst_i64"]),
                template_sig,
            );
            let occupant = declared.clone();
            registry.set_getdesc(Rc::new(move |key| {
                (key.segments() == ["mod".to_string(), "f__inst_i64".to_string()].as_slice())
                    .then(|| occupant.clone())
            }));
            let looked = registry
                .lookup(&FunctionPathKey::from_segments(["c", "mod", "f__inst_i64"]))
                .expect("declared inst must win over a template residual");
            assert!(
                Rc::ptr_eq(&declared, &looked),
                "getdesc declared f__inst_* keeps precedence on the stripped path"
            );
        });
    }

    /// Two callables whose crate-stripped spellings collide and whose
    /// GraphKeys differ are not the same funcobj (`Bookkeeper.getdesc`).
    #[test]
    fn occupant_is_same_callable_rejects_stripped_spelling_when_graphkeys_differ() {
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            crate::local_crates::with_local_crate_root("pyre_module", || {
                let bk = Rc::new(Bookkeeper::new());
                let registry = CallRegistry::new(bk);
                let interp_path =
                    crate::parse::CallPath::from_segments(["pyre_interpreter", "module", "x", "f"]);
                let module_path =
                    crate::parse::CallPath::from_segments(["pyre_module", "module", "x", "f"]);
                let stripped = crate::parse::CallPath::from_segments(["module", "x", "f"]);
                let interp_key = FunctionPathKey::from(&interp_path);
                let module_key = FunctionPathKey::from(&module_path);
                let stripped_key = FunctionPathKey::from(&stripped);
                let interp = registry.get_or_register(interp_key.clone(), signature(&["x"]));
                let module = registry.get_or_register(module_key.clone(), signature(&["x"]));
                let mut store = crate::codewriter::call::GraphStore::default();
                store.insert(
                    interp_path.clone(),
                    crate::model::FunctionGraph::new("f")
                        .with_funcobj_identity("pyre_interpreter::module::x::f"),
                );
                store.insert(
                    module_path.clone(),
                    crate::model::FunctionGraph::new("f")
                        .with_funcobj_identity("pyre_module::module::x::f"),
                );
                store.share_path(stripped.clone(), &module_path);
                assert_ne!(
                    store.key_for(&interp_path),
                    store.key_for(&module_path),
                    "fixture GraphKeys must differ"
                );
                assert_eq!(
                    store.key_for(&stripped),
                    store.key_for(&module_path),
                    "stripped spelling names the pyre_module funcobj"
                );
                assert!(
                    !occupant_is_same_callable(Some(&store), &stripped_key, &interp, &interp_key),
                    "recorded crate-stripped spelling must not override unequal GraphKeys"
                );
                assert!(
                    !occupant_is_same_callable(Some(&store), &interp_key, &module, &module_key),
                    "unequal GraphKeys are distinct callables"
                );
                assert!(
                    occupant_is_same_callable(Some(&store), &stripped_key, &module, &module_key),
                    "stripped spelling of the matching GraphKey is that callable"
                );
            });
        });
    }

    /// Occupant records the query identity; query has a GraphKey,
    /// occupant does not. `(Some, None)` with recorded identity is a hit.
    #[test]
    fn lookup_stripped_occupant_records_identity_without_occupant_graphkey() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.note_foreign_body_callable("core", "num::<Impl>::div_ceil");
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);
        let query_path =
            crate::parse::CallPath::from_segments(["core", "num", "<Impl>", "div_ceil"]);
        let mut store = crate::codewriter::call::GraphStore::default();
        store.insert(
            query_path.clone(),
            crate::model::FunctionGraph::new("div_ceil")
                .with_funcobj_identity("core::num::<Impl>::div_ceil"),
        );
        registry.set_function_graphs(store);
        let occupant = registry.get_or_register(
            FunctionPathKey::from_segments(["num", "<Impl>", "div_ceil"]),
            signature(&["self", "rhs"]),
        );
        occupant
            .function_desc
            .borrow_mut()
            .record_funcobj_key(FunctionPathKey::from(&query_path).shared_path());
        let looked = registry
            .lookup(&FunctionPathKey::from(&query_path))
            .expect("recorded identity hits the graphless occupant");
        assert!(
            Rc::ptr_eq(&occupant, &looked),
            "occupant that records the query identity is that callable"
        );
    }

    /// `pyre_interpreter::pycode::f` and `pycode::f` are one DefPath
    /// (`bookkeeper.py Bookkeeper.getdesc`). GraphStore holds the
    /// stripped spelling; the crate prefix is a lookup alias.
    #[test]
    fn lookup_stripped_local_crate_hits_graphstore_stripped_occupant() {
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let bk = Rc::new(Bookkeeper::new());
            let registry = CallRegistry::new(bk);
            let stripped =
                crate::parse::CallPath::from_segments(["pycode", "w_code_firstlineno_raw"]);
            let query = crate::parse::CallPath::from_segments([
                "pyre_interpreter",
                "pycode",
                "w_code_firstlineno_raw",
            ]);
            let mut store = crate::codewriter::call::GraphStore::default();
            store.insert(
                stripped.clone(),
                crate::model::FunctionGraph::new("w_code_firstlineno_raw"),
            );
            registry.set_function_graphs(store);
            let occupant =
                registry.get_or_register(FunctionPathKey::from(&stripped), signature(&["w_code"]));
            occupant
                .function_desc
                .borrow_mut()
                .record_funcobj_key(FunctionPathKey::from(&query).shared_path());
            let looked = registry
                .lookup(&FunctionPathKey::from(&query))
                .expect("local crate DefPath names the GraphStore occupant");
            assert!(
                Rc::ptr_eq(&occupant, &looked),
                "crate-prefixed query is the same callable as the stripped graph"
            );
        });
    }

    /// Two local crates each own `m::f`. A query of crate_b's item must
    /// not bind crate_a's occupant stored under the stripped spelling
    /// (`bookkeeper.py Bookkeeper.getdesc`).
    #[test]
    fn lookup_does_not_bind_other_local_crate_same_item_path() {
        crate::local_crates::with_local_crate_root("crate_a", || {
            crate::local_crates::with_local_crate_root("crate_b", || {
                fn assert_crate_b_misses(registry: &CallRegistry, occupant: &Rc<FunctionEntry>) {
                    let query = FunctionPathKey::from_segments(["crate_b", "m", "f"]);
                    assert!(
                        registry
                            .lookup_existing(&query)
                            .is_none_or(|entry| !Rc::ptr_eq(&entry, occupant)),
                        "crate_b::m::f must not bind crate_a's occupant stored under m::f"
                    );
                    let crate_a = FunctionPathKey::from_segments(["crate_a", "m", "f"]);
                    let hit = registry
                        .lookup_existing(&crate_a)
                        .expect("crate_a::m::f names the occupant");
                    assert!(
                        Rc::ptr_eq(&hit, occupant),
                        "occupant's recorded crate still binds"
                    );
                }

                let bk = Rc::new(Bookkeeper::new());
                let registry = CallRegistry::new(bk);
                let occupant = registry.get_or_register(
                    FunctionPathKey::from_segments(["m", "f"]),
                    signature(&["x"]),
                );
                occupant.function_desc.borrow_mut().record_funcobj_key(
                    FunctionPathKey::from_segments(["crate_a", "m", "f"]).shared_path(),
                );
                assert_crate_b_misses(&registry, &occupant);

                let stripped = crate::parse::CallPath::from_segments(["m", "f"]);
                let mut store = crate::codewriter::call::GraphStore::default();
                store.insert(
                    stripped,
                    crate::model::FunctionGraph::new("f").with_funcobj_identity("crate_a::m::f"),
                );
                registry.set_function_graphs(store);
                assert_crate_b_misses(&registry, &occupant);
                registry.release_source_graphs();
                assert_crate_b_misses(&registry, &occupant);
            });
        });
    }

    /// `(Some, None)` without a recorded identity is not a local-crate
    /// DefPath hit (`bookkeeper.py Bookkeeper.getdesc`).
    #[test]
    fn lookup_stripped_local_crate_misses_graphless_occupant_without_recorded_identity() {
        crate::local_crates::with_local_crate_root("c", || {
            let bk = Rc::new(Bookkeeper::new());
            let registry = CallRegistry::new(bk);
            let query_path = crate::parse::CallPath::from_segments(["c", "mod", "f"]);
            let mut store = crate::codewriter::call::GraphStore::default();
            store.insert(
                query_path.clone(),
                crate::model::FunctionGraph::new("f").with_funcobj_identity("c::mod::f"),
            );
            registry.set_function_graphs(store);
            let occupant = registry.get_or_register(
                FunctionPathKey::from_segments(["mod", "f"]),
                signature(&["x"]),
            );
            let query = FunctionPathKey::from(&query_path);
            assert!(
                registry.lookup_existing(&query).is_none(),
                "graphless occupant without recorded identity must miss"
            );
            if let Some(looked) = registry.lookup(&query) {
                assert!(
                    !Rc::ptr_eq(&occupant, &looked),
                    "lookup must not return the graphless occupant"
                );
            }
        });
    }

    #[test]
    fn lookup_does_not_strip_unharvested_foreign_crate() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.note_foreign_body_callable("core", "num::<Impl>::div_ceil");
        bk.set_struct_fields(Rc::new(fields));
        let registry = CallRegistry::new(bk);
        let _div_ceil = registry.get_or_register(
            FunctionPathKey::from_segments(["num", "<Impl>", "div_ceil"]),
            signature(&["self", "rhs"]),
        );
        let _transmute = registry.get_or_register(
            FunctionPathKey::from_segments(["mem", "transmute"]),
            signature(&["src"]),
        );
        assert!(
            registry
                .lookup(&FunctionPathKey::from_segments([
                    "core",
                    "mem",
                    "transmute",
                ]))
                .is_none(),
            "an Opaque foreign FunDecl must not strip its crate prefix even when another core body is harvested"
        );
    }

    #[test]
    fn residual_inst_argtype_dont_look_inside_splits_instance_and_tuple() {
        // `func_with_new_name` copies `_annspecialcase_`, so each
        // `leaf__inst_*` FunctionDesc still `specialize_argtype`s
        // (`description.py FunctionDesc.specialize` / `annrpython.py
        // pycall`) before `policy.py look_inside_graph` residualizes.
        crate::local_crates::with_local_crate_root("pyre_object", || {
            use crate::annotator::argument::ArgumentsForTranslation;
            use crate::annotator::classdesc::ClassDef;
            use crate::annotator::model::{SomeInteger, SomeTuple};
            use crate::annotator::policy::Specializer;

            let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
            let registry = CallRegistry::new(ann.bookkeeper.clone());
            let mut func = GraphFunc::new(
                "gc_alloc_young_storage_box",
                Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
            );
            func.annspecialcase = Some("specialize:argtype(0)".into());
            func._jit_look_inside_ = Some(false);
            let sig = signature(&["value", "tid"]);
            let template = registry.get_or_register_with_func(
                FunctionPathKey::from_segments([
                    "pyre_object",
                    "gc_storage",
                    "gc_alloc_young_storage_box",
                ]),
                sig.clone(),
                func,
            );
            template.install_external_stub(
                stub_pygraph_with_formals(
                    "pyre_object::gc_storage::gc_alloc_young_storage_box",
                    sig.clone(),
                ),
                SomeValue::Impossible,
            );

            let inst_entry = registry
                .lookup(&FunctionPathKey::from_segments([
                    "gc_storage",
                    "gc_alloc_young_storage_box__inst_RDict_u32",
                ]))
                .expect("RDict residual inst");
            let tuple_entry = registry
                .lookup(&FunctionPathKey::from_segments([
                    "gc_storage",
                    "gc_alloc_young_storage_box__inst_tuple_u32",
                ]))
                .expect("tuple residual inst");
            assert!(
                matches!(
                    inst_entry.function_desc.borrow().specializer.as_ref(),
                    Some(Specializer::Argtype { parms }) if parms == &[0]
                ),
                "materialize_residual_inst must copy specialize:argtype"
            );
            let inst_none = inst_entry
                .function_desc
                .borrow()
                .source_template()
                .expect("inst stub");
            let tuple_none = tuple_entry
                .function_desc
                .borrow()
                .source_template()
                .expect("tuple stub");
            assert!(
                !Rc::ptr_eq(&inst_none, &tuple_none),
                "instantiations must not share the template stub Rc"
            );

            let inst = SomeValue::Instance(SomeInstance::new(
                Some(ClassDef::new_standalone("rordereddict::RDict", None)),
                false,
                std::collections::BTreeMap::new(),
            ));
            let tuple = SomeValue::Tuple(SomeTuple::new(vec![SomeValue::Integer(
                SomeInteger::default(),
            )]));
            let tid = SomeValue::Integer(SomeInteger::default());
            inst_entry
                .function_desc
                .borrow()
                .pycall(
                    None,
                    &ArgumentsForTranslation::new(
                        vec![Some(inst.clone()), Some(tid.clone())],
                        None,
                        None,
                    ),
                    &SomeValue::Impossible,
                    None,
                )
                .expect("instance pycall");
            inst_entry
                .function_desc
                .borrow()
                .pycall(
                    None,
                    &ArgumentsForTranslation::new(vec![Some(tuple.clone()), Some(tid)], None, None),
                    &SomeValue::Impossible,
                    None,
                )
                .expect("tuple pycall");
            let g_inst = inst_entry
                .function_desc
                .borrow()
                .specialize(
                    &mut vec![Some(inst), Some(SomeValue::Integer(SomeInteger::default()))],
                    None,
                )
                .expect("instance specialize")
                .expect_graph()
                .unwrap();
            let g_tuple = inst_entry
                .function_desc
                .borrow()
                .specialize(
                    &mut vec![
                        Some(tuple),
                        Some(SomeValue::Integer(SomeInteger::default())),
                    ],
                    None,
                )
                .expect("tuple specialize")
                .expect_graph()
                .unwrap();
            assert!(!Rc::ptr_eq(&g_inst, &g_tuple));
        });
    }

    #[test]
    fn get_or_register_residual_inst_keeps_template_argtype() {
        // `get_or_register` keys by callable identity (`bookkeeper.py
        // Bookkeeper.getdesc`) and must not strip a crate root. An
        // `__inst_` spelling is still `annlowlevel.specialize` /
        // `getfunctionptr`: `materialize_residual_inst` copies
        // `_annspecialcase_` via `func_with_new_name`. A blank
        // `GraphFunc::new` would `default_specialize` and
        // `mergeinputargs` `SomeRustVec` ∪ `SomeList`.
        crate::local_crates::with_local_crate_root("pyre_object", || {
            use crate::annotator::argument::ArgumentsForTranslation;
            use crate::annotator::listdef::ListDef;
            use crate::annotator::model::{SomeInteger, SomeList, SomeRustVec};
            use crate::annotator::policy::Specializer;

            let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
            let registry = CallRegistry::new(ann.bookkeeper.clone());
            let mut func = GraphFunc::new(
                "gc_alloc_young_storage_box",
                Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
            );
            func.annspecialcase = Some("specialize:argtype(0)".into());
            func._jit_look_inside_ = Some(false);
            let sig = signature(&["value", "tid"]);
            let template = registry.get_or_register_with_func(
                FunctionPathKey::from_segments([
                    "pyre_object",
                    "gc_storage",
                    "gc_alloc_young_storage_box",
                ]),
                sig.clone(),
                func,
            );
            template.install_external_stub(
                stub_pygraph_with_formals(
                    "pyre_object::gc_storage::gc_alloc_young_storage_box",
                    sig.clone(),
                ),
                SomeValue::Impossible,
            );

            let inst_key = FunctionPathKey::from_segments([
                "gc_storage",
                "gc_alloc_young_storage_box__inst_tuple",
            ]);
            let inst_entry = registry.get_or_register(inst_key, sig.clone());
            assert!(
                matches!(
                    inst_entry.function_desc.borrow().specializer.as_ref(),
                    Some(Specializer::Argtype { parms }) if parms == &[0]
                ),
                "get_or_register of a residual inst must copy specialize:argtype"
            );

            let list = SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::default()),
                false,
                false,
            )));
            let rustvec =
                SomeValue::RustVec(SomeRustVec::new(SomeValue::Integer(SomeInteger::default())));
            let tid = SomeValue::Integer(SomeInteger::default());
            inst_entry
                .function_desc
                .borrow()
                .pycall(
                    None,
                    &ArgumentsForTranslation::new(
                        vec![Some(list.clone()), Some(tid.clone())],
                        None,
                        None,
                    ),
                    &SomeValue::Impossible,
                    None,
                )
                .expect("list pycall");
            inst_entry
                .function_desc
                .borrow()
                .pycall(
                    None,
                    &ArgumentsForTranslation::new(
                        vec![Some(rustvec.clone()), Some(tid)],
                        None,
                        None,
                    ),
                    &SomeValue::Impossible,
                    None,
                )
                .expect("rustvec pycall");
            let g_list = inst_entry
                .function_desc
                .borrow()
                .specialize(
                    &mut vec![Some(list), Some(SomeValue::Integer(SomeInteger::default()))],
                    None,
                )
                .expect("list specialize")
                .expect_graph()
                .unwrap();
            let g_vec = inst_entry
                .function_desc
                .borrow()
                .specialize(
                    &mut vec![
                        Some(rustvec),
                        Some(SomeValue::Integer(SomeInteger::default())),
                    ],
                    None,
                )
                .expect("rustvec specialize")
                .expect_graph()
                .unwrap();
            assert!(
                !Rc::ptr_eq(&g_list, &g_vec),
                "List and RustVec must not share the unique default graph"
            );
        });
    }

    #[test]
    fn get_or_register_does_not_reuse_bare_entry_for_crate_qualified_key() {
        // `get_or_register` must not strip a leading `crate` / local-crate
        // root: `Bookkeeper.getdesc` keys by `Constant(pyobj)` identity
        // (`bookkeeper.py`). Crate-qualified spellings of one callable
        // become the same desc only through `alias` (populate
        // `canonical_dedup_key` / GraphStore `free_function_alias_paths`)
        // or a recorded occupant identity (`funcobj_keys`).
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let bk = Rc::new(Bookkeeper::new());
            let registry = CallRegistry::new(bk);
            let sig = signature(&["x"]);
            let bare =
                registry.get_or_register(FunctionPathKey::from_segments(["m", "f"]), sig.clone());
            let crate_key = FunctionPathKey::from_segments(["crate", "m", "f"]);
            let crate_entry = registry.get_or_register(crate_key.clone(), sig.clone());
            assert!(
                !Rc::ptr_eq(&bare, &crate_entry),
                "get_or_register(crate::m::f) must not reuse the bare m::f entry"
            );
            let local_key = FunctionPathKey::from_segments(["pyre_interpreter", "m", "f"]);
            let local_entry = registry.get_or_register(local_key, sig.clone());
            assert!(
                !Rc::ptr_eq(&bare, &local_entry),
                "get_or_register(local_crate::m::f) must not reuse the bare m::f entry"
            );
            assert_eq!(registry.len(), 3);

            let other =
                registry.get_or_register(FunctionPathKey::from_segments(["n", "g"]), sig.clone());
            assert!(
                registry
                    .lookup(&FunctionPathKey::from_segments(["crate", "n", "g"]))
                    .is_none_or(|entry| !Rc::ptr_eq(&entry, &other)),
                "crate:: spelling without recorded occupant identity is not a hit"
            );

            let canonical = FunctionPathKey::from_segments(["p", "h"]);
            let aliased = registry.get_or_register(canonical.clone(), sig.clone());
            let alias = FunctionPathKey::from_segments(["crate", "p", "h"]);
            registry.alias(alias.clone(), &canonical);
            let via_alias = registry.get_or_register(alias, sig);
            assert!(
                Rc::ptr_eq(&aliased, &via_alias),
                "get_or_register must reuse a registered crate-qualified alias"
            );
            assert_eq!(registry.len(), 5);
        });
    }

    #[test]
    fn source_callable_keeps_memo_policy_evaluator_and_alias_identity() {
        use crate::annotator::description::SpecializeResult;
        use crate::annotator::model::SomeBool;
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let bk = ann.bookkeeper.clone();
        let registry = CallRegistry::new(bk.clone());
        let count = Arc::new(AtomicUsize::new(0));
        let called = count.clone();
        let mut func = GraphFunc::new(
            "memo_body",
            Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
        );
        func.annspecialcase = Some("specialize:memo".into());
        func.host_call = Some(HostCall(Arc::new(move |args| {
            called.fetch_add(1, Ordering::Relaxed);
            match args {
                [ConstValue::Bool(value)] => Ok(ConstValue::Int(if *value { 10 } else { 20 })),
                _ => Err("expected one bool".into()),
            }
        })));
        let key = FunctionPathKey::from_segments(["owner", "memo_body"]);
        let entry =
            registry.get_or_register_with_func(key.clone(), signature(&["value"]), func.clone());
        assert_eq!(entry.host_object.user_function().unwrap().id, func.id);
        let desc = bk.getdesc(&entry.host_object).unwrap();
        assert!(desc.as_func_entry().unwrap().is_memo());
        assert!(Rc::ptr_eq(
            &entry.function_desc,
            &desc.as_function().unwrap()
        ));
        let alias = FunctionPathKey::from_segments(["alias", "memo_body"]);
        registry.alias(alias.clone(), &key);
        assert!(Rc::ptr_eq(
            &entry,
            &registry.get_or_register(alias, signature(&["value"]))
        ));
        let mut args = vec![Some(SomeValue::Bool(SomeBool::new()))];
        let result = entry
            .function_desc
            .borrow()
            .specialize(&mut args, None)
            .unwrap();
        assert!(matches!(result, SpecializeResult::Annotation(_)));
        assert_eq!(count.load(Ordering::Relaxed), 2);
        entry
            .function_desc
            .borrow()
            .specialize(&mut args, None)
            .unwrap();
        assert_eq!(
            count.load(Ordering::Relaxed),
            2,
            "memo table owns cached results"
        );
    }

    #[test]
    fn source_memo_without_evaluator_is_not_silently_default_specialized() {
        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let registry = CallRegistry::new(ann.bookkeeper.clone());
        let mut func = GraphFunc::new(
            "missing",
            Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
        );
        func.annspecialcase = Some("specialize:memo".into());
        let entry = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["missing"]),
            signature(&[]),
            func,
        );
        let err = entry
            .function_desc
            .borrow()
            .specialize(&mut Vec::new(), None)
            .unwrap_err();
        assert!(
            err.to_string().contains("no host_call hook registered"),
            "{err}"
        );
    }

    #[test]
    fn get_or_register_with_func_does_not_attach_driver_hook_to_other_memo() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let registry = CallRegistry::new(ann.bookkeeper.clone());
        registry.set_memo_host_call(
            vec![FunctionPathKey::from_segments([
                "cache",
                "Cache",
                "getorbuild",
            ])],
            Some(HostCall(Arc::new(|args| {
                assert!(args.is_empty());
                Ok(ConstValue::Int(42))
            }))),
        );
        let mut func = GraphFunc::new(
            "getorbuild",
            Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
        );
        func.annspecialcase = Some("specialize:memo".into());
        let target = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["cache", "Cache", "getorbuild"]),
            signature(&[]),
            func,
        );
        assert!(
            target
                .host_object
                .user_function()
                .unwrap()
                .host_call
                .is_some()
        );
        let mut func = GraphFunc::new(
            "getorbuild",
            Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
        );
        func.annspecialcase = Some("specialize:memo".into());
        let entry = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["other_owner", "Cache", "getorbuild"]),
            signature(&[]),
            func,
        );
        assert!(entry.function_desc.borrow().is_memo());
        assert!(
            entry
                .host_object
                .user_function()
                .unwrap()
                .host_call
                .is_none(),
            "a different funcobj must not inherit the cache evaluator, even with the same display name"
        );
        let err = entry
            .function_desc
            .borrow()
            .specialize(&mut Vec::new(), None)
            .unwrap_err();
        assert!(
            err.to_string().contains("no host_call hook registered"),
            "{err}"
        );
    }

    #[test]
    fn get_or_register_with_func_keeps_existing_memo_host_call() {
        use crate::annotator::description::SpecializeResult;
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let registry = CallRegistry::new(ann.bookkeeper.clone());
        registry.set_memo_host_call(
            vec![FunctionPathKey::from_segments([
                "cache",
                "Cache",
                "owned_memo",
            ])],
            Some(HostCall(Arc::new(|_| Ok(ConstValue::Int(1))))),
        );
        let mut func = GraphFunc::new(
            "getorbuild",
            Constant::new(ConstValue::Dict(std::sync::Arc::new(IndexMap::new()))),
        );
        func.annspecialcase = Some("specialize:memo".into());
        func.host_call = Some(HostCall(Arc::new(|_| Ok(ConstValue::Int(7)))));
        let entry = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["cache", "Cache", "owned_memo"]),
            signature(&[]),
            func,
        );
        let SpecializeResult::Annotation(value) = entry
            .function_desc
            .borrow()
            .specialize(&mut Vec::new(), None)
            .unwrap()
        else {
            panic!("memo annotation expected")
        };
        assert!(
            matches!(value.const_(), Some(ConstValue::Int(7))),
            "an already-set GraphFunc.host_call wins over the driver hook"
        );
    }

    #[test]
    fn driver_memo_hook_attaches_only_to_supplied_funcobj_identity() {
        use crate::flowspace::model::HostCall;
        use std::sync::Arc;

        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let registry = CallRegistry::new(ann.bookkeeper.clone());
        registry.set_memo_host_call(
            vec![FunctionPathKey::from_segments(["driver", "A"])],
            Some(HostCall(Arc::new(|_| Ok(ConstValue::Int(42))))),
        );
        let make_func = || {
            let mut func = GraphFunc::new(
                "same_display_name",
                Constant::new(ConstValue::Dict(Default::default())),
            );
            func.annspecialcase = Some("specialize:memo".into());
            func
        };
        // `record_funcobj_key` treats a leading `crate` as the same identity.
        let a = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["crate", "driver", "A"]),
            signature(&[]),
            make_func(),
        );
        let b = registry.get_or_register_with_func(
            FunctionPathKey::from_segments(["driver", "B"]),
            signature(&[]),
            make_func(),
        );
        let hook = a
            .host_object
            .user_function()
            .unwrap()
            .host_call
            .as_ref()
            .expect("A's evaluator");
        assert_eq!((hook.0)(&[]).unwrap(), ConstValue::Int(42));
        assert!(b.host_object.user_function().unwrap().host_call.is_none());
    }

    #[test]
    fn get_or_register_constructs_entry_with_function_desc_and_host_object() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let key = FunctionPathKey::from_segments(["foo"]);
        let entry = registry.get_or_register(key.clone(), signature(&["x"]));
        assert_eq!(
            entry.function_desc.borrow().name,
            "foo",
            "FunctionDesc must carry the registered name"
        );
        assert_eq!(
            entry.function_desc.borrow().signature.argnames,
            vec!["x".to_string()],
            "FunctionDesc must carry the registered Signature"
        );
        assert!(
            entry.host_object.is_user_function(),
            "registered HostObject must be a UserFunction so getdesc routes \
             through the is_user_function() arm (bookkeeper.rs:955-956)"
        );
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn exception_materializers_publish_instance_result_signature() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        for leaf in [
            "pyerror_to_exc_object",
            "pyerror_type_error_to_exc_object",
            "pyerror_zero_division_to_exc_object",
            "pyerror_value_error_to_exc_object",
            "pyerror_index_error_to_exc_object",
        ] {
            for path in [
                vec!["pyre_interpreter", "error", leaf],
                vec!["error", leaf],
                vec!["pyre_interpreter", leaf],
            ] {
                let entry = registry
                    .get_or_register(FunctionPathKey::from_segments(path), signature(&["arg"]));
                let fd = entry.function_desc.borrow();
                let annsig = fd
                    .annsignature
                    .as_ref()
                    .expect("exception materializer needs an annotation signature");
                assert_eq!(annsig.params.len(), 1);
                assert!(matches!(
                    annsig.params[0],
                    ParamType::Marker(TypeMarker::AnyType)
                ));
                let ParamType::Annotation(result) = &annsig.result else {
                    panic!("exception materializer result must be an explicit annotation");
                };
                let SomeValue::Instance(instance) = result.as_ref() else {
                    panic!("exception materializer result must be SomeInstance");
                };
                assert!(instance.classdef.is_none());
                assert!(!instance.can_be_none);
            }
        }

        let ordinary = registry.get_or_register(
            FunctionPathKey::from_segments(["other_module", "pyerror_to_exc_object"]),
            signature(&["arg"]),
        );
        assert!(ordinary.function_desc.borrow().annsignature.is_none());
        let foreign_error_module = registry.get_or_register(
            FunctionPathKey::from_segments(["other_module", "error", "pyerror_to_exc_object"]),
            signature(&["arg"]),
        );
        assert!(
            foreign_error_module
                .function_desc
                .borrow()
                .annsignature
                .is_none()
        );

        // GraphStore may select the bare alias as the canonical registry
        // key.  The key alone must remain non-semantic (a foreign function
        // may share the leaf), but population can publish the result after
        // checking the graph's exact `source_identity`.
        let bare = registry.get_or_register(
            FunctionPathKey::from_segments(["pyerror_to_exc_object"]),
            signature(&["arg"]),
        );
        assert!(bare.function_desc.borrow().annsignature.is_none());
        bare.publish_exception_object_result_signature();
        assert!(matches!(
            bare.function_desc
                .borrow()
                .annsignature
                .as_ref()
                .map(|sig| &sig.result),
            Some(ParamType::Annotation(result))
                if matches!(result.as_ref(), SomeValue::Instance(_))
        ));
    }

    #[test]
    fn get_or_register_preregisters_function_desc_in_bookkeeper_descs() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk.clone());
        let entry =
            registry.get_or_register(FunctionPathKey::from_segments(["foo"]), signature(&["x"]));
        // Direct cache lookup — Bookkeeper.descs[host_object] must
        // be DescEntry::function(entry.function_desc).
        let descs = bk.descs.borrow();
        let cached = descs
            .get(&entry.host_object)
            .expect("registry must pre-insert the entry under host_object's Arc identity");
        match cached.as_function() {
            Some(fd) => {
                assert!(
                    Rc::ptr_eq(&fd, &entry.function_desc),
                    "bookkeeper.descs entry must point at the same FunctionDesc Rc the \
                     registry returned, so getdesc identity-cache parity holds"
                );
            }
            None => panic!("expected a function desc, got {cached:?}"),
        }
    }

    #[test]
    fn bookkeeper_getdesc_short_circuits_on_pre_registered_host_object() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk.clone());
        let entry =
            registry.get_or_register(FunctionPathKey::from_segments(["foo"]), signature(&["x"]));
        // The headline parity claim: bookkeeper.getdesc(host_object)
        // returns the pre-registered FunctionDesc rather than
        // dispatching through newfuncdesc.  Without the pre-register,
        // newfuncdesc would build a default-Signature(["entry"]) FD
        // because the synthetic GraphFunc has no HostCode.
        let resolved = bk
            .getdesc(&entry.host_object)
            .expect("pre-registered host_object must resolve via cache short-circuit");
        let fd = resolved.as_function().expect("resolves to FunctionDesc");
        assert!(
            Rc::ptr_eq(&fd, &entry.function_desc),
            "getdesc must return the same FunctionDesc the registry registered"
        );
        assert_eq!(
            fd.borrow().signature.argnames,
            vec!["x".to_string()],
            "the cached FunctionDesc must carry pyre's authoritative argnames, \
             not newfuncdesc's default fallback"
        );
    }

    #[test]
    #[should_panic(expected = "conflicting signatures")]
    fn get_or_register_panics_on_signature_conflict() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let key = FunctionPathKey::from_segments(["foo"]);
        registry.get_or_register(key.clone(), signature(&["x"]));
        // Second registration with a different signature must surface
        // the conflict — upstream description.py buildgraph binds the
        // signature to the underlying Python function once at
        // FunctionDesc creation time; pyre's adapter cannot silently
        // route the second caller through the first caller's signature.
        registry.get_or_register(key, signature(&["y"]));
    }

    #[test]
    fn get_or_register_returns_cached_entry_on_repeat_lookup() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let key = FunctionPathKey::from_segments(["foo"]);
        let first = registry.get_or_register(key.clone(), signature(&["x"]));
        let second = registry.get_or_register(key.clone(), signature(&["x"]));
        assert!(
            Rc::ptr_eq(&first, &second),
            "second get_or_register must return the same Rc as the first \
             (Bookkeeper.getdesc identity-cache parity, bookkeeper.py:353-409)"
        );
        assert_eq!(
            registry.len(),
            1,
            "duplicate registration must not grow the map"
        );
    }

    #[test]
    fn lookup_after_register_returns_same_entry() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let key = FunctionPathKey::from_segments(["foo"]);
        let registered = registry.get_or_register(key.clone(), signature(&["x"]));
        let looked_up = registry
            .lookup(&key)
            .expect("lookup after register must hit");
        assert!(
            Rc::ptr_eq(&registered, &looked_up),
            "lookup must return the same Rc that get_or_register registered"
        );
    }

    #[test]
    fn distinct_paths_register_distinct_entries() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk.clone());
        let foo =
            registry.get_or_register(FunctionPathKey::from_segments(["foo"]), signature(&["x"]));
        let bar =
            registry.get_or_register(FunctionPathKey::from_segments(["bar"]), signature(&["y"]));
        assert!(
            !Rc::ptr_eq(&foo, &bar),
            "different paths must produce distinct entries"
        );
        assert_ne!(
            foo.host_object, bar.host_object,
            "different paths must produce distinct HostObjects (different Arc identities)"
        );
        assert_eq!(
            bk.descs.borrow().len(),
            2,
            "bookkeeper.descs must have 2 entries"
        );
        assert_eq!(registry.len(), 2);
    }

    #[test]
    fn multi_segment_path_distinct_from_single_segment() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let bare =
            registry.get_or_register(FunctionPathKey::from_segments(["foo"]), signature(&["x"]));
        let qualified = registry.get_or_register(
            FunctionPathKey::from_segments(["mymod", "foo"]),
            signature(&["x"]),
        );
        assert!(
            !Rc::ptr_eq(&bare, &qualified),
            "FunctionPath {{ segments: [\"foo\"] }} and \
             FunctionPath {{ segments: [\"mymod\", \"foo\"] }} are \
             distinct callees and must register separately"
        );
    }

    // Note: end-to-end coverage of `register_callee` lives in
    // `cutover.rs::anchor_call_function_path_registered_emits_simple_call`,
    // which builds a real lifted leaf PyGraph via
    // `lift_callee_to_pygraph` and verifies the cache pre-fill lets
    // the rtyper resolve the call to `Signed`.

    #[test]
    fn lookup_with_leaf_match_prefers_free_fn_over_impl_method_collision() {
        // Free-fn `pyre_object::is_none` colliding with impl-method
        // `OpRef::is_none` (unrelated `Option::is_none`-style helper on
        // a primitive enum).  A bare-call query `["pyre_object",
        // "is_none"]` (free-fn shape — every pre-leaf segment
        // snake_case) must resolve to the free fn, not the impl method
        // — `Bookkeeper.getdesc(Constant(is_none))` would key on the
        // free-fn Python callable identity, never colliding with the
        // bound-method object.
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let free_fn = registry.get_or_register(
            FunctionPathKey::from_segments(["pyobject", "is_none"]),
            signature(&["obj"]),
        );
        let _impl_method = registry.get_or_register(
            FunctionPathKey::from_segments(["resoperation", "OpRef", "is_none"]),
            signature(&["self"]),
        );
        let resolved = registry
            .lookup_with_leaf_match(&FunctionPathKey::from_segments([
                crate::runtime_names::crates::OBJECT,
                "is_none",
            ]))
            .expect("free-fn-shape query must resolve via leaf-match");
        assert!(
            Rc::ptr_eq(&resolved, &free_fn),
            "leaf-match must pick the free-fn registration when the query is free-fn shape, \
             not the colliding impl-method one"
        );
    }

    #[test]
    fn lookup_with_leaf_match_still_resolves_impl_method_when_no_free_fn() {
        // No free-fn `is_none` registered, only the impl method.  The
        // free-fn-shape query should fall through and return None
        // rather than incorrectly latching onto the impl method —
        // upstream would surface the same "no such free fn" gap as a
        // bookkeeper lookup miss.
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let _impl_method = registry.get_or_register(
            FunctionPathKey::from_segments(["resoperation", "OpRef", "is_none"]),
            signature(&["self"]),
        );
        let resolved = registry.lookup_with_leaf_match(&FunctionPathKey::from_segments([
            crate::runtime_names::crates::OBJECT,
            "is_none",
        ]));
        assert!(
            resolved.is_none(),
            "free-fn-shape query must NOT silently latch onto an impl-method \
             candidate sharing the leaf identifier"
        );
    }

    fn make_pygraph(name: &str, sig: Signature) -> Rc<PyGraph> {
        use crate::flowspace::model::{ConstValue, FunctionGraph};
        let func = GraphFunc::new(name, Constant::new(ConstValue::Dict(Default::default())));
        let startblock = crate::flowspace::model::Block::shared(vec![]);
        Rc::new(PyGraph {
            graph: Rc::new(RefCell::new(FunctionGraph::new(name, startblock))),
            func,
            signature: RefCell::new(sig),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        })
    }

    /// Signature-only residual stub whose startblock inputargs match
    /// the formals, so `recursivecall` / `mergeinputargs` can run.
    fn stub_pygraph_with_formals(name: &str, sig: Signature) -> Rc<PyGraph> {
        use crate::flowspace::model::{
            Block, BlockRefExt, ConstValue, FunctionGraph, Hlvalue, Link, Variable,
        };
        let inputargs: Vec<Hlvalue> = sig
            .argnames
            .iter()
            .map(|n| Hlvalue::Variable(Variable::named(n)))
            .collect();
        let startblock = Block::shared(inputargs);
        let func = GraphFunc::new(name, Constant::new(ConstValue::Dict(Default::default())));
        let mut graph_inner = FunctionGraph::new(name, startblock.clone());
        graph_inner.func = Some(func.clone());
        let return_var = Variable::named("result");
        *return_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::Impossible));
        let link = Rc::new(RefCell::new(Link::new(
            vec![Hlvalue::Variable(return_var)],
            Some(graph_inner.returnblock.clone()),
            None,
        )));
        startblock.closeblock(vec![link]);
        Rc::new(PyGraph {
            graph: graph_inner.into_ref(),
            func,
            signature: RefCell::new(sig),
            defaults: RefCell::new(Some(Vec::new())),
            access_directly: std::cell::Cell::new(false),
        })
    }

    #[test]
    fn find_entry_with_cached_graph_resolves_by_graph_identity() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let key = FunctionPathKey::from_segments(["m", "f"]);
        let pygraph = make_pygraph("f", signature(&["x"]));
        registry.register_callee(key.clone(), signature(&["x"]), pygraph.clone());
        let other = make_pygraph("g", signature(&["x"]));
        registry.register_callee(
            FunctionPathKey::from_segments(["m", "g"]),
            signature(&["x"]),
            other,
        );
        assert!(
            !registry
                .lookup(&key)
                .expect("registered")
                .function_desc
                .borrow()
                .cache
                .borrow()
                .contains_key(&GraphCacheKey::None),
            "register_callee installs the source template, not `_cache[None]`"
        );
        let (found_key, found_entry) = registry
            .find_entry_with_cached_graph(&pygraph.graph)
            .expect("entry holding the source template must resolve");
        assert_eq!(found_key, key);
        assert!(
            found_entry
                .function_desc
                .borrow()
                .built_source_template()
                .is_some_and(|pg| Rc::ptr_eq(&pg.graph, &pygraph.graph))
        );
        let unknown = make_pygraph("h", signature(&["x"]));
        assert!(
            registry
                .find_entry_with_cached_graph(&unknown.graph)
                .is_none()
        );
    }

    #[test]
    fn keys_for_entry_includes_canonical_and_aliases() {
        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(bk);
        let canonical = FunctionPathKey::from_segments(["m", "f"]);
        registry.get_or_register(canonical.clone(), signature(&["x"]));
        let alias = FunctionPathKey::from_segments(["crate", "m", "f"]);
        registry.alias(alias.clone(), &canonical);
        let keys = registry.keys_for_entry(&canonical);
        assert_eq!(keys, vec![canonical.clone(), alias.clone()]);
        let earlier = FunctionPathKey::from_segments(["a", "m", "f"]);
        registry.alias(earlier.clone(), &canonical);
        let keys = registry.keys_for_entry(&canonical);
        assert_eq!(keys, vec![canonical, earlier, alias]);
    }

    #[test]
    fn for_call_registry_derives_regular_origin_from_access_direct() {
        let origin = CallPath::from_segments(["Owner", "method"]);
        let ad = crate::codewriter::call::access_directly_path(&origin);
        let key = FunctionPathKey::for_call_registry(&ad);
        assert_eq!(key, FunctionPathKey::from(&origin));
        assert_eq!(key.specialization, GraphSpecialization::Regular);
        let registry = CallRegistry::new(Rc::new(Bookkeeper::new()));
        let origin_entry =
            registry.get_or_register(FunctionPathKey::from(&origin), signature(&["self"]));
        let resolved = registry
            .lookup(&key)
            .expect("Regular origin must be the CallRegistry key");
        assert_eq!(resolved.host_object, origin_entry.host_object);
    }

    /// A `cachedgraph` AccessDirect key names a specialized graph on the desc
    /// (`description.py FunctionDesc.cachedgraph`); it is never a
    /// member of `cls.__dict__` (`classdesc.py ClassDesc.find_source_for`).
    #[test]
    fn seed_struct_root_method_members_skips_access_direct_alt_name() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "Owner".to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        let registry = CallRegistry::new(bk);
        registry.set_struct_fields(Rc::new(fields));
        let canonical = FunctionPathKey::from_segments(["Owner", "method"]);
        registry.get_or_register(canonical.clone(), signature(&["self"]));
        let alias = FunctionPathKey::from(&crate::codewriter::call::access_directly_path(
            &CallPath::from_segments(["Owner", "method"]),
        ));
        registry.alias(alias, &canonical);
        registry.seed_struct_root_method_members();
        let class_host = registry.bookkeeper().intern_class_by_qualname("Owner");
        assert!(
            class_host.class_get("method").is_some(),
            "canonical method must be a class attribute"
        );
        assert!(
            class_host.class_get("method__AccessDirect_None").is_none(),
            "cachedgraph alt_name must not be a class attribute"
        );
    }

    /// A Regular path whose leaf is the AccessDirect alt_name spelling is
    /// a real class attribute (`classdesc.py ClassDesc.find_source_for`).
    #[test]
    fn seed_struct_root_method_members_installs_a_literal_access_direct_named_method() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "Owner".to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        let registry = CallRegistry::new(bk);
        registry.set_struct_fields(Rc::new(fields));
        let canonical = FunctionPathKey::from_segments(["Owner", "method__AccessDirect_None"]);
        registry.get_or_register(canonical.clone(), signature(&["self"]));
        registry.seed_struct_root_method_members();
        let class_host = registry.bookkeeper().intern_class_by_qualname("Owner");
        assert!(
            class_host.class_get("method__AccessDirect_None").is_some(),
            "a Regular function literally named like an AccessDirect copy is a class attribute"
        );
    }

    /// Unrelated structs that share a leaf keep their own methods
    /// (`classdesc.py ClassDesc.find_source_for` reads `cls.__dict__`;
    /// `bookkeeper.py Bookkeeper.getdesc` keys by class-object identity).
    /// The surviving bare-leaf field alias is a lookup spelling, not a
    /// class to seed.
    #[test]
    fn seed_struct_root_method_members_keeps_each_same_leaf_struct_s_own_methods() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "a::Dup".to_string(),
            vec![crate::front::semantic::FieldRow::named("left_f", "i64")],
        );
        fields.fields.insert(
            "b::Dup".to_string(),
            vec![crate::front::semantic::FieldRow::named("right_f", "u64")],
        );
        fields.fields.insert(
            "Dup".to_string(),
            vec![crate::front::semantic::FieldRow::named("left_f", "i64")],
        );
        let registry = CallRegistry::new(bk);
        registry.set_struct_fields(Rc::new(fields));
        registry.get_or_register(
            FunctionPathKey::from_segments(["a", "Dup", "left"]),
            signature(&["self"]),
        );
        registry.get_or_register(
            FunctionPathKey::from_segments(["b", "Dup", "right"]),
            signature(&["self"]),
        );
        registry.seed_struct_root_method_members();
        let a = registry.bookkeeper().intern_class_by_qualname("a::Dup");
        let b = registry.bookkeeper().intern_class_by_qualname("b::Dup");
        assert!(a.class_get("left").is_some());
        assert!(a.class_get("right").is_none());
        assert!(b.class_get("right").is_some());
        assert!(b.class_get("left").is_none());
        let leaf = registry.bookkeeper().intern_class_by_qualname("Dup");
        assert!(leaf.class_get("left").is_none());
        assert!(leaf.class_get("right").is_none());
        assert_ne!(a, leaf);
        assert_ne!(b, leaf);
    }

    /// A harvested struct FnPtr field intern is the family's function
    /// `SomePBC` (`ClassRepr.getclsfield`), not `SomePtr(FuncType)`.
    #[test]
    fn seed_fnptr_field_pbc_attrs_interns_family_as_somepbc() {
        use crate::annotator::model::DescKind;
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "mapdict::MapdictMixinAccess".to_string(),
            vec![crate::front::semantic::FieldRow::named(
                "getclass",
                "fn(*mut pyobject::PyObject) -> *mut pyobject::PyObject",
            )],
        );
        let registry = CallRegistry::new(bk);
        registry.set_struct_fields(Rc::new(fields));
        registry.get_or_register(
            FunctionPathKey::from_segments(["mapdict", "base_user_class_mapdict_getclass"]),
            signature(&["obj"]),
        );
        registry.get_or_register(
            FunctionPathKey::from_segments([
                "objectobject",
                "W_OBJECT_OBJECT_MAPDICT_ACCESS",
                "getclass",
            ]),
            signature(&["obj"]),
        );
        let mut families = std::collections::HashMap::new();
        families.insert(
            (
                "mapdict::MapdictMixinAccess".to_string(),
                "getclass".to_string(),
            ),
            vec![
                CallPath::from_segments(["mapdict", "base_user_class_mapdict_getclass"]),
                CallPath::from_segments([
                    "objectobject",
                    "W_OBJECT_OBJECT_MAPDICT_ACCESS",
                    "getclass",
                ]),
            ],
        );
        registry.seed_fnptr_field_pbc_attrs(&families);
        let host = registry
            .bookkeeper()
            .intern_class_by_qualname("mapdict::MapdictMixinAccess");
        let cd = registry
            .bookkeeper()
            .getuniqueclassdef(&host)
            .expect("MapdictMixinAccess classdef");
        let s_value = crate::annotator::classdesc::ClassDef::s_getattr(
            &cd,
            "getclass",
            &std::collections::BTreeMap::new(),
        )
        .expect("getattr of harvested FnPtr field");
        let SomeValue::PBC(pbc) = s_value else {
            panic!("harvested FnPtr field getattr must be SomePBC, got {s_value:?}");
        };
        assert_eq!(pbc.descriptions.len(), 2);
        assert_eq!(pbc.get_kind().unwrap(), DescKind::Function);
    }

    /// FORCE of `Ptr(FuncType)` reconstructs Integer with the stored
    /// flags (`ForceAnnotation::to_somevalue`), which need not equal
    /// `valuetype_to_someshell(Int)`. Drop that recorded shell.
    #[test]
    fn seed_fnptr_field_pbc_attrs_wipes_recorded_unsigned_force_integer() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "mapdict::UnsignedForceAccess".to_string(),
            vec![crate::front::semantic::FieldRow::named(
                "getclass",
                "fn(*mut pyobject::PyObject) -> *mut pyobject::PyObject",
            )],
        );
        let registry = CallRegistry::new(bk);
        registry.set_struct_fields(Rc::new(fields));
        registry.get_or_register(
            FunctionPathKey::from_segments(["mapdict", "unsigned_force_getclass"]),
            signature(&["obj"]),
        );
        let host = registry
            .bookkeeper()
            .intern_class_by_qualname("mapdict::UnsignedForceAccess");
        let cd = registry
            .bookkeeper()
            .getuniqueclassdef(&host)
            .expect("UnsignedForceAccess classdef");
        {
            let mut cd_mut = cd.borrow_mut();
            let attr = cd_mut
                .attrs
                .entry("getclass".to_string())
                .or_insert_with(|| crate::annotator::classdesc::Attribute::new("getclass"));
            let shell = SomeValue::Integer(SomeInteger::new(false, true));
            attr.s_value = shell.clone();
            attr.force_shell = Some(shell);
        }
        let mut families = std::collections::HashMap::new();
        families.insert(
            (
                "mapdict::UnsignedForceAccess".to_string(),
                "getclass".to_string(),
            ),
            vec![CallPath::from_segments([
                "mapdict",
                "unsigned_force_getclass",
            ])],
        );
        registry.seed_fnptr_field_pbc_attrs(&families);
        let s_value = crate::annotator::classdesc::ClassDef::s_getattr(
            &cd,
            "getclass",
            &std::collections::BTreeMap::new(),
        )
        .expect("getattr of harvested FnPtr field");
        assert!(
            matches!(s_value, SomeValue::PBC(_)),
            "recorded FORCE Integer of any flags must yield to the family PBC, got {s_value:?}"
        );
    }

    /// Only one of two identically declared Option fields receives None.
    #[test]
    fn seed_fnptr_field_pbc_attrs_option_fn_can_be_none() {
        use crate::annotator::model::SomeValue;
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "access::NullableHook".to_string(),
            vec![crate::front::semantic::FieldRow::named(
                "hook",
                "Option<fn(*mut u8) -> *mut u8>",
            )],
        );
        fields.fields.insert(
            "access::PresentHook".to_string(),
            vec![crate::front::semantic::FieldRow::named(
                "hook",
                "Option<fn(*mut u8) -> *mut u8>",
            )],
        );
        fields
            .nullable_fnptr_fields
            .insert(("access::NullableHook".into(), "hook".into()));
        let registry = CallRegistry::new(bk);
        registry.set_struct_fields(Rc::new(fields));
        registry.get_or_register(
            FunctionPathKey::from_segments(["access", "hook_a"]),
            signature(&["obj"]),
        );
        registry.get_or_register(
            FunctionPathKey::from_segments(["access", "hook_b"]),
            signature(&["obj"]),
        );
        let members = vec![
            CallPath::from_segments(["access", "hook_a"]),
            CallPath::from_segments(["access", "hook_b"]),
        ];
        let mut families = std::collections::HashMap::new();
        families.insert(
            ("access::NullableHook".to_string(), "hook".to_string()),
            members.clone(),
        );
        families.insert(
            ("access::PresentHook".to_string(), "hook".to_string()),
            members,
        );
        registry.seed_fnptr_field_pbc_attrs(&families);

        let nullable_host = registry
            .bookkeeper()
            .intern_class_by_qualname("access::NullableHook");
        let nullable_cd = registry
            .bookkeeper()
            .getuniqueclassdef(&nullable_host)
            .expect("NullableHook classdef");
        let nullable = crate::annotator::classdesc::ClassDef::s_getattr(
            &nullable_cd,
            "hook",
            &std::collections::BTreeMap::new(),
        )
        .expect("getattr of harvested Option<fn> field");
        let SomeValue::PBC(pbc) = nullable else {
            panic!("harvested Option<fn> field getattr must be SomePBC, got {nullable:?}");
        };
        assert!(pbc.can_be_none, "Option<fn> family PBC must be nullable");
        assert_eq!(pbc.descriptions.len(), 2);

        let required_host = registry
            .bookkeeper()
            .intern_class_by_qualname("access::PresentHook");
        let required_cd = registry
            .bookkeeper()
            .getuniqueclassdef(&required_host)
            .expect("PresentHook classdef");
        let required = crate::annotator::classdesc::ClassDef::s_getattr(
            &required_cd,
            "hook",
            &std::collections::BTreeMap::new(),
        )
        .expect("getattr of harvested fn field");
        let SomeValue::PBC(pbc) = required else {
            panic!("harvested fn field getattr must be SomePBC, got {required:?}");
        };
        assert!(
            !pbc.can_be_none,
            "Some-only family PBC must not be nullable"
        );
        assert_eq!(pbc.descriptions.len(), 2);
    }

    fn cloned_attr(
        classdef: &Rc<RefCell<crate::annotator::classdesc::ClassDef>>,
        name: &str,
    ) -> Option<SomeValue> {
        classdef
            .borrow()
            .attrs
            .get(name)
            .map(|attr| attr.s_value.clone())
    }

    fn class_pyobj(classdef: &Rc<RefCell<crate::annotator::classdesc::ClassDef>>) -> HostObject {
        let borrowed = classdef.borrow();
        borrowed.classdesc.borrow().pyobj.clone()
    }

    #[test]
    fn seed_exception_class_method_lands_on_the_base_host() {
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "synth::E::A".to_string(),
            vec![crate::front::semantic::FieldRow::named("n", "usize")],
        );
        fields.fields.insert(
            "synth::E::B".to_string(),
            vec![
                crate::front::semantic::FieldRow::named("n", "usize"),
                crate::front::semantic::FieldRow::named("flag", "bool"),
            ],
        );
        fields.fields.insert(
            "synth::P::T".to_string(),
            vec![crate::front::semantic::FieldRow::positional(
                "__pos_0", "usize",
            )],
        );
        fields.fields.insert(
            "synth::Q::B".to_string(),
            vec![crate::front::semantic::FieldRow::named("n", "usize")],
        );
        fields.fields.insert(
            "synth::Q::C".to_string(),
            vec![crate::front::semantic::FieldRow::named("extra", "bool")],
        );
        let registry = CallRegistry::new(Rc::clone(&bk));
        registry.set_struct_fields(Rc::new(fields));
        bk.mint_exception_class_hierarchies(&[
            crate::front::llbc_hints::ExceptionClassHint::new(
                "synth::E",
                "C(B)",
                vec![
                    "A".to_string(),
                    "B".to_string(),
                    "C".to_string(),
                    "D".to_string(),
                ],
            ),
            crate::front::llbc_hints::ExceptionClassHint::new(
                "synth::P",
                "",
                vec!["T".to_string()],
            ),
            crate::front::llbc_hints::ExceptionClassHint::new(
                "synth::Q",
                "C(B)",
                vec!["B".to_string(), "C".to_string()],
            ),
        ]);
        let classify = registry.get_or_register(
            FunctionPathKey::from_segments(["synth", "E", "classify"]),
            signature(&["self"]),
        );
        let named_n = registry.get_or_register(
            FunctionPathKey::from_segments(["synth", "E", "n"]),
            signature(&["self"]),
        );
        registry.seed_struct_root_method_members();

        let base = bk.exception_class_base("synth::E").expect("base E");
        let base_host = class_pyobj(&base);
        assert_eq!(
            base_host.class_get("classify"),
            Some(ConstValue::HostObject(classify.host_object.clone()))
        );
        assert_ne!(
            base_host.class_get("n"),
            Some(ConstValue::HostObject(named_n.host_object.clone()))
        );
        assert!(cloned_attr(&base, "n").is_none());
        assert!(cloned_attr(&base, "flag").is_none());

        let ea = bk.exception_class_variant("synth::E", "A").expect("EA");
        let eb = bk.exception_class_variant("synth::E", "B").expect("EB");
        let ec = bk.exception_class_variant("synth::E", "C").expect("EC");
        let ed = bk.exception_class_variant("synth::E", "D").expect("ED");
        assert_eq!(
            cloned_attr(&ea, "n"),
            Some(crate::annotator::model::s_uint())
        );
        assert!(cloned_attr(&ea, "flag").is_none());
        assert_eq!(
            cloned_attr(&eb, "n"),
            Some(crate::annotator::model::s_uint())
        );
        assert_eq!(
            cloned_attr(&eb, "flag"),
            Some(crate::annotator::model::s_bool())
        );
        assert!(cloned_attr(&ec, "n").is_none());
        assert!(cloned_attr(&ec, "flag").is_none());
        assert!(ec.borrow().issubclass(&eb));
        let ed_keys: Vec<_> = ed.borrow().attrs.keys().cloned().collect();
        assert!(ed_keys.is_empty(), "ED attrs {ed_keys:?}");
        assert!(class_pyobj(&ea).class_get("classify").is_none());
        assert!(class_pyobj(&eb).class_get("classify").is_none());

        let other = bk.intern_class_by_qualname("synth::E");
        assert_eq!(other, base_host);
        assert_eq!(
            other.class_get("classify"),
            Some(ConstValue::HostObject(classify.host_object.clone()))
        );
        let exception = crate::flowspace::model::HOST_ENV
            .lookup_exception_class("Exception")
            .expect("Exception");
        assert_eq!(other.class_bases(), Some(std::slice::from_ref(&exception)));

        let pt = bk.exception_class_variant("synth::P", "T").expect("PT");
        assert_eq!(
            cloned_attr(&pt, "__pos_0"),
            Some(crate::annotator::model::s_uint())
        );
        let qb = bk.exception_class_variant("synth::Q", "B").expect("QB");
        let qc = bk.exception_class_variant("synth::Q", "C").expect("QC");
        assert_eq!(
            cloned_attr(&qb, "n"),
            Some(crate::annotator::model::s_uint())
        );
        assert!(cloned_attr(&qc, "n").is_none());
        assert_eq!(
            cloned_attr(&qc, "extra"),
            Some(crate::annotator::model::s_bool())
        );
    }
}
