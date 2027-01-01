//! Stable-Rust parser for Charon `.llbc` / `.ullbc` JSON artefacts.
//!
//! This crate is the input layer of the MIR-driven flowspace driver.
//! It exposes:
//!
//!   - [`schema`] — `serde::Deserialize` structs covering the subset of
//!     Charon's IR we actually consume. Schema fields we do not yet
//!     consume are kept as opaque [`serde_json::Value`] so that newer
//!     Charon versions stay round-trippable; the typed schema is widened
//!     incrementally as each piece is needed.
//!   - [`Llbc`] — a thin wrapper around [`schema::LlbcFile`] with
//!     lookup helpers (`local_fn`, `iter_local_fns`, etc.).
//!   - [`SchemaError`] — fail-loud error type. The crate never silently
//!     drops bodies; an unrecognised variant returns a hard error.
//!
//! The crate compiles on **stable Rust**. The pinned-nightly toolchain
//! required to produce `.llbc` lives inside Charon itself
//! (`scripts/install-charon.py`); nothing in this crate touches it.

#![deny(unsafe_code)]

mod raw_body;
pub mod schema;
pub mod ullbc;

pub use raw_body::RawBody;
pub use schema::{AssocType, ImplGenericsLens, ImplMethod, LlbcFile};
pub use ullbc::{
    BasicBlock, ClosureSrc, FieldDecl, FunDecl, FunGenerics, FunSrc, GlobalDecl, GlobalKind,
    GlobalTy, GlobalValue, LayoutClass, LayoutUseError, Locals, Statement, StmtKind, TagEncoding,
    TagLayout, TermKind, TraitClauseBound, TraitDecl, TraitMethod, TypeDecl, TypeDeclKind,
    TypeDeclSrc, UniqueLocalDef, Unstructured, VTableFieldKind, VariantDecl,
};

use serde::Deserialize;
use std::path::Path;

/// Loaded `.llbc` / `.ullbc` artefact + lookup helpers.
#[derive(Debug)]
pub struct Llbc {
    pub file: LlbcFile,
    /// `dedup_id → ADT def_id` index built from inline
    /// `Value: [id, body]` occurrences whose body decodes as
    /// `{"Adt": {"id": <def_id>}}`.  Sorted by `dedup_id` for
    /// binary search.  Populated once at parse time.
    ///
    /// Consumed by `front::mir::Lowering` to resolve a Charon `Impl`
    /// segment's `skip_binder: {"Deduplicated": <id>}` reference to
    /// the receiver type's small `def_id` so `CallTarget::Method` can
    /// carry the leaf type name.  Without this, an inherent-impl
    /// method called through `CallTarget::FunctionPath` leaves the
    /// callee body's `self` arg typed as `SomeInstance(classdef=None)`
    /// and any `.field` projection on it panics in the annotator
    /// (`annotator/unaryop.rs:3587`).
    dedup_adt: Vec<(u64, u64)>,
    /// `dedup_id → body` index built from every inline
    /// `Value: [id, body]` occurrence in the raw LLBC JSON.
    /// Sorted by `dedup_id` for binary search.  Populated once at
    /// parse time.
    ///
    /// Consumed by `front::mir::Lowering::tyref_to_value_type` so a
    /// `TyRef::Deduplicated{id}` reference can be projected to its
    /// underlying `ValueType` (primitive `Literal` bodies → `Int` /
    /// `Bool` / `Float`, `Adt` / `Ref` / `RawPtr` → `Ref`).  Without
    /// this index, FunDecl return types serialized as `Deduplicated`
    /// (≈8190 of 8940 typed return signatures in `pyre-interpreter.ullbc`)
    /// fall back to `Ref` and downstream callers cannot distinguish
    /// `i64`-returning helpers from pointer-returning ones, defeating
    /// `fn_return_types`-based type checks.
    dedup_body: DedupTable,
    /// Trait-ref bodies. Their hash-cons ids restart at zero, independently
    /// of type ids, so they cannot share [`Self::dedup_body`].
    dedup_trait: DedupTable,
    /// Constant expressions `[literal, ty]`. Their ids are not type ids.
    dedup_const: DedupTable,
    /// Layout scalars `{"Constant": {"Value": [id, [literal, ty]]}}`.
    /// Their ids restart independently of MIR constant expressions.
    dedup_layout: DedupTable,
    /// Hash-consed span id → inline [`ullbc::SpanData`]. Built in the same
    /// scan as [`Self::dedup_body`]. A missing id is not a span.
    span_bodies: Vec<(u32, ullbc::SpanData)>,
    /// Qualified transparent-type path → scalar register shape learned from
    /// another LLBC in the same linked translation input. Dependency LLBCs
    /// retain layout attributes but may expose the type body as `Opaque`; the
    /// defining crate supplies the missing one-field scalar shape.
    transparent_scalar_kinds: parking_lot::RwLock<Vec<(String, TransparentScalarKind)>>,
    /// Qualified paths of by-value raw structs harvested from a defining
    /// crate (`adt_def_is_raw_storage`). An `Opaque` dependent has no field
    /// list; membership here is that missing layout, so `getkind` of the
    /// raw `Ptr` stays `'int'` across the linked input.
    raw_struct_paths: parking_lot::RwLock<Vec<String>>,
    /// Structs and enums a pointer to is an address word, sorted.
    raw_pointee_paths: parking_lot::RwLock<Vec<String>>,
    /// Structs whose `_alloc_flavor_<Struct>` marker is `"raw"`
    /// (`rclass.py getgcflavor` / `classdesc.get_param('_alloc_flavor_')`).
    /// A pointer to one is a raw-flavored `Ptr` in the annotator; `history.py`
    /// `getkind` `'int'` is the JIT kind only. Sorted; lookup matches the
    /// intern-key leaf as well as the qualified path.
    raw_alloc_flavor_paths: parking_lot::RwLock<Vec<String>>,
    /// Folded initializer of one global, keyed by that global's `def_id`
    /// inside this artefact. The encoded literal is owned by the global
    /// the lowering already loads with `global_by_id`; it is not a path
    /// string and not a thread-local.
    foldable_const_lits: parking_lot::RwLock<Vec<(u64, String)>>,
    /// Crate-stripped call paths of the prebuilt eval hook.
    /// `register_eval_override`'s function argument plus the function
    /// `plain_eval_fn_addr` casts. Empty until the translator publishes
    /// the set harvested across the linked artefacts. Not a path-keyed
    /// map: membership is a short ordered list.
    eval_hook_graphs: parking_lot::RwLock<Vec<String>>,
    /// Crate-stripped call paths of the `ProfileFunc` family stored into
    /// `ExecutionContext.profilefunc` (`setllprofile` / `_trace`). Empty
    /// until the translator publishes the set harvested across the linked
    /// artefacts. Not a path-keyed map: membership is a short ordered list.
    profilefunc_graphs: parking_lot::RwLock<Vec<String>>,
    /// Type spellings of that family (`ProfileFunc`, `Option<ProfileFunc>`,
    /// and the expanded `fn(...)` Charon renders after peeling the alias).
    /// Field projection matches these because `tyref_to_ast_string` peels
    /// `TypeDeclKind::Alias` to the `FnPtr` signature.
    profilefunc_spellings: parking_lot::RwLock<Vec<String>>,
    /// Root-stack effects of the linked artefacts analysed before this one:
    /// the crates whose every body was analysed, and the sorted paths of
    /// the bodies among them that can leave the shadow stack changed.
    /// Empty until the translator publishes them.
    root_stack_effects: parking_lot::RwLock<(Vec<String>, Vec<String>)>,
    /// Qualified path of the interpreter's exception carrier, published by
    /// the translator. A pointer to that ADT is the exception value `raise`
    /// stores, not a raw address. Empty until published.
    exception_carrier: parking_lot::RwLock<String>,
    /// This artefact's own cross-target layout sidecar, when the prepass
    /// attached one. Layout lookups for a distinct `TARGET` read that
    /// sidecar's TypeDecls (paired by `name_path` plus instantiation
    /// identity; `def_id` is per-extraction) and resolve `Deduplicated`
    /// ids against the sidecar's tables.
    layout_sidecar: Option<Box<Llbc>>,
    /// Dedup id of `register_eval_override`'s first parameter, resolved
    /// once from every `FunDecl` this artefact carries (local and
    /// external). `None` once the scan has finished without a match.
    eval_fn_type_id: std::sync::OnceLock<Option<u64>>,
    /// First name segment of every `FunDecl` that carries an unstructured
    /// body, sorted and deduplicated. Resolved once from the artefact.
    body_crate_roots: std::sync::OnceLock<Vec<String>>,
    /// Function identities, from this artefact or any it links against,
    /// whose body can leave shadow-stack slots published past its return
    /// or read slots below the depth it was entered at.  A caller that
    /// calls one cannot have its own root bracket scalar-replaced.
    /// Sorted.  Keys are the cross-artefact FunDecl identity, not
    /// `ItemMeta::name_path` (`GraphAnalyzer._analyzed_calls` keys by
    /// graph).
    stack_sensitive_fns: parking_lot::RwLock<Vec<String>>,
    /// Set once the set above is complete for this artefact.
    stack_sensitive_ready: std::sync::atomic::AtomicBool,
    /// Function identities whose own body opens and closes a `RootScope`.
    /// They rewind whatever they published, so a caller may treat the
    /// call as depth-neutral even when the identity is also in
    /// `stack_sensitive_fns`.  Sorted.  Harvested in link order like
    /// the sensitive set, so a later crate sees earlier crates' answers.
    stack_depth_neutral_fns: parking_lot::RwLock<Vec<String>>,
    /// Function paths (crate prefix stripped) that the configured
    /// jitdrivers' `rewrite_jit_merge_point` turns into a portal-runner
    /// stub. Empty until the translator publishes the set. Sorted.
    rewritten_origportal_fns: parking_lot::RwLock<Vec<String>>,
    /// Function identities whose body can return with slots still published
    /// above its entry depth, or at a depth the walk could not bound.
    /// A subset of `stack_sensitive_fns`.  Sorted.  Harvested in link
    /// order like the sensitive set.
    stack_leaves_above_fns: parking_lot::RwLock<Vec<String>>,
    /// Function identities whose body can read or write a slot below its
    /// entry depth, or can end at a depth the walk could not bound.
    /// A subset of `stack_sensitive_fns`; an identity may also be in
    /// `stack_leaves_above_fns`.  Sorted.  Harvested in link order like
    /// the sensitive set.
    stack_observes_fns: parking_lot::RwLock<Vec<String>>,
    /// Functions that read or write a slot whose index is one of their
    /// own parameters.  Sorted by identity.  The `Vec<u8>` is 0-based
    /// positions in the callee's argument list.
    stack_param_slots_fns: parking_lot::RwLock<Vec<(String, Vec<u8>)>>,
    /// Function identities whose every reachable `Return` yields an own
    /// shadow-stack index (a lower bound relative to that body's entry
    /// depth).  Sorted.  Harvested in link order like the sensitive set.
    stack_returns_index_fns: parking_lot::RwLock<Vec<String>>,
    /// Trait-decl id → associated-type bindings of its unique impl.
    /// `trait_impls` is immutable after parse, so the map is built once.
    /// See [`TraitAssocIndex`].
    trait_assoc_index: std::sync::OnceLock<TraitAssocIndex>,
    /// ADT def_ids named as the `Self` type of a `Drop` impl, sorted.
    /// `trait_impls` is immutable after parse, so the set is built once.
    /// See [`Llbc::has_explicit_drop_impl`].
    drop_impl_owners: std::sync::OnceLock<Vec<u64>>,
    /// `(trait decl id, row index)` of every `trait_impls` row that names its trait in
    /// `impl_trait.id`, sorted. `trait_impls` is immutable after parse, so the index is built
    /// once. See [`Llbc::trait_impls_of`].
    trait_impl_rows_by_trait: std::sync::OnceLock<Vec<(u64, usize)>>,
    /// Indexes into `fun_decls` of every present entry, sorted by `name_path`. The table is
    /// immutable after parse, so the index is built once. See [`Llbc::fun_decls_named`].
    fun_decl_ids_by_name: std::sync::OnceLock<Vec<usize>>,
    /// Indexes into `type_decls` of every present entry, sorted by `name_path`. The table is
    /// immutable after parse, so the index is built once. See [`Llbc::type_decls_named`].
    type_decl_ids_by_name: std::sync::OnceLock<Vec<usize>>,
    /// Indexes into `trait_decls` of every present entry, sorted by `name_path`. The table is
    /// immutable after parse, so the index is built once. See [`Llbc::trait_decls_named`].
    trait_decl_ids_by_name: std::sync::OnceLock<Vec<usize>>,
    /// `(target_leaf, fun_decls_index)` for every local `FunDecl` whose last `::` segment starts
    /// with `__majit_call_target_`, sorted by `(target_leaf, index)` to preserve first-match
    /// `iter_local_fns()` order.
    call_target_trampolines_by_leaf: std::sync::OnceLock<Vec<(String, usize)>>,
    /// One value the translator derives from this artefact and reuses across queries.
    /// [`Llbc::type_decls_mut`] drops it, since editing a type declaration can change it.
    derived: std::sync::OnceLock<Box<dyn std::any::Any + Send + Sync>>,
    /// Caches one caller-defined boolean per hash-consed type id
    /// (`0` unknown, `1` false, `2` true). The single user is the rbigint
    /// root-exposure test. [`Llbc::type_decls_mut`] clears it.
    type_flag_memo: std::sync::Mutex<Vec<u8>>,
    /// Memory-mapped backing for lazy [`RawBody`] reads, when loaded via [`Llbc::load`].
    backing: Option<std::sync::Arc<raw_body::Backing>>,
}

/// Register-bank shape of a `#[repr(transparent)]` scalar wrapper.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransparentScalarKind {
    Signed,
    Unsigned,
    Bool,
    Float,
}

/// Charon-reader lookup index over `trait_impls`. It has no RPython/PyPy
/// owner. Iteration order is never observed: queries are by trait-decl id
/// and only a unique impl answers. The first `TraitType` row per assoc
/// wins, matching the linear scan this index replaced.
///
/// `trait decl id → Some(unique impl bindings)` or `None` when a second
/// impl of that trait was seen. Missing keys have no impl.
type TraitAssocIndex = std::collections::HashMap<u64, Option<UniqueTraitImpl>>;

#[derive(Debug)]
struct UniqueTraitImpl {
    impl_index: usize,
    by_assoc: std::collections::HashMap<serde_json::Value, AssocBind>,
}

#[derive(Debug)]
enum AssocBind {
    /// `types[entry].skip_binder.value` is present.
    Found(usize),
    /// The first `TraitType` row for this assoc has no value. A later
    /// row does not replace it.
    Absent,
}

fn tyref_dedup_id(ty: &crate::ullbc::TyRef) -> Option<u64> {
    match ty {
        crate::ullbc::TyRef::Dedup { id } => Some(*id),
        crate::ullbc::TyRef::Inline { value: (id, _) } => Some(*id),
        crate::ullbc::TyRef::Other(_) => None,
    }
}

fn build_trait_assoc_index(
    rows: &[serde_json::Value],
    types: &[Option<Vec<Option<schema::AssocType>>>],
) -> TraitAssocIndex {
    let mut index: TraitAssocIndex = std::collections::HashMap::new();
    for (impl_index, row) in rows.iter().enumerate() {
        let Some(trait_id) = row
            .get("impl_trait")
            .and_then(|impl_trait| impl_trait.get("id"))
            .and_then(serde_json::Value::as_u64)
        else {
            continue;
        };
        if let Some(slot) = index.get_mut(&trait_id) {
            *slot = None;
            continue;
        }
        let mut by_assoc = std::collections::HashMap::new();
        if let Some(Some(entries)) = types.get(impl_index) {
            for (entry_index, entry) in entries.iter().enumerate() {
                let Some(entry) = entry.as_ref() else {
                    continue;
                };
                let Some(assoc) = entry.assoc.as_ref() else {
                    continue;
                };
                if by_assoc.contains_key(assoc) {
                    continue;
                }
                let bind = if entry.value.is_some() {
                    AssocBind::Found(entry_index)
                } else {
                    AssocBind::Absent
                };
                by_assoc.insert(assoc.clone(), bind);
            }
        }
        index.insert(
            trait_id,
            Some(UniqueTraitImpl {
                impl_index,
                by_assoc,
            }),
        );
    }
    index
}

/// One hash-consed type body, kept as its raw JSON text and exploded to a
/// [`serde_json::Value`] only on first access.
///
/// The corpus holds ~208 k of these across the three pyre artefacts —
/// 66 MB of JSON that costs 1.60 GB as `Value` trees (21.4× measured),
/// while the consumers (`front::mir`, `front::result_exc`)
/// reach only the ids their lowered functions
/// mention.  Parsing on demand keeps the untouched majority at raw size.
#[derive(Debug)]
pub(crate) struct DedupBody {
    raw: Box<serde_json::value::RawValue>,
    parsed: std::sync::OnceLock<serde_json::Value>,
}

impl DedupBody {
    fn from_value(value: serde_json::Value) -> Self {
        DedupBody {
            raw: serde_json::value::to_raw_value(&value).expect("a JSON value serializes"),
            parsed: std::sync::OnceLock::from(value),
        }
    }

    #[inline]
    pub(crate) fn get(&self) -> Option<&serde_json::Value> {
        if let Some(value) = self.parsed.get() {
            return Some(value);
        }
        // A body that fails to re-parse cannot be projected by any
        // consumer, and every one of them already treats a missing id as
        // "not resolvable" — so a parse failure degrades to the same
        // `None` rather than aborting the load.
        let value = serde_json::from_str::<serde_json::Value>(self.raw.get()).ok()?;
        let _ = self.parsed.set(value);
        self.parsed.get()
    }
}

#[derive(Debug)]
struct DedupTable {
    entries: Vec<(u64, DedupBody)>,
    /// Dense `id -> entry index` map (`u32::MAX` = absent). Empty when sparse.
    index: Vec<u32>,
}

impl DedupTable {
    fn from_sorted(entries: Vec<(u64, DedupBody)>) -> Self {
        let mut table = Self {
            entries,
            index: Vec::new(),
        };
        table.rebuild_index();
        table
    }

    #[inline]
    fn get(&self, id: u64) -> Option<&serde_json::Value> {
        if !self.index.is_empty() {
            let idx = usize::try_from(id).ok()?;
            let slot = *self.index.get(idx)?;
            if slot == u32::MAX {
                return None;
            }
            return self.entries[slot as usize].1.get();
        }
        let i = self.entries.binary_search_by_key(&id, |p| p.0).ok()?;
        self.entries[i].1.get()
    }

    fn table_len(&self) -> usize {
        self.entries.last().map_or(0, |(id, _)| *id as usize + 1)
    }

    #[allow(dead_code)]
    fn as_slice(&self) -> &[(u64, DedupBody)] {
        &self.entries
    }

    fn extend_sorted(&mut self, added: impl IntoIterator<Item = (u64, DedupBody)>) {
        self.entries.extend(added);
        self.rebuild_index();
    }

    fn rebuild_index(&mut self) {
        self.index.clear();
        if !self.entries.is_empty() && self.entries.len() < u32::MAX as usize {
            let max_id = self.entries.last().expect("non-empty").0;
            let limit = self.entries.len().saturating_mul(2).saturating_add(64) as u64;
            if max_id <= limit {
                self.index.resize(max_id as usize + 1, u32::MAX);
                for (slot, (id, _)) in self.entries.iter().enumerate() {
                    self.index[*id as usize] = slot as u32;
                }
            }
        }
    }
}

/// Link-side tables tests publish onto a shared parse.
///
/// Tests that publish link state onto a shared parse restore it afterwards.
pub struct LinkStateSnapshot {
    transparent_scalar_kinds: Vec<(String, TransparentScalarKind)>,
    foldable_const_lits: Vec<(u64, String)>,
    eval_hook_graphs: Vec<String>,
    profilefunc_graphs: Vec<String>,
    profilefunc_spellings: Vec<String>,
    exception_carrier: String,
    root_stack_effects: (Vec<String>, Vec<String>),
    stack_sensitive_fns: Vec<String>,
    stack_depth_neutral_fns: Vec<String>,
    rewritten_origportal_fns: Vec<String>,
    stack_leaves_above_fns: Vec<String>,
    stack_observes_fns: Vec<String>,
    stack_param_slots_fns: Vec<(String, Vec<u8>)>,
    stack_returns_index_fns: Vec<String>,
    stack_sensitive_ready: bool,
    /// Sparse: `FunDecl.def_id` whose `returns_owned_scope` is true.
    /// Default is false; restore clears every decl then sets these.
    returns_owned_scope: Vec<u64>,
    /// Sparse: `FunDecl.def_id` whose `returns_rooted_value` is true.
    returns_rooted_value: Vec<u64>,
}

const LINK_HOLD_NONE: u8 = 0;
const LINK_HOLD_READ: u8 = 1;
const LINK_HOLD_WRITE: u8 = 2;

static LLBC_LINK_LOCK: parking_lot::RwLock<()> = parking_lot::RwLock::new(());

thread_local! {
    static LLBC_LINK_HOLD: std::cell::Cell<u8> = const { std::cell::Cell::new(LINK_HOLD_NONE) };
}

struct LinkHoldReset {
    prev: u8,
}

impl Drop for LinkHoldReset {
    fn drop(&mut self) {
        LLBC_LINK_HOLD.with(|hold| hold.set(self.prev));
    }
}

struct LinkStateRestore<'a> {
    snapshots: Vec<(&'a Llbc, LinkStateSnapshot)>,
}

impl Drop for LinkStateRestore<'_> {
    fn drop(&mut self) {
        for (llbc, snapshot) in self.snapshots.drain(..) {
            llbc.restore_link_state(snapshot);
        }
    }
}

/// Snapshot every listed artefact's link-side tables, run `f`, and restore
/// them afterwards (including when `f` panics).
///
/// Nested write on the same thread skips a second lock acquire and still
/// snapshots. Nested write under a read on the same thread panics.
pub fn with_llbc_link_write<'a, R>(
    llbcs: impl IntoIterator<Item = &'a Llbc>,
    f: impl FnOnce() -> R,
) -> R {
    let llbcs: Vec<&'a Llbc> = llbcs.into_iter().collect();
    let run = || {
        let snapshots = llbcs
            .iter()
            .copied()
            .map(|llbc| (llbc, llbc.snapshot_link_state()))
            .collect();
        let _restore = LinkStateRestore { snapshots };
        f()
    };
    match LLBC_LINK_HOLD.with(|hold| hold.get()) {
        LINK_HOLD_WRITE => run(),
        LINK_HOLD_READ => panic!(
            "with_llbc_link_write nested under with_llbc_link_read on the same thread; \
             take the write lock at the outermost frame"
        ),
        _ => {
            let _lock = LLBC_LINK_LOCK.write();
            LLBC_LINK_HOLD.with(|hold| hold.set(LINK_HOLD_WRITE));
            let _reset = LinkHoldReset {
                prev: LINK_HOLD_NONE,
            };
            run()
        }
    }
}

/// Hold the process-wide link-state read lock for the duration of `f`.
///
/// Nested read under a read or write on the same thread is a no-op.
pub fn with_llbc_link_read<'a, R>(
    llbcs: impl IntoIterator<Item = &'a Llbc>,
    f: impl FnOnce() -> R,
) -> R {
    let _llbcs = llbcs;
    match LLBC_LINK_HOLD.with(|hold| hold.get()) {
        LINK_HOLD_READ | LINK_HOLD_WRITE => f(),
        _ => {
            let _lock = LLBC_LINK_LOCK.read();
            LLBC_LINK_HOLD.with(|hold| hold.set(LINK_HOLD_READ));
            let _reset = LinkHoldReset {
                prev: LINK_HOLD_NONE,
            };
            f()
        }
    }
}

/// Present (`Some`) table indexes, sorted by `(name_path, index)`.
fn name_sorted_present_ids<T>(table: &[Option<T>], name: impl Fn(&T) -> &str) -> Vec<usize> {
    let mut ids: Vec<usize> = table
        .iter()
        .enumerate()
        .filter_map(|(i, slot)| slot.as_ref().map(|_| i))
        .collect();
    ids.sort_unstable_by(|&a, &b| {
        name(table[a].as_ref().unwrap())
            .cmp(name(table[b].as_ref().unwrap()))
            .then(a.cmp(&b))
    });
    ids
}

/// Entries of `table` whose name is `path`, in table-index order. `index` is the
/// `name_sorted_present_ids` index of `table`, built on first use.
fn present_named<'a, T>(
    table: &'a [Option<T>],
    index: &'a std::sync::OnceLock<Vec<usize>>,
    name: impl Fn(&T) -> &str,
    path: &str,
) -> impl Iterator<Item = &'a T> + 'a {
    let index = index.get_or_init(|| name_sorted_present_ids(table, &name));
    let start = index.partition_point(|&i| name(table[i].as_ref().unwrap()) < path);
    let end = index.partition_point(|&i| name(table[i].as_ref().unwrap()) <= path);
    index[start..end]
        .iter()
        .map(|&i| table[i].as_ref().unwrap())
}

impl Llbc {
    /// Load and parse a `.llbc` / `.ullbc` JSON file.
    ///
    /// The file is memory-mapped while the document is deserialized; function
    /// bodies keep file offsets into that mapping. [`Llbc::release_mapped_backings`]
    /// drops the mapping so later readers read the range from the file handle
    /// opened here. The caller must not truncate or rewrite the file in place
    /// while the returned `Llbc` is alive. Replace it by rename instead. On
    /// Windows a mapped destination cannot be replaced until the mapping is
    /// dropped.
    #[allow(unsafe_code)]
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SchemaError> {
        let file = std::fs::File::open(path.as_ref()).map_err(SchemaError::Io)?;
        if file.metadata().map_err(SchemaError::Io)?.len() == 0 {
            return Self::from_slice(&[]);
        }
        // SAFETY: the artefact is published by rename — llbc_extract.py
        // (via extract-llbc.py) and the LLBC store both write a sibling
        // temp file and `os.replace` it — so a mapped file is never
        // truncated or rewritten while a reader holds it
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(SchemaError::Io)?;
        #[cfg(unix)]
        let _ = map.advise(memmap2::Advice::Sequential);
        let file = std::sync::Arc::new(file);
        let backing = std::sync::Arc::new(raw_body::Backing::Mapped(map));
        let mut llbc =
            raw_body::with_parse_backing(&file, &backing, || Self::parse_slice(&backing))?;
        backing.advise_dont_need();
        llbc.backing = Some(backing);
        Ok(llbc)
    }

    /// Re-advise clean page-table entries (`MADV_DONTNEED`) for the mapped
    /// `.ullbc` backing and any attached layout sidecar so pages faulted in
    /// during body lowering do not remain pinned in RSS across phases.
    pub fn release_clean_mmap_pages(&self) {
        if let Some(backing) = &self.backing {
            backing.advise_dont_need();
        }
        if let Some(sidecar) = &self.layout_sidecar {
            sidecar.release_clean_mmap_pages();
        }
    }

    /// Parse a `.llbc` / `.ullbc` artefact from an in-memory byte slice.
    ///
    /// Panics when a declaration does not decode ([`Self::undecodable`]).
    /// Bodies are projected lazily, so a malformed fixture would otherwise
    /// read as an opaque callee or an unlowerable statement. Artefacts
    /// loaded from a file ([`Self::load`]) are not checked.
    pub fn from_slice(bytes: &[u8]) -> Result<Self, SchemaError> {
        let llbc = Self::parse_slice(bytes)?;
        let errors = llbc.undecodable();
        assert!(
            errors.is_empty(),
            "LLBC fixture does not decode:\n{}",
            errors.join("\n")
        );
        Ok(llbc)
    }

    /// [`Self::from_slice`] for a fixture that is malformed on purpose.
    pub fn from_slice_lenient(bytes: &[u8]) -> Result<Self, SchemaError> {
        Self::parse_slice(bytes)
    }

    /// Every body, statement, terminator, type declaration and type node
    /// that does not project to a typed value, one line each.
    pub fn undecodable(&self) -> Vec<String> {
        let mut errors = Vec::new();
        for decl in self.iter_type_decls() {
            decl.undecodable(&mut errors);
        }
        for decl in self.iter_fun_decls() {
            decl.undecodable(self, &mut errors);
        }
        errors
    }

    fn parse_slice(bytes: &[u8]) -> Result<Self, SchemaError> {
        // Two single-purpose passes over `bytes`, never a full
        // `serde_json::Value` of the whole document (which costs
        // ~26× the input bytes as an exploded node tree):
        //   1. `collect_dedup_bodies` scans the raw bytes for inline
        //      `"Value":[id, body]` type occurrences, keeping only
        //      each small `body`'s raw text and discarding the rest.
        //   2. `from_slice` streams the bytes straight into the typed
        //      `LlbcFile` without the intermediate Value.
        // Peak settles at the larger of {bytes + dedup bodies} and
        // {bytes + LlbcFile}.
        let mut dedup_adt: Vec<(u64, u64)> = Vec::new();
        let mut dedup_body: Vec<(u64, DedupBody)> = Vec::new();
        let mut dedup_trait: Vec<(u64, DedupBody)> = Vec::new();
        let mut dedup_const: Vec<(u64, DedupBody)> = Vec::new();
        let mut dedup_layout: Vec<(u64, DedupBody)> = Vec::new();
        let mut span_bodies: Vec<(u32, ullbc::SpanData)> = Vec::new();
        let mut file: LlbcFile = if bytes.len() >= 1_000_000 {
            std::thread::scope(|scope| {
                let scan = scope.spawn(|| {
                    collect_dedup_bodies(
                        bytes,
                        &mut dedup_adt,
                        &mut dedup_body,
                        &mut dedup_trait,
                        &mut dedup_const,
                        &mut dedup_layout,
                        &mut span_bodies,
                    );
                });
                // Keep `from_slice` on the calling thread so `raw_body::PARSE_BACKING`
                // thread-local storage remains visible to `RawBody::deserialize`.
                let parsed = serde_json::from_slice(bytes).map_err(SchemaError::Parse);
                scan.join().expect("collect_dedup_bodies panicked");
                parsed
            })?
        } else {
            collect_dedup_bodies(
                bytes,
                &mut dedup_adt,
                &mut dedup_body,
                &mut dedup_trait,
                &mut dedup_const,
                &mut dedup_layout,
                &mut span_bodies,
            );
            serde_json::from_slice(bytes).map_err(SchemaError::Parse)?
        };
        sort_unique_by_key(&mut dedup_adt, |p| p.0);
        sort_unique_by_key(&mut dedup_body, |p| p.0);
        sort_unique_by_key(&mut dedup_trait, |p| p.0);
        sort_unique_by_key(&mut dedup_const, |p| p.0);
        sort_unique_by_key(&mut dedup_layout, |p| p.0);
        sort_unique_by_key(&mut span_bodies, |p| p.0);
        ullbc::attach_promoted_inits(&mut file, &dedup_const);
        dedup_adt.shrink_to_fit();
        dedup_body.shrink_to_fit();
        dedup_trait.shrink_to_fit();
        dedup_const.shrink_to_fit();
        dedup_layout.shrink_to_fit();
        span_bodies.shrink_to_fit();
        {
            let t = &mut file.translated;
            t.target_information.shrink_to_fit();
            t.fun_decls.shrink_to_fit();
            if let Some(v) = t.target_fun_decls.as_mut() {
                v.shrink_to_fit();
            }
            if let Some(v) = t.target_integer_literals.as_mut() {
                v.shrink_to_fit();
            }
            t.global_decls.shrink_to_fit();
            t.type_decls.shrink_to_fit();
            t.trait_decls.shrink_to_fit();
            t.assoc_item_names.shrink_to_fit();
            t.trait_impls.shrink_to_fit();
            t.trait_impl_methods.shrink_to_fit();
            t.trait_impl_generics.shrink_to_fit();
            t.trait_impl_types.shrink_to_fit();
            t.files.shrink_to_fit();
        }
        Ok(Self {
            file,
            dedup_adt,
            dedup_body: DedupTable::from_sorted(dedup_body),
            dedup_trait: DedupTable::from_sorted(dedup_trait),
            dedup_const: DedupTable::from_sorted(dedup_const),
            dedup_layout: DedupTable::from_sorted(dedup_layout),
            span_bodies,
            transparent_scalar_kinds: parking_lot::RwLock::new(Vec::new()),
            raw_struct_paths: parking_lot::RwLock::new(Vec::new()),
            raw_pointee_paths: parking_lot::RwLock::new(Vec::new()),
            raw_alloc_flavor_paths: parking_lot::RwLock::new(Vec::new()),
            foldable_const_lits: parking_lot::RwLock::new(Vec::new()),
            eval_hook_graphs: parking_lot::RwLock::new(Vec::new()),
            profilefunc_graphs: parking_lot::RwLock::new(Vec::new()),
            profilefunc_spellings: parking_lot::RwLock::new(Vec::new()),
            root_stack_effects: parking_lot::RwLock::new((Vec::new(), Vec::new())),
            exception_carrier: parking_lot::RwLock::new(String::new()),
            layout_sidecar: None,
            eval_fn_type_id: std::sync::OnceLock::new(),
            body_crate_roots: std::sync::OnceLock::new(),
            stack_sensitive_fns: parking_lot::RwLock::new(Vec::new()),
            stack_sensitive_ready: std::sync::atomic::AtomicBool::new(false),
            stack_depth_neutral_fns: parking_lot::RwLock::new(Vec::new()),
            rewritten_origportal_fns: parking_lot::RwLock::new(Vec::new()),
            stack_leaves_above_fns: parking_lot::RwLock::new(Vec::new()),
            stack_observes_fns: parking_lot::RwLock::new(Vec::new()),
            stack_param_slots_fns: parking_lot::RwLock::new(Vec::new()),
            stack_returns_index_fns: parking_lot::RwLock::new(Vec::new()),
            trait_assoc_index: std::sync::OnceLock::new(),
            drop_impl_owners: std::sync::OnceLock::new(),
            trait_impl_rows_by_trait: std::sync::OnceLock::new(),
            fun_decl_ids_by_name: std::sync::OnceLock::new(),
            type_decl_ids_by_name: std::sync::OnceLock::new(),
            trait_decl_ids_by_name: std::sync::OnceLock::new(),
            call_target_trampolines_by_leaf: std::sync::OnceLock::new(),
            derived: std::sync::OnceLock::new(),
            type_flag_memo: std::sync::Mutex::new(Vec::new()),
            backing: None,
        })
    }

    /// Merge transparent scalar shapes discovered across the linked LLBC set.
    /// Entries are kept sorted for deterministic, allocation-free lookup.
    pub fn register_transparent_scalar_kinds(
        &self,
        entries: impl IntoIterator<Item = (String, TransparentScalarKind)>,
    ) {
        let mut kinds = self.transparent_scalar_kinds.write();
        for (path, kind) in entries {
            match kinds.binary_search_by(|(known, _)| known.cmp(&path)) {
                Ok(index) => assert_eq!(
                    kinds[index].1, kind,
                    "transparent scalar type {path} has inconsistent linked definitions"
                ),
                Err(index) => kinds.insert(index, (path, kind)),
            }
        }
    }

    /// Store one folded initializer on the global `def_id` names.
    ///
    /// Two writes of the same id must carry the same literal. The id is
    /// this artefact's decl id, so a sibling global that renders the same
    /// `name_path` keeps its own slot.
    pub fn register_foldable_const_lit(&self, def_id: u64, encoded: String) {
        let mut lits = self.foldable_const_lits.write();
        match lits.binary_search_by_key(&def_id, |row| row.0) {
            Ok(index) => assert_eq!(
                lits[index].1, encoded,
                "foldable const def_id {def_id} has inconsistent linked definitions"
            ),
            Err(index) => lits.insert(index, (def_id, encoded)),
        }
    }

    /// Publish the prebuilt eval-hook family harvested from the linked
    /// artefacts. Later readers see this list; an empty publish clears it.
    pub fn set_eval_hook_graphs(&self, paths: Vec<String>) {
        *self.eval_hook_graphs.write() = paths;
    }

    /// Crate-stripped paths of `register_eval_override`'s target and of
    /// `plain_eval_fn_addr`'s function, when the translator has published
    /// them. Empty before that publish.
    pub fn eval_hook_graphs(&self) -> Vec<String> {
        self.eval_hook_graphs.read().clone()
    }

    /// Publish the `ProfileFunc` family harvested from the linked artefacts
    /// (`setllprofile` / `store_profilefunc` / `_trace`). An empty publish
    /// clears it.
    pub fn set_profilefunc_graphs(&self, paths: Vec<String>) {
        *self.profilefunc_graphs.write() = paths;
    }

    /// Crate-stripped paths of functions stored into `profilefunc`, when
    /// the translator has published them. Empty before that publish.
    pub fn profilefunc_graphs(&self) -> Vec<String> {
        self.profilefunc_graphs.read().clone()
    }

    /// Publish the type spellings of the `ProfileFunc` slot (alias leaf,
    /// `Option<…>`, expanded `fn(...)` after alias peel). An empty publish
    /// clears it.
    pub fn set_profilefunc_spellings(&self, spellings: Vec<String>) {
        *self.profilefunc_spellings.write() = spellings;
    }

    /// Published `ProfileFunc` type spellings. Empty before that publish.
    pub fn profilefunc_spellings(&self) -> Vec<String> {
        self.profilefunc_spellings.read().clone()
    }

    /// Publish the root-stack effects harvested from other artefacts of the
    /// same translation input: `crates` names every crate whose bodies were
    /// analysed, `touching` the paths of those that can change the stack.
    /// Publish the exception carrier's qualified ADT path. Empty clears it.
    pub fn set_exception_carrier(&self, path: &str) {
        *self.exception_carrier.write() = path.to_string();
    }

    /// The published exception carrier path, or empty when none is named.
    pub fn exception_carrier(&self) -> String {
        self.exception_carrier.read().clone()
    }

    pub fn set_root_stack_effects(&self, crates: Vec<String>, mut touching: Vec<String>) {
        touching.sort();
        touching.dedup();
        *self.root_stack_effects.write() = (crates, touching);
    }

    /// Whether the body at `path` in crate `krate` can change the root
    /// stack, as published by [`Self::set_root_stack_effects`].  `None` when
    /// that crate was not analysed.
    pub fn root_stack_effect(&self, krate: &str, path: &str) -> Option<bool> {
        let effects = self.root_stack_effects.read();
        if !effects.0.iter().any(|c| c == krate) {
            return None;
        }
        Some(effects.1.binary_search_by(|p| p.as_str().cmp(path)).is_ok())
    }

    /// Whether any other artefact's root-stack effects were published here.
    pub fn has_root_stack_effects(&self) -> bool {
        !self.root_stack_effects.read().0.is_empty()
    }

    /// Dedup id of `register_eval_override`'s parameter type.
    ///
    /// Scans every `FunDecl` the artefact carries, including an external
    /// declaration whose body is `Opaque`. The id is computed once.
    pub fn eval_fn_type_id(&self) -> Option<u64> {
        *self.eval_fn_type_id.get_or_init(|| {
            self.file
                .translated
                .fun_decls
                .iter()
                .flatten()
                .find(|fd| {
                    fd.item_meta
                        .name_path_str()
                        .ends_with("::call::register_eval_override")
                })
                .and_then(|fd| fd.signature.inputs.first())
                .and_then(tyref_dedup_id)
        })
    }

    /// Whether some `FunDecl` whose first name segment is `crate_root`
    /// carries an unstructured body. The root set is computed once.
    pub fn has_body_under_crate_root(&self, crate_root: &str) -> bool {
        self.body_crate_roots
            .get_or_init(|| {
                let mut roots: Vec<String> = self
                    .iter_fun_decls()
                    .filter(|fd| fd.has_unstructured_body())
                    .filter_map(|fd| match fd.item_meta.name.first() {
                        Some(ullbc::NameSeg::Ident { ident: (root, _) }) => Some(root.clone()),
                        _ => None,
                    })
                    .collect();
                roots.sort();
                roots.dedup();
                roots
            })
            .binary_search_by(|root| root.as_str().cmp(crate_root))
            .is_ok()
    }

    /// Record function identities whose shadow-stack effect a caller cannot see
    /// past.  See the `stack_sensitive_fns` field.
    pub fn register_stack_sensitive_fns(&self, identities: impl IntoIterator<Item = String>) {
        let mut known = self.stack_sensitive_fns.write();
        known.extend(identities);
        known.sort();
        known.dedup();
    }

    /// Declare the registered set complete: every function this artefact
    /// defines has been classified.
    pub fn mark_stack_sensitive_fns_complete(&self) {
        self.stack_sensitive_ready
            .store(true, std::sync::atomic::Ordering::Release);
    }

    /// Whether [`mark_stack_sensitive_fns_complete`](Self::mark_stack_sensitive_fns_complete)
    /// ran.  Until it has, no callee's stack effect is known.
    pub fn stack_sensitive_fns_complete(&self) -> bool {
        self.stack_sensitive_ready
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether `identity` was registered through
    /// [`register_stack_sensitive_fns`](Self::register_stack_sensitive_fns).
    pub fn is_stack_sensitive_fn(&self, identity: &str) -> bool {
        self.stack_sensitive_fns
            .read()
            .binary_search_by(|known| known.as_str().cmp(identity))
            .is_ok()
    }

    /// Record function identities whose body opens and closes a `RootScope`.
    pub fn register_stack_depth_neutral_fns(&self, identities: impl IntoIterator<Item = String>) {
        let mut known = self.stack_depth_neutral_fns.write();
        known.extend(identities);
        known.sort();
        known.dedup();
    }

    /// Whether `identity` was registered through
    /// [`register_stack_depth_neutral_fns`](Self::register_stack_depth_neutral_fns).
    pub fn is_stack_depth_neutral_fn(&self, identity: &str) -> bool {
        self.stack_depth_neutral_fns
            .read()
            .binary_search_by(|known| known.as_str().cmp(identity))
            .is_ok()
    }

    /// Record function paths (crate prefix stripped) that the configured
    /// jitdrivers' `rewrite_jit_merge_point` turns into a portal-runner stub.
    pub fn register_rewritten_origportal_fns(&self, paths: impl IntoIterator<Item = String>) {
        let mut known = self.rewritten_origportal_fns.write();
        known.extend(paths);
        known.sort();
        known.dedup();
    }

    /// Whether `path` was registered through
    /// [`register_rewritten_origportal_fns`](Self::register_rewritten_origportal_fns).
    pub fn is_rewritten_origportal_fn(&self, path: &str) -> bool {
        self.rewritten_origportal_fns
            .read()
            .binary_search_by(|known| known.as_str().cmp(path))
            .is_ok()
    }

    /// Record function identities that leave slots published above entry.
    pub fn register_stack_leaves_above_fns(&self, identities: impl IntoIterator<Item = String>) {
        let mut known = self.stack_leaves_above_fns.write();
        known.extend(identities);
        known.sort();
        known.dedup();
    }

    /// Whether `identity` was registered through
    /// [`register_stack_leaves_above_fns`](Self::register_stack_leaves_above_fns).
    pub fn is_stack_leaves_above_fn(&self, identity: &str) -> bool {
        self.stack_leaves_above_fns
            .read()
            .binary_search_by(|known| known.as_str().cmp(identity))
            .is_ok()
    }

    /// Record function identities that can touch a slot below their entry.
    pub fn register_stack_observes_fns(&self, identities: impl IntoIterator<Item = String>) {
        let mut known = self.stack_observes_fns.write();
        known.extend(identities);
        known.sort();
        known.dedup();
    }

    /// Whether `identity` was registered through
    /// [`register_stack_observes_fns`](Self::register_stack_observes_fns).
    pub fn is_stack_observes_fn(&self, identity: &str) -> bool {
        self.stack_observes_fns
            .read()
            .binary_search_by(|known| known.as_str().cmp(identity))
            .is_ok()
    }

    /// Record functions that index the shadow stack through a parameter.
    pub fn register_stack_param_slots_fns(
        &self,
        rows: impl IntoIterator<Item = (String, Vec<u8>)>,
    ) {
        let mut known = self.stack_param_slots_fns.write();
        known.extend(rows);
        known.sort_by(|a, b| a.0.cmp(&b.0));
        let mut merged: Vec<(String, Vec<u8>)> = Vec::new();
        for (identity, slots) in known.drain(..) {
            if let Some(last) = merged.last_mut()
                && last.0 == identity
            {
                last.1.extend(slots);
                last.1.sort_unstable();
                last.1.dedup();
                continue;
            }
            let mut slots = slots;
            slots.sort_unstable();
            slots.dedup();
            merged.push((identity, slots));
        }
        *known = merged;
    }

    /// Parameter positions `identity` uses as shadow-stack indices, if any.
    pub fn stack_param_slots(&self, identity: &str) -> Option<Vec<u8>> {
        let known = self.stack_param_slots_fns.read();
        let i = known
            .binary_search_by(|(known, _)| known.as_str().cmp(identity))
            .ok()?;
        Some(known[i].1.clone())
    }

    /// Record function identities whose every reachable return is an own
    /// shadow-stack index relative to entry.
    pub fn register_stack_returns_index_fns(&self, identities: impl IntoIterator<Item = String>) {
        let mut known = self.stack_returns_index_fns.write();
        known.extend(identities);
        known.sort();
        known.dedup();
    }

    /// Whether `identity` was registered through
    /// [`register_stack_returns_index_fns`](Self::register_stack_returns_index_fns).
    pub fn is_stack_returns_index_fn(&self, identity: &str) -> bool {
        self.stack_returns_index_fns
            .read()
            .binary_search_by(|known| known.as_str().cmp(identity))
            .is_ok()
    }

    /// Snapshot the link-side tables tests publish onto a shared parse.
    ///
    /// Tests that publish link state onto a shared parse restore it afterwards.
    pub fn snapshot_link_state(&self) -> LinkStateSnapshot {
        LinkStateSnapshot {
            transparent_scalar_kinds: self.transparent_scalar_kinds.read().clone(),
            foldable_const_lits: self.foldable_const_lits.read().clone(),
            eval_hook_graphs: self.eval_hook_graphs.read().clone(),
            profilefunc_graphs: self.profilefunc_graphs.read().clone(),
            profilefunc_spellings: self.profilefunc_spellings.read().clone(),
            exception_carrier: self.exception_carrier.read().clone(),
            root_stack_effects: self.root_stack_effects.read().clone(),
            stack_sensitive_fns: self.stack_sensitive_fns.read().clone(),
            stack_depth_neutral_fns: self.stack_depth_neutral_fns.read().clone(),
            rewritten_origportal_fns: self.rewritten_origportal_fns.read().clone(),
            stack_leaves_above_fns: self.stack_leaves_above_fns.read().clone(),
            stack_observes_fns: self.stack_observes_fns.read().clone(),
            stack_param_slots_fns: self.stack_param_slots_fns.read().clone(),
            stack_returns_index_fns: self.stack_returns_index_fns.read().clone(),
            stack_sensitive_ready: self
                .stack_sensitive_ready
                .load(std::sync::atomic::Ordering::Acquire),
            returns_owned_scope: self.flagged_fun_decls(|fd| &fd.returns_owned_scope),
            returns_rooted_value: self.flagged_fun_decls(|fd| &fd.returns_rooted_value),
        }
    }

    /// `def_id` of every declaration whose `flag` is set.
    fn flagged_fun_decls(
        &self,
        flag: impl Fn(&ullbc::FunDecl) -> &std::sync::atomic::AtomicBool,
    ) -> Vec<u64> {
        self.iter_fun_decls()
            .filter(|fd| flag(fd).load(std::sync::atomic::Ordering::Relaxed))
            .map(|fd| fd.def_id)
            .collect()
    }

    /// Set `flag` on exactly the declarations in `ids`.
    fn restore_fun_decl_flag(
        &self,
        mut ids: Vec<u64>,
        flag: impl Fn(&ullbc::FunDecl) -> &std::sync::atomic::AtomicBool,
    ) {
        ids.sort_unstable();
        for fd in self.iter_fun_decls() {
            flag(fd).store(
                ids.binary_search(&fd.def_id).is_ok(),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    /// Replace the link-side tables with a [`Self::snapshot_link_state`] copy.
    ///
    /// Tests that publish link state onto a shared parse restore it afterwards.
    pub fn restore_link_state(&self, snapshot: LinkStateSnapshot) {
        *self.transparent_scalar_kinds.write() = snapshot.transparent_scalar_kinds;
        *self.foldable_const_lits.write() = snapshot.foldable_const_lits;
        *self.eval_hook_graphs.write() = snapshot.eval_hook_graphs;
        *self.profilefunc_graphs.write() = snapshot.profilefunc_graphs;
        *self.profilefunc_spellings.write() = snapshot.profilefunc_spellings;
        *self.exception_carrier.write() = snapshot.exception_carrier;
        *self.root_stack_effects.write() = snapshot.root_stack_effects;
        *self.stack_sensitive_fns.write() = snapshot.stack_sensitive_fns;
        *self.stack_depth_neutral_fns.write() = snapshot.stack_depth_neutral_fns;
        *self.rewritten_origportal_fns.write() = snapshot.rewritten_origportal_fns;
        *self.stack_leaves_above_fns.write() = snapshot.stack_leaves_above_fns;
        *self.stack_observes_fns.write() = snapshot.stack_observes_fns;
        *self.stack_param_slots_fns.write() = snapshot.stack_param_slots_fns;
        *self.stack_returns_index_fns.write() = snapshot.stack_returns_index_fns;
        self.stack_sensitive_ready.store(
            snapshot.stack_sensitive_ready,
            std::sync::atomic::Ordering::Release,
        );
        self.restore_fun_decl_flag(snapshot.returns_owned_scope, |fd| &fd.returns_owned_scope);
        self.restore_fun_decl_flag(snapshot.returns_rooted_value, |fd| &fd.returns_rooted_value);
    }

    /// The folded initializer stored on `def_id`, if this artefact has one.
    pub fn foldable_const_lit(&self, def_id: u64) -> Option<String> {
        let lits = self.foldable_const_lits.read();
        let index = lits.binary_search_by_key(&def_id, |row| row.0).ok()?;
        Some(lits[index].1.clone())
    }

    /// Look up the linked scalar shape of an opaque transparent declaration.
    pub fn transparent_scalar_kind(&self, path: &str) -> Option<TransparentScalarKind> {
        let kinds = self.transparent_scalar_kinds.read();
        let index = kinds
            .binary_search_by(|(known, _)| known.as_str().cmp(path))
            .ok()?;
        Some(kinds[index].1)
    }

    /// Merge all-raw struct paths discovered across the linked LLBC set.
    /// Entries are kept sorted for deterministic, allocation-free lookup.
    pub fn register_raw_struct_paths(&self, entries: impl IntoIterator<Item = String>) {
        let mut paths = self.raw_struct_paths.write();
        for path in entries {
            if let Err(index) = paths.binary_search(&path) {
                paths.insert(index, path);
            }
        }
    }

    /// Whether `path` is a by-value raw struct in some artefact of the
    /// linked translation input.
    pub fn is_raw_struct_path(&self, path: &str) -> bool {
        self.raw_struct_paths
            .read()
            .binary_search_by(|known| known.as_str().cmp(path))
            .is_ok()
    }

    /// Merge the raw-storage struct and enum paths discovered across the
    /// linked LLBC set. Entries are kept sorted.
    pub fn register_raw_pointee_paths(&self, entries: impl IntoIterator<Item = String>) {
        let mut paths = self.raw_pointee_paths.write();
        for path in entries {
            if let Err(index) = paths.binary_search(&path) {
                paths.insert(index, path);
            }
        }
    }

    /// Whether a pointer to `path` is an address word: `path` is raw storage
    /// in some artefact of the linked translation input.
    pub fn is_raw_pointee_path(&self, path: &str) -> bool {
        self.raw_pointee_paths
            .read()
            .binary_search_by(|known| known.as_str().cmp(path))
            .is_ok()
    }

    /// Merge harvested `_alloc_flavor_ = raw` struct names. Entries are
    /// kept sorted; both the bare leaf (`CodeObject`) and a crate-stripped
    /// qualified path are stored, matching the harvest set.
    pub fn register_raw_alloc_flavor_paths(&self, entries: impl IntoIterator<Item = String>) {
        let mut paths = self.raw_alloc_flavor_paths.write();
        for path in entries {
            if let Err(index) = paths.binary_search(&path) {
                paths.insert(index, path);
            }
        }
    }

    /// Whether `path` names a struct harvested as `_alloc_flavor_ = raw`.
    ///
    /// The harvest stores the crate-stripped intern key
    /// (`bytecode::CodeObject`). A TypeDecl `name_path` still carries the
    /// crate (`rustpython_compiler_core::bytecode::CodeObject`); strip that
    /// first segment the way `alloc_flavor_raw_contains` does. A stored
    /// bare leaf still matches the query leaf.
    pub fn is_raw_alloc_flavor_path(&self, path: &str) -> bool {
        let paths = self.raw_alloc_flavor_paths.read();
        if paths.is_empty() {
            return false;
        }
        if Self::raw_alloc_flavor_contains(&paths, path) {
            return true;
        }
        if let Some((_, stripped)) = path.split_once("::")
            && Self::raw_alloc_flavor_contains(&paths, stripped)
        {
            return true;
        }
        let leaf = path.rsplit("::").next().unwrap_or(path);
        let leaf = leaf.split('<').next().unwrap_or(leaf);
        leaf != path && Self::raw_alloc_flavor_contains(&paths, leaf)
    }

    fn raw_alloc_flavor_contains(paths: &[String], key: &str) -> bool {
        paths
            .binary_search_by(|known| known.as_str().cmp(key))
            .is_ok()
    }

    /// Resolve a Charon `Deduplicated: <id>` type reference to the
    /// underlying ADT `def_id` (suitable for [`Self::type_by_id`]).
    /// Returns `None` for non-ADT types (primitives, references,
    /// tuples) and for ids whose inline form never appeared in the
    /// LLBC.  See the [`Self::dedup_adt`] field doc for context.
    pub fn dedup_to_adt_def_id(&self, id: u64) -> Option<u64> {
        self.dedup_adt
            .binary_search_by_key(&id, |&(d, _)| d)
            .ok()
            .map(|i| self.dedup_adt[i].1)
    }

    /// ADT `def_id` of a global's declared type, if that type is an ADT.
    /// [`GlobalTy::Adt`] is the inline id; [`GlobalTy::Dedup`] is resolved
    /// through [`Self::dedup_to_adt_def_id`]. Integer widths return `None`.
    pub fn global_ty_adt_def_id(&self, gd: &GlobalDecl) -> Option<u64> {
        match gd.ty.as_ref()? {
            GlobalTy::Adt(id) => Some(*id),
            GlobalTy::Dedup(id) => self.dedup_to_adt_def_id(*id),
            GlobalTy::Signed(_) | GlobalTy::Unsigned(_) => None,
        }
    }

    /// Resolve a Charon `Deduplicated: <id>` reference to its
    /// underlying inline body (a `serde_json::Value` of the same
    /// shape Charon emits inline for a `Value: [id, body]`).
    /// Returns `None` for ids whose inline form never appeared in
    /// this LLBC.  See the [`Self::dedup_body`] field doc for
    /// context.
    pub fn dedup_body(&self, id: u64) -> Option<&serde_json::Value> {
        self.dedup_body.get(id)
    }

    /// Upper bound (exclusive) on ids stored in [`Self::dedup_body`].
    /// `dedup_body` is sorted and deduplicated by id on load.
    pub fn dedup_body_table_len(&self) -> usize {
        self.dedup_body.table_len()
    }

    /// A trait-ref body stored under its own hash-cons id space.
    pub fn dedup_trait_body(&self, id: u64) -> Option<&serde_json::Value> {
        self.dedup_trait.get(id)
    }

    pub fn dedup_const_body(&self, id: u64) -> Option<&serde_json::Value> {
        self.dedup_const.get(id)
    }

    /// The `ConstantExprKind` of a `ConstantExpr`. The expression is
    /// `[kind, ty]`, spelled inline, as `{"Value": [id, [kind, ty]]}` at its
    /// first occurrence, or as `{"Deduplicated": id}` afterwards.
    pub fn const_expr_kind(&self, expr: &serde_json::Value) -> Option<serde_json::Value> {
        self.const_expr_body(expr)?.first().cloned()
    }

    /// The `ty` of a `ConstantExpr`, the second half of its `[kind, ty]`.
    pub fn const_expr_ty<'a>(
        &'a self,
        expr: &'a serde_json::Value,
    ) -> Option<&'a serde_json::Value> {
        self.const_expr_body(expr)?.get(1)
    }

    fn const_expr_body<'a>(
        &'a self,
        expr: &'a serde_json::Value,
    ) -> Option<&'a Vec<serde_json::Value>> {
        let body = if let Some(pair) = expr.get("Value").and_then(serde_json::Value::as_array) {
            pair.get(1)?
        } else if let Some(id) = expr.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            self.dedup_const_body(id)?
        } else {
            expr
        };
        body.as_array()
    }

    /// The literal of a `ConstantExpr` in `Literal` form: an `Integer` kind
    /// becomes `{"Scalar": ...}`; `Bool` / `Char` / `Float` / `Str` /
    /// `ByteStr` are already literals. `None` for any other kind.
    pub fn const_expr_literal(&self, expr: &serde_json::Value) -> Option<serde_json::Value> {
        let kind = self.const_expr_kind(expr)?;
        if let Some(int) = kind.get("Integer") {
            return Some(serde_json::json!({ "Scalar": int }));
        }
        ["Bool", "Char", "Float", "Str", "ByteStr"]
            .iter()
            .any(|lit| kind.get(*lit).is_some())
            .then_some(kind)
    }

    /// A layout scalar `{"Constant": ...}`. Its ids are not MIR const ids.
    pub fn layout_scalar_body(&self, id: u64) -> Option<&serde_json::Value> {
        self.dedup_layout.get(id)
    }

    /// Resolve `span`. [`ullbc::SpanRef::Deduplicated`] reads the span table
    /// built at load; an id that never appeared inline is `None`.
    pub fn span_data<'a>(&'a self, span: &'a ullbc::SpanRef) -> Option<&'a ullbc::SpanData> {
        match span {
            ullbc::SpanRef::Inline(data) => Some(data),
            ullbc::SpanRef::Deduplicated(id) => {
                let id = u32::try_from(*id).ok()?;
                let i = self.span_bodies.binary_search_by_key(&id, |p| p.0).ok()?;
                Some(&self.span_bodies[i].1)
            }
        }
    }

    /// Look up a local-crate function whose name ends with `::<name>`.
    pub fn local_fn(&self, name: &str) -> Option<&FunDecl> {
        let suffix = format!("::{name}");
        for f in self.iter_local_fns() {
            let path = f.item_meta.name_path_str();
            if path == name || path.ends_with(&suffix) {
                return Some(f);
            }
        }
        None
    }

    /// Look up a `FunDecl` by its Charon `def_id`. The `fun_decls`
    /// array is indexed by `def_id` (verified against extracted
    /// corpora), so this is an O(1) bounds-checked lookup.
    pub fn fn_by_id(&self, def_id: u64) -> Option<&FunDecl> {
        self.file
            .translated
            .fun_decls
            .get(def_id as usize)?
            .as_ref()
    }

    /// Look up a `GlobalDecl` by its Charon `def_id`. Same indexing
    /// invariant as [`fn_by_id`].
    pub fn global_by_id(&self, def_id: u64) -> Option<&GlobalDecl> {
        self.file
            .translated
            .global_decls
            .get(def_id as usize)?
            .as_ref()
    }

    /// Look up a `TypeDecl` by its Charon `def_id`. Same indexing
    /// invariant as [`fn_by_id`].
    pub fn type_by_id(&self, def_id: u64) -> Option<&TypeDecl> {
        self.file
            .translated
            .type_decls
            .get(def_id as usize)?
            .as_ref()
    }

    /// The source path a [`crate::ullbc::SpanData`]'s `file_id` names.
    ///
    /// Charon writes the table in id order, so the id is tried as an
    /// index first; the scan behind it is what keeps a table that ever
    /// stops being dense from silently returning a neighbouring file's
    /// path.
    pub fn file_path(&self, file_id: u64) -> Option<&str> {
        let files = &self.file.translated.files;
        let row = match files.get(file_id as usize) {
            Some(row) if row.id == file_id => row,
            _ => files.iter().find(|row| row.id == file_id)?,
        };
        // A row that spells its name as a bare string is answered before
        // the object form is tried: `as_object` on a string is `None`, so
        // asking for the object first ends the lookup and no fallback
        // behind that question can run.
        if let Some(path) = row.name.as_str() {
            return Some(path);
        }
        // `FileName` is otherwise a single-variant object; the variant names
        // the provenance and the payload is the path either way.
        row.name.as_object()?.values().next()?.as_str()
    }

    /// Look up a `TraitDecl` by its Charon `def_id`.
    pub fn trait_by_id(&self, def_id: u64) -> Option<&TraitDecl> {
        self.file
            .translated
            .trait_decls
            .get(def_id as usize)?
            .as_ref()
    }

    /// The name of the `method_id`-th method of trait `trait_id`
    /// (`TranslatedCrate::assoc_item_name`), falling back to the trait
    /// declaration's own `methods` row for an artefact without the
    /// `assoc_item_names` table.
    pub fn trait_method_name(&self, trait_id: u64, method_id: u64) -> Option<&str> {
        let table = &self.file.translated.assoc_item_names;
        if let Some(Some(names)) = table.get(trait_id as usize) {
            return names.methods.get(method_id as usize).map(String::as_str);
        }
        self.trait_by_id(trait_id)?
            .methods
            .get(method_id as usize)?
            .name
            .as_deref()
    }

    /// Iterate over every present `TypeDecl`.
    pub fn iter_type_decls(&self) -> impl Iterator<Item = &TypeDecl> {
        self.file
            .translated
            .type_decls
            .iter()
            .filter_map(Option::as_ref)
    }

    /// Iterate over every present `TraitDecl`.
    pub fn iter_trait_decls(&self) -> impl Iterator<Item = &TraitDecl> {
        self.file
            .translated
            .trait_decls
            .iter()
            .filter_map(Option::as_ref)
    }

    /// The raw `trait_impls` table (schema-opaque; entries may be
    /// `null`).  Consumed by the front-end's trait-associated-type
    /// resolution: an `impl Trait for T` entry binds each associated
    /// type (`kind: {"TraitType": [trait_id, idx]}`) to a concrete
    /// type in its `types[].skip_binder.value`.
    pub fn trait_impls_raw(&self) -> &[serde_json::Value] {
        &self.file.translated.trait_impls
    }

    /// Methods of the `trait_impls` row at `row_index`. Holes stay
    /// `None`. A missing `methods` key, a null row, or an out-of-range
    /// index is an empty slice.
    pub fn trait_impl_methods(&self, row_index: usize) -> &[Option<ImplMethod>] {
        self.file
            .translated
            .trait_impl_methods
            .get(row_index)
            .and_then(|row| row.as_deref())
            .unwrap_or(&[])
    }

    /// [`Self::trait_impl_methods`] for the row [`Self::trait_impl_by_id`]
    /// names. `None` when that impl is absent.
    pub fn trait_impl_methods_of_def(&self, def_id: u64) -> Option<&[Option<ImplMethod>]> {
        Some(self.trait_impl_methods(self.trait_impl_row_index(def_id)?))
    }

    /// `generics` lengths of the `trait_impls` row at `row_index`.
    pub fn trait_impl_generics(&self, row_index: usize) -> Option<&ImplGenericsLens> {
        self.file
            .translated
            .trait_impl_generics
            .get(row_index)?
            .as_ref()
    }

    /// [`Self::trait_impl_generics`] for the row [`Self::trait_impl_by_id`]
    /// names. `None` when that impl is absent or its row has no lens.
    pub fn trait_impl_generics_of_def(&self, def_id: u64) -> Option<&ImplGenericsLens> {
        self.trait_impl_generics(self.trait_impl_row_index(def_id)?)
    }

    /// Associated types of the `trait_impls` row at `row_index`. Holes
    /// stay `None`. A missing `types` key, a null row, or an out-of-range
    /// index is an empty slice.
    pub fn trait_impl_types(&self, row_index: usize) -> &[Option<AssocType>] {
        self.file
            .translated
            .trait_impl_types
            .get(row_index)
            .and_then(|row| row.as_deref())
            .unwrap_or(&[])
    }

    fn trait_impl_row_index(&self, def_id: u64) -> Option<usize> {
        let says_id = |row: &serde_json::Value| {
            row.get("def_id").and_then(serde_json::Value::as_u64) == Some(def_id)
        };
        let rows = &self.file.translated.trait_impls;
        match rows.get(def_id as usize) {
            Some(row) if says_id(row) => Some(def_id as usize),
            _ => rows.iter().position(says_id),
        }
    }

    /// [`Llbc::trait_impls_of`] with each row's index in [`Llbc::trait_impls_raw`], its impl id.
    pub fn trait_impl_rows_of(
        &self,
        trait_decl_id: u64,
    ) -> impl Iterator<Item = (usize, &serde_json::Value)> + '_ {
        let index = self.trait_impl_rows_by_trait.get_or_init(|| {
            let mut index: Vec<(u64, usize)> = self
                .file
                .translated
                .trait_impls
                .iter()
                .enumerate()
                .filter_map(|(row_index, row)| {
                    let trait_id = row.get("impl_trait")?.get("id")?.as_u64()?;
                    Some((trait_id, row_index))
                })
                .collect();
            index.sort_unstable();
            index
        });
        let start = index.partition_point(|&(id, _)| id < trait_decl_id);
        let end = index.partition_point(|&(id, _)| id <= trait_decl_id);
        index[start..end]
            .iter()
            .map(|&(_, row_index)| (row_index, &self.file.translated.trait_impls[row_index]))
    }

    /// The `trait_impls` rows whose `impl_trait.id` is `trait_decl_id`, in table order.
    /// Same rows, in the same order, as filtering [`Llbc::trait_impls_raw`] on that id.
    pub fn trait_impls_of(
        &self,
        trait_decl_id: u64,
    ) -> impl Iterator<Item = &serde_json::Value> + '_ {
        self.trait_impl_rows_of(trait_decl_id).map(|(_, row)| row)
    }

    /// FunDecls whose `name_path` is `path`, in table-index order.
    pub fn fun_decls_named<'a>(&'a self, path: &str) -> impl Iterator<Item = &'a FunDecl> + 'a {
        present_named(
            &self.file.translated.fun_decls,
            &self.fun_decl_ids_by_name,
            |d| d.item_meta.name_path_str(),
            path,
        )
    }

    fn call_target_trampolines(&self) -> &[(String, usize)] {
        const HELPER_CALL_TARGET_PREFIX: &str = "__majit_call_target_";
        self.call_target_trampolines_by_leaf
            .get_or_init(|| {
                let mut rows: Vec<(String, usize)> = self
                    .file
                    .translated
                    .fun_decls
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, slot)| {
                        let fd = slot.as_ref()?;
                        if !fd.item_meta.is_local {
                            return None;
                        }
                        let path = fd.item_meta.name_path_str();
                        let leaf = path.rsplit("::").next().unwrap_or(path);
                        let target_leaf = leaf.strip_prefix(HELPER_CALL_TARGET_PREFIX)?;
                        Some((target_leaf.to_string(), idx))
                    })
                    .collect();
                rows.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                rows
            })
            .as_slice()
    }

    /// First local `__majit_call_target_{leaf}` declaration in `iter_local_fns()` order.
    pub fn helper_call_target_trampoline_by_leaf(&self, leaf: &str) -> Option<&FunDecl> {
        let rows = self.call_target_trampolines();
        let start = rows.partition_point(|(k, _)| k.as_str() < leaf);
        let (key, idx) = rows.get(start)?;
        if key != leaf {
            return None;
        }
        self.file.translated.fun_decls[*idx].as_ref()
    }

    /// First local `{prefix}::__majit_call_target_{leaf}` declaration in `iter_local_fns()` order.
    pub fn helper_call_target_trampoline_for_path(
        &self,
        prefix: &str,
        leaf: &str,
    ) -> Option<&FunDecl> {
        let rows = self.call_target_trampolines();
        let start = rows.partition_point(|(k, _)| k.as_str() < leaf);
        for (key, idx) in &rows[start..] {
            if key != leaf {
                break;
            }
            let Some(fd) = self.file.translated.fun_decls[*idx].as_ref() else {
                continue;
            };
            if fd
                .item_meta
                .name_path_str()
                .strip_prefix(prefix)
                .and_then(|rest| rest.strip_prefix("::__majit_call_target_"))
                == Some(leaf)
            {
                return Some(fd);
            }
        }
        None
    }

    /// TypeDecls whose `name_path` is `path`, in table-index order.
    pub fn type_decls_named<'a>(&'a self, path: &str) -> impl Iterator<Item = &'a TypeDecl> + 'a {
        present_named(
            &self.file.translated.type_decls,
            &self.type_decl_ids_by_name,
            |d| d.item_meta.name_path_str(),
            path,
        )
    }

    /// TraitDecls whose `name_path` is `path`, in table-index order.
    pub fn trait_decls_named<'a>(&'a self, path: &str) -> impl Iterator<Item = &'a TraitDecl> + 'a {
        present_named(
            &self.file.translated.trait_decls,
            &self.trait_decl_ids_by_name,
            |d| d.item_meta.name_path_str(),
            path,
        )
    }

    /// The translator's derived value for this artefact, computed by `init` on first use.
    /// One artefact holds one derived type; asking for another type panics.
    pub fn derived<T: std::any::Any + Send + Sync>(&self, init: impl FnOnce() -> T) -> &T {
        self.derived
            .get_or_init(|| Box::new(init()))
            .downcast_ref::<T>()
            .expect("Llbc::derived holds one type")
    }

    /// Mutable access to the type declarations. Drops the [`Llbc::derived`] value,
    /// the per-type-id flag memo, and the name-sorted type-decl index.
    pub fn type_decls_mut(&mut self) -> impl Iterator<Item = &mut TypeDecl> + '_ {
        self.derived = std::sync::OnceLock::new();
        self.type_decl_ids_by_name = std::sync::OnceLock::new();
        self.type_flag_memo.get_mut().unwrap().clear();
        self.file.translated.type_decls.iter_mut().flatten()
    }

    /// Drop the translator's derived cache and per-type-id flag memo so a
    /// harvested `Llbc` can be reused cleanly for the lowering phase without
    /// reloading the `.ullbc` artefact from disk.
    pub fn reset_derived(&mut self) {
        self.derived = std::sync::OnceLock::new();
        self.type_flag_memo.get_mut().unwrap().clear();
    }

    /// Append the declarations and `trait_impls` rows of `extra`, one
    /// `translated` object, to this artefact's tables. The tables are indexed
    /// by `def_id`, so each entry carries the id of the slot it lands in, and
    /// ids inside the entries name this artefact's tables. The appended
    /// functions are marked [`FunDecl::published_impl_method`].
    ///
    /// Drops the [`Llbc::derived`] value and every index built from the
    /// extended tables.
    pub fn append_foreign_decls(&mut self, extra: &str) -> Result<(), SchemaError> {
        let extra: schema::Translated = serde_json::from_str(extra).map_err(SchemaError::Parse)?;
        let tables = &mut self.file.translated;
        tables.type_decls.extend(extra.type_decls);
        tables
            .fun_decls
            .extend(extra.fun_decls.into_iter().map(|fd| {
                fd.map(|mut fd| {
                    fd.published_impl_method = true;
                    fd
                })
            }));
        tables.trait_impls.extend(extra.trait_impls);
        tables.trait_impl_methods.extend(extra.trait_impl_methods);
        tables.trait_impl_generics.extend(extra.trait_impl_generics);
        tables.trait_impl_types.extend(extra.trait_impl_types);
        self.reset_derived();
        self.trait_assoc_index = std::sync::OnceLock::new();
        self.trait_impl_rows_by_trait = std::sync::OnceLock::new();
        self.drop_impl_owners = std::sync::OnceLock::new();
        self.fun_decl_ids_by_name = std::sync::OnceLock::new();
        self.type_decl_ids_by_name = std::sync::OnceLock::new();
        self.eval_fn_type_id = std::sync::OnceLock::new();
        self.body_crate_roots = std::sync::OnceLock::new();
        self.call_target_trampolines_by_leaf = std::sync::OnceLock::new();
        Ok(())
    }

    /// Caches one caller-defined boolean per hash-consed type id.
    /// The single user is the rbigint root-exposure test.
    pub fn type_flag_memo_get(&self, id: u64) -> Option<bool> {
        let memo = self.type_flag_memo.lock().unwrap();
        match memo.get(id as usize).copied().unwrap_or(0) {
            1 => Some(false),
            2 => Some(true),
            _ => None,
        }
    }

    /// Caches one caller-defined boolean per hash-consed type id.
    /// The single user is the rbigint root-exposure test.
    pub fn type_flag_memo_set(&self, id: u64, value: bool) {
        let mut memo = self.type_flag_memo.lock().unwrap();
        let id = id as usize;
        if id >= memo.len() {
            memo.resize(id + 1, 0);
        }
        memo[id] = if value { 2 } else { 1 };
    }

    /// The type value the unique impl of `trait_decl_id` binds `assoc` to.
    ///
    /// `None` when that trait has zero impls or more than one, when no
    /// `types[]` entry selects `assoc`, or when the first selecting entry
    /// has no `skip_binder.value`. A later duplicate does not override the
    /// first, matching one forward scan of [`Self::trait_impls_raw`].
    pub fn unique_trait_assoc_value(
        &self,
        trait_decl_id: u64,
        assoc: &serde_json::Value,
    ) -> Option<&serde_json::Value> {
        let (impl_index, entry_index) = {
            let index = self.trait_assoc_index.get_or_init(|| {
                build_trait_assoc_index(
                    &self.file.translated.trait_impls,
                    &self.file.translated.trait_impl_types,
                )
            });
            let bindings = index.get(&trait_decl_id)?.as_ref()?;
            match bindings.by_assoc.get(assoc)? {
                AssocBind::Absent => return None,
                AssocBind::Found(entry_index) => (bindings.impl_index, *entry_index),
            }
        };
        self.file
            .translated
            .trait_impl_types
            .get(impl_index)?
            .as_ref()?
            .get(entry_index)?
            .as_ref()?
            .value
            .as_ref()
    }

    /// Whether a `trait_impls` row implements `Drop` for the ADT
    /// `adt_def_id`: its first generic type names that ADT, and its trait
    /// is `core::ops::drop::Drop` or has no declaration here to prove it
    /// is not. `adt_of` reads the ADT a type expression names; the owner
    /// set is built with the first caller's `adt_of`.
    pub fn has_explicit_drop_impl(
        &self,
        adt_def_id: u64,
        adt_of: impl Fn(&serde_json::Value) -> Option<u64>,
    ) -> bool {
        self.drop_impl_owners
            .get_or_init(|| {
                let mut owners: Vec<u64> = self
                    .file
                    .translated
                    .trait_impls
                    .iter()
                    .filter_map(|row| {
                        let impl_trait = row.get("impl_trait")?;
                        let owner = impl_trait
                            .get("generics")
                            .and_then(|generics| generics.get("types"))
                            .and_then(serde_json::Value::as_array)
                            .and_then(|types| types.first())
                            .and_then(&adt_of)?;
                        impl_trait
                            .get("id")
                            .and_then(serde_json::Value::as_u64)
                            .and_then(|trait_id| self.trait_by_id(trait_id))
                            .is_none_or(|decl| {
                                decl.item_meta.name_path_str() == "core::ops::drop::Drop"
                            })
                            .then_some(owner)
                    })
                    .collect();
                owners.sort_unstable();
                owners.dedup();
                owners
            })
            .binary_search(&adt_def_id)
            .is_ok()
    }

    /// The `trait_impls` row whose `def_id` is `id` — the impl block
    /// [`crate::ullbc::ItemMeta::trait_impl_id`] names.
    ///
    /// The id is tried as an index first, as the sibling `*_by_id`
    /// accessors do, and the row is only accepted when it agrees about
    /// its own `def_id`; a table that ever stops being dense then falls
    /// to the scan instead of returning a neighbouring impl. Returning
    /// the wrong impl here would bind one type's prebuilt address to
    /// another's, so the disagreement is checked rather than assumed
    /// away.
    pub fn trait_impl_by_id(&self, def_id: u64) -> Option<&serde_json::Value> {
        self.file
            .translated
            .trait_impls
            .get(self.trait_impl_row_index(def_id)?)
    }

    /// Iterate over every present `FunDecl` (skipping opaque `null` entries).
    ///
    /// Includes external declarations (`is_local == false`, body `Opaque`).
    /// The name is historical; [`Self::iter_fun_decls`] is the same walk.
    pub fn iter_local_fns(&self) -> impl Iterator<Item = &FunDecl> {
        self.iter_fun_decls()
    }

    /// Every `FunDecl` this artefact carries, local or external.
    pub fn iter_fun_decls(&self) -> impl Iterator<Item = &FunDecl> {
        self.file
            .translated
            .fun_decls
            .iter()
            .filter_map(Option::as_ref)
    }

    /// Target declarations authorize getfunctionptr publication, not graph lowering.
    /// A present but unsupported manifest fails closed.
    pub fn target_fun_decls(&self) -> Option<&[Option<FunDecl>]> {
        match (
            self.file.translated.target_fun_decls_version,
            self.file.translated.target_fun_decls.as_deref(),
        ) {
            (None, None) => None,
            (Some(2), Some(rows)) => Some(rows),
            _ => panic!("invalid target function declaration manifest; re-extract LLBC"),
        }
    }

    /// Drop every body [`FunDecl::unstructured_shared`] parsed for this artefact.
    pub fn release_body_cache(&self) {
        for fd in self.iter_fun_decls() {
            fd.release_unstructured_shared();
        }
    }

    /// Drop each `FunDecl` body's live file mapping so the artefact mmap can
    /// munmap. Later [`FunDecl::unstructured`] re-reads that body's JSON range
    /// from the file handle opened at [`Llbc::load`]. `translator.py` keeps the
    /// function object, not a copy of its bytecode; the mapping is the extra
    /// retained cost here.
    pub fn release_mapped_backings(&self) {
        for fd in self.iter_fun_decls() {
            // Fill `has_unstructured_body`'s OnceLock from the live mapping
            // so later call-site queries do not reopen the file for the
            // variant key.
            let _ = fd.has_unstructured_body();
            if let Some(body) = &fd.body {
                body.release_mapping();
            }
        }
        if let Some(rows) = self.target_fun_decls() {
            for fd in rows.iter().flatten() {
                let _ = fd.has_unstructured_body();
                if let Some(body) = &fd.body {
                    body.release_mapping();
                }
            }
        }
    }

    /// Iterate over every present `GlobalDecl` (skipping opaque `null`
    /// entries).  Used by the hint harvester to read the macro-emitted
    /// `_elidable_function_<NAME>` / `_jit_*_<NAME>` marker consts.
    pub fn iter_global_decls(&self) -> impl Iterator<Item = &GlobalDecl> {
        self.file
            .translated
            .global_decls
            .iter()
            .filter_map(Option::as_ref)
    }

    /// Crate name (the `crate_name` field from `.llbc.translated`).
    pub fn crate_name(&self) -> &str {
        &self.file.translated.crate_name
    }

    /// Pair this host artefact with its own layout sidecar. Sidecar
    /// `Deduplicated` layout ids resolve against the sidecar's tables.
    /// The integer literals the sidecar lists take their target value.
    pub fn attach_layout_sidecar(&mut self, sidecar: Llbc) {
        debug_assert!(
            sidecar.layout_sidecar.is_none(),
            "layout sidecar must not itself carry a sidecar"
        );
        if let Some(rows) = &sidecar.file.translated.target_integer_literals {
            self.retarget_integer_literals(rows);
        }
        self.layout_sidecar = Some(Box::new(sidecar));
    }

    /// `llmemory.py` keeps `offsetof` and `sizeof` symbolic until the target's
    /// layout is known. rustc evaluates `offset_of!` of a concrete type, and a
    /// constant used as a match pattern, before MIR is built, so a host body
    /// holds the host's number. Give each such literal the value the target's
    /// own extraction recorded for it.
    fn retarget_integer_literals(&mut self, rows: &[schema::TargetBodyLiterals]) {
        let mut next_id = self.dedup_const.table_len() as u64;
        for schema::TargetBodyLiterals(def_id, literals) in rows {
            let stale = |what: &str| -> ! {
                panic!(
                    "{}: fun_decls[{def_id}] {what}; the layout sidecar belongs to \
                     another host artefact, re-extract LLBC",
                    self.file.translated.crate_name
                )
            };
            let Some(mut body) = self.fn_by_id(*def_id).and_then(|fd| {
                let raw = fd.body.as_ref()?;
                raw.with_json(|text| serde_json::from_str::<serde_json::Value>(text).ok())
            }) else {
                stale("has no body")
            };
            let mut added = Vec::with_capacity(literals.len());
            for schema::TargetLiteral(path, host, target) in literals {
                let Some(expr) = body.pointer_mut(path) else {
                    stale("has no such operand")
                };
                let Some([kind, ty]) = self.const_expr_body(expr).map(Vec::as_slice) else {
                    stale("has no constant at an operand")
                };
                if kind != host {
                    stale("holds another literal")
                }
                added.push((
                    next_id,
                    DedupBody::from_value(serde_json::json!([target, ty])),
                ));
                *expr = serde_json::json!({ "Deduplicated": next_id });
                next_id += 1;
            }
            self.dedup_const.extend_sorted(added);
            if let Some(fd) = self.file.translated.fun_decls[*def_id as usize].as_mut() {
                fd.replace_body(RawBody::from_value(&body));
            }
        }
        let rewritten: Vec<u64> = rows.iter().map(|row| row.0).collect();
        ullbc::refresh_promoted_inits(&mut self.file, self.dedup_const.as_slice(), &rewritten);
    }

    /// The attached layout sidecar, if any.
    pub fn layout_sidecar(&self) -> Option<&Llbc> {
        self.layout_sidecar.as_deref()
    }

    /// Sidecar TypeDecl for `td`. Pairing stays inside this artefact's
    /// sidecar: a unique `name_path` matches; an ambiguous template path
    /// matches only the candidate whose instantiation identity agrees.
    /// Instantiation Adt ids are rewritten to each artefact's own
    /// `name_path`, so host and sidecar `def_id` spaces stay separate.
    pub fn sidecar_type_decl(&self, td: &ullbc::TypeDecl) -> Option<&ullbc::TypeDecl> {
        let side = self.layout_sidecar.as_deref()?;
        let path = td.item_meta.name_path_str();
        let want = sidecar_pair_key(self, td);
        side.type_decls_named(path)
            .find(|cand| sidecar_pair_key(side, cand) == want)
    }

    /// The one pointer width, in bytes, shared by every extraction target in
    /// this artefact.  RPython's translator carries this on its target system
    /// configuration; Charon's ordered `target_information` rows are the
    /// corresponding source of truth here.  Missing or conflicting rows stay
    /// unresolved so width-sensitive lowerings fail closed.
    pub fn target_pointer_size(&self) -> Option<u8> {
        let mut rows = self.file.translated.target_information.iter();
        let width = rows.next()?.value.target_pointer_size;
        rows.all(|row| row.value.target_pointer_size == width)
            .then_some(width)
    }
}

/// Pairing key for a TypeDecl against a layout sidecar. `name_path` is
/// the template; instantiation Adt ids become that artefact's
/// `name_path` so host and sidecar `def_id` spaces do not have to agree.
fn sidecar_pair_key(llbc: &Llbc, td: &ullbc::TypeDecl) -> String {
    let path = td.item_meta.name_path_str();
    match td.item_meta.instantiation() {
        None => path.to_string(),
        Some(inst) => format!(
            "{path}#{}",
            rewrite_sidecar_ty(llbc, inst, 0, TyRewriteCtx::Any)
        ),
    }
}

#[derive(Clone, Copy)]
enum TyRewriteCtx {
    Any,
    TypesArray,
}

fn rewrite_sidecar_ty(llbc: &Llbc, v: &serde_json::Value, depth: u8, ctx: TyRewriteCtx) -> String {
    if depth > 24 {
        return "?".into();
    }
    if let Some(id) = v.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return match llbc.dedup_body(id) {
            Some(body) => rewrite_sidecar_ty(llbc, body, depth + 1, TyRewriteCtx::Any),
            None => format!("#{id}"),
        };
    }
    if let Some(pair) = v.get("Value").and_then(serde_json::Value::as_array)
        && pair.len() == 2
    {
        return rewrite_sidecar_ty(llbc, &pair[1], depth + 1, TyRewriteCtx::Any);
    }
    if let Some(adt) = v.get("Adt") {
        let name = if let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64) {
            llbc.type_by_id(id)
                .map(|td| td.item_meta.name_path_str().to_string())
                .unwrap_or_else(|| format!("id:{id}"))
        } else if let Some(builtin) = adt.get("builtin").and_then(serde_json::Value::as_str) {
            builtin.to_string()
        } else {
            "?".into()
        };
        let gens = adt
            .get("generics")
            .map(|g| rewrite_sidecar_ty(llbc, g, depth + 1, TyRewriteCtx::Any))
            .unwrap_or_default();
        return format!("{name}<{gens}>");
    }
    match v {
        serde_json::Value::Array(items) => {
            let inner: Vec<String> = items
                .iter()
                .map(|item| {
                    if matches!(ctx, TyRewriteCtx::TypesArray) {
                        if let Some(id) = item.as_u64() {
                            if let Some(td) = llbc.type_by_id(id) {
                                return td.item_meta.name_path_str().to_string();
                            }
                        }
                    }
                    rewrite_sidecar_ty(llbc, item, depth + 1, TyRewriteCtx::Any)
                })
                .collect();
            format!("[{}]", inner.join(","))
        }
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let inner: Vec<String> = keys
                .into_iter()
                .map(|k| {
                    let child_ctx = if k == "types" {
                        TyRewriteCtx::TypesArray
                    } else {
                        TyRewriteCtx::Any
                    };
                    format!(
                        "{k}:{}",
                        rewrite_sidecar_ty(llbc, &map[k], depth + 1, child_ctx)
                    )
                })
                .collect();
            format!("{{{}}}", inner.join(","))
        }
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::Bool(b) => b.to_string(),
        serde_json::Value::Null => "null".into(),
    }
}

/// Scan the raw LLBC bytes for every inline
/// `"Value":[id, body]` occurrence, recording the first
/// `body` seen per `id` into `bodies` (the generic dedup-id → body
/// index) and, when the body decodes as a nominal `{"Adt": {"id":
/// <def_id>, "builtin": null}}`, also into `adt` (the dedup-id → ADT def_id
/// index for fast Adt resolution).  Used during [`Llbc::from_slice`].
///
/// Operating on the raw bytes — rather than a fully materialised
/// `serde_json::Value` of the whole document — keeps peak memory at the
/// few thousand small type bodies actually deduplicated, instead of the
/// ~26× blow-up of an exploded Value tree. The byte scan finds nested
/// occurrences automatically (each is its own literal in the text).
///
/// Charon numbers types, trait refs, constants, layouts and spans from
/// zero independently, and serializes every interned value as
/// `"Value":[id, body]`. The same numeric `id` therefore appears with
/// a type body (`Ref` / `Adt` / …) and with a layout (`Plus` / `Max`),
/// a span (`data`), a const array, or a trait `kind`. Each kind has
/// its own `seen` set so a layout `Plus` that is written first does
/// not steal the later type body (`clause_spec::Space`). Within one
/// space the bodies are identical, so the first one is kept.
fn sort_unique_by_key<T, K: Ord>(items: &mut Vec<T>, key: impl Fn(&T) -> K) {
    let already_sorted_unique = items.windows(2).all(|w| key(&w[0]) < key(&w[1]));
    if !already_sorted_unique {
        items.sort_by_key(|item| key(item));
        items.dedup_by_key(|item| key(item));
    }
}

/// Dense bitset for Charon's zero-based hash-cons ids with a sparse `HashSet`
/// fallback for ids at or above `DENSE_LIMIT`. Avoids SipHash overhead on the
/// hot `collect_dedup_bodies` loop.
struct SeenIds {
    bits: Vec<u64>,
    overflow: std::collections::HashSet<u64>,
}

impl SeenIds {
    const DENSE_LIMIT: u64 = 4_194_304;

    fn new() -> Self {
        Self {
            bits: Vec::new(),
            overflow: std::collections::HashSet::new(),
        }
    }

    #[inline]
    fn contains(&self, id: u64) -> bool {
        if id < Self::DENSE_LIMIT {
            let idx = (id / 64) as usize;
            self.bits
                .get(idx)
                .is_some_and(|w| (w & (1u64 << (id % 64))) != 0)
        } else {
            self.overflow.contains(&id)
        }
    }

    #[inline]
    fn insert(&mut self, id: u64) -> bool {
        if id < Self::DENSE_LIMIT {
            let idx = (id / 64) as usize;
            if idx >= self.bits.len() {
                self.bits.resize(idx + 1, 0);
            }
            let mask = 1u64 << (id % 64);
            let was_set = (self.bits[idx] & mask) != 0;
            self.bits[idx] |= mask;
            !was_set
        } else {
            self.overflow.insert(id)
        }
    }
}

#[inline]
fn skip_json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() {
        match bytes[*pos] {
            b' ' | b'\t' | b'\r' | b'\n' => *pos += 1,
            _ => break,
        }
    }
}

#[inline]
fn parse_json_u64(bytes: &[u8], pos: &mut usize) -> Option<u64> {
    let first = *bytes.get(*pos)?;
    if !first.is_ascii_digit() {
        return None;
    }
    let mut val = (first - b'0') as u64;
    *pos += 1;
    if first == b'0' {
        if bytes.get(*pos).is_some_and(u8::is_ascii_digit) {
            return None;
        }
        return Some(0);
    }
    while let Some(&b) = bytes.get(*pos) {
        if !b.is_ascii_digit() {
            break;
        }
        val = val.checked_mul(10)?.checked_add((b - b'0') as u64)?;
        *pos += 1;
    }
    Some(val)
}

/// Parse `[<ws><id><ws>,<ws>` right after `"Value":`, returning `(id, body_start)`.
#[inline]
fn parse_value_pair_prefix(bytes: &[u8]) -> Option<(u64, usize)> {
    let mut pos = 0usize;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos).copied() != Some(b'[') {
        return None;
    }
    pos += 1;
    skip_json_ws(bytes, &mut pos);
    let id = parse_json_u64(bytes, &mut pos)?;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos).copied() != Some(b',') {
        return None;
    }
    pos += 1;
    skip_json_ws(bytes, &mut pos);
    Some((id, pos))
}

fn collect_dedup_bodies(
    bytes: &[u8],
    adt: &mut Vec<(u64, u64)>,
    bodies: &mut Vec<(u64, DedupBody)>,
    traits: &mut Vec<(u64, DedupBody)>,
    consts: &mut Vec<(u64, DedupBody)>,
    layouts: &mut Vec<(u64, DedupBody)>,
    spans: &mut Vec<(u32, ullbc::SpanData)>,
) {
    // `SerDedup::Value` is the wrapper for every hash-consed value, so the
    // key is shared by types, trait refs, constants, and spans. Each kind
    // numbers its ids from zero, so the tables stay separate.
    // The key bytes are all ASCII (< 0x80), so scanning raw bytes matches
    // UTF-8 boundaries without a separate whole-file UTF-8 validation pass;
    // `serde_json::from_slice::<LlbcFile>` validates the full document.
    const KEY: &[u8] = b"\"Value\":";
    let finder = memchr::memmem::Finder::new(KEY);
    let mut seen = SeenIds::new();
    let mut seen_trait = SeenIds::new();
    let mut seen_const = SeenIds::new();
    let mut seen_layout = SeenIds::new();
    let mut seen_span = SeenIds::new();
    for off in finder.find_iter(bytes) {
        let val_start = off + KEY.len();
        let val_bytes = &bytes[val_start..];
        let Some((id, body_off)) = parse_value_pair_prefix(val_bytes) else {
            continue;
        };
        let body_bytes = &val_bytes[body_off..];
        let kind = classify_value_body_bytes(body_bytes);
        match kind {
            ValueBody::Other => continue,
            ValueBody::Span => {
                if seen_span.contains(id) {
                    continue;
                }
                if let Some(data) = ullbc::parse_span_data_fast(body_bytes) {
                    if seen_span.insert(id) {
                        let id = u32::try_from(id).expect("span id exceeds u32");
                        spans.push((id, data));
                    }
                    continue;
                }
                let mut de = serde_json::Deserializer::from_slice(val_bytes);
                let Ok((id, raw)) = <(u64, &serde_json::value::RawValue)>::deserialize(&mut de)
                else {
                    continue;
                };
                if seen_span.contains(id) {
                    continue;
                }
                if let Some(data) = ullbc::span_data_from_body(raw)
                    && seen_span.insert(id)
                {
                    let id = u32::try_from(id).expect("span id exceeds u32");
                    spans.push((id, data));
                }
            }
            ValueBody::Ty { is_adt } => {
                if seen.contains(id) {
                    continue;
                }
                let mut de = serde_json::Deserializer::from_slice(val_bytes);
                let Ok((id, raw)) = <(u64, &serde_json::value::RawValue)>::deserialize(&mut de)
                else {
                    continue;
                };
                if seen.insert(id) {
                    if is_adt && let Some(def_id) = adt_def_id_from_ty_body(raw) {
                        adt.push((id, def_id));
                    }
                    bodies.push((
                        id,
                        DedupBody {
                            raw: raw.to_owned(),
                            parsed: std::sync::OnceLock::new(),
                        },
                    ));
                }
            }
            ValueBody::Trait => {
                if seen_trait.contains(id) {
                    continue;
                }
                let mut de = serde_json::Deserializer::from_slice(val_bytes);
                let Ok((id, raw)) = <(u64, &serde_json::value::RawValue)>::deserialize(&mut de)
                else {
                    continue;
                };
                if seen_trait.insert(id) {
                    traits.push((
                        id,
                        DedupBody {
                            raw: raw.to_owned(),
                            parsed: std::sync::OnceLock::new(),
                        },
                    ));
                }
            }
            ValueBody::Const => {
                if seen_const.contains(id) {
                    continue;
                }
                let mut de = serde_json::Deserializer::from_slice(val_bytes);
                let Ok((id, raw)) = <(u64, &serde_json::value::RawValue)>::deserialize(&mut de)
                else {
                    continue;
                };
                if seen_const.insert(id) {
                    consts.push((
                        id,
                        DedupBody {
                            raw: raw.to_owned(),
                            parsed: std::sync::OnceLock::new(),
                        },
                    ));
                }
            }
            ValueBody::Layout => {
                if seen_layout.contains(id) {
                    continue;
                }
                let mut de = serde_json::Deserializer::from_slice(val_bytes);
                let Ok((id, raw)) = <(u64, &serde_json::value::RawValue)>::deserialize(&mut de)
                else {
                    continue;
                };
                if seen_layout.insert(id) {
                    layouts.push((
                        id,
                        DedupBody {
                            raw: raw.to_owned(),
                            parsed: std::sync::OnceLock::new(),
                        },
                    ));
                }
            }
            ValueBody::EscapedString => {
                if seen.contains(id) {
                    continue;
                }
                let mut de = serde_json::Deserializer::from_slice(val_bytes);
                let Ok((id, raw)) = <(u64, &serde_json::value::RawValue)>::deserialize(&mut de)
                else {
                    continue;
                };
                if let Ok(kind) = serde_json::from_str::<&str>(raw.get())
                    && TY_KINDS.contains(&kind)
                    && seen.insert(id)
                {
                    bodies.push((
                        id,
                        DedupBody {
                            raw: raw.to_owned(),
                            parsed: std::sync::OnceLock::new(),
                        },
                    ));
                }
            }
        }
    }
}

const TY_KINDS: &[&str] = &[
    "Scalar",
    "Array",
    "Slice",
    "Adt",
    "Ref",
    "RawPtr",
    "FnDef",
    "FnPtr",
    "DynTrait",
    "Pattern",
    "Never",
    "Bool",
    "TypeVar",
    "TraitType",
    "PtrMetadata",
];

enum ValueBody {
    Ty {
        is_adt: bool,
    },
    Trait,
    Const,
    /// `{"Constant": ...}` layout scalar. Ids restart apart from const exprs.
    Layout,
    Span,
    /// Quoted string body containing a backslash escape; verify after serde decode.
    EscapedString,
    Other,
}

/// One probe of the body's first key directly on raw bytes (already trimmed of
/// leading JSON whitespace by `parse_value_pair_prefix`). An array body is a
/// constant expression (`[literal, ty]`, including `Str` / `ByteStr` / `FnDef`
/// / `Global` and the other const kinds). A layout scalar is the object
/// `{"Constant": {"Value": [id, [literal, ty]]}}` and uses its own id space.
/// An object body is otherwise a type, a trait ref (`"kind"`), or a span
/// (`"data"`). A string body is a payload-free type kind (`"Never"`, `"Bool"`).
#[inline]
fn classify_value_body_bytes(bytes: &[u8]) -> ValueBody {
    let Some(&first) = bytes.first() else {
        return ValueBody::Other;
    };
    if first == b'[' {
        return ValueBody::Const;
    }
    if first == b'"' {
        let rest = &bytes[1..];
        let mut i = 0usize;
        while i < rest.len() {
            match rest[i] {
                b'\\' => return ValueBody::EscapedString,
                b'"' => {
                    let s = &rest[..i];
                    return if TY_KINDS.iter().any(|k| k.as_bytes() == s) {
                        ValueBody::Ty { is_adt: false }
                    } else {
                        ValueBody::Other
                    };
                }
                _ => i += 1,
            }
        }
        return ValueBody::Other;
    }
    if first != b'{' {
        return ValueBody::Other;
    }
    let Some(key) = first_json_key_bytes(bytes) else {
        return ValueBody::Other;
    };
    match key {
        b"data" => ValueBody::Span,
        b"kind" => ValueBody::Trait,
        b"Constant" => ValueBody::Layout,
        b"Adt" => ValueBody::Ty { is_adt: true },
        _ if TY_KINDS.iter().any(|k| k.as_bytes() == key) => ValueBody::Ty { is_adt: false },
        _ => ValueBody::Other,
    }
}

#[inline]
fn first_json_key_bytes(bytes: &[u8]) -> Option<&[u8]> {
    let mut pos = 1usize;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos).copied() != Some(b'"') {
        return None;
    }
    pos += 1;
    let start = pos;
    let rel_end = memchr::memchr(b'"', &bytes[start..])?;
    Some(&bytes[start..start + rel_end])
}

/// Skip one JSON value starting at `*pos` (non-whitespace), advancing `*pos`
/// past the end of that value. Returns `None` on malformed or truncated input.
fn skip_json_value(bytes: &[u8], pos: &mut usize) -> Option<()> {
    skip_json_ws(bytes, pos);
    match *bytes.get(*pos)? {
        b'"' => {
            *pos += 1;
            while let Some(&b) = bytes.get(*pos) {
                *pos += 1;
                match b {
                    b'\\' => {
                        bytes.get(*pos)?;
                        *pos += 1;
                    }
                    b'"' => return Some(()),
                    _ => {}
                }
            }
            None
        }
        b'{' | b'[' => {
            let mut depth = 1usize;
            *pos += 1;
            while let Some(&b) = bytes.get(*pos) {
                *pos += 1;
                match b {
                    b'"' => {
                        while let Some(&sb) = bytes.get(*pos) {
                            *pos += 1;
                            match sb {
                                b'\\' => {
                                    bytes.get(*pos)?;
                                    *pos += 1;
                                }
                                b'"' => break,
                                _ => {}
                            }
                        }
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some(());
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        _ => {
            while let Some(&b) = bytes.get(*pos) {
                if matches!(b, b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                    break;
                }
                *pos += 1;
            }
            Some(())
        }
    }
}

/// Fast byte-level parser for `{"Adt":{"id":<u64>,...,"builtin":null|"Box"|"Str"|"Tuple"}}`.
/// Returns `Some(result)` on recognized shape, or `None` to fall back to `serde_json`.
fn parse_adt_def_id_fast(bytes: &[u8]) -> Option<Option<u64>> {
    let mut pos = 0usize;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos).copied() != Some(b'{') {
        return None;
    }
    pos += 1;
    skip_json_ws(bytes, &mut pos);
    if !bytes[pos..].starts_with(b"\"Adt\"") {
        return None;
    }
    pos += 5;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos).copied() != Some(b':') {
        return None;
    }
    pos += 1;
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos).copied() != Some(b'{') {
        return None;
    }
    pos += 1;
    let mut id: Option<u64> = None;
    let mut is_nominal = true;
    let mut first_field = true;
    loop {
        skip_json_ws(bytes, &mut pos);
        match *bytes.get(pos)? {
            b'}' => {
                pos += 1;
                break;
            }
            b',' if !first_field => {
                pos += 1;
                skip_json_ws(bytes, &mut pos);
            }
            _ if first_field => {}
            _ => return None,
        }
        first_field = false;
        if bytes.get(pos).copied() != Some(b'"') {
            return None;
        }
        pos += 1;
        let key_start = pos;
        let key_len = memchr::memchr(b'"', &bytes[key_start..])?;
        let key = &bytes[key_start..key_start + key_len];
        pos += key_len + 1;
        if key.contains(&b'\\') {
            return None;
        }
        skip_json_ws(bytes, &mut pos);
        if bytes.get(pos).copied() != Some(b':') {
            return None;
        }
        pos += 1;
        skip_json_ws(bytes, &mut pos);
        match key {
            b"id" => {
                id = Some(parse_json_u64(bytes, &mut pos)?);
            }
            b"builtin" => {
                if bytes[pos..].starts_with(b"null") {
                    pos += 4;
                    is_nominal = true;
                } else if bytes.get(pos).copied() == Some(b'"') {
                    pos += 1;
                    let v_start = pos;
                    let v_len = memchr::memchr(b'"', &bytes[v_start..])?;
                    let val = &bytes[v_start..v_start + v_len];
                    if val.contains(&b'\\') {
                        return None;
                    }
                    pos += v_len + 1;
                    is_nominal = val == b"Box";
                } else {
                    return None;
                }
            }
            _ => {
                skip_json_value(bytes, &mut pos)?;
            }
        }
    }
    skip_json_ws(bytes, &mut pos);
    if bytes.get(pos).copied() != Some(b'}') {
        return None;
    }
    let id = id?;
    Some(is_nominal.then_some(id))
}

/// Project a type-expression body to its underlying ADT `def_id`,
/// when the body has shape `{"Adt": {"id": <def_id>, "builtin": …}}`.
/// Returns `None` for non-ADT bodies (`Scalar`, `Ref`, …).
///
/// Reads the raw text through a narrow typed projection rather than a
/// `Value` tree: this runs once per hash-consed id at load time, and
/// materialising all of them is what the [`DedupBody`] laziness avoids.
fn adt_def_id_from_ty_body(raw: &serde_json::value::RawValue) -> Option<u64> {
    if let Some(res) = parse_adt_def_id_fast(raw.get().as_bytes()) {
        return res;
    }
    #[derive(Deserialize)]
    struct Body {
        #[serde(rename = "Adt")]
        adt: Adt,
    }
    /// `builtin` is non-null for the tuple / `str` / `Box` decls. Tuple
    /// and `str` have no nominal owner; `Box` is the nominal
    /// `alloc::boxed::Box`.
    #[derive(Deserialize)]
    struct Adt {
        id: u64,
        #[serde(default)]
        builtin: Option<String>,
    }
    serde_json::from_str::<Body>(raw.get())
        .ok()
        .filter(|b| matches!(b.adt.builtin.as_deref(), None | Some("Box")))
        .map(|b| b.adt.id)
}

/// Errors produced when loading / parsing a `.llbc` artefact.
#[derive(Debug)]
pub enum SchemaError {
    Io(std::io::Error),
    Parse(serde_json::Error),
    Decode(String),
}

impl std::fmt::Display for SchemaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SchemaError::Io(e) => write!(f, "io: {e}"),
            SchemaError::Parse(e) => write!(f, "parse: {e}"),
            SchemaError::Decode(s) => write!(f, "decode: {s}"),
        }
    }
}

impl std::error::Error for SchemaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SchemaError::Io(e) => Some(e),
            SchemaError::Parse(e) => Some(e),
            SchemaError::Decode(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn llbc(files: &str) -> Llbc {
        let doc = format!(
            r#"{{"charon_version":"t","has_errors":false,
                "translated":{{"crate_name":"c","fun_decls":[],"files":{files}}}}}"#
        );
        Llbc::from_slice(doc.as_bytes()).expect("fixture parses")
    }

    #[test]
    fn a_file_id_names_the_source_path_its_span_was_written_against() {
        let l = llbc(
            r#"[{"id":0,"name":{"Local":"a/lib.rs"},"contents":"fn a() {}"},
                         {"id":1,"name":{"Local":"a/mod.rs"},"contents":"fn b() {}"}]"#,
        );
        assert_eq!(l.file_path(0), Some("a/lib.rs"));
        assert_eq!(l.file_path(1), Some("a/mod.rs"));
        assert_eq!(l.file_path(2), None);
    }

    #[test]
    fn a_table_that_is_not_dense_is_searched_rather_than_indexed() {
        // Position 0 holds id 7, so indexing by id would answer with a
        // neighbour's path -- the one wrong answer worth a scan.
        let l = llbc(
            r#"[{"id":7,"name":{"Local":"seven.rs"}},
                         {"id":3,"name":{"Local":"three.rs"}}]"#,
        );
        assert_eq!(l.file_path(7), Some("seven.rs"));
        assert_eq!(l.file_path(3), Some("three.rs"));
        assert_eq!(l.file_path(0), None);
    }

    #[test]
    fn an_unknown_filename_variant_still_yields_its_path() {
        // Charon may rename the provenance variant; the payload is the
        // path whatever the variant is called.
        let l = llbc(r#"[{"id":0,"name":{"Virtual":"v.rs"}}]"#);
        assert_eq!(l.file_path(0), Some("v.rs"));
    }

    #[test]
    fn a_name_written_as_a_bare_string_is_read_as_the_path() {
        // Not the object form, so the object lookup answers `None`; the
        // string has to be tried first or this row reads as unnamed.
        let l = llbc(r#"[{"id":0,"name":"bare.rs"}]"#);
        assert_eq!(l.file_path(0), Some("bare.rs"));
    }

    #[test]
    fn a_layout_constant_reads_its_id_in_the_const_table() {
        // Layout expressions and constant expressions number their ids
        // apart. Layout expression 0 is `Constant(const 1)` = 0, const 0 is
        // 3; a size of `Constant(const 0)` is 3, not layout 0's value.
        let usize_ty = r#"{"Scalar":{"Integer":{"Unsigned":"Usize"}}}"#;
        let lit = |n: u32| format!(r#"[{{"Integer":{{"Unsigned":["Usize","{n}"]}}}},{usize_ty}]"#);
        let doc = format!(
            r#"{{"charon_version":"t","has_errors":false,
            "translated":{{"crate_name":"c","fun_decls":[],"type_decls":[{{
                "def_id":0,
                "item_meta":{{"name":[{{"Ident":["S",0]}}],
                    "span":{{"data":{{"file_id":0,"beg":{{"line":1,"col":0}},"end":{{"line":1,"col":1}}}}}},
                    "source_text":null,
                    "attr_info":{{"attributes":[],"inline":null,"rename":null,"public":true}},
                    "is_local":true}},
                "kind":{{"Struct":[]}},
                "layout":[{{"key":"t","value":{{
                    "size":{{"chosen":{{"Value":[7,{{"Constant":{{"Deduplicated":0}}}}]}}}},
                    "align":{{"chosen":{{"Deduplicated":0}}}},
                    "variant_layouts":[]}}}}]
            }}]}},
            "pad":[{{"Value":[0,{{"Constant":{{"Value":[1,{one}]}}}}]}},
                   {{"Value":[0,{three}]}}]}}"#,
            one = lit(0),
            three = lit(3),
        );
        let l = Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let layout = l
            .type_by_id(0)
            .expect("S")
            .layout_for_target(&l, "t")
            .unwrap()
            .expect("layout");
        assert_eq!(layout.size, Some(3));
        assert_eq!(layout.align, Some(0));
    }

    #[test]
    fn a_deduplicated_field_offset_resolves_like_size() {
        let usize_ty = r#"{"Scalar":{"Integer":{"Unsigned":"Usize"}}}"#;
        let lit = |n: u32| format!(r#"[{{"Integer":{{"Unsigned":["Usize","{n}"]}}}},{usize_ty}]"#);
        let doc = format!(
            r#"{{"charon_version":"t","has_errors":false,
            "translated":{{"crate_name":"c","fun_decls":[],"type_decls":[{{
                "def_id":0,
                "item_meta":{{"name":[{{"Ident":["S",0]}}],
                    "span":{{"data":{{"file_id":0,"beg":{{"line":1,"col":0}},"end":{{"line":1,"col":1}}}}}},
                    "source_text":null,
                    "attr_info":{{"attributes":[],"inline":null,"rename":null,"public":true}},
                    "is_local":true}},
                "kind":{{"Struct":[]}},
                "layout":[{{"key":"t","value":{{
                    "size":8,
                    "variant_layouts":[{{"field_offsets":[
                        {{"chosen":{{"Deduplicated":4}}}},
                        8
                    ]}}]}}}}]
            }}]}},
            "pad":[{{"Value":[4,{{"Constant":{{"Value":[1,{sixteen}]}}}}]}}]}}"#,
            sixteen = lit(16),
        );
        let l = Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let layout = l
            .type_by_id(0)
            .expect("S")
            .layout_for_target(&l, "t")
            .unwrap()
            .expect("layout");
        assert_eq!(layout.struct_field_offset(0), Some(16));
        assert_eq!(layout.struct_field_offset(1), Some(8));
    }

    #[test]
    fn a_null_chosen_field_offset_has_no_layout() {
        // A generic enum whose payload seat is `chosen: null` and whose
        // discriminator was not recorded. The whole layout stays absent.
        let doc = r#"{"charon_version":"t","has_errors":false,
            "translated":{"crate_name":"c","fun_decls":[],"type_decls":[{
                "def_id":0,
                "item_meta":{"name":[{"Ident":["Option",0]}],
                    "span":{"data":{"file_id":0,"beg":{"line":1,"col":0},"end":{"line":1,"col":1}}},
                    "source_text":null,
                    "attr_info":{"attributes":[],"inline":null,"rename":null,"public":true},
                    "is_local":false},
                "kind":{"Enum":[]},
                "layout":[{"key":"t","value":{
                    "size":{"chosen":null},
                    "discriminator":null,
                    "variant_layouts":[
                        {"field_offsets":[]},
                        {"field_offsets":[{"guarantee":{"GuaranteedAlignment":{"Deduplicated":720}},"chosen":null}]}
                    ]
                }}]
            }]}}"#;
        let l = Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        assert!(
            l.type_by_id(0)
                .expect("decl")
                .layout_for_target(&l, "t")
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn size_align_survives_unresolved_field_offsets() {
        // `layout_for_target` drops the whole layout when a field offset
        // is still `chosen: null`. `size_of` / `align_of` only need the
        // two words (`llmemory.sizeof`).
        let doc = r#"{"charon_version":"t","has_errors":false,
            "translated":{"crate_name":"c","fun_decls":[],"type_decls":[{
                "def_id":0,
                "item_meta":{"name":[{"Ident":["S",0]}],
                    "span":{"data":{"file_id":0,"beg":{"line":1,"col":0},"end":{"line":1,"col":1}}},
                    "source_text":null,
                    "attr_info":{"attributes":[],"inline":null,"rename":null,"public":true},
                    "is_local":true},
                "kind":{"Struct":[]},
                "layout":[{"key":"t","value":{
                    "size":16,
                    "align":8,
                    "variant_layouts":[{"field_offsets":[{"chosen":null}]}]
                }}]
            }]}}"#;
        let l = Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        let decl = l.type_by_id(0).expect("decl");
        assert!(matches!(decl.layout_for_target(&l, "t"), Ok(None)));
        assert_eq!(
            decl.size_align_for_target(&l, "t"),
            Ok(Some((Some(16), Some(8))))
        );
    }

    #[test]
    fn a_payload_free_type_kind_is_a_string_body() {
        // `!` hash-conses as `{"Value": [id, "Never"]}`; a monomorphized
        // `ControlFlow<Result<!, E>, T>` names it among its instance
        // arguments, and an unresolved id renders that owner wrong.
        let doc = r#"{"charon_version":"t","has_errors":false,
            "translated":{"crate_name":"c","fun_decls":[]},
            "pad":[{"Value":[3,"Never"]},{"Value":[4,"NotATypeKind"]}]}"#;
        let l = Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        assert_eq!(l.dedup_body(3), Some(&serde_json::json!("Never")));
        assert_eq!(l.dedup_body(4), None);
    }

    #[test]
    fn a_later_ty_body_is_kept_when_the_same_id_first_appeared_as_other() {
        // Linux Charon writes layout `Plus` / `Max` under the same
        // numeric id as a later type `Ref` / `Adt` (`Space` tables
        // restart at 0). The type body must still land in `dedup_body`.
        let doc = r#"{"charon_version":"t","has_errors":false,
            "translated":{"crate_name":"c","fun_decls":[]},
            "pad":[
                {"Value":[536,{"Plus":[{"Deduplicated":0},{"Deduplicated":0}]}]},
                {"Value":[33,{"Adt":{"id":354,"generics":{"regions":[],"types":[],"const_generics":[],"trait_refs":[]},"builtin":null}}]},
                {"Value":[536,{"Ref":[{"Var":{"Bound":[0,0]}},{"Deduplicated":33},"Shared"]}]}
            ]}"#;
        let l = Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        assert_eq!(
            l.dedup_body(33),
            Some(&serde_json::json!({"Adt":{
                "id":354,
                "generics":{"regions":[],"types":[],"const_generics":[],"trait_refs":[]},
                "builtin":null
            }}))
        );
        assert_eq!(
            l.dedup_body(536),
            Some(&serde_json::json!({"Ref":[
                {"Var":{"Bound":[0,0]}},
                {"Deduplicated":33},
                "Shared"
            ]}))
        );
        assert_eq!(l.dedup_to_adt_def_id(33), Some(354));
        assert_eq!(l.dedup_to_adt_def_id(536), None);
    }

    #[test]
    fn dedup_switch_arms_decode_bool_if_and_int_scalar() {
        let span = serde_json::json!({"Untagged": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}, "generated_from_span": null}});
        let meta = |name: &str| {
            serde_json::json!({
                "name": [{"Ident": [name, 0]}],
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
            })
        };
        let ret = serde_json::json!({"statements": [], "kind": "Regular", "terminator": {"kind": "Return"}});
        let fun = |id: u64, name: &str, term: serde_json::Value, extra: Vec<serde_json::Value>| {
            let mut body = vec![
                serde_json::json!({"statements": [], "kind": "Regular", "terminator": {"kind": term}}),
            ];
            body.extend(extra);
            serde_json::json!({
                "def_id": id,
                "item_meta": meta(name),
                "signature": {"is_unsafe": false, "inputs": [], "output": {"Deduplicated": 0}},
                "body": {"Unstructured": {"span": span, "locals": {"arg_count": 0, "locals": []}, "body": body}}
            })
        };
        let scrut = serde_json::json!({"Value": {"Read": {"kind": {"Local": 1}, "ty": {"Deduplicated": 0}}}});
        let bool_term = serde_json::json!({"Switch": {"data": {
            "scrutinee": scrut,
            "branches": [[{"Deduplicated": 7}, 0], [{"Deduplicated": 8}, 1]],
            "fallback": 1
        }, "branches": [1, 2]}});
        let int_term = serde_json::json!({"Switch": {"data": {
            "scrutinee": scrut,
            "branches": [[{"Deduplicated": 9}, 0], [{"Deduplicated": 10}, 1]],
            "fallback": 2
        }, "branches": [1, 2, 3]}});
        let doc = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {"crate_name": "c", "fun_decls": [
                fun(0, "bool_switch", bool_term, vec![ret.clone(), ret.clone()]),
                fun(1, "int_switch", int_term, vec![ret.clone(), ret.clone(), ret])
            ]},
            "pad": [
                {"Value": [7, [{"Bool": true}, {"Deduplicated": 0}]]},
                {"Value": [8, [{"Bool": false}, {"Deduplicated": 0}]]},
                {"Value": [9, [{"Integer": {"Signed": ["Isize", "0"]}}, {"Deduplicated": 0}]]},
                {"Value": [10, [{"Integer": {"Signed": ["Isize", "1"]}}, {"Deduplicated": 0}]]},
                {"Value": [4, {"data": {"file_id": 0, "beg": {"line": 4, "col": 1}, "end": {"line": 4, "col": 2}}, "generated_from_span": null}]}
            ]
        });
        let bytes = serde_json::to_vec(&doc).unwrap();
        let llbc = Llbc::from_slice(&bytes).expect("fixture");
        let bool_fn = llbc.fn_by_id(0).unwrap().unstructured().unwrap();
        match bool_fn.body()[0].term(&llbc).unwrap() {
            ullbc::TermKind::Switch { targets, .. } => match targets {
                ullbc::SwitchTargets::If(1, 2) => {}
                other => panic!("bool arm was not If: {other:?}"),
            },
            other => panic!("bool switch: {other:?}"),
        }
        let int_fn = llbc.fn_by_id(1).unwrap().unstructured().unwrap();
        match int_fn.body()[0].term(&llbc).unwrap() {
            ullbc::TermKind::Switch { targets, .. } => match targets {
                ullbc::SwitchTargets::SwitchInt(_, arms, 3) => {
                    assert_eq!(arms.len(), 2);
                    assert!(arms[0].0.get("Scalar").is_some());
                }
                other => panic!("int arm was not SwitchInt: {other:?}"),
            },
            other => panic!("int switch: {other:?}"),
        }
        let missing = ullbc::SpanRef::Deduplicated(99);
        assert!(llbc.span_data(&missing).is_none());
        let present = ullbc::SpanRef::Deduplicated(4);
        assert_eq!(llbc.span_data(&present).unwrap().beg.line, 4);
    }

    #[test]
    fn raw_alloc_flavor_path_matches_crate_stripped_intern_key() {
        let doc = r#"{"charon_version":"t","has_errors":false,
                      "translated":{"crate_name":"c","fun_decls":[]}}"#;
        let l = Llbc::from_slice(doc.as_bytes()).expect("loads");
        l.register_raw_alloc_flavor_paths(["bytecode::CodeObject".to_string()]);
        assert!(l.is_raw_alloc_flavor_path("bytecode::CodeObject"));
        assert!(
            l.is_raw_alloc_flavor_path("rustpython_compiler_core::bytecode::CodeObject"),
            "TypeDecl name_path keeps the crate; harvest stores the intern key"
        );
        assert!(
            !l.is_raw_alloc_flavor_path("other::CodeObject"),
            "a different module's CodeObject is not the harvested intern key"
        );
    }

    #[test]
    fn an_artefact_without_a_files_table_answers_nothing_rather_than_failing() {
        let doc = r#"{"charon_version":"t","has_errors":false,
                      "translated":{"crate_name":"c","fun_decls":[]}}"#;
        let l = Llbc::from_slice(doc.as_bytes()).expect("loads without a files table");
        assert_eq!(l.file_path(0), None);
    }

    #[test]
    fn opaque_typeid_constant_kind_is_the_opaque_string() {
        // `simplify_constants` turns a pointer into a TypeId into
        // `ConstantExprKind::Opaque("pointer into a `TypeId`")`. The
        // reader does not type `Byte` / `GlobalProvenance`; the Opaque
        // string is the kind `decode_constant` already forwards.
        let l = Llbc::from_slice(
            br#"{"charon_version":"t","has_errors":false,"translated":{"crate_name":"c","fun_decls":[]}}"#,
        )
        .expect("empty artefact");
        let expr = serde_json::json!([
            {"Opaque": "pointer into a `TypeId`"},
            {"RawPtr": ["Erased", {"Scalar": {"Integer": {"Unsigned": "U8"}}}, "Const"]}
        ]);
        let kind = l.const_expr_kind(&expr).expect("kind");
        assert_eq!(
            kind.get("Opaque").and_then(serde_json::Value::as_str),
            Some("pointer into a `TypeId`")
        );
        assert!(l.const_expr_literal(&expr).is_none());
    }

    #[test]
    fn raw_memory_provenance_byte_keeps_the_pointee_offset() {
        // Charon 0.1.298 `Byte::Provenance(GlobalProvenance, IntegerValue, u8)`
        // and `GlobalProvenance::TypeId(Ty)`. The reader never decodes
        // raw-memory bytes; the JSON stays on the ConstantExprKind so a
        // later consumer can see the offset.
        let l = Llbc::from_slice(
            br#"{"charon_version":"t","has_errors":false,"translated":{"crate_name":"c","fun_decls":[]}}"#,
        )
        .expect("empty artefact");
        let expr = serde_json::json!([
            {"RawMemory": [
                {"Uninit": null},
                {"Value": 7},
                {"Provenance": [
                    {"TypeId": {"Deduplicated": 0}},
                    {"Unsigned": ["Usize", "8"]},
                    0
                ]}
            ]},
            {"RawPtr": ["Erased", {"Scalar": {"Integer": {"Unsigned": "U8"}}}, "Const"]}
        ]);
        let kind = l.const_expr_kind(&expr).expect("kind");
        let bytes = kind
            .get("RawMemory")
            .and_then(serde_json::Value::as_array)
            .expect("RawMemory bytes");
        assert_eq!(bytes.len(), 3);
        let provenance = bytes[2]
            .get("Provenance")
            .and_then(serde_json::Value::as_array)
            .expect("Provenance triple");
        assert_eq!(provenance.len(), 3, "pointee offset is the third field");
        assert!(provenance[0].get("TypeId").is_some());
        assert_eq!(
            provenance[1]
                .get("Unsigned")
                .and_then(serde_json::Value::as_array),
            Some(&vec![serde_json::json!("Usize"), serde_json::json!("8")])
        );
        assert_eq!(provenance[2].as_u64(), Some(0));
    }

    fn llbc_with_fun() -> Llbc {
        let doc = r#"{"charon_version":"t","has_errors":false,
            "translated":{"crate_name":"c","fun_decls":[{
                "def_id":7,
                "item_meta":{"name":[{"Ident":["f",0]}],
                    "span":{"data":{"file_id":0,"beg":{"line":1,"col":0},"end":{"line":1,"col":1}}},
                    "source_text":null,
                    "attr_info":{"attributes":[],"inline":null,"rename":null,"public":true},
                    "is_local":true},
                "signature":{"is_unsafe":false,"inputs":[],"output":{"Deduplicated":0}},
                "body":null
            }]}}"#;
        Llbc::from_slice(doc.as_bytes()).expect("fixture parses")
    }

    fn assert_link_state_is_empty(l: &Llbc) {
        assert!(l.transparent_scalar_kind("CodeFlags").is_none());
        assert!(l.foldable_const_lit(1).is_none());
        assert!(l.eval_hook_graphs().is_empty());
        assert!(l.profilefunc_graphs().is_empty());
        assert!(l.profilefunc_spellings().is_empty());
        assert!(l.exception_carrier().is_empty());
        assert!(!l.is_stack_sensitive_fn("p"));
        assert!(!l.is_stack_depth_neutral_fn("p"));
        assert!(!l.is_rewritten_origportal_fn("p"));
        assert!(!l.is_stack_leaves_above_fn("p"));
        assert!(!l.is_stack_observes_fn("p"));
        assert!(!l.is_stack_returns_index_fn("p"));
        assert!(l.stack_param_slots("p").is_none());
        assert_eq!(l.root_stack_effect("c", "p"), None);
        assert!(!l.stack_sensitive_fns_complete());
        assert!(l.iter_fun_decls().all(|fd| {
            !fd.returns_owned_scope
                .load(std::sync::atomic::Ordering::Relaxed)
                && !fd
                    .returns_rooted_value
                    .load(std::sync::atomic::Ordering::Relaxed)
        }));
    }

    fn publish_every_link_table(l: &Llbc) {
        l.register_transparent_scalar_kinds([(
            "CodeFlags".into(),
            TransparentScalarKind::Unsigned,
        )]);
        l.register_foldable_const_lit(1, "lit".into());
        l.set_eval_hook_graphs(vec!["hook".into()]);
        l.set_profilefunc_graphs(vec!["app_profile_call".into()]);
        l.set_profilefunc_spellings(vec!["ProfileFunc".into()]);
        l.set_exception_carrier("Bookkeeper");
        l.set_root_stack_effects(vec!["c".into()], vec!["p".into()]);
        l.register_stack_sensitive_fns(["p".into()]);
        l.register_stack_depth_neutral_fns(["p".into()]);
        l.register_rewritten_origportal_fns(["p".into()]);
        l.register_stack_leaves_above_fns(["p".into()]);
        l.register_stack_observes_fns(["p".into()]);
        l.register_stack_param_slots_fns([("p".into(), vec![0])]);
        l.register_stack_returns_index_fns(["p".into()]);
        l.mark_stack_sensitive_fns_complete();
        for fd in l.iter_fun_decls() {
            fd.returns_owned_scope
                .store(true, std::sync::atomic::Ordering::Relaxed);
            fd.returns_rooted_value
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn assert_link_state_is_published(l: &Llbc) {
        assert_eq!(
            l.transparent_scalar_kind("CodeFlags"),
            Some(TransparentScalarKind::Unsigned)
        );
        assert_eq!(l.foldable_const_lit(1).as_deref(), Some("lit"));
        assert_eq!(l.eval_hook_graphs(), vec!["hook".to_string()]);
        assert_eq!(l.profilefunc_graphs(), vec!["app_profile_call".to_string()]);
        assert_eq!(l.profilefunc_spellings(), vec!["ProfileFunc".to_string()]);
        assert_eq!(l.exception_carrier(), "Bookkeeper");
        assert!(l.is_stack_sensitive_fn("p"));
        assert!(l.is_stack_depth_neutral_fn("p"));
        assert!(l.is_rewritten_origportal_fn("p"));
        assert!(l.is_stack_leaves_above_fn("p"));
        assert!(l.is_stack_observes_fn("p"));
        assert!(l.is_stack_returns_index_fn("p"));
        assert_eq!(l.stack_param_slots("p").as_deref(), Some(&[0][..]));
        assert_eq!(l.root_stack_effect("c", "p"), Some(true));
        assert!(l.stack_sensitive_fns_complete());
        assert!(l.iter_fun_decls().all(|fd| {
            fd.returns_owned_scope
                .load(std::sync::atomic::Ordering::Relaxed)
                && fd
                    .returns_rooted_value
                    .load(std::sync::atomic::Ordering::Relaxed)
        }));
    }

    #[test]
    fn restore_link_state_puts_every_snapshotted_table_back() {
        let l = llbc_with_fun();
        assert_link_state_is_empty(&l);

        let snapshot = l.snapshot_link_state();
        publish_every_link_table(&l);
        assert_link_state_is_published(&l);

        l.restore_link_state(snapshot);
        assert_link_state_is_empty(&l);
    }

    #[test]
    fn with_llbc_link_write_restores_after_a_panic() {
        let l = llbc_with_fun();
        assert_link_state_is_empty(&l);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_llbc_link_write(std::iter::once(&l), || {
                publish_every_link_table(&l);
                assert_link_state_is_published(&l);
                panic!("link-state write test");
            })
        }));
        assert!(panicked.is_err());
        assert_link_state_is_empty(&l);
    }

    #[test]
    fn trait_impl_methods_sit_beside_the_json_row() {
        let doc = r#"{
            "charon_version":"t","has_errors":false,
            "translated":{
                "crate_name":"c","fun_decls":[],
                "trait_impls":[{
                    "def_id":0,
                    "impl_trait":{"id":1},
                    "generics":{"types":[{},{}],"const_generics":[],"trait_refs":[]},
                    "types":[
                        null,
                        {"kind":{"TraitType":[1,{"name":"Item"}]},"skip_binder":{"value":{"Deduplicated":4}}}
                    ],
                    "methods":[
                        null,
                        {"kind":{"TraitMethod":[1,0]},"skip_binder":{"id":9,"generics":{}}}
                    ]
                }]
            }
        }"#;
        let l = Llbc::from_slice(doc.as_bytes()).expect("fixture parses");
        assert!(l.trait_impls_raw()[0].get("methods").is_none());
        assert!(l.trait_impls_raw()[0].get("generics").is_none());
        assert!(l.trait_impls_raw()[0].get("types").is_none());
        let methods = l.trait_impl_methods(0);
        assert!(methods[0].is_none());
        let method = methods[1].as_ref().expect("method 0");
        assert_eq!(method.trait_id, Some(1));
        assert_eq!(method.method_idx, Some(0));
        assert_eq!(method.fn_id, Some(9));
        assert_eq!(
            l.trait_impl_methods_of_def(0)
                .map(|row| row[1].as_ref().and_then(|m| m.fn_id)),
            Some(Some(9))
        );
        let generics = l.trait_impl_generics(0).expect("generics");
        assert_eq!(generics.types_len, Some(2));
        assert_eq!(generics.const_generics_len, Some(0));
        assert_eq!(generics.trait_refs, Some(serde_json::json!([])));
        let types = l.trait_impl_types(0);
        assert!(types[0].is_none());
        let assoc = types[1].as_ref().expect("assoc 1");
        assert_eq!(assoc.trait_id, Some(1));
        assert_eq!(assoc.assoc, Some(serde_json::json!({"name":"Item"})));
        assert_eq!(assoc.value, Some(serde_json::json!({"Deduplicated":4})));
    }

    #[test]
    fn llbc_load_preserves_lazy_raw_body_after_advise_dont_need() {
        let doc = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}, "generated_from_span": null},
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": {"Deduplicated": 0}},
                    "body": {"Unstructured": {
                        "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}, "generated_from_span": null},
                        "locals": {"arg_count": 0, "locals": []},
                        "body": [{"statements": [], "kind": "Regular", "terminator": {"kind": "Return"}}]
                    }}
                }]
            },
            "pad": "x".repeat(64 * 1024)
        });
        struct TempFile(std::path::PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let path = TempFile(std::env::temp_dir().join(format!(
            "majit-charon-reader-advise-{}.ullbc",
            std::process::id()
        )));
        std::fs::write(&path.0, serde_json::to_vec(&doc).unwrap()).expect("write temp llbc");

        let llbc = Llbc::load(&path.0).expect("load temp llbc");
        let fun = llbc.fn_by_id(0).unwrap().unstructured().unwrap();
        assert!(matches!(
            fun.body()[0].term(&llbc).unwrap(),
            ullbc::TermKind::Return
        ));
        llbc.release_clean_mmap_pages();
        assert!(matches!(
            fun.body()[0].term(&llbc).unwrap(),
            ullbc::TermKind::Return
        ));
    }

    #[test]
    fn release_mapped_backings_rereads_the_body_range() {
        let doc = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": {"Deduplicated": 0},
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": {"Deduplicated": 0}},
                    "body": {"Unstructured": {
                        "span": {"Deduplicated": 0},
                        "locals": {"arg_count": 0, "locals": []},
                        "body": [{
                            "statements": [],
                            "terminator": {"span": {"Deduplicated": 0}, "kind": "Return"},
                            "kind": "Regular"
                        }]
                    }}
                }]
            }
        });
        let path = std::env::temp_dir().join(format!(
            "llbc-release-mapped-{}-{}.ullbc",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, doc.to_string()).unwrap();
        let llbc = Llbc::load(&path).expect("load");
        let before = llbc.fn_by_id(0).unwrap().body.as_ref().unwrap().get();
        assert!(before.contains("Unstructured"));
        llbc.release_mapped_backings();
        let after = llbc.fn_by_id(0).unwrap().body.as_ref().unwrap().get();
        assert_eq!(before, after);
        let body = llbc
            .fn_by_id(0)
            .unwrap()
            .unstructured()
            .expect("body after release");
        assert_eq!(body.body().len(), 1);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn reset_derived_clears_derived_and_type_flag_memo() {
        let mut llbc = Llbc::from_slice(
            br#"{"charon_version":"t","has_errors":false,"translated":{"crate_name":"c","fun_decls":[]}}"#,
        )
        .expect("from_slice");
        assert_eq!(*llbc.derived(|| 41u32), 41);
        llbc.type_flag_memo_set(3, true);
        assert_eq!(llbc.type_flag_memo_get(3), Some(true));

        llbc.reset_derived();

        assert_eq!(*llbc.derived(|| 99u32), 99);
        assert_eq!(llbc.type_flag_memo_get(3), None);
    }

    #[test]
    fn call_target_trampoline_index_preserves_order_prefix_and_locality() {
        let span = serde_json::json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}, "generated_from_span": null});
        let mk_fn = |def_id: u64, segs: &[&str], is_local: bool| {
            let name: Vec<serde_json::Value> = segs
                .iter()
                .map(|s| serde_json::json!({"Ident": [s, 0]}))
                .collect();
            serde_json::json!({
                "def_id": def_id,
                "item_meta": {
                    "name": name,
                    "span": span,
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": is_local
                },
                "signature": {"is_unsafe": false, "inputs": [], "output": {"Deduplicated": 0}},
                "body": null
            })
        };
        let doc = serde_json::json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    mk_fn(10, &["ext", "__majit_call_target_foo"], false),
                    mk_fn(11, &["a", "__majit_call_target_foo"], true),
                    mk_fn(12, &["b", "__majit_call_target_foo"], true),
                    mk_fn(13, &["a", "__majit_call_target_bar"], true)
                ]
            }
        });
        let llbc = Llbc::from_slice(&serde_json::to_vec(&doc).unwrap()).expect("fixture parses");
        assert_eq!(
            llbc.helper_call_target_trampoline_by_leaf("foo")
                .map(|fd| fd.def_id),
            Some(11)
        );
        assert_eq!(
            llbc.helper_call_target_trampoline_for_path("b", "foo")
                .map(|fd| fd.def_id),
            Some(12)
        );
        assert_eq!(
            llbc.helper_call_target_trampoline_for_path("a", "bar")
                .map(|fd| fd.def_id),
            Some(13)
        );
        assert!(
            llbc.helper_call_target_trampoline_for_path("ext", "foo")
                .is_none()
        );
        assert!(
            llbc.helper_call_target_trampoline_by_leaf("missing")
                .is_none()
        );
    }

    #[test]
    fn dedup_lookup_direct_index_and_sparse_fallback() {
        let mk = |id: u64, tag: &str| {
            let raw = serde_json::value::RawValue::from_string(format!(r#"{{"tag":"{tag}"}}"#))
                .expect("valid raw json");
            (
                id,
                DedupBody {
                    raw,
                    parsed: std::sync::OnceLock::new(),
                },
            )
        };
        let dense = DedupTable::from_sorted(vec![
            mk(0, "zero"),
            mk(1, "one"),
            mk(5, "five"),
            mk(42, "forty-two"),
        ]);
        assert!(!dense.index.is_empty());
        assert_eq!(dense.table_len(), 43);
        assert_eq!(dense.get(0).and_then(|v| v["tag"].as_str()), Some("zero"));
        assert_eq!(dense.get(1).and_then(|v| v["tag"].as_str()), Some("one"));
        // Repeat hit exercises the cached OnceLock fast return.
        assert_eq!(dense.get(1).and_then(|v| v["tag"].as_str()), Some("one"));
        assert_eq!(dense.get(5).and_then(|v| v["tag"].as_str()), Some("five"));
        assert_eq!(
            dense.get(42).and_then(|v| v["tag"].as_str()),
            Some("forty-two")
        );
        assert!(dense.get(2).is_none());
        assert!(dense.get(99).is_none());

        let sparse = DedupTable::from_sorted(vec![mk(0, "zero"), mk(1_000_000, "million")]);
        assert!(sparse.index.is_empty());
        assert_eq!(sparse.get(0).and_then(|v| v["tag"].as_str()), Some("zero"));
        assert_eq!(
            sparse.get(1_000_000).and_then(|v| v["tag"].as_str()),
            Some("million")
        );
        assert!(sparse.get(42).is_none());
    }

    #[test]
    fn parse_span_data_fast_matches_serde_and_falls_back() {
        let cases = [
            (
                br#"{"data":{"file_id":168,"beg":{"line":881,"col":17},"end":{"line":881,"col":34}},"generated_from_span":null}]"#.as_slice(),
                Some((168, 881, 17, 881, 34)),
            ),
            (
                br#"{"data":{"file_id":0,"beg":{"line":0,"col":0},"end":{"line":1,"col":2}},"generated_from_span":{"Deduplicated":99}}]"#.as_slice(),
                Some((0, 0, 0, 1, 2)),
            ),
            (
                br#"{"data":{"file_id":7,"beg":{"line":10,"col":2},"end":{"line":12,"col":8}}}]"#.as_slice(),
                Some((7, 10, 2, 12, 8)),
            ),
            (
                br#"{ "data" : { "file_id" : 3 , "beg" : { "line" : 4 , "col" : 5 } , "end" : { "line" : 6 , "col" : 7 } } , "generated_from_span" : null } ]"#.as_slice(),
                Some((3, 4, 5, 6, 7)),
            ),
            // Nested inline generated_from_span falls back to serde_json.
            (
                br#"{"data":{"file_id":1,"beg":{"line":1,"col":0},"end":{"line":1,"col":1}},"generated_from_span":{"Value":[1,{"data":{"file_id":0,"beg":{"line":0,"col":0},"end":{"line":0,"col":1}},"generated_from_span":null}]}}]"#.as_slice(),
                None,
            ),
            // Reordered keys fall back.
            (
                br#"{"data":{"beg":{"line":1,"col":0},"file_id":1,"end":{"line":1,"col":1}},"generated_from_span":null}]"#.as_slice(),
                None,
            ),
            // Leading zero rejected.
            (
                br#"{"data":{"file_id":01,"beg":{"line":1,"col":0},"end":{"line":1,"col":1}},"generated_from_span":null}]"#.as_slice(),
                None,
            ),
        ];
        for (input, expected) in cases {
            let got = ullbc::parse_span_data_fast(input)
                .map(|s| (s.file_id, s.beg.line, s.beg.col, s.end.line, s.end.col));
            assert_eq!(got, expected, "input: {}", String::from_utf8_lossy(input));
        }
    }

    #[test]
    fn adt_def_id_fast_handles_nested_builtins_and_fallbacks() {
        let cases = [
            (
                r#"{"Adt":{"id":572,"generics":{"regions":[],"types":[{"Value":[1,{"Adt":{"id":999,"generics":{},"builtin":"Box"}}]}],"const_generics":[],"trait_refs":[]},"builtin":null}}"#,
                Some(572),
            ),
            (
                r#"{"Adt":{"id":12,"generics":{},"builtin":"Box"}}"#,
                Some(12),
            ),
            (r#"{"Adt":{"id":13,"generics":{},"builtin":"Str"}}"#, None),
            (r#"{"Adt":{"id":14,"generics":{},"builtin":"Tuple"}}"#, None),
            (r#"{"Adt":{"id":15}}"#, Some(15)),
            (
                r#"{"Adt":{"builtin":"Box","generics":{"types":[{"builtin":"Str"}]},"id":16}}"#,
                Some(16),
            ),
            (
                r#"{"Adt":{"id":17,"builtin":null,"generics":{"note":"\"builtin\":\"Str\"}"}}}"#,
                Some(17),
            ),
            (r#"{"Scalar":"I32"}"#, None),
        ];
        for (json, expected) in cases {
            let raw = serde_json::value::RawValue::from_string(json.to_string()).unwrap();
            assert_eq!(adt_def_id_from_ty_body(&raw), expected, "json: {json}");
        }
    }

    #[test]
    fn collect_dedup_bodies_handles_dups_overflow_unsorted_and_other() {
        // Note: `id` 4_194_304 exercises SeenIds overflow HashSet; ids arrive
        // unsorted; duplicate ids keep the first entry; `Other` and `not_array`
        // are ignored.
        let doc = concat!(
            r#"{"charon_version":"t","has_errors":false,"translated":{"crate_name":"c","fun_decls":[],"extra":["#,
            r#"{"Value":[10,{"Adt":{"id":100,"generics":{},"builtin":null}}]},"#,
            r#"{"Value":[10,{"Adt":{"id":999,"generics":{},"builtin":null}}]},"#,
            r#"{"Value":[4194304,{"Scalar":"U8"}]},"#,
            r#"{"Value":[4194304,{"Scalar":"I64"}]},"#,
            r#"{"Value":[2,"Bool"]},"#,
            r#"{"Value":[3,{"UnknownKind":123}]},"#,
            r#"{"Value":"not_array"},"#,
            r#"{"Value":[5,{"data":{"file_id":4,"beg":{"line":1,"col":2},"end":{"line":3,"col":4}},"generated_from_span":null}]},"#,
            r#"{"Value":[1,{"data":{"file_id":9,"beg":{"line":5,"col":6},"end":{"line":7,"col":8}},"generated_from_span":{"Deduplicated":5}}]},"#,
            r#"{"Value":[5,{"data":{"file_id":99,"beg":{"line":0,"col":0},"end":{"line":0,"col":0}},"generated_from_span":null}]},"#,
            r#"{"Value":[7,{"kind":{"TraitDecl":1},"generics":{}}]},"#,
            r#"{"Value":[8,[{"Scalar":"I32"},{"Deduplicated":0}]]},"#,
            r#"{"Value":[6,{"Constant":{"Deduplicated":8}}]}"#,
            r#"]}}"#
        );
        let llbc = Llbc::from_slice_lenient(doc.as_bytes()).expect("parses");
        assert_eq!(llbc.dedup_adt, vec![(10, 100)]);
        assert_eq!(llbc.dedup_body.table_len(), 4_194_305);
        assert_eq!(
            llbc.dedup_body
                .get(4_194_304)
                .and_then(|v| v["Scalar"].as_str()),
            Some("U8")
        );
        assert_eq!(
            llbc.dedup_body.get(2).and_then(|v| v.as_str()),
            Some("Bool")
        );
        assert!(llbc.dedup_body.get(3).is_none());
        assert_eq!(
            llbc.span_bodies
                .iter()
                .map(|(id, s)| (*id, s.file_id, s.beg.line, s.beg.col, s.end.line, s.end.col))
                .collect::<Vec<_>>(),
            vec![(1, 9, 5, 6, 7, 8), (5, 4, 1, 2, 3, 4)]
        );
        assert!(llbc.dedup_trait.get(7).is_some());
        assert!(llbc.dedup_const.get(8).is_some());
        assert!(llbc.dedup_layout.get(6).is_some());
    }

    #[test]
    fn from_slice_lenient_rejects_invalid_utf8() {
        let mut bytes =
            br#"{"charon_version":"t","has_errors":false,"translated":{"crate_name":"c","fun_decls":[]}}"#
                .to_vec();
        bytes.push(0xff);
        assert!(Llbc::from_slice_lenient(&bytes).is_err());
    }
}
