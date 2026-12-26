//! Per-parameter Repr instantiation key (`bindinputargs` / `bindingrepr`).
//!
//! `FunctionDesc.cachedgraph` keys one graph per specializer key. A look-inside
//! call's argument Reprs (`InteriorPtrRepr.__dict__` / `ScalarAddressKind` /
//! `One`) are that key, beside the type/trait leaf. Lives next to `clause_spec`
//! so `SpecRequest` can name it without importing `front::mir`.

use std::hash::{Hash, Hasher};

use indexmap::IndexMap;

use crate::model::{CallTarget, FunctionGraph, GraphReturnBinding};
use crate::translator::rtyper::lltypesystem::lltype::{InteriorOffset, InteriorPtr};

/// Compact `InteriorPtrRepr` dict key (`interior_ptr_repr_dict_key` /
/// `pairtype(InteriorPtrRepr, InteriorPtrRepr).convert_from_to`).
/// Field-only identity is the concrete layout (`resolve_adt_field`
/// `owner_id`), the field, and the field's concrete type
/// (`InteriorPtrRepr.__init__`: `_ptrtype`, `parentptrtype`,
/// `resulttype`, offsets). Class root + name alone is not enough:
/// workspace generic instantiations can share a root.
///
/// `owner_def_id` / `owner_generics` rebuild the dummy Place for
/// `getrepr` (`Llbc::type_by_id`, the place `Adt` id and generics).
/// They do not participate in Eq/Hash; instantiation identity stays
/// `owner_id` (`concrete_adt_struct_id`).
#[derive(Clone, Debug, Eq)]
pub struct FieldInteriorDictKey {
    pub owner_id: Option<majit_ir::descr::StructId>,
    pub owner_fallback: String,
    /// Charon `TypeDecl.def_id` of the owner Adt (`type_decl_ref_adt_id`).
    pub owner_def_id: Option<u64>,
    /// Owner Adt `generics` (`type_decl_ref_generics`), including a
    /// generic owner's type arguments. Empty when the decl is monomorphized.
    pub owner_generics: serde_json::Value,
    pub field_name: String,
    pub field_ty: String,
    /// The field is an inlined struct (`InteriorPtrRepr.rtype_getattr` of a
    /// `ContainerType`). Its leaves come from the pointee type of the local
    /// that holds the parent, so a crate without the owner's declaration can
    /// lower them; `owner_def_id` is unset. `field_ty` already tells a
    /// container from a scalar, so it does not participate in Eq/Hash.
    pub container: bool,
}

impl FieldInteriorDictKey {
    /// Descriptor of the inlined struct field a `container` key borrows.
    pub(crate) fn container_field(&self) -> crate::model::FieldDescriptor {
        crate::model::FieldDescriptor::new(
            self.field_name.clone(),
            Some(self.owner_fallback.clone()),
        )
        .with_owner_id(self.owner_id)
        .with_owner_declared_gc(Some(true))
        .with_base_is_deref(true)
    }
}

impl PartialEq for FieldInteriorDictKey {
    fn eq(&self, other: &Self) -> bool {
        self.field_name == other.field_name
            && self.field_ty == other.field_ty
            && match (self.owner_id, other.owner_id) {
                (Some(a), Some(b)) => a == b,
                (None, None) => self.owner_fallback == other.owner_fallback,
                _ => false,
            }
    }
}

impl Hash for FieldInteriorDictKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.field_name.hash(state);
        self.field_ty.hash(state);
        match self.owner_id {
            Some(id) => {
                true.hash(state);
                id.hash(state);
            }
            None => {
                false.hash(state);
                self.owner_fallback.hash(state);
            }
        }
    }
}

/// How a call-returned `&T` / `&mut T` of a primitive is represented.
/// Decided at the Call dest (`dest_scalar_address_kind`, the dest-local
/// primitive case of `call_result_through_ptr_word`); copies and
/// `q = &mut *p` inherit it (`InteriorPtrRepr.convert_from_to` returns
/// `v`). `q = &*p` of a ScalarAddress is the pointee
/// (`InteriorPtrRepr.rtype_getattr`): a lowerable shared `&T` argument
/// is the value word. A lowerable shared `&T` Call dest is not a
/// ScalarAddress: the dest is `One` (the field word itself).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ScalarAddressKind {
    /// Host/opaque callee (`&T` or `&mut T`): raw address (`cast_ptr_to_adr`).
    Raw,
    /// Exclusive `&mut T` of a callee the flow space lowers: exposed
    /// interior (`InteriorPtrRepr` / `_interior_ptr_type_with_index`).
    Interior,
}

/// One startblock inputarg after `getrepr` (`bindinputargs`).
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum ParamBinding {
    One,
    ScalarAddress(ScalarAddressKind),
    FieldInterior(FieldInteriorDictKey),
    /// Shared borrow of an inlined container field
    /// (`InteriorPtrRepr.rtype_getattr` of a `ContainerType`).
    ///
    /// The key is `SomeInteriorPtr.ll_ptrtype` (`InteriorPtr`:
    /// `PARENTTYPE`, `TO`, offsets). `LowLevelAnnotatorPolicy.lowlevelspecialize`
    /// specializes on `annotation_to_lltype` of that annotation and passes
    /// the word unchanged. Offsets stay in the key so two paths that share
    /// `TO` do not share a graph.
    SharedItemInterior(InteriorPtr),
}

/// Specializer key of a look-inside instantiation (`specialize_argtype`
/// analog). Index 0 is MIR local 1. Trailing `One`s are stripped so an
/// all-`One` key is empty and today's harvest leaf stays put.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub(crate) struct BindingKey {
    params: Vec<ParamBinding>,
}

impl BindingKey {
    pub(crate) fn all_one() -> Self {
        Self { params: Vec::new() }
    }

    pub(crate) fn is_all_one(&self) -> bool {
        self.params.iter().all(|p| matches!(p, ParamBinding::One))
    }

    pub(crate) fn from_params(params: impl IntoIterator<Item = ParamBinding>) -> Self {
        let mut params: Vec<_> = params.into_iter().collect();
        while matches!(params.last(), Some(ParamBinding::One)) {
            params.pop();
        }
        Self { params }
    }

    /// Binding of MIR parameter `local` (1-based). Missing is `One`.
    pub(crate) fn of_local(&self, local: usize) -> ParamBinding {
        if local == 0 {
            return ParamBinding::One;
        }
        self.params
            .get(local - 1)
            .cloned()
            .unwrap_or(ParamBinding::One)
    }

    pub(crate) fn params(&self) -> &[ParamBinding] {
        &self.params
    }
}

/// Rewrite startblock Input ops to the bound Reprs (`callparse.getrinputs`).
/// FieldInterior formals are `parentptrtype` (`InteriorPtrRepr.lowleveltype`).
/// ScalarAddress formals are the address word (`PtrRepr.lowleveltype`).
/// SharedItemInterior formals are the `same_as` word (`Ref(None)`).
/// MIR parameter `i` is not startblock index `i`: a slice/fat parameter
/// expands to Data+Length (`InputParam` / `pygraph_initial_block`).
pub(crate) fn apply_binding_key_to_graph_inputs(graph: &mut FunctionGraph, key: &BindingKey) {
    if key.is_all_one() {
        return;
    }
    let start = graph.startblock;
    for op in &mut graph.block_mut(start).operations {
        let crate::model::OpKind::Input {
            ty,
            class_root: cr,
            param,
            ..
        } = &mut op.kind
        else {
            continue;
        };
        let Some(param) = *param else {
            continue;
        };
        let local = match param {
            crate::model::InputParam::Whole(i)
            | crate::model::InputParam::Data(i)
            | crate::model::InputParam::TaggedOptionPayload(i) => i,
            crate::model::InputParam::Length(_)
            | crate::model::InputParam::TaggedOptionDisc(_)
            | crate::model::InputParam::ReturnLen => {
                continue;
            }
        };
        match key.of_local(local) {
            ParamBinding::FieldInterior(dict_key) => {
                let class_root = dict_key.owner_fallback.clone();
                *ty = crate::model::ValueType::Ref(Some(class_root.clone()));
                *cr = Some(class_root);
            }
            ParamBinding::ScalarAddress(_) => {
                let (word_ty, word_cr) = scalar_address_word_type(ty.clone(), cr.clone());
                *ty = word_ty;
                *cr = word_cr;
            }
            // `same_as` word (`bind_extended_interior_word`): `Ref(None)`,
            // no class root. The annotation is stamped on the Variable.
            ParamBinding::SharedItemInterior(_) => {
                *ty = crate::model::ValueType::Ref(None);
                *cr = None;
            }
            ParamBinding::One => {}
        }
    }
}

/// Append the BindingKey postfix to the last Call-target segment.
/// `apply_binding_key_to_call_target` is the single owner: enqueue
/// returns the un-postfixed leaf (`FunctionDesc.specialize` names the
/// graph; the Call names it once).
pub(crate) fn apply_binding_leaf_postfix(segments: &mut Vec<String>, key: &BindingKey) {
    let postfix = binding_leaf_postfix(key);
    if postfix.is_empty() {
        return;
    }
    if let Some(last) = segments.last_mut() {
        last.push_str(&postfix);
    }
}

/// Stamp the BindingKey postfix onto the Call target `graphs_from` /
/// `get_jitcode` read (`FunctionDesc.cachedgraph` / `callparse`).
/// Segments, Method name, and `resolved_path` all name one graph.
pub(crate) fn apply_binding_key_to_call_target(target: &mut CallTarget, key: &BindingKey) {
    if key.is_all_one() {
        return;
    }
    match target {
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } => {
            apply_binding_leaf_postfix(segments, key);
            if let Some(path) = resolved_path {
                apply_binding_leaf_postfix(&mut path.segments, key);
            }
        }
        CallTarget::Method {
            name,
            resolved_path,
            ..
        } => {
            let mut leaf = vec![name.clone()];
            apply_binding_leaf_postfix(&mut leaf, key);
            *name = leaf.pop().expect("leaf");
            if let Some(path) = resolved_path {
                apply_binding_leaf_postfix(&mut path.segments, key);
            }
        }
        _ => {}
    }
}

/// Postfix of a non-all-One key. All-One is empty so Call targets do not move.
pub(crate) fn binding_leaf_postfix(key: &BindingKey) -> String {
    if key.is_all_one() {
        return String::new();
    }
    let mut postfix = String::new();
    for (i, param) in key.params.iter().enumerate() {
        match param {
            ParamBinding::One => {}
            ParamBinding::ScalarAddress(ScalarAddressKind::Raw) => {
                postfix.push_str(&format!("__p{i}_sa_raw"));
            }
            ParamBinding::ScalarAddress(ScalarAddressKind::Interior) => {
                postfix.push_str(&format!("__p{i}_sa_int"));
            }
            ParamBinding::FieldInterior(dict_key) => {
                let owner = match dict_key.owner_id {
                    Some(id) => format!("{:x}", id.as_u64()),
                    None => sanitize_leaf_token(&dict_key.owner_fallback),
                };
                postfix.push_str(&format!(
                    "__p{i}_fi_{owner}_{}_{}",
                    sanitize_leaf_token(&dict_key.field_name),
                    sanitize_leaf_token(&dict_key.field_ty)
                ));
            }
            ParamBinding::SharedItemInterior(ll) => {
                postfix.push_str(&format!(
                    "__p{i}_sii_{}_{}_{}",
                    sanitize_leaf_token(&ll.PARENTTYPE.short_name()),
                    sanitize_leaf_token(&ll.TO.short_name()),
                    interior_offset_token(&ll.offsets)
                ));
            }
        }
    }
    postfix
}

/// `InteriorPtr.offsets` in a graph-name postfix. `Index` is `iN`,
/// `Field` is `f_<name>`. Order is the annotation's order.
fn interior_offset_token(offsets: &[InteriorOffset]) -> String {
    let mut token = String::new();
    for offset in offsets {
        if !token.is_empty() {
            token.push('_');
        }
        match offset {
            InteriorOffset::Index(n) => {
                token.push('i');
                token.push_str(&n.to_string());
            }
            InteriorOffset::Field(name) => {
                token.push_str("f_");
                token.push_str(&sanitize_leaf_token(name));
            }
        }
    }
    token
}

fn sanitize_leaf_token(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
}

/// Address word of a ScalarAddress formal (`PtrRepr.lowleveltype`).
/// `CCHARP` is `rffi.CCHARP` (char*): the u8-window / raw `*u8` word
/// only. Any other address is the Address integer (`cast_ptr_to_adr`),
/// with no class root.
pub(crate) fn scalar_address_word_type(
    ty: crate::model::ValueType,
    class_root: Option<String>,
) -> (crate::model::ValueType, Option<String>) {
    if class_root.as_deref() == Some("CCHARP") {
        (ty, class_root)
    } else {
        (crate::model::ValueType::Int, None)
    }
}

/// Stamp the address word's `concretetype` (`PtrRepr.lowleveltype` /
/// `history.getkind`). `CCHARP` stays a char* ref; every other address
/// is Signed (`cast_ptr_to_adr`). `handle_regular_call` splits args
/// with `getkind(v.concretetype)`; an unstamped word is Unknown → `'r'`.
pub(crate) fn stamp_scalar_address_word(var: &crate::flowspace::model::Variable) {
    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
    if var.concretetype().as_ref() == Some(&*CCHARP) {
        return;
    }
    FunctionGraph::set_concretetype_of_inline(var, crate::model::ConcreteType::Signed);
}

/// Empty Charon `GenericArgs` for a dummy Place Adt with no type arguments.
pub(crate) fn empty_generic_args() -> serde_json::Value {
    serde_json::json!({
        "regions": [],
        "types": [],
        "const_generics": [],
        "trait_refs": []
    })
}

/// Specialization identity stored on a cache entry so drain rebuilds
/// the substituted spec body (`SpecRequest` / `spec_body`), never the
/// unsubstituted FunDecl. Types, const generics and trait refs are the
/// rest of `FunctionDesc.cachedgraph`'s specialize key beside `leaf`.
#[derive(Clone, Debug)]
pub(crate) struct SpecIdentity {
    pub leaf: String,
    pub trait_refs: Vec<serde_json::Value>,
    pub types: Vec<serde_json::Value>,
    pub const_generics: Vec<serde_json::Value>,
}

/// `FunctionDesc.cachedgraph` key: the desc (`fn_id`), the specializer
/// name (`leaf`, `SpecQueue.seen`), and the startblock BindingKey.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct BindingCacheKey {
    pub fn_id: u64,
    pub leaf: String,
    pub bindings: BindingKey,
}

impl BindingCacheKey {
    /// Harvest all-One (or harvest BindingKey copy with empty leaf).
    pub(crate) fn harvest(fn_id: u64, bindings: BindingKey) -> Self {
        Self {
            fn_id,
            leaf: String::new(),
            bindings,
        }
    }
}

/// Caller position recorded by `RPythonAnnotator.recursivecall` (`whence`:
/// `graph, block, index`). `Local` is this cache; `Foreign.crate_id` is the
/// caller's registration id (`CrateView.id` / `CrossCrateSpec::crates` index).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum NotifySite {
    Local(BindingCacheKey),
    Foreign {
        crate_id: usize,
        key: BindingCacheKey,
    },
}

/// One `FunctionDesc._cache` entry (`cachedgraph` + `recursivecall`).
pub(crate) struct BindingCacheEntry {
    /// The lowered graph until a consumer takes it ([`BindingGraphCache::take_finished_graph`]).
    pub graph: Option<FunctionGraph>,
    pub return_binding: GraphReturnBinding,
    pub in_progress: bool,
    /// Persistent no-graph (`find_all_graphs` residual). A lowering
    /// failure of this callee keeps the entry so callers re-lower.
    pub failed: bool,
    /// A union absorbed a pending callee's `Impossible` binding while
    /// this graph was lowered (`reflowfromposition` of that join).
    pub impossible_union: bool,
    /// Callers that read this return binding (`RPythonAnnotator.notify`).
    pub notify: Vec<NotifySite>,
    /// Substituted spec this entry was selected as. `None` is the
    /// unsubstituted FunDecl harvest.
    pub spec: Option<SpecIdentity>,
    /// `schedulependingblock` generation.
    pub generation: usize,
}

/// `FunctionDesc.cachedgraph` keyed by the full specialize identity,
/// plus the annotator pending worklist (`addpendingblock` /
/// `genpendingblocks`).
#[derive(Default)]
pub(crate) struct BindingGraphCache {
    entries: std::collections::HashMap<BindingCacheKey, BindingCacheEntry>,
    /// One dict per generation (`RPythonAnnotator.genpendingblocks`).
    /// Insertion-ordered; `pop()` is `dict.popitem()` LIFO.
    genpending: Vec<IndexMap<BindingCacheKey, ()>>,
    /// `addpendingblock` for a position owned by another crate's cache
    /// (`reflowfromposition`). `(crate_id, key)` is the registration id
    /// (`CrateView.id`), not a compacted `with_crates` slice index.
    foreign_pending: Vec<(usize, BindingCacheKey)>,
}

impl BindingGraphCache {
    pub(crate) fn new() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            genpending: vec![IndexMap::new()],
            foreign_pending: Vec::new(),
        }
    }

    pub(crate) fn get(&self, key: &BindingCacheKey) -> Option<&BindingCacheEntry> {
        self.entries.get(key)
    }

    pub(crate) fn insert_in_progress(&mut self, key: BindingCacheKey, spec: Option<SpecIdentity>) {
        if let Some(entry) = self.entries.get_mut(&key) {
            if !entry.failed {
                entry.in_progress = true;
                if entry.spec.is_none() {
                    entry.spec = spec;
                }
            }
            return;
        }
        self.entries.insert(
            key,
            BindingCacheEntry {
                graph: None,
                return_binding: GraphReturnBinding::Impossible,
                in_progress: true,
                failed: false,
                impossible_union: false,
                notify: Vec::new(),
                spec,
                generation: 0,
            },
        );
    }

    /// Move the finished graph out of its entry. The entry keeps its
    /// return binding, so later look-inside sites still read it; the
    /// caller becomes the graph's only owner.
    ///
    /// `FunctionDesc.cachedgraph` (`description.py`) keeps returning the
    /// same graph object. Here every consumer takes an owned graph and
    /// rewrites it (`stamp_declared`, the spec graph name), so a retained
    /// entry would have to be cloned on every hit, holding each harvested
    /// graph twice and pinning the lazily built bodies. A later request
    /// for a taken key lowers the body again; `recursivecall` only reads
    /// the return binding, which stays.
    pub(crate) fn take_finished_graph(&mut self, key: &BindingCacheKey) -> Option<FunctionGraph> {
        self.entries
            .get_mut(key)
            .filter(|entry| !entry.in_progress && !entry.failed)
            .and_then(|entry| entry.graph.take())
    }

    /// True when `key` has a finished return binding, whether or not its
    /// graph is still held.
    pub(crate) fn is_finished(&self, key: &BindingCacheKey) -> bool {
        self.entries
            .get(key)
            .is_some_and(|entry| !entry.in_progress && !entry.failed)
    }

    /// `RPythonAnnotator.notify`: every call that read this return
    /// binding, including a finished hit (`recursivecall` always records
    /// `whence`).
    pub(crate) fn register_notify(&mut self, key: &BindingCacheKey, caller: NotifySite) {
        let Some(entry) = self.entries.get_mut(key) else {
            return;
        };
        if !entry.notify.iter().any(|seen| seen == &caller) {
            entry.notify.push(caller);
        }
    }

    /// `addpendingblock` / `schedulependingblock`.
    pub(crate) fn enqueue_pending(&mut self, key: BindingCacheKey) {
        let generation = self.entries.get(&key).map(|e| e.generation).unwrap_or(0);
        while self.genpending.len() <= generation {
            self.genpending.push(IndexMap::new());
        }
        self.genpending[generation].insert(key, ());
    }

    /// First nonempty `genpendingblocks` level (`complete_pending_blocks`).
    fn first_nonempty_generation(&self) -> Option<usize> {
        self.genpending
            .iter()
            .position(|pending| !pending.is_empty())
    }

    /// `gen += 1; if len(self.genpendingblocks) == gen: append({})`.
    fn prepare_complete_generation(&mut self, first_nonempty: usize) {
        let generation = first_nonempty + 1;
        if self.genpending.len() == generation {
            self.genpending.push(IndexMap::new());
        }
    }

    /// `pendingblocks.popitem()` LIFO, then `block.generation = gen`.
    fn pop_pending_generation(&mut self, current: usize) -> Option<BindingCacheKey> {
        let (key, ()) = self.genpending.get_mut(current)?.pop()?;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.generation = current + 1;
        }
        Some(key)
    }

    pub(crate) fn remove_pending(&mut self, key: &BindingCacheKey) {
        for pending in &mut self.genpending {
            pending.shift_remove(key);
        }
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.genpending.iter().any(|pending| !pending.is_empty())
    }

    /// `addpendingblock` for a foreign `NotifySite` (`reflowfromposition`).
    pub(crate) fn take_foreign_pending(&mut self) -> Vec<(usize, BindingCacheKey)> {
        std::mem::take(&mut self.foreign_pending)
    }

    fn enqueue_notify_sites(&mut self, notify: Vec<NotifySite>) {
        for site in notify {
            match site {
                NotifySite::Local(key) => self.enqueue_pending(key),
                NotifySite::Foreign { crate_id, key } => self.foreign_pending.push((crate_id, key)),
            }
        }
    }

    /// `reflowfromposition` / `notify`: an `Impossible` → `One` finish
    /// does not rebuild callers whose body and `return_binding` did not
    /// depend on the pending dest. RPython builds the flow graph once
    /// and `reflowfromposition` only re-annotates.
    fn enqueue_notify_sites_for_changed_binding(
        &mut self,
        old: &GraphReturnBinding,
        return_binding: &GraphReturnBinding,
        notify: Vec<NotifySite>,
    ) {
        if old.is_impossible() && return_binding.is_one() {
            for site in notify {
                match site {
                    NotifySite::Local(caller) => {
                        let reflow = match self.entries.get(&caller) {
                            None => true,
                            Some(entry) => {
                                entry.in_progress
                                    || entry.failed
                                    || entry.impossible_union
                                    || entry.return_binding.is_impossible()
                            }
                        };
                        if reflow {
                            self.enqueue_pending(caller);
                        }
                    }
                    NotifySite::Foreign { crate_id, key } => {
                        self.foreign_pending.push((crate_id, key));
                    }
                }
            }
        } else {
            self.enqueue_notify_sites(notify);
        }
    }

    /// Persistent no-graph: keep the entry, re-queue notify callers so
    /// they take the residual path (`find_all_graphs`).
    pub(crate) fn mark_failed(&mut self, key: &BindingCacheKey) {
        let notify = if let Some(entry) = self.entries.get_mut(key) {
            entry.graph = None;
            entry.failed = true;
            entry.in_progress = false;
            entry.return_binding = GraphReturnBinding::Impossible;
            entry.impossible_union = false;
            entry.notify.clone()
        } else {
            self.entries.insert(
                key.clone(),
                BindingCacheEntry {
                    graph: None,
                    return_binding: GraphReturnBinding::Impossible,
                    in_progress: false,
                    failed: true,
                    impossible_union: false,
                    notify: Vec::new(),
                    spec: None,
                    generation: 0,
                },
            );
            Vec::new()
        };
        self.remove_pending(key);
        self.enqueue_notify_sites(notify);
    }

    /// Clear a finished entry and mark it in-progress for whole-graph re-lower
    /// (`reflowfromposition`). Keeps `return_binding` (the current
    /// annotation) and `notify`. False when the entry is still on the
    /// stack: the caller re-queues it (`reflowpendingblock`).
    pub(crate) fn invalidate_for_reflow(&mut self, key: &BindingCacheKey) -> bool {
        match self.entries.get_mut(key) {
            Some(entry) if entry.failed => false,
            Some(entry) if entry.in_progress => false,
            Some(entry) => {
                entry.graph = None;
                entry.in_progress = true;
                true
            }
            None => {
                self.insert_in_progress(key.clone(), None);
                true
            }
        }
    }

    /// Store a finished graph. Keep `notify` and `spec`. When the return
    /// binding changed, enqueue notified callers for iterative reflow.
    pub(crate) fn store_finished(
        &mut self,
        key: BindingCacheKey,
        return_binding: GraphReturnBinding,
        graph: Option<FunctionGraph>,
        impossible_union: bool,
    ) -> GraphReturnBinding {
        let (changed, old, notify) = if let Some(entry) = self.entries.get_mut(&key) {
            let old = entry.return_binding.clone();
            let changed = old != return_binding;
            entry.graph = graph;
            entry.return_binding = return_binding.clone();
            entry.in_progress = false;
            entry.failed = false;
            entry.impossible_union = impossible_union;
            (changed, old, entry.notify.clone())
        } else {
            let old = GraphReturnBinding::Impossible;
            let changed = return_binding != GraphReturnBinding::Impossible;
            self.entries.insert(
                key.clone(),
                BindingCacheEntry {
                    return_binding: return_binding.clone(),
                    graph,
                    in_progress: false,
                    failed: false,
                    impossible_union,
                    notify: Vec::new(),
                    spec: None,
                    generation: 0,
                },
            );
            (changed, old, Vec::new())
        };
        self.remove_pending(&key);
        if changed {
            self.enqueue_notify_sites_for_changed_binding(&old, &return_binding, notify);
        }
        return_binding
    }

    #[cfg(test)]
    pub(crate) fn graphs_for_fn(&self, fn_id: u64) -> Vec<&FunctionGraph> {
        let mut graphs: Vec<&FunctionGraph> = self
            .entries
            .iter()
            .filter_map(|(key, entry)| {
                (key.fn_id == fn_id)
                    .then_some(entry.graph.as_ref())
                    .flatten()
            })
            .collect();
        graphs.sort_by_key(|g| g.name.as_str());
        graphs
    }

    pub(crate) fn is_failed(&self, key: &BindingCacheKey) -> bool {
        self.entries.get(key).is_some_and(|entry| entry.failed)
    }
}

/// Drain the annotator worklist (`complete_pending_blocks`). `processblock`
/// is not called recursively: a miss only enqueues, and a changed return
/// binding re-queues notify callers (`reflowfromposition`). An in-progress
/// entry is the current `processblock`; `invalidate_for_reflow` leaves it
/// and the notify enqueue runs after it finishes (`reflowpendingblock`).
/// `Ok(None)` is this callee's lowering failure: the entry stays failed
/// (`find_all_graphs` residual) and notify callers are re-queued, on the
/// first build and on reflow alike. Other `Err` values propagate
/// (`processblock` re-raises them).
pub(crate) fn drain_binding_worklist<E>(
    cache: &std::cell::RefCell<BindingGraphCache>,
    mut rebuild: impl FnMut(BindingCacheKey, Option<SpecIdentity>) -> Result<Option<FunctionGraph>, E>,
) -> Result<(), E> {
    loop {
        let current = {
            let mut cache = cache.borrow_mut();
            let Some(generation) = cache.first_nonempty_generation() else {
                return Ok(());
            };
            cache.prepare_complete_generation(generation);
            generation
        };
        loop {
            let popped = {
                let mut cache = cache.borrow_mut();
                cache.pop_pending_generation(current)
            };
            let Some(key) = popped else {
                break;
            };
            if cache.borrow().get(&key).is_some_and(|entry| entry.failed) {
                continue;
            }
            let (spec, previous) = {
                let mut cache = cache.borrow_mut();
                let in_progress_empty = cache
                    .get(&key)
                    .is_some_and(|entry| entry.in_progress && entry.graph.is_none());
                let has_graph = cache.get(&key).is_some_and(|entry| entry.graph.is_some());
                if in_progress_empty {
                    (cache.get(&key).and_then(|entry| entry.spec.clone()), None)
                } else if has_graph {
                    let spec = cache.get(&key).and_then(|entry| entry.spec.clone());
                    let previous = cache
                        .entries
                        .get_mut(&key)
                        .and_then(|entry| entry.graph.take());
                    let _ = cache.invalidate_for_reflow(&key);
                    (spec, previous)
                } else if cache.get(&key).is_some() {
                    (cache.get(&key).and_then(|entry| entry.spec.clone()), None)
                } else {
                    cache.insert_in_progress(key.clone(), None);
                    (None, None)
                }
            };
            match rebuild(key.clone(), spec) {
                Ok(Some(graph)) => {
                    let impossible_union = graph.impossible_union;
                    cache.borrow_mut().store_finished(
                        key,
                        graph.return_binding.clone(),
                        Some(graph),
                        impossible_union,
                    );
                }
                Ok(None) => {
                    cache.borrow_mut().mark_failed(&key);
                }
                Err(error) => {
                    if let Some(previous) = previous {
                        let impossible_union = previous.impossible_union;
                        cache.borrow_mut().store_finished(
                            key,
                            previous.return_binding.clone(),
                            Some(previous),
                            impossible_union,
                        );
                    }
                    return Err(error);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(fn_id: u64, leaf: &str) -> BindingCacheKey {
        BindingCacheKey {
            fn_id,
            leaf: leaf.to_string(),
            bindings: BindingKey::all_one(),
        }
    }

    #[test]
    fn schedulependingblock_earliest_generation_first() {
        let cache = std::cell::RefCell::new(BindingGraphCache::new());
        let a = key(1, "a");
        let b = key(2, "b");
        let c = key(3, "c");
        cache.borrow_mut().insert_in_progress(a.clone(), None);
        cache.borrow_mut().insert_in_progress(b.clone(), None);
        cache.borrow_mut().enqueue_pending(a.clone());
        cache.borrow_mut().enqueue_pending(b.clone());
        let order = std::cell::RefCell::new(Vec::new());
        drain_binding_worklist(&cache, |key, _| {
            order.borrow_mut().push(key.leaf.clone());
            Ok::<_, ()>(Some(FunctionGraph::new(key.leaf.clone())))
        })
        .expect("drain generation 0");
        assert_eq!(
            *order.borrow(),
            vec!["b", "a"],
            "popitem LIFO within a generation"
        );

        cache.borrow_mut().enqueue_pending(a.clone());
        cache.borrow_mut().enqueue_pending(b.clone());
        drain_binding_worklist(&cache, |key, _| {
            let mut order = order.borrow_mut();
            order.push(key.leaf.clone());
            if order.len() == 3 {
                cache.borrow_mut().insert_in_progress(c.clone(), None);
                cache.borrow_mut().enqueue_pending(c.clone());
            }
            Ok::<_, ()>(Some(FunctionGraph::new(key.leaf.clone())))
        })
        .expect("drain generation 1");
        assert_eq!(
            *order.borrow(),
            vec!["b", "a", "b", "a", "c"],
            "a level finishes before an earlier level refilled meanwhile"
        );
    }

    #[test]
    fn mark_failed_keeps_entry_and_requeues_notify() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "callee");
        let caller = key(2, "caller");
        cache.insert_in_progress(callee.clone(), None);
        cache.register_notify(&callee, NotifySite::Local(caller.clone()));
        cache.mark_failed(&callee);
        assert!(cache.is_failed(&callee));
        assert!(cache.get(&callee).is_some());
        assert!(cache.get(&callee).and_then(|e| e.graph.as_ref()).is_none());
        assert_eq!(cache.pop_pending_generation(0), Some(caller));
    }

    fn input_graph(
        params: Vec<(crate::model::ValueType, Option<crate::model::InputParam>)>,
    ) -> FunctionGraph {
        let mut graph = FunctionGraph::new("g");
        let start = graph.startblock;
        let mut inputargs = Vec::new();
        for (i, (ty, param)) in params.into_iter().enumerate() {
            let var = graph.alloc_value_var();
            inputargs.push(var.clone());
            graph
                .block_mut(start)
                .operations
                .push(crate::model::SpaceOperation {
                    result: Some(var),
                    kind: crate::model::OpKind::Input {
                        name: format!("a{i}"),
                        ty,
                        class_root: None,
                        param,
                    },
                });
        }
        graph.block_mut(start).inputargs = inputargs;
        graph
    }

    fn input_types(graph: &FunctionGraph) -> Vec<(crate::model::ValueType, Option<String>)> {
        graph
            .block(graph.startblock)
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                crate::model::OpKind::Input { ty, class_root, .. } => {
                    Some((ty.clone(), class_root.clone()))
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn apply_binding_key_rewrites_whole_after_slice_inputs() {
        let dict = FieldInteriorDictKey {
            owner_id: None,
            owner_fallback: "Obj".to_string(),
            owner_def_id: None,
            owner_generics: empty_generic_args(),
            field_name: "f".to_string(),
            field_ty: "Int".to_string(),
            container: false,
        };
        let key = BindingKey::from_params([ParamBinding::One, ParamBinding::FieldInterior(dict)]);
        let mut graph = input_graph(vec![
            (
                crate::model::ValueType::Unsigned,
                Some(crate::model::InputParam::Data(1)),
            ),
            (
                crate::model::ValueType::Int,
                Some(crate::model::InputParam::Length(1)),
            ),
            (
                crate::model::ValueType::Int,
                Some(crate::model::InputParam::Whole(2)),
            ),
        ]);
        apply_binding_key_to_graph_inputs(&mut graph, &key);
        assert_eq!(
            input_types(&graph),
            vec![
                (crate::model::ValueType::Unsigned, None),
                (crate::model::ValueType::Int, None),
                (
                    crate::model::ValueType::Ref(Some("Obj".to_string())),
                    Some("Obj".to_string())
                ),
            ]
        );
    }

    #[test]
    fn apply_binding_key_rewrites_scalar_address_input_to_address_word() {
        let key = BindingKey::from_params([ParamBinding::ScalarAddress(ScalarAddressKind::Raw)]);
        let mut graph = input_graph(vec![(
            crate::model::ValueType::Float,
            Some(crate::model::InputParam::Whole(1)),
        )]);
        apply_binding_key_to_graph_inputs(&mut graph, &key);
        let (word_ty, word_cr) = scalar_address_word_type(crate::model::ValueType::Float, None);
        assert_eq!(input_types(&graph), vec![(word_ty, word_cr)]);
    }

    #[test]
    fn apply_binding_key_to_call_target_postfixes_segments_and_resolved_path() {
        let key = BindingKey::from_params([ParamBinding::ScalarAddress(ScalarAddressKind::Raw)]);
        let postfix = binding_leaf_postfix(&key);
        let mut target = CallTarget::FunctionPath {
            segments: vec!["mod".into(), "contains".into()],
            resolved_path: Some(crate::parse::CallPath::from_segments([
                "mod".to_string(),
                "contains".to_string(),
            ])),
            fun_decl_id: None,
            specialization: crate::parse::GraphSpecialization::Regular,
            generic_rust_args: Vec::new(),
            is_closure_body: false,
        };
        apply_binding_key_to_call_target(&mut target, &key);
        let CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } = &target
        else {
            panic!("FunctionPath");
        };
        let expected = format!("contains{postfix}");
        let leaf = segments.last().expect("contains leaf");
        assert_eq!(leaf.as_str(), expected.as_str());
        assert_eq!(
            leaf.match_indices(&postfix).count(),
            1,
            "Call leaf carries the postfix once; {leaf}"
        );
        assert_eq!(
            resolved_path
                .as_ref()
                .and_then(|p| p.segments.last())
                .map(String::as_str),
            Some(expected.as_str()),
            "resolved_path names the same BindingKey graph"
        );
    }

    #[test]
    fn should_reflow_caller_after_pop_generation() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "id");
        let caller = key(2, "use_id");
        cache.insert_in_progress(callee.clone(), None);
        cache.register_notify(
            &callee,
            NotifySite::Foreign {
                crate_id: 1,
                key: caller.clone(),
            },
        );
        assert!(
            cache.take_foreign_pending().is_empty(),
            "in_progress has not finished; recursivecall waits on notify"
        );
        cache.store_finished(
            callee.clone(),
            GraphReturnBinding::ScalarAddressRaw,
            Some(FunctionGraph::new("id")),
            false,
        );
        assert_eq!(
            cache.take_foreign_pending(),
            vec![(1, caller.clone())],
            "store_finished changed the return binding"
        );
        cache.store_finished(
            callee,
            GraphReturnBinding::ScalarAddressRaw,
            Some(FunctionGraph::new("id")),
            false,
        );
        assert!(
            cache.take_foreign_pending().is_empty(),
            "same binding does not reflow"
        );
    }

    #[test]
    fn foreign_caller_key_equal_to_local_entry_goes_to_foreign_pending() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "id");
        let shared = key(2, "caller");
        cache.insert_in_progress(callee.clone(), None);
        cache.insert_in_progress(shared.clone(), None);
        cache.register_notify(
            &callee,
            NotifySite::Foreign {
                crate_id: 3,
                key: shared.clone(),
            },
        );
        cache.store_finished(
            callee,
            GraphReturnBinding::ScalarAddressRaw,
            Some(FunctionGraph::new("id")),
            false,
        );
        assert_eq!(cache.take_foreign_pending(), vec![(3, shared)]);
        assert!(
            !cache.has_pending(),
            "foreign waiter is not a local addpendingblock"
        );
    }

    #[test]
    fn foreign_pending_crate_id_is_registration_id() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "id");
        let caller = key(2, "use_id");
        cache.insert_in_progress(callee.clone(), None);
        cache.register_notify(
            &callee,
            NotifySite::Foreign {
                crate_id: 2,
                key: caller.clone(),
            },
        );
        cache.store_finished(
            callee,
            GraphReturnBinding::ScalarAddressRaw,
            Some(FunctionGraph::new("id")),
            false,
        );
        assert_eq!(cache.take_foreign_pending(), vec![(2, caller)]);
    }

    #[test]
    fn drain_marks_failed_when_reflow_rebuild_fails() {
        let cache = std::cell::RefCell::new(BindingGraphCache::new());
        let root = key(1, "root");
        let caller = key(2, "caller");
        let kept = FunctionGraph::new("kept");
        cache.borrow_mut().store_finished(
            root.clone(),
            kept.return_binding.clone(),
            Some(kept),
            false,
        );
        cache
            .borrow_mut()
            .register_notify(&root, NotifySite::Local(caller.clone()));
        cache.borrow_mut().enqueue_pending(root.clone());
        drain_binding_worklist(&cache, |k, _| {
            if k.fn_id == 1 {
                Ok::<_, ()>(None)
            } else {
                Ok(Some(FunctionGraph::new("caller")))
            }
        })
        .expect("drain");
        assert!(
            cache
                .borrow()
                .get(&root)
                .and_then(|e| e.graph.as_ref())
                .is_none(),
            "failed rebuild is no graph"
        );
        assert!(cache.borrow().is_failed(&root));
        assert!(
            cache
                .borrow()
                .get(&caller)
                .and_then(|e| e.graph.as_ref())
                .is_some(),
            "notify callers re-lower on the residual path"
        );
    }

    #[test]
    fn drain_marks_failed_rebuild_and_reflows_notify() {
        let cache = std::cell::RefCell::new(BindingGraphCache::new());
        let callee = key(1, "callee");
        let caller = key(2, "caller");
        cache.borrow_mut().insert_in_progress(callee.clone(), None);
        cache
            .borrow_mut()
            .register_notify(&callee, NotifySite::Local(caller.clone()));
        cache.borrow_mut().enqueue_pending(callee.clone());
        drain_binding_worklist(&cache, |k, _| {
            if k.fn_id == 1 {
                Ok::<_, ()>(None)
            } else {
                Ok(Some(FunctionGraph::new("caller")))
            }
        })
        .expect("drain");
        assert!(cache.borrow().is_failed(&callee));
        assert!(
            cache
                .borrow()
                .get(&callee)
                .and_then(|e| e.graph.as_ref())
                .is_none()
        );
        assert!(
            cache
                .borrow()
                .get(&caller)
                .and_then(|e| e.graph.as_ref())
                .is_some()
        );
    }

    #[test]
    fn drain_propagates_non_lowering_error() {
        let cache = std::cell::RefCell::new(BindingGraphCache::new());
        let callee = key(1, "callee");
        cache.borrow_mut().insert_in_progress(callee.clone(), None);
        cache.borrow_mut().enqueue_pending(callee);
        let err = drain_binding_worklist(&cache, |_, _| Err("fatal"));
        assert_eq!(err, Err("fatal"));
    }

    #[test]
    fn impossible_to_one_skips_caller_without_impossible_union() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "callee");
        let caller = key(2, "caller");
        cache.insert_in_progress(caller.clone(), None);
        cache.store_finished(
            caller.clone(),
            GraphReturnBinding::One,
            Some(FunctionGraph::new("caller")),
            false,
        );
        cache.insert_in_progress(callee.clone(), None);
        cache.register_notify(&callee, NotifySite::Local(caller));
        cache.store_finished(callee, GraphReturnBinding::One, None, false);
        assert!(!cache.has_pending());
    }

    #[test]
    fn impossible_to_one_reflows_caller_with_impossible_union() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "callee");
        let caller = key(2, "caller");
        cache.insert_in_progress(caller.clone(), None);
        cache.store_finished(
            caller.clone(),
            GraphReturnBinding::One,
            Some(FunctionGraph::new("caller")),
            true,
        );
        cache.insert_in_progress(callee.clone(), None);
        cache.register_notify(&callee, NotifySite::Local(caller.clone()));
        cache.store_finished(callee, GraphReturnBinding::One, None, false);
        assert!(cache.has_pending());
        assert_eq!(cache.pop_pending_generation(0), Some(caller));
    }

    #[test]
    fn impossible_to_one_reflows_caller_returning_impossible() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "callee");
        let caller = key(2, "caller");
        cache.insert_in_progress(caller.clone(), None);
        cache.store_finished(
            caller.clone(),
            GraphReturnBinding::Impossible,
            Some(FunctionGraph::new("caller")),
            false,
        );
        cache.insert_in_progress(callee.clone(), None);
        cache.register_notify(&callee, NotifySite::Local(caller.clone()));
        cache.store_finished(callee, GraphReturnBinding::One, None, false);
        assert!(cache.has_pending());
        assert_eq!(cache.pop_pending_generation(0), Some(caller));
    }

    #[test]
    fn impossible_to_scalar_address_reflows_every_caller() {
        let mut cache = BindingGraphCache::new();
        let callee = key(1, "callee");
        let caller = key(2, "caller");
        cache.insert_in_progress(caller.clone(), None);
        cache.store_finished(
            caller.clone(),
            GraphReturnBinding::One,
            Some(FunctionGraph::new("caller")),
            false,
        );
        cache.insert_in_progress(callee.clone(), None);
        cache.register_notify(&callee, NotifySite::Local(caller.clone()));
        cache.store_finished(callee, GraphReturnBinding::ScalarAddressRaw, None, false);
        assert!(cache.has_pending());
        assert_eq!(cache.pop_pending_generation(0), Some(caller));
    }
}
