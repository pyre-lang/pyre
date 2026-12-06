//! Per-parameter Repr instantiation key (`bindinputargs` / `bindingrepr`).
//!
//! `FunctionDesc.cachedgraph` keys one graph per specializer key. A look-inside
//! call's argument Reprs (`InteriorPtrRepr.__dict__` / `ScalarAddressKind` /
//! `One`) are that key, beside the type/trait leaf. Lives next to `clause_spec`
//! so `SpecRequest` can name it without importing `front::mir`.

use std::hash::{Hash, Hasher};

use crate::model::{FunctionGraph, GraphReturnBinding};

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
pub(crate) fn apply_binding_key_to_graph_inputs(graph: &mut FunctionGraph, key: &BindingKey) {
    if key.is_all_one() {
        return;
    }
    let start = graph.startblock;
    let inputargs = graph.block(start).inputargs.clone();
    for (i, param) in key.params().iter().enumerate() {
        let ParamBinding::FieldInterior(dict_key) = param else {
            continue;
        };
        let Some(var) = inputargs.get(i) else {
            continue;
        };
        let class_root = dict_key.owner_fallback.clone();
        for op in &mut graph.block_mut(start).operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            if let crate::model::OpKind::Input {
                ty, class_root: cr, ..
            } = &mut op.kind
            {
                *ty = crate::model::ValueType::Ref(Some(class_root.clone()));
                *cr = Some(class_root.clone());
            }
        }
    }
}

/// Append the BindingKey postfix to the last Call-target segment.
pub(crate) fn apply_binding_leaf_postfix(segments: &mut Vec<String>, key: &BindingKey) {
    let postfix = binding_leaf_postfix(key);
    if postfix.is_empty() {
        return;
    }
    if let Some(last) = segments.last_mut() {
        last.push_str(&postfix);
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
        }
    }
    postfix
}

fn sanitize_leaf_token(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect()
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

/// One `FunctionDesc._cache` entry (`cachedgraph` + `recursivecall`).
pub(crate) struct BindingCacheEntry {
    /// The lowered graph until a consumer takes it ([`BindingGraphCache::take_finished_graph`]).
    pub graph: Option<FunctionGraph>,
    pub return_binding: GraphReturnBinding,
    pub in_progress: bool,
    /// Callers that read this return binding (`RPythonAnnotator.notify`).
    pub notify: Vec<(u64, BindingKey)>,
}

/// `FunctionDesc.cachedgraph` keyed by `(fn_id, BindingKey)`, plus the
/// annotator pending worklist (`addpendingblock` / `genpendingblocks`).
#[derive(Default)]
pub(crate) struct BindingGraphCache {
    entries: std::collections::HashMap<(u64, BindingKey), BindingCacheEntry>,
    pending: Vec<(u64, BindingKey)>,
}

impl BindingGraphCache {
    pub(crate) fn new() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
            pending: Vec::new(),
        }
    }

    pub(crate) fn get(&self, fn_id: u64, bindings: &BindingKey) -> Option<&BindingCacheEntry> {
        self.entries.get(&(fn_id, bindings.clone()))
    }

    pub(crate) fn insert_in_progress(&mut self, fn_id: u64, bindings: BindingKey) {
        self.entries.insert(
            (fn_id, bindings),
            BindingCacheEntry {
                graph: None,
                return_binding: GraphReturnBinding::Impossible,
                in_progress: true,
                notify: Vec::new(),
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
    pub(crate) fn take_finished_graph(
        &mut self,
        fn_id: u64,
        bindings: &BindingKey,
    ) -> Option<FunctionGraph> {
        self.entries
            .get_mut(&(fn_id, bindings.clone()))
            .filter(|entry| !entry.in_progress)
            .and_then(|entry| entry.graph.take())
    }

    /// True when `(fn_id, bindings)` has a finished return binding, whether
    /// or not its graph is still held.
    pub(crate) fn is_finished(&self, fn_id: u64, bindings: &BindingKey) -> bool {
        self.entries
            .get(&(fn_id, bindings.clone()))
            .is_some_and(|entry| !entry.in_progress)
    }

    /// `RPythonAnnotator.notify`: every call that read this return
    /// binding, including a finished hit (`recursivecall` always records
    /// `whence`).
    pub(crate) fn register_notify(
        &mut self,
        fn_id: u64,
        bindings: &BindingKey,
        caller: (u64, BindingKey),
    ) {
        let Some(entry) = self.entries.get_mut(&(fn_id, bindings.clone())) else {
            return;
        };
        if !entry.notify.iter().any(|seen| seen == &caller) {
            entry.notify.push(caller);
        }
    }

    /// `addpendingblock` / `schedulependingblock`.
    pub(crate) fn enqueue_pending(&mut self, fn_id: u64, bindings: BindingKey) {
        if !self
            .pending
            .iter()
            .any(|(id, key)| *id == fn_id && key == &bindings)
        {
            self.pending.push((fn_id, bindings));
        }
    }

    pub(crate) fn take_pending(&mut self) -> Option<(u64, BindingKey)> {
        self.pending.pop()
    }

    pub(crate) fn remove_pending(&mut self, fn_id: u64, bindings: &BindingKey) {
        self.pending
            .retain(|(id, key)| *id != fn_id || key != bindings);
    }

    /// Drop a failed in-progress entry so a later site is a miss.
    pub(crate) fn abandon(&mut self, fn_id: u64, bindings: &BindingKey) {
        self.entries.remove(&(fn_id, bindings.clone()));
        self.remove_pending(fn_id, bindings);
    }

    /// Clear a finished entry and mark it in-progress for whole-graph re-lower
    /// (`reflowfromposition`). Keeps `return_binding` (the current
    /// annotation) and `notify`. False when the entry is still on the
    /// stack: the caller re-queues it (`reflowpendingblock`).
    pub(crate) fn invalidate_for_reflow(&mut self, fn_id: u64, bindings: &BindingKey) -> bool {
        match self.entries.get_mut(&(fn_id, bindings.clone())) {
            Some(entry) if entry.in_progress => false,
            Some(entry) => {
                entry.graph = None;
                entry.in_progress = true;
                true
            }
            None => {
                self.insert_in_progress(fn_id, bindings.clone());
                true
            }
        }
    }

    /// Store a finished graph. Keep `notify`. When the return binding
    /// changed, enqueue notified callers for iterative reflow.
    pub(crate) fn store_finished(
        &mut self,
        fn_id: u64,
        bindings: BindingKey,
        return_binding: GraphReturnBinding,
        graph: Option<FunctionGraph>,
    ) -> GraphReturnBinding {
        let (changed, notify) =
            if let Some(entry) = self.entries.get_mut(&(fn_id, bindings.clone())) {
                let changed = entry.return_binding != return_binding;
                entry.graph = graph;
                entry.return_binding = return_binding.clone();
                entry.in_progress = false;
                (changed, entry.notify.clone())
            } else {
                self.entries.insert(
                    (fn_id, bindings.clone()),
                    BindingCacheEntry {
                        return_binding: return_binding.clone(),
                        graph,
                        in_progress: false,
                        notify: Vec::new(),
                    },
                );
                (return_binding != GraphReturnBinding::Impossible, Vec::new())
            };
        self.remove_pending(fn_id, &bindings);
        if changed {
            for (caller_id, caller_key) in notify {
                self.enqueue_pending(caller_id, caller_key);
            }
        }
        return_binding
    }

    #[cfg(test)]
    pub(crate) fn graphs_for_fn(&self, fn_id: u64) -> Vec<&FunctionGraph> {
        let mut graphs: Vec<&FunctionGraph> = self
            .entries
            .iter()
            .filter_map(|((id, _), entry)| (*id == fn_id).then_some(entry.graph.as_ref()).flatten())
            .collect();
        graphs.sort_by_key(|g| g.name.as_str());
        graphs
    }
}

/// Drain the annotator worklist (`complete_pending_blocks`). `processblock`
/// is not called recursively: a miss only enqueues, and a changed return
/// binding re-queues notify callers (`reflowfromposition`). An in-progress
/// entry is the current `processblock`; `invalidate_for_reflow` leaves it
/// and the notify enqueue runs after it finishes (`reflowpendingblock`).
pub(crate) fn drain_binding_worklist<E>(
    cache: &std::cell::RefCell<BindingGraphCache>,
    mut rebuild: impl FnMut(u64, BindingKey) -> Result<FunctionGraph, E>,
) -> Result<(), E> {
    loop {
        let Some((fn_id, bindings)) = cache.borrow_mut().take_pending() else {
            return Ok(());
        };
        {
            let mut cache = cache.borrow_mut();
            match cache.get(fn_id, &bindings) {
                Some(entry) if entry.in_progress && entry.graph.is_none() => {}
                Some(entry) if entry.graph.is_some() => {
                    let _ = cache.invalidate_for_reflow(fn_id, &bindings);
                }
                _ => {
                    if cache.get(fn_id, &bindings).is_none() {
                        cache.insert_in_progress(fn_id, bindings.clone());
                    }
                }
            }
        }
        let graph = match rebuild(fn_id, bindings.clone()) {
            Ok(graph) => graph,
            Err(_) => {
                // `find_all_graphs`: a processblock that does not
                // produce a graph is residual. The caller already
                // holds `s_ImpossibleValue` (`recursivecall`) and is
                // not aborted (`complete_pending_blocks`).
                cache.borrow_mut().abandon(fn_id, &bindings);
                continue;
            }
        };
        cache.borrow_mut().store_finished(
            fn_id,
            bindings,
            graph.return_binding.clone(),
            Some(graph),
        );
    }
}
