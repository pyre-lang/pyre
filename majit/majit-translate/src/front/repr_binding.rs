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

    /// Field-only `InteriorPtrRepr` instantiation (`specialize_argtype` of
    /// a parentptrtype argument). ScalarAddress-only keys keep today's
    /// harvest leaf and `dest_scalar_address_kind`.
    pub(crate) fn has_field_interior(&self) -> bool {
        self.params
            .iter()
            .any(|p| matches!(p, ParamBinding::FieldInterior(_)))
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
    pub graph: Option<FunctionGraph>,
    pub return_binding: GraphReturnBinding,
    pub in_progress: bool,
}

/// `FunctionDesc.cachedgraph` keyed by `(fn_id, BindingKey)`.
#[derive(Default)]
pub(crate) struct BindingGraphCache {
    entries: std::collections::HashMap<(u64, BindingKey), BindingCacheEntry>,
}

impl BindingGraphCache {
    pub(crate) fn new() -> Self {
        Self {
            entries: std::collections::HashMap::new(),
        }
    }

    pub(crate) fn get_mut(
        &mut self,
        fn_id: u64,
        bindings: &BindingKey,
    ) -> Option<&mut BindingCacheEntry> {
        self.entries.get_mut(&(fn_id, bindings.clone()))
    }

    pub(crate) fn insert_in_progress(&mut self, fn_id: u64, bindings: BindingKey) {
        self.entries.insert(
            (fn_id, bindings),
            BindingCacheEntry {
                graph: None,
                return_binding: GraphReturnBinding::One,
                in_progress: true,
            },
        );
    }

    pub(crate) fn finished_graph(
        &self,
        fn_id: u64,
        bindings: &BindingKey,
    ) -> Option<FunctionGraph> {
        self.entries
            .get(&(fn_id, bindings.clone()))
            .and_then(|entry| entry.graph.clone())
    }

    pub(crate) fn store_finished(
        &mut self,
        fn_id: u64,
        bindings: BindingKey,
        graph: FunctionGraph,
    ) -> GraphReturnBinding {
        let return_binding = graph.return_binding.clone();
        if let Some(entry) = self.entries.get_mut(&(fn_id, bindings.clone())) {
            entry.graph = Some(graph);
            entry.return_binding = return_binding.clone();
            entry.in_progress = false;
        } else {
            self.entries.insert(
                (fn_id, bindings),
                BindingCacheEntry {
                    return_binding: return_binding.clone(),
                    graph: Some(graph),
                    in_progress: false,
                },
            );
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
