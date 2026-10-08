//! One graph per concrete generic instantiation.
//!
//! `rpython/annotator/specialize.py` `specialize_argtype` /
//! `default_specialize` and `description.py` `FunctionDesc.cachedgraph`
//! build a distinct flow graph for each instantiation, named
//! `func__<key>`. Charon extracts with `monomorphize: false`, so a
//! generic body arrives once and its `CallKind::Trait` obligations are
//! `Clause` refs. A call whose `generics.trait_refs` are already
//! `TraitImpl` ids supplies the binding: the copy substitutes each
//! depth-0 `Clause` with that ref, and a `ParentClause` of a resolved
//! impl instantiates that impl's `implied_trait_refs` with the parent
//! `TraitImpl`'s generic arguments (`specialize_argtype`). Each concrete
//! instantiation is its own graph (`FunctionDesc.cachedgraph`),
//! including a look-inside generic whose body names no `Clause`.
//! The unspecialized body is left unchanged.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};

use crate::front::repr_binding::{
    BindingCacheKey, BindingGraphCache, BindingKey, FieldInteriorDictKey, ParamBinding,
    SpecIdentity,
};
use crate::model::GraphReturnBinding;
use majit_charon_reader::ullbc::{
    NameSeg, Signature, TyRef, TypeDecl, TypeDeclKind, duplicate_return,
};
use majit_charon_reader::{FunDecl, Llbc, Unstructured};
use serde::Deserialize;
use serde_json::Value;

/// One specialized copy waiting to be lowered.
#[derive(Clone)]
pub(crate) struct SpecRequest {
    pub fn_id: u64,
    /// `FunDecl.item_meta.name_path()` of the generic. A call in another
    /// crate's LLBC may name an opaque `fn_id`; the body is the FunDecl
    /// under this path that carries `Unstructured`.
    pub fn_path: String,
    /// Last path segment. Carries the full instantiation key because a
    /// jitcode name keeps only that segment.
    pub leaf: String,
    pub trait_refs: Vec<Value>,
    /// `generics.types` of the call. Depth-0 `TypeVar`s are already rejected.
    pub types: Vec<Value>,
    /// `generics.const_generics` of the call.
    pub const_generics: Vec<Value>,
    /// Startblock Repr instantiation (`bindinputargs` / `bindingrepr`).
    /// All-`One` is today's harvest graph.
    pub bindings: BindingKey,
}

/// Instantiations reached from concrete call sites. The set is the
/// per-function cache: a key is recorded once, when that function's
/// instantiation is first seen.
pub(crate) struct SpecQueue {
    pending: VecDeque<SpecRequest>,
    /// Per-function instantiation cache (`FunctionDesc.cachedgraph`).
    /// Keyed by `(fn_id, leaf, BindingKey)`: one FunctionDesc owns one
    /// `_cache`, so two functions never share a slot. A second request
    /// for the same triple is the same instantiation; a different
    /// `fn_id` with the same leaf is another desc and is enqueued.
    seen: HashMap<(u64, String, BindingKey), SpecRequest>,
}

impl SpecQueue {
    pub(crate) fn new() -> Self {
        Self {
            pending: VecDeque::new(),
            seen: HashMap::new(),
        }
    }

    pub(crate) fn enqueue(&mut self, req: SpecRequest) -> bool {
        // `FunctionDesc.cachedgraph` keys one graph per specializer key
        // inside one desc. The leaf is that key's name; `fn_id` is the
        // desc. Same pair is the same instantiation even when JSON spells
        // a type through a different dedup id.
        let key = (req.fn_id, req.leaf.clone(), req.bindings.clone());
        if self.seen.contains_key(&key) {
            return false;
        }
        self.seen.insert(key, req.clone());
        self.pending.push_back(req);
        true
    }

    pub(crate) fn pop(&mut self) -> Option<SpecRequest> {
        self.pending.pop_front()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }
}

/// One loaded artefact the cross-crate spec walk can name.
///
/// `bookkeeper.py` `Bookkeeper.getdesc` keys a descriptor by the function
/// object. Charon splits that object across artefacts: the defining crate
/// carries the `Unstructured` body, a caller crate carries an `Opaque`
/// import of the same `name_path`. The view is that object's defining
/// crate: its LLBC tables, and the `SpecQueue` (`FunctionDesc.cachedgraph`)
/// that crate owns.
pub(crate) struct CrateView<'a> {
    /// Index in the uncompacted `CrossCrateSpec::crates` Vec (`register`).
    pub id: usize,
    pub llbc: &'a Llbc,
    pub spec: &'a RefCell<SpecQueue>,
    /// `FunctionDesc.cachedgraph` of this artefact (`CrateLoweringState.binding_graphs`).
    pub binding_graphs: &'a RefCell<BindingGraphCache>,
    /// Harvested `dont_look_inside` keys of this artefact (`CrateLoweringState`).
    /// `JitPolicy.look_inside_graph` reads `_jit_look_inside_` off the
    /// defining funcobj; the Opaque import does not carry that marker.
    pub dont_look_inside: &'a HashSet<String>,
}

/// The loaded artefacts of one program. `GraphBodyProvider` implements
/// this; the `lower_all` path leaves it unset so an Opaque import stays
/// unspecialized, as it did before.
pub(crate) trait CrossCrateLookup {
    fn with_crates(&self, f: &mut dyn FnMut(&[CrateView<'_>]));
}

/// The unique local `Unstructured` FunDecl whose `name_path` is `path`.
/// `None` when no crate carries it, or more than one does: binding the
/// wrong body is silent, a miss is not (`source_for_name_path`).
pub(crate) fn unique_local_unstructured<'a>(
    crates: &[CrateView<'a>],
    path: &str,
) -> Option<(usize, &'a FunDecl)> {
    let mut found = None;
    for (i, krate) in crates.iter().enumerate() {
        for fd in krate.llbc.fun_decls_named(path) {
            if !fd.item_meta.is_local {
                continue;
            }
            if !decl_has_unstructured_body(fd) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some((i, fd));
        }
    }
    found
}

/// Rewrite call-site generic arguments so their Deduplicated / TraitImpl /
/// ADT ids index `to`'s tables. `from` is the caller crate that spelled
/// the arguments. A type or impl with no counterpart in `to` is resolved
/// through the crate that defines that item; a substitution that still
/// cannot be expressed in `to` is `Err`.
pub(crate) fn remap_generics_to_llbc(
    from: &Llbc,
    to: &Llbc,
    crates: &[CrateView<'_>],
    trait_refs: &[Value],
    types: &[Value],
    const_generics: &[Value],
) -> Result<(Vec<Value>, Vec<Value>, Vec<Value>), &'static str> {
    let mut trait_refs = trait_refs.to_vec();
    let mut types = types.to_vec();
    let mut const_generics = const_generics.to_vec();
    for tref in &mut trait_refs {
        remap_value(tref, from, to, crates, Space::TraitRef, 0)?;
    }
    for ty in &mut types {
        remap_value(ty, from, to, crates, Space::Ty, 0)?;
    }
    for cg in &mut const_generics {
        remap_value(cg, from, to, crates, Space::Const, 0)?;
    }
    Ok((trait_refs, types, const_generics))
}

/// Remap a BindingKey's crate-local type ids into `to`'s LLBC namespace
/// (`InteriorPtrRepr` parent type, the same remap generic args use).
pub(crate) fn remap_binding_key_to_llbc(
    from: &Llbc,
    to: &Llbc,
    crates: &[CrateView<'_>],
    key: &BindingKey,
) -> Result<BindingKey, &'static str> {
    let mut params = Vec::with_capacity(key.params().len());
    for param in key.params() {
        params.push(match param {
            ParamBinding::FieldInterior(dict_key) => {
                ParamBinding::FieldInterior(remap_field_interior_key(from, to, crates, dict_key)?)
            }
            other => other.clone(),
        });
    }
    Ok(BindingKey::from_params(params))
}

/// Remap `binding(getreturnvar())` type ids from `from` into `to`
/// (`InteriorPtrRepr` parent). Address-word bindings have no ids.
pub(crate) fn remap_return_binding_to_llbc(
    from: &Llbc,
    to: &Llbc,
    crates: &[CrateView<'_>],
    binding: GraphReturnBinding,
) -> Result<GraphReturnBinding, &'static str> {
    match binding {
        GraphReturnBinding::FieldInterior(key) => Ok(GraphReturnBinding::FieldInterior(
            remap_field_interior_key(from, to, crates, &key)?,
        )),
        other => Ok(other),
    }
}

fn remap_field_interior_key(
    from: &Llbc,
    to: &Llbc,
    crates: &[CrateView<'_>],
    key: &FieldInteriorDictKey,
) -> Result<FieldInteriorDictKey, &'static str> {
    let mut key = key.clone();
    if let Some(id) = key.owner_def_id {
        let td = from.type_by_id(id).ok_or("remap-fi-src")?;
        let path = td.item_meta.name_path();
        let dest = unique_type_decl(to, &path).ok_or("remap-fi-no-dest")?;
        key.owner_def_id = Some(dest.def_id);
    }
    if let Some(types) = key
        .owner_generics
        .get_mut("types")
        .and_then(Value::as_array_mut)
    {
        for ty in types {
            remap_value(ty, from, to, crates, Space::Ty, 0)?;
        }
    }
    if let Some(trait_refs) = key
        .owner_generics
        .get_mut("trait_refs")
        .and_then(Value::as_array_mut)
    {
        for tref in trait_refs {
            remap_value(tref, from, to, crates, Space::TraitRef, 0)?;
        }
    }
    if let Some(const_generics) = key
        .owner_generics
        .get_mut("const_generics")
        .and_then(Value::as_array_mut)
    {
        for cg in const_generics {
            remap_value(cg, from, to, crates, Space::Const, 0)?;
        }
    }
    Ok(key)
}

fn remap_value(
    v: &mut Value,
    from: &Llbc,
    to: &Llbc,
    crates: &[CrateView<'_>],
    space: Space,
    depth: usize,
) -> Result<(), &'static str> {
    if depth > 32 {
        return Err("remap-depth");
    }
    if let Some(body) = indirect_body(v, from, space) {
        *v = body;
        return remap_value(v, from, to, crates, space, depth + 1);
    }
    match v {
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                remap_value(item, from, to, crates, space.element(None, i), depth + 1)?;
            }
            Ok(())
        }
        Value::Object(_) => remap_object(v, from, to, crates, space, depth),
        _ => Ok(()),
    }
}

fn remap_object(
    v: &mut Value,
    from: &Llbc,
    to: &Llbc,
    crates: &[CrateView<'_>],
    space: Space,
    depth: usize,
) -> Result<(), &'static str> {
    if space == Space::Ty && v.get("Adt").is_some() {
        match remap_adt(from, to, crates, v.get("Adt").unwrap())? {
            AdtRemap::Keep => {}
            AdtRemap::Id(id) => {
                v["Adt"]["id"] = Value::from(id);
            }
            AdtRemap::Expand(ty) => {
                *v = ty;
                return remap_value(v, from, to, crates, Space::Ty, depth + 1);
            }
        }
    }
    if space == Space::TraitRef {
        if let Some(id) = v.pointer("/kind/TraitImpl/id").and_then(Value::as_u64) {
            let new_id = remap_trait_impl_id(from, to, id)?;
            if let Some(slot) = v
                .get_mut("kind")
                .and_then(Value::as_object_mut)
                .and_then(|kind| kind.get_mut("TraitImpl"))
                .and_then(Value::as_object_mut)
            {
                slot.insert("id".into(), Value::from(new_id));
            }
        }
        remap_trait_decl_ref_id(v, from, to)?;
    }
    let keys: Vec<String> = v
        .as_object()
        .map(|map| map.keys().cloned().collect())
        .unwrap_or_default();
    for key in keys {
        let item_space = space.field(&key);
        if let Some(item) = v.get_mut(&key) {
            remap_value(item, from, to, crates, item_space, depth + 1)?;
        }
    }
    Ok(())
}

enum AdtRemap {
    Keep,
    Id(u64),
    Expand(Value),
}

fn remap_adt(
    from: &Llbc,
    to: &Llbc,
    crates: &[CrateView<'_>],
    adt: &Value,
) -> Result<AdtRemap, &'static str> {
    let Some(obj) = adt.as_object() else {
        return Ok(AdtRemap::Keep);
    };
    match obj.get("builtin").and_then(Value::as_str) {
        None | Some("Box") => {}
        Some(_) => return Ok(AdtRemap::Keep),
    }
    let Some(id) = obj.get("id").and_then(Value::as_u64) else {
        return Ok(AdtRemap::Keep);
    };
    let Some(td) = from.type_by_id(id) else {
        return Err("remap-adt-missing-src");
    };
    let path = td.item_meta.name_path();
    if let Some(dest) = unique_type_decl(to, &path) {
        return Ok(AdtRemap::Id(dest.def_id));
    }
    let mut expand = None;
    for krate in crates {
        if std::ptr::eq(krate.llbc, to) {
            continue;
        }
        let Some(found) = unique_type_decl(krate.llbc, &path) else {
            continue;
        };
        match &found.kind {
            TypeDeclKind::Alias(body) => {
                if expand.is_some() {
                    return Err("remap-adt-ambiguous-alias");
                }
                expand = Some(body.get("aliased_ty").unwrap_or(body).clone());
            }
            _ => return Err("remap-adt-foreign-nominal"),
        }
    }
    match expand {
        Some(ty) => Ok(AdtRemap::Expand(ty)),
        None => Err("remap-adt-no-dest"),
    }
}

fn remap_trait_impl_id(from: &Llbc, to: &Llbc, id: u64) -> Result<u64, &'static str> {
    let Some(trait_path) = from.trait_impls_raw().get(id as usize).and_then(|row| {
        let trait_id = row.get("impl_trait")?.get("id")?.as_u64()?;
        Some(from.trait_by_id(trait_id)?.item_meta.name_path_str())
    }) else {
        return Err("remap-impl-src");
    };
    let Some(identity) = render_trait_impl(from, id) else {
        return Err("remap-impl-src");
    };
    unique_trait_impl(to, trait_path, &identity).ok_or("remap-impl-no-dest")
}

fn remap_trait_decl_ref_id(v: &mut Value, from: &Llbc, to: &Llbc) -> Result<(), &'static str> {
    let Some(decl) = v.get_mut("trait_decl_ref") else {
        return Ok(());
    };
    let inner = if decl.get("skip_binder").is_some() {
        decl.get_mut("skip_binder").unwrap()
    } else {
        decl
    };
    let Some(id) = inner.get("id").and_then(Value::as_u64) else {
        return Ok(());
    };
    let new_id = remap_trait_decl_id(from, to, id)?;
    if let Some(obj) = inner.as_object_mut() {
        obj.insert("id".into(), Value::from(new_id));
    }
    Ok(())
}

fn remap_trait_decl_id(from: &Llbc, to: &Llbc, id: u64) -> Result<u64, &'static str> {
    let Some(td) = from.trait_by_id(id) else {
        return Err("remap-trait-src");
    };
    let path = td.item_meta.name_path_str();
    unique_trait_decl(to, path)
        .map(|td| td.def_id)
        .ok_or("remap-trait-no-dest")
}

fn unique_type_decl<'a>(llbc: &'a Llbc, path: &str) -> Option<&'a TypeDecl> {
    let mut found = None;
    for td in llbc.type_decls_named(path) {
        if found.is_some() {
            return None;
        }
        found = Some(td);
    }
    found
}

fn unique_trait_decl<'a>(
    llbc: &'a Llbc,
    path: &str,
) -> Option<&'a majit_charon_reader::ullbc::TraitDecl> {
    let mut found = None;
    for td in llbc.trait_decls_named(path) {
        if found.is_some() {
            return None;
        }
        found = Some(td);
    }
    found
}

fn unique_trait_impl(llbc: &Llbc, trait_path: &str, identity: &str) -> Option<u64> {
    let mut found = None;
    for td in llbc.trait_decls_named(trait_path) {
        for (index, _) in llbc.trait_impl_rows_of(td.def_id) {
            let id = index as u64;
            let Some(rendered) = render_trait_impl(llbc, id) else {
                continue;
            };
            if rendered != identity {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(id);
        }
    }
    found
}

/// The declaration carries an `Unstructured` body in this LLBC, so there
/// is a graph to copy. An opaque declaration has none.
pub(crate) fn decl_has_unstructured_body(fd: &FunDecl) -> bool {
    fd.body.as_ref().is_some_and(|raw| {
        raw.get()
            .trim_start()
            .strip_prefix('{')
            .is_some_and(|rest| rest.trim_start().starts_with("\"Unstructured\""))
    })
}

/// The declaration has type parameters or trait clauses, so one shared
/// body is not one instantiation.
pub(crate) fn decl_is_generic(fd: &FunDecl) -> bool {
    let Some(generics) = fd.generics.as_ref() else {
        return false;
    };
    generics.has_types || generics.has_const_generics || !generics.trait_clauses.is_empty()
}

/// Last path segment of `fd` (`FunctionDesc` name / harvest leaf).
pub(crate) fn harvest_leaf(fd: &FunDecl) -> String {
    fd.item_meta
        .name_path_str()
        .rsplit("::")
        .next()
        .unwrap_or("fn")
        .to_string()
}

/// `FunctionDesc.cachedgraph` key for this desc, BindingKey, and call
/// generics. A generic uses `spec_leaf` plus the specialize args so two
/// instantiations never share (`cachedgraph` keyed by the whole
/// specialize key). A harvest all-One uses an empty leaf.
pub(crate) fn binding_cache_identity(
    fd: &FunDecl,
    llbc: &Llbc,
    bindings: BindingKey,
    generics: Option<&Value>,
) -> (BindingCacheKey, Option<SpecIdentity>) {
    if decl_is_generic(fd) {
        let harvest = harvest_leaf(fd);
        let empty = serde_json::json!({
            "regions": [],
            "types": [],
            "const_generics": [],
            "trait_refs": []
        });
        let g = generics.unwrap_or(&empty);
        let leaf = spec_leaf(&harvest, fd.def_id, g, llbc);
        let trait_refs = concrete_trait_refs_or_empty(g, llbc).unwrap_or_default();
        let (types, const_generics) =
            concrete_type_args(g, llbc).unwrap_or_else(|| generic_args_lists(g));
        let spec = SpecIdentity {
            leaf: leaf.clone(),
            trait_refs,
            types,
            const_generics,
        };
        (
            BindingCacheKey {
                fn_id: fd.def_id,
                leaf,
                bindings,
            },
            Some(spec),
        )
    } else if bindings.is_all_one() {
        (BindingCacheKey::harvest(fd.def_id, bindings), None)
    } else {
        (
            BindingCacheKey {
                fn_id: fd.def_id,
                leaf: harvest_leaf(fd),
                bindings,
            },
            None,
        )
    }
}

/// `generics.trait_refs` when every ref is closed ([`trait_ref_is_closed`]),
/// including an empty list. A `Clause`, an unresolved `ParentClause`, a
/// `Deduplicated` id with no `dedup_trait_body`, or a nested open ref is
/// `None` (`FunctionDesc.cachedgraph`). Used while lowering a spec copy,
/// where a callee may have no trait clauses.
pub(crate) fn concrete_trait_refs_or_empty(generics: &Value, llbc: &Llbc) -> Option<Vec<Value>> {
    let generics = peel_generic_args(generics);
    let refs = generics
        .get("trait_refs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if refs.iter().any(|tref| !trait_ref_is_closed(tref, llbc)) {
        return None;
    }
    Some(refs)
}

/// `{leaf}__spec_{readable}_{hash}`. `FunctionDesc.cachedgraph` names the
/// copy `name__valid_identifier(nameof(key))` from the key's names.
/// `readable` is those type-argument leaves; `hash` is FNV-1a of the
/// function path, trait refs, types and const generics, so the spelling
/// carries no extraction-local id.
pub(crate) fn spec_leaf(leaf: &str, fn_id: u64, generics: &Value, llbc: &Llbc) -> String {
    let generics = peel_generic_args(generics);
    let fn_name = llbc
        .fn_by_id(fn_id)
        .map(|fd| spec_fn_name(&fd.item_meta, llbc))
        .unwrap_or_else(|| leaf.to_string());
    let trait_refs = generics
        .get("trait_refs")
        .and_then(Value::as_array)
        .map(|refs| {
            refs.iter()
                .map(|tref| spec_trait_ref_name(tref, llbc))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let types = generics
        .get("types")
        .and_then(Value::as_array)
        .map(|types| {
            types
                .iter()
                .map(|ty| spec_type_name(ty, llbc, 0, false))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let const_generics = generics
        .get("const_generics")
        .and_then(Value::as_array)
        .map(|consts| {
            consts
                .iter()
                .map(|cg| spec_const_name(cg, llbc, 0))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let key = canon_key(&fn_name, &trait_refs, &types, &const_generics);
    let hash = fnv1a64(key.as_bytes());
    let readable = readable_type_leaves(&types);
    if readable.is_empty() {
        format!("{leaf}__spec_{hash:016x}")
    } else {
        format!("{leaf}__spec_{readable}_{hash:016x}")
    }
}

/// The leaf `spec_leaf` was given. A specialized graph is a copy of the
/// same function (`FunctionDesc.cachedgraph`), so a pass that recognizes a
/// callee by its leaf sees through the `__spec_` marker.
pub(crate) fn unspecialized_leaf(leaf: &str) -> &str {
    match leaf.find("__spec_") {
        Some(at) => &leaf[..at],
        None => leaf,
    }
}

/// Template ident of a specialized, residual-inst, or generic-args leaf.
///
/// `FunctionDesc.cachedgraph` names copies `leaf__spec_<hash>`;
/// `residual_generic_fun_segments` names them `leaf__inst_<types>`;
/// Charon may leave `leaf::<A, B>` / `leaf<A, B>` on the ident. HOST_ENV
/// and `registration_decline` key the declaration, so a pass that
/// recognizes a residual by its leaf sees through those spellings.
pub(crate) fn template_callable_leaf(leaf: &str) -> &str {
    let leaf = unspecialized_leaf(leaf);
    let leaf = match leaf.split_once("__inst_") {
        Some((stem, rest)) if !stem.is_empty() && !rest.is_empty() => stem,
        _ => leaf,
    };
    strip_generic_ident(leaf)
}

fn strip_generic_ident(leaf: &str) -> &str {
    let at = match leaf.find("::<") {
        Some(at) => at,
        None => match leaf.find('<') {
            Some(at) => at,
            None => return leaf,
        },
    };
    &leaf[..at]
}

/// Type and const-generic names of a concrete residual instantiation.
///
/// `annlowlevel.specialize` keys each specialized graph on the argument
/// lltypes; Charon keeps one FunDecl, so these names distinguish the
/// funcptr (`getfunctionptr`) the residual call must bind.
pub(crate) fn residual_inst_type_names(generics: &Value, llbc: &Llbc) -> Option<Vec<String>> {
    let (types, consts) = concrete_type_args(generics, llbc)?;
    if types.is_empty() && consts.is_empty() {
        return None;
    }
    let mut names = Vec::with_capacity(types.len() + consts.len());
    for ty in &types {
        names.push(residual_spec_type_name(ty, llbc, 0));
    }
    for cg in &consts {
        names.push(spec_const_name(cg, llbc, 0));
    }
    Some(names)
}

/// `spec_type_name` with `type T = U` aliases expanded at every nesting level.
///
/// rustc `type_name` expands aliases (`PyObjectRef` → `*mut PyObject`,
/// `IntKeyHash` → `BuildHasherDefault<IntKeyHasher>`). Charon may keep
/// the alias TypeDecl at a call site; expand so the residual suffix
/// matches the address registered from `type_name`.
fn residual_spec_type_name(v: &Value, llbc: &Llbc, depth: usize) -> String {
    spec_type_name(v, llbc, depth, true)
}

/// Concrete instance arguments as Charon renders them: types then const
/// generics (`FunctionDesc.cachedgraph` key spellings).
pub(crate) fn instance_arg_spellings(
    types: &[Value],
    const_generics: &[Value],
    llbc: &Llbc,
) -> Vec<String> {
    let mut args = Vec::with_capacity(types.len() + const_generics.len());
    for ty in types {
        args.push(spec_type_name(ty, llbc, 0, false));
    }
    for cg in const_generics {
        args.push(spec_const_name(cg, llbc, 0));
    }
    args
}

/// `generics.types` / `generics.const_generics`, peeling a region binder.
/// Unlike [`concrete_type_args`], a nested TypeVar (a closure `F` whose
/// trait-ref JSON still names a variable) does not drop the lists: intern
/// still substitutes `Option<T>` from `types[0]` (`specialize.py`
/// `FunctionDesc.cachedgraph`).
pub(crate) fn generic_args_lists(generics: &Value) -> (Vec<Value>, Vec<Value>) {
    let generics = peel_generic_args(generics);
    let types = generics
        .get("types")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let const_generics = generics
        .get("const_generics")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    (types, const_generics)
}

/// `generics.types` / `generics.const_generics` when neither list contains
/// a free caller type or const-generic variable. `None` leaves the callee
/// unspecialized.
pub(crate) fn concrete_type_args(
    generics: &Value,
    llbc: &Llbc,
) -> Option<(Vec<Value>, Vec<Value>)> {
    let (types, const_generics) = generic_args_lists(generics);
    let open = |items: &[Value], space: Space| {
        items
            .iter()
            .any(|item| contains_free_arg_var(item, llbc, space, None, 0, &mut Vec::new()))
    };
    if open(&types, Space::Ty) || open(&const_generics, Space::Const) {
        return None;
    }
    Some((types, const_generics))
}

/// Copy `fd`'s unstructured body with each depth-0 `Clause` replaced by
/// `trait_refs[index]` and each depth-0 type / const-generic variable
/// replaced by the call's arguments.
pub(crate) fn substituted_unstructured(
    fd: &FunDecl,
    llbc: &Llbc,
    trait_refs: &[Value],
    types: &[Value],
    const_generics: &[Value],
) -> Option<Unstructured> {
    #[derive(Deserialize)]
    struct Proj {
        #[serde(rename = "Unstructured")]
        unstructured: Unstructured,
    }
    // One Unstructured deserialize. Type and clause substitution walks
    // local TyRefs and each statement/terminator kind; a span id is not
    // a type id (`Space::Span`). Promoted-constant splices stay off this
    // copy: only `rewrite_str_literal_reads` rewrites a `&str` Global.
    let mut u = serde_json::from_str::<Proj>(fd.body.as_ref()?.get())
        .ok()?
        .unstructured;
    subst_unstructured(&mut u, llbc, trait_refs, types, const_generics);
    // FunDecl::unstructured keeps cleanup blocks at their original
    // indices; every scan uses `forward_reachable_mask`. A spec copy
    // that stripped them would lower a different CFG than the template.
    // Unreachable cleanup is skipped the same way on both paths, so the
    // i64 instantiation of RDict::lookup_for_store still becomes a graph.
    // getkind banks the substituted &i64 key as int (lltype.Ptr with
    // _gckind == 'raw').
    fd.rewrite_str_literal_reads(&mut u);
    fd.rewrite_checked_binop_calls(&mut u);
    duplicate_return(&mut u);
    Some(u)
}

/// Type variables first. `subst_vars` replaces a wrapper with a plain copy
/// of its body; doing that after the clause pass would restore the shared
/// dedup body and put the `Clause` back.
fn subst_unstructured(
    u: &mut Unstructured,
    llbc: &Llbc,
    trait_refs: &[Value],
    types: &[Value],
    const_generics: &[Value],
) {
    for local in &mut u.locals.locals {
        local.ty = subst_tyref_with_clauses(&local.ty, llbc, trait_refs, types, const_generics);
    }
    for block in u.body_mut() {
        for stmt in &mut block.statements {
            if let Some(kind) =
                subst_kind_value(stmt.kind.get(), llbc, trait_refs, types, const_generics)
            {
                stmt.set_kind(kind);
            }
        }
        if let Some(kind) = subst_kind_value(
            block.terminator.kind.get(),
            llbc,
            trait_refs,
            types,
            const_generics,
        ) {
            block.set_terminator_kind(kind);
        }
    }
}

fn subst_kind_value(
    raw: &str,
    llbc: &Llbc,
    trait_refs: &[Value],
    types: &[Value],
    const_generics: &[Value],
) -> Option<Value> {
    let trimmed = raw.trim_start();
    if !trimmed.starts_with('{') && !trimmed.starts_with('[') {
        return None;
    }
    let mut kind: Value = serde_json::from_str(raw).ok()?;
    substitute_type_vars(&mut kind, llbc, types, const_generics);
    substitute_clauses(&mut kind, llbc, trait_refs);
    Some(kind)
}

fn tyref_to_json(ty: &TyRef) -> Value {
    match ty {
        TyRef::Dedup { id } => serde_json::json!({"Deduplicated": id}),
        TyRef::Inline { value: (id, body) } => serde_json::json!({"Value": [id, body]}),
        TyRef::Other(v) => serde_json::Value::clone(v),
    }
}

/// `fn from(t: T) -> T { t }` as an Unstructured body. core's reflexive
/// `impl<T> From<T> for T` extracts Opaque; `FunctionDesc.getuniquegraph`
/// still builds this identity (`description.py` `specialize`).
pub(crate) fn identity_unstructured(ty: &TyRef) -> Option<Unstructured> {
    identity_unstructured_copying_input(0, std::slice::from_ref(ty), ty)
}

/// Copy `inputs[copy_input]` onto the return local. Local 0 is the
/// return place; local `copy_input + 1` is that argument.
///
/// The one-input form is reflexive `From`. `Arg::<T>::get(self, arg)`
/// copies input 1 — the `OpArg` operand whose bits equal `T` for every
/// non-fieldless `OpArgType` (`instruction.rs` `Arg::get`, the same
/// identity `oparg_arg_get_alias` already applies at call sites).
pub(crate) fn identity_unstructured_copying_input(
    copy_input: usize,
    inputs: &[TyRef],
    output: &TyRef,
) -> Option<Unstructured> {
    let src_ty = inputs.get(copy_input)?;
    let src_local = (copy_input + 1) as u64;
    let span = serde_json::json!({
        "data": {
            "file_id": 0,
            "beg": {"line": 1, "col": 0},
            "end": {"line": 1, "col": 1}
        }
    });
    let local = |index: u64, name: Option<&str>, ty: &TyRef| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": tyref_to_json(ty)
        })
    };
    let place = |index: u64, ty: &TyRef| {
        serde_json::json!({
            "kind": {"Local": index},
            "ty": tyref_to_json(ty)
        })
    };
    let mut locals = vec![local(0, None, output)];
    for (i, ty) in inputs.iter().enumerate() {
        let name = if inputs.len() == 1 && i == 0 {
            Some("t")
        } else {
            None
        };
        locals.push(local((i + 1) as u64, name, ty));
    }
    let value = serde_json::json!({
        "locals": {
            "arg_count": inputs.len() as u64,
            "locals": locals
        },
        "span": span,
        "body": [{
            "statements": [{
                "kind": {
                    "Assign": [
                        place(0, output),
                        {"Use": [{"Read": place(src_local, src_ty)}, "No"]}
                    ]
                },
                "span": span
            }],
            "terminator": {"span": span, "kind": "Return"}
        }]
    });
    let mut u: Unstructured = serde_json::from_value(value).ok()?;
    duplicate_return(&mut u);
    Some(u)
}

/// Rewrite `req`'s type arguments from `from`'s id space into `to`'s, and
/// point `fn_id` at `to`'s FunDecl. `FunctionDesc.cachedgraph` copies the
/// body in one type universe; Charon numbers TypeDecl / TraitImpl ids per
/// artefact, so a call in another crate's LLBC has to name the same
/// types by `name_path` before substitution walks the owning body.
/// `None` when a caller id has no owner mapping: the substitution lives
/// in the owner's type universe, and a TYPE that universe cannot name
/// has no graph there.
pub(crate) fn remap_spec_request(
    req: SpecRequest,
    from: &Llbc,
    to: &Llbc,
    fn_id: u64,
) -> Option<SpecRequest> {
    let maps = IdMaps::build(from, to);
    Some(SpecRequest {
        fn_id,
        fn_path: req.fn_path,
        leaf: req.leaf,
        trait_refs: req
            .trait_refs
            .into_iter()
            .map(|v| remap_id_value(v, from, &maps, Space::TraitRef))
            .collect::<Option<Vec<_>>>()?,
        types: req
            .types
            .into_iter()
            .map(|v| remap_id_value(v, from, &maps, Space::Ty))
            .collect::<Option<Vec<_>>>()?,
        const_generics: req
            .const_generics
            .into_iter()
            .map(|v| remap_id_value(v, from, &maps, Space::Const))
            .collect::<Option<Vec<_>>>()?,
    })
}

struct IdMaps {
    types: HashMap<u64, u64>,
    traits: HashMap<u64, u64>,
    impls: HashMap<u64, u64>,
    funs: HashMap<u64, u64>,
}

impl IdMaps {
    fn build(from: &Llbc, to: &Llbc) -> Self {
        let type_to: HashMap<String, u64> = to
            .iter_type_decls()
            .map(|td| (td.item_meta.name_path(), td.def_id))
            .collect();
        let types = from
            .iter_type_decls()
            .filter_map(|td| {
                type_to
                    .get(&td.item_meta.name_path())
                    .copied()
                    .map(|to_id| (td.def_id, to_id))
            })
            .collect();
        let trait_to: HashMap<String, u64> = to
            .iter_trait_decls()
            .map(|td| (td.item_meta.name_path(), td.def_id))
            .collect();
        let traits = from
            .iter_trait_decls()
            .filter_map(|td| {
                trait_to
                    .get(&td.item_meta.name_path())
                    .copied()
                    .map(|to_id| (td.def_id, to_id))
            })
            .collect();
        let impl_to: HashMap<String, u64> = (0..to.trait_impls_raw().len() as u64)
            .filter_map(|id| render_trait_impl(to, id).map(|name| (name, id)))
            .collect();
        let impls = (0..from.trait_impls_raw().len() as u64)
            .filter_map(|id| {
                render_trait_impl(from, id)
                    .and_then(|name| impl_to.get(&name).copied())
                    .map(|to_id| (id, to_id))
            })
            .collect();
        let fun_to: HashMap<String, u64> = to
            .iter_local_fns()
            .map(|fd| (fd.item_meta.name_path(), fd.def_id))
            .collect();
        let funs = from
            .iter_local_fns()
            .filter_map(|fd| {
                fun_to
                    .get(&fd.item_meta.name_path())
                    .copied()
                    .map(|to_id| (fd.def_id, to_id))
            })
            .collect();
        Self {
            types,
            traits,
            impls,
            funs,
        }
    }
}

fn remap_id_value(mut v: Value, from: &Llbc, maps: &IdMaps, space: Space) -> Option<Value> {
    if !remap_value_at(&mut v, from, maps, space, None, 0) {
        return None;
    }
    Some(v)
}

fn remap_value_at(
    v: &mut Value,
    from: &Llbc,
    maps: &IdMaps,
    space: Space,
    key: Option<&str>,
    depth: usize,
) -> bool {
    if depth > 64 {
        return true;
    }
    let expanded = v.as_object().and_then(|obj| {
        obj.get("Deduplicated")
            .and_then(Value::as_u64)
            .and_then(|id| space.dedup_body(from, id).cloned())
            .or_else(|| {
                obj.get("Value")
                    .and_then(Value::as_array)
                    .filter(|arr| arr.len() == 2)
                    .map(|arr| arr[1].clone())
            })
    });
    if let Some(mut plain) = expanded {
        if !remap_value_at(&mut plain, from, maps, space, None, depth + 1) {
            return false;
        }
        *v = plain;
        return true;
    }
    match v {
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                if !remap_value_at(item, from, maps, space.element(key, i), None, depth + 1) {
                    return false;
                }
            }
        }
        Value::Object(map) => {
            if let Some(id) = map.get("Fun").and_then(Value::as_u64) {
                let Some(&to_id) = maps.funs.get(&id) else {
                    return false;
                };
                map.insert("Fun".to_string(), Value::from(to_id));
            }
            if let Some(id) = map.get("id").and_then(Value::as_u64) {
                let mapped = match key {
                    Some("Adt") => Some(maps.types.get(&id).copied()),
                    Some("TraitImpl") => Some(maps.impls.get(&id).copied()),
                    Some("skip_binder") if space == Space::TraitRef => {
                        Some(maps.traits.get(&id).copied())
                    }
                    _ => None,
                };
                match mapped {
                    Some(Some(to_id)) => {
                        map.insert("id".to_string(), Value::from(to_id));
                    }
                    Some(None) => return false,
                    None => {}
                }
            }
            let keys: Vec<String> = map.keys().cloned().collect();
            for k in keys {
                let item_space = space.field(&k);
                if let Some(item) = map.get_mut(&k) {
                    if !remap_value_at(item, from, maps, item_space, Some(&k), depth + 1) {
                        return false;
                    }
                }
            }
        }
        _ => {}
    }
    true
}

/// Trait-impl id of a resolved trait call. `None` for a `Clause` ref.
pub(crate) fn resolved_trait_impl_id(payload: &Value, llbc: &Llbc) -> Option<u64> {
    let arr = payload.as_array()?;
    let mut path = Vec::new();
    let resolved = resolve_trait_ref(arr.first()?, llbc, &mut path)?;
    trait_impl_id(&resolved, llbc, &mut path)
}

/// The impl method a resolved trait call names, plus the generics that
/// instantiate that FunDecl. `None` when the ref is still a clause.
///
/// An override is instantiated by `TraitImpl.generics` (the impl's own
/// parameters). A provided default (`FunSrc::TraitDefault`) is generic
/// over `Self` with clause 0 = TraitSelf (`TraitParam::identity_tref`):
/// `ClassDesc.lookup` / `specialize_argtype` / `FunctionDesc.cachedgraph`
/// specialize that body for the selected receiver, so the copy's
/// `trait_refs[0]` is this TraitImpl and `types` are the predicate's
/// Self (and the trait's type arguments). Extra method clauses are
/// concatenated by `merge_impl_and_method_generics`.
pub(crate) fn trait_impl_method(payload: &Value, llbc: &Llbc) -> Option<(u64, Value)> {
    let arr = payload.as_array()?;
    let mut path = Vec::new();
    let resolved = resolve_trait_ref(arr.first()?, llbc, &mut path)?;
    let impl_id = trait_impl_id(&resolved, llbc, &mut path)?;
    let method_idx = arr.get(1)?.as_u64()?;
    let listed_fn_id = impl_method_fn_id(llbc, impl_id, method_idx);
    let impl_generics = resolved
        .pointer("/kind/TraitImpl/generics")
        .cloned()
        .unwrap_or_else(|| Value::Object(Default::default()));
    match listed_fn_id {
        Some(fn_id) if !llbc.fn_by_id(fn_id).is_some_and(|fd| fd.is_trait_default()) => {
            Some((fn_id, impl_generics))
        }
        listed => {
            // Inherited default (listed as `TraitDefault` on the impl row or
            // omitted from `methods` and kept on `TraitDecl.methods[i].default_id`).
            let fn_id = listed.or_else(|| {
                let trait_id = trait_decl_pred(&resolved)?.get("id")?.as_u64()?;
                llbc.trait_by_id(trait_id)?
                    .methods
                    .get(method_idx as usize)?
                    .default_id
            })?;
            let generics = trait_default_instantiation_generics(&resolved, impl_id, llbc)
                .unwrap_or(impl_generics);
            Some((fn_id, generics))
        }
    }
}

/// Instantiation of a provided trait method at a selected impl.
///
/// Clause 0 of the default FunDecl is TraitSelf; substituting it with
/// this TraitImpl is how `substituted_unstructured` turns `self.method()`
/// into the impl override. When the impl's own generic parameters are
/// concrete, substitute them into `impl_trait.generics` as well so generic
/// impls recover concrete `Self`, trait args, and supertrait `trait_refs`.
fn trait_default_instantiation_generics(
    resolved: &Value,
    impl_id: u64,
    llbc: &Llbc,
) -> Option<Value> {
    let substituted = llbc
        .trait_impls_raw()
        .get(impl_id as usize)
        .and_then(|row| row.pointer("/impl_trait/generics"))
        .and_then(|raw_generics| {
            let impl_generics = resolved.pointer("/kind/TraitImpl/generics")?;
            let impl_trait_refs = concrete_trait_refs_or_empty(impl_generics, llbc)?;
            let (impl_types, impl_consts) = concrete_type_args(impl_generics, llbc)?;
            let mut trait_generics = raw_generics.clone();
            substitute_type_vars(&mut trait_generics, llbc, &impl_types, &impl_consts);
            substitute_clauses(&mut trait_generics, llbc, &impl_trait_refs);
            Some(trait_generics)
        });
    let pred = trait_decl_pred(resolved);
    let types = pred
        .and_then(|p| p.pointer("/generics/types"))
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| {
            substituted
                .as_ref()
                .and_then(|g| g.get("types"))
                .and_then(Value::as_array)
                .cloned()
        })
        .or_else(|| {
            llbc.trait_impls_raw()
                .get(impl_id as usize)?
                .pointer("/impl_trait/generics/types")
                .and_then(Value::as_array)
                .cloned()
        })
        .unwrap_or_default();
    let const_generics = pred
        .and_then(|p| p.pointer("/generics/const_generics"))
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| {
            substituted
                .as_ref()
                .and_then(|g| g.get("const_generics"))
                .and_then(Value::as_array)
                .cloned()
        })
        .unwrap_or_default();
    let mut trait_refs = vec![resolved.clone()];
    if let Some(extra) = substituted
        .as_ref()
        .and_then(|g| g.get("trait_refs"))
        .and_then(Value::as_array)
        .or_else(|| {
            pred.and_then(|p| p.pointer("/generics/trait_refs"))
                .and_then(Value::as_array)
        })
    {
        trait_refs.extend(extra.iter().cloned());
    }
    let mut generics = serde_json::Map::new();
    generics.insert("regions".into(), Value::Array(Vec::new()));
    generics.insert("types".into(), Value::Array(types));
    generics.insert("const_generics".into(), Value::Array(const_generics));
    generics.insert("trait_refs".into(), Value::Array(trait_refs));
    Some(Value::Object(generics))
}

/// The provided default body of a trait method the impl does not override,
/// instantiated at that impl's `Self`.
///
/// `specialize.py` `default_specialize` / `FunctionDesc.cachedgraph`: a
/// resolved impl that inherits a default is still one graph per `Self`.
/// `None` when the ref is a `Clause`, the impl supplies its own method, the
/// trait has no default at this index, or `Self` is not a concrete type.
pub(crate) fn trait_default_method(payload: &Value, llbc: &Llbc) -> Option<(u64, Value)> {
    let arr = payload.as_array()?;
    let resolved = resolve_trait_ref(arr.first()?, llbc, 0)?;
    let impl_id = trait_impl_id(&resolved, llbc, 0)?;
    let method_idx = arr.get(1)?.as_u64()?;
    if impl_method_fn_id(llbc, impl_id, method_idx).is_some() {
        return None;
    }
    let fn_id = trait_default_fn_id(llbc, impl_id, method_idx)?;
    let generics = default_instantiation_generics(llbc, impl_id, &resolved)?;
    Some((fn_id, generics))
}

fn trait_default_fn_id(llbc: &Llbc, impl_id: u64, method_idx: u64) -> Option<u64> {
    let row = trait_impl_row(llbc, impl_id)?;
    let trait_id = row.get("impl_trait")?.get("id")?.as_u64()?;
    llbc.trait_by_id(trait_id)?
        .methods
        .get(method_idx as usize)?
        .default_id
}

fn default_instantiation_generics(llbc: &Llbc, impl_id: u64, resolved: &Value) -> Option<Value> {
    let row = trait_impl_row(llbc, impl_id)?;
    let types = resolved
        .pointer("/trait_decl_ref/skip_binder/generics/types")
        .cloned()
        .or_else(|| row.pointer("/impl_trait/generics/types").cloned())
        .unwrap_or_else(|| Value::Array(Vec::new()));
    if types.as_array().is_none_or(|items| items.is_empty()) {
        return None;
    }
    let const_generics = resolved
        .pointer("/trait_decl_ref/skip_binder/generics/const_generics")
        .cloned()
        .or_else(|| row.pointer("/impl_trait/generics/const_generics").cloned())
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let mut trait_refs = vec![resolved.clone()];
    if let Some(implied) = row.get("implied_trait_refs").and_then(Value::as_array) {
        trait_refs.extend(implied.iter().cloned());
    }
    Some(serde_json::json!({
        "regions": [],
        "types": types,
        "const_generics": const_generics,
        "trait_refs": trait_refs,
    }))
}

fn trait_impl_row(llbc: &Llbc, impl_id: u64) -> Option<&Value> {
    llbc.trait_impl_by_id(impl_id)
        .or_else(|| llbc.trait_impls_raw().get(impl_id as usize))
}

/// The impl's own body for the trait's `method_idx`-th method. Each impl
/// method is tagged `{"TraitMethod": [trait_id, method_idx]}`; a method the
/// impl does not override is absent and answers `None`.
pub(crate) fn impl_method_fn_id(llbc: &Llbc, impl_id: u64, method_idx: u64) -> Option<u64> {
    llbc.trait_impl_methods(impl_id as usize)
        .iter()
        .find_map(|method| {
            let method = method.as_ref()?;
            if method.method_idx == Some(method_idx) {
                method.fn_id
            } else {
                None
            }
        })
}

enum RefClass {
    Clause,
    TraitImpl,
    Other,
}

/// One hop on the root-to-node path of a trait-ref walk.
///
/// `Dedup` is a `{"Deduplicated": id}` edge. `Parent` is one
/// `ParentClause` step, `(impl id, index)` into that impl's
/// `implied_trait_refs`. A repeat is a cycle. The same id in a sibling
/// subtree is a different path. `FunctionDesc.cachedgraph` and
/// `ClassDesc.lookup` have no numeric depth cutoff. `Value` pairs and
/// `skip_binder` wrappers are finite JSON and are not hops.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TraitRefHop {
    Dedup(u64),
    Parent { impl_id: u64, index: u64 },
}

fn dedup_on_path(path: &[TraitRefHop], id: u64) -> bool {
    path.iter()
        .any(|hop| matches!(hop, TraitRefHop::Dedup(seen) if *seen == id))
}

fn parent_on_path(path: &[TraitRefHop], impl_id: u64, index: u64) -> bool {
    path.iter().any(|hop| {
        matches!(
            hop,
            TraitRefHop::Parent {
                impl_id: seen,
                index: seen_index,
            } if *seen == impl_id && *seen_index == index
        )
    })
}

/// Push `{"Deduplicated": id}` and return its body. `None` when `id` is
/// already on `path`, or [`Llbc::dedup_trait_body`] has no body. The hop
/// stays until the caller truncates `path` on leaving the node.
fn pushed_dedup_body<'a>(
    id: u64,
    llbc: &'a Llbc,
    path: &mut Vec<TraitRefHop>,
) -> Option<&'a Value> {
    if dedup_on_path(path, id) {
        return None;
    }
    let body = llbc.dedup_trait_body(id)?;
    path.push(TraitRefHop::Dedup(id));
    Some(body)
}

fn ref_class(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> RefClass {
    let mark = path.len();
    let class = ref_class_walk(v, llbc, path);
    path.truncate(mark);
    class
}

fn ref_class_walk(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> RefClass {
    let Some(obj) = unwrap_ref(v, llbc, path) else {
        return RefClass::Other;
    };
    let Some(kind) = obj.get("kind") else {
        return RefClass::Other;
    };
    if kind.get("Clause").is_some() {
        return RefClass::Clause;
    }
    if kind.get("TraitImpl").is_some() {
        return RefClass::TraitImpl;
    }
    if kind.get("ParentClause").is_some() {
        // `obj` is already unwrapped. Resolving `v` again would see the
        // same `Deduplicated` id on `path` and treat a DAG edge as a cycle.
        return match resolve_trait_ref(obj, llbc, path) {
            Some(resolved) => ref_class(&resolved, llbc, path),
            None => {
                // Open parent impl (caller `Clause` or a free type
                // variable): an inherited ref that depends on the
                // caller's clauses is refused by
                // `concrete_trait_refs_or_empty`. Malformed / not-found
                // stays Other.
                if parent_clause_is_open(obj, llbc, path) {
                    RefClass::Clause
                } else {
                    RefClass::Other
                }
            }
        };
    }
    RefClass::Other
}

/// A trait ref is evidence `FunctionDesc.specialize` can copy
/// (`cachedgraph`) when every nested obligation is already resolved.
///
/// `ref_class` classifies the outer kind. A `TraitImpl` whose `generics`
/// still hold a `Clause`, an open variable (`contains_depth0_var`, the
/// same test as `concrete_type_args`), or a `ParentClause`
/// `resolve_trait_ref` cannot follow is not that evidence. A
/// `BuiltinOrAuto` is closed when its `parent_trait_refs` and its
/// `trait_decl_ref` generics are. Every ref's
/// `trait_decl_ref.skip_binder.generics.trait_refs` must be closed too.
/// A `Deduplicated` id `dedup_trait_body` does not have is not closed:
/// `FunctionDesc.cachedgraph` needs that body. A value that is not an
/// object is not closed either.
///
/// `path` is the root-to-node chain, not a cache. A repeated
/// `Deduplicated` id, or a repeated `ParentClause` `(impl id, index)`,
/// is a cycle and is not closed. `ClassDesc.lookup` walks `basedesc`
/// until the name is found or the chain is exhausted.
/// `FunctionDesc.cachedgraph` has no numeric depth cutoff. `Value` pairs
/// and `skip_binder` wrappers are finite JSON and are not hops
/// (`reconstructed_impl_generics_at`). `resolve_trait_ref` stops at the
/// outer kind and does not walk `generics`, so the hop stays on `path`
/// while the resolved body is checked: a body that embeds the same
/// `ParentClause` is a cycle.
pub(crate) fn trait_ref_is_closed(v: &Value, llbc: &Llbc) -> bool {
    let mut path = Vec::new();
    trait_ref_is_closed_at(v, llbc, &mut path)
}

/// The trait-ref object under `Deduplicated`, `Value` and `skip_binder`
/// wrappers. `None` when a `{"Deduplicated": id}` is already on `path`,
/// when [`Llbc::dedup_trait_body`] has no body for that id, or when the
/// value is not a JSON object. A new dedup id is left on `path` until
/// the caller leaves this node. `Value` and `skip_binder` are not hops.
fn peel_trait_ref<'a>(
    v: &'a Value,
    llbc: &'a Llbc,
    path: &mut Vec<TraitRefHop>,
) -> Option<&'a Value> {
    let obj = v.as_object()?;
    if let Some(id) = obj.get("Deduplicated").and_then(Value::as_u64) {
        let body = pushed_dedup_body(id, llbc, path)?;
        return peel_trait_ref(body, llbc, path);
    }
    if let Some(arr) = obj.get("Value").and_then(Value::as_array)
        && arr.len() == 2
    {
        return peel_trait_ref(&arr[1], llbc, path);
    }
    if let Some(inner) = obj.get("skip_binder") {
        return peel_trait_ref(inner, llbc, path);
    }
    Some(v)
}

fn trait_ref_is_closed_at(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> bool {
    let mark = path.len();
    let closed = trait_ref_closed_walk(v, llbc, path);
    path.truncate(mark);
    closed
}

fn trait_ref_closed_walk(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> bool {
    let Some(obj) = peel_trait_ref(v, llbc, path) else {
        return false;
    };
    let Some(kind) = obj.get("kind") else {
        return decl_trait_refs_closed(obj, llbc, path);
    };
    if kind.get("Clause").is_some() {
        return false;
    }
    if kind.get("ParentClause").is_some() {
        // The resolution hops stay on `path` while the resolved body is
        // checked (a body embedding the same `ParentClause` is a cycle),
        // then come off: this ref's own `trait_decl_ref` is a sibling of
        // that resolution, not a descendant.
        let mark = path.len();
        let resolved_closed = resolve_trait_ref(obj, llbc, path)
            .is_some_and(|resolved| trait_ref_is_closed_at(&resolved, llbc, path));
        path.truncate(mark);
        return resolved_closed && decl_trait_refs_closed(obj, llbc, path);
    }
    if let Some(node) = kind.get("TraitImpl")
        && let Some(generics) = node.get("generics")
        && !generic_args_closed(generics, llbc, path)
    {
        return false;
    }
    if let Some(node) = kind.get("BuiltinOrAuto")
        && !builtin_or_auto_closed(node, obj, llbc, path)
    {
        return false;
    }
    decl_trait_refs_closed(obj, llbc, path)
}

fn json_list_closed(list: Option<&Value>, item_closed: impl FnMut(&Value) -> bool) -> bool {
    let Some(list) = list.filter(|list| !list.is_null()) else {
        return true;
    };
    match list.as_array() {
        Some(items) => items.iter().all(item_closed),
        None => false,
    }
}

fn generic_args_closed(generics: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> bool {
    let generics = peel_generic_args(generics);
    json_list_closed(generics.get("types"), |ty| {
        !contains_depth0_var(ty, llbc, Space::Ty, None, 0)
    }) && json_list_closed(generics.get("const_generics"), |cg| {
        !contains_depth0_var(cg, llbc, Space::Const, None, 0)
    }) && json_list_closed(generics.get("trait_refs"), |tref| {
        !contains_depth0_var(tref, llbc, Space::TraitRef, None, 0)
            && trait_ref_is_closed_at(tref, llbc, path)
    })
}

fn decl_trait_refs_closed(obj: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> bool {
    let Some(decl) = obj.get("trait_decl_ref") else {
        return true;
    };
    let mark = path.len();
    let Some(decl) = peel_trait_ref(decl, llbc, path) else {
        path.truncate(mark);
        return false;
    };
    let Some(generics) = decl.get("generics") else {
        path.truncate(mark);
        return true;
    };
    let generics = peel_generic_args(generics);
    let closed = json_list_closed(generics.get("trait_refs"), |tref| {
        trait_ref_is_closed_at(tref, llbc, path)
    });
    path.truncate(mark);
    closed
}

fn builtin_or_auto_closed(
    node: &Value,
    obj: &Value,
    llbc: &Llbc,
    path: &mut Vec<TraitRefHop>,
) -> bool {
    if !json_list_closed(node.get("parent_trait_refs"), |tref| {
        trait_ref_is_closed_at(tref, llbc, path)
    }) {
        return false;
    }
    let Some(decl) = obj.get("trait_decl_ref") else {
        return true;
    };
    let mark = path.len();
    let Some(decl) = peel_trait_ref(decl, llbc, path) else {
        path.truncate(mark);
        return false;
    };
    let closed = match decl.get("generics") {
        Some(generics) => generic_args_closed(generics, llbc, path),
        None => true,
    };
    path.truncate(mark);
    closed
}

/// True when `resolve_trait_ref` returned None because the parent impl's
/// generics are still open, not because the ParentClause is malformed.
fn parent_clause_is_open(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> bool {
    let mark = path.len();
    let open = parent_clause_is_open_at(v, llbc, path);
    path.truncate(mark);
    open
}

fn parent_clause_is_open_at(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> bool {
    let Some(obj) = unwrap_ref(v, llbc, path) else {
        return false;
    };
    let Some(pair) = obj
        .get("kind")
        .and_then(|kind| kind.get("ParentClause"))
        .and_then(Value::as_array)
    else {
        return false;
    };
    let Some(parent_ref) = pair.first() else {
        return false;
    };
    let resolved_parent = resolve_trait_ref(parent_ref, llbc, path);
    let parent = resolved_parent.as_ref().unwrap_or(parent_ref);
    let Some(inner) = unwrap_ref(parent, llbc, path) else {
        return false;
    };
    let Some(kind) = inner.get("kind") else {
        return false;
    };
    if kind.get("Clause").is_some() {
        return true;
    }
    let Some(generics) = kind
        .get("TraitImpl")
        .and_then(|impl_| impl_.get("generics"))
    else {
        return false;
    };
    concrete_trait_refs_or_empty(generics, llbc).is_none()
        || concrete_type_args(generics, llbc).is_none()
}

fn trait_impl_id(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> Option<u64> {
    let mark = path.len();
    let id = unwrap_ref(v, llbc, path)
        .and_then(|obj| obj.get("kind")?.get("TraitImpl")?.get("id")?.as_u64());
    path.truncate(mark);
    id
}

/// Follow `ParentClause` to a ref whose kind is not `ParentClause`.
///
/// `ClassDesc.lookup` walks `basedesc` until the name is present or the
/// chain runs out, with no fixed cutoff. Each step is `(impl id, index)`
/// in that impl's `implied_trait_refs`, instantiated with the parent
/// `TraitImpl`'s generics (`instantiate_implied_trait_ref`,
/// `specialize_argtype`). The same pair already on `path` is a cycle and
/// stays unresolved. `FunctionDesc.cachedgraph` has no numeric depth
/// cutoff.
///
/// Hops stay on `path`. The caller checks the resolved body before
/// truncating: this function stops at the outer kind and does not walk
/// `generics`, so a body that embeds the same `ParentClause` is a cycle
/// only while the hop is still on `path`. The parent lookup's hops are
/// dropped before the `Parent` hop is pushed, and the hop is pushed
/// before the instantiated entry is followed.
fn resolve_trait_ref(v: &Value, llbc: &Llbc, path: &mut Vec<TraitRefHop>) -> Option<Value> {
    let obj = unwrap_ref(v, llbc, path)?.clone();
    let Some(parent) = obj.get("kind").and_then(|kind| kind.get("ParentClause")) else {
        return Some(obj);
    };
    let pair = parent.as_array()?;
    let index = pair.get(1)?.as_u64()?;
    // The parent ref is a sibling lookup, not an ancestor of the implied
    // entry: drop its hops before following `implied_trait_refs`.
    let mark = path.len();
    let parent_ref = resolve_trait_ref(pair.first()?, llbc, path);
    let impl_id = parent_ref
        .as_ref()
        .and_then(|parent_ref| trait_impl_id(parent_ref, llbc, path));
    path.truncate(mark);
    let parent_ref = parent_ref?;
    let impl_id = impl_id?;
    if parent_on_path(path, impl_id, index) {
        return None;
    }
    let implied = llbc
        .trait_impl_by_id(impl_id)?
        .get("implied_trait_refs")?
        .as_array()?;
    let implied =
        instantiate_implied_trait_ref(implied.get(index as usize)?, &parent_ref, impl_id, llbc)?;
    path.push(TraitRefHop::Parent { impl_id, index });
    resolve_trait_ref(&implied, llbc, path)
}

/// Instantiate `implied` with the parent `TraitImpl`'s generic arguments.
///
/// `implied_trait_refs` is written in the impl binder.
/// `specialize_argtype` / `FunctionDesc.cachedgraph` specialize that
/// binder with the concrete arguments: an impl-level type variable or
/// const generic becomes `generics.types` / `generics.const_generics`,
/// and an impl-level `Clause` becomes `generics.trait_refs[i]`.
///
/// [`subst_vars`] runs first, then [`substitute_clauses_at`], both at
/// binder depth 0 in [`Space::TraitRef`]. Depth 0 is the impl item. The
/// implied ref is a `PolyTraitRef`, so `TraitParam::identity_tref_at_depth`
/// stores the clause as `Bound(depth.incr(), id)` under `skip_binder`,
/// and a clause nested in another `PolyTraitRef` is one step further.
/// The walk increments on each `skip_binder` the same way
/// [`unwrap_ref_binders`] counts layers. Types are substituted first so a
/// `Deduplicated` body that mentions a type variable is expanded before
/// the clause pass; the shared dedup table is not written.
///
/// No `generics` on the parent ref leaves `implied` unchanged. So does a
/// match against an impl with no parameters. Argument counts that differ
/// from the impl's `types`, `const_generics` and `trait_clauses` stay
/// unresolved rather than half-substituted.
pub(crate) fn instantiate_implied_trait_ref(
    implied: &Value,
    parent_ref: &Value,
    impl_id: u64,
    llbc: &Llbc,
) -> Option<Value> {
    let Some(generics) = parent_ref.pointer("/kind/TraitImpl/generics") else {
        return Some(implied.clone());
    };
    let (types, const_generics) = generic_args_lists(generics);
    let trait_refs = peel_generic_args(generics)
        .get("trait_refs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if !parent_args_match_impl(
        llbc,
        impl_id,
        types.len(),
        const_generics.len(),
        trait_refs.len(),
    ) {
        return None;
    }
    if types.is_empty() && const_generics.is_empty() && trait_refs.is_empty() {
        return Some(implied.clone());
    }
    let mut instantiated = implied.clone();
    subst_vars(
        &mut instantiated,
        llbc,
        &types,
        &const_generics,
        Space::TraitRef,
        None,
        0,
        0,
    );
    substitute_clauses_at(
        &mut instantiated,
        llbc,
        &trait_refs,
        Space::TraitRef,
        None,
        0,
        0,
    );
    Some(instantiated)
}

/// Parent `TraitImpl` argument lists against the impl's declared
/// parameters. A missing generics lens is a non-generic row: only empty
/// argument lists match. `trait_clauses` is the clause count;
/// `generics.trait_refs` is that count when the clause key is absent.
fn parent_args_match_impl(
    llbc: &Llbc,
    impl_id: u64,
    n_types: usize,
    n_consts: usize,
    n_traits: usize,
) -> bool {
    let Some(lens) = llbc.trait_impl_generics_of_def(impl_id) else {
        return n_types == 0 && n_consts == 0 && n_traits == 0;
    };
    let declared_types = lens.types_len.unwrap_or(0) as usize;
    let declared_consts = lens.const_generics_len.unwrap_or(0) as usize;
    let declared_clauses = lens
        .trait_clauses
        .as_ref()
        .map(Vec::len)
        .or_else(|| {
            lens.trait_refs
                .as_ref()
                .and_then(Value::as_array)
                .map(Vec::len)
        })
        .unwrap_or(0);
    n_types == declared_types && n_consts == declared_consts && n_traits == declared_clauses
}

/// A trait ref behind its `Deduplicated` / `Value` hash-cons wrapper
/// and any `RegionBinder` / `Binder` (`PolyTraitRef`).
///
/// A `Deduplicated` id already on `path` is a cycle. `Value` and
/// `skip_binder` are not hops. Dedup ids stay on `path` until the caller
/// leaves the node.
fn unwrap_ref<'a>(v: &'a Value, llbc: &'a Llbc, path: &mut Vec<TraitRefHop>) -> Option<&'a Value> {
    unwrap_ref_binders(v, llbc, path).map(|(inner, _)| inner)
}

/// Same unwrap as [`unwrap_ref`], plus how many `skip_binder` layers were
/// peeled. `TraitParam::identity_tref_at_depth` stores a function-level
/// `Clause` as `Bound(depth.incr(), id)` under a `PolyTraitRef`
/// (`RegionBinder<TraitRef>`), so that count is the De Bruijn depth of
/// the item binder at the inner `TraitRef`. It is not a hop cutoff.
/// `FunctionDesc.cachedgraph` has no numeric depth cutoff: a repeated
/// `Deduplicated` id on `path` is the cycle.
fn unwrap_ref_binders<'a>(
    v: &'a Value,
    llbc: &'a Llbc,
    path: &mut Vec<TraitRefHop>,
) -> Option<(&'a Value, u64)> {
    unwrap_ref_binders_at(v, llbc, path, 0)
}

fn unwrap_ref_binders_at<'a>(
    v: &'a Value,
    llbc: &'a Llbc,
    path: &mut Vec<TraitRefHop>,
    binders: u64,
) -> Option<(&'a Value, u64)> {
    let obj = v.as_object()?;
    if let Some(id) = obj.get("Deduplicated").and_then(Value::as_u64) {
        let body = pushed_dedup_body(id, llbc, path)?;
        return unwrap_ref_binders_at(body, llbc, path, binders);
    }
    if let Some(arr) = obj.get("Value").and_then(Value::as_array)
        && arr.len() == 2
    {
        return unwrap_ref_binders_at(&arr[1], llbc, path, binders);
    }
    // `PolyTraitRef` is `RegionBinder<TraitRef>`; `Binder<T>` uses `params`.
    // Any `skip_binder` is one De Bruijn step (`move_under_binder`).
    if let Some(inner) = obj.get("skip_binder") {
        return unwrap_ref_binders_at(inner, llbc, path, binders + 1);
    }
    Some((v, binders))
}

/// `RegionBinder<T>` (`regions` + `skip_binder`) or `Binder<T>` (`params`).
fn is_poly_binder(obj: &serde_json::Map<String, Value>) -> bool {
    obj.contains_key("skip_binder") && (obj.contains_key("regions") || obj.contains_key("params"))
}

/// `GenericArgs` body, peeling a `RegionBinder<GenericArgs>` (`FunDecl.as_fn_ptr`
/// late-bound regions, or a `PolyTraitRef` mistaken for args).
fn peel_generic_args(generics: &Value) -> &Value {
    let Some(obj) = generics.as_object() else {
        return generics;
    };
    if is_poly_binder(obj) {
        obj.get("skip_binder").unwrap_or(generics)
    } else {
        generics
    }
}

/// Predicate a `TraitRef` proves (`TraitDeclRef`). Charon stores it
/// unbound; a `RegionBinder` still peels `skip_binder`.
pub(crate) fn trait_decl_pred(tref: &Value) -> Option<&Value> {
    let decl = tref.get("trait_decl_ref")?;
    Some(decl.get("skip_binder").unwrap_or(decl))
}

fn clause_index(v: &Value, llbc: &Llbc, space: Space, binder_depth: u64) -> Option<usize> {
    if space != Space::TraitRef {
        return None;
    }
    let mut path = Vec::new();
    let (obj, extra) = unwrap_ref_binders(v, llbc, &mut path)?;
    // `TraitRefKind::Clause(ClauseDbVar, RegionArgs)`.
    let (depth, index) = clause_var(obj.get("kind")?.get("Clause")?)?;
    if depth != binder_depth + extra {
        return None;
    }
    Some(index)
}

/// `ClauseDbVar`: `{"Bound":[d, i]}` / `{"Free": i}`, or the 10.24 pair
/// `[ClauseDbVar, RegionArgs]`.
fn clause_var(clause: &Value) -> Option<(u64, usize)> {
    if let Some(arr) = clause.as_array() {
        return debruijn_var(arr.first()?);
    }
    debruijn_var(clause)
}

fn debruijn_var(var: &Value) -> Option<(u64, usize)> {
    if let Some(bound) = var.get("Bound").and_then(Value::as_array) {
        return Some((bound.first()?.as_u64()?, bound.get(1)?.as_u64()? as usize));
    }
    var.get("Free")
        .and_then(Value::as_u64)
        .map(|index| (0, index as usize))
}

fn mentions_own_clause(v: &Value, llbc: &Llbc, space: Space) -> bool {
    mentions_own_clause_at(v, llbc, space, None, 0, 0)
}

fn mentions_own_clause_at(
    v: &Value,
    llbc: &Llbc,
    space: Space,
    key: Option<&str>,
    depth: usize,
    binder_depth: u64,
) -> bool {
    if depth > 64 {
        return false;
    }
    if clause_index(v, llbc, space, binder_depth).is_some() {
        return true;
    }
    if let Some(body) = indirect_body(v, llbc, space) {
        return mentions_own_clause_at(&body, llbc, space, None, depth + 1, binder_depth);
    }
    match v {
        Value::Array(items) => items.iter().enumerate().any(|(i, item)| {
            mentions_own_clause_at(
                item,
                llbc,
                space.element(key, i),
                None,
                depth + 1,
                binder_depth,
            )
        }),
        Value::Object(map) => {
            let bump = u64::from(is_poly_binder(map));
            map.iter().any(|(k, item)| {
                let next_binder = if k == "skip_binder" {
                    binder_depth + bump
                } else {
                    binder_depth
                };
                mentions_own_clause_at(item, llbc, space.field(k), Some(k), depth + 1, next_binder)
            })
        }
        _ => false,
    }
}

/// Replace type variables at the current binder depth with `types[i]` and
/// const-generic variables at that depth with `const_generics[i]`. A
/// `Deduplicated` / `Value` node whose resolved body contains any type or
/// const variable is replaced by the substituted plain node so a Bound[1]
/// `TypeVar` hash-consed under `skip_binder` (`move_under_binder`) is
/// visible to `type_var_index_at`. The shared dedup table is not written.
pub(crate) fn substitute_type_vars(
    body: &mut Value,
    llbc: &Llbc,
    types: &[Value],
    const_generics: &[Value],
) {
    subst_vars(body, llbc, types, const_generics, Space::Ty, None, 0, 0);
}

/// `fd.signature` with the same depth-0 substitution as the copied body.
pub(crate) fn substituted_signature(
    sig: &Signature,
    llbc: &Llbc,
    types: &[Value],
    const_generics: &[Value],
) -> Signature {
    Signature {
        is_unsafe: sig.is_unsafe,
        inputs: sig
            .inputs
            .iter()
            .map(|ty| subst_tyref(ty, llbc, types, const_generics))
            .collect(),
        output: subst_tyref(&sig.output, llbc, types, const_generics),
    }
}

pub(crate) fn subst_tyref(
    ty: &TyRef,
    llbc: &Llbc,
    types: &[Value],
    const_generics: &[Value],
) -> TyRef {
    let mut value = tyref_to_value(ty);
    substitute_type_vars(&mut value, llbc, types, const_generics);
    value_to_tyref(value)
}

/// Substitutes the clause references of `ty` with `trait_refs` (the
/// use-site `generics.trait_refs` of the enclosing ADT), leaving type
/// variables for the caller.
pub(crate) fn subst_tyref_clauses(ty: &TyRef, llbc: &Llbc, trait_refs: &[Value]) -> TyRef {
    let mut value = tyref_to_value(ty);
    substitute_clauses(&mut value, llbc, trait_refs);
    value_to_tyref(value)
}

fn subst_tyref_with_clauses(
    ty: &TyRef,
    llbc: &Llbc,
    trait_refs: &[Value],
    types: &[Value],
    const_generics: &[Value],
) -> TyRef {
    let mut value = tyref_to_value(ty);
    substitute_type_vars(&mut value, llbc, types, const_generics);
    substitute_clauses(&mut value, llbc, trait_refs);
    value_to_tyref(value)
}

fn tyref_to_value(ty: &TyRef) -> Value {
    match ty {
        TyRef::Dedup { id } => serde_json::json!({ "Deduplicated": id }),
        TyRef::Inline { value: (id, body) } => {
            serde_json::json!({ "Value": [id, &**body] })
        }
        TyRef::Other(body) => (*body.0).clone(),
    }
}

fn value_to_tyref(value: Value) -> TyRef {
    serde_json::from_value(value.clone()).unwrap_or(TyRef::Other(value.into()))
}

fn subst_vars(
    v: &mut Value,
    llbc: &Llbc,
    types: &[Value],
    const_generics: &[Value],
    space: Space,
    key: Option<&str>,
    depth: usize,
    binder_depth: u64,
) {
    if depth > 64 {
        return;
    }
    if let Some(index) = type_var_index_at(v, binder_depth)
        && let Some(replacement) = types.get(index)
    {
        *v = replacement.clone();
        return;
    }
    if let Some(index) = const_var_index_at(v, space, key, binder_depth)
        && let Some(replacement) = const_generics.get(index)
    {
        *v = replacement.clone();
        return;
    }
    if let Some(mut plain) = indirect_body_with_var(v, llbc, space) {
        subst_vars(
            &mut plain,
            llbc,
            types,
            const_generics,
            space,
            None,
            depth + 1,
            binder_depth,
        );
        *v = plain;
        return;
    }
    match v {
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                let item_space = space.element(key, i);
                subst_vars(
                    item,
                    llbc,
                    types,
                    const_generics,
                    item_space,
                    None,
                    depth + 1,
                    binder_depth,
                );
            }
        }
        Value::Object(map) => {
            let bump = u64::from(is_poly_binder(map));
            for (k, item) in map.iter_mut() {
                let item_space = space.field(k);
                let next_binder = if k == "skip_binder" {
                    binder_depth + bump
                } else {
                    binder_depth
                };
                subst_vars(
                    item,
                    llbc,
                    types,
                    const_generics,
                    item_space,
                    Some(k),
                    depth + 1,
                    next_binder,
                );
            }
        }
        _ => {}
    }
}

/// Depth-0 `TypeVar` index: `{"TypeVar":{"Bound":[0, i]}}` or
/// `{"TypeVar":{"Free": i}}`.
pub(crate) fn type_var_index(v: &Value) -> Option<usize> {
    type_var_index_at(v, 0)
}

fn type_var_index_at(v: &Value, binder_depth: u64) -> Option<usize> {
    let var = v.as_object()?.get("TypeVar")?;
    if let Some(bound) = var.get("Bound").and_then(Value::as_array) {
        if bound.first()?.as_u64()? != binder_depth {
            return None;
        }
        return Some(bound.get(1)?.as_u64()? as usize);
    }
    if binder_depth != 0 {
        return None;
    }
    var.get("Free")
        .and_then(Value::as_u64)
        .map(|index| index as usize)
}

fn const_var_index_at(
    v: &Value,
    space: Space,
    key: Option<&str>,
    binder_depth: u64,
) -> Option<usize> {
    if let Some(var) = v
        .as_object()
        .and_then(|obj| obj.get("kind"))
        .and_then(|kind| kind.get("Var"))
    {
        return var_index_at(var, binder_depth);
    }
    if space != Space::Const || key == Some("regions") {
        return None;
    }
    let arr = v.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    var_index_at(arr.first()?.as_object()?.get("Var")?, binder_depth)
}

fn var_index_at(var: &Value, binder_depth: u64) -> Option<usize> {
    if let Some(bound) = var.get("Bound").and_then(Value::as_array) {
        if bound.first()?.as_u64()? != binder_depth {
            return None;
        }
        return Some(bound.get(1)?.as_u64()? as usize);
    }
    if binder_depth != 0 {
        return None;
    }
    var.get("Free")
        .and_then(Value::as_u64)
        .map(|index| index as usize)
}

/// True when `v` is a type or const variable at any De Bruijn depth.
/// Hash-consed Bound[1] TypeVars (`Value[23]` under a `PolyTraitRef`
/// `skip_binder`) must unwrap; `type_var_index` only matches Bound[0], so
/// a Bound[1] body would otherwise stay a `Deduplicated` id and never be
/// substituted.
fn is_open_var(v: &Value, space: Space, key: Option<&str>) -> bool {
    if v.as_object().is_some_and(|obj| obj.contains_key("TypeVar")) {
        return true;
    }
    if v.as_object()
        .and_then(|obj| obj.get("kind"))
        .and_then(|kind| kind.get("Var"))
        .is_some()
    {
        return true;
    }
    if space != Space::Const || key == Some("regions") {
        return false;
    }
    let Some(arr) = v.as_array() else {
        return false;
    };
    arr.len() == 2
        && arr
            .first()
            .and_then(Value::as_object)
            .is_some_and(|obj| obj.contains_key("Var"))
}

/// FunctionDesc.cachedgraph / specialize_argtype: a closed trait-object type
/// is a concrete argument even though its own binder declares a Self type.
/// Only this argument check distinguishes local binders; substitution's
/// contains_depth0_var must still expose every variable in a shared node.
fn contains_free_arg_var(
    v: &Value,
    llbc: &Llbc,
    space: Space,
    key: Option<&str>,
    depth: usize,
    binders: &mut Vec<(usize, usize)>,
) -> bool {
    if depth > 64 {
        return true;
    }
    if is_open_var(v, space, key) {
        let var = v
            .get("TypeVar")
            .or_else(|| v.get("kind").and_then(|kind| kind.get("Var")))
            .or_else(|| v.as_array()?.first()?.get("Var"));
        let Some(var) = var else {
            return true;
        };
        if var.get("Free").is_some() {
            return true;
        }
        let Some((distance, index)) = debruijn_var(var) else {
            return true;
        };
        let binding = usize::try_from(distance)
            .ok()
            .and_then(|d| d.checked_add(1))
            .and_then(|d| binders.len().checked_sub(d))
            .and_then(|i| binders.get(i));
        return binding.is_none_or(|&(types, consts)| {
            index
                >= if v.get("TypeVar").is_some() {
                    types
                } else {
                    consts
                }
        });
    }
    if let Some(body) = indirect_body(v, llbc, space) {
        return contains_free_arg_var(&body, llbc, space, None, depth + 1, binders);
    }
    match v {
        Value::Array(items) => items.iter().enumerate().any(|(i, item)| {
            contains_free_arg_var(item, llbc, space.element(key, i), None, depth + 1, binders)
        }),
        Value::Object(map) => {
            let binder = is_poly_binder(map);
            if binder {
                let count = |key: &str| {
                    map.get("params")
                        .and_then(|p| p.get(key))
                        .and_then(Value::as_array)
                        .map_or(0, Vec::len)
                };
                binders.push((count("types"), count("const_generics")));
            }
            let open = map.iter().any(|(k, item)| {
                contains_free_arg_var(item, llbc, space.field(k), Some(k), depth + 1, binders)
            });
            if binder {
                binders.pop();
            }
            open
        }
        _ => false,
    }
}

fn contains_depth0_var(
    v: &Value,
    llbc: &Llbc,
    space: Space,
    key: Option<&str>,
    depth: usize,
) -> bool {
    if depth > 64 {
        return false;
    }
    if is_open_var(v, space, key) {
        return true;
    }
    if let Some(body) = indirect_body(v, llbc, space) {
        return contains_depth0_var(&body, llbc, space, None, depth + 1);
    }
    match v {
        Value::Array(items) => items.iter().enumerate().any(|(i, item)| {
            contains_depth0_var(item, llbc, space.element(key, i), None, depth + 1)
        }),
        Value::Object(map) => map
            .iter()
            .any(|(k, item)| contains_depth0_var(item, llbc, space.field(k), Some(k), depth + 1)),
        _ => false,
    }
}

/// Resolved body of a dedup wrapper when that body contains a type or
/// const variable. `None` when `v` is not a wrapper or the body has no
/// such variable.
fn indirect_body_with_var(v: &Value, llbc: &Llbc, space: Space) -> Option<Value> {
    let body = indirect_body(v, llbc, space)?;
    if contains_depth0_var(&body, llbc, space, None, 0) {
        Some(body)
    } else {
        None
    }
}

/// The body behind a `Deduplicated` id (read in `space`'s table) or an
/// inline `Value: [id, body]` hash-cons wrapper.
fn indirect_body(v: &Value, llbc: &Llbc, space: Space) -> Option<Value> {
    let obj = v.as_object()?;
    if obj.len() != 1 {
        return None;
    }
    if let Some(id) = obj.get("Deduplicated").and_then(Value::as_u64) {
        return space.dedup_body(llbc, id).cloned();
    }
    let arr = obj.get("Value").and_then(Value::as_array)?;
    if arr.len() != 2 {
        return None;
    }
    Some(arr[1].clone())
}

/// The hash-cons table a `Deduplicated` id indexes. Charon numbers types,
/// trait refs, constants and spans independently, so an id is read in the
/// table of the position it occupies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Space {
    Ty,
    TraitRef,
    Const,
    /// A source span. It names no type, so its id is never resolved.
    Span,
}

impl Space {
    fn dedup_body(self, llbc: &Llbc, id: u64) -> Option<&Value> {
        match self {
            Space::Ty => llbc.dedup_body(id),
            Space::TraitRef => llbc.dedup_trait_body(id),
            Space::Const => llbc.dedup_const_body(id),
            Space::Span => None,
        }
    }

    /// Space of the value stored under `key` in an object of this space.
    fn field(self, key: &str) -> Space {
        if self == Space::Span {
            return self;
        }
        match key {
            "span" | "generated_from_span" => Space::Span,
            "ty" | "types" | "inputs" | "output" => Space::Ty,
            // `generics.trait_refs`, an impl's `implied_trait_refs`, and the
            // `[trait_ref, ..]` payloads of a trait call, a parent clause,
            // an associated type and an associated const.
            "trait_refs" | "implied_trait_refs" | "Trait" | "ParentClause" | "TraitType"
            | "TraitConst" => Space::TraitRef,
            "const_generics" | "Const" | "count" => Space::Const,
            "elem_is_copy" | "elem_is_sized" => Space::TraitRef,
            _ => self,
        }
    }

    /// Space of the `index`-th element of an array stored under `key`
    /// (`None` for an array that is itself a resolved hash-cons body).
    fn element(self, key: Option<&str>, index: usize) -> Space {
        if self == Space::Span {
            return self;
        }
        match key {
            // `{"Array": [elem_ty, len_const, ..]}`.
            Some("Array") => {
                if index == 1 {
                    Space::Const
                } else {
                    Space::Ty
                }
            }
            // Switch `data.branches` is `[[const_expr, target_index], ...]`.
            // Nested arrays are walked with `key = None`, so the pair must
            // already be Const for its element 0 to stay Const.
            Some("branches") => Space::Const,
            // `[trait_ref, index]` / `[trait_ref, name]`: only the head is a
            // trait ref.
            Some("Trait" | "ParentClause" | "TraitType" | "TraitConst") if index > 0 => Space::Ty,
            // A constant body is `[kind, ty]`.
            None if self == Space::Const && index == 1 => Space::Ty,
            _ => self,
        }
    }
}

fn substitute_clauses(v: &mut Value, llbc: &Llbc, trait_refs: &[Value]) {
    substitute_clauses_under(v, llbc, trait_refs, 0);
}

/// [`substitute_clauses`] starting at `binder_depth` binders already
/// entered. A `PolyTraitRef` clause is `Bound(depth.incr(), id)`
/// (`TraitParam::identity_tref_at_depth`).
pub(crate) fn substitute_clauses_under(
    v: &mut Value,
    llbc: &Llbc,
    trait_refs: &[Value],
    binder_depth: u64,
) {
    substitute_clauses_at(v, llbc, trait_refs, Space::Ty, None, 0, binder_depth);
}

/// Same shape as [`subst_vars`]: a function-level `Clause` is replaced in
/// place; a `Deduplicated` / `Value` wrapper whose resolved body
/// mentions one is replaced by a plain copy of that body (the shared
/// dedup table is not written) and the copy is walked. Anything else is
/// walked through its children. `binder_depth` is the number of
/// `RegionBinder` / `Binder` wrappers already entered; a `PolyTraitRef`
/// clause is `Bound(1, id)` at depth 0 (`TraitParam::identity_tref`).
fn substitute_clauses_at(
    v: &mut Value,
    llbc: &Llbc,
    trait_refs: &[Value],
    space: Space,
    key: Option<&str>,
    depth: usize,
    binder_depth: u64,
) {
    if depth > 64 {
        return;
    }
    if let Some(index) = clause_index(v, llbc, space, binder_depth)
        && let Some(replacement) = trait_refs.get(index)
    {
        *v = replacement.clone();
        return;
    }
    if let Some(mut plain) = indirect_body_with_clause(v, llbc, space, binder_depth) {
        substitute_clauses_at(
            &mut plain,
            llbc,
            trait_refs,
            space,
            None,
            depth + 1,
            binder_depth,
        );
        *v = plain;
        return;
    }
    match v {
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                let item_space = space.element(key, i);
                substitute_clauses_at(
                    item,
                    llbc,
                    trait_refs,
                    item_space,
                    None,
                    depth + 1,
                    binder_depth,
                );
            }
        }
        Value::Object(map) => {
            let bump = u64::from(is_poly_binder(map));
            for (k, item) in map.iter_mut() {
                let item_space = space.field(k);
                let next_binder = if k == "skip_binder" {
                    binder_depth + bump
                } else {
                    binder_depth
                };
                substitute_clauses_at(
                    item,
                    llbc,
                    trait_refs,
                    item_space,
                    Some(k),
                    depth + 1,
                    next_binder,
                );
            }
        }
        _ => {}
    }
}

/// Resolved body of a dedup wrapper when that body mentions a depth-0
/// `Clause`. `binder_depth` is the wrapper's own depth: the body sits
/// where the wrapper does, so a clause under the binders already entered
/// is counted from there. `None` when `v` is not a wrapper or the body has
/// no such clause.
fn indirect_body_with_clause(
    v: &Value,
    llbc: &Llbc,
    space: Space,
    binder_depth: u64,
) -> Option<Value> {
    let body = indirect_body(v, llbc, space)?;
    if mentions_own_clause_at(&body, llbc, space, None, 0, binder_depth) {
        Some(body)
    } else {
        None
    }
}

/// Charon type expression spelled from declaration names. Extraction-local
/// ids are followed (`Deduplicated`, `Value`) or replaced by
/// `name_path`, never printed.
///
/// `expand_aliases` peels `type T = U` at every nesting level so a residual
/// suffix matches rustc `type_name`. Other callers pass `false`.
pub(crate) fn spec_type_name(v: &Value, llbc: &Llbc, depth: usize, expand_aliases: bool) -> String {
    if depth > 32 {
        return "deep".to_string();
    }
    if let Some(obj) = v.as_object()
        && is_poly_binder(obj)
        && let Some(inner) = obj.get("skip_binder")
    {
        return spec_type_name(inner, llbc, depth + 1, expand_aliases);
    }
    if let Some(obj) = v.as_object()
        && obj.len() == 1
    {
        if let Some(id) = obj.get("Deduplicated").and_then(Value::as_u64) {
            return match llbc.dedup_body(id) {
                Some(body) => spec_type_name(body, llbc, depth + 1, expand_aliases),
                None => "?dedup".to_string(),
            };
        }
        if let Some(arr) = obj.get("Value").and_then(Value::as_array)
            && arr.len() == 2
        {
            return spec_type_name(&arr[1], llbc, depth + 1, expand_aliases);
        }
    }
    if let Some(index) = v.pointer("/TypeVar/Bound/1").and_then(Value::as_u64) {
        return format!("v{index}");
    }
    if let Some(index) = type_var_index(v) {
        return format!("v{index}");
    }
    let Some(obj) = v.as_object() else {
        return canonical_type_json(v, llbc, depth);
    };
    if let Some(scalar) = obj.get("Scalar") {
        return crate::front::mir::charon_literal_to_ast_string(scalar);
    }
    if let Some(r) = obj.get("Ref") {
        return spec_ref(r, llbc, depth, expand_aliases);
    }
    if let Some(rp) = obj.get("RawPtr") {
        return spec_raw_ptr(rp, llbc, depth, expand_aliases);
    }
    if let Some(adt) = obj.get("Adt").and_then(Value::as_object) {
        if expand_aliases
            && let Some(def_id) = crate::front::mir::type_decl_ref_adt_id(adt)
            && let Some(td) = llbc.type_by_id(def_id)
            && let majit_charon_reader::ullbc::TypeDeclKind::Alias(body) = &td.kind
        {
            let node = body.get("aliased_ty").unwrap_or(body);
            return spec_type_name(node, llbc, depth + 1, expand_aliases);
        }
        return spec_adt(adt, llbc, depth, expand_aliases);
    }
    if let Some(arr) = obj.get("Array").and_then(Value::as_array) {
        return spec_array_pair(arr, llbc, depth, expand_aliases);
    }
    if let Some(elem) = obj
        .get("Slice")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        return format!(
            "[{}]",
            spec_type_name(elem, llbc, depth + 1, expand_aliases)
        );
    }
    if let Some(fnptr) = obj.get("FnPtr") {
        return spec_fn_ptr(fnptr, llbc, depth, expand_aliases);
    }
    // Associated-type projection. `charon_type_value_to_ast_string` resolves
    // a unique impl to the bound type and otherwise keeps `??TraitType`.
    // Dumping the Charon JSON here is not a Rust path: residual shims
    // turbofish it into generated source.
    if let Some(arr) = obj.get("TraitType").and_then(Value::as_array)
        && arr.len() == 3
    {
        if let Some(rendered) =
            crate::front::mir::resolve_trait_assoc_type(&arr[0], &arr[1], llbc, depth)
            && !rendered.starts_with('?')
        {
            return rendered;
        }
        return "?TraitType".to_string();
    }
    canonical_type_json(v, llbc, depth)
}

/// A const generic is a `ConstantExpr`: an integer literal spells its
/// decimal value, any other kind its canonical JSON.
fn spec_const_name(v: &Value, llbc: &Llbc, depth: usize) -> String {
    if let Some(n) = llbc.const_expr_literal(v).as_ref().and_then(scalar_decimal) {
        return n;
    }
    match llbc.const_expr_kind(v) {
        Some(kind) => canonical_type_json(&kind, llbc, depth),
        None => canonical_type_json(v, llbc, depth),
    }
}

fn spec_trait_ref_name(v: &Value, llbc: &Llbc) -> String {
    let mut path = Vec::new();
    match ref_class(v, llbc, &mut path) {
        RefClass::TraitImpl => {
            let Some(resolved) = resolve_trait_ref(v, llbc, &mut path) else {
                return "x".to_string();
            };
            let Some(id) = trait_impl_id(&resolved, llbc, &mut path) else {
                return "x".to_string();
            };
            render_trait_impl(llbc, id).unwrap_or_else(|| "x".to_string())
        }
        RefClass::Clause | RefClass::Other => "b".to_string(),
    }
}

/// An `Ident` path segment: `name#N` when the disambiguator is nonzero.
pub(crate) fn spec_ident_name(name: &str, disambiguator: u64) -> String {
    if disambiguator > 0 {
        format!("{name}#{disambiguator}")
    } else {
        name.to_string()
    }
}

/// The function's name with each impl segment spelled by what it
/// implements. `name_path` renders every impl block as `<Impl>`, so two
/// methods of the same name in sibling impls share it.
fn spec_fn_name(meta: &majit_charon_reader::ullbc::ItemMeta, llbc: &Llbc) -> String {
    use majit_charon_reader::ullbc::NameSeg;
    let segs = meta
        .template_name()
        .map(|seg| match seg {
            NameSeg::Ident {
                ident: (name, disambiguator),
            } => spec_ident_name(name, *disambiguator),
            NameSeg::Impl {
                trait_id,
                skip_binder,
            } => {
                if let Some(id) = trait_id {
                    let name = render_trait_impl(llbc, *id).unwrap_or_else(|| "?".to_string());
                    format!("<impl {name}>")
                } else if let Some(skip_binder) = skip_binder {
                    format!("<impl {}>", spec_type_name(skip_binder, llbc, 0, false))
                } else {
                    "<Impl>".to_string()
                }
            }
            NameSeg::Builtin { kind, n } => {
                canonical_type_json(&serde_json::json!({"Builtin": [kind, n]}), llbc, 0)
            }
            other => {
                if let Some(label) = majit_charon_reader::ullbc::builtin_path_label(other) {
                    label
                } else {
                    format!("<{}>", other.first_key_label())
                }
            }
        })
        .collect::<Vec<_>>();
    segs.join("::")
}

pub(crate) fn render_trait_impl(llbc: &Llbc, impl_id: u64) -> Option<String> {
    render_trait_impl_at(llbc, impl_id, 0)
}

fn render_trait_impl_at(llbc: &Llbc, impl_id: u64, depth: usize) -> Option<String> {
    let row = llbc.trait_impls_raw().get(impl_id as usize)?;
    let impl_trait = row.get("impl_trait")?;
    let trait_id = impl_trait.get("id")?.as_u64()?;
    let name = llbc.trait_by_id(trait_id)?.item_meta.name_path_str();
    let types = impl_trait
        .pointer("/generics/types")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|ty| spec_type_name(ty, llbc, depth + 1, false))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let consts = impl_trait
        .pointer("/generics/const_generics")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|cg| spec_const_name(cg, llbc, depth + 1))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    Some(format!("{name}{}", angle_args(&types, &consts)))
}

/// Self type, trait UFCS path, and parent type-arg count for a FunDecl
/// that Charon names with an `Impl` segment. Free functions leave the
/// Options empty and `impl_type_argc` 0.
pub(crate) struct FnaddrImplMeta {
    pub impl_self_ty: Option<String>,
    pub impl_trait: Option<String>,
    pub impl_type_argc: usize,
}

pub(crate) fn fnaddr_impl_meta(fd: &FunDecl, llbc: &Llbc) -> FnaddrImplMeta {
    let segs: Vec<&NameSeg> = fd.item_meta.template_name().collect();
    let Some(NameSeg::Impl {
        trait_id,
        skip_binder,
    }) = segs.get(segs.len().saturating_sub(2)).cloned()
    else {
        return FnaddrImplMeta {
            impl_self_ty: None,
            impl_trait: None,
            impl_type_argc: 0,
        };
    };
    let self_ty_value = skip_binder.as_deref().or_else(|| {
        trait_id.and_then(|id| {
            llbc.trait_impls_raw()
                .get(id as usize)?
                .pointer("/impl_trait/generics/types/0")
        })
    });
    let impl_self_ty = self_ty_value.map(|ty| spec_type_name(ty, llbc, 0, false));
    let impl_type_argc = self_ty_value
        .map(|ty| depth0_type_var_argc(ty, llbc))
        .unwrap_or(0);
    let impl_trait =
        trait_id.and_then(|id| trait_ufcs_path_without_self(llbc, id, impl_self_ty.as_deref()));
    FnaddrImplMeta {
        impl_self_ty,
        impl_trait,
        impl_type_argc,
    }
}

/// Charon puts Self as the first trait type argument on many impls
/// (`DictStrategy<ModuleDictStrategy>`). UFCS wants `<Type as Trait>`
/// or `<Type as Trait<Args>>` without that Self.
fn trait_ufcs_path_without_self(
    llbc: &Llbc,
    impl_id: u64,
    _self_ty: Option<&str>,
) -> Option<String> {
    let row = llbc.trait_impls_raw().get(impl_id as usize)?;
    let impl_trait = row.get("impl_trait")?;
    let trait_id = impl_trait.get("id")?.as_u64()?;
    let name = llbc.trait_by_id(trait_id)?.item_meta.name_path();
    let types = impl_trait
        .pointer("/generics/types")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|ty| spec_type_name(ty, llbc, 0, false))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let consts = impl_trait
        .pointer("/generics/const_generics")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|cg| spec_const_name(cg, llbc, 0))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    // Charon stores Self as types[0] on TraitDeclRef. UFCS is
    // `<Self as Trait<Args>>`; drop that Self even when the skip_binder
    // spelling does not string-equal the first arg.
    let types = match types.split_first() {
        Some((_, rest)) => rest.to_vec(),
        None => types,
    };
    Some(format!(
        "{}{}",
        public_trait_name(&name),
        angle_args(&types, &consts)
    ))
}

/// Charon's `item_meta.name_path()` for a trait is the defining module
/// (`core::ops::drop::Drop`). The defining module is often private; the
/// parent re-export (`core::ops::Drop`) is what a sibling fragment can name.
fn public_trait_name(path: &str) -> String {
    let mut segs: Vec<&str> = path.split("::").filter(|s| !s.is_empty()).collect();
    // `core::ops::drop::Drop` → `core::ops::Drop`. Leave
    // `core::borrow::Borrow` intact (`core::Borrow` is not a path).
    if segs.len() >= 4 {
        let last = segs[segs.len() - 1];
        let parent = segs[segs.len() - 2];
        let grand = segs[segs.len() - 3];
        if grand == "ops" && parent.eq_ignore_ascii_case(last) {
            segs.remove(segs.len() - 2);
        }
    }
    segs.join("::")
}

fn depth0_type_var_argc(v: &Value, llbc: &Llbc) -> usize {
    let mut max: Option<usize> = None;
    collect_depth0_type_var_indices(v, llbc, 0, &mut max);
    max.map(|m| m + 1).unwrap_or(0)
}

fn collect_depth0_type_var_indices(v: &Value, llbc: &Llbc, depth: usize, max: &mut Option<usize>) {
    if depth > 64 {
        return;
    }
    if let Some(index) = type_var_index(v) {
        *max = Some(max.map_or(index, |m| m.max(index)));
        return;
    }
    if let Some(obj) = v.as_object()
        && obj.len() == 1
        && let Some(id) = obj.get("Deduplicated").and_then(Value::as_u64)
        && let Some(body) = llbc.dedup_body(id)
    {
        collect_depth0_type_var_indices(body, llbc, depth + 1, max);
        return;
    }
    if let Some(obj) = v.as_object()
        && is_poly_binder(obj)
        && let Some(inner) = obj.get("skip_binder")
    {
        collect_depth0_type_var_indices(inner, llbc, depth + 1, max);
        return;
    }
    match v {
        Value::Array(items) => {
            for item in items {
                collect_depth0_type_var_indices(item, llbc, depth + 1, max);
            }
        }
        Value::Object(map) => {
            for item in map.values() {
                collect_depth0_type_var_indices(item, llbc, depth + 1, max);
            }
        }
        _ => {}
    }
}

fn spec_ref(r: &Value, llbc: &Llbc, depth: usize, expand_aliases: bool) -> String {
    let (ty, kind) = if let Some(arr) = r.as_array() {
        (arr.get(1), arr.get(2).and_then(Value::as_str))
    } else if let Some(obj) = r.as_object() {
        (obj.get("ty"), obj.get("kind").and_then(Value::as_str))
    } else {
        return canonical_type_json(r, llbc, depth);
    };
    let Some(ty) = ty else {
        return "ref".to_string();
    };
    let inner = spec_type_name(ty, llbc, depth + 1, expand_aliases);
    if kind.is_some_and(|k| k.eq_ignore_ascii_case("Mut")) {
        format!("&mut {inner}")
    } else {
        format!("&{inner}")
    }
}

fn spec_raw_ptr(rp: &Value, llbc: &Llbc, depth: usize, expand_aliases: bool) -> String {
    let (ty, kind) = if let Some(arr) = rp.as_array().filter(|arr| arr.len() == 2) {
        (arr.first(), arr.get(1).and_then(Value::as_str))
    } else if let Some(obj) = rp.as_object() {
        (
            obj.get("ty").or_else(|| obj.get("inner")),
            obj.get("kind")
                .or_else(|| obj.get("mutability"))
                .and_then(Value::as_str),
        )
    } else {
        return canonical_type_json(rp, llbc, depth);
    };
    let Some(ty) = ty else {
        return "rawptr".to_string();
    };
    let inner = spec_type_name(ty, llbc, depth + 1, expand_aliases);
    if kind.is_some_and(|k| k.eq_ignore_ascii_case("Mut")) {
        format!("*mut {inner}")
    } else {
        format!("*const {inner}")
    }
}

fn spec_adt(
    adt: &serde_json::Map<String, Value>,
    llbc: &Llbc,
    depth: usize,
    expand_aliases: bool,
) -> String {
    let (types, consts) = crate::front::mir::type_decl_ref_generics(adt, llbc)
        .and_then(Value::as_object)
        .map(|args| spec_generic_args(args, llbc, depth, expand_aliases))
        .unwrap_or_default();
    let tref = Value::Object(adt.clone());
    if crate::front::mir::type_decl_ref_builtin(&tref) == Some("Tuple") {
        return match types.as_slice() {
            [] => "()".to_string(),
            [one] => format!("({one},)"),
            many => format!("({})", many.join(",")),
        };
    }
    if let Some(builtin) = adt.get("builtin").filter(|b| !b.is_null()) {
        return spec_builtin(builtin, &types, &consts);
    }
    if let Some(def_id) = crate::front::mir::type_decl_ref_adt_id(adt) {
        let td = llbc.type_by_id(def_id);
        let name = td
            .map(|td| td.item_meta.name_path())
            .unwrap_or_else(|| "?adt".to_string());
        // A monomorphized ADT is referenced with no arguments; its own
        // `Instantiated` segment carries them, so an instance spells the
        // same with or without Charon's monomorphization.
        let (types, consts) = match td
            .and_then(|td| td.item_meta.instantiation())
            .and_then(Value::as_object)
        {
            Some(args) if types.is_empty() && consts.is_empty() => {
                spec_generic_args(args, llbc, depth, expand_aliases)
            }
            _ => (types, consts),
        };
        return format!("{name}{}", angle_args(&types, &consts));
    }
    canonical_type_json(&Value::Object(adt.clone()), llbc, depth)
}

/// The spelled `types` and `const_generics` of a `GenericArgs`.
fn spec_generic_args(
    args: &serde_json::Map<String, Value>,
    llbc: &Llbc,
    depth: usize,
    expand_aliases: bool,
) -> (Vec<String>, Vec<String>) {
    let items = |key: &str| {
        args.get(key)
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    };
    let types = items("types")
        .iter()
        .map(|ty| spec_type_name(ty, llbc, depth + 1, expand_aliases))
        .collect();
    let consts = items("const_generics")
        .iter()
        .map(|cg| spec_const_name(cg, llbc, depth + 1))
        .collect();
    (types, consts)
}

/// `builtin` is the `TypeDeclRef` tag: `"Box"` or `"Str"` (tuples are
/// spelled by the caller).
fn spec_builtin(builtin: &Value, types: &[String], consts: &[String]) -> String {
    match builtin.as_str() {
        Some("Box") => format!("Box{}", angle_args(types, consts)),
        Some("Str") => "str".to_string(),
        Some(other) => format!("builtin_{other}{}", angle_args(types, consts)),
        None => format!("builtin{}", angle_args(types, consts)),
    }
}

fn spec_array_pair(arr: &[Value], llbc: &Llbc, depth: usize, expand_aliases: bool) -> String {
    if arr.len() == 3 {
        let elem = spec_type_name(&arr[0], llbc, depth + 1, expand_aliases);
        let len = crate::front::mir::charon_array_len_to_string(&arr[1], llbc);
        format!("[{elem};{len}]")
    } else {
        canonical_type_json(&Value::Array(arr.to_vec()), llbc, depth)
    }
}

fn spec_fn_ptr(fnptr: &Value, llbc: &Llbc, depth: usize, expand_aliases: bool) -> String {
    let Some(sig) = fnptr.get("skip_binder").unwrap_or(fnptr).as_object() else {
        return "fn".to_string();
    };
    let inputs = sig
        .get("inputs")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|ty| spec_type_name(ty, llbc, depth + 1, expand_aliases))
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default();
    let output = sig
        .get("output")
        .map(|ty| spec_type_name(ty, llbc, depth + 1, expand_aliases))
        .unwrap_or_else(|| "()".to_string());
    if sig.get("is_unsafe").and_then(Value::as_bool) == Some(true) {
        format!("unsafe fn({inputs}) -> {output}")
    } else {
        format!("fn({inputs}) -> {output}")
    }
}

/// A function-item type, spelled as that item's path (`#N` included) plus
/// the `FnDef` node's generic arguments. Nested `FnDef` / `FnPtr` args
/// reuse [`spec_type_name`]. Display [`spec_type_name`] keeps the canonical
/// JSON of a `FnDef` node; identity ([`crate::front::mir::identity_type_value`])
/// uses this path.
pub(crate) fn spec_fn_def(
    fndef: &Value,
    llbc: &Llbc,
    depth: usize,
    expand_aliases: bool,
) -> String {
    let inner = fndef.get("skip_binder").unwrap_or(fndef);
    let path = inner
        .get("kind")
        .and_then(|kind| kind.get("Fun"))
        .and_then(Value::as_u64)
        .and_then(|id| llbc.fn_by_id(id))
        .map(|fd| spec_fn_item_path(&fd.item_meta, llbc, depth, expand_aliases))
        .unwrap_or_else(|| "FnDef".to_string());
    let (types, consts) = inner
        .get("generics")
        .and_then(Value::as_object)
        .map(|args| spec_generic_args(args, llbc, depth, expand_aliases))
        .unwrap_or_default();
    format!("{path}{}", angle_args(&types, &consts))
}

/// Name-segment path of a function item named by a `FnDef` type.
/// Instantiated wrappers are omitted; the `FnDef` node's generics are
/// appended by [`spec_fn_def`].
fn spec_fn_item_path(
    meta: &majit_charon_reader::ullbc::ItemMeta,
    llbc: &Llbc,
    depth: usize,
    expand_aliases: bool,
) -> String {
    use majit_charon_reader::ullbc::NameSeg;
    meta.template_name()
        .filter_map(|seg| match seg {
            NameSeg::Ident {
                ident: (name, disambiguator),
            } => Some(spec_ident_name(name, *disambiguator)),
            NameSeg::Impl {
                trait_id,
                skip_binder,
            } => {
                let inner = if let Some(id) = trait_id {
                    render_trait_impl_at(llbc, *id, depth).unwrap_or_else(|| "?".to_string())
                } else if let Some(skip_binder) = skip_binder {
                    spec_type_name(skip_binder, llbc, depth + 1, expand_aliases)
                } else {
                    "Impl".to_string()
                };
                Some(format!("<impl {inner}>"))
            }
            NameSeg::Instantiated { .. } => None,
            other => {
                if let Some(label) = majit_charon_reader::ullbc::builtin_path_label(other) {
                    Some(label)
                } else {
                    Some(format!("<{}>", other.first_key_label()))
                }
            }
        })
        .collect::<Vec<_>>()
        .join("::")
}

fn angle_args(types: &[String], consts: &[String]) -> String {
    if types.is_empty() && consts.is_empty() {
        return String::new();
    }
    let mut args = types.to_vec();
    args.extend(consts.iter().cloned());
    format!("<{}>", args.join(","))
}

/// The decimal of a `{"Scalar": {"Signed" | "Unsigned": [width, n]}}` literal.
fn scalar_decimal(v: &Value) -> Option<String> {
    let scalar = v.get("Scalar")?.as_object()?;
    let n = ["Unsigned", "Signed"]
        .iter()
        .find_map(|key| scalar.get(*key)?.as_array()?.last())?;
    n.as_str()
        .map(str::to_string)
        .or_else(|| n.as_u64().map(|n| n.to_string()))
}

fn canonical_type_json(v: &Value, llbc: &Llbc, depth: usize) -> String {
    resolve_decl_ids(v, llbc, Space::Ty, None, depth).to_string()
}

/// Compact JSON with `Deduplicated` / `Value` followed and every
/// ADT, trait, impl and fun id replaced by that declaration's `name_path`.
fn resolve_decl_ids(
    v: &Value,
    llbc: &Llbc,
    space: Space,
    key: Option<&str>,
    depth: usize,
) -> Value {
    if depth > 64 {
        return Value::String("deep".into());
    }
    if let Some(obj) = v.as_object()
        && obj.len() == 1
    {
        if let Some(id) = obj.get("Deduplicated").and_then(Value::as_u64) {
            return match space.dedup_body(llbc, id) {
                Some(body) => resolve_decl_ids(body, llbc, space, None, depth + 1),
                None => Value::String("?dedup".into()),
            };
        }
        if let Some(arr) = obj.get("Value").and_then(Value::as_array)
            && arr.len() == 2
        {
            return resolve_decl_ids(&arr[1], llbc, space, None, depth + 1);
        }
        if let Some(id) = obj.get("Adt").and_then(Value::as_u64) {
            return Value::String(type_path(llbc, id));
        }
        if let Some(id) = obj.get("Fun").and_then(Value::as_u64) {
            return Value::String(fun_path(llbc, id));
        }
    }
    match v {
        Value::Array(items) => Value::Array(
            items
                .iter()
                .enumerate()
                .map(|(i, item)| {
                    resolve_decl_ids(item, llbc, space.element(key, i), None, depth + 1)
                })
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (key, child) in map {
                let replaced = match key.as_str() {
                    "TraitImpl" => resolve_trait_impl_value(child, llbc, space, depth),
                    "id" if child.as_u64().is_some() => {
                        Value::String(decl_path(llbc, child.as_u64().unwrap()))
                    }
                    "Adt" if child.as_u64().is_some() => {
                        Value::String(type_path(llbc, child.as_u64().unwrap()))
                    }
                    "Fun" | "Regular" if child.as_u64().is_some() => {
                        Value::String(fun_path(llbc, child.as_u64().unwrap()))
                    }
                    "Trait" if child.as_u64().is_some() => {
                        let id = child.as_u64().unwrap();
                        Value::String(
                            llbc.trait_by_id(id)
                                .map(|td| td.item_meta.name_path())
                                .or_else(|| render_trait_impl(llbc, id))
                                .unwrap_or_else(|| "?".to_string()),
                        )
                    }
                    "trait_decl_id" if child.as_u64().is_some() => Value::String(
                        llbc.trait_by_id(child.as_u64().unwrap())
                            .map(|td| td.item_meta.name_path())
                            .unwrap_or_else(|| "?".to_string()),
                    ),
                    _ => resolve_decl_ids(child, llbc, space.field(key), Some(key), depth + 1),
                };
                out.insert(key.clone(), replaced);
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn type_path(llbc: &Llbc, id: u64) -> String {
    llbc.type_by_id(id)
        .map(|td| td.item_meta.name_path())
        .unwrap_or_else(|| "?".to_string())
}

fn fun_path(llbc: &Llbc, id: u64) -> String {
    llbc.fn_by_id(id)
        .map(|fd| fd.item_meta.name_path())
        .unwrap_or_else(|| "?".to_string())
}

fn decl_path(llbc: &Llbc, id: u64) -> String {
    if let Some(td) = llbc.trait_by_id(id) {
        return td.item_meta.name_path();
    }
    if let Some(td) = llbc.type_by_id(id) {
        return td.item_meta.name_path();
    }
    if let Some(fd) = llbc.fn_by_id(id) {
        return fd.item_meta.name_path();
    }
    render_trait_impl(llbc, id).unwrap_or_else(|| "?".to_string())
}

fn canon_key(fn_name: &str, traits: &[String], types: &[String], consts: &[String]) -> String {
    let mut out = String::new();
    let fn_part = [fn_name.to_string()];
    push_group(&mut out, "fn", &fn_part);
    push_group(&mut out, "tr", traits);
    push_group(&mut out, "ty", types);
    push_group(&mut out, "cg", consts);
    out
}

fn resolve_trait_impl_value(v: &Value, llbc: &Llbc, space: Space, depth: usize) -> Value {
    let Some(obj) = v.as_object() else {
        return resolve_decl_ids(v, llbc, space, None, depth + 1);
    };
    let mut out = serde_json::Map::new();
    for (key, child) in obj {
        if key == "id"
            && let Some(id) = child.as_u64()
        {
            let name = render_trait_impl(llbc, id).unwrap_or_else(|| "?".to_string());
            out.insert(key.clone(), Value::String(name));
            continue;
        }
        out.insert(
            key.clone(),
            resolve_decl_ids(child, llbc, space.field(key), Some(key), depth + 1),
        );
    }
    Value::Object(out)
}

fn push_group(out: &mut String, label: &str, parts: &[String]) {
    out.push_str(label);
    out.push('#');
    out.push_str(&parts.len().to_string());
    for part in parts {
        out.push('\u{1f}');
        out.push_str(&part.len().to_string());
        out.push(':');
        out.push_str(part);
    }
    out.push('\u{1e}');
}

fn readable_type_leaves(rendered: &[String]) -> String {
    if rendered.is_empty() {
        return String::new();
    }
    let joined = rendered
        .iter()
        .map(|name| type_leaf(name))
        .collect::<Vec<_>>()
        .join("_");
    if joined.is_empty() {
        return String::new();
    }
    let mut readable = crate::tool::sourcetools::valid_identifier(&joined);
    readable.truncate(48);
    readable
}

/// Last path segment of a rendered type, with a trailing generic list dropped.
fn type_leaf(rendered: &str) -> String {
    let segment = rendered.rsplit("::").next().unwrap_or(rendered);
    match segment.find('<') {
        Some(at) => segment[..at].to_string(),
        None => segment.to_string(),
    }
}

/// 64-bit FNV-1a. Not `DefaultHasher`: the seed must not depend on the process.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100000001b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_charon_reader::ullbc::TyRef;
    use serde_json::json;

    fn empty_llbc() -> Llbc {
        Llbc::from_slice(
            br#"{"charon_version":"t","has_errors":false,"translated":{"crate_name":"c","fun_decls":[],"files":[]}}"#,
        )
        .expect("empty llbc")
    }

    #[test]
    fn parent_clause_instantiates_impl_arguments() {
        let poly = |v: Value| json!({"regions": [], "skip_binder": v});
        let concrete_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let concrete = poly(json!({"kind": {"TraitImpl": {"id": 1, "generics": {
            "types": [concrete_ty], "const_generics": [usize_const("4")], "trait_refs": []
        }}}}));
        let clause = |d| poly(json!({"kind": {"Clause": [{"Bound": [d, 0]}, {"regions": []}]}}));
        let inherited = poly(json!({"kind": {"TraitImpl": {"id": 1, "generics": {
            "types": [{"TypeVar": {"Bound": [1, 0]}}],
            "const_generics": [[{"Var": {"Bound": [1, 0]}}, {"Scalar": {"Integer": {"Unsigned": "Usize"}}}]],
            "trait_refs": [clause(2)]
        }}}}));
        // `impl_method_fn_id` reads `Llbc::trait_impl_methods`. That table
        // is harvested at deserialize (`TraitImplRow`) and `methods` is
        // stripped from the JSON row.
        let llbc = Llbc::from_slice(
            json!({
                "charon_version": "t",
                "has_errors": false,
                "translated": {
                    "crate_name": "c",
                    "fun_decls": [],
                    "files": [],
                    "trait_impls": [
                        // `parent_args_match_impl` reads the lens by `def_id`
                        // (`trait_impl_generics_of_def`), not by row index.
                        {
                            "def_id": 0,
                            "generics": {
                                "regions": [],
                                "types": [{"index": 0, "name": "T"}],
                                "const_generics": [{"index": 0, "name": "N"}],
                                "trait_clauses": [{
                                    "clause_id": 0,
                                    "origin": "WhereClauseOnImpl",
                                    "trait_": {
                                        "regions": [],
                                        "skip_binder": {
                                            "id": 1,
                                            "generics": {
                                                "types": [{"TypeVar": {"Bound": [1, 0]}}],
                                                "const_generics": []
                                            }
                                        }
                                    }
                                }]
                            },
                            "impl_trait": {"id": 0},
                            "implied_trait_refs": [clause(1), inherited]
                        },
                        {
                            "def_id": 1,
                            "impl_trait": {"id": 1},
                            "methods": [{"kind": {"TraitMethod": [10, 0]}, "skip_binder": {"id": 42}}]
                        }
                    ]
                }
            })
            .to_string()
            .as_bytes(),
        )
        .expect("fixture llbc");
        let templates = llbc.file.translated.trait_impls.clone();
        let parent = |index, proof: Value| {
            json!([
                {"kind": {"ParentClause": [poly(json!({"kind": {"TraitImpl": {
                    "id": 0, "generics": {"types": [concrete_ty], "const_generics": [usize_const("4")], "trait_refs": [proof]}
                }}})), index, {"regions": []}]}}, 0
            ])
        };
        for index in [0, 1] {
            let payload = parent(index, concrete.clone());
            let (target, args) =
                trait_impl_method(&payload, &llbc).expect("concrete inherited method");
            assert_eq!(target, 42);
            assert_eq!(args["types"], json!([concrete_ty]));
            assert_eq!(args["const_generics"], json!([usize_const("4")]));
            if index == 1 {
                assert_eq!(args["trait_refs"], json!([concrete]));
            }
        }
        assert!(trait_impl_method(&parent(0, clause(1)), &llbc).is_none());
        assert_eq!(llbc.file.translated.trait_impls, templates);
    }

    #[test]
    fn concrete_type_args_accepts_only_locally_bound_dyn_variables() {
        let llbc = empty_llbc();
        let dyn_ty = |var: Value| {
            json!({"Value": [20, {"DynTrait": {"binder": {
                "kind": "Dyn",
                "params": {"types": [{"index": 0, "name": "_dyn"}], "const_generics": [],
                    "trait_clauses": [{"trait_": {"regions": [], "skip_binder": {
                        "id": 0, "generics": {"types": [{"Value": [21, var]}]}
                    }}}]},
                "skip_binder": {"Value": [22, {"TypeVar": {"Bound": [0, 0]}}]}
            }}}]})
        };
        let closed = dyn_ty(json!({"TypeVar": {"Bound": [1, 0]}}));
        assert!(concrete_type_args(&json!({"types": [closed]}), &llbc).is_some());
        for var in [
            json!({"TypeVar": {"Bound": [2, 0]}}),
            json!({"TypeVar": {"Bound": [1, 1]}}),
            json!({"TypeVar": {"Free": 0}}),
        ] {
            assert!(concrete_type_args(&json!({"types": [dyn_ty(var)]}), &llbc).is_none());
        }
        let region_only = json!({"regions": [], "skip_binder": {"TypeVar": {"Bound": [0, 0]}}});
        assert!(concrete_type_args(&json!({"types": [region_only]}), &llbc).is_none());
        assert!(
            concrete_type_args(
                &json!({"const_generics": [[{"Var": {"Bound": [0, 0]}}, {}]]}),
                &llbc
            )
            .is_none()
        );
        assert!(
            contains_depth0_var(&closed, &llbc, Space::Ty, None, 0),
            "substitution must still expose local variables"
        );
    }

    fn usize_const(n: &str) -> Value {
        json!([
            {"Integer": {"Unsigned": ["Usize", n]}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ])
    }

    fn generic_id_llbc() -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["fixture", 0]}, {"Ident": ["id", 0]}],
                        "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}},
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {
                        "is_unsafe": false,
                        "inputs": [{"TypeVar": {"Bound": [0, 0]}}],
                        "output": {"TypeVar": {"Bound": [0, 0]}}
                    },
                    "generics": {
                        "regions": [],
                        "types": [{"index": 0, "name": "T"}],
                        "const_generics": [],
                        "trait_clauses": []
                    },
                    "body": null
                }],
                "files": []
            }
        });
        Llbc::from_slice(file.to_string().as_bytes()).expect("generic id fixture")
    }

    #[test]
    fn binding_cache_identity_splits_generic_instantiations() {
        let llbc = generic_id_llbc();
        let fd = llbc.fn_by_id(0).expect("id");
        let i64_g = json!({
            "regions": [],
            "types": [{"Scalar": {"Integer": {"Signed": "I64"}}}],
            "const_generics": [],
            "trait_refs": []
        });
        let u64_g = json!({
            "regions": [],
            "types": [{"Scalar": {"Integer": {"Unsigned": "U64"}}}],
            "const_generics": [],
            "trait_refs": []
        });
        let bindings = BindingKey::all_one();
        let (k_i64, spec_i64) = binding_cache_identity(fd, &llbc, bindings.clone(), Some(&i64_g));
        let (k_u64, spec_u64) = binding_cache_identity(fd, &llbc, bindings, Some(&u64_g));
        assert_ne!(k_i64.leaf, k_u64.leaf, "spec_leaf names the type args");
        assert_ne!(k_i64, k_u64);
        assert!(spec_i64.is_some() && spec_u64.is_some());
    }

    #[test]
    fn switch_data_branches_are_read_from_the_const_table() {
        // `Switch.data.branches[i][0]` is a ConstantExpr. Its Deduplicated
        // id is a const-table id, not a type-table id.
        assert_eq!(Space::Ty.element(Some("branches"), 0), Space::Const);
        assert_eq!(Space::Ty.element(Some("branches"), 3), Space::Const);
    }
    /// `fn f<const N: usize>()` at `N = 4` and `N = 8` is two graphs.
    #[test]
    fn spec_leaf_distinguishes_const_generic_values() {
        let llbc = empty_llbc();
        let generics = |n: &str| json!({"regions": [], "types": [], "const_generics": [usize_const(n)], "trait_refs": []});
        let four = spec_leaf("f", 7, &generics("4"), &llbc);
        let eight = spec_leaf("f", 7, &generics("8"), &llbc);
        assert_ne!(four, eight);
        assert_eq!(four, spec_leaf("f", 7, &generics("4"), &llbc));
    }

    #[test]
    fn spec_leaf_without_const_generics_keeps_its_name() {
        let llbc = empty_llbc();
        let generics = json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
        let name = spec_leaf("f", 7, &generics, &llbc);
        assert!(name.starts_with("f__spec_"), "{name}");
        let hash = name.strip_prefix("f__spec_").unwrap();
        assert_eq!(hash.len(), 16, "{name}");
        assert!(hash.chars().all(|c| c.is_ascii_hexdigit()), "{name}");
        assert_eq!(name, spec_leaf("f", 7, &generics, &llbc));
    }

    #[test]
    fn unspecialized_leaf_strips_the_spec_key_only() {
        let llbc = empty_llbc();
        let generics = json!({"regions": [], "types": [], "const_generics": [usize_const("4")], "trait_refs": []});
        let leaf = spec_leaf("zero_division", 42, &generics, &llbc);
        assert!(leaf.starts_with("zero_division__spec_"), "{leaf}");
        assert_eq!(unspecialized_leaf(&leaf), "zero_division");
        assert_eq!(unspecialized_leaf("zero_division"), "zero_division");
        assert_eq!(unspecialized_leaf("a__sb_c"), "a__sb_c");
        assert_eq!(
            template_callable_leaf("conditional_call3__spec_deadbeefdeadbeef"),
            "conditional_call3"
        );
        assert_eq!(
            template_callable_leaf("conditional_call3__inst_PyObjectRef_i64_bool"),
            "conditional_call3"
        );
        assert_eq!(
            template_callable_leaf("conditional_call3::<A, B, C>"),
            "conditional_call3"
        );
        assert_eq!(
            template_callable_leaf("conditional_call3<A, B, C>"),
            "conditional_call3"
        );
        assert_eq!(
            template_callable_leaf("conditional_call3"),
            "conditional_call3"
        );
    }

    /// The same instantiation through a `Deduplicated` id and inline is one leaf.
    #[test]
    fn spec_leaf_dedup_matches_inline_body() {
        let inline = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 1,
                    "item_meta": {
                        "name": [{"Ident": ["fixture", 0]}, {"Ident": ["f", 0]}],
                        "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}},
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {
                        "is_unsafe": false,
                        "inputs": [],
                        "output": {"Value": [7, inline]}
                    },
                    "body": null
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let dedup = json!({"Deduplicated": 7});
        assert_eq!(
            spec_type_name(&inline, &llbc, 0, false),
            spec_type_name(&dedup, &llbc, 0, false)
        );
        let inline_g = json!({"types": [inline], "trait_refs": [], "const_generics": []});
        let dedup_g = json!({"types": [dedup], "trait_refs": [], "const_generics": []});
        assert_eq!(
            spec_leaf("f", 1, &inline_g, &llbc),
            spec_leaf("f", 1, &dedup_g, &llbc)
        );
    }

    /// A Charon-monomorphized copy is named the way a clause-specialized
    /// copy of the same instance is.
    #[test]
    fn monomorphized_copy_takes_the_spec_leaf_of_its_template() {
        let ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let args = json!({"regions": [], "types": [ty], "trait_refs": [], "const_generics": []});
        let decl = |def_id: u64, name: Value, body: Value| {
            json!({
                "def_id": def_id,
                "item_meta": {
                    "name": name,
                    "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}},
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "signature": {"is_unsafe": false, "inputs": [], "output": ty},
                "body": body
            })
        };
        let unstructured = json!({"Unstructured": null});
        let template = json!([{"Ident": ["fixture", 0]}, {"Ident": ["m", 0]}, {"Ident": ["f", 0]}]);
        let mut instance = template.as_array().unwrap().clone();
        instance.push(
            json!({"Instantiated": {"params": {}, "skip_binder": args.clone(), "kind": "Other"}}),
        );
        let mut sibling = instance.clone();
        sibling[0] = json!({"Ident": ["sibling", 0]});
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [
                    decl(0, template, unstructured.clone()),
                    decl(1, Value::Array(instance.clone()), unstructured),
                    decl(2, Value::Array(instance), json!("Opaque")),
                    decl(3, Value::Array(sibling), json!("Opaque")),
                ],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let graph_name = |id| crate::front::mir::graph_name_of(&llbc, llbc.fn_by_id(id).unwrap());
        assert_eq!(graph_name(0), "fixture::m::f");
        assert_eq!(
            graph_name(1),
            format!("m::{}", spec_leaf("f", 0, &args, &llbc))
        );
        assert_eq!(
            spec_leaf("f", 0, &args, &llbc),
            spec_leaf("f", 1, &args, &llbc)
        );
        // A bodyless Instantiated copy is still `spec_leaf`
        // (`FunctionDesc.cachedgraph`). HOST_ENV is the exception.
        assert_eq!(
            graph_name(2),
            format!("m::{}", spec_leaf("f", 2, &args, &llbc))
        );
        assert_eq!(
            graph_name(3),
            format!("m::{}", spec_leaf("f", 3, &args, &llbc))
        );
    }

    /// TypeDecl ids in a call's type arguments are rewritten to the
    /// owning crate's ids of the same `name_path`.
    #[test]
    fn remap_spec_request_rewrites_adt_ids_by_name_path() {
        let decl = |def_id: u64, name: &str| {
            json!({
                "def_id": def_id,
                "item_meta": {
                    "name": [{"Ident": ["c", 0]}, {"Ident": [name, 0]}],
                    "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}},
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "kind": "Opaque",
                "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}}
            })
        };
        let file = |crate_name: &str, type_id: u64| {
            json!({
                "charon_version": "t",
                "has_errors": false,
                "translated": {
                    "crate_name": crate_name,
                    "type_decls": [decl(type_id, "PyFrame")],
                    "fun_decls": [],
                    "files": []
                }
            })
        };
        let from = Llbc::from_slice(file("caller", 9).to_string().as_bytes()).expect("from");
        let to = Llbc::from_slice(file("owner", 3).to_string().as_bytes()).expect("to");
        let req = SpecRequest {
            fn_id: 1669,
            fn_path: "c::f".to_string(),
            leaf: "f__spec_x".to_string(),
            trait_refs: vec![],
            types: vec![
                json!({"Adt": {"id": 9, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}, "builtin": null}}),
            ],
            const_generics: vec![],
        };
        let remapped = remap_spec_request(req, &from, &to, 3225).expect("mapped");
        assert_eq!(remapped.fn_id, 3225);
        assert_eq!(
            remapped.types[0].pointer("/Adt/id").and_then(Value::as_u64),
            Some(3)
        );
    }

    /// A caller Adt id whose `name_path` is absent from the owner is
    /// refused. The owner's colliding id with a different name is not used.
    #[test]
    fn remap_spec_request_refuses_an_adt_id_the_owner_cannot_name() {
        let decl = |def_id: u64, name: &str| {
            json!({
                "def_id": def_id,
                "item_meta": {
                    "name": [{"Ident": ["c", 0]}, {"Ident": [name, 0]}],
                    "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}},
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "kind": "Opaque",
                "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}}
            })
        };
        let file = |crate_name: &str, type_id: u64, name: &str| {
            json!({
                "charon_version": "t",
                "has_errors": false,
                "translated": {
                    "crate_name": crate_name,
                    "type_decls": [decl(type_id, name)],
                    "fun_decls": [],
                    "files": []
                }
            })
        };
        let from =
            Llbc::from_slice(file("caller", 259, "W_Kqueue").to_string().as_bytes()).expect("from");
        let to = Llbc::from_slice(file("owner", 259, "MapRef").to_string().as_bytes()).expect("to");
        let req = SpecRequest {
            fn_id: 1669,
            fn_path: "c::f".to_string(),
            leaf: "f__spec_x".to_string(),
            trait_refs: vec![],
            types: vec![
                json!({"Adt": {"id": 259, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}, "builtin": null}}),
            ],
            const_generics: vec![],
        };
        assert!(remap_spec_request(req, &from, &to, 3225).is_none());
    }

    /// `&T` stays distinct from `T`.
    #[test]
    fn spec_leaf_keeps_ref_distinct_from_referent() {
        let llbc = empty_llbc();
        let ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let shared = json!({"Ref": ["Erased", ty, "Shared"]});
        let bare = json!({"types": [ty], "trait_refs": [], "const_generics": []});
        let reference = json!({"types": [shared], "trait_refs": [], "const_generics": []});
        assert_ne!(
            spec_type_name(&ty, &llbc, 0, false),
            spec_type_name(&shared, &llbc, 0, false)
        );
        assert_ne!(
            spec_leaf("f", 7, &bare, &llbc),
            spec_leaf("f", 7, &reference, &llbc)
        );
    }

    /// A `RegionBinder<Ty>` (`types_outlive` / `skip_binder`) is the inner
    /// type. Dumping the binder object would put `types_outlive` in the
    /// spec leaf.
    #[test]
    fn spec_type_name_peels_region_binder() {
        let llbc = empty_llbc();
        let inner = json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
        let binder = json!({
            "regions": [],
            "regions_outlive": [],
            "types_outlive": [],
            "skip_binder": inner,
        });
        let named = spec_type_name(&binder, &llbc, 0, false);
        assert_eq!(named, spec_type_name(&inner, &llbc, 0, false));
        assert!(!named.contains("types_outlive"), "{named}");
        let wrapped = json!({"types": [binder], "trait_refs": [], "const_generics": []});
        let plain = json!({"types": [inner], "trait_refs": [], "const_generics": []});
        assert_eq!(
            spec_leaf("with_lock", 7, &wrapped, &llbc),
            spec_leaf("with_lock", 7, &plain, &llbc)
        );
    }

    /// A `FnPtr` type is the signature, so arity-distinct wrappers stay
    /// distinct (`WrapFor<fn(A) -> R>` vs `WrapFor<fn(A, B) -> R>`).
    #[test]
    fn spec_type_name_fn_ptr_uses_signature() {
        let llbc = empty_llbc();
        let i64 = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let bool_ty = json!({"Scalar": "Bool"});
        let usize_ty = json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}});
        let unary = json!({"FnPtr": {"skip_binder": {
            "inputs": [i64.clone()],
            "output": usize_ty.clone(),
            "is_unsafe": false
        }}});
        let binary = json!({"FnPtr": {"skip_binder": {
            "inputs": [i64, bool_ty],
            "output": usize_ty,
            "is_unsafe": true
        }}});
        assert_eq!(spec_type_name(&unary, &llbc, 0, false), "fn(i64) -> usize");
        assert_eq!(
            spec_type_name(&binary, &llbc, 0, false),
            "unsafe fn(i64,bool) -> usize"
        );
    }

    /// Display [`spec_type_name`] keeps the canonical JSON of a `FnDef`
    /// node. Identity is the named FunDecl path, including Ident `#N`.
    #[test]
    fn identity_type_value_fn_def_uses_fun_decl_path() {
        let span = json!({"data": {
            "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
        }});
        let ident = |s: &str, n: u64| json!({"Ident": [s, n]});
        let meta = |name: Vec<Value>| {
            json!({
                "name": name,
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": true
            })
        };
        let sig = json!({"is_unsafe": false, "inputs": [], "output": {"Tuple": []}});
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(vec![
                            ident("fixture", 0),
                            ident("parent", 2),
                            ident("closure", 0),
                            ident("call", 0),
                        ]),
                        "signature": sig,
                        "body": "Opaque"
                    },
                    {
                        "def_id": 1,
                        "item_meta": meta(vec![
                            ident("fixture", 0),
                            ident("parent", 3),
                            ident("closure", 0),
                            ident("call", 0),
                        ]),
                        "signature": sig,
                        "body": "Opaque"
                    }
                ],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("llbc");
        let generics = json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
        let ty0 = json!({"FnDef": {"kind": {"Fun": 0}, "generics": generics.clone()}});
        let ty1 = json!({"FnDef": {"kind": {"Fun": 1}, "generics": generics}});
        let display0 = spec_type_name(&ty0, &llbc, 0, false);
        let display1 = spec_type_name(&ty1, &llbc, 0, false);
        assert!(
            !display0.contains("parent#2"),
            "display spec_type_name of FnDef stays canonical JSON, got {display0}"
        );
        assert!(
            !display1.contains("parent#3"),
            "display spec_type_name of FnDef stays canonical JSON, got {display1}"
        );
        let named0 = crate::front::mir::identity_type_value(&llbc, &ty0, 0);
        let named1 = crate::front::mir::identity_type_value(&llbc, &ty1, 0);
        assert!(named0.contains("parent#2"), "{named0}");
        assert!(named1.contains("parent#3"), "{named1}");
        assert_ne!(named0, named1);
        assert_ne!(named0, "FnDef");
        assert_ne!(named0, display0);
    }

    /// TypeVars under a `RegionBinder` are `Bound(1, i)` (`move_under_binder`).
    #[test]
    fn substitute_type_vars_replaces_bound1_under_skip_binder() {
        let llbc = empty_llbc();
        let replacement = json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
        let mut wrapped = json!({
            "regions": [],
            "types_outlive": [],
            "skip_binder": {"TypeVar": {"Bound": [1, 0]}},
        });
        substitute_type_vars(&mut wrapped, &llbc, &[replacement.clone()], &[]);
        assert_eq!(
            wrapped.pointer("/skip_binder"),
            Some(&replacement),
            "{wrapped}"
        );
    }

    /// Hash-consed Bound[1] TypeVars (`Deduplicated` of a type-table
    /// `TypeVar Bound[1, 0]`) unwrap under `skip_binder` and substitute.
    #[test]
    fn substitute_type_vars_replaces_deduplicated_bound1_under_skip_binder() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let bound1 = json!({"TypeVar": {"Bound": [1, 0]}});
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {
                        "is_unsafe": false,
                        "inputs": [],
                        "output": {"Value": [23, bound1]}
                    },
                    "body": null
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        assert_eq!(llbc.dedup_body(23), Some(&bound1));
        let replacement = json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
        let mut wrapped = json!({
            "regions": [],
            "types_outlive": [],
            "skip_binder": {"Deduplicated": 23},
        });
        substitute_type_vars(&mut wrapped, &llbc, &[replacement.clone()], &[]);
        assert_eq!(
            wrapped.pointer("/skip_binder"),
            Some(&replacement),
            "{wrapped}"
        );
    }

    /// `Deduplicated` of a generic Adt whose `types` intern a TypeVar
    /// unwraps; slot 0 becomes the replacement (`ArcInner.data`).
    #[test]
    fn substitute_type_vars_unwraps_deduplicated_adt_containing_typevar() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let typevar = json!({"TypeVar": {"Bound": [0, 0]}});
        let inner_adt = json!({
            "Adt": {
                "id": 0,
                "generics": {
                    "regions": [],
                    "types": [{"Deduplicated": 2}],
                    "const_generics": [],
                    "trait_refs": []
                },
                "builtin": null
            }
        });
        let replacement = json!({
            "Adt": {
                "id": 152,
                "generics": {
                    "regions": [],
                    "types": [],
                    "const_generics": [],
                    "trait_refs": []
                },
                "builtin": null
            }
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {
                        "is_unsafe": false,
                        "inputs": [{"Value": [2, typevar]}],
                        "output": {"Value": [387, inner_adt]}
                    },
                    "body": null
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        assert_eq!(
            llbc.dedup_body(2),
            Some(&json!({"TypeVar": {"Bound": [0, 0]}}))
        );
        let mut place = json!({"ty": {"Deduplicated": 387}});
        substitute_type_vars(&mut place, &llbc, &[replacement.clone()], &[]);
        assert_eq!(
            place,
            json!({
                "ty": {
                    "Adt": {
                        "id": 0,
                        "generics": {
                            "regions": [],
                            "types": [replacement],
                            "const_generics": [],
                            "trait_refs": []
                        },
                        "builtin": null
                    }
                }
            }),
            "{place}"
        );
    }

    /// A Bound[1] TypeVar is still open: specializing it would name `spec_v0`.
    #[test]
    fn concrete_type_args_rejects_bound1_type_var() {
        let llbc = empty_llbc();
        let bound0 = json!({"types": [{"TypeVar": {"Bound": [0, 0]}}], "const_generics": []});
        let bound1 = json!({"types": [{"TypeVar": {"Bound": [1, 0]}}], "const_generics": []});
        let i64_ty = json!({
            "types": [{"Scalar": {"Integer": {"Signed": "I64"}}}],
            "const_generics": []
        });
        assert!(concrete_type_args(&bound0, &llbc).is_none());
        assert!(concrete_type_args(&bound1, &llbc).is_none());
        assert!(concrete_type_args(&i64_ty, &llbc).is_some());
    }

    /// `fn f<const N: usize>()` is generic even with no type params or clauses,
    /// so `f::<4>` and `f::<8>` are two spec copies.
    #[test]
    fn const_only_generic_is_specialized() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}},
                    "generics": {
                        "regions": [],
                        "types": [],
                        "const_generics": [{"index": 0, "name": "N", "ty": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}}],
                        "trait_clauses": []
                    },
                    "body": null
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let fd = llbc.fn_by_id(0).expect("f");
        assert!(decl_is_generic(fd));
        let generics = |n: &str| json!({"regions": [], "types": [], "const_generics": [usize_const(n)], "trait_refs": []});
        assert_ne!(
            spec_leaf("f", 0, &generics("4"), &llbc),
            spec_leaf("f", 0, &generics("8"), &llbc)
        );
    }

    /// A wrapper whose shared type body holds a depth-0 `TypeVar` and a
    /// depth-0 `Clause` is substituted in the copy. The dedup table stays
    /// shared.
    #[test]
    fn clause_subst_follows_dedup_and_hash_cons_without_writing_the_table() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let generics = json!({
            "regions": [],
            "types": [{"TypeVar": {"Bound": [0, 0]}}],
            "const_generics": [],
            "trait_refs": [{"kind": {"Clause": {"Bound": [0, 0]}}}]
        });
        let wrapper = json!({"Adt": {"id": 0, "generics": generics}});
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let impl_ref = json!({"kind": {"TraitImpl": {"id": 0, "generics": {"regions": [], "types": [i64_ty], "const_generics": [], "trait_refs": []}}}});
        let body = json!({
            "Unstructured": {
                "span": span,
                "locals": {
                    "arg_count": 0,
                    "locals": [
                        {"index": 0, "name": null, "span": span, "ty": {"Deduplicated": 11}},
                        {"index": 1, "name": null, "span": span, "ty": {"Value": [11, wrapper]}}
                    ]
                },
                "body": [{"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
            }
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": {"Value": [11, wrapper]}},
                    "body": body
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let shared = llbc.dedup_body(11).expect("dedup 11").clone();
        assert!(mentions_own_clause(&shared, &llbc, Space::Ty));
        assert!(contains_depth0_var(&shared, &llbc, Space::Ty, None, 0));
        let fd = llbc.fn_by_id(0).expect("f");
        let copied =
            substituted_unstructured(fd, &llbc, &[impl_ref.clone()], &[i64_ty.clone()], &[])
                .expect("substituted body");
        for local in &copied.locals.locals {
            let majit_charon_reader::ullbc::TyRef::Other(ty) = &local.ty else {
                panic!("wrapper survived in {:?}", local.ty);
            };
            assert!(
                !value_has_depth0_type_var(ty) && !value_has_depth0_clause(ty),
                "depth-0 var or clause survived: {ty}"
            );
        }
        assert_eq!(llbc.dedup_body(11), Some(&shared));
        assert!(value_has_depth0_type_var(&shared) && value_has_depth0_clause(&shared));
    }

    /// `GenericArgs.trait_refs` is `PolyTraitRef` = `RegionBinder<TraitRef>`.
    /// `TraitParam::identity_tref_at_depth` stores the function-level clause
    /// as `Bound(1, id)` under `skip_binder`; the copy still replaces it.
    #[test]
    fn clause_subst_replaces_poly_trait_ref_bound1() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let poly_clause = json!({
            "regions": [],
            "regions_outlive": [],
            "types_outlive": [],
            "skip_binder": {
                "kind": {"Clause": [{"Bound": [1, 0]}, {"regions": []}]},
                "trait_decl_ref": {
                    "id": 0,
                    "generics": {
                        "regions": [],
                        "types": [],
                        "const_generics": [],
                        "trait_refs": []
                    }
                }
            }
        });
        let generics = json!({
            "regions": [],
            "types": [],
            "const_generics": [],
            "trait_refs": [poly_clause]
        });
        let wrapper = json!({"Adt": {"id": 0, "generics": generics}});
        let impl_ref = json!({
            "regions": [],
            "regions_outlive": [],
            "types_outlive": [],
            "skip_binder": {
                "kind": {"TraitImpl": {"id": 7, "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }}},
                "trait_decl_ref": {"id": 0, "generics": {
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                }}
            }
        });
        let body = json!({
            "Unstructured": {
                "span": span,
                "locals": {
                    "arg_count": 0,
                    "locals": [
                        {"index": 0, "name": null, "span": span, "ty": {"Value": [11, wrapper]}}
                    ]
                },
                "body": [{"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
            }
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": {"Scalar": {"Integer": {"Signed": "I64"}}}},
                    "body": body
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let fd = llbc.fn_by_id(0).expect("f");
        let copied = substituted_unstructured(fd, &llbc, &[impl_ref.clone()], &[], &[])
            .expect("substituted body");
        let ty = match &copied.locals.locals[0].ty {
            majit_charon_reader::ullbc::TyRef::Other(ty) => ty,
            other => panic!("expected inline ty, got {other:?}"),
        };
        assert!(
            ty.pointer("/Adt/generics/trait_refs/0/skip_binder/kind/TraitImpl/id")
                .and_then(Value::as_u64)
                == Some(7),
            "PolyTraitRef Bound[1] clause was not replaced: {ty}"
        );
    }

    /// A span is hash-consed in a table of its own. A span id equal to a
    /// type id whose body holds a depth-0 variable stays a span in the copy.
    #[test]
    fn span_id_is_not_read_as_a_type_id() {
        let span_body = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}, "generated_from_span": null});
        let span = json!({"Deduplicated": 11});
        let wrapper = json!({"Adt": {"id": 0, "generics": {"regions": [], "types": [{"TypeVar": {"Bound": [0, 0]}}], "const_generics": [], "trait_refs": []}}});
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let body = json!({
            "Unstructured": {
                "span": {"Value": [11, span_body]},
                "locals": {
                    "arg_count": 0,
                    "locals": [{"index": 0, "name": null, "span": span, "ty": {"Value": [11, wrapper]}}]
                },
                "body": [{"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
            }
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": {"Deduplicated": 11}},
                    "body": body
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        assert!(contains_depth0_var(
            llbc.dedup_body(11).expect("type 11"),
            &llbc,
            Space::Ty,
            None,
            0
        ));
        let fd = llbc.fn_by_id(0).expect("f");
        let copied = substituted_unstructured(fd, &llbc, &[], &[i64_ty], &[])
            .expect("a span id resolved as a type breaks the copy");
        let majit_charon_reader::ullbc::TyRef::Other(local_ty) = &copied.locals.locals[0].ty else {
            panic!("wrapper survived in {:?}", copied.locals.locals[0].ty);
        };
        assert!(
            !value_has_depth0_type_var(local_ty),
            "type var survived: {local_ty}"
        );
    }

    /// A switch arm `{"Deduplicated": id}` indexes the const table even when
    /// the same id is a type whose body holds a depth-0 variable.
    #[test]
    fn switch_arm_dedup_id_is_read_from_the_const_table() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let bool_ty = json!({"Scalar": {"Bool": null}});
        let type_body = json!({"Adt": {"id": 0, "generics": {"regions": [], "types": [{"TypeVar": {"Bound": [0, 0]}}], "const_generics": [], "trait_refs": []}}});
        let const_body = json!([{"Bool": false}, bool_ty]);
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let local = |index, ty| json!({"index": index, "name": null, "span": span, "ty": ty});
        let ret = json!({"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}});
        let body = json!({
            "Unstructured": {
                "span": span,
                "locals": {
                    "arg_count": 0,
                    "locals": [
                        local(0, bool_ty.clone()),
                        local(1, json!({"Value": [11, type_body.clone()]})),
                    ]
                },
                "body": [
                    {
                        "statements": [{
                            "span": span,
                            "kind": {"Assign": [
                                {"kind": {"Local": 0}, "ty": bool_ty},
                                {"Use": [{"Const": {"Value": [11, const_body]}}, "Yes"]}
                            ]}
                        }],
                        "kind": "Regular",
                        "terminator": {
                            "span": span,
                            "kind": {"Switch": {
                                "data": {
                                    "scrutinee": {"Value": {"Read": {"kind": {"Local": 0}, "ty": bool_ty}}},
                                    "branches": [[{"Deduplicated": 11}, 1]],
                                    "fallback": 0
                                },
                                "branches": [1, 2]
                            }}
                        }
                    },
                    ret,
                    {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
                ]
            }
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": bool_ty},
                    "body": body
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        assert_eq!(llbc.dedup_body(11).expect("type 11"), &type_body);
        assert_eq!(llbc.dedup_const_body(11).expect("const 11"), &const_body);
        assert!(contains_depth0_var(
            llbc.dedup_body(11).expect("type 11"),
            &llbc,
            Space::Ty,
            None,
            0
        ));
        let fd = llbc.fn_by_id(0).expect("f");
        let copied =
            substituted_unstructured(fd, &llbc, &[], &[i64_ty], &[]).expect("substituted body");
        let arm =
            copied.body()[0].terminator.kind_value()["Switch"]["data"]["branches"][0][0].clone();
        assert_ne!(arm, type_body, "switch arm resolved as the type body");
        assert!(
            arm == json!({"Deduplicated": 11}) || arm == const_body,
            "switch arm is neither the const id nor the const body: {arm}"
        );
        assert!(
            !value_has_depth0_type_var(&arm),
            "type var leaked into switch arm: {arm}"
        );
        copied.body()[0]
            .term(&llbc)
            .expect("switch arm const unresolved");
        assert_eq!(llbc.dedup_body(11), Some(&type_body));
        assert_eq!(llbc.dedup_const_body(11), Some(&const_body));
    }

    /// A const-generic `Var` is the first element of the `[kind, ty]`
    /// ConstantExpr; depth 0 is replaced, a deeper binder is left. A
    /// two-element `generics.regions` list is left, even under `Const`.
    #[test]
    fn const_var_index_reads_array_constant_expr() {
        let llbc = empty_llbc();
        let bool_ty = json!({"Scalar": {"Bool": null}});
        let replacement = json!([{"Literal": {"Bool": false}}, bool_ty.clone()]);
        let mut depth0 = json!({"Const": [{"Var": {"Bound": [0, 0]}}, bool_ty.clone()]});
        substitute_type_vars(&mut depth0, &llbc, &[], &[replacement.clone()]);
        assert_eq!(depth0, json!({"Const": replacement.clone()}));

        let mut depth1 = json!({"Const": [{"Var": {"Bound": [1, 0]}}, bool_ty.clone()]});
        substitute_type_vars(&mut depth1, &llbc, &[], &[replacement.clone()]);
        assert_eq!(
            depth1,
            json!({"Const": [{"Var": {"Bound": [1, 0]}}, bool_ty]})
        );

        let mut fndef = json!({"Const": [{"FnDef": {"generics": {"regions": [{"Var":{"Bound":[0,0]}}, {"Var":{"Bound":[0,1]}}], "types": [], "const_generics": [], "trait_refs": []}}}, {"Scalar":{"Bool":null}}]});
        let expected = fndef.clone();
        substitute_type_vars(&mut fndef, &llbc, &[], &[replacement]);
        assert_eq!(fndef, expected);
    }

    /// `fn from(t: T) -> T { t }` parses as one Assign of the argument
    /// and a Return (`FunctionDesc.getuniquegraph` of the reflexive From).
    #[test]
    fn identity_unstructured_is_copy_and_return() {
        let ty = TyRef::Other(json!({"Scalar": {"Integer": {"Signed": "I64"}}}).into());
        let u = identity_unstructured(&ty).expect("identity body");
        assert_eq!(u.locals.arg_count, 1);
        assert_eq!(u.locals.locals.len(), 2);
        assert_eq!(u.body().len(), 1);
        assert_eq!(u.body()[0].statements.len(), 1);
        let kind = u.body()[0].statements[0].kind_value();
        assert!(
            kind.get("Assign").is_some(),
            "identity assigns the argument to the return local; kind={kind}"
        );
        assert_eq!(
            u.body()[0].terminator.kind.get(),
            "\"Return\"",
            "identity terminator is Return"
        );
    }

    /// `fn to_string(s: T) -> String { str(s) }` parses as one Call of
    /// the FunDecl on arg0 and a Return (`FunctionDesc.getuniquegraph`).
    #[test]
    fn to_string_str_unstructured_is_call_and_return() {
        let arg_ty = TyRef::Other(json!({"Adt": {"builtin": "Str"}}).into());
        let dest_ty = TyRef::Other(
            json!({
                "Adt": {
                    "id": 0,
                    "builtin": null,
                    "generics": {
                        "regions": [],
                        "types": [],
                        "const_generics": [],
                        "trait_refs": []
                    }
                }
            })
            .into(),
        );
        let u = to_string_str_unstructured(7, &arg_ty, &dest_ty).expect("str body");
        assert_eq!(u.locals.arg_count, 1);
        assert_eq!(u.locals.locals.len(), 2);
        assert_eq!(u.body().len(), 2);
        assert!(
            u.body()[0].statements.is_empty(),
            "str body has no statements; the Call is the terminator"
        );
        let kind: Value =
            serde_json::from_str(u.body()[0].terminator.kind.get()).expect("Call terminator JSON");
        let call = kind
            .get("Call")
            .unwrap_or_else(|| panic!("str body terminator is Call; kind={kind}"));
        assert_eq!(
            call.pointer("/call/func/Regular/kind/Fun"),
            Some(&json!(7)),
            "Call names the same FunDecl; call={call}"
        );
        assert_eq!(
            u.body()[1].terminator.kind.get(),
            "\"Return\"",
            "second block returns the Call dest"
        );
    }

    /// `Arg::<T>::get(self, arg)` copies the second input (`OpArg`) onto
    /// the return local — the same identity `oparg_arg_get_alias` applies
    /// at call sites (`instruction.rs` `Arg::get`).
    #[test]
    fn identity_unstructured_copying_second_input_is_copy_and_return() {
        let marker = TyRef::Other(json!({"Adt": {"id": 0}}).into());
        let oparg = TyRef::Other(json!({"Scalar": {"Integer": {"Unsigned": "U32"}}}).into());
        let dest = TyRef::Other(json!({"Scalar": {"Integer": {"Unsigned": "U32"}}}).into());
        let u = identity_unstructured_copying_input(1, &[marker, oparg], &dest)
            .expect("identity of input 1");
        assert_eq!(u.locals.arg_count, 2);
        assert_eq!(u.locals.locals.len(), 3);
        assert_eq!(u.body().len(), 1);
        let kind = u.body()[0].statements[0].kind_value();
        let src = kind
            .pointer("/Assign/1/Use/0/Read/kind/Local")
            .and_then(Value::as_u64);
        assert_eq!(
            src,
            Some(2),
            "copies local 2 (the OpArg argument); kind={kind}"
        );
        assert_eq!(
            u.body()[0].terminator.kind.get(),
            "\"Return\"",
            "identity terminator is Return"
        );
    }

    /// FunDecl::unstructured keeps rustc unwind cleanup at its original
    /// indices. A spec copy must keep the same CFG; `forward_reachable_mask`
    /// skips unreachable cleanup on both paths.
    #[test]
    fn substituted_unstructured_keeps_cleanup_blocks() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let body = json!({
            "Unstructured": {
                "span": span,
                "locals": {
                    "arg_count": 0,
                    "locals": [{"index": 0, "name": null, "span": span, "ty": i64_ty}]
                },
                "body": [
                    {"statements": [], "terminator": {"span": span, "kind": "Return"}, "kind": "Regular"},
                    {"statements": [], "terminator": {"span": span, "kind": "UnwindResume"}, "kind": "Cleanup"}
                ]
            }
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["lookup_for_store", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [], "output": i64_ty},
                    "body": body
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let fd = llbc.fn_by_id(0).expect("lookup_for_store");
        let template = fd.unstructured().expect("template");
        let copied =
            substituted_unstructured(fd, &llbc, &[], &[i64_ty], &[]).expect("substituted body");
        assert_eq!(copied.body().len(), template.body().len());
        assert_eq!(copied.body().len(), 2);
        assert!(!copied.body()[0].is_cleanup);
        assert!(copied.body()[1].is_cleanup);
        assert!(template.body()[1].is_cleanup);
    }

    /// Type variables live on statement kinds as well as locals. A spec
    /// copy that only rewrote `Local.ty` would leave the Assign place typed
    /// as Bound[0].
    #[test]
    fn substituted_unstructured_rewrites_types_inside_statement_kinds() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let typevar = json!({"TypeVar": {"Bound": [0, 0]}});
        let local =
            |index, ty: &Value| json!({"index": index, "name": null, "span": span, "ty": ty});
        let place = |index, ty: &Value| json!({"kind": {"Local": index}, "ty": ty});
        let body = json!({
            "Unstructured": {
                "span": span,
                "locals": {
                    "arg_count": 1,
                    "locals": [local(0, &typevar), local(1, &typevar)]
                },
                "body": [{
                    "statements": [{
                        "span": span,
                        "kind": {"Assign": [
                            place(0, &typevar),
                            {"Use": [{"Read": place(1, &typevar)}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span, "kind": "Return"}
                }]
            }
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [{
                    "def_id": 0,
                    "item_meta": {
                        "name": [{"Ident": ["f", 0]}],
                        "span": span,
                        "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "signature": {"is_unsafe": false, "inputs": [typevar], "output": typevar},
                    "body": body
                }],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let fd = llbc.fn_by_id(0).expect("f");
        let copied = substituted_unstructured(fd, &llbc, &[], &[i64_ty.clone()], &[])
            .expect("substituted body");
        let kind = copied.body()[0].statements[0].kind_value();
        assert_eq!(
            kind.pointer("/Assign/0/ty"),
            Some(&i64_ty),
            "Assign dest place ty: {kind}"
        );
        assert_eq!(
            kind.pointer("/Assign/1/Use/0/Read/ty"),
            Some(&i64_ty),
            "Assign src place ty: {kind}"
        );
    }

    /// Nested `type T = U` aliases expand on the residual path only.
    #[test]
    fn residual_spec_type_name_expands_nested_aliases() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |name: &str| {
            json!({
                "name": [{"Ident": ["fixture", 0]}, {"Ident": [name, 0]}],
                "span": span.clone(),
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": true
            })
        };
        let adt = |id: u64| {
            json!({"Adt": {"id": id, "generics": {
                "regions": [], "types": [], "const_generics": [], "trait_refs": []
            }}})
        };
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [
                    {"def_id": 0, "item_meta": meta("Wrapper"), "kind": {"Struct": []}},
                    {"def_id": 1, "item_meta": meta("Inner"), "kind": {"Struct": []}},
                    {
                        "def_id": 2,
                        "item_meta": meta("Alias"),
                        "kind": {"Alias": {"RawPtr": [adt(1), "Mut"]}}
                    }
                ],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let alias = adt(2);
        let inner = "*mut fixture::Inner";
        let kept = "fixture::Alias";
        let wrapper = json!({"Adt": {"id": 0, "generics": {
            "regions": [], "types": [alias.clone()], "const_generics": [], "trait_refs": []
        }}});
        let shared = json!({"Ref": ["Erased", alias.clone(), "Shared"]});
        let raw = json!({"RawPtr": [alias.clone(), "Mut"]});
        let array = json!({"Array": [alias.clone(), usize_const("4"), null]});
        let slice = json!({"Slice": [alias.clone()]});
        let tuple = json!({"Adt": {"id": 0, "builtin": "Tuple", "generics": {
            "regions": [], "types": [alias.clone()], "const_generics": [], "trait_refs": []
        }}});
        let cases: &[(&Value, &str, &str)] = &[
            (&alias, kept, inner),
            (
                &wrapper,
                "fixture::Wrapper<fixture::Alias>",
                "fixture::Wrapper<*mut fixture::Inner>",
            ),
            (&shared, "&fixture::Alias", "&*mut fixture::Inner"),
            (&raw, "*mut fixture::Alias", "*mut *mut fixture::Inner"),
            (&array, "[fixture::Alias;4]", "[*mut fixture::Inner;4]"),
            (&slice, "[fixture::Alias]", "[*mut fixture::Inner]"),
            (&tuple, "(fixture::Alias,)", "(*mut fixture::Inner,)"),
        ];
        for (ty, spec, residual) in cases {
            assert_eq!(spec_type_name(ty, &llbc, 0, false), *spec, "spec {ty}");
            assert_eq!(
                residual_spec_type_name(ty, &llbc, 0),
                *residual,
                "residual {ty}"
            );
        }
        let names = residual_inst_type_names(
            &json!({"types": [wrapper.clone()], "const_generics": []}),
            &llbc,
        )
        .expect("concrete wrapper instantiation");
        assert_eq!(
            names,
            vec!["fixture::Wrapper<*mut fixture::Inner>".to_string()]
        );
    }

    fn spec_request(fn_id: u64, leaf: &str) -> SpecRequest {
        SpecRequest {
            fn_id,
            leaf: leaf.to_string(),
            trait_refs: Vec::new(),
            types: Vec::new(),
            const_generics: Vec::new(),
            bindings: BindingKey::all_one(),
        }
    }

    /// Two FunctionDescs keep separate `cachedgraph` caches, so the same
    /// residual inst leaf from two `fn_id`s is two instantiations.
    #[test]
    fn spec_queue_same_inst_leaf_from_two_fn_ids_enqueues_both() {
        let mut queue = SpecQueue::new();
        assert!(queue.enqueue(spec_request(1, "alloc__inst_u32")));
        assert!(queue.enqueue(spec_request(2, "alloc__inst_u32")));
        let first = queue.pop().expect("fn_id 1");
        let second = queue.pop().expect("fn_id 2");
        assert_eq!(first.fn_id, 1);
        assert_eq!(first.leaf, "alloc__inst_u32");
        assert_eq!(second.fn_id, 2);
        assert_eq!(second.leaf, "alloc__inst_u32");
        assert!(queue.pop().is_none());
    }

    /// The same `(fn_id, leaf)` is one `cachedgraph` key.
    #[test]
    fn spec_queue_same_fn_id_same_leaf_is_not_a_clash() {
        let mut queue = SpecQueue::new();
        let req = spec_request(1, "alloc__inst_u32");
        assert!(queue.enqueue(req.clone()));
        assert!(!queue.enqueue(req));
        assert_eq!(queue.pop().expect("first").fn_id, 1);
        assert!(queue.pop().is_none());
    }

    /// An unresolved associated-type projection is not Charon JSON.
    /// Residual shims turbofish `spec_type_name`; `{ "TraitType": … }`
    /// is not a Rust type.
    #[test]
    fn spec_type_name_of_an_unresolved_trait_type_is_not_json() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "fun_decls": [],
                "type_decls": [],
                "files": []
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        let projection = json!({
            "TraitType": [
                {
                    "kind": {"Clause": {"Bound": [0, 0]}},
                    "trait_decl_ref": {
                        "regions": [],
                        "skip_binder": {
                            "generics": {
                                "const_generics": [],
                                "regions": [],
                                "trait_refs": [],
                                "types": [{"TypeVar": {"Bound": [1, 0]}}]
                            },
                            "id": "pyre_object::setobject::AbstractUnwrappedSetStrategy"
                        }
                    }
                },
                0,
                {"const_generics": [], "regions": [], "trait_refs": [], "types": []}
            ]
        });
        let name = spec_type_name(&projection, &llbc, 0, false);
        assert_eq!(name, "?TraitType");
        assert!(
            !name.contains('{'),
            "Charon JSON is not a Rust path: {name}"
        );
    }

    fn value_has_depth0_type_var(v: &Value) -> bool {
        if type_var_index(v).is_some() {
            return true;
        }
        match v {
            Value::Array(items) => items.iter().any(value_has_depth0_type_var),
            Value::Object(map) => map.values().any(value_has_depth0_type_var),
            _ => false,
        }
    }

    /// Caller-crate `Adt { id: 1 }` for `alloc::string::String` becomes
    /// the defining crate's id 0 of the same `name_path`.
    #[test]
    fn remap_generics_rewrites_adt_id_by_name_path() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], id: u64| {
            json!({
                "def_id": id,
                "item_meta": {
                    "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                    "span": span,
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": false
                },
                "kind": "Opaque",
                "src": "Normal"
            })
        };
        let llbc = |crate_name: &str, string_id: u64| {
            let mut type_decls = vec![Value::Null; string_id as usize];
            type_decls.push(meta(&["alloc", "string", "String"], string_id));
            let file = json!({
                "charon_version": "t",
                "has_errors": false,
                "translated": {
                    "crate_name": crate_name,
                    "fun_decls": [],
                    "type_decls": type_decls,
                    "files": []
                }
            });
            Llbc::from_slice(file.to_string().as_bytes()).expect("llbc")
        };
        let from = llbc("caller", 1);
        let to = llbc("defn", 0);
        let spec = RefCell::new(SpecQueue::new());
        let binding_graphs = RefCell::new(BindingGraphCache::new());
        let crates = [
            CrateView {
                id: 0,
                llbc: &from,
                spec: &spec,
                binding_graphs: &binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
            CrateView {
                id: 1,
                llbc: &to,
                spec: &spec,
                binding_graphs: &binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
        ];
        let string_ty = json!({"Adt": {"id": 1, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}});
        let (refs, types, consts) =
            remap_generics_to_llbc(&from, &to, &crates, &[], &[string_ty], &[]).expect("remap");
        assert!(refs.is_empty() && consts.is_empty());
        assert_eq!(types[0].pointer("/Adt/id").and_then(Value::as_u64), Some(0));
    }

    /// `FieldInteriorDictKey.owner_def_id` remaps with the same name_path
    /// walk generic args use (`InteriorPtrRepr` parent type).
    #[test]
    fn remap_binding_key_rewrites_owner_def_id_by_name_path() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let meta = |path: &[&str], id: u64| {
            json!({
                "def_id": id,
                "item_meta": {
                    "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                    "span": span,
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": false
                },
                "kind": "Opaque",
                "src": "Normal"
            })
        };
        let llbc = |crate_name: &str, string_id: u64| {
            let mut type_decls = vec![Value::Null; string_id as usize];
            type_decls.push(meta(&["alloc", "string", "String"], string_id));
            let file = json!({
                "charon_version": "t",
                "has_errors": false,
                "translated": {
                    "crate_name": crate_name,
                    "fun_decls": [],
                    "type_decls": type_decls,
                    "files": []
                }
            });
            Llbc::from_slice(file.to_string().as_bytes()).expect("llbc")
        };
        let from = llbc("caller", 1);
        let to = llbc("defn", 0);
        let spec = RefCell::new(SpecQueue::new());
        let binding_graphs = RefCell::new(BindingGraphCache::new());
        let crates = [
            CrateView {
                id: 0,
                llbc: &from,
                spec: &spec,
                binding_graphs: &binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
            CrateView {
                id: 1,
                llbc: &to,
                spec: &spec,
                binding_graphs: &binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
        ];
        let owner_generics = json!({
            "regions": [],
            "types": [{"Adt": {"id": 1, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}}],
            "const_generics": [],
            "trait_refs": []
        });
        let key = BindingKey::from_params([ParamBinding::FieldInterior(FieldInteriorDictKey {
            owner_id: None,
            owner_fallback: "alloc::string::String".into(),
            owner_def_id: Some(1),
            owner_generics,
            field_name: "x".into(),
            field_ty: "i64".into(),
        })]);
        let remapped = remap_binding_key_to_llbc(&from, &to, &crates, &key).expect("remap");
        let ParamBinding::FieldInterior(dict) = remapped.of_local(1) else {
            panic!("FieldInterior param");
        };
        assert_eq!(dict.owner_def_id, Some(0));
        assert_eq!(
            dict.owner_generics
                .pointer("/types/0/Adt/id")
                .and_then(Value::as_u64),
            Some(0)
        );
        let mut target = crate::model::CallTarget::FunctionPath {
            segments: vec!["defn".to_string(), "id".to_string()],
            resolved_path: Some(crate::parse::CallPath::from_segments([
                "defn".to_string(),
                "id".to_string(),
            ])),
            fun_decl_id: None,
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        };
        crate::front::repr_binding::apply_binding_key_to_call_target(&mut target, &remapped);
        let crate::model::CallTarget::FunctionPath {
            segments,
            resolved_path,
            ..
        } = &target
        else {
            panic!("FunctionPath");
        };
        let leaf = segments.last().expect("id leaf");
        assert_eq!(
            leaf.match_indices("__p0_fi_").count(),
            1,
            "cross-crate BindingKey Call leaf carries the postfix once; {segments:?}"
        );
        assert!(
            leaf.starts_with("id__p0_fi_"),
            "cross-crate spec name carries the binding postfix; {segments:?}"
        );
        assert_eq!(
            resolved_path
                .as_ref()
                .and_then(|p| p.segments.last())
                .map(String::as_str),
            Some(leaf.as_str()),
            "resolved_path names the same BindingKey graph"
        );
    }

    /// A caller-local nominal ADT has no counterpart in the defining crate.
    #[test]
    fn remap_generics_declines_caller_local_nominal_adt() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let type_decl = |path: &[&str], id: u64, local: bool| {
            json!({
                "def_id": id,
                "item_meta": {
                    "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                    "span": span,
                    "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": local
                },
                "kind": "Opaque",
                "src": "Normal"
            })
        };
        let from_file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "caller",
                "fun_decls": [],
                "type_decls": [Value::Null, Value::Null, Value::Null, type_decl(&["caller", "Local"], 3, true)],
                "files": []
            }
        });
        let to_file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "defn",
                "fun_decls": [],
                "type_decls": [type_decl(&["alloc", "string", "String"], 0, false)],
                "files": []
            }
        });
        let from = Llbc::from_slice(from_file.to_string().as_bytes()).expect("from");
        let to = Llbc::from_slice(to_file.to_string().as_bytes()).expect("to");
        let spec = RefCell::new(SpecQueue::new());
        let binding_graphs = RefCell::new(BindingGraphCache::new());
        let crates = [
            CrateView {
                id: 0,
                llbc: &from,
                spec: &spec,
                binding_graphs: &binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
            CrateView {
                id: 1,
                llbc: &to,
                spec: &spec,
                binding_graphs: &binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
        ];
        let local_ty = json!({"Adt": {"id": 3, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}});
        let err = remap_generics_to_llbc(&from, &to, &crates, &[], &[local_ty], &[])
            .expect_err("caller-local ADT");
        assert_eq!(err, "remap-adt-foreign-nominal");
    }

    /// Trait default `outer` calls `self.inner()` through TraitSelf
    /// (`Clause Bound(0,0)`). One impl for struct `S` inherits `outer`
    /// and overrides `inner`. `ClassDesc.lookup` / `specialize_argtype`.
    fn trait_default_self_call_llbc() -> (Llbc, Value) {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
        let empty_g = json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
        let adt_s = json!({"Adt": {"id": 0, "generics": empty_g, "builtin": null}});
        let self_ty = json!({"TypeVar": {"Bound": [0, 0]}});
        let impl_ref = json!({
            "kind": {"TraitImpl": {"id": 0, "generics": empty_g}},
            "trait_decl_ref": {"id": 0, "generics": {
                "regions": [], "types": [adt_s.clone()], "const_generics": [], "trait_refs": []
            }}
        });
        let clause_self = json!({
            "kind": {"Clause": {"Bound": [0, 0]}},
            "trait_decl_ref": {"id": 0, "generics": {
                "regions": [], "types": [self_ty.clone()], "const_generics": [], "trait_refs": []
            }}
        });
        let meta = |path: &[&str]| {
            json!({
                "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": true
            })
        };
        let local =
            |index: u64, ty: &Value| json!({"index": index, "name": null, "span": span, "ty": ty});
        let place = |id: u64, ty: &Value| json!({"kind": {"Local": id}, "ty": ty});
        let call_block = |func: Value, arg_ty: &Value, target: u64| {
            json!({
                "statements": [],
                "kind": "Regular",
                "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {"kind": func, "generics": empty_g}},
                        "args": [{"Move": place(1, arg_ty)}]
                    },
                    "dest": place(0, &json!({"Scalar": "Bool"})),
                    "target": target,
                    "on_unwind": target
                }}}
            })
        };
        let ret = json!({
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        });
        let body = |arg_ty: &Value, blocks: Vec<Value>| {
            json!({"Unstructured": {
                "span": span,
                "locals": {
                    "arg_count": 1,
                    "locals": [
                        local(0, &json!({"Scalar": "Bool"})),
                        local(1, arg_ty)
                    ]
                },
                "body": blocks
            }})
        };
        let bool_out =
            json!({"is_unsafe": false, "inputs": [adt_s.clone()], "output": {"Scalar": "Bool"}});
        let default_sig = json!({
            "is_unsafe": false,
            "inputs": [self_ty.clone()],
            "output": {"Scalar": "Bool"}
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["fixture", "S"]),
                    "kind": {"Struct": []}
                }],
                "fun_decls": [
                    {
                        "def_id": 0,
                        "item_meta": meta(&["fixture", "T", "outer"]),
                        "src": {"TraitDefault": {"trait_ref": {"id": 0}, "item_id": 0}},
                        "generics": {
                            "regions": [],
                            "types": [{"index": 0, "name": "Self", "variance": "Unknown"}],
                            "const_generics": [],
                            "trait_clauses": [{
                                "clause_id": 0,
                                "span": span,
                                "origin": "TraitSelf",
                                "trait_": {
                                    "regions": [],
                                    "skip_binder": {
                                        "id": 0,
                                        "generics": {
                                            "regions": [],
                                            "types": [self_ty.clone()],
                                            "const_generics": [],
                                            "trait_refs": []
                                        }
                                    }
                                }
                            }]
                        },
                        "signature": default_sig,
                        "body": body(&self_ty, vec![
                            call_block(json!({"Trait": [clause_self, 1]}), &self_ty, 1),
                            ret.clone()
                        ])
                    },
                    {
                        "def_id": 1,
                        "item_meta": meta(&["fixture", "S", "inner"]),
                        "src": {"TraitImpl": {
                            "impl_ref": {"id": 0, "generics": empty_g},
                            "trait_ref": {"id": 0, "generics": {
                                "regions": [], "types": [adt_s.clone()],
                                "const_generics": [], "trait_refs": []
                            }},
                            "item_id": 1,
                            "reuses_default": false
                        }},
                        "signature": bool_out,
                        "body": body(&adt_s, vec![ret.clone()])
                    },
                    {
                        "def_id": 2,
                        "item_meta": meta(&["fixture", "call_outer"]),
                        "src": "Normal",
                        "signature": bool_out,
                        "body": body(&adt_s, vec![
                            call_block(json!({"Trait": [impl_ref.clone(), 0]}), &adt_s, 1),
                            ret
                        ])
                    }
                ],
                "trait_decls": [{
                    "def_id": 0,
                    "item_meta": meta(&["fixture", "T"]),
                    "methods": [{}, {}]
                }],
                "trait_impls": [{
                    "def_id": 0,
                    "impl_trait": {
                        "id": 0,
                        "generics": {
                            "regions": [], "types": [adt_s],
                            "const_generics": [], "trait_refs": []
                        }
                    },
                    "implied_trait_refs": [],
                    "methods": [
                        {
                            "kind": {"TraitMethod": [0, 0]},
                            "skip_binder": {"id": 0, "generics": empty_g}
                        },
                        {
                            "kind": {"TraitMethod": [0, 1]},
                            "skip_binder": {"id": 1, "generics": empty_g}
                        }
                    ]
                }],
                "files": []
            }
        });
        (
            Llbc::from_slice(file.to_string().as_bytes()).expect("trait-default fixture"),
            impl_ref,
        )
    }

    /// A provided default specialized for a concrete `Self` lowers
    /// `self.inner()` to the impl method, not `__trait_method`.
    #[test]
    fn specialized_trait_default_self_call_names_the_impl_method() {
        use crate::model::{CallTarget, OpKind};
        use majit_charon_reader::ullbc::{CallFunc, CallKind, TermKind};

        let (llbc, impl_ref) = trait_default_self_call_llbc();
        let payload = json!([impl_ref, 0]);
        let (fn_id, generics) = trait_impl_method(&payload, &llbc).expect("default FunDecl");
        assert_eq!(fn_id, 0, "inherited default outer");
        assert_eq!(
            generics.pointer("/types/0/Adt/id").and_then(Value::as_u64),
            Some(0),
            "Self is S: {generics}"
        );
        assert_eq!(
            generics
                .pointer("/trait_refs/0/kind/TraitImpl/id")
                .and_then(Value::as_u64),
            Some(0),
            "TraitSelf is the selected impl: {generics}"
        );

        let fd = llbc.fn_by_id(0).expect("outer");
        let trait_refs = generics
            .get("trait_refs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let types = generics
            .get("types")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let copied = substituted_unstructured(fd, &llbc, &trait_refs, &types, &[])
            .expect("substituted default body");
        let TermKind::Call { call, .. } =
            copied.body()[0].term(&llbc).expect("outer call terminator")
        else {
            panic!("expected Call after substitution");
        };
        let CallFunc::Regular(reg) = &call.func else {
            panic!("expected Regular");
        };
        let CallKind::Trait(inner_payload) = &reg.kind else {
            panic!("expected Trait call, got {:?}", reg.kind);
        };
        let (inner_id, _) = trait_impl_method(inner_payload, &llbc)
            .expect("substituted self.inner() is the impl method");
        assert_eq!(inner_id, 1, "impl override inner, payload={inner_payload}");

        let program = crate::test_support::build_semantic_program_from_llbc(&llbc)
            .expect("semantic program for trait-default spec");
        let spec = program
            .functions
            .iter()
            .find(|f| f.name.contains("outer__spec_"))
            .unwrap_or_else(|| {
                panic!(
                    "specialized outer in {:?}",
                    program
                        .functions
                        .iter()
                        .map(|f| f.name.as_str())
                        .collect::<Vec<_>>()
                )
            });
        let call_leaves: Vec<String> = spec
            .graph()
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => Some(segments.join("::")),
                _ => None,
            })
            .collect();
        assert!(
            call_leaves.iter().any(|path| path.ends_with("inner")),
            "spec body calls the impl method; calls={call_leaves:?}"
        );
        assert!(
            call_leaves
                .iter()
                .all(|path| !path.contains("__trait_method")),
            "spec body must not residualize __trait_method; calls={call_leaves:?}"
        );
    }

    fn value_has_depth0_clause(v: &Value) -> bool {
        if v.pointer("/kind/Clause/Bound/0").and_then(Value::as_u64) == Some(0) {
            return true;
        }
        match v {
            Value::Array(items) => items.iter().any(value_has_depth0_clause),
            Value::Object(map) => map.values().any(value_has_depth0_clause),
            _ => false,
        }
    }

    fn empty_generic_args() -> Value {
        json!({
            "regions": [],
            "types": [],
            "const_generics": [],
            "trait_refs": []
        })
    }

    fn trait_impl_ref(id: u64, generics: Value) -> Value {
        json!({
            "kind": {"TraitImpl": {"id": id, "generics": generics}},
            "trait_decl_ref": {"id": 0, "generics": empty_generic_args()}
        })
    }

    /// `edges` `{"Deduplicated": id}` hops. Body `start + i` (i < edges - 1)
    /// is a `TraitImpl` whose `generics.trait_refs` holds
    /// `{"Deduplicated": start + i + 1}`. Body `start + edges - 1` is
    /// `terminal`. `"kind"` stays the first key so the pair lands in the
    /// trait table.
    fn dedup_chain_pairs(start: u64, edges: u64, terminal: &Value) -> Vec<Value> {
        let mut pairs = Vec::with_capacity(edges as usize);
        for step in 0..edges {
            let id = start + step;
            let body = if step + 1 == edges {
                terminal.clone()
            } else {
                json!({
                    "kind": {
                        "TraitImpl": {
                            "id": 0,
                            "generics": {
                                "regions": [],
                                "types": [],
                                "const_generics": [],
                                "trait_refs": [{"Deduplicated": id + 1}]
                            }
                        }
                    },
                    "trait_decl_ref": {"id": 0, "generics": empty_generic_args()}
                })
            };
            pairs.push(json!({"Value": [id, body]}));
        }
        pairs
    }

    /// Hash-cons bodies and impl rows `resolve_trait_ref` reads.
    /// `"kind"` is the first key so `collect_dedup_bodies` files the
    /// `Value` pair in the trait table. Id 3 is a type `TypeVar`.
    /// Ids 100..=111 are twelve acyclic `Deduplicated` edges ending in a
    /// closed `TraitImpl`. Ids 200..=211 are the same chain ending in a
    /// `Clause`. Impl rows 3..=14 are twelve `ParentClause` hops ending
    /// at the closed `BuiltinOrAuto`.
    fn closedness_llbc() -> Llbc {
        let empty = empty_generic_args();
        let builtin = json!({
            "kind": {
                "BuiltinOrAuto": {
                    "builtin_data": "Sized",
                    "parent_trait_refs": [],
                    "types": []
                }
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        let clause = json!({
            "kind": {"Clause": [{"Bound": [0, 0]}, {"regions": []}]},
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        let cycle = json!({
            "kind": {
                "TraitImpl": {
                    "id": 1,
                    "generics": {
                        "regions": [],
                        "types": [],
                        "const_generics": [],
                        "trait_refs": [{"Deduplicated": 11}]
                    }
                }
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        let closed_impl = trait_impl_ref(0, empty.clone());
        let type_var = json!({"TypeVar": {"Bound": [1, 0]}});
        let self_parent = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 1, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        let embedded = json!({
            "kind": {
                "TraitImpl": {
                    "id": 2,
                    "generics": {
                        "regions": [],
                        "types": [],
                        "const_generics": [],
                        "trait_refs": [{
                            "kind": {
                                "ParentClause": [
                                    {"kind": {"TraitImpl": {"id": 2, "generics": empty}}},
                                    0,
                                    {"regions": []}
                                ]
                            },
                            "trait_decl_ref": {"id": 0, "generics": empty}
                        }]
                    }
                }
            },
            "trait_decl_ref": {"id": 0, "generics": empty}
        });
        let row = |implied: Value| {
            json!({
                "impl_trait": {"id": 0},
                "implied_trait_refs": implied
            })
        };
        let mut trait_impls = vec![
            row(json!([
                {"Value": [7, builtin]},
                {"Value": [11, cycle]},
                {"Value": [8, clause]},
                {"Value": [3, type_var]},
                {"Value": [9, closed_impl]}
            ])),
            row(json!([self_parent])),
            row(json!([embedded])),
        ];
        let parent_hops = 12u64;
        let parent_base = trait_impls.len() as u64;
        for step in 0..parent_hops {
            let implied = if step + 1 == parent_hops {
                builtin.clone()
            } else {
                json!({
                    "kind": {
                        "ParentClause": [
                            {
                                "kind": {
                                    "TraitImpl": {
                                        "id": parent_base + step + 1,
                                        "generics": empty
                                    }
                                }
                            },
                            0,
                            {"regions": []}
                        ]
                    },
                    "trait_decl_ref": {"id": 0, "generics": empty}
                })
            };
            trait_impls.push(row(json!([implied])));
        }
        let mut dedup_pairs = dedup_chain_pairs(100, 12, &closed_impl);
        dedup_pairs.extend(dedup_chain_pairs(200, 12, &clause));
        trait_impls.push(row(Value::Array(dedup_pairs)));
        // Row 16: `implied_trait_refs[0]` is the shared builtin body by id.
        trait_impls.push(row(json!([{"Deduplicated": 7}])));
        // Charon numbers `trait_impls` by `def_id`; impls are found by it.
        for (def_id, row) in trait_impls.iter_mut().enumerate() {
            row["def_id"] = json!(def_id);
        }
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [],
                "files": [],
                "trait_impls": trait_impls
            }
        });
        Llbc::from_slice(file.to_string().as_bytes()).expect("closedness fixture")
    }

    #[test]
    fn trait_ref_is_closed_rejects_clause() {
        let llbc = empty_llbc();
        let object = json!({
            "kind": {"Clause": {"Bound": [0, 0]}},
            "trait_decl_ref": {"id": 1, "generics": empty_generic_args()}
        });
        let pair = json!({
            "kind": {"Clause": [{"Bound": [1, 0]}, {"regions": []}]},
            "trait_decl_ref": {"id": 1, "generics": empty_generic_args()}
        });
        assert!(!trait_ref_is_closed(&object, &llbc));
        assert!(!trait_ref_is_closed(&pair, &llbc));
        let wrapped = json!({"Value": [4, object]});
        assert!(!trait_ref_is_closed(&wrapped, &llbc));
    }

    #[test]
    fn trait_ref_is_closed_trait_impl_generics() {
        let llbc = closedness_llbc();
        assert!(
            llbc.dedup_body(3).is_some(),
            "type id 3 is the TypeVar table"
        );
        let empty = empty_generic_args();
        assert!(trait_ref_is_closed(
            &trait_impl_ref(1, empty.clone()),
            &llbc
        ));
        let open_ty = trait_impl_ref(
            1,
            json!({
                "regions": [],
                "types": [{"TypeVar": {"Bound": [1, 0]}}],
                "const_generics": [],
                "trait_refs": []
            }),
        );
        assert!(
            !trait_ref_is_closed(&open_ty, &llbc),
            "Bound[1] is open, same rule as concrete_type_args"
        );
        let dedup_ty = trait_impl_ref(
            1,
            json!({
                "regions": [],
                "types": [{"Deduplicated": 3}],
                "const_generics": [],
                "trait_refs": []
            }),
        );
        assert!(!trait_ref_is_closed(&dedup_ty, &llbc));
        let open_const = trait_impl_ref(
            1,
            json!({
                "regions": [],
                "types": [],
                "const_generics": [{"kind": {"Var": {"Bound": [0, 0]}}}],
                "trait_refs": []
            }),
        );
        assert!(!trait_ref_is_closed(&open_const, &llbc));
        let nested_clause = trait_impl_ref(
            1,
            json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": [{"kind": {"Clause": {"Bound": [2, 0]}}}]
            }),
        );
        assert!(!trait_ref_is_closed(&nested_clause, &llbc));
        let nested_closed = trait_impl_ref(
            1,
            json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": [trait_impl_ref(4, empty.clone())]
            }),
        );
        assert!(trait_ref_is_closed(&nested_closed, &llbc));
        let mut inner = trait_impl_ref(0, empty.clone());
        for id in 1..12 {
            inner = json!({
                "regions": [],
                "skip_binder": {
                    "kind": {
                        "TraitImpl": {
                            "id": id,
                            "generics": {
                                "regions": [],
                                "types": [],
                                "const_generics": [],
                                "trait_refs": [inner]
                            }
                        }
                    },
                    "trait_decl_ref": {"id": 0, "generics": empty}
                }
            });
        }
        assert!(
            trait_ref_is_closed(&inner, &llbc),
            "inline skip_binder nesting is not a hop"
        );
    }

    #[test]
    fn trait_ref_is_closed_parent_clause() {
        let llbc = closedness_llbc();
        let empty = empty_generic_args();
        let resolved = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 0, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        assert!(
            trait_ref_is_closed(&resolved, &llbc),
            "implied[0] is the closed BuiltinOrAuto"
        );
        let missing_impl = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 99, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        assert!(!trait_ref_is_closed(&missing_impl, &llbc));
        let bad_index = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 0, "generics": empty}}},
                    9,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        assert!(!trait_ref_is_closed(&bad_index, &llbc));
        let self_parent = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 1, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        assert!(
            resolve_trait_ref(&self_parent, &llbc, &mut Vec::new()).is_none(),
            "a repeated ParentClause (impl, index) stays unresolved"
        );
        assert!(
            !trait_ref_is_closed(&self_parent, &llbc),
            "a repeated ParentClause (impl, index) is a cycle"
        );
        let embedded = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 2, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {"id": 0, "generics": empty}
        });
        assert!(
            !trait_ref_is_closed(&embedded, &llbc),
            "a TraitImpl that re-embeds this ParentClause is not closed"
        );
    }

    #[test]
    fn trait_ref_is_closed_builtin_or_auto() {
        let llbc = empty_llbc();
        let empty = empty_generic_args();
        let closed = json!({
            "kind": {
                "BuiltinOrAuto": {
                    "builtin_data": "Sized",
                    "parent_trait_refs": [],
                    "types": []
                }
            },
            "trait_decl_ref": {"skip_binder": {"id": 1, "generics": empty}}
        });
        assert!(trait_ref_is_closed(&closed, &llbc));
        let open_parent = json!({
            "kind": {
                "BuiltinOrAuto": {
                    "builtin_data": "Sized",
                    "parent_trait_refs": [{"kind": {"Clause": {"Bound": [0, 0]}}}],
                    "types": []
                }
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        assert!(!trait_ref_is_closed(&open_parent, &llbc));
        let open_decl_ty = json!({
            "kind": {
                "BuiltinOrAuto": {
                    "builtin_data": "Sized",
                    "parent_trait_refs": [],
                    "types": []
                }
            },
            "trait_decl_ref": {
                "id": 1,
                "generics": {
                    "regions": [],
                    "types": [{"TypeVar": {"Bound": [0, 0]}}],
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        });
        assert!(!trait_ref_is_closed(&open_decl_ty, &llbc));
    }

    #[test]
    fn trait_ref_is_closed_decl_trait_refs_and_other_kinds() {
        let llbc = empty_llbc();
        let empty = empty_generic_args();
        let mut open_decl = trait_impl_ref(1, empty.clone());
        open_decl["trait_decl_ref"]["generics"]["trait_refs"] =
            json!([{"kind": {"Clause": {"Bound": [0, 0]}}}]);
        assert!(
            !trait_ref_is_closed(&open_decl, &llbc),
            "decl trait_refs are closed even when TraitImpl generics are"
        );
        let dyn_ref = json!({
            "kind": "Dyn",
            "trait_decl_ref": {"skip_binder": {"id": 0, "generics": empty}}
        });
        assert!(trait_ref_is_closed(&dyn_ref, &llbc));
        let bare = json!({"trait_decl_ref": {"id": 0, "generics": empty}});
        assert!(trait_ref_is_closed(&bare, &llbc));
    }

    #[test]
    fn trait_ref_is_closed_hash_cons_and_dedup_cycle() {
        let llbc = closedness_llbc();
        assert!(llbc.dedup_trait_body(7).is_some(), "builtin id 7");
        assert!(llbc.dedup_trait_body(9).is_some(), "TraitImpl id 9");
        assert!(llbc.dedup_trait_body(11).is_some(), "cycle id 11");
        assert!(trait_ref_is_closed(&json!({"Deduplicated": 7}), &llbc));
        assert!(trait_ref_is_closed(&json!({"Deduplicated": 9}), &llbc));
        let body = llbc.dedup_trait_body(9).expect("id 9").clone();
        assert!(trait_ref_is_closed(&json!({"Value": [9, body]}), &llbc));
        assert!(
            !trait_ref_is_closed(&json!({"Deduplicated": 11}), &llbc),
            "a Deduplicated id already on the path is a cycle"
        );
        assert!(!trait_ref_is_closed(&json!({"Deduplicated": 8}), &llbc));
    }

    #[test]
    fn trait_ref_is_closed_long_acyclic_chains_and_sibling_dedup() {
        let llbc = closedness_llbc();
        assert!(llbc.dedup_trait_body(100).is_some(), "chain start 100");
        assert!(llbc.dedup_trait_body(111).is_some(), "chain end 111");
        assert!(
            llbc.dedup_trait_body(200).is_some(),
            "clause chain start 200"
        );
        assert!(llbc.dedup_trait_body(211).is_some(), "clause chain end 211");
        assert!(
            llbc.trait_impls_raw().len() >= 15,
            "impl rows 3..=14 are the ParentClause hops"
        );
        assert!(
            trait_ref_is_closed(&json!({"Deduplicated": 100}), &llbc),
            "twelve acyclic Deduplicated edges ending in a TraitImpl are closed"
        );
        assert!(
            !trait_ref_is_closed(&json!({"Deduplicated": 200}), &llbc),
            "the same chain ending in a Clause is not closed"
        );
        let empty = empty_generic_args();
        let parent = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 3, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {"id": 0, "generics": empty}
        });
        assert!(
            resolve_trait_ref(&parent, &llbc, &mut Vec::new()).is_some(),
            "twelve ParentClause hops resolve"
        );
        assert!(
            trait_ref_is_closed(&parent, &llbc),
            "twelve ParentClause hops ending at BuiltinOrAuto are closed"
        );
        let sibling = trait_impl_ref(
            1,
            json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": [{"Deduplicated": 7}, {"Deduplicated": 7}]
            }),
        );
        assert!(
            trait_ref_is_closed(&sibling, &llbc),
            "the same Deduplicated id in sibling trait_refs is not a cycle"
        );
        let shared = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 16, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            },
            "trait_decl_ref": {
                "id": 0,
                "generics": {
                    "regions": [],
                    "types": [],
                    "const_generics": [],
                    "trait_refs": [{"Deduplicated": 7}]
                }
            }
        });
        assert!(
            trait_ref_is_closed(&shared, &llbc),
            "the id the ParentClause resolved through is not on the path of its own trait_decl_ref"
        );
    }

    #[test]
    fn trait_ref_is_closed_missing_dedup_body() {
        let llbc = closedness_llbc();
        assert!(
            llbc.dedup_body(3).is_some(),
            "id 3 is a type body, not a trait body"
        );
        assert!(llbc.dedup_trait_body(3).is_none());
        assert!(llbc.dedup_trait_body(42).is_none());
        assert!(
            !trait_ref_is_closed(&json!({"Deduplicated": 3}), &llbc),
            "a type-table id is not a trait body"
        );
        assert!(!trait_ref_is_closed(&json!({"Deduplicated": 42}), &llbc));
        let empty = empty_generic_args();
        let mut with_decl = trait_impl_ref(1, empty.clone());
        with_decl["trait_decl_ref"] = json!({"Deduplicated": 42});
        assert!(
            !trait_ref_is_closed(&with_decl, &llbc),
            "trait_decl_ref with no dedup body"
        );
        let open_parent = json!({
            "kind": {
                "BuiltinOrAuto": {
                    "builtin_data": "Sized",
                    "parent_trait_refs": [{"Deduplicated": 42}],
                    "types": []
                }
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        assert!(!trait_ref_is_closed(&open_parent, &llbc));
        assert!(!trait_ref_is_closed(&json!(null), &llbc));
        assert!(!trait_ref_is_closed(&json!(1), &llbc));
        assert!(!trait_ref_is_closed(&json!("Clause"), &llbc));
        assert!(!trait_ref_is_closed(&json!([]), &llbc));
        assert!(
            concrete_trait_refs_or_empty(&json!({"trait_refs": [{"Deduplicated": 42}]}), &llbc)
                .is_none()
        );
    }

    #[test]
    fn concrete_trait_refs_or_empty_requires_closed_refs() {
        let llbc = closedness_llbc();
        let empty = empty_generic_args();
        assert_eq!(
            concrete_trait_refs_or_empty(&json!({"trait_refs": []}), &llbc),
            Some(vec![])
        );
        let closed = trait_impl_ref(1, empty.clone());
        assert_eq!(
            concrete_trait_refs_or_empty(&json!({"trait_refs": [closed.clone()]}), &llbc),
            Some(vec![closed])
        );
        let nested_clause = trait_impl_ref(
            1,
            json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": [{"kind": {"Clause": {"Bound": [0, 0]}}}]
            }),
        );
        assert!(
            concrete_trait_refs_or_empty(&json!({"trait_refs": [nested_clause]}), &llbc).is_none()
        );
        let unresolved = json!({
            "kind": {
                "ParentClause": [
                    {"kind": {"TraitImpl": {"id": 99, "generics": empty}}},
                    0,
                    {"regions": []}
                ]
            }
        });
        assert!(
            concrete_trait_refs_or_empty(&json!({"trait_refs": [unresolved]}), &llbc).is_none()
        );
    }

    /// `impl<T: Ord, const N: usize> Ord for Wrapper<T, N>` stores its
    /// implied `PartialOrd` ref in the impl binder. `specialize_argtype`
    /// / `FunctionDesc.cachedgraph` instantiate that ref with the parent
    /// `TraitImpl`'s arguments. `TraitParam::identity_tref_at_depth`
    /// writes the clause as `Bound(2, 0)` under the implied `PolyTraitRef`
    /// plus the clause's own binder; the type and const variables are
    /// `Bound(1, _)` under the implied binder alone.
    fn parent_clause_instantiation_llbc() -> Llbc {
        parent_clause_instantiation_llbc_with_ids(0, 1)
    }

    /// The same two impls stored at rows 0 and 1 under `def_id`s
    /// `generic_id` and `bare_id`.
    fn parent_clause_instantiation_llbc_with_ids(generic_id: u64, bare_id: u64) -> Llbc {
        let empty = empty_generic_args();
        let poly_clause = json!({
            "regions": [],
            "skip_binder": {
                "kind": {"Clause": [{"Bound": [2, 0]}, {"regions": []}]},
                "trait_decl_ref": {"id": 1, "generics": empty.clone()}
            }
        });
        let implied_body = json!({
            "kind": {
                "TraitImpl": {
                    "id": 4,
                    "generics": {
                        "regions": [],
                        "types": [{"TypeVar": {"Bound": [1, 0]}}],
                        "const_generics": [{"kind": {"Var": {"Bound": [1, 0]}}}],
                        "trait_refs": [poly_clause]
                    }
                }
            },
            "trait_decl_ref": {"id": 2, "generics": empty.clone()}
        });
        let implied_inline = json!({
            "regions": [],
            "skip_binder": implied_body.clone()
        });
        let implied_dedup = json!({
            "regions": [],
            "skip_binder": {"Deduplicated": 40}
        });
        // A `Deduplicated` wrapper under the implied binder whose body is a
        // composite that mentions the impl clause and no type variable, so
        // only the clause pass can expand it. The clause inside is counted
        // from the wrapper's depth, not from zero. Entry 4 declares id 41.
        let wrapped_body = json!({
            "kind": {
                "TraitImpl": {
                    "id": 5,
                    "generics": {
                        "regions": [],
                        "types": [],
                        "const_generics": [],
                        "trait_refs": [poly_clause.clone()]
                    }
                }
            },
            "trait_decl_ref": {"id": 2, "generics": empty.clone()}
        });
        let implied_wrapped_clause = json!({
            "regions": [],
            "skip_binder": {"Deduplicated": 41}
        });
        let builtin = json!({
            "kind": {
                "BuiltinOrAuto": {
                    "builtin_data": "Sized",
                    "parent_trait_refs": [],
                    "types": []
                }
            },
            "trait_decl_ref": {"id": 1, "generics": empty}
        });
        let generic_row = json!({
            "def_id": generic_id,
            "generics": {
                "regions": [],
                "types": [{"index": 0, "name": "T"}],
                "const_generics": [{"index": 0, "name": "N"}],
                "trait_clauses": [{
                    "clause_id": 0,
                    "origin": "WhereClauseOnImpl",
                    "trait_": {
                        "regions": [],
                        "skip_binder": {
                            "id": 1,
                            "generics": {
                                "types": [{"TypeVar": {"Bound": [1, 0]}}],
                                "const_generics": []
                            }
                        }
                    }
                }]
            },
            "impl_trait": {"id": 0},
            "implied_trait_refs": [
                implied_inline,
                implied_dedup,
                {"Value": [40, implied_body]},
                implied_wrapped_clause,
                {"Value": [41, wrapped_body]}
            ]
        });
        let bare_row = json!({
            "def_id": bare_id,
            "generics": {
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_clauses": []
            },
            "impl_trait": {"id": 0},
            "implied_trait_refs": [builtin]
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [],
                "files": [],
                "trait_impls": [generic_row, bare_row]
            }
        });
        Llbc::from_slice(file.to_string().as_bytes()).expect("parent-clause instantiation fixture")
    }

    fn parent_clause(impl_id: u64, index: u64, generics: Option<Value>) -> Value {
        let parent = match generics {
            Some(generics) => json!({"kind": {"TraitImpl": {"id": impl_id, "generics": generics}}}),
            None => json!({"kind": {"TraitImpl": {"id": impl_id}}}),
        };
        json!({
            "kind": {"ParentClause": [parent, index, {"regions": []}]},
            "trait_decl_ref": {"id": 2, "generics": empty_generic_args()}
        })
    }

    fn resolved_generics<'a>(resolved: &'a Value) -> &'a Value {
        resolved
            .pointer("/kind/TraitImpl/generics")
            .expect("resolved TraitImpl generics")
    }

    #[test]
    fn parent_clause_instantiates_implied_with_parent_generics() {
        let llbc = parent_clause_instantiation_llbc();
        let lens = llbc.trait_impl_generics(0).expect("generic impl lens");
        assert_eq!(lens.types_len, Some(1));
        assert_eq!(lens.const_generics_len, Some(1));
        assert_eq!(lens.trait_clauses.as_ref().map(Vec::len), Some(1));
        assert!(
            llbc.dedup_trait_body(40).is_some(),
            "id 40 is the implied TraitImpl body"
        );
        let shared = llbc.dedup_trait_body(40).expect("id 40").clone();

        let i64 = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
        let n4 = usize_const("4");
        let empty = empty_generic_args();
        let evidence = json!({
            "kind": {"TraitImpl": {"id": 7, "generics": empty.clone()}},
            "trait_decl_ref": {"id": 3, "generics": empty}
        });
        let concrete_args = json!({
            "regions": [],
            "types": [i64.clone()],
            "const_generics": [n4.clone()],
            "trait_refs": [evidence.clone()]
        });
        let assert_instantiated = |resolved: &Value, what: &str| {
            let generics = resolved_generics(resolved);
            assert_eq!(
                generics.pointer("/types/0"),
                Some(&i64),
                "{what} type: {generics}"
            );
            assert_eq!(
                generics.pointer("/const_generics/0"),
                Some(&n4),
                "{what} const: {generics}"
            );
            assert_eq!(
                generics.pointer("/trait_refs/0"),
                Some(&evidence),
                "{what} clause: {generics}"
            );
        };

        let concrete = parent_clause(0, 0, Some(concrete_args.clone()));
        let resolved = resolve_trait_ref(&concrete, &llbc, &mut Vec::new())
            .expect("concrete ParentClause resolves");
        assert_instantiated(&resolved, "inline");
        assert!(
            trait_ref_is_closed(&concrete, &llbc),
            "concrete parent arguments close the implied ref"
        );

        let dedup = parent_clause(0, 1, Some(concrete_args.clone()));
        let resolved_dedup = resolve_trait_ref(&dedup, &llbc, &mut Vec::new())
            .expect("deduped implied ref resolves");
        assert_instantiated(&resolved_dedup, "dedup");
        assert!(trait_ref_is_closed(&dedup, &llbc));
        assert_eq!(
            llbc.dedup_trait_body(40),
            Some(&shared),
            "substitution must not write the shared dedup body"
        );

        let open_ty = json!({"TypeVar": {"Bound": [0, 3]}});
        let open_args = json!({
            "regions": [],
            "types": [open_ty.clone()],
            "const_generics": [n4.clone()],
            "trait_refs": [evidence.clone()]
        });
        let open = parent_clause(0, 0, Some(open_args));
        let resolved_open =
            resolve_trait_ref(&open, &llbc, &mut Vec::new()).expect("open parent still resolves");
        assert_eq!(
            resolved_generics(&resolved_open).pointer("/types/0"),
            Some(&open_ty),
            "open parent type is copied into the implied ref"
        );
        assert_eq!(
            resolved_generics(&resolved_open).pointer("/trait_refs/0"),
            Some(&evidence),
            "the impl clause is still replaced when the type argument is open"
        );
        assert!(
            !trait_ref_is_closed(&open, &llbc),
            "an open parent argument stays not closed"
        );

        let mismatched = parent_clause(
            0,
            0,
            Some(json!({
                "regions": [],
                "types": [i64.clone(), i64.clone()],
                "const_generics": [usize_const("4")],
                "trait_refs": [evidence.clone()]
            })),
        );
        assert!(
            resolve_trait_ref(&mismatched, &llbc, &mut Vec::new()).is_none(),
            "argument counts that differ from the impl stay unresolved"
        );
        assert!(!trait_ref_is_closed(&mismatched, &llbc));

        let wrapped = parent_clause(0, 3, Some(concrete_args.clone()));
        let resolved_wrapped =
            resolve_trait_ref(&wrapped, &llbc, &mut Vec::new()).expect("wrapped clause resolves");
        assert_eq!(
            resolved_generics(&resolved_wrapped).pointer("/trait_refs/0"),
            Some(&evidence),
            "a clause behind a wrapper under the implied binder is substituted"
        );

        // `instantiate.rs bind_trait_ref` resolves the same entry: the impl
        // clause is the parent's argument, not the caller's binding.
        let caller_binding = json!({
            "kind": {"TraitImpl": {"id": 9, "generics": empty_generic_args()}},
            "trait_decl_ref": {"id": 3, "generics": empty_generic_args()}
        });
        let bound = crate::memory::gctransform::instantiate::bind_trait_ref(
            &llbc,
            &concrete,
            std::slice::from_ref(&caller_binding),
            0,
        )
        .expect("bind_trait_ref resolves a concrete ParentClause");
        assert_instantiated(&bound, "bind_trait_ref");

        // Impls are looked up by `def_id`, not by row: the generic impl is
        // `def_id` 7 at row 0, and its parameter lens is read from that row.
        let shifted = parent_clause_instantiation_llbc_with_ids(7, 8);
        let concrete_shifted = parent_clause(7, 0, Some(concrete_args.clone()));
        let resolved_shifted = resolve_trait_ref(&concrete_shifted, &shifted, &mut Vec::new())
            .expect("an impl whose def_id is not its row resolves");
        assert_instantiated(&resolved_shifted, "shifted");
        let bound_shifted = crate::memory::gctransform::instantiate::bind_trait_ref(
            &shifted,
            &concrete_shifted,
            std::slice::from_ref(&caller_binding),
            0,
        )
        .expect("bind_trait_ref resolves an impl whose def_id is not its row");
        assert_instantiated(&bound_shifted, "shifted bind_trait_ref");

        let bare = parent_clause(1, 0, Some(empty_generic_args()));
        assert!(
            resolve_trait_ref(&bare, &llbc, &mut Vec::new()).is_some(),
            "a non-generic impl still resolves"
        );
        assert!(
            trait_ref_is_closed(&bare, &llbc),
            "a non-generic impl's implied ref stays closed"
        );
        let bare_without_generics = parent_clause(1, 0, None);
        assert!(trait_ref_is_closed(&bare_without_generics, &llbc));

        let generic_without_args = parent_clause(0, 0, None);
        let unresolved = resolve_trait_ref(&generic_without_args, &llbc, &mut Vec::new())
            .expect("missing parent generics leave the implied ref");
        let unresolved_generics = resolved_generics(&unresolved);
        assert_eq!(
            unresolved_generics.pointer("/types/0/TypeVar/Bound/0"),
            Some(&json!(1)),
            "no parent generics leaves the impl type variable"
        );
        assert!(
            !trait_ref_is_closed(&generic_without_args, &llbc),
            "the unsubstituted implied ref is not closed"
        );
    }
}
