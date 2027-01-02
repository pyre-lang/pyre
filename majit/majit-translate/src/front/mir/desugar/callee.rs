//! Callee classification helpers (fn-ptr family, registered paths, dest-ref tracing).

use super::*;
use crate::front::mir::views::tyref_array_parts;
use std::collections::BTreeSet;
use std::sync::Arc;

/// Which PBC family an `OpKind::IndirectCall` through a bare function
/// pointer carries — the `c_graphs` argument `FunctionReprBase.call`
/// appends at `rpbc.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::front::mir) enum FnPtrFamily {
    /// The generated builtin-wrapper family.  `Some([])` is the
    /// pre-CallControl marker `rpbc::lower_indirect_calls` fills once the
    /// registered graphs and the linker-resolved wrapper addresses are
    /// available.
    BuiltinWrapper,
    /// The typed two-word `BuiltinCode.fastfunc_2` family.  `Some([])`
    /// plus `family_key = FnPtrField { gateway::BuiltinCode, fastfunc_2 }`
    /// is the marker `rpbc::lower_indirect_calls` fills from the registered
    /// `__majit_fastfunc_2_*` graphs.  The slice `BuiltinWrapper` family
    /// must not own this pointer: the signatures differ.
    BuiltinFastFunc2,
    /// The candidate set is not recoverable from the LLBC: the pointer is
    /// installed at runtime (a host-registered callback, a settable hook),
    /// so the addresses that reach the site are not a closed set a static
    /// walk of the artifact can enumerate.  Carries `None` —
    /// `graphs_from` then answers `None` (`call.py`) and
    /// `guess_call_kind` answers `residual` (`call.py`), so
    /// `rewrite_op_indirect_call` emits `handle_residual_call`
    /// (`jtransform.py`).  `None` is also what keeps the family
    /// analyzers conservative: `Some([])` reads as "empty family" and
    /// collapses canraise / can_invalidate / forces_virtualizable to their
    /// bottom result, which is unsound for a callee this side cannot see.
    Unknown,
}

/// `register_eval_override`'s `FnDef` argument, then every other `FnDef`
/// assigned to that parameter's type (the plain evaluator).
fn discover_eval_hook_families_uncached(llbc: &Llbc) -> (Vec<String>, Vec<String>) {
    let Some(eval_ty) = eval_fn_type_id(llbc) else {
        return (Vec::new(), Vec::new());
    };
    let registrar_ids = registrar_fun_ids(llbc);
    let mut overrides = Vec::new();
    let mut plain = Vec::new();
    for fd in llbc.iter_local_fns() {
        let Some(body) = fd.unstructured_shared() else {
            continue;
        };
        let assigns = collect_local_assigns(llbc, &body);
        let bounds = collect_local_fn_bounds(llbc, &assigns);
        let forward_blocks = forward_reachable_mask(llbc, &body);
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(fun) = rvalue_fundef(llbc, rvalue) else {
                    continue;
                };
                if tyref_dedup_id(&place.ty) == Some(eval_ty) {
                    push_registered_fun_path(llbc, fun, &mut plain);
                }
            }
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            let CallFunc::Regular(reg) = &call.func else {
                continue;
            };
            let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                continue;
            };
            if !registrar_ids.contains(id) {
                continue;
            }
            let Some(arg) = call.args.first() else {
                continue;
            };
            for fun in operand_bound_fundefs(llbc, arg, &bounds) {
                push_registered_fun_path(llbc, fun, &mut overrides);
            }
        }
    }
    (overrides, plain)
}

/// [`discover_eval_hook_families_uncached`], computed once per artefact.
fn discover_eval_hook_families(llbc: &Llbc) -> &(Vec<String>, Vec<String>) {
    llbc_derived(llbc)
        .eval_hook_families
        .get_or_init(|| discover_eval_hook_families_uncached(llbc))
}

/// The registered-override graph of the EvalFn family (`register_eval_override`'s
/// `FnDef` argument). The plain evaluator is not in this list.
pub(crate) fn discover_eval_override_graphs(llbc: &Llbc) -> Vec<String> {
    discover_eval_hook_families(llbc).0.clone()
}

/// Crate-stripped paths of the prebuilt eval hook in this artefact.
///
/// `register_eval_override`'s `FnDef` argument, then every other `FnDef`
/// assigned to that parameter's type (the plain evaluator). Callers in
/// another crate see the registrar as an external `FunDecl`; the
/// translator unions the lists before lowering.
pub(crate) fn discover_eval_hook_graphs(llbc: &Llbc) -> Vec<String> {
    let (overrides, plain) = discover_eval_hook_families(llbc);
    let mut overrides = overrides.clone();
    for path in plain {
        if !overrides.contains(path) {
            overrides.push(path.clone());
        }
    }
    overrides
}

/// Crate-stripped paths of the `ProfileFunc` family in this artefact.
///
/// `setllprofile` / `store_profilefunc` / `setprofile` `FnDef` arguments,
/// `FnDef` values stored into a `profilefunc` field or a `ProfileFunc`-typed
/// place, and every `FunDecl` whose signature equals that `fn` type.
/// Callers in another crate see the store as an external `FunDecl`; the
/// translator unions the lists before lowering.
///
/// Keys on the `ProfileFunc` type (`executioncontext.py` `setllprofile` /
/// `_trace`), not on member names: `app_profile_call` / `lsprof_call` are
/// discovered, not baked.
pub(crate) fn discover_profilefunc_graphs(llbc: &Llbc) -> Vec<String> {
    llbc_derived(llbc)
        .profilefunc_graphs
        .get_or_init(|| discover_profilefunc_graphs_uncached(llbc))
        .clone()
}

fn discover_profilefunc_graphs_uncached(llbc: &Llbc) -> Vec<String> {
    let info = profilefunc_type_info(llbc);
    let store_ids = profilefunc_store_fun_ids(llbc);
    let mut graphs = Vec::new();
    for fd in llbc.iter_local_fns() {
        let Some(body) = fd.unstructured_shared() else {
            continue;
        };
        let mut bound = vec![None; body.locals.locals.len()];
        let forward_blocks = forward_reachable_mask(llbc, &body);
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let funs = rvalue_fundefs(llbc, rvalue);
                if let PlaceKind::Local(index) = place.kind
                    && (index as usize) < bound.len()
                    && let Some(&fun) = funs.last()
                {
                    bound[index as usize] = Some(fun);
                }
                if tyref_is_profilefunc_family_with(&place.ty, llbc, info)
                    || place_is_profilefunc_field(place, llbc)
                {
                    for fun in funs {
                        push_registered_fun_path(llbc, fun, &mut graphs);
                    }
                }
            }
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            let CallFunc::Regular(reg) = &call.func else {
                continue;
            };
            let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                continue;
            };
            if !store_ids.contains(id) {
                continue;
            }
            for arg in &call.args {
                if let Some(fun) = operand_bound_fundef(llbc, arg, &bound) {
                    push_registered_fun_path(llbc, fun, &mut graphs);
                }
            }
        }
    }
    if let Some(skip_binder) = info.skip_binder.as_ref() {
        for fd in llbc.iter_fun_decls() {
            if fun_decl_signature_matches_fnptr(fd, skip_binder, llbc) {
                push_registered_fun_path(llbc, fd.def_id, &mut graphs);
            }
        }
    }
    graphs
}

/// Type spellings of the `ProfileFunc` slot in this artefact: the alias
/// leaf, `Option<ProfileFunc>`, and the expanded `fn(...)` Charon renders
/// after peeling `TypeDeclKind::Alias`.
pub(crate) fn discover_profilefunc_spellings(llbc: &Llbc) -> Vec<String> {
    profilefunc_type_info(llbc).spellings.clone()
}

/// Whether `ty` is `ProfileFunc` / `Option<ProfileFunc>` or a published
/// expanded `fn(...)` spelling of that slot.
pub(in crate::front::mir) fn tyref_is_profilefunc_family(ty: &TyRef, llbc: &Llbc) -> bool {
    let spellings = profilefunc_spellings_of(llbc);
    tyref_matches_profilefunc_spellings(ty, llbc, &spellings)
        || tyref_is_profilefunc_family_with(ty, llbc, profilefunc_type_info(llbc))
}

fn profilefunc_spellings_of(llbc: &Llbc) -> Vec<String> {
    let published = llbc.profilefunc_spellings();
    if !published.is_empty() {
        return published;
    }
    let tls = crate::profilefunc_family::profilefunc_spellings();
    if !tls.is_empty() {
        return tls;
    }
    discover_profilefunc_spellings(llbc)
}

fn profilefunc_graphs_of(llbc: &Llbc) -> Vec<String> {
    let published = llbc.profilefunc_graphs();
    if !published.is_empty() {
        return published;
    }
    let tls = crate::profilefunc_family::profilefunc_graphs();
    if !tls.is_empty() {
        return tls;
    }
    discover_profilefunc_graphs(llbc)
}

fn tyref_matches_profilefunc_spellings(ty: &TyRef, llbc: &Llbc, spellings: &[String]) -> bool {
    let rendered = tyref_to_ast_string(ty, llbc);
    if spelling_matches_profilefunc(&rendered, spellings) {
        return true;
    }
    if let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) {
        let inner = tyref_to_ast_string(&payload, llbc);
        if spelling_matches_profilefunc(&inner, spellings) {
            return true;
        }
    }
    false
}

/// Whether `spelling` is the alias leaf or one of the spellings in
/// `published`. The per-artefact discovery stores results derived from
/// this answer, so it reads nothing but its arguments.
fn spelling_matches_profilefunc(spelling: &str, published: &[String]) -> bool {
    if crate::profilefunc_family::leaf_is_profilefunc(spelling) {
        return true;
    }
    let inner = crate::profilefunc_family::peel_option(spelling);
    published.iter().any(|known| {
        known == spelling
            || known == inner
            || crate::profilefunc_family::peel_option(known) == inner
            || crate::profilefunc_family::peel_option(known) == spelling
    })
}

pub(in crate::front::mir) struct ProfileFuncTypeInfo {
    alias_def_ids: Vec<u64>,
    type_dedup_ids: Vec<u64>,
    skip_binder: Option<serde_json::Value>,
    spellings: Vec<String>,
}

fn profilefunc_type_info(llbc: &Llbc) -> &ProfileFuncTypeInfo {
    llbc_derived(llbc)
        .profilefunc_type_info
        .get_or_init(|| profilefunc_type_info_uncached(llbc))
}

fn profilefunc_type_info_uncached(llbc: &Llbc) -> ProfileFuncTypeInfo {
    let mut info = ProfileFuncTypeInfo {
        alias_def_ids: Vec::new(),
        type_dedup_ids: Vec::new(),
        skip_binder: None,
        spellings: Vec::new(),
    };
    for td in llbc.iter_type_decls() {
        if !path_leaf_is(td.item_meta.name_path_str(), "ProfileFunc") {
            continue;
        }
        push_unique_u64(&mut info.alias_def_ids, td.def_id);
        push_unique_spelling(&mut info.spellings, "ProfileFunc".to_string());
        push_unique_spelling(&mut info.spellings, "Option<ProfileFunc>".to_string());
        let path = td.item_meta.name_path();
        if path != "ProfileFunc" {
            push_unique_spelling(&mut info.spellings, path.clone());
            push_unique_spelling(&mut info.spellings, format!("Option<{path}>"));
        }
        let TypeDeclKind::Alias(body) = &td.kind else {
            continue;
        };
        let node = body.get("aliased_ty").unwrap_or(body);
        if let Some(skip) = fnptr_skip_binder_node(node, llbc) {
            info.skip_binder.get_or_insert_with(|| skip.clone());
        }
        let alias_ty = TyRef::Other(
            serde_json::json!({
                "Adt": {
                    "id": td.def_id,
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
        let rendered = tyref_to_ast_string(&alias_ty, llbc);
        push_unique_spelling(&mut info.spellings, rendered.clone());
        push_unique_spelling(&mut info.spellings, format!("Option<{rendered}>"));
    }
    for td in llbc.iter_type_decls() {
        let Some(fields) = type_decl_struct_fields(td, llbc) else {
            continue;
        };
        for field in fields {
            if field.name.as_deref() != Some("profilefunc") {
                continue;
            }
            absorb_profilefunc_ty(&field.ty, llbc, &mut info);
        }
    }
    for fd in llbc.iter_fun_decls() {
        if !is_profilefunc_store_fun(fd) {
            continue;
        }
        for input in &fd.signature.inputs {
            if tyref_is_profilefunc_family_with(input, llbc, &info)
                || tyref_option_payload_is_fn_ptr(input, llbc)
                || tyref_node(input, llbc).is_some_and(|node| type_node_is_fn_ptr(node, llbc))
            {
                absorb_profilefunc_ty(input, llbc, &mut info);
            }
        }
    }
    info
}

fn absorb_profilefunc_ty(ty: &TyRef, llbc: &Llbc, info: &mut ProfileFuncTypeInfo) {
    if let Some(id) = tyref_dedup_id(ty) {
        push_unique_u64(&mut info.type_dedup_ids, id);
    }
    let rendered = tyref_to_ast_string(ty, llbc);
    push_unique_spelling(&mut info.spellings, rendered.clone());
    let inner = crate::profilefunc_family::peel_option(&rendered);
    if inner != rendered {
        push_unique_spelling(&mut info.spellings, inner.to_string());
    }
    if let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) {
        if let Some(id) = tyref_dedup_id(&payload) {
            push_unique_u64(&mut info.type_dedup_ids, id);
        }
        if let Some(def_id) = tyref_node(&payload, llbc).and_then(adt_node_def_id) {
            push_unique_u64(&mut info.alias_def_ids, def_id);
        }
        let payload_rendered = tyref_to_ast_string(&payload, llbc);
        push_unique_spelling(&mut info.spellings, payload_rendered);
        if info.skip_binder.is_none()
            && let Some(node) = tyref_node(&payload, llbc)
            && let Some(skip) = fnptr_skip_binder_node(node, llbc)
        {
            info.skip_binder = Some(skip.clone());
        }
    } else if let Some(def_id) = tyref_node(ty, llbc).and_then(adt_node_def_id) {
        push_unique_u64(&mut info.alias_def_ids, def_id);
        if info.skip_binder.is_none()
            && let Some(node) = tyref_node(ty, llbc)
            && let Some(skip) = fnptr_skip_binder_node(node, llbc)
        {
            info.skip_binder = Some(skip.clone());
        }
    } else if info.skip_binder.is_none()
        && let Some(node) = tyref_node(ty, llbc)
        && let Some(skip) = fnptr_skip_binder_node(node, llbc)
    {
        info.skip_binder = Some(skip.clone());
    }
}

fn fnptr_skip_binder_node<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let peeled = type_node_peel_aliases(node, llbc).unwrap_or(node);
    peeled
        .as_object()
        .and_then(|obj| obj.get("FnPtr"))
        .and_then(|fnptr| fnptr.get("skip_binder"))
}

fn tyref_is_profilefunc_family_with(ty: &TyRef, llbc: &Llbc, info: &ProfileFuncTypeInfo) -> bool {
    if let Some(id) = tyref_dedup_id(ty)
        && info.type_dedup_ids.contains(&id)
    {
        return true;
    }
    if let Some(def_id) = tyref_node(ty, llbc).and_then(adt_node_def_id)
        && info.alias_def_ids.contains(&def_id)
    {
        return true;
    }
    if tyref_matches_profilefunc_spellings(ty, llbc, &info.spellings) {
        return true;
    }
    if let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) {
        return tyref_is_profilefunc_family_with(&payload, llbc, info);
    }
    if let Some(skip) = info.skip_binder.as_ref()
        && let Some(node) = tyref_node(ty, llbc)
        && let Some(got) = fnptr_skip_binder_node(node, llbc)
    {
        return skip_binder_eq(skip, got, llbc);
    }
    false
}

fn place_is_profilefunc_field(place: &Place, llbc: &Llbc) -> bool {
    let PlaceKind::Projection(base, elem) = &place.kind else {
        return false;
    };
    let Some(field) = elem.field_payload() else {
        return false;
    };
    let Some(index) = field
        .as_array()
        .and_then(|arr| arr.get(1).or_else(|| arr.first()))
        .and_then(serde_json::Value::as_u64)
        .or_else(|| field.as_u64())
    else {
        return false;
    };
    let Some(node) = tyref_node(&base.ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc))
    else {
        return false;
    };
    let Some(decl) = adt_node_def_id(node).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    let Some(fields) = type_decl_struct_fields(decl, llbc) else {
        return false;
    };
    fields.get(index as usize).and_then(|f| f.name.as_deref()) == Some("profilefunc")
}

fn is_profilefunc_store_fun(fd: &FunDecl) -> bool {
    let path = fd.item_meta.name_path_str();
    path.ends_with("::setllprofile")
        || path.ends_with("::store_profilefunc")
        || path.ends_with("::setprofile")
}

fn profilefunc_store_fun_ids(llbc: &Llbc) -> Vec<u64> {
    llbc.iter_fun_decls()
        .filter(|fd| is_profilefunc_store_fun(fd))
        .map(|fd| fd.def_id)
        .collect()
}

fn fun_decl_signature_matches_fnptr(
    fd: &FunDecl,
    skip_binder: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(sig) = skip_binder.as_object() else {
        return false;
    };
    let is_unsafe = sig.get("is_unsafe").and_then(serde_json::Value::as_bool) == Some(true);
    if fd.signature.is_unsafe != is_unsafe {
        return false;
    }
    let Some(inputs) = sig.get("inputs").and_then(serde_json::Value::as_array) else {
        return false;
    };
    if fd.signature.inputs.len() != inputs.len() {
        return false;
    }
    for (decl_ty, expected) in fd.signature.inputs.iter().zip(inputs) {
        if tyref_to_ast_string(decl_ty, llbc) != charon_type_value_to_ast_string(expected, llbc, 0)
        {
            return false;
        }
    }
    let output = sig
        .get("output")
        .map(|ty| charon_type_value_to_ast_string(ty, llbc, 0))
        .unwrap_or_else(|| "()".to_string());
    tyref_to_ast_string(&fd.signature.output, llbc) == output
}

fn skip_binder_eq(left: &serde_json::Value, right: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(l) = left.as_object() else {
        return left == right;
    };
    let Some(r) = right.as_object() else {
        return false;
    };
    let l_unsafe = l.get("is_unsafe").and_then(serde_json::Value::as_bool) == Some(true);
    let r_unsafe = r.get("is_unsafe").and_then(serde_json::Value::as_bool) == Some(true);
    if l_unsafe != r_unsafe {
        return false;
    }
    let l_in = l.get("inputs").and_then(serde_json::Value::as_array);
    let r_in = r.get("inputs").and_then(serde_json::Value::as_array);
    match (l_in, r_in) {
        (Some(a), Some(b)) if a.len() == b.len() => {
            if a.iter().zip(b).any(|(x, y)| {
                charon_type_value_to_ast_string(x, llbc, 0)
                    != charon_type_value_to_ast_string(y, llbc, 0)
            }) {
                return false;
            }
        }
        (None, None) => {}
        _ => return false,
    }
    let l_out = l
        .get("output")
        .map(|ty| charon_type_value_to_ast_string(ty, llbc, 0))
        .unwrap_or_default();
    let r_out = r
        .get("output")
        .map(|ty| charon_type_value_to_ast_string(ty, llbc, 0))
        .unwrap_or_default();
    l_out == r_out
}

fn rvalue_fundefs(llbc: &Llbc, rvalue: &Rvalue) -> Vec<u64> {
    match rvalue {
        Rvalue::Use(operand, _) | Rvalue::UnaryOp(_, operand) | Rvalue::Cast(_, operand, _) => {
            operand_fundef(llbc, operand).into_iter().collect()
        }
        Rvalue::Aggregate(_, operands) => operands
            .iter()
            .filter_map(|operand| operand_fundef(llbc, operand))
            .collect(),
        Rvalue::Repeat { operand, .. } => operand_fundef(llbc, operand).into_iter().collect(),
        _ => Vec::new(),
    }
}

fn push_unique_u64(out: &mut Vec<u64>, id: u64) {
    if !out.contains(&id) {
        out.push(id);
    }
}

fn push_unique_spelling(out: &mut Vec<String>, spelling: String) {
    if !spelling.is_empty() && !out.contains(&spelling) {
        out.push(spelling);
    }
}

/// FunDecls stored in a struct's FnPtr fields across every FunDecl body.
///
/// Each row is `(struct_path, field, callpath)` where `struct_path` is the
/// crate-stripped defining type path (`fnptr_field_family_struct_key`) and
/// `callpath` is the FunDecl actually assigned to that field
/// (`FunctionReprBase.call` `descs = list(s_pbc.descriptions)` then
/// `row_of_graphs`). The family is the union of every store: a static
/// Aggregate, a runtime constructor, a field assignment through a place,
/// a `from_access`-style copy of the same `(struct, field)`, a copy of
/// another struct's FnPtr field (`FunctionReprBase.call` unions
/// `s_pbc.descriptions` of that source field), and a constructor
/// parameter whose call sites pass FunDecl constants
/// (`description.py FunctionDesc.pycall` unions arguments over call
/// sites; `bookkeeper.py Bookkeeper.consider_call_site` sees a direct
/// call and a call through a `SomePBC` of the storing function). A store
/// that is not a recoverable FunDecl (a parameter with no such call site,
/// a call result, a non-FnPtr place) marks the slot unknown; that field
/// publishes no row (`FnPtrFamily::Unknown` / `graphs_from` None).
pub fn discover_fnptr_field_families(llbc: &Llbc) -> Vec<(String, String, String)> {
    llbc_derived(llbc)
        .fnptr_field_families
        .get_or_init(|| discover_fnptr_field_families_uncached(llbc))
        .clone()
}

/// Crate-stripped full defining type path used as the family key together
/// with the field name. Shared by harvest, `fnptr_struct_field_target`,
/// and `register_fnptr_field_family_path`.
pub(in crate::front::mir) fn fnptr_field_family_struct_key(td: &TypeDecl) -> String {
    td.item_meta.name_path_stripped().to_string()
}

fn discover_fnptr_field_families_uncached(llbc: &Llbc) -> Vec<(String, String, String)> {
    resolve_fnptr_field_families(&collect_fnptr_family_inputs(llbc))
}

/// Per-artefact FnPtr-field stores and call arguments, keyed by
/// registered FunDecl path so a constructor in one crate and its call
/// sites in another union the same way `FunctionDesc.pycall` unions
/// arguments over the whole program.
#[derive(Clone, Debug, Default)]
pub(crate) struct FnPtrFamilyInputs {
    call_args: std::collections::HashMap<String, Vec<Vec<PathArg>>>,
    stores: Vec<FieldStore>,
    /// Struct FnPtr layouts keyed by [`fnptr_field_family_struct_key`].
    /// An Opaque TypeDecl in another artefact is the same type
    /// (`harvest_published_structs` / `apply_published_structs`); merge
    /// unions these so `resolve_fnptr_field_families` can name an
    /// [`FieldStore::OpaqueSlot`].
    layouts: std::collections::HashMap<String, Vec<Option<String>>>,
    /// A `CallFunc::Dynamic` through a fn pointer whose callee is not a
    /// closed FunDecl set. `Bookkeeper.consider_call_site` then sees a
    /// `SomePBC` of every FunDecl used as a value.
    unresolved_fnptr_dynamic: bool,
    /// FunDecls reified as values (`operand_fundef` / `__fn_const`).
    fn_defs_as_values: std::collections::BTreeSet<String>,
}

impl FnPtrFamilyInputs {
    pub(crate) fn merge(&mut self, other: Self) {
        for (callee, mut sites) in other.call_args {
            self.call_args.entry(callee).or_default().append(&mut sites);
        }
        self.stores.extend(other.stores);
        for (path, slots) in other.layouts {
            self.layouts.entry(path).or_insert(slots);
        }
        self.unresolved_fnptr_dynamic |= other.unresolved_fnptr_dynamic;
        self.fn_defs_as_values.extend(other.fn_defs_as_values);
    }
}

/// `(defining struct path, field)` a closed FnPtr-field PBC names.
type FnPtrFieldKey = (String, String);

/// binaryop.py is__default.bind and annrpython.py follow_link narrow
/// the successful Some branch. Keep this constraint on each incoming
/// edge so a whole Option joined with a payload still carries None.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct FnPtrSource<T> {
    key: T,
    narrowed: bool,
}

impl<T> FnPtrSource<T> {
    fn whole(key: T) -> Self {
        Self {
            key,
            narrowed: false,
        }
    }

    fn nonnoneify(mut self) -> Self {
        self.narrowed = true;
        self
    }
}

/// Closed sources of one constructor argument
/// (`dictdef.py DictKey.update_rdict_annotations` unions rather than
/// turning a PBC copy into top).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct PathSources {
    can_be_none: bool,
    funs: BTreeSet<String>,
    params: BTreeSet<FnPtrSource<(String, usize)>>,
    fields: BTreeSet<FnPtrSource<FnPtrFieldKey>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum PathArg {
    Sources(PathSources),
    ClosedCopy,
    Unknown,
}

#[derive(Clone, Debug)]
enum FieldStore {
    Absent {
        struct_path: String,
        field: String,
    },
    Fun {
        struct_path: String,
        field: String,
        fun_path: String,
    },
    Param {
        struct_path: String,
        field: String,
        fn_path: String,
        arg_pos: usize,
        narrowed: bool,
    },
    /// Copy of another FnPtr field (`FunctionDesc` of that PBC).
    /// Resolve unions the source field's FunDecls (`s_pbc.descriptions`);
    /// an unknown source still opens the dest.
    Alias {
        struct_path: String,
        field: String,
        src_struct_path: String,
        src_field: String,
        narrowed: bool,
    },
    Unknown {
        struct_path: String,
        field: String,
    },
    /// Store into a field of a `TypeDeclKind::Opaque` foreign type.
    /// The defining artefact's Struct layout names the slot
    /// (`apply_published_structs`); `fun_decl_has_body_in_loaded_crate`
    /// is the FunDecl analog (an Opaque import of another local crate).
    OpaqueSlot {
        struct_path: String,
        field_idx: usize,
        kind: OpaqueSlotKind,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum OpaqueSlotKind {
    Absent,
    Fun {
        fun_path: String,
    },
    Param {
        fn_path: String,
        arg_pos: usize,
        narrowed: bool,
    },
    Alias {
        src_struct_path: String,
        src_field: String,
        narrowed: bool,
    },
    Unknown,
}

/// Walk one artefact: call arguments (resolved inside that artefact)
/// and FnPtr-field stores (parameters stay parameters).
pub(crate) fn collect_fnptr_family_inputs(llbc: &Llbc) -> FnPtrFamilyInputs {
    let mut inputs = FnPtrFamilyInputs::default();
    let mut callpaths: std::collections::HashMap<u64, Option<String>> =
        std::collections::HashMap::new();
    let env_ctors = collect_closure_env_ctors(llbc);
    collect_path_call_args(llbc, &mut inputs, &mut callpaths, &env_ctors);
    let structs = fnptr_struct_tables(llbc);
    for (_, (path, slots)) in &structs {
        inputs
            .layouts
            .entry(path.clone())
            .or_insert_with(|| slots.clone());
    }
    for fd in llbc.iter_fun_decls() {
        if !fd.has_unstructured_body() {
            continue;
        }
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        enroll_fnptr_field_stores(
            llbc,
            fd.def_id,
            body,
            &structs,
            &env_ctors,
            &mut inputs.stores,
            &mut callpaths,
        );
    }
    inputs
}

/// Name [`FieldStore::OpaqueSlot`] rows from the program-wide Struct
/// layout. Same identity lookup as [`crate::front::mir::apply_published_structs`]:
/// crate-stripped path of the defining TypeDecl. A slot that is not a
/// FnPtr field in that layout is dropped.
fn named_stores_from_inputs(inputs: &FnPtrFamilyInputs) -> Vec<FieldStore> {
    let mut named = Vec::with_capacity(inputs.stores.len());
    for store in &inputs.stores {
        match store {
            FieldStore::OpaqueSlot {
                struct_path,
                field_idx,
                kind,
            } => {
                let Some(slots) = inputs.layouts.get(struct_path) else {
                    continue;
                };
                let Some(Some(field)) = slots.get(*field_idx) else {
                    continue;
                };
                let field = field.clone();
                named.push(match kind {
                    OpaqueSlotKind::Absent => FieldStore::Absent {
                        struct_path: struct_path.clone(),
                        field,
                    },
                    OpaqueSlotKind::Unknown => FieldStore::Unknown {
                        struct_path: struct_path.clone(),
                        field,
                    },
                    OpaqueSlotKind::Fun { fun_path } => FieldStore::Fun {
                        struct_path: struct_path.clone(),
                        field,
                        fun_path: fun_path.clone(),
                    },
                    OpaqueSlotKind::Param {
                        fn_path,
                        arg_pos,
                        narrowed,
                    } => FieldStore::Param {
                        struct_path: struct_path.clone(),
                        field,
                        fn_path: fn_path.clone(),
                        arg_pos: *arg_pos,
                        narrowed: *narrowed,
                    },
                    OpaqueSlotKind::Alias {
                        src_struct_path,
                        src_field,
                        narrowed,
                    } => FieldStore::Alias {
                        struct_path: struct_path.clone(),
                        field,
                        src_struct_path: src_struct_path.clone(),
                        src_field: src_field.clone(),
                        narrowed: *narrowed,
                    },
                });
            }
            other => named.push(other.clone()),
        }
    }
    named
}

/// Enclosing-body Aggregates of each `TypeDeclSrc::Closure` env.
/// `FlowContext.init_closure` / `LOAD_DEREF` read `cell_contents`; the
/// harvest follows a capture slot to these operands, then
/// `FunctionDesc.pycall` / `Bookkeeper.consider_call_site`.
fn collect_closure_env_ctors(llbc: &Llbc) -> ClosureEnvCtors {
    let mut ctors = ClosureEnvCtors::new();
    for fd in llbc.iter_fun_decls() {
        if !fd.has_unstructured_body() {
            continue;
        }
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        let forward_blocks = forward_reachable_mask(llbc, &body);
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(_, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Rvalue::Aggregate(kind, operands) = rvalue else {
                    continue;
                };
                let Some(struct_id) = aggregate_struct_decl_id(llbc, kind) else {
                    continue;
                };
                let Some(td) = llbc.type_by_id(struct_id) else {
                    continue;
                };
                if !matches!(&td.src, TypeDeclSrc::Closure(_)) {
                    continue;
                }
                ctors
                    .entry(struct_id)
                    .or_default()
                    .push((fd.def_id, operands.clone()));
            }
        }
    }
    ctors
}

type ClosureEnvCtors = std::collections::HashMap<u64, Vec<(u64, Vec<Operand>)>>;

/// `FunctionDesc.pycall` unions over every call site of a path
/// (`Bookkeeper.consider_call_site`, including a `SomePBC` of the
/// storing function). A parameter store whose sites do not close is
/// Unknown.
pub(crate) fn resolve_fnptr_field_families(
    inputs: &FnPtrFamilyInputs,
) -> Vec<(String, String, String)> {
    resolve_fnptr_field_sources(inputs).0
}

/// classdesc.py InstanceSource.s_get_value contributes None only for
/// a stored None. A self-copy contributes nothing, even for Option<fn>.
pub(crate) fn resolve_fnptr_field_sources(
    inputs: &FnPtrFamilyInputs,
) -> (Vec<(String, String, String)>, BTreeSet<FnPtrFieldKey>) {
    let mut nullable = BTreeSet::new();
    // Name the opaque slots first: a parameter store seeds the fixpoint
    // whichever artefact holds the struct layout.
    let stores = named_stores_from_inputs(inputs);
    let values = resolve_path_arg_fixpoint(inputs, &stores);
    let mut out = Vec::new();
    let mut unknown: Vec<(String, String)> = Vec::new();
    let mut aliases: Vec<(String, String, String, String, bool)> = Vec::new();
    for store in &stores {
        match store {
            FieldStore::Absent { struct_path, field } => {
                nullable.insert((struct_path.clone(), field.clone()));
            }
            FieldStore::Unknown { struct_path, field } => {
                push_unknown(&mut unknown, struct_path, field)
            }
            FieldStore::Fun {
                struct_path,
                field,
                fun_path,
            } => push_family_row(&mut out, struct_path, field, fun_path),
            FieldStore::Alias {
                struct_path,
                field,
                src_struct_path,
                src_field,
                narrowed,
            } => {
                let edge = (
                    struct_path.clone(),
                    field.clone(),
                    src_struct_path.clone(),
                    src_field.clone(),
                    *narrowed,
                );
                if !aliases.contains(&edge) {
                    aliases.push(edge);
                }
            }
            FieldStore::Param {
                struct_path,
                field,
                fn_path,
                arg_pos,
                narrowed,
            } => match path_arg_value(&values, fn_path, *arg_pos) {
                PathArg::Unknown => push_unknown(&mut unknown, struct_path, field),
                PathArg::ClosedCopy => {}
                PathArg::Sources(sources) => {
                    if !*narrowed && sources.can_be_none {
                        nullable.insert((struct_path.clone(), field.clone()));
                    }
                    for fun_path in sources.funs {
                        push_family_row(&mut out, struct_path, field, &fun_path);
                    }
                    if !sources.params.is_empty() {
                        push_unknown(&mut unknown, struct_path, field);
                    }
                    for FnPtrSource {
                        key: (src_struct_path, src_field),
                        narrowed: source_narrowed,
                    } in sources.fields
                    {
                        let edge = (
                            struct_path.clone(),
                            field.clone(),
                            src_struct_path,
                            src_field,
                            *narrowed || source_narrowed,
                        );
                        if !aliases.contains(&edge) {
                            aliases.push(edge);
                        }
                    }
                }
            },
            FieldStore::OpaqueSlot { .. } => {}
        }
    }
    resolve_field_aliases(&mut out, &mut unknown, &aliases, &mut nullable);
    out.retain(|(path, field, _)| {
        !unknown
            .iter()
            .any(|(unknown_path, unknown_field)| unknown_path == path && unknown_field == field)
    });
    nullable.retain(|key| !unknown.contains(key));
    (out, nullable)
}

fn resolve_field_aliases(
    out: &mut Vec<(String, String, String)>,
    unknown: &mut Vec<(String, String)>,
    aliases: &[(String, String, String, String, bool)],
    nullable: &mut BTreeSet<FnPtrFieldKey>,
) {
    if aliases.is_empty() {
        return;
    }
    for _ in 0..aliases.len().saturating_add(1) {
        let mut changed = false;
        for (dest_path, dest_field, src_path, src_field, narrowed) in aliases {
            if unknown
                .iter()
                .any(|(path, field)| path == dest_path && field == dest_field)
            {
                continue;
            }
            if unknown
                .iter()
                .any(|(path, field)| path == src_path && field == src_field)
            {
                push_unknown(unknown, dest_path, dest_field);
                changed = true;
                continue;
            }
            if !*narrowed && nullable.contains(&(src_path.clone(), src_field.clone())) {
                changed |= nullable.insert((dest_path.clone(), dest_field.clone()));
            }
            let src_funs: Vec<String> = out
                .iter()
                .filter(|(path, field, _)| path == src_path && field == src_field)
                .map(|(_, _, fun)| fun.clone())
                .collect();
            for fun_path in src_funs {
                let before = out.len();
                push_family_row(out, dest_path, dest_field, &fun_path);
                changed |= out.len() != before;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Install a program-wide family on this artefact so
/// `fnptr_struct_field_target` sees constructor call sites that live in
/// another crate (`FunctionDesc.pycall`).
pub(crate) fn seed_fnptr_field_families(llbc: &Llbc, rows: Vec<(String, String, String)>) {
    let _ = llbc_derived(llbc).fnptr_field_families.set(rows);
}

pub(crate) fn publish_fnptr_field_families_across(
    llbcs: &[&Llbc],
) -> Vec<(String, String, String)> {
    let mut inputs = FnPtrFamilyInputs::default();
    for llbc in llbcs {
        inputs.merge(collect_fnptr_family_inputs(llbc));
    }
    let rows = resolve_fnptr_field_families(&inputs);
    for llbc in llbcs {
        seed_fnptr_field_families(llbc, rows.clone());
    }
    rows
}

fn push_unknown(unknown: &mut Vec<(String, String)>, struct_path: &str, field: &str) {
    let key = (struct_path.to_string(), field.to_string());
    if !unknown.contains(&key) {
        unknown.push(key);
    }
}

fn push_family_row(
    out: &mut Vec<(String, String, String)>,
    struct_path: &str,
    field: &str,
    fun_path: &str,
) {
    if fun_path.is_empty() {
        return;
    }
    let row = (
        struct_path.to_string(),
        field.to_string(),
        fun_path.to_string(),
    );
    if !out.contains(&row) {
        out.push(row);
    }
}

fn fun_decl_callpath(llbc: &Llbc, id: u64) -> Option<String> {
    let fd = llbc.fn_by_id(id)?;
    let key = registered_path_for_fun_decl(llbc, fd).canonical_key();
    if key.is_empty() { None } else { Some(key) }
}

fn fun_decl_callpath_cached(
    llbc: &Llbc,
    id: u64,
    cache: &mut std::collections::HashMap<u64, Option<String>>,
) -> Option<String> {
    if let Some(cached) = cache.get(&id) {
        return cached.clone();
    }
    let val = fun_decl_callpath(llbc, id);
    cache.insert(id, val.clone());
    val
}

/// Record every call of a path: a `CallFunc::Regular` FunDecl, and a
/// `CallFunc::Dynamic` whose callee operand closes to FunDecls
/// (`FnPtrStoreCx`). An unresolvable fn-pointer Dynamic call may target
/// any FunDecl used as a value (`operand_fundef`).
fn collect_path_call_args(
    llbc: &Llbc,
    inputs: &mut FnPtrFamilyInputs,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
    env_ctors: &ClosureEnvCtors,
) {
    for fd in llbc.iter_fun_decls() {
        if !fd.has_unstructured_body() {
            continue;
        }
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        let assigns = collect_local_assigns(llbc, &body);
        let arg_count = body.locals.arg_count;
        let fun_id = fd.def_id;
        let forward_blocks = forward_reachable_mask(llbc, &body);
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(_, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                for fun in rvalue_fundefs(llbc, rvalue) {
                    record_fn_def_as_value(llbc, inputs, fun, callpaths);
                }
            }
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            if let CallFunc::Dynamic(op, _) = &call.func
                && let Some(fun) = operand_fundef(llbc, op)
            {
                record_fn_def_as_value(llbc, inputs, fun, callpaths);
            }
            for arg in &call.args {
                if let Some(fun) = operand_fundef(llbc, arg) {
                    record_fn_def_as_value(llbc, inputs, fun, callpaths);
                }
            }
            let callee_ids: Vec<u64> = match &call.func {
                CallFunc::Regular(reg) => match &reg.kind {
                    CallKind::Fun(FunId::Regular { id }) => vec![*id],
                    _ => Vec::new(),
                },
                CallFunc::Dynamic(op, _) => {
                    match operand_store_source(
                        llbc,
                        fun_id,
                        arg_count,
                        &assigns,
                        op,
                        Arc::clone(&body),
                        env_ctors,
                    ) {
                        StoreSource::Sources(sources)
                            if sources.params.is_empty() && sources.fields.is_empty() =>
                        {
                            sources.funs.into_iter().collect()
                        }
                        _ => {
                            if operand_is_fnptr(llbc, op) {
                                inputs.unresolved_fnptr_dynamic = true;
                            }
                            Vec::new()
                        }
                    }
                }
                _ => Vec::new(),
            };
            for callee_id in callee_ids {
                record_path_call_args(
                    llbc,
                    inputs,
                    fun_id,
                    callee_id,
                    &call.args,
                    arg_count,
                    &assigns,
                    Arc::clone(&body),
                    callpaths,
                    env_ctors,
                );
            }
        }
    }
}

fn record_fn_def_as_value(
    llbc: &Llbc,
    inputs: &mut FnPtrFamilyInputs,
    fun_id: u64,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) {
    if let Some(path) = fun_decl_callpath_cached(llbc, fun_id, callpaths) {
        inputs.fn_defs_as_values.insert(path);
    }
}

fn record_path_call_args(
    llbc: &Llbc,
    inputs: &mut FnPtrFamilyInputs,
    caller_id: u64,
    callee_id: u64,
    args: &[Operand],
    arg_count: u64,
    assigns: &LocalAssigns<'_>,
    body: Arc<Unstructured>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
    env_ctors: &ClosureEnvCtors,
) {
    let Some(callee_path) = fun_decl_callpath_cached(llbc, callee_id, callpaths) else {
        return;
    };
    let args = args
        .iter()
        .map(|operand| {
            path_arg_from(
                llbc,
                operand_store_source(
                    llbc,
                    caller_id,
                    arg_count,
                    assigns,
                    operand,
                    Arc::clone(&body),
                    env_ctors,
                ),
                callpaths,
            )
        })
        .collect();
    inputs.call_args.entry(callee_path).or_default().push(args);
}

fn operand_store_source(
    llbc: &Llbc,
    fun_id: u64,
    arg_count: u64,
    assigns: &LocalAssigns<'_>,
    operand: &Operand,
    body: Arc<Unstructured>,
    env_ctors: &ClosureEnvCtors,
) -> StoreSource {
    FnPtrStoreCx::new(llbc, u64::MAX, "")
        .with_body(body)
        .with_env_ctors(env_ctors)
        .of_operand(fun_id, arg_count, assigns, operand)
}

fn operand_is_fnptr(llbc: &Llbc, operand: &Operand) -> bool {
    let ty = operand_tyref(operand)
        .cloned()
        .or_else(|| const_operand_tyref(operand, llbc));
    ty.is_some_and(|ty| tyref_is_fnptr(&ty, llbc))
}

fn path_arg_from(
    llbc: &Llbc,
    source: StoreSource,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) -> PathArg {
    match source {
        StoreSource::Unknown => PathArg::Unknown,
        StoreSource::ClosedCopy => PathArg::ClosedCopy,
        StoreSource::Sources(sources) => {
            match (
                funs_to_paths(llbc, sources.funs, callpaths),
                params_to_paths(llbc, sources.params, callpaths),
            ) {
                (None, _) | (_, None) => PathArg::Unknown,
                (Some(funs), Some(params)) => {
                    let path_sources = PathSources {
                        can_be_none: sources.can_be_none,
                        funs,
                        params,
                        fields: sources.fields,
                    };
                    PathArg::Sources(path_sources)
                }
            }
        }
    }
}

fn funs_to_paths(
    llbc: &Llbc,
    funs: std::collections::BTreeSet<u64>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) -> Option<std::collections::BTreeSet<String>> {
    let mut paths = std::collections::BTreeSet::new();
    for id in funs {
        paths.insert(fun_decl_callpath_cached(llbc, id, callpaths)?);
    }
    Some(paths)
}

fn params_to_paths(
    llbc: &Llbc,
    params: BTreeSet<FnPtrSource<(u64, usize)>>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) -> Option<BTreeSet<FnPtrSource<(String, usize)>>> {
    let mut paths = std::collections::BTreeSet::new();
    for FnPtrSource {
        key: (fun_id, arg_local),
        narrowed,
    } in params
    {
        let path = fun_decl_callpath_cached(llbc, fun_id, callpaths)?;
        paths.insert(FnPtrSource {
            key: (path, arg_local - 1),
            narrowed,
        });
    }
    Some(paths)
}

/// One value per `(fn_path, arg_pos)`, starting at `ClosedCopy` (bottom)
/// and generalized by `merge_path_arg` until the worklist is empty.
///
/// `RPythonAnnotator.complete` / `addpendingblock` reflow a block after
/// `mergeinputargs` unions the new cells with `unionof`; a cycle
/// contributes only what enters it from outside.
fn resolve_path_arg_fixpoint(
    inputs: &FnPtrFamilyInputs,
    stores: &[FieldStore],
) -> std::collections::HashMap<(String, usize), PathArg> {
    let nodes = path_arg_nodes(inputs, stores);
    let dependents = path_arg_dependents(inputs, &nodes);
    let mut values = std::collections::HashMap::new();
    let mut work: std::collections::VecDeque<(String, usize)> = std::collections::VecDeque::new();
    let mut queued = std::collections::HashSet::new();
    for node in &nodes {
        values.insert(node.clone(), PathArg::ClosedCopy);
        queued.insert(node.clone());
        work.push_back(node.clone());
    }
    while let Some(node) = work.pop_front() {
        queued.remove(&node);
        let computed = eval_path_arg(inputs, &values, &node.0, node.1);
        let old = path_arg_value(&values, &node.0, node.1);
        let joined = merge_path_arg(old.clone(), computed);
        if joined == old {
            continue;
        }
        values.insert(node.clone(), joined);
        let Some(succ) = dependents.get(&node) else {
            continue;
        };
        for next in succ {
            if queued.insert(next.clone()) {
                work.push_back(next.clone());
            }
        }
    }
    values
}

fn path_arg_nodes(inputs: &FnPtrFamilyInputs, stores: &[FieldStore]) -> Vec<(String, usize)> {
    let mut seen = std::collections::BTreeSet::new();
    let mut work = std::collections::VecDeque::new();
    for store in stores {
        if let FieldStore::Param {
            fn_path, arg_pos, ..
        } = store
        {
            let key = (fn_path.clone(), *arg_pos);
            if seen.insert(key.clone()) {
                work.push_back(key);
            }
        }
    }
    while let Some((fn_path, arg_pos)) = work.pop_front() {
        let Some(sites) = inputs.call_args.get(&fn_path) else {
            continue;
        };
        for args in sites {
            let params = match args.get(arg_pos) {
                Some(PathArg::Sources(sources)) => &sources.params,
                _ => continue,
            };
            for FnPtrSource { key: pred, .. } in params {
                if seen.insert(pred.clone()) {
                    work.push_back(pred.clone());
                }
            }
        }
    }
    seen.into_iter().collect()
}

fn path_arg_dependents(
    inputs: &FnPtrFamilyInputs,
    nodes: &[(String, usize)],
) -> std::collections::HashMap<(String, usize), Vec<(String, usize)>> {
    let node_set: std::collections::HashSet<&(String, usize)> = nodes.iter().collect();
    let mut dependents: std::collections::HashMap<
        (String, usize),
        std::collections::BTreeSet<(String, usize)>,
    > = std::collections::HashMap::new();
    for node @ (callee, arg_pos) in nodes {
        let Some(sites) = inputs.call_args.get(callee) else {
            continue;
        };
        for args in sites {
            let params = match args.get(*arg_pos) {
                Some(PathArg::Sources(sources)) => &sources.params,
                _ => continue,
            };
            for FnPtrSource { key: pred, .. } in params {
                if node_set.contains(pred) {
                    dependents
                        .entry(pred.clone())
                        .or_default()
                        .insert(node.clone());
                }
            }
        }
    }
    dependents
        .into_iter()
        .map(|(pred, succs)| (pred, succs.into_iter().collect()))
        .collect()
}

fn path_arg_value(
    values: &std::collections::HashMap<(String, usize), PathArg>,
    fn_path: &str,
    arg_pos: usize,
) -> PathArg {
    values
        .get(&(fn_path.to_string(), arg_pos))
        .cloned()
        .unwrap_or(PathArg::ClosedCopy)
}

fn eval_path_arg(
    inputs: &FnPtrFamilyInputs,
    values: &std::collections::HashMap<(String, usize), PathArg>,
    fn_path: &str,
    arg_pos: usize,
) -> PathArg {
    // An unresolvable fn-pointer Dynamic call may target any FunDecl
    // used as a value. `Bookkeeper.consider_call_site` sees that
    // `SomePBC` and unions unknown arguments; a smaller closed set is
    // unsound.
    if inputs.unresolved_fnptr_dynamic && inputs.fn_defs_as_values.contains(fn_path) {
        return PathArg::Unknown;
    }
    let Some(sites) = inputs.call_args.get(fn_path) else {
        return PathArg::Unknown;
    };
    if sites.is_empty() {
        return PathArg::Unknown;
    }
    let mut acc: Option<PathArg> = None;
    for args in sites {
        let next = match args.get(arg_pos) {
            None => PathArg::Unknown,
            Some(PathArg::Unknown) => PathArg::Unknown,
            Some(PathArg::ClosedCopy) => PathArg::ClosedCopy,
            Some(PathArg::Sources(sources)) => {
                let closed = PathArg::Sources(PathSources {
                    can_be_none: sources.can_be_none,
                    funs: sources.funs.clone(),
                    params: BTreeSet::new(),
                    fields: sources.fields.clone(),
                });
                if sources.params.is_empty() {
                    closed
                } else {
                    merge_path_arg(closed, join_param_nodes(values, &sources.params))
                }
            }
        };
        acc = Some(match acc {
            None => next,
            Some(prev) => merge_path_arg(prev, next),
        });
        if matches!(acc, Some(PathArg::Unknown)) {
            return PathArg::Unknown;
        }
    }
    acc.unwrap_or(PathArg::Unknown)
}

fn join_param_nodes(
    values: &std::collections::HashMap<(String, usize), PathArg>,
    params: &BTreeSet<FnPtrSource<(String, usize)>>,
) -> PathArg {
    let mut acc: Option<PathArg> = None;
    for FnPtrSource {
        key: (fn_path, arg_pos),
        narrowed,
    } in params
    {
        let mut next = path_arg_value(values, fn_path, *arg_pos);
        if *narrowed && let PathArg::Sources(sources) = &mut next {
            sources.can_be_none = false;
            sources.fields = std::mem::take(&mut sources.fields)
                .into_iter()
                .map(FnPtrSource::nonnoneify)
                .collect();
        }
        acc = Some(match acc {
            None => next,
            Some(prev) => merge_path_arg(prev, next),
        });
        if matches!(acc, Some(PathArg::Unknown)) {
            return PathArg::Unknown;
        }
    }
    acc.unwrap_or(PathArg::Unknown)
}

fn merge_path_arg(left: PathArg, right: PathArg) -> PathArg {
    match (left, right) {
        (PathArg::Unknown, _) | (_, PathArg::Unknown) => PathArg::Unknown,
        (PathArg::ClosedCopy, other) | (other, PathArg::ClosedCopy) => other,
        (PathArg::Sources(mut left), PathArg::Sources(right)) => {
            left.can_be_none |= right.can_be_none;
            left.funs.extend(right.funs);
            left.params.extend(right.params);
            left.fields.extend(right.fields);
            PathArg::Sources(left)
        }
    }
}

fn fnptr_struct_tables(
    llbc: &Llbc,
) -> std::collections::HashMap<u64, (String, Vec<Option<String>>)> {
    let mut tables = std::collections::HashMap::new();
    for td in llbc.iter_type_decls() {
        let TypeDeclKind::Struct(fields) = &td.kind else {
            continue;
        };
        let field_slots: Vec<Option<String>> = fields
            .iter()
            .enumerate()
            .map(|(idx, field)| {
                let name = field
                    .name
                    .clone()
                    .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(idx));
                tyref_is_fnptr(&field.ty, llbc).then_some(name)
            })
            .collect();
        if field_slots.iter().all(Option::is_none) {
            continue;
        }
        tables.insert(td.def_id, (fnptr_field_family_struct_key(td), field_slots));
    }
    tables
}

fn enroll_fnptr_field_stores(
    llbc: &Llbc,
    fun_id: u64,
    body: Arc<Unstructured>,
    structs: &std::collections::HashMap<u64, (String, Vec<Option<String>>)>,
    env_ctors: &ClosureEnvCtors,
    stores: &mut Vec<FieldStore>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) {
    let assigns = collect_local_assigns(llbc, &body);
    let arg_count = body.locals.arg_count;
    let forward_blocks = forward_reachable_mask(llbc, &body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if let Rvalue::Aggregate(kind, operands) = rvalue
                && let Some(struct_id) = aggregate_struct_decl_id(llbc, kind)
            {
                if let Some((struct_path, field_slots)) = structs.get(&struct_id) {
                    for (slot, operand) in field_slots.iter().zip(operands.iter()) {
                        let Some(field) = slot.as_deref() else {
                            continue;
                        };
                        let source = FnPtrStoreCx::new(llbc, struct_id, field)
                            .with_body(Arc::clone(&body))
                            .with_env_ctors(env_ctors)
                            .of_operand(fun_id, arg_count, &assigns, operand);
                        record_fnptr_store(llbc, struct_path, field, source, stores, callpaths);
                    }
                } else if let Some(td) = llbc.type_by_id(struct_id)
                    && matches!(td.kind, TypeDeclKind::Opaque)
                {
                    // Foreign Struct: layout lives on the defining artefact
                    // (`apply_published_structs`). Enroll by field index;
                    // `named_stores_from_inputs` fills the name.
                    let struct_path = fnptr_field_family_struct_key(td);
                    for (field_idx, operand) in operands.iter().enumerate() {
                        let placeholder =
                            majit_charon_reader::ullbc::positional_field_name(field_idx);
                        let source = FnPtrStoreCx::new(llbc, struct_id, &placeholder)
                            .with_body(Arc::clone(&body))
                            .with_env_ctors(env_ctors)
                            .of_operand(fun_id, arg_count, &assigns, operand);
                        record_indexed_store(
                            llbc,
                            &struct_path,
                            field_idx,
                            source,
                            stores,
                            callpaths,
                        );
                    }
                }
            }
            if let Some((struct_id, struct_path, field)) = fnptr_field_slot(llbc, place)
                && let Some((_, field_slots)) = structs.get(&struct_id)
                && field_slots
                    .iter()
                    .any(|slot| slot.as_deref() == Some(field.as_str()))
            {
                let source = FnPtrStoreCx::new(llbc, struct_id, &field)
                    .with_body(Arc::clone(&body))
                    .with_env_ctors(env_ctors)
                    .of_rvalue(fun_id, arg_count, &assigns, rvalue);
                record_fnptr_store(llbc, &struct_path, &field, source, stores, callpaths);
            } else if let Some((struct_id, struct_path, field_idx)) =
                opaque_fnptr_field_index(llbc, place)
            {
                let placeholder = majit_charon_reader::ullbc::positional_field_name(field_idx);
                let source = FnPtrStoreCx::new(llbc, struct_id, &placeholder)
                    .with_body(Arc::clone(&body))
                    .with_env_ctors(env_ctors)
                    .of_rvalue(fun_id, arg_count, &assigns, rvalue);
                record_indexed_store(llbc, &struct_path, field_idx, source, stores, callpaths);
            }
        }
    }
}

fn record_indexed_store(
    llbc: &Llbc,
    struct_path: &str,
    field_idx: usize,
    source: StoreSource,
    stores: &mut Vec<FieldStore>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) {
    let mut push = |kind: OpaqueSlotKind| {
        stores.push(FieldStore::OpaqueSlot {
            struct_path: struct_path.to_string(),
            field_idx,
            kind,
        })
    };
    match source {
        StoreSource::ClosedCopy => {}
        StoreSource::Unknown => push(OpaqueSlotKind::Unknown),
        StoreSource::Sources(sources) => {
            if sources.can_be_none {
                push(OpaqueSlotKind::Absent);
            }
            match funs_to_paths(llbc, sources.funs, callpaths) {
                None => push(OpaqueSlotKind::Unknown),
                Some(paths) => {
                    for fun_path in paths {
                        push(OpaqueSlotKind::Fun { fun_path });
                    }
                }
            }
            match params_to_paths(llbc, sources.params, callpaths) {
                None => push(OpaqueSlotKind::Unknown),
                Some(paths) => {
                    for FnPtrSource {
                        key: (fn_path, arg_pos),
                        narrowed,
                    } in paths
                    {
                        push(OpaqueSlotKind::Param {
                            fn_path,
                            arg_pos,
                            narrowed,
                        });
                    }
                }
            }
            for FnPtrSource {
                key: (src_struct_path, src_field),
                narrowed,
            } in sources.fields
            {
                push(OpaqueSlotKind::Alias {
                    src_struct_path,
                    src_field,
                    narrowed,
                });
            }
        }
    }
}

fn record_fnptr_store(
    llbc: &Llbc,
    struct_path: &str,
    field: &str,
    source: StoreSource,
    stores: &mut Vec<FieldStore>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) {
    match source {
        StoreSource::ClosedCopy => {}
        StoreSource::Unknown => stores.push(FieldStore::Unknown {
            struct_path: struct_path.to_string(),
            field: field.to_string(),
        }),
        StoreSource::Sources(sources) => {
            if sources.can_be_none {
                stores.push(FieldStore::Absent {
                    struct_path: struct_path.to_owned(),
                    field: field.to_owned(),
                });
            }
            record_fun_stores(llbc, struct_path, field, sources.funs, stores, callpaths);
            record_param_stores(llbc, struct_path, field, sources.params, stores, callpaths);
            for FnPtrSource {
                key: (src_struct_path, src_field),
                narrowed,
            } in sources.fields
            {
                stores.push(FieldStore::Alias {
                    struct_path: struct_path.to_string(),
                    field: field.to_string(),
                    src_struct_path,
                    src_field,
                    narrowed,
                });
            }
        }
    }
}

fn record_fun_stores(
    llbc: &Llbc,
    struct_path: &str,
    field: &str,
    funs: BTreeSet<u64>,
    stores: &mut Vec<FieldStore>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) {
    match funs_to_paths(llbc, funs, callpaths) {
        None => stores.push(FieldStore::Unknown {
            struct_path: struct_path.to_string(),
            field: field.to_string(),
        }),
        Some(paths) => {
            for fun_path in paths {
                stores.push(FieldStore::Fun {
                    struct_path: struct_path.to_string(),
                    field: field.to_string(),
                    fun_path,
                });
            }
        }
    }
}

fn record_param_stores(
    llbc: &Llbc,
    struct_path: &str,
    field: &str,
    params: BTreeSet<FnPtrSource<(u64, usize)>>,
    stores: &mut Vec<FieldStore>,
    callpaths: &mut std::collections::HashMap<u64, Option<String>>,
) {
    match params_to_paths(llbc, params, callpaths) {
        None => stores.push(FieldStore::Unknown {
            struct_path: struct_path.to_string(),
            field: field.to_string(),
        }),
        Some(paths) => {
            for FnPtrSource {
                key: (fn_path, arg_pos),
                narrowed,
            } in paths
            {
                stores.push(FieldStore::Param {
                    struct_path: struct_path.to_string(),
                    field: field.to_string(),
                    fn_path,
                    arg_pos,
                    narrowed,
                });
            }
        }
    }
}

/// What a store into a FnPtr field contributes to the call family.
///
/// `ClosedCopy` is a read of the same `(struct, field)` (`from_access`-style
/// `x.f` stored into `y.f` of the same type): it adds no new target.
/// `Sources.fields` is a read of another struct's FnPtr field: resolve
/// unions that field's FunDecls (`FunctionReprBase.call` /
/// `s_pbc.descriptions`). `Sources.params` is a constructor argument;
/// `resolve_fnptr_field_families` unions call sites of that FunDecl
/// path (`FunctionDesc.pycall`). `Unknown` is any other non-FunDecl
/// (a parameter whose call sites do not close, a call, a non-FnPtr
/// place). An unknown store means the annotated set is not closed
/// (`graphanalyze.py` `graphs is None`).
#[derive(Clone, Debug, Default)]
struct StoreSources {
    can_be_none: bool,
    funs: BTreeSet<u64>,
    params: BTreeSet<FnPtrSource<(u64, usize)>>,
    fields: BTreeSet<FnPtrSource<FnPtrFieldKey>>,
}

impl StoreSources {
    fn absent() -> Self {
        Self {
            can_be_none: true,
            ..Self::default()
        }
    }

    fn fun(id: u64) -> Self {
        let mut sources = Self::default();
        sources.funs.insert(id);
        sources
    }

    fn param(fun_id: u64, arg_local: usize) -> Self {
        let mut sources = Self::default();
        sources
            .params
            .insert(FnPtrSource::whole((fun_id, arg_local)));
        sources
    }

    fn field(src_struct_path: String, src_field: String) -> Self {
        let mut sources = Self::default();
        sources
            .fields
            .insert(FnPtrSource::whole((src_struct_path, src_field)));
        sources
    }
}

enum StoreSource {
    Sources(StoreSources),
    ClosedCopy,
    Unknown,
}

impl StoreSource {
    fn nonnoneify(self) -> Self {
        let Self::Sources(mut sources) = self else {
            return self;
        };
        sources.can_be_none = false;
        sources.params = sources
            .params
            .into_iter()
            .map(FnPtrSource::nonnoneify)
            .collect();
        sources.fields = sources
            .fields
            .into_iter()
            .map(FnPtrSource::nonnoneify)
            .collect();
        Self::Sources(sources)
    }
}

fn merge_store_source(left: StoreSource, right: StoreSource) -> StoreSource {
    match (left, right) {
        (StoreSource::Unknown, _) | (_, StoreSource::Unknown) => StoreSource::Unknown,
        (StoreSource::ClosedCopy, other) | (other, StoreSource::ClosedCopy) => other,
        (StoreSource::Sources(mut left), StoreSource::Sources(right)) => {
            left.can_be_none |= right.can_be_none;
            left.funs.extend(right.funs);
            left.params.extend(right.params);
            left.fields.extend(right.fields);
            StoreSource::Sources(left)
        }
    }
}

/// Resolve a store operand to FunDecls or constructor parameters.
/// Visiting is `(fun_id, local)`. Call-site union is
/// `resolve_fnptr_field_families` (`FunctionDesc.pycall`).
struct FnPtrStoreCx<'a> {
    llbc: &'a Llbc,
    body: Option<Arc<Unstructured>>,
    dest_struct: u64,
    dest_field: &'a str,
    visiting: Vec<(u64, usize)>,
    env_ctors: Option<&'a ClosureEnvCtors>,
}

impl<'a> FnPtrStoreCx<'a> {
    fn new(llbc: &'a Llbc, dest_struct: u64, dest_field: &'a str) -> Self {
        Self {
            llbc,
            body: None,
            dest_struct,
            dest_field,
            visiting: Vec::new(),
            env_ctors: None,
        }
    }

    fn with_body(mut self, body: Arc<Unstructured>) -> Self {
        self.body = Some(body);
        self
    }

    fn with_env_ctors(mut self, env_ctors: &'a ClosureEnvCtors) -> Self {
        self.env_ctors = Some(env_ctors);
        self
    }

    fn of_rvalue(
        &mut self,
        fun_id: u64,
        arg_count: u64,
        assigns: &LocalAssigns<'_>,
        rvalue: &Rvalue,
    ) -> StoreSource {
        match rvalue {
            Rvalue::Aggregate(kind, operands) => {
                self.of_option_aggregate(fun_id, arg_count, assigns, kind, operands)
            }
            // A closure env captures `&fn` / `*const fn` of the loaded
            // pointer (`FunctionDesc` of that PBC). `step_fnptr_origin`
            // already peels the same Ref / RawPtr.
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.of_operand(fun_id, arg_count, assigns, &Operand::Copy(place.clone()))
            }
            other => {
                let Some(operand) = rvalue_use_operand(other) else {
                    return StoreSource::Unknown;
                };
                self.of_operand(fun_id, arg_count, assigns, operand)
            }
        }
    }

    fn of_option_aggregate(
        &mut self,
        fun_id: u64,
        arg_count: u64,
        assigns: &LocalAssigns<'_>,
        kind: &serde_json::Value,
        operands: &[Operand],
    ) -> StoreSource {
        let Some(variant) = aggregate_option_variant(self.llbc, kind) else {
            return StoreSource::Unknown;
        };
        match variant {
            0 => StoreSource::Sources(StoreSources::absent()),
            1 => match operands.first() {
                Some(op) => self.of_operand(fun_id, arg_count, assigns, op).nonnoneify(),
                None => StoreSource::Unknown,
            },
            _ => StoreSource::Unknown,
        }
    }

    fn of_operand(
        &mut self,
        fun_id: u64,
        arg_count: u64,
        assigns: &LocalAssigns<'_>,
        operand: &Operand,
    ) -> StoreSource {
        let mut cur = operand.clone();
        for _ in 0..16 {
            if let Some(fun) = operand_fundef(self.llbc, &cur) {
                return StoreSource::Sources(StoreSources::fun(fun));
            }
            if let Some(src) = self.of_option_const(&cur) {
                return src;
            }
            let Some(place) = operand_place(&cur) else {
                return StoreSource::Unknown;
            };
            let option = peel_option_payload_projections(self.llbc, place);
            if !std::ptr::eq(option, place) {
                return self
                    .of_operand(
                        fun_id,
                        arg_count,
                        assigns,
                        &operand_with_place(&cur, option.clone()),
                    )
                    .nonnoneify();
            }
            if let Some((struct_id, src_struct_path, field)) = fnptr_field_slot(self.llbc, place) {
                if struct_id == self.dest_struct && field == self.dest_field {
                    return StoreSource::ClosedCopy;
                }
                if !fnptr_field_is_capture_slot(self.llbc, place) {
                    return StoreSource::Sources(StoreSources::field(src_struct_path, field));
                }
                // Tuple / closure-env capture: follow Use, Option unwrap,
                // and the aggregate operand to the source field
                // (`FunctionReprBase.call` `s_pbc.descriptions`). A walk
                // that cannot continue keeps the capture alias so
                // `resolve_field_aliases` can copy a family published on
                // this slot in another function.
                if let Some(body) = self.body.as_deref()
                    && let Some(next) = step_fnptr_origin(self.llbc, body, &cur)
                {
                    cur = next;
                    continue;
                }
                // Closure-body read of an env capture: the Aggregate that
                // filled the cell lives in the enclosing function.
                // `FlowContext.init_closure` / `LOAD_DEREF` push
                // `const(cell.cell_contents)`; `FunctionDesc.pycall` /
                // `Bookkeeper.consider_call_site` union that value over
                // the enclosing call sites.
                if let Some(src) = self.of_enclosing_capture(fun_id, place) {
                    return src;
                }
                return StoreSource::Sources(StoreSources::field(src_struct_path, field));
            }
            if let PlaceKind::Local(index) = place.kind {
                return self.of_local(fun_id, arg_count, assigns, index as usize);
            }
            let Some(body) = self.body.as_deref() else {
                return StoreSource::Unknown;
            };
            match step_fnptr_origin(self.llbc, body, &cur) {
                Some(next) => cur = next,
                None => return StoreSource::Unknown,
            }
        }
        StoreSource::Unknown
    }

    /// `Option::None` is `can_be_None`; it adds no FunDecl. `Option::Some`
    /// of an `FnDef` is that FunDecl.
    fn of_option_const(&self, operand: &Operand) -> Option<StoreSource> {
        let Operand::Const(value) = operand else {
            return None;
        };
        let ty_val = self.llbc.const_expr_ty(value)?;
        let mut unwrapped = ty_val;
        for _ in 0..24 {
            if let Some(id) = unwrapped
                .get("Deduplicated")
                .and_then(serde_json::Value::as_u64)
            {
                unwrapped = self.llbc.dedup_body(id)?;
                continue;
            }
            if let Some(pair) = unwrapped.get("Value").and_then(serde_json::Value::as_array)
                && pair.len() == 2
            {
                unwrapped = &pair[1];
                continue;
            }
            break;
        }
        if unwrapped.get("Adt").is_none() {
            return None;
        }
        let ty: TyRef = serde_json::from_value(ty_val.clone()).ok()?;
        if !crate::front::result_exc::tyref_is_option(&ty, self.llbc) {
            return None;
        }
        let mut kind = self.llbc.const_expr_kind(value)?;
        for _ in 0..4 {
            let Some(obj) = kind.as_object() else {
                break;
            };
            if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
                kind = self.llbc.const_expr_kind(arr.first()?)?;
                continue;
            }
            if let Some(arr) = obj.get("Ptr").and_then(serde_json::Value::as_array) {
                kind = self.llbc.const_expr_kind(arr.get(1)?)?;
                continue;
            }
            break;
        }
        let adt = kind.get("Adt")?.as_array()?;
        let variant_idx = adt.first()?.as_u64()?;
        match variant_idx {
            0 => Some(StoreSource::Sources(StoreSources::absent())),
            1 => {
                let payload = adt.get(1)?;
                if let Some(id) = const_fn_def_regular_id(self.llbc, payload) {
                    return Some(StoreSource::Sources(StoreSources::fun(id)));
                }
                if let Some(id) = payload
                    .get("FnDef")
                    .and_then(|v| v.get("kind"))
                    .and_then(|v| v.get("Fun"))
                    .and_then(serde_json::Value::as_u64)
                {
                    return Some(StoreSource::Sources(StoreSources::fun(id)));
                }
                Some(StoreSource::Unknown)
            }
            _ => Some(StoreSource::Unknown),
        }
    }

    fn of_local(
        &mut self,
        fun_id: u64,
        arg_count: u64,
        assigns: &LocalAssigns<'_>,
        index: usize,
    ) -> StoreSource {
        let key = (fun_id, index);
        if self.visiting.contains(&key) {
            return StoreSource::ClosedCopy;
        }
        if assigns.opaque.get(index).copied().unwrap_or(true) {
            self.visiting.push(key);
            let src = self.of_defining_option_wrap(fun_id, arg_count, assigns, index);
            self.visiting.pop();
            if let Some(src) = src {
                return src;
            }
            return StoreSource::Unknown;
        }
        let Some(rvalues) = assigns.rvalues.get(index) else {
            return StoreSource::Unknown;
        };
        // Incoming parameter value reaches a use on the path that does
        // not reassign it (`annrpython.py RPythonAnnotator.mergeinputargs`
        // unions every value that reaches the variable).
        let incoming =
            (index >= 1 && (index as u64) <= arg_count).then(|| self.of_parameter(fun_id, index));
        if rvalues.is_empty() {
            return incoming.unwrap_or(StoreSource::Unknown);
        }
        self.visiting.push(key);
        let mut acc = incoming;
        for rvalue in rvalues {
            let next = self.of_rvalue(fun_id, arg_count, assigns, rvalue);
            acc = Some(match acc {
                None => next,
                Some(prev) => merge_store_source(prev, next),
            });
            if matches!(acc, Some(StoreSource::Unknown)) {
                self.visiting.pop();
                return StoreSource::Unknown;
            }
        }
        self.visiting.pop();
        acc.unwrap_or(StoreSource::Unknown)
    }

    fn of_parameter(&mut self, fun_id: u64, arg_local: usize) -> StoreSource {
        StoreSource::Sources(StoreSources::param(fun_id, arg_local))
    }

    /// `Option::Some(payload)` as a Regular call: dest is `Option<fn-ptr>`,
    /// the single argument is the payload. Transparent wrap, not a name
    /// of the callee. A function with a body contributes its own return
    /// (`description.py` `FunctionDesc.pycall`).
    fn of_defining_option_wrap(
        &mut self,
        fun_id: u64,
        arg_count: u64,
        assigns: &LocalAssigns<'_>,
        index: usize,
    ) -> Option<StoreSource> {
        let body = Arc::clone(self.body.as_ref()?);
        let call = defining_call_ref(self.llbc, &body, index)?;
        if !crate::front::result_exc::tyref_is_option(&call.dest.ty, self.llbc) {
            return None;
        }
        let payload = crate::front::result_exc::tyref_option_payload(&call.dest.ty, self.llbc)?;
        if !tyref_is_fnptr(&payload, self.llbc) {
            return None;
        }
        let CallFunc::Regular(reg) = &call.func else {
            return Some(StoreSource::Unknown);
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Some(StoreSource::Unknown);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Some(StoreSource::Unknown);
        };
        // The constructor's result is the `Option` destination, and the
        // only one-field `Option` variant is `Some(payload)`.
        if fd.is_adt_constructor() {
            let [arg] = call.args.as_slice() else {
                return Some(StoreSource::Unknown);
            };
            return Some(
                self.of_operand(fun_id, arg_count, assigns, arg)
                    .nonnoneify(),
            );
        }
        if fd.has_unstructured_body() {
            return Some(self.of_fun_return(*id));
        }
        Some(StoreSource::Unknown)
    }

    fn of_fun_return(&mut self, callee_id: u64) -> StoreSource {
        let Some(fd) = self.llbc.fn_by_id(callee_id) else {
            return StoreSource::Unknown;
        };
        let Some(body) = fd.unstructured_transient() else {
            return StoreSource::Unknown;
        };
        let assigns = collect_local_assigns(self.llbc, &body);
        let arg_count = body.locals.arg_count;
        let saved = self.body.clone();
        self.body = Some(Arc::clone(&body));
        let src = self.of_local(callee_id, arg_count, &assigns, 0);
        self.body = saved;
        src
    }

    /// Capture slot with no Aggregate in this body: resolve the enclosing
    /// env ctor operand (`FlowContext.init_closure` cell, then
    /// `FunctionDesc.pycall`).
    fn of_enclosing_capture(&mut self, current_fun_id: u64, place: &Place) -> Option<StoreSource> {
        let (struct_id, _, _) = fnptr_field_slot(self.llbc, place)?;
        let td = self.llbc.type_by_id(struct_id)?;
        if !matches!(&td.src, TypeDeclSrc::Closure(_)) {
            return None;
        }
        let field_idx = capture_slot_field_index(self.llbc, place)?;
        let ctors = self.env_ctors?;
        let sites = ctors.get(&struct_id)?;
        let jobs: Vec<(u64, Operand)> = sites
            .iter()
            .filter(|(fun_id, _)| *fun_id != current_fun_id)
            .filter_map(|(fun_id, ops)| ops.get(field_idx).cloned().map(|op| (*fun_id, op)))
            .collect();
        if jobs.is_empty() {
            return None;
        }
        let mut acc: Option<StoreSource> = None;
        for (fun_id, operand) in jobs {
            let Some(fd) = self.llbc.fn_by_id(fun_id) else {
                continue;
            };
            let Some(body) = fd.unstructured_transient() else {
                continue;
            };
            let assigns = collect_local_assigns(self.llbc, &body);
            let arg_count = body.locals.arg_count;
            let saved = self.body.clone();
            self.body = Some(Arc::clone(&body));
            let next = self.of_operand(fun_id, arg_count, &assigns, &operand);
            self.body = saved;
            acc = Some(match acc {
                None => next,
                Some(prev) => merge_store_source(prev, next),
            });
            if matches!(acc, Some(StoreSource::Unknown)) {
                return Some(StoreSource::Unknown);
            }
        }
        acc
    }
}

fn aggregate_option_variant(llbc: &Llbc, kind: &serde_json::Value) -> Option<u64> {
    let adt = kind.as_object()?.get("Adt")?.as_array()?;
    let head = adt.first()?;
    let type_id = match head.as_u64() {
        Some(id) => id,
        None => type_decl_ref_adt_id(head.as_object()?)?,
    };
    let td = llbc.type_by_id(type_id)?;
    if td.item_meta.name_path_str() != "core::option::Option" {
        return None;
    }
    adt.get(1).and_then(serde_json::Value::as_u64)
}

fn aggregate_struct_decl_id(llbc: &Llbc, kind: &serde_json::Value) -> Option<u64> {
    let adt = kind.as_object()?.get("Adt")?.as_array()?;
    let head = adt.first()?;
    let type_id = match head.as_u64() {
        Some(id) => id,
        None => type_decl_ref_adt_id(head.as_object()?)?,
    };
    let td = llbc.type_by_id(type_id)?;
    match &td.kind {
        TypeDeclKind::Struct(_) | TypeDeclKind::Opaque => Some(td.def_id),
        TypeDeclKind::Alias(inner) => {
            let inner_td = peel_ty_node_to_adt(llbc, inner)?;
            matches!(
                inner_td.kind,
                TypeDeclKind::Struct(_) | TypeDeclKind::Opaque
            )
            .then_some(inner_td.def_id)
        }
        _ => None,
    }
}

fn peel_ty_node_to_adt<'a>(llbc: &'a Llbc, ty: &'a serde_json::Value) -> Option<&'a TypeDecl> {
    let mut node = strip_ty_wrappers(ty, llbc).unwrap_or(ty);
    for _ in 0..8 {
        let obj = node.as_object()?;
        if let Some(id) = adt_node_def_id(node).or_else(|| {
            obj.get("Adt")
                .and_then(serde_json::Value::as_object)
                .and_then(type_decl_ref_adt_id)
        }) {
            return llbc.type_by_id(id);
        }
        let inner = obj
            .get("RawPtr")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .or_else(|| {
                obj.get("Ref")
                    .and_then(serde_json::Value::as_array)
                    .and_then(|arr| arr.get(1))
            })?;
        node = strip_ty_wrappers(inner, llbc).unwrap_or(inner);
    }
    None
}

pub(in crate::front::mir) fn tyref_is_fnptr(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(mut node) = tyref_node(ty, llbc) else {
        return false;
    };
    for _ in 0..8 {
        let Some(stripped) = strip_ty_wrappers(node, llbc) else {
            return false;
        };
        if stripped.get("FnPtr").is_some() {
            return true;
        }
        if let Some(arr) = stripped.get("RawPtr").and_then(serde_json::Value::as_array)
            && let Some(inner) = arr.first()
        {
            node = inner;
            continue;
        }
        let peeled = TyRef::Other(stripped.clone().into());
        if crate::front::result_exc::tyref_is_option(&peeled, llbc)
            && let Some(payload) = crate::front::result_exc::tyref_option_payload(&peeled, llbc)
        {
            return tyref_is_fnptr(&payload, llbc);
        }
        let Some(id) = adt_node_def_id(stripped) else {
            return false;
        };
        let Some(td) = llbc.type_by_id(id) else {
            return false;
        };
        match &td.kind {
            TypeDeclKind::Alias(inner) => node = inner,
            _ => return false,
        }
    }
    false
}

pub(in crate::front::mir) fn fnptr_field_family_contains(
    llbc: &Llbc,
    struct_path: &str,
    field: &str,
) -> bool {
    discover_fnptr_field_families(llbc)
        .iter()
        .any(|(path, name, _)| path == struct_path && name == field)
}

/// `(struct_path, field)` a harvested FnPtr Field place names.
///
/// `place` is the Dynamic operand or the Field slot after
/// [`vtable_slot_under_fn_ptr_cast`] / [`fnptr_field_under_use`]. Shared by
/// lowering and the GC call graph.
pub(crate) fn fnptr_struct_field_target(
    llbc: &Llbc,
    body: &Unstructured,
    place: &Place,
) -> Option<(String, String)> {
    let (struct_path, field_name) = fnptr_stored_field_target(llbc, body, place)?;
    if !fnptr_field_family_contains(llbc, &struct_path, &field_name) {
        return None;
    }
    Some((struct_path, field_name))
}

/// Stored `Ptr(FuncType)` field a Dynamic call loads, whether or not a
/// family was harvested for that slot. `jtransform.py`
/// `rewrite_op_indirect_call` / `handle_residual_indirect_call` residualize
/// through the funcptr register; an unpublished family is still that
/// residual, not `__dyn_call`.
pub(crate) fn fnptr_stored_field_target(
    llbc: &Llbc,
    body: &Unstructured,
    place: &Place,
) -> Option<(String, String)> {
    let operand = Operand::Copy(place.clone());
    let slot = vtable_slot_under_fn_ptr_cast(llbc, body, &operand)
        .or_else(|| fnptr_field_under_use(llbc, body, &operand))
        .unwrap_or(operand);
    let place = operand_place(&slot)?;
    let (_, struct_path, field_name) = fnptr_field_slot(llbc, place)?;
    Some((struct_path, field_name))
}

/// `(struct_id, struct_path, field)` a FnPtr Field place names, whether or
/// not a family has been published for that slot.
fn peel_option_payload_projections<'a>(llbc: &Llbc, place: &'a Place) -> &'a Place {
    let mut cur = place;
    for _ in 0..8 {
        let PlaceKind::Projection(base, elem) = &cur.kind else {
            return cur;
        };
        let Some(payload) = elem.field_payload() else {
            return cur;
        };
        let Some((variant_idx, field_idx)) = indexed_field_parts(payload) else {
            return cur;
        };
        if field_idx != 0 || variant_idx == Some(0) {
            return cur;
        }
        if !crate::front::result_exc::tyref_is_option(&base.ty, llbc) {
            return cur;
        }
        cur = base;
    }
    cur
}

fn fnptr_field_slot(llbc: &Llbc, place: &Place) -> Option<(u64, String, String)> {
    let place = peel_option_payload_projections(llbc, place);
    let PlaceKind::Projection(base, elem) = &place.kind else {
        return None;
    };
    let field_payload = elem.field_payload()?;
    let struct_ty = peel_place_struct_ty(llbc, &base.ty).unwrap_or_else(|| base.ty.clone());
    let type_id = type_decl_ref_adt_id(fnptr_field_base_adt(llbc, &struct_ty)?)?;
    let td = llbc.type_by_id(type_id)?;
    if !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return None;
    }
    let (variant_idx, field_idx) = indexed_field_parts(field_payload)?;
    if variant_idx.is_some() {
        return None;
    }
    let fields = type_decl_struct_fields(td, llbc)?;
    let f = fields.get(field_idx)?;
    let field_name = f
        .name
        .clone()
        .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(field_idx));
    let field_ty = tyref_subst_bound_typevar(&f.ty, &struct_ty, llbc);
    if !tyref_is_fnptr(&field_ty, llbc) {
        return None;
    }
    Some((td.def_id, fnptr_field_family_struct_key(td), field_name))
}

/// Field projection onto a `TypeDeclKind::Opaque` foreign struct.
/// Field names come from the defining artefact
/// (`apply_published_structs`); this only yields the local def_id,
/// crate-stripped path, and index.
fn opaque_fnptr_field_index(llbc: &Llbc, place: &Place) -> Option<(u64, String, usize)> {
    let place = peel_option_payload_projections(llbc, place);
    let PlaceKind::Projection(base, elem) = &place.kind else {
        return None;
    };
    let field_payload = elem.field_payload()?;
    let struct_ty = peel_place_struct_ty(llbc, &base.ty).unwrap_or_else(|| base.ty.clone());
    let type_id = type_decl_ref_adt_id(fnptr_field_base_adt(llbc, &struct_ty)?)?;
    let td = llbc.type_by_id(type_id)?;
    if !matches!(td.kind, TypeDeclKind::Opaque) {
        return None;
    }
    let (variant_idx, field_idx) = indexed_field_parts(field_payload)?;
    if variant_idx.is_some() {
        return None;
    }
    Some((td.def_id, fnptr_field_family_struct_key(td), field_idx))
}

fn fnptr_field_base_adt<'a>(
    llbc: &'a Llbc,
    base_ty: &'a TyRef,
) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    strip_ty_wrappers(tyref_node(base_ty, llbc)?, llbc)?
        .as_object()?
        .get("Adt")?
        .as_object()
}

/// FunDecl ids stored in `(struct_path, field)`, each with a body.
/// `None` when the family is empty or any member is missing or bodyless.
pub(crate) fn fnptr_field_family_member_fn_ids(
    llbc: &Llbc,
    struct_path: &str,
    field: &str,
) -> Option<Vec<u64>> {
    let rows = discover_fnptr_field_families(llbc);
    let wanted: Vec<&String> = rows
        .iter()
        .filter(|(path, name, _)| path == struct_path && name == field)
        .map(|(_, _, callpath)| callpath)
        .collect();
    if wanted.is_empty() {
        return None;
    }
    let mut ids = vec![None; wanted.len()];
    let mut remaining = wanted.len();
    for fd in llbc.iter_fun_decls() {
        let key = registered_path_for_fun_decl(llbc, fd).canonical_key();
        for (i, path) in wanted.iter().enumerate() {
            if ids[i].is_none() && key == **path {
                fd.unstructured()?;
                ids[i] = Some(fd.def_id);
                remaining -= 1;
            }
        }
        if remaining == 0 {
            break;
        }
    }
    if remaining != 0 {
        return None;
    }
    Some(
        ids.into_iter()
            .map(|id| id.expect("every family member resolved"))
            .collect(),
    )
}

/// The struct ADT under Ref / RawPtr wrappers, so a Field off `*access`
/// still names the slot table (`MapdictMixinAccess.getclass`).
pub(in crate::front::mir) fn peel_place_struct_ty(llbc: &Llbc, ty: &TyRef) -> Option<TyRef> {
    let mut node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    for _ in 0..8 {
        let obj = node.as_object()?;
        if obj.get("Adt").is_some() {
            return Some(TyRef::Other(node.clone().into()));
        }
        let inner = obj
            .get("RawPtr")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .or_else(|| {
                obj.get("Ref")
                    .and_then(serde_json::Value::as_array)
                    .and_then(|arr| arr.get(1))
            })?;
        node = strip_ty_wrappers(inner, llbc)?;
    }
    None
}

/// `register_eval_override`'s parameter type: the `EvalFn` pointer.
///
/// Resolved once per artefact, from every `FunDecl` including an external
/// one. Call sites compare that cached dedup id.
pub(in crate::front::mir) fn eval_fn_type_id(llbc: &Llbc) -> Option<u64> {
    llbc.eval_fn_type_id()
}

pub(in crate::front::mir) fn registrar_fun_ids(llbc: &Llbc) -> Vec<u64> {
    llbc.iter_fun_decls()
        .filter(|fd| {
            fd.item_meta
                .name_path_str()
                .ends_with("::call::register_eval_override")
        })
        .map(|fd| fd.def_id)
        .collect()
}

pub(in crate::front::mir) fn tyref_dedup_id(ty: &TyRef) -> Option<u64> {
    match ty {
        TyRef::Dedup { id } => Some(*id),
        TyRef::Inline { value: (id, _) } => Some(*id),
        TyRef::Other(_) => None,
    }
}

pub(in crate::front::mir) fn push_registered_fun_path(llbc: &Llbc, id: u64, out: &mut Vec<String>) {
    let Some(fd) = llbc.fn_by_id(id) else {
        return;
    };
    let key = registered_path_for_fun_decl(llbc, fd).canonical_key();
    if !key.is_empty() && !out.contains(&key) {
        out.push(key);
    }
}

pub(in crate::front::mir) fn rvalue_fundef(llbc: &Llbc, rvalue: &Rvalue) -> Option<u64> {
    match rvalue {
        Rvalue::Use(operand, _) | Rvalue::UnaryOp(_, operand) | Rvalue::Cast(_, operand, _) => {
            operand_fundef(llbc, operand)
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn operand_fundef(llbc: &Llbc, operand: &Operand) -> Option<u64> {
    let Operand::Const(value) = operand else {
        return None;
    };
    const_fn_def_regular_id(llbc, value)
}

fn rvalue_use_operand(rvalue: &Rvalue) -> Option<&Operand> {
    match rvalue {
        Rvalue::Use(operand, _) | Rvalue::UnaryOp(_, operand) | Rvalue::Cast(_, operand, _) => {
            Some(operand)
        }
        _ => None,
    }
}

/// Assignment sites of each local in forward-reachable blocks.
///
/// `rvalues` is every `Assign` of that local. `opaque` is set when a Call
/// (or another non-rvalue definition) writes the local, so a later use is
/// not a closed FunDecl set.
struct LocalAssigns<'a> {
    rvalues: Vec<Vec<&'a Rvalue>>,
    opaque: Vec<bool>,
}

fn collect_local_assigns<'a>(llbc: &Llbc, body: &'a Unstructured) -> LocalAssigns<'a> {
    let n = body.locals.locals.len();
    let mut rvalues = vec![Vec::new(); n];
    let mut opaque = vec![false; n];
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if let PlaceKind::Local(index) = place.kind
                && (index as usize) < n
            {
                rvalues[index as usize].push(rvalue);
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(index) = call.dest.kind
            && (index as usize) < n
        {
            opaque[index as usize] = true;
        }
    }
    LocalAssigns { rvalues, opaque }
}

/// Per-local union of FunDecl ids assigned in the body.
///
/// Every assignment site that resolves to a FnDef contributes
/// (`FunctionReprBase.call` unions `s_pbc.descriptions`). Physical-order
/// last-write-wins is not used: a diamond that binds `f` on one predecessor
/// and `g` on another yields `{f, g}`.
struct LocalFnBounds {
    funs: Vec<std::collections::BTreeSet<u64>>,
}

fn collect_local_fn_bounds(llbc: &Llbc, assigns: &LocalAssigns<'_>) -> LocalFnBounds {
    let n = assigns.rvalues.len();
    let mut memo: Vec<Option<std::collections::BTreeSet<u64>>> = vec![None; n];
    for i in 0..n {
        local_fn_bound(llbc, i, assigns, &mut memo, &mut Vec::new());
    }
    LocalFnBounds {
        funs: memo
            .into_iter()
            .map(|slot| slot.unwrap_or_default())
            .collect(),
    }
}

fn local_fn_bound(
    llbc: &Llbc,
    index: usize,
    assigns: &LocalAssigns<'_>,
    memo: &mut [Option<std::collections::BTreeSet<u64>>],
    visiting: &mut Vec<usize>,
) -> std::collections::BTreeSet<u64> {
    if let Some(funs) = memo.get(index).and_then(|slot| slot.as_ref()) {
        return funs.clone();
    }
    if visiting.contains(&index) {
        return std::collections::BTreeSet::new();
    }
    let rvalues = assigns.rvalues.get(index).map(Vec::as_slice).unwrap_or(&[]);
    visiting.push(index);
    let mut funs = std::collections::BTreeSet::new();
    for rvalue in rvalues {
        if let Some(more) = fn_bound_of_rvalue(llbc, rvalue, assigns, memo, visiting) {
            funs.extend(more);
        }
    }
    visiting.pop();
    if let Some(slot) = memo.get_mut(index) {
        *slot = Some(funs.clone());
    }
    funs
}

fn fn_bound_of_rvalue(
    llbc: &Llbc,
    rvalue: &Rvalue,
    assigns: &LocalAssigns<'_>,
    memo: &mut [Option<std::collections::BTreeSet<u64>>],
    visiting: &mut Vec<usize>,
) -> Option<std::collections::BTreeSet<u64>> {
    fn_bound_of_operand(llbc, rvalue_use_operand(rvalue)?, assigns, memo, visiting)
}

fn fn_bound_of_operand(
    llbc: &Llbc,
    operand: &Operand,
    assigns: &LocalAssigns<'_>,
    memo: &mut [Option<std::collections::BTreeSet<u64>>],
    visiting: &mut Vec<usize>,
) -> Option<std::collections::BTreeSet<u64>> {
    if let Some(fun) = operand_fundef(llbc, operand) {
        return Some(std::collections::BTreeSet::from([fun]));
    }
    let (Operand::Copy(place) | Operand::Move(place)) = operand else {
        return None;
    };
    let PlaceKind::Local(index) = place.kind else {
        return None;
    };
    Some(local_fn_bound(
        llbc,
        index as usize,
        assigns,
        memo,
        visiting,
    ))
}

pub(in crate::front::mir) fn operand_bound_fundef(
    llbc: &Llbc,
    operand: &Operand,
    bound: &[Option<u64>],
) -> Option<u64> {
    if let Some(fun) = operand_fundef(llbc, operand) {
        return Some(fun);
    }
    let (Operand::Copy(place) | Operand::Move(place)) = operand else {
        return None;
    };
    let PlaceKind::Local(index) = place.kind else {
        return None;
    };
    bound.get(index as usize).copied().flatten()
}

fn operand_bound_fundefs(
    llbc: &Llbc,
    operand: &Operand,
    bounds: &LocalFnBounds,
) -> std::collections::BTreeSet<u64> {
    if let Some(fun) = operand_fundef(llbc, operand) {
        return std::collections::BTreeSet::from([fun]);
    }
    let (Operand::Copy(place) | Operand::Move(place)) = operand else {
        return std::collections::BTreeSet::new();
    };
    let PlaceKind::Local(index) = place.kind else {
        return std::collections::BTreeSet::new();
    };
    bounds.funs.get(index as usize).cloned().unwrap_or_default()
}

/// `_trace`'s `self.profilefunc(...)`: the prebuilt family published on `llbc`.
///
/// `FunctionsPBCRepr.call` (`rpbc.py`) lowers a PBC of those trampolines
/// (`app_profile_call` / `lsprof_call`) to
/// `indirect_call(funcptr, *args, c_graphs)`. Without `c_graphs`,
/// `find_all_graphs` leaves the members out of `candidate_graphs`; Phase A
/// then mints `cachedgraph((AccessDirect, None))` copies that
/// `warmspot.py check_access_directly_sanity` rejects.
///
/// A Dynamic call through the `profilefunc` field (`setllprofile` /
/// `_trace`) is the same family (`graphs_from` residual if empty).
pub(in crate::front::mir) fn profilefunc_graphs_for_call(
    llbc: &Llbc,
    operand: &Operand,
) -> Option<Vec<crate::parse::CallPath>> {
    let paths = profilefunc_graphs_of(llbc);
    if paths.is_empty() {
        return None;
    }
    let ty = match operand {
        Operand::Copy(place) | Operand::Move(place) => &place.ty,
        Operand::Const(_) => return None,
    };
    if !tyref_is_profilefunc_family(ty, llbc)
        && !operand_place(operand).is_some_and(|place| place_is_profilefunc_field(place, llbc))
    {
        return None;
    }
    Some(
        paths
            .iter()
            .map(|path| crate::parse::CallPath::from_segments(path.split("::")))
            .collect(),
    )
}

/// `get_eval_fn`'s result, or any other value of `register_eval_override`'s
/// parameter type: the prebuilt family published on `llbc`.
pub(in crate::front::mir) fn eval_hook_graphs_for_call(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> Option<Vec<crate::parse::CallPath>> {
    let paths = llbc.eval_hook_graphs();
    if paths.is_empty() {
        return None;
    }
    if !operand_is_eval_fn(operand, llbc) && !operand_produced_by_get_eval_fn(body, llbc, operand) {
        return None;
    }
    Some(
        paths
            .iter()
            .map(|path| crate::parse::CallPath::from_segments(path.split("::")))
            .collect(),
    )
}

pub(in crate::front::mir) fn operand_is_eval_fn(operand: &Operand, llbc: &Llbc) -> bool {
    let ty = match operand {
        Operand::Copy(place) | Operand::Move(place) => &place.ty,
        Operand::Const(_) => return false,
    };
    match (tyref_dedup_id(ty), eval_fn_type_id(llbc)) {
        (Some(operand_ty), Some(eval_ty)) => operand_ty == eval_ty,
        _ => false,
    }
}

/// The local was produced by a call whose callee returns
/// `register_eval_override`'s parameter type.
pub(in crate::front::mir) fn operand_produced_by_get_eval_fn(
    body: &Unstructured,
    llbc: &Llbc,
    operand: &Operand,
) -> bool {
    let Some(eval_ty) = eval_fn_type_id(llbc) else {
        return false;
    };
    let (Operand::Copy(place) | Operand::Move(place)) = operand else {
        return false;
    };
    let PlaceKind::Local(local) = place.kind else {
        return false;
    };
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            continue;
        };
        if dest != local {
            continue;
        }
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            continue;
        };
        let Some(fd) = llbc.fn_by_id(*id) else {
            continue;
        };
        if tyref_dedup_id(&fd.signature.output) == Some(eval_ty) {
            return true;
        }
    }
    false
}

/// Whether a Dynamic call's operand is the result of a call to a function
/// that declares a `fn(...)` / `Option<fn(...)>` result.
///
/// The declared result annotates as `SomePtr(Ptr(FuncType))`
/// (`llannotation.py` `lltype_to_annotation`), so the call is `SomePtr.call`,
/// not `SomePBC.call`, and its instance arguments carry the conversion the
/// source writes there (`annlowlevel.py` `cast_instance_to_base_ptr`).
/// The declaration decides, not the instantiated destination type:
/// `Option<T>::unwrap` returns whatever the payload already was, which can be
/// a function PBC. A parameter, a harvested field and a getter of one can be
/// one too, and stay out for the same reason.
pub(in crate::front::mir) fn operand_is_declared_fnptr_result(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> bool {
    let mut cur = operand.clone();
    for _ in 0..16 {
        let Some(place) = operand_place(&cur) else {
            return false;
        };
        if !tyref_is_fnptr(&place.ty, llbc) {
            return false;
        }
        if let PlaceKind::Local(local) = place.kind
            && let Some(local) = peel_copies(llbc, body, local as usize)
            && let Some(call) = defining_call_ref(llbc, body, local)
        {
            return call_declares_fnptr_result(llbc, call);
        }
        let Some(next) = step_fnptr_origin(llbc, body, &cur) else {
            return false;
        };
        cur = next;
    }
    false
}

fn call_declares_fnptr_result(llbc: &Llbc, call: &CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id).is_some_and(|fd| {
        tyref_is_fnptr(&fd.signature.output, llbc) && !fn_returns_harvested_fnptr_field(llbc, fd)
    })
}

/// Whether `fd` returns a field whose stored functions were harvested.
///
/// Such a getter hands the caller the field's `SomePBC`
/// (`FunctionDesc.pycall` answers the graph's return annotation), so the
/// caller's call is `SomePBC.call` and keeps its source-level arguments.
fn fn_returns_harvested_fnptr_field(llbc: &Llbc, fd: &FunDecl) -> bool {
    let Some(body) = fd.unstructured_transient() else {
        return false;
    };
    let returned = Place {
        kind: PlaceKind::Local(0),
        ty: fd.signature.output.clone(),
    };
    fnptr_struct_field_target(llbc, &body, &returned).is_some()
}

/// `FnPtrCell::get` (`hook_cell::FnPtrCell::get`). Keyed on the receiver
/// ADT path and the method leaf, never on the static's name.
pub(in crate::front::mir) fn regular_call_is_fnptrcell_get(llbc: &Llbc, reg: &RegularCall) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    let Some(fd) = llbc.fn_by_id(*id) else {
        return false;
    };
    if fd.item_meta.name_path_str().rsplit("::").next() != Some("get") {
        return false;
    }
    fd.signature
        .inputs
        .first()
        .is_some_and(|t| tyref_is_fnptrcell(t, llbc))
}

/// Whether a `CallFunc::Dynamic` operand is the `Some` payload of a
/// `FnPtrCell::get` read, the function pointer a `global_hook!` cell
/// holds. The installer stores a low-level function pointer, the
/// `annlowlevel.llhelper(FUNCPTR, f)` value an RPython helper keeps in a
/// prebuilt slot, so the read is `SomePtr(Ptr(FuncType))` and the call
/// is `SomePtr.call` (`lltype.py`), whose arguments are low-level. A fn
/// pointer of PBC origin (a reified fn item, a parameter) is not one:
/// `FunctionsPBCRepr` calls it with the source-level annotations.
pub(in crate::front::mir) fn operand_is_fnptrcell_hook_read(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> bool {
    let mut cur = operand.clone();
    let mut seen = Vec::new();
    loop {
        let Some(path) = operand_place(&cur).and_then(local_place_path) else {
            return false;
        };
        if seen.contains(&path) {
            return false;
        }
        let (local, is_whole) = (path.0, path.1.is_empty());
        seen.push(path);
        if is_whole {
            // A local with another definition may hold a source-level
            // function instead of the cell's pointer.
            let produced_by_get = peel_copies(llbc, body, local as usize)
                .and_then(|root| defining_call_ref(llbc, body, root))
                .is_some_and(|call| {
                    matches!(
                        &call.func,
                        CallFunc::Regular(reg) if regular_call_is_fnptrcell_get(llbc, reg)
                    )
                });
            if produced_by_get {
                return true;
            }
        }
        match step_fnptr_origin(llbc, body, &cur) {
            Some(next) => cur = next,
            None => return false,
        }
    }
}

/// The base local of `place` and its projections, outermost first. `None`
/// for a place that is not rooted at a local.
fn local_place_path(place: &Place) -> Option<(u64, Vec<String>)> {
    let mut projections = Vec::new();
    let mut place = place;
    loop {
        match &place.kind {
            PlaceKind::Local(local) => return Some((*local, projections)),
            PlaceKind::Projection(base, elem) => {
                projections.push(format!("{elem:?}"));
                place = base;
            }
            _ => return None,
        }
    }
}

/// Classify a `CallFunc::Dynamic` operand that resolves to a bare
/// function pointer.  `None` means the operand is not a plain fn pointer
/// (a `dyn` fat pointer), or is one this side declines to name a family
/// for, and leaves the caller on its `__dyn_call` fallback.
pub(in crate::front::mir) fn operand_fn_ptr_family(
    operand: &Operand,
    llbc: &Llbc,
) -> Option<FnPtrFamily> {
    let ty = match operand {
        Operand::Copy(place) | Operand::Move(place) => &place.ty,
        Operand::Const(_) => return None,
    };
    let signature = tyref_node(ty, llbc)
        .and_then(|node| strip_ty_wrappers(node, llbc))
        .and_then(|node| node.get("FnPtr"))?
        .get("skip_binder")
        .and_then(serde_json::Value::as_object)?;
    // A missing or non-boolean `is_unsafe` reads as unsafe.
    let is_safe = signature
        .get("is_unsafe")
        .and_then(serde_json::Value::as_bool)
        == Some(false);
    fn_ptr_family_for(
        is_safe,
        fn_ptr_signature_is_builtin_code_fn(signature, llbc),
        fnptr_indirect_enabled(),
    )
}

/// The family decision itself, separated from the LLBC digging above so it
/// can be exercised without an extracted artefact — the fixture corpus
/// declares exactly one fn-pointer alias and it is safe, so a corpus-driven
/// test cannot reach the `unsafe` rows at all.
///
/// `is_builtin_shape` is [`fn_ptr_signature_is_builtin_code_fn`], which
/// matches on signature SHAPE. An `unsafe fn` of that shape would otherwise
/// be handed the `__majit_wrap_*` family: a positive claim about a callee set
/// it is not a member of. Only a safe pointer may name that family.
///
/// An `unsafe fn` pointer is otherwise the same value with the same ABI as a
/// safe one, so it still carries the unknown family. `None` graphs makes no
/// claim about the callee. How the residual call reaches the pointer is
/// decided from its declared type (`fnaddr_publication::fn_ptr_residual`).
pub(in crate::front::mir) fn fn_ptr_family_for(
    is_safe: bool,
    is_builtin_shape: bool,
    fnptr_indirect: bool,
) -> Option<FnPtrFamily> {
    if is_builtin_shape {
        return is_safe.then_some(FnPtrFamily::BuiltinWrapper);
    }
    fnptr_indirect.then_some(FnPtrFamily::Unknown)
}

/// Whether `operand` is the value of the `BuiltinCode.fastfunc_2` slot.
///
/// `rpbc.py` `FunctionReprBase.call` — the family is the slot's value set,
/// not every function of the slot's signature. Follows copies/moves and the
/// `Option` `Some` downcast field 0 to that field projection.
pub(in crate::front::mir) fn operand_reads_family_field(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> bool {
    let mut current = operand.clone();
    for _ in 0..32 {
        let place = match &current {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => return false,
        };
        if place_is_fastfunc_2_field(llbc, place) {
            return true;
        }
        if let Some(next) =
            place_option_some_payload_base(llbc, place).map(|p| Operand::Copy(p.clone()))
        {
            current = next;
            continue;
        }
        let PlaceKind::Local(i) = place.kind else {
            return false;
        };
        let i = i as usize;
        match defining_assign(llbc, body, i) {
            Some(Rvalue::Use(next, _)) => current = next.clone(),
            _ => return false,
        }
    }
    false
}

fn place_is_fastfunc_2_field(llbc: &Llbc, place: &Place) -> bool {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return false;
    };
    let Some(payload) = elem.field_payload() else {
        return false;
    };
    let Some(field_name) = field_name_on_place_ty(llbc, &inner.ty, payload) else {
        return false;
    };
    field_name == crate::runtime_names::shims::FASTFUNC_2_FIELD
        && adt_leaf_of_ty(llbc, &inner.ty).as_deref() == Some("BuiltinCode")
}

fn place_option_some_payload_base<'a>(llbc: &Llbc, place: &'a Place) -> Option<&'a Place> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    let payload = elem.field_payload()?;
    let (variant_idx, field_idx) = indexed_field_parts(payload)?;
    if field_idx != 0 {
        return None;
    }
    if let PlaceKind::Projection(pre, down) = &inner.kind {
        let down_idx = match down {
            ProjectionElem::Tagged(v) => v.get("Downcast").and_then(serde_json::Value::as_u64),
            _ => None,
        };
        let some_idx = option_some_variant_index(llbc, &pre.ty)?;
        return (down_idx == Some(some_idx)).then_some(pre.as_ref());
    }
    let some_idx = option_some_variant_index(llbc, &inner.ty)?;
    (variant_idx == Some(some_idx)).then_some(inner.as_ref())
}

fn option_some_variant_index(llbc: &Llbc, ty: &TyRef) -> Option<u64> {
    if adt_leaf_of_ty(llbc, ty).as_deref() != Some("Option") {
        return None;
    }
    let id = adt_node_def_id(strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?)?;
    let td = llbc.type_by_id(id)?;
    match &td.kind {
        TypeDeclKind::Enum(variants) => variants
            .iter()
            .position(|v| v.name == "Some")
            .map(|i| i as u64),
        _ => None,
    }
}

fn adt_leaf_of_ty(llbc: &Llbc, ty: &TyRef) -> Option<String> {
    let path = adt_path_of_tyref(ty, llbc)?;
    Some(path.rsplit("::").next()?.to_string())
}

fn field_name_on_place_ty(llbc: &Llbc, ty: &TyRef, payload: &serde_json::Value) -> Option<String> {
    let (variant_idx, field_idx) = indexed_field_parts(payload)?;
    let id = adt_node_def_id(strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?)?;
    let td = llbc.type_by_id(id)?;
    if variant_idx.is_none()
        && let Some(fields) = type_decl_struct_fields(td, llbc)
    {
        let f = fields.get(field_idx)?;
        return Some(
            f.name
                .clone()
                .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(field_idx)),
        );
    }
    match &td.kind {
        TypeDeclKind::Enum(variants) => {
            let f = variants.get(variant_idx? as usize)?.fields.get(field_idx)?;
            Some(
                f.name.clone().unwrap_or_else(|| {
                    majit_charon_reader::ullbc::positional_field_name(field_idx)
                }),
            )
        }
        _ => None,
    }
}

/// Whether an fn-pointer signature is the exact source signature of
/// `gateway::BuiltinCodeFn`: `fn(&[PyObjectRef]) -> Result<PyObjectRef,
/// PyError>`.  That family's members are the `__majit_wrap_*` graphs
/// `CallControl::builtin_wrapper_indirect_graphs` enumerates, so a call
/// through it carries the deferred-family marker instead of `None`.
pub(in crate::front::mir) fn fn_ptr_signature_is_builtin_code_fn(
    signature: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
) -> bool {
    let Some(inputs) = signature
        .get("inputs")
        .and_then(serde_json::Value::as_array)
        .filter(|inputs| inputs.len() == 1)
    else {
        return false;
    };
    let input = charon_type_value_to_ast_string(&inputs[0], llbc, 0);
    let output = signature
        .get("output")
        .map(|value| charon_type_value_to_ast_string(value, llbc, 0))
        .unwrap_or_default();
    builtin_code_fn_shape(&input, &output)
}

/// Whether a function declaration has the `gateway::BuiltinCodeFn` type
/// itself — a safe `fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>`.
/// Every graph an indirect call through that pointer type can reach is such
/// a declaration, so its `FUNC.RESULT` is the pointer type's `RESULT`.
pub(in crate::front::mir) fn fun_decl_is_builtin_code_fn(fd: &FunDecl, llbc: &Llbc) -> bool {
    let [input] = fd.signature.inputs.as_slice() else {
        return false;
    };
    !fd.signature.is_unsafe
        && builtin_code_fn_shape(
            &tyref_to_ast_string(input, llbc),
            &tyref_to_ast_string(&fd.signature.output, llbc),
        )
}

/// The `BuiltinCodeFn` shape test on rendered input / output type strings,
/// shared by the fn-pointer operand and the function-declaration sides.
pub(in crate::front::mir) fn builtin_code_fn_shape(input: &str, output: &str) -> bool {
    input.starts_with('[')
        && input.contains("PyObject")
        && output.starts_with("Result<")
        && output.contains("PyObject")
        && output.contains("PyError")
}

// Helpers

/// Collect the MIR locals bound by a scalar [`Rvalue::BinaryOp`]
/// anywhere in `body`, plus Call dests of
/// `core::intrinsics::{add,sub,mul}_with_overflow` (debug-MIR's
/// `*Checked` form).  See [`Lowering::binop_result_locals`] for why a
/// single function-wide set is sound (a local's MIR type is fixed, so a
/// local bound by `BinaryOp` is a `*Checked` scalar at every read site).
pub(in crate::front::mir) fn compute_binop_result_locals(
    llbc: &Llbc,
    body: &Unstructured,
) -> std::collections::HashSet<usize> {
    let mut set = std::collections::HashSet::new();
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if matches!(rvalue, Rvalue::BinaryOp(..))
                && let PlaceKind::Local(i) = place.kind
            {
                set.insert(i as usize);
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let CallFunc::Regular(reg) = &call.func
            && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
            && let Some(fd) = llbc.fn_by_id(*id)
            && overflow_intrinsic_binop(fd.item_meta.name_path().as_str()).is_some()
            && let PlaceKind::Local(i) = call.dest.kind
        {
            set.insert(i as usize);
        }
    }
    set
}

pub(in crate::front::mir) fn for_each_assigned_place(
    llbc: &Llbc,
    body: &Unstructured,
    mut visit: impl FnMut(&Place),
) {
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref() {
                visit(place);
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) {
            visit(&call.dest);
        }
    }
}

/// MIR locals assigned more than once anywhere in `body` — statement
/// assigns plus call destinations.  See
/// [`Lowering::multi_assigned_locals`].
pub(in crate::front::mir) fn compute_multi_assigned_locals(
    llbc: &Llbc,
    body: &Unstructured,
) -> std::collections::HashSet<usize> {
    let mut counts: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    let bump = |place: &Place| {
        if let PlaceKind::Local(i) = place.kind {
            *counts.entry(i as usize).or_insert(0) += 1;
        }
    };
    for_each_assigned_place(llbc, body, bump);
    counts
        .into_iter()
        .filter(|(_, c)| *c > 1)
        .map(|(i, _)| i)
        .collect()
}

/// Locals whose value the body can change through a mutable borrow of the
/// local itself (`&mut l`, `&raw mut l`, or of a field or element of `l`
/// reached without a deref). No `Assign` names the local for such a write,
/// so these locals have no single definition.
pub(in crate::front::mir) fn compute_mutably_borrowed_locals(
    llbc: &Llbc,
    body: &Unstructured,
) -> Vec<usize> {
    let mut out = Vec::new();
    for place in mutably_borrowed_places(llbc, body) {
        let mut current = place;
        let local = loop {
            match &current.kind {
                PlaceKind::Projection(inner, elem) => {
                    if matches!(elem, ProjectionElem::Atom(name) if name == "Deref") {
                        break None;
                    }
                    current = inner;
                }
                PlaceKind::Local(i) => break Some(*i as usize),
                PlaceKind::Global { .. } | PlaceKind::Unknown => break None,
            }
        };
        if let Some(i) = local
            && !out.contains(&i)
        {
            out.push(i);
        }
    }
    out.sort_unstable();
    out
}

/// The places of `&mut place` and `&raw mut place` in `body`.
pub(in crate::front::mir) fn mutably_borrowed_places<'a>(
    llbc: &'a Llbc,
    body: &'a Unstructured,
) -> Vec<&'a Place> {
    let forward_blocks = forward_reachable_mask(llbc, body);
    let mut places = Vec::new();
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(_, Rvalue::Ref { place, kind, .. }))
                    if matches!(kind.as_str(), Some("Mut" | "TwoPhaseMut")) =>
                {
                    places.push(place);
                }
                Ok(StmtKind::Assign(_, Rvalue::RawPtr { place, kind, .. }))
                    if kind.as_str() == Some("Mut") =>
                {
                    places.push(place);
                }
                _ => {}
            }
        }
    }
    places
}

fn tyref_is_gc_mut_ref_handle(
    ty: &TyRef,
    llbc: &Llbc,
    root_of: impl Fn(&TyRef) -> Option<String>,
) -> bool {
    let mut current = ty.clone();
    for _ in 0..8 {
        let Some(pointee) = tyref_mut_ref_pointee(&current, llbc) else {
            break;
        };
        if root_of(&pointee).is_some() {
            return true;
        }
        current = pointee;
    }
    tyref_gcref_slot_cell_root(ty, llbc).is_some()
}

fn tuple_local_field(place: &Place, llbc: &Llbc) -> Option<(usize, usize)> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    if !tyref_is_tuple(&inner.ty, llbc) {
        return None;
    }
    let (variant, idx) = elem.field_payload().and_then(indexed_field_parts)?;
    if variant.is_some() {
        return None;
    }
    match inner.kind {
        PlaceKind::Local(tuple) => Some((tuple as usize, idx)),
        _ => None,
    }
}

/// Whether `dest = …` at `stmt` in `bb` is read later: live-out of `bb`, or
/// a use in the remaining statements / terminator. Uses the same readers as
/// [`compute_mir_liveness`].
fn gc_mut_ref_dest_used_after(
    llbc: &Llbc,
    body: &Unstructured,
    live_in: &[LocalSet],
    bb: usize,
    stmt: usize,
    dest: usize,
    n_locals: usize,
) -> bool {
    let Some(block) = body.body().get(bb) else {
        return false;
    };
    let mut uses = LocalSet::new();
    let mut defs = LocalSet::new();
    let empty_cells = bit_set::BitSet::new();
    for later in block.statements.iter().skip(stmt.saturating_add(1)) {
        let Ok(kind) = later.stmt_kind_ref() else {
            continue;
        };
        match kind {
            StmtKind::Assign(place, rvalue) => {
                mark_rvalue_uses(rvalue, &mut uses, &defs, n_locals);
                mark_cell_or_place_write(place, &mut uses, &mut defs, n_locals, &empty_cells);
            }
            StmtKind::PlaceMention(place) => mark_place_use(place, &mut uses, &defs, n_locals),
            StmtKind::Assert(assert) => mark_operand_use(&assert.cond, &mut uses, &defs, n_locals),
            StmtKind::StorageLive(_)
            | StmtKind::StorageDead(_)
            | StmtKind::Borrowck(_)
            | StmtKind::Unknown => {}
        }
    }
    // The terminator is after every statement. A Call assignment is the
    // terminator itself (`stmt == statements.len()`), so its dest write
    // is this assignment, not a later def.
    if stmt < block.statements.len()
        && let Ok(term) = block.term_ref(llbc)
    {
        match term {
            TermKind::Return => mark_local_use(0, &mut uses, &defs, n_locals),
            TermKind::Switch { discr, .. } => mark_operand_use(discr, &mut uses, &defs, n_locals),
            TermKind::Call { call, .. } => {
                mark_call_uses(call, &mut uses, &defs, n_locals);
                mark_cell_or_place_write(&call.dest, &mut uses, &mut defs, n_locals, &empty_cells);
            }
            TermKind::Assert { assert, .. } => {
                mark_operand_use(&assert.cond, &mut uses, &defs, n_locals)
            }
            TermKind::Drop { .. }
            | TermKind::Goto { .. }
            | TermKind::UnwindResume
            | TermKind::UnwindTerminate
            | TermKind::Abort(_)
            | TermKind::Panic { .. }
            | TermKind::UndefinedBehavior
            | TermKind::Unknown => {}
        }
    }
    let live_out = !defs.contains(dest)
        && successor_blocks(llbc, body, bb, false)
            .into_iter()
            .any(|succ| live_in.get(succ).is_some_and(|set| set.contains(dest)));
    uses.contains(dest) || live_out
}

/// Locals of a GC handle whose `&mut` is merged with another Whole or Cell
/// source. Each one gets a `MutRef` cell at entry (`llannotation.py`
/// `SomePtr.union`: the pointer is the value). A local that a refused class
/// also borrows is not promoted, because that borrow must keep holding the
/// value.
pub(in crate::front::mir) fn compute_gc_cell_locals(
    llbc: &Llbc,
    body: &Unstructured,
    gc_mut_ref_locals: &bit_set::BitSet,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
    root_of: impl Fn(&TyRef) -> Option<String>,
) -> Vec<(usize, String)> {
    if gc_mut_ref_locals.is_empty() {
        return Vec::new();
    }
    let n_locals = body.locals.locals.len();
    if n_locals == 0 {
        return Vec::new();
    }
    struct UnionFind {
        parent: Vec<usize>,
    }
    impl UnionFind {
        fn new(n: usize) -> Self {
            Self {
                parent: (0..n).collect(),
            }
        }
        fn add(&mut self) -> usize {
            let id = self.parent.len();
            self.parent.push(id);
            id
        }
        fn find(&mut self, mut x: usize) -> usize {
            while self.parent[x] != x {
                let p = self.parent[x];
                self.parent[x] = self.parent[p];
                x = p;
            }
            x
        }
        fn union(&mut self, a: usize, b: usize) {
            let a = self.find(a);
            let b = self.find(b);
            if a != b {
                self.parent[b] = a;
            }
        }
    }
    let mut uf = UnionFind::new(n_locals);
    let mut tuple_fields: Vec<Option<Vec<Option<usize>>>> = vec![None; n_locals];
    let tuple_field_node = |uf: &mut UnionFind,
                            tuple_fields: &mut [Option<Vec<Option<usize>>>],
                            tuple: usize,
                            field: usize|
     -> Option<usize> {
        let decl = body.locals.locals.get(tuple)?;
        if !tyref_is_tuple(&decl.ty, llbc) {
            return None;
        }
        let arity = tyref_tuple_arity(&decl.ty, llbc).max(field + 1);
        if tuple_fields[tuple].is_none() {
            tuple_fields[tuple] = Some(vec![None; arity]);
        }
        let slots = tuple_fields[tuple].as_mut()?;
        if field >= slots.len() {
            slots.resize(field + 1, None);
        }
        if let Some(id) = slots[field] {
            return Some(id);
        }
        let id = uf.add();
        slots[field] = Some(id);
        Some(id)
    };
    let niche_payload_owner = |place: &Place| -> Option<usize> {
        let base = option_some_payload_base_place(place)?;
        match &base.kind {
            PlaceKind::Local(local) if tyref_is_niche_option(&base.ty, llbc) => {
                Some(*local as usize)
            }
            _ => None,
        }
    };
    let is_cell_reborrow = |place: &Place| {
        deref_of_local(place).is_some_and(|local| gc_mut_ref_params.contains(&local))
    };
    let raw_ptr_whole_local = |place: &Place| -> Option<usize> {
        let mut current = place;
        loop {
            match &current.kind {
                PlaceKind::Projection(_, ProjectionElem::Atom(name)) if name == "Deref" => {
                    return None;
                }
                PlaceKind::Projection(inner, _) => current = inner,
                PlaceKind::Local(i) => return Some(*i as usize),
                PlaceKind::Global { .. } | PlaceKind::Unknown => return None,
            }
        }
    };
    struct GcMutRefSourceAssign {
        dest: usize,
        bb: usize,
        stmt: usize,
        source: GcMutRefAssignSource,
    }
    let mut assigns: Vec<GcMutRefSourceAssign> = Vec::new();
    let mut poisoned: Vec<bool> = vec![false; n_locals];
    let mut live_poison_dests: Vec<(usize, usize, usize)> = Vec::new();
    let mut raw_addressed = bit_set::BitSet::new();
    let mut tuple_unknown_origin = bit_set::BitSet::new();
    let mut poison_tuple_fields: Vec<(usize, usize)> = Vec::new();
    let grow_poisoned = |poisoned: &mut Vec<bool>, n: usize| {
        if n > poisoned.len() {
            poisoned.resize(n, false);
        }
    };
    let mut param_sources: Vec<(usize, GcMutRefAssignSource)> = Vec::new();
    for local in 1..=(body.locals.arg_count as usize) {
        if let Some(decl) = body.locals.locals.get(local)
            && tyref_is_tuple(&decl.ty, llbc)
        {
            tuple_unknown_origin.insert(local);
        }
        if gc_mut_ref_locals.contains(local) {
            param_sources.push((
                local,
                if gc_mut_ref_params.contains(&local) {
                    GcMutRefAssignSource::Cell
                } else {
                    GcMutRefAssignSource::Word
                },
            ));
        }
    }
    let forward = forward_reachable_mask(llbc, body);
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if let Rvalue::RawPtr { place, .. } = rvalue
                && let Some(local) = raw_ptr_whole_local(place)
            {
                raw_addressed.insert(local);
            }
            if let PlaceKind::Projection(_, _) = &dest.kind {
                if let Rvalue::Use(op, _) = rvalue
                    && let Some(src) = operand_local(Some(op))
                    && gc_mut_ref_locals.contains(src)
                {
                    grow_poisoned(&mut poisoned, src + 1);
                    poisoned[src] = true;
                }
                if let Some((tuple, field)) = tuple_local_field(dest, llbc)
                    && let Some(node) = tuple_field_node(&mut uf, &mut tuple_fields, tuple, field)
                {
                    grow_poisoned(&mut poisoned, uf.parent.len());
                    poisoned[node] = true;
                }
                continue;
            }
            let PlaceKind::Local(dest_id) = dest.kind else {
                continue;
            };
            let dest_id = dest_id as usize;
            if let Rvalue::Aggregate(kind, operands) = rvalue {
                if aggregate_kind_is_tuple(kind) {
                    for (i, op) in operands.iter().enumerate() {
                        if let Some(src) = operand_local(Some(op))
                            && gc_mut_ref_locals.contains(src)
                            && let Some(node) =
                                tuple_field_node(&mut uf, &mut tuple_fields, dest_id, i)
                        {
                            grow_poisoned(&mut poisoned, uf.parent.len());
                            uf.union(node, src);
                        } else {
                            let poison_field = match operand_tyref(op) {
                                Some(ty) => tyref_is_gc_mut_ref_handle(ty, llbc, &root_of),
                                None => true,
                            };
                            if poison_field {
                                poison_tuple_fields.push((dest_id, i));
                            }
                        }
                    }
                } else {
                    for op in operands {
                        if let Some(src) = operand_local(Some(op))
                            && gc_mut_ref_locals.contains(src)
                        {
                            grow_poisoned(&mut poisoned, src + 1);
                            poisoned[src] = true;
                        }
                    }
                }
            } else if tyref_is_tuple(&dest.ty, llbc)
                && let Some(src) = whole_local_copy_source(rvalue)
                && src < n_locals
                && tyref_is_tuple(&body.locals.locals[src].ty, llbc)
            {
                let arity = tyref_tuple_arity(&dest.ty, llbc)
                    .max(tyref_tuple_arity(&body.locals.locals[src].ty, llbc));
                for i in 0..arity {
                    let a = tuple_field_node(&mut uf, &mut tuple_fields, dest_id, i);
                    let b = tuple_field_node(&mut uf, &mut tuple_fields, src, i);
                    if let (Some(a), Some(b)) = (a, b) {
                        grow_poisoned(&mut poisoned, uf.parent.len());
                        uf.union(a, b);
                    }
                }
            } else if tyref_is_tuple(&dest.ty, llbc) {
                tuple_unknown_origin.insert(dest_id);
            }
            if !gc_mut_ref_locals.contains(dest_id) {
                continue;
            }
            let source = classify_gc_mut_ref_assign_source(
                rvalue,
                gc_mut_ref_locals,
                gc_mut_ref_params,
                |place| is_cell_reborrow(place),
                |place| niche_payload_owner(place),
            );
            if borrowed_place_referent(rvalue)
                .as_ref()
                .and_then(niche_payload_owner)
                .is_some()
            {
                live_poison_dests.push((dest_id, bb_idx, stmt_idx));
            }
            match source {
                GcMutRefAssignSource::Alias(src) => {
                    uf.union(dest_id, src);
                }
                other => {
                    let mut linked_tuple_field = false;
                    if let Rvalue::Use(op, _) = rvalue
                        && let Some((tuple, idx)) =
                            operand_place(op).and_then(|place| tuple_local_field(place, llbc))
                        && let Some(node) = tuple_field_node(&mut uf, &mut tuple_fields, tuple, idx)
                    {
                        grow_poisoned(&mut poisoned, uf.parent.len());
                        uf.union(dest_id, node);
                        linked_tuple_field = true;
                    }
                    if !linked_tuple_field {
                        assigns.push(GcMutRefSourceAssign {
                            dest: dest_id,
                            bb: bb_idx,
                            stmt: stmt_idx,
                            source: other,
                        });
                    }
                }
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && let PlaceKind::Local(dest) = call.dest.kind
        {
            let dest = dest as usize;
            if dest < n_locals
                && (tyref_is_tuple(&call.dest.ty, llbc)
                    || body
                        .locals
                        .locals
                        .get(dest)
                        .is_some_and(|decl| tyref_is_tuple(&decl.ty, llbc)))
            {
                tuple_unknown_origin.insert(dest);
            }
            if gc_mut_ref_locals.contains(dest) {
                assigns.push(GcMutRefSourceAssign {
                    dest,
                    bb: bb_idx,
                    stmt: block.statements.len(),
                    source: GcMutRefAssignSource::Word,
                });
            }
        }
    }
    grow_poisoned(&mut poisoned, uf.parent.len());
    for tuple in tuple_unknown_origin.iter() {
        let Some(slots) = tuple_fields.get(tuple).and_then(|slots| slots.as_ref()) else {
            continue;
        };
        for node in slots.iter().flatten().copied() {
            grow_poisoned(&mut poisoned, node + 1);
            poisoned[node] = true;
        }
    }
    for (tuple, field) in poison_tuple_fields {
        let Some(node) = tuple_fields
            .get(tuple)
            .and_then(|slots| slots.as_ref())
            .and_then(|slots| slots.get(field))
            .copied()
            .flatten()
        else {
            continue;
        };
        grow_poisoned(&mut poisoned, node + 1);
        poisoned[node] = true;
    }

    let collect_class_sources =
        |uf: &mut UnionFind,
         assigns: &[GcMutRefSourceAssign],
         param_sources: &[(usize, GcMutRefAssignSource)]| {
            let mut class_sources: Vec<Vec<GcMutRefAssignSource>> =
                vec![Vec::new(); uf.parent.len()];
            for (dest, source) in assigns
                .iter()
                .map(|assign| (assign.dest, assign.source))
                .chain(param_sources.iter().copied())
            {
                let root = uf.find(dest);
                if !class_sources[root].contains(&source) {
                    class_sources[root].push(source);
                }
            }
            class_sources
        };
    let class_sources = collect_class_sources(&mut uf, &assigns, &param_sources);
    if !class_sources.iter().any(|found| found.len() >= 2) {
        return Vec::new();
    }

    let empty = bit_set::BitSet::new();
    let live_in = compute_mir_liveness(llbc, body, &[], &empty, &empty, &empty);
    param_sources.retain(|(local, _)| live_in.first().is_some_and(|live| live.contains(*local)));
    assigns.retain(|assign| {
        gc_mut_ref_dest_used_after(
            llbc,
            body,
            &live_in,
            assign.bb,
            assign.stmt,
            assign.dest,
            n_locals,
        )
    });
    for (dest, bb, stmt) in live_poison_dests {
        if gc_mut_ref_dest_used_after(llbc, body, &live_in, bb, stmt, dest, n_locals) {
            grow_poisoned(&mut poisoned, dest + 1);
            poisoned[dest] = true;
        }
    }

    let n_nodes = uf.parent.len();
    let mut class_poisoned = vec![false; n_nodes];
    for (i, is_poisoned) in poisoned.iter().enumerate() {
        if *is_poisoned {
            class_poisoned[uf.find(i)] = true;
        }
    }
    let class_sources = collect_class_sources(&mut uf, &assigns, &param_sources);

    let mut refused = class_poisoned.clone();
    for (root, found) in class_sources.iter().enumerate() {
        if refused[root] || found.len() < 2 {
            continue;
        }
        if !found.iter().all(|source| {
            matches!(
                source,
                GcMutRefAssignSource::Whole(_) | GcMutRefAssignSource::Cell
            )
        }) {
            refused[root] = true;
            continue;
        }
        if found.iter().any(|source| {
            matches!(
                source,
                GcMutRefAssignSource::Whole(local)
                    if gc_mut_ref_locals.contains(*local)
                        || raw_addressed.contains(*local)
                        || body
                            .locals
                            .locals
                            .get(*local)
                            .and_then(|decl| root_of(&decl.ty))
                            .is_none()
            )
        }) {
            refused[root] = true;
        }
    }
    loop {
        let mut blocked = bit_set::BitSet::new();
        for (root, found) in class_sources.iter().enumerate() {
            if !refused[root] {
                continue;
            }
            for source in found {
                if let GcMutRefAssignSource::Whole(local) = source {
                    blocked.insert(*local);
                }
            }
        }
        let mut changed = false;
        for (root, found) in class_sources.iter().enumerate() {
            if refused[root] {
                continue;
            }
            if found.len() <= 1 && !class_poisoned[root] {
                continue;
            }
            if found.iter().any(|source| {
                matches!(
                    source,
                    GcMutRefAssignSource::Whole(local) if blocked.contains(*local)
                )
            }) {
                refused[root] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut out = Vec::new();
    let mut seen_class = vec![false; n_nodes];
    for local in gc_mut_ref_locals.iter() {
        if local >= n_locals {
            continue;
        }
        let root = uf.find(local);
        if seen_class[root] {
            continue;
        }
        seen_class[root] = true;
        if refused[root] {
            continue;
        }
        let found = &class_sources[root];
        if found.len() < 2 {
            continue;
        }
        for source in found {
            let GcMutRefAssignSource::Whole(whole) = *source else {
                continue;
            };
            let Some(decl) = body.locals.locals.get(whole) else {
                continue;
            };
            let Some(root_name) = root_of(&decl.ty) else {
                continue;
            };
            out.push((whole, root_name));
        }
    }
    out.sort_by_key(|(local, _)| *local);
    out.dedup_by_key(|(local, _)| *local);
    out
}

/// Parameter locals `1..=arg_count` have an incoming definition
/// (`FlowContext.STORE_FAST`). A later body assign does not replace that
/// incoming value for earlier uses.
pub(in crate::front::mir) fn is_parameter_local(body: &Unstructured, local: usize) -> bool {
    let arg_count = body.locals.arg_count as usize;
    local >= 1 && local <= arg_count
}

/// The owning type of a functional-concat string builder: `Wtf8Buf` (the
/// interpreter's repr accumulator) or std `String` (the byte / leaf / module
/// repr helpers).  Both annotate to the immutable `ValueType::Str`, so a
/// `push` / `push_str` append models identically as
/// `buf = ll_strconcat(buf, arg)`;
/// `push_wtf8` is `Wtf8Buf`-only but the leaf gate never matches it on a
/// `String`, so one owner set serves both.
pub(in crate::front::mir) fn is_str_builder_owner(owner: Option<&str>) -> bool {
    matches!(owner, Some("Wtf8Buf") | Some("String"))
}

/// Whether `ty` is a by-value `Wtf8Buf` or `String`.
///
/// A reference or a raw pointer is not an owned accumulator: rebinding the
/// temporary would not rebind the referent.  [`adt_path_of_tyref`] peels
/// `Ref`, so a reference is rejected here before the ADT leaf is read.
/// Both the array form (`{"Ref": [region, ty, kind]}`) and the object form
/// are references.
pub(in crate::front::mir) fn tyref_is_owned_str_builder(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    let Some(obj) = node.as_object() else {
        return false;
    };
    if obj.contains_key("Ref") || obj.contains_key("RawPtr") {
        return false;
    }
    let Some(path) = adt_path_of_tyref(ty, llbc) else {
        return false;
    };
    is_str_builder_owner(path.rsplit("::").next())
}

/// The owner of a *seed* constructor — one called on a borrowed string to
/// build a fresh buffer, rather than one called on the buffer itself.
///
/// `Wtf8::to_wtf8_buf(&self) -> Wtf8Buf` is `Wtf8Buf { bytes:
/// self.bytes.to_vec() }`: an unconditional fresh allocation holding a copy of
/// the receiver, which is what `Wtf8Buf::from_string` already contributes on
/// the owned side.  Seeding an accumulator from an existing string is the
/// shape `do_stringformat` (`rstr.py`) builds, and a slice feeding one is
/// sound because upstream's `getslice` is a copy, not a view
/// (`ll_stringslice_startonly`, `rstr.py`).
pub(in crate::front::mir) fn is_str_builder_seed_owner(owner: Option<&str>) -> bool {
    matches!(owner, Some("Wtf8"))
}

/// Whether a [`str_builder_ctor_leaf`] leaf CONSTRUCTS a fresh buffer, as
/// opposed to appending to one already built.
///
/// Functional concat does not consult this set.
/// [`owned_builder_dest_locals`] and [`is_fresh_str_builder`] admit any
/// single definition of an owned `Wtf8Buf` / `String`.  Builder mode still
/// requires the unique definition to be one of these leaves
/// ([`single_def_str_builder_ctor`]), and the ctor rewrite arm reads the
/// same leaf to choose the `StringBuilder` marker's arguments.  One set,
/// so those two cannot disagree about which leaf constructs a buffer.
pub(in crate::front::mir) fn is_str_builder_ctor(leaf: Option<&str>) -> bool {
    matches!(
        leaf,
        Some("new") | Some("with_capacity") | Some("from_string") | Some("to_wtf8_buf")
    )
}

/// The string-builder ctor leaf a MIR call resolves to, restricted to the
/// fresh-buffer constructors this pass models — `new` / `with_capacity` /
/// `from_string` on a `Wtf8Buf` or `String`, and `to_wtf8_buf` on the borrowed
/// `Wtf8` ([`is_str_builder_seed_owner`]); `None` for any other callee.  Each
/// leaf carries the owner predicate it is admitted under, because a seed ctor
/// is called on the borrowed string and the rest on the buffer.  The cheap
/// leaf check runs before the impl-owner resolution so the type lookup only
/// fires for the candidate names.  Appends are recognised separately by
/// [`str_builder_append_args`].
pub(in crate::front::mir) fn wtf8buf_method_leaf(
    llbc: &Llbc,
    call: &CallPayload,
) -> Option<&'static str> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    str_builder_ctor_leaf(llbc, reg)
}

pub(in crate::front::mir) fn str_builder_ctor_leaf(
    llbc: &Llbc,
    reg: &RegularCall,
) -> Option<&'static str> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let np = fd.item_meta.name_path_str();
    let (leaf, owner_accepted): (&'static str, fn(Option<&str>) -> bool) =
        match np.rsplit("::").next()? {
            "new" => ("new", is_str_builder_owner),
            "with_capacity" => ("with_capacity", is_str_builder_owner),
            "from_string" => ("from_string", is_str_builder_owner),
            "to_wtf8_buf" => ("to_wtf8_buf", is_str_builder_seed_owner),
            "push" => ("push", is_str_builder_owner),
            "push_str" => ("push_str", is_str_builder_owner),
            "push_wtf8" => ("push_wtf8", is_str_builder_owner),
            _ => return None,
        };
    owner_accepted(deref_impl_owner_leaf(llbc, fd).as_deref()).then_some(leaf)
}

/// The `rstring.py` `StringBuilder` method a call resolves to — `new`,
/// `append` or `build` on [`STRING_BUILDER_PATH`] — or `None`.
pub(in crate::front::mir) fn string_builder_method_leaf(
    llbc: &Llbc,
    reg: &RegularCall,
) -> Option<&'static str> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let leaf = match fd.item_meta.name_path_str().rsplit("::").next()? {
        "new" => "new",
        "append" => "append",
        "build" => "build",
        _ => return None,
    };
    (impl_owner_path(llbc, fd)? == STRING_BUILDER_PATH).then_some(leaf)
}

/// If `reg` is a functional-concat string append, its `(accumulator, piece)`
/// argument positions.  `push` / `push_str` / `push_wtf8` (on `String` /
/// `Wtf8Buf`) take the accumulator as `&mut self` (arg 0) and the appended
/// piece as arg 1.  `String::push(char)` is upstream
/// `AbstractStringBuilderRepr.rtype_method_append`'s `SomeChar` arm;
/// `Wtf8Piece::push_onto(&self, out: &mut Wtf8Buf)` swaps the arguments: the
/// piece is `self` (arg 0) and the accumulator is `out` (arg 1).  Every
/// `Wtf8Piece` impl body is `out.push_str(self)` / `out.push_wtf8(self)`, so
/// `out = out ++ self` models all of them; the accumulator gate
/// ([`append_accumulator_of_arg_temp`]) still restricts the rewrite to a fresh
/// owned local, so a `&mut`-parameter `out` keeps its residual.
pub(in crate::front::mir) fn str_builder_append_args(
    llbc: &Llbc,
    reg: &RegularCall,
) -> Option<(usize, usize)> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let np = fd.item_meta.name_path_str();
    match np.rsplit("::").next()? {
        "push" | "push_str" | "push_wtf8" => {
            is_str_builder_owner(deref_impl_owner_leaf(llbc, fd).as_deref()).then_some((0, 1))
        }
        // `Wtf8Piece::push_onto`: the `str` / `String` / `Wtf8` impls live
        // under `pyre_interpreter::display`; the `Wtf8Buf` impl resolves to the
        // `Wtf8Buf` owner.  Both append `self` (arg 0) onto the `&mut Wtf8Buf`
        // accumulator (arg 1).
        "push_onto" => (np
            .split("::")
            .take(2)
            .eq([crate::runtime_names::crates::INTERPRETER, "display"])
            || deref_impl_owner_leaf(llbc, fd).as_deref() == Some("Wtf8Buf"))
        .then_some((1, 0)),
        _ => None,
    }
}

/// How an operand references accumulator local `c`: `Some(true)` = a bare
/// `move c` (transfers the whole accumulated string, sound to pass on since
/// the move leaves `c` dead), `Some(false)` = any other reference (`copy c`,
/// or a `move`/`copy` of a projection of `c`) the functional-concat model
/// cannot track, `None` = no reference to `c`.
pub(in crate::front::mir) fn c_operand_kind(op: &Operand, c: usize) -> Option<bool> {
    match op {
        Operand::Move(p) => {
            if matches!(p.kind, PlaceKind::Local(i) if i as usize == c) {
                Some(true)
            } else if place_references_local(p, c) {
                Some(false)
            } else {
                None
            }
        }
        Operand::Copy(p) => place_references_local(p, c).then_some(false),
        Operand::Const(_) => None,
    }
}

/// Whether an operand reads local `l` (a `copy`/`move` whose place bottoms
/// out at `l`).
pub(in crate::front::mir) fn operand_reads_local(op: &Operand, l: usize) -> bool {
    matches!(op, Operand::Copy(p) | Operand::Move(p) if place_references_local(p, l))
}

/// Memo of the per-local string-builder recognizers for one body.
///
/// Each slot is filled at most once. A repeat query returns the stored
/// answer, which is the answer the uncached scan produced for that local.
pub(in crate::front::mir) struct ScanCache {
    pub(in crate::front::mir) fresh: std::cell::RefCell<Vec<Option<bool>>>,
    pub(in crate::front::mir) builder: std::cell::RefCell<Vec<Option<bool>>>,
    pub(in crate::front::mir) clean: std::cell::RefCell<Vec<Option<Option<Vec<usize>>>>>,
    pub(in crate::front::mir) piece: std::cell::RefCell<Vec<Option<Option<usize>>>>,
    /// `sole[local][accumulator as usize]`.
    pub(in crate::front::mir) sole: std::cell::RefCell<Vec<[Option<bool>; 2]>>,
    pub(in crate::front::mir) alias: std::cell::RefCell<Vec<Option<Option<usize>>>>,
    /// `arg_of[local][accumulator as usize]` = [`append_arg_of_borrow`].
    pub(in crate::front::mir) arg_of: std::cell::RefCell<Vec<[Option<Option<usize>>; 2]>>,
    pub(in crate::front::mir) material: std::cell::RefCell<Vec<Option<usize>>>,
    /// [`identity_view_of_borrow`]: a Shared borrow of the accumulator that
    /// is the sole argument of a string-family identity (`as_bytes` /
    /// `deref` / `as_str`), i.e. an `ll_build` read.
    pub(in crate::front::mir) identity: std::cell::RefCell<Vec<Option<Option<usize>>>>,
}

impl ScanCache {
    pub(in crate::front::mir) fn new(n: usize) -> Self {
        Self {
            fresh: std::cell::RefCell::new(vec![None; n]),
            builder: std::cell::RefCell::new(vec![None; n]),
            clean: std::cell::RefCell::new(vec![None; n]),
            piece: std::cell::RefCell::new(vec![None; n]),
            sole: std::cell::RefCell::new(vec![[None, None]; n]),
            alias: std::cell::RefCell::new(vec![None; n]),
            arg_of: std::cell::RefCell::new(vec![[None, None]; n]),
            material: std::cell::RefCell::new(vec![None; n]),
            identity: std::cell::RefCell::new(vec![None; n]),
        }
    }

    pub(in crate::front::mir) fn n(&self) -> usize {
        self.fresh.borrow().len()
    }

    /// One pass of [`is_fresh_str_builder`] over every local.
    pub(in crate::front::mir) fn precompute_fresh(&self, body: &Unstructured, llbc: &Llbc) {
        let n = self.n();
        let defs = unique_local_defs(llbc, body);
        let mut fresh = self.fresh.borrow_mut();
        for i in 0..n {
            fresh[i] = Some(owned_single_def_builder(
                body,
                llbc,
                i,
                defs.get(i).copied(),
            ));
        }
    }
}

/// Per-body answers of the string-builder recognizers, indexed by MIR local.
///
/// Built once when lowering starts. In-range queries are the values
/// [`is_builder_mode_accumulator`], [`append_accumulator_of_arg_temp`], and
/// [`append_piece_accumulator_of_arg_temp`] return for this body; an index
/// past the local list falls back to those functions.
#[derive(Clone)]
pub(in crate::front::mir) struct AccumulatorFacts {
    pub(in crate::front::mir) builder_mode: Vec<bool>,
    pub(in crate::front::mir) append_accumulator: Vec<Option<usize>>,
    pub(in crate::front::mir) append_piece_accumulator: Vec<Option<usize>>,
    /// Identity-call argument temp → owned builder-mode accumulator.
    /// The temp is the sole argument of `as_bytes` / `deref` / `as_str`
    /// (or a string-family alias of that argument) on a builder-mode
    /// local; the identity arm emits `ll_build` then aliases the dest
    /// (`AbstractStringBuilderRepr.rtype_method_build`).
    pub(in crate::front::mir) identity_accumulator: Vec<Option<usize>>,
    /// Receiver temp of a length read → the accumulator it borrows, for a
    /// builder-mode accumulator or one an append rebinds.
    pub(in crate::front::mir) length_accumulator: Vec<Option<usize>>,
    pub(in crate::front::mir) has_builder: bool,
    /// `alloc::fmt::format` dests, their `must_use` / move aliases, and the
    /// shared-ref temps of those: one `Ptr(STR)` (`rstr.py` `do_stringformat`;
    /// the #277 fmt collapsers rewrite the call to `ll_strconcat`, and an
    /// unrecognized call stays unregistered, so its subject never rtypes).
    pub(in crate::front::mir) format_str: Vec<bool>,
}

impl AccumulatorFacts {
    pub(in crate::front::mir) fn build(llbc: &Llbc, body: &Unstructured) -> Self {
        let n = body.locals.locals.len();
        let cache = ScanCache::new(n);
        cache.precompute_fresh(body, llbc);
        let mut builder_mode = vec![false; n];
        for c in 0..n {
            let fresh = cache.fresh.borrow()[c] == Some(true);
            if fresh {
                builder_mode[c] = is_builder_mode_accumulator(&cache, body, llbc, c);
            }
        }
        let owned_dests = owned_builder_dest_locals(body, llbc);
        let mut append_accumulator = vec![None; n];
        let mut length_accumulator = vec![None; n];
        let forward_blocks = forward_reachable_mask(llbc, body);
        for c in owned_dests.iter().copied() {
            let fresh = c < n && cache.fresh.borrow()[c] == Some(true);
            if !fresh {
                continue;
            }
            let Some(receivers) = clean_accumulator_ref_temps(&cache, body, llbc, c) else {
                continue;
            };
            let rebound = !receivers.is_empty();
            for rt in receivers {
                if let Some(slot) = append_accumulator.get_mut(rt)
                    && slot.is_none()
                {
                    *slot = Some(c);
                }
            }
            if !rebound && !builder_mode[c] {
                continue;
            }
            for (bb_idx, block) in body.body().iter().enumerate() {
                if !forward_blocks[bb_idx] {
                    continue;
                }
                for stmt in &block.statements {
                    if let Ok(StmtKind::Assign(place, Rvalue::Ref { place: source, .. })) =
                        stmt.stmt_kind_ref()
                        && matches!(source.kind, PlaceKind::Local(i) if i as usize == c)
                        && let PlaceKind::Local(rt) = place.kind
                        && ref_temp_is_sole_length_arg(body, llbc, rt as usize)
                        && let Some(slot) = length_accumulator.get_mut(rt as usize)
                    {
                        *slot = Some(c);
                    }
                }
            }
        }
        let mut append_piece_accumulator = vec![None; n];
        let mut identity_accumulator = vec![None; n];
        for c in owned_dests {
            if c >= n || !builder_mode[c] {
                continue;
            }
            for (bb_idx, block) in body.body().iter().enumerate() {
                if !forward_blocks[bb_idx] {
                    continue;
                }
                for stmt in &block.statements {
                    let Ok(StmtKind::Assign(place, Rvalue::Ref { place: source, .. })) =
                        stmt.stmt_kind_ref()
                    else {
                        continue;
                    };
                    if matches!(&source.kind, &PlaceKind::Local(i) if i as usize == c)
                        && let &PlaceKind::Local(direct_borrow) = &place.kind
                    {
                        if let Some(piece) =
                            append_piece_of_borrow(&cache, body, llbc, direct_borrow as usize)
                            && let Some(slot) = append_piece_accumulator.get_mut(piece)
                            && slot.is_none()
                        {
                            *slot = Some(c);
                        }
                        if let Some(id_arg) =
                            identity_view_of_borrow(&cache, body, llbc, direct_borrow as usize)
                            && let Some(slot) = identity_accumulator.get_mut(id_arg)
                            && slot.is_none()
                        {
                            *slot = Some(c);
                        }
                    }
                }
            }
        }
        let has_builder = graph_has_builder_accumulator(llbc, body, &builder_mode);
        let format_str = format_str_locals(body, llbc);
        Self {
            builder_mode,
            append_accumulator,
            append_piece_accumulator,
            identity_accumulator,
            length_accumulator,
            has_builder,
            format_str,
        }
    }
}

pub(in crate::front::mir) enum FormatStrDef {
    /// `alloc::fmt::format` call dest.
    Format,
    /// `must_use(move/copy M)` call dest, `Use(move/copy M)`, or shared `&M`:
    /// marked iff `M` is.
    Alias(usize),
}

/// `alloc::fmt::format` dests, their `must_use` / move aliases, and the
/// shared-ref temps of those. Body locals only (never the return place or a
/// parameter). Least fixpoint: a local is marked when it has at least one
/// def and every whole-local def is format / `must_use` of a marked local /
/// `Use` of a marked local / a shared `&` of a marked local. Any other
/// rvalue, call, or projected write declines the local. A non-Shared borrow
/// of a local (or a projection of it) also declines it: a mutable borrow can
/// change the value without a def of the local (`String::push_str(&mut s)`).
/// Blocks off the forward-reachable set (`on_unwind` cleanup) are skipped, as in `local_def_counts`.
pub(in crate::front::mir) fn format_str_locals(body: &Unstructured, llbc: &Llbc) -> Vec<bool> {
    let n = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let mut defs: Vec<Vec<FormatStrDef>> = (0..n).map(|_| Vec::new()).collect();
    let mut declined = vec![false; n];
    let mut saw_format = false;
    let decline_place = |declined: &mut [bool], place: &Place| {
        if let Some(local) = place_root_local(place)
            && local < n
        {
            declined[local] = true;
        }
    };
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                continue;
            };
            if let Rvalue::Ref {
                place: src, kind, ..
            } = rvalue
                && kind.as_str() != Some("Shared")
            {
                decline_place(&mut declined, src);
            }
            match &place.kind {
                PlaceKind::Local(dest) => {
                    let dest = *dest as usize;
                    if dest >= n {
                        continue;
                    }
                    match format_str_rvalue_def(rvalue) {
                        Some(FormatStrDef::Format) => {
                            saw_format = true;
                            defs[dest].push(FormatStrDef::Format);
                        }
                        Some(alias) => defs[dest].push(alias),
                        None => declined[dest] = true,
                    }
                }
                PlaceKind::Projection(..) => decline_place(&mut declined, place),
                _ => {}
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) {
            match &call.dest.kind {
                PlaceKind::Local(dest) => {
                    let dest = *dest as usize;
                    if dest >= n {
                        continue;
                    }
                    match format_str_call_def(call, llbc) {
                        Some(FormatStrDef::Format) => {
                            saw_format = true;
                            defs[dest].push(FormatStrDef::Format);
                        }
                        Some(alias) => defs[dest].push(alias),
                        None => declined[dest] = true,
                    }
                }
                PlaceKind::Projection(..) => decline_place(&mut declined, &call.dest),
                _ => {}
            }
        }
    }
    if !saw_format {
        return vec![false; n];
    }
    let mut marked = vec![false; n];
    let mut changed = true;
    while changed {
        changed = false;
        for local in arg_count + 1..n {
            if marked[local] || declined[local] || defs[local].is_empty() {
                continue;
            }
            if defs[local].iter().all(|d| match d {
                FormatStrDef::Format => true,
                FormatStrDef::Alias(m) => marked.get(*m).copied() == Some(true),
            }) {
                marked[local] = true;
                changed = true;
            }
        }
    }
    marked
}

pub(in crate::front::mir) fn format_str_rvalue_def(rvalue: &Rvalue) -> Option<FormatStrDef> {
    match rvalue {
        Rvalue::Use(op, _) => operand_local(Some(op)).map(FormatStrDef::Alias),
        Rvalue::Ref { place, kind, .. } => {
            if kind.as_str() != Some("Shared") {
                return None;
            }
            match place.kind {
                PlaceKind::Local(m) => Some(FormatStrDef::Alias(m as usize)),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn format_str_call_def(
    call: &CallPayload,
    llbc: &Llbc,
) -> Option<FormatStrDef> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let np = fd.item_meta.name_path_str();
    let segs: Vec<String> = np.split("::").map(str::to_string).collect();
    if fmt_path_ends_with(&segs, &["fmt", "format"]) {
        return Some(FormatStrDef::Format);
    }
    if np == "core::hint::must_use" && call.args.len() == 1 {
        return operand_local(call.args.first()).map(FormatStrDef::Alias);
    }
    None
}

/// Whether a builder borrow temp is used exactly once in the selected role of
/// a recognised append (`accumulator == true` selects the receiver, false the
/// appended piece) and nowhere else.  A temp that also escapes declines.
pub(in crate::front::mir) fn ref_temp_is_sole_append_arg(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
    accumulator: bool,
) -> bool {
    let slot = usize::from(accumulator);
    if rt < cache.n()
        && let Some(hit) = cache.sole.borrow()[rt][slot]
    {
        return hit;
    }
    let mut selected = 0usize;
    let mut other = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            match st.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    let (mut derefs, mut others) = (0usize, 0usize);
                    scan_rvalue_dest_ref(rvalue, rt, &mut derefs, &mut others);
                    other += derefs + others;
                    // A write through a projection of `rt` (`*rt = v`) reads
                    // `rt`; a bare `rt := ..` def does not.
                    if matches!(&place.kind, PlaceKind::Projection(..))
                        && place_references_local(place, rt)
                    {
                        other += 1;
                    }
                }
                Ok(StmtKind::Assert(a)) if operand_reads_local(&a.cond, rt) => {
                    other += 1;
                }
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                let selected_idx = match &call.func {
                    CallFunc::Regular(reg) => str_builder_append_args(llbc, reg)
                        .map(|(acc, piece)| if accumulator { acc } else { piece }),
                    _ => None,
                };
                if let CallFunc::Dynamic(op, _) = &call.func
                    && operand_reads_local(op, rt)
                {
                    other += 1;
                }
                for (i, arg) in call.args.iter().enumerate() {
                    if operand_reads_local(arg, rt) {
                        if selected_idx == Some(i) {
                            selected += 1;
                        } else {
                            other += 1;
                        }
                    }
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                if operand_reads_local(discr, rt) {
                    other += 1;
                }
            }
            Ok(TermKind::Assert { assert, .. }) if operand_reads_local(&assert.cond, rt) => {
                other += 1;
            }
            _ => {}
        }
    }
    let result = selected == 1 && other == 0;
    if rt < cache.n() {
        cache.sole.borrow_mut()[rt][slot] = Some(result);
    }
    result
}

/// Given an owned single-def `Wtf8Buf` / `String` accumulator local
/// `c`, return its append-receiver temps if every use of `c` is append-safe,
/// else `None`.  Append-safe uses: its single definition; a borrow `_r := &(mut) c`
/// that reaches an append accumulator argument ([`append_receiver_of_borrow`],
/// directly or through a single two-phase reborrow); a Shared borrow that is
/// the sole argument of a string-family identity (`as_bytes` / `deref` /
/// `as_str`, [`identity_view_of_borrow`]) — a terminal `ll_build` read
/// (`AbstractStringBuilderRepr.rtype_method_build`); a `mem::take(&mut c)`
/// borrow ([`take_receiver_of_borrow`], including the two-phase reborrow
/// `take` uses) — `old = place; place = empty`; a borrow read only for its
/// length ([`ref_temp_is_sole_length_arg`]); or a bare `move c`
/// (ownership transfer of the complete accumulated string).  Any other use — a
/// `copy`, a projection read/write (`c.field` / `*c`), `&c.field`, `Len`/
/// `Discriminant`, an opaque `escape(&c)`, or `c` in an assert / switch — is an
/// out-of-band access the functional model cannot track, so the whole local
/// declines.  The returned temps are the call-argument locals the append arm
/// resolves against ([`append_accumulator_of_arg_temp`]), which for a
/// reborrowed `&mut` argument is the reborrow, not the direct borrow. Identity
/// and take temps are accepted but not returned: they are not append receivers.
pub(in crate::front::mir) fn clean_accumulator_ref_temps(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> Option<Vec<usize>> {
    if c < cache.n()
        && let Some(hit) = cache.clean.borrow()[c].clone()
    {
        return hit;
    }
    let result = clean_accumulator_ref_temps_scan(cache, body, llbc, c);
    if c < cache.n() {
        cache.clean.borrow_mut()[c] = Some(result.clone());
    }
    result
}

pub(in crate::front::mir) fn clean_accumulator_ref_temps_scan(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> Option<Vec<usize>> {
    let mut ref_temps: Vec<usize> = Vec::new();
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            match st.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    // A write into `c`'s storage through a projection
                    // (`*c = ..` / `c.field = ..`) mutates the buffer
                    // out-of-band.
                    if matches!(&place.kind, PlaceKind::Projection(..))
                        && place_references_local(place, c)
                    {
                        return None;
                    }
                    match rvalue {
                        Rvalue::Ref { place: rp, .. } | Rvalue::RawPtr { place: rp, .. } => {
                            if matches!(&rp.kind, &PlaceKind::Local(i) if i as usize == c) {
                                let &PlaceKind::Local(r) = &place.kind else {
                                    return None; // borrow assigned into a projection
                                };
                                ref_temps.push(r as usize);
                            } else if place_references_local(rp, c) {
                                return None; // `&c.field` / `&*c` — escape
                            }
                        }
                        Rvalue::Len(p) | Rvalue::Discriminant(p) => {
                            if place_references_local(p, c) {
                                return None;
                            }
                        }
                        Rvalue::Use(op, _)
                        | Rvalue::UnaryOp(_, op)
                        | Rvalue::Cast(_, op, _)
                        | Rvalue::Repeat { operand: op, .. }
                        | Rvalue::ShallowInitBox(op, _) => {
                            if c_operand_kind(op, c) == Some(false) {
                                return None;
                            }
                        }
                        Rvalue::BinaryOp(_, l, r) => {
                            if c_operand_kind(l, c) == Some(false)
                                || c_operand_kind(r, c) == Some(false)
                            {
                                return None;
                            }
                        }
                        Rvalue::Aggregate(_, ops) => {
                            if ops.iter().any(|op| c_operand_kind(op, c) == Some(false)) {
                                return None;
                            }
                        }
                        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => {}
                    }
                }
                Ok(StmtKind::Assert(a)) => {
                    if c_operand_kind(&a.cond, c).is_some() {
                        return None;
                    }
                }
                Ok(StmtKind::PlaceMention(_))
                | Ok(StmtKind::StorageLive(_))
                | Ok(StmtKind::StorageDead(_))
                | Ok(StmtKind::Borrowck(_))
                | Ok(StmtKind::Unknown) => {}
                Err(_) => return None,
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                if let CallFunc::Dynamic(op, _) = &call.func
                    && c_operand_kind(op, c).is_some()
                {
                    return None;
                }
                // `move c` into a call transfers the complete string (sound);
                // a `copy` or projected reference declines.
                if call
                    .args
                    .iter()
                    .any(|a| c_operand_kind(a, c) == Some(false))
                {
                    return None;
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                if c_operand_kind(discr, c).is_some() {
                    return None;
                }
            }
            Ok(TermKind::Assert { assert, .. }) if c_operand_kind(&assert.cond, c).is_some() => {
                return None;
            }
            _ => {}
        }
    }
    let mut receivers = Vec::with_capacity(ref_temps.len());
    for &rt in &ref_temps {
        if let Some(receiver) = append_receiver_of_borrow(cache, body, llbc, rt) {
            receivers.push(receiver);
        } else if append_piece_of_borrow(cache, body, llbc, rt).is_none()
            && identity_view_of_borrow(cache, body, llbc, rt).is_none()
            && take_receiver_of_borrow(body, llbc, rt).is_none()
            && !ref_temp_is_sole_length_arg(body, llbc, rt)
        {
            return None;
        }
    }
    Some(receivers)
}

/// Whether a call left residual may change the buffer of owned string local
/// `c` in place: a non-Shared borrow of `c`, or of a local the whole value
/// moves into, that neither the append model
/// ([`append_accumulator_of_arg_temp`]) nor `mem::take` rebinds.  Such a
/// buffer has no `rstr.py` counterpart, `STR` being immutable, so its
/// constructor is not the constant `""`: the callee writes behind the
/// constant and every later read would still fold to it.
pub(in crate::front::mir) fn str_buffer_is_mutated_in_place(
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> bool {
    let cache = ScanCache::new(body.locals.locals.len());
    cache.precompute_fresh(body, llbc);
    let forward_blocks = forward_reachable_mask(llbc, body);
    let mut pending = vec![c];
    let mut seen = vec![false; body.locals.locals.len()];
    while let Some(local) = pending.pop() {
        if std::mem::replace(&mut seen[local], true) {
            continue;
        }
        let rebound = is_rebound_accumulator(&cache, body, llbc, local);
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for st in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                    continue;
                };
                match rvalue {
                    Rvalue::Ref {
                        place: source,
                        kind,
                        ..
                    } => {
                        let taken = matches!(place.kind, PlaceKind::Local(rt)
                            if take_receiver_of_borrow(body, llbc, rt as usize).is_some());
                        if place_references_local(source, local)
                            && kind.as_str() != Some("Shared")
                            && !rebound
                            && !taken
                        {
                            return true;
                        }
                    }
                    Rvalue::RawPtr { place: source, .. } => {
                        if place_references_local(source, local) && !rebound {
                            return true;
                        }
                    }
                    Rvalue::Use(op, _) => {
                        if c_operand_kind(op, local) == Some(true)
                            && let PlaceKind::Local(dest) = place.kind
                        {
                            pending.push(dest as usize);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Whether lowering rebinds string local `c` at every append instead of
/// handing its address to a residual call: a fresh accumulator whose borrows
/// are all modelled ([`clean_accumulator_ref_temps`]).
pub(in crate::front::mir) fn is_rebound_accumulator(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> bool {
    is_fresh_str_builder(cache, body, llbc, c)
        && clean_accumulator_ref_temps(cache, body, llbc, c).is_some()
}

/// Whether the constructor `reg` defining owned string local `c` leaves a
/// `Ptr(STR)` in every read of `c`: a builder, whose reads are `ll_build`
/// (`rbuilder.py` `AbstractStringBuilderRepr.rtype_method_build`), or an
/// empty string no residual call writes in place, which is born as `""`.
/// Call lowering takes the same two arms.
pub(in crate::front::mir) fn str_buffer_ctor_is_rstr(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    reg: &RegularCall,
    dest_ty: &TyRef,
    c: usize,
) -> bool {
    (str_builder_ctor_leaf(llbc, reg).is_some()
        && is_builder_mode_accumulator(cache, body, llbc, c))
        || (regular_call_is_string_family_default(llbc, reg, dest_ty)
            && !str_buffer_is_mutated_in_place(body, llbc, c))
}

/// Whether `call` is `core::mem::take` / `std::mem::take` of one argument.
pub(in crate::front::mir) fn is_mem_take_call(llbc: &Llbc, call: &CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    if call.args.len() != 1 {
        return false;
    }
    let Some(name) = regular_call_name_path(reg, llbc) else {
        return false;
    };
    matches!(name.rsplit("::").next(), Some("take"))
        && (name.starts_with("core::mem::") || name.starts_with("std::mem::"))
}

/// Whether borrow temp `rt` is used exactly once as the sole argument of
/// `mem::take` and nowhere else.
pub(in crate::front::mir) fn ref_temp_is_sole_take_arg(
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> bool {
    ref_temp_is_sole_first_arg(body, llbc, rt, |call| is_mem_take_call(llbc, call))
}

/// Resolve a direct `&(mut) acc` borrow temp `rt` to the temp actually
/// passed as `mem::take`'s argument.  Method-autoref `take(&mut acc)`
/// reaches the call as `rt`; a two-phase reborrow
/// (`rt := &mut acc; recv := &TwoPhaseMut *rt`) is the same walk
/// [`append_receiver_of_borrow`] uses for an explicit `&mut buf`
/// append.  Accepted by [`clean_accumulator_ref_temps`] like an identity
/// view: the borrow does not disqualify the accumulator and is not an
/// append receiver.
pub(in crate::front::mir) fn take_receiver_of_borrow(
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> Option<usize> {
    if ref_temp_is_sole_take_arg(body, llbc, rt) {
        return Some(rt);
    }
    let mut recv: Option<usize> = None;
    let mut other = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            match st.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if let Rvalue::Ref { place: rp, .. } | Rvalue::RawPtr { place: rp, .. } = rvalue
                        && place_is_immediate_deref_of(rp, rt)
                    {
                        let &PlaceKind::Local(r) = &place.kind else {
                            return None;
                        };
                        if recv.replace(r as usize).is_some() {
                            return None;
                        }
                        continue;
                    }
                    let (mut derefs, mut others) = (0usize, 0usize);
                    scan_rvalue_dest_ref(rvalue, rt, &mut derefs, &mut others);
                    other += derefs + others;
                    if matches!(&place.kind, PlaceKind::Projection(..))
                        && place_references_local(place, rt)
                    {
                        other += 1;
                    }
                }
                Ok(StmtKind::Assert(a)) if operand_reads_local(&a.cond, rt) => {
                    other += 1;
                }
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                if let CallFunc::Dynamic(op, _) = &call.func
                    && operand_reads_local(op, rt)
                {
                    other += 1;
                }
                if call.args.iter().any(|a| operand_reads_local(a, rt)) {
                    other += 1;
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                if operand_reads_local(discr, rt) {
                    other += 1;
                }
            }
            Ok(TermKind::Assert { assert, .. }) if operand_reads_local(&assert.cond, rt) => {
                other += 1;
            }
            _ => {}
        }
    }
    let recv = recv?;
    if other != 0 {
        return None;
    }
    ref_temp_is_sole_take_arg(body, llbc, recv).then_some(recv)
}

/// Whether `call` is a 1-arg string-family identity: `as_bytes` / `bytes`,
/// `as_str` / `as_str_unchecked` / `as_ref` / `borrow`, or string-family
/// `deref` / `deref_mut`.  Same leaves as the identity arms in call
/// lowering; a Shared borrow of a builder that is the sole argument of
/// one of these is an `ll_build` (`AbstractStringBuilderRepr.rtype_method_build`),
/// not an escape.
pub(in crate::front::mir) fn is_string_identity_call(llbc: &Llbc, call: &CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    if call.args.len() != 1 {
        return false;
    }
    let Some(first_ty) = operand_tyref(&call.args[0]) else {
        return false;
    };
    if !tyref_is_string_family(first_ty, llbc) {
        return false;
    }
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    let Some(fd) = llbc.fn_by_id(*id) else {
        return false;
    };
    let np = fd.item_meta.name_path_str();
    if is_as_view_noop(llbc, reg, Some(first_ty), &call.dest.ty) {
        return true;
    }
    match np.rsplit("::").next() {
        // A Rust-heap `String` receiver keeps the `as_bytes` identity for
        // len / eq / iteration consumers; a window dest reads the words of
        // its header (`lower_window_dest_call`).
        Some("as_bytes") => true,
        Some("bytes") if np.contains("str") => true,
        Some(leaf @ ("as_ref" | "as_str" | "as_str_unchecked" | "borrow")) => {
            tyref_strips_to_str(&call.dest.ty, llbc)
                || is_as_ref_byte_view(Some(leaf), &call.dest.ty, llbc)
        }
        Some("deref" | "deref_mut") => tyref_is_string_family(&call.dest.ty, llbc),
        _ => false,
    }
}

/// Whether borrow temp `rt` is used exactly once as the first argument of a
/// call `selects` accepts and nowhere else.
pub(in crate::front::mir) fn ref_temp_is_sole_first_arg(
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
    selects: impl Fn(&CallPayload) -> bool,
) -> bool {
    let mut selected = 0usize;
    let mut other = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            match st.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    let (mut derefs, mut others) = (0usize, 0usize);
                    scan_rvalue_dest_ref(rvalue, rt, &mut derefs, &mut others);
                    other += derefs + others;
                    if matches!(&place.kind, PlaceKind::Projection(..))
                        && place_references_local(place, rt)
                    {
                        other += 1;
                    }
                }
                Ok(StmtKind::Assert(a)) if operand_reads_local(&a.cond, rt) => {
                    other += 1;
                }
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                if let CallFunc::Dynamic(op, _) = &call.func
                    && operand_reads_local(op, rt)
                {
                    other += 1;
                }
                let selected_call = selects(call);
                for (i, arg) in call.args.iter().enumerate() {
                    if operand_reads_local(arg, rt) {
                        if selected_call && i == 0 {
                            selected += 1;
                        } else {
                            other += 1;
                        }
                    }
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                if operand_reads_local(discr, rt) {
                    other += 1;
                }
            }
            Ok(TermKind::Assert { assert, .. }) if operand_reads_local(&assert.cond, rt) => {
                other += 1;
            }
            _ => {}
        }
    }
    selected == 1 && other == 0
}

/// The leaf of a `String` / `Wtf8Buf` length read: `len`, or `is_empty`,
/// which is `len == 0`.  On a builder it is `StringBuilder.getlength()`
/// (`rstring.py`), which does not end the building.
pub(in crate::front::mir) fn str_builder_length_leaf(
    llbc: &Llbc,
    reg: &RegularCall,
) -> Option<&'static str> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let leaf = match fd.item_meta.name_path_str().rsplit("::").next()? {
        "len" => "len",
        "is_empty" => "is_empty",
        _ => return None,
    };
    is_str_builder_owner(deref_impl_owner_leaf(llbc, fd).as_deref()).then_some(leaf)
}

/// Whether borrow temp `rt` is the receiver of one length read
/// ([`str_builder_length_leaf`]) and nothing else.
pub(in crate::front::mir) fn ref_temp_is_sole_length_arg(
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> bool {
    ref_temp_is_sole_first_arg(body, llbc, rt, |call| {
        matches!(&call.func, CallFunc::Regular(reg)
            if str_builder_length_leaf(llbc, reg).is_some())
    })
}

/// Resolve a Shared/`&` borrow of an owned `Wtf8Buf` / `String` to the temp
/// actually passed as the sole argument of a string-family identity
/// (`as_bytes` / `deref` / `as_str`).  Walks the same reference/coercion
/// shells [`append_piece_of_borrow`] walks (`&Wtf8Buf` → `Deref` → `&Wtf8`
/// → `as_bytes`).  The identity is `ll_build`
/// (`AbstractStringBuilderRepr.rtype_method_build`): the builder is one
/// value, and this read materialises the finished string.
pub(in crate::front::mir) fn identity_view_of_borrow(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> Option<usize> {
    if rt < cache.n()
        && let Some(hit) = cache.identity.borrow()[rt]
    {
        return hit;
    }
    let result = (|| {
        let mut current = rt;
        for _ in 0..ALIAS_WALK_HOPS {
            if ref_temp_is_sole_first_arg(body, llbc, current, |call| {
                is_string_identity_call(llbc, call)
            }) {
                return Some(current);
            }
            current = sole_string_alias_successor(cache, body, llbc, current)?;
        }
        None
    })();
    if rt < cache.n() {
        cache.identity.borrow_mut()[rt] = Some(result);
    }
    result
}

/// Resolve a direct `&(mut) buf` borrow temp `rt` to the temp actually passed
/// as the append's accumulator argument.  A method-autoref receiver
/// (`buf.push(ch)` / `buf.push_str(s)`) reaches the call unchanged, so `rt` is
/// itself the sole
/// append receiver.  An explicit `&mut buf` argument (`Wtf8Piece::push_onto(&s,
/// &mut buf)`) is a two-phase reborrow — `rt := &Mut buf; recv := &TwoPhaseMut
/// *rt` — so the call receives `recv` instead; accept it when `rt`'s only use
/// is that single reborrow and `recv` is itself a sole append receiver.  The
/// returned temp is the call's accumulator-argument local the append arm
/// resolves against ([`append_accumulator_of_arg_temp`]).
pub(in crate::front::mir) fn append_receiver_of_borrow(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> Option<usize> {
    append_arg_of_borrow(cache, body, llbc, rt, true)
}

/// [`append_receiver_of_borrow`]'s twin for the appended PIECE: walk the
/// reference/coercion shells the lowered string model aliases away
/// ([`sole_string_alias_successor`]) until one of them is the sole
/// non-accumulator argument of an append call, and return that temp.
///
/// The walk is bounded because it is a walk over MIR temps and nothing
/// proves the alias chain acyclic; eight hops is far past every chain the
/// real LLBC produces (`&Wtf8Buf` -> `&Wtf8` -> `&str` is three), and a
/// chain longer than that simply declines the builder lift and leaves the
/// residual — the same fail-safe every recognizer in this file takes.
pub(in crate::front::mir) fn append_piece_of_borrow(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> Option<usize> {
    if rt < cache.n()
        && let Some(hit) = cache.piece.borrow()[rt]
    {
        return hit;
    }
    let result = (|| {
        let mut current = rt;
        for _ in 0..ALIAS_WALK_HOPS {
            if ref_temp_is_sole_append_arg(cache, body, llbc, current, false) {
                return Some(current);
            }
            current = sole_string_alias_successor(cache, body, llbc, current)?;
        }
        None
    })();
    if rt < cache.n() {
        cache.piece.borrow_mut()[rt] = Some(result);
    }
    result
}

/// Hop budget for a reference/coercion alias walk over MIR temps.  See
/// [`append_piece_of_borrow`] for why it is bounded and why eight.
pub(in crate::front::mir) const ALIAS_WALK_HOPS: usize = 8;

/// Follow one Rust reference/coercion shell which the lowered string value
/// model aliases away: an immediate reborrow, or `Deref::deref` between two
/// string-family types.  The source temp must have exactly this one use.
pub(in crate::front::mir) fn sole_string_alias_successor(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    source: usize,
) -> Option<usize> {
    if source < cache.n()
        && let Some(hit) = cache.alias.borrow()[source]
    {
        return hit;
    }
    let result = sole_string_alias_successor_scan(body, llbc, source);
    if source < cache.n() {
        cache.alias.borrow_mut()[source] = Some(result);
    }
    result
}

pub(in crate::front::mir) fn sole_string_alias_successor_scan(
    body: &Unstructured,
    llbc: &Llbc,
    source: usize,
) -> Option<usize> {
    fn record(slot: &mut Option<usize>, other: &mut usize, candidate: usize) {
        if slot.replace(candidate).is_some() {
            *other += 1;
        }
    }
    let mut successor: Option<usize> = None;
    let mut other = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if let Rvalue::Ref { place: inner, .. } | Rvalue::RawPtr { place: inner, .. } =
                        rvalue
                        && place_is_immediate_deref_of(inner, source)
                    {
                        if let &PlaceKind::Local(dest) = &place.kind {
                            record(&mut successor, &mut other, dest as usize);
                        } else {
                            other += 1;
                        }
                        continue;
                    }
                    let (mut derefs, mut others) = (0usize, 0usize);
                    scan_rvalue_dest_ref(rvalue, source, &mut derefs, &mut others);
                    other += derefs + others;
                    if matches!(&place.kind, PlaceKind::Projection(..))
                        && place_references_local(place, source)
                    {
                        other += 1;
                    }
                }
                Ok(StmtKind::Assert(assert)) => {
                    other += usize::from(operand_reads_local(&assert.cond, source));
                }
                _ => {}
            }
        }
        match block.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                let reads = call
                    .args
                    .iter()
                    .filter(|arg| operand_reads_local(arg, source))
                    .count();
                let string_deref = if reads == 1 && call.args.len() == 1 {
                    matches!(&call.func, CallFunc::Regular(reg) if is_deref_call(reg, llbc))
                        && operand_tyref(&call.args[0])
                            .is_some_and(|ty| tyref_is_string_value(ty, llbc))
                        && tyref_is_string_value(&call.dest.ty, llbc)
                } else {
                    false
                };
                if string_deref {
                    if let &PlaceKind::Local(dest) = &call.dest.kind {
                        record(&mut successor, &mut other, dest as usize);
                    } else {
                        other += 1;
                    }
                } else {
                    other += reads;
                }
                if let CallFunc::Dynamic(op, _) = &call.func {
                    other += usize::from(operand_reads_local(op, source));
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                other += usize::from(operand_reads_local(discr, source));
            }
            Ok(TermKind::Assert { assert, .. }) => {
                other += usize::from(operand_reads_local(&assert.cond, source));
            }
            _ => {}
        }
    }
    (other == 0).then_some(successor?)
}

/// The shared body behind [`append_receiver_of_borrow`] (`accumulator =
/// true`) and its piece-side caller: return `rt` when it already is the
/// selected append argument, else the single temp that borrows it and is.
/// More than one such borrower is ambiguous and declines.
pub(in crate::front::mir) fn append_arg_of_borrow(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
    accumulator: bool,
) -> Option<usize> {
    let slot = usize::from(accumulator);
    if rt < cache.n()
        && let Some(hit) = cache.arg_of.borrow()[rt][slot]
    {
        return hit;
    }
    let result = append_arg_of_borrow_scan(cache, body, llbc, rt, accumulator);
    if rt < cache.n() {
        cache.arg_of.borrow_mut()[rt][slot] = Some(result);
    }
    result
}

pub(in crate::front::mir) fn append_arg_of_borrow_scan(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
    accumulator: bool,
) -> Option<usize> {
    let is_selected =
        |candidate| ref_temp_is_sole_append_arg(cache, body, llbc, candidate, accumulator);
    if is_selected(rt) {
        return Some(rt);
    }
    let mut recv: Option<usize> = None;
    let mut other = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            match st.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if let Rvalue::Ref { place: rp, .. } | Rvalue::RawPtr { place: rp, .. } = rvalue
                        && place_is_immediate_deref_of(rp, rt)
                    {
                        let &PlaceKind::Local(r) = &place.kind else {
                            return None; // reborrow assigned into a projection
                        };
                        if recv.replace(r as usize).is_some() {
                            return None; // more than one reborrow of `rt`
                        }
                        continue;
                    }
                    let (mut derefs, mut others) = (0usize, 0usize);
                    scan_rvalue_dest_ref(rvalue, rt, &mut derefs, &mut others);
                    other += derefs + others;
                    if matches!(&place.kind, PlaceKind::Projection(..))
                        && place_references_local(place, rt)
                    {
                        other += 1;
                    }
                }
                Ok(StmtKind::Assert(a)) if operand_reads_local(&a.cond, rt) => {
                    other += 1;
                }
                _ => {}
            }
        }
        // `rt` is consumed by the reborrow statement; it must not reach any
        // terminator (the append call receives `recv`, not `rt`).
        match bb.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                if let CallFunc::Dynamic(op, _) = &call.func
                    && operand_reads_local(op, rt)
                {
                    other += 1;
                }
                if call.args.iter().any(|a| operand_reads_local(a, rt)) {
                    other += 1;
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                if operand_reads_local(discr, rt) {
                    other += 1;
                }
            }
            Ok(TermKind::Assert { assert, .. }) if operand_reads_local(&assert.cond, rt) => {
                other += 1;
            }
            _ => {}
        }
    }
    let recv = recv?;
    if other != 0 {
        return None;
    }
    is_selected(recv).then_some(recv)
}

/// Whether MIR local `c` is an owned functional-concat accumulator: not
/// local 0, not a parameter, declared as a by-value `Wtf8Buf` or `String`,
/// and defined exactly once — by a constructor, by any other call, or by a
/// move out of a `?` `Continue` payload.  A second definition, a reference
/// or raw-pointer type, or a parameter keeps its residual.  Rust ownership
/// of that single definition means the local is not aliased, so rebinding
/// it as `ll_strconcat` is sound.
pub(in crate::front::mir) fn is_fresh_str_builder(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> bool {
    if c < cache.n()
        && let Some(hit) = cache.fresh.borrow()[c]
    {
        return hit;
    }
    let def = unique_local_defs(llbc, body).get(c).copied();
    let result = owned_single_def_builder(body, llbc, c, def);
    if c < cache.n() {
        cache.fresh.borrow_mut()[c] = Some(result);
    }
    result
}

/// Resolve the accumulator local a recognised append rebinds, given the MIR
/// local `rt` passed as the append's accumulator argument (`push` / `push_str` /
/// `push_wtf8` receiver, or `Wtf8Piece::push_onto` `&mut buf` argument).  `rt`
/// borrows the accumulator directly (method autoref) or through a single
/// two-phase reborrow; the owning `buf` is the owned single-def `Wtf8Buf` /
/// `String` ([`owned_builder_dest_locals`]) whose every borrow feeds such an
/// append and whose append-receiver set ([`clean_accumulator_ref_temps`])
/// contains `rt`.  Lowering records the answer for every local once per body;
/// the append arm reads that table and rebinds `buf`'s slot to
/// `ll_strconcat(buf, piece)`.
pub(in crate::front::mir) fn append_accumulator_of_arg_temp(
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> Option<usize> {
    // Only an owned single-def `Wtf8Buf` / `String` past the parameters can
    // pass [`is_fresh_str_builder`] ([`owned_builder_dest_locals`], which
    // already excludes local 0 and the parameters), and a ref-temp borrows
    // exactly one local so at most one accumulator's receiver set contains
    // `rt`; check those candidates instead of every local — dropping the
    // `n_locals` factor — and first-match order is therefore irrelevant.
    //
    // Call lowering reads the per-body [`AccumulatorFacts`] table. This scan
    // remains for an index outside that table.
    let cache = ScanCache::new(body.locals.locals.len());
    cache.precompute_fresh(body, llbc);
    owned_builder_dest_locals(body, llbc)
        .into_iter()
        .find(|&c| {
            is_fresh_str_builder(&cache, body, llbc, c)
                && clean_accumulator_ref_temps(&cache, body, llbc, c)
                    .is_some_and(|receivers| receivers.contains(&rt))
        })
}

/// Resolve a shared-borrow temp used as an append piece to the completed
/// inner builder it borrows.  Membership is proven from the MIR definition of
/// `rt` and the same single-use append-piece test accepted by
/// [`clean_accumulator_ref_temps`].
///
/// Call lowering reads the per-body [`AccumulatorFacts`] table. This scan
/// remains for an index outside that table.
pub(in crate::front::mir) fn append_piece_accumulator_of_arg_temp(
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> Option<usize> {
    let cache = ScanCache::new(body.locals.locals.len());
    cache.precompute_fresh(body, llbc);
    let forward_blocks = forward_reachable_mask(llbc, body);
    for candidate in owned_builder_dest_locals(body, llbc) {
        if !is_builder_mode_accumulator(&cache, body, llbc, candidate) {
            continue;
        }
        for (bb_idx, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(place, Rvalue::Ref { place: source, .. })) =
                    stmt.stmt_kind_ref()
                else {
                    continue;
                };
                if matches!(source.kind, PlaceKind::Local(i) if i as usize == candidate)
                    && let PlaceKind::Local(direct_borrow) = place.kind
                    && append_piece_of_borrow(&cache, body, llbc, direct_borrow as usize)
                        == Some(rt)
                {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Resolve a string-family identity argument temp to the builder-mode
/// accumulator it borrows.  Membership is the MIR definition of `rt` as a
/// whole-local borrow of that accumulator whose [`identity_view_of_borrow`]
/// is `rt` itself (or a successor the identity arm actually consumes).
///
/// Call lowering reads the per-body [`AccumulatorFacts`] table. This scan
/// remains for an index outside that table.
pub(in crate::front::mir) fn identity_accumulator_of_arg_temp(
    body: &Unstructured,
    llbc: &Llbc,
    rt: usize,
) -> Option<usize> {
    let cache = ScanCache::new(body.locals.locals.len());
    cache.precompute_fresh(body, llbc);
    let forward_blocks = forward_reachable_mask(llbc, body);
    for candidate in owned_builder_dest_locals(body, llbc) {
        if !is_builder_mode_accumulator(&cache, body, llbc, candidate) {
            continue;
        }
        for (bb_idx, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(place, Rvalue::Ref { place: source, .. })) =
                    stmt.stmt_kind_ref()
                else {
                    continue;
                };
                if matches!(source.kind, PlaceKind::Local(i) if i as usize == candidate)
                    && let PlaceKind::Local(direct_borrow) = place.kind
                    && identity_view_of_borrow(&cache, body, llbc, direct_borrow as usize)
                        == Some(rt)
                {
                    return Some(candidate);
                }
            }
        }
    }
    None
}

/// Count the terminal consumptions of a fresh accumulator local `c`.
/// [`clean_accumulator_ref_temps`] already proves every other use of `c`
/// is the ctor def, an append borrow, a string-family identity view, a
/// length read (`getlength`, no materialisation), or a `mem::take`, so each `move c`, each inner-builder append piece, each
/// identity-view borrow (`as_bytes` / `deref` / `as_str`), and each
/// `mem::take` is a terminal materialisation of the finished string — the
/// point where a real builder must run `ll_build`
/// (`AbstractStringBuilderRepr.rtype_method_build`).  Exclusive-branch
/// identity views are several such points; sequential `build()` is valid
/// on one `StringBuilder`.  See [`is_builder_mode_accumulator`].
// wired into the ctor/append/terminal arms in this change
pub(in crate::front::mir) fn accumulator_materialization_site_count(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> usize {
    if c < cache.n()
        && let Some(hit) = cache.material.borrow()[c]
    {
        return hit;
    }
    let is_move = |op: &Operand| c_operand_kind(op, c) == Some(true);
    let mut moves = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            if let Ok(StmtKind::Assign(_, rvalue)) = st.stmt_kind_ref() {
                if let Rvalue::Ref { place: source, .. } = rvalue
                    && matches!(&source.kind, &PlaceKind::Local(i) if i as usize == c)
                    && let Ok(StmtKind::Assign(place, _)) = st.stmt_kind_ref()
                    && let &PlaceKind::Local(rt) = &place.kind
                    && (append_piece_of_borrow(cache, body, llbc, rt as usize).is_some()
                        || identity_view_of_borrow(cache, body, llbc, rt as usize).is_some()
                        || take_receiver_of_borrow(body, llbc, rt as usize).is_some())
                {
                    moves += 1;
                }
                match rvalue {
                    Rvalue::Use(op, _)
                    | Rvalue::UnaryOp(_, op)
                    | Rvalue::Cast(_, op, _)
                    | Rvalue::Repeat { operand: op, .. }
                    | Rvalue::ShallowInitBox(op, _) => {
                        if is_move(op) {
                            moves += 1;
                        }
                    }
                    Rvalue::BinaryOp(_, l, r) => {
                        moves += usize::from(is_move(l)) + usize::from(is_move(r));
                    }
                    Rvalue::Aggregate(_, ops) => {
                        for op in ops {
                            if is_move(op) {
                                moves += 1;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) {
            for a in &call.args {
                if is_move(a) {
                    moves += 1;
                }
            }
        }
    }
    if c < cache.n() {
        cache.material.borrow_mut()[c] = Some(moves);
    }
    moves
}

/// The [`is_str_builder_ctor`] leaf that is the unique definition of local
/// `c`, or `None`.  [`is_fresh_str_builder`] no longer requires a
/// constructor: a call result or a `?` payload move is one definition of an
/// owned buffer.  Builder mode still does, because the ctor rewrite arm
/// replaces that defining call with `__majit_stringbuilder_new`.
pub(in crate::front::mir) fn single_def_str_builder_ctor(
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> Option<&'static str> {
    let mut defs = 0usize;
    let mut ctor = None;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for st in &bb.statements {
            if let Ok(StmtKind::Assign(place, _)) = st.stmt_kind_ref()
                && matches!(place.kind, PlaceKind::Local(i) if i as usize == c)
            {
                return None;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == c)
        {
            defs += 1;
            if defs > 1 {
                return None;
            }
            ctor = wtf8buf_method_leaf(llbc, call);
        }
    }
    ctor.filter(|_| is_str_builder_ctor(ctor))
}

/// Whether fresh accumulator local `c` should lift to a real RPython
/// `StringBuilder` (approach D) rather than the functional-concat fallback:
///
/// * an owned single-def `Wtf8Buf` / `String` ([`is_fresh_str_builder`]),
/// * whose unique definition is a buffer constructor
///   ([`single_def_str_builder_ctor`]) — a non-constructor definition is
///   an already-built string, and the ctor rewrite would replace that
///   producer with `__majit_stringbuilder_new`,
/// * at least one append when that constructor carries the initial string
///   (`from_string` / `to_wtf8_buf`): with none, the value is that string
///   (`space.newtext(s)` wraps `s`), and no builder exists,
/// * every borrow of `c` an append, a string-family identity view, a length
///   read, or a `mem::take` ([`clean_accumulator_ref_temps`]), and
/// * at least one terminal consumption
///   ([`accumulator_materialization_site_count`]) — a by-value move, an
///   inner-builder append piece, an identity-view `as_bytes` / `deref` /
///   `as_str`, or a `mem::take` (`AbstractStringBuilderRepr.rtype_method_build`).
///   Exclusive branches may each `ll_build`; sequential `build()` is valid
///   on one `StringBuilder`.
///
/// Zero terminal reads, or a non-constructor definition, keep the
/// `ll_strconcat` fallback so the builder rewrite only fires where the
/// ctor, the appends, and a build point are all unambiguous.
/// Lowering records the answer for every local once per body; emit sites
/// read that table.
// wired into the ctor/append/terminal arms in this change
pub(in crate::front::mir) fn is_builder_mode_accumulator(
    cache: &ScanCache,
    body: &Unstructured,
    llbc: &Llbc,
    c: usize,
) -> bool {
    if c < cache.n()
        && let Some(hit) = cache.builder.borrow()[c]
    {
        return hit;
    }
    let result = is_fresh_str_builder(cache, body, llbc, c)
        && single_def_str_builder_ctor(body, llbc, c).is_some_and(|ctor| {
            let seeded = matches!(ctor, "from_string" | "to_wtf8_buf");
            clean_accumulator_ref_temps(cache, body, llbc, c)
                .is_some_and(|appends| !seeded || !appends.is_empty())
        })
        && accumulator_materialization_site_count(cache, body, llbc, c) >= 1;
    if c < cache.n() {
        cache.builder.borrow_mut()[c] = Some(result);
    }
    result
}

/// Clear `taken_by_address` on the field read that produced `base` when that
/// field is a declared virtualizable array. See
/// [`Lowering::release_declared_vable_array_address`].
pub(crate) fn release_declared_vable_array_address(
    graph: &mut FunctionGraph,
    base: &Variable,
) -> bool {
    let mut released = false;
    for block in &mut graph.blocks {
        for op in &mut block.operations {
            if op.result.as_ref() != Some(base) {
                continue;
            }
            let OpKind::FieldRead { field, .. } = &mut op.kind else {
                continue;
            };
            if !crate::virtualizable_decl::is_declared_array_field(
                field.owner_root.as_deref(),
                &field.name,
            ) {
                continue;
            }
            field.taken_by_address = false;
            released = true;
        }
    }
    released
}

/// Whether a statically-resolved [`RegularCall`] is a workspace
/// `Index::index` / `IndexMut::index_mut` impl (the `FixedObjectArray`
/// family) — those bottom out at raw-slice construction and are lowered
/// as RPython's getarrayitem rather than a residual call.  Shared by the
/// call-lowering intercept and the liveness pre-pass.
pub(in crate::front::mir) fn is_workspace_index_regular(reg: &RegularCall, llbc: &Llbc) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    let Some(fd) = llbc.fn_by_id(*id) else {
        return false;
    };
    let path = fd.item_meta.name_path_str();
    let leaf = path.rsplit("::").next().unwrap_or("");
    if leaf != "index" && leaf != "index_mut" {
        return false;
    }
    if !path.starts_with("pyre_") {
        return false;
    }
    // `IntArray` / `FixedObjectArray` index `*base().add(i)` and read the
    // receiver.
    true
}

/// The `Vec<T>` index leaf a statically-resolved [`RegularCall`] resolves
/// to — `"index"` (`<Vec<T> as Index>::index`, read) or `"index_mut"`
/// (`<Vec<T> as IndexMut>::index_mut`, write) — restricted to the
/// integer-index impl.  `Vec`'s `Index<Range<…>>` / `IndexMut<Range<…>>`
/// impls share the same leaf but return a sub-`&[T]` slice, not an element;
/// lowering those to a scalar `ArrayRead` / `ArrayWrite` would mis-index,
/// so the index type must be an integer.  Charon runs `monomorphize:false`,
/// so the signature keeps the generic index param `I` (a `TypeVar` typing
/// as `Ref`); the concrete index type is the callsite substitution
/// `types[1]` of the impl generics `[T, I, A]`, which
/// [`vec_index_type_is_scalar`] classifies: `Index<usize>` types as
/// `Unsigned` and signed integer indices as `Int`, and both occupy RPython's
/// integer register bank, while `Index<Range<…>>` resolves to a `Range*` Adt
/// (`Ref`) and returns `None`.  Owner/leaf are derived the same way
/// [`call_target_segments`]
/// derives the call key (`impl_method_owner_for_fundecl`).  Free so the
/// same gate is shared by the call-lowering intercept and the deferred-write
/// liveness pre-pass.
/// Resolve the scalar Vec index leaf from either source Charon preserves.
///
/// Most calls carry the concrete `Index<I>` substitution in
/// `RegularCall.generics.types[1]`.  A few monomorphized call sites instead
/// retain only the actual index operand type; `bind_builtin_kwargs` is the
/// important one, and leaving its `Vec::index` calls opaque makes the whole
/// builtin gateway miss the RPython rlist `getitem` path.  Both spellings are
/// the same upstream operation, so accept either integer-bank proof while
/// continuing to reject `Range*` (Ref-bank) indices.
pub(in crate::front::mir) fn vec_index_regular_leaf_with_callsite(
    reg: &RegularCall,
    index_ty: Option<&TyRef>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<&'static str> {
    let leaf = vec_index_regular_unchecked_leaf(reg, llbc)?;
    callsite_or_generic_index_is_scalar(
        reg,
        index_ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    )
    .then_some(leaf)
}

/// The fixed-array Index/IndexMut leaf at a scalar call site.
///
/// Arrays and vectors use the same RPython getarrayitem/setarrayitem
/// operation once their integer index has been proved. Range indices keep
/// their slice semantics and therefore do not enter this path.
pub(in crate::front::mir) fn array_index_regular_leaf_with_callsite(
    reg: &RegularCall,
    index_ty: Option<&TyRef>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<&'static str> {
    let leaf = array_index_regular_unchecked_leaf(reg, llbc)?;
    callsite_or_generic_index_is_scalar(
        reg,
        index_ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    )
    .then_some(leaf)
}

/// Whether either source Charon preserves proves an integer-bank index.
///
/// The substitution and the call-site operand are the two spellings of the
/// same upstream fact, so a `Range*` (Ref-bank) index is rejected by both
/// answering `false`.  Shared because `<[T]>::get` classifies its index by
/// exactly this rule, and a fix to one reading has to reach the other.
pub(in crate::front::mir) fn callsite_or_generic_index_is_scalar(
    reg: &RegularCall,
    index_ty: Option<&TyRef>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    let generic_index_is_scalar = reg
        .generics
        .get("types")
        .and_then(serde_json::Value::as_array)
        .and_then(|tys| tys.get(1))
        .and_then(|t| serde_json::from_value::<TyRef>(t.clone()).ok())
        .is_some_and(|t| {
            vec_index_type_is_scalar(
                &t,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            )
        });
    generic_index_is_scalar
        || index_ty.is_some_and(|ty| {
            vec_index_type_is_scalar(
                ty,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            )
        })
}

/// The Vec Index/IndexMut leaf before classifying its index argument.  Scalar
/// element access and the `RangeFull` whole-list identity share this exact
/// owner proof but intentionally take different lowerings.
pub(in crate::front::mir) fn vec_index_regular_unchecked_leaf(
    reg: &RegularCall,
    llbc: &Llbc,
) -> Option<&'static str> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    llbc.fn_by_id(*id).and_then(|fd| {
        impl_method_owner_for_fundecl(llbc, fd).and_then(|(owner, leaf)| {
            if owner != "vec::Vec" {
                return None;
            }
            match leaf.as_str() {
                "index" => Some("index"),
                "index_mut" => Some("index_mut"),
                _ => None,
            }
        })
    })
}

/// The array Index/IndexMut leaf before classifying its index argument.
pub(in crate::front::mir) fn array_index_regular_unchecked_leaf(
    reg: &RegularCall,
    llbc: &Llbc,
) -> Option<&'static str> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let names = &fd.item_meta.name;
    let leaf_pos = names
        .iter()
        .rposition(|s| matches!(s, NameSeg::Ident { .. }))?;
    let NameSeg::Ident { ident: (leaf, _) } = &names[leaf_pos] else {
        return None;
    };
    let leaf = match leaf.as_str() {
        "index" => "index",
        "index_mut" => "index_mut",
        _ => return None,
    };
    let path = fd.item_meta.name_path_str();
    if path.starts_with("core::array::") || path.starts_with("std::array::") {
        let impl_seg = names.get(leaf_pos.checked_sub(1)?)?;
        if let Some(self_node) = impl_payload_self_ty(llbc, impl_seg) {
            let self_ty = TyRef::Other(self_node.clone().into());
            if tyref_array_parts(&self_ty, llbc).is_some() {
                return Some(leaf);
            }
        }
    }
    let (owner, _) = impl_method_owner_for_fundecl(llbc, fd)?;
    (owner == "array").then_some(leaf)
}

/// `Vec<T>::index(_mut)(RangeFull)` creates only a borrowed whole-list view.
/// The translated RPython list model has no distinct borrow/slice wrapper, so
/// the callsite aliases the receiver instead of residualizing a Rust trait
/// shim.
pub(in crate::front::mir) fn is_vec_rangefull_index_regular(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    is_vec_range_index_regular(reg, llbc, "RangeFull")
}

/// `Vec<T>::index(_mut)(RangeFrom)` — `&vec[k..]`.
pub(in crate::front::mir) fn is_vec_rangefrom_index_regular(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    is_vec_range_index_regular(reg, llbc, "RangeFrom")
}

/// `__getslice_rangefrom` plus the object-array suffix jtransform reads.
pub(in crate::front::mir) fn object_vec_rangefrom_marker_segments() -> Vec<String> {
    let mut segments = vec!["__getslice_rangefrom".to_string()];
    if let Some(suffix) = crate::codewriter::getslice::listslice_marker_suffix(
        &ValueType::Ref(None),
        Some(OBJECT_REF_GCARRAY_TYPE_ID),
    ) {
        segments.push(suffix);
    }
    segments
}

pub(in crate::front::mir) fn is_vec_range_index_regular(
    reg: &RegularCall,
    llbc: &Llbc,
    range_leaf: &str,
) -> bool {
    if vec_index_regular_unchecked_leaf(reg, llbc).is_none() {
        return false;
    }
    reg.generics
        .get("types")
        .and_then(serde_json::Value::as_array)
        .and_then(|tys| tys.get(1))
        .and_then(|t| serde_json::from_value::<TyRef>(t.clone()).ok())
        .is_some_and(|t| {
            let spelling = tyref_to_ast_string(&t, llbc);
            let leaf = spelling.rsplit("::").next().unwrap_or(spelling.as_str());
            leaf == range_leaf || leaf.starts_with(&format!("{range_leaf}<"))
        })
}

/// Shared vs mutable whole-list view of a `Vec<PyObjectRef>`.
///
/// `&vec` / `&vec[..]` / `as_slice` copy the items into one object array.
/// `&mut vec` / `&mut vec[..]` / `as_mut_slice` keep the header address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum ObjectVecWholeListView {
    Shared,
    Mut,
}

/// Deref / DerefMut / `as_slice` / `as_mut_slice` / `Index(RangeFull)` of a
/// `Vec`. The caller still checks the receiver is a `Vec<PyObjectRef>`.
pub(in crate::front::mir) fn object_vec_whole_list_view(
    reg: &RegularCall,
    nargs: usize,
    llbc: &Llbc,
) -> Option<ObjectVecWholeListView> {
    let path = regular_call_name_path(reg, llbc)?;
    if nargs == 1 {
        // Inherent `alloc::vec::<Impl>::deref` and the trait-impl residual
        // `vec::Vec::<impl Deref<Vec<…>>>::deref` are one whole-list view
        // (`rust_vec_slice_view`). A slice `as_slice` is not a `Vec` method.
        return rust_vec_slice_view(&path).map(|view| {
            if view.is_mut() {
                ObjectVecWholeListView::Mut
            } else {
                ObjectVecWholeListView::Shared
            }
        });
    }
    if nargs == 2 && is_vec_rangefull_index_regular(reg, llbc) {
        return match vec_index_regular_unchecked_leaf(reg, llbc)? {
            "index" => Some(ObjectVecWholeListView::Shared),
            "index_mut" => Some(ObjectVecWholeListView::Mut),
            _ => None,
        };
    }
    None
}

/// Whether `ty` is an index type [`vec_index_regular_leaf`] may lower to a
/// scalar `ArrayRead` / `ArrayWrite`.
///
/// Both integer banks count. `usize` — what essentially every real callsite
/// indexes with — serializes as `{"Integer": {"Unsigned": "Usize"}}` and types as
/// [`ValueType::Unsigned`], so an `Int`-only test silently rejects it and
/// leaves the whole fold dead: the `#[ignore]`d real-LLBC anchor
/// `vec_index_mut_fill_user_function_args_real` failed with two residual
/// `index_mut` calls.  A `Range` index types as `Ref` and is still rejected,
/// which is what the gate exists for.
pub(in crate::front::mir) fn vec_index_type_is_scalar(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    // `tyref_to_value_type` re-harvests every `GcType` fact in the crate.
    // This predicate runs on every call while lowering, so reuse the set
    // the lowering already computed.
    matches!(
        tyref_to_value_type_with(
            ty,
            llbc,
            no_tombstoned_leaves(),
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ),
        ValueType::Int | ValueType::Unsigned
    )
}

pub(in crate::front::mir) fn is_vec_index_regular_with_callsite(
    reg: &RegularCall,
    index_ty: Option<&TyRef>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    vec_index_regular_leaf_with_callsite(
        reg,
        index_ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    )
    .is_some()
}

pub(in crate::front::mir) fn is_vec_index_mut_call(
    reg: &RegularCall,
    index_ty: Option<&TyRef>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    vec_index_regular_leaf_with_callsite(
        reg,
        index_ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) == Some("index_mut")
}

pub(in crate::front::mir) fn is_array_index_mut_call(
    reg: &RegularCall,
    index_ty: Option<&TyRef>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    array_index_regular_leaf_with_callsite(
        reg,
        index_ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) == Some("index_mut")
}

/// Blocks whose `from_raw_parts` is an rstr `STR` chars view, paired with
/// the `base` local the slice aliases. See [`str_chars_view_base`].
pub(in crate::front::mir) fn str_chars_view_extra_live(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<(usize, usize)> {
    let mut sites = Vec::new();
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let (Some(ptr_local), Some(len_local)) = (
            operand_local(call.args.first()),
            operand_local(call.args.get(1)),
        ) else {
            continue;
        };
        if let Some(base) = str_chars_view_base(body, llbc, reg, ptr_local, len_local) {
            sites.push((bb_idx, base));
        }
    }
    sites
}

/// A Call whose result is the length-prefixed byte-string view
/// (`BytesBlock` / rstr `STR`, `ValueType::Str`). The dest is that view,
/// so `[p..p+count]` is `__getslice_range`. A host `&[u8]` pair stamps
/// `Unsigned` and is not this view (`w_bytearray_data`).
pub(in crate::front::mir) fn opkind_is_byte_payload_view(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call {
            result_ty: ValueType::Str,
            ..
        }
    )
}

/// `from_raw_parts(ptr, len)` where `ptr` is
/// `(base as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET)` and `len` is
/// `(*base).length` or `bh_lowlevel_string_len(base)` on that same `base`.
///
/// `rstr.py` `STR` stores `chars` as an inline `Array(Char)`. `ll_strlen`
/// is `len(s.chars)` and `strgetitem` is `s.chars[i]`; the slice is the
/// string, not a second object. Any other shape returns `None` so the
/// caller leaves the raw slice alone. The enclosing function name is not
/// consulted.
pub(in crate::front::mir) fn str_chars_view_base(
    body: &Unstructured,
    llbc: &Llbc,
    reg: &RegularCall,
    ptr_local: usize,
    len_local: usize,
) -> Option<usize> {
    if !regular_call_is_slice_from_raw_parts(reg, llbc) {
        return None;
    }
    let add = defining_call(llbc, body, ptr_local)?;
    let CallFunc::Regular(add_reg) = &add.func else {
        return None;
    };
    if add.args.len() != 2 || !regular_call_is_ptr_add(add_reg, llbc) {
        return None;
    }
    if !operand_is_lowlevel_string_chars_offset(body, llbc, &add.args[1]) {
        return None;
    }
    let ptr_base = peel_copy_and_cast(llbc, body, operand_local(add.args.first())?)?;
    if let Some(header) = local_bytes_block_length_header(llbc, body, len_local) {
        return (peel_copy_and_cast(llbc, body, header)? == ptr_base).then_some(ptr_base);
    }
    let len_local = peel_copies(llbc, body, len_local)?;
    let len_call = defining_call(llbc, body, len_local)?;
    let CallFunc::Regular(len_reg) = &len_call.func else {
        return None;
    };
    if len_call.args.len() != 1 || !regular_call_is_bh_lowlevel_string_len(len_reg, llbc) {
        return None;
    }
    let len_base = peel_copy_and_cast(llbc, body, operand_local(len_call.args.first())?)?;
    (ptr_base == len_base).then_some(ptr_base)
}

/// Whether `op` is `(s as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET)` of an
/// rstr `STR` header `s`. The add is lowered to `s` itself
/// (`is_string_header_chars_byte_ptr_add`), so an address made from its
/// variable still lacks the displacement of `chars`.
pub(in crate::front::mir) fn operand_is_string_header_chars_ptr(
    body: &Unstructured,
    llbc: &Llbc,
    op: &Operand,
) -> bool {
    operand_ptr_add_chars_offset_header(llbc, body, op)
        .and_then(|header| body.locals.locals.get(header))
        .is_some_and(|decl| {
            tyref_is_lowlevel_string_header_ptr(&decl.ty, llbc)
                || tyref_is_bytes_block_ptr(&decl.ty, llbc)
        })
}

pub(in crate::front::mir) fn regular_call_is_slice_from_raw_parts(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    regular_call_name_path(reg, llbc).is_some_and(|path| {
        matches!(
            path.as_str(),
            "core::slice::raw::from_raw_parts" | "core::slice::raw::from_raw_parts_mut"
        )
    })
}

pub(in crate::front::mir) fn regular_call_is_bh_lowlevel_string_len(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    regular_call_name_path(reg, llbc)
        .is_some_and(|path| path == "pyre_object::lowlevel_string::bh_lowlevel_string_len")
}

pub(in crate::front::mir) fn operand_is_lowlevel_string_chars_offset(
    body: &Unstructured,
    llbc: &Llbc,
    op: &Operand,
) -> bool {
    if place_is_chars_offset_global(llbc, operand_place(op)) {
        return true;
    }
    let Some(local) = operand_local(Some(op)) else {
        return false;
    };
    let Some(local) = peel_copies(llbc, body, local) else {
        return false;
    };
    match defining_assign(llbc, body, local) {
        Some(Rvalue::Use(inner, _)) => place_is_chars_offset_global(llbc, operand_place(inner)),
        _ => false,
    }
}

/// `LOWLEVEL_STRING_CHARS_OFFSET` (`lowlevel_string.rs`) — `size_of` the
/// rstr `STR` header (`rstr.py` `STR`).
const LOWLEVEL_STRING_CHARS_OFFSET_PATH: &str =
    "pyre_object::lowlevel_string::LOWLEVEL_STRING_CHARS_OFFSET";

fn place_is_chars_offset_global(llbc: &Llbc, place: Option<&Place>) -> bool {
    let Some(PlaceKind::Global { id, .. }) = place.map(|place| &place.kind) else {
        return false;
    };
    llbc.global_by_id(*id)
        .is_some_and(|global| global.item_meta.name_path_str() == LOWLEVEL_STRING_CHARS_OFFSET_PATH)
}

/// rstr `STR` (`rstr.py` `STR`) — `W_UnicodeObject._utf8` and the layout
/// type next to `LOWLEVEL_STRING_CHARS_OFFSET`.
pub(in crate::front::mir) fn is_lowlevel_string_header_adt_path(path: &str) -> bool {
    matches!(
        path,
        "pyre_object::unicodeobject::Utf8Str"
            | "pyre_object::lowlevel_string::LowlevelStringHeader"
    )
}

/// `*const Utf8Str` / `*mut Utf8Str` / `&Utf8Str` and the same shapes
/// of `LowlevelStringHeader` — the rstr `STR` header (`rstr.py` `STR`).
/// A reference-derived `(s as *const Utf8Str as *const u8)` peels to
/// `&Utf8Str`; that is still `s.chars` (`ll_stritem_nonneg`).
pub(in crate::front::mir) fn tyref_is_lowlevel_string_header_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(pointee) =
        tyref_peel_one_raw_ptr_node(ty, llbc).or_else(|| tyref_peel_one_ref_node(ty, llbc))
    else {
        return false;
    };
    adt_node_def_id(pointee)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| is_lowlevel_string_header_adt_path(td.item_meta.name_path_str()))
}

pub(in crate::front::mir) fn operand_place(op: &Operand) -> Option<&Place> {
    match op {
        Operand::Copy(place) | Operand::Move(place) => Some(place),
        Operand::Const(_) => None,
    }
}

pub(in crate::front::mir) fn unique_local_defs<'a>(
    llbc: &Llbc,
    body: &'a Unstructured,
) -> &'a [majit_charon_reader::UniqueLocalDef] {
    use majit_charon_reader::UniqueLocalDef;
    body.cached_unique_local_defs(|| {
        let forward_blocks = forward_reachable_mask(llbc, body);
        let mut defs = vec![UniqueLocalDef::None; body.locals.locals.len()];
        let record = |defs: &mut Vec<UniqueLocalDef>, index: u64, producer: UniqueLocalDef| {
            let index = index as usize;
            if index >= defs.len() {
                defs.resize(index + 1, UniqueLocalDef::None);
            }
            defs[index] = match defs[index] {
                UniqueLocalDef::None => producer,
                _ => UniqueLocalDef::Multiple,
            };
        };
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for (stmt_idx, stmt) in bb.statements.iter().enumerate() {
                if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
                    && let PlaceKind::Local(i) = place.kind
                {
                    record(
                        &mut defs,
                        i,
                        UniqueLocalDef::Assign {
                            bb: bb_idx as u32,
                            stmt: stmt_idx as u32,
                        },
                    );
                }
            }
            if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
                && let PlaceKind::Local(i) = call.dest.kind
            {
                record(&mut defs, i, UniqueLocalDef::Call { bb: bb_idx as u32 });
            }
        }
        defs
    })
}

/// Borrow the single call whose destination is `local`, if that local has no
/// other producer.
pub(in crate::front::mir) fn defining_call_ref<'a>(
    llbc: &Llbc,
    body: &'a Unstructured,
    local: usize,
) -> Option<&'a CallPayload> {
    let majit_charon_reader::UniqueLocalDef::Call { bb } =
        *unique_local_defs(llbc, body).get(local)?
    else {
        return None;
    };
    let Ok(TermKind::Call { call, .. }) = body.body().get(bb as usize)?.term_ref(llbc) else {
        return None;
    };
    Some(call)
}

/// The single call whose destination is `local`, if that local has no
/// other producer.
pub(in crate::front::mir) fn defining_call(
    llbc: &Llbc,
    body: &Unstructured,
    local: usize,
) -> Option<CallPayload> {
    defining_call_ref(llbc, body, local).cloned()
}

/// Desugar Charon PR #1611's `UnOp::VTableLookup(TypeDeclRef, VTableField)`
/// applied to `vtable_ptr` back into the equivalent `(*vtable_ptr).Field[null, idx]`
/// projection using `TypeSource::VTable.field_map`.
pub(crate) fn vtable_lookup_field_place(
    llbc: &Llbc,
    op: &serde_json::Value,
    vtable_ptr: &Operand,
) -> Option<Place> {
    let arr = op.get("VTableLookup")?.as_array()?;
    if arr.len() != 2 {
        return None;
    }
    let vtable_tref = &arr[0];
    let vtable_id = vtable_tref.get("id")?.as_u64()?;
    let td = llbc.type_by_id(vtable_id)?;
    let field_idx = td.vtable_field_index(&arr[1])?;
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    let field_ty = fields.get(field_idx)?.ty.clone();
    let ptr_place = operand_place(vtable_ptr)?.clone();
    let vtable_adt_ty = TyRef::Other(serde_json::json!({ "Adt": vtable_tref.clone() }).into());
    let deref_place = Place {
        kind: PlaceKind::Projection(
            Box::new(ptr_place),
            ProjectionElem::Atom("Deref".to_string()),
        ),
        ty: vtable_adt_ty,
    };
    let field_elem = ProjectionElem::Tagged(
        serde_json::json!({
            "Field": [serde_json::Value::Null, field_idx]
        })
        .into(),
    );
    Some(Place {
        kind: PlaceKind::Projection(Box::new(deref_place), field_elem),
        ty: field_ty,
    })
}

/// The vtable slot a monomorphized `dyn` call reads: `operand` is a
/// temporary whose single producer is a raw-pointer cast of that slot
/// (`_t = copy (*ptr_metadata(recv)).method_<name> as fn(..)`), or on Charon
/// `nightly-2026.11.30` (PR #1611) either a direct `UnOp::VTableLookup` or a
/// `Cast::RawPtr` of a `VTableLookup` temporary.
pub(crate) fn vtable_slot_under_fn_ptr_cast(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> Option<Operand> {
    let PlaceKind::Local(local) = operand_place(operand)?.kind else {
        return None;
    };
    let Rvalue::UnaryOp(op, slot) = defining_assign(llbc, body, local as usize)? else {
        return None;
    };
    if let Some(place) = vtable_lookup_field_place(llbc, &op, &slot) {
        return Some(Operand::Copy(place));
    }
    op.get("Cast")?.get("RawPtr")?;
    if let Some(place) = operand_place(&slot) {
        if matches!(
            &place.kind,
            PlaceKind::Projection(_, ProjectionElem::Tagged(elem)) if elem.get("Field").is_some()
        ) {
            return Some(slot.clone());
        }
        if let PlaceKind::Local(inner_local) = place.kind
            && let Some(Rvalue::UnaryOp(inner_op, vtable_ptr)) =
                defining_assign(llbc, body, inner_local as usize)
            && let Some(field_place) = vtable_lookup_field_place(llbc, &inner_op, &vtable_ptr)
        {
            return Some(Operand::Copy(field_place));
        }
    }
    None
}

/// The Field operand a Dynamic call copies out of a struct slot into a
/// temporary (`_t = copy (*access).field; call _t`). A Cast of that
/// Field is [`vtable_slot_under_fn_ptr_cast`]. An `Option<fn-ptr>`
/// unwrap (`Field[1, 0]` / `Field[null, 0]`) walks to the Option place
/// and continues. A copy through a tuple / closure-env Aggregate
/// (`catch_sandbox_stub(|| fastfunc(...))`) continues to the source
/// harvested field (`FunctionReprBase.call` `s_pbc.descriptions`).
pub(crate) fn fnptr_field_under_use(
    llbc: &Llbc,
    body: &Unstructured,
    operand: &Operand,
) -> Option<Operand> {
    let mut cur = operand.clone();
    let mut last_harvested = None;
    let mut seen = std::collections::HashSet::new();
    for _ in 0..16 {
        if let Some(local) = operand_local(Some(&cur))
            && !seen.insert(local)
        {
            break;
        }
        if let Some(place) = operand_place(&cur) {
            if fnptr_field_slot(llbc, place)
                .is_some_and(|(_, path, field)| fnptr_field_family_contains(llbc, &path, &field))
            {
                last_harvested = Some(cur.clone());
                if !fnptr_field_is_capture_slot(llbc, place) {
                    return last_harvested;
                }
            } else if matches!(
                &place.kind,
                PlaceKind::Projection(_, ProjectionElem::Tagged(elem)) if elem.get("Field").is_some()
            ) && !fnptr_field_is_capture_slot(llbc, place)
            {
                last_harvested = last_harvested.or_else(|| Some(cur.clone()));
            }
        }
        if !operand_is_fnptr_or_capture(llbc, &cur) {
            break;
        }
        match step_fnptr_origin(llbc, body, &cur) {
            Some(next) => cur = next,
            None => break,
        }
    }
    last_harvested
}

fn operand_is_fnptr_or_capture(llbc: &Llbc, operand: &Operand) -> bool {
    let Some(place) = operand_place(operand) else {
        return false;
    };
    tyref_is_fnptr(&place.ty, llbc) || fnptr_field_is_capture_slot(llbc, place)
}

fn capture_slot_field_index(llbc: &Llbc, place: &Place) -> Option<usize> {
    let place = peel_option_payload_projections(llbc, place);
    let PlaceKind::Projection(_, elem) = &place.kind else {
        return None;
    };
    let payload = elem.field_payload()?;
    let (_, field_idx) = indexed_field_parts(payload)?;
    Some(field_idx)
}

/// Tuple / closure-env / positional (`__pos_N`) slot: a capture of
/// another PBC, not the `s_pbc.descriptions` field itself.
fn fnptr_field_is_capture_slot(llbc: &Llbc, place: &Place) -> bool {
    let Some((id, _, field_name)) = fnptr_field_slot(llbc, place) else {
        return false;
    };
    if field_name.starts_with("__pos_") {
        return true;
    }
    llbc.type_by_id(id).is_some_and(|td| {
        matches!(&td.src, TypeDeclSrc::Closure(_))
            || matches!(&td.src, TypeDeclSrc::Builtin(Some(kind)) if kind == "Tuple")
            || td.item_meta.name_path_str() == "Tuple"
    })
}

fn operand_with_place(template: &Operand, place: Place) -> Operand {
    match template {
        Operand::Move(_) => Operand::Move(place),
        _ => Operand::Copy(place),
    }
}

fn aggregate_operands_of_place<'a>(
    llbc: &'a Llbc,
    body: &'a Unstructured,
    mut place: &'a Place,
) -> Option<&'a [Operand]> {
    for _ in 0..4 {
        if place.is_deref_projection() {
            let PlaceKind::Projection(base, _) = &place.kind else {
                return None;
            };
            place = base;
            continue;
        }
        break;
    }
    let PlaceKind::Local(i) = place.kind else {
        return None;
    };
    let i = peel_copies(llbc, body, i as usize)?;
    match defining_assign(llbc, body, i)? {
        Rvalue::Aggregate(_, ops) => Some(ops.as_slice()),
        _ => None,
    }
}

fn step_fnptr_origin(llbc: &Llbc, body: &Unstructured, operand: &Operand) -> Option<Operand> {
    let place = operand_place(operand)?;
    if place.is_deref_projection() {
        let PlaceKind::Projection(base, _) = &place.kind else {
            return None;
        };
        return Some(operand_with_place(operand, base.as_ref().clone()));
    }
    let peeled = peel_option_payload_projections(llbc, place);
    if !std::ptr::eq(peeled, place) {
        return Some(operand_with_place(operand, peeled.clone()));
    }
    if let PlaceKind::Projection(base, elem) = &place.kind
        && let Some(payload) = elem.field_payload()
        && let Some((_, field_idx)) = indexed_field_parts(payload)
    {
        if let Some(ops) = aggregate_operands_of_place(llbc, body, base) {
            return ops.get(field_idx).cloned();
        }
        if let PlaceKind::Local(i) = base.kind {
            let i = peel_copies(llbc, body, i as usize)?;
            match defining_assign(llbc, body, i)? {
                Rvalue::Use(inner, _) => {
                    let inner_place = operand_place(inner)?;
                    let field = Place {
                        kind: PlaceKind::Projection(Box::new(inner_place.clone()), elem.clone()),
                        ty: place.ty.clone(),
                    };
                    return Some(operand_with_place(inner, field));
                }
                Rvalue::Ref {
                    place: inner_place, ..
                }
                | Rvalue::RawPtr {
                    place: inner_place, ..
                } => {
                    let field = Place {
                        kind: PlaceKind::Projection(Box::new(inner_place.clone()), elem.clone()),
                        ty: place.ty.clone(),
                    };
                    return Some(Operand::Copy(field));
                }
                _ => return None,
            }
        }
        return None;
    }
    let PlaceKind::Local(i) = place.kind else {
        return None;
    };
    let i = peel_copies(llbc, body, i as usize)?;
    match defining_assign(llbc, body, i)? {
        Rvalue::Use(inner, _) | Rvalue::UnaryOp(_, inner) | Rvalue::Cast(_, inner, _) => {
            Some(inner.clone())
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            Some(Operand::Copy(place.clone()))
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn defining_assign<'a>(
    llbc: &Llbc,
    body: &'a Unstructured,
    local: usize,
) -> Option<&'a Rvalue> {
    let majit_charon_reader::UniqueLocalDef::Assign { bb, stmt } =
        *unique_local_defs(llbc, body).get(local)?
    else {
        return None;
    };
    let Ok(StmtKind::Assign(_, rvalue)) = body
        .body()
        .get(bb as usize)?
        .statements
        .get(stmt as usize)?
        .stmt_kind_ref()
    else {
        return None;
    };
    Some(rvalue)
}

/// Follow a single chain of `Use` copies. A second producer, or any
/// rvalue that is not a plain local copy, stops the walk.
pub(in crate::front::mir) fn peel_copies(
    llbc: &Llbc,
    body: &Unstructured,
    mut local: usize,
) -> Option<usize> {
    for _ in 0..body.locals.locals.len() {
        let Some(Rvalue::Use(op, _)) = defining_assign(llbc, body, local) else {
            return Some(local);
        };
        let Some(next) = operand_local(Some(op)) else {
            return Some(local);
        };
        if next == local {
            return Some(local);
        }
        local = next;
    }
    None
}

/// Follow copies and address-preserving pointer casts (`as *const u8`,
/// `as i64`) back to the local they all name.
pub(in crate::front::mir) fn peel_copy_and_cast(
    llbc: &Llbc,
    body: &Unstructured,
    mut local: usize,
) -> Option<usize> {
    for _ in 0..32 {
        match defining_assign(llbc, body, local) {
            Some(Rvalue::Use(op, _)) => {
                let Some(next) = operand_local(Some(op)) else {
                    return Some(local);
                };
                if next == local {
                    return Some(local);
                }
                local = next;
            }
            Some(Rvalue::Cast(_, op, _)) => {
                let Some(next) = operand_local(Some(op)) else {
                    return Some(local);
                };
                if next == local {
                    return Some(local);
                }
                local = next;
            }
            Some(Rvalue::UnaryOp(kind, op)) if unary_op_is_cast(kind) => {
                let Some(next) = operand_local(Some(op)) else {
                    return Some(local);
                };
                if next == local {
                    return Some(local);
                }
                local = next;
            }
            _ => return Some(local),
        }
    }
    None
}

/// Whether a statically-resolved [`RegularCall`] is `<*mut T>::add` /
/// `<*const T>::add` (`core::ptr::{mut_ptr,const_ptr}::<Impl>::add`) —
/// the only `.add` spellings the items-base accessor collapse
/// (brick 1, [`Lowering::is_items_block_base_ptr_add`]) and the list
/// element-access lowering (brick 3,
/// [`Lowering::is_list_items_elem_ptr_add`]) intercept.
pub(in crate::front::mir) fn regular_call_is_ptr_add(reg: &RegularCall, llbc: &Llbc) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id)
        .is_some_and(|fd| is_core_ptr_add_path(fd.item_meta.name_path_str()))
}

/// `core::ptr::write` / `core::ptr::mut_ptr::<Impl>::write`.
pub(in crate::front::mir) fn regular_call_is_ptr_write(reg: &RegularCall, llbc: &Llbc) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id)
        .is_some_and(|fd| is_core_ptr_write_path(fd.item_meta.name_path_str()))
}

/// Named-struct field list of `ty` (`type_decl_struct_fields`).
///
/// Same gate `gc_array_id_for_named_struct_node` uses for an ITEM
/// pointee, plus the field list `lower_struct_ptr_writes_with` walks
/// via `registered_struct_layout`. `None` when the type is not a
/// registered struct, so `ptr::write` of it is not a field-only use
/// (`call_is_ptr_write_of_local`).
pub(in crate::front::mir) fn tyref_registered_struct_fields<'a>(
    ty: &TyRef,
    llbc: &'a Llbc,
) -> Option<&'a [FieldDecl]> {
    let node = tyref_node(ty, llbc)?;
    let td = llbc.type_by_id(adt_node_def_id(node)?)?;
    if td.published_struct_copy {
        return None;
    }
    if tyref_transparent_nonzst_field(ty, llbc).is_some() {
        return None;
    }
    type_decl_struct_fields(td, llbc)
}

/// `ptr::write(dest, T)` of a named-struct value is a whole-struct
/// store, equivalent to writing every `(*dest).field`
/// (`InteriorPtrRepr.rtype_setattr` / `jtransform.py rewrite_op_setinteriorfield`).
/// `T` must have a registered field list: otherwise this is a
/// whole-pointer use and fusion must not drop the `ptr::add` index.
fn call_is_ptr_write_of_local(llbc: &Llbc, call: &CallPayload, dest: usize) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    call.args.len() == 2
        && regular_call_is_ptr_write(reg, llbc)
        && operand_local(call.args.first()) == Some(dest)
        && call
            .args
            .get(1)
            .and_then(operand_place)
            .is_some_and(|place| tyref_registered_struct_fields(&place.ty, llbc).is_some())
}

fn scan_call_struct_field(
    llbc: &Llbc,
    call: &CallPayload,
    dest: usize,
    fields: &mut usize,
    other: &mut usize,
) {
    if let CallFunc::Dynamic(op, _) = &call.func {
        bump_struct_field_use(operand_struct_field_use(op, dest), fields, other);
    }
    let ptr_write_of_dest = call_is_ptr_write_of_local(llbc, call, dest);
    for (i, arg) in call.args.iter().enumerate() {
        if ptr_write_of_dest && i == 0 {
            *fields += 1;
            continue;
        }
        bump_struct_field_use(operand_struct_field_use(arg, dest), fields, other);
    }
}

/// The wrapping twin used only by `IntArray::base` / `FloatArray::base`.
/// Their null storage form deliberately computes an aligned, non-null address
/// for Rust's zero-length slice contract, while every live element access has
/// first installed a real `TypedItemsBlock`.  In the translated graph that
/// live path is RPython's `l.items` GcArray header, just like the direct
/// `typed_items_block_items_base` accessor.
pub(in crate::front::mir) fn regular_call_is_ptr_wrapping_add(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id).is_some_and(|fd| {
        matches!(
            fd.item_meta.name_path_str(),
            "core::ptr::mut_ptr::<Impl>::wrapping_add"
                | "core::ptr::const_ptr::<Impl>::wrapping_add"
        )
    })
}

/// Whether a statically-resolved [`RegularCall`] is one of the two
/// `ItemsBlock` items-base accessors brick 1 rewrites to return the
/// block *header* pointer (`items_block_items_base` /
/// `items_block_items_ptr`).  brick 3's `*base.add(idx)` lowering only
/// fires when the base traces to one of these (their header return is
/// what the `base_size = ITEMS_BLOCK_ITEMS_OFFSET` array descr re-adds);
/// an items pointer from any other producer already points at
/// `items[0]` and must keep its residual `add`.
///
/// Recognised through [`is_object_items_block_base_accessor`], the same
/// module-qualified suffix brick 1 keys on. Matching whole `pyre_object::`
/// paths here would make brick 3 strictly narrower than the rewrite it is
/// paired with; see that function for why the two must not disagree.
pub(in crate::front::mir) fn regular_call_is_items_block_accessor(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id)
        .is_some_and(|fd| is_object_items_block_base_accessor(fd.item_meta.name_path_str()))
}

pub(in crate::front::mir) fn regular_call_name_path(
    reg: &RegularCall,
    llbc: &Llbc,
) -> Option<String> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    llbc.fn_by_id(*id).map(|fd| fd.item_meta.name_path())
}

/// `a == b` / `a != b` where at least one side is a shared `[u8]` slice and
/// the other a `[u8]` slice or a `[u8; N]`, either as `<[u8] as PartialEq>`
/// or through the blanket `&A == &B` impl. `Some(true)` is `ne`.
pub(in crate::front::mir) fn u8_slice_eq_call(
    reg: &RegularCall,
    args: &[Operand],
    llbc: &Llbc,
) -> Option<bool> {
    let negate = match regular_call_name_path(reg, llbc)?.as_str() {
        "core::cmp::impls::<Impl>::eq" | "core::slice::cmp::<Impl>::eq" => false,
        "core::cmp::impls::<Impl>::ne" | "core::slice::cmp::<Impl>::ne" => true,
        _ => return None,
    };
    let [lhs, rhs] = args else {
        return None;
    };
    let (lhs, rhs) = (operand_tyref(lhs)?, operand_tyref(rhs)?);
    let is_slice = |ty: &TyRef| {
        tyref_is_shared_ref_to_u8_window(ty, llbc) || tyref_is_shared_u8_slice(ty, llbc)
    };
    let is_array = |ty: &TyRef| {
        let ty = ref_pointee_ty(ty, llbc).unwrap_or_else(|| ty.clone());
        let ty = ref_pointee_ty(&ty, llbc).unwrap_or(ty);
        tyref_raw_array_parts(&ty, llbc).is_some_and(|(item, _)| {
            json_ty_scalar_element_spelling(item, llbc).as_deref() == Some("u8")
        })
    };
    let (lhs_slice, rhs_slice) = (is_slice(lhs), is_slice(rhs));
    ((lhs_slice || rhs_slice) && (lhs_slice || is_array(lhs)) && (rhs_slice || is_array(rhs)))
        .then_some(negate)
}

/// `core::ptr::null_mut` / `null` and the `std::ptr` re-exports.
pub(in crate::front::mir) fn is_core_ptr_null_fun_path(path: &str) -> bool {
    matches!(
        path,
        "core::ptr::null_mut" | "core::ptr::null" | "std::ptr::null_mut" | "std::ptr::null"
    )
}

/// Residual-ABI publisher that *is* a raise: `exceptiontransform.py`
/// `rpyexc_raise` / `transform_jump_to_except_block`.
///
/// The helper writes `BH_LAST_EXC_VALUE` and returns the garbage
/// residual result (`0` / null). Looking inside a caller records that
/// as a residual CALL whose target stays a symbolic path hash
/// (`jit_fnaddr` leaves it unpublished, like `take_call_error`). The
/// call site lowers as `exc_from_raise` of the carrier instead.
pub(in crate::front::mir) fn is_residual_error_publisher(path: &str) -> bool {
    let leaf = path.rsplit("::").next().unwrap_or(path);
    match leaf {
        "jit_publish_residual_error"
        | "jit_publish_residual_error_ref"
        | "jit_publish_exception" => true,
        "publish_residual" => path.contains("ResidualError") || path.contains("PyError"),
        _ => false,
    }
}

#[cfg(test)]
mod residual_error_publisher_tests {
    use super::is_residual_error_publisher;

    #[test]
    fn residual_error_publisher_paths() {
        assert!(is_residual_error_publisher(
            "pyre_interpreter::runtime_ops::jit_publish_residual_error"
        ));
        assert!(is_residual_error_publisher(
            "pyre_interpreter::runtime_ops::jit_publish_residual_error_ref"
        ));
        assert!(is_residual_error_publisher(
            "pyre_interpreter::runtime_ops::jit_publish_exception"
        ));
        assert!(is_residual_error_publisher(
            "<PyError as ResidualError>::publish_residual"
        ));
        assert!(!is_residual_error_publisher(
            "pyre_interpreter::runtime_ops::jit_next"
        ));
        assert!(!is_residual_error_publisher("some_crate::publish_residual"));
    }
}

/// A Rust abort, lowered as `RaiseImplicit(AssertionError)` the way
/// `TermKind::Abort` is. Declared `Never` / `!` output is that path
/// (`ll_assert`; `rtyper/debug.py`). A panicking-module callee without
/// that spelling still matches.
pub(in crate::front::mir) fn regular_call_is_panicking_abort(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    if let CallKind::Fun(FunId::Regular { id }) = &reg.kind
        && let Some(fd) = llbc.fn_by_id(*id)
        && tyref_is_never(&fd.signature.output, llbc)
    {
        return true;
    }
    let Some(path) = regular_call_name_path(reg, llbc) else {
        return false;
    };
    let mut segs = path.split("::");
    matches!(segs.next(), Some("core") | Some("std")) && segs.next() == Some("panicking")
}
/// Charon `PathElem::Builtin(PromotedConst, N)` on a FunDecl.
pub(in crate::front::mir) fn fundecl_is_promoted_const(fd: &FunDecl) -> bool {
    fd.item_meta
        .name
        .last()
        .is_some_and(|seg| matches!(seg, NameSeg::Builtin { kind, .. } if kind == "PromotedConst"))
}

pub(in crate::front::mir) fn inner_global_id(place: &Place) -> u64 {
    match place.kind {
        PlaceKind::Global { id, .. } => id,
        _ => u64::MAX,
    }
}

/// Walk `body` from the entry block following `Goto` only, stopping at
/// `Return`. Any other terminator, a cleanup block on the path, or a
/// cycle is `None`.
pub(in crate::front::mir) fn promoted_const_linear_blocks(
    body: &Unstructured,
) -> Option<Vec<&BasicBlock>> {
    let n = body.body().len();
    if n == 0 {
        return None;
    }
    let mut blocks = Vec::new();
    let mut seen = vec![false; n];
    let mut bb = 0usize;
    loop {
        if bb >= n || seen[bb] {
            return None;
        }
        seen[bb] = true;
        let block = &body.body()[bb];
        if block.is_cleanup {
            return None;
        }
        blocks.push(block);
        let kind = block.terminator.kind_value();
        // Charon writes `"Return"` or `{"Return": ...}`; both end the walk.
        if kind.as_str() == Some("Return")
            || kind
                .as_object()
                .is_some_and(|map| map.contains_key("Return"))
        {
            return Some(blocks);
        }
        let target = kind.get("Goto").and_then(|g| {
            g.as_u64()
                .or_else(|| g.get("target").and_then(serde_json::Value::as_u64))
        })?;
        bb = target as usize;
    }
}

pub(in crate::front::mir) fn place_is_bare_local(place: &Place, id: u64) -> bool {
    matches!(place.kind, PlaceKind::Local(got) if got == id)
}

pub(in crate::front::mir) fn place_is_bare_global(place: &Place) -> bool {
    matches!(place.kind, PlaceKind::Global { .. })
}

/// The `Place::Global` a promoted-const initializer copies before returning.
///
/// `flowspace/flowcontext.py` `find_global` / `LOAD_GLOBAL` fold a
/// module-global read to `const(value)` — the value folded is exactly
/// the read value. rustc emits either `_1 = copy Global(id); _0 = &_1;
/// return` or `_0 = copy Global(id); return`. A field projection on the
/// returned local, a local-to-local copy chain, or a global copied only
/// in an unreachable block is not that fold. `resolve_place` does not
/// extract a field from a projected global (the fallback resolves the
/// inner Global), so the copied place must be a bare `PlaceKind::Global`.
pub(in crate::front::mir) fn promoted_const_copied_global(body: &Unstructured) -> Option<Place> {
    let blocks = promoted_const_linear_blocks(body)?;
    let mut copied: Option<(u64, Place)> = None;
    let mut returned_ref: Option<u64> = None;
    let mut copied_to_ret: Option<Place> = None;
    for block in blocks {
        for stmt in &block.statements {
            match stmt.stmt_kind_ref().ok()? {
                StmtKind::StorageLive(_)
                | StmtKind::StorageDead(_)
                | StmtKind::PlaceMention(_)
                | StmtKind::Borrowck(_) => {}
                StmtKind::Assign(place, rvalue) => match rvalue {
                    Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => {
                        if !place_is_bare_global(src) {
                            return None;
                        }
                        let PlaceKind::Local(dst) = place.kind else {
                            return None;
                        };
                        if dst == 0 {
                            if copied.is_some() || copied_to_ret.is_some() || returned_ref.is_some()
                            {
                                return None;
                            }
                            copied_to_ret = Some(clone_place(src));
                        } else {
                            if copied.is_some() || copied_to_ret.is_some() {
                                return None;
                            }
                            copied = Some((dst, clone_place(src)));
                        }
                    }
                    Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                        if !place_is_bare_local(place, 0) {
                            return None;
                        }
                        let PlaceKind::Local(k) = src.kind else {
                            return None;
                        };
                        if k == 0 || returned_ref.is_some() || copied_to_ret.is_some() {
                            return None;
                        }
                        returned_ref = Some(k);
                    }
                    _ => return None,
                },
                StmtKind::Assert(_) => {}
                StmtKind::Unknown => return None,
            }
        }
    }
    if let Some(global) = copied_to_ret {
        if copied.is_some() || returned_ref.is_some() {
            return None;
        }
        return Some(global);
    }
    let (k, global) = copied?;
    if returned_ref? != k {
        return None;
    }
    Some(global)
}

/// The `Operand::Const` a promoted-const initializer copies before
/// returning a shared borrow of that local.
///
/// rustc emits `_1 = const C; _0 = &_1; return` for a promoted `&str`
/// (or other by-value literal). Anything richer is not this wrapper.
/// The block walk is the same linear `Goto`/`Return` walk as
/// [`promoted_const_copied_global`].
pub(in crate::front::mir) fn promoted_const_copied_const(body: &Unstructured) -> Option<JsonVal> {
    let blocks = promoted_const_linear_blocks(body)?;
    let mut copied: Option<(u64, JsonVal)> = None;
    let mut returned_ref: Option<u64> = None;
    for block in blocks {
        for stmt in &block.statements {
            match stmt.stmt_kind_ref().ok()? {
                StmtKind::StorageLive(_)
                | StmtKind::StorageDead(_)
                | StmtKind::PlaceMention(_)
                | StmtKind::Borrowck(_) => {}
                StmtKind::Assign(place, rvalue) => match rvalue {
                    Rvalue::Use(Operand::Const(value), _) => {
                        let PlaceKind::Local(dst) = place.kind else {
                            return None;
                        };
                        if copied.is_some() {
                            return None;
                        }
                        copied = Some((dst, value.clone()));
                    }
                    Rvalue::Ref { place: src, .. } => {
                        let PlaceKind::Local(0) = place.kind else {
                            return None;
                        };
                        let PlaceKind::Local(src) = src.kind else {
                            return None;
                        };
                        if returned_ref.is_some() {
                            return None;
                        }
                        returned_ref = Some(src);
                    }
                    Rvalue::RawPtr { .. } => {}
                    _ => return None,
                },
                StmtKind::Assert(_) => {}
                StmtKind::Unknown => return None,
            }
        }
    }
    let (dst, value) = copied?;
    if returned_ref? != dst {
        return None;
    }
    Some(value)
}

/// `Option::branch` behind `?`. Charon records `core::option::<Impl>::branch`.
/// A trait `Try::branch` is the same operator only when Self is `Option<_>`.
pub(in crate::front::mir) fn regular_call_is_option_try_branch(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    if let Some(path) = regular_call_name_path(reg, llbc) {
        return path == "core::option::<Impl>::branch";
    }
    let CallKind::Trait(payload) = &reg.kind else {
        return false;
    };
    trait_payload_path_and_method(payload, llbc).is_some_and(|(trait_path, method)| {
        method == "branch" && trait_path == "core::ops::try_trait::Try"
    }) && trait_payload_self_is_option(payload, llbc)
}

/// `Try`'s Self, the same `generics.types[0]` slot `trait_clone_self_node`
/// reads. `tyref_is_option` is the Option counterpart of
/// `tyref_is_result` on `recognize_result_try_site`.
fn trait_payload_self_is_option(payload: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(arr) = payload.as_array() else {
        return false;
    };
    let Some(tref) = arr.first().and_then(|tref| traitref_unwrap(tref, llbc, 0)) else {
        return false;
    };
    let Some(ty) = crate::front::clause_spec::trait_decl_pred(tref)
        .and_then(|pred| pred.pointer("/generics/types"))
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
    else {
        return false;
    };
    let Some(node) = strip_ty_indirections(ty, llbc) else {
        return false;
    };
    crate::front::result_exc::tyref_is_option(&TyRef::Other(node.clone().into()), llbc)
}

/// `Result::branch` behind `?`. Charon records the impl method
/// `core::result::<Impl>::branch`. A trait `Try::branch` is the same
/// operator. `Result::expect` is a different leaf and stays out.
pub(in crate::front::mir) fn call_is_result_try_branch(func: &CallFunc, llbc: &Llbc) -> bool {
    let CallFunc::Regular(reg) = func else {
        return false;
    };
    if let Some(path) = regular_call_name_path(reg, llbc) {
        return path_leaf_is(&path, "branch")
            && path
                .split("::")
                .any(|seg| seg == "result" || seg == "try_trait" || seg == "Try");
    }
    let CallKind::Trait(payload) = &reg.kind else {
        return false;
    };
    trait_payload_path_and_method(payload, llbc).is_some_and(|(trait_path, method)| {
        method == "branch" && trait_path == "core::ops::try_trait::Try"
    })
}

pub(in crate::front::mir) fn rvalue_copied_local(rvalue: &Rvalue) -> Option<usize> {
    let Rvalue::Use(op, _) = rvalue else {
        return None;
    };
    operand_local(Some(op))
}

/// The `divmod` `Result` escapes as a `Result` when it reaches the return
/// place or `?`; a local match/expect consumes it and the pair residual
/// with an except link applies.
///
/// Local 0 is the function return place. Whole-local copies extend the
/// alias set. `core::result::<Impl>::branch` / `Try::branch` is `?`
/// (`RBigInt::floordiv`'s `self.divmod(other)?`). A local `match` whose
/// Err arm raises ZeroDivisionError (`long_int_divmod`) keeps the raising
/// pair residual (`rbigint.py` `divmod`).
pub(in crate::front::mir) fn divmod_result_escapes_as_result(
    body: &Unstructured,
    llbc: &Llbc,
    dest_local: usize,
) -> bool {
    let mut alias = vec![dest_local];
    let mut grew = true;
    let forward_blocks = forward_reachable_mask(llbc, body);
    while grew {
        grew = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dst) = place.kind else {
                    continue;
                };
                let Some(src) = rvalue_copied_local(rvalue) else {
                    continue;
                };
                let dst = dst as usize;
                if alias.contains(&src) && !alias.contains(&dst) {
                    alias.push(dst);
                    grew = true;
                }
            }
        }
    }
    if alias.contains(&0) {
        return true;
    }
    body.body().iter().enumerate().any(|(bb_idx, bb)| {
        forward_blocks[bb_idx]
            && bb.term_ref(llbc).is_ok_and(|term| match term {
                TermKind::Call { call, .. } => {
                    call_is_result_try_branch(&call.func, llbc)
                        && call
                            .args
                            .iter()
                            .any(|arg| operand_mentions_alias(arg, &alias))
                }
                _ => false,
            })
    })
}

/// Locals a place reads: the root local and every `Index` offset local
/// in the projection chain. `TupleRepr.newtuple` captures those values
/// at construction (`rtuple.py`).
pub(in crate::front::mir) fn place_read_locals(place: &Place) -> Vec<usize> {
    let mut locals = Vec::new();
    if let Some(root) = place_root_local(place) {
        locals.push(root);
    }
    let mut current = place;
    while let PlaceKind::Projection(inner, elem) = &current.kind {
        if let Some(index_local) = projection_elem_index_operand_local(elem) {
            locals.push(index_local);
        }
        current = inner;
    }
    locals
}

/// `(*p).f`: the root local is a pointer the place reads through. The root
/// of `a.f` is the storage itself.
pub(in crate::front::mir) fn place_root_is_dereferenced(place: &Place) -> bool {
    match &place.kind {
        PlaceKind::Projection(inner, elem) => {
            if matches!(inner.kind, PlaceKind::Projection(..)) {
                place_root_is_dereferenced(inner)
            } else {
                matches!(elem, ProjectionElem::Atom(name) if name == "Deref")
            }
        }
        _ => false,
    }
}

/// `Index { offset: Copy/Move(Local(i)), .. }` on a `ProjectionElem`.
fn projection_elem_index_operand_local(elem: &ProjectionElem) -> Option<usize> {
    let ProjectionElem::Tagged(value) = elem else {
        return None;
    };
    let offset = value.as_object()?.get("Index")?.get("offset")?;
    let op: Operand = serde_json::from_value(offset.clone()).ok()?;
    operand_local(Some(&op))
}

/// Roots of projected stores: `Assign` of a projection (`a[i] = ..`) and a
/// `Call` whose destination is a projection of a local (`a[i] = f()`).
/// `lltype.py` `_ptr.__setitem__` is that store.
pub(in crate::front::mir) fn compute_projected_store_roots(
    llbc: &Llbc,
    body: &Unstructured,
    forward: &[bool],
) -> bit_set::BitSet {
    let mut out = bit_set::BitSet::new();
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &bb.statements {
            if let Ok(StmtKind::Assign(dest, _)) = stmt.stmt_kind_ref()
                && matches!(dest.kind, PlaceKind::Projection(..))
                && let Some(root) = place_root_local(dest)
            {
                out.insert(root);
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && matches!(call.dest.kind, PlaceKind::Projection(..))
            && let Some(root) = place_root_local(&call.dest)
        {
            out.insert(root);
        }
    }
    out
}

pub(in crate::front::mir) fn place_root_in_alias(place: &Place, alias: &[usize]) -> bool {
    place_root_local(place).is_some_and(|id| alias.contains(&id))
}

pub(in crate::front::mir) fn operand_mentions_alias(op: &Operand, alias: &[usize]) -> bool {
    match op {
        Operand::Copy(place) | Operand::Move(place) => place_root_in_alias(place, alias),
        Operand::Const(_) => false,
    }
}

pub(in crate::front::mir) fn rvalue_is_alias_copy(rvalue: &Rvalue, alias: &[usize]) -> bool {
    rvalue_copied_local(rvalue).is_some_and(|src| alias.contains(&src))
}

pub(in crate::front::mir) fn rvalue_mentions_alias(rvalue: &Rvalue, alias: &[usize]) -> bool {
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::ShallowInitBox(op, _) => operand_mentions_alias(op, alias),
        Rvalue::BinaryOp(_, lhs, rhs) => {
            operand_mentions_alias(lhs, alias) || operand_mentions_alias(rhs, alias)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_root_in_alias(place, alias)
        }
        Rvalue::Aggregate(_, operands) => {
            operands.iter().any(|op| operand_mentions_alias(op, alias))
        }
        Rvalue::Discriminant(place) | Rvalue::Len(place) => place_root_in_alias(place, alias),
        Rvalue::Repeat { operand: op, .. } => operand_mentions_alias(op, alias),
        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => false,
    }
}

pub(in crate::front::mir) fn place_root_local(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(id) => Some(*id as usize),
        PlaceKind::Projection(inner, _) => place_root_local(inner),
        PlaceKind::Global { .. } | PlaceKind::Unknown => None,
    }
}

pub(in crate::front::mir) fn regular_call_fun_decl_id(kind: &CallKind) -> Option<u64> {
    match kind {
        CallKind::Fun(FunId::Regular { id }) => Some(*id),
        // The payload is `[trait_ref, method_idx]` and does not carry a
        // fun-decl id. Callers that need the method use
        // `trait_payload_path_and_method`.
        CallKind::Trait(_) => None,
        _ => None,
    }
}

/// `RDict::insert` / `RDict::get` / `RDict::get_value` receiver spelling
/// for `__cast_instance_intrinsic`. The calls are the ones
/// [`rdict_insert_or_get_leaf`](crate::translator::rtyper::flowspace_adapter::rdict_insert_or_get_leaf)
/// rewrites to a dict method, so each rewritten call has a `SomeDict`
/// receiver.
///
/// `ll_dict_setitem` / `ll_dict_lookup` (`rordereddict.py`) see an ordered
/// dict. The cast root is the instantiated `RDict<K,V,S>` (references and
/// the raw-pointer prefix stripped) so the receiver annotates as
/// `SomeDict`. A bare `RDict` is not that dict. The monomorphized leaf's
/// hash is not part of the match.
pub(in crate::front::mir) fn rdict_insert_get_cast_root(
    segments: &[String],
    recv_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> Option<String> {
    crate::translator::rtyper::flowspace_adapter::rdict_insert_or_get_leaf(segments)?;
    let spelled = tyref_to_ast_string(recv_ty?, llbc);
    let spelled = if let Some(rest) = spelled.strip_prefix("*const ") {
        rest.to_string()
    } else if let Some(rest) = spelled.strip_prefix("*mut ") {
        rest.to_string()
    } else {
        spelled
    };
    if spelled.starts_with("RDict<") {
        Some(spelled)
    } else {
        None
    }
}

/// Last-leaf template spelling so a matcher keyed on the FunDecl ident
/// still sees `leaf` when `residual_generic_fun_segments` names
/// `leaf__inst_<types>` (`FunctionDesc.cachedgraph` / `getfunctionptr`).
/// Opaque generics keep the template on `segments` and carry the instance
/// names on `GraphIdentity.residual_inst_names`.
pub(in crate::front::mir) fn call_template_leaf(segments: &[String]) -> Option<&str> {
    segments
        .last()
        .map(|leaf| crate::front::clause_spec::template_callable_leaf(leaf))
}

/// `segments` with the last ident rewritten through [`call_template_leaf`].
/// Out-of-crate helpers that still compare the raw last segment
/// (`fmt_path_ends_with`, `rust_vec_std_leaf`) see the template ident.
pub(in crate::front::mir) fn call_segments_with_template_leaf(segments: &[String]) -> Vec<String> {
    match call_template_leaf(segments) {
        Some(leaf) => {
            let mut segs = segments.to_vec();
            if let Some(last) = segs.last_mut() {
                *last = leaf.to_string();
            }
            segs
        }
        None => segments.to_vec(),
    }
}

/// [`fmt_path_ends_with`] on the template last-leaf spelling.
pub(in crate::front::mir) fn call_path_ends_with(segments: &[String], tail: &[&str]) -> bool {
    fmt_path_ends_with(&call_segments_with_template_leaf(segments), tail)
}

/// Direct-call target with the last ident rewritten through
/// [`call_template_leaf`], for matchers that still compare a raw leaf
/// (`is_checked_arith_target`).
pub(in crate::front::mir) fn call_target_with_template_leaf(target: &CallTarget) -> CallTarget {
    match target {
        CallTarget::FunctionPath {
            segments,
            resolved_path,
            fun_decl_id,
            generic_rust_args,
            specialization,
            is_closure_body,
        } => CallTarget::FunctionPath {
            segments: call_segments_with_template_leaf(segments),
            resolved_path: resolved_path.clone(),
            fun_decl_id: fun_decl_id.clone(),
            generic_rust_args: generic_rust_args.clone(),
            specialization: *specialization,
            is_closure_body: *is_closure_body,
        },
        CallTarget::Method {
            name,
            receiver_root,
            resolved_path,
            fun_decl_id,
            branch_payloads,
        } => CallTarget::Method {
            name: crate::front::clause_spec::template_callable_leaf(name).to_string(),
            receiver_root: receiver_root.clone(),
            resolved_path: resolved_path.clone(),
            fun_decl_id: fun_decl_id.clone(),
            branch_payloads: branch_payloads.clone(),
        },
        other => other.clone(),
    }
}

/// [`fmt_path_ends_with_owner_method`] on the template last-leaf spelling.
pub(in crate::front::mir) fn call_path_ends_with_owner_method(
    segments: &[String],
    owner: &[&str],
    trait_path: &[&str],
    leaf: &str,
) -> bool {
    fmt_path_ends_with_owner_method(
        &call_segments_with_template_leaf(segments),
        owner,
        trait_path,
        leaf,
    )
}

/// Call-path segments for a specialized leaf of this declaration.
///
/// A FunDecl with `trait_impl_id` keeps the impl's trait-ref + Self
/// identity (`CallControl.graphs_from` / `Bookkeeper.getdesc`) even when
/// the `Self` type is an ADT. rustc's method-call rule binds owner-leaf
/// to the inherent method; `impl Flags for BuiltinCodeFlags` must not
/// share that slot. Inherent methods (no `trait_impl_id`) stay
/// `CallPath::for_impl_method`.
///
/// Graph names, jitcode names, and every call-target `segments` field
/// keep this spelling so `.jitstats` / snapshots / front-end name
/// matchers do not move. The unique FunDecl walk lives on
/// [`identity_segments`].
pub(in crate::front::mir) fn spec_segments(llbc: &Llbc, fd: &FunDecl, leaf: &str) -> Vec<String> {
    if let Some(impl_id) = trait_impl_id_for_fundecl(fd) {
        if let Some((owner, _)) = impl_method_owner_for_fundecl(llbc, fd) {
            if let Some(identity) = crate::front::clause_spec::render_trait_impl(llbc, impl_id) {
                return trait_impl_identity_path(&owner, &identity, leaf);
            }
            return crate::parse::CallPath::for_trait_impl_method(&owner, impl_id, leaf).segments;
        }
        let stripped = fd.item_meta.name_path_stripped().to_string();
        let module = stripped
            .rsplit_once("::")
            .map(|(module, _)| module)
            .unwrap_or("");
        // Primitive `Self` (`impl PartialOrd<char> for char`): no ADT
        // owner, so `name_path` is `cmp::impls::<Impl>::le` for every
        // width. The impl's trait ref and Self type is that identity.
        if let Some(identity) = crate::front::clause_spec::render_trait_impl(llbc, impl_id)
            && !module.is_empty()
        {
            return trait_impl_identity_path(module, &identity, leaf);
        }
    }
    if let Some((owner, _)) = impl_method_owner_for_fundecl(llbc, fd) {
        // `method-call-expr`: inherent methods are looked up before trait
        // methods for the same receiver. `CallControl.graphs_from` /
        // `Bookkeeper.getdesc` keys on the function object; Charon
        // records that callee as a FunDeclId. An ADT-owned trait-impl
        // method shares the owner's leaf with an inherent of the same
        // name, so it occupies the identity path `lib.rs` already
        // registers; the inherent keeps `for_impl_method`.
        if let Some(impl_id) = trait_impl_id_for_fundecl(fd)
            && let Some(identity) = crate::front::clause_spec::render_trait_impl(llbc, impl_id)
        {
            return trait_impl_identity_path(&owner, &identity, leaf);
        }
        return crate::parse::CallPath::for_impl_method(&owner, leaf).segments;
    }
    let stripped = fd.item_meta.name_path_stripped().to_string();
    let module = stripped
        .rsplit_once("::")
        .map(|(module, _)| module)
        .unwrap_or("");
    // Primitive `Self` (`impl PartialOrd<char> for char`): no ADT owner,
    // so `name_path` is `cmp::impls::<Impl>::le` for every width.
    // `CallControl.graphs_from` keeps one graph per function object;
    // the impl's trait ref and Self type is that identity.
    if let Some(impl_id) = trait_impl_id_for_fundecl(fd)
        && let Some(identity) = crate::front::clause_spec::render_trait_impl(llbc, impl_id)
        && !module.is_empty()
    {
        return trait_impl_identity_path(module, &identity, leaf);
    }
    // Inherent impl Self has no TypeDecl, so `impl_method_owner_for_fundecl`
    // declines. `ItemMeta::name_path` renders every impl as `<Impl>`, and
    // two methods of the same leaf in sibling inherent impls share that
    // path. `spec_fn_name` / `scope_owner_impl_seg` spell Self from the
    // Impl payload (`spec_type_name`); `Bookkeeper.getdesc` keys on the
    // function object, and this identity is that spelling. A unique
    // primitive method keeps the `<Impl>` token std matchers read.
    if let Some(identity) = inherent_impl_callee_identity(llbc, fd, leaf) {
        return trait_impl_identity_path(module, &identity, leaf);
    }
    // Same key `free_function_alias_paths` registers: the module portion
    // of `name_path` is one segment when it contains `<Impl>`, not a
    // split of that token.
    let mut segments: Vec<String> = if module.is_empty() {
        Vec::new()
    } else {
        module.split("::").map(str::to_string).collect()
    };
    segments.push(leaf.to_string());
    segments
}

/// Self type of an inherent impl, spelled from that Impl segment's
/// payload. `None` for a trait impl (`trait_impl_id_for_fundecl`) and
/// when the payload does not name a type. `Bookkeeper.getdesc` keys on
/// the function object; `spec_fn_name` uses the same `spec_type_name`.
///
/// [`inherent_impl_callee_identity`] is the callee-key form used by
/// both [`spec_segments`] and the function header: a bodyful template
/// whose `name_path` is shared by another FunDecl. A Charon instance
/// is already unique via `spec_leaf` (`FunDecl` id). A unique
/// primitive method, and a bodyless foreign residual, keep the
/// `<Impl>` token std matchers read. `leaf` is the spelled leaf, so a
/// translator spec does not take this path.
pub(in crate::front::mir) fn inherent_impl_callee_identity(
    llbc: &Llbc,
    fd: &FunDecl,
    leaf: &str,
) -> Option<String> {
    if instance_leaf(llbc, fd).is_some() {
        return None;
    }
    if !crate::front::clause_spec::decl_has_unstructured_body(fd) {
        return None;
    }
    let stripped = fd.item_meta.name_path_stripped().to_string();
    let (module, path_leaf) = stripped.rsplit_once("::")?;
    if module.is_empty() || path_leaf != leaf {
        return None;
    }
    let identity = inherent_impl_self_identity(llbc, fd)?;
    let path = fd.item_meta.name_path_str();
    llbc.iter_fun_decls()
        .any(|other| other.def_id != fd.def_id && other.item_meta.name_path_str() == path)
        .then_some(identity)
}

/// Trait-impl sibling of [`inherent_impl_callee_identity`]: a trait-impl
/// method whose `Self` has no TypeDecl (`impl Pattern for char`,
/// `impl Pattern for &str`) renders `name_path` as `<Impl>::leaf` for
/// every impl. `Bookkeeper.getdesc` keys on the function object; the
/// impl's trait ref and Self type (`render_trait_impl`) is that identity.
/// Same gating as the inherent form: a bodyful template whose `name_path`
/// another FunDecl shares. A unique impl, and a bodyless foreign residual,
/// keep the `<Impl>` token std matchers read.
pub(in crate::front::mir) fn primitive_trait_impl_callee_identity(
    llbc: &Llbc,
    fd: &FunDecl,
    leaf: &str,
) -> Option<String> {
    if instance_leaf(llbc, fd).is_some() {
        return None;
    }
    if !crate::front::clause_spec::decl_has_unstructured_body(fd) {
        return None;
    }
    let impl_id = trait_impl_id_for_fundecl(fd)?;
    if impl_method_owner_for_fundecl(llbc, fd).is_some() {
        return None;
    }
    let stripped = fd.item_meta.name_path_stripped().to_string();
    let (module, path_leaf) = stripped.rsplit_once("::")?;
    if module.is_empty() || path_leaf != leaf {
        return None;
    }
    let identity = crate::front::clause_spec::render_trait_impl(llbc, impl_id)?;
    let path = fd.item_meta.name_path_str();
    llbc.iter_fun_decls()
        .any(|other| other.def_id != fd.def_id && other.item_meta.name_path_str() == path)
        .then_some(identity)
}

pub(in crate::front::mir) fn inherent_impl_self_identity(
    llbc: &Llbc,
    fd: &FunDecl,
) -> Option<String> {
    let segs = &fd.item_meta.name;
    let last_idx = segs
        .iter()
        .rposition(|segment| matches!(segment, NameSeg::Ident { .. }))?;
    if last_idx == 0 {
        return None;
    }
    let impl_seg = &segs[last_idx - 1];
    if !impl_seg.is_impl() || impl_seg.impl_trait_id().is_some() {
        return None;
    }
    let ty = impl_seg.impl_ty_skip_binder()?;
    let spelling = crate::front::clause_spec::spec_type_name(ty, llbc, 0, false);
    if spelling.is_empty() || spelling == "?dedup" {
        return None;
    }
    Some(spelling)
}

/// One Charon `NameSeg` of a FunDecl or TypeDecl identity walk.
///
/// `bookkeeper.py Bookkeeper.getdesc` keys on the function object, so
/// the identity must be injective per FunDecl. Every segment of the
/// Charon path is kept: Ident via `spec_ident_name`, Impl via
/// `scope_owner_impl_seg` (inherent Self via `spec_type_name`, trait
/// via `render_trait_impl`), other segments via `builtin_path_label`.
/// Dropping a non-Ident segment (an enclosing Impl of a nested type)
/// collides two FunDecls onto one spelling.
fn identity_name_seg(llbc: &Llbc, seg: &NameSeg) -> Option<String> {
    match seg {
        NameSeg::Ident {
            ident: (name, disambiguator),
        } => Some(crate::front::clause_spec::spec_ident_name(
            name,
            *disambiguator,
        )),
        _ if seg.is_impl() => Some(scope_owner_impl_seg(llbc, seg)),
        _ => majit_charon_reader::ullbc::builtin_path_label(seg),
    }
}

/// Unique FunDecl walk (`Bookkeeper.getdesc` / the function object).
///
/// One walk of `item_meta.template_name()` through [`identity_name_seg`]
/// for every non-last-Impl segment. The last Impl before the leaf is
/// `<Impl>` plus the trait identity, or the Self TypeDecl's full path
/// (every segment, same renderer) for an inherent impl. Used by
/// [`identity_path_for_fun_decl`], [`registered_path_for_fun_decl`],
/// and `SemanticFunction.call_segments`.
pub(in crate::front::mir) fn identity_segments(
    llbc: &Llbc,
    fd: &FunDecl,
    leaf: &str,
) -> Vec<String> {
    let segs: Vec<&NameSeg> = fd.item_meta.template_name().collect();
    if segs.is_empty() {
        return vec![leaf.to_string()];
    }
    let leaf_idx = spec_leaf_seg_index(&segs);
    let last_impl = segs[..leaf_idx].iter().rposition(|seg| seg.is_impl());
    // Trait identity comes from this Impl segment. `name` can put
    // Instantiated between Impl and the leaf, so the FunDecl
    // penultimate (`trait_impl_id_for_fundecl`) misses it.
    let identity_seg = last_impl.and_then(|i| {
        segs[i]
            .impl_trait_id()
            .and_then(|id| crate::front::clause_spec::render_trait_impl(llbc, id))
            .map(|identity| format!("<impl {identity}>"))
    });
    let mut segments = Vec::new();
    for (i, seg) in segs.iter().enumerate() {
        if last_impl == Some(i) && seg.is_impl() {
            if let Some(identity) = identity_seg.as_ref() {
                segments.push("<Impl>".to_string());
                segments.push(identity.clone());
            } else {
                // Inherent last Impl. rustc E0592: a type's inherent
                // associated items are unique across all inherent impl
                // blocks of the crate, and Self of an inherent impl is
                // local to that crate, so `<Self TypeDecl path>::<method>`
                // (rustc's `<a::T>::make`) is injective per FunDecl;
                // `bookkeeper.py Bookkeeper.getdesc` keys on the
                // function object, which this stands in for. The impl's
                // module prefix is replaced by that TypeDecl path.
                if let Some(owner) = inherent_impl_self_type_decl_idents(llbc, seg) {
                    segments = owner;
                } else if let Some(owner_leaf) = inherent_impl_self_primitive_leaf(llbc, seg)
                    && segments.last() != Some(&owner_leaf)
                {
                    // Primitive Self (no TypeDecl): walked impl module
                    // plus `spec_type_name` leaf, as before 250. E0592
                    // holds for those impls within their crate
                    // (core/alloc/std lang impls).
                    segments.push(owner_leaf);
                }
                // Generic Self (`Atomic<usize>` vs `Atomic<u32>`) is
                // not that TypeDecl path. Occupancy keeps the impl type
                // when `type_decl_ref_generics` has args (`spec_adt`).
                if inherent_impl_self_has_args(llbc, seg)
                    && let Some(rendered) = identity_name_seg(llbc, seg)
                {
                    segments.push(rendered);
                }
            }
            continue;
        }
        let Some(rendered) = identity_name_seg(llbc, seg) else {
            continue;
        };
        if i == leaf_idx {
            let ident_name = match seg {
                NameSeg::Ident { ident: (name, _) } => Some(name.as_str()),
                _ => None,
            };
            segments.push(attach_leaf_arg(&rendered, ident_name, leaf));
        } else {
            segments.push(rendered);
        }
    }
    // `template_name` drops `Instantiated`. A Charon instance occupies
    // `spec_leaf` (`FunctionDesc.cachedgraph`). HOST_ENV and a
    // declaration Charon did not instantiate keep this occupancy key
    // (`ItemMeta::instantiation`).
    if instance_leaf(llbc, fd).is_none() {
        let (type_args, const_args) = identity_instantiation(llbc, fd.item_meta.instantiation());
        if (!type_args.is_empty() || !const_args.is_empty())
            && let Some(last) = segments.last_mut()
        {
            *last = format_instantiated_identity(last, &type_args, &const_args);
        }
    }
    segments
}

/// Every segment of this inherent Impl's Self TypeDecl
/// `template_name()`, each rendered with [`identity_name_seg`] — the
/// same per-segment renderer `identity_segments` uses for the FunDecl's
/// own non-leaf segments. Not `name_path_stripped` (harvest spelling).
fn inherent_impl_self_type_decl_idents(llbc: &Llbc, seg: &NameSeg) -> Option<Vec<String>> {
    let adt_def_id = resolve_impl_owner_adt_def_id_free(llbc, seg)?;
    let td = llbc.type_by_id(adt_def_id)?;
    let segs: Vec<String> = td
        .item_meta
        .template_name()
        .filter_map(|name_seg| identity_name_seg(llbc, name_seg))
        .collect();
    (!segs.is_empty()).then_some(segs)
}

/// Primitive inherent Self (no ADT TypeDecl): `spec_type_name` leaf.
fn inherent_impl_self_primitive_leaf(llbc: &Llbc, seg: &NameSeg) -> Option<String> {
    if resolve_impl_owner_adt_def_id_free(llbc, seg).is_some() {
        return None;
    }
    let ty = seg.impl_ty_skip_binder()?;
    let name = crate::front::clause_spec::spec_type_name(ty, llbc, 0, false);
    (!name.is_empty()).then_some(name)
}

/// Whether inherent Self carries type or const args.
///
/// Same GenericArgs `spec_adt` reads through `type_decl_ref_generics`
/// (`Adt.generics`, else the TypeDecl `instantiation`).
fn inherent_impl_self_has_args(llbc: &Llbc, seg: &NameSeg) -> bool {
    let Some(ty) = seg.impl_ty_skip_binder() else {
        return false;
    };
    instantiation_generic_args(ty, llbc).is_some_and(generic_args_are_nonempty)
}

/// The callable leaf's index in `template_name`: a trailing Builtin
/// (`VTableMethod`, `ClosureAsFn`, …) is the leaf and the Idents before
/// it stay in the path; otherwise the last Ident is the leaf.
fn spec_leaf_seg_index(segs: &[&NameSeg]) -> usize {
    if segs
        .last()
        .and_then(|seg| majit_charon_reader::ullbc::builtin_path_label(seg))
        .is_some()
    {
        return segs.len() - 1;
    }
    segs.iter()
        .rposition(|seg| matches!(seg, NameSeg::Ident { .. }))
        .unwrap_or(segs.len() - 1)
}

/// Attach `instance_leaf`'s specialization suffix to the leaf segment.
/// `leaf.strip_prefix` of that segment's rendered form (and of an Ident's
/// own name, so `#N` survives a `name_path` leaf that omitted it).
fn attach_leaf_arg(rendered: &str, ident_name: Option<&str>, leaf: &str) -> String {
    if leaf == rendered {
        return rendered.to_string();
    }
    if let Some(suffix) = leaf.strip_prefix(rendered) {
        return format!("{rendered}{suffix}");
    }
    if let Some(name) = ident_name {
        if leaf == name {
            return rendered.to_string();
        }
        if let Some(suffix) = leaf.strip_prefix(name) {
            return format!("{rendered}{suffix}");
        }
    }
    leaf.to_string()
}

pub(in crate::front::mir) fn registered_leaf(llbc: &Llbc, fd: &FunDecl) -> String {
    match instance_leaf(llbc, fd) {
        Some(leaf) => leaf,
        None => fd
            .item_meta
            .name_path_str()
            .rsplit("::")
            .next()
            .unwrap_or("fn")
            .to_string(),
    }
}

/// Inherent-impl UFCS `Owner::method` using the owner TypeDecl's full
/// `name_path`. Trait-impl methods use `<Self as Trait>::method` instead.
/// `None` when the FunDecl is not an inherent impl or the owner ADT is
/// unresolved — the catalog then keeps `name_path`, which still contains
/// the `Impl` path element and is not a Rust path.
pub(crate) fn inherent_callable_rust_path(llbc: &Llbc, fd: &FunDecl) -> Option<String> {
    if fd.item_meta.trait_impl_id().is_some() {
        return None;
    }
    let segs = &fd.item_meta.name;
    let last_idx = segs
        .iter()
        .rposition(|s| matches!(s, NameSeg::Ident { .. }))?;
    let leaf = match &segs[last_idx] {
        NameSeg::Ident { ident: (s, _) } => s.clone(),
        _ => return None,
    };
    if last_idx == 0 {
        return None;
    }
    let impl_seg = &segs[last_idx - 1];
    if !impl_seg.is_impl() || impl_seg.impl_trait_id().is_some() {
        return None;
    }
    let adt_def_id = resolve_impl_owner_adt_def_id_free(llbc, impl_seg)?;
    let td = llbc.type_by_id(adt_def_id)?;
    let owner = td.item_meta.name_path();
    if owner.is_empty() {
        return None;
    }
    Some(format!("{owner}::{leaf}"))
}

/// Identity `CallPath` for this FunDecl under `leaf` and
/// `specialization` (`description.py FunctionDesc.cachedgraph(key)`).
/// `attach_leaf_arg` keeps a `__spec_*` suffix on the leaf segment so
/// a specialized copy is not the base graph.
pub fn identity_path_for_fun_decl(
    llbc: &Llbc,
    fd: &FunDecl,
    leaf: &str,
    specialization: crate::parse::GraphSpecialization,
) -> crate::parse::CallPath {
    let mut path = crate::parse::CallPath::from_segments(identity_segments(llbc, fd, leaf));
    path.specialization = specialization;
    path
}

/// The `CallPath` `lib.rs` registers for this FunDecl: the unique
/// [`identity_segments`] walk with [`registered_leaf`] and Regular, so a
/// Fun call and a Trait call that resolve to this declaration share one
/// registry key.
pub fn registered_path_for_fun_decl(llbc: &Llbc, fd: &FunDecl) -> crate::parse::CallPath {
    identity_path_for_fun_decl(
        llbc,
        fd,
        &registered_leaf(llbc, fd),
        crate::parse::GraphSpecialization::Regular,
    )
}

/// Harvest `spec_segments` CallPath. `CallTarget::Method.resolved_path`
/// stays this spelling (`graphs_from` / `cachedgraph` alt_name). Unique
/// identity lives on `CallTarget::FunctionPath.resolved_path`.
pub fn harvest_path_for_fun_decl(llbc: &Llbc, fd: &FunDecl) -> crate::parse::CallPath {
    crate::parse::CallPath::from_segments(spec_segments(llbc, fd, &registered_leaf(llbc, fd)))
}

/// Stamp the FunDecl key that `target_to_path` reads: harvest on Method,
/// unique identity with the call's own leaf and specialization on
/// FunctionPath (`FunctionDesc.cachedgraph` / `getfunctionptr(graph)`).
/// A residual `__inst_` FunctionPath keeps that identity spelling; Method
/// and unsuffixed FunctionPath are unchanged.
pub fn stamp_call_target_fun_decl(
    target: crate::model::CallTarget,
    llbc: &Llbc,
    fd: &FunDecl,
) -> crate::model::CallTarget {
    let path = match &target {
        crate::model::CallTarget::Method { .. } => harvest_path_for_fun_decl(llbc, fd),
        crate::model::CallTarget::FunctionPath {
            segments,
            specialization,
            ..
        } => {
            let leaf = segments
                .last()
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| registered_leaf(llbc, fd));
            identity_path_for_fun_decl(llbc, fd, &leaf, *specialization)
        }
        _ => registered_path_for_fun_decl(llbc, fd),
    };
    let target = target.with_resolved_path(path);
    if fun_decl_is_closure_body(llbc, fd) {
        target.with_closure_body()
    } else {
        target
    }
}

/// The `()` type expected by drop glue.
pub(in crate::front::mir) fn unit_tyref() -> TyRef {
    TyRef::Other(
        serde_json::json!({
            "Adt": {
                "id": 0, "builtin": "Tuple",
                "generics": {
                    "regions": [],
                    "types": [],
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        })
        .into(),
    )
}
/// The scalar `TypedItemsBlock` accessor, kept separate from the object-array
/// pair because its consumers must emit `GcArray(Signed|Float)` operations,
/// never reference-array operations.
pub(in crate::front::mir) fn regular_call_is_typed_items_block_accessor(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id).is_some_and(|fd| {
        let name = fd.item_meta.name_path_str();
        is_typed_items_block_base_accessor(&name) || is_typed_array_base_adapter(&name)
    })
}

/// `<[T]>::as_ptr` / `as_mut_ptr`: the data word of a slice pair.
pub(in crate::front::mir) fn regular_call_is_core_slice_as_ptr(
    reg: &RegularCall,
    llbc: &Llbc,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id).is_some_and(|fd| {
        let name = fd.item_meta.name_path_str();
        matches!(
            core_slice_inherent_leaf(&name),
            Some("as_ptr" | "as_mut_ptr")
        )
    })
}

/// The [`TyRef`] of a plain-place [`Operand`], or `None` for a
/// constant.  The borrow tracks the operand, so callers reading a
/// receiver type from a raw `CallPayload` (the deferred-write liveness
/// pre-pass) need not clone it like [`Lowering::lower_call`] does.
pub(in crate::front::mir) fn operand_tyref(op: &Operand) -> Option<&TyRef> {
    match op {
        Operand::Copy(p) | Operand::Move(p) => Some(&p.ty),
        Operand::Const(_) => None,
    }
}

/// Declared type of an `Operand::Const`.
///
/// Charon stores it beside the literal (`{"ty": {"Deduplicated": N}}` or an
/// inline `Value`). [`operand_tyref`] stays place-only; the rbigint
/// constructor gate is the caller that has to see a constant word.
pub(in crate::front::mir) fn const_operand_tyref(op: &Operand, llbc: &Llbc) -> Option<TyRef> {
    let Operand::Const(value) = op else {
        return None;
    };
    serde_json::from_value(llbc.const_expr_ty(value)?.clone()).ok()
}

/// `{"Scalar": "Bool"}`, after dedup.
pub(in crate::front::mir) fn tyref_is_literal_bool(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    node.as_object()
        .and_then(|obj| obj.get("Scalar"))
        .and_then(serde_json::Value::as_str)
        == Some("Bool")
}

/// The decomposed brick-3 element-`add` gate
/// ([`Lowering::is_list_items_elem_ptr_add`]), taking pieces both the
/// call-lowering intercept (which has already moved `call.func` /
/// `call.args` out of the payload) and the deferred-write liveness
/// pre-pass (which still holds the raw [`CallPayload`]) can supply, so
/// both agree on exactly which `.add` calls become array ops.
pub(in crate::front::mir) fn is_list_items_elem_ptr_add_parts(
    reg: &RegularCall,
    args_len: usize,
    base_local: Option<usize>,
    base_ty: Option<&TyRef>,
    dest_local: usize,
    body: &Unstructured,
    llbc: &Llbc,
) -> bool {
    args_len == 2
        && regular_call_is_ptr_add(reg, llbc)
        && base_ty.is_some_and(|ty| is_object_ref_items_ptr(ty, llbc))
        && base_local.is_some_and(|base| base_traces_to_items_block_accessor(body, base, llbc))
        && add_dest_used_only_as_single_deref(llbc, body, dest_local)
}

/// String-list half of brick 3: the element pointer is a pointer to an rstr
/// payload ([`is_str_ref_items_ptr`]), read out of an `ItemsBlock`.
pub(in crate::front::mir) fn is_string_items_elem_ptr_add_parts(
    reg: &RegularCall,
    args_len: usize,
    base_local: Option<usize>,
    base_ty: Option<&TyRef>,
    dest_local: usize,
    body: &Unstructured,
    llbc: &Llbc,
) -> bool {
    args_len == 2
        && regular_call_is_ptr_add(reg, llbc)
        && base_ty.is_some_and(|ty| is_str_ref_items_ptr(ty, llbc))
        && base_local.is_some_and(|base| base_traces_to_items_block_accessor(body, base, llbc))
        && add_dest_used_only_as_single_deref(llbc, body, dest_local)
}

/// Scalar half of brick 3. The physical `TypedItemsBlock` stores only the two
/// RPython array families declared by `rlist.rs`: `GcArray(Signed)` (`i64`)
/// and `GcArray(Float)` (`f64`). Other raw-pointer pointees remain residual.
pub(in crate::front::mir) fn is_typed_items_elem_ptr_add_parts(
    reg: &RegularCall,
    args_len: usize,
    base_local: Option<usize>,
    base_ty: Option<&TyRef>,
    dest_local: usize,
    body: &Unstructured,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    args_len == 2
        && regular_call_is_ptr_add(reg, llbc)
        && base_ty.is_some_and(|ty| raw_ptr_typed_items_element(ty, llbc, struct_fields).is_some())
        && base_local
            .is_some_and(|base| base_traces_to_typed_items_block_accessor(body, base, llbc))
        && add_dest_used_only_as_single_deref(llbc, body, dest_local)
}

pub(in crate::front::mir) fn is_u8_slice_elem_ptr_add_parts(
    reg: &RegularCall,
    args_len: usize,
    base_local: Option<usize>,
    base_ty: Option<&TyRef>,
    index_local: Option<usize>,
    dest_local: usize,
    body: &Unstructured,
    llbc: &Llbc,
) -> bool {
    args_len == 2
        && regular_call_is_ptr_add(reg, llbc)
        && base_ty.is_some_and(|ty| raw_ptr_u8_slice_element(ty, llbc).is_some())
        && index_local.is_some()
        && base_local.is_some_and(|base| {
            base_traces_to_items_block_accessor_matching(
                body,
                base,
                llbc,
                regular_call_is_slice_as_ptr,
            )
        })
        && add_dest_used_only_as_single_deref(llbc, body, dest_local)
}

pub(in crate::front::mir) fn regular_call_is_slice_as_ptr(reg: &RegularCall, llbc: &Llbc) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id).is_some_and(|fd| {
        matches!(
            fd.item_meta.name_path_str(),
            "core::slice::<Impl>::as_ptr" | "core::slice::<Impl>::as_mut_ptr"
        )
    })
}

/// Whether MIR local `base` — the receiver of a `*base.add(idx)` over
/// `*mut PyObjectRef` — traces, through plain `Copy` / `Move` aliases,
/// to the result of an `items_block_items_base` / `items_block_items_ptr`
/// call.  Those accessors are the only `*mut PyObjectRef` producers
/// brick 1 rewrites to return the `ItemsBlock` *header*, so the matching
/// `ArrayRead` / `ArrayWrite` `base_size = ITEMS_BLOCK_ITEMS_OFFSET`
/// re-adds the header offset to reach `items[0]`.  A pointer from any
/// other source (`FixedObjectArray::items_mut_ptr`, `null_mut`, a
/// chained `.add`) already points at the items, so re-adding the offset
/// would overshoot by one element — such a base keeps its residual
/// `add` and falls to the legacy walker.  A multiply-defined or
/// non-`Copy`-produced local is ambiguous and rejected.
pub(in crate::front::mir) fn base_traces_to_items_block_accessor(
    body: &Unstructured,
    base: usize,
    llbc: &Llbc,
) -> bool {
    base_traces_to_items_block_accessor_matching(
        body,
        base,
        llbc,
        regular_call_is_items_block_accessor,
    )
}

pub(in crate::front::mir) fn base_traces_to_typed_items_block_accessor(
    body: &Unstructured,
    base: usize,
    llbc: &Llbc,
) -> bool {
    base_traces_to_items_block_accessor_matching(
        body,
        base,
        llbc,
        regular_call_is_typed_items_block_accessor,
    )
}

pub(in crate::front::mir) fn base_traces_to_items_block_accessor_matching(
    body: &Unstructured,
    base: usize,
    llbc: &Llbc,
    matches_accessor: fn(&RegularCall, &Llbc) -> bool,
) -> bool {
    let mut cur = base;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for _ in 0..32 {
        let mut producers = 0usize;
        let mut copy_src: Option<usize> = None;
        let mut is_accessor = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                if let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref()
                    && matches!(&place.kind, PlaceKind::Local(i) if *i as usize == cur)
                {
                    producers += 1;
                    match &rvalue {
                        Rvalue::Use(op, _) => copy_src = operand_local(Some(op)),
                        // `typed_items_block_items_base(..) as *const i64`
                        // changes only the raw-pointer pointee spelling. The
                        // address is identical, so follow it exactly as
                        // RPython follows `cast_pointer` while retaining the
                        // final pointee type for the array descr.
                        Rvalue::Cast(_, op, target_ty)
                            if tyref_node(target_ty, llbc)
                                .and_then(|node| type_node_raw_ptr_pointee(node, llbc))
                                .is_some()
                                && operand_tyref(op).is_some_and(|source_ty| {
                                    tyref_node(source_ty, llbc)
                                        .and_then(|node| type_node_raw_ptr_pointee(node, llbc))
                                        .is_some()
                                }) =>
                        {
                            copy_src = operand_local(Some(op));
                        }
                        // Charon also serializes raw pointer casts through its
                        // older `UnaryOp({Cast: RawPtr(..)}, operand)` form.
                        // It is the same address-preserving cast as the
                        // dedicated `Rvalue::Cast` arm above.
                        Rvalue::UnaryOp(kind, op)
                            if unary_op_is_cast(kind)
                                && tyref_node(&place.ty, llbc)
                                    .and_then(|node| type_node_raw_ptr_pointee(node, llbc))
                                    .is_some()
                                && operand_tyref(op).is_some_and(|source_ty| {
                                    tyref_node(source_ty, llbc)
                                        .and_then(|node| type_node_raw_ptr_pointee(node, llbc))
                                        .is_some()
                                }) =>
                        {
                            copy_src = operand_local(Some(op));
                        }
                        _ => {}
                    }
                }
            }
            if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
                && matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == cur)
            {
                producers += 1;
                if let CallFunc::Regular(reg) = &call.func
                    && matches_accessor(reg, llbc)
                {
                    is_accessor = true;
                }
            }
        }
        if producers != 1 {
            return false;
        }
        if is_accessor {
            return true;
        }
        match copy_src {
            Some(src) => cur = src,
            None => return false,
        }
    }
    false
}

/// How a place / operand references the brick-3 `add`-result local
/// `dest`, as seen by [`add_dest_used_only_as_single_deref`].
pub(in crate::front::mir) enum DestRef {
    /// Does not reference `dest`.
    None,
    /// `*dest` exactly — the element load / store the array op models.
    Deref,
    /// References `dest` some other way (passed by value, re-borrowed,
    /// a deeper projection) — the raw pointer escapes the load / store.
    Other,
}

/// Whether a place's projection chain bottoms out at `Local(dest)`.
pub(in crate::front::mir) fn place_references_local(place: &Place, dest: usize) -> bool {
    match &place.kind {
        PlaceKind::Local(i) => *i as usize == dest,
        PlaceKind::Projection(inner, _) => place_references_local(inner, dest),
        PlaceKind::Global { .. } | PlaceKind::Unknown => false,
    }
}

/// The local of a place that is exactly `*Local(q)` — `Projection(Local(q),
/// Deref)` with nothing layered on top.
pub(in crate::front::mir) fn place_immediate_deref_local(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    if !matches!(elem, ProjectionElem::Atom(s) if s == "Deref") {
        return None;
    }
    match inner.kind {
        PlaceKind::Local(i) => Some(i as usize),
        _ => None,
    }
}

/// Whether a place is exactly `*Local(dest)` — `Projection(Local(dest),
/// Deref)` with nothing layered on top.
pub(in crate::front::mir) fn place_is_immediate_deref_of(place: &Place, dest: usize) -> bool {
    place_immediate_deref_local(place) == Some(dest)
}

/// Classify how a read-position operand references `dest`.
pub(in crate::front::mir) fn operand_dest_ref(op: &Operand, dest: usize) -> DestRef {
    let (Operand::Copy(p) | Operand::Move(p)) = op else {
        return DestRef::None;
    };
    if place_is_immediate_deref_of(p, dest) {
        DestRef::Deref
    } else if place_references_local(p, dest) {
        DestRef::Other
    } else {
        DestRef::None
    }
}

pub(in crate::front::mir) fn bump_dest_ref(r: DestRef, derefs: &mut usize, other: &mut usize) {
    match r {
        DestRef::Deref => *derefs += 1,
        DestRef::Other => *other += 1,
        DestRef::None => {}
    }
}

/// Classify a write-target place's reference to `dest`: a bare
/// `Local(dest)` is the `add` definition, `*dest` a deref store, and any
/// other reference an escape.
pub(in crate::front::mir) fn classify_write_place(
    place: &Place,
    dest: usize,
    defs: &mut usize,
    derefs: &mut usize,
    other: &mut usize,
) {
    if matches!(place.kind, PlaceKind::Local(i) if i as usize == dest) {
        *defs += 1;
    } else if place_is_immediate_deref_of(place, dest) {
        *derefs += 1;
    } else if place_references_local(place, dest) {
        *other += 1;
    }
}

pub(in crate::front::mir) fn scan_rvalue_dest_ref(
    rvalue: &Rvalue,
    dest: usize,
    derefs: &mut usize,
    other: &mut usize,
) {
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::Repeat { operand: op, .. }
        | Rvalue::ShallowInitBox(op, _) => bump_dest_ref(operand_dest_ref(op, dest), derefs, other),
        Rvalue::BinaryOp(_, lhs, rhs) => {
            bump_dest_ref(operand_dest_ref(lhs, dest), derefs, other);
            bump_dest_ref(operand_dest_ref(rhs, dest), derefs, other);
        }
        // A re-borrow / `Len` / `Discriminant` of `dest` is not a plain
        // element load, so any reference to `dest` here escapes.
        Rvalue::Ref { place, .. }
        | Rvalue::RawPtr { place, .. }
        | Rvalue::Len(place)
        | Rvalue::Discriminant(place) => {
            if place_references_local(place, dest) {
                *other += 1;
            }
        }
        Rvalue::Aggregate(_, operands) => {
            for op in operands {
                bump_dest_ref(operand_dest_ref(op, dest), derefs, other);
            }
        }
        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => {}
    }
}

/// The brick-3 escape guard: whether the `.add`-result local `dest` is
/// used in the body *only* as a single dereference — exactly one
/// definition (the `add` itself), exactly one `*dest` read **or** `*dest
/// = v` write, and no other appearance.  A raw pointer that is passed by
/// value (`ptr::copy(p, ..)`), used as the base of a further `.add`,
/// re-borrowed, or read twice leaves the element load / store model the
/// `ArrayRead` / `ArrayWrite` captures, so the `add` must stay residual.
/// `StorageLive` / `StorageDead` / `PlaceMention` are borrow-ck markers,
/// not loads, so they are ignored.
pub(in crate::front::mir) struct DestDerefCensus {
    pub(in crate::front::mir) defs: usize,
    /// `*dest` appearing in a read position.
    pub(in crate::front::mir) read_derefs: usize,
    /// `*dest = v`.
    pub(in crate::front::mir) write_derefs: usize,
    pub(in crate::front::mir) other: usize,
}

pub(in crate::front::mir) fn dest_deref_census(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> DestDerefCensus {
    let mut census = DestDerefCensus {
        defs: 0,
        read_derefs: 0,
        write_derefs: 0,
        other: 0,
    };
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    scan_rvalue_dest_ref(rvalue, dest, &mut census.read_derefs, &mut census.other);
                    classify_write_place(
                        place,
                        dest,
                        &mut census.defs,
                        &mut census.write_derefs,
                        &mut census.other,
                    );
                }
                Ok(StmtKind::Assert(assert)) => bump_dest_ref(
                    operand_dest_ref(&assert.cond, dest),
                    &mut census.read_derefs,
                    &mut census.other,
                ),
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Switch { discr, .. }) => bump_dest_ref(
                operand_dest_ref(discr, dest),
                &mut census.read_derefs,
                &mut census.other,
            ),
            Ok(TermKind::Call { call, .. }) => {
                if let CallFunc::Dynamic(op, _) = &call.func {
                    bump_dest_ref(
                        operand_dest_ref(op, dest),
                        &mut census.read_derefs,
                        &mut census.other,
                    );
                }
                for arg in &call.args {
                    bump_dest_ref(
                        operand_dest_ref(arg, dest),
                        &mut census.read_derefs,
                        &mut census.other,
                    );
                }
                classify_write_place(
                    &call.dest,
                    dest,
                    &mut census.defs,
                    &mut census.write_derefs,
                    &mut census.other,
                );
            }
            Ok(TermKind::Assert { assert, .. }) => bump_dest_ref(
                operand_dest_ref(&assert.cond, dest),
                &mut census.read_derefs,
                &mut census.other,
            ),
            _ => {}
        }
    }
    census
}

pub(in crate::front::mir) fn add_dest_used_only_as_single_deref(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    let census = dest_deref_census(llbc, body, dest);
    census.defs == 1 && census.read_derefs + census.write_derefs == 1 && census.other == 0
}

/// `*dest = v` with no load of `*dest` and no escaping use.
///
/// `ll_setitem_fast` does not read the old item. The `index_mut` arm
/// otherwise emits that read (`list.getitem`) before the store.
pub(in crate::front::mir) fn add_dest_used_only_as_single_write_deref(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    let census = dest_deref_census(llbc, body, dest);
    census.defs == 1 && census.write_derefs == 1 && census.read_derefs == 0 && census.other == 0
}

/// `*p` read of an `.add` result, with no store and no escaping use.
pub(in crate::front::mir) fn add_dest_used_only_as_single_read_deref(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    let census = dest_deref_census(llbc, body, dest);
    census.defs == 1 && census.read_derefs == 1 && census.write_derefs == 0 && census.other == 0
}

/// The MIR local `d` of `(*d).field`.
///
/// `elem` is the outer `Field` projection and `inner` is the `*d` place.
/// A bare `*d`, a deeper projection, or an index is `None`.
pub(in crate::front::mir) fn struct_field_deref_local(
    inner: &Place,
    elem: &ProjectionElem,
) -> Option<usize> {
    let ProjectionElem::Tagged(payload) = elem else {
        return None;
    };
    if !payload
        .as_object()
        .is_some_and(|map| map.contains_key("Field"))
    {
        return None;
    }
    let PlaceKind::Projection(pre, ProjectionElem::Atom(name)) = &inner.kind else {
        return None;
    };
    if name != "Deref" {
        return None;
    }
    match pre.kind {
        PlaceKind::Local(local) => Some(local as usize),
        _ => None,
    }
}

/// The MIR local of `(*Local).field`, or `None` when `place` is not that shape.
pub(in crate::front::mir) fn struct_field_place_local(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    struct_field_deref_local(inner, elem)
}

pub(in crate::front::mir) fn projection_elem_is_index(elem: &ProjectionElem) -> bool {
    matches!(
        elem,
        ProjectionElem::Tagged(payload)
            if payload
                .as_object()
                .is_some_and(|map| map.contains_key("Index"))
    )
}

/// Whether `place` is `(*Local(dest)).field` or `(*Local(dest)).field[i]`.
///
/// `create_utf8_index_storage` writes `storage[current].baseindex` as the
/// first shape and `storage[current].ofs[i]` as the second
/// (`rutf8.py` `create_utf8_index_storage`). A further field, a bare
/// deref, or `(*dest)[i]` stays residual, except
/// [`place_is_identity_payload_of_struct_field`].
pub(in crate::front::mir) fn place_is_immediate_struct_field_of(
    place: &Place,
    dest: usize,
) -> bool {
    if struct_field_place_local(place) == Some(dest) {
        return true;
    }
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return false;
    };
    projection_elem_is_index(elem) && struct_field_place_local(inner) == Some(dest)
}

/// `(*dest).field.0` when `.field` is a one-word transparent wrapper
/// (`tyref_is_identity_field_word`: STR pointer newtype, integer
/// newtype, thin pointer). That extra hop is identity on the word
/// (`rordereddict.py` `get_ll_dict` key is STR; construction and `.0`
/// are identity), so the add dest is still only used as a struct field.
pub(in crate::front::mir) fn place_is_identity_payload_of_struct_field(
    place: &Place,
    dest: usize,
    llbc: &Llbc,
) -> bool {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return false;
    };
    let ProjectionElem::Tagged(payload) = elem else {
        return false;
    };
    if !payload
        .as_object()
        .is_some_and(|map| map.contains_key("Field"))
    {
        return false;
    }
    place_is_immediate_struct_field_of(inner, dest) && tyref_is_identity_field_word(&inner.ty, llbc)
}

/// How a place / operand references the struct-field `add` destination.
pub(in crate::front::mir) enum StructFieldUse {
    None,
    /// `(*dest).field` as a value, including a cast or aggregate operand.
    Field,
    /// The pointer escapes: a copy, a bare deref, a whole-struct
    /// reborrow, or a deeper projection.
    Other,
}

pub(in crate::front::mir) fn operand_struct_field_use(op: &Operand, dest: usize) -> StructFieldUse {
    let (Operand::Copy(place) | Operand::Move(place)) = op else {
        return StructFieldUse::None;
    };
    if place_is_immediate_struct_field_of(place, dest) {
        StructFieldUse::Field
    } else if place_references_local(place, dest) {
        StructFieldUse::Other
    } else {
        StructFieldUse::None
    }
}

pub(in crate::front::mir) fn bump_struct_field_use(
    use_kind: StructFieldUse,
    fields: &mut usize,
    other: &mut usize,
) {
    match use_kind {
        StructFieldUse::Field => *fields += 1,
        StructFieldUse::Other => *other += 1,
        StructFieldUse::None => {}
    }
}

pub(in crate::front::mir) fn classify_struct_field_write(
    place: &Place,
    dest: usize,
    llbc: &Llbc,
    defs: &mut usize,
    fields: &mut usize,
    other: &mut usize,
) {
    if matches!(place.kind, PlaceKind::Local(local) if local as usize == dest) {
        *defs += 1;
    } else if place_is_immediate_struct_field_of(place, dest)
        || place_is_identity_payload_of_struct_field(place, dest, llbc)
    {
        *fields += 1;
    } else if place_references_local(place, dest) {
        *other += 1;
    }
}

/// `&(*dest).field` / `&raw (*dest).field` of a copy scalar, thin
/// pointer, GCREF word, transparent wrapper of those, a TypeVar
/// (generic `Entry<K, V>` payloads), or a zero-sized field (`()`,
/// empty tuple, field-less struct). A ZST carries no addressable
/// word (`lltype.Void`; `Struct._names_without_voids`) and the
/// borrow is still `entries[i].value` (`ll_getitem_fast` /
/// `InteriorPtrRepr.rtype_getattr`). A nested aggregate's address,
/// a whole-struct `&*p`, and an unresolved fixture type stay other.
pub(in crate::front::mir) fn tyref_is_identity_field_word(ty: &TyRef, llbc: &Llbc) -> bool {
    fn leaf(ty: &TyRef, llbc: &Llbc) -> bool {
        tyref_is_copy_scalar_or_thin_ptr(ty, llbc)
            || tyref_is_gcref_spelling(ty, llbc)
            || tyref_node(ty, llbc)
                .and_then(|n| strip_ty_indirections(n, llbc))
                .is_some_and(|n| n.get("TypeVar").is_some())
            || field_is_zst(ty, llbc)
    }
    if leaf(ty, llbc) {
        return true;
    }
    let Some((idx, _)) = tyref_transparent_nonzst_field(ty, llbc) else {
        return false;
    };
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    let Some(decl) = adt_node_def_id(node).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    let Some(fields) = type_decl_struct_fields(decl, llbc) else {
        return false;
    };
    fields.get(idx).is_some_and(|field| leaf(&field.ty, llbc))
}

pub(in crate::front::mir) fn scan_rvalue_struct_field(
    rvalue: &Rvalue,
    dest: usize,
    llbc: &Llbc,
    fields: &mut usize,
    other: &mut usize,
) {
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::Repeat { operand: op, .. }
        | Rvalue::ShallowInitBox(op, _) => {
            bump_struct_field_use(operand_struct_field_use(op, dest), fields, other);
        }
        Rvalue::BinaryOp(_, lhs, rhs) => {
            bump_struct_field_use(operand_struct_field_use(lhs, dest), fields, other);
            bump_struct_field_use(operand_struct_field_use(rhs, dest), fields, other);
        }
        // A shared borrow of a word field reads it (`ll_getitem_fast`). A
        // mutable borrow is the address a later store goes through, so it
        // is the InteriorPtr element (`rtype_getitem`), not a value.
        Rvalue::Ref { place, kind, .. } | Rvalue::RawPtr { place, kind, .. } => {
            if struct_field_place_local(place) == Some(dest)
                && kind.as_str() == Some("Shared")
                && tyref_is_identity_field_word(&place.ty, llbc)
            {
                *fields += 1;
            } else if place_references_local(place, dest) {
                *other += 1;
            }
        }
        // Length and discriminant are not value field uses, even when
        // the place is exactly `(*dest).field`.
        Rvalue::Len(place) | Rvalue::Discriminant(place) => {
            if place_references_local(place, dest) {
                *other += 1;
            }
        }
        Rvalue::Aggregate(_, operands) => {
            for op in operands {
                bump_struct_field_use(operand_struct_field_use(op, dest), fields, other);
            }
        }
        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => {}
    }
}

pub(in crate::front::mir) struct StructFieldCensus {
    pub(in crate::front::mir) defs: usize,
    pub(in crate::front::mir) fields: usize,
    pub(in crate::front::mir) other: usize,
    /// Locals defined as a transparent whole-entry alias of `dest`:
    /// `alias = &*dest`, `alias = &mut *dest`, or `alias = copy/move dest`.
    pub(in crate::front::mir) aliases: Vec<usize>,
}

/// Source local of a whole-entry alias rvalue (`rordereddict.py`
/// `entries[i].f_valid` via `e = entries[i]` then `e.f_valid`).
/// `alias = &*src`, `alias = &mut *src`, and `alias = copy/move src`.
pub(in crate::front::mir) fn whole_entry_alias_source(rvalue: &Rvalue) -> Option<usize> {
    match rvalue {
        Rvalue::Use(op, _) => operand_local(Some(op)),
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
                return None;
            };
            if name != "Deref" {
                return None;
            }
            match inner.kind {
                PlaceKind::Local(local) => Some(local as usize),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn struct_field_census(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> StructFieldCensus {
    let mut census = StructFieldCensus {
        defs: 0,
        fields: 0,
        other: 0,
        aliases: Vec::new(),
    };
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if let PlaceKind::Local(bind) = place.kind {
                        let bind = bind as usize;
                        if bind != dest && whole_entry_alias_source(rvalue) == Some(dest) {
                            if !census.aliases.contains(&bind) {
                                census.aliases.push(bind);
                            }
                            classify_struct_field_write(
                                place,
                                dest,
                                llbc,
                                &mut census.defs,
                                &mut census.fields,
                                &mut census.other,
                            );
                            continue;
                        }
                    }
                    scan_rvalue_struct_field(
                        rvalue,
                        dest,
                        llbc,
                        &mut census.fields,
                        &mut census.other,
                    );
                    classify_struct_field_write(
                        place,
                        dest,
                        llbc,
                        &mut census.defs,
                        &mut census.fields,
                        &mut census.other,
                    );
                }
                Ok(StmtKind::Assert(assert)) => bump_struct_field_use(
                    operand_struct_field_use(&assert.cond, dest),
                    &mut census.fields,
                    &mut census.other,
                ),
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Switch { discr, .. }) => bump_struct_field_use(
                operand_struct_field_use(&discr, dest),
                &mut census.fields,
                &mut census.other,
            ),
            Ok(TermKind::Call { call, .. }) => {
                scan_call_struct_field(llbc, call, dest, &mut census.fields, &mut census.other);
                classify_struct_field_write(
                    &call.dest,
                    dest,
                    llbc,
                    &mut census.defs,
                    &mut census.fields,
                    &mut census.other,
                );
            }
            Ok(TermKind::Assert { assert, .. }) => bump_struct_field_use(
                operand_struct_field_use(&assert.cond, dest),
                &mut census.fields,
                &mut census.other,
            ),
            _ => {}
        }
    }
    census
}

/// Accepted whole-entry alias locals of `dest`, not including `dest`.
/// A field-only use is a `(*dest).field` / `(*dest).field[i]` value read
/// or write, an identity-word `&(*dest).field`, or `ptr::write(dest, T)`
/// of a value whose type has a registered struct field list
/// (`rewrite_op_setinteriorfield`). `None` when `dest` or an alias
/// escapes, including a `ptr::write` whose value has no field list.
pub(in crate::front::mir) fn struct_field_whole_entry_aliases(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> Option<Vec<usize>> {
    if dest == 0 {
        return None;
    }
    let mut work = vec![dest];
    let mut aliases = Vec::new();
    let mut total_fields = 0usize;
    let mut i = 0;
    while i < work.len() {
        let local = work[i];
        i += 1;
        let census = struct_field_census(llbc, body, local);
        if census.defs != 1 || census.other != 0 {
            return None;
        }
        total_fields += census.fields;
        for alias in census.aliases {
            if alias == 0 {
                return None;
            }
            if !work.contains(&alias) {
                work.push(alias);
                aliases.push(alias);
            }
        }
    }
    (total_fields >= 1).then_some(aliases)
}

fn place_enum_payload_of(place: &Place, dest: usize) -> Option<(u64, usize)> {
    let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind else {
        return None;
    };
    if !matches!(inner.kind, PlaceKind::Local(i) if i as usize == dest) {
        return None;
    }
    let arr = v.get("Field")?.as_array()?;
    Some((arr.first()?.as_u64()?, arr.get(1)?.as_u64()? as usize))
}

fn place_is_deref_field_of(place: &Place, dest: usize) -> bool {
    let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind else {
        return false;
    };
    v.get("Field").is_some() && place_is_immediate_deref_of(inner, dest)
}

/// `<[T]>::get` dest is only the Option disc / `?` / match, and the Some
/// payload is only `(*p).field` Copy reads (`ll_getitem_nonneg` +
/// `getinteriorfield`). Any other use keeps the residual call.
pub(in crate::front::mir) fn copy_struct_slice_get_fusable(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    let mut cf = Vec::new();
    let mut payloads = Vec::new();
    // role 0 = Option dest, 1 = ControlFlow dest, 2 = `&T` payload.
    if !fused_get_local_ok(llbc, body, dest, 0, &mut cf, &mut payloads, &mut 0) {
        return false;
    }
    for local in std::mem::take(&mut cf) {
        if !fused_get_local_ok(llbc, body, local, 1, &mut cf, &mut payloads, &mut 0) {
            return false;
        }
    }
    let mut fields = 0;
    let mut seen = std::collections::HashSet::new();
    while let Some(local) = payloads.pop() {
        if !seen.insert(local) {
            continue;
        }
        if !fused_get_local_ok(llbc, body, local, 2, &mut cf, &mut payloads, &mut fields) {
            return false;
        }
    }
    fields >= 1
}

fn fused_get_local_ok(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
    role: u8,
    cf: &mut Vec<usize>,
    payloads: &mut Vec<usize>,
    fields: &mut usize,
) -> bool {
    let forward = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if !fused_get_assign_ok(place, rvalue, dest, llbc, role, payloads, fields) {
                        return false;
                    }
                }
                Ok(StmtKind::Assert(assert))
                    if operand_place(&assert.cond)
                        .is_some_and(|p| place_references_local(p, dest)) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Switch { discr, .. })
                if operand_place(discr).is_some_and(|p| place_references_local(p, dest)) =>
            {
                return false;
            }
            Ok(TermKind::Call { call, .. }) => {
                if matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == dest) {
                    continue;
                }
                if !call
                    .args
                    .iter()
                    .any(|arg| operand_place(arg).is_some_and(|p| place_references_local(p, dest)))
                {
                    continue;
                }
                let PlaceKind::Local(bind) = call.dest.kind else {
                    return false;
                };
                let is_branch = matches!(&call.func, CallFunc::Regular(reg)
                    if regular_call_is_option_try_branch(reg, llbc))
                    && call.args.len() == 1
                    && operand_local(Some(&call.args[0])) == Some(dest);
                if role == 0 && is_branch {
                    cf.push(bind as usize);
                } else {
                    return false;
                }
            }
            Ok(TermKind::Return) if dest == 0 => return false,
            Ok(TermKind::Assert { assert, .. })
                if operand_place(&assert.cond).is_some_and(|p| place_references_local(p, dest)) =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

fn fused_get_assign_ok(
    place: &Place,
    rvalue: &Rvalue,
    dest: usize,
    llbc: &Llbc,
    role: u8,
    payloads: &mut Vec<usize>,
    fields: &mut usize,
) -> bool {
    if matches!(place.kind, PlaceKind::Local(i) if i as usize == dest) {
        return true;
    }
    if matches!(rvalue, Rvalue::Discriminant(p) if matches!(p.kind, PlaceKind::Local(i) if i as usize == dest))
    {
        return role < 2;
    }
    if let Rvalue::Use(op, _) = rvalue
        && let Some(src) = operand_place(op)
    {
        if let Some((variant, field)) = place_enum_payload_of(src, dest) {
            let PlaceKind::Local(bind) = place.kind else {
                return false;
            };
            if field != 0 {
                return false;
            }
            let some_or_continue = (role == 0 && variant == 1) || (role == 1 && variant == 0);
            let none_or_break = (role == 0 && variant == 0) || (role == 1 && variant == 1);
            if some_or_continue {
                payloads.push(bind as usize);
                return true;
            }
            return none_or_break;
        }
        if place_is_deref_field_of(src, dest) {
            *fields += 1;
            return role == 2;
        }
        if matches!(src.kind, PlaceKind::Local(i) if i as usize == dest) {
            let PlaceKind::Local(bind) = place.kind else {
                return false;
            };
            payloads.push(bind as usize);
            return role == 2;
        }
        if place_references_local(src, dest) {
            return false;
        }
    }
    if place_is_deref_field_of(place, dest) || place_references_local(place, dest) {
        return false;
    }
    let mut other = 0;
    scan_rvalue_struct_field(rvalue, dest, llbc, &mut 0, &mut other);
    other == 0
}

/// `&(*dest).field` / `&mut (*dest).field`, or a reborrow `&mut *dest`.
pub(in crate::front::mir) fn place_is_struct_elem_use_of(place: &Place, dest: usize) -> bool {
    place_is_immediate_struct_field_of(place, dest) || place_is_immediate_deref_of(place, dest)
}

pub(in crate::front::mir) fn scan_rvalue_struct_elem(
    rvalue: &Rvalue,
    dest: usize,
    elems: &mut usize,
    other: &mut usize,
) {
    let mut unused_fields = 0usize;
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::Repeat { operand: op, .. }
        | Rvalue::ShallowInitBox(op, _) => {
            bump_struct_field_use(
                operand_struct_field_use(op, dest),
                &mut unused_fields,
                other,
            );
        }
        Rvalue::BinaryOp(_, lhs, rhs) => {
            bump_struct_field_use(
                operand_struct_field_use(lhs, dest),
                &mut unused_fields,
                other,
            );
            bump_struct_field_use(
                operand_struct_field_use(rhs, dest),
                &mut unused_fields,
                other,
            );
        }
        // Address-of a field, or a reborrow of the element, is the getitem
        // producer. Fusion still counts these Other (`scan_rvalue_struct_field`).
        Rvalue::Ref { place, .. } => {
            if place_is_struct_elem_use_of(place, dest) {
                *elems += 1;
            } else if place_references_local(place, dest) {
                *other += 1;
            }
        }
        Rvalue::RawPtr { place, .. } => {
            if place_references_local(place, dest) {
                *other += 1;
            }
        }
        Rvalue::Len(place) | Rvalue::Discriminant(place) => {
            if place_references_local(place, dest) {
                *other += 1;
            }
        }
        Rvalue::Aggregate(_, operands) => {
            for op in operands {
                bump_struct_field_use(
                    operand_struct_field_use(op, dest),
                    &mut unused_fields,
                    other,
                );
            }
        }
        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => {}
    }
    let _ = unused_fields;
}

pub(in crate::front::mir) struct StructElemCensus {
    pub(in crate::front::mir) defs: usize,
    pub(in crate::front::mir) elems: usize,
    pub(in crate::front::mir) other: usize,
    pub(in crate::front::mir) copies: Vec<usize>,
}

pub(in crate::front::mir) fn struct_elem_census(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> StructElemCensus {
    let mut census = StructElemCensus {
        defs: 0,
        elems: 0,
        other: 0,
        copies: Vec::new(),
    };
    let mut unused_fields = 0usize;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => {
                    if let Rvalue::Use(Operand::Copy(p) | Operand::Move(p), _) = &rvalue
                        && matches!(p.kind, PlaceKind::Local(local) if local as usize == dest)
                        && let PlaceKind::Local(x) = &place.kind
                    {
                        census.copies.push(*x as usize);
                    } else {
                        scan_rvalue_struct_elem(
                            &rvalue,
                            dest,
                            &mut census.elems,
                            &mut census.other,
                        );
                    }
                    classify_struct_field_write(
                        &place,
                        dest,
                        llbc,
                        &mut census.defs,
                        &mut unused_fields,
                        &mut census.other,
                    );
                }
                Ok(StmtKind::Assert(assert)) => bump_struct_field_use(
                    operand_struct_field_use(&assert.cond, dest),
                    &mut unused_fields,
                    &mut census.other,
                ),
                _ => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Switch { discr, .. }) => bump_struct_field_use(
                operand_struct_field_use(&discr, dest),
                &mut unused_fields,
                &mut census.other,
            ),
            Ok(TermKind::Call { call, .. }) => {
                if let CallFunc::Dynamic(op, _) = &call.func {
                    bump_struct_field_use(
                        operand_struct_field_use(op, dest),
                        &mut unused_fields,
                        &mut census.other,
                    );
                }
                for arg in &call.args {
                    bump_struct_field_use(
                        operand_struct_field_use(arg, dest),
                        &mut unused_fields,
                        &mut census.other,
                    );
                }
                classify_struct_field_write(
                    &call.dest,
                    dest,
                    llbc,
                    &mut census.defs,
                    &mut unused_fields,
                    &mut census.other,
                );
            }
            Ok(TermKind::Assert { assert, .. }) => bump_struct_field_use(
                operand_struct_field_use(&assert.cond, dest),
                &mut unused_fields,
                &mut census.other,
            ),
            _ => {}
        }
    }
    let _ = unused_fields;
    census
}

/// `ptr::add` dest used as a GcArray element: address-of a field or a
/// reborrow of the dest. The dest and every value-copy of it must have
/// one definition and no escaping use, and some node in that tree must
/// be an element use.
pub(in crate::front::mir) fn add_dest_used_as_struct_elem(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    let census = struct_elem_census(llbc, body, dest);
    if !(census.defs == 1 && census.other == 0 && (census.elems >= 1 || !census.copies.is_empty()))
    {
        return false;
    }
    if !census
        .copies
        .iter()
        .all(|&x| copy_used_as_struct_elem(llbc, body, x, 1))
    {
        return false;
    }
    census.elems >= 1 || copies_tree_has_elem(llbc, body, &census.copies, 1)
}

fn copy_used_as_struct_elem(llbc: &Llbc, body: &Unstructured, dest: usize, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    let census = struct_elem_census(llbc, body, dest);
    census.defs == 1
        && census.other == 0
        && census
            .copies
            .iter()
            .all(|&x| copy_used_as_struct_elem(llbc, body, x, depth + 1))
}

fn copies_tree_has_elem(llbc: &Llbc, body: &Unstructured, copies: &[usize], depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    copies.iter().any(|&x| {
        let census = struct_elem_census(llbc, body, x);
        census.elems >= 1 || copies_tree_has_elem(llbc, body, &census.copies, depth + 1)
    })
}

/// Header recovered from the add's base before any flowspace Variable exists.
pub(in crate::front::mir) enum TracedPtrAddHeader {
    /// `entries_item_ptr(header)`. `local` is that argument, the GcEntries
    /// object, not the item pointer the call returns.
    EntriesItem { local: usize },
    /// `entry_ptr(&dict)` on a receiver whose struct has an `entries` field.
    EntryPtr { recv_local: usize, recv_ty: TyRef },
}

pub(in crate::front::mir) struct StructFieldPtrAdd {
    pub(in crate::front::mir) header: TracedPtrAddHeader,
    pub(in crate::front::mir) index_local: usize,
    pub(in crate::front::mir) array_type_id: String,
    /// Call destinations erased only after the full ptr-add/use proof succeeds.
    /// Dense MIR-local indices; this is flowspace work order, not semantic state.
    pub(in crate::front::mir) pointer_call_locals: Vec<usize>,
    /// Whole-entry alias locals of the add destination (`e = &*dest`).
    pub(in crate::front::mir) alias_locals: Vec<usize>,
}

pub(in crate::front::mir) fn path_leaf_is(path: &str, leaf: &str) -> bool {
    path.rsplit("::").next() == Some(leaf)
}

pub(in crate::front::mir) fn path_is_rordereddict_entry_ptr(path: &str) -> bool {
    path.split("::").any(|seg| seg == "rordereddict") && path_leaf_is(path, "entry_ptr")
}

pub(in crate::front::mir) fn tyref_is_raw_ptr_value(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| type_node_raw_ptr_pointee(node, llbc))
        .is_some()
}

/// Index of a struct field named `name`. Enums are excluded: `entries` is
/// a struct field of `RDict`, not a variant payload.
pub(in crate::front::mir) fn struct_field_index_named(
    ty: &TyRef,
    llbc: &Llbc,
    name: &str,
) -> Option<usize> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    if decl.published_struct_copy {
        return None;
    }
    let fields = type_decl_struct_fields(decl, llbc)?;
    fields
        .iter()
        .position(|field| field.name.as_deref() == Some(name))
}

/// `GcArray<Point>` / `GcArray<Entry>` for a named, non-transparent struct
/// pointee node. A class root that already carries `<K,V>`
/// (`rordereddict_entries::Entry`) keeps that suffix: one ARRAY per
/// `get_ll_dict` `DICTENTRYARRAY`, not one shared `GcArray<Entry>`.
/// A scalar, a pointer, or a `repr(transparent)` pointee is `None`, so list
/// `ArrayRead` intercepts and `direct_ptradd` keep those `.add` calls.
///
/// `get_array_descr` keys one ARRAY lltype, and `nolength` is a property of
/// that lltype. `interiorfielddescrof_keyed` mints the length-prefixed
/// shape (`!nolength`, items at `array_items_base`). A `[T]`
/// spelling is an item run (`nolength_from_array_type_id`), so it cannot
/// share an atid with that mint. `GcArray<T>` stays length-prefixed and
/// `extract_element_type_from_str` still peels it to `T` (a suffixed
/// `Entry<K,V>` keeps the arguments: first `<` to last `>`).
pub(in crate::front::mir) fn gc_array_id_for_named_struct_node(
    pointee: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let decl = llbc.type_by_id(adt_node_def_id(pointee)?)?;
    if decl.published_struct_copy || !matches!(decl.kind, TypeDeclKind::Struct(_)) {
        return None;
    }
    if tyref_transparent_nonzst_field(&TyRef::Other(pointee.clone().into()), llbc).is_some() {
        return None;
    }
    let root = adt_node_class_root_with(pointee, llbc, tombstoned)?;
    Some(format!("GcArray<{root}>"))
}

/// `GcArray<Point>` / `GcArray<Entry<K,V>>` for a `*mut`/`*const` named,
/// non-transparent struct pointee. The ARRAY identity is the
/// instantiation's (`get_ll_dict` `DICTENTRYARRAY`).
pub(in crate::front::mir) fn struct_pointee_array_type_id(
    base_ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    gc_array_id_for_named_struct_node(
        tyref_peel_one_raw_ptr_node(base_ty, llbc)?,
        llbc,
        tombstoned,
    )
}

/// `GcArray<Utf8LocElem>` for `Vec::index_mut`'s `&mut T` destination.
///
/// `create_utf8_index_storage` indexes a `Vec<Utf8LocElem>`
/// (`rutf8.py` `UTF8_INDEX_STORAGE`); the dest is a mut-ref, not a raw
/// pointer.
pub(in crate::front::mir) fn struct_ref_pointee_array_type_id(
    dest_ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    gc_array_id_for_named_struct_node(tyref_peel_one_ref_node(dest_ty, llbc)?, llbc, tombstoned)
}

/// The Vec local a unique `&mut storage` / `*mut storage` temp names.
///
/// `storage[current] = …` lowers to `_p = index_mut(&mut storage, current)`.
/// The interior header is `storage`, not the mut-ref temporary.
pub(in crate::front::mir) fn peel_unique_mut_ref_local(
    llbc: &Llbc,
    body: &Unstructured,
    local: usize,
) -> usize {
    let Some(src) = peel_copies(llbc, body, local) else {
        return local;
    };
    match defining_assign(llbc, body, src) {
        Some(Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. }) => match place.kind {
            PlaceKind::Local(header) => header as usize,
            _ => src,
        },
        _ => src,
    }
}

/// The live `self` a reborrow temporary names.
///
/// Charon spells `entry_ptr(&*self)` as `tmp = &*self; entry_ptr(tmp)`
/// and `StorageDead`s `tmp` before `ptr::add`. `getinteriorfield` reads
/// `self.entries` (`rordereddict.py` `ll_dict_lookup` `entries[i].key`,
/// `rptr.py` `InteriorPtrRepr`). A `Use` copy of `src` is the same hop.
/// A `Ref` / `RawPtr` of anything but a place deref keeps `local`.
pub(in crate::front::mir) fn follow_reborrow_receiver(
    llbc: &Llbc,
    body: &Unstructured,
    local: usize,
) -> usize {
    let Some(src) = peel_copies(llbc, body, local) else {
        return local;
    };
    match defining_assign(llbc, body, src) {
        Some(Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. }) => match &place.kind {
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                match &inner.kind {
                    PlaceKind::Local(header) => *header as usize,
                    _ => src,
                }
            }
            _ => src,
        },
        _ => src,
    }
}

pub(in crate::front::mir) enum HeaderProd {
    Copy(Option<usize>),
    EntriesItem(Option<usize>),
    EntryPtr {
        recv: Option<usize>,
        recv_ty: Option<TyRef>,
    },
    Stop,
}

pub(in crate::front::mir) enum HeaderStep {
    Follow {
        next: usize,
    },
    Done {
        header: TracedPtrAddHeader,
        pointer_call_local: Option<usize>,
    },
}

pub(in crate::front::mir) fn copy_prod_if_raw_ptr(
    op: &Operand,
    source_ty: Option<&TyRef>,
    target_ty: &TyRef,
    llbc: &Llbc,
) -> HeaderProd {
    let source_is_ptr = source_ty.is_some_and(|ty| tyref_is_raw_ptr_value(ty, llbc));
    if source_is_ptr && tyref_is_raw_ptr_value(target_ty, llbc) {
        HeaderProd::Copy(operand_local(Some(op)))
    } else {
        HeaderProd::Stop
    }
}

/// The `ptr::add` that writes `dest`, and its normal successor.
///
/// [`struct_field_whole_entry_aliases`] already requires one definition.
/// A missing or repeated call declines the interior alias.
pub(in crate::front::mir) fn ptr_add_def_site(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> Option<(usize, usize)> {
    let mut found = None;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, target, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        if matches!(call.dest.kind, PlaceKind::Local(local) if local as usize == dest) {
            if found.is_some() {
                return None;
            }
            found = Some((bb_idx, *target as usize));
        }
    }
    found
}

pub(in crate::front::mir) fn stmt_assigns_local(
    stmt: &majit_charon_reader::ullbc::Statement,
    local: usize,
) -> bool {
    matches!(
        stmt.stmt_kind_ref(),
        Ok(StmtKind::Assign(place, _))
            if matches!(place.kind, PlaceKind::Local(id) if id as usize == local)
    )
}

pub(in crate::front::mir) fn stmt_has_struct_field_value_use(
    llbc: &Llbc,
    stmt: &majit_charon_reader::ullbc::Statement,
    dest: usize,
) -> bool {
    let mut fields = 0usize;
    let mut other = 0usize;
    match stmt.stmt_kind_ref() {
        Ok(StmtKind::Assign(place, rvalue)) => {
            scan_rvalue_struct_field(rvalue, dest, llbc, &mut fields, &mut other);
            if place_is_immediate_struct_field_of(place, dest)
                || place_is_identity_payload_of_struct_field(place, dest, llbc)
            {
                fields += 1;
            }
        }
        Ok(StmtKind::Assert(assert)) => {
            bump_struct_field_use(
                operand_struct_field_use(&assert.cond, dest),
                &mut fields,
                &mut other,
            );
        }
        _ => {}
    }
    fields > 0
}

pub(in crate::front::mir) fn term_assigns_local(term: &TermKind, local: usize) -> bool {
    match term {
        TermKind::Call { call, .. } => {
            matches!(call.dest.kind, PlaceKind::Local(id) if id as usize == local)
        }
        _ => false,
    }
}

pub(in crate::front::mir) fn term_has_struct_field_value_use(
    llbc: &Llbc,
    term: &TermKind,
    dest: usize,
) -> bool {
    let mut fields = 0usize;
    let mut other = 0usize;
    match term {
        TermKind::Switch { discr, .. } => {
            bump_struct_field_use(
                operand_struct_field_use(&discr, dest),
                &mut fields,
                &mut other,
            );
        }
        TermKind::Call { call, .. } => {
            scan_call_struct_field(llbc, call, dest, &mut fields, &mut other);
        }
        TermKind::Assert { assert, .. } => {
            bump_struct_field_use(
                operand_struct_field_use(&assert.cond, dest),
                &mut fields,
                &mut other,
            );
        }
        _ => {}
    }
    fields > 0
}

/// Every `(*dest).field` use, including a whole-entry alias of `dest`,
/// sees `local` as `ptr::add` captured it.
///
/// The walk starts at the add's normal successor, where the local still
/// holds that captured value. An assignment marks the local stale.
/// Reaching the add again recaptures on its normal successor only: the
/// call's operands are the values in that block, and the unwind edge
/// keeps the incoming stale bit. A join that has seen a stale predecessor
/// stays stale.
pub(in crate::front::mir) fn captured_local_reaches_field_uses_on(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
    field_locals: &[usize],
    local: usize,
) -> bool {
    let Some((add_bb, add_target)) = ptr_add_def_site(llbc, body, dest) else {
        return false;
    };
    let n = body.body().len();
    if add_target >= n {
        return false;
    }
    let mut state = vec![None; n];
    let mut queue = vec![add_target];
    state[add_target] = Some(false);
    while let Some(bb) = queue.pop() {
        let mut stale = state[bb].unwrap_or(false);
        let block = &body.body()[bb];
        for stmt in &block.statements {
            if stale
                && field_locals
                    .iter()
                    .any(|&d| stmt_has_struct_field_value_use(llbc, stmt, d))
            {
                return false;
            }
            if stmt_assigns_local(stmt, local) {
                stale = true;
            }
        }
        let Ok(term) = block.term_ref(llbc) else {
            continue;
        };
        if stale
            && field_locals
                .iter()
                .any(|&d| term_has_struct_field_value_use(llbc, term, d))
        {
            return false;
        }
        let term_assigns = term_assigns_local(term, local);
        for succ in block_successors(llbc, body, bb) {
            let succ_stale = if bb == add_bb && succ == add_target {
                false
            } else if term_assigns {
                true
            } else {
                stale
            };
            match state[succ] {
                None => {
                    state[succ] = Some(succ_stale);
                    queue.push(succ);
                }
                Some(false) if succ_stale => {
                    state[succ] = Some(true);
                    queue.push(succ);
                }
                Some(_) => {}
            }
        }
    }
    true
}

pub(in crate::front::mir) fn mir_successor_ids(llbc: &Llbc, bb: &BasicBlock) -> Vec<usize> {
    let Ok(term) = bb.term_ref(llbc) else {
        return Vec::new();
    };
    let raw: Vec<u64> = match term {
        TermKind::Goto { target } => vec![*target],
        TermKind::Call {
            target, on_unwind, ..
        }
        | TermKind::Assert {
            target, on_unwind, ..
        }
        | TermKind::Drop {
            target, on_unwind, ..
        } => vec![*target, *on_unwind],
        TermKind::Switch { targets, .. } => match targets {
            SwitchTargets::If(a, b) => vec![*a, *b],
            SwitchTargets::SwitchInt(_, arms, default) => {
                let mut v: Vec<u64> = arms.iter().map(|(_, id)| *id).collect();
                v.push(*default);
                v
            }
        },
        TermKind::Return
        | TermKind::UnwindResume
        | TermKind::UnwindTerminate
        | TermKind::Abort(_)
        | TermKind::Panic { .. }
        | TermKind::UndefinedBehavior
        | TermKind::Unknown => Vec::new(),
    };
    raw.into_iter().map(|id| id as usize).collect()
}

pub(in crate::front::mir) fn block_assigns_local(
    llbc: &Llbc,
    bb: &BasicBlock,
    local: usize,
) -> bool {
    for stmt in &bb.statements {
        if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
            && matches!(place.kind, PlaceKind::Local(i) if i as usize == local)
        {
            return true;
        }
    }
    matches!(
        bb.term_ref(llbc),
        Ok(TermKind::Call { call, .. })
            if matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == local)
    )
}

/// True when `locals` are stored in any block reachable from `start`.
pub(in crate::front::mir) fn locals_assigned_reachable(
    body: &Unstructured,
    llbc: &Llbc,
    start: usize,
    locals: &[usize],
) -> bool {
    let mut seen = vec![false; body.body().len()];
    let mut stack = vec![start];
    while let Some(bb_id) = stack.pop() {
        if bb_id >= body.body().len() || seen[bb_id] {
            continue;
        }
        seen[bb_id] = true;
        let bb = &body.body()[bb_id];
        if locals
            .iter()
            .any(|local| block_assigns_local(llbc, bb, *local))
        {
            return true;
        }
        stack.extend(mir_successor_ids(llbc, bb));
    }
    false
}

/// One producer of `cur`.
///
/// A copy or raw-pointer cast is followed. `entries_item_ptr` and
/// `entry_ptr` stop the walk: their argument is the header. A local
/// with no producer is the pointer itself, already at element 0, and
/// `getinteriorfield` would add `array_items_base` again. Any other
/// rvalue, including a field read of `self.ptr`, aborts so an item
/// pointer is not given a second header offset.
pub(in crate::front::mir) fn header_producer(
    body: &Unstructured,
    llbc: &Llbc,
    cur: usize,
) -> Option<HeaderStep> {
    let mut producers = 0usize;
    let mut kind = HeaderProd::Stop;
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if !matches!(place.kind, PlaceKind::Local(local) if local as usize == cur) {
                continue;
            }
            producers += 1;
            kind = match &rvalue {
                Rvalue::Use(op, _) => HeaderProd::Copy(operand_local(Some(op))),
                Rvalue::Cast(_, op, target_ty) => {
                    copy_prod_if_raw_ptr(op, operand_tyref(op), target_ty, llbc)
                }
                Rvalue::UnaryOp(op_kind, op) if unary_op_is_cast(op_kind) => {
                    copy_prod_if_raw_ptr(op, operand_tyref(op), &place.ty, llbc)
                }
                _ => HeaderProd::Stop,
            };
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && matches!(call.dest.kind, PlaceKind::Local(local) if local as usize == cur)
        {
            producers += 1;
            kind = match &call.func {
                CallFunc::Regular(reg) => {
                    let path = regular_call_name_path(reg, llbc).unwrap_or_default();
                    let arg = call.args.first();
                    if path_leaf_is(&path, "entries_item_ptr") {
                        HeaderProd::EntriesItem(operand_local(arg))
                    } else if path_is_rordereddict_entry_ptr(&path) {
                        HeaderProd::EntryPtr {
                            recv: operand_local(arg),
                            recv_ty: arg.and_then(operand_tyref).map(clone_tyref),
                        }
                    } else {
                        HeaderProd::Stop
                    }
                }
                _ => HeaderProd::Stop,
            };
        }
    }
    // No producer means the local is already the pointer that was
    // passed in. A struct-field `ptr::add` of that pointer is the header.
    if producers == 0 {
        return Some(HeaderStep::Done {
            header: TracedPtrAddHeader::EntriesItem { local: cur },
            pointer_call_local: None,
        });
    }
    if producers != 1 {
        return None;
    }
    match kind {
        HeaderProd::Copy(Some(src)) if src != cur => Some(HeaderStep::Follow { next: src }),
        HeaderProd::EntriesItem(Some(local)) => Some(HeaderStep::Done {
            header: TracedPtrAddHeader::EntriesItem {
                // `entries_item_ptr(*self.entries)` stores the loaded
                // array object in a temp; a `Use` copy of a live header
                // peels to that header (`rordereddict.py` `_ll_dictnext`).
                local: follow_reborrow_receiver(llbc, body, local),
            },
            pointer_call_local: Some(cur),
        }),
        HeaderProd::EntryPtr {
            recv: Some(recv_local),
            recv_ty: Some(recv_ty),
        } if struct_field_index_named(&recv_ty, llbc, "entries").is_some() => {
            Some(HeaderStep::Done {
                header: TracedPtrAddHeader::EntryPtr {
                    recv_local: follow_reborrow_receiver(llbc, body, recv_local),
                    recv_ty,
                },
                pointer_call_local: Some(cur),
            })
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn trace_struct_ptr_add_header(
    body: &Unstructured,
    llbc: &Llbc,
    base: usize,
) -> Option<(TracedPtrAddHeader, Vec<usize>)> {
    let mut cur = base;
    let mut pointer_call_locals = Vec::new();
    for _ in 0..32 {
        match header_producer(body, llbc, cur)? {
            HeaderStep::Done {
                header,
                pointer_call_local,
            } => {
                if let Some(local) = pointer_call_local {
                    pointer_call_locals.push(local);
                }
                return Some((header, pointer_call_locals));
            }
            HeaderStep::Follow { next } => cur = next,
        }
    }
    None
}

/// Whether `dest` is MIR return place `_0`, or reaches `_0` through
/// whole-local `Copy` / `Move` and pure `&*p` / `&mut *p`.
///
/// `rptr.py` `InteriorPtrRepr` is one `{ptr, index}` word on both sides
/// of the call (`rtype_getitem` builds it, `rtype_getattr` reads it).
/// A field projection does not carry that word to `_0`, so
/// `emit_interior_getitem` still owns a same-function field use.
pub(in crate::front::mir) fn ptr_add_item_flows_to_return(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    let n = body.locals.locals.len();
    if dest >= n {
        return false;
    }
    if dest == 0 {
        return true;
    }
    // Reachability of this one pointer through the body. Not stored on
    // the lowering.
    let mut flows = vec![false; n];
    flows[dest] = true;
    let forward = forward_reachable_mask(llbc, body);
    let mut changed = true;
    while changed {
        changed = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dst) = place.kind else {
                    continue;
                };
                let dst = dst as usize;
                if dst >= n || flows[dst] {
                    continue;
                }
                let Some(src) =
                    whole_local_copy_source(rvalue).or_else(|| plain_ref_reborrow_source(rvalue))
                else {
                    continue;
                };
                if src < n && flows[src] {
                    flows[dst] = true;
                    changed = true;
                }
            }
        }
    }
    flows[0]
}

/// `&*local` / `&mut *local`. `BorrowKind::Shared` and `Mut` only: a
/// field projection and `&raw` stay off this chain.
fn plain_ref_reborrow_source(rvalue: &Rvalue) -> Option<usize> {
    let Rvalue::Ref { place, kind, .. } = rvalue else {
        return None;
    };
    if !borrow_kind_is_plain_ref(kind) {
        return None;
    }
    let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
        return None;
    };
    if name != "Deref" {
        return None;
    }
    match inner.kind {
        PlaceKind::Local(src) => Some(src as usize),
        _ => None,
    }
}

/// Charon spells `BorrowKind` as an atom or a one-key object.
fn borrow_kind_is_plain_ref(kind: &serde_json::Value) -> bool {
    match kind.as_str() {
        Some("Shared" | "Mut") => true,
        Some(_) => false,
        None => kind
            .as_object()
            .is_some_and(|obj| obj.contains_key("Shared") || obj.contains_key("Mut")),
    }
}

/// Shared gate for the extra-live pass and the `ptr::add` intercept.
///
/// Requires `ptr::add` (not `sub`), a MIR-local index, a named
/// non-transparent struct pointee, and a destination used only as
/// `(*dest).field` or `ptr::write(dest, T)` of that pointee. The ARRAY
/// identity is the instantiation's (`get_ll_dict` `DICTENTRYARRAY`),
/// taken from the add's pointer type, which is `*mut Entry` even when
/// the header is a `GcEntries`.
///
/// A reassignment of the index or the header that reaches a `(*dest).field`
/// use is a miss. [`Lowering::realias_operand`] reads the local's binding
/// at that use, which is the new value, while `ptr::add` captured the old
/// one.
#[allow(clippy::too_many_arguments)]
pub(in crate::front::mir) fn struct_field_ptr_add_trace(
    reg: &RegularCall,
    args_len: usize,
    base_local: Option<usize>,
    base_ty: Option<&TyRef>,
    index_local: Option<usize>,
    dest_local: usize,
    body: &Unstructured,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<StructFieldPtrAdd> {
    if args_len != 2 || !regular_call_is_ptr_add(reg, llbc) {
        return None;
    }
    let base_local = base_local?;
    let index_local = index_local?;
    let array_type_id = struct_pointee_array_type_id(base_ty?, llbc, tombstoned)?;
    let alias_locals = struct_field_whole_entry_aliases(llbc, body, dest_local)?;
    let (header, pointer_call_locals) = trace_struct_ptr_add_header(body, llbc, base_local)?;
    let header_local = match &header {
        TracedPtrAddHeader::EntriesItem { local } => *local,
        TracedPtrAddHeader::EntryPtr { recv_local, .. } => *recv_local,
    };
    let mut field_locals = vec![dest_local];
    field_locals.extend_from_slice(&alias_locals);
    if !captured_local_reaches_field_uses_on(llbc, body, dest_local, &field_locals, index_local) {
        return None;
    }
    if header_local != index_local
        && !captured_local_reaches_field_uses_on(
            llbc,
            body,
            dest_local,
            &field_locals,
            header_local,
        )
    {
        return None;
    }
    Some(StructFieldPtrAdd {
        header,
        index_local,
        array_type_id,
        pointer_call_locals,
        alias_locals,
    })
}

/// Same header recovery as [`struct_field_ptr_add_trace`], for a dest used
/// as a GcArray element (address-of a field or a reborrow). Getitem is
/// emitted at the add, so a later reassignment of header/index is not a
/// miss for this path; [`Lowering::try_lower_struct_field_ptr_add`] still
/// declines when those locals are assigned on the successor.
#[allow(clippy::too_many_arguments)]
pub(in crate::front::mir) fn struct_elem_ptr_add_trace(
    reg: &RegularCall,
    args_len: usize,
    base_local: Option<usize>,
    base_ty: Option<&TyRef>,
    index_local: Option<usize>,
    dest_local: usize,
    body: &Unstructured,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<StructFieldPtrAdd> {
    if args_len != 2 || !regular_call_is_ptr_add(reg, llbc) {
        return None;
    }
    let base_local = base_local?;
    let index_local = index_local?;
    let array_type_id = struct_pointee_array_type_id(base_ty?, llbc, tombstoned)?;
    if !add_dest_used_as_struct_elem(llbc, body, dest_local) {
        return None;
    }
    let (header, pointer_call_locals) = trace_struct_ptr_add_header(body, llbc, base_local)?;
    let alias_locals = struct_field_whole_entry_aliases(llbc, body, dest_local).unwrap_or_default();
    Some(StructFieldPtrAdd {
        header,
        index_local,
        array_type_id,
        pointer_call_locals,
        alias_locals,
    })
}

/// Header local `try_lower_struct_field_ptr_add` looks up in `local_var`.
/// Copies and `tmp = &*self` reborrows peel to the live receiver, matching
/// [`follow_reborrow_receiver`].
pub(in crate::front::mir) fn traced_header_local(
    llbc: &Llbc,
    body: &Unstructured,
    header: &TracedPtrAddHeader,
) -> usize {
    match header {
        TracedPtrAddHeader::EntriesItem { local } => follow_reborrow_receiver(llbc, body, *local),
        TracedPtrAddHeader::EntryPtr { recv_local, .. } => {
            follow_reborrow_receiver(llbc, body, *recv_local)
        }
    }
}

/// True when [`Lowering::try_lower_struct_field_ptr_add`] will recover a
/// live header Variable at the add site. The producer-erasure gate uses
/// this so it does not drop `entries_item_ptr` / `entry_ptr` when the
/// later intercept would return `Ok(false)`.
pub(in crate::front::mir) fn struct_field_ptr_add_will_lower(
    body: &Unstructured,
    llbc: &Llbc,
    traced: &StructFieldPtrAdd,
    dest_local: usize,
) -> bool {
    let Some((add_bb, add_target)) = ptr_add_def_site(llbc, body, dest_local) else {
        return false;
    };
    let header_local = traced_header_local(llbc, body, &traced.header);
    let watched = [header_local, traced.index_local];
    if locals_assigned_reachable(body, llbc, add_target, &watched) {
        return false;
    }
    header_local_available_at_add(body, llbc, dest_local, header_local, add_bb, add_target)
}

fn header_local_available_at_add(
    body: &Unstructured,
    llbc: &Llbc,
    dest_local: usize,
    header_local: usize,
    add_bb: usize,
    add_target: usize,
) -> bool {
    let n = body.body().len();
    if add_bb >= n {
        return false;
    }
    let add_block = &body.body()[add_bb];
    if block_assigns_local(llbc, add_block, header_local) {
        return true;
    }
    let arg_count = body.locals.arg_count as usize;
    if add_bb == 0 && header_local > 0 && header_local <= arg_count {
        return true;
    }
    extra_live_keeps_header_from_add(body, llbc, dest_local, header_local, add_target)
}

/// `compute_interior_field_extra_live` marks the header live at a field-use
/// block of the add dest (including a same-block whole-entry alias). That
/// use threads the header backward through the add block.
fn extra_live_keeps_header_from_add(
    body: &Unstructured,
    llbc: &Llbc,
    dest_local: usize,
    header_local: usize,
    add_target: usize,
) -> bool {
    let n = body.body().len();
    let mut seen = vec![false; n];
    let mut stack = vec![add_target];
    while let Some(bb_id) = stack.pop() {
        if bb_id >= n || seen[bb_id] {
            continue;
        }
        seen[bb_id] = true;
        let bb = &body.body()[bb_id];
        if block_assigns_local(llbc, bb, header_local) {
            continue;
        }
        let mut dests = bit_set::BitSet::new();
        struct_field_value_dests_in_block(llbc, bb, &mut dests);
        if dests.contains(dest_local) {
            return true;
        }
        stack.extend(mir_successor_ids(llbc, bb));
    }
    false
}

/// True when every use of `local` is a raw-pointer copy/cast chain whose
/// leaves are proven `struct_field_ptr_add_trace` calls. A switch,
/// assertion, aggregate, arithmetic/address call, return path, projection,
/// or unproven call keeps the producer.
fn pointer_alias_uses_are_proven(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
    tombstoned: &std::collections::HashSet<String>,
    active: &mut Vec<usize>,
) -> bool {
    if active.contains(&local) {
        return false;
    }
    active.push(local);
    let ok = (|| {
        let forward = forward_reachable_mask(llbc, body);
        let mut uses = 0usize;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                match stmt.stmt_kind_ref() {
                    Ok(StmtKind::Assign(place, rvalue)) => {
                        if !matches!(place.kind, PlaceKind::Local(i) if i as usize == local)
                            && place_references_local(place, local)
                        {
                            return false;
                        }
                        let mut derefs = 0;
                        let mut other = 0;
                        scan_rvalue_dest_ref(rvalue, local, &mut derefs, &mut other);
                        if derefs == 0 && other == 0 {
                            continue;
                        }
                        if derefs != 0 {
                            return false;
                        }
                        let PlaceKind::Local(next) = place.kind else {
                            return false;
                        };
                        let next = next as usize;
                        let follows = match rvalue {
                            Rvalue::Use(op, _) => operand_local(Some(op)) == Some(local),
                            Rvalue::Cast(_, op, target_ty) => matches!(
                                copy_prod_if_raw_ptr(op, operand_tyref(op), target_ty, llbc),
                                HeaderProd::Copy(Some(source)) if source == local
                            ),
                            Rvalue::UnaryOp(kind, op) if unary_op_is_cast(kind) => matches!(
                                copy_prod_if_raw_ptr(op, operand_tyref(op), &place.ty, llbc),
                                HeaderProd::Copy(Some(source)) if source == local
                            ),
                            _ => false,
                        };
                        if !follows {
                            return false;
                        }
                        uses += 1;
                        if !pointer_alias_uses_are_proven(body, llbc, next, tombstoned, active) {
                            return false;
                        }
                    }
                    Ok(StmtKind::Assert(assert))
                        if operand_place(&assert.cond)
                            .is_some_and(|place| place_references_local(place, local)) =>
                    {
                        return false;
                    }
                    _ => {}
                }
            }
            match bb.term_ref(llbc) {
                // Charon `Return` yields `_0`. Erasing a producer that is
                // also the return place would return the header;
                // `rewrite_op_getinteriorfield` has no such producer.
                Ok(TermKind::Return) if local == 0 => return false,
                Ok(TermKind::Call { call, .. }) => {
                    for (arg_index, arg) in call.args.iter().enumerate() {
                        if !operand_place(arg)
                            .is_some_and(|place| place_references_local(place, local))
                        {
                            continue;
                        }
                        uses += 1;
                        let CallFunc::Regular(reg) = &call.func else {
                            return false;
                        };
                        let PlaceKind::Local(dest) = call.dest.kind else {
                            return false;
                        };
                        if arg_index != 0 || operand_local(Some(arg)) != Some(local) {
                            return false;
                        }
                        let Some(traced) = struct_field_ptr_add_trace(
                            reg,
                            call.args.len(),
                            operand_local(call.args.first()),
                            call.args.first().and_then(operand_tyref),
                            operand_local(call.args.get(1)),
                            dest as usize,
                            body,
                            llbc,
                            tombstoned,
                        ) else {
                            return false;
                        };
                        if !struct_field_ptr_add_will_lower(body, llbc, &traced, dest as usize) {
                            return false;
                        }
                    }
                }
                Ok(TermKind::Switch { discr, .. })
                    if operand_place(discr)
                        .is_some_and(|place| place_references_local(place, local)) =>
                {
                    return false;
                }
                Ok(TermKind::Assert { assert, .. })
                    if operand_place(&assert.cond)
                        .is_some_and(|place| place_references_local(place, local)) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        uses != 0
    })();
    active.pop();
    ok
}

/// MIR call destinations that exist only to recover the base of a proven
/// `getinteriorfield`/`setinteriorfield` access.
pub(in crate::front::mir) fn interior_pointer_alias_calls(
    body: &Unstructured,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<bool> {
    let mut aliases = vec![false; body.locals.locals.len()];
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            continue;
        };
        let Some(traced) = struct_field_ptr_add_trace(
            reg,
            call.args.len(),
            operand_local(call.args.first()),
            call.args.first().and_then(operand_tyref),
            operand_local(call.args.get(1)),
            dest as usize,
            body,
            llbc,
            tombstoned,
        ) else {
            continue;
        };
        if !struct_field_ptr_add_will_lower(body, llbc, &traced, dest as usize) {
            continue;
        }
        for local in traced.pointer_call_locals {
            let mut active = Vec::new();
            if pointer_alias_uses_are_proven(body, llbc, local, tombstoned, &mut active)
                && let Some(alias) = aliases.get_mut(local)
            {
                *alias = true;
            }
        }
    }
    aliases
}

pub(in crate::front::mir) struct StructFieldVecIndex {
    pub(in crate::front::mir) header_local: usize,
    pub(in crate::front::mir) index_local: usize,
    pub(in crate::front::mir) array_type_id: String,
    pub(in crate::front::mir) alias_locals: Vec<usize>,
}

/// Shared gate for the extra-live pass and the `Vec::index_mut` intercept.
///
/// Requires `Vec::index_mut` of a named non-transparent struct, a MIR-local
/// index, and a destination used only as `(*dest).field` or
/// `(*dest).field[i]`. The array identity is taken from the `&mut T`
/// destination. A reassignment of the index or the Vec header that
/// reaches a field use is a miss (`captured_local_reaches_field_uses_on`).
#[allow(clippy::too_many_arguments)]
pub(in crate::front::mir) fn struct_field_vec_index_trace(
    reg: &RegularCall,
    args_len: usize,
    base_local: Option<usize>,
    index_ty: Option<&TyRef>,
    index_local: Option<usize>,
    dest_local: usize,
    dest_ty: Option<&TyRef>,
    body: &Unstructured,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<StructFieldVecIndex> {
    if args_len != 2
        || !is_vec_index_mut_call(
            reg,
            index_ty,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )
    {
        return None;
    }
    let base_local = base_local?;
    let index_local = index_local?;
    let array_type_id = struct_ref_pointee_array_type_id(dest_ty?, llbc, tombstoned)?;
    let alias_locals = struct_field_whole_entry_aliases(llbc, body, dest_local)?;
    let header_local = peel_unique_mut_ref_local(llbc, body, base_local);
    let mut field_locals = vec![dest_local];
    field_locals.extend_from_slice(&alias_locals);
    if !captured_local_reaches_field_uses_on(llbc, body, dest_local, &field_locals, index_local) {
        return None;
    }
    if header_local != index_local
        && !captured_local_reaches_field_uses_on(
            llbc,
            body,
            dest_local,
            &field_locals,
            header_local,
        )
    {
        return None;
    }
    Some(StructFieldVecIndex {
        header_local,
        index_local,
        array_type_id,
        alias_locals,
    })
}

/// Locals `d` for which this block has a `(*d).field` value use,
/// including identity-word `&(*d).field` / `&raw (*d).field`.
pub(in crate::front::mir) fn struct_field_value_dests_in_block(
    llbc: &Llbc,
    bb: &BasicBlock,
    dests: &mut bit_set::BitSet,
) {
    for stmt in &bb.statements {
        match stmt.stmt_kind_ref() {
            Ok(StmtKind::Assign(place, rvalue)) => {
                collect_struct_field_dests_from_rvalue(&rvalue, dests);
                collect_struct_field_dest_from_place(&place, dests);
            }
            Ok(StmtKind::Assert(assert)) => {
                collect_struct_field_dest_from_operand(&assert.cond, dests);
            }
            _ => {}
        }
    }
    match bb.term_ref(llbc) {
        Ok(TermKind::Switch { discr, .. }) => collect_struct_field_dest_from_operand(&discr, dests),
        Ok(TermKind::Call { call, .. }) => {
            if let CallFunc::Dynamic(op, _) = &call.func {
                collect_struct_field_dest_from_operand(op, dests);
            }
            if let CallFunc::Regular(reg) = &call.func
                && regular_call_is_ptr_write(reg, llbc)
                && call.args.len() == 2
                && let Some(ptr_local) = operand_local(call.args.first())
            {
                dests.insert(ptr_local);
            }
            for arg in &call.args {
                collect_struct_field_dest_from_operand(arg, dests);
            }
        }
        Ok(TermKind::Assert { assert, .. }) => {
            collect_struct_field_dest_from_operand(&assert.cond, dests)
        }
        _ => {}
    }
    remap_whole_entry_alias_field_dests(bb, dests);
}

/// A same-block `e = &*dest` / `e = copy dest` field use is a use of `dest`
/// (`compute_interior_field_extra_live` keys on the add destination).
fn remap_whole_entry_alias_field_dests(bb: &BasicBlock, dests: &mut bit_set::BitSet) {
    for _ in 0..8 {
        let mut added = false;
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(alias) = place.kind else {
                continue;
            };
            let Some(src) = whole_entry_alias_source(rvalue) else {
                continue;
            };
            if dests.contains(alias as usize) && !dests.contains(src) {
                dests.insert(src);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
}

pub(in crate::front::mir) fn collect_struct_field_dest_from_place(
    place: &Place,
    dests: &mut bit_set::BitSet,
) {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return;
    };
    if let Some(dest) = struct_field_deref_local(inner, elem) {
        dests.insert(dest);
    } else if projection_elem_is_index(elem)
        && let PlaceKind::Projection(base, field) = &inner.kind
        && let Some(dest) = struct_field_deref_local(base, field)
    {
        dests.insert(dest);
    }
}

pub(in crate::front::mir) fn collect_struct_field_dest_from_operand(
    op: &Operand,
    dests: &mut bit_set::BitSet,
) {
    let (Operand::Copy(place) | Operand::Move(place)) = op else {
        return;
    };
    collect_struct_field_dest_from_place(place, dests);
}

pub(in crate::front::mir) fn collect_struct_field_dests_from_rvalue(
    rvalue: &Rvalue,
    dests: &mut bit_set::BitSet,
) {
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::Repeat { operand: op, .. }
        | Rvalue::ShallowInitBox(op, _) => collect_struct_field_dest_from_operand(op, dests),
        Rvalue::BinaryOp(_, lhs, rhs) => {
            collect_struct_field_dest_from_operand(lhs, dests);
            collect_struct_field_dest_from_operand(rhs, dests);
        }
        Rvalue::Aggregate(_, operands) => {
            for op in operands {
                collect_struct_field_dest_from_operand(op, dests);
            }
        }
        // Identity-word `&(*d).field` is `ll_getitem_fast` (`scan_rvalue_struct_field`).
        // Length and discriminant are not field uses, even when the place
        // is exactly `(*d).field`.
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            collect_struct_field_dest_from_place(place, dests);
        }
        Rvalue::Len(_) | Rvalue::Discriminant(_) | Rvalue::NullaryOp(_, _) | Rvalue::Unknown => {}
    }
}

/// `index_mut` result used only as the element: one deref load, one deref
/// store, or both (`*p += k`). Two loads, or any use of the pointer itself,
/// stay residual.
pub(in crate::front::mir) fn index_mut_result_is_element(
    llbc: &Llbc,
    body: &Unstructured,
    dest: usize,
) -> bool {
    let census = dest_deref_census(llbc, body, dest);
    census.defs == 1
        && census.other == 0
        && census.read_derefs <= 1
        && census.write_derefs <= 1
        && census.read_derefs + census.write_derefs >= 1
}

/// The MIR local behind a plain-local [`Operand`], or `None` for a
/// constant or a projected place.
pub(in crate::front::mir) fn operand_local(op: Option<&Operand>) -> Option<usize> {
    match op? {
        Operand::Copy(p) | Operand::Move(p) => match p.kind {
            PlaceKind::Local(i) => Some(i as usize),
            _ => None,
        },
        Operand::Const(_) => None,
    }
}

/// The base MIR local of a `*p = v` deref write (`Projection(Local(p),
/// Deref)`), or `None` for any other place shape — the same destination
/// shape [`Lowering::emit_projection_write`] re-expresses as an
/// `ArrayWrite` when `p` was bound by a workspace index call.
pub(in crate::front::mir) fn deref_write_base_local(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    let ProjectionElem::Atom(s) = elem else {
        return None;
    };
    if s != "Deref" {
        return None;
    }
    match inner.kind {
        PlaceKind::Local(i) => Some(i as usize),
        _ => None,
    }
}

/// Clone a [`TyRef`] (no `Clone` impl on the schema enum).  Used by
/// [`Lowering::resolve_adt_field`] when handing the resolved field's
/// type to [`tyref_to_value_type`].
/// The borrowed place behind `_i = &place` / `&raw place`.
///
/// Consumers are [`Lowering::is_atomic_store`] and
/// [`Lowering::try_lower_mem_exchange`].  The referent is not filtered:
/// `mem::replace` writes whatever place the borrow names.
/// A place `mem::replace` can read and write. `Index` is an `index_mut`
/// result: the element value is already the local, and the write is the
/// `Deref` arm of [`Lowering::emit_projection_write`]. `FieldInterior` is
/// a field-only `InteriorPtrRepr` local: getfield/setfield of the owner
/// Variable at the use.
pub(in crate::front::mir) enum MemSlot {
    Place(Place),
    Index(usize),
    FieldInterior(usize),
    /// A borrowed place that is resolved with the values its reassigned
    /// locals held at the borrow ([`BorrowReferent::Place`]).
    CapturedPlace {
        place: Place,
        locals: Vec<CapturedLocal>,
    },
    /// The pointer word itself is a `MutRef` cell with this class root.
    Cell {
        local: usize,
        root: String,
    },
}

/// One field of a multi-word `mem::replace` / `swap` / `take`.
pub(in crate::front::mir) struct MovePlan {
    pub(in crate::front::mir) ctor_id: u64,
    pub(in crate::front::mir) spans: Vec<MoveSpan>,
    /// Empty for a struct. An enum move switches on `spans`' discriminant
    /// and copies `arms` (one live variant).
    pub(in crate::front::mir) arms: Vec<EnumMoveArm>,
}

pub(in crate::front::mir) struct EnumMoveArm {
    pub(in crate::front::mir) discr: i64,
    pub(in crate::front::mir) spans: Vec<MoveSpan>,
}

#[derive(Clone)]
pub(in crate::front::mir) struct MoveSpan {
    pub(in crate::front::mir) offset: u64,
    /// Physical width. Overlap uses this, not the JIT field's word size.
    pub(in crate::front::mir) bytes: usize,
    pub(in crate::front::mir) kind: SpanKind,
}

#[derive(Clone)]
pub(in crate::front::mir) enum SpanKind {
    /// Named field. `getfield_gc` / `setfield_gc`.
    Field {
        name: String,
        owner: String,
        owner_id: majit_ir::descr::StructId,
        ty: ValueType,
    },
}

#[cfg(test)]
mod tests;
