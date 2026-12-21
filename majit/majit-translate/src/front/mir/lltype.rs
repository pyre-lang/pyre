//! Charon type → lltype / rtyper type mapping, and trait/impl resolution.

use super::*;
use crate::front::semantic::LayoutKind;

/// Free-function version of [`Lowering::impl_method_owner`] for callers
/// that only have the `Llbc` + `FunDecl` and do not want to instantiate
/// a full `Lowering` context just to ask the question.  Used by
/// `build_semantic_program_from_llbc` to populate
/// `SemanticFunction.self_ty_root` on the canonical SemanticProgram
/// produced by the MIR driver.
///
/// Mirrors the instance method line-for-line; any change here must be
/// kept in sync with the `&self` version.
/// `func.__module__` for a lowered function: the crate-qualified leading
/// module segments of its Charon name, spelled as `module_path!()` spells
/// them (`pyre_module::module::unicodedata::interp_ucd`).
///
/// A method's name is `[crate, mod.., <Impl>, method]` and ends its module
/// at the impl segment; a free function's is `[crate, mod.., fn]` and ends
/// it at the leaf.  Charon's `Ident` segments do not say whether they name
/// a module, so an item nested under another `Ident` — a trait default
/// method, a closure, a fn inside a fn — keeps that enclosing segment.
/// `JitPolicy.look_inside_function` subclasses test the path by prefix, and
/// a trailing segment does not move a prefix test.
pub(in crate::front::mir) fn fundecl_module(fd: &FunDecl) -> Option<String> {
    let name: Vec<&NameSeg> = fd.item_meta.template_name().collect();
    let mut segs: Vec<&str> = name
        .iter()
        .map_while(|seg| match seg {
            NameSeg::Ident { ident: (s, _) } => Some(s.as_str()),
            _ => None,
        })
        .collect();
    if segs.len() == name.len() {
        segs.pop();
    }
    (!segs.is_empty()).then(|| segs.join("::"))
}

/// Class a `repr(transparent)` GC handle's methods are registered on.
///
/// The handle intern's as a subclass of `Deref::Target` and keeps its own
/// fields, so methods stay on the wrapper (`error::PyError`). Painting the
/// target made getattr of `.0` / a `MutRef<Handle>.value` resolve on the
/// payload.
pub(in crate::front::mir) fn gc_handle_method_class_root(
    _llbc: &Llbc,
    _fd: &FunDecl,
    _adt_def_id: u64,
    _tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    None
}

/// Owner type of an inherent or trait impl, from any item nested in that
/// impl — a method FunDecl or a body-local / associated marker const.
/// `ItemMeta::name_path` renders the impl segment as `<Impl>` and drops
/// this identity.
pub(crate) fn impl_owner_from_item_meta(
    llbc: &Llbc,
    meta: &majit_charon_reader::ullbc::ItemMeta,
) -> Option<String> {
    let impl_seg = meta.name.iter().rev().find(|seg| seg.is_impl())?;
    let adt_def_id = resolve_impl_owner_adt_def_id_free(llbc, impl_seg)?;
    let td = llbc.type_by_id(adt_def_id)?;
    let owner = td.item_meta.name_path_stripped().to_string();
    match impl_atomic_alias_leaf(llbc, impl_seg) {
        Some(alias) => match owner.rsplit_once("::") {
            Some((module, _)) => Some(format!("{module}::{alias}")),
            None => Some(alias),
        },
        None => Some(owner),
    }
}

pub(crate) fn impl_method_owner_for_fundecl(llbc: &Llbc, fd: &FunDecl) -> Option<(String, String)> {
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
    if !impl_seg.is_impl() {
        return None;
    }
    let owner_qualified = match resolve_impl_owner_adt_def_id_free(llbc, impl_seg) {
        Some(adt_def_id) => {
            let td = llbc.type_by_id(adt_def_id)?;
            // Owner-qualification convention: bare ident qualified by the
            // type's defining module path (e.g. `gc_roots::RootScope`).  Strip
            // the crate name from the TypeDecl's full name_path so the
            // `self_ty_root` keys land on a `[module::Owner, method]` CallPath.
            // Without this qualification the canonical registration loop at
            // `lib.rs` cannot find the graph keyed by
            // `[qualified_owner, method]`.
            let owner = td.item_meta.name_path_stripped().to_string();
            match impl_atomic_alias_leaf(llbc, impl_seg) {
                Some(alias) => match owner.rsplit_once("::") {
                    Some((module, _)) => format!("{module}::{alias}"),
                    None => alias,
                },
                None => gc_handle_method_class_root(llbc, fd, adt_def_id, no_tombstoned_leaves())
                    .unwrap_or(owner),
            }
        }
        // Non-ADT `Self` has no TypeDecl and no `CallTarget::Method`
        // owner.  `is_null` is not registered here: the front lowers
        // `<*const T>::is_null` / `<*mut T>::is_null` by pointee gckind
        // (`is_raw_ptr_is_null`) instead of a method key. A primitive
        // trait impl (`PartialOrd<char> for char`) is distinguished by
        // `spec_segments` via the impl's trait-ref identity, not by minting a
        // `self_ty_root` that would rewrite `bool::then` / `f64::from`.
        None => return None,
    };
    if owner_qualified.is_empty() {
        return None;
    }
    Some((owner_qualified, leaf))
}

/// Classes whose inherent `_freeze_` is a translation-time bool constant
/// (`bookkeeper.py` `immutablevalue` `assert x._freeze_() is True`).
///
/// The owner is [`impl_method_owner_for_fundecl`] of each FunDecl whose
/// impl leaf is `_freeze_` and whose LLBC body assigns `_0` a translation-time
/// boolean on every return path: a literal, or the result of a direct call
/// to another `_freeze_` FunDecl already resolved by this evaluation
/// (`Cache._freeze_`, and `SpaceCache._freeze_` / `InternalSpaceCache._freeze_`
/// forwarding `self.base._freeze_()`). A `_freeze_` that returns `()` is
/// the translation-time guard (`executioncontext.py`
/// `ExecutionContext._freeze_` raises); that class is an ordinary instance
/// (`llannotation.py` `lltype_to_annotation`), not FrozenDesc (`rpbc.py`
/// `getFrozenPBCRepr`). Only the crate-stripped owner path is inserted;
/// a leaf spelling is not identity (`bookkeeper.py` tests the object).
#[cfg(test)]
pub(crate) fn harvest_freeze_classes_from_llbcs<L: std::borrow::Borrow<Llbc>>(
    llbcs: &[L],
) -> std::collections::HashMap<String, bool> {
    harvest_freeze_classes_from_llbcs_with_known(llbcs, &std::collections::HashMap::new())
}

/// [`harvest_freeze_classes_from_llbcs`] seeded with owners already resolved
/// from an earlier artefact (`Cache._freeze_` in `majit-rlib` before
/// `SpaceCache._freeze_` in the interpreter crate).
pub(crate) fn harvest_freeze_classes_from_llbcs_with_known<L: std::borrow::Borrow<Llbc>>(
    llbcs: &[L],
    known: &std::collections::HashMap<String, bool>,
) -> std::collections::HashMap<String, bool> {
    struct Cand<'a> {
        llbc_idx: usize,
        llbc: &'a Llbc,
        fd: &'a FunDecl,
        owner: String,
    }
    let borrowed: Vec<&Llbc> = llbcs.iter().map(std::borrow::Borrow::borrow).collect();
    let mut cands: Vec<Cand<'_>> = Vec::new();
    for (llbc_idx, llbc) in borrowed.iter().copied().enumerate() {
        for fd in llbc.iter_local_fns() {
            let Some((owner, leaf)) = impl_method_owner_for_fundecl(llbc, fd) else {
                continue;
            };
            if leaf != "_freeze_" || owner.is_empty() {
                continue;
            }
            if !freeze_method_returns_bool(llbc, fd) {
                continue;
            }
            cands.push(Cand {
                llbc_idx,
                llbc,
                fd,
                owner,
            });
        }
    }
    let mut known_owners = known.clone();
    let mut known_funs: std::collections::HashMap<(usize, u64), bool> =
        std::collections::HashMap::new();
    let mut resolved: Vec<Option<bool>> = vec![None; cands.len()];
    let mut failed = vec![false; cands.len()];
    for (i, cand) in cands.iter().enumerate() {
        if let Some(&value) = known_owners.get(&cand.owner) {
            resolved[i] = Some(value);
            known_funs.insert((cand.llbc_idx, cand.fd.def_id), value);
        }
    }
    let bind_owner = |known_owners: &mut std::collections::HashMap<String, bool>,
                      known_funs: &mut std::collections::HashMap<(usize, u64), bool>,
                      resolved: &mut [Option<bool>],
                      cands: &[Cand<'_>],
                      owner: &str,
                      value: bool| {
        match known_owners.get(owner) {
            Some(&prev) if prev != value => return,
            Some(_) => {}
            None => {
                known_owners.insert(owner.to_string(), value);
            }
        }
        for (j, other) in cands.iter().enumerate() {
            if other.owner != owner {
                continue;
            }
            if resolved[j].is_none() {
                resolved[j] = Some(value);
            }
            known_funs.insert((other.llbc_idx, other.fd.def_id), value);
        }
    };
    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..cands.len() {
            if resolved[i].is_some() || failed[i] {
                continue;
            }
            let cand = &cands[i];
            let llbc_idx = cand.llbc_idx;
            let def_id = cand.fd.def_id;
            let owner = cand.owner.clone();
            let llbc = cand.llbc;
            let fd = cand.fd;
            let value = match freeze_method_const_bool(llbc, fd, |callee_id| {
                if let Some(&value) = known_funs.get(&(llbc_idx, callee_id)) {
                    return Some(value);
                }
                let callee = llbc.fn_by_id(callee_id)?;
                let (callee_owner, leaf) = impl_method_owner_for_fundecl(llbc, callee)?;
                if leaf != "_freeze_" {
                    return None;
                }
                known_owners.get(&callee_owner).copied()
            }) {
                FreezeEval::Const(value) => value,
                FreezeEval::Pending => continue,
                FreezeEval::NonConst => {
                    failed[i] = true;
                    continue;
                }
            };
            changed = true;
            resolved[i] = Some(value);
            known_funs.insert((llbc_idx, def_id), value);
            bind_owner(
                &mut known_owners,
                &mut known_funs,
                &mut resolved,
                &cands,
                &owner,
                value,
            );
        }
    }
    let mut out = std::collections::HashMap::new();
    let verbose = std::env::var_os("MAJIT_RTYPER_VERBOSE").is_some_and(|v| v == "1");
    for (i, cand) in cands.iter().enumerate() {
        match resolved[i] {
            Some(value) => {
                out.insert(cand.owner.clone(), value);
            }
            None => {
                if verbose {
                    eprintln!(
                        "[PREPASS] _freeze_ on {} is not a translation-time bool constant",
                        cand.owner
                    );
                }
            }
        }
    }
    out
}

/// `bookkeeper.py` `immutablevalue` `assert x._freeze_() is True`:
/// only a `bool` result is FrozenDesc. Unit is the raise-guard shape.
fn freeze_method_returns_bool(llbc: &Llbc, fd: &FunDecl) -> bool {
    let Some(node) =
        tyref_node(&fd.signature.output, llbc).and_then(|n| strip_ty_indirections(n, llbc))
    else {
        return false;
    };
    match node.get("Scalar") {
        Some(serde_json::Value::String(s)) => s == "Bool",
        Some(serde_json::Value::Object(map)) => map.contains_key("Bool"),
        _ => false,
    }
}

enum FreezeEval {
    Const(bool),
    Pending,
    NonConst,
}

#[derive(Clone, Copy)]
enum FreezeAssigned {
    None,
    Pending,
    Value(bool),
}

/// Translation-time constant of a bool `_freeze_` body: every return path
/// assigns `_0` the same literal boolean, or the result of one direct call
/// to a FunDecl already known constant (`callee_const`, keyed by FunDeclId).
/// Allowed before the return: storage live/dead, gotos, and side-effect-free
/// place reads (borrows / field projections / derefs) that form that call's
/// arguments. Another call, an assert, a panic, or a write to a non-temporary
/// place is not constant. An Opaque body is pending until the same owner
/// resolves from another FunDecl.
fn freeze_method_const_bool(
    llbc: &Llbc,
    fd: &FunDecl,
    mut callee_const: impl FnMut(u64) -> Option<bool>,
) -> FreezeEval {
    let Some(body) = fd.unstructured_transient() else {
        return FreezeEval::Pending;
    };
    let blocks = body.body();
    if blocks.is_empty() {
        return FreezeEval::NonConst;
    }
    let arg_count = body.locals.arg_count;
    let mut agreed: Option<bool> = None;
    let mut pending = false;
    let mut stack = vec![(0usize, FreezeAssigned::None, false)];
    let mut seen: Vec<(usize, u8)> = Vec::new();
    while let Some((idx, mut assigned, mut used_call)) = stack.pop() {
        if idx >= blocks.len() {
            return FreezeEval::NonConst;
        }
        let tag = match (assigned, used_call) {
            (FreezeAssigned::None, false) => 0,
            (FreezeAssigned::None, true) => 1,
            (FreezeAssigned::Pending, false) => 2,
            (FreezeAssigned::Pending, true) => 3,
            (FreezeAssigned::Value(false), false) => 4,
            (FreezeAssigned::Value(false), true) => 5,
            (FreezeAssigned::Value(true), false) => 6,
            (FreezeAssigned::Value(true), true) => 7,
        };
        if seen.iter().any(|&row| row == (idx, tag)) {
            continue;
        }
        seen.push((idx, tag));
        let bb = &blocks[idx];
        if bb.is_cleanup {
            return FreezeEval::NonConst;
        }
        for st in &bb.statements {
            match st.stmt_kind_ref() {
                Ok(
                    StmtKind::StorageLive(_)
                    | StmtKind::StorageDead(_)
                    | StmtKind::Borrowck(_)
                    | StmtKind::PlaceMention(_),
                ) => {}
                Ok(StmtKind::Assign(_, _)) if used_call => {
                    return FreezeEval::NonConst;
                }
                Ok(StmtKind::Assign(place, rv)) if matches!(place.kind, PlaceKind::Local(0)) => {
                    let Some(value) = rvalue_const_bool(llbc, rv) else {
                        return FreezeEval::NonConst;
                    };
                    assigned = FreezeAssigned::Value(value);
                }
                Ok(StmtKind::Assign(place, rv))
                    if freeze_place_is_temporary(place, arg_count)
                        && freeze_rvalue_is_place_read(rv) => {}
                _ => return FreezeEval::NonConst,
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Return) => match assigned {
                FreezeAssigned::Value(value) => match agreed {
                    None => agreed = Some(value),
                    Some(prev) if prev == value => {}
                    Some(_) => return FreezeEval::NonConst,
                },
                FreezeAssigned::Pending => pending = true,
                FreezeAssigned::None => return FreezeEval::NonConst,
            },
            Ok(TermKind::Goto { target }) => {
                stack.push((*target as usize, assigned, used_call));
            }
            Ok(TermKind::Call { call, target, .. }) => {
                if used_call {
                    return FreezeEval::NonConst;
                }
                if !matches!(call.dest.kind, PlaceKind::Local(0)) {
                    return FreezeEval::NonConst;
                }
                let Some(callee_id) = freeze_call_fun_decl_id(&call.func) else {
                    return FreezeEval::NonConst;
                };
                used_call = true;
                assigned = match callee_const(callee_id) {
                    Some(value) => FreezeAssigned::Value(value),
                    None => FreezeAssigned::Pending,
                };
                stack.push((*target as usize, assigned, used_call));
            }
            _ => return FreezeEval::NonConst,
        }
    }
    if pending {
        FreezeEval::Pending
    } else {
        match agreed {
            Some(value) => FreezeEval::Const(value),
            None => FreezeEval::NonConst,
        }
    }
}

fn freeze_call_fun_decl_id(func: &CallFunc) -> Option<u64> {
    match func {
        CallFunc::Regular(reg) => match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => Some(*id),
            _ => None,
        },
        _ => None,
    }
}

fn freeze_place_is_temporary(place: &Place, arg_count: u64) -> bool {
    matches!(place.kind, PlaceKind::Local(n) if n > arg_count)
}

fn freeze_rvalue_is_place_read(rv: &Rvalue) -> bool {
    matches!(
        rv,
        Rvalue::Ref { .. } | Rvalue::Use(Operand::Copy(_) | Operand::Move(_), _)
    )
}

fn rvalue_const_bool(llbc: &Llbc, rv: &Rvalue) -> Option<bool> {
    let Rvalue::Use(Operand::Const(expr), _) = rv else {
        return None;
    };
    const_operand_bool(llbc, expr.as_ref())
}

fn const_operand_bool(llbc: &Llbc, expr: &Value) -> Option<bool> {
    let kind = llbc.const_expr_kind(expr)?;
    if let Some(b) = kind.get("Bool").and_then(Value::as_bool) {
        return Some(b);
    }
    kind.get("Literal")
        .and_then(|lit| lit.get("Bool"))
        .and_then(Value::as_bool)
}

/// The call path of a provided trait method (`src: {"TraitDefault": ..}`)
/// called at a concrete `Self`: `[owner(Self), leaf]`, qualified like an
/// impl owner.  The default body is generic over `Self`, so the call site's
/// first type argument names the type whose impl inherits the method —
/// `PartialOrd::gt` at `RBigInt` is `rbigint::RBigInt::gt`.  `None` for any
/// other callee, or when `Self` is not a nominal ADT.
pub(in crate::front::mir) fn trait_default_call_segments(
    llbc: &Llbc,
    fd: &FunDecl,
    generics: &serde_json::Value,
) -> Option<Vec<String>> {
    if !fd.is_trait_default() {
        return None;
    }
    let self_ty = generics.get("types")?.as_array()?.first()?;
    let td = llbc.type_by_id(resolve_tyexpr_to_adt_def_id_free(llbc, self_ty)?)?;
    let owner = td.item_meta.name_path_stripped().to_string();
    if owner.is_empty() {
        return None;
    }
    let leaf = match fd.item_meta.template_name().last()? {
        NameSeg::Ident { ident: (s, _) } => s.clone(),
        _ => return None,
    };
    let mut segments: Vec<String> = owner.split("::").map(str::to_string).collect();
    segments.push(leaf);
    Some(segments)
}

pub(in crate::front::mir) fn tyref_as_json(ty: &TyRef) -> serde_json::Value {
    match ty {
        TyRef::Dedup { id } => serde_json::json!({ "Deduplicated": id }),
        TyRef::Inline { value: (id, body) } => serde_json::json!({ "Value": [id, body] }),
        TyRef::Other(body) => (*body.0).clone(),
    }
}

pub(in crate::front::mir) fn depth0_typevar_index(node: &serde_json::Value) -> Option<usize> {
    let var = node.get("TypeVar")?;
    if let Some(bound) = var.get("Bound").and_then(serde_json::Value::as_array) {
        if bound.first()?.as_u64()? != 0 {
            return None;
        }
        return Some(bound.get(1)?.as_u64()? as usize);
    }
    var.get("Free")
        .and_then(serde_json::Value::as_u64)
        .map(|index| index as usize)
}

pub(in crate::front::mir) fn depth0_constvar_index(node: &serde_json::Value) -> Option<usize> {
    if let Some(n) = node.get("Var").and_then(serde_json::Value::as_u64) {
        return Some(n as usize);
    }
    for key in ["Var", "ConstVar", "TypeVar"] {
        let Some(var) = node.get(key) else {
            continue;
        };
        if let Some(bound) = var.get("Bound").and_then(serde_json::Value::as_array) {
            if bound.first()?.as_u64()? != 0 {
                return None;
            }
            return Some(bound.get(1)?.as_u64()? as usize);
        }
        if let Some(index) = var.get("Free").and_then(serde_json::Value::as_u64) {
            return Some(index as usize);
        }
        if let Some(index) = var.as_u64() {
            return Some(index as usize);
        }
    }
    None
}

pub(in crate::front::mir) fn ref_inner_and_kind(
    r: &serde_json::Value,
) -> (Option<&serde_json::Value>, Option<&str>) {
    if let Some(arr) = r.as_array() {
        (arr.get(1), arr.get(2).and_then(serde_json::Value::as_str))
    } else if let Some(obj) = r.as_object() {
        (
            obj.get("ty"),
            obj.get("kind").and_then(serde_json::Value::as_str),
        )
    } else {
        (None, None)
    }
}

pub(in crate::front::mir) fn json_ref_kind_is_mut(kind: Option<&str>) -> bool {
    kind.is_some_and(|k| k.eq_ignore_ascii_case("Mut"))
}

/// Unify `pattern` (impl `Self`, or a nested type argument) against the
/// call receiver. Shared vs Mut vs owned wrappers stay distinct:
/// `strip_ty_wrappers` would over-peel `&&T`. `ClassDesc.lookup`.
pub(in crate::front::mir) fn unify_receiver_ty(
    pattern: &serde_json::Value,
    actual: &serde_json::Value,
    subst: &mut Vec<Option<serde_json::Value>>,
    const_subst: &mut Vec<Option<serde_json::Value>>,
    llbc: &Llbc,
) -> bool {
    let Some(pattern) = strip_ty_indirections(pattern, llbc) else {
        return false;
    };
    let Some(actual) = strip_ty_indirections(actual, llbc) else {
        return false;
    };
    if let Some(index) = depth0_typevar_index(pattern) {
        if index >= subst.len() {
            subst.resize(index + 1, None);
        }
        match &subst[index] {
            Some(bound) => {
                let bound = bound.clone();
                let Some(bound) = strip_ty_indirections(&bound, llbc) else {
                    return false;
                };
                bound == actual
            }
            None => {
                subst[index] = Some(actual.clone());
                true
            }
        }
    } else if let (Some(pref), Some(aref)) = (pattern.get("Ref"), actual.get("Ref")) {
        let (pty, pkind) = ref_inner_and_kind(pref);
        let (aty, akind) = ref_inner_and_kind(aref);
        if json_ref_kind_is_mut(pkind) != json_ref_kind_is_mut(akind) {
            return false;
        }
        match (pty, aty) {
            (Some(pty), Some(aty)) => unify_receiver_ty(pty, aty, subst, const_subst, llbc),
            _ => false,
        }
    } else if pattern.get("Ref").is_some() || actual.get("Ref").is_some() {
        false
    } else if let (Some(ps), Some(as_)) = (pattern.get("Scalar"), actual.get("Scalar")) {
        charon_literal_to_ast_string(ps) == charon_literal_to_ast_string(as_)
    } else if pattern.get("Scalar").is_some() || actual.get("Scalar").is_some() {
        false
    } else if let (Some(pa), Some(aa)) = (
        pattern.get("Adt").and_then(serde_json::Value::as_object),
        actual.get("Adt").and_then(serde_json::Value::as_object),
    ) {
        match (type_decl_ref_adt_id(pa), type_decl_ref_adt_id(aa)) {
            (Some(pid), Some(aid)) => {
                if pid != aid && !same_nominal_adt(llbc, pid, aid) {
                    return false;
                }
            }
            (None, None) => {
                if pa.get("builtin") != aa.get("builtin") {
                    return false;
                }
            }
            _ => return false,
        }
        if !unify_const_generic_lists(
            pa.get("generics")
                .and_then(|g| g.get("const_generics"))
                .and_then(serde_json::Value::as_array),
            aa.get("generics")
                .and_then(|g| g.get("const_generics"))
                .and_then(serde_json::Value::as_array),
            const_subst,
        ) {
            return false;
        }
        unify_generic_type_lists(
            pa.get("generics")
                .and_then(|g| g.get("types"))
                .and_then(serde_json::Value::as_array),
            aa.get("generics")
                .and_then(|g| g.get("types"))
                .and_then(serde_json::Value::as_array),
            subst,
            const_subst,
            llbc,
        )
    } else {
        pattern == actual
    }
}

pub(in crate::front::mir) fn unify_const_generic_lists(
    pattern: Option<&Vec<serde_json::Value>>,
    actual: Option<&Vec<serde_json::Value>>,
    const_subst: &mut Vec<Option<serde_json::Value>>,
) -> bool {
    let empty: Vec<serde_json::Value> = Vec::new();
    let pattern = pattern.unwrap_or(&empty);
    let actual = actual.unwrap_or(&empty);
    if pattern.len() != actual.len() {
        return false;
    }
    pattern.iter().zip(actual.iter()).all(|(pattern, actual)| {
        if let Some(index) = depth0_constvar_index(pattern) {
            if index >= const_subst.len() {
                const_subst.resize(index + 1, None);
            }
            match &const_subst[index] {
                Some(bound) => bound == actual,
                None => {
                    const_subst[index] = Some(actual.clone());
                    true
                }
            }
        } else {
            pattern == actual
        }
    })
}

pub(in crate::front::mir) fn unify_generic_type_lists(
    pattern: Option<&Vec<serde_json::Value>>,
    actual: Option<&Vec<serde_json::Value>>,
    subst: &mut Vec<Option<serde_json::Value>>,
    const_subst: &mut Vec<Option<serde_json::Value>>,
    llbc: &Llbc,
) -> bool {
    let empty: Vec<serde_json::Value> = Vec::new();
    let pattern = pattern.unwrap_or(&empty);
    let actual = actual.unwrap_or(&empty);
    if pattern.len() != actual.len() {
        return false;
    }
    pattern
        .iter()
        .zip(actual.iter())
        .all(|(p, a)| unify_receiver_ty(p, a, subst, const_subst, llbc))
}

pub(in crate::front::mir) fn types_equal_after_subst(
    pattern: &serde_json::Value,
    actual: &serde_json::Value,
    subst: &[Option<serde_json::Value>],
    llbc: &Llbc,
) -> bool {
    let mut pattern = pattern.clone();
    let types: Vec<serde_json::Value> = subst
        .iter()
        .map(|bound| bound.clone().unwrap_or(serde_json::Value::Null))
        .collect();
    crate::front::clause_spec::substitute_type_vars(&mut pattern, llbc, &types, &[]);
    unify_receiver_ty(&pattern, actual, &mut Vec::new(), &mut Vec::new(), llbc)
}

pub(in crate::front::mir) fn trait_generic_args_match(
    impl_trait: &serde_json::Value,
    call_types: Option<&Vec<serde_json::Value>>,
    subst: &[Option<serde_json::Value>],
    llbc: &Llbc,
) -> bool {
    let Some(impl_types) = impl_trait
        .pointer("/generics/types")
        .and_then(serde_json::Value::as_array)
    else {
        return call_types.is_none_or(|types| types.is_empty());
    };
    let Some(call_types) = call_types else {
        return true;
    };
    if call_types.is_empty() {
        return true;
    }
    let impl_slice: &[serde_json::Value] = if call_types.len() + 1 == impl_types.len() {
        &impl_types[1..]
    } else if call_types.len() == impl_types.len() {
        impl_types
    } else {
        return false;
    };
    impl_slice
        .iter()
        .zip(call_types.iter())
        .all(|(pattern, actual)| types_equal_after_subst(pattern, actual, subst, llbc))
}

pub(in crate::front::mir) fn reconstructed_impl_generics(
    subst: &[Option<serde_json::Value>],
    const_subst: &[Option<serde_json::Value>],
    lens: Option<&majit_charon_reader::ImplGenericsLens>,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    let mut stack = Vec::new();
    reconstructed_impl_generics_at(subst, const_subst, lens, llbc, &mut stack)
}

/// One predicate already on the resolution stack: trait id and the
/// substituted type and const arguments (`unify_receiver_ty`).
struct OpenObligation {
    trait_id: u64,
    types: Vec<serde_json::Value>,
    consts: Vec<serde_json::Value>,
}

/// `FunctionDesc.specialize` / `cachedgraph`: the copied graph is for
/// these argument types, so each impl `trait_clauses` entry is a concrete
/// trait ref in clause order. A missing clause key keeps `trait_refs`.
/// An unresolved clause is `None` — a `Clause` ref would stay in the copy.
///
/// `stack` is the chain of predicates currently being resolved, not a
/// cache. The same predicate again is a cycle and stays unresolved.
/// `FunctionDesc.cachedgraph` has no numeric depth cutoff; a concrete
/// obligation tree is finite, so only a repeated predicate stops the walk.
fn reconstructed_impl_generics_at(
    subst: &[Option<serde_json::Value>],
    const_subst: &[Option<serde_json::Value>],
    lens: Option<&majit_charon_reader::ImplGenericsLens>,
    llbc: &Llbc,
    stack: &mut Vec<OpenObligation>,
) -> Option<serde_json::Value> {
    let type_n = lens
        .and_then(|lens| lens.types_len)
        .map(|n| n as usize)
        .unwrap_or(subst.len());
    let const_n = lens
        .and_then(|lens| lens.const_generics_len)
        .map(|n| n as usize)
        .unwrap_or(const_subst.len());
    let types = filled_subst(subst, type_n)?;
    let const_generics = filled_subst(const_subst, const_n)?;
    let trait_refs = if let Some(clauses) = lens.and_then(|lens| lens.trait_clauses.as_ref()) {
        let refs = concrete_clause_refs(clauses, &types, &const_generics, llbc, stack)?;
        if refs.len() != clauses.len() {
            return None;
        }
        serde_json::Value::Array(refs)
    } else {
        lens.and_then(|lens| lens.trait_refs.clone())
            .unwrap_or_else(|| serde_json::json!([]))
    };
    Some(serde_json::json!({
        "types": types,
        "const_generics": const_generics,
        "trait_refs": trait_refs,
    }))
}

/// One concrete ref per clause, same order as `trait_clauses`.
/// `ClassDesc.lookup`: `Ty: Trait` is the impl whose predicate unifies
/// with the substituted arguments. Several matches stay unresolved.
/// Zero matches of a decl with no items is `BuiltinImplData`
/// (`TraitRefKind::BuiltinOrAuto`). Zero matches of a decl with items
/// stays unresolved (`FunctionDesc.cachedgraph`).
fn concrete_clause_refs(
    clauses: &[majit_charon_reader::schema::ImplTraitClause],
    types: &[serde_json::Value],
    const_generics: &[serde_json::Value],
    llbc: &Llbc,
    stack: &mut Vec<OpenObligation>,
) -> Option<Vec<serde_json::Value>> {
    let mut refs = Vec::with_capacity(clauses.len());
    for clause in clauses {
        let next = concrete_clause_ref(clause, types, const_generics, &refs, llbc, stack)?;
        refs.push(next);
    }
    Some(refs)
}

fn concrete_clause_ref(
    clause: &majit_charon_reader::schema::ImplTraitClause,
    types: &[serde_json::Value],
    const_generics: &[serde_json::Value],
    earlier: &[serde_json::Value],
    llbc: &Llbc,
    stack: &mut Vec<OpenObligation>,
) -> Option<serde_json::Value> {
    let trait_id = clause.trait_id?;
    let (arg_types, arg_consts) = substituted_clause_args(clause, types, const_generics, llbc)?;
    if obligation_on_stack(stack, trait_id, &arg_types, &arg_consts, llbc) {
        return None;
    }
    let nested = substituted_clause_trait_refs(clause, types, const_generics, earlier, llbc)?;
    let decl_ref = clause_trait_decl_ref(trait_id, &arg_types, &arg_consts, &nested);
    match unique_impl_for_predicate(trait_id, &arg_types, &arg_consts, llbc) {
        ClausePredicateImpls::Several => None,
        ClausePredicateImpls::One {
            row_index,
            subst,
            const_subst,
        } => {
            stack.push(OpenObligation {
                trait_id,
                types: arg_types,
                consts: arg_consts,
            });
            let impl_generics = reconstructed_impl_generics_at(
                &subst,
                &const_subst,
                llbc.trait_impl_generics(row_index),
                llbc,
                stack,
            );
            stack.pop();
            let impl_generics = impl_generics?;
            Some(serde_json::json!({
                "kind": {
                    "TraitImpl": {
                        "id": row_index as u64,
                        "generics": impl_generics,
                    }
                },
                "trait_decl_ref": decl_ref,
            }))
        }
        ClausePredicateImpls::Zero => builtin_or_auto_clause_ref(trait_id, decl_ref, llbc),
    }
}

fn clause_trait_decl_ref(
    trait_id: u64,
    types: &[serde_json::Value],
    const_generics: &[serde_json::Value],
    trait_refs: &[serde_json::Value],
) -> serde_json::Value {
    serde_json::json!({
        "skip_binder": {
            "id": trait_id,
            "generics": {
                "regions": [],
                "types": types,
                "const_generics": const_generics,
                "trait_refs": trait_refs,
            }
        }
    })
}

/// Zero impl rows and a decl with no methods, consts, or types.
/// `TraitRefKind::BuiltinOrAuto` / `BuiltinImplData`: `lang_item` is the
/// label (`BuiltinImplData::Sized`), and a decl without one is
/// `BuiltinImplData::Auto`. A decl with items stays unresolved.
/// `FunctionDesc.specialize` keys the copy on what the body calls, and an
/// item-less decl has nothing to dispatch.
fn builtin_or_auto_clause_ref(
    trait_id: u64,
    decl_ref: serde_json::Value,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    let decl = llbc.trait_by_id(trait_id)?;
    if !decl.methods.is_empty() || decl.has_consts || decl.has_types {
        return None;
    }
    let builtin_data = decl.item_meta.lang_item.as_deref().unwrap_or("Auto");
    Some(serde_json::json!({
        "kind": {
            "BuiltinOrAuto": {
                "builtin_data": builtin_data,
                "parent_trait_refs": [],
                "types": []
            }
        },
        "trait_decl_ref": decl_ref,
    }))
}

/// `stack` already holds this predicate. Compared by `unify_receiver_ty`
/// after substitution, the same relation as `types_equal_after_subst`.
fn obligation_on_stack(
    stack: &[OpenObligation],
    trait_id: u64,
    types: &[serde_json::Value],
    consts: &[serde_json::Value],
    llbc: &Llbc,
) -> bool {
    let types = types.to_vec();
    let consts = consts.to_vec();
    stack.iter().any(|frame| {
        frame.trait_id == trait_id
            && unify_generic_type_lists(
                Some(&frame.types),
                Some(&types),
                &mut Vec::new(),
                &mut Vec::new(),
                llbc,
            )
            && unify_const_generic_lists(Some(&frame.consts), Some(&consts), &mut Vec::new())
    })
}

/// Clause arguments with the impl's type and const parameters replaced.
/// A clause is a `PolyTraitRef`: its variables are `Bound(1, i)` under
/// `skip_binder` (`move_under_binder`). `substitute_type_vars` enters
/// that binder. `None` when a variable is still open
/// (`FunctionDesc.cachedgraph`).
fn substituted_clause_args(
    clause: &majit_charon_reader::schema::ImplTraitClause,
    types: &[serde_json::Value],
    const_generics: &[serde_json::Value],
    llbc: &Llbc,
) -> Option<(Vec<serde_json::Value>, Vec<serde_json::Value>)> {
    let mut pred = serde_json::json!({
        "regions": [],
        "skip_binder": {
            "generics": {
                "types": clause.types,
                "const_generics": clause.const_generics,
            }
        }
    });
    crate::front::clause_spec::substitute_type_vars(&mut pred, llbc, types, const_generics);
    let generics = pred.pointer("/skip_binder/generics")?;
    crate::front::clause_spec::concrete_type_args(generics, llbc)
}

/// Nested `GenericArgs.trait_refs` of a clause, substituted with the
/// impl's type and const parameters. They live under the same
/// `skip_binder` as the clause types (`move_under_binder`). A `Clause`
/// naming an earlier clause of this impl becomes that clause's concrete
/// ref (`TraitParam::identity_tref_at_depth`: `Bound(2, id)` under the
/// clause binder plus the nested `PolyTraitRef`). `None` when a nested
/// ref is not closed (`trait_ref_is_closed`, via
/// `concrete_trait_refs_or_empty`): a `Clause`, a `ParentClause`
/// `resolve_trait_ref` cannot resolve, a `Deduplicated` id with no
/// `dedup_trait_body`, or a `TraitImpl` / `BuiltinOrAuto` whose generics
/// still name one.
fn substituted_clause_trait_refs(
    clause: &majit_charon_reader::schema::ImplTraitClause,
    types: &[serde_json::Value],
    const_generics: &[serde_json::Value],
    earlier: &[serde_json::Value],
    llbc: &Llbc,
) -> Option<Vec<serde_json::Value>> {
    if clause.trait_refs.is_empty() {
        return Some(Vec::new());
    }
    let mut pred = serde_json::json!({
        "regions": [],
        "skip_binder": {
            "generics": {
                "trait_refs": clause.trait_refs,
            }
        }
    });
    crate::front::clause_spec::substitute_type_vars(&mut pred, llbc, types, const_generics);
    crate::front::clause_spec::substitute_clauses_under(&mut pred, llbc, earlier, 0);
    let generics = pred.pointer("/skip_binder/generics")?;
    crate::front::clause_spec::concrete_trait_refs_or_empty(generics, llbc)
}

/// How many `trait_impls` rows prove one clause predicate.
/// `ClassDesc.lookup`: several rows are ambiguous.
enum ClausePredicateImpls {
    Zero,
    One {
        row_index: usize,
        subst: Vec<Option<serde_json::Value>>,
        const_subst: Vec<Option<serde_json::Value>>,
    },
    Several,
}

fn unique_impl_for_predicate(
    trait_id: u64,
    types: &Vec<serde_json::Value>,
    const_generics: &Vec<serde_json::Value>,
    llbc: &Llbc,
) -> ClausePredicateImpls {
    let mut found = None;
    for (row_index, row) in llbc.trait_impl_rows_of(trait_id) {
        let mut subst = Vec::new();
        let mut const_subst = Vec::new();
        if !impl_predicate_unifies(
            row,
            types,
            const_generics,
            &mut subst,
            &mut const_subst,
            llbc,
        ) {
            continue;
        }
        if found.is_some() {
            return ClausePredicateImpls::Several;
        }
        found = Some(ClausePredicateImpls::One {
            row_index,
            subst,
            const_subst,
        });
    }
    found.unwrap_or(ClausePredicateImpls::Zero)
}

fn impl_predicate_unifies(
    row: &serde_json::Value,
    types: &Vec<serde_json::Value>,
    const_generics: &Vec<serde_json::Value>,
    subst: &mut Vec<Option<serde_json::Value>>,
    const_subst: &mut Vec<Option<serde_json::Value>>,
    llbc: &Llbc,
) -> bool {
    let generics = row.pointer("/impl_trait/generics");
    let pattern_types = generics
        .and_then(|generics| generics.get("types"))
        .and_then(serde_json::Value::as_array);
    let pattern_consts = generics
        .and_then(|generics| generics.get("const_generics"))
        .and_then(serde_json::Value::as_array);
    unify_generic_type_lists(pattern_types, Some(types), subst, const_subst, llbc)
        && unify_const_generic_lists(pattern_consts, Some(const_generics), const_subst)
}

pub(in crate::front::mir) fn filled_subst(
    subst: &[Option<serde_json::Value>],
    n: usize,
) -> Option<Vec<serde_json::Value>> {
    if subst.len() < n {
        return None;
    }
    subst[..n]
        .iter()
        .cloned()
        .collect::<Option<Vec<serde_json::Value>>>()
}

pub(in crate::front::mir) fn merge_impl_and_method_generics(
    impl_generics: &serde_json::Value,
    method_generics: &serde_json::Value,
) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for key in ["types", "const_generics", "trait_refs"] {
        let mut items = impl_generics
            .get(key)
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();
        if let Some(more) = method_generics
            .get(key)
            .and_then(serde_json::Value::as_array)
        {
            items.extend(more.iter().cloned());
        }
        out.insert(key.to_string(), serde_json::Value::Array(items));
    }
    serde_json::Value::Object(out)
}

/// Unique impl of `trait_id` whose method first input unifies with the
/// call receiver, including every reference layer and trait generic args.
/// Const-generic bindings come from that unification
/// (`FunctionDesc.cachedgraph`). Zero or several matches stay unresolved
/// (`ClassDesc.lookup`).
pub(in crate::front::mir) fn trait_impl_match_for_receiver(
    first_arg_ty: &TyRef,
    payload: &serde_json::Value,
    llbc: &Llbc,
) -> Option<(u64, u64, serde_json::Value)> {
    let recv = tyref_as_json(first_arg_ty);
    let arr = payload.as_array()?;
    let trait_id = trait_ref_decl_id(arr.first()?, llbc)?;
    let method_idx = arr.get(1)?.as_u64()?;
    let call_types = traitref_unwrap(arr.first()?, llbc, 0)
        .and_then(crate::front::clause_spec::trait_decl_pred)
        .and_then(|pred| pred.pointer("/generics/types"))
        .and_then(serde_json::Value::as_array);
    let mut found = None;
    for (i, row) in llbc.trait_impl_rows_of(trait_id) {
        let Some(impl_trait) = row.get("impl_trait") else {
            continue;
        };
        let impl_id = i as u64;
        let Some(fn_id) = impl_or_default_method_fn_id(llbc, impl_id, method_idx) else {
            continue;
        };
        let Some(fd) = llbc.fn_by_id(fn_id) else {
            continue;
        };
        let Some(first_input) = fd.signature.inputs.first() else {
            continue;
        };
        let pattern = tyref_as_json(first_input);
        let mut subst = Vec::new();
        let mut const_subst = Vec::new();
        if !unify_receiver_ty(&pattern, &recv, &mut subst, &mut const_subst, llbc) {
            continue;
        }
        if !trait_generic_args_match(impl_trait, call_types, &subst, llbc) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        let impl_generics =
            reconstructed_impl_generics(&subst, &const_subst, llbc.trait_impl_generics(i), llbc)?;
        found = Some((impl_id, fn_id, impl_generics));
    }
    found
}

/// Impl (or trait-default) FunDecl a `CallKind::Trait` names when the
/// receiver unifies with exactly one impl method. `description.py`
/// `ClassDesc.lookup`: the method is looked up on that class; a missing
/// override inherits the default. Returns the FunDecl id, the path
/// `spec_segments` would register, and the impl generics reconstructed
/// from that unification (`FunctionDesc.cachedgraph` / `specialize`).
/// `None` when no unique impl matches, or the method has no body.
pub(in crate::front::mir) fn trait_method_on_known_receiver(
    first_arg_ty: Option<&TyRef>,
    payload: &serde_json::Value,
    llbc: &Llbc,
) -> Option<(u64, Vec<String>, serde_json::Value)> {
    let ty = first_arg_ty?;
    let (_, fn_id, impl_generics) = trait_impl_match_for_receiver(ty, payload, llbc)?;
    let (fn_id, segments) = fun_decl_call_segments(llbc, fn_id)?;
    Some((fn_id, segments, impl_generics))
}

/// `spec_segments` path of an impl (or inherited default) FunDecl, the
/// same `CallTarget::FunctionPath` the concrete-receiver path emits.
pub(in crate::front::mir) fn impl_method_call_segments(
    llbc: &Llbc,
    impl_id: u64,
    method_idx: u64,
) -> Option<(u64, Vec<String>)> {
    fun_decl_call_segments(
        llbc,
        impl_or_default_method_fn_id(llbc, impl_id, method_idx)?,
    )
}

fn fun_decl_call_segments(llbc: &Llbc, fn_id: u64) -> Option<(u64, Vec<String>)> {
    let fd = llbc.fn_by_id(fn_id)?;
    if !crate::front::clause_spec::decl_has_unstructured_body(fd) {
        return None;
    }
    let path = fd.item_meta.name_path_str();
    let leaf = path.rsplit("::").next().unwrap_or("fn");
    Some((fn_id, spec_segments(llbc, fd, leaf)))
}

/// Unique trait declaration whose `name_path` is `path`.
/// Zero or several matches stay unresolved (`ClassDesc.lookup`).
pub(in crate::front::mir) fn unique_trait_decl_id(llbc: &Llbc, path: &str) -> Option<u64> {
    let mut found = None;
    for decl in llbc.iter_trait_decls() {
        if decl.item_meta.name_path_str() != path {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(decl.def_id);
    }
    found
}

/// Unique `impl Trait for T` row whose Self ADT is `adt_id`.
///
/// [`trait_impl_rows_of`] plus the row's `impl_trait` Self via
/// [`tyexpr_to_adt_def_id`]. `Llbc::trait_impl_generics` is the
/// row-level length lens and `trait_impl_types` the associated-type
/// table; Self stays on the reconstructed `impl_trait.generics.types`
/// (`has_explicit_drop_impl`). A later type argument that names a
/// different ADT is another instantiation (`PartialEq<U> for T`) and
/// does not match. Zero or several matches stay unresolved
/// (`ClassDesc.lookup`).
pub(in crate::front::mir) fn unique_trait_impl_for_adt(
    llbc: &Llbc,
    trait_id: u64,
    adt_id: u64,
) -> Option<u64> {
    let mut found = None;
    for (row_index, row) in llbc.trait_impl_rows_of(trait_id) {
        if row.get("is_negative").and_then(serde_json::Value::as_bool) == Some(true) {
            continue;
        }
        let Some(types) = row
            .get("impl_trait")
            .and_then(|impl_trait| impl_trait.get("generics"))
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        let Some(self_id) = types.first().and_then(|ty| tyexpr_to_adt_def_id(llbc, ty)) else {
            continue;
        };
        if self_id != adt_id && !same_nominal_adt(llbc, self_id, adt_id) {
            continue;
        }
        if types.iter().skip(1).any(|ty| {
            tyexpr_to_adt_def_id(llbc, ty)
                .is_some_and(|rhs_id| rhs_id != self_id && !same_nominal_adt(llbc, rhs_id, self_id))
        }) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(row_index as u64);
    }
    found
}

/// The std alias an inherent `impl Atomic<T>` block's methods are spelled
/// under: `AtomicU8` for `Atomic<u8>`, `AtomicPtr` for `Atomic<*mut T>`.
/// `core::sync::atomic` declares each width as a type alias of `Atomic<T>`
/// (`pub type AtomicU8 = Atomic<u8>`) with its own inherent impl, so the
/// type argument, not the generic `Atomic` decl, names the owner.  `None`
/// for any other impl.
pub(in crate::front::mir) fn impl_atomic_alias_leaf(
    llbc: &Llbc,
    impl_seg: &NameSeg,
) -> Option<String> {
    let self_ty = impl_seg.impl_ty_skip_binder()?;
    let self_ty: TyRef = serde_json::from_value(self_ty.clone()).ok()?;
    if tyref_atomic_is_ptr(&self_ty, llbc) {
        return Some("AtomicPtr".to_string());
    }
    let scalar = tyref_atomic_inner_scalar_str(&self_ty, llbc)?;
    let mut chars = scalar.chars();
    let first = chars.next()?.to_ascii_uppercase();
    Some(format!("Atomic{first}{}", chars.as_str()))
}

/// Harvest display segments of a function named by a `FnDef` constant or
/// type — the spelling `decode_constant` stores in a function-item
/// value's `segments` and `call_target_segments` emits for a direct
/// call.  The leaf is [`instance_leaf`] when Charon instantiated the
/// declaration (`FunctionDesc.cachedgraph`). Unique identity lives on
/// [`registered_path_for_fun_decl`] and is stamped as
/// `CallTarget::FunctionPath.resolved_path`.
pub(in crate::front::mir) fn fundecl_fn_item_segments(llbc: &Llbc, fd: &FunDecl) -> Vec<String> {
    spec_segments(llbc, fd, &registered_leaf(llbc, fd))
}

/// For a `Deref` / `DerefMut` trait-impl method, resolve the leaf
/// identifier of the implementing `Self` ADT (`Box`, `Rc`, `Arc`, …)
/// directly from the impl's `Self` type, bypassing the
/// registry-keyed `impl_method_owner_for_fundecl` (which resolves only
/// self-receiver methods it can key into `CallRegistry`).  Used to
/// subtract the `cast_pointer` thin-pointer rewrite for the
/// header-offset handles whose word is not the pointee address.
/// Returns `None` when the owner cannot be resolved, in which case the
/// caller keeps the ordinary thin-pointer treatment.
pub(in crate::front::mir) fn deref_impl_owner_leaf(llbc: &Llbc, fd: &FunDecl) -> Option<String> {
    let path = impl_owner_path(llbc, fd)?;
    Some(path.rsplit("::").next().unwrap_or(&path).to_string())
}

/// The full `name_path` of the ADT whose inherent or trait impl owns `fd`.
pub(in crate::front::mir) fn impl_owner_path(llbc: &Llbc, fd: &FunDecl) -> Option<String> {
    let segs = &fd.item_meta.name;
    let last_idx = segs
        .iter()
        .rposition(|s| matches!(s, NameSeg::Ident { .. }))?;
    if last_idx == 0 {
        return None;
    }
    let impl_seg = &segs[last_idx - 1];
    if !impl_seg.is_impl() {
        return None;
    }
    let adt_def_id = resolve_impl_owner_adt_def_id_free(llbc, impl_seg)?;
    Some(llbc.type_by_id(adt_def_id)?.item_meta.name_path())
}

/// Collect, from the lowered MIR,
/// `(path-segments, Signature, FUNC.RESULT token)` for every local `unsafe
/// fn` / unsafe impl-method whose return type projects to a token
/// [`crate::translator::rtyper::cutover::residual_return_shell`] can model.
/// Being `unsafe` does not hold a body back from lowering — no gate reads
/// `signature.is_unsafe` outside this collector.  What an unsafe callee is
/// missing is a registry key under the spelling its
/// `OpKind::Call::FunctionPath` sites emit; without one the dual gate Skips
/// with "not registered in CallRegistry".
///
/// A stub supplies that key and nothing else: the entry's graph is a
/// one-link return shell carrying the declared result, so what registration
/// changes is whether the *caller* can annotate past the call.  That is why the
/// result token is projected through the same
/// [`dont_look_inside_return_token`] the `@jit.dont_look_inside` residual
/// path uses: both describe one residual boundary's declared result, and
/// keeping one projection keeps the two in step.
///
/// The single registration key must equal the call-site lookup. A free
/// fn keys as the crate-included `name_path()` split on every `::`
/// (`["pyre_interpreter", "objspace", "std", "mapdict", "fn"]`) — the
/// exact segment vector the Call terminator and `FnDef`-constant
/// call-sites emit (`call_target_segments` / `decode_constant` both
/// `name_path().split("::")` without stripping the crate).
/// `register_unsafe_fn_stubs` registers a single verbatim key with no
/// alias fan-out (unlike `free_function_alias_paths`), and three-plus-
/// segment paths are excluded from the `lookup_with_leaf_match`
/// fallback, so a crate-stripped or module-collapsed key would miss the
/// nested call site.  Free functions and impl-owned functions are both
/// collected and keyed on `name_path()`: an impl method usually lowers
/// to `CallTarget::Method` (resolved through the receiver classdef), but
/// a receiver-less associated function and any impl method reached
/// through an `FnDef` constant fall back to `CallTarget::FunctionPath {
/// name_path }`, whose lookup is served only by this registry.  Argument
/// names come from the Charon body locals, falling back to `arg{N}`.
/// A return type `residual_return_shell` declines surfaces no entry,
/// preserving the original "not registered" Skip for that fn.
///
/// `pub` so `test_cel_census`'s registration classifier can ask this
/// collector which paths the stub channel holds instead of mirroring the
/// accept filters below — a mirror that drifts labels a declined fn
/// registered, which is the one direction that hides residue.
pub fn collect_unsafe_fn_stubs_from_llbc(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Vec<crate::translator::rtyper::cutover::ResidualStubSpec> {
    collect_fn_stubs_from_llbc_if(
        llbc,
        gc_struct_ids,
        error_carrier,
        |fd| fd.signature.is_unsafe,
        false,
        raw_alloc_flavor_structs,
        struct_fields,
    )
}

/// Collect signature-only residual stubs for every local function whose
/// markers make it opaque to the JIT policy ([`hints_reject_body`]:
/// `#[dont_look_inside]` and `#[elidable]` alike), including functions which
/// the JIT policy correctly omitted from `CallControl::function_graphs`.
///
/// RPython creates the `FunctionDesc` from the callable independently of
/// `find_all_graphs`, then `JitPolicy.look_inside_graph` merely keeps its body
/// out of the JitCode closure.  Feeding these declarations through the same
/// annotator-only stub carrier restores that ordering: a caller can annotate
/// the declared residual call even though there is intentionally no body to
/// compile.
///
/// Both hint spellings need the same carrier for the same reason, and a
/// declaration reached only through a caller's lift needs it most: the
/// `function_graphs` residualize arm in
/// `cutover::populate_call_registry_from_call_graphs` can only stub a callee
/// the MIR loop already turned into a `SemanticFunction`, so an opaque callee
/// whose body never lowered (`build_semantic_program`'s
/// `declaration-has-no-unstructured-body` and unrecognised-shape drops) held
/// no registry key at all and every caller that named it failed its own lift
/// with "not registered in CallRegistry".  Keying off the marker rather than
/// off the lowered body is what `_reject_function` already implies: the body
/// was never going to be compiled, so whether it could be lowered must not
/// decide whether the call site can be annotated.
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn collect_policy_opaque_fn_stubs_from_llbc(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Vec<crate::translator::rtyper::cutover::ResidualStubSpec> {
    let marked = policy_opaque_fn_set_of(llbc);
    collect_fn_stubs_from_llbc_if(
        llbc,
        gc_struct_ids,
        error_carrier,
        |fd| crate::front::llbc_hints::fun_decl_has_harvested_hint(llbc, fd, &marked),
        true,
        raw_alloc_flavor_structs,
        struct_fields,
    )
}

/// Signature row of a declaration the front end declares as an
/// `rffi.llexternal` ([`CrateLowering::declare_llexternal`]); its body is
/// never walked.
pub(in crate::front::mir) fn declined_atomic_load_fun_decl(
    llbc: &Llbc,
    fd: &FunDecl,
    decline_reason: String,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> crate::translator::rtyper::lltypesystem::module::ll_extaccessor::DeclinedFunDecl {
    use crate::translator::rtyper::lltypesystem::module::ll_extaccessor::DeclinedFunDecl;
    let segments: Vec<String> = fd
        .item_meta
        .name_path_str()
        .split("::")
        .map(String::from)
        .collect();
    DeclinedFunDecl {
        segments,
        arg_lltypes: fd
            .signature
            .inputs
            .iter()
            .map(|ty| tyref_to_external_lltype(ty, llbc, struct_fields))
            .collect(),
        result_lltype: tyref_to_external_lltype(&fd.signature.output, llbc, struct_fields),
        has_translatable_body: false,
        decline_reason,
        identity: Some(registered_path_for_fun_decl(llbc, fd)),
    }
}

pub(in crate::front::mir) fn tyref_to_external_lltype(
    ty: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    if is_unit_type(ty, llbc) {
        return LowLevelType::Void;
    }
    // `tyref_to_value_type` peels `&T` and types an atomic wrapper as
    // its inner scalar, so a pointer argument would look like a word.
    // The residual-call ABI refuses pointer args; keep them Address.
    if output_type_is_ref(ty, llbc) || tyref_is_raw_pointer(ty, llbc) {
        return LowLevelType::Address;
    }
    let inputs = value_type_inputs(llbc);
    match tyref_to_value_type_with(
        ty,
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    ) {
        ValueType::Int => LowLevelType::Signed,
        ValueType::Unsigned => LowLevelType::Unsigned,
        ValueType::Int128 => LowLevelType::SignedLongLongLong,
        ValueType::UInt128 => LowLevelType::UnsignedLongLongLong,
        ValueType::Bool => LowLevelType::Bool,
        ValueType::Float => LowLevelType::Float,
        ValueType::SingleFloat => LowLevelType::SingleFloat,
        ValueType::Void => LowLevelType::Void,
        _ => LowLevelType::Address,
    }
}

pub(in crate::front::mir) fn tyref_is_raw_pointer(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(serde_json::Value::as_object)
        .is_some_and(|obj| obj.contains_key("RawPtr"))
}

/// `ty` is one `&` / `&mut` / `*const` / `*mut` whose pointee is a
/// primitive (`i64`, `usize`, `bool`, `f64`, …).
///
/// `lltype.Ptr` cannot point at a primitive. `Rvalue::Ref` of a primitive
/// aliases the scalar, so a reference's flow value is that word and
/// `history.py` `getkind` banks it as `int` or `float`. A raw pointer is
/// the address: `getkind` banks every raw `Ptr` as `int`, including
/// `*mut f64`. A byte pointer stays `None` (the caller keeps `Ref`):
/// pyre erases a GC reference to `*mut u8` (`gc_hook::try_gc_write_barrier`,
/// frame and dict storage). Returns `None` for a pointer to an ADT
/// (`*mut PyObject`), a pointer to a pointer, and every non-pointer type.
/// 128-bit primitives stay `None`: `getkind` rejects them.
pub(in crate::front::mir) fn tyref_scalar_pointee_value_type(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<ValueType> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let obj = node.as_object()?;
    let (pointee, is_raw) = match obj.get("Ref").and_then(serde_json::Value::as_array) {
        Some(arr) => (arr.get(1)?, false),
        None => (
            obj.get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())?,
            true,
        ),
    };
    let prim = tyref_primitive_node(pointee, llbc)?;
    let scalar = prim.as_object()?.get("Scalar")?;
    let pointee_vt = scalar_value_type(scalar)?;
    let supported = matches!(
        pointee_vt,
        ValueType::Int
            | ValueType::Unsigned
            | ValueType::Bool
            | ValueType::Float
            | ValueType::SingleFloat
    );
    if !supported {
        return None;
    }
    if is_raw {
        let tag = scalar
            .as_object()
            .and_then(|obj| obj.get("Integer"))
            .and_then(serde_json::Value::as_object)
            .and_then(|int| int.get("Signed").or_else(|| int.get("Unsigned")))
            .and_then(serde_json::Value::as_str);
        if matches!(tag, Some("I8" | "U8")) {
            return None;
        }
        return Some(ValueType::Int);
    }
    Some(pointee_vt)
}

/// Nested `Ref` of a primitive (`&&i64`, `&&&f64`).
///
/// [`tyref_scalar_pointee_value_type`] peels one pointer and returns
/// `None` for a pointer to a pointer, which is correct for call-result
/// banking (`iterator_payload_element` of `&[&i64]`). A declared
/// parameter of `PartialOrd<&B> for &A` is `&&T`; the caller already
/// aliases `&T` to the scalar (`history.py` `getkind`). Used only by
/// [`input_param_value_type`].
pub(in crate::front::mir) fn tyref_nested_ref_to_scalar_value_type(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<ValueType> {
    let mut node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let mut refs = 0u8;
    loop {
        let obj = node.as_object()?;
        let arr = obj.get("Ref").and_then(serde_json::Value::as_array)?;
        node = strip_ty_indirections(arr.get(1)?, llbc)?;
        refs = refs.saturating_add(1);
        if refs > 24 {
            return None;
        }
        let Some(prim) = tyref_primitive_node(node, llbc) else {
            continue;
        };
        if refs < 2 {
            return None;
        }
        let scalar = prim.as_object()?.get("Scalar")?;
        let pointee_vt = scalar_value_type(scalar)?;
        return matches!(
            pointee_vt,
            ValueType::Int
                | ValueType::Unsigned
                | ValueType::Bool
                | ValueType::Float
                | ValueType::SingleFloat
        )
        .then_some(pointee_vt);
    }
}

/// `char` / `&char` / `&&char` stay `ValueType::Int` (`getkind` of
/// UniChar is `'int'`), while the annotator cell is
/// `SomeUnicodeCodePoint`. Carry `"char"` so
/// `derive_subject_inputcells` seeds that cell.
pub(in crate::front::mir) fn tyref_char_class_root(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    let mut node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    for _ in 0..24 {
        let obj = node.as_object()?;
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            node = strip_ty_indirections(arr.get(1)?, llbc)?;
            continue;
        }
        let scalar = obj.get("Scalar")?;
        let is_char = match scalar {
            serde_json::Value::String(s) => s == "Char",
            serde_json::Value::Object(map) => map.contains_key("Char"),
            _ => false,
        };
        return is_char.then(|| "char".to_string());
    }
    None
}

/// `&[T]` / `&mut [T]` whose element is a GC pointer, not a raw address.
pub(in crate::front::mir) fn borrow_pointee_is_ptr_slice(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let Some(obj) = node.as_object() else {
        return false;
    };
    if obj.get("RawPtr").is_some() {
        return false;
    }
    let Some(borrow) = obj.get("Ref").and_then(serde_json::Value::as_array) else {
        return false;
    };
    let Some(pointee) = borrow
        .get(1)
        .and_then(|pointee| strip_ty_indirections(pointee, llbc))
    else {
        return false;
    };
    let Some(elem) = pointee
        .as_object()
        .and_then(|obj| obj.get("Slice"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|elem| strip_ty_indirections(elem, llbc))
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    pointer_elem_pointee_is_gc(elem, llbc, gc_struct_ids)
}

/// The slice element is a `Ref` or `RawPtr` to a declared GC struct.
/// A pointer to a scalar or a raw allocation stays an address.
pub(in crate::front::mir) fn pointer_elem_pointee_is_gc(
    elem: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    let (key, pointee_idx) = if elem.contains_key("Ref") {
        ("Ref", 1)
    } else if elem.contains_key("RawPtr") {
        ("RawPtr", 0)
    } else {
        return false;
    };
    let Some(pointee) = elem
        .get(key)
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(pointee_idx))
        .and_then(|pointee| strip_ty_indirections(pointee, llbc))
    else {
        return false;
    };
    if let Some(def_id) = adt_node_def_id(pointee)
        && adt_path_is_gc_container(llbc, def_id)
    {
        return true;
    }
    let Some(td) = adt_node_def_id(pointee).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    let Some(sid) = declared_adt_struct_id(pointee, llbc) else {
        return false;
    };
    struct_id_is_declared_gc(gc_struct_ids, sid, td.item_meta.name_path_stripped())
}

/// `getkind` of a raw `Ptr` whose pointee is a non-byte primitive.
///
/// References return `None`. Inside a looked-inside graph `Rvalue::Ref`
/// of a primitive aliases the scalar word; [`tyref_scalar_pointee_value_type`]
/// names the pointee for a parameter or a `Rvalue::Ref`, not for a call
/// result. A residual (`dont_look_inside`) callee whose declared parameter
/// is `&prim` / `&mut prim` (including a generic `&Q` instantiated to a
/// copy scalar) still dereferences an address; [`raw_scalar_borrow_spills`]
/// spills that word (`scoped_alloc` / `_rewrite_raw_malloc`).
pub(in crate::front::mir) fn raw_scalar_address_value_type(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<ValueType> {
    if tyref_is_raw_pointer(ty, llbc) {
        tyref_scalar_pointee_value_type(ty, llbc)
    } else {
        None
    }
}

/// `ty` is one `&` / `&mut` of a primitive. A raw pointer is not a borrow.
pub(in crate::front::mir) fn tyref_is_ref_of_primitive(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_raw_pointer(ty, llbc) {
        return false;
    }
    tyref_peel_one_ref_node(ty, llbc).is_some_and(|pointee| json_ty_is_copy_scalar(pointee, llbc))
}

/// `ty` is one `*const` / `*mut` of a primitive. A reference is not a raw pointer.
pub(in crate::front::mir) fn tyref_is_raw_ptr_of_primitive(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_peel_one_raw_ptr_node(ty, llbc)
        .is_some_and(|pointee| json_ty_is_copy_scalar(pointee, llbc))
}

/// Kind `'r'`: `lltype.GCREF` / `Ptr(GcStruct)` (`history.py` `getkind`).
/// `GcRef` is detected by the type decl's own name, without peeling
/// `repr(transparent)` to `usize`. A raw pointer to a primitive or an
/// `&T` can hold a `rffi.scoped_alloc` / `lltype.malloc(flavor='raw')`
/// address and is not this kind.
pub(in crate::front::mir) fn tyref_is_gc_reference(
    ty: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    if output_type_is_ref(ty, llbc) {
        return false;
    }
    if tyref_is_raw_ptr_of_primitive(ty, llbc) {
        return false;
    }
    if tyref_decl_names_gcref(ty, llbc) {
        return true;
    }
    if !tyref_is_raw_pointer(ty, llbc) {
        return false;
    }
    if raw_scalar_address_value_type(ty, llbc).is_some() {
        return false;
    }
    let inputs = value_type_inputs(llbc);
    matches!(
        tyref_to_value_type_with(
            ty,
            llbc,
            no_tombstoned_leaves(),
            &inputs.gc_struct_ids,
            &inputs.raw_alloc_flavor_structs,
            struct_fields,
        ),
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder
    )
}

pub(in crate::front::mir) fn tyref_decl_names_gcref(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    let path = td.item_meta.name_path_str();
    let leaf = path.rsplit("::").next().unwrap_or(path);
    crate::annotator::bookkeeper::is_gcref_type_spelling(leaf)
        || crate::annotator::bookkeeper::is_gcref_type_spelling(&path)
        || leaf.eq_ignore_ascii_case("GcRef")
}

pub(in crate::front::mir) fn ref_kind_is_mut(ty: &TyRef, llbc: &Llbc) -> bool {
    pointer_kind_is_mut(ty, llbc, "Ref", 2)
}

pub(in crate::front::mir) fn raw_ptr_kind_is_mut(ty: &TyRef, llbc: &Llbc) -> bool {
    pointer_kind_is_mut(ty, llbc, "RawPtr", 1)
}

pub(in crate::front::mir) fn pointer_kind_is_mut(
    ty: &TyRef,
    llbc: &Llbc,
    key: &str,
    kind_index: usize,
) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(|node| node.as_object()?.get(key)?.as_array()?.get(kind_index))
        .is_some_and(borrow_kind_is_exclusive)
}

pub(in crate::front::mir) fn collect_fn_stubs_from_llbc_if(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    include: impl Fn(&FunDecl) -> bool,
    admit_option_raw_adt_ptr: bool,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Vec<crate::translator::rtyper::cutover::ResidualStubSpec> {
    use crate::flowspace::argument::Signature;
    let mut out = Vec::new();
    for fd in llbc.iter_local_fns() {
        if !include(fd) {
            continue;
        }
        // Global initializers are synthetic, not user-callable fns; the
        // MIR-driver lowering loop skips them too.
        if fd.is_global_initializer().is_some() {
            continue;
        }
        // `&bool` / `&()` stay out. A reference to a declared-Raw ADT is
        // the same address as `*mut` (`lltype.Ptr` of a raw struct), so
        // it takes the `raw:<owner>` token instead of being skipped.
        if output_type_is_ref(&fd.signature.output, llbc)
            && raw_address_owner_root(
                &fd.signature.output,
                llbc,
                no_tombstoned_leaves(),
                gc_struct_ids,
                raw_alloc_flavor_structs,
            )
            .is_none()
        {
            continue;
        }
        // `"()"` is a declared unit (`residual_return_shell` → `s_None`).
        // `None` is unknown; `residual_return_shell` declines it.
        // A bodyless extern then takes FUNC.RESULT as the LLBC fn
        // signature lltype (`rffi.py` `llexternal` `ext_type.RESULT` /
        // `extfunc.py` `register_external` `annotation(result)`).
        // A token the shell declines keeps the original Skip.
        // `rffi.py llexternal`'s C pointer result is a raw address, even
        // when the C char type is u8. Rust's erased managed-byte-pointer
        // convention belongs to Rust bodies, not foreign declarations;
        // agree with tyref_to_external_lltype's Address / getkind('int').
        let token = if fd.is_extern() && tyref_is_raw_pointer(&fd.signature.output, llbc) {
            Some("i64".to_string())
        } else {
            dont_look_inside_return_token(
                &fd.signature.output,
                llbc,
                error_carrier,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            )
        };
        let class_root = dont_look_inside_return_class_root(
            &fd.signature.output,
            llbc,
            error_carrier,
            no_tombstoned_leaves(),
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
        let result_lltype = if token.is_none() {
            let lltype = tyref_to_external_lltype(&fd.signature.output, llbc, struct_fields);
            if crate::translator::rtyper::cutover::default_someshell_for_lltype(&lltype).is_none() {
                continue;
            }
            Some(lltype)
        } else if crate::translator::rtyper::cutover::residual_return_shell(token.as_deref())
            .is_none()
        {
            continue;
        } else {
            None
        };
        // The `ref` token collapses every non-`*mut PyObject` ADT onto one
        // GC-reference word, so on its own it would also admit a by-value
        // aggregate — `w_tuple_items_copy_as_vec` returns
        // `Vec<PyObjectRef>`, three words returned through `sret`. The
        // residual-call ABI has only a one-word return and no `sret` path,
        // so a multiword return cannot be published at all. Admit `ref` only
        // for returns that genuinely are one word.
        //
        // Policy-opaque `Option<*mut NominalADT>` is one word at the
        // residual boundary: `#[dont_look_inside]`'s `extern "C"` trampoline
        // (`helper_return_to_i64` `nullable_pointer_option`) converts
        // `Some(p)` to `p` and `None` to null, matching `Optional[W_Root]`.
        // The original Rust return is two words; unsafe-fn stubs call that
        // original and keep the decline (`admit_option_raw_adt_ptr = false`).
        let single_word_ref =
            ref_return_is_single_word(&tyref_to_ast_string(&fd.signature.output, llbc))
                || option_shared_ref_return_is_one_word(&fd.signature.output, llbc, error_carrier)
                || (admit_option_raw_adt_ptr
                    && option_raw_adt_ptr_return_is_one_word(
                        &fd.signature.output,
                        llbc,
                        error_carrier,
                    ));
        if matches!(
            token.as_deref(),
            Some("ref" | crate::translator::rtyper::cutover::STR_RETURN_TYPE)
        ) && !single_word_ref
        {
            continue;
        }
        // FunDecl identity is the CallRegistry / GraphStore key
        // (`bookkeeper.py Bookkeeper.getdesc`). Display spellings
        // (`name_path()`, harvest `spec_segments`, Type-split owner)
        // are aliases of that same entry. `name_path()` is the
        // `CallKind::Fun(Regular)` spelling.  When
        // `Lowering::impl_method_owner` declines `CallTarget::Method`
        // (raw-storage ADT, associated fn, field-name collision),
        // `unspecialized_fun_segments` emits the Type-split
        // `impl_method_owner_for_fundecl` path instead
        // (`executioncontext::ExecutionContext::settrace`).  Three-plus-
        // segment keys cannot leaf-match, so a stub keyed only on
        // `name_path` (`…::<Impl>::settrace`) misses that callsite.
        // `ExecutionContext.settrace` is `@jit.dont_look_inside`; emit both
        // so the FunctionPath the declined-Method arm emits resolves.
        let identity = registered_path_for_fun_decl(llbc, fd);
        let harvest = harvest_path_for_fun_decl(llbc, fd);
        let name_path: Vec<String> = fd
            .item_meta
            .name_path_str()
            .split("::")
            .map(String::from)
            .collect();
        let mut keys = Vec::new();
        let mut push_key = |segs: Vec<String>| {
            if keys.iter().all(|k| k != &segs) {
                keys.push(segs);
            }
        };
        push_key(identity.segments.clone());
        push_key(harvest.segments.clone());
        // `name_path()` drops `Instantiated` (`template_name`). Two
        // substitutions of one bodyless generic would alias that
        // template spelling onto two FunctionDescs
        // (`Bookkeeper.getdesc`). A Charon instance already occupies
        // `registered_leaf` / `spec_leaf`.
        if instance_leaf(llbc, fd).is_none() {
            push_key(name_path);
        }
        if let Some((owner_qualified, _)) = impl_method_owner_for_fundecl(llbc, fd) {
            let mut type_split: Vec<String> =
                owner_qualified.split("::").map(String::from).collect();
            type_split.push(registered_leaf(llbc, fd));
            push_key(type_split);
        }
        // Prefer the Charon body's declared parameter names
        // (`locals[1..=argc]`, the same source the regular lowering reads
        // at `local.name`); fall back to positional `arg{N}` when the body
        // is opaque or a local is unnamed.
        let locals = fd.unstructured_locals();
        let argnames: Vec<String> = (0..fd.signature.inputs.len())
            .map(|i| {
                locals
                    .as_ref()
                    .and_then(|l| l.locals.get(i + 1))
                    .and_then(|l| l.name.clone())
                    .unwrap_or_else(|| format!("arg{i}"))
            })
            .collect();
        // `rffi.py` `llexternal` `ext_type.ARGS` / `extfunc.py`
        // `register_external` `args`: declared FuncType args are the
        // FunDecl input lltypes, not a fabricated Signed-n vector.
        let arg_lltypes: Vec<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> = fd
            .signature
            .inputs
            .iter()
            .map(|ty| tyref_to_external_lltype(ty, llbc, struct_fields))
            .collect();
        for segments in keys {
            out.push((
                segments,
                Signature::new(argnames.clone(), None, None),
                token.clone(),
                result_lltype.clone(),
                class_root.clone(),
                Some((identity.clone(), harvest.clone())),
                Some(arg_lltypes.clone()),
            ));
        }
    }
    out
}

/// Identity plus display spellings of every local FunDecl.
///
/// Host-name tables that describe a FunDecl record
/// [`registered_path_for_fun_decl`] on the entry (`extfunc.py
/// register_external` `_about_ = function`). After those tables land,
/// alias each identity onto the occupant that records it
/// (`Bookkeeper.getdesc`). Type-split is a claimed spelling: unique
/// among FunDecls it aliases onto this desc; shared it aliases onto
/// neither.
pub(crate) fn collect_fun_decl_identity_aliases(
    llbc: &Llbc,
) -> Vec<crate::translator::rtyper::cutover::FunDeclIdentityAlias> {
    let mut out = Vec::new();
    for fd in llbc.iter_local_fns() {
        if fd.is_global_initializer().is_some() {
            continue;
        }
        let identity = registered_path_for_fun_decl(llbc, fd);
        let harvest = harvest_path_for_fun_decl(llbc, fd);
        let name_path: Vec<String> = fd
            .item_meta
            .name_path_str()
            .split("::")
            .map(String::from)
            .collect();
        let mut displays = Vec::new();
        let mut push = |segs: Vec<String>| {
            if segs.is_empty() || segs == identity.segments {
                return;
            }
            if displays.iter().all(|existing| existing != &segs) {
                displays.push(segs);
            }
        };
        push(harvest.segments.clone());
        push(name_path);
        // Type-split `[owner, leaf]` (`impl_method_owner_for_fundecl`) is
        // the CallTarget::Method key. Inherent and trait impls of the
        // same leaf share it (`Vec::into_iter` vs `IntoIterator::into_iter`).
        // Uniqueness over every local FunDecl, this spelling included,
        // aliases a Type-split claimed by one FunDecl onto that desc and
        // registers a shared one for neither (`Bookkeeper.getdesc`).
        // `lib.rs` may bind a unique Type-split to a different GraphKey,
        // or CallRegistry may already hold it as another FunctionDesc
        // without a GraphKey (`for_impl_method` occupant / stub).
        // `store_graph_disagrees` and `registered_occupant_is_identity`
        // refuse that occupant. Excluding the spelling hid unique Method
        // keys from `register_unsafe_fn_stubs`.
        if let Some((owner_qualified, leaf)) = impl_method_owner_for_fundecl(llbc, fd) {
            let mut type_split: Vec<String> =
                owner_qualified.split("::").map(String::from).collect();
            type_split.push(leaf);
            push(type_split);
        }
        // Crate-stripped identity-with-Ident is not a registered
        // display. `free_function_alias_paths` registers harvest
        // (`SemanticFunction.name`) and crate-*prefixed* harvest;
        // FOREIGN keys are harvest without Ident.
        // `identity.segments[1..]` would be `mutex::Mutex::<impl…>::lock`,
        // which no producer registers.
        let result_ty = tyref_to_value_type(&fd.signature.output, llbc);
        out.push((identity, harvest, displays, Some(result_ty)));
    }
    out
}

/// Collect, from the lowered MIR, `(path-segments, Signature, result
/// ValueType, FunDecl identity)` for every method whose impl-owner is a
/// **foreign opaque** ADT and whose result type can be modeled faithfully.
///
/// An opaque owner has no extracted body, so the annotator never mints a
/// `ClassDef` for it; the receiver lands as a classdef-less
/// `SomeInstance` and a `CallTarget::Method` getattr panics.  These
/// methods are the foreign helpers the interpreter's cold
/// `@jit.dont_look_inside` overflow→long arms operate on
/// (`<BigInt as Add>::add`, `…::clone`, …), so the faithful treatment is
/// the `register_external` analog: residualize the call rather than trace
/// into the foreign body.  [`Lowering::impl_method_owner`] already
/// declines the `CallTarget::Method` hint for an opaque owner (routing the
/// call through `CallTarget::FunctionPath`); this collection feeds the
/// matching registry entries so the `FunctionPath` lookup resolves instead
/// of raising "not registered in CallRegistry".
///
/// The registration key is derived through the SAME
/// [`impl_method_owner_for_fundecl`] the declined-Method
/// `call_target_segments` arm uses, so the key equals the call-site
/// lookup (`[strip_crate(owner.name_path).split("::"), leaf]` —
/// e.g. `["bigint", "BigInt", "add"]`).
///
/// **Faithful result shell — no blanket Ref.**  The result `ValueType` is
/// read from the method's LLBC output signature:
///
/// - output is a scalar literal (`i64` / `f64` / `bool`) → that
///   `ValueType` (the residual really produces an integer / float / bool);
/// - output is itself a foreign **opaque** ADT (`BigInt` → `BigInt`,
///   the `Add`/`Sub`/`Mul`/`clone` cluster) → `Ref(None)`, the
///   classdef-less `SomeInstance` shell `bigint_from` produces,
///   except a str-family result (`is_str_family_class_root`: rust-heap
///   `String`, `Wtf8Buf`, …) keeps `Ref(Some(root))` so the residual
///   annotates `SomeString` (`annotator/model.py` `SomeString`,
///   `no_nul=False`). Dropping that root minted the classdef-less Instance
///   `pairtype(SomeObject, SomeObject).union` cannot join with
///   `String::new()` (`binaryop.py`). An Opaque Vec leaf
///   (`is_list_container_spelling` / `is_list_family_spelling`) keeps
///   `Ref(Some("Vec<…>"))` so the residual is `SomeList` (`rlist.py`
///   `ListRepr`, `listdef.py` `ListDef`);
/// - output is a payload-carrying enum (`GcAllocOutcome`) →
///   `Ref(Some(root))`, the intern key a caller `match` on
///   `Allocated`/`Failed`/`NoRoute` getattr's `__discriminant` through;
/// - anything else — an `Option<i64>` (`to_i64`), a fieldless enum
///   (`sign`), a tuple, a reference, a non-opaque struct — is
///   **declined** (no entry), leaving the method at the original "not
///   registered" Skip.  Modeling an `Option<i64>` return as a bare
///   integer or as `Ref(None)` would mis-type the value and only migrate
///   the failure to a deeper wall, so those methods stay residual until
///   their result type can be modeled.
///
/// A second arm harvests **bodyless foreign associated functions**
/// (`!is_local`, no unstructured body, no `self` receiver).  `majit_gc`
/// is not an extracted crate, so Charon records
/// `GcAllocOutcome::from_hook` as Foreign/Opaque while the TypeDecl is
/// the full payload Enum — not `TypeDeclKind::Opaque`, and the first
/// argument is the hook `Option<*mut u8>`, not `self`.  The
/// registration key is still [`impl_method_owner_for_fundecl`] +
/// [`strip_crate_prefix`], matching the call-site
/// `["GcAllocOutcome", "from_hook"]`.
///
/// `Range::contains` on the extracted `Range` Struct is not harvested:
/// its Charon-included body is the graph the FunctionPath resolves to,
/// and a bodyless one leaves the unregistered FunctionPath (census
/// Skip).  A
/// result type that cannot be modeled (`allocated_or_abort`'s RawPtr) is
/// still declined by [`foreign_opaque_method_result_valuetype`].  A
/// zero-arg method on an opaque owner (`Default::default`) has no
/// `self`; it is harvested with the opaque-owner methods because
/// `opaque_nullary_impl_target` emits that path.
///
/// A bodyless trait-impl method on a Struct owner is harvested too
/// (`Iterator::next` after CHARON includes `RangeInclusive`). Including
/// the TypeDecl makes the owner a Struct, so the Opaque-owner arm no
/// longer fires, while `impl_method_owner` still declines the Method
/// hint (`!has_unstructured_body && Struct`) and the call stays a
/// FunctionPath (`Bookkeeper.getdesc`). Inherent bodyless methods on a
/// Struct (`Range::contains`) stay unharvested.
///
/// A GlobalInitializer FunDecl is not a call target (`admit_decl`).
/// `Place::Global` folds a compile-time constant from the Charon
/// initializer (`flowcontext.py` `find_global` `const(value)`); otherwise
/// the read stays the unregistered residual (`extfunc.py`
/// `register_external` requires a real function). An Opaque import of a
/// local-crate free function is the same residual when this artefact has
/// no body; `register_external` is non-overwriting, so a graph the
/// defining crate lowered still wins.
#[cfg(any(test, feature = "mir-frontend"))]
pub(crate) fn collect_foreign_opaque_method_externals(
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Vec<crate::translator::rtyper::cutover::ForeignOpaqueMethodExternal> {
    use crate::flowspace::argument::Signature;
    let mut out = Vec::new();
    for fd in llbc.iter_local_fns() {
        if fd.is_global_initializer().is_some() {
            continue;
        }
        if let Some((owner_qualified, _)) = impl_method_owner_for_fundecl(llbc, fd) {
            let Some(owner_def_id) = impl_owner_adt_def_id_for_fundecl(llbc, fd) else {
                continue;
            };
            let Some(owner_td) = llbc.type_by_id(owner_def_id) else {
                continue;
            };
            let self_receiver = first_input_is_adt_free(llbc, fd, owner_def_id);
            let opaque_owner =
                matches!(owner_td.kind, TypeDeclKind::Opaque) || owner_td.published_struct_copy;
            let opaque_method = opaque_owner && (self_receiver || fd.signature.inputs.is_empty());
            let foreign_assoc_fn =
                !fd.item_meta.is_local && !fd.has_unstructured_body() && !self_receiver;
            // Bodyless trait-impl method whose owner TypeDecl was
            // included as a Struct (`RangeInclusive::next`). Inherent
            // `Range::contains` has no trait-impl id and stays out.
            let bodyless_trait_impl_method = !fd.item_meta.is_local
                && !fd.has_unstructured_body()
                && self_receiver
                && trait_impl_id_for_fundecl(fd).is_some();
            if !opaque_method && !foreign_assoc_fn && !bodyless_trait_impl_method {
                continue;
            }
            let Some(result_ty) =
                foreign_opaque_method_result_valuetype(&fd.signature.output, llbc, struct_fields)
            else {
                continue;
            };
            let signature = Signature::new(fundecl_stub_argnames(fd), None, None);
            // `registered_leaf` is `spec_leaf` when Charon instantiated
            // this FunDecl (`FunctionDesc.cachedgraph`). A bodyless
            // generic is one `register_external` per substitution
            // (`extfunc.py`), not one HostObject for every Instantiated
            // copy of the template leaf.
            let leaf = registered_leaf(llbc, fd);
            let mut segments: Vec<String> =
                owner_qualified.split("::").map(str::to_string).collect();
            segments.push(leaf.clone());
            // A callsite names the method `owner::leaf`
            // (`CallControl.guess_call_kind`); `opaque_nullary_impl_target`
            // names it by its identity-qualified path. Both spellings
            // register the one callable (`extfunc.py` `register_external`),
            // as `free_function_alias_paths` does for a free function.
            let fun_decl_identity = registered_path_for_fun_decl(llbc, fd);
            let harvest = spec_segments(llbc, fd, &leaf);
            if harvest != segments {
                out.push((
                    harvest,
                    signature.clone(),
                    result_ty.clone(),
                    fun_decl_identity.clone(),
                ));
            }
            out.push((segments, signature, result_ty, fun_decl_identity));
            continue;
        }
        if let Some(row) = local_crate_opaque_import_external(llbc, fd, struct_fields) {
            out.push(row);
        }
    }
    out
}

#[cfg(any(test, feature = "mir-frontend"))]
pub(in crate::front::mir) fn fundecl_stub_argnames(fd: &FunDecl) -> Vec<String> {
    let locals = fd.unstructured_locals();
    (0..fd.signature.inputs.len())
        .map(|i| {
            locals
                .as_ref()
                .and_then(|l| l.locals.get(i + 1))
                .and_then(|l| l.name.clone())
                .unwrap_or_else(|| format!("arg{i}"))
        })
        .collect()
}

/// Opaque import of a free function defined in another extracted crate.
/// The callsite keeps the crate-qualified spelling
/// (`CallControl.guess_call_kind`); a graph the defining crate lowered
/// still wins at register time (`extfunc.py` `register_external`).
#[cfg(any(test, feature = "mir-frontend"))]
pub(in crate::front::mir) fn local_crate_opaque_import_external(
    llbc: &Llbc,
    fd: &FunDecl,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<crate::translator::rtyper::cutover::ForeignOpaqueMethodExternal> {
    use crate::flowspace::argument::Signature;
    if fd.has_unstructured_body() || fd.item_meta.is_local {
        return None;
    }
    let Some(NameSeg::Ident { ident: (root, _) }) = fd.item_meta.name.first() else {
        return None;
    };
    if !crate::local_crates::is_local_crate_root(root) {
        return None;
    }
    let result_ty =
        foreign_opaque_method_result_valuetype(&fd.signature.output, llbc, struct_fields)?;
    let segments: Vec<String> = fd
        .item_meta
        .name_path_str()
        .split("::")
        .map(str::to_string)
        .collect();
    Some((
        segments,
        Signature::new(fundecl_stub_argnames(fd), None, None),
        result_ty,
        registered_path_for_fun_decl(llbc, fd),
    ))
}

/// Resolve the impl-owner ADT `def_id` of an impl-block method `fd`
/// directly from its `<Impl>` NameSeg, the free-function twin of
/// [`Lowering::resolve_impl_owner_adt_def_id`] over the `<Impl>` segment.
pub(in crate::front::mir) fn impl_owner_adt_def_id_for_fundecl(
    llbc: &Llbc,
    fd: &FunDecl,
) -> Option<u64> {
    let segs = &fd.item_meta.name;
    let last_idx = segs
        .iter()
        .rposition(|s| matches!(s, NameSeg::Ident { .. }))?;
    if last_idx == 0 {
        return None;
    }
    let impl_seg = &segs[last_idx - 1];
    if !impl_seg.is_impl() {
        return None;
    }
    resolve_impl_owner_adt_def_id_free(llbc, impl_seg)
}

/// Free-function twin of [`Lowering::first_input_is_adt`]: true when the
/// method's first input (`self`, possibly behind `&`/`&mut`/`*`) is the
/// owner ADT.
#[cfg(any(test, feature = "mir-frontend"))]
pub(in crate::front::mir) fn first_input_is_adt_free(
    llbc: &Llbc,
    fd: &FunDecl,
    adt_def_id: u64,
) -> bool {
    fd.signature
        .inputs
        .first()
        .and_then(|t| tyref_node(t, llbc))
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(adt_node_def_id)
        .is_some_and(|id| same_nominal_adt(llbc, id, adt_def_id))
}

/// Faithful result `ValueType` for a residualized foreign-opaque method,
/// or `None` to decline (see [`collect_foreign_opaque_method_externals`]).
/// A scalar literal output keeps its `ValueType`; `()` is `Void`
/// (`history.py` `getkind`, `Vec::set_len` / `Vec::resize`); an
/// opaque-ADT output projects to `Ref(None)` except a str-family result
/// (`is_str_family_class_root`) or a layout-present std cell
/// (`tyref_std_cell_class_root`) which keep `Ref(Some(root))`; a
/// payload-carrying enum keeps `Ref(Some(root))` when
/// `tyref_to_value_type` painted a class root (`unaryop.py`
/// `SomeInstance.getattr` needs `self.classdef`). A pointer-niche
/// `Option<&T>` of a GC / str-family pointee keeps the Option spelling
/// ([`tyref_niche_option_gc_payload_spelling`]) so intern noneifies
/// (`Bookkeeper::niche_option_gc_payload_annotation`). A payload enum
/// with no class root is declined. A fieldless enum, tuple, reference,
/// or non-opaque struct is declined.
pub(in crate::front::mir) fn foreign_opaque_method_result_valuetype(
    output: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ValueType> {
    // A reference return (`&T`) is not the owned residual result the
    // stub models; decline.
    if output_type_is_ref(output, llbc) {
        return None;
    }
    let inputs = value_type_inputs(llbc);
    match tyref_to_value_type_with(
        output,
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    ) {
        // Scalar literal results are produced directly by the residual.
        vt @ (ValueType::Int | ValueType::Unsigned | ValueType::Float | ValueType::Bool) => {
            Some(vt)
        }
        // `()` is `lltype.Void`. FOREIGN_STDLIB already residualizes
        // `Vec::set_len` this way; an Opaque-owner `Vec::resize` is the
        // same `extfunc.py` `register_external(..., None)` shell.
        ValueType::Void => Some(ValueType::Void),
        // A `Ref` projection covers every non-scalar ADT shape (`BigInt`,
        // `Option<i64>`, tuples, payload enums, …).  Accept it when:
        //
        // - the result ADT is itself a foreign opaque type (the
        //   `BigInt`-returning arithmetic cluster) → classdef-less
        //   `SomeInstance`, the shell `bigint_from` produces, except a
        //   str-family result (`is_str_family_class_root`: rust-heap
        //   `String`, …) or a layout-present std cell
        //   (`tyref_std_cell_class_root`) keeps the class root so
        //   `foreign_opaque_method_return_shell` seeds `SomeString`
        //   (`no_nul=False`) / `declared_return_annotation` intern's
        //   `SomeInstance(classdef)` (`signature.py` `annotationoftype`).
        //   Dropping it to `Ref(None)` minted the classdef-less Instance
        //   `pairtype(SomeObject, SomeObject).union` cannot join with
        //   `String::new()` (`binaryop.py`). An Opaque Vec leaf keeps
        //   the uninterned spelling so the shell projects SomeList
        //   (`rlist.py` `ListRepr`);
        // - the result is a payload-carrying enum (`GcAllocOutcome`)
        //   whose class root `tyref_to_value_type` already painted →
        //   keep `Ref(Some(root))` so registration intern's the
        //   enum-base ClassDef a caller `match` getattr's.
        //
        // A non-opaque struct / tagged `Option<i64>` / fieldless enum
        // would be mis-typed as an opaque GcRef, so decline it. A
        // pointer-niche `Option<&T>` of a GC instance / str-family
        // pointee is the nullable payload word (`annotator/model.py`
        // `SomeObject.noneify`); keep that Option spelling so intern
        // noneifies (`Bookkeeper::niche_option_gc_payload_annotation`).
        // [`tyref_niche_option_gc_payload_spelling`] is the collection
        // side of that intern predicate; a scalar pointee such as
        // `Option<&mut i64>` falls through.
        ValueType::Ref(root) => {
            if tyref_is_niche_option(output, llbc) {
                let inputs = value_type_inputs(llbc);
                if let Some(opt_root) = tyref_niche_option_gc_payload_spelling(
                    output,
                    llbc,
                    &inputs.gc_struct_ids,
                    &inputs.raw_alloc_flavor_structs,
                ) {
                    return Some(ValueType::Ref(Some(opt_root)));
                }
            }
            let def_id = output_adt_def_id_free(output, llbc)?;
            let td = llbc.type_by_id(def_id)?;
            let str_family_root = root
                .as_ref()
                .filter(|r| is_str_family_class_root(r))
                .cloned()
                .or_else(|| {
                    tyref_is_rust_heap_string(output, llbc).then(|| {
                        class_identity_spelling(
                            td.item_meta.name_path_str(),
                            no_tombstoned_leaves(),
                        )
                    })
                });
            // Layout-present std cell: keep the class `tyref_to_value_type_with`
            // already painted (`tyref_std_cell_class_root` /
            // `bookkeeper.py` `getuniqueclassdef`). Opaque /
            // `published_struct_copy` would otherwise substitute
            // `str_family_root` (`signature.py` `annotationoftype`).
            let cell_class =
                tyref_std_cell_class_root(output, llbc, no_tombstoned_leaves(), struct_fields);
            let keep_cell_class = cell_class.is_some() && cell_class == root;
            let opaque_root = if keep_cell_class {
                root.clone()
            } else {
                str_family_root
            };
            match &td.kind {
                TypeDeclKind::Opaque => {
                    // rlist.py ListRepr / listdef.py ListDef: an Opaque Vec
                    // residual is a list, not an opaque GcRef. Keep the
                    // uninterned leaf so `foreign_opaque_method_return_shell`
                    // / `declared_return_annotation` project SomeList.
                    let ast = tyref_to_ast_string(output, llbc);
                    if majit_ir::descr::is_list_container_spelling(&ast)
                        || crate::front::semantic::is_list_family_spelling(&ast)
                    {
                        Some(ValueType::Ref(Some(ast)))
                    } else {
                        // `exact_layout_ids` is filled from Charon's
                        // harvest layout. A layout-bearing Opaque residual
                        // intern's the record class root; an Opaque without
                        // that layout stays classdef-less.
                        let target = std::env::var("TARGET").unwrap_or_default();
                        let record_root = if harvest_layout_for_target(td, llbc, &target).is_some()
                        {
                            let inputs = value_type_inputs(llbc);
                            tyref_record_class_root_with(
                                output,
                                llbc,
                                no_tombstoned_leaves(),
                                &inputs.gc_struct_ids,
                            )
                        } else {
                            None
                        };
                        Some(ValueType::Ref(opaque_root.or(record_root)))
                    }
                }
                TypeDeclKind::Enum(_) if !type_decl_is_fieldless_enum(td, llbc) => {
                    root.map(|r| ValueType::Ref(Some(r)))
                }
                _ if td.published_struct_copy => Some(ValueType::Ref(opaque_root)),
                // `core::cell::Cell<T>` intern is the cell class
                // (`cell::Cell<isize>`), a nestedscope slot
                // (`CellFamily.ever_mutated`). A Struct artefact still
                // residualizes `Cell::new` as that instance.
                _ if tyref_is_std_cell(output, llbc) => Some(ValueType::Ref(root)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Free-function twin of [`Lowering::tyref_adt_def_id`]: resolve a
/// `TyRef`'s ADT `def_id`, following the dedup index for a `Dedup` shape.
pub(in crate::front::mir) fn output_adt_def_id_free(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => inline_adt_def_id(v),
        TyRef::Dedup { id } => llbc.dedup_to_adt_def_id(*id),
    }
}

/// Free-function version of [`Lowering::resolve_impl_owner_adt_def_id`].
pub(in crate::front::mir) fn impl_payload_self_ty<'a>(
    llbc: &'a Llbc,
    impl_seg: &'a NameSeg,
) -> Option<&'a serde_json::Value> {
    if let Some(skip_binder) = impl_seg.impl_ty_skip_binder() {
        return Some(skip_binder);
    }
    if let Some(trait_impl_id) = impl_seg.impl_trait_id() {
        let ti = llbc.trait_impls_raw().get(trait_impl_id as usize)?;
        return ti
            .as_object()?
            .get("impl_trait")?
            .as_object()?
            .get("generics")?
            .as_object()?
            .get("types")?
            .as_array()?
            .first();
    }
    None
}

pub(in crate::front::mir) fn resolve_impl_owner_adt_def_id_free(
    llbc: &Llbc,
    impl_seg: &NameSeg,
) -> Option<u64> {
    resolve_tyexpr_to_adt_def_id_free(llbc, impl_payload_self_ty(llbc, impl_seg)?)
}

/// When `fd` is a trait-impl method (i.e. its NameSeg's penultimate
/// segment is an `Impl` with a `{"Trait": <trait_impl_id>}` payload),
/// return the implemented trait's leaf identifier.  Returns `None`
/// for free functions, inherent impl methods, and trait default
/// bodies (those carry the trait name directly in `name_path()`'s
/// penultimate segment, so the caller can read it through
/// [`trait_method_owner`] without a `trait_impls` indirection).
///
/// Used by `build_semantic_program_from_llbc` to populate
/// `SemanticFunction.trait_root` (leaf) and `trait_qualified` (this
/// fn's return value, the full `name_path()`) so the canonical
/// registration loop can call `CallControl::register_trait_method`
/// instead of routing through `extract_trait_impls`, and so the
/// unique-impl map can key on trait identity rather than a bare leaf
/// (two distinct traits may share a final segment).
pub(in crate::front::mir) fn trait_impl_trait_path_for_fundecl(
    llbc: &Llbc,
    fd: &FunDecl,
) -> Option<String> {
    let segs = &fd.item_meta.name;
    let last_idx = segs
        .iter()
        .rposition(|s| matches!(s, NameSeg::Ident { .. }))?;
    if last_idx == 0 {
        return None;
    }
    let trait_impl_id = segs[last_idx - 1].impl_trait_id()?;
    let trait_impls = llbc.trait_impls_raw();
    let ti = trait_impls.get(trait_impl_id as usize)?;
    // `impl_trait` is a TraitDeclRef `{"id": <trait_decl_id>,
    // "generics": {...}}` — same shape `resolve_impl_owner_adt_def_id`
    // reads `generics.types[0]` from.
    let trait_id = ti
        .as_object()?
        .get("impl_trait")?
        .as_object()?
        .get("id")?
        .as_u64()?;
    let td = llbc.trait_by_id(trait_id)?;
    let trait_path = td.item_meta.name_path();
    if trait_path.is_empty() {
        return None;
    }
    // Charon's `is_local` is per extracted crate. `DictStrategy` is local
    // in `pyre-object.ullbc` and external in `pyre-interpreter.ullbc`, but
    // `MapDictStrategy` / `ClassDictStrategySlot` still belong to that
    // trait's PBC family (`CallControl.graphs_from` / `row_of_graphs`).
    // Std/core traits stay peeled: their crate is not a loaded LLBC root.
    let trait_crate = trait_path.split("::").next().unwrap_or("");
    if !td.item_meta.is_local && !crate::local_crates::is_crate_alias_root(trait_crate) {
        return None;
    }
    Some(trait_path)
}

/// Trait path and trait-method leaf of an impl-owned FunDecl, resolved
/// through the impl's `impl_trait` ref and that trait's method table.
/// Core/std traits are included (`Hasher::write_i64`, `Hash::hash`).
pub(in crate::front::mir) fn fun_decl_impl_trait_method(
    llbc: &Llbc,
    fd: &FunDecl,
) -> Option<(String, String)> {
    let impl_id = trait_impl_id_for_fundecl(fd)?;
    let trait_id = llbc
        .trait_impl_by_id(impl_id)?
        .get("impl_trait")?
        .get("id")?
        .as_u64()?;
    let trait_path = llbc.trait_by_id(trait_id)?.item_meta.name_path();
    if trait_path.is_empty() {
        return None;
    }
    let methods = llbc.trait_impl_methods_of_def(impl_id)?;
    for method in methods.iter().flatten() {
        if method.fn_id != Some(fd.def_id) {
            continue;
        }
        let idx = method.method_idx?;
        let name = llbc.trait_method_name(trait_id, idx)?;
        return Some((trait_path, name.to_string()));
    }
    None
}

/// Unit-return function whose unique `&mut` one-integer-tuple-struct
/// argument is in-out of that integer word (`rint.py` `IntegerRepr` has
/// no field). The callee returns the updated word; every caller rebinds.
/// A non-unit return or several `&mut` formals cannot copy every update
/// through one CFG return (`rptr.py` `PtrRepr.rtype_setattr` is
/// independent of the return type); a store through those formals is
/// `LowerError` so the graph declines.
pub(in crate::front::mir) fn mut_integer_newtype_inout_local(
    llbc: &Llbc,
    fd: &FunDecl,
    locals: &majit_charon_reader::ullbc::Locals,
) -> Option<usize> {
    let output = locals
        .locals
        .first()
        .map(|local| &local.ty)
        .unwrap_or(&fd.signature.output);
    if !is_unit_type(output, llbc) && !is_unit_type(&fd.signature.output, llbc) {
        return None;
    }
    unique_mut_integer_newtype_arg_local(llbc, locals)
}

/// Unit-return unique `&mut` IntegerRepr argument from the body's locals
/// (`rint.py` `IntegerRepr`). Used when the FunDecl is not at hand
/// (`extra_live` of the in-out formal so Return sees the rebound word).
pub(in crate::front::mir) fn locals_mut_integer_newtype_inout_local(
    llbc: &Llbc,
    locals: &majit_charon_reader::ullbc::Locals,
) -> Option<usize> {
    let output = locals.locals.first().map(|local| &local.ty)?;
    if !is_unit_type(output, llbc) {
        return None;
    }
    unique_mut_integer_newtype_arg_local(llbc, locals)
}

fn unique_mut_integer_newtype_arg_local(
    llbc: &Llbc,
    locals: &majit_charon_reader::ullbc::Locals,
) -> Option<usize> {
    let n = locals.arg_count as usize;
    let mut found = None;
    for i in 1..=n {
        let Some(local) = locals.locals.get(i) else {
            continue;
        };
        if tyref_is_borrowed_mut_integer_newtype(&local.ty, llbc) {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

/// Payload index of a by-value one-integer tuple struct.
/// A leading ZST (`PhantomData`) is not the word. Named fields are not
/// a newtype wrap (`RangeFrom.start`). A published copy of a
/// non-transparent IntegerRepr hasher still has that field
/// (`apply_published_structs`); `unique_nonzst_field` refuses those
/// copies for GC unique-field collapse and is not this index.
pub(in crate::front::mir) fn integer_newtype_payload_index(
    decl: &TypeDecl,
    llbc: &Llbc,
) -> Option<usize> {
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    if !type_decl_is_by_value_integer_newtype(decl, llbc) {
        return None;
    }
    unique_positional_nonzst_field_index(fields, llbc)
}

/// Call-site index of the unique `&mut` one-integer-tuple-struct
/// argument. Several such arguments, or none, decline so a caller does
/// not guess which word is in-out. `None` slots keep their original
/// positions (`enumerate` then skip); dropping them first would shift
/// the index onto the caller's argument vector.
pub(in crate::front::mir) fn unique_mut_integer_newtype_arg_index(
    llbc: &Llbc,
    tys: &[Option<TyRef>],
) -> Option<usize> {
    let mut found = None;
    for (i, ty) in tys.iter().enumerate() {
        let Some(ty) = ty else {
            continue;
        };
        if tyref_is_borrowed_mut_integer_newtype(ty, llbc) {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

/// Call-site index from callee formals (`Hash::hash` types `write_i64` as
/// `&mut H`; the FunDecl after look-inside is `&mut ObjectKeyHasher`).
pub(in crate::front::mir) fn unique_mut_integer_newtype_arg_index_from_inputs<'a>(
    llbc: &Llbc,
    tys: impl IntoIterator<Item = &'a TyRef>,
) -> Option<usize> {
    let mut found = None;
    for (i, ty) in tys.into_iter().enumerate() {
        if tyref_is_borrowed_mut_integer_newtype(ty, llbc) {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

pub(in crate::front::mir) fn integer_repr_hash_hash_inout(
    llbc: &Llbc,
    fd: &FunDecl,
    locals: &majit_charon_reader::ullbc::Locals,
) -> bool {
    mut_integer_newtype_inout_local(llbc, fd, locals).is_some()
}

pub(in crate::front::mir) fn sig_mut_integer_newtype_inout(
    llbc: &Llbc,
    output: &TyRef,
    inputs: &[TyRef],
) -> bool {
    is_unit_type(output, llbc)
        && inputs
            .iter()
            .filter(|ty| tyref_is_borrowed_mut_integer_newtype(ty, llbc))
            .count()
            == 1
}

pub(in crate::front::mir) fn fun_decl_is_mut_integer_newtype_inout(
    llbc: &Llbc,
    fd: &FunDecl,
) -> bool {
    if let Some(locals) = fd.unstructured_locals()
        && mut_integer_newtype_inout_local(llbc, fd, &locals).is_some()
    {
        return true;
    }
    sig_mut_integer_newtype_inout(llbc, &fd.signature.output, &fd.signature.inputs)
}

/// Locals that alias a `&mut` IntegerRepr formal, following copies and
/// reborrows of that borrow (`PtrRepr.rtype_setattr` writes the
/// referenced storage).
pub(in crate::front::mir) fn mut_integer_newtype_formal_alias_flags(
    llbc: &Llbc,
    body: &Unstructured,
) -> Vec<bool> {
    let n_locals = body.locals.locals.len();
    let mut aliases = vec![false; n_locals];
    let n_args = body.locals.arg_count as usize;
    for i in 1..=n_args {
        if body
            .locals
            .locals
            .get(i)
            .is_some_and(|local| tyref_is_borrowed_mut_integer_newtype(&local.ty, llbc))
        {
            aliases[i] = true;
        }
    }
    if !aliases.iter().any(|flag| *flag) {
        return aliases;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            if bb.is_cleanup {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(i) = &dest.kind else {
                    continue;
                };
                let i = *i as usize;
                if i >= aliases.len() || aliases[i] {
                    continue;
                }
                if rvalue_copies_mut_integer_newtype_alias(rvalue, &aliases) {
                    aliases[i] = true;
                    changed = true;
                }
            }
        }
    }
    aliases
}

fn rvalue_copies_mut_integer_newtype_alias(rvalue: &Rvalue, aliases: &[bool]) -> bool {
    match rvalue {
        Rvalue::Use(op, _) => {
            operand_root_local(op).is_some_and(|root| aliases.get(root).copied().unwrap_or(false))
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_root_local(place).is_some_and(|root| aliases.get(root).copied().unwrap_or(false))
        }
        _ => false,
    }
}

fn operand_root_local(op: &Operand) -> Option<usize> {
    match op {
        Operand::Copy(p) | Operand::Move(p) => place_root_local(p),
        Operand::Const(_) => None,
    }
}

fn operand_is_borrowed_mut_integer_newtype(op: &Operand, llbc: &Llbc) -> bool {
    match op {
        Operand::Copy(p) | Operand::Move(p) => tyref_is_borrowed_mut_integer_newtype(&p.ty, llbc),
        Operand::Const(_) => false,
    }
}

fn place_stores_through_alias(place: &Place, aliases: &[bool]) -> bool {
    matches!(place.kind, PlaceKind::Projection(..))
        && place_root_local(place).is_some_and(|root| aliases.get(root).copied().unwrap_or(false))
}

/// Copy / reborrow source of each local (`Use` / `Ref` / `RawPtr` of
/// another place). The in-out copy-back follows this chain to the local
/// whose borrow was passed, not the enclosing function's formal.
pub(in crate::front::mir) fn copy_reborrow_parent_locals(
    body: &Unstructured,
) -> Vec<Option<usize>> {
    let mut parent = vec![None; body.locals.locals.len()];
    for bb in body.body() {
        if bb.is_cleanup {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(i) = &dest.kind else {
                continue;
            };
            let i = *i as usize;
            if i >= parent.len() {
                continue;
            }
            let src = match rvalue {
                Rvalue::Use(op, _) => operand_root_local(op),
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => place_root_local(place),
                _ => None,
            };
            if let Some(src) = src
                && src != i
            {
                parent[i] = Some(src);
            }
        }
    }
    parent
}

pub(in crate::front::mir) fn follow_copy_reborrow_root(
    parent: &[Option<usize>],
    mut local: usize,
) -> usize {
    let mut guard = 0usize;
    while guard < parent.len() {
        guard += 1;
        match parent.get(local).copied().flatten() {
            Some(src) if src != local => local = src,
            _ => break,
        }
    }
    local
}

fn call_func_fun_decls<'a>(llbc: &'a Llbc, func: &CallFunc) -> Vec<&'a FunDecl> {
    match func {
        CallFunc::Regular(RegularCall {
            kind: CallKind::Fun(FunId::Regular { id }),
            ..
        }) => llbc.fn_by_id(*id).into_iter().collect(),
        CallFunc::Regular(RegularCall {
            kind: CallKind::Trait(v),
            ..
        }) => crate::front::clause_spec::trait_impl_method(v, llbc)
            .and_then(|(id, _)| llbc.fn_by_id(id))
            .into_iter()
            .collect(),
        _ => Vec::new(),
    }
}

/// True when `fd` stores through a `&mut` IntegerRepr formal, or passes
/// that borrow to a callee that may write. No body is a possible write
/// (`rptr.py` `PtrRepr.rtype_setattr`).
pub(in crate::front::mir) fn fun_decl_writes_mut_integer_newtype_formals(
    llbc: &Llbc,
    fd: &FunDecl,
) -> bool {
    fun_decl_writes_mut_integer_newtype_formals_visiting(llbc, fd, &mut Vec::new())
}

fn fun_decl_writes_mut_integer_newtype_formals_visiting(
    llbc: &Llbc,
    fd: &FunDecl,
    visiting: &mut Vec<u64>,
) -> bool {
    if visiting.contains(&fd.def_id) {
        return true;
    }
    let Some(body) = fd.unstructured_shared() else {
        return true;
    };
    visiting.push(fd.def_id);
    let writes = body_writes_mut_integer_newtype_formals(llbc, &body, visiting);
    visiting.pop();
    writes
}

fn body_writes_mut_integer_newtype_formals(
    llbc: &Llbc,
    body: &Unstructured,
    visiting: &mut Vec<u64>,
) -> bool {
    let aliases = mut_integer_newtype_formal_alias_flags(llbc, body);
    if !aliases.iter().any(|flag| *flag) {
        return false;
    }
    for bb in body.body() {
        if bb.is_cleanup {
            continue;
        }
        for stmt in &bb.statements {
            if let Ok(StmtKind::Assign(dest, _)) = stmt.stmt_kind_ref()
                && place_stores_through_alias(dest, &aliases)
            {
                return true;
            }
        }
        let Ok(term) = bb.term_ref(llbc) else {
            continue;
        };
        match term {
            TermKind::Call { call, .. } => {
                if place_stores_through_alias(&call.dest, &aliases) {
                    return true;
                }
                if call_passes_mut_integer_newtype_alias_to_writer(llbc, call, &aliases, visiting) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn call_passes_mut_integer_newtype_alias_to_writer(
    llbc: &Llbc,
    call: &majit_charon_reader::ullbc::CallPayload,
    aliases: &[bool],
    visiting: &mut Vec<u64>,
) -> bool {
    let mut passed = false;
    for op in &call.args {
        if !operand_is_borrowed_mut_integer_newtype(op, llbc) {
            continue;
        }
        let Some(root) = operand_root_local(op) else {
            continue;
        };
        if !aliases.get(root).copied().unwrap_or(false) {
            continue;
        }
        passed = true;
        break;
    }
    if !passed {
        return false;
    }
    let callees = call_func_fun_decls(llbc, &call.func);
    if callees.is_empty() {
        return true;
    }
    callees.iter().any(|fd| {
        fun_decl_is_mut_integer_newtype_inout(llbc, fd)
            || fun_decl_writes_mut_integer_newtype_formals_visiting(llbc, fd, visiting)
    })
}

/// Return the concrete Charon trait-impl id carried by an impl-owned
/// function's penultimate name segment. Inherent impls and free functions do
/// not carry this identity.
pub(in crate::front::mir) fn trait_impl_id_for_fundecl(fd: &FunDecl) -> Option<u64> {
    let last_idx = fd
        .item_meta
        .name
        .iter()
        .rposition(|segment| matches!(segment, NameSeg::Ident { .. }))?;
    fd.item_meta
        .name
        .get(last_idx.checked_sub(1)?)?
        .impl_trait_id()
}

/// A local trait-impl method whose first parameter is a ZST `&self`.
///
/// rustc still passes that `&self` in a pointer register (`ResidualSlot`
/// for `&T`). RPython method `indirect_call` always has self. Keep the
/// word as `Ref` on graphs reached as `indirectcalltargets` so the
/// recorded/executed call matches rustc's `(&self, ...)` arity and the
/// family's FUNC type. rustc mixes ZST unit-struct impls
/// (`KwargsDictStrategy`) with GC `ModuleDictStrategy`; upstream types
/// every `DictStrategy` `self` as a GC instance
/// (`class DictStrategy(object)`), so `history.getkind` of that Ptr is
/// `'ref'`. One `indirect_call` has one FUNC type
/// (`CallControl.getcalldescr`). A GC strategy stays a GC root
/// (`walk_bh_regs` / `drag_out_root`). By-value ZST (`From::from`) stays
/// `Void`. Core/std impls stay peeled
/// (`trait_impl_trait_path_for_fundecl` is `None` for host traits).
pub(in crate::front::mir) fn fundecl_keeps_zst_self(
    llbc: &Llbc,
    fd: &FunDecl,
    decl_locals: Option<&majit_charon_reader::ullbc::Locals>,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    if trait_impl_trait_path_for_fundecl(llbc, fd).is_none() {
        return false;
    }
    // Reuse the declaration's locals when the caller already read them.
    // Specialization callers must use the original declaration, not its
    // substituted locals: the receiver rule is a property of the template.
    let parsed_locals;
    let locals = if let Some(locals) = decl_locals {
        locals
    } else {
        parsed_locals = fd.unstructured_locals();
        let Some(locals) = parsed_locals.as_ref() else {
            return false;
        };
        locals
    };
    let Some(local) = locals.locals.get(1) else {
        return false;
    };
    let ty = tyref_to_value_type_with(
        &local.ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    );
    matches!(ty, ValueType::Ref(None)) && tyref_is_void_zst(&local.ty, llbc)
}

/// `FnOnce::Args` (and `FnMut`/`Fn`) bound by the selected impl.
///
/// Charon stores `Args` as the trait generic after `Self`
/// (`impl_trait.generics.types[1]`), not as `types[]` associated type
/// (`Output`). Unique-impl lookup cannot pick among the many `FnOnce`
/// impls; the FunDecl's selected impl is the one `TUPLE_TYPE` sees.
/// Feed the result through [`tyref_to_value_type_with`] /
/// [`input_param_value_type`]: `()` is `Void`, `(T, ...)` keeps its shape
/// ([`tyref_shaped_tuple_root`]).
pub(in crate::front::mir) fn resolve_fn_family_args_ty(
    ty: &TyRef,
    llbc: &Llbc,
    trait_impl_id: Option<u64>,
) -> Option<TyRef> {
    let impl_id = trait_impl_id?;
    let args_ty = fn_family_impl_args_ty(llbc, impl_id)?;
    tyref_is_fn_family_args_projection(ty, llbc).then_some(args_ty)
}

fn fn_family_impl_args_ty(llbc: &Llbc, impl_id: u64) -> Option<TyRef> {
    let ti = llbc.trait_impl_by_id(impl_id)?;
    let impl_trait = ti.get("impl_trait")?;
    let trait_id = impl_trait.get("id")?.as_u64()?;
    let td = llbc.trait_by_id(trait_id)?;
    if !is_fn_family_trait_path(td.item_meta.name_path_str()) {
        return None;
    }
    let args = impl_trait
        .get("generics")?
        .get("types")?
        .as_array()?
        .get(1)?;
    serde_json::from_value(args.clone()).ok()
}

fn is_fn_family_trait_path(path: &str) -> bool {
    matches!(
        path,
        "core::ops::function::FnOnce"
            | "core::ops::function::FnMut"
            | "core::ops::function::Fn"
            | "core::ops::FnOnce"
            | "core::ops::FnMut"
            | "core::ops::Fn"
            | "std::ops::function::FnOnce"
            | "std::ops::function::FnMut"
            | "std::ops::function::Fn"
    )
}

fn tyref_is_fn_family_args_projection(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    if typevar_bound_index(node) == Some(1) || depth0_typevar_index(node) == Some(1) {
        return true;
    }
    let Some(arr) = trait_type_projection_args(node) else {
        return false;
    };
    let Some(trait_id) = traitref_decl_id(&arr[0], llbc, 0) else {
        return false;
    };
    let Some(td) = llbc.trait_by_id(trait_id) else {
        return false;
    };
    is_fn_family_trait_path(td.item_meta.name_path_str())
        && arr
            .get(1)
            .is_some_and(|assoc| assoc.as_str() == Some("Args"))
}

/// Declared-parameter ValueType, matching [`pygraph_initial_block`] /
/// [`Lowering::new`]. A ZST `&self` on an `indirectcalltarget` trait impl
/// stays `Ref`; a named empty-ADT ZST stays an instance of its empty class;
/// every other void-ZST parameter is `Void`. A nested `Ref` of a primitive
/// (`&&i64`) is the scalar, matching one-level `&i64` (`history.py` `getkind`).
pub(in crate::front::mir) fn input_param_value_type(
    ty: ValueType,
    local_ty: &TyRef,
    llbc: &Llbc,
    keep_zst_self: bool,
    is_first_param: bool,
    tombstoned_leaves: &std::collections::HashSet<String>,
) -> ValueType {
    // One-level `&mut bool` / raw `*bool` / raw `*GCREF`: the address of
    // the cell (`rffi.py` `CArrayPtr`), not the scalar pointee. `getkind`
    // of that raw Ptr is `'int'`.
    if tyref_cell_pointer_lltype(local_ty, llbc).is_some() {
        return ValueType::Int;
    }
    if matches!(ty, ValueType::Ref(None))
        && tyref_is_void_zst(local_ty, llbc)
        && !tyref_keeps_empty_class_instance(local_ty, llbc, tombstoned_leaves)
    {
        if keep_zst_self && is_first_param {
            ty
        } else {
            ValueType::Void
        }
    } else if matches!(ty, ValueType::Ref(None))
        && !tyref_is_closure_env(local_ty, llbc)
        && let Some(scalar) = tyref_scalar_pointee_value_type(local_ty, llbc)
            .or_else(|| tyref_nested_ref_to_scalar_value_type(local_ty, llbc))
    {
        scalar
    } else {
        ty
    }
}

/// The `From::from` body selected for `error_ty` into `carrier_path`.
///
/// `impl From<T> for U` stores `[U, T]` on `impl_trait.generics.types`,
/// the same order `blanket_into_devirt` reads off a `U: From<T>`
/// obligation. The call path is the one `trait_impl_identity_path`
/// registers, so `from` stays a `FunctionPath` (it is an associated
/// function; a `CallTarget::Method` would bind the argument as the
/// receiver). Zero matches and several matches both decline: raising
/// the foreign payload would skip `From::from`. Carrier matching is
/// [`same_type_spelling`] on the rendered types.
pub(in crate::front::mir) fn from_impl_conversion(
    llbc: &Llbc,
    carrier_path: &str,
    error_ty: &str,
) -> Result<crate::front::result_exc::FromResidualConversion, String> {
    use crate::front::result_exc::same_type_spelling;
    from_impl_conversions(llbc, carrier_path, error_ty, &|llbc, self_ty, arg_ty| {
        let self_rendered = charon_type_value_to_ast_string(self_ty, llbc, 0);
        let arg_rendered = charon_type_value_to_ast_string(arg_ty, llbc, 0);
        same_type_spelling(&self_rendered, carrier_path)
            && same_type_spelling(&arg_rendered, error_ty)
    })
}

/// `From::from` into an exception sum, matched by declaration identity.
///
/// Self and the argument resolve to TypeDecls. [`names_declared_type`]
/// compares those declarations with the sum and with `error_ty`. A
/// rendered leaf is not a match: `other::E` and `module::E` stay apart,
/// and a type that does not resolve to a decl does not match. Zero
/// matches and several matches both decline.
pub(in crate::front::mir) fn from_impl_conversion_declared(
    llbc: &Llbc,
    sum_identity: &str,
    sum_path: &str,
    error_ty: &str,
) -> Result<crate::front::result_exc::FromResidualConversion, String> {
    from_impl_conversions(llbc, sum_identity, error_ty, &|llbc, self_ty, arg_ty| {
        type_json_names_declaration(llbc, self_ty, sum_identity, sum_path)
            && type_json_is_named_by(llbc, arg_ty, error_ty)
    })
}

fn from_impl_conversions(
    llbc: &Llbc,
    target: &str,
    error_ty: &str,
    matches_impl: &dyn Fn(&Llbc, &serde_json::Value, &serde_json::Value) -> bool,
) -> Result<crate::front::result_exc::FromResidualConversion, String> {
    let from_id = llbc
        .iter_trait_decls()
        .find(|decl| decl.item_meta.name_path_str() == "core::convert::From")
        .map(|decl| decl.def_id);
    let Some(from_id) = from_id else {
        return Err(format!(
            "core::convert::From is absent, so {error_ty} cannot convert into {target}"
        ));
    };
    let mut found = Vec::new();
    for (row_index, row) in llbc.trait_impls_raw().iter().enumerate() {
        let Some(impl_trait) = row.get("impl_trait") else {
            continue;
        };
        let Some(trait_id) = impl_trait.get("id").and_then(serde_json::Value::as_u64) else {
            continue;
        };
        if trait_id != from_id {
            continue;
        }
        let Some(types) = impl_trait
            .get("generics")
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        let (Some(self_ty), Some(arg_ty)) = (types.first(), types.get(1)) else {
            continue;
        };
        if !matches_impl(llbc, self_ty, arg_ty) {
            continue;
        }
        for method in llbc.trait_impl_methods(row_index) {
            let Some(fn_id) = method.as_ref().and_then(|method| method.fn_id) else {
                continue;
            };
            let Some(fd) = llbc.fn_by_id(fn_id) else {
                continue;
            };
            let leaf = fd.item_meta.name_path_str();
            if leaf.rsplit("::").next() != Some("from") {
                continue;
            }
            let Some((owner, method_name)) = impl_method_owner_for_fundecl(llbc, fd) else {
                continue;
            };
            let Some(impl_id) = trait_impl_id_for_fundecl(fd) else {
                continue;
            };
            let Some(identity) = crate::front::clause_spec::render_trait_impl(llbc, impl_id) else {
                continue;
            };
            let path = crate::parse::CallPath::from_segments(trait_impl_identity_path(
                &owner,
                &identity,
                &method_name,
            ));
            let pass_payload = fd.signature.inputs.first().is_some_and(|ty| {
                !tyref_is_void_zst(ty, llbc)
                    || tyref_keeps_empty_class_instance(ty, llbc, no_tombstoned_leaves())
            });
            found.push(crate::front::result_exc::FromResidualConversion {
                segments: path.segments,
                pass_payload,
            });
        }
    }
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(format!("no From impl converts {error_ty} into {target}")),
        _ => Err(format!(
            "several From impls convert {error_ty} into {target}"
        )),
    }
}

/// ADT def id of a trait-impl type argument, through the hash-cons
/// wrappers [`charon_type_value_to_ast_string`] follows. `None` when the
/// argument is not a nominal ADT.
fn adt_def_id_of_type_json(llbc: &Llbc, ty: &serde_json::Value) -> Option<u64> {
    if let Some(id) = resolve_tyexpr_to_adt_def_id_free(llbc, ty) {
        return Some(id);
    }
    let obj = ty.as_object()?;
    if let Some(arr) = obj
        .get("HashConsedValue")
        .and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return adt_def_id_of_type_json(llbc, &arr[1]);
    }
    adt_node_def_id(ty)
}

fn type_decl_identity(llbc: &Llbc, def_id: u64) -> Option<(String, String)> {
    let td = llbc.type_by_id(def_id)?;
    let path = td.item_meta.name_path();
    let identity = class_identity_spelling(&path, tombstoned_leaves_of(llbc));
    Some((identity, path))
}

/// `ty` resolves to the declaration stored as `identity` / `path`.
fn type_json_names_declaration(
    llbc: &Llbc,
    ty: &serde_json::Value,
    identity: &str,
    path: &str,
) -> bool {
    let Some(def_id) = adt_def_id_of_type_json(llbc, ty) else {
        return false;
    };
    let Some((decl_identity, decl_path)) = type_decl_identity(llbc, def_id) else {
        return false;
    };
    crate::front::result_exc::names_declared_type(&decl_identity, &decl_path, identity)
        || crate::front::result_exc::names_declared_type(&decl_identity, &decl_path, path)
}

/// `query` names the declaration `ty` resolves to.
fn type_json_is_named_by(llbc: &Llbc, ty: &serde_json::Value, query: &str) -> bool {
    let Some(def_id) = adt_def_id_of_type_json(llbc, ty) else {
        return false;
    };
    let Some((decl_identity, decl_path)) = type_decl_identity(llbc, def_id) else {
        return false;
    };
    crate::front::result_exc::names_declared_type(&decl_identity, &decl_path, query)
}

/// Detect a trait-default body — a function whose penultimate NameSeg
/// is a bare `Ident` matching a known trait leaf (no `Impl` segment).
/// Charon emits trait default impls inline in the trait's namespace,
/// so they look like `pyre_interpreter::pyopcode::LocalOpcodeHandler::
/// load_local_checked_value` with the trait leaf as the parent ident.
///
/// Returns the trait leaf so `build_semantic_program_from_llbc` can
/// populate `SemanticFunction.trait_root` and the canonical
/// registration loop (`lib.rs`) can find the body without
/// going through `extract_trait_impls`'s `<default methods of <T>>`
/// pseudo-impl-type detour.
pub(in crate::front::mir) fn trait_default_owner_for_fundecl(
    fd: &FunDecl,
    known_trait_names: &std::collections::HashSet<String>,
) -> Option<String> {
    let (parent, _leaf) = trait_method_owner(fd)?;
    if known_trait_names.contains(&parent) {
        Some(parent)
    } else {
        None
    }
}

/// Free-function version of [`Lowering::resolve_tyexpr_to_adt_def_id`].
pub(in crate::front::mir) fn resolve_tyexpr_to_adt_def_id_free(
    llbc: &Llbc,
    ty: &serde_json::Value,
) -> Option<u64> {
    let obj = ty.as_object()?;
    if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
        && let Some(body) = arr.get(1)
    {
        return adt_node_def_id(body);
    }
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return llbc.dedup_to_adt_def_id(id);
    }
    None
}

/// Empty set for paint calls outside a program lowering. Duplicate-leaf
/// tombstones belong to the lowering that computed `struct_origins`.
pub(in crate::front::mir) fn no_tombstoned_leaves() -> &'static std::collections::HashSet<String> {
    static EMPTY: std::sync::OnceLock<std::collections::HashSet<String>> =
        std::sync::OnceLock::new();
    EMPTY.get_or_init(std::collections::HashSet::new)
}

/// Empty `_immutable_fields_` table for paint calls outside a crate
/// lowering. Production dest overlays and `adt_def_is_raw_storage` read
/// the table [`CrateLoweringState`] harvested once.
pub(in crate::front::mir) fn no_immutable_fields() -> &'static ImmutableFieldsTable {
    static EMPTY: std::sync::OnceLock<ImmutableFieldsTable> = std::sync::OnceLock::new();
    EMPTY.get_or_init(ImmutableFieldsTable::new)
}

/// Empty `_alloc_flavor_ = raw` set for paint calls outside a crate
/// lowering. Production [`adt_def_is_raw_storage`] reads the program-wide
/// harvest (`rclass.py` `getgcflavor`).
#[cfg(test)]
pub(in crate::front::mir) fn no_raw_alloc_flavor() -> &'static std::collections::HashSet<String> {
    static EMPTY: std::sync::OnceLock<std::collections::HashSet<String>> =
        std::sync::OnceLock::new();
    EMPTY.get_or_init(std::collections::HashSet::new)
}

/// `_immutable_fields_` rows for `td`, keyed the same way the GC-struct
/// schema path looks them up (`harvest_immutable_fields_from_llbcs`:
/// crate-stripped path, then leaf, then the full path).
pub(in crate::front::mir) fn type_decl_immutable_fields<'a>(
    td: &TypeDecl,
    table: &'a ImmutableFieldsTable,
) -> Option<&'a Vec<(String, crate::model::ImmutableRank)>> {
    let path = td.item_meta.name_path_str();
    let stripped = strip_crate_prefix(&path);
    let leaf = path.rsplit("::").next().unwrap_or(path);
    table
        .get(&stripped)
        .or_else(|| table.get(leaf))
        .or_else(|| table.get(path))
}

/// `STRUCT._immutable_field(name)` (`jtransform.py` `rewrite_op_getfield`):
/// any rank, including quasi, makes a raw GC-field read `_pure`.
pub(in crate::front::mir) fn field_declared_immutable(
    td: &TypeDecl,
    field_name: &str,
    table: &ImmutableFieldsTable,
) -> bool {
    type_decl_immutable_fields(td, table)
        .is_some_and(|fields| fields.iter().any(|(name, _)| name == field_name))
}

/// Harvest `_immutable_fields_` rows for a class-root spelling.
///
/// Exact owner, then the generic-args-stripped template (`rclass.py`
/// `_immutable_fields_` is a class attribute; `InstanceRepr._setup_repr`
/// is one STRUCT per class), then the harvest leaf the marker const
/// registers (`_immutable_fields_CodeObject` → `CodeObject`).
pub(in crate::front::mir) fn harvest_immutable_fields_for_owner_root<'a>(
    owner_root: &str,
    table: &'a ImmutableFieldsTable,
) -> Option<&'a Vec<(String, crate::model::ImmutableRank)>> {
    if let Some(rows) = table.get(owner_root) {
        return Some(rows);
    }
    let stripped = majit_ir::descr::strip_generic_args(owner_root);
    if stripped.as_ref() != owner_root
        && let Some(rows) = table.get(stripped.as_ref())
    {
        return Some(rows);
    }
    let leaf = stripped.rsplit("::").next().unwrap_or(stripped.as_ref());
    table.get(leaf)
}

/// Declared name of an Opaque scalar-word field, from the defining
/// crate's harvest. `__pos_N` only when that owner has no row.
pub(in crate::front::mir) fn opaque_struct_field_name(
    owner: &str,
    field_idx: usize,
    registry: &crate::front::semantic::StructFieldRegistry,
) -> String {
    registry
        .field_name_at(owner, field_idx)
        .map(str::to_string)
        .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(field_idx))
}

pub(in crate::front::mir) fn scalar_value_type(scalar: &serde_json::Value) -> Option<ValueType> {
    if let Some(atom) = scalar.as_str() {
        return match atom {
            "Bool" => Some(ValueType::Bool),
            "Char" => Some(ValueType::Int),
            _ => Some(ValueType::Ref(None)),
        };
    }
    let obj = scalar.as_object()?;
    if let Some(int) = obj.get("Integer").and_then(serde_json::Value::as_object) {
        if int.get("Signed").and_then(serde_json::Value::as_str) == Some("I128") {
            return Some(ValueType::Int128);
        }
        if int.get("Unsigned").and_then(serde_json::Value::as_str) == Some("U128") {
            return Some(ValueType::UInt128);
        }
        if int.contains_key("Unsigned") {
            return Some(ValueType::Unsigned);
        }
        if int.contains_key("Signed") {
            return Some(ValueType::Int);
        }
    }
    if let Some(f) = obj.get("Float").and_then(serde_json::Value::as_str) {
        return Some(if f == "F32" {
            ValueType::SingleFloat
        } else {
            ValueType::Float
        });
    }
    None
}

/// Pointee of exactly one pointer word: `Ref`, `RawPtr`, a thin `Box`, or
/// `core::ptr::non_null::NonNull`. A further pointer stays inside the pointee.
///
/// [`type_node_peel_aliases_subst`] substitutes a generic alias's use-site
/// arguments into the alias body. The pointee is that use site's concrete
/// `TO` (`lltype.Ptr`). [`std::borrow::Cow::Borrowed`] when no hop
/// substituted; [`std::borrow::Cow::Owned`] when one did. An arity mismatch
/// is `None`.
pub(in crate::front::mir) fn one_level_pointer_pointee<'a>(
    node: &'a serde_json::Value,
    llbc: &'a Llbc,
) -> Option<std::borrow::Cow<'a, serde_json::Value>> {
    // `type T = *mut U` is its own `TypeDecl` (`kind: Alias`). Charon
    // names the alias at use sites (`PyObjectRef`), so a transparent
    // handle field is an `Adt` of the alias until this peel. Then the
    // pointee's `gc_struct_ids` entry decides `history.getkind`.
    // A generic alias substitutes the use site into the body. The child
    // of that denoted pointer is `TO` (`lltype.Ptr`).
    peeled_alias_child(node, llbc, one_level_pointer_child)
}

/// `child` of `node` after [`type_node_peel_aliases_subst`]: borrowed from
/// `llbc` when no alias hop substituted, cloned out of the substituted
/// tree when one did. `None` on an arity mismatch or when `child` is.
fn peeled_alias_child<'a>(
    node: &'a serde_json::Value,
    llbc: &'a Llbc,
    child: for<'x> fn(&'x serde_json::Value, &'x Llbc) -> Option<&'x serde_json::Value>,
) -> Option<std::borrow::Cow<'a, serde_json::Value>> {
    use std::borrow::Cow;
    match type_node_peel_aliases_subst(node, llbc)? {
        Cow::Borrowed(peeled) => child(peeled, llbc).map(Cow::Borrowed),
        Cow::Owned(peeled) => child(&peeled, llbc).map(|child| Cow::Owned(child.clone())),
    }
}

fn one_level_pointer_child<'a>(
    node: &'a serde_json::Value,
    llbc: &'a Llbc,
) -> Option<&'a serde_json::Value> {
    let obj = node.as_object()?;
    if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
        return arr.get(1);
    }
    if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
        return arr.first();
    }
    if type_node_is_thin_box(node, llbc) {
        return type_node_box_pointee(node, llbc);
    }
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    if td.item_meta.name_path_str() == "core::ptr::non_null::NonNull" {
        let adt = obj.get("Adt")?.as_object()?;
        return type_decl_ref_generics(adt, llbc)?
            .get("types")?
            .as_array()?
            .first();
    }
    None
}

/// One GCREF / Ptr word (`llmemory.GCREF`, `symbolic.get_field_token`).
///
/// A `#[repr(transparent)]` wrapper of one (`NonNull<T>` or a handle over
/// it) is the same word (`rclass.py` `InstanceRepr` lowleveltype). A fat
/// pointer stays off this arm: its pointee is unsized.
pub(in crate::front::mir) fn type_node_is_thin_gcref_word(
    node: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let node = strip_ty_indirections(node, llbc).unwrap_or(node);
    let Some(node_cow) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node_cow.as_ref();
    if type_node_is_fn_ptr(node, llbc) {
        return true;
    }
    if let Some(pointee) = one_level_pointer_pointee(node, llbc) {
        return json_ty_is_statically_sized(pointee.as_ref(), llbc);
    }
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    let Some((index, _)) = transparent_nonzst_field(td, llbc) else {
        return false;
    };
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return false;
    };
    let Some(field) = fields.get(index) else {
        return false;
    };
    let Some(inner) = tyref_node(&field.ty, llbc) else {
        return false;
    };
    type_node_is_thin_gcref_word(inner, llbc, depth + 1)
}

/// Whether a named ADT's Charon layout row is keyed for `TARGET`.
///
/// `None` is not an ADT. Empty `TARGET` is the sole-extraction case and
/// matches (`TypeDecl::has_layout_entry_for`). A foreign triple's sole
/// entry is not this target (`llmemory.offsetof` is WORD).
pub(in crate::front::mir) fn tyref_adt_has_target_layout(ty: &TyRef, llbc: &Llbc) -> Option<bool> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    let target = std::env::var("TARGET").unwrap_or_default();
    Some(td.has_layout_entry_for(&target) || harvest_layout_for_target(td, llbc, &target).is_some())
}

/// After exactly one `Ref` ([`strip_ty_indirections`], not
/// [`strip_ty_wrappers`]) plus alias peel, the Option payload is still a
/// raw pointer (`Option<&*mut T>` / `Option<&mut *mut T>` / alias such as
/// `PyObjectRef`): the address of a slot, not class `T`.
/// [`option_payload_instance_class_root`] and
/// [`Lowering::option_residual_narrow_root`] share this test so a remaining
/// pointer is not extra-peeled into the pointee class (`rdict.py` `ll_get`).
/// `Box<T>` / `NonNull<T>` / an extra `Ref` is an object handle, not a
/// remaining-pointer slot (`one_level_pointer_pointee` peels those).
pub(in crate::front::mir) fn option_payload_remaining_pointer(
    payload: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(payload) = strip_ty_indirections(payload, llbc) else {
        return false;
    };
    let Some(pointee) = payload
        .as_object()
        .and_then(|o| o.get("Ref"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))
    else {
        return false;
    };
    let Some(pointee) = strip_ty_indirections(pointee, llbc) else {
        return false;
    };
    let pointee = type_node_peel_aliases(pointee, llbc).unwrap_or(pointee);
    pointee
        .as_object()
        .is_some_and(|obj| obj.contains_key("RawPtr"))
}

/// `&mut *const T` / `&mut *mut T` / `&mut AliasToRawPtr`: descriptor of
/// the stored pointer word in a raw cell (`rffi.py` `CCHARPP`,
/// `lltype.malloc(..., flavor='raw')`). Peel exactly one mutable `Ref`,
/// require a thin raw-pointer pointee, then [`json_ty_raw_store_descr`]
/// of that pointee. `&mut *const u8` is `(Int, WORD, false)`.
pub(in crate::front::mir) fn tyref_mut_raw_pointer_slot_descr(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    let pointee = tyref_mut_ref_pointee(ty, llbc)?;
    let node = strip_ty_indirections(tyref_node(&pointee, llbc)?, llbc)?;
    let node_cow = type_node_peel_aliases_subst(node, llbc);
    let node = node_cow.as_deref().unwrap_or(node);
    if !node
        .as_object()
        .is_some_and(|obj| obj.contains_key("RawPtr"))
    {
        return None;
    }
    json_ty_raw_store_descr(node, llbc, gc_struct_ids)
}

/// `&mut *mut T` / `&mut AliasToRawPtr`: remaining-pointer leftover
/// (`rptr.py` `InteriorPtrRepr`). Shared leftover `Option<&*mut T>` is a
/// remaining pointer ([`option_payload_remaining_pointer`]) but not this
/// mut-slot intern.
pub(in crate::front::mir) fn tyref_remaining_mut_pointer_slot(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_mut_ref_pointee(ty, llbc).is_some()
        && tyref_node(ty, llbc).is_some_and(|node| option_payload_remaining_pointer(node, llbc))
}

/// True when `ty` is `Option<&mut *mut T>` (or alias): leftover intern is
/// `InteriorPtrRepr` / parentptrtype (`rptr.py` `InteriorPtrRepr.__init__`),
/// not `llmemory.GCREF`.
pub(in crate::front::mir) fn tyref_option_remaining_pointer_slot(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) else {
        return false;
    };
    tyref_remaining_mut_pointer_slot(&payload, llbc)
}

fn tuple_subst_types<'a>(ty: &'a TyRef, llbc: &'a Llbc) -> Option<Vec<serde_json::Value>> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc))?;
    let adt = node
        .as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(|a| a.as_object())?;
    if adt.get("builtin").and_then(|i| i.as_str()) != Some("Tuple") {
        return None;
    }
    Some(adt_node_type_subst(node, llbc))
}

fn tyref_tuple_unique_subst(ty: &TyRef, llbc: &Llbc, pred: impl Fn(&TyRef, &Llbc) -> bool) -> bool {
    tuple_subst_types(ty, llbc).is_some_and(|subst| {
        subst
            .iter()
            .filter(|t| pred(&TyRef::Other((*t).clone().into()), llbc))
            .count()
            == 1
    })
}

/// Unique remaining-pointer field of a tuple (`Option<(&K, &mut V)>` leftover
/// `.1`, `rptr.py` `InteriorPtrRepr`). Peels `Value` / `Deduplicated` so a
/// Charon-monomorphized Option payload still counts.
pub(in crate::front::mir) fn tyref_tuple_unique_remaining_pointer(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_tuple_unique_subst(ty, llbc, tyref_remaining_mut_pointer_slot)
}

/// Unique `&mut` field of a tuple. A generic `Option<(&K, &mut V)>`
/// leftover is still InteriorPtr (`InteriorPtrRepr`) when `V` is a
/// TypeVar in the callee body.
pub(in crate::front::mir) fn tyref_tuple_unique_mut_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_tuple_unique_subst(ty, llbc, |t, llbc| tyref_mut_ref_pointee(t, llbc).is_some())
}

/// `Option` of a tuple with a unique remaining-pointer leftover.
pub(in crate::front::mir) fn tyref_option_tuple_unique_remaining_pointer(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_tuple_unique_remaining_pointer(&payload, llbc))
}

/// `Option` of a tuple with a unique `&mut` leftover in a generic
/// callee body (`rptr.py` `InteriorPtrRepr`).
pub(in crate::front::mir) fn tyref_option_tuple_unique_mut_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_tuple_unique_mut_ref(&payload, llbc))
}

/// `Option<&mut T>` leftover, including a TypeVar `T` in the callee body
/// (`rptr.py` `InteriorPtrRepr`). [`tyref_option_remaining_pointer_slot`]
/// needs a RawPtr pointee and misses the generic `Option<&mut V>` body.
pub(in crate::front::mir) fn tyref_option_mut_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_mut_ref_pointee(&payload, llbc).is_some())
}

/// Whether `node` names a harvested `_alloc_flavor_ = raw` ADT
/// (`rclass.py getgcflavor`).
pub(in crate::front::mir) fn flavor_raw_adt_node(
    node: &serde_json::Value,
    llbc: &Llbc,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    if raw_alloc_flavor_structs.is_empty() {
        return false;
    }
    let node = strip_ty_indirections(node, llbc).unwrap_or(node);
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    crate::front::llbc_hints::alloc_flavor_raw_contains(
        raw_alloc_flavor_structs,
        td.item_meta.name_path_str(),
    )
}

/// Pointee of one address word for class identity / layout / field access:
/// `Ref` / `RawPtr` / thin `Box` / `NonNull` ([`one_level_pointer_pointee`]),
/// or `AtomicPtr<T>` (layout-identical `*mut T`). A thin `Arc` / `Rc` word
/// points at the refcount header (`ArcInner` / `RcBox`), not at `T`
/// (`deref_cast_root`); [`one_word_pointer_bank_pointee`] peels those for
/// the int/pointer bank only. A fat pointer (`&dyn`, `&[T]`, `&str`,
/// `Box<dyn>`) is not one word.
///
/// The `Atomic` / `AtomicPtr` fallback peels with
/// [`type_node_peel_aliases_subst`]. A generic alias denotes its concrete
/// underlying type (`lltype.Typedef`), so `type A<T> = AtomicPtr<T>` at
/// `A<S>` reads `S`. `Atomic<*mut T>` then reads that pointer's `TO`
/// (`lltype.Ptr`). [`std::borrow::Cow::Borrowed`] when no hop substituted;
/// [`std::borrow::Cow::Owned`] when one did. An arity mismatch is `None`.
pub(in crate::front::mir) fn one_word_pointer_pointee<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<std::borrow::Cow<'l, serde_json::Value>> {
    if let Some(pointee) = one_level_pointer_pointee(node, llbc) {
        // The same substituted peel `one_level_pointer_pointee` read the
        // pointee from: `type Id<T> = T` at `Id<&[i64]>` is a borrow.
        let peeled = type_node_peel_aliases_subst(node, llbc);
        let is_borrow = peeled
            .as_deref()
            .and_then(serde_json::Value::as_object)
            .is_some_and(|obj| obj.contains_key("Ref"));
        if is_borrow && !json_ty_is_statically_sized(pointee.as_ref(), llbc) {
            return None;
        }
        return Some(pointee);
    }
    peeled_alias_child(node, llbc, atomic_leaf_pointee)
}

/// Type argument of an `Atomic` / `AtomicPtr` leaf, after alias peel.
/// `AtomicPtr<T>` is `T` when `T` is sized. `Atomic<*mut T>` is `TO`
/// (`lltype.Ptr`).
fn atomic_leaf_pointee<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    let leaf = match td.item_meta.template_name().next_back()? {
        NameSeg::Ident { ident: (s, _) } => s.as_str(),
        _ => return None,
    };
    match leaf {
        "Atomic" | "AtomicPtr" => {
            if !td
                .item_meta
                .template_name()
                .any(|s| matches!(s, NameSeg::Ident { ident: (id, _) } if id == "atomic"))
            {
                return None;
            }
            let arg = type_decl_ref_generics(node.as_object()?.get("Adt")?.as_object()?, llbc)?
                .get("types")?
                .as_array()?
                .first()?;
            let arg = strip_ty_indirections(arg, llbc).unwrap_or(arg);
            if leaf == "AtomicPtr" {
                return json_ty_is_statically_sized(arg, llbc).then_some(arg);
            }
            arg.as_object()?.get("RawPtr")?.as_array()?.first()
        }
        _ => None,
    }
}

/// Pointee of one address word for the int/pointer bank (`history.getkind`
/// / `get_type_flag`). Same as [`one_word_pointer_pointee`], plus a thin
/// `Arc` / `Rc` whose payload names the bank's flavor owner. The handle
/// word is still one raw (non-GC) word. The `Arc` / `Rc` pointee keeps the
/// substituted alias argument (`lltype.Typedef`).
pub(in crate::front::mir) fn one_word_pointer_bank_pointee<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<std::borrow::Cow<'l, serde_json::Value>> {
    if let Some(pointee) = one_word_pointer_pointee(node, llbc) {
        return Some(pointee);
    }
    type_node_thin_arc_or_rc_pointee(node, llbc)
}

/// Declared gckind of the struct or enum `ty` names, after one pointer peel.
///
/// `None` when `ty` is not a struct or enum. A harvested `_alloc_flavor_ =
/// "raw"` owner is Raw (`rclass.py getgcflavor` / `STRUCT._gckind`): a
/// `Vec` field fails [`adt_def_is_raw_storage`] and must not default the
/// class to Gc. A `GcType` seed is Gc. An owner the raw-address classifier
/// rejects (exception carrier, a GC-pointer field) stays a GC base unless
/// that harvest named it raw. Only an owner [`declared_raw_adt_node`]
/// accepts, or a flavor-raw class, is Raw. That classdesc fact is the
/// gckind even when a field of the STRUCT would fail the storage-raw walk.

pub(in crate::front::mir) fn container_declared_gc(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<bool> {
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let pointee_cow = one_level_pointer_pointee(node, llbc);
    let pointee = pointee_cow
        .as_deref()
        .and_then(|pointee| strip_ty_indirections(pointee, llbc))
        .unwrap_or(node);
    declared_adt_struct_id(pointee, llbc)?;
    // rclass.py getgcflavor / history.py getkind: an explicit raw flavor
    // determines STRUCT._gckind even when the struct contains GC-shaped
    // fields. Use the same declaration as the argument/calldescr classifier;
    // jtransform.py rewrite_op_getfield must not promote its Int base to Ref.
    // `static mut` places are often `*mut STRUCT`; check the unpeeled node
    // as well as the one-level pointee.
    if flavor_raw_adt_node(pointee, llbc, raw_alloc_flavor_structs)
        || flavor_raw_adt_node(node, llbc, raw_alloc_flavor_structs)
    {
        return Some(false);
    }
    // The same raw-storage test as the dest overlay: a GC pointer field
    // in `_immutable_fields_` is a pure raw word (`rewrite_op_getfield`
    // refuses only a non-pure `getfield_raw_r`).
    if declared_raw_adt_node(
        pointee,
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
    )
    .is_some()
    {
        return Some(false);
    }
    Some(true)
}

/// `StructId` of a non-builtin struct or enum node, after dedup/`Value` wrappers.
pub(in crate::front::mir) fn declared_adt_struct_id(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<majit_ir::descr::StructId> {
    let node = strip_ty_indirections(node, llbc)?;
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    if type_decl_is_builtin_adt(td) {
        return None;
    }
    match &td.kind {
        TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_) => Some(struct_id_for_type_decl(td)),
        TypeDeclKind::Alias(body) if type_decl_struct_fields(td, llbc).is_some() => {
            let adt = alias_target_adt(body, llbc)?;
            let adt = adt.as_ref();
            let target_td = llbc.type_by_id(type_decl_ref_adt_id(adt)?)?;
            Some(concrete_adt_struct_id(
                struct_id_for_type_decl(target_td),
                Some(adt),
                llbc,
                no_tombstoned_leaves(),
            ))
        }
        _ => None,
    }
}

/// The node names the published exception carrier ADT.
pub(in crate::front::mir) fn exception_carrier_node(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let carrier = llbc.exception_carrier();
    if carrier.is_empty() {
        return false;
    }
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    llbc.type_by_id(def_id)
        .is_some_and(|td| td.item_meta.name_path_str() == carrier)
}

/// A non-builtin struct/enum node whose declared kind is Raw.
///
/// Strings, builtins, scalars, `str` / slice / `dyn`, and zero-sized pointees
/// are `None` so the classifier that already owns them still runs. A pointee
/// present in `gc_struct_ids` is Gc.
pub(in crate::front::mir) fn declared_raw_adt_node<'a>(
    node: &'a serde_json::Value,
    llbc: &'a Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<&'a serde_json::Value> {
    let node = strip_ty_indirections(node, llbc)?;
    if node_is_string_value(node, llbc) {
        return None;
    }
    let sid = declared_adt_struct_id(node, llbc)?;
    // The exception carrier is the object `raise` stores. RPython's
    // exception instance is a GC pointer (`getkind` ref, `flatten.py`
    // `make_return`), not a raw address.
    if exception_carrier_node(node, llbc) {
        return None;
    }
    let td = adt_node_def_id(node).and_then(|id| llbc.type_by_id(id));
    let name = td.map(|td| td.item_meta.name_path_stripped()).unwrap_or("");
    if struct_id_is_declared_gc(gc_struct_ids, sid, name) {
        return None;
    }
    // A closure environment is the callable's instance, not a C struct
    // (`rpbc.py FunctionsPBCRepr`). `note_raw_word_owner` and
    // `raw_struct_ptr_from_layout` already leave it out.
    if td.is_some_and(type_decl_is_closure_env) {
        return None;
    }
    if tyref_is_zero_sized(&TyRef::Other(node.clone().into()), llbc) {
        return None;
    }
    // A raw struct's fields are addresses and scalars. A GC pointer field
    // would be `getfield_raw_r`; `rewrite_op_getfield` raises only for a
    // non-pure `getfield_raw_r`, so an `_immutable_fields_` GC field is
    // still raw storage (an `_immutable_fields_` GCREF on a raw overlay).
    let def_id = adt_node_def_id(node)?;
    let mut stack = Vec::new();
    if !adt_def_is_raw_storage(
        def_id,
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        &mut stack,
    ) {
        return None;
    }
    Some(node)
}

/// lltype raw storage (`lltype.Struct._gckind = 'raw'` / `rffi.py` `CStruct`).
///
/// True when the TypeDecl is not a flavor-raw class (`rclass.py`
/// `getgcflavor`) and one of: `repr_algo == "C"` whose fields pass the
/// raw-word field test; a zero-variant enum (FFI opaque); a fieldless
/// enum (discriminant integer); a `repr(transparent)` wrapper whose
/// fields pass that same test. A Rust-repr data-carrying struct/enum is
/// `rclass.py` `getinstancerepr` (default gc). Compiler ADTs (`Tuple` /
/// `Box` / `str`) are GC storage (`rtuple.py` `GcStruct`): their items
/// may be scalars, but the allocation is `new`.
pub(in crate::front::mir) fn adt_def_is_raw_storage(
    def_id: u64,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    stack: &mut Vec<u64>,
) -> bool {
    adt_def_is_raw_storage_at(
        def_id,
        None,
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        stack,
    )
}

/// [`adt_def_is_raw_storage`] of `def_id`, with TypeDecl TypeVars replaced
/// by `instantiation`'s `Adt.generics.types` when present
/// (`tyref_subst_bound_typevar`). Charon runs `monomorphize:false`, so a
/// field typed `Option<Raw>` names the Option template; the template's
/// Some payload is a TypeVar and is not a raw word, while the
/// instantiation's payload is.
fn adt_def_is_raw_storage_at(
    def_id: u64,
    instantiation: Option<&serde_json::Value>,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    stack: &mut Vec<u64>,
) -> bool {
    if stack.contains(&def_id) {
        // A pointer cycle. By-value nesting cannot repeat a def without a
        // pointer, so this is not a depth cutoff and it is not evidence
        // that the owner is GC storage.
        return true;
    }
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    // Tuple / Box / str are compiler ADTs with no `GcType` impl, but
    // `rtuple.py` lays each tuple out as a `GcStruct` and `new` allocates
    // them as GC. Walking their scalar items would stamp the tuple — and
    // every Option/enum that boxes one — Raw, which `rewrite_op_setfield`
    // then replaces with Abort.
    if type_decl_is_builtin_adt(td) {
        return false;
    }
    // A marked exception-class enum is the minted class, not a raw word
    // bag. `&E` must stay `Ref` so the parameter carries the class root.
    if matches!(&td.kind, TypeDeclKind::Enum(_)) {
        let path = td.item_meta.name_path_str();
        if exception_class_hint_for_paths(
            llbc_exception_class_hints(llbc),
            path,
            td.item_meta.name_path_stripped(),
        )
        .is_some()
        {
            return false;
        }
    }
    if struct_id_is_declared_gc(
        gc_struct_ids,
        struct_id_for_type_decl(td),
        td.item_meta.name_path_stripped(),
    ) {
        return false;
    }
    let carrier = llbc.exception_carrier();
    if !carrier.is_empty() && td.item_meta.name_path_str() == carrier {
        return false;
    }
    // Flavor-raw stays `InstanceRepr` with malloc flavor raw
    // (`rclass.py` `getinstancerepr` / `getgcflavor`).
    if crate::front::llbc_hints::alloc_flavor_raw_contains(
        raw_alloc_flavor_structs,
        td.item_meta.name_path_str(),
    ) {
        return false;
    }
    // Fieldless enum: the discriminant integer, not a struct.
    if type_decl_is_fieldless_enum(td, llbc) {
        return true;
    }
    // Zero-variant enum: FFI opaque with no constructible value
    // (`libc::DIR`; `tyref_decl_is_uninhabited`).
    if matches!(&td.kind, TypeDeclKind::Enum(variants) if variants.is_empty()) {
        return true;
    }
    // Registered transparent scalar: the inner word
    // (`IntegerRepr.rtype_or_`). `CodeFlags` layout records
    // `transparent: false`; the registry is that missing flag
    // (`discover_transparent_scalar_kinds` /
    // `external_transparent_scalar_kinds`).
    let path = td.item_meta.name_path();
    let stripped = strip_crate_prefix(&path);
    if llbc.transparent_scalar_kind(&path).is_some()
        || (stripped != path
            && stripped.contains("::")
            && llbc.transparent_scalar_kind(&stripped).is_some())
    {
        return true;
    }
    if !td.is_repr_c() && !td.is_repr_transparent() {
        return false;
    }
    let container = instantiation.map(|node| TyRef::Other(node.clone().into()));
    stack.push(def_id);
    let ok = match &td.kind {
        TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
            adt_fields_are_raw_storage_in(
                td,
                fields,
                llbc,
                gc_struct_ids,
                immutable_fields,
                raw_alloc_flavor_structs,
                stack,
                container.as_ref(),
            )
        }
        TypeDeclKind::Enum(variants) => variants.iter().all(|variant| {
            adt_fields_are_raw_storage_in(
                td,
                &variant.fields,
                llbc,
                gc_struct_ids,
                immutable_fields,
                raw_alloc_flavor_structs,
                stack,
                container.as_ref(),
            )
        }),
        TypeDeclKind::Alias(body) => type_node_peel_aliases(body, llbc)
            .and_then(adt_node_def_id)
            .is_some_and(|id| {
                adt_def_is_raw_storage(
                    id,
                    llbc,
                    gc_struct_ids,
                    immutable_fields,
                    raw_alloc_flavor_structs,
                    stack,
                )
            }),
        _ => false,
    };
    stack.pop();
    ok
}

/// Fields of `owner` are raw words, or a GC pointer listed in
/// `_immutable_fields_` (`rewrite_op_getfield`: only a non-pure
/// `getfield_raw_r` is refused).
fn adt_fields_are_raw_storage_in(
    owner: &TypeDecl,
    fields: &[FieldDecl],
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    stack: &mut Vec<u64>,
    container: Option<&TyRef>,
) -> bool {
    fields.iter().enumerate().all(|(i, field)| {
        let ty = match container {
            Some(c) => tyref_subst_bound_typevar(&field.ty, c, llbc),
            None => clone_tyref(&field.ty),
        };
        // A Void field occupies no storage (`lltype.py`
        // `Struct._names_without_voids`). A zero-sized marker
        // (`PhantomData`) must not poison a raw owner
        // (`RootScope.save_point` is the one stored word).
        if tyref_is_void_zst(&ty, llbc) || tyref_is_zero_sized(&ty, llbc) || field_is_zst(&ty, llbc)
        {
            return true;
        }
        if field_ty_is_raw_word(
            &ty,
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            stack,
        ) {
            return true;
        }
        field_ty_is_gc_pointer(
            &ty,
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            stack,
        ) && field_declared_immutable(owner, &field_decl_name(i, field), immutable_fields)
    })
}

pub(in crate::front::mir) fn tyref_is_raw_value(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    if one_level_pointer_pointee(node, llbc).is_some() {
        return false;
    }
    field_ty_is_raw_word(
        ty,
        llbc,
        gc_struct_ids,
        no_immutable_fields(),
        raw_alloc_flavor_structs,
        &mut Vec::new(),
    )
}

/// Class-root spelling of a by-value or borrowed `RootScope`.
///
/// Name is the fact: PhantomData on the defining crate can look like a
/// second field, and a depending crate may see Opaque / a published copy.
/// The residual ABI is one `save_point` word either way
/// (`history.py` `getkind` of a raw `Ptr` / `llmemory.Address`).
pub(in crate::front::mir) fn tyref_rootscope_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let src = tyref_shared_borrow_rootscope_pointee(ty, llbc).unwrap_or_else(|| ty.clone());
    let root = tyref_node(&src, llbc)
        .and_then(|n| strip_ty_indirections(n, llbc))
        .and_then(|n| adt_node_class_root_with(n, llbc, tombstoned))?;
    super::gcroot::is_root_scope_class_root(&root).then_some(root)
}

/// `RootScope` is one `save_point` word (`history.py` `getkind` of a
/// `Ptr` whose `TO._gckind == 'raw'` is int; `llmemory.Address` is the
/// same bank). Residual `push_roots` must not occupy a JITFRAME GCREF slot.
pub(in crate::front::mir) fn tyref_is_rootscope_word(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    _gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    tyref_shared_borrow_rootscope_pointee(ty, llbc).is_none()
        && tyref_rootscope_class_root(ty, llbc, tombstoned).is_some()
}

/// `&RootScope` is the save_point word: `Rvalue::Ref` is identity on a
/// one-word raw ADT, so a `fn f(&self)` method receives the int
/// (`history.py` `getkind` of a raw `Ptr` / `llmemory.Address`).
///
/// Peels one `Ref` only (`&` / `&mut`), matching
/// [`tyref_is_borrowed_fieldless_enum_free`]. `*const RootScope` stays an
/// address other code may compare.
pub(in crate::front::mir) fn tyref_is_borrowed_rootscope_word(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    _gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    tyref_shared_borrow_rootscope_pointee(ty, llbc).is_some()
        && tyref_rootscope_class_root(ty, llbc, tombstoned).is_some()
}

fn tyref_shared_borrow_rootscope_pointee(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let mut v: &serde_json::Value = match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => v,
        TyRef::Dedup { id } => llbc.dedup_body(*id)?,
    };
    let mut peeled_ref = false;
    loop {
        let obj = v.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        if obj.get("RawPtr").is_some() {
            return None;
        }
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            if peeled_ref {
                return None;
            }
            peeled_ref = true;
            v = arr.get(1)?;
            continue;
        }
        break;
    }
    peeled_ref.then(|| TyRef::Other(v.clone().into()))
}

pub(in crate::front::mir) fn field_ty_is_raw_word(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    stack: &mut Vec<u64>,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    if node.get("Scalar").is_some() {
        return true;
    }
    // `Atomic<T>` is Opaque in Charon; its stored word is `T`
    // (`tyref_atomic_arg`). `history.getkind` of a `Signed` word is int.
    if let Some(arg) = tyref_atomic_arg(ty, llbc) {
        if arg.get("Scalar").is_some() {
            return true;
        }
        if let Some(pointee) = one_level_pointer_pointee(arg, llbc) {
            // `Atomic<*mut T>` is layout-identical `*mut T`. A scalar or
            // storage-raw pointee is one address word. `pointee_is_raw_word`
            // is also true for any non-GC struct, including a classed
            // instance (`rclass.py` `getgcflavor`; `quasiimmut.py`
            // `QuasiImmut` is an ordinary instance). `lltype.py`
            // `Struct.__init__` refuses a non-raw container inside a raw
            // Struct; `SomePtr.setattr` then requires
            // `annotation_to_lltype` of that instance
            // (`llannotation.py` `annotation_to_lltype`).
            return atomic_ptr_pointee_is_storage_raw(
                pointee.as_ref(),
                llbc,
                gc_struct_ids,
                immutable_fields,
                raw_alloc_flavor_structs,
                stack,
            );
        }
    }
    if let Some(pointee) = one_level_pointer_pointee(node, llbc) {
        return pointee_is_raw_word(
            pointee.as_ref(),
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            stack,
        );
    }
    if let Some(def_id) = adt_node_def_id(node) {
        if adt_path_is_gc_container(llbc, def_id) {
            return false;
        }
        // Charon `monomorphize:false`: a field typed `Option<Raw>` is
        // the Option template plus this node's type args. Walk the
        // TypeDecl with TypeVars replaced (`tyref_subst_bound_typevar`)
        // so the instantiation is a raw word and the template (TypeVar
        // payload) is not. Scalar-only type args stay on the template:
        // `Option<usize>` is a raw word by layout, but intern is still
        // the tagged Instance and assembler `getfield_raw_r` of that
        // field is refused (`rewrite_op_getfield`).
        // Instantiation of a generic (`Option<Option<T>>`) re-enters this
        // def_id by value. `lltype.py` `Struct._first_struct` classifies
        // by the declared field types; the pointer-cycle `stack` is only
        // for an actual pointer cycle in `adt_def_is_raw_storage_at`.
        if !adt_node_type_subst(node, llbc).is_empty() {
            if adt_node_type_subst_names_an_adt(node, llbc) {
                return adt_def_is_raw_storage_at(
                    def_id,
                    Some(node),
                    llbc,
                    gc_struct_ids,
                    immutable_fields,
                    raw_alloc_flavor_structs,
                    &mut Vec::new(),
                );
            }
            return adt_def_is_raw_storage(
                def_id,
                llbc,
                gc_struct_ids,
                immutable_fields,
                raw_alloc_flavor_structs,
                &mut Vec::new(),
            );
        }
        return adt_def_is_raw_storage(
            def_id,
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            stack,
        );
    }
    false
}

/// Stored pointee `T` of `Atomic<*mut T>` is a raw word when `T` is a
/// scalar, a nested raw pointer to those, or a storage-raw ADT
/// (`adt_def_is_raw_storage`). `pointee_is_raw_word` first rejects a GC
/// container, rstr `STR`, and a declared-`Gc` struct; a classed instance
/// that is merely not a GC header still fails `adt_def_is_raw_storage`
/// (`rclass.py` `getgcflavor`, `lltype.py` `Struct.__init__`).
fn atomic_ptr_pointee_is_storage_raw(
    pointee: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    stack: &mut Vec<u64>,
) -> bool {
    let Some(node) = strip_ty_indirections(pointee, llbc) else {
        return false;
    };
    if node.get("Scalar").is_some() {
        return true;
    }
    if let Some(inner) = one_level_pointer_pointee(node, llbc) {
        return atomic_ptr_pointee_is_storage_raw(
            inner.as_ref(),
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            stack,
        );
    }
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    pointee_is_raw_word(
        node,
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        stack,
    ) && adt_def_is_raw_storage(
        def_id,
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        stack,
    )
}

/// Whether a field type is a GC pointer (`TO._gckind == 'gc'`).
pub(in crate::front::mir) fn field_ty_is_gc_pointer(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    stack: &mut Vec<u64>,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let Some(pointee) = one_level_pointer_pointee(node, llbc) else {
        return false;
    };
    !pointee_is_raw_word(
        pointee.as_ref(),
        llbc,
        gc_struct_ids,
        immutable_fields,
        raw_alloc_flavor_structs,
        stack,
    )
}

/// `Ptr(TO)` is a raw address when `TO._gckind` is raw: a scalar, or an ADT
/// [`adt_def_is_raw_storage`] accepts. Recursing into the pointee's fields
/// would treat a raw pointer to a non-GC struct that itself holds a GC
/// word as a GC pointer.
pub(in crate::front::mir) fn pointee_is_raw_word(
    node: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    immutable_fields: &ImmutableFieldsTable,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    stack: &mut Vec<u64>,
) -> bool {
    let Some(node) = strip_ty_indirections(node, llbc) else {
        return false;
    };
    if node.get("Scalar").is_some() {
        return true;
    }
    // Nested C pointers (`ffi_cif.arg_types: *mut *mut ffi_type`,
    // `rffi.py` `VOIDPP`) are one address word. Peel and ask again;
    // do not walk the pointee struct's fields (comment above).
    if let Some(inner) = one_level_pointer_pointee(node, llbc) {
        return pointee_is_raw_word(
            inner.as_ref(),
            llbc,
            gc_struct_ids,
            immutable_fields,
            raw_alloc_flavor_structs,
            stack,
        );
    }
    if let Some(def_id) = adt_node_def_id(node) {
        if adt_path_is_gc_container(llbc, def_id) {
            return false;
        }
        if exception_carrier_node(node, llbc) {
            return false;
        }
        let Some(td) = llbc.type_by_id(def_id) else {
            return false;
        };
        if struct_id_is_declared_gc(
            gc_struct_ids,
            struct_id_for_type_decl(td),
            td.item_meta.name_path_stripped(),
        ) {
            return false;
        }
        // rstr `STR` (`GcStruct('rpy_string')`): `TO._gckind == 'gc'`.
        // Identity is the declaration path
        // (`is_rstr_str_layout_declaration`); `other::Utf8Str` is a
        // different type. A `*mut Utf8Str` / `*mut BytesBlock` of that
        // layout is a GC pointer, so an enum that holds one
        // (`BlockRoute::Managed`) is not a raw word bag
        // (`adt_def_is_raw_storage`).
        if is_rstr_str_layout_declaration(td.item_meta.name_path_str()) {
            return false;
        }
        return match &td.kind {
            TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_) | TypeDeclKind::Union(_) => {
                adt_def_is_raw_storage(
                    def_id,
                    llbc,
                    gc_struct_ids,
                    immutable_fields,
                    raw_alloc_flavor_structs,
                    stack,
                )
            }
            TypeDeclKind::Alias(body) => type_node_peel_aliases(body, llbc).is_some_and(|n| {
                pointee_is_raw_word(
                    n,
                    llbc,
                    gc_struct_ids,
                    immutable_fields,
                    raw_alloc_flavor_structs,
                    stack,
                )
            }),
            _ => false,
        };
    }
    false
}

/// `Vec` / `String` / `Rc` and the object header. A pointer cycle through
/// `PyObject` is not raw storage: the header holds a class pointer.
pub(in crate::front::mir) fn adt_path_is_gc_container(llbc: &Llbc, def_id: u64) -> bool {
    let Some(path) = llbc
        .type_by_id(def_id)
        .map(|td| td.item_meta.name_path_str())
    else {
        return true;
    };
    matches!(
        path,
        "alloc::vec::Vec"
            | "alloc::string::String"
            | "std::vec::Vec"
            | "std::string::String"
            | "alloc::rc::Rc"
            | "alloc::sync::Arc"
            | "core::cell::RefCell"
    ) || path.contains("::collections::")
        || path.ends_with("pyobject::PyObject")
}

/// Whether an operand's type is one pointer word to a Raw struct or enum.
pub(in crate::front::mir) fn operand_is_declared_raw(
    operand: &Operand,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    match operand {
        Operand::Copy(place) | Operand::Move(place) => {
            ty_is_raw_address(&place.ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
        }
        Operand::Const(_) => false,
    }
}

/// Whether `ty` is one pointer word to a storage-raw struct or enum.
///
/// `history.getkind` classifies `Ptr(TO)` from `TO._gckind`
/// (`rewrite_op_getfield`). Storage-raw (`declared_raw_adt_node`) answers
/// true for a one-word pointer. A flavor-raw pointee (`rclass.py
/// getgcflavor`) stays a front `Ref`: `crosses_raw_ref` must not emit
/// `cast_ptr_to_int` for it. A borrow of a storage-raw struct
/// (`rffi.py` `CStruct`) stays `Ref`. `&RootScope` is Int through the
/// identity-borrow arm of [`tyref_to_value_type_with`], not here.
pub(in crate::front::mir) fn ty_is_raw_address(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    // A Rust pointer's lowlevel type comes from the pointee declaration
    // (`lltype.Ptr` of that struct). `Utf8Str` / `BytesBlock` are rstr
    // `STR` (`rstr.py` `GcStruct('rpy_string', …)`); `*const Utf8Str`,
    // `*mut Utf8Str`, and `*const BytesBlock` are `Ptr(STR)`, not a raw
    // address. The current crate's `GcType` harvest may omit a
    // cross-crate pointee (`bytes_concat` in the interpreter LLBC).
    if tyref_raw_ptr_pointee_is_string_value(ty, llbc) {
        return false;
    }
    let Some(node_cow) =
        tyref_node(ty, llbc).and_then(|node| type_node_peel_aliases_subst(node, llbc))
    else {
        return false;
    };
    let node = node_cow.as_ref();
    // A `RawPtr` to a non-empty non-GC item of a `GcArray` is an interior
    // pointer (`rptr.py` `InteriorPtrRepr`), not a raw address. The word
    // stays `Ref` so `dont_look_inside_return_token` is `"ref"`. A borrow
    // is already `Ref` (`rffi.py` `CStruct`). An empty struct stays an
    // address: it has no field for `getinteriorfield`.
    if raw_ptr_pointee_is_nonempty_gcarray_item(node, llbc, gc_struct_ids) {
        return false;
    }
    // Atomic cells are raw storage (`lltype.direct_fieldptr`). A pointer
    // to a pointer can also spell rlist.py ll_items' GC array owner;
    // raw field borrows mark their address at the producer instead.
    let raw_pointee_cow = node
        .get("RawPtr")
        .and_then(serde_json::Value::as_array)
        .and_then(|parts| parts.first())
        .and_then(|pointee| type_node_peel_aliases_subst(pointee, llbc));
    if let Some(pointee) = raw_pointee_cow.as_deref()
        && tyref_atomic_arg(&TyRef::Other(pointee.clone().into()), llbc).is_some()
    {
        return true;
    }
    if raw_ptr_node_is_declared_raw(node, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
        return true;
    }
    if let Some(pointee) = one_word_pointer_bank_pointee(node, llbc) {
        let is_borrow = node.as_object().is_some_and(|obj| obj.contains_key("Ref"));
        // Non-borrow one-word pointer to a storage-raw ADT (`Box` /
        // `NonNull` / `Arc` of a `rffi.py` `CStruct`). A `Ref` of a
        // raw struct stays `Ref`.
        if !is_borrow
            && declared_raw_adt_node(
                pointee.as_ref(),
                llbc,
                gc_struct_ids,
                no_immutable_fields(),
                raw_alloc_flavor_structs,
            )
            .is_some()
        {
            return true;
        }
        // `&mut Enum` / `&Enum` of raw storage is one address word. A raw
        // struct borrow stays `Ref` here; `&RootScope` is Int via
        // [`tyref_is_borrowed_rootscope_word`] so `RootScope::get` is
        // `[Int, Int]` called with `[Int, Int]`.
        // A fieldless enum is the tag integer (`type_decl_is_fieldless_enum`);
        // `Rvalue::Ref` is the identity on that word, so the borrow is not
        // an address (`rclass.py` has no `cast_pointer` of an int).
        if is_borrow
            && borrowed_pointee_is_raw_enum(
                pointee.as_ref(),
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
            )
        {
            return true;
        }
        // Arc/Rc of a flavor-raw ADT: the handle word is one raw (non-GC)
        // word (`history.getkind` int) and does not name T
        // (`deref_cast_root`). Identity pointee stays None; bank peels
        // to T. Box / NonNull / `&T` keep identity and stay off this arm.
        if !is_borrow && one_word_pointer_pointee(node, llbc).is_none() {
            let stripped =
                strip_ty_indirections(pointee.as_ref(), llbc).unwrap_or(pointee.as_ref());
            if flavor_raw_adt_node(stripped, llbc, raw_alloc_flavor_structs) {
                return true;
            }
        }
    }
    // Niche `Option<NonNull<Raw>>` / `Option<Box<Raw>>` / `Option<&RawEnum>`
    // aliases `Some(p)` to the payload word. Classify the Option with that
    // payload's bank. Only a pointer-niche Option peels: rustc cannot niche
    // `Option<Option<T>>` (two nested T-or-None values; the outer cannot
    // reuse the inner None). `rclass.py` `InstanceRepr.convert_const(None)`
    // is `null_instance`; `rnone.py` `rtype_is_None` is `ptr_iszero` — one
    // None per pointer word. `Option<*mut T>` has no niche (`*mut T` may
    // be null), so it stays the tagged Option instance: `flatten.py`
    // `make_return` / `history.getkind` of that CFG return is `ref`, and
    // `FUNC.RESULT` must agree.
    if tyref_is_niche_option(ty, llbc)
        && let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc)
        && !tyref_is_raw_pointer(&payload, llbc)
        && !crate::front::result_exc::tyref_is_option(&payload, llbc)
    {
        return ty_is_raw_address(&payload, llbc, gc_struct_ids, raw_alloc_flavor_structs);
    }
    false
}

pub(in crate::front::mir) fn borrowed_pointee_is_raw_enum(
    pointee: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let Some(pointee) = strip_ty_indirections(pointee, llbc) else {
        return false;
    };
    let Some(def_id) = adt_node_def_id(pointee) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    matches!(td.kind, TypeDeclKind::Enum(_))
        && !type_decl_is_fieldless_enum(td, llbc)
        && declared_raw_adt_node(
            pointee,
            llbc,
            gc_struct_ids,
            no_immutable_fields(),
            raw_alloc_flavor_structs,
        )
        .is_some()
}

/// Class-root leaf of the Raw pointee behind one pointer word.
///
/// [`adt_node_class_root_with`] declines `core` / `std` / `alloc` heads that
/// carry type arguments, and this returns `None` with it.
pub(in crate::front::mir) fn raw_address_owner_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let pointee_cow = one_word_pointer_pointee(node, llbc)?;
    let pointee = strip_ty_indirections(pointee_cow.as_ref(), llbc).unwrap_or(pointee_cow.as_ref());
    let pointee = if declared_raw_adt_node(
        pointee,
        llbc,
        gc_struct_ids,
        no_immutable_fields(),
        raw_alloc_flavor_structs,
    )
    .is_some()
        || flavor_raw_adt_node(pointee, llbc, raw_alloc_flavor_structs)
    {
        pointee
    } else {
        return None;
    };
    let root = adt_node_class_root_with(pointee, llbc, tombstoned)?;
    // A flavor-raw class intern's through `getuniqueclassdef` of the
    // same leaf `tyref_class_root_with` paints (`rclass.py getgcflavor`).
    // Named-ADT arguments (`CodeObject<ConstantData>`) are the omitted
    // default of that one class (`struct_instantiation_suffix`); appending
    // them here minted a second ClassDef and `mergeinputargs` could not
    // unify the two.
    if flavor_raw_adt_node(pointee, llbc, raw_alloc_flavor_structs) {
        return Some(root);
    }
    // The class root collapses `Raw<f64>` to `Raw`. The seed still needs
    // the concrete arguments so a field spelled `T` becomes `f64`.
    if root.contains('<') {
        return Some(root);
    }
    let args = pointee
        .as_object()
        .and_then(|obj| obj.get("Adt"))
        .and_then(serde_json::Value::as_object)
        .map(|adt| render_adt_type_args(adt, llbc, 0, tombstoned))
        .unwrap_or_default();
    if args.is_empty() {
        return Some(root);
    }
    Some(format!("{root}<{}>", args.join(",")))
}

/// Class root of a one-word pointer to a harvested `_alloc_flavor_ = raw`
/// ADT (`rclass.py getgcflavor`). The front stays `Ref(Some(root))`; the
/// int bank is `history.getkind` of the raw `InstanceRepr`'s `Ptr`.
pub(in crate::front::mir) fn flavor_raw_pointer_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    // Identity pointee: `&T` / `*T` / `Box` / `NonNull` / `AtomicPtr`.
    // Arc / Rc stay off this root (`deref_cast_root`); their bank is
    // [`ty_is_raw_address`] / [`one_word_pointer_bank_pointee`].
    let pointee_cow = one_word_pointer_pointee(node, llbc)?;
    let pointee = strip_ty_indirections(pointee_cow.as_ref(), llbc).unwrap_or(pointee_cow.as_ref());
    if !flavor_raw_adt_node(pointee, llbc, raw_alloc_flavor_structs) {
        return None;
    }
    adt_node_class_root_with(pointee, llbc, tombstoned)
}

/// Overlay `Ptr._gckind` from the source (`lltype.py` `castable`).
/// A flavor-raw `Ref` (`flavor_raw_pointer_class_root` /
/// `rclass.py getgcflavor`) stays Raw; any other Ref is Gc. The
/// class-root leaf on `ValueType::Ref(Some(root))` is not the harvest
/// intern key; the source type is the declared flavor fact.
pub(in crate::front::mir) fn overlay_source_gckind(
    src_kind: Option<&ValueType>,
    src_ty: Option<&TyRef>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> crate::translator::rtyper::lltypesystem::lltype::GcKind {
    use crate::translator::rtyper::lltypesystem::lltype::GcKind;
    if !matches!(src_kind, Some(ValueType::Ref(_))) {
        return GcKind::Gc;
    }
    if let Some(ty) = src_ty
        && flavor_raw_pointer_class_root(ty, llbc, tombstoned, raw_alloc_flavor_structs).is_some()
    {
        return GcKind::Raw;
    }
    match src_kind {
        Some(ValueType::Ref(Some(root)))
            if crate::front::llbc_hints::alloc_flavor_raw_contains(
                raw_alloc_flavor_structs,
                root,
            ) =>
        {
            GcKind::Raw
        }
        _ => GcKind::Gc,
    }
}

/// Whether a wrapper-stripped node is a `RawPtr` to a Raw struct or enum.
pub(in crate::front::mir) fn raw_ptr_node_is_declared_raw(
    node: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let Some(pointee) = node
        .as_object()
        .and_then(|obj| obj.get("RawPtr"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    else {
        return false;
    };
    declared_raw_adt_node(
        pointee,
        llbc,
        gc_struct_ids,
        no_immutable_fields(),
        raw_alloc_flavor_structs,
    )
    .is_some()
}

pub(in crate::front::mir) fn tyref_to_value_type_with(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ValueType {
    if let Some(erased) = rbigint_gc_root::erase_tyref(ty, llbc) {
        return tyref_to_value_type_with(
            &erased,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
    }
    // FrameBox is the PyFrame instance (`createframe` / FrameAnchor).
    // Paint before the ADT / transparent walk so the handle has no
    // ClassDef of its own.
    if let Some(erased) = frame_box::erased_tyref_lowering(ty, llbc) {
        return ValueType::Ref(Some(erased.class_root().to_string()));
    }
    // The Value arm carries the body inline; primitives
    // typically land here.  The Deduplicated arm carries only an
    // ID; consult the dedup-body index to recover the inline shape
    // when it was recorded.  Ids never seen inline (or scanned out
    // of order by the reader) fall back to `Ref` — the same
    // projection downstream uses for any non-primitive shape.
    //
    // Nested `{"Deduplicated": id}` inside `TyRef::Other` is the same
    // wrapper: a Ref pointee of `&i64` is that node
    // (`tyref_ref_pointee_value_type`), not `TyRef::Dedup`. Follow it
    // before matching Scalar so the pointee stays Signed and
    // `retype_word` emits `intmask` (`cast_uint_to_int`) after
    // `ll_slice_getitem_fast_i`.
    let Some(resolved) = tyref_node(ty, llbc) else {
        return ValueType::Ref(None);
    };
    let value = strip_ty_indirections(resolved, llbc).unwrap_or(resolved);
    // `()` is `lltype.Void` (`history.py` `getkind`). Charon serializes
    // it as an empty Tuple ADT; painting that `Ref` interned `SomeTuple`
    // and `map_err` of `Result<(), E>` joined Tuple ∪ OsError
    // (`native_result`, `exceptiontransform.py` `unit_ok`).
    if is_unit_type(ty, llbc) {
        return ValueType::Void;
    }
    // Primitive shapes Charon emits inline.  The literal-type schema
    // splits across two forms:
    //
    //   - atom: `{"Scalar": "Bool"}`, `{"Scalar": "Char"}`.
    //   - object: `{"Scalar": {"Integer": {"Signed": "Isize"}}}`,
    //     `{"Scalar": {"Integer": {"Unsigned": "Usize"}}}`,
    //     `{"Scalar": {"Float": "F64"}}`.
    if let Some(obj) = value.as_object()
        && let Some(scalar) = obj.get("Scalar")
        && let Some(kind) = scalar_value_type(scalar)
    {
        return kind;
    }
    // A trait associated-type projection (`Self::Truth`) has no
    // representation of its own — it is whatever the selected impl binds
    // it to.  The decl-level type cannot name that, but with exactly ONE
    // impl of the trait in this LLBC the binding is recoverable, which is
    // the same walk `charon_type_value_to_ast_string` already performs for
    // the rendered form (`resolve_trait_assoc_type_value`).
    //
    // Resolving it HERE is what keeps one projection in one register bank
    // across the whole program.  A *required* trait method is lowered from
    // the impl, where `Self` is concrete and the projection is already the
    // bound type; a *provided* default body with no override is lowered
    // from the trait, where it is not.  Without this arm the two spellings
    // of the same value disagree on its bank — a caller reaches
    // `concrete_truth_as_bool(_, truth)` wanting `i` and
    // `record_branch_guard(_, truth, ..)` wanting `r`, and no kind for the
    // caller's variable satisfies both.
    if let Some(resolved) = trait_assoc_projection_target(value, llbc) {
        return tyref_to_value_type_with(
            &resolved,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
    }
    // A borrow hides the projection: `&Self::Anchor` is a `Ref` whose
    // pointee is the associated type.  `trait_assoc_projection_target`
    // only sees a top-level `TraitType`. Recurse into the binding so
    // `tyref_is_anchor` paints the frame Ref before the transparent
    // peel of that host word; any other transparent wrapper still
    // types as its field, matching the by-value arm.
    if let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc))
        && let Some(resolved) = trait_assoc_projection_target(node, llbc)
    {
        if frame_anchor::tyref_is_anchor(&resolved, llbc)
            || frame_anchor::tyref_is_option_of_anchor(&resolved, llbc)
        {
            return tyref_to_value_type_with(
                &resolved,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            );
        }
        if let Some(inner) = tyref_transparent_inner_value_type(
            &resolved,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ) {
            return inner;
        }
    }
    // RPython `history.getkind` classifies `Ptr(FuncType)` through the raw
    // pointer arm, hence as `int`.  Charon's equivalent is a top-level
    // `FnPtr`: it is the machine address that `FunctionReprBase.call` feeds
    // to `indirect_call`, not a GC reference.  Keeping it in the Ref bank
    // makes `jtransform.handle_regular_indirect_call` spell the otherwise
    // impossible `int_guard_value/r` and gives every following residual call
    // a Ref funcptr operand (`residual_call_*/r...`).
    if type_node_is_fn_ptr(value, llbc) {
        return ValueType::Int;
    }
    // A `Vec` of one-word items is the address of its raw `{ptr, len, cap}`
    // header (`RustVecRepr`, kind `int`), not a GC reference.
    if tyref_rust_vec_item_kind(ty, llbc).is_some() {
        return ValueType::Int;
    }
    // A densely numbered fieldless enum gives `Option<E>` a scalar niche
    // representation.  The whole Option therefore lives in the Int bank;
    // it is not an aggregate reference.
    if tyref_option_fieldless_niche(ty, llbc).is_some() {
        return ValueType::Int;
    }
    // `Option<NonZero*>` stores `None` as the zero the integer forbids.
    // The word is that integer's own bank: unsigned `NonZeroU*` stays
    // `Unsigned`, so `None` is `ConstUInt(0)` and does not join a signed int.
    if let Some(kind) = option_nonzero_word_kind(ty, llbc) {
        return kind;
    }
    // `Option<fn(..)>` is the nullable `Ptr(FuncType)`: one raw machine
    // address, `None` being the null function pointer. `history.getkind`
    // puts `Ptr(FuncType)` in the int bank (the bare `FnPtr` arm above).
    // Leaving the Option in the Ref bank emits `is_(opt:Ref, null:Int)`.
    if tyref_option_payload_is_fn_ptr(ty, llbc) {
        return ValueType::Int;
    }
    // Non-`Literal` (ADT / pointer / tuple) shapes only. Atomic wrappers
    // type as their inner value, including signedness. Checked after the
    // cheap `Literal` fast-path so primitive operands never pay the lookup.
    if let Some(inner) =
        tyref_atomic_inner_value_type(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
    {
        return inner;
    }
    // Std `Ref` / `RefMut` / `RefCell` (`tyref_std_cell_payload_value_type`):
    // a pointer-valued `value` (`Ref` / `RefMut`, `NonNull<T>`) and a
    // spelling no artefact published intern rows for occupy T's bank. A
    // cell whose harvested `value` holds T inline (`RefCell`) is the cell
    // class, so `RefCell::borrow` FieldRead of `value` resolves on the cell.
    // Layout is [`std_cell_layout_present`] on harvested intern rows
    // (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`).
    if let Some(inner) = tyref_std_cell_payload_value_type(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return inner;
    }
    // `rstring.py` `StringBuilder` is `SomeStringBuilder`, not the word its
    // one-field Rust struct wraps; checked before the transparent peel.
    if tyref_is_string_builder(ty, llbc) {
        return ValueType::StringBuilder;
    }
    // A `FrameAnchor` value is the frame it was handed (`new` / `from_raw`
    // / `frame_anchor_push`). The host type is a transparent depth word;
    // intercept before that peel so every graph agrees on Ref, including
    // `&FrameAnchor` and `Option<FrameAnchor>` parameters.
    if frame_anchor::tyref_is_anchor(ty, llbc)
        || frame_anchor::tyref_is_borrow_of_anchor(ty, llbc)
        || frame_anchor::tyref_is_option_of_anchor(ty, llbc)
    {
        return ValueType::Ref(frame_anchor::frame_class_root(llbc, tombstoned));
    }
    // A compiler env (`TypeDeclSrc::Closure`) is the struct of its
    // upvars (`description.py` `FunctionDesc`, `rpbc.py` frozen PBC).
    // rustc may emit a one-field `repr(transparent)` layout around
    // capture 0; peeling that word intern's a different ClassDef (or
    // none) and `self.__pos_0` walls on a classdef-less `SomeInstance`.
    // Intern uses the same [`class_identity_spelling`] ordinary structs
    // use. Identify the env by `src`, never by the shared `closure` /
    // `closure#N` leaf.
    if tyref_is_closure_env(ty, llbc) {
        return ValueType::Ref(tyref_input_class_root(ty, llbc, tombstoned, struct_fields));
    }
    // A `repr(transparent)` GC handle keeps the wrapper's class. The
    // handle intern's as a subclass of `Deref::Target` (`error::PyError`
    // under `error::PyErrorObject`); painting the target made getattr of
    // the handle's `.0` / a `MutRef<Handle>.value` resolve on the payload.
    if transparent_deref_target_class(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    )
    .is_some()
        && let Some(root) = tyref_node(ty, llbc)
            .and_then(|node| strip_ty_wrappers(node, llbc))
            .and_then(|node| adt_node_class_root_identity(node, llbc, tombstoned))
    {
        return ValueType::Ref(Some(root));
    }
    // A transparent one-field struct has the same low-level value shape as
    // its field. Charon records the representation in `TypeDecl.layout`, so
    // preserve the field's register bank instead of treating the wrapper as
    // a GC reference. A non-transparent by-value integer newtype
    // (`VersionTag(u64)`) is the same word: `history.getkind` / `call.py`
    // `getcalldescr` read that lltype off the value, not a Ref wrapper.
    if let Some(inner) = tyref_transparent_inner_value_type(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return inner;
    }
    // `OpArg` and compiler-core's `newtype_oparg!` wrappers are transparent
    // `u32` bytecode operands.  Their dependency declarations are opaque in
    // interpreter LLBC, so model the exact upstream family as unsigned
    // integers (`tyref_is_oparg`).  This is not merely a register-bank
    // choice: `SomeInteger(unsigned=True)` carries the non-negative fact
    // through annotation, which is required when an oparg-derived count is
    // passed to a `u32`/`usize` helper.
    if tyref_is_oparg(ty, llbc) {
        return ValueType::Unsigned;
    }
    // A fieldless (C-like) enum is represented by-value as its
    // discriminant integer — RPython has no enum type; a fieldless enum
    // is a named `int` (`SomeInteger`).  Model it as `Int` so the value
    // lives in the int register bank at every site (param, field read,
    // construction, `Discriminant` read): `Rvalue::Discriminant` then
    // aliases the int directly instead of reading a `__discriminant`
    // field off an aggregate `Ref` base whose enum has no rtype clsfield.
    // Rust's default discriminant is `isize` (Signed); Charon's physical
    // tag width may spell `u8` for layout, but the annotation stays
    // Signed so a getattr of the field and a parameter of the same enum
    // compare as one integer kind.
    if tyref_is_fieldless_enum_free(ty, llbc) {
        return ValueType::Int;
    }
    // "At every site" above includes a BORROW of such an enum: `Rvalue::Ref`
    // is the identity on a value that is already its own tag, so `&E` carries
    // no representation of its own and a `fn f(&self)` method on `E` receives
    // the int.  Without this arm the enum is `Int` by value and `Ref(None)`
    // through a borrow, and the `Rvalue::Discriminant` fold above — which
    // tests the place TYPE (the pointee, a fieldless enum) and then aliases
    // the place VALUE (which `resolve_place` collapses a `Deref` out of) —
    // hands a ref-kinded operand to a `SwitchInt`, which
    // `codewriter/flatten.rs` rejects outright (`switch exitswitch must be
    // int`).  `match self { .. }` on a C-like enum is the shape that hits it.
    if tyref_is_borrowed_fieldless_enum_free(ty, llbc) {
        return ValueType::Int;
    }
    // A borrow of a one-integer tuple struct is that integer (`rint.py`
    // `IntegerRepr` has no field). `Rvalue::Ref` aliases the word, so
    // `write_i64(&mut self, value)` / `finish(&self)` receive the Int
    // word. A GCREF self plus the key is `InlineCallIntArityMismatch`.
    if let Some(inner) = tyref_borrowed_integer_newtype_value_type(ty, llbc, gc_struct_ids) {
        return inner;
    }
    // `is_none` / `is_some` take `&self`. The borrow is identity on a
    // one-word Option (null pointer / niche), so that `&Option<P>` uses
    // the same paint as `Option<P>`. A tagged multi-word Option is an
    // aggregate: `&Option<P>` is a real pointer (`ty_is_raw_address`).
    // `Option<NonZero<_>>` is an integer niche: an ordinary
    // `&Option<NonZero<_>>` parameter stays a pointer
    // (`option_nonzero_word_kind_deref_receiver` peels only the
    // Discriminant place).
    if let Some(option_ty) = tyref_shared_borrow_option_pointee(ty, llbc)
        && option_nonzero_word_kind(&option_ty, llbc).is_none()
        && !ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
    {
        return tyref_to_value_type_with(
            &option_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
    }
    // `llmemory.py` `GCREF = Ptr(GcOpaqueType('GCREF'))`. `history.py`
    // `getkind` of a `Ptr` with `_gckind != 'raw'` is `'ref'`. Classify
    // before VOIDP / declared-raw so a Foreign Opaque `*mut GCREFOpaque`
    // cannot fall into the int bank.
    if tyref_is_gcref_spelling(ty, llbc) {
        return ValueType::Ref(None);
    }
    // `rffi.py` `VOIDP` / `VOIDPP`. `history.py` `getkind` of a raw `Ptr`
    // is `'int'`. `*mut u8` stays `Ref` (GC byte erasure); `c_void` is
    // never that erasure.
    if raw_c_void_ptr_bank(ty, llbc).is_some() {
        return ValueType::Int;
    }
    if ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
        return ValueType::Int;
    }
    // A one-word pointer to a flavor-raw ADT (`rclass.py getgcflavor`)
    // stays `Ref(Some(root))` so the annotator seeds `SomeInstance`
    // and `valuetype_to_concrete_for_legacy` can still map it to
    // Signed. Storage-raw already returned Int above.
    if let Some(root) =
        flavor_raw_pointer_class_root(ty, llbc, tombstoned, raw_alloc_flavor_structs)
    {
        return ValueType::Ref(Some(root));
    }
    // A `str`/`Wtf8`/`Wtf8Buf` value is the single immutable rpy_string in
    // the value model (`tyref_is_string_value`). The exactly-one-raw-pointer
    // form is the same translated value for pyre's owning storage spelling:
    // both `malloc_raw(Wtf8Buf)` and `gc_alloc_storage_box(Wtf8Buf)` return
    // `*mut Wtf8Buf`. Preserve `SomeString` on the return/phi as well as on
    // the struct field; otherwise the GC-box success arm injects a nominal
    // `SomeInstance(Wtf8Buf)` and generalizes `_utf8` away from its
    // `StringRepr`.
    //
    // A Rust-heap `String` is a `{cap, ptr, len}` header, not rstr `STR`
    // (`{hash, chars}`). Painting it `ValueType::Str` makes `ll_str` identity
    // and `pair(StringRepr, StringRepr).rtype_add` → `ll_strconcat` consume
    // that header as a GC string. `PathBuf` / `OsString` intern as `s_Str0`
    // (`rpath.py` `_posix_rnormpath`) and take the same `Ref` paint so the
    // owned header is not concatenated; `valuetype_to_someshell` shells the
    // str-family class root as `SomeString`.
    if tyref_is_rust_heap_string(ty, llbc) || tyref_is_os_path_family(ty, llbc) {
        return ValueType::Ref(tyref_class_root_with(ty, llbc, tombstoned));
    }
    if tyref_is_u8_window(ty, llbc) {
        return ValueType::Int;
    }
    // `alloc::borrow::Cow<str-family>` is rstr (`unicodehelper.py
    // str_decode_utf8` returns a plain str). Painting the ADT as a
    // payload enum seeds `SomeInstance(borrow::Cow)` which cannot
    // union with the SomeString `from_utf8_lossy` already stamps
    // (`stamp_as_rstr_str`). `Cow<[u8]>` is not this family.
    if tyref_is_string_value(ty, llbc)
        || tyref_raw_ptr_pointee_is_string_value(ty, llbc)
        || tyref_is_option_of_string_value(ty, llbc)
        || tyref_is_cow_str(ty, llbc)
    {
        return ValueType::Str;
    }
    if let Some(paint) = tyref_niche_option_payload_paint(ty, llbc, tombstoned) {
        return paint;
    }
    // `Option<Never>` / `Option<Infallible>` / `Option<!>` is
    // `lltype.Void` (`VoidRepr`): one inhabitant (`None`) and no bytes.
    // Classify before `tyref_payload_enum_class_root_with` paints the
    // residual `Ref(Some("option::Option<Never>"))`.
    if tyref_is_option_of_uninhabited(ty, llbc) {
        return ValueType::Void;
    }
    // A pointer-niche Option is the payload word, not the Option enum
    // class (`model.py` `SomeObject.noneify`). Name the pointee so dest
    // intern's `SomePtr` of that owner (`by_value_payload_annotation`)
    // rather than the tagged `Option<T>` class `tyref_to_ast_string`
    // would strip `&` onto. Residual collection keeps the Option
    // spelling (`foreign_opaque_method_result_valuetype`) so intern
    // can noneify (`Bookkeeper::niche_option_gc_payload_annotation`).
    if tyref_is_niche_option(ty, llbc)
        && let Some(root) = niche_option_pointee_class_root(ty, llbc, tombstoned)
    {
        return ValueType::Ref(Some(root));
    }
    // A payload-carrying enum (any variant has a non-ZST field) is a
    // `SomeInstance` of its interned enum-base classdef.  Fieldless
    // (C-like) enums are already `Int` above; a mixed enum would
    // otherwise fall through to `Ref(None)` and
    // `valuetype_to_someshell(Ref)` would seed `SomeInstance(classdef=None)`,
    // which `union(Instance, Instance)` absorbs over every typed variant.
    //
    // `ValueType::Str` is the same kind of precise paint (a string field
    // must not seed the classdef-less `Ref` shell).  Enums intern through
    // `ClassDef` like structs, so the existing `Ref(Some(root))` carrier
    // is the paint: the intern key is the same class root
    // `Input.class_root` and `getuniqueclassdef_for_struct_root` already
    // consume (`tyref_class_root` → `adt_node_class_root`, the ADT leaf
    // plus a per-instantiation suffix when the head splits).
    // `InstanceRepr.rtype_getattr` (`rclass.rs`) then reads
    // `__discriminant` off that interned base; a classdef-less root
    // falls to `getclsfield`, which is the upstream path — do not
    // synthesize a tag there.
    if let Some(root) = tyref_payload_enum_class_root_with(ty, llbc, tombstoned) {
        return ValueType::Ref(Some(root));
    }
    // A `RawPtr` / `Ref` of a registered GC struct is `SomeInstance` of
    // that classdef (`rclass.py` `getinstancerepr`). `ty_is_raw_address`
    // already returned Int for a declared-Raw / primitive address. A
    // class-root-less GC word (`GCREFOpaque`, `*mut u8`) stays `Ref(None)`.
    if let Some(root) = registered_gc_ptr_class_root_with(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return ValueType::Ref(Some(root));
    }
    // `RootScope.save_point` is the shadow-stack depth word
    // (`shadowstack.py` `root_stack_top`). `history.py` `getkind` of a
    // raw `Ptr` / `llmemory.Address` is int.
    if tyref_is_rootscope_word(ty, llbc, tombstoned, gc_struct_ids) {
        return ValueType::Int;
    }
    ValueType::Ref(None)
}

/// Per-artefact inputs of [`tyref_to_value_type`]: the declared GC struct ids and the
/// `_alloc_flavor_ = raw` structs. Both depend only on the artefact.
pub(in crate::front::mir) struct ValueTypeInputs {
    pub(in crate::front::mir) gc_struct_ids: std::collections::HashSet<majit_ir::descr::StructId>,
    pub(in crate::front::mir) raw_alloc_flavor_structs: std::collections::HashSet<String>,
}

/// Values derived from one artefact and reused across queries; stored in `Llbc::derived`,
/// which `Llbc::type_decls_mut` drops.
#[derive(Default)]
pub(in crate::front::mir) struct LlbcDerived {
    pub(in crate::front::mir) value_type_inputs: std::sync::OnceLock<ValueTypeInputs>,
    pub(in crate::front::mir) struct_decls_by_owner: std::sync::OnceLock<StructDeclsByOwner>,
    /// `_exception_class_<Enum>` hints visible while lowering this artefact.
    /// The production frontend seeds the program-wide set in dependency
    /// order (earlier artefacts, then this artefact's own markers) before
    /// any query. Paint and registration read that set. An artefact that
    /// is never seeded computes its own harvest on first read.
    exception_class_hints: std::sync::OnceLock<Vec<crate::front::llbc_hints::ExceptionClassHint>>,
    /// Class root of the unique `PyFrame` pointee `FrameAnchor::new` takes.
    pub(in crate::front::mir) frame_class_root: std::sync::OnceLock<Option<String>>,
    /// FunDecl paths whose artefact-local `oopspec_*` marker consts spell
    /// `jit.*`. Built from this `Llbc`'s global decls.
    pub(in crate::front::mir) oopspec_fn_paths:
        std::sync::OnceLock<std::collections::HashSet<String>>,
    /// Duplicate-leaf tombstones of this artefact. Computed on first use.
    pub(in crate::front::mir) tombstoned_leaves:
        std::sync::OnceLock<std::collections::HashSet<String>>,
    /// Decoded marker-const strings. The payload is a property of the artefact.
    global_marker_strs:
        std::sync::Mutex<std::collections::HashMap<u64, Option<std::sync::Arc<str>>>>,
    /// `(impl_key, trait_leaf)` pairs of `DynImplVtableDesc` statics
    /// (`register_dyn_impl_vtable!`). An Unsize `ConstVtable` is
    /// emitted only when this set contains the pair by exact
    /// equality (`rclass.py` `getvtable` / `OBJECT.typeptr`).
    pub(in crate::front::mir) registered_dyn_impl_vtables:
        std::sync::OnceLock<Vec<(String, String)>>,
    /// `(impl_key, trait_leaf, method)` whose vtable slot is the trait
    /// default body (`TraitDecl.methods[].default` / a `TraitImpl`
    /// row that did not override). `CallControl.graphs_from` /
    /// `getfunctionptr(graph)` share that graph across subclasses.
    pub(in crate::front::mir) inherited_dyn_impl_methods:
        std::sync::OnceLock<Vec<(String, String, String)>>,
    pub(in crate::front::mir) fnptr_field_families:
        std::sync::OnceLock<Vec<(String, String, String)>>,
    /// `(overrides, plain)` of the EvalFn family (`discover_eval_hook_families`).
    pub(in crate::front::mir) eval_hook_families: std::sync::OnceLock<(Vec<String>, Vec<String>)>,
    /// `(ItemMeta::name_path, <…> suffix)` of a harvested-foreign generic
    /// struct that has exactly one Instantiated TypeDecl copy and one
    /// collected use-site instantiation. Empty-args TyRefs of that
    /// template share this class object (`bookkeeper.py`
    /// `getuniqueclassdef`).
    unique_foreign_struct_instantiation: std::sync::OnceLock<Vec<(String, String)>>,
    /// `_immutable_fields_` of this artefact (`harvest_immutable_fields_from_llbcs`).
    immutable_fields: std::sync::OnceLock<super::ImmutableFieldsTable>,
    /// Adt nodes collected from this artefact's TypeDecls, signatures, and
    /// FunDecl bodies for foreign generic struct instantiations. Spelling
    /// the suffix still takes the caller's tombstone set.
    pub(in crate::front::mir) foreign_generic_adt_nodes:
        std::sync::OnceLock<Vec<(u64, serde_json::Map<String, serde_json::Value>)>>,
    /// `(foreign_body_roots, foreign_callables)` of this artefact's local
    /// body-carrying FunDecls.
    pub(in crate::front::mir) body_crate_notes:
        std::sync::OnceLock<(Vec<String>, Vec<(String, String)>)>,
    /// `lltype.py` `GcArray(OF)`: item `TypeDecl.def_id` to the wrappers
    /// that inline it as `{integer, [T; 0]}`. Built once per artefact.
    /// A caller's declared-GC set is applied at the query
    /// (`type_decl_is_gcarray_item`, `struct_id_is_declared_gc`), not
    /// stored here.
    gcarray_item_wrappers: std::sync::OnceLock<
        std::collections::HashMap<u64, Vec<(majit_ir::descr::StructId, String)>>,
    >,
    /// Result of `decl_has_unsized_pointee_field` per (type decl id, substitution);
    /// the type table is immutable after parse.
    unsized_pointee_field:
        std::sync::Mutex<indexmap::IndexMap<(u64, Vec<crate::pipeline::TyShape>), bool>>,
}

pub(in crate::front::mir) fn llbc_derived(llbc: &Llbc) -> &LlbcDerived {
    llbc.derived(LlbcDerived::default)
}

pub(crate) fn unsized_pointee_field_memo(
    llbc: &Llbc,
) -> &std::sync::Mutex<indexmap::IndexMap<(u64, Vec<crate::pipeline::TyShape>), bool>> {
    &llbc_derived(llbc).unsized_pointee_field
}

pub(in crate::front::mir) fn artefact_immutable_fields(
    llbc: &Llbc,
) -> &super::ImmutableFieldsTable {
    llbc_derived(llbc).immutable_fields.get_or_init(|| {
        crate::front::llbc_hints::harvest_immutable_fields_from_llbcs(std::slice::from_ref(llbc))
    })
}

/// Memoize [`crate::front::llbc_hints::global_marker_str`] per global def id.
/// The decoded string does not depend on later `register_*` / `set_*` calls.
pub(crate) fn cached_global_marker_str(
    llbc: &Llbc,
    def_id: u64,
    compute: impl FnOnce() -> Option<String>,
) -> Option<String> {
    let cache = &llbc_derived(llbc).global_marker_strs;
    {
        let guard = cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(hit) = guard.get(&def_id) {
            return hit.as_ref().map(|s| s.to_string());
        }
    }
    let value = compute();
    let mut guard = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard
        .entry(def_id)
        .or_insert_with(|| value.clone().map(std::sync::Arc::from));
    value
}

pub(in crate::front::mir) fn value_type_inputs(llbc: &Llbc) -> &ValueTypeInputs {
    llbc_derived(llbc)
        .value_type_inputs
        .get_or_init(|| ValueTypeInputs {
            gc_struct_ids: harvest_declared_gc_facts(llbc).gc_struct_ids(),
            raw_alloc_flavor_structs: crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(
                std::slice::from_ref(llbc),
            ),
        })
}

pub(in crate::front::mir) fn tyref_to_value_type(ty: &TyRef, llbc: &Llbc) -> ValueType {
    let inputs = value_type_inputs(llbc);
    tyref_to_value_type_with(
        ty,
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        None,
    )
}

/// Register-bank kind of the value behind a Charon reference destination.
///
/// `Index::index` and `IndexMut::index_mut` expose `&T` / `&mut T`, but their
/// devirtualized flow operation is RPython's `getarrayitem`, whose result is
/// `T`. Preserve that distinction instead of banking the reference wrapper
/// itself as a GC ref.
pub(in crate::front::mir) fn tyref_deref_value_type_with(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ValueType {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc)) else {
        return ValueType::Ref(None);
    };
    tyref_to_value_type_with(
        &TyRef::Other(node.clone().into()),
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    )
}

/// The register bank of a raw address field. A raw `*u8` is CCHARP in
/// any owner (`rffi.py` `CCHARP`); a raw owner's `*mut i8` is `'int'`
/// (`history.py` `getkind` of a raw `Ptr`). Shared by the field read, the
/// field write and a cast of the read value, so all three agree.
pub(in crate::front::mir) fn raw_field_address_value_type(
    place_ty: &TyRef,
    field_ty: &TyRef,
    owner_declared_gc: Option<bool>,
    llbc: &Llbc,
) -> Option<ValueType> {
    // `rffi.py` `CCHARP`: a raw `*u8` field is CCHARP in any owner,
    // Int-banked so overlay Signed keeps the stamp.
    if let Some(ccharp) =
        raw_u8_ccharp_bank(place_ty, llbc).or_else(|| raw_u8_ccharp_bank(field_ty, llbc))
    {
        return Some(ccharp);
    }
    if let Some(voidp) =
        raw_c_void_ptr_bank(place_ty, llbc).or_else(|| raw_c_void_ptr_bank(field_ty, llbc))
    {
        return Some(voidp);
    }
    // `history.py` `getkind` of a raw `Ptr` to a non-byte primitive is
    // `'int'`. Kept out of [`tyref_to_value_type_with`]: an items-base
    // adapter spells the same `*mut i64` and must stay the GC header
    // (`typed_array_base_call_stays_ref`).
    if let Some(raw) = raw_scalar_address_value_type(place_ty, llbc)
        .or_else(|| raw_scalar_address_value_type(field_ty, llbc))
    {
        return Some(raw);
    }
    // Same raw-owner gate as [`fat_part_value_type`] / `field_spelling_lltype`.
    // `tyref_scalar_pointee_value_type` leaves a raw `*mut i8` as the
    // erased GCREF spelling; only a raw owner banks that word as `'int'`.
    if owner_declared_gc == Some(false)
        && (tyref_is_raw_byte_ptr(place_ty, llbc) || tyref_is_raw_byte_ptr(field_ty, llbc))
    {
        return Some(ValueType::Int);
    }
    None
}

/// Register-bank kind of an ADT field read.
///
/// Prefers the place's post-projection type (generic substitution is
/// already applied there).  A shell variant peels a shared borrow of a
/// primitive the way [`tyref_enum_payload_value_type`] does.  A closure-env
/// field whose declared type is that same borrow, or a borrow of a
/// `repr(transparent)` scalar wrapper, is the integer too: the
/// body reads the capture through the borrow as a scalar (`Rvalue::Ref`
/// aliases the referent, `resolve_place` collapses `Deref`, and
/// `Ptr(Signed)` does not exist), so a captured `&usize` is the `usize`.
/// Without the peel the field stays `Ref` and a later `int_add` assembles
/// as `int_add/ri>i`.  An ordinary struct's `&P` field is a pointer the
/// program stores and compares, so it keeps the Ref bank.
///
/// A raw `*u8` field is CCHARP in any owner; a raw owner's
/// (`owner_declared_gc == Some(false)`) `*mut i8` field is an address:
/// `history.py` `getkind` of a raw `Ptr` is `'int'`. [`fat_part_value_type`]
/// (`FatData` of a raw owner) and `field_spelling_lltype`
/// (`parent_gckind == Raw` → `Address`) apply the same gate.
pub(in crate::front::mir) fn adt_field_read_value_type(
    place_ty: &TyRef,
    field_ty: &TyRef,
    container_is_enum: bool,
    owner_is_closure_env: bool,
    owner_declared_gc: Option<bool>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ValueType {
    if let Some(raw) = raw_field_address_value_type(place_ty, field_ty, owner_declared_gc, llbc) {
        return raw;
    }
    let declared = if container_is_enum {
        tyref_enum_payload_value_type(
            place_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )
    } else {
        tyref_to_value_type_with(
            place_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )
    };
    match declared {
        ValueType::Ref(None) => {
            if owner_is_closure_env
                && let Some(peeled) =
                    tyref_shared_borrow_primitive_value(field_ty, llbc, struct_fields)
                        .or_else(|| {
                            tyref_shared_borrow_primitive_value(place_ty, llbc, struct_fields)
                        })
                        .or_else(|| {
                            [field_ty, place_ty].into_iter().find_map(|ty| {
                                tyref_is_borrowed_transparent_scalar(
                                    ty,
                                    llbc,
                                    tombstoned,
                                    gc_struct_ids,
                                    raw_alloc_flavor_structs,
                                    struct_fields,
                                )
                                .then(|| {
                                    tyref_transparent_inner_value_type(
                                        ty,
                                        llbc,
                                        tombstoned,
                                        gc_struct_ids,
                                        raw_alloc_flavor_structs,
                                        struct_fields,
                                    )
                                })
                                .flatten()
                            })
                        })
            {
                return peeled;
            }
            if closure_env_field_is_cell_address(owner_is_closure_env, field_ty, llbc).is_some() {
                // Declared field type is the cell-address source of truth;
                // the place overlay is not a second exclusive-borrow test.
                // `history.getkind` of a raw Ptr is `'int'`.
                return ValueType::Int;
            }
            // A by-value raw struct such as `Position` is not a GC
            // pointer. `getkind` of that word is int, so the load is
            // `getfield_raw_i`. A mutable `getfield_raw_r` is refused.
            if tyref_is_raw_value(place_ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
                || tyref_is_raw_value(field_ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
            {
                return ValueType::Int;
            }
            // A captured / variant `&Raw` is the same interior pointer
            // (`tyref_is_raw_value` declines a pointer). Intern ROW is
            // `*mut T`; dest overlay `Ref(None)` unioned Instance with
            // that SomePtr (`history.getkind` of `Ptr`).
            if (tyref_is_raw_storage_borrow(
                place_ty,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
            ) || tyref_is_raw_storage_borrow(
                field_ty,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
            )) && flavor_raw_pointer_class_root(
                place_ty,
                llbc,
                tombstoned,
                raw_alloc_flavor_structs,
            )
            .is_none()
                && flavor_raw_pointer_class_root(
                    field_ty,
                    llbc,
                    tombstoned,
                    raw_alloc_flavor_structs,
                )
                .is_none()
            {
                return ValueType::Int;
            }
            tyref_to_value_type_with(
                field_ty,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            )
        }
        resolved => resolved,
    }
}

/// Register-bank kind of a tuple `__pos_N` read.
///
/// `place_ty` is the post-projection element. A raw pointer to a non-byte
/// primitive is the address (`history.py` `getkind` of a raw `Ptr`,
/// [`raw_scalar_address_value_type`]); `Ref(None)` would make `raw_load`
/// of `slots().0` (`*mut usize`) see `SomeInstance`.
pub(in crate::front::mir) fn tuple_element_field_value_type(
    place_ty: &TyRef,
    element_ty: Option<TyRef>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ValueType {
    if let Some(ccharp) = raw_u8_ccharp_bank(place_ty, llbc).or_else(|| {
        element_ty
            .as_ref()
            .and_then(|ty| raw_u8_ccharp_bank(ty, llbc))
    }) {
        return ccharp;
    }
    if let Some(raw) = raw_scalar_address_value_type(place_ty, llbc).or_else(|| {
        element_ty
            .as_ref()
            .and_then(|ty| raw_scalar_address_value_type(ty, llbc))
    }) {
        return raw;
    }
    match tyref_to_value_type_with(
        place_ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        ValueType::Ref(None) => element_ty
            .map(|ty| {
                tyref_enum_payload_value_type(
                    &ty,
                    llbc,
                    tombstoned,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    struct_fields,
                )
            })
            .unwrap_or(ValueType::Ref(None)),
        ty => ty,
    }
}

/// The owner a closure env's `call_once` graph is registered under: the
/// env type's name path without its crate, the same key
/// `impl_method_owner_for_fundecl` stamps on the impl's `self_ty_root`.
pub(in crate::front::mir) fn closure_env_call_once_owner(td: &TypeDecl) -> String {
    td.item_meta.name_path_stripped().to_string()
}

/// Byte compared in a predicate body of the form `item == c`.
pub(in crate::front::mir) fn const_eq_u8_in_unstructured(
    llbc: &Llbc,
    body: &Unstructured,
) -> Option<u8> {
    let mut found = None;
    for bb in body.body() {
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(_, Rvalue::BinaryOp(op, lhs, rhs))) = stmt.stmt_kind_ref()
            else {
                continue;
            };
            if binop_label(op).ok()?.as_str() != "eq" {
                continue;
            }
            let Some(byte) = operand_const_u8(llbc, lhs).or_else(|| operand_const_u8(llbc, rhs))
            else {
                continue;
            };
            match found {
                None => found = Some(byte),
                Some(prev) if prev == byte => {}
                Some(_) => return None,
            }
        }
    }
    found
}

pub(in crate::front::mir) fn operand_const_u8(llbc: &Llbc, op: &Operand) -> Option<u8> {
    let Operand::Const(value) = op else {
        return None;
    };
    match decode_constant(llbc, value).ok()? {
        DecodedConst::Int(n) => u8::try_from(n).ok(),
        DecodedConst::UInt(n) => u8::try_from(n).ok(),
        DecodedConst::UniChar(c) => u8::try_from(c).ok(),
        _ => None,
    }
}

/// Whether `td` is a compiler-generated closure environment.
///
/// Charon stamps those with `src: { Closure: … }`; ordinary ADTs are
/// `"Normal"`.  Identified from that origin, never from the `closure` /
/// `closure#N` name leaf.
pub(in crate::front::mir) fn type_decl_is_closure_env(td: &TypeDecl) -> bool {
    matches!(td.src, TypeDeclSrc::Closure(_))
}

/// Whether `fd` is the compiler-generated body of a closure env.
///
/// The first input is `TypeDeclSrc::Closure` whose `closure_body_id` is
/// this FunDecl. Not a name gate: Charon stamps that origin on the env,
/// and the body id is the FunDecl the FnOnce rewrite DirectCalls.
pub(in crate::front::mir) fn fun_decl_is_closure_body(llbc: &Llbc, fd: &FunDecl) -> bool {
    let Some(ty) = fd.signature.inputs.first() else {
        return false;
    };
    let Some(td) = tyref_node(ty, llbc)
        .and_then(|node| strip_ty_wrappers(node, llbc))
        .and_then(adt_node_def_id)
        .and_then(|id| llbc.type_by_id(id))
    else {
        return false;
    };
    match &td.src {
        TypeDeclSrc::Closure(info) => info.closure_body_id == Some(fd.def_id),
        _ => false,
    }
}

/// Intern key and FieldRead owner of a compiler env.
///
/// One spelling for [`tyref_input_class_root`], [`struct_copy_owner_keys`],
/// and [`Lowering::resolve_adt_field`]. [`class_identity_spelling`] of the
/// TypeDecl path: for `getattr_surrogate::closure#2` the leaf is tombstoned
/// and stripping is not the leaf, so this is the crate-stripped path
/// (`baseobjspace::getattr_surrogate::closure#2`). Identify by
/// [`TypeDeclSrc::Closure`].
pub(in crate::front::mir) fn closure_env_class_identity(
    td: &TypeDecl,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    class_identity_spelling(&td.item_meta.name_path_str(), tombstoned)
}

/// A compiler-synthesised tuple, `str`, or `Box` declaration. Its `TypeDecl`
/// exists so type refs can name it by id; it is not a user struct.
pub(in crate::front::mir) fn type_decl_is_builtin_adt(td: &TypeDecl) -> bool {
    matches!(td.src, TypeDeclSrc::Builtin(_))
}

/// Whether `ty` resolves to a closure-env ADT, after peeling reference
/// wrappers so a `&self` receiver answers the same as a by-value one.
pub(in crate::front::mir) fn tyref_is_closure_env(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_wrappers(node, llbc))
        .and_then(adt_node_def_id)
        .and_then(|def_id| llbc.type_by_id(def_id))
        .is_some_and(type_decl_is_closure_env)
}

pub(in crate::front::mir) fn tyref_shared_borrow_primitive_value(
    ty: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ValueType> {
    let pointee = tyref_shared_borrow_primitive_pointee(ty, llbc)?;
    let inputs = value_type_inputs(llbc);
    Some(tyref_to_value_type_with(
        &TyRef::Other(pointee.clone().into()),
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    ))
}

/// Primitive scalar node of `ty`, or of a `repr(transparent)` wrapper
/// whose unique non-ZST field is that primitive (`Wrap(i64)`). A
/// transparent GCREF newtype is not a primitive and stays out.
///
/// Instance generics are substituted through
/// [`type_node_peel_one_transparent_field`]; nested transparent wrappers
/// (`Outer(Wrap(i64))`) peel until a Scalar. A borrow is not a primitive
/// (`strip_ty_indirections` leaves `Ref` in place).
///
/// [`tyref_transparent_inner_value_type`] answers the register bank
/// (and the external-scalar table); this is the Charon Scalar node
/// the cell descr / exclusive-borrow pointee need.
pub(in crate::front::mir) fn tyref_primitive_or_transparent_primitive_node(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    let mut current = tyref_node(ty, llbc)?.clone();
    for _ in 0..8 {
        if let Some(prim) = tyref_primitive_node(&current, llbc) {
            return Some(prim.clone());
        }
        let inner = {
            let stripped = strip_ty_indirections(&current, llbc).unwrap_or(&current);
            type_node_peel_one_transparent_field(stripped, llbc)?
        };
        current = inner;
    }
    None
}

/// Pointee of an exclusive borrow of a primitive (`&mut bool`, `&mut u8`),
/// or of a `repr(transparent)` wrapper of one (`&mut Wrap(i64)`).
///
/// The env field holds the raw cell address (`rdtoa.py` `strtod`
/// `end_ptr`); `history.getkind` of that raw Ptr is `'int'`. Shared `&P`
/// stays [`tyref_shared_borrow_primitive_pointee`].
pub(in crate::front::mir) fn tyref_exclusive_borrow_primitive_pointee(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    let node = tyref_node(ty, llbc)?;
    let pointee = type_node_mut_ref_pointee(node, llbc)?;
    let pointee_ty = TyRef::Other(pointee.clone().into());
    tyref_primitive_or_transparent_primitive_node(&pointee_ty, llbc)
}

/// Closure-env field whose declared type is an exclusive borrow of a
/// primitive: the stored word is the raw cell address (`rdtoa.py`
/// `strtod` `end_ptr`). `history.getkind` of a raw Ptr is `'int'`.
pub(in crate::front::mir) fn closure_env_field_is_cell_address(
    owner_is_closure_env: bool,
    field_ty: &TyRef,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    if !owner_is_closure_env {
        return None;
    }
    tyref_exclusive_borrow_primitive_pointee(field_ty, llbc)
}

/// Layout spelling of a closure-env field that is a shared borrow of a
/// primitive (`&usize`, `&u8`, `&bool`).
///
/// [`adt_field_read_value_type`] already peels that borrow to the scalar:
/// `lltype.py` `Ptr.__new__` refuses `Ptr(Signed)`, `Rvalue::Ref` aliases
/// the referent, and the body reads it with `getfield_gc_i`. The layout
/// row has to be that same scalar. `descr.py` `get_type_flag` of the
/// `&usize` spelling is FLAG_POINTER, so `do_setfield_gc` sees a pointer
/// field and refuses the int store; the zeroed `new` is what the later
/// `getfield_gc_i` reads after the heapcache drops. `heaptracker.py`
/// `all_fielddescrs` then keeps the word in the pointer map (`only_gc`).
/// An ordinary struct's `&P` is a pointer the program stores, so this
/// returns `None` and the reference row stays.
pub(in crate::front::mir) fn closure_env_shared_primitive_layout_spelling(
    owner_is_closure_env: bool,
    field_ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    if !owner_is_closure_env {
        return None;
    }
    let pointee = tyref_shared_borrow_primitive_pointee(field_ty, llbc)?;
    let spelling = charon_type_value_to_ast_string(&pointee, llbc, 0);
    if spelling.is_empty() || spelling.starts_with("??") {
        return None;
    }
    Some(spelling)
}

/// Register-bank kind of an enum variant's payload — `Option<T>`,
/// `Result<T, E>`, `ControlFlow<T, _>`, `Bound<T>`.
///
/// A slice accessor that hands the element back BY REFERENCE puts a `&P`
/// there for a primitive `P`: `<[u8]>::get` returns `Option<&u8>`, so
/// `let tag = *code.get(pc)?; match tag { .. }` reaches the switch through
/// the variant payload rather than through `Index::index` (which
/// [`tyref_deref_value_type_with`] already covers).  That borrow carries no
/// representation of its own — `lltype.py` `class Ptr.__new__` raises
/// `TypeError("can only point to a Container type")`, so `Ptr(Signed)` /
/// `Ptr(Char)` do not exist and the byte is the only representable model —
/// and `resolve_place` already collapses its `Deref` to the base.  Banking
/// it as a GC ref while collapsing the deref hands `codewriter/flatten.rs`
/// a ref-kinded `SwitchInt` operand (`switch exitswitch must be int`).
///
/// Peels EXACTLY ONE level and only here.  [`tyref_to_value_type`] must
/// stay non-peeling for its other consumers: a caller that already
/// unwrapped one reference — [`iterator_payload_element`], which takes
/// `&[&i64]`'s `Option<&&i64>` payload down to the `&i64` element — holds
/// a pointer that IS the value, and a second peel would put it in the
/// integer bank.  A `&&i64` reaching here peels to nothing for the same
/// reason [`tyref_shared_borrow_primitive_pointee`] declines it: its
/// pointee is another reference, not a primitive.
pub(in crate::front::mir) fn tyref_enum_payload_value_type(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ValueType {
    // `rffi.py` `CCHARP`. Int-banked so overlay Signed keeps the stamp.
    if let Some(ccharp) = raw_u8_ccharp_bank(ty, llbc) {
        return ccharp;
    }
    if let Some(voidp) = raw_c_void_ptr_bank(ty, llbc) {
        return voidp;
    }
    if let Some(pointee) = tyref_shared_borrow_primitive_pointee(ty, llbc) {
        return tyref_to_value_type_with(
            &TyRef::Other(pointee.clone().into()),
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
    }
    // A variant payload `&Raw` / `&mut Raw` is the interior pointer word
    // (`history.getkind` of `Ptr` when `TO._gckind == raw`; intern ROW
    // `intern_type_arg_payload_spelling`). [`tyref_to_value_type_with`]
    // leaves a raw-struct borrow `Ref` (`ty_is_raw_address` /
    // `RootScope::get`); wrapping `Result::ok` of that payload into the
    // niche Option then unions `Ref(None)` with the Option dest `Int`.
    // A flavor-raw pointer stays `Ref(Some(root))`.
    if tyref_is_raw_storage_borrow(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
        && flavor_raw_pointer_class_root(ty, llbc, tombstoned, raw_alloc_flavor_structs).is_none()
    {
        return ValueType::Int;
    }
    // A payload slot read straight out of `generics.types` may still carry
    // the `Value` / `Deduplicated` wrappers. [`tyref_to_value_type_with`]
    // follows those itself; stripping here keeps the node the peel above
    // already resolved.
    match tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) {
        Some(node) => tyref_to_value_type_with(
            &TyRef::Other(node.clone().into()),
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ),
        None => ValueType::Ref(None),
    }
}

/// `ty` resolves to an enum, whose variant payloads
/// [`tyref_enum_payload_value_type`] projects through.
///
/// Gates that projection at a field read, where the peel and the ordinary
/// answer are the SAME type node: a `&u8` variant payload and a struct's own
/// `&u8` field both serialize as `{"Ref": [_, {"Scalar": ..}, "Shared"]}`, so
/// nothing in the field's type tells them apart.  The container does — a
/// variant payload is reached by matching on it, so the borrow belongs to the
/// match, and sibling arms that supply the same value by value force one bank
/// across all of them.  A struct's `&P` field is a reference the program wrote
/// down and stores.
///
/// Keyed on enum-ness rather than on a list of named shells: `<[T]>::get`
/// hands a `&P` back through `Option` and `RangeBounds::start_bound` through
/// `Bound`, and only the first is a `?` desugaring.  A named list types the
/// unnamed one's payload as a pointer, which then merges with an integer
/// sibling arm and reaches the assembler as `Move(dst=%i2, src=%r2)`.
///
/// Peels `Ref` on the way in ([`strip_ty_wrappers`]) so a `match *slot { .. }`
/// whose base is a borrow answers the same as a by-value one: the borrow adds
/// no variant and no payload.
pub(in crate::front::mir) fn tyref_is_enum_free(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_wrappers(node, llbc))
        .and_then(adt_node_def_id)
        .and_then(|def_id| llbc.type_by_id(def_id))
        .is_some_and(|td| matches!(td.kind, TypeDeclKind::Enum(_)))
}

/// Charon's TyKind `Never` (`!`), after peeling Deduplicated / Value.
/// The primitive is a type-name string (`{"Value":[id,"Never"]}`); an
/// Adt whose leaf is `Never` is a user type and stays off this path.
/// A callee with this output is a Rust abort (`ll_assert`;
/// `rtyper/debug.py`) and lowers as `RaiseImplicit` the way
/// `TermKind::Abort` does.
pub(in crate::front::mir) fn tyref_is_never(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| type_node_is_never(node, llbc))
}

fn type_node_is_never(node: &serde_json::Value, llbc: &Llbc) -> bool {
    if let Some(s) = node.as_str() {
        // Charon hash-conses `!` as `"Never"`; `"!"` is the same TyKind
        // string in fixtures.
        return matches!(s, "Never" | "!");
    }
    if let Some(id) = node.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return llbc
            .dedup_body(id)
            .is_some_and(|body| type_node_is_never(body, llbc));
    }
    if let Some(arr) = node.get("Value").and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return type_node_is_never(&arr[1], llbc);
    }
    false
}

/// The Adt's TypeDecl is `Enum` with zero variants
/// (`core::convert::Infallible`). `_names_without_voids`
/// (`lltype.py`) drops a field whose lowered type is Void.
pub(in crate::front::mir) fn tyref_decl_is_uninhabited(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let node = strip_ty_indirections(node, llbc).unwrap_or(node);
    if node
        .as_object()
        .is_some_and(|obj| obj.contains_key("Ref") || obj.contains_key("RawPtr"))
    {
        return false;
    }
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    llbc.type_by_id(def_id)
        .is_some_and(|td| matches!(&td.kind, TypeDeclKind::Enum(vs) if vs.is_empty()))
}

/// Whether `ty` resolves to a type Charon's resolved layout reports as
/// zero-sized on every target it emitted.  A zero-sized field occupies no
/// bytes of its owner, so an enum whose every variant field is zero-sized
/// has no payload at all and is the same by-value tag integer a
/// syntactically fieldless enum is.
/// A value with no runtime representation: unit `()`, a layout-size-0
/// struct, or one borrow of such a struct (`&self` on a ZST).
///
/// A closure environment and a function item stay values. Each names one
/// callable, and the annotator has to see which one (`SomePBC`). `getkind`
/// (`history.py`) returns `"void"` only for `lltype.Void`, and that low-level
/// repr belongs to `FunctionsPBCRepr` / `SingleFrozenPBCRepr`, not to this
/// flow value. Erasing a closure env to `Void` makes a `getattr` of
/// `call_once` read a `Constant(None, Void)`. Identified from the type decl's
/// `src: Closure` origin, or from a `FnDef` type node — never from the
/// `closure` name leaf.
///
/// A fieldless enum is a discriminant integer, including through a borrow,
/// so it is not void. `strip_ty_wrappers` peels the borrow; the pointee's
/// layout is what `tyref_is_zero_sized` reads.
pub(in crate::front::mir) fn tyref_is_void_zst(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_keeps_callable_identity(ty, llbc) {
        return false;
    }
    // `Never` / `Option<Never>` before the fieldless-enum exclusion: the
    // generic Option TypeDecl still has a `Some` field, so it is not a
    // C-like enum, and its `layout.size` is not this instantiation.
    if tyref_is_never(ty, llbc) || tyref_is_option_of_uninhabited(ty, llbc) {
        return true;
    }
    // A pointer-niche `Option<P>` is the payload word (`None` = null).
    // Charon may record `layout.size == 0` on the generic Option decl
    // (the empty `None` variant); `tyref_is_zero_sized` would then win
    // and `input_param_value_type` would paint `self` `Void`.
    // `transform.py` `transform_dead_code` then cuts the None arm:
    // Discriminant of Void Option is `ConstInt` and never reads `self`,
    // so simplify Step 7 drops the Input. `description.py` `cachedgraph`
    // already has the concrete signature; this is that word, not
    // `lltype.Void`. Closures stay out via `tyref_keeps_callable_identity`.
    if tyref_is_pointer_niche_option_word(ty, llbc) {
        return false;
    }
    if tyref_is_fieldless_enum_free(ty, llbc) || tyref_is_borrowed_fieldless_enum_free(ty, llbc) {
        return false;
    }
    if is_unit_type(ty, llbc) || tyref_is_zero_sized(ty, llbc) {
        return true;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc)) else {
        return false;
    };
    let peeled = TyRef::Other(node.clone().into());
    if tyref_keeps_callable_identity(&peeled, llbc) {
        return false;
    }
    if tyref_is_never(&peeled, llbc) || tyref_is_option_of_uninhabited(&peeled, llbc) {
        return true;
    }
    if tyref_is_pointer_niche_option_word(&peeled, llbc) {
        return false;
    }
    if tyref_is_fieldless_enum_free(&peeled, llbc) {
        return false;
    }
    is_unit_type(&peeled, llbc) || tyref_is_zero_sized(&peeled, llbc)
}

/// By-value pointer-niche `Option<P>`, or one shared borrow of one
/// (`&self` on `is_some`). Tagged `Option<i64>` / `Option<Never>` stay out.
fn tyref_is_pointer_niche_option_word(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_niche_option(ty, llbc) {
        return true;
    }
    tyref_shared_borrow_option_pointee(ty, llbc)
        .is_some_and(|opt| tyref_is_niche_option(&opt, llbc))
}

/// `Option<U>` whose `U` is an uninhabited atom (TyKind `Never` or an
/// empty-enum TypeDecl). `Try::Residual` of a tagged Option;
/// `_names_without_voids` (`lltype.py`) drops that field. A `Ref` /
/// `RawPtr` payload, and a generic container (`Vec<_>`, `PhantomData<_>`),
/// stay non-Void.
pub(in crate::front::mir) fn tyref_is_option_of_uninhabited(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_uninhabited_atom(&payload, llbc))
}

/// Uninhabited atom: TyKind `Never` / `!`, or a TypeDecl `Enum` with
/// zero variants. A `Ref` / `RawPtr` of one is still a pointer word.
fn tyref_uninhabited_atom(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_never(ty, llbc) || tyref_decl_is_uninhabited(ty, llbc)
}

/// Discriminant of `Option`'s `None` variant, from the enum's declared
/// layout (`VariantDecl::discriminant_i64`).
pub(in crate::front::mir) fn option_none_discriminant(ty: &TyRef, llbc: &Llbc) -> Option<i64> {
    let def_id = tyref_adt_def_id_of(ty, llbc).or_else(|| {
        tyref_node(ty, llbc)
            .and_then(|node| strip_ty_wrappers(node, llbc))
            .and_then(adt_node_def_id)
    })?;
    let td = llbc.type_by_id(def_id)?;
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return None;
    };
    variants
        .iter()
        .find(|v| v.name == "None")
        .and_then(|v| v.discriminant_i64())
}

/// A closure ADT or a function item (`FnDef`). Layout size 0 does not erase
/// either one: the flow value is the callable the annotator reads.
pub(in crate::front::mir) fn tyref_keeps_callable_identity(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_closure_env(ty, llbc) {
        return true;
    }
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    if type_node_fn_def_fun_id(node, llbc).is_some() {
        return true;
    }
    strip_ty_wrappers(node, llbc)
        .is_some_and(|peeled| type_node_fn_def_fun_id(peeled, llbc).is_some())
}

pub(in crate::front::mir) fn tyref_adt_def_id_of(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => inline_adt_def_id(v),
        TyRef::Dedup { id } => llbc.dedup_to_adt_def_id(*id),
    }
}

pub(in crate::front::mir) fn tyref_is_zero_sized(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_decl_is_uninhabited(ty, llbc) {
        return true;
    }
    // PhantomData / BuildHasherDefault stay Void via the ADT leaf,
    // including a `type T = BuildHasherDefault<H>` alias
    // (`type_node_peel_aliases`). A published copy may keep the
    // marker as `{"id": {"Path": "core::marker::PhantomData"}}` when
    // the dest crate has no matching TypeDecl (`adt_node_name_path`).
    // Uninhabited atoms and `Option<!>` use TyKind / empty-enum
    // identity (`Struct._names_without_voids` drops a field whose
    // lowered type IS Void).
    if tyref_node(ty, llbc)
        .and_then(|n| type_node_peel_aliases(n, llbc))
        .and_then(|n| adt_node_name_path(n, llbc))
        .is_some_and(|path| {
            let path = path.as_str();
            let leaf = path
                .split('<')
                .next()
                .unwrap_or(path)
                .rsplit("::")
                .next()
                .unwrap_or(path);
            leaf == "PhantomData" || leaf == "BuildHasherDefault"
        })
    {
        return true;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    tyref_adt_def_id_of(ty, llbc)
        .and_then(|def_id| llbc.type_by_id(def_id))
        .and_then(|td| harvest_layout_for_target(td, llbc, &target))
        .is_some_and(|layout| layout.size == Some(0))
}

/// Free-function form of [`Lowering::tyref_is_fieldless_enum`] for the
/// standalone [`tyref_to_value_type`] helper (which holds no `Lowering`):
/// `true` when `ty` resolves to an enum with at least one variant and
/// every variant carrying zero payload fields.
pub(in crate::front::mir) fn tyref_is_fieldless_enum_free(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_fieldless_enum_def(ty, llbc).is_some()
}

/// `ty` is a **borrow** of a fieldless (C-like) enum — `&E` / `&mut E` for an
/// `E` that [`tyref_is_fieldless_enum_free`] accepts.
///
/// A fieldless enum is modelled by-value as its discriminant integer, and
/// `Rvalue::Ref` is the identity on it, so the borrow carries no
/// representation of its own (the same statement
/// [`Lowerer::tyref_is_borrowed_fieldless_enum`] documents).  A `&self`
/// method on such an enum therefore receives the tag, not a pointer to it.
///
/// Peels `Ref` ONLY, deliberately — unlike
/// [`Lowerer::tyref_ref_adt_def_id`], which also peels `RawPtr`.  A
/// `*const E` / `*mut E` is a genuine pointer value that some other code is
/// free to compare, offset or null-check; folding it to the tag would be a
/// wrong answer rather than a missed optimization.  A borrow is not.
pub(in crate::front::mir) fn tyref_is_borrowed_fieldless_enum_free(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    tyref_borrowed_fieldless_enum_def(ty, llbc).is_some()
}

/// `&mut T` of a by-value one-integer tuple struct (`IntKeyHasher(u64)`).
///
/// The wrapper is `IntegerRepr` by value (`history.getkind`). `Rvalue::Ref`
/// aliases that word, so a `fn write_i64(&mut self, value: i64)` method
/// receives the hasher word, not a GCREF (`rint.py` `ll_hash_int`).
pub(in crate::front::mir) fn tyref_is_borrowed_mut_integer_newtype(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    tyref_borrowed_mut_integer_newtype_def(ty, llbc).is_some()
}

/// Any borrow of a by-value one-integer tuple struct. `IntegerRepr` has
/// no field (`rint.py`): `&H` and `&mut H` are the hasher word.
pub(in crate::front::mir) fn tyref_is_borrowed_integer_newtype(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_borrowed_integer_newtype_def(ty, llbc).is_some()
}

pub(in crate::front::mir) fn tyref_borrowed_integer_newtype_value_type(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<ValueType> {
    let decl = tyref_borrowed_integer_newtype_def(ty, llbc)?;
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    integer_newtype_inner_value_type(decl, fields, llbc, gc_struct_ids)
}

fn tyref_borrowed_integer_newtype_from_pointee<'l>(
    pointee: &serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l TypeDecl> {
    let pointee = strip_ty_indirections(pointee, llbc).unwrap_or(pointee);
    let def_id = inline_adt_def_id(pointee).or_else(|| adt_node_def_id(pointee))?;
    llbc.type_by_id(def_id)
        .filter(|td| type_decl_is_by_value_integer_newtype(td, llbc))
}

pub(in crate::front::mir) fn tyref_borrowed_integer_newtype_def<'l>(
    ty: &TyRef,
    llbc: &'l Llbc,
) -> Option<&'l TypeDecl> {
    let node = tyref_node(ty, llbc)?;
    let pointee = type_node_ref_pointee(node, llbc)?;
    tyref_borrowed_integer_newtype_from_pointee(pointee, llbc)
}

pub(in crate::front::mir) fn tyref_borrowed_mut_integer_newtype_def<'l>(
    ty: &TyRef,
    llbc: &'l Llbc,
) -> Option<&'l TypeDecl> {
    let node = tyref_node(ty, llbc)?;
    let pointee = type_node_mut_ref_pointee(node, llbc)?;
    tyref_borrowed_integer_newtype_from_pointee(pointee, llbc)
}

/// Pointee of one shared borrow of `Option<T>` (`&Option<T>`).
///
/// `is_none` / `is_some` take `&self`. The Option representation — null
/// pointer or tagged enum — lives on the by-value word; the borrow adds
/// none, the same way [`tyref_is_borrowed_fieldless_enum_free`] treats
/// `&E`. A raw pointer or a second borrow is a real address and stays
/// out. Mut is out: a write through `&mut Option<T>` is a store to that
/// address (`option_nonzero_word_kind` keeps ordinary NonZero params
/// as pointers for the same reason).
pub(in crate::front::mir) fn tyref_shared_borrow_option_pointee(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<TyRef> {
    let mut v: &serde_json::Value = match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => v,
        TyRef::Dedup { id } => llbc.dedup_body(*id)?,
    };
    let mut peeled_ref = false;
    loop {
        let obj = v.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        if obj.get("RawPtr").is_some() {
            return None;
        }
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            if peeled_ref || arr.get(2).and_then(serde_json::Value::as_str) != Some("Shared") {
                return None;
            }
            peeled_ref = true;
            v = arr.get(1)?;
            continue;
        }
        break;
    }
    if !peeled_ref {
        return None;
    }
    let option_ty = TyRef::Other(v.clone().into());
    crate::front::result_exc::tyref_is_option(&option_ty, llbc).then_some(option_ty)
}

pub(in crate::front::mir) fn tyref_borrowed_fieldless_enum_def<'l>(
    ty: &TyRef,
    llbc: &'l Llbc,
) -> Option<&'l TypeDecl> {
    let mut v: &serde_json::Value = match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => v,
        TyRef::Dedup { id } => llbc.dedup_body(*id)?,
    };
    let mut peeled_a_ref = false;
    loop {
        let obj = v.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            v = arr.get(1)?;
            peeled_a_ref = true;
            continue;
        }
        // Reached a non-indirection node. Only a genuine borrow qualifies;
        // the by-value shape is the caller's other arm.
        if !peeled_a_ref {
            return None;
        }
        let def_id = inline_adt_def_id(v)?;
        return llbc
            .type_by_id(def_id)
            .filter(|td| type_decl_is_fieldless_enum(td, llbc));
    }
}

/// The pointee of `ty` when `ty` is a **shared** borrow of a primitive —
/// `&u8`, `&i64`, `&bool`, `&char`, `&f64` — and `None` otherwise.
///
/// Charon writes a reference as `{"Ref": [region, pointee, kind]}` with `kind`
/// one of `"Shared"` / `"Mut"`, and a primitive as `{"Scalar": ...}`.  Both
/// are required.
///
/// SHARED ONLY, and not by conservatism.  `&mut P` must stay a reference
/// because a write through it is a real operation on a real pointer
/// (`__deref_write` takes the reference as an argument); handing that an
/// integer would corrupt the store.  `*const P` / `*mut P` stay references
/// for the reason [`tyref_is_borrowed_fieldless_enum_free`] already gives —
/// a raw pointer is a value other code may compare, offset or null-check.  A
/// shared borrow of a primitive is none of those: it cannot be written
/// through, and a primitive has no interior mutability to hide behind one.
///
/// Peels one level and the pointee must itself be the primitive, so `&&u8`
/// is DECLINED rather than peeled twice.  That is what makes the answer
/// independent of how many levels the caller already unwrapped.
///
/// Deliberately NOT written in terms of [`strip_ty_wrappers`], which also
/// peels owning wrappers (`Box`, `Rc`, …).  Those are real heap references
/// with representations of their own; only a borrow is the identity.
pub(in crate::front::mir) fn tyref_shared_borrow_primitive_pointee(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    let mut v: &serde_json::Value = match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => v,
        TyRef::Dedup { id } => llbc.dedup_body(*id)?,
    };
    loop {
        let obj = v.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        // `[region, pointee, kind]`.  A `Mut` borrow stops here with `None`.
        let arr = obj.get("Ref").and_then(serde_json::Value::as_array)?;
        if arr.get(2).and_then(serde_json::Value::as_str) != Some("Shared") {
            return None;
        }
        let pointee = arr.get(1)?;
        return tyref_primitive_node(pointee, llbc).cloned();
    }
}

/// `node` resolved through indirections when it is a Charon primitive
/// (`{"Scalar": ...}`); `None` for every aggregate, reference or ADT shape.
///
/// Split out from [`tyref_shared_borrow_primitive_pointee`] because the
/// pointee is reached after an arbitrary number of `Deduplicated` /
/// `Value` hops, exactly as the borrow itself was.
pub(in crate::front::mir) fn tyref_primitive_node<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let mut v = node;
    loop {
        let obj = v.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            v = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            v = &arr[1];
            continue;
        }
        return obj.contains_key("Scalar").then_some(v);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) struct FieldlessOptionNiche {
    pub(in crate::front::mir) none_tag: i64,
    pub(in crate::front::mir) storage_ty: &'static str,
}

/// Physical scalar representation of `Option<E>` when `E` is a densely
/// numbered fieldless enum.
///
/// rustc uses E's first invalid scalar as the `None` niche, while every valid
/// E value is `Some(E)`.  Charon does not serialize a separate layout for a
/// generic `core::option::Option<T>` declaration, but it does serialize E's
/// exact tag width and discriminants.  Restricting this projection to the
/// dense `0..N` shape makes the inferred niche unique and rejects enums with
/// explicit gaps, negative tags, or a full scalar range.
pub(in crate::front::mir) fn tyref_option_fieldless_niche(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<FieldlessOptionNiche> {
    if !crate::front::result_exc::tyref_is_option(ty, llbc) {
        return None;
    }
    let option = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let payload = type_decl_ref_generics(option.get("Adt")?.as_object()?, llbc)?
        .get("types")?
        .as_array()?
        .first()?;
    let payload = strip_ty_indirections(payload, llbc)?;
    let td = llbc.type_by_id(adt_node_def_id(payload)?)?;
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return None;
    };
    if variants.is_empty() || variants.iter().any(|variant| !variant.fields.is_empty()) {
        return None;
    }
    for (index, variant) in variants.iter().enumerate() {
        if variant.discriminant_i64()? != index as i64 {
            return None;
        }
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    let storage_ty = harvest_layout_for_target(td, llbc, &target)?.discriminant_int_type()?;
    let none_tag = fieldless_option_none_tag(variants.len(), storage_ty)?;
    Some(FieldlessOptionNiche {
        none_tag,
        storage_ty,
    })
}

/// The value the compiler reserved for `None` in an `Option<E>` over a
/// fieldless enum with `variants` densely numbered variants stored in
/// `storage_ty` — `None` when this layer cannot know it, which is every
/// case today.
///
/// MEASURED, and the measurement refutes `variants` itself as the tag. On
/// this toolchain a dense fieldless enum in a `u8` puts `None` at `2` with
/// two variants but at `255` — the storage maximum, not the variant count —
/// with three, four, five and eight, a 300-variant enum in a `u16` puts it
/// at `65535`, and a single-variant enum is inverted outright (`None` is
/// `0`, `Some` is `1`). So a derived `variants` tag names a value the
/// compiler never writes, the `ne` against it misclassifies every `Some`,
/// and a constructed `None` is indistinguishable from a live variant.
///
/// The tag that would be right is the niche the compiler actually reserved,
/// and this artefact does not carry it: Charon spells a discriminant only as
/// `Branch { offset, int_ty }` or `Known`, with no niche encoding, and runs
/// with `monomorphize: false`, so there is no `Option<E>` layout to read one
/// off either. Rust does not specify the placement, so it is not derivable
/// by rule. Declining here leaves every `Option<fieldless enum>` on the
/// ordinary aggregate lowering.
pub(in crate::front::mir) fn fieldless_option_none_tag(
    _variants: usize,
    _storage_ty: &str,
) -> Option<i64> {
    None
}

/// `Option<NonZeroU*>` / `Option<NonZeroI*>` is one integer. `None` is 0,
/// the value the payload type excludes.
pub(in crate::front::mir) fn tyref_option_nonzero_scalar(ty: &TyRef, llbc: &Llbc) -> bool {
    option_nonzero_word_kind(ty, llbc).is_some()
}

/// Register bank of an `Option<NonZero*>` word. `None` for a 128-bit niche
/// or any option that is not that scalar.
pub(in crate::front::mir) fn option_nonzero_word_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<ValueType> {
    option_nonzero_word_kind_inner(ty, llbc, false)
}

/// `map_or` reborrows the option, so its discriminant place is
/// `&Option<NonZero<_>>`. That receiver is dereferenced on purpose.
/// An ordinary `&Option<NonZero<_>>` parameter stays a pointer.
pub(in crate::front::mir) fn option_nonzero_word_kind_deref_receiver(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<ValueType> {
    option_nonzero_word_kind_inner(ty, llbc, true)
}

pub(in crate::front::mir) fn option_nonzero_word_kind_inner(
    ty: &TyRef,
    llbc: &Llbc,
    peel_shared: bool,
) -> Option<ValueType> {
    // `RustVecRepr` carries a non-null raw header address. Its Option
    // overlay is that word or zero, including a shared receiver borrow
    // (`rint.py` `IntegerRepr.rtype_bool`). Use the same representation
    // as the constructor and field stores when lowering its consumers.
    let borrowed = tyref_shared_borrow_option_pointee(ty, llbc);
    if tyref_option_of_rust_vec_item_kind(borrowed.as_ref().unwrap_or(ty), llbc).is_some() {
        return Some(ValueType::Int);
    }
    if !crate::front::result_exc::tyref_is_option(ty, llbc)
        && !(peel_shared && crate::front::result_exc::tyref_is_option_ref(ty, llbc))
    {
        return None;
    }
    let mut option = tyref_node(ty, llbc)?;
    // One shared borrow models the pointee (`&Option<NonZero<_>>` in
    // `map_or`). A raw pointer is the address, and a second borrow is not
    // that receiver.
    let mut peeled_ref = false;
    for _ in 0..24 {
        let obj = option.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            option = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            option = &arr[1];
            continue;
        }
        if obj.get("RawPtr").is_some() {
            return None;
        }
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            if !peel_shared
                || peeled_ref
                || arr.get(2).and_then(serde_json::Value::as_str) != Some("Shared")
            {
                return None;
            }
            peeled_ref = true;
            option = arr.get(1)?;
            continue;
        }
        break;
    }
    let Some(payload) = option
        .get("Adt")
        .and_then(|adt| adt.as_object())
        .and_then(|adt| type_decl_ref_generics(adt, llbc))
        .and_then(|generics| generics.get("types"))
        .and_then(|types| types.as_array())
        .and_then(|types| types.first())
        .and_then(|payload| strip_ty_indirections(payload, llbc))
    else {
        return None;
    };
    let Some(path) = adt_node_def_id(payload)
        .and_then(|def_id| llbc.type_by_id(def_id))
        .map(|td| td.item_meta.name_path_str())
    else {
        return None;
    };
    let leaf = path.rsplit("::").next().unwrap_or(path);
    if !is_std_nonzero_path(&path) {
        return None;
    }
    nonzero_leaf_word_kind(leaf, payload, llbc)
}

/// `core::num::NonZero*` / `core::num::nonzero::NonZero`. A user ADT whose
/// leaf happens to be `NonZeroU8` is an ordinary aggregate.
pub(in crate::front::mir) fn is_std_nonzero_path(path: &str) -> bool {
    let Some((owner, _)) = path.rsplit_once("::") else {
        return false;
    };
    matches!(
        owner,
        "core::num" | "core::num::nonzero" | "std::num" | "std::num::nonzero"
    )
}

pub(in crate::front::mir) fn nonzero_leaf_word_kind(
    leaf: &str,
    payload: &serde_json::Value,
    llbc: &Llbc,
) -> Option<ValueType> {
    // A niche wider than Signed stays an aggregate. 128-bit values never
    // fit. `NonZeroU64` / `NonZeroI64` are eight bytes, the same split
    // `scalar_lltype` uses for `i64`; they are aggregate only when Signed
    // is 4.
    if matches!(leaf, "NonZeroU128" | "NonZeroI128")
        || (crate::layout::target_signed_size() == 4 && matches!(leaf, "NonZeroU64" | "NonZeroI64"))
    {
        return None;
    }
    if leaf == "NonZero" && adt_type_arg_wider_than_word(payload, llbc) {
        return None;
    }
    match leaf {
        "NonZeroU8" | "NonZeroU16" | "NonZeroU32" | "NonZeroU64" | "NonZeroUsize" => {
            Some(ValueType::Unsigned)
        }
        "NonZeroI8" | "NonZeroI16" | "NonZeroI32" | "NonZeroI64" | "NonZeroIsize" => {
            Some(ValueType::Int)
        }
        "NonZero" => nonzero_type_arg_word_kind(payload, llbc),
        _ => None,
    }
}

pub(in crate::front::mir) fn nonzero_type_arg_word_kind(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<ValueType> {
    let inner = node
        .get("Adt")
        .and_then(|adt| adt.as_object())
        .and_then(|adt| type_decl_ref_generics(adt, llbc))
        .and_then(|generics| generics.get("types"))
        .and_then(|types| types.as_array())
        .and_then(|types| types.first())
        .and_then(|ty| strip_ty_indirections(ty, llbc))?;
    let scalar = inner.get("Scalar")?;
    match scalar_value_type(scalar) {
        Some(ValueType::Unsigned) => Some(ValueType::Unsigned),
        Some(ValueType::Int) => Some(ValueType::Int),
        _ => None,
    }
}

/// `None` of an `Option<NonZero*>` whose class-root spelling names an
/// unsigned word. Signed niches stay `ConstInt(0)`.
pub(crate) fn nonzero_option_zero(owner: &str) -> OpKind {
    if option_owner_is_unsigned_nonzero(owner) {
        OpKind::ConstUInt(0)
    } else {
        OpKind::ConstInt(0)
    }
}

/// `builtin_unichr` (`IntegerRepr.rtype_unichr`): INT code point → UniChar.
/// A Rust `char` stays in the Int register bank (`getkind` of UniChar)
/// while the annotator cell is `SomeUnicodeCodePoint`.
pub(crate) fn unichr_call(arg: Variable) -> OpKind {
    OpKind::Call {
        target: CallTarget::FunctionPath {
            segments: vec![crate::runtime_names::shims::UNICHR.to_string()],
            resolved_path: None,
            fun_decl_id: None,
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        },
        args: crate::model::call_args(vec![arg]),
        result_ty: ValueType::Int,
    }
}

/// Emit [`unichr_call`] on `bb` and return the UniChar result.
pub(crate) fn push_unichr(graph: &mut FunctionGraph, bb: BlockId, arg: Variable) -> Variable {
    graph
        .push_op_var(bb, unichr_call(arg), true)
        .expect("unichr produces a value")
}

pub(in crate::front::mir) fn option_owner_is_unsigned_nonzero(owner: &str) -> bool {
    if owner.contains("NonZeroU128")
        || owner.contains("NonZero<u128")
        || owner.contains("NonZeroI128")
        || owner.contains("NonZero<i128")
    {
        return false;
    }
    owner.contains("NonZeroU") || owner.contains("NonZero<u")
}

pub(in crate::front::mir) fn adt_type_arg_wider_than_word(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(inner) = node
        .get("Adt")
        .and_then(|adt| adt.as_object())
        .and_then(|adt| type_decl_ref_generics(adt, llbc))
        .and_then(|generics| generics.get("types"))
        .and_then(|types| types.as_array())
        .and_then(|types| types.first())
        .and_then(|ty| strip_ty_indirections(ty, llbc))
    else {
        return false;
    };
    let Some(kind) = inner
        .get("Scalar")
        .and_then(serde_json::Value::as_object)
        .and_then(|scalar| scalar.get("Integer"))
        .and_then(serde_json::Value::as_object)
        .and_then(|int| int.get("Signed").or_else(|| int.get("Unsigned")))
        .and_then(serde_json::Value::as_str)
    else {
        return false;
    };
    matches!(kind, "I128" | "U128")
        || (crate::layout::target_signed_size() == 4 && matches!(kind, "I64" | "U64"))
}

/// The `TypeDecl` behind `ty` when it resolves to a fieldless (C-like)
/// enum (at least one variant, every variant carrying zero payload
/// fields); `None` otherwise.  Shared by [`tyref_is_fieldless_enum_free`]
/// and [`tyref_fieldless_enum_class_root`].
pub(in crate::front::mir) fn tyref_fieldless_enum_def<'l>(
    ty: &TyRef,
    llbc: &'l Llbc,
) -> Option<&'l TypeDecl> {
    let def_id = match ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => inline_adt_def_id(v),
        TyRef::Dedup { id } => llbc.dedup_to_adt_def_id(*id),
    }?;
    llbc.type_by_id(def_id)
        .filter(|td| type_decl_is_fieldless_enum(td, llbc))
}

/// Discriminant-scalar spelling of a fieldless enum field, including a
/// borrow of one.  `known_struct_names` still contains the enum
/// declaration for switch/debug metadata; treating an inline field of
/// that declaration as a nested Struct makes `all_fielddescrs` drop it
/// (there are no payload fields) and the fallback mints an eight-byte
/// Ref descriptor.  Charon's branching discriminator is the physical
/// low-level type RPython would put in this field (`tyref_to_value_type`
/// colors the same enum `Int`).
pub(in crate::front::mir) fn fieldless_enum_field_layout_spelling(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let decl = tyref_fieldless_enum_def(ty, llbc)
        .or_else(|| tyref_borrowed_fieldless_enum_def(ty, llbc))?;
    let target = std::env::var("TARGET").unwrap_or_default();
    harvest_layout_for_target(decl, llbc, &target)
        .and_then(|layout| layout.discriminant_int_type())
        .map(str::to_string)
}

/// Unsigned branching tag of a fieldless enum, from the layout's
/// `Unsigned` key (`TypeDecl::discriminant_tag_is_unsigned`). `U128`
/// is not a spelled width and stays false.
pub(in crate::front::mir) fn fieldless_enum_tag_is_unsigned(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(decl) =
        tyref_fieldless_enum_def(ty, llbc).or_else(|| tyref_borrowed_fieldless_enum_def(ty, llbc))
    else {
        return false;
    };
    let target = std::env::var("TARGET").unwrap_or_default();
    harvest_layout_for_target(decl, llbc, &target)
        .is_some_and(|layout| layout.discriminant_tag_is_unsigned())
}

/// The integer-comparison `BinOp` opname a derived `PartialEq` method on
/// a fieldless enum folds to, or `None` for any other method leaf.  Only
/// the two equality halves the `#[derive(PartialEq)]` expansion provides
/// are recognized; ordering (`PartialOrd`) is a separate derive that no
/// fieldless enum in the corpus compares by.
pub(in crate::front::mir) fn fieldless_enum_cmp_binop(method: &str) -> Option<&'static str> {
    match method {
        "eq" => Some("eq"),
        "ne" => Some("ne"),
        _ => None,
    }
}

/// Whether a `TypeDecl` is a fieldless (C-like) enum: at least one
/// variant, every variant carrying zero payload bytes (no fields, or only
/// zero-sized ones).  A zero-sized field occupies no bytes in the enum, so
/// it is not a payload.  Such an enum is modelled by-value as its
/// discriminant integer, so it has no `SomeInstance` at all.
pub(crate) fn type_decl_is_fieldless_enum(td: &TypeDecl, llbc: &Llbc) -> bool {
    match &td.kind {
        TypeDeclKind::Enum(variants) => {
            !variants.is_empty()
                && variants
                    .iter()
                    .all(|v| v.fields.iter().all(|f| tyref_is_zero_sized(&f.ty, llbc)))
        }
        TypeDeclKind::Opaque => {
            let target = std::env::var("TARGET").unwrap_or_default();
            harvest_layout_for_target(td, llbc, &target)
                .and_then(|layout| layout.fieldless_enum_tags())
                .is_some()
        }
        _ => false,
    }
}

/// The variant tags of an `Opaque` declaration whose layout is a tagged
/// enum without fields: another crate's fieldless enum, which this
/// artefact knows only by its layout.  Variant `i` is the value `tags[i]`,
/// as the defining crate's `discriminant_i64` spells it.
pub(in crate::front::mir) fn opaque_fieldless_enum_tags(
    llbc: &Llbc,
    td: &TypeDecl,
) -> Result<Option<Vec<i64>>, LowerError> {
    Ok(td
        .layout_for_target(llbc, &std::env::var("TARGET").unwrap_or_default())?
        .and_then(|layout| layout.fieldless_enum_tags()))
}

/// `ty` itself, or a `Ref`/`RawPtr` of it, names a fieldless (C-like) enum.
pub(in crate::front::mir) fn tyref_fieldless_enum_pointee<'l>(
    ty: &TyRef,
    llbc: &'l Llbc,
) -> Option<&'l TypeDecl> {
    let mut node = tyref_node(ty, llbc)?;
    for _ in 0..24 {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
            node = arr.get(1)?;
            continue;
        }
        if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
            node = arr.first()?;
            continue;
        }
        let def_id = inline_adt_def_id(node)?;
        return llbc
            .type_by_id(def_id)
            .filter(|td| type_decl_is_fieldless_enum(td, llbc));
    }
    None
}

/// Physical call-result ABI of `output`: byte width and signedness of a
/// narrow integer / fieldless-enum tag (`descr.py get_call_descr`
/// `symbolic.get_size(RESULT)` / `get_type_flag(RESULT)`). `None` keeps
/// the default 8-byte word. A `Result<T, E>` carrier projects to `T`
/// the same way [`dont_look_inside_return_token`] does. A borrow or
/// pointer of a fieldless enum stays pointer-width
/// ([`tyref_is_fieldless_enum_free`], no Ref peel).
pub(in crate::front::mir) fn tyref_call_result_layout(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> Option<(usize, bool)> {
    let payload = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec);
    let kind_src = payload.as_ref().unwrap_or(output);
    if is_unit_type(kind_src, llbc) {
        return None;
    }
    if tyref_is_fieldless_enum_free(kind_src, llbc) {
        if let Ok(Some((_, size, signed))) = fieldless_enum_raw_store_descr(kind_src, llbc) {
            return (size < 8).then_some((size, signed));
        }
        return None;
    }
    let node = tyref_node(kind_src, llbc)?;
    let spelling = json_ty_scalar_element_spelling(node, llbc)?;
    crate::model::FunctionGraph::result_layout_from_return_token(&spelling)
}

/// Integer bank, byte width, and signedness of a fieldless enum's tag.
pub(in crate::front::mir) fn fieldless_enum_raw_store_descr(
    ty: &TyRef,
    llbc: &Llbc,
) -> Result<Option<(ValueType, usize, bool)>, LowerError> {
    let Some(td) = tyref_fieldless_enum_pointee(ty, llbc) else {
        return Ok(None);
    };
    let Some(layout) = td.layout_for_target(llbc, &std::env::var("TARGET").unwrap_or_default())?
    else {
        return Ok(None);
    };
    if let Some(int_ty) = layout.discriminant_int_type() {
        return Ok(discr_int_ty_raw_store(int_ty));
    }
    let Some(size) = layout.size.and_then(|size| usize::try_from(size).ok()) else {
        return Ok(None);
    };
    Ok(matches!(size, 1 | 2 | 4 | 8).then_some((ValueType::Int, size, true)))
}

pub(in crate::front::mir) fn discr_int_ty_raw_store(
    int_ty: &str,
) -> Option<(ValueType, usize, bool)> {
    discr_int_ty_raw_store_for(int_ty, crate::layout::target_word_size())
}

pub(in crate::front::mir) fn discr_int_ty_raw_store_for(
    int_ty: &str,
    word: usize,
) -> Option<(ValueType, usize, bool)> {
    Some(match int_ty {
        "i8" => (ValueType::Int, 1, true),
        "i16" => (ValueType::Int, 2, true),
        "i32" => (ValueType::Int, 4, true),
        "i64" => (ValueType::Int, 8, true),
        "isize" => (ValueType::Int, word, true),
        "u8" => (ValueType::Unsigned, 1, false),
        "u16" => (ValueType::Unsigned, 2, false),
        "u32" => (ValueType::Unsigned, 4, false),
        "u64" => (ValueType::Unsigned, 8, false),
        "usize" => (ValueType::Unsigned, word, false),
        _ => return None,
    })
}

#[cfg(test)]
mod discr_int_ty_raw_store_tests {
    use super::{ValueType, discr_int_ty_raw_store_for};

    #[test]
    fn discr_int_ty_raw_store_usize_is_the_target_word() {
        for word in [4usize, 8] {
            assert_eq!(
                discr_int_ty_raw_store_for("usize", word),
                Some((ValueType::Unsigned, word, false))
            );
            assert_eq!(
                discr_int_ty_raw_store_for("isize", word),
                Some((ValueType::Int, word, true))
            );
            assert_eq!(
                discr_int_ty_raw_store_for("u64", word),
                Some((ValueType::Unsigned, 8, false))
            );
            assert_eq!(
                discr_int_ty_raw_store_for("i64", word),
                Some((ValueType::Int, 8, true))
            );
            assert_eq!(
                discr_int_ty_raw_store_for("i32", word),
                Some((ValueType::Int, 4, true))
            );
        }
    }
}

/// The crate-stripped `module::Enum` spelling of a fieldless enum `ty`,
/// or `None` when `ty` is not a fieldless enum.  Matches the spelling
/// [`debug_enum_variants_by_discr`] compares against
/// (`ItemMeta::name_path_stripped`) so the `Debug`-fmt collapse can
/// recover the enum's variant table from the value's origin `Input` op.
pub(in crate::front::mir) fn tyref_fieldless_enum_class_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let td = tyref_fieldless_enum_def(ty, llbc)?;
    Some(td.item_meta.name_path_stripped().to_string())
}

/// Interned class-root spelling of a payload-carrying enum `ty`.
///
/// Fieldless (C-like) enums, including a borrow of one, are the tag
/// integer and have no instance classdef.  A mixed enum — any variant
/// carries a non-ZST field — is a `SomeInstance` of the enum-base class
/// `Bookkeeper::getuniqueclassdef_for_struct_root` intern's.  The
/// spelling matches `OpKind::Input.class_root` (`tyref_class_root`):
/// the ADT leaf, plus a per-instantiation suffix when the head splits.
/// `None` when `ty` is not such an enum, or when the root resolver
/// declines it (the core/std/alloc container family, which has dedicated
/// annotator models rather than a classdef).
pub(in crate::front::mir) fn tyref_payload_enum_class_root_with(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if tyref_is_fieldless_enum_free(ty, llbc) || tyref_is_borrowed_fieldless_enum_free(ty, llbc) {
        return None;
    }
    if !tyref_is_enum_free(ty, llbc) {
        return None;
    }
    // A marked enum is an instance of the minted exception class. The
    // declaration intern key (`synth::E`, `argument::ArgErr`) is that
    // class. The tagged ADT root stays the paint for every unmarked
    // payload enum.
    if let Some(key) = tyref_exception_class_key(ty, llbc) {
        return Some(key);
    }
    tyref_class_root_with(ty, llbc, tombstoned)
}

/// `_exception_class_<Enum>` hints visible to this artefact.
///
/// The production frontend seeds the program-wide set (dependency order)
/// before any query. An unseeded artefact, including a single-artefact
/// unit test, computes its own harvest on first read.
pub(crate) fn llbc_exception_class_hints(
    llbc: &Llbc,
) -> &Vec<crate::front::llbc_hints::ExceptionClassHint> {
    llbc_derived(llbc).exception_class_hints.get_or_init(|| {
        crate::front::llbc_hints::harvest_exception_class_hints_from_llbcs(std::slice::from_ref(
            llbc,
        ))
    })
}

/// Install `hints` as this artefact's program-wide exception-class set.
///
/// Call once, after load and after any `type_decls_mut` that drops
/// `Llbc::derived`, and before a query that reads
/// [`llbc_exception_class_hints`]. A second call panics: the lock was
/// already filled, so a query ran before the seed.
pub(crate) fn seed_program_exception_class_hints(
    llbc: &Llbc,
    hints: Vec<crate::front::llbc_hints::ExceptionClassHint>,
) {
    if llbc_derived(llbc).exception_class_hints.set(hints).is_err() {
        panic!("exception class hints queried before the program-wide seed");
    }
}

/// The hint whose harvested identity names `name` or `canon_base`.
///
/// `name` is the TypeDecl path. `canon_base` is `strip_crate_prefix` of
/// that path. Matching is [`exception_class_enum_path_matches`].
pub(in crate::front::mir) fn exception_class_hint_for_paths<'a>(
    hints: &'a [crate::front::llbc_hints::ExceptionClassHint],
    name: &str,
    canon_base: &str,
) -> Option<&'a crate::front::llbc_hints::ExceptionClassHint> {
    hints.iter().find(|hint| {
        crate::front::llbc_hints::exception_class_enum_path_matches(&hint.enum_path, name)
            || crate::front::llbc_hints::exception_class_enum_path_matches(
                &hint.enum_path,
                canon_base,
            )
    })
}

/// Declaration intern key of a marked exception-class enum, or `None`.
///
/// Fieldless enums stay the tag integer. The helper does not call
/// [`tyref_payload_enum_class_root_with`].
pub(in crate::front::mir) fn tyref_exception_class_key(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    if tyref_is_fieldless_enum_free(ty, llbc) || tyref_is_borrowed_fieldless_enum_free(ty, llbc) {
        return None;
    }
    if !tyref_is_enum_free(ty, llbc) {
        return None;
    }
    let path = adt_path_of_tyref(ty, llbc)?;
    let canon = strip_crate_prefix(&path);
    let hint = exception_class_hint_for_paths(llbc_exception_class_hints(llbc), &path, &canon)?;
    Some(crate::front::llbc_hints::exception_class_key(
        &hint.enum_path,
        None,
    ))
}

/// Machine-scalar FUNC.RESULT spellings.  `"ref"` is not one: it collapses
/// every aggregate onto a GC reference, which the call-signature validator
/// must not start enforcing for ordinary struct returns. `"()"` is Void,
/// the declared result of a `fn(...) -> ()` (and of `Result<(), PyError>`
/// after the `Ok` projection). Integer widths are the precise scalar
/// spellings [`dont_look_inside_return_token`] stamps (`getcalldescr`
/// `FUNC.RESULT` / `get_call_descr` `symbolic.get_size`).
pub(in crate::front::mir) fn scalar_result_token(token: &str) -> bool {
    matches!(
        token,
        "bool"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "isize"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "char"
            | "f32"
            | "f64"
            | "()"
    )
}

/// Signedness of an integer FUNC.RESULT token. `Some(true)` is signed
/// (`i8`/`i16`/`i32`/`i64`/`isize`); `Some(false)` is unsigned
/// (`u8`/`u16`/`u32`/`u64`/`usize`/`char`). Other tokens are `None`.
/// Annotation stays `SomeInteger` signed/unsigned; descr width is
/// `get_call_descr` / `declared_int_result_layout`.
pub(crate) fn int_result_token_kind(token: &str) -> Option<bool> {
    match token {
        "i8" | "i16" | "i32" | "i64" | "isize" => Some(true),
        "u8" | "u16" | "u32" | "u64" | "usize" | "char" => Some(false),
        _ => None,
    }
}

/// FUNC.RESULT token for a non-unit tuple return: `Tuple<t0,t1,…>` of
/// each element's residual token. `model.py SomeTuple` / `rtuple.py`.
/// `None` when `ty` is not a non-unit tuple.
pub(in crate::front::mir) fn tuple_residual_return_token(
    ty: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let stripped = TyRef::Other(node.clone().into());
    if tyref_tuple_suffix(&stripped, llbc).is_empty() {
        return None;
    }
    let mut items = Vec::new();
    let mut idx = 0usize;
    while let Some(elem) = tyref_tuple_element(&stripped, idx, llbc) {
        items.push(
            dont_look_inside_return_token(
                &elem,
                llbc,
                spec,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            )
            .unwrap_or_else(|| "()".to_string()),
        );
        idx += 1;
    }
    (!items.is_empty()).then(|| format!("Tuple<{}>", items.join(",")))
}

/// Encode the FUNC.RESULT of a `dont_look_inside` callee into the
/// canonical `FunctionGraph.return_type` token the rtyper stub
/// classifier (`cutover.rs` `dont_look_inside` arm) decodes, so the
/// residual-call result shells to the SAME register kind the legacy
/// walker derives from the Call op's `result_ty`
/// (`legacy_resolve.rs infer_concrete_from_op` →
/// `valuetype_to_concrete`).  The classification mirrors `lower_call`'s
/// `result_ty` derivation (unit is void; a non-byte raw scalar pointer
/// is the `i64` token; otherwise [`tyref_to_value_type_with`] with the
/// same harvested intern rows ordinary lowering reads) so the real path
/// and the legacy walker converge by construction.
///
/// The tokens are the Rust primitive spellings the codewriter's
/// `return_type_string_to_value_type` already recognizes (`bool`/`i32`/
/// `i64`/`u8`/`u64`/`f64` → int/float), plus the `ref` sentinel for any
/// pointer / reference / opaque-ADT return (codewriter wildcards it to
/// `Type::Ref`, matching `valuetype_to_concrete(Ref) = GcRef`).  A
/// declared unit return stamps `"()"` (`extfunc.py` `register_external`
/// `result=None` is declared `None`). `None` is only an unknown /
/// unspellable result (`ValueType::Unknown` / `State`). Integer
/// FUNC.RESULT is the precise scalar (`get_call_descr`
/// `symbolic.get_size`).
pub(in crate::front::mir) fn dont_look_inside_return_token(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    // A `Result<T, PyError>` callee is reached through the residual-call
    // ABI, which hands back the `Ok` payload and routes the error through
    // `BH_LAST_EXC_VALUE`, so `FUNC.RESULT` is `T`.  Reading the kind off
    // the `Result` ADT instead reports `ref` whatever `T` is, and the
    // caller — whose call result is the unwrapped payload — then disagrees
    // with the token for every non-reference `T` (`getcalldescr`'s
    // `RESULT == FUNC.RESULT` check).  `Result<(), PyError>` reaches the
    // unit arm the same way its callee reaches `widen_unit_return_to_void`.
    //
    // A carrier `Result` and an exception-sum `Result` are lowered that
    // way (`tyref_lowers_as_result_exc`). Any other `Result` stays a real
    // ADT the callee returns whole and the caller matches on
    // (`rbigint::_AsDouble -> Result<f64, RBigIntError>`), so projecting it
    // would name the payload's bank for a value that arrives as a
    // reference — the same disagreement in the other direction.
    let payload = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec);
    let kind_src = payload.as_ref().unwrap_or(output);
    if is_unit_type(kind_src, llbc) {
        return Some("()".to_string());
    }
    // A stored `fn` pointer (`get_eval_fn` → `EvalFn`) is `Ptr(FuncType)`.
    // `history.getkind` banks it as int; the stub shell must stay `SomePtr`
    // so a caller `simple_call` of the result is callable.
    if let Some(spelling) = tyref_fn_ptr_spelling(kind_src, llbc) {
        return Some(format!("fn:{spelling}"));
    }
    // `llmemory.py` `GCREF`. `history.py` `getkind` of `Ptr(GcOpaqueType)`
    // is `'ref'` even when an earlier raw-address arm would see a word.
    if tyref_is_gcref_spelling(kind_src, llbc) {
        return Some(crate::translator::rtyper::cutover::GCREF_RETURN_TYPE.to_string());
    }
    // Erased TyRefs (FrameBox → the PyFrame instance) share
    // `erased_tyref_lowering` with the lifted path. Stamp the ordinary
    // instance token; the class root projector names PyFrame.
    if frame_box::erased_tyref_lowering(kind_src, llbc).is_some() {
        return Some("ref".to_string());
    }
    // Remaining-pointer `Option<&mut *mut T>` falls through to `"ref"`:
    // leftover intern is `InteriorPtrRepr` / parentptrtype
    // (`rptr.py` `InteriorPtrRepr.__init__`), not `llmemory.GCREF`.
    // `history.py` `getkind` of a raw `Ptr` is `int`, including `*mut f64`.
    // `return_type_string_to_value_type` reads the `i64` token as that int.
    // A byte pointer stays on the `ref` arm below.
    if raw_scalar_address_value_type(kind_src, llbc).is_some() {
        return Some("i64".to_string());
    }
    // A pair slice of a one-word item returns its item pointer word; the
    // length goes through the caller's slot (`ret_len_slot_local`,
    // `SLICE_LEN_SLOT_STORE`). After `result_exc` projects
    // `Result<T, PyError>` to `T`, a pair slice `T` is that same pair
    // (`kind_src`). Host `&mut [u8]` is a W2 list (`tyref_is_u8_list`):
    // `pair_len_shadow` leaves it without a length slot, so FUNC.RESULT
    // follows the CFG GcRef. A `BytesBlock.chars` view is one STR Ref;
    // `arraylen_gc` reads length.
    if tyref_pair_slice_item_kind(kind_src, llbc).is_some() {
        return Some("u64".to_string());
    }
    // A function-return tuple is `model.py SomeTuple` (`rtuple.py`).
    // Stamp each element's residual token *before* `tyref_to_value_type`
    // collapses the ADT to `Ref` / `"ref"` — a two-word
    // `(PyObjectRef, PyObjectRef)` is not one GC word, and the collector
    // would skip that `"ref"` as multiword.
    if let Some(token) = tuple_residual_return_token(
        kind_src,
        llbc,
        spec,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return Some(token);
    }
    let token = match tyref_to_value_type_with(
        kind_src,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        ValueType::Bool => "bool",
        ValueType::Int => {
            // A storage-raw pointer is `ValueType::Int` (`ty_is_raw_address`)
            // and still names that owner. The token stays in the int bank
            // (`return_type_string_to_value_type`) while the stub shell is
            // `SomePtr` of the raw struct.
            if let Some(root) = raw_address_owner_root(
                kind_src,
                llbc,
                no_tombstoned_leaves(),
                gc_struct_ids,
                raw_alloc_flavor_structs,
            ) {
                return Some(format!("raw:{root}"));
            }
            // `RootScope` / `&RootScope` is already Int from
            // `tyref_to_value_type_with`. Name the owner so the stub
            // keeps it; kind stays int.
            if (tyref_is_rootscope_word(kind_src, llbc, no_tombstoned_leaves(), gc_struct_ids)
                || tyref_is_borrowed_rootscope_word(
                    kind_src,
                    llbc,
                    no_tombstoned_leaves(),
                    gc_struct_ids,
                ))
                && let Some(root) = tyref_node(kind_src, llbc)
                    .and_then(|node| strip_ty_indirections(node, llbc))
                    .and_then(|node| adt_node_class_root_with(node, llbc, no_tombstoned_leaves()))
            {
                return Some(format!("raw:{root}"));
            }
            // `getcalldescr` reads FUNC.RESULT; `get_call_descr` takes
            // `symbolic.get_size(RESULT)`. Stamp the precise scalar
            // (`rffi.INT` is I32), not a collapsed i64.
            return Some(
                tyref_node(kind_src, llbc)
                    .and_then(|node| json_ty_scalar_element_spelling(node, llbc))
                    .unwrap_or_else(|| "i64".to_string()),
            );
        }
        ValueType::Unsigned => {
            return Some(
                tyref_node(kind_src, llbc)
                    .and_then(|node| json_ty_scalar_element_spelling(node, llbc))
                    .unwrap_or_else(|| "u64".to_string()),
            );
        }
        ValueType::Int128 => "i128",
        ValueType::UInt128 => "u128",
        ValueType::Float => "f64",
        ValueType::SingleFloat => "f32",
        // An rstr `STR` result is the `SomeString` its body produces, not
        // the classdef-less instance behind `ref`.
        ValueType::Str => crate::translator::rtyper::cutover::STR_RETURN_TYPE,
        ValueType::Ref(_) => {
            // Flavor-raw pointer: front stays `Ref(Some(flavor))` while
            // `history.getkind` of the raw `Ptr` is int. Stamp `raw:<owner>`
            // so residual FUNC.RESULT is Int and `raw_ptr_token_annotation`
            // seeds `SomeInstance`.
            if let Some(root) = flavor_raw_pointer_class_root(
                kind_src,
                llbc,
                no_tombstoned_leaves(),
                raw_alloc_flavor_structs,
            ) {
                return Some(format!("raw:{root}"));
            }
            // `llmemory.GCREF` / `*mut GCREFOpaque` is `SomePtr(GCREF)`.
            // A registered GC pointer (`PyObjectRef`) stays `"ref"` so
            // `declared_return_annotation` intern's `annotationoftype`
            // of a W_Root.
            if tyref_is_gcref_spelling(kind_src, llbc) {
                return Some(crate::translator::rtyper::cutover::GCREF_RETURN_TYPE.to_string());
            }
            "ref"
        }
        ValueType::StringBuilder => "ref",
        ValueType::Void => return Some("()".to_string()),
        ValueType::State | ValueType::Unknown => return None,
    };
    Some(token.to_string())
}

/// Class key of a callee's by-value ADT result — the value
/// `FunctionGraph::return_class_root` carries so a `dont_look_inside` stub
/// returns `SomeInstance(classdef)` instead of the classdef-less `ref`
/// shell.  Reads the same `Result<T, PyError>` payload
/// [`dont_look_inside_return_token`] reads.
///
/// An enum instantiation keys as its template path plus the `<…>` suffix,
/// the spelling a `Some(..)` / `Ok(..)` construction of that instantiation
/// mints.  Only instantiations whose type arguments are all by-value ADTs
/// qualify: a reference, raw-pointer or `Box` argument can make the enum a
/// null-niche pointer, which has no enum class.  A named struct keys as its
/// class root — the same intern spelling [`class_identity_spelling`]
/// paints, so a residual `prepend` of a withdrawn leaf (`Arguments`)
/// intern's the crate-relative path and unique-graph `mergeinputargs`
/// meets the constructor (`annrpython.py` `mergeinputargs`).  `None`
/// otherwise.
pub(in crate::front::mir) fn dont_look_inside_return_class_root(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    let payload = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec);
    let ty = payload.as_ref().unwrap_or(output);
    if tyref_is_gcref_spelling(ty, llbc) {
        return None;
    }
    // Erased TyRefs (FrameBox → the PyFrame instance). Same decision as
    // the token projector and as FrameAnchor's class root.
    if let Some(erased) = frame_box::erased_tyref_lowering(ty, llbc) {
        return Some(erased.class_root().to_string());
    }
    // Layout-present std cell: intern the cell class
    // (`tyref_std_cell_class_root` / `bookkeeper.py` `getuniqueclassdef`).
    // Before the transparent peel so a cell whose harvested `value`
    // holds T inline is not treated as a wrapper of T
    // (`signature.py` `annotationoftype`).
    if let Some(root) = tyref_std_cell_class_root(ty, llbc, tombstoned, struct_fields) {
        return Some(root);
    }
    // Remaining-pointer `Option<&mut *mut T>` is `InteriorPtrRepr` /
    // parentptrtype (`rptr.py` `InteriorPtrRepr.__init__`). The Option
    // type does not name the parent, so residual class_root stays None
    // before `tyref_niche_option_gc_payload_spelling` could intern class
    // `T` (`annrpython.py` `RPythonAnnotator.mergeinputargs`).
    if tyref_option_remaining_pointer_slot(ty, llbc) {
        return None;
    }
    // A GC handle `Option<&mut T>` payload is the MutRef cell
    // (`option_niche_payload_class_root` /
    // `tyref_option_gc_mut_ref_cell_root`). Before the GC-payload
    // Option spelling so residual intern is that cell, not
    // `project_struct_field_type` of the Option
    // (`annrpython.py` `RPythonAnnotator.mergeinputargs` / `unionof`
    // of `s_None` with the Some instance; `rclass.py` `InstanceRepr`).
    if let Some(root) = tyref_option_gc_mut_ref_cell_root(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return Some(root);
    }
    if let Some(root) =
        tyref_niche_option_gc_payload_spelling(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
    {
        return Some(root);
    }
    // A transparent scalar result is the inner word (`u64` token).
    // Overlaying the wrapper class_root made residual `FrameAnchor::new`
    // a `ref` instance / SomePtr that `live` could not merge with its
    // Unsigned Input.
    if tyref_transparent_inner_value_type(
        ty,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    )
    .is_some()
    {
        return None;
    }
    if let Some(root) = registered_gc_ptr_class_root_with(
        ty,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return Some(root);
    }
    // `&T` / `*mut T` of a non-GC `GcArray` ITEM (`rordereddict.py`
    // `DICTENTRY` inlined in `GcArray`; `lltype.py` `Struct`). Stamp the
    // unsuffixed template so residual `"ref"` intern's
    // `llannotation.py` `lltype_to_annotation` of `Ptr(STRUCT)`
    // (`declared_return_annotation` / `project_struct_field_type`). A
    // monomorph `Entry<K, V>` is the same ITEM; intern of the suffix
    // would mint a ClassDef (`bookkeeper.py` `getuniqueclassdef`).
    if let Some(root) = gcarray_item_ptr_return_class_root(ty, llbc, gc_struct_ids) {
        return Some(root);
    }
    // Instantiated `ArcInner<T>` / `RcBox<T>` / `RcInner<T>` behind one
    // pointer word, or a thin `Arc<T>` / `Rc<T>` handle (`lltype.py`
    // `Struct`). Stamp the header `<T>` spelling so residual `"ref"`
    // intern's `llannotation.py` `lltype_to_annotation` of `Ptr(STRUCT)`
    // (`declared_return_annotation` / `project_struct_field_type`).
    // A failed `<T>` stamp must not fall through to the unsuffixed
    // ClassDef (`adt_node_class_root_with`).
    if tyref_is_refcount_header_or_thin_handle(ty, llbc) {
        return refcount_header_ptr_return_class_root(ty, llbc, tombstoned);
    }
    // Intern residual of `*mut T` / `*const T` / `NonNull<T>` onto a
    // declared non-GC ADT. Stamp `*mut {root}` so
    // `declared_return_annotation` intern's `lltype.py` `SomePtr`
    // (`llannotation.py` `lltype_to_annotation` of `lltype.Ptr` of a
    // raw struct / Opaque), never a non-nullable `SomeInstance`.
    if let Some(root) =
        nongc_raw_ptr_return_class_root(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
    {
        return Some(root);
    }
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let adt = node.as_object()?.get("Adt")?.as_object()?;
    let td = llbc.type_by_id(adt_node_def_id(node)?)?;
    if !matches!(td.kind, TypeDeclKind::Enum(_)) {
        let root = adt_node_class_root_with(node, llbc, tombstoned)?;
        // GCREFOpaque implements GcType so it is a named ADT, but the
        // residual is `lltype.GCREF` (`SomePtr`), not a ClassDef.
        if crate::annotator::bookkeeper::is_gcref_type_spelling(&root) {
            return None;
        }
        return Some(root);
    }
    let type_args = adt
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)?;
    if type_args.is_empty() {
        return adt_node_class_root_with(node, llbc, tombstoned);
    }
    let by_value_args = type_args.iter().all(|arg| {
        strip_ty_indirections(arg, llbc).is_some_and(|arg| {
            adt_node_def_id(arg).is_some() && type_node_box_pointee(arg, llbc).is_none()
        })
    });
    if !by_value_args {
        return None;
    }
    let suffix = adt_head_instantiation_suffix(adt, llbc, tombstoned)?;
    Some(format!("{}{suffix}", td.item_meta.name_path_str()))
}

/// Intern class root of a `*mut T` / `*const T` / `NonNull<T>` whose
/// pointee is a declared ADT that is not GC.
///
/// Flavor-raw already stamps `raw:<owner>`; GCREF / str-family / a
/// registered GC pointee stay on their own seeds. The `*mut {root}`
/// spelling is a raw pointer onto a declared ADT so
/// `declared_return_annotation` intern's `SomePtr`.
fn nongc_raw_ptr_return_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    if ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
        return None;
    }
    if flavor_raw_pointer_class_root(ty, llbc, no_tombstoned_leaves(), raw_alloc_flavor_structs)
        .is_some()
    {
        return None;
    }
    if tyref_is_gcref_spelling(ty, llbc) {
        return None;
    }
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let node_cow = type_node_peel_aliases_subst(node, llbc)?;
    let node = node_cow.as_ref();
    let is_raw_ptr = node.as_object().is_some_and(|o| o.contains_key("RawPtr"));
    let is_nonnull = adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| td.item_meta.name_path_str() == "core::ptr::non_null::NonNull");
    if !is_raw_ptr && !is_nonnull {
        return None;
    }
    let pointee = one_level_pointer_pointee(node, llbc)?;
    let pointee = strip_ty_wrappers(pointee.as_ref(), llbc)?;
    let root = adt_node_class_root_with(pointee, llbc, no_tombstoned_leaves())?;
    if crate::annotator::bookkeeper::is_gcref_type_spelling(&root)
        || is_str_family_class_root(&root)
        || majit_ir::descr::is_list_container_spelling(&root)
        || majit_ir::descr::is_fn_ptr_spelling(&root)
    {
        return None;
    }
    if let Some(sid) = declared_adt_struct_id(pointee, llbc)
        && gc_struct_ids.contains(&sid)
    {
        return None;
    }
    Some(format!("*mut {root}"))
}

/// Unsuffixed intern key of a non-GC `GcArray` ITEM behind one pointer
/// word (`rordereddict.py` `get_ll_dict` `DICTENTRY` / `DICTENTRYARRAY`;
/// `lltype.py` `InteriorPtr` of `Struct` in `GcArray`).
pub(in crate::front::mir) fn gcarray_item_ptr_return_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<String> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let pointee = one_level_pointer_pointee(node, llbc)?;
    let pointee = strip_ty_wrappers(pointee.as_ref(), llbc)?;
    let pointee_cow = type_node_peel_aliases_subst(pointee, llbc)?;
    let pointee = pointee_cow.as_ref();
    let def_id = adt_node_def_id(pointee)?;
    let td = llbc.type_by_id(def_id)?;
    if !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return None;
    }
    let identity = type_decl_unsuffixed_identity(td);
    if identity.is_empty() || identity.starts_with("??") || identity.starts_with('[') {
        return None;
    }
    if struct_id_is_declared_gc(gc_struct_ids, struct_id_for_type_decl(td), &identity) {
        return None;
    }
    type_decl_is_gcarray_item(td, llbc, gc_struct_ids).then_some(identity)
}

fn type_decl_unsuffixed_identity(td: &TypeDecl) -> String {
    majit_ir::descr::strip_generic_args(td.item_meta.name_path_stripped()).into_owned()
}

/// True when `td` is the inlined ITEM of a declared-GC `{integer, [T; 0]}`
/// wrapper (`lltype.py` `GcArray` of `Struct`). Pointer ITEM stays a
/// list (`FixedSizeListRepr`).
fn type_decl_is_gcarray_item(
    td: &TypeDecl,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    if gc_struct_ids.is_empty() {
        return false;
    }
    let item_path = type_decl_unsuffixed_identity(td);
    if struct_id_is_declared_gc(gc_struct_ids, struct_id_for_type_decl(td), &item_path) {
        return false;
    }
    gcarray_item_wrappers(llbc)
        .get(&td.def_id)
        .is_some_and(|rows| {
            rows.iter()
                .any(|(sid, path)| struct_id_is_declared_gc(gc_struct_ids, *sid, path))
        })
}

/// Every `{integer, [T; 0]}` wrapper in this artefact, keyed by the item
/// `TypeDecl.def_id` (`lltype.py` `GcArray(OF)`). The caller's declared-GC
/// set is not an input: [`type_decl_is_gcarray_item`] applies it. Must
/// not call that function.
fn gcarray_item_wrappers(
    llbc: &Llbc,
) -> &std::collections::HashMap<u64, Vec<(majit_ir::descr::StructId, String)>> {
    llbc_derived(llbc).gcarray_item_wrappers.get_or_init(|| {
        let mut out: std::collections::HashMap<u64, Vec<(majit_ir::descr::StructId, String)>> =
            std::collections::HashMap::new();
        for wrapper in llbc.iter_type_decls() {
            let Some(fields) = type_decl_struct_fields(wrapper, llbc) else {
                continue;
            };
            if fields.len() != 2 {
                continue;
            }
            if !tyref_is_integer_scalar(&fields[0].ty, llbc) {
                continue;
            }
            let Some((item, 0)) = super::views::tyref_raw_array_parts(&fields[1].ty, llbc) else {
                continue;
            };
            let Some(item) = strip_ty_indirections(item, llbc) else {
                continue;
            };
            let Some(item_cow) = type_node_peel_aliases_subst(item, llbc) else {
                continue;
            };
            let item = item_cow.as_ref();
            if one_level_pointer_pointee(item, llbc).is_some() {
                continue;
            }
            let Some(item_td) = adt_node_def_id(item).and_then(|id| llbc.type_by_id(id)) else {
                continue;
            };
            if !matches!(item_td.kind, TypeDeclKind::Struct(_)) {
                continue;
            }
            out.entry(item_td.def_id).or_default().push((
                struct_id_for_type_decl(wrapper),
                wrapper.item_meta.name_path_stripped().to_string(),
            ));
        }
        out
    })
}

/// `RawPtr` (not a borrow) whose pointee is a non-empty scanned `GcArray`
/// item (`lltype.py` `GcArray` of `Struct`, `rptr.py` `InteriorPtrRepr`).
fn raw_ptr_pointee_is_nonempty_gcarray_item(
    node: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    if !node
        .as_object()
        .is_some_and(|obj| obj.contains_key("RawPtr"))
    {
        return false;
    }
    let Some(pointee) = one_level_pointer_pointee(node, llbc) else {
        return false;
    };
    let Some(pointee) = strip_ty_indirections(pointee.as_ref(), llbc) else {
        return false;
    };
    let pointee_cow = type_node_peel_aliases_subst(pointee, llbc);
    let pointee = pointee_cow.as_deref().unwrap_or(pointee);
    nonempty_gcarray_item_identity(pointee, llbc, gc_struct_ids).is_some()
}

fn nonempty_gcarray_item_identity(
    node: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<String> {
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    if !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return None;
    }
    let fields = type_decl_struct_fields(td, llbc)?;
    if fields.is_empty() {
        return None;
    }
    let identity = type_decl_unsuffixed_identity(td);
    type_decl_is_gcarray_item(td, llbc, gc_struct_ids).then_some(identity)
}

/// One pointer word (`Ref`, `RawPtr`, thin `Box`, `NonNull`) to a
/// non-empty `GcArray` item, and not a raw address
/// (`rptr.py` `InteriorPtrRepr`, `numitemoffsets > 0`).
pub(in crate::front::mir) fn ty_is_gcarray_item_pointer(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    if ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
        return false;
    }
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(pointee) = one_level_pointer_pointee(node, llbc) else {
        return false;
    };
    let Some(pointee) = strip_ty_indirections(pointee.as_ref(), llbc) else {
        return false;
    };
    let pointee_cow = type_node_peel_aliases_subst(pointee, llbc);
    let pointee = pointee_cow.as_deref().unwrap_or(pointee);
    nonempty_gcarray_item_identity(pointee, llbc, gc_struct_ids).is_some()
}

/// By-value non-empty `GcArray` item (`lltype.py` `Struct` in `GcArray`).
/// A pointer word is [`ty_is_gcarray_item_pointer`], not this test.
pub(in crate::front::mir) fn ty_scan_is_gcarray_item(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let Some(node_cow) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node_cow.as_ref();
    if one_level_pointer_pointee(node, llbc).is_some() {
        return false;
    }
    nonempty_gcarray_item_identity(node, llbc, gc_struct_ids).is_some()
}

/// A residual returning `*mut` / `Ref` of a registered GC struct is a
/// nullable instance (`model.py` `SomeInstance.noneify`). A `*mut` /
/// `*const` of the string family is a nullable string (`model.py`
/// `SomeString.noneify`) even when the pointee is not in `gc_struct_ids`:
/// a Rust raw pointer can be null. Nullability is not gckind.
/// `binaryop.py` `is__default` folds `is_(s, None)` to False when
/// `not can_be_none`. A by-value ADT, `&T`, `Box<T>`, or `NonNull<T>`
/// is not.
pub(in crate::front::mir) fn dont_look_inside_return_can_be_none(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let payload = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec);
    let ty = payload.as_ref().unwrap_or(output);
    tyref_niche_option_gc_payload_spelling(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
        .is_some()
        || registered_gc_ptr_class_root_with(
            ty,
            llbc,
            no_tombstoned_leaves(),
            gc_struct_ids,
            raw_alloc_flavor_structs,
        )
        .is_some()
        || tyref_raw_ptr_pointee_is_string_value(ty, llbc)
        // Remaining-pointer `Option<&mut *mut T>` is a nullable interior
        // (`rptr.py` `InteriorPtrRepr` / `model.py` `SomeInstance.__init__`).
        || tyref_option_remaining_pointer_slot(ty, llbc)
        // `Option<&mut T>` is the MutRef cell, nullable
        // (`gc_mut_ref_input_stamp` / `model.py` `SomeInstance.__init__`).
        || tyref_option_gc_mut_ref_cell_root(
            ty,
            llbc,
            no_tombstoned_leaves(),
            gc_struct_ids,
            raw_alloc_flavor_structs,
            None,
        )
        .is_some()
}

/// Field-layout spelling of a `*mut Vec<T>` / `*mut VecDeque<T>` / `*mut [T]`
/// result, or `None`.
///
/// A field of that type projects to `SomeList` (`raw_ptr_pointee_container_root`);
/// the `ref` token alone shells the call as a classdef-less instance, and
/// `List ∪ Instance` is a phi `pairtype` never builds. The spelling is the
/// same string `published_struct_field_layout` stores, so the stub and the
/// field project one list.
///
/// A one-word `Vec<T>` is the raw `{ptr, len, cap}` header (`RustVecRepr`).
/// [`tyref_to_field_layout_string`] spells that word `isize`, which this
/// filter drops, so the `dont_look_inside` trampoline of `look_inside_iff`
/// (`rlib/jit.py`) would annotate as `SomeInteger` while `func(...)`
/// annotates as `SomeRustVec`. [`annotation_struct_field_type`] is the
/// spelling `Bookkeeper::project_rust_vec` reads. The FUNC.RESULT token
/// stays `i64`: `history.getkind` of the header is `int`.
pub(in crate::front::mir) fn dont_look_inside_return_container_root(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    // Same Result<T, PyError> payload [`dont_look_inside_return_token`]
    // reads. `encode_ascii` returns `Result<Vec<u8>, PyError>`; looking
    // at the Result ADT yields no Vec/slice spelling, so the stub was a
    // classdef-less `ref` that `List ∪ Instance` cannot merge.
    let payload = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec);
    let ty = payload.as_ref().unwrap_or(output);
    // One-word-item `Vec` is `*mut Vec<…>` (`annotation_struct_field_type`);
    // `tyref_to_field_layout_string` writes `isize` and the stub would be
    // `SomeInteger`. The `look_inside_iff` wrapper then merges that with
    // the inlined `_orig_` body's `SomeRustVec` (`ll_newlist` after
    // `l.length = n`).
    let spelling = annotation_struct_field_type(
        ty,
        llbc,
        gc_struct_ids,
        &std::collections::HashSet::<String>::new(),
        no_tombstoned_leaves(),
        struct_fields,
    );
    if majit_ir::descr::is_shared_u8_slice_spelling(&spelling)
        || majit_ir::descr::is_option_of_u8_window_spelling(&spelling)
    {
        return Some(spelling);
    }
    slice_or_vec_container_root_spelling(&spelling).map(str::to_string)
}

/// Spellings whose residual stub must be `SomeList`, not a classdef-less
/// `ref`. `*mut Vec<T>` / `*mut [T]` already qualify; a shared `&[u8]`
/// is a fat window and is excluded below. `getanyitem` on the
/// classdef-less shell panics.
pub(in crate::front::mir) fn slice_or_vec_container_root_spelling(spelling: &str) -> Option<&str> {
    if majit_ir::descr::is_shared_u8_slice_spelling(spelling) {
        return None;
    }
    let pointee = spelling
        .strip_prefix("*const ")
        .or_else(|| spelling.strip_prefix("*mut "))
        .map(str::trim)
        .unwrap_or_else(|| peel_ref_prefix(spelling));
    // `[T]` is a GcArray / SomeList. `[T; N]` is a fixed Array: the
    // outermost brackets carry `; N` (`slice_element_spelling`).
    let is_unsized_slice = slice_element_spelling(pointee).is_some();
    (pointee.starts_with("Vec<") || pointee.starts_with("VecDeque<") || is_unsized_slice)
        .then_some(spelling)
}

/// Whether a callee's result is a pointer to the low-level `STR` storage
/// (`*mut Utf8Str` / rstr `rpy_string`) — the value
/// `FunctionGraph::return_is_str` carries so a `dont_look_inside` stub
/// returns `SomeString` instead of the classdef-less `ref` shell.  Reads the
/// same `Result<T, PyError>` payload [`dont_look_inside_return_token`]
/// reads.  A by-value Rust `String` does not qualify: the residual-call ABI
/// cannot return its three words. A shared `&[u8]` is a window, not STR.
pub(in crate::front::mir) fn dont_look_inside_return_is_str(
    output: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> bool {
    let payload = crate::front::result_exc::result_exc_projected_ok(output, llbc, spec);
    let ty = payload.as_ref().unwrap_or(output);
    tyref_is_string_value(ty, llbc)
        || tyref_raw_ptr_pointee_is_string_value(ty, llbc)
        || tyref_is_option_of_string_value(ty, llbc)
        || tyref_is_cow_str(ty, llbc)
}

/// True when `ty` (after stripping `&`/`&mut`/`*` wrappers) resolves to the
/// exact `majit_rlib::rbigint::RBigInt` ADT. Guards the
/// RBigInt binary-operator retarget (`front::bigint_binop`) so a same-named
/// operator (`BitAnd`/`Sub`/`Mul`/…) on any other type is never redirected to
/// a `jit_bigint_*` residual that would misread its non-RBigInt pointer.
///
/// In `pyre-object.ullbc` the declaration is the local struct whose bodies
/// stay available to source translation. In dependent-crate LLBCs Charon
/// records that same nominal type as an external/opaque declaration. The
/// qualified identity is therefore the invariant; requiring either storage
/// kind would make the rewrite depend on which crate owns the caller.
pub(in crate::front::mir) fn tyref_is_rbigint(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(adt_node_def_id)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| {
            let path = td.item_meta.name_path_str();
            path == "rbigint::RBigInt" || path.ends_with("::rbigint::RBigInt")
        })
}

/// True when `ty` (after stripping `&`/`&mut`/`*` wrappers) resolves to
/// `adt_path` whose sole element type is a word-sized signed integer
/// (`I64` / `Isize`). Exclusive `Range` is a struct ADT; inclusive
/// `RangeInclusive` is a struct after CHARON include.
pub(in crate::front::mir) fn tyref_is_word_signed_range_adt(
    ty: &TyRef,
    llbc: &Llbc,
    adt_path: &str,
    require_opaque: bool,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    let Some(adt) = node
        .as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(|v| v.as_object())
    else {
        return false;
    };
    let is_range = adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| {
            (!require_opaque || matches!(td.kind, TypeDeclKind::Opaque))
                && td.item_meta.name_path_str() == adt_path
        });
    if !is_range {
        return false;
    }
    let elem = type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .and_then(|t| t.first())
        .and_then(|n| strip_ty_wrappers(n, llbc));
    matches!(
        elem.and_then(|e| e.as_object())
            .and_then(|m| m.get("Scalar"))
            .and_then(|l| l.get("Integer"))
            .and_then(|l| l.get("Signed"))
            .and_then(serde_json::Value::as_str),
        Some("I64" | "Isize")
    )
}

/// True when `ty` is `core::ops::range::RangeInclusive` over `I64` /
/// `Isize`. Gates the AnonConst un-promote of a promoted `(a..=b)` so a
/// same-named static of any other type, and a character range, stays a
/// Global read. `bookkeeper.py` `immutablevalue`.
pub(in crate::front::mir) fn tyref_is_int_range_inclusive(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_word_signed_range_adt(ty, llbc, "core::ops::range::RangeInclusive", false)
}

fn tyref_record_class_root_with(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<String> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    if !matches!(td.kind, TypeDeclKind::Struct(_) | TypeDeclKind::Opaque) {
        return None;
    }
    let root = adt_node_class_root_with(node, llbc, tombstoned)?;
    let mut gc_seeds = gc_struct_ids.iter().copied().collect::<Vec<_>>();
    gc_seeds.sort_unstable();
    (super::type_decl_layout_kind(td, llbc, &gc_seeds) == LayoutKind::Record).then_some(root)
}

pub(in crate::front::mir) fn tyref_to_attr_value_type_with(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ValueType {
    if let Some(erased) = rbigint_gc_root::erase_tyref(ty, llbc) {
        return tyref_to_attr_value_type_with(
            &erased,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
    }
    let Some(resolved) = tyref_node(ty, llbc) else {
        return ValueType::Ref(None);
    };
    let value = strip_ty_indirections(resolved, llbc).unwrap_or(resolved);
    if let Some(obj) = value.as_object()
        && let Some(scalar) = obj.get("Scalar")
        && let Some(kind) = scalar_value_type(scalar)
    {
        return kind;
    }
    // Non-`Literal` (ADT / pointer / tuple) shapes only.  Atomic wrappers
    // type as their inner value; unlike [`tyref_to_value_type`] the
    // signed/unsigned split is kept here (`AtomicUsize` → `Unsigned`) so
    // the per-field someshell matches the inner scalar.  Checked after
    // the cheap `Literal` fast-path so primitive fields never pay it.
    if let Some(inner) =
        tyref_atomic_inner_value_type(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
    {
        return inner;
    }
    // Matching [`tyref_to_value_type`]: the same std-cell helper, so a
    // field, a return, and an argument of `&RefCell<T>` / `RefCell<T>` /
    // `Ref<T>` carry one ValueType. A pointer-valued `value` and a
    // spelling with no harvested layout peel to T; harvested inline
    // `value` is the cell class `RefCell::borrow` FieldReads.
    if let Some(cell) = tyref_std_cell_payload_value_type(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return cell;
    }
    // Matching [`tyref_to_value_type`]: a `Vec` of one-word items is the
    // address of its raw `{ptr, len, cap}` header (`RustVecRepr`, kind
    // `int`). Layout and the register bank keep that Int. FORCE does not
    // seed the field (`register_struct_fields` skips a Vec layout row) so
    // `project_struct_rows` installs `SomeRustVec` from the `*mut Vec<…>`
    // annotation spelling. An Integer FORCE made `len` of the field
    // `'int' has no length`.
    if tyref_rust_vec_item_kind(ty, llbc).is_some() {
        return ValueType::Int;
    }
    // `rutf8.py` `Utf8StringBuilder._s` is a `StringBuilder` instance
    // attribute: seed it `SomeStringBuilder`, matching the value site.
    if tyref_is_string_builder(ty, llbc) {
        return ValueType::StringBuilder;
    }
    if let Some(inner) = tyref_transparent_inner_value_type(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return inner;
    }
    if ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
        return ValueType::Int;
    }
    // Flavor-raw pointer field: front `Ref(Some(root))` so FORCE is a
    // classdef-less Instance that Pass-2 replaces with
    // `project_struct_field_type`'s `SomeInstance(pointee)`, and so
    // `valuetype_to_concrete_for_legacy` sees `Ref(Some(flavor))` → Signed.
    if let Some(root) =
        flavor_raw_pointer_class_root(ty, llbc, tombstoned, raw_alloc_flavor_structs)
    {
        return ValueType::Ref(Some(root));
    }
    // `history.py` `getkind` of a raw `Ptr` to a non-byte primitive is
    // `'int'`. Kept out of [`tyref_to_value_type_with`]: an items-base
    // adapter spells the same `*mut i64` and must stay the GC header
    // (`typed_array_base_call_stays_ref`). FORCE of a named `*mut usize`
    // field (and harvest of a Charon tuple TypeDecl) must match
    // [`tuple_field_value_type`] so `_init_classdef` does not seed
    // `Ref(None)` over the positional Int attr.
    if let Some(raw) = raw_scalar_address_value_type(ty, llbc) {
        return raw;
    }
    // A fieldless (C-like) enum field is represented by-value as its
    // discriminant integer, matching `tyref_to_value_type` which colors
    // the same enum `Int` at every value site (construction, field read,
    // `Discriminant`).  Seed the attr as `Int` so the forced class
    // attribute agrees with the discriminant write; otherwise the field
    // seeds a classdef-less `SomeInstance(None)` shell and the first typed
    // write (`err.kind = PyErrorKind::…`) unions `Integer ∪ Instance` with
    // no `pair(SomeInteger, SomeInstance).union()` handler and walls.
    if tyref_is_fieldless_enum_free(ty, llbc) {
        return ValueType::Int;
    }
    // Matching [`tyref_to_value_type`]: a borrow of a fieldless enum is
    // the same tag word (`tyref_is_borrowed_fieldless_enum_free`). FORCE
    // must seed Integer so a closure-env capture of `&E` setattr's the
    // int (`rclass.py` `InstanceRepr.setfield`), not `Integer ∪ Instance`.
    if tyref_is_borrowed_fieldless_enum_free(ty, llbc) {
        return ValueType::Int;
    }
    // Matching [`tyref_to_value_type`]: a borrow of a one-integer tuple
    // struct is that integer (`rint.py` `IntegerRepr`).
    if let Some(inner) = tyref_borrowed_integer_newtype_value_type(ty, llbc, gc_struct_ids) {
        return inner;
    }
    // Matching [`tyref_to_value_type`]: a shared borrow of a one-word
    // `Option<P>` is the Option word. A tagged aggregate stays a pointer
    // (`ty_is_raw_address`). `Option<NonZero<_>>` stays a pointer param.
    if let Some(option_ty) = tyref_shared_borrow_option_pointee(ty, llbc)
        && option_nonzero_word_kind(&option_ty, llbc).is_none()
        && !ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs)
    {
        return tyref_to_attr_value_type_with(
            &option_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
    }
    // A `str`/`Wtf8` field seeds a `SomeString` attr shell (via
    // valuetype_to_someshell) instead of the classdef-less `Ref(None)`
    // SomeInstance the fallback yields; the latter walls when the first
    // typed string write unions `String ∪ Instance(classdef-less)` with no
    // pair(SomeString, SomeInstance).union() handler.  The raw-pointer form
    // is the same translated value when a Rust object field owns the buffer
    // behind `*mut Wtf8Buf` (`W_UnicodeObject.value`).
    // A rust-heap `String` is not rstr `STR`; the `ValueType` stays
    // `Ref` so `ll_strconcat` does not consume a `{cap, ptr, len}`
    // header. `valuetype_to_someshell` shells that Ref as `SomeString`
    // with `no_nul=False` (`annotator/model.py` `SomeString`).
    // `PathBuf` / `OsString` is the same intern (`rpath.py`
    // `_posix_rnormpath` `s_Str0`) and the same `Ref` paint.
    if tyref_is_rust_heap_string(ty, llbc) || tyref_is_os_path_family(ty, llbc) {
        return ValueType::Ref(tyref_class_root_with(ty, llbc, tombstoned));
    }
    if tyref_is_u8_window(ty, llbc) {
        return ValueType::Int;
    }
    // Matching [`tyref_to_value_type`]: `Cow<str-family>` is rstr
    // (`unicodehelper.py str_decode_utf8`). A Cow field must seed
    // `SomeString` so a write of a stamped lossy dest unions.
    if tyref_is_string_value(ty, llbc)
        || tyref_raw_ptr_pointee_is_string_value(ty, llbc)
        || tyref_is_option_of_string_value(ty, llbc)
        || tyref_is_cow_str(ty, llbc)
    {
        return ValueType::Str;
    }
    if let Some(paint) = tyref_niche_option_payload_paint(ty, llbc, tombstoned) {
        return paint;
    }
    // `history.getkind` puts `Ptr(FuncType)` in the int bank. A struct
    // field or enum payload (`Option<fn>`'s `Some` word, a stored `fn`)
    // must use the same classifier as a value site. Leaving it
    // `Ref(Some(root))` below colors the field Ref while the place is
    // Int, and the join copies Ref into an Int inputarg.
    if type_node_is_fn_ptr(value, llbc) || tyref_option_payload_is_fn_ptr(ty, llbc) {
        return tyref_to_value_type_with(
            ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        );
    }
    // `Option<NonZero*>` and a fieldless-enum niche are integers at every
    // value site. Seeding the field as `Ref(Some(root))` below makes the
    // first `Some`/`None` write union an integer with an instance.
    if let Some(kind) = option_nonzero_word_kind(ty, llbc) {
        return kind;
    }
    if tyref_option_fieldless_niche(ty, llbc).is_some() {
        return ValueType::Int;
    }
    if tyref_is_option_of_uninhabited(ty, llbc) {
        return ValueType::Void;
    }
    // Matching [`tyref_to_value_type`]: a payload-carrying enum field
    // seeds `Ref(Some(root))` so the FORCE-attr / call-result narrow
    // intern the enum base instead of the classdef-less `Ref(None)` shell.
    if let Some(root) = tyref_payload_enum_class_root_with(ty, llbc, tombstoned) {
        return ValueType::Ref(Some(root));
    }
    if let Some(root) = registered_gc_ptr_class_root_with(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return ValueType::Ref(Some(root));
    }
    if let Some(root) = tyref_record_class_root_with(ty, llbc, tombstoned, gc_struct_ids) {
        return ValueType::Ref(Some(root));
    }
    // A raw `*u8` / `CCHARP` field stays `Ref(None)` here so FORCE is
    // the untyped shell `project_struct_field_type` replaces with
    // `lltype_to_annotation(CCHARP)`. Unsigned would seed `SomeInteger`.
    ValueType::Ref(None)
}

/// Whether a declared field type is one of the decl's own type parameters
/// (`core::ops::range::Range<Idx>::start`, `Option<T>::Some.0`).
///
/// Such a field has no register class the decl can name: `Range<usize>`
/// stores an int there, `Range<f64>` a float.  Its FORCE attr is `Unknown`,
/// which `valuetype_to_someshell` does not shell, so `register_struct_fields`
/// forces nothing for it and the attribute takes the annotation of the
/// values written to it.  Forcing the classdef-less `Ref(None)` fallback
/// instead made every `start = <int>` write union `Integer ∪ Instance` and
/// fail.
pub(in crate::front::mir) fn tyref_is_type_parameter(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(typevar_bound_index)
        .is_some()
}

/// Register-class of a struct field, matching [`tyref_to_attr_value_type`]
/// except for a closure-env capture whose declared type is a shared borrow
/// of a primitive or of a `repr(transparent)` scalar wrapper: seed that
/// attr as the scalar so FORCE does not install a Ref class field against
/// an Int-banked getfield.  Ordinary struct fields of reference type stay
/// `Ref`; a type-parameter field is `Unknown` ([`tyref_is_type_parameter`]).
pub(in crate::front::mir) fn tyref_to_attr_value_type_for_struct_field(
    ty: &TyRef,
    owner: &TypeDecl,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ValueType {
    if tyref_is_type_parameter(ty, llbc) {
        return ValueType::Unknown;
    }
    if type_decl_is_closure_env(owner) {
        if let Some(peeled) =
            tyref_shared_borrow_primitive_value(ty, llbc, struct_fields).or_else(|| {
                tyref_is_borrowed_transparent_scalar(
                    ty,
                    llbc,
                    no_tombstoned_leaves(),
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    struct_fields,
                )
                .then(|| {
                    tyref_transparent_inner_value_type(
                        ty,
                        llbc,
                        no_tombstoned_leaves(),
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                        struct_fields,
                    )
                })
                .flatten()
            })
        {
            return peeled;
        }
        if closure_env_field_is_cell_address(type_decl_is_closure_env(owner), ty, llbc).is_some() {
            // Raw cell address. `history.getkind` of a raw Ptr is `'int'`.
            return ValueType::Int;
        }
    }
    tyref_to_attr_value_type_with(
        ty,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    )
}

/// The bare leaf name of `ty`'s named-ADT root, after stripping
/// reference wrappers (`&T` / `&mut T` → `T`, the same contract as
/// [`tyref_to_ast_string`]).  This is the value `OpKind::Input.class_root`
/// carries so `derive_subject_inputcells`
/// (`flowspace_adapter.rs`) can seed a `Ref` parameter with
/// its cached struct-root `ClassDef` instead of the classdef-less
/// `SomeInstance` shell.
///
/// Raw pointers (`*const T` / `*mut T`) resolve to their pointee's
/// ADT root: a `*mut W_Foo` parameter is the same instance-lattice
/// value as a `&W_Foo` one (upstream `SomePtr(PTRTYPE)` carries the
/// pointee type either way).  The pointer-method answer (`is_null`)
/// stays intact — `SomeInstance.getattr` resolves it as a bound
/// method BEFORE projecting the classdef (`unaryop.rs`), so a
/// seeded classdef no longer bypasses it.
///
/// Returns `None` for:
///   - primitives / tuples / builtin containers (no class root);
///   - generic ADT instantiations (`Arg<u32>`) — the registry rows for
///     a generic decl carry unresolved type-variable field strings, so
///     a seeded classdef would project bogus attr shells.
// rtyper classdef root of a pointer ADT
#[cfg(test)]
pub(in crate::front::mir) fn tyref_class_root(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    tyref_class_root_with(ty, llbc, no_tombstoned_leaves())
}

pub(in crate::front::mir) fn tyref_class_root_with(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if let Some(erased) = frame_box::erased_tyref_lowering(ty, llbc) {
        return Some(erased.class_root().to_string());
    }
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    adt_node_class_root_with(node, llbc, tombstoned)
        .or_else(|| raw_ptr_pointee_class_root_with(node, llbc, tombstoned))
}

/// A stored fn-ptr argument whose Rust type is a reference or pointer
/// (or `Option` of one) to a class-backed struct. Those arguments are
/// `cast_instance_to_base_ptr` at the call site (`annlowlevel.py`).
pub(in crate::front::mir) fn tyref_is_class_backed_fn_ptr_arg(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> bool {
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc);
    let inner = payload.as_ref().unwrap_or(ty);
    let is_ptr = tyref_node(inner, llbc)
        .and_then(|n| strip_ty_indirections(n, llbc))
        .and_then(|n| n.as_object())
        .is_some_and(|obj| obj.contains_key("Ref") || obj.contains_key("RawPtr"));
    is_ptr && tyref_class_root_with(inner, llbc, tombstoned).is_some()
}

/// The underlying JSON type node of a `TyRef`, resolving the `Dedup`
/// indirection through the LLBC dedup-body index.
pub(crate) fn tyref_node<'l>(ty: &'l TyRef, llbc: &'l Llbc) -> Option<&'l serde_json::Value> {
    match ty {
        TyRef::Inline { value: (_, v) } => Some(v.as_ref()),
        TyRef::Other(v) => Some(v.as_ref()),
        TyRef::Dedup { id } => llbc.dedup_body(*id),
    }
}

/// Whether a `TyRef` resolves (behind the usual wrappers) to the
/// `alloc::string::String` ADT.
pub(in crate::front::mir) fn tyref_is_wtf8buf(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(adt_node_def_id)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| td.item_meta.name_path_str().ends_with("Wtf8Buf"))
}

pub(in crate::front::mir) fn tyref_is_string_adt(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(adt_node_def_id)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| td.item_meta.name_path_str() == "alloc::string::String")
}

/// A by-value or exactly-one-raw-pointer `alloc::string::String`.
///
/// That ADT is a Rust-heap `{cap, ptr, len}` header. It is not rstr `STR`
/// (`rpy_string` / `Utf8Str`: `{hash, chars}`), so it must not paint as
/// `ValueType::Str`.
pub(in crate::front::mir) fn tyref_is_rust_heap_string(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_string_adt(ty, llbc) {
        return true;
    }
    let Some(pointee) = tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(|n| n.as_object()?.get("RawPtr")?.as_array()?.first())
        .and_then(|n| strip_ty_wrappers(n, llbc))
    else {
        return false;
    };
    adt_node_def_id(pointee)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| td.item_meta.name_path_str() == "alloc::string::String")
}

/// Class root of the Rust-heap `alloc::string::String` (crate-stripped
/// identity `string::String`; the bare `String` spelling is still
/// produced by synthesized roots).
pub(crate) fn is_rust_heap_string_root(root: &str) -> bool {
    matches!(root, "String" | "string::String")
}

/// Leaf spellings of the rstr `STR` family (`ValueType::Str`).
///
/// `rstr.py` `GcStruct('rpy_string', ...)`: `TO._gckind == 'gc'`.
/// Shared by [`super::tuple_field_value_type`]. A Rust-heap `String` is
/// not this family (`is_rust_heap_string_root`).
pub(crate) fn is_rstr_str_family_spelling(spelling: &str) -> bool {
    matches!(
        spelling,
        "str"
            | "Wtf8"
            | "Wtf8Buf"
            | "Utf8Str"
            | "UnicodeValueStorage"
            | "BytesBlock"
            | "LowlevelStringHeader"
    )
}

/// Class identity of `pyre_object::pyobject::PyObject`, the `W_Root` port
/// (`bookkeeper.py Bookkeeper.getdesc`).
pub(crate) const W_ROOT_CLASS_ROOT: &str = "pyobject::PyObject";

/// Exact class-root spellings of the rstr `STR` / WTF-8 string family.
///
/// `class_identity_spelling` of the declarations:
/// - `pyre_object::unicodeobject::Utf8Str` → `unicodeobject::Utf8Str`
/// - `pyre_object::unicodeobject::UnicodeValueStorage` (`type` alias;
///   `resolve_adt_field` keeps the alias owner) →
///   `unicodeobject::UnicodeValueStorage`
/// - `pyre_object::bytesobject::BytesBlock` (`type BytesBlock = Utf8Str`,
///   unpeeled owner) → `bytesobject::BytesBlock`
/// - `pyre_object::dictmultiobject::BytesKey` → `dictmultiobject::BytesKey`
/// - `pyre_object::celldict::StrKey` → `celldict::StrKey`
/// - `rustpython_wtf8::Wtf8` / `Wtf8Buf` (crate-root) → `Wtf8` / `Wtf8Buf`
///
/// Bare leaves stay because [`charon_adt_to_ast_string`] still emits the
/// TypeDecl leaf for field-type AST strings
/// (`Bookkeeper.project_struct_field_type`).
pub(crate) const STR_FAMILY_CLASS_ROOTS: &[&str] = &[
    "unicodeobject::Utf8Str",
    "unicodeobject::UnicodeValueStorage",
    "bytesobject::BytesBlock",
    "dictmultiobject::BytesKey",
    "celldict::StrKey",
    "Wtf8",
    "Wtf8Buf",
    // [`charon_adt_to_ast_string`] field-type leaves:
    "Utf8Str",
    "UnicodeValueStorage",
    "BytesBlock",
    "BytesKey",
    "StrKey",
];

/// FieldRead `owner_root` of an rstr `STR` length word
/// (`LLHelpers.ll_strlen`). Produced by `resolve_adt_field` /
/// `class_identity_spelling` (aliases unpeeled).
pub(crate) const STR_LENGTH_FIELD_CLASS_ROOTS: &[&str] = &[
    "unicodeobject::Utf8Str",
    "unicodeobject::UnicodeValueStorage",
    "bytesobject::BytesBlock",
    "lowlevel_string::LowlevelStringHeader",
];

/// InstanceRepr `GcStruct._name` of STR oopspec receivers
/// (`jtransform.py Transformer._handle_stroruni_call`, `SoU.TO == rstr.STR`).
/// `rpy_string` is the synthetic rstr `STR` name (`rstr.py` `GcStruct`) and
/// is matched at the call site, not here.
pub(crate) const STR_OOPSPEC_CLASS_ROOTS: &[&str] =
    &["unicodeobject::Utf8Str", "bytesobject::BytesBlock"];

/// TypeDecl `name_path` of the rstr `STR` / WTF-8 declarations, crate kept.
///
/// `class_identity_spelling` / [`STR_FAMILY_CLASS_ROOTS`] store the
/// crate-stripped form (`unicodeobject::Utf8Str`). FunDecl `name_path`
/// keeps the crate (`pyre_object::unicodeobject::Utf8Str`); exact
/// membership of the stripped table misses that spelling, so
/// `__cast_instance_intrinsic` dest-is-str-family would not fire and
/// `shadow_stack_get as *mut Utf8Str` would stay `Ptr(GCREF)`.
/// `jtransform.py Transformer._handle_stroruni_call` checks `SoU.TO ==
/// rstr.STR` — the concrete type, not a suffix of an enclosing path.
pub(crate) const STR_FAMILY_DECLARED_PATHS: &[&str] = &[
    "pyre_object::unicodeobject::Utf8Str",
    "pyre_object::unicodeobject::UnicodeValueStorage",
    "pyre_object::bytesobject::BytesBlock",
    "pyre_object::dictmultiobject::BytesKey",
    "pyre_object::celldict::StrKey",
    "rustpython_wtf8::Wtf8",
    "rustpython_wtf8::Wtf8Buf",
];

pub(crate) fn is_str_family_class_root(root: &str) -> bool {
    STR_FAMILY_CLASS_ROOTS.contains(&root)
        || STR_FAMILY_DECLARED_PATHS.contains(&root)
        || is_rust_heap_string_root(root)
        || root == "str"
        || is_os_path_family_root(root)
        || is_os_path_family_root(&majit_ir::descr::canonical_struct_name(root))
}

/// Class-root / TypeDecl spelling of std `Path` / `PathBuf` / `OsStr` /
/// `OsString`.
///
/// `rpath.py` `_posix_rnormpath` annotates path values as `s_Str0`;
/// `annotator/model.py` `SomeString` is that one string type (`rstr.py`).
/// A lookalike (`other::PathBuf`) is not this family: after stripping
/// `std` / `alloc` / `core`, the first remaining module must be a std
/// path/ffi owner. A bare leaf (`PathBuf`) is not a resolved TypeDecl
/// path (`class_identity_spelling` of `std::path::PathBuf` is
/// `path::PathBuf`; Charon Ident arrays also emit
/// `std::ffi::os_str::OsString`). Callers that still see a CAST leaf
/// pass it through `canonical_struct_name` (TypeDecl `name_path`
/// module) before this predicate; [`is_str_family_class_root`] does
/// that so `valuetype_to_someshell` of `Ref(Some("PathBuf"))` is
/// `s_Str0`.
pub(crate) fn is_os_path_family_root(root: &str) -> bool {
    let leaf = root.rsplit("::").next().unwrap_or(root);
    if !matches!(leaf, "PathBuf" | "Path" | "OsString" | "OsStr") {
        return false;
    }
    if !root.contains("::") {
        return false;
    }
    let stripped = root
        .strip_prefix("std::")
        .or_else(|| root.strip_prefix("alloc::"))
        .or_else(|| root.strip_prefix("core::"))
        .unwrap_or(root);
    matches!(
        stripped.split("::").next().unwrap_or(""),
        "path" | "ffi" | "sys" | "sys_common" | "os_str"
    )
}

/// `Cow<str-family>` class-root spelling (`borrow::Cow<str>`,
/// `Cow<'static, str>`, `alloc::borrow::Cow<&str>`).
///
/// `unicodehelper.py str_decode_utf8` returns a plain str, so a live
/// Cow of a string payload is `SomeString`. `Cow<[u8]>` and any
/// non-string payload stay the Cow ADT. Distinct from
/// [`is_str_family_class_root`]: Cow is not an rstr `{hash, chars}`
/// header, only an identity view of one.
pub(crate) fn is_cow_str_family_class_root(root: &str) -> bool {
    cow_class_root_payload(root).is_some_and(|payload| {
        let payload = payload
            .trim()
            .trim_start_matches('&')
            .trim_start_matches("mut ");
        is_str_family_class_root(payload)
    })
}

/// Inner `B` of a `Cow<B>` / `Cow<'a, B>` class-root spelling, or `None`
/// when `root` is not a Cow leaf.
pub(crate) fn cow_class_root_generic_inner(root: &str) -> Option<&str> {
    let rest = if let Some(rest) = root.strip_prefix("Cow<") {
        rest
    } else {
        let i = root.find("::Cow<")?;
        &root[i + "::Cow<".len()..]
    };
    rest.strip_suffix('>')
}

fn cow_class_root_payload(root: &str) -> Option<&str> {
    let inner = cow_class_root_generic_inner(root)?;
    let mut depth = 0i32;
    let mut comma = None;
    let bytes = inner.as_bytes();
    for (i, c) in inner.char_indices() {
        match c {
            '<' | '(' | '[' => depth += 1,
            '>' if crate::front::typestr::is_thin_arrow_gt(bytes, i) => {}
            '>' | ')' | ']' => depth -= 1,
            ',' if depth == 0 => comma = Some(i),
            _ => {}
        }
    }
    let payload = match comma {
        Some(i) => inner[i + 1..].trim(),
        None => inner.trim(),
    };
    (!payload.is_empty()).then_some(payload)
}

/// A `*const T` / `*mut T` whose pointee is [`is_str_family_class_root`].
/// A Rust `&T` / owned `String` spelling has no raw-pointer prefix.
pub(crate) fn is_raw_ptr_to_str_family_spelling(ty: &str) -> bool {
    ty.strip_prefix("*const ")
        .or_else(|| ty.strip_prefix("*mut "))
        .is_some_and(|pointee| is_str_family_class_root(pointee.trim()))
}

/// Non-ADT pointees a classed-instance intern must not claim.
///
/// Str-family / GCREF / list / fn-ptr / primitive scalars already have
/// their own seeds. Not a name-keyed ADT match: the classed decision is
/// the pointee's TypeDecl or harvested layout
/// (`llannotation.py` `lltype_to_annotation`, `lltype.py`
/// `Struct._first_struct`).
pub(crate) fn raw_ptr_pointee_is_non_adt_spelling(ptr_ty: &str, pointee: &str) -> bool {
    let pointee = pointee.trim();
    is_str_family_class_root(pointee)
        || crate::annotator::bookkeeper::is_gcref_type_spelling(pointee)
        || majit_ir::descr::is_list_container_spelling(pointee)
        || majit_ir::descr::is_fn_ptr_spelling(ptr_ty)
        || majit_ir::descr::is_fn_ptr_spelling(pointee)
        || matches!(
            pointee,
            "CCHARP"
                | "u8"
                | "i8"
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
                | "bool"
                | "char"
                | "()"
                | "c_void"
        )
        || pointee.ends_with("::CCHARP")
        || pointee.ends_with("::c_void")
}

/// Reconstructs [`tyref_niche_option_gc_payload_spelling`] from a
/// class-root spelling. The stamp keeps a reference/raw-pointer wrapper
/// on the payload (`Option<&W_X>`, `Option<*mut PyObject>`), so a tagged
/// by-value `Option<W_X>` is not this family.
///
/// A GC instance payload is `annotator/model.py` `SomeInstance.noneify`
/// when the pointee's harvested layout gckind is Gc (`lltype.py`
/// `Struct._first_struct`,
/// [`crate::annotator::bookkeeper::owner_layout_gckind_is_gc_with`]). A
/// string-family payload is `SomeString.noneify` from its family, not
/// from gckind. No layout is not GC. A caller with no layouts must not
/// guess GC from the uppercase / `::` spelling. See
/// [`crate::annotator::bookkeeper::Bookkeeper::niche_option_gc_payload_annotation`].
pub(crate) fn is_niche_option_gc_payload_spelling(
    ty: &str,
    layouts: Option<&crate::codewriter::call::StructLayoutTable>,
) -> bool {
    let t = ty.trim();
    let Some(inner) = majit_ir::descr::option_payload_spelling(t) else {
        return false;
    };
    if majit_ir::descr::is_option_of_fn_ptr_spelling(t)
        || majit_ir::descr::is_option_of_u8_window_spelling(t)
        || majit_ir::descr::is_option_of_u8_window_spelling(majit_ir::descr::class_root_leaf(t))
        || majit_ir::descr::is_fn_ptr_spelling(inner)
    {
        return false;
    }
    if crate::annotator::bookkeeper::is_gcref_type_spelling(inner) {
        return false;
    }
    let (_, pointee) = peel_niche_option_payload_pointer(inner);
    if matches!(
        pointee,
        "CCHARP"
            | "u8"
            | "i8"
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
            | "bool"
            | "char"
            | "()"
            | "c_void"
    ) || pointee.ends_with("::CCHARP")
        || pointee.ends_with("::c_void")
        || pointee.starts_with("NonZero")
        || pointee.contains("::NonZero")
        || majit_ir::descr::is_list_container_spelling(inner)
        || majit_ir::descr::is_list_container_spelling(pointee)
        || inner == "*mut u8"
        || inner == "*const u8"
    {
        return false;
    }
    if is_str_family_class_root(inner)
        || is_str_family_class_root(pointee)
        || is_cow_str_family_class_root(inner)
        || is_cow_str_family_class_root(pointee)
        || is_raw_ptr_to_str_family_spelling(inner)
    {
        return true;
    }
    let (is_ptr, pointee) = intern_option_gc_pointee(inner);
    is_ptr
        && !pointee.is_empty()
        && layouts.is_some_and(|layouts| {
            crate::annotator::bookkeeper::owner_layout_gckind_is_gc_with(layouts, pointee)
        })
}

/// Pointer wrapper around a niche Option payload, or `(false, inner)` when
/// the payload is by-value. `NonNull` / `Box` / `Arc` / `Rc` are the same
/// one-word null niche as `&T`.
fn peel_niche_option_payload_pointer(inner: &str) -> (bool, &str) {
    let inner = inner.trim();
    if let Some(pointee) = inner
        .strip_prefix("*mut ")
        .or_else(|| inner.strip_prefix("*const "))
        .or_else(|| inner.strip_prefix("&mut "))
        .or_else(|| inner.strip_prefix('&'))
    {
        return (true, pointee.trim());
    }
    let leaf = majit_ir::descr::class_root_leaf(inner);
    let name = leaf.split('<').next().unwrap_or(leaf);
    if matches!(name, "NonNull" | "Box" | "Arc" | "Rc")
        && let Some(span) = majit_ir::descr::generic_args_span(leaf)
    {
        return (true, span[1..span.len() - 1].trim());
    }
    (false, inner)
}

/// The spelling-side twin of [`type_node_is_rustc_pointer_niche`].
/// True when rustc can niche `Option` over this payload: a reference
/// (`&T` / `&mut T`) or a `NonNull` / `Box` / `Arc` / `Rc` with generic
/// args. A raw `*mut T` / `*const T` has no invalid bit-pattern.
pub(crate) fn is_rustc_pointer_niche_spelling(ty: &str) -> bool {
    let ty = ty.trim();
    if ty.starts_with('&') {
        return true;
    }
    let leaf = majit_ir::descr::class_root_leaf(ty);
    let name = leaf.split('<').next().unwrap_or(leaf);
    matches!(name, "NonNull" | "Box" | "Arc" | "Rc")
        && majit_ir::descr::generic_args_span(leaf).is_some()
}

/// Pointer-niche payload pointee after every `*mut` / `&` / `NonNull`
/// wrapper. `is_ptr` is true when at least one wrapper was a pointer.
/// A type-alias leaf that the stamp did not resolve is not a pointer;
/// intern answers not-GC for it.
fn intern_option_gc_pointee(inner: &str) -> (bool, &str) {
    let mut cur = inner.trim();
    let mut is_ptr = false;
    for _ in 0..8 {
        let (p, next) = peel_niche_option_payload_pointer(cur);
        if !p {
            return (is_ptr, cur);
        }
        is_ptr = true;
        if next == cur {
            return (is_ptr, cur);
        }
        cur = next;
    }
    (is_ptr, cur)
}

/// Charon spelling of a raw pointer onto a str-family pointee, or `None`.
/// `&str` / `&Utf8Str` are `Ref` and stay out.
pub(in crate::front::mir) fn tyref_raw_ptr_to_str_family_spelling(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    if !tyref_is_raw_pointer(ty, llbc) {
        return None;
    }
    let spelling = tyref_to_ast_string(ty, llbc);
    is_raw_ptr_to_str_family_spelling(&spelling).then_some(spelling)
}

/// Charon spelling of a raw pointer onto a declared ADT, or `None`.
///
/// The pointee's `TypeDeclKind` (struct / enum / Opaque;
/// [`declared_adt_struct_id`] and its Opaque neighbour) decides, after
/// `type T = U` peel ([`type_node_peel_aliases`]). `llannotation.py`
/// `lltype_to_annotation` of `lltype.Ptr` of that container; gckind
/// follows `lltype.py` `Struct._first_struct`. An alias of a raw pointer
/// renders as the aliased pointer so intern sees `*mut …`, not the
/// alias leaf. `&T` / owned instances stay out.
pub(in crate::front::mir) fn tyref_raw_ptr_to_classed_instance_spelling(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let node = tyref_node(ty, llbc)?;
    let node_peeled = type_node_peel_aliases_subst(node, llbc)?;
    let node = node_peeled.as_ref();
    if !node.as_object().is_some_and(|o| o.contains_key("RawPtr")) {
        return None;
    }
    if tyref_is_gcref_spelling(ty, llbc) {
        return None;
    }
    let pointee = one_level_pointer_pointee(node, llbc)?;
    let pointee = strip_ty_wrappers(pointee.as_ref(), llbc)?;
    if !type_node_is_declared_classed_adt(pointee, llbc) {
        return None;
    }
    Some(alias_resolved_ast_string(node, llbc))
}

/// Declared struct / enum / Opaque pointee that is not a non-ADT family
/// (`llannotation.py` `lltype_to_annotation` of `lltype.Ptr`).
fn type_node_is_declared_classed_adt(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(node_cow) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node_cow.as_ref();
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    if type_decl_is_builtin_adt(td) {
        return false;
    }
    let declared =
        declared_adt_struct_id(node, llbc).is_some() || matches!(td.kind, TypeDeclKind::Opaque);
    if !declared {
        return false;
    }
    let path = td.item_meta.name_path_str();
    let stripped = strip_crate_prefix(&path);
    let root = adt_node_class_root_with(node, llbc, no_tombstoned_leaves()).unwrap_or(stripped);
    !raw_ptr_pointee_is_non_adt_spelling("", &path)
        && !raw_ptr_pointee_is_non_adt_spelling("", &root)
}

/// Class-root stamp of a substituted pointer-niche `Option<P>`.
///
/// `transform.py` `transform_dead_code` cuts every unfollowed link; that
/// is sound only when a possibly-None value is not annotated non-nullable.
/// `description.py` `cachedgraph` / `specialize.py` `default_specialize`
/// already carry the concrete signature. GCREF is
/// `llannotation.py` `lltype_to_annotation` → `SomePtr` (never a
/// noneified Instance: classed Instance ∪ Ptr is a UnionError). A GC
/// instance pointer is `model.py` `SomeInstance.noneify` via
/// [`registered_gc_ptr_class_root_with`] when the pointee is in
/// `gc_struct_ids`, including after one transparent rustc pointer-niche
/// peel ([`registered_gc_ptr_payload_root`]). Intern reconstructs that
/// from the class-root spelling with the pointee's layout gckind
/// ([`is_niche_option_gc_payload_spelling`]). The one-field pointer-niche
/// peel is reconstructed by
/// [`crate::annotator::bookkeeper::Bookkeeper::is_niche_option_gc_payload_spelling`]
/// from the payload's declared field row. Decide by the
/// substituted payload's declaration, never the graph name.
pub(in crate::front::mir) fn tyref_niche_option_gc_payload_spelling(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    let peeled = tyref_shared_borrow_option_pointee(ty, llbc);
    let option_ty = peeled.as_ref().unwrap_or(ty);
    if option_nonzero_word_kind(option_ty, llbc).is_some() {
        return None;
    }
    if !tyref_is_niche_option(option_ty, llbc) {
        return None;
    }
    if tyref_option_payload_is_fn_ptr(option_ty, llbc) {
        return None;
    }
    if owner_root_guard::tyref_is_option_of_guard(option_ty, llbc)
        || frame_anchor::tyref_is_option_of_anchor(option_ty, llbc)
        || rbigint_gc_root::tyref_is_option_of_root(option_ty, llbc)
    {
        return None;
    }
    if tyref_is_u8_window(option_ty, llbc) {
        return None;
    }
    let payload = crate::front::result_exc::tyref_option_payload(option_ty, llbc)?;
    let payload = resolved_option_payload_ty(&payload, llbc);
    let inner = niche_option_payload_inner_spelling(&payload, llbc);
    if tyref_is_gcref_spelling(&payload, llbc)
        || crate::annotator::bookkeeper::is_gcref_type_spelling(&inner)
    {
        // Existing GCREF Input arm / `gcref_ptr_annotation` (`SomePtr`).
        return Some(inner);
    }
    if tyref_is_raw_c_void_ptr(&payload, llbc) {
        return None;
    }
    // Storage-raw (`Option<&OwnedFd>`) is int-bank SomePtr, not a GC
    // instance. Check it before intern's layout gckind
    // (`is_niche_option_gc_payload_spelling`). A GC `&*mut T` is not
    // storage-raw (`declared_raw_adt_node` requires a raw struct).
    if niche_option_storage_raw_struct_root(option_ty, llbc, no_tombstoned_leaves()).is_some() {
        return None;
    }
    // Raw-enum borrow of a `rffi.py` `CStruct` payload enum.
    // `storage_raw_struct_root` requires `TypeDeclKind::Struct` + layout,
    // so an Enum pointee would otherwise hit the intern predicate's
    // uppercase `&T` heuristic and noneify. `ty_is_raw_address` /
    // `borrowed_pointee_is_raw_enum` classify this as int-bank.
    // A Rust-repr enum is `rclass.py` `getinstancerepr`.
    if let Some(payload_node) = tyref_node(&payload, llbc)
        && let Some(pointee) = one_level_pointer_pointee(payload_node, llbc)
    {
        let pointee = strip_ty_indirections(pointee.as_ref(), llbc).unwrap_or(pointee.as_ref());
        if borrowed_pointee_is_raw_enum(pointee, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
            return None;
        }
    }
    let option_of = format!("Option<{inner}>");
    // `rpath.py` `_posix_rnormpath` annotates path values as `s_Str0`;
    // intern of `Option<PathBuf>` is `SomeString.noneify`, the same
    // stamp as `Option<String>`.
    let str_family = tyref_is_string_or_os_path_family(&payload, llbc)
        || tyref_is_option_of_string_value(option_ty, llbc)
        || tyref_raw_ptr_pointee_is_string_value(&payload, llbc)
        || tyref_raw_ptr_to_str_family_spelling(&payload, llbc).is_some();
    // `container_declared_gc` is Some(true) for any ADT that is not
    // proven raw, including `MappedObj`. Only a registered GC pointer
    // (`gc_struct_ids`) is a GC instance here. A unique-impl
    // `TraitType` payload is resolved first; `&PyObjectRef` /
    // `&*mut T` retry after one shared-borrow peel.
    let gc_instance =
        registered_gc_ptr_payload_root(&payload, llbc, gc_struct_ids, raw_alloc_flavor_structs)
            .is_some();
    if str_family || gc_instance {
        Some(option_of)
    } else {
        None
    }
}

/// Concrete `T` of `Option<T>` after an associated-type projection
/// (`H::Value` → `*mut PyObject`). `tyref_option_payload` keeps the
/// `TraitType` node; `tyref_is_niche_option` already peels it before
/// the raw-pointer test. A unique impl binds the projection; several
/// impls still resolve when the projection's predicate matches one
/// (`assoc_value_for_matching_impl`). Zero or several matches stay
/// the original node and do not stamp.
fn resolved_option_payload_ty(payload: &TyRef, llbc: &Llbc) -> TyRef {
    tyref_node(payload, llbc)
        .and_then(|node| trait_payload_node(node, llbc))
        .and_then(|node| trait_assoc_projection_target(node, llbc))
        .unwrap_or_else(|| payload.clone())
}

/// [`registered_gc_ptr_class_root_with`] of a pointer-niche Option
/// payload, retrying after one shared borrow (`Option<&PyObjectRef>` /
/// `Option<&*mut T>`). The pointee's `gc_struct_ids` entry is the
/// gckind (`ptr_pointee_is_gc`); a name-keyed leaf is not.
fn registered_gc_ptr_payload_root(
    payload: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    let tomb = no_tombstoned_leaves();
    if let Some(root) = registered_gc_ptr_class_root_with(
        payload,
        llbc,
        tomb,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return Some(root);
    }
    let node = tyref_node(payload, llbc)?;
    if let Some(pointee) = type_node_shared_ref_pointee(node, llbc)
        && let Some(root) = registered_gc_ptr_class_root_with(
            &TyRef::Other(pointee.clone().into()),
            llbc,
            tomb,
            gc_struct_ids,
            raw_alloc_flavor_structs,
        )
    {
        return Some(root);
    }
    // Peel one `#[repr(transparent)]` rustc pointer-niche field
    // (`tyref_is_niche_option` uses the same one-peel rule).
    // `one_level_pointer_pointee` sees `NonNull` / `&` / thin Box, not a
    // newtype of one; the field is that pointer, and
    // `registered_gc_ptr_class_root_with` reads the GC pointee.
    // `rclass.py` `InstanceRepr.convert_const(None)` is `null_instance`.
    // A generic alias denotes the concrete newtype (`lltype.Typedef`).
    // `type_node_peel_one_transparent_field` fills the field from that
    // node's generics (`substitute_spill_typevars`).
    let peeled = type_node_peel_aliases_subst(node, llbc)?;
    let field = type_node_peel_one_transparent_field(peeled.as_ref(), llbc)?;
    if !type_node_is_rustc_pointer_niche(&field, llbc) {
        return None;
    }
    registered_gc_ptr_class_root_with(
        &TyRef::Other(field.into()),
        llbc,
        tomb,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    )
}

/// Payload spelling inside a niche-Option stamp. A shared/mut reference
/// keeps `&` / `&mut ` so `Option<&W_X>` does not collide with a tagged
/// by-value `Option<W_X>`. Raw pointers already keep `*mut` / `*const`.
/// Type aliases (`type T = *mut U`) render as the aliased pointer
/// ([`type_node_peel_aliases`]) so intern reconstructs from the
/// declaration target, never the alias leaf.
fn niche_option_payload_inner_spelling(payload: &TyRef, llbc: &Llbc) -> String {
    let Some(node) = tyref_node(payload, llbc) else {
        return tyref_to_ast_string(payload, llbc);
    };
    if let Some(pointee) = type_node_shared_ref_pointee(node, llbc) {
        return format!("&{}", alias_resolved_ast_string(pointee, llbc));
    }
    if type_node_is_mut_ref(node, llbc)
        && let Some(pointee) = type_node_mut_ref_pointee(node, llbc)
    {
        return format!("&mut {}", alias_resolved_ast_string(pointee, llbc));
    }
    alias_resolved_ast_string(node, llbc)
}

/// [`charon_type_value_to_ast_string`] of `node` after following
/// `type Alias<Args> = U` ([`type_node_peel_aliases_subst`]).
/// `Bookkeeper.getdesc` names that denoted class. A mismatched
/// argument count keeps `node`.
pub(in crate::front::mir) fn alias_resolved_ast_string(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> String {
    let peeled_owned = type_node_peel_aliases_subst(node, llbc);
    let peeled = peeled_owned.as_deref().unwrap_or(node);
    charon_type_value_to_ast_string(peeled, llbc, 0)
}

fn type_node_ref_pointee_and_mut<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<(&'l serde_json::Value, bool)> {
    for _ in 0..24 {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        if let Some(arr) = obj
            .get("HashConsedValue")
            .and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        let arr = obj.get("Ref").and_then(serde_json::Value::as_array)?;
        let kind = arr.get(2).and_then(serde_json::Value::as_str).unwrap_or("");
        let is_mut = kind.to_ascii_lowercase().contains("mut");
        return Some((arr.get(1)?, is_mut));
    }
    None
}

fn type_node_ref_pointee<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    type_node_ref_pointee_and_mut(node, llbc).map(|(pointee, _)| pointee)
}

fn type_node_mut_ref_pointee<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    type_node_ref_pointee_and_mut(node, llbc)
        .and_then(|(pointee, is_mut)| is_mut.then_some(pointee))
}

/// lltype identity of the rstr `STR` `{hash, len}` overlay
/// ([`STR_LENGTH_FIELD_CLASS_ROOTS`]). One crate-prefix peel while the
/// remainder stays module-qualified: `other::LowlevelStringHeader` is a
/// different type. Dest overlay uses this so `bh_lowlevel_string_len`
/// stays `Ptr(STR)` FieldRead, not a raw `SomePtr` recast.
fn is_str_length_overlay_declaration(path: &str) -> bool {
    if is_str_length_field_class_root(path) {
        return true;
    }
    let stripped = strip_crate_prefix(path);
    stripped != path && stripped.contains("::") && is_str_length_field_class_root(&stripped)
}

pub(crate) fn is_str_length_field_class_root(root: &str) -> bool {
    STR_LENGTH_FIELD_CLASS_ROOTS.contains(&root)
}

pub(crate) fn is_str_oopspec_class_root(root: &str) -> bool {
    STR_OOPSPEC_CLASS_ROOTS.contains(&root)
}

/// Crate-root `class_identity_spelling` of `rustpython_wtf8::Wtf8`, plus
/// the crate-prefixed FunDecl `name_path` segments
/// (`unspecialized_fun_segments`).
fn is_declared_wtf8_owner(owner: &str) -> bool {
    matches!(owner, "Wtf8" | "rustpython_wtf8::Wtf8")
}

/// Crate-root `class_identity_spelling` of `rustpython_wtf8::Wtf8Buf`, plus
/// the crate-prefixed FunDecl `name_path` segments.
fn is_declared_wtf8buf_owner(owner: &str) -> bool {
    matches!(owner, "Wtf8Buf" | "rustpython_wtf8::Wtf8Buf")
}

/// Crate-root leaves of the rstr `STR` layout set. The last-component
/// match accepted these names; declaration-path identity keeps them
/// when the path *is* the leaf (`charon_adt_to_ast_string` field
/// spelling) and still rejects `other::Utf8Str` (a crate-prefix peel
/// requires the remainder to stay module-qualified).
const STR_LAYOUT_LEAVES: &[&str] = &[
    "Wtf8",
    "Wtf8Buf",
    "Utf8Str",
    "UnicodeValueStorage",
    "BytesBlock",
    "LowlevelStringHeader",
];

/// Layout is rstr `STR` (`[hash, length, chars]`): the WTF-8 wrappers,
/// `Utf8Str` / `UnicodeValueStorage`, `BytesBlock`, and the blackhole
/// `{hash, len}` overlay `LowlevelStringHeader`. Identity is the
/// declaration path (module-qualified overlay / WTF-8 owners, one
/// crate-prefix peel while the remainder stays module-qualified, or
/// an exact crate-root leaf), so `other::Utf8Str` is a different type.
/// `celldict::StrKey` / `dictmultiobject::BytesKey` wrap a STR pointer
/// and are not this layout.
/// Dest-Str restore (`ptr_cast_marker`) uses this set: `op_gc_restore_root`
/// recasts with the livevar's own lltype, and `GCRefRepr.convert_from_to`
/// is `cast_opaque_ptr` onto `r_to.lowleveltype`.
pub(crate) fn is_rstr_str_layout_declaration(path: &str) -> bool {
    is_str_length_overlay_declaration(path)
        || is_wtf8_str_layout_declaration(path)
        || STR_LAYOUT_LEAVES.contains(&path)
}

fn is_wtf8_str_layout_declaration(path: &str) -> bool {
    if is_declared_wtf8_owner(path) || is_declared_wtf8buf_owner(path) {
        return true;
    }
    let stripped = strip_crate_prefix(path);
    stripped != path
        && stripped.contains("::")
        && (is_declared_wtf8_owner(&stripped) || is_declared_wtf8buf_owner(&stripped))
}

/// `Wtf8::new` / `Wtf8Buf::from_string` / `From<&str> for Wtf8Buf` — the
/// wrap of a string-family value into the WTF-8 buffer, an identity at
/// the annotation level (`rstr.py` has one string type).
pub(in crate::front::mir) fn wtf8_string_identity_segments(segments: &[String]) -> bool {
    if segments.len() < 2 {
        return false;
    }
    let last = segments[segments.len() - 1].as_str();
    let owner = |end: usize| segments[..end].join("::");
    if last == "from_string" && is_declared_wtf8buf_owner(&owner(segments.len() - 1)) {
        return true;
    }
    if last == "new" && is_declared_wtf8_owner(&owner(segments.len() - 1)) {
        return true;
    }
    if segments.len() >= 3
        && last == "from"
        && is_trait_impl_identity_segment(&segments[segments.len() - 2])
    {
        let impl_seg = segments[segments.len() - 2].as_str();
        return impl_seg.contains("From<")
            && impl_seg.contains("&str")
            && is_declared_wtf8buf_owner(&owner(segments.len() - 2));
    }
    false
}

/// Identity-view family: rstr `STR` wrappers, a rust-heap `String`, or
/// `Cow<str-family>` (`unicodehelper.py str_decode_utf8` returns a
/// plain str; the Cow ADT is that rstr).
///
/// `as_bytes` / `to_string` are identity on either spelling (`rstr.py`
/// has one string type). `as_str` / `as_ref` / `deref` of an already-STR
/// word are identity; of a rust-heap header they are `Repr.rtype_str`.
/// A rust-heap `String` still paints `ValueType::Ref` so `ll_strconcat`
/// does not consume a `{cap, ptr, len}` header. `Cow<str>` paints
/// `ValueType::Str` ([`tyref_is_cow_str`]).
pub(in crate::front::mir) fn tyref_is_string_family(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_string_value(ty, llbc)
        || tyref_is_rust_heap_string(ty, llbc)
        || tyref_is_cow_str(ty, llbc)
}

/// `Path` / `PathBuf` / `OsStr` / `OsString` behind the usual wrappers.
///
/// Kept out of [`tyref_is_string_family`] so `PathBuf::deref` → `&Path`
/// is not the string-family identity alias; `From` / `Into` between this
/// family and a string-family value is identity at annotation
/// (`rpath.py` `s_Str0`).
pub(in crate::front::mir) fn tyref_is_os_path_family(ty: &TyRef, llbc: &Llbc) -> bool {
    adt_path_of_tyref(ty, llbc).is_some_and(|p| is_os_path_family_root(&p))
}

/// String-family or os-path-family: the annotation identity `From` /
/// `Into` uses, and the `Option` payload that intern's as a nullable
/// string (`rstr.py` one string type; `rpath.py` `_posix_rnormpath`
/// `s_Str0`). Kept as a union of the two family predicates so
/// `PathBuf::deref` stays out of [`tyref_is_string_family`].
pub(in crate::front::mir) fn tyref_is_string_or_os_path_family(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_string_family(ty, llbc) || tyref_is_os_path_family(ty, llbc)
}

/// Whether a `TyRef` resolves (behind the usual wrappers) to `rstring.py`'s
/// `StringBuilder`, spelled `pyre_object::rstring::StringBuilder`: a
/// `SomeStringBuilder` value (`STRINGBUILDERPTR`), whatever word the Rust
/// struct holds. A borrow of it is the same builder.
pub(in crate::front::mir) fn tyref_is_string_builder(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(adt_node_def_id)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| td.item_meta.name_path_str() == STRING_BUILDER_PATH)
}

/// The `name_path` of `rstring.py`'s `StringBuilder` in pyre-object.
pub(in crate::front::mir) const STRING_BUILDER_PATH: &str = "pyre_object::rstring::StringBuilder";

/// Whether a `TyRef` resolves (behind `Ref`/dedup/hash-cons wrappers) to
/// the `str` builtin — the unsized string slice (`{"Builtin": "Str"}`).
/// Distinct from `[u8]` (the `Slice` builtin) and from `[T]`/`Box`/named
/// ADTs, so it pins the string-family result of a `String -> &str` view
/// apart from `String`'s sibling `AsRef<[u8]>` / `AsRef<OsStr>` impls.
pub(in crate::front::mir) fn tyref_strips_to_str(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(|n| n.get("Adt"))
        .and_then(type_decl_ref_builtin)
        == Some("Str")
}

/// Whether a `TyRef` resolves (behind `Ref`/dedup/hash-cons wrappers) to
/// a slice: the top-level `{"Slice": [elem, …]}` node or the ADT
/// `builtin: "Slice"`. Distinct from [`tyref_strips_to_str`].
pub(in crate::front::mir) fn tyref_strips_to_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    node.get("Slice").is_some() || node.get("Adt").and_then(type_decl_ref_builtin) == Some("Slice")
}

/// `alloc::borrow::Cow<B>` whose borrowed form `B` is string-family
/// (`Cow<str>` / `Cow<&str>` / `Cow<String>`).
///
/// `unicodehelper.py str_decode_utf8` returns a plain str, so a live
/// `Cow<str>` value is `SomeString` (`rstr.py` has one string type) —
/// not a `SomeInstance` of the Cow ADT. `Cow<[u8]>` and any non-string
/// payload stay the Cow enum. Payload membership uses the rstr / rust-heap
/// string predicates directly so this does not recurse through
/// [`tyref_is_string_family`].
///
/// A use-site whose `generics.types` is empty or a TypeVar still paints
/// when the interned class root carries a str-family suffix
/// (`borrow::Cow<str>`): that is the `Option::map` mergeinputargs slot
/// the payload-enum paint otherwise seeds as `SomeInstance`.
pub(in crate::front::mir) fn tyref_is_cow_str(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(path) = adt_path_of_tyref(ty, llbc) else {
        return false;
    };
    if !path.ends_with("::Cow") {
        return false;
    }
    if tyref_cow_payload_is_str_family(ty, llbc) {
        return true;
    }
    tyref_class_root_with(ty, llbc, no_tombstoned_leaves())
        .as_deref()
        .is_some_and(is_cow_str_family_class_root)
}

fn tyref_cow_payload_is_str_family(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_cow_payload_ty(ty, llbc).is_some_and(|payload| {
        tyref_is_string_value(&payload, llbc)
            || tyref_is_rust_heap_string(&payload, llbc)
            || tyref_strips_to_str(&payload, llbc)
    })
}

/// `B` of `Cow<'a, B>`. Charon puts only type arguments in `generics.types`,
/// so the payload is the last entry (one-arg `Cow<str>` or a two-arg
/// encoding that still lists `B` last).
fn tyref_cow_payload_ty(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let adt = tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))?
        .as_object()?
        .get("Adt")?
        .as_object()?;
    let node = type_decl_ref_generics(adt, llbc)?
        .as_object()?
        .get("types")?
        .as_array()?
        .last()?;
    match serde_json::from_value(node.clone()) {
        Ok(parsed) => Some(parsed),
        Err(_) => Some(TyRef::Other(node.clone().into())),
    }
}

/// `<String as AsRef<[u8]>>::as_ref` / `<str as AsRef<[u8]>>::as_ref`: std
/// defines it as `self.as_bytes()`, so on a string-family receiver it is the
/// same byte view as `as_bytes`.
pub(in crate::front::mir) fn is_as_ref_byte_view(
    leaf: Option<&str>,
    dest_ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    leaf == Some("as_ref")
        && (tyref_is_shared_u8_slice(dest_ty, llbc) || tyref_is_adt_shared_u8_slice(dest_ty, llbc))
}

/// Whether a `TyRef` resolves (behind `Ref` / dedup wrappers) to a
/// string-family value whose storage is rstr `STR`:
/// the `rustpython_wtf8` `Wtf8` / `Wtf8Buf` wrappers, pyre's `BytesBlock`
/// owner, `Utf8Str`, the `{Builtin: "Str"}` node. A shared `&[u8]` /
/// `*const [u8]` is a fat window, not this family. A Rust-heap
/// `alloc::string::String` is Vec-shaped (`{cap, ptr, len}`) and is not
/// this family.
pub(in crate::front::mir) fn tyref_is_string_value(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    node_is_string_value(node, llbc)
}

/// One-word STR view: `&[u8]` / `&str` / the string ADT itself.
/// `&&[u8]` / `&&str` is a reborrow of that word, not a second `Ptr(STR)`.
pub(in crate::front::mir) fn tyref_is_one_word_str_view(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_u8_window(ty, llbc) {
        return true;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    if let Some(arr) = node.get("Ref").and_then(serde_json::Value::as_array) {
        let Some(pointee) = arr.get(1).and_then(|p| strip_ty_indirections(p, llbc)) else {
            return false;
        };
        if pointee.get("Ref").is_some() {
            return false;
        }
        return node_is_string_value(pointee, llbc);
    }
    node_is_string_value(node, llbc)
}

enum ByValueStructShape<'l> {
    Struct(&'l TypeDecl),
    NotInline,
    Unknown,
}

/// A field type that is itself an inlined `lltype.Struct`, not a pointer
/// word and not a type the rtyper already represents as one value.
///
/// `heaptracker.all_fielddescrs` recurses on `isinstance(FIELD,
/// lltype.Struct)` and emits one descr per leaf; a `Ptr`, `Box`, or
/// `Vec` stays a single stored word. `Transformer.zero_contents` is the
/// same split: a Struct field is walked, a Ptr is one `setfield` of the
/// STRUCT's own name (`get_field_descr`). A transparent GC handle's
/// field-row spelling is that pointer
/// ([`transparent_handle_field_spelling`]). A one-word std handle that
/// is not `repr(transparent)` (unique sized pointer plus ZST markers:
/// `Rc`, `Arc`) is `lltype.Ptr` too
/// ([`one_word_handle_payload_field`] /
/// [`tyref_one_word_handle_payload_field`], the Field-projection
/// identity); `all_fielddescrs` does not recurse, so
/// `PyreDecodeContext.pos_delta` is one
/// `getfield(PyreDecodeContext, "pos_delta")`. A `repr(transparent)` scalar wrapper
/// is that word ([`tyref_transparent_inner_value_type`]); copying its fields would getattr them on Integer and `getfield_raw_r` a marker.
///
/// Maps the tri-state classifier back to `Option`: both proven
/// non-struct and unresolved stay `None`.
pub(in crate::front::mir) fn tyref_by_value_struct_decl<'l>(
    ty: &TyRef,
    llbc: &'l Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<&'l TypeDecl> {
    match tyref_by_value_struct_shape(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        ByValueStructShape::Struct(td) => Some(td),
        ByValueStructShape::NotInline | ByValueStructShape::Unknown => None,
    }
}

fn tyref_by_value_struct_shape<'l>(
    ty: &TyRef,
    llbc: &'l Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> ByValueStructShape<'l> {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return ByValueStructShape::Unknown;
    };
    let Some(obj) = node.as_object() else {
        return ByValueStructShape::Unknown;
    };
    if obj.contains_key("Ref") || obj.contains_key("RawPtr") {
        return ByValueStructShape::NotInline;
    }
    if type_node_is_thin_box(node, llbc) {
        return ByValueStructShape::NotInline;
    }
    if !obj.contains_key("Adt") {
        // Only a recognized non-struct kind proves absence
        // (`lltype.Struct._first_struct` inspects a concrete field type).
        // `TypeVar`, `TraitType`, `DynTrait` and any other kind leave the
        // shape unresolved.
        return if [
            "Scalar", "Literal", "Never", "FnPtr", "FnDef", "Array", "Slice",
        ]
        .iter()
        .any(|k| obj.contains_key(*k))
        {
            ByValueStructShape::NotInline
        } else {
            ByValueStructShape::Unknown
        };
    }
    let Some(id) = adt_node_def_id(node) else {
        let builtin = obj
            .get("Adt")
            .and_then(|v| v.as_object())
            .and_then(|adt| adt.get("builtin"))
            .and_then(|v| v.as_str());
        return match builtin {
            Some(b) if b != "Box" => ByValueStructShape::NotInline,
            _ => ByValueStructShape::Unknown,
        };
    };
    let Some(td) = llbc.type_by_id(id) else {
        return ByValueStructShape::Unknown;
    };
    if type_decl_is_builtin_adt(td) || type_decl_is_closure_env(td) {
        return ByValueStructShape::NotInline;
    }
    if td.item_meta.name_path_str() == "alloc::boxed::Box" {
        return ByValueStructShape::NotInline;
    }
    // `Cell<T>` / `UnsafeCell<T>` are the slot, not a nested RPython
    // struct (`nestedscope.py CellFamily.ever_mutated`). Expanding the
    // payload as `{field}.value` misses fielddescrof.
    if tyref_is_unsafecell(ty, llbc) || tyref_is_std_cell(ty, llbc) {
        return ByValueStructShape::NotInline;
    }
    let path = td.item_meta.name_path();
    if path == "cell::Cell"
        || path == "cell::UnsafeCell"
        || path.ends_with("::UnsafeCell")
        || path.ends_with("::cell::Cell")
    {
        return ByValueStructShape::NotInline;
    }
    if !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return ByValueStructShape::NotInline;
    }
    if field_ty_is_inline_vec(ty, llbc) || tyref_is_string_value(ty, llbc) {
        return ByValueStructShape::NotInline;
    }
    if transparent_handle_field_spelling(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    )
    .is_some()
    {
        return ByValueStructShape::NotInline;
    }
    if tyref_one_word_handle_payload_field(ty, llbc, tombstoned).is_some() {
        return ByValueStructShape::NotInline;
    }
    // A GC handle is one pointer word (`gc_ref_pointer`). `all_fielddescrs`
    // does not recurse into Ptr; `InstanceRepr.setfield` writes one field.
    // A published copy can lose `repr.transparent` while still being that
    // handle, so the transparent-handle spelling above misses it and a
    // leaf-copy would getattr the container field plus the handle's inner
    // field as a dotted path (`expand_pop_roots` reloads the handle word
    // into the same field it came from).
    //
    // A thin transparent `RawPtr` is that same one word when
    // `gc_ref_pointer` is false (`ValueType::Str`, `rstr.STRPTR`).
    // `lltype.py` `Ptr` is one word. `heaptracker.py` `all_fielddescrs`
    // recurses only into `lltype.Struct`. `rordereddict.py`
    // `_ll_dict_del_entry` stores `entry.key` as one field. A fat
    // pointee (`str`, `[T]`, `dyn`; `fat_ptr_layout::spelling_is_fat_ptr`)
    // is two words. An unsized slice paints `Ref`, so the
    // `gc_ref_pointer` exit would drop the metadata word; the aggregate
    // copy stays.
    let raw_spelling = transparent_rawptr_payload_spelling(td, node, llbc, tombstoned);
    let raw_is_fat = raw_spelling
        .as_deref()
        .is_some_and(crate::fat_ptr_layout::spelling_is_fat_ptr);
    if !raw_is_fat
        && gc_ref_pointer(
            ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            0,
            raw_alloc_flavor_structs,
            struct_fields,
        )
    {
        return ByValueStructShape::NotInline;
    }
    if !raw_is_fat && raw_spelling.is_some() {
        return ByValueStructShape::NotInline;
    }
    // One integer word is not an inlined STRUCT. `getcalldescr` reads
    // that lltype off the value (`call.py`); leaf-copy would GETFIELD
    // `__pos_0` with the Int as the base (`VersionTag(u64)`).
    if let TypeDeclKind::Struct(fields) = &td.kind
        && integer_newtype_inner_field(td, fields, llbc, gc_struct_ids).is_some()
    {
        return ByValueStructShape::NotInline;
    }
    // A transparent wrapper over a scalar or STR pointer is that word
    // (`lltype.py` has no substruct for it), so it is not an inlined struct.
    // A STR pointer (`StrKey(*mut Utf8Str)`, `BytesKey(*mut BytesBlock)`)
    // is `Ptr(STR)` (`rordereddict.py` `get_ll_dict` key; construction
    // and `.0` are identity); leaf-copy would setattr `key.__pos_0` on
    // the entry STRUCT.
    if !raw_is_fat
        && let Some(inner) = tyref_transparent_inner_value_type(
            ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )
        && (value_type_is_transparent_scalar_word(&inner) || matches!(inner, ValueType::Str))
    {
        return ByValueStructShape::NotInline;
    }
    ByValueStructShape::Struct(td)
}

/// By-value ADT after leaving `Ref` and `RawPtr` in place.
///
/// `Box<T>` and a thin box are addresses, not the pointee. [`strip_ty_wrappers`]
/// peels `Ref`, so it is the wrong peel for this question.
fn exception_class_by_value_adt<'a>(ty: &TyRef, llbc: &'a Llbc) -> Option<&'a TypeDecl> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc))?;
    let obj = node.as_object()?;
    if obj.contains_key("Ref") || obj.contains_key("RawPtr") {
        return None;
    }
    if type_node_is_thin_box(node, llbc) {
        return None;
    }
    let id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(id)?;
    if td.item_meta.name_path_str() == "alloc::boxed::Box" {
        return None;
    }
    Some(td)
}

/// By-value `alloc::string::String`. A borrow or raw pointer is the
/// address: [`exception_class_by_value_adt`] leaves `Ref` and `RawPtr`
/// in place.
pub(in crate::front::mir) fn tyref_is_by_value_alloc_string(ty: &TyRef, llbc: &Llbc) -> bool {
    exception_class_by_value_adt(ty, llbc)
        .is_some_and(|td| td.item_meta.name_path_str() == "alloc::string::String")
}

/// Row spelling of an RPython list of str.
///
/// `project_struct_field_type` maps this to an unresized `SomeList` of
/// `s_str0()`. `FixedSizeListRepr` lowers that to one
/// `Ptr(GcArray(GCREF))` word: `externalvsinternal(..., gcref=True)`
/// wraps `Ptr(STR)`. A marked exception class stores a by-value
/// `Vec<String>` as that word (`ArgErrMissing.__init__` stores
/// `missing` as a list of str). The spelling is not `Vec<String>` and
/// not `Slice<String>`: those stay the rust header and the slice the
/// projectors already know.
pub(crate) const RPY_LIST_OF_STR: &str = "rpy_list_of_str";

/// By-value `Vec<String>` (`alloc::vec::Vec` whose first type argument
/// is by-value `alloc::string::String`). A borrow or raw pointer is the
/// address. The allocator parameter, when Charon keeps it, is not an item.
pub(in crate::front::mir) fn tyref_is_by_value_vec_string(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(td) = exception_class_by_value_adt(ty, llbc) else {
        return false;
    };
    if td.item_meta.name_path_str() != "alloc::vec::Vec" {
        return false;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let args = adt_node_type_subst(node, llbc);
    if !matches!(args.len(), 1 | 2) {
        return false;
    }
    let Some(item) = args.first() else {
        return false;
    };
    tyref_is_by_value_alloc_string(&TyRef::Other(item.clone().into()), llbc)
}

/// By-value raw-flavor struct: one `*mut T` word on a marked exception
/// class (`rclass.py` `getgcflavor`, the same pointer `Ptr(raw STRUCT)`
/// a declared `*mut T` field already publishes).
pub(in crate::front::mir) struct ExceptionClassRawOwnedAttr {
    pub spelling: String,
    pub class_root: String,
    pub type_path: String,
    pub size: u64,
    pub align: u64,
}

/// By-value struct whose TypeDecl is in the harvested raw-flavor set.
///
/// A `Ref` or `RawPtr` stays the address ([`exception_class_by_value_adt`]).
/// An opaque `Vec` is not a struct. The raw marker is what makes the
/// by-value value one pointer word.
pub(in crate::front::mir) fn tyref_is_by_value_raw_flavor_struct(
    ty: &TyRef,
    llbc: &Llbc,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let Some(td) = exception_class_by_value_adt(ty, llbc) else {
        return false;
    };
    if !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return false;
    }
    crate::front::llbc_hints::alloc_flavor_raw_contains(
        raw_alloc_flavor_structs,
        td.item_meta.name_path_str(),
    )
}

/// Pointer row for a by-value raw-flavor struct field.
///
/// `None` when the field is not that struct. The spelling is
/// [`super::annotation_struct_field_type`] of a synthesized `*mut T`,
/// and the class root is [`flavor_raw_pointer_class_root`] of that
/// pointer. A missing type node, class root, or layout size/align is a
/// placement failure: the store would otherwise copy the struct inline.
pub(in crate::front::mir) fn exception_class_raw_owned_attr(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ExceptionClassRawOwnedAttr> {
    if !tyref_is_by_value_raw_flavor_struct(ty, llbc, raw_alloc_flavor_structs) {
        return None;
    }
    let td = exception_class_by_value_adt(ty, llbc).expect("raw-flavor struct decl");
    let type_path = td.item_meta.name_path();
    let node = tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .unwrap_or_else(|| panic!("raw-owned attr {type_path} has no type node"));
    let pointer = TyRef::Other(serde_json::json!({"RawPtr": [node, "Mut"]}).into());
    let spelling = super::annotation_struct_field_type(
        &pointer,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        ambiguous_leaves,
        struct_fields,
    );
    let class_root =
        flavor_raw_pointer_class_root(&pointer, llbc, tombstoned, raw_alloc_flavor_structs)
            .unwrap_or_else(|| panic!("raw-owned attr {type_path} has no class root"));
    let target = std::env::var("TARGET").unwrap_or_default();
    let layout = match td.layout_for_target(llbc, &target) {
        Ok(Some(layout)) => layout,
        Ok(None) => panic!("raw-owned attr {type_path} has no layout"),
        Err(LayoutUseError::AbsentOnTarget { .. }) => return None,
    };
    let size = layout
        .size
        .unwrap_or_else(|| panic!("raw-owned attr {type_path} has no size"));
    let align = layout
        .align
        .unwrap_or_else(|| panic!("raw-owned attr {type_path} has no align"));
    Some(ExceptionClassRawOwnedAttr {
        spelling,
        class_root,
        type_path,
        size,
        align,
    })
}

/// Whether a marked-enum variant field is one translated word.
///
/// A by-value `String` is one rstr word (`Ptr(STR)`). A by-value
/// `Vec<String>` is one list-of-str word (`Ptr(GcArray(GCREF))`).
/// A by-value raw-flavor struct is one `*mut T` word. A `Vec` whose
/// items are not one word and not that string list, a by-value
/// `VecDeque`, and a by-value multi-word struct that is not raw-flavor
/// are not. A pointer or borrow of those types is the address.
/// `Wtf8Buf`, a `Vec` of one-word items, scalars, and GC refs are.
pub(in crate::front::mir) fn exception_class_attr_is_one_word(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    if tyref_is_by_value_alloc_string(ty, llbc) {
        return true;
    }
    if tyref_is_by_value_vec_string(ty, llbc) {
        return true;
    }
    if tyref_is_string_value(ty, llbc) {
        return true;
    }
    if super::views::tyref_rust_vec_item_kind(ty, llbc).is_some() {
        return true;
    }
    if exception_class_by_value_adt(ty, llbc).is_some_and(|td| {
        let path = td.item_meta.name_path_str();
        path == "alloc::vec::Vec" || path == "alloc::collections::vec_deque::VecDeque"
    }) {
        return false;
    }
    let Some(td) = tyref_by_value_struct_decl(
        ty,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) else {
        return true;
    };
    let path = td.item_meta.name_path_str();
    if crate::front::llbc_hints::alloc_flavor_raw_contains(raw_alloc_flavor_structs, &path) {
        return true;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    let size = harvest_layout_for_target(td, llbc, &target).and_then(|layout| layout.size);
    let word = crate::layout::target_word_size() as u64;
    matches!(size, Some(size) if size <= word)
}

/// `Struct` declarations of one artefact by owner spelling, for [`type_decl_by_owner_root`].
pub(in crate::front::mir) struct StructDeclsByOwner {
    /// `(spelling, table position)` for each `Struct` decl's `name_path()` and its
    /// `strip_crate_prefix` form, sorted; the smallest position per spelling is the first
    /// decl in table order.
    pub(in crate::front::mir) exact: Vec<(String, usize)>,
    /// `(last path segment, table position)` for each `Struct` decl, sorted.
    pub(in crate::front::mir) leaf: Vec<(String, usize)>,
}

pub(in crate::front::mir) fn struct_decls_by_owner(llbc: &Llbc) -> &StructDeclsByOwner {
    llbc_derived(llbc).struct_decls_by_owner.get_or_init(|| {
        let mut exact = Vec::new();
        let mut leaf = Vec::new();
        for (i, td) in llbc.file.translated.type_decls.iter().enumerate() {
            let Some(td) = td else {
                continue;
            };
            if !matches!(td.kind, TypeDeclKind::Struct(_)) {
                continue;
            }
            let path = td.item_meta.name_path();
            exact.push((path.clone(), i));
            exact.push((strip_crate_prefix(&path), i));
            leaf.push((path.rsplit("::").next().unwrap_or(&path).to_string(), i));
        }
        exact.sort_unstable();
        leaf.sort_unstable();
        StructDeclsByOwner { exact, leaf }
    })
}

fn type_decl_by_owner_root<'l>(llbc: &'l Llbc, owner: &str) -> Option<&'l TypeDecl> {
    let index = struct_decls_by_owner(llbc);
    decl_by_owner_keys(&index.exact, &index.leaf, llbc, owner).or_else(|| {
        // Instantiation suffix is a class-root paint, not a TypeDecl.
        // `Request<Utf8Drive>` shares the `Request` declaration
        // (`inline_struct_field_leaves` / `heaptracker.all_fielddescrs`).
        let stripped = majit_ir::descr::strip_generic_args(owner);
        (stripped.as_ref() != owner)
            .then(|| decl_by_owner_keys(&index.exact, &index.leaf, llbc, stripped.as_ref()))
            .flatten()
    })
}

fn decl_by_owner_keys<'l>(
    exact: &[(String, usize)],
    leaf: &[(String, usize)],
    llbc: &'l Llbc,
    owner: &str,
) -> Option<&'l TypeDecl> {
    let start = exact.partition_point(|(k, _)| k.as_str() < owner);
    if let Some((key, pos)) = exact.get(start)
        && key == owner
    {
        return llbc.type_by_id(*pos as u64);
    }
    let owner_leaf = owner.rsplit("::").next().unwrap_or(owner);
    let start = leaf.partition_point(|(k, _)| k.as_str() < owner_leaf);
    let end = leaf.partition_point(|(k, _)| k.as_str() <= owner_leaf);
    match &leaf[start..end] {
        [(_, pos)] => llbc.type_by_id(*pos as u64),
        _ => None,
    }
}

pub(in crate::front::mir) fn struct_copy_owner_keys(
    td: &TypeDecl,
    tombstoned: &std::collections::HashSet<String>,
) -> (String, majit_ir::descr::StructId) {
    let name_path = td.item_meta.name_path_str();
    let owner_root = if type_decl_is_closure_env(td) {
        closure_env_class_identity(td, tombstoned)
    } else {
        class_identity_spelling(&name_path, tombstoned)
    };
    let owner_id =
        majit_ir::descr::StructId::from_canonical(&decl_path_for_tombstone(&name_path, tombstoned));
    (owner_root, owner_id)
}

pub(in crate::front::mir) fn type_decl_struct_field_offset(
    td: &TypeDecl,
    llbc: &Llbc,
    field_idx: usize,
) -> Option<u64> {
    let target = std::env::var("TARGET").unwrap_or_default();
    harvest_layout_for_target(td, llbc, &target)
        .and_then(|layout| layout.struct_field_offset(field_idx))
}

/// `lltype.py` `Struct._first_struct`: the declared first field when it is a
/// Struct of the same gckind. RPython layouts are declaration-ordered, so
/// field 0 is also offset 0 and `cast_pointer` parent/child addresses
/// coincide. A later field that `repr(Rust)` places at offset 0 is
/// composition, not a parent. Field 0 that moved off offset 0 is also not a
/// parent.
pub(in crate::front::mir) fn is_first_struct_field(field_idx: usize, offset: Option<u64>) -> bool {
    field_idx == 0 && offset == Some(0)
}

/// Leaves of by-value struct `td`, relative to `td`.
///
/// `instantiated` is the use-site type of `td` (generic arguments
/// included). Each field type is resolved with
/// [`substitute_spill_typevars`] before the walk decides whether the
/// field is a nested by-value struct — `heaptracker.all_fielddescrs`
/// walks the instantiated STRUCT.
///
/// A `#[repr(transparent)]` wrapper ([`TypeDecl::is_repr_transparent`] /
/// [`tyref_transparent_nonzst_field`]) whose unique non-ZST field is a
/// by-value struct contributes that payload's leaves with the payload's
/// own field spelling. The wrapper has no layout of its own, so it adds
/// no container segment (`transparent_by_value_inner_fields` /
/// `celldict.py` `erase({})`). An ordinary nested struct still goes
/// through `nest_inline_leaf`.
///
/// A leaf peels the leading `_first_struct` hops of its containment path
/// (`lltype.py` `Struct._first_struct`: declared field 0 at ABI offset 0):
/// owner is the deepest struct reached through those hops, and name is the
/// rest of the path (dotted only if a non-parent hop remains).
/// A direct scalar, pointer, or pair field `f` of `td` is owned by `td`
/// with an empty `super_path`. A leaf of a nested by-value field `m` is
/// composed with `nest_inline_leaf`: a `_first_struct` hop joins the `super`
/// chain and the inner descr stays (`heaptracker.all_fielddescrs` /
/// `Transformer.zero_contents` use the inner struct's descr on the outer
/// object); a later nested field (whatever its ABI offset), a field 0 that
/// moved off offset 0, or an unknown Charon offset, spells the remaining
/// path on `td`. Pair-field (`pair_len_field_name`) leaves of a nested
/// struct go through the same composition.
pub(in crate::front::mir) fn collect_by_value_struct_leaves(
    td: &TypeDecl,
    instantiated: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Vec<InlineLeaf> {
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return Vec::new();
    };
    let (owner_root, owner_id) = struct_copy_owner_keys(td, tombstoned);
    let owner_node = tyref_node(instantiated, llbc).and_then(|n| strip_ty_wrappers(n, llbc));
    let transparent_payload_idx =
        tyref_transparent_nonzst_field(instantiated, llbc).map(|(idx, _)| idx);
    let mut leaves = Vec::new();
    for (i, f) in fields.iter().enumerate() {
        let name = f
            .name
            .clone()
            .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
        let field_ty = owner_node
            .and_then(|owner| substitute_spill_typevars(&f.ty, owner, llbc))
            .unwrap_or_else(|| clone_tyref(&f.ty));
        if tyref_is_void_zst(&field_ty, llbc)
            && !tyref_keeps_empty_class_instance(&field_ty, llbc, tombstoned)
        {
            continue;
        }
        if tyref_pair_field_kind(&field_ty, llbc).is_some() {
            let len = pair_len_field_name(&name);
            for fname in [name, len] {
                leaves.push(InlineLeaf {
                    field: FieldDescriptor::new(fname, Some(owner_root.clone()))
                        .with_owner_id(Some(owner_id))
                        .with_base_is_deref(false),
                    super_path: String::new(),
                    ty: ValueType::Unsigned,
                });
            }
            continue;
        }
        if tyref_is_charon_tagged_option_of_raw_ptr(&field_ty, llbc) {
            let disc = tagged_raw_option_disc_field_name(&name);
            leaves.push(InlineLeaf {
                field: FieldDescriptor::new(disc, Some(owner_root.clone()))
                    .with_owner_id(Some(owner_id))
                    .with_base_is_deref(false),
                super_path: String::new(),
                ty: ValueType::Int,
            });
            leaves.push(InlineLeaf {
                field: FieldDescriptor::new(name, Some(owner_root.clone()))
                    .with_owner_id(Some(owner_id))
                    .with_base_is_deref(false),
                super_path: String::new(),
                ty: ValueType::Ref(None),
            });
            continue;
        }
        if let Some(payload_ty) = tyref_tagged_option_word_int_payload_ty(&field_ty, llbc) {
            let disc = tagged_raw_option_disc_field_name(&name);
            leaves.push(InlineLeaf {
                field: FieldDescriptor::new(disc, Some(owner_root.clone()))
                    .with_owner_id(Some(owner_id))
                    .with_base_is_deref(false),
                super_path: String::new(),
                ty: ValueType::Int,
            });
            leaves.push(InlineLeaf {
                field: FieldDescriptor::new(name, Some(owner_root.clone()))
                    .with_owner_id(Some(owner_id))
                    .with_base_is_deref(false),
                super_path: String::new(),
                ty: payload_ty,
            });
            continue;
        }
        if let Some(nested) = tyref_by_value_struct_decl(
            &field_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ) {
            // `heaptracker.all_fielddescrs`: by-value nesting is finite (a
            // self-containing by-value struct is impossible), so there is no
            // cutoff.
            let nested_leaves = collect_by_value_struct_leaves(
                nested,
                &field_ty,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            );
            if transparent_payload_idx == Some(i) {
                leaves.extend(nested_leaves);
                continue;
            }
            // `lltype.py` `Struct._first_struct`: declared index 0 and ABI
            // offset 0. A later field at offset 0 is composition.
            let is_first_struct =
                is_first_struct_field(i, type_decl_struct_field_offset(td, llbc, i));
            let container_field = FieldDescriptor::new(name, Some(owner_root.clone()))
                .with_owner_id(Some(owner_id))
                .with_base_is_deref(false);
            for leaf in nested_leaves {
                leaves.push(nest_inline_leaf(&container_field, is_first_struct, &leaf));
            }
            continue;
        }
        leaves.push(InlineLeaf {
            field: FieldDescriptor::new(name, Some(owner_root.clone()))
                .with_owner_id(Some(owner_id))
                .with_base_is_deref(false)
                .with_inline_vec(field_ty_is_inline_vec(&field_ty, llbc)),
            super_path: String::new(),
            ty: tyref_to_attr_value_type_for_struct_field(
                &field_ty,
                td,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            ),
        });
    }
    leaves
}

/// Leaves of `owner.field` when that field is an inlined by-value struct.
///
/// `NotInline` keeps the existing one-word copy. `Inline` is whether `field`
/// is `_first_struct` in `owner` (`lltype.py` `Struct._first_struct`:
/// declared index 0 and ABI offset 0), plus declaration-order leaves
/// relative to the inner owner (`collect_by_value_struct_leaves` on the
/// nested decl). Missing owner, field, or type information is `Unknown`,
/// not absence. `typeptr`-like header words are ordinary leaves: this is a
/// copy of an existing value, not an allocation. A deeper by-value
/// sub-struct's leaves peel leading `_first_struct` hops (`nest_inline_leaf`).
pub(in crate::front::mir) fn inline_struct_field_leaves(
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    owner: &str,
    field_name: &str,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> crate::model::InlineFieldShape {
    inline_struct_field_leaves_for_ty(
        llbc,
        tombstoned,
        gc_struct_ids,
        owner,
        field_name,
        raw_alloc_flavor_structs,
        struct_fields,
        None,
    )
}

/// Same as [`inline_struct_field_leaves`], with an optional use-site
/// field type. `None` keeps the declaration type (ordinary copy path).
/// The interior ITEM path passes the substituted field type of the
/// instantiated ITEM (`tyref_subst_bound_typevar` /
/// `substitute_spill_typevars`) so `Item<T>` with `T = Inner { a, b }`
/// walks Inner's leaves (`llmemory.py` `_reccopy`) instead of storing
/// the container as one word (`rptr.py` `InteriorPtrRepr.rtype_setattr`
/// `not isinstance(FIELD_TYPE, lltype.ContainerType)`).
#[allow(clippy::too_many_arguments)]
pub(in crate::front::mir) fn inline_struct_field_leaves_for_ty(
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    owner: &str,
    field_name: &str,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
    instantiated_field_ty: Option<&TyRef>,
) -> crate::model::InlineFieldShape {
    let Some(td) = type_decl_by_owner_root(llbc, owner) else {
        return crate::model::InlineFieldShape::Unknown;
    };
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return crate::model::InlineFieldShape::Unknown;
    };
    let Some((field_idx, field)) = fields
        .iter()
        .enumerate()
        .find(|(_, f)| f.name.as_deref() == Some(field_name))
    else {
        return crate::model::InlineFieldShape::Unknown;
    };
    let field_ty = instantiated_field_ty.unwrap_or(&field.ty);
    // A pointer field is one word whatever its pointee's generic arguments
    // (`lltype.Ptr`); only a by-value field can hide an inline struct.
    let is_pointer_word = tyref_node(field_ty, llbc)
        .and_then(|n| strip_ty_indirections(n, llbc))
        .is_some_and(|node| {
            node.as_object()
                .is_some_and(|o| o.contains_key("Ref") || o.contains_key("RawPtr"))
                || type_node_is_thin_box(node, llbc)
        });
    // A type variable in a by-value field leaves the shape unknown.
    // The interior path substitutes first; a remaining TypeVar is still
    // unknown.
    if !is_pointer_word && super::tyref_mentions_typevar(field_ty, llbc) {
        return crate::model::InlineFieldShape::Unknown;
    }
    match tyref_by_value_struct_shape(
        field_ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        ByValueStructShape::NotInline => crate::model::InlineFieldShape::NotInline,
        ByValueStructShape::Unknown => crate::model::InlineFieldShape::Unknown,
        ByValueStructShape::Struct(nested) => {
            let offset = type_decl_struct_field_offset(td, llbc, field_idx);
            // `lltype.py` `Struct._first_struct`: declared index 0 and ABI
            // offset 0. A later field at offset 0 is not a parent.
            let offset_zero = offset.map(|off| is_first_struct_field(field_idx, Some(off)));
            crate::model::InlineFieldShape::Inline(crate::model::InlineStructExpansion {
                offset_zero,
                leaves: collect_by_value_struct_leaves(
                    nested,
                    field_ty,
                    llbc,
                    tombstoned,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    struct_fields,
                ),
            })
        }
    }
}

/// Whether the pointee of exactly one raw-pointer layer is a string-family
/// value.  This is deliberately narrower than teaching
/// [`strip_ty_wrappers`] to erase `RawPtr`: ordinary typed raw pointers retain
/// their pointee identity; only field-annotation projection asks whether the
/// pointer is the storage spelling of RPython's string value.
pub(in crate::front::mir) fn tyref_raw_ptr_pointee_is_string_value(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    let Some(pointee) = tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(|n| n.as_object()?.get("RawPtr")?.as_array()?.first())
        .and_then(|n| strip_ty_wrappers(n, llbc))
    else {
        return false;
    };
    node_is_string_value(pointee, llbc)
}

pub(in crate::front::mir) fn node_is_string_value(node: &serde_json::Value, llbc: &Llbc) -> bool {
    // `builtin: "Str"` — the bare `str` value.
    if node.get("Adt").and_then(type_decl_ref_builtin) == Some("Str") {
        return true;
    }
    // Named ADTs whose layout is rstr `STR` (`[hash, length, chars]`).
    // Identity is the concrete declaration path, not the last path
    // component: [`is_rstr_str_layout_declaration`]. Dest-Str restore
    // uses the same set (`op_gc_restore_root`). Dest overlay must
    // not recast `LowlevelStringHeader` as a raw `SomePtr` —
    // `ann_cast_int_to_ptr` of `Ptr(STR)` is the string itself, and
    // `ll_strlen` is `len(s.chars)`. `alloc::string::String` is a
    // Rust-heap `{cap, ptr, len}` header (`tyref_is_rust_heap_string`).
    adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| is_rstr_str_layout_declaration(td.item_meta.name_path_str()))
}

/// FunDecl a `deref` / `deref_mut` call names.
///
/// A Fun Regular call is that callee. A Trait call is the unique impl
/// `description.py` `ClassDesc.lookup` selects: `trait_impl_method` when
/// the payload already names a TraitImpl, else
/// [`trait_impl_match_for_receiver`] when the receiver ADT is known.
/// Bodyless impls still have a FunDecl (`Box::deref`); the caller
/// decides identity vs `cast_pointer`.
pub(in crate::front::mir) fn deref_callee_fun_decl<'a>(
    reg: &RegularCall,
    first_arg_ty: Option<&TyRef>,
    llbc: &'a Llbc,
) -> Option<&'a FunDecl> {
    let fn_id = match &reg.kind {
        CallKind::Fun(FunId::Regular { id }) => *id,
        CallKind::Trait(payload) => crate::front::clause_spec::trait_impl_method(payload, llbc)
            .map(|(id, _)| id)
            .or_else(|| {
                trait_impl_match_for_receiver(first_arg_ty?, payload, llbc).map(|(_, id, _)| id)
            })?,
        _ => return None,
    };
    llbc.fn_by_id(fn_id)
}

/// Declared `name_path` of the trait this FunDecl's impl implements,
/// from the impl's `impl_trait` → trait decl. `None` for an inherent
/// method or a free function.
fn fundecl_impl_trait_decl_path(llbc: &Llbc, fd: &FunDecl) -> Option<String> {
    let impl_id = trait_impl_id_for_fundecl(fd)?;
    let trait_id = llbc
        .trait_impls_raw()
        .get(impl_id as usize)?
        .get("impl_trait")?
        .get("id")?
        .as_u64()?;
    let path = llbc.trait_by_id(trait_id)?.item_meta.name_path();
    (!path.is_empty()).then_some(path)
}

fn is_ops_deref_trait_path(path: &str) -> bool {
    matches!(
        path,
        "core::ops::deref::Deref" | "core::ops::deref::DerefMut"
    )
}

/// Whether `fd` is a method of an impl of `core::ops::deref::Deref`
/// or `core::ops::deref::DerefMut`.
///
/// The impl id is the FunDecl's trait-impl name segment; the trait is
/// that impl's `impl_trait` declaration `item_meta.name_path()`.
/// `description.py` `FunctionDesc.pycall` follows the selected
/// implementation through `annotator.recursivecall`.
pub(in crate::front::mir) fn is_deref_fundecl(fd: &FunDecl, llbc: &Llbc) -> bool {
    fundecl_impl_trait_decl_path(llbc, fd).is_some_and(|path| is_ops_deref_trait_path(&path))
}

/// Whether `fd` is the `from` method of an `impl core::convert::From`.
///
/// The impl id is the FunDecl's trait-impl name segment
/// ([`trait_impl_id_for_fundecl`]); the trait is that impl's
/// `impl_trait` declaration `item_meta.name_path()`
/// ([`fundecl_impl_trait_decl_path`]). The method name is
/// `TraitDecl` / `assoc_item_names` `from`, not the FunDecl leaf, so a
/// free function whose name ends in `from` is not mistaken for the
/// identity conversion. An unresolved impl, a non-`From` trait, or a methods table that does not name
/// `from` is false. Instantiated copies share the template's impl id,
/// so the methods row is not required to list this FunDecl's `def_id`.
pub(in crate::front::mir) fn fundecl_is_core_convert_from_from(llbc: &Llbc, fd: &FunDecl) -> bool {
    if fundecl_impl_trait_decl_path(llbc, fd).as_deref() != Some("core::convert::From") {
        return false;
    }
    let Some(impl_id) = trait_impl_id_for_fundecl(fd) else {
        return false;
    };
    let methods = llbc.trait_impl_methods(impl_id as usize);
    if !methods.is_empty() {
        return methods.iter().any(|method| {
            let Some(method) = method.as_ref() else {
                return false;
            };
            let Some(trait_id) = method.trait_id else {
                return false;
            };
            let idx = method.method_idx.unwrap_or(0);
            llbc.trait_method_name(trait_id, idx) == Some("from")
        });
    }
    llbc.trait_impls_raw()
        .get(impl_id as usize)
        .and_then(|ti| ti.get("impl_trait"))
        .and_then(|trait_ref| trait_ref.get("id"))
        .and_then(serde_json::Value::as_u64)
        .and_then(|trait_id| llbc.trait_method_name(trait_id, 0))
        == Some("from")
}

/// Whether `reg` resolves to a method of `core::ops::deref::Deref` /
/// `DerefMut`. Unlike `deref_cast_root` this makes no claim about the
/// dereferenced type — the caller pairs it with a
/// `tyref_is_string_value` receiver / dest gate.
pub(in crate::front::mir) fn is_deref_call(reg: &RegularCall, llbc: &Llbc) -> bool {
    is_deref_call_for(reg, None, llbc)
}

/// [`is_deref_call`] with a known receiver, so a `Clause` Trait call
/// still names the impl `ClassDesc.lookup` would select. An unresolved
/// Trait clause compares the trait declaration's full `name_path()`.
pub(in crate::front::mir) fn is_deref_call_for(
    reg: &RegularCall,
    first_arg_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> bool {
    if let Some(fd) = deref_callee_fun_decl(reg, first_arg_ty, llbc) {
        return is_deref_fundecl(fd, llbc);
    }
    if let CallKind::Trait(payload) = &reg.kind
        && let Some((trait_path, method_leaf)) = trait_payload_path_and_method(payload, llbc)
    {
        return is_ops_deref_trait_path(&trait_path)
            && matches!(method_leaf.as_str(), "deref" | "deref_mut");
    }
    false
}

/// `alloc::string::String` / `alloc::vec::Vec` deref is identity in the
/// lifted model (`rpy_string` / `rpy_list`). `alloc::boxed::Box` is
/// identity only when the dest is a slice (`Box<[T]>` → `&[T]`);
/// `Box<Struct>` is [`deref_cast_root`] and `Box<i64>` is a thin integer
/// pointer. `owner_path` is the impl owner's declaration path
/// (`rclass.py` `getgcflavor`), compared whole-path with
/// [`path_eq_ignoring_raw`]. A user `foo::alloc::vec::Vec` is not identity.
pub(in crate::front::mir) fn container_identity_deref_owner(
    owner_path: &str,
    dest_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> bool {
    if path_eq_ignoring_raw(owner_path, "alloc::vec::Vec")
        || path_eq_ignoring_raw(owner_path, "alloc::string::String")
    {
        true
    } else if path_eq_ignoring_raw(owner_path, "alloc::boxed::Box") {
        dest_ty.is_some_and(|ty| tyref_strips_to_slice(ty, llbc))
    } else {
        false
    }
}

/// The qualified declaration path of a `TyRef`'s base ADT, after
/// stripping `Ref` / hash-cons wrappers.  `None` for non-ADT types.
///
/// [`apply_published_structs`] remaps a harvested field onto a dest
/// numeric id when that crate has a matching TypeDecl; otherwise the
/// id stays `{"Path": ...}`. [`type_decl_ref_adt_id`] reads only a
/// number, so a Path-form marker would miss
/// `type_str_leaf_is_void_zst` without this arm.
pub(in crate::front::mir) fn adt_path_of_tyref(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    let node = tyref_node(ty, llbc)?;
    let node = strip_ty_wrappers(node, llbc)?;
    adt_node_name_path(node, llbc)
}

/// Qualified path of an already-stripped ADT node. A numeric `id` is
/// the TypeDecl `name_path`; a Path-form id is that string when the
/// dest crate has no matching TypeDecl (`apply_published_structs`).
fn adt_node_name_path(node: &serde_json::Value, llbc: &Llbc) -> Option<String> {
    let adt = node.as_object()?.get("Adt")?.as_object()?;
    match adt.get("builtin").and_then(serde_json::Value::as_str) {
        None | Some("Box") => {}
        Some(_) => return None,
    }
    if let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64) {
        return Some(llbc.type_by_id(id)?.item_meta.name_path_str().to_string());
    }
    adt.get("id")?
        .get("Path")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

/// `majit_gc::hook_cell::FnPtrCell<F>` — a `global_hook!` cell. Keyed on
/// the ADT path, never on the static's name.
pub(in crate::front::mir) fn tyref_is_fnptrcell(ty: &TyRef, llbc: &Llbc) -> bool {
    adt_path_of_tyref(ty, llbc)
        .is_some_and(|p| path_ends_with_segments(&p, "majit_gc::hook_cell::FnPtrCell"))
}

/// `std::sync::OnceLock<T>` / `core::sync::once_lock::OnceLock<T>`.
/// Keyed on the ADT path, never on the static's name.
pub(in crate::front::mir) fn tyref_is_oncelock(ty: &TyRef, llbc: &Llbc) -> bool {
    adt_path_of_tyref(ty, llbc)
        .is_some_and(|p| path_ends_with_segments(&p, "sync::once_lock::OnceLock"))
}

/// A STRUCT ADT whose sole non-zero-sized field is a `OnceLock<T>`
/// (`bookkeeper.py Bookkeeper.immutablevalue` of that payload). Shape
/// only: unit / `PhantomData` / other ZST fields do not count, and a
/// two-field owner is not this. The resolve_place newtype→payload
/// route is gone (row kind decides); tests still pin this shape.
#[cfg(test)]
pub(in crate::front::mir) fn tyref_is_oncelock_newtype(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(td) = tyref_type_decl(ty, llbc) else {
        return false;
    };
    let Some(fields) = type_decl_struct_fields(td, llbc) else {
        return false;
    };
    let mut payload = None;
    for field in fields {
        if field_is_zst(&field.ty, llbc) {
            continue;
        }
        if payload.is_some() {
            return false;
        }
        payload = Some(&field.ty);
    }
    payload.is_some_and(|payload| tyref_is_oncelock(payload, llbc))
}

/// Harvested `_alloc_flavor_ = "raw"` ADT (`rclass.py getgcflavor` /
/// `classdesc.py ClassDesc.get_param`). A static of that STRUCT is a
/// raw host instance (`bookkeeper.immutablevalue`), not a GC object.
///
/// `static mut` places are often `*mut STRUCT` (`&raw const`); peel one
/// `Ref` / `RawPtr` so the harvest still matches.
pub(in crate::front::mir) fn tyref_is_raw_alloc_flavor(
    ty: &TyRef,
    llbc: &Llbc,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    if flavor_raw_adt_node(node, llbc, raw_alloc_flavor_structs) {
        return true;
    }
    let pointee_cow = one_level_pointer_pointee(node, llbc);
    pointee_cow
        .as_deref()
        .and_then(|p| strip_ty_indirections(p, llbc))
        .is_some_and(|p| flavor_raw_adt_node(p, llbc, raw_alloc_flavor_structs))
}

/// `std::sync::OnceLock<F>` (or `core::sync::once_lock::OnceLock<F>`)
/// whose `F` is a bare function pointer. Keyed on the ADT path and
/// generic 0, never on the static's name.
pub(in crate::front::mir) fn tyref_is_oncelock_fn(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_oncelock(ty, llbc)
        && tyref_adt_generics_type_arg(ty, 0, llbc)
            .is_some_and(|payload| tyref_is_bare_fn_ptr(&payload, llbc))
}

fn tyref_is_bare_fn_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| type_node_is_fn_ptr(node, llbc))
}

/// ADT `TypeDecl` of `ty`, after stripping `Ref` / hash-cons wrappers.
pub(in crate::front::mir) fn tyref_type_decl<'a>(
    ty: &'a TyRef,
    llbc: &'a Llbc,
) -> Option<&'a TypeDecl> {
    let node = tyref_node(ty, llbc)?;
    let node = strip_ty_wrappers(node, llbc)?;
    llbc.type_by_id(adt_node_def_id(node)?)
}

/// Byte offset of the `OnceLock<fn>` payload word — the LLBC `value`
/// field. `OnceLock` is `repr(Rust)` with a platform-dependent layout,
/// so only Charon's computed layout may be used: the `value` field
/// offset from `field_offsets` (`type_decl_struct_field_offset`).
/// `None` when that offset is missing or unchosen; the caller must not
/// fold `OnceLock::get`.
pub(in crate::front::mir) fn oncelock_fn_payload_offset(ty: &TyRef, llbc: &Llbc) -> Option<i64> {
    let td = tyref_type_decl(ty, llbc)?;
    let fields = type_decl_struct_fields(td, llbc)?;
    let idx = fields
        .iter()
        .position(|f| f.name.as_deref() == Some("value"))?;
    type_decl_struct_field_offset(td, llbc, idx).and_then(|off| i64::try_from(off).ok())
}

/// Whether `td` declares a field named `name` — a struct field, or any
/// enum variant's field (Model A flattens variant fields into the same
/// class attr namespace).
pub(in crate::front::mir) fn adt_declares_field(td: &TypeDecl, name: &str) -> bool {
    match &td.kind {
        TypeDeclKind::Struct(fields) => fields.iter().any(|f| f.name.as_deref() == Some(name)),
        TypeDeclKind::Enum(variants) => variants
            .iter()
            .any(|v| v.fields.iter().any(|f| f.name.as_deref() == Some(name))),
        _ => false,
    }
}

/// The struct-root `class_root` for a `Ref`-typed input param: the bare
/// ADT leaf (`tyref_class_root`), except for a closure env.
///
/// RPython has no closures (`description.py` `FunctionDesc`, `rpbc.py`):
/// a known callee's free variables are explicit arguments or a frozen
/// PBC. The Charon env is that struct — its fields are the upvars —
/// so intern uses the same [`class_identity_spelling`] ordinary structs
/// use. [`tyref_class_root_with`] peels a one-field `repr(transparent)`
/// env to capture 0; that identity is a different ClassDef (or none)
/// and `self.__pos_0` walls on a classdef-less `SomeInstance`. Identify
/// the env by `TypeDeclSrc::Closure`, never by the shared `closure` /
/// `closure#N` leaf `harden_duplicate_leaf_metadata` drops.
pub(in crate::front::mir) fn tyref_input_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    // Matching [`tyref_to_value_type`]: `&Option<P>` is the Option word.
    if let Some(option_ty) = tyref_shared_borrow_option_pointee(ty, llbc)
        && option_nonzero_word_kind(&option_ty, llbc).is_none()
    {
        return tyref_input_class_root(&option_ty, llbc, tombstoned, struct_fields)
            .or_else(|| tyref_split_core_enum_param_root(&option_ty, llbc, tombstoned));
    }
    if let Some(root) = niche_option_storage_raw_struct_root(ty, llbc, tombstoned) {
        return Some(root);
    }
    if let Some(ValueType::Ref(root)) = tyref_niche_option_payload_paint(ty, llbc, tombstoned) {
        return root;
    }
    // A marked enum parameter is the minted base class (the declaration
    // intern key), not the tagged ADT identity. `derive_subject_inputcells`
    // seeds that ClassDef.
    if let Some(key) = tyref_exception_class_key(ty, llbc) {
        return Some(key);
    }
    if tyref_is_closure_env(ty, llbc)
        && let Some(td) = tyref_node(ty, llbc)
            .and_then(|n| strip_ty_wrappers(n, llbc))
            .and_then(adt_node_def_id)
            .and_then(|id| llbc.type_by_id(id))
    {
        return Some(closure_env_class_identity(td, tombstoned));
    }
    // Same intern key [`tyref_std_cell_payload_value_type`] paints.
    // `adt_node_class_root_identity` declines generic core structs, so
    // without this seed a `&RefCell<T>` Input is classdef-less and
    // `getattr` of `value` walls. A pointer-valued guard (`Ref` /
    // `RefMut`) occupies T's bank: seed T's class, not the guard, via
    // the same Input helper a `T` / `&T` param uses (list spelling,
    // shaped tuple, then this function). Nested `Ref<RefCell<T>>` uses
    // the same walk [`register_std_cell_instantiation_rows`] does
    // (`bookkeeper.py` `Bookkeeper.getuniqueclassdef`).
    if tyref_is_std_cell_wrapper(ty, llbc) {
        if let Some(root) = tyref_std_cell_class_root_nested(ty, llbc, tombstoned, struct_fields) {
            return Some(root);
        }
        if let Some(inner) = tyref_adt_generics_type_arg(ty, 0, llbc) {
            return tyref_ref_param_class_root(&inner, llbc, tombstoned, None, struct_fields);
        }
    }
    tyref_class_root_with(ty, llbc, tombstoned)
}

/// Instantiation class of a split-eligible tagged enum used as a `Ref`
/// parameter (`bookkeeper.py` `getuniqueclassdef(cls)`).
///
/// [`adt_node_class_root_identity`] paints split-eligible unary/binary
/// payload enums as values so a call result recasts to that class.
/// Binary `Try::branch` ControlFlow stays classdef-less as a *value*:
/// painting it recasts the call onto the exception link (`simplify.py`
/// "raising operation result cannot flow into exception link"). A
/// parameter has no such recast — the Input `class_root` is the
/// annotator seed (`derive_subject_inputcells` →
/// `getuniqueclassdef_for_struct_root`) — and a constructor of the same
/// instantiation already interned that classdef with `__discriminant`
/// (`rclass.py` `getclsfield`). Without this seed the formal is
/// `SomeInstance { classdef: None }` and `getattr __discriminant` walls.
///
/// A pointer-niche enum ([`tyref_is_niche_option`] /
/// [`tyref_enum_layout_is_pointer_niche`]) is the null word on both the
/// value and the parameter path. Vec/Box stay on their annotator models
/// (`adt_head_instantiation_suffix` is enum-only).
pub(in crate::front::mir) fn tyref_split_core_enum_param_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc))?;
    let adt = node.as_object()?.get("Adt")?.as_object()?;
    let def_id = adt_node_def_id(node)?;
    let name = llbc.type_by_id(def_id)?.item_meta.name_path_str();
    let as_ty = TyRef::Other(node.clone().into());
    // A modeled pointer-niche enum is the null word, not an enum class.
    // A tagged enum whose payload is a named transparent handle still
    // intern's (`getattr __discriminant`). Bare pointer/ref payloads
    // `tyref_is_niche_option` leaves as aggregates (scalar `*mut u8`)
    // stay classdef-less; Result of a pointer keeps its tag. `ty` here
    // is already wrapper-stripped (`strip_ty_wrappers` above).
    if tyref_is_niche_option(&as_ty, llbc) || tyref_enum_layout_is_pointer_niche(&as_ty, llbc) {
        return None;
    }
    let types = type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array());
    if crate::front::result_exc::tyref_is_option(&as_ty, llbc)
        && types.is_some_and(|t| option_bare_pointer_payload(t, llbc))
    {
        return None;
    }
    if !matches!(
        llbc.type_by_id(def_id).map(|td| &td.kind),
        Some(TypeDeclKind::Enum(_))
    ) {
        return None;
    }
    if let Some(suffix) = adt_head_instantiation_suffix(adt, llbc, tombstoned) {
        return Some(enum_ctor_class_identity(&name, Some(&suffix), tombstoned));
    }
    // Tagged enum param whose instantiation does not split: a FunDecl
    // template (`TypeVar` args) or a deferred atom (`()` in
    // `type_arg_splits_per_instantiation`). Seed the harvested enum
    // base so getattr `__discriminant` finds the template
    // (`bookkeeper.py` `getuniqueclassdef`). Value paint stays
    // classdef-less: recasting a call result onto the template unions
    // `__pos_0` across instantiations (`adt_node_class_root_identity`).
    // A payload enum with no type arguments (`Buffer`) is not a
    // template: `adt_node_class_root_identity` already names it.
    if types.is_some_and(|t| !t.is_empty()) {
        return Some(class_identity_spelling(&name, tombstoned));
    }
    None
}

/// `OpKind::Input.class_root` for a `Ref`-typed parameter.
///
/// A list-typed param (`Vec<T>`, `&[T]`, Charon builtin `Slice<T>`) is
/// the annotator's list model. Prefer the monomorphic spelling over an
/// ADT leaf (`Slice`) so `derive_subject_inputcells` seeds `SomeList`
/// instead of a classdef-less `SomeInstance` whose `len()` walls at
/// `getattr("__len__")`.
pub(in crate::front::mir) fn tyref_ref_param_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    generics: Option<&FunGenerics>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    if let Some(root) = tyref_fn_def_input_class_root(ty, llbc) {
        return Some(root);
    }
    if let Some(root) = tyref_rust_vec_class_root(ty, llbc) {
        return Some(root);
    }
    let spelling = tyref_to_ast_string(ty, llbc);
    if majit_ir::descr::is_list_container_spelling(&spelling) {
        return Some(spelling);
    }
    // A Charon builtin Tuple TypeDecl leaf is `"Tuple"`; that token is
    // not a shaped name (`is_shaped_tuple_name` excludes it) and would
    // intern a classdef-less `SomeInstance`. Prefer the per-shape
    // `Tuple<A,B>` root so `derive_subject_inputcells` seeds `SomeTuple`
    // (`rtuple.py` `TupleRepr`, `binaryop.py` `getitem((tup1, int2))`).
    // A closure `call_once` `tupled_args` is this param (`FnOnce::Args`).
    if let Some(root) = tyref_shaped_tuple_root(ty, llbc) {
        return Some(root);
    }
    tyref_input_class_root(ty, llbc, tombstoned, struct_fields)
        .or_else(|| tyref_strips_to_str(ty, llbc).then(|| "str".to_string()))
        .or_else(|| tyref_generic_trait_bound_root(ty, llbc, generics))
        .or_else(|| tyref_split_core_enum_param_root(ty, llbc, tombstoned))
}

/// The inner [`ValueType`] of a `core::sync::atomic::Atomic<T>`
/// (`Atomic<i64>` → `Int`, `Atomic<usize>` → `Unsigned`, `Atomic<bool>` →
/// `Bool`, `Atomic<*mut T>` → `Int` when `T` is storage-raw,
/// `Ref(Some(root))` when `T` is flavor-raw, else `Ref(None)`), or `None`
/// when `ty` is not a std atomic.  The atomic wrappers are
/// layout-transparent over their inner scalar/pointer (asserted at
/// pyobject.rs for the `PyType` vtable `subclassrange_*` / `instantiate`
/// fields), and the upstream typeptr ranges are plain int fields, so a
/// field of one types as that inner value and its `load`/`store` fold to
/// it (`is_atomic_load`).
pub(in crate::front::mir) fn tyref_atomic_inner_value_type(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<ValueType> {
    let arg = tyref_atomic_arg(ty, llbc)?.as_object()?;
    if arg.contains_key("RawPtr") {
        // `Atomic<*mut T>` is layout-identical to `*mut T`. Storage-raw
        // is an int word (`ty_is_raw_address`). Flavor-raw stays
        // `Ref(Some(root))` (`rclass.py getgcflavor`); a GC pointee
        // stays `Ref(None)`.
        if ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
            return Some(ValueType::Int);
        }
        if let Some(root) = flavor_raw_pointer_class_root(
            ty,
            llbc,
            no_tombstoned_leaves(),
            raw_alloc_flavor_structs,
        ) {
            return Some(ValueType::Ref(Some(root)));
        }
        return Some(ValueType::Ref(None));
    }
    match arg.get("Scalar")? {
        serde_json::Value::String(s) if s == "Bool" => Some(ValueType::Bool),
        serde_json::Value::Object(scalar) => {
            let int = scalar.get("Integer")?.as_object()?;
            if int.contains_key("Signed") {
                Some(ValueType::Int)
            } else if int.contains_key("Unsigned") {
                Some(ValueType::Unsigned)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// [`ValueType`] of a std `Ref` / `RefMut` / `RefCell`.
///
/// RPython has no borrow guard: `ec.<attr>` is a direct getattr, and the
/// borrow flag has no lltype counterpart. [`tyref_std_cell_class_root`]
/// is the one layout verdict this helper consumes:
///
/// * Some: harvested `value` holds T inline (`RefCell`). The cell class,
///   so the layout-present borrow FieldRead of `value` resolves on the
///   cell, not on T. Same intern shape as `MutRef<T>`.
/// * None: `value` is a pointer to T (`Ref` / `RefMut`, `NonNull<T>`),
///   or no artefact published intern rows. The wrapper occupies T's
///   register bank (`Adt.generics.types[0]`). Nested `Ref<RefCell<T>>`
///   walks the same way Input does. `RefCell::borrow` / `Ref::deref`
///   then pass `banks_agree` as `same_as` (`std_identity.rs`).
///
/// Value sites, attr sites, and Input `class_root` share this helper.
pub(in crate::front::mir) fn tyref_std_cell_payload_value_type(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ValueType> {
    if !tyref_is_std_cell_wrapper(ty, llbc) {
        return None;
    }
    if let Some(root) = tyref_std_cell_class_root(ty, llbc, tombstoned, struct_fields) {
        return Some(ValueType::Ref(Some(root)));
    }
    let inner = tyref_adt_generics_type_arg(ty, 0, llbc)?;
    if let Some(nested) = tyref_std_cell_payload_value_type(
        &inner,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return Some(nested);
    }
    Some(tyref_to_value_type_with(
        &inner,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ))
}

/// Intern key of a std cell whose `value` field holds T inline.
///
/// The identity is the crate-stripped TypeDecl path plus generic 0
/// (`MutRef<T>` / enum instantiation suffix). [`std_cell_layout_present`]
/// reads harvested intern rows of that identity (`bookkeeper.py`
/// `Bookkeeper.getuniqueclassdef`).
pub(in crate::front::mir) fn tyref_std_cell_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    let root = tyref_std_cell_identity_root(ty, llbc, tombstoned)?;
    crate::front::std_identity::std_cell_layout_present(&root, struct_fields).then_some(root)
}

/// Crate-stripped decl path plus instantiation of a std cell, the
/// spelling [`std_cell_layout_present`] keys intern rows on.
fn tyref_std_cell_identity_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if !tyref_is_std_cell_wrapper(ty, llbc) {
        return None;
    }
    let td = tyref_type_decl(ty, llbc)?;
    let identity = super::class_identity_spelling(&td.item_meta.name_path_str(), tombstoned);
    let inner = tyref_adt_generics_type_arg(ty, 0, llbc)?;
    let inner_ast = tyref_to_ast_string_with(&inner, llbc, tombstoned);
    Some(majit_ir::descr::with_instantiation_suffix(
        &identity,
        &format!("<{inner_ast}>"),
    ))
}

/// Layout-present std-cell intern key of `ty`, walking through
/// pointer-valued `Ref` / `RefMut` the same way [`tyref_input_class_root`]
/// unwraps. `bookkeeper.py` `Bookkeeper.getuniqueclassdef` does not depend
/// on whether the class sat at the outermost signature type.
fn tyref_std_cell_class_root_nested(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    fn walk(
        ty: &TyRef,
        llbc: &Llbc,
        tombstoned: &std::collections::HashSet<String>,
        struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
        depth: usize,
    ) -> Option<String> {
        if depth > 24 {
            return None;
        }
        if let Some(root) = tyref_std_cell_class_root(ty, llbc, tombstoned, struct_fields) {
            return Some(root);
        }
        if tyref_is_std_cell_wrapper(ty, llbc)
            && let Some(inner) = tyref_adt_generics_type_arg(ty, 0, llbc)
        {
            return walk(&inner, llbc, tombstoned, struct_fields, depth + 1);
        }
        None
    }
    walk(ty, llbc, tombstoned, struct_fields, 0)
}

/// Publish per-instantiation field rows for a std cell whose `value`
/// holds T inline. Harvest of the TypeDecl writes the unsuffixed
/// template (`cell::RefCell`); [`tyref_std_cell_class_root`] paints
/// `cell::RefCell<T>`. `derive_subject_inputcells` intern's a suffixed
/// Input only when the registry has that exact key
/// (`registered_struct_root_key`); without it the seed stays
/// classdef-less and `getattr` of `value` walls. Same intern shape as
/// `MutRef<T>`: the cell class, not T. A pointer-valued guard is not a
/// cell class and does not get a row.
pub(in crate::front::mir) fn register_std_cell_instantiation_rows(
    llbc: &Llbc,
    struct_fields: &mut crate::front::semantic::StructFieldRegistry,
    tombstoned: &std::collections::HashSet<String>,
) {
    let mut roots = std::collections::BTreeSet::new();
    for fd in llbc.iter_fun_decls() {
        for ty in fd
            .signature
            .inputs
            .iter()
            .chain(std::iter::once(&fd.signature.output))
        {
            if let Some(root) =
                tyref_std_cell_class_root_nested(ty, llbc, tombstoned, Some(&*struct_fields))
            {
                roots.insert(root);
            }
        }
    }
    for td in llbc.iter_type_decls() {
        let TypeDeclKind::Struct(fields) = &td.kind else {
            continue;
        };
        for field in fields {
            if let Some(root) =
                tyref_std_cell_class_root_nested(&field.ty, llbc, tombstoned, Some(&*struct_fields))
            {
                roots.insert(root);
            }
        }
    }
    for root in roots {
        if struct_fields.fields.contains_key(&root) {
            continue;
        }
        let template = majit_ir::descr::strip_instantiation_suffix(&root);
        let Some(rows) = struct_fields
            .intern_field_rows(&template)
            .map(|rows| rows.to_vec())
        else {
            continue;
        };
        struct_fields.fields.insert(root, rows);
    }
}

/// `core::cell::{Ref, RefMut, RefCell}` (and the `std::cell` re-export),
/// by value or behind one borrow. A user type that shares a leaf name
/// does not match.
pub(in crate::front::mir) fn tyref_is_std_cell_wrapper(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc)) else {
        return false;
    };
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    crate::front::std_identity::is_std_cell_wrapper_path(td.item_meta.name_path_str())
}

/// The type argument `T` of a `core::sync::atomic::Atomic<T>`, resolved
/// through the dedup table, or `None` when `ty` is not a std atomic.  The
/// `AtomicU32` / `AtomicPtr<T>` / … names are type aliases of `Atomic<T>`,
/// so the argument is what tells them apart.
pub(in crate::front::mir) fn tyref_atomic_arg<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let id = adt_node_def_id(node)?;
    let meta = &llbc.type_by_id(id)?.item_meta;
    // Cheap leaf check first — no path-string allocation (unlike
    // `name_path` / `adt_path_of_tyref`).  This runs on the hot
    // `tyref_to_value_type` fallback path, so it must stay
    // allocation-free: bail before the module scan unless the type's
    // last segment is `Atomic`.
    match meta.template_name().next_back()? {
        NameSeg::Ident { ident: (s, _) } if s == "Atomic" => {}
        _ => return None,
    }
    // Confirm std's `core::sync::atomic` module so a user type
    // coincidentally named `Atomic` does not match.
    let in_atomic_mod = meta
        .template_name()
        .any(|s| matches!(s, NameSeg::Ident { ident: (id, _) } if id == "atomic"));
    if !in_atomic_mod {
        return None;
    }
    let arg = type_decl_ref_generics(node.get("Adt")?.as_object()?, llbc)?
        .get("types")?
        .as_array()?
        .first()?;
    if let Some(dedup) = arg.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return llbc.dedup_body(dedup);
    }
    if let Some(body) = arg
        .get("Value")
        .and_then(serde_json::Value::as_array)
        .and_then(|pair| pair.get(1))
    {
        return Some(body);
    }
    Some(arg)
}

/// The inner scalar of a `core::sync::atomic` integer/bool wrapper, spelled
/// as the Rust primitive the wrapper is layout-transparent over
/// (`Atomic<usize>` → `usize`), or `None` for anything else.
///
/// `Atomic<*mut T>` is deliberately absent: its inner value is a pointer,
/// which is already what an unrecognised name answers.
pub(in crate::front::mir) fn tyref_atomic_inner_scalar_str(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let scalar = tyref_atomic_arg(ty, llbc)?.get("Scalar")?;
    Some(charon_literal_to_ast_string(scalar))
}

/// Whether `ty` is `core::sync::atomic::Atomic<*mut T>` (`AtomicPtr<T>`).
pub(in crate::front::mir) fn tyref_atomic_is_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_atomic_arg(ty, llbc)
        .and_then(serde_json::Value::as_object)
        .is_some_and(|arg| arg.contains_key("RawPtr"))
}

/// Index and name of the unique sized field of a struct.
///
/// Zero-sized fields occupy no bytes and are ignored, so a wrapper whose
/// only sized field is a scalar (plus a marker) is that scalar.
pub(in crate::front::mir) fn unique_nonzst_field(
    decl: &TypeDecl,
    llbc: &Llbc,
) -> Option<(usize, String)> {
    // A published copy keeps the defining crate's `repr(transparent)`
    // layout and field list (`apply_published_structs`), so its
    // unique sized field is still that field; any other published copy is refused.
    if decl.published_struct_copy && !decl.is_repr_transparent() {
        return None;
    }
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let mut found = None;
    for (index, field) in fields.iter().enumerate() {
        if field_is_zst(&field.ty, llbc) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        let name = field
            .name
            .clone()
            .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(index));
        found = Some((index, name));
    }
    found
}

/// Index and name of the one sized field of a `#[repr(transparent)]` struct
/// or a type in the transparent-scalar registry.
///
/// [`strip_ty_wrappers`] peels `&T` / `&mut T` and leaves `RawPtr` alone, so
/// a borrow of the wrapper is the same word a fieldless-enum borrow is
/// ([`tyref_is_borrowed_fieldless_enum`]). A raw pointer remains an address.
/// `CodeFlags` is a Struct whose layout records `transparent: false`; the
/// registry is that missing flag (`r_uint` / `IntegerRepr.rtype_or_`).
pub(crate) fn transparent_nonzst_field(decl: &TypeDecl, llbc: &Llbc) -> Option<(usize, String)> {
    // A compiler env is a struct of its upvars, even when rustc wraps
    // capture 0 in `repr(transparent)` (`description.py` `FunctionDesc`,
    // `rpbc.py`). Projecting `__pos_N` is getattr of that field, not
    // identity on the env word.
    if type_decl_is_closure_env(decl) {
        return None;
    }
    if !decl.is_repr_transparent()
        && llbc
            .transparent_scalar_kind(&decl.item_meta.name_path())
            .is_none()
    {
        return None;
    }
    unique_nonzst_field(decl, llbc)
}

/// AST spelling of the unique non-ZST `RawPtr` field of a
/// `#[repr(transparent)]` struct, before the thin-word gate.
///
/// [`transparent_rawptr_field_spelling`] drops a fat spelling.
/// `fat_ptr_layout::spelling_is_fat_ptr` is that test: the string this
/// walk holds is `*mut T` / `*const T`.
fn transparent_rawptr_payload_spelling(
    decl: &TypeDecl,
    owner: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let (index, _) = transparent_nonzst_field(decl, llbc)?;
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let field = fields.get(index)?;
    let concrete =
        substitute_spill_typevars(&field.ty, owner, llbc).unwrap_or_else(|| clone_tyref(&field.ty));
    let node = tyref_node(&concrete, llbc)?;
    let peeled_owned = type_node_peel_aliases_subst(node, llbc);
    let peeled = peeled_owned.as_deref().unwrap_or(node);
    type_node_raw_ptr_pointee(peeled, llbc)?;
    Some(charon_type_value_to_ast_string_with(
        peeled, llbc, 0, tombstoned,
    ))
}

/// `*mut` / `*const` spelling when `decl` is `#[repr(transparent)]` and
/// its unique non-ZST field is a thin `RawPtr`.
///
/// [`transparent_nonzst_field`] is that unique-field test.
/// [`transparent_by_value_inner_fields`] returns None for the `RawPtr`,
/// so a thin wrapper keeps one field. `lltype.py` `Ptr` is one word.
/// A pointee of `str`, `[T]`, or `dyn Trait` is two words
/// (`fat_ptr_layout::spelling_is_fat_ptr`); that wrapper stays the
/// aggregate `heaptracker.py` `all_fielddescrs` walks. `rmodel.py`
/// `externalvsinternal` (`gcref=False`): an instance key's internal
/// repr is its object pointer. `rordereddict.py` `DICTENTRY` stores
/// `key` as `DICTKEY`, one field.
pub(in crate::front::mir) fn transparent_rawptr_field_spelling(
    decl: &TypeDecl,
    owner: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let spelling = transparent_rawptr_payload_spelling(decl, owner, llbc, tombstoned)?;
    if crate::fat_ptr_layout::spelling_is_fat_ptr(&spelling) {
        return None;
    }
    Some(spelling)
}

/// Substituted unique thin `RawPtr` field of a `#[repr(transparent)]`
/// newtype.
///
/// Same word [`transparent_rawptr_field_spelling`] renders into a
/// `DICTENTRY` row. `lltype.py` `Ptr` is one word. A `str` / `[T]` /
/// `dyn` pointee is two (`fat_ptr_layout::spelling_is_fat_ptr`) and is
/// not peeled. `rmodel.py` `externalvsinternal` (`gcref=False`): the
/// internal repr of a thin instance key is that pointer.
/// `rordereddict.py` `DICTENTRY` stores `key` as `DICTKEY`, one field.
/// A type that is already one pointer is not peeled.
pub(in crate::front::mir) fn transparent_rawptr_field_ty(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = tyref_node(ty, llbc)?;
    let node_owned = type_node_peel_aliases_subst(node, llbc)?;
    let node = node_owned.as_ref();
    if one_level_pointer_pointee(node, llbc).is_some() {
        return None;
    }
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    let (index, _) = transparent_nonzst_field(decl, llbc)?;
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let field = fields.get(index)?;
    let concrete =
        substitute_spill_typevars(&field.ty, node, llbc).unwrap_or_else(|| clone_tyref(&field.ty));
    let field_node = tyref_node(&concrete, llbc)?;
    let peeled_owned = type_node_peel_aliases_subst(field_node, llbc);
    let peeled = peeled_owned.as_deref().unwrap_or(field_node);
    type_node_raw_ptr_pointee(peeled, llbc)?;
    let spelling = charon_type_value_to_ast_string(peeled, llbc, 0);
    if crate::fat_ptr_layout::spelling_is_fat_ptr(&spelling) {
        return None;
    }
    Some(concrete)
}

/// Payload field of a transparent-scalar ADT: the unique sized field, or
/// the names Charon / `bitflags!` spell for that one word (`.bits`, `.0`).
pub(in crate::front::mir) fn is_transparent_scalar_payload_field_name(name: &str) -> bool {
    matches!(name, "bits" | "_0" | "__pos_0" | "0")
}

pub(in crate::front::mir) fn tyref_transparent_nonzst_field(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<(usize, String)> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    transparent_nonzst_field(decl, llbc)
}

/// The unique non-ZST field of a `#[repr(transparent)]` struct, as a type
/// node. One peel only: a nested transparent wrapper is left for the
/// caller to re-test with rustc's pointer-niche rules.
fn type_node_peel_one_transparent_field(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    let td = llbc.type_by_id(adt_node_def_id(node)?)?;
    let (index, _) = transparent_nonzst_field(td, llbc)?;
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    let field = fields.get(index)?;
    let field_ty =
        substitute_spill_typevars(&field.ty, node, llbc).unwrap_or_else(|| clone_tyref(&field.ty));
    tyref_node(&field_ty, llbc).cloned()
}

/// Types rustc actually niches `Option` over: `NonNull`, `&T`, `&mut T`,
/// thin `Box`/`Arc`/`Rc`, fn pointer. A raw `*mut T` has no niche, so a
/// newtype over one must not be admitted.
fn type_node_is_rustc_pointer_niche(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(node_cow) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node_cow.as_ref();
    if type_node_is_mut_ref(node, llbc)
        || type_node_is_thin_box(node, llbc)
        || type_node_is_thin_arc_or_rc(node, llbc)
        || type_node_is_fn_ptr(node, llbc)
    {
        return true;
    }
    if let Some(shared_pointee) = type_node_shared_ref_pointee(node, llbc) {
        let Some(stripped) = strip_ty_wrappers(shared_pointee, llbc) else {
            return false;
        };
        if tyref_is_bare_u8_slice(&TyRef::Other(stripped.clone().into()), llbc) {
            return false;
        }
        if type_node_raw_ptr_pointee(stripped, llbc).is_some() {
            return true;
        }
        if let Some(def_id) = adt_node_def_id(stripped)
            && llbc.type_by_id(def_id).is_some_and(|td| {
                let target = std::env::var("TARGET").unwrap_or_default();
                match harvest_layout_for_target(td, llbc, &target).and_then(|l| l.size) {
                    Some(_) => true,
                    None => type_decl_is_sized_pointee(td, llbc, 0),
                }
            })
        {
            return true;
        }
    }
    let Some(stripped) = strip_ty_wrappers(node, llbc) else {
        return false;
    };
    let Some(def_id) = adt_node_def_id(stripped) else {
        return false;
    };
    match llbc
        .type_by_id(def_id)
        .map(|td| td.item_meta.name_path_str())
    {
        Some("core::ptr::non_null::NonNull") => true,
        Some("alloc::vec::Vec") => {
            tyref_rust_vec_item_kind(&TyRef::Other(stripped.clone().into()), llbc).is_none()
        }
        _ => false,
    }
}

/// Declared-field form of [`type_node_is_rustc_pointer_niche`]: true when
/// `ty` is a rustc pointer niche after alias peel. Harvest records this on
/// the FieldRow before it re-spells a transparent GC handle as
/// `*mut {Deref::Target}`.
pub(in crate::front::mir) fn tyref_is_rustc_pointer_niche(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| type_node_is_rustc_pointer_niche(node, llbc))
}

/// Unique sized field of a one-word std handle that is not
/// `#[repr(transparent)]`.
///
/// The word *is* that field: ZST markers (`PhantomData`, a ZST allocator)
/// occupy no bytes, so the unique pointer field sits at offset 0
/// (`lltype.Ptr` of a one-field struct). The handle collapses to that
/// word exactly when the ADT has no class root
/// ([`adt_node_class_root_identity`]); a local GC class with one pointer
/// field keeps `InstanceRepr.getfield`. The unique field must itself be
/// one pointer word so a scalar unique field is not collapsed.
///
/// A type-parameter field is sized only at the place's instantiation
/// ([`substitute_spill_typevars`]): the generic decl stores the allocator
/// as a `TypeVar`, and a ZST argument (empty `Global`) occupies no bytes.
pub(in crate::front::mir) fn one_word_handle_payload_field(
    decl: &TypeDecl,
    owner: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<(usize, String)> {
    if decl.is_repr_transparent() || decl.published_struct_copy {
        return None;
    }
    if adt_node_class_root_identity(owner, llbc, tombstoned).is_some() {
        return None;
    }
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let mut found = None;
    for (index, field) in fields.iter().enumerate() {
        let ty = substitute_spill_typevars(&field.ty, owner, llbc)
            .unwrap_or_else(|| clone_tyref(&field.ty));
        if field_is_zst(&ty, llbc) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        let name = field
            .name
            .clone()
            .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(index));
        found = Some((index, name, ty));
    }
    let (index, name, ty) = found?;
    let field_node = tyref_node(&ty, llbc)?;
    one_word_pointer_pointee(field_node, llbc)?;
    Some((index, name))
}

pub(in crate::front::mir) fn tyref_one_word_handle_payload_field(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<(usize, String)> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    one_word_handle_payload_field(decl, node, llbc, tombstoned)
}

/// Low-level pointer spelling of a non-transparent one-word handle.
///
/// `one_word_handle_payload_field` performs the representation choice from
/// the instantiated TypeDecl: it substitutes concrete generic arguments,
/// drops zero-sized fields, and requires one pointer-sized payload.  The
/// field row must carry that pointer representation rather than the generic
/// declaration's symbolic aggregate layout (`rmodel.py` `Repr.lowleveltype`,
/// `rclass.py` `getinstancerepr`).
fn one_word_handle_field_spelling(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    let (index, _) = one_word_handle_payload_field(decl, node, llbc, tombstoned)?;
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let field = fields.get(index)?;
    let concrete =
        substitute_spill_typevars(&field.ty, node, llbc).unwrap_or_else(|| clone_tyref(&field.ty));
    // Preserve the declared header owner when erasing the one-word handle.
    // `lltype.Ptr.TO` is the pointee's TYPE, including template arguments;
    // the general AST renderer below keeps only its leaf name.
    if let Some(header) = instantiated_struct_item_spelling(&concrete, llbc, tombstoned)
        && is_refcount_header_template(majit_ir::descr::strip_generic_args(&header).as_ref())
    {
        return Some(format!("*mut {header}"));
    }
    Some(format!("*mut {}", tyref_to_ast_string(&concrete, llbc)))
}

/// Inner struct of a by-value `#[repr(transparent)]` newtype.
///
/// `celldict.py` `erase({})` stores the dicttable itself; `ModuleDictStorage`
/// is a no-op alias of that `RDict` (`heaptracker.py all_fielddescrs` /
/// `inline_struct_field_leaves`). A pointer-shaped payload is a GC handle
/// (`PyError.0` is `*mut PyErrorObject`) and keeps the wrapper's own field.
/// A compiler env (`TypeDeclSrc::Closure`) is a struct of its upvars,
/// even when rustc emits a one-field `repr(transparent)` layout around
/// the first capture (`rpbc.py` frozen PBC / `description.py`
/// `FunctionDesc`).
pub(in crate::front::mir) fn transparent_by_value_inner_fields<'a>(
    td: &'a TypeDecl,
    llbc: &'a Llbc,
) -> Option<(&'a TypeDecl, &'a [FieldDecl])> {
    if type_decl_is_closure_env(td) {
        return None;
    }
    let (index, _) = transparent_nonzst_field(td, llbc)?;
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    let field = fields.get(index)?;
    let field_node = strip_ty_wrappers(tyref_node(&field.ty, llbc)?, llbc)?;
    if field_node
        .as_object()
        .is_some_and(|obj| obj.contains_key("RawPtr"))
        || type_node_is_mut_ref(field_node, llbc)
        || type_node_shared_ref_pointee(field_node, llbc).is_some()
        || type_node_is_fn_ptr(field_node, llbc)
        || type_node_is_thin_box(field_node, llbc)
    {
        return None;
    }
    let inner_id = adt_node_def_id(field_node)?;
    if inner_id == td.def_id {
        return None;
    }
    let inner = llbc.type_by_id(inner_id)?;
    let owner = type_decl_struct_owner(inner, llbc)?;
    let inner_fields = match &owner.kind {
        TypeDeclKind::Struct(fields) => fields.as_slice(),
        _ => return None,
    };
    (!inner_fields.is_empty()).then_some((owner, inner_fields))
}

pub(in crate::front::mir) fn field_is_zst(ty: &TyRef, llbc: &Llbc) -> bool {
    if is_unit_type(ty, llbc) || tyref_is_zero_sized(ty, llbc) {
        return true;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    if json_ty_byte_size(node, llbc) == Some(0) {
        return true;
    }
    let Some(adt) = node
        .as_object()
        .and_then(|obj| obj.get("Adt"))
        .and_then(|adt| adt.as_object())
    else {
        return false;
    };
    let is_tuple = adt.get("builtin").and_then(|id| id.as_str()) == Some("Tuple");
    let empty = type_decl_ref_generics(adt, llbc)
        .and_then(|generics| generics.get("types"))
        .and_then(|types| types.as_array())
        .is_some_and(|types| types.is_empty());
    is_tuple && empty
}

/// `&T` / `&mut T` where `T` is a `repr(transparent)` wrapper of a scalar.
/// A residual callee expects a real address for that borrow; the word is not
/// one. A raw pointer is left alone.
pub(in crate::front::mir) fn tyref_is_borrowed_transparent_scalar(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    if !output_type_is_ref(ty, llbc) {
        return false;
    }
    // The host type peels to `usize`; the JIT word is the frame. A
    // residual callee that sees `&FrameAnchor` would see the `{depth}`
    // layout; `frame_anchor::residual_escape` declines that.
    if frame_anchor::tyref_is_anchor(ty, llbc) || frame_anchor::tyref_is_borrow_of_anchor(ty, llbc)
    {
        return false;
    }
    matches!(
        tyref_transparent_inner_value_type(
            ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ),
        Some(
            ValueType::Int
                | ValueType::Unsigned
                | ValueType::Bool
                | ValueType::Float
                | ValueType::SingleFloat
                | ValueType::Int128
                | ValueType::UInt128
        )
    )
}

/// ADT id of a type expression: inline `Value`, `Deduplicated`, or a bare `Adt`.
pub(in crate::front::mir) fn tyexpr_to_adt_def_id(
    llbc: &Llbc,
    ty: &serde_json::Value,
) -> Option<u64> {
    resolve_tyexpr_to_adt_def_id_free(llbc, ty).or_else(|| adt_node_def_id(ty))
}

pub(in crate::front::mir) fn deref_trait_decl_id(llbc: &Llbc) -> Option<u64> {
    let mut found = None;
    for decl in llbc.iter_trait_decls() {
        if decl.item_meta.name_path_str() != "core::ops::deref::Deref" {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(decl.def_id);
    }
    found
}

pub(in crate::front::mir) enum DerefTargetBind<'a> {
    Absent,
    Value(&'a serde_json::Value),
    Ambiguous,
}

/// The one `TraitType` of `trait_id` on this impl row.
///
/// Two bindings for the same trait are not a guess: the caller peels.
pub(in crate::front::mir) fn deref_impl_target_bind(
    types: &[Option<majit_charon_reader::AssocType>],
    trait_id: u64,
) -> DerefTargetBind<'_> {
    let mut count = 0usize;
    let mut value = None;
    for entry in types.iter().flatten() {
        if entry.trait_id != Some(trait_id) {
            continue;
        }
        count += 1;
        if count > 1 {
            return DerefTargetBind::Ambiguous;
        }
        value = entry.value.as_ref();
    }
    match value {
        Some(value) if count == 1 => DerefTargetBind::Value(value),
        _ => DerefTargetBind::Absent,
    }
}

/// Class root of a type expression that does not re-enter
/// [`transparent_deref_target_class`]. A `Deref::Target` is already a
/// struct; its class is the nominal leaf, tombstone spelling included.
pub(in crate::front::mir) fn nominal_adt_class_root(
    ty: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let tyref = TyRef::Other(ty.clone().into());
    let node = strip_ty_wrappers(tyref_node(&tyref, llbc)?, llbc)?.clone();
    if let Some(root) = adt_node_class_root_identity(&node, llbc, tombstoned) {
        return Some(root);
    }
    let raw_pointee = node
        .as_object()?
        .get("RawPtr")?
        .as_array()?
        .first()?
        .clone();
    let pointee = strip_ty_wrappers(&raw_pointee, llbc)?.clone();
    adt_node_class_root_identity(&pointee, llbc, tombstoned)
}

/// Whether `decl` is a GC handle whose `Deref::Target` class applies.
///
/// A `Struct` must have one sized field that is already a `Ref`. The
/// field being this wrapper would re-enter the rule; `*mut T` is not an
/// ADT, so a pointer field does not trip that check. An `Opaque`
/// dependency view has no field list: one pointer word that is not a
/// linked scalar is the same handle.
pub(in crate::front::mir) fn transparent_handle_has_deref_class(
    decl: &TypeDecl,
    wrapper_id: u64,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    match &decl.kind {
        TypeDeclKind::Struct(fields) => {
            let Some((index, _)) = transparent_nonzst_field(decl, llbc) else {
                return false;
            };
            let Some(field) = fields.get(index) else {
                return false;
            };
            if let Some(field_node) =
                tyref_node(&field.ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc))
                && adt_node_def_id(field_node) == Some(wrapper_id)
            {
                return false;
            }
            matches!(
                tyref_to_value_type_with(
                    &field.ty,
                    llbc,
                    tombstoned,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    None,
                ),
                ValueType::Ref(_)
            )
        }
        TypeDeclKind::Opaque => opaque_pointer_handle(decl, llbc),
        _ => false,
    }
}

/// `Opaque` `repr(transparent)` declaration whose layout is one pointer
/// and which [`discover_transparent_scalar_kinds`] did not link as a
/// scalar. The `Deref` impl, not the missing field type, names the class.
pub(in crate::front::mir) fn opaque_pointer_handle(decl: &TypeDecl, llbc: &Llbc) -> bool {
    if !decl.is_repr_transparent() {
        return false;
    }
    if transparent_scalar_kind_for_path(decl.item_meta.name_path_str(), llbc).is_some() {
        return false;
    }
    let Some(width) = llbc.target_pointer_size() else {
        return false;
    };
    let target = std::env::var("TARGET").unwrap_or_default();
    harvest_layout_for_target(decl, llbc, &target).and_then(|layout| layout.size)
        == Some(u64::from(width))
}

/// Class of a `repr(transparent)` GC handle's `Deref::Target`.
///
/// The defining crate records one sized field, and that field must
/// already be a `Ref` (including `Ref(None)`). A dependency artefact
/// keeps the `repr(transparent)` layout and the `Deref` impl but emits
/// the declaration as `Opaque`, with no field type
/// (`link_transparent_scalar_types` is the same opacity for scalars).
/// That view is this handle when its layout is one pointer word and it
/// is not a scalar whose bank was linked from the defining crate.
/// `Target` must be one struct, or the same struct seen as `Opaque` in
/// a dependency artefact. Its class is [`nominal_adt_class_root`], so a
/// tombstoned leaf stays disambiguated and the target lookup does not
/// re-enter this rule. No impl, an enum or alias `Target`, or two
/// targets with different classes keep the transparent peel. A target
/// with no class root does not apply. Two impls that name the same
/// class do.
pub(in crate::front::mir) fn transparent_deref_target_class(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let wrapper_id = adt_node_def_id(node)?;
    let decl = llbc.type_by_id(wrapper_id)?;
    if !transparent_handle_has_deref_class(
        decl,
        wrapper_id,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return None;
    }
    let trait_id = deref_trait_decl_id(llbc)?;
    let mut class = None;
    for (i, row) in llbc.trait_impl_rows_of(trait_id) {
        let Some(self_ty) = row.pointer("/impl_trait/generics/types/0") else {
            continue;
        };
        let Some(self_id) = tyexpr_to_adt_def_id(llbc, self_ty) else {
            continue;
        };
        if !same_nominal_adt(llbc, self_id, wrapper_id) {
            continue;
        }
        let target_ty = match deref_impl_target_bind(llbc.trait_impl_types(i), trait_id) {
            DerefTargetBind::Ambiguous => return None,
            DerefTargetBind::Absent => continue,
            DerefTargetBind::Value(target_ty) => target_ty,
        };
        let Some(target_id) = tyexpr_to_adt_def_id(llbc, target_ty) else {
            continue;
        };
        let Some(target_decl) = llbc.type_by_id(target_id) else {
            continue;
        };
        // A dependency may see the target struct as `Opaque`. An enum,
        // union, or alias is not that class.
        if !matches!(
            target_decl.kind,
            TypeDeclKind::Struct(_) | TypeDeclKind::Opaque
        ) {
            continue;
        }
        // A target whose class root is `None` (core/std/alloc with type
        // arguments, via the nominal leaf) does not apply. The nominal
        // root keeps a handle `Target` from re-entering this function
        // through [`adt_node_class_root_with`].
        let root = nominal_adt_class_root(target_ty, llbc, tombstoned)?;
        match &class {
            None => class = Some(root),
            Some(previous) if previous != &root => return None,
            Some(_) => {}
        }
    }
    class
}

/// `TyRef` of a named ADT declaration, for Deref-target / handle-field
/// lookups that already have the `TypeDecl` in hand.
pub(in crate::front::mir) fn type_decl_adt_tyref(def_id: u64) -> TyRef {
    TyRef::Other(serde_json::json!({"Adt": {"id": def_id, "generics": {"types": []}}}).into())
}

/// Field-row spelling of a transparent GC handle, or of a raw pointer to one.
///
/// `project_struct_field_type` turns the row into the payload class, and
/// `field_metadata` sizes it. The cast writes the `Deref::Target` class
/// (`OperationError` carries `w_type` and `_w_value`). A bare class name is
/// a by-value nested struct of that object's full size; `*mut {class}`
/// projects to the same class and stays one pointer word.
pub(in crate::front::mir) fn transparent_handle_field_spelling(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    if let Some(root) = transparent_deref_target_class(
        ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return Some(format!("*mut {root}"));
    }
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let pointee = node.as_object()?.get("RawPtr")?.as_array()?.first()?;
    let pointee_ty = TyRef::Other(pointee.clone().into());
    let root = transparent_deref_target_class(
        &pointee_ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    )?;
    Some(format!("*mut {root}"))
}

pub(in crate::front::mir) fn tyref_transparent_inner_value_type(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ValueType> {
    // The host type peels to `usize`; `tyref_is_anchor` paints the frame
    // Ref instead. Callers that peel before that paint must not take the
    // depth word (`dont_look_inside_return_token` / ARG kinds).
    if frame_anchor::tyref_is_anchor(ty, llbc) || frame_anchor::tyref_is_borrow_of_anchor(ty, llbc)
    {
        return None;
    }
    // The env is a struct of upvars even when rustc wraps capture 0 in
    // `repr(transparent)` (`description.py` `FunctionDesc`, `rpbc.py`).
    if tyref_is_closure_env(ty, llbc) {
        return None;
    }
    // Peel the reference the way the atomic sibling does. A borrow of the
    // wrapper has to answer with the same bank as the wrapper itself:
    // `Rvalue::Ref` aliases the referent's Variable rather than introducing a
    // new one, so a wrapper that types as its inner scalar by value and as a
    // GC reference through a borrow puts one machine word in two register
    // banks — the caller passes it in the int list while the callee's
    // parameter is declared `r`. `strip_ty_wrappers` leaves `RawPtr` alone,
    // so a raw pointer to the wrapper keeps pointer semantics.
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let id = adt_node_def_id(node)?;
    let decl = llbc.type_by_id(id)?;
    // The linked kind is the inner word. A foreign `Opaque` decl keeps
    // `repr.transparent: false`; `apply_published_structs` turns that
    // import into a `Struct` and does not copy `repr`. The interpreter
    // artefact also keeps `CodeFlags` as a Struct with `transparent:
    // false`. RPython stores those flags as `r_uint`
    // (`IntegerRepr.rtype_or_`); reading a copied field would retype
    // the word, so the kind stays the scalar table for every spelling.
    // `transparent_scalar_inner_value_for_path` walks a suffix against the
    // external table (`bytecode::CodeFlags`); interned class_roots use the
    // crate-stripped spelling (`eval::FrameAnchor`).
    let path = decl.item_meta.name_path();
    let stripped = strip_crate_prefix(&path);
    if let Some(inner) = transparent_scalar_inner_value_for_path(&path, llbc).or_else(|| {
        (stripped != path && stripped.contains("::"))
            .then(|| transparent_scalar_inner_value_for_path(&stripped, llbc))
            .flatten()
    }) {
        return Some(inner);
    }
    // An unpublished Opaque has no field list; the bank above is its
    // only peel. A published copy is a Struct that still carries
    // `repr.transparent` from the foreign layout, so the unique
    // scalar-word field is the ABI the same way a defining-crate
    // Struct is.
    if matches!(&decl.kind, TypeDeclKind::Opaque) {
        return None;
    }
    let path = decl.item_meta.name_path();
    match &decl.kind {
        TypeDeclKind::Struct(fields) => {
            // Whole-input layout discovery links the public wrapper to the
            // bottom scalar even when Charon marks only an inner carrier as
            // `repr(transparent)`. This applies through a borrow as well:
            // construction and field projection have already selected the
            // same `IntegerRepr.lowleveltype` word.
            if transparent_integer_newtype_inner_field(decl, fields, llbc, gc_struct_ids).is_some()
                && let Some(kind) = llbc.transparent_scalar_kind(&path)
            {
                return Some(transparent_scalar_value_type(kind));
            }
            if decl.is_repr_transparent() {
                let field = if let Some((index, _)) = transparent_nonzst_field(decl, llbc) {
                    fields.get(index)?
                } else if let [only] = fields.as_slice() {
                    only
                } else {
                    return None;
                };
                let empty: &[serde_json::Value] = &[];
                let generics = type_decl_ref_generics(node.get("Adt")?.as_object()?, llbc);
                let types = generics
                    .and_then(|g| g.get("types"))
                    .and_then(serde_json::Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(empty);
                let const_generics = generics
                    .and_then(|g| g.get("const_generics"))
                    .and_then(serde_json::Value::as_array)
                    .map(Vec::as_slice)
                    .unwrap_or(empty);
                // The decl field is written over the wrapper's own type params;
                // the instantiation's args are substituted first (the wrapper is
                // monomorphic at the use site).
                let field_ty =
                    crate::front::clause_spec::subst_tyref(&field.ty, llbc, types, const_generics);
                // The field's low-level value. A STR pointer (`*mut Utf8Str`,
                // `*mut BytesBlock` — Charon erases the alias) is already
                // `ValueType::Str`: `tyref_raw_ptr_pointee_is_string_value`
                // runs before the GC-pointer arm of `tyref_to_value_type_with`.
                // `registered_gc_ptr_class_root_with` answers for a raw
                // pointer onto a registered GC ADT. The word is the STR
                // (`ll_strhash` / `ll_streq`). Construction and `.0` are
                // then the identity.
                // A registered GC pointer peels the same way: `history.getkind`
                // of a GC `Ptr` is `'ref'`, and `repr(transparent)` construction
                // / `.0` are the identity on that word. Keep the wrapper only
                // when the wrapper itself is a registered GC class
                // (`gc_struct_ids` contains its StructId — the intern
                // `adt_node_class_root_identity` names for a GcType struct).
                // Peeling that object would intern the allocated instance as
                // its payload pointer.
                let inner = tyref_to_value_type_with(
                    &field_ty,
                    llbc,
                    tombstoned,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                    struct_fields,
                );
                if matches!(inner, ValueType::Str) {
                    return Some(inner);
                }
                if registered_gc_ptr_class_root_with(
                    &field_ty,
                    llbc,
                    tombstoned,
                    gc_struct_ids,
                    raw_alloc_flavor_structs,
                )
                .is_some()
                    && gc_struct_ids.contains(&struct_id_for_type_decl(decl))
                {
                    return None;
                }
                Some(inner)
            } else if output_type_is_ref(ty, llbc) {
                // `&Plain` / `&VersionTag` is an address. Peeling the
                // referent into Int here makes
                // `refuse_borrowed_transparent_scalar_residual` treat a
                // non-transparent borrow as a scalar word.
                None
            } else {
                // A by-value Copy newtype around one primitive integer is
                // that integer. RPython's rtyper gives one lltype per
                // value (`history.getkind`) and `getcalldescr` reads
                // `[v.concretetype for v in op.args[1:]]` (`call.py`),
                // so the helper Input / FUNC.ARGS / calldescr kind cannot
                // disagree with the live word. `VersionTag(u64)` is the
                // case: it is not `repr(transparent)`, construction and
                // SROA alias the inner serial as Int, and a Ref paint
                // here aborted CALL_PURE of
                // `_getdictvalue_no_unwrapping_pure` with
                // `GotoIfNotValueNotConcrete` on that Int.
                integer_newtype_inner_value_type(decl, fields, llbc, gc_struct_ids)
            }
        }
        _ => None,
    }
}

/// Bottom integer field of a non-GC tuple-struct newtype chain.
///
/// Each link is the unique non-ZST positional field of its value layout; the walk
/// stops only at a machine integer (`iN` / `uN` / `isize` / `usize`, not
/// `i128`/`u128`). This is the lltype RPython's `IntegerRepr.lowleveltype`
/// carries through construction and field projection. Named one-field
/// wrappers (`RangeFrom.start`, a rust-heap `String`'s header word), GC
/// instances, pointers, and floats stay `None`.
pub(in crate::front::mir) fn integer_newtype_inner_field<'a>(
    decl: &'a TypeDecl,
    fields: &'a [FieldDecl],
    llbc: &'a Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<&'a TyRef> {
    if gc_struct_ids.contains(&struct_id_for_type_decl(decl)) {
        return None;
    }
    let field = integer_newtype_inner_field_structural(decl, fields, llbc)?;
    integer_newtype_scalar_field(field, llbc, gc_struct_ids)
}

/// Bottom integer of a layout chain whose representation is made transparent
/// by one of its newtype links.
///
/// Charon can report the public bitflags wrapper as `repr(Rust)` while its
/// sole field is the generated `repr(transparent)` carrier. The outer layout
/// is still that carrier at offset zero. An ordinary Rust tuple newtype whose
/// field is directly an integer does not satisfy this predicate, so borrowing
/// it remains an address. This is the distinction RPython's
/// `IntegerRepr.lowleveltype` makes after the frontend has selected the
/// integer representation.
pub(in crate::front::mir) fn transparent_integer_newtype_inner_field<'a>(
    decl: &'a TypeDecl,
    fields: &'a [FieldDecl],
    llbc: &'a Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<&'a TyRef> {
    if gc_struct_ids.contains(&struct_id_for_type_decl(decl)) {
        return None;
    }
    if decl.is_repr_transparent() {
        return integer_newtype_inner_field(decl, fields, llbc, gc_struct_ids);
    }
    let field = integer_newtype_inner_field_structural(decl, fields, llbc)?;
    let node = tyref_node(field, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let inner = llbc.type_by_id(adt_node_def_id(node)?)?;
    let TypeDeclKind::Struct(inner_fields) = &inner.kind else {
        return None;
    };
    transparent_integer_newtype_inner_field(inner, inner_fields, llbc, gc_struct_ids)
}

/// Shape of a by-value one-integer tuple struct, ignoring GC taint.
///
/// `history.getkind` / `descr.py get_field_descr` of that FIELD type is
/// the inner integer. Field-0 GC closure must not follow this shape as
/// an inlined parent (`struct_field0_type_id`).
pub(in crate::front::mir) fn type_decl_is_by_value_integer_newtype(
    decl: &TypeDecl,
    llbc: &Llbc,
) -> bool {
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return false;
    };
    let Some(field) = integer_newtype_inner_field_structural(decl, fields, llbc) else {
        return false;
    };
    integer_newtype_scalar_field_structural(field, llbc).is_some()
}

/// True when `ty` is a primitive word, not an instance with a classdef.
///
/// RPython `history.getkind` of that word is `'int'` / `'float'`
/// (`IntegerRepr` / `BoolRepr` / `FloatRepr`). `unaryop.py`
/// `SomeObject.getattr` has no attributes on an integer, so an inherent
/// method whose receiver is this word is a `simple_call` of the FunDecl
/// (`description.py` `FunctionDesc`), not `CallTarget::Method`.
pub(in crate::front::mir) fn tyref_is_primitive_word(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    matches!(
        tyref_to_value_type_with(
            ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ),
        ValueType::Int
            | ValueType::Unsigned
            | ValueType::Bool
            | ValueType::Float
            | ValueType::SingleFloat
            | ValueType::Int128
            | ValueType::UInt128
    )
}

/// Unique non-ZST positional field of a struct. Charon drops `_0` to
/// `name: None` (`ullbc.rs FieldDecl`). A named payload is a real field
/// (`RangeFrom.start`), not IntegerRepr. This walk does not consult
/// `unique_nonzst_field`: that helper refuses published copies that are
/// not `repr(transparent)`, which would miss `StrKeyHasher(u64)` when
/// another crate's copy is the decl `finish(&self)` classifies.
pub(in crate::front::mir) fn unique_positional_nonzst_field_index(
    fields: &[FieldDecl],
    llbc: &Llbc,
) -> Option<usize> {
    let mut found = None;
    for (index, field) in fields.iter().enumerate() {
        if field_is_zst(&field.ty, llbc) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        if field.name.is_some() {
            return None;
        }
        found = Some(index);
    }
    found
}

pub(in crate::front::mir) fn integer_newtype_inner_field_structural<'a>(
    decl: &TypeDecl,
    fields: &'a [FieldDecl],
    llbc: &Llbc,
) -> Option<&'a TyRef> {
    let path = decl.item_meta.name_path_str();
    if path == STRING_BUILDER_PATH || path == "alloc::string::String" {
        return None;
    }
    let carrier = llbc.exception_carrier();
    if !carrier.is_empty() && path == carrier {
        return None;
    }
    let index = unique_positional_nonzst_field_index(fields, llbc)?;
    let field = fields.get(index)?;
    Some(&field.ty)
}

fn integer_newtype_scalar_field_structural<'a>(ty: &'a TyRef, llbc: &'a Llbc) -> Option<&'a TyRef> {
    if one_word_integer_scalar_value_type(ty, llbc).is_some() {
        return Some(ty);
    }
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let field = integer_newtype_inner_field_structural(decl, fields, llbc)?;
    integer_newtype_scalar_field_structural(field, llbc)
}

fn integer_newtype_scalar_field<'a>(
    ty: &'a TyRef,
    llbc: &'a Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<&'a TyRef> {
    if one_word_integer_scalar_value_type(ty, llbc).is_some() {
        return Some(ty);
    }
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    if gc_struct_ids.contains(&struct_id_for_type_decl(decl)) {
        return None;
    }
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let field = integer_newtype_inner_field_structural(decl, fields, llbc)?;
    integer_newtype_scalar_field(field, llbc, gc_struct_ids)
}

fn integer_newtype_inner_value_type(
    decl: &TypeDecl,
    fields: &[FieldDecl],
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<ValueType> {
    one_word_integer_scalar_value_type(
        integer_newtype_inner_field(decl, fields, llbc, gc_struct_ids)?,
        llbc,
    )
}

/// Field type is a Charon `Scalar` integer that occupies one JIT int
/// word. Pointers, fieldless enums, and other shapes that
/// [`tyref_to_value_type_with`] paints `Int` are not this: peeling
/// those would collapse an address or a tag wrapper into the payload.
fn one_word_integer_scalar_value_type(ty: &TyRef, llbc: &Llbc) -> Option<ValueType> {
    let resolved = tyref_node(ty, llbc)?;
    let value = strip_ty_indirections(resolved, llbc).unwrap_or(resolved);
    let scalar = value.as_object()?.get("Scalar")?;
    let int = scalar.as_object()?.get("Integer")?.as_object()?;
    if int.get("Signed").and_then(serde_json::Value::as_str) == Some("I128")
        || int.get("Unsigned").and_then(serde_json::Value::as_str) == Some("U128")
    {
        return None;
    }
    if int.contains_key("Unsigned") {
        Some(ValueType::Unsigned)
    } else if int.contains_key("Signed") {
        Some(ValueType::Int)
    } else {
        None
    }
}

/// Physical word of a by-value `Copy` struct whose unique non-ZST field is
/// a one-word integer (`rordereddict.py` `DICTENTRYARRAY`, `rgc.ll_arraycopy`
/// `copy_struct_item`). Locals of this ADT stay instances; a `Vec` / slice
/// of it stores the field word inline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OneWordStructItem {
    pub physical: String,
    pub signed: bool,
    pub adt_id: u64,
    pub field_name: String,
}

/// Admit a concrete `Copy` struct as a one-word Vec/slice item.
///
/// `integer_newtype_inner_field_structural` keeps named-field wrappers as
/// instances. This classifier is only the container's physical item: the
/// unique non-ZST field (named or positional, [`unique_nonzst_field`]) is
/// a one-word integer after the ADT's type arguments are substituted.
pub(crate) fn one_word_copy_struct_item(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<OneWordStructItem> {
    let node = strip_ty_indirections(node, llbc)?;
    if node.get("Ref").is_some() || node.get("RawPtr").is_some() {
        return None;
    }
    let node = type_node_peel_aliases(node, llbc)?;
    if node.get("TypeVar").is_some() || node.get("TraitType").is_some() {
        return None;
    }
    let id = json_ty_adt_def_id(llbc, node).or_else(|| adt_node_def_id(node))?;
    let td = llbc.type_by_id(id)?;
    let owner = type_decl_struct_owner(td, llbc)?;
    // `llmemory.GCREF` / `majit_ir::GcRef` is already the GC pointer
    // word (`fn_ptr_pointee_is_gcref`). Locals are not instances.
    if fn_ptr_pointee_is_gcref(node, llbc) {
        return None;
    }
    if !adt_has_positive_copy_impl(llbc, owner.def_id) && !adt_has_positive_copy_impl(llbc, id) {
        return None;
    }
    let (index, field_name) = unique_nonzst_field(owner, llbc)?;
    let TypeDeclKind::Struct(fields) = &owner.kind else {
        return None;
    };
    let field = fields.get(index)?;
    let subst = adt_node_type_subst(node, llbc);
    let mut field_node = super::consteval::tyref_json(&field.ty);
    crate::front::clause_spec::substitute_type_vars(&mut field_node, llbc, &subst, &[]);
    let field_ty = TyRef::Other(field_node.into());
    let value_type = one_word_integer_scalar_value_type(&field_ty, llbc)?;
    let resolved = tyref_node(&field_ty, llbc)?;
    let value = strip_ty_indirections(resolved, llbc).unwrap_or(resolved);
    let physical = charon_literal_to_ast_string(value.as_object()?.get("Scalar")?);
    if physical.starts_with("??") {
        return None;
    }
    Some(OneWordStructItem {
        physical,
        signed: matches!(value_type, ValueType::Int),
        adt_id: owner.def_id,
        field_name,
    })
}

/// Physical word register of [`OneWordStructItem`].
impl OneWordStructItem {
    pub(in crate::front::mir) fn word_value_type(&self) -> ValueType {
        if self.signed {
            ValueType::Int
        } else {
            ValueType::Unsigned
        }
    }
}

/// [`one_word_copy_struct_item`] of a `TyRef` node.
pub(in crate::front::mir) fn tyref_one_word_copy_struct_item(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<OneWordStructItem> {
    one_word_copy_struct_item(tyref_node(ty, llbc)?, llbc)
}

pub(in crate::front::mir) fn value_type_is_transparent_scalar_word(ty: &ValueType) -> bool {
    matches!(
        ty,
        ValueType::Int
            | ValueType::Unsigned
            | ValueType::Bool
            | ValueType::Float
            | ValueType::SingleFloat
            | ValueType::Int128
            | ValueType::UInt128
    )
}

pub(in crate::front::mir) fn transparent_scalar_value_type(
    kind: majit_charon_reader::TransparentScalarKind,
) -> ValueType {
    match kind {
        majit_charon_reader::TransparentScalarKind::Signed => ValueType::Int,
        majit_charon_reader::TransparentScalarKind::Unsigned => ValueType::Unsigned,
        majit_charon_reader::TransparentScalarKind::Bool => ValueType::Bool,
        majit_charon_reader::TransparentScalarKind::Float => ValueType::Float,
    }
}

/// `core::cell::UnsafeCell<T>`, the `#[repr(transparent)]` cell word.
pub(in crate::front::mir) fn tyref_is_unsafecell(ty: &TyRef, llbc: &Llbc) -> bool {
    adt_path_of_tyref(ty, llbc)
        .is_some_and(|p| p == "core::cell::UnsafeCell" || p.ends_with("::UnsafeCell"))
}

/// Peel one `Ref` wrapper, leaving `RawPtr` in place.
fn tyref_peel_one_reference(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let r = node.as_object()?.get("Ref")?;
    let (inner, _) = ref_inner_and_kind(r);
    Some(TyRef::Other(inner?.clone().into()))
}

/// Peel references, `UnsafeCell`, and `Box` until a slice `[T]`. The bool
/// is whether `UnsafeCell` sat on the path.
///
/// RPython has no cell: `getfield` of that wrapping field is the GC
/// array (`rclass.py` / `lltype.py` `getfield`; `rlist.py` `ll_len` /
/// `ll_getitem_nonneg`).
fn peel_unsafecell_box_to_slice_ty(ty: &TyRef, llbc: &Llbc) -> Option<(TyRef, bool)> {
    let mut cur = clone_tyref(ty);
    let mut saw_cell = false;
    for _ in 0..8 {
        if let Some(inner) = tyref_peel_one_reference(&cur, llbc) {
            cur = inner;
            continue;
        }
        if tyref_is_unsafecell(&cur, llbc) {
            saw_cell = true;
            cur = tyref_adt_generics_type_arg(&cur, 0, llbc)?;
            continue;
        }
        let Some(node) = tyref_node(&cur, llbc) else {
            return None;
        };
        if let Some(pointee) = type_node_box_pointee(node, llbc) {
            cur = TyRef::Other(pointee.clone().into());
            continue;
        }
        if tyref_strips_to_slice(&cur, llbc) {
            return Some((cur, saw_cell));
        }
        return None;
    }
    None
}

/// Peel `UnsafeCell` / `Box` until a slice `[T]`. The bool is whether
/// `UnsafeCell` sat on the path.
///
/// RPython has no cell: `getfield` of that wrapping field is the GC
/// array (`rclass.py` / `lltype.py` `getfield`; `rlist.py` `ll_len` /
/// `ll_getitem_nonneg`).
pub(in crate::front::mir) fn peel_unsafecell_box_to_slice_spelling(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<(String, bool)> {
    let (slice_ty, saw_cell) = peel_unsafecell_box_to_slice_ty(ty, llbc)?;
    let spelling = tyref_to_ast_string(&slice_ty, llbc);
    let normalized = peel_ref_prefix(&spelling);
    slice_element_spelling(normalized).map(|_| (normalized.to_string(), saw_cell))
}

/// Element TyRef of a slice node (`{"Slice": [elem, …]}` or builtin
/// `Slice`). Wrappers on `ty` are stripped first.
fn slice_tyref_element(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc))?;
    if let Some(elem) = node
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    {
        return Some(TyRef::Other(elem.clone().into()));
    }
    if node.get("Adt").and_then(type_decl_ref_builtin) == Some("Slice") {
        return tyref_adt_generics_type_arg(ty, 0, llbc);
    }
    None
}

/// Unique struct field of `recv_ty` whose type wraps `UnsafeCell` and
/// peels to the same ARRAY identity as `dest_ty` (`slice_array_type_id`).
/// Two matching fields, or none, is `None`.
pub(in crate::front::mir) fn unique_unsafecell_slice_deref_field_index(
    recv_ty: &TyRef,
    dest_ty: &TyRef,
    llbc: &Llbc,
) -> Option<usize> {
    let dest_id = slice_array_type_id(&tyref_to_ast_string(dest_ty, llbc))?;
    let td = tyref_type_decl(recv_ty, llbc)?;
    let fields = type_decl_struct_fields(td, llbc)?;
    let mut found = None;
    for (idx, field) in fields.iter().enumerate() {
        let field_ty = tyref_subst_bound_typevar(&field.ty, recv_ty, llbc);
        let Some((slice_spelling, saw_cell)) =
            peel_unsafecell_box_to_slice_spelling(&field_ty, llbc)
        else {
            continue;
        };
        if !saw_cell {
            continue;
        }
        let Some(id) = slice_array_type_id(&slice_spelling) else {
            continue;
        };
        if id != dest_id {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(idx);
    }
    found
}

/// `core::cell::Cell<T>` (not `nestedscope::Cell`).
pub(in crate::front::mir) fn tyref_is_std_cell(ty: &TyRef, llbc: &Llbc) -> bool {
    adt_path_of_tyref(ty, llbc).is_some_and(|p| {
        p == "core::cell::Cell"
            || p == "std::cell::Cell"
            || p == "crate::cell::Cell"
            || p == "cell::Cell"
            || p.ends_with("::cell::Cell")
    })
}

/// `Arg<T>` from `rustpython_compiler_core::bytecode::instruction` —
/// the zero-sized oparg marker (`pub struct Arg<T: OpArgType>
/// (PhantomData<T>)`, instruction.rs).  The external decl is
/// Opaque in the LLBC, so a payload row spelled through it would
/// project to an attr the annotator cannot type; the lifted model
/// carries the marker as a plain integer instead.  `Arg::get` is the
/// identity of its `OpArg` argument (`oparg_arg_get_alias` at call
/// sites; [`maybe_oparg_arg_get_identity_body`] of the FunDecl).
pub(in crate::front::mir) fn tyref_is_bytecode_arg_marker(ty: &TyRef, llbc: &Llbc) -> bool {
    adt_path_of_tyref(ty, llbc)
        .is_some_and(|p| p == "rustpython_compiler_core::bytecode::instruction::Arg")
}

/// `Arg::<T>::get(self, arg: OpArg) -> T` (`instruction.rs`).
///
/// The same structural test as `oparg_arg_get_alias`: the leaf is
/// `get` and `inputs[1]` is `oparg::OpArg`. No other `.get` (slice /
/// `Vec` / map) takes an `OpArg`. `try_get` shares the inputs and
/// keeps its `Result` body.
pub(in crate::front::mir) fn fun_decl_is_oparg_arg_get(llbc: &Llbc, fd: &FunDecl) -> bool {
    if fd.item_meta.name_path_str().rsplit("::").next() != Some("get") {
        return false;
    }
    let inputs = &fd.signature.inputs;
    if inputs.len() != 2 {
        return false;
    }
    tyref_is_bytecode_arg_marker(&inputs[0], llbc)
        && adt_path_of_tyref(&inputs[1], llbc).is_some_and(|p| p.ends_with("oparg::OpArg"))
}

/// Identity Unstructured of `Arg::get`: copy the `OpArg` argument onto
/// the return local. `None` when T is a fieldless enum — those keep the
/// `Ref` enum shape so a downstream `Discriminant` still reads a tag
/// (`oparg_arg_get_alias`).
pub(in crate::front::mir) fn maybe_oparg_arg_get_identity_body(
    llbc: &Llbc,
    fd: &FunDecl,
    inputs: &[TyRef],
    output: &TyRef,
) -> Option<Unstructured> {
    if !fun_decl_is_oparg_arg_get(llbc, fd) {
        return None;
    }
    if tyref_is_fieldless_enum_free(output, llbc) {
        return None;
    }
    crate::front::clause_spec::identity_unstructured_copying_input(1, inputs, output)
}

/// An instance of a class with no fields is still an instance.
/// `Bookkeeper.immutablevalue` of an instance is `SomeInstance(classdef)`
/// (`bookkeeper.py`); `InstanceRepr.convert_const` materialises one
/// prebuilt instance per class (`rclass.py convert_const`).
/// `FunctionDesc.pycall` unions that constant into a callee `Ref` input
/// (`description.py`).
/// `Arg<T>` stays Void (`tyref_is_bytecode_arg_marker`). `()` and
/// `PhantomData` have no class_root.
pub(in crate::front::mir) fn tyref_keeps_empty_class_instance(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> bool {
    tyref_is_void_zst(ty, llbc)
        && !tyref_is_option_of_uninhabited(ty, llbc)
        && !tyref_is_bytecode_arg_marker(ty, llbc)
        && tyref_input_class_root(ty, llbc, tombstoned, None).is_some()
}

/// Whether a `TyRef` resolves (behind reference wrappers) to an exact
/// RustPython compiler-core transparent bytecode-oparg integer wrapper.
///
/// `OpArg` and every type emitted by upstream's `newtype_oparg!` macro are
/// `#[repr(transparent)] struct Name(u32)`.  They are opaque dependency
/// declarations in `pyre-interpreter.ullbc`, so their source shape cannot be
/// rediscovered structurally there; keep the literal upstream macro product
/// list instead.  Multi-field oparg records and fieldless oparg enums are not
/// included (the latter take the separate discriminant-int path).
pub(in crate::front::mir) fn tyref_is_oparg(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    let path = td.item_meta.name_path_str();
    let Some(leaf) = path.strip_prefix("rustpython_compiler_core::bytecode::oparg::") else {
        return false;
    };
    matches!(
        leaf,
        "OpArg"
            | "ConstIdx"
            | "VarNum"
            | "VarNums"
            | "LoadAttr"
            | "LoadSuperAttr"
            | "Label"
            | "ResumeContext"
    )
}

/// Field-type spelling of a `newtype_oparg!` transparent `u32` wrapper.
///
/// [`tyref_is_oparg`] is the `TyRef` form (`TypeDecl` `name_path`
/// `rustpython_compiler_core::bytecode::oparg::X`). The annotator's
/// `project_struct_field_type` sees the crate-stripped AST string
/// (`bytecode::oparg::ConstIdx`, `field_row_struct_identity`) and the
/// CAST leaf (`ConstIdx` from `charon_adt_to_ast_string` /
/// `option_payload_tuple_suffix`). A CAST leaf is resolved through
/// `canonical_struct_name` (TypeDecl `name_path` module) before this
/// predicate so `Result<ConstIdx, Infallible>::Ok.__pos_0` unions with
/// the Integer `Into<ConstIdx>` result (`core::convert` `TryFrom`
/// blanket `Ok(U::into(value))`; `annotator/model.py` `SomeInteger`).
/// A lookalike (`other::ConstIdx`) and a bare leaf with no origin
/// keep the named-struct intern.
pub(crate) fn is_oparg_newtype_spelling(ty: &str) -> bool {
    let t = ty
        .trim()
        .trim_start_matches('&')
        .trim_start_matches("mut ")
        .trim();
    let t = t
        .strip_prefix("*const ")
        .or_else(|| t.strip_prefix("*mut "))
        .unwrap_or(t)
        .trim();
    let leaf = if let Some(rest) = t.strip_prefix("rustpython_compiler_core::bytecode::oparg::") {
        rest
    } else if let Some(rest) = t.strip_prefix("bytecode::oparg::") {
        rest
    } else if let Some(rest) = t.strip_prefix("oparg::") {
        rest
    } else {
        return false;
    };
    matches!(
        leaf,
        "OpArg"
            | "ConstIdx"
            | "VarNum"
            | "VarNums"
            | "LoadAttr"
            | "LoadSuperAttr"
            | "Label"
            | "ResumeContext"
    )
}

/// The ADT def_id of an (already wrapper-stripped) type node, or
/// `None` for non-ADT nodes.
pub(in crate::front::mir) fn adt_node_def_id(node: &serde_json::Value) -> Option<u64> {
    let obj = node.as_object()?;
    let payload = match type_node_entry(obj) {
        Some(("Adt", payload)) => payload,
        None => obj.get("Adt")?,
        _ => return None,
    };
    type_decl_ref_adt_id(payload.as_object()?)
}

/// The def id of a nominal ADT `TypeDeclRef` (`{"id": N, "generics": ..,
/// "builtin": null}`). Tuples and `str` are type decls too, tagged by a
/// non-null `builtin`; they have no nominal owner and answer `None`. `Box`
/// is tagged as well but its decl is the nominal `alloc::boxed::Box`, the
/// owner of `impl<T> Box<T>` and `impl Clone for Box<T>`, so it answers
/// its id.
pub(crate) fn type_decl_ref_adt_id(
    tref: &serde_json::Map<String, serde_json::Value>,
) -> Option<u64> {
    let mut id = None;
    let mut builtin = None;
    for (key, value) in tref {
        match key.as_str() {
            "id" => id = value.as_u64(),
            "builtin" => builtin = value.as_str(),
            _ => {}
        }
    }
    match builtin {
        None | Some("Box") => id,
        Some(_) => None,
    }
}

/// Whether two ADT decl ids name one nominal type.  Charon's
/// `--monomorphize` makes each instance of a generic ADT a decl of its own;
/// the instances share the template path they were instantiated from.
pub(crate) fn same_nominal_adt(llbc: &Llbc, a: u64, b: u64) -> bool {
    if a == b {
        return true;
    }
    let (Some(x), Some(y)) = (llbc.type_by_id(a), llbc.type_by_id(b)) else {
        return false;
    };
    x.item_meta.instantiation().is_some()
        && y.item_meta.instantiation().is_some()
        && x.item_meta.name_path_str() == y.item_meta.name_path_str()
}

/// One pointer hop of [`adt_node_type_subst_names_an_adt`], after
/// [`strip_ty_indirections`]. [`std::borrow::Cow::Borrowed`] keeps the
/// child that already lives in `llbc`. [`std::borrow::Cow::Owned`] is
/// that child cloned out of a substituted alias body.
fn pointer_subst_hop<'a>(
    node: &'a serde_json::Value,
    llbc: &'a Llbc,
) -> Option<std::borrow::Cow<'a, serde_json::Value>> {
    use std::borrow::Cow;
    Some(match one_level_pointer_pointee(node, llbc)? {
        Cow::Borrowed(pointee) => {
            Cow::Borrowed(strip_ty_indirections(pointee, llbc).unwrap_or(pointee))
        }
        Cow::Owned(pointee) => {
            let child = strip_ty_indirections(&pointee, llbc).unwrap_or(&pointee);
            Cow::Owned(child.clone())
        }
    })
}

/// A type argument, after peeling `&` / `*mut` / aliases, names an ADT.
/// Scalar-only instantiations (`Option<usize>`) stay on the TypeDecl
/// template so intern remains the tagged Instance.
fn adt_node_type_subst_names_an_adt(node: &serde_json::Value, llbc: &Llbc) -> bool {
    adt_node_type_subst(node, llbc).iter().any(|arg| {
        let Some(inner) = strip_ty_indirections(arg, llbc) else {
            return false;
        };
        let mut inner = std::borrow::Cow::Borrowed(inner);
        loop {
            let next = match &inner {
                std::borrow::Cow::Borrowed(node) => pointer_subst_hop(*node, llbc),
                std::borrow::Cow::Owned(node) => pointer_subst_hop(node, llbc)
                    .map(|next| std::borrow::Cow::Owned(next.into_owned())),
            };
            match next {
                Some(next) => inner = next,
                None => break,
            }
        }
        adt_node_def_id(&inner).is_some()
    })
}

/// Instantiated type arguments of an ADT node (`generics.types`).
pub(in crate::front::mir) fn adt_node_type_subst(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Vec<serde_json::Value> {
    let Some(adt) = node
        .as_object()
        .and_then(|obj| obj.get("Adt"))
        .and_then(serde_json::Value::as_object)
    else {
        return Vec::new();
    };
    type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// The generic arguments of the type a `TypeDeclRef` names.  A
/// Charon-monomorphized type, tuples included, is a decl of its own whose
/// references carry no arguments; they are the arguments its name was
/// instantiated at.
pub(crate) fn type_decl_ref_generics<'a>(
    tref: &'a serde_json::Map<String, serde_json::Value>,
    llbc: &'a Llbc,
) -> Option<&'a serde_json::Value> {
    let own = tref.get("generics");
    let own_has_args = own.is_some_and(generic_args_are_nonempty);
    if own_has_args {
        return own;
    }
    tref.get("id")
        .and_then(serde_json::Value::as_u64)
        .and_then(|id| llbc.type_by_id(id))
        .and_then(|decl| decl.item_meta.instantiation())
        .and_then(|inst| instantiation_generic_args(inst, llbc))
        .or(own)
}

pub(in crate::front::mir) fn generic_args_are_nonempty(generics: &serde_json::Value) -> bool {
    ["types", "const_generics"].iter().any(|key| {
        generics
            .get(key)
            .and_then(serde_json::Value::as_array)
            .is_some_and(|args| !args.is_empty())
    })
}

/// Instantiated `skip_binder` as GenericArgs, including a Deduplicated /
/// Value wrapper of those args or of the instantiated Adt whose own
/// generics are the arguments. A still-wrapped skip_binder with no
/// `types` array would intern a monomorphized Option as the template
/// (`classdef: None`, `getattr __discriminant`).
pub(in crate::front::mir) fn instantiation_generic_args<'a>(
    inst: &'a serde_json::Value,
    llbc: &'a Llbc,
) -> Option<&'a serde_json::Value> {
    let mut cur = inst;
    for _ in 0..8 {
        if generic_args_are_nonempty(cur) {
            return Some(cur);
        }
        if let Some(id) = cur.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            cur = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = cur.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            cur = &arr[1];
            continue;
        }
        if let Some(adt) = cur.get("Adt").and_then(serde_json::Value::as_object) {
            return type_decl_ref_generics(adt, llbc);
        }
        return None;
    }
    None
}

/// The `builtin` tag of a `TypeDeclRef`: `"Tuple"`, `"Str"` or `"Box"`.
pub(crate) fn type_decl_ref_builtin(tref: &serde_json::Value) -> Option<&str> {
    tref.get("builtin")?.as_str()
}

/// The monomorphic-ADT class root of an (already wrapper-stripped)
/// type node, or `None` for non-ADTs and generic instantiations.
///
/// A `repr(transparent)` GC handle keeps the wrapper leaf. The handle
/// intern's as a subclass of `Deref::Target`, so getattr of the handle's
/// own fields (`error::PyError`.0) resolves on the wrapper.
///
/// A by-value transparent newtype intern's as the inner struct
/// (`celldict.py` `erase({})` / `ModuleDictStorage` → `RDict`). A
/// `type T = Struct<…>` alias intern's as that struct
/// (`ModuleDictEntries` → `RDict`). `tyref_to_value_type` already
/// peels the same wrappers; unique-graph `mergeinputargs` needs the
/// intern key to match (`annrpython.py` `mergeinputargs`).
pub(in crate::front::mir) fn adt_node_class_root_with(
    node: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if rbigint_gc_root::type_node_is_root(node, llbc) {
        let id = type_node_peel_aliases(node, llbc).and_then(adt_node_def_id)?;
        let value = rbigint_gc_root::erased_value_ty(id, llbc)?;
        let value_node = tyref_node(&value, llbc)?;
        return adt_node_class_root_with(value_node, llbc, tombstoned);
    }
    // Host `FrameAnchor` is a transparent depth word. Intern of that
    // layout is a raw-word owner, and `declared_graph_result_type`
    // remaps a `"ref"` token to Int (`raw_struct_ptr_from_layout`).
    // The JIT word is the frame; name that class so FUNC.RESULT stays
    // Ref (`dont_look_inside_return_class_root`).
    if frame_anchor::type_node_is_anchor(node, llbc) {
        return frame_anchor::frame_class_root(llbc, tombstoned);
    }
    if frame_box::type_node_is_frame_box(node, llbc) {
        return Some(frame_anchor::FRAME_CLASS_ROOT.to_string());
    }
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    // Pointer-shaped payloads stay on the wrapper (`PyError`).
    // A by-value holder keeps this struct: `get_ll_dict` builds one
    // `DICT` per key/value and `bookkeeper.py` `getuniqueclassdef` is
    // that class object. Following the declared field drops the
    // use-site arguments, so construction would name the unsuffixed
    // inner template while flattened rows (`derive_program_metadata`)
    // name this wrapper.
    if transparent_by_value_inner_fields(td, llbc).is_some()
        && let Some((index, _)) = transparent_nonzst_field(td, llbc)
        && let TypeDeclKind::Struct(fields) = &td.kind
        && let Some(field) = fields.get(index)
        && let Some(field_node) =
            tyref_node(&field.ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc))
        && adt_node_def_id(field_node) != Some(def_id)
        && !type_decl_holds_entry_family_typevar(td, llbc)
    {
        return adt_node_class_root_with(field_node, llbc, tombstoned);
    }
    if matches!(&td.kind, TypeDeclKind::Alias(_))
        && let Some(peeled) = type_node_peel_aliases_subst(node, llbc)
        && adt_node_def_id(peeled.as_ref()) != Some(def_id)
    {
        // The use-site `Adt` carries the arguments `Bookkeeper.getdesc`
        // names. Peeling the alias body alone would leave them open.
        return adt_node_class_root_with(peeled.as_ref(), llbc, tombstoned);
    }
    adt_node_class_root_identity(node, llbc, tombstoned)
}

/// `true` when a generic argument is a pointer-shaped payload: a
/// shared/mut ref, raw pointer, thin `Box`, function pointer, or a
/// transparent wrapper of one (`NonNull<T>`). `Option` of those is the
/// null-pointer niche (`tyref_is_niche_option_ptr`), not an enum class.
pub(in crate::front::mir) fn adt_type_arg_is_pointer_like(
    arg: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    adt_type_arg_is_pointer_like_depth(arg, llbc, 0)
}

/// Option's payload is `types[0]`. A leaked Instantiated argument that
/// is pointer-shaped (a hasher's `fn() -> H` phantom) is not the payload
/// and does not make the Option a null-word niche.
pub(in crate::front::mir) fn option_bare_pointer_payload(
    types: &[serde_json::Value],
    llbc: &Llbc,
) -> bool {
    types.first().is_some_and(|t| {
        adt_type_arg_is_pointer_like(t, llbc)
            && strip_ty_indirections(t, llbc)
                .and_then(adt_node_def_id)
                .is_none()
    })
}

pub(in crate::front::mir) fn adt_type_arg_is_pointer_like_depth(
    arg: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(node) = strip_ty_indirections(arg, llbc) else {
        return false;
    };
    if type_node_is_mut_ref(node, llbc)
        || type_node_is_fn_ptr(node, llbc)
        || type_node_is_thin_box(node, llbc)
        || type_node_shared_ref_pointee(node, llbc).is_some()
        || type_node_raw_ptr_pointee(node, llbc).is_some()
        || owner_root_guard::type_node_is_guard(node, llbc)
        || frame_anchor::type_node_is_anchor(node, llbc)
    {
        return true;
    }
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    if td.item_meta.name_path_str() == "core::ptr::non_null::NonNull" {
        return true;
    }
    if let Some((index, _)) = transparent_nonzst_field(td, llbc)
        && let TypeDeclKind::Struct(fields) = &td.kind
        && let Some(field) = fields.get(index)
        && let Some(inner) = tyref_node(&field.ty, llbc)
    {
        return adt_type_arg_is_pointer_like_depth(inner, llbc, depth + 1);
    }
    false
}

/// Class identity of an ADT node: the crate-stripped `module::Type`
/// (`bookkeeper.py Bookkeeper.getdesc`), plus an instantiation suffix
/// when the head splits. Does not apply the `Deref::Target` rule.
pub(in crate::front::mir) fn adt_node_class_root_identity(
    node: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let adt = node.as_object()?.get("Adt")?.as_object()?;
    let def_id = adt_node_def_id(node)?;
    let has_type_args = type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .is_some_and(|t| !t.is_empty());
    let td = llbc.type_by_id(def_id)?;
    let name = td.item_meta.name_path_str();
    let crate_root = name.split("::").next().unwrap_or(name);
    let is_core = matches!(crate_root, "core" | "std" | "alloc");
    let is_enum = matches!(td.kind, TypeDeclKind::Enum(_));
    if has_type_args {
        // Layout rows stay on the ungeneric template
        // (`derive_program_metadata`). The ClassDef key does not:
        // `objectmodel.specialize` and a class factory (`rstrategies`)
        // mint one class object per monomorph, and `bookkeeper.py`
        // `getuniqueclassdef` never unions attribute annotations across
        // them (`classdesc.py` `generalize_attr`). The suffix is
        // `struct_instantiation_suffix`. The core/std/alloc container
        // family (`Vec<T>`, `Box<T>`) stays lltype (lists, wrappers),
        // never a ClassDef.
        //
        // Split-eligible core enums (`Option<i64>`, `Result<i32, E>`,
        // `ControlFlow<i32, E>`) take the instantiation suffix below so a
        // returned or parameter value annotates as that class
        // (`bookkeeper.py` `getuniqueclassdef(cls)`).
        // `InstanceRepr.rtype_getattr` then reads `__discriminant` off the
        // interned tagged struct (rclass.py); `ok` / `unwrap_or_default` are
        // a match on that tag returning Option or the Ok payload. A
        // pointer-niche Option is the null word, not an enum class, and
        // stays excluded. Result and ControlFlow keep their tag even when a
        // type argument is pointer-like, so the niche exclusion does not
        // apply to them. Leaving ControlFlow classdef-less collapsed every
        // `Continue` onto one template whose `__pos_0` unions `int` with
        // `()` (`classdesc.py` `generalize_attr` / `unaryop.py` `setattr`);
        // `consider_op` then never binds the `?` success payload
        // (`annrpython.py`). The `?` rewrite peels the recast this paint
        // inserts on a call-returned Option / ControlFlow
        // (`result_exc::peel_recast_chain_from`). Result-of-carrier call
        // results skip the classdef recast (`result_narrow_root`).
        if is_core {
            let types = type_decl_ref_generics(adt, llbc)
                .and_then(|g| g.get("types"))
                .and_then(|t| t.as_array());
            let unary = types.is_some_and(|t| t.len() == 1);
            let tagged_result = name.ends_with("::result::Result");
            let tagged_control_flow = name.ends_with("::control_flow::ControlFlow");
            let tagged_option = name.ends_with("::option::Option");
            let split = adt_head_instantiation_suffix(adt, llbc, tombstoned).is_some();
            // A pointer-niche Option is the null word, not an enum class.
            // Gate on the modeled niche (`tyref_is_niche_option`). A
            // transparent pointer handle over a nullable raw pointer still
            // has a Branch tag, so `getattr __discriminant` needs the
            // interned class. Bare pointer/ref *payloads* the niche
            // recognizer leaves as aggregates (scalar `*mut u8`) stay
            // classdef-less. Extra Instantiated args beside that payload
            // (a hasher phantom `fn() -> H`) are not the niche test.
            // Result keeps its tag even when a type argument is pointer-like.
            let modeled_niche = tyref_is_niche_option(&TyRef::Other(node.clone().into()), llbc);
            let bare_pointer_arg = types.is_some_and(|types| {
                if tagged_option {
                    option_bare_pointer_payload(types, llbc)
                } else {
                    types.iter().any(|t| {
                        adt_type_arg_is_pointer_like(t, llbc)
                            && strip_ty_indirections(t, llbc)
                                .and_then(adt_node_def_id)
                                .is_none()
                    })
                }
            });
            // A generic struct in a harvested foreign-body crate is one
            // class per instantiation (`bookkeeper.py` `getuniqueclassdef`).
            // Exclusive `Range` / `RangeInclusive` are named during type
            // harvest so the class does not wait on FunDecl crate-root
            // notes. The container family above stays excluded; Opaque
            // TypeDecls are not `Struct` and do not match. A closure env
            // is not this class (`TypeDeclSrc::Closure`).
            let classed_struct = range_struct_instantiation_suffix(&name, adt, llbc, tombstoned)
                .is_some()
                || range_inclusive_struct_instantiation_suffix(&name, adt, llbc, tombstoned)
                    .is_some();
            let foreign_struct =
                foreign_body_generic_struct_instantiation_suffix(&name, adt, llbc, tombstoned)
                    .is_some();
            let paint_core_enum =
                ((unary || tagged_option) && split && !modeled_niche && !bare_pointer_arg)
                    || (tagged_result && split)
                    || (tagged_control_flow && split);
            if !classed_struct && !foreign_struct && !paint_core_enum {
                return None;
            }
        }
    } else if is_core && is_enum {
        // A core enum with no type arguments is the template, not an
        // instantiation. Painting it recasts a call result onto the
        // shared variant ClassDef whose `__pos_0` is the typevar
        // (`bookkeeper.py` `getuniqueclassdef(cls)`).
        return None;
    }
    let leaf = class_identity_spelling(&name, tombstoned);
    // A reference-payload workspace enum instantiation projects to a
    // per-instantiation base class (`result::Result<Tuple>`) so its variant
    // payloads do not union across instantiations.  The discriminant
    // narrowing reads this base class name back to mint the matching
    // `result::Result<Tuple>::Ok` variant subclass, so the suffix here and the
    // constructor / field-read sites must agree — they share
    // `adt_head_instantiation_suffix`.  Non-enum and primitive-payload
    // heads return `None` and keep the class identity.
    if let Some(suffix) = adt_head_instantiation_suffix(adt, llbc, tombstoned) {
        return Some(majit_ir::descr::with_instantiation_suffix(&leaf, &suffix));
    }
    if let Some(suffix) = struct_instantiation_suffix(&name, adt, llbc, tombstoned) {
        return Some(majit_ir::descr::with_instantiation_suffix(&leaf, &suffix));
    }
    Some(leaf)
}

/// Declaration path of `DICTENTRY` (`get_ll_dict`).
pub(crate) fn entry_family_is_entry_path(name_path: &str) -> bool {
    name_path.ends_with("::rordereddict_entries::Entry")
}

/// Declaration path of `DICTENTRYARRAY` (`get_ll_dict`).
fn entry_family_is_gc_entries_path(name_path: &str) -> bool {
    name_path.ends_with("::rordereddict_entries::GcEntries")
}

/// `DICTENTRY` or `DICTENTRYARRAY` (`get_ll_dict`).
pub(crate) fn entry_family_name_path(name_path: &str) -> bool {
    entry_family_is_entry_path(name_path) || entry_family_is_gc_entries_path(name_path)
}

/// `<…>` of fully substituted type arguments ([`type_arg_is_concrete`]).
/// `get_ll_dict` mints one `DICTENTRYARRAY` per concrete `(DICTKEY, DICTVALUE)`,
/// a Void key or value included. Variant deferrals (`()` / `f32`) stay on
/// [`split_struct_instantiation_suffix`].
fn concrete_type_args_suffix(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let type_args = render_adt_type_args(adt, llbc, 0, tombstoned);
    if type_args.is_empty() || !type_args.iter().all(|arg| type_arg_is_concrete(arg)) {
        return None;
    }
    Some(format!("<{}>", type_args.join(",")))
}

/// `<K,V>` suffix for `rordereddict_entries::Entry`. One extracted body
/// serves every monomorphization; the bare `Entry` class would union `key`.
/// The suffix is [`type_arg_is_concrete`], including Void (`()`).
pub(in crate::front::mir) fn entry_struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if !entry_family_is_entry_path(name_path) {
        return None;
    }
    concrete_type_args_suffix(adt, llbc, tombstoned)
}

/// `<K,V>` suffix for `rordereddict_entries::GcEntries`. The entries array
/// header is `DICTENTRYARRAY` of `get_ll_dict`, one per `(DICTKEY, DICTVALUE)`;
/// the bare class would share one ARRAY across key types, a Void value included.
pub(in crate::front::mir) fn gc_entries_struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if !entry_family_is_gc_entries_path(name_path) {
        return None;
    }
    concrete_type_args_suffix(adt, llbc, tombstoned)
}

/// `<Idx>` suffix for exclusive `core::ops::range::Range`. Named-ADT
/// arguments split (`bookkeeper.py` `getuniqueclassdef`); an unsuffixed
/// `Range` unions `start` across instantiations.
pub(in crate::front::mir) fn range_struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if name_path != "core::ops::range::Range" && !name_path.ends_with("::ops::range::Range") {
        return None;
    }
    split_struct_instantiation_suffix(adt, llbc, tombstoned)
}

/// `<Idx>` suffix for `core::ops::range::RangeInclusive`. Scalar type
/// args (`RangeInclusive<u8>` vs `<i64>`) change field layout and split
/// (`bookkeeper.py` `getuniqueclassdef`). Named during type harvest so
/// the class does not wait on FunDecl crate-root notes.
pub(in crate::front::mir) fn range_inclusive_struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if name_path != "core::ops::range::RangeInclusive"
        && !name_path.ends_with("::ops::range::RangeInclusive")
    {
        return None;
    }
    split_struct_instantiation_suffix(adt, llbc, tombstoned)
}

/// True when this artefact harvested a FunDecl body under `crate_root`.
/// Same admission as [`note_body_crate_root_into`]: not `crate`, not a
/// local alias root, and some FunDecl with an unstructured body starts
/// at that crate (`bookkeeper.py` `Bookkeeper.getdesc`).
pub(in crate::front::mir) fn llbc_harvested_foreign_body_crate_root(
    llbc: &Llbc,
    crate_root: &str,
) -> bool {
    if crate_root == "crate" || crate::local_crates::is_local_crate_root(crate_root) {
        return false;
    }
    llbc.has_body_under_crate_root(crate_root)
}

/// `<T>` suffix for a generic struct in a harvested foreign-body crate.
///
/// The core/std/alloc container family (`Rc`, `Arc`, `Cell`, `OnceLock`)
/// is lltype (`Ptr` / Cell), never a ClassDef. Only a scalar arg that
/// changes its field layout splits it (`Slot<i64>` vs `<f64>`). Every
/// other harvested crate is one class per instantiation:
/// `bookkeeper.py` `getuniqueclassdef` is one ClassDef per class object,
/// and PyPy `_sre` copies matchers onto distinct context classes
/// (`rsre_core.specializectx`). A local-crate struct splits in
/// `local_generic_struct_instantiation_suffix`, not here. Suffixed
/// roots stay unseeded (`struct_root_rows_known`): seeding every
/// suffixed root union-fails `call_once`.
///
/// Harvested crate roots used to live in TLS (`is_foreign_body_crate_root`);
/// they now live on `StructFieldRegistry`, and this site reconstructs
/// the same FunDecl-body set from the artefact (`note_body_crate_root_into`).
///
/// An omitted-default TyRef names the generic template with empty
/// use-site args. When that foreign struct has exactly one Instantiated
/// TypeDecl copy and one collected use-site suffix, the template is that
/// class object (`bookkeeper.py` `getuniqueclassdef`).
pub(in crate::front::mir) fn foreign_body_generic_struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if let Some(suffix) =
        foreign_body_generic_struct_own_instantiation_suffix(name_path, adt, llbc, tombstoned)
    {
        return Some(suffix);
    }
    let crate_root = name_path.split("::").next().unwrap_or(name_path);
    if matches!(crate_root, "core" | "std" | "alloc") {
        return None;
    }
    if !render_adt_type_args(adt, llbc, 0, tombstoned).is_empty() {
        return None;
    }
    unique_foreign_generic_struct_instantiation_suffix(name_path, llbc, tombstoned)
}

/// `<T>` suffix from this ADT node's own type arguments. Does not
/// recover an omitted-default unique Instantiated sibling.
/// [`collect_foreign_generic_struct_instantiations`] uses this so unique
/// fill can call collect without re-entering the OnceLock.
pub(in crate::front::mir) fn foreign_body_generic_struct_own_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let crate_root = name_path.split("::").next().unwrap_or(name_path);
    if !llbc_harvested_foreign_body_crate_root(llbc, crate_root) {
        return None;
    }
    let def_id = type_decl_ref_adt_id(adt)?;
    let td = llbc.type_by_id(def_id)?;
    if !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return None;
    }
    // The core/std/alloc container family (`Rc`, `Arc`, `Cell`,
    // `OnceLock`) is lltype (`Ptr` / Cell), never a ClassDef. Only a
    // scalar arg that changes its field layout splits it
    // (`Slot<i64>` vs `<f64>`). Every other harvested crate is one
    // class per instantiation.
    if matches!(crate_root, "core" | "std" | "alloc") {
        let type_args = render_adt_type_args(adt, llbc, 0, tombstoned);
        if !type_args
            .iter()
            .any(|a| super::super::semantic::type_arg_is_scalar_layout(a))
        {
            return None;
        }
    }
    split_struct_instantiation_suffix(adt, llbc, tombstoned)
}

pub(in crate::front::mir) fn unique_foreign_generic_struct_instantiation_suffix(
    name_path: &str,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    llbc_derived(llbc)
        .unique_foreign_struct_instantiation
        .get_or_init(|| unique_foreign_generic_struct_instantiation_table(llbc, tombstoned))
        .iter()
        .find(|(path, _)| path == name_path)
        .map(|(_, suffix)| suffix.clone())
}

/// Rows keyed by `ItemMeta::name_path` (Instantiated segments stripped)
/// for harvested-foreign generic structs with exactly one suffix.
fn unique_foreign_generic_struct_instantiation_table(
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<(String, String)> {
    let mut rows: Vec<(String, String)> = Vec::new();
    for td in llbc.iter_type_decls() {
        if !matches!(td.kind, TypeDeclKind::Struct(_)) {
            continue;
        }
        let path = td.item_meta.name_path_str();
        let crate_root = path.split("::").next().unwrap_or(path);
        if matches!(crate_root, "core" | "std" | "alloc") {
            continue;
        }
        if !llbc_harvested_foreign_body_crate_root(llbc, crate_root) {
            continue;
        }
        if td.item_meta.instantiation().is_none() {
            continue;
        }
        let mut adt = serde_json::Map::new();
        adt.insert("id".into(), serde_json::json!(td.def_id));
        adt.insert(
            "generics".into(),
            serde_json::json!({
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": []
            }),
        );
        let Some(suffix) = split_struct_instantiation_suffix(&adt, llbc, tombstoned) else {
            continue;
        };
        rows.push((path.to_string(), suffix));
    }
    for inst in super::collect_foreign_generic_struct_instantiations(llbc, tombstoned) {
        let Some(td) = llbc.type_by_id(inst.def_id) else {
            continue;
        };
        let path = td.item_meta.name_path_str();
        let crate_root = path.split("::").next().unwrap_or(path);
        if matches!(crate_root, "core" | "std" | "alloc") {
            continue;
        }
        rows.push((path.to_string(), inst.suffix));
    }
    rows.sort_unstable();
    rows.dedup();
    let mut out = Vec::new();
    let mut i = 0;
    while i < rows.len() {
        let mut j = i + 1;
        while j < rows.len() && rows[j].0 == rows[i].0 {
            j += 1;
        }
        if j == i + 1 {
            out.push(rows[i].clone());
        }
        i = j;
    }
    out
}

/// `<…>` suffix for a struct whose template field type names the split
/// entry family (`DICTENTRY` / `DICTENTRYARRAY`) parametrized by that
/// struct's own type variables.
///
/// `rordereddict.py` `get_ll_dict` builds one `DICT` per concrete
/// `(DICTKEY, DICTVALUE)`, a Void key included, and that struct holds
/// `("entries", Ptr(DICTENTRYARRAY))`. `bookkeeper.py` `getuniqueclassdef`
/// is one class object per such struct. The predicate is those template
/// field types, not the struct's name. The suffix is the rendered
/// arguments when every one is fully substituted
/// ([`type_arg_is_concrete`]), including `()` and `f32`. The variant
/// deferrals in [`type_arg_splits_per_instantiation`] stay on
/// [`split_struct_instantiation_suffix`] and do not apply here.
pub(in crate::front::mir) fn entry_family_holder_struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let _ = name_path;
    let td = llbc.type_by_id(type_decl_ref_adt_id(adt)?)?;
    if !type_decl_holds_entry_family_typevar(td, llbc) {
        return None;
    }
    concrete_type_args_suffix(adt, llbc, tombstoned)
}

/// Template fields name an entry-family holder parametrized by this
/// struct's own type variables (`field_ty_names_entry_family_typevar`).
fn type_decl_holds_entry_family_typevar(td: &TypeDecl, llbc: &Llbc) -> bool {
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return false;
    };
    fields
        .iter()
        .any(|field| field_ty_names_entry_family_typevar(&field.ty, llbc))
}

/// Pointer / `Box` / `NonNull` / by-value field whose pointee ADT is the
/// entry family and whose type arguments mention a type variable, or a
/// struct that itself holds such a field.
///
/// `rordereddict.py` `get_ll_dict` builds one `DICT` per key/value, and
/// that struct holds `Ptr(DICTENTRYARRAY)`. `bookkeeper.py`
/// `getuniqueclassdef` is one class object for that struct, whichever
/// way the translator reaches it. A transparent wrapper's declared field
/// names the inner holder; `derive_program_metadata` flattens those rows
/// onto the wrapper, so this walk follows the same by-value or pointer
/// field. Arrays and slices stay out: `DICTENTRYARRAY` is the array of
/// `DICTENTRY`, not another struct that holds one. A declaration already
/// on this path is not another class (`bookkeeper.py` `getdesc` keys one
/// descriptor per class object).
fn field_ty_names_entry_family_typevar(ty: &TyRef, llbc: &Llbc) -> bool {
    let mut visited = std::collections::HashSet::new();
    field_ty_names_entry_family_holder(ty, llbc, &mut visited)
}

fn field_ty_names_entry_family_holder(
    ty: &TyRef,
    llbc: &Llbc,
    visited: &mut std::collections::HashSet<u64>,
) -> bool {
    let Some(start) = tyref_node(ty, llbc) else {
        return false;
    };
    field_ty_names_entry_family_node(start, llbc, visited, 8)
}

/// Pointer / `Box` hops of [`field_ty_names_entry_family_holder`].
/// `steps` is how many nodes this query may still read. The next hop
/// borrows the denoted node, including after substitution
/// ([`type_node_peel_aliases_subst`]).
fn field_ty_names_entry_family_node(
    node: &serde_json::Value,
    llbc: &Llbc,
    visited: &mut std::collections::HashSet<u64>,
    steps: usize,
) -> bool {
    if steps == 0 {
        return false;
    }
    let Some(stripped) = strip_ty_indirections(node, llbc) else {
        return false;
    };
    let Some(peeled) = type_node_peel_aliases_subst(stripped, llbc) else {
        return false;
    };
    if type_node_is_array_or_slice(&peeled) {
        return false;
    }
    // `one_level_pointer_pointee` peels a thin `Box` only. A `Box`
    // whose pointee has no recorded layout is still `Box<T>`.
    if let Some(pointee) = one_level_pointer_pointee(&peeled, llbc) {
        return field_ty_names_entry_family_node(pointee.as_ref(), llbc, visited, steps - 1);
    }
    if let Some(pointee) = type_node_box_pointee(&peeled, llbc) {
        return field_ty_names_entry_family_node(pointee, llbc, visited, steps - 1);
    }
    adt_node_is_entry_family_holder(&peeled, llbc, visited)
}

/// Entry family parametrized by a type variable, or a struct whose own
/// type arguments are type variables and one of whose fields is that
/// holder (`field_ty_names_entry_family_typevar`).
///
/// `visited` is the TypeDecl ids searched in this query (`bookkeeper.py`
/// `getdesc`). A revisited declaration is not a further holder.
fn adt_node_is_entry_family_holder(
    node: &serde_json::Value,
    llbc: &Llbc,
    visited: &mut std::collections::HashSet<u64>,
) -> bool {
    if adt_node_is_entry_family_of_typevar(node, llbc) {
        return true;
    }
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    let Some(fields) = type_decl_struct_fields(td, llbc) else {
        return false;
    };
    if !adt_node_type_subst(node, llbc)
        .iter()
        .any(|arg| super::json_mentions_typevar(arg, llbc, 0))
    {
        return false;
    }
    if !visited.insert(def_id) {
        return false;
    }
    let holds = fields
        .iter()
        .any(|field| field_ty_names_entry_family_holder(&field.ty, llbc, visited));
    holds
}

fn type_node_is_array_or_slice(node: &serde_json::Value) -> bool {
    let Some(obj) = node.as_object() else {
        return false;
    };
    if obj.contains_key("Array") || obj.contains_key("Slice") {
        return true;
    }
    matches!(
        obj.get("Adt").and_then(type_decl_ref_builtin),
        Some("Array" | "Slice")
    )
}

fn adt_node_is_entry_family_of_typevar(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(def_id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    if !entry_family_name_path(td.item_meta.name_path_str()) {
        return false;
    }
    adt_node_type_subst(node, llbc)
        .iter()
        .any(|arg| super::json_mentions_typevar(arg, llbc, 0))
}

/// `<…>` for a generic struct in a local crate.
///
/// RPython classes are not generic. `objectmodel.specialize` and a
/// class factory (`rstrategies`) mint one class object per monomorph;
/// `bookkeeper.py` `getuniqueclassdef` / `classdesc.py` `ClassDesc`
/// therefore never union attribute annotations across instantiations
/// (`ClassDef.generalize_attr`). A closure env is not that class
/// (`TypeDeclSrc::Closure`). `core` / `std` / `alloc` containers stay
/// lltype. An unsubstituted argument is not an instantiation
/// (`type_arg_splits_per_instantiation`). Suffixed roots are not seeded
/// (`struct_root_rows_known`): seeding every suffixed root union-fails
/// `call_once`.
fn local_generic_struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let crate_root = name_path.split("::").next().unwrap_or(name_path);
    if matches!(crate_root, "core" | "std" | "alloc") {
        return None;
    }
    if !crate::local_crates::is_local_crate_root(crate_root) {
        return None;
    }
    let def_id = type_decl_ref_adt_id(adt)?;
    let td = llbc.type_by_id(def_id)?;
    if type_decl_is_closure_env(td) || !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return None;
    }
    split_struct_instantiation_suffix(adt, llbc, tombstoned)
}

pub(in crate::front::mir) fn struct_instantiation_suffix(
    name_path: &str,
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    // `get_ll_dict` makes one dictionary type per representation;
    // `Bookkeeper.getuniqueclassdef` therefore keeps `<K,V,S>` in the key.
    let rdict = if name_path.ends_with("::rordereddict::RDict") {
        split_struct_instantiation_suffix(adt, llbc, tombstoned)
    } else {
        None
    };
    rdict
        .or_else(|| entry_struct_instantiation_suffix(name_path, adt, llbc, tombstoned))
        .or_else(|| gc_entries_struct_instantiation_suffix(name_path, adt, llbc, tombstoned))
        .or_else(|| range_struct_instantiation_suffix(name_path, adt, llbc, tombstoned))
        .or_else(|| range_inclusive_struct_instantiation_suffix(name_path, adt, llbc, tombstoned))
        .or_else(|| {
            foreign_body_generic_struct_instantiation_suffix(name_path, adt, llbc, tombstoned)
        })
        .or_else(|| {
            entry_family_holder_struct_instantiation_suffix(name_path, adt, llbc, tombstoned)
        })
        .or_else(|| local_generic_struct_instantiation_suffix(name_path, adt, llbc, tombstoned))
}

pub(in crate::front::mir) fn split_struct_instantiation_suffix(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let type_args = render_adt_type_args(adt, llbc, 0, tombstoned);

    if type_args.is_empty()
        || !type_args
            .iter()
            .all(|a| type_arg_splits_per_instantiation(a))
    {
        return None;
    }
    Some(format!("<{}>", type_args.join(",")))
}

/// Class root of a `RawPtr` / `Ref` (one pointer word) whose pointee is
/// a registered GC struct. `None` when `ty_is_raw_address` (declared-Raw
/// / primitive address), the node is a flavor-raw identity pointer
/// (`flavor_raw_pointer_class_root`: residual `raw:<owner>`, Signed
/// getkind, `SomePtr`), the node is not a pointer (a by-value
/// transparent handle keeps its own class), the pointee is a Raw
/// struct (`&mut S` stays `Ref(None)` with `class_root` on the Input),
/// or the pointee is GCREF erasure (`GCREFOpaque`) / has no class root
/// (`*mut u8`). The
/// spelling is the same `adt_node_class_root_with` produces
/// (`"pyobject::PyObject"`), which `Bookkeeper::project_struct_field_type` /
/// `lltype_for_named_ref` resolve to the classdef.
pub(in crate::front::mir) fn registered_gc_ptr_class_root_with(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    if ty_is_raw_address(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
        return None;
    }
    // Identity `*mut T` / `&T` / `Box` / `NonNull` of a harvested
    // `_alloc_flavor_ = raw` ADT stays a front `Ref` so `crosses_raw_ref`
    // does not emit `cast_ptr_to_int`. `ty_is_raw_address` therefore does
    // not cover it (only Arc/Rc of flavor-raw). Residual FUNC.RESULT is
    // `raw:<owner>` (`history.getkind` of a raw `Ptr` is int); it is never
    // an rclass instance.
    if flavor_raw_pointer_class_root(ty, llbc, tombstoned, raw_alloc_flavor_structs).is_some() {
        return None;
    }
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc))?;
    let node_owned = type_node_peel_aliases_subst(node, llbc)?;
    let node = node_owned.as_ref();
    if let Some(root) = raw_ptr_pointee_class_root_with(node, llbc, tombstoned) {
        // `GCREFOpaque` has no class root (`llmemory.GCREF`).
        if crate::annotator::bookkeeper::is_gcref_type_spelling(&root) {
            return None;
        }
        // A RawPtr is a GC instance only when the pointee is in
        // `gc_struct_ids` (`GcType` / first-field ancestor), matching
        // the Ref / Box / NonNull arm below. Any other declared ADT is
        // raw: `llannotation.py` `lltype_to_annotation` of `lltype.Ptr`
        // of a raw struct / Opaque is `lltype.py` `SomePtr`.
        let raw = node.as_object()?.get("RawPtr")?.as_array()?;
        let pointee = strip_ty_wrappers(raw.first()?, llbc)?;
        let Some(sid) = declared_adt_struct_id(pointee, llbc) else {
            return None;
        };
        if !gc_struct_ids.contains(&sid) {
            return None;
        }
        return Some(root);
    }
    let pointee = one_level_pointer_pointee(node, llbc)?;
    let pointee = strip_ty_wrappers(pointee.as_ref(), llbc)?;
    let sid = declared_adt_struct_id(pointee, llbc)?;
    let name = adt_node_def_id(pointee)
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| td.item_meta.name_path_stripped())
        .unwrap_or("");
    if !struct_id_is_declared_gc(gc_struct_ids, sid, name) {
        return None;
    }
    let root = adt_node_class_root_with(pointee, llbc, tombstoned)?;
    if crate::annotator::bookkeeper::is_gcref_type_spelling(&root) {
        return None;
    }
    Some(root)
}

/// True when `ty` is `llmemory.GCREF`: exactly one pointer onto `GCREFOpaque`.
///
/// `llmemory.py` `GCREF = lltype.Ptr(GCREFOpaque)`. A pointer to a GCREF
/// cell (`rffi.CArrayPtr(GCREF)`) is a different type.
pub(in crate::front::mir) fn tyref_is_gcref_spelling(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    // The `GCREF` alias resolves to `RawPtr(GCREFOpaque)` (`one_level_pointer_pointee`).
    let Some(pointee) = one_level_pointer_pointee(node, llbc) else {
        return false;
    };
    let Some(pointee_cow) = type_node_peel_aliases_subst(pointee.as_ref(), llbc) else {
        return false;
    };
    let pointee = pointee_cow.as_ref();
    if one_level_pointer_pointee(pointee, llbc).is_some() {
        return false;
    }
    adt_node_def_id(pointee)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| {
            crate::annotator::bookkeeper::is_gcref_type_spelling(td.item_meta.name_path_str())
        })
}

/// The pointee's monomorphic-ADT class root of an (already
/// wrapper-stripped) `RawPtr` type node, or `None` when the node is
/// not a raw pointer onto a plain ADT.
pub(in crate::front::mir) fn raw_ptr_pointee_class_root(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<String> {
    raw_ptr_pointee_class_root_with(node, llbc, no_tombstoned_leaves())
}

pub(in crate::front::mir) fn raw_ptr_pointee_class_root_with(
    node: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let raw = node.as_object()?.get("RawPtr")?.as_array()?;
    let pointee = strip_ty_wrappers(raw.first()?, llbc)?;
    adt_node_class_root_with(pointee, llbc, tombstoned)
}

/// The projected list or tuple root of a raw pointer onto a Rust container.
///
/// RPython keeps pointers to `GcArray` values typed, including null pointers
/// (`lltype.nullptr(ARRAY)`).  Rust's corresponding owner can be a
/// `*mut Vec<T>` field, which otherwise enters the annotator as a
/// classdef-less pointer and cannot union with the `SomeList` produced when
/// the array is allocated.  A `*const (Vec<T>, Vec<T>)` is the kwargs
/// unerase dest (`KwargsDictStrategy.copy` `unerase` /
/// `lltype.cast_opaque_ptr`): Charon spells the builtin tuple as `(A,B)`,
/// while FieldRead owners and `is_shaped_tuple_name` use `Tuple<A,B>`.
/// Return the same rendered container spelling
/// `Bookkeeper::project_struct_field_type` / `project_shaped_tuple`
/// consume at the cast boundary.
pub(in crate::front::mir) fn raw_ptr_pointee_container_root(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<String> {
    let pointee = node
        .as_object()?
        .get("RawPtr")?
        .as_array()?
        .first()
        .and_then(|node| strip_ty_wrappers(node, llbc))?;
    if let Some(root) = tyref_shaped_tuple_root(&TyRef::Other(pointee.clone().into()), llbc) {
        return Some(root);
    }
    let rendered = charon_type_value_to_ast_string(pointee, llbc, 0);
    (rendered.starts_with("Vec<") || rendered.starts_with("VecDeque<") || rendered.starts_with('['))
        .then_some(rendered)
}

/// Whether `ty` is a raw pointer onto a byte-sized integer literal —
/// `*mut u8` / `*const u8` / the `i8` spellings.  This is the
/// type-erased "opaque memory address" pointer: `llmemory.Address`
/// upstream, the parameter type every heterogeneous-heap-block hook in
/// `pyre_object::gc_hook` declares.  A pointee-typed raw pointer
/// (`*mut PyFrame`, `*mut *mut PyObject`) and a wider primitive array
/// head (`*mut i64`) are all excluded — only the byte pointee carries
/// the "no pointee type at all" contract.
/// `*const u8` / `*mut u8` only. `i8` is a distinct pointee: a byte
/// string's `chars` pointer is unsigned (`rstr.py` `STR`).
pub(in crate::front::mir) fn tyref_is_raw_u8_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_peel_one_raw_ptr_node(ty, llbc)
        .and_then(|pointee| json_ty_scalar_element_spelling(pointee, llbc))
        .as_deref()
        == Some("u8")
}

/// `*const u8` / `*mut u8` after `type T = U` (`TypeDeclKind::Alias`) on
/// the pointer and on the pointee. `rffi.py` `CCHARP`.
pub(in crate::front::mir) fn tyref_is_raw_u8_ptr_through_aliases(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_peel_one_raw_ptr_through_aliases(ty, llbc)
        .and_then(|pointee| json_ty_scalar_element_spelling(pointee, llbc))
        .as_deref()
        == Some("u8")
}

/// Declared integer (`usize`, `i64`, `u8`, …) or one `&` / `&mut` of an
/// integer, after `type T = U`. A raw pointer is not a reference.
pub(in crate::front::mir) fn tyref_is_integer_or_ref_to_integer(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| type_node_peel_aliases(n, llbc)) else {
        return false;
    };
    if node_is_integer_scalar(node, llbc) {
        return true;
    }
    let Some(pointee) = node
        .as_object()
        .and_then(|obj| obj.get("Ref"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))
        .and_then(|p| type_node_peel_aliases(p, llbc))
    else {
        return false;
    };
    node_is_integer_scalar(pointee, llbc)
}

fn node_is_integer_scalar(node: &serde_json::Value, llbc: &Llbc) -> bool {
    strip_ty_indirections(node, llbc)
        .and_then(|n| n.as_object()?.get("Scalar"))
        .and_then(serde_json::Value::as_object)
        .is_some_and(|scalar| scalar.contains_key("Integer"))
}

/// `*mut` / `*const` whose pointee is `c_void` (`rffi.py` `VOIDP`).
/// Charon spells `core::ffi::c_void`; a `std::ffi` / `libc` re-export
/// is the same VOIDP word. A `type T = *mut c_void` dest names the
/// alias Adt (`TypeDeclKind::Alias`); `rffi.cast(rwinreg.HKEY, int)`
/// is still `ann_cast_int_to_ptr` onto that VOIDP word.
pub(in crate::front::mir) fn tyref_is_raw_c_void_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_peel_one_raw_ptr_through_aliases(ty, llbc)
        .is_some_and(|pointee| type_node_is_c_void(pointee, llbc))
}

/// `void **` (`rffi.py` `VOIDPP`): one raw pointer onto [`tyref_is_raw_c_void_ptr`].
pub(in crate::front::mir) fn tyref_is_raw_c_void_pp(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_peel_one_raw_ptr_through_aliases(ty, llbc)
        .is_some_and(|inner| tyref_is_raw_c_void_ptr(&TyRef::Other(inner.clone().into()), llbc))
}

fn type_node_is_c_void(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(node) = type_node_peel_aliases(node, llbc) else {
        return false;
    };
    adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| {
            let path = td.item_meta.name_path_str();
            path == "c_void" || path.ends_with("::c_void")
        })
}

/// The return is a `u8` list, or a `Result` whose `Ok` payload is one.
/// `rffi.py` `charpsize2str` returns the str and raises `MemoryError`;
/// `Result<Vec<u8>, MemoryError>` spells that raise as the `Err` arm, so
/// the value the function produces is still the `Ok` payload.
pub(in crate::front::mir) fn tyref_returns_u8_list(ret_ty: &TyRef, llbc: &Llbc) -> bool {
    let ok = crate::front::result_exc::tyref_result_ok(ret_ty, llbc);
    tyref_is_u8_list(ok.as_ref().unwrap_or(ret_ty), llbc)
}

/// Every raw `*u8` parameter is `CCHARP` (`rffi.py` `CCHARP`).
/// `getkind` of that raw Ptr is int.
pub(in crate::front::mir) fn tyref_raw_u8_ptr_param_is_ccharp(
    param_ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    tyref_is_raw_u8_ptr(param_ty, llbc)
}

/// Int-bank of a raw `*u8` value (`rffi.py` `CCHARP`). Overlay Signed
/// preserves `getkind(CCHARP)` when the producer is also stamped.
pub(in crate::front::mir) fn raw_u8_ccharp_bank(ty: &TyRef, llbc: &Llbc) -> Option<ValueType> {
    tyref_is_raw_u8_ptr(ty, llbc).then_some(ValueType::Unsigned)
}

/// Int-bank of `void *` / `void **` (`rffi.py` `VOIDP` / `VOIDPP`).
pub(in crate::front::mir) fn raw_c_void_ptr_bank(ty: &TyRef, llbc: &Llbc) -> Option<ValueType> {
    (tyref_is_raw_c_void_ptr(ty, llbc) || tyref_is_raw_c_void_pp(ty, llbc))
        .then_some(ValueType::Int)
}

/// Stamp a raw `*u8` cell `CCHARP`. The producing op must be Int-banked.
/// Dest `*mut c_void` / `*mut *mut c_void` is `VOIDP` / `VOIDPP`
/// (`rffi.py`); the walker rebuilds `SomePtr` from that stamp so an
/// `ann_cast_int_to_ptr` arm can union with an extern return.
pub(in crate::front::mir) fn stamp_raw_u8_ccharp(var: &Variable, ty: &TyRef, llbc: &Llbc) {
    if tyref_is_raw_u8_ptr(ty, llbc) {
        stamp_as_ccharp(var);
        return;
    }
    stamp_raw_c_void_ptr(var, ty, llbc);
}

/// Stamp a one-level bool / GCREF cell pointer `CArrayPtr(T)`
/// (`rffi.py` `CArrayPtr`). The producing op is Int-banked
/// (`getkind` of a raw Ptr).
pub(in crate::front::mir) fn stamp_cell_pointer(var: &Variable, ty: &TyRef, llbc: &Llbc) {
    if let Some(llty) = tyref_cell_pointer_lltype(ty, llbc) {
        var.set_concretetype(Some(llty));
    }
}

/// Stamp a raw `void *` / `void **` cell (`rffi.py` `VOIDP` / `VOIDPP`).
pub(in crate::front::mir) fn stamp_raw_c_void_ptr(var: &Variable, ty: &TyRef, llbc: &Llbc) {
    use crate::translator::rtyper::lltypesystem::rffi::{VOIDP, VOIDPP};
    if tyref_is_raw_c_void_pp(ty, llbc) {
        var.set_concretetype(Some((*VOIDPP).clone()));
    } else if tyref_is_raw_c_void_ptr(ty, llbc) {
        var.set_concretetype(Some((*VOIDP).clone()));
    }
}

/// Stamp a function-pointer dest `Ptr(FuncType)` (`lltype.FuncType` /
/// `getfunctionptr` / `FunctionsPBCRepr.lowleveltype` for one row).
/// Prefer the Charon `FnPtr` skip_binder lowered through
/// `tyref_to_value_type` / `valuetype_to_lltype`; fall back to the
/// rendered spelling so `Result<(), E>` is `Void`. A spelled `null_fn`
/// dest is `NoneRepr` Void (`push_null_fn_ptr_with_spelling`); this
/// stamp is the live fn / untyped `ann_nullptr` lltype.
pub(in crate::front::mir) fn stamp_fn_ptr(
    var: &Variable,
    ty: &TyRef,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) {
    if let Some(ft) = func_type_from_fn_ptr_ty(ty, llbc, error_carrier, struct_fields) {
        stamp_func_type(var, ft);
        return;
    }
    let Some(spelling) = tyref_fn_ptr_spelling(ty, llbc) else {
        return;
    };
    stamp_fn_ptr_spelling(var, &spelling, error_carrier);
}

/// [`stamp_fn_ptr`] from an already-rendered `fn(inputs) -> output`
/// spelling (`tyref_fn_ptr_spelling`).
pub(crate) fn stamp_fn_ptr_spelling(
    var: &Variable,
    spelling: &str,
    error_carrier: crate::ErrorCarrierSpec<'_>,
) {
    use crate::annotator::bookkeeper::{
        exception_carrier_keys_from_spec, exception_carrier_type_spelling_keys,
        func_type_from_fn_spelling,
    };
    let (carrier, handle) = exception_carrier_keys_from_spec(error_carrier);
    let is_carrier =
        |e: &str| exception_carrier_type_spelling_keys(e, carrier.as_deref(), handle.as_deref());
    // Spelling has no TypeDecl, so it cannot see an exception sum. The
    // Charon `FnPtr` path (`func_type_from_fn_ptr_ty`) peels those.
    let Some(ft) = func_type_from_fn_spelling(spelling, &is_carrier, &|_| false) else {
        return;
    };
    stamp_func_type(var, ft);
}

fn stamp_func_type(var: &Variable, ft: crate::translator::rtyper::lltypesystem::lltype::FuncType) {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};
    var.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Func(ft),
    }))));
}

/// `FuncType` of a Charon `FnPtr`, including `type T = fn(...)` aliases
/// and `Option<fn>`. Args and result come from the skip_binder types
/// lowered by `tyref_to_value_type` / `valuetype_to_lltype`. `GCREF`
/// stays `GCREF`; a GC instance pointer is `rclass.OBJECTPTR`.
pub(in crate::front::mir) fn func_type_from_fn_ptr_ty(
    ty: &TyRef,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::FuncType> {
    use crate::translator::rtyper::lltypesystem::lltype::{FuncType, LowLevelType};
    let owned = crate::front::result_exc::tyref_option_payload(ty, llbc);
    let ty = owned.as_ref().unwrap_or(ty);
    let node = tyref_node(ty, llbc)?;
    let peeled = type_node_peel_aliases_subst(node, llbc)?;
    let peeled = peeled.as_ref();
    // Only a Charon `FnPtr` (or an alias of one) is a function pointer.
    // A `RawPtr` / `Scalar` object has no `skip_binder`/`inputs`/`output`,
    // and treating it as one would stamp `Ptr(FuncType { args: [], result:
    // Void })` over a CCHARP dest (`stamp_raw_u8_ccharp`).
    let fnptr = peeled.as_object()?.get("FnPtr")?;
    let sig = fnptr.get("skip_binder").unwrap_or(fnptr).as_object()?;
    let args = match sig.get("inputs").and_then(serde_json::Value::as_array) {
        Some(items) => items
            .iter()
            .map(|n| fn_ptr_ty_node_to_lltype(n, llbc, error_carrier, struct_fields))
            .collect(),
        None => Vec::new(),
    };
    let result = match sig.get("output") {
        Some(n) => fn_ptr_ty_node_to_lltype(n, llbc, error_carrier, struct_fields),
        None => LowLevelType::Void,
    };
    Some(FuncType { args, result })
}

fn fn_ptr_ty_node_to_lltype(
    node: &serde_json::Value,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    let ty = serde_json::from_value::<TyRef>(node.clone())
        .unwrap_or_else(|_| TyRef::Other(node.clone().into()));
    fn_ptr_tyref_to_lltype(&ty, llbc, error_carrier, struct_fields)
}

/// A one-level pointer onto the rstr `STR` layout. `rstr.STRPTR`, not
/// `GCREF` / `OBJECTPTR`. Identity is the pointee declaration path
/// (`node_is_string_value` / `is_rstr_str_layout_declaration`): intern
/// spelling (`tyref_to_ast_string` / `charon_adt_to_ast_string`) uses
/// the TypeDecl leaf, so `*const other::Utf8Str` would look like
/// `*const Utf8Str` and `is_raw_ptr_to_str_family_spelling` would match.
/// `class_identity_spelling` strips the crate the same way. Wrap's
/// `*const BytesBlock` / `*const Utf8Str` stay STRPTR because those
/// TypeDecls *are* the layout.
fn fn_ptr_raw_ptr_lowers_as_strptr(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(pointee) = one_level_pointer_pointee(node, llbc) else {
        return false;
    };
    let pointee_cow = type_node_peel_aliases_subst(pointee.as_ref(), llbc);
    let pointee = pointee_cow.as_deref().unwrap_or(pointee.as_ref());
    node_is_string_value(pointee, llbc)
}

pub(in crate::front::mir) fn fn_ptr_tyref_to_lltype(
    ty: &TyRef,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::cutover::valuetype_to_lltype;
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
    use crate::translator::rtyper::rclass::OBJECTPTR;
    // `getfunctionptr` builds `FuncType` from `graph.getreturnvar().concretetype`,
    // the return after the exception transform. A carrier `Result` and an
    // exception-sum `Result` both return the Ok payload. Any other `Result`
    // stays the ADT (`OBJECTPTR` for a class pointer).
    if crate::front::result_exc::tyref_lowers_as_result_exc(ty, llbc, error_carrier)
        && let Some(ok) = crate::front::result_exc::tyref_result_ok(ty, llbc)
    {
        return fn_ptr_tyref_to_lltype(&ok, llbc, error_carrier, struct_fields);
    }
    if is_unit_type(ty, llbc) {
        return LowLevelType::Void;
    }
    // rstr.py `STRPTR = Ptr(STR)` before `llmemory.GCREF` and
    // `rclass.OBJECTPTR`. The STR layout is a named GcStruct (`Utf8Str`
    // / `BytesBlock`) that implements GcType, so the GCREF and classed
    // arms would otherwise steal wrap's `*const BytesBlock`. Same order
    // as `field_row_lltype`. Intern already keeps this spelling off the
    // classed path (`raw_ptr_pointee_is_non_adt_spelling`).
    if fn_ptr_raw_ptr_lowers_as_strptr(ty, llbc) {
        return crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone();
    }
    if tyref_is_gcref_spelling(ty, llbc) {
        return GCREF.clone();
    }
    // Bare `GCREFOpaque` is `GCREF`'s TO (`llmemory.py` `GCREF =
    // Ptr(GCREFOpaque)`). `tyref_is_gcref_spelling` needs the pointer
    // form; a skip_binder result spelled as the opaque ADT or as
    // `majit_ir::GcRef` is still `GCREF`, not a class instance
    // (`SomePtr.call` result).
    if let Some(node_cow) = tyref_node(ty, llbc).and_then(|n| type_node_peel_aliases_subst(n, llbc))
        && one_level_pointer_pointee(node_cow.as_ref(), llbc).is_none()
        && fn_ptr_pointee_is_gcref(node_cow.as_ref(), llbc)
    {
        return GCREF.clone();
    }
    // A one-level pointer to `bool` or to the GCREF word is
    // `rffi.CArrayPtr(T)` (`rffi.py` `CArrayPtr`). Same classifier as
    // the producer (`tyref_cell_pointer_lltype`).
    if let Some(t) = tyref_cell_pointer_lltype(ty, llbc) {
        return t;
    }
    // A one-level pointer to a named class is `rclass.OBJECTPTR`
    // (`lltype.py` `Ptr(OBJECT)`), including a declared-GC pointee.
    // `field_row_lltype` stores that declared-GC pointer as
    // `llmemory.GCREF`; FUNC.ARGS does not. The call site writes
    // `cast_instance_to_base_ptr` (`annlowlevel.py`) before
    // `SomePtr.call`. `tyref_to_value_type` paints an unharvested
    // fieldless struct as Int (`ty_is_raw_address`); FUNC.ARGS still
    // need the instance pointer so `SomePtr.call` matches.
    // A borrow of a one-integer tuple struct is that integer
    // (`rint.py` `IntegerRepr`); FUNC.ARGS is the word, not OBJECTPTR.
    if !tyref_is_borrowed_integer_newtype(ty, llbc)
        && let Some(node) = tyref_node(ty, llbc)
        && let Some(pointee) = one_level_pointer_pointee(node, llbc)
    {
        let pointee_cow = type_node_peel_aliases_subst(pointee.as_ref(), llbc);
        let pointee = pointee_cow.as_deref().unwrap_or(pointee.as_ref());
        if let Some(root) = adt_node_class_root_with(pointee, llbc, no_tombstoned_leaves()) {
            if !crate::annotator::bookkeeper::is_gcref_type_spelling(&root) {
                return OBJECTPTR.clone();
            }
        }
    }
    let inputs = value_type_inputs(llbc);
    valuetype_to_lltype(&tyref_to_value_type_with(
        ty,
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    ))
    .unwrap_or_else(|| OBJECTPTR.clone())
}

/// One-level pointer or reference to `bool` or to the GCREF word
/// (`rffi.py` `CArrayPtr`). Shared by fn-pointer formals
/// (`fn_ptr_tyref_to_lltype`) and the producer (parameter typing,
/// `Rvalue::Ref` / `Rvalue::RawPtr` of a cell). The GCREF word itself
/// (`tyref_is_gcref_spelling`) is not a cell pointer.
pub(in crate::front::mir) fn tyref_cell_pointer_lltype(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
    use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;
    if tyref_is_gcref_spelling(ty, llbc) {
        return None;
    }
    let node = tyref_node(ty, llbc).and_then(|n| type_node_peel_aliases(n, llbc))?;
    let obj = node.as_object()?;
    // `&mut bool` and raw `*bool` / `*GCREF` only (`rffi.py` `CArrayPtr`).
    // A shared `&bool` is the scalar (`lltype.Ptr` has no primitive
    // pointee) and `&mut GCREF` is the managed `MutRef` cell.
    let (pointee, is_ref) = if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array)
    {
        if arr.get(2).and_then(serde_json::Value::as_str) != Some("Mut") {
            return None;
        }
        (arr.get(1)?, true)
    } else if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
        (arr.first()?, false)
    } else {
        return None;
    };
    let pointee = type_node_peel_aliases(pointee, llbc).unwrap_or(pointee);
    if fn_ptr_pointee_is_gcref(pointee, llbc) {
        return (!is_ref).then(|| CArrayPtr(GCREF.clone()));
    }
    if pointee
        .as_object()
        .and_then(|o| o.get("Scalar"))
        .and_then(scalar_value_type)
        == Some(crate::model::ValueType::Bool)
    {
        return Some(CArrayPtr(LowLevelType::Bool));
    }
    None
}

/// Canonical `class_root` of [`tyref_cell_pointer_lltype`]: `"*mut bool"`
/// or `"*mut GCREF"`, the spellings `fn_ptr_cell_pointer_lltype`
/// recognizes. `tyref_to_ast_string` strips `Ref`.
pub(in crate::front::mir) fn tyref_cell_pointer_class_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;
    let ptr = tyref_cell_pointer_lltype(ty, llbc)?;
    if ptr == CArrayPtr(LowLevelType::Bool) {
        Some("*mut bool".to_string())
    } else {
        Some("*mut GCREF".to_string())
    }
}

/// Pointee of a one-level pointer that is the GCREF word: `*mut GCREFOpaque`,
/// the `GCREF` alias (`Ptr(GCREFOpaque)`), or `majit_ir::GcRef`.
fn fn_ptr_pointee_is_gcref(pointee: &serde_json::Value, llbc: &Llbc) -> bool {
    if tyref_is_gcref_spelling(&TyRef::Other(pointee.clone().into()), llbc) {
        return true;
    }
    let Some(td) = adt_node_def_id(pointee).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    let path = td.item_meta.name_path();
    if crate::annotator::bookkeeper::is_gcref_type_spelling(&path) {
        return true;
    }
    majit_ir::descr::class_root_leaf(&path) == "GcRef"
}

/// Clone a Charon `Ref` / `RawPtr` node with `pointee` in the inner slot.
fn retarget_pointer_wrapper(
    wrapper: &serde_json::Value,
    pointee: serde_json::Value,
) -> serde_json::Value {
    let mut obj = wrapper.clone();
    let Some(map) = obj.as_object_mut() else {
        return obj;
    };
    if let Some(r) = map.get_mut("Ref") {
        if let Some(arr) = r.as_array_mut() {
            if arr.len() > 1 {
                arr[1] = pointee;
            }
        } else if let Some(inner) = r.as_object_mut() {
            inner.insert("ty".to_string(), pointee);
        }
    } else if let Some(arr) = map.get_mut("RawPtr").and_then(|v| v.as_array_mut())
        && !arr.is_empty()
    {
        arr[0] = pointee;
    }
    obj
}

/// Bound TypeVar at `ty` replaced by `container`'s `Adt.generics.types`
/// (`substitute_field_type`). A `Result<T,E>::Ok.0` decl is `T`; the
/// use-site container carries `*mut u8`. `PtrRepr.rtype_getattr` keeps
/// the field's declared pointer wrappers; only the type variable is
/// replaced (`&T` with `T = i64` stays `&i64`).
pub(in crate::front::mir) fn tyref_subst_bound_typevar(
    ty: &TyRef,
    container: &TyRef,
    llbc: &Llbc,
) -> TyRef {
    let Some(mut cur) = tyref_node(ty, llbc) else {
        return clone_tyref(ty);
    };
    let mut wrappers: Vec<serde_json::Value> = Vec::new();
    for _ in 0..24 {
        let Some(peeled) = strip_ty_indirections(cur, llbc) else {
            return clone_tyref(ty);
        };
        cur = peeled;
        let Some(obj) = cur.as_object() else {
            return clone_tyref(ty);
        };
        if let Some(r) = obj.get("Ref") {
            wrappers.push(cur.clone());
            let (inner, _) = ref_inner_and_kind(r);
            let Some(inner) = inner else {
                return clone_tyref(ty);
            };
            cur = inner;
            continue;
        }
        if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
            wrappers.push(cur.clone());
            let Some(inner) = arr.first() else {
                return clone_tyref(ty);
            };
            cur = inner;
            continue;
        }
        break;
    }
    let Some(idx) = typevar_bound_index(cur) else {
        return clone_tyref(ty);
    };
    let Some(arg) = tyref_adt_generics_type_arg(container, idx as usize, llbc) else {
        return clone_tyref(ty);
    };
    if wrappers.is_empty() {
        return arg;
    }
    let Some(mut node) = tyref_node(&arg, llbc).cloned() else {
        return clone_tyref(ty);
    };
    for wrapper in wrappers.iter().rev() {
        node = retarget_pointer_wrapper(wrapper, node);
    }
    TyRef::Other(node.into())
}

/// One `Adt.generics.types[index]` from `container`, peeling `Ref`.
pub(in crate::front::mir) fn tyref_adt_generics_type_arg(
    container: &TyRef,
    index: usize,
    llbc: &Llbc,
) -> Option<TyRef> {
    let adt = tyref_node(container, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))?
        .as_object()?
        .get("Adt")?
        .as_object()?;
    let node = type_decl_ref_generics(adt, llbc)?
        .as_object()?
        .get("types")?
        .as_array()?
        .get(index)?;
    serde_json::from_value(node.clone()).ok()
}

/// A `u8` scalar (the host `&[u8]` pair item), including behind the
/// usual type wrappers. Distinct from `i8` (`rstr.py` `STR` chars are
/// unsigned).
pub(in crate::front::mir) fn tyref_is_u8_scalar(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_indirections(n, llbc))
        .and_then(|n| json_ty_scalar_element_spelling(n, llbc))
        .as_deref()
        == Some("u8")
}

/// Shared immutable `&[u8]` / `*const [u8]` (Charon `Ref`/`RawPtr` of
/// `Slice<u8>`). This TyRef is a fat window, not `rstr.py` `STR`.
/// `&mut [u8]` / `*mut [u8]` stay a list of unsigned for the helper
/// ABI; a body-local of that type may still carry a length shadow
/// ([`tyref_is_mut_u8_slice`]).
pub(in crate::front::mir) fn tyref_is_shared_u8_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    match tyref_u8_slice_ref_kind(ty, llbc) {
        Some(kind) if kind != "Mut" => true,
        _ => false,
    }
}

/// `&mut [u8]` / `*mut [u8]` (Charon `Ref`/`RawPtr` Mut of `Slice<u8>`).
/// Parameters keep the one-word helper ABI; a body local is the
/// `{ptr, len}` view `rlist.py` `ll_listsetslice` / `ll_arraycopy`
/// copies into.
pub(in crate::front::mir) fn tyref_is_mut_u8_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_u8_slice_ref_kind(ty, llbc) == Some("Mut")
}

fn tyref_u8_slice_ref_kind<'a>(ty: &'a TyRef, llbc: &'a Llbc) -> Option<&'a str> {
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let (pointee, kind) = match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => {
            let arr = reference.as_array()?;
            let pointee = arr.get(1)?;
            let kind = arr.get(2).and_then(serde_json::Value::as_str)?;
            (pointee, kind)
        }
        (None, Some(raw)) => {
            let arr = raw.as_array()?;
            let pointee = arr.first()?;
            let kind = arr.get(1).and_then(serde_json::Value::as_str)?;
            (pointee, kind)
        }
        (None, None) => return None,
    };
    let pointee = strip_ty_indirections(pointee, llbc)?;
    let item = pointee
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())?;
    (json_ty_scalar_element_spelling(item, llbc).as_deref() == Some("u8")).then_some(kind)
}

/// Bare unsized `[u8]` / Charon `Slice<u8>` (no `Ref`/`RawPtr` wrapper).
/// Charon spells `Option<&[u8]>` as `Option<[u8]>`; the payload is the
/// fat shared slice's referent, not already-STR. A window is the
/// `Ref`/`RawPtr` wrapper (`tyref_is_shared_u8_slice`).
pub(in crate::front::mir) fn tyref_is_bare_u8_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    if node.get("Ref").is_some() || node.get("RawPtr").is_some() {
        return false;
    }
    let Some(item) = node
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    else {
        return false;
    };
    json_ty_scalar_element_spelling(item, llbc).as_deref() == Some("u8")
}

/// Charon's `Option<[PyObject]>` spelling of `Option<&[PyObjectRef]>`:
/// a bare slice of object pointers, one GcArray word.
pub(in crate::front::mir) fn tyref_is_bare_object_pointer_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    if node.get("Ref").is_some() || node.get("RawPtr").is_some() {
        return false;
    }
    let Some(item) = node
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|item| strip_ty_indirections(item, llbc))
    else {
        return false;
    };
    json_ty_is_objectptr(item, llbc)
        || object_pointer_item_spelling(&charon_type_value_to_ast_string(item, llbc, 0))
}

/// `Option<&[u8]>` / Charon `Option<[u8]>`: a nullable fat window.
pub(in crate::front::mir) fn tyref_is_option_of_shared_u8_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc).is_some_and(|payload| {
        tyref_is_shared_u8_slice(&payload, llbc) || tyref_is_bare_u8_slice(&payload, llbc)
    })
}

/// `Option<&[PyObjectRef]>` / Charon `Option<[PyObject]>`: one nullable
/// object GcArray (`rlist.py` `FixedSizeListRepr` / `ll_fixed_items`).
pub(in crate::front::mir) fn tyref_is_option_of_object_pointer_slice(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc).is_some_and(|payload| {
        tyref_is_object_pointer_gcarray_slice(&payload, llbc)
            || tyref_is_bare_object_pointer_slice(&payload, llbc)
    })
}

/// `Option` of an rstr `STR` value: a nullable `SomeString`.
///
/// `P` is a value the classifier paints `ValueType::Str`
/// ([`tyref_is_string_value`] / [`tyref_is_cow_str`]): the builtin
/// `str`, `Utf8Str` / `BytesBlock`, a shared `&str` / `&Wtf8` /
/// `&Wtf8Buf`, a by-value `Wtf8Buf` / `Utf8Str`, or
/// `Cow<str-family>` (`unicodehelper.py str_decode_utf8` returns a
/// plain str; `rstr.py` has one string type). `&[u8]` is the
/// [`tyref_is_u8_window`] window, painted `Int`. A rust-heap
/// `String` (`{cap, ptr, len}`) is not this family, so
/// `Option<String>` / `Option<&String>` / `Option<*mut String>`
/// stay out. `Option<Cow<[u8]>>` stays the Cow ADT. `Option<Vec<u8>>`
/// is a list.
/// The `Some` word of the admitted set is the string itself
/// (`tyref_is_niche_option`); painting the Option as the payload-enum
/// class makes a `Some` arm that aliases the base (`__pos_0`) join
/// `Instance(Option) ∪ String`. `is_some` / `is not None` is then
/// `rnone.py` `rtype_is_None` → `ptr_nonzero` / `ptr_iszero`, not a
/// `__discriminant` getattr.
pub(in crate::front::mir) fn tyref_is_option_of_string_value(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc).is_some_and(|payload| {
        tyref_is_string_value(&payload, llbc) || tyref_is_cow_str(&payload, llbc)
    })
}

/// Class root of a pointer-niche `Option<&RawStruct>` whose pointee is a
/// storage-raw struct (`payload_storage_raw_pointee_is_struct` /
/// `raw_struct_ptr_lltype`: `declared_raw_adt_node` + `TypeDeclKind::Struct`
/// plus a known layout). `Input.class_root` of that Option seeds `SomePtr`
/// (`raw_struct_ptr_annotation`). A generic TypeDecl without a layout,
/// an Enum pointee, a flavor-raw class, a GC struct, or a guard is `None`.
pub(in crate::front::mir) fn niche_option_storage_raw_struct_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let peeled = tyref_shared_borrow_option_pointee(ty, llbc);
    let option_ty = peeled.as_ref().unwrap_or(ty);
    if option_nonzero_word_kind(option_ty, llbc).is_some() {
        return None;
    }
    if !tyref_is_niche_option(option_ty, llbc) {
        return None;
    }
    let payload = crate::front::result_exc::tyref_option_payload(option_ty, llbc)?;
    if owner_root_guard::tyref_is_option_of_guard(option_ty, llbc)
        || owner_root_guard::tyref_is_guard(&payload, llbc)
        || frame_anchor::tyref_is_option_of_anchor(option_ty, llbc)
        || frame_anchor::tyref_is_anchor(&payload, llbc)
        || rbigint_gc_root::tyref_is_option_of_root(option_ty, llbc)
        || rbigint_gc_root::tyref_is_root(&payload, llbc)
    {
        return None;
    }
    let payload_node = tyref_node(&payload, llbc)?;
    let pointee_cow = one_level_pointer_pointee(payload_node, llbc)?;
    let pointee = strip_ty_indirections(pointee_cow.as_ref(), llbc).unwrap_or(pointee_cow.as_ref());
    if owner_root_guard::type_node_is_guard(pointee, llbc)
        || frame_anchor::type_node_is_anchor(pointee, llbc)
        || rbigint_gc_root::type_node_is_root(pointee, llbc)
    {
        return None;
    }
    let inputs = value_type_inputs(llbc);
    let adt = declared_raw_adt_node(
        pointee,
        llbc,
        &inputs.gc_struct_ids,
        no_immutable_fields(),
        &inputs.raw_alloc_flavor_structs,
    )?;
    let id = adt_node_def_id(adt)?;
    let decl = llbc.type_by_id(id)?;
    if !matches!(decl.kind, TypeDeclKind::Struct(_)) || decl.layout.is_none() {
        return None;
    }
    // `raw_address_owner_root` also requires a sized borrow. A recorded
    // layout still names the owner when that peel misses
    // (`adt_node_class_root_with`).
    raw_address_owner_root(
        &payload,
        llbc,
        tombstoned,
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
    )
    .or_else(|| adt_node_class_root_with(adt, llbc, tombstoned))
}

/// Paint of a niche `Option<P>` whose payload is a rust-heap `String`,
/// an os-path (`PathBuf` / `OsString`), a nullable list, or a
/// storage-raw struct borrow.
///
/// The niche is one pointer word: `Some` is the payload, `None` is null.
/// `annotator/model.py` `SomeInstance(can_be_None=True)` / `SomePtr`
/// nullable uses the payload's paint, so this Option intern's as that
/// `Ref` made nullable rather than as the `Option<String>` enum class.
/// `PathBuf` is the same `Ref` paint as rust-heap `String` so
/// `ll_strconcat` does not consume a three-word header; intern of the
/// class root is still `s_Str0` (`rpath.py` `_posix_rnormpath`).
/// A storage-raw struct borrow is the int-bank `SomePtr` (`history.py`
/// `getkind` of `Ptr(TO)` when `TO._gckind == raw`).
pub(in crate::front::mir) fn tyref_niche_option_payload_paint(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<ValueType> {
    if !tyref_is_niche_option(ty, llbc) {
        return None;
    }
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc)?;
    if tyref_is_rust_heap_string(&payload, llbc) || tyref_is_os_path_family(&payload, llbc) {
        return Some(ValueType::Ref(tyref_class_root_with(
            &payload, llbc, tombstoned,
        )));
    }
    // Shared object-pointer slice: the Option *is* the nullable list.
    if let Some(root) = object_pointer_gcarray_list_root(&payload, llbc) {
        return Some(ValueType::Ref(Some(root)));
    }
    // `Option<Vec<T>>` / `Option<VecDeque<T>>` of multi-word items is the
    // nullable list (`rlist.py`). `None` is `convert_const(None)` on that
    // `ListRepr` (`option_niche_null_cast`). A `Vec` of one-word items
    // is not this niche (`tyref_is_niche_option` keeps the tag).
    // `&mut [T]` / `*mut [u8]` is that same list (`tyref_is_u8_list`);
    // shared `&[u8]` is a window (`tyref_is_u8_window`) and stays out.
    let rendered = tyref_to_ast_string(&payload, llbc);
    if tyref_is_u8_list(&payload, llbc)
        || rendered.starts_with("Vec<")
        || rendered.starts_with("VecDeque<")
    {
        return Some(ValueType::Ref(Some(rendered)));
    }
    if let Some(node) = tyref_node(&payload, llbc)
        && type_node_is_mut_ref(node, llbc)
        && (rendered.starts_with('[') || rendered.starts_with("Slice<"))
    {
        return Some(ValueType::Ref(Some(rendered)));
    }
    // Pointer-niche `Option<&RawStruct>` is the nullable `Ptr(Struct)`
    // (`raw_struct_ptr_annotation` / `Bookkeeper::raw_struct_ptr_from_layout`).
    // Painting it `Ref` left the overlay a classdef-less GCREF; Discriminant
    // recast GC→raw is refused (`pairtype(GCRefRepr, Repr).convert_from_to`
    // / `rgcref.py`) and identity-folds, so `is_` mixed `ri`. The overlay
    // is the int-bank SomePtr; `Input.class_root` still names the pointee
    // so `derive_subject_inputcells` seeds that `SomePtr`.
    // `Option<OwnerRootGuard>` stays the nullable GCREF word
    // (`owner_root_guard.rs`). `Option<FrameAnchor>` is the same
    // nullable frame word (`frame_anchor.rs`). A borrow of a raw enum
    // is Int (`ty_is_raw_address`) and never reaches this paint.
    if owner_root_guard::tyref_is_option_of_guard(ty, llbc)
        || owner_root_guard::tyref_is_guard(&payload, llbc)
        || frame_anchor::tyref_is_option_of_anchor(ty, llbc)
        || frame_anchor::tyref_is_anchor(&payload, llbc)
        || rbigint_gc_root::tyref_is_option_of_root(ty, llbc)
        || rbigint_gc_root::tyref_is_root(&payload, llbc)
    {
        return None;
    }
    // `Option<*mut c_void>` / `Option<*const c_void>` is the nullable
    // `rffi.VOIDP` word. `history.py` `getkind` of a raw `Ptr` is `'int'`.
    if tyref_is_raw_c_void_ptr(&payload, llbc) {
        return Some(ValueType::Int);
    }
    if niche_option_storage_raw_struct_root(ty, llbc, tombstoned).is_some() {
        return Some(ValueType::Int);
    }
    None
}

/// Pointee class of a pointer-niche `Option<&T>` / `Option<&mut T>` /
/// `Option<GCREF>`.
///
/// Dest intern's that class (`Lowering::option_payload_instance_class_root`);
/// a harvested `raw_word_owner` then stays `SomePtr`
/// (`Bookkeeper::by_value_payload_annotation`). `Option<*mut T>` of a
/// classed T keeps today's payload-class CAST
/// (`option_residual_narrow_root`). `Option<GCREF>` payload is
/// `RawPtr(GCREFOpaque)`, not `Ref`: `llmemory.py` `GCREF` is that word
/// (`lltype.py` `ann_cast_int_to_ptr` / `rbuiltin.py`
/// `rtype_cast_int_to_ptr`). A remaining pointer after one `Ref`
/// (`Option<&*mut T>`) is a slot address (`rdict.py` `ll_get`), not
/// class `T`.
fn niche_option_pointee_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc)?;
    if tyref_is_gcref_spelling(&payload, llbc) {
        return Some(niche_option_payload_inner_spelling(&payload, llbc));
    }
    let payload_cow =
        tyref_node(&payload, llbc).and_then(|n| type_node_peel_aliases_subst(n, llbc))?;
    let payload_node = payload_cow.as_ref();
    if option_payload_remaining_pointer(payload_node, llbc) {
        return None;
    }
    // `SomeInstance.noneify` keeps the pointee ClassDef when the nullable
    // word is an owning `Box<T>` rather than a borrow.
    if type_node_is_thin_box(payload_node, llbc) {
        let pointee = type_node_box_pointee(payload_node, llbc)?;
        let pointee = strip_ty_wrappers(pointee, llbc)?;
        return adt_node_class_root_with(pointee, llbc, tombstoned);
    }
    let pointee = payload_node.as_object()?.get("Ref")?.as_array()?.get(1)?;
    let pointee = strip_ty_indirections(pointee, llbc).unwrap_or(pointee);
    adt_node_class_root_with(pointee, llbc, tombstoned)
}

/// `true` when Charon's resolved layout for `ty` is a two-variant
/// enum stored in one pointer word with no `Branch` tag.
///
/// That is the physical encoding of a pointer niche: `None` is the
/// null word and `Some(p)` is `p`.  A `Branch` discriminator is a
/// tagged enum and stays an aggregate `__discriminant` read.  Generic
/// declarations (including `core::option::Option`) emit no layout;
/// those return `false` here and the payload-shape walk decides.
pub(in crate::front::mir) fn tyref_enum_layout_is_pointer_niche(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(def_id) = tyref_adt_def_id_of(ty, llbc) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return false;
    };
    if variants.len() != 2 {
        return false;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    let Some(layout) = harvest_layout_for_target(td, llbc, &target) else {
        return false;
    };
    !layout.has_branch_discriminant() && matches!(layout.size, Some(4 | 8))
}

/// Whether `td` is a sized pointee of a shared reference: its last field
/// is sized (an empty struct or union is sized; every enum variant's last
/// field is sized). Recurses through named ADTs so a DST newtype whose
/// last field is a Slice or `str` declines. A TypeVar last field is sized
/// (the default `T: Sized` bound). Depth greater than 8 declines.
pub(in crate::front::mir) fn type_decl_is_sized_pointee(
    td: &TypeDecl,
    llbc: &Llbc,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    match &td.kind {
        TypeDeclKind::Struct(fields) | TypeDeclKind::Union(fields) => {
            last_field_is_sized_pointee(fields, llbc, depth)
        }
        TypeDeclKind::Enum(variants) => variants
            .iter()
            .all(|v| last_field_is_sized_pointee(&v.fields, llbc, depth)),
        TypeDeclKind::Alias(body) => {
            let aliased = body.get("aliased_ty").unwrap_or(body);
            type_node_is_sized_pointee(aliased, llbc, depth)
        }
        TypeDeclKind::Opaque | TypeDeclKind::Unknown => false,
    }
}

pub(in crate::front::mir) fn last_field_is_sized_pointee(
    fields: &[FieldDecl],
    llbc: &Llbc,
    depth: usize,
) -> bool {
    match fields.last() {
        None => true,
        Some(f) => tyref_is_sized_pointee(&f.ty, llbc, depth),
    }
}

pub(in crate::front::mir) fn tyref_is_sized_pointee(ty: &TyRef, llbc: &Llbc, depth: usize) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    type_node_is_sized_pointee(node, llbc, depth)
}

pub(in crate::front::mir) fn type_node_is_sized_pointee(
    node: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(obj) = strip_ty_indirections(node, llbc).and_then(serde_json::Value::as_object) else {
        return false;
    };
    if obj.contains_key("TypeVar") {
        return true;
    }
    if obj.contains_key("Scalar")
        || obj.contains_key("Array")
        || obj.contains_key("Ref")
        || obj.contains_key("RawPtr")
        || obj.contains_key("FnPtr")
    {
        return true;
    }
    if obj.contains_key("Slice") {
        return false;
    }
    let Some(adt) = obj.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    match adt.get("builtin").and_then(serde_json::Value::as_str) {
        Some("Str") => false,
        Some("Box") => true,
        Some("Tuple") => {
            let last = adt
                .get("generics")
                .and_then(|g| g.get("types"))
                .and_then(|t| t.as_array())
                .and_then(|t| t.last());
            match last {
                None => true,
                Some(last) => type_node_is_sized_pointee(last, llbc, depth + 1),
            }
        }
        None => {
            let Some(id) = adt.get("id").and_then(serde_json::Value::as_u64) else {
                return false;
            };
            let Some(td) = llbc.type_by_id(id) else {
                return false;
            };
            type_decl_is_sized_pointee(td, llbc, depth + 1)
        }
        Some(_) => false,
    }
}

/// See [`Lowering::tyref_is_niche_option_ptr`].
pub(in crate::front::mir) fn tyref_is_niche_option(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_option_payload_is_fn_ptr(ty, llbc) {
        return true;
    }
    if !crate::front::result_exc::tyref_is_option(ty, llbc) {
        return false;
    }
    // `Option<&[u8]>` is a two-word nullable window, not a one-word
    // STR niche. Pair locals carry it as `{data, len}` with a null
    // data word for `None`.
    if tyref_is_u8_window(ty, llbc) {
        return false;
    }
    // `llmemory.GCREF` (`Ptr(GCREFOpaque)`). A Foreign Opaque
    // `GCREFOpaque` pointee (`GcType` in majit-gc) may record a layout
    // whose `size.chosen` is `Deduplicated` and whose field offsets
    // Charon left as `{chosen: 0}` objects; `layout_for_target` then
    // yields `Some` with `size == None`, or `None` while `td.layout` is
    // Some, so the raw-ptr+ADT arm below declines. The spelling is
    // still one nullable pointer word (`tyref_is_gcref_spelling`).
    if crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_is_gcref_spelling(&payload, llbc))
    {
        return true;
    }
    // `Option` of an rstr `STR` value is the nullable string: `None` is
    // the null `STR` pointer (`StringRepr.convert_const(None)`), `Some`
    // is the string itself. `Option<&Wtf8>` and `Option<Wtf8Buf>` are the same
    // set. A rust-heap `String` is not this set; it is niched by the
    // [`tyref_is_string_family`] arm below. `PathBuf` / `OsString` /
    // `Path` / `OsStr` are `rpath.py` `s_Str0` (`_posix_rnormpath`);
    // their `Option` is that same nullable string, not a tagged
    // `__discriminant` aggregate.
    if tyref_is_option_of_string_value(ty, llbc)
        || crate::front::result_exc::tyref_option_payload(ty, llbc)
            .is_some_and(|payload| tyref_is_os_path_family(&payload, llbc))
    {
        return true;
    }
    // Shared `&[PyObjectRef]` / Charon's `Option<[PyObject]>` spelling
    // is the length-prefixed object array: one GcArray word, `None` the
    // null list (`rlist.py` `FixedSizeListRepr`). Mut object-pointer
    // slices stay the `{ptr, len}` pair.
    if tyref_is_option_of_object_pointer_slice(ty, llbc) {
        return true;
    }
    // A `Vec` of one-word items is the header address, never null
    // (`RustVecRepr`). Charon's `Option<Vec<T>>` layout may still be
    // a pointer niche (the source `Unique` word); the translated
    // Option keeps its tag so the payload stays `Int` for
    // `ll_vec_length` / `gcarray_from_pyobject_vec`.
    if crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_rust_vec_item_kind(&payload, llbc).is_some())
    {
        return false;
    }
    // Instantiated `Option<T>` whose Charon layout occupies one
    // pointer word with no `Branch` tag is already a null niche.
    // Generic `Option` declarations carry no layout; those fall
    // through to the payload-shape walk below.
    if tyref_enum_layout_is_pointer_niche(ty, llbc) {
        return true;
    }
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(payload) = node
        .as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(|a| a.as_object())
        .and_then(|a| type_decl_ref_generics(a, llbc))
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .and_then(|t| t.first())
    else {
        return false;
    };
    // `opcode_for_iter`'s match is `Option<H::Value>`. The only
    // `IterOpcodeHandler` impl binds `Value = *mut PyObject`, which
    // Rust represents as a null niche. The generic body still spells
    // the payload as a trait projection, so peel that unique binding
    // before the raw-pointer test. A multi-impl projection stays
    // unresolved and keeps the tagged aggregate.
    let resolved_assoc = trait_payload_node(payload, llbc)
        .and_then(|node| trait_assoc_projection_target(node, llbc));
    let resolved_body = resolved_assoc.as_ref().and_then(|ty| tyref_node(ty, llbc));
    let payload = resolved_body.unwrap_or(payload);
    let Some(payload_cow) = type_node_peel_aliases_subst(payload, llbc) else {
        return false;
    };
    let payload = payload_cow.as_ref();
    // `OwnerRootGuard` lowers as the one reference it roots, so
    // `Option<OwnerRootGuard>` is the same nullable word as
    // `Option<*mut T>`. `FrameAnchor` is the frame, same shape.
    if owner_root_guard::type_node_is_guard(payload, llbc)
        || frame_anchor::type_node_is_anchor(payload, llbc)
    {
        return true;
    }
    // `RBigIntGcRoot` is the by-value `RBigInt`, not a pointer word, so
    // `Option<RBigIntGcRoot>` stays a tagged Option of that instance.
    if rbigint_gc_root::type_node_is_root(payload, llbc) {
        return false;
    }
    if type_node_is_mut_ref(payload, llbc) {
        return true;
    }
    // `Box<T>` is a non-null owning pointer, so `Option<Box<T>>` uses the
    // same null niche as `Option<&T>`.  Keep the same concrete-layout gate
    // as the reference/raw-pointer arms: `Box<dyn Trait>` and `Box<[T]>`
    // are fat pointers, while a boxed nominal ADT such as the interpreter's
    // error object is one word.  RPython's owning GC pointer has this same
    // nullable `SomeInstance` shape; there is no separate Option object.
    if type_node_is_thin_box(payload, llbc) {
        return true;
    }
    // A thin `Arc<T>` / `Rc<T>` is a non-null owning pointer (the word
    // addresses the refcount header), so Option of one is the same null
    // niche as Option of a thin Box. Fat `Arc<[T]>` / `Arc<dyn Trait>`
    // stay out ([`json_ty_is_statically_sized`]).
    if type_node_is_thin_arc_or_rc(payload, llbc) {
        return true;
    }
    // A function pointer is one word, and `Option<fn(..)>` represents
    // `None` as the null pointer.  The payload therefore aliases the
    // base pointer directly and carries no metadata word.
    if type_node_is_fn_ptr(payload, llbc) {
        return true;
    }
    // A shared reference `&T` is equally a one-word null-pointer niche
    // (`Option<&T>` = nullable pointer, `Some(&T)` = the non-null pointer),
    // but ONLY when the pointee is thin (Sized). A fat reference — `&str` /
    // `&[T]` / `&dyn Trait`, and crucially an unsized nominal newtype like
    // `rustpython_wtf8::Wtf8 { bytes: [u8] }` (`&Wtf8` = data + length word) —
    // is two words, so aliasing the payload to the base pointer would read
    // the metadata word. String-value fat refs (`&str`, `&Wtf8`)
    // returned above; `&[u8]` is the window. A def-id alone does NOT
    // imply thin: a DST newtype is a nominal ADT with a def-id.
    // Concrete layout size is the fast path (`FrameDebugData`). A
    // generic struct still records a layout whose size expression is
    // unresolved (`None`); that is not a DST signature. A missing or
    // unconcrete size is still a thin pointee when the last field is
    // sized (`type_decl_is_sized_pointee`). A last-field Slice or `str`
    // declines, so a DST newtype stays fat.
    if let Some(shared_pointee) = type_node_shared_ref_pointee(payload, llbc) {
        let Some(stripped) = strip_ty_wrappers(shared_pointee, llbc) else {
            return false;
        };
        // Shared `&[u8]` is a two-word window. `Option<&[u8]>` is
        // handled above (`tyref_is_u8_window`); a bare `[u8]`
        // referent is not a one-word STR niche.
        if tyref_is_bare_u8_slice(&TyRef::Other(stripped.clone().into()), llbc) {
            return false;
        }
        // `&*mut T` is a thin shared reference even though its pointee is
        // itself a raw pointer rather than a nominal ADT.  This is the
        // shape of `<[*mut PyObject]>::get`: `Option<&PyObjectRef>` is one
        // nullable reference word, and its successful value is the list
        // item pointer.  RPython has no Option aggregate here; it is the
        // same `SomeInstance(T, can_be_None=True)` pointer lattice as the
        // direct `&T` nominal-ADT arm below.
        if type_node_raw_ptr_pointee(stripped, llbc).is_some() {
            return true;
        }
        if let Some(def_id) = adt_node_def_id(stripped)
            && llbc.type_by_id(def_id).is_some_and(|td| {
                let target = std::env::var("TARGET").unwrap_or_default();
                match harvest_layout_for_target(td, llbc, &target).and_then(|l| l.size) {
                    Some(_) => true,
                    None => type_decl_is_sized_pointee(td, llbc, 0),
                }
            })
        {
            return true;
        }
    }
    // A direct raw pointer to a nominal ADT is the one-word address of
    // that aggregate in these graphs. Keep the concrete-layout gate even
    // though such raw-pointer DSTs are not expected: Charon represents an
    // unsized nominal pointee as a fat pointer, whose metadata cannot
    // alias the single base word. Primitive/scalar pointees have no ADT
    // def-id and deliberately remain excluded because `Some(null)` may be
    // observably distinct from `None` for such payloads.
    //
    // `Option<*mut PyObjectRef>` expands to `Option<*mut *mut PyObject>`:
    // the pointee is itself a raw pointer, not an ADT, so the layout
    // gate below misses. It is still one nullable word when the
    // innermost pointee is a GC object.
    //
    // `*mut *mut c_void` is `rffi.VOIDPP`. The inner pointer may already
    // be null, so rustc keeps a tag (`tyref_enum_layout_is_pointer_niche`
    // is false). `tyref_niche_option_payload_paint` and
    // `push_niche_null_ptr` handle VOIDP only; a VOIDPP Option stays
    // the tagged aggregate. Peel a `type HKEY = *mut c_void` dest so
    // `Option<*mut HKEY>` is that same VOIDPP shape.
    if let Some(raw_pointee) = type_node_raw_ptr_pointee(payload, llbc)
        && let Some(stripped) = strip_ty_wrappers(raw_pointee, llbc)
        && let Some(stripped) = type_node_peel_aliases(stripped, llbc)
        && let Some(inner) = type_node_raw_ptr_pointee(stripped, llbc)
    {
        if type_node_is_c_void(inner, llbc) {
            return false;
        }
        return true;
    }
    if let Some(raw_pointee) = type_node_raw_ptr_pointee(payload, llbc)
        && let Some(stripped) = strip_ty_wrappers(raw_pointee, llbc)
        && let Some(def_id) = adt_node_def_id(stripped)
        && llbc.type_by_id(def_id).is_some_and(|td| {
            // A recorded layout must name a concrete size (a DST is not
            // one word). A cross-crate nominal pointee often has no
            // layout in this ullbc at all; `RawPtr` is already the thin
            // spelling, so a missing layout is still the nullable
            // pointer, not a two-word shell. Reading `__discriminant`
            // off that pointer loads the pointee header and the match
            // falls into `unreachable`.
            match harvest_layout_for_target(td, llbc, &std::env::var("TARGET").unwrap_or_default())
            {
                Some(layout) => layout.size.is_some(),
                None => td.layout.is_none(),
            }
        })
    {
        return true;
    }
    let Some(payload) = strip_ty_wrappers(payload, llbc) else {
        return false;
    };
    // The same projection as `Option<Vec<T>>` below applies to the
    // string family: rstr `STR` wrappers and rust-heap
    // `alloc::string::String` ([`tyref_is_string_family`], `SomeString`).
    // `node_is_string_value` excludes the rust-heap header; the family
    // predicate is what `option_niche_null_cast` already uses.
    // `Option<String>` is the nullable form (`s is None` /
    // `s is not None`; `pairtype(SomeObject, SomeObject).is_`,
    // `rtype_is_` / `ptr_iszero`), and `Some` is the string itself —
    // there is no `__discriminant` / `__pos_0` field.
    // `Option<PathBuf>` is that same projection (`rpath.py`
    // `_posix_rnormpath` `s_Str0`).
    if tyref_is_string_or_os_path_family(&TyRef::Other(payload.clone().into()), llbc) {
        return true;
    }
    // Peel one `#[repr(transparent)]` single-field struct so
    // `Option<Newtype(NonNull<T>)>` inherits NonNull's null niche.
    // rustc niches that Option (`None` = null, `Some` = the pointer);
    // it does not niche `Option<Newtype(*mut T)>` (a raw pointer has
    // no invalid bit-pattern). Re-test the field with the rustc-niche
    // rules already used above (`NonNull`, `&T`, `&mut T`, thin
    // `Box`/`Arc`/`Rc`, fn pointer). Do not re-run the raw-pointer
    // arms: that would admit a newtype over `*mut T` / `PyObjectRef`.
    // rclass.py InstanceRepr.convert_const(None) = null_instance;
    // rnone.py rtype_is_None = ptr_iszero.
    if let Some(field) = type_node_peel_one_transparent_field(payload, llbc)
        && type_node_is_rustc_pointer_niche(&field, llbc)
    {
        return true;
    }
    let Some(def_id) = adt_node_def_id(payload) else {
        return false;
    };
    let payload_path = llbc
        .type_by_id(def_id)
        .map(|td| td.item_meta.name_path_str());
    // PyPy TextIOWrapper.pending_bytes is `None` or an ordinary RPython
    // list (`interp_textio.py:_writeflush`). Rust's `Vec<T>` is a
    // three-word source spelling, but the front translates it to the same
    // one-pointer `SomeList`; retaining Rust's enum tag after that
    // projection manufactures an attribute no RPython object has.
    // A `Vec` of one-word items is instead the address of its raw
    // `{ptr, len, cap}` header, which is never null, so its `Option`
    // keeps the tagged aggregate.
    match payload_path {
        Some("core::ptr::non_null::NonNull") => true,
        Some("alloc::vec::Vec") => {
            tyref_rust_vec_item_kind(&TyRef::Other(payload.clone().into()), llbc).is_none()
        }
        _ => false,
    }
}

/// Host `Option<*mut T>` of a thin raw pointer: rustc stores a tag word
/// plus the payload (`*mut T` has no null niche). Overlay SSA of the
/// same type may still be the nullable pointer (`tyref_is_niche_option`)
/// when Charon records a pointer-niche layout; residual DLI formals
/// follow rustc's two-word ABI regardless. `Option<&T>` /
/// `Option<NonNull<T>>` stay one niched word (payload is not a thin
/// `RawPtr` after alias peel).
pub(in crate::front::mir) fn tyref_is_host_tagged_option_of_raw_ptr(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    if !crate::front::result_exc::tyref_is_option(ty, llbc) {
        return false;
    }
    if frame_anchor::tyref_is_option_of_anchor(ty, llbc) {
        return false;
    }
    let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) else {
        return false;
    };
    let Some(node) = tyref_node(&payload, llbc) else {
        return false;
    };
    // `type Alias<T> = *mut T` at `Alias<str>` is a fat pointer. The
    // denoted pointee decides that (`Bookkeeper.getdesc`).
    let Some(node_owned) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let Some(node) = strip_ty_indirections(node_owned.as_ref(), llbc) else {
        return false;
    };
    if !node
        .as_object()
        .is_some_and(|obj| obj.contains_key("RawPtr"))
    {
        return false;
    }
    let spelling = charon_type_value_to_ast_string(node, llbc, 0);
    !crate::fat_ptr_layout::spelling_is_fat_ptr(&spelling)
}

/// Charon recorded a two-word tagged Option of thin RawPtr (c76 field
/// split: `{field}.__discriminant` at +0, payload at +word). Residual
/// DLI formals use [`tyref_is_host_tagged_option_of_raw_ptr`] even when
/// Charon overlays the same type as a pointer niche.
pub(in crate::front::mir) fn tyref_is_charon_tagged_option_of_raw_ptr(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    tyref_is_host_tagged_option_of_raw_ptr(ty, llbc)
        && tyref_is_niche_option(ty, llbc)
        && !tyref_enum_layout_is_pointer_niche(ty, llbc)
}

/// Tagged `Option` of a word-sized integer. rustc stores `{disc, payload}`
/// in two words (`Some(0)` is live, so the tag is not a null niche).
/// `heaptracker.all_fielddescrs` walks those leaves; `jtransform.py`
/// `rewrite_op_setfield` would abort a Ref store of the Option object
/// into a raw owner (`setfield_raw_r not supported`).
pub(in crate::front::mir) fn tyref_is_tagged_option_of_word_int(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_tagged_option_word_int_payload_ty(ty, llbc).is_some()
}

/// Payload leaf of a tagged word-int `Option`. `descr.py get_type_flag`
/// follows the storage TYPE: a Signed integer is `ValueType::Int`, an
/// Unsigned integer is `ValueType::Unsigned`. `None` when `ty` is not
/// that two-word Option.
pub(in crate::front::mir) fn tyref_tagged_option_word_int_payload_ty(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<ValueType> {
    if !crate::front::result_exc::tyref_is_option(ty, llbc) {
        return None;
    }
    if tyref_is_host_tagged_option_of_raw_ptr(ty, llbc) {
        return None;
    }
    if tyref_option_of_rust_vec_item_kind(ty, llbc).is_some() {
        return None;
    }
    if tyref_enum_layout_is_pointer_niche(ty, llbc) {
        return None;
    }
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc)?;
    if !tyref_is_integer_scalar(&payload, llbc) {
        return None;
    }
    let node = tyref_node(&payload, llbc).and_then(|n| strip_ty_indirections(n, llbc))?;
    if json_ty_literal_byte_size(node) != Some(crate::layout::target_word_size() as i64) {
        return None;
    }
    match node.as_object()?.get("Scalar").and_then(scalar_value_type) {
        Some(vt @ (ValueType::Int | ValueType::Unsigned)) => Some(vt),
        _ => None,
    }
}

/// Payload pointer spelling of a Charon two-word tagged Option field.
pub(in crate::front::mir) fn tyref_tagged_raw_option_payload_spelling(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    if !tyref_is_charon_tagged_option_of_raw_ptr(ty, llbc) {
        return None;
    }
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc)?;
    let node = tyref_node(&payload, llbc)?;
    // The payload spelling is the denoted pointer, arguments included
    // (`Bookkeeper.getdesc`).
    let node = type_node_peel_aliases_subst(node, llbc)?;
    Some(charon_type_value_to_ast_string(node.as_ref(), llbc, 0))
}

/// Shared `&[u8]` / `*const [u8]` / `Option<&[u8]>`: the W3 window.
pub(in crate::front::mir) fn tyref_is_u8_window(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_shared_u8_slice(ty, llbc) || tyref_is_option_of_shared_u8_slice(ty, llbc)
}

/// `Vec<u8>` / `&mut [u8]` / `*mut [u8]` / `Box<[u8]>`: W2 list.
/// Bare unsized `[u8]` is the window referent (`tyref_is_bare_u8_slice`),
/// not a list: a `Deref` of `&[u8]` keeps the window / STR view.
pub(in crate::front::mir) fn tyref_is_u8_list(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_u8_window(ty, llbc) || tyref_is_bare_u8_slice(ty, llbc) {
        return false;
    }
    if tyref_is_box_u8_slice(ty, llbc) {
        return true;
    }
    let spelling = tyref_to_ast_string(ty, llbc);
    majit_ir::descr::is_list_container_spelling(&spelling)
        && (spelling.contains("[u8]")
            || spelling.contains("Vec<u8>")
            || spelling.contains("Slice<u8>"))
}

/// `Box<[u8]>` (and a `Ref` of one): a Box ADT whose type argument is a
/// `[u8]` slice. The Box identity is the LLBC `builtin: "Box"` tag, or
/// the `alloc::boxed::Box` decl the tag names; the argument is the
/// `Slice` of `u8`.
pub(in crate::front::mir) fn tyref_is_box_u8_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    let Some(adt) = node.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    let is_box = adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Box")
        || type_decl_ref_adt_id(adt)
            .and_then(|id| llbc.type_by_id(id))
            .is_some_and(|decl| decl.item_meta.name_path_str() == "alloc::boxed::Box");
    if !is_box {
        return false;
    }
    let Some(first) = type_decl_ref_generics(adt, llbc)
        .and_then(|generics| generics.get("types"))
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
        .and_then(|ty| strip_ty_indirections(ty, llbc))
    else {
        return false;
    };
    first
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .is_some_and(|item| json_ty_scalar_element_spelling(item, llbc).as_deref() == Some("u8"))
}

/// Fixed-size u8 list owner: `Box<[u8]>` or `[u8; N]`.
/// `rgc._check_resizable_list_of_chars` forces `listdef.resize()`, so
/// a fixed list has no `nonmoving_raw_ptr_for_resizable_list`.
pub(in crate::front::mir) fn tyref_is_fixed_u8_list(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_box_u8_slice(ty, llbc) {
        return true;
    }
    let array_ty = ref_pointee_ty(ty, llbc).unwrap_or_else(|| clone_tyref(ty));
    tyref_raw_array_parts(&array_ty, llbc).is_some_and(|(item, _)| {
        json_ty_scalar_element_spelling(item, llbc).as_deref() == Some("u8")
    })
}

/// Host `&[u8]` / `&mut [u8]` / `*const [u8]` / `*mut [u8]`, including
/// `Option` of those. Independent of pair-slice classification: a
/// BytesBlock-backed `[u8]` view is still this element type.
pub(in crate::front::mir) fn tyref_slice_elem_is_u8(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    let inner = node
        .get("Adt")
        .and_then(|adt| adt.get("generics")?.get("types")?.as_array()?.first())
        .and_then(|n| strip_ty_indirections(n, llbc))
        .unwrap_or(node);
    let pointee = match (inner.get("Ref"), inner.get("RawPtr")) {
        (Some(reference), _) => reference.as_array().and_then(|a| a.get(1)),
        (None, Some(raw)) => raw.as_array().and_then(|a| a.first()),
        _ => None,
    };
    let Some(pointee) = pointee.and_then(|p| strip_ty_indirections(p, llbc)) else {
        return false;
    };
    let Some(item) = pointee
        .get("Slice")
        .and_then(|s| s.as_array())
        .and_then(|a| a.first())
    else {
        return false;
    };
    json_ty_scalar_element_spelling(item, llbc).as_deref() == Some("u8")
}

pub(in crate::front::mir) fn tyref_is_raw_byte_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(pointee) = tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(|n| n.as_object()?.get("RawPtr")?.as_array()?.first())
        .and_then(|n| strip_ty_wrappers(n, llbc))
    else {
        return false;
    };
    let Some(lit) = pointee.as_object().and_then(|o| o.get("Scalar")) else {
        return false;
    };
    // `{"Integer": {"Unsigned": "U8"}}` / `{"Integer": {"Signed": "I8"}}`.
    let Some(lit_obj) = lit.as_object() else {
        return false;
    };
    lit_obj
        .get("Integer")
        .and_then(serde_json::Value::as_object)
        .is_some_and(|int| {
            matches!(
                int.get("Unsigned")
                    .or_else(|| int.get("Signed"))
                    .and_then(serde_json::Value::as_str),
                Some("U8" | "I8")
            )
        })
}

/// Whether `ty` is a pointer to a MANAGED REFERENCE — `RawPtr` onto a `RawPtr`
/// onto a named class root — the pointer-to-pointer signature of the object
/// element an items block lays out after its length header, and the receiver
/// type of brick 3's `*base.add(idx)`
/// ([`Lowering::is_list_items_elem_ptr_add`]).
///
/// Two tests, and what each one excludes is different. The inner `RawPtr`
/// rejects a typed primitive array, whose pointee is a scalar (`*mut u8` /
/// `*mut i64`) — that is what keeps a `TypedItemsBlock` out of the `Ref`-typed
/// array ops. [`raw_ptr_pointee_class_root`] answering `Some` rejects a
/// pointer-to-pointer whose pointee is not a class at all.
///
/// The root is derived rather than fixed. Comparing it against the literal
/// `"PyObject"` would make the route unreachable from any other host:
/// `adt_node_class_root` answers with the pointee's own leaf name, so a class
/// family rooted at another header answers its own name. This matches
/// `Lowering::resolve_place`'s class-singleton narrow already carries: a
/// prebuilt is annotated with the class of the object itself
/// (`rpython/annotator/bookkeeper.py` `immutablevalue`), so the root comes off the type
/// rather than out of the front end. Naming one host's root here bought no
/// safety the accessor gate does not already provide — what makes the base an
/// items pointer is [`base_traces_to_items_block_accessor`], not the spelling
/// of its element.
pub(in crate::front::mir) fn is_object_ref_items_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(outer) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    let Some(inner) = outer
        .as_object()
        .and_then(|m| m.get("RawPtr"))
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|n| strip_ty_wrappers(n, llbc))
    else {
        return false;
    };
    raw_ptr_pointee_class_root(inner, llbc).is_some()
}

/// List spelling of an object-items pointer (`*mut *mut Class`).
///
/// `items_block_items_base` returns that pointer, null when the block is
/// null, and the null arm is a classdef-less instance. Brick 3 lowers
/// `*base.add(idx)` to `ArrayRead`, which flowspace spells `getitem`. On a
/// classdef-less receiver that rewrites to `getattr("__getitem__")`
/// (`getitem_SomeInstance`). [`OBJECT_REF_GCARRAY_TYPE_ID`] is the descr
/// key, not a list type, so the base is narrowed through the `[Class]`
/// spelling `Bookkeeper::project_struct_field_type` already models as
/// `SomeList` — the same boundary the `[str]` and `[i64]` arms use. The
/// element class is the pointee's own leaf (`bookkeeper.py`
/// `getuniqueclassdef`).
pub(in crate::front::mir) fn object_ref_items_list_root(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    let outer = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc))?;
    let inner = outer
        .as_object()?
        .get("RawPtr")?
        .as_array()?
        .first()
        .and_then(|n| strip_ty_wrappers(n, llbc))?;
    let root = raw_ptr_pointee_class_root(inner, llbc)?;
    Some(format!("[{root}]"))
}

/// Element class root of a stored object pointer (`*mut Class`).
///
/// `items_block_set_ref` writes that pointer into the object-strategy
/// items list. Call sites may name a `type T = *mut Class` alias;
/// peel it so the `RawPtr` is visible. The class is the pointee's
/// own leaf (`bookkeeper.py` `getuniqueclassdef`).
pub(in crate::front::mir) fn object_stored_ptr_class_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let node = tyref_node(ty, llbc)?;
    let node = type_node_peel_aliases(node, llbc)?;
    raw_ptr_pointee_class_root(node, llbc)
}

/// List spelling of a stored object pointer (`*mut Class`).
///
/// `items_block_set_ref` writes that pointer into the object-strategy
/// items list. The list root is `[Class]`, the same spelling
/// [`object_ref_items_list_root`] builds from an items pointer
/// (`*mut *mut Class`).
pub(in crate::front::mir) fn object_stored_ptr_items_list_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let root = object_stored_ptr_class_root(ty, llbc)?;
    Some(format!("[{root}]"))
}

/// List spelling of an object-pointer slice (`&[T]` / `*const [T]`).
///
/// `emit_object_vec_gcarray` copies a `Vec<T>` into the length-prefixed
/// object GcArray (`ll_fixed_items`). A list that is never resized is
/// `FixedSizeListRepr`; the slice is that list, annotated through the
/// position ListDef (`Bookkeeper.getlistdef`) of `[Class]`. The element
/// class is the pointee leaf, the same root `object_ref_items_list_root`
/// names for an items pointer.
pub(in crate::front::mir) fn object_pointer_slice_list_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    tyref_object_pointer_slice_mutability(ty, llbc)?;
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let pointee = match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => reference.as_array()?.get(1)?,
        (None, Some(raw)) => raw.as_array()?.first()?,
        _ => return None,
    };
    let pointee = strip_ty_indirections(pointee, llbc)?;
    let item = pointee.get("Slice")?.as_array()?.first()?;
    let item = strip_ty_indirections(item, llbc)?;
    let root = raw_ptr_pointee_class_root(item, llbc)
        .or_else(|| adt_node_class_root_identity(item, llbc, no_tombstoned_leaves()))
        .or_else(|| {
            object_pointer_item_spelling(&charon_type_value_to_ast_string(item, llbc, 0))
                .then(|| W_ROOT_CLASS_ROOT.to_string())
        })?;
    Some(format!("[{root}]"))
}

/// List spelling of a shared / const object-pointer slice, including
/// Charon's bare `[PyObject]` Option payload. Mut slices are the
/// `{ptr, len}` pair and stay out.
pub(in crate::front::mir) fn object_pointer_gcarray_list_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    if tyref_is_object_pointer_gcarray_slice(ty, llbc) {
        return object_pointer_slice_list_root(ty, llbc);
    }
    if !tyref_is_bare_object_pointer_slice(ty, llbc) {
        return None;
    }
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let item = node.get("Slice")?.as_array()?.first()?;
    let item = strip_ty_indirections(item, llbc)?;
    let root = raw_ptr_pointee_class_root(item, llbc)
        .or_else(|| adt_node_class_root_identity(item, llbc, no_tombstoned_leaves()))
        .or_else(|| {
            object_pointer_item_spelling(&charon_type_value_to_ast_string(item, llbc, 0))
                .then(|| W_ROOT_CLASS_ROOT.to_string())
        })?;
    Some(format!("[{root}]"))
}

/// Item spelling inside a `[Class]` list root. A `[T; N]` tail is not one.
pub(in crate::front::mir) fn list_spelling_item(list_root: &str) -> Option<&str> {
    let item = list_root.strip_prefix('[')?.strip_suffix(']')?;
    (!item.is_empty() && !item.contains(';')).then_some(item)
}

/// RPython item bank and ARRAY identity carried by a raw pointer into a
/// `TypedItemsBlock`. That block is exactly `GcArray(Signed)` or
/// `GcArray(Float)`, so admit only the two source spellings its runtime layout
/// documents; the ARRAY name supplies the 8-byte stride and header offset.
pub(in crate::front::mir) fn raw_ptr_typed_items_element(
    ty: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<(ValueType, String)> {
    let pointee = type_node_raw_ptr_pointee(tyref_node(ty, llbc)?, llbc)?;
    let spelling = json_ty_scalar_element_spelling(pointee, llbc)?;
    if !matches!(spelling.as_str(), "i64" | "f64") {
        return None;
    }
    let pointee = strip_ty_indirections(pointee, llbc)?;
    let inputs = value_type_inputs(llbc);
    let item_ty = tyref_to_value_type_with(
        &TyRef::Other(pointee.clone().into()),
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    );
    Some((item_ty, format!("[{spelling}]")))
}

pub(in crate::front::mir) fn raw_ptr_u8_slice_element(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<(ValueType, String)> {
    let pointee = type_node_raw_ptr_pointee(tyref_node(ty, llbc)?, llbc)?;
    let spelling = json_ty_scalar_element_spelling(pointee, llbc)?;
    if spelling != "u8" {
        return None;
    }
    Some((ValueType::Unsigned, "[u8]".to_string()))
}

/// `*const u8` (shared window `as_ptr`), not `*mut u8` (list items).
pub(in crate::front::mir) fn raw_ptr_u8_is_const(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let Some(arr) = node.get("RawPtr").and_then(serde_json::Value::as_array) else {
        return false;
    };
    let Some(kind) = arr.get(1).and_then(serde_json::Value::as_str) else {
        return false;
    };
    kind != "Mut" && raw_ptr_u8_slice_element(ty, llbc).is_some()
}

/// The `__cast_pointer` marker call — front::mir's carrier for
/// the upstream `cast_pointer(PTRTYPE, ptr)` op (lltype.py).  The
/// target class is a trailing `ByteStr` Constant; the flowspace
/// adapter interns it and rebuilds the 2-arg upstream shape.
/// jtransform re-aliases the call to its operand
/// (`rewrite_op_cast_pointer` → `same_as`).
pub(in crate::front::mir) fn cast_pointer_marker_op(root: String, arg: Variable) -> OpKind {
    crate::model::cast_pointer_call(root, arg)
}

/// Whether a Charon type node's top-level constructor is a MUTABLE reference,
/// after following only serialization indirections. Unlike
/// [`strip_ty_wrappers`], this deliberately does not peel the reference
/// itself: callers use the result to distinguish Rust's guaranteed non-null
/// `&mut T` representation from nullable raw pointers.
///
/// Shared `&T` references carry the same null niche and are now recognised too,
/// but separately — by [`type_node_shared_ref_pointee`] gated to a thin (Sized)
/// ADT pointee inside `tyref_is_niche_option_ptr`, not by this helper (which
/// stays `&mut`-only). See that recognizer's doc for the `front::iter_next`
/// interaction the shared arm introduces.
pub(in crate::front::mir) fn type_node_is_mut_ref<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> bool {
    for _ in 0..24 {
        let Some(obj) = node.as_object() else {
            return false;
        };
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            let Some(body) = llbc.dedup_body(id) else {
                return false;
            };
            node = body;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        // `{"Ref": [region, ty, kind]}` — `kind` is `"Shared" | "Mut" | …`.
        return obj
            .get("Ref")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.get(2))
            .and_then(serde_json::Value::as_str)
            .is_some_and(|kind| kind.to_ascii_lowercase().contains("mut"));
    }
    false
}

/// Int-banked pointer whose `as usize` / `as i64` is `rbuiltin.py`
/// `gen_cast` of a Ptr origin: a function pointer (`Ptr(FuncType)`), or a
/// raw pointer / reference whose pointee is `alloc::vec::Vec` (`RustVecRepr`,
/// `Ptr(Struct(raw) "RustVec")`). A raw buffer address (`*mut u8`) is the
/// type-erased byte pointer, not this origin.
pub(in crate::front::mir) fn tyref_is_ptr_to_int_cast_origin(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_option_payload_is_fn_ptr(ty, llbc)
        || tyref_node(ty, llbc).is_some_and(|node| type_node_is_fn_ptr(node, llbc))
        || tyref_ptr_pointee_is_vec(ty, llbc)
}

/// `Option<fn(..)>` — the nullable raw function pointer, one machine address.
pub(in crate::front::mir) fn tyref_option_payload_is_fn_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    if crate::front::result_exc::tyref_is_option(ty, llbc)
        && let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc)
    {
        if tyref_node(&payload, llbc).is_some_and(|node| type_node_is_fn_ptr(node, llbc)) {
            return true;
        }
        if majit_ir::descr::is_fn_ptr_spelling(&tyref_to_ast_string(&payload, llbc)) {
            return true;
        }
    }
    majit_ir::descr::is_option_of_fn_ptr_spelling(&tyref_to_ast_string(ty, llbc))
}

/// `class_root` of a function-item (`FnDef`) parameter.
///
/// A function item is a zero-sized constant (`bookkeeper.py`
/// `immutablevalue` of a function, `description.py` `FunctionDesc`).
/// `tyref_to_value_type` paints it `Ref(None)`, and a classdef-less
/// `SomeInstance` cannot union a function PBC. Carry `"fn"` so
/// `derive_subject_inputcells` seeds `Impossible` and callers'
/// `pycall` unions the family (`description.py` `FunctionDesc.pycall`),
/// the same seed a bare `fn` pointer uses. A closure ADT is not this:
/// it keeps its env class (`tyref_keeps_callable_identity`).
pub(in crate::front::mir) fn tyref_fn_def_input_class_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let node = tyref_node(ty, llbc)?;
    if type_node_fn_def_fun_id(node, llbc).is_some()
        || strip_ty_wrappers(node, llbc)
            .is_some_and(|peeled| type_node_fn_def_fun_id(peeled, llbc).is_some())
    {
        Some("fn".to_string())
    } else {
        None
    }
}

/// `class_root` of an `Int`-banked function-pointer parameter. `history.getkind`
/// of `Ptr(FuncType)` is `int`; `derive_subject_inputcells` reads this
/// spelling to seed `SomePtr` (`fn_ptr_somevalue_for_spelling`) instead of
/// `SomeInteger`. A `fn` and `Option<fn(...)>` both carry the signature
/// spelling (`charon_type_value_to_ast_string`) so every producer of one
/// Rust `fn` type annotates one `FuncType`.
pub(in crate::front::mir) fn tyref_fn_ptr_input_class_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let owned = tyref_shared_borrow_option_pointee(ty, llbc);
    let ty = owned.as_ref().unwrap_or(ty);
    if tyref_option_payload_is_fn_ptr(ty, llbc)
        || tyref_node(ty, llbc).is_some_and(|node| type_node_is_fn_ptr(node, llbc))
    {
        return Some(tyref_to_ast_string(ty, llbc));
    }
    None
}

/// Inner `fn(inputs) -> output` spelling of a function pointer or of
/// `Option<fn(...)>`. Stamps `null_fn` with the payload's `FuncType`
/// (`lltype.nullptr`).
pub(in crate::front::mir) fn tyref_fn_ptr_spelling(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    if let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc)
        && tyref_node(&payload, llbc).is_some_and(|node| type_node_is_fn_ptr(node, llbc))
    {
        return Some(tyref_to_ast_string(&payload, llbc));
    }
    tyref_node(ty, llbc)
        .is_some_and(|node| type_node_is_fn_ptr(node, llbc))
        .then(|| tyref_to_ast_string(ty, llbc))
}

/// Whether a Charon type node's top-level constructor is a function pointer,
/// after following serialization indirections and `type T = fn(…)` aliases
/// (`TypeDeclKind::Alias`). A type alias of a function pointer is the
/// pointer (`lltype.FuncType` / `SomePtr`), not a nominal ADT.
pub(in crate::front::mir) fn type_node_is_fn_ptr(node: &serde_json::Value, llbc: &Llbc) -> bool {
    type_node_peel_aliases(node, llbc)
        .and_then(serde_json::Value::as_object)
        .is_some_and(|obj| obj.get("FnPtr").is_some())
}

/// The `FnDef` payload of a function-item type, after following
/// serialization indirections.  `None` for a function pointer (`FnPtr`), a
/// closure ADT, or any other shape.  Does not peel `Ref` / `RawPtr`: a
/// function item is passed by value.
pub(in crate::front::mir) fn type_node_fn_def<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    for _ in 0..24 {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        // The item's `FnPtr` sits under a `RegionBinder`
        // (`{"FnDef": {"regions": …, "skip_binder": {"kind": …}}}`).
        return obj.get("FnDef");
    }
    None
}

/// FunDecl id of a function-item (`FnDef`) type, after following
/// serialization indirections.  `None` for a function pointer (`FnPtr`), a
/// closure ADT, or any other shape.  Does not peel `Ref` / `RawPtr`: a
/// function item is passed by value.
pub(in crate::front::mir) fn type_node_fn_def_fun_id<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<u64> {
    let fn_def = type_node_fn_def(node, llbc)?;
    fn_def
        .get("skip_binder")
        .unwrap_or(fn_def)
        .get("kind")?
        .get("Fun")?
        .as_u64()
}

/// The function item a combinator's argument names, spelled as the
/// [`RegularCall`] a direct call to it would carry — Fun id and the
/// instantiation `generics` on the `FnDef`.  A `FnDef` constant, a Const
/// whose type is a function item (zero-sized dummy kind), or a Copy/Move
/// of a `FnDef`-typed local.  `None` when that node cannot be read as a
/// `RegularCall`.
pub(in crate::front::mir) fn operand_fn_item_call(
    llbc: &Llbc,
    op: Option<&Operand>,
) -> Option<RegularCall> {
    match op? {
        Operand::Const(value) => fn_def_of_const(llbc, value).or_else(|| {
            regular_call_from_fn_def(type_node_fn_def(llbc.const_expr_ty(value)?, llbc)?)
        }),
        Operand::Copy(p) | Operand::Move(p) => {
            regular_call_from_fn_def(type_node_fn_def(tyref_node(&p.ty, llbc)?, llbc)?)
        }
    }
}

/// The pointee type node of a shared reference `&T` (`{"Ref": [region, ty,
/// "Shared"]}`), after unwrapping `Deduplicated` / `Value`
/// indirection — or `None` when `node` is not a shared reference. The
/// companion of [`type_node_is_mut_ref`]: that answers "is this `&mut`?",
/// this returns the `&T` pointee so the caller can gate on its shape.
pub(in crate::front::mir) fn type_node_shared_ref_pointee<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    for _ in 0..24 {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        // `{"Ref": [region, ty, kind]}` — `kind` is `"Shared" | "Mut" | …`.
        let arr = obj.get("Ref").and_then(serde_json::Value::as_array)?;
        let kind = arr.get(2).and_then(serde_json::Value::as_str)?;
        if kind.eq_ignore_ascii_case("shared") {
            return arr.get(1);
        }
        return None;
    }
    None
}

/// The pointee type node of a raw pointer (`{"RawPtr": [ty, kind]}`), after
/// unwrapping `Deduplicated` / `Value` indirection — or `None` when
/// `node` is not a direct raw pointer. Deliberately does not peel a leading
/// reference: `&RawPtr` is a shared-reference payload, not a raw-pointer
/// payload.
pub(in crate::front::mir) fn type_node_raw_ptr_pointee<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    for _ in 0..24 {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        return obj
            .get("RawPtr")
            .and_then(serde_json::Value::as_array)?
            .first();
    }
    None
}

/// The pointee of Charon's builtin `Box<T>` node, after peeling serialized
/// dedup/hash-cons wrappers.  References are deliberately not peeled: a
/// `&Box<T>` is a reference niche in its own right and belongs to the shared
/// reference arm, not to the owning-box arm.
pub(in crate::front::mir) fn type_node_box_pointee<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    for _ in 0..24 {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(parts) = obj.get("Value").and_then(serde_json::Value::as_array)
            && parts.len() == 2
        {
            node = &parts[1];
            continue;
        }
        let adt = obj.get("Adt")?.as_object()?;
        let is_box = adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Box")
            || adt
                .get("id")
                .and_then(serde_json::Value::as_u64)
                .and_then(|def_id| llbc.type_by_id(def_id))
                .is_some_and(|td| {
                    td.item_meta.name_path_str() == "alloc::boxed::Box"
                        || matches!(
                            &td.src,
                            TypeDeclSrc::Builtin(Some(s)) if s == "Box"
                        )
                });
        if !is_box {
            return None;
        }
        return type_decl_ref_generics(adt, llbc)?
            .get("types")?
            .as_array()?
            .first();
    }
    None
}

/// Thin `Arc<T>` / `Rc<T>`: one word pointing at the refcount header
/// (`ArcInner` / `RcBox`). Fat `Arc<[T]>` / `Arc<dyn Trait>` stay out.
///
/// [`type_node_peel_aliases_subst`] substitutes a generic alias so the
/// sized test sees the use site (`lltype.Typedef`). `type A<T> = Arc<T>`
/// at `A<S>` is the same thin word as `Arc<S>`. [`std::borrow::Cow::Borrowed`]
/// when no hop substituted; [`std::borrow::Cow::Owned`] when one did. An
/// arity mismatch is `None`.
pub(in crate::front::mir) fn type_node_thin_arc_or_rc_pointee<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<std::borrow::Cow<'l, serde_json::Value>> {
    peeled_alias_child(node, llbc, thin_arc_or_rc_leaf_pointee)
}

fn thin_arc_or_rc_leaf_pointee<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    let leaf = match td.item_meta.template_name().next_back()? {
        NameSeg::Ident { ident: (s, _) } => s.as_str(),
        _ => return None,
    };
    match leaf {
        "Arc" | "Rc" => {
            let path = td.item_meta.name_path_str();
            if !(path.contains("::sync::") || path.contains("::rc::")) {
                return None;
            }
            let inner = type_decl_ref_generics(node.as_object()?.get("Adt")?.as_object()?, llbc)?
                .get("types")?
                .as_array()?
                .first()?;
            let inner = strip_ty_indirections(inner, llbc).unwrap_or(inner);
            json_ty_is_statically_sized(inner, llbc).then_some(inner)
        }
        _ => None,
    }
}

/// Whether a Charon type node is a thin `Arc<T>` / `Rc<T>`. Kept next to
/// [`type_node_is_thin_box`] so the Option niche walk and the int-bank
/// peel share one predicate.
pub(in crate::front::mir) fn type_node_is_thin_arc_or_rc(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    type_node_thin_arc_or_rc_pointee(node, llbc).is_some()
}

/// Whether a Charon type node is an owning `Box<T>` whose pointee has a
/// concrete sized layout, and is therefore one pointer word rather than a fat
/// pointer.  Kept separate from the Option recognizer so real-artefact tests
/// can pin Charon's Box spelling directly.
pub(in crate::front::mir) fn type_node_is_thin_box(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(pointee) = type_node_box_pointee(node, llbc) else {
        return false;
    };
    let Some(peeled) = strip_ty_wrappers(pointee, llbc) else {
        return false;
    };
    // `Box<i64>`'s pointee is a literal, not an ADT. A sized literal is one
    // pointer word, the same as `Box<Struct>` whose layout size is known.
    if json_ty_literal_byte_size(peeled).is_some() {
        return true;
    }
    adt_node_def_id(peeled)
        .and_then(|def_id| llbc.type_by_id(def_id))
        .and_then(|td| {
            harvest_layout_for_target(td, llbc, &std::env::var("TARGET").unwrap_or_default())
        })
        .and_then(|layout| layout.size)
        .is_some()
}

/// `&dyn Trait` / `*const dyn Trait`: the pointee is unsized, so the
/// pointer is two words and the second is the vtable.
pub(in crate::front::mir) fn tyref_is_dyn_pointer(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(inner) = strip_ty_wrappers(node, llbc) else {
        return false;
    };
    inner
        .as_object()
        .is_some_and(|obj| obj.contains_key("DynTrait"))
}

/// `Box<[T]>`, `Box<str>`, and `Box<dyn Trait>` are fat pointers. A thin
/// `Box<Sized>` is one word and stays a normal field read.
pub(in crate::front::mir) fn tyref_is_inline_fat_box(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    type_node_box_pointee(node, llbc).is_some() && !type_node_is_thin_box(node, llbc)
}

/// An inline fat pointer: a fat `Box` or a fat shared/mut reference
/// (`&dyn Trait`, `&[T]`, `&str`). The metadata word is the vtable
/// (`FatMeta`) or the length (`FatLen`); `ptr_metadata` picks by
/// whether the pointee is `dyn`.
pub(in crate::front::mir) fn tyref_is_inline_fat_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_inline_fat_box(ty, llbc) || tyref_is_fat_ref(ty, llbc)
}

pub(in crate::front::mir) fn tyref_is_fat_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(obj) = strip_ty_indirections(node, llbc).and_then(serde_json::Value::as_object) else {
        return false;
    };
    let Some(pointee) = obj
        .get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|a| a.get(1))
    else {
        return false;
    };
    !json_ty_is_statically_sized(pointee, llbc)
}

/// A fat `Box<dyn Trait>`, or exactly one `&dyn Trait` / `&mut dyn Trait`
/// / `*const dyn Trait` / `*mut dyn Trait`.
///
/// `Box<[T]>` and `Box<str>` are fat pointers and are not dyn.
/// `&&dyn Trait` is a thin pointer to a fat pointer: peeling every `Ref`
/// would accept it, so this stops after one (`one_level_pointer_pointee`).
/// A raw Unsize dest is the same `{data, vtable}` pair as `&T as &dyn Trait`
/// (`rclass.py` `getvtable` / `OBJECT.typeptr`).
pub(crate) fn tyref_is_fat_dyn(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    if let Some(pointee) = type_node_box_pointee(node, llbc) {
        if type_node_is_thin_box(node, llbc) {
            return false;
        }
        return node_is_dyn_trait(pointee, llbc);
    }
    let Some(node) = strip_ty_indirections(node, llbc) else {
        return false;
    };
    one_level_pointer_pointee(node, llbc)
        .is_some_and(|inner| node_is_dyn_trait(inner.as_ref(), llbc))
}

pub(in crate::front::mir) fn node_is_dyn_trait(node: &serde_json::Value, llbc: &Llbc) -> bool {
    strip_ty_indirections(node, llbc)
        .and_then(|node| node.as_object())
        .is_some_and(|obj| obj.contains_key("DynTrait"))
}

/// Trait decl id of a fat `&dyn Trait` / `*const dyn Trait` /
/// `Box<dyn Trait>` type, if the `DynTrait` body names one. Used to
/// look up `impl Trait for Src` when an `Unsize` forms the vtable word
/// (`rclass.py` `getvtable`).
pub(in crate::front::mir) fn tyref_dyn_trait_decl_id(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let node = tyref_node(ty, llbc)?;
    let pointee_cow;
    let inner = if let Some(pointee) = type_node_box_pointee(node, llbc) {
        if type_node_is_thin_box(node, llbc) {
            return None;
        }
        pointee
    } else {
        let node = strip_ty_indirections(node, llbc)?;
        pointee_cow = one_level_pointer_pointee(node, llbc)?;
        pointee_cow.as_ref()
    };
    // Charon wraps the `DynTrait` predicate in `Value` / `Deduplicated`.
    // `node_is_dyn_trait` peels those; the principal trait lives on the
    // peeled node (`rclass.py` `getvtable`).
    let inner = strip_ty_indirections(inner, llbc).unwrap_or(inner);
    json_dyn_trait_decl_id(inner).or_else(|| json_dyn_predicate_principal_trait_id(inner))
}

/// Scan a Charon type node for the first `{"trait_decl_id": id}`.
pub(in crate::front::mir) fn json_dyn_trait_decl_id(v: &serde_json::Value) -> Option<u64> {
    match v {
        serde_json::Value::Object(m) => {
            if let Some(id) = m.get("trait_decl_id").and_then(serde_json::Value::as_u64) {
                return Some(id);
            }
            m.values().find_map(json_dyn_trait_decl_id)
        }
        serde_json::Value::Array(a) => a.iter().find_map(json_dyn_trait_decl_id),
        _ => None,
    }
}

/// Principal trait of a Charon `DynPredicate` (`vtable_ref`): the first
/// trait clause's `TraitDeclRef.id`. Also accepts a fixture
/// `{"trait_decl_id": id}` / `{"DynTrait": {"id": id}}`.
pub(in crate::front::mir) fn json_dyn_predicate_principal_trait_id(
    v: &serde_json::Value,
) -> Option<u64> {
    let dynt = v.get("DynTrait").unwrap_or(v);
    if let Some(id) = dynt
        .get("trait_decl_id")
        .and_then(serde_json::Value::as_u64)
    {
        return Some(id);
    }
    if let Some(id) = dynt
        .pointer("/binder/params/trait_clauses/0/trait_/skip_binder/id")
        .and_then(serde_json::Value::as_u64)
    {
        return Some(id);
    }
    if dynt.get("binder").is_none() {
        return dynt.get("id").and_then(serde_json::Value::as_u64);
    }
    None
}

/// ADT def id of a Charon type JSON value (`Deduplicated` / `Value` / `Adt`).
pub(in crate::front::mir) fn json_ty_adt_def_id(
    llbc: &Llbc,
    ty: &serde_json::Value,
) -> Option<u64> {
    let obj = ty.as_object()?;
    match type_node_entry(obj) {
        Some(("Deduplicated", id)) => llbc.dedup_to_adt_def_id(id.as_u64()?),
        Some(("Value", arr)) => {
            if let Some(arr) = arr.as_array().filter(|a| a.len() == 2) {
                json_ty_adt_def_id(llbc, &arr[1]).or_else(|| adt_node_def_id(&arr[1]))
            } else {
                adt_node_def_id(ty)
            }
        }
        _ => adt_node_def_id(ty),
    }
}

/// The single Charon type-node constructor and its payload. Wrapper and
/// leaf nodes are one-key objects (`Adt`, `Ref`, `Deduplicated`, …).
fn type_node_entry(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Option<(&str, &serde_json::Value)> {
    if obj.len() != 1 {
        return None;
    }
    let (key, value) = obj.iter().next()?;
    Some((key.as_str(), value))
}

/// Strip the indirection wrappers a Charon type node can carry —
/// `{"Deduplicated": id}` / `{"Value": [id, ty]}` /
/// `{"HashConsedValue": [id, ty]}` / `{"Ref": [region, ty, kind]}` —
/// and return the underlying type node (`Adt`, `TypeVar`, `Literal`, …).
pub(in crate::front::mir) fn strip_ty_wrappers<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    for _ in 0..24 {
        let obj = node.as_object()?;
        match type_node_entry(obj) {
            Some(("Deduplicated", id)) => {
                let Some(id) = id.as_u64() else {
                    return Some(node);
                };
                node = llbc.dedup_body(id)?;
            }
            Some(("Value" | "HashConsedValue", arr)) => {
                let Some(inner) = arr.as_array().filter(|a| a.len() == 2).map(|a| &a[1]) else {
                    return Some(node);
                };
                node = inner;
            }
            Some(("Ref", arr)) => {
                let Some(arr) = arr.as_array() else {
                    return Some(node);
                };
                node = arr.get(1)?;
            }
            _ => return Some(node),
        }
    }
    None
}

/// Strip only the indirection wrappers — `{"Deduplicated": id}`,
/// `{"Value": [id, ty]}`, and `{"HashConsedValue": [id, ty]}` — leaving any
/// `Ref` in place.
///
/// [`strip_ty_wrappers`] peels `Ref` too, and peels it repeatedly.  A caller
/// that must account for exactly one reference level cannot use it: over
/// `&&i64` it answers `i64`, which is the item type of neither.
pub(crate) fn strip_ty_indirections<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    for _ in 0..24 {
        let obj = node.as_object()?;
        match type_node_entry(obj) {
            Some(("Deduplicated", id)) => {
                let Some(id) = id.as_u64() else {
                    return Some(node);
                };
                node = llbc.dedup_body(id)?;
            }
            Some(("Value" | "HashConsedValue", arr)) => {
                let Some(inner) = arr.as_array().filter(|a| a.len() == 2).map(|a| &a[1]) else {
                    return Some(node);
                };
                node = inner;
            }
            _ => return Some(node),
        }
    }
    None
}

/// Follow `type T = U` declarations to the aliased type node.
///
/// Charon keeps a type alias as its own `TypeDecl` (`kind: Alias`) and
/// call sites name the alias, not `U`.  A payload spelled
/// `Option<PyObjectRef>` is therefore an `Adt` of the alias rather than
/// the `RawPtr` `PyObjectRef` stands for; niche recognition has to peel
/// that layer before it can see a pointer word.
///
/// Generic parameters stay open: `type Alias<T> = Holder<T>` peels to
/// `Holder<T>`. Callers that read the denoted arguments use
/// [`type_node_peel_aliases_subst`] (`Bookkeeper.getdesc`).
pub(in crate::front::mir) fn type_node_peel_aliases<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    for _ in 0..24 {
        let stripped = strip_ty_indirections(node, llbc)?;
        // `TypeDeclKind::Alias` stores `{aliased_ty: T}`; callers that
        // pass that body in (not an `Adt` of the alias) still have to
        // reach `T` (`type_decl_struct_owner`).
        if let Some(inner) = stripped.get("aliased_ty") {
            node = inner;
            continue;
        }
        let Some(def_id) = adt_node_def_id(stripped) else {
            return Some(stripped);
        };
        let Some(td) = llbc.type_by_id(def_id) else {
            return Some(stripped);
        };
        match &td.kind {
            TypeDeclKind::Alias(aliased) => {
                // Charon stores `type T = U` as `Alias { aliased_ty: U }`
                // (`TypeDeclKind::Alias` comment). A non-generic alias's
                // use-site Adt names `T` with empty generics; `U` carries
                // the monomorphization
                // (`RDict<IdentityKey, PyObjectRef, RandomState>`). A
                // generic alias keeps its parameters open here. Follow
                // that body the same way `alias_target_adt` does.
                node = aliased.get("aliased_ty").unwrap_or(aliased);
            }
            _ => return Some(stripped),
        }
    }
    None
}

/// One `generics.types` or `generics.const_generics` array on this `Adt`.
///
/// A missing array is empty. This does not consult
/// [`type_decl_ref_generics`]: that helper fills an empty use site from
/// [`ItemMeta::instantiation`], which would invent arguments or
/// substitute twice.
pub(in crate::front::mir) fn adt_use_site_arg_slice<'a>(
    node: &'a serde_json::Value,
    key: &str,
) -> &'a [serde_json::Value] {
    node.as_object()
        .and_then(|obj| obj.get("Adt"))
        .and_then(serde_json::Value::as_object)
        .and_then(|adt| adt.get("generics"))
        .and_then(|generics| generics.get(key))
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}

/// Follow `type Alias<Args> = U` to `U` with `Args` substituted.
///
/// `Bookkeeper.getdesc` names the class an alias application denotes,
/// with that application's arguments. While every hop is a non-generic
/// alias, an `aliased_ty` field, or an indirection strip, the result
/// borrows the same node [`type_node_peel_aliases`] returns. The first
/// substitution owns the denoted node. A use site whose argument counts
/// differ from the alias parameters is `None`.
pub(in crate::front::mir) fn type_node_peel_aliases_subst<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<std::borrow::Cow<'l, serde_json::Value>> {
    // Same bound as [`type_node_peel_aliases`].
    peel_aliases_subst_at(node, llbc, 24)
}

/// `steps` hops of [`type_node_peel_aliases_subst`], counting a
/// substitution and every hop after it. A self-substituting alias stops
/// once the budget [`type_node_peel_aliases`] uses is spent.
fn peel_aliases_subst_at<'l>(
    mut node: &'l serde_json::Value,
    llbc: &'l Llbc,
    mut steps: usize,
) -> Option<std::borrow::Cow<'l, serde_json::Value>> {
    use std::borrow::Cow;
    while steps > 0 {
        steps -= 1;
        let stripped = strip_ty_indirections(node, llbc)?;
        if let Some(inner) = stripped.get("aliased_ty") {
            node = inner;
            continue;
        }
        let Some(def_id) = adt_node_def_id(stripped) else {
            return Some(Cow::Borrowed(stripped));
        };
        let Some(td) = llbc.type_by_id(def_id) else {
            return Some(Cow::Borrowed(stripped));
        };
        let TypeDeclKind::Alias(aliased) = &td.kind else {
            return Some(Cow::Borrowed(stripped));
        };
        let body = aliased.get("aliased_ty").unwrap_or(aliased);
        let n_types = td.param_counts.n_types;
        let n_consts = td.param_counts.n_const_generics;
        let use_types = adt_use_site_arg_slice(stripped, "types");
        let use_consts = adt_use_site_arg_slice(stripped, "const_generics");
        if use_types.len() != n_types || use_consts.len() != n_consts {
            return None;
        }
        if n_types == 0 && n_consts == 0 {
            node = body;
            continue;
        }
        let mut substituted = body.clone();
        crate::front::clause_spec::substitute_type_vars(
            &mut substituted,
            llbc,
            use_types,
            use_consts,
        );
        // This hop substituted. Later hops walk the denoted node and the
        // result is owned (`Bookkeeper.getdesc`).
        return peel_aliases_subst_at(&substituted, llbc, steps)
            .map(|c| Cow::Owned(c.into_owned()));
    }
    None
}

/// Struct field list of `td`, peeling a `type T = Struct<…>` alias.
///
/// Charon keeps a type alias as `TypeDeclKind::Alias` whose body is the
/// generic struct. Field projections still name those fields.
pub(in crate::front::mir) fn type_decl_struct_fields<'a>(
    td: &'a TypeDecl,
    llbc: &'a Llbc,
) -> Option<&'a [FieldDecl]> {
    match &type_decl_struct_owner(td, llbc)?.kind {
        TypeDeclKind::Struct(fields) => Some(fields.as_slice()),
        _ => None,
    }
}

/// The struct `TypeDecl` that owns `td`'s fields, peeling a
/// `type T = Struct<…>` alias (`ModuleDictEntries` → `RDict`).
pub(in crate::front::mir) fn type_decl_struct_owner<'a>(
    td: &'a TypeDecl,
    llbc: &'a Llbc,
) -> Option<&'a TypeDecl> {
    match &td.kind {
        TypeDeclKind::Struct(_) => Some(td),
        TypeDeclKind::Alias(body) => {
            let node = body.get("aliased_ty").unwrap_or(body);
            let peeled = type_node_peel_aliases(node, llbc)?;
            let inner = llbc.type_by_id(adt_node_def_id(peeled)?)?;
            matches!(&inner.kind, TypeDeclKind::Struct(_)).then_some(inner)
        }
        _ => None,
    }
}

/// The array element type behind an `Index::index` / `IndexMut::index_mut`
/// destination — exactly one reference level off its `&T` / `&mut T`.
///
/// [`strip_ty_wrappers`] cannot do this: it peels `Ref` repeatedly, so over a
/// `Vec<&i64>`'s `&&i64` it answers `i64`, the element type of neither the
/// vector nor the borrow.
pub(in crate::front::mir) fn tyref_index_element_node<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?
        .as_object()?
        .get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|a| a.get(1))
}

/// The Rust spelling of an array element whose exact width `get_type_flag`
/// computes, to be carried as the array identity.
///
/// `get_array_descr` keys on the ARRAY lltype and takes its item size from
/// `get_array_token`; there is no identity-less array upstream. Naming the
/// element restores that: `arraydescrof_concrete` reads the real width
/// instead of assuming one target word, so a `u8` element strides 1 rather
/// than 8. [`ValueType`] cannot supply it — `Unsigned` is one width-less
/// variant spanning `u8` through `usize`.
///
/// A spelling the flag table does not carry is not named, and the caller
/// leaves that site residual rather than describe it with a width nothing
/// computed. `char` is carried: it is RPython's `UniChar`, a 4-byte
/// unsigned item.
pub(in crate::front::mir) fn json_ty_scalar_element_spelling(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<String> {
    let obj = strip_ty_indirections(node, llbc)?.as_object()?;
    let lit = obj.get("Scalar")?;
    match lit.as_str() {
        Some("Bool") => return Some("bool".to_string()),
        Some("Char") => return Some("char".to_string()),
        _ => {}
    }
    let lit = lit.as_object()?;
    if lit.contains_key("Bool") {
        return Some("bool".to_string());
    }
    if lit.contains_key("Char") {
        return Some("char".to_string());
    }
    if let Some(int) = lit.get("Integer").and_then(serde_json::Value::as_object) {
        let kind = int
            .get("Signed")
            .or_else(|| int.get("Unsigned"))
            .and_then(serde_json::Value::as_str)?;
        let rust = match kind {
            "I8" => "i8",
            "I16" => "i16",
            "I32" => "i32",
            "I64" => "i64",
            "Isize" => "isize",
            "U8" => "u8",
            "U16" => "u16",
            "U32" => "u32",
            "U64" => "u64",
            "Usize" => "usize",
            _ => return None,
        };
        return Some(rust.to_string());
    }
    match lit.get("Float")?.as_str()? {
        "F32" => Some("f32".to_string()),
        "F64" => Some("f64".to_string()),
        _ => None,
    }
}

fn adt_leaf_is_interior_mutable(path: &str) -> bool {
    let leaf = path.rsplit("::").next().unwrap_or(path);
    leaf == "UnsafeCell" || leaf == "Cell" || leaf.starts_with("Atomic")
}

/// A Copy leaf of a packed C-repr struct: a scalar, a fieldless enum,
/// a ZST, or a nested struct of those. `UnsafeCell` / `Cell` / `Atomic*`
/// stay out — `<[AtomicU64]>::get` must not rewrite; the consumer
/// mutates the live slot.
fn packed_copy_leaf_ty(ty: &TyRef, llbc: &Llbc, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    if tyref_is_zero_sized(ty, llbc) {
        return true;
    }
    if tyref_node(ty, llbc).is_some_and(|node| json_ty_is_copy_scalar(node, llbc)) {
        return true;
    }
    if tyref_is_fieldless_enum_free(ty, llbc) {
        return true;
    }
    if adt_path_of_tyref(ty, llbc).is_some_and(|p| adt_leaf_is_interior_mutable(&p)) {
        return false;
    }
    let Some(td) = tyref_adt_def_id_of(ty, llbc).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    packed_copy_struct_fields_are_leaves(td, llbc, depth)
}

fn packed_copy_struct_fields_are_leaves(td: &TypeDecl, llbc: &Llbc, depth: usize) -> bool {
    if adt_leaf_is_interior_mutable(&td.item_meta.name_path()) {
        return false;
    }
    let Some(fields) = type_decl_struct_fields(td, llbc) else {
        return false;
    };
    !fields.is_empty()
        && fields
            .iter()
            .all(|f| packed_copy_leaf_ty(&f.ty, llbc, depth + 1))
}

/// Byte size of a packed Copy C-repr struct whose fields are scalars,
/// fieldless enums, or nested structs of those.
///
/// `<[T]>::get` of such a `T` returns `Option<&T>`: the Some payload is
/// the element ADDRESS (itemsize this size), None is null. An
/// `ArrayRead` of `T` would copy the struct into the value bank and mix
/// it with the pointer-niche null. `None` for interior-mutable wrappers,
/// enums, GC-sized aggregates, and any other layout.
pub(in crate::front::mir) fn json_ty_packed_copy_struct_byte_size(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<usize> {
    let node = strip_ty_indirections(node, llbc)?;
    let td = llbc.type_by_id(adt_node_def_id(node)?)?;
    if adt_leaf_is_interior_mutable(&td.item_meta.name_path()) {
        return None;
    }
    if !packed_copy_struct_fields_are_leaves(td, llbc, 0) {
        return None;
    }
    let size = json_ty_byte_size(node, llbc)? as usize;
    matches!(size, 1 | 2 | 4 | 8).then_some(size)
}

/// `true` when an array element of this type is a pointer that occupies one
/// target word — the width the identity-less descr assumes, and the one shape
/// that needs no spelling because `get_type_flag`'s reference fallback and
/// that assumption already agree.
///
/// A pointer is one word only while it is thin: a pointer to an unsized
/// pointee carries a length or a vtable beside the address.
/// `Option<Box<T>>` / `Option<&T>` / `Option<*mut T>` laid out as one
/// nullable pointer word. `rmodel.py` represents that pointer with
/// `can_be_none`; `None` is the null word and there is no tag field.
pub(in crate::front::mir) fn json_ty_is_niche_option_word(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(node) = strip_ty_wrappers(node, llbc) else {
        return false;
    };
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    if llbc
        .type_by_id(id)
        .is_none_or(|td| td.item_meta.name_path_str() != "core::option::Option")
    {
        return false;
    }
    let Some(payload) = node
        .get("Adt")
        .and_then(|a| a.get("generics"))
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .and_then(|t| t.first())
    else {
        return false;
    };
    type_node_is_thin_box(payload, llbc) || json_ty_is_thin_pointer_element(payload, llbc)
}

pub(in crate::front::mir) fn json_ty_is_thin_pointer_element(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    // `Box<T>` of a sized `T` is one pointer word, the same width as `&T`.
    if type_node_is_thin_box(node, llbc) {
        return true;
    }
    let Some(obj) = strip_ty_indirections(node, llbc).and_then(serde_json::Value::as_object) else {
        return false;
    };
    let Some(pointee) = obj
        .get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|a| a.get(1))
        .or_else(|| {
            obj.get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|a| a.first())
        })
    else {
        return false;
    };
    json_ty_is_statically_sized(pointee, llbc)
}

/// `lltype.Ptr` of a sized pointee, including a `#[repr(transparent)]`
/// wrapper whose unique non-ZST field peels to one (`NonNull<T>`,
/// `PyError`).
///
/// `descr.py` `get_type_flag` of a `Ptr` is `FLAG_POINTER` of `WORD`.
/// `layout_for_target` of the wrapper TypeDecl on a cross-target prepass
/// can still be the host extraction's word (`select_target_layout`
/// sole-entry fallback), which is wider than the target pointer and
/// would re-bank the field as `FLAG_STRUCT` (`unknown_type_flag`).
pub(in crate::front::mir) fn json_ty_peels_to_thin_pointer(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    json_ty_peels_to_thin_pointer_depth(node, llbc, 0)
}

fn json_ty_peels_to_thin_pointer_depth(
    node: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(node) = strip_ty_indirections(node, llbc) else {
        return false;
    };
    let node_cow = type_node_peel_aliases_subst(node, llbc);
    let node = node_cow.as_deref().unwrap_or(node);
    if json_ty_is_thin_pointer_element(node, llbc) || type_node_is_fn_ptr(node, llbc) {
        return true;
    }
    let Some(decl) = adt_node_def_id(node).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    if type_decl_is_closure_env(decl) {
        return false;
    }
    let Some((index, _)) = transparent_nonzst_field(decl, llbc) else {
        return false;
    };
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return false;
    };
    let Some(field) = fields.get(index) else {
        return false;
    };
    let Some(field_node) = tyref_node(&field.ty, llbc) else {
        return false;
    };
    json_ty_peels_to_thin_pointer_depth(field_node, llbc, depth + 1)
}

/// `true` when `node` names a type of compile-time-known size, which is what
/// makes a pointer to it thin.
///
/// Recognition is positive-only, and deliberately so: `[T]` (`{"Slice": ..}`),
/// `str` (`{"Adt": {.., "builtin": "Str"}}`) and `dyn Trait` are spelled
/// apart, so a list of the unsized shapes would answer "sized" for whichever
/// one it forgot. A whitelist answers `false` for all of them, and for an
/// unresolved trait projection too.
pub(in crate::front::mir) fn json_ty_is_statically_sized(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(obj) = strip_ty_indirections(node, llbc).and_then(serde_json::Value::as_object) else {
        return false;
    };
    // A scalar, a fixed-length array, and any pointer (thin or fat) are all
    // sized values.
    if obj.contains_key("Scalar")
        || obj.contains_key("Array")
        || obj.contains_key("Ref")
        || obj.contains_key("RawPtr")
    {
        return true;
    }
    let Some(adt) = obj.get("Adt").and_then(serde_json::Value::as_object) else {
        return false;
    };
    // `str` is unsized. Tuple and Box are sized, and a named declaration
    // (builtin absent) is sized at this gate; `[T]` stays a top-level Slice.
    match adt.get("builtin").and_then(serde_json::Value::as_str) {
        Some("Str") => false,
        Some("Tuple" | "Box") | None => adt.get("id").and_then(serde_json::Value::as_u64).is_some(),
        Some(_) => false,
    }
}

/// Named Copy struct used as a by-value slice element (`ll_getitem_nonneg`
/// then `getinteriorfield`). Interior-mutable wrappers and a pointer /
/// `Box` / `Vec` / `String` field stay residual so a later store still
/// hits the live slot. Enums as the element (`Option<Entry>`) decline; a
/// Copy enum field of the struct (opcode tag, ZST `Arg<T>`) walks as pod.
pub(in crate::front::mir) fn json_ty_is_by_value_copy_aggregate(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(node) = strip_ty_indirections(node, llbc) else {
        return false;
    };
    let Some(node_cow) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node_cow.as_ref();
    if json_ty_is_copy_scalar(node, llbc) || json_ty_is_thin_pointer_element(node, llbc) {
        return false;
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    if type_decl_struct_owner(td, llbc).is_none() {
        return false;
    }
    if adt_path_is_interior_mutable(td.item_meta.name_path_str()) {
        return false;
    }
    json_ty_is_copy_pod_value(node, llbc, 0)
}

fn json_ty_is_copy_pod_value(node: &serde_json::Value, llbc: &Llbc, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(node) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node.as_ref();
    if json_ty_is_copy_scalar(node, llbc) {
        return true;
    }
    let ty = TyRef::Other(node.clone().into());
    if tyref_is_bytecode_arg_marker(&ty, llbc) || tyref_is_zero_sized(&ty, llbc) {
        return true;
    }
    if tyref_is_fieldless_enum_free(&ty, llbc) {
        return true;
    }
    let Some(obj) = node.as_object() else {
        return false;
    };
    if obj.contains_key("Ref")
        || obj.contains_key("RawPtr")
        || obj.contains_key("Slice")
        || obj.contains_key("Array")
        || obj.contains_key("FnPtr")
    {
        return false;
    }
    if obj
        .get("Adt")
        .and_then(|adt| adt.get("builtin"))
        .and_then(serde_json::Value::as_str)
        == Some("Tuple")
    {
        let Some(types) = obj
            .get("Adt")
            .and_then(|adt| adt.get("generics"))
            .and_then(|g| g.get("types"))
            .and_then(serde_json::Value::as_array)
        else {
            return false;
        };
        return types
            .iter()
            .all(|field| json_ty_is_copy_pod_value(field, llbc, depth + 1));
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    if adt_path_is_interior_mutable(td.item_meta.name_path_str())
        || tyref_atomic_arg(&ty, llbc).is_some()
    {
        return false;
    }
    match &td.kind {
        TypeDeclKind::Struct(fields) => fields
            .iter()
            .all(|field| tyref_is_copy_pod_value(&field.ty, llbc, depth + 1)),
        TypeDeclKind::Enum(variants) => variants.iter().all(|variant| {
            variant
                .fields
                .iter()
                .all(|field| tyref_is_copy_pod_value(&field.ty, llbc, depth + 1))
        }),
        TypeDeclKind::Alias(_) | TypeDeclKind::Opaque | TypeDeclKind::Union(_) => false,
        TypeDeclKind::Unknown => false,
    }
}

fn tyref_is_copy_pod_value(ty: &TyRef, llbc: &Llbc, depth: usize) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| json_ty_is_copy_pod_value(node, llbc, depth))
}

pub(in crate::front::mir) fn adt_path_is_interior_mutable(path: &str) -> bool {
    path.contains("::sync::atomic::")
        || matches!(
            path.rsplit("::")
                .next()
                .unwrap_or(path)
                .split('<')
                .next()
                .unwrap_or(path),
            "UnsafeCell"
                | "Cell"
                | "RefCell"
                | "Mutex"
                | "RwLock"
                | "OnceLock"
                | "OnceCell"
                | "LazyCell"
                | "LazyLock"
        )
}

/// A Copy scalar: a Charon `Literal` integer, float, `bool`, or `char`.
/// Arrays, tuples, and named ADTs are not scalars even when they are Copy.
pub(in crate::front::mir) fn json_ty_is_copy_scalar(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(obj) = strip_ty_indirections(node, llbc).and_then(serde_json::Value::as_object) else {
        return false;
    };
    let Some(scalar) = obj.get("Scalar") else {
        return false;
    };
    if matches!(scalar.as_str(), Some("Bool" | "Char")) {
        return true;
    }
    let Some(scalar) = scalar.as_object() else {
        return false;
    };
    scalar.contains_key("Integer") || scalar.contains_key("Float")
}

pub(in crate::front::mir) fn json_ty_is_copy_scalar_or_thin_ptr(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    json_ty_is_copy_scalar(node, llbc) || json_ty_is_thin_pointer_element(node, llbc)
}

/// Compiler builtin `Clone` of a Copy scalar or a thin pointer
/// (`&T`, `&mut T`, `*const T`, `*mut T`, thin `Box<T>`).
/// `FunctionDesc.pycall` of that builtin is the word. A named ADT —
/// a `Copy` wrapper, a ZST, anything with its own `impl Clone` —
/// is not this: `ClassDesc.lookup` keeps the selected method.
pub(in crate::front::mir) fn json_ty_is_builtin_copy_clone(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    json_ty_is_copy_scalar_or_thin_ptr(node, llbc)
}

/// Whether a positive `impl Copy for Self` names this ADT.
/// `impl<T: Copy> Copy for Wrapper<T>` is that row. A negative impl
/// wins. Zero rows — a `Clone` struct that is not `Copy` — are not Copy.
fn adt_has_positive_copy_impl(llbc: &Llbc, adt_id: u64) -> bool {
    let Some(copy_id) = unique_trait_decl_id(llbc, "core::marker::Copy") else {
        return false;
    };
    let mut found = false;
    for row in llbc.trait_impls_of(copy_id) {
        let Some(self_ty) = row
            .get("impl_trait")
            .and_then(|impl_trait| impl_trait.get("generics"))
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
        else {
            continue;
        };
        let Some(self_id) = json_ty_adt_def_id(llbc, self_ty) else {
            continue;
        };
        if self_id != adt_id && !same_nominal_adt(llbc, self_id, adt_id) {
            continue;
        }
        if row.get("is_negative").and_then(serde_json::Value::as_bool) == Some(true) {
            return false;
        }
        found = true;
    }
    found
}

fn json_ty_peeled<'l>(
    node: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let node = strip_ty_indirections(node, llbc)?;
    type_node_peel_aliases(node, llbc)
}

fn transparent_scalar_registered(path: &str, llbc: &Llbc) -> bool {
    if llbc.transparent_scalar_kind(path).is_some() {
        return true;
    }
    let stripped = strip_crate_prefix(path);
    stripped != path && stripped.contains("::") && llbc.transparent_scalar_kind(&stripped).is_some()
}

/// `T: Copy` element of `<[T]>::to_vec` (`copy_nonoverlapping`).
/// The list item word is the value: a scalar, a thin raw pointer, a
/// shared reference to a sized pointee (the reference is copied, not
/// its referent), a fieldless `Copy` enum
/// (`IntegerRepr`), a registered or local `repr(transparent)` scalar
/// (`discover_transparent_scalar_kinds`), a compiler-`Copy` ZST that
/// is not an empty class instance, or a one-word `Copy` struct whose
/// unique non-ZST field is that integer
/// ([`one_word_copy_struct_item`], `rordereddict.py` `DICTENTRYARRAY`,
/// `rgc.ll_arraycopy` `copy_struct_item`). `&mut T` and `Box<T>` are
/// not. An interior-mutable type is not, even with a `Copy` impl row.
pub(in crate::front::mir) fn json_ty_is_copy_element_bitwise_to_vec(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    json_ty_copy_element_bitwise_to_vec(node, llbc, 0)
}

fn json_ty_copy_element_bitwise_to_vec(
    node: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(node) = json_ty_peeled(node, llbc) else {
        return false;
    };
    if type_node_is_thin_box(node, llbc) {
        return false;
    }
    if json_ty_is_copy_scalar(node, llbc) {
        return true;
    }
    if let Some(obj) = node.as_object() {
        if let Some(raw) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
            return raw
                .first()
                .is_some_and(|pointee| json_ty_is_statically_sized(pointee, llbc));
        }
        if let Some(refer) = obj.get("Ref") {
            let (inner, kind) = ref_inner_and_kind(refer);
            if json_ref_kind_is_mut(kind) {
                return false;
            }
            // The element is the reference: copying it keeps the same
            // referent (`rlist.py` `ll_copy`, `externalvsinternal`).
            return inner.is_some_and(|inner| json_ty_is_statically_sized(inner, llbc));
        }
        if obj.contains_key("Array") || obj.contains_key("Slice") || obj.contains_key("FnPtr") {
            return false;
        }
    }
    let ty = TyRef::Other(node.clone().into());
    if is_unit_type(&ty, llbc) {
        return true;
    }
    if tyref_is_tuple(&ty, llbc) {
        return false;
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    let path = td.item_meta.name_path_str();
    if adt_path_is_interior_mutable(path) {
        return false;
    }
    if path == "alloc::boxed::Box" || path == "alloc::vec::Vec" || path == "alloc::string::String" {
        return false;
    }
    if tyref_is_fieldless_enum_free(&ty, llbc) {
        return adt_has_positive_copy_impl(llbc, id);
    }
    if tyref_is_void_zst(&ty, llbc)
        && !tyref_keeps_empty_class_instance(&ty, llbc, no_tombstoned_leaves())
        && json_ty_is_compiler_copy(node, llbc)
    {
        return true;
    }
    if transparent_scalar_registered(path, llbc) && adt_has_positive_copy_impl(llbc, id) {
        return true;
    }
    if td.item_meta.is_local && td.is_repr_transparent() {
        return local_transparent_copy_word(td, llbc, depth);
    }
    one_word_copy_struct_item(node, llbc).is_some()
}

/// Local `repr(transparent)` wrapper whose one non-ZST field is a
/// concrete Copy scalar, or a concrete ADT that itself copies as a
/// word. A `TypeVar` field is not substituted here
/// (`discover_transparent_scalar_kinds` skips it).
fn local_transparent_copy_word(td: &TypeDecl, llbc: &Llbc, depth: usize) -> bool {
    if !adt_has_positive_copy_impl(llbc, td.def_id) {
        return false;
    }
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return false;
    };
    let Some((index, _)) = unique_nonzst_field(td, llbc) else {
        return false;
    };
    let Some(field) = fields.get(index) else {
        return false;
    };
    if tyref_is_type_parameter(&field.ty, llbc) {
        return false;
    }
    let Some(field_node) = tyref_node(&field.ty, llbc) else {
        return false;
    };
    let Some(field_node) = json_ty_peeled(field_node, llbc) else {
        return false;
    };
    if json_ty_is_copy_scalar(field_node, llbc) {
        return true;
    }
    if adt_node_def_id(field_node).is_some() {
        return json_ty_copy_element_bitwise_to_vec(field_node, llbc, depth + 1);
    }
    false
}

/// Whether `build_clone_shim` (`CloneShimBuilder`) emits a bitwise copy
/// of this type. A tuple is Copy when every element is. `&mut T`,
/// `Box<T>`, `Vec<T>`, and `String` are not. `PhantomData` and `()` are.
/// A named ADT is Copy only when a positive `impl Copy` names it
/// (`adt_has_positive_copy_impl`); a ZST is not Copy merely for being
/// zero-sized.
pub(in crate::front::mir) fn tyref_is_compiler_copy(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| json_ty_is_compiler_copy(node, llbc))
}

fn json_ty_is_compiler_copy(node: &serde_json::Value, llbc: &Llbc) -> bool {
    json_ty_is_compiler_copy_depth(node, llbc, 0)
}

fn json_ty_is_compiler_copy_depth(node: &serde_json::Value, llbc: &Llbc, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(node) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node.as_ref();
    if type_node_is_thin_box(node, llbc) {
        return false;
    }
    if json_ty_is_copy_scalar(node, llbc) {
        return true;
    }
    let ty = TyRef::Other(node.clone().into());
    if is_unit_type(&ty, llbc) {
        return true;
    }
    if let Some(obj) = node.as_object() {
        if let Some(refer) = obj.get("Ref") {
            let (inner, kind) = ref_inner_and_kind(refer);
            if json_ref_kind_is_mut(kind) {
                return false;
            }
            return inner.is_some_and(|inner| json_ty_is_statically_sized(inner, llbc));
        }
        if let Some(raw) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
            return raw
                .first()
                .is_some_and(|pointee| json_ty_is_statically_sized(pointee, llbc));
        }
        if obj.contains_key("Array") || obj.contains_key("Slice") || obj.contains_key("FnPtr") {
            return false;
        }
    }
    if tyref_is_tuple(&ty, llbc) {
        let mut idx = 0;
        loop {
            let Some(elem) = tyref_tuple_element(&ty, idx, llbc) else {
                return idx > 0;
            };
            let Some(elem_node) = tyref_node(&elem, llbc) else {
                return false;
            };
            if !json_ty_is_compiler_copy_depth(elem_node, llbc, depth + 1) {
                return false;
            }
            idx += 1;
        }
    }
    if let Some(path) = adt_node_name_path(node, llbc) {
        if path == "core::marker::PhantomData" {
            return true;
        }
        if path == "alloc::boxed::Box"
            || path == "alloc::vec::Vec"
            || path == "alloc::string::String"
        {
            return false;
        }
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    adt_has_positive_copy_impl(llbc, id)
}

/// Field word a Copy tuple's bitwise shim reuses. A positional integer
/// newtype is that word (`history.getkind` / `IntegerRepr.lowleveltype`)
/// even when a `Vec` of it is not `ll_copy`.
fn json_ty_copy_shim_reuses_word(node: &serde_json::Value, llbc: &Llbc) -> bool {
    if json_ty_is_copy_element_bitwise_to_vec(node, llbc) {
        return true;
    }
    let Some(node) = json_ty_peeled(node, llbc) else {
        return false;
    };
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    llbc.type_by_id(id)
        .is_some_and(|td| type_decl_is_by_value_integer_newtype(td, llbc))
}

fn clone_trait_method_index(llbc: &Llbc, trait_id: u64) -> Option<u64> {
    for idx in 0..64u64 {
        match llbc.trait_method_name(trait_id, idx) {
            Some("clone") => return Some(idx),
            Some(_) => continue,
            None => return None,
        }
    }
    None
}

/// `&T` for a field of type `T`. `Clone::clone` takes `&self`
/// (`ClassDesc.lookup`); the field value itself is owned.
/// `type Alias<Args> = Named<Args>` is that denoted class
/// (`Bookkeeper.getdesc`), not the alias spelling.
fn shared_borrow_tyref(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let inner = type_node_peel_aliases_subst(tyref_node(ty, llbc)?, llbc)?.into_owned();
    Some(TyRef::Other(
        serde_json::json!({"Ref": ["_", inner, "Shared"]}).into(),
    ))
}

/// Selected `impl Clone::clone`, plus the impl generics
/// [`trait_method_on_known_receiver`] reconstructs from `&Self`
/// (`ClassDesc.lookup` / `FunctionDesc.specialize`). Type variables in
/// the copied trait refs are replaced from those args
/// (`FunctionDesc.cachedgraph`). `None` when the impl is missing, the
/// body is not in this artefact, or the instantiation is not concrete.
fn clone_impl_call_target(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<(u64, Vec<String>, serde_json::Value)> {
    let trait_id = unique_trait_decl_id(llbc, "core::clone::Clone")?;
    let method_idx = clone_trait_method_index(llbc, trait_id)?;
    let recv = shared_borrow_tyref(ty, llbc)?;
    let payload = serde_json::json!([
        {
            "kind": {"Clause": {"Bound": [0, 0]}},
            "trait_decl_ref": {"skip_binder": {"id": trait_id}}
        },
        method_idx
    ]);
    let (fn_id, segments, mut generics) =
        trait_method_on_known_receiver(Some(&recv), &payload, llbc)?;
    let (types, const_generics) = crate::front::clause_spec::generic_args_lists(&generics);
    crate::front::clause_spec::substitute_type_vars(&mut generics, llbc, &types, &const_generics);
    crate::front::clause_spec::concrete_trait_refs_or_empty(&generics, llbc)?;
    crate::front::clause_spec::concrete_type_args(&generics, llbc)?;
    Some((fn_id, segments, generics))
}

/// How one field of a tuple `Clone` lowers.
///
/// `build_clone_shim` (`CloneShimBuilder`): a `Copy` tuple is a bitwise
/// copy and does not call field `Clone`. Otherwise `tuple_like_shim`
/// calls `Clone::clone` on every field. `Vec<T>` is `rlist.py` `ll_copy`
/// only when [`json_ty_is_copy_element_bitwise_to_vec`] holds; any other
/// `Vec` declines the tuple (`copy_nonoverlapping` of an instance
/// pointer aliases, `InstanceRepr.new_instance`).
pub(in crate::front::mir) enum TupleFieldClone {
    ListCopy,
    NestedTuple,
    ReuseWord,
    CallClone {
        fun_decl_id: u64,
        /// Monomorphic path (`FunctionDesc.pycall`). A generic names
        /// `FunctionDesc.cachedgraph` instead.
        segments: Vec<String>,
        /// Impl generics reconstructed from the field type
        /// (`FunctionDesc.specialize`).
        generics: serde_json::Value,
    },
}

/// `None` declines the whole tuple before any op is emitted.
pub(in crate::front::mir) fn tuple_field_clone_plan(
    field_ty: &TyRef,
    parent_is_copy: bool,
    llbc: &Llbc,
) -> Option<TupleFieldClone> {
    if tyref_is_vec_value(field_ty, llbc) {
        if tyref_vec_clone_is_ll_copy(field_ty, llbc) {
            return Some(TupleFieldClone::ListCopy);
        }
        return None;
    }
    if tyref_is_tuple(field_ty, llbc) {
        return Some(TupleFieldClone::NestedTuple);
    }
    let node = strip_ty_indirections(tyref_node(field_ty, llbc)?, llbc)?;
    if json_ty_is_builtin_copy_clone(node, llbc) {
        return Some(TupleFieldClone::ReuseWord);
    }
    if parent_is_copy && json_ty_copy_shim_reuses_word(node, llbc) {
        return Some(TupleFieldClone::ReuseWord);
    }
    if !parent_is_copy
        && let Some((fun_decl_id, segments, generics)) = clone_impl_call_target(field_ty, llbc)
    {
        return Some(TupleFieldClone::CallClone {
            fun_decl_id,
            segments,
            generics,
        });
    }
    None
}

pub(in crate::front::mir) fn tyref_peel_one_ref_node<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let pointee = node
        .as_object()?
        .get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))?;
    strip_ty_indirections(pointee, llbc)
}

pub(in crate::front::mir) fn tyref_peel_one_raw_ptr_node<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let pointee = node
        .as_object()?
        .get("RawPtr")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())?;
    strip_ty_indirections(pointee, llbc)
}

/// One RawPtr layer after following `type T = U` (`TypeDeclKind::Alias`).
///
/// Call sites name the alias Adt, not `U`. VOIDP / VOIDPP dests spelled
/// `type HKEY = *mut c_void` have to see the RawPtr before
/// [`tyref_is_raw_c_void_ptr`] can stamp `rffi.py` `VOIDP`. GCREF is the
/// same Alias shape (`type GCREF = *mut GCREFOpaque`); dest overlay and
/// [`tyref_is_raw_pointer`] keep the strip-only peel so that word stays
/// `llmemory.GCREF`.
pub(in crate::front::mir) fn tyref_peel_one_raw_ptr_through_aliases<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let node = type_node_peel_aliases(tyref_node(ty, llbc)?, llbc)?;
    let pointee = node
        .as_object()?
        .get("RawPtr")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())?;
    type_node_peel_aliases(pointee, llbc)
}

/// `MutRef<T>` is the cell a GC reference occupies for an `&mut` borrow.
/// The callee writes the field, so the post-call read is not the pre-call
/// SSA value. `optimizeopt/virtualize.py` removes the cell once the callee
/// is inlined; this pass must leave the constructor.
pub(crate) fn is_mut_ref_cell_name(name: &str) -> bool {
    name.starts_with("MutRef<")
}

/// A GC reference behind `&mut` lives in a one-field GC cell for the
/// duration of the borrow. Copy-in/copy-out is exact because the borrow
/// is exclusive and does not outlive the call. Raw memory cannot hold a
/// GC reference.
///
/// The pointee has to lower to `ValueType::Ref`, and it has to be a thin
/// pointer (raw, borrowed, or a transparent newtype of one) whose target
/// also lowers to `Ref`.
pub(in crate::front::mir) fn mut_ref_cell_root_of(
    pointee: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    if !matches!(
        tyref_to_value_type_with(
            pointee,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields
        ),
        ValueType::Ref(_)
    ) {
        return None;
    }
    if !gc_ref_pointer(
        pointee,
        llbc,
        tombstoned,
        gc_struct_ids,
        0,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return None;
    }
    Some(format!("MutRef<{}>", tyref_to_ast_string(pointee, llbc)))
}

pub(in crate::front::mir) fn gc_ref_pointer(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    depth: usize,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    if depth > 4 {
        return false;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    // Core pointer wrappers may be Opaque without layout rows. Their
    // pointee still follows the same pointer-word lowering as a field
    // (`rclass.py` `InstanceRepr`, `history.py` `getkind`). An owning Box
    // is the raw allocation pointer, not `Ptr(GcStruct)` merely because its
    // payload has ref kind (`lltype.py` `Struct`, `history.py` `getkind`).
    // The thin-Box test reads the same substituted peel as
    // `one_level_pointer_pointee`: `type Owned<T> = Box<T>` at a sized
    // `T` is an owning Box too.
    let thin_box = type_node_peel_aliases_subst(node, llbc)
        .is_some_and(|peeled| type_node_is_thin_box(peeled.as_ref(), llbc));
    if let Some(target) = (!thin_box)
        .then(|| one_level_pointer_pointee(node, llbc))
        .flatten()
        .map(std::borrow::Cow::into_owned)
    {
        let Ok(target_ty) = serde_json::from_value::<TyRef>(target) else {
            return false;
        };
        return matches!(
            tyref_to_value_type_with(
                &target_ty,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            ),
            ValueType::Ref(_)
        );
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(decl) = llbc.type_by_id(id) else {
        return false;
    };
    // An imported `repr(transparent)` pointer handle has no field
    // list (`TypeDeclKind::Opaque`). `apply_published_structs` copies
    // the defining crate's field list onto that import and sets
    // `published_struct_copy`; call routing still treats the decl as
    // the Opaque import. One pointer word that is not a linked scalar
    // is the same GC handle (`opaque_pointer_handle`).
    if matches!(decl.kind, TypeDeclKind::Opaque) || decl.published_struct_copy {
        if opaque_pointer_handle(decl, llbc) {
            return true;
        }
        if matches!(decl.kind, TypeDeclKind::Opaque) {
            return false;
        }
        // Published copy whose layout did not keep `repr.transparent`:
        // the copied field list is the handle.
        let TypeDeclKind::Struct(fields) = &decl.kind else {
            return false;
        };
        return fields.len() == 1
            && fields.first().is_some_and(|field| {
                gc_ref_pointer(
                    &field.ty,
                    llbc,
                    tombstoned,
                    gc_struct_ids,
                    depth + 1,
                    raw_alloc_flavor_structs,
                    struct_fields,
                )
            });
    }
    if !decl.is_repr_transparent() {
        return false;
    }
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return false;
    };
    let field = if let Some((index, _)) = transparent_nonzst_field(decl, llbc) {
        fields.get(index)
    } else if fields.len() == 1 {
        fields.first()
    } else {
        None
    };
    field.is_some_and(|field| {
        gc_ref_pointer(
            &field.ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            depth + 1,
            raw_alloc_flavor_structs,
            struct_fields,
        )
    })
}

pub(in crate::front::mir) fn pointer_target_json(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Option<&serde_json::Value> {
    if let Some(target) = obj
        .get("RawPtr")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    {
        return Some(target);
    }
    obj.get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))
}

pub(in crate::front::mir) fn tyref_mut_ref_pointee(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let reference = node.as_object()?.get("Ref")?.as_array()?;
    if reference.get(2)?.as_str() != Some("Mut") {
        return None;
    }
    serde_json::from_value(reference.get(1)?.clone()).ok()
}

pub(in crate::front::mir) fn tyref_is_nested_mut_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_mut_ref_pointee(ty, llbc)
        .and_then(|pointee| tyref_mut_ref_pointee(&pointee, llbc))
        .is_some()
}

/// `&mut T` occupies a MutRef cell when `T` is a GC pointer.
/// Shared by callee input seeding (`gc_mut_ref_param_locals`), caller
/// wrapping (`gc_mut_ref_signature`), and Method routing
/// (`impl_method_owner`). A leftover remaining-pointer binding is
/// `InteriorPtrRepr` on the live `FieldInterior` (`rptr.py`
/// `InteriorPtrRepr.__init__`); this predicate still names `&mut T` of
/// a GC payload, including `&mut *mut T` when `*mut T` is that payload.
///
/// A reborrow `&mut &mut T` of an existing GC-reference carrier keeps the
/// inner `MutRef<T>` cell. Peel a bounded number of mutable layers so aliases
/// cannot make the type walk cycle.
///
/// `*mut GCREF` / `&mut GCREF` is a pointer to a GCREF *slot*:
/// `classify_gc_mut_ref_arg` wraps that argument as the cell
/// (`collect_and_reserve` traces `*root`).
pub(in crate::front::mir) fn tyref_gc_mut_ref_cell_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    let mut current = ty.clone();
    let mut root = None;
    for _ in 0..8 {
        let Some(pointee) = tyref_mut_ref_pointee(&current, llbc) else {
            break;
        };
        if let Some(cell) = mut_ref_cell_root_of(
            &pointee,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ) {
            root = Some(cell);
        }
        current = pointee;
    }
    root.or_else(|| tyref_gcref_slot_cell_root(ty, llbc))
}

/// One pointer onto a GCREF word: `*mut GCREF`, `&mut GCREF`. The word
/// lives in the cell's `value` field; a residual that takes the slot
/// receives the cell (`collect_and_reserve` traces `*root`). The GCREF
/// spelling itself (`tyref_is_gcref_spelling`) is the payload, not the
/// slot.
pub(in crate::front::mir) fn tyref_gcref_slot_cell_root(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    if tyref_is_gcref_spelling(ty, llbc) {
        return None;
    }
    let node = tyref_node(ty, llbc)?;
    let pointee = one_level_pointer_pointee(node, llbc)?;
    if !fn_ptr_pointee_is_gcref(pointee.as_ref(), llbc) {
        return None;
    }
    Some(format!(
        "MutRef<{}>",
        tyref_to_ast_string(&TyRef::Other(pointee.into_owned().into()), llbc)
    ))
}

pub(in crate::front::mir) fn tyref_is_type_var(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| node.get("TypeVar").is_some())
}

/// `dont_look_inside` is the harvested set: owner-qualified when
/// `name_path` collides across impls (`llbc_hints::fun_decl_hint_keys`).
pub(in crate::front::mir) fn fun_decl_is_dont_look_inside(
    llbc: &Llbc,
    fd: &FunDecl,
    dont_look_inside: &std::collections::HashSet<String>,
) -> bool {
    crate::front::llbc_hints::fun_decl_has_harvested_hint(llbc, fd, dont_look_inside)
        || fun_decl_is_translator_residual(llbc, fd)
}

/// Translator-side residual whose body the frontend must not copy
/// (`error.py` `pin` / `shadowstack.py` `push_roots`). `PyError::pin`
/// is `#[inline(always)]`; harvest never sees a Call, and
/// `enqueue_spec` of an impl method would still copy the body
/// (`desugar/call.rs`). Residualize so HOST_ENV `error.pin` fires.
pub(in crate::front::mir) fn fun_decl_is_translator_residual(llbc: &Llbc, fd: &FunDecl) -> bool {
    if fun_decl_path_is_pyerror_pin(fd.item_meta.name_path_str()) {
        return true;
    }
    if let Some((owner, leaf)) = impl_method_owner_for_fundecl(llbc, fd)
        && leaf == "pin"
        && (owner.contains("PyError") || owner.contains("error"))
    {
        return true;
    }
    false
}

/// `pyre_interpreter::error::<Impl>::pin` / `error::PyError::pin`.
/// Leaf `pin` only: `pin_root` / `pin_roots` / `pin_free_builtin_ord`
/// stay look-inside.
pub(in crate::front::mir) fn fun_decl_path_is_pyerror_pin(path: &str) -> bool {
    let leaf = path.rsplit("::").next().unwrap_or("");
    leaf == "pin" && (path.contains("error") || path.contains("PyError"))
}

#[cfg(test)]
mod translator_residual_path_tests {
    use super::fun_decl_path_is_pyerror_pin;

    #[test]
    fn pyerror_pin_paths_match_and_pin_root_does_not() {
        for path in [
            "pyre_interpreter::error::<Impl>::pin",
            "error::PyError::pin",
            "pyre_interpreter::error::PyError::pin",
        ] {
            assert!(fun_decl_path_is_pyerror_pin(path), "{path}");
        }
        for path in [
            "pyre_object::gc_roots::pin_root",
            "gc_roots::pin_roots",
            "descroperation::pin_free_builtin_ord",
            "error::set_kind",
        ] {
            assert!(!fun_decl_path_is_pyerror_pin(path), "{path}");
        }
    }
}

/// A callee reached through its native ABI. It has no graph anywhere in
/// the loaded corpus, or its path is in `dont_look_inside`. This is
/// `call.py` `CallControl.guess_call_kind`: a direct call is residual when
/// its funcobj has no graph, or when policy refuses to look inside it.
pub(in crate::front::mir) fn fun_decl_is_residual(
    llbc: &Llbc,
    fd: &FunDecl,
    dont_look_inside: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    fun_decl_is_dont_look_inside(llbc, fd, dont_look_inside)
        || !fun_decl_has_body_in_loaded_crate(fd, struct_fields, llbc)
}

// Traversing `Deref` reaches the pointed-to target rather than the
// containing tuple's own slots (`rpython/rtyper/rptr.py` `PtrRepr.rtype_setattr`
// and `rpython/rtyper/rtuple.py` `TupleRepr.getitem_internal`), so writes
// through a captured pointer (`(*args.0).f = v`) must not invalidate the
// containing `Args` tuple.
fn place_direct_root_local(place: &Place) -> Option<usize> {
    let mut cur = place;
    loop {
        match &cur.kind {
            PlaceKind::Local(local) => return Some(*local as usize),
            PlaceKind::Projection(inner, elem) => {
                if matches!(elem, ProjectionElem::Atom(atom) if atom == "Deref") {
                    return None;
                }
                cur = inner;
            }
            _ => return None,
        }
    }
}

// Writes through `(*args.0).f` mutate the pointed-to target and keep the
// containing tuple valid, whereas bare `*args.0 = v` or `Call { dest: *args.0 }`
// overwrites the captured slot itself and must invalidate `args`.
fn place_invalidates_args_tuple(place: &Place) -> Option<usize> {
    if let Some(local) = place_direct_root_local(place) {
        return Some(local);
    }
    if let PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) = &place.kind
        && atom == "Deref"
    {
        return place_direct_root_local(inner);
    }
    None
}

fn stmt_writes_local(stmt: &majit_charon_reader::ullbc::Statement, target_local: usize) -> bool {
    matches!(
        stmt.stmt_kind_ref(),
        Ok(StmtKind::Assign(place, _)) if place_direct_root_local(&place) == Some(target_local)
    )
}

fn term_writes_local(bb: &BasicBlock, llbc: &Llbc, target_local: usize) -> bool {
    matches!(
        bb.term_ref(llbc),
        Ok(TermKind::Call { call, .. }) if place_direct_root_local(&call.dest) == Some(target_local)
    )
}

/// True when `target_local` can be written along a CFG execution path strictly
/// after `def_stmt_idx` in `def_bb` and reaching the terminator of `call_bb`
/// without re-executing `def_stmt_idx`. Assignments before `def_bb:def_stmt_idx`,
/// after the call, or on unrelated branches return `false` (`rtuple.py`
/// `TupleRepr.newtuple` captures construction-time values).
pub(in crate::front::mir) fn local_written_between_tuple_def_and_call(
    body: &Unstructured,
    llbc: &Llbc,
    def_bb: usize,
    def_stmt_idx: usize,
    call_bb: usize,
    target_local: usize,
) -> bool {
    use crate::front::mir::desugar::callee::mir_successor_ids;

    let blocks = body.body();
    let n = blocks.len();
    if def_bb >= n || call_bb >= n {
        return false;
    }
    if def_bb == call_bb {
        return blocks[def_bb]
            .statements
            .iter()
            .skip(def_stmt_idx + 1)
            .any(|stmt| stmt_writes_local(stmt, target_local));
    }

    let mut preds = vec![Vec::<usize>::new(); n];
    for (b, block) in blocks.iter().enumerate() {
        for succ in mir_successor_ids(llbc, block) {
            if succ < n {
                preds[succ].push(b);
            }
        }
    }

    let mut reaches_call = vec![false; n];
    reaches_call[call_bb] = true;
    let mut work = vec![call_bb];
    while let Some(u) = work.pop() {
        for &p in &preds[u] {
            if p != def_bb && !reaches_call[p] {
                reaches_call[p] = true;
                work.push(p);
            }
        }
    }

    let def_succs: Vec<usize> = mir_successor_ids(llbc, &blocks[def_bb])
        .into_iter()
        .filter(|&s| s < n)
        .collect();
    if !def_succs.iter().any(|&s| reaches_call[s]) {
        return false;
    }

    if blocks[def_bb]
        .statements
        .iter()
        .skip(def_stmt_idx + 1)
        .any(|stmt| stmt_writes_local(stmt, target_local))
        || term_writes_local(&blocks[def_bb], llbc, target_local)
    {
        return true;
    }

    let mut reachable_from_def = vec![false; n];
    let mut fwd = Vec::new();
    for s in def_succs {
        if s != def_bb && !reachable_from_def[s] {
            reachable_from_def[s] = true;
            fwd.push(s);
        }
    }
    while let Some(u) = fwd.pop() {
        for s in mir_successor_ids(llbc, &blocks[u]) {
            if s < n && s != def_bb && !reachable_from_def[s] {
                reachable_from_def[s] = true;
                fwd.push(s);
            }
        }
    }

    let call_bb_in_cycle = mir_successor_ids(llbc, &blocks[call_bb])
        .into_iter()
        .any(|s| s < n && reaches_call[s]);

    for (b, block) in blocks.iter().enumerate() {
        if !(reachable_from_def[b] && reaches_call[b]) {
            continue;
        }
        if block
            .statements
            .iter()
            .any(|stmt| stmt_writes_local(stmt, target_local))
        {
            return true;
        }
        if (b != call_bb || call_bb_in_cycle) && term_writes_local(block, llbc, target_local) {
            return true;
        }
    }
    false
}

/// Unique defining site and operands of a tuple local passed as argument 1 of
/// `FnOnce::call_once`, `FnMut::call_mut`, or `Fn::call`.
#[derive(Clone)]
pub(in crate::front::mir) struct FnFamilyArgsTupleDef {
    pub(in crate::front::mir) def_bb: usize,
    pub(in crate::front::mir) def_stmt_idx: usize,
    pub(in crate::front::mir) operands: Vec<Operand>,
}

/// Dense, per-local definition site and operands of a tuple that is passed as
/// argument 1 of `FnOnce::call_once`, `FnMut::call_mut`, or `Fn::call`.
/// A non-Args local is `None`. Multiple assignments, projected field writes,
/// or call destinations directly overwriting the tuple local fail closed to `None`.
pub(in crate::front::mir) fn fn_family_args_tuple_defs(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<Option<FnFamilyArgsTupleDef>> {
    let mut args_locals = std::collections::HashSet::new();
    for block in body.body() {
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        if !regular_call_is_fn_family(reg, llbc) || call.args.len() != 2 {
            continue;
        }
        if let Some(local) = operand_local(call.args.get(1)) {
            args_locals.insert(local);
        }
    }

    let mut found: Vec<Option<FnFamilyArgsTupleDef>> = vec![None; body.locals.locals.len()];
    let mut conflicted = vec![false; body.locals.locals.len()];
    for (bb_idx, block) in body.body().iter().enumerate() {
        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Some(local) = place_invalidates_args_tuple(&place) else {
                continue;
            };
            if !args_locals.contains(&local) {
                continue;
            }
            if !matches!(place.kind, PlaceKind::Local(_)) {
                conflicted[local] = true;
                found[local] = None;
                continue;
            }
            if found[local].is_some() {
                conflicted[local] = true;
                found[local] = None;
                continue;
            }
            if conflicted[local] {
                continue;
            }
            let Rvalue::Aggregate(kind, operands) = rvalue else {
                conflicted[local] = true;
                continue;
            };
            if aggregate_kind_is_tuple(kind) {
                found[local] = Some(FnFamilyArgsTupleDef {
                    def_bb: bb_idx,
                    def_stmt_idx: stmt_idx,
                    operands: operands.clone(),
                });
            } else {
                conflicted[local] = true;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && let Some(local) = place_invalidates_args_tuple(&call.dest)
            && args_locals.contains(&local)
        {
            conflicted[local] = true;
            found[local] = None;
        }
    }
    found
}

/// Dense, per-local copy of the operands used to build a tuple that is passed
/// as argument 1 of `FnOnce::call_once`, `FnMut::call_mut`, or `Fn::call`.
/// A non-Args local is `None`. Multiple assignments, projected field writes,
/// or call destinations directly overwriting the tuple local fail closed to `None`.
pub(in crate::front::mir) fn fn_family_args_tuple_operands(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<Option<Vec<Operand>>> {
    fn_family_args_tuple_defs(body, llbc)
        .into_iter()
        .map(|def| def.map(|d| d.operands))
        .collect()
}

/// The positional `Args` parameter of a closure body implementing one of the
/// three Fn-family traits. Rust's generated body has `self` at local 1 and
/// `tupled_args` at local 2. Validate both the trait identity and tuple type;
/// a coincidentally named ordinary function is not accepted.
pub(in crate::front::mir) fn closure_args_tuple_param_local(
    locals: &majit_charon_reader::ullbc::Locals,
    llbc: &Llbc,
    trait_impl_id: Option<u64>,
) -> Option<usize> {
    let impl_id = trait_impl_id?;
    let trait_id = llbc
        .trait_impls_raw()
        .get(impl_id as usize)?
        .get("impl_trait")?
        .get("id")?
        .as_u64()?;
    let path = llbc.trait_by_id(trait_id)?.item_meta.name_path();
    if !matches!(
        path.as_str(),
        "core::ops::function::FnOnce" | "core::ops::function::FnMut" | "core::ops::function::Fn"
    ) {
        return None;
    }
    let local = locals.locals.get(2)?;
    let args_ty = resolve_fn_family_args_ty(&local.ty, llbc, Some(impl_id))
        .unwrap_or_else(|| local.ty.clone());
    tyref_is_tuple(&args_ty, llbc).then_some(2)
}

fn projected_closure_args_item<'a>(
    rvalue: &'a Rvalue,
    args_local: usize,
    llbc: &Llbc,
) -> Option<&'a Place> {
    let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = rvalue else {
        return None;
    };
    let PlaceKind::Projection(inner, ProjectionElem::Tagged(field)) = &src.kind else {
        return None;
    };
    if field.get("Field").is_none() || !tyref_is_tuple(&inner.ty, llbc) {
        return None;
    }
    matches!(inner.kind, PlaceKind::Local(local) if local as usize == args_local).then_some(src)
}

pub(in crate::front::mir) fn gc_mut_ref_param_locals(
    body: &Unstructured,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    self_dont_look_inside: bool,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
    trait_impl_id: Option<u64>,
) -> std::collections::HashSet<usize> {
    // A `dont_look_inside` body is called through the same raw-word ABI
    // its residual callers use, so its parameters are not cells.
    if self_dont_look_inside {
        return std::collections::HashSet::new();
    }
    let locals = &body.locals;
    let mut params = std::collections::HashSet::new();
    let arg_count = locals.arg_count as usize;
    for index in 1..=arg_count {
        let Some(local) = locals.locals.get(index) else {
            continue;
        };
        if tyref_gc_mut_ref_cell_root(
            &local.ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )
        .is_some()
        {
            params.insert(index);
        }
    }

    let Some(args_local) = closure_args_tuple_param_local(locals, llbc, trait_impl_id) else {
        return params;
    };
    for block in body.body() {
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest_local) = dest.kind else {
                continue;
            };
            let Some(src) = projected_closure_args_item(rvalue, args_local, llbc) else {
                continue;
            };
            if tyref_gc_mut_ref_cell_root(
                &src.ty,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            )
            .is_some()
            {
                params.insert(dest_local as usize);
            }
        }
    }
    params
}

/// `Option<&mut T>` occupies a MutRef cell in its Some payload when `T`
/// is a GC pointer. The Option itself is not a cell:
/// [`tyref_gc_mut_ref_cell_root`] / [`gc_mut_ref_param_root`] name `&mut T`.
/// A remaining-pointer payload (`Option<&mut *mut T>`) is
/// `InteriorPtrRepr`, not a cell (`rptr.py` `InteriorPtrRepr.__init__`).
pub(in crate::front::mir) fn tyref_option_gc_mut_ref_cell_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    if tyref_option_remaining_pointer_slot(ty, llbc) {
        return None;
    }
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc)?;
    tyref_gc_mut_ref_cell_root(
        &payload,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    )
}

/// Input stamp of a MutRef cell parameter.
///
/// `&mut T` is `MutRef<T>` (`can_be_None=false`). `Option<&mut T>` is the
/// same cell, nullable: `SomeInstance.__init__(can_be_None)` (`model.py`).
/// The Option word is the cell `expand_pop_roots` (`shadowcolor.py`)
/// writes through. Returns `(value_root, class_root)`.
pub(in crate::front::mir) fn gc_mut_ref_input_stamp(
    ty: &TyRef,
    index: usize,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
    gc_mut_ref_option_params: &std::collections::HashSet<usize>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<(String, String)> {
    if gc_mut_ref_params.contains(&index) {
        let root = tyref_gc_mut_ref_cell_root(
            ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )?;
        return Some((root.clone(), root));
    }
    if gc_mut_ref_option_params.contains(&index) {
        let root = tyref_option_gc_mut_ref_cell_root(
            ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )?;
        return Some((root.clone(), format!("Option<{root}>")));
    }
    None
}

/// Raw `*T` / borrowed `&T` / `&mut T`. A by-value GC ADT is not a
/// pointer; `pointer_target_json` names only those wrappers.
pub(in crate::front::mir) fn tyref_is_raw_or_borrowed_pointer(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(|node| node.as_object())
        .and_then(pointer_target_json)
        .is_some()
}

/// Parameter locals declared `Option<&mut T>` whose payload would occupy
/// a MutRef cell. Sibling of [`gc_mut_ref_param_locals`]: members stay
/// Option-typed so [`gc_mut_ref_param_root`] keeps naming only `&mut T`.
pub(in crate::front::mir) fn gc_mut_ref_option_param_locals(
    body: &Unstructured,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    self_dont_look_inside: bool,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
    trait_impl_id: Option<u64>,
) -> std::collections::HashSet<usize> {
    if self_dont_look_inside {
        return std::collections::HashSet::new();
    }
    let locals = &body.locals;
    let mut params = std::collections::HashSet::new();
    let arg_count = locals.arg_count as usize;
    for index in 1..=arg_count {
        let Some(local) = locals.locals.get(index) else {
            continue;
        };
        if tyref_option_gc_mut_ref_cell_root(
            &local.ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        )
        .is_some()
        {
            params.insert(index);
        }
    }

    let Some(args_local) = closure_args_tuple_param_local(locals, llbc, trait_impl_id) else {
        return params;
    };
    for block in body.body() {
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest_local) = dest.kind else {
                continue;
            };
            let Some(src) = projected_closure_args_item(rvalue, args_local, llbc) else {
                continue;
            };
            if tyref_option_gc_mut_ref_cell_root(
                &src.ty,
                llbc,
                tombstoned,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            )
            .is_some()
            {
                params.insert(dest_local as usize);
            }
        }
    }
    params
}

pub(in crate::front::mir) fn borrow_kind_is_exclusive(kind: &serde_json::Value) -> bool {
    match kind.as_str() {
        Some("Mut" | "TwoPhaseMut") => true,
        Some(_) => false,
        None => kind
            .as_object()
            .is_some_and(|obj| obj.contains_key("Mut") || obj.contains_key("TwoPhaseMut")),
    }
}

/// Charon `BorrowKind::Shared`. Exclusive kinds stay on the address path.
pub(in crate::front::mir) fn borrow_kind_is_shared(kind: &serde_json::Value) -> bool {
    match kind.as_str() {
        Some("Shared") => true,
        Some(_) => false,
        None => kind
            .as_object()
            .is_some_and(|obj| obj.contains_key("Shared")),
    }
}

pub(in crate::front::mir) fn gc_mut_ref_not_whole_local() -> LowerError {
    LowerError::Unsupported(
        "mutable borrow of a GC reference that is not a whole local".to_string(),
    )
}

pub(in crate::front::mir) enum GcMutRefArg {
    WholeLocal(usize),
    CellParam(usize),
    /// Field or array element: copy-in is `getfield` / `getarrayitem`,
    /// copy-out is `setfield` / `setarrayitem`.
    Place(Place),
    /// Projected tuple field that already stores a `MutRef` cell
    /// (`rpython/rtyper/rtuple.py` `TupleRepr.getitem_internal`).
    CellPlace(Place),
}

pub(in crate::front::mir) enum GcMutRefCopy {
    Local {
        cell: Variable,
        root: String,
        local: usize,
    },
    Place {
        cell: Variable,
        root: String,
        place: Place,
    },
}

pub(in crate::front::mir) fn path_names_decl(decl_path: &str, segments: &[String]) -> bool {
    if segments.is_empty() {
        return false;
    }
    let joined = segments.join("::");
    if joined == decl_path {
        return true;
    }
    // A bare leaf (`new`, `get`) collides across decls. A module segment
    // keeps the name on this decl.
    joined.contains("::")
        && (decl_path.ends_with(&format!("::{joined}"))
            || joined.ends_with(&format!("::{decl_path}")))
}

/// The pointee of `&self` for `Clone::clone`, or the type itself when the
/// argument is already a by-value Copy scalar / thin pointer.
pub(in crate::front::mir) fn tyref_clone_pointee_node<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    tyref_peel_one_ref_node(ty, llbc).or_else(|| strip_ty_indirections(tyref_node(ty, llbc)?, llbc))
}

pub(in crate::front::mir) fn tyref_is_copy_scalar_or_thin_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .is_some_and(|node| json_ty_is_copy_scalar_or_thin_ptr(node, llbc))
}

pub(in crate::front::mir) fn tyref_is_char(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .is_some_and(|node| {
            let Some(lit) = node.as_object().and_then(|o| o.get("Scalar")) else {
                return false;
            };
            lit.as_str() == Some("Char") || lit.as_object().is_some_and(|o| o.contains_key("Char"))
        })
}

/// Needle of `str::contains<P>` after Pattern monomorphisation.
pub(in crate::front::mir) enum StrContainsNeedleKind {
    /// `char`, including a utf8iter code-point Variable still typed as `char`.
    Char,
    /// `&str` / `&String` / string-family.
    Str,
}

/// `str::contains<P>`'s monomorphised Pattern type `P`.
///
/// Charon `--monomorphize` copies the instance arguments onto the call
/// (`RegularCall::take_instance_arguments`); the FunDecl Instantiated
/// segment is the fallback when the call's `types` list is empty.
pub(in crate::front::mir) fn str_contains_pattern_generic(
    reg: &RegularCall,
    llbc: &Llbc,
) -> Option<TyRef> {
    let from_call = reg
        .generics
        .get("types")
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
        .cloned();
    let from_decl = match &reg.kind {
        CallKind::Fun(FunId::Regular { id }) => llbc
            .fn_by_id(*id)
            .and_then(|fd| fd.item_meta.instantiation())
            .and_then(|inst| inst.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
            .cloned(),
        _ => None,
    };
    let raw = from_call.or(from_decl)?;
    Some(serde_json::from_value(raw.clone()).unwrap_or_else(|_| TyRef::Other(raw.into())))
}

/// `{"Scalar": {"Integer": …}}` after stripping `&T` / `*T`.
/// utf8iter yields a nonneg SomeInteger code point for `str::chars`.
pub(in crate::front::mir) fn tyref_is_integer_scalar(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(|node| node.as_object()?.get("Scalar"))
        .and_then(serde_json::Value::as_object)
        .is_some_and(|scalar| scalar.contains_key("Integer"))
}

pub(in crate::front::mir) fn json_ty_literal_byte_size(node: &serde_json::Value) -> Option<i64> {
    let lit = node.as_object()?.get("Scalar")?;
    if lit.as_str() == Some("Bool") {
        return Some(1);
    }
    if lit.as_str() == Some("Char") {
        return Some(4);
    }
    let lit = lit.as_object()?;
    if lit.contains_key("Bool") {
        return Some(1);
    }
    if lit.contains_key("Char") {
        return Some(4);
    }
    let word = crate::layout::target_word_size() as i64;
    if let Some(int) = lit.get("Integer").and_then(serde_json::Value::as_object) {
        let atom = int
            .get("Signed")
            .or_else(|| int.get("Unsigned"))
            .and_then(serde_json::Value::as_str);
        if let Some(atom) = atom {
            return Some(match atom {
                "U8" | "I8" => 1,
                "U16" | "I16" => 2,
                "U32" | "I32" => 4,
                "U64" | "I64" => 8,
                "U128" | "I128" => 16,
                "Usize" | "Isize" => word,
                _ => return None,
            });
        }
    }
    match lit.get("Float").and_then(serde_json::Value::as_str) {
        Some("F32") => Some(4),
        Some("F64") => Some(8),
        _ => None,
    }
}

pub(in crate::front::mir) fn json_ty_byte_size(
    node: &serde_json::Value,
    llbc: &Llbc,
) -> Option<i64> {
    let node = strip_ty_indirections(node, llbc)?;
    if json_ty_peels_to_thin_pointer(node, llbc) {
        return Some(crate::layout::target_word_size() as i64);
    }
    if let Some(size) = json_ty_literal_byte_size(node) {
        return Some(size);
    }
    let adt = inline_adt_def_id(node)?;
    let target = std::env::var("TARGET").unwrap_or_default();
    let decl = llbc.type_by_id(adt)?;
    // Enumeration treats AbsentOnTarget as no layout. A resolved target
    // size still wins; `layout_for_target` drops the whole layout when a
    // field offset is still a deduplicated expression, so `size_align`
    // answers `<*const T>::add`.
    if let Some(size) =
        harvest_layout_for_target(decl, llbc, &target).and_then(|layout| layout.size)
    {
        return Some(size as i64);
    }
    if let Some(size) = harvest_size_align_for_target(decl, llbc, &target).and_then(|(s, _)| s) {
        return Some(size as i64);
    }
    // Generic `repr(C)` Adt: Charon leaves size/offsets as OffsetOf.
    // Walk declaration order with the node's type arguments
    // (`instantiated_field_size_align` / `llmemory.sizeof` after subst).
    super::consteval::instantiated_field_size_align(llbc, node, &[], &[], 0)
        .map(|(size, _)| size as i64)
}

/// Immediate pointee of a thin pointer is a declared-GC ADT
/// (`history.getkind` of `Ptr(TO)` follows `TO._gckind`). A pointer to
/// a GCREF stays a raw address: that pointee is itself a pointer, not
/// an ADT.
pub(in crate::front::mir) fn json_ty_thin_ptr_pointee_is_declared_gc(
    node: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> bool {
    let pointee_level = one_level_pointer_pointee(node, llbc);
    let Some(level) = pointee_level.as_deref() else {
        return false;
    };
    let peeled = type_node_peel_aliases_subst(level, llbc);
    let Some(pointee) = peeled
        .as_deref()
        .and_then(|p| strip_ty_indirections(p, llbc))
    else {
        return false;
    };
    let Some(sid) = declared_adt_struct_id(pointee, llbc) else {
        return false;
    };
    let name = adt_node_def_id(pointee)
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| strip_crate_prefix(&td.item_meta.name_path()))
        .unwrap_or_default();
    struct_id_is_declared_gc(gc_struct_ids, sid, &name)
}

pub(in crate::front::mir) fn json_ty_raw_store_descr(
    node: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
) -> Option<(ValueType, usize, bool)> {
    let node = strip_ty_indirections(node, llbc)?;
    // A GCREF is not a raw-store word (`rewrite_op_raw_store` refuses
    // kind `'r'`). The pointee's `GcType` seed is the gckind.
    if json_ty_thin_ptr_pointee_is_declared_gc(node, llbc, gc_struct_ids) {
        return None;
    }
    if json_ty_is_thin_pointer_element(node, llbc) {
        return Some((ValueType::Int, crate::layout::target_word_size(), false));
    }
    let size = json_ty_literal_byte_size(node)? as usize;
    let lit = node.as_object()?.get("Scalar")?;
    // `rbool.py` `BoolRepr` (`lltype.Bool`): keep the one-byte cell, type the element Bool.
    if lit.as_str() == Some("Bool") {
        return Some((ValueType::Bool, size, false));
    }
    if lit.as_str() == Some("Char") {
        return Some((ValueType::Int, size, false));
    }
    let lit = lit.as_object()?;
    if lit.contains_key("Bool") {
        return Some((ValueType::Bool, size, false));
    }
    if lit.contains_key("Char") {
        return Some((ValueType::Int, size, false));
    }
    if let Some(int) = lit.get("Integer").and_then(serde_json::Value::as_object) {
        if int.get("Unsigned").and_then(serde_json::Value::as_str) == Some("U128") {
            return Some((ValueType::UInt128, size, false));
        }
        if int.get("Signed").and_then(serde_json::Value::as_str) == Some("I128") {
            return Some((ValueType::Int128, size, true));
        }
        if int.contains_key("Unsigned") {
            return Some((ValueType::Unsigned, size, false));
        }
        if int.contains_key("Signed") {
            return Some((ValueType::Int, size, true));
        }
    }
    if lit.get("Float").and_then(serde_json::Value::as_str) == Some("F32") {
        return Some((ValueType::SingleFloat, size, false));
    }
    if lit.contains_key("Float") {
        return Some((ValueType::Float, size, false));
    }
    None
}

/// Does the iterator ADT named by `path` hand back a reference *it* added,
/// rather than the element itself?
///
/// `core::slice::iter::Iter<'a, T>` yields `Option<&'a T>`: that `&` is the
/// iterator's, and peeling it is what leaves `&[i64]`'s element an `i64`.
/// The by-value iterators [`Lowering::is_concrete_iter_constructor`] admits
/// alongside it — `alloc::vec::into_iter::IntoIter<T>` for `Vec<T>` and
/// `core::array::iter::IntoIter<T, N>` for `[T; N]` — yield `Option<T>`
/// instead, so their payload is already the element and the same peel would
/// strip a reference the element owns.
///
/// Recognition is positive-only: an unlisted or unreadable receiver does not
/// peel, which leaves a `&T` payload typed `Ref` — the answer the fold
/// assumed unconditionally before any element type was carried.
/// `Map<I, F>::collect` records the closure argument. `slice::Iter<T>`'s
/// type argument is `T`, but `Iterator::Item` is `&T` and the closure is
/// lowered against that borrow. `tyref_to_value_type` keeps `&i64` in the
/// Ref bank and `i64` in the int bank, so recording `T` writes `__pos_0`
/// as `Int` while the body reads `Ref`.
// Iterator::Item payload for Map::collect
#[cfg(test)]
pub(in crate::front::mir) fn map_collect_payload_value_type(
    item_ty: &TyRef,
    llbc: &Llbc,
    adds_reference: bool,
) -> ValueType {
    if !adds_reference {
        return tyref_to_value_type(item_ty, llbc);
    }
    let node = match item_ty {
        TyRef::Inline { value: (_, v) } | TyRef::Other(v) => (*v.0).clone(),
        TyRef::Dedup { id } => llbc
            .dedup_body(*id)
            .cloned()
            .unwrap_or(serde_json::Value::Null.into()),
    };
    let borrowed = serde_json::json!({"Ref": ["Erased", node, "Shared"]});
    tyref_to_value_type(&TyRef::Other(borrowed.into()), llbc)
}

pub(in crate::front::mir) fn iterator_adds_a_reference(path: &str) -> bool {
    matches!(
        path,
        "core::slice::iter::Iter" | "core::slice::iter::IterMut"
    )
}

/// The element type behind an iterator's `next()` payload.
///
/// When the iterator added a reference ([`iterator_adds_a_reference`]),
/// exactly one reference level belongs to it and the rest belongs to the
/// element: over `&[i64]` the payload is `&i64` and the element is `i64`,
/// but over `&[&i64]` it is `&&i64` and the element is `&i64` — a pointer,
/// which belongs in the Ref bank.  Peeling every `Ref` would put that
/// pointer in the integer bank.
///
/// When it did not, the payload is the element already, and peeling would
/// commit the mirror-image error: `Vec<&i64>::into_iter()` yields
/// `Option<&i64>`, whose `&i64` is the element itself.
pub(in crate::front::mir) fn iterator_payload_element<'l>(
    payload: &'l serde_json::Value,
    llbc: &'l Llbc,
    iterator_adds_a_reference: bool,
) -> Option<&'l serde_json::Value> {
    let node = strip_ty_indirections(payload, llbc)?;
    if !iterator_adds_a_reference {
        return Some(node);
    }
    let Some(arr) = node.get("Ref").and_then(serde_json::Value::as_array) else {
        return Some(node);
    };
    strip_ty_indirections(arr.get(1)?, llbc)
}

/// De Bruijn *index* of a `{"TypeVar": {"Bound": [depth, index]}}` node.
/// The binder depth differs between a parameter-type position and a
/// trait-clause subject position (the clause subject sits one binder
/// deeper), so only the index participates in matching the two.
pub(in crate::front::mir) fn typevar_bound_index(node: &serde_json::Value) -> Option<u64> {
    node.get("TypeVar")?
        .get("Bound")?
        .as_array()?
        .get(1)?
        .as_u64()
}

/// True when fn-level type variable `var_index` carries an
/// `Into<String>` / `Into<Wtf8Buf>` trait clause.  The clause's trait generics spell
/// `[<subject>, <target>]`; the subject must be our variable and the
/// target must resolve to the translated string-value family, with the
/// trait decl's leaf name `Into` (a `From<String>` bound has the same
/// generics shape but means the *opposite* conversion).
///
/// The target test is [`node_is_string_value`], whose family is the
/// rstr `STR` layout (`is_rstr_str_layout_declaration`).
pub(in crate::front::mir) fn typevar_bounded_by_into_string_value(
    var_index: u64,
    fn_generics: &FunGenerics,
    llbc: &Llbc,
) -> bool {
    fn strip<'a>(llbc: &'a Llbc, mut v: &'a serde_json::Value) -> Option<&'a serde_json::Value> {
        loop {
            let obj = v.as_object()?;
            if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
                v = llbc.dedup_body(id)?;
                continue;
            }
            if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
                && arr.len() == 2
            {
                v = &arr[1];
                continue;
            }
            return Some(v);
        }
    }
    for clause in &fn_generics.trait_clauses {
        let is_into = clause
            .trait_id
            .and_then(|id| llbc.trait_by_id(id))
            .map(|td| td.item_meta.name_path_str())
            .is_some_and(|n| n.rsplit("::").next() == Some("Into"));
        if !is_into {
            continue;
        }
        let types = &clause.types;
        let subject_is_var = types
            .first()
            .and_then(|s| strip(llbc, s))
            .and_then(typevar_bound_index)
            == Some(var_index);
        if !subject_is_var {
            continue;
        }
        let target_is_string = types
            .get(1)
            .and_then(|target| strip(llbc, target))
            .is_some_and(|target| node_is_string_value(target, llbc));
        if target_is_string {
            return true;
        }
    }
    false
}

/// Resolve a generic parameter type (`&T` where `T: Trait`, including a
/// trait default body's `&Self`) to the bound trait's qualified
/// `name_path()`.
///
/// `tyref_class_root` answers `None` for such a parameter — a
/// `TypeVar` has no ADT decl — so `OpKind::Input.class_root` stayed
/// empty and the subject graph annotated the receiver as the
/// classdef-less `SomeInstance(None)` shell, which fails on the first
/// `getattr`.  The bound trait names the receiver's only possible shape
/// when the analyzed world has exactly one concrete impl;
/// `derive_subject_inputcells` resolves the returned trait path through
/// `Bookkeeper::trait_unique_impls` and only seeds a classdef on a
/// unique hit, so carrying a multi-impl (or foreign) trait path here is
/// inert.  The qualified path (not the leaf) is the map key so two
/// distinct traits sharing a final segment cannot seed each other's
/// impl type.
///
/// Bounds declared in `core`/`std`/`alloc` (`MetaSized`, `Sized`, …)
/// are skipped: marker/stdlib traits never name a project struct, and
/// they precede the user bound in `trait_clauses` order.
pub(in crate::front::mir) fn tyref_generic_trait_bound_root(
    ty: &TyRef,
    llbc: &Llbc,
    generics: Option<&FunGenerics>,
) -> Option<String> {
    let generics = generics?;
    let node = match ty {
        TyRef::Inline { value: (_, v) } => v,
        TyRef::Other(v) => v,
        TyRef::Dedup { id } => llbc.dedup_body(*id)?,
    };
    let param_index = typevar_bound_index(strip_ty_wrappers(node, llbc)?)?;
    // `T: Into<String>` / `T: Into<Wtf8Buf>` — the conventional
    // message-parameter bound (`PyError::new(message: impl Into<Wtf8Buf>)`).
    // Such a variable is a string at the annotation level (the model maps
    // `String`, `str`, `Wtf8`, and `Wtf8Buf` to one string type), so it
    // resolves to the `"String"` root
    // and the input-cell derivation seeds `s_unicode0` instead of a
    // classdef-less instance shell whose field writes would poison
    // classdef attr cells.
    if typevar_bounded_by_into_string_value(param_index, generics, llbc) {
        return Some("String".to_string());
    }
    for clause in &generics.trait_clauses {
        let subject_index = clause
            .types
            .first()
            .and_then(|s| strip_ty_wrappers(s, llbc))
            .and_then(typevar_bound_index);
        if subject_index != Some(param_index) {
            continue;
        }
        let Some(trait_id) = clause.trait_id else {
            continue;
        };
        let Some(td) = llbc.trait_by_id(trait_id) else {
            continue;
        };
        let name = td.item_meta.name_path();
        let crate_root = name.split("::").next().unwrap_or(&name);
        if matches!(crate_root, "core" | "std" | "alloc") {
            continue;
        }
        return Some(name);
    }
    None
}

fn json_node_is_non_empty_tuple(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(adt) = node
        .as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(|a| a.as_object())
    else {
        return false;
    };
    let is_tuple = adt.get("builtin").and_then(|i| i.as_str()) == Some("Tuple");
    let non_empty = type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .is_some_and(|t| !t.is_empty());
    is_tuple && non_empty
}

/// True when `ty` is a non-unit tuple `(A, B, ...)` — Charon's
/// synthetic `Tuple` Adt with a non-empty type-argument list.  A local
/// of this type that is not a scalar `*Checked` `BinOp` result is a
/// genuine Ref tuple whose `.N` reads extract element N via a typed
/// `FieldRead`.  The inverse-emptiness check of [`is_unit_type`]: a
/// `()` (empty `types`) is the void unit, never a field-projectable
/// tuple.
pub(in crate::front::mir) fn tyref_is_tuple(ty: &TyRef, llbc: &Llbc) -> bool {
    // Peel Deduplicated / Value / HashConsedValue only. A `&(A, B)`
    // stays a reference; `strip_ty_wrappers` would call that a tuple.
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    json_node_is_non_empty_tuple(node, llbc)
}

/// True when `ty` is one or more `Ref`/`RawPtr` layers pointing to a non-unit tuple.
pub(in crate::front::mir) fn tyref_ref_to_tuple(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(mut node) = tyref_node(ty, llbc) else {
        return false;
    };
    let mut peeled = false;
    for _ in 0..8 {
        let Some(stripped) = strip_ty_indirections(node, llbc) else {
            return false;
        };
        let Some(obj) = stripped.as_object() else {
            return false;
        };
        if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array)
            && let Some(inner) = arr.get(1)
        {
            peeled = true;
            node = inner;
        } else if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array)
            && let Some(inner) = arr.first()
        {
            peeled = true;
            node = inner;
        } else {
            node = stripped;
            break;
        }
    }
    peeled
        && strip_ty_indirections(node, llbc)
            .is_some_and(|inner| json_node_is_non_empty_tuple(inner, llbc))
}

/// The numeric `.0` type of Charon's checked-arithmetic `(numeric, bool)`
/// destination. The MIR front-end represents that tuple local as the scalar
/// arithmetic result, so its [`ValueType`] must come from the tuple's first
/// Rust type argument rather than from the aggregate tuple itself.
pub(in crate::front::mir) fn tyref_checked_binop_value_type(
    ty: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ValueType> {
    let adt = tyref_node(ty, llbc)?.as_object()?.get("Adt")?.as_object()?;
    if adt.get("builtin").and_then(serde_json::Value::as_str) != Some("Tuple") {
        return None;
    }
    let types = type_decl_ref_generics(adt, llbc)?
        .as_object()?
        .get("types")?
        .as_array()?;
    if types.len() != 2 {
        return None;
    }
    let overflow_ty = strip_ty_wrappers(&types[1], llbc)?;
    if overflow_ty
        .as_object()?
        .get("Scalar")
        .and_then(serde_json::Value::as_str)
        != Some("Bool")
    {
        return None;
    }
    let value_ty = strip_ty_wrappers(&types[0], llbc)?;
    let inputs = value_type_inputs(llbc);
    Some(tyref_to_value_type_with(
        &TyRef::Other(value_ty.clone().into()),
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    ))
}

/// Default of `ty` is the unit value without running a `Default` body:
/// `()` (`is_unit_type`) or a std void ZST (`PhantomData`,
/// `BuildHasherDefault` — `type_str_leaf_is_void_zst`). A user type of
/// the same leaf, or any other ZST, may have a custom `Default`
/// (`tyref_is_zero_sized` is not this).
pub(in crate::front::mir) fn tyref_default_is_unit(ty: &TyRef, llbc: &Llbc) -> bool {
    if is_unit_type(ty, llbc) {
        return true;
    }
    let Some(path) = adt_path_of_tyref(ty, llbc) else {
        return false;
    };
    let root = path.split("::").next().unwrap_or("");
    matches!(root, "core" | "std") && crate::codewriter::call::type_str_leaf_is_void_zst(&path)
}

/// True when `ty` is Charon's unit type `()`.
///
/// Unit serializes as an `Adt` carrying the synthetic `"Tuple"`
/// type-id with zero type arguments:
/// `{"Adt": {"id": 0, "builtin": "Tuple", "generics": {"types": [], …}}}`.  A
/// non-empty `types` array is a real tuple (`(A, B)`) — a genuine
/// aggregate that is NOT void — so the emptiness check matters.
///
/// Used by the `Return` terminator to route `-> ()` bodies through
/// the void return path ([`FunctionGraph::set_return`] with `None`),
/// which drops a `Const(None, VOID)` return link.  Without it the
/// implicit `_0 = ()` unit aggregate lowers to a Ref-typed
/// transparent ctor and colors the result kind 'r', contradicting the
/// declared void kind and tripping the codewriter cross-check
/// (`codewriter.rs`).
pub(in crate::front::mir) fn is_unit_type(ty: &TyRef, llbc: &Llbc) -> bool {
    if let Some(value) = tyref_node(ty, llbc)
        && type_value_is_empty_tuple(value, llbc)
    {
        return true;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc)) else {
        return false;
    };
    type_value_is_empty_tuple(node, llbc) || charon_type_value_to_ast_string(node, llbc, 0) == "()"
}

pub(in crate::front::mir) fn type_value_is_empty_tuple(
    value: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    let Some(adt) = value
        .as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(|a| a.as_object())
    else {
        return false;
    };
    let is_tuple = adt.get("builtin").and_then(|i| i.as_str()) == Some("Tuple");
    let empty_types = type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .is_some_and(|t| t.is_empty());
    is_tuple && empty_types
}

/// True when `ty`'s top-level constructor — after the dedup /
/// hash-cons indirections [`charon_type_value_to_ast_string`] itself
/// follows — is a reference (`&T` / `&mut T`).
///
/// `tyref_to_ast_string` strips references to their referent, so a
/// `-> &bool` return would otherwise classify as a plain `bool` stub.
/// `simple_return_type_to_lltype` rejects `syn::Type::Reference` (only
/// a bare `bool` / unit projects), so the unsafe-stub collector skips
/// reference returns to keep the stub set parity-exact.
pub(in crate::front::mir) fn output_type_is_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    let mut node = match ty {
        TyRef::Inline { value: (_, v) } => v,
        TyRef::Other(v) => v,
        TyRef::Dedup { id } => match llbc.dedup_body(*id) {
            Some(v) => v,
            None => return false,
        },
    };
    for _ in 0..24 {
        let Some(obj) = node.as_object() else {
            return false;
        };
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            match llbc.dedup_body(id) {
                Some(body) => {
                    node = body;
                    continue;
                }
                None => return false,
            }
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        return obj.contains_key("Ref");
    }
    false
}

/// Declared return has no reference or pointer, so `binding(getreturnvar())`
/// is `One` by type (`SomeInteger` is never `SomeInteriorPtr`). The callee
/// graph need not be lowered on demand for the dest.
pub(in crate::front::mir) fn tyref_return_is_one_by_type(ty: &TyRef, llbc: &Llbc) -> bool {
    !output_type_is_ref(ty, llbc)
        && !tyref_is_raw_pointer(ty, llbc)
        && !tyref_remaining_mut_pointer_slot(ty, llbc)
        && !tyref_option_remaining_pointer_slot(ty, llbc)
        && !tyref_option_mut_ref(ty, llbc)
        && !tyref_tuple_unique_remaining_pointer(ty, llbc)
        && !tyref_tuple_unique_mut_ref(ty, llbc)
        && !tyref_option_tuple_unique_remaining_pointer(ty, llbc)
        && !tyref_option_tuple_unique_mut_ref(ty, llbc)
}

/// True when `ty`'s top-level constructor — after the dedup /
/// hash-cons / reference indirections [`strip_ty_wrappers`] follows —
/// is a raw pointer (`*mut` / `*const`) onto `PyObject` (the
/// `PyObjectRef` alias, `pyobject.rs`).
///
/// This is the return shape of the `W_ListObject` / `W_TupleObject`
/// constructors (`listobject.rs w_list_new`, `tupleobject.rs
/// w_tuple_new`).  `output_type_is_ref` only catches `&T`/`&mut T`
/// references — a raw pointer carries the `RawPtr` constructor, not
/// `Ref` — so the object-pointer return needs its own probe.  Feeds the
/// `dont_look_inside` residual prefill (`cutover.rs`): without a
/// `return_type` marker an object-pointer-returning opaque callee maps
/// `None`→`Void`, residualizing to a void result the caller cannot use.
/// True when a `ref`-tokened return is genuinely one machine word, so the
/// token's one-word `SomeInstance` shell matches the callee's return ABI.
///
/// Reads the `tyref_to_ast_string` spelling because the `ref` token itself
/// has already erased the distinction: `tyref_to_value_type` maps every
/// non-primitive ADT to `ValueType::Ref`, a `Vec<T>` (three words, `sret`)
/// exactly like a `*mut T`.
///
/// Admitted:
/// - a raw pointer (`*mut T` / `*const T`), one word by construction;
/// - `Result<T, PyError>` whose `Ok` payload is itself one word.  That is
///   the shape the exception bridge already gives a one-word ABI — the `Ok`
///   payload is returned in the result register and the `Err` rides
///   `BH_LAST_EXC_VALUE` + `jit_publish_exception` — and it is what
///   `PyResult` spells.
///
/// Everything else — `Vec<T>`, `String`, tuples, `Option<T>`, a named ADT by
/// value — is declined, and its callers keep their "not registered" Skip.
/// A raw pointer has no niche, so the *original* `Option<*mut T>` /
/// `Option<PyObjectRef>` return is two words. Unsafe-fn stubs call that
/// original and stay declined. Policy-opaque residuals call the
/// `#[dont_look_inside]` trampoline, which converts to one nullable word
/// ([`option_raw_adt_ptr_return_is_one_word`]).
/// `Option<&Sized>` is one nullable pointer. `tyref_to_ast_string`
/// strips the reference, so the string form cannot tell it from a
/// by-value `Option<Struct>`.
pub(in crate::front::mir) fn option_shared_ref_return_is_one_word(
    ty: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> bool {
    let mut ty = ty;
    let owned;
    if let Some(ok) = crate::front::result_exc::result_exc_projected_ok(ty, llbc, spec) {
        owned = ok;
        ty = &owned;
    }
    if !crate::front::result_exc::tyref_is_option(ty, llbc) {
        return false;
    }
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(payload) = node
        .as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(|a| a.as_object())
        .and_then(|a| type_decl_ref_generics(a, llbc))
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .and_then(|t| t.first())
    else {
        return false;
    };
    let Some(pointee) = type_node_shared_ref_pointee(payload, llbc) else {
        return false;
    };
    json_ty_byte_size(pointee, llbc).is_some()
}

/// Policy-opaque residual of `Option<*mut T>` / `Option<*const T>` whose
/// pointee is a thin nominal ADT (or a pointer to one), including a
/// `Result<Option<*mut T>, PyError>` of that shape.
///
/// Rust's original return is two words (`*mut T` has no niche). The
/// residual target is the `#[dont_look_inside]` `extern "C"` trampoline
/// (`helper_return_to_i64` `nullable_pointer_option`): `Some(p)` is `p`,
/// `None` is null — `Optional[W_Root]` / `can_be_none`. A scalar pointee
/// (`Option<*mut u8>`) stays declined: `Some(null)` is observably distinct
/// from `None` there.
pub(in crate::front::mir) fn option_raw_adt_ptr_return_is_one_word(
    ty: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> bool {
    let mut ty = ty;
    let owned;
    if let Some(ok) = crate::front::result_exc::result_exc_projected_ok(ty, llbc, spec) {
        owned = ok;
        ty = &owned;
    }
    if !crate::front::result_exc::tyref_is_option(ty, llbc) {
        return false;
    }
    let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) else {
        return false;
    };
    let Some(node) = tyref_node(&payload, llbc) else {
        return false;
    };
    let Some(node) = type_node_peel_aliases(node, llbc) else {
        return false;
    };
    let Some(pointee) = type_node_raw_ptr_pointee(node, llbc) else {
        return false;
    };
    let Some(stripped) = strip_ty_wrappers(pointee, llbc) else {
        return false;
    };
    // `Option<*mut PyObjectRef>` expands to `Option<*mut *mut PyObject>`:
    // the pointee is itself a raw pointer, still one address word.
    if type_node_raw_ptr_pointee(stripped, llbc).is_some() {
        return true;
    }
    let Some(def_id) = adt_node_def_id(stripped) else {
        return false;
    };
    llbc.type_by_id(def_id).is_some_and(|td| {
        match harvest_layout_for_target(td, llbc, &std::env::var("TARGET").unwrap_or_default()) {
            Some(layout) => layout.size.is_some(),
            None => td.layout.is_none(),
        }
    })
}

pub(in crate::front::mir) fn ref_return_is_single_word(ast: &str) -> bool {
    let ast = ast.trim();
    if ast.starts_with("*mut ") || ast.starts_with("*const ") {
        return true;
    }
    // `PyObjectRef` is the GC pointer word (`GCREF`). `Result<PyObjectRef,PyError>`
    // projects to this payload (`dont_look_inside_return_token`); a residual
    // `@jit.dont_look_inside` method that returns that word needs the shell.
    if ast == "PyObjectRef" {
        return true;
    }
    // `Result<T,PyError>` — `tyref_to_ast_string` comma-joins type args
    // without spaces, so split the payload off the trailing `,PyError>`.
    if let Some(args) = ast
        .strip_prefix("Result<")
        .and_then(|s| s.strip_suffix(">"))
        && let Some(ok) = args.strip_suffix(",PyError")
    {
        return ok == "()" || ref_return_is_single_word(ok);
    }
    false
}

pub(crate) fn output_type_is_objectptr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|n| json_ty_is_objectptr(n, llbc))
}

pub(in crate::front::mir) fn json_ty_is_objectptr(node: &serde_json::Value, llbc: &Llbc) -> bool {
    strip_ty_wrappers(node, llbc)
        .and_then(|n| raw_ptr_pointee_class_root(n, llbc))
        .is_some_and(|root| root == W_ROOT_CLASS_ROOT)
}

/// Resolve a Charon [`TyRef`] to the Rust type STRING the
/// `struct_fields` registry consumers expect, so
/// `derive_program_metadata` can fill `struct_fields` with real type
/// strings instead of `TyRef::label()` placeholders.
///
/// Format contract:
///   - references keep `&T` / `&mut T` so `Option<&T>` is not the tagged
///     `Option<T>` class (`model.py` `SomeObject.noneify`);
///   - raw pointers keep `*mut ` / `*const ` prefixes;
///   - integer / float / bool / char primitives use their Rust spelling;
///   - `Vec<T>` / `Option<T>` / `HashMap<K,V>` etc. are angle-bracketed
///     with comma-joined args (no spaces);
///   - slices `[T]`, arrays `[T;N]`, tuples `(A,B)` / `()`;
///   - named structs/enums use their leaf name (the registry publishes
///     both the qualified path and the bare leaf, and every consumer
///     keys on a leaf-ish form after stripping wrappers).
///
/// Shapes the resolver does not yet recognise produce a `??<key>:<json>`
/// marker that surfaces them for a follow-up widening rather than silently
/// mislabelling a field.
pub(in crate::front::mir) fn tyref_to_ast_string(ty: &TyRef, llbc: &Llbc) -> String {
    tyref_to_ast_string_with(ty, llbc, no_tombstoned_leaves())
}

fn tyref_to_ast_string_with(
    ty: &TyRef,
    llbc: &Llbc,
    ambiguous_leaves: &std::collections::HashSet<String>,
) -> String {
    let body = match ty {
        TyRef::Inline { value: (_, v) } => Some(v.as_ref()),
        TyRef::Other(v) => Some(v.as_ref()),
        TyRef::Dedup { id } => llbc.dedup_body(*id),
    };
    match body {
        Some(v) => charon_type_value_to_ast_string_with(v, llbc, 0, ambiguous_leaves),
        None => match ty {
            TyRef::Dedup { id } => format!("??unresolved_dedup#{id}"),
            _ => "??no_body".to_string(),
        },
    }
}

/// Inner-scalar spelling of a borrowed `repr(transparent)` wrapper.
///
/// [`tyref_is_borrowed_transparent_scalar`] is the same predicate
/// `place_borrow_takes_address` uses to alias `Rvalue::Ref` onto the
/// inner word: a `&Wrapper` local is that scalar, so the layout row
/// of a capture of that borrow must be the inner scalar too. A GC
/// handle borrow (`&PyError`) is not this predicate and keeps `&T`.
fn borrowed_mut_integer_newtype_field_layout_spelling(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    let decl = tyref_borrowed_integer_newtype_def(ty, llbc)?;
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return None;
    };
    let inner = integer_newtype_inner_field(decl, fields, llbc, gc_struct_ids)?;
    Some(tyref_to_field_layout_string_with(
        inner,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        ambiguous_leaves,
        struct_fields,
    ))
}

fn borrowed_transparent_scalar_field_layout_spelling(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<String> {
    if !tyref_is_borrowed_transparent_scalar(
        ty,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return None;
    }
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let decl = llbc.type_by_id(adt_node_def_id(node)?)?;
    if let TypeDeclKind::Struct(fields) = &decl.kind
        && !decl.published_struct_copy
        && let Some((index, _)) = transparent_nonzst_field(decl, llbc)
        && let Some(field) = fields.get(index)
    {
        return Some(tyref_to_field_layout_string_with(
            &field.ty,
            llbc,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            ambiguous_leaves,
            struct_fields,
        ));
    }
    transparent_scalar_kind_layout_spelling(decl, llbc)
}

fn transparent_scalar_kind_layout_spelling(decl: &TypeDecl, llbc: &Llbc) -> Option<String> {
    let kind = transparent_scalar_kind_for_path(decl.item_meta.name_path_str(), llbc)?;
    Some(transparent_scalar_kind_spelling(
        kind,
        transparent_scalar_decl_size(decl, llbc),
    ))
}

pub(in crate::front::mir) fn tyref_to_field_layout_string(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> String {
    tyref_to_field_layout_string_with(
        ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        no_tombstoned_leaves(),
        struct_fields,
    )
}

pub(in crate::front::mir) fn tyref_to_field_layout_string_with(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    ambiguous_leaves: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> String {
    // Erase the host anchor (and the optional tag) before naming the
    // field layout. The JIT stores only the nullable frame pointer.
    if frame_anchor::tyref_is_anchor(ty, llbc)
        || frame_anchor::tyref_is_borrow_of_anchor(ty, llbc)
        || frame_anchor::tyref_is_option_of_anchor(ty, llbc)
    {
        return frame_anchor::JIT_FRAME_PTR_FIELD.to_string();
    }
    // A borrow of a fieldless enum is the tag word
    // (`tyref_to_value_type` / `tyref_is_borrowed_fieldless_enum_free`).
    // Spell it as the discriminant scalar before the reference arm, which
    // would otherwise keep `&E` as a pointer row against an Int FORCE.
    if let Some(spelling) = fieldless_enum_field_layout_spelling(ty, llbc) {
        return spelling;
    }
    // A borrow of a one-integer tuple struct is that integer
    // (`tyref_to_value_type` / `tyref_is_borrowed_integer_newtype`).
    // Spell it as the inner scalar before the reference arm, which would
    // otherwise keep `&Word` / `&mut Word` as a pointer row against an Int FORCE.
    if let Some(spelling) = borrowed_mut_integer_newtype_field_layout_spelling(
        ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        ambiguous_leaves,
        struct_fields,
    ) {
        return spelling;
    }
    // A borrow of a `repr(transparent)` scalar wrapper is that inner
    // word (`tyref_to_value_type` / `tyref_is_borrowed_transparent_scalar`;
    // `Rvalue::Ref` aliases the referent). Spell it as the inner scalar
    // before the reference arm, which would otherwise keep `&Wrapper` as
    // a pointer row against an Int FORCE. `project_struct_field_type`
    // peels `&` and then `raw_struct_ptr_annotation` mints
    // `Ptr(the wrapper)` for a raw-word owner; setattr of the
    // captured inner word is `unionof` Integer ∪ Ptr
    // (`annotator/model.py`; `rclass.py` field reprs).
    if let Some(spelling) = borrowed_transparent_scalar_field_layout_spelling(
        ty,
        llbc,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        ambiguous_leaves,
        struct_fields,
    ) {
        return spelling;
    }
    // A reference field is one pointer repr, not an inline copy of its
    // referent.  `tyref_to_ast_string` strips `&T` for nominal annotation
    // lookup; feeding that erased spelling to the physical layout
    // registry makes `&Engine` recursively enumerate every `Engine`
    // field.  RPython's lltype row here is `Ptr(T)`, so retain the
    // reference constructor at the layout boundary.
    //
    // Checked before handle spelling: `transparent_handle_field_spelling`
    // peels `&` via `strip_ty_wrappers` and would paint a captured
    // `&Handle` as `*mut {Deref::Target}`. The capture's declared type is
    // the handle, whose class the live `self` already carries
    // (`ClassDef.generalize_attr` with the value's `s_value`).
    if let Some(reference) = tyref_reference_layout_string_with(ty, llbc, ambiguous_leaves) {
        return reference;
    }
    // A transparent GC handle is one pointer to its `Deref::Target`.
    // Spell that pointer before the transparent-scalar arms: the bare
    // wrapper leaf would project as the wrapper's class, and the target's
    // own name would be laid out as the whole object.
    if let Some(spelling) = transparent_handle_field_spelling(
        ty,
        llbc,
        no_tombstoned_leaves(),
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return spelling;
    }
    if let Some(spelling) = one_word_handle_field_spelling(ty, llbc, no_tombstoned_leaves()) {
        return spelling;
    }
    // An atomic wrapper is layout-transparent over its inner scalar, and the
    // typed side already models a field of one as that inner value
    // (`tyref_atomic_inner_value_type`).  Spell the field with the scalar so
    // the string-keyed layout tables — `get_type_flag`, `type_flag_from_str`,
    // the annotator's field projection — reach the same answer instead of
    // falling to their unknown-name GC-pointer wildcard, which would mint a
    // `Ref` field descr against the runtime's `Int` publish.
    if let Some(scalar) = tyref_atomic_inner_scalar_str(ty, llbc) {
        return scalar;
    }
    if tyref_atomic_is_ptr(ty, llbc) {
        // Pointer-width, not a nested struct. `tyref_atomic_inner_scalar_str`
        // leaves `Atomic<*mut T>` out because the inner value is a pointer;
        // the field walk must still see a pointer spelling, or
        // `is_known_struct` treats the atomic as a by-value struct and drops
        // `instantiate`.  Spell the actual pointer type: an `AtomicPtr` over a
        // raw (non-GC) struct, and an erased `*mut PyObject` would make the
        // annotator's field projection answer `Instance(PyObject)` for it.
        return tyref_atomic_arg(ty, llbc)
            .and_then(|arg| serde_json::from_value::<TyRef>(arg.clone()).ok())
            .map(|arg| tyref_to_ast_string_with(&arg, llbc, ambiguous_leaves))
            .unwrap_or_else(|| "*mut PyObject".to_string());
    }
    // A `Vec` of one-word items is the header address (`RustVecRepr`,
    // kind `int`): one pointer-sized word, not the 24-byte inline Vec.
    // Spelling the Vec ADT here registers a `FLAG_STRUCT` row whose
    // size disagrees with the Int publish.
    if tyref_rust_vec_item_kind(ty, llbc).is_some() {
        return "isize".to_string();
    }
    // `Option<E>` over a densely numbered fieldless E uses E's scalar tag
    // plus one reserved value for `None`.  Preserve that physical width in
    // the containing struct's descriptor instead of treating it as a Ref.
    if let Some(niche) = tyref_option_fieldless_niche(ty, llbc) {
        return niche.storage_ty.to_string();
    }
    let Some(node) = tyref_node(ty, llbc) else {
        return tyref_to_ast_string_with(ty, llbc, ambiguous_leaves);
    };
    let Some(id) = adt_node_def_id(node) else {
        return tyref_to_ast_string_with(ty, llbc, ambiguous_leaves);
    };
    let Some(decl) = llbc.type_by_id(id) else {
        return tyref_to_ast_string_with(ty, llbc, ambiguous_leaves);
    };
    // A by-value integer newtype is the inner scalar in the containing
    // struct's descriptor (`history.getkind`). Spelling the wrapper leaf
    // would fall to the unknown-name GC-pointer wildcard and mint a Ref
    // field descr against the Int publish (`VersionTag(u64)`).
    if let TypeDeclKind::Struct(fields) = &decl.kind
        && !decl.published_struct_copy
        && let Some(inner) = integer_newtype_inner_field(decl, fields, llbc, gc_struct_ids)
    {
        return tyref_to_ast_string_with(inner, llbc, ambiguous_leaves);
    }
    // Foreign Opaque / `published_struct_copy`: `repr.transparent` is
    // false (`tyref_transparent_inner_value_type`). The linked kind is
    // the missing field, the same table the assembler peels — including
    // a suffix spelling of the crate-qualified row.
    if let Some(kind) = transparent_scalar_kind_for_path(&decl.item_meta.name_path(), llbc) {
        return transparent_scalar_kind_spelling(kind, transparent_scalar_decl_size(decl, llbc));
    }
    if !decl.is_repr_transparent() {
        return tyref_to_ast_string_with(ty, llbc, ambiguous_leaves);
    }
    if let TypeDeclKind::Struct(fields) = &decl.kind
        && !decl.published_struct_copy
        && let Some((index, _)) = transparent_nonzst_field(decl, llbc)
        && let Some(field) = fields.get(index)
        && !matches!(
            tyref_to_value_type_with(
                &field.ty,
                llbc,
                no_tombstoned_leaves(),
                gc_struct_ids,
                raw_alloc_flavor_structs,
                struct_fields,
            ),
            ValueType::Ref(_)
                | ValueType::Str
                | ValueType::StringBuilder
                | ValueType::Void
                | ValueType::State
                | ValueType::Unknown
        )
    {
        return tyref_to_ast_string_with(&field.ty, llbc, ambiguous_leaves);
    }
    transparent_scalar_kind_layout_spelling(decl, llbc)
        .unwrap_or_else(|| tyref_to_ast_string_with(ty, llbc, ambiguous_leaves))
}

fn transparent_scalar_decl_size(decl: &TypeDecl, llbc: &Llbc) -> u64 {
    let target = std::env::var("TARGET").unwrap_or_default();
    harvest_size_align_for_target(decl, llbc, &target)
        .and_then(|(size, _)| size)
        .or_else(|| external_transparent_scalar_size(&decl.item_meta.name_path()))
        .unwrap_or(8)
}

/// The physical type spelling of a top-level Rust reference field.
///
/// Every `Ref` constructor is kept (`&&[T]` stays `&&[T]`). A nested
/// `Ref` referent is visited here; any other referent still uses
/// [`charon_type_value_to_ast_string_with`], which strips references
/// for class-root lookup.
pub(in crate::front::mir) fn tyref_reference_layout_string_with(
    ty: &TyRef,
    llbc: &Llbc,
    ambiguous_leaves: &std::collections::HashSet<String>,
) -> Option<String> {
    fn visit(
        value: &serde_json::Value,
        llbc: &Llbc,
        depth: usize,
        ambiguous_leaves: &std::collections::HashSet<String>,
    ) -> Option<String> {
        if depth > 24 {
            return None;
        }
        let obj = value.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            return visit(llbc.dedup_body(id)?, llbc, depth + 1, ambiguous_leaves);
        }
        if let Some(pair) = obj.get("Value").and_then(serde_json::Value::as_array)
            && pair.len() == 2
        {
            return visit(&pair[1], llbc, depth + 1, ambiguous_leaves);
        }
        let reference = obj.get("Ref")?.as_array()?;
        let referent = reference.get(1)?;
        let inner = match visit(referent, llbc, depth + 1, ambiguous_leaves) {
            Some(nested) => nested,
            None => {
                charon_type_value_to_ast_string_with(referent, llbc, depth + 1, ambiguous_leaves)
            }
        };
        let mutable = reference
            .get(2)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|kind| kind.eq_ignore_ascii_case("Mut"));
        Some(if mutable {
            format!("&mut {inner}")
        } else {
            format!("&{inner}")
        })
    }

    let value = match ty {
        TyRef::Inline { value: (_, value) } | TyRef::Other(value) => value,
        TyRef::Dedup { id } => llbc.dedup_body(*id)?,
    };
    visit(value, llbc, 0, ambiguous_leaves)
}

pub(in crate::front::mir) fn peel_ref_prefix(spelling: &str) -> &str {
    let mut normalized = spelling.trim();
    loop {
        let stripped = normalized
            .strip_prefix("&mut ")
            .or_else(|| normalized.strip_prefix('&'))
            .or_else(|| normalized.strip_prefix("mut "))
            .map(str::trim_start);
        match stripped {
            Some(rest) if rest != normalized => normalized = rest,
            _ => return normalized,
        }
    }
}

/// `[T; N]` at bracket depth 0. A slice of arrays (`[[u8; 4]]`) is not one:
/// its `;` sits inside the element.
pub(in crate::front::mir) fn fixed_array_spelling(spelling: &str) -> bool {
    let Some(inner) = spelling
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
    else {
        return false;
    };
    crate::front::typestr::depth0_sep(inner, ';').is_some()
}

pub(in crate::front::mir) fn slice_element_spelling(spelling: &str) -> Option<&str> {
    let inner = spelling
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))?;
    if crate::front::typestr::depth0_sep(inner, ';').is_some() {
        return None;
    }
    let inner = inner.trim();
    (!inner.is_empty()).then_some(inner)
}

pub(in crate::front::mir) fn object_pointer_spelling(element: &str) -> bool {
    let mut pointee = element.trim();
    let mut pointer = false;
    loop {
        let stripped = pointee
            .strip_prefix("*const ")
            .or_else(|| pointee.strip_prefix("*mut "))
            .or_else(|| pointee.strip_prefix("&mut "))
            .or_else(|| pointee.strip_prefix('&'))
            .map(str::trim_start);
        match stripped {
            Some(rest) if rest != pointee => {
                pointer = true;
                pointee = rest;
            }
            _ => break,
        }
    }
    pointer && (pointee == "PyObject" || pointee.ends_with("::PyObject"))
}

/// Spellings `json_ty_scalar_element_spelling` hands to a slice reader.
pub(in crate::front::mir) fn reader_scalar_spelling(element: &str) -> bool {
    matches!(
        element,
        "bool"
            | "char"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "isize"
            | "f32"
            | "f64"
    )
}

/// ARRAY identity a `&[T]` / `Vec<T>` reader already names for `T`.
///
/// `Index::index`, `ProjectionElem::Index`, and `<[T]>::get` all call
/// this. An object pointer is [`OBJECT_REF_GCARRAY_TYPE_ID`]. A scalar
/// spelling is `[{spelling}]` — `[u8]` / `[i64]` / `[f64]` are the
/// length-prefixed identities `nolength_from_array_type_id` already
/// treats as a GcArray, and every other scalar (`[u32]`, `[i32]`,
/// `[bool]`, `[usize]`, `[f32]`, …) stays a headerless item run. A
/// `[T; N]` place is not a slice and returns `None`. Any other slice
/// place keeps its own spelling, which is what the reader used before
/// a fixed array was allocated to match it.
pub fn slice_array_type_id(spelling: &str) -> Option<String> {
    let normalized = peel_ref_prefix(spelling);
    if normalized.starts_with("??") || normalized.is_empty() {
        return None;
    }
    // Fixed-array path. A `[T; N]` place is not a slice reader. It uses
    // the `&[T]` reader identity. `[i64]` / `[f64]` and `GcArray<i64>` /
    // `GcArray<f64>` become one descr in `canonical_array_type_id`.
    if fixed_array_spelling(normalized) {
        let (item, _) = shaped_array_parts(normalized)?;
        return slice_array_type_id(&format!("&[{item}]"));
    }
    let element = slice_element_spelling(normalized).unwrap_or(normalized);
    if element.is_empty() {
        return None;
    }
    if object_pointer_spelling(element) {
        return Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string());
    }
    if reader_scalar_spelling(element) {
        return Some(format!("[{element}]"));
    }
    slice_element_spelling(normalized).map(|_| normalized.to_string())
}

/// `local[i]` versus `(*p)[i]`. A deref's type is the pointee, so the
/// borrow spelling is the parent's (`&[T; N]`, `*const [T; N]`).
///
/// `tyref_to_ast_string` strips `&T` / `&mut T` for nominal lookup.
/// `fixed_array_index_identity` keys the length-prefixed ctor reader
/// on that prefix (`borrowed_fixed_list_is_gcarray`); without it
/// `(*mapping)[i]` of `&mut [i64; N]` is spelled `[i64; N]` and shares
/// the headerless inline-field descr, so a later `mapping[j]` of the
/// owned ctor value still sees the `-1` init.
pub(in crate::front::mir) fn index_identity_inputs(place: &Place, llbc: &Llbc) -> (bool, String) {
    match &place.kind {
        PlaceKind::Local(_) => (true, tyref_to_ast_string(&place.ty, llbc)),
        PlaceKind::Projection(parent, ProjectionElem::Atom(name)) if name == "Deref" => {
            let spelling =
                tyref_reference_layout_string_with(&parent.ty, llbc, no_tombstoned_leaves())
                    .unwrap_or_else(|| tyref_to_ast_string(&parent.ty, llbc));
            (false, spelling)
        }
        _ => (false, tyref_to_ast_string(&place.ty, llbc)),
    }
}

/// Pointee spelling and whether a borrow or pointer prefix was peeled.
pub(in crate::front::mir) fn pointee_spelling(spelling: &str) -> (&str, bool) {
    let trimmed = spelling.trim();
    let mut s = peel_ref_prefix(trimmed);
    let mut borrowed = s.len() != trimmed.len();
    loop {
        let next = s
            .strip_prefix("*const ")
            .or_else(|| s.strip_prefix("*mut "))
            .map(str::trim_start);
        match next {
            Some(rest) if rest != s => {
                borrowed = true;
                s = rest;
            }
            _ => return (s, borrowed),
        }
    }
}

/// A borrowed `[T; N]` whose `&[T]` reader is a length-prefixed GcArray,
/// except `u8`. Indexed `&[u8; N]` / `&mut [u8; N]` values are host or inline
/// byte arrays, so item 0 is the first byte. Other fixed arrays represented
/// by `do_fixed_newlist` keep the length-prefixed slice-reader identity.
pub(in crate::front::mir) fn borrowed_fixed_list_is_gcarray(fixed: &str) -> bool {
    let Some((item, _)) = shaped_array_parts(fixed) else {
        return false;
    };
    if item == "u8" {
        return false;
    }
    let Some(id) = slice_array_type_id(&format!("&[{item}]")) else {
        return false;
    };
    !crate::front::typestr::nolength_from_array_type_id(Some(id.as_str()))
}

/// Identity of an index of `type_spelling`.
///
/// `value_local` is `local[i]` of the `[T; N]` value itself (a copy or a
/// phi included). A field projection stays the headerless spelling: item
/// 0 is at the pointer, the positional layout of an inline
/// `FixedSizeArray`. A borrow (`&[T; N]`, `(*p)[i]`, `*const [T; N]`)
/// follows the pointee: length-prefixed when [`borrowed_fixed_list_is_gcarray`]
/// says the corpus's pointees are ctor GcArrays, headerless for `u8`.
pub(crate) fn fixed_array_index_identity(
    value_local: bool,
    type_spelling: &str,
) -> (Option<String>, bool) {
    let (normalized, borrowed) = pointee_spelling(type_spelling);
    if normalized.starts_with("??") || normalized.is_empty() {
        return (None, false);
    }
    let id = if fixed_array_spelling(normalized) {
        if (value_local && !borrowed) || (borrowed && borrowed_fixed_list_is_gcarray(normalized)) {
            slice_array_type_id(normalized).unwrap_or_else(|| normalized.to_string())
        } else {
            normalized.to_string()
        }
    } else {
        slice_array_type_id(type_spelling).unwrap_or_else(|| normalized.to_string())
    };
    let nolength = crate::front::typestr::nolength_from_array_type_id(Some(id.as_str()));
    (Some(id), nolength)
}

/// ARRAY identity for a scalar element read whose element is an integer
/// narrower than the 8 bytes the identity-less descr arm assumes.
///
/// `ValueType` banks `u8` / `u16` / `u32` / `bool` together with the
/// word-wide integers as one width-less `Unsigned`, so an `ArrayRead` that
/// carries no identity reaches `arraydescrof_concrete`'s third arm and
/// strides every int-banked element by 8.  `get_type_flag` already returns
/// the real width, but it is keyed on the element spelling and that arm has
/// none — recovering the spelling from the receiver is what routes the read
/// onto it.  Same identity role as [`fixed_array_index_identity`], reached
/// from a `Index::index` callsite instead of a `ProjectionElem::Index`.
///
/// Declines unless the spelling round-trips:
///
/// * `nolength_from_array_type_id` must read `false` on it, agreeing with
///   the `nolength: false` the callers stamp.  `get_array_descr` answers a
///   cache hit with the descr the first mint built and drops the later
///   `base_size`/`nolength`, so an identity shared with a header-less mint
///   would hand one of the two the other's base.
/// * `get_type_flag` must bank the named element as an integer narrower
///   than 8 bytes.  Everything else — pointers, floats, structs, `String`,
///   and the unknown-name fallback — keeps `None`.
///
/// A `None` here is not on its own a decline: the callsite also admits an
/// element `element_is_addressable` proves the identity-less third arm already
/// describes — a scalar spelling or a thin pointer.  An element
/// neither answers for — a multi-word aggregate, `String`, a fat pointer —
/// reaches no `ArrayRead` at all and stays a residual call.
pub(in crate::front::mir) fn narrow_item_array_type_id(
    receiver: &TyRef,
    llbc: &Llbc,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> Option<String> {
    let identity = tyref_to_ast_string(receiver, llbc);
    if identity.starts_with("??")
        || crate::front::typestr::nolength_from_array_type_id(Some(identity.as_str()))
    {
        return None;
    }
    let elem = crate::codewriter::call::extract_element_type_from_str(&identity)?;
    let (_, item_type, item_size) =
        crate::codewriter::call::get_type_flag(&elem, raw_alloc_flavor_structs);
    (item_type == majit_ir::value::Type::Int && item_size < 8).then_some(identity)
}

/// `{"Ref": [region, ty, kind]}` as `&T` / `&mut T`.
fn render_charon_ref(
    r: &serde_json::Value,
    render_inner: impl FnOnce(&serde_json::Value) -> String,
) -> String {
    let Some(arr) = r.as_array() else {
        return "??ref_shape".to_string();
    };
    let Some(inner) = arr.get(1) else {
        return "??ref_shape".to_string();
    };
    let prefix = match arr.get(2).and_then(serde_json::Value::as_str) {
        Some(kind) if kind.eq_ignore_ascii_case("Mut") => "&mut ",
        _ => "&",
    };
    format!("{prefix}{}", render_inner(inner))
}

/// Recursive worker for [`tyref_to_ast_string`] operating on a raw
/// Charon type-expression `Value` (a TyRef body or a nested
/// generic-argument type).  `depth` guards against pathological cycles.
pub(crate) fn charon_type_value_to_ast_string(
    v: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> String {
    charon_type_value_to_ast_string_with(v, llbc, depth, no_tombstoned_leaves())
}

fn charon_type_value_to_ast_string_with(
    v: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    if depth > 24 {
        return "??deep".to_string();
    }
    let Some(obj) = v.as_object() else {
        // Charon hash-cons `{"Value":[id,"Never"]}`: the payload is a
        // type-name string (`Never` / `Infallible`). A Try residual
        // dest_ty spells that same uninhabited ok as a non-object
        // payload; `??scalar` is that atom (`is_uninhabited_ok`).
        return charon_unit_tykind_to_ast_string(v);
    };
    if let Some((tag, payload)) = type_node_entry(obj) {
        return match tag {
            "Deduplicated" => match payload.as_u64().and_then(|id| llbc.dedup_body(id)) {
                Some(body) => {
                    charon_type_value_to_ast_string_with(body, llbc, depth + 1, tombstoned)
                }
                None => match payload.as_u64() {
                    Some(id) => format!("??unresolved_dedup#{id}"),
                    None => "??Deduplicated".to_string(),
                },
            },
            "Value" | "HashConsedValue" => {
                if let Some(arr) = payload.as_array()
                    && arr.len() == 2
                {
                    charon_type_value_to_ast_string_with(&arr[1], llbc, depth + 1, tombstoned)
                } else {
                    format!("??{tag}")
                }
            }
            "Scalar" => charon_literal_to_ast_string(payload),
            // Class-root lookup strips `&T` / `&mut T` to the referent. CAST
            // intern suffixes keep the constructor in [`charon_type_value_to_enum_arg`]
            // so `Option<&T>` is not the tagged `Option<T>` class
            // (`intern_niche_option_payload_spelling`; `model.py`
            // `SomeObject.noneify`).
            "Ref" => {
                if let Some(inner) = payload.as_array().and_then(|arr| arr.get(1)) {
                    charon_type_value_to_ast_string_with(inner, llbc, depth + 1, tombstoned)
                } else {
                    "??ref_shape".to_string()
                }
            }
            "RawPtr" => {
                if let Some(arr) = payload.as_array()
                    && arr.len() == 2
                {
                    let inner =
                        charon_type_value_to_ast_string_with(&arr[0], llbc, depth + 1, tombstoned);
                    let mutbl = arr[1].as_str().unwrap_or("");
                    let prefix = if mutbl.eq_ignore_ascii_case("Mut") {
                        "*mut "
                    } else {
                        "*const "
                    };
                    format!("{prefix}{inner}")
                } else {
                    "??rawptr_shape".to_string()
                }
            }
            "FnPtr" => charon_fn_ptr_to_ast_string(v, llbc, depth),
            // ADTs: tuples, builtins (Box/Slice/Str/Array), and named types.
            // `type T = fn(...)` aliases are Adt nodes that peel to FnPtr
            // (`lltype.FuncType` / `getfunctionptr`).
            "Adt" => {
                if type_node_is_fn_ptr(v, llbc) {
                    let peeled_owned = type_node_peel_aliases_subst(v, llbc);
                    let peeled = peeled_owned.as_deref().unwrap_or(v);
                    charon_fn_ptr_to_ast_string(peeled, llbc, depth)
                } else if let Some(adt) = payload.as_object() {
                    charon_adt_to_ast_string(adt, llbc, depth, tombstoned)
                } else {
                    "??Adt".to_string()
                }
            }
            "Array" => {
                if let Some(arr) = payload.as_array()
                    && arr.len() == 3
                {
                    let elem =
                        charon_type_value_to_ast_string_with(&arr[0], llbc, depth + 1, tombstoned);
                    let len = charon_array_len_to_string(&arr[1], llbc);
                    format!("[{elem};{len}]")
                } else {
                    "??Array".to_string()
                }
            }
            "Slice" => {
                if let Some(elem) = payload.as_array().and_then(|arr| arr.first()) {
                    format!(
                        "[{}]",
                        charon_type_value_to_ast_string_with(elem, llbc, depth + 1, tombstoned)
                    )
                } else {
                    "??Slice".to_string()
                }
            }
            // FnPtr `output` / a field of type `()` serializes as `{"Tuple": []}`,
            // not the Adt-shaped `builtin: "Tuple"` unit. The fallback `??{key}`
            // would spell `??Tuple` and `type_arg_is_concrete` would drop a tagged
            // Option that leaked a hasher `fn() -> ()` Instantiated arg.
            "Tuple" => {
                if let Some(items) = payload.as_array() {
                    if items.is_empty() {
                        "()".to_string()
                    } else {
                        let inner = items
                            .iter()
                            .map(|ty| {
                                charon_type_value_to_ast_string_with(
                                    ty,
                                    llbc,
                                    depth + 1,
                                    tombstoned,
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(",");
                        format!("({inner})")
                    }
                } else {
                    "??Tuple".to_string()
                }
            }
            // Trait associated-type projections (`C::Name`). Ambiguous
            // (multi-impl) or unresolvable projections keep `??TraitType`.
            "TraitType" => {
                if let Some(arr) = payload.as_array()
                    && arr.len() == 3
                    && let Some(rendered) = resolve_trait_assoc_type(&arr[0], &arr[1], llbc, depth)
                {
                    rendered
                } else {
                    "??TraitType".to_string()
                }
            }
            "DynTrait" => charon_dyn_trait_to_ast_string(payload, llbc),
            "TypeVar" => match typevar_bound_index(v) {
                Some(index) => format!("??TypeVar#{index}"),
                None => "??TypeVar".to_string(),
            },
            other => format!("??{other}"),
        };
    }
    // A function-pointer type, including `type T = fn(...)` aliases.
    if type_node_is_fn_ptr(v, llbc) {
        let peeled_owned = type_node_peel_aliases_subst(v, llbc);
        let peeled = peeled_owned.as_deref().unwrap_or(v);
        return charon_fn_ptr_to_ast_string(peeled, llbc, depth);
    }
    if let Some(index) = typevar_bound_index(v) {
        return format!("??TypeVar#{index}");
    }
    let key = obj.keys().next().cloned().unwrap_or_else(|| "?".into());
    format!("??{key}")
}

/// `fn(inputs) -> output` / `unsafe fn(inputs) -> output` for a Charon
/// `FnPtr` node. Nested types use the same renderer as the rest of a
/// field / `class_root` spelling (`charon_type_value_to_ast_string`).
pub(in crate::front::mir) fn charon_fn_ptr_to_ast_string(
    node: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> String {
    let fnptr = node
        .as_object()
        .and_then(|obj| obj.get("FnPtr"))
        .unwrap_or(node);
    let Some(sig) = fnptr.get("skip_binder").unwrap_or(fnptr).as_object() else {
        return "fn".to_string();
    };
    let inputs = sig
        .get("inputs")
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|ty| charon_type_value_to_ast_string(ty, llbc, depth + 1))
                .collect::<Vec<_>>()
                .join(",")
        })
        .unwrap_or_default();
    let output = sig
        .get("output")
        .map(|ty| charon_type_value_to_ast_string(ty, llbc, depth + 1))
        .unwrap_or_else(|| "()".to_string());
    if sig.get("is_unsafe").and_then(serde_json::Value::as_bool) == Some(true) {
        format!("unsafe fn({inputs}) -> {output}")
    } else {
        format!("fn({inputs}) -> {output}")
    }
}

/// Resolve a `TraitType [traitref, assoc, generics]` projection through the
/// selected impl, rendering the bound concrete type.
///
/// `traitref` names the trait via `trait_decl_ref.id`
/// (possibly behind `Value`/`Deduplicated` / `skip_binder` indirections);
/// `assoc` selects the associated item (an index in current Charon
/// output).  A unique impl of the trait, a `TraitImpl` ref, or the
/// single impl whose `impl_trait` generics unify with this projection's
/// predicate (`getuniqueclassdef`) supplies the binding; a generic
/// impl's own type parameters are substituted into that binding.
/// Returns `None` — keeping the caller's `??TraitType` fallback — when
/// the trait id cannot be recovered, when zero or more than one impl
/// applies, or when the selected impl carries no binding for the item.
pub(in crate::front::mir) fn resolve_trait_assoc_type(
    traitref: &serde_json::Value,
    assoc: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> Option<String> {
    let (value, subst) = resolve_trait_assoc_binding(traitref, assoc, llbc)?;
    if subst.is_empty() {
        return Some(charon_type_value_to_ast_string(value, llbc, depth + 1));
    }
    let value = substitute_assoc_impl_binding(value, llbc, &subst);
    Some(charon_type_value_to_ast_string(&value, llbc, depth + 1))
}

/// Peel a trait associated-type projection to the type the trait's unique
/// impl binds it to, following a chain of projections but stopping at a
/// small bound so a self-referential binding cannot spin.  `None` when the
/// value is not a projection, or when the walk cannot resolve one.
///
/// A generic impl's binding is a type parameter (`BuildHasherDefault<H>::Hasher
/// = H`). The selected `TraitImpl` instantiation's type arguments are
/// substituted here, matching [`resolve_trait_assoc_type`].
pub(in crate::front::mir) fn trait_assoc_projection_target(
    value: &serde_json::Value,
    llbc: &Llbc,
) -> Option<TyRef> {
    let mut cur = value.clone();
    let mut resolved: Option<serde_json::Value> = None;
    for _ in 0..4 {
        let Some(arr) = trait_type_projection_args(&cur) else {
            break;
        };
        let (binding, subst) = resolve_trait_assoc_binding(&arr[0], &arr[1], llbc)?;
        let next = substitute_assoc_impl_binding(binding, llbc, &subst);
        resolved = Some(next.clone());
        cur = next;
    }
    // Hand back only a value that is no longer a projection.  The caller
    // resolves the answer by recursing into `tyref_to_value_type`, which
    // enters this walk again with a fresh hop budget, so returning a
    // still-unresolved projection would make the four-hop cap local rather
    // than total: an `A::X = B::Y`, `B::Y = A::X` binding would then recurse
    // without bound.  Declining here caps the whole resolution at four hops
    // and leaves such a chain typed `Ref`, which is what it was before this
    // walk existed.
    if trait_type_projection_args(&cur).is_some() {
        return None;
    }
    // The binding is an ordinary type reference: it may be inline, hash
    // consed or a dedup id, and `TyRef`'s own deserializer is what knows
    // the three shapes apart.
    serde_json::from_value::<TyRef>(resolved?).ok()
}

/// Peel `Deduplicated` / `Value` so a trait projection in an
/// ADT generic argument is visible to [`trait_assoc_projection_target`].
pub(in crate::front::mir) fn trait_payload_node<'a>(
    mut node: &'a serde_json::Value,
    llbc: &'a Llbc,
) -> Option<&'a serde_json::Value> {
    for _ in 0..8 {
        let obj = node.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            node = llbc.dedup_body(id)?;
            continue;
        }
        if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
            && arr.len() == 2
        {
            node = &arr[1];
            continue;
        }
        break;
    }
    Some(node)
}

/// The `[traitref, assoc, generics]` triple of an unresolved `Self::Assoc`
/// projection, or `None` when the value is any other type shape.
pub(in crate::front::mir) fn trait_type_projection_args(
    value: &serde_json::Value,
) -> Option<&[serde_json::Value]> {
    value
        .as_object()
        .and_then(|o| o.get("TraitType"))
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
        .filter(|arr| arr.len() == 3)
}

/// The type value the trait's unique impl binds to `assoc` — the shared
/// half of [`resolve_trait_assoc_type`], kept separate so a caller that
/// needs the register bank rather than the rendered name
/// ([`tyref_to_value_type`]) reads the same binding through the same
/// uniqueness rule instead of re-deriving it.
pub(in crate::front::mir) fn resolve_trait_assoc_type_value<'a>(
    traitref: &serde_json::Value,
    assoc: &serde_json::Value,
    llbc: &'a Llbc,
) -> Option<&'a serde_json::Value> {
    Some(resolve_trait_assoc_binding(traitref, assoc, llbc)?.0)
}

fn resolve_trait_assoc_binding<'a>(
    traitref: &serde_json::Value,
    assoc: &serde_json::Value,
    llbc: &'a Llbc,
) -> Option<(&'a serde_json::Value, Vec<serde_json::Value>)> {
    // A spec copy's clause substitution leaves a concrete `TraitImpl`
    // ref. That impl's `types[]` binding wins; `unique_trait_assoc_value`
    // is only the fallback when the ref is not an impl or the impl has
    // no binding for `assoc` (two impls then answer `None`).
    //
    // A generic impl binds the associated type to a type parameter
    // (`BuildHasherDefault<H>::Hasher = H`). The `TraitImpl` instantiation's
    // type arguments are that subst (`H = IntKeyHasher`). An open binding
    // with no type args falls through to predicate unification.
    if let Some(impl_id) = traitref_impl_id(traitref, llbc, 0)
        && let Some(value) = trait_impl_assoc_value(llbc, impl_id, assoc)
    {
        if !assoc_impl_pattern_is_open(value, llbc) {
            return Some((value, Vec::new()));
        }
        let subst = traitref_impl_type_subst(traitref, llbc);
        if !subst.is_empty() {
            return Some((value, subst));
        }
    }
    let trait_id = traitref_decl_id(traitref, llbc, 0)?;
    // One index per LLBC: the same projection is rendered once per
    // instantiation, and scanning every impl each time is quadratic in
    // the crate.
    if let Some(value) = llbc.unique_trait_assoc_value(trait_id, assoc) {
        return Some((value, Vec::new()));
    }
    assoc_binding_for_matching_impl(llbc, traitref, trait_id, assoc)
}

/// When several impls of the trait exist, the projection's own
/// predicate type arguments pick the impl whose `impl_trait` generics
/// match. Unique-impl lookup is instantiation-dependent for a
/// multi-impl trait; the predicate is the declared Self / args of this
/// use, so the bound associated type is that instantiation's payload
/// (`getuniqueclassdef`). A fully substituted impl wins over a generic
/// one that unifies; zero or several matches in the same bucket stay
/// unresolved.
fn assoc_binding_for_matching_impl<'a>(
    llbc: &'a Llbc,
    traitref: &serde_json::Value,
    trait_id: u64,
    assoc: &serde_json::Value,
) -> Option<(&'a serde_json::Value, Vec<serde_json::Value>)> {
    let pred = crate::front::clause_spec::trait_decl_pred(traitref_unwrap(traitref, llbc, 0)?)?;
    let pred_generics = pred.get("generics")?;
    let pred_types = pred_generics
        .get("types")
        .and_then(serde_json::Value::as_array)?;
    if pred_types.is_empty() {
        return None;
    }
    if pred_types
        .iter()
        .any(|ty| !type_arg_is_concrete(&charon_type_value_to_ast_string(ty, llbc, 0)))
    {
        return None;
    }
    let pred_consts = pred_generics
        .get("const_generics")
        .and_then(serde_json::Value::as_array);
    let mut exact = None;
    let mut exact_n = 0usize;
    let mut generic = None;
    let mut generic_n = 0usize;
    for (i, row) in llbc.trait_impl_rows_of(trait_id) {
        let Some(impl_generics) = row.get("impl_trait").and_then(|t| t.get("generics")) else {
            continue;
        };
        let Some(impl_types) = impl_generics
            .get("types")
            .and_then(serde_json::Value::as_array)
        else {
            continue;
        };
        if impl_types.len() != pred_types.len() {
            continue;
        }
        let Some(value) = trait_row_assoc_value(llbc.trait_impl_types(i), assoc) else {
            continue;
        };
        if impl_types
            .iter()
            .zip(pred_types.iter())
            .all(|(left, right)| tyexpr_same(left, right, llbc))
        {
            exact_n += 1;
            exact = Some((value, Vec::new()));
            continue;
        }
        if !impl_types
            .iter()
            .any(|ty| assoc_impl_pattern_is_open(ty, llbc))
        {
            continue;
        }
        let mut subst = Vec::new();
        let mut const_subst = Vec::new();
        if !unify_generic_type_lists(
            Some(impl_types),
            Some(pred_types),
            &mut subst,
            &mut const_subst,
            llbc,
        ) {
            continue;
        }
        let impl_consts = impl_generics
            .get("const_generics")
            .and_then(serde_json::Value::as_array);
        if !unify_const_generic_lists(impl_consts, pred_consts, &mut const_subst) {
            continue;
        }
        let types = subst
            .iter()
            .cloned()
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default();
        generic_n += 1;
        generic = Some((value, types));
    }
    if exact_n == 1 {
        return exact;
    }
    if exact_n > 1 {
        return None;
    }
    if generic_n == 1 {
        return generic;
    }
    None
}

/// `AssocType.value` is `skip_binder.value` of a `RegionBinder`.
/// Charon's `move_under_binder` stores type parameters as `Bound[1, i]`.
/// [`crate::front::clause_spec::substitute_type_vars`] matches `Bound[d]`
/// only at `binder_depth == d`, so wrap `d` poly binders around the
/// extracted value before subst (`FunctionDesc.cachedgraph`).
fn substitute_assoc_impl_binding(
    binding: &serde_json::Value,
    llbc: &Llbc,
    subst: &[serde_json::Value],
) -> serde_json::Value {
    if subst.is_empty() {
        return binding.clone();
    }
    let depth = assoc_binding_max_typevar_depth(binding, llbc, 0);
    let mut wrapped = binding.clone();
    for _ in 0..depth {
        wrapped = serde_json::json!({
            "regions": [],
            "skip_binder": wrapped,
        });
    }
    crate::front::clause_spec::substitute_type_vars(&mut wrapped, llbc, subst, &[]);
    let mut next = wrapped;
    for _ in 0..depth {
        match next.get("skip_binder") {
            Some(inner) => next = inner.clone(),
            None => break,
        }
    }
    next
}

fn assoc_binding_max_typevar_depth(ty: &serde_json::Value, llbc: &Llbc, hop: usize) -> u64 {
    if hop > 8 {
        return 0;
    }
    let ty = strip_ty_indirections(ty, llbc).unwrap_or(ty);
    if let Some(var) = ty.get("TypeVar") {
        if let Some(bound) = var.get("Bound").and_then(serde_json::Value::as_array) {
            return bound
                .first()
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
        }
        return 0;
    }
    let mut max_d = 0u64;
    if let Some(types) = ty
        .get("Adt")
        .and_then(|adt| adt.get("generics"))
        .and_then(|generics| generics.get("types"))
        .and_then(serde_json::Value::as_array)
    {
        for inner in types {
            max_d = max_d.max(assoc_binding_max_typevar_depth(inner, llbc, hop + 1));
        }
    }
    if let Some(pref) = ty.get("Ref") {
        let (inner, _) = ref_inner_and_kind(pref);
        if let Some(inner) = inner {
            max_d = max_d.max(assoc_binding_max_typevar_depth(inner, llbc, hop + 1));
        }
    }
    max_d
}

/// True when `ty` still names an impl type parameter: a `TypeVar` at
/// any De Bruijn depth, including one interned as `Deduplicated` and
/// one nested under a constructor (`Vec<T>`). Associated-type values
/// live under a `RegionBinder`; Charon `move_under_binder` stores the
/// parameter as `Bound[1, i]`.
fn assoc_impl_pattern_is_open(ty: &serde_json::Value, llbc: &Llbc) -> bool {
    assoc_impl_pattern_is_open_at(ty, llbc, 0)
}

fn assoc_impl_pattern_is_open_at(ty: &serde_json::Value, llbc: &Llbc, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    let ty = strip_ty_indirections(ty, llbc).unwrap_or(ty);
    if ty.get("TypeVar").is_some() {
        return true;
    }
    if let Some(types) = ty
        .get("Adt")
        .and_then(|adt| adt.get("generics"))
        .and_then(|generics| generics.get("types"))
        .and_then(serde_json::Value::as_array)
    {
        return types
            .iter()
            .any(|inner| assoc_impl_pattern_is_open_at(inner, llbc, depth + 1));
    }
    if let Some(pref) = ty.get("Ref") {
        let (inner, _) = ref_inner_and_kind(pref);
        return inner.is_some_and(|inner| assoc_impl_pattern_is_open_at(inner, llbc, depth + 1));
    }
    false
}

fn tyexpr_same(left: &serde_json::Value, right: &serde_json::Value, llbc: &Llbc) -> bool {
    match (ty_dedup_key(left), ty_dedup_key(right)) {
        (Some(a), Some(b)) if a == b => return true,
        _ => {}
    }
    let left = trait_payload_node(left, llbc).unwrap_or(left);
    let right = trait_payload_node(right, llbc).unwrap_or(right);
    match (ty_dedup_key(left), ty_dedup_key(right)) {
        (Some(a), Some(b)) if a == b => true,
        _ => left == right,
    }
}

fn trait_row_assoc_value<'a>(
    types: &'a [Option<majit_charon_reader::AssocType>],
    assoc: &serde_json::Value,
) -> Option<&'a serde_json::Value> {
    for entry in types.iter().flatten() {
        if entry.assoc.as_ref() != Some(assoc) {
            continue;
        }
        return entry.value.as_ref();
    }
    None
}

/// `types[entry].skip_binder.value` of `impl_id` whose `TraitType` kind
/// selects `assoc`. Same row shape [`Llbc::unique_trait_assoc_value`]
/// indexes, read off this impl instead of the unique one.
pub(in crate::front::mir) fn trait_impl_assoc_value<'a>(
    llbc: &'a Llbc,
    impl_id: u64,
    assoc: &serde_json::Value,
) -> Option<&'a serde_json::Value> {
    trait_row_assoc_value(llbc.trait_impl_types(impl_id as usize), assoc)
}

/// Recover the trait decl id a `TraitRef` names —
/// `trait_decl_ref.id`, behind the usual
/// `Value` / `Deduplicated` / `skip_binder` indirections.
pub(in crate::front::mir) fn traitref_decl_id(
    v: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> Option<u64> {
    crate::front::clause_spec::trait_decl_pred(traitref_unwrap(v, llbc, depth)?)?
        .get("id")?
        .as_u64()
}

/// Instantiation type arguments of a selected `TraitImpl` ref
/// (`kind.TraitImpl.generics.types`). Empty when the ref is not an impl
/// or names no type args. A generic associated-type binding (`Hasher = H`)
/// is substituted with this list (`FunctionDesc.cachedgraph`).
fn traitref_impl_type_subst(traitref: &serde_json::Value, llbc: &Llbc) -> Vec<serde_json::Value> {
    let Some(resolved) = traitref_unwrap(traitref, llbc, 0) else {
        return Vec::new();
    };
    let Some(generics) = resolved
        .get("kind")
        .and_then(|kind| kind.get("TraitImpl"))
        .and_then(|impl_ref| impl_ref.get("generics"))
    else {
        return Vec::new();
    };
    let generics = generics.get("skip_binder").unwrap_or(generics);
    generics
        .get("types")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default()
}

/// Recover the trait *impl* id a resolved `TraitRef` selected —
/// `kind.TraitImpl.id`, behind `Value` / `Deduplicated` and a
/// `PolyTraitRef` `skip_binder` (`Distinguish higher-ranked trait proofs`).
/// `None` when the ref is still a clause/builtin obligation rather than
/// a selected impl.
pub(in crate::front::mir) fn traitref_impl_id(
    v: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
) -> Option<u64> {
    traitref_unwrap(v, llbc, depth)?
        .get("kind")?
        .get("TraitImpl")?
        .get("id")?
        .as_u64()
}

/// Unwrap a `TraitRef`'s `Value` / `Deduplicated` indirections
/// to the underlying trait-ref object.
pub(in crate::front::mir) fn traitref_unwrap<'a>(
    v: &'a serde_json::Value,
    llbc: &'a Llbc,
    depth: usize,
) -> Option<&'a serde_json::Value> {
    if depth > 8 {
        return None;
    }
    let obj = v.as_object()?;
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        let body = llbc.dedup_trait_body(id)?;
        return traitref_unwrap(body, llbc, depth + 1);
    }
    if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return traitref_unwrap(&arr[1], llbc, depth + 1);
    }
    if let Some(inner) = obj.get("skip_binder") {
        return traitref_unwrap(inner, llbc, depth + 1);
    }
    Some(v)
}

/// Hash-cons identity of a type expression: the `Deduplicated` id or
/// the inline `Value: [id, …]` id.  Two type refs with the
/// same key denote the same monomorphized type.
pub(in crate::front::mir) fn ty_dedup_key(v: &serde_json::Value) -> Option<u64> {
    let obj = v.as_object()?;
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return Some(id);
    }
    obj.get("Value")?.as_array()?.first()?.as_u64()
}

/// `core::convert::From` — the trait `blanket_into_devirt` and
/// `from_impl_conversion` resolve by `TraitDecl.item_meta.name_path`.
pub(in crate::front::mir) fn trait_decl_is_convert_from(llbc: &Llbc, trait_id: u64) -> bool {
    llbc.trait_by_id(trait_id)
        .is_some_and(|td| td.item_meta.name_path_str() == "core::convert::From")
}

/// `core::convert::Into` — the trait `callee_is_blanket_into` selects.
pub(in crate::front::mir) fn trait_decl_is_convert_into(llbc: &Llbc, trait_id: u64) -> bool {
    llbc.trait_by_id(trait_id)
        .is_some_and(|td| td.item_meta.name_path_str() == "core::convert::Into")
}

fn trait_impl_decl_id(llbc: &Llbc, impl_id: u64) -> Option<u64> {
    llbc.trait_impls_raw()
        .get(impl_id as usize)?
        .get("impl_trait")?
        .get("id")
        .and_then(serde_json::Value::as_u64)
}

/// `U: From<T>` / `impl From<T> for U` stores `[U, T]`. Equal args
/// select the reflexive blanket `impl<T> From<T> for T`
/// (`IntoDevirt::Identity`).
pub(in crate::front::mir) fn from_trait_args_are_reflexive(types: &[serde_json::Value]) -> bool {
    types.len() == 2
        && match (ty_dedup_key(&types[0]), ty_dedup_key(&types[1])) {
            (Some(a), Some(b)) => a == b,
            _ => types[0] == types[1],
        }
}

/// The impl of `core::convert::From` whose `impl_trait` generics are
/// `[T, T]` — the reflexive blanket. `blanket_into_devirt` reads the
/// same pair off a `U: From<T>` obligation.
pub(in crate::front::mir) fn trait_impl_is_reflexive_from(llbc: &Llbc, impl_id: u64) -> bool {
    let Some(trait_id) = trait_impl_decl_id(llbc, impl_id) else {
        return false;
    };
    if !trait_decl_is_convert_from(llbc, trait_id) {
        return false;
    }
    llbc.trait_impls_raw()
        .get(impl_id as usize)
        .and_then(|row| row.get("impl_trait"))
        .and_then(|impl_trait| impl_trait.get("generics"))
        .and_then(|generics| generics.get("types"))
        .and_then(serde_json::Value::as_array)
        .is_some_and(|types| from_trait_args_are_reflexive(types))
}

/// FunDecl whose selected impl is `core::convert::From` (any `U: From<T>`).
pub(in crate::front::mir) fn fun_decl_is_convert_from_impl(llbc: &Llbc, fd: &FunDecl) -> bool {
    trait_impl_id_for_fundecl(fd)
        .and_then(|impl_id| trait_impl_decl_id(llbc, impl_id))
        .is_some_and(|trait_id| trait_decl_is_convert_from(llbc, trait_id))
}

/// FunDecl whose selected impl is `core::convert::Into`. The blanket
/// `impl<T, U: From<T>> Into<U> for T` never lifts (`blanket_into_devirt`).
pub(in crate::front::mir) fn fun_decl_is_convert_into_impl(llbc: &Llbc, fd: &FunDecl) -> bool {
    trait_impl_id_for_fundecl(fd)
        .and_then(|impl_id| trait_impl_decl_id(llbc, impl_id))
        .is_some_and(|trait_id| trait_decl_is_convert_into(llbc, trait_id))
}

/// `core::convert::TryFrom` — the obligation the blanket
/// `TryInto::try_into` forwards to (`blanket_into_devirt`).
pub(in crate::front::mir) fn trait_decl_is_convert_try_from(llbc: &Llbc, trait_id: u64) -> bool {
    llbc.trait_by_id(trait_id)
        .is_some_and(|td| td.item_meta.name_path_str() == "core::convert::TryFrom")
}

/// `core::convert::TryInto` — the trait the blanket
/// `core::convert::<Impl>::try_into` implements.
pub(in crate::front::mir) fn trait_decl_is_convert_try_into(llbc: &Llbc, trait_id: u64) -> bool {
    llbc.trait_by_id(trait_id)
        .is_some_and(|td| td.item_meta.name_path_str() == "core::convert::TryInto")
}

/// Method of `impl<T, U: TryFrom<T>> TryInto<U> for T` in `core::convert`.
///
/// The impl's trait is `TryInto` and the method where-clause is
/// `TryFrom`. That is `U::try_from(self)` (`description.py`
/// `ClassDesc.lookup`). A `try_into` leaf on any other impl is not
/// this blanket.
pub(in crate::front::mir) fn fun_decl_is_blanket_try_into(llbc: &Llbc, fd: &FunDecl) -> bool {
    if !fundecl_is_core_convert_direct_impl(fd) {
        return false;
    }
    let Some(impl_id) = trait_impl_id_for_fundecl(fd) else {
        return false;
    };
    let Some(trait_id) = trait_impl_decl_id(llbc, impl_id) else {
        return false;
    };
    if !trait_decl_is_convert_try_into(llbc, trait_id) {
        return false;
    }
    fd.generics.as_ref().is_some_and(|generics| {
        generics.trait_clauses.iter().any(|clause| {
            clause
                .trait_id
                .is_some_and(|id| trait_decl_is_convert_try_from(llbc, id))
        })
    })
}

/// `core::convert::<Impl>::{method}` — an impl directly in
/// `core::convert`, not `core::convert::num`. The leaf is not compared.
fn fundecl_is_core_convert_direct_impl(fd: &FunDecl) -> bool {
    let segs: Vec<&NameSeg> = fd.item_meta.template_name().collect();
    matches!(
        segs.as_slice(),
        [
            NameSeg::Ident {
                ident: (crate_name, _),
            },
            NameSeg::Ident { ident: (module, _) },
            NameSeg::Impl { .. },
            NameSeg::Ident { .. },
        ] if crate_name == "core" && module == "convert"
    )
}

/// FunDecl of the reflexive `impl<T> From<T> for T`. Direct calls alias
/// (`is_reflexive_from`); a fn-item value is
/// `FunctionDesc.getuniquegraph` of that instantiation
/// (`description.py` `specialize`, `bookkeeper.py` `getdesc`).
pub(in crate::front::mir) fn fun_decl_is_reflexive_from(llbc: &Llbc, fd: &FunDecl) -> bool {
    trait_impl_id_for_fundecl(fd).is_some_and(|impl_id| trait_impl_is_reflexive_from(llbc, impl_id))
}

/// `alloc::string::ToString` — the trait whose `to_string` is `str(value)`
/// (`unaryop.py` `SomeObject.str`, `rmodel.py` `Repr.rtype_str`,
/// `rstr.py` `AbstractStringRepr.ll_str`).
pub(in crate::front::mir) fn trait_decl_is_to_string(llbc: &Llbc, trait_id: u64) -> bool {
    llbc.trait_by_id(trait_id)
        .is_some_and(|td| td.item_meta.name_path_str() == "alloc::string::ToString")
}

/// FunDecl whose selected impl is `alloc::string::ToString`.
pub(in crate::front::mir) fn fun_decl_is_to_string(llbc: &Llbc, fd: &FunDecl) -> bool {
    trait_impl_id_for_fundecl(fd)
        .and_then(|impl_id| trait_impl_decl_id(llbc, impl_id))
        .is_some_and(|trait_id| trait_decl_is_to_string(llbc, trait_id))
}

/// Substituted receiver of `ToString::to_string` is string-family:
/// `str(s)` (`unaryop.py` `SomeObject.str` annotates a fresh
/// `SomeString()`; `rmodel.py` `Repr.rtype_str` emits
/// `gendirectcall(self.ll_str, v)`; `rstr.py` `AbstractStringRepr.ll_str`).
/// Direct calls lower to `UnaryOp "str"`; a fn-item value is
/// `FunctionDesc.getuniquegraph` of that instantiation
/// (`description.py` `specialize`, `bookkeeper.py` `getdesc`).
pub(in crate::front::mir) fn to_string_instantiation_is_string_str(
    llbc: &Llbc,
    fd: &FunDecl,
    types: &[serde_json::Value],
    const_generics: &[serde_json::Value],
) -> bool {
    if !fun_decl_is_to_string(llbc, fd) {
        return false;
    }
    let Some(src) = fd.signature.inputs.first() else {
        return false;
    };
    let ty = crate::front::clause_spec::subst_tyref(src, llbc, types, const_generics);
    tyref_is_string_family(&ty, llbc)
}

/// [`to_string_instantiation_is_string_str`] of a call / `FnDef`
/// constant's `generics`. `None` type arguments leave the generic template.
pub(in crate::front::mir) fn fun_decl_to_string_is_string_str(
    llbc: &Llbc,
    fd: &FunDecl,
    generics: &serde_json::Value,
) -> bool {
    let Some((types, const_generics)) =
        crate::front::clause_spec::concrete_type_args(generics, llbc)
    else {
        return false;
    };
    to_string_instantiation_is_string_str(llbc, fd, &types, &const_generics)
}

/// Lattice cell of a `String` return binding.
///
/// `annrpython.py` `RPythonAnnotator.binding` starts a return var at
/// `s_ImpossibleValue` (`Uninit`); `setbinding` / `flowin` join sources
/// until stable. `Uninit ∪ X = X`; any `NotStr` source wins.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum StrReturnClass {
    Uninit,
    Str,
    NotStr,
}

fn str_return_class_join(a: StrReturnClass, b: StrReturnClass) -> StrReturnClass {
    use StrReturnClass::*;
    match (a, b) {
        (Uninit, x) | (x, Uninit) => x,
        (Str, Str) => Str,
        _ => NotStr,
    }
}

/// `-> String` whose return value is always already-STR
/// (`rstr.py` `StringRepr.lowleveltype` / `AbstractStringRepr.ll_str`).
///
/// Representation is a property of the body, not of JIT admission:
/// `policy.py` `JitPolicy.look_inside_graph` never changes a function's
/// lltype. A residual native still returns rust-heap `String` by ABI
/// (`helper_return_to_i64` has no `String` arm); the codewriter converts
/// once at `jtransform.py` `handle_residual_call`
/// (`lowlevel_string.rs` `jit_ll_str_from_rust_string`).
///
/// The return binding is the union of every definition that reaches the
/// return place, followed through copies/moves/temporaries and across
/// blocks (`annrpython.py` `RPythonAnnotator.recursivecall` /
/// `addpendingblock` / `reflowpendingblock` / `flowin`). A rust-heap
/// `String` source (`format!`, `String::new`/`from`, `push_str`, an
/// opaque `String` call) makes the union `NotStr`. Recursion starts at
/// `Uninit` (ImpossibleValue), never at `Str`: a cycle with no
/// non-recursive STR source stays `Uninit` and is not identity; a
/// recursive function whose every non-recursive source is STR joins to
/// `Str` and reflows callers, the annotator's notify-on-returnblock
/// fixpoint. A `String` formal that is returned unchanged is the union
/// of reaching actuals (`bookkeeper.py` `Bookkeeper.pbc_call`).
pub(in crate::front::mir) fn fun_decl_string_return_is_ll_str_identity(
    llbc: &Llbc,
    fd: &FunDecl,
) -> bool {
    string_return_is_ll_str(llbc, fd)
}

fn string_return_is_ll_str(llbc: &Llbc, fd: &FunDecl) -> bool {
    if !tyref_is_rust_heap_string(&fd.signature.output, llbc) {
        return false;
    }
    if !fd.has_unstructured_body() {
        return false;
    }
    matches!(string_return_class_of(llbc, fd.def_id), StrReturnClass::Str)
}

/// Return-var binding of `start_id`, computed as the annotator's
/// union-until-stable over the String-returning call closure. The maps
/// are that query's `binding(getreturnvar())` and start-block
/// `inputcells`, discarded when the query returns — not a persistent
/// name side-table.
///
/// Formals of rust-heap `String` start from callers' actuals
/// (`annrpython.py` `RPythonAnnotator.recursivecall` /
/// `bookkeeper.py` `Bookkeeper.pbc_call` union `inputcells` into the
/// start block). Public, address-taken, trait-impl, and trait-provided
/// functions keep those formals `NotStr`
/// (`string_formals_are_external`): some caller outside the Regular-call
/// family may pass a native String. The loop is `addpendingblock` /
/// `reflowpendingblock` until the join is stable.
fn string_return_class_of(llbc: &Llbc, start_id: u64) -> StrReturnClass {
    let mut worklist = string_return_closure(llbc, start_id);
    if worklist.is_empty() {
        return StrReturnClass::Uninit;
    }
    // Caller actuals only matter when a private rust-heap `String`
    // formal can be returned (`recursivecall` `inputcells`). A `&str`
    // identity, and a trait-dispatch / public / address-taken method,
    // needs no whole-program scan.
    let needs_formal_union = worklist_has_private_string_formal(llbc, &worklist);
    let address_taken = if needs_formal_union {
        expand_string_return_callers(llbc, &mut worklist);
        collect_address_taken_funs(llbc)
    } else {
        std::collections::HashSet::new()
    };
    let workset: std::collections::HashSet<u64> = worklist.iter().copied().collect();
    let call_sites = if needs_formal_union {
        collect_regular_call_sites(llbc, &workset)
    } else {
        Vec::new()
    };
    let mut classes: std::collections::HashMap<u64, StrReturnClass> = worklist
        .iter()
        .copied()
        .map(|id| (id, StrReturnClass::Uninit))
        .collect();
    let mut formal_seeds: std::collections::HashMap<(u64, usize), StrReturnClass> =
        std::collections::HashMap::new();
    for &id in &worklist {
        seed_string_formals(llbc, id, &address_taken, &mut formal_seeds);
    }
    loop {
        let mut changed = false;
        for &id in &worklist {
            let Some(fd) = llbc.fn_by_id(id) else {
                continue;
            };
            let (next, call_actuals) =
                string_return_class_in_body(llbc, fd, &classes, &formal_seeds);
            if classes.get(&id).copied() != Some(next) {
                classes.insert(id, next);
                changed = true;
            }
            if needs_formal_union {
                for (callee, index, class) in call_actuals {
                    if !workset.contains(&callee) {
                        continue;
                    }
                    if union_string_formal_actual(llbc, callee, index, class, &mut formal_seeds) {
                        changed = true;
                    }
                }
            }
        }
        for site in &call_sites {
            for (i, arg) in site.args.iter().enumerate() {
                let class = operand_ty_str_class(llbc, arg);
                if union_string_formal_actual(llbc, site.callee, i + 1, class, &mut formal_seeds) {
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    classes
        .get(&start_id)
        .copied()
        .unwrap_or(StrReturnClass::Uninit)
}

/// Callers the Regular-call scan cannot enumerate
/// (`bookkeeper.py` `Bookkeeper.pbc_call`: a call family the annotator
/// cannot list gets no narrowed `inputcells`). Address-taken is the
/// set collected for this query, or empty when it is not yet known.
fn string_formals_are_external(
    llbc: &Llbc,
    fd: &FunDecl,
    address_taken: &std::collections::HashSet<u64>,
) -> bool {
    fd.item_meta.attr_info.public
        || address_taken.contains(&fd.def_id)
        || fd.item_meta.trait_impl_id().is_some()
        || llbc.iter_trait_decls().any(|td| {
            td.methods
                .iter()
                .any(|method| method.default_id == Some(fd.def_id))
        })
}

fn worklist_has_private_string_formal(llbc: &Llbc, worklist: &[u64]) -> bool {
    let no_address_taken = std::collections::HashSet::new();
    for &id in worklist {
        let Some(fd) = llbc.fn_by_id(id) else {
            continue;
        };
        if string_formals_are_external(llbc, fd, &no_address_taken) {
            continue;
        }
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        let arg_count = body.locals.arg_count as usize;
        for index in 1..=arg_count {
            let Some(local) = body.locals.locals.get(index) else {
                continue;
            };
            if tyref_is_rust_heap_string(&local.ty, llbc) {
                return true;
            }
        }
    }
    false
}

fn expand_string_return_callers(llbc: &Llbc, worklist: &mut Vec<u64>) {
    let mut seen: std::collections::HashSet<u64> = worklist.iter().copied().collect();
    loop {
        let mut added = false;
        for fd in llbc.iter_fun_decls() {
            if seen.contains(&fd.def_id) {
                continue;
            }
            if !tyref_is_rust_heap_string(&fd.signature.output, llbc) {
                continue;
            }
            if !fd.has_unstructured_body() {
                continue;
            }
            let Some(body) = fd.unstructured_transient() else {
                continue;
            };
            let mut calls_worklist = false;
            for_each_regular_fun_call(llbc, &body, |callee| {
                if seen.contains(&callee) {
                    calls_worklist = true;
                }
            });
            if calls_worklist {
                worklist.push(fd.def_id);
                seen.insert(fd.def_id);
                added = true;
            }
        }
        if !added {
            break;
        }
    }
}

fn collect_address_taken_funs(llbc: &Llbc) -> std::collections::HashSet<u64> {
    let mut out = std::collections::HashSet::new();
    for fd in llbc.iter_fun_decls() {
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        for block in body.body() {
            for stmt in &block.statements {
                if let Ok(StmtKind::Assign(_, rvalue)) = stmt.stmt_kind_ref() {
                    visit_rvalue_fn_defs(llbc, rvalue, &mut out);
                }
            }
            let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
                continue;
            };
            match &call.func {
                CallFunc::Regular(reg) => {
                    if let CallKind::Ptr(v) = &reg.kind
                        && let Some(id) =
                            majit_charon_reader::ullbc::const_fn_def_regular_id(llbc, v)
                    {
                        out.insert(id);
                    }
                }
                CallFunc::Dynamic(op, _) => visit_operand_fn_def(llbc, op, &mut out),
                CallFunc::Unknown => {}
            }
            for arg in &call.args {
                visit_operand_fn_def(llbc, arg, &mut out);
            }
        }
    }
    out
}

fn visit_rvalue_fn_defs(llbc: &Llbc, rvalue: &Rvalue, out: &mut std::collections::HashSet<u64>) {
    match rvalue {
        Rvalue::Use(op, _)
        | Rvalue::UnaryOp(_, op)
        | Rvalue::Cast(_, op, _)
        | Rvalue::ShallowInitBox(op, _) => visit_operand_fn_def(llbc, op, out),
        Rvalue::BinaryOp(_, a, b) => {
            visit_operand_fn_def(llbc, a, out);
            visit_operand_fn_def(llbc, b, out);
        }
        Rvalue::Aggregate(_, ops) => {
            for op in ops {
                visit_operand_fn_def(llbc, op, out);
            }
        }
        Rvalue::Repeat { operand, .. } => visit_operand_fn_def(llbc, operand, out),
        _ => {}
    }
}

fn visit_operand_fn_def(llbc: &Llbc, op: &Operand, out: &mut std::collections::HashSet<u64>) {
    if let Some(id) = operand_fundef(llbc, op) {
        out.insert(id);
    }
}

struct RegularCallSite {
    callee: u64,
    args: Vec<Operand>,
}

fn collect_regular_call_sites(
    llbc: &Llbc,
    workset: &std::collections::HashSet<u64>,
) -> Vec<RegularCallSite> {
    let mut out = Vec::new();
    for fd in llbc.iter_fun_decls() {
        if workset.contains(&fd.def_id) {
            continue;
        }
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        let forward = forward_reachable_mask(llbc, &body);
        for (bb_idx, block) in body.body().iter().enumerate() {
            if !forward.get(bb_idx).copied().unwrap_or(false) || block.is_cleanup {
                continue;
            }
            let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
                continue;
            };
            let CallFunc::Regular(reg) = &call.func else {
                continue;
            };
            let Some(callee) = regular_call_fun_decl_id(&reg.kind) else {
                continue;
            };
            if !workset.contains(&callee) {
                continue;
            }
            out.push(RegularCallSite {
                callee,
                args: call.args.clone(),
            });
        }
    }
    out
}

fn seed_string_formals(
    llbc: &Llbc,
    id: u64,
    address_taken: &std::collections::HashSet<u64>,
    formal_seeds: &mut std::collections::HashMap<(u64, usize), StrReturnClass>,
) {
    let Some(fd) = llbc.fn_by_id(id) else {
        return;
    };
    let Some(body) = fd.unstructured_transient() else {
        return;
    };
    let arg_count = body.locals.arg_count as usize;
    let external = string_formals_are_external(llbc, fd, address_taken);
    for index in 1..=arg_count {
        let Some(local) = body.locals.locals.get(index) else {
            continue;
        };
        let class = if to_string_input_is_rstr_ll_str(llbc, &local.ty) {
            StrReturnClass::Str
        } else if tyref_is_rust_heap_string(&local.ty, llbc) {
            if external {
                StrReturnClass::NotStr
            } else {
                StrReturnClass::Uninit
            }
        } else {
            StrReturnClass::NotStr
        };
        formal_seeds.insert((id, index), class);
    }
}

fn union_string_formal_actual(
    llbc: &Llbc,
    callee: u64,
    index: usize,
    class: StrReturnClass,
    formal_seeds: &mut std::collections::HashMap<(u64, usize), StrReturnClass>,
) -> bool {
    let Some(fd) = llbc.fn_by_id(callee) else {
        return false;
    };
    let Some(body) = fd.unstructured_transient() else {
        return false;
    };
    let Some(local) = body.locals.locals.get(index) else {
        return false;
    };
    if !tyref_is_rust_heap_string(&local.ty, llbc) {
        return false;
    }
    let key = (callee, index);
    let prev = formal_seeds
        .get(&key)
        .copied()
        .unwrap_or(StrReturnClass::Uninit);
    let joined = str_return_class_join(prev, class);
    if joined != prev {
        formal_seeds.insert(key, joined);
        true
    } else {
        false
    }
}

fn operand_ty_str_class(llbc: &Llbc, op: &Operand) -> StrReturnClass {
    match op {
        Operand::Copy(place) | Operand::Move(place) => ty_str_class(llbc, &place.ty),
        Operand::Const(_) => const_operand_tyref(op, llbc)
            .map(|ty| ty_str_class(llbc, &ty))
            .unwrap_or(StrReturnClass::NotStr),
    }
}

fn string_return_closure(llbc: &Llbc, start_id: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![start_id];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(fd) = llbc.fn_by_id(id) else {
            continue;
        };
        if !tyref_is_rust_heap_string(&fd.signature.output, llbc) {
            continue;
        }
        if !fd.has_unstructured_body() {
            continue;
        }
        out.push(id);
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        for_each_regular_fun_call(llbc, &body, |callee| stack.push(callee));
    }
    out
}

fn for_each_regular_fun_call(llbc: &Llbc, body: &Unstructured, mut visit: impl FnMut(u64)) {
    let forward = forward_reachable_mask(llbc, body);
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) || block.is_cleanup {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        if let Some(id) = regular_call_fun_decl_id(&reg.kind) {
            visit(id);
        }
    }
}

fn string_return_class_in_body(
    llbc: &Llbc,
    fd: &FunDecl,
    classes: &std::collections::HashMap<u64, StrReturnClass>,
    formal_seeds: &std::collections::HashMap<(u64, usize), StrReturnClass>,
) -> (StrReturnClass, Vec<(u64, usize, StrReturnClass)>) {
    let Some(body) = fd.unstructured_transient() else {
        return (StrReturnClass::Uninit, Vec::new());
    };
    let n_locals = body.locals.locals.len();
    if n_locals == 0 {
        return (StrReturnClass::Uninit, Vec::new());
    }
    let n_blocks = body.body().len();
    let forward = forward_reachable_mask(llbc, &body);
    let mut entry = vec![vec![StrReturnClass::Uninit; n_locals]; n_blocks];
    let arg_count = body.locals.arg_count as usize;
    // Formals of already-STR `&str` start `Str` from the declared type.
    // Rust-heap `String` formals are the union of reaching actuals
    // (`annrpython.py` `RPythonAnnotator.recursivecall` /
    // `addpendingblock`), seeded by `seed_string_formals`:
    // `string_formals_are_external` stays `NotStr`.
    for index in 1..=arg_count {
        let Some(local) = body.locals.locals.get(index) else {
            continue;
        };
        entry[0][index] = formal_seeds
            .get(&(fd.def_id, index))
            .copied()
            .unwrap_or_else(|| {
                if to_string_input_is_rstr_ll_str(llbc, &local.ty) {
                    StrReturnClass::Str
                } else {
                    StrReturnClass::NotStr
                }
            });
    }
    let mut work = vec![0usize];
    let mut queued = vec![false; n_blocks];
    queued[0] = true;
    // `annrpython.py` `RPythonAnnotator.addpendingblock` schedules a
    // block on first reach (`block not in self.annotated`) even when
    // the incoming cells are still `s_ImpossibleValue`. Lattice change
    // is a later `reflowpendingblock`, not the first visit.
    let mut visited = vec![false; n_blocks];
    visited[0] = true;
    let mut return_class = StrReturnClass::Uninit;
    let mut call_actuals = Vec::new();
    while let Some(bb) = work.pop() {
        queued[bb] = false;
        if !forward.get(bb).copied().unwrap_or(false) || body.body()[bb].is_cleanup {
            continue;
        }
        let mut state = entry[bb].clone();
        for stmt in &body.body()[bb].statements {
            let Ok(kind) = stmt.stmt_kind_ref() else {
                continue;
            };
            match kind {
                StmtKind::StorageLive(i) | StmtKind::StorageDead(i) => {
                    let i = *i as usize;
                    if i < state.len() {
                        state[i] = StrReturnClass::Uninit;
                    }
                }
                StmtKind::Assign(place, rvalue) => {
                    let class = rvalue_str_class(llbc, rvalue, &mut state);
                    assign_str_class(place, class, &mut state);
                }
                _ => {}
            }
        }
        let Ok(term) = body.body()[bb].term_ref(llbc) else {
            continue;
        };
        match term {
            TermKind::Call { call, .. } => {
                if let CallFunc::Regular(reg) = &call.func
                    && let Some(callee) = regular_call_fun_decl_id(&reg.kind)
                {
                    for (i, arg) in call.args.iter().enumerate() {
                        let class = operand_str_class(llbc, arg, &state);
                        call_actuals.push((callee, i + 1, class));
                    }
                }
                let class = call_str_class(llbc, call, classes);
                assign_str_class(&call.dest, class, &mut state);
            }
            TermKind::Return => {
                return_class = str_return_class_join(return_class, state[0]);
            }
            _ => {}
        }
        for succ in successor_blocks(llbc, &body, bb, true) {
            if succ >= n_blocks
                || !forward.get(succ).copied().unwrap_or(false)
                || body.body()[succ].is_cleanup
            {
                continue;
            }
            let mut changed = false;
            for (slot, class) in entry[succ].iter_mut().zip(state.iter().copied()) {
                let joined = str_return_class_join(*slot, class);
                if joined != *slot {
                    *slot = joined;
                    changed = true;
                }
            }
            let first = !visited[succ];
            if first {
                visited[succ] = true;
            }
            if (first || changed) && !queued[succ] {
                queued[succ] = true;
                work.push(succ);
            }
        }
    }
    (return_class, call_actuals)
}

fn rvalue_str_class(llbc: &Llbc, rvalue: &Rvalue, state: &mut [StrReturnClass]) -> StrReturnClass {
    match rvalue {
        Rvalue::Ref { place, kind, .. } if borrow_kind_is_exclusive(kind) => {
            kill_str_class(place, state);
            StrReturnClass::NotStr
        }
        Rvalue::RawPtr { place, kind, .. } if borrow_kind_is_exclusive(kind) => {
            kill_str_class(place, state);
            StrReturnClass::NotStr
        }
        Rvalue::Use(op, _) => operand_str_class(llbc, op, state),
        _ => StrReturnClass::NotStr,
    }
}

fn operand_str_class(llbc: &Llbc, op: &Operand, state: &[StrReturnClass]) -> StrReturnClass {
    match op {
        Operand::Copy(place) | Operand::Move(place) => place_str_class(llbc, place, state),
        Operand::Const(_) => const_operand_tyref(op, llbc)
            .map(|ty| ty_str_class(llbc, &ty))
            .unwrap_or(StrReturnClass::NotStr),
    }
}

fn place_str_class(llbc: &Llbc, place: &Place, state: &[StrReturnClass]) -> StrReturnClass {
    match place.kind {
        PlaceKind::Local(i) => state
            .get(i as usize)
            .copied()
            .unwrap_or(StrReturnClass::Uninit),
        PlaceKind::Projection(..) => ty_str_class(llbc, &place.ty),
        PlaceKind::Global { .. } | PlaceKind::Unknown => StrReturnClass::NotStr,
    }
}

fn ty_str_class(llbc: &Llbc, ty: &TyRef) -> StrReturnClass {
    if to_string_input_is_rstr_ll_str(llbc, ty) {
        StrReturnClass::Str
    } else {
        StrReturnClass::NotStr
    }
}

fn kill_str_class(place: &Place, state: &mut [StrReturnClass]) {
    if let Some(root) = place_root_local(place)
        && root < state.len()
    {
        state[root] = StrReturnClass::NotStr;
    }
}

fn assign_str_class(place: &Place, class: StrReturnClass, state: &mut [StrReturnClass]) {
    match place.kind {
        PlaceKind::Local(i) => {
            let i = i as usize;
            if i < state.len() {
                state[i] = class;
            }
        }
        PlaceKind::Projection(..) => kill_str_class(place, state),
        PlaceKind::Global { .. } | PlaceKind::Unknown => {}
    }
}

fn call_str_class(
    llbc: &Llbc,
    call: &CallPayload,
    classes: &std::collections::HashMap<u64, StrReturnClass>,
) -> StrReturnClass {
    // Opaque `ToString::to_string` of already-STR is a STR source even
    // though the FunDecl has no body (`rstr.py` `AbstractStringRepr.ll_str`).
    if call_is_rstr_to_string(llbc, call) {
        return StrReturnClass::Str;
    }
    if to_string_input_is_rstr_ll_str(llbc, &call.dest.ty) {
        return StrReturnClass::Str;
    }
    let CallFunc::Regular(reg) = &call.func else {
        return StrReturnClass::NotStr;
    };
    let Some(id) = regular_call_fun_decl_id(&reg.kind) else {
        return StrReturnClass::NotStr;
    };
    // The callee's class is its body class whether or not the JIT
    // enters (`rstr.py` `StringRepr.lowleveltype`). Residual ABI is
    // converted at `handle_residual_call`, not by typing the callee
    // `NotStr`.
    classes.get(&id).copied().unwrap_or(StrReturnClass::NotStr)
}

/// `ToString::to_string` of an already-STR word: the call-site lowering
/// emits `UnaryOp "str"` (`Repr.rtype_str` / `AbstractStringRepr.ll_str`).
fn call_is_rstr_to_string(llbc: &Llbc, call: &CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    let Some(id) = regular_call_fun_decl_id(&reg.kind) else {
        return false;
    };
    let Some(callee) = llbc.fn_by_id(id) else {
        return false;
    };
    if !fun_decl_is_to_string(llbc, callee) {
        return false;
    }
    let input_ty = crate::front::clause_spec::concrete_type_args(&*reg.generics, llbc)
        .and_then(|(types, const_generics)| {
            callee.signature.inputs.first().map(|src| {
                crate::front::clause_spec::subst_tyref(src, llbc, &types, &const_generics)
            })
        })
        .or_else(|| callee.signature.inputs.first().cloned());
    input_ty.is_some_and(|ty| to_string_input_is_rstr_ll_str(llbc, &ty))
}

/// Already-STR receiver of `to_string`. A rust-heap `String` is the
/// copy residual, not `AbstractStringRepr.ll_str` identity.
fn to_string_input_is_rstr_ll_str(llbc: &Llbc, ty: &TyRef) -> bool {
    !tyref_is_rust_heap_string(ty, llbc)
        && (tyref_is_string_value(ty, llbc) || tyref_is_cow_str(ty, llbc))
}

/// Outcome of devirtualizing a blanket `core::convert::<Impl>::into`
/// or `try_into` callsite — see `Lowering::blanket_into_devirt`.
pub(in crate::front::mir) enum IntoDevirt {
    /// The reflexive `impl<T> From<T> for T` was selected — the call
    /// is a `T -> T` identity conversion.
    Identity,
    /// A concrete `impl From<T> for U` was selected. `segments` are that
    /// `from` function's harvest path (`spec_segments`); `fn_id` is the
    /// FunDecl stamp uses (`Bookkeeper.getdesc` of this `from`).
    Target { segments: Vec<String>, fn_id: u64 },
}

/// Render a Charon `DynTrait` body to `dyn <trait-leaf>`.  Falls back to
/// `dyn` when the predicate shape does not expose a resolvable trait id.
pub(in crate::front::mir) fn charon_dyn_trait_to_ast_string(
    dynt: &serde_json::Value,
    llbc: &Llbc,
) -> String {
    // Charon nests the principal trait id a few ways across revisions;
    // scan for the first `{"trait_decl_id": <id>}` and resolve it to
    // the trait's leaf name. `DynTrait { id }` is the same principal.
    match json_dyn_trait_decl_id(dynt)
        .or_else(|| json_dyn_predicate_principal_trait_id(dynt))
        .and_then(|id| llbc.trait_by_id(id))
    {
        Some(td) => {
            let name = td.item_meta.name_path_str();
            let leaf = name.rsplit("::").next().unwrap_or(&name);
            format!("dyn {leaf}")
        }
        None => "dyn".to_string(),
    }
}

/// Map a Charon `Literal` type body to its Rust spelling.
pub(crate) fn charon_literal_to_ast_string(lit: &serde_json::Value) -> String {
    if let Some(atom) = lit.as_str() {
        return match atom {
            "Bool" => "bool",
            "Char" => "char",
            other => return format!("??lit_atom_{other}"),
        }
        .to_string();
    }
    if let Some(obj) = lit.as_object() {
        if let Some(int) = obj.get("Integer").and_then(serde_json::Value::as_object) {
            if let Some(kind) = int.get("Signed").and_then(serde_json::Value::as_str) {
                return charon_int_kind_to_rust(kind, true);
            }
            if let Some(kind) = int.get("Unsigned").and_then(serde_json::Value::as_str) {
                return charon_int_kind_to_rust(kind, false);
            }
        }
        if let Some(float) = obj.get("Float").and_then(serde_json::Value::as_str) {
            return match float {
                "F16" => "f16",
                "F32" => "f32",
                "F64" => "f64",
                "F128" => "f128",
                other => return format!("??float_{other}"),
            }
            .to_string();
        }
    }
    "??lit".to_string()
}

/// Translate a Charon integer-kind tag (`"I64"`, `"Usize"`, `"U8"`, …)
/// to its Rust spelling.  `signed` disambiguates the `Isize`/`Usize`
/// spelling when the kind tag itself omits the sign.
pub(in crate::front::mir) fn charon_int_kind_to_rust(kind: &str, signed: bool) -> String {
    let lowered = kind.to_ascii_lowercase();
    // Kind tags already carry the leading `i`/`u` for most widths
    // (`I64` -> `i64`, `U8` -> `u8`, `Usize` -> `usize`).  The single
    // `Integer` form may hand back a bare width — fall back to `signed`.
    if lowered.starts_with('i') || lowered.starts_with('u') {
        return lowered;
    }
    if signed {
        format!("i{lowered}")
    } else {
        format!("u{lowered}")
    }
}

/// By-value intern of this ADT is the integer word (`history.getkind`
/// of the payload). `&T` is that same word: a fieldless-enum borrow is
/// the tag, and a `repr(transparent)` scalar wrapper is the inner
/// integer (`tyref_is_borrowed_transparent_scalar` /
/// `discover_transparent_scalar_kinds` /
/// `external_transparent_scalar_kinds`). The intern-key spelling of a
/// generic ADT type argument therefore erases `&`. A non-transparent
/// one-integer tuple struct is still interior `Ptr(T)` and is not this.
fn adt_def_is_integer_word(def_id: u64, llbc: &Llbc, stack: &mut Vec<u64>) -> bool {
    if stack.contains(&def_id) {
        return false;
    }
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    if type_decl_is_fieldless_enum(td, llbc) {
        return true;
    }
    if llbc
        .transparent_scalar_kind(td.item_meta.name_path_str())
        .is_some()
    {
        return true;
    }
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return false;
    };
    if !td.is_repr_transparent() {
        return false;
    }
    let [field] = fields.as_slice() else {
        return false;
    };
    if one_word_integer_scalar_value_type(&field.ty, llbc).is_some() {
        return true;
    }
    let Some(node) = tyref_node(&field.ty, llbc).and_then(|n| strip_ty_indirections(n, llbc))
    else {
        return false;
    };
    let Some(inner_id) = adt_node_def_id(node) else {
        return false;
    };
    stack.push(def_id);
    let ok = adt_def_is_integer_word(inner_id, llbc, stack);
    stack.pop();
    ok
}

/// `ty` is `&T` / `&mut T` of raw storage (`type_arg_referent_is_raw_storage`).
/// Intern ROW of that argument is interior `Ptr(T)` (`history.getkind` of
/// `Ptr` when `TO._gckind == raw`). A scalar, integer-word, GC, str, or
/// closure borrow is not this. Kept out of [`ty_is_raw_address`]: a
/// borrowed raw struct parameter stays `Ref` (`RootScope::get`).
fn tyref_is_raw_storage_borrow(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    type_arg_referent_is_raw_storage(node, llbc, gc_struct_ids, raw_alloc_flavor_structs)
}

/// Keep `&` / `&mut` on a generic ADT type argument when the referent is
/// raw storage (`adt_def_is_raw_storage`). By-value that ADT is inline
/// (or its own raw-malloc intern); `&T` is an interior pointer
/// (`lltype` `Ptr(T)` / `_interior_ptr`). A scalar, str-family, GC
/// class, closure, or integer-word referent (`adt_def_is_integer_word`)
/// is the same representation with or without `&`, so the prefix is
/// erased — the same as top-level [`charon_type_value_to_ast_string`].
fn type_arg_referent_is_raw_storage(
    t: &serde_json::Value,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
) -> bool {
    let node = strip_ty_indirections(t, llbc).unwrap_or(t);
    let Some(r) = node.as_object().and_then(|o| o.get("Ref")) else {
        return false;
    };
    let Some(pointee) = r.as_array().and_then(|arr| arr.get(1)) else {
        return false;
    };
    let pointee = strip_ty_indirections(pointee, llbc).unwrap_or(pointee);
    if pointee.get("Scalar").is_some() {
        return false;
    }
    let Some(def_id) = adt_node_def_id(pointee) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    if type_decl_is_closure_env(td) || type_decl_is_builtin_adt(td) {
        return false;
    }
    let path = td.item_meta.name_path_str();
    let leaf = path.rsplit("::").next().unwrap_or(path);
    let canon = strip_crate_prefix(&path);
    if is_str_family_class_root(&canon)
        || is_str_family_class_root(leaf)
        || is_rstr_str_layout_declaration(td.item_meta.name_path_str())
    {
        return false;
    }
    // A `repr(transparent)` scalar wrapper's borrow is the word
    // (`tyref_is_borrowed_transparent_scalar`); keeping `&` intern'd a
    // `Ptr` beside the by-value `Integer`. A non-transparent one-integer
    // tuple struct is still an interior `Ptr(T)` and keeps the prefix.
    if adt_def_is_integer_word(def_id, llbc, &mut Vec::new()) {
        return false;
    }
    if !adt_node_type_subst(pointee, llbc).is_empty() {
        return adt_def_is_raw_storage_at(
            def_id,
            Some(pointee),
            llbc,
            gc_struct_ids,
            no_immutable_fields(),
            raw_alloc_flavor_structs,
            &mut Vec::new(),
        );
    }
    adt_def_is_raw_storage(
        def_id,
        llbc,
        gc_struct_ids,
        no_immutable_fields(),
        raw_alloc_flavor_structs,
        &mut Vec::new(),
    )
}

/// Render an ADT head's generic type-arguments (`generics.types[]`) to
/// their AST strings, dropping the default allocator / hasher type-args
/// Charon makes explicit (`Vec<T, Global>`, `HashMap<K, V, RandomState,
/// Global>`).  Empty when the head carries no type-arguments.  Shared by
/// [`charon_adt_to_ast_string`] (full type printer) and
/// [`adt_head_instantiation_suffix`] (variant-class projection) so a
/// rendered type and its `<…>` class suffix spell one instantiation
/// identically.  Tombstoned-leaf ADT arguments in the suffix path go
/// through [`render_adt_suffix_type_args`] instead, so two declarations
/// that share a leaf (`alloc::layout::Layout` beside
/// `typeobject::Layout`) do not intern one `Result<Layout,_>::Ok`.
pub(in crate::front::mir) fn render_adt_type_args(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    depth: usize,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<String> {
    // `value_type_inputs` is a OnceLock filled by `harvest_declared_gc_facts`.
    // That harvest walks `field_is_zst` → `is_unit_type` →
    // `charon_type_value_to_ast_string` → here. `OnceLock` is not
    // reentrant, so this spelling must not `get_or_init`. An empty set
    // during the fill treats a declared-GC seed as a field walk; the
    // harvest path only compares the spelling to `()`.
    let empty_gc_struct_ids = std::collections::HashSet::new();
    let empty_raw_alloc_flavor = std::collections::HashSet::new();
    let (gc_struct_ids, raw_alloc_flavor_structs) = llbc_derived(llbc)
        .value_type_inputs
        .get()
        .map(|inputs| (&inputs.gc_struct_ids, &inputs.raw_alloc_flavor_structs))
        .unwrap_or((&empty_gc_struct_ids, &empty_raw_alloc_flavor));
    type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .map(|arr| {
            arr.iter()
                .map(|t| {
                    // Keep `&T` / `&mut T` only when the referent is raw
                    // storage, so `Option<&Raw>` is not the tagged
                    // `Option<Raw>` class (`model.py` `SomeObject.noneify`).
                    // Top-level `&T` still strips in
                    // [`charon_type_value_to_ast_string`]. Tombstoned
                    // leaves use the same renderer CAST shares
                    // ([`charon_type_value_to_ast_string_with`]).
                    let node = strip_ty_indirections(t, llbc).unwrap_or(t);
                    let rendered = if type_arg_referent_is_raw_storage(
                        t,
                        llbc,
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                    ) && let Some(r) = node.as_object().and_then(|o| o.get("Ref"))
                    {
                        render_charon_ref(r, |inner| {
                            charon_type_value_to_ast_string_with(inner, llbc, depth + 1, tombstoned)
                        })
                    } else {
                        charon_type_value_to_ast_string_with(t, llbc, depth + 1, tombstoned)
                    };
                    // `rtuple.py TupleRepr` keys fields on each item's
                    // lowleveltype. A shared byte window has data + len;
                    // erasing its borrow aliases the mutable byte-list repr.
                    if rendered == "[u8]"
                        && tyref_is_shared_u8_slice(&TyRef::Other(t.clone().into()), llbc)
                    {
                        "&[u8]".to_string()
                    } else {
                        rendered
                    }
                })
                .filter(|s| s != "Global" && s != "RandomState")
                .collect()
        })
        .unwrap_or_default()
}

/// Discriminant integer spelling of a fieldless (C-like) enum TypeDecl.
/// The intern payload row is this integer: fieldless enums have no
/// ClassDef (`derive_program_metadata` skips the base). The annotator
/// colors every fieldless enum `Int` (`tyref_to_value_type`); intern ROW
/// is the signed width of the recorded tag so getattr of `__pos_0` is
/// that same signed bank, not `r_uint`.
pub(in crate::front::mir) fn fieldless_enum_payload_int_ty(
    td: &TypeDecl,
    llbc: &Llbc,
) -> Option<String> {
    if !type_decl_is_fieldless_enum(td, llbc) {
        return None;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    let layout = harvest_layout_for_target(td, llbc, &target)?;
    layout
        .discriminant_int_type()
        .map(intern_fieldless_enum_int_ty)
        .or_else(|| match layout.size? {
            1 => Some("i8".to_string()),
            2 => Some("i16".to_string()),
            4 => Some("i32".to_string()),
            8 => Some("i64".to_string()),
            _ => None,
        })
}

fn intern_fieldless_enum_int_ty(int_ty: &str) -> String {
    match int_ty {
        "u8" => "i8",
        "u16" => "i16",
        "u32" => "i32",
        "u64" => "i64",
        "usize" => "isize",
        other => other,
    }
    .to_string()
}

/// Rewrite a Path-form ADT TypeDeclRef (`{"id": {"Path": "crate::T"}}`)
/// to the unique numeric def id of that path. Published field types keep
/// Path ids when remap misses; intern's handle check reads only `id` as
/// `u64`. Ambiguous paths stay Path so intern fails closed to the CAST
/// leaf rather than picking a colliding decl.
fn intern_adt_node_with_numeric_id(
    t: &serde_json::Value,
    llbc: &Llbc,
) -> Option<serde_json::Value> {
    let adt = t.as_object()?.get("Adt")?.as_object()?;
    if adt.get("id")?.as_u64().is_some() {
        return None;
    }
    let path = adt.get("id")?.get("Path")?.as_str()?;
    let def_id = unique_type_id_for_name_path(llbc, path)?;
    let mut out = t.clone();
    out.as_object_mut()?
        .get_mut("Adt")?
        .as_object_mut()?
        .insert("id".into(), serde_json::json!(def_id));
    Some(out)
}

fn unique_type_id_for_name_path(llbc: &Llbc, path: &str) -> Option<u64> {
    let mut found = None;
    for td in llbc.iter_type_decls() {
        if td.item_meta.name_path_str() != path {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(td.def_id);
    }
    found
}

/// Intern payload-row spelling of one ADT type argument.
///
/// CAST suffix ([`charon_type_value_to_enum_arg`] / [`render_adt_type_args`])
/// and intern ROW share `tombstoned`: a withdrawn leaf is
/// [`class_identity_spelling`] / [`tombstoned_owner_spelling`] in both, a
/// unique leaf stays the CAST leaf. CAST keeps `&` on `Option<&T>`.
/// The intern ROW is the declared TypeDecl representation so getattr of
/// a substituted `__pos_0` hits a registry key that survives
/// `harden_duplicate_leaf_metadata`: a fieldless enum is its discriminant
/// integer, a transparent handle is `*mut` of its `Deref::Target`, a
/// thin `Ref` onto a named ADT is `*mut` of the pointee (`descr.py`
/// `get_type_flag` of a `Ptr`; fat `&str` / `&[T]` keep the CAST leaf), a pointer-niche Option is
/// `*mut` of the payload pointee (the ROW is the nullable pointer word),
/// a monomorphic named ADT is [`class_identity_spelling`] of the TypeDecl
/// path, and a generic instantiation keeps the CAST leaf render.
///
/// A `type T = Handle` alias and a published `{"id": {"Path": …}}` ADT
/// name the same handle as a numeric `Adt` id; intern peels both so the
/// ROW is `*mut {Deref::Target}` at every site, not a by-value class name.
fn intern_type_arg_payload_spelling(
    t: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    // Call generics hash-cons the argument (`{"Value": [id, ty]}` /
    // `{"Deduplicated": id}`). CAST already peels those wrappers
    // ([`charon_type_value_to_ast_string`]); intern ROW must too, or
    // [`tyref_is_option`] / [`intern_adt_type_decl_identity`] see the
    // wrapper node and the ROW falls through to the CAST leaf. A type
    // alias and a Path-form TypeDeclRef are the same peel for a handle:
    // without them the ROW is the alias / CAST leaf class name.
    let stripped = strip_ty_indirections(t, llbc).unwrap_or(t);
    let peeled_owned = type_node_peel_aliases_subst(stripped, llbc);
    let t = peeled_owned.as_deref().unwrap_or(stripped);
    let numeric = intern_adt_node_with_numeric_id(t, llbc);
    let t = numeric.as_ref().unwrap_or(t);
    // A thin `Ref` onto a named ADT is one pointer word (`descr.py`
    // `get_type_flag` of a `Ptr`), including a declared-GC pointee.
    // Intern ROW is `*mut` of the pointee so getattr of `__pos_0` is
    // FLAG_POINTER / word-size, not FLAG_STRUCT of the TypeDecl path.
    // Fat `&str` / `&[T]` / `&dyn` keep the CAST leaf (two words). A
    // scalar or nested-pointer intern of the pointee keeps `&` so
    // `&i32` is not `*mut i32` (FLAG_UNSIGNED) and `&&T` does not
    // collapse. RawPtr already keeps `*mut` / `*const` in the leaf.
    if let Some(pointee) = t
        .as_object()
        .and_then(|o| o.get("Ref"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))
    {
        let fat = tyref_is_fat_ref(&TyRef::Other(t.clone().into()), llbc);
        if !fat {
            if let Some(inner) = intern_type_arg_payload_spelling(
                pointee,
                llbc,
                depth,
                gc_struct_ids,
                raw_alloc_flavor_structs,
                tombstoned,
            ) {
                let trimmed = inner.trim();
                let nested_ptr = trimmed.starts_with('*') || trimmed.starts_with('&');
                let scalar = crate::annotator::bookkeeper::scalar_lltype(trimmed).is_some();
                if !nested_ptr && !scalar {
                    return Some(intern_pointer_payload_row(inner));
                }
            }
        }
    }
    // Same `tombstoned` as CAST suffix (`render_adt_type_args`). Intern ROW
    // of a generic instantiation keeps that render; a monomorphic named
    // ADT still takes [`intern_adt_type_decl_identity`] below.
    let rendered = charon_type_value_to_ast_string_with(t, llbc, depth + 1, tombstoned);
    if rendered == "Global" || rendered == "RandomState" {
        return None;
    }
    let ty = TyRef::Other(t.clone().into());
    if let Some(td) = tyref_fieldless_enum_pointee(&ty, llbc)
        && let Some(int_ty) = fieldless_enum_payload_int_ty(td, llbc)
    {
        return Some(int_ty);
    }
    if let Some(spelling) = transparent_handle_field_spelling(
        &ty,
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
    ) {
        return Some(spelling);
    }
    if let Some(spelling) = intern_niche_option_payload_spelling(
        &ty,
        llbc,
        depth,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        tombstoned,
    ) {
        return Some(spelling);
    }
    if let Some(identity) = intern_adt_type_decl_identity(&ty, llbc, depth, tombstoned) {
        return Some(identity);
    }
    Some(rendered)
}

/// Intern ROW of a pointer-niche `Option<P>` used as a tagged enum payload.
///
/// Intern harvest skips the niche Option as a class
/// ([`tyref_is_niche_option`]). CAST of the same type argument keeps
/// `&` so `Option<&T>` is not the tagged `Option<T>` class. The ROW
/// is the nullable pointer: `*mut` of the payload pointee, matching
/// [`one_level_pointer_pointee`] / a thin Arc/Rc, or the payload's own
/// intern spelling when it is already a pointer word.
fn intern_niche_option_payload_spelling(
    ty: &TyRef,
    llbc: &Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    if !tyref_is_niche_option(ty, llbc) {
        return None;
    }
    if let Some(kind) = option_nonzero_word_kind(ty, llbc) {
        return intern_scalar_value_type_row(kind);
    }
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc)?;
    if tyref_option_payload_is_fn_ptr(ty, llbc) || tyref_is_option_of_string_value(ty, llbc) {
        let node = tyref_node(&payload, llbc)?;
        return intern_type_arg_payload_spelling(
            node,
            llbc,
            depth,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            tombstoned,
        );
    }
    if let Some(ValueType::Ref(Some(root))) = tyref_niche_option_payload_paint(ty, llbc, tombstoned)
    {
        return Some(root);
    }
    let node = tyref_node(&payload, llbc)?;
    let level_cow = one_level_pointer_pointee(node, llbc);
    let arc_cow;
    let pointee = if let Some(pointee) = level_cow.as_deref() {
        pointee
    } else {
        arc_cow = type_node_thin_arc_or_rc_pointee(node, llbc);
        arc_cow.as_deref().unwrap_or(node)
    };
    let inner = intern_type_arg_payload_spelling(
        pointee,
        llbc,
        depth,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        tombstoned,
    )?;
    Some(intern_pointer_payload_row(inner))
}

fn intern_pointer_payload_row(inner: String) -> String {
    let t = inner.trim();
    if t.starts_with('*') || t.starts_with('&') {
        t.to_string()
    } else {
        format!("*mut {t}")
    }
}

fn intern_scalar_value_type_row(kind: ValueType) -> Option<String> {
    Some(
        match kind {
            ValueType::Bool => "bool",
            ValueType::Int => "i64",
            ValueType::Unsigned => "u64",
            ValueType::Int128 => "i128",
            ValueType::UInt128 => "u128",
            ValueType::Float => "f64",
            ValueType::SingleFloat => "f32",
            _ => return None,
        }
        .to_string(),
    )
}

/// Crate-stripped TypeDecl identity of a monomorphic named ADT.
///
/// Generic instantiations (`Option<T>`, `Vec<u8>`) keep the CAST leaf
/// render: intern ROW identity-with-args (`option::Option<*mut PyObject>`,
/// `vec::Vec<u8>`) is a different `struct_fields` key than the `<…>`
/// suffix CAST uses, and getattr of `__pos_0` then misses. Builtin
/// Tuple/Box stay on [`charon_adt_to_ast_string`].
fn intern_adt_type_decl_identity(
    ty: &TyRef,
    llbc: &Llbc,
    depth: usize,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let adt = tyref_adt_map(ty, llbc)?;
    if adt.get("builtin").is_some_and(|b| !b.is_null()) {
        return None;
    }
    let def_id = type_decl_ref_adt_id(adt)?;
    let td = llbc.type_by_id(def_id)?;
    let name = td.item_meta.name_path();
    if name.is_empty() {
        return None;
    }
    let type_args = render_adt_type_args(adt, llbc, depth, tombstoned);
    if !type_args.is_empty() {
        return None;
    }
    if let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc))
        && let Some(root) = adt_node_class_root_identity(node, llbc, tombstoned)
    {
        return Some(root);
    }
    let identity = class_identity_spelling(&name, tombstoned);
    if identity.is_empty() {
        Some(name)
    } else {
        Some(identity)
    }
}

/// Payload-row spellings of an ADT head's type arguments.
///
/// Same order and `Global` / `RandomState` filter as
/// [`render_adt_type_args`] (that one still spells the `<…>` class
/// suffix). A transparent GC handle is [`transparent_handle_field_spelling`]
/// so a substituted `Err` payload projects to the cast's class. A named
/// ADT payload is the TypeDecl identity, not the leaf, so a duplicate
/// last-segment (`Arguments`) still intern's the declaration the type
/// argument names.
pub(in crate::front::mir) fn render_adt_payload_type_args(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    depth: usize,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<String> {
    type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|t| {
                    intern_type_arg_payload_spelling(
                        t,
                        llbc,
                        depth,
                        gc_struct_ids,
                        raw_alloc_flavor_structs,
                        tombstoned,
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A non-empty synthetic tuple aggregate's classdef carries a `<T0,T1,…>`
/// suffix rendered from its element types, so `(BigInt,BigInt)` and `(f64,f64)`
/// get distinct classdefs instead of colliding on the shared `__pos_N`
/// attributes of one global `Tuple` class — the `generalize_attr` UnionError
/// that walls every graph mixing tuple element categories (`bigint_truediv`,
/// …) off the two-phase rtyper.

/// Route inline-Field `dyn Trait` virtual calls through the faithful
/// `{vtable}.method_*` FieldRead plus `IndirectCall { family_key }`
/// instead of the synthetic `__dyn_call` residual (see the
/// `(CallClass::Dynamic, ..)` arm).
///
/// `__dyn_call` is not a lowering, it is a placeholder: an unregistered
/// synthetic path that stops whatever graph reaches it.  Routing through
/// `Indirect` is what `jtransform.py`'s `indirect_call` does, so this is the
/// faithful side.  It was gated while the widening it forces — the annotator
/// now annotates every family member's body — outweighed what it bought;
/// census at the flip point, both states, same corpus:
///
/// | gate | records | biggest wall |
/// |---|---:|---|
/// | off | 243 | `__dyn_call` 48 |
/// | on  | **224** | `Wtf8::as_str` 37 |
///
/// Lower a call through a plain function pointer whose PBC family is not
/// recoverable from the LLBC — a host-registered callback table, a settable
/// hook — as `OpKind::IndirectCall` with `graphs: None` instead of the
/// synthetic `__dyn_call` residual.
///
/// `graphs is None` is upstream's own spelling for "cannot follow the
/// indirect call": `call.py` `graphs_from` skips the candidate filter, `call.py`
/// `guess_call_kind` answers `residual`, and `jtransform.py rewrite_op_indirect_call` emits
/// `handle_residual_call`.  `__dyn_call` has no such continuation — it is an
/// unregistered synthetic path that stops the graph reaching it. Before this
/// arm existed only the
/// `BuiltinCodeFn` signature reached `IndirectCall`, so every other
/// fn-pointer call site was a wall; census at the flip point, both states,
/// same artifacts:
///
/// | artifact | `__dyn_call` off→on | `IndirectCall(graphs=None)` off→on |
/// |---|---:|---:|
/// | `cel.ullbc` | 6 → **0** | 0 → 6 |
/// | `pyre-object.ullbc` | 33 → 17 | 0 → 16 |
/// | `pyre-jit.ullbc` | 1 → **0** | 0 → 1 |
/// | `pyre-interpreter.ullbc` | 38 → 12 | 0 → 26 |
///
/// The residue there was exactly the `unsafe fn` pointers (pyre's GC and
/// slot hooks), which the classifier declined outright when that census was
/// taken.  [`operand_fn_ptr_family`] now admits them as
/// `FnPtrFamily::Unknown` — an `unsafe fn` pointer is the same value with
/// the same ABI as a safe one, so `graphs: None` is an honest residual for
/// it; only `BuiltinWrapper` stays closed to it, because that family is
/// matched on signature *shape* and an `unsafe fn` of that shape is not one
/// of its members.  **The `on` column has not been re-measured since**; the
/// `off` column is unaffected by construction, since this arm emits nothing
/// with the switch off.  Nothing else moved in the original census: the
/// vtable-slot calls already on `IndirectCall { family_key }` held at 47 / 24, and
/// `pyre-interpreter`'s 203 `BuiltinCodeFn` sites kept the `Some([])`
/// marker in both states.
///
/// OFF by default, and the reason is a pyre-side consequence of being
/// right rather than a defect in the lowering.  `__dyn_call` is an
/// unregistered path, so every effect analyzer classified it as an
/// *external* call and took its bottom result; a `graphs: None`
/// `IndirectCall` is the top result instead
/// (`analyze_random_effects` → `BoolGraphAnalyzer.top_result()`,
/// `graphanalyze.py`).  Turning the arm on therefore propagates
/// `EF_RANDOM_EFFECTS` up through every caller that transitively reaches
/// one of pyre's hook pointers, and `getcalldescr`'s elidable
/// post-condition (`call.py`) then rejects the first
/// `#[elidable_cannot_raise]` helper that does:
///
/// ```text
/// getcalldescr: pyre_object::longobject::jit_bigint_is_zero is marked
/// elidable but got extraeffect=RandomEffects
/// ```
///
/// `cargo build -p pyre-jit-trace --no-default-features --features
/// cranelift` reproduces it with the switch on and is green with it off.
/// Clearing that needs pyre's elidable helpers to stop reaching an
/// unanalyzable callee — or those hooks to carry a real family — which is
/// its own change; until then this stays opt-in with
/// `MAJIT_FNPTR_INDIRECT=1`.  The `BuiltinCodeFn` family is unaffected by
/// the switch: it reached `IndirectCall` before this arm and still does.
pub(crate) fn fnptr_indirect_enabled() -> bool {
    matches!(
        std::env::var("MAJIT_FNPTR_INDIRECT").as_deref(),
        Ok("1") | Ok("true")
    )
}
/// Narrow a `dont_look_inside` residual call whose destination is
/// `Option<*mut PyObject>` from the classdef-less `ref` GCREF token to the
/// per-instantiation `Option` enum root, so the caller's `if let Some(x) =
/// ..` (`__discriminant` read + Some-arm `__pos_0` payload) resolves against
/// the Option classdef instead of panicking with `Ptr{Opaque(GCREF)}
/// instance has no field "__discriminant"`.

/// The per-shape `<…>` suffix for a synthetic tuple whose Charon ADT
/// descriptor is `adt` (`{"id": N, "builtin": "Tuple", "generics": {"types": [..]}}`),
/// or `""` when `adt` is not a tuple, or the tuple is the unit
/// `()` (empty type list — kept bare `"Tuple"` so the unit-value special-cases
/// in `jtransform` / `unit_variant_fold` still match).  Rendered via the same
/// [`render_adt_type_args`] both the construction and the projection derive
/// from the tuple's `place.ty` node (NOT the element-type-less `AggregateKind`
/// head), so the `__pos_N` read and write owners agree.
///
/// A generic `(&K, &V)` still has two items (`rtuple.py` `TupleRepr`);
/// the bound TypeVar spelling (`??TypeVar#N`) is part of the owner so
/// construction FieldWrites are not dropped onto the unit `Tuple`
/// lattice (`getattr(Tuple, __pos_0)`).
pub(in crate::front::mir) fn tuple_shape_suffix(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    if adt.get("builtin").and_then(serde_json::Value::as_str) != Some("Tuple") {
        return String::new();
    }
    let args = render_adt_type_args(adt, llbc, 0, tombstoned);
    if args.is_empty() {
        return String::new();
    }
    format!("<{}>", args.join(","))
}

/// The per-shape tuple suffix for a place/operand [`TyRef`] — used by BOTH the
/// construction side (the aggregate's destination `place.ty`) and the
/// projection side (the read place's `.ty`), where the tuple type is `ty`'s
/// `{"Adt": {.., "builtin": "Tuple"}}` node.  Keying both off the same `place.ty`
/// source (rather than the element-type-less `AggregateKind` head) makes the
/// `__pos_N` write and read owners agree.  `""` for non-tuple / gate-off /
/// unit; see [`tuple_shape_suffix`].
pub(in crate::front::mir) fn tyref_tuple_suffix(ty: &TyRef, llbc: &Llbc) -> String {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return String::new();
    };
    node.as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(serde_json::Value::as_object)
        .map(|adt| tuple_shape_suffix(adt, llbc, no_tombstoned_leaves()))
        .unwrap_or_default()
}

/// Unbounded per-field mask indicating which tuple items (`__pos_i`) hold a
/// `MutRef` cell (`rpython/rtyper/rtuple.py` `TupleRepr.items_r` / `newtuple`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::front::mir) enum TupleCellFields {
    #[default]
    Empty,
    All,
    Bits(Vec<u64>),
}

impl TupleCellFields {
    pub(in crate::front::mir) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    pub(in crate::front::mir) fn contains(&self, index: usize) -> bool {
        match self {
            Self::Empty => false,
            Self::All => true,
            Self::Bits(words) => words
                .get(index / 64)
                .is_some_and(|w| (w & (1u64 << (index % 64))) != 0),
        }
    }

    pub(in crate::front::mir) fn insert(&mut self, index: usize) {
        match self {
            Self::All => {}
            Self::Empty => {
                let mut words = vec![0u64; index / 64 + 1];
                words[index / 64] = 1u64 << (index % 64);
                *self = Self::Bits(words);
            }
            Self::Bits(words) => {
                let word = index / 64;
                if words.len() <= word {
                    words.resize(word + 1, 0);
                }
                words[word] |= 1u64 << (index % 64);
            }
        }
    }
}

/// Flow-carried provenance of a tuple value or reference/raw-pointer chain to a
/// tuple carrying `MutRef` cell fields (`rpython/annotator/binaryop.py`
/// `SomeTuple.union`, `rpython/rtyper/rtuple.py` `TupleRepr.getitem_internal`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::front::mir) struct TupleCellProvenance {
    /// `0` for a tuple value itself; `>= 1` for a `borrow_depth`-deep
    /// reference or raw pointer to a tuple carrying `fields`.
    pub(in crate::front::mir) borrow_depth: u8,
    pub(in crate::front::mir) fields: TupleCellFields,
}

impl TupleCellProvenance {
    pub(in crate::front::mir) fn empty() -> Self {
        Self::default()
    }

    pub(in crate::front::mir) fn direct(fields: TupleCellFields) -> Self {
        if fields.is_empty() {
            Self::empty()
        } else {
            Self {
                borrow_depth: 0,
                fields,
            }
        }
    }

    pub(in crate::front::mir) fn borrow(self) -> Self {
        if self.fields.is_empty() {
            Self::empty()
        } else {
            Self {
                borrow_depth: self.borrow_depth.saturating_add(1),
                fields: self.fields,
            }
        }
    }

    pub(in crate::front::mir) fn deref_by(self, count: u8) -> Self {
        if self.fields.is_empty() || count > self.borrow_depth {
            Self::empty()
        } else {
            Self {
                borrow_depth: self.borrow_depth - count,
                fields: self.fields,
            }
        }
    }

    pub(in crate::front::mir) fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }
}

/// Representation of a tuple whose fields in `cell_fields`
/// store a `MutRef` cell (`rpython/rtyper/rtuple.py` `TupleRepr.items_r`).
/// Unmasked fields keep the plain element representation of
/// [`tyref_tuple_suffix`].
pub(in crate::front::mir) fn tyref_tuple_suffix_with_cell_mask(
    ty: &TyRef,
    llbc: &Llbc,
    cell_fields: &TupleCellFields,
) -> String {
    let plain = tyref_tuple_suffix(ty, llbc);
    if cell_fields.is_empty() || plain.is_empty() {
        return plain;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return plain;
    };
    let Some(adt) = node
        .as_object()
        .and_then(|m| m.get("Adt"))
        .and_then(serde_json::Value::as_object)
    else {
        return plain;
    };
    let tuple_ty = TyRef::Other(node.clone().into());
    let mut args = render_adt_type_args(adt, llbc, 0, no_tombstoned_leaves());
    if args.len() != tyref_tuple_arity(&tuple_ty, llbc) {
        return plain;
    }
    // Initialize from the same corpus facts used by ordinary type lowering.
    // A cold OnceLock must not silently change the tuple's representation.
    let inputs = value_type_inputs(llbc);
    for (index, arg) in args.iter_mut().enumerate() {
        if !cell_fields.contains(index) {
            continue;
        }
        let Some(element) = tyref_tuple_element(&tuple_ty, index, llbc) else {
            return plain;
        };
        if let Some(root) = tyref_gc_mut_ref_cell_root(
            &element,
            llbc,
            no_tombstoned_leaves(),
            &inputs.gc_struct_ids,
            &inputs.raw_alloc_flavor_structs,
            None,
        ) {
            *arg = root;
        }
    }
    format!("<{}>", args.join(","))
}

/// Representation of a tuple in the Args slot of a Fn-family call.
/// TupleRepr.items_r (rpython/rtyper/rtuple.py) is shared by stores and reads.
/// Ordinary data tuples continue to use tyref_tuple_suffix.
pub(in crate::front::mir) fn tyref_closure_args_tuple_suffix(ty: &TyRef, llbc: &Llbc) -> String {
    tyref_tuple_suffix_with_cell_mask(ty, llbc, &TupleCellFields::All)
}

/// Number of type arguments on a Charon `Tuple` Adt, including `()` as 0.
/// A non-tuple is 0, matching [`tyref_tuple_element`] returning `None` at
/// index 0.
pub(in crate::front::mir) fn tyref_tuple_arity(ty: &TyRef, llbc: &Llbc) -> usize {
    let mut n = 0;
    while tyref_tuple_element(ty, n, llbc).is_some() {
        n += 1;
    }
    n
}

/// Element `idx` of a tuple type `ty`, read off its `generics.types`.
pub(in crate::front::mir) fn tyref_tuple_element(
    ty: &TyRef,
    idx: usize,
    llbc: &Llbc,
) -> Option<TyRef> {
    let value = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let adt = value.as_object()?.get("Adt")?;
    if type_decl_ref_builtin(adt) != Some("Tuple") {
        return None;
    }
    let mut element = adt.get("generics")?.get("types")?.as_array()?.get(idx)?;
    // Follow the dedup table / inline hash-cons indirections to the body.
    loop {
        let obj = element.as_object()?;
        if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
            element = llbc.dedup_body(id)?;
        } else if let Some([_, body]) = obj
            .get("HashConsedValue")
            .and_then(serde_json::Value::as_array)
            .map(Vec::as_slice)
        {
            element = body;
        } else {
            break;
        }
    }
    Some(TyRef::Other(element.clone().into()))
}

/// The `Tuple<A,B>` shape of a non-unit tuple behind `ty`'s `Ref` layers —
/// the owner a `(*p).N` read of it names (the read place is the deref'd
/// tuple) — or `None` for any other type.
pub(in crate::front::mir) fn tyref_shaped_tuple_root(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let suffix = tyref_tuple_suffix(&TyRef::Other(node.clone().into()), llbc);
    (!suffix.is_empty()).then(|| format!("Tuple{suffix}"))
}

/// The per-shape suffix for a fixed-size array destination
/// (`{"Array":[item,len]}`), including both the rendered item type and the
/// concrete length. Charon's `AggregateKind::Array` head carries neither, so
/// construction and positional reads derive this spelling from the same
/// destination/place [`TyRef`]. An unresolved const-generic length is kept
/// bare and therefore outside the shaped-array allocation rewrite.
pub(in crate::front::mir) fn tyref_array_suffix(ty: &TyRef, llbc: &Llbc) -> String {
    let Some(value) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return String::new();
    };
    let Some(array) = value
        .as_object()
        .and_then(|body| body.get("Array"))
        .and_then(serde_json::Value::as_array)
        .filter(|array| array.len() == 3)
    else {
        return String::new();
    };
    let item = charon_type_value_to_ast_string(&array[0], llbc, 0);
    let len = charon_array_len_to_string(&array[1], llbc);
    if item.is_empty() || len.parse::<usize>().is_err() {
        return String::new();
    }
    format!("<{item};{len}>")
}

/// Per-shape suffix shared by the synthetic positional aggregate constructor
/// and its constant-index `__pos_N` reads.
pub(in crate::front::mir) fn tyref_positional_aggregate_suffix(ty: &TyRef, llbc: &Llbc) -> String {
    let tuple = tyref_tuple_suffix(ty, llbc);
    if tuple.is_empty() {
        tyref_array_suffix(ty, llbc)
    } else {
        tuple
    }
}

/// Exact synthetic owner of a non-empty tuple or fixed-size array type.
///
/// RPython carries a function-return tuple as `SomeTuple` and its rtyper
/// chooses the matching per-shape `TupleRepr`.  Charon's call destination
/// retains that complete element shape even though [`tyref_to_value_type`]
/// only reports the common reference bank, so call-result narrowing uses this
/// owner to preserve the same positional representation across the boundary.
pub(in crate::front::mir) fn tyref_positional_aggregate_root(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    let node = strip_ty_wrappers(tyref_node(ty, llbc)?, llbc)?;
    let suffix = tyref_positional_aggregate_suffix(ty, llbc);
    if suffix.is_empty() {
        return None;
    }
    if node
        .as_object()
        .and_then(|body| body.get("Adt"))
        .and_then(serde_json::Value::as_object)
        .and_then(|adt| adt.get("id"))
        .and_then(serde_json::Value::as_str)
        == Some("Tuple")
        || node
            .as_object()
            .and_then(|body| body.get("Adt"))
            .and_then(serde_json::Value::as_object)
            .and_then(|adt| adt.get("builtin"))
            .and_then(serde_json::Value::as_str)
            == Some("Tuple")
    {
        return Some(format!("Tuple{suffix}"));
    }
    node.as_object()
        .is_some_and(|body| body.contains_key("Array"))
        .then(|| format!("Array{suffix}"))
}

/// ARRAY identity of a `[T; N]` Repeat destination.
///
/// `fixed_repeat_identity` recovers ARRAY from a shaped `Array<T;N>`
/// result. A `Ref(None)` marker depends on `LinkClasses` matching a
/// later `ArrayRead` / `ArrayWrite` of the same SSA; taking the address
/// of the local (`&mut mapping`) splits that class and the marker stays
/// residual. Stamp the dest shape here so the rewrite does not need
/// that alias.
pub(in crate::front::mir) fn repeat_array_result_ty(dest_ty: &TyRef, llbc: &Llbc) -> ValueType {
    if let Some(owner) = tyref_positional_aggregate_root(dest_ty, llbc)
        && majit_ir::descr::is_shaped_array_name(&owner)
    {
        return ValueType::Ref(Some(owner));
    }
    let spelling = tyref_to_ast_string(dest_ty, llbc);
    if let Some((item, n)) = shaped_array_parts(&spelling) {
        let owner = format!("Array<{item};{n}>");
        if majit_ir::descr::is_shaped_array_name(&owner) {
            return ValueType::Ref(Some(owner));
        }
    }
    ValueType::Ref(None)
}

/// The `TypeDeclRef` (`{"id", "generics", …}`) of a TyRef's ADT, after
/// peeling `Deduplicated` / `Value` / `Ref` wrappers.  An aggregate head
/// is often a bare type_id; the destination place still names the
/// instantiated ADT, including when Charon hash-consed it behind a
/// `Value` wrapper.  `None` when `ty` does not resolve to a named ADT.
pub(in crate::front::mir) fn tyref_adt_map<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Map<String, serde_json::Value>> {
    let node = tyref_node(ty, llbc)?;
    strip_ty_wrappers(node, llbc)?
        .as_object()?
        .get("Adt")?
        .as_object()
}

/// The `<X>` enum-instantiation suffix for a destination `Option<X>` /
/// `Result<X, E>` local `ty`.  A runtime-discriminant decomposition
/// (`checked_neg`, `usize::try_from`) constructs the enum ROOT — no static
/// variant annotates the destination — so it cannot route through
/// `resolve_aggregate_adt`'s enum arm; without a suffix it mints the bare
/// template (`core.option.Option`), whose `__pos_0` then unions every
/// caller's payload (`int ∪ FrameDebugData ∪ …`) onto one classdef.
/// Suffixing the root with the `<X>` the `place.ty` carries mints one root
/// per instantiation instead, so each `__pos_0` sees a single concrete
/// payload — the spelling a static `Some(..)`/`Ok(..)` construction already
/// mints.  Extracts `ty`'s `{"Adt": …}` node (as [`tyref_tuple_suffix`]
/// does) and defers to [`adt_head_instantiation_suffix`], already RC2-gated
/// (an `f32`/`""` argument yields `None`).  Fail-closed: a
/// missing `Adt` node, a non-enum type, or a deferred argument yields `""` —
/// the bare owner, unchanged.
pub(in crate::front::mir) fn tyref_enum_instantiation_suffix(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    tyref_adt_map(ty, llbc)
        .and_then(|adt| adt_head_instantiation_suffix(adt, llbc, tombstoned))
        .unwrap_or_default()
}

/// The `<X>` suffix for the single-element closure-`Args` tuple `(payload,)` a
/// unary `and_then`/`map` closure receives, where `payload` is the
/// receiver `Option<X>`'s Some payload.  The extracted `call_once` body reads
/// this tuple's `.0` via a real Charon `Tuple<X>` container (owner derived at
/// [`Lowering::resolve_place`] through [`tyref_tuple_suffix`]); the
/// synthesized WRITE must derive the identical leaf so the `__pos_0` write and
/// read key under one classdef.  Both terminate in `render_adt_type_args` →
/// `charon_type_value_to_ast_string` on the SAME payload node, so the
/// strings are equal by construction.  Sourced from
/// `recv_ty` (`Option<X>`, un-erased) — NOT `site.payload_ty`, which is
/// `Ref(None)` erased.  Fail-closed: a non-Option recv, a missing payload node,
/// or a deferred arg yields "" (bare `Tuple`, unchanged).
pub(in crate::front::mir) fn option_payload_tuple_suffix(recv_ty: &TyRef, llbc: &Llbc) -> String {
    // 1. pull recv_ty.Adt.generics.types[0] exactly as
    //    tyref_option_payload_value_type does.
    let Some(body) = tyref_node(recv_ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return String::new();
    };
    let Some(node) = body
        .get("Adt")
        .and_then(|a| a.as_object())
        .and_then(|a| type_decl_ref_generics(a, llbc))
        .and_then(|g| g.get("types"))
        .and_then(|t| t.get(0))
    else {
        return String::new();
    };
    // 2. synthesize wrapper {"Adt":{"builtin":"Tuple","generics":{"types":[node]}}}.
    let wrapper = serde_json::json!({
        "Adt": {
            "id": 0, "builtin": "Tuple",
            "generics": { "types": [node.clone()] }
        }
    });
    // 3. return tyref_closure_args_tuple_suffix of the wrapper — the same renderer the
    //    read side routes through, so write and read keys match by
    //    construction.
    tyref_closure_args_tuple_suffix(&TyRef::Other(wrapper.into()), llbc)
}

/// The closure-argument tuple spelling for an already projected enum payload.
/// Both the synthesized writer and Charon's closure `call_once` reader use
/// `tyref_tuple_suffix`. [`strip_ty_indirections`] leaves a `Ref` in place
/// so [`render_adt_type_args`] can keep `&` on a raw-storage referent.
pub(in crate::front::mir) fn payload_tuple_suffix(payload: &TyRef, llbc: &Llbc) -> String {
    let Some(node) = tyref_node(payload, llbc)
        .and_then(|n| strip_ty_indirections(n, llbc))
        .cloned()
    else {
        return String::new();
    };
    let wrapper = serde_json::json!({
        "Adt": {
            "id": 0, "builtin": "Tuple",
            "generics": { "types": [node] }
        }
    });
    tyref_closure_args_tuple_suffix(&TyRef::Other(wrapper.into()), llbc)
}

/// Preserve a reference payload's concrete class across a synthesized enum
/// and closure-tuple field write.  RPython derives the field repr from that
/// class annotation (`rclass.py:InstanceRepr._setup_repr`); the register-bank
/// [`ValueType`] alone cannot distinguish two reference classes.
pub(in crate::front::mir) fn enum_payload_instance_class_root(
    payload: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    // A fieldless enum (and a borrow of one) is its discriminant integer
    // by value, with no ClassDef: a scalar payload carries no class root.
    if tyref_is_fieldless_enum_free(payload, llbc)
        || tyref_is_borrowed_fieldless_enum_free(payload, llbc)
        || tyref_is_borrowed_integer_newtype(payload, llbc)
    {
        return None;
    }
    let payload = strip_ty_indirections(tyref_node(payload, llbc)?, llbc)?;
    if let Some(root) = raw_ptr_pointee_class_root_with(payload, llbc, tombstoned) {
        return Some(root);
    }
    if let Some(root) = adt_node_class_root_with(payload, llbc, tombstoned) {
        return Some(root);
    }
    let pointee = payload.as_object()?.get("Ref")?.as_array()?.get(1)?;
    let pointee = strip_ty_wrappers(pointee, llbc)?;
    raw_ptr_pointee_class_root_with(pointee, llbc, tombstoned)
        .or_else(|| adt_node_class_root_with(pointee, llbc, tombstoned))
}

/// A type-argument drives a per-instantiation variant-class split unless
/// it is in the deferred-or-degenerate set below.  A split mints a
/// distinct `<…>`-suffixed variant classdef (`Result<bool>::Ok` vs
/// `Result<i64>::Ok` vs `Result<Tuple>::Ok`) whose payload field sees only
/// that one concrete type, so the field annotates to that type's own repr
/// (`BoolRepr`, `IntegerRepr`, the GC-pointer `InstanceRepr`).  Without the
/// split every instantiation collapses onto one bare variant class whose
/// `__pos_0` unions the whole program — a cross-category `int ∪ float ∪
/// char ∪ ()` merge that generalises to a generic `InstanceRepr` and walls
/// the rtyper on the materialised store.
///
/// Reference payloads (a heap class `Tuple`/`W_Object`/`str`, a nested
/// generic enum `Option<…>`, a tuple of references) are one word-sized GC
/// pointer; the scalar integer/bool/char primitives are unboxed but each
/// carries a well-defined int-banked repr, so all of these split.
/// An `f64` payload splits too: the per-instantiation row records `f64`, and
/// the codewriter's `get_type_flag`/`type_flag_from_str` selects the float
/// bank, producing `setfield_gc_f`/`getfield_gc_f` rather than the generic
/// GC-word fallback.  Excluded:
///   - `f32` — RPython's `SingleFloat` is int-banked (`getkind(...) == "int"`),
///     while the textual field-descriptor path still classifies float atoms
///     as float-banked. Defer the split until both paths agree.
///   - `()` — a unit-only generic (`Option<()>`, `Result<(), ()>`) has
///     no materialised Ok payload (`widen_unit_return_to_void`). A mixed
///     `Result<(), E>` still suffixes when `E` splits, so the Err
///     payload does not share a ClassDef with a sibling `E`
///     (`native_result` `map_err`, `exceptiontransform.py` unit_ok).
///   - `""` — a degenerate/absent type-arg that would render a malformed
///     `<>` suffix.
pub(crate) fn type_arg_splits_per_instantiation(arg: &str) -> bool {
    const DEFERRED: &[&str] = &["f32", "()", ""];
    if DEFERRED.contains(&arg) {
        return false;
    }
    // Unsubstituted parameters are not an instantiation.
    // `RangeInclusive::new` keeps `types: [TypeVar]` on the Aggregate
    // head; splitting on that interned one class for every spec.
    if crate::front::typestr::type_arg_is_unsubstituted_typevar(arg) || arg.starts_with("??") {
        return false;
    }
    true
}

/// True when `arg` names a fully substituted type: no `TypeVar` / `??`
/// anywhere, nested arguments included. Distinct from
/// [`type_arg_splits_per_instantiation`]: `()` and `f32` are concrete
/// (`bookkeeper.py` `getuniqueclassdef`) and still do not split a
/// variant payload. An entry-family holder (`rordereddict.py`
/// `get_ll_dict`) suffixes on this predicate, so a Void key and `f32`
/// stay distinct classes.
///
/// Charon's Never / Infallible JSON is a non-object type node and
/// renders as `??scalar`. That is a fully substituted uninhabited
/// type, not an open parameter: a dest_ty `Result<??scalar, E>` must
/// still suffix a bare-head Result aggregate
/// (`bookkeeper.py` `getuniqueclassdef`). Nested unresolved
/// (`Option<??scalar>`) and other `??` spellings (`??TypeVar`,
/// `??adt#N`) stay non-concrete.
pub(crate) fn type_arg_is_concrete(arg: &str) -> bool {
    if arg == "??scalar" {
        return true;
    }
    !crate::front::typestr::type_arg_contains_unsubstituted_typevar(arg) && !arg.contains("??")
}

/// Whole-arg unresolved associated-type projection (`??TraitType`).
/// Nested unresolved (`Option<??scalar>`) contains `??` inside a
/// constructor and is not this case. An unsubstituted `TypeVar`
/// (`??TypeVar#0`) is not an instantiation.
pub(in crate::front::mir) fn type_arg_is_whole_unresolved_projection(arg: &str) -> bool {
    arg.starts_with("??") && !crate::front::typestr::type_arg_is_unsubstituted_typevar(arg)
}

/// True when `arg` may appear in an interned `<…>` suffix.
/// Concrete args intern. A whole-arg unresolved projection sits next
/// to a splitting concrete payload and intern's that payload's variant
/// (`getuniqueclassdef`). Nested unresolved and TypeVar stay out.
fn type_arg_permits_enum_suffix(arg: &str) -> bool {
    type_arg_is_concrete(arg) || type_arg_is_whole_unresolved_projection(arg)
}

pub(in crate::front::mir) fn adt_type_args_are_concrete(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
) -> bool {
    let args = render_adt_type_args(adt, llbc, 0, no_tombstoned_leaves());
    !args.is_empty() && args.iter().all(|arg| type_arg_is_concrete(arg))
}

/// Prefer a destination TypeDeclRef whose arguments are fully
/// substituted (`Result<(), E>` is concrete even though `()` does not
/// split; residual `Result<??scalar, E>` is that uninhabited ok),
/// then a concrete head, then the head. A still-open `TypeVar`
/// is not concrete (`RangeInclusive::new` Aggregate generics).
/// `Bookkeeper.getuniqueclassdef`.
pub(in crate::front::mir) fn concrete_instantiation_adt<'a>(
    head_adt: Option<&'a serde_json::Map<String, serde_json::Value>>,
    dest_adt: Option<&'a serde_json::Map<String, serde_json::Value>>,
    llbc: &Llbc,
) -> Option<&'a serde_json::Map<String, serde_json::Value>> {
    let concrete = |adt: Option<&'a serde_json::Map<String, serde_json::Value>>| {
        adt.filter(|h| adt_type_args_are_concrete(h, llbc))
    };
    concrete(dest_adt)
        .or_else(|| concrete(head_adt))
        .or(head_adt)
}

/// `<…>` spelling for an enum instantiation, or `None` when no type
/// argument justifies a split. Deferred atoms (`()`, `f32`) stay in the
/// spelling so `Result<(), PyError>` and `Result<(), (i32, String)>`
/// do not share `Result::Err.__pos_0` (`native_result` Tuple ∪ OsError).
pub(in crate::front::mir) fn enum_instantiation_suffix_from_args(
    type_args: &[String],
) -> Option<String> {
    if type_args.is_empty()
        || !type_args
            .iter()
            .any(|a| type_arg_splits_per_instantiation(a))
        // Nested unresolved (`Option<??scalar>`) is not an instantiation.
        // Prefix-only `starts_with("??")` still lets that nested form
        // split, so the suffix gate has to reject it. A whole-arg
        // unresolved projection (`??TraitType`) is the declared
        // associated type when unique-impl lookup cannot bind it; the
        // sibling concrete payload still intern's.
        || type_args.iter().any(|a| !type_arg_permits_enum_suffix(a))
    {
        return None;
    }
    Some(format!("<{}>", type_args.join(",")))
}

/// The `<…>` generic-argument suffix of an `AggregateKind::Adt` /
/// type-node head (`<Tuple>` for a `Result<Tuple, PyError>`
/// instantiation), or `None` when the head is not a reference-payload
/// `enum` instantiation.  Returned `Some` only when the head names an
/// `enum` (struct generics keep collapsing to their flat classdef) and
/// [`enum_instantiation_suffix_from_args`] accepts the rendered
/// type-arguments.  Tombstoned-leaf type arguments use
/// [`class_identity_spelling`] so two declarations that share a leaf
/// intern two ClassDefs (`Result<layout::Layout,_>` vs
/// `Result<typeobject::Layout,_>`).  Every projection site (receiver type,
/// variant constructor, variant field read, numbering pre-scan) routes
/// through this one predicate so they all agree on which instantiations
/// split and how they spell the suffix.
///
/// `core`/`std`/`alloc` is NOT excluded here: the variant classes that
/// collide are `Result::Ok` / `Option::Some`, minted by the constructor
/// path, so the split must reach `core::result::Result` /
/// `core::option::Option`.  The receiver-type projection
/// [`adt_node_class_root_with`] keeps `Vec<T>` / `Box<T>` on their
/// annotator models, and now paints split-eligible core enums with this
/// same suffix so a returned `Option<usize>` annotates as that class.
pub(crate) fn adt_head_instantiation_suffix(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let def_id = type_decl_ref_adt_id(adt)?;
    let td = llbc.type_by_id(def_id)?;
    if !matches!(td.kind, TypeDeclKind::Enum(_)) {
        return None;
    }
    enum_instantiation_suffix_from_args(&render_adt_suffix_type_args(adt, llbc, 0, tombstoned))
}

/// Type-argument spellings for an enum instantiation suffix.
///
/// Unique-leaf ADTs keep the TypeDecl leaf (`OsError`, `i64`) so existing
/// intern keys stay put. A tombstoned leaf whose artefact did not publish
/// two structs (`alloc::layout::Layout` Opaque beside `typeobject::Layout`)
/// uses [`class_identity_spelling`]: a leaf suffix would intern one
/// `Result<Layout, LayoutError>::Ok` whose `__pos_0` unions them
/// (`bookkeeper.py` `getuniqueclassdef`). Two published structs sharing a
/// leaf keep the CAST leaf; intern ROW is TypeDecl identity. Nested
/// generic arguments (`Vec<T>`) keep the field-type printer so
/// `type_align` still sees `Vec<Rooted>` rather than a crate-qualified
/// element.
fn render_adt_suffix_type_args(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    depth: usize,
    tombstoned: &std::collections::HashSet<String>,
) -> Vec<String> {
    type_decl_ref_generics(adt, llbc)
        .and_then(|g| g.as_object())
        .and_then(|g| g.get("types"))
        .and_then(|t| t.as_array())
        .map(|arr| {
            arr.iter()
                .map(|t| charon_type_value_to_enum_arg(t, llbc, depth + 1, tombstoned))
                .filter(|s| s != "Global" && s != "RandomState")
                .collect()
        })
        .unwrap_or_default()
}

/// Spelling of one Result/Option type argument for the intern suffix and
/// the substituted variant payload row. A tombstoned-leaf ADT with no
/// type arguments (`Layout`) uses [`class_identity_spelling`]. A marked
/// exception class uses [`marked_exception_ast_name`]
/// ([`crate::front::llbc_hints::exception_class_key`]), the same
/// declaration [`charon_adt_to_ast_string`] stamps: `ClassDesc.getuniqueclassdef`
/// (`classdesc.py`) is that class, not the `__name__` leaf, so
/// `Result<_, synth::E>` must not intern `E`. rpath `_posix_rnormpath`
/// / `newtype_oparg!` wrappers keep the crate-stripped TypeDecl path
/// (`path::PathBuf`, `bytecode::oparg::ConstIdx`) so Option intern
/// noneifies as `SomeString` / `SomeInteger` (`annotator/model.py`).
/// Vec elements still go through [`charon_adt_to_ast_string`] and keep
/// the leaf (`type_align` of `Vec<PathBuf>`). Nested
/// type arguments keep `&T` / `&mut T` so `Option<&T>` is not the tagged
/// `Option<T>` class (`intern_niche_option_payload_spelling`;
/// `model.py` `SomeObject.noneify`). [`charon_type_value_to_ast_string`]
/// still strips the referent for class-root lookup.
pub(in crate::front::mir) fn charon_type_value_to_enum_arg(
    v: &serde_json::Value,
    llbc: &Llbc,
    depth: usize,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    if depth > 24 {
        return "??deep".to_string();
    }
    let Some(obj) = v.as_object() else {
        return charon_type_value_to_ast_string(v, llbc, depth);
    };
    if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        return match llbc.dedup_body(id) {
            Some(body) => charon_type_value_to_enum_arg(body, llbc, depth + 1, tombstoned),
            None => format!("??unresolved_dedup#{id}"),
        };
    }
    if let Some(arr) = obj
        .get("Value")
        .or_else(|| obj.get("HashConsedValue"))
        .and_then(serde_json::Value::as_array)
        && arr.len() == 2
    {
        return charon_type_value_to_enum_arg(&arr[1], llbc, depth + 1, tombstoned);
    }
    if let Some(r) = obj.get("Ref") {
        return render_charon_ref(r, |inner| {
            charon_type_value_to_enum_arg(inner, llbc, depth + 1, tombstoned)
        });
    }
    let Some(adt) = obj.get("Adt").and_then(|a| a.as_object()) else {
        return charon_type_value_to_ast_string(v, llbc, depth);
    };
    if let Some(ast) = adt_one_word_copy_struct_vec_ast(adt, llbc) {
        return ast;
    }
    if adt.get("builtin").filter(|b| !b.is_null()).is_some() {
        return charon_type_value_to_ast_string(v, llbc, depth);
    }

    let name = if let Some(def_id) = adt.get("id").and_then(serde_json::Value::as_u64) {
        llbc.type_by_id(def_id)
            .map(|td| td.item_meta.name_path())
            .unwrap_or_else(|| format!("??adt#{def_id}"))
    } else if let Some(path) = adt
        .get("id")
        .and_then(|i| i.get("Path"))
        .and_then(|p| p.as_str())
    {
        path.to_string()
    } else {
        return charon_type_value_to_ast_string(v, llbc, depth);
    };
    // Declaration key, before the unique-leaf spelling. A marked enum's
    // type argument has to name the minted class (`exception_class_key`),
    // or `From` lookup and `getuniqueclassdef` see the bare leaf.
    if let Some(key) = marked_exception_ast_name(llbc, &name) {
        return key;
    }
    if rbigint_gc_root::is_root_path(&name) {
        return "RBigInt".to_string();
    }
    if let Some(head) = crate_stripped_os_path_or_oparg_head(&name) {
        let nested = render_adt_suffix_type_args(adt, llbc, depth, tombstoned);
        return if nested.is_empty() {
            head
        } else {
            format!("{head}<{}>", nested.join(","))
        };
    }
    let leaf = name.rsplit("::").next().unwrap_or(&name);
    let leaf_spelling = if tombstoned.contains(leaf) && !intern_suffix_keeps_cast_leaf(llbc, leaf) {
        super::class_identity_spelling(&name, tombstoned)
    } else {
        leaf.to_string()
    };
    let nested = render_adt_suffix_type_args(adt, llbc, depth, tombstoned);
    if nested.is_empty() {
        leaf_spelling
    } else {
        format!("{leaf_spelling}<{}>", nested.join(","))
    }
}

/// Same-artefact struct collisions keep the CAST intern suffix on the
/// TypeDecl leaf. Intern ROW is already [`intern_adt_type_decl_identity`]
/// (`argument::Arguments`); qualifying the suffix would move intern keys
/// off `Result<Arguments,PyError>`. A tombstoned leaf whose artefact
/// published fewer than two structs (`layout::Layout` Opaque beside
/// `typeobject::Layout`) still uses [`class_identity_spelling`].
fn intern_suffix_keeps_cast_leaf(llbc: &Llbc, leaf: &str) -> bool {
    llbc.iter_type_decls()
        .filter(|td| {
            matches!(td.kind, TypeDeclKind::Struct(_))
                && !td.published_struct_copy
                && td.item_meta.name_path_str().rsplit("::").next() == Some(leaf)
        })
        .count()
        >= 2
}

/// Option/Result intern-suffix head when the TypeDecl is rpath `s_Str0`
/// or a `newtype_oparg!` wrapper. [`charon_adt_to_ast_string`] (Vec
/// elements, CAST intern of the ADT itself) keeps the leaf so
/// `type_align` still sees `Vec<PathBuf>`.
fn crate_stripped_os_path_or_oparg_head(name_path: &str) -> Option<String> {
    let stripped = strip_crate_prefix(name_path);
    (is_os_path_family_root(&stripped) || is_oparg_newtype_spelling(&stripped)).then_some(stripped)
}

/// Declaration intern key when `name_path` is a marked exception class.
///
/// Other ADTs keep the leaf [`charon_adt_to_ast_string`] already renders.
/// A marked enum's type argument (`Result<usize, synth::E>`) has to name
/// the same key as its minted class, or a bare leaf collides with another
/// declaration.
fn marked_exception_ast_name(llbc: &Llbc, name_path: &str) -> Option<String> {
    let canon = strip_crate_prefix(name_path);
    let hint = exception_class_hint_for_paths(llbc_exception_class_hints(llbc), name_path, &canon)?;
    Some(crate::front::llbc_hints::exception_class_key(
        &hint.enum_path,
        None,
    ))
}

/// CAST head of one ADT declaration path.
///
/// A marked exception class is its intern key. A withdrawn duplicate leaf
/// is the crate-stripped path [`tombstoned_owner_spelling`] paints. A std
/// cell TypeDecl (`core::cell` / `std::cell` / crate-stripped `cell`,
/// leaf `Ref` / `RefMut` / `RefCell`) keeps that module path so a
/// harvested field spelling matches
/// [`crate::front::std_identity::is_std_cell_wrapper_path`]. Every other
/// ADT keeps the TypeDecl leaf.
fn adt_ast_head(
    llbc: &Llbc,
    name_path: &str,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    if let Some(key) = marked_exception_ast_name(llbc, name_path) {
        return key;
    }
    if crate::front::std_identity::is_std_cell_wrapper_path(name_path) {
        return super::class_identity_spelling(name_path, tombstoned);
    }
    let leaf = name_path.rsplit("::").next().unwrap_or(name_path);
    if tombstoned.contains(leaf) {
        super::tombstoned_owner_spelling(name_path, leaf, tombstoned)
    } else {
        leaf.to_string()
    }
}

/// `Vec<{physical}>` when `adt` is `alloc::vec::Vec` of a one-word Copy
/// struct (`one_word_copy_struct_item`). Shared by the field printer and
/// the CAST intern suffix so a tuple item, a nested type argument, and
/// `project_rust_vec` spell one Int RustVec.
fn adt_one_word_copy_struct_vec_ast(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
) -> Option<String> {
    rust_vec_one_word_copy_struct_item(
        &TyRef::Other(serde_json::json!({ "Adt": adt }).into()),
        llbc,
    )
    .map(|item| format!("Vec<{}>", item.physical))
}

/// Format a Charon `Adt` type body (`{"id": …, "generics": {"types": […]}}`).
pub(in crate::front::mir) fn charon_adt_to_ast_string(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
    depth: usize,
    tombstoned: &std::collections::HashSet<String>,
) -> String {
    if let Some(ast) = adt_one_word_copy_struct_vec_ast(adt, llbc) {
        return ast;
    }
    let id = adt.get("id");
    let type_args: Vec<String> = render_adt_type_args(adt, llbc, depth, tombstoned);
    // `id` is a `TypeDecl` id. `builtin` names a compiler ADT (`Tuple`,
    // `Box`, `Str`) when the declaration is not a user type.
    if adt.get("builtin").and_then(serde_json::Value::as_str) == Some("Tuple") {
        return if type_args.is_empty() {
            "()".to_string()
        } else {
            format!("({})", type_args.join(","))
        };
    }
    if let Some(builtin) = adt.get("builtin").filter(|b| !b.is_null()) {
        return charon_builtin_adt_to_ast_string(builtin, &type_args);
    }
    if let Some(def_id) = id.and_then(serde_json::Value::as_u64) {
        let td = llbc.type_by_id(def_id);
        let name = td
            .map(|td| td.item_meta.name_path())
            .unwrap_or_else(|| format!("??adt#{def_id}"));
        // A marked exception class uses its declaration intern key.
        // A leaf [`harden_duplicate_leaf_metadata`] withdrew is painted
        // as the crate-stripped path, matching [`adt_node_class_root_identity`].
        let head = adt_ast_head(llbc, &name, tombstoned);
        if type_args.is_empty() {
            return head;
        }
        // Keep supplied type arguments (`bookkeeper.py`
        // `getuniqueclassdef`). An omitted-default spelling is only
        // valid when Charon carries the declared default and the
        // argument equals it.
        return format!("{head}<{}>", type_args.join(","));
    }
    // A field type copied from another crate names the ADT by path. The
    // leaf is the same spelling the defining crate's numeric id rendered.
    // A marked exception class uses its declaration intern key.
    if let Some(path) = id.and_then(|i| i.get("Path")).and_then(|p| p.as_str()) {
        let head = adt_ast_head(llbc, path, tombstoned);
        if type_args.is_empty() {
            return head;
        }
        return format!("{head}<{}>", type_args.join(","));
    }
    let key = id
        .and_then(|i| i.as_object())
        .and_then(|m| m.keys().next().cloned())
        .or_else(|| id.and_then(|i| i.as_str()).map(str::to_string))
        .unwrap_or_else(|| "?".into());
    format!("??adt_id_{key}")
}

/// FieldRow.ty of a named by-value ADT: the crate-stripped TypeDecl
/// path `resolve_adt_field` stamps on FieldWrite.owner_root
/// (`class_identity_spelling`). `charon_adt_to_ast_string` is the ADT
/// leaf except a std cell, which keeps `cell::RefCell` / `cell::Ref` /
/// `cell::RefMut`; two TypeDecls that share that leaf (`module::struct::Code`
/// beside `eval::Code`) collide unless the row carries `name_path()`.
/// `consider_struct` / `all_fielddescrs` / `get_field_descr` key on
/// the STRUCT. An array-of-ADT layout qualifies the element the same
/// way and reassembles `[path;N]`. A slice-of-ADT layout, including
/// `[T]` reached through `Box` / `UnsafeCell`, qualifies the element
/// only when it is a by-value Copy struct
/// (`json_ty_is_by_value_copy_aggregate`, the FLAG_STRUCT item
/// `adt_node_class_root_identity` names) and keeps the wrapper
/// spelling; a slice of any other ADT keeps the spelling
/// `tyref_to_field_layout_string` produced. A raw-pointer field is
/// `lltype.py` `Ptr` of that pointee (`Ptr.TO`): qualify the pointee
/// the same way (`intern_adt_type_decl_identity`) and keep the
/// `*const` / `*mut` constructor, so `Bookkeeper.project_struct_field_type`
/// intern's `getuniqueclassdef` of the declaration rather than a
/// withdrawn leaf. References and builtins keep the spelling
/// `tyref_to_field_layout_string` already produced.
pub(in crate::front::mir) fn field_row_struct_identity(
    ty: &TyRef,
    llbc: &Llbc,
    layout: &str,
) -> Option<String> {
    // rlist.py ListRepr / listdef.py ListDef: a list-container layout
    // keeps the uninterned leaf (`Vec<u8>`). Rewriting it to a harvest
    // class identity would mint a ClassDef.
    if crate::front::semantic::is_list_family_spelling(layout) {
        return None;
    }
    if let Some((prefix, pointee_layout)) = raw_ptr_field_layout_parts(layout) {
        let peeled = type_node_peel_aliases_subst(tyref_node(ty, llbc)?, llbc)?;
        let node = peeled.as_ref();
        let pointee = node.as_object()?.get("RawPtr")?.as_array()?.first()?;
        let pointee_ty = TyRef::Other(pointee.clone().into());
        let qualified = field_row_struct_identity(&pointee_ty, llbc, pointee_layout.trim())?;
        return Some(format!("{prefix}{qualified}"));
    }
    if let Some((prefix, pointee_layout)) = ref_field_layout_parts(layout) {
        let peeled = type_node_peel_aliases_subst(tyref_node(ty, llbc)?, llbc)?;
        let node = peeled.as_ref();
        let pointee = node.as_object()?.get("Ref")?.as_array()?.get(1)?;
        let pointee_ty = TyRef::Other(pointee.clone().into());
        let qualified = field_row_struct_identity(&pointee_ty, llbc, pointee_layout.trim())?;
        return Some(format!("{prefix}{qualified}"));
    }
    if let Some((item, len)) = shaped_array_parts(layout) {
        let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
        let elem = node.as_object()?.get("Array")?.as_array()?.first()?;
        let elem_ty = TyRef::Other(elem.clone().into());
        let qualified = field_row_struct_identity(&elem_ty, llbc, item)?;
        return Some(if layout.trim_start().starts_with("Array<") {
            format!("Array<{qualified};{len}>")
        } else {
            format!("[{qualified};{len}]")
        });
    }
    if let Some((slice_ty, _)) = peel_unsafecell_box_to_slice_ty(ty, llbc) {
        let slice_spelling = {
            let rendered = tyref_to_ast_string(&slice_ty, llbc);
            peel_ref_prefix(&rendered).to_string()
        };
        let item = slice_element_spelling(layout)
            .map(str::to_string)
            .or_else(|| slice_element_spelling(&slice_spelling).map(str::to_string))?;
        let elem_ty = slice_tyref_element(&slice_ty, llbc)?;
        let elem_node = tyref_node(&elem_ty, llbc)?;
        if !json_ty_is_by_value_copy_aggregate(elem_node, llbc) {
            return None;
        }
        let qualified = field_row_struct_identity(&elem_ty, llbc, &item)?;
        if qualified == item {
            return None;
        }
        let slice = format!("[{item}]");
        if layout.matches(slice.as_str()).count() != 1 {
            return None;
        }
        return Some(layout.replacen(&slice, &format!("[{qualified}]"), 1));
    }
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let adt = node.as_object()?.get("Adt")?.as_object()?;
    if adt.get("builtin").is_some_and(|b| !b.is_null()) {
        return None;
    }
    let name_path = if let Some(def_id) = adt.get("id").and_then(serde_json::Value::as_u64) {
        let td = llbc.type_by_id(def_id)?;
        if !matches!(
            td.kind,
            TypeDeclKind::Struct(_) | TypeDeclKind::Enum(_) | TypeDeclKind::Union(_)
        ) {
            return None;
        }
        td.item_meta.name_path()
    } else if let Some(path) = adt
        .get("id")
        .and_then(|id| id.get("Path"))
        .and_then(serde_json::Value::as_str)
    {
        path.to_string()
    } else {
        return None;
    };
    if crate::front::semantic::is_list_family_spelling(&name_path) {
        return None;
    }
    let identity = strip_crate_prefix(&name_path);
    if identity.is_empty() {
        return None;
    }
    let leaf = name_path.rsplit("::").next().unwrap_or(&name_path);
    let layout_base = layout.split('<').next().unwrap_or(layout);
    // `charon_adt_to_ast_string` keeps the TypeDecl leaf when it is
    // unique. A withdrawn duplicate (`harden_duplicate_leaf_metadata`)
    // paints the crate-stripped path (`bytecode::CodeObject` beside a
    // local `pyre_interpreter::bytecode::CodeObject`). Both name this
    // TypeDecl; the Instantiated class root still has to intern.
    if layout_base != leaf
        && layout_base != identity
        && layout_base != name_path
        && !layout_base.ends_with(&format!("::{leaf}"))
    {
        return None;
    }
    let layout_suffix = layout
        .strip_prefix(layout_base)
        .or_else(|| layout.strip_prefix(leaf))?;
    // Instantiated skip_binder args make `intern_adt_type_decl_identity`
    // return None (that helper is the empty-args CAST intern). The
    // harvest FieldRow still has to intern the same class root CAST
    // uses (`adt_node_class_root_identity`). A TypeVar template keeps
    // the layout suffix (`Entry<??TypeVar#0,??TypeVar#1>`); a unique
    // Instantiated fill already contains `<` and is left alone.
    if let Some(root) = adt_node_class_root_identity(node, llbc, no_tombstoned_leaves()) {
        let canon = majit_ir::descr::canonical_struct_name(&root);
        if canon.contains('<') {
            return Some(canon);
        }
        return Some(majit_ir::descr::canonical_struct_name(&format!(
            "{canon}{layout_suffix}"
        )));
    }
    Some(majit_ir::descr::canonical_struct_name(&format!(
        "{identity}{layout_suffix}"
    )))
}

/// `*const T` / `*mut T` constructor and pointee spelling of a field
/// layout. One peel: a nested pointer is the pointee of this word
/// (`lltype.py` `Ptr`).
fn raw_ptr_field_layout_parts(layout: &str) -> Option<(&str, &str)> {
    if let Some(rest) = layout.strip_prefix("*const ") {
        Some(("*const ", rest))
    } else if let Some(rest) = layout.strip_prefix("*mut ") {
        Some(("*mut ", rest))
    } else {
        None
    }
}

/// `&T` / `&mut T` constructor and referent spelling of a field layout.
/// `tyref_reference_layout_string_with` keeps the reference constructor;
/// intern of the capture still has to name the Instantiated class root.
fn ref_field_layout_parts(layout: &str) -> Option<(&str, &str)> {
    if let Some(rest) = layout.strip_prefix("&mut ") {
        Some(("&mut ", rest))
    } else if let Some(rest) = layout.strip_prefix('&') {
        Some(("&", rest))
    } else {
        None
    }
}

/// `SomePtr(GcArray(STRUCT))` for a declared two-field `{integer, [STRUCT; 0]}`
/// wrapper (`rordereddict.py` `DICTENTRYARRAY = GcArray(DICTENTRY)`). A
/// primitive ITEM is [`crate::annotator::bookkeeper::flexible_gcarray_block_annotation`].
/// A pointer ITEM (`FixedSizeListRepr` of a W_Root / instance) stays the
/// list path. `wrapper` supplies `??TypeVar#N` arguments for harvested
/// generic rows. ARRAY.OF is the substituted item (`get_ll_dict` one
/// DICTENTRYARRAY per instantiation), not the TypeDecl template.
/// An unsubstituted `??TypeVar#N` field is one GC word (`llmemory.GCREF`),
/// the same seed [`gcarray_item_struct_ptr_annotation`] uses for the ITEM
/// pointer. Declared-GC of the ITEM is path identity
/// ([`spelling_path_is_declared_gc`]): harvest's leaf `StructId` is not
/// this TypeDecl (`rordereddict.py` `DICTENTRY`, `lltype.py` `Struct`).
pub(crate) fn struct_item_flexible_gcarray_block_annotation(
    reg: &crate::front::StructFieldRegistry,
    wrapper: &str,
    items_ty: &str,
) -> Option<crate::annotator::model::SomeValue> {
    use crate::translator::rtyper::llannotation::lltype_to_annotation;
    use crate::translator::rtyper::lltypesystem::lltype::{Array, Ptr, PtrTarget};

    let items_ty = substitute_typevar_markers(items_ty, &spelling_type_args(wrapper));
    let (item, 0) = shaped_array_parts(&items_ty)? else {
        return None;
    };
    if crate::front::typestr::peel_pointer_prefix(item).is_some() {
        return None;
    }
    if spelling_path_is_declared_gc(&reg.gc_struct_ids, item) {
        return None;
    }
    let mut visited = std::collections::HashSet::new();
    let entry = raw_struct_array_item_lltype_inner(reg, item, &mut visited, true)?;
    Some(lltype_to_annotation(Ptr {
        TO: PtrTarget::Array(Array::gc(entry)),
    }))
}

/// `GcArray(DICTENTRY)` of a bound item spelling (`get_ll_dict`
/// `DICTENTRYARRAY`). `raw_struct_array_item_lltype_inner` keeps the
/// `<K,V>` interned name when the span has no `??`.
pub(crate) fn gcarray_of_bound_struct_item(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::Array> {
    use crate::translator::rtyper::lltypesystem::lltype::Array;
    let mut visited = std::collections::HashSet::new();
    let entry = raw_struct_array_item_lltype_inner(reg, item, &mut visited, true)?;
    Some(Array::gc(entry))
}

fn spelling_type_args(spelling: &str) -> Vec<&str> {
    let Some(start) = spelling.find('<') else {
        return Vec::new();
    };
    let rest = &spelling[start + 1..];
    let mut depth = 1i32;
    for (i, &b) in rest.as_bytes().iter().enumerate() {
        match b {
            b'<' => depth += 1,
            b'>' if crate::front::typestr::is_thin_arrow_gt(rest.as_bytes(), i) => {}
            b'>' => {
                depth -= 1;
                if depth == 0 {
                    return split_top_level_type_args(rest[..i].trim());
                }
            }
            _ => {}
        }
    }
    Vec::new()
}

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
        out.push_str("??TypeVar");
    }
    out.push_str(rest);
    out
}

/// Instantiated item spelling of a cast dest (`lltype.py`
/// `direct_arrayitems`). One pointer or reference is peeled so
/// `*mut ITEM<…>`, `&mut ITEM<…>`, and a by-value `ITEM<…>` name the
/// same struct. The head is the crate-stripped declaration
/// (`class_identity_spelling`); type arguments are the same AST strings
/// [`render_adt_type_args`] gives the field rows. An empty argument
/// list is the template. A span that still contains `??` is left for
/// [`raw_struct_array_item_lltype_inner`], which keeps the template name.
pub(in crate::front::mir) fn instantiated_struct_item_spelling(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = tyref_node(ty, llbc)?;
    let node = strip_ty_wrappers(node, llbc)?;
    let node_peeled = type_node_peel_aliases_subst(node, llbc)?;
    if let Some(pointee) = one_level_pointer_pointee(node_peeled.as_ref(), llbc) {
        let pointee = strip_ty_wrappers(pointee.as_ref(), llbc)?;
        let struct_peeled = type_node_peel_aliases_subst(pointee, llbc)?;
        return instantiated_struct_item_spelling_of(struct_peeled.as_ref(), llbc, tombstoned);
    }
    instantiated_struct_item_spelling_of(node_peeled.as_ref(), llbc, tombstoned)
}

fn instantiated_struct_item_spelling_of(
    struct_node: &serde_json::Value,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let def_id = adt_node_def_id(struct_node)?;
    let td = llbc.type_by_id(def_id)?;
    if !matches!(td.kind, TypeDeclKind::Struct(_)) {
        return None;
    }
    let adt = struct_node.as_object()?.get("Adt")?.as_object()?;
    let identity = class_identity_spelling(td.item_meta.name_path_str(), tombstoned);
    let mut args = render_adt_type_args(adt, llbc, 0, tombstoned);
    // A header's inlined data has T's actual Struct TYPE (`lltype.py`
    // Struct._flds). Keep that declaration's owner: an enum variant can
    // share its leaf without being the same type.
    if is_refcount_header_template(&type_decl_unsuffixed_identity(td))
        && let Some(first) = args.first_mut()
        && let Some(arg) = type_decl_ref_generics(adt, llbc)
            .and_then(|g| g.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
        && let Some(arg_node) =
            strip_ty_indirections(arg, llbc).and_then(|node| type_node_peel_aliases(node, llbc))
        && let Some(arg_td) = adt_node_def_id(arg_node).and_then(|id| llbc.type_by_id(id))
        && matches!(arg_td.kind, TypeDeclKind::Struct(_))
    {
        let suffix = majit_ir::descr::generic_args_span(first).unwrap_or("");
        *first = format!(
            "{}{}",
            class_identity_spelling(arg_td.item_meta.name_path_str(), tombstoned),
            suffix
        );
    }
    if args.is_empty() {
        adt_node_class_root_identity(struct_node, llbc, tombstoned).or(Some(identity))
    } else {
        Some(format!("{identity}<{}>", args.join(",")))
    }
}

/// `lltype.Ptr(STRUCT)` of a non-GC `GcArray` ITEM (`rordereddict.py`
/// `DICTENTRY` inlined in `GcArray`; `lltype.py` `Struct`).
/// An unsubstituted `??TypeVar#N` field is one GC word (`llmemory.GCREF`).
pub(crate) fn gcarray_item_struct_ptr_lltype(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};

    let item = crate::front::typestr::peel_pointer_prefix(item).unwrap_or(item);
    let item = item.trim().trim_start_matches("mut ");
    // Declared-GC of this ITEM is [`struct_root_is_gcarray_item`]: harvest
    // also stores the leaf `StructId` (`note_declared_gc_owner`), which is
    // not this TypeDecl (`rordereddict.py` `DICTENTRY`, `lltype.py` `Struct`).
    let mut visited = std::collections::HashSet::new();
    let entry = raw_struct_array_item_lltype_inner(reg, item, &mut visited, true)?;
    let LowLevelType::Struct(st) = entry else {
        return None;
    };
    Some(LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(*st),
    })))
}

/// ITEM STRUCT of a GcArray-item spelling (`rordereddict.py` `DICTENTRY`,
/// `lltype.py` `Struct` inlined in `GcArray`).
pub(in crate::front::mir) fn gcarray_item_struct_lltype(
    reg: &crate::front::StructFieldRegistry,
    spelling: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    ptr_to_struct_item(gcarray_item_struct_ptr_lltype(reg, spelling)?)
}

fn ptr_to_struct_item(
    ptr_ty: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    match ptr_ty {
        LowLevelType::Ptr(ptr) => match ptr.TO {
            PtrTarget::Struct(st) => Some(LowLevelType::Struct(Box::new(st))),
            _ => None,
        },
        _ => None,
    }
}

/// `llmemory.sizeof(TYPE)` as a byte count, the same resolution
/// `jtransform.py` `rewrite_op_direct_ptradd` / `SizeDescr` uses
/// (`symbolic.get_size`). A STRUCT needs a row in `layouts`.
pub(in crate::front::mir) fn llmemory_sizeof_bytes(
    ty: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
    layouts: &crate::codewriter::call::StructLayoutTable,
) -> Option<i64> {
    use crate::flowspace::model::ConstValue;
    use crate::translator::rtyper::lltypesystem::llmemory;

    let ConstValue::AddressOffset(addr) = llmemory::sizeof(ty, None).ok()? else {
        return None;
    };
    addr.byte_size(&LayoutTableOffsetLayout(layouts)).ok()
}

/// `CallControl`'s `OffsetLayout`: name → harvested `StructLayout`.
///
/// `register_ordereddict_entry_rows` keys a monomorph by
/// `from_canonical(template).instantiate(args)` before
/// `register_struct_ids`. `from_canonical_spelling` is that identity
/// without the intern table; `struct_id_for_name` is the later
/// `CallControl.struct_layout_for` path.
struct LayoutTableOffsetLayout<'a>(&'a crate::codewriter::call::StructLayoutTable);

fn layout_table_layout(
    layouts: &crate::codewriter::call::StructLayoutTable,
    name: &str,
) -> Option<std::rc::Rc<crate::codewriter::call::StructLayout>> {
    let table = layouts.borrow();
    if let Some(sid) = majit_ir::descr::struct_id_for_name(name)
        && let Some(layout) = table.get(&sid)
    {
        return Some(layout.clone());
    }
    let spelling = majit_ir::descr::StructId::from_canonical_spelling(name);
    if let Some(layout) = table.get(&spelling) {
        return Some(layout.clone());
    }
    table
        .get(&majit_ir::descr::StructId::from_canonical(name))
        .cloned()
}

impl crate::translator::rtyper::lltypesystem::llmemory::OffsetLayout
    for LayoutTableOffsetLayout<'_>
{
    fn field_offset(&self, struct_name: &str, fldname: &str) -> Option<i64> {
        layout_table_layout(self.0, struct_name).and_then(|layout| {
            layout
                .fields
                .iter()
                .find(|field| field.name == fldname)
                .map(|field| field.offset as i64)
        })
    }

    fn struct_size(&self, struct_name: &str) -> Option<i64> {
        layout_table_layout(self.0, struct_name).map(|layout| layout.size as i64)
    }
}

/// `TO.OF` of `<*T>::add` (`lltype.py` `direct_ptradd`). A GcArray-item
/// STRUCT (`rordereddict.py` `DICTENTRY`) whose `llmemory.sizeof` matches
/// `pointee_size` is that named item so `SomePtr.getattr` sees `key` /
/// `f_valid` / `value` / `f_hash`. Any other pointee keeps the size-based
/// Char / Signed / FixedSizeArray item.
pub(in crate::front::mir) fn ptradd_item_lltype(
    reg: Option<&crate::front::StructFieldRegistry>,
    root: &str,
    spelling: &str,
    pointee_size: i64,
    layouts: &crate::codewriter::call::StructLayoutTable,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    if let Some(reg) = reg
        && crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, root)
        && let Some(item) = gcarray_item_struct_lltype(reg, spelling)
        && llmemory_sizeof_bytes(&item, layouts) == Some(pointee_size)
    {
        return item;
    }
    item_lltype_for_size(pointee_size)
}

/// `lltype.Ptr(STRUCT)` of a non-GC `GcArray` ITEM (`rordereddict.py`
/// `DICTENTRY` inlined in `GcArray`; `lltype.py` `Struct`).
/// `llannotation.py` `lltype_to_annotation` of that Ptr is SomePtr.
/// An unsubstituted `??TypeVar#N` field is one GC word (`llmemory.GCREF`).
pub(crate) fn gcarray_item_struct_ptr_annotation(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
) -> Option<crate::annotator::model::SomeValue> {
    use crate::translator::rtyper::llannotation::lltype_to_annotation;
    gcarray_item_struct_ptr_lltype(reg, item).map(lltype_to_annotation)
}

/// Thin Arc/Rc header template (`alloc::sync::ArcInner` /
/// `alloc::rc::{RcBox,RcInner}` and crate-stripped spellings).
/// `{strong, weak, data: T}` is `lltype.py` `Struct`. A user type whose
/// last segment is `ArcInner` is not this family.
fn is_refcount_header_template(template: &str) -> bool {
    matches!(
        template,
        "alloc::sync::ArcInner"
            | "sync::ArcInner"
            | "alloc::rc::RcBox"
            | "rc::RcBox"
            | "alloc::rc::RcInner"
            | "rc::RcInner"
    )
}

fn is_thin_arc_template(template: &str) -> bool {
    matches!(template, "alloc::sync::Arc" | "sync::Arc")
}

fn is_thin_rc_template(template: &str) -> bool {
    matches!(template, "alloc::rc::Rc" | "rc::Rc")
}

fn refcount_header_family_template(name: &str) -> Option<String> {
    let template = majit_ir::descr::strip_generic_args(name.trim());
    (is_refcount_header_template(template.as_ref())
        || is_thin_arc_template(template.as_ref())
        || is_thin_rc_template(template.as_ref()))
    .then(|| template.into_owned())
}

/// FunDecl owner of a refcount header or thin Arc/Rc handle. Inherent
/// / trait methods on that owner are `FunctionPath` (`rpbc.py`
/// `FunctionsPBCRepr` → `direct_call`); `SomePtr.getattr` is fields.
/// The unsuffixed template is the same family: it has no concrete `T`
/// and must not intern a ClassDef (`data` stays `??TypeVar`).
/// `&T` / `*mut T` / `NonNull<T>` of that family is the same pointer
/// (`lltype.py` `SomePtr`); a leftover `&` used to intern ClassDef.
pub(crate) fn is_refcount_header_or_thin_handle_path(name: &str) -> bool {
    let t = name.trim();
    refcount_header_family_template(t).is_some()
        || crate::annotator::bookkeeper::peel_one_pointer(t)
            .is_some_and(|inner| refcount_header_family_template(&inner).is_some())
}

/// The declared handle pointer determines its header TYPE. Preserve the
/// header's argument list; an allocator argument belongs to Arc/Rc only.
fn refcount_header_intern_item(
    reg: &crate::front::StructFieldRegistry,
    spelling: &str,
) -> Option<String> {
    let spelling = spelling.trim();
    let pointee;
    let t = if refcount_header_family_template(spelling).is_some() {
        spelling
    } else {
        pointee = crate::annotator::bookkeeper::peel_one_pointer(spelling)?;
        if !is_refcount_header_template(majit_ir::descr::strip_generic_args(&pointee).as_ref()) {
            return None;
        }
        &pointee
    };
    if t.contains("??") {
        return None;
    }
    majit_ir::descr::generic_args_span(t)?;
    let template = majit_ir::descr::strip_generic_args(t);
    if is_refcount_header_template(template.as_ref()) {
        return Some(t.to_string());
    }
    if !is_thin_arc_template(template.as_ref()) && !is_thin_rc_template(template.as_ref()) {
        return None;
    }
    let ptr = reg
        .intern_field_rows(t)?
        .iter()
        .find(|row| row.name == "ptr")?;
    let ptr_ty = substitute_typevar_markers(&ptr.ty, &spelling_type_args(t));
    let header = crate::annotator::bookkeeper::peel_one_pointer(&ptr_ty)?;
    let template = majit_ir::descr::strip_generic_args(&header);
    (is_refcount_header_template(template.as_ref())
        && majit_ir::descr::generic_args_span(&header).is_some()
        && !header.contains("??"))
    .then_some(header)
}

/// Instantiated refcount header or thin Arc/Rc handle (`ArcInner<T>` /
/// `Arc<T>` / `RcBox<T>` / `Rc<T>`). The unsuffixed template has no
/// concrete `T` and is not this intern.
pub(crate) fn is_refcount_header_instantiation(spelling: &str) -> bool {
    let t = crate::front::typestr::peel_pointer_prefix(spelling).unwrap_or(spelling);
    majit_ir::descr::generic_args_span(t).is_some()
        && !t.contains("??")
        && is_refcount_header_or_thin_handle_path(t)
}

/// `lltype.Ptr(STRUCT)` of an instantiated refcount header
/// (`ArcInner<T>` / `RcBox<T>` / `RcInner<T>`; `lltype.py` `Struct`).
/// A thin `Arc<T>` / `Rc<T>` handle intern's the same pointer.
/// Registry rows, keep the `<T>` intern name, substitute TypeVar,
/// wrap Ptr. `data: T` is the inlined nested Struct (`_ptr._expose` /
/// getsubstruct). An unsubstituted `??TypeVar#N` field fails closed.
pub(crate) fn refcount_header_struct_ptr_lltype(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};

    let header = refcount_header_intern_item(reg, item)?;
    let mut visited = std::collections::HashSet::new();
    let LowLevelType::Struct(st) = intern_refcount_header_struct(reg, &header, &mut visited)?
    else {
        return None;
    };
    Some(LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(*st),
    })))
}

fn intern_refcount_header_struct(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
    visited: &mut std::collections::HashSet<String>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, Struct};
    let name = reg.resolved_owner_key(item)?;
    let intern_name = match majit_ir::descr::generic_args_span(item) {
        Some(span) if !span.contains("??") => format!("{name}{span}"),
        _ => return None,
    };
    if !visited.insert(intern_name.clone()) {
        return None;
    }
    let out = (|| {
        let rows = reg.intern_field_rows(item)?;
        if rows.is_empty() {
            return None;
        }
        let args = spelling_type_args(item);
        let mut fields = Vec::with_capacity(rows.len());
        for row in rows {
            let ty = substitute_typevar_markers(&row.ty, &args);
            if spelling_is_unsubstituted_typevar(&ty) {
                return None;
            }
            let ll = refcount_header_field_lltype(reg, &ty, visited)?;
            fields.push((row.name.clone(), ll));
        }
        Some(LowLevelType::Struct(Box::new(Struct::registry_fields(
            &intern_name,
            fields,
            GcKind::Raw,
        ))))
    })();
    visited.remove(&intern_name);
    out
}

/// Header field intern: scalars, leftover `atomic::Atomic*` integers,
/// pointer words via [`field_row_lltype`], by-value `data: T` as the
/// nested Struct (`getsubstruct`). Fail closed on a missing type.
fn refcount_header_field_lltype(
    reg: &crate::front::StructFieldRegistry,
    ty: &str,
    visited: &mut std::collections::HashSet<String>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    let t = ty.trim();
    if spelling_is_unsubstituted_typevar(t) {
        return None;
    }
    if let Some(ll) = crate::annotator::bookkeeper::scalar_lltype(t) {
        return Some(ll);
    }
    if let Some(ll) = leftover_atomic_integer_lltype(t) {
        return Some(ll);
    }
    if crate::front::typestr::peel_pointer_prefix(t).is_some() {
        return field_row_lltype(reg, t, visited);
    }
    if reg.intern_field_rows(t).is_some() {
        return raw_struct_array_item_lltype(reg, t, visited);
    }
    None
}

/// `llannotation.py` `lltype_to_annotation` of
/// [`refcount_header_struct_ptr_lltype`].
pub(crate) fn refcount_header_struct_ptr_annotation(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
) -> Option<crate::annotator::model::SomeValue> {
    use crate::translator::rtyper::llannotation::lltype_to_annotation;
    refcount_header_struct_ptr_lltype(reg, item).map(lltype_to_annotation)
}

/// Instantiated intern key of a refcount header behind one pointer
/// word (`&ArcInner<T>`), or a by-value thin `Arc<T>` / `Rc<T>` handle.
/// Stamp the header `<T>` spelling so residual `"ref"` intern's
/// `llannotation.py` `lltype_to_annotation` of `Ptr(STRUCT)`. A span
/// that still contains `??` fails closed.
fn tyref_is_refcount_header_or_thin_handle(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(node) = strip_ty_indirections(node, llbc) else {
        return false;
    };
    let Some(node_cow) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node_cow.as_ref();
    let pointee_cow = one_level_pointer_pointee(node, llbc);
    let peeled_pointee;
    let node = match pointee_cow.as_deref() {
        Some(pointee) => {
            let Some(stripped) = strip_ty_wrappers(pointee, llbc) else {
                return false;
            };
            peeled_pointee = match type_node_peel_aliases_subst(stripped, llbc) {
                Some(peeled) => peeled,
                None => return false,
            };
            peeled_pointee.as_ref()
        }
        None => node,
    };
    let Some(td) = adt_node_def_id(node).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    matches!(td.kind, TypeDeclKind::Struct(_))
        && is_refcount_header_or_thin_handle_path(&type_decl_unsuffixed_identity(td))
}

pub(in crate::front::mir) fn refcount_header_ptr_return_class_root(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
) -> Option<String> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let node_cow = type_node_peel_aliases_subst(node, llbc)?;
    let node = node_cow.as_ref();
    let pointee_cow = one_level_pointer_pointee(node, llbc);
    let peeled_pointee;
    let node = match pointee_cow.as_deref() {
        Some(pointee) => {
            let stripped = strip_ty_wrappers(pointee, llbc)?;
            peeled_pointee = type_node_peel_aliases_subst(stripped, llbc)?;
            peeled_pointee.as_ref()
        }
        None => node,
    };
    let def_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(def_id)?;
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    let identity = type_decl_unsuffixed_identity(td);
    if is_refcount_header_template(&identity) {
        let spelling = instantiated_struct_item_spelling(ty, llbc, tombstoned)?;
        return is_refcount_header_instantiation(&spelling).then_some(spelling);
    }
    if !(is_thin_arc_template(&identity) || is_thin_rc_template(&identity)) {
        return None;
    }
    let ptr = fields
        .iter()
        .find(|field| field.name.as_deref() == Some("ptr"))?;
    // Only a one-word handle is the header pointer. A non-ZST allocator
    // adds storage to the handle and cannot be erased to that pointer.
    for field in fields {
        if std::ptr::eq(field, ptr) {
            continue;
        }
        let concrete = substitute_spill_typevars(&field.ty, node, llbc)
            .unwrap_or_else(|| clone_tyref(&field.ty));
        if !tyref_is_void_zst(&concrete, llbc) {
            return None;
        }
    }
    let concrete_ptr = substitute_spill_typevars(&ptr.ty, node, llbc)?;
    let header = instantiated_struct_item_spelling(&concrete_ptr, llbc, tombstoned)?;
    let template = majit_ir::descr::strip_generic_args(&header);
    (is_refcount_header_template(template.as_ref()) && is_refcount_header_instantiation(&header))
        .then_some(header)
}

/// `InteriorPtrRepr.lowleveltype` of a source-level reference to a scanned
/// array element. The parent ARRAY belongs to its TYPE, not a ClassDef field.
pub(in crate::front::mir) fn gcarray_item_pointer_concretetype(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    reg: Option<&crate::front::StructFieldRegistry>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};
    if !ty_is_gcarray_item_pointer(ty, llbc, gc_struct_ids, raw_alloc_flavor_structs) {
        return None;
    }
    let item = instantiated_struct_item_spelling(ty, llbc, no_tombstoned_leaves())?;
    let array = gcarray_of_bound_struct_item(reg?, &item)?;
    let parent = Ptr {
        TO: PtrTarget::Array(array.clone()),
    };
    Some(LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(parent._interior_ptr_type_with_index(&array.OF)),
    })))
}

fn spelling_is_unsubstituted_typevar(ty: &str) -> bool {
    let t = crate::front::typestr::peel_pointer_prefix(ty.trim()).unwrap_or(ty.trim());
    let t = t.trim().trim_start_matches("mut ");
    t.starts_with("??TypeVar")
}

fn raw_struct_array_item_lltype(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
    visited: &mut std::collections::HashSet<String>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    raw_struct_array_item_lltype_inner(reg, item, visited, false)
}

fn raw_struct_array_item_lltype_inner(
    reg: &crate::front::StructFieldRegistry,
    item: &str,
    visited: &mut std::collections::HashSet<String>,
    typevar_as_gcref: bool,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, GcKind, LowLevelType, Struct};
    let name = reg.resolved_owner_key(item)?;
    // ARRAY.OF is the instantiation's own Struct: `get_ll_dict` mints one
    // `DICTENTRY` per `(DICTKEY, DICTVALUE)`. `cpu.interiorfielddescrof` /
    // `get_interiorfield_descr` / `get_field_descr` /
    // `symbolic.get_field_token` read that Struct's offsets. Interned
    // `_name` keeps the balanced `<…>` span on the template identity
    // (`resolved_owner_key`). A span that still names an unbound type
    // variable (`??TypeVar#N`) is not an instantiation, so the Struct
    // keeps the template name.
    //
    // Rows are the monomorph `register_ordereddict_entry_rows` published
    // under that suffixed key. `intern_field_rows` prefers the exact key,
    // the same preference `project_struct_rows` uses. The template row is
    // `??TypeVar`; substituting the struct name's arguments would put the
    // external key spelling back into a field whose internal repr is the
    // object pointer (`rmodel.py` `externalvsinternal`, `gcref=False`).
    // `field_rows` strips `<…>` and is the fallback inside
    // `intern_field_rows` when no suffixed key was published.
    let intern_name = match majit_ir::descr::generic_args_span(item) {
        Some(span) if !span.contains("??") => format!("{name}{span}"),
        _ => name.clone(),
    };
    if !visited.insert(intern_name.clone()) {
        return None;
    }
    let out = (|| {
        let rows = reg.intern_field_rows(item)?;
        if rows.is_empty() {
            return None;
        }
        let args = spelling_type_args(item);
        let mut fields = Vec::with_capacity(rows.len());
        for row in rows {
            let ty = substitute_typevar_markers(&row.ty, &args);
            let ll = match field_row_lltype(reg, &ty, visited) {
                Some(ll) => ll,
                None if typevar_as_gcref && spelling_is_unsubstituted_typevar(&ty) => {
                    (*GCREF).clone()
                }
                None => return None,
            };
            fields.push((row.name.clone(), ll));
        }
        Some(LowLevelType::Struct(Box::new(Struct::registry_fields(
            &intern_name,
            fields,
            GcKind::Raw,
        ))))
    })();
    visited.remove(&intern_name);
    out
}

/// Harvest leftover `atomic::AtomicUsize` / `AtomicU64` / `AtomicIsize`
/// spelling (`tyref_to_field_layout_string_with` peels the inner scalar).
/// Only `atomic::` paths, so a user class of the same leaf is not stolen.
fn leftover_atomic_integer_lltype(
    ty: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    let t = ty.trim();
    let (owner, leaf) = t.rsplit_once("::")?;
    if owner != "core::sync::atomic" && owner != "sync::atomic" {
        return None;
    }
    let inner = match leaf {
        "AtomicUsize" => "usize",
        "AtomicU64" => "u64",
        "AtomicIsize" => "isize",
        _ => return None,
    };
    crate::annotator::bookkeeper::scalar_lltype(inner)
}

pub(in crate::front::mir) fn field_row_lltype(
    reg: &crate::front::StructFieldRegistry,
    ty: &str,
    visited: &mut std::collections::HashSet<String>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
    use crate::translator::rtyper::rclass::OBJECTPTR;

    let t = ty.trim();
    if t.starts_with("??") {
        return None;
    }
    // rffi.py `CArrayPtr`; same row `project_struct_field_type` annotates.
    if let Some(llty) = crate::annotator::bookkeeper::fn_ptr_cell_pointer_lltype(t) {
        return Some(llty);
    }
    // Fat `&[T]` / `&str` / `&dyn Trait` (`fat_ptr_layout::spelling_is_fat_ptr`,
    // the same unsized-pointee walk `tyref_is_fat_ref` uses on a TyRef).
    if crate::fat_ptr_layout::spelling_is_fat_ptr(t) {
        return None;
    }
    if let Some(ll) = crate::annotator::bookkeeper::scalar_lltype(t) {
        return Some(ll);
    }
    if let Some(pointee) = crate::front::typestr::peel_pointer_prefix(t) {
        let pointee = pointee.trim();
        if pointee.starts_with("??") {
            return None;
        }
        // rstr.py `STRPTR = Ptr(STR)` before `llmemory.GCREF` and
        // `rclass.OBJECTPTR`. Same order as `fn_ptr_tyref_to_lltype`.
        // The STR layout (`Utf8Str` / `BytesBlock`) implements GcType
        // and has a class identity, so those later arms would otherwise
        // steal the field. `project_struct_field_type` of the same
        // spelling is SomeString; wrap (`newbytes`) takes that STR, not
        // a W_Root.
        if is_str_family_class_root(pointee) || is_rstr_str_layout_declaration(pointee) {
            return Some(crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone());
        }
        // `llmemory.py` `GCREF` is only the erased pointer
        // (`annlowlevel.cast_instance_to_gcref`, `rerased`).
        if crate::annotator::bookkeeper::is_gcref_type_spelling(pointee) {
            return Some((*GCREF).clone());
        }
        // Harvest `GcType` without class identity. A classed instance
        // field is `rclass.py` `InstanceRepr.lowleveltype` (`OBJECTPTR`);
        // `rordereddict.py` `get_ll_dict` uses `r_key.lowleveltype`.
        if spelling_is_declared_gc(&reg.gc_struct_ids, pointee)
            && (!spelling_has_class_identity(reg, pointee)
                || crate::annotator::bookkeeper::struct_root_has_no_classdef(pointee, Some(reg))
                    .is_some())
        {
            return Some((*GCREF).clone());
        }
        // Shared scalar mapping (`scalar_lltype`); a raw pointer to that
        // scalar is the address word (`pointer_field_lltype`).
        if crate::annotator::bookkeeper::scalar_lltype(pointee).is_some() {
            return Some(LowLevelType::Address);
        }
        // List / fn-ptr already have their own seeds
        // (`raw_ptr_pointee_is_non_adt_spelling`, a916).
        if raw_ptr_pointee_is_non_adt_spelling(t, pointee) {
            return None;
        }
        // Non-GC raw-storage ADT (`adt_def_is_raw_storage` /
        // `raw_word_owners`, e9d3): `Ptr` of the harvested Raw struct.
        if reg.raw_word_owner_contains(pointee) {
            return pointer_to_raw_struct_lltype(reg, pointee, visited);
        }
        // Classed ADT / instance (`record_struct_id` `class_identity`,
        // a916 `tyref_raw_ptr_to_classed_instance_spelling`): the
        // instance pointer (`rclass.OBJECTPTR` / `fn_ptr_tyref_to_lltype`).
        if spelling_has_class_identity(reg, pointee) {
            return Some(OBJECTPTR.clone());
        }
        // Harvested rows without a class object (a fixture, or a
        // declaration `record_struct_id` skipped): `Ptr` of that Raw
        // struct (`llannotation.py` `lltype_to_annotation` of `Ptr`).
        if reg.field_rows(pointee).is_some() {
            return pointer_to_raw_struct_lltype(reg, pointee, visited);
        }
        return None;
    }
    if is_str_family_class_root(t) || is_rstr_str_layout_declaration(t) {
        return Some(crate::translator::rtyper::lltypesystem::rstr::STRPTR.clone());
    }
    if spelling_is_declared_gc(&reg.gc_struct_ids, t) {
        return Some((*GCREF).clone());
    }
    // By-value `#[repr(transparent)]` is the unique non-ZST field
    // (`transparent_nonzst_field`). Peel before the nested inline
    // Struct arm. The wrapper intern is the inner intern
    // (`rordereddict.py` `get_ll_dict`; `lltype.py`
    // `_interior_ptr._expose` of a Ptr field returns the pointer).
    // A non-transparent by-value struct keeps the nested Struct.
    if let Some(inner) = reg.transparent_inner_field(t)
        && inner != t
        && let Some(ll) = field_row_lltype(reg, &inner, visited)
    {
        return Some(ll);
    }
    if reg.field_rows(t).is_some() {
        return raw_struct_array_item_lltype(reg, t, visited);
    }
    None
}

/// `Ptr` of the harvested Raw struct for `pointee`.
fn pointer_to_raw_struct_lltype(
    reg: &crate::front::StructFieldRegistry,
    pointee: &str,
    visited: &mut std::collections::HashSet<String>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};
    let container = raw_struct_array_item_lltype(reg, pointee, visited)?;
    let to = match container {
        LowLevelType::Struct(st) => PtrTarget::Struct(*st),
        _ => return None,
    };
    Some(LowLevelType::Ptr(Box::new(Ptr { TO: to })))
}

/// Harvest wrote a class object for `pointee` (`record_struct_id` /
/// `class_identity`). `Some(None)` is two declarations sharing a
/// spelling (`Bookkeeper.getdesc` refuses to merge) — not classed.
pub(in crate::front::mir) fn spelling_has_class_identity(
    reg: &crate::front::StructFieldRegistry,
    pointee: &str,
) -> bool {
    let template = majit_ir::descr::strip_generic_args(pointee.trim());
    let template = template.as_ref();
    if template.is_empty() {
        return false;
    }
    let canon = majit_ir::descr::canonical_struct_name(template);
    let leaf = template.rsplit("::").next().unwrap_or(template);
    let resolved = reg.resolved_owner_key(template);
    [template, canon.as_str(), leaf]
        .into_iter()
        .chain(resolved.as_deref())
        .any(|key| matches!(reg.class_identity.get(key), Some(Some(_))))
}

/// Harvested low-level struct whose fields annotate as `SomePtr`
/// (`gcarray_item_struct_ptr_annotation` / `raw_struct_ptr_annotation`).
/// Shared by the mix-level `OBJECTPTR` and `STRPTR` field predicates.
fn harvested_ll_struct_container(
    reg: &crate::front::StructFieldRegistry,
    owner_root: &str,
) -> bool {
    crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, owner_root)
        || reg.is_raw_word_struct_owner(owner_root)
}

/// Mix-level boundary of a harvested `OBJECTPTR` field: store emits
/// `cast_instance_to_base_ptr` (`annlowlevel.py`; `rclass.py`
/// `ll_cast_to_object`); load emits `__cast_instance_intrinsic`
/// (`annlowlevel.py` `cast_base_ptr_to_instance` /
/// `CastBasePtrToInstanceEntry`). `SomePtr.getattr` / `setattr`
/// (`lltype.py`) stay on the field word; the frontend crosses the
/// instance boundary with those casts.
///
/// The container is a `GcArray` ITEM (`struct_root_template_is_gcarray_item`)
/// or a raw-word struct (`is_raw_word_struct_owner`) — the same
/// containers `gcarray_item_struct_ptr_annotation` /
/// `raw_struct_ptr_annotation` type as `SomePtr`. The field row is
/// `rclass::OBJECTPTR` (`field_row_lltype`). The value is a
/// classed pointer, including a by-value `#[repr(transparent)]`
/// wrapper peeled to one (`ObjectKey` / `IdentityKey`).
pub(in crate::front::mir) fn harvested_ll_objectptr_field(
    reg: &crate::front::StructFieldRegistry,
    owner_root: &str,
    field_ty_spelling: &str,
) -> bool {
    use crate::translator::rtyper::rclass::OBJECTPTR;

    if !harvested_ll_struct_container(reg, owner_root) {
        return false;
    }
    let Some(ll) = field_row_lltype(
        reg,
        field_ty_spelling,
        &mut std::collections::HashSet::new(),
    ) else {
        return false;
    };
    ll == *OBJECTPTR && spelling_is_classed_instance(reg, field_ty_spelling)
}

/// Mix-level boundary of a harvested `STRPTR` field: load emits `hlstr`,
/// store emits `llstr` (`annlowlevel.py` `HLStrEntry` / `LLStrEntry`).
/// `SomePtr.getattr` / `setattr` (`lltype.py`) stay on the field word;
/// the frontend crosses the high-level string boundary with those
/// entries. The container is [`harvested_ll_struct_container`]. The
/// field row is `rstr.STRPTR` (`field_row_lltype`). The declared
/// spelling is a high-level string (`is_str_family_class_root` after
/// the same pointer / transparent peel as [`spelling_is_classed_instance`]).
pub(in crate::front::mir) fn harvested_ll_strptr_field(
    reg: &crate::front::StructFieldRegistry,
    owner_root: &str,
    field_ty_spelling: &str,
) -> bool {
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

    if !harvested_ll_struct_container(reg, owner_root) {
        return false;
    }
    let Some(ll) = field_row_lltype(
        reg,
        field_ty_spelling,
        &mut std::collections::HashSet::new(),
    ) else {
        return false;
    };
    ll == *STRPTR && spelling_is_high_level_string(reg, field_ty_spelling)
}

/// Pointer whose pointee has class identity, or a by-value
/// `#[repr(transparent)]` wrapper peeled to that pointer
/// (`field_row_lltype` by-value peel / `peel_transparent_cast_root`).
fn spelling_is_classed_instance(reg: &crate::front::StructFieldRegistry, spelling: &str) -> bool {
    let spelling = spelling.trim();
    if let Some(pointee) = crate::front::typestr::peel_pointer_prefix(spelling) {
        let pointee = pointee.trim().trim_start_matches("mut ");
        return spelling_has_class_identity(reg, pointee);
    }
    if let Some(inner) = reg.transparent_inner_field(spelling)
        && inner != spelling
    {
        return spelling_is_classed_instance(reg, &inner);
    }
    false
}

/// Declared field spelling of a high-level string (`SomeString`): a
/// pointer to a str-family class root, a by-value str-family type, or
/// a `#[repr(transparent)]` wrapper peeled to one (`StrKey` /
/// `BytesKey`). STRPTR itself is decided from [`field_row_lltype`].
fn spelling_is_high_level_string(reg: &crate::front::StructFieldRegistry, spelling: &str) -> bool {
    let spelling = spelling.trim();
    if let Some(pointee) = crate::front::typestr::peel_pointer_prefix(spelling) {
        let pointee = pointee.trim().trim_start_matches("mut ");
        return is_str_family_class_root(pointee);
    }
    if let Some(inner) = reg.transparent_inner_field(spelling)
        && inner != spelling
    {
        return spelling_is_high_level_string(reg, &inner);
    }
    is_str_family_class_root(spelling)
}

/// Format a Charon builtin ADT id (`Box`/`Slice`/`Str`/`Array`).
pub(in crate::front::mir) fn charon_builtin_adt_to_ast_string(
    builtin: &serde_json::Value,
    type_args: &[String],
) -> String {
    let name = builtin
        .as_str()
        .or_else(|| {
            builtin
                .as_object()
                .and_then(|m| m.keys().next().map(String::as_str))
        })
        .unwrap_or("?");
    match name {
        // Charon's `Box` builtin maps to the `Box<T>` spelling.
        "Box" => match type_args.first() {
            Some(inner) => format!("Box<{inner}>"),
            None => "Box".to_string(),
        },
        "Str" => "str".to_string(),
        "Slice" => match type_args.first() {
            Some(inner) => format!("[{inner}]"),
            None => "[]".to_string(),
        },
        other => format!("??builtin_{other}"),
    }
}

/// Best-effort render of an array length.
/// `TyKind::Array`'s length: a `ConstantExpr` `[literal, ty]`, inline or
/// hash-consed in the constant table. Renders the decimal `N` of `[T; N]`.
pub(crate) fn charon_array_len_to_string(len: &serde_json::Value, llbc: &Llbc) -> String {
    let body = if let Some(id) = len.get("Deduplicated").and_then(serde_json::Value::as_u64) {
        match llbc.dedup_const_body(id) {
            Some(body) => body,
            None => return format!("??unresolved_len#{id}"),
        }
    } else if let Some(body) = len
        .get("Value")
        .and_then(serde_json::Value::as_array)
        .and_then(|pair| pair.get(1))
    {
        body
    } else {
        len
    };
    body.as_array()
        .and_then(|pair| pair.first())
        .and_then(|lit| lit.get("Integer"))
        .and_then(serde_json::Value::as_object)
        .and_then(|int| int.values().next())
        .and_then(serde_json::Value::as_array)
        .and_then(|parts| parts.get(1))
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("??len:{body}"))
}

/// The by-value nested struct leaves [`Lowering::flatten_list_storage_field`]
/// names `nested.leaf` on their GC owner: `W_ListObject`'s inline
/// Integer/Float/Bytes/Ascii storage `block` and `len`. writeanalyze reads
/// the same set, so an effect names a dotted leaf exactly when the trace's
/// field descr is that leaf.
pub(crate) fn is_flattened_storage_leaf(owner: &str, nested: &str, leaf: &str) -> bool {
    matches!(leaf, "block" | "len")
        && matches!(
            nested,
            "int_items" | "float_items" | "bytes_items" | "ascii_items"
        )
        && owner.rsplit("::").next() == Some("W_ListObject")
}

/// Drop Deref wrappers and the by-value storage field (`int_items` /
/// `float_items` / …) so the write base is the list pointer. Pair of
/// [`Lowering::flatten_list_storage_field`].
pub(in crate::front::mir) fn peel_nested_storage_place(inner: Place) -> Place {
    let mut cur = inner;
    loop {
        match cur.kind {
            PlaceKind::Projection(next, ProjectionElem::Atom(s)) if s == "Deref" => {
                cur = *next;
            }
            PlaceKind::Projection(next, ProjectionElem::Tagged(_)) => return *next,
            other => {
                cur.kind = other;
                return cur;
            }
        }
    }
}

/// Stable short label for an [`Rvalue::Aggregate`]'s [`Field`]
/// projection payload. Charon encodes `Field` as `[{"Adt"|"Tuple": ...}, idx]`,
/// where `idx` is the field's position. We project to
/// `<container>_<idx>` so synthetic FieldDescriptors stay readable.
pub(in crate::front::mir) fn field_label_from_payload(payload: &serde_json::Value) -> String {
    if let Some(arr) = payload.as_array()
        && arr.len() == 2
    {
        let container = arr[0]
            .as_object()
            .and_then(|m| m.keys().next().cloned())
            .unwrap_or_else(|| "Field".into());
        let idx = arr[1].as_u64().unwrap_or(u64::MAX);
        return format!("{container}_{idx}");
    }
    "field".into()
}

/// Return `(trait_leaf_ident, method_leaf_ident)` when the FunDecl's
/// raw `NameSeg` vec ends in two consecutive `Ident` segments — the
/// Charon shape for a trait method declaration (e.g.
/// `pyre_interpreter::shared_opcode::SharedOpcodeHandler::push_value`).
/// The penultimate Ident is the trait name, the leaf the method
/// name.
///
/// Distinct from [`Lowering::impl_method_owner`], which looks for an
/// `Impl` name segment preceding the leaf — that arm
/// fires for inherent / trait-impl methods Charon already resolved
/// at extraction time.  Trait method declarations have no `Impl`
/// segment because the body is the trait's default impl.
///
/// Used by the `CallKind::Trait` arm of
/// [`Lowering::call_target_segments`] to emit
/// `CallTarget::FunctionPath { segments: [trait_leaf, method_leaf] }`,
/// matching the direct-path key
/// `register_function_graph(direct_path, …)` at `lib.rs`
/// (`extract_trait_impls`'s `<default methods of <Trait>>` branch).
pub(in crate::front::mir) fn trait_method_owner(fd: &FunDecl) -> Option<(String, String)> {
    let segs = &fd.item_meta.name;
    if segs.len() < 2 {
        return None;
    }
    let leaf = match segs.last()? {
        NameSeg::Ident { ident: (s, _) } => s.clone(),
        _ => return None,
    };
    let parent = match &segs[segs.len() - 2] {
        NameSeg::Ident { ident: (s, _) } => s.clone(),
        _ => return None,
    };
    Some((parent, leaf))
}

/// Whether the call's trait reference leaves its implementation to be
/// selected at run time.
///
/// Charon records where the reference came from in its `kind`: `Dyn` for a
/// trait object, whose vtable is the only thing that names the target, as
/// against `Clause` (a bound on the enclosing generic, fixed by whoever
/// instantiated it), `TraitImpl` (an impl named outright) and `BuiltinOrAuto`.
/// Only the first is a dispatch; each of the others stands for exactly one
/// implementation, and a family of one has nothing to select.
///
/// `rpbc.py` splits the same two cases on whether the row's function
/// came out constant — `if isinstance(vlist[0], Constant): v =
/// hop.genop('direct_call', vlist, ...)`, and only the `else` arm appends the
/// row of graphs and emits `indirect_call`.
///
/// The reference arrives either inline or hash-consed: Charon writes
/// `Value: [id, body]` at the first occurrence and `Deduplicated:
/// id` afterwards. [`traitref_unwrap`] resolves both, and resolves them in a
/// loop — either spelling can nest inside the other, so peeling one of each
/// in a fixed order would leave a wrapper standing and make the `kind` read
/// miss. Missing it declines the call, which is safe but would make the
/// classification depend on how Charon happened to serialize the reference.
pub(in crate::front::mir) fn trait_ref_is_dyn(trait_ref: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(resolved) = traitref_unwrap(trait_ref, llbc, 0) else {
        return false;
    };
    resolved.get("kind").and_then(serde_json::Value::as_str) == Some("Dyn")
}

/// Resolve a call on a trait object as dynamic dispatch.
///
/// Charon keeps a call such as `self.head()` inside a trait default method as
/// `CallKind::Trait` pointing at the declaration of `head`. When the receiver
/// is a trait object and that declaration has no body, the direct
/// `[Trait, method]` path has nothing to execute; the receiver's
/// implementation family must select the target.
///
/// A reference the caller's instantiation already resolved is excluded, even
/// though its declaration is equally bodyless: the implementation is unique,
/// so the direct path names the impl's own graph and the call stays inside
/// the inline closure. See [`trait_ref_is_dyn`].
///
/// A bodyless declaration that takes no receiver is excluded too. `rpbc.py`
/// dispatches a methods-PBC on the instance the call is bound to, and the
/// lowering below reads that instance off the call's first argument; an
/// associated function has none, and the type it would be selected by is
/// fixed at the call site rather than carried by a value. Classifying one
/// here hands the lowering an argument list whose first entry is either
/// absent or an ordinary parameter standing in for a receiver.
pub(in crate::front::mir) fn abstract_trait_call_target(
    reg: &RegularCall,
    llbc: &Llbc,
) -> Option<(String, String)> {
    let CallKind::Trait(value) = &reg.kind else {
        return None;
    };
    let payload = value.as_array()?;
    if !trait_ref_is_dyn(payload.first()?, llbc) {
        return None;
    }
    let (trait_path, method_leaf) = trait_payload_path_and_method(value, llbc)?;
    let decl_id = trait_ref_decl_id(payload.first()?, llbc)?;
    // A `--monomorphize` trait declaration carries no method rows, so there
    // is no signature to read. The receiver is then guaranteed by the
    // reference kind: a method without `self` is callable on a trait object
    // only under `where Self: Sized`, which a `dyn Trait` never satisfies.
    if let Some(method) = llbc
        .trait_by_id(decl_id)?
        .methods
        .get(payload.get(1)?.as_u64()? as usize)
    {
        if !method.has_inputs {
            return None;
        }
    }
    let default_method_path = format!("{trait_path}::{method_leaf}");
    let has_body = llbc.iter_local_fns().any(|fd| {
        let path = fd.item_meta.name_path_str();
        (path == default_method_path || path.ends_with(&format!("::{default_method_path}")))
            && fd.has_unstructured_body()
    });
    if has_body {
        return None;
    }
    let trait_leaf = trait_path.rsplit("::").next()?.to_string();
    Some((trait_leaf, method_leaf))
}

/// Return the static graph path for an inherent method on a scalar type.
///
/// Its receiver is a scalar in the low-level model, so routing through
/// `CallTarget::Method` would perform an attribute lookup on an integer. The
/// Rust call is statically resolved already; use the registered impl graph
/// directly and keep the scalar receiver as its first argument.
///
/// This covers both `#[repr(transparent)]` wrappers and payload-free enums.
/// The latter are represented by their integer discriminant in the translated
/// graph.  PyPy's corresponding buffer requests are integer `BUF_*` flags
/// (`pypy/interpreter/baseobjspace.py`); Rust packages the same
/// decisions as inherent helpers on a scalar tag.  Those helpers remain
/// ordinary statically selected functions, not Python method lookups on the
/// integer.
pub(in crate::front::mir) fn scalar_inherent_method_path(
    reg: &RegularCall,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<Vec<String>> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let declaration = llbc.fn_by_id(*id)?;
    // A trait-impl FunDecl on a transparent / payload-free owner is still
    // the trait-impl graph. Owner-leaf belongs to the inherent method
    // (`spec_segments`); fall through to `registered_path_for_fun_decl`.
    if trait_impl_id_for_fundecl(declaration).is_some() {
        return None;
    }
    let (owner, method) = impl_method_owner_for_fundecl(llbc, declaration)?;
    let receiver = declaration.signature.inputs.first()?;
    let node = strip_ty_wrappers(tyref_node(receiver, llbc)?, llbc)?;
    let owner_id = adt_node_def_id(node)?;
    let owner_decl = llbc.type_by_id(owner_id)?;
    let is_payload_free_enum = matches!(
        &owner_decl.kind,
        TypeDeclKind::Enum(variants) if variants.iter().all(|variant| variant.fields.is_empty())
    );
    if !owner_decl.is_repr_transparent() && !is_payload_free_enum {
        return None;
    }
    // A transparent GC handle is a Ref instance (`gc_ref_pointer`), not
    // a scalar. This intercept would emit a FunctionPath without a
    // fun-decl id, so `install_gc_mut_ref_call` could not wrap `&mut
    // self`, and `&self` would miss MethodDesc.func_args.
    if gc_ref_pointer(
        &TyRef::Other(node.clone().into()),
        llbc,
        tombstoned,
        gc_struct_ids,
        0,
        raw_alloc_flavor_structs,
        struct_fields,
    ) {
        return None;
    }
    let mut path = crate::model::split_qualified_path(&owner);
    path.push(instance_leaf(llbc, declaration).unwrap_or(method));
    Some(path)
}

/// Compact identifier for a `CallKind::Trait` payload — the triple
/// `[trait_ref, method_idx, decl_id]`. We project to
/// `trait<decl_id>::m<method_idx>` so the synthesised path is small
/// and deterministic.  Falls back to `unknown` if the shape is
/// unexpected; callers should fail-loud on `unknown` if downstream
/// dispatch needs the actual impl.
pub(in crate::front::mir) fn trait_call_label(v: &serde_json::Value) -> String {
    if let Some(arr) = v.as_array() {
        let method_idx = arr.get(1).and_then(Value::as_u64).unwrap_or(u64::MAX);
        return format!("m{method_idx}");
    }
    "unknown".to_string()
}

/// `(full trait name path, method leaf)` from
/// `CallKind::Trait([trait_ref, method_idx])`.
pub(in crate::front::mir) fn trait_payload_path_and_method(
    v: &serde_json::Value,
    llbc: &Llbc,
) -> Option<(String, String)> {
    let arr = v.as_array()?;
    let decl_id = trait_ref_decl_id(arr.first()?, llbc)?;
    let method_leaf = llbc
        .trait_method_name(decl_id, arr.get(1)?.as_u64()?)?
        .to_string();
    let trait_path = llbc.trait_by_id(decl_id)?.item_meta.name_path();
    Some((trait_path, method_leaf))
}

/// Fully-qualified trait declaration path from a `CallKind::Trait` payload.
/// Sibling of [`trait_payload_owner`]: that helper returns only the leaf.
pub(in crate::front::mir) fn trait_payload_decl_path(
    v: &serde_json::Value,
    llbc: &Llbc,
) -> Option<String> {
    let arr = v.as_array()?;
    let decl_id = trait_ref_decl_id(arr.first()?, llbc)?;
    Some(llbc.trait_by_id(decl_id)?.item_meta.name_path())
}

/// `Vec<T>` as trait `Clone::clone` → the `list` builtin
/// (`rtype_bltn_list` / `rlist.py` `ll_copy`) when `T: Copy` and the
/// list item word is that value (`copy_nonoverlapping` /
/// [`json_ty_is_copy_element_bitwise_to_vec`]). `ll_arraycopy` never
/// calls `T::clone`. A `GcStruct` element, `Vec<Vec<U>>`, and
/// `Vec<String>` stay residual.
pub(in crate::front::mir) fn specialized_trait_clone_list_target(
    v: &serde_json::Value,
    llbc: &Llbc,
) -> Option<(Vec<String>, Option<(String, String, Option<String>)>)> {
    if !is_trait_clone_clone(v, llbc) {
        return None;
    }
    let node = trait_clone_self_node(v, llbc)?;
    let self_ty = serde_json::from_value::<TyRef>(node.clone()).ok()?;
    tyref_vec_clone_is_ll_copy(&self_ty, llbc).then(|| (vec!["list".to_string()], None))
}

/// `CallKind::Trait` payload of `core::clone::Clone::clone`.
pub(in crate::front::mir) fn is_trait_clone_clone(v: &serde_json::Value, llbc: &Llbc) -> bool {
    if let Some((trait_path, method_leaf)) = trait_payload_path_and_method(v, llbc)
        && trait_path == "core::clone::Clone"
        && method_leaf == "clone"
    {
        return true;
    }
    let Some(arr) = v.as_array() else {
        return false;
    };
    if arr.get(1).and_then(serde_json::Value::as_u64) != Some(0) {
        return false;
    }
    traitref_unwrap(arr.first().unwrap_or(v), llbc, 0)
        .and_then(|tref| tref.pointer("/kind/BuiltinOrAuto/builtin_data"))
        .and_then(serde_json::Value::as_str)
        == Some("Clone")
}

/// Owned `Self` of a trait `Clone::clone` obligation, from the trait-ref
/// generic `types[0]`. A leading `&` is peeled so a tuple `Self` is the
/// tuple, not the borrow (`tyref_is_tuple` does not peel refs).
pub(in crate::front::mir) fn trait_clone_self_node<'l>(
    v: &'l serde_json::Value,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let arr = v.as_array()?;
    let tref = traitref_unwrap(arr.first()?, llbc, 0)?;
    let ty = crate::front::clause_spec::trait_decl_pred(tref)?
        .pointer("/generics/types")?
        .as_array()?
        .first()?;
    let node = strip_ty_indirections(ty, llbc)?;
    if let Some(pointee) = node
        .as_object()
        .and_then(|o| o.get("Ref"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))
    {
        strip_ty_indirections(pointee, llbc)
    } else {
        Some(node)
    }
}

pub(in crate::front::mir) fn trait_ref_decl_id(
    trait_ref: &serde_json::Value,
    llbc: &Llbc,
) -> Option<u64> {
    let resolved = traitref_unwrap(trait_ref, llbc, 0)?;
    crate::front::clause_spec::trait_decl_pred(resolved)
        .and_then(|pred| pred.get("id"))
        .and_then(serde_json::Value::as_u64)
}

/// Strip the leading crate-name segment from a Charon `name_path()`.
/// Charon prefixes every fully-qualified path with the crate name
/// (`pyre_interpreter::frame::eval_loop_jit`); functions are named
/// relative to their module root instead (`frame::eval_loop_jit` for a
/// non-empty `module_path`, or the bare leaf for `module_path == ""`)
/// so `register_function_graph_alias` (lib.rs) can walk
/// `{bare, crate::*, pyre_interpreter::*, pyre_object::*, jit_artifact::*}`
/// aliases off the same `func.name`.
pub(crate) fn strip_crate_prefix(path: &str) -> String {
    match path.split_once("::") {
        Some((_crate, rest)) => rest.to_string(),
        // single-segment name (rare — top-level item without crate
        // prefix in some Charon outputs): leave as-is.
        None => path.to_string(),
    }
}

/// Production exception carrier (`error.rs PyError`). `OperationError`
/// is the exception instance; the host handle is that one GCREF word.
/// A fixture of the same leaf stays a struct.
pub(in crate::front::mir) fn owner_is_error_carrier(owner: &str) -> bool {
    let Some((parent, leaf)) = owner.rsplit_once("::") else {
        return false;
    };
    leaf == "PyError" && parent.rsplit("::").next() == Some("error")
}

pub(in crate::front::mir) fn tyref_is_error_carrier(ty: &TyRef, llbc: &Llbc) -> bool {
    adt_path_of_tyref(ty, llbc).is_some_and(|path| owner_is_error_carrier(&path))
}

#[cfg(test)]
mod error_carrier_owner_tests {
    use super::owner_is_error_carrier;

    #[test]
    fn production_pyerror_is_the_carrier_handle() {
        assert!(owner_is_error_carrier("pyre_interpreter::error::PyError"));
        assert!(owner_is_error_carrier("error::PyError"));
        assert!(!owner_is_error_carrier("fixture::PyError"));
        assert!(!owner_is_error_carrier("PyError"));
        assert!(!owner_is_error_carrier("error::PyErrorObject"));
    }
}

/// True for the two REFERENCE items-base accessors — the ones whose block
/// lays `Ptr` items after its length header.
///
/// Split out of [`graph_is_items_block_base_accessor`] rather than spelled
/// twice, because brick 1 (the accessor-body collapse) and brick 3 (the
/// element `*base.add(i)`) must recognise the same accessor or the pointer
/// means different things at the two ends: brick 1 rewrites the accessor to
/// return the block HEADER, and only brick 3's `base_size`-bearing array descr
/// adds the item offset back. An accessor collapsed by the first and declined
/// by the second leaves a residual `.add` striding from the LENGTH WORD — a
/// silent one-element mis-index, not a missed optimisation. One list, two
/// call sites.
///
/// Matched on the module-qualified path so a leaf collision in another module
/// cannot widen the gate, and crate-prefix-independent so the same accessor
/// matches whether reached from `pyre_object`, `pyre_interpreter`, `jit_artifact`'s
/// monomorphized copy — or a non-pyre host crate that lays its block out this
/// way. The prefix carries no information the suffix does not: what makes the
/// collapse sound is the accessor's CONTRACT (return the interior pointer for
/// descr-based consumption), which the module-qualified name states and the
/// crate name does not.
///
/// Compared with [`path_ends_with_segments`] and not with `str::ends_with`. On
/// a `::`-joined path `ends_with` is a SUBSTRING test, not a path test: it
/// accepts `some_host::my_object_array::items_block_items_base`, because
/// `object_array::…` is a byte suffix of `my_object_array::…` while naming a
/// different module. A module that merely *ends in* `object_array` would then
/// have its accessor collapsed to the block header on the strength of its
/// spelling. The segment-aware comparator already existed in this file; these
/// gates were the ones not using it.
pub(in crate::front::mir) fn is_object_items_block_base_accessor(name: &str) -> bool {
    path_ends_with_segments(name, "object_array::items_block_items_base")
        || path_ends_with_segments(name, "object_array::items_block_items_ptr")
        || path_ends_with_segments(name, "tupleobject::tuple_items_base")
}

pub(in crate::front::mir) fn is_typed_items_block_base_accessor(name: &str) -> bool {
    path_ends_with_segments(name, "rlist::typed_items_block_items_base")
}

/// A call to an accessor whose body brick 1 collapses to its receiver: the
/// translated result is the block argument itself (`l.ll_items()` is
/// `l.items`).
pub(crate) fn items_block_accessor_returns_its_block(name: &str) -> bool {
    is_object_items_block_base_accessor(name) || is_typed_items_block_base_accessor(name)
}

/// Scalar storage adapters for PyPy's `GcArray(Signed|Float)` list items.
/// These spell the physical header offset locally because their empty Rust
/// arrays need a non-null zero-length-slice address; for every live element
/// access the block is non-null and the translated value is still `l.items`.
pub(in crate::front::mir) fn is_typed_array_base_adapter(name: &str) -> bool {
    path_ends_with_segments(name, "int_array::<Impl>::base")
        || path_ends_with_segments(name, "float_array::<Impl>::base")
}

/// `std::alloc::alloc` / `alloc_zeroed` and the `alloc::alloc` re-export
/// (`cutover.rs` `is_std_alloc_raw`). Charon may prefix a crate root;
/// the trailing triple is the HOST_ENV builtin.
pub(in crate::front::mir) fn is_std_alloc_raw_name_path(path: &str) -> bool {
    let segs: Vec<String> = path.split("::").map(str::to_string).collect();
    if crate::translator::rtyper::cutover::is_std_alloc_raw(&segs) {
        return true;
    }
    let n = segs.len();
    n >= 3 && crate::translator::rtyper::cutover::is_std_alloc_raw(&segs[n - 3..])
}

pub(in crate::front::mir) fn is_string_array_base_adapter(name: &str) -> bool {
    path_ends_with_segments(name, "bytes_array::<Impl>::base")
        || path_ends_with_segments(name, "unicode_array::<Impl>::base")
}

/// `BytesArray` / `UnicodeArray` methods share `items_block_items_base`
/// with object lists, but their items are `SomeString` (`BytesListStrategy`
/// / `AsciiListStrategy`, `externalvsinternal(..., gcref=True)`). Narrowing
/// that accessor to `[PyObject]` there unions `Instance(PyObject)` with
/// `String` at `ll_setitem_fast`. Brick 3 already recovers `[str]` for
/// those graphs (`string_items_elem_ptr_add`).
pub(in crate::front::mir) fn graph_is_string_items_owner(name: &str) -> bool {
    name.split("::")
        .any(|seg| matches!(path_segment_ident(seg), "bytes_array" | "unicode_array"))
}

/// True for the `ItemsBlock` / `TypedItemsBlock` items-base accessor bodies
/// whose `.add(*_ITEMS_OFFSET)` the front-end collapses to the
/// receiver (see [`Lowering::is_items_block_base_ptr_add`]).
///
/// The typed (scalar) accessor is here and NOT in
/// [`is_object_items_block_base_accessor`]: its block holds `u64` words, so a
/// `*base.add(i)` through it is not a reference element store and brick 3 must
/// not lower it as one. That separation is what keeps the shared-list
/// invariant above from pulling a scalar block into the `Ref`-typed array ops
/// — the element side is refused by [`is_object_ref_items_ptr`] as well, so the
/// two gates agree by construction rather than by coincidence.
/// The `is_string_array_base_adapter` arm is currently INERT through the sole
/// consumer [`Lowering::is_items_block_base_ptr_add`], which also requires a
/// `ptr::add` / `wrapping_add` in the same body: `BytesArray::base` /
/// `UnicodeArray::base` are `items_block_items_base(self.block)`, a call, and
/// carry no `.add` to collapse.  It is kept so the predicate answers the
/// question its name asks for the whole family, and it becomes live the
/// moment either body spells the offset itself — but do not read a passing
/// `offset_leaf` assertion over those two graphs as evidence that it fired.
pub(crate) fn graph_is_items_block_base_accessor(name: &str) -> bool {
    is_object_items_block_base_accessor(name)
        || is_typed_items_block_base_accessor(name)
        || is_typed_array_base_adapter(name)
        || is_string_array_base_adapter(name)
}

/// One path segment, with a raw-identifier prefix removed.  `r#struct` and
/// `struct` name the same module: rustc's canonical `DefPath` ident (what
/// Charon records, and therefore what a `name_path()` carries) drops the
/// `r#`, while a path spelled by `module_path!()` on the host side keeps it.
pub(in crate::front::mir) fn path_segment_ident(seg: &str) -> &str {
    seg.strip_prefix("r#").unwrap_or(seg)
}

/// Whole-path equality, segment by segment, ignoring raw-identifier
/// prefixes on either side.
pub(in crate::front::mir) fn path_eq_ignoring_raw(a: &str, b: &str) -> bool {
    let mut a = a.split("::");
    let mut b = b.split("::");
    loop {
        match (a.next(), b.next()) {
            (None, None) => return true,
            (Some(x), Some(y)) if path_segment_ident(x) == path_segment_ident(y) => {}
            _ => return false,
        }
    }
}

/// `key` is a proper `::`-boundary suffix of `path`, compared the same way.
pub(in crate::front::mir) fn path_has_suffix_ignoring_raw(path: &str, key: &str) -> bool {
    let mut path = path.rsplit("::");
    let mut key = key.rsplit("::");
    loop {
        let Some(k) = key.next() else {
            // Key exhausted at a segment boundary; require at least one
            // more segment so this stays a *proper* suffix (whole-path
            // equality is the caller's other arm).
            return path.next().is_some();
        };
        match path.next() {
            Some(p) if path_segment_ident(p) == path_segment_ident(k) => {}
            _ => return false,
        }
    }
}

/// `key` names the trailing `::` segments of `path` — as a PATH, not as a
/// substring. The drop-in for `path.ends_with(key)` wherever `key` is a
/// `::`-joined path rather than a bare leaf.
///
/// Both arms are needed. [`path_has_suffix_ignoring_raw`] deliberately demands
/// a *proper* suffix — at least one segment of `path` left over — so on its own
/// it would reject a `path` that is exactly `key`, which `ends_with` accepted.
/// Pairing it with [`path_eq_ignoring_raw`] leaves the substring collision as
/// the only input whose answer changes.
pub(in crate::front::mir) fn path_ends_with_segments(path: &str, key: &str) -> bool {
    path_eq_ignoring_raw(path, key) || path_has_suffix_ignoring_raw(path, key)
}

pub(in crate::front::mir) fn value_type_is_int_bank(ty: &ValueType) -> bool {
    matches!(ty, ValueType::Int | ValueType::Unsigned)
}

/// `rlib/longlong2float.py` `float2longlong` / `longlong2float`.
/// Trailing segments are exactly `longlong2float::{float2longlong,longlong2float}`
/// and the banks are f64↔i64; a look-alike module is not this pair.
pub(in crate::front::mir) fn host_longlong2float_llop(
    path: &str,
    src: Option<&ValueType>,
    dst: &ValueType,
) -> Option<bool> {
    let to_float = if path_ends_with_segments(path, "longlong2float::longlong2float") {
        true
    } else if path_ends_with_segments(path, "longlong2float::float2longlong") {
        false
    } else {
        return None;
    };
    let src_ok = match src {
        Some(ValueType::Int | ValueType::Unsigned) if to_float => true,
        Some(ValueType::Float) if !to_float => true,
        None => true,
        _ => false,
    };
    let dst_ok = if to_float {
        matches!(dst, ValueType::Float)
    } else {
        value_type_is_int_bank(dst)
    };
    (src_ok && dst_ok).then_some(to_float)
}

/// `lltype.cast_ptr_to_int` / `cast_int_to_ptr`. Trailing segments are
/// exactly `lltype::{cast_ptr_to_int,cast_int_to_ptr}` and the banks are
/// Ref↔Int; a bare leaf or a look-alike module stays a call.
pub(in crate::front::mir) fn host_lltype_cast_llop(
    path: &str,
    src: Option<&ValueType>,
    dst: &ValueType,
) -> Option<(&'static str, ValueType)> {
    if path_ends_with_segments(path, "lltype::cast_ptr_to_int") {
        let src_ok = matches!(src, Some(ValueType::Ref(_)) | None);
        return (src_ok && value_type_is_int_bank(dst))
            .then_some(("cast_ptr_to_int", ValueType::Int));
    }
    if path_ends_with_segments(path, "lltype::cast_int_to_ptr") {
        let src_ok = match src {
            Some(ty) => value_type_is_int_bank(ty),
            None => true,
        };
        return (src_ok && matches!(dst, ValueType::Ref(_)))
            .then_some(("cast_int_to_ptr", dst.clone()));
    }
    None
}

/// `majit_rlib::rthread::threadlocalref_get_int` /
/// `threadlocalref_store_int` / `majit_gc::threadlocal::threadlocalref_addr`
/// — the llop intrinsics `ThreadLocalField.getraw` / `setraw` and
/// `llop.threadlocalref_addr` (`lloperation.py`) lower to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThreadLocalRefLlop {
    Get,
    Store,
    Addr,
}

/// The full path, crate included, is `majit_rlib::rthread::threadlocalref_get_int`,
/// `majit_rlib::rthread::threadlocalref_store_int`, or
/// `majit_gc::threadlocal::threadlocalref_addr`; a look-alike in another
/// crate or module stays a call.
pub(crate) fn host_rthread_threadlocalref_llop(path: &str) -> Option<ThreadLocalRefLlop> {
    match path {
        "majit_rlib::rthread::threadlocalref_get_int" => Some(ThreadLocalRefLlop::Get),
        "majit_rlib::rthread::threadlocalref_store_int" => Some(ThreadLocalRefLlop::Store),
        "majit_gc::threadlocal::threadlocalref_addr" => Some(ThreadLocalRefLlop::Addr),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
