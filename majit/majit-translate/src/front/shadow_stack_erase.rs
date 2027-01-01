//! Take the shadow-stack root bracket out of a body before it is lowered.
//!
//! Upstream never puts a root bracket in a jitcode.  `gc_push_roots` /
//! `gc_pop_roots` are genop'd by `ShadowStackFrameworkGCTransformer`
//! (`memory/gctransform/shadowstack.py` `push_roots` / `pop_roots`), and that
//! transformer runs out of the C backend's database long after
//! `warmspot.py` `make_jitcodes` has read the graphs.  pyre spells the bracket
//! in interpreter source, so this pass removes it from what the codewriter
//! reads, the way the gctransformer's absence does upstream.  The native build
//! keeps executing the source bracket unchanged.
//!
//! The bracket is scalar-replaced: every slot a body publishes becomes one
//! synthetic MIR local.  A pin writes the slot local and answers the value it
//! was handed, a read-back answers the slot local, a `set` rewrites it, and the
//! opener, `base()`, `shadow_stack_len()`, the normalize calls and the close
//! all disappear.  The cached-slot family (`cache_root_stack_slot`,
//! `slot_from_cached`, `shadow_stack_slot`, `slot_top_ref`) is the same
//! machinery `gc_enter_roots_frame` runs after `make_jitcodes`: a reload of
//! the top slot answers the frame value the body already holds (the jitframe
//! gcmap roots it), and the cached-slot word read/cache is dead.  A caller of
//! a wrapper whose body erases to that reload sees the erased body — the
//! wrapper returns the frame it was given — so the pass looks through the
//! callee with this same analysis rather than naming the wrapper.
//! The flow-graph builder then carries each slot through the body's blocks
//! like any other local, so a merge or a loop needs nothing of its own.  The
//! references the slots held stay rooted by the jitcode's own root sets (the
//! jitframe gcmap, the blackhole's `registers_r`, the recorder).
//!
//! The rewrite needs every slot index to be a compile-time offset from the
//! depth the body was entered at, so it runs an abstract interpretation of the
//! stack depth first.  A callee is assumed to leave the depth where it found
//! it: a body whose own depth at `Return` is not zero is refused, so the only
//! functions that could break that assumption are the ones this pass never
//! rewrites.  A callee that *calls* such a function but still returns at
//! depth 0 (its own `RootScope` Close rewinds) is depth-neutral: it does not
//! read the caller's slots by index, and a collection inside it roots the
//! caller's replaced slots through the jitframe gcmap, the blackhole's
//! `registers_r`, and the recorder.  Observes at entry depth is a refusal
//! (every live slot is the caller's). Inside this body's Open it is
//! allowed for neutrality and for erasure (`eval_slice_index` pin then
//! `getindex_w`): the callee reads our pins, which become slot locals,
//! and it does not leave extra slots. A LeavesAbove or ParamSlots
//! callee is the same split for neutrality, but erasure still refuses
//! — after the rewrite nothing rewinds a leftover
//! (`_fix_graph_after_inlining`). A callee that *returns* the leftover
//! inside an owned guard (`body_returns_owned_scope`; the dest is the
//! nested `RootScope`, as `RootedItems::new` packages one, or a leftover
//! index packaged in dest whose Drop rewinds to that stored index) is the
//! nested-Open shape: the leftover is that dest, the caller drops it,
//! and ParamSlots methods of the dest read the nested bracket the
//! callee kept rather than this body's slot locals.
//!
//! A raw owned-root-guard is the same leftover packaged in an ADT field:
//! a free `majit_gc::shadow_stack::push` dest stored in a field of the
//! returned struct, whose Drop does `get` then `pop_to` of that field
//! (`shadowstack.py` `push_roots` / `pop_roots`). The pass scalar-replaces
//! that pair: the field is a GC-reference holding the pushed value (the
//! push argument before any `GcRef` wrap) and the jitcode root sets root
//! it, so the constructor and Drop are depth-neutral. Recognition is the
//! leaf calls and the index flow, not the type or function name. A call whose resolved path is the
//! same declaration `alias_extended_functions_to_origportal` shares with the
//! rewritten origportal takes that portal's effect: the portal body is
//! RootScope-balanced. Anything the interpretation cannot model refuses
//! the whole body, which then lowers exactly as it did before.
//!
//! Unwind edges are not followed: the flow-graph builder does not lower an
//! `on_unwind` cleanup chain either, and one chain is shared by calls made at
//! different depths.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{
    CallFunc, FunDecl, Local, Operand, Place, PlaceKind, ProjectionElem, RegularCall, Rvalue,
    Statement, StmtKind, SwitchTargets, TermKind, TyRef, TypeDeclKind, Unstructured,
    operand_json_place, splice_call_site,
};
use serde_json::{Value, json};

/// One shadow-stack operation, keyed by the callee's path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum Leaf {
    Open,
    Close,
    Base,
    Len,
    Pin,
    Publish,
    Normalize,
    NormalizeMoved,
    /// `roots_moved(base, published)`: compares the slots with the caller's
    /// slice. `false` once erased, provided `published` is the list the run
    /// at `base` was published from.
    RootsMoved,
    Get,
    Set,
    ReloadTop,
    /// `shadow_stack_copy_range`. A copy whose destination is the
    /// published slice is a no-op (the slice is already the live array).
    /// A copy into any other buffer is refused: dest would keep stale
    /// words (`framework.py` `pop_roots` reloads the livevars).
    /// `_into_vec` is the same leaf for the walk; erase still refuses a
    /// dest that is not the published slice.
    CopyRange,
    /// `RootedItems::new` / `Default`: a second Open, scalar-replaced.
    ItemsOpen,
    /// `RootedItems::push`.
    ItemsPush,
    /// `RootedItems::assert_owns_the_top`: a void debug check.
    ItemsNop,
    /// `pin_root_if_owned`: ownership test plus pin, the conditional root
    /// push of `framework.py` `push_roots`. Erased whole, like a pin the
    /// enclosing bracket's close discards.
    PinIfOwned,
    /// `RootedItems::len`: the modeled container length (`rlist.py` `ll_length`).
    ItemsLen,
    /// `RootedItems::is_empty`: `len == 0` (`RootedItems::is_empty`).
    ItemsIsEmpty,
    /// `RootedItems::get`: own-slot read, offset from the set's open depth.
    /// `take` with an exact pin count is a fixed object array of those
    /// slots (`rlist.py` `ll_newlist` / `jtransform.py` `do_fixed_newlist`).
    /// Dynamic length stays unmodeled.
    ItemsGet,
    /// `RootedItems` drop / `drop_in_place`.
    ItemsClose,
    /// `DictOperationGuard::new` and the arity constructors `new0`..`new3`:
    /// Open plus publish of the dict and the extra refs (slice or by-value).
    /// The constructor returns the bracket it opened
    /// (`harvest_scope_owning_identities`); one leaf so a caller that also
    /// has its own `with_roots!` (`w_module_dict_setitem_str_internal`) can
    /// erase. Upstream: `ShadowStackFrameworkGCTransformer.push_roots`.
    GuardNew,
    /// `DictOperationGuard::root(k)`: Get of the k-th slot this guard published.
    GuardRoot,
    /// Free `majit_gc::shadow_stack::push`. A dest that flows into a
    /// returned ADT field whose Drop does `get` then `pop_to` of that
    /// field is value-replaced (the field holds the GC word). Unpaired
    /// calls stay residual: they are not this body's slots.
    RawPush,
    /// Free `majit_gc::shadow_stack::get` of a paired owned-root-guard
    /// field. Dest is the GC word the field holds.
    RawGet,
    /// Free `majit_gc::shadow_stack::pop_to` / `try_pop_to`. Value-cell
    /// of a paired Drop is a nop; unpaired calls stay residual.
    RawPopTo,
    /// `slot_top_ref`: the argument is a slot handle; answer the held frame.
    SlotTop,
    /// `cache_root_stack_slot`: write the TLS slot into a Cell. Dead in jitcode.
    CacheSlot,
    /// `slot_from_cached` / `shadow_stack_slot`: the slot handle. Dead once
    /// a reload answers the frame the body already holds.
    ResolveSlot,
    /// `gc_current_object_address`: dest is a copy of the argument. A jitcode
    /// already roots the live word on the jitframe gcmap, so the query is
    /// `gc_restore_root` identity (`history.py` `getkind` of the GCREF).
    Identity,
    /// Callee body publishes a same-block array of argument projections
    /// and returns that start. Extra pins of the receiver are jitframe-live
    /// (`gct_direct_call` already roots the dict).
    PublishArgArray,
    /// Callee body `get`s `start` / `start + k` into argument fields
    /// (`pop_roots` of those livevars).
    ReloadArgSlots,
    /// Callee body `set`s `start` / `start + k` from argument fields.
    SetArgSlots,
    /// Touches the stack in a way this pass does not model.
    Unmodeled,
}

/// Leaves that do not publish pins a callee could index: the cached-slot
/// family, the top-slot reloads the erase answers from the held frame, and
/// the address identity. Every other classified leaf keeps the
/// leftover-callee gate (`_fix_graph_after_inlining`).
fn leaf_publishes_no_pins(leaf: Leaf) -> bool {
    matches!(
        leaf,
        Leaf::CacheSlot | Leaf::ResolveSlot | Leaf::SlotTop | Leaf::ReloadTop | Leaf::Identity
    )
}

/// Leaves that do not read or write a slot index. A refused bracket plan
/// still rewrites these: the jitframe gcmap already roots the live word
/// (`gc_restore_root` identity; `shadowstack.py` `push_roots` / `pop_roots`
/// never reach jitcode). ReloadTop restores a proven saved slot
/// (`shadowcolor.py` `postprocess_double_check`) and stays on the full
/// plan. Cached-slot handles stay on the full plan: rewriting them
/// independently would drop the handle while an unclassified use of it
/// remains.
fn leaf_is_depth_independent(leaf: Leaf) -> bool {
    matches!(leaf, Leaf::Identity)
}

/// Classify a `gc_roots` callee, and say whether it takes the guard as
/// its first argument. `None` for a callee outside that module.
/// `FrameAnchor` ops are identities (`frame_anchor::classify`); they do
/// not touch the stack and are not leaves here.
///
/// Charon names an inherent method `gc_roots::<Impl>::leaf`, so the type a
/// method belongs to is read off the call: the receiver's type for a method,
/// the destination's for the guard's constructor.
fn classify_call(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
) -> Option<(Leaf, bool)> {
    let fd = callee_fun_decl(call, llbc)?;
    let path = fd.item_meta.name_path_str();
    let segments: Vec<&str> = path.split("::").collect();
    let leaf = *segments.last()?;
    // Cached-slot family of `gc_enter_roots_frame`. Other `shadow_stack`
    // callees (walkers, jitframe stack) stay unclassified: this module
    // is not the RootScope bracket, and treating an unknown leaf as
    // Unmodeled would refuse a body that also reloads the frame.
    // A use of a slot handle in an unclassified call is reported with that
    // call's path, or looked through when the callee body erases.
    if segments.contains(&"shadow_stack") {
        let method = segments
            .iter()
            .any(|s| s.starts_with('<') || s.starts_with('{'));
        // Methods on a slot handle (`ShadowStackSlot::push`) and `push_jf`
        // stay unclassified: those are a different stack. Free-fn
        // `push` / `get` / `pop_to` fall through to
        // `classify_raw_shadow_stack_leaf`.
        if method {
            let kind = match leaf {
                "cache_root_stack_slot" => Leaf::CacheSlot,
                "slot_from_cached" | "shadow_stack_slot" => Leaf::ResolveSlot,
                "slot_top_ref" => Leaf::SlotTop,
                "top_ref" => Leaf::ReloadTop,
                _ => return None,
            };
            return Some((kind, true));
        }
        match leaf {
            "cache_root_stack_slot" => return Some((Leaf::CacheSlot, false)),
            "slot_from_cached" | "shadow_stack_slot" => {
                return Some((Leaf::ResolveSlot, false));
            }
            "slot_top_ref" => return Some((Leaf::SlotTop, false)),
            "top_ref" => return Some((Leaf::ReloadTop, false)),
            _ => {}
        }
    }
    // `majit_gc::gc_current_object_address`: the jitframe gcmap already
    // holds the live word, so a jitcode copies the argument. The
    // in-window twin keeps the range compare; only this identity query
    // is a restore.
    if leaf == "gc_current_object_address" && segments.contains(&"majit_gc") {
        return Some((Leaf::Identity, false));
    }
    // Last TypeDecl segment, not `tyref_class_root`: the class-root walk
    // builds the foreign generic-instantiation table and then scans it
    // (`unique_foreign_generic_struct_instantiation_suffix`). These
    // leaves only need the ADT's own name (`DictOperationGuard`,
    // `RootScope`, `RootedOnceRef`).
    let names_type = |ty: &TyRef, name: &str| tyref_adt_last_segment(ty, llbc) == Some(name);
    let receiver_ty = match call.args.first() {
        Some(Operand::Copy(p) | Operand::Move(p)) => Some(&p.ty),
        _ => None,
    };
    // `DictOperationGuard` lives in `dictmultiobject`, not `gc_roots`.
    // Charon names the slice constructor `dictmultiobject::<Impl>::new` and
    // the residual ABI `new0`..`new3`; the type is read off the destination
    // (and the receiver for `root`). Gate the dest/receiver type walk on
    // the leaf: `names_type` of every `Call` dest used to force the
    // class-root table on ordinary `new`.
    if dict_operation_guard_ctor_leaf(leaf)
        && (segments.contains(&"DictOperationGuard")
            || names_type(&call.dest.ty, "DictOperationGuard"))
    {
        return Some((Leaf::GuardNew, false));
    }
    if matches!(leaf, "root" | "drop" | "drop_in_place")
        && (segments.contains(&"DictOperationGuard")
            || receiver_ty.is_some_and(|ty| names_type(ty, "DictOperationGuard")))
    {
        match leaf {
            "root" => return Some((Leaf::GuardRoot, true)),
            "drop" | "drop_in_place" => return Some((Leaf::Close, true)),
            _ => {}
        }
    }
    if let Some(kind) = classify_raw_shadow_stack_leaf(fd) {
        return Some((kind, false));
    }
    if !segments.contains(&super::ROOT_SCOPE_MODULE) {
        return None;
    }
    let dest_items = is_rooted_items_ty(&call.dest.ty, llbc);
    let recv_items = receiver_ty.is_some_and(|ty| is_rooted_items_ty(ty, llbc));
    let is_method = segments.contains(&super::ROOT_SCOPE_TYPE)
        || segments.iter().any(|s| s.starts_with('<'))
        || dest_items
        || recv_items;
    if is_method {
        if leaf == "new" && names_type(&call.dest.ty, super::ROOT_SCOPE_TYPE) {
            return Some((Leaf::Open, false));
        }
        if dest_items && matches!(leaf, "new" | "default") {
            return Some((Leaf::ItemsOpen, false));
        }
        if names_type(&call.dest.ty, "RootedOnceRef")
            || receiver_ty.is_some_and(|ty| names_type(ty, "RootedOnceRef"))
        {
            // Process-global MiniMark slot, not the thread shadow stack.
            return None;
        }
        if recv_items {
            let kind = match leaf {
                "push" => Leaf::ItemsPush,
                "len" => Leaf::ItemsLen,
                "is_empty" => Leaf::ItemsIsEmpty,
                "assert_owns_the_top" => Leaf::ItemsNop,
                "get" | "take" => Leaf::ItemsGet,
                "drop" | "drop_in_place" => Leaf::ItemsClose,
                _ => Leaf::Unmodeled,
            };
            return Some((kind, true));
        }
        if !receiver_ty.is_some_and(|ty| names_type(ty, super::ROOT_SCOPE_TYPE)) {
            // `RootStack` and the walkers: the stack itself.
            return Some((Leaf::Unmodeled, false));
        }
        let kind = match leaf {
            "base" => Leaf::Base,
            "pin_root" => Leaf::Pin,
            "get" => Leaf::Get,
            "publish" | "pin_roots" => Leaf::Publish,
            "normalize" => Leaf::Normalize,
            "normalize_moved" => Leaf::NormalizeMoved,
            "set" => Leaf::Set,
            "drop" | "drop_in_place" => Leaf::Close,
            _ => Leaf::Unmodeled,
        };
        return Some((kind, true));
    }
    let kind = match leaf {
        "push_roots" => Leaf::Open,
        "root_scope_close" | "root_scope_close_word" => {
            return Some((Leaf::Close, true));
        }
        "pin_root" => Leaf::Pin,
        "pin_root_if_owned" => Leaf::PinIfOwned,
        "pin_roots" | "publish_roots" => Leaf::Publish,
        "normalize_roots" => Leaf::Normalize,
        "normalize_roots_moved" => Leaf::NormalizeMoved,
        "roots_moved" => Leaf::RootsMoved,
        "shadow_stack_len" => Leaf::Len,
        "shadow_stack_get" => Leaf::Get,
        "shadow_stack_set" => Leaf::Set,
        "reload_top_root" | "reload_top_root_at" => Leaf::ReloadTop,
        "shadow_stack_copy_range" | "shadow_stack_copy_range_into_vec" => Leaf::CopyRange,
        "mark_prebuilt_roots_dirty"
        | "prebuilt_roots_dirty"
        | "clear_prebuilt_roots_dirty"
        | "increase_root_stack_depth"
        | "root_stack_depth" => return None,
        // Everything else in the module reads or rewrites the stack itself.
        _ => Leaf::Unmodeled,
    };
    Some((kind, false))
}

/// Free `majit_gc::shadow_stack::{push,get,pop_to,try_pop_to}`. Methods
/// (`ShadowStackSlot::push`, `OwnerRootGuard::get`) carry an `Impl`
/// segment; `gc_roots` wrappers (`shadow_stack_get`) live in that module
/// and keep the modeled spelling.
fn classify_raw_shadow_stack_leaf(fd: &FunDecl) -> Option<Leaf> {
    if fd.item_meta.name.iter().any(|s| s.is_impl()) {
        return None;
    }
    let path = fd.item_meta.name_path_str();
    let mut segs = path.rsplit("::");
    let leaf = segs.next()?;
    let parent = segs.next()?;
    if parent != "shadow_stack" {
        return None;
    }
    if path.split("::").any(|s| s == super::ROOT_SCOPE_MODULE) {
        return None;
    }
    match leaf {
        "push" => Some(Leaf::RawPush),
        "get" => Some(Leaf::RawGet),
        "pop_to" | "try_pop_to" => Some(Leaf::RawPopTo),
        _ => None,
    }
}

fn is_raw_stack_leaf(leaf: Leaf) -> bool {
    matches!(leaf, Leaf::RawPush | Leaf::RawGet | Leaf::RawPopTo)
}

/// ADT def_id of `ty`, peeling `Ref` / `RawPtr`. Used to match a Drop
/// receiver (`&mut T` / `*mut T`) to the constructor's returned `T`.
fn tyref_adt_def_id_peeled(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    if let Some(id) = super::output_adt_def_id_free(ty, llbc) {
        return Some(id);
    }
    let node = super::tyref_node(ty, llbc)?;
    let node = super::strip_ty_wrappers(node, llbc)?;
    if let Some(id) = super::adt_node_def_id(node) {
        return Some(id);
    }
    let inner = node.as_object()?.get("RawPtr")?.as_array()?.first()?;
    let inner = super::strip_ty_wrappers(inner, llbc)?;
    super::adt_node_def_id(inner)
}

/// Locals that `Use`-copy a seed, closed under forward-reachable assigns.
fn close_use_copies(body: &Unstructured, llbc: &Llbc, seeds: &mut HashSet<usize>) {
    let forward = super::forward_reachable_mask(llbc, body);
    let mut changed = true;
    while changed {
        changed = false;
        for (bb, block) in body.body().iter().enumerate() {
            if !forward.get(bb).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &block.statements {
                if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                    continue;
                }
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_local(place) else {
                    continue;
                };
                if seeds.contains(&dest) {
                    continue;
                }
                let from = match rvalue {
                    Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => {
                        place_local(src).filter(|l| seeds.contains(l))
                    }
                    _ => None,
                };
                if from.is_some() {
                    seeds.insert(dest);
                    changed = true;
                }
            }
        }
    }
}

fn local_flows_to_return(body: &Unstructured, llbc: &Llbc, local: usize) -> bool {
    if local == 0 {
        return true;
    }
    let mut copies = HashSet::from([local]);
    close_use_copies(body, llbc, &mut copies);
    copies.contains(&0)
}

/// Unique `RawPush` dest stored in field `F` of an ADT that reaches local 0.
/// `None` when the body has a second push, a pop, or no such field.
fn body_ctor_raw_field(body: &Unstructured, llbc: &Llbc) -> Option<(u64, u64, usize)> {
    let forward = super::forward_reachable_mask(llbc, body);
    let mut push_dest: Option<usize> = None;
    for (bb, block) in body.body().iter().enumerate() {
        if !forward.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        match classify_call(call, llbc) {
            Some((Leaf::RawPush, _)) => {
                let dest = place_local(&call.dest)?;
                if push_dest.replace(dest).is_some() {
                    return None;
                }
            }
            Some((Leaf::RawPopTo, _)) => return None,
            _ => {}
        }
    }
    let dest = push_dest?;
    let adt = body
        .locals
        .locals
        .first()
        .and_then(|l| tyref_adt_def_id_peeled(&l.ty, llbc))?;
    let mut copies = HashSet::from([dest]);
    close_use_copies(body, llbc, &mut copies);
    let mut found_field: Option<u64> = None;
    for (bb, block) in body.body().iter().enumerate() {
        if !forward.get(bb).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            match rvalue {
                Rvalue::Aggregate(_, operands) => {
                    let Some(agg_local) = place_local(place) else {
                        continue;
                    };
                    if !local_flows_to_return(body, llbc, agg_local) {
                        continue;
                    }
                    for (i, op) in operands.iter().enumerate() {
                        if operand_local(op).is_some_and(|l| copies.contains(&l)) {
                            if found_field.is_some_and(|f| f != i as u64) {
                                return None;
                            }
                            found_field = Some(i as u64);
                        }
                    }
                }
                Rvalue::Use(op, _) => {
                    let Some((base, field)) = tuple_field_of_local(place) else {
                        continue;
                    };
                    if !local_flows_to_return(body, llbc, base) {
                        continue;
                    }
                    if !operand_local(op).is_some_and(|l| copies.contains(&l)) {
                        continue;
                    }
                    if found_field.is_some_and(|f| f != field) {
                        return None;
                    }
                    found_field = Some(field);
                }
                _ => {}
            }
        }
    }
    let field = found_field?;
    Some((adt, field, dest))
}

fn operand_index_field(op: &Operand, aliases: &HashSet<usize>) -> Option<u64> {
    match op {
        Operand::Copy(p) | Operand::Move(p) => {
            let (base, field) = tuple_field_of_local(p)?;
            aliases.contains(&base).then_some(field)
        }
        Operand::Const(_) => None,
    }
}

/// Drop of an ADT: `get` and `pop_to` of the same field of the receiver.
fn body_drop_raw_field(body: &Unstructured, llbc: &Llbc) -> Option<(u64, u64)> {
    if body.locals.arg_count < 1 {
        return None;
    }
    let receiver = 1usize;
    let adt = body
        .locals
        .locals
        .get(receiver)
        .and_then(|l| tyref_adt_def_id_peeled(&l.ty, llbc))?;
    let forward = super::forward_reachable_mask(llbc, body);
    let mut aliases = HashSet::from([receiver]);
    close_use_copies(body, llbc, &mut aliases);
    for (bb, block) in body.body().iter().enumerate() {
        if !forward.get(bb).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Some(dest) = place_local(place) else {
                continue;
            };
            match rvalue {
                Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                    if place_local(src)
                        .or_else(|| deref_of_local(src))
                        .is_some_and(|l| aliases.contains(&l))
                    {
                        aliases.insert(dest);
                    }
                }
                _ => {}
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && matches!(classify_call(call, llbc), Some((Leaf::RawPush, _)))
        {
            return None;
        }
    }
    let mut field_origin: HashMap<usize, u64> = HashMap::new();
    let mut changed = true;
    while changed {
        changed = false;
        for (bb, block) in body.body().iter().enumerate() {
            if !forward.get(bb).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &block.statements {
                if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                    continue;
                }
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_local(place) else {
                    continue;
                };
                if field_origin.contains_key(&dest) {
                    continue;
                }
                let Rvalue::Use(op, _) = rvalue else {
                    continue;
                };
                let field = operand_index_field(op, &aliases)
                    .or_else(|| operand_local(op).and_then(|l| field_origin.get(&l).copied()));
                if let Some(field) = field {
                    field_origin.insert(dest, field);
                    changed = true;
                }
            }
        }
    }
    let mut get_fields = HashSet::new();
    let mut pop_fields = HashSet::new();
    for (bb, block) in body.body().iter().enumerate() {
        if !forward.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let Some(op) = call.args.first() else {
            continue;
        };
        let field = operand_index_field(op, &aliases)
            .or_else(|| operand_local(op).and_then(|l| field_origin.get(&l).copied()));
        let Some(field) = field else {
            continue;
        };
        match classify_call(call, llbc) {
            Some((Leaf::RawGet, _)) => {
                get_fields.insert(field);
            }
            Some((Leaf::RawPopTo, _)) => {
                pop_fields.insert(field);
            }
            _ => {}
        }
    }
    let mut shared = get_fields.intersection(&pop_fields);
    let field = *shared.next()?;
    if shared.next().is_some() {
        return None;
    }
    Some((adt, field))
}

fn llbc_has_paired_drop(llbc: &Llbc, adt: u64, field: u64) -> bool {
    llbc.iter_fun_decls().any(|fd| {
        if !fd.has_unstructured_body() {
            return false;
        }
        let Some(recv) = fd.signature.inputs.first() else {
            return false;
        };
        if tyref_adt_def_id_peeled(recv, llbc) != Some(adt) {
            return false;
        }
        let Some(body) = fd.unstructured_shared() else {
            return false;
        };
        body_drop_raw_field(&body, llbc) == Some((adt, field))
    })
}

/// Unstructured body (or one hop through a `Call`) does `get` then
/// `pop_to` of one receiver field. Recognition is the leaf calls and
/// the index flow, not the type or function name.
///
/// Drop glue is typically a single `Call` of `Drop::drop`; the
/// destructor itself holds the pair. Walks this `FunDecl` only.
pub(in crate::front::mir) fn fun_is_paired_raw_owned_root_guard_drop(
    fd: &FunDecl,
    llbc: &Llbc,
) -> bool {
    let Some(body) = fd.unstructured_shared() else {
        return false;
    };
    body_or_callee_drop_raw_field(&body, llbc)
}

fn body_or_callee_drop_raw_field(body: &Unstructured, llbc: &Llbc) -> bool {
    if body_drop_raw_field(body, llbc).is_some() {
        return true;
    }
    let forward = super::forward_reachable_mask(llbc, body);
    for (bb, block) in body.body().iter().enumerate() {
        if !forward.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let Some(callee) = callee_fun_decl(call, llbc) else {
            continue;
        };
        let Some(callee_body) = callee.unstructured_shared() else {
            continue;
        };
        if body_drop_raw_field(&callee_body, llbc).is_some() {
            return true;
        }
    }
    false
}

fn llbc_has_paired_ctor(llbc: &Llbc, adt: u64, field: u64) -> bool {
    llbc.iter_fun_decls().any(|fd| {
        if !fd.has_unstructured_body() {
            return false;
        }
        if tyref_adt_def_id_peeled(&fd.signature.output, llbc) != Some(adt) {
            return false;
        }
        let Some(body) = fd.unstructured_shared() else {
            return false;
        };
        body_ctor_raw_field(&body, llbc).is_some_and(|(a, f, _)| a == adt && f == field)
    })
}

/// One-level pointer onto an ADT, or `llmemory.GCREF`. The `GcRef`
/// integer newtype is not this: harvest peels it to the index word.
fn tyref_is_gc_word(ty: &TyRef, llbc: &Llbc) -> bool {
    if super::tyref_is_gcref_spelling(ty, llbc) {
        return true;
    }
    if tyref_is_gcref_wrapper(ty, llbc) {
        return false;
    }
    let Some(node) = super::tyref_node(ty, llbc) else {
        return false;
    };
    let Some(node) = super::strip_ty_wrappers(node, llbc) else {
        return false;
    };
    let pointee = node
        .get("RawPtr")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .or_else(|| {
            node.get("Ref")
                .and_then(Value::as_array)
                .and_then(|a| a.get(1))
        });
    let Some(pointee) = pointee.and_then(|p| super::strip_ty_wrappers(p, llbc)) else {
        return false;
    };
    super::adt_node_def_id(pointee).is_some()
}

/// `majit_ir::GcRef`: transparent usize newtype around pointer bits.
fn tyref_is_gcref_wrapper(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(id) = tyref_adt_def_id_peeled(ty, llbc) else {
        return false;
    };
    llbc.type_by_id(id)
        .is_some_and(|td| majit_ir::descr::class_root_leaf(td.item_meta.name_path_str()) == "GcRef")
}

fn tyref_is_gc_word_cached(ty: &TyRef, llbc: &Llbc, cache: &std::cell::RefCell<Vec<u8>>) -> bool {
    const CACHE_LIMIT: u64 = 4_194_304;
    if let TyRef::Dedup { id } = ty
        && *id < CACHE_LIMIT
    {
        let idx = *id as usize;
        if let Some(&state) = cache.borrow().get(idx)
            && state != 0
        {
            return state == 2;
        }
        let val = tyref_is_gc_word(ty, llbc);
        let mut c = cache.borrow_mut();
        if idx >= c.len() {
            c.resize(idx + 1, 0);
        }
        c[idx] = if val { 2 } else { 1 };
        return val;
    }
    tyref_is_gc_word(ty, llbc)
}

fn struct_field_ty(llbc: &Llbc, adt: u64, field: u64) -> Option<&TyRef> {
    let td = llbc.type_by_id(adt)?;
    match &td.kind {
        TypeDeclKind::Struct(fields) => fields.get(field as usize).map(|f| &f.ty),
        _ => None,
    }
}

fn json_to_tyref(value: &Value) -> TyRef {
    if let Some(id) = value.get("Deduplicated").and_then(Value::as_u64) {
        return TyRef::Dedup { id };
    }
    serde_json::from_value(value.clone()).unwrap_or(TyRef::Other(value.clone().into()))
}

/// `*mut GCREFOpaque`: the Ref-kind GCREF word when the wrap chain is
/// not visible. The pointee is the Opaque decl, never the `GCREF` alias.
fn gcref_opaque_ptr_ty(llbc: &Llbc) -> Option<TyRef> {
    let td = llbc.iter_type_decls().find(|td| {
        matches!(td.kind, TypeDeclKind::Opaque)
            && crate::annotator::bookkeeper::is_gcref_type_spelling(td.item_meta.name_path_str())
    })?;
    let adt = json!({
        "Adt": {
            "id": td.def_id,
            "builtin": null,
            "generics": {
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    Some(TyRef::Other(json!({ "RawPtr": [adt, "Mut"] }).into()))
}

fn unique_raw_push_arg_local(body: &Unstructured, llbc: &Llbc) -> Option<usize> {
    let forward = super::forward_reachable_mask(llbc, body);
    let mut arg = None;
    for (bb, block) in body.body().iter().enumerate() {
        if !forward.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        if !matches!(classify_call(call, llbc), Some((Leaf::RawPush, _))) {
            continue;
        }
        let local = operand_local(call.args.first()?)?;
        if arg.replace(local).is_some() {
            return None;
        }
    }
    arg
}

fn wrap_src_local(body: &Unstructured, llbc: &Llbc, dest: usize) -> Option<usize> {
    let mut found = None;
    for block in body.body() {
        for stmt in &block.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            if place_local(place) != Some(dest) {
                continue;
            }
            let src = match rvalue {
                Rvalue::Use(op, _) | Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) => {
                    operand_local(op)
                }
                Rvalue::Aggregate(_, operands) if operands.len() == 1 => {
                    let dest_ty = &body.locals.locals.get(dest)?.ty;
                    tyref_is_gcref_wrapper(dest_ty, llbc)
                        .then(|| operand_local(&operands[0]))
                        .flatten()
                }
                _ => None,
            };
            if found.is_some() {
                return None;
            }
            found = src;
        }
    }
    found
}

fn wrap_chain_gc_source(body: &Unstructured, llbc: &Llbc, start: usize) -> Option<(usize, TyRef)> {
    let mut cur = start;
    let mut seen = HashSet::new();
    for _ in 0..16 {
        if !seen.insert(cur) {
            break;
        }
        let ty = body.locals.locals.get(cur)?.ty.clone();
        if tyref_is_gc_word(&ty, llbc) {
            return Some((cur, ty));
        }
        cur = wrap_src_local(body, llbc, cur)?;
    }
    None
}

fn ctor_push_gc_ty(body: &Unstructured, llbc: &Llbc) -> Option<TyRef> {
    let arg = unique_raw_push_arg_local(body, llbc)?;
    if let Some((_, ty)) = wrap_chain_gc_source(body, llbc, arg) {
        return Some(ty);
    }
    let ty = body.locals.locals.get(arg)?.ty.clone();
    if tyref_is_gc_word(&ty, llbc) {
        return Some(ty);
    }
    gcref_opaque_ptr_ty(llbc)
}

fn paired_raw_owned_root_guard_fields(llbc: &Llbc) -> Vec<(u64, u64, TyRef)> {
    let mut has_raw_push = false;
    let mut has_raw_get = false;
    let mut has_raw_pop_to = false;
    let mut drop_candidates_by_adt: rustc_hash::FxHashMap<u64, Vec<&FunDecl>> =
        rustc_hash::FxHashMap::default();
    for fd in llbc.iter_fun_decls() {
        match classify_raw_shadow_stack_leaf(fd) {
            Some(Leaf::RawPush) => has_raw_push = true,
            Some(Leaf::RawGet) => has_raw_get = true,
            Some(Leaf::RawPopTo) => has_raw_pop_to = true,
            _ => {}
        }
        if !fd.has_unstructured_body() {
            continue;
        }
        let Some(recv) = fd.signature.inputs.first() else {
            continue;
        };
        let Some(adt) = tyref_adt_def_id_peeled(recv, llbc) else {
            continue;
        };
        if llbc.type_by_id(adt).is_some_and(
            |td| matches!(&td.kind, TypeDeclKind::Struct(fields) if !fields.is_empty()),
        ) {
            drop_candidates_by_adt.entry(adt).or_default().push(fd);
        }
    }
    if !has_raw_push || !has_raw_get || !has_raw_pop_to || drop_candidates_by_adt.is_empty() {
        return Vec::new();
    }
    let mut drop_checked: rustc_hash::FxHashMap<(u64, u64), bool> =
        rustc_hash::FxHashMap::default();
    let mut cand_drop_field: rustc_hash::FxHashMap<u64, Option<(u64, u64)>> =
        rustc_hash::FxHashMap::default();
    let mut out = Vec::new();
    for fd in llbc.iter_fun_decls() {
        if !fd.has_unstructured_body() {
            continue;
        }
        let Some(out_adt) = tyref_adt_def_id_peeled(&fd.signature.output, llbc) else {
            continue;
        };
        if !drop_candidates_by_adt.contains_key(&out_adt) {
            continue;
        }
        let Some(body) = fd.unstructured_transient() else {
            continue;
        };
        let Some((adt, field, _)) = body_ctor_raw_field(&body, llbc) else {
            continue;
        };
        if out.iter().any(|(a, f, _)| *a == adt && *f == field) {
            continue;
        }
        let has_paired_drop = *drop_checked.entry((adt, field)).or_insert_with(|| {
            drop_candidates_by_adt.get(&adt).is_some_and(|candidates| {
                candidates.iter().any(|cand| {
                    *cand_drop_field.entry(cand.def_id).or_insert_with(|| {
                        cand.unstructured_transient()
                            .and_then(|cand_body| body_drop_raw_field(&cand_body, llbc))
                    }) == Some((adt, field))
                })
            })
        });
        if !has_paired_drop {
            continue;
        }
        let Some(gc_ty) = ctor_push_gc_ty(&body, llbc) else {
            continue;
        };
        out.push((adt, field, gc_ty));
    }
    out
}

/// Retype each paired raw owned-root-guard field to the pushed GC word
/// before intern harvest, so the STRUCT field kind the codewriter reads
/// is Ref.
pub(crate) fn retype_paired_raw_owned_root_guard_fields(llbc: &mut Llbc) {
    let pairs = paired_raw_owned_root_guard_fields(llbc);
    if pairs.is_empty() {
        return;
    }
    for td in llbc.type_decls_mut() {
        for (adt, field, gc_ty) in &pairs {
            if td.def_id != *adt {
                continue;
            }
            let TypeDeclKind::Struct(fields) = &mut td.kind else {
                continue;
            };
            if let Some(f) = fields.get_mut(*field as usize) {
                f.ty = gc_ty.clone();
            }
        }
    }
}

fn paired_field_gc_ty(llbc: &Llbc, adt: u64, field: u64) -> Option<TyRef> {
    if let Some(ty) = struct_field_ty(llbc, adt, field).filter(|ty| tyref_is_gc_word(ty, llbc)) {
        return Some(ty.clone());
    }
    paired_raw_owned_root_guard_fields(llbc)
        .into_iter()
        .find(|(a, f, _)| *a == adt && *f == field)
        .map(|(_, _, ty)| ty)
}

fn place_json_is_field(place: &Value) -> Option<(&Value, u64)> {
    let arr = place.get("kind")?.get("Projection")?.as_array()?;
    let field = arr.get(1)?.get("Field")?.as_array()?.get(1)?.as_u64()?;
    Some((arr.first()?, field))
}

fn place_paired_gc_ty_json(place: &Value, llbc: &Llbc) -> Option<Value> {
    let (inner, field) = place_json_is_field(place)?;
    let adt = ty_json_adt_id(inner.get("ty")?, llbc)?;
    let field_ty = struct_field_ty(llbc, adt, field)?;
    tyref_is_gc_word(field_ty, llbc).then(|| super::tyref_as_json(field_ty))
}

fn rvalue_use_place(rvalue: &Value) -> Option<&Value> {
    operand_json_place(rvalue.get("Use")?.get(0)?)
}

fn place_json_local(place: &Value) -> Option<usize> {
    place
        .get("kind")?
        .get("Local")?
        .as_u64()
        .map(|n| n as usize)
}

fn json_ty_is_gc_word(ty: &Value, llbc: &Llbc) -> bool {
    tyref_is_gc_word(&json_to_tyref(ty), llbc)
}

fn json_ty_is_gc_word_cached(ty: &Value, llbc: &Llbc, cache: &std::cell::RefCell<Vec<u8>>) -> bool {
    if let Some(id) = ty.get("Deduplicated").and_then(Value::as_u64) {
        return tyref_is_gc_word_cached(&TyRef::Dedup { id }, llbc, cache);
    }
    tyref_is_gc_word_cached(&json_to_tyref(ty), llbc, cache)
}

/// ADT id of an Aggregate dest. The place's own `ty` is preferred; a
/// `Local(n)` whose place ty is intern-elided (`Deduplicated`) falls
/// back to the local's declared type.
fn dest_adt_id(
    dest: &Value,
    llbc: &Llbc,
    local_ty: impl Fn(usize) -> Option<TyRef>,
) -> Option<u64> {
    if let Some(id) = dest.get("ty").and_then(|ty| ty_json_adt_id(ty, llbc)) {
        return Some(id);
    }
    local_ty(place_json_local(dest)?).and_then(|ty| tyref_adt_def_id_peeled(&ty, llbc))
}

fn aggregate_field_mismatch_cached(
    assign: &Value,
    llbc: &Llbc,
    locals: &[majit_charon_reader::ullbc::Local],
    gc_word_cache: &std::cell::RefCell<Vec<u8>>,
) -> bool {
    let Some(operands) = assign
        .get(1)
        .and_then(|rv| rv.get("Aggregate"))
        .and_then(|agg| agg.get(1))
        .and_then(Value::as_array)
    else {
        return false;
    };
    let Some(adt) = assign
        .get(0)
        .and_then(|dest| dest_adt_id(dest, llbc, |n| locals.get(n).map(|l| l.ty.clone())))
    else {
        return false;
    };
    for (i, op) in operands.iter().enumerate() {
        let Some(field_ty) = struct_field_ty(llbc, adt, i as u64) else {
            continue;
        };
        if !tyref_is_gc_word_cached(field_ty, llbc, gc_word_cache) {
            continue;
        }
        let Some(op_ty) = operand_json_ty(op) else {
            continue;
        };
        if !json_ty_is_gc_word_cached(&op_ty, llbc, gc_word_cache) {
            return true;
        }
    }
    false
}

fn json_has_guard_retype_place(
    v: &Value,
    llbc: &Llbc,
    local_is_gc_word: &[bool],
    gc_word_cache: &std::cell::RefCell<Vec<u8>>,
) -> bool {
    match v {
        Value::Object(map) => {
            if let (Some(kind), Some(ty)) = (map.get("kind"), map.get("ty")) {
                if place_paired_gc_ty_json(v, llbc).is_some()
                    && !json_ty_is_gc_word_cached(ty, llbc, gc_word_cache)
                {
                    return true;
                }
                // Emit patches the dest place ty to the GC word while the local
                // declaration stays the index word. That mismatch is the body
                // retype signal; a place whose local is already a GC word is
                // not. A `GcRef.0` of a wrapper is rewritten only when that
                // local is already in the retype set (the Drop GET dest).
                if let Some(local) = place_json_local(v)
                    && json_ty_is_gc_word_cached(ty, llbc, gc_word_cache)
                    && local_is_gc_word.get(local).is_some_and(|&is_gc| !is_gc)
                {
                    return true;
                }
                // Never recurse into `ty` (types never contain `Place` nodes).
                return json_has_guard_retype_place(kind, llbc, local_is_gc_word, gc_word_cache);
            }
            for (k, nested) in map {
                if matches!(
                    k.as_str(),
                    "span"
                        | "ty"
                        | "generics"
                        | "Deduplicated"
                        | "Value"
                        | "data"
                        | "Constant"
                        | "Scalar"
                        | "Adt"
                        | "Array"
                        | "Slice"
                        | "FnDef"
                        | "FnPtr"
                        | "DynTrait"
                ) {
                    continue;
                }
                if json_has_guard_retype_place(nested, llbc, local_is_gc_word, gc_word_cache) {
                    return true;
                }
            }
            false
        }
        Value::Array(items) => items.iter().any(|nested| {
            json_has_guard_retype_place(nested, llbc, local_is_gc_word, gc_word_cache)
        }),
        _ => false,
    }
}

fn stmt_or_term_needs_guard_retype(
    v: &Value,
    llbc: &Llbc,
    locals: &[majit_charon_reader::ullbc::Local],
    local_is_gc_word: &[bool],
    gc_word_cache: &std::cell::RefCell<Vec<u8>>,
) -> bool {
    if let Value::String(_) = v {
        return false;
    }
    let Value::Object(map) = v else {
        return false;
    };
    if let Some((key, _)) = map.iter().next()
        && map.len() == 1
        && matches!(
            key.as_str(),
            "StorageLive"
                | "StorageDead"
                | "Borrowck"
                | "Nop"
                | "Goto"
                | "Return"
                | "UnwindResume"
                | "UnwindTerminate"
                | "Abort"
        )
    {
        return false;
    }
    if let Some(assign) = map.get("Assign")
        && aggregate_field_mismatch_cached(assign, llbc, locals, gc_word_cache)
    {
        return true;
    }
    json_has_guard_retype_place(v, llbc, local_is_gc_word, gc_word_cache)
}

fn body_needs_guard_retype_cached(
    body: &Unstructured,
    llbc: &Llbc,
    gc_word_cache: &std::cell::RefCell<Vec<u8>>,
) -> bool {
    let locals = body.locals.locals.as_slice();
    let local_is_gc_word: Vec<bool> = locals
        .iter()
        .map(|l| tyref_is_gc_word_cached(&l.ty, llbc, gc_word_cache))
        .collect();
    for block in body.body() {
        if stmt_or_term_needs_guard_retype(
            block.terminator.kind_value(),
            llbc,
            locals,
            &local_is_gc_word,
            gc_word_cache,
        ) {
            return true;
        }
        for stmt in &block.statements {
            if stmt_or_term_needs_guard_retype(
                stmt.kind_value(),
                llbc,
                locals,
                &local_is_gc_word,
                gc_word_cache,
            ) {
                return true;
            }
        }
    }
    false
}

fn note_assign_retype(
    kind: &Value,
    llbc: &Llbc,
    local_ty: impl Fn(usize) -> Option<TyRef>,
    map: &mut HashMap<usize, Value>,
) -> bool {
    let Some(assign) = kind.get("Assign") else {
        return false;
    };
    let Some(dest) = assign.get(0) else {
        return false;
    };
    let Some(rvalue) = assign.get(1) else {
        return false;
    };
    let mut grew = false;
    if let Some(gc_ty) = place_paired_gc_ty_json(dest, llbc)
        && let Some(src) = rvalue_use_place(rvalue).and_then(place_json_local)
    {
        grew |= map.insert(src, gc_ty).is_none();
    }
    if let Some(dest_l) = place_json_local(dest) {
        if let Some(ty) = dest.get("ty")
            && json_ty_is_gc_word(ty, llbc)
            && local_ty(dest_l).is_none_or(|declared| !tyref_is_gc_word(&declared, llbc))
        {
            grew |= map.insert(dest_l, ty.clone()).is_none();
        }
        if let Some(src_place) = rvalue_use_place(rvalue) {
            if let Some(gc_ty) = place_paired_gc_ty_json(src_place, llbc) {
                grew |= map.insert(dest_l, gc_ty).is_none();
            }
            if let Some(src_l) = place_json_local(src_place)
                && let Some(ty) = map.get(&src_l).cloned()
            {
                grew |= map.insert(dest_l, ty).is_none();
            }
        }
        if let Some(operands) = rvalue
            .get("Aggregate")
            .and_then(|agg| agg.get(1))
            .and_then(Value::as_array)
            && let Some(adt) = dest_adt_id(dest, llbc, &local_ty)
        {
            for (i, op) in operands.iter().enumerate() {
                let Some(field_ty) = struct_field_ty(llbc, adt, i as u64) else {
                    continue;
                };
                if !tyref_is_gc_word(field_ty, llbc) {
                    continue;
                }
                let Some(src) = operand_json_place(op).and_then(place_json_local) else {
                    continue;
                };
                grew |= map.insert(src, super::tyref_as_json(field_ty)).is_none();
            }
        }
    }
    grew
}

fn collect_retype_locals(body: &Unstructured, llbc: &Llbc) -> HashMap<usize, Value> {
    let mut map = HashMap::new();
    let locals = body.locals.locals.as_slice();
    let mut changed = true;
    while changed {
        changed = false;
        for block in body.body() {
            for stmt in &block.statements {
                if note_assign_retype(
                    stmt.kind_value(),
                    llbc,
                    |n| locals.get(n).map(|loc| loc.ty.clone()),
                    &mut map,
                ) {
                    changed = true;
                }
            }
        }
    }
    map
}

fn rewrite_places_in_value(
    v: &mut Value,
    retype: &HashMap<usize, Value>,
    unwrap: &HashSet<usize>,
    llbc: &Llbc,
) {
    match v {
        Value::Object(map) => {
            let is_place = map.contains_key("kind") && map.contains_key("ty");
            if is_place {
                let field0 = map
                    .get("kind")
                    .and_then(|k| k.get("Projection"))
                    .and_then(Value::as_array)
                    .and_then(|arr| {
                        let field = arr.get(1)?.get("Field")?.as_array()?.get(1)?.as_u64()?;
                        (field == 0)
                            .then(|| arr.first()?.get("kind")?.get("Local")?.as_u64())
                            .flatten()
                    });
                if let Some(local) = field0.map(|n| n as usize)
                    && unwrap.contains(&local)
                    && let Some(ty) = retype.get(&local)
                {
                    map.insert("kind".into(), json!({ "Local": local }));
                    map.insert("ty".into(), ty.clone());
                    return;
                }
                if let Some(local) = map
                    .get("kind")
                    .and_then(|k| k.get("Local"))
                    .and_then(Value::as_u64)
                    && let Some(ty) = retype.get(&(local as usize))
                {
                    map.insert("ty".into(), ty.clone());
                }
            }
            for nested in map.values_mut() {
                rewrite_places_in_value(nested, retype, unwrap, llbc);
            }
            if is_place {
                let field_ty = map.get("kind").and_then(|kind| {
                    let arr = kind.get("Projection")?.as_array()?;
                    let field = arr.get(1)?.get("Field")?.as_array()?.get(1)?.as_u64()?;
                    let inner_ty = arr.first()?.get("ty")?;
                    let adt = ty_json_adt_id(inner_ty, llbc)?;
                    let field_ty = struct_field_ty(llbc, adt, field)?;
                    tyref_is_gc_word(field_ty, llbc).then(|| super::tyref_as_json(field_ty))
                });
                if let Some(ty) = field_ty {
                    map.insert("ty".into(), ty);
                }
            }
        }
        Value::Array(items) => {
            for nested in items {
                rewrite_places_in_value(nested, retype, unwrap, llbc);
            }
        }
        _ => {}
    }
}

fn retype_paired_guard_in_body_with_cache(
    body: &mut Unstructured,
    llbc: &Llbc,
    gc_word_cache: &std::cell::RefCell<Vec<u8>>,
) {
    if !body_needs_guard_retype_cached(body, llbc, gc_word_cache) {
        return;
    }
    let unwrap: HashSet<usize> = body
        .locals
        .locals
        .iter()
        .enumerate()
        .filter(|(_, loc)| tyref_is_gcref_wrapper(&loc.ty, llbc))
        .map(|(i, _)| i)
        .collect();
    let retype = collect_retype_locals(body, llbc);
    if retype.is_empty() {
        return;
    }
    let retype_keys: HashSet<usize> = retype.keys().copied().collect();
    let unwrap_cells: HashSet<usize> = unwrap.intersection(&retype_keys).copied().collect();
    for (i, loc) in body.locals.locals.iter_mut().enumerate() {
        if let Some(ty) = retype.get(&i) {
            loc.ty = json_to_tyref(ty);
        }
    }
    for block in body.body_mut() {
        for stmt in &mut block.statements {
            let mut kind = stmt.kind_value().clone();
            rewrite_places_in_value(&mut kind, &retype, &unwrap_cells, llbc);
            stmt.set_kind(kind);
        }
        let mut term = block.terminator.kind_value().clone();
        rewrite_places_in_value(&mut term, &retype, &unwrap_cells, llbc);
        block.set_terminator_kind(term);
    }
}

/// Locals (and Drop receiver field) that hold the rooted word after
/// value-replace. Empty when this body is not half of a paired raw guard.
struct RawValueErase {
    locals: HashSet<usize>,
    drop_field: Option<(usize, u64)>,
    gc_src: Option<usize>,
    gc_ty: Option<Value>,
}

impl RawValueErase {
    fn none() -> Self {
        Self {
            locals: HashSet::new(),
            drop_field: None,
            gc_src: None,
            gc_ty: None,
        }
    }

    fn is_empty(&self) -> bool {
        self.locals.is_empty() && self.drop_field.is_none()
    }

    fn is_local(&self, local: usize) -> bool {
        self.locals.contains(&local)
    }

    fn is_operand(&self, op: Option<&Operand>) -> bool {
        let Some(op) = op else {
            return false;
        };
        match op {
            Operand::Copy(p) | Operand::Move(p) => {
                if place_local(p).is_some_and(|l| self.locals.contains(&l)) {
                    return true;
                }
                tuple_field_of_local(p).is_some_and(|key| self.drop_field == Some(key))
            }
            Operand::Const(_) => false,
        }
    }
}

/// Whether a reachable block of `body` calls the raw `push`, `get` and
/// `pop_to` leaf.
fn raw_leaves_called(body: &Unstructured, llbc: &Llbc) -> (bool, bool, bool) {
    let forward = super::forward_reachable_mask(llbc, body);
    let (mut push, mut get, mut pop_to) = (false, false, false);
    for (bb, block) in body.body().iter().enumerate() {
        if !forward.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        match classify_call(call, llbc) {
            Some((Leaf::RawPush, _)) => push = true,
            Some((Leaf::RawGet, _)) => get = true,
            Some((Leaf::RawPopTo, _)) => pop_to = true,
            _ => {}
        }
    }
    (push, get, pop_to)
}

fn raw_value_erase(body: &Unstructured, llbc: &Llbc) -> RawValueErase {
    // A ctor half calls `push` and no `pop_to`; a Drop half calls `get` and
    // `pop_to` and no `push`.
    let (push, get, pop_to) = raw_leaves_called(body, llbc);
    if push
        && !pop_to
        && let Some((adt, field, dest)) = body_ctor_raw_field(body, llbc)
        && llbc_has_paired_drop(llbc, adt, field)
    {
        let mut locals = HashSet::from([dest]);
        close_use_copies(body, llbc, &mut locals);
        let gc_ty = ctor_push_gc_ty(body, llbc);
        let gc_src = unique_raw_push_arg_local(body, llbc)
            .and_then(|arg| wrap_chain_gc_source(body, llbc, arg).map(|(l, _)| l));
        return RawValueErase {
            locals,
            drop_field: None,
            gc_src,
            gc_ty: gc_ty.as_ref().map(super::tyref_as_json),
        };
    }
    if !push
        && get
        && pop_to
        && let Some((adt, field)) = body_drop_raw_field(body, llbc)
        && llbc_has_paired_ctor(llbc, adt, field)
    {
        let mut aliases = HashSet::from([1usize]);
        close_use_copies(body, llbc, &mut aliases);
        let mut locals = HashSet::new();
        let forward = super::forward_reachable_mask(llbc, body);
        for (bb, block) in body.body().iter().enumerate() {
            if !forward.get(bb).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &block.statements {
                if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                    continue;
                }
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_local(place) else {
                    continue;
                };
                match rvalue {
                    Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                        if place_local(src)
                            .or_else(|| deref_of_local(src))
                            .is_some_and(|l| aliases.contains(&l))
                        {
                            aliases.insert(dest);
                        }
                    }
                    Rvalue::Use(op, _) => {
                        if operand_index_field(op, &aliases) == Some(field) {
                            locals.insert(dest);
                        }
                    }
                    _ => {}
                }
            }
            if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
                && matches!(classify_call(call, llbc), Some((Leaf::RawGet, _)))
                && let Some(dest) = place_local(&call.dest)
            {
                locals.insert(dest);
            }
        }
        close_use_copies(body, llbc, &mut locals);
        return RawValueErase {
            locals,
            drop_field: Some((1, field)),
            gc_src: None,
            gc_ty: paired_field_gc_ty(llbc, adt, field).map(|ty| super::tyref_as_json(&ty)),
        };
    }
    RawValueErase::none()
}

/// Slice constructor `new` and the residual-ABI `new0`..`new3`.
fn dict_operation_guard_ctor_leaf(leaf: &str) -> bool {
    matches!(leaf, "new" | "new0" | "new1" | "new2" | "new3")
}

/// Extra pins besides `obj` for `new0`..`new3`. The slice constructor
/// `new` is not an arity form.
fn dict_operation_guard_arity_extra(leaf: &str) -> Option<usize> {
    match leaf {
        "new0" => Some(0),
        "new1" => Some(1),
        "new2" => Some(2),
        "new3" => Some(3),
        _ => None,
    }
}

fn dict_guard_arity_extra_of(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
) -> Option<usize> {
    let fd = callee_fun_decl(call, llbc)?;
    let path = fd.item_meta.name_path_str();
    dict_operation_guard_arity_extra(path.rsplit("::").next()?)
}

/// `FrameAnchor` ops are identities (`frame_anchor::classify`); they do
/// not touch the shadow stack. A handler that also opens a `RootScope`
/// must still erase: treat these calls as depth-neutral and leave them
/// for the MIR identity rewrite.
fn call_is_anchor_identity(call: &majit_charon_reader::ullbc::CallPayload, llbc: &Llbc) -> bool {
    super::frame_anchor::classify(call, llbc).is_some()
}

/// Open depth named by a Guard, its Alias, or the depth word itself.
/// Second element is the Guard skew; an Index depth-word has skew 0.
fn special_open_guard(specials: &HashMap<usize, Special>, local: usize) -> Option<(usize, usize)> {
    match specials.get(&local) {
        Some(Special::Guard { depth, skew }) => Some((*depth, *skew)),
        Some(Special::Index { k, .. }) => Some((*k, 0)),
        Some(Special::Alias(g)) => match specials.get(g) {
            Some(Special::Guard { depth, skew }) => Some((*depth, *skew)),
            _ => None,
        },
        _ => None,
    }
}

/// Unique `RootedItems` ADT: TypeDecl path after stripping Ref / Dedup
/// wrappers. FunDecl path segments are not consulted. The last segment
/// `gc_rooted_items_type_path` used to read off `tyref_class_root` is
/// this TypeDecl name when the class-root has no instantiation suffix.
fn is_rooted_items_ty(ty: &TyRef, llbc: &Llbc) -> bool {
    if let Some(path) = tyref_adt_name_path(ty, llbc)
        && super::gc_rooted_items_type_path(path)
    {
        return true;
    }
    super::output_adt_def_id_free(ty, llbc)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|t| super::gc_rooted_items_type_path(&t.item_meta.name_path()))
}

/// Nominal ADT `ItemMeta::name_path` of `ty`, peeling Ref / Dedup /
/// HashConsed wrappers (`strip_ty_wrappers`) and one `RawPtr` level, the
/// same shapes `tyref_class_root_with` accepts. `output_adt_def_id_free`
/// does not peel `Ref`.
fn tyref_adt_name_path<'a>(ty: &TyRef, llbc: &'a Llbc) -> Option<&'a str> {
    let node = super::strip_ty_wrappers(super::tyref_node(ty, llbc)?, llbc)?;
    let node = match node.as_object().and_then(|obj| obj.get("RawPtr")) {
        Some(raw) => super::strip_ty_wrappers(raw.as_array()?.first()?, llbc)?,
        None => node,
    };
    super::adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| td.item_meta.name_path_str())
}

fn tyref_adt_last_segment<'a>(ty: &TyRef, llbc: &'a Llbc) -> Option<&'a str> {
    tyref_adt_name_path(ty, llbc).map(|path| path.rsplit("::").next().unwrap_or(path))
}

fn slice_of_special(special: Special) -> Option<usize> {
    match special {
        Special::SliceBase { slice_local }
        | Special::SliceIndex { slice_local, .. }
        | Special::SliceIndexPair { slice_local, .. }
        | Special::SliceRuntimeIndex { slice_local, .. }
        | Special::SliceRuntimeIndexPair { slice_local, .. } => Some(slice_local),
        _ => None,
    }
}

fn is_slice_special(special: Special) -> bool {
    slice_of_special(special).is_some()
}

/// Whether `base + x` of a published slice can use the add as a runtime
/// element index (`Get` of leftover-slice `k == 0`). A `const` operand, a
/// `PlaceKind::Global` (`FrameBox::new` `inputs + FRAME_BOX_DEBUG_INPUT`),
/// or a local this body assigned. A parameter / return place stays
/// `index-not-static`.
fn slice_addend_is_computed(op: &Operand, stmt_assigned: &HashMap<usize, usize>) -> bool {
    match op {
        Operand::Const(_) => true,
        Operand::Copy(place) | Operand::Move(place) => match place.kind {
            PlaceKind::Local(l) => stmt_assigned.get(&(l as usize)).copied().unwrap_or(0) >= 1,
            PlaceKind::Global { .. } => true,
            _ => false,
        },
    }
}

/// What a special local stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Special {
    /// A `RootScope` guard opened at this depth, with the join skew
    /// (`hi - lo`) recorded at Open. Compatible rebinds take the max skew.
    Guard { depth: usize, skew: usize },
    /// A borrow of a guard.
    Alias(usize),
    /// A slot index. `relative` is a `Leaf::Len` (or arithmetic on one):
    /// the offset tracks the analysed depth. Absolute indices are a
    /// guard base, a pin_roots dest, or arithmetic on those.
    /// `floor` is the walk `rel` at the Len that produced this index
    /// (0 when that Len ran aligned, and always 0 for absolute indices).
    /// A Get of a pre-join Len after a later disagreeing join is sound:
    /// the static `k` equals the runtime value on every arm.
    Index {
        k: usize,
        relative: bool,
        floor: usize,
    },
    /// A checked-add pair whose `.0` is this offset.
    IndexPair {
        k: usize,
        relative: bool,
        floor: usize,
    },
    /// `pin_roots` / `publish_roots` of an incoming `&[PyObjectRef]`
    /// parameter (or a copy / reborrow / unsize of one)
    /// (`pin_roots_incoming_slice`). The dest usize aliases that parameter:
    /// `get(base + k)` is `slice[k]`. A local `Vec` buffer is not a GC object
    /// (`gcarray_from_pyobject_vec_jit_abi`); those publishes are refused. Not
    /// a scalar slot: `Leaf::Len` and merge depth ignore it; Close does not
    /// rewind the slice.
    SliceBase { slice_local: usize },
    /// `base + k` of a [`Special::SliceBase`].
    SliceIndex { slice_local: usize, k: usize },
    /// Checked-add pair whose `.0` is a [`Special::SliceIndex`].
    SliceIndexPair { slice_local: usize, k: usize },
    /// `base + i` of a [`Special::SliceBase`] with a runtime index local.
    SliceRuntimeIndex { slice_local: usize, index: usize },
    /// Checked-add pair whose `.0` is [`Special::SliceRuntimeIndex`].
    SliceRuntimeIndexPair { slice_local: usize, index: usize },
    /// A cached-slot handle (`slot_from_cached` / `shadow_stack_slot`).
    SlotHandle,
    /// The root a depth-0 reload answers: the frame the body already holds.
    ReloadedRoot,
}

/// `drop(roots)` is `core::mem::drop` of the guard. rustc emits a Call that
/// moves the `RootScope`, not a `Drop` terminator, so NLL can keep the
/// bracket live across the preceding call. That Call is the same rewind as
/// `TermKind::Drop` / `root_scope_close`. Only the full paths
/// `core::mem::drop` and `core::ptr::drop_in_place` match.
fn mem_drop_scope_local(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
) -> Option<usize> {
    let path = callee_path(call, llbc)?;
    if path != "core::mem::drop" && path != "core::ptr::drop_in_place" {
        return None;
    }
    match call.args.first()? {
        Operand::Move(place) | Operand::Copy(place) => place_local(place),
        _ => None,
    }
}

fn mem_drop_guard(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    specials: &HashMap<usize, Special>,
) -> Option<(usize, usize)> {
    let local = mem_drop_scope_local(call, llbc)?;
    match specials.get(&local) {
        Some(Special::Guard { depth, skew }) => Some((*depth, *skew)),
        Some(Special::Alias(g)) => match specials.get(g) {
            Some(Special::Guard { depth, skew }) => Some((*depth, *skew)),
            _ => None,
        },
        _ => None,
    }
}

fn mem_drop_guard_depth(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    specials: &HashMap<usize, Special>,
) -> Option<usize> {
    mem_drop_guard(call, llbc, specials).map(|(d, _)| d)
}

impl Special {
    fn as_index(self) -> Option<(usize, bool, usize)> {
        match self {
            Special::Index { k, relative, floor } | Special::IndexPair { k, relative, floor } => {
                Some((k, relative, floor))
            }
            _ => None,
        }
    }

    fn index(k: usize, relative: bool, floor: usize, checked: bool) -> Self {
        if checked {
            Special::IndexPair { k, relative, floor }
        } else {
            Special::Index { k, relative, floor }
        }
    }
}

/// Compatible rebind of one local: same `Index`/`IndexPair` `k` and
/// `floor` (AND of `relative`) or same `Guard` depth (max of `skew`).
/// Different floors are `special-rebound`.
fn merge_special(previous: Special, new: Special) -> Result<Special, Refusal> {
    match (previous, new) {
        (
            Special::Index {
                k: k1,
                relative: r1,
                floor: f1,
            },
            Special::Index {
                k: k2,
                relative: r2,
                floor: f2,
            },
        ) if k1 == k2 && f1 == f2 => Ok(Special::Index {
            k: k1,
            relative: r1 && r2,
            floor: f1,
        }),
        (
            Special::IndexPair {
                k: k1,
                relative: r1,
                floor: f1,
            },
            Special::IndexPair {
                k: k2,
                relative: r2,
                floor: f2,
            },
        ) if k1 == k2 && f1 == f2 => Ok(Special::IndexPair {
            k: k1,
            relative: r1 && r2,
            floor: f1,
        }),
        (
            Special::Guard {
                depth: d1,
                skew: s1,
            },
            Special::Guard {
                depth: d2,
                skew: s2,
            },
        ) if d1 == d2 => Ok(Special::Guard {
            depth: d1,
            skew: s1.max(s2),
        }),
        (a, b) if a == b => Ok(a),
        _ => Err("special-rebound".into()),
    }
}

/// Pins published through one guard. `RootedItems::len` / `is_empty` read
/// this the way `rlist.py` `ll_length` reads `l.length`: only an exact count
/// is a value; a joined lower bound is not statically represented.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GuardPins {
    Exact(usize),
    Min(usize),
}

impl GuardPins {
    fn exact(self) -> Option<usize> {
        match self {
            GuardPins::Exact(n) => Some(n),
            GuardPins::Min(_) => None,
        }
    }

    fn count(self) -> usize {
        match self {
            GuardPins::Exact(n) | GuardPins::Min(n) => n,
        }
    }

    fn plus_one(self) -> Self {
        match self {
            GuardPins::Exact(n) => GuardPins::Exact(n + 1),
            GuardPins::Min(n) => GuardPins::Min(n + 1),
        }
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (GuardPins::Exact(a), GuardPins::Exact(b)) if a == b => GuardPins::Exact(a),
            (a, b) => GuardPins::Min(a.count().min(b.count())),
        }
    }
}

/// Same-key pin maps at a join keep the per-guard minimum.
/// Agreeing `Exact` counts stay exact; disagreeing counts become `Min`.
/// Different keys still refuse (`pin-count-disagrees-at-merge`).
fn join_pin_counts_min(
    a: &HashMap<usize, GuardPins>,
    b: &HashMap<usize, GuardPins>,
) -> Option<HashMap<usize, GuardPins>> {
    if a == b {
        return Some(a.clone());
    }
    if a.len() != b.len() {
        return None;
    }
    let mut out = HashMap::with_capacity(a.len());
    for (k, va) in a {
        let vb = b.get(k)?;
        out.insert(*k, va.join(*vb));
    }
    Some(out)
}

/// A call or assert this pass rewrites to a `Goto`, with the statements that
/// replace it.
struct TermRewrite {
    target: u64,
    stmts: Vec<Value>,
}

struct Plan {
    specials: HashMap<usize, Special>,
    /// Statements to drop, per block.
    removed: HashMap<usize, Vec<usize>>,
    /// Statements to insert after a statement, per block.
    inserted_after: HashMap<(usize, usize), Vec<Value>>,
    terms: HashMap<usize, TermRewrite>,
    slot_count: usize,
    slot_ty: Option<Value>,
    /// Per-slot type. RootScope pins `PyObjectRef`. A mixed body needs
    /// both when a Guard also publishes a different pointee.
    slot_tys: HashMap<usize, Value>,
    /// Pins published through each `RootedItems` / `RootScope` / `FrameAnchor` guard.
    pin_count: HashMap<usize, GuardPins>,
    /// Blocks no path from the entry reaches once the rewritten calls lose
    /// their unwind edges.
    unreachable: Vec<usize>,
    /// A depth-0 reload of the held frame ran in this body.
    had_reload: bool,
    /// Operand a `ReloadedRoot` copies: the frame the reload was given.
    reload_src: Option<Value>,
    /// Locals `take` retypes from a `Vec` header to `[T; N]` so intern
    /// is `do_fixed_newlist` of a length-prefixed object GcArray.
    retype: HashMap<usize, Value>,
}

type Refusal = Cow<'static, str>;

/// Record the pointee type at `depth`. A reused depth with a different
/// type is a refusal: first-type-wins would leave Get/Set on the earlier
/// local while a later pin writes the later type.
fn record_slot_ty(plan: &mut Plan, depth: usize, ty: &Value) -> Result<(), Refusal> {
    match plan.slot_tys.entry(depth) {
        std::collections::hash_map::Entry::Vacant(v) => {
            v.insert(ty.clone());
            Ok(())
        }
        std::collections::hash_map::Entry::Occupied(o) => {
            if o.get() == ty {
                Ok(())
            } else {
                Err("slot-type-mismatch".into())
            }
        }
    }
}

fn place_local(place: &Place) -> Option<usize> {
    match place.kind {
        PlaceKind::Local(l) => Some(l as usize),
        _ => None,
    }
}

fn operand_local(op: &Operand) -> Option<usize> {
    match op {
        Operand::Copy(p) | Operand::Move(p) => place_local(p),
        Operand::Const(_) => None,
    }
}

/// Locals an operand names, including a field/deref of one. `Assert`
/// `check_kind` is panic-message metadata and is not walked here.
fn operand_mentions_watched(op: &Operand, watched: &bit_set::BitSet) -> bool {
    fn place_watched(place: &Place, watched: &bit_set::BitSet) -> bool {
        match &place.kind {
            PlaceKind::Local(l) => watched.contains(*l as usize),
            PlaceKind::Projection(inner, _) => place_watched(inner, watched),
            PlaceKind::Global { .. } | PlaceKind::Unknown => false,
        }
    }
    match op {
        Operand::Copy(p) | Operand::Move(p) => place_watched(p, watched),
        Operand::Const(_) => false,
    }
}

/// The base local of `*local`.
fn deref_of_local(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(inner, ProjectionElem::Atom(elem)) = &place.kind else {
        return None;
    };
    (elem == "Deref").then(|| place_local(inner)).flatten()
}

/// `local.0` / `local.1` of a tuple, or `(*local).0` of a borrow.
fn tuple_field_of_local(place: &Place) -> Option<(usize, u64)> {
    let PlaceKind::Projection(inner, ProjectionElem::Tagged(elem)) = &place.kind else {
        return None;
    };
    let field = elem.get("Field")?.as_array()?;
    let index = field.get(1)?.as_u64()?;
    let base = place_local(inner).or_else(|| deref_of_local(inner))?;
    Some((base, index))
}

/// A field type that is a pointer or GC handle. Copying it does not inherit
/// the base parameter's slot-index identity: the word is a reference, not
/// the usize the caller supplied as a Get index. A usize field of a
/// parameter is still ParamSlots when used as a Get. Unresolved
/// `Deduplicated` (synthetic fixtures mint `ty()` as id 0) keeps the
/// inherit so those bodies stay ParamSlots.
fn field_ty_is_pointer_or_gc(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_json_node(ty, llbc) else {
        return false;
    };
    field_node_is_pointer_or_gc(node, llbc, 0)
}

fn tyref_json_node<'a>(ty: &'a TyRef, llbc: &'a Llbc) -> Option<&'a Value> {
    match ty {
        TyRef::Inline { value: (_, v) } => Some(v),
        TyRef::Other(v) => Some(v),
        TyRef::Dedup { id } => llbc.dedup_body(*id),
    }
}

fn field_node_is_pointer_or_gc(node: &Value, llbc: &Llbc, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    if let Some(id) = node.get("Deduplicated").and_then(Value::as_u64) {
        return llbc
            .dedup_body(id)
            .is_some_and(|inner| field_node_is_pointer_or_gc(inner, llbc, depth + 1));
    }
    if let Some(arr) = node.get("Value").and_then(Value::as_array)
        && arr.len() == 2
    {
        return field_node_is_pointer_or_gc(&arr[1], llbc, depth + 1);
    }
    if node.get("RawPtr").is_some() || node.get("Ref").is_some() {
        return true;
    }
    let Some(def_id) = field_adt_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(def_id) else {
        return false;
    };
    match &td.kind {
        TypeDeclKind::Alias(body) => {
            let inner = body.get("aliased_ty").unwrap_or(body);
            field_node_is_pointer_or_gc(inner, llbc, depth + 1)
        }
        TypeDeclKind::Struct(fields) if td.is_repr_transparent() => fields
            .iter()
            .any(|field| field_ty_is_pointer_or_gc(&field.ty, llbc)),
        _ => false,
    }
}

fn field_adt_def_id(node: &Value) -> Option<u64> {
    let adt = node.get("Adt")?;
    if let Some(obj) = adt.as_object() {
        match obj.get("builtin").and_then(Value::as_str) {
            None | Some("Box") => obj.get("id")?.as_u64(),
            Some(_) => None,
        }
    } else {
        adt.as_array()?.first()?.as_u64()
    }
}

/// Whether a `Ref` / `RawPtr` kind writes through the borrowed place.
fn ref_kind_mutates(kind: &Value) -> bool {
    match kind {
        Value::String(s) => s.contains("Mut"),
        Value::Object(m) => m.keys().any(|k| k.contains("Mut")),
        _ => false,
    }
}

/// Assignments of each local: `Assign` destinations, call destinations,
/// and `&mut` / `*mut` borrows of a local. `StorageLive` / `StorageDead`
/// are not definitions. Only blocks in `forward_blocks` are counted: an
/// `on_unwind` cleanup block is still in the body.
fn local_def_counts(body: &Unstructured, llbc: &Llbc, forward_blocks: &[bool]) -> Vec<u32> {
    let n = body.locals.locals.len();
    let mut counts = vec![0u32; n];
    let bump = |counts: &mut [u32], l: Option<usize>| {
        if let Some(l) = l
            && let Some(c) = counts.get_mut(l)
        {
            *c = c.saturating_add(1);
        }
    };
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb] {
            continue;
        }
        for stmt in &block.statements {
            let Ok(kind) = stmt.stmt_kind_ref() else {
                continue;
            };
            match kind {
                StmtKind::Assign(place, rvalue) => {
                    bump(&mut counts, place_local(place));
                    match rvalue {
                        Rvalue::Ref {
                            place: src, kind, ..
                        }
                        | Rvalue::RawPtr {
                            place: src, kind, ..
                        } if ref_kind_mutates(kind) => {
                            bump(
                                &mut counts,
                                place_local(src).or_else(|| deref_of_local(src)),
                            );
                        }
                        _ => {}
                    }
                }
                StmtKind::StorageLive(_) | StmtKind::StorageDead(_) => {}
                _ => {}
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) {
            bump(&mut counts, place_local(&call.dest));
        }
    }
    counts
}

/// `funccallunrolling` is `range(4)` plus the zero arm — five predecessors.
const MAX_SCRUTINEE_ARMS: usize = 8;

fn switch_arm_value(v: &Value) -> Option<u64> {
    if let Some(b) = v.get("Bool").and_then(Value::as_bool) {
        return Some(u64::from(b));
    }
    let inner = v.get("Scalar").unwrap_or(v);
    let inner = inner.get("Integer").unwrap_or(inner);
    let lit = inner.get("Unsigned").or_else(|| inner.get("Signed"))?;
    let s = lit.as_array()?.get(1)?.as_str()?;
    s.parse().ok()
}

/// Edge index of the SwitchInt arm whose scalar equals `value`.
/// Same order as [`erase_forward_successors`]: arm `i` is `succs[from][i]`.
fn switch_int_arm_edge(
    arms: &[(majit_charon_reader::ullbc::JsonVal, u64)],
    value: u64,
) -> Option<usize> {
    arms.iter()
        .position(|(scalar, _)| switch_arm_value(scalar) == Some(value))
}

fn switch_int_covers(
    arm_exit: &HashMap<(usize, u64), (usize, usize, usize, usize)>,
    root: usize,
    arms: &[(majit_charon_reader::ullbc::JsonVal, u64)],
) -> bool {
    !arms.is_empty()
        && arms.iter().all(|(scalar, _)| {
            switch_arm_value(scalar).is_some_and(|val| arm_exit.contains_key(&(root, val)))
        })
}

/// Assignments of each local plus call destinations that write it.
/// [`Special::SliceIndex`] stores this local number and the rewritten
/// load re-reads it (`slice_offset_operand_json`); a second write
/// (`slot = base + i; i += 1; get(slot)`) would index a different
/// element than the slot `push_roots` published.
fn local_assign_or_call_dest_counts(
    body: &Unstructured,
    llbc: &Llbc,
    forward_blocks: &[bool],
) -> Vec<u32> {
    let n = body.locals.locals.len();
    let mut counts = vec![0u32; n];
    let bump = |counts: &mut [u32], l: Option<usize>| {
        if let Some(l) = l
            && let Some(c) = counts.get_mut(l)
        {
            *c = c.saturating_add(1);
        }
    };
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb] {
            continue;
        }
        for stmt in &block.statements {
            if let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() {
                bump(&mut counts, place_local(place));
                // `&mut i` / `&raw i` can write `i` through the alias.
                // Two bumps: such a local is never a stable index.
                if let Rvalue::Ref {
                    place: src, kind, ..
                }
                | Rvalue::RawPtr {
                    place: src, kind, ..
                } = rvalue
                    && ref_kind_mutates(kind)
                {
                    bump(&mut counts, place_local(src));
                    bump(&mut counts, place_local(src));
                }
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) {
            bump(&mut counts, place_local(&call.dest));
        }
    }
    counts
}

/// An unsigned scalar constant operand.

fn const_usize(op: &Operand, llbc: &Llbc) -> Option<usize> {
    let Operand::Const(v) = op else {
        return None;
    };
    let lit = llbc.const_expr_literal(v)?;
    let scalar = lit.get("Scalar")?;
    let lit = scalar.get("Unsigned").or_else(|| scalar.get("Signed"))?;
    lit.as_array()?.get(1)?.as_str()?.parse().ok()
}

/// A compile-time slot-index `+ k` or `- k`. `"*Checked"` yields a pair;
/// `"Add"` / `"Sub"` / `{"Add": "Wrap"}` / `{"Sub": "Wrap"}` a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IndexArith {
    Add { checked: bool },
    Sub { checked: bool },
}

fn binop_is_index_arith(op: &Value) -> Option<IndexArith> {
    match op {
        Value::String(s) if s == "AddChecked" => Some(IndexArith::Add { checked: true }),
        Value::String(s) if s == "Add" => Some(IndexArith::Add { checked: false }),
        Value::Object(m) if m.contains_key("Add") => Some(IndexArith::Add { checked: false }),
        Value::String(s) if s == "SubChecked" => Some(IndexArith::Sub { checked: true }),
        Value::String(s) if s == "Sub" => Some(IndexArith::Sub { checked: false }),
        Value::Object(m) if m.contains_key("Sub") => Some(IndexArith::Sub { checked: false }),
        _ => None,
    }
}

fn copy_operand_json(op: &Value) -> Value {
    match operand_json_place(op) {
        Some(place) => json!({ "Read": place.clone() }),
        None => op.clone(),
    }
}

fn ty_json_adt_id(ty: &Value, llbc: &Llbc) -> Option<u64> {
    super::strip_ty_wrappers(ty, llbc).and_then(super::adt_node_def_id)
}

/// Copy `src` into `dest`. Both sides are one GC word after the paired
/// field is retyped; the `GcRef.0` integer projection is not emitted.
fn value_replace_rvalue(_dest_json: &Value, src_op: &Value, _llbc: &Llbc) -> Value {
    json!({ "Use": [copy_operand_json(src_op), "Yes"] })
}

fn operand_json_ty(value: &Value) -> Option<Value> {
    operand_json_place(value).and_then(|p| p.get("ty")).cloned()
}

fn local_place_json(local: usize, ty: &Value) -> Value {
    json!({ "kind": { "Local": local }, "ty": ty })
}

fn assign_json(dest: Value, rvalue: Value) -> Value {
    json!({ "Assign": [dest, rvalue] })
}

/// Charon `[T; N]` type. Length is the const-generic pair
/// `charon_array_len_to_string` reads so intern of the dest is
/// `do_fixed_newlist` (`fixed_array_lowers_to_gcarray`).
fn fixed_array_ty_json(elem: &Value, n: usize) -> Value {
    json!({
        "Array": [
            elem,
            [
                {"Integer": {"Unsigned": ["Usize", n.to_string()]}},
                {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
            ],
            null
        ]
    })
}

/// The frame/root operand a reload was given, skipping a cached-slot handle.
fn reload_held_operand(
    args_json: &Value,
    arg0: usize,
    specials: &HashMap<usize, Special>,
) -> Option<Value> {
    let args = args_json.as_array()?;
    for i in (arg0..args.len()).rev() {
        let op = &args[i];
        if json_operand_local(op)
            .is_some_and(|l| matches!(specials.get(&l), Some(Special::SlotHandle)))
        {
            continue;
        }
        return Some(op.clone());
    }
    None
}

fn operand_is_reloaded_root_json(op: &Value, specials: &HashMap<usize, Special>) -> bool {
    json_operand_local(op).is_some_and(|l| matches!(specials.get(&l), Some(Special::ReloadedRoot)))
}

/// ReloadTop / SlotTop dest. Depth above entry copies the top slot local;
/// depth 0 copies the held frame (`gc_restore_root` identity). A ReloadedRoot
/// already in the args is the live red frame: copying the original argument
/// would keep it live across `jit_merge_point`. An intermediate (a cast of
/// the hinted operand) is that live red; copy it, not a prior `debug_assert`
/// temp. A `slot_top_ref` with only a handle falls back to a previous
/// ReloadedRoot dest. Without a proven saved value the call stays.
fn depth0_reload_copy(
    depth: usize,
    args_json: &Value,
    arg0: usize,
    specials: &HashMap<usize, Special>,
    body: &Unstructured,
    reload_src: Option<&Value>,
    slot_ty: Option<&Value>,
    n_locals: usize,
) -> Result<Value, Refusal> {
    if depth > 0 {
        let ty = slot_ty.ok_or("reload-before-any-pin")?;
        return Ok(json!({ "Read": local_place_json(n_locals + depth - 1, ty) }));
    }
    let arg_count = body.locals.arg_count as usize;
    let is_fn_arg = |l: usize| (1..=arg_count).contains(&l);
    if let Some(args) = args_json.as_array() {
        for op in args.iter().skip(arg0).rev() {
            if operand_is_reloaded_root_json(op, specials) {
                return Ok(copy_operand_json(op));
            }
        }
    }
    if let Some(held) = reload_held_operand(args_json, arg0, specials) {
        if json_operand_local(&held).is_some_and(is_fn_arg) {
            return Ok(copy_operand_json(&held));
        }
        // A cast of the hinted frame (`Deref` of `hint` dest) is the live
        // red. `reload_src` may be a `debug_assert` temp that is not
        // initialised on the release edge; copying it aliases later
        // reloads off that temp and drops `access_directly` when the
        // fallback was the function argument.
        return Ok(copy_operand_json(&held));
    }
    if let Some(src) = reload_src {
        return Ok(src.clone());
    }
    Err("reload-empty-stack".into())
}

fn zero_use(ty: &Value) -> Value {
    json!({ "Use": [{ "Const": [{ "Integer": { "Unsigned": ["Usize", "0"] } }, ty.clone()] }, "Yes"] })
}

/// The scalar-replaced slot starts at its lltype default (NULL), the way a
/// virtual struct's fields start before the first setfield. `framestate.py`
/// `FrameState.union` drops a variable undefined on one incoming path.
fn null_ptr_rvalue(ty: &Value) -> Value {
    let usize_ty = json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}});
    json!({
        "UnaryOp": [
            {"Cast": {"RawPtr": [usize_ty.clone(), ty.clone()]}},
            {"Const": [{"Integer": {"Unsigned": ["Usize", "0"]}}, usize_ty]}
        ]
    })
}

fn json_place_exact_local(place: &Value) -> Option<usize> {
    place
        .get("kind")
        .and_then(|k| k.get("Local"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
}

fn json_collect_slot_ks(v: &Value, base: usize, slot_count: usize, out: &mut HashSet<usize>) {
    match v {
        Value::Object(map) => {
            if let Some(local) = map.get("Local").and_then(Value::as_u64) {
                let local = local as usize;
                if local >= base && local < base + slot_count {
                    out.insert(local - base);
                }
            }
            for nested in map.values() {
                json_collect_slot_ks(nested, base, slot_count, out);
            }
        }
        Value::Array(items) => {
            for nested in items {
                json_collect_slot_ks(nested, base, slot_count, out);
            }
        }
        _ => {}
    }
}

fn json_stmt_assign_slot_k(kind: &Value, base: usize, slot_count: usize) -> Option<usize> {
    let dest = kind.get("Assign")?.get(0)?;
    let local = json_place_exact_local(dest)?;
    if local >= base && local < base + slot_count {
        Some(local - base)
    } else {
        None
    }
}

fn json_stmt_slot_reads(kind: &Value, base: usize, slot_count: usize) -> HashSet<usize> {
    let mut named = HashSet::new();
    json_collect_slot_ks(kind, base, slot_count, &mut named);
    if let Some(k) = json_stmt_assign_slot_k(kind, base, slot_count) {
        let mut in_rvalue = HashSet::new();
        if let Some(rvalue) = kind.get("Assign").and_then(|a| a.get(1)) {
            json_collect_slot_ks(rvalue, base, slot_count, &mut in_rvalue);
        }
        if !in_rvalue.contains(&k) {
            named.remove(&k);
        }
    }
    named
}

fn json_term_forward_targets(kind: &Value) -> Vec<usize> {
    if let Some(goto) = kind.get("Goto") {
        if let Some(t) = goto.get("target").and_then(Value::as_u64) {
            return vec![t as usize];
        }
        if let Some(t) = goto.as_u64() {
            return vec![t as usize];
        }
        return Vec::new();
    }
    // `Block.exits`: Call, Drop and Assert all continue at `target`; their
    // `on_unwind` is Rust panic cleanup, not a Python exception link.
    if let Some(payload) = kind
        .get("Call")
        .or_else(|| kind.get("Drop"))
        .or_else(|| kind.get("Assert"))
    {
        return payload
            .get("target")
            .and_then(Value::as_u64)
            .map(|t| vec![t as usize])
            .unwrap_or_default();
    }
    let Some(sw) = kind.get("Switch") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(branches) = sw.get("branches").and_then(Value::as_array) {
        for b in branches {
            if let Some(t) = b.as_u64() {
                out.push(t as usize);
            }
        }
    }
    if let Some(targets) = sw.get("targets") {
        if let Some(if_arr) = targets.get("If").and_then(Value::as_array) {
            for b in if_arr {
                if let Some(t) = b.as_u64() {
                    out.push(t as usize);
                }
            }
        }
        if let Some(swint) = targets.get("SwitchInt").and_then(Value::as_array) {
            if let Some(arms) = swint.get(1).and_then(Value::as_array) {
                for arm in arms {
                    if let Some(t) = arm
                        .as_array()
                        .and_then(|p| p.get(1))
                        .and_then(Value::as_u64)
                    {
                        out.push(t as usize);
                    }
                }
            }
            if let Some(t) = swint.get(2).and_then(Value::as_u64) {
                out.push(t as usize);
            }
        }
    }
    out
}

/// Forward definitely-assigned dataflow over the scalar-replaced slot
/// locals. A slot read on a path that does not assign it gets a bb0
/// null-init so `framestate.py` `FrameState.union` keeps the local.
fn init_unassigned_slot_locals(u: &mut Unstructured, plan: &Plan) -> Result<(), Refusal> {
    if plan.slot_count == 0 {
        return Ok(());
    }
    let locals_len = u.locals.locals.len();
    if locals_len < plan.slot_count {
        return Err("body-json".into());
    }
    let base = locals_len - plan.slot_count;
    let n_blocks = u.body().len();
    if n_blocks == 0 {
        return Ok(());
    }
    let unreachable: HashSet<usize> = plan.unreachable.iter().copied().collect();
    let slot_count = plan.slot_count;
    let mut assigned_in: Vec<Option<Vec<bool>>> = vec![None; n_blocks];
    assigned_in[0] = Some(vec![false; slot_count]);
    let mut work = VecDeque::from([0usize]);
    let mut needs_init = vec![false; slot_count];
    while let Some(bb) = work.pop_front() {
        if unreachable.contains(&bb) {
            continue;
        }
        let Some(in_set) = assigned_in[bb].clone() else {
            continue;
        };
        let block = &u.body()[bb];
        let mut assigned = in_set;
        for stmt in &block.statements {
            let kind = stmt.kind_value();
            for k in json_stmt_slot_reads(kind, base, slot_count) {
                if !assigned[k] {
                    needs_init[k] = true;
                }
            }
            if let Some(k) = json_stmt_assign_slot_k(kind, base, slot_count) {
                assigned[k] = true;
            }
        }
        let term_kind = block.terminator.kind_value();
        for k in json_stmt_slot_reads(term_kind, base, slot_count) {
            if !assigned[k] {
                needs_init[k] = true;
            }
        }
        for succ in json_term_forward_targets(term_kind) {
            if succ >= n_blocks || unreachable.contains(&succ) {
                continue;
            }
            match &mut assigned_in[succ] {
                None => {
                    assigned_in[succ] = Some(assigned.clone());
                    work.push_back(succ);
                }
                Some(old) => {
                    let mut changed = false;
                    for k in 0..slot_count {
                        if old[k] && !assigned[k] {
                            old[k] = false;
                            changed = true;
                        }
                    }
                    if changed {
                        work.push_back(succ);
                    }
                }
            }
        }
    }
    if !needs_init.iter().any(|need| *need) {
        return Ok(());
    }
    let stmt_span = u.body()[0]
        .terminator
        .span
        .clone()
        .ok_or("rewritten-body-unparsable")?;
    let mut inits = Vec::new();
    for k in 0..slot_count {
        if !needs_init[k] {
            continue;
        }
        let ty = plan
            .slot_tys
            .get(&k)
            .cloned()
            .or_else(|| plan.slot_ty.clone())
            .ok_or("slot-untyped")?;
        inits.push(Statement::from_kind(
            assign_json(local_place_json(base + k, &ty), null_ptr_rvalue(&ty)),
            stmt_span.clone(),
        ));
    }
    let stmts = &mut u.body_mut()[0].statements;
    let mut new = inits;
    new.append(stmts);
    *stmts = new;
    Ok(())
}

fn specials_in_json(v: &Value, specials: &HashMap<usize, Special>) -> Vec<Special> {
    let mut out = Vec::new();
    fn walk(v: &Value, specials: &HashMap<usize, Special>, out: &mut Vec<Special>) {
        match v {
            Value::Object(map) => {
                if let Some(local) = map.get("Local").and_then(Value::as_u64)
                    && let Some(s) = specials.get(&(local as usize))
                {
                    out.push(*s);
                }
                for nested in map.values() {
                    walk(nested, specials, out);
                }
            }
            Value::Array(items) => {
                for nested in items {
                    walk(nested, specials, out);
                }
            }
            _ => {}
        }
    }
    walk(v, specials, &mut out);
    out
}

/// Overflow bit of an erased `AddChecked` (`IndexPair.1`). The add is a
/// compile-time slot offset, so the overflow flag is false by construction.
fn assert_is_erased_index_overflow(
    assert: &majit_charon_reader::ullbc::AssertStmt,
    specials: &HashMap<usize, Special>,
) -> bool {
    let pair = match &assert.cond {
        Operand::Copy(p) | Operand::Move(p) => tuple_field_of_local(p),
        Operand::Const(_) => None,
    };
    matches!(
        pair.and_then(|(pair, field)| (field == 1).then_some(specials.get(&pair))),
        Some(Some(
            Special::IndexPair { .. }
                | Special::SliceIndexPair { .. }
                | Special::SliceRuntimeIndexPair { .. }
        ))
    )
}

/// `BoundsCheck { len, index }` in Charon's `AssertKind` payload.
fn bounds_check_len_and_index(check_kind: &Value) -> Option<(&Value, &Value)> {
    let bc = check_kind.get("BoundsCheck")?;
    if let Some(map) = bc.as_object() {
        return Some((map.get("len")?, map.get("index")?));
    }
    let arr = bc.as_array()?;
    (arr.len() >= 2).then_some((&arr[0], &arr[1]))
}

/// Compile-time slot offset named by an operand JSON node.
fn json_index_offset(v: &Value, specials: &HashMap<usize, Special>) -> Option<usize> {
    match specials_in_json(v, specials).as_slice() {
        [Special::Index { k, .. }] | [Special::IndexPair { k, .. }] => Some(*k),
        [Special::SliceBase { .. }] => Some(0),
        [Special::SliceIndex { k, .. } | Special::SliceIndexPair { k, .. }] => Some(*k),
        _ => None,
    }
}

/// Length of the erased slot array: a constant, or `shadow_stack_len`
/// (an `Index` special holding the current depth).
fn json_slot_array_len(
    v: &Value,
    specials: &HashMap<usize, Special>,
    const_locals: &HashMap<usize, usize>,
    llbc: &Llbc,
) -> Option<usize> {
    if let Some(n) = json_const_usize(v, llbc) {
        return Some(n);
    }
    if let Some(local) = json_operand_local(v)
        && let Some(n) = const_locals.get(&local)
    {
        return Some(*n);
    }
    match specials_in_json(v, specials).as_slice() {
        [Special::Index { k: d, .. }] | [Special::IndexPair { k: d, .. }] => Some(*d),
        _ => None,
    }
}

fn json_operand_local(v: &Value) -> Option<usize> {
    operand_json_place(v)
        .and_then(|p| p.get("kind"))
        .and_then(|k| k.get("Local"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
}

fn callee_fun_id(call: &majit_charon_reader::ullbc::CallPayload) -> Option<u64> {
    let majit_charon_reader::ullbc::CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    super::regular_call_fun_decl_id(&reg.kind)
}

fn is_slot_handle_ty(ty: &TyRef, llbc: &Llbc) -> bool {
    // `tyref_class_root` answers the class leaf (`ShadowStackSlot`), not
    // the module path, so the handle is identified off the type decl.
    let Some(node) = super::tyref_node(ty, llbc) else {
        return false;
    };
    let Some(node) = super::strip_ty_wrappers(node, llbc) else {
        return false;
    };
    let Some(id) = super::adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    let path = td.item_meta.name_path();
    let mut saw_module = false;
    let mut last = "";
    for seg in path.split("::") {
        if seg == "shadow_stack" {
            saw_module = true;
        }
        last = seg;
    }
    saw_module && last == "ShadowStackSlot"
}

fn unmodeled_use(path: &str) -> Refusal {
    Cow::Owned(format!("unmodeled-use {path}"))
}

fn runtime_shadow_stack_body(name: &str) -> bool {
    name.contains("::gc_roots::") || name.contains("::shadow_stack::")
}

/// Projection of a callee argument: optional `Deref` then field indices.
pub(super) struct ArgProj {
    arg: usize,
    deref: bool,
    fields: Vec<u64>,
    /// The type each entry of `fields` selects.
    tys: Vec<Value>,
}

fn projection_field_index(elem: &ProjectionElem) -> Option<u64> {
    let payload = elem.field_payload()?;
    payload
        .as_array()?
        .get(1)?
        .as_u64()
        .or_else(|| payload.as_u64())
}

fn operand_place(op: &Operand) -> Option<&Place> {
    match op {
        Operand::Copy(p) | Operand::Move(p) => Some(p),
        Operand::Const(_) => None,
    }
}

fn json_one_ref_inner(ty: &Value, llbc: &Llbc) -> Option<Value> {
    let node = super::strip_ty_indirections(ty, llbc)?;
    if let Some(arr) = node.get("Ref").and_then(Value::as_array) {
        return arr.get(1).cloned();
    }
    if let Some(obj) = node.get("Ref").and_then(Value::as_object) {
        return obj.get("ty").cloned();
    }
    None
}

fn caller_arg_proj_operand(args_json: &Value, proj: &ArgProj, llbc: &Llbc) -> Option<Value> {
    let mut place = operand_json_place(args_json.get(proj.arg)?)?.clone();
    if proj.deref {
        let inner = json_one_ref_inner(place.get("ty")?, llbc)?;
        place = json!({ "kind": { "Projection": [place, "Deref"] }, "ty": inner });
    }
    for (field, ty) in proj.fields.iter().zip(&proj.tys) {
        place = json!({
            "kind": { "Projection": [place, { "Field": [null, field] }] },
            "ty": ty
        });
    }
    Some(json!({ "Read": place }))
}

/// `l.f..` or `(*l).f..`. `None` for a `Deref` behind a field, which names
/// another object.
fn place_base_proj(place: &Place) -> Option<CallerField> {
    let (inner, elem) = match &place.kind {
        PlaceKind::Local(local) => return Some((*local as usize, false, Vec::new())),
        PlaceKind::Projection(inner, elem) => (inner, elem),
        _ => return None,
    };
    let (local, deref, mut fields) = place_base_proj(inner)?;
    if matches!(elem, ProjectionElem::Atom(atom) if atom == "Deref") {
        return (!deref && fields.is_empty()).then_some((local, true, fields));
    }
    fields.push(projection_field_index(elem)?);
    Some((local, deref, fields))
}

/// What a helper that keeps argument fields on the root stack does with them.
///
/// `push_roots` writes each livevar to its own slot and `pop_roots` reads each
/// slot back into the livevar it came from (`shadowstack.py`
/// `ShadowStackFrameworkGCTransformer`), so every form names the slot of every
/// field.
pub(super) enum ArgSlotHelper {
    /// Slot `base + i` takes field `i`; the helper answers `base`.
    Publish(Vec<ArgProj>),
    /// Field `proj` may take slot `args[index_arg] + offset` back.
    Reload {
        index_arg: usize,
        slots: Vec<(usize, ArgProj)>,
    },
    /// Slot `args[index_arg] + offset` takes field `proj`.
    Set {
        index_arg: usize,
        slots: Vec<(usize, ArgProj)>,
    },
}

/// The value of a helper local, as far as the root protocol names it.
enum HelperValue {
    Arg(ArgProj),
    /// `args[arg] + offset`.
    Index {
        arg: usize,
        offset: usize,
    },
    /// The `(sum, overflowed)` pair of a checked `args[arg] + offset`.
    IndexPair {
        arg: usize,
        offset: usize,
    },
    /// The word slot `args[arg] + offset` holds.
    Slot {
        arg: usize,
        offset: usize,
    },
}

enum HelperDef<'b> {
    Stmt(&'b Rvalue),
    Call(&'b majit_charon_reader::ullbc::CallPayload),
}

/// A helper body whose locals are read through their only definition.
struct HelperBody<'b> {
    body: &'b Unstructured,
    llbc: &'b Llbc,
    root_stack: Option<&'b super::RootStackState>,
    /// `None` once a local has a second definition or a partial one.
    defs: HashMap<usize, Option<HelperDef<'b>>>,
}

impl<'b> HelperBody<'b> {
    fn new(
        body: &'b Unstructured,
        llbc: &'b Llbc,
        root_stack: Option<&'b super::RootStackState>,
    ) -> Self {
        let mut defs: HashMap<usize, Option<HelperDef<'b>>> = HashMap::new();
        let mut define = |place: &Place, def: HelperDef<'b>| {
            if let Some(local) = place_local(place) {
                defs.entry(local)
                    .and_modify(|d| *d = None)
                    .or_insert(Some(def));
            } else if let Some(local) = owned_place_base(place) {
                defs.insert(local, None);
            }
        };
        for block in body.body().iter().filter(|block| !block.is_cleanup) {
            for stmt in &block.statements {
                if let Ok(StmtKind::Assign(place, rv)) = stmt.stmt_kind_ref() {
                    define(place, HelperDef::Stmt(rv));
                }
            }
            if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) {
                define(&call.dest, HelperDef::Call(call));
            }
        }
        HelperBody {
            body,
            llbc,
            root_stack,
            defs,
        }
    }

    fn arg_count(&self) -> usize {
        self.body.locals.arg_count as usize
    }

    /// The slot an inner call reads: `shadow_stack_get`, or a helper whose
    /// whole body answers one slot (`pinned_entries`).
    fn slot_read(
        &self,
        call: &majit_charon_reader::ullbc::CallPayload,
        hops: usize,
    ) -> Option<(usize, usize)> {
        let (at, inner_offset) = match classify_call(call, self.llbc) {
            Some((Leaf::Get, method)) => (usize::from(method), 0),
            Some(_) => return None,
            None => helper_slot_read_cached(call, self.llbc, self.root_stack)?,
        };
        let (arg, offset) = self.index(call.args.get(at)?, hops)?;
        Some((arg, offset.checked_add(inner_offset)?))
    }

    fn local(&self, local: usize, hops: usize) -> Option<HelperValue> {
        if hops == 0 {
            return None;
        }
        if (1..=self.arg_count()).contains(&local) {
            return (!self.defs.contains_key(&local)).then(|| {
                HelperValue::Arg(ArgProj {
                    arg: local - 1,
                    deref: false,
                    fields: Vec::new(),
                    tys: Vec::new(),
                })
            });
        }
        match self.defs.get(&local)?.as_ref()? {
            HelperDef::Stmt(rv) => self.rvalue(rv, hops - 1),
            HelperDef::Call(call) => self.call(call, hops - 1),
        }
    }

    fn rvalue(&self, rv: &Rvalue, hops: usize) -> Option<HelperValue> {
        match rv {
            Rvalue::Use(op, _) => self.operand(op, hops),
            Rvalue::UnaryOp(kind, op) if is_address_cast(kind.get("Cast")?) => {
                self.operand(op, hops)
            }
            Rvalue::Cast(kind, op, _) if is_address_cast(kind) => self.operand(op, hops),
            Rvalue::BinaryOp(op, base, k) => {
                let IndexArith::Add { checked } = binop_is_index_arith(op)? else {
                    return None;
                };
                let (arg, offset) = self.index(base, hops)?;
                let offset = offset.checked_add(const_usize(k, self.llbc)?)?;
                Some(if checked {
                    HelperValue::IndexPair { arg, offset }
                } else {
                    HelperValue::Index { arg, offset }
                })
            }
            // `&*p` is `p`. The address of a field is not the field's value.
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.local(deref_of_local(place)?, hops)
            }
            _ => None,
        }
    }

    fn operand(&self, op: &Operand, hops: usize) -> Option<HelperValue> {
        self.place(operand_place(op)?, hops)
    }

    fn place(&self, place: &Place, hops: usize) -> Option<HelperValue> {
        let (inner, elem) = match &place.kind {
            PlaceKind::Local(local) => return self.local(*local as usize, hops),
            PlaceKind::Projection(inner, elem) => (inner, elem),
            _ => return None,
        };
        match (self.place(inner, hops)?, elem) {
            (HelperValue::Arg(mut proj), ProjectionElem::Atom(atom))
                if atom == "Deref" && !proj.deref && proj.fields.is_empty() =>
            {
                proj.deref = true;
                Some(HelperValue::Arg(proj))
            }
            (HelperValue::Arg(mut proj), elem) => {
                proj.fields.push(projection_field_index(elem)?);
                proj.tys.push(super::tyref_as_json(&place.ty));
                Some(HelperValue::Arg(proj))
            }
            (HelperValue::IndexPair { arg, offset }, elem)
                if projection_field_index(elem) == Some(0) =>
            {
                Some(HelperValue::Index { arg, offset })
            }
            _ => None,
        }
    }

    fn index(&self, op: &Operand, hops: usize) -> Option<(usize, usize)> {
        match self.operand(op, hops)? {
            HelperValue::Arg(proj) if !proj.deref && proj.fields.is_empty() => Some((proj.arg, 0)),
            HelperValue::Index { arg, offset } => Some((arg, offset)),
            _ => None,
        }
    }

    fn call(
        &self,
        call: &majit_charon_reader::ullbc::CallPayload,
        hops: usize,
    ) -> Option<HelperValue> {
        let (arg, offset) = self.slot_read(call, hops)?;
        Some(HelperValue::Slot { arg, offset })
    }

    /// `assert !overflow` of a slot index plus a constant. The erase drops the
    /// index with the slot, so nothing is left to check.
    fn is_slot_index_overflow(&self, assert: &majit_charon_reader::ullbc::AssertStmt) -> bool {
        let (Operand::Copy(place) | Operand::Move(place)) = &assert.cond else {
            return false;
        };
        let Some((pair, 1)) = tuple_field_of_local(place) else {
            return false;
        };
        !assert.expected
            && matches!(
                self.local(pair, HELPER_HOPS),
                Some(HelperValue::IndexPair { .. })
            )
    }

    /// An argument field whose value `op` is, typed as the field.
    fn field(&self, op: &Operand) -> Option<ArgProj> {
        let HelperValue::Arg(proj) = self.operand(op, HELPER_HOPS)? else {
            return None;
        };
        (!proj.fields.is_empty()).then_some(proj)
    }

    /// The blocks every activation runs, in order: from the entry along single
    /// successors. The flag tells whether the last one returns.
    fn unconditional_blocks(&self) -> (Vec<usize>, bool) {
        unconditional_blocks_of(self.body, self.llbc)
    }

    /// No block runs twice, so every activation ends.
    fn is_acyclic(&self) -> bool {
        fn visit(helper: &HelperBody<'_>, bb: usize, state: &mut [u8]) -> bool {
            match state.get(bb) {
                Some(0) => state[bb] = 1,
                Some(2) => return true,
                _ => return false,
            }
            let ends = erase_forward_successors(helper.body, helper.llbc, bb)
                .into_iter()
                .all(|next| visit(helper, next as usize, state));
            state[bb] = 2;
            ends
        }
        visit(self, 0, &mut vec![0; self.body.body().len()])
    }

    /// Local 0 is a copy of `local`.
    fn returns(&self, local: usize) -> bool {
        let mut cur = 0;
        for _ in 0..HELPER_HOPS {
            if cur == local {
                return true;
            }
            let Some(Some(HelperDef::Stmt(Rvalue::Use(op, _)))) = self.defs.get(&cur) else {
                return false;
            };
            let Some(next) = operand_local(op) else {
                return false;
            };
            cur = next;
        }
        false
    }
}

const HELPER_HOPS: usize = 32;

/// A cast that keeps the address: pointer to pointer, or pointer to word.
fn is_address_cast(kind: &Value) -> bool {
    kind.get("RawPtr").is_some() || kind.get("Transmute").is_some()
}

/// The local a place is a part of, when no `Deref` leads out of it.
fn owned_place_base(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(local) => Some(*local as usize),
        PlaceKind::Projection(_, ProjectionElem::Atom(atom)) if atom == "Deref" => None,
        PlaceKind::Projection(inner, _) => owned_place_base(inner),
        _ => None,
    }
}

/// A call of a pin helper that is not a root-stack leaf and that a jitcode
/// does not carry: a null test, the ownership query, and the write barrier of
/// the pinned objects, which the backends place (`rewrite.py`
/// `gen_write_barrier`) after the codewriter ran.
fn is_pin_helper_query(call: &majit_charon_reader::ullbc::CallPayload, llbc: &Llbc) -> bool {
    let Some(fd) = callee_fun_decl(call, llbc) else {
        return false;
    };
    let Some((module, leaf)) = fd.item_meta.name_path_str().rsplit_once("::") else {
        return false;
    };
    match leaf {
        "is_null" => module.starts_with("core::ptr::"),
        "try_gc_owns_object"
        | "gc_store_write_barrier"
        | "gc_store_write_barrier_if_owned"
        | "gc_store_write_barrier_or_prebuilt" => module.rsplit("::").next() == Some("gc_hook"),
        _ => false,
    }
}

/// The blocks every activation runs, in order: from the entry along single
/// successors. The flag tells whether the last one returns.
fn unconditional_blocks_of(body: &Unstructured, llbc: &Llbc) -> (Vec<usize>, bool) {
    let mut blocks = Vec::new();
    let mut bb = 0;
    while !blocks.contains(&bb) {
        let Some(block) = body.body().get(bb) else {
            break;
        };
        blocks.push(bb);
        bb = match block.term_ref(llbc) {
            Ok(TermKind::Return) => return (blocks, true),
            Ok(
                TermKind::Goto { target }
                | TermKind::Call { target, .. }
                | TermKind::Assert { target, .. },
            ) => *target as usize,
            _ => break,
        };
    }
    (blocks, false)
}

/// `(index_arg, offset)` of a callee that only reads the slot
/// `args[index_arg] + offset` and answers it.
#[cfg(test)]
fn helper_slot_read(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
) -> Option<(usize, usize)> {
    helper_slot_read_cached(call, llbc, None)
}

fn helper_slot_read_cached(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    root_stack: Option<&super::RootStackState>,
) -> Option<(usize, usize)> {
    let id = callee_fun_id(call)?;
    if let Some(rs) = root_stack
        && let Some(&cached) = rs.helper_slot_reads.borrow().get(&id)
    {
        return cached;
    }
    let result = helper_slot_read_of(llbc.fn_by_id(id)?, llbc, root_stack);
    if let Some(rs) = root_stack {
        rs.helper_slot_reads.borrow_mut().insert(id, result);
    }
    result
}

fn helper_slot_read_of(
    fd: &FunDecl,
    llbc: &Llbc,
    root_stack: Option<&super::RootStackState>,
) -> Option<(usize, usize)> {
    if runtime_shadow_stack_body(fd.item_meta.name_path_str()) {
        return None;
    }
    let body = fd.unstructured_transient()?;
    let (blocks, true) = unconditional_blocks_of(&body, llbc) else {
        return None;
    };
    let mut helper: Option<HelperBody<'_>> = None;
    for &bb in &blocks {
        let block = &body.body()[bb];
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, _)) => {
                    owned_place_base(place)?;
                }
                Ok(
                    StmtKind::StorageLive(_)
                    | StmtKind::StorageDead(_)
                    | StmtKind::Borrowck(_)
                    | StmtKind::PlaceMention(_),
                ) => {}
                _ if stmt_kind_is_nop(stmt) => {}
                _ => return None,
            }
        }
        match block.term_ref(llbc) {
            Ok(TermKind::Goto { .. } | TermKind::Return) => {}
            Ok(TermKind::Assert { assert, .. }) => {
                if !helper
                    .get_or_insert_with(|| HelperBody::new(&body, llbc, root_stack))
                    .is_slot_index_overflow(assert)
                {
                    return None;
                }
            }
            Ok(TermKind::Call { call, .. })
                if matches!(classify_call(call, llbc), Some((Leaf::Get, _)))
                    || is_pin_helper_query(call, llbc) =>
            {
                owned_place_base(&call.dest)?;
            }
            _ => return None,
        }
    }
    let helper = helper.get_or_insert_with(|| HelperBody::new(&body, llbc, root_stack));
    match helper.local(0, HELPER_HOPS)? {
        HelperValue::Slot { arg, offset } => Some((arg, offset)),
        _ => None,
    }
}

/// Read a callee as an [`ArgSlotHelper`]. The answer depends only on the body
/// of the callee, so [`super::RootStackState::arg_slot_helpers`] keeps it, a
/// refusal included.
fn arg_slot_helper(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
) -> Option<std::rc::Rc<ArgSlotHelper>> {
    let id = callee_fun_id(call)?;
    if let Some(known) = root_stack.arg_slot_helpers.borrow().get(&id) {
        return known.clone();
    }
    let fd = llbc.fn_by_id(id)?;
    let body = fd.unstructured_transient();
    let helper = body
        .as_deref()
        .and_then(|b| arg_slot_helper_of_body(fd, b, llbc, root_stack))
        .map(std::rc::Rc::new);
    root_stack
        .arg_slot_helpers
        .borrow_mut()
        .insert(id, helper.clone());
    helper
}

fn arg_slot_helper_leaf(helper: &ArgSlotHelper) -> (Leaf, bool) {
    let leaf = match helper {
        ArgSlotHelper::Publish(_) => Leaf::PublishArgArray,
        ArgSlotHelper::Reload { .. } => Leaf::ReloadArgSlots,
        ArgSlotHelper::Set { .. } => Leaf::SetArgSlots,
    };
    (leaf, false)
}

/// The whole body has to be the root protocol: any other call, store,
/// assertion or terminator is an effect the erase would drop, so it refuses
/// the helper.
fn arg_slot_helper_of_body(
    fd: &FunDecl,
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
) -> Option<ArgSlotHelper> {
    if runtime_shadow_stack_body(fd.item_meta.name_path_str()) {
        return None;
    }
    let mut helper: Option<HelperBody<'_>> = None;
    let mut publish = None;
    let mut sets = Vec::new();
    let mut stores = Vec::new();
    for (bb, block) in body.body().iter().enumerate() {
        if block.is_cleanup {
            continue;
        }
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(
                    StmtKind::StorageLive(_)
                    | StmtKind::StorageDead(_)
                    | StmtKind::Borrowck(_)
                    | StmtKind::PlaceMention(_),
                ) => {}
                Ok(StmtKind::Assert(assert)) => {
                    if !helper
                        .get_or_insert_with(|| HelperBody::new(body, llbc, Some(root_stack)))
                        .is_slot_index_overflow(assert)
                    {
                        return None;
                    }
                }
                Ok(StmtKind::Assign(place, rv)) => {
                    if owned_place_base(place).is_none() {
                        stores.push((place, rv));
                    }
                }
                _ if stmt_kind_is_nop(stmt) => {}
                _ => return None,
            }
        }
        match block.term_ref(llbc) {
            Ok(
                TermKind::Goto { .. }
                | TermKind::Return
                | TermKind::Switch { .. }
                | TermKind::UndefinedBehavior,
            ) => {}
            Ok(TermKind::Assert { assert, .. }) => {
                if !helper
                    .get_or_insert_with(|| HelperBody::new(body, llbc, Some(root_stack)))
                    .is_slot_index_overflow(assert)
                {
                    return None;
                }
            }
            Ok(TermKind::Call { call, .. }) => {
                owned_place_base(&call.dest)?;
                match classify_call(call, llbc) {
                    Some((Leaf::Get | Leaf::PinIfOwned | Leaf::Normalize, _)) => {}
                    Some((Leaf::Publish, method)) if publish.is_none() => {
                        publish = Some((bb, block, call, usize::from(method)));
                    }
                    Some((Leaf::Set, method)) => sets.push((bb, call, usize::from(method))),
                    Some(_) => return None,
                    None if is_pin_helper_query(call, llbc)
                        || helper_slot_read_cached(call, llbc, Some(root_stack)).is_some() => {}
                    None => return None,
                }
            }
            _ => return None,
        }
    }
    let helper = helper.get_or_insert_with(|| HelperBody::new(body, llbc, Some(root_stack)));
    // The call is replaced by a straight continuation (`inline.py`
    // `BaseInliner.copy_block` keeps a loop of the callee).
    if !helper.is_acyclic() {
        return None;
    }
    let (unconditional, reaches_return) = helper.unconditional_blocks();
    if let Some((bb, block, call, at)) = publish {
        if !sets.is_empty()
            || !stores.is_empty()
            || !unconditional.contains(&bb)
            || !helper.returns(place_local(&call.dest)?)
        {
            return None;
        }
        let (si, _) = resolve_published_array(block, call.args.get(at).and_then(operand_local))?;
        let Ok(StmtKind::Assign(array, Rvalue::Aggregate(_, elements))) =
            block.statements[si].stmt_kind_ref()
        else {
            return None;
        };
        helper.defs.get(&place_local(array)?)?.as_ref()?;
        let fields: Option<Vec<ArgProj>> = elements.iter().map(|op| helper.field(op)).collect();
        return fields
            .filter(|fields| !fields.is_empty())
            .map(ArgSlotHelper::Publish);
    }
    if !local0_is_unit(body, llbc) {
        return None;
    }
    let mut index_arg = None;
    let mut slots: Vec<(usize, ArgProj)> = Vec::new();
    let mut pair = |arg: usize, offset: usize, proj: ArgProj| {
        let clash = slots
            .iter()
            .any(|(o, p)| *o == offset || (p.arg, &p.fields) == (proj.arg, &proj.fields));
        if clash || *index_arg.get_or_insert(arg) != arg {
            return None;
        }
        slots.push((offset, proj));
        Some(())
    };
    match (sets.is_empty(), stores.is_empty()) {
        (false, true) => {
            if !reaches_return {
                return None;
            }
            for (bb, call, at) in &sets {
                if !unconditional.contains(bb) {
                    return None;
                }
                let (arg, offset) = helper.index(call.args.get(*at)?, HELPER_HOPS)?;
                pair(arg, offset, helper.field(call.args.get(at + 1)?)?)?;
            }
            Some(ArgSlotHelper::Set {
                index_arg: index_arg?,
                slots,
            })
        }
        (true, false) => {
            for (place, rv) in &stores {
                let HelperValue::Arg(proj) = helper.place(place, HELPER_HOPS)? else {
                    return None;
                };
                let HelperValue::Slot { arg, offset } = helper.rvalue(rv, HELPER_HOPS)? else {
                    return None;
                };
                if proj.fields.is_empty() {
                    return None;
                }
                pair(arg, offset, proj)?;
            }
            Some(ArgSlotHelper::Reload {
                index_arg: index_arg?,
                slots,
            })
        }
        _ => None,
    }
}

/// Classify a call, or look through a wrapper whose body is copies/casts
/// around classified leaves. The wrapper is identified by that shape, not
/// by a path name.
///
/// `allow_cached` is the cached-slot `analyze_in` of a wrapper with no
/// RootScope. `stack_walk` / `first_non_none_callee` pass false (one leaf,
/// matching registration); `analyze` / `independent_leaf_plan` pass true.
/// Nested `analyze_in` always classifies its inners with one leaf, so a
/// cached look-through is depth 2.
#[cfg(test)]
fn classify_or_look_through(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    in_flight: &[u64],
    allow_cached: bool,
) -> Option<(Leaf, bool)> {
    let root_stack = super::RootStackState::new(llbc);
    classify_or_look_through_with_root_stack(call, llbc, &root_stack, in_flight, allow_cached)
}

fn classify_or_look_through_with_root_stack(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    allow_cached: bool,
) -> Option<(Leaf, bool)> {
    if let Some(class) = classify_call(call, llbc) {
        return Some(class);
    }
    // FrameAnchor ops are identities of the frame, not shadow-stack leaves.
    // Looking through a helper that still pushes the native slot would
    // paint the call as `Get` / `Close`.
    if call_is_anchor_identity(call, llbc) {
        return None;
    }
    let id = callee_fun_id(call)?;
    let known = root_stack.arg_slot_helpers.borrow().get(&id).cloned();
    if let Some(known) = known {
        if let Some(h) = known {
            return Some(arg_slot_helper_leaf(&h));
        }
        return look_through_by_id(id, llbc, root_stack, in_flight, allow_cached)
            .map(|leaf| (leaf, false));
    }
    if in_flight.contains(&id) {
        let fd = llbc.fn_by_id(id)?;
        let body = fd.unstructured_transient();
        let helper = body
            .as_deref()
            .and_then(|b| arg_slot_helper_of_body(fd, b, llbc, root_stack))
            .map(std::rc::Rc::new);
        root_stack
            .arg_slot_helpers
            .borrow_mut()
            .insert(id, helper.clone());
        if let Some(h) = helper {
            return Some(arg_slot_helper_leaf(&h));
        }
        root_stack.look_through_cycle_hit.set(true);
        return None;
    }
    let cached_lt = root_stack
        .look_through_cache
        .borrow()
        .get(&(id, allow_cached))
        .copied();
    let fd = llbc.fn_by_id(id)?;
    let Some(body) = fd.unstructured_transient() else {
        root_stack.arg_slot_helpers.borrow_mut().insert(id, None);
        if cached_lt.is_none() {
            let mut lt = root_stack.look_through_cache.borrow_mut();
            lt.insert((id, allow_cached), None);
            if allow_cached {
                lt.insert((id, false), None);
            }
        }
        return None;
    };
    let helper = arg_slot_helper_of_body(fd, &body, llbc, root_stack).map(std::rc::Rc::new);
    root_stack
        .arg_slot_helpers
        .borrow_mut()
        .insert(id, helper.clone());
    if let Some(h) = helper {
        return Some(arg_slot_helper_leaf(&h));
    }
    if let Some(result) = cached_lt {
        return result.map(|leaf| (leaf, false));
    }
    let prev_cycle = root_stack.look_through_cycle_hit.replace(false);
    let result = look_through_with_body(id, fd, &body, llbc, root_stack, in_flight, allow_cached);
    let hit_cycle = root_stack.look_through_cycle_hit.get();
    root_stack
        .look_through_cycle_hit
        .set(prev_cycle || hit_cycle);
    if !hit_cycle {
        let mut lt = root_stack.look_through_cache.borrow_mut();
        lt.insert((id, allow_cached), result);
        if allow_cached && result.is_none() {
            lt.insert((id, false), None);
        }
    }
    result.map(|leaf| (leaf, false))
}

/// Copy/cast definition of a wrapper local. Dual assignment clears the
/// slot so a later resolve refuses.
#[derive(Clone, Copy)]
enum WrapperCopySrc {
    Local(usize),
    Const,
}

fn stmt_kind_is_nop(stmt: &Statement) -> bool {
    match stmt.kind_value() {
        Value::String(s) => s == "Nop",
        Value::Object(m) => m.contains_key("Nop"),
        _ => false,
    }
}

fn operand_copy_src(op: &Operand) -> Option<WrapperCopySrc> {
    match op {
        Operand::Const(_) => Some(WrapperCopySrc::Const),
        Operand::Copy(p) | Operand::Move(p) => place_local(p).map(WrapperCopySrc::Local),
    }
}

fn rvalue_copy_src(rv: &Rvalue) -> Result<Option<WrapperCopySrc>, ()> {
    match rv {
        Rvalue::Use(op, _) => operand_copy_src(op).ok_or(()).map(Some),
        Rvalue::Cast(_, op, _) => operand_copy_src(op).ok_or(()).map(Some),
        Rvalue::UnaryOp(kind, op) if kind.get("Cast").is_some() => {
            operand_copy_src(op).ok_or(()).map(Some)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            if place_local(place).is_some() {
                Ok(None)
            } else {
                Err(())
            }
        }
        _ => Err(()),
    }
}

fn wrapper_copy_defs(body: &Unstructured) -> Option<Vec<Option<WrapperCopySrc>>> {
    let n = body.locals.locals.len();
    let mut defs = vec![None; n];
    let mut assigned = vec![false; n];
    for block in body.body() {
        if block.is_cleanup {
            continue;
        }
        for stmt in &block.statements {
            match stmt.stmt_kind_ref() {
                Ok(StmtKind::StorageLive(_) | StmtKind::StorageDead(_)) => {}
                Ok(StmtKind::Assign(place, rv)) => {
                    let dest = place_local(place)?;
                    if dest >= n {
                        return None;
                    }
                    let src = rvalue_copy_src(rv).ok()?;
                    if assigned[dest] {
                        defs[dest] = None;
                    } else {
                        assigned[dest] = true;
                        defs[dest] = src;
                    }
                }
                _ if stmt_kind_is_nop(stmt) => {}
                _ => return None,
            }
        }
    }
    Some(defs)
}

fn local_resolves_to(mut local: usize, target: usize, defs: &[Option<WrapperCopySrc>]) -> bool {
    let mut hops = 0usize;
    loop {
        if local == target {
            return true;
        }
        if hops >= defs.len() {
            return false;
        }
        hops += 1;
        match defs.get(local).and_then(|d| d.as_ref()) {
            Some(WrapperCopySrc::Local(src)) => local = *src,
            _ => return false,
        }
    }
}

fn local_resolves_to_arg_or_const(
    mut local: usize,
    expected_arg: usize,
    defs: &[Option<WrapperCopySrc>],
) -> bool {
    let mut hops = 0usize;
    loop {
        if local == expected_arg {
            return true;
        }
        if hops >= defs.len() {
            return false;
        }
        hops += 1;
        match defs.get(local).and_then(|d| d.as_ref()) {
            Some(WrapperCopySrc::Const) => return true,
            Some(WrapperCopySrc::Local(src)) => local = *src,
            None => return false,
        }
    }
}

fn operand_resolves_to_arg_or_const(
    op: &Operand,
    expected_arg: usize,
    defs: &[Option<WrapperCopySrc>],
) -> bool {
    match op {
        Operand::Const(_) => true,
        Operand::Copy(p) | Operand::Move(p) => place_local(p)
            .is_some_and(|local| local_resolves_to_arg_or_const(local, expected_arg, defs)),
    }
}

fn rvalue_reads_local(rv: &Rvalue, local: usize) -> bool {
    match rv {
        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) | Rvalue::UnaryOp(_, op) => {
            operand_local(op) == Some(local)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_local(place) == Some(local)
        }
        _ => false,
    }
}

fn wrapper_stmts_read_local(body: &Unstructured, local: usize) -> bool {
    for block in body.body() {
        if block.is_cleanup {
            continue;
        }
        for stmt in &block.statements {
            if let Ok(StmtKind::Assign(_, rv)) = stmt.stmt_kind_ref()
                && rvalue_reads_local(rv, local)
            {
                return true;
            }
        }
    }
    false
}

fn local0_is_unit(body: &Unstructured, llbc: &Llbc) -> bool {
    body.locals
        .locals
        .first()
        .is_some_and(|l| super::is_unit_type(&l.ty, llbc))
}

fn wrapper_call_leaf(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
) -> Option<Leaf> {
    match classify_call(call, llbc) {
        Some((Leaf::Unmodeled, _)) => None,
        Some((leaf, _)) => Some(leaf),
        None => look_through(call, llbc, root_stack, in_flight, false),
    }
}

fn wrapper_terminators_ok(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    single_leaf: Option<Leaf>,
) -> bool {
    let mut saw_leaf = false;
    for block in body.body() {
        if block.is_cleanup {
            continue;
        }
        match block.term_ref(llbc) {
            Ok(TermKind::Goto { .. } | TermKind::Return) => {}
            Ok(TermKind::Call { call, .. }) => {
                if call_is_anchor_identity(call, llbc) {
                    continue;
                }
                match single_leaf {
                    Some(expected) => {
                        let Some(got) = wrapper_call_leaf(call, llbc, root_stack, in_flight) else {
                            return false;
                        };
                        if got != expected || saw_leaf {
                            return false;
                        }
                        saw_leaf = true;
                    }
                    None => {
                        if classify_or_look_through_with_root_stack(
                            call, llbc, root_stack, in_flight, false,
                        )
                        .is_none()
                        {
                            return false;
                        }
                    }
                }
            }
            _ => return false,
        }
    }
    match single_leaf {
        Some(_) => saw_leaf,
        None => true,
    }
}

fn wrapper_return_forwards_leaf(
    body: &Unstructured,
    llbc: &Llbc,
    call: &majit_charon_reader::ullbc::CallPayload,
    defs: &[Option<WrapperCopySrc>],
) -> bool {
    let Some(dest) = place_local(&call.dest) else {
        return false;
    };
    if local0_is_unit(body, llbc) {
        !wrapper_stmts_read_local(body, dest)
    } else {
        dest == 0 || local_resolves_to(0, dest, defs)
    }
}

/// A wrapper body is copies, casts, and refs of bare locals around the
/// one classified leaf: the same shape `inline.py` `BaseInliner.copy_block`
/// keeps when substituting a callee.
fn wrapper_forwards_single_leaf(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    leaf: Leaf,
) -> bool {
    let Some(defs) = wrapper_copy_defs(body) else {
        return false;
    };
    if !wrapper_terminators_ok(body, llbc, root_stack, in_flight, Some(leaf)) {
        return false;
    }
    let mut leaf_call = None;
    for block in body.body() {
        if block.is_cleanup {
            continue;
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && !call_is_anchor_identity(call, llbc)
            && wrapper_call_leaf(call, llbc, root_stack, in_flight) == Some(leaf)
        {
            leaf_call = Some(call);
            break;
        }
    }
    let Some(call) = leaf_call else {
        return false;
    };
    for (i, op) in call.args.iter().enumerate() {
        if !operand_resolves_to_arg_or_const(op, i + 1, &defs) {
            return false;
        }
    }
    wrapper_return_forwards_leaf(body, llbc, call, &defs)
}

fn local0_resolves_to_reload_dest(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    defs: &[Option<WrapperCopySrc>],
) -> bool {
    for block in body.body() {
        if block.is_cleanup {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        if !matches!(
            classify_or_look_through_with_root_stack(call, llbc, root_stack, in_flight, false),
            Some((Leaf::ReloadTop | Leaf::SlotTop, _))
        ) {
            continue;
        }
        if let Some(dest) = place_local(&call.dest)
            && (dest == 0 || local_resolves_to(0, dest, defs))
        {
            return true;
        }
    }
    false
}

/// Multi-leaf wrapper: copies/casts around the classified leaves
/// `analyze_in` modeled. The returned value is what `inline.py`
/// `BaseInliner.rewire_returnblock` would keep.
fn wrapper_forwards_plan(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    plan: &Plan,
    leaf: Leaf,
) -> bool {
    let Some(defs) = wrapper_copy_defs(body) else {
        return false;
    };
    if !wrapper_terminators_ok(body, llbc, root_stack, in_flight, None) {
        return false;
    }
    match leaf {
        Leaf::ReloadTop | Leaf::SlotTop => {
            matches!(plan.specials.get(&0), Some(Special::ReloadedRoot))
                || local0_resolves_to_reload_dest(body, llbc, root_stack, in_flight, &defs)
        }
        Leaf::ResolveSlot => matches!(plan.specials.get(&0), Some(Special::SlotHandle)),
        Leaf::CacheSlot => local0_is_unit(body, llbc),
        _ => false,
    }
}

/// The callee body is copies, casts, a transparent wrap, and classified
/// leaves this pass already models: exactly one leaf, or a cached-slot
/// wrapper with no RootScope (reload of the held frame, a handle, or only
/// a cache). Runtime `shadow_stack` / `gc_roots` bodies stay opaque: those
/// are the implementations, not wrappers. FrameAnchor helpers stay opaque:
/// they are identities of the frame. `SlotTop` stays `SlotTop`.
///
/// ReloadTop is [`classify_call`] on the `gc_roots` reload primitive
/// (`reload_top_root` / `reload_top_root_at`) and the `shadow_stack`
/// `top_ref` / `slot_top_ref` leaves. A wrapper is copies and casts
/// around those classified leaves, with no unmodeled Call
/// (`ExtEnterLeaveMarker` methods stay Calls).
///
/// A single Get/Set/CopyRange is that wrap only when its index is the
/// wrapper's argument 0 (local 1). `classify_or_look_through` then
/// treats the wrapper Call as that leaf with `method = false`, so the
/// walk's index is the wrapper's first argument. `PyError::reload` is
/// `roots.get(slot)`: the index is argument 2, and looking through as
/// Get of the receiver would treat the GC handle as a slot index.
fn look_through(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    allow_cached: bool,
) -> Option<Leaf> {
    let id = callee_fun_id(call)?;
    look_through_by_id(id, llbc, root_stack, in_flight, allow_cached)
}

fn look_through_by_id(
    id: u64,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    allow_cached: bool,
) -> Option<Leaf> {
    if in_flight.contains(&id) {
        root_stack.look_through_cycle_hit.set(true);
        return None;
    }
    if let Some(&cached) = root_stack
        .look_through_cache
        .borrow()
        .get(&(id, allow_cached))
    {
        return cached;
    }
    let prev_cycle = root_stack.look_through_cycle_hit.replace(false);
    let result = look_through_uncached(id, llbc, root_stack, in_flight, allow_cached);
    let hit_cycle = root_stack.look_through_cycle_hit.get();
    root_stack
        .look_through_cycle_hit
        .set(prev_cycle || hit_cycle);
    if !hit_cycle {
        let mut lt = root_stack.look_through_cache.borrow_mut();
        lt.insert((id, allow_cached), result);
        // `allow_cached = true` is a strict superset of `allow_cached = false`,
        // so a cycle-free refusal rules out both modes.
        if allow_cached && result.is_none() {
            lt.insert((id, false), None);
        }
    }
    result
}

fn look_through_uncached(
    id: u64,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    allow_cached: bool,
) -> Option<Leaf> {
    let fd = llbc.fn_by_id(id)?;
    if runtime_shadow_stack_body(fd.item_meta.name_path_str()) {
        return None;
    }
    if super::frame_anchor::is_helper(fd, llbc) {
        return None;
    }
    let body = fd.unstructured_transient()?;
    look_through_with_body(id, fd, &body, llbc, root_stack, in_flight, allow_cached)
}

fn look_through_with_body(
    id: u64,
    fd: &FunDecl,
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    allow_cached: bool,
) -> Option<Leaf> {
    if runtime_shadow_stack_body(fd.item_meta.name_path_str()) {
        return None;
    }
    if super::frame_anchor::is_helper(fd, llbc) {
        return None;
    }
    let mut nested = Vec::with_capacity(in_flight.len() + 1);
    nested.extend_from_slice(in_flight);
    nested.push(id);
    let mut found: Option<Leaf> = None;
    let mut found_index_local: Option<usize> = None;
    let mut many = false;
    let mut opaque = false;
    for block in body.body() {
        if block.is_cleanup {
            continue;
        }
        let Ok(TermKind::Call { call: inner, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let (leaf, index_local) = match classify_call(inner, llbc) {
            Some((Leaf::Unmodeled, _)) if allow_cached => {
                opaque = true;
                continue;
            }
            Some((Leaf::Unmodeled, _)) => return None,
            Some((leaf, method)) => (
                leaf,
                matches!(leaf, Leaf::Get | Leaf::Set | Leaf::CopyRange)
                    .then(|| inner.args.get(usize::from(method)).and_then(operand_local))
                    .flatten(),
            ),
            None => {
                if call_is_anchor_identity(inner, llbc) {
                    continue;
                }
                match look_through(inner, llbc, root_stack, &nested, false) {
                    Some(leaf) => (
                        leaf,
                        matches!(leaf, Leaf::Get | Leaf::Set | Leaf::CopyRange)
                            .then(|| inner.args.first().and_then(operand_local))
                            .flatten(),
                    ),
                    None if allow_cached => {
                        opaque = true;
                        continue;
                    }
                    None => return None,
                }
            }
        };
        if found.is_some() {
            many = true;
            break;
        }
        found = Some(leaf);
        found_index_local = index_local;
    }
    if let Some(leaf) = found.filter(|_| !many && !opaque) {
        if !matches!(leaf, Leaf::Get | Leaf::Set | Leaf::CopyRange) || found_index_local == Some(1)
        {
            if wrapper_forwards_single_leaf(&body, llbc, root_stack, &nested, leaf) {
                return Some(leaf);
            }
        }
    }
    // Unmodeled inners (`opaque`) mean this body is not the reload
    // primitive and not a cached-slot wrapper of only classified leaves.
    if !allow_cached || opaque {
        return None;
    }
    match analyze_in(&body, llbc, root_stack, &nested, false) {
        Ok(Some(plan))
            if !plan
                .specials
                .values()
                .any(|s| matches!(s, Special::Guard { .. })) =>
        {
            if plan.had_reload {
                let mut leaf = Leaf::ReloadTop;
                for block in body.body() {
                    if block.is_cleanup {
                        continue;
                    }
                    let Ok(TermKind::Call { call: inner, .. }) = block.term_ref(llbc) else {
                        continue;
                    };
                    if matches!(
                        classify_or_look_through_with_root_stack(
                            inner, llbc, root_stack, &nested, false
                        ),
                        Some((Leaf::SlotTop, _))
                    ) {
                        leaf = Leaf::SlotTop;
                        break;
                    }
                }
                if !wrapper_forwards_plan(&body, llbc, root_stack, &nested, &plan, leaf) {
                    return None;
                }
                Some(leaf)
            } else if matches!(plan.specials.get(&0), Some(Special::SlotHandle)) {
                if !wrapper_forwards_plan(
                    &body,
                    llbc,
                    root_stack,
                    &nested,
                    &plan,
                    Leaf::ResolveSlot,
                ) {
                    return None;
                }
                Some(Leaf::ResolveSlot)
            } else {
                if !wrapper_forwards_plan(&body, llbc, root_stack, &nested, &plan, Leaf::CacheSlot)
                {
                    return None;
                }
                Some(Leaf::CacheSlot)
            }
        }
        _ => None,
    }
}

fn json_const_usize(v: &Value, llbc: &Llbc) -> Option<usize> {
    let lit = llbc.const_expr_literal(v.get("Const").unwrap_or(v))?;
    let scalar = lit.get("Scalar")?;
    let lit = scalar.get("Unsigned").or_else(|| scalar.get("Signed"))?;
    lit.as_array()?.get(1)?.as_str()?.parse().ok()
}

/// Assert that is true by construction of the erased bracket: the overflow
/// bit of `len + k`, or a `BoundsCheck` whose index is an erased slot
/// offset and whose length is that same slot array's length (`index < len`).
/// Anything else keeps the bracket.
fn assert_is_erased_index_add_overflow(
    assert: &majit_charon_reader::ullbc::AssertStmt,
    specials: &HashMap<usize, Special>,
) -> bool {
    if assert.expected {
        return false;
    }
    let Some(arr) = assert.check_kind.get("Overflow").and_then(Value::as_array) else {
        return false;
    };
    let is_index_arith = match arr.first() {
        Some(Value::String(s)) => {
            s == "Add" || s == "AddChecked" || s == "Sub" || s == "SubChecked"
        }
        Some(Value::Object(m)) => m.contains_key("Add") || m.contains_key("Sub"),
        _ => false,
    };
    if !is_index_arith || arr.len() < 3 {
        return false;
    }
    // A compile-time slot offset plus or minus a small usize cannot
    // overflow a machine word: the offsets this pass binds are the
    // published slot count, and a `len - k` it accepted already
    // proved `k` fits.
    json_index_offset(&arr[1], specials).is_some() || json_index_offset(&arr[2], specials).is_some()
}

fn assert_is_slot_index_bounds_check(
    assert: &majit_charon_reader::ullbc::AssertStmt,
    specials: &HashMap<usize, Special>,
    const_locals: &HashMap<usize, usize>,
    llbc: &Llbc,
) -> bool {
    if assert_is_erased_index_overflow(assert, specials)
        || assert_is_erased_index_add_overflow(assert, specials)
    {
        return true;
    }
    if !assert.expected {
        return false;
    }
    let Some((len, index)) = bounds_check_len_and_index(&assert.check_kind) else {
        return false;
    };
    let Some(k) = json_index_offset(index, specials) else {
        return false;
    };
    json_slot_array_len(len, specials, const_locals, llbc).is_some_and(|n| k < n)
}

/// How a closure body names the slot it reads.
///
/// `Capture` / `CapturePlusArg` are [`super::function_is_root_slot_getter`].
/// `CapturePlusConst` is `|| shadow_stack_get(captured + k)`: the addend is a
/// literal in the body, which that helper traces as opaque.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotGetter {
    Capture,
    CapturePlusArg,
    CapturePlusConst(u64),
}

/// Classify a callee as a root-slot getter.  Reuses
/// [`super::function_is_root_slot_getter`] for the two kinds `RootBracketPlan`
/// already answers, then ports `classify_root_slot_getter_body` for a
/// `captured + const` body.
fn slot_getter_of(
    llbc: &Llbc,
    fun_id: u64,
    cache: &mut HashMap<u64, Option<SlotGetter>>,
) -> Option<SlotGetter> {
    if let Some(&cached) = cache.get(&fun_id) {
        return cached;
    }
    let name_of = |reg: &RegularCall| super::regular_call_name_path(reg, llbc);
    let got = match super::function_is_root_slot_getter(llbc, fun_id, &name_of) {
        Some(super::RootSlotGetter::Capture) => Some(SlotGetter::Capture),
        Some(super::RootSlotGetter::CapturePlusArg) => Some(SlotGetter::CapturePlusArg),
        None => classify_capture_plus_const(llbc, fun_id, &name_of),
    };
    cache.insert(fun_id, got);
    got
}

/// The call's body is a [`SlotGetter`]: `shadow_stack_get` of a captured
/// slot, or of that slot plus the closure argument.
///
/// `ShadowStackFrameworkGCTransformer.push_roots` / `pop_roots` run after
/// `warmspot.py` `make_jitcodes`, so this read is a copy of the slot local
/// and not a residual. The registered effect is still ParamSlots: the index
/// is the closure's own parameter (`RootSlotGetter::Capture` /
/// `CapturePlusArg`).
fn call_is_root_slot_getter(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    cache: &mut HashMap<u64, Option<SlotGetter>>,
) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    let Some(fun_id) = super::regular_call_fun_decl_id(&reg.kind) else {
        return false;
    };
    slot_getter_of(llbc, fun_id, cache).is_some()
}

/// `classify_root_slot_getter_body` with a `Const` usize treated as an addend
/// rather than an opaque leaf, so `|| shadow_stack_get(base + 1)` is a Get of
/// slot `k + 1`.
fn classify_capture_plus_const(
    llbc: &Llbc,
    fun_id: u64,
    name_of: &impl Fn(&RegularCall) -> Option<String>,
) -> Option<SlotGetter> {
    let fd = llbc.fn_by_id(fun_id)?;
    let raw = fd.body.as_ref()?;
    if raw.len() > 16 * 1024 {
        return None;
    }
    let body = fd.unstructured()?;
    if body.body().len() > 8 || body.locals.arg_count != 2 {
        return None;
    }
    let mut defs: HashMap<usize, Rvalue> = HashMap::new();
    let mut getter_arg: Option<Operand> = None;
    let mut getter_call: Option<(usize, usize)> = None;
    let mut calls = 0usize;
    let forward_blocks = super::forward_reachable_mask(llbc, &body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            match stmt.stmt_kind_ref().ok()? {
                StmtKind::StorageLive(_)
                | StmtKind::StorageDead(_)
                | StmtKind::Borrowck(_)
                | StmtKind::PlaceMention(_)
                | StmtKind::Assert(_) => {}
                StmtKind::Assign(place, value) => {
                    let PlaceKind::Local(dest) = place.kind else {
                        return None;
                    };
                    let dest = dest as usize;
                    if dest <= 2 || defs.insert(dest, value.clone()).is_some() {
                        return None;
                    }
                    if !super::root_slot_rvalue_is_traceable(value) {
                        return None;
                    }
                }
                StmtKind::Unknown => return None,
            }
        }
        let term = serde_json::from_str::<TermKind>(bb.terminator.kind.get()).ok()?;
        match term {
            TermKind::Assert { .. }
            | TermKind::Goto { .. }
            | TermKind::Return
            | TermKind::UnwindResume
            | TermKind::UnwindTerminate => {}
            TermKind::Call { call, target, .. } => {
                calls += 1;
                if calls > 1 {
                    return None;
                }
                let CallFunc::Regular(reg) = &call.func else {
                    return None;
                };
                let path = name_of(reg)?;
                let leaf = path.rsplit("::").next().unwrap_or("");
                if leaf != "shadow_stack_get"
                    || !path
                        .split("::")
                        .any(|segment| segment == super::ROOT_SCOPE_MODULE)
                    || call.args.len() != 1
                    || !matches!(call.dest.kind, PlaceKind::Local(0))
                {
                    return None;
                }
                getter_call = Some((bb_idx, target as usize));
                getter_arg = call.args.into_iter().next();
            }
            TermKind::Drop { .. }
            | TermKind::Switch { .. }
            | TermKind::Abort(_)
            | TermKind::Panic { .. }
            | TermKind::UndefinedBehavior
            | TermKind::Unknown => return None,
        }
    }
    let (getter_bb, normal_target) = getter_call?;
    if !super::getter_returns_follow_call(llbc, &body, getter_bb, normal_target) {
        return None;
    }
    let trace = const_slot_trace_operand(
        llbc,
        &defs,
        getter_arg.as_ref()?,
        &mut bit_set::BitSet::new(),
    );
    if trace.opaque || trace.env != 1 || trace.arg != 0 || trace.adds != 1 {
        return None;
    }
    Some(SlotGetter::CapturePlusConst(trace.const_sum))
}

#[derive(Clone, Copy)]
struct ConstSlotTrace {
    env: u32,
    arg: u32,
    adds: u32,
    const_sum: u64,
    opaque: bool,
}

impl ConstSlotTrace {
    fn env_leaf() -> Self {
        Self {
            env: 1,
            arg: 0,
            adds: 0,
            const_sum: 0,
            opaque: false,
        }
    }

    fn arg_leaf() -> Self {
        Self {
            env: 0,
            arg: 1,
            adds: 0,
            const_sum: 0,
            opaque: false,
        }
    }

    fn const_leaf(n: u64) -> Self {
        Self {
            env: 0,
            arg: 0,
            adds: 0,
            const_sum: n,
            opaque: false,
        }
    }

    fn opaque() -> Self {
        Self {
            env: 0,
            arg: 0,
            adds: 0,
            const_sum: 0,
            opaque: true,
        }
    }

    fn join_add(self, other: Self) -> Self {
        Self {
            env: self.env.saturating_add(other.env),
            arg: self.arg.saturating_add(other.arg),
            adds: self.adds.saturating_add(other.adds).saturating_add(1),
            const_sum: self.const_sum.saturating_add(other.const_sum),
            opaque: self.opaque || other.opaque,
        }
    }
}

fn const_slot_trace_operand(
    llbc: &Llbc,
    defs: &HashMap<usize, Rvalue>,
    op: &Operand,
    visiting: &mut bit_set::BitSet,
) -> ConstSlotTrace {
    match op {
        Operand::Copy(place) | Operand::Move(place) => {
            const_slot_trace_place(llbc, defs, place, visiting)
        }
        Operand::Const(_) => match const_usize(op, llbc) {
            Some(n) => ConstSlotTrace::const_leaf(n as u64),
            None => ConstSlotTrace::opaque(),
        },
    }
}

fn const_slot_trace_place(
    llbc: &Llbc,
    defs: &HashMap<usize, Rvalue>,
    place: &Place,
    visiting: &mut bit_set::BitSet,
) -> ConstSlotTrace {
    let Some(root) = super::place_root_through_deref_or_field(place) else {
        return ConstSlotTrace::opaque();
    };
    const_slot_trace_local(llbc, defs, root, visiting)
}

fn const_slot_trace_local(
    llbc: &Llbc,
    defs: &HashMap<usize, Rvalue>,
    local: usize,
    visiting: &mut bit_set::BitSet,
) -> ConstSlotTrace {
    if local == 1 {
        return ConstSlotTrace::env_leaf();
    }
    if local == 2 {
        return ConstSlotTrace::arg_leaf();
    }
    if !visiting.insert(local) {
        return ConstSlotTrace::opaque();
    }
    let Some(value) = defs.get(&local) else {
        visiting.remove(local);
        return ConstSlotTrace::opaque();
    };
    let trace = match value {
        Rvalue::Use(op, _) => const_slot_trace_operand(llbc, defs, op, visiting),
        Rvalue::BinaryOp(op, lhs, rhs) if super::root_slot_sum_is_checked(op).is_some() => {
            const_slot_trace_operand(llbc, defs, lhs, visiting)
                .join_add(const_slot_trace_operand(llbc, defs, rhs, visiting))
        }
        _ => ConstSlotTrace::opaque(),
    };
    visiting.remove(local);
    trace
}

/// What a rewritten getter call answers.
enum GetterAnswer {
    /// `|| shadow_stack_get(captured)` of a scalar slot. `relative` and
    /// `floor` are inherited from the captured [`Special::Index`] (a Len
    /// vs a base or constant).
    Scalar {
        k: usize,
        relative: bool,
        floor: usize,
    },
    /// `|| shadow_stack_get(captured + k)` of an incoming slice
    /// (`pin_roots_incoming_slice`).
    Slice { slice_local: usize, k: usize },
}

/// Own pin dests [`try_slot_getter_call`] peels a capture against.
fn slot_getter_own_pin_spec(spec: &Special) -> bool {
    matches!(
        spec,
        Special::Index { .. }
            | Special::IndexPair { .. }
            | Special::SliceBase { .. }
            | Special::SliceIndex { .. }
            | Special::SliceIndexPair { .. }
    )
}

/// Peel a classified [`SlotGetter`] as far as the captured own pin dest.
/// `None` means the capture is not an own pin dest in `specials`.
fn slot_getter_own_index_local(
    body: &Unstructured,
    llbc: &Llbc,
    call: &majit_charon_reader::ullbc::CallPayload,
    specials: &HashMap<usize, Special>,
    assigned: &HashMap<usize, usize>,
    call_dests: &bit_set::BitSet,
    forward_blocks: &[bool],
    cache: &mut HashMap<u64, Option<SlotGetter>>,
) -> Option<(SlotGetter, usize, super::PeeledCapture, Vec<usize>)> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let fun_id = super::regular_call_fun_decl_id(&reg.kind)?;
    let kind = slot_getter_of(llbc, fun_id, cache)?;
    let receiver = call.args.first()?;
    let mut bases = HashMap::new();
    let mut candidates = bit_set::BitSet::new();
    for (local, spec) in specials {
        if slot_getter_own_pin_spec(spec) {
            bases.insert(*local, 0);
            candidates.insert(0);
        }
    }
    if bases.is_empty() {
        return None;
    }
    let offsets: HashMap<usize, super::RootSlotSum> = HashMap::new();
    let len_index: HashMap<usize, (usize, usize)> = HashMap::new();
    let aliases: HashMap<usize, usize> = HashMap::new();
    let index = super::RootGetterIndex {
        assigned,
        bases: &bases,
        offsets: &offsets,
        len_index: &len_index,
        candidates: &candidates,
        aliases: &aliases,
        call_dests,
        forward_blocks,
    };
    let peeled = match super::peel_closure_capture(llbc, body, &index, receiver) {
        super::CapturePeel::Ready(peeled) => peeled,
        _ => return None,
    };
    let (index_local, _, index_carriers) =
        super::peel_captured_index(llbc, body, &index, &peeled.capture)?;
    specials
        .get(&index_local)
        .is_some_and(slot_getter_own_pin_spec)
        .then_some((kind, index_local, peeled, index_carriers))
}

/// Peel a closure call of a [`SlotGetter`] down to the static slot index and
/// the temporaries that only build the capture (`peel_closure_capture`,
/// `peel_captured_index`, `peel_getter_addend`).
fn try_slot_getter_call(
    body: &Unstructured,
    llbc: &Llbc,
    call: &majit_charon_reader::ullbc::CallPayload,
    specials: &HashMap<usize, Special>,
    assigned: &HashMap<usize, usize>,
    call_dests: &bit_set::BitSet,
    forward_blocks: &[bool],
    cache: &mut HashMap<u64, Option<SlotGetter>>,
) -> Option<(GetterAnswer, Vec<usize>)> {
    let (kind, index_local, peeled, index_carriers) = slot_getter_own_index_local(
        body,
        llbc,
        call,
        specials,
        assigned,
        call_dests,
        forward_blocks,
        cache,
    )?;
    let peel_kind = match kind {
        SlotGetter::Capture | SlotGetter::CapturePlusConst(_) => super::RootSlotGetter::Capture,
        SlotGetter::CapturePlusArg => super::RootSlotGetter::CapturePlusArg,
    };
    let offsets: HashMap<usize, super::RootSlotSum> = HashMap::new();
    let len_index: HashMap<usize, (usize, usize)> = HashMap::new();
    let aliases: HashMap<usize, usize> = HashMap::new();
    let mut bases = HashMap::new();
    let mut candidates = bit_set::BitSet::new();
    for (local, spec) in specials {
        if slot_getter_own_pin_spec(spec) {
            bases.insert(*local, 0);
            candidates.insert(0);
        }
    }
    let index = super::RootGetterIndex {
        assigned,
        bases: &bases,
        offsets: &offsets,
        len_index: &len_index,
        candidates: &candidates,
        aliases: &aliases,
        call_dests,
        forward_blocks,
    };
    let addend = super::peel_getter_addend(llbc, body, &index, peel_kind, &call.args)?;
    let body_addend = match kind {
        SlotGetter::CapturePlusConst(n) => n,
        _ => 0,
    };
    let extra = usize::try_from(body_addend)
        .ok()?
        .checked_add(usize::try_from(addend.addend).ok()?)?;
    let answer = match specials.get(&index_local) {
        Some(Special::Index { k, relative, floor } | Special::IndexPair { k, relative, floor }) => {
            GetterAnswer::Scalar {
                k: k.checked_add(extra)?,
                relative: *relative,
                floor: *floor,
            }
        }
        Some(Special::SliceBase { slice_local }) => GetterAnswer::Slice {
            slice_local: *slice_local,
            k: extra,
        },
        Some(
            Special::SliceIndex { slice_local, k } | Special::SliceIndexPair { slice_local, k },
        ) => GetterAnswer::Slice {
            slice_local: *slice_local,
            k: k.checked_add(extra)?,
        },
        _ => return None,
    };
    let mut carriers = peeled.carriers;
    carriers.extend(index_carriers);
    carriers.extend(addend.carriers);
    if carriers
        .iter()
        .any(|local| *local == index_local || specials.contains_key(local))
    {
        return None;
    }
    Some((answer, carriers))
}

fn call_is_slot_getter(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    cache: &mut HashMap<u64, Option<SlotGetter>>,
) -> bool {
    call_fun_decl_id(call)
        .and_then(|id| slot_getter_of(llbc, id, cache))
        .is_some()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WalkMode {
    Probe,
    Emit,
}

/// Per-edge OUT of the Probe walk. Indexed like [`EraseWalk::succs`]:
/// `edge_out[from][i]` is the lattice leaving `from` along `succs[from][i]`.
/// A block's IN is the join of those current predecessor OUTs
/// (`ssa.py` `DataFlowFamilyBuilder` / `mkentrymap`: each incoming *link*
/// contributes; a block input is the union over those links.
/// `graphanalyze.py` `Dependency.merge_with_result` is the same join over
/// the current set, not over history).
#[derive(Clone, Copy, PartialEq, Eq)]
struct EdgeOut {
    depth: usize,
    lo: usize,
    rel: usize,
    open: usize,
}

impl EdgeOut {
    fn from_outgoing(depth: usize, lo: usize, rel: usize, open: usize) -> Self {
        Self {
            depth,
            lo,
            rel: if lo == depth { 0 } else { rel },
            open,
        }
    }

    fn join(self, other: Self) -> Self {
        let joined_hi = self.depth.max(other.depth);
        let joined_lo = self.lo.min(other.lo);
        let joined_rel = if joined_lo == joined_hi {
            0
        } else if self.depth != other.depth {
            self.rel.max(other.rel).max(joined_hi)
        } else {
            self.rel.max(other.rel)
        };
        Self {
            depth: joined_hi,
            lo: joined_lo,
            rel: joined_rel,
            open: self.open.min(other.open),
        }
    }
}

/// One walk of the erase CFG. `Probe` pushes the per-block entry lattice
/// (`depth_in` / `lo_in` / `rel_in` / `open_in`) to a fixpoint and does
/// not write the rewrite `Plan`. `Emit` walks each reachable block once
/// at those entry values and fills the plan.
///
/// `gctransform/framework.py` computes livevars per block from the
/// finished graph before `push_roots` inserts the stores; the analysis
/// never rewrites while it is still iterating.
struct EraseWalk<'a> {
    mode: WalkMode,
    body: &'a Unstructured,
    llbc: &'a Llbc,
    root_stack: &'a super::RootStackState,
    classified: &'a HashMap<usize, (Leaf, bool)>,
    forward_blocks: &'a [bool],
    succs: &'a [Vec<u64>],
    /// Parallel to `succs`. Probe only; Emit leaves it empty.
    edge_out: Vec<Vec<Option<EdgeOut>>>,
    /// Transpose of `succs`: `(pred, edge_index)` for each incoming edge.
    incoming: Vec<Vec<(usize, usize)>>,
    n_blocks: usize,
    n_locals: usize,
    arg_count: usize,
    def_counts: &'a [u32],
    assign_counts: &'a [u32],
    index_assign_counts: &'a [u32],
    stmt_assigned: &'a HashMap<usize, usize>,
    call_dests: &'a bit_set::BitSet,
    depth_in: &'a mut Vec<Option<usize>>,
    lo_in: &'a mut Vec<Option<usize>>,
    rel_in: &'a mut Vec<Option<usize>>,
    open_in: &'a mut Vec<Option<usize>>,
    frozen_depth: &'a [Option<usize>],
    frozen_lo: &'a [Option<usize>],
    frozen_rel: &'a [Option<usize>],
    frozen_open: &'a [Option<usize>],
    queue: &'a mut VecDeque<usize>,
    visited: &'a mut [bool],
    specials: &'a mut HashMap<usize, Special>,
    pin_count: HashMap<usize, GuardPins>,
    pin_count_in: &'a mut Vec<Option<HashMap<usize, GuardPins>>>,
    frozen_pin_count: &'a [Option<HashMap<usize, GuardPins>>],
    plan: Option<&'a mut Plan>,
    const_locals: &'a mut HashMap<usize, usize>,
    array_lens: &'a mut HashMap<usize, usize>,
    getter_cache: &'a mut HashMap<u64, Option<SlotGetter>>,
    getter_bbs: &'a mut bit_set::BitSet,
    capture_temps: &'a mut bit_set::BitSet,
    /// Use-copy chain for the current walk (`let n = nargs`).
    copy_of: HashMap<usize, usize>,
    /// Scrutinee locals assigned after a split was recorded.
    /// Probe fills this; Emit reads it and does not re-derive (the map is
    /// already populated, so a prefix `let nargs = args.len()` would look
    /// like a kill).
    scrutinee_killed: &'a mut HashSet<usize>,
    /// `depth` at entry to the block being walked. Extra-pin Gets sit in
    /// `[lo, pin-join hi)`; suffix pins after that join sit at `k >= hi`.
    incoming_hi: usize,
    /// Scrutinee local and arm value for the unique switch-arm path
    /// that reached this block (`funccall_flat_from_args` `match nargs`).
    split_key: Option<(usize, u64)>,
    split_key_in: &'a mut Vec<Option<Option<(usize, u64)>>>,
    /// Per-arm (`depth`, `lo`, `rel`, `open`) at the first disagreeing join of
    /// those arms. A later switch on the same local restores, plus the
    /// shared-suffix delta (`current_depth - max snapshot`).
    arm_exit: &'a mut HashMap<(usize, u64), (usize, usize, usize, usize)>,
    slice_set_sites: &'a mut Vec<SliceSetSite>,
    /// Edges after which a slice has been published.
    published_slice_sites: &'a mut Vec<PublishedSliceSite>,
    /// `CopyRange` restores dropped by this rewrite.
    copy_range_sites: &'a mut Vec<SliceRestoreSite>,
    /// Every accepted [`Leaf::RootsMoved`]: its true arm is the restore.
    roots_moved_sites: &'a mut Vec<SliceRestoreSite>,
    /// Locals that hold a nested owned guard this body drops. A leftover
    /// from constructing or reading that dest is not this body's slots
    /// (`_fix_graph_after_inlining`).
    owned_scope_locals: &'a HashSet<usize>,
    /// Value-cells of a paired raw owned-root-guard (`RawPush` dest /
    /// Drop field). Empty when this body is not that shape.
    raw_value: &'a RawValueErase,
    /// The body publishes pins a callee would read. Cached-slot-only
    /// bodies are not gated on stack-sensitive callees.
    publishes: bool,
    /// The field each slot is written from. `None` when a slot is also
    /// written from something else.
    slot_sources: HashMap<usize, Option<CallerField>>,
    /// Fields a [`Leaf::ReloadArgSlots`] writes from a slot.
    /// The blocks whose call writes each slot.
    slot_write_blocks: HashMap<usize, Vec<usize>>,
    /// The slot, the field and the block of every dropped reload.
    reloaded_fields: Vec<(usize, CallerField, usize)>,
}

/// A field of the object a caller local names: the local, whether the path
/// starts with a `Deref`, and the field indices.
type CallerField = (usize, bool, Vec<u64>);

impl<'a> EraseWalk<'a> {
    fn emit(&self) -> bool {
        self.mode == WalkMode::Emit
    }

    fn copy_root(&self, local: usize) -> usize {
        let mut cur = local;
        for _ in 0..8 {
            match self.copy_of.get(&cur) {
                Some(&src) if src != cur => cur = src,
                _ => break,
            }
        }
        cur
    }

    fn note_local_assign(&mut self, dest: usize) {
        self.copy_of.remove(&dest);
        if self.emit() {
            return;
        }
        if self.split_key.is_some_and(|(l, _)| l == dest)
            || self.arm_exit.keys().any(|(l, _)| *l == dest)
        {
            self.scrutinee_killed.insert(dest);
        }
    }

    fn slot_local(&self, k: usize) -> usize {
        self.n_locals + k
    }

    fn single_def(&self, dest: usize) -> bool {
        self.def_counts.get(dest).copied() == Some(1)
    }

    /// Bind one local to a special. Same `Index`/`IndexPair` `k` or same
    /// `Guard` depth is a compatible rebind via [`merge_special`]. Absolute
    /// wins (`relative: a && b`) so an absolute Get still sees the join
    /// floor; a larger skew is the lower floor. Probe overwrites an
    /// incompatible pair because it re-walks blocks at a new lattice
    /// (Open then binds a new `Guard` depth); Emit walks once and refuses.
    fn bind(&mut self, local: usize, special: Special) -> Result<(), Refusal> {
        match self.specials.get(&local).copied() {
            None => {
                self.specials.insert(local, special);
                Ok(())
            }
            Some(previous) => match merge_special(previous, special) {
                Ok(merged) => {
                    self.specials.insert(local, merged);
                    Ok(())
                }
                Err(_) if !self.emit() => {
                    // Probe overwrites a lattice re-walk of one assignment:
                    // Open then binds a new Guard depth, Len at a joined hi.
                    self.specials.insert(local, special);
                    Ok(())
                }
                Err(reason) => Err(reason),
            },
        }
    }

    /// `floor` is the Index's own floor, taken at the Len that produced
    /// it, not the walk `rel` at this read.
    fn check_slot_read(
        &self,
        k: usize,
        relative: bool,
        floor: usize,
        depth: usize,
        lo: usize,
        set: bool,
    ) -> Result<(), Refusal> {
        if !self.emit() {
            return Ok(());
        }
        if k >= depth {
            return Err(if set {
                "set-above-depth".into()
            } else {
                "get-above-depth".into()
            });
        }
        if relative {
            if k < floor {
                return Err("relative-get-below-join".into());
            }
        } else if lo != depth && k >= lo && k < self.join_band_hi(lo) {
            return Err("absolute-get-above-join-floor".into());
        }
        Ok(())
    }

    fn join_band_hi(&self, lo: usize) -> usize {
        let snap_hi = self
            .arm_exit
            .values()
            .map(|(d, _, _, _)| *d)
            .max()
            .unwrap_or(0);
        if snap_hi > lo {
            snap_hi
        } else {
            self.incoming_hi
        }
    }

    /// Record the lattice leaving `from` along `succs[from][edge]`.
    /// That slot is one incoming `Link` (`mkentrymap`; `ssa.py`
    /// `DataFlowFamilyBuilder`): two parallel edges from `from` to the
    /// same block each keep their own OUT, and the IN join over
    /// `incoming[target]` visits both.
    fn reach(
        &mut self,
        from: usize,
        edge: usize,
        depth: usize,
        lo: usize,
        rel: usize,
        open: usize,
    ) -> Result<(), Refusal> {
        debug_assert!(
            edge < self.succs.get(from).map_or(0, |s| s.len()),
            "reach edge must name a succs[from] Link (from={from} edge={edge})"
        );
        let Some(&target) = self.succs.get(from).and_then(|s| s.get(edge)) else {
            return Ok(());
        };
        let target = target as usize;
        if target >= self.n_blocks {
            return Ok(());
        }
        match self.mode {
            WalkMode::Emit => {
                // Probe joins every successor, including Drop/Close, so
                // the frozen lattice is the fixpoint. Incoming must sit
                // inside it; a miss is a two-phase bug mapped to
                // `depth-disagrees-at-merge` in release.
                let frozen_hi = self.frozen_depth[target];
                let frozen_lo = self.frozen_lo[target];
                let frozen_rel = self.frozen_rel[target];
                let frozen_open = self.frozen_open[target];
                if !frozen_hi.is_some_and(|h| depth <= h)
                    || !frozen_lo.is_some_and(|l| lo >= l)
                    || !frozen_rel.is_some_and(|r| rel <= r)
                    || !frozen_open.is_some_and(|o| open >= o)
                {
                    debug_assert!(
                        frozen_hi.is_some_and(|h| depth <= h),
                        "emit incoming depth exceeds phase-1 lattice"
                    );
                    debug_assert!(
                        frozen_lo.is_some_and(|l| lo >= l),
                        "emit incoming lo is below phase-1 lattice"
                    );
                    debug_assert!(
                        frozen_rel.is_some_and(|r| rel <= r),
                        "emit incoming rel exceeds phase-1 lattice"
                    );
                    debug_assert!(
                        frozen_open.is_some_and(|o| open >= o),
                        "emit incoming open is below phase-1 lattice"
                    );
                    return Err("depth-disagrees-at-merge".into());
                }
                if !self.visited[target] {
                    self.queue.push_back(target);
                }
                Ok(())
            }
            WalkMode::Probe => {
                // Scalar depth only: an incoming slice is not a slot
                // (`pin_roots_incoming_slice`). A Drop of the guard rewinds to
                // the open depth, so a slice-only early return may join a
                // `pin_root` arm there (`__majit_wrap_dict_descr_keys`).
                // Join the Drop/Close entry too: skipping it leaves the
                // first-visit lattice, and Emit then walks the rewind at
                // that depth with the final Guard specials.
                if let Some(key) = self.split_key {
                    if let Some(prev_d) = self.depth_in[target] {
                        if self.arm_exit.len() < MAX_SCRUTINEE_ARMS
                            || self.arm_exit.contains_key(&key)
                        {
                            self.arm_exit.entry(key).or_insert((depth, lo, rel, open));
                        }
                        if let Some(Some(prev_key)) = self.split_key_in[target] {
                            if prev_key != key
                                && (self.arm_exit.len() < MAX_SCRUTINEE_ARMS
                                    || self.arm_exit.contains_key(&prev_key))
                            {
                                self.arm_exit.entry(prev_key).or_insert((
                                    prev_d,
                                    self.lo_in[target].unwrap_or(prev_d),
                                    self.rel_in[target].unwrap_or(0),
                                    self.open_in[target].unwrap_or(0),
                                ));
                            }
                        }
                    }
                }
                // Incoming depths disagree at a CFG join, including a
                // Drop/Close: that block postdominates itself, so the
                // join is accepted and `slot_count` takes max.
                // `stack_walk` `Depth::join` takes a min lower bound for
                // neutrality; this walk takes max for `slot_count`.
                // `gctransform/shadowstack.py`
                // `ShadowStackFrameworkGCTransformer.push_roots` /
                // `gctransform/framework.py` `get_livevars_for_roots` is
                // one livevar set around the collecting op, not a
                // per-arm stack pointer. Extra-pin Gets stay on the
                // writing arm (SSA slot locals). A back edge that grows
                // depth is pins accumulating around a loop: refuse
                // rather than let the lattice climb.
                // `gctransform/framework.py` computes livevars per block
                // from the finished graph before `push_roots` inserts the
                // stores; the analysis never rewrites while it is still
                // iterating.
                let incoming = EdgeOut::from_outgoing(depth, lo, rel, open);
                let old_same_edge = self.edge_out[from][edge];
                self.edge_out[from][edge] = Some(incoming);
                let mut others: Option<EdgeOut> = None;
                let mut joined: Option<EdgeOut> = None;
                let mut min_d = usize::MAX;
                let mut max_d = 0usize;
                // Block 0 has no CFG predecessor for the function entry.
                // Keep that (0,0,0,0) contribution so a back-edge cannot
                // replace the start IN with only the loop OUT.
                if target == 0 {
                    let entry = EdgeOut {
                        depth: 0,
                        lo: 0,
                        rel: 0,
                        open: 0,
                    };
                    joined = Some(entry);
                    others = Some(entry);
                    min_d = 0;
                    max_d = 0;
                }
                for &(pred, ei) in &self.incoming[target] {
                    let Some(e) = self.edge_out[pred][ei] else {
                        continue;
                    };
                    min_d = min_d.min(e.depth);
                    max_d = max_d.max(e.depth);
                    joined = Some(match joined {
                        None => e,
                        Some(cur) => cur.join(e),
                    });
                    if pred != from {
                        others = Some(match others {
                            None => e,
                            Some(cur) => cur.join(e),
                        });
                    }
                }
                let Some(joined) = joined else {
                    return Ok(());
                };
                // Back-edge vs the join of the *other* current incoming
                // edges (or this edge's previous OUT / current IN when
                // this is the only predecessor): a unique re-walk that
                // climbs would otherwise install the new OUT as IN.
                if dominates(self.succs, self.n_blocks, target, from) {
                    let back_hi = others
                        .map(|o| o.depth)
                        .or_else(|| old_same_edge.map(|o| o.depth))
                        .or(self.depth_in[target]);
                    if back_hi.is_some_and(|d| d != incoming.depth) {
                        return Err("depth-disagrees-at-merge".into());
                    }
                }
                if min_d != max_d
                    && !join_postdominated_by_this_guard_rewind(
                        self.body,
                        self.llbc,
                        self.classified,
                        self.specials,
                        self.succs,
                        self.n_blocks,
                        target,
                        joined.lo,
                    )
                {
                    return Err("depth-disagrees-at-merge".into());
                }
                if Some(joined.depth) != self.depth_in[target]
                    || Some(joined.lo) != self.lo_in[target]
                    || Some(joined.rel) != self.rel_in[target]
                    || Some(joined.open) != self.open_in[target]
                {
                    self.depth_in[target] = Some(joined.depth);
                    self.lo_in[target] = Some(joined.lo);
                    self.rel_in[target] = Some(joined.rel);
                    self.open_in[target] = Some(joined.open);
                    self.visited[target] = false;
                    self.queue.push_back(target);
                }
                if self.split_key_in[target].is_none() {
                    self.split_key_in[target] = Some(self.split_key);
                }
                if self.pin_count_in[target].is_none() {
                    self.pin_count_in[target] = Some(self.pin_count.clone());
                }
                self.join_pins_at(target)
            }
        }
    }

    fn reach_switch(
        &mut self,
        from: usize,
        discr: &Operand,
        targets: &SwitchTargets,
        depth: usize,
        lo: usize,
        rel: usize,
        open: usize,
    ) -> Result<(), Refusal> {
        match targets {
            SwitchTargets::If(_, _) => {
                self.reach(from, SWITCH_IF_THEN_EDGE, depth, lo, rel, open)?;
                self.reach(from, SWITCH_IF_ELSE_EDGE, depth, lo, rel, open)
            }
            SwitchTargets::SwitchInt(_, arms, _) => {
                self.reach_switch_int(from, discr, arms, depth, lo, rel, open)
            }
        }
    }

    /// Second `match nargs` (`funccall_flat_from_args`): restore each arm's
    /// depth from the first switch's join snapshot, plus shared-suffix
    /// pins. A unique-arm path uses the live `split_key` as a known exit.
    /// `If` stays on the current lattice so extra-pin Gets remain on the
    /// writing arm and unsplittable join-band Gets still refuse.
    fn reach_switch_int(
        &mut self,
        from: usize,
        discr: &Operand,
        arms: &[(majit_charon_reader::ullbc::JsonVal, u64)],
        depth: usize,
        lo: usize,
        rel: usize,
        open: usize,
    ) -> Result<(), Refusal> {
        let root = operand_local(discr).map(|l| self.copy_root(l));
        let killed = root.is_some_and(|r| self.scrutinee_killed.contains(&r));
        let covers = !killed && root.is_some_and(|r| switch_int_covers(self.arm_exit, r, arms));
        if covers && lo != depth {
            let root = root.expect("covers implies a discr local");
            let mut restored = Vec::new();
            for (scalar, _) in arms {
                let val = switch_arm_value(scalar).expect("covers parsed every arm");
                let snap = self
                    .arm_exit
                    .get(&(root, val))
                    .copied()
                    .expect("covers has every snapshot");
                restored.push(snap);
            }
            let join_hi = restored
                .iter()
                .map(|(arm_d, _, _, _)| *arm_d)
                .max()
                .unwrap_or(depth);
            let delta = depth.saturating_sub(join_hi);
            for (edge, (arm_d, arm_lo, arm_rel, _)) in restored.into_iter().enumerate() {
                let rd = arm_d.saturating_add(delta);
                let rlo = if arm_lo == arm_d {
                    rd
                } else {
                    arm_lo.saturating_add(delta).min(rd)
                };
                let rrel = if rlo == rd { 0 } else { arm_rel };
                self.reach(from, edge, rd, rlo, rrel, open)?;
            }
            self.reach(
                from,
                switch_int_default_edge(arms.len()),
                depth,
                lo,
                rel,
                open,
            )?;
            return Ok(());
        }
        if !killed && let Some(root) = root {
            if let Some((local, val)) = self.split_key
                && local == root
            {
                if covers {
                    // Unique-arm walk of a later switch: wait for the
                    // join-band re-walk so Get arms first-visit at the
                    // restored depth, not this arm's transient depth.
                    self.reach(
                        from,
                        switch_int_default_edge(arms.len()),
                        depth,
                        lo,
                        rel,
                        open,
                    )?;
                    return Ok(());
                }
                if let Some(edge) = switch_int_arm_edge(arms, val) {
                    self.reach(from, edge, depth, lo, rel, open)?;
                    self.reach(
                        from,
                        switch_int_default_edge(arms.len()),
                        depth,
                        lo,
                        rel,
                        open,
                    )?;
                    return Ok(());
                }
            }
            let saved = self.split_key;
            for (edge, (scalar, _)) in arms.iter().enumerate() {
                if saved.is_none() {
                    self.split_key = switch_arm_value(scalar).map(|val| (root, val));
                }
                self.reach(from, edge, depth, lo, rel, open)?;
            }
            self.split_key = saved;
            self.reach(
                from,
                switch_int_default_edge(arms.len()),
                depth,
                lo,
                rel,
                open,
            )?;
            return Ok(());
        }
        for edge in 0..arms.len() {
            self.reach(from, edge, depth, lo, rel, open)?;
        }
        self.reach(
            from,
            switch_int_default_edge(arms.len()),
            depth,
            lo,
            rel,
            open,
        )
    }

    fn guard_open(&self, g: usize) -> Result<(usize, usize), Refusal> {
        match self.specials.get(&g) {
            Some(Special::Guard { depth, skew }) => Ok((*depth, *skew)),
            _ => Err("guard-not-opened".into()),
        }
    }

    fn slot_index_of(
        &self,
        call: &majit_charon_reader::ullbc::CallPayload,
        i: usize,
    ) -> Result<(usize, bool, usize), Refusal> {
        if let Some((k, relative, floor)) = call
            .args
            .get(i)
            .and_then(operand_local)
            .and_then(|l| self.specials.get(&l))
            .and_then(|s| s.as_index())
        {
            return Ok((k, relative, floor));
        }
        // A literal const index names a caller slot (`RootScope::get`,
        // `shadow_stack_get`: `stack.slot(index)`), not this body's.
        Err("index-not-static".into())
    }

    fn record_removed(&mut self, bb: usize, si: usize) {
        if let Some(plan) = self.plan.as_mut() {
            plan.removed.entry(bb).or_default().push(si);
        }
    }

    fn record_term(&mut self, bb: usize, target: u64, stmts: Vec<Value>) {
        if let Some(plan) = self.plan.as_mut() {
            plan.terms.insert(bb, TermRewrite { target, stmts });
        }
    }

    fn insert_after(&mut self, key: (usize, usize), inserted: Vec<Value>) {
        if let Some(plan) = self.plan.as_mut() {
            plan.inserted_after.entry(key).or_default().extend(inserted);
        }
    }

    fn bump_slot_count(&mut self, depth: usize) {
        if let Some(plan) = self.plan.as_mut() {
            plan.slot_count = plan.slot_count.max(depth);
        }
    }

    fn ensure_slot_ty(&mut self, ty: Value) {
        if let Some(plan) = self.plan.as_mut() {
            plan.slot_ty.get_or_insert(ty);
        }
    }

    /// The caller field a helper names by `proj`, on the object its argument
    /// was reborrowed from. `None` when that object's local is reassigned.
    fn caller_field(
        &self,
        call: &majit_charon_reader::ullbc::CallPayload,
        proj: &ArgProj,
    ) -> Option<CallerField> {
        let (local, deref, mut fields) = place_base_proj(operand_place(call.args.get(proj.arg)?)?)?;
        if !fields.is_empty() && proj.deref {
            return None;
        }
        fields.extend(&proj.fields);
        self.root_field((local, deref || proj.deref, fields))
    }

    /// `field` on the local its base was copied or reborrowed from.
    fn root_field(&self, (mut local, deref, fields): CallerField) -> Option<CallerField> {
        for _ in 0..HELPER_HOPS {
            let assigns = self.stmt_assigned.get(&local).copied().unwrap_or(0);
            let called = self.call_dests.contains(local);
            if (1..=self.arg_count).contains(&local) {
                return (assigns == 0 && !called).then_some((local, deref, fields));
            }
            if assigns == 0 {
                return self.single_def(local).then_some((local, deref, fields));
            }
            if assigns != 1 || called {
                return None;
            }
            local = self.reborrow_source(local)?;
        }
        None
    }

    /// Whether `field`, or an object it is a part of, is written after a write
    /// of slot `k` and before the call of block `reload`. A mutable borrow of
    /// the field counts as a write: a call can store through it. A reborrow of
    /// the whole object does not: every method call has one.
    fn writes_field_between(&self, k: usize, field: &CallerField, reload: usize) -> bool {
        let writes = |place: &Place| {
            if place_local(place).is_some() {
                return false;
            }
            let Some(written) = place_base_proj(place) else {
                return false;
            };
            match self.root_field(written.clone()) {
                Some((local, deref, fields)) => {
                    (local, deref) == (field.0, field.1) && field.2.starts_with(&fields)
                }
                None => written.2 == field.2,
            }
        };
        let reaches = |from: Vec<u64>, to: usize| {
            let mut seen = vec![false; self.body.body().len()];
            let mut work = from;
            while let Some(bb) = work.pop() {
                let bb = bb as usize;
                if bb == to {
                    return true;
                }
                if !std::mem::replace(&mut seen[bb], true) {
                    work.extend(erase_forward_successors(self.body, self.llbc, bb));
                }
            }
            false
        };
        let after = |bb: usize| erase_forward_successors(self.body, self.llbc, bb);
        let slot_writes = self
            .slot_write_blocks
            .get(&k)
            .map_or(&[][..], Vec::as_slice);
        self.body.body().iter().enumerate().any(|(bb, block)| {
            let by_stmt = block.statements.iter().any(|stmt| {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    return false;
                };
                let borrows = matches!(
                    &rvalue,
                    Rvalue::Ref { place, kind, .. } | Rvalue::RawPtr { place, kind, .. }
                        if ref_kind_mutates(kind)
                            && place_base_proj(place).is_some_and(|(_, _, fields)| !fields.is_empty())
                            && writes(place)
                );
                borrows || writes(&place)
            });
            // The write of a call comes after the call, so not before a reload
            // in the same block.
            let by_call = matches!(
                block.term_ref(self.llbc),
                Ok(TermKind::Call { call, .. }) if writes(&call.dest)
            );
            (by_stmt && reaches(vec![bb as u64], reload) || by_call && reaches(after(bb), reload))
                && slot_writes.iter().any(|&write| reaches(after(write), bb))
        })
    }

    /// The local `local` copies or reborrows (`l` or `&*l`).
    fn reborrow_source(&self, local: usize) -> Option<usize> {
        for (bb, block) in self.body.body().iter().enumerate() {
            if !self.forward_blocks[bb] {
                continue;
            }
            for stmt in &block.statements {
                let Ok(StmtKind::Assign(place, rv)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                if place_local(place) != Some(local) {
                    continue;
                }
                return match rv {
                    Rvalue::Use(op, _) => operand_local(op),
                    Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                        deref_of_local(place)
                    }
                    _ => None,
                };
            }
        }
        None
    }

    fn note_slot_source(&mut self, k: usize, source: Option<CallerField>, bb: usize) {
        self.slot_write_blocks.entry(k).or_default().push(bb);
        self.slot_sources
            .entry(k)
            .and_modify(|s| {
                if *s != source {
                    *s = None;
                }
            })
            .or_insert(source);
    }

    /// A write of slot `depth` from a value that is not a caller field.
    fn record_slot_ty(&mut self, depth: usize, ty: &Value, bb: usize) -> Result<(), Refusal> {
        self.record_slot_write(depth, ty, None, bb)
    }

    fn record_slot_write(
        &mut self,
        depth: usize,
        ty: &Value,
        source: Option<CallerField>,
        bb: usize,
    ) -> Result<(), Refusal> {
        if let Some(plan) = self.plan.as_mut() {
            record_slot_ty(plan, depth, ty)?;
            self.note_slot_source(depth, source, bb);
        }
        Ok(())
    }

    fn slot_ty_at(&self, k: usize) -> Option<Value> {
        self.plan
            .as_ref()
            .and_then(|p| p.slot_tys.get(&k).cloned().or_else(|| p.slot_ty.clone()))
    }

    fn note_guard_pins(&mut self, guard: usize, pins: GuardPins) {
        self.pin_count.insert(guard, pins);
        if let Some(plan) = self.plan.as_mut() {
            plan.pin_count.insert(guard, pins);
        }
    }

    fn bump_guard_pins(&mut self, guard: usize) {
        let e = self.pin_count.entry(guard).or_insert(GuardPins::Exact(0));
        *e = e.plus_one();
        let pins = *e;
        if let Some(plan) = self.plan.as_mut() {
            plan.pin_count.insert(guard, pins);
        }
    }

    fn note_retype(&mut self, local: usize, ty: Value) {
        if let Some(plan) = self.plan.as_mut() {
            plan.retype.insert(local, ty);
        }
    }

    /// Drop pin-count keys for a guard closed at `closed` and every set
    /// opened inside it. Nested exclusive RootScopes (`zip_two_tuple_next`)
    /// close before they merge with a sibling that never opened them;
    /// leftover keys would refuse that join (`pin-count-disagrees-at-merge`).
    fn forget_closed_guards(&mut self, closed: usize) {
        self.pin_count
            .retain(|other, _| match self.specials.get(other) {
                Some(Special::Guard { depth, .. }) => *depth < closed,
                _ => false,
            });
        if let Some(plan) = self.plan.as_mut() {
            plan.pin_count
                .retain(|other, _| match self.specials.get(other) {
                    Some(Special::Guard { depth, .. }) => *depth < closed,
                    _ => false,
                });
        }
    }

    fn join_pins_at(&mut self, target: usize) -> Result<(), Refusal> {
        if self.emit() {
            return Ok(());
        }
        // Drop/Close postdominates exclusive-arm Opens (`do_call` n==1 vs
        // n>1): pin maps disagree on keys until the rewind forgets them.
        // Main's lattice joins only depth/lo here; pin counts are walked
        // after the rewind.
        if block_rewinds_scope(self.body, self.llbc, self.classified, self.specials, target) {
            return Ok(());
        }
        match self.pin_count_in[target].as_ref() {
            None => {
                self.pin_count_in[target] = Some(self.pin_count.clone());
                Ok(())
            }
            Some(prev) if prev == &self.pin_count => Ok(()),
            Some(prev) => {
                let Some(joined) = join_pin_counts_min(prev, &self.pin_count) else {
                    return Err("pin-count-disagrees-at-merge".into());
                };
                if self.pin_count_in[target].as_ref() != Some(&joined) {
                    self.pin_count_in[target] = Some(joined);
                    self.visited[target] = false;
                    self.queue.push_back(target);
                }
                Ok(())
            }
        }
    }
}

/// A pin raises `hi`. It raises `lo` only while the stack is aligned
/// (`lo == hi`): after a disagreeing join the floor is the slots every
/// arm holds, and later pins land at different source indices on the
/// short arm, so the `[lo, hi)` band stays absolute-unsafe.
fn pin_depth(depth: &mut usize, lo: &mut usize, n: usize) {
    if *lo == *depth {
        *lo = lo.saturating_add(n);
    }
    *depth = depth.saturating_add(n);
}

/// Close/Drop of a guard, or `mem_drop_guard_depth`, rewinds to `d_open`.
/// Popping through the join floor realigns; an inner rewind above `lo`
/// keeps the floor and the relative-read restriction.
fn apply_rewind(
    depth: &mut usize,
    lo: &mut usize,
    rel: &mut usize,
    d_open: usize,
    open: &mut usize,
) {
    if d_open <= *lo {
        *depth = d_open;
        *lo = d_open;
        *rel = 0;
    } else {
        *depth = d_open;
    }
    *open = open.saturating_sub(1);
}

fn run_erase_walk(cx: &mut EraseWalk<'_>) -> Result<(), Refusal> {
    let body = cx.body;
    let llbc = cx.llbc;
    let n_blocks = cx.n_blocks;
    let classified = cx.classified;
    let mut rounds = 0usize;
    while let Some(bb) = cx.queue.pop_front() {
        rounds += 1;
        // Lattice is finite: hi rises only at disagreeing forward joins
        // and back-edge growth refuses; lo falls toward 0.
        debug_assert!(
            rounds
                <= n_blocks
                    .saturating_mul(n_blocks.saturating_add(8))
                    .saturating_add(64),
            "erase depth lattice should terminate"
        );
        if cx.visited[bb] {
            continue;
        }
        cx.visited[bb] = true;
        let (mut depth, mut lo, mut rel, mut open) = match cx.mode {
            WalkMode::Emit => (
                cx.frozen_depth[bb].expect("emit block is phase-1 reachable"),
                cx.frozen_lo[bb].expect("emit block is phase-1 reachable"),
                cx.frozen_rel[bb].expect("emit block is phase-1 reachable"),
                cx.frozen_open[bb].expect("emit block is phase-1 reachable"),
            ),
            WalkMode::Probe => (
                cx.depth_in[bb].expect("queued blocks have a depth"),
                cx.lo_in[bb].expect("queued blocks have a lo"),
                cx.rel_in[bb].expect("queued blocks have a rel"),
                cx.open_in[bb].expect("queued blocks have an open count"),
            ),
        };
        cx.pin_count = match cx.mode {
            WalkMode::Emit => cx.frozen_pin_count[bb].clone().unwrap_or_default(),
            WalkMode::Probe => cx.pin_count_in[bb].clone().unwrap_or_default(),
        };
        cx.split_key = match cx.mode {
            WalkMode::Emit => None,
            WalkMode::Probe if depth != lo => None,
            WalkMode::Probe => cx.split_key_in.get(bb).copied().flatten().flatten(),
        };
        cx.incoming_hi = depth;
        let block = &body.body()[bb];
        // Statements: the index, pair and alias definitions.
        for (si, stmt) in block.statements.iter().enumerate() {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Some(dest) = place_local(place) else {
                continue;
            };
            cx.note_local_assign(dest);
            match rvalue {
                Rvalue::Aggregate(kind, operands) if kind.get("Array").is_some() => {
                    if cx.single_def(dest) {
                        cx.array_lens.insert(dest, operands.len());
                    }
                }
                Rvalue::Len(src) => {
                    let base = place_local(src).or_else(|| deref_of_local(src));
                    if cx.single_def(dest)
                        && let Some(n) = base.and_then(|l| cx.array_lens.get(&l).copied())
                    {
                        cx.const_locals.insert(dest, n);
                    }
                }
                Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                    let base = place_local(src).or_else(|| deref_of_local(src));
                    if cx.single_def(dest)
                        && let Some(n) = base.and_then(|l| cx.array_lens.get(&l).copied())
                    {
                        cx.array_lens.insert(dest, n);
                    }
                }
                // Cast / UnaryOp may change the value (narrowing, negation,
                // bit-not). `constfold.fold_op_list` evaluates them; this
                // pass does not, so the fact is dropped.
                Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => {
                    if cx.single_def(dest)
                        && let Some((pair, 1)) = tuple_field_of_local(src)
                        && let Some(n) = cx.array_lens.get(&pair).copied()
                    {
                        cx.const_locals.insert(dest, n);
                    }
                }
                _ => {}
            }
            let special = match rvalue {
                Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                    let guard = place_local(src)
                        .and_then(|l| match cx.specials.get(&l) {
                            Some(Special::Guard { .. }) => Some(l),
                            _ => None,
                        })
                        .or_else(|| {
                            deref_of_local(src).and_then(|l| match cx.specials.get(&l) {
                                Some(Special::Alias(g)) => Some(*g),
                                _ => None,
                            })
                        });
                    if let Some(g) = guard {
                        Some(Special::Alias(g))
                    } else {
                        let from_local = |l: usize| match cx.specials.get(&l) {
                            Some(Special::SlotHandle) => Some(Special::SlotHandle),
                            Some(Special::ReloadedRoot) => Some(Special::ReloadedRoot),
                            _ => None,
                        };
                        place_local(src)
                            .and_then(from_local)
                            .or_else(|| deref_of_local(src).and_then(from_local))
                    }
                }
                Rvalue::Use(op, _) => match op {
                    Operand::Copy(src) | Operand::Move(src) => {
                        if let Some(l) = place_local(src) {
                            if l != dest {
                                cx.copy_of.insert(dest, l);
                            }
                            if cx.single_def(dest) {
                                if let Some(n) = cx.const_locals.get(&l).copied() {
                                    cx.const_locals.insert(dest, n);
                                }
                                if let Some(n) = cx.array_lens.get(&l).copied() {
                                    cx.array_lens.insert(dest, n);
                                }
                            }
                            match cx.specials.get(&l).copied() {
                                Some(Special::Index { k, relative, floor }) => {
                                    Some(Special::Index { k, relative, floor })
                                }
                                Some(Special::Alias(g)) => Some(Special::Alias(g)),
                                Some(Special::Guard { depth, skew }) => {
                                    Some(Special::Guard { depth, skew })
                                }
                                Some(Special::SliceBase { slice_local }) => {
                                    Some(Special::SliceBase { slice_local })
                                }
                                Some(Special::SliceIndex { slice_local, k }) => {
                                    Some(Special::SliceIndex { slice_local, k })
                                }
                                Some(Special::SliceIndexPair { slice_local, k }) => {
                                    Some(Special::SliceIndexPair { slice_local, k })
                                }
                                Some(Special::SliceRuntimeIndex { slice_local, index }) => {
                                    Some(Special::SliceRuntimeIndex { slice_local, index })
                                }
                                Some(Special::SliceRuntimeIndexPair { slice_local, index }) => {
                                    Some(Special::SliceRuntimeIndexPair { slice_local, index })
                                }
                                Some(Special::SlotHandle) => Some(Special::SlotHandle),
                                Some(Special::ReloadedRoot) => Some(Special::ReloadedRoot),
                                _ => None,
                            }
                        } else if let Some((base, field)) = tuple_field_of_local(src) {
                            match (field, cx.specials.get(&base).copied()) {
                                (0, Some(Special::IndexPair { k, relative, floor })) => {
                                    Some(Special::Index { k, relative, floor })
                                }
                                (0, Some(Special::SliceIndexPair { slice_local, k })) => {
                                    Some(Special::SliceIndex { slice_local, k })
                                }
                                (
                                    0,
                                    Some(Special::SliceRuntimeIndexPair { slice_local, index }),
                                ) => Some(Special::SliceRuntimeIndex { slice_local, index }),
                                (0, Some(Special::Guard { depth, .. })) => Some(Special::Index {
                                    k: depth,
                                    relative: false,
                                    floor: 0,
                                }),
                                (0, Some(Special::Index { k, relative, floor })) => {
                                    Some(Special::Index { k, relative, floor })
                                }
                                (0, Some(Special::ReloadedRoot)) => Some(Special::ReloadedRoot),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    }
                    Operand::Const(_) => {
                        if cx.single_def(dest)
                            && let Some(n) = const_usize(op, llbc)
                        {
                            cx.const_locals.insert(dest, n);
                        }
                        None
                    }
                },
                Rvalue::UnaryOp(op, operand) if op.get("Cast").is_some() => {
                    match operand_local(operand).and_then(|l| cx.specials.get(&l).copied()) {
                        Some(Special::ReloadedRoot) => Some(Special::ReloadedRoot),
                        Some(Special::Index { k, relative, floor }) => {
                            Some(Special::Index { k, relative, floor })
                        }
                        _ => None,
                    }
                }
                Rvalue::Cast(_, operand, _) => {
                    match operand_local(operand).and_then(|l| cx.specials.get(&l).copied()) {
                        Some(Special::ReloadedRoot) => Some(Special::ReloadedRoot),
                        Some(Special::Index { k, relative, floor }) => {
                            Some(Special::Index { k, relative, floor })
                        }
                        _ => None,
                    }
                }
                Rvalue::BinaryOp(op, lhs, rhs) => match binop_is_index_arith(op) {
                    Some(arith) => {
                        let spec_of = |o: &Operand| {
                            operand_local(o).and_then(|l| cx.specials.get(&l).copied())
                        };
                        let const_addend = |other: &Operand| {
                            const_usize(other, llbc).or_else(|| {
                                operand_local(other).and_then(|l| cx.const_locals.get(&l).copied())
                            })
                        };
                        let slice_add = |spec: Option<Special>, other: &Operand, checked: bool| {
                            let c = const_addend(other)?;
                            match spec {
                                Some(Special::SliceBase { slice_local }) => Some(if checked {
                                    Special::SliceIndexPair { slice_local, k: c }
                                } else {
                                    Special::SliceIndex { slice_local, k: c }
                                }),
                                Some(Special::SliceIndex { slice_local, k }) => {
                                    let k = k.checked_add(c)?;
                                    Some(if checked {
                                        Special::SliceIndexPair { slice_local, k }
                                    } else {
                                        Special::SliceIndex { slice_local, k }
                                    })
                                }
                                _ => None,
                            }
                        };
                        if let Some(special) = match arith {
                            IndexArith::Add { checked } => slice_add(spec_of(lhs), rhs, checked)
                                .or_else(|| slice_add(spec_of(rhs), lhs, checked)),
                            IndexArith::Sub { .. } => None,
                        } {
                            Some(special)
                        } else if matches!(arith, IndexArith::Add { .. })
                            && let Some(slice_local) = spec_of(lhs)
                                .and_then(slice_of_special)
                                .or_else(|| spec_of(rhs).and_then(slice_of_special))
                            && {
                                let other = if spec_of(lhs).and_then(slice_of_special).is_some() {
                                    rhs
                                } else {
                                    lhs
                                };
                                slice_addend_is_computed(other, cx.stmt_assigned)
                            }
                        {
                            // Non-const `base + i` of a leftover slice
                            // (`do_call` n>1, `try_new` live-tail) when `i`
                            // is a local this body assigned. Dest Const 0
                            // so `base + i` names element `i`. An unassigned
                            // addend (return place, parameter) stays
                            // `index-not-static` unless SliceRuntimeIndex
                            // takes it. A `const` item rustc spells as
                            // `Copy(Global)` is the same shape
                            // (`FrameBox::new` `inputs + FRAME_BOX_DEBUG_INPUT`).
                            Some(if matches!(arith, IndexArith::Add { checked: true }) {
                                Special::SliceIndexPair { slice_local, k: 0 }
                            } else {
                                Special::SliceIndex { slice_local, k: 0 }
                            })
                        } else if let Some(special) = match (arith, spec_of(lhs)) {
                            // Field / local Vec `base + i` that leftover
                            // dest-Const-0 does not take (CALL_KW binder
                            // `pin_roots(&self.arguments_w)`): the addend
                            // is the element index local.
                            (
                                IndexArith::Add { checked: false },
                                Some(Special::SliceBase { slice_local }),
                            ) => operand_local(rhs)
                                .map(|index| Special::SliceRuntimeIndex { slice_local, index }),
                            (
                                IndexArith::Add { checked: true },
                                Some(Special::SliceBase { slice_local }),
                            ) => operand_local(rhs)
                                .map(|index| Special::SliceRuntimeIndexPair { slice_local, index }),
                            (
                                IndexArith::Sub { checked: false },
                                Some(Special::SliceBase { slice_local }),
                            ) => const_usize(rhs, llbc).and_then(|c| {
                                0usize
                                    .checked_sub(c)
                                    .map(|k| Special::SliceIndex { slice_local, k })
                            }),
                            (
                                IndexArith::Sub { checked: true },
                                Some(Special::SliceBase { slice_local }),
                            ) => const_usize(rhs, llbc).and_then(|c| {
                                0usize
                                    .checked_sub(c)
                                    .map(|k| Special::SliceIndexPair { slice_local, k })
                            }),
                            (
                                IndexArith::Sub { checked: false },
                                Some(Special::SliceIndex { slice_local, k }),
                            ) => const_usize(rhs, llbc).and_then(|c| {
                                k.checked_sub(c)
                                    .map(|n| Special::SliceIndex { slice_local, k: n })
                            }),
                            (
                                IndexArith::Sub { checked: true },
                                Some(Special::SliceIndex { slice_local, k }),
                            ) => const_usize(rhs, llbc).and_then(|c| {
                                k.checked_sub(c)
                                    .map(|n| Special::SliceIndexPair { slice_local, k: n })
                            }),
                            _ => None,
                        } {
                            Some(special)
                        } else {
                            let index_of = |o: &Operand| match spec_of(o) {
                                Some(
                                    Special::Index { k, relative, floor }
                                    | Special::IndexPair { k, relative, floor },
                                ) => Some((k, relative, floor)),
                                _ => None,
                            };
                            // `len + k` and `len - k` are compile-time offsets
                            // from the depth at the Len/Base. `zip_two_tuple_next`
                            // names a just-pinned slot as `shadow_stack_len() - 1`.
                            let offset = match (arith, index_of(lhs), index_of(rhs)) {
                                (IndexArith::Add { checked }, Some((k, relative, floor)), None) => {
                                    const_addend(rhs).map(|c| (k + c, checked, relative, floor))
                                }
                                (IndexArith::Add { checked }, None, Some((k, relative, floor))) => {
                                    const_addend(lhs).map(|c| (k + c, checked, relative, floor))
                                }
                                (IndexArith::Sub { checked }, Some((k, relative, floor)), None) => {
                                    const_addend(rhs).and_then(|c| {
                                        k.checked_sub(c).map(|n| (n, checked, relative, floor))
                                    })
                                }
                                _ => None,
                            };
                            offset.map(|(k, checked, relative, floor)| {
                                Special::index(k, relative, floor, checked)
                            })
                        }
                    }
                    None => None,
                },
                _ => None,
            };
            if let Some(special) = special {
                match special {
                    Special::SliceRuntimeIndex { index, .. }
                    | Special::SliceRuntimeIndexPair { index, .. } => {
                        if cx.index_assign_counts.get(index).copied().unwrap_or(0) > 1 {
                            return Err("slice-index-reassigned".into());
                        }
                    }
                    _ => {}
                }
                cx.bind(dest, special)?;
                // A ReloadedRoot copy/cast without a function-wide source
                // must keep the original rvalue (the reload dest). Removing
                // it leaves the dest uninitialised on this path.
                if matches!(special, Special::ReloadedRoot)
                    && cx.plan.as_ref().is_none_or(|p| p.reload_src.is_none())
                {
                    continue;
                }
                // Slice bases stay assigned (`dest = 0`) and their `base + k`
                // arithmetic is kept, so dummy-`k == 0` Get can use that
                // dest as the runtime element index. Guard / Alias / Index
                // defs are stripped.
                if !is_slice_special(special) {
                    cx.record_removed(bb, si);
                }
                if cx.emit()
                    && let Some(dest_json) = stmt.kind_value().get("Assign").and_then(|a| a.get(0))
                {
                    if matches!(special, Special::SlotHandle)
                        && let Some(ty) = dest_json.get("ty")
                    {
                        cx.insert_after(
                            (bb, si),
                            vec![assign_json(dest_json.clone(), zero_use(ty))],
                        );
                    } else if matches!(special, Special::ReloadedRoot)
                        && let Some(src) = cx.plan.as_ref().and_then(|p| p.reload_src.clone())
                    {
                        cx.insert_after(
                            (bb, si),
                            vec![assign_json(
                                dest_json.clone(),
                                json!({ "Use": [src, "Yes"] }),
                            )],
                        );
                    }
                }
            }
        }
        let term_json = block.terminator.kind_value();
        match block.term_ref(llbc) {
            Ok(TermKind::Call { call, target, .. }) => {
                if let Some(dest) = place_local(&call.dest) {
                    cx.note_local_assign(dest);
                }
                // A closure whose body is `shadow_stack_get` of a captured
                // index (or `captured + const`) is a Get of that slot.
                // `RootBracketPlan.capture_temps` already answers this at
                // lowering; the codewriter must not see the bracket
                // (`gctransform` `push_roots` runs after `make_jitcodes`).
                // Peel before `look_through`: that classifier paints the
                // same body as `Leaf::Get` of wrapper arg 0, whose call-site
                // arg 0 is the receiver, not the captured index.
                if let Some((answer, carriers)) = try_slot_getter_call(
                    body,
                    llbc,
                    call,
                    &cx.specials,
                    &cx.stmt_assigned,
                    cx.call_dests,
                    cx.forward_blocks,
                    cx.getter_cache,
                ) {
                    let dest_json = &term_json["Call"]["dest"];
                    let stmts = match answer {
                        GetterAnswer::Scalar { k, relative, floor } => {
                            cx.check_slot_read(k, relative, floor, depth, lo, false)?;
                            if !cx.emit() {
                                cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                                continue;
                            }
                            let ty = cx.slot_ty_at(k).ok_or("get-before-any-pin")?;
                            vec![assign_json(
                                dest_json.clone(),
                                json!({ "Use": [{ "Read": local_place_json(cx.slot_local(k), &ty) }, "Yes"] }),
                            )]
                        }
                        GetterAnswer::Slice { slice_local, k } => {
                            if cx.emit() && open == 0 {
                                return Err("get-above-depth".into());
                            }
                            if !cx.emit() {
                                cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                                continue;
                            }
                            vec![assign_json(
                                dest_json.clone(),
                                slice_elem_use(body, slice_local, dest_json, k)?,
                            )]
                        }
                    };
                    cx.record_term(bb, *target, stmts);
                    cx.getter_bbs.insert(bb);
                    for local in carriers {
                        cx.capture_temps.insert(local);
                    }
                    cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                    continue;
                }
                // The getter did not peel to a slot. Keeping the call
                // after the bracket is gone would read a stack this
                // body no longer pushes (`push_roots` / `pop_roots`
                // are not in the jitcode).
                if call_is_root_slot_getter(call, llbc, cx.getter_cache) {
                    if crate::decline::enabled() {
                        eprintln!(
                            "[erase] slot-getter-did-not-peel {}",
                            callee_path(call, llbc).as_deref().unwrap_or("")
                        );
                    }
                    return Err("calls-stack-sensitive-fn".into());
                }
                let Some(&(leaf, method)) = classified.get(&bb) else {
                    if let Some((d, _)) = mem_drop_guard(call, llbc, &cx.specials) {
                        if d > depth {
                            // Drop flag: this path did not open the guard
                            // (`funccall_flat_from_args` nargs arm copies a
                            // Conditional Drop of a nested `_scope` opened on
                            // a deeper arm). Erase the Call; do not rewind.
                            // Forget the key so a later join does not see a
                            // nested pin-count the short arm never held.
                            cx.forget_closed_guards(d);
                            cx.record_term(bb, *target, Vec::new());
                            cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                            continue;
                        }
                        cx.forget_closed_guards(d);
                        apply_rewind(&mut depth, &mut lo, &mut rel, d, &mut open);
                        cx.record_term(bb, *target, Vec::new());
                        cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                        continue;
                    }
                    // Observes at Known(0) reads the caller's slots.
                    // Inside our Open the callee reads our pins, which
                    // become slot locals (`eval_slice_index` / `getindex_w`).
                    if call_is_anchor_identity(call, llbc) {
                        cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                        continue;
                    }
                    // A cached-slot-only body never publishes, so the
                    // callee still sees the real stack; the reload
                    // answers the held frame.
                    if cx.publishes {
                        let effect =
                            resolved_callee_effect(call, llbc, &|id| callee_effect_of(llbc, id));
                        if open > 0
                            && effect.refuses_erase()
                            && !callee_leftover_is_owned_scope(
                                call,
                                llbc,
                                cx.root_stack,
                                cx.owned_scope_locals,
                            )
                        {
                            if crate::decline::enabled() {
                                eprintln!(
                                    "[erase] calls-stack-sensitive-fn {} as {}",
                                    callee_path(call, llbc).as_deref().unwrap_or(""),
                                    effect.as_str()
                                );
                            }
                            return Err("calls-stack-sensitive-fn".into());
                        }
                        if effect.observes && depth == 0 {
                            if crate::decline::enabled() {
                                eprintln!(
                                    "[erase] observes-at-entry {} as {}",
                                    callee_path(call, llbc).as_deref().unwrap_or(""),
                                    effect.as_str()
                                );
                            }
                            return Err("calls-stack-sensitive-fn".into());
                        }
                    }
                    cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                    continue;
                };
                let args_json = &term_json["Call"]["call"]["args"];
                let dest_json = &term_json["Call"]["dest"];
                let dest = place_local(&call.dest);
                let arg0 = usize::from(method);
                let guard = if method {
                    let receiver = call.args.first().and_then(operand_local);
                    match receiver.and_then(|l| cx.specials.get(&l).map(|s| (l, s))) {
                        Some((_, Special::Alias(g))) => Some(*g),
                        Some((l, Special::Guard { .. })) => Some(l),
                        Some((_, Special::SlotHandle)) => None,
                        Some((_, Special::Index { .. })) => None,
                        _ => return Err("receiver-not-a-guard-borrow".into()),
                    }
                } else {
                    None
                };
                let mut stmts = Vec::new();
                match leaf {
                    Leaf::Open | Leaf::ItemsOpen => {
                        let dest = dest.ok_or("guard-dest-projected")?;
                        cx.bind(
                            dest,
                            Special::Guard {
                                depth,
                                skew: depth - lo,
                            },
                        )?;
                        open += 1;
                        cx.note_guard_pins(dest, GuardPins::Exact(0));
                    }
                    Leaf::GuardNew => {
                        let dest = dest.ok_or("guard-dest-projected")?;
                        cx.bind(
                            dest,
                            Special::Guard {
                                depth,
                                skew: depth - lo,
                            },
                        )?;
                        let obj = args_json.get(0).ok_or("pin-value-untyped")?;
                        let ty = operand_json_ty(obj).ok_or("pin-value-untyped")?;
                        cx.ensure_slot_ty(ty.clone());
                        cx.record_slot_ty(depth, &ty, bb)?;
                        if cx.emit() {
                            stmts.push(assign_json(
                                local_place_json(cx.slot_local(depth), &ty),
                                json!({ "Use": [copy_operand_json(obj), "Yes"] }),
                            ));
                        }
                        let extra = if let Some(n) = dict_guard_arity_extra_of(call, llbc) {
                            for i in 0..n {
                                let element = args_json.get(1 + i).ok_or("pin-value-untyped")?;
                                let ty = operand_json_ty(element).ok_or("pin-value-untyped")?;
                                cx.ensure_slot_ty(ty.clone());
                                cx.record_slot_ty(depth + 1 + i, &ty, bb)?;
                                if cx.emit() {
                                    stmts.push(assign_json(
                                        local_place_json(cx.slot_local(depth + 1 + i), &ty),
                                        json!({ "Use": [copy_operand_json(element), "Yes"] }),
                                    ));
                                }
                            }
                            n
                        } else {
                            match call.args.get(1).and_then(operand_local) {
                                Some(slice) => {
                                    let (agg_si, operands) =
                                        resolve_published_array(block, Some(slice))
                                            .ok_or("publish-array-unresolved")?;
                                    let mut inserted = Vec::new();
                                    for (i, element) in operands.iter().enumerate() {
                                        let ty = operand_json_ty(element)
                                            .ok_or("publish-element-untyped")?;
                                        cx.ensure_slot_ty(ty.clone());
                                        cx.record_slot_ty(depth + 1 + i, &ty, bb)?;
                                        inserted.push(assign_json(
                                            local_place_json(cx.slot_local(depth + 1 + i), &ty),
                                            json!({ "Use": [copy_operand_json(element), "Yes"] }),
                                        ));
                                    }
                                    cx.insert_after((bb, agg_si), inserted);
                                    operands.len()
                                }
                                None => 0,
                            }
                        };
                        pin_depth(&mut depth, &mut lo, 1 + extra);
                        cx.bump_slot_count(depth);
                        open += 1;
                        cx.note_guard_pins(dest, GuardPins::Exact(1 + extra));
                    }
                    Leaf::Close | Leaf::ItemsClose => {
                        let (d, _) = if let Some(g) = guard {
                            cx.guard_open(g)?
                        } else {
                            call.args
                                .first()
                                .and_then(operand_local)
                                .and_then(|l| special_open_guard(&cx.specials, l))
                                .ok_or("close-without-guard")?
                        };
                        if d > depth {
                            return Err("close-above-depth".into());
                        }
                        cx.forget_closed_guards(d);
                        apply_rewind(&mut depth, &mut lo, &mut rel, d, &mut open);
                    }
                    Leaf::Base => {
                        let (d, _) = cx.guard_open(guard.ok_or("base-without-guard")?)?;
                        cx.bind(
                            dest.ok_or("index-dest-projected")?,
                            Special::Index {
                                k: d,
                                relative: false,
                                floor: 0,
                            },
                        )?;
                    }
                    Leaf::Len => {
                        cx.bind(
                            dest.ok_or("index-dest-projected")?,
                            Special::Index {
                                k: depth,
                                relative: true,
                                floor: rel,
                            },
                        )?;
                    }
                    Leaf::Pin | Leaf::ItemsPush => {
                        let value = &args_json[arg0];
                        let ty = value
                            .as_object()
                            .and_then(|m| m.values().next())
                            .and_then(|p| p.get("ty"))
                            .cloned()
                            .ok_or("pin-value-untyped")?;
                        cx.ensure_slot_ty(ty.clone());
                        cx.record_slot_ty(depth, &ty, bb)?;
                        if cx.emit() {
                            let copied = copy_operand_json(value);
                            stmts.push(assign_json(
                                local_place_json(cx.slot_local(depth), &ty),
                                json!({ "Use": [copied.clone(), "Yes"] }),
                            ));
                            // `pin_root` answers the value; `RootedItems::push`
                            // answers `()`. Copy dest only when it is the value.
                            if dest_json.get("ty") == Some(&ty) {
                                stmts.push(assign_json(
                                    dest_json.clone(),
                                    json!({ "Use": [copied, "Yes"] }),
                                ));
                            }
                        }
                        pin_depth(&mut depth, &mut lo, 1);
                        cx.bump_slot_count(depth);
                        if let Some(g) = guard {
                            cx.bump_guard_pins(g);
                        }
                    }
                    Leaf::Publish => {
                        let slice = call.args.get(arg0).and_then(operand_local);
                        // Same-block array first; then an aggregate in a
                        // dominating predecessor (`pin_roots_slice_values`
                        // shape); then an incoming `&[PyObjectRef]`
                        // (`pin_roots_incoming_slice`). `gctransform`
                        // `push_roots` runs after `make_jitcodes`.
                        if let Some((agg_bb, agg_si, operands)) =
                            resolve_published_array(block, slice)
                                .map(|(si, ops)| (bb, si, ops))
                                .or_else(|| {
                                    resolve_published_array_in_body(
                                        body,
                                        slice,
                                        &cx.stmt_assigned,
                                        cx.forward_blocks,
                                    )
                                })
                        {
                            let mut inserted = Vec::new();
                            for (i, element) in operands.iter().enumerate() {
                                let ty = element
                                    .as_object()
                                    .and_then(|m| m.values().next())
                                    .and_then(|p| p.get("ty"))
                                    .cloned()
                                    .ok_or("publish-element-untyped")?;
                                cx.ensure_slot_ty(ty.clone());
                                cx.record_slot_ty(depth + i, &ty, bb)?;
                                inserted.push(assign_json(
                                    local_place_json(cx.slot_local(depth + i), &ty),
                                    json!({ "Use": [copy_operand_json(element), "Yes"] }),
                                ));
                            }
                            cx.insert_after((agg_bb, agg_si), inserted);
                            if let Some(dest) = dest {
                                cx.bind(
                                    dest,
                                    Special::Index {
                                        k: depth,
                                        relative: false,
                                        floor: 0,
                                    },
                                )?;
                            }
                            pin_depth(&mut depth, &mut lo, operands.len());
                            cx.bump_slot_count(depth);
                        } else if let Some((slice_local, _)) = slice.and_then(|s| {
                            super::pin_roots_incoming_slice(
                                body,
                                s,
                                &cx.stmt_assigned,
                                cx.forward_blocks,
                            )
                        }) {
                            if let Some(dest) = dest {
                                cx.bind(dest, Special::SliceBase { slice_local })?;
                            }
                            if cx.emit() {
                                cx.published_slice_sites.push(PublishedSliceSite {
                                    slice: slice_local,
                                    succ: *target as usize,
                                });
                                stmts.push(assign_json(
                                    dest_json.clone(),
                                    json!({ "Use": [{ "Const": [{ "Integer": { "Unsigned": ["Usize", "0"] } }, dest_json["ty"].clone()] }, "Yes"] }),
                                ));
                            }
                        } else if let Some(slice_local) =
                            leftover_published_slice(body, block, slice, llbc)
                        {
                            // Body-built slice (`try_new` `Vec`, `FrameBox::new`
                            // published array phi): `get(base + k)` is
                            // `getarrayitem` of that list. Dest Const 0 so a
                            // later `base + i` names element `i`.
                            if let Some(dest) = dest {
                                cx.bind(dest, Special::SliceBase { slice_local })?;
                            }
                            if cx.emit() {
                                cx.published_slice_sites.push(PublishedSliceSite {
                                    slice: slice_local,
                                    succ: *target as usize,
                                });
                                stmts.push(assign_json(
                                    dest_json.clone(),
                                    json!({ "Use": [{ "Const": [{ "Integer": { "Unsigned": ["Usize", "0"] } }, dest_json["ty"].clone()] }, "Yes"] }),
                                ));
                            }
                        } else if let Some(slice_local) =
                            resolve_published_slice_local(block, slice)
                        {
                            // Field / local Vec slice in this block (CALL_KW
                            // binder `pin_roots(&self.arguments_w)`). Incoming
                            // params are the `pin_roots_incoming_slice` arm.
                            if let Some(dest) = dest {
                                cx.bind(dest, Special::SliceBase { slice_local })?;
                            }
                            if cx.emit() {
                                cx.published_slice_sites.push(PublishedSliceSite {
                                    slice: slice_local,
                                    succ: *target as usize,
                                });
                                stmts.push(assign_json(
                                    dest_json.clone(),
                                    json!({ "Use": [{ "Const": [{ "Integer": { "Unsigned": ["Usize", "0"] } }, dest_json["ty"].clone()] }, "Yes"] }),
                                ));
                            }
                        } else {
                            return Err("publish-array-unresolved".into());
                        }
                    }
                    Leaf::ItemsLen | Leaf::ItemsIsEmpty => {
                        let g = guard.ok_or("items-count-without-guard")?;
                        let n = cx
                            .pin_count
                            .get(&g)
                            .copied()
                            .and_then(GuardPins::exact)
                            .ok_or("items-count-not-static")?;
                        dest.ok_or("index-dest-projected")?;
                        if cx.emit() {
                            let ty = dest_json["ty"].clone();
                            let lit = if matches!(leaf, Leaf::ItemsLen) {
                                json!({ "Integer": { "Unsigned": ["Usize", n.to_string()] } })
                            } else {
                                json!({ "Bool": n == 0 })
                            };
                            stmts.push(assign_json(
                                dest_json.clone(),
                                json!({ "Use": [{ "Const": [lit, ty] }, "Yes"] }),
                            ));
                        }
                    }
                    Leaf::Normalize | Leaf::ItemsNop | Leaf::PinIfOwned => {}
                    Leaf::NormalizeMoved | Leaf::RootsMoved => {
                        if cx.emit() {
                            // An erased slot of a published list is that
                            // list's own item, so the two sides of the
                            // comparison are one value. Any other pair is a
                            // real comparison and keeps the bracket.
                            if leaf == Leaf::RootsMoved {
                                let slice = list_compared_with_its_own_slots(
                                    body,
                                    cx.llbc,
                                    cx.forward_blocks,
                                    cx.specials,
                                    &call.args,
                                )?;
                                cx.roots_moved_sites.push(SliceRestoreSite { slice, bb });
                            }
                            let ty = dest_json["ty"].clone();
                            stmts.push(assign_json(
                                dest_json.clone(),
                                json!({ "Use": [{ "Const": [{ "Bool": false }, ty] }, "Yes"] }),
                            ));
                        }
                    }
                    Leaf::RawGet if cx.raw_value.is_operand(call.args.get(arg0)) => {
                        if cx.emit() {
                            let src = args_json.get(arg0).ok_or("pin-value-untyped")?;
                            let mut dest = dest_json.clone();
                            if let Some(ty) = cx.raw_value.gc_ty.as_ref() {
                                dest["ty"] = ty.clone();
                            }
                            let rvalue = value_replace_rvalue(&dest, src, cx.llbc);
                            stmts.push(assign_json(dest, rvalue));
                        }
                        cx.record_term(bb, *target, stmts);
                        cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                        continue;
                    }
                    Leaf::RawGet | Leaf::Get => {
                        let index_local = call.args.get(arg0).and_then(operand_local);
                        match index_local.and_then(|l| cx.specials.get(&l).copied()) {
                            Some(
                                Special::Index { k, relative, floor }
                                | Special::IndexPair { k, relative, floor },
                            ) => {
                                cx.check_slot_read(k, relative, floor, depth, lo, false)?;
                                if cx.emit() {
                                    let ty = cx.slot_ty_at(k).ok_or("get-before-any-pin")?;
                                    stmts.push(assign_json(
                                        dest_json.clone(),
                                        json!({ "Use": [{ "Read": local_place_json(cx.slot_local(k), &ty) }, "Yes"] }),
                                    ));
                                }
                            }
                            Some(Special::SliceBase { slice_local }) => {
                                if cx.emit() && open == 0 {
                                    return Err("get-above-depth".into());
                                }
                                if cx.emit() {
                                    stmts.push(assign_json(
                                        dest_json.clone(),
                                        slice_elem_use(body, slice_local, dest_json, 0)?,
                                    ));
                                }
                            }
                            Some(
                                Special::SliceIndex { slice_local, k }
                                | Special::SliceIndexPair { slice_local, k },
                            ) => {
                                if cx.emit() && open == 0 {
                                    return Err("get-above-depth".into());
                                }
                                if cx.emit() {
                                    // Dummy k from leftover-slice `base + i`,
                                    // or compile-time `base + 0`. Publish dest
                                    // is 0, so this operand is the element
                                    // index.
                                    let rvalue = if k == 0 {
                                        slice_index_use(
                                            body,
                                            slice_local,
                                            dest_json,
                                            copy_operand_json(&args_json[arg0]),
                                        )?
                                    } else {
                                        slice_elem_use(body, slice_local, dest_json, k)?
                                    };
                                    stmts.push(assign_json(dest_json.clone(), rvalue));
                                }
                            }
                            Some(
                                Special::SliceRuntimeIndex { slice_local, index }
                                | Special::SliceRuntimeIndexPair { slice_local, index },
                            ) => {
                                // A runtime slice index is `slice[i]`. The
                                // index local has to be a value the body
                                // defined (param, Assign, call dest, or a
                                // folded const). An unassigned local — the
                                // return place used as an addend — is not
                                // an index (`index-not-static`).
                                if !runtime_slice_index_defined(
                                    body,
                                    index,
                                    cx.stmt_assigned,
                                    cx.call_dests,
                                    cx.const_locals,
                                ) {
                                    return Err("index-not-static".into());
                                }
                                if cx.emit() && open == 0 {
                                    return Err("get-above-depth".into());
                                }
                                if cx.emit() {
                                    stmts.push(assign_json(
                                        dest_json.clone(),
                                        slice_elem_use_runtime(
                                            body,
                                            slice_local,
                                            dest_json,
                                            index,
                                        )?,
                                    ));
                                }
                            }
                            _ => return Err("index-not-static".into()),
                        }
                    }
                    Leaf::GuardRoot => {
                        let (d, _) = cx.guard_open(guard.ok_or("receiver-not-a-guard-borrow")?)?;
                        let k = call
                            .args
                            .get(1)
                            .and_then(|op| {
                                const_usize(op, llbc).or_else(|| {
                                    operand_local(op).and_then(|l| cx.const_locals.get(&l).copied())
                                })
                            })
                            .ok_or("index-not-static")?;
                        let slot = d.checked_add(k).ok_or("get-above-depth")?;
                        cx.check_slot_read(slot, false, 0, depth, lo, false)?;
                        if cx.emit() {
                            let ty = cx.slot_ty_at(slot).ok_or("get-before-any-pin")?;
                            stmts.push(assign_json(
                                dest_json.clone(),
                                json!({ "Use": [{ "Read": local_place_json(cx.slot_local(slot), &ty) }, "Yes"] }),
                            ));
                        }
                    }
                    Leaf::ItemsGet => {
                        if let Some(index_op) = call.args.get(arg0) {
                            // `RootedItems::get(i)`: `i` is an offset from the
                            // set's open depth (`gc_roots.rs` `RootedItems::get`).
                            let rel = const_usize(index_op, llbc)
                                .or_else(|| {
                                    operand_local(index_op)
                                        .and_then(|l| cx.const_locals.get(&l).copied())
                                })
                                .ok_or("index-not-static")?;
                            let g = guard.ok_or("get-without-guard")?;
                            let (d, _) = cx.guard_open(g)?;
                            let pins = cx.pin_count.get(&g).map(|p| p.count()).unwrap_or(0);
                            if rel >= pins {
                                return Err("get-out-of-set".into());
                            }
                            let slot = d.checked_add(rel).ok_or("get-above-depth")?;
                            cx.check_slot_read(slot, false, 0, depth, lo, false)?;
                            if cx.emit() {
                                let ty = cx.slot_ty_at(slot).ok_or("get-before-any-pin")?;
                                stmts.push(assign_json(
                                    dest_json.clone(),
                                    json!({ "Use": [{ "Read": local_place_json(cx.slot_local(slot), &ty) }, "Yes"] }),
                                ));
                            }
                        } else {
                            // `take` has no index. Exact pin count becomes a
                            // fixed object array of the slot locals
                            // (`rlist.py` `ll_newlist` / `do_fixed_newlist`).
                            let g = guard.ok_or("get-without-guard")?;
                            let (d, _) = cx.guard_open(g)?;
                            let n = cx
                                .pin_count
                                .get(&g)
                                .copied()
                                .and_then(GuardPins::exact)
                                .ok_or("items-count-not-static")?;
                            if n == 0 {
                                return Err("take-empty".into());
                            }
                            let dest_local = dest.ok_or("index-dest-projected")?;
                            let mut operands = Vec::with_capacity(n);
                            let mut elem_ty = None;
                            for i in 0..n {
                                let slot = d.checked_add(i).ok_or("get-above-depth")?;
                                cx.check_slot_read(slot, false, 0, depth, lo, false)?;
                                if cx.emit() {
                                    let ty = cx.slot_ty_at(slot).ok_or("get-before-any-pin")?;
                                    if elem_ty.is_none() {
                                        elem_ty = Some(ty.clone());
                                    }
                                    operands.push(json!({
                                        "Read": local_place_json(cx.slot_local(slot), &ty)
                                    }));
                                }
                            }
                            if cx.emit() {
                                let elem_ty = elem_ty.ok_or("get-before-any-pin")?;
                                let array_ty = fixed_array_ty_json(&elem_ty, n);
                                let mut dest_place = dest_json.clone();
                                dest_place["ty"] = array_ty.clone();
                                stmts.push(assign_json(
                                    dest_place,
                                    json!({ "Aggregate": [array_ty.clone(), operands] }),
                                ));
                                cx.note_retype(dest_local, array_ty);
                            }
                        }
                    }
                    Leaf::Set => {
                        if let Some(mut src) = slice_src(&cx.specials, call.args.get(arg0)) {
                            // Leftover dummy-k `base + i` is `SliceIndex { k: 0 }`
                            // so Get can use that dest as the index. Set of
                            // that dest is `slice[i] = v`: `match_signature`
                            // mirrors `shadow_stack_set(scope_base + i, v)`
                            // with `scope_w[i] = v`. A compile-time `base + 0`
                            // keeps `Const(0)`.
                            if matches!(src.offset, SliceOff::Const(0))
                                && let Some(dest) = call.args.get(arg0).and_then(operand_local)
                                && let Some(index) = leftover_dummy_k_index(
                                    body,
                                    dest,
                                    &cx.specials,
                                    cx.const_locals,
                                    llbc,
                                )
                            {
                                if cx.index_assign_counts.get(index).copied().unwrap_or(0) > 1 {
                                    return Err("slice-index-reassigned".into());
                                }
                                src.offset = SliceOff::Local(index);
                            }
                            if cx.emit() {
                                cx.slice_set_sites.push(SliceSetSite {
                                    bb,
                                    succ: *target as usize,
                                    slice: src.slice,
                                    offset: src.offset,
                                    value_local: call.args.get(arg0 + 1).and_then(operand_local),
                                });
                                // The mirrored `slice[i] = v` is the write
                                // (`find_mirror_store`): it keeps its own
                                // bounds check (`rlist.py`
                                // `ll_setitem_nonneg`), and nothing between
                                // this Set and that store reads the slice.
                                let value = &args_json[arg0 + 1];
                                let elem_ty = operand_json_ty(value)
                                    .or_else(|| cx.plan.as_ref().and_then(|p| p.slot_ty.clone()))
                                    .ok_or("set-slice-untyped")?;
                                cx.ensure_slot_ty(elem_ty);
                            }
                        } else {
                            let (k, relative, floor) = cx.slot_index_of(call, arg0)?;
                            cx.check_slot_read(k, relative, floor, depth, lo, true)?;
                            if cx.emit() {
                                let ty = cx.slot_ty_at(k).ok_or("set-before-any-pin")?;
                                cx.note_slot_source(k, None, bb);
                                stmts.push(assign_json(
                                    local_place_json(cx.slot_local(k), &ty),
                                    json!({ "Use": [copy_operand_json(&args_json[arg0 + 1]), "Yes"] }),
                                ));
                            }
                        }
                    }
                    Leaf::CopyRange => {
                        let Some(src) = slice_src(&cx.specials, call.args.get(arg0)) else {
                            return Err("unmodeled-stack-op".into());
                        };
                        // Identity only when dest aliases that published
                        // incoming slice at offset 0. `copy_range(base,
                        // &mut other)` is `expand_pop_roots` /
                        // `gc_restore_root` of a distinct buffer.
                        let dest_is_published = matches!(src.offset, SliceOff::Const(0))
                            && call.args.get(arg0 + 1).and_then(operand_local).is_some_and(
                                |dest| {
                                    incoming_slice_root(
                                        body,
                                        dest,
                                        cx.arg_count,
                                        cx.assign_counts,
                                        cx.forward_blocks,
                                    ) == Some(src.slice)
                                },
                            );
                        if !dest_is_published {
                            return Err("copy-range-dest-not-published-slice".into());
                        }
                        if cx.emit() {
                            cx.copy_range_sites.push(SliceRestoreSite {
                                slice: src.slice,
                                bb,
                            });
                        }
                    }
                    Leaf::SlotTop | Leaf::ReloadTop => {
                        if let Some(plan) = cx.plan.as_mut() {
                            plan.had_reload = true;
                        }
                        let dest_ty = dest_json["ty"].clone();
                        if depth > 0 {
                            cx.check_slot_read(depth - 1, true, rel, depth, lo, false)?;
                            if cx.emit() {
                                let ty = cx.slot_ty_at(depth - 1).ok_or("reload-before-any-pin")?;
                                stmts.push(assign_json(
                                    dest_json.clone(),
                                    json!({ "Use": [{ "Read": local_place_json(cx.slot_local(depth - 1), &ty) }, "Yes"] }),
                                ));
                            }
                        } else {
                            let copied = depth0_reload_copy(
                                0,
                                args_json,
                                arg0,
                                &cx.specials,
                                body,
                                cx.plan.as_ref().and_then(|p| p.reload_src.as_ref()),
                                None,
                                cx.n_locals,
                            )?;
                            if cx.emit() {
                                stmts.push(assign_json(
                                    dest_json.clone(),
                                    json!({ "Use": [copied, "Yes"] }),
                                ));
                            }
                        }
                        if let Some(dest) = dest {
                            cx.bind(dest, Special::ReloadedRoot)?;
                            // A single-def dest is a temp (tuple `.0`,
                            // `debug_assert` reload): projections of it
                            // answer the held frame. Publishing that temp
                            // as `reload_src` makes a release-path join
                            // copy a local that is only defined on the
                            // debug edge. A reassigned dest is the live
                            // red; later copies must answer it, not the
                            // Input argument that would stay live across
                            // `jit_merge_point`.
                            if !cx.single_def(dest)
                                && let Some(plan) = cx.plan.as_mut()
                            {
                                plan.reload_src =
                                    Some(json!({ "Read": local_place_json(dest, &dest_ty) }));
                            }
                        }
                    }
                    Leaf::CacheSlot => {}
                    Leaf::ResolveSlot => {
                        if let Some(dest) = dest {
                            cx.bind(dest, Special::SlotHandle)?;
                        }
                        if cx.emit() {
                            stmts.push(assign_json(dest_json.clone(), zero_use(&dest_json["ty"])));
                        }
                    }
                    Leaf::Identity => {
                        if cx.emit() {
                            let src = copy_operand_json(&args_json[arg0]);
                            stmts.push(assign_json(
                                dest_json.clone(),
                                json!({ "Use": [src, "Yes"] }),
                            ));
                        }
                        if let Some(dest) = dest
                            && matches!(
                                call.args
                                    .get(arg0)
                                    .and_then(operand_local)
                                    .and_then(|l| cx.specials.get(&l)),
                                Some(Special::ReloadedRoot)
                            )
                        {
                            cx.bind(dest, Special::ReloadedRoot)?;
                        }
                    }
                    Leaf::PublishArgArray => {
                        let helper = arg_slot_helper(call, llbc, cx.root_stack);
                        let Some(ArgSlotHelper::Publish(projs)) = helper.as_deref() else {
                            return Err("publish-array-unresolved".into());
                        };
                        if let Some(dest) = dest {
                            cx.bind(
                                dest,
                                Special::Index {
                                    k: depth,
                                    relative: false,
                                    floor: 0,
                                },
                            )?;
                        }
                        for proj in projs {
                            let value = caller_arg_proj_operand(args_json, proj, llbc)
                                .ok_or("publish-element-untyped")?;
                            let ty = operand_json_ty(&value)
                                .or_else(|| value.get("Read").and_then(|p| p.get("ty")).cloned())
                                .or_else(|| proj.tys.last().cloned())
                                .ok_or("pin-slice-untyped")?;
                            cx.ensure_slot_ty(ty.clone());
                            let source = cx.caller_field(call, proj);
                            cx.record_slot_write(depth, &ty, source, bb)?;
                            if cx.emit() {
                                stmts.push(assign_json(
                                    local_place_json(cx.slot_local(depth), &ty),
                                    json!({ "Use": [value, "Yes"] }),
                                ));
                            }
                            pin_depth(&mut depth, &mut lo, 1);
                            cx.bump_slot_count(depth);
                        }
                    }
                    Leaf::ReloadArgSlots => {
                        let helper = arg_slot_helper(call, llbc, cx.root_stack);
                        let Some(ArgSlotHelper::Reload { index_arg, slots }) = helper.as_deref()
                        else {
                            return Err("unmodeled-use".into());
                        };
                        let (k, relative, floor) = cx.slot_index_of(call, *index_arg)?;
                        for (offset, proj) in slots {
                            let k = k + offset;
                            cx.check_slot_read(k, relative, floor, depth, lo, false)?;
                            if cx.emit() {
                                // `pop_roots` of the livevar this slot was
                                // written from: nothing moves in a jitcode, so
                                // the field already is that value.
                                let field = cx
                                    .caller_field(call, proj)
                                    .ok_or("reload-field-unresolved")?;
                                cx.reloaded_fields.push((k, field, bb));
                            }
                        }
                    }
                    Leaf::SetArgSlots => {
                        let helper = arg_slot_helper(call, llbc, cx.root_stack);
                        let Some(ArgSlotHelper::Set { index_arg, slots }) = helper.as_deref()
                        else {
                            return Err("unmodeled-use".into());
                        };
                        let (k, relative, floor) = cx.slot_index_of(call, *index_arg)?;
                        for (offset, proj) in slots {
                            let k = k + offset;
                            cx.check_slot_read(k, relative, floor, depth, lo, true)?;
                            if cx.emit() {
                                let value = caller_arg_proj_operand(args_json, proj, llbc)
                                    .ok_or("set-slice-untyped")?;
                                let ty = cx.slot_ty_at(k).ok_or("set-before-any-pin")?;
                                let source = cx.caller_field(call, proj);
                                cx.note_slot_source(k, source, bb);
                                stmts.push(assign_json(
                                    local_place_json(cx.slot_local(k), &ty),
                                    json!({ "Use": [value, "Yes"] }),
                                ));
                            }
                        }
                    }
                    Leaf::RawPush => {
                        let dest = dest.ok_or("index-dest-projected")?;
                        let value = args_json.get(0).ok_or("pin-value-untyped")?;
                        if cx.raw_value.is_local(dest) {
                            if cx.emit() {
                                let mut dest_place = dest_json.clone();
                                if let Some(ty) = cx.raw_value.gc_ty.as_ref() {
                                    dest_place["ty"] = ty.clone();
                                }
                                let src = if let (Some(local), Some(ty)) =
                                    (cx.raw_value.gc_src, dest_place.get("ty"))
                                {
                                    json!({ "Read": local_place_json(local, ty) })
                                } else {
                                    copy_operand_json(value)
                                };
                                let rvalue = value_replace_rvalue(&dest_place, &src, cx.llbc);
                                stmts.push(assign_json(dest_place, rvalue));
                            }
                        } else {
                            let ty = operand_json_ty(value).ok_or("pin-value-untyped")?;
                            cx.ensure_slot_ty(ty.clone());
                            cx.record_slot_ty(depth, &ty, bb)?;
                            if cx.emit() {
                                stmts.push(assign_json(
                                    local_place_json(cx.slot_local(depth), &ty),
                                    json!({ "Use": [copy_operand_json(value), "Yes"] }),
                                ));
                            }
                            cx.bind(
                                dest,
                                Special::Index {
                                    k: depth,
                                    relative: false,
                                    floor: 0,
                                },
                            )?;
                            pin_depth(&mut depth, &mut lo, 1);
                            cx.bump_slot_count(depth);
                        }
                    }
                    Leaf::RawPopTo => {
                        if cx.raw_value.is_operand(call.args.first()) {
                            // Value-cell: the matching push was replaced by a
                            // copy of the GC word; nothing remains to rewind.
                        } else {
                            let index_local = call
                                .args
                                .first()
                                .and_then(operand_local)
                                .ok_or("close-without-guard")?;
                            let k = match cx.specials.get(&index_local).copied() {
                                Some(Special::Index { k, .. } | Special::IndexPair { k, .. }) => k,
                                _ => return Err("close-without-guard".into()),
                            };
                            if k > depth {
                                return Err("close-above-depth".into());
                            }
                            if k <= lo {
                                lo = k;
                                rel = 0;
                            }
                            depth = k;
                        }
                    }
                    Leaf::Unmodeled => unreachable!("refused above"),
                }
                cx.record_term(bb, *target, stmts);
                cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
            }
            Ok(TermKind::Drop { place, target, .. }) => {
                let dropped = place_local(place);
                if let Some(Special::Guard { depth: d, .. }) =
                    dropped.and_then(|l| cx.specials.get(&l)).copied()
                {
                    // A drop flag the artefact does not carry can leave the
                    // guard unopened on this path; the depth says so.
                    if d > depth {
                        // Drop flag: this path did not open the guard
                        // (`funccall_flat_from_args` nargs arm copies a
                        // Conditional Drop of a nested `_scope` opened on
                        // a deeper arm). Erase the Drop; do not rewind.
                        // Forget the key so a later join does not see a
                        // nested pin-count the short arm never held.
                        cx.forget_closed_guards(d);
                        cx.record_term(bb, *target, Vec::new());
                        cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                    } else {
                        cx.forget_closed_guards(d);
                        apply_rewind(&mut depth, &mut lo, &mut rel, d, &mut open);
                        cx.record_term(bb, *target, Vec::new());
                        cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                    }
                } else if let Some(Special::Index { k, .. }) =
                    dropped.and_then(|l| cx.specials.get(&l)).copied()
                {
                    if k > depth {
                        return Err("close-above-depth".into());
                    }
                    depth = k;
                    lo = k;
                    open = open.saturating_sub(1);
                    cx.record_term(bb, *target, Vec::new());
                    cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                } else if dropped.is_some_and(|l| is_root_scope_local(body, llbc, l)) {
                    return Err("drop-of-unopened-guard".into());
                } else {
                    cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
                }
            }
            Ok(TermKind::Assert { assert, target, .. }) => {
                if assert_is_slot_index_bounds_check(assert, &cx.specials, &cx.const_locals, llbc) {
                    cx.record_term(bb, *target, Vec::new());
                }
                cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?;
            }
            Ok(TermKind::Goto { .. }) => cx.reach(bb, ERASE_SINGLE_EDGE, depth, lo, rel, open)?,
            Ok(TermKind::Switch { discr, targets }) => {
                cx.reach_switch(bb, discr, targets, depth, lo, rel, open)?;
            }
            Ok(TermKind::Return) => {
                if depth != 0 {
                    // `Drop` of a RootScope guard lives in an `is_cleanup`
                    // block, so Return is the normal closer while
                    // `Leaf::Open` is still open on this path. Forgive
                    // leftover slots only then. A body that published
                    // without its own open bracket (publish then return;
                    // UnwindResume from a slice temporary) is refused.
                    if open == 0 {
                        return Err("returns-with-published-slots".into());
                    }
                }
            }
            Ok(
                TermKind::UnwindResume
                | TermKind::UnwindTerminate
                | TermKind::Abort(_)
                | TermKind::Panic { .. }
                | TermKind::UndefinedBehavior,
            ) => {}
            _ => return Err("unknown-terminator".into()),
        }
    }

    Ok(())
}

/// Build the rewrite, or say why this body keeps its bracket.
#[cfg(test)]
fn analyze(body: &Unstructured, llbc: &Llbc) -> Result<Option<Plan>, Refusal> {
    let root_stack = super::RootStackState::new(llbc);
    analyze_in(body, llbc, &root_stack, &[], true)
}

fn analyze_in(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    allow_cached: bool,
) -> Result<Option<Plan>, Refusal> {
    analyze_in_with_preclassified(body, llbc, root_stack, in_flight, allow_cached, None)
}

fn analyze_in_with_preclassified(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
    allow_cached: bool,
    preclassified: Option<HashMap<usize, (Leaf, bool)>>,
) -> Result<Option<Plan>, Refusal> {
    let n_blocks = body.body().len();
    let n_locals = body.locals.locals.len();
    let forward_blocks = super::forward_reachable_mask(llbc, body);
    let raw_value = raw_value_erase(body, llbc);
    let classified = match preclassified {
        Some(map) => map,
        None => {
            let mut classified: HashMap<usize, (Leaf, bool)> = HashMap::new();
            for (bb, block) in body.body().iter().enumerate() {
                if !forward_blocks[bb] {
                    continue;
                }
                if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
                    && let Some(class) = classify_or_look_through_with_root_stack(
                        call,
                        llbc,
                        root_stack,
                        in_flight,
                        allow_cached,
                    )
                {
                    classified.insert(bb, class);
                }
            }
            classified
        }
    };
    let mut seed_specials = HashMap::new();
    let arg_count = body.locals.arg_count as usize;
    for i in 1..=arg_count {
        if let Some(decl) = body.locals.locals.get(i)
            && is_slot_handle_ty(&decl.ty, llbc)
        {
            seed_specials.insert(i, Special::SlotHandle);
        }
    }
    if classified.is_empty() && seed_specials.is_empty() {
        return Ok(None);
    }
    if !llbc.stack_sensitive_fns_complete() {
        return Err("callee-stack-effects-unknown".into());
    }
    // A returned owned guard is that leftover packaged in the dest the
    // caller drops, so it is not this body's slots. ParamSlots methods
    // of that dest read the nested bracket.
    //
    // A slot getter is ParamSlots for the same reason — the captured index
    // is its parameter — and the walk below replaces the call with a copy
    // of that slot (`RootSlotGetter`). `push_roots` / `pop_roots` are not
    // in the jitcode, so the registered effect must not keep the bracket.
    let owned_scope_locals = owned_scope_receiver_locals(body, llbc, root_stack, &forward_blocks);
    let mut getter_cache: HashMap<u64, Option<SlotGetter>> = HashMap::new();
    // Cached-slot resolve/reload does not publish pins a callee would
    // read, so a body that only has that family is not gated here.
    let publishes = classified
        .values()
        .any(|(leaf, _)| !leaf_publishes_no_pins(*leaf));
    if publishes {
        for (bb, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb] {
                continue;
            }
            if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
                && !classified.contains_key(&bb)
                && classify_or_look_through_with_root_stack(
                    call, llbc, root_stack, in_flight, false,
                )
                .is_none()
                && !call_is_anchor_identity(call, llbc)
            {
                // `reload_import = |i| get(base + i)` is ParamSlots on the
                // addend, but the captured `base` is this body's pin dest.
                // The walk answers it as Get (`shadowstack.py` `push_roots`);
                // refusing here would keep residual `pin_roots` + `get`.
                if call_is_slot_getter(call, llbc, &mut getter_cache) {
                    continue;
                }
                // Leftover refuses in `run_erase_walk` (`open > 0 && refuses_erase()`).
            }
        }
    }

    if classified
        .values()
        .any(|(leaf, _)| leaf_unmodeled_for_erase(*leaf))
    {
        return Err("unmodeled-stack-op".into());
    }

    let def_counts = local_def_counts(body, llbc, &forward_blocks);
    let arg_count = body.locals.arg_count as usize;
    let assign_counts = forward_assign_counts(body, &forward_blocks);
    let index_assign_counts = local_assign_or_call_dest_counts(body, llbc, &forward_blocks);
    let mut slice_set_sites: Vec<SliceSetSite> = Vec::new();
    let mut published_slice_sites: Vec<PublishedSliceSite> = Vec::new();
    let mut copy_range_sites: Vec<SliceRestoreSite> = Vec::new();
    let mut roots_moved_sites: Vec<SliceRestoreSite> = Vec::new();
    let mut stmt_assigned: HashMap<usize, usize> = HashMap::new();
    let mut call_dests = bit_set::BitSet::new();
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb] {
            continue;
        }
        for stmt in &block.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
                && let Some(dest) = place_local(place)
            {
                *stmt_assigned.entry(dest).or_default() += 1;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && let Some(dest) = place_local(&call.dest)
        {
            call_dests.insert(dest);
        }
    }
    let mut const_locals: HashMap<usize, usize> = HashMap::new();
    let mut array_lens: HashMap<usize, usize> = HashMap::new();
    if n_blocks == 0 {
        return Ok(None);
    }
    let succs: Vec<Vec<u64>> = (0..n_blocks)
        .map(|bb| erase_forward_successors(body, llbc, bb))
        .collect();
    let mut depth_in: Vec<Option<usize>> = vec![None; n_blocks];
    let mut lo_in: Vec<Option<usize>> = vec![None; n_blocks];
    let mut rel_in: Vec<Option<usize>> = vec![None; n_blocks];
    // Guards currently open. Incoming-slice Gets are allowed only while
    // this is non-zero: Open does not change scalar depth, so Close of a
    // slice-only bracket is still depth 0.
    let mut open_in: Vec<Option<usize>> = vec![None; n_blocks];
    depth_in[0] = Some(0);
    lo_in[0] = Some(0);
    rel_in[0] = Some(0);
    open_in[0] = Some(0);
    let mut pin_count_in: Vec<Option<HashMap<usize, GuardPins>>> = vec![None; n_blocks];
    pin_count_in[0] = Some(HashMap::new());

    let mut probe_specials = seed_specials.clone();
    let mut queue: VecDeque<usize> = VecDeque::from([0]);
    let mut visited = vec![false; n_blocks];
    let mut dummy_getter_bbs = bit_set::BitSet::new();
    let mut dummy_capture = bit_set::BitSet::new();
    let mut split_key_in: Vec<Option<Option<(usize, u64)>>> = vec![None; n_blocks];
    let mut arm_exit: HashMap<(usize, u64), (usize, usize, usize, usize)> = HashMap::new();
    let mut scrutinee_killed: HashSet<usize> = HashSet::new();
    {
        let mut cx = EraseWalk {
            mode: WalkMode::Probe,
            body,
            llbc,
            root_stack,
            classified: &classified,
            forward_blocks: &forward_blocks,
            succs: &succs,
            edge_out: succs.iter().map(|s| vec![None; s.len()]).collect(),
            incoming: incoming_edges(&succs, n_blocks),
            n_blocks,
            n_locals,
            arg_count,
            def_counts: &def_counts,
            assign_counts: &assign_counts,
            index_assign_counts: &index_assign_counts,
            stmt_assigned: &stmt_assigned,
            call_dests: &call_dests,
            depth_in: &mut depth_in,
            lo_in: &mut lo_in,
            rel_in: &mut rel_in,
            open_in: &mut open_in,
            frozen_depth: &[],
            frozen_lo: &[],
            frozen_rel: &[],
            frozen_open: &[],
            queue: &mut queue,
            visited: &mut visited,
            specials: &mut probe_specials,
            pin_count: HashMap::new(),
            pin_count_in: &mut pin_count_in,
            frozen_pin_count: &[],
            plan: None,
            const_locals: &mut const_locals,
            array_lens: &mut array_lens,
            getter_cache: &mut getter_cache,
            getter_bbs: &mut dummy_getter_bbs,
            capture_temps: &mut dummy_capture,
            copy_of: HashMap::new(),
            scrutinee_killed: &mut scrutinee_killed,
            incoming_hi: 0,
            split_key: None,
            split_key_in: &mut split_key_in,
            arm_exit: &mut arm_exit,
            slice_set_sites: &mut slice_set_sites,
            published_slice_sites: &mut published_slice_sites,
            copy_range_sites: &mut copy_range_sites,
            roots_moved_sites: &mut roots_moved_sites,
            owned_scope_locals: &owned_scope_locals,
            raw_value: &raw_value,
            publishes,
            slot_sources: HashMap::new(),
            slot_write_blocks: HashMap::new(),
            reloaded_fields: Vec::new(),
        };
        run_erase_walk(&mut cx)?;
    }

    let frozen_depth = depth_in.clone();
    let frozen_lo = lo_in.clone();
    let frozen_pin_count = pin_count_in.clone();
    let frozen_rel = rel_in.clone();
    let frozen_open = open_in.clone();
    visited.fill(false);
    queue.clear();
    queue.push_back(0);
    let mut plan = Plan {
        specials: HashMap::new(),
        removed: HashMap::new(),
        inserted_after: HashMap::new(),
        terms: HashMap::new(),
        slot_count: 0,
        slot_ty: None,
        slot_tys: HashMap::new(),
        pin_count: HashMap::new(),
        unreachable: Vec::new(),
        had_reload: false,
        reload_src: None,
        retype: HashMap::new(),
    };
    let mut emit_specials = seed_specials;
    let mut getter_bbs = bit_set::BitSet::new();
    let mut capture_temps = bit_set::BitSet::new();
    {
        let mut cx = EraseWalk {
            mode: WalkMode::Emit,
            body,
            llbc,
            root_stack,
            classified: &classified,
            forward_blocks: &forward_blocks,
            succs: &succs,
            edge_out: Vec::new(),
            incoming: Vec::new(),
            n_blocks,
            n_locals,
            arg_count,
            def_counts: &def_counts,
            assign_counts: &assign_counts,
            index_assign_counts: &index_assign_counts,
            stmt_assigned: &stmt_assigned,
            call_dests: &call_dests,
            depth_in: &mut depth_in,
            lo_in: &mut lo_in,
            rel_in: &mut rel_in,
            open_in: &mut open_in,
            frozen_depth: &frozen_depth,
            frozen_lo: &frozen_lo,
            frozen_rel: &frozen_rel,
            frozen_open: &frozen_open,
            queue: &mut queue,
            visited: &mut visited,
            specials: &mut emit_specials,
            pin_count: HashMap::new(),
            pin_count_in: &mut pin_count_in,
            frozen_pin_count: &frozen_pin_count,
            plan: Some(&mut plan),
            const_locals: &mut const_locals,
            array_lens: &mut array_lens,
            getter_cache: &mut getter_cache,
            getter_bbs: &mut getter_bbs,
            capture_temps: &mut capture_temps,
            copy_of: HashMap::new(),
            scrutinee_killed: &mut scrutinee_killed,
            incoming_hi: 0,
            split_key: None,
            split_key_in: &mut split_key_in,
            arm_exit: &mut arm_exit,
            slice_set_sites: &mut slice_set_sites,
            published_slice_sites: &mut published_slice_sites,
            copy_range_sites: &mut copy_range_sites,
            roots_moved_sites: &mut roots_moved_sites,
            owned_scope_locals: &owned_scope_locals,
            raw_value: &raw_value,
            publishes,
            slot_sources: HashMap::new(),
            slot_write_blocks: HashMap::new(),
            reloaded_fields: Vec::new(),
        };
        run_erase_walk(&mut cx)?;
        // The reload is dropped because the field still is what the slot was
        // written from. A slot with another source would have to be stored.
        if cx
            .reloaded_fields
            .iter()
            .any(|(k, field, _)| cx.slot_sources.get(k) != Some(&Some(field.clone())))
        {
            return Err("reload-of-another-field".into());
        }
        // A field written after the publish no longer is the slot's value.
        // A call in between that gets the whole object can replace the field
        // too. The slot is the collector's copy of the livevar, not a saved
        // value: such a callee publishes the new value
        // (`RDict::publish_table_to_pin`) or the helper keeps the field
        // (`RDict::reload_table_and_entries`), so the field is the livevar on
        // both sides. No graph has `push_roots` / `pop_roots` before
        // `ShadowStackFrameworkGCTransformer`, which runs after the jitcodes
        // are made.
        if cx
            .reloaded_fields
            .iter()
            .any(|(k, field, bb)| cx.writes_field_between(*k, field, *bb))
        {
            return Err("reload-of-a-written-field".into());
        }
    }
    plan.specials = emit_specials;

    // Local 0 is the return place. An Index bound there is a helper that
    // answers a slot (`pin_self`: pin, then `shadow_stack_len() - 1`).
    // The Sub/Len statements that defined it are stripped as specials, and
    // `Return` does not mention local 0, so the rewritten body would return
    // an unbound local. A SliceBase / SliceIndex / SliceRuntimeIndex special
    // is the same hole: the publish and the `base + i` are stripped, and local 0 is
    // unbound. Callers keep that index (`from_slot`) and lower the
    // call as `getattr(recv, method)` (`CallTarget::Method`); a broken
    // callee graph blocks that getattr. Refuse: the Pin lives in the
    // caller's RootScope and is only erasable if the helper is inlined.
    // A Guard bound there is an opener whose result is the bracket itself
    // (a trait method that returns `RootScope`): the erase would strip the
    // write of local 0 the same way. The caller keeps that guard and the
    // Open is modeled at its call site
    // (`shadowstack.py ShadowStackFrameworkGCTransformer.push_roots`).
    if matches!(
        plan.specials.get(&0),
        Some(
            Special::Index { .. }
                | Special::IndexPair { .. }
                | Special::SliceBase { .. }
                | Special::SliceIndex { .. }
                | Special::SliceRuntimeIndex { .. }
                | Special::SliceIndexPair { .. }
                | Special::SliceRuntimeIndexPair { .. }
                | Special::Guard { .. },
        )
    ) {
        return Err("returns-slot-index".into());
    }

    // Temporaries that only build a getter capture (borrow of the index, the
    // closure aggregate, the receiver borrow, the argument tuple) bind
    // nothing once the call is a slot copy.  Another use — passing the
    // closure, storing it — would still run the real `shadow_stack_get`.
    if !capture_temps.is_empty() {
        if !super::capture_carriers_stay_inside(body, &capture_temps, &getter_bbs, &forward_blocks)
        {
            return Err("capture-escapes".into());
        }
        for (bb, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb] || !visited[bb] {
                continue;
            }
            for (si, stmt) in block.statements.iter().enumerate() {
                if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
                    && place_local(place).is_some_and(|dest| capture_temps.contains(dest))
                {
                    plan.removed.entry(bb).or_default().push(si);
                }
            }
        }
    }

    // An unmirrored Set through a SliceBase is `slice[k] = v` of the
    // caller's array. `gc_save_root` writes a separate shadow-stack slot
    // (`shadowcolor.py` `expand_push_roots` / `_gc_save_root`). Only a
    // mirrored `scope_w[i] = v` of the same value keeps the caller's array
    // equal to the roots.
    if !slice_set_sites.is_empty() {
        let (copy_src, const_of) = unique_use_origins(body, llbc, &forward_blocks);
        for site in &slice_set_sites {
            if find_mirror_store(
                body,
                llbc,
                site,
                &copy_src,
                &const_of,
                &forward_blocks,
                &visited,
            )
            .is_none()
            {
                return Err("set-slice-unmirrored".into());
            }
        }
    }

    // `expand_one_pop_roots` (`shadowcolor.py`) restores livevars from the
    // saved slots. Dropping that restore leaves the same words only when
    // every element store that can run between publication and restore is
    // the mirror of a `shadow_stack_set`: any other such store is undone by
    // the restore. A store before publication is already in both copies.
    //
    // `roots_moved` answers true after such a store with nothing moved, so its
    // erased `false` needs the same proof. The compared list is a shared
    // reference that is live from its publication to the comparison
    // ([`list_compared_with_its_own_slots`]), so no callee writes it. A store
    // of this body is not matched to a list: any of them refuses the body.
    if !copy_range_sites.is_empty() || !roots_moved_sites.is_empty() {
        let def_counts = local_def_counts(body, llbc, &forward_blocks);
        let origin = |local| list_origin(body, local, &def_counts, &forward_blocks);
        let runs_between = |published: &dyn Fn(usize) -> bool, store_bb: usize, restore_bb| {
            published_slice_sites.iter().any(|publish| {
                published(publish.slice)
                    && reachable_avoiding(&succs, n_blocks, publish.succ, store_bb, n_blocks)
                    && reachable_avoiding(&succs, n_blocks, store_bb, restore_bb, n_blocks)
            })
        };
        let (copy_src, const_of) = unique_use_origins(body, llbc, &forward_blocks);
        let mirrors: HashSet<(usize, usize)> = slice_set_sites
            .iter()
            .filter_map(|site| {
                find_mirror_store(
                    body,
                    llbc,
                    site,
                    &copy_src,
                    &const_of,
                    &forward_blocks,
                    &visited,
                )
            })
            .collect();
        for (bb, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb] {
                continue;
            }
            for (si, stmt) in block.statements.iter().enumerate() {
                let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some((slice, _)) = index_dest_slice_and_offset(place) else {
                    continue;
                };
                let root =
                    incoming_slice_root(body, slice, arg_count, &assign_counts, &forward_blocks);
                let restored_after_store = copy_range_sites.iter().any(|copy| {
                    if copy.slice != slice && Some(copy.slice) != root {
                        return false;
                    }
                    let published = |s| s == copy.slice || Some(s) == root;
                    runs_between(&published, bb, copy.bb)
                });
                if mirrors.contains(&(bb, si)) {
                    continue;
                }
                if restored_after_store {
                    return Err("copy-range-after-unmirrored-store".into());
                }
                let compared_after_store = roots_moved_sites.iter().any(|site| {
                    let list = origin(site.slice);
                    runs_between(&|s| origin(s) == list, bb, site.bb)
                });
                if compared_after_store {
                    return Err("roots-moved-after-unmirrored-store".into());
                }
            }
        }
    }

    // Every surviving mention of a guard, borrow, index or slot handle has
    // to be one of the shapes rewritten above; anything else would read a
    // local no block binds. Merge copies of a SlotHandle are bound as
    // handles above. A handle that escapes into an unclassified call is
    // reported with that call's path. ReloadedRoot is the live frame the
    // reload answered, so later uses (dispatch, `execute_opcode_step`) stay.
    let mut watched = bit_set::BitSet::new();
    for (local, special) in &plan.specials {
        // Slice bases stay assigned (`dest = 0`) and their `base + k`
        // arithmetic is kept, so a surviving mention is a use of a
        // bound local. Guard / Alias / Index defs are stripped.
        if !is_slice_special(*special) && !matches!(special, Special::ReloadedRoot) {
            watched.insert(*local);
        }
    }
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb] {
            continue;
        }
        if !visited[bb] {
            continue;
        }
        let removed = plan.removed.get(&bb);
        for (si, stmt) in block.statements.iter().enumerate() {
            if removed.is_some_and(|r| r.contains(&si)) {
                continue;
            }
            if matches!(
                stmt.stmt_kind_ref(),
                Ok(StmtKind::StorageLive(_) | StmtKind::StorageDead(_) | StmtKind::Borrowck(_))
            ) {
                continue;
            }
            if super::mentions_local(stmt.kind_value(), &watched) {
                return Err("unmodeled-use-in-statement".into());
            }
        }
        if plan.terms.contains_key(&bb) {
            continue;
        }
        if super::mentions_local(block.terminator.kind_value(), &watched) {
            // BoundsCheck / overflow asserts on erased slot-index
            // arithmetic (`shadow_stack_len` + `+ k`, or the array
            // index of `publish_roots(&[...])`). Failure is the
            // panic edge; the offsets are compile-time so the check
            // is statically true. Guard/Alias mentions stay: rewriting
            // those Goto'd past Drop of a surviving RootScope.
            //
            // Overflow `check_kind` lists the original addends as
            // panic-message metadata. A chained `base + i` can name an
            // erased `SliceIndexPair` there while `cond` is the overflow
            // bit of a later, still-real add. That metadata is not a use.
            match block.term_ref(llbc) {
                Ok(TermKind::Assert { assert, target, .. })
                    if assert_is_slot_index_bounds_check(
                        assert,
                        &plan.specials,
                        &const_locals,
                        llbc,
                    ) =>
                {
                    plan.terms.insert(
                        bb,
                        TermRewrite {
                            target: *target,
                            stmts: Vec::new(),
                        },
                    );
                }
                Ok(TermKind::Assert { assert, .. })
                    if !operand_mentions_watched(&assert.cond, &watched) => {}
                Ok(TermKind::Call { call, .. }) => {
                    let Some(path) = callee_path(call, llbc) else {
                        return Err("unmodeled-use-in-terminator".into());
                    };
                    return Err(unmodeled_use(&path));
                }
                _ => return Err("unmodeled-use-in-terminator".into()),
            }
        }
    }
    if plan.terms.is_empty() && plan.removed.is_empty() && plan.inserted_after.is_empty() {
        return Ok(None);
    }
    plan.unreachable = (0..n_blocks).filter(|bb| !visited[*bb]).collect();
    Ok(Some(plan))
}

fn leaf_unmodeled_for_erase(leaf: Leaf) -> bool {
    matches!(leaf, Leaf::Unmodeled)
}

fn ty_is_root_scope_or_rooted_items(ty: &TyRef, llbc: &Llbc) -> bool {
    super::output_adt_def_id_free(ty, llbc)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|t| {
            let path = t.item_meta.name_path_str();
            super::gc_root_scope_type_path(path)
                || super::gc_rooted_items_type_path(path)
                || (path.rsplit("::").next() == Some("RootedItems")
                    && path.split("::").any(|s| s == super::ROOT_SCOPE_MODULE))
        })
}

fn is_rooted_items_local(body: &Unstructured, llbc: &Llbc, local: usize) -> bool {
    let Some(decl) = body.locals.locals.get(local) else {
        return false;
    };
    super::output_adt_def_id_free(&decl.ty, llbc)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|t| {
            let path = t.item_meta.name_path_str();
            path.rsplit("::").next() == Some("RootedItems")
                && path.split("::").any(|s| s == super::ROOT_SCOPE_MODULE)
        })
}

pub(super) fn is_root_scope_local(body: &Unstructured, llbc: &Llbc, local: usize) -> bool {
    let Some(decl) = body.locals.locals.get(local) else {
        return false;
    };
    super::output_adt_def_id_free(&decl.ty, llbc)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|t| {
            let path = t.item_meta.name_path_str();
            super::gc_root_scope_type_path(path) || super::gc_rooted_items_type_path(path)
        })
}

/// Drop of the guard / `root_scope_close` rewinds to the open depth, so
/// predecessors may hold different scalar depths. Slots are locals; the
/// close does not read them (`__majit_wrap_dict_descr_keys` early return
/// vs `pin_root`).
fn block_rewinds_scope(
    body: &Unstructured,
    llbc: &Llbc,
    classified: &HashMap<usize, (Leaf, bool)>,
    specials: &HashMap<usize, Special>,
    bb: usize,
) -> bool {
    if matches!(
        classified.get(&bb),
        Some((Leaf::Close | Leaf::ItemsClose | Leaf::RawPopTo, _))
    ) {
        return true;
    }
    match body.body().get(bb).and_then(|b| b.term_ref(llbc).ok()) {
        Some(TermKind::Drop { place, .. }) => {
            matches!(
                place_local(place).and_then(|l| specials.get(&l)),
                Some(Special::Guard { .. })
            ) || place_local(place).is_some_and(|l| is_root_scope_local(body, llbc, l))
        }
        Some(TermKind::Call { call, .. }) => mem_drop_guard_depth(call, llbc, specials).is_some(),
        _ => false,
    }
}

/// Call / Drop / Assert / Goto: the one forward successor at `succs[bb][0]`.
/// Unwind is not a successor (`erase_forward_successors`).
const ERASE_SINGLE_EDGE: usize = 0;
/// `SwitchTargets::If(a, b)`: `a` then `b`, matching [`erase_forward_successors`].
const SWITCH_IF_THEN_EDGE: usize = 0;
const SWITCH_IF_ELSE_EDGE: usize = 1;

/// Default SwitchInt edge: after every arm, same as [`erase_forward_successors`].
fn switch_int_default_edge(n_arms: usize) -> usize {
    n_arms
}

/// Transpose of `succs`: `(pred, edge_index)` for each incoming edge.
/// Parallel Links to one block are distinct `(pred, ei)` pairs
/// (`mkentrymap`; `ssa.py` `DataFlowFamilyBuilder`).
fn incoming_edges(succs: &[Vec<u64>], n: usize) -> Vec<Vec<(usize, usize)>> {
    let mut incoming = vec![Vec::new(); n];
    for (from, edges) in succs.iter().enumerate() {
        for (ei, &target) in edges.iter().enumerate() {
            let target = target as usize;
            if target < n {
                incoming[target].push((from, ei));
            }
        }
    }
    incoming
}

/// Forward successors the erase walk follows. Edge order is the Link
/// order (`mkentrymap`):
/// - Call / Drop / Assert / Goto: `[target]` (index [`ERASE_SINGLE_EDGE`]).
///   `on_unwind` is omitted.
/// - Switch If: `[then, else]` ([`SWITCH_IF_THEN_EDGE`], [`SWITCH_IF_ELSE_EDGE`]).
/// - SwitchInt: each arm target in source order, then the default
///   (arm `i` is index `i`; default is [`switch_int_default_edge`]).
fn erase_forward_successors(body: &Unstructured, llbc: &Llbc, bb: usize) -> Vec<u64> {
    let Some(block) = body.body().get(bb) else {
        return Vec::new();
    };
    match block.term_ref(llbc) {
        Ok(TermKind::Call { target, .. })
        | Ok(TermKind::Drop { target, .. })
        | Ok(TermKind::Assert { target, .. })
        | Ok(TermKind::Goto { target }) => vec![*target],
        Ok(TermKind::Switch { targets, .. }) => match targets {
            majit_charon_reader::ullbc::SwitchTargets::If(a, b) => vec![*a, *b],
            majit_charon_reader::ullbc::SwitchTargets::SwitchInt(_, arms, default) => {
                let mut s: Vec<u64> = arms.iter().map(|(_, t)| *t).collect();
                s.push(*default);
                s
            }
        },
        _ => Vec::new(),
    }
}

fn is_erase_exit(body: &Unstructured, llbc: &Llbc, bb: usize) -> bool {
    matches!(
        body.body().get(bb).and_then(|b| b.term_ref(llbc).ok()),
        Some(
            TermKind::Return
                | TermKind::UnwindResume
                | TermKind::UnwindTerminate
                | TermKind::Abort(_)
                | TermKind::Panic { .. }
                | TermKind::UndefinedBehavior
        )
    )
}

/// A path that returns to the caller with this body's Open still live.
/// UB / abort / panic / unwind-terminate are sinks: they do not hand a
/// livevar set back, so they do not need a rewind for the join to be
/// sound (`get_livevars_for_roots` is around collecting ops on returning
/// paths).
fn is_erase_returning_exit(body: &Unstructured, llbc: &Llbc, bb: usize) -> bool {
    matches!(
        body.body().get(bb).and_then(|b| b.term_ref(llbc).ok()),
        Some(TermKind::Return | TermKind::UnwindResume)
    )
}

fn reachable_avoiding(
    succs: &[Vec<u64>],
    n: usize,
    start: usize,
    goal: usize,
    avoid: usize,
) -> bool {
    if start == avoid {
        return false;
    }
    if start == goal {
        return true;
    }
    let mut seen = vec![false; n];
    let mut queue = VecDeque::new();
    queue.push_back(start);
    seen[start] = true;
    while let Some(bb) = queue.pop_front() {
        for &s in succs.get(bb).into_iter().flatten() {
            let s = s as usize;
            if s >= n || s == avoid || seen[s] {
                continue;
            }
            if s == goal {
                return true;
            }
            seen[s] = true;
            queue.push_back(s);
        }
    }
    false
}

fn dominates(succs: &[Vec<u64>], n: usize, dominator: usize, node: usize) -> bool {
    dominator == node || !reachable_avoiding(succs, n, 0, node, dominator)
}

/// Open depth a rewind block restores to, when that depth is a compile-time
/// constant. `None` if the block is not a rewind, or the target cannot be
/// named statically: those do not cover a disagreeing join.
fn block_rewind_open_depth(
    body: &Unstructured,
    llbc: &Llbc,
    classified: &HashMap<usize, (Leaf, bool)>,
    specials: &HashMap<usize, Special>,
    bb: usize,
) -> Option<usize> {
    if matches!(
        classified.get(&bb),
        Some((Leaf::Close | Leaf::ItemsClose | Leaf::RawPopTo, _))
    ) {
        let call = match body.body().get(bb).and_then(|b| b.term_ref(llbc).ok()) {
            Some(TermKind::Call { call, .. }) => call,
            _ => return None,
        };
        return call
            .args
            .first()
            .and_then(operand_local)
            .and_then(|l| match specials.get(&l) {
                Some(Special::Index { k, .. } | Special::IndexPair { k, .. })
                    if matches!(classified.get(&bb), Some((Leaf::RawPopTo, _))) =>
                {
                    Some(*k)
                }
                _ => special_open_guard(specials, l).map(|(d, _)| d),
            });
    }
    match body.body().get(bb).and_then(|b| b.term_ref(llbc).ok()) {
        Some(TermKind::Drop { place, .. }) => {
            place_local(place).and_then(|l| special_open_guard(specials, l).map(|(d, _)| d))
        }
        Some(TermKind::Call { call, .. }) => mem_drop_guard_depth(call, llbc, specials),
        _ => None,
    }
}

/// The set of Close/Drop of this body's open guard postdominates `join`
/// on the erase CFG: every *returning* path from `join` goes through some
/// rewind. rustc copies the Drop onto each return, so no single rewind
/// block postdominates; the set does. UB / abort / panic sinks (shared
/// unreachable defaults) do not need a rewind. A rewind counts only if it
/// restores the stack to a depth `<= joined_lo` (the extra-pin band is
/// actually popped). An inner bracket that rewinds above the floor does
/// not cover the join.
fn join_postdominated_by_this_guard_rewind(
    body: &Unstructured,
    llbc: &Llbc,
    classified: &HashMap<usize, (Leaf, bool)>,
    specials: &HashMap<usize, Special>,
    succs: &[Vec<u64>],
    n: usize,
    join: usize,
    joined_lo: usize,
) -> bool {
    let mut seen = vec![false; n];
    let mut queue = VecDeque::new();
    queue.push_back(join);
    seen[join] = true;
    while let Some(bb) = queue.pop_front() {
        if let Some(d) = block_rewind_open_depth(body, llbc, classified, specials, bb) {
            if d <= joined_lo {
                continue;
            }
        }
        if is_erase_returning_exit(body, llbc, bb) {
            return false;
        }
        if is_erase_exit(body, llbc, bb) {
            continue;
        }
        for &s in succs.get(bb).into_iter().flatten() {
            let s = s as usize;
            if s >= n || seen[s] {
                continue;
            }
            seen[s] = true;
            queue.push_back(s);
        }
    }
    true
}

/// `(*slice)[k]` as a `Use` rvalue. Lowering's `pair_getitem` /
/// `guard_item_index` is the bounds check rustc would emit for that
/// Index; a separate Assert terminator would need extra blocks.
fn slice_elem_use(
    body: &Unstructured,
    slice_local: usize,
    dest_place: &Value,
    k: usize,
) -> Result<Value, Refusal> {
    let offset = json!({
        "Const": [
            { "Integer": { "Unsigned": ["Usize", k.to_string()] } },
            { "Deduplicated": 0 }
        ]
    });
    slice_index_use(body, slice_local, dest_place, offset)
}

/// `(*slice)[index]` as a `Use` rvalue. Leftover-slice `get(base + i)`
/// passes the get's index operand; a compile-time `k` is a usize Const.
fn slice_index_use(
    body: &Unstructured,
    slice_local: usize,
    dest_place: &Value,
    index_op: Value,
) -> Result<Value, Refusal> {
    let slice_ty = body
        .locals
        .locals
        .get(slice_local)
        .map(|loc| ty_ref_json(&loc.ty))
        .ok_or("slice-untyped")?;
    let elem_ty = dest_place.get("ty").cloned().ok_or("get-dest-untyped")?;
    let local_place = json!({ "kind": { "Local": slice_local }, "ty": slice_ty.clone() });
    let deref = json!({ "kind": { "Projection": [local_place, "Deref"] }, "ty": slice_ty });
    let index_place = json!({
        "kind": {
            "Projection": [deref, { "Index": { "offset": index_op, "from_end": false } }]
        },
        "ty": elem_ty
    });
    Ok(json!({ "Use": [{ "Read": index_place }, "Yes"] }))
}

fn runtime_slice_index_defined(
    body: &Unstructured,
    index: usize,
    stmt_assigned: &HashMap<usize, usize>,
    call_dests: &bit_set::BitSet,
    const_locals: &HashMap<usize, usize>,
) -> bool {
    let args = body.locals.arg_count as usize;
    (index >= 1 && index <= args)
        || stmt_assigned.get(&index).copied().unwrap_or(0) > 0
        || call_dests.contains(index)
        || const_locals.contains_key(&index)
}

/// `(*slice)[i]` for a runtime index local. Same Read-of-Index shape as
/// [`slice_elem_use`]; the offset is the index local instead of a const.
fn slice_elem_use_runtime(
    body: &Unstructured,
    slice_local: usize,
    dest_place: &Value,
    index: usize,
) -> Result<Value, Refusal> {
    let index_ty = body
        .locals
        .locals
        .get(index)
        .map(|loc| ty_ref_json(&loc.ty))
        .ok_or("index-untyped")?;
    let offset = json!({ "Read": local_place_json(index, &index_ty) });
    slice_index_use(body, slice_local, dest_place, offset)
}

/// Unique forward `Assign` of `local`, with its block and statement index.
fn unique_assign_stmt<'a>(
    body: &'a Unstructured,
    local: usize,
    assigned: &HashMap<usize, usize>,
    forward_blocks: &[bool],
) -> Option<(usize, usize, &'a majit_charon_reader::ullbc::Statement)> {
    if assigned.get(&local) != Some(&1) {
        return None;
    }
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks.get(bb).copied().unwrap_or(false) {
            continue;
        }
        for (si, stmt) in block.statements.iter().enumerate() {
            if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
                && place_local(place) == Some(local)
            {
                return Some((bb, si, stmt));
            }
        }
    }
    None
}

/// Same walk as [`resolve_published_array`], across forward-reachable
/// single-def locals, so an aggregate built in a predecessor is resolved.
fn resolve_published_array_in_body(
    body: &Unstructured,
    slice: Option<usize>,
    assigned: &HashMap<usize, usize>,
    forward_blocks: &[bool],
) -> Option<(usize, usize, Vec<Value>)> {
    let mut local = slice?;
    for _ in 0..8 {
        let assigns = assigned.get(&local).copied().unwrap_or(0);
        if assigns != 1 {
            return None;
        }
        let (bb, si, stmt) = unique_assign_stmt(body, local, assigned, forward_blocks)?;
        let Ok(StmtKind::Assign(_, rvalue)) = stmt.stmt_kind_ref() else {
            return None;
        };
        match rvalue {
            Rvalue::UnaryOp(_, op) | Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                local = operand_local(op)?;
            }
            Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                local = place_local(src).or_else(|| deref_of_local(src))?;
            }
            Rvalue::Aggregate(kind, _) if kind.get("Array").is_some() => {
                let operands = stmt.kind_value()["Assign"][1]["Aggregate"][1]
                    .as_array()?
                    .clone();
                return Some((bb, si, operands));
            }
            _ => return None,
        }
    }
    None
}

/// Follow a published slice back to the array literal it borrows, in the same
/// block: `_a = [x, y]; _r = &_a; _s = &*_r; _p = _s as &[_]`.  Returns the
/// literal's statement index and its element operands.
///
/// The index is this block's own statement index. Cleanup blocks stay in the
/// body at their extracted indices and are not renumbered out of the way.
fn resolve_published_array(
    block: &majit_charon_reader::ullbc::BasicBlock,
    slice: Option<usize>,
) -> Option<(usize, Vec<Value>)> {
    let mut want = slice?;
    for (si, stmt) in block.statements.iter().enumerate().rev() {
        let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
            continue;
        };
        if place_local(place) != Some(want) {
            continue;
        }
        match rvalue {
            Rvalue::UnaryOp(_, op) | Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                want = operand_local(op)?;
            }
            Rvalue::Ref { place: src, .. } => {
                want = place_local(src).or_else(|| deref_of_local(src))?;
            }
            Rvalue::Aggregate(kind, _) if kind.get("Array").is_some() => {
                let operands = stmt.kind_value()["Assign"][1]["Aggregate"][1]
                    .as_array()?
                    .clone();
                return Some((si, operands));
            }
            _ => return None,
        }
    }
    None
}

/// Same-block walk as [`resolve_published_array`], then the leftover local
/// when the published value is a body-built slice (`try_new` `Vec`, a
/// phi of `FrameBox::new`'s published array) rather than an incoming
/// parameter or a `[x, y]` aggregate.
fn leftover_published_slice(
    body: &Unstructured,
    block: &majit_charon_reader::ullbc::BasicBlock,
    slice: Option<usize>,
    llbc: &Llbc,
) -> Option<usize> {
    let mut want = slice?;
    for stmt in block.statements.iter().rev() {
        let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
            continue;
        };
        if place_local(place) != Some(want) {
            continue;
        }
        match rvalue {
            Rvalue::UnaryOp(_, op) | Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                want = operand_local(op)?;
            }
            Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                want = place_local(src).or_else(|| deref_of_local(src))?;
            }
            Rvalue::Aggregate(kind, _) if kind.get("Array").is_some() => {
                return None;
            }
            _ => return None,
        }
    }
    if is_root_scope_local(body, llbc, want) {
        return None;
    }
    Some(want)
}

/// Dummy rvalue that initialises a slot local: a copy of an argument of
/// the same type. Extra-pin slots used after a disagreeing join
/// (`funccall_flat_from_args` `match nargs`) are live through the shared
/// suffix, so the short arm needs a definition even though it never
/// pinned that index. The arm that did pin overwrites the seed.
fn slot_seed_rvalue(body: &Unstructured, ty: &Value) -> Option<Value> {
    let arg_count = body.locals.arg_count as usize;
    (1..=arg_count).find_map(|i| {
        let local = body.locals.locals.get(i)?;
        (ty_ref_json(&local.ty) == *ty)
            .then(|| json!({ "Use": [{ "Read": local_place_json(i, ty) }, "Yes"] }))
    })
}

/// Locals `1..=arg_count` are the body's incoming arguments (local 0 is
/// the return place).
fn is_incoming_arg(local: usize, arg_count: usize) -> bool {
    local >= 1 && local <= arg_count
}

/// Assignments of a bare local in forward blocks. Mut borrows and call
/// destinations are not counted: those are not the copy/reborrow chain
/// from an incoming `&[T]` (`pin_roots_incoming_slice`).
fn forward_assign_counts(body: &Unstructured, forward_blocks: &[bool]) -> Vec<u32> {
    let n = body.locals.locals.len();
    let mut counts = vec![0u32; n];
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks.get(bb).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
                && let Some(l) = place_local(place)
                && let Some(c) = counts.get_mut(l)
            {
                *c = c.saturating_add(1);
            }
        }
    }
    counts
}

/// Walk copies, unsizing casts and reborrows of `local` to the incoming
/// `&[T]` parameter they alias, if any.
///
/// rustc moves a slice argument into a fresh temporary before
/// `pin_roots`; that temp is still the jitframe-rooted list. A local
/// `Vec` buffer is a different allocation: `push_roots` copies its
/// words onto the shadow stack and `pop_roots` / `expand_pop_roots`
/// (`gc_restore_root`) write them back into livevars, not into that
/// buffer.
fn incoming_slice_root(
    body: &Unstructured,
    mut local: usize,
    arg_count: usize,
    assign_counts: &[u32],
    forward_blocks: &[bool],
) -> Option<usize> {
    let mut seen = HashSet::new();
    loop {
        if !seen.insert(local) {
            return None;
        }
        let assigns = assign_counts.get(local).copied().unwrap_or(0);
        if assigns == 0 {
            return is_incoming_arg(local, arg_count).then_some(local);
        }
        if assigns != 1 {
            return None;
        }
        let mut next = None;
        'blocks: for (bb, block) in body.body().iter().enumerate() {
            if !forward_blocks.get(bb).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &block.statements {
                if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                    continue;
                }
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                if place_local(place) != Some(local) {
                    continue;
                }
                next = match rvalue {
                    Rvalue::Use(op, _) | Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) => {
                        operand_local(op)
                    }
                    Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                        place_local(src).or_else(|| deref_of_local(src))
                    }
                    _ => None,
                };
                break 'blocks;
            }
        }
        local = next?;
    }
}

/// Follow a published slice through copies, reborrows and unsizing in this
/// block. Unlike [`resolve_published_array`], a non-literal slice (incoming
/// `&[T]`, or a copy of one) is the answer: [`incoming_slice_root`] then
/// checks that it aliases a parameter.
fn resolve_published_slice_local(
    block: &majit_charon_reader::ullbc::BasicBlock,
    slice: Option<usize>,
) -> Option<usize> {
    let mut want = slice?;
    for stmt in block.statements.iter().rev() {
        let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
            continue;
        };
        if place_local(place) != Some(want) {
            continue;
        }
        match rvalue {
            Rvalue::UnaryOp(_, op) | Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                want = operand_local(op)?;
            }
            Rvalue::Ref { place: src, .. } => {
                want = place_local(src).or_else(|| deref_of_local(src))?;
            }
            Rvalue::Aggregate(kind, _) if kind.get("Array").is_some() => return None,
            _ => return Some(want),
        }
    }
    Some(want)
}

/// The local that first held the list `local` names, through copies,
/// reborrows and unsizing casts. `None` where a local on the way has a second
/// definition or is borrowed mutably: it may name different lists in turn.
fn list_origin(
    body: &Unstructured,
    mut local: usize,
    def_counts: &[u32],
    forward_blocks: &[bool],
) -> Option<usize> {
    let arg_count = body.locals.arg_count as usize;
    let mut seen = HashSet::new();
    while seen.insert(local) {
        match def_counts.get(local)? {
            0 => return is_incoming_arg(local, arg_count).then_some(local),
            1 if !is_incoming_arg(local, arg_count) => {}
            _ => return None,
        }
        let definition = body
            .body()
            .iter()
            .enumerate()
            .filter(|(bb, _)| forward_blocks.get(*bb).copied().unwrap_or(false))
            .flat_map(|(_, block)| &block.statements)
            .find_map(|stmt| match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) if place_local(place) == Some(local) => {
                    Some(rvalue)
                }
                _ => None,
            });
        let source = match definition {
            Some(Rvalue::Use(op, _) | Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _)) => {
                operand_local(op)
            }
            Some(Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. }) => {
                place_local(src).or_else(|| deref_of_local(src))
            }
            _ => None,
        };
        match source {
            Some(source) => local = source,
            None => return Some(local),
        }
    }
    None
}

/// The published slice of `roots_moved(base, published)` when it compares the
/// run [`Leaf::Publish`] stored at `base` with the list it was published from.
/// `expand_one_pop_roots` restores what the slots hold, so the answer is known
/// only for that pair: a base that belongs to a caller, or another list, can
/// differ with nothing moved.
///
/// The list has to be a shared reference. Both the publish and the comparison
/// read through that one reference, so its referent is not written while it is
/// live, by a callee or through another view. A `&mut` or raw list gives no
/// such guarantee.
fn list_compared_with_its_own_slots(
    body: &Unstructured,
    llbc: &Llbc,
    forward_blocks: &[bool],
    specials: &HashMap<usize, Special>,
    args: &[Operand],
) -> Result<usize, &'static str> {
    const OTHER_RUN: &str = "roots-moved-other-run";
    let [base, published] = args else {
        return Err(OTHER_RUN);
    };
    let Some(Special::SliceBase { slice_local }) =
        operand_local(base).and_then(|l| specials.get(&l).copied())
    else {
        return Err(OTHER_RUN);
    };
    let def_counts = local_def_counts(body, llbc, forward_blocks);
    let origin = |local| list_origin(body, local, &def_counts, forward_blocks);
    let list = operand_local(published)
        .and_then(origin)
        .filter(|list| origin(slice_local) == Some(*list))
        .ok_or(OTHER_RUN)?;
    let is_shared_ref = body
        .locals
        .locals
        .get(list)
        .is_some_and(|decl| super::tyref_ref_pointee_node(&decl.ty, llbc, false).is_some());
    if !is_shared_ref {
        return Err("roots-moved-writable-list");
    }
    Ok(slice_local)
}

struct SliceSrc {
    slice: usize,
    offset: SliceOff,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SliceOff {
    Const(usize),
    Local(usize),
}

fn slice_src(specials: &HashMap<usize, Special>, op: Option<&Operand>) -> Option<SliceSrc> {
    op.and_then(operand_local)
        .and_then(|l| match specials.get(&l) {
            Some(Special::SliceBase { slice_local }) => Some(SliceSrc {
                slice: *slice_local,
                offset: SliceOff::Const(0),
            }),
            Some(Special::SliceIndex { slice_local, k }) => Some(SliceSrc {
                slice: *slice_local,
                offset: SliceOff::Const(*k),
            }),
            Some(Special::SliceRuntimeIndex { slice_local, index }) => Some(SliceSrc {
                slice: *slice_local,
                offset: SliceOff::Local(*index),
            }),
            _ => None,
        })
}

/// Leftover dummy-k `base + i` (`SliceIndex { k: 0 }` from dest-Const-0):
/// the addend local `i` is the element index. `match_signature`
/// `shadow_stack_set(scope_base + i, v)` is mirrored by `scope_w[i] = v`.
/// A compile-time `base + 0` has a folded const addend and stays
/// `Const(0)`.
fn leftover_dummy_k_index(
    body: &Unstructured,
    mut dest: usize,
    specials: &HashMap<usize, Special>,
    const_locals: &HashMap<usize, usize>,
    llbc: &Llbc,
) -> Option<usize> {
    let mut seen = HashSet::new();
    loop {
        if !seen.insert(dest) {
            return None;
        }
        let mut found: Option<&Rvalue> = None;
        for block in body.body() {
            for stmt in &block.statements {
                if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                    continue;
                }
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                if place_local(place) != Some(dest) {
                    continue;
                }
                if found.is_some() {
                    return None;
                }
                found = Some(rvalue);
            }
        }
        let rvalue = found?;
        match rvalue {
            Rvalue::Use(op, _) => {
                if let Some(l) = operand_local(op) {
                    dest = l;
                    continue;
                }
                if let Operand::Copy(p) | Operand::Move(p) = op
                    && let Some((base, 0)) = tuple_field_of_local(p)
                {
                    dest = base;
                    continue;
                }
                return None;
            }
            Rvalue::BinaryOp(op, lhs, rhs)
                if matches!(binop_is_index_arith(op), Some(IndexArith::Add { .. })) =>
            {
                let spec_of =
                    |o: &Operand| operand_local(o).and_then(|l| specials.get(&l).copied());
                let other = if spec_of(lhs).and_then(slice_of_special).is_some() {
                    rhs
                } else if spec_of(rhs).and_then(slice_of_special).is_some() {
                    lhs
                } else {
                    return None;
                };
                let index = operand_local(other)?;
                if const_locals.contains_key(&index) || const_usize(other, llbc).is_some() {
                    return None;
                }
                return Some(index);
            }
            _ => return None,
        }
    }
}

/// One `shadow_stack_set` whose slot is a published incoming slice.
struct SliceSetSite {
    bb: usize,
    succ: usize,
    slice: usize,
    offset: SliceOff,
    value_local: Option<usize>,
}

/// A published slice becomes shadow-stack-backed only after the publish
/// call returns to `succ`. Stores that ran before that edge cannot be undone
/// by a later `CopyRange` restore.
struct PublishedSliceSite {
    slice: usize,
    succ: usize,
}

/// One restore of a published slice from its slots: a `CopyRange`, or a
/// `roots_moved` test whose true arm rebuilds the slice.
struct SliceRestoreSite {
    slice: usize,
    bb: usize,
}

/// Unique `Use(Copy/Move(src))` and `Use(Const k)` origins of each local.
/// A second assign or a call destination is not a copy.
fn unique_use_origins(
    body: &Unstructured,
    llbc: &Llbc,
    forward_blocks: &[bool],
) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let n = body.locals.locals.len();
    let mut counts = vec![0u32; n];
    let mut copy_src = vec![None; n];
    let mut const_of = vec![None; n];
    let mut call_dest = vec![false; n];
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks.get(bb).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &block.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Some(l) = place_local(place) else {
                continue;
            };
            if l >= n {
                continue;
            }
            counts[l] = counts[l].saturating_add(1);
            if counts[l] == 1 {
                match rvalue {
                    Rvalue::Use(op, _) => {
                        copy_src[l] = operand_local(op);
                        const_of[l] = const_usize(op, llbc);
                    }
                    _ => {
                        copy_src[l] = None;
                        const_of[l] = None;
                    }
                }
            } else {
                copy_src[l] = None;
                const_of[l] = None;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && let Some(l) = place_local(&call.dest)
            && l < n
        {
            call_dest[l] = true;
        }
    }
    for l in 0..n {
        if call_dest[l] || counts[l] != 1 {
            copy_src[l] = None;
            const_of[l] = None;
        }
    }
    (copy_src, const_of)
}

fn peel_copy_src(copy_src: &[Option<usize>], mut local: usize) -> usize {
    let mut seen = HashSet::new();
    while seen.insert(local) {
        match copy_src.get(local).copied().flatten() {
            Some(src) => local = src,
            None => break,
        }
    }
    local
}

/// `(*slice)[offset]` with `from_end` false, the rustc spelling of `slice[idx] = v`.
fn index_dest_slice_and_offset(place: &Place) -> Option<(usize, Operand)> {
    let PlaceKind::Projection(inner, ProjectionElem::Tagged(elem)) = &place.kind else {
        return None;
    };
    let index = elem.get("Index")?;
    if index.get("from_end").and_then(Value::as_bool) == Some(true) {
        return None;
    }
    let offset = serde_json::from_value(index.get("offset")?.clone()).ok()?;
    let slice = deref_of_local(inner)?;
    Some((slice, offset))
}

fn ptr_metadata_local(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(inner, ProjectionElem::Atom(elem)) = &place.kind else {
        return None;
    };
    (elem == "PtrMetadata")
        .then(|| place_local(inner).or_else(|| deref_of_local(inner)))
        .flatten()
}

fn binop_is_lt(op: &Value) -> bool {
    match op {
        Value::String(s) => s == "Lt",
        Value::Object(m) => m.contains_key("Lt"),
        _ => false,
    }
}

fn operand_offset_matches(
    offset: &Operand,
    want: SliceOff,
    copy_src: &[Option<usize>],
    const_of: &[Option<usize>],
    llbc: &Llbc,
) -> bool {
    match want {
        SliceOff::Const(k) => {
            if const_usize(offset, llbc) == Some(k) {
                return true;
            }
            let Some(l) = operand_local(offset) else {
                return false;
            };
            let p = peel_copy_src(copy_src, l);
            const_of.get(p).copied().flatten() == Some(k)
                || const_of.get(l).copied().flatten() == Some(k)
        }
        SliceOff::Local(idx) => operand_local(offset)
            .is_some_and(|l| peel_copy_src(copy_src, l) == peel_copy_src(copy_src, idx)),
    }
}

fn is_mirror_index_store(
    stmt: &Statement,
    site: &SliceSetSite,
    copy_src: &[Option<usize>],
    const_of: &[Option<usize>],
    llbc: &Llbc,
) -> bool {
    let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
        return false;
    };
    let Rvalue::Use(value_op, _) = rvalue else {
        return false;
    };
    let Some((slice, offset_op)) = index_dest_slice_and_offset(place) else {
        return false;
    };
    if slice != site.slice {
        return false;
    }
    let Some(value_local) = site.value_local else {
        return false;
    };
    let value_ok = operand_local(value_op)
        .is_some_and(|l| peel_copy_src(copy_src, l) == peel_copy_src(copy_src, value_local));
    value_ok && operand_offset_matches(&offset_op, site.offset, copy_src, const_of, llbc)
}

fn place_is_incoming_slice(place: &Place, slice: usize) -> bool {
    place_local(place) == Some(slice) || deref_of_local(place) == Some(slice)
}

/// rustc's slice-index bounds-check preamble: copies of the value/index,
/// `RawPtr` of `Deref(slice)`, `PtrMetadata`, `Lt`.
fn is_mirror_preamble(
    stmt: &Statement,
    slice: usize,
    value_root: Option<usize>,
    index_root: Option<usize>,
    temps: &mut HashSet<usize>,
    copy_src: &[Option<usize>],
) -> bool {
    let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
        return false;
    };
    let dest = place_local(place);
    let mark = |temps: &mut HashSet<usize>| {
        if let Some(d) = dest {
            temps.insert(d);
        }
        true
    };
    match rvalue {
        Rvalue::Use(op, _) => {
            if let Some(src) = operand_local(op) {
                let p = peel_copy_src(copy_src, src);
                if value_root == Some(p)
                    || index_root == Some(p)
                    || temps.contains(&src)
                    || temps.contains(&p)
                {
                    return mark(temps);
                }
            }
            if let Operand::Copy(p) | Operand::Move(p) = op
                && let Some(base) = ptr_metadata_local(p)
                && (base == slice || temps.contains(&base))
            {
                return mark(temps);
            }
            false
        }
        Rvalue::RawPtr {
            place: src, kind, ..
        }
        | Rvalue::Ref {
            place: src, kind, ..
        } if !ref_kind_mutates(kind) && place_is_incoming_slice(src, slice) => mark(temps),
        Rvalue::Len(src) if place_is_incoming_slice(src, slice) => mark(temps),
        Rvalue::BinaryOp(op, _, _) if binop_is_lt(op) => mark(temps),
        _ => false,
    }
}

fn stmt_mentions_slice(stmt: &Statement, slice: usize) -> bool {
    let mut watched = bit_set::BitSet::new();
    watched.insert(slice);
    super::mentions_local(stmt.kind_value(), &watched)
}

enum MirrorScan {
    Found(usize),
    Stop,
    Miss,
}

fn scan_block_for_mirror(
    block: &majit_charon_reader::ullbc::BasicBlock,
    site: &SliceSetSite,
    copy_src: &[Option<usize>],
    const_of: &[Option<usize>],
    llbc: &Llbc,
    reverse: bool,
    temps: &mut HashSet<usize>,
) -> MirrorScan {
    let value_root = site.value_local.map(|l| peel_copy_src(copy_src, l));
    let index_root = match site.offset {
        SliceOff::Local(idx) => Some(peel_copy_src(copy_src, idx)),
        SliceOff::Const(_) => None,
    };
    let n = block.statements.len();
    let indices: Vec<usize> = if reverse {
        (0..n).rev().collect()
    } else {
        (0..n).collect()
    };
    for si in indices {
        let stmt = &block.statements[si];
        if matches!(
            stmt.stmt_kind_ref(),
            Ok(StmtKind::StorageLive(_) | StmtKind::StorageDead(_) | StmtKind::Borrowck(_))
        ) {
            continue;
        }
        if is_mirror_index_store(stmt, site, copy_src, const_of, llbc) {
            return MirrorScan::Found(si);
        }
        if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
            && let Some(dest) = place_local(place)
            && (value_root == Some(dest) || index_root == Some(dest))
        {
            return MirrorScan::Stop;
        }
        if is_mirror_preamble(stmt, site.slice, value_root, index_root, temps, copy_src) {
            continue;
        }
        if stmt_mentions_slice(stmt, site.slice) {
            return MirrorScan::Stop;
        }
    }
    MirrorScan::Miss
}

fn unique_linear_pred(
    body: &Unstructured,
    llbc: &Llbc,
    dest_bb: usize,
    forward_blocks: &[bool],
    visited: &[bool],
) -> Option<usize> {
    let mut found = None;
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks.get(bb).copied().unwrap_or(false) {
            continue;
        }
        if !visited.get(bb).copied().unwrap_or(false) {
            continue;
        }
        let hits = match block.term_ref(llbc) {
            Ok(TermKind::Goto { target }) => *target as usize == dest_bb,
            Ok(TermKind::Assert { target, .. }) => *target as usize == dest_bb,
            _ => false,
        };
        if hits {
            if found.is_some() {
                return None;
            }
            found = Some(bb);
        }
    }
    found
}

fn unique_goto_or_assert_succ(
    block: &majit_charon_reader::ullbc::BasicBlock,
    llbc: &Llbc,
) -> Option<usize> {
    match block.term_ref(llbc) {
        Ok(TermKind::Goto { target }) => Some(*target as usize),
        Ok(TermKind::Assert { target, .. }) => Some(*target as usize),
        _ => None,
    }
}

/// A slice-alias Set is mirrored when `slice[idx] = value` of the same
/// operands sits in the Set block or immediately across its Goto/Assert
/// boundary. rustc emits the Set as a Call terminator, then a BoundsCheck
/// Assert (`RawPtr` of `Deref(slice)` + `PtrMetadata` + `Lt`), then the
/// Index store; each side's temps are fresh copies of the same sources
/// (`match_signature`).
fn find_mirror_store(
    body: &Unstructured,
    llbc: &Llbc,
    site: &SliceSetSite,
    copy_src: &[Option<usize>],
    const_of: &[Option<usize>],
    forward_blocks: &[bool],
    visited: &[bool],
) -> Option<(usize, usize)> {
    let scan = |bb: usize, reverse: bool, temps: &mut HashSet<usize>| -> MirrorScan {
        let Some(block) = body.body().get(bb) else {
            return MirrorScan::Miss;
        };
        scan_block_for_mirror(block, site, copy_src, const_of, llbc, reverse, temps)
    };
    let mut before_temps = HashSet::new();
    match scan(site.bb, true, &mut before_temps) {
        MirrorScan::Found(si) => return Some((site.bb, si)),
        // An intervening slice access or a reassigned value/index in the
        // Set block ends the backward search: an earlier store in the
        // unique linear predecessor is no longer the mirror.
        MirrorScan::Stop => {}
        MirrorScan::Miss => {
            if let Some(pred) = unique_linear_pred(body, llbc, site.bb, forward_blocks, visited) {
                let mut pred_temps = HashSet::new();
                match scan(pred, true, &mut pred_temps) {
                    MirrorScan::Found(si) => return Some((pred, si)),
                    MirrorScan::Stop | MirrorScan::Miss => {}
                }
            }
        }
    }
    let mut bb = site.succ;
    let mut temps = HashSet::new();
    for _ in 0..6 {
        if bb >= body.body().len() {
            break;
        }
        if !forward_blocks.get(bb).copied().unwrap_or(false) {
            break;
        }
        match scan(bb, false, &mut temps) {
            MirrorScan::Found(si) => return Some((bb, si)),
            MirrorScan::Stop => return None,
            MirrorScan::Miss => {}
        }
        match unique_goto_or_assert_succ(&body.body()[bb], llbc) {
            Some(next) => bb = next,
            None => break,
        }
    }
    None
}

/// Rewrite only the leaves that do not need a slot-index model. Used when
/// the full bracket plan refuses (dynamic `publish`, an unmodeled walker)
/// so `gc_current_object_address` still does not residualize. ReloadTop
/// stays on the full plan (`shadowcolor.py` `postprocess_double_check`).
fn independent_leaf_plan(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
) -> Option<Plan> {
    let mut plan = Plan {
        specials: HashMap::new(),
        removed: HashMap::new(),
        inserted_after: HashMap::new(),
        terms: HashMap::new(),
        slot_count: 0,
        slot_ty: None,
        slot_tys: HashMap::new(),
        pin_count: HashMap::new(),
        unreachable: Vec::new(),
        had_reload: false,
        reload_src: None,
        retype: HashMap::new(),
    };
    for (bb, block) in body.body().iter().enumerate() {
        let Ok(TermKind::Call { call, target, .. }) = block.term_ref(llbc) else {
            continue;
        };
        let Some((leaf, method)) =
            classify_or_look_through_with_root_stack(call, llbc, root_stack, in_flight, true)
        else {
            continue;
        };
        if !leaf_is_depth_independent(leaf) {
            continue;
        }
        let term_json = block.terminator.kind_value();
        let args_json = &term_json["Call"]["call"]["args"];
        let dest_json = &term_json["Call"]["dest"];
        let arg0 = usize::from(method);
        let stmts = match leaf {
            Leaf::Identity => {
                let Some(src) = args_json
                    .as_array()
                    .and_then(|args| args.get(arg0))
                    .map(copy_operand_json)
                else {
                    continue;
                };
                vec![assign_json(
                    dest_json.clone(),
                    json!({ "Use": [src, "Yes"] }),
                )]
            }
            Leaf::Open
            | Leaf::Close
            | Leaf::Base
            | Leaf::Len
            | Leaf::Pin
            | Leaf::PinIfOwned
            | Leaf::Publish
            | Leaf::Normalize
            | Leaf::NormalizeMoved
            | Leaf::RootsMoved
            | Leaf::Get
            | Leaf::Set
            | Leaf::CopyRange
            | Leaf::ItemsOpen
            | Leaf::ItemsPush
            | Leaf::ItemsNop
            | Leaf::ItemsLen
            | Leaf::ItemsIsEmpty
            | Leaf::ItemsGet
            | Leaf::ItemsClose
            | Leaf::GuardNew
            | Leaf::GuardRoot
            | Leaf::ReloadTop
            | Leaf::SlotTop
            | Leaf::CacheSlot
            | Leaf::ResolveSlot
            | Leaf::RawPush
            | Leaf::RawGet
            | Leaf::RawPopTo
            | Leaf::PublishArgArray
            | Leaf::ReloadArgSlots
            | Leaf::SetArgSlots
            | Leaf::Unmodeled => continue,
        };
        plan.terms.insert(
            bb,
            TermRewrite {
                target: *target,
                stmts,
            },
        );
    }
    if plan.terms.is_empty() {
        None
    } else {
        Some(plan)
    }
}

/// Take the else edge of every branch on a [`Leaf::NormalizeMoved`] or
/// [`Leaf::RootsMoved`] answer.
///
/// The rewrite answers that call `false`: a jitcode holds the published list
/// itself, and the collector updates its items in place. The arm that rebuilds
/// a native copy from the slots is then unreachable, the way
/// `constfold.py` `constant_fold_graph` drops the links of a constant
/// exitswitch, so the walk must not have to model it. `None`: nothing folded.
///
/// Only the erased body may carry this. A body that keeps its bracket still
/// calls the leaf, and its rebuild arm runs. The walk over the folded body
/// proves the `false` of a [`Leaf::RootsMoved`]
/// ([`list_compared_with_its_own_slots`]) and refuses the body otherwise.
fn fold_moved_branches(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    in_flight: &[u64],
) -> (Option<Unstructured>, HashMap<usize, (Leaf, bool)>) {
    let forward_blocks = super::forward_reachable_mask(llbc, body);
    let mut classified: HashMap<usize, (Leaf, bool)> = HashMap::new();
    let mut answers: HashSet<usize> = HashSet::new();
    for (bb, block) in body.body().iter().enumerate() {
        if forward_blocks[bb]
            && let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && let Some(class) =
                classify_or_look_through_with_root_stack(call, llbc, root_stack, in_flight, true)
        {
            classified.insert(bb, class);
            if matches!(class.0, Leaf::NormalizeMoved | Leaf::RootsMoved)
                && let Some(dest) = place_local(&call.dest)
            {
                answers.insert(dest);
            }
        }
    }
    if answers.is_empty() {
        return (None, classified);
    }
    let def_counts = local_def_counts(body, llbc, &forward_blocks);
    let (copy_src, _) = unique_use_origins(body, llbc, &forward_blocks);
    // `local_def_counts` counts a mutable borrow too, so a count of one on
    // every local from the tested one back to the call leaves no other write.
    let is_the_answer = |mut local: usize| {
        let mut seen = HashSet::new();
        while seen.insert(local) && def_counts.get(local) == Some(&1) {
            match copy_src.get(local).copied().flatten() {
                Some(src) => local = src,
                None => return answers.contains(&local),
            }
        }
        false
    };
    let mut out: Option<Unstructured> = None;
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb] {
            continue;
        }
        let Ok(TermKind::Switch {
            discr,
            targets: SwitchTargets::If(_, otherwise),
        }) = block.term_ref(llbc)
        else {
            continue;
        };
        if operand_local(discr).is_some_and(is_the_answer) {
            out.get_or_insert_with(|| body.clone()).body_mut()[bb]
                .set_terminator_kind(json!({ "Goto": { "target": otherwise } }));
        }
    }
    (out, classified)
}

/// Rewrite `fd`'s body with its root brackets scalar-replaced.
///
/// `Ok(None)`: the body has no bracket.  `Err`: it has one this pass refuses;
/// the reason names the shape.
pub(super) fn erase_shadow_stack(
    fd: &FunDecl,
    body: &Unstructured,
    llbc: &Llbc,
) -> Result<Option<Unstructured>, Refusal> {
    let root_stack = super::RootStackState::new(llbc);
    erase_shadow_stack_with_root_stack(fd, body, llbc, &root_stack)
}

pub(super) fn erase_shadow_stack_with_root_stack(
    fd: &FunDecl,
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
) -> Result<Option<Unstructured>, Refusal> {
    if fd.body.is_none() {
        return Ok(None);
    }
    // The root-stack runtime itself implements the leaves this pass removes;
    // its bodies stay as written for the callers that keep their brackets.
    let name = fd.item_meta.name_path_str();
    if runtime_shadow_stack_body(name)
        || classify_raw_shadow_stack_leaf(fd).is_some()
        || super::frame_anchor::is_helper(fd, llbc)
    {
        return Ok(None);
    }
    // `body` keeps every extracted block at its original index (promoted
    // constants already spliced). The walk records only blocks reached from
    // bb0; `on_unwind` is not a successor, so a cleanup block stays in the
    // body and is not entered. Rewriting against any other numbering is how
    // a same-block array publish was refused as unresolved.
    //
    // The JSON rebuild parses every terminator kind. A body with no bracket
    // never reads that tree (`analyze` returns `None`), so build it only
    // once a plan exists.
    let (folded, classified) = fold_moved_branches(body, llbc, root_stack, &[fd.def_id]);
    let preclassified = if folded.is_none() {
        Some(classified)
    } else {
        None
    };
    let erasable = folded.as_ref().unwrap_or(body);
    let (body, plan) = match analyze_in_with_preclassified(
        erasable,
        llbc,
        root_stack,
        &[fd.def_id],
        true,
        preclassified,
    ) {
        Ok(Some(plan)) => (erasable, plan),
        Ok(None) => return Ok(None),
        // The bracket stays, so the rebuild arms stay reachable too.
        Err(reason) => match independent_leaf_plan(body, llbc, root_stack, &[fd.def_id]) {
            Some(plan) => (body, plan),
            None => return Err(reason),
        },
    };
    let mut out = body.clone();
    // Slot locals. Seed them in bb0 so a merge whose predecessors pinned
    // different counts still has every extra slot assigned on the short
    // arms: those locals are live through the shared suffix. A later
    // switch that restores reads the arm's own pin, which overwrote the
    // seed.
    let slot_seed = if plan.slot_count > 0 {
        let tys: Result<Vec<Value>, Refusal> = (0..plan.slot_count)
            .map(|k| {
                plan.slot_tys
                    .get(&k)
                    .cloned()
                    .or_else(|| plan.slot_ty.clone())
                    .ok_or_else(|| "slot-untyped".into())
            })
            .collect();
        let tys = tys?;
        let seeds: Vec<Option<Value>> = tys.iter().map(|ty| slot_seed_rvalue(body, ty)).collect();
        let base = out.locals.locals.len();
        for (k, ty) in tys.iter().enumerate() {
            out.locals.locals.push(Local {
                index: (base + k) as u64,
                name: None,
                span: body.span.clone(),
                ty: serde_json::from_value::<TyRef>(ty.clone())
                    .map_err(|_| "rewritten-body-unparsable")?,
            });
        }
        Some((base, tys, seeds))
    } else {
        None
    };
    for (bb, block) in out.body_mut().iter_mut().enumerate() {
        // An unreachable block may still name a guard or an index whose
        // definition is gone; nothing runs it.
        if plan.unreachable.contains(&bb) {
            block.statements.clear();
            block.set_terminator_kind(json!({ "Abort": "UnwindTerminate" }));
            continue;
        }
        let removed = plan.removed.get(&bb);
        let term = plan.terms.get(&bb);
        let has_inserts = plan.inserted_after.keys().any(|(b, _)| *b == bb);
        let seed_here = bb == 0
            && slot_seed
                .as_ref()
                .is_some_and(|(_, _, seeds)| seeds.iter().any(Option::is_some));
        if removed.is_none() && term.is_none() && !has_inserts && !seed_here {
            continue;
        }
        let creating = seed_here
            || term.is_some_and(|t| !t.stmts.is_empty())
            || plan
                .inserted_after
                .iter()
                .any(|((b, _), extra)| *b == bb && !extra.is_empty());
        let span = match block.terminator.span.clone() {
            Some(span) => span,
            None if creating => return Err("rewritten-body-unparsable".into()),
            None => body.span.clone(),
        };
        let make_stmt = |kind: Value| Statement::from_kind(kind, span.clone());
        let old = std::mem::take(&mut block.statements);
        let mut new = Vec::with_capacity(old.len() + plan.slot_count);
        if seed_here && let Some((base, tys, seeds)) = &slot_seed {
            for (k, (ty, rv)) in tys.iter().zip(seeds.iter()).enumerate() {
                if let Some(rv) = rv {
                    new.push(make_stmt(assign_json(
                        local_place_json(*base + k, ty),
                        rv.clone(),
                    )));
                }
            }
        }
        for (si, stmt) in old.into_iter().enumerate() {
            if !removed.is_some_and(|r| r.contains(&si)) {
                new.push(stmt);
            }
            if let Some(extra) = plan.inserted_after.get(&(bb, si)) {
                new.extend(extra.iter().cloned().map(make_stmt));
            }
        }
        if let Some(term) = term {
            new.extend(term.stmts.iter().cloned().map(make_stmt));
            block.set_terminator_kind(json!({ "Goto": { "target": term.target } }));
        }
        block.statements = new;
    }
    retype_paired_guard_in_body_with_cache(&mut out, llbc, &root_stack.ty_is_gc_word_cache);
    apply_take_dest_retype(&mut out, &plan.retype, llbc);
    init_unassigned_slot_locals(&mut out, &plan)?;
    Ok(Some(out))
}

fn apply_take_dest_retype(body: &mut Unstructured, retype: &HashMap<usize, Value>, llbc: &Llbc) {
    if retype.is_empty() {
        return;
    }
    let empty: HashSet<usize> = HashSet::new();
    for (i, loc) in body.locals.locals.iter_mut().enumerate() {
        if let Some(ty) = retype.get(&i) {
            loc.ty = json_to_tyref(ty);
        }
    }
    for block in body.body_mut() {
        for stmt in &mut block.statements {
            let mut kind = stmt.kind_value().clone();
            rewrite_places_in_value(&mut kind, retype, &empty, llbc);
            stmt.set_kind(kind);
        }
        let mut term = block.terminator.kind_value().clone();
        rewrite_places_in_value(&mut term, retype, &empty, llbc);
        block.set_terminator_kind(term);
    }
}

fn ty_ref_json(ty: &TyRef) -> Value {
    super::tyref_as_json(ty)
}

/// Whether `body` contains a root-bracket opener (`Leaf::Open` /
/// `Leaf::ItemsOpen` / `Leaf::GuardNew`).
fn body_has_root_bracket_opener(body: &Unstructured, llbc: &Llbc) -> bool {
    body.body().iter().any(|bb| {
        matches!(
            bb.term_ref(llbc),
            Ok(TermKind::Call { call, .. })
                if matches!(
                    classify_call(call, llbc).map(|(leaf, _)| leaf),
                    Some(Leaf::Open | Leaf::ItemsOpen | Leaf::GuardNew)
                )
        )
    })
}

/// Type / const generic parameters on the declaration. Trait clauses
/// alone do not count: an inherent method may carry them without being
/// `from_pinned_slot<T>`.
fn fun_decl_has_generic_type_or_const_params(fd: &FunDecl) -> bool {
    fd.generics
        .as_ref()
        .is_some_and(|g| g.has_types || g.has_const_generics)
}

/// Generic type / const arguments on the Call. A missing Regular
/// `generics` object cannot be told from a generic helper, so skip.
/// Generic helpers such as `from_pinned_slot<T>` are not spliced in
/// this first cut; `inline.py auto_inline_graphs` still sees them later.
fn call_has_generic_type_or_const_args(call: &majit_charon_reader::ullbc::CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return true;
    };
    let Some(obj) = reg.generics.as_object() else {
        return true;
    };
    let nonempty = |key: &str| {
        obj.get(key)
            .and_then(Value::as_array)
            .is_some_and(|items| !items.is_empty())
    };
    nonempty("types") || nonempty("const_generics")
}

/// `WarmRunnerDesc.__init__` → `prejit_optimizations` →
/// `backend_optimizations` → `inline.auto_inline_graphs`
/// (`always_inline(graph)` forces inlining of `_always_inline_` graphs;
/// a failure raises `CannotInline`). `ShadowStackFrameworkGCTransformer.push_roots`
/// / `pop_roots` run afterwards on the inlined graphs. Erase is the inverse
/// of that transform, so it must see the same post-inline shape: splice
/// `_always_inline_` stack helpers into a body that already opens a bracket,
/// then `analyze` the inlined CFG.
fn inline_stack_helpers(
    fd: &FunDecl,
    body: &Unstructured,
    llbc: &Llbc,
    always_inline: &dyn Fn(&FunDecl) -> bool,
) -> Option<Unstructured> {
    if !body_has_root_bracket_opener(body, llbc) {
        return None;
    }
    let mut spliced = body.clone();
    let mut n_spliced = 0u32;
    loop {
        let mut found: Option<(usize, u64)> = None;
        for (i, bb) in spliced.body().iter().enumerate() {
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            if classify_call(call, llbc).is_some() || call_is_anchor_identity(call, llbc) {
                continue;
            }
            let Some(cfd) = callee_fun_decl(call, llbc) else {
                continue;
            };
            if !always_inline(cfd) || cfd.def_id == fd.def_id {
                continue;
            }
            if fun_decl_has_generic_type_or_const_params(cfd)
                || call_has_generic_type_or_const_args(call)
            {
                continue;
            }
            // Depth-neutral hinted callees are left to the flow-level
            // `inline.rs`; only `refuses_erase` helpers (LeavesAbove /
            // ParamSlots / ReturnsIndex) are spliced here.
            if !resolved_callee_effect(call, llbc, &|id| callee_effect_of(llbc, id)).refuses_erase()
            {
                continue;
            }
            let Some(fun_id) = call_fun_decl_id(call) else {
                continue;
            };
            if cfd.unstructured().is_none() {
                continue;
            }
            found = Some((i, fun_id));
            break;
        }
        let Some((call_bb, fun_id)) = found else {
            break;
        };
        if n_spliced >= 64 {
            crate::decline::record(
                crate::decline::gate::SHADOW_STACK_ERASE,
                "always-inline-limit",
                format_args!("{}", fd.item_meta.name_path_str()),
            );
            return None;
        }
        let callee_body = llbc.fn_by_id(fun_id).and_then(|cfd| cfd.unstructured())?;
        if splice_call_site(&mut spliced, call_bb, &callee_body).is_err() {
            return None;
        }
        n_spliced += 1;
    }
    (n_spliced > 0).then_some(spliced)
}

/// [`erase_shadow_stack`] after splicing the `always_inline` stack helpers,
/// falling back to the body as extracted when the spliced body does not
/// erase. Shared by [`erase_or_keep_with_root_stack`] and the census helper
/// `gcroot::erased_root_bracket_guards`, so both make one decision.
pub(super) fn erase_after_inlining_with_root_stack(
    fd: &FunDecl,
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    always_inline: &dyn Fn(&FunDecl) -> bool,
) -> Result<Option<Unstructured>, Refusal> {
    if let Some(spliced) = inline_stack_helpers(fd, body, llbc, always_inline) {
        if let Ok(Some(erased)) = erase_shadow_stack_with_root_stack(fd, &spliced, llbc, root_stack)
        {
            return Ok(Some(erased));
        }
    }
    erase_shadow_stack_with_root_stack(fd, body, llbc, root_stack)
}

/// [`erase_shadow_stack`], falling back to the body as extracted.  A refusal is
/// counted under its reason.
///
/// `WarmRunnerDesc.__init__` → `prejit_optimizations` →
/// `backend_optimizations` → `inline.auto_inline_graphs` (`always_inline(graph)`
/// forces inlining of `_always_inline_` graphs; a failure raises
/// `CannotInline`). `ShadowStackFrameworkGCTransformer.push_roots` /
/// `pop_roots` run afterwards on the inlined graphs. Erase is the inverse
/// of that transform, so it splices those helpers before `analyze`.
#[cfg(test)]
pub(super) fn erase_or_keep(
    fd: &FunDecl,
    body: Unstructured,
    llbc: &Llbc,
    always_inline: &dyn Fn(&FunDecl) -> bool,
) -> Unstructured {
    let root_stack = super::RootStackState::new(llbc);
    erase_or_keep_with_root_stack(fd, body, llbc, &root_stack, always_inline)
}

pub(super) fn erase_or_keep_with_root_stack(
    fd: &FunDecl,
    body: Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    always_inline: &dyn Fn(&FunDecl) -> bool,
) -> Unstructured {
    match erase_after_inlining_with_root_stack(fd, &body, llbc, root_stack, always_inline) {
        Ok(Some(erased)) => erased,
        Ok(None) => {
            let mut body = body;
            retype_paired_guard_in_body_with_cache(
                &mut body,
                llbc,
                &root_stack.ty_is_gc_word_cache,
            );
            body
        }
        Err(reason) => {
            match &reason {
                Cow::Borrowed(class) => crate::decline::record(
                    crate::decline::gate::SHADOW_STACK_ERASE,
                    class,
                    format_args!("{}", fd.item_meta.name_path_str()),
                ),
                Cow::Owned(detail) => crate::decline::record_reason(
                    crate::decline::gate::SHADOW_STACK_ERASE,
                    "unmodeled-use",
                    detail,
                    fd.item_meta.name_path_str(),
                ),
            }
            let mut body = body;
            retype_paired_guard_in_body_with_cache(
                &mut body,
                llbc,
                &root_stack.ty_is_gc_word_cache,
            );
            body
        }
    }
}

/// Census-path only: every local body's walk under the registered
/// effects must equal the registered effect. A registered Observes
/// whose own walk is clean (`why=-`) is the sticky-fixpoint bug.
/// `callee_effect_of` must not answer `None` when the field tables
/// hold a non-`None` product (depth-neutral overlay vs tables).
fn debug_check_registered_effects_match_rewalk(llbc: &Llbc) {
    let collect_all = std::env::var_os("PYRE_SS_COLLECT_ALL").is_some();
    let effect = |identity: &str| callee_effect_of(llbc, identity);
    let mut mismatches = 0usize;
    let mut overlay_hides = 0usize;
    for fd in llbc.iter_local_fns() {
        let Some(body) = fd.unstructured() else {
            continue;
        };
        let identity = super::scope_owner_identity(llbc, fd);
        let registered = effect(&identity);
        let walked = stack_walk(&body, llbc, &effect).effect();
        let assembled = assembled_effect_from_tables(llbc, &identity);
        if !assembled.is_none() && registered.is_none() {
            overlay_hides += 1;
            let name = fd.item_meta.name_path_str();
            let msg = format!(
                "stack-effect overlay: {name} identity={identity} tables {} callee_effect_of None",
                assembled.describe()
            );
            if collect_all {
                eprintln!("[table-overlay-disagree] {msg}");
            } else {
                panic!("{msg}");
            }
        }
        if registered != walked {
            mismatches += 1;
            let name = fd.item_meta.name_path_str();
            let why = stack_walk(&body, llbc, &effect)
                .why
                .as_deref()
                .unwrap_or("-")
                .to_string();
            let msg = format!(
                "stack-effect invariant: {name} identity={identity} registered {} rewalk {} why={why}",
                registered.describe(),
                walked.describe(),
            );
            if collect_all {
                eprintln!("[mismatch] {msg}");
            } else {
                panic!("{msg}");
            }
        }
    }
    if collect_all {
        eprintln!(
            "[mismatch-summary] crate={} mismatches={} overlay_hides={}",
            llbc.crate_name(),
            mismatches,
            overlay_hides
        );
    }
}

/// Scalar-replace one named body and report the outcome. Skips the
/// registered-effect invariant so a single CALL_KW binder can be diagnosed
/// when a different function's rewalk disagrees.
pub fn erase_named(llbc: &Llbc, suffix: &str) -> String {
    ensure_stack_sensitive_fns(llbc);
    let Some(fd) = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path().ends_with(suffix))
    else {
        return "missing".into();
    };
    let Some(body) = fd.unstructured() else {
        return "no-body".into();
    };
    match erase_shadow_stack(fd, &body, llbc) {
        Ok(Some(_)) => "erased".into(),
        Ok(None) => "no-bracket".into(),
        Err(reason) => {
            let walk = stack_walk(&body, llbc, &|identity| callee_effect_of(llbc, identity));
            let callee = first_non_none_callee(&body, llbc);
            format!(
                "{reason} why={} callee={} effect={}",
                walk.why.as_deref().unwrap_or("-"),
                callee.as_ref().map(|(p, _)| p.as_str()).unwrap_or("-"),
                callee
                    .as_ref()
                    .map(|(_, effect)| effect.as_str())
                    .unwrap_or("-"),
            )
        }
    }
}

/// One local body's scalar-replace outcome: `"erased"`, `"no-bracket"`,
/// `"missing"`, `"opaque"`, or the refusal reason. Targeted dump so a
/// leftover `push_roots` test does not walk the whole artefact (`census`).
#[cfg(test)]
pub fn erase_status(llbc: &Llbc, name: &str) -> Cow<'static, str> {
    ensure_stack_sensitive_fns(llbc);
    let Some(fd) = llbc.local_fn(name) else {
        return Cow::Borrowed("missing");
    };
    let Some(body) = fd.unstructured() else {
        return Cow::Borrowed("opaque");
    };
    match erase_shadow_stack(fd, &body, llbc) {
        Ok(Some(_)) => Cow::Borrowed("erased"),
        Ok(None) => Cow::Borrowed("no-bracket"),
        Err(reason) => reason,
    }
}

/// Every local body with a root bracket, bucketed by what the scalar
/// replacement did with it: `"erased"`, or the refusal reason.  The subject
/// list names the bodies in each bucket.
pub fn census(llbc: &Llbc) -> std::collections::BTreeMap<&'static str, Vec<String>> {
    ensure_stack_sensitive_fns(llbc);
    debug_check_registered_effects_match_rewalk(llbc);
    let detail = std::env::var("CENSUS_DETAIL").is_ok();
    let mut out: std::collections::BTreeMap<&'static str, Vec<String>> = Default::default();
    for fd in llbc.iter_local_fns() {
        let Some(body) = fd.unstructured() else {
            continue;
        };
        let bucket = match erase_shadow_stack(fd, &body, llbc) {
            Ok(Some(_)) => "erased",
            Ok(None) => continue,
            Err(Cow::Borrowed(reason)) => reason,
            Err(Cow::Owned(_)) => "unmodeled-use",
        };
        let name = fd.item_meta.name_path();
        if detail {
            let walk = stack_walk(&body, llbc, &|identity| callee_effect_of(llbc, identity));
            let callee = first_non_none_callee(&body, llbc);
            eprintln!(
                "[census-detail] {name}:{bucket} why={} callee={} effect={}",
                walk.why.as_deref().unwrap_or("-"),
                callee.as_ref().map(|(p, _)| p.as_str()).unwrap_or("-"),
                callee
                    .as_ref()
                    .map(|(_, effect)| effect.describe())
                    .unwrap_or_else(|| "-".to_string()),
            );
        }
        out.entry(bucket).or_default().push(name);
    }
    out
}

// ---------------------------------------------------------------------------
// Stack effects a caller cannot see past
// ---------------------------------------------------------------------------

/// Stack depth relative to a body's entry.
/// `Known(d)` is exact. `AtLeast(d)` is a lower bound: a publish of
/// unknown length or a LeavesAbove callee ran at that depth.
/// `Unknown` is no bound (a Close of an unknown guard, or a join of
/// incompatible depths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Depth {
    Known(usize),
    /// Lower bound relative to entry. `Above` was `AtLeast(1)`.
    AtLeast(usize),
    Unknown,
}

impl Depth {
    /// The body holds at least one slot of its own.
    fn above_entry(self) -> bool {
        matches!(self, Depth::Known(1..) | Depth::AtLeast(1..))
    }

    fn lower_bound(self) -> Option<usize> {
        match self {
            Depth::Known(d) | Depth::AtLeast(d) => Some(d),
            Depth::Unknown => None,
        }
    }

    fn join(self, other: Depth) -> Depth {
        if self == other {
            self
        } else {
            match (self.lower_bound(), other.lower_bound()) {
                (Some(a), Some(b)) => {
                    let m = a.min(b);
                    if self == Depth::Known(m) && other == Depth::Known(m) {
                        Depth::Known(m)
                    } else {
                        Depth::AtLeast(m)
                    }
                }
                _ => Depth::Unknown,
            }
        }
    }

    fn add(self, n: usize) -> Depth {
        match self {
            Depth::Known(d) => Depth::Known(d + n),
            Depth::AtLeast(d) => Depth::AtLeast(d + n),
            Depth::Unknown => Depth::Unknown,
        }
    }

    fn checked_sub(self, n: usize) -> Option<Depth> {
        match self {
            Depth::Known(d) => d.checked_sub(n).map(Depth::Known),
            Depth::AtLeast(_) | Depth::Unknown => Some(Depth::Unknown),
        }
    }

    /// The depth after a callee that may leave slots behind, or a
    /// publish of unknown length: `Known(d)` becomes `AtLeast(d)`.
    fn after_unknown_push(self) -> Depth {
        match self {
            Depth::Known(d) | Depth::AtLeast(d) => Depth::AtLeast(d),
            Depth::Unknown => Depth::Unknown,
        }
    }
}

/// Effect of a callee on the caller's shadow stack.
/// `observes` and `leaves_above` are independent: a body that reads
/// below entry can also return with slots still published, and a caller
/// whose bracket is erased has no Close left to rewind them.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
struct CalleeEffect {
    observes: bool,
    leaves_above: bool,
    param_slots: Vec<u8>,
    /// Every reachable `Return` yields an own index (>= entry).
    returns_index: bool,
}

impl CalleeEffect {
    fn none() -> Self {
        Self::default()
    }

    /// Reads below entry and returns at entry depth on every path.
    #[cfg(test)]
    fn observes() -> Self {
        Self {
            observes: true,
            leaves_above: false,
            param_slots: Vec::new(),
            returns_index: false,
        }
    }

    /// Reads below entry and may end at any depth.
    fn worst() -> Self {
        Self {
            observes: true,
            leaves_above: true,
            param_slots: Vec::new(),
            returns_index: false,
        }
    }

    /// The erased caller cannot keep this call: something the callee
    /// publishes or indexes outlives it, and nothing rewinds a leftover
    /// once the caller's Open / Close are gone.
    fn refuses_erase(&self) -> bool {
        self.leaves_above || !self.param_slots.is_empty() || self.returns_index
    }

    #[cfg(test)]
    fn leaves_above() -> Self {
        Self {
            observes: false,
            leaves_above: true,
            param_slots: Vec::new(),
            returns_index: false,
        }
    }

    fn is_none(&self) -> bool {
        !self.observes && !self.leaves_above && self.param_slots.is_empty() && !self.returns_index
    }

    /// `GraphAnalyzer.bottom_result`: most optimistic answer.
    /// `returns_index` is a must-property (`true ≼ false`), so bottom
    /// still claims it. `RaiseAnalyzer.bottom_result` is `False`
    /// (cannot raise) for the same reason: unseen / in-progress graphs
    /// are optimistic until `Dependency.merge_with_result` / `leave_with`.
    fn bottom() -> Self {
        Self {
            observes: false,
            leaves_above: false,
            param_slots: Vec::new(),
            returns_index: true,
        }
    }

    /// Pointwise join: `observes` / `leaves_above` OR, `param_slots`
    /// union (sorted, dedup), `returns_index` AND.
    /// `BoolGraphAnalyzer.join_two_results` is OR; the must-field uses
    /// the dual. `WriteAnalyzer.join_two_results` is set union.
    fn join_two_results(&self, other: &Self) -> Self {
        let mut param_slots = self.param_slots.clone();
        for &p in &other.param_slots {
            if !param_slots.contains(&p) {
                param_slots.push(p);
            }
        }
        param_slots.sort_unstable();
        Self {
            observes: self.observes || other.observes,
            leaves_above: self.leaves_above || other.leaves_above,
            param_slots,
            returns_index: self.returns_index && other.returns_index,
        }
    }

    /// Product order: `self ≼ other` iff other is at least as severe
    /// on every field (`false ≼ true` OR-fields, `⊆` on `param_slots`,
    /// `true ≼ false` on `returns_index`).
    fn leq(&self, other: &Self) -> bool {
        (!self.observes || other.observes)
            && (!self.leaves_above || other.leaves_above)
            && self
                .param_slots
                .iter()
                .all(|p| other.param_slots.contains(p))
            && (!other.returns_index || self.returns_index)
    }

    fn describe(&self) -> String {
        format!(
            "{}(observes={} leaves_above={} param_slots={:?} returns_index={})",
            self.as_str(),
            self.observes,
            self.leaves_above,
            self.param_slots,
            self.returns_index
        )
    }

    fn as_str(&self) -> &'static str {
        if self.observes && self.leaves_above {
            "ObservesLeaves"
        } else if self.observes {
            "Observes"
        } else if !self.param_slots.is_empty() {
            "ParamSlots"
        } else if self.leaves_above {
            "LeavesAbove"
        } else if self.returns_index {
            "ReturnsIndex"
        } else {
            "None"
        }
    }
}

/// The origportal is the configured jitdriver's `portal` graph that
/// `rewrite_jit_merge_point` turns into `return portal_runner(*args)`
/// (`warmspot.py rewrite_jit_merge_point`).
fn resolved_callee_is_origportal_alias(llbc: &Llbc, path: &str) -> bool {
    llbc.is_rewritten_origportal_fn(&crate::front::mir::strip_crate_prefix(path))
}

/// Origportal is a property of the FunDecl, matched by the configured
/// jitdriver path (`rewritten_origportal_fns`).
fn is_origportal_alias_fd(llbc: &Llbc, fd: &FunDecl) -> bool {
    resolved_callee_is_origportal_alias(llbc, fd.item_meta.name_path_str())
}

/// Registered effect of `identity`: `None` if not sensitive or proven
/// neutral; otherwise the union of the sets it was registered in. A
/// sensitive identity in none of them comes from an artefact that did
/// not classify it, and is taken at its worst. `identity` is
/// [`super::scope_owner_identity`], matching
/// `GraphAnalyzer.analyze_direct_call` / `DependencyTracker` keyed by
/// graph, never by `ItemMeta::name_path`. Origportal aliases are
/// answered as none by [`resolved_callee_effect`] / [`is_origportal_alias_fd`],
/// not here: identities are not config paths.
fn assembled_effect_from_tables(llbc: &Llbc, identity: &str) -> CalleeEffect {
    CalleeEffect {
        observes: llbc.is_stack_observes_fn(identity),
        leaves_above: llbc.is_stack_leaves_above_fn(identity),
        param_slots: llbc.stack_param_slots(identity).unwrap_or_default(),
        returns_index: llbc.is_stack_returns_index_fn(identity),
    }
}

fn callee_effect_of(llbc: &Llbc, identity: &str) -> CalleeEffect {
    let assembled = assembled_effect_from_tables(llbc, identity);
    if llbc.is_stack_depth_neutral_fn(identity) {
        return CalleeEffect::none();
    }
    if assembled.is_none() && llbc.is_stack_sensitive_fn(identity) {
        return CalleeEffect::worst();
    }
    assembled
}

fn first_non_none_callee(body: &Unstructured, llbc: &Llbc) -> Option<(String, CalleeEffect)> {
    let forward_blocks = super::forward_reachable_mask(llbc, body);
    for (bb_idx, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && classify_call(call, llbc).is_none()
            && !call_is_anchor_identity(call, llbc)
            && let Some(identity) = callee_identity(call, llbc)
        {
            let effect = resolved_callee_effect(call, llbc, &|id| callee_effect_of(llbc, id));
            if !effect.is_none() {
                return Some((identity, effect));
            }
        }
    }
    None
}

fn callee_fun_decl<'a>(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &'a Llbc,
) -> Option<&'a FunDecl> {
    let majit_charon_reader::ullbc::CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    let id = super::regular_call_fun_decl_id(&reg.kind)?;
    llbc.fn_by_id(id)
}

/// The callee's `ItemMeta::name_path()`, for a statically resolved callee.
/// Name consumers (`mem_drop_scope_local`, observes-at-entry logging)
/// use this. Stack-effect tables key by [`callee_identity`].
fn callee_path(call: &majit_charon_reader::ullbc::CallPayload, llbc: &Llbc) -> Option<String> {
    callee_fun_decl(call, llbc).map(|fd| fd.item_meta.name_path())
}

/// [`super::scope_owner_identity`] of the resolved callee FunDecl.
/// `GraphAnalyzer.analyze_direct_call` / `DependencyTracker` key by graph;
/// this is that graph's existing identity string.
fn callee_identity(call: &majit_charon_reader::ullbc::CallPayload, llbc: &Llbc) -> Option<String> {
    callee_fun_decl(call, llbc).map(|fd| super::scope_owner_identity(llbc, fd))
}

/// Shared Call → effect resolution. An origportal-alias callee is none
/// before identity-keyed tables or `effect` are consulted.
fn resolved_callee_effect(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    effect: &dyn Fn(&str) -> CalleeEffect,
) -> CalleeEffect {
    let Some(fd) = callee_fun_decl(call, llbc) else {
        return CalleeEffect::none();
    };
    if is_origportal_alias_fd(llbc, fd) {
        return CalleeEffect::none();
    }
    effect(&super::scope_owner_identity(llbc, fd))
}

fn call_fun_decl_id(call: &majit_charon_reader::ullbc::CallPayload) -> Option<u64> {
    let majit_charon_reader::ullbc::CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    super::regular_call_fun_decl_id(&reg.kind)
}

fn call_returns_owned_scope(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
) -> bool {
    call_fun_decl_id(call).is_some_and(|id| {
        super::RootStackAnalyzer::new(llbc, root_stack).fn_returns_owned_scope(id)
    })
}

/// Dest owns the leftover this call publishes: the callee returns an own
/// index, and dest's Drop rewinds to that stored index.
fn dest_packages_leftover_index(
    call: &majit_charon_reader::ullbc::CallPayload,
    callee: &CalleeEffect,
    llbc: &Llbc,
) -> bool {
    callee.leaves_above
        && callee.returns_index
        && type_drop_rewinds_stored_index(&call.dest.ty, llbc)
}

/// Whether `body` pushes a leftover index into the value it returns, and
/// that value's Drop rewinds to the stored index (`shadowstack.py`
/// `push_roots` / `pop_roots`). The leftover is that returned guard, not
/// an abandoned slot on this body. Drop may rewind a stored field or look
/// through one helper that is handed a field of the receiver.
pub(super) fn body_packages_leftover_index_in_returned_guard(
    llbc: &Llbc,
    body: &Unstructured,
) -> bool {
    let mut push_dests = bit_set::BitSet::new();
    for block in body.body() {
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            continue;
        };
        if !matches!(classify_call(call, llbc), Some((Leaf::RawPush, false))) {
            continue;
        }
        if let Some(dest) = place_local(&call.dest) {
            push_dests.insert(dest);
        }
    }
    if push_dests.is_empty() {
        return false;
    }
    let Some(ret) = body.locals.locals.first() else {
        return false;
    };
    if type_drop_rewinds_stored_index(&ret.ty, llbc)
        && leftover_index_reaches_return(body, llbc, &push_dests)
    {
        return true;
    }
    // Token guard: Drop looks through one residual helper whose body
    // Close/RawPopTo (`shadowstack.py` `push_roots` / `pop_roots`). The
    // RawPush dest is stored in that helper's record keyed by `_0`, so
    // it does not reach `_0` as an ADT field.
    type_drop_looks_through_to_close(&ret.ty, llbc)
}

fn type_drop_looks_through_to_close(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(adt_id) = tyref_adt_id(ty, llbc) else {
        return false;
    };
    super::gc_root_registration::drop_method_id(llbc, adt_id)
        .and_then(|id| llbc.fn_by_id(id))
        .is_some_and(|fd| drop_body_looks_through_to_close(fd, llbc))
}

fn drop_body_looks_through_to_close(fd: &FunDecl, llbc: &Llbc) -> bool {
    let Some(body) = fd.unstructured_shared() else {
        return false;
    };
    let (bases, fields) = drop_receiver_index_copies(&body);
    body.body().iter().any(|block| {
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            return false;
        };
        if matches!(
            classify_call(call, llbc),
            Some((Leaf::Close | Leaf::RawPopTo, false))
        ) {
            return true;
        }
        let Some(id) = call_fun_decl_id(call) else {
            return false;
        };
        call.args
            .iter()
            .any(|arg| close_index_is_stored_field(std::slice::from_ref(arg), &bases, &fields))
            && helper_body_contains_close_or_raw_pop_to(llbc, id)
    })
}

fn helper_body_contains_close_or_raw_pop_to(llbc: &Llbc, id: u64) -> bool {
    let Some(fd) = llbc.fn_by_id(id) else {
        return false;
    };
    let Some(body) = fd.unstructured_shared() else {
        return false;
    };
    body.body().iter().any(|block| {
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            return false;
        };
        if call_is_close_or_raw_pop_to(call, llbc) {
            return true;
        }
        // One hop: the helper may residualize `LocalKey::with` (opaque),
        // with Close/RawPopTo on the FnOnce impl named on that call
        // (`shadowstack.py` `push_roots` / `pop_roots`).
        if let Some(nested) = call_fun_decl_id(call)
            && nested != id
            && fn_body_directly_closes_or_raw_pops_to(llbc, nested)
        {
            return true;
        }
        call_trait_impl_methods_close_or_raw_pop_to(call, llbc)
    })
}

fn call_is_close_or_raw_pop_to(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
) -> bool {
    matches!(
        classify_call(call, llbc),
        Some((Leaf::Close | Leaf::RawPopTo, false))
    )
}

fn fn_body_directly_closes_or_raw_pops_to(llbc: &Llbc, id: u64) -> bool {
    let Some(fd) = llbc.fn_by_id(id) else {
        return false;
    };
    let Some(body) = fd.unstructured_shared() else {
        return false;
    };
    body.body().iter().any(|block| {
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            return false;
        };
        call_is_close_or_raw_pop_to(call, llbc)
    })
}

fn call_trait_impl_methods_close_or_raw_pop_to(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
) -> bool {
    let majit_charon_reader::ullbc::CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    let mut impl_ids = Vec::new();
    collect_trait_impl_ids(reg.generics.0.as_ref(), &mut impl_ids);
    impl_ids.iter().any(|&impl_id| {
        llbc.trait_impl_methods_of_def(impl_id)
            .into_iter()
            .flatten()
            .flatten()
            .any(|method| {
                method
                    .fn_id
                    .is_some_and(|fn_id| fn_body_directly_closes_or_raw_pops_to(llbc, fn_id))
            })
    })
}

fn collect_trait_impl_ids(value: &Value, ids: &mut Vec<u64>) {
    match value {
        Value::Object(map) => {
            if let Some(id) = map
                .get("TraitImpl")
                .and_then(|node| node.get("id"))
                .and_then(Value::as_u64)
                && !ids.contains(&id)
            {
                ids.push(id);
            }
            for child in map.values() {
                collect_trait_impl_ids(child, ids);
            }
        }
        Value::Array(items) => {
            for child in items {
                collect_trait_impl_ids(child, ids);
            }
        }
        _ => {}
    }
}

fn leftover_index_reaches_return(
    body: &Unstructured,
    llbc: &Llbc,
    push_dests: &bit_set::BitSet,
) -> bool {
    let forward = super::forward_reachable_mask(llbc, body);
    let mut reaching = bit_set::BitSet::new();
    reaching.insert(0);
    loop {
        let before = reaching.count();
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, value)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_local(place) else {
                    continue;
                };
                if !reaching.contains(dest) {
                    continue;
                }
                match value {
                    Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) | Rvalue::UnaryOp(_, op) => {
                        if let Some(src) = operand_local(op) {
                            reaching.insert(src);
                        }
                    }
                    Rvalue::Aggregate(_, operands) => {
                        for op in operands {
                            if let Some(src) = operand_local(op) {
                                reaching.insert(src);
                            }
                        }
                    }
                    Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                        if let Some(local) = place_local(src)
                            .or_else(|| deref_of_local(src))
                            .or_else(|| tuple_field_of_local(src).map(|(base, _)| base))
                        {
                            reaching.insert(local);
                        }
                    }
                    _ => {}
                }
            }
        }
        if reaching.count() == before {
            break;
        }
    }
    push_dests.iter().any(|d| reaching.contains(d))
}

/// Dest type's destructor closes the shadow stack to an index stored in
/// a field of the receiver.
fn type_drop_rewinds_stored_index(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(adt_id) = tyref_adt_id(ty, llbc) else {
        return false;
    };
    super::gc_root_registration::drop_method_id(llbc, adt_id)
        .and_then(|id| llbc.fn_by_id(id))
        .is_some_and(|fd| drop_body_closes_stored_index(fd, llbc))
}

fn tyref_adt_id(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let node = super::tyref_node(ty, llbc)?;
    let node = super::strip_ty_indirections(node, llbc)?;
    super::adt_node_def_id(node)
}

fn drop_body_closes_stored_index(fd: &FunDecl, llbc: &Llbc) -> bool {
    let Some(body) = fd.unstructured_shared() else {
        return false;
    };
    let (bases, fields) = drop_receiver_index_copies(&body);
    body.body().iter().any(|block| {
        let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
            return false;
        };
        matches!(
            classify_call(call, llbc),
            Some((Leaf::Close | Leaf::RawPopTo, false))
        ) && close_index_is_stored_field(&call.args, &bases, &fields)
    })
}

fn close_index_is_stored_field(
    args: &[Operand],
    bases: &HashSet<usize>,
    fields: &HashSet<usize>,
) -> bool {
    let Some(arg) = args.first() else {
        return false;
    };
    match arg {
        Operand::Copy(place) | Operand::Move(place) => {
            if let Some(local) = place_local(place) {
                return fields.contains(&local);
            }
            tuple_field_of_local(place)
                .is_some_and(|(base, _)| bases.contains(&base) || fields.contains(&base))
        }
        Operand::Const(_) => false,
    }
}

/// Locals in a `Drop::drop` body that hold the receiver (`bases`) or a
/// field copied off it (`fields`). Close of a stored index reads one of
/// those fields, possibly through a temp.
fn drop_receiver_index_copies(body: &Unstructured) -> (HashSet<usize>, HashSet<usize>) {
    let mut bases = HashSet::from([1usize]);
    let mut fields = HashSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for block in body.body() {
            for stmt in &block.statements {
                if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                    continue;
                }
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_local(place) else {
                    continue;
                };
                let src = match rvalue {
                    Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) | Rvalue::UnaryOp(_, op) => {
                        match op {
                            Operand::Copy(p) | Operand::Move(p) => p,
                            Operand::Const(_) => continue,
                        }
                    }
                    Rvalue::Ref { place: p, .. } | Rvalue::RawPtr { place: p, .. } => p,
                    _ => continue,
                };
                if let Some((base, _)) = tuple_field_of_local(src)
                    && (bases.contains(&base) || fields.contains(&base))
                {
                    changed |= fields.insert(dest);
                    continue;
                }
                let local = place_local(src).or_else(|| deref_of_local(src));
                if local.is_some_and(|l| bases.contains(&l)) {
                    changed |= bases.insert(dest);
                } else if local.is_some_and(|l| fields.contains(&l)) {
                    changed |= fields.insert(dest);
                }
            }
        }
    }
    (bases, fields)
}

/// Locals that hold a nested owned guard this body received, plus the
/// borrows and copies the artefact passes as the method receiver.
fn owned_scope_receiver_locals(
    body: &Unstructured,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    forward_blocks: &[bool],
) -> HashSet<usize> {
    let mut owned = HashSet::new();
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb] {
            continue;
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && classify_call(call, llbc).is_none()
            && resolved_callee_effect(call, llbc, &|id| callee_effect_of(llbc, id)).refuses_erase()
            && call_returns_owned_scope(call, llbc, root_stack)
            && let Some(dest) = place_local(&call.dest)
        {
            owned.insert(dest);
        }
    }
    if owned.is_empty() {
        return owned;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (bb, block) in body.body().iter().enumerate() {
            if !forward_blocks[bb] {
                continue;
            }
            for stmt in &block.statements {
                if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                    continue;
                }
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_local(place) else {
                    continue;
                };
                if owned.contains(&dest) {
                    continue;
                }
                let src = match rvalue {
                    Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                        place_local(src).or_else(|| deref_of_local(src))
                    }
                    Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => {
                        place_local(src).or_else(|| deref_of_local(src))
                    }
                    _ => None,
                };
                if src.is_some_and(|l| owned.contains(&l)) {
                    owned.insert(dest);
                    changed = true;
                }
            }
        }
    }
    owned
}

/// The leftover this call publishes is a nested owned guard the caller
/// holds, or a ParamSlots read of that guard, not this body's slot locals.
fn callee_leftover_is_owned_scope(
    call: &majit_charon_reader::ullbc::CallPayload,
    llbc: &Llbc,
    root_stack: &super::RootStackState,
    owned: &HashSet<usize>,
) -> bool {
    let effect = resolved_callee_effect(call, llbc, &|id| callee_effect_of(llbc, id));
    if effect.observes {
        return false;
    }
    if call_returns_owned_scope(call, llbc, root_stack) {
        return true;
    }
    !effect.param_slots.is_empty()
        && !effect.leaves_above
        && !effect.returns_index
        && call
            .args
            .first()
            .and_then(operand_local)
            .is_some_and(|l| owned.contains(&l))
}

/// Result of the per-path shadow-stack walk.
struct StackWalk {
    /// `None` when every reachable return / unwind restores the entry
    /// depth and no instruction reads or writes a slot below it.
    why: Option<String>,
    /// A reachable block opened a `RootScope`. Unreachable open/close
    /// pairs do not set this.
    saw_open: bool,
    /// Some instruction reads or writes a slot below entry.
    reads_below: bool,
    /// Some reachable return / unwind is `Known(d>=1)` or `AtLeast(_)`.
    leaves_above: bool,
    /// Some reachable return / unwind is `Unknown`, or the walk bailed
    /// because depth grew in a loop.
    unknown_exit: bool,
    /// Parameter positions this body uses as shadow-stack indices.
    param_slots: Vec<u8>,
    /// Every reachable `Return` yields a local-0 own index (the value
    /// itself, a struct field, or a slice-derived index in `slice_bases`)
    /// with a lower bound relative to entry.
    returns_index: bool,
}

impl StackWalk {
    fn effect(&self) -> CalleeEffect {
        // An exit the walk could not bound may sit below entry (the
        // caller's slots are gone) or above it (slots are left), so it
        // sets both. The four fields are a product: Observes does not
        // clear `param_slots` / `returns_index`.
        let observes = self.reads_below || self.unknown_exit;
        CalleeEffect {
            observes,
            leaves_above: self.leaves_above || self.unknown_exit,
            param_slots: self.param_slots.clone(),
            returns_index: self.returns_index,
        }
    }
}

/// Depth-neutral: the walk's product is `None` and a `RootScope` opens
/// on some reachable path (`effect().is_none() && saw_open`).
#[cfg(test)]
fn body_is_depth_neutral(
    body: &Unstructured,
    llbc: &Llbc,
    effect: &dyn Fn(&str) -> CalleeEffect,
) -> bool {
    let walk = stack_walk(body, llbc, effect);
    walk.effect().is_none() && walk.saw_open
}

fn clear_tracked(
    dest: usize,
    params: &mut rustc_hash::FxHashMap<usize, u8>,
    param_pairs: &mut rustc_hash::FxHashMap<usize, u8>,
    indices: &mut rustc_hash::FxHashMap<usize, Depth>,
    pairs: &mut rustc_hash::FxHashMap<usize, Depth>,
    field_indices: &mut rustc_hash::FxHashMap<(usize, u64), Depth>,
    field_params: &mut rustc_hash::FxHashMap<(usize, u64), u8>,
) {
    params.remove(&dest);
    param_pairs.remove(&dest);
    indices.remove(&dest);
    pairs.remove(&dest);
    field_indices.retain(|&(l, _), _| l != dest);
    field_params.retain(|&(l, _), _| l != dest);
}

fn copy_field_maps(
    src: usize,
    dest: usize,
    field_indices: &mut rustc_hash::FxHashMap<(usize, u64), Depth>,
    field_params: &mut rustc_hash::FxHashMap<(usize, u64), u8>,
) {
    let idx: Vec<(u64, Depth)> = field_indices
        .iter()
        .filter(|((l, _), _)| *l == src)
        .map(|((_, f), k)| (*f, *k))
        .collect();
    for (f, k) in idx {
        field_indices.insert((dest, f), k);
    }
    let ps: Vec<(u64, u8)> = field_params
        .iter()
        .filter(|((l, _), _)| *l == src)
        .map(|((_, f), p)| (*f, *p))
        .collect();
    for (f, p) in ps {
        field_params.insert((dest, f), p);
    }
}

/// Pin dests and leftover-slice dests as [`try_slot_getter_call`] specials.
/// CapturePlusArg peels the captured local against this map so harvest
/// treats `reload_import(k)` as Get of an own index (`shadowstack.py`
/// `push_roots`), not ParamSlots of the relative addend.
fn harvest_own_index_specials(
    indices: &rustc_hash::FxHashMap<usize, Depth>,
    pairs: &rustc_hash::FxHashMap<usize, Depth>,
    slice_bases: &rustc_hash::FxHashSet<usize>,
) -> HashMap<usize, Special> {
    let mut specials = HashMap::new();
    for (&local, &d) in indices {
        if let Some(k) = d.lower_bound() {
            specials.insert(
                local,
                Special::Index {
                    k,
                    relative: false,
                    floor: 0,
                },
            );
        }
    }
    for (&local, &d) in pairs {
        if let Some(k) = d.lower_bound() {
            specials.insert(
                local,
                Special::IndexPair {
                    k,
                    relative: false,
                    floor: 0,
                },
            );
        }
    }
    for &local in slice_bases {
        specials
            .entry(local)
            .or_insert(Special::SliceBase { slice_local: local });
    }
    specials
}

fn stack_walk(
    body: &Unstructured,
    llbc: &Llbc,
    effect: &dyn Fn(&str) -> CalleeEffect,
) -> StackWalk {
    stack_walk_with_getters(body, llbc, effect, &mut HashMap::new())
}

/// [`stack_walk`] for a caller that walks many bodies of `llbc`: `getters`
/// carries each callee's [`SlotGetter`] classification from walk to walk.
fn stack_walk_with_getters(
    body: &Unstructured,
    llbc: &Llbc,
    effect: &dyn Fn(&str) -> CalleeEffect,
    getters: &mut HashMap<u64, Option<SlotGetter>>,
) -> StackWalk {
    let n_blocks = body.body().len();
    if n_blocks == 0 {
        return StackWalk {
            why: None,
            saw_open: false,
            reads_below: false,
            leaves_above: false,
            unknown_exit: false,
            param_slots: Vec::new(),
            returns_index: false,
        };
    }
    let raw_value = raw_value_erase(body, llbc);
    let forward_blocks = super::forward_reachable_mask(llbc, body);
    let mut stmt_assigned: HashMap<usize, usize> = HashMap::new();
    let mut call_dests = bit_set::BitSet::new();
    for (bb, block) in body.body().iter().enumerate() {
        if !forward_blocks[bb] {
            continue;
        }
        for stmt in &block.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            if let Ok(StmtKind::Assign(place, _)) = stmt.stmt_kind_ref()
                && let Some(dest) = place_local(place)
            {
                *stmt_assigned.entry(dest).or_default() += 1;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && let Some(dest) = place_local(&call.dest)
        {
            call_dests.insert(dest);
        }
    }
    let mut why = String::new();
    let mut saw_open = false;
    let mut depth_in: Vec<Option<Depth>> = vec![None; n_blocks];
    // Per-path stack of the guard locals opened and not yet closed on the
    // path into each block, innermost last; the per-path counterpart of
    // `analyze`'s `open`.
    let mut open_in: Vec<Option<Vec<usize>>> = vec![None; n_blocks];
    let mut guards: rustc_hash::FxHashMap<usize, Depth> = rustc_hash::FxHashMap::default();
    let mut aliases: rustc_hash::FxHashMap<usize, usize> = rustc_hash::FxHashMap::default();
    let mut indices: rustc_hash::FxHashMap<usize, Depth> = rustc_hash::FxHashMap::default();
    let mut pairs: rustc_hash::FxHashMap<usize, Depth> = rustc_hash::FxHashMap::default();
    let mut params: rustc_hash::FxHashMap<usize, u8> = rustc_hash::FxHashMap::default();
    let mut param_pairs: rustc_hash::FxHashMap<usize, u8> = rustc_hash::FxHashMap::default();
    let mut field_indices: rustc_hash::FxHashMap<(usize, u64), Depth> =
        rustc_hash::FxHashMap::default();
    let mut field_params: rustc_hash::FxHashMap<(usize, u64), u8> =
        rustc_hash::FxHashMap::default();
    let mut slice_bases: rustc_hash::FxHashSet<usize> = rustc_hash::FxHashSet::default();
    let arg_count = body.locals.arg_count as usize;
    for i in 1..=arg_count {
        if let Ok(p) = u8::try_from(i - 1) {
            params.insert(i, p);
        }
    }
    let mut param_slots: Vec<u8> = Vec::new();
    depth_in[0] = Some(Depth::Known(0));
    open_in[0] = Some(Vec::new());
    let mut queue: VecDeque<usize> = VecDeque::from([0]);
    let mut reads_below = false;
    // The first read below entry. The walk goes on past it so the exits
    // are still judged: a reader that also leaves slots is a different
    // callee from one that returns at its entry depth.
    let mut read_why: Option<String> = None;
    let mut leaves_above = false;
    let mut unknown_exit = false;
    let mut returns_index: Option<bool> = None;
    let mut rounds = 0usize;
    fn close_guard(open: &mut Vec<usize>, g: usize) {
        if let Some(pos) = open.iter().position(|&x| x == g) {
            open.truncate(pos);
        }
    }
    while let Some(bb) = queue.pop_front() {
        rounds += 1;
        if rounds > n_blocks * 8 + 64 {
            // A depth that keeps growing round a loop: slots pile up.
            return StackWalk {
                why: Some(read_why.unwrap_or_else(|| "depth-grows-in-loop".into())),
                saw_open,
                reads_below,
                leaves_above,
                unknown_exit: true,
                param_slots,
                returns_index: false,
            };
        }
        let mut depth = depth_in[bb].expect("queued blocks have a depth");
        let mut open: Vec<usize> = open_in[bb].clone().unwrap_or_default();
        let block = &body.body()[bb];
        for stmt in &block.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Some(dest) = place_local(place) else {
                continue;
            };
            slice_bases.remove(&dest);
            match rvalue {
                Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                    clear_tracked(
                        dest,
                        &mut params,
                        &mut param_pairs,
                        &mut indices,
                        &mut pairs,
                        &mut field_indices,
                        &mut field_params,
                    );
                    let guard = place_local(src)
                        .filter(|l| guards.contains_key(l))
                        .or_else(|| deref_of_local(src).and_then(|l| aliases.get(&l).copied()));
                    if let Some(g) = guard {
                        aliases.insert(dest, g);
                    }
                    // A borrow of an own index (or of a struct that
                    // carries one) still names that index, so a method
                    // call on `storage` can pass the `&mut` to a
                    // ParamSlots callee.
                    if let Some(l) = place_local(src).or_else(|| deref_of_local(src)) {
                        if let Some(&k) = indices.get(&l) {
                            indices.insert(dest, k);
                        }
                        if let Some(&p) = params.get(&l) {
                            params.insert(dest, p);
                        }
                        copy_field_maps(l, dest, &mut field_indices, &mut field_params);
                    }
                }
                Rvalue::Use(op @ (Operand::Copy(src) | Operand::Move(src)), _) => {
                    let mut param_from = None;
                    let mut index_from = None;
                    let mut fields_from = None;
                    if let Some(l) = place_local(src) {
                        index_from = indices.get(&l).copied();
                        if slice_bases.contains(&l) {
                            slice_bases.insert(dest);
                        }
                        if let Some(g) = aliases.get(&l).copied() {
                            aliases.insert(dest, g);
                        }
                        if let Some(d) = guards.get(&l).copied() {
                            let entry = guards.entry(dest).or_insert(d);
                            *entry = entry.join(d);
                        }
                        // A guard moved into another local (the return place included)
                        // is owned there; the Return rule skips a guard in local 0,
                        // which the caller drops.
                        if matches!(op, Operand::Move(_)) {
                            if let Some(pos) = open.iter().position(|&x| x == l) {
                                if dest != l && open.contains(&dest) {
                                    open.remove(pos);
                                } else {
                                    open[pos] = dest;
                                }
                            }
                        }
                        param_from = params.get(&l).copied();
                        fields_from = Some(l);
                    } else if let Some((base, field)) = tuple_field_of_local(src) {
                        // Checked-add pairs: `.0` is the sum. Unary ADT
                        // wrappers (Option::Some of an own index): the
                        // payload field is the same usize, so it stays
                        // >= entry. A usize field of a parameter is a
                        // value the caller supplied, so it records that
                        // parameter in param_slots when used as a Get.
                        // A pointer / GC field is the handle itself
                        // (`PyError.0`, a GCREF message), not a slot index.
                        if field == 0 {
                            index_from = pairs.get(&base).copied();
                            param_from = param_pairs.get(&base).copied();
                            if slice_bases.contains(&base) {
                                slice_bases.insert(dest);
                            }
                            if index_from.is_none() {
                                let guard_base = aliases.get(&base).copied().unwrap_or(base);
                                index_from = guards.get(&guard_base).copied();
                            }
                        }
                        let pointer_field = field_ty_is_pointer_or_gc(&src.ty, llbc);
                        if index_from.is_none() {
                            index_from = field_indices.get(&(base, field)).copied();
                            if index_from.is_none() && !pointer_field {
                                index_from = indices.get(&base).copied();
                            }
                        }
                        if param_from.is_none() {
                            param_from = field_params.get(&(base, field)).copied();
                            if param_from.is_none() && !pointer_field {
                                param_from = params.get(&base).copied();
                            }
                        }
                    }
                    clear_tracked(
                        dest,
                        &mut params,
                        &mut param_pairs,
                        &mut indices,
                        &mut pairs,
                        &mut field_indices,
                        &mut field_params,
                    );
                    if let Some(k) = index_from {
                        indices.insert(dest, k);
                    }
                    if let Some(p) = param_from {
                        params.insert(dest, p);
                    }
                    if let Some(src_local) = fields_from {
                        copy_field_maps(src_local, dest, &mut field_indices, &mut field_params);
                    }
                }
                Rvalue::Aggregate(_, operands) => {
                    clear_tracked(
                        dest,
                        &mut params,
                        &mut param_pairs,
                        &mut indices,
                        &mut pairs,
                        &mut field_indices,
                        &mut field_params,
                    );
                    // Each operand that is an own index stays one in that
                    // field: the struct stores the same usize. A unary wrap
                    // (Option::Some) is the same fact on the dest itself.
                    for (i, op) in operands.iter().enumerate() {
                        let Some(l) = operand_local(op) else {
                            continue;
                        };
                        if let Some(&k) = indices.get(&l) {
                            field_indices.insert((dest, i as u64), k);
                        }
                        if let Some(&p) = params.get(&l) {
                            field_params.insert((dest, i as u64), p);
                        }
                    }
                    if let [op] = operands.as_slice() {
                        if let Some(k) = operand_local(op).and_then(|l| indices.get(&l).copied()) {
                            indices.insert(dest, k);
                        } else if let Some(p) =
                            operand_local(op).and_then(|l| params.get(&l).copied())
                        {
                            params.insert(dest, p);
                        } else if operand_local(op).is_some_and(|l| slice_bases.contains(&l)) {
                            slice_bases.insert(dest);
                        }
                    }
                }
                Rvalue::BinaryOp(op, lhs, rhs) => {
                    clear_tracked(
                        dest,
                        &mut params,
                        &mut param_pairs,
                        &mut indices,
                        &mut pairs,
                        &mut field_indices,
                        &mut field_params,
                    );
                    if let Some(arith) = binop_is_index_arith(op) {
                        let slice_of = |o: &Operand| {
                            operand_local(o).is_some_and(|l| slice_bases.contains(&l))
                        };
                        if matches!(arith, IndexArith::Add { .. })
                            && (slice_of(lhs) || slice_of(rhs))
                        {
                            slice_bases.insert(dest);
                        }
                        let base =
                            |o: &Operand| operand_local(o).and_then(|l| indices.get(&l).copied());
                        // Unsigned add cannot produce a smaller index:
                        // Known(k)+x stays AtLeast(k), param p+x stays param p.
                        let offset = match (arith, base(lhs), base(rhs)) {
                            (IndexArith::Add { checked }, Some(k), _) => {
                                Some((add_unsigned_index(k, rhs, llbc), checked))
                            }
                            (IndexArith::Add { checked }, None, Some(k)) => {
                                Some((add_unsigned_index(k, lhs, llbc), checked))
                            }
                            (IndexArith::Sub { checked }, Some(k), None) => const_usize(rhs, llbc)
                                .and_then(|c| k.checked_sub(c).map(|n| (n, checked))),
                            _ => None,
                        };
                        if let Some((k, checked)) = offset {
                            if checked {
                                pairs.insert(dest, k);
                            } else {
                                indices.insert(dest, k);
                            }
                        } else {
                            let param_of = |o: &Operand| {
                                operand_local(o).and_then(|l| params.get(&l).copied())
                            };
                            let kept = match (arith, param_of(lhs), param_of(rhs)) {
                                (IndexArith::Add { checked }, Some(p), _) => Some((p, checked)),
                                (IndexArith::Add { checked }, None, Some(p)) => Some((p, checked)),
                                _ => None,
                            };
                            if let Some((p, checked)) = kept {
                                if checked {
                                    param_pairs.insert(dest, p);
                                } else {
                                    params.insert(dest, p);
                                }
                            }
                        }
                    }
                }
                _ => {
                    clear_tracked(
                        dest,
                        &mut params,
                        &mut param_pairs,
                        &mut indices,
                        &mut pairs,
                        &mut field_indices,
                        &mut field_params,
                    );
                }
            }
        }
        // `None`: the block ends the walk.  Otherwise the successors and the
        // depth they receive.
        let mut successors: Vec<u64> = Vec::new();
        match block.term_ref(llbc) {
            Ok(TermKind::Call { call, target, .. }) => {
                successors.push(*target);
                if let Some(dest) = place_local(&call.dest) {
                    clear_tracked(
                        dest,
                        &mut params,
                        &mut param_pairs,
                        &mut indices,
                        &mut pairs,
                        &mut field_indices,
                        &mut field_params,
                    );
                    slice_bases.remove(&dest);
                }
                let path = callee_path(call, llbc);
                let classified_leaf = classify_call(call, llbc)
                    .filter(|(leaf, _)| !is_raw_stack_leaf(*leaf) || !raw_value.is_empty());
                match classified_leaf {
                    Some((leaf, method)) => {
                        let arg0 = usize::from(method);
                        let guard = call
                            .args
                            .first()
                            .and_then(operand_local)
                            .and_then(|l| aliases.get(&l).copied());
                        let items_guard = call.args.first().and_then(operand_local).and_then(|l| {
                            aliases
                                .get(&l)
                                .copied()
                                .or_else(|| guards.contains_key(&l).then_some(l))
                        });
                        match leaf {
                            Leaf::Open | Leaf::ItemsOpen | Leaf::GuardNew => {
                                saw_open = true;
                                if let Some(dest) = place_local(&call.dest) {
                                    let entry = guards.entry(dest).or_insert(depth);
                                    *entry = entry.join(depth);
                                    if !open.contains(&dest) {
                                        open.push(dest);
                                    }
                                }
                                if matches!(leaf, Leaf::GuardNew) {
                                    depth = depth.add(1);
                                    let arity = path.as_deref().and_then(|p| {
                                        dict_operation_guard_arity_extra(
                                            p.rsplit("::").next().unwrap_or(""),
                                        )
                                    });
                                    if let Some(n) = arity {
                                        depth = depth.add(n);
                                    } else {
                                        let slice = call.args.get(1).and_then(operand_local);
                                        match resolve_published_array_len(block, slice) {
                                            Some(n) => depth = depth.add(n),
                                            None if call.args.get(1).is_none() => {}
                                            None => depth = depth.after_unknown_push(),
                                        }
                                    }
                                }
                            }
                            Leaf::Close | Leaf::ItemsClose => {
                                let g = if matches!(leaf, Leaf::ItemsClose) {
                                    items_guard
                                } else {
                                    guard
                                };
                                if let Some((g, d)) =
                                    g.and_then(|g| guards.get(&g).copied().map(|d| (g, d)))
                                {
                                    depth = d;
                                    close_guard(&mut open, g);
                                } else if let Some(l) = call.args.get(arg0).and_then(operand_local)
                                {
                                    depth = guards
                                        .get(&l)
                                        .copied()
                                        .or_else(|| indices.get(&l).copied())
                                        .or_else(|| {
                                            aliases.get(&l).and_then(|g| guards.get(g).copied())
                                        })
                                        .unwrap_or(Depth::Unknown);
                                    if guards.contains_key(&l) {
                                        close_guard(&mut open, l);
                                    } else if let Some(&ag) = aliases.get(&l) {
                                        close_guard(&mut open, ag);
                                    }
                                } else {
                                    depth = Depth::Unknown;
                                }
                            }
                            Leaf::Base => {
                                if let (Some(dest), Some(g)) = (place_local(&call.dest), guard) {
                                    indices.insert(
                                        dest,
                                        guards.get(&g).copied().unwrap_or(Depth::Unknown),
                                    );
                                }
                            }
                            Leaf::Len => {
                                if let Some(dest) = place_local(&call.dest) {
                                    indices.insert(dest, depth);
                                }
                            }
                            Leaf::Pin | Leaf::ItemsPush => depth = depth.add(1),
                            // `classify_call` does not answer an argument-slot helper:
                            // its own effect is resolved like any other callee's.
                            Leaf::PublishArgArray => depth = depth.after_unknown_push(),
                            Leaf::Publish => {
                                let slice = call.args.get(arg0).and_then(operand_local);
                                if let Some(n) = resolve_published_array_len(block, slice) {
                                    if let Some(dest) = place_local(&call.dest) {
                                        indices.insert(dest, depth);
                                    }
                                    depth = depth.add(n);
                                } else if resolve_published_slice_local(block, slice).is_some() {
                                    // Incoming / field / leftover slice: dest
                                    // aliases that slice. Depth does not grow.
                                    if let Some(dest) = place_local(&call.dest) {
                                        slice_bases.insert(dest);
                                    }
                                } else {
                                    depth = depth.after_unknown_push();
                                }
                            }
                            Leaf::Normalize
                            | Leaf::NormalizeMoved
                            | Leaf::RootsMoved
                            | Leaf::ItemsNop
                            | Leaf::PinIfOwned
                            | Leaf::ItemsLen
                            | Leaf::ItemsIsEmpty
                            | Leaf::CacheSlot
                            | Leaf::ResolveSlot
                            | Leaf::SlotTop
                            | Leaf::Identity
                            | Leaf::ReloadArgSlots
                            | Leaf::SetArgSlots => {}
                            Leaf::RawGet if raw_value.is_operand(call.args.first()) => {
                                // Value-cell: the word is the GC ref, not a
                                // stack index (`shadowstack.py` `push_roots`).
                            }
                            Leaf::RawGet | Leaf::Get | Leaf::Set | Leaf::CopyRange => {
                                if !call
                                    .args
                                    .get(arg0)
                                    .and_then(operand_local)
                                    .is_some_and(|l| {
                                        slice_bases.contains(&l)
                                            || accept_index(l, &indices, &params, &mut param_slots)
                                    })
                                {
                                    reads_below = true;
                                    why = format!("index-not-own bb{bb}");
                                }
                            }
                            Leaf::RawPush => {
                                let dest = place_local(&call.dest);
                                if dest.is_some_and(|d| raw_value.is_local(d)) {
                                    // Depth-neutral: dest holds the GC word.
                                } else {
                                    if let Some(dest) = dest {
                                        indices.insert(dest, depth);
                                    }
                                    depth = depth.add(1);
                                }
                            }
                            Leaf::RawPopTo => {
                                if raw_value.is_operand(call.args.first()) {
                                    // Value-cell Drop: nothing to rewind.
                                } else if let Some(d) = call
                                    .args
                                    .first()
                                    .and_then(operand_local)
                                    .and_then(|l| indices.get(&l).copied())
                                {
                                    depth = d;
                                } else {
                                    if !call.args.first().and_then(operand_local).is_some_and(|l| {
                                        accept_index(l, &indices, &params, &mut param_slots)
                                    }) {
                                        reads_below = true;
                                        why = format!("index-not-own bb{bb}");
                                    }
                                    depth = Depth::Unknown;
                                }
                            }
                            Leaf::ItemsGet => {
                                if items_guard.and_then(|g| guards.get(&g).copied()).is_none() {
                                    reads_below = true;
                                    why = format!("index-not-own bb{bb}");
                                }
                            }
                            Leaf::GuardRoot => {
                                if guard.and_then(|g| guards.get(&g).copied()).is_none() {
                                    reads_below = true;
                                    why = format!("index-not-own bb{bb}");
                                }
                            }
                            Leaf::ReloadTop => {
                                if !matches!(depth, Depth::Known(d) if d > 0) {
                                    reads_below = true;
                                    why = "reload-top-below".into();
                                }
                            }
                            Leaf::Unmodeled => {
                                reads_below = true;
                                depth = Depth::Unknown;
                                why = format!("unmodeled {}", path.as_deref().unwrap_or(""));
                            }
                        }
                    }
                    None => {
                        if let Some(local) = mem_drop_scope_local(call, llbc) {
                            let guard = if guards.contains_key(&local) {
                                Some(local)
                            } else {
                                aliases
                                    .get(&local)
                                    .copied()
                                    .filter(|g| guards.contains_key(g))
                            };
                            if let Some(g) = guard {
                                depth = guards[&g];
                                // `mem::drop(guard)` is the guard's Drop
                                // (`ShadowStackFrameworkGCTransformer.pop_roots`):
                                // it is no longer open on this path.
                                close_guard(&mut open, g);
                            }
                        }
                        // CapturePlusArg of an own pin dest is Get of
                        // that dest plus the call-site addend, not
                        // ParamSlots of Const 0 (`shadowstack.py`
                        // `push_roots`).
                        let getter_own = try_slot_getter_call(
                            body,
                            llbc,
                            call,
                            &harvest_own_index_specials(&indices, &pairs, &slice_bases),
                            &stmt_assigned,
                            &call_dests,
                            &forward_blocks,
                            getters,
                        )
                        .is_some();
                        if !getter_own && !call_is_anchor_identity(call, llbc) {
                            let callee = resolved_callee_effect(call, llbc, effect);
                            let leftover_owned = dest_packages_leftover_index(call, &callee, llbc);
                            if leftover_owned {
                                saw_open = true;
                                if let Some(dest) = place_local(&call.dest) {
                                    let entry = guards.entry(dest).or_insert(depth);
                                    *entry = entry.join(depth);
                                }
                            }
                            // Four fields independently (`GraphAnalyzer` product
                            // transfer). Observes does not gate param-slots or
                            // `returns_index`. At Known(0) every live slot is
                            // the caller's, so Observes is not neutral. Inside
                            // our own Open (`eval_slice_index` pin then
                            // `getindex_w`) Observes does not set `reads_below`:
                            // Close rewinds our guard.
                            if callee.observes && !depth.above_entry() {
                                reads_below = true;
                                why = format!(
                                    "unproven-stack-sensitive {}",
                                    path.as_deref().unwrap_or("")
                                );
                            }
                            let depth_at_call = depth;
                            if callee.leaves_above && !leftover_owned {
                                // ObservesLeaves may be an unbounded exit
                                // (below or above); LeavesAbove alone is a
                                // publish of unknown length at this depth.
                                // A dest whose Drop rewinds the returned
                                // index is that leftover; the caller Drop
                                // owns it.
                                depth = if callee.observes {
                                    Depth::Unknown
                                } else {
                                    depth.after_unknown_push()
                                };
                            }
                            for &p in &callee.param_slots {
                                if !call
                                    .args
                                    .get(p as usize)
                                    .and_then(operand_local)
                                    .is_some_and(|l| {
                                        // The base of a slice this body
                                        // published is its own run, the way
                                        // `Leaf::Get` reads it above.
                                        slice_bases.contains(&l)
                                            || accept_index(l, &indices, &params, &mut param_slots)
                                    })
                                {
                                    reads_below = true;
                                    why = format!("index-not-own bb{bb}");
                                    break;
                                }
                            }
                            if callee.returns_index
                                && let Some(dest) = place_local(&call.dest)
                                && depth_at_call.lower_bound().is_some()
                            {
                                // pin() returns the entry Len; a struct
                                // whose field is an own index is the same
                                // bound at the call-site depth.
                                indices.insert(dest, depth_at_call);
                            }
                        }
                    }
                }
            }
            Ok(TermKind::Drop { place, target, .. }) => {
                successors.push(*target);
                if let Some(g) = place_local(place).filter(|l| guards.contains_key(l)) {
                    depth = guards[&g];
                    close_guard(&mut open, g);
                } else if place_local(place).is_some_and(|l| {
                    is_root_scope_local(body, llbc, l) || is_rooted_items_local(body, llbc, l)
                }) {
                    depth = Depth::Unknown;
                }
            }
            Ok(TermKind::Assert { target, .. }) => successors.push(*target),
            Ok(TermKind::Goto { target }) => successors.push(*target),
            Ok(TermKind::Switch { targets, .. }) => match targets {
                majit_charon_reader::ullbc::SwitchTargets::If(a, b) => {
                    successors.extend([*a, *b]);
                }
                majit_charon_reader::ullbc::SwitchTargets::SwitchInt(_, arms, default) => {
                    successors.extend(arms.iter().map(|(_, t)| *t));
                    successors.push(*default);
                }
            },
            Ok(TermKind::Return) => {
                // `indices` / `field_indices` are Len/Base/array-publish
                // slot offsets. Incoming-slice aliases live in
                // `slice_bases` (SliceBase / Offset / Index). A Return of
                // one is the same "answers a slot index" fact: the caller
                // would keep that index and the rewritten callee would
                // leave local 0 unbound (`returns-slot-index`). Struct
                // fields are not in `slice_bases`; a field of local 0
                // carrying a slice index is therefore invisible here, so
                // that helper is not classified `returns_index`.
                let this_returns_index = indices.get(&0).is_some_and(|d| d.lower_bound().is_some())
                    || field_indices
                        .iter()
                        .any(|((l, _), d)| *l == 0 && d.lower_bound().is_some())
                    || slice_bases.contains(&0);
                returns_index = Some(returns_index.unwrap_or(true) && this_returns_index);
                // On Return each guard still open on this path is dropped, innermost
                // first; the outermost one rewinds to the depth it opened at. A guard
                // that is the return place itself is handed to the caller, so it does
                // not rewind here. Push/pop roots are per graph
                // (`ShadowStackFrameworkGCTransformer.push_roots`), so the slots above
                // that depth are this graph's own.
                let exit_depth = open
                    .iter()
                    .find(|&&g| g != 0)
                    .and_then(|g| guards.get(g).copied())
                    .unwrap_or(depth);
                note_exit(
                    exit_depth,
                    "returns-at",
                    &mut why,
                    &mut leaves_above,
                    &mut unknown_exit,
                );
            }
            Ok(TermKind::UnwindResume | TermKind::UnwindTerminate) => note_exit(
                depth,
                "unwinds-at",
                &mut why,
                &mut leaves_above,
                &mut unknown_exit,
            ),
            _ => {}
        }
        if reads_below && read_why.is_none() {
            read_why = Some(why.clone());
        }
        for target in successors {
            let target = target as usize;
            if target >= n_blocks {
                continue;
            }
            let next = match depth_in[target] {
                None => depth,
                Some(old) => old.join(depth),
            };
            let next_open = match &open_in[target] {
                None => open.clone(),
                Some(old) => {
                    let n = old.iter().zip(&open).take_while(|(a, b)| a == b).count();
                    old[..n].to_vec()
                }
            };
            let changed_depth = depth_in[target] != Some(next);
            let changed_open = open_in[target].as_ref() != Some(&next_open);
            if changed_depth || changed_open {
                depth_in[target] = Some(next);
                open_in[target] = Some(next_open);
                queue.push_back(target);
            }
        }
    }
    let why = if reads_below {
        read_why
    } else if unknown_exit || leaves_above {
        Some(why)
    } else {
        None
    };
    param_slots.sort_unstable();
    param_slots.dedup();
    StackWalk {
        why,
        saw_open,
        reads_below,
        leaves_above,
        unknown_exit,
        param_slots,
        returns_index: returns_index == Some(true),
    }
}

/// `Known(k) + c` stays `Known(k+c)` when `c` is a constant; any other
/// unsigned addend drops to `AtLeast(k)`. Adding cannot yield a smaller
/// unsigned index than the tracked lower bound.
fn add_unsigned_index(k: Depth, other: &Operand, llbc: &Llbc) -> Depth {
    match const_usize(other, llbc) {
        Some(c) => k.add(c),
        None => match k {
            Depth::Known(d) | Depth::AtLeast(d) => Depth::AtLeast(d),
            Depth::Unknown => Depth::Unknown,
        },
    }
}

fn accept_index(
    local: usize,
    indices: &rustc_hash::FxHashMap<usize, Depth>,
    params: &rustc_hash::FxHashMap<usize, u8>,
    param_slots: &mut Vec<u8>,
) -> bool {
    if let Some(d) = indices.get(&local) {
        return matches!(d, Depth::Known(_) | Depth::AtLeast(_));
    }
    if let Some(&p) = params.get(&local) {
        if !param_slots.contains(&p) {
            param_slots.push(p);
        }
        return true;
    }
    false
}

fn note_exit(
    depth: Depth,
    kind: &str,
    why: &mut String,
    leaves_above: &mut bool,
    unknown_exit: &mut bool,
) {
    match depth {
        Depth::Known(0) => {}
        Depth::Unknown => {
            *unknown_exit = true;
            *why = format!("{kind} {depth:?}");
        }
        Depth::Known(_) | Depth::AtLeast(_) => {
            *leaves_above = true;
            if !*unknown_exit && why.is_empty() {
                *why = format!("{kind} {depth:?}");
            }
        }
    }
}

/// [`resolve_published_array`] without the JSON: only the literal's length.
fn resolve_published_array_len(
    block: &majit_charon_reader::ullbc::BasicBlock,
    slice: Option<usize>,
) -> Option<usize> {
    let mut want = slice?;
    for stmt in block.statements.iter().rev() {
        let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
            continue;
        };
        if place_local(place) != Some(want) {
            continue;
        }
        match rvalue {
            Rvalue::UnaryOp(_, op) | Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                want = operand_local(op)?;
            }
            Rvalue::Ref { place: src, .. } => {
                want = place_local(src).or_else(|| deref_of_local(src))?;
            }
            Rvalue::Aggregate(kind, operands) if kind.get("Array").is_some() => {
                return Some(operands.len());
            }
            _ => return None,
        }
    }
    None
}

/// The functions of `llbc` whose shadow-stack effect a caller cannot see
/// past.  Callees from artefacts linked earlier are answered by what they
/// registered on `llbc` ([`Llbc::is_stack_sensitive_fn`],
/// [`Llbc::is_stack_leaves_above_fn`]), keyed by
/// [`super::scope_owner_identity`].
pub fn discover_stack_sensitive_fns(llbc: &Llbc) -> Vec<String> {
    discover_stack_fn_effects(llbc).0
}

/// Local bodies that never read below entry but can return with slots
/// still published above it. Harvested in link order like
/// [`discover_stack_sensitive_fns`].
pub fn discover_stack_leaves_above_fns(llbc: &Llbc) -> Vec<String> {
    discover_stack_fn_effects(llbc).1
}

/// Sensitive, leaves-above, param-slots, returns-index, observes, and
/// depth-neutral sets from one fixpoint, so harvest does not recompute
/// the body walks.
pub fn discover_stack_fn_effects(
    llbc: &Llbc,
) -> (
    Vec<String>,
    Vec<String>,
    Vec<(String, Vec<u8>)>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    discover_stack_effects(llbc)
}

/// Least consistent assignment of per-body [`stack_walk`] over this artefact.
///
/// `GraphAnalyzer.analyze` / `analyze_direct_call`: every local body
/// starts at [`CalleeEffect::bottom`] (`GraphAnalyzer.bottom_result`).
/// A body's answer is `join_two_results(previous, walk)`
/// (`Dependency.merge_with_result`). On a change, requeue that body's
/// callers (`DependencyTracker`). FIFO worklist; no visit cap; no
/// `CalleeEffect::worst()` freeze. Cross-artefact callees keep
/// [`callee_effect_of`]. Termination follows from finite height
/// (`param_slots` bounded by arity). Depth-neutral is the same
/// assignment: `effect().is_none() && saw_open`.
///
/// The assignment is keyed by interned [`super::scope_owner_identity`],
/// matching `GraphAnalyzer.analyze_direct_call` / `DependencyTracker`
/// which key by graph object. Duplicate identities share one slot, the
/// way `DependencyTracker.enter` unions graphs that are the same
/// object. `ItemMeta::name_path` is a label, not an identity. FunDecl
/// `def_id` is only a cache onto that intern; a foreign declaration
/// whose identity collides with a local one reuses the local slot.
fn discover_stack_effects(
    llbc: &Llbc,
) -> (
    Vec<String>,
    Vec<String>,
    Vec<(String, Vec<u8>)>,
    Vec<String>,
    Vec<String>,
    Vec<String>,
) {
    let started = Instant::now();
    let fds: Vec<&FunDecl> = llbc
        .iter_local_fns()
        .filter(|fd| fd.body.is_some())
        .collect();
    let identities: Vec<String> = fds
        .iter()
        .map(|fd| super::scope_owner_identity(llbc, fd))
        .collect();
    let mut intern: rustc_hash::FxHashMap<&str, u32> = rustc_hash::FxHashMap::default();
    let mut intern_of: Vec<u32> = Vec::with_capacity(fds.len());
    for identity in &identities {
        let id = if let Some(&id) = intern.get(identity.as_str()) {
            id
        } else {
            let id = intern.len() as u32;
            intern.insert(identity.as_str(), id);
            id
        };
        intern_of.push(id);
    }
    let nclass = intern.len();
    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); nclass];
    let mut local_callees: Vec<Vec<u32>> = vec![Vec::new(); fds.len()];
    let mut inert_seed = vec![false; fds.len()];
    let mut class_members_remaining = vec![0usize; nclass];
    for &cid in &intern_of {
        class_members_remaining[cid as usize] += 1;
    }
    // Concrete assignment, including resolved None. Missing is only the
    // pre-init state; lookup must not revive `bottom` (`returns_index`)
    // for a body already joined to None.
    let mut class: Vec<CalleeEffect> = vec![CalleeEffect::bottom(); nclass];
    let mut last_walk: Vec<Option<(Vec<(u32, CalleeEffect)>, CalleeEffect, bool)>> =
        vec![None; fds.len()];
    let mut fd_intern: rustc_hash::FxHashMap<u64, u32> =
        rustc_hash::FxHashMap::with_capacity_and_hasher(fds.len(), Default::default());
    for (i, fd) in fds.iter().enumerate() {
        fd_intern.insert(fd.def_id, intern_of[i]);
    }
    // Pre-scan terminators and local types only so bodies that cannot touch
    // shadow-stack primitives (and sit outside any cycle) never deserialize
    // their statement arrays.
    for (i, fd) in fds.iter().enumerate() {
        if is_origportal_alias_fd(llbc, fd) {
            inert_seed[i] = true;
            continue;
        }
        let Some(body) = fd.unstructured_locals_and_terms() else {
            inert_seed[i] = true;
            continue;
        };
        let has_root_local = body
            .locals
            .locals
            .iter()
            .any(|l| ty_is_root_scope_or_rooted_items(&l.ty, llbc));
        let mut can_be_inert = !has_root_local;
        if !body.body.is_empty() {
            let forward_blocks = super::forward_reachable_mask_terms(llbc, &body.body);
            for (bb_idx, block) in body.body.iter().enumerate() {
                if !forward_blocks[bb_idx] {
                    continue;
                }
                if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) {
                    if can_be_inert && classify_call(call, llbc).is_some() {
                        can_be_inert = false;
                    }
                    if let Some(callee) = callee_fun_decl(call, llbc) {
                        if is_origportal_alias_fd(llbc, callee) {
                            continue;
                        }
                        let callee_id = if let Some(&id) = fd_intern.get(&callee.def_id) {
                            Some(id)
                        } else {
                            let identity = super::scope_owner_identity(llbc, callee);
                            match intern.get(identity.as_str()).copied() {
                                Some(id) => {
                                    fd_intern.insert(callee.def_id, id);
                                    Some(id)
                                }
                                None => {
                                    if can_be_inert && !callee_effect_of(llbc, &identity).is_none()
                                    {
                                        can_be_inert = false;
                                    }
                                    None
                                }
                            }
                        };
                        if let Some(id) = callee_id {
                            callers[id as usize].push(i);
                            if can_be_inert {
                                local_callees[i].push(id);
                            }
                        }
                    }
                }
            }
        }
        if can_be_inert {
            local_callees[i].sort_unstable();
            local_callees[i].dedup();
            inert_seed[i] = true;
        } else {
            local_callees[i].clear();
        }
    }
    for caller_list in &mut callers {
        caller_list.sort_unstable();
        caller_list.dedup();
    }
    // Sound DAG bottom-up Kahn peeling: never peel cycles because
    // `CalleeEffect::bottom()` has `returns_index = true`.
    let mut unresolved_callees: Vec<usize> = local_callees.iter().map(Vec::len).collect();
    let mut proven_inert_fd = vec![false; fds.len()];
    let mut inert_queue: VecDeque<usize> = VecDeque::new();
    for i in 0..fds.len() {
        if inert_seed[i] && unresolved_callees[i] == 0 {
            inert_queue.push_back(i);
        }
    }
    while let Some(i) = inert_queue.pop_front() {
        proven_inert_fd[i] = true;
        let cid = intern_of[i] as usize;
        class_members_remaining[cid] -= 1;
        if class_members_remaining[cid] == 0 {
            class[cid] = CalleeEffect::none();
            for &caller in &callers[cid] {
                if inert_seed[caller] {
                    unresolved_callees[caller] -= 1;
                    if unresolved_callees[caller] == 0 {
                        inert_queue.push_back(caller);
                    }
                }
            }
        }
    }
    let mut getters: HashMap<u64, Option<SlotGetter>> = HashMap::new();
    let mut queued = vec![false; fds.len()];
    let mut queue: VecDeque<usize> = VecDeque::new();
    for i in 0..fds.len() {
        if !proven_inert_fd[i] {
            queued[i] = true;
            queue.push_back(i);
        }
    }
    let mut pops = 0usize;
    let mut walks = 0usize;
    let mut skips = 0usize;
    let mut max_visits = 0u32;
    let mut visits = vec![0u32; fds.len()];
    let enqueue_callers =
        |id: usize, queued: &mut [bool], queue: &mut VecDeque<usize>, callers: &[Vec<usize>]| {
            for &caller in &callers[id] {
                if queued[caller] {
                    continue;
                }
                queued[caller] = true;
                queue.push_back(caller);
            }
        };
    while let Some(i) = queue.pop_front() {
        queued[i] = false;
        pops += 1;
        visits[i] = visits[i].saturating_add(1);
        if visits[i] > max_visits {
            max_visits = visits[i];
        }
        let class_id = intern_of[i] as usize;
        let walk_effect = if let Some((queried, prev, _)) = &last_walk[i]
            && queried
                .iter()
                .all(|(id, answer)| class[*id as usize] == *answer)
        {
            skips += 1;
            prev.clone()
        } else if is_origportal_alias_fd(llbc, fds[i]) {
            CalleeEffect::none()
        } else {
            let Some(body) = fds[i].unstructured_shared() else {
                let none = CalleeEffect::none();
                let old = class[class_id].clone();
                let joined = old.join_two_results(&none);
                debug_assert!(
                    old.leq(&joined),
                    "stack-effect answer decreased: {} -> {}",
                    old.describe(),
                    joined.describe()
                );
                if joined != old {
                    class[class_id] = joined;
                    enqueue_callers(class_id, &mut queued, &mut queue, &callers);
                }
                continue;
            };
            walks += 1;
            let queried = std::cell::RefCell::new(Vec::new());
            let effect = |identity: &str| {
                if let Some(&id) = intern.get(identity) {
                    let answer = class[id as usize].clone();
                    queried.borrow_mut().push((id, answer.clone()));
                    answer
                } else {
                    callee_effect_of(llbc, identity)
                }
            };
            let walk = stack_walk_with_getters(&body, llbc, &effect, &mut getters);
            let walk_effect = walk.effect();
            last_walk[i] = Some((queried.into_inner(), walk_effect.clone(), walk.saw_open));
            walk_effect
        };
        let old = class[class_id].clone();
        let joined = old.join_two_results(&walk_effect);
        debug_assert!(
            old.leq(&joined),
            "stack-effect answer decreased: {} -> {}",
            old.describe(),
            joined.describe()
        );
        if joined == old {
            continue;
        }
        class[class_id] = joined;
        enqueue_callers(class_id, &mut queued, &mut queue, &callers);
    }
    let mut sensitive: Vec<String> = Vec::new();
    let mut leaves: Vec<String> = Vec::new();
    let mut param_slots: Vec<(String, Vec<u8>)> = Vec::new();
    let mut returns_index: Vec<String> = Vec::new();
    let mut observes: Vec<String> = Vec::new();
    let mut neutrals: Vec<String> = Vec::new();
    for (i, identity) in identities.iter().enumerate() {
        let effect = class[intern_of[i] as usize].clone();
        let saw_open = last_walk[i]
            .as_ref()
            .map(|(_, _, open)| *open)
            .unwrap_or(false);
        if effect.is_none() {
            if saw_open {
                neutrals.push(identity.clone());
            }
            continue;
        }
        sensitive.push(identity.clone());
        if effect.leaves_above {
            leaves.push(identity.clone());
        }
        if effect.observes {
            observes.push(identity.clone());
        }
        if !effect.param_slots.is_empty() {
            param_slots.push((identity.clone(), effect.param_slots));
        }
        if effect.returns_index {
            returns_index.push(identity.clone());
        }
    }
    sensitive.sort();
    observes.sort();
    leaves.sort();
    param_slots.sort_by(|a, b| a.0.cmp(&b.0));
    returns_index.sort();
    neutrals.sort();
    if std::env::var_os("PYRE_SS_STATS").is_some() {
        eprintln!(
            "[discover-stats] crate={} pops={pops} walks={walks} skips={skips} max_visits={max_visits} neutrals={} ms={} bodies={}",
            llbc.crate_name(),
            neutrals.len(),
            started.elapsed().as_millis(),
            fds.len()
        );
    }
    (
        sensitive,
        leaves,
        param_slots,
        returns_index,
        observes,
        neutrals,
    )
}

/// Classify `llbc`'s own functions and mark its set complete, for a caller
/// that lowers one artefact on its own.  Callees from other artefacts count
/// as insensitive here; the linked translation registers them first.
pub fn ensure_stack_sensitive_fns(llbc: &Llbc) {
    if llbc.stack_sensitive_fns_complete() {
        return;
    }
    let (found, leaves, params, ret_idx, observes, neutrals) = discover_stack_effects(llbc);
    llbc.register_stack_sensitive_fns(found);
    llbc.register_stack_observes_fns(observes);
    llbc.register_stack_leaves_above_fns(leaves);
    llbc.register_stack_param_slots_fns(params);
    llbc.register_stack_returns_index_fns(ret_idx);
    llbc.register_stack_depth_neutral_fns(neutrals);
    llbc.mark_stack_sensitive_fns_complete();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::mir_json;
    use majit_charon_reader::Llbc;
    use majit_charon_reader::ullbc::StmtKind;
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::Ordering;

    fn copy(i: u64) -> serde_json::Value {
        json!({"Read": place(i)})
    }

    #[test]
    fn origportal_alias_is_a_registered_rewritten_portal() {
        let llbc = fixture_llbc();
        assert!(!resolved_callee_is_origportal_alias(
            &llbc,
            "eval::eval_loop_jit"
        ));
        llbc.register_rewritten_origportal_fns(["eval::eval_loop_jit".into()]);
        assert!(resolved_callee_is_origportal_alias(
            &llbc,
            "pyre_interpreter::eval::eval_loop_jit"
        ));
        assert!(!resolved_callee_is_origportal_alias(
            &llbc,
            "eval::dispatch_frame"
        ));
        assert!(!resolved_callee_is_origportal_alias(
            &llbc,
            "pyre_interpreter::eval::dispatch_frame"
        ));
        assert!(!resolved_callee_is_origportal_alias(&llbc, "eval_loop_jit"));
        assert!(!resolved_callee_is_origportal_alias(
            &llbc,
            "other::eval_loop_jit"
        ));
        assert!(!resolved_callee_is_origportal_alias(
            &llbc,
            "eval::eval_loop"
        ));
        assert!(!resolved_callee_is_origportal_alias(
            &llbc,
            "eval::eval_loop_jit::inner"
        ));
    }

    fn span() -> Value {
        json!({
            "data": {
                "file_id": 0,
                "beg": {"line": 0, "col": 0},
                "end": {"line": 0, "col": 0}
            },
            "generated_from_span": null
        })
    }

    fn fixture_llbc() -> Llbc {
        let ident = |s: &str| json!({"Ident": [s, 0]});
        let push_roots = json!({
            "def_id": 1,
            "item_meta": mir_json::item_meta(
                span(),
                json!([
                    ident("pyre_object"),
                    ident("gc_roots"),
                    ident("push_roots")
                ]),
                true,
            ),
            "signature": mir_json::signature(json!([]), json!({"Deduplicated": 0})),
            "body": "Opaque",
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [null, push_roots]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn analyze_open_then(sink: Value) -> Result<Option<Plan>, Refusal> {
        let ty = json!({"Deduplicated": 0});
        let place = |i: u64| json!({"kind": {"Local": i}, "ty": ty});
        let local = |i: u64| json!({"index": i, "name": null, "span": span(), "ty": ty});
        let bb = |kind: Value| mir_json::block(span(), json!([]), &kind);
        let open = mir_json::call(mir_json::fun(1, json!({})), json!([]), place(1), 1, 2);
        let raw = json!({
            "span": span(),
            "locals": {"arg_count": 0, "locals": [local(0), local(1)]},
            "body": [
                bb(open),
                bb(sink),
                bb(json!("UnwindResume"))
            ]
        });
        let body: Unstructured = serde_json::from_value(raw.clone()).expect("fixture body");
        analyze(&body, &fixture_llbc())
    }

    fn assert_erase_accepted(sink: Value, label: &str) {
        match analyze_open_then(sink) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("{label}: expected accepted erase, got no bracket"),
            Err(reason) => panic!("{label}: expected accepted erase, got {reason}"),
        }
    }

    #[test]
    fn analyze_accepts_undefined_behavior_sink_like_abort() {
        assert_erase_accepted(json!({"Abort": "UndefinedBehavior"}), "Abort");
        assert_erase_accepted(json!("UndefinedBehavior"), "UndefinedBehavior");
    }

    #[test]
    fn analyze_accepts_unwind_terminate_sink_like_abort() {
        assert_erase_accepted(json!({"Abort": "UnwindTerminate"}), "Abort");
        assert_erase_accepted(json!("UnwindTerminate"), "UnwindTerminate");
    }

    fn opaque_fun(def_id: u64, name: &[&str], body: Value) -> Value {
        let ident = |s: &str| json!({"Ident": [s, 0]});
        json!({
            "def_id": def_id,
            "item_meta": mir_json::item_meta(
                span(),
                name.iter().map(|s| ident(s)).collect::<Vec<_>>(),
                true,
            ),
            "signature": mir_json::signature(json!([]), json!({"Deduplicated": 0})),
            "body": body,
        })
    }

    fn opaque_fun_sig(
        def_id: u64,
        name: &[&str],
        inputs: Vec<Value>,
        output: Value,
        body: Value,
    ) -> Value {
        let ident = |s: &str| json!({"Ident": [s, 0]});
        json!({
            "def_id": def_id,
            "item_meta": mir_json::item_meta(
                span(),
                name.iter().map(|s| ident(s)).collect::<Vec<_>>(),
                true,
            ),
            "signature": mir_json::signature(&inputs, &output),
            "body": body,
        })
    }

    fn frame_anchor_adt() -> Value {
        json!({"Adt": {"id": 0, "generics": mir_json::no_generics()}})
    }

    fn frame_anchor_type_decl() -> Value {
        let ident = |s: &str| json!({"Ident": [s, 0]});
        json!({
            "def_id": 0,
            "item_meta": mir_json::item_meta(
                span(),
                json!([
                    ident("pyre_interpreter"),
                    ident("eval"),
                    ident("FrameAnchor")
                ]),
                true,
            ),
            "kind": {"Struct": []},
        })
    }

    fn root_scope_type_decl() -> Value {
        let ident = |s: &str| json!({"Ident": [s, 0]});
        json!({
            "def_id": 1,
            "item_meta": mir_json::item_meta(
                span(),
                json!([
                    ident("pyre_object"),
                    ident("gc_roots"),
                    ident("RootScope")
                ]),
                true,
            ),
            "kind": {"Struct": []},
        })
    }

    fn root_scope_adt() -> Value {
        json!({"Adt": {"id": 1, "generics": mir_json::no_generics()}})
    }

    fn copy_scope(i: u64) -> Value {
        json!({"Read": {"kind": {"Local": i}, "ty": root_scope_adt()}})
    }

    /// A `pin_roots` of a same-block array, with a cleanup block in front of
    /// that array block. The body keeps every extracted block at its original
    /// index; erase still accepts the publish.
    #[test]
    fn erase_accepts_publish_when_cleanup_blocks_precede_the_array() {
        let ty = json!({"Deduplicated": 0});
        let place = |i: u64| json!({"kind": {"Local": i}, "ty": ty});
        let local = |i: u64| json!({"index": i, "name": null, "span": span(), "ty": ty});
        let stmt = |kind: Value| json!({"span": span(), "kind": kind});
        let bb = |statements: Vec<Value>, kind: Value, is_cleanup: bool| {
            let unwind = if is_cleanup { "Cleanup" } else { "Regular" };
            json!({
                "statements": statements,
                "terminator": {"span": span(), "kind": kind},
                "kind": unwind
            })
        };
        let call = |fun: u64, args: Vec<Value>, dest: u64, target: u64, on_unwind: u64| {
            mir_json::call(
                mir_json::fun(&fun, json!({})),
                &args,
                place(dest),
                &target,
                &on_unwind,
            )
        };
        let array = json!({"Assign": [
            place(2),
            {"Aggregate": [
                {"Array": [ty, {"Deduplicated": 1}, null]},
                [
                    {"Move": place(3)},
                    {"Move": place(4)}
                ]
            ]}
        ]});
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": (0..6).map(local).collect::<Vec<_>>()
            },
            "body": [
                bb(vec![], call(1, vec![], 1, 2, 1), false),
                bb(vec![], json!("UnwindResume"), true),
                bb(
                    vec![stmt(array)],
                    call(2, vec![json!({"Move": place(2)})], 5, 3, 1),
                    false
                ),
                bb(vec![], json!("UndefinedBehavior"), false)
            ]
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(
                        3,
                        &["pyre_object", "celldict", "write_cell"],
                        json!({ "Unstructured": unstructured })
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let fd = llbc.fn_by_id(3).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        assert_eq!(
            body.body().len(),
            4,
            "extracted blocks stay at their original indices"
        );
        assert!(
            body.body()[1].is_cleanup
                && matches!(body.body()[1].term_ref(&llbc), Ok(TermKind::UnwindResume)),
            "block 1 is the cleanup UnwindResume"
        );
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    /// `pin_roots` of an incoming slice parameter, not a same-block
    /// array literal. Erase aliases that local as [`Special::SliceBase`].
    #[test]
    fn erase_accepts_pin_roots_of_incoming_slice() {
        let ty = json!({"Deduplicated": 0});
        let place = |i: u64| json!({"kind": {"Local": i}, "ty": ty});
        let local = |i: u64| json!({"index": i, "name": null, "span": span(), "ty": ty});
        let bb = |kind: Value| mir_json::block(span(), json!([]), &kind);
        let call = |fun: u64, args: Vec<Value>, dest: u64, target: u64, on_unwind: u64| {
            mir_json::call(
                mir_json::fun(&fun, json!({})),
                &args,
                place(dest),
                &target,
                &on_unwind,
            )
        };
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..5).map(local).collect::<Vec<_>>()
            },
            "body": [
                bb(call(1, vec![], 2, 1, 3)),
                bb(call(2, vec![json!({"Read": place(1)})], 3, 2, 3)),
                bb(json!("UndefinedBehavior")),
                bb(json!("UnwindResume"))
            ]
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(
                        3,
                        &["pyre_object", "celldict", "write_cell"],
                        json!({ "Unstructured": unstructured })
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let fd = llbc.fn_by_id(3).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase of incoming-slice pin, got {reason}"),
        }
    }

    /// rustc copies a slice argument into a fresh temporary before
    /// `pin_roots`. That temp still aliases the jitframe-rooted parameter.
    #[test]
    fn erase_accepts_pin_roots_of_copy_of_incoming_slice() {
        let ty = json!({"Deduplicated": 0});
        let place = |i: u64| json!({"kind": {"Local": i}, "ty": ty});
        let local = |i: u64| json!({"index": i, "name": null, "span": span(), "ty": ty});
        let stmt = |kind: Value| json!({"span": span(), "kind": kind});
        let bb = |statements: Vec<Value>, kind: Value| mir_json::block(span(), &statements, &kind);
        let call = |fun: u64, args: Vec<Value>, dest: u64, target: u64, on_unwind: u64| {
            mir_json::call(
                mir_json::fun(&fun, json!({})),
                &args,
                place(dest),
                &target,
                &on_unwind,
            )
        };
        let copy_arg = json!({"Assign": [
            place(4),
            {"Use": [{"Read": place(1)}, "Yes"]}
        ]});
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..6).map(local).collect::<Vec<_>>()
            },
            "body": [
                bb(vec![stmt(copy_arg)], call(1, vec![], 2, 1, 3)),
                bb(vec![], call(2, vec![json!({"Read": place(4)})], 3, 2, 3)),
                bb(vec![], json!("UndefinedBehavior")),
                bb(vec![], json!("UnwindResume"))
            ]
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(
                        3,
                        &["pyre_object", "celldict", "write_cell"],
                        json!({ "Unstructured": unstructured })
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let fd = llbc.fn_by_id(3).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => {
                panic!("expected accepted erase of copied incoming-slice pin, got {reason}")
            }
        }
    }

    fn copy_range_llbc(dest_local: u64) -> Llbc {
        let ty = json!({"Deduplicated": 0});
        let place = |i: u64| json!({"kind": {"Local": i}, "ty": ty});
        let local = |i: u64| json!({"index": i, "name": null, "span": span(), "ty": ty});
        let bb = |kind: Value| mir_json::block(span(), json!([]), &kind);
        let call = |fun: u64, args: Vec<Value>, dest: u64, target: u64, on_unwind: u64| {
            mir_json::call(
                mir_json::fun(&fun, json!({})),
                &args,
                place(dest),
                &target,
                &on_unwind,
            )
        };
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..8).map(local).collect::<Vec<_>>()
            },
            "body": [
                bb(call(1, vec![], 2, 1, 4)),
                bb(call(2, vec![json!({"Read": place(1)})], 3, 2, 4)),
                bb(call(
                    3,
                    vec![json!({"Read": place(3)}), json!({"Read": place(dest_local)})],
                    5,
                    3,
                    4
                )),
                bb(json!("UndefinedBehavior")),
                bb(json!("UnwindResume"))
            ]
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(
                        3,
                        &["pyre_object", "gc_roots", "shadow_stack_copy_range"],
                        json!("Opaque")
                    ),
                    opaque_fun(
                        4,
                        &["pyre_object", "celldict", "write_cell"],
                        json!({ "Unstructured": unstructured })
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    /// `copy_range` onto the published incoming slice is identity after
    /// erase: the slice is already the live array.
    #[test]
    fn erase_accepts_copy_range_onto_published_slice() {
        let llbc = copy_range_llbc(1);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted copy_range onto the slice, got {reason}"),
        }
    }

    /// `copy_range` into a distinct buffer is the pop_roots reload. Erase
    /// must keep it: a no-op leaves dest holding stale words.
    #[test]
    fn erase_refuses_copy_range_dest_not_published_slice() {
        let llbc = copy_range_llbc(4);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Err(Cow::Borrowed("copy-range-dest-not-published-slice")) => {}
            other => panic!("expected copy-range-dest-not-published-slice, got {other:?}"),
        }
    }

    fn stack_ops_llbc() -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl(), root_scope_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_len"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
                    opaque_fun(5, &["pyre_interpreter", "eval", "frame_anchor_push"], json!("Opaque")),
                    opaque_fun(6, &["pyre_interpreter", "eval", "frame_anchor_live"], json!("Opaque")),
                    opaque_fun(7, &["pyre_interpreter", "eval", "frame_anchor_release"], json!("Opaque")),
                    opaque_fun(8, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(9, &["pyre_object", "gc_roots", "RootScope", "base"], json!("Opaque")),
                    opaque_fun(10, &["pyre_object", "gc_roots", "reload_top_root"], json!("Opaque")),
                    opaque_fun(11, &["pyre_object", "gc_roots", "shadow_stack_set"], json!("Opaque")),
                    opaque_fun(12, &["pyre_object", "gc_roots", "roots_moved"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn ty() -> Value {
        json!({"Deduplicated": 0})
    }

    fn place(i: u64) -> Value {
        json!({"kind": {"Local": i}, "ty": ty()})
    }

    fn local_decl(i: u64) -> Value {
        json!({"index": i, "name": null, "span": span(), "ty": ty()})
    }

    fn bb(kind: Value) -> Value {
        bb_stmts(vec![], kind)
    }

    fn bb_cleanup(kind: Value) -> Value {
        json!({
            "statements": [],
            "terminator": {"span": span(), "kind": kind},
            "kind": "Cleanup"
        })
    }

    fn call_fun(fun: u64, args: Vec<Value>, dest: u64, target: u64) -> Value {
        mir_json::call(
            mir_json::fun(&fun, json!({})),
            &args,
            place(dest),
            &target,
            99,
        )
    }

    fn drop_local(local: u64, target: u64) -> Value {
        json!({"Drop": {
            "place": place(local),
            "fn_ptr": {"kind": {"Fun": 0}, "generics": {}},
            "target": target,
            "on_unwind": 99
        }})
    }

    fn body_of(n_locals: u64, blocks: Vec<Value>) -> Unstructured {
        body_of_args(0, n_locals, blocks)
    }

    fn body_of_args(arg_count: u64, n_locals: u64, blocks: Vec<Value>) -> Unstructured {
        let raw = json!({
            "span": span(),
            "locals": {
                "arg_count": arg_count,
                "locals": (0..n_locals).map(local_decl).collect::<Vec<_>>()
            },
            "body": blocks
        });
        serde_json::from_value(raw).expect("fixture body")
    }

    fn is_neutral(body: &Unstructured, llbc: &Llbc) -> bool {
        body_is_depth_neutral(body, llbc, &|_| CalleeEffect::none())
    }

    #[test]
    fn depth_neutral_refuses_scope_leaked_on_one_branch() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            3,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(0)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(drop_local(1, 5)),
                bb(json!({"Goto": {"target": 5}})),
                bb(json!("Return")),
            ],
        );
        assert!(
            !is_neutral(&body, &llbc),
            "a branch that skips Close must not be depth-neutral"
        );
    }

    #[test]
    fn depth_neutral_refuses_balanced_scope_plus_caller_slot_read() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(3, vec![], 2, 2)),
                // Local 0 is not a Len/Base index: untracked, so index-not-own.
                bb(call_fun(2, vec![json!({"Read": place(0)})], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        assert!(
            !is_neutral(&body, &llbc),
            "Get of an untracked index must not be depth-neutral"
        );
    }

    #[test]
    fn depth_neutral_refuses_open_and_close_in_unreachable_blocks() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            2,
            vec![
                bb(json!("Return")),
                bb(call_fun(1, vec![], 1, 2)),
                bb(drop_local(1, 3)),
                bb(json!("Return")),
            ],
        );
        assert!(
            !is_neutral(&body, &llbc),
            "open/close only in unreachable blocks must not be depth-neutral"
        );
    }

    #[test]
    fn depth_neutral_accepts_eval_slice_index_style_balanced_body() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            3,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(drop_local(1, 3)),
                bb(json!("Return")),
            ],
        );
        assert!(
            is_neutral(&body, &llbc),
            "open, pin, close on every path must be depth-neutral"
        );
    }

    /// `pin_root_if_owned` is the ownership-test-plus-pin leaf. Erase
    /// drops the whole call; the enclosing bracket's close discards it.
    #[test]
    fn pin_root_if_owned_call_is_erased() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl(), root_scope_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_root_if_owned"], json!("Opaque")),
                    opaque_fun(3, &["other", "subject"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let body = body_of(
            3,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(2, vec![json!({"Read": place(0)})], 2, 2)),
                bb(drop_local(1, 3)),
                bb(json!("Return")),
            ],
        );
        let fd = llbc.fn_by_id(3).expect("subject");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        for block in erased.body() {
            let Ok(TermKind::Call { call, .. }) = block.term_ref(&llbc) else {
                continue;
            };
            if callee_path(call, &llbc)
                .as_deref()
                .is_some_and(|p| p.rsplit("::").next() == Some("pin_root_if_owned"))
            {
                panic!("pin_root_if_owned survived erase");
            }
        }
    }

    fn stack_ops_llbc_with_callee() -> Llbc {
        stack_ops_llbc_with_callee_funs(Vec::new())
    }

    fn stack_ops_llbc_with_callee_funs(extra: Vec<Value>) -> Llbc {
        let mut fun_decls = vec![
            Value::Null,
            opaque_fun(
                1,
                &["pyre_object", "gc_roots", "push_roots"],
                json!("Opaque"),
            ),
            opaque_fun(
                2,
                &["pyre_object", "gc_roots", "shadow_stack_get"],
                json!("Opaque"),
            ),
            opaque_fun(
                3,
                &["pyre_object", "gc_roots", "shadow_stack_len"],
                json!("Opaque"),
            ),
            opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
            opaque_fun(5, &["other", "unproven_callee"], json!("Opaque")),
            opaque_fun(
                6,
                &["pyre_object", "gc_roots", "pin_roots"],
                json!("Opaque"),
            ),
            opaque_fun(7, &["other", "leaves_above_callee"], json!("Opaque")),
            opaque_fun(8, &["other", "reload_slot"], json!("Opaque")),
            opaque_fun(9, &["other", "pin_helper"], json!("Opaque")),
            opaque_fun(10, &["other", "storage_helper"], json!("Opaque")),
            opaque_fun(11, &["other", "observes_and_leaves"], json!("Opaque")),
            opaque_fun(12, &["core", "mem", "drop"], json!("Opaque")),
        ];
        fun_decls.extend(extra);
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": fun_decls
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        let id = |suffix: &str| stack_fn_identity(&llbc, suffix);
        llbc.register_stack_sensitive_fns([
            id("unproven_callee"),
            id("leaves_above_callee"),
            id("reload_slot"),
            id("pin_helper"),
            id("storage_helper"),
            id("observes_and_leaves"),
        ]);
        llbc.register_stack_observes_fns([id("unproven_callee"), id("observes_and_leaves")]);
        llbc.register_stack_leaves_above_fns([
            id("leaves_above_callee"),
            id("pin_helper"),
            id("observes_and_leaves"),
        ]);
        llbc.register_stack_param_slots_fns([(id("reload_slot"), vec![0])]);
        llbc.register_stack_returns_index_fns([id("pin_helper"), id("storage_helper")]);
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn stack_fn_identity(llbc: &Llbc, suffix: &str) -> String {
        llbc.iter_fun_decls()
            .find(|fd| {
                let path = fd.item_meta.name_path_str();
                path == suffix || path.ends_with(&format!("::{suffix}"))
            })
            .map(|fd| super::super::scope_owner_identity(llbc, fd))
            .unwrap_or_else(|| panic!("missing FunDecl ending with {suffix}"))
    }

    fn bb_stmts(statements: Vec<Value>, kind: Value) -> Value {
        mir_json::block(span(), &statements, &kind)
    }

    fn assign_local(dest: u64, rvalue: Value) -> Value {
        json!({
            "kind": {"Assign": [place(dest), rvalue]},
            "comments_before": [],
            "span": span()
        })
    }

    fn usize_lit(k: u64) -> Value {
        json!({"Const": [{"Integer": {"Unsigned": ["Usize", k.to_string()]}}, ty()]})
    }

    fn switch_int(discr: u64, arms: &[(u64, u64)], default: u64) -> Value {
        json!({"Switch": {
            "discr": {"Read": place(discr)},
            "targets": {"SwitchInt": [
                null,
                arms.iter().map(|(v, t)| json!([
                    {"Scalar": {"Unsigned": ["Usize", v.to_string()]}},
                    t
                ])).collect::<Vec<_>>(),
                default
            ]}
        }})
    }

    fn json_has_local(v: &Value, local: usize) -> bool {
        match v {
            Value::Object(m) => {
                m.get("Local").and_then(Value::as_u64) == Some(local as u64)
                    || m.values().any(|c| json_has_local(c, local))
            }
            Value::Array(a) => a.iter().any(|c| json_has_local(c, local)),
            _ => false,
        }
    }

    fn rewrite_copies_slot(plan: &Plan, bb: usize, slot_k: usize, n_locals: usize) -> bool {
        let local = n_locals + slot_k;
        plan.terms
            .get(&bb)
            .is_some_and(|t| t.stmts.iter().any(|stmt| json_has_local(stmt, local)))
    }

    /// A cleanup block that reassigns a local is not a second definition.
    #[test]
    fn local_def_counts_skips_cleanup_reassign() {
        let llbc = fixture_llbc();
        let use_copy0 = json!({"Use": [{"Read": place(0)}, "Yes"]});
        let body = body_of(
            2,
            vec![
                bb_stmts(vec![assign_local(1, use_copy0.clone())], json!("Return")),
                json!({
                    "statements": [assign_local(1, use_copy0)],
                    "terminator": {"span": span(), "kind": "UnwindResume"},
                    "kind": "Cleanup"
                }),
            ],
        );
        let forward_blocks = super::super::forward_reachable_mask(&llbc, &body);
        let counts = local_def_counts(&body, &llbc, &forward_blocks);
        assert_eq!(counts.get(1).copied(), Some(1));
    }

    /// `zip_two_tuple_next` / `tuple_iter_descr_next`: pin, then name the
    /// slot as `shadow_stack_len() - 1`, then get it.
    fn len_minus_one_body(sub_op: Value) -> Unstructured {
        body_of(
            6,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb_stmts(
                    vec![assign_local(
                        4,
                        json!({"BinaryOp": [sub_op, copy(3), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![copy(4)], 5, 4),
                ),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        )
    }

    #[test]
    fn analyze_accepts_frame_anchor_push_live_release() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            5,
            vec![
                bb(call_fun(5, vec![copy(1)], 2, 1)),
                bb(call_fun(6, vec![copy(2)], 3, 2)),
                bb(call_fun(7, vec![copy(2)], 4, 3)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("FrameAnchor ops are identities, no bracket"),
            Err(reason) => panic!("FrameAnchor ops are identities, got {reason}"),
        }
        for bb in 0..3 {
            let Ok(TermKind::Call { call, .. }) = body.body()[bb].term_ref(&llbc) else {
                panic!("expected Call");
            };
            assert!(
                call_is_anchor_identity(call, &llbc),
                "bb{bb} must be a FrameAnchor identity"
            );
            assert_eq!(classify_call(call, &llbc), None);
        }
        assert!(
            stack_walk(&body, &llbc, &|_| CalleeEffect::none())
                .effect()
                .is_none(),
            "FrameAnchor push/live/release must be depth-neutral"
        );
        let fd: FunDecl =
            serde_json::from_value(opaque_fun(9, &["other", "subject"], json!("Opaque")))
                .expect("subject FunDecl");
        match erase_shadow_stack(&fd, &body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("FrameAnchor identities are not a bracket"),
            Err(reason) => panic!("FrameAnchor identities are not a bracket, got {reason}"),
        }
    }

    /// `eval::{from_raw,live,drop}` without a `FrameAnchor` path segment:
    /// dest / receiver type is the owner, as is the helper signature.
    #[test]
    fn analyze_accepts_from_raw_live_by_frame_anchor_ty() {
        let anchor = frame_anchor_adt();
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun_sig(
                        1,
                        &["pyre_interpreter", "eval", "from_raw"],
                        vec![ty()],
                        anchor.clone(),
                        json!("Opaque")
                    ),
                    opaque_fun_sig(
                        2,
                        &["pyre_interpreter", "eval", "live"],
                        vec![anchor.clone()],
                        ty(),
                        json!("Opaque")
                    ),
                    opaque_fun_sig(
                        3,
                        &["pyre_interpreter", "eval", "drop"],
                        vec![anchor.clone()],
                        ty(),
                        json!("Opaque")
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let place_a = |i: u64| json!({"kind": {"Local": i}, "ty": anchor.clone()});
        let call = |fun: u64, args: Vec<Value>, dest: u64, dest_ty: Value, target: u64| {
            mir_json::call(
                mir_json::fun(&fun, json!({})),
                &args,
                json!({"kind": {"Local": dest}, "ty": dest_ty}),
                &target,
                99,
            )
        };
        let body = body_of(
            5,
            vec![
                bb(call(
                    1,
                    vec![json!({"Read": place(1)})],
                    2,
                    anchor.clone(),
                    1,
                )),
                bb(call(2, vec![json!({"Read": place_a(2)})], 3, ty(), 2)),
                bb(call(3, vec![json!({"Move": place_a(2)})], 4, ty(), 3)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("FrameAnchor ops are identities, no bracket"),
            Err(reason) => panic!("FrameAnchor ops are identities, got {reason}"),
        }
        let fd = llbc.fn_by_id(1).expect("from_raw");
        assert!(
            super::super::frame_anchor::is_helper(fd, &llbc),
            "from_raw typed as FrameAnchor is a helper identity"
        );
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("from_raw helper must skip erase"),
            Err(reason) => panic!("from_raw helper must skip erase, got {reason}"),
        }
    }

    #[test]
    fn other_drop_is_not_a_scope_close() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["other", "drop"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let body = body_of(
            2,
            vec![
                bb(call_fun(1, vec![json!({"Move": place(1)})], 0, 1)),
                bb(json!("Return")),
            ],
        );
        let Ok(TermKind::Call { call, .. }) = body.body()[0].term_ref(&llbc) else {
            panic!("expected Call");
        };
        assert_eq!(mem_drop_scope_local(call, &llbc), None);
    }

    #[test]
    fn other_frame_anchor_push_is_not_anchor_open() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["other", "frame_anchor_push"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let body = body_of(1, vec![bb(call_fun(1, vec![], 0, 1)), bb(json!("Return"))]);
        let Ok(TermKind::Call { call, .. }) = body.body()[0].term_ref(&llbc) else {
            panic!("expected Call");
        };
        assert_eq!(classify_call(call, &llbc), None);
        assert!(
            !call_is_anchor_identity(call, &llbc),
            "other::frame_anchor_push is not a FrameAnchor identity"
        );
    }

    #[test]
    fn same_module_helper_is_not_a_frame_anchor_call() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_interpreter", "eval", "some_helper"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let body = body_of(1, vec![bb(call_fun(1, vec![], 0, 1)), bb(json!("Return"))]);
        let Ok(TermKind::Call { call, .. }) = body.body()[0].term_ref(&llbc) else {
            panic!("expected Call");
        };
        assert_eq!(classify_call(call, &llbc), None);
    }

    /// RootScope open, nested FrameAnchor identities, then get of an
    /// incoming slice. Slice Get is accepted only while `open > 0`;
    /// FrameAnchor ops do not close the still-active RootScope.
    #[test]
    fn anchor_close_inside_root_scope_keeps_scope_open() {
        let llbc = stack_ops_llbc();
        let body = body_of_args(
            1,
            8,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(5, vec![copy(0)], 3, 2)),
                bb(call_fun(7, vec![copy(3)], 4, 3)),
                bb(call_fun(8, vec![copy(1)], 5, 4)),
                bb(call_fun(2, vec![copy(5)], 6, 5)),
                bb(drop_local(2, 6)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    #[test]
    fn analyze_accepts_len_minus_one_after_pin() {
        let llbc = stack_ops_llbc();
        let body = len_minus_one_body(json!("Sub"));
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
        assert!(
            is_neutral(&body, &llbc),
            "len-1 of a just-pinned slot must be depth-neutral"
        );
    }

    /// `Drop` of the guard lives in an `is_cleanup` block. Return with
    /// published slots is accepted when a `Leaf::Open` bracket opened in
    /// this body is still open on the Return path.
    #[test]
    fn analyze_accepts_return_with_slots_when_unwind_resume_is_not_last() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            3,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(json!("Return")),
                bb_cleanup(json!("UnwindResume")),
                bb_cleanup(json!("UnwindTerminate")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    /// Publish one slot with no `Leaf::Open`. UnwindResume from a slice
    /// temporary must not forgive leftover depth at Return.
    #[test]
    fn analyze_refuses_return_with_published_slots_without_open_bracket() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            2,
            vec![
                bb(call_fun(4, vec![copy(0)], 1, 1)),
                bb(json!("Return")),
                bb_cleanup(json!("UnwindResume")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(Cow::Borrowed("returns-with-published-slots")) => {}
            Ok(Some(_)) => panic!("expected returns-with-published-slots, got accepted"),
            Ok(None) => panic!("expected returns-with-published-slots, got no bracket"),
            Err(reason) => panic!("expected returns-with-published-slots, got {reason}"),
        }
    }

    /// `pin_self`: pin, `len - 1`, return that index. The return place is
    /// the Index special; erase would strip its assignment. Open is still
    /// live on the Return path so leftover depth is forgiven and the
    /// slot-index check is what refuses.
    #[test]
    fn analyze_refuses_returning_the_len_minus_one_slot_index() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(4, vec![copy(1)], 3, 2)),
                bb(call_fun(3, vec![], 4, 3)),
                bb_stmts(
                    vec![assign_local(
                        0,
                        json!({"BinaryOp": [json!("Sub"), copy(4), usize_lit(1)]}),
                    )],
                    json!("Return"),
                ),
                bb(json!("UnwindResume")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(reason) if reason == "returns-slot-index" => {}
            Ok(Some(_)) => panic!("expected returns-slot-index, got accepted"),
            Ok(None) => panic!("expected returns-slot-index, got no bracket"),
            Err(reason) => panic!("expected returns-slot-index, got {reason}"),
        }
    }

    /// Harvest Return while this body's own Open is still live is the
    /// entry depth of that bracket (`analyze` forgives the same Return).
    /// A caller of such a helper is not `calls-stack-sensitive-fn`.
    #[test]
    fn harvest_treats_return_inside_own_bracket_as_depth_neutral() {
        let llbc = stack_ops_llbc();
        let helper = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb_stmts(
                    vec![assign_local(
                        2,
                        json!({"Aggregate": [
                            {"Array": [ty(), {"Deduplicated": 1}, null]},
                            [{"Move": place(0)}]
                        ]}),
                    )],
                    call_fun(8, vec![json!({"Move": place(2)})], 3, 2),
                ),
                bb(call_fun(2, vec![copy(3)], 0, 3)),
                bb(json!("Return")),
                json!({
                    "statements": [],
                    "terminator": {"span": span(), "kind": drop_local(1, 5)},
                    "kind": "Cleanup"
                }),
                bb_cleanup(json!("UnwindResume")),
            ],
        );
        let walk = stack_walk(&helper, &llbc, &|_| CalleeEffect::none());
        assert!(
            !walk.effect().leaves_above && walk.effect().is_none() && walk.saw_open,
            "Return inside own bracket must be depth-neutral: {}",
            walk.effect().describe()
        );
        assert!(
            is_neutral(&helper, &llbc),
            "harvest classifies the helper as effect none with saw_open"
        );

        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl(), root_scope_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(
                        4,
                        &["fixture", "own_bracket_helper"],
                        unstructured_fun_body(
                            4,
                            vec![
                                bb(call_fun(1, vec![], 1, 1)),
                                bb_stmts(
                                    vec![assign_local(
                                        2,
                                        json!({"Aggregate": [
                                            {"Array": [ty(), {"Deduplicated": 1}, null]},
                                            [{"Move": place(0)}]
                                        ]}),
                                    )],
                                    call_fun(2, vec![json!({"Move": place(2)})], 3, 2),
                                ),
                                bb(call_fun(3, vec![copy(3)], 0, 3)),
                                bb(json!("Return")),
                                json!({
                                    "statements": [],
                                    "terminator": {"span": span(), "kind": drop_local(1, 5)},
                                    "kind": "Cleanup"
                                }),
                                bb_cleanup(json!("UnwindResume")),
                            ],
                        ),
                    ),
                    opaque_fun(
                        5,
                        &["fixture", "own_bracket_caller"],
                        unstructured_fun_body(
                            3,
                            vec![
                                bb(call_fun(1, vec![], 1, 1)),
                                bb(call_fun(4, vec![], 2, 2)),
                                bb(drop_local(1, 3)),
                                bb(json!("Return")),
                            ],
                        ),
                    )
                ]
            }
        });
        let harvested = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        ensure_stack_sensitive_fns(&harvested);
        let helper_id = stack_fn_identity(&harvested, "own_bracket_helper");
        assert!(
            harvested.is_stack_depth_neutral_fn(&helper_id),
            "discover_stack_effects must publish the helper as depth-neutral"
        );
        assert!(
            !harvested.is_stack_leaves_above_fn(&helper_id),
            "discover_stack_effects must not mark the helper leaves_above"
        );
        let caller_fd = harvested.fn_by_id(5).expect("caller");
        let caller = caller_fd.unstructured().expect("caller body");
        match analyze(&caller, &harvested) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {
                panic!(
                    "caller of a depth-neutral own-bracket helper must not be calls-stack-sensitive-fn"
                )
            }
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase of the caller, got no bracket"),
            Err(reason) => panic!("expected accepted erase of the caller, got {reason}"),
        }
    }

    /// Nested Open A then Open B, Return with both still open: the
    /// outermost rewind is A's entry depth, not the join of A and B.
    #[test]
    fn harvest_nested_brackets_return_at_outer_entry_depth() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(1, vec![], 3, 3)),
                bb(call_fun(4, vec![copy(0)], 4, 4)),
                bb(json!("Return")),
                json!({
                    "statements": [],
                    "terminator": {"span": span(), "kind": drop_local(3, 6)},
                    "kind": "Cleanup"
                }),
                json!({
                    "statements": [],
                    "terminator": {"span": span(), "kind": drop_local(1, 7)},
                    "kind": "Cleanup"
                }),
                bb_cleanup(json!("UnwindResume")),
            ],
        );
        let walk = stack_walk(&body, &llbc, &|_| CalleeEffect::none());
        assert!(
            !walk.effect().leaves_above && walk.effect().is_none() && walk.saw_open,
            "Return inside nested brackets must rewind to the outer entry: {}",
            walk.effect().describe()
        );
    }

    /// One arm opens a bracket then Returns; the other arm pins with no
    /// Open. The bracketless pin is `leaves_above` and is not forgiven by
    /// the other arm's Open.
    #[test]
    fn harvest_return_after_bracketless_pin_on_other_arm_leaves_above() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            4,
            vec![
                bb(json!({"Switch": {
                    "discr": {"Read": place(0)},
                    "targets": {"If": [1, 2]}
                }})),
                bb(call_fun(1, vec![], 1, 3)),
                bb(call_fun(4, vec![copy(0)], 2, 4)),
                bb(call_fun(4, vec![copy(0)], 2, 5)),
                bb(json!("Return")),
                bb(json!("Return")),
                json!({
                    "statements": [],
                    "terminator": {"span": span(), "kind": drop_local(1, 7)},
                    "kind": "Cleanup"
                }),
                bb_cleanup(json!("UnwindResume")),
            ],
        );
        let walk = stack_walk(&body, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.effect().leaves_above,
            "bracketless pin on one arm must be leaves_above: {}",
            walk.effect().describe()
        );
    }

    /// Open, pin, `mem::drop(guard)`, then a bracketless pin: closing the
    /// guard must not excuse the later publish at Return.
    #[test]
    fn harvest_mem_drop_closes_guard_before_return() {
        let llbc = stack_ops_llbc_with_callee();
        let body = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(12, vec![json!({"Move": place(1)})], 3, 3)),
                bb(call_fun(4, vec![copy(0)], 4, 4)),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&body, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.effect().leaves_above,
            "mem::drop(guard) must not excuse a later bracketless pin: {}",
            walk.effect().describe()
        );
    }

    /// Open, pin, `_0 = move A`, Return: the caller now owns the guard, so
    /// Return must not rewind the published slots.
    #[test]
    fn harvest_guard_moved_to_return_place_does_not_rewind() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            3,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb_stmts(
                    vec![assign_local(0, json!({"Use": [{"Move": place(1)}, "Yes"]}))],
                    json!("Return"),
                ),
            ],
        );
        let walk = stack_walk(&body, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.effect().leaves_above,
            "a guard moved to the return place must stay published: {}",
            walk.effect().describe()
        );
    }

    /// Identity of `SharedOpcodeHandler::anchor` (`eval::<Impl>::anchor`):
    /// output is FrameAnchor, leaf `anchor`, no FrameAnchor path segment.
    /// Skip like `new` so the host push inside is not erased into a slot.
    #[test]
    fn is_frame_anchor_helper_skips_anchor_returning_frame_anchor() {
        let anchor = frame_anchor_adt();
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun_sig(
                        1,
                        &["eval", "<Impl>", "anchor"],
                        vec![ty()],
                        anchor.clone(),
                        json!("Opaque")
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let fd = llbc.fn_by_id(1).expect("anchor");
        assert!(
            super::super::frame_anchor::is_helper(fd, &llbc),
            "anchor returning FrameAnchor is a helper identity"
        );
        let body = body_of(2, vec![bb(json!("Return"))]);
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("anchor identity must skip erase"),
            Err(reason) => panic!("anchor identity must skip erase, got {reason}"),
        }
    }

    /// Returning a FrameAnchor is a Ref identity of the frame, not a
    /// published slot index. Analyze sees no bracket.
    #[test]
    fn analyze_refuses_returning_an_open_frame_anchor() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            2,
            vec![
                bb(call_fun(5, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
                bb(json!("UnwindResume")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("returning FrameAnchor is not a bracket"),
            Err(reason) => panic!("returning FrameAnchor is not a bracket, got {reason}"),
        }
    }

    #[test]
    fn analyze_accepts_len_minus_one_wrap_after_pin() {
        let llbc = stack_ops_llbc();
        let body = len_minus_one_body(json!({"Sub": "Wrap"}));
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    #[test]
    fn analyze_accepts_len_minus_one_subchecked_after_pin() {
        let llbc = stack_ops_llbc();
        let field0 = json!({
            "kind": {"Projection": [place(4), {"Field": [null, 0]}]},
            "ty": ty()
        });
        let body = body_of(
            7,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb_stmts(
                    vec![
                        assign_local(
                            4,
                            json!({"BinaryOp": ["SubChecked", copy(3), usize_lit(1)]}),
                        ),
                        assign_local(5, json!({"Use": [{"Move": field0}, "No"]})),
                    ],
                    call_fun(2, vec![copy(5)], 6, 4),
                ),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
        assert!(
            is_neutral(&body, &llbc),
            "SubChecked len-1 of a just-pinned slot must be depth-neutral"
        );
    }

    fn stmt(kind: Value) -> Value {
        json!({"span": span(), "kind": kind})
    }

    #[test]
    fn depth_neutral_refuses_unproven_stack_sensitive_callee() {
        let llbc = stack_ops_llbc_with_callee();
        let unproven = stack_fn_identity(&llbc, "unproven_callee");
        let observes = |identity: &str| {
            if identity == unproven {
                CalleeEffect::observes()
            } else {
                CalleeEffect::none()
            }
        };
        // After Close the depth is Known(0): every remaining slot is the
        // caller's, so an Observes callee is not neutral.
        let after_close = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(drop_local(1, 3)),
                bb(call_fun(5, vec![], 4, 4)),
                bb(json!("Return")),
            ],
        );
        assert!(
            !body_is_depth_neutral(&after_close, &llbc, &observes),
            "Observes callee at Known(0) must not be depth-neutral"
        );
        assert!(
            body_is_depth_neutral(&after_close, &llbc, &|_| CalleeEffect::none()),
            "the same body is depth-neutral once the callee is proven"
        );
        // Unproven callees inside our Open/Close are depth-neutral:
        // they see our pins, and Close rewinds the guard.
        let inside_scope = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(5, vec![], 3, 3)),
                bb(call_fun(5, vec![], 3, 4)),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&inside_scope, &llbc, &observes),
            "unproven callees inside our Open/Close are depth-neutral"
        );
    }

    #[test]
    fn open_pin_callee_close_observes_vs_leaves_above() {
        let llbc = stack_ops_llbc_with_callee();
        let effect = |identity: &str| callee_effect_of(&llbc, identity);
        let observes_inside = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(5, vec![], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&observes_inside, &llbc, &effect),
            "Open -> Pin -> Observes -> Close is depth-neutral"
        );
        match analyze(&observes_inside, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected erasure of Open/Pin/Observes/Close"),
            Err(reason) => panic!("expected erasure of Open/Pin/Observes/Close, got {reason}"),
        }
        let leaves_inside = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(7, vec![], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&leaves_inside, &llbc, &effect),
            "Open -> Pin -> LeavesAbove -> Close is depth-neutral"
        );
        match analyze(&leaves_inside, &llbc) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {}
            Ok(Some(_)) => panic!("expected calls-stack-sensitive-fn, got accepted"),
            Ok(None) => panic!("expected calls-stack-sensitive-fn, got no bracket"),
            Err(reason) => panic!("expected calls-stack-sensitive-fn, got {reason}"),
        }
        // A callee that reads below entry and also leaves slots: Close
        // still rewinds it, so the body stays neutral, but the erased
        // body would have no Close left.
        let observes_and_leaves_inside = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(11, vec![], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&observes_and_leaves_inside, &llbc, &effect),
            "Open -> Pin -> Observes+LeavesAbove -> Close is depth-neutral"
        );
        match analyze(&observes_and_leaves_inside, &llbc) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {}
            Ok(Some(_)) => panic!("expected calls-stack-sensitive-fn, got accepted"),
            Ok(None) => panic!("expected calls-stack-sensitive-fn, got no bracket"),
            Err(reason) => panic!("expected calls-stack-sensitive-fn, got {reason}"),
        }
        let only_observes_and_leaves =
            body_of(2, vec![bb(call_fun(11, vec![], 1, 1)), bb(json!("Return"))]);
        assert_eq!(
            stack_walk(&only_observes_and_leaves, &llbc, &effect).effect(),
            CalleeEffect::worst(),
            "a reader's leftover reaches its caller's summary"
        );
        let only_leaves = body_of(2, vec![bb(call_fun(7, vec![], 1, 1)), bb(json!("Return"))]);
        let walk = stack_walk(&only_leaves, &llbc, &effect);
        assert_eq!(
            walk.effect(),
            CalleeEffect::leaves_above(),
            "a body that only calls LeavesAbove and returns is LeavesAbove"
        );
        // `drop(roots)` is `core::mem::drop` of the guard (a Call, not a
        // `Drop` terminator). Same rewind as `TermKind::Drop`.
        let mem_drop_close = body_of(
            3,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(12, vec![json!({"Move": place(1)})], 3, 3)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&mem_drop_close, &llbc, &effect),
            "Open -> Pin -> mem::drop(guard) is depth-neutral"
        );
        match analyze(&mem_drop_close, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected erasure of Open/Pin/mem::drop"),
            Err(reason) => panic!("expected erasure of Open/Pin/mem::drop, got {reason}"),
        }
    }

    #[test]
    fn sensitive_call_outside_bracket_does_not_refuse_erase() {
        let llbc = stack_ops_llbc_with_callee_funs(vec![opaque_fun(
            13,
            &["other", "subject"],
            unstructured_fun_body(
                6,
                vec![
                    bb(call_fun(7, vec![], 5, 1)),
                    bb(call_fun(1, vec![], 1, 2)),
                    bb(call_fun(4, vec![copy(0)], 2, 3)),
                    bb(call_fun(3, vec![], 3, 4)),
                    bb_stmts(
                        vec![assign_local(
                            4,
                            json!({"BinaryOp": ["Sub", copy(3), usize_lit(1)]}),
                        )],
                        call_fun(2, vec![copy(4)], 5, 5),
                    ),
                    bb(drop_local(1, 6)),
                    bb(json!("Return")),
                ],
            ),
        )]);
        let fd = llbc.fn_by_id(13).expect("subject");
        let body = fd.unstructured().expect("body");
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        for block in erased.body() {
            let Ok(TermKind::Call { call, .. }) = block.term_ref(&llbc) else {
                continue;
            };
            if classify_call(&call, &llbc).is_some() {
                panic!(
                    "RootScope/shadow-stack leaf survived erase: {:?}",
                    callee_path(&call, &llbc)
                );
            }
        }
    }

    #[test]
    fn param_slots_callee_own_index_is_neutral_untracked_is_observes() {
        let llbc = stack_ops_llbc_with_callee();
        let effect = |identity: &str| callee_effect_of(&llbc, identity);
        let callee = body_of_args(
            1,
            3,
            vec![
                bb(call_fun(2, vec![json!({"Read": place(1)})], 2, 1)),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&callee, &llbc, &effect);
        assert!(
            !walk.effect().observes && walk.effect().param_slots == vec![0],
            "Get of a parameter index is ParamSlots, not Observes: {:?}",
            walk.effect()
        );
        assert!(
            !body_is_depth_neutral(&callee, &llbc, &effect),
            "a param_slots body is not depth-neutral"
        );
        let own_index = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb(call_fun(8, vec![json!({"Read": place(3)})], 4, 4)),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&own_index, &llbc, &effect),
            "caller passing its own Len index to a param_slots callee is depth-neutral"
        );
        match analyze(&own_index, &llbc) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {}
            Ok(Some(_)) => panic!("expected calls-stack-sensitive-fn, got accepted"),
            Ok(None) => panic!("expected calls-stack-sensitive-fn, got no bracket"),
            Err(reason) => panic!("expected calls-stack-sensitive-fn, got {reason}"),
        }
        let untracked = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(8, vec![json!({"Read": place(0)})], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&untracked, &llbc, &effect);
        assert!(
            walk.effect().observes,
            "caller passing an untracked index to a param_slots callee is Observes: why={:?}",
            walk.why
        );
        match analyze(&untracked, &llbc) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {}
            Ok(Some(_)) => panic!("expected calls-stack-sensitive-fn, got accepted"),
            Ok(None) => panic!("expected calls-stack-sensitive-fn, got no bracket"),
            Err(reason) => panic!("expected calls-stack-sensitive-fn, got {reason}"),
        }
        // B.1: param p + any unsigned operand stays param p.
        let param_plus = body_of_args(
            1,
            4,
            vec![
                bb_stmts(
                    vec![assign_local(
                        2,
                        json!({"BinaryOp": ["Add", json!({"Read": place(1)}), json!({"Read": place(3)})]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(2)})], 3, 1),
                ),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&param_plus, &llbc, &effect);
        assert!(
            !walk.effect().observes && walk.effect().param_slots == vec![0],
            "Get of param+unsigned is ParamSlots, not Observes: {:?}",
            walk.effect()
        );
        // B.1: Known(k) + unsigned local is AtLeast(k), still own.
        let known_plus = body_of(
            6,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb_stmts(
                    vec![assign_local(
                        4,
                        json!({"BinaryOp": ["Add", json!({"Read": place(3)}), json!({"Read": place(5)})]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(4)})], 5, 4),
                ),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&known_plus, &llbc, &effect),
            "Get of Len+unsigned must be own (AtLeast of the Len bound)"
        );
        // B.2: pin-style helper returns the entry-depth index; caller Get of dest is own.
        let pin_then_get = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(9, vec![], 3, 2)),
                bb(call_fun(2, vec![json!({"Read": place(3)})], 4, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&pin_then_get, &llbc, &effect),
            "Get of a returns_index dest (depth at the call) must be own"
        );
    }

    #[test]
    fn pin_style_body_returns_own_index_at_entry_depth() {
        let llbc = stack_ops_llbc();
        // Len into the return place, then Pin: every Return yields Known(0).
        let pin_style = body_of(
            3,
            vec![
                bb(call_fun(3, vec![], 0, 1)),
                bb(call_fun(4, vec![copy(1)], 2, 2)),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&pin_style, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.returns_index && walk.effect().leaves_above && !walk.effect().observes,
            "Len then Pin then Return of the Len dest is LeavesAbove+returns_index: {:?}",
            walk.effect()
        );
        let misses = body_of(
            3,
            vec![
                bb(call_fun(3, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(1)], 2, 2)),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&misses, &llbc, &|_| CalleeEffect::none());
        assert!(
            !walk.returns_index,
            "Return of unbound local 0 is not returns_index: {:?}",
            walk.effect()
        );
    }

    fn always_inline_pin_llbc() -> Llbc {
        let dummy = json!({"Unstructured": {
            "span": span(),
            "locals": {"arg_count": 0, "locals": [local_decl(0)]},
            "body": [bb(json!("Return"))]
        }});
        let helper = mir_json::unstructured(
            span(),
            1,
            json!([local_decl(0), local_decl(1), local_decl(2)]),
            json!([
                bb(call_fun(3, vec![], 0, 1)),
                bb(call_fun(4, vec![json!({"Read": place(1)})], 2, 2)),
                bb(json!("Return"))
            ]),
        );
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [frame_anchor_type_decl(), root_scope_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_len"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
                    opaque_fun(5, &["other", "caller"], dummy),
                    opaque_fun(6, &["other", "pin_helper"], helper)
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        let id = |suffix: &str| stack_fn_identity(&llbc, suffix);
        llbc.register_stack_sensitive_fns([id("pin_helper")]);
        llbc.register_stack_leaves_above_fns([id("pin_helper")]);
        llbc.register_stack_returns_index_fns([id("pin_helper")]);
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn pin_helper_caller_body() -> Unstructured {
        body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(6, vec![copy(0)], 2, 2)),
                bb(call_fun(2, vec![copy(2)], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
                bb_cleanup(json!("UnwindResume")),
            ],
        )
    }

    fn body_calls_fun_id(body: &Unstructured, llbc: &Llbc, id: u64) -> bool {
        body.body().iter().any(|bb| {
            matches!(
                bb.term_ref(llbc),
                Ok(TermKind::Call { call, .. }) if super::call_fun_decl_id(call) == Some(id)
            )
        })
    }

    /// A caller that opens a bracket, calls a Len-then-Pin helper, then
    /// Gets the returned slot. With `always_inline`, the helper is spliced
    /// so `analyze` sees `Leaf::Len` / `Leaf::Pin` and erases `push_roots`.
    #[test]
    fn erase_splices_always_inline_pin_helper() {
        let llbc = always_inline_pin_llbc();
        let fd = llbc.fn_by_id(5).expect("caller");
        let body = pin_helper_caller_body();
        assert!(
            body_calls_fun_id(&body, &llbc, 1),
            "fixture caller should call push_roots"
        );
        let erased = erase_or_keep(fd, body, &llbc, &|_| true);
        assert!(
            !body_calls_fun_id(&erased, &llbc, 1),
            "spliced pin helper should let erase remove push_roots"
        );
        assert!(
            !body_calls_fun_id(&erased, &llbc, 6),
            "always_inline helper Call should be spliced away"
        );
    }

    /// The same caller without the hint keeps the helper Call, so
    /// `analyze` still refuses and the extracted body is unchanged.
    #[test]
    fn erase_keeps_unhinted_pin_helper_refused() {
        let llbc = always_inline_pin_llbc();
        let fd = llbc.fn_by_id(5).expect("caller");
        let body = pin_helper_caller_body();
        let kept = erase_or_keep(fd, body, &llbc, &|_| false);
        assert!(
            body_calls_fun_id(&kept, &llbc, 1),
            "unhinted helper must not splice; push_roots stays"
        );
        assert!(
            body_calls_fun_id(&kept, &llbc, 6),
            "unhinted pin_helper Call must remain"
        );
    }

    fn effect_params(slots: Vec<u8>) -> CalleeEffect {
        CalleeEffect {
            observes: false,
            leaves_above: false,
            param_slots: slots,
            returns_index: false,
        }
    }

    #[test]
    fn callee_effect_join_leq_laws() {
        let bottom = CalleeEffect::bottom();
        let none = CalleeEffect::none();
        let observes = CalleeEffect::observes();
        let leaves = CalleeEffect::leaves_above();
        let params = effect_params(vec![0, 2]);
        let worst = CalleeEffect::worst();
        for x in [&bottom, &none, &observes, &leaves, &params, &worst] {
            assert!(x.leq(x), "leq reflexive {}", x.describe());
            assert_eq!(
                x.join_two_results(x),
                *x,
                "join idempotent {}",
                x.describe()
            );
            assert!(bottom.leq(x), "bottom ≼ {}", x.describe());
        }
        assert!(none.leq(&observes));
        assert!(none.leq(&leaves));
        assert!(none.leq(&params));
        assert!(observes.leq(&worst));
        assert!(leaves.leq(&worst));
        let joined = params.join_two_results(&observes);
        assert_eq!(observes.join_two_results(&params), joined);
        assert!(params.leq(&joined));
        assert!(observes.leq(&joined));
        assert!(joined.observes);
        assert_eq!(joined.param_slots, vec![0, 2]);
        assert!(!joined.returns_index);
        assert!(!joined.leaves_above);
        let a = effect_params(vec![0]);
        let b = effect_params(vec![1]);
        let u = a.join_two_results(&b);
        assert_eq!(u.param_slots, vec![0, 1]);
        assert!(a.leq(&u) && b.leq(&u));
        let must = CalleeEffect::bottom().join_two_results(&none);
        assert!(!must.returns_index, "true ≼ false, join is AND");
    }

    #[test]
    fn join_param_slots_with_observes_keeps_both() {
        let joined = effect_params(vec![0]).join_two_results(&CalleeEffect::observes());
        assert!(joined.observes && joined.param_slots == vec![0]);
        assert!(!joined.leaves_above && !joined.returns_index);
    }

    fn unstructured_fun_body(n_locals: u64, blocks: Vec<Value>) -> Value {
        mir_json::unstructured(
            span(),
            0,
            (0..n_locals).map(local_decl).collect::<Vec<_>>(),
            &blocks,
        )
    }

    #[test]
    fn recursive_pair_converges_without_visit_cap() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(
                        1,
                        &["other", "rec_a"],
                        unstructured_fun_body(
                            2,
                            vec![bb(call_fun(2, vec![], 1, 1)), bb(json!("Return"))],
                        ),
                    ),
                    opaque_fun(
                        2,
                        &["other", "rec_b"],
                        unstructured_fun_body(
                            2,
                            vec![bb(call_fun(1, vec![], 1, 1)), bb(json!("Return"))],
                        ),
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        let (sens, leaves, params, ret, obs, neutrals) = discover_stack_effects(&llbc);
        assert!(sens.is_empty(), "sens={sens:?}");
        assert!(leaves.is_empty(), "leaves={leaves:?}");
        assert!(params.is_empty(), "params={params:?}");
        assert!(ret.is_empty(), "ret={ret:?}");
        assert!(obs.is_empty(), "obs={obs:?}");
        assert!(neutrals.is_empty(), "neutrals={neutrals:?}");
    }

    #[test]
    fn returns_index_cycle_stays_true() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(
                        1,
                        &["pyre_object", "gc_roots", "shadow_stack_len"],
                        json!("Opaque"),
                    ),
                    opaque_fun(
                        2,
                        &["other", "ret_a"],
                        unstructured_fun_body(
                            3,
                            vec![
                                bb(call_fun(1, vec![], 0, 1)),
                                bb(call_fun(3, vec![], 2, 2)),
                                bb(json!("Return")),
                            ],
                        ),
                    ),
                    opaque_fun(
                        3,
                        &["other", "ret_b"],
                        unstructured_fun_body(
                            3,
                            vec![
                                bb(call_fun(1, vec![], 0, 1)),
                                bb(call_fun(2, vec![], 2, 2)),
                                bb(json!("Return")),
                            ],
                        ),
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        let (sens, _leaves, _params, ret, obs, _) = discover_stack_effects(&llbc);
        assert!(
            ret.iter().any(|id| id.contains("ret_a")) && ret.iter().any(|id| id.contains("ret_b")),
            "cycle must keep returns_index: ret={ret:?} sens={sens:?} obs={obs:?}"
        );
        assert!(obs.is_empty(), "obs={obs:?}");
    }

    #[test]
    fn inert_dag_peels_leaves_and_keeps_root_scope_local_body() {
        let root_scope_ty = root_scope_adt();
        let unit_ty = json!({
            "Adt": {"id": 0, "builtin": "Tuple", "generics": mir_json::no_generics()}
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [null, root_scope_type_decl()],
                "fun_decls": [
                    null,
                    opaque_fun(
                        1,
                        &["other", "inert_leaf"],
                        unstructured_fun_body(1, vec![bb(json!("Return"))]),
                    ),
                    opaque_fun(
                        2,
                        &["other", "inert_caller"],
                        unstructured_fun_body(
                            2,
                            vec![bb(call_fun(1, vec![], 1, 1)), bb(json!("Return"))],
                        ),
                    ),
                    opaque_fun(
                        3,
                        &["other", "root_drop_no_call"],
                        json!({
                            "Unstructured": {
                                "locals": {
                                    "arg_count": 1,
                                    "locals": [
                                        {"index": 0, "name": null, "span": span(), "ty": unit_ty},
                                        {"index": 1, "name": "g", "span": span(), "ty": root_scope_ty}
                                    ]
                                },
                                "body": [
                                    bb(drop_local(1, 1)),
                                    bb(json!("Return"))
                                ],
                                "span": span()
                            }
                        }),
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        let (sens, leaves, params, ret, obs, neutrals) = discover_stack_effects(&llbc);
        assert!(
            sens.iter().any(|id| id.contains("root_drop_no_call")),
            "root-scope local drop without Call must NOT be peeled as inert: sens={sens:?}"
        );
        assert!(
            leaves.iter().any(|id| id.contains("root_drop_no_call")),
            "leaves={leaves:?}"
        );
        assert!(
            obs.iter().any(|id| id.contains("root_drop_no_call")),
            "root-scope local drop without Call must observe: obs={obs:?}"
        );
        assert!(
            !sens.iter().any(|id| id.contains("inert_"))
                && !obs.iter().any(|id| id.contains("inert_")),
            "inert DAG must stay clean: sens={sens:?} obs={obs:?}"
        );
        assert!(params.is_empty(), "params={params:?}");
        assert!(ret.is_empty(), "ret={ret:?}");
        assert!(neutrals.is_empty(), "neutrals={neutrals:?}");
    }

    #[test]
    fn observes_param_slots_untracked_inside_open_is_observes() {
        let llbc = stack_ops_llbc_with_callee();
        let id = stack_fn_identity(&llbc, "unproven_callee");
        llbc.register_stack_param_slots_fns([(id, vec![0])]);
        let effect = |identity: &str| callee_effect_of(&llbc, identity);
        let untracked = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(5, vec![json!({"Read": place(0)})], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&untracked, &llbc, &effect);
        assert!(
            walk.effect().observes,
            "Observes+ParamSlots callee with an untracked index inside Open is Observes: {:?}",
            walk.effect()
        );
        let own = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb(call_fun(5, vec![json!({"Read": place(3)})], 4, 4)),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&own, &llbc, &effect),
            "own index to Observes+ParamSlots inside Open is depth-neutral"
        );
        match analyze(&own, &llbc) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {}
            Ok(Some(_)) => panic!("expected calls-stack-sensitive-fn, got accepted"),
            Ok(None) => panic!("expected calls-stack-sensitive-fn, got no bracket"),
            Err(reason) => panic!("expected calls-stack-sensitive-fn, got {reason}"),
        }
    }

    #[test]
    fn option_wrap_of_own_index_stays_own() {
        let llbc = stack_ops_llbc();
        let some = json!({"Adt": [
            {"builtin": null, "generics": {
                "const_generics": [], "regions": [], "trait_refs": [], "types": [ty()]
            }, "id": 1},
            1,
            null
        ]});
        let payload = json!({
            "kind": {"Projection": [place(4), {"Field": [1, 0]}]},
            "ty": ty()
        });
        // Open, Pin, Len, Some(len), extract payload, Get: the Option
        // wrap is identity on the usize, so the Get is still own.
        let body = body_of(
            7,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb_stmts(
                    vec![
                        assign_local(4, json!({"Aggregate": [some, [copy(3)]]})),
                        assign_local(5, json!({"Use": [{"Read": payload}, "No"]})),
                    ],
                    call_fun(2, vec![copy(5)], 6, 4),
                ),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        assert!(
            is_neutral(&body, &llbc),
            "Get of Option::Some(Len) payload must be own"
        );
    }

    #[test]
    fn inlined_guard_base_field_is_own_index() {
        let llbc = stack_ops_llbc();
        let field0 = json!({
            "kind": {"Projection": [place(1), {"Field": [null, 0]}]},
            "ty": ty()
        });
        // Open, two Pins, copy Guard.0 (inlined `RootScope::base`),
        // Get(base+1). rustc inlines `roots.base()` to a copy of field
        // 0; that word is the save_point index, so Get of it (or of
        // base+1) is still own. `set_add_value` is this shape.
        let body = body_of(
            7,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(4, vec![copy(0)], 3, 3)),
                bb_stmts(
                    vec![
                        assign_local(4, json!({"Use": [{"Read": field0}, "No"]})),
                        assign_local(5, json!({"BinaryOp": ["Add", copy(4), usize_lit(1)]})),
                    ],
                    call_fun(2, vec![copy(5)], 6, 4),
                ),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
        assert!(
            is_neutral(&body, &llbc),
            "Get of inlined Guard.0 + 1 must be own"
        );
    }

    #[test]
    fn look_through_get_of_later_param_is_not_arg0() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 3,
                "locals": (0..5u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(2, vec![copy(3)], 4, 1)),
                bb(json!("Return")),
            ]
        });
        let arg0_wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(2, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let caller_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": (0..6u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb(call_fun(5, vec![copy(0), copy(1), copy(3)], 4, 4)),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ]
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_len"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
                    opaque_fun(
                        5,
                        &["lib", "reload_slot"],
                        json!({ "Unstructured": wrapper_body })
                    ),
                    opaque_fun(
                        6,
                        &["lib", "get_arg0"],
                        json!({ "Unstructured": arg0_wrapper_body })
                    ),
                    opaque_fun(
                        7,
                        &["lib", "caller"],
                        json!({ "Unstructured": caller_body })
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let wrapper = llbc
            .fn_by_id(5)
            .expect("reload_slot")
            .unstructured()
            .unwrap();
        let walk = stack_walk(&wrapper, &llbc, &|_| CalleeEffect::none());
        assert!(
            !walk.effect().observes && walk.effect().param_slots == vec![2],
            "Get of argument 2 is ParamSlots[2]: {:?}",
            walk.effect()
        );
        let caller = llbc.fn_by_id(7).expect("caller").unstructured().unwrap();
        let reload_call = match caller.body()[3].term_ref(&llbc) {
            Ok(TermKind::Call { call, .. }) => call,
            other => panic!("expected wrapper Call, got {other:?}"),
        };
        assert!(
            classify_or_look_through(&reload_call, &llbc, &[], false).is_none(),
            "Get of argument 2 must not look through as Get of the receiver"
        );
        let arg0_caller = body_of(
            2,
            vec![bb(call_fun(6, vec![copy(0)], 1, 1)), bb(json!("Return"))],
        );
        let arg0_call = match arg0_caller.body()[0].term_ref(&llbc) {
            Ok(TermKind::Call { call, .. }) => call,
            other => panic!("expected arg0 wrapper Call, got {other:?}"),
        };
        assert!(
            matches!(
                classify_or_look_through(&arg0_call, &llbc, &[], false),
                Some((Leaf::Get, false))
            ),
            "Get of argument 0 still looks through as Get"
        );
        assert!(
            body_is_depth_neutral(&caller, &llbc, &|_| CalleeEffect::none()),
            "look-through as Get of the handle would Observe an untracked index"
        );
    }

    /// The slot-local dataflow walks every `Block.exits` target: a Drop or
    /// Assert continues at `target` like a Call. Missing those edges leaves
    /// a block reached only through them unvisited, and a slot it reads
    /// gets no bb0 null-init.
    #[test]
    fn slot_local_dataflow_follows_drop_and_assert_targets() {
        let drop = json!({"Drop": {
            "place": {"kind": {"Local": 0}, "ty": {"Deduplicated": 0}},
            "fn_ptr": {"kind": {"Fun": 0}, "generics": {}},
            "target": 3,
            "on_unwind": 7
        }});
        assert_eq!(json_term_forward_targets(&drop), vec![3]);
        let assert_term = json!({"Assert": {
            "assert": {"cond": {"Copy": place(1)}, "expected": true, "check_kind": null},
            "target": 4,
            "on_unwind": 7
        }});
        assert_eq!(json_term_forward_targets(&assert_term), vec![4]);
    }

    /// A helper that keeps `(*arg0).f1` and `(*arg0).f0` in two root slots,
    /// the shape of `RDict::pin_table_and_entries` and its two inverses.
    struct ArgSlotFixture;

    impl ArgSlotFixture {
        const PUBLISH: u64 = 16;
        const RELOAD: u64 = 17;
        const SET: u64 = 18;
        const CALLER: u64 = 19;

        fn field(field: u64) -> Value {
            let object = json!({"kind": {"Projection": [place(1), "Deref"]}, "ty": ty()});
            json!({"kind": {"Projection": [object, {"Field": [null, field]}]}, "ty": ty()})
        }

        fn use_of(place: Value) -> Value {
            json!({"Use": [{"Read": place}, "Yes"]})
        }

        /// Local 1 is the `&mut` receiver; local 0 is `()` or a word.
        fn body(args: u64, unit: bool, blocks: Vec<Value>) -> Value {
            let locals: Vec<Value> = (0..9u64)
                .map(|i| match i {
                    0 if unit => local_ty(
                        0,
                        json!({"Adt": {
                            "id": 0,
                            "builtin": "Tuple",
                            "generics": mir_json::no_generics()
                        }}),
                    ),
                    1 => local_ty(1, json!({"Ref": ["Erased", ty(), "Mut"]})),
                    _ => local_decl(i),
                })
                .collect();
            json!({
                "span": span(),
                "locals": {"arg_count": args, "locals": locals},
                "body": blocks
            })
        }

        /// Publishes `first` in slot 0 and field 0 in slot 1, then calls `then`.
        fn publish(first: Value, then: u64) -> Value {
            Self::body(
                1,
                false,
                vec![
                    bb_stmts(
                        vec![
                            assign_local(3, first),
                            assign_local(4, Self::use_of(Self::field(0))),
                            assign_local(
                                5,
                                json!({"Aggregate": [
                                    {"Array": [ty(), usize_lit(2)]},
                                    [copy(3), copy(4)]
                                ]}),
                            ),
                        ],
                        call_fun(8, vec![copy(5)], 2, 1),
                    ),
                    bb(call_fun(then, vec![copy(1)], 6, 2)),
                    bb_stmts(
                        vec![assign_local(0, Self::use_of(place(2)))],
                        json!("Return"),
                    ),
                ],
            )
        }

        /// Stores slot 0 in field `first` and slot 1 in field `second`.
        fn reload(first: u64, second: u64) -> Value {
            Self::body(
                2,
                true,
                vec![
                    bb(call_fun(2, vec![copy(2)], 3, 1)),
                    bb(call_fun(14, vec![copy(2), usize_lit(1)], 4, 2)),
                    bb_stmts(
                        vec![assign_local(5, Self::use_of(pair_field(4, 0)))],
                        call_fun(2, vec![copy(5)], 6, 3),
                    ),
                    bb_stmts(
                        vec![
                            assign_place(Self::field(first), Self::use_of(place(3))),
                            assign_place(Self::field(second), Self::use_of(place(6))),
                        ],
                        json!("Return"),
                    ),
                ],
            )
        }

        fn set(value: Value) -> Value {
            Self::body(
                2,
                true,
                vec![
                    bb_stmts(
                        vec![assign_local(3, value)],
                        call_fun(11, vec![copy(2), copy(3)], 4, 1),
                    ),
                    bb(json!("Return")),
                ],
            )
        }

        fn llbc(publish: Value, reload: Value, set: Value) -> Llbc {
            Self::llbc_of(publish, reload, set, vec![])
        }

        /// The caller runs `between` after the publish and before the reload.
        fn llbc_of(publish: Value, reload: Value, set: Value, between: Vec<Value>) -> Llbc {
            let unstructured = |body: Value| json!({ "Unstructured": body });
            let receiver =
                || json!({"Read": {"kind": {"Local": 1}, "ty": {"Ref": ["Erased", ty(), "Mut"]}}});
            let caller = Self::body(
                1,
                true,
                vec![
                    bb(call_fun(1, vec![], 2, 1)),
                    bb(call_fun(Self::PUBLISH, vec![receiver()], 3, 2)),
                    bb_stmts(
                        between,
                        call_fun(Self::RELOAD, vec![receiver(), copy(3)], 4, 3),
                    ),
                    bb(drop_local(2, 4)),
                    bb(json!("Return")),
                ],
            );
            let root = |id: u64, name: &str| {
                opaque_fun(id, &["pyre_object", "gc_roots", name], json!("Opaque"))
            };
            let file = json!({
                "charon_version": "t",
                "has_errors": false,
                "translated": {
                    "crate_name": "c",
                    "fun_decls": [
                        null,
                        root(1, "push_roots"),
                        root(2, "shadow_stack_get"),
                        root(3, "shadow_stack_len"),
                        root(4, "pin_root"),
                        null,
                        null,
                        null,
                        root(8, "pin_roots"),
                        null,
                        null,
                        root(11, "shadow_stack_set"),
                        opaque_fun(
                            12,
                            &["pyre_object", "gc_hook", "gc_store_write_barrier"],
                            json!("Opaque")
                        ),
                        opaque_fun(13, &["other", "count_a_store"], json!("Opaque")),
                        opaque_fun(
                            14,
                            &["core", "intrinsics", "add_with_overflow"],
                            json!("Opaque")
                        ),
                        null,
                        opaque_fun(Self::PUBLISH, &["lib", "publish"], unstructured(publish)),
                        opaque_fun(Self::RELOAD, &["lib", "reload"], unstructured(reload)),
                        opaque_fun(Self::SET, &["lib", "set"], unstructured(set)),
                        opaque_fun(Self::CALLER, &["lib", "caller"], unstructured(caller))
                    ]
                }
            });
            let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
            llbc.mark_stack_sensitive_fns_complete();
            llbc
        }

        /// What `helper` is read as, spelled `kind slot<-field ...`.
        fn read(llbc: &Llbc, helper: u64) -> Option<String> {
            let args = vec![copy(1), copy(3)];
            let body = body_of(
                4,
                vec![bb(call_fun(helper, args, 2, 1)), bb(json!("Return"))],
            );
            let Ok(TermKind::Call { call, .. }) = body.body()[0].term_ref(llbc) else {
                panic!("fixture call");
            };
            let root_stack = super::super::RootStackState::new(llbc);
            let helper = arg_slot_helper(call, llbc, &root_stack);
            let again = arg_slot_helper(call, llbc, &root_stack);
            assert_eq!(root_stack.arg_slot_helpers.borrow().len(), 1);
            assert_eq!(
                helper.as_ref().map(std::rc::Rc::as_ptr),
                again.as_ref().map(std::rc::Rc::as_ptr),
                "the second read of a helper is the kept one"
            );
            let spell = |kind: &str, slots: &[(usize, ArgProj)]| {
                slots.iter().fold(kind.to_string(), |s, (slot, proj)| {
                    format!("{s} {slot}={}.{:?}", proj.arg, proj.fields)
                })
            };
            Some(match &*helper? {
                ArgSlotHelper::Publish(fields) => fields
                    .iter()
                    .enumerate()
                    .fold("publish".to_string(), |s, (slot, proj)| {
                        format!("{s} {slot}={}.{:?}", proj.arg, proj.fields)
                    }),
                ArgSlotHelper::Reload { index_arg, slots } => {
                    spell(&format!("reload@{index_arg}"), slots)
                }
                ArgSlotHelper::Set { index_arg, slots } => {
                    spell(&format!("set@{index_arg}"), slots)
                }
            })
        }
    }

    #[test]
    fn arg_slot_helper_names_the_slot_of_every_field() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let llbc = X::llbc(X::publish(field(1), 12), X::reload(1, 0), X::set(field(1)));
        assert_eq!(
            X::read(&llbc, X::PUBLISH).as_deref(),
            Some("publish 0=0.[1] 1=0.[0]")
        );
        assert_eq!(
            X::read(&llbc, X::RELOAD).as_deref(),
            Some("reload@1 0=0.[1] 1=0.[0]")
        );
        assert_eq!(X::read(&llbc, X::SET).as_deref(), Some("set@1 0=0.[1]"));
    }

    /// A call the root protocol does not name is an effect of the helper; the
    /// erase would drop it with the call.
    #[test]
    fn arg_slot_helper_refuses_an_unknown_call() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let llbc = X::llbc(X::publish(field(1), 13), X::reload(1, 0), X::set(field(1)));
        assert_eq!(X::read(&llbc, X::PUBLISH), None);
    }

    /// The overflow check of a slot index goes with the index. Any other
    /// assertion can fail, and the erase would drop it.
    #[test]
    fn arg_slot_helper_refuses_an_assertion_of_the_helper() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let read = |assert: Value, as_stmt: bool| {
            let mut reload = X::reload(1, 0);
            let blocks = reload["body"].as_array_mut().expect("blocks");
            if as_stmt {
                let stmts = blocks[2]["statements"].as_array_mut().expect("statements");
                stmts.insert(
                    0,
                    json!({"kind": {"Assert": assert}, "comments_before": [], "span": span()}),
                );
            } else {
                let last = blocks.len() as u64;
                blocks[1]["terminator"]["kind"]["Call"]["target"] = json!(last);
                blocks.push(bb(json!({
                    "Assert": {"assert": assert, "target": 2, "on_unwind": 99}
                })));
            }
            let llbc = X::llbc(X::publish(field(1), 12), reload, X::set(field(1)));
            X::read(&llbc, X::RELOAD)
        };
        let assert = |cond: Value, expected: bool| json!({"cond": {"Read": cond}, "expected": expected, "check_kind": null});
        for as_stmt in [false, true] {
            assert_eq!(
                read(assert(pair_field(4, 1), false), as_stmt).as_deref(),
                Some("reload@1 0=0.[1] 1=0.[0]")
            );
            for other in [assert(pair_field(4, 1), true), assert(X::field(2), true)] {
                assert_eq!(read(other, as_stmt), None);
            }
        }
    }

    /// A slot read called by a helper goes with it, so an assertion or a store
    /// of its own refuses it as one of the helper does.
    #[test]
    fn helper_slot_read_refuses_an_assertion_or_a_store() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        // `shadow_stack_get(index)`, then `between` on the way to the return.
        let read = |between: Value| {
            let getter = X::body(
                2,
                false,
                vec![
                    bb(call_fun(2, vec![copy(2)], 3, 1)),
                    bb(between),
                    bb_stmts(vec![assign_local(0, X::use_of(place(3)))], json!("Return")),
                ],
            );
            let llbc = X::llbc(X::publish(field(1), 12), X::reload(1, 0), getter);
            let body = body_of(
                4,
                vec![
                    bb(call_fun(X::SET, vec![copy(1), copy(3)], 2, 1)),
                    bb(json!("Return")),
                ],
            );
            let Ok(TermKind::Call { call, .. }) = body.body()[0].term_ref(&llbc) else {
                panic!("fixture call");
            };
            helper_slot_read(call, &llbc)
        };
        let second = call_fun(2, vec![copy(2)], 4, 2);
        assert_eq!(read(second.clone()), Some((1, 0)));
        let mut store = second;
        store["Call"]["dest"] = X::field(1);
        assert_eq!(read(store), None);
        let assert = json!({
            "cond": {"Read": X::field(2)}, "expected": true, "check_kind": null
        });
        assert_eq!(
            read(json!({"Assert": {"assert": assert, "target": 2, "on_unwind": 99}})),
            None
        );
    }

    /// A slot holds the livevar itself (`shadowstack.py` `push_roots`), not a
    /// value computed from it.
    #[test]
    fn arg_slot_helper_refuses_a_computed_value() {
        type X = ArgSlotFixture;
        let negated = json!({"UnaryOp": ["Not", {"Read": X::field(1)}]});
        let llbc = X::llbc(
            X::publish(negated.clone(), 12),
            X::reload(1, 0),
            X::set(negated),
        );
        assert_eq!(X::read(&llbc, X::PUBLISH), None);
        assert_eq!(X::read(&llbc, X::SET), None);
    }

    /// The erase drops a reload because nothing moves in a jitcode. That holds
    /// only for the field the slot was written from.
    #[test]
    fn erase_drops_a_reload_only_into_the_published_field() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let verdict = |reload: Value| {
            let llbc = X::llbc(X::publish(field(1), 12), reload, X::set(field(1)));
            let fd = llbc.fn_by_id(X::CALLER).expect("caller");
            let body = fd.unstructured().expect("caller body");
            analyze(&body, &llbc).map(|plan| plan.is_some())
        };
        assert_eq!(verdict(X::reload(1, 0)), Ok(true));
        for other in [X::reload(0, 1), X::reload(1, 2)] {
            assert_eq!(verdict(other), Err("reload-of-another-field".into()));
        }
    }

    /// `pop_roots` gives the field its published value back. A write in
    /// between makes that a store the erase must not drop.
    #[test]
    fn erase_refuses_a_reload_of_a_field_written_after_the_publish() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let verdict = |between: Value| {
            let llbc = X::llbc_of(
                X::publish(field(1), 12),
                X::reload(1, 0),
                X::set(field(1)),
                vec![between],
            );
            let fd = llbc.fn_by_id(X::CALLER).expect("caller");
            let body = fd.unstructured().expect("caller body");
            analyze(&body, &llbc).map(|plan| plan.is_some())
        };
        let write = |i| assign_place(X::field(i), X::use_of(place(5)));
        let borrow = |i, kind: &str| {
            assign_local(
                5,
                json!({"Ref": {"place": X::field(i), "kind": kind, "ptr_metadata": null}}),
            )
        };
        let reborrow = assign_local(
            5,
            json!({"Ref": {"place": deref_place(1), "kind": "Mut", "ptr_metadata": null}}),
        );
        // A write of another field and a shared borrow keep the value.
        for kept in [write(2), borrow(2, "Mut"), borrow(1, "Shared"), reborrow] {
            assert_eq!(verdict(kept), Ok(true));
        }
        for written in [write(0), write(1), borrow(0, "Mut"), borrow(1, "Mut")] {
            assert_eq!(verdict(written), Err("reload-of-a-written-field".into()));
        }
    }

    /// The erase continues after the call, so a helper that can loop is not
    /// the root protocol alone.
    #[test]
    fn arg_slot_helper_refuses_a_loop() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let mut reload = X::reload(1, 0);
        let last = reload["body"].as_array().expect("blocks").len() - 1;
        reload["body"][last]["terminator"]["kind"] = json!({"Goto": {"target": 0}});
        let llbc = X::llbc(X::publish(field(1), 12), reload, X::set(field(1)));
        assert_eq!(X::read(&llbc, X::RELOAD), None);
    }

    /// Every projection of a nested argument field has the type it selects.
    #[test]
    fn caller_arg_projection_types_every_step() {
        let (outer, inner) = (json!("outer"), json!("inner"));
        let proj = ArgProj {
            arg: 0,
            deref: false,
            fields: vec![2, 1],
            tys: vec![outer.clone(), inner.clone()],
        };
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let llbc = X::llbc(X::publish(field(1), 12), X::reload(1, 0), X::set(field(1)));
        let operand = caller_arg_proj_operand(&json!([copy(1)]), &proj, &llbc).expect("operand");
        assert_eq!(operand["Read"]["ty"], inner);
        assert_eq!(operand["Read"]["kind"]["Projection"][0]["ty"], outer);
    }

    /// A BinaryOp in the wrapper body is not a copy/cast forward of the
    /// leaf (`inline.py` `BaseInliner.copy_block`). Look-through refuses.
    #[test]
    fn look_through_refuses_wrapper_with_binop() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..4u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb_stmts(
                    vec![assign_local(
                        2,
                        json!({"BinaryOp": ["Add", copy(1), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![copy(1)], 0, 1),
                ),
                bb(json!("Return")),
            ]
        });
        let caller_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": (0..2u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(5, vec![copy(0)], 1, 1)),
                bb(json!("Return")),
            ]
        });
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_len"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
                    opaque_fun(
                        5,
                        &["lib", "get_with_add"],
                        json!({ "Unstructured": wrapper_body })
                    ),
                    opaque_fun(
                        6,
                        &["lib", "caller"],
                        json!({ "Unstructured": caller_body })
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let caller = llbc.fn_by_id(6).expect("caller").unstructured().unwrap();
        let call = match caller.body()[0].term_ref(&llbc) {
            Ok(TermKind::Call { call, .. }) => call,
            other => panic!("expected wrapper Call, got {other:?}"),
        };
        assert!(
            classify_or_look_through(&call, &llbc, &[], false).is_none(),
            "BinaryOp wrapper must not look through as Get"
        );
    }

    #[test]
    fn field_of_param_used_as_index_is_param_slots() {
        let llbc = stack_ops_llbc();
        let field0 = json!({
            "kind": {"Projection": [place(1), {"Field": [null, 0]}]},
            "ty": ty()
        });
        // Get of a usize field of argument 0: the caller supplied that
        // value, so the body is ParamSlots not Observes.
        let callee = body_of_args(
            1,
            4,
            vec![
                bb_stmts(
                    vec![assign_local(2, json!({"Use": [{"Read": field0}, "No"]}))],
                    call_fun(2, vec![json!({"Read": place(2)})], 3, 1),
                ),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&callee, &llbc, &|_| CalleeEffect::none());
        assert!(
            !walk.effect().observes && walk.effect().param_slots == vec![0],
            "Get of param.field is ParamSlots: {:?}",
            walk.effect()
        );
        let deref_field = json!({
            "kind": {"Projection": [
                {"kind": {"Projection": [place(1), "Deref"]}, "ty": ty()},
                {"Field": [null, 0]}
            ]},
            "ty": ty()
        });
        let via_ref = body_of_args(
            1,
            4,
            vec![
                bb_stmts(
                    vec![assign_local(
                        2,
                        json!({"Use": [{"Read": deref_field}, "No"]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(2)})], 3, 1),
                ),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&via_ref, &llbc, &|_| CalleeEffect::none());
        assert!(
            !walk.effect().observes && walk.effect().param_slots == vec![0],
            "Get of (*param).field is ParamSlots: {:?}",
            walk.effect()
        );
    }

    #[test]
    fn pointer_field_of_param_is_not_param_slots() {
        let llbc = stack_ops_llbc();
        let ptr_ty = json!({"RawPtr": [ty(), "Mut"]});
        let field0 = json!({
            "kind": {"Projection": [place(1), {"Field": [null, 0]}]},
            "ty": ptr_ty
        });
        // Get of a pointer field of argument 0: the word is a handle,
        // not the usize the caller supplied as a slot index.
        let callee = body_of_args(
            1,
            4,
            vec![
                bb_stmts(
                    vec![assign_local(2, json!({"Use": [{"Read": field0}, "No"]}))],
                    call_fun(2, vec![json!({"Read": place(2)})], 3, 1),
                ),
                bb(json!("Return")),
            ],
        );
        let walk = stack_walk(&callee, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.effect().observes && walk.effect().param_slots.is_empty(),
            "Get of param.pointer_field is Observes, not ParamSlots: {:?}",
            walk.effect()
        );
    }

    #[test]
    fn struct_return_with_index_field_is_returns_index() {
        let llbc = stack_ops_llbc();
        let adt = json!({
            "Adt": [{"builtin": null, "generics": mir_json::no_generics(), "id": 1}, 0, null],
        });
        // Len into a field of the return struct: the body returns an
        // own-index carrier.
        let helper = body_of(
            3,
            vec![
                bb(call_fun(3, vec![], 1, 1)),
                bb_stmts(
                    vec![assign_local(
                        0,
                        json!({"Aggregate": [adt, [copy(1), copy(2)]]}),
                    )],
                    json!("Return"),
                ),
            ],
        );
        let walk = stack_walk(&helper, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.returns_index && !walk.effect().observes,
            "Return of a struct holding a Len dest is returns_index: {:?}",
            walk.effect()
        );
        let llbc = stack_ops_llbc_with_callee();
        let effect = |identity: &str| callee_effect_of(&llbc, identity);
        // Caller treats the dest as an own-index carrier and passes it
        // to a ParamSlots callee.
        let caller = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(10, vec![], 3, 3)),
                bb(call_fun(8, vec![copy(3)], 4, 4)),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&caller, &llbc, &effect),
            "ParamSlots of a returns_index struct dest must be own"
        );
        let ref_of = json!({
            "kind": {"Local": 3},
            "ty": ty()
        });
        let via_ref = body_of(
            6,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(10, vec![], 3, 3)),
                bb_stmts(
                    vec![assign_local(
                        4,
                        json!({"Ref": {
                            "kind": "Mut",
                            "place": ref_of,
                            "ptr_metadata": {"Const": null}
                        }}),
                    )],
                    call_fun(8, vec![copy(4)], 5, 4),
                ),
                bb(drop_local(1, 5)),
                bb(json!("Return")),
            ],
        );
        assert!(
            body_is_depth_neutral(&via_ref, &llbc, &effect),
            "ParamSlots of a &mut returns_index dest must be own"
        );
    }

    #[test]
    fn bounds_assert_not_erased_when_length_local_is_reassigned() {
        let llbc = stack_ops_llbc_with_callee();
        let array = json!({"Assign": [
            place(2),
            {"Aggregate": [
                {"Array": [ty(), {"Deduplicated": 1}, null]},
                [
                    {"Move": place(7)},
                    {"Move": place(8)},
                    {"Move": place(9)}
                ]
            ]}
        ]});
        let len_of_array = json!({"Assign": [
            place(5),
            {"Len": place(2)}
        ]});
        let unknown = json!({"Assign": [
            place(5),
            {"Use": [{"Read": place(6)}, "Yes"]}
        ]});
        let assert_term = json!({"Assert": {
            "assert": {
                "cond": {"Read": place(3)},
                "expected": true,
                "check_kind": {"BoundsCheck": {
                    "len": {"Read": place(5)},
                    "index": {"Read": place(3)}
                }}
            },
            "target": 6,
            "on_unwind": 99
        }});
        let body = body_of(
            10,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb_stmts(
                    vec![stmt(array)],
                    call_fun(6, vec![json!({"Move": place(2)})], 3, 2),
                ),
                bb(json!({"Switch": {
                    "discr": {"Read": place(0)},
                    "targets": {"If": [3, 4]}
                }})),
                bb_stmts(vec![stmt(len_of_array)], json!({"Goto": {"target": 5}})),
                bb_stmts(vec![stmt(unknown)], json!({"Goto": {"target": 5}})),
                bb_stmts(vec![], assert_term),
                bb(drop_local(1, 7)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(plan)) => assert!(
                !plan.terms.contains_key(&5),
                "bounds assert must not be erased when the length local is assigned on two paths"
            ),
            Err(reason) => assert_eq!(
                reason, "unmodeled-use-in-terminator",
                "keeping the bracket is the sound answer when the length local disagrees across paths"
            ),
            Ok(None) => panic!("body has a root bracket"),
        }
    }

    /// Chained `base + i` then a later real add: rustc's Overflow
    /// `check_kind` may still name the erased `SliceIndexPair` as
    /// panic-message metadata. That is not a use of the slot.
    #[test]
    fn overflow_check_kind_naming_erased_slice_index_is_not_a_use() {
        let llbc = stack_ops_llbc_with_callee();
        let pair_field1 =
            json!({"kind": {"Projection": [place(8), {"Field": [null, 1]}]}, "ty": ty()});
        let body = body_of_args(
            1,
            9,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(6, vec![copy_local(1)], 3, 2)),
                bb_stmts(
                    vec![assign_local(
                        5,
                        json!({"BinaryOp": ["AddChecked", copy_local(3), copy_local(4)]}),
                    )],
                    json!({"Goto": {"target": 3}}),
                ),
                bb_stmts(
                    vec![assign_local(
                        8,
                        json!({"BinaryOp": ["AddChecked", copy_local(6), copy_local(7)]}),
                    )],
                    json!({"Assert": {
                        "assert": {
                            "cond": {"Move": pair_field1},
                            "expected": false,
                            "check_kind": {"Overflow": [
                                {"Add": "Wrap"},
                                {"Read": place(4)},
                                {"Read": place(5)}
                            ]}
                        },
                        "target": 4,
                        "on_unwind": 99
                    }}),
                ),
                bb(drop_local(2, 5)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    #[test]
    fn bounds_check_against_unrelated_length_is_refused() {
        let specials = HashMap::from([(
            5usize,
            Special::Index {
                k: 0,
                relative: false,
                floor: 0,
            },
        )]);
        let assert: majit_charon_reader::ullbc::AssertStmt = serde_json::from_value(json!({
            "cond": {"Read": place(5)},
            "expected": true,
            "check_kind": {"BoundsCheck": {
                "len": {"Read": place(9)},
                "index": {"Read": place(5)}
            }}
        }))
        .expect("assert");
        assert!(
            !assert_is_slot_index_bounds_check(
                &assert,
                &specials,
                &HashMap::new(),
                &fixture_llbc()
            ),
            "BoundsCheck against a length that is not the erased slot array must refuse"
        );
    }

    #[test]
    fn bounds_check_of_erased_slot_index_against_slot_len_is_accepted() {
        let specials = HashMap::from([
            (
                5usize,
                Special::Index {
                    k: 0,
                    relative: false,
                    floor: 0,
                },
            ),
            (
                6usize,
                Special::Index {
                    k: 3,
                    relative: true,
                    floor: 0,
                },
            ),
        ]);
        let assert: majit_charon_reader::ullbc::AssertStmt = serde_json::from_value(json!({
            "cond": {"Read": place(5)},
            "expected": true,
            "check_kind": {"BoundsCheck": {
                "len": {"Read": place(6)},
                "index": {"Read": place(5)}
            }}
        }))
        .expect("assert");
        assert!(
            assert_is_slot_index_bounds_check(&assert, &specials, &HashMap::new(), &fixture_llbc()),
            "index 0 of a 3-slot erased array is true by construction"
        );
    }

    fn getter_llbc() -> Llbc {
        let capture_body = mir_json::unstructured(
            span(),
            2,
            (0..4).map(local_decl).collect::<Vec<_>>(),
            json!([
                bb(call_fun(3, vec![json!({"Read": place(1)})], 0, 1)),
                bb(json!("Return"))
            ]),
        );
        let field0 = json!({
            "kind": {"Projection": [place(3), {"Field": [null, 0]}]},
            "ty": ty()
        });
        let plus_const_body = mir_json::unstructured(
            span(),
            2,
            (0..5).map(local_decl).collect::<Vec<_>>(),
            json!([
                bb_stmts(
                    vec![assign_local(
                        3,
                        json!({"BinaryOp": [
                            "AddChecked",
                            {"Read": place(1)},
                            usize_lit(1)
                        ]}),
                    )],
                    json!({"Assert": {
                        "assert": {
                            "cond": {"Move": {
                                "kind": {"Projection": [place(3), {"Field": [null, 1]}]},
                                "ty": ty()
                            }},
                            "expected": false,
                            "check_kind": {"Overflow": [
                                {"Add": "Wrap"},
                                {"Read": place(1)},
                                usize_lit(1)
                            ]}
                        },
                        "target": 1,
                        "on_unwind": 99
                    }}),
                ),
                bb_stmts(
                    vec![assign_local(4, json!({"Use": [{"Move": field0}, "Yes"]}))],
                    call_fun(3, vec![json!({"Move": place(4)})], 0, 2),
                ),
                bb(json!("Return"))
            ]),
        );
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
                    opaque_fun(5, &["fixture", "capture", "call"], capture_body),
                    opaque_fun(6, &["fixture", "plus_const", "call"], plus_const_body),
                    opaque_fun(7, &["fixture", "other"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn copy_local(i: u64) -> Value {
        json!({"Read": place(i)})
    }

    fn move_local(i: u64) -> Value {
        json!({"Move": place(i)})
    }

    fn borrow_local(dest: u64, src: u64) -> Value {
        assign_local(
            dest,
            json!({"Ref": {"place": place(src), "kind": "Shared", "ptr_metadata": null}}),
        )
    }

    fn closure_aggregate(dest: u64, capture: u64) -> Value {
        assign_local(
            dest,
            json!({"Aggregate": [{"Adt": [3026, null]}, [move_local(capture)]]}),
        )
    }

    fn empty_unit(dest: u64) -> Value {
        assign_local(dest, json!({"Aggregate": [{"Adt": [0, null]}, []]}))
    }

    fn pin_two_array_stmts() -> Vec<Value> {
        vec![
            assign_local(8, json!({"Use": [copy_local(0), "Yes"]})),
            assign_local(9, json!({"Use": [copy_local(0), "Yes"]})),
            assign_local(
                6,
                json!({"Aggregate": [
                    {"Array": [ty(), {"Deduplicated": 1}, null]},
                    [move_local(8), move_local(9)]
                ]}),
            ),
            borrow_local(7, 6),
        ]
    }

    fn capture_of_base(borrow: u64, closure: u64, recv: u64, unit: u64) -> Vec<Value> {
        vec![
            borrow_local(borrow, 4),
            closure_aggregate(closure, borrow),
            borrow_local(recv, closure),
            empty_unit(unit),
        ]
    }

    /// `long_rshift` shape: Open, `pin_roots(&[a, b])`, closures over the
    /// base, `shadow_stack_get` of the captured index and of `captured + 1`.
    fn long_rshift_shape_body(call_after_close: bool) -> Unstructured {
        let mut blocks = vec![
            bb(call_fun(1, vec![], 1, 1)),
            bb_stmts(
                pin_two_array_stmts(),
                call_fun(2, vec![move_local(7)], 4, 2),
            ),
        ];
        let capture_a = capture_of_base(12, 11, 18, 19);
        if call_after_close {
            blocks.push(bb_stmts(capture_a, drop_local(1, 3)));
            blocks.push(bb(call_fun(5, vec![copy_local(18), copy_local(19)], 30, 4)));
            blocks.push(bb(json!("Return")));
        } else {
            blocks.push(bb_stmts(
                capture_a,
                call_fun(5, vec![copy_local(18), copy_local(19)], 30, 3),
            ));
            blocks.push(bb_stmts(
                capture_of_base(14, 13, 20, 21),
                call_fun(6, vec![copy_local(20), copy_local(21)], 31, 4),
            ));
            blocks.push(bb(drop_local(1, 5)));
            blocks.push(bb(json!("Return")));
        }
        body_of(32, blocks)
    }

    #[test]
    fn analyze_erases_long_rshift_closure_capture() {
        let llbc = getter_llbc();
        let body = long_rshift_shape_body(false);
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        let n_locals = 32;
        let slot0 = local_place_json(n_locals, &ty());
        let slot1 = local_place_json(n_locals + 1, &ty());
        let rewrite0 = plan.terms.get(&2).expect("capture get rewritten");
        assert_eq!(
            rewrite0.stmts,
            vec![json!({"Assign": [
                place(30),
                {"Use": [{"Read": slot0}, "Yes"]}
            ]})],
            "|| shadow_stack_get(base) is a copy of slot 0"
        );
        let rewrite1 = plan.terms.get(&3).expect("plus-const get rewritten");
        assert_eq!(
            rewrite1.stmts,
            vec![json!({"Assign": [
                place(31),
                {"Use": [{"Read": slot1}, "Yes"]}
            ]})],
            "|| shadow_stack_get(base + 1) is a copy of slot 1"
        );
    }

    /// The product registers a slot getter as ParamSlots (the captured
    /// index is the closure parameter) before `analyze` runs.
    /// `getter_llbc` alone leaves that table empty, so the early refuse
    /// never sees the call. Registering it is what `ensure_stack_sensitive_fns`
    /// does.
    #[test]
    fn analyze_erases_param_slots_registered_slot_getter() {
        let llbc = getter_llbc();
        let rows = ["capture::call", "plus_const::call"]
            .map(|suffix| (stack_fn_identity(&llbc, suffix), vec![0u8]));
        llbc.register_stack_param_slots_fns(rows);
        let body = long_rshift_shape_body(false);
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        let n_locals = 32;
        let slot0 = local_place_json(n_locals, &ty());
        let slot1 = local_place_json(n_locals + 1, &ty());
        let rewrite0 = plan.terms.get(&2).expect("capture get rewritten");
        assert_eq!(
            rewrite0.stmts,
            vec![json!({"Assign": [
                place(30),
                {"Use": [{"Read": slot0}, "Yes"]}
            ]})],
            "a ParamSlots capture getter is still a copy of slot 0"
        );
        let rewrite1 = plan.terms.get(&3).expect("plus-const get rewritten");
        assert_eq!(
            rewrite1.stmts,
            vec![json!({"Assign": [
                place(31),
                {"Use": [{"Read": slot1}, "Yes"]}
            ]})],
            "a ParamSlots plus-const getter is still a copy of slot 1"
        );
    }

    /// A recognized getter that does not peel must keep the bracket.
    /// Erasing the pins and leaving `shadow_stack_get` would read a stack
    /// this body no longer pushes.
    #[test]
    fn analyze_refuses_unpeeled_slot_getter() {
        let llbc = getter_llbc();
        llbc.register_stack_param_slots_fns([(
            stack_fn_identity(&llbc, "capture::call"),
            vec![0u8],
        )]);
        let blocks = vec![
            bb(call_fun(1, vec![], 1, 1)),
            bb_stmts(
                pin_two_array_stmts(),
                call_fun(2, vec![move_local(7)], 4, 2),
            ),
            bb(call_fun(5, vec![copy_local(0), copy_local(0)], 30, 3)),
            bb(drop_local(1, 4)),
            bb(json!("Return")),
        ];
        match analyze(&body_of(32, blocks), &llbc) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {}
            Ok(Some(_)) => panic!("expected calls-stack-sensitive-fn, got accepted"),
            Ok(None) => panic!("expected calls-stack-sensitive-fn, got no bracket"),
            Err(reason) => panic!("expected calls-stack-sensitive-fn, got {reason}"),
        }
    }

    #[test]
    fn analyze_refuses_capture_escapes_when_closure_is_passed() {
        let llbc = getter_llbc();
        let blocks = vec![
            bb(call_fun(1, vec![], 1, 1)),
            bb_stmts(
                pin_two_array_stmts(),
                call_fun(2, vec![move_local(7)], 4, 2),
            ),
            bb_stmts(
                capture_of_base(12, 11, 18, 19),
                call_fun(5, vec![copy_local(18), copy_local(19)], 30, 3),
            ),
            bb(call_fun(7, vec![copy_local(11)], 31, 4)),
            bb(drop_local(1, 5)),
            bb(json!("Return")),
        ];
        let body = body_of(32, blocks);
        match analyze(&body, &llbc) {
            Err(reason) if reason == "capture-escapes" => {}
            Ok(Some(_)) => panic!("expected capture-escapes, got accepted"),
            Ok(None) => panic!("expected capture-escapes, got no bracket"),
            Err(reason) => panic!("expected capture-escapes, got {reason}"),
        }
    }

    #[test]
    fn analyze_refuses_closure_get_after_close() {
        let llbc = getter_llbc();
        let body = long_rshift_shape_body(true);
        match analyze(&body, &llbc) {
            Err(reason) if reason == "get-above-depth" => {}
            Ok(Some(_)) => panic!("expected get-above-depth, got accepted"),
            Ok(None) => panic!("expected get-above-depth, got no bracket"),
            Err(reason) => panic!("expected get-above-depth, got {reason}"),
        }
    }

    #[test]
    fn analyze_getter_body_still_refuses_index_not_static() {
        let llbc = getter_llbc();
        let fd = llbc.fn_by_id(5).expect("capture getter");
        let body = fd.unstructured().expect("getter body");
        match analyze(&body, &llbc) {
            Err(reason) if reason == "index-not-static" => {}
            Ok(Some(_)) => panic!("expected index-not-static, got accepted"),
            Ok(None) => panic!("expected index-not-static, got no bracket"),
            Err(reason) => panic!("expected index-not-static, got {reason}"),
        }
    }

    fn incoming_slice_llbc() -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_len"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
                    opaque_fun(5, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn slice_index_use_json(slice_local: u64, dest: u64, k: u64) -> Value {
        let deref = json!({
            "kind": {"Projection": [place(slice_local), "Deref"]},
            "ty": ty()
        });
        json!({"Assign": [
            place(dest),
            {"Use": [{"Read": {
                "kind": {"Projection": [deref, {"Index": {
                    "offset": {"Const": [
                        {"Integer": {"Unsigned": ["Usize", k.to_string()]}},
                        {"Deduplicated": 0}
                    ]},
                    "from_end": false
                }}]},
                "ty": ty()
            }}, "Yes"]}
        ]})
    }

    /// `__majit_wrap_dict_descr_keys` shape: incoming `&[PyObjectRef]`,
    /// `get(base)`, then `len` / `pin_root` / `get(len)`.
    fn dict_descr_keys_shape_body(get_after_close: bool) -> Unstructured {
        let mut blocks = vec![
            bb(call_fun(1, vec![], 2, 1)),
            bb(call_fun(5, vec![copy_local(1)], 3, 2)),
        ];
        if get_after_close {
            blocks.push(bb(drop_local(2, 3)));
            blocks.push(bb(call_fun(2, vec![copy_local(3)], 4, 4)));
            blocks.push(bb(json!("Return")));
        } else {
            blocks.push(bb(call_fun(2, vec![copy_local(3)], 4, 3)));
            blocks.push(bb(call_fun(3, vec![], 5, 4)));
            blocks.push(bb(call_fun(4, vec![copy_local(4)], 6, 5)));
            blocks.push(bb(call_fun(2, vec![copy_local(5)], 7, 6)));
            blocks.push(bb(drop_local(2, 7)));
            blocks.push(bb(json!("Return")));
        }
        body_of_args(1, 8, blocks)
    }

    #[test]
    fn analyze_erases_incoming_slice_then_scalar_pin() {
        let llbc = incoming_slice_llbc();
        let body = dict_descr_keys_shape_body(false);
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        let rewrite_base = plan.terms.get(&2).expect("get(base) rewritten");
        assert_eq!(
            rewrite_base.stmts,
            vec![slice_index_use_json(1, 4, 0)],
            "get(base) of an incoming slice is (*args)[0]"
        );
        let n_locals = 8;
        let slot0 = local_place_json(n_locals, &ty());
        let rewrite_len = plan.terms.get(&5).expect("get(len) rewritten");
        assert_eq!(
            rewrite_len.stmts,
            vec![json!({"Assign": [
                place(7),
                {"Use": [{"Read": slot0}, "Yes"]}
            ]})],
            "get(len) after pin_root is scalar slot 0; the slice adds no depth"
        );
        assert_eq!(plan.slot_count, 1, "incoming slice is not a scalar slot");
    }

    #[test]
    fn analyze_erases_array_aggregate_in_predecessor_block() {
        let llbc = incoming_slice_llbc();
        let array = json!({"Aggregate": [
            {"Array": [ty(), {"Deduplicated": 1}, null]},
            [move_local(3), move_local(4)]
        ]});
        let body = body_of(
            6,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb_stmts(vec![assign_local(2, array)], json!({"Goto": {"target": 2}})),
                bb(call_fun(5, vec![move_local(2)], 5, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    #[test]
    fn analyze_refuses_incoming_slice_get_with_runtime_index() {
        let llbc = incoming_slice_llbc();
        let body = body_of_args(
            1,
            6,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(5, vec![copy_local(1)], 3, 2)),
                bb_stmts(
                    vec![assign_local(
                        4,
                        json!({"BinaryOp": ["Add", copy_local(3), copy_local(0)]}),
                    )],
                    call_fun(2, vec![copy_local(4)], 5, 3),
                ),
                bb(drop_local(2, 4)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(reason) if reason == "index-not-static" => {}
            Ok(Some(_)) => panic!("expected index-not-static, got accepted"),
            Ok(None) => panic!("expected index-not-static, got no bracket"),
            Err(reason) => panic!("expected index-not-static, got {reason}"),
        }
    }

    /// `do_call` n>1 / `make_user_call_frame` `get(args_base + i)`: `i` is a
    /// local this body assigned, not a parameter. Dummy `k == 0` names the
    /// get operand as the element index.
    #[test]
    fn analyze_erases_incoming_slice_get_with_assigned_runtime_index() {
        let llbc = incoming_slice_llbc();
        let body = body_of_args(
            1,
            7,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(5, vec![copy_local(1)], 3, 2)),
                bb_stmts(
                    vec![
                        assign_local(4, json!({"Len": place(1)})),
                        assign_local(
                            5,
                            json!({"BinaryOp": ["Add", copy_local(3), copy_local(4)]}),
                        ),
                    ],
                    call_fun(2, vec![copy_local(5)], 6, 3),
                ),
                bb(drop_local(2, 4)),
                bb(json!("Return")),
            ],
        );
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => {
                panic!("expected accepted erase of assigned runtime slice index, got {reason}")
            }
        };
        assert!(
            plan.removed.get(&2).is_none_or(|r| !r.contains(&1)),
            "dummy-k base+i stays assigned so Get can use that dest as the index"
        );
    }

    /// `try_new` `pin_roots(&live)` / `FrameBox::new` publish of a phi
    /// slice: leftover local after the same-block walk, not an incoming
    /// parameter and not an array aggregate.
    #[test]
    fn analyze_erases_leftover_local_slice_publish() {
        let llbc = incoming_slice_llbc();
        let body = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(5, vec![copy_local(2)], 3, 2)),
                bb(call_fun(2, vec![copy_local(3)], 4, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected leftover-slice publish to erase, got {reason}"),
        }
    }

    #[test]
    fn analyze_refuses_incoming_slice_get_after_close() {
        let llbc = incoming_slice_llbc();
        let body = dict_descr_keys_shape_body(true);
        match analyze(&body, &llbc) {
            Err(reason) if reason == "get-above-depth" => {}
            Ok(Some(_)) => panic!("expected get-above-depth, got accepted"),
            Ok(None) => panic!("expected get-above-depth, got no bracket"),
            Err(reason) => panic!("expected get-above-depth, got {reason}"),
        }
    }

    /// Early return at slice-only depth 0 joins `pin_root` (depth 1) at
    /// the guard's Drop; the Drop rewinds, so the join is accepted.
    #[test]
    fn analyze_erases_incoming_slice_early_return_join_at_drop() {
        let llbc = incoming_slice_llbc();
        let body = body_of_args(
            1,
            8,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(5, vec![copy_local(1)], 3, 2)),
                bb(call_fun(2, vec![copy_local(3)], 4, 3)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(4)},
                    "targets": {"If": [4, 5]}
                }})),
                bb(json!({"Goto": {"target": 8}})),
                bb(call_fun(3, vec![], 5, 6)),
                bb(call_fun(4, vec![copy_local(4)], 6, 7)),
                bb(call_fun(2, vec![copy_local(5)], 7, 8)),
                bb(drop_local(2, 9)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(plan)) => {
                assert_eq!(plan.slot_count, 1, "only the scalar pin is a slot");
            }
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    /// Extra `pin_root` on one arm joining a non-Drop continuation, then
    /// Drop of this body's guard. A join postdominated by that Drop lets
    /// `slot_count` take max over arms.
    #[test]
    fn analyze_erases_extra_pin_join_at_non_drop_then_drop() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(json!({"Goto": {"target": 7}})),
                bb(drop_local(1, 8)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(plan)) => {
                assert_eq!(plan.slot_count, 2, "max over arms, extra pin is slot 1");
            }
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    /// Pins that accumulate around a loop join with no postdominating Drop
    /// still refuse: the lattice would climb, and there is no rewind of
    /// this body's open guard on every path to an exit.
    #[test]
    fn analyze_refuses_extra_pin_loop_join_without_drop() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 2)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(reason) if reason == "depth-disagrees-at-merge" => {}
            Ok(Some(_)) => panic!("expected depth-disagrees-at-merge, got accepted"),
            Ok(None) => panic!("expected depth-disagrees-at-merge, got no bracket"),
            Err(reason) => panic!("expected depth-disagrees-at-merge, got {reason}"),
        }
    }

    /// Get of the extra pin is rewritten on the writing arm only (SSA
    /// slot locals). The join does not grow a Get of slot 1.
    #[test]
    fn analyze_erases_extra_pin_get_stays_on_writing_arm() {
        let llbc = stack_ops_llbc();
        let n_locals: u64 = 7;
        let body = body_of(
            n_locals,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 8}})),
                bb(call_fun(3, vec![], 4, 5)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 5, 6)),
                bb(call_fun(2, vec![copy_local(4)], 6, 7)),
                bb(json!({"Goto": {"target": 8}})),
                bb(json!({"Goto": {"target": 9}})),
                bb(drop_local(1, 10)),
                bb(json!("Return")),
            ],
        );
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert_eq!(plan.slot_count, 2, "max over arms");
        let slot1 = local_place_json(n_locals as usize + 1, &ty());
        let rewrite_get = plan.terms.get(&6).expect("Get of extra pin rewritten");
        assert_eq!(
            rewrite_get.stmts,
            vec![json!({"Assign": [
                place(6),
                {"Use": [{"Read": slot1}, "Yes"]}
            ]})],
            "Get of the extra pin is Read of slot 1 on the writing arm"
        );
        assert!(
            plan.terms.get(&3).is_none(),
            "the no-extra-pin arm has no Get of slot 1"
        );
        assert!(
            plan.terms.get(&8).is_none(),
            "the join does not Get the extra pin"
        );
    }

    /// A dominating pin gets no bb0 null-init. An extra pin on one arm
    /// and a `len - 1` read at the join is refused.
    #[test]
    fn erase_inits_slot_read_without_dominating_assign() {
        let llbc = stack_ops_llbc();
        let fd: FunDecl =
            serde_json::from_value(opaque_fun(9, &["other", "subject"], json!("Opaque")))
                .expect("subject FunDecl");
        let bb0_inits_slot = |erased: &Unstructured, slot_local: usize| {
            let expected = super::assign_json(
                super::local_place_json(slot_local, &ty()),
                super::null_ptr_rvalue(&ty()),
            );
            erased.body()[0]
                .statements
                .iter()
                .any(|stmt| stmt.kind_value() == &expected)
        };

        let dominating = len_minus_one_body(json!("Sub"));
        let erased = match erase_shadow_stack(&fd, &dominating, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        let n_locals = dominating.locals.locals.len();
        assert!(
            !bb0_inits_slot(&erased, n_locals),
            "a dominating pin must not null-init its slot at bb0"
        );

        let n_locals: u64 = 7;
        let correlated = body_of(
            n_locals,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![copy(0)], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(3, vec![], 4, 7)),
                bb_stmts(
                    vec![assign_local(
                        5,
                        json!({"BinaryOp": ["Sub", copy(4), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![copy(5)], 6, 8),
                ),
                bb(drop_local(1, 9)),
                bb(json!("Return")),
            ],
        );
        match erase_shadow_stack(&fd, &correlated, &llbc) {
            Err(reason) if reason == "relative-get-below-join" => {}
            Ok(Some(_)) => panic!("expected relative-get-below-join, got accepted"),
            Ok(None) => panic!("expected relative-get-below-join, got no bracket"),
            Err(reason) => panic!("expected relative-get-below-join, got {reason}"),
        }
    }

    /// Two-phase walk: the short arm reaches the join first. After the join
    /// a Len, a pin, and a Get of that Len. Emit walks at the Probe
    /// fixpoint: the Get copies the pin after the join (`slot == hi`).
    #[test]
    fn analyze_rewrites_len_after_disagreeing_join_at_final_depth() {
        let llbc = stack_ops_llbc();
        let n_locals: u64 = 7;
        let body = body_of(
            n_locals,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(3, vec![], 4, 7)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 5, 8)),
                bb(call_fun(2, vec![copy_local(4)], 6, 9)),
                bb(drop_local(1, 10)),
                bb(json!("Return")),
            ],
        );
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert_eq!(plan.slot_count, 3, "obj + extra pin + pin after join");
        let hi = 2usize;
        let slot_hi = local_place_json(n_locals as usize + hi, &ty());
        let rewrite_get = plan.terms.get(&8).expect("Get of Len index rewritten");
        assert_eq!(
            rewrite_get.stmts,
            vec![json!({"Assign": [
                place(6),
                {"Use": [{"Read": slot_hi}, "Yes"]}
            ]})],
            "Get of the Len index copies the pin after the join (slot hi)"
        );
    }

    /// After a disagreeing join, `guard.base() + 1` is an absolute index in
    /// the `[lo, hi)` band and refuses `absolute-get-above-join-floor`.
    #[test]
    fn analyze_refuses_absolute_get_in_join_band() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            8,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 4, 7)),
                bb(call_fun(9, vec![copy_scope(1)], 5, 8)),
                bb_stmts(
                    vec![assign_local(
                        6,
                        json!({"BinaryOp": ["Add", json!({"Read": place(5)}), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(6)})], 7, 9),
                ),
                bb(drop_local(1, 10)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(reason) if reason == "absolute-get-above-join-floor" => {}
            Ok(Some(_)) => panic!("expected absolute-get-above-join-floor, got accepted"),
            Ok(None) => panic!("expected absolute-get-above-join-floor, got no bracket"),
            Err(reason) => panic!("expected absolute-get-above-join-floor, got {reason}"),
        }
    }

    /// Same CFG as [`analyze_refuses_absolute_get_in_join_band`], slot 0
    /// sits below `lo`. The index is `guard.base() + 0`, not a literal.
    #[test]
    fn analyze_accepts_absolute_get_below_join_floor() {
        let llbc = stack_ops_llbc();
        let n_locals: u64 = 8;
        let body = body_of(
            n_locals,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 4, 7)),
                bb(call_fun(9, vec![copy_scope(1)], 5, 8)),
                bb_stmts(
                    vec![assign_local(
                        6,
                        json!({"BinaryOp": ["Add", json!({"Read": place(5)}), usize_lit(0)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(6)})], 7, 9),
                ),
                bb(drop_local(1, 10)),
                bb(json!("Return")),
            ],
        );
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        let slot0 = local_place_json(n_locals as usize, &ty());
        let rewrite_get = plan.terms.get(&8).expect("Get of slot 0 rewritten");
        assert_eq!(
            rewrite_get.stmts,
            vec![json!({"Assign": [
                place(7),
                {"Use": [{"Read": slot0}, "Yes"]}
            ]})],
            "absolute get below the join floor copies slot 0"
        );
    }

    /// Declare `local` as `&T` (`kind` `"Shared"`) or `&mut T` (`"Mut"`).
    fn with_ref_local(mut body: Unstructured, local: usize, kind: &str) -> Unstructured {
        body.locals.locals[local].ty =
            serde_json::from_value(json!({"Ref": ["Erased", ty(), kind]})).expect("reference type");
        body
    }

    /// `if roots_moved(base, args) { <rebuild from the slots> }`: the answer is
    /// `false` in a jitcode, so the rebuild arm (a runtime-index read the walk
    /// cannot model) does not refuse the body. That holds for the list the run
    /// was published from only.
    #[test]
    fn erase_drops_the_rebuild_arm_of_roots_moved() {
        let llbc = stack_ops_llbc();
        let read = |i: u64| json!({"Read": place(i)});
        let body_of = |kind: &str, discr: u64, copy_is_borrowed: bool, base: u64, list: u64| {
            let mut before_test = vec![assign_local(6, json!({"Use": [read(5), "Yes"]}))];
            if copy_is_borrowed {
                before_test.push(assign_local(
                    8,
                    json!({"Ref": {"place": place(6), "kind": "Mut", "ptr_metadata": {"Const": {"kind": {"Adt": []}, "ty": ty()}}}}),
                ));
            }
            let body = body_of_args(
                2,
                9,
                vec![
                    bb(call_fun(1, vec![], 3, 1)),
                    bb(call_fun(8, vec![read(2)], 4, 2)),
                    bb(call_fun(9, vec![copy_scope(3)], 7, 3)),
                    bb(call_fun(12, vec![read(base), read(list)], 5, 4)),
                    bb_stmts(
                        before_test,
                        json!({"Switch": {"discr": read(discr), "targets": {"If": [5, 6]}}}),
                    ),
                    bb(call_fun(2, vec![read(1)], 8, 6)),
                    bb(drop_local(3, 7)),
                    bb(json!("Return")),
                ],
            );
            with_ref_local(body, 2, kind)
        };
        let body = |discr, copy_is_borrowed, base, list| {
            body_of("Shared", discr, copy_is_borrowed, base, list)
        };
        let fd: FunDecl =
            serde_json::from_value(opaque_fun(9, &["other", "subject"], json!("Opaque")))
                .expect("subject FunDecl");
        let erased = match erase_shadow_stack(&fd, &body(6, false, 4, 2), &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert!(
            matches!(
                erased.body()[4].term_ref(&llbc),
                Ok(TermKind::Goto { target: 6 })
            ),
            "the branch on the answer must take its else edge"
        );
        assert!(
            erase_shadow_stack(&fd, &body(1, false, 4, 2), &llbc).is_err(),
            "a branch on any other local keeps the unmodeled read reachable"
        );
        assert!(
            erase_shadow_stack(&fd, &body(6, true, 4, 2), &llbc).is_err(),
            "a copy that is borrowed mutably may no longer hold the answer"
        );
        for (base, list, what) in [
            (1, 2, "a base the body did not publish"),
            (4, 1, "a list other than the published one"),
        ] {
            match erase_shadow_stack(&fd, &body(6, false, base, list), &llbc) {
                Err(Cow::Borrowed("roots-moved-other-run")) => {}
                other => panic!("{what}: expected roots-moved-other-run, got {other:?}"),
            }
        }
        // A callee may write the items of a `&mut` list.
        match erase_shadow_stack(&fd, &body_of("Mut", 6, false, 4, 2), &llbc) {
            Err(Cow::Borrowed("roots-moved-writable-list")) => {}
            other => panic!("expected roots-moved-writable-list, got {other:?}"),
        }
    }

    /// An element store between the publish and `roots_moved` makes the native
    /// answer true with nothing moved, so the erased `false` would keep the
    /// stored item where the slots hold the published one. A store before the
    /// publish is in both copies, and one after the test is not compared.
    #[test]
    fn erase_refuses_roots_moved_after_an_unmirrored_store() {
        let llbc = stack_ops_llbc();
        let read = |i: u64| json!({"Read": place(i)});
        let body = |store_at: usize, through: u64| {
            let stmts = |at: usize| {
                if at != store_at {
                    return Vec::new();
                }
                vec![
                    assign_local(6, json!({"Use": [copy_local(2), "Yes"]})),
                    assign_place(
                        index_place(through, usize_lit(0)),
                        json!({"Use": [copy_local(1), "Yes"]}),
                    ),
                ]
            };
            let body = body_of_args(
                2,
                9,
                vec![
                    bb(call_fun(1, vec![], 3, 1)),
                    bb_stmts(stmts(1), call_fun(8, vec![read(2)], 4, 2)),
                    bb_stmts(stmts(2), call_fun(12, vec![read(4), read(2)], 5, 3)),
                    bb_stmts(
                        stmts(3),
                        json!({"Switch": {"discr": read(5), "targets": {"If": [4, 5]}}}),
                    ),
                    bb(call_fun(2, vec![read(1)], 7, 5)),
                    bb(drop_local(3, 6)),
                    bb(json!("Return")),
                ],
            );
            with_ref_local(body, 2, "Shared")
        };
        let fd: FunDecl =
            serde_json::from_value(opaque_fun(9, &["other", "subject"], json!("Opaque")))
                .expect("subject FunDecl");
        // Local 1 is another list: it can be a view of the same items.
        for through in [1, 2, 6] {
            for store_at in [1, 3] {
                match erase_shadow_stack(&fd, &body(store_at, through), &llbc) {
                    Ok(Some(_)) => {}
                    other => panic!("store in bb{store_at} through {through}: {other:?}"),
                }
            }
            match erase_shadow_stack(&fd, &body(2, through), &llbc) {
                Err(Cow::Borrowed("roots-moved-after-unmirrored-store")) => {}
                other => panic!("store through {through}: {other:?}"),
            }
        }
    }

    /// Two SwitchInt on the same unmodified local: pin count per arm of
    /// the first matches get count per arm of the second
    /// (`funccall_flat_from_args` `match nargs`).
    #[test]
    fn analyze_erases_repeated_switch_on_same_scrutinee() {
        let llbc = stack_ops_llbc();
        let abort = json!({"Abort": "UndefinedBehavior"});
        let body = body_of_args(
            1,
            12,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(switch_int(1, &[(0, 2), (1, 3)], 11)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 4, 5)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 5, 4)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 6, 5)),
                // `guard.base() + k`, not a literal: `shadow_stack_get(0)`
                // names a caller slot (`index-not-static`).
                bb(call_fun(9, vec![copy_scope(2)], 3, 6)),
                bb(switch_int(1, &[(0, 7), (1, 8)], 11)),
                bb_stmts(
                    vec![assign_local(
                        7,
                        json!({"BinaryOp": ["Add", json!({"Read": place(3)}), usize_lit(0)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(7)})], 8, 10),
                ),
                bb_stmts(
                    vec![assign_local(
                        7,
                        json!({"BinaryOp": ["Add", json!({"Read": place(3)}), usize_lit(0)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(7)})], 9, 9),
                ),
                bb_stmts(
                    vec![assign_local(
                        11,
                        json!({"BinaryOp": ["Add", json!({"Read": place(3)}), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(11)})], 10, 10),
                ),
                bb(drop_local(2, 12)),
                bb(abort),
                bb(json!("Return")),
            ],
        );
        let n_locals = body.locals.locals.len();
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected erasure of correlated pin/get switches"),
            Err(reason) => panic!("expected erasure of correlated pin/get switches, got {reason}"),
        };
        assert!(
            rewrite_copies_slot(&plan, 7, 0, n_locals),
            "arm 0 get must copy the slot that arm pinned"
        );
        assert!(
            rewrite_copies_slot(&plan, 8, 0, n_locals),
            "arm 1 first get must copy slot 0"
        );
        assert!(
            rewrite_copies_slot(&plan, 9, 1, n_locals),
            "arm 1 second get must copy the second pin of that arm"
        );
        let fd: FunDecl =
            serde_json::from_value(opaque_fun(9, &["other", "subject"], json!("Opaque")))
                .expect("subject FunDecl");
        let erased = match erase_shadow_stack(&fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        let seeded: Vec<usize> = erased.body()[0]
            .statements
            .iter()
            .filter_map(|stmt| match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, _)) => place_local(place),
                _ => None,
            })
            .filter(|local| *local >= n_locals)
            .collect();
        assert!(
            (0..plan.slot_count).all(|k| seeded.contains(&(n_locals + k))),
            "every extra-pin slot must be seeded in bb0, got {seeded:?} for {} slots",
            plan.slot_count
        );
    }

    /// Two SwitchInt arms restore different depths into the same successor:
    /// the first switch's extra-pin join records snapshots 1 and 2, the
    /// second switch's restored-arm path (`covers && lo != depth`) walks
    /// both Links. `mkentrymap` keeps each incoming Link; joining (1,1)
    /// with (2,2) is hi=2, lo=1. Drop of the guard postdominates that join
    /// and rewinds to 0, so the body erases (`slot_count` is the extra-pin
    /// max). A Probe that wrote both parallel edges with the last arm
    /// would freeze lo=2, and Emit's depth-1 arm would fail the
    /// frozen-lattice check.
    #[test]
    fn analyze_erases_parallel_switch_int_edges_at_different_restored_depths() {
        let llbc = stack_ops_llbc();
        let abort = json!({"Abort": "UndefinedBehavior"});
        let body = body_of_args(
            1,
            6,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(switch_int(0, &[(0, 2), (1, 3)], 8)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 4, 4)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 5, 5)),
                bb(switch_int(0, &[(0, 6), (1, 6)], 8)),
                bb(drop_local(2, 7)),
                bb(json!("Return")),
                bb(abort),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(plan)) => {
                assert_eq!(
                    plan.slot_count, 2,
                    "joined extra-pin max over restored depths 1 and 2"
                );
            }
            Ok(None) => panic!("expected accepted erase of parallel restored-arm Links"),
            Err(reason) => {
                panic!("expected accepted erase of parallel restored-arm Links, got {reason}")
            }
        }
    }

    /// Same shape, but the scrutinee is assigned between the switches,
    /// so the suffix Get of the extra pin is again in the join band.
    #[test]
    fn analyze_refuses_repeated_switch_after_scrutinee_reassign() {
        let llbc = stack_ops_llbc();
        let abort = json!({"Abort": "UndefinedBehavior"});
        let body = body_of_args(
            1,
            12,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(switch_int(1, &[(0, 2), (1, 3)], 12)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 4, 5)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 5, 4)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 6, 5)),
                bb(call_fun(9, vec![copy_scope(2)], 3, 6)),
                bb_stmts(
                    vec![assign_local(1, json!({"Use": [usize_lit(99), "Yes"]}))],
                    json!({"Goto": {"target": 7}}),
                ),
                bb(switch_int(1, &[(0, 8), (1, 9)], 12)),
                bb_stmts(
                    vec![assign_local(
                        7,
                        json!({"BinaryOp": ["Add", json!({"Read": place(3)}), usize_lit(0)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(7)})], 8, 11),
                ),
                bb_stmts(
                    vec![assign_local(
                        7,
                        json!({"BinaryOp": ["Add", json!({"Read": place(3)}), usize_lit(0)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(7)})], 9, 10),
                ),
                bb_stmts(
                    vec![assign_local(
                        11,
                        json!({"BinaryOp": ["Add", json!({"Read": place(3)}), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(11)})], 10, 11),
                ),
                bb(drop_local(2, 13)),
                bb(abort),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(reason) if reason == "absolute-get-above-join-floor" => {}
            Ok(Some(_)) => panic!("expected absolute-get-above-join-floor, got accepted"),
            Ok(None) => panic!("expected absolute-get-above-join-floor, got no bracket"),
            Err(reason) => panic!("expected absolute-get-above-join-floor, got {reason}"),
        }
    }

    /// `ll_set_nonnull`: one arm binds the shared index local as a
    /// `pin_roots` dest (`relative: false`), the other as a `Len`
    /// (`relative: true`) then `pin_root`. Same `k` is a compatible
    /// rebind; absolute wins and the Get sits below the join floor.
    #[test]
    fn analyze_erases_pin_roots_and_len_bound_to_the_same_index_local() {
        let llbc = stack_ops_llbc();
        let array = json!({"Aggregate": [
            {"Array": [ty(), {"Deduplicated": 1}, null]},
            [{"Move": place(0)}]
        ]});
        let body = body_of(
            6,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(0)},
                    "targets": {"If": [2, 3]}
                }})),
                bb_stmts(
                    vec![assign_local(3, array)],
                    call_fun(8, vec![json!({"Move": place(3)})], 2, 4),
                ),
                bb(call_fun(3, vec![], 2, 7)),
                bb(call_fun(2, vec![copy_local(2)], 4, 5)),
                bb(drop_local(1, 6)),
                bb(json!("Return")),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 5, 4)),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    /// Two arms bind the same index local to different `k`. That is
    /// `special-rebound`: a join Get would read one slot on both arms.
    /// The Get sits after an empty join so both Lens bind in Emit
    /// before the read (`special-rebound`, not a Get refusal).
    #[test]
    fn analyze_refuses_dual_def_with_different_slot_index() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            6,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(0)},
                    "targets": {"If": [2, 3]}
                }})),
                bb(call_fun(3, vec![], 2, 4)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 5, 7)),
                bb(json!({"Goto": {"target": 8}})),
                bb(drop_local(1, 6)),
                bb(json!("Return")),
                bb(call_fun(3, vec![], 2, 4)),
                bb(call_fun(2, vec![copy_local(2)], 4, 5)),
            ],
        );
        match analyze(&body, &llbc) {
            Err(reason) if reason == "special-rebound" => {}
            Ok(Some(_)) => panic!("expected special-rebound, got accepted"),
            Ok(None) => panic!("expected special-rebound, got no bracket"),
            Err(reason) => panic!("expected special-rebound, got {reason}"),
        }
    }

    /// `build_instance`: extra-pin join, then an inner Open/Drop. Probe
    /// first visits the inner Drop at the short-arm depth; the high arm
    /// reaches it later. Joining the rewind entry lets Emit walk it at
    /// the fixpoint with the final Guard specials.
    #[test]
    fn analyze_erases_inner_rewind_after_extra_pin_join() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 5}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 5)),
                bb(call_fun(1, vec![], 3, 6)),
                bb(drop_local(3, 7)),
                bb(drop_local(1, 8)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(plan)) => {
                assert_eq!(plan.slot_count, 2, "max over extra-pin arms");
            }
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    /// Open, pin, `shadow_stack_get(0)` / `shadow_stack_set(0, _)`: a
    /// literal names a caller slot, not this body's slot 0.
    #[test]
    fn analyze_refuses_literal_shadow_stack_index() {
        let llbc = stack_ops_llbc();
        let get_body = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(2, vec![usize_lit(0)], 3, 3)),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        match analyze(&get_body, &llbc) {
            Err(Cow::Borrowed("index-not-static")) => {}
            Ok(Some(_)) => panic!("expected index-not-static on literal Get, got accepted"),
            Ok(None) => panic!("expected index-not-static on literal Get, got no bracket"),
            Err(reason) => panic!("expected index-not-static on literal Get, got {reason}"),
        }
        let set_body = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(
                    11,
                    vec![usize_lit(0), json!({"Read": place(0)})],
                    3,
                    3,
                )),
                bb(drop_local(1, 4)),
                bb(json!("Return")),
            ],
        );
        match analyze(&set_body, &llbc) {
            Err(Cow::Borrowed("index-not-static")) => {}
            Ok(Some(_)) => panic!("expected index-not-static on literal Set, got accepted"),
            Ok(None) => panic!("expected index-not-static on literal Set, got no bracket"),
            Err(reason) => panic!("expected index-not-static on literal Set, got {reason}"),
        }
    }

    /// Extra pin on one arm, then `len - 1` at the join: that relative
    /// index names `hi-1` on the long arm and `lo-1` on the short arm.
    #[test]
    fn analyze_refuses_relative_get_of_len_minus_one_at_disagreeing_join() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            7,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(3, vec![], 4, 7)),
                bb_stmts(
                    vec![assign_local(
                        5,
                        json!({"BinaryOp": ["Sub", json!({"Read": place(4)}), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(5)})], 6, 8),
                ),
                bb(drop_local(1, 9)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(Cow::Borrowed("relative-get-below-join")) => {}
            Ok(Some(_)) => panic!("expected relative-get-below-join, got accepted"),
            Ok(None) => panic!("expected relative-get-below-join, got no bracket"),
            Err(reason) => panic!("expected relative-get-below-join, got {reason}"),
        }
    }

    /// Same join as [`analyze_refuses_relative_get_of_len_minus_one_at_disagreeing_join`],
    /// `reload_top_root` reads `depth-1` as a relative index.
    #[test]
    fn analyze_refuses_reload_top_after_disagreeing_join() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(10, vec![], 4, 7)),
                bb(drop_local(1, 8)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(Cow::Borrowed("relative-get-below-join")) => {}
            Ok(Some(_)) => panic!("expected relative-get-below-join, got accepted"),
            Ok(None) => panic!("expected relative-get-below-join, got no bracket"),
            Err(reason) => panic!("expected relative-get-below-join, got {reason}"),
        }
    }

    /// Len while aligned, then a conditional extra pin, then Get of that
    /// Len: the index was computed before the arms diverged, so its
    /// static `k` equals the runtime value on every path.
    #[test]
    fn analyze_accepts_pre_join_len_get_after_conditional_pin() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            6,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(call_fun(3, vec![], 3, 3)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [4, 5]}
                }})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 4, 6)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(2, vec![json!({"Read": place(3)})], 5, 7)),
                bb(drop_local(1, 8)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        }
    }

    /// Pin after the disagreeing join, then `len - 1`: that slot was
    /// pushed on both arms after the join.
    #[test]
    fn analyze_accepts_len_minus_one_of_pin_after_disagreeing_join() {
        let llbc = stack_ops_llbc();
        let n_locals: u64 = 8;
        let body = body_of(
            n_locals,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 3, 5)),
                bb(json!({"Goto": {"target": 6}})),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 4, 7)),
                bb(call_fun(3, vec![], 5, 8)),
                bb_stmts(
                    vec![assign_local(
                        6,
                        json!({"BinaryOp": ["Sub", json!({"Read": place(5)}), usize_lit(1)]}),
                    )],
                    call_fun(2, vec![json!({"Read": place(6)})], 7, 9),
                ),
                bb(drop_local(1, 10)),
                bb(json!("Return")),
            ],
        );
        let plan = match analyze(&body, &llbc) {
            Ok(Some(plan)) => plan,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert_eq!(plan.slot_count, 3, "obj + extra pin + pin after join");
        let slot_hi = local_place_json(n_locals as usize + 2, &ty());
        let rewrite_get = plan.terms.get(&8).expect("Get of len-1 rewritten");
        assert_eq!(
            rewrite_get.stmts,
            vec![json!({"Assign": [
                place(7),
                {"Use": [{"Read": slot_hi}, "Yes"]}
            ]})],
            "len-1 after a post-join pin copies the pin (slot hi)"
        );
    }

    /// Extra-pin join postdominated only by an inner Open/Close that
    /// rewinds to `hi`, not `<= lo`.
    #[test]
    fn analyze_refuses_inner_rewind_only_after_extra_pin_join() {
        let llbc = stack_ops_llbc();
        let body = body_of(
            4,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(2)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(call_fun(1, vec![], 3, 6)),
                bb(call_fun(4, vec![json!({"Read": place(0)})], 2, 5)),
                bb(call_fun(1, vec![], 3, 6)),
                bb(drop_local(3, 7)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(Cow::Borrowed("depth-disagrees-at-merge")) => {}
            Ok(Some(_)) => panic!("expected depth-disagrees-at-merge, got accepted"),
            Ok(None) => panic!("expected depth-disagrees-at-merge, got no bracket"),
            Err(reason) => panic!("expected depth-disagrees-at-merge, got {reason}"),
        }
    }

    /// Agreeing scalar depth, one arm closed: pin-count keys disagree at
    /// the Get join (`forget_closed_guards` on the drop arm). `open_in`
    /// min would also refuse the leftover-slice Get (`get-above-depth`).
    #[test]
    fn analyze_refuses_incoming_slice_get_after_open_count_join() {
        let llbc = incoming_slice_llbc();
        let body = body_of_args(
            1,
            6,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(5, vec![copy_local(1)], 3, 2)),
                bb(json!({"Switch": {
                    "discr": {"Read": place(0)},
                    "targets": {"If": [3, 4]}
                }})),
                bb(json!({"Goto": {"target": 5}})),
                bb(drop_local(2, 5)),
                bb(call_fun(2, vec![copy_local(3)], 4, 6)),
                bb(drop_local(2, 7)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(Cow::Borrowed("pin-count-disagrees-at-merge")) => {}
            Ok(Some(_)) => panic!("expected pin-count-disagrees-at-merge, got accepted"),
            Ok(None) => panic!("expected pin-count-disagrees-at-merge, got no bracket"),
            Err(reason) => panic!("expected pin-count-disagrees-at-merge, got {reason}"),
        }
    }

    /// `w_module_dict_setitem_str_internal` erases: `DictOperationGuard::new`
    /// is `ReturnsIndex`, so the module-strategy `with_roots!` is not residual
    /// `push_roots`.
    #[test]
    fn w_module_dict_setitem_str_internal_bracket_is_scalar_replaced() {
        let Some(llbc) = crate::test_support::load_ullbc_if_present(
            crate::runtime_names::artifacts::OBJECT_ULLBC,
        ) else {
            return;
        };
        crate::test_support::ensure_link_baseline(llbc);
        let fd = llbc
            .iter_local_fns()
            .find(|fd| {
                fd.item_meta
                    .name_path_str()
                    .ends_with("::w_module_dict_setitem_str_internal")
            })
            .expect("w_module_dict_setitem_str_internal present");
        let body = fd.unstructured().expect("body");
        let erased = match crate::test_support::with_llbc_link_read([llbc], || {
            erase_shadow_stack(fd, &body, llbc)
        }) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected a bracket to erase"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        for block in erased.body() {
            let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
                continue;
            };
            if callee_path(&call, llbc)
                .as_deref()
                .is_some_and(|p| p.rsplit("::").next() == Some("push_roots"))
            {
                panic!("push_roots survived erase of w_module_dict_setitem_str_internal");
            }
        }
    }

    /// The jitted `RDict<i64, *mut PyObject, _>::insert` reaches two root
    /// brackets (`ll_dict_setitem_lookup_done_orig`,
    /// `replace_entries_array`), and the clause-spec copy of each
    /// (`CrateLowering::declare_spec` / `FunctionDesc.cachedgraph`) has none:
    /// the table pins are helpers that publish, reload and set argument
    /// fields (`framework.py` `gct_direct_call`).
    #[test]
    fn instantiated_rdict_int_key_store_brackets_are_scalar_replaced() {
        let llbc = crate::test_support::load_ullbc(crate::runtime_names::artifacts::OBJECT_ULLBC);
        crate::test_support::with_shared_link_write(std::iter::once(llbc), || {
            let skipped = super::super::LoweringSkips::default();
            let tomb = HashSet::new();
            let gc = super::super::harvest_declared_gc_facts(llbc).gc_struct_ids();
            let empty_raw = HashSet::new();
            let state = super::super::CrateLoweringState::new(
                llbc,
                &tomb,
                HashMap::new(),
                skipped,
                &gc,
                &empty_raw,
                None,
                None,
                crate::codewriter::call::StructLayoutTable::default(),
                &[],
            );
            let lowering = super::super::CrateLowering::new(
                llbc,
                crate::HostStaticAddrs::default(),
                &[],
                &state,
            );
            let store = fun_ending(llbc, "::w_dict_store_int_strategy");
            let mut body = store.unstructured().expect("store body");
            for (callee, bracketed) in [
                ("::insert", false),
                ("::setitem", false),
                ("::setitem_with_hash", false),
                ("::ll_dict_setitem_lookup_done", false),
                ("::ll_dict_setitem_lookup_done_orig", true),
                ("::ll_dict_grow", false),
                ("::ll_dict_grow_orig", false),
                ("::replace_entries_array", true),
            ] {
                let fd = first_callee_ending(&body, llbc, callee)
                    .unwrap_or_else(|| panic!("{callee} is called"));
                let template = fd.unstructured().expect("template body");
                assert_eq!(
                    first_callee_ending(&template, llbc, "::push_roots").is_some(),
                    bracketed,
                    "{callee} opens a root bracket"
                );
                let generics = first_call_generics(&body, llbc, fd.def_id).expect("call generics");
                body = declare_clause_spec(&lowering, llbc, fd, &generics)
                    .body
                    .body
                    .clone();
                assert_no_root_bracket_calls(&body, llbc, callee);
            }
        });
    }

    fn fun_ending<'a>(llbc: &'a Llbc, suffix: &str) -> &'a FunDecl {
        llbc.iter_local_fns()
            .find(|fd| fd.item_meta.name_path_str().ends_with(suffix))
            .unwrap_or_else(|| panic!("{suffix} present"))
    }

    fn first_callee_ending<'a>(
        body: &Unstructured,
        llbc: &'a Llbc,
        suffix: &str,
    ) -> Option<&'a FunDecl> {
        for block in body.body() {
            if block.is_cleanup {
                continue;
            }
            let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
                continue;
            };
            if callee_path(call, llbc).is_some_and(|path| path.ends_with(suffix)) {
                return callee_fun_decl(call, llbc);
            }
        }
        None
    }

    fn declare_clause_spec(
        lowering: &super::super::CrateLowering<'_>,
        llbc: &Llbc,
        fd: &FunDecl,
        generics: &Value,
    ) -> super::super::DeclaredSpec {
        let (types, const_generics) = crate::front::clause_spec::concrete_type_args(generics, llbc)
            .expect("concrete type args");
        let trait_refs = crate::front::clause_spec::concrete_trait_refs_or_empty(generics, llbc)
            .expect("concrete trait refs");
        let leaf = crate::front::clause_spec::binding_cache_identity(
            fd,
            llbc,
            crate::front::repr_binding::BindingKey::all_one(),
            Some(generics),
        )
        .0
        .leaf;
        lowering
            .declare_spec(crate::front::clause_spec::SpecRequest {
                fn_id: fd.def_id,
                leaf,
                trait_refs,
                types,
                const_generics,
                bindings: crate::front::repr_binding::BindingKey::all_one(),
            })
            .expect("declare_spec")
    }

    fn first_call_generics(body: &Unstructured, llbc: &Llbc, fun_id: u64) -> Option<Value> {
        for block in body.body() {
            if block.is_cleanup {
                continue;
            }
            let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
                continue;
            };
            if call_fun_decl_id(call) != Some(fun_id) {
                continue;
            }
            let CallFunc::Regular(reg) = &call.func else {
                continue;
            };
            return Some((*reg.generics).clone());
        }
        None
    }

    fn assert_no_root_bracket_calls(body: &Unstructured, llbc: &Llbc, label: &str) {
        const FORBIDDEN: &[&str] = &[
            "push_roots",
            "pin_root",
            "pin_roots",
            "pin_table_and_entries",
            "reload_table_and_entries",
            "publish_table_to_pin",
            "shadow_stack_get",
            "shadow_stack_len",
            "root_scope_close",
            "root_scope_close_word",
        ];
        for block in body.body() {
            let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) else {
                continue;
            };
            let Some(path) = callee_path(call, llbc) else {
                continue;
            };
            let leaf = path.rsplit("::").next().unwrap_or(path.as_str());
            if FORBIDDEN.contains(&leaf) {
                panic!("{label}: {leaf} survived erase ({path})");
            }
            if matches!(classify_call(call, llbc), Some((Leaf::Close, _))) {
                panic!("{label}: scope-close survived erase ({path})");
            }
        }
    }

    fn type_struct(def_id: u64, name: &[&str]) -> Value {
        json!({
            "def_id": def_id,
            "item_meta": mir_json::item_meta(
                span(),
                name.iter().map(|s| json!({"Ident": [s, 0]})).collect::<Vec<_>>(),
                true,
            ),
            "kind": {"Struct": []},
        })
    }

    fn type_opaque(def_id: u64, name: &[&str]) -> Value {
        let mut td = type_struct(def_id, name);
        td["kind"] = json!("Opaque");
        td
    }

    fn type_struct_fields(def_id: u64, name: &[&str], fields: Vec<Value>) -> Value {
        let mut td = type_struct(def_id, name);
        td["kind"] = json!({ "Struct": fields });
        td
    }

    fn field_named(name: &str, ty: Value) -> Value {
        json!({
            "name": name,
            "ty": ty,
            "attr_info": {
                "attributes": [],
                "inline": null,
                "rename": null,
                "public": true
            }
        })
    }

    fn gcref_opaque_adt() -> Value {
        json!({"Adt": {"id": 1, "generics": mir_json::no_generics()}})
    }

    fn gcref_ptr_ty() -> Value {
        json!({ "RawPtr": [gcref_opaque_adt(), "Mut"] })
    }

    fn gcref_wrapper_adt() -> Value {
        json!({"Adt": {"id": 2, "generics": mir_json::no_generics()}})
    }

    fn rooted_items_adt() -> Value {
        json!({"Adt": {"id": 0, "generics": mir_json::no_generics()}})
    }

    fn rooted_items_ref() -> Value {
        json!({"Ref": ["Erased", rooted_items_adt(), "Mut"]})
    }

    fn value_ty() -> Value {
        json!({"Scalar": {"Integer": {"Unsigned": "U64"}}})
    }

    fn unit_ty() -> Value {
        json!({"Tuple": []})
    }

    fn usize_ty() -> Value {
        json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}})
    }

    fn bool_ty() -> Value {
        json!({"Scalar": "Bool"})
    }

    fn usize_const(k: u64) -> Value {
        json!({"Const": [{"Integer": {"Unsigned": ["Usize", k.to_string()]}}, usize_ty()]})
    }

    fn place_ty(i: u64, ty: &Value) -> Value {
        json!({"kind": {"Local": i}, "ty": ty})
    }

    fn local_ty(i: u64, ty: Value) -> Value {
        json!({"index": i, "name": null, "span": span(), "ty": ty})
    }

    fn call_term(fun: u64, args: Vec<Value>, dest: Value, target: u64, on_unwind: u64) -> Value {
        mir_json::call(
            mir_json::fun(&fun, json!({})),
            &args,
            &dest,
            &target,
            &on_unwind,
        )
    }

    fn drop_term(local: u64, ty: &Value, target: u64, on_unwind: u64) -> Value {
        json!({"Drop": {
            "place": place_ty(local, ty),
            "fn_ptr": {"kind": {"Fun": 0}, "generics": {}},
            "target": target,
            "on_unwind": on_unwind
        }})
    }

    fn rooted_items_llbc(unstructured: Value) -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [
                    type_struct(0, &["pyre_object", "gc_roots", "RootedItems"])
                ],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "RootedItems", "new"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "RootedItems", "push"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "RootedItems", "get"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "RootedItems", "take"], json!("Opaque")),
                    opaque_fun(
                        5,
                        &["pyre_object", "eval", "subject"],
                        json!({ "Unstructured": unstructured })
                    ),
                    opaque_fun(6, &["pyre_object", "gc_roots", "RootedItems", "len"], json!("Opaque")),
                    opaque_fun(7, &["pyre_object", "gc_roots", "RootedItems", "is_empty"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    /// [`rooted_items_llbc`] plus `lib::leaves_above_callee` (fn 8), registered
    /// as a callee that leaves slots above its entry.
    fn rooted_items_llbc_with_stack_sensitive_callee(unstructured: Value) -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [
                    type_struct(0, &["pyre_object", "gc_roots", "RootedItems"])
                ],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "RootedItems", "new"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "RootedItems", "push"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "RootedItems", "get"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "RootedItems", "take"], json!("Opaque")),
                    opaque_fun(
                        5,
                        &["pyre_object", "eval", "subject"],
                        json!({ "Unstructured": unstructured })
                    ),
                    opaque_fun(6, &["pyre_object", "gc_roots", "RootedItems", "len"], json!("Opaque")),
                    opaque_fun(7, &["pyre_object", "gc_roots", "RootedItems", "is_empty"], json!("Opaque")),
                    opaque_fun(8, &["lib", "leaves_above_callee"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        let id = stack_fn_identity(&llbc, "leaves_above_callee");
        llbc.register_stack_sensitive_fns([id.clone()]);
        llbc.register_stack_leaves_above_fns([id]);
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    /// `RootedItems::new` → `push(a)` → callee that leaves slots → `drop`.
    /// Erasing the pin would leave the callee indexing a stack this body no
    /// longer pushes (`shadowcolor.py` `_fix_graph_after_inlining`), so the
    /// body refuses.
    #[test]
    fn rooted_items_with_leaves_above_callee_refuses() {
        let items = rooted_items_adt();
        let items_ref = rooted_items_ref();
        let value = value_ty();
        let unit = unit_ty();
        let copy = |i: u64, ty: &Value| json!({"Read": place_ty(i, ty)});
        let mv = |i: u64, ty: &Value| json!({"Move": place_ty(i, ty)});
        let borrow = stmt(json!({
            "Assign": [
                place_ty(2, &items_ref),
                {"Ref": {"place": place_ty(1, &items), "kind": "Mut", "ptr_metadata": null}}
            ]
        }));
        // bb0 new → bb1 push(a) → bb2 leaves_above_callee() → bb3 drop → bb4 return;
        // bb5 unwind.
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, items.clone()),
                    local_ty(2, items_ref.clone()),
                    local_ty(3, value.clone()),
                    local_ty(4, unit.clone())
                ]
            },
            "body": [
                bb_stmts(vec![], call_term(1, vec![], place_ty(1, &items), 1, 5)),
                bb_stmts(
                    vec![borrow],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(3, &value)],
                        place_ty(4, &unit),
                        2,
                        5
                    )
                ),
                bb_stmts(vec![], call_term(8, vec![], place_ty(4, &unit), 3, 5)),
                bb_stmts(vec![], drop_term(1, &items, 4, 5)),
                bb_stmts(vec![], json!("Return")),
                bb_stmts(vec![], json!("UnwindResume"))
            ]
        });
        let llbc = rooted_items_llbc_with_stack_sensitive_callee(unstructured);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Err(reason) => assert_eq!(reason.as_ref(), "calls-stack-sensitive-fn"),
            Ok(Some(_)) => {
                panic!("RootedItems pins must not erase around a stack-sensitive callee")
            }
            Ok(None) => panic!("body has a RootedItems bracket"),
        }
    }

    fn assign_copies_local(body: &Unstructured, dest: u64, src: u64) -> bool {
        body.body().iter().any(|bb| {
            bb.statements.iter().any(|st| {
                let assign = &st.kind_value()["Assign"];
                assign[0]["kind"].get("Local") == Some(&json!(dest))
                    && assign[1]["Use"][0]
                        .get("Read")
                        .and_then(|p| p["kind"].get("Local"))
                        == Some(&json!(src))
            })
        })
    }

    fn array_ty(elem: &Value, n: u64) -> Value {
        json!({
            "Array": [
                elem,
                [
                    {"Integer": {"Unsigned": ["Usize", n.to_string()]}},
                    {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
                ],
                null
            ]
        })
    }

    fn assign_array_of_locals(body: &Unstructured, dest: u64, srcs: &[u64]) -> bool {
        body.body().iter().any(|bb| {
            bb.statements.iter().any(|st| {
                let assign = &st.kind_value()["Assign"];
                if assign[0]["kind"].get("Local") != Some(&json!(dest)) {
                    return false;
                }
                let Some(ops) = assign[1].get("Aggregate").and_then(|a| a.get(1)) else {
                    return false;
                };
                let Some(ops) = ops.as_array() else {
                    return false;
                };
                if ops.len() != srcs.len() {
                    return false;
                }
                ops.iter().zip(srcs.iter()).all(|(op, src)| {
                    op.get("Read").and_then(|p| p["kind"].get("Local")) == Some(&json!(src))
                })
            })
        })
    }

    fn assign_uses_const_lit(body: &Unstructured, dest: u64, lit: &Value) -> bool {
        body.body().iter().any(|bb| {
            bb.statements.iter().any(|st| {
                let assign = &st.kind_value()["Assign"];
                assign[0]["kind"].get("Local") == Some(&json!(dest))
                    && assign[1]["Use"][0].get("Const").and_then(|c| c.get(0)) == Some(lit)
            })
        })
    }

    fn rooted_items_call_paths(body: &Unstructured, llbc: &Llbc) -> Vec<String> {
        body.body()
            .iter()
            .filter_map(|bb| match bb.term_ref(llbc) {
                Ok(TermKind::Call { call, .. }) => {
                    super::callee_path(&call, llbc).filter(|path| path.contains("RootedItems"))
                }
                _ => None,
            })
            .collect()
    }

    /// `RootedItems::new` → `push(a)` → `push(b)` → `get(0)` / `get(_t)`
    /// (`_t = const 1`) → `drop`. The rewrite removes every `RootedItems::*`
    /// call and both gets read the pinned values.
    #[test]
    fn rooted_items_bracket_erases() {
        let items = rooted_items_adt();
        let items_ref = rooted_items_ref();
        let value = value_ty();
        let unit = unit_ty();
        let usize = usize_ty();
        let copy = |i: u64, ty: &Value| json!({"Read": place_ty(i, ty)});
        let mv = |i: u64, ty: &Value| json!({"Move": place_ty(i, ty)});
        let borrow = stmt(json!({
            "Assign": [
                place_ty(2, &items_ref),
                {"Ref": {"place": place_ty(1, &items), "kind": "Mut", "ptr_metadata": null}}
            ]
        }));
        let t_const = stmt(json!({
            "Assign": [place_ty(7, &usize), {"Use": [usize_const(1), "Yes"]}]
        }));
        // bb0 new → bb1 push(a) → bb2 push(b) → bb3 get(0)
        // → bb4 _t = 1; get(_t) → bb5 drop → bb6 return; bb7 unwind.
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, items.clone()),
                    local_ty(2, items_ref.clone()),
                    local_ty(3, value.clone()),
                    local_ty(4, value.clone()),
                    local_ty(5, value.clone()),
                    local_ty(6, value.clone()),
                    local_ty(7, usize.clone()),
                    local_ty(8, unit.clone())
                ]
            },
            "body": [
                bb_stmts(vec![], call_term(1, vec![], place_ty(1, &items), 1, 7)),
                bb_stmts(
                    vec![borrow],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(3, &value)],
                        place_ty(8, &unit),
                        2,
                        7
                    )
                ),
                bb_stmts(
                    vec![],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(4, &value)],
                        place_ty(8, &unit),
                        3,
                        7
                    )
                ),
                bb_stmts(
                    vec![],
                    call_term(
                        3,
                        vec![copy(2, &items_ref), usize_const(0)],
                        place_ty(5, &value),
                        4,
                        7
                    )
                ),
                bb_stmts(
                    vec![t_const],
                    call_term(
                        3,
                        vec![copy(2, &items_ref), copy(7, &usize)],
                        place_ty(6, &value),
                        5,
                        7
                    )
                ),
                bb_stmts(vec![], drop_term(1, &items, 6, 7)),
                bb_stmts(vec![], json!("Return")),
                bb_stmts(vec![], json!("UnwindResume"))
            ]
        });
        let llbc = rooted_items_llbc(unstructured);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert!(
            rooted_items_call_paths(&erased, &llbc).is_empty(),
            "erased body still calls RootedItems::*: {:?}",
            rooted_items_call_paths(&erased, &llbc)
        );
        // 9 original locals; slot 0 is local 9 (from `a`), slot 1 is local 10.
        assert!(
            assign_copies_local(&erased, 9, 3),
            "push(a) should write slot 0 from a"
        );
        assert!(
            assign_copies_local(&erased, 10, 4),
            "push(b) should write slot 1 from b"
        );
        assert!(
            assign_copies_local(&erased, 5, 9),
            "get(0) should read the value pinned at slot 0"
        );
        assert!(
            assign_copies_local(&erased, 6, 10),
            "get(_t) with _t = const 1 should read the value pinned at slot 1"
        );
    }

    /// `RootedItems::new` → `push(a)` → `len` → `get(0)` → `drop`.
    /// `len` is `rlist.py` `ll_length`: dest is the pin count, not a deleted call.
    #[test]
    fn rooted_items_len_assigns_pin_count() {
        let items = rooted_items_adt();
        let items_ref = rooted_items_ref();
        let value = value_ty();
        let unit = unit_ty();
        let usize = usize_ty();
        let copy = |i: u64, ty: &Value| json!({"Read": place_ty(i, ty)});
        let mv = |i: u64, ty: &Value| json!({"Move": place_ty(i, ty)});
        let borrow = stmt(json!({
            "Assign": [
                place_ty(2, &items_ref),
                {"Ref": {"place": place_ty(1, &items), "kind": "Mut", "ptr_metadata": null}}
            ]
        }));
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, items.clone()),
                    local_ty(2, items_ref.clone()),
                    local_ty(3, value.clone()),
                    local_ty(4, usize.clone()),
                    local_ty(5, value.clone()),
                    local_ty(6, unit.clone())
                ]
            },
            "body": [
                bb_stmts(vec![], call_term(1, vec![], place_ty(1, &items), 1, 6)),
                bb_stmts(
                    vec![borrow],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(3, &value)],
                        place_ty(6, &unit),
                        2,
                        6
                    )
                ),
                bb_stmts(
                    vec![],
                    call_term(6, vec![copy(2, &items_ref)], place_ty(4, &usize), 3, 6)
                ),
                bb_stmts(
                    vec![],
                    call_term(
                        3,
                        vec![copy(2, &items_ref), usize_const(0)],
                        place_ty(5, &value),
                        4,
                        6
                    )
                ),
                bb_stmts(vec![], drop_term(1, &items, 5, 6)),
                bb_stmts(vec![], json!("Return")),
                bb_stmts(vec![], json!("UnwindResume"))
            ]
        });
        let llbc = rooted_items_llbc(unstructured);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert!(
            rooted_items_call_paths(&erased, &llbc).is_empty(),
            "erased body still calls RootedItems::*: {:?}",
            rooted_items_call_paths(&erased, &llbc)
        );
        assert!(
            assign_uses_const_lit(
                &erased,
                4,
                &json!({ "Integer": { "Unsigned": ["Usize", "1"] } })
            ),
            "len dest should be the pin count 1"
        );
        assert!(
            assign_copies_local(&erased, 7, 3),
            "push(a) should write slot 0 from a"
        );
        assert!(
            assign_copies_local(&erased, 5, 7),
            "get(0) should read the value pinned at slot 0"
        );
    }

    /// `RootedItems::new` → `is_empty` → branch → `drop`.
    /// Empty set: dest is `true` (`count == 0`), and the If still branches on it.
    #[test]
    fn rooted_items_is_empty_assigns_zero_count() {
        let items = rooted_items_adt();
        let items_ref = rooted_items_ref();
        let unit = unit_ty();
        let flag_ty = bool_ty();
        let copy = |i: u64, ty: &Value| json!({"Read": place_ty(i, ty)});
        let borrow = stmt(json!({
            "Assign": [
                place_ty(2, &items_ref),
                {"Ref": {"place": place_ty(1, &items), "kind": "Mut", "ptr_metadata": null}}
            ]
        }));
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, items.clone()),
                    local_ty(2, items_ref.clone()),
                    local_ty(3, flag_ty.clone())
                ]
            },
            "body": [
                bb_stmts(vec![], call_term(1, vec![], place_ty(1, &items), 1, 7)),
                bb_stmts(
                    vec![borrow],
                    call_term(7, vec![copy(2, &items_ref)], place_ty(3, &flag_ty), 2, 7)
                ),
                bb_stmts(
                    vec![],
                    json!({"Switch": {
                        "discr": {"Read": place_ty(3, &flag_ty)},
                        "targets": {"If": [3, 4]}
                    }})
                ),
                bb_stmts(vec![], json!({"Goto": {"target": 5}})),
                bb_stmts(vec![], json!({"Goto": {"target": 5}})),
                bb_stmts(vec![], drop_term(1, &items, 6, 7)),
                bb_stmts(vec![], json!("Return")),
                bb_stmts(vec![], json!("UnwindResume"))
            ]
        });
        let llbc = rooted_items_llbc(unstructured);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert!(
            rooted_items_call_paths(&erased, &llbc).is_empty(),
            "erased body still calls RootedItems::*: {:?}",
            rooted_items_call_paths(&erased, &llbc)
        );
        assert!(
            assign_uses_const_lit(&erased, 3, &json!({ "Bool": true })),
            "is_empty dest should be true when the pin count is 0"
        );
        let switches_on_flag = erased.body().iter().any(|bb| {
            let kind = bb.terminator.kind_value();
            kind.get("Switch")
                .and_then(|s| s.get("discr"))
                .and_then(|d| d.get("Read"))
                .and_then(|p| p["kind"].get("Local"))
                == Some(&json!(3))
        });
        assert!(
            switches_on_flag,
            "zero-count is_empty should still feed the If"
        );
    }

    /// `_t = 0; _t = 1; get(_t)` is not a single-definition constant:
    /// keep the bracket rather than rewrite `get(1)`.
    #[test]
    fn rooted_items_get_follows_reassigned_const() {
        let items = rooted_items_adt();
        let items_ref = rooted_items_ref();
        let value = value_ty();
        let unit = unit_ty();
        let usize = usize_ty();
        let copy = |i: u64, ty: &Value| json!({"Read": place_ty(i, ty)});
        let mv = |i: u64, ty: &Value| json!({"Move": place_ty(i, ty)});
        let borrow = stmt(json!({
            "Assign": [
                place_ty(2, &items_ref),
                {"Ref": {"place": place_ty(1, &items), "kind": "Mut", "ptr_metadata": null}}
            ]
        }));
        let t_zero = stmt(json!({
            "Assign": [place_ty(7, &usize), {"Use": [usize_const(0), "Yes"]}]
        }));
        let t_one = stmt(json!({
            "Assign": [place_ty(7, &usize), {"Use": [usize_const(1), "Yes"]}]
        }));
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, items.clone()),
                    local_ty(2, items_ref.clone()),
                    local_ty(3, value.clone()),
                    local_ty(4, value.clone()),
                    local_ty(5, value.clone()),
                    local_ty(6, unit.clone()),
                    local_ty(7, usize.clone())
                ]
            },
            "body": [
                bb_stmts(vec![], call_term(1, vec![], place_ty(1, &items), 1, 6)),
                bb_stmts(
                    vec![borrow],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(3, &value)],
                        place_ty(6, &unit),
                        2,
                        6
                    )
                ),
                bb_stmts(
                    vec![],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(4, &value)],
                        place_ty(6, &unit),
                        3,
                        6
                    )
                ),
                bb_stmts(
                    vec![t_zero, t_one],
                    call_term(
                        3,
                        vec![copy(2, &items_ref), copy(7, &usize)],
                        place_ty(5, &value),
                        4,
                        6
                    )
                ),
                bb_stmts(vec![], drop_term(1, &items, 5, 6)),
                bb_stmts(vec![], json!("Return")),
                bb_stmts(vec![], json!("UnwindResume"))
            ]
        });
        let llbc = rooted_items_llbc(unstructured);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Err(reason) if reason == "index-not-static" => {}
            Ok(Some(_)) => panic!("reassigned const index should refuse the rewrite, not erase"),
            Ok(None) => {
                panic!("reassigned const index should refuse the rewrite, not skip as no bracket")
            }
            Err(reason) => panic!("expected index-not-static, got {reason}"),
        }
    }

    /// `_t = const 0` then `_t = copy(dynamic)` then `get(_t)` is not a
    /// static index: keep the bracket rather than rewrite `get(0)`.
    #[test]
    fn rooted_items_get_after_dynamic_index_keeps_the_bracket() {
        let items = rooted_items_adt();
        let items_ref = rooted_items_ref();
        let value = value_ty();
        let unit = unit_ty();
        let usize = usize_ty();
        let copy = |i: u64, ty: &Value| json!({"Read": place_ty(i, ty)});
        let mv = |i: u64, ty: &Value| json!({"Move": place_ty(i, ty)});
        let borrow = stmt(json!({
            "Assign": [
                place_ty(2, &items_ref),
                {"Ref": {"place": place_ty(1, &items), "kind": "Mut", "ptr_metadata": null}}
            ]
        }));
        let t_const = stmt(json!({
            "Assign": [place_ty(7, &usize), {"Use": [usize_const(0), "Yes"]}]
        }));
        let t_dyn = stmt(json!({
            "Assign": [place_ty(7, &usize), {"Use": [copy(8, &usize), "Yes"]}]
        }));
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, items.clone()),
                    local_ty(2, items_ref.clone()),
                    local_ty(3, value.clone()),
                    local_ty(4, value.clone()),
                    local_ty(5, value.clone()),
                    local_ty(6, unit.clone()),
                    local_ty(7, usize.clone()),
                    local_ty(8, usize.clone())
                ]
            },
            "body": [
                bb_stmts(vec![], call_term(1, vec![], place_ty(1, &items), 1, 6)),
                bb_stmts(
                    vec![borrow],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(3, &value)],
                        place_ty(6, &unit),
                        2,
                        6
                    )
                ),
                bb_stmts(
                    vec![],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(4, &value)],
                        place_ty(6, &unit),
                        3,
                        6
                    )
                ),
                bb_stmts(
                    vec![t_const, t_dyn],
                    call_term(
                        3,
                        vec![copy(2, &items_ref), copy(7, &usize)],
                        place_ty(5, &value),
                        4,
                        6
                    )
                ),
                bb_stmts(vec![], drop_term(1, &items, 5, 6)),
                bb_stmts(vec![], json!("Return")),
                bb_stmts(vec![], json!("UnwindResume"))
            ]
        });
        let llbc = rooted_items_llbc(unstructured);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Err(reason) if reason == "index-not-static" => {}
            Ok(Some(_)) => panic!("dynamic index should refuse the rewrite, not erase"),
            Ok(None) => panic!("dynamic index should refuse the rewrite, not skip as no bracket"),
            Err(reason) => panic!("expected index-not-static, got {reason}"),
        }
    }

    /// `RootedItems::take` of an exact pin count is `ll_newlist` of the
    /// slot locals: new → push(a) → take → drop erases the bracket.
    #[test]
    fn rooted_items_take_erases_to_slot_array() {
        let items = rooted_items_adt();
        let items_ref = rooted_items_ref();
        let value = value_ty();
        let unit = unit_ty();
        let taken = array_ty(&value, 1);
        let copy = |i: u64, ty: &Value| json!({"Read": place_ty(i, ty)});
        let mv = |i: u64, ty: &Value| json!({"Move": place_ty(i, ty)});
        let borrow = stmt(json!({
            "Assign": [
                place_ty(2, &items_ref),
                {"Ref": {"place": place_ty(1, &items), "kind": "Mut", "ptr_metadata": null}}
            ]
        }));
        let unstructured = json!({
            "span": span(),
            "locals": {
                "arg_count": 0,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, items.clone()),
                    local_ty(2, items_ref.clone()),
                    local_ty(3, value.clone()),
                    local_ty(4, unit.clone()),
                    local_ty(5, taken.clone())
                ]
            },
            "body": [
                bb_stmts(vec![], call_term(1, vec![], place_ty(1, &items), 1, 5)),
                bb_stmts(
                    vec![borrow],
                    call_term(
                        2,
                        vec![copy(2, &items_ref), mv(3, &value)],
                        place_ty(4, &unit),
                        2,
                        5
                    )
                ),
                bb_stmts(
                    vec![],
                    call_term(
                        4,
                        vec![copy(2, &items_ref)],
                        place_ty(5, &taken),
                        3,
                        5
                    )
                ),
                bb_stmts(vec![], drop_term(1, &items, 4, 5)),
                bb_stmts(vec![], json!("Return")),
                bb_stmts(vec![], json!("UnwindResume"))
            ]
        });
        let llbc = rooted_items_llbc(unstructured);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected accepted erase, got {reason}"),
        };
        assert!(
            rooted_items_call_paths(&erased, &llbc).is_empty(),
            "erased body still calls RootedItems::*: {:?}",
            rooted_items_call_paths(&erased, &llbc)
        );
        // 6 original locals; slot 0 is local 6 (from `a`).
        assert!(
            assign_copies_local(&erased, 6, 3),
            "push(a) should write slot 0 from a"
        );
        assert!(
            assign_array_of_locals(&erased, 5, &[6]),
            "take should assign dest from the pinned slot locals"
        );
    }

    /// A callee that opens a nested `RootScope` and returns it in the dest,
    /// then ParamSlots methods of that dest. The leftover is the dest the
    /// caller drops, not this body's slots.
    fn owned_scope_llbc() -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_len"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "pin_root"], json!("Opaque")),
                    opaque_fun(5, &["other", "owned_scope_ctor"], json!("Opaque")),
                    opaque_fun(6, &["other", "owned_scope_get"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.fn_by_id(5)
            .expect("owned_scope_ctor")
            .returns_owned_scope
            .store(true, Ordering::Relaxed);
        let id = |suffix: &str| stack_fn_identity(&llbc, suffix);
        llbc.register_stack_sensitive_fns([id("owned_scope_ctor"), id("owned_scope_get")]);
        llbc.register_stack_returns_index_fns([id("owned_scope_ctor")]);
        llbc.register_stack_param_slots_fns([(id("owned_scope_get"), vec![0])]);
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn returned_owned_scope_body() -> Unstructured {
        body_of(
            5,
            vec![
                bb(call_fun(1, vec![], 1, 1)),
                bb(call_fun(4, vec![copy(0)], 2, 2)),
                bb(call_fun(5, vec![], 3, 3)),
                bb_stmts(
                    vec![assign_local(
                        4,
                        json!({"Ref": {
                            "place": place(3),
                            "kind": "Shared",
                            "ptr_metadata": null
                        }}),
                    )],
                    call_fun(6, vec![copy(4)], 2, 4),
                ),
                bb(drop_local(3, 5)),
                bb(drop_local(1, 6)),
                bb(json!("Return")),
            ],
        )
    }

    #[test]
    fn analyze_accepts_returned_owned_scope_inside_open() {
        let llbc = owned_scope_llbc();
        match analyze(&returned_owned_scope_body(), &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!(
                "expected erasure of Open/Pin/owned-scope dest/ParamSlots/Close, got {reason}"
            ),
        }
    }

    #[test]
    fn analyze_refuses_returns_index_that_is_not_an_owned_scope() {
        let llbc = owned_scope_llbc();
        llbc.fn_by_id(5)
            .expect("owned_scope_ctor")
            .returns_owned_scope
            .store(false, Ordering::Relaxed);
        match analyze(&returned_owned_scope_body(), &llbc) {
            Err(reason) if reason == "calls-stack-sensitive-fn" => {}
            Ok(Some(_)) => panic!("expected calls-stack-sensitive-fn, got accepted"),
            Ok(None) => panic!("expected calls-stack-sensitive-fn, got no bracket"),
            Err(reason) => panic!("expected calls-stack-sensitive-fn, got {reason}"),
        }
    }

    fn slice_ops_llbc() -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    opaque_fun(3, &["pyre_object", "gc_roots", "shadow_stack_get"], json!("Opaque")),
                    opaque_fun(4, &["pyre_object", "gc_roots", "shadow_stack_set"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn slice_index_get_body(reassign_index: bool) -> Unstructured {
        let copy = copy_local;
        let mut stmts = vec![
            assign_local(4, json!({"Use": [usize_lit(0), "Yes"]})),
            assign_local(5, json!({"BinaryOp": ["Add", copy(3), copy(4)]})),
        ];
        if reassign_index {
            stmts.push(assign_local(4, json!({"Use": [usize_lit(1), "Yes"]})));
        }
        body_of_args(
            1,
            7,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(2, vec![copy(1)], 3, 2)),
                bb_stmts(stmts, call_fun(3, vec![copy(5)], 6, 3)),
                bb(drop_local(2, 4)),
                bb(json!("Return")),
            ],
        )
    }

    /// Leftover dest-Const-0 snapshots `base + i` at the add. A later
    /// store to `i` does not change the Get operand.
    #[test]
    fn analyze_erases_slice_index_when_index_local_is_reassigned() {
        let llbc = slice_ops_llbc();
        match analyze(&slice_index_get_body(true), &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => {
                panic!("expected accepted erase of reassigned leftover index, got no bracket")
            }
            Err(reason) => {
                panic!("expected accepted erase of reassigned leftover index, got {reason}")
            }
        }
        match analyze(&slice_index_get_body(false), &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => {
                panic!("expected accepted erase of assigned leftover index, got no bracket")
            }
            Err(reason) => {
                panic!("expected accepted erase of assigned leftover index, got {reason}")
            }
        }
    }

    /// Returning the `pin_roots` dest (a `SliceBase`) strips its
    /// assignment and leaves local 0 unbound, the same hole as
    /// `pin_self`'s `len - 1`.
    #[test]
    fn erase_refuses_returning_a_slice_derived_index() {
        let llbc = slice_ops_llbc();
        let copy = copy_local;
        let body = body_of_args(
            1,
            2,
            vec![bb(call_fun(2, vec![copy(1)], 0, 1)), bb(json!("Return"))],
        );
        match analyze(&body, &llbc) {
            Err(Cow::Borrowed("returns-slot-index")) => {}
            Ok(Some(_)) => panic!("expected returns-slot-index, got accepted"),
            Ok(None) => panic!("expected returns-slot-index, got no bracket"),
            Err(reason) => panic!("expected returns-slot-index, got {reason}"),
        }
        let walk = stack_walk(&body, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.returns_index,
            "a helper that returns a SliceBase dest is returns_index: {:?}",
            walk.effect()
        );
    }

    fn slice_set_body(mention_source: bool) -> Unstructured {
        let copy = copy_local;
        let set = call_fun(4, vec![copy(3), copy(5)], 6, 3);
        let stmts = if mention_source {
            vec![assign_local(4, json!({"Use": [copy(1), "Yes"]}))]
        } else {
            vec![]
        };
        body_of_args(
            1,
            7,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(2, vec![copy(1)], 3, 2)),
                bb_stmts(stmts, set),
                bb(drop_local(2, 4)),
                bb(json!("Return")),
            ],
        )
    }

    /// An unmirrored `shadow_stack_set` through a slice alias is
    /// `slice[k] = v` of the caller's array and is refused.
    #[test]
    fn erase_refuses_unmirrored_set_through_slice() {
        let llbc = slice_ops_llbc();
        match analyze(&slice_set_body(true), &llbc) {
            Err(Cow::Borrowed("set-slice-unmirrored")) => {}
            Ok(Some(_)) => panic!("expected set-slice-unmirrored, got accepted"),
            Ok(None) => panic!("expected set-slice-unmirrored, got no bracket"),
            Err(reason) => panic!("expected set-slice-unmirrored, got {reason}"),
        }
        match analyze(&slice_set_body(false), &llbc) {
            Err(Cow::Borrowed("set-slice-unmirrored")) => {}
            Ok(Some(_)) => panic!("expected set-slice-unmirrored, got accepted"),
            Ok(None) => panic!("expected set-slice-unmirrored, got no bracket"),
            Err(reason) => panic!("expected set-slice-unmirrored, got {reason}"),
        }
        match analyze(&slice_index_get_body(false), &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase of incoming-slice Get, got no bracket"),
            Err(reason) => panic!("expected accepted erase of incoming-slice Get, got {reason}"),
        }
    }

    fn deref_place(local: u64) -> Value {
        json!({"kind": {"Projection": [place(local), "Deref"]}, "ty": ty()})
    }

    fn index_place(slice: u64, offset: Value) -> Value {
        json!({
            "kind": {
                "Projection": [
                    deref_place(slice),
                    {"Index": {"offset": offset, "from_end": false}}
                ]
            },
            "ty": ty()
        })
    }

    fn assign_place(dest: Value, rvalue: Value) -> Value {
        json!({
            "kind": {"Assign": [dest, rvalue]},
            "comments_before": [],
            "span": span()
        })
    }

    fn pair_field(local: u64, field: u64) -> Value {
        json!({"kind": {"Projection": [place(local), {"Field": [null, field]}]}, "ty": ty()})
    }

    /// `shadow_stack_set(base + i, v)` paired with `slice[i] = v` of the
    /// same value: rustc's Call / BoundsCheck / Index-store split, with
    /// fresh copies of the value and index on each side. A later mention
    /// of the incoming slice is then a no-op against the roots.
    #[test]
    fn erase_accepts_mirrored_set_through_slice_when_source_is_mentioned() {
        let llbc = slice_ops_llbc();
        let copy = copy_local;
        let ptr_meta =
            |local: u64| json!({"kind": {"Projection": [place(local), "PtrMetadata"]}, "ty": ty()});
        let body = body_of_args(
            1,
            16,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(2, vec![copy(1)], 3, 2)),
                bb_stmts(
                    vec![
                        assign_local(4, json!({"Use": [usize_lit(0), "Yes"]})),
                        assign_local(6, json!({"BinaryOp": ["AddChecked", copy(3), copy(4)]})),
                    ],
                    json!({"Goto": {"target": 3}}),
                ),
                bb_stmts(
                    vec![
                        assign_local(7, json!({"Use": [{"Move": pair_field(6, 0)}, "Yes"]})),
                        assign_local(8, json!({"Use": [copy(5), "Yes"]})),
                    ],
                    call_fun(4, vec![copy(7), copy(8)], 15, 4),
                ),
                bb_stmts(
                    vec![
                        assign_local(9, json!({"Use": [copy(5), "Yes"]})),
                        assign_local(10, json!({"Use": [copy(4), "Yes"]})),
                        assign_local(
                            11,
                            json!({"RawPtr": {
                                "place": deref_place(1),
                                "kind": "Shared",
                                "ptr_metadata": {"Read": ptr_meta(1)}
                            }}),
                        ),
                        assign_local(12, json!({"Use": [{"Read": ptr_meta(11)}, "Yes"]})),
                        assign_local(13, json!({"BinaryOp": ["Lt", copy(10), copy(12)]})),
                    ],
                    json!({"Assert": {
                        "assert": {
                            "cond": {"Read": place(13)},
                            "expected": true,
                            "check_kind": {"BoundsCheck": {
                                "len": {"Read": place(12)},
                                "index": {"Read": place(10)}
                            }}
                        },
                        "target": 5,
                        "on_unwind": 99
                    }}),
                ),
                bb_stmts(
                    vec![
                        assign_place(
                            index_place(1, copy(10)),
                            json!({"Use": [{"Move": place(9)}, "Yes"]}),
                        ),
                        assign_local(14, json!({"Use": [copy(1), "Yes"]})),
                    ],
                    json!({"Goto": {"target": 6}}),
                ),
                bb(drop_local(2, 7)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase of mirrored Set, got no bracket"),
            Err(reason) => panic!("expected accepted erase of mirrored Set, got {reason}"),
        }

        let const_mirror = body_of_args(
            1,
            8,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(2, vec![copy(1)], 3, 2)),
                bb(call_fun(4, vec![copy(3), copy(5)], 6, 3)),
                bb_stmts(
                    vec![
                        assign_place(
                            index_place(1, usize_lit(0)),
                            json!({"Use": [copy(5), "Yes"]}),
                        ),
                        assign_local(4, json!({"Use": [copy(1), "Yes"]})),
                    ],
                    json!({"Goto": {"target": 4}}),
                ),
                bb(drop_local(2, 5)),
                bb(json!("Return")),
            ],
        );
        match analyze(&const_mirror, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => {
                panic!("expected accepted erase of const-offset mirrored Set, got no bracket")
            }
            Err(reason) => {
                panic!("expected accepted erase of const-offset mirrored Set, got {reason}")
            }
        }
    }

    /// A `Stop` in the Set block (an intervening `slice[0] = w`) must not
    /// accept an earlier `slice[0] = v` in the unique linear predecessor
    /// as the mirror of `shadow_stack_set(base, v)`.
    #[test]
    fn erase_refuses_predecessor_mirror_after_intervening_slice_store() {
        let llbc = slice_ops_llbc();
        let copy = copy_local;
        let body = body_of_args(
            1,
            8,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(2, vec![copy(1)], 3, 2)),
                bb_stmts(
                    vec![assign_place(
                        index_place(1, usize_lit(0)),
                        json!({"Use": [copy(5), "Yes"]}),
                    )],
                    json!({"Goto": {"target": 3}}),
                ),
                bb_stmts(
                    vec![assign_place(
                        index_place(1, usize_lit(0)),
                        json!({"Use": [copy(6), "Yes"]}),
                    )],
                    call_fun(4, vec![copy(3), copy(5)], 7, 4),
                ),
                bb(drop_local(2, 5)),
                bb(json!("Return")),
            ],
        );
        match analyze(&body, &llbc) {
            Err(Cow::Borrowed("set-slice-unmirrored")) => {}
            Ok(Some(_)) => panic!("expected set-slice-unmirrored, got accepted"),
            Ok(None) => panic!("expected set-slice-unmirrored, got no bracket"),
            Err(reason) => panic!("expected set-slice-unmirrored, got {reason}"),
        }
    }

    /// `expand_one_pop_roots` restores only writes that ran after
    /// `push_roots` published the slice. An earlier store already belongs to
    /// both the live slice and the later shadow-stack snapshot.
    #[test]
    fn erase_copy_range_ignores_stores_before_slice_publish() {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": [
                    null,
                    opaque_fun(1, &["pyre_object", "gc_roots", "push_roots"], json!("Opaque")),
                    opaque_fun(2, &["pyre_object", "gc_roots", "pin_roots"], json!("Opaque")),
                    null,
                    null,
                    opaque_fun(5, &["pyre_object", "gc_roots", "shadow_stack_copy_range"], json!("Opaque"))
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        let copy = copy_local;
        let before_publish = body_of_args(
            1,
            8,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb_stmts(
                    vec![assign_place(
                        index_place(1, usize_lit(0)),
                        json!({"Use": [copy(5), "Yes"]}),
                    )],
                    call_fun(2, vec![copy(1)], 3, 2),
                ),
                bb(call_fun(5, vec![copy(3), copy(1)], 7, 3)),
                bb(drop_local(2, 4)),
                bb(json!("Return")),
            ],
        );
        match analyze(&before_publish, &llbc) {
            Ok(Some(_)) => {}
            Ok(None) => panic!("expected accepted erase, got no bracket"),
            Err(reason) => panic!("expected pre-publish store to be accepted, got {reason}"),
        }

        let after_publish = body_of_args(
            1,
            8,
            vec![
                bb(call_fun(1, vec![], 2, 1)),
                bb(call_fun(2, vec![copy(1)], 3, 2)),
                bb_stmts(
                    vec![assign_place(
                        index_place(1, usize_lit(0)),
                        json!({"Use": [copy(5), "Yes"]}),
                    )],
                    call_fun(5, vec![copy(3), copy(1)], 7, 3),
                ),
                bb(drop_local(2, 4)),
                bb(json!("Return")),
            ],
        );
        match analyze(&after_publish, &llbc) {
            Err(reason) if reason == "copy-range-after-unmirrored-store" => {}
            Ok(Some(_)) => panic!("expected post-publish store refusal, got accepted"),
            Ok(None) => panic!("expected post-publish store refusal, got no bracket"),
            Err(reason) => panic!("expected post-publish store refusal, got {reason}"),
        }
    }

    fn guard_adt() -> Value {
        json!({"Adt": {"id": 0, "generics": mir_json::no_generics()}})
    }

    fn guard_ref() -> Value {
        json!({"Ref": ["Erased", guard_adt(), "Mut"]})
    }

    fn raw_stack_paths(body: &Unstructured, llbc: &Llbc) -> Vec<String> {
        body.body()
            .iter()
            .filter_map(|bb| match bb.term_ref(llbc) {
                Ok(TermKind::Call { call, .. }) => callee_path(call, llbc).filter(|path| {
                    path.contains("shadow_stack::push")
                        || path.contains("shadow_stack::get")
                        || path.contains("shadow_stack::pop_to")
                }),
                _ => None,
            })
            .collect()
    }

    fn raw_owned_guard_llbc(ctor: Value, drop: Value) -> Llbc {
        let adt = guard_adt();
        let unit = unit_ty();
        let us = usize_ty();
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [
                    type_struct_fields(
                        0,
                        &["m", "Guard"],
                        vec![
                            field_named("home", us.clone()),
                            field_named("prev_root", us.clone())
                        ]
                    ),
                    type_opaque(1, &["majit_gc", "header", "GCREFOpaque"]),
                    type_struct_fields(
                        2,
                        &["majit_ir", "GcRef"],
                        vec![json!({
                            "name": "_0",
                            "is_positional": true,
                            "ty": us
                        })]
                    )
                ],
                "fun_decls": [
                    null,
                    opaque_fun(1, &["majit_gc", "shadow_stack", "push"], json!("Opaque")),
                    opaque_fun(2, &["majit_gc", "shadow_stack", "get"], json!("Opaque")),
                    opaque_fun(3, &["majit_gc", "shadow_stack", "pop_to"], json!("Opaque")),
                    opaque_fun_sig(
                        4,
                        &["m", "ctor"],
                        vec![usize_ty(), gcref_ptr_ty()],
                        adt.clone(),
                        json!({ "Unstructured": ctor })
                    ),
                    opaque_fun_sig(
                        5,
                        &["m", "drop_glue"],
                        vec![guard_ref()],
                        unit,
                        json!({ "Unstructured": drop })
                    )
                ]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn raw_owned_guard_ctor_body() -> Value {
        let adt = guard_adt();
        let us = usize_ty();
        let ptr = gcref_ptr_ty();
        let wrap = gcref_wrapper_adt();
        let adt_kind = |id: u64| {
            json!({
                "Adt": [{"builtin": null, "generics": mir_json::no_generics(), "id": id}, 0, null],
            })
        };
        json!({
            "span": span(),
            "locals": {
                "arg_count": 2,
                "locals": [
                    local_ty(0, adt.clone()),
                    local_ty(1, us.clone()),
                    local_ty(2, ptr.clone()),
                    local_ty(3, us.clone()),
                    local_ty(4, wrap.clone()),
                    local_ty(5, us.clone())
                ]
            },
            "body": [
                bb_stmts(
                    vec![
                        assign_local(
                            3,
                            json!({"UnaryOp": [
                                {"Cast": {"RawPtr": [ptr.clone(), us.clone()]}},
                                {"Read": place_ty(2, &ptr)}
                            ]})
                        ),
                        assign_local(
                            4,
                            json!({"Aggregate": [adt_kind(2), [
                                json!({"Read": place_ty(3, &us)})
                            ]]})
                        )
                    ],
                    call_term(
                        1,
                        vec![json!({"Read": place_ty(4, &wrap)})],
                        place_ty(5, &us),
                        1,
                        9
                    )
                ),
                bb_stmts(
                    vec![assign_local(
                        0,
                        json!({"Aggregate": [adt_kind(0), [
                            json!({"Read": place_ty(1, &us)}),
                            json!({"Read": place_ty(5, &us)})
                        ]]})
                    )],
                    json!("Return")
                )
            ]
        })
    }

    fn raw_owned_guard_drop_body(with_get: bool) -> Value {
        let adt = guard_adt();
        let recv = guard_ref();
        let us = usize_ty();
        let unit = unit_ty();
        let wrap = gcref_wrapper_adt();
        let field1 = json!({
            "kind": {"Projection": [
                {"kind": {"Projection": [place_ty(1, &recv), "Deref"]}, "ty": adt},
                {"Field": [null, 1]}
            ]},
            "ty": us
        });
        let field0 = json!({
            "kind": {"Projection": [
                place_ty(3, &wrap),
                {"Field": [null, 0]}
            ]},
            "ty": us
        });
        let get_block = if with_get {
            bb_stmts(
                vec![assign_local(
                    2,
                    json!({"Use": [{"Read": field1.clone()}, "No"]}),
                )],
                call_term(
                    2,
                    vec![json!({"Read": place_ty(2, &us)})],
                    place_ty(3, &wrap),
                    1,
                    9,
                ),
            )
        } else {
            bb_stmts(
                vec![assign_local(2, json!({"Use": [{"Read": field1}, "No"]}))],
                json!({"Goto": {"target": 1}}),
            )
        };
        let pop_stmts = if with_get {
            vec![assign_local(4, json!({"Use": [{"Read": field0}, "No"]}))]
        } else {
            vec![]
        };
        json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": [
                    local_ty(0, unit.clone()),
                    local_ty(1, recv),
                    local_ty(2, us.clone()),
                    local_ty(3, wrap),
                    local_ty(4, us.clone())
                ]
            },
            "body": [
                get_block,
                bb_stmts(
                    pop_stmts,
                    call_term(
                        3,
                        vec![json!({"Read": place_ty(2, &us)})],
                        place_ty(0, &unit),
                        2,
                        9
                    )
                ),
                bb_stmts(vec![], json!("Return"))
            ]
        })
    }

    fn json_has_field0(v: &Value) -> bool {
        match v {
            Value::Object(map) => {
                if let Some(arr) = map.get("Field").and_then(Value::as_array)
                    && arr.get(1) == Some(&json!(0))
                {
                    return true;
                }
                map.values().any(json_has_field0)
            }
            Value::Array(items) => items.iter().any(json_has_field0),
            _ => false,
        }
    }

    fn body_has_field0(body: &Unstructured) -> bool {
        body.body().iter().any(|bb| {
            json_has_field0(bb.terminator.kind_value())
                || bb
                    .statements
                    .iter()
                    .any(|st| json_has_field0(st.kind_value()))
        })
    }

    /// `push` dest stored in a returned ADT field, Drop `get` + `pop_to`
    /// of that field: both bodies lose the raw shadow-stack calls.
    /// After the pass the guard field is the Ref-kind GC word and no
    /// `GcRef.0` integer projection of the pushed value remains.
    #[test]
    fn raw_owned_root_guard_ctor_and_drop_are_erased() {
        let mut llbc =
            raw_owned_guard_llbc(raw_owned_guard_ctor_body(), raw_owned_guard_drop_body(true));
        retype_paired_raw_owned_root_guard_fields(&mut llbc);
        let td = llbc.type_by_id(0).expect("Guard");
        let majit_charon_reader::ullbc::TypeDeclKind::Struct(fields) = &td.kind else {
            panic!("Guard is a struct");
        };
        assert!(fields.len() >= 2, "Guard must declare the paired field");
        assert!(
            tyref_is_gc_word(&fields[1].ty, &llbc),
            "paired field must be a GC word after retype"
        );
        assert!(
            super::super::tyref_is_gcref_spelling(&fields[1].ty, &llbc)
                || matches!(
                    super::super::tyref_to_value_type(&fields[1].ty, &llbc),
                    crate::model::ValueType::Ref(_)
                ),
            "lowering must see a Ref-kind field type"
        );

        let ctor = llbc.fn_by_id(4).expect("ctor");
        let ctor_body = ctor.unstructured().expect("ctor body");
        let walk = stack_walk(&ctor_body, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.effect().is_none(),
            "paired ctor must be depth-neutral: {:?}",
            walk.effect()
        );
        let erased_ctor = match erase_shadow_stack(ctor, &ctor_body, &llbc) {
            Ok(Some(body)) => body,
            Ok(None) => panic!("expected ctor bracket to erase"),
            Err(reason) => panic!("expected ctor erase, got {reason}"),
        };
        let ctor_paths = raw_stack_paths(&erased_ctor, &llbc);
        assert!(
            ctor_paths.is_empty(),
            "ctor still names a raw stack call: {ctor_paths:?}"
        );
        assert!(
            !body_has_field0(&erased_ctor),
            "ctor still projects GcRef.0 of the pushed value"
        );

        let drop = llbc.fn_by_id(5).expect("drop");
        let drop_body = drop.unstructured().expect("drop body");
        let walk = stack_walk(&drop_body, &llbc, &|_| CalleeEffect::none());
        assert!(
            walk.effect().is_none(),
            "paired Drop must be depth-neutral: {:?}",
            walk.effect()
        );
        let erased_drop = match erase_shadow_stack(drop, &drop_body, &llbc) {
            Ok(Some(body)) => body,
            Ok(None) => panic!("expected Drop bracket to erase"),
            Err(reason) => panic!("expected Drop erase, got {reason}"),
        };
        let drop_paths = raw_stack_paths(&erased_drop, &llbc);
        assert!(
            drop_paths.is_empty(),
            "Drop still names a raw stack call: {drop_paths:?}"
        );
        assert!(
            !body_has_field0(&erased_drop),
            "Drop still projects GcRef.0 of the pushed value"
        );
        assert!(
            tyref_is_gc_word(&erased_ctor.locals.locals[5].ty, &llbc),
            "ctor push dest must be the Ref-kind GC word"
        );
        assert!(
            tyref_is_gc_word(&erased_drop.locals.locals[2].ty, &llbc),
            "Drop field copy must be the Ref-kind GC word"
        );
    }

    /// `push` into a returned field whose Drop only `pop_to`s (no `get`)
    /// is not the owned-guard shape; the constructor keeps the call.
    #[test]
    fn raw_push_into_struct_without_drop_get_keeps_the_call() {
        let llbc = raw_owned_guard_llbc(
            raw_owned_guard_ctor_body(),
            raw_owned_guard_drop_body(false),
        );
        let ctor = llbc.fn_by_id(4).expect("ctor");
        let ctor_body = ctor.unstructured().expect("ctor body");
        match erase_shadow_stack(ctor, &ctor_body, &llbc) {
            Ok(Some(_)) => panic!("unpaired ctor must not erase the push"),
            Ok(None) | Err(_) => {}
        }
        let kept = erase_or_keep(ctor, ctor_body, &llbc, &|_| false);
        let paths = raw_stack_paths(&kept, &llbc);
        assert!(
            paths.iter().any(|p| p.ends_with("shadow_stack::push")),
            "unpaired ctor should keep push, got {paths:?}"
        );
    }

    fn cached_slot_llbc(funs: Vec<Value>) -> Llbc {
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": funs
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.mark_stack_sensitive_fns_complete();
        llbc
    }

    fn cached_slot_leaves() -> Vec<Value> {
        vec![
            json!(null),
            opaque_fun(
                1,
                &["majit_gc", "shadow_stack", "slot_from_cached"],
                json!("Opaque"),
            ),
            opaque_fun(
                2,
                &["majit_gc", "shadow_stack", "slot_top_ref"],
                json!("Opaque"),
            ),
        ]
    }

    fn two_arg_body(blocks: Vec<Value>, n_locals: u64) -> Value {
        json!({
            "span": span(),
            "locals": {
                "arg_count": 2,
                "locals": (0..n_locals).map(local_decl).collect::<Vec<_>>()
            },
            "body": blocks
        })
    }

    /// `slot_from_cached` plus a merge copy plus `slot_top_ref` of only
    /// the handle: no proven saved root at depth 0.
    fn cached_slot_reload_body() -> Value {
        two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1)], 3, 1)),
                bb_stmts(
                    vec![assign_local(4, json!({"Use": [copy(3), "Yes"]}))],
                    call_fun(2, vec![copy(4)], 0, 2),
                ),
                bb(json!("Return")),
            ],
            5,
        )
    }

    fn assert_reload_answers_frame(
        fd: &FunDecl,
        body: &Unstructured,
        llbc: &Llbc,
        frame_local: usize,
    ) -> Unstructured {
        let erased = match erase_shadow_stack(fd, body, llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected cached-slot erase, got no bracket"),
            Err(reason) => panic!("expected cached-slot erase, got {reason}"),
        };
        for block in erased.body() {
            if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc) {
                let path = callee_path(&call, llbc).unwrap_or_default();
                assert!(
                    !path.contains("slot_from_cached") && !path.contains("slot_top_ref"),
                    "cached-slot resolve/reload must leave the jitcode: {path}"
                );
            }
        }
        let copies_frame = erased.body().iter().any(|block| {
            block.statements.iter().any(|stmt| {
                matches!(
                    stmt.stmt_kind_ref(),
                    Ok(StmtKind::Assign(place, Rvalue::Use(op, _)))
                        if place_local(&place) == Some(0)
                            && operand_local(&op) == Some(frame_local)
                )
            })
        });
        assert!(copies_frame, "reload dest is the held frame argument");
        erased
    }

    /// `slot_from_cached` + merge copy + `slot_top_ref` of only the handle
    /// has no proven saved root. Depth-0 reload refuses (`reload-empty-stack`).
    #[test]
    fn erase_cached_slot_reload_refuses_without_saved_root() {
        let body_json = cached_slot_reload_body();
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(
            3,
            &["lib", "reload_frame"],
            json!({ "Unstructured": body_json }),
        ));
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(3).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Err(reason) => {
                assert_eq!(
                    reason.as_ref(),
                    "reload-empty-stack",
                    "handle-only SlotTop must refuse, got {reason}"
                );
            }
            Ok(Some(_)) => panic!("handle-only SlotTop must not erase"),
            Ok(None) => panic!("body has a cached-slot reload"),
        }
    }

    /// A cached-slot wrapper whose reload dest is not `_0` is not the
    /// returned root (`inline.py` `BaseInliner.rewire_returnblock`).
    #[test]
    fn look_through_refuses_reload_wrapper_that_does_not_return_the_root() {
        let wrapper_body = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1)], 3, 1)),
                bb(call_fun(2, vec![copy(3), copy(2)], 4, 2)),
                bb(json!("Return")),
            ],
            5,
        );
        let caller_body = two_arg_body(
            vec![
                bb(call_fun(3, vec![copy(1), copy(2)], 0, 1)),
                bb(json!("Return")),
            ],
            3,
        );
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(
            3,
            &["lib", "reload_into_temp"],
            json!({ "Unstructured": wrapper_body }),
        ));
        funs.push(opaque_fun(
            4,
            &["lib", "caller"],
            json!({ "Unstructured": caller_body }),
        ));
        let llbc = cached_slot_llbc(funs);
        let caller = llbc.fn_by_id(4).expect("caller").unstructured().unwrap();
        let call = match caller.body()[0].term_ref(&llbc) {
            Ok(TermKind::Call { call, .. }) => call,
            other => panic!("expected wrapper Call, got {other:?}"),
        };
        assert!(
            classify_or_look_through(&call, &llbc, &[], true).is_none(),
            "reload dest other than _0 must not look through as SlotTop"
        );
    }

    #[test]
    fn look_through_cache_reuses_result_and_skips_cycles() {
        let wrapper_body = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1)], 3, 1)),
                bb(call_fun(2, vec![copy(3), copy(2)], 4, 2)),
                bb(json!("Return")),
            ],
            5,
        );
        let caller_body = two_arg_body(
            vec![
                bb(call_fun(3, vec![copy(1), copy(2)], 0, 1)),
                bb(json!("Return")),
            ],
            3,
        );
        let cyc_a_body = two_arg_body(
            vec![
                bb(call_fun(6, vec![copy(1), copy(2)], 0, 1)),
                bb(json!("Return")),
            ],
            3,
        );
        let cyc_b_body = two_arg_body(
            vec![
                bb(call_fun(5, vec![copy(1), copy(2)], 0, 1)),
                bb(json!("Return")),
            ],
            3,
        );
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(
            3,
            &["lib", "reload_into_temp"],
            json!({ "Unstructured": wrapper_body }),
        ));
        funs.push(opaque_fun(
            4,
            &["lib", "caller"],
            json!({ "Unstructured": caller_body }),
        ));
        funs.push(opaque_fun(
            5,
            &["lib", "cyc_a"],
            json!({ "Unstructured": cyc_a_body }),
        ));
        funs.push(opaque_fun(
            6,
            &["lib", "cyc_b"],
            json!({ "Unstructured": cyc_b_body }),
        ));
        let llbc = cached_slot_llbc(funs);
        let root_stack = super::super::RootStackState::new(&llbc);
        let caller = llbc.fn_by_id(4).unwrap().unstructured().unwrap();
        let call = match caller.body()[0].term_ref(&llbc) {
            Ok(TermKind::Call { call, .. }) => call,
            other => panic!("expected wrapper Call, got {other:?}"),
        };
        assert!(
            classify_or_look_through_with_root_stack(&call, &llbc, &root_stack, &[], true)
                .is_none()
        );
        assert!(
            classify_or_look_through_with_root_stack(&call, &llbc, &root_stack, &[], true)
                .is_none()
        );
        assert_eq!(
            root_stack.look_through_cache.borrow().get(&(3, true)),
            Some(&None)
        );
        let cyc_a = llbc.fn_by_id(5).unwrap().unstructured().unwrap();
        let cyc_call = match cyc_a.body()[0].term_ref(&llbc) {
            Ok(TermKind::Call { call, .. }) => call,
            other => panic!("expected cycle Call, got {other:?}"),
        };
        assert!(
            classify_or_look_through_with_root_stack(&cyc_call, &llbc, &root_stack, &[5], false)
                .is_none()
        );
        assert!(
            !root_stack
                .look_through_cache
                .borrow()
                .contains_key(&(6, false)),
            "cycle-dependent result must not populate look_through_cache"
        );
    }

    /// Last-segment names outside `shadow_stack` / `gc_roots` are not leaves.
    /// A handle passed to such a call is reported with the call path.
    #[test]
    fn erase_refuses_unclassified_handle_escape_with_call_path() {
        let body_json = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(2)], 3, 1)),
                bb(call_fun(3, vec![copy(3), copy(1)], 0, 2)),
                bb(json!("Return")),
            ],
            4,
        );
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(3, &["lib", "reload_entered"], json!("Opaque")));
        funs.push(opaque_fun(
            4,
            &["lib", "caller"],
            json!({ "Unstructured": body_json }),
        ));
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Err(reason) => {
                assert!(
                    reason.contains("lib::reload_entered"),
                    "unmodeled handle use must name the call path, got {reason}"
                );
            }
            Ok(Some(_)) => panic!("escaped handle must not erase"),
            Ok(None) => panic!("body has a cached-slot resolve"),
        }
    }

    /// A wrapper whose body is `slot_top_ref` erases to the held frame.
    /// The caller of that wrapper is rewritten the same way, without
    /// naming the wrapper.
    #[test]
    fn erase_looks_through_wrapper_that_reloads_the_held_frame() {
        let wrapper_body = two_arg_body(
            vec![bb(call_fun(2, vec![copy(1)], 0, 1)), bb(json!("Return"))],
            3,
        );
        let caller_body = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(2)], 3, 1)),
                bb_stmts(
                    vec![assign_local(4, json!({"Use": [copy(3), "Yes"]}))],
                    call_fun(3, vec![copy(4), copy(1)], 0, 2),
                ),
                bb(json!("Return")),
            ],
            5,
        );
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(
            3,
            &["lib", "through_slot"],
            json!({ "Unstructured": wrapper_body }),
        ));
        funs.push(opaque_fun(
            4,
            &["lib", "caller"],
            json!({ "Unstructured": caller_body }),
        ));
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = assert_reload_answers_frame(fd, &body, &llbc, 1);
        for block in erased.body() {
            if let Ok(TermKind::Call { call, .. }) = block.term_ref(&llbc) {
                let path = callee_path(&call, &llbc).unwrap_or_default();
                assert!(
                    !path.contains("through_slot"),
                    "erased wrapper call must leave the jitcode: {path}"
                );
            }
        }
    }

    /// Cached-slot resolve/reload does not publish pins. A stack-sensitive
    /// callee in the same body does not refuse the erase.
    #[test]
    fn erase_cached_slot_with_stack_sensitive_callee() {
        let body_json = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(2)], 3, 1)),
                bb(call_fun(2, vec![copy(1), copy(3)], 0, 2)),
                bb(call_fun(3, vec![copy(1)], 4, 3)),
                bb(json!("Return")),
            ],
            5,
        );
        let mut funs = cached_slot_leaves();
        funs[2] = opaque_fun(
            2,
            &["pyre_object", "gc_roots", "reload_top_root_at"],
            json!("Opaque"),
        );
        funs.push(opaque_fun(3, &["lib", "touch_stack"], json!("Opaque")));
        funs.push(opaque_fun(
            4,
            &["lib", "caller"],
            json!({ "Unstructured": body_json }),
        ));
        let file = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "fun_decls": funs
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc");
        llbc.register_stack_sensitive_fns(vec!["lib::touch_stack".into()]);
        llbc.mark_stack_sensitive_fns_complete();
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected cached-slot erase, got no bracket"),
            Err(reason) => panic!("expected cached-slot erase, got {reason}"),
        };
        let leftover = erased.body().iter().any(|block| {
            matches!(block.term_ref(&llbc), Ok(TermKind::Call { call, .. })
                if callee_path(&call, &llbc).is_some_and(|p| p.contains("slot_from_cached") || p.contains("reload_top_root_at")))
        });
        assert!(!leftover, "cached-slot leaves must leave the jitcode");
    }

    /// The reload dest is the live frame. Passing it to an unclassified
    /// callee is not an escape of the handle.
    #[test]
    fn erase_reloaded_frame_may_flow_to_an_unclassified_callee() {
        let body_json = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(2)], 3, 1)),
                bb(call_fun(2, vec![copy(1), copy(3)], 4, 2)),
                bb(call_fun(3, vec![copy(4)], 0, 3)),
                bb(json!("Return")),
            ],
            5,
        );
        let mut funs = cached_slot_leaves();
        funs[2] = opaque_fun(
            2,
            &["pyre_object", "gc_roots", "reload_top_root_at"],
            json!("Opaque"),
        );
        funs.push(opaque_fun(3, &["lib", "touch_frame"], json!("Opaque")));
        funs.push(opaque_fun(
            4,
            &["lib", "caller"],
            json!({ "Unstructured": body_json }),
        ));
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected cached-slot erase, got no bracket"),
            Err(reason) => panic!("expected cached-slot erase, got {reason}"),
        };
        let leftover = erased.body().iter().any(|block| {
            matches!(block.term_ref(&llbc), Ok(TermKind::Call { call, .. })
                if callee_path(&call, &llbc).is_some_and(|p| p.contains("slot_from_cached") || p.contains("reload_top_root_at")))
        });
        assert!(!leftover, "cached-slot leaves must leave the jitcode");
        let keeps_callee = erased.body().iter().any(|block| {
            matches!(block.term_ref(&llbc), Ok(TermKind::Call { call, .. })
                if callee_path(&call, &llbc).is_some_and(|p| p.contains("touch_frame")))
        });
        assert!(keeps_callee, "the reloaded frame flows to the callee");
    }

    /// A wrapper whose body is `gc_roots::reload_top_root` of the Input
    /// frame (no handle, no prior ReloadedRoot). The body also has a
    /// cached-slot resolve so the walk runs; look through the wrapper
    /// the same way: the dest answers the held frame.
    #[test]
    fn erase_looks_through_a_reload_of_the_held_frame() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(3, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let caller_body = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(2)], 3, 1)),
                bb(call_fun(4, vec![copy(1)], 0, 2)),
                bb(json!("Return")),
            ],
            4,
        );
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(
            3,
            &["pyre_object", "gc_roots", "reload_top_root"],
            json!("Opaque"),
        ));
        funs.push(opaque_fun(
            4,
            &["lib", "reload"],
            json!({ "Unstructured": wrapper_body }),
        ));
        funs.push(opaque_fun(
            5,
            &["lib", "caller"],
            json!({ "Unstructured": caller_body }),
        ));
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let _ = assert_reload_answers_frame(fd, &body, &llbc, 1);
    }

    /// A wrapper whose body is `gc_roots::reload_top_root` takes the
    /// reloaded frame, not the handle. Look through it the same way.
    #[test]
    fn erase_looks_through_a_reload_of_the_reloaded_frame() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(3, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let caller_body = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1)], 3, 1)),
                bb(call_fun(2, vec![copy(2), copy(3)], 4, 2)),
                bb(call_fun(4, vec![copy(4)], 0, 3)),
                bb(json!("Return")),
            ],
            5,
        );
        let mut funs = cached_slot_leaves();
        funs[2] = opaque_fun(
            2,
            &["pyre_object", "gc_roots", "reload_top_root_at"],
            json!("Opaque"),
        );
        funs.push(opaque_fun(
            3,
            &["pyre_object", "gc_roots", "reload_top_root"],
            json!("Opaque"),
        ));
        funs.push(opaque_fun(
            4,
            &["lib", "reload"],
            json!({ "Unstructured": wrapper_body }),
        ));
        funs.push(opaque_fun(
            5,
            &["lib", "caller"],
            json!({ "Unstructured": caller_body }),
        ));
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected cached-slot erase, got no bracket"),
            Err(reason) => panic!("expected cached-slot erase, got {reason}"),
        };
        for block in erased.body() {
            if let Ok(TermKind::Call { call, .. }) = block.term_ref(&llbc) {
                let path = callee_path(&call, &llbc).unwrap_or_default();
                assert!(
                    !path.contains("slot_from_cached")
                        && !path.contains("slot_top_ref")
                        && !path.contains("reload"),
                    "cached-slot leaves and the reload wrapper must leave the jitcode: {path}"
                );
            }
        }
    }

    /// ReloadTop is [`classify_call`] on the `gc_roots` reload primitive.
    /// A body that also has an unmodeled Call is not that primitive, so
    /// the wrapper Call stays (`ExtEnterLeaveMarker` methods).
    #[test]
    fn erase_does_not_look_through_reload_beside_unmodeled() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..4u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(3, vec![], 2, 1)),
                bb(call_fun(1, vec![copy(1)], 0, 2)),
                bb(json!("Return")),
            ]
        });
        let caller_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(4, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let funs = vec![
            json!(null),
            opaque_fun(
                1,
                &["pyre_object", "gc_roots", "reload_top_root"],
                json!("Opaque"),
            ),
            json!(null),
            opaque_fun(3, &["lib", "warm_work"], json!("Opaque")),
            opaque_fun(
                4,
                &["lib", "warm_enter"],
                json!({ "Unstructured": wrapper_body }),
            ),
            opaque_fun(
                5,
                &["lib", "caller"],
                json!({ "Unstructured": caller_body }),
            ),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(5).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let kept = erase_or_keep(fd, body, &llbc, &|_| false);
        assert!(
            !no_call_path_contains(&kept, &llbc, "warm_enter"),
            "a reload beside unmodeled work is not a ReloadTop wrapper"
        );
    }

    /// The shadow-stack runtime keeps executing the source; only callers
    /// lose the cached-slot family from their jitcode.
    #[test]
    fn erase_skips_the_shadow_stack_runtime_body() {
        let body_json = cached_slot_reload_body();
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(
            3,
            &["majit_gc", "shadow_stack", "slot_from_cached_body"],
            json!({ "Unstructured": body_json }),
        ));
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(3).expect("runtime");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("shadow_stack runtime body must stay as written"),
            Err(reason) => panic!("shadow_stack runtime skip is Ok(None), got {reason}"),
        }
    }
    fn no_call_path_contains(body: &Unstructured, llbc: &Llbc, needle: &str) -> bool {
        body.body().iter().all(|block| {
            !matches!(
                block.term_ref(llbc),
                Ok(TermKind::Call { call, .. })
                    if callee_path(&call, llbc).is_some_and(|p| p.contains(needle))
            )
        })
    }

    /// Free-fn `shadow_stack::push` / `get` / `try_pop_to` scalar-replace:
    /// dest of push is the slot index, get answers the slot local, close
    /// rewinds. `push_roots` / `pop_roots` never appear in jitcode.
    #[test]
    fn erase_push_index_get_close_erases_bracket() {
        let body_json = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1)], 3, 1)),
                bb(call_fun(2, vec![copy(3)], 4, 2)),
                bb(call_fun(3, vec![copy(3)], 5, 3)),
                bb(json!("Return")),
            ],
            6,
        );
        let funs = vec![
            json!(null),
            opaque_fun(1, &["majit_gc", "shadow_stack", "push"], json!("Opaque")),
            opaque_fun(2, &["majit_gc", "shadow_stack", "get"], json!("Opaque")),
            opaque_fun(
                3,
                &["majit_gc", "shadow_stack", "try_pop_to"],
                json!("Opaque"),
            ),
            opaque_fun(4, &["lib", "anchor"], json!({ "Unstructured": body_json })),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected push/get/close erase, got no bracket"),
            Err(reason) => panic!("expected push/get/close erase, got {reason}"),
        };
        assert!(no_call_path_contains(&erased, &llbc, "shadow_stack::push"));
        assert!(no_call_path_contains(&erased, &llbc, "shadow_stack::get"));
        assert!(no_call_path_contains(
            &erased,
            &llbc,
            "shadow_stack::try_pop_to"
        ));
    }

    /// Free-fn `frame_anchor_push` / `live` / `release` are FrameAnchor
    /// identities (`frame_anchor::classify`). An anchor-only body has no
    /// bracket for this pass.
    #[test]
    fn erase_frame_anchor_push_get_close_erases_bracket() {
        let body_json = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1)], 3, 1)),
                bb(call_fun(2, vec![copy(3)], 4, 2)),
                bb(call_fun(3, vec![copy(3)], 5, 3)),
                bb(json!("Return")),
            ],
            6,
        );
        let funs = vec![
            json!(null),
            opaque_fun(
                1,
                &["pyre_interpreter", "eval", "frame_anchor_push"],
                json!("Opaque"),
            ),
            opaque_fun(
                2,
                &["pyre_interpreter", "eval", "frame_anchor_live"],
                json!("Opaque"),
            ),
            opaque_fun(
                3,
                &["pyre_interpreter", "eval", "frame_anchor_release"],
                json!("Opaque"),
            ),
            opaque_fun(4, &["lib", "anchor"], json!({ "Unstructured": body_json })),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("expected no bracket, FrameAnchor ops are identities"),
            Err(reason) => panic!("expected no bracket, got {reason}"),
        }
    }

    /// A wrapper whose body is one `shadow_stack::push` is that leaf.
    /// The caller is rewritten without naming the wrapper.
    #[test]
    fn erase_looks_through_wrapper_that_pushes_a_slot() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(1, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let caller_body = two_arg_body(
            vec![
                bb(call_fun(2, vec![copy(1)], 3, 1)),
                bb(call_fun(3, vec![copy(3)], 4, 2)),
                bb(json!("Return")),
            ],
            5,
        );
        let funs = vec![
            json!(null),
            opaque_fun(1, &["majit_gc", "shadow_stack", "push"], json!("Opaque")),
            opaque_fun(
                2,
                &["lib", "pin_frame"],
                json!({ "Unstructured": wrapper_body }),
            ),
            opaque_fun(
                3,
                &["majit_gc", "shadow_stack", "try_pop_to"],
                json!("Opaque"),
            ),
            opaque_fun(
                4,
                &["lib", "caller"],
                json!({ "Unstructured": caller_body }),
            ),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected look-through push erase, got no bracket"),
            Err(reason) => panic!("expected look-through push erase, got {reason}"),
        };
        assert!(no_call_path_contains(&erased, &llbc, "pin_frame"));
        assert!(no_call_path_contains(&erased, &llbc, "shadow_stack::push"));
        assert!(no_call_path_contains(
            &erased,
            &llbc,
            "shadow_stack::try_pop_to"
        ));
    }

    /// `gc_current_object_address` is identity in a jitcode: dest copies
    /// the argument. A wrapper around it is the same leaf.
    #[test]
    fn erase_identity_copies_the_argument() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(1, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let caller_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(2, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let funs = vec![
            json!(null),
            opaque_fun(
                1,
                &["majit_gc", "gc_current_object_address"],
                json!("Opaque"),
            ),
            opaque_fun(
                2,
                &["lib", "try_gc"],
                json!({ "Unstructured": wrapper_body }),
            ),
            opaque_fun(
                3,
                &["lib", "caller"],
                json!({ "Unstructured": caller_body }),
            ),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(3).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected identity erase, got no bracket"),
            Err(reason) => panic!("expected identity erase, got {reason}"),
        };
        assert!(no_call_path_contains(
            &erased,
            &llbc,
            "gc_current_object_address"
        ));
        assert!(no_call_path_contains(&erased, &llbc, "try_gc"));
        let copies_arg = erased.body().iter().any(|block| {
            block.statements.iter().any(|stmt| {
                matches!(
                    stmt.stmt_kind_ref(),
                    Ok(StmtKind::Assign(place, Rvalue::Use(op, _)))
                        if place_local(&place) == Some(0)
                            && operand_local(&op) == Some(1)
                )
            })
        });
        assert!(copies_arg, "identity dest is a copy of the argument");
    }

    /// A refused RootScope bracket still rewrites `gc_current_object_address`.
    /// The two families do not share a slot-index model.
    #[test]
    fn erase_identity_when_a_sibling_bracket_is_unmodeled() {
        let wrapper_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..3u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(1, vec![copy(1)], 0, 1)),
                bb(json!("Return")),
            ]
        });
        let caller_body = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..4u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(2, vec![copy(1)], 0, 1)),
                bb(call_fun(3, vec![copy(1)], 2, 2)),
                bb(json!("Return")),
            ]
        });
        let funs = vec![
            json!(null),
            opaque_fun(
                1,
                &["majit_gc", "gc_current_object_address"],
                json!("Opaque"),
            ),
            opaque_fun(
                2,
                &["lib", "try_gc"],
                json!({ "Unstructured": wrapper_body }),
            ),
            opaque_fun(
                3,
                &["lib", "gc_roots", "walk_shadow_stack"],
                json!("Opaque"),
            ),
            opaque_fun(
                4,
                &["lib", "caller"],
                json!({ "Unstructured": caller_body }),
            ),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(4).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        let erased = match erase_shadow_stack(fd, &body, &llbc) {
            Ok(Some(erased)) => erased,
            Ok(None) => panic!("expected identity erase beside the unmodeled walker"),
            Err(reason) => {
                panic!("expected identity erase beside the unmodeled walker, got {reason}")
            }
        };
        assert!(no_call_path_contains(
            &erased,
            &llbc,
            "gc_current_object_address"
        ));
        assert!(no_call_path_contains(&erased, &llbc, "try_gc"));
        assert!(
            !no_call_path_contains(&erased, &llbc, "walk_shadow_stack"),
            "unmodeled walker stays; only the identity leaf rewrites"
        );
    }

    /// ReloadTop beside an unmodeled walker is not rewritten without a
    /// proven saved slot (`shadowcolor.py` `postprocess_double_check`).
    #[test]
    fn erase_refuses_independent_reload_top() {
        let body_json = json!({
            "span": span(),
            "locals": {
                "arg_count": 1,
                "locals": (0..4u64).map(local_decl).collect::<Vec<_>>()
            },
            "body": [
                bb(call_fun(1, vec![copy(1)], 0, 1)),
                bb(call_fun(2, vec![copy(1)], 2, 2)),
                bb(json!("Return")),
            ]
        });
        let funs = vec![
            json!(null),
            opaque_fun(
                1,
                &["pyre_object", "gc_roots", "reload_top_root"],
                json!("Opaque"),
            ),
            opaque_fun(
                2,
                &["lib", "gc_roots", "walk_shadow_stack"],
                json!("Opaque"),
            ),
            opaque_fun(3, &["lib", "caller"], json!({ "Unstructured": body_json })),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(3).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        assert_eq!(
            erase_shadow_stack(fd, &body, &llbc).err().as_deref(),
            Some("unmodeled-stack-op")
        );
    }

    /// `ShadowStackSlot::push` is a method on a slot handle, not the
    /// free-fn leaf. A body that only calls it keeps the call.
    #[test]
    fn erase_does_not_classify_slot_handle_method_push() {
        let body_json = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1), copy(2)], 3, 1)),
                bb(json!("Return")),
            ],
            4,
        );
        let funs = vec![
            json!(null),
            opaque_fun(
                1,
                &["majit_gc", "shadow_stack", "{impl#0}", "push"],
                json!("Opaque"),
            ),
            opaque_fun(2, &["lib", "caller"], json!({ "Unstructured": body_json })),
        ];
        let llbc = cached_slot_llbc(funs);
        let fd = llbc.fn_by_id(2).expect("subject");
        let body = fd.unstructured().expect("stripped body");
        match erase_shadow_stack(fd, &body, &llbc) {
            Ok(None) => {}
            Ok(Some(_)) => panic!("slot-handle method push must not erase"),
            Err(reason) => panic!("slot-handle method push must stay unclassified, got {reason}"),
        }
    }

    /// `enter_recursive_frame` / `enter_native_dispatch` return the paired
    /// raw owned-root-guard of `RecursionDepthGuard::arm`: the paired field
    /// is the GC word (`ShadowStackFrameworkGCTransformer.push_roots` /
    /// `pop_roots`), so the ctor is depth-neutral. Harvest must not mark
    /// them leaves-above, and owned-scope must see the returned guard.
    #[test]
    fn enter_recursive_frame_returns_the_paired_guard_as_owned_scope() {
        let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
        let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
            return;
        };
        ensure_stack_sensitive_fns(llbc);
        let mut found = 0;
        for fd in llbc.iter_local_fns() {
            let p = fd.item_meta.name_path_str();
            let leaf = p.rsplit("::").next().unwrap_or("");
            if !matches!(leaf, "enter_recursive_frame" | "enter_native_dispatch") {
                continue;
            }
            found += 1;
            let identity = crate::front::mir::scope_owner_identity(llbc, fd);
            let effect = callee_effect_of(llbc, &identity);
            assert!(
                !effect.leaves_above,
                "{p} leftover is dest Drop, not leaves_above: {}",
                effect.describe()
            );
            assert!(
                !effect.returns_index,
                "{p} paired ctor is depth-neutral: {}",
                effect.describe()
            );
            assert!(
                crate::front::mir::fn_returns_owned_scope(llbc, fd.def_id),
                "{p} packages leftover index in the returned guard"
            );
        }
        assert!(
            found >= 2,
            "enter_recursive_frame / enter_native_dispatch must be in the interpreter artefact"
        );
    }

    #[test]
    fn helper_slot_reads_cache_reuses_positive_and_negative_results() {
        type X = ArgSlotFixture;
        let field = |i| X::use_of(X::field(i));
        let getter = X::body(
            2,
            false,
            vec![
                bb(call_fun(2, vec![copy(2)], 3, 1)),
                bb_stmts(vec![assign_local(0, X::use_of(place(3)))], json!("Return")),
            ],
        );
        let llbc = X::llbc(X::publish(field(1), 12), X::reload(1, 0), getter);
        let root_stack = super::super::RootStackState::new(&llbc);
        let pos_body = body_of(
            4,
            vec![
                bb(call_fun(X::SET, vec![copy(1), copy(3)], 2, 1)),
                bb(json!("Return")),
            ],
        );
        let Ok(TermKind::Call { call: pos_call, .. }) = pos_body.body()[0].term_ref(&llbc) else {
            panic!("fixture call");
        };
        assert_eq!(
            helper_slot_read_cached(pos_call, &llbc, Some(&root_stack)),
            Some((1, 0))
        );
        assert_eq!(
            root_stack.helper_slot_reads.borrow().get(&X::SET),
            Some(&Some((1, 0)))
        );
        assert_eq!(
            helper_slot_read_cached(pos_call, &llbc, Some(&root_stack)),
            Some((1, 0))
        );

        let neg_body = body_of(
            4,
            vec![
                bb(call_fun(X::PUBLISH, vec![copy(1), copy(3)], 2, 1)),
                bb(json!("Return")),
            ],
        );
        let Ok(TermKind::Call { call: neg_call, .. }) = neg_body.body()[0].term_ref(&llbc) else {
            panic!("fixture call");
        };
        assert_eq!(
            helper_slot_read_cached(neg_call, &llbc, Some(&root_stack)),
            None
        );
        assert_eq!(
            root_stack.helper_slot_reads.borrow().get(&X::PUBLISH),
            Some(&None)
        );
    }

    #[test]
    fn look_through_negative_allow_cached_populates_uncached_mode() {
        let wrapper_body = two_arg_body(
            vec![
                bb(call_fun(1, vec![copy(1)], 3, 1)),
                bb(call_fun(2, vec![copy(3), copy(2)], 4, 2)),
                bb(json!("Return")),
            ],
            5,
        );
        let caller_body = two_arg_body(
            vec![
                bb(call_fun(3, vec![copy(1), copy(2)], 0, 1)),
                bb(json!("Return")),
            ],
            3,
        );
        let mut funs = cached_slot_leaves();
        funs.push(opaque_fun(
            3,
            &["lib", "reload_into_temp"],
            json!({ "Unstructured": wrapper_body }),
        ));
        funs.push(opaque_fun(
            4,
            &["lib", "caller"],
            json!({ "Unstructured": caller_body }),
        ));
        let llbc = cached_slot_llbc(funs);
        let root_stack = super::super::RootStackState::new(&llbc);
        let caller = llbc.fn_by_id(4).unwrap().unstructured().unwrap();
        let Ok(TermKind::Call { call, .. }) = caller.body()[0].term_ref(&llbc) else {
            panic!("expected wrapper Call");
        };
        assert!(
            classify_or_look_through_with_root_stack(&call, &llbc, &root_stack, &[], true)
                .is_none()
        );
        let cache = root_stack.look_through_cache.borrow();
        assert_eq!(cache.get(&(3, true)), Some(&None));
        assert_eq!(
            cache.get(&(3, false)),
            Some(&None),
            "cycle-free allow_cached=true refusal must also cache allow_cached=false"
        );
    }

    #[test]
    fn body_needs_guard_retype_cached_detects_mismatches_and_skips_plain_stmts() {
        let span = json!({"data": {"file_id": 0, "beg": {"line": 0, "col": 0}, "end": {"line": 0, "col": 0}}, "generated_from_span": null});
        let usize_ty = json!({ "Scalar": { "Unsigned": "Usize" } });
        let bool_ty = json!({ "Scalar": "Bool" });
        let guard_adt_ty = json!({
            "Adt": {
                "id": 0,
                "builtin": null,
                "generics": { "regions": [], "types": [], "const_generics": [], "trait_refs": [] }
            }
        });
        let gc_ptr_ty = json!({ "RawPtr": [guard_adt_ty, "Mut"] });
        let pair_adt_ty = json!({
            "Adt": {
                "id": 1,
                "builtin": null,
                "generics": { "regions": [], "types": [], "const_generics": [], "trait_refs": [] }
            }
        });
        let doc = json!({
            "charon_version": "t",
            "has_errors": false,
            "translated": {
                "crate_name": "c",
                "type_decls": [
                    {
                        "def_id": 0,
                        "item_meta": {
                            "name": [{"Ident": ["c", 0]}, {"Ident": ["Obj", 0]}],
                            "span": span, "source_text": null,
                            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                            "is_local": true
                        },
                        "generics": {"regions": [], "types": [], "const_generics": [], "trait_clauses": [], "regions_outlive": [], "types_outlive": [], "trait_type_constraints": []},
                        "kind": { "Struct": [] }
                    },
                    {
                        "def_id": 1,
                        "item_meta": {
                            "name": [{"Ident": ["c", 0]}, {"Ident": ["Holder", 0]}],
                            "span": span, "source_text": null,
                            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                            "is_local": true
                        },
                        "generics": {"regions": [], "types": [], "const_generics": [], "trait_clauses": [], "regions_outlive": [], "types_outlive": [], "trait_type_constraints": []},
                        "kind": { "Struct": [{ "span": span, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}, "name": "f", "ty": gc_ptr_ty }] }
                    }
                ],
                "fun_decls": []
            }
        });
        let llbc = Llbc::from_slice_lenient(&serde_json::to_vec(&doc).unwrap()).expect("llbc");
        let cache = std::cell::RefCell::new(Vec::new());
        let mk_body = |locals: Vec<Value>, stmts: Vec<Value>, term: Value| -> Unstructured {
            serde_json::from_value(json!({
                "span": span,
                "locals": { "arg_count": 0, "locals": locals },
                "body": [{ "statements": stmts, "terminator": { "span": span, "kind": term }, "is_cleanup": false }]
            }))
            .unwrap()
        };
        let loc = |i: u64, ty: Value| json!({ "index": i, "name": null, "span": span, "ty": ty });

        // Plain statements/terminators are skipped.
        let plain = mk_body(
            vec![loc(0, usize_ty.clone()), loc(1, bool_ty.clone())],
            vec![
                json!({ "span": span, "kind": { "StorageLive": 1 } }),
                json!({ "span": span, "kind": { "Assign": [{ "kind": { "Local": 0 }, "ty": usize_ty }, { "Use": [{ "Move": { "kind": { "Local": 0 }, "ty": usize_ty } }, "No"] }] } }),
                json!({ "span": span, "kind": { "StorageDead": 1 } }),
            ],
            json!("Return"),
        );
        assert!(!body_needs_guard_retype_cached(&plain, &llbc, &cache));

        // Aggregate assigning a non-GC word into a GC-word struct field triggers retype.
        let agg = mk_body(
            vec![loc(0, pair_adt_ty.clone()), loc(1, usize_ty.clone())],
            vec![json!({
                "span": span,
                "kind": {
                    "Assign": [
                        { "kind": { "Local": 0 }, "ty": pair_adt_ty },
                        { "Aggregate": [{ "Adt": 1 }, [{ "Move": { "kind": { "Local": 1 }, "ty": usize_ty } }]] }
                    ]
                }
            })],
            json!("Return"),
        );
        assert!(body_needs_guard_retype_cached(&agg, &llbc, &cache));

        // Place carrying GC-word type while its local declaration is usize triggers retype.
        let place_mismatch = mk_body(
            vec![loc(0, usize_ty.clone())],
            vec![json!({
                "span": span,
                "kind": { "Assign": [{ "kind": { "Local": 0 }, "ty": gc_ptr_ty }, { "Use": [{ "Move": { "kind": { "Local": 0 }, "ty": usize_ty } }, "No"] }] }
            })],
            json!("Return"),
        );
        assert!(body_needs_guard_retype_cached(
            &place_mismatch,
            &llbc,
            &cache
        ));
    }
}
