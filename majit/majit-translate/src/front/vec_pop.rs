//! `Vec::pop()` → raising `list.pop()` + IndexError handler.
//!
//! ## Positioning
//!
//! The front-end lift that turns a Rust list-family `Vec::pop()` call and
//! its `Option<T>` match into the graph's native list `pop` with an
//! IndexError exception edge — the collection analogue of
//! [`crate::front::checked_arith`]'s `checked_add` → `add_ovf` rewrite
//! (an arbitrary call producing an `Option`, whose `None` arm becomes the
//! exception handler) and of [`crate::front::iter_next`]'s `next()` →
//! `[__iter_next]` marker (a FunctionPath the flowspace adapter maps to a
//! native raising op).
//!
//! Rust source models the empty-or-item path
//! ```text
//!     match v.pop() {
//!         Some(item) => …,   // list had a last element
//!         None       => …,   // list was empty
//!     }
//! ```
//! lowered (in MIR) as a `Vec::pop(&mut v) -> Option<T>` call, a
//! `__discriminant` read on the result, and a two-way `switchInt`
//! (None = 0, Some = 1).  RPython spells the same idiom as
//! ```text
//!     try:    item = l.pop()
//!     except IndexError:  …
//! ```
//! where `list.pop()` returns the item directly and raises `IndexError`
//! on empty (`rlist.py` `rtype_method_pop`; `ll_pop_default` with
//! `dum_checkidx`).  This module rewrites the value-encoded `Option`
//! diamond into that exception representation: the `Some` arm becomes the
//! op's normal continuation (the payload *is* the item) and the `None`
//! arm becomes the IndexError handler.
//!
//! One-word `Vec<T>` (`RustVecRepr`) is out of scope: that repr rejects
//! pop, and the recording site never captures those calls.
//!
//! ## The rewrite (`rewire_one_vec_pop_site`)
//!
//! Block A holds the residual `vec::Vec::pop` call producing `opt`.  Two
//! supported successors:
//!
//! * **Empty-or-item diamond.**  A's single exit forwards `opt` into the
//!   discriminant switch (block C).  The rewrite:
//!   1. replaces A's residual call with the native `[__vec_pop]` marker
//!      (a FunctionPath the [`crate::translator::rtyper::flowspace_adapter`]
//!      maps to `getattr(recv, "pop")` + `simple_call`), reusing `opt` as
//!      the item result;
//!   2. closes A with `LastException` exits — normal → the `Some` arm
//!      (`opt.__pos_0` / `cast(opt, Some).__pos_0` dominated by that link
//!      collapses to the item), `IndexError` → the `None` arm.
//! * **Unwrap consumer** (`x = v.pop().unwrap()` / `.expect(...)`).  `opt`
//!   is consumed only by `Option::unwrap` / `expect` — a residual Method
//!   or `FunctionPath` call, or an inlined discriminant switch whose None
//!   arm only reaches a panic / abort sink.  The rewrite replaces the pop
//!   with `[__vec_pop]` producing the payload directly, drops the unwrap
//!   (or the panic arm), and leaves A a plain goto.  No IndexError link:
//!   `rtype_method_pop` sees `hop.has_implicit_exception(IndexError)` false
//!   and selects `dum_nocheck` (`ll_assert(length > 0, "pop from empty
//!   list")`), matching a bare `x = l.pop()` with no IndexError handler.
//! * **Discarded Option** (`let _ = v.pop()` / `v.pop();`).  A's goto
//!   does not carry `opt`, or carries it only into a dead inputarg (the
//!   erased drop of an owning payload leaves that thread), and no reachable
//!   block reads it.  `ll_pop_default`
//!   still raises on empty; both `LastException` arms target the original
//!   continuation (`except IndexError: pass`).
//!
//! It is **fail-safe**: any structural mismatch returns `Err`, the caller
//! leaves the residual call untouched, and the unregistered `Vec::pop`
//! callee makes the rtyper census Skip the graph (no regression vs the
//! legacy walker).

use crate::flowspace::model::{ConstValue, Constant, HOST_ENV, Variable};
use crate::front::result_exc::{
    CarrierCatchKind, CarrierCombinatorSite, assert_block_pure_besides, assert_single_pred,
    back_substitute, collapse_pos0_read, collapse_trailing_recasts_onto, combinator_operands,
    field_read_named_of_image, follow_single_exit, inspect_unwrap_or_block, replace_var_everywhere,
    split_diamond_exits,
};
use crate::model::{CallTarget, ExitCase, ExitSwitch, FunctionGraph, Link, LinkArg, OpKind};

/// The `[__vec_pop]` FunctionPath marker the rewrite emits in place of
/// the residual `vec::Vec::pop` call.  `flowspace_adapter::translate_op`
/// maps it to `getattr(recv, "pop")` + `simple_call` (`rlist.py`
/// `rtype_method_pop`).
pub(crate) fn vec_pop_op_segments() -> Vec<String> {
    vec!["__vec_pop".to_string()]
}

/// `true` iff `segments` is the `[__vec_pop]` marker.
pub(crate) fn is_vec_pop_segments(segments: &[String]) -> bool {
    segments.len() == 1 && segments[0] == "__vec_pop"
}

/// The typed `IndexError` exitcase the pop block's empty-list link
/// carries — the handler analogue of [`crate::model::overflowerror_exitcase`]
/// and [`crate::front::iter_next::stopiteration_exitcase`].
/// `ConstValue::builtin` resolves the class to a `HostObject`, the
/// `Constant(HostObject(class))` shape `annrpython::flowin` matches.
pub(crate) fn indexerror_exitcase() -> ExitCase {
    ExitCase::Const(ConstValue::builtin("IndexError"))
}

fn int_const(i: i64) -> LinkArg {
    LinkArg::Const(Constant::new(ConstValue::Int(i)))
}

/// Residual `alloc::vec::Vec::pop` / `vec::Vec::pop` FunctionPath — the
/// same owner `rust_vec_std_leaf` recognises, restricted to leaf `pop`.
/// Trait-impl identity segments are skipped, matching that normaliser.
fn is_residual_vec_pop_target(target: &CallTarget) -> bool {
    let CallTarget::FunctionPath { segments, .. } = target else {
        return false;
    };
    let mut kept = [""; 4];
    let mut n = 0usize;
    for seg in segments {
        if seg.starts_with("<impl ") && seg.ends_with('>') {
            continue;
        }
        if n == kept.len() {
            return false;
        }
        kept[n] = seg.as_str();
        n += 1;
    }
    let leaf = crate::front::clause_spec::template_callable_leaf(kept[n - 1]);
    match n {
        4 => {
            kept[0] == "alloc"
                && kept[1] == "vec"
                && (kept[2] == "<Impl>" || kept[2] == "Vec")
                && leaf == "pop"
        }
        3 => kept[0] == "vec" && kept[1] == "Vec" && leaf == "pop",
        _ => false,
    }
}

/// Rewrite every recorded list-family `Vec::pop()` call site into the
/// `[__vec_pop]` marker.  Fail-safe: a site whose surrounding `Option`
/// match does not fit the empty-or-item diamond, the unwrap consumer, or
/// a discarded Option is left as the residual call (Skip), so a mismatch
/// never regresses a graph the legacy walker already handled.  Returns
/// the number of sites rewritten.
pub(crate) fn rewire_vec_pop_call_sites(graph: &mut FunctionGraph, sites: &[Variable]) -> usize {
    let mut rewritten = 0;
    for opt in sites {
        match rewire_one_vec_pop_site(graph, opt) {
            Ok(()) => rewritten += 1,
            Err(_decline) => {
                // Leave the residual `Vec::pop` call; the unregistered
                // callee makes the rtyper census Skip this graph (no
                // regression).
            }
        }
    }
    rewritten
}

fn replace_residual_pop_with_marker(
    graph: &mut FunctionGraph,
    a: usize,
    call_idx: usize,
    receiver: Variable,
    result_ty: crate::model::ValueType,
) {
    graph.blocks[a].operations[call_idx].kind = OpKind::Call {
        target: CallTarget::FunctionPath {
            segments: vec_pop_op_segments(),
            resolved_path: None,
            fun_decl_id: None,
            specialization: crate::parse::GraphSpecialization::Regular,
            generic_rust_args: Vec::new(),
            is_closure_body: false,
        },
        args: crate::model::call_args(vec![receiver]),
        result_ty,
    };
}

fn indexerror_handler_link(
    graph: &mut FunctionGraph,
    args: Vec<LinkArg>,
    target: crate::model::BlockId,
) -> Link {
    let catch_exitcase = indexerror_exitcase();
    let last_exception =
        crate::model::last_exception_for_exitcase(&catch_exitcase, || graph.alloc_value_var());
    let idx_evalue = graph.alloc_value_var();
    let mut index_link = Link::new_mixed(args, target, Some(catch_exitcase));
    index_link.last_exception = Some(last_exception);
    index_link.last_exc_value = Some(LinkArg::Value(idx_evalue));
    index_link
}

fn rewire_one_vec_pop_site(graph: &mut FunctionGraph, opt: &Variable) -> Result<(), String> {
    let name = graph.name.clone();
    // Block A: the `Vec::pop()` residual call producing `opt`, closed by
    // lower_call with a single forwarding exit.
    let a = graph
        .blocks
        .iter()
        .position(|b| {
            b.operations
                .iter()
                .any(|op| op.result.as_ref() == Some(opt))
        })
        .ok_or_else(|| format!("{name}: Vec::pop result var has no producer block"))?;

    // Save block A so a decline after collapsing trailing identity recasts
    // restores its operations, exitswitch, and exits untouched.
    let saved_a = graph.blocks[a].clone();
    // The dest Option is recast onto its instantiation.  Drop that
    // identity recast so the callee is again the last op and becomes
    // the block's `raising_op`.
    collapse_trailing_recasts_onto(graph, a, opt);
    let result = rewire_one_vec_pop_site_inner(graph, a, opt, &name);
    if result.is_err() {
        graph.blocks[a] = saved_a;
    }
    result
}

fn rewire_one_vec_pop_site_inner(
    graph: &mut FunctionGraph,
    a: usize,
    opt: &Variable,
    name: &str,
) -> Result<(), String> {
    let call_idx = graph.blocks[a]
        .operations
        .iter()
        .position(|op| {
            op.result.as_ref() == Some(opt)
                && matches!(
                    &op.kind,
                    OpKind::Call { target, args, .. }
                        if args.len() == 1 && is_residual_vec_pop_target(target)
                )
        })
        .ok_or_else(|| format!("{name}: no 1-arg Vec::pop callee producing {opt:?}"))?;
    if call_idx + 1 != graph.blocks[a].operations.len() {
        return Err(format!(
            "{name}: Vec::pop call is not the last op of block {a}"
        ));
    }
    let (receiver, result_ty) = match &graph.blocks[a].operations[call_idx].kind {
        OpKind::Call {
            args, result_ty, ..
        } if args.len() == 1 => {
            let receiver = match &args[0] {
                LinkArg::Value(v) => v.clone(),
                LinkArg::Const(_) => {
                    return Err(format!("{name}: Vec::pop receiver is a constant"));
                }
            };
            (receiver, result_ty.clone())
        }
        other => {
            return Err(format!(
                "{name}: Vec::pop producer op is not a 1-arg FunctionPath call: {other:?}"
            ));
        }
    };

    // A's single exit.  A used Option is forwarded into the discriminant
    // switch (the empty-or-item diamond).  A discarded Option
    // (`let _ = v.pop()` / `v.pop();`) is either not on that link, or is
    // forwarded only as a dead phi thread no reachable block reads (the
    // Rust drop of an owning payload leaves the slot threaded after the
    // drop itself is erased) — rewrite it to `[__vec_pop]` whose
    // IndexError handler is the same continuation (`ll_pop_default`
    // still raises; the handler is `except IndexError: pass`).
    let (carries_opt, forwarded_dead) = {
        let [link] = graph.blocks[a].exits.as_slice() else {
            return Err(format!(
                "{name}: Vec::pop call block exit: block {a} has {} exits, expected 1",
                graph.blocks[a].exits.len()
            ));
        };
        let carries_opt = link
            .args
            .iter()
            .any(|arg| matches!(arg, LinkArg::Value(v) if v == opt));
        (carries_opt, link_forwards_only_dead(graph, link, opt))
    };
    if !carries_opt || forwarded_dead {
        return rewire_discarded_vec_pop(graph, a, call_idx, receiver, result_ty, opt, &name);
    }
    let (c, opt_c) = follow_single_exit(graph, a, opt)
        .map_err(|e| format!("{name}: Vec::pop call block exit: {e}"))?;
    assert_single_pred(graph, c, &name)?;

    // Block C: `d = opt.__discriminant`; `switch d { 0 → None, 1 → Some }`.
    // A residual `unwrap` / `expect` of `opt` has no discriminant; that
    // is the nocheck unwrap-consumer shape (`dum_nocheck`).
    let Some((disc_idx, disc_var)) =
        field_read_named_of_image(&graph.blocks[c].operations, &opt_c, "__discriminant")
    else {
        return rewire_unwrap_consumed_vec_pop(graph, a, call_idx, receiver, c, opt_c, &name);
    };
    match &graph.blocks[c].exitswitch {
        Some(ExitSwitch::Value(v)) if *v == disc_var => {}
        other => {
            return Err(format!(
                "{name}: block {c} exitswitch {other:?} is not the Option discriminant switch"
            ));
        }
    }
    // Block C is bypassed; only the discriminant read may carry an effect.
    assert_block_pure_besides(graph, c, &[disc_idx], "discriminant", &name)?;

    // Option discriminant: None = 0, Some = 1.  `split_diamond_exits`
    // returns `(case 0, case 1)` = `(None arm, Some arm)`.
    let (none_link, some_link) = split_diamond_exits(&graph.blocks[c].exits, &name)?;
    let some_target = some_link.target;
    let none_target = none_link.target;

    // Some arm (normal exit): the `pop` result IS the item.  Map the
    // Some-link args back to A scope; the forwarded Option value becomes
    // the item result, the threaded discriminant the constant 1.
    let mut normal_args: Vec<LinkArg> = Vec::with_capacity(some_link.args.len());
    let mut payload_positions: Vec<usize> = Vec::new();
    for (i, arg) in some_link.args.iter().enumerate() {
        match arg {
            LinkArg::Const(c0) => normal_args.push(LinkArg::Const(c0.clone())),
            LinkArg::Value(v) => {
                if *v == opt_c {
                    normal_args.push(LinkArg::Value(opt.clone()));
                    payload_positions.push(i);
                } else if *v == disc_var {
                    normal_args.push(int_const(1));
                } else {
                    let v_a = back_substitute(graph, &[(a, c)], v, &name)?;
                    normal_args.push(LinkArg::Value(v_a));
                }
            }
        }
    }

    // The payload collapse below (`collapse_pos0_read` per position) is
    // the only fallible mutation; it mutates the Some target on success
    // but can still `Err` on a later position.  With at most one position
    // the collapse is the first mutation and itself atomic (it errs before
    // writing), so a decline leaves the graph byte-identical.  Two or more
    // positions (the same Option threaded into several Some-link slots)
    // could half-collapse before a later `Err`, handing the legacy walker
    // a partially-rewritten graph — decline that unusual shape up front to
    // keep the "validate-before-mutate" fail-safe contract airtight.
    if payload_positions.len() > 1 {
        return Err(format!(
            "{name}: Option value threaded into {} Some-arm slots — multi-slot \
             payload collapse is not fail-safe",
            payload_positions.len()
        ));
    }

    // If the Some target forwards the Option scrutinee itself on any exit
    // (e.g. `return opt` or a live phi read downstream), rewriting the slot to
    // the bare item would corrupt the caller's Option value.
    for &pos in &payload_positions {
        let Some(carrier) = graph
            .blocks
            .get(some_target.0)
            .and_then(|b| b.inputargs.get(pos))
            .cloned()
        else {
            return Err(format!("{name}: Some target lacks inputarg {pos}"));
        };
        let carrier_escapes = graph.blocks[some_target.0]
            .exits
            .iter()
            .any(|exit| !link_forwards_only_dead(graph, exit, &carrier));
        if carrier_escapes {
            return Err(format!(
                "{name}: Some target forwards the Option value on an exit — unsupported"
            ));
        }
    }

    // Inlined `unwrap` / `expect`: the None arm only panics.  A plain
    // goto into the Some arm (no IndexError link) is `dum_nocheck`.
    if block_is_panic_or_abort_sink(graph, none_target) {
        for pos in payload_positions {
            let _ = collapse_pos0_read(graph, some_target, pos, name)?;
        }
        replace_residual_pop_with_marker(graph, a, call_idx, receiver, result_ty);
        let block_a = &mut graph.blocks[a];
        block_a.exitswitch = None;
        block_a.exits = vec![Link::new_mixed(normal_args, some_target, None)];
        return Ok(());
    }

    // None arm (IndexError exit): the empty-list continuation.  `ll_pop_default`
    // raises `IndexError` without a result, so a forwarded Option scrutinee
    // is a Rust SSA-merge thread with no RPython counterpart.  Framestate
    // threading may still keep `opt` live across the match and forward it
    // into the empty arm as a dead phi thread; that is admissible only if
    // no block reachable from the empty target actually reads it (the
    // value is genuinely undefined on the raise edge).  A forward into a
    // *read* site is a real consumer the rewrite cannot honour, so decline.
    //
    // The exception link is the op's `c_last_exception` edge, so it must
    // not carry the raising op's result `opt` (checkgraph: "raising
    // operation result cannot flow into exception link").  Substitute the
    // dead slot with `receiver`, a live operand defined before the op.
    let opt_dead_in_empty_arm = link_forwards_only_dead(graph, &none_link, &opt_c);
    let mut none_args: Vec<LinkArg> = Vec::with_capacity(none_link.args.len());
    for arg in &none_link.args {
        match arg {
            LinkArg::Const(c0) => none_args.push(LinkArg::Const(c0.clone())),
            LinkArg::Value(v) => {
                if *v == opt_c {
                    if !opt_dead_in_empty_arm {
                        return Err(format!(
                            "{name}: None arm of block {c} reads the Option value — unsupported"
                        ));
                    }
                    none_args.push(LinkArg::Value(receiver.clone()));
                } else if *v == disc_var {
                    none_args.push(int_const(0));
                } else {
                    let v_a = back_substitute(graph, &[(a, c)], v, &name)?;
                    none_args.push(LinkArg::Value(v_a));
                }
            }
        }
    }

    // All structural validation passed; mutate the graph.

    // The Some target reads the payload via `opt.__pos_0`; with the pop
    // result flowing directly, that read collapses to the carried value.
    for pos in payload_positions {
        let _ = collapse_pos0_read(graph, some_target, pos, &name)?;
    }

    // Replace A's residual `Vec::pop()` call with the native `[__vec_pop]`
    // marker: the receiver, `opt` reused as the item.  The
    // `LastException` exitswitch below makes the block a `canraise` block
    // whose `raising_op` is this op.
    replace_residual_pop_with_marker(graph, a, call_idx, receiver, result_ty);

    // Rewire A: `LastException` exits.
    //   normal      → Some arm (item)
    //   IndexError  → None arm (empty list)
    // `rtype_method_pop` / `ll_pop_default` with `dum_checkidx` raises
    // solely `IndexError`, so no catch-all propagation edge to
    // `exceptblock` is synthesised (preserving the front graph's
    // "exceptblock edges == MIR unwind terminators" invariant).
    let index_link = indexerror_handler_link(graph, none_args, none_target);

    let block_a = &mut graph.blocks[a];
    block_a.exitswitch = Some(ExitSwitch::LastException);
    block_a.exits = vec![Link::new_mixed(normal_args, some_target, None), index_link];
    Ok(())
}

/// Residual `Option::unwrap` / `expect` of the pop Option: the payload
/// *is* the pop result, empty is an assertion (`dum_nocheck`).  Fail-safe
/// on any extra consumer or op.
///
/// Matching is [`inspect_unwrap_or_block`] / [`combinator_operands`]
/// (`CarrierCatchKind::RaiseImplicit`): the same residual `unwrap` /
/// `expect` plus optional recast tail the carrier combinator pass already
/// collapses.  Framestate may still thread `opt` as a dead phi on C's
/// goto; that is admissible when no reachable block reads it, matching
/// the empty-or-item diamond's `opt_dead_in_empty_arm` rule.
fn rewire_unwrap_consumed_vec_pop(
    graph: &mut FunctionGraph,
    a: usize,
    call_idx: usize,
    receiver: Variable,
    c: usize,
    opt_c: Variable,
    name: &str,
) -> Result<(), String> {
    let unwrap_idx = graph.blocks[c]
        .operations
        .iter()
        .position(|op| {
            combinator_operands(&op.kind, CarrierCatchKind::RaiseImplicit)
                .is_some_and(|(recv, _)| recv == opt_c)
        })
        .ok_or_else(|| {
            format!("{name}: block {c} is not an Option unwrap/expect of the pop result")
        })?;
    let unwrap_result = graph.blocks[c].operations[unwrap_idx]
        .result
        .clone()
        .ok_or_else(|| format!("{name}: unwrap/expect in block {c} has no result"))?;
    let payload_ty = match &graph.blocks[c].operations[unwrap_idx].kind {
        OpKind::Call { result_ty, .. } => result_ty.clone(),
        _ => {
            return Err(format!(
                "{name}: unwrap/expect producer in block {c} is not a Call"
            ));
        }
    };
    let inspect = inspect_unwrap_or_block(
        graph,
        &CarrierCombinatorSite {
            result_var: unwrap_result.clone(),
            payload_ty: payload_ty.clone(),
            catch: CarrierCatchKind::RaiseImplicit,
        },
    )?;
    if inspect.u != c || inspect.unwrap_idx != unwrap_idx {
        return Err(format!(
            "{name}: unwrap/expect of the pop Option is not in successor {c}"
        ));
    }
    if inspect.recv != opt_c {
        return Err(format!(
            "{name}: unwrap/expect in block {c} does not consume the pop Option"
        ));
    }
    let last_idx = if inspect.cast.is_some() {
        inspect.unwrap_idx + 1
    } else {
        inspect.unwrap_idx
    };
    let out_ty = inspect
        .cast
        .as_ref()
        .map(|(_, ty)| ty.clone())
        .unwrap_or(payload_ty);
    let out_var = inspect.out_var;
    let opt_other_use = graph.blocks[c]
        .operations
        .iter()
        .enumerate()
        .any(|(i, op)| {
            i != inspect.unwrap_idx
                && crate::front::result_exc::op_operand_vars(&op.kind).contains(&opt_c)
        });
    if opt_other_use {
        return Err(format!(
            "{name}: pop Option has a consumer besides unwrap/expect in block {c}"
        ));
    }
    let opt_read_after = graph.blocks[c].exits.iter().any(|link| {
        link.args
            .iter()
            .any(|arg| matches!(arg, LinkArg::Value(v) if *v == opt_c))
            && !link_forwards_only_dead(graph, link, &opt_c)
    });
    if opt_read_after {
        return Err(format!(
            "{name}: unwrap-consumer block {c} forwards the Option into a read"
        ));
    }

    replace_residual_pop_with_marker(graph, a, call_idx, receiver, out_ty);
    if out_var != opt_c {
        replace_var_everywhere(graph, &out_var, &opt_c);
    }
    if unwrap_result != opt_c && unwrap_result != out_var {
        replace_var_everywhere(graph, &unwrap_result, &opt_c);
    }
    for i in (inspect.unwrap_idx..=last_idx).rev() {
        graph.blocks[c].operations.remove(i);
    }
    Ok(())
}

/// True when `target` exists only to panic or abort — the None arm of an
/// inlined `unwrap` / `expect`.  Abort ops, or a single AssertionError
/// raise into `exceptblock` (`set_raise_implicit` / `remove_assertion_errors`).
fn block_is_panic_or_abort_sink(graph: &FunctionGraph, target: crate::model::BlockId) -> bool {
    if target.0 >= graph.blocks.len() {
        return false;
    }
    let block = &graph.blocks[target.0];
    let has_abort = block
        .operations
        .iter()
        .any(|op| matches!(op.kind, OpKind::Abort { .. }));
    if has_abort {
        return block.operations.iter().all(|op| {
            matches!(op.kind, OpKind::Abort { .. }) || crate::inline::can_remove_op(&op.kind)
        });
    }
    let [exit] = block.exits.as_slice() else {
        return false;
    };
    if exit.target != graph.exceptblock {
        return false;
    }
    let Some(LinkArg::Const(c)) = exit.args.first() else {
        return false;
    };
    let Some(assert_err) = HOST_ENV.lookup_builtin("AssertionError") else {
        return false;
    };
    matches!(&c.value, ConstValue::HostObject(h) if *h == assert_err)
        && block
            .operations
            .iter()
            .all(|op| crate::inline::can_remove_op(&op.kind))
}

/// True when every slot of `link` that carries `var` lands on a target
/// inputarg that is never read: no op operand or exitswitch reads it in a
/// block reachable from the target, and every link that forwards it on
/// lands on an equally dead inputarg.  A forward into the return or except
/// block is a read (the value escapes the graph).
fn link_forwards_only_dead(graph: &FunctionGraph, link: &Link, var: &Variable) -> bool {
    let mut pending: Vec<(usize, Variable)> = Vec::new();
    if !push_forwarded_slots(graph, link, var, &mut pending) {
        return false;
    }
    let mut checked: Vec<(usize, Variable)> = Vec::new();
    while let Some((start, slot)) = pending.pop() {
        if checked.contains(&(start, slot.clone())) {
            continue;
        }
        checked.push((start, slot.clone()));
        let mut visited = vec![false; graph.blocks.len()];
        let mut stack = vec![start];
        while let Some(bi) = stack.pop() {
            if bi >= graph.blocks.len() || visited[bi] {
                continue;
            }
            visited[bi] = true;
            let block = &graph.blocks[bi];
            if block
                .operations
                .iter()
                .any(|op| crate::front::result_exc::op_operand_vars(&op.kind).contains(&slot))
            {
                return false;
            }
            if matches!(&block.exitswitch, Some(ExitSwitch::Value(v)) if *v == slot) {
                return false;
            }
            for exit in &block.exits {
                if !push_forwarded_slots(graph, exit, &slot, &mut pending) {
                    return false;
                }
                stack.push(exit.target.0);
            }
        }
    }
    true
}

/// Queue the target inputarg of every slot of `link` that carries `var`.
/// `false` when such a slot escapes into the return / except block or has
/// no matching inputarg.
fn push_forwarded_slots(
    graph: &FunctionGraph,
    link: &Link,
    var: &Variable,
    pending: &mut Vec<(usize, Variable)>,
) -> bool {
    for (pos, arg) in link.args.iter().enumerate() {
        if !matches!(arg, LinkArg::Value(v) if v == var) {
            continue;
        }
        if link.target == graph.returnblock || link.target == graph.exceptblock {
            return false;
        }
        let Some(slot) = graph
            .blocks
            .get(link.target.0)
            .and_then(|b| b.inputargs.get(pos))
        else {
            return false;
        };
        pending.push((link.target.0, slot.clone()));
    }
    true
}

/// `v.pop();` / `let _ = v.pop()` — the Option is not read from the
/// successor; at most it is threaded on A's link into a dead inputarg
/// ([`link_forwards_only_dead`]).  `ll_pop_default` still raises on empty;
/// the IndexError handler is the original continuation.
fn rewire_discarded_vec_pop(
    graph: &mut FunctionGraph,
    a: usize,
    call_idx: usize,
    receiver: Variable,
    result_ty: crate::model::ValueType,
    opt: &Variable,
    name: &str,
) -> Result<(), String> {
    if graph.blocks[a].exitswitch.is_some() {
        return Err(format!(
            "{name}: discarded Vec::pop call block {a} has an exitswitch"
        ));
    }
    let (original_args, original_target) = {
        let [link] = graph.blocks[a].exits.as_slice() else {
            return Err(format!(
                "{name}: discarded Vec::pop call block exit: block {a} has {} exits, expected 1",
                graph.blocks[a].exits.len()
            ));
        };
        if link.exitcase.is_some() {
            return Err(format!(
                "{name}: discarded Vec::pop call block {a} exit carries an exitcase"
            ));
        }
        (link.args.clone(), link.target)
    };
    if crate::front::checked_arith::var_read_in_reachable(graph, original_target, opt) {
        return Err(format!(
            "{name}: discarded Vec::pop result is read from successor {} — unsupported",
            original_target.0
        ));
    }

    // The IndexError link is the op's `c_last_exception` edge and must not
    // carry the raising op's result `opt` (checkgraph: "raising operation
    // result cannot flow into exception link").  A dead slot threading
    // `opt` takes `receiver`, a live operand defined before the op — the
    // same substitution the empty-or-item diamond's None arm makes.
    let index_args: Vec<LinkArg> = original_args
        .iter()
        .map(|arg| match arg {
            LinkArg::Value(v) if v == opt => LinkArg::Value(receiver.clone()),
            other => other.clone(),
        })
        .collect();
    replace_residual_pop_with_marker(graph, a, call_idx, receiver, result_ty);
    let index_link = indexerror_handler_link(graph, index_args, original_target);
    let block_a = &mut graph.blocks[a];
    block_a.exitswitch = Some(ExitSwitch::LastException);
    block_a.exits = vec![
        Link::new_mixed(original_args, original_target, None),
        index_link,
    ];
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ExitCase, FieldDescriptor, LinkArg, UnknownKind, ValueType};

    fn pop_target() -> CallTarget {
        CallTarget::FunctionPath {
            segments: ["vec", "Vec", "pop"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            resolved_path: None,
            fun_decl_id: None,
            specialization: crate::parse::GraphSpecialization::Regular,
            generic_rust_args: Vec::new(),
            is_closure_body: false,
        }
    }

    fn is_residual_vec_pop_call(kind: &OpKind) -> bool {
        matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if matches!(
                segments.as_slice(),
                [a, b, c] if a == "vec" && b == "Vec" && c == "pop"
            )
        )
    }

    fn is_vec_pop_marker_call(kind: &OpKind) -> bool {
        matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if is_vec_pop_segments(segments)
        )
    }

    /// Build the minimal `Vec::pop` Some/None diamond and assert the
    /// rewrite lowers it to `[__vec_pop]` + a `LastException` block whose
    /// empty exit carries the `IndexError` exitcase.
    #[test]
    fn rewrite_lifts_vec_pop_to_marker_with_indexerror_edge() {
        let mut g = FunctionGraph::new("test_vec_pop");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv.clone()]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();

        let (c, c_args) = g.create_block_with_arg_vars(1);
        let opt_c = c_args[0].clone();
        let disc = g
            .push_op_var(
                c,
                OpKind::FieldRead {
                    base: opt_c.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();

        let (some_t, some_args) = g.create_block_with_arg_vars(1);
        let some_opt = some_args[0].clone();
        let payload = g
            .push_op_var(
                some_t,
                OpKind::FieldRead {
                    base: some_opt.clone(),
                    field: FieldDescriptor::new("__pos_0", None),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        g.set_return(some_t, Some(payload.clone()));

        let (none_t, _none_args) = g.create_block_with_arg_vars(1);
        g.set_return(none_t, None);

        g.set_goto(a, c, vec![opt.clone()]);
        g.block_mut(c).exitswitch = Some(ExitSwitch::Value(disc));
        g.block_mut(c).exits = vec![
            Link::new_mixed(
                vec![LinkArg::Value(opt_c.clone())],
                none_t,
                Some(ExitCase::Const(ConstValue::Int(0))),
            )
            .with_prevblock(c),
            Link::new_mixed(
                vec![LinkArg::Value(opt_c.clone())],
                some_t,
                Some(ExitCase::Const(ConstValue::Int(1))),
            )
            .with_prevblock(c),
        ];

        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 1, "the Vec::pop site must be rewritten");

        let marker_calls: Vec<&OpKind> = g
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter(|op| is_vec_pop_marker_call(&op.kind))
            .map(|op| &op.kind)
            .collect();
        assert_eq!(marker_calls.len(), 1, "exactly one [__vec_pop] marker");
        match marker_calls[0] {
            OpKind::Call { args, .. } => {
                assert_eq!(args.len(), 1);
                assert_eq!(args[0].as_variable(), Some(&recv));
            }
            other => panic!("expected [__vec_pop] Call, got {other:?}"),
        }
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .all(|op| !is_residual_vec_pop_call(&op.kind)),
            "residual [vec, Vec, pop] must be gone"
        );

        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_vec_pop_marker_call(&last.kind));
        assert_eq!(last.result.as_ref(), Some(&opt));

        assert!(matches!(
            g.blocks[a.0].exitswitch,
            Some(ExitSwitch::LastException)
        ));
        let exits = &g.blocks[a.0].exits;
        assert_eq!(exits.len(), 2);
        assert!(
            exits[0].exitcase.is_none(),
            "normal arm carries no exitcase"
        );
        assert_eq!(exits[0].target, some_t);
        assert_eq!(exits[1].exitcase, Some(indexerror_exitcase()));
        assert_eq!(exits[1].target, none_t);
        assert!(
            !exits[1]
                .args
                .iter()
                .any(|arg| matches!(arg, LinkArg::Value(v) if *v == opt)),
            "IndexError link must not carry the raising op result"
        );
        assert!(exits[1].last_exc_value.is_some());
        let last_exception = exits[1]
            .last_exception
            .as_ref()
            .expect("IndexError last_exception extra");
        let ExitCase::Const(cv) = exits[1].exitcase.as_ref().expect("IndexError exitcase") else {
            panic!("IndexError exitcase is Const");
        };
        match last_exception {
            LinkArg::Const(c) => {
                assert_eq!(&c.value, cv, "IndexError last_exception is Constant(case)")
            }
            other => panic!("IndexError last_exception is Constant(case), got {other:?}"),
        }

        // Some arm's `opt.__pos_0` collapsed onto the pop result (the
        // inherited inputarg, which the normal link now sources from `opt`).
        assert!(
            g.blocks[some_t.0].operations.iter().all(|op| {
                !matches!(
                    &op.kind,
                    OpKind::FieldRead { field, .. } if field.name == "__pos_0"
                )
            }),
            "Some-arm __pos_0 read must collapse to the pop result"
        );
        assert!(
            exits[0]
                .args
                .iter()
                .any(|arg| matches!(arg, LinkArg::Value(v) if *v == opt)),
            "normal link carries the pop result into the Some arm"
        );
        for exit in exits {
            assert_eq!(
                exit.args.len(),
                g.blocks[exit.target.0].inputargs.len(),
                "rewritten exit arg count must match target inputargs"
            );
        }
    }

    /// If the None arm forwards and returns the Option scrutinee itself, the
    /// rewrite must decline rather than substituting `receiver` into the
    /// return slot.
    #[test]
    fn rewrite_declines_when_empty_arm_returns_option() {
        let mut g = FunctionGraph::new("test_vec_pop_empty_arm_returns_opt");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let (c, c_args) = g.create_block_with_arg_vars(1);
        let opt_c = c_args[0].clone();
        let disc = g
            .push_op_var(
                c,
                OpKind::FieldRead {
                    base: opt_c.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let (some_t, some_args) = g.create_block_with_arg_vars(1);
        let payload = g
            .push_op_var(
                some_t,
                OpKind::FieldRead {
                    base: some_args[0].clone(),
                    field: FieldDescriptor::new("__pos_0", None),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        g.set_return(some_t, Some(payload));
        let (none_t, none_args) = g.create_block_with_arg_vars(1);
        g.set_return(none_t, Some(none_args[0].clone()));

        g.set_goto(a, c, vec![opt.clone()]);
        g.block_mut(c).exitswitch = Some(ExitSwitch::Value(disc));
        g.block_mut(c).exits = vec![
            Link::new_mixed(
                vec![LinkArg::Value(opt_c.clone())],
                none_t,
                Some(ExitCase::Const(ConstValue::Int(0))),
            )
            .with_prevblock(c),
            Link::new_mixed(
                vec![LinkArg::Value(opt_c)],
                some_t,
                Some(ExitCase::Const(ConstValue::Int(1))),
            )
            .with_prevblock(c),
        ];

        let before = g.blocks[a.0].operations.clone();
        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 0, "returning Option from None arm must decline");
        assert_eq!(g.blocks[a.0].operations, before);
    }

    /// If the Some arm forwards the Option scrutinee itself into a return, the
    /// rewrite must decline rather than returning the bare item.
    #[test]
    fn rewrite_declines_when_some_arm_returns_option() {
        let mut g = FunctionGraph::new("test_vec_pop_some_arm_returns_opt");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let (c, c_args) = g.create_block_with_arg_vars(1);
        let opt_c = c_args[0].clone();
        let disc = g
            .push_op_var(
                c,
                OpKind::FieldRead {
                    base: opt_c.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let (some_t, some_args) = g.create_block_with_arg_vars(1);
        g.set_return(some_t, Some(some_args[0].clone()));
        let none_t = g.create_block();
        g.set_return(none_t, None);

        g.set_goto(a, c, vec![opt.clone()]);
        g.block_mut(c).exitswitch = Some(ExitSwitch::Value(disc));
        g.block_mut(c).exits = vec![
            Link::new_mixed(
                Vec::new(),
                none_t,
                Some(ExitCase::Const(ConstValue::Int(0))),
            )
            .with_prevblock(c),
            Link::new_mixed(
                vec![LinkArg::Value(opt_c)],
                some_t,
                Some(ExitCase::Const(ConstValue::Int(1))),
            )
            .with_prevblock(c),
        ];

        let before = g.blocks[a.0].operations.clone();
        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 0, "returning Option from Some arm must decline");
        assert_eq!(g.blocks[a.0].operations, before);
    }

    /// A declined rewrite must restore block A's trailing recast instead of
    /// leaving it stripped.
    #[test]
    fn rewrite_preserves_trailing_recast_on_decline() {
        let mut g = FunctionGraph::new("test_vec_pop_decline_preserves_recast");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let recast = g
            .push_op_var(
                a,
                crate::model::cast_instance_call("core::option::Option<i64>", opt.clone()),
                true,
            )
            .unwrap();
        g.set_return(a, Some(recast));

        let before_ops = g.blocks[a.0].operations.clone();
        let before_exits = g.blocks[a.0].exits.clone();
        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 0, "escaping recast Option must decline");
        assert_eq!(
            g.blocks[a.0].operations, before_ops,
            "declined rewrite must leave block A's trailing recast intact"
        );
        assert_eq!(
            g.blocks[a.0].exits, before_exits,
            "declined rewrite must leave block A's exits intact"
        );
    }

    /// An Option result that escapes into a return has no Some/None
    /// diamond — the rewrite must decline and leave the residual call.
    #[test]
    fn rewrite_declines_when_option_escapes_into_a_return() {
        let mut g = FunctionGraph::new("test_vec_pop_escape");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        g.set_return(a, Some(opt.clone()));

        let before = g.blocks[a.0].operations.clone();
        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 0, "an escaping Option must decline");
        assert_eq!(
            g.blocks[a.0].operations, before,
            "decline leaves the residual call untouched"
        );
        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_residual_vec_pop_call(&last.kind));
        assert!(!is_vec_pop_marker_call(&last.kind));
    }

    /// `v.pop();` — the Option is not forwarded.  Rewrite to `[__vec_pop]`
    /// whose IndexError handler is the original continuation.
    #[test]
    fn rewrite_lifts_discarded_vec_pop_to_marker() {
        let mut g = FunctionGraph::new("test_vec_pop_discarded");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv.clone()]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let cont = g.create_block();
        g.set_return(cont, None);
        g.set_goto(a, cont, vec![]);

        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 1, "a discarded Vec::pop site must be rewritten");

        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_vec_pop_marker_call(&last.kind));
        assert_eq!(last.result.as_ref(), Some(&opt));
        match &last.kind {
            OpKind::Call { args, .. } => {
                assert_eq!(args.len(), 1);
                assert_eq!(args[0].as_variable(), Some(&recv));
            }
            other => panic!("expected [__vec_pop] Call, got {other:?}"),
        }
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .all(|op| !is_residual_vec_pop_call(&op.kind)),
            "residual [vec, Vec, pop] must be gone"
        );

        assert!(matches!(
            g.blocks[a.0].exitswitch,
            Some(ExitSwitch::LastException)
        ));
        let exits = &g.blocks[a.0].exits;
        assert_eq!(exits.len(), 2);
        assert!(
            exits[0].exitcase.is_none(),
            "normal arm carries no exitcase"
        );
        assert_eq!(exits[0].target, cont);
        assert_eq!(exits[1].exitcase, Some(indexerror_exitcase()));
        assert_eq!(exits[1].target, cont);
        assert!(
            exits.iter().all(|link| !link
                .args
                .iter()
                .any(|arg| matches!(arg, LinkArg::Value(v) if *v == opt))),
            "neither LastException arm carries the unused Option"
        );
        assert!(
            exits[1].last_exception.is_some() && exits[1].last_exc_value.is_some(),
            "IndexError link carries the last_exception / last_exc_value pair"
        );
    }

    /// A discarded Option that is still read from the successor is not
    /// `except IndexError: pass` — decline and leave the residual call.
    #[test]
    fn rewrite_declines_when_discarded_option_is_read() {
        let mut g = FunctionGraph::new("test_vec_pop_discarded_read");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let cont = g.create_block();
        let _disc = g
            .push_op_var(
                cont,
                OpKind::FieldRead {
                    base: opt.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        g.set_return(cont, None);
        g.set_goto(a, cont, vec![]);

        let before = g.blocks[a.0].operations.clone();
        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 0, "a read discarded Option must decline");
        assert_eq!(
            g.blocks[a.0].operations, before,
            "decline leaves the residual call untouched"
        );
        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_residual_vec_pop_call(&last.kind));
        assert!(!is_vec_pop_marker_call(&last.kind));
    }

    /// `v.pop().unwrap()` — residual Method unwrap of the Option. Rewrite
    /// to `[__vec_pop]` with a plain goto (`dum_nocheck`).
    #[test]
    fn rewrite_lifts_unwrap_consumed_vec_pop_to_nocheck_marker() {
        let mut g = FunctionGraph::new("test_vec_pop_unwrap");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv.clone()]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let (c, c_args) = g.create_block_with_arg_vars(1);
        let opt_c = c_args[0].clone();
        let unwrapped = g
            .push_op_var(
                c,
                OpKind::Call {
                    target: CallTarget::method("unwrap", Some("core::option::Option".into())),
                    args: crate::model::call_args(vec![opt_c.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let payload = g
            .push_op_var(
                c,
                crate::model::cast_instance_call("Tuple", unwrapped.clone()),
                true,
            )
            .unwrap();
        g.set_return(c, Some(payload));
        g.set_goto(a, c, vec![opt.clone()]);

        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(
            rewritten, 1,
            "an unwrap-consumed Vec::pop must be rewritten"
        );

        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_vec_pop_marker_call(&last.kind));
        assert_eq!(last.result.as_ref(), Some(&opt));
        match &last.kind {
            OpKind::Call { args, .. } => {
                assert_eq!(args.len(), 1);
                assert_eq!(args[0].as_variable(), Some(&recv));
            }
            other => panic!("expected [__vec_pop] Call, got {other:?}"),
        }
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .all(|op| !is_residual_vec_pop_call(&op.kind)),
            "residual [vec, Vec, pop] must be gone"
        );
        assert!(
            g.blocks.iter().flat_map(|b| b.operations.iter()).all(|op| {
                !matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::Method { name, .. },
                        ..
                    } if name == "unwrap"
                )
            }),
            "residual Option::unwrap must be gone"
        );
        assert!(
            g.blocks[a.0].exitswitch.is_none(),
            "nocheck pop has no LastException"
        );
        let exits = &g.blocks[a.0].exits;
        assert_eq!(exits.len(), 1);
        assert!(exits[0].exitcase.is_none());
        assert_eq!(exits[0].target, c);
        assert!(
            exits
                .iter()
                .all(|link| link.exitcase != Some(indexerror_exitcase())),
            "unwrap-consumed pop must not grow an IndexError link"
        );
    }

    /// Crate lowering names `Option::unwrap` as a `cachedgraph` spec copy
    /// (`unwrap__spec_{readable}_{hash}`). The combinator matcher must see
    /// through that leaf the same way it sees a template `unwrap`.
    #[test]
    fn rewrite_lifts_spec_unwrap_consumed_vec_pop_to_nocheck_marker() {
        let mut g = FunctionGraph::new("test_vec_pop_spec_unwrap");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv.clone()]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let (c, c_args) = g.create_block_with_arg_vars(1);
        let opt_c = c_args[0].clone();
        let unwrapped = g
            .push_op_var(
                c,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            "option".into(),
                            "Option".into(),
                            "unwrap__spec_Global__isize__5bd3fc2ab18c1a49".into(),
                        ],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![opt_c.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let payload = g
            .push_op_var(
                c,
                crate::model::cast_instance_call("Tuple", unwrapped.clone()),
                true,
            )
            .unwrap();
        g.set_return(c, Some(payload));
        g.set_goto(a, c, vec![opt.clone()]);

        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(
            rewritten, 1,
            "a spec-copy unwrap-consumed Vec::pop must be rewritten"
        );
        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_vec_pop_marker_call(&last.kind));
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .all(|op| !is_residual_vec_pop_call(&op.kind)),
            "residual [vec, Vec, pop] must be gone"
        );
        assert!(g.blocks[a.0].exitswitch.is_none());
        assert_eq!(g.blocks[a.0].exits.len(), 1);
        assert!(
            g.blocks[a.0].exits[0].exitcase != Some(indexerror_exitcase()),
            "spec-copy unwrap must not grow an IndexError link"
        );
    }

    /// Residual unwrap whose successor still threads the Option as a dead
    /// phi (`Marks::pop` framestate) — nocheck, no IndexError.
    #[test]
    fn rewrite_lifts_unwrap_with_dead_option_phi_to_nocheck_marker() {
        let mut g = FunctionGraph::new("test_vec_pop_unwrap_dead_phi");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv.clone()]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();
        let (c, c_args) = g.create_block_with_arg_vars(1);
        let opt_c = c_args[0].clone();
        let unwrapped = g
            .push_op_var(
                c,
                OpKind::Call {
                    target: CallTarget::method("unwrap", Some("core::option::Option".into())),
                    args: crate::model::call_args(vec![opt_c.clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let payload = g
            .push_op_var(
                c,
                crate::model::cast_instance_call("Tuple", unwrapped.clone()),
                true,
            )
            .unwrap();
        let (cont, cont_args) = g.create_block_with_arg_vars(2);
        g.set_return(cont, Some(cont_args[1].clone()));
        g.set_goto(a, c, vec![opt.clone()]);
        g.set_goto(c, cont, vec![opt_c.clone(), payload.clone()]);

        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(
            rewritten, 1,
            "a dead-phi unwrap-consumed Vec::pop must be rewritten"
        );
        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_vec_pop_marker_call(&last.kind));
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .all(|op| !is_residual_vec_pop_call(&op.kind)),
            "residual [vec, Vec, pop] must be gone"
        );
        assert!(g.blocks[a.0].exitswitch.is_none());
        assert_eq!(g.blocks[a.0].exits.len(), 1);
        assert!(
            g.blocks[a.0]
                .exits
                .iter()
                .all(|link| link.exitcase != Some(indexerror_exitcase())),
            "unwrap-consumed pop must not grow an IndexError link"
        );
        assert!(
            g.blocks.iter().flat_map(|b| b.operations.iter()).all(|op| {
                !matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::Method { name, .. },
                        ..
                    } if name == "unwrap"
                )
            }),
            "residual Option::unwrap must be gone"
        );
    }

    /// Inlined unwrap: None arm is Abort. Plain goto into the Some arm,
    /// no IndexError (`dum_nocheck`).
    #[test]
    fn rewrite_lifts_inlined_unwrap_diamond_to_nocheck_marker() {
        let mut g = FunctionGraph::new("test_vec_pop_unwrap_diamond");
        let a = g.startblock;
        let recv = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec!["vec".into(), "Vec".into(), "new".into()],
                        resolved_path: None,
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        generic_rust_args: Vec::new(),
                        is_closure_body: false,
                    },
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some("alloc::vec::Vec".into())),
                },
                true,
            )
            .unwrap();
        let opt = g
            .push_op_var(
                a,
                OpKind::Call {
                    target: pop_target(),
                    args: crate::model::call_args(vec![recv.clone()]),
                    result_ty: ValueType::Ref(Some("core::option::Option".into())),
                },
                true,
            )
            .unwrap();

        let (c, c_args) = g.create_block_with_arg_vars(1);
        let opt_c = c_args[0].clone();
        let disc = g
            .push_op_var(
                c,
                OpKind::FieldRead {
                    base: opt_c.clone(),
                    field: FieldDescriptor::new("__discriminant", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();

        let (some_t, some_args) = g.create_block_with_arg_vars(1);
        let some_opt = some_args[0].clone();
        let payload = g
            .push_op_var(
                some_t,
                OpKind::FieldRead {
                    base: some_opt.clone(),
                    field: FieldDescriptor::new("__pos_0", None),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        g.set_return(some_t, Some(payload));

        let none_t = g.create_block();
        g.push_op_var(
            none_t,
            OpKind::Abort {
                kind: UnknownKind::MacroStmt,
            },
            false,
        );

        g.set_goto(a, c, vec![opt.clone()]);
        g.block_mut(c).exitswitch = Some(ExitSwitch::Value(disc));
        g.block_mut(c).exits = vec![
            Link::new_mixed(
                Vec::new(),
                none_t,
                Some(ExitCase::Const(ConstValue::Int(0))),
            )
            .with_prevblock(c),
            Link::new_mixed(
                vec![LinkArg::Value(opt_c.clone())],
                some_t,
                Some(ExitCase::Const(ConstValue::Int(1))),
            )
            .with_prevblock(c),
        ];

        let rewritten = rewire_vec_pop_call_sites(&mut g, std::slice::from_ref(&opt));
        assert_eq!(rewritten, 1, "an inlined-unwrap Vec::pop must be rewritten");

        let last = g.blocks[a.0].operations.last().unwrap();
        assert!(is_vec_pop_marker_call(&last.kind));
        assert!(
            g.blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .all(|op| !is_residual_vec_pop_call(&op.kind)),
            "residual [vec, Vec, pop] must be gone"
        );
        assert!(g.blocks[a.0].exitswitch.is_none());
        let exits = &g.blocks[a.0].exits;
        assert_eq!(exits.len(), 1);
        assert!(exits[0].exitcase.is_none());
        assert_eq!(exits[0].target, some_t);
        assert!(
            exits
                .iter()
                .all(|link| link.exitcase != Some(indexerror_exitcase())),
            "inlined unwrap must not grow an IndexError link"
        );
        for exit in exits {
            assert_eq!(
                exit.args.len(),
                g.blocks[exit.target.0].inputargs.len(),
                "rewritten exit arg count must match target inputargs"
            );
        }
    }

    fn residual_pop_whose_result_is_read(graph: &FunctionGraph) -> Vec<(usize, OpKind)> {
        graph
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(bi, b)| {
                b.operations.iter().filter_map(move |op| {
                    let OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } = &op.kind
                    else {
                        return None;
                    };
                    if !matches!(
                        segments.as_slice(),
                        [a, b, c] if a == "vec" && b == "Vec" && c == "pop"
                    ) {
                        return None;
                    }
                    let Some(res) = op.result.as_ref() else {
                        return None;
                    };
                    let start = crate::model::BlockId(bi);
                    crate::front::checked_arith::var_read_in_reachable(graph, start, res)
                        .then(|| (bi, op.kind.clone()))
                })
            })
            .collect()
    }

    fn brief_kind(kind: &OpKind) -> String {
        match kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } => format!("Call({}) nargs={}", segments.join("::"), args.len()),
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                args,
                ..
            } => format!("Method({name}) nargs={}", args.len()),
            OpKind::FieldRead { field, .. } => format!("FieldRead({})", field.name),
            OpKind::FieldWrite { field, .. } => format!("FieldWrite({})", field.name),
            OpKind::UnaryOp { op, .. } => format!("Unary({op})"),
            OpKind::BinOp { op, .. } => format!("BinOp({op})"),
            other => format!("{other:?}")
                .split('(')
                .next()
                .unwrap_or("op")
                .to_string(),
        }
    }

    fn dump_pop_neighborhood(graph: &FunctionGraph) -> String {
        let mut out = String::new();
        for (bi, b) in graph.blocks.iter().enumerate() {
            for (oi, op) in b.operations.iter().enumerate() {
                let is_pop = match &op.kind {
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } => {
                        segments.last().map(String::as_str) == Some("pop")
                            || is_vec_pop_segments(segments)
                    }
                    OpKind::Call {
                        target: CallTarget::Method { name, .. },
                        ..
                    } => name == "pop",
                    _ => false,
                };
                if !is_pop {
                    continue;
                }
                let res_id = op.result.as_ref().map(|v| v.id());
                out.push_str(&format!(
                    "block {bi} op {oi}/{} result={res_id:?} last={} {}\n  switch={:?} n_exits={}\n",
                    b.operations.len(),
                    oi + 1 == b.operations.len(),
                    brief_kind(&op.kind),
                    b.exitswitch.as_ref().map(|s| format!("{s:?}")),
                    b.exits.len()
                ));
                for (ei, eop) in b.operations.iter().enumerate() {
                    out.push_str(&format!(
                        "  A[{ei}] res={:?} {}\n",
                        eop.result.as_ref().map(|v| v.id()),
                        brief_kind(&eop.kind)
                    ));
                }
                for (li, link) in b.exits.iter().enumerate() {
                    let t = link.target.0;
                    let arg_ids: Vec<_> = link
                        .args
                        .iter()
                        .map(|a| match a {
                            LinkArg::Value(v) => format!("v{}", v.id()),
                            LinkArg::Const(_) => "const".to_string(),
                        })
                        .collect();
                    let carries_res = res_id.is_some_and(|id| {
                        link.args
                            .iter()
                            .any(|a| matches!(a, LinkArg::Value(v) if v.id() == id))
                    });
                    out.push_str(&format!(
                        "  exit[{li}] -> {t} case={:?} carries_res={carries_res} args={arg_ids:?}\n",
                        link.exitcase
                    ));
                    if t >= graph.blocks.len() {
                        continue;
                    }
                    let succ = &graph.blocks[t];
                    let in_ids: Vec<_> = succ.inputargs.iter().map(|v| v.id()).collect();
                    out.push_str(&format!(
                        "    succ in={in_ids:?} switch={:?} n_ops={} n_exits={}\n",
                        succ.exitswitch.as_ref().map(|s| format!("{s:?}")),
                        succ.operations.len(),
                        succ.exits.len()
                    ));
                    for (si, sop) in succ.operations.iter().enumerate() {
                        out.push_str(&format!(
                            "    C[{si}] res={:?} {}\n",
                            sop.result.as_ref().map(|v| v.id()),
                            brief_kind(&sop.kind)
                        ));
                    }
                    for (sli, slink) in succ.exits.iter().enumerate() {
                        let sarg_ids: Vec<_> = slink
                            .args
                            .iter()
                            .map(|a| match a {
                                LinkArg::Value(v) => format!("v{}", v.id()),
                                LinkArg::Const(_) => "const".to_string(),
                            })
                            .collect();
                        out.push_str(&format!(
                            "    succ.exit[{sli}] -> {} case={:?} last_exc={} args={sarg_ids:?}\n",
                            slink.target.0,
                            slink.exitcase,
                            slink.last_exception.is_some(),
                        ));
                    }
                }
            }
        }
        out
    }

    /// The real `engine::_match` graph from the interpreter artefact
    /// (`context_stack.pop()` near the `MatchContext` resume). Hand-built
    /// diamonds already rewrite; this pins the Charon-lowered shape.
    #[test]
    fn rewrite_lifts_real_sre_engine_match_vec_pop() {
        let Some(llbc) = crate::test_support::load_ullbc_if_present(
            crate::runtime_names::artifacts::INTERPRETER_ULLBC,
        ) else {
            panic!("pyre-interpreter.ullbc is missing; run python3 scripts/extract-llbc.py");
        };

        let mut candidates: Vec<_> = llbc
            .iter_fun_decls()
            .filter(|fd| {
                fd.has_unstructured_body()
                    && fd.item_meta.name_path_str() == "rustpython_sre_engine::engine::_match"
            })
            .collect();
        if candidates.is_empty() {
            let nearby: Vec<_> = llbc
                .iter_fun_decls()
                .filter(|fd| fd.item_meta.name_path_str().contains("_match"))
                .map(|fd| {
                    format!(
                        "id={} body={} path={}",
                        fd.def_id,
                        fd.has_unstructured_body(),
                        fd.item_meta.name_path_str()
                    )
                })
                .collect();
            panic!("no rustpython_sre_engine::engine::_match body; nearby={nearby:?}");
        }
        candidates.sort_by_key(|fd| {
            let name = crate::front::mir::graph_name_of(llbc, fd);
            (!name.contains("Utf8Drive"), fd.def_id)
        });

        let mut lowered = 0usize;
        for fd in &candidates {
            let name = crate::front::mir::graph_name_of(llbc, fd);
            let graph = crate::test_support::lower_fun_decl_id_with_static_addrs(
                llbc,
                fd.def_id,
                crate::HostStaticAddrs::default(),
            )
            .unwrap_or_else(|err| panic!("lower {name} def_id={}: {err}", fd.def_id));

            let markers = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| is_vec_pop_marker_call(&op.kind))
                .count();
            let residual_read = residual_pop_whose_result_is_read(&graph);
            let residual_any: Vec<_> = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| is_residual_vec_pop_call(&op.kind))
                .map(|op| op.result.as_ref().map(|v| v.id()))
                .collect();
            assert!(
                markers >= 1 && residual_read.is_empty() && residual_any.is_empty(),
                "{name}: expected >=1 [__vec_pop] and no residual vec::Vec::pop; \
                 markers={markers} residual_read={residual_read:?} residual_any={residual_any:?}\n{}",
                dump_pop_neighborhood(&graph)
            );
            lowered += 1;
        }
        assert!(
            lowered >= 1,
            "expected at least one _match specialization to lower"
        );
    }

    /// The real `engine::<Impl>::pop` graph (`Marks::pop`:
    /// `self.marks_stack.pop().unwrap()`). Hand-built unwrap already
    /// rewrites; this pins the Charon-lowered nocheck shape.
    #[test]
    fn rewrite_lifts_real_sre_engine_marks_pop_unwrap() {
        let Some(llbc) = crate::test_support::load_ullbc_if_present(
            crate::runtime_names::artifacts::INTERPRETER_ULLBC,
        ) else {
            panic!("pyre-interpreter.ullbc is missing; run python3 scripts/extract-llbc.py");
        };

        let mut candidates: Vec<_> = llbc
            .iter_fun_decls()
            .filter(|fd| {
                fd.has_unstructured_body()
                    && fd.item_meta.name_path_str() == "rustpython_sre_engine::engine::<Impl>::pop"
            })
            .collect();
        if candidates.is_empty() {
            let nearby: Vec<_> = llbc
                .iter_fun_decls()
                .filter(|fd| {
                    let p = fd.item_meta.name_path_str();
                    p.contains("sre_engine") && p.contains("pop")
                })
                .map(|fd| {
                    format!(
                        "id={} body={} path={}",
                        fd.def_id,
                        fd.has_unstructured_body(),
                        fd.item_meta.name_path_str()
                    )
                })
                .collect();
            panic!("no rustpython_sre_engine::engine::<Impl>::pop body; nearby={nearby:?}");
        }
        candidates.sort_by_key(|fd| fd.def_id);

        let mut lowered = 0usize;
        for fd in &candidates {
            let name = crate::front::mir::graph_name_of(llbc, fd);
            let graph = crate::test_support::lower_fun_decl_id_with_static_addrs(
                llbc,
                fd.def_id,
                crate::HostStaticAddrs::default(),
            )
            .unwrap_or_else(|err| panic!("lower {name} def_id={}: {err}", fd.def_id));

            let markers = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| is_vec_pop_marker_call(&op.kind))
                .count();
            let residual_any: Vec<_> = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| is_residual_vec_pop_call(&op.kind))
                .map(|op| op.result.as_ref().map(|v| v.id()))
                .collect();
            let indexerror_on_pop = graph.blocks.iter().any(|b| {
                b.operations
                    .iter()
                    .any(|op| is_vec_pop_marker_call(&op.kind))
                    && b.exits
                        .iter()
                        .any(|link| link.exitcase == Some(indexerror_exitcase()))
            });
            assert!(
                markers == 1 && residual_any.is_empty() && !indexerror_on_pop,
                "{name}: expected 1 [__vec_pop], no residual vec::Vec::pop, no IndexError; \
                 markers={markers} residual_any={residual_any:?} indexerror={indexerror_on_pop}\n{}",
                dump_pop_neighborhood(&graph)
            );
            lowered += 1;
        }
        assert!(
            lowered >= 1,
            "expected at least one engine::<Impl>::pop body to lower"
        );
    }

    /// Production `FunctionDesc.cachedgraph` demand: `GraphBodyProvider`
    /// declares the funcobj with `LazyGraph::deferred`, and the first
    /// `lazy_graph().get()` runs `CrateLowering::build_decl_body` — the
    /// FunDecl lower `source_template` / `StoredBody::graph` use. The
    /// stand-alone `lower_fun_decl_id_with_static_addrs` path is a
    /// different entry (`LowerContext`).
    #[test]
    fn rewrite_lifts_lazy_source_lift_sre_engine_marks_pop_and_match() {
        let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
        if !std::path::Path::new(path).is_file() {
            panic!("{path} is missing; run python3 scripts/extract-llbc.py");
        }
        let llbc = majit_charon_reader::Llbc::load(path)
            .unwrap_or_else(|err| panic!("load {path}: {err}"));
        let mut match_ids: Vec<u64> = llbc
            .iter_fun_decls()
            .filter(|fd| {
                fd.has_unstructured_body()
                    && fd.item_meta.name_path_str() == "rustpython_sre_engine::engine::_match"
            })
            .map(|fd| fd.def_id)
            .collect();
        match_ids.sort_unstable();
        assert!(
            !match_ids.is_empty(),
            "no rustpython_sre_engine::engine::_match body"
        );

        let mut provider = crate::front::graph_body::GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            std::collections::HashMap::new(),
            crate::codewriter::call::FuncObjDeclarations::default(),
            Default::default(),
        );
        let program = provider.lower_named_for_test(llbc, &["pop", "_match"]);

        let demand = |name_path: &str| -> &crate::model::FunctionGraph {
            let src = provider.source_for_name_path(name_path).unwrap_or_else(|| {
                let names: Vec<_> = program
                    .functions
                    .iter()
                    .map(|f| format!("{}::{}", f.module_path, f.name))
                    .collect();
                panic!("no unique GraphBodySource for {name_path}; declared={names:?}")
            });
            let function = program
                .functions
                .iter()
                .find(|f| f.fun_decl_id == Some(src.def_id))
                .unwrap_or_else(|| panic!("{name_path}: declared funcobj missing def_id"));
            function
                .lazy_graph()
                .get()
                .unwrap_or_else(|| panic!("{name_path}: deferred source lift produced no graph"))
        };

        let pop_graph = demand("rustpython_sre_engine::engine::<Impl>::pop");
        let pop_markers = pop_graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter(|op| is_vec_pop_marker_call(&op.kind))
            .count();
        let pop_residual: Vec<_> = pop_graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter(|op| is_residual_vec_pop_call(&op.kind))
            .map(|op| op.result.as_ref().map(|v| v.id()))
            .collect();
        let pop_indexerror = pop_graph.blocks.iter().any(|b| {
            b.operations
                .iter()
                .any(|op| is_vec_pop_marker_call(&op.kind))
                && b.exits
                    .iter()
                    .any(|link| link.exitcase == Some(indexerror_exitcase()))
        });
        assert!(
            pop_markers == 1 && pop_residual.is_empty() && !pop_indexerror,
            "{}: lazy source lift expected 1 [__vec_pop], no residual vec::Vec::pop, no IndexError; \
             markers={pop_markers} residual={pop_residual:?} indexerror={pop_indexerror}\n{}",
            pop_graph.name,
            dump_pop_neighborhood(pop_graph)
        );

        // Generic `_match` is skipped by `admit_decl` (foreign template);
        // `GraphBodyProvider::build` still runs `build_decl_body`, the
        // FunDecl lower `lazy_graph().get` uses for a declared funcobj.
        let mut match_lowered = 0usize;
        for def_id in match_ids {
            let function = provider
                .build(crate::front::graph_body::GraphBodySource {
                    llbc_index: 0,
                    def_id,
                })
                .unwrap_or_else(|err| panic!("_match def_id={def_id}: {err}"));
            let graph = function
                .lazy_graph()
                .get()
                .unwrap_or_else(|| panic!("_match def_id={def_id}: build produced no graph"));
            let markers = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| is_vec_pop_marker_call(&op.kind))
                .count();
            let residual_read = residual_pop_whose_result_is_read(graph);
            let residual_any: Vec<_> = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| is_residual_vec_pop_call(&op.kind))
                .map(|op| op.result.as_ref().map(|v| v.id()))
                .collect();
            assert!(
                markers >= 1 && residual_read.is_empty() && residual_any.is_empty(),
                "{}: lazy source lift expected >=1 [__vec_pop] and no residual vec::Vec::pop; \
                 markers={markers} residual_read={residual_read:?} residual_any={residual_any:?}\n{}",
                graph.name,
                dump_pop_neighborhood(graph)
            );
            match_lowered += 1;
        }
        assert!(
            match_lowered >= 1,
            "lazy source lift: expected at least one _match body"
        );
    }

    /// The real `engine::<Impl>::pop_discard` graph (`Marks::pop_discard`:
    /// `self.marks_stack.pop();`) via the lazy `FunctionDesc.cachedgraph`
    /// source lift.  The discarded Option owns a `Vec` payload; its drop is
    /// erased, but the lowered graph still threads the Option on the pop
    /// block's goto into a successor inputarg nothing reads.
    #[test]
    fn rewrite_lifts_lazy_source_lift_sre_engine_marks_pop_discard() {
        let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
        if !std::path::Path::new(path).is_file() {
            panic!("{path} is missing; run python3 scripts/extract-llbc.py");
        }
        let llbc = majit_charon_reader::Llbc::load(path)
            .unwrap_or_else(|err| panic!("load {path}: {err}"));

        let mut provider = crate::front::graph_body::GraphBodyProvider::new(
            crate::HostStaticAddrs::default(),
            &[],
            std::collections::HashMap::new(),
            crate::codewriter::call::FuncObjDeclarations::default(),
            Default::default(),
        );
        let program = provider.lower_named_for_test(llbc, &["pop_discard"]);

        let name_path = "rustpython_sre_engine::engine::<Impl>::pop_discard";
        let src = provider.source_for_name_path(name_path).unwrap_or_else(|| {
            let names: Vec<_> = program
                .functions
                .iter()
                .map(|f| format!("{}::{}", f.module_path, f.name))
                .collect();
            panic!("no unique GraphBodySource for {name_path}; declared={names:?}")
        });
        let function = program
            .functions
            .iter()
            .find(|f| f.fun_decl_id == Some(src.def_id))
            .unwrap_or_else(|| panic!("{name_path}: declared funcobj missing def_id"));
        let graph = function
            .lazy_graph()
            .get()
            .unwrap_or_else(|| panic!("{name_path}: deferred source lift produced no graph"));

        let markers = graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter(|op| is_vec_pop_marker_call(&op.kind))
            .count();
        let residual: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .filter(|op| is_residual_vec_pop_call(&op.kind))
            .map(|op| op.result.as_ref().map(|v| v.id()))
            .collect();
        assert!(
            markers == 1 && residual.is_empty(),
            "{}: lazy source lift expected 1 [__vec_pop] and no residual vec::Vec::pop; \
             markers={markers} residual={residual:?}\n{}",
            graph.name,
            dump_pop_neighborhood(graph)
        );
    }
}
