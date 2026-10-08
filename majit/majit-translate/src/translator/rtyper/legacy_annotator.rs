//! Legacy annotation propagation pass — transitional cutover input.
//!
//! TODO(retire-legacy-annotator): ad-hoc `ValueType`-flat-enum annotator
//! with no upstream `rpython/` counterpart — the orthodox port is
//! [`crate::annotator::annrpython::RPythonAnnotator`] (`annrpython.py`),
//! which produces per-`Variable.annotation` `SomeValue` shells directly.
//!
//! This file remains because the cutover transitional path
//! ([`crate::translator::rtyper::cutover::dual_gate_check_with_registry`]
//! + [`crate::translator::rtyper::cutover::lift_callee_to_pygraph`]) and
//!   the Skip-fallback in
//!   [`crate::codewriter::codewriter::transform_graph_to_jitcode`]
//!   still drive this `annotate()` for its side-effect: populating each
//!   `Variable.annotation` cell via `setbinding_with`.  A
//!   follow-up retirement slice drops both consumers and this file
//!   together once the dual-gate Skip categories close.
//!
//! Propagates ValueType annotations through the graph by analyzing
//! each op's inputs and computing the output type. Scheduled blocks
//! run to fixpoint (`complete_pending_blocks`) when Block.inputargs
//! (Phi nodes) need widening.

use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use crate::annotator::annrpython::apply_renaming;
use crate::annotator::bookkeeper::{Bookkeeper, peel_one_pointer, peel_ref_instance_root};
use crate::annotator::classdesc::ClassDef;
use crate::annotator::description::DescEntry;
use crate::annotator::model::{
    ExitCaseKey, KnownTypeData, SomeBool, SomeInstance, SomeInteger, SomeNone, SomeObjectTrait,
    SomePtr, SomeString, SomeTypeOf, SomeValue, add_knowntypedata, s_none, s_uint, r#typeof,
};
use crate::codewriter::annotation_state::{somevalue_to_valuetype, valuetype_to_someshell};
use crate::codewriter::type_state::valuetype_to_concrete;
use crate::flowspace::model::{ConstValue, Constant, HostObject, Variable};
use crate::model::{
    CallTarget, ConcreteType, ExitCase, ExitSwitch, FunctionGraph, Link, LinkArg, OpKind,
    ValueType, VecFieldPart,
};
use crate::translator::rtyper::call_registry::{FunctionPathKey, local_crate_same_item_path};
use crate::translator::rtyper::error::TyperError;

enum Incoming {
    Flat(ValueType),
    Annotation(Rc<SomeValue>),
}

/// Annotator-owned record of which exits `flowin` followed
/// (`annrpython.py` `links_followed`). Per-block exit-index bitmap;
/// a block missing from `annotated` was never processed.
#[derive(Clone, Debug)]
pub struct LinksFollowed {
    annotated: Vec<bool>,
    followed: Vec<Vec<bool>>,
}

impl LinksFollowed {
    fn new(n: usize) -> Self {
        Self {
            annotated: vec![false; n],
            followed: vec![Vec::new(); n],
        }
    }

    fn record_followed(&mut self, idx: usize, indices: &[usize], n_exits: usize) {
        if self.followed[idx].len() < n_exits {
            self.followed[idx].resize(n_exits, false);
        }
        for &ei in indices {
            if ei < self.followed[idx].len() {
                self.followed[idx][ei] = true;
            }
        }
    }
}

/// Run annotation propagation to fixpoint, writing each binding
/// directly into the orthodox `Variable.annotation` cell
/// (`flowspace/model.py:Variable.annotation`).
///
/// RPython equivalent: `RPythonAnnotator.complete()` →
/// `complete_pending_blocks` — processes scheduled blocks until the
/// pending set is empty.  All bindings land on each
/// `Variable.annotation` cell; callers that want a flat
/// `ValueType` discriminator read via `read_binding` (tests) or
/// `somevalue_to_valuetype(&var.annotation.borrow())`
/// (production).
pub fn annotate(graph: &FunctionGraph) -> LinksFollowed {
    annotate_with_bookkeeper(graph, None)
}

/// Like [`annotate`], attaching a classed `SomeInstance` when a declared
/// `Ref(Some(root))` resolves through the per-translation bookkeeper
/// (`bookkeeper.py getuniqueclassdef`). `rclass.py getgcflavor` reads
/// `_alloc_flavor_` off that classdef.
pub fn annotate_with_bookkeeper(
    graph: &FunctionGraph,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> LinksFollowed {
    annotate_inner(graph, bookkeeper).unwrap_or_else(|e| panic!("{e}"))
}

fn annotate_inner(
    graph: &FunctionGraph,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<LinksFollowed, TyperError> {
    complete_pending_blocks(graph, bookkeeper).map_err(|e| {
        let text = e.to_string();
        if text.contains("UnionError:") {
            TyperError::message(format!("{}: {text}", graph.name))
        } else {
            e
        }
    })
}

fn complete_pending_blocks(
    graph: &FunctionGraph,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<LinksFollowed, TyperError> {
    // RPython parity: `annrpython.py:RPythonAnnotator.complete()`
    // (`annrpython.py typeof([v_last_exc_value])`) writes
    // exceptblock annotations only when a `follow_raise_link` actually
    // reaches the block — they stay `None` for unreachable exceptblocks.
    // No annotator-stage pre-seed runs here; the rtyper-equivalent
    // exception type/value concretetype seed is handled in
    // `legacy_resolve::resolve_types` (`rtyper.setup_block_entry` writes
    // `Signed` for `etype`, `GcRef` for `evalue` unconditionally at
    // rtyper time, not annotation time — `rpython/rtyper/rtyper.py:
    // setup_block_entry`).  Doing the seed at the annotation layer
    // here would clash with `setbinding`'s monotonicity assert when
    // partial real-rtyper `SomeInstance(...)` annotations are already
    // attached from a panicked walk.
    // `returnblock.inputargs[0]` deliberately stays unseeded here.
    // `set_return(_, None)` wires a `LinkArg::Const(Constant(None,
    // concretetype=Some(VOID)))` (model.rs:set_return) and the
    // rtyper-layer projection in
    // `legacy_resolve::link_arg_concrete_type` honours
    // `value.concretetype` to materialise `ConcreteType::Void` on the
    // returnblock inputarg, matching
    // `pairtype(Repr, NoneRepr).convert_from_to → inputconst(Void, None)`
    // (`rpython/rtyper/rnone.py`).  Pre-seeding `Ref` at annotation
    // stage would collapse a real `Float`/`Int` return into
    // `union_type(Ref, Float|Int) == Unknown`.

    let mut owned_bk: Option<Rc<Bookkeeper>> = None;

    // `annrpython.py RPythonAnnotator.complete_pending_blocks`: a block
    // is processed only when scheduled (`addpendingblock` /
    // `schedulependingblock`). Seed the startblock; a link target is
    // pushed when `follow_link` / `mergeinputargs` generalizes the
    // target's inputargs, or the target was never processed
    // (`block not in self.annotated`). `processblock` / `flowin` then
    // walk that block's ops and `block.exits`. Drain the pending set;
    // there is no sweep cap. Blocks never scheduled from the startblock
    // stay unannotated.
    let n = graph.blocks.len();
    let mut pending: VecDeque<usize> = VecDeque::new();
    let mut in_pending = vec![false; n];
    let mut links_followed = LinksFollowed::new(n);

    let start = graph.startblock.0;
    pending.push_back(start);
    in_pending[start] = true;
    // Same extra roots as `live_block_flags` / `clear_unreachable_blocks`:
    // a second start (`generated::*` / `eval_loop_jit` body) is live for
    // `setconcretetype` but has no predecessor from `startblock`.
    for root in crate::model::secondary_entry_roots(graph) {
        let idx = root.0;
        if !in_pending[idx] {
            pending.push_back(idx);
            in_pending[idx] = true;
        }
    }

    while let Some(idx) = pending.pop_front() {
        in_pending[idx] = false;
        links_followed.annotated[idx] = true;

        let block = &graph.blocks[idx];
        // Propagate annotations through ops in this block
        for op in &block.operations {
            if let Some(result) = op.result.as_ref() {
                let inferred = match &op.kind {
                    OpKind::ConstRefAddr(_)
                        if FunctionGraph::concretetype_of(result)
                            == crate::model::ConcreteType::Void =>
                    {
                        // Frozen PBC with no attributes:
                        // `rpbc.py SingleFrozenPBCRepr.lowleveltype = Void`.
                        ValueType::Void
                    }
                    _ => infer_op_type(&op.kind),
                };
                // `SomeObject.hint` returns `self` (unaryop.py), including
                // `SomeNone`. `same_as` keeps PBC / Bool / None; a
                // `SomeInteger` operand goes through
                // `integer_annotation_incoming` so a signedness-changing
                // `result_ty` is `r_uint` / `intmask` rather than identity
                // (`bind_array_view_len_in_block` still plants `same_as`
                // with `result_ty: Int`, same signedness, nonneg kept).
                let keep_operand = match &op.kind {
                    OpKind::Hint { value, .. } => read_binding_some(value),
                    OpKind::UnaryOp {
                        op: opname,
                        operand,
                        ..
                    } if opname == "same_as" => match read_binding_some(operand) {
                        Some(rc) if matches!(rc.as_ref(), SomeValue::Integer(_)) => None,
                        other => other,
                    },
                    _ => None,
                };
                let incoming = match keep_operand {
                    Some(rc)
                        if matches!(
                            rc.as_ref(),
                            SomeValue::PBC(_)
                                | SomeValue::Integer(_)
                                | SomeValue::Bool(_)
                                | SomeValue::None_(_)
                        ) =>
                    {
                        Incoming::Annotation(rc)
                    }
                    _ => typed_null_raw_incoming(bookkeeper, &op.kind)
                        .or_else(|| typed_null_fn_incoming(bookkeeper, &op.kind))
                        .or_else(|| classed_input_incoming(bookkeeper, result, &op.kind))
                        .or_else(|| freeze_fieldread_incoming(bookkeeper, result, &op.kind))
                        .or_else(|| someinstance_fieldread_incoming(bookkeeper, result, &op.kind))
                        .or_else(|| fn_const_incoming(bookkeeper, &op.kind))
                        .or_else(|| fn_ptr_annotation_incoming(bookkeeper, result, &op.kind))
                        .or_else(|| raw_ptr_annotation_incoming(result, &op.kind))
                        .or_else(|| type_someobject_incoming(&op.kind))
                        .or_else(|| jit_marker_none_incoming(&op.kind))
                        .or_else(|| bool_and_none_compare_incoming(&op.kind))
                        .or_else(|| option_payload_const_none_incoming(&op.kind))
                        .or_else(|| integer_annotation_incoming(&op.kind, bookkeeper))
                        .or_else(|| binop_integer_incoming(&op.kind))
                        .or_else(|| host_niche_string_field_incoming(&op.kind))
                        .unwrap_or(Incoming::Flat(inferred)),
                };
                if let Incoming::Annotation(sv) = &incoming
                    && matches!(sv.as_ref(), SomeValue::PBC(_))
                {
                    merge_some_pbc(result, sv.as_ref())?;
                } else {
                    merge_op_result(result, incoming, bookkeeper)?;
                }
            }
        }

        // Cross-block propagation: Link args → target inputargs, per
        // `follow_link` / `mergeinputargs` which iterate
        // `for link in block.exits` and union each `link.args[i]`
        // annotation into `link.target.inputargs[i]`.
        // `annrpython.py flowin` keeps `link.exitcase == s_exitswitch.const`
        // only when the switch is constant, so a marker `s_None` /
        // `SomeNone.bool_behavior` False never annotates the Some arm.
        let follow = constant_matching_exit_indices(&block.exitswitch, &block.exits);
        // `getattr(block.exitswitch.annotation, "knowntypedata", {})`.
        let (knowntypedata, int_keyed) = exitswitch_knowntypedata(&block.exitswitch);
        let n_exits = block.exits.len();
        // `if block.canraise: s_exception = self.get_exception(op)`, then
        // each exception link is followed with the part of `s_exception`
        // its class catches, and that part is taken out for the links
        // after it.
        //
        // `flowin`'s `except BlockedInference` arms are not ported here:
        // this pass annotates one graph at a time, so an input it was not
        // handed stays `Impossible` as "not known yet", not as "never
        // reached". Blocking on it (`consider_op`) would cut exits that the
        // interprocedural annotator in `annrpython.rs` follows; that
        // annotator owns BlockedInference.
        let mut s_exception = if block.canraise() {
            let bk = match bookkeeper {
                Some(bk) => bk.clone(),
                None => owned_bk
                    .get_or_insert_with(|| Rc::new(Bookkeeper::new()))
                    .clone(),
            };
            Some((
                crate::annotator::annrpython::exception_annotation(
                    &bk,
                    block.operations.last().and_then(legacy_can_only_throw),
                ),
                bk,
            ))
        } else {
            None
        };
        for ei in follow {
            let link = &graph.blocks[idx].exits[ei];
            let target = link.target.0;
            let link_changed = if let Some((s_exc, bk)) = s_exception.as_mut()
                && let Some(case) = link.exitcase.as_ref()
            {
                // `if s_exception == s_ImpossibleValue: break`.
                if matches!(s_exc, SomeValue::Impossible) {
                    break;
                }
                // `s_case = SomeInstance(self.bookkeeper.getuniqueclassdef(case))`.
                let s_case = SomeValue::Instance(SomeInstance::new(
                    Some(exitcase_classdef(case, bk)?),
                    false,
                    std::collections::BTreeMap::new(),
                ));
                let s_matching_exc = crate::annotator::model::intersection(s_exc, &s_case);
                *s_exc = crate::annotator::model::difference(s_exc, &s_case);
                if matches!(s_matching_exc, SomeValue::Impossible) {
                    continue;
                }
                follow_raise_link(
                    graph,
                    link,
                    Rc::new(s_matching_exc),
                    bookkeeper,
                    &mut owned_bk,
                )?
            } else if link_is_raise_like(link) {
                // A raise-shaped link out of a block whose switch is not
                // `LastException` names no `raising_op` to read the class
                // from.
                follow_raise_link(
                    graph,
                    link,
                    Rc::new(
                        shell_for(&ValueType::Ref(None), bookkeeper)
                            .expect("Ref(None) has the ref_fallback_instance shell"),
                    ),
                    bookkeeper,
                    &mut owned_bk,
                )?
            } else {
                // `constraints = knowntypedata.get(link.exitcase, {})`.
                let constraints = exitcase_key(link, int_keyed)
                    .and_then(|k| knowntypedata.get(&k))
                    .cloned()
                    .unwrap_or_default();
                // `follow_link` returns before `links_followed[link] = True`
                // when a constrained value is impossible.
                match follow_link(graph, link, &constraints, bookkeeper, &mut owned_bk)? {
                    Some(changed) => changed,
                    None => continue,
                }
            };
            links_followed.record_followed(idx, &[ei], n_exits);
            enqueue_pending(
                &mut pending,
                &mut in_pending,
                &links_followed.annotated,
                target,
                link_changed,
            );
        }
    }
    Ok(links_followed)
}

/// `transform.py transform_dead_code` after annotation: drop exits
/// `flowin` did not follow (`annrpython.py` `links_followed`), then
/// `exitswitch = None` when one exit remains. Newly unreachable
/// blocks lose their ops and exits (`cutoff_alwaysraising_block` when
/// no exit survives). Surviving exits are installed first; cutoff
/// then prepends the error link to those survivors.
pub(crate) fn transform_dead_code_after_annotate(
    graph: &mut FunctionGraph,
    followed: &mut LinksFollowed,
    bookkeeper: &Rc<Bookkeeper>,
) {
    let live_before = crate::translator::rtyper::legacy_resolve::live_block_flags(graph);
    let n = graph.blocks.len();
    for idx in 0..n {
        if idx >= followed.annotated.len() || !followed.annotated[idx] {
            continue;
        }
        let n_exits = graph.blocks[idx].exits.len();
        let remaining: Vec<Link> = {
            let bits = &followed.followed[idx];
            graph.blocks[idx]
                .exits
                .iter()
                .enumerate()
                .filter(|(i, _)| bits.get(*i).copied().unwrap_or(false))
                .map(|(_, link)| link.clone())
                .collect()
        };
        if remaining.len() == n_exits {
            continue;
        }
        let canraise = graph.blocks[idx].canraise();
        let cutoff_needed = remaining.is_empty()
            || (canraise && remaining.first().is_some_and(|l| l.exitcase.is_some()));
        let block_id = graph.blocks[idx].id;
        let n_remaining = remaining.len();
        graph.recloseblock(block_id, remaining);
        // Every surviving link was followed. The bits are per exit
        // index, so re-key them to the new exit vector; upstream's
        // `links_followed` holds the links themselves, which keeps a
        // second `transform_dead_code` from cutting a survivor.
        followed.followed[idx] = vec![true; n_remaining];
        if cutoff_needed {
            cutoff_alwaysraising_block_legacy(graph, idx, followed, bookkeeper);
        }
        if graph.blocks[idx].exits.len() == 1 {
            graph.blocks[idx].exitswitch = None;
            graph.blocks[idx].exits[0].exitcase = None;
            graph.blocks[idx].exits[0].llexitcase = None;
        }
    }
    let live_after = crate::translator::rtyper::legacy_resolve::live_block_flags(graph);
    for i in 0..graph.blocks.len() {
        if live_before[i] && !live_after[i] {
            let block = &mut graph.blocks[i];
            block.dead = true;
            block.operations.clear();
            block.exits.clear();
            block.exitswitch = None;
        }
    }
}

fn cutoff_alwaysraising_block_legacy(
    graph: &mut FunctionGraph,
    idx: usize,
    followed: &mut LinksFollowed,
    bookkeeper: &Rc<Bookkeeper>,
) {
    let n = graph.blocks[idx]
        .operations
        .iter()
        .position(|op| {
            op.result
                .as_ref()
                .is_some_and(|v| v.annotation.borrow().is_none())
        })
        .unwrap_or(graph.blocks[idx].operations.len());
    // `transform.py cutoff_alwaysraising_block`: annotated ops are a
    // prefix and unannotated ops the remaining suffix.
    assert!(
        n < graph.blocks[idx].operations.len(),
        "cutoff_alwaysraising_block: no failing op in {}",
        graph.name
    );
    // Upstream's annotation-stage ops always have a result variable
    // (Void included). Here a side-effect op may have none; the
    // annotation loop binds nothing for it and never stops at it, so
    // it cannot be the failing op and is part of the prefix.
    assert!(
        graph.blocks[idx].operations[..n].iter().all(|op| {
            op.result
                .as_ref()
                .is_none_or(|v| v.annotation.borrow().is_some())
        }),
        "cutoff_alwaysraising_block: annotated operations form a prefix"
    );
    assert!(
        graph.blocks[idx].operations[n + 1..].iter().all(|op| {
            op.result
                .as_ref()
                .is_none_or(|v| v.annotation.borrow().is_none())
        }),
        "cutoff_alwaysraising_block: unannotated operations form a suffix"
    );
    graph.blocks[idx].operations.truncate(n + 1);
    if let Some(result) = graph.blocks[idx].operations[n].result.as_ref() {
        *result.annotation.borrow_mut() =
            Some(Rc::new(crate::annotator::model::s_impossible_value()));
    }
    let errlink = assertionerror_errlink(graph);
    let rest = std::mem::take(&mut graph.blocks[idx].exits);
    let mut new_exits = Vec::with_capacity(rest.len() + 1);
    new_exits.push(errlink);
    new_exits.extend(rest);
    let block_id = graph.blocks[idx].id;
    graph.recloseblock(block_id, new_exits);
    if idx < followed.followed.len() {
        followed.followed[idx] = vec![true; graph.blocks[idx].exits.len()];
        followed.annotated[idx] = true;
    }

    // `transform.py cutoff_alwaysraising_block`: bind exceptblock
    // `etype`/`evalue` to `SomeTypeOf([evalue])` and
    // `SomeInstance(bookkeeper.getuniqueclassdef(Exception))`.
    let exceptblock = graph.exceptblock;
    let etype = graph.blocks[exceptblock.0].inputargs[0].clone();
    let evalue = graph.blocks[exceptblock.0].inputargs[1].clone();
    let evalue_rc = Rc::new(evalue.clone());
    let s_type = r#typeof(std::slice::from_ref(&evalue_rc));
    merge_binding(
        &etype,
        Incoming::Annotation(Rc::new(s_type)),
        Some(bookkeeper),
    )
    .expect("cutoff_alwaysraising_block: bind exceptblock etype");
    let exc_class = crate::flowspace::model::HOST_ENV
        .lookup_builtin("Exception")
        .expect("HOST_ENV missing builtin Exception");
    let exc_classdef = bookkeeper
        .getuniqueclassdef(&exc_class)
        .expect("cutoff_alwaysraising_block: getuniqueclassdef(Exception)");
    let s_value = SomeValue::Instance(SomeInstance::new(
        Some(exc_classdef),
        false,
        Default::default(),
    ));
    merge_binding(
        &evalue,
        Incoming::Annotation(Rc::new(s_value)),
        Some(bookkeeper),
    )
    .expect("cutoff_alwaysraising_block: bind exceptblock evalue");
    let assert_err = crate::flowspace::model::HOST_ENV
        .lookup_builtin("AssertionError")
        .expect("HOST_ENV missing builtin AssertionError");
    bookkeeper
        .getuniqueclassdef(&assert_err)
        .expect("cutoff_alwaysraising_block: getuniqueclassdef(AssertionError)");
}

fn assertionerror_errlink(graph: &FunctionGraph) -> Link {
    // `transform.py cutoff_alwaysraising_block`:
    // `getattr(graph, 'func', None)`.
    let func_repr = graph.funcobj_identity.as_deref().unwrap_or("None");
    let msg = format!("Call to {func_repr} should have raised an exception");
    let etype = LinkArg::from(ConstValue::builtin("AssertionError"));
    let cls = crate::flowspace::model::HOST_ENV
        .lookup_builtin("AssertionError")
        .expect("HOST_ENV missing builtin AssertionError");
    let instance = HostObject::new_instance(cls, vec![ConstValue::byte_str(msg)]);
    let evalue = LinkArg::from(ConstValue::HostObject(instance));
    Link::new_mixed(vec![etype, evalue], graph.exceptblock, None)
}

/// `schedulependingblock`: de-duplicated FIFO of block indices. Push
/// when `mergeinputargs` changed the target, or the target is not yet
/// in `annotated`.
fn enqueue_pending(
    pending: &mut VecDeque<usize>,
    in_pending: &mut [bool],
    annotated: &[bool],
    target: usize,
    bindings_changed: bool,
) {
    if !in_pending[target] && (bindings_changed || !annotated[target]) {
        in_pending[target] = true;
        pending.push_back(target);
    }
}

/// Read the legacy `ValueType` discriminator out of
/// `var.annotation`.  Returns `Unknown` when the slot is empty —
/// consistent with [`setbinding_with`]'s invariant (every non-`Unknown`
/// setbinding writes a paired shell; `Unknown` clears it). Kind
/// prediction (`getFrozenPBCRepr` → `SingleFrozenPBCRepr`) still maps
/// a single FrozenDesc `SomePBC` to `Void`.
fn read_binding(var: &Variable) -> ValueType {
    var.annotation
        .borrow()
        .as_ref()
        .map(|s| {
            if is_single_frozen_pbc(s.as_ref()) {
                // Register-kind prediction only: `getFrozenPBCRepr` →
                // `SingleFrozenPBCRepr` (`lowleveltype = Void`). The
                // annotation cell is still `SomePBC`, not BOTTOM.
                ValueType::Void
            } else if matches!(s.as_ref(), SomeValue::None_(_)) {
                // `SomeNone.rtyper_makerepr` is `NoneRepr` (`rnone.py`);
                // `NoneRepr.lowleveltype` is `Void`.
                ValueType::Void
            } else if is_str_family_shell(s.as_ref()) {
                // `somevalue_to_valuetype(SomeString)` is already `Str`.
                // `SomeChar` is `issubclass(tp, str)` (`bookkeeper.py`
                // `immutablevalue`); `rstr.py` has one string type.
                ValueType::Str
            } else {
                somevalue_to_valuetype(s)
            }
        })
        .unwrap_or(ValueType::Unknown)
}

/// Read the precise `SomeValue` shell out of `var.annotation`, or
/// `None` when the producer left the slot empty.
fn read_binding_some(var: &Variable) -> Option<Rc<SomeValue>> {
    var.annotation.borrow().clone()
}

/// Write a `ValueType` binding to `var.annotation` via the matching
/// `SomeValue` shell.  Doubles as the cfg(test) seed helper that
/// fixtures use to attach annotations directly to the orthodox
/// `Variable.annotation` cell.
///
/// RPython `RPythonAnnotator.setbinding(arg, s_value)`
/// (`annrpython.py`):
///
/// ```python
/// def setbinding(self, arg, s_value):
///     if arg in self.bindings:
///         assert s_value.contains(self.bindings[arg])
///     self.bindings[arg] = s_value
/// ```
///
/// The containment check enforces monotonicity (`s_new ⊇ s_old`); a
/// non-monotone re-binding is a producer-side error.  `ValueType::
/// Unknown` has no upstream annotation-stage counterpart; setting it
/// clears any stale shell so the downstream rtyper fails fast at
/// `bindingrepr` instead of silently bridging to `GcRef`.
#[cfg(test)]
pub(crate) fn setbinding(var: &Variable, ty: ValueType) {
    setbinding_with(var, ty, None);
}

/// `SomeValue` shell `setbinding` would write for `ty`. A classed
/// `Ref(Some(root))` is `SomeInstance(classdef)`, `can_be_None=False`
/// only for a non-null pointer spelling;
/// a str-family root is `SomeString` with `no_nul=False`
/// (`annotator/model.py` `SomeString.__init__` default); `Ref(None)` is
/// the classdef-less `ref_fallback_instance`.
fn shell_for(ty: &ValueType, bookkeeper: Option<&Rc<Bookkeeper>>) -> Option<SomeValue> {
    match ty {
        ValueType::Ref(Some(root))
            if crate::annotator::bookkeeper::is_gcref_type_spelling(root) =>
        {
            Some(crate::annotator::bookkeeper::gcref_ptr_annotation())
        }
        ValueType::Ref(Some(root)) if crate::front::mir::is_str_family_class_root(root) => {
            // `valuetype_to_someshell` shells this as `SomeString` with
            // `no_nul=False` (`SomeString.__init__` default); `no_nul`
            // needs `rlib/rstring.py` `assert_str0`. Interning a ClassDef
            // here would mint `SomeInstance(String)` that
            // `binaryop.py` `pairtype(SomeObject, SomeObject).union` cannot
            // join with `String::new()`.
            Some(crate::annotator::model::s_str())
        }
        ValueType::Ref(Some(root)) if leftover_input_is_payload_noneify_adt(root) => {
            // `Option<String>` noneifies to the payload string
            // (`model.py` `SomeObject.noneify`). Intern ClassDef of
            // the Option ADT is `unwrap_or_default` ∪ Str.
            if let Some(inner) = leftover_option_value_payload(root) {
                let inner_ty = if crate::front::mir::is_str_family_class_root(inner) {
                    ValueType::Str
                } else {
                    ValueType::Ref(Some(inner.to_string()))
                };
                return shell_for(&inner_ty, bookkeeper);
            }
            valuetype_to_someshell(ty)
        }
        ValueType::Ref(Some(root)) => {
            // `Box<T>` / `Option<Box<T>>` are `Ptr` to T
            // (`llannotation.py` `lltype_to_annotation`). `Option`
            // is `can_be_None` (`model.py` `SomeObject.noneify`).
            // A declared type is not a flowed annotation: a call result
            // or input typed `*mut T` reaches here as the bare root `T`
            // and can hold NULL, so only a non-null pointer spelling is
            // `can_be_None=False`. `unaryop.py SomeInstance.bool_behavior`
            // and `binaryop.py is__default` fold on that flag.
            let (peeled, option_niche) = peel_ref_instance_root(root);
            let can_be_none =
                option_niche || !crate::annotator::bookkeeper::spelling_is_nonnull_pointer(root);
            bookkeeper
                .and_then(|bk| {
                    bk.classdef_for_known_struct_root(&peeled)
                        .or_else(|| bk.classdef_for_known_struct_root(root))
                })
                .map(|classdef| {
                    SomeValue::Instance(SomeInstance::new(
                        Some(classdef),
                        can_be_none,
                        Default::default(),
                    ))
                })
                .or_else(|| match valuetype_to_someshell(ty)? {
                    // No ClassDef for the root: the classdef-less
                    // fallback keeps the same nullability.
                    SomeValue::Instance(inst) if inst.classdef.is_none() => Some(
                        SomeValue::Instance(SomeInstance::new(None, can_be_none, inst.flags)),
                    ),
                    shell => Some(shell),
                })
        }
        // The classdef-less `Ref` names no producer either, so it is
        // `can_be_None` for the same reason as a bare class root.
        ValueType::Ref(None) => Some(SomeValue::Instance(SomeInstance::new(
            None,
            true,
            Default::default(),
        ))),
        _ => valuetype_to_someshell(ty),
    }
}

fn setbinding_with(var: &Variable, ty: ValueType, bookkeeper: Option<&Rc<Bookkeeper>>) {
    let shell = shell_for(&ty, bookkeeper);
    if let Some(shell) = shell {
        let new_val = Rc::new(shell);
        let mut slot = var.annotation.borrow_mut();
        if let Some(existing) = slot.as_ref() {
            assert!(
                new_val.contains(existing.as_ref()),
                "legacy_annotator::setbinding: non-monotone re-binding at \
                 Variable {var:?}; new value {:?} does not contain previous \
                 value {:?} (annrpython.py:292)",
                new_val,
                existing.as_ref(),
            );
        }
        *slot = Some(new_val);
    } else {
        *var.annotation.borrow_mut() = None;
    }
}

/// Rewrite a declared `Ref(Some(root))` to the interned classdef name so
/// fixpoint rounds compare equal (`somevalue_to_valuetype` emits that
/// name). `rclass.py getgcflavor` keys off the classdef, not the front
/// leaf spelling. A str-family root is `Str` (`rstr.py` one string type;
/// `is_str_family_class_root`): incoming `Ref(Some("string::String"))`
/// must match a `Str` slot (`binaryop.py`
/// `pairtype(SomeString, SomeString).union`).
fn declared_ref_valuetype(ty: ValueType, bookkeeper: Option<&Rc<Bookkeeper>>) -> ValueType {
    match &ty {
        ValueType::Ref(Some(root)) if crate::front::mir::is_str_family_class_root(root) => {
            ValueType::Str
        }
        ValueType::Ref(Some(root)) if leftover_input_is_payload_noneify_adt(root) => {
            if let Some(inner) = leftover_option_value_payload(root) {
                let inner_ty = if crate::front::mir::is_str_family_class_root(inner) {
                    ValueType::Str
                } else {
                    ValueType::Ref(Some(inner.to_string()))
                };
                return declared_ref_valuetype(inner_ty, bookkeeper);
            }
            ty
        }
        ValueType::Ref(Some(root)) => {
            let (peeled, _) = peel_ref_instance_root(root);
            if let Some(cd) = bookkeeper.and_then(|bk| {
                bk.classdef_for_known_struct_root(&peeled)
                    .or_else(|| bk.classdef_for_known_struct_root(root))
            }) {
                ValueType::Ref(Some(cd.borrow().name.clone()))
            } else {
                ty
            }
        }
        _ => ty,
    }
}

fn link_is_raise_like(link: &Link) -> bool {
    link.last_exception.is_some() && link.last_exc_value.is_some()
}

/// `ExtEnterLeaveMarker.compute_result_annotation` (`rlib/jit.py`,
/// `jit_merge_point` and `can_enter_jit`) and
/// `ExtLoopHeader.compute_result_annotation` (`loop_header`) are
/// `s_None`. Bound methods are registered per driver
/// (`JitDriver._make_extregistryentries`); a marker name on an
/// unregistered receiver is not a marker.
fn jit_marker_none_incoming(kind: &OpKind) -> Option<Incoming> {
    let OpKind::Call { target, .. } = kind else {
        return None;
    };
    crate::codewriter::jtransform::jit_marker_key_from_target(
        target,
        &crate::codewriter::jtransform::default_jitdriver_receiver_roots(),
    )
    .map(|_| Incoming::Annotation(Rc::new(s_none())))
}

fn operand_is_s_none(var: &Variable) -> bool {
    matches!(read_binding_some(var).as_deref(), Some(SomeValue::None_(_)))
}

fn constant_somebool(value: bool) -> SomeValue {
    let mut s = SomeBool::new();
    s.base.const_box = Some(Constant::new(ConstValue::Bool(value)));
    SomeValue::Bool(s)
}

fn constant_bool_incoming(value: bool) -> Incoming {
    Incoming::Annotation(Rc::new(constant_somebool(value)))
}

/// `unaryop.py SomeNone.bool_behavior` / `rnone.py NoneRepr.rtype_bool`
/// is `Constant(False)`; `rtype_is_None` of `none_repr` is
/// `Constant(True)`. `binaryop.py is__default` sets
/// `r.const = obj1.const is obj2.const` when both operands are constants,
/// and `False` when one is the `None` constant and the other cannot be
/// None. `SomeInstance.bool_behavior` / `SomePBC.bool_behavior` set
/// `True` when the operand cannot be None. `rbool.py BoolRepr.rtype_bool`
/// is identity on a `SomeBool`.
fn bool_and_none_compare_incoming(kind: &OpKind) -> Option<Incoming> {
    match kind {
        OpKind::UnaryOp { op, operand, .. }
            if matches!(
                op.as_str(),
                "bool" | "ptr_nonzero" | "int_is_true" | "ptr_iszero" | "int_is_zero"
            ) && operand_is_s_none(operand) =>
        {
            let none_is_zero = matches!(op.as_str(), "ptr_iszero" | "int_is_zero");
            Some(constant_bool_incoming(none_is_zero))
        }
        OpKind::UnaryOp { op, operand, .. } if op == "bool" => {
            let sv = read_binding_some(operand)?;
            if sv.is_immutable_constant()
                && let Some(c) = sv.const_()
                && let Some(truthy) = c.truthy()
            {
                return Some(constant_bool_incoming(truthy));
            }
            match sv.as_ref() {
                SomeValue::Bool(_) => Some(Incoming::Annotation(sv)),
                SomeValue::Instance(_) | SomeValue::PBC(_) => Some(Incoming::Annotation(Rc::new(
                    bool_someobject(operand, sv.as_ref()),
                ))),
                _ => None,
            }
        }
        OpKind::BinOp { op, lhs, rhs, .. } if op == "is_" => {
            let s1 = read_binding_some(lhs)?;
            let s2 = read_binding_some(rhs)?;
            let is_none = |s: &SomeValue| matches!(s.const_(), Some(ConstValue::None));
            let mut r = SomeBool::new();
            if s2.is_constant() {
                if s1.is_constant()
                    && let (Some(c1), Some(c2)) = (s1.const_(), s2.const_())
                    && let Some(same) = identity_is_fold(c1, c2)
                {
                    r.base.const_box = Some(Constant::new(ConstValue::Bool(same)));
                }
                if is_none(&s2) && none_identity_is_decided(&s1) && !s1.can_be_none() {
                    r.base.const_box = Some(Constant::new(ConstValue::Bool(false)));
                }
            } else if s1.is_constant()
                && is_none(&s1)
                && none_identity_is_decided(&s2)
                && !s2.can_be_none()
            {
                r.base.const_box = Some(Constant::new(ConstValue::Bool(false)));
            }
            let decided =
                |s: &SomeValue| none_identity_is_decided(s) || matches!(s, SomeValue::None_(_));
            if decided(&s1) && decided(&s2) {
                let mut knowntypedata = KnownTypeData::new();
                is_bind(&mut knowntypedata, &s2, lhs, &s1);
                is_bind(&mut knowntypedata, &s1, rhs, &s2);
                r.set_knowntypedata(knowntypedata);
            } else if r.base.const_box.is_none() {
                return None;
            }
            Some(Incoming::Annotation(Rc::new(SomeValue::Bool(r))))
        }
        OpKind::FieldRead { field, base, .. }
            if field.name == "__discriminant" && operand_is_s_none(base) =>
        {
            Some(constant_int_incoming(0))
        }
        _ => None,
    }
}

/// Operand whose `can_be_none()` decides `is__default`'s None fold here.
/// `SomeInstance` / `SomePBC` carry the flag from the producer (an
/// `Option` niche, a raw pointer spelling, `noneify`). A `SomeString`
/// shell comes from a declared `ValueType::Str`, which cannot say
/// whether the storage pointer behind it is NULL, and a `SomePtr` operand
/// is the front end's spelling of `p.is_null()`: `rnone.py
/// rtype_is_None` lowers it to `ptr_iszero`, a NULL test, while
/// `SomePtr.can_be_none()` (`llannotation.py`) only says the value is
/// never the Python `None`. `annrpython.py consider_op` blocks before an
/// op sees a `SomeImpossibleValue` argument.
fn none_identity_is_decided(s: &SomeValue) -> bool {
    matches!(s, SomeValue::Instance(_) | SomeValue::PBC(_))
}

/// `unaryop.py bool_SomeObject` on a `SomeInstance` / `SomePBC`:
/// `bool_behavior` sets `True` when the operand cannot be None, and the
/// true branch knows the operand is `nonnoneify()`d.
fn bool_someobject(obj: &Variable, s_obj: &SomeValue) -> SomeValue {
    let mut r = SomeBool::new();
    if !s_obj.can_be_none() {
        r.base.const_box = Some(Constant::new(ConstValue::Bool(true)));
    }
    let s_nonnone_obj = if s_obj.can_be_none() {
        s_obj.nonnoneify()
    } else {
        s_obj.clone()
    };
    let mut knowntypedata = KnownTypeData::new();
    add_knowntypedata(
        &mut knowntypedata,
        ExitCaseKey::Bool(true),
        &[Rc::new(obj.clone())],
        s_nonnone_obj,
    );
    r.set_knowntypedata(knowntypedata);
    SomeValue::Bool(r)
}

/// `binaryop.py is__default` `bind(src_obj, tgt_obj)`: on the true branch
/// `tgt_obj` is `s_src`; on the false branch it is `s_tgt`, `nonnoneify()`d
/// when `src_obj` is the `None` constant. The `is_type_of` clause, the only
/// reader of `src_obj` itself, needs a `SomeTypeOf` target, which
/// `none_identity_is_decided` operands are not.
fn is_bind(
    knowntypedata: &mut KnownTypeData,
    s_src: &SomeValue,
    tgt_obj: &Variable,
    s_tgt: &SomeValue,
) {
    let tgt = [Rc::new(tgt_obj.clone())];
    add_knowntypedata(knowntypedata, ExitCaseKey::Bool(true), &tgt, s_src.clone());
    let s_nonnone = if s_src.is_constant()
        && matches!(s_src.const_(), Some(ConstValue::None))
        && s_tgt.can_be_none()
    {
        s_tgt.nonnoneify()
    } else {
        s_tgt.clone()
    };
    add_knowntypedata(knowntypedata, ExitCaseKey::Bool(false), &tgt, s_nonnone);
}

/// `binaryop.py is__default` computes `s_obj1.const is s_obj2.const`
/// for any two constants. `ConstValue` does not record object identity
/// for ints or strings, so the fold is skipped for those; both `None`,
/// exactly one `None` against a non-None constant, two bools, and both
/// `HostObject` constants remain decidable.
fn identity_is_fold(c1: &ConstValue, c2: &ConstValue) -> Option<bool> {
    match (c1, c2) {
        (ConstValue::None, ConstValue::None) => Some(true),
        (ConstValue::None, _) | (_, ConstValue::None) => Some(false),
        // `True` and `False` are singletons, distinct from every int.
        (ConstValue::Bool(a), ConstValue::Bool(b)) => Some(a == b),
        (ConstValue::Bool(_), c) | (c, ConstValue::Bool(_))
            if matches!(
                c,
                ConstValue::Int(_)
                    | ConstValue::UInt(_)
                    | ConstValue::Int128(_)
                    | ConstValue::UInt128(_)
                    | ConstValue::Long(_)
            ) =>
        {
            Some(false)
        }
        (ConstValue::HostObject(a), ConstValue::HostObject(b)) => Some(a == b),
        _ => None,
    }
}

fn constant_int_incoming(n: i64) -> Incoming {
    let mut s = SomeInteger::new(n >= 0, false);
    s.base.const_box = Some(Constant::new(ConstValue::Int(n)));
    Incoming::Annotation(Rc::new(SomeValue::Integer(s)))
}

fn exitswitch_constant(exitswitch: &Option<ExitSwitch>) -> Option<ConstValue> {
    let ExitSwitch::Value(v) = exitswitch.as_ref()? else {
        return None;
    };
    let ann = read_binding_some(v)?;
    if !ann.is_constant() {
        return None;
    }
    ann.const_().cloned()
}

fn switch_link_is_default(link: &Link) -> bool {
    match &link.exitcase {
        Some(ExitCase::Const(v)) if v.string_eq("default") => true,
        _ => link
            .llexitcase
            .as_ref()
            .is_some_and(|v| v.string_eq("default")),
    }
}

fn is_boolean_switch(exits: &[Link]) -> bool {
    exits.len() == 2
        && matches!(&exits[0].exitcase, Some(ExitCase::Bool(false)))
        && matches!(&exits[1].exitcase, Some(ExitCase::Bool(true)))
}

fn link_matches_switch_constant(link: &Link, c: &ConstValue) -> bool {
    if link.llexitcase.as_ref().is_some_and(|ll| ll.python_eq(c)) {
        return true;
    }
    match &link.exitcase {
        Some(ExitCase::Bool(b)) => ConstValue::Bool(*b).python_eq(c),
        Some(ExitCase::Const(v)) => v.python_eq(c),
        _ => false,
    }
}

/// `annrpython.py flowin`: when `block.exitswitch` is a constant, keep
/// `link.exitcase == s_exitswitch.const` (plus raise-like links). A
/// non-boolean switch whose constant matches no case still takes the
/// last `'default'` arm.
fn constant_matching_exit_indices(exitswitch: &Option<ExitSwitch>, exits: &[Link]) -> Vec<usize> {
    let Some(c) = exitswitch_constant(exitswitch) else {
        return (0..exits.len()).collect();
    };
    let mut taken = Vec::new();
    let mut saw_data = false;
    for (i, link) in exits.iter().enumerate() {
        if link_is_raise_like(link) {
            taken.push(i);
            continue;
        }
        if link_matches_switch_constant(link, &c) {
            taken.push(i);
            saw_data = true;
        }
    }
    if saw_data {
        return taken;
    }
    if !is_boolean_switch(exits)
        && let Some(last) = exits.len().checked_sub(1)
        && switch_link_is_default(&exits[last])
        && !taken.contains(&last)
    {
        taken.push(last);
    }
    taken
}

/// `annrpython.py follow_link` / `follow_raise_link` `renaming`:
/// `for v_out, v_input in zip(link.args, link.target.inputargs):
///      renaming[v_out].append(v_input)`.
/// Only `LinkArg::Value` sources contribute; constants are absent.
/// Keys use the same `Rc<Variable>` identity as [`typeof_last_exc_value`].
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn link_renaming(graph: &FunctionGraph, link: &Link) -> HashMap<Rc<Variable>, Vec<Rc<Variable>>> {
    let target_block = graph.block(link.target);
    let mut renaming: HashMap<Rc<Variable>, Vec<Rc<Variable>>> = HashMap::new();
    for (src, dst) in link.args.iter().zip(target_block.inputargs.iter()) {
        let LinkArg::Value(v_out) = src else {
            continue;
        };
        renaming
            .entry(Rc::new(v_out.clone()))
            .or_default()
            .push(Rc::new(dst.clone()));
    }
    renaming
}

/// Live source annotation that `apply_renaming` rewrites: `SomeTypeOf`
/// or a `SomeBool` carrying `knowntypedata`.
fn link_arg_renaming_source(src: &LinkArg) -> Option<SomeValue> {
    let LinkArg::Value(var) = src else {
        return None;
    };
    let ann = read_binding_some(var)?;
    match ann.as_ref() {
        SomeValue::TypeOf(_) => Some(ann.as_ref().clone()),
        SomeValue::Bool(b) if b.knowntypedata.is_some() => Some(ann.as_ref().clone()),
        _ => None,
    }
}

/// `annrpython.py flowin`: `knowntypedata` of the exitswitch binding,
/// plus whether it keys by case constant (an integer discriminant) rather
/// than by truth value.
fn exitswitch_knowntypedata(exitswitch: &Option<ExitSwitch>) -> (KnownTypeData, bool) {
    let Some(ExitSwitch::Value(v)) = exitswitch else {
        return (KnownTypeData::new(), false);
    };
    let Some(ann) = read_binding_some(v) else {
        return (KnownTypeData::new(), false);
    };
    let int_keyed = matches!(ann.as_ref(), SomeValue::Integer(_));
    (ann.knowntypedata().cloned().unwrap_or_default(), int_keyed)
}

/// `knowntypedata.get(link.exitcase, {})`: the dict key is the exitcase
/// value under Python equality, so `True`, `1` and `r_uint(1)` collide
/// while `2` matches neither `True` nor `False`. A bool switch's table is
/// keyed by truth, an integer discriminant's by the case constant.
fn exitcase_key(link: &Link, int_keyed: bool) -> Option<ExitCaseKey> {
    let n: i128 = match link.exitcase.as_ref()? {
        ExitCase::Bool(b) => i128::from(*b),
        ExitCase::Const(ConstValue::Bool(b)) => i128::from(*b),
        ExitCase::Const(ConstValue::Int(i)) => i128::from(*i),
        ExitCase::Const(ConstValue::UInt(i)) => i128::from(*i),
        ExitCase::Const(ConstValue::Int128(i)) => *i,
        ExitCase::Const(ConstValue::UInt128(i)) => i128::try_from(*i).ok()?,
        _ => return None,
    };
    if int_keyed {
        return Some(ExitCaseKey::Int(n));
    }
    match n {
        0 => Some(ExitCaseKey::Bool(false)),
        1 => Some(ExitCaseKey::Bool(true)),
        _ => None,
    }
}

/// `annrpython.py follow_link`: a link arg named in `constraints` passes
/// `pair(s_out, s_constraint).improve()`; a link that would pass
/// `s_ImpossibleValue` is ignored (`None`), so it is never recorded in
/// `links_followed` and its target is not scheduled from here.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn follow_link(
    graph: &FunctionGraph,
    link: &Link,
    constraints: &HashMap<Rc<Variable>, SomeValue>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
    owned_bk: &mut Option<Rc<Bookkeeper>>,
) -> Result<Option<bool>, TyperError> {
    let renaming = link_renaming(graph, link);
    let target_block = graph.block(link.target);
    // `s_out = pair(s_out, s_constraint).improve()` for every arg first:
    // `ignore_link` drops the whole link before any input is merged.
    let mut improved: Vec<Option<SomeValue>> = Vec::with_capacity(link.args.len());
    for src in &link.args {
        let constrained = match src {
            LinkArg::Value(v) => constraints
                .get(&Rc::new(v.clone()))
                .and_then(|s_constraint| {
                    read_binding_some(v)
                        .map(|s_out| crate::annotator::binaryop::improve(&s_out, s_constraint))
                }),
            LinkArg::Const(_) => None,
        };
        if matches!(constrained, Some(SomeValue::Impossible)) {
            return Ok(None);
        }
        improved.push(constrained);
    }
    let mut changed = false;
    for ((dst, src), constrained) in target_block
        .inputargs
        .iter()
        .zip(link.args.iter())
        .zip(improved)
    {
        if let Some(s_out) = constrained {
            let s_out = apply_renaming(s_out, &renaming);
            changed |= if matches!(s_out, SomeValue::PBC(_))
                || matches!(read_binding_some(dst).as_deref(), Some(SomeValue::PBC(_)))
            {
                merge_some_pbc(dst, &s_out)?
            } else {
                merge_binding(dst, Incoming::Annotation(Rc::new(s_out)), bookkeeper)?
            };
        } else if let Some(s_out) = link_arg_renaming_source(src) {
            let s_out = apply_renaming(s_out, &renaming);
            changed |= merge_binding(dst, Incoming::Annotation(Rc::new(s_out)), bookkeeper)?;
        } else {
            changed |= bind_link_arg(dst, src, bookkeeper, owned_bk)?;
        }
    }
    Ok(Some(changed))
}

/// `HLOperation.get_can_only_throw` of a block's `raising_op`: a unary
/// or binary operation dispatches on its operands' annotations; a call
/// (`simple_call`) and every other operation carry no `can_only_throw`.
fn legacy_can_only_throw(
    op: &crate::model::SpaceOperation,
) -> Option<Vec<crate::flowspace::operation::BuiltinException>> {
    let (opname, operands): (&str, Vec<&Variable>) = match &op.kind {
        OpKind::BinOp { op, lhs, rhs, .. } => (op, vec![lhs, rhs]),
        OpKind::UnaryOp { op, operand, .. } => (op, vec![operand]),
        _ => return None,
    };
    let kind = crate::flowspace::operation::OpKind::from_opname(opname)?;
    let args_s: Vec<SomeValue> = operands
        .into_iter()
        .filter_map(|v| read_binding_some(v).map(|s| s.as_ref().clone()))
        .collect();
    crate::flowspace::operation::can_only_throw_of(kind, &args_s)
}

/// The class object `guessexception` stores as `exitcase` / `Constant(case)`.
fn exitcase_class_host(case: &ExitCase, bk: &Rc<Bookkeeper>) -> Result<HostObject, TyperError> {
    match case {
        ExitCase::Const(ConstValue::HostObject(obj)) => Ok(obj.clone()),
        ExitCase::ErrorCarrier => bk.exception_carrier_class().ok_or_else(|| {
            TyperError::message("ExitCase::ErrorCarrier on a pipeline that named no error carrier")
        }),
        ExitCase::ExceptionClass(class) => Ok(class.host_object()),
        other => Err(TyperError::message(format!(
            "canraise link exitcase must be an exception class, got {other:?}"
        ))),
    }
}

/// `self.bookkeeper.getuniqueclassdef(case)` for a canraise link's
/// exitcase: a host exception class, the error carrier's class, or an
/// RPython exception class.
fn exitcase_classdef(
    case: &ExitCase,
    bk: &Rc<Bookkeeper>,
) -> Result<Rc<std::cell::RefCell<ClassDef>>, TyperError> {
    let host = exitcase_class_host(case, bk)?;
    bk.getuniqueclassdef(&host)
        .map_err(|e| TyperError::message(format!("getuniqueclassdef({host:?}): {e:?}")))
}

/// `annrpython.py follow_raise_link`: `typeof([v_last_exc_value])`
/// (`model.py typeof` / `unaryop.py type_SomeObject`). Empty args yield
/// `SomeType()`. Source-side `setbinding` only; dest uses
/// `typeof(renaming[v_last_exc_value])`.
fn typeof_last_exc_value(link: &Link) -> Rc<SomeValue> {
    let vars: Vec<Rc<Variable>> = link
        .last_exc_value
        .as_ref()
        .and_then(LinkArg::as_variable)
        .map(|v| vec![Rc::new(v.clone())])
        .unwrap_or_default();
    Rc::new(crate::annotator::model::r#typeof(&vars))
}

/// `annrpython.py follow_raise_link`: dest `s_out = typeof(renaming[v_last_exc_value])`
/// plus the `v_last_exc_type` const rule.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn raise_link_dest_etype(
    link: &Link,
    renaming: &HashMap<Rc<Variable>, Vec<Rc<Variable>>>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<SomeValue, TyperError> {
    let renamed: Vec<Rc<Variable>> = link
        .last_exc_value
        .as_ref()
        .and_then(LinkArg::as_variable)
        .and_then(|v| renaming.get(&Rc::new(v.clone())).cloned())
        .unwrap_or_default();
    let mut s_out = r#typeof(&renamed);
    match link.last_exception.as_ref() {
        Some(LinkArg::Const(c)) => {
            let c = resolve_last_exception_const(c, link.exitcase.as_ref(), bookkeeper)?;
            s_out.set_const_box(c);
        }
        Some(LinkArg::Value(v)) => {
            if let Some(ann) = read_binding_some(v)
                && ann.is_constant()
                && let Some(val) = ann.const_()
            {
                s_out.set_const_box(crate::flowspace::model::Constant::new(val.clone()));
            }
        }
        None => {}
    }
    Ok(s_out)
}

/// `Constant(case)` for the carrier class is the same object
/// [`exitcase_class_host`] returns for [`ExitCase::ErrorCarrier`].
fn resolve_last_exception_const(
    c: &Constant,
    exitcase: Option<&ExitCase>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<Constant, TyperError> {
    if !matches!(c.value, ConstValue::ErrorCarrierClass) {
        return Ok(c.clone());
    }
    let host = exitcase_class_host(
        exitcase.ok_or_else(|| {
            TyperError::message("ErrorCarrierClass last_exception without an exitcase")
        })?,
        bookkeeper.ok_or_else(|| {
            TyperError::message("ExitCase::ErrorCarrier on a pipeline that named no error carrier")
        })?,
    )?;
    Ok(Constant::new(ConstValue::HostObject(host)))
}

/// `annrpython.py setbinding(arg, s_value)`: the new annotation replaces the
/// old one, which it must contain. Reports whether the binding changed.
fn setbinding_annotation(var: &Variable, s_value: Rc<SomeValue>) -> bool {
    let mut slot = var.annotation.borrow_mut();
    if let Some(existing) = slot.as_ref() {
        if existing == &s_value {
            return false;
        }
        assert!(
            s_value.contains(existing.as_ref()),
            "legacy_annotator::setbinding: non-monotone re-binding at \
             Variable {var:?}; new value {:?} does not contain previous \
             value {:?}",
            s_value,
            existing.as_ref(),
        );
    }
    *slot = Some(s_value);
    true
}

/// `annrpython.py follow_raise_link(graph, link, s_last_exc_value)`:
/// `setbinding(v_last_exc_value, s_last_exc_value)`, the part of the
/// raising op's `get_exception` this link's class catches.
fn follow_raise_link(
    graph: &FunctionGraph,
    link: &Link,
    s_last_exc_value: Rc<SomeValue>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
    owned_bk: &mut Option<Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    let mut changed = false;
    if let Some(value) = link.last_exc_value.as_ref().and_then(|a| a.as_variable()) {
        changed |= setbinding_annotation(value, s_last_exc_value);
    }
    if let Some(value) = link.last_exception.as_ref().and_then(|a| a.as_variable()) {
        // `setbinding(v_last_exc_type, typeof([v_last_exc_value]))`.
        changed |= setbinding_annotation(value, typeof_last_exc_value(link));
    }

    let renaming = link_renaming(graph, link);
    let target_block = graph.block(link.target);
    for (dst, src) in target_block.inputargs.iter().zip(link.args.iter()) {
        let incoming = if Some(src) == link.last_exception.as_ref() {
            // `s_out = typeof(renaming[v_last_exc_value])` names dest
            // exceptblock value inputargs.
            Incoming::Annotation(Rc::new(raise_link_dest_etype(
                link,
                &renaming,
                bookkeeper.or(owned_bk.as_ref()),
            )?))
        } else if let Some(s_out) = link_arg_renaming_source(src) {
            let s_out = apply_renaming(s_out, &renaming);
            changed |= merge_binding(dst, Incoming::Annotation(Rc::new(s_out)), bookkeeper)?;
            continue;
        } else {
            changed |= bind_link_arg(dst, src, bookkeeper, owned_bk)?;
            continue;
        };
        changed |= merge_binding(dst, incoming, bookkeeper)?;
    }
    Ok(changed)
}

/// `annrpython.py follow_link` / `mergeinputargs`: a constant takes
/// `bookkeeper.immutablevalue(v_out.value)` and a variable its own
/// annotation, then the two are unioned. A bare `Repr` constant is a frozen
/// PBC (`SomePBC`). A `SomePBC` on either side of a link (the variable's
/// annotation, or a dest already `SomePBC`) unions through
/// `merge_some_pbc`; a non-Repr constant arriving at a `SomePBC` dest is
/// first `immutablevalue`'d. `getFrozenPBCRepr` must stay
/// `SingleFrozenPBCRepr`. Every other source merges through
/// `merge_binding`.
fn bind_link_arg(
    dst: &Variable,
    src: &LinkArg,
    bookkeeper: Option<&Rc<Bookkeeper>>,
    owned_bk: &mut Option<Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    match src {
        LinkArg::Const(c) if matches!(&c.value, ConstValue::Repr(_)) => {
            let bk = match bookkeeper {
                Some(bk) => bk,
                None => owned_bk.get_or_insert_with(|| Rc::new(Bookkeeper::new())),
            };
            return merge_frozen_repr_annotation(dst, &c.value, bk);
        }
        LinkArg::Const(c) if matches!(&c.value, ConstValue::HostObject(h) if h.is_class()) => {
            // `bookkeeper.py immutablevalue` `tp is type` → `SomeConstantType`
            // (`SomePBC` of a ClassDesc). `set_raise` / `set_raise_implicit`
            // put that class Constant on exceptblock slot 0; a flat
            // `const_value_type` `Ref(None)` would shell as `SomeInstance`.
            let bk = match bookkeeper {
                Some(bk) => bk,
                None => owned_bk.get_or_insert_with(|| Rc::new(Bookkeeper::new())),
            };
            let incoming = bk
                .immutablevalue(&c.value)
                .map_err(|e| TyperError::message(e.to_string()))?;
            return merge_binding(dst, Incoming::Annotation(Rc::new(incoming)), Some(bk));
        }
        LinkArg::Value(var) => {
            let var_ann = read_binding_some(var);
            let dst_is_pbc = matches!(read_binding_some(dst).as_deref(), Some(SomeValue::PBC(_)));
            if var_ann.is_none() && dst_is_pbc {
                return Ok(false);
            }
            if let Some(incoming) = var_ann
                && (matches!(incoming.as_ref(), SomeValue::PBC(_)) || dst_is_pbc)
            {
                return merge_some_pbc(dst, incoming.as_ref());
            }
        }
        LinkArg::Const(c) => {
            if matches!(read_binding_some(dst).as_deref(), Some(SomeValue::PBC(_))) {
                let bk = match bookkeeper {
                    Some(bk) => bk,
                    None => owned_bk.get_or_insert_with(|| Rc::new(Bookkeeper::new())),
                };
                let incoming = bk
                    .immutablevalue(&c.value)
                    .map_err(|e| TyperError::message(e.to_string()))?;
                return merge_some_pbc(dst, &incoming);
            }
        }
    }
    if let LinkArg::Const(c) = src
        && is_integer_constant(&c.value)
    {
        // `annrpython.py annotation`: a Constant is
        // `bookkeeper.immutablevalue(arg.value)`, which also rejects a
        // prebuilt long outside the machine range.
        let bk = match bookkeeper {
            Some(bk) => bk,
            None => owned_bk.get_or_insert_with(|| Rc::new(Bookkeeper::new())),
        };
        let incoming = bk
            .immutablevalue(&c.value)
            .map_err(|e| TyperError::message(e.to_string()))?;
        return merge_binding(dst, Incoming::Annotation(Rc::new(incoming)), bookkeeper);
    }
    merge_binding(dst, incoming_from_link_arg(src, bookkeeper), bookkeeper)
}

/// The `bool` / `int` / `r_uint` / `long` / `rarithmetic` integer
/// constants `bookkeeper.py immutablevalue` annotates as `SomeBool` /
/// `SomeInteger`. A float constant stays on the flat path: `merge_binding`
/// has no float-family union, so `SomeFloat` would be flattened anyway.
fn is_integer_constant(value: &ConstValue) -> bool {
    matches!(
        value,
        ConstValue::Bool(_)
            | ConstValue::Int(_)
            | ConstValue::UInt(_)
            | ConstValue::Int128(_)
            | ConstValue::UInt128(_)
            | ConstValue::Long(_)
            | ConstValue::RInt(..)
    )
}

/// `annrpython.py follow_link` / `mergeinputargs` union the source's
/// actual annotation (`s_out = self.annotation(v_out)`). `immutablevalue(None)`
/// is `SomeNone`. A `ByteStr` / `UniStr` constant is
/// `bookkeeper.py immutablevalue` `issubclass(tp, str)` → `SomeString` /
/// `SomeChar` when a bookkeeper is available; otherwise flat `Str`.
/// Integer constants never reach here: `bind_link_arg` sends them
/// through `immutablevalue`.
fn incoming_from_link_arg(src: &LinkArg, bookkeeper: Option<&Rc<Bookkeeper>>) -> Incoming {
    match src {
        LinkArg::Value(v) => match v.annotation.borrow().as_ref() {
            Some(rc) => Incoming::Annotation(rc.clone()),
            None => Incoming::Flat(ValueType::Unknown),
        },
        LinkArg::Const(c) if matches!(c.value, ConstValue::None) => {
            Incoming::Annotation(Rc::new(SomeValue::None_(SomeNone::new())))
        }
        LinkArg::Const(c) if matches!(c.value, ConstValue::ByteStr(_) | ConstValue::UniStr(_)) => {
            str_const_incoming(&c.value, bookkeeper)
        }
        LinkArg::Const(c) => Incoming::Flat(const_value_type(&c.value)),
    }
}

/// `bookkeeper.py immutablevalue(int)` → `SomeInteger(nonneg = x >= 0)`
/// with `result.const = x`; `UInt` is the unsigned shell (`rarithmetic`
/// `r_uint`, `SomeInteger(knowntype=r_uint)`). Without a bookkeeper the
/// annotation is the one `Bookkeeper::immutablevalue` builds, constant
/// included, so a constant integer switch still prunes.
fn integer_const_incoming(value: &ConstValue, bookkeeper: Option<&Rc<Bookkeeper>>) -> Incoming {
    if let Some(bk) = bookkeeper
        && let Ok(sv) = bk.immutablevalue(value)
    {
        return Incoming::Annotation(Rc::new(sv));
    }
    let (nonneg, unsigned) = match value {
        ConstValue::Int(n) => (*n >= 0, false),
        ConstValue::UInt(_) => (true, true),
        ConstValue::Bool(b) => return constant_bool_incoming(*b),
        _ => return Incoming::Flat(const_value_type(value)),
    };
    let mut s = SomeInteger::new(nonneg, unsigned);
    s.base.const_box = Some(Constant::new(value.clone()));
    Incoming::Annotation(Rc::new(SomeValue::Integer(s)))
}

/// `unaryop.py` `SomeObject.len` / `SomeString.len` and `SomeChar.ord`
/// return `SomeInteger(nonneg=True)`. `infer_op_type` still reports
/// flat `Int` for `read_binding`. Container-length `FieldRead` is the
/// same count (`rlist.py` `ll_length`; `("length", Signed)`), not a
/// possibly-negative struct field.
fn integer_annotation_incoming(
    kind: &OpKind,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Option<Incoming> {
    match kind {
        OpKind::ConstInt(n) => Some(integer_const_incoming(&ConstValue::Int(*n), bookkeeper)),
        OpKind::ConstUInt(n) => Some(integer_const_incoming(&ConstValue::UInt(*n), bookkeeper)),
        OpKind::ConstBool(b) => Some(integer_const_incoming(&ConstValue::Bool(*b), bookkeeper)),
        OpKind::ArrayLen { .. } | OpKind::VableArrayLen { .. } => {
            Some(nonneg_signed_integer_incoming())
        }
        OpKind::LoweredBlackholeOp { opname, .. }
            if matches!(opname.as_str(), "strlen" | "unicodelen" | "strgetitem") =>
        {
            Some(nonneg_signed_integer_incoming())
        }
        OpKind::Call { target, .. }
            if matches!(
                target.path_segments().as_deref(),
                Some(["__len"] | ["__strlen"] | ["__string_byte_getitem"])
            ) =>
        {
            Some(nonneg_signed_integer_incoming())
        }
        OpKind::FieldRead {
            field,
            ty: ValueType::Int,
            ..
        } if is_container_len_field(field) => Some(nonneg_signed_integer_incoming()),
        OpKind::UnaryOp {
            op,
            operand,
            result_ty,
        } if op == "same_as" => same_as_integer_incoming(operand, result_ty),
        _ => None,
    }
}

/// `rarithmetic.py` `r_uint(x)` / `intmask(x)` are signedness casts:
/// `ForTypeEntry.compute_result_annotation` → `SomeInteger(knowntype=
/// r_uint)`; `builtin.py` `rarith_intmask` → `SomeInteger()`.
/// `rffi.cast` (`ForceCastEntry.compute_result_annotation`) annotates
/// from the TARGET (`lltype_to_annotation`). Same signedness copies
/// the operand (`unaryop.py` identity; nonneg preserved).
fn same_as_integer_incoming(operand: &Variable, result_ty: &ValueType) -> Option<Incoming> {
    let rc = read_binding_some(operand)?;
    let SomeValue::Integer(i) = rc.as_ref() else {
        return None;
    };
    match result_ty {
        ValueType::Unsigned if !i.unsigned => Some(Incoming::Annotation(Rc::new(s_uint()))),
        ValueType::Int if i.unsigned => Some(Incoming::Annotation(Rc::new(SomeValue::Integer(
            SomeInteger::new(false, false),
        )))),
        _ => Some(Incoming::Annotation(rc)),
    }
}

/// `unaryop.py` `SomeObject.len` / `rlist.py` `ll_length`. `vec_part`
/// `Len` / `FatLen` are length words; `IntArray` / `FloatArray` `"len"`
/// is `typed_array_len_owner`. `FatMeta` is the dyn vtable word
/// (`rtuple.py` `TupleRepr.rtype_getitem` of `two_word_fat_struct`)
/// and keeps the element's signed `SomeInteger`. A signed field that
/// is not a length (`Buffer::Sub.size`, `last_instr`) stays out.
fn is_container_len_field(field: &crate::model::FieldDescriptor) -> bool {
    matches!(
        field.vec_part,
        Some(VecFieldPart::Len | VecFieldPart::FatLen)
    ) || (field.name == "len"
        && matches!(field.owner_root.as_deref(), Some("IntArray" | "FloatArray")))
}

/// Host-niche `Option<Cow<str>>` FieldRead is a nullable SomeString.
/// `binaryop.py` `is__default` folds `is_(SomeString(can_be_None=False),
/// None)` to False, which made `has_kwarg` / `has_vararg` constant True.
fn host_niche_string_field_incoming(kind: &OpKind) -> Option<Incoming> {
    match kind {
        OpKind::FieldRead {
            field,
            ty: ValueType::Str,
            ..
        } if field.vec_part == Some(VecFieldPart::HostNicheWord) => Some(Incoming::Annotation(
            Rc::new(SomeValue::String(SomeString::new(true, false))),
        )),
        _ => None,
    }
}

/// `binaryop.py` `pairtype(SomeInteger, SomeInteger)`: `or_ = xor =
/// add = mul = _clone(union, [])` (`integer_arith_union`); `sub` →
/// `SomeInteger(knowntype=restype)` (`integer_sub`, nonneg False);
/// `and_` → `nonneg = int1.nonneg or int2.nonneg` (`integer_and`,
/// `integer_family_nonneg`). Two `SomeBool` operands take
/// `pairtype(SomeBool, SomeBool)` `and_` / `or_` / `xor`
/// (`bool_and_values` / `bool_or_values` / `bool_xor_values`).
/// `rarithmetic.py` `compute_restype` supplies knowntype (`bool, bool`
/// → `int`). Operand shells come from the live binding (`SomeInteger` /
/// `SomeBool`); a `ConstInt` / `ConstUInt` producer already stored that
/// shell via `bookkeeper.py immutablevalue`. Unbound operands and other
/// ops (shifts, div, mod, comparisons) stay on the Flat `result_ty`
/// path. A signedness `UnionError` from `integer_arith_union` also
/// falls back to Flat — the result slot merge still raises if that
/// conflicts.
fn binop_integer_incoming(kind: &OpKind) -> Option<Incoming> {
    use crate::annotator::binaryop::{
        bool_and_values, bool_or_values, bool_xor_values, integer_arith_union,
        integer_family_nonneg,
    };
    let OpKind::BinOp { op, lhs, rhs, .. } = kind else {
        return None;
    };
    let s0 = integer_family_operand(lhs)?;
    let s1 = integer_family_operand(rhs)?;
    let both_bool = matches!(
        (s0.as_ref(), s1.as_ref()),
        (SomeValue::Bool(_), SomeValue::Bool(_))
    );
    let result = match op.as_str() {
        "or" | "or_" | "or_ovf" | "bitor" if both_bool => bool_or_values(s0.as_ref(), s1.as_ref()),
        "xor" | "bitxor" | "xor_ovf" if both_bool => bool_xor_values(s0.as_ref(), s1.as_ref()),
        "and" | "and_" | "bitand" if both_bool => bool_and_values(s0.as_ref(), s1.as_ref()),
        "add" | "add_ovf" | "mul" | "mul_ovf" | "or" | "or_" | "or_ovf" | "bitor" | "xor"
        | "bitxor" | "xor_ovf" => integer_arith_union(s0.as_ref(), s1.as_ref()).ok()?,
        "sub" | "sub_ovf" => {
            let kt = crate::rlib::rarithmetic::compute_restype(s0.knowntype(), s1.knowntype());
            SomeValue::Integer(SomeInteger::new_with_knowntype(false, kt))
        }
        "and" | "and_" | "bitand" => {
            let nonneg = integer_family_nonneg(s0.as_ref()) || integer_family_nonneg(s1.as_ref());
            let kt = crate::rlib::rarithmetic::compute_restype(s0.knowntype(), s1.knowntype());
            SomeValue::Integer(SomeInteger::new_with_knowntype(nonneg, kt))
        }
        _ => return None,
    };
    Some(Incoming::Annotation(Rc::new(result)))
}

fn integer_family_operand(var: &Variable) -> Option<Rc<SomeValue>> {
    let rc = read_binding_some(var)?;
    is_integer_family_shell(rc.as_ref()).then_some(rc)
}

fn nonneg_signed_integer_incoming() -> Incoming {
    Incoming::Annotation(Rc::new(SomeValue::Integer(SomeInteger::new(true, false))))
}

/// `bookkeeper.py immutablevalue` of a `str` constant. Len-1 is
/// `SomeChar`; `no_nul` follows the bytes. Without a bookkeeper the
/// walker stores flat `Str` (`rstr.py` one string type).
fn str_const_incoming(value: &ConstValue, bookkeeper: Option<&Rc<Bookkeeper>>) -> Incoming {
    if let Some(bk) = bookkeeper
        && let Ok(sv) = bk.immutablevalue(value)
    {
        Incoming::Annotation(Rc::new(sv))
    } else {
        Incoming::Flat(ValueType::Str)
    }
}

/// `unaryop.py type_SomeObject`: `op.type(v)` → `typeof([v])` (`SomeTypeOf`).
/// Target is the same `CallTarget::function_path(["type"])` `push_type_of`
/// emits (`flowcontext.py exc_from_raise`).
fn type_someobject_incoming(kind: &OpKind) -> Option<Incoming> {
    let OpKind::Call { target, args, .. } = kind else {
        return None;
    };
    if target != &CallTarget::function_path(["type"]) {
        return None;
    }
    let [LinkArg::Value(v)] = args.as_slice() else {
        return None;
    };
    Some(Incoming::Annotation(Rc::new(r#typeof(&[Rc::new(
        v.clone(),
    )]))))
}

/// Preserve a supplied PBC or seed a live classed receiver. `annlowlevel.py`
/// MixLevelHelperAnnotator.getgraph binds its supplied args_s; the number of
/// prebuilt instances elsewhere in Bookkeeper is not an argument value.
fn classed_input_incoming(
    bookkeeper: Option<&Rc<Bookkeeper>>,
    result: &Variable,
    kind: &OpKind,
) -> Option<Incoming> {
    let bk = bookkeeper?;
    let OpKind::Input {
        ty: ValueType::Ref(ref_root),
        class_root,
        ..
    } = kind
    else {
        return None;
    };
    if let Some(s) = read_binding_some(result)
        && matches!(s.as_ref(), SomeValue::PBC(_))
    {
        return Some(Incoming::Annotation(s));
    }
    let root = class_root.as_deref().or(ref_root.as_deref())?;
    if leftover_input_is_payload_noneify_adt(root) {
        return None;
    }
    let peeled = peel_one_pointer(root).unwrap_or_else(|| root.to_string());
    if crate::front::mir::is_str_family_class_root(root)
        || crate::front::mir::is_str_family_class_root(&peeled)
    {
        return None;
    }
    // A declared-Gc varsize container (`*mut TypedItemsBlock`) is `SomePtr`
    // (`rptr.py` `PtrRepr`), matching `derive_subject_inputcells` and
    // `lltype_for_named_ref`. Falling through to
    // `getuniqueclassdef_for_struct_root(root)` would intern a synthetic
    // `*mut TypedItemsBlock` rclass instance and trip jtransform's
    // `rewrite_op_ptr_eq_or_ne` against `Ptr(GcStruct TypedItemsBlock)`.
    if let Some(s_ptr) = bk.gc_struct_ptr_annotation(root) {
        return Some(Incoming::Annotation(Rc::new(s_ptr)));
    }
    if crate::annotator::bookkeeper::struct_root_has_no_classdef(
        &peeled,
        bk.struct_fields.borrow().as_deref(),
    )
    .is_some()
    {
        return None;
    }
    let can_be_none = peel_ref_instance_root(root).1
        || !crate::annotator::bookkeeper::spelling_is_nonnull_pointer(root);
    let cd = bk.getuniqueclassdef_for_struct_root(root).ok()?;
    let s = SomeValue::Instance(SomeInstance::new(Some(cd), can_be_none, Default::default()));
    getattr_matches_legacy_kind(&s, kind).then(|| Incoming::Annotation(Rc::new(s)))
}

/// `Option<String>` / `Result<T, E>` value ADTs leftover noneifies to
/// the payload (`model.py` `SomeObject.noneify`). Intern still has a
/// ClassDef for the enum (`__discriminant`); stamping that Instance on
/// Input unions against the payload (`unwrap_or_default` Str).
/// `Option<Box<T>>` peels to T and is not this case (`peel_one_pointer`).
fn leftover_input_is_payload_noneify_adt(root: &str) -> bool {
    if peel_one_pointer(root).is_some() {
        return false;
    }
    let t = root.trim();
    let Some((head, rest)) = t.split_once('<') else {
        return false;
    };
    if !rest.ends_with('>') {
        return false;
    }
    let leaf = head.trim().rsplit("::").next().unwrap_or(head.trim());
    matches!(leaf, "Option" | "Result" | "ControlFlow")
}

/// Payload of a value-`Option<T>` (`Option<String>`), not `Option<Box<T>>`.
fn leftover_option_value_payload(root: &str) -> Option<&str> {
    if peel_one_pointer(root).is_some() {
        return None;
    }
    let t = root.trim();
    let (head, rest) = t.split_once('<')?;
    if !rest.ends_with('>') {
        return None;
    }
    let leaf = head.trim().rsplit("::").next().unwrap_or(head.trim());
    if leaf != "Option" {
        return None;
    }
    Some(rest[..rest.len() - 1].trim())
}

/// FieldRead of a FrozenPBC SomePBC receiver (`unaryop.py` SomePBC.getattr
/// / `bookkeeper.py` `pbc_getattr` / `description.py`
/// `FrozenDesc.s_read_attribute`). The receiver must carry an actual PBC
/// binding. `self.fromcache` then uses that object's live fields rather
/// than inferring a receiver from a class-wide census.
fn freeze_fieldread_incoming(
    bookkeeper: Option<&Rc<Bookkeeper>>,
    result: &Variable,
    kind: &OpKind,
) -> Option<Incoming> {
    let bk = bookkeeper?;
    let OpKind::FieldRead { base, field, .. } = kind else {
        return None;
    };
    // FatLen / FatVtable / FatMeta are one word of a two-word fat
    // pointer (`imp.len` Signed). getattr of `imp` is the pair, not
    // that word (`rclass.py` field lltype /
    // `jtransform.py rewrite_op_getfield`).
    if field.vec_part.is_some() {
        return None;
    }
    // Dest stamped CCHARP / VOIDP / VOIDPP: leftover getattr must not
    // overlay Integer onto that dest (`raw_ptr_annotation_incoming`
    // rebuilds `SomePtr` from the stamp; `rffi.py` VOIDP /
    // `lltype.py` `ann_cast_int_to_ptr`).
    if var_concretetype_is_raw_c_ptr(result) {
        return None;
    }
    let sv = read_binding_some(base)?;
    let SomeValue::PBC(pbc) = sv.as_ref() else {
        return None;
    };
    let s_attr = bk.immutablevalue(&ConstValue::byte_str(&field.name)).ok()?;
    let s = bk.pbc_getattr(pbc, &s_attr).ok()?;
    if !getattr_matches_legacy_kind(&s, kind) {
        return None;
    }
    Some(Incoming::Annotation(Rc::new(s)))
}

/// FieldRead of a classed `SomeInstance` (`unaryop.py`
/// `SomeInstance.getattr` / `classdesc.py` `ClassDef.s_getattr`).
/// `infer_op_type` of `Field.ty` `Ref(Option<Box<T>>)` otherwise
/// shells classdef-less (`valuetype_to_someshell` `Ref` fallback)
/// and a later `getattr` of `T`'s fields panics.
fn someinstance_fieldread_incoming(
    bookkeeper: Option<&Rc<Bookkeeper>>,
    result: &Variable,
    kind: &OpKind,
) -> Option<Incoming> {
    let OpKind::FieldRead { base, field, .. } = kind else {
        return None;
    };
    // FatLen / FatVtable / FatMeta are one word of a two-word fat
    // pointer (`imp.len` Signed vs `imp.vtable` Address). getattr of
    // `imp` is the pair, not that word.
    if field.vec_part.is_some() {
        return None;
    }
    // `rewrite_op_getfield` kind is the field's lltype
    // (`rclass.py` / `jtransform.py`); `history.getkind` of a raw
    // `Ptr` is `'int'`. A VOIDP / CCHARP dest is stamped
    // (`stamp_raw_c_void_ptr` / `stamp_raw_u8_ccharp`). FORCE of that
    // Int-kind field is SomeInteger (`register_struct_fields_with_layout`);
    // overlaying it here skips `raw_ptr_annotation_incoming`, and the
    // dest then UnionErrors against `ann_cast_int_to_ptr(VOIDP, 0)`
    // (`llannotation.py` `pairtype(SomePtr, SomeObject).union`).
    if var_concretetype_is_raw_c_ptr(result) {
        return None;
    }
    let sv = read_binding_some(base)?;
    let SomeValue::Instance(inst) = sv.as_ref() else {
        return None;
    };
    let classdef = inst.classdef.as_ref()?;
    // This transitional baseline has flattened away the flow-space cast
    // that narrows an enum base to its variant before the field access.
    // The descriptor still carries that exact owner.  Recovering it here
    // makes the baseline model the receiver that RPython's real annotator
    // sees; asking `s_getattr` on the broad base would instead promote the
    // variant attribute to the base through `generalize_attr`, mutating the
    // shared ClassDefs after the real graph has already been fixed.
    let field_classdef = field
        .owner_root
        .as_deref()
        .and_then(|root| bookkeeper?.classdef_for_known_struct_root(root))
        .filter(|owner| owner.borrow().issubclass(classdef));
    let lookup_classdef = field_classdef.as_ref().unwrap_or(classdef);
    // `classdesc.py` `ClassDef.about_attribute` is the read-only
    // interface (`s_value` of the owner attr, Impossible → None).
    // `s_getattr` would `locate_attribute` / `generalize_attr` on the
    // shared ClassDef after two-phase rtype has already fixed the
    // graph (`annrpython.py` `fixed_graphs`). Skip Incoming when the
    // attr is absent or Impossible so FORCE / Field.ty stay in force.
    let s = ClassDef::about_attribute(lookup_classdef, &field.name)?;
    // `rewrite_op_getfield` kind is the field's lltype
    // (`rclass.py` / `jtransform.py`). getattr of a raw handle
    // (`*mut c_void` / HKEY) is a classdef-less Instance; overlaying
    // that Ref onto an Int dest is `Ref(None) ∪ Int`
    // (`llannotation.py` `pairtype(SomePtr, SomeObject).union`).
    if !getattr_matches_legacy_kind(&s, kind) {
        return None;
    }
    Some(Incoming::Annotation(Rc::new(s)))
}

/// Incoming getattr is used only when its `history.getkind` matches
/// `infer_op_type` of the op (`FieldRead.ty` / Input ty). A Ref
/// getattr must not replace an Int dest.
fn getattr_matches_legacy_kind(s: &SomeValue, kind: &OpKind) -> bool {
    let legacy = infer_op_type(kind);
    let annotated = somevalue_to_valuetype(s);
    let dest = valuetype_to_concrete(&legacy);
    let got = valuetype_to_concrete(&annotated);
    dest != ConcreteType::Unknown && got != ConcreteType::Unknown && dest == got
}

/// Typed `null_fn` (`model.rs push_null_fn_ptr_with_spelling`). A spelled
/// `fn` / `Option<fn>` null is `s_None` (`fn_null_constant`); its dest
/// is `NoneRepr` Void. Untyped `ptr::null_fn()` stays constant
/// `SomePtr` (`ann_nullptr`) with `Ptr(FuncType)`.
fn typed_null_fn_incoming(bookkeeper: Option<&Rc<Bookkeeper>>, kind: &OpKind) -> Option<Incoming> {
    let bk = bookkeeper?;
    let OpKind::Call { target, args, .. } = kind else {
        return None;
    };
    if !matches!(
        target.path_segments().as_deref(),
        Some(["core", "ptr", "null_fn"])
    ) {
        return None;
    }
    let args_s: Vec<Option<SomeValue>> = match args.as_slice() {
        [] => Vec::new(),
        [LinkArg::Const(c)] => {
            let ConstValue::ByteStr(spelling) = &c.value else {
                return None;
            };
            let mut s_ty = crate::annotator::model::s_str0();
            s_ty.set_const_box(crate::flowspace::model::Constant::new(
                crate::flowspace::model::ConstValue::byte_str(spelling),
            ));
            vec![Some(s_ty)]
        }
        _ => return None,
    };
    match crate::annotator::builtin::fn_null_constant(
        bk,
        &args_s,
        &std::collections::HashMap::new(),
    ) {
        Ok(sv @ SomeValue::Ptr(_)) | Ok(sv @ SomeValue::None_(_)) => {
            Some(Incoming::Annotation(Rc::new(sv)))
        }
        _ => None,
    }
}

/// Value-used FnDef (`fn_const_segments` 0-arg Call). Twin of
/// [`typed_null_fn_incoming`]. The real path (`legacy_const_define_hlvalue`)
/// materialises `CallRegistry.entry.host_object`; `bookkeeper.py`
/// `immutablevalue` / `getdesc` of that host is `SomePBC([FunctionDesc])`.
/// The walker has the Bookkeeper only: recover the already-inserted host
/// from `descs` (the cache `register_callee` / `getdesc` populate). Do not
/// mint a second HostObject (`getdesc_for_const` Function arm).
fn fn_const_incoming(bookkeeper: Option<&Rc<Bookkeeper>>, kind: &OpKind) -> Option<Incoming> {
    let bk = bookkeeper?;
    let OpKind::Call { target, args, .. } = kind else {
        return None;
    };
    if !args.is_empty() {
        return None;
    }
    let path = crate::model::fn_const_resolved_path(target)?;
    let host = fn_const_registered_host(bk, &path)?;
    match bk.immutablevalue(&ConstValue::HostObject(host)) {
        Ok(sv @ SomeValue::PBC(_)) => Some(Incoming::Annotation(Rc::new(sv))),
        _ => None,
    }
}

fn fn_const_name_matches(name: &str, segments: &[String]) -> bool {
    let Some(leaf) = segments.last() else {
        return false;
    };
    if segments.len() == 1 {
        return name == leaf;
    }
    let dotted = segments.join(".");
    let colon = segments.join("::");
    name == dotted || name == colon
}

fn fn_const_collect_host(found: &mut Option<HostObject>, host: HostObject) -> bool {
    match found {
        None => {
            *found = Some(host);
            true
        }
        Some(prev) if prev == &host => true,
        Some(_) => false,
    }
}

fn fn_const_registered_host(bk: &Bookkeeper, path: &crate::parse::CallPath) -> Option<HostObject> {
    // Descriptors registered through CallRegistry carry FunDecl
    // identity (`FunctionDesc.funcobj_keys` / `bookkeeper.py`
    // `Bookkeeper.getdesc` of the function object). Exact identity
    // wins first: a recorded `funcobj_keys` row equal to the
    // constant's path. Only when no descriptor matches exactly,
    // accept a local-crate alias (`CallRegistry::lookup` /
    // `local_crate_same_item_path`) or an empty-key host-name stub.
    let query = FunctionPathKey::from(path);
    let mut exact: Option<HostObject> = None;
    for entry in bk.descs.borrow().values() {
        let Some(fd) = entry.as_function() else {
            continue;
        };
        let fd = fd.borrow();
        let Some(host) = fd.base.pyobj.clone() else {
            continue;
        };
        if host.user_function().is_none() {
            continue;
        }
        if !fd
            .funcobj_keys
            .iter()
            .any(|k| k.as_slice() == path.segments.as_slice())
        {
            continue;
        }
        if !fn_const_collect_host(&mut exact, host) {
            return None;
        }
    }
    if exact.is_some() {
        return exact;
    }

    let mut found: Option<HostObject> = None;
    for entry in bk.descs.borrow().values() {
        let Some(fd) = entry.as_function() else {
            continue;
        };
        let fd = fd.borrow();
        let Some(host) = fd.base.pyobj.clone() else {
            continue;
        };
        let Some(gf) = host.user_function() else {
            continue;
        };
        // `FunctionDesc::new` fixtures and pure host-name stubs have
        // an empty key list: they never saw a FunDecl, so match the
        // GraphFunc / FunctionDesc / HostObject name the way a
        // 1-segment harvest did on main. Non-empty keys accept the
        // local-crate alias `CallRegistry::lookup` already uses; a
        // harvested foreign crate root is not an alias.
        let matches = if fd.funcobj_keys.is_empty() {
            fn_const_name_matches(&gf.name, &path.segments)
                || fn_const_name_matches(&fd.name, &path.segments)
                || fn_const_name_matches(host.qualname(), &path.segments)
        } else {
            fd.funcobj_keys.iter().any(|k| {
                let recorded = FunctionPathKey::from_segments(k.as_slice().iter().cloned());
                local_crate_same_item_path(&query, &recorded)
            })
        };
        if !matches {
            continue;
        }
        if !fn_const_collect_host(&mut found, host) {
            return None;
        }
    }
    found
}

/// A low-level function-pointer FieldRead / Call keeps `SomePtr` of
/// its `stamp_fn_ptr` concretetype (`llannotation.py` `lltype_to_annotation`).
/// An already-bound Python function set stays on its PBC path. An `Option<fn>`
/// Input is `SomePtr` (`llannotation.py` `SomePtr`; None is
/// `lltype.py` `ann_nullptr`); a bare `fn` Input stays Impossible so
/// callers' `pycall` unions the family (`description.py`
/// `FunctionDesc.pycall`). Field attrs stay Impossible until setattr
/// (`classdesc.py` `ClassDef.generalize_attr`)
/// so a field does not union `SomePtr ∪ SomePBC` (`llannotation.py`
/// `pairtype(SomePtr, SomeObject).union`). `Flat(Int)` on this dest
/// unions `Integer ∪ PBC`.
fn fn_ptr_annotation_incoming(
    bookkeeper: Option<&Rc<Bookkeeper>>,
    result: &Variable,
    kind: &OpKind,
) -> Option<Incoming> {
    match kind {
        OpKind::FieldRead {
            ty: ValueType::Int, ..
        }
        | OpKind::Call {
            result_ty: ValueType::Int,
            ..
        } if dest_is_fn_ptr(result) => {
            let s = if matches!(
                result.annotation.borrow().as_deref(),
                Some(SomeValue::PBC(_))
            ) {
                SomeValue::Impossible
            } else {
                crate::translator::rtyper::llannotation::lltype_to_annotation(
                    result.concretetype()?,
                )
            };
            Some(Incoming::Annotation(Rc::new(s)))
        }
        OpKind::Input {
            ty: ValueType::Int,
            class_root: Some(root),
            ..
        } => {
            let bk = bookkeeper?;
            let s = {
                let existing = result.annotation.borrow();
                super::flowspace_adapter::fn_ptr_input_seed(
                    root,
                    existing.as_deref(),
                    Some(bk.as_ref()),
                )?
            };
            crate::front::mir::stamp_fn_ptr_spelling(
                result,
                root,
                crate::ErrorCarrierSpec::default(),
            );
            Some(Incoming::Annotation(Rc::new(s)))
        }
        _ => None,
    }
}

fn dest_is_fn_ptr(result: &Variable) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    matches!(
        result.concretetype(),
        Some(LowLevelType::Ptr(ref ptr_ty)) if matches!(ptr_ty.TO, PtrTarget::Func(_))
    )
}

#[cfg(test)]
fn somevalue_is_fn_ptr(sv: &SomeValue) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
    matches!(sv, SomeValue::Ptr(p) if matches!(p.ll_ptrtype.TO, PtrTarget::Func(_)))
}

/// Typed `null_raw` (`model.rs push_null_raw_ptr_with_spelling`) is a
/// nullable `SomeInstance` of a flavor-raw class
/// (`builtin.rs raw_ptr_null_constant`).
fn typed_null_raw_incoming(bookkeeper: Option<&Rc<Bookkeeper>>, kind: &OpKind) -> Option<Incoming> {
    let bk = bookkeeper?;
    let OpKind::Call { target, args, .. } = kind else {
        return None;
    };
    if !matches!(
        target.path_segments().as_deref(),
        Some(["core", "ptr", "null_raw"])
    ) {
        return None;
    }
    let [LinkArg::Const(c)] = args.as_slice() else {
        return None;
    };
    let ConstValue::ByteStr(spelling) = &c.value else {
        return None;
    };
    let mut s_ty = crate::annotator::model::s_str0();
    s_ty.set_const_box(crate::flowspace::model::Constant::new(
        crate::flowspace::model::ConstValue::byte_str(spelling),
    ));
    match crate::annotator::builtin::raw_ptr_null_constant(
        bk,
        &[Some(s_ty)],
        &std::collections::HashMap::new(),
    ) {
        Ok(sv @ SomeValue::Instance(_)) => Some(Incoming::Annotation(Rc::new(sv))),
        _ => None,
    }
}

/// `lltype.py` `SomePtr` / `ann_malloc` / `ann_cast_int_to_ptr`. A raw
/// `*mut u8` / `*const u8` is `SomePtr(CCHARP)` (`rffi.py` `CCHARP`),
/// never `SomeInteger`. `infer_op_type` still reports the JIT bank
/// (`history.py` `getkind` of a raw `Ptr` is `'int'`).
fn raw_ptr_annotation_incoming(result: &Variable, kind: &OpKind) -> Option<Incoming> {
    match kind {
        OpKind::RawMalloc { owner, TYPE, .. } => {
            // Str-family TYPE/owner stays Flat so `infer_op_type` `Str`
            // wins (`rstr.py` `mallocstr` / `SomeString`). `ann_malloc` of
            // a typed container is `SomePtr(Ptr(s_T.const))`; a TYPE-less
            // byte buffer is `raw_alloc_ptr_somevalue` → `SomePtr(CCHARP)`.
            if crate::front::mir::is_str_family_class_root(owner)
                || crate::front::mir::is_rstr_str_layout_declaration(owner)
            {
                return None;
            }
            Some(Incoming::Annotation(Rc::new(someptr_from_raw_malloc_type(
                TYPE.as_ref(),
            ))))
        }
        OpKind::Call {
            target,
            args,
            result_ty,
            ..
        } if matches!(
            target.path_segments().as_deref(),
            Some([.., "lltype", "cast_int_to_ptr"])
        ) =>
        {
            Some(Incoming::Annotation(Rc::new(someptr_from_cast_int_to_ptr(
                result, args, result_ty,
            ))))
        }
        OpKind::Call { target, .. } if is_get_raw_address_of_string(target) => {
            Some(ccharp_someptr_incoming())
        }
        OpKind::Call { .. } | OpKind::FieldRead { .. } | OpKind::Input { .. }
            if var_concretetype_is_ccharp(result) =>
        {
            Some(ccharp_someptr_incoming())
        }
        OpKind::Call { .. } | OpKind::FieldRead { .. } | OpKind::Input { .. }
            if var_concretetype_is_voidp_family(result) =>
        {
            Some(someptr_from_voidp_concretetype(result))
        }
        OpKind::Input {
            ty: ValueType::Int,
            class_root: Some(root),
            ..
        } if crate::annotator::bookkeeper::fn_ptr_cell_pointer_lltype(root).is_some() => {
            let llty = crate::annotator::bookkeeper::fn_ptr_cell_pointer_lltype(root)
                .expect("match guard");
            result.set_concretetype(Some(llty.clone()));
            Some(Incoming::Annotation(Rc::new(
                crate::translator::rtyper::llannotation::lltype_to_annotation(llty),
            )))
        }
        OpKind::Call { .. } | OpKind::FieldRead { .. } | OpKind::Input { .. }
            if var_concretetype_is_cell_pointer(result) =>
        {
            Some(someptr_from_cell_pointer_concretetype(result))
        }
        OpKind::FieldRead {
            field,
            ty: ValueType::Unsigned,
            ..
        } if field.vec_part == Some(VecFieldPart::FatData) => Some(ccharp_someptr_incoming()),
        _ => None,
    }
}

/// Same shell as `builtin.rs` `raw_alloc_ptr_somevalue`: `SomePtr` of
/// `rffi.py` `CCHARP`.
fn ccharp_someptr() -> SomeValue {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
    let LowLevelType::Ptr(ptr_ty) = (*CCHARP).clone() else {
        unreachable!("CCHARP is a pointer");
    };
    SomeValue::Ptr(SomePtr::new(*ptr_ty))
}

fn ccharp_someptr_incoming() -> Incoming {
    Incoming::Annotation(Rc::new(ccharp_someptr()))
}

fn voidp_someptr() -> SomeValue {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rffi::VOIDP;
    let LowLevelType::Ptr(ptr_ty) = (*VOIDP).clone() else {
        unreachable!("VOIDP is a pointer");
    };
    SomeValue::Ptr(SomePtr::new(*ptr_ty))
}

fn voidp_someptr_incoming() -> Incoming {
    Incoming::Annotation(Rc::new(voidp_someptr()))
}

/// `lltype.py` `ann_malloc`: `SomePtr(Ptr(s_T.const))` when TYPE is the
/// allocated Struct/Array (`Ptr::from_container_type`). `TYPE: None` is
/// a front-end scalar spill / `std::alloc` byte buffer
/// (`builtin.rs` `raw_alloc_ptr_somevalue` → `SomePtr(CCHARP)`).
#[allow(non_snake_case)]
fn someptr_from_raw_malloc_type(
    TYPE: Option<&crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
) -> SomeValue {
    let Some(t) = TYPE else {
        return ccharp_someptr();
    };
    crate::translator::rtyper::llannotation::ann_malloc_result_annotation(t.clone())
}

/// `history.py` `getkind` of a raw `Ptr` is `'int'`. `resolve_types`
/// `commit_concretetype` keeps a stamped raw `Ptr` (`CCHARP`,
/// `Ptr(FuncType)`, `Ptr(Struct)` spill cell) and will not replace it
/// with the kind-only overlay (`Signed` from `infer_op_type`
/// `RawMalloc`, `GcRef` from a non-function `SomePtr`).
fn stamp_someptr_lltype(var: &Variable, sv: &SomeValue) {
    let SomeValue::Ptr(p) = sv else {
        return;
    };
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    var.set_concretetype(Some(LowLevelType::Ptr(Box::new(p.ll_ptrtype.clone()))));
}

/// `ann_cast_int_to_ptr(PtrT, s_int)` → `SomePtr(PtrT.const)`. Dest
/// already carrying a `Ptr` (`emit_dest_typed_cast_int_to_ptr`) keeps
/// that `PtrT`. 1-arg `cast_int_to_ptr_call` omits PtrT; dest is
/// `llmemory.GCREF` (`emit_host_cast_llop` / `result_ty: Ref`), matching
/// `builtin.rs` `lltype_cast_int_to_ptr`. `stamp_declared_return` may
/// overlay canonical `OBJECTPTR` on that result (`rclass.py`); that is
/// not PtrT. Missing PtrT on a non-Ref dest is `CCHARP`
/// (`emit_ccharp_nullptr`).
fn someptr_from_cast_int_to_ptr(
    result: &Variable,
    args: &[LinkArg],
    result_ty: &ValueType,
) -> SomeValue {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    if let Some(LinkArg::Const(c)) = args.first()
        && let ConstValue::LowLevelType(ll) = &c.value
        && let LowLevelType::Ptr(ptr_ty) = ll.as_ref()
    {
        return SomeValue::Ptr(SomePtr::new((**ptr_ty).clone()));
    }
    // 2-arg overlay stamp (`emit_dest_typed_cast_int_to_ptr`) when the
    // PtrT constant is not in `args`. 1-arg is GCREF even when
    // `stamp_declared_return` wrote `OBJECTPTR` on the result cell.
    if args.len() == 2
        && let Some(ct) = result.concretetype().as_ref()
        && let LowLevelType::Ptr(ptr_ty) = ct
    {
        return SomeValue::Ptr(SomePtr::new((**ptr_ty).clone()));
    }
    if FunctionGraph::concretetype_of(result) == crate::model::ConcreteType::GcRef
        || matches!(result_ty, ValueType::Ref(_))
    {
        return crate::annotator::bookkeeper::gcref_ptr_annotation();
    }
    ccharp_someptr()
}

fn is_get_raw_address_of_string(target: &CallTarget) -> bool {
    let Some(segs) = target.path_segments() else {
        return false;
    };
    matches!(
        segs.last().copied(),
        Some(crate::runtime_names::shims::GET_RAW_ADDRESS_OF_STRING)
            | Some(crate::codewriter::get_raw_address::LL_GET_RAW_ADDRESS_OF_STRING)
    )
}

/// Production stamps `rffi.py` `CCHARP` / `CONST_CCHARP` on a declared
/// `*mut u8` / `*const u8` (`stamp_raw_u8_ccharp` / `stamp_as_ccharp`).
fn var_concretetype_is_ccharp(var: &Variable) -> bool {
    use crate::translator::rtyper::lltypesystem::rffi::{CCHARP, CONST_CCHARP};
    matches!(
        var.concretetype().as_ref(),
        Some(ct) if *ct == *CCHARP || *ct == *CONST_CCHARP
    )
}

/// `VOIDP` / `CONST_VOIDP` / `VOIDPP` (`rffi.py`) stamped on a declared
/// `*mut c_void` / `*mut *mut c_void` (`stamp_raw_c_void_ptr`).
fn var_concretetype_is_voidp_family(var: &Variable) -> bool {
    use crate::translator::rtyper::lltypesystem::rffi::{CONST_VOIDP, VOIDP, VOIDPP};
    matches!(
        var.concretetype().as_ref(),
        Some(ct) if *ct == *VOIDP || *ct == *CONST_VOIDP || *ct == *VOIDPP
    )
}

/// `CArrayPtr(Bool)` / `CArrayPtr(GCREF)` stamped on a one-level cell
/// pointer (`stamp_cell_pointer` / `emit_cast_int_to_carray_ptr`).
fn var_concretetype_is_cell_pointer(var: &Variable) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType};
    use crate::translator::rtyper::lltypesystem::rffi::CArrayPtr;
    matches!(
        var.concretetype().as_ref(),
        Some(ct) if *ct == CArrayPtr(LowLevelType::Bool) || *ct == CArrayPtr(GCREF.clone())
    )
}

/// Rebuild `SomePtr` from a stamped `CArrayPtr(Bool)` / `CArrayPtr(GCREF)`.
fn someptr_from_cell_pointer_concretetype(var: &Variable) -> Incoming {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    match var.concretetype() {
        Some(LowLevelType::Ptr(ptr_ty)) if var_concretetype_is_cell_pointer(var) => {
            Incoming::Annotation(Rc::new(SomeValue::Ptr(SomePtr::new(*ptr_ty))))
        }
        _ => ccharp_someptr_incoming(),
    }
}

/// Dest whose frontend stamp is a raw C pointer (`rffi.py` `CCHARP` /
/// `VOIDP` / `VOIDPP`). Leftover getattr of an Int-kind FORCE Integer
/// must not overlay that dest; `raw_ptr_annotation_incoming` rebuilds
/// `SomePtr` from the stamp (`lltype.py` `ann_cast_int_to_ptr`).
fn var_concretetype_is_raw_c_ptr(var: &Variable) -> bool {
    var_concretetype_is_ccharp(var) || var_concretetype_is_voidp_family(var)
}

/// Rebuild `SomePtr` from a stamped VOIDP / VOIDPP cell.
fn someptr_from_voidp_concretetype(var: &Variable) -> Incoming {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    match var.concretetype() {
        Some(LowLevelType::Ptr(ptr_ty)) if var_concretetype_is_voidp_family(var) => {
            Incoming::Annotation(Rc::new(SomeValue::Ptr(SomePtr::new(*ptr_ty))))
        }
        _ => ccharp_someptr_incoming(),
    }
}

/// Skip-walker refusal for a merged Frozen PBC the four-kind bank cannot
/// represent. `TyperError` Display / `panic!("{e}")` emit this text as the
/// whole message (or as a prefix when `where` is attached). Dual-gate
/// comparison matches this const, not a duplicate literal.
pub(crate) const MULTIPLE_FROZEN_PBC_UNSUPPORTED: &str =
    "MultipleFrozenPBCRepr is unsupported on this path (getFrozenPBCRepr)";

/// Production stamps `rffi.py` `VOIDP` / `CONST_VOIDP` on a declared
/// `*mut c_void` / `*const c_void` (`stamp_raw_c_void_voidp`).
fn var_concretetype_is_voidp(var: &Variable) -> bool {
    use crate::translator::rtyper::lltypesystem::rffi::{CONST_VOIDP, VOIDP};
    matches!(
        var.concretetype().as_ref(),
        Some(ct) if *ct == *VOIDP || *ct == *CONST_VOIDP
    )
}

/// `getFrozenPBCRepr`: `follow_link` / `mergeinputargs` union incoming
/// annotations (`bookkeeper.immutablevalue` for a constant, `annotation(v)`
/// for a variable). A FrozenDesc union with more than one desc,
/// `can_be_none`, or a union error would be `MultipleFrozenPBCRepr` (or
/// `MultipleUnrelatedFrozenPBCRepr`). This skip-arm path cannot represent
/// that Ptr/Address, so refuse. Function/method/class PBCs are not this
/// repr (`FunctionsPBCRepr` / `MethodsPBCRepr` / `ClassesPBCRepr`).
pub(crate) fn multiple_frozen_pbc_unsupported() -> TyperError {
    TyperError::message(MULTIPLE_FROZEN_PBC_UNSUPPORTED)
}

/// `getFrozenPBCRepr` decides from the dest annotation after
/// `follow_link` / `mergeinputargs` have unioned every incoming edge
/// (`bookkeeper.immutablevalue` for a constant, `annotation(v)` for a
/// variable). For each `(target block, inputarg index)` that receives
/// at least one `LinkArg::Const(c)` with `ConstValue::Repr(_)`:
///
/// * Annotated dest: refuse `is_multiple_frozen_pbc` (`getFrozenPBCRepr`
///   would pick `MultipleFrozenPBCRepr`). A single FrozenDesc `SomePBC`
///   (`is_single_frozen_pbc`) is accepted. Other PBCs
///   (functions/methods/classes) propagate; a non-PBC annotation is
///   still `MultipleFrozenPBCRepr`.
/// * Unannotated dest (`resolve_types` without `annotate`): keep the
///   syntactic rule on that slot — distinct Repr constants, or a
///   non-Repr link arg, are `MultipleFrozenPBCRepr`.
pub(crate) fn refuse_merged_frozen_pbc_reprs(graph: &FunctionGraph) -> Result<(), TyperError> {
    // `follow_link` / `complete_pending_blocks` only walk startblock-reachable exits.
    let mut reachable = vec![false; graph.blocks.len()];
    for block in graph.iterblocks() {
        reachable[block.id.0] = true;
    }
    let mut slots: Vec<(usize, usize)> = Vec::new();
    for block in &graph.blocks {
        if !reachable[block.id.0] {
            continue;
        }
        for link in &block.exits {
            let n = graph
                .block(link.target)
                .inputargs
                .len()
                .min(link.args.len());
            for i in 0..n {
                if let LinkArg::Const(c) = &link.args[i]
                    && matches!(&c.value, ConstValue::Repr(_))
                    && !slots
                        .iter()
                        .any(|(t, idx)| *t == link.target.0 && *idx == i)
                {
                    slots.push((link.target.0, i));
                }
            }
        }
    }

    let mut unannotated: Vec<(usize, usize)> = Vec::new();
    for (target, index) in slots {
        let var = &graph.blocks[target].inputargs[index];
        match var.annotation.borrow().as_ref() {
            Some(s) => {
                if is_multiple_frozen_pbc(s.as_ref()) || !matches!(s.as_ref(), SomeValue::PBC(_)) {
                    return Err(multiple_frozen_pbc_unsupported());
                }
            }
            None => unannotated.push((target, index)),
        }
    }

    let mut incoming: Vec<(usize, usize, ConstValue)> = Vec::new();
    for block in &graph.blocks {
        if !reachable[block.id.0] {
            continue;
        }
        for link in &block.exits {
            let n = graph
                .block(link.target)
                .inputargs
                .len()
                .min(link.args.len());
            for i in 0..n {
                if !unannotated
                    .iter()
                    .any(|(t, idx)| *t == link.target.0 && *idx == i)
                {
                    continue;
                }
                if let LinkArg::Const(c) = &link.args[i]
                    && matches!(&c.value, ConstValue::Repr(_))
                {
                    if let Some((_, _, prev)) = incoming
                        .iter()
                        .find(|(t, idx, _)| *t == link.target.0 && *idx == i)
                    {
                        if prev != &c.value {
                            return Err(multiple_frozen_pbc_unsupported());
                        }
                    } else {
                        incoming.push((link.target.0, i, c.value.clone()));
                    }
                }
            }
        }
    }
    for block in &graph.blocks {
        if !reachable[block.id.0] {
            continue;
        }
        for link in &block.exits {
            let n = graph
                .block(link.target)
                .inputargs
                .len()
                .min(link.args.len());
            for i in 0..n {
                if !unannotated
                    .iter()
                    .any(|(t, idx)| *t == link.target.0 && *idx == i)
                {
                    continue;
                }
                let is_repr = matches!(
                    &link.args[i],
                    LinkArg::Const(c) if matches!(&c.value, ConstValue::Repr(_))
                );
                if !is_repr
                    && incoming
                        .iter()
                        .any(|(t, idx, _)| *t == link.target.0 && *idx == i)
                {
                    return Err(multiple_frozen_pbc_unsupported());
                }
            }
        }
    }
    Ok(())
}

fn is_single_frozen_pbc(s: &SomeValue) -> bool {
    match s {
        SomeValue::PBC(pbc) => {
            pbc.descriptions.len() == 1
                && !pbc.can_be_none
                && pbc
                    .descriptions
                    .values()
                    .all(|d| matches!(d, DescEntry::Frozen(_)))
        }
        _ => false,
    }
}

/// `getFrozenPBCRepr` would pick MultipleFrozenPBCRepr for this PBC.
fn is_multiple_frozen_pbc(s: &SomeValue) -> bool {
    match s {
        SomeValue::PBC(pbc) => {
            pbc.descriptions
                .values()
                .any(|d| matches!(d, DescEntry::Frozen(_)))
                && (pbc.descriptions.len() > 1 || pbc.can_be_none)
        }
        _ => false,
    }
}

fn merge_frozen_repr_annotation(
    dst: &Variable,
    value: &ConstValue,
    bookkeeper: &Rc<Bookkeeper>,
) -> Result<bool, TyperError> {
    // `bookkeeper.immutablevalue` `_freeze_` arm: `SomePBC([getdesc(x)])`.
    let incoming = bookkeeper
        .immutablevalue(value)
        .map_err(|e| TyperError::message(e.to_string()))?;
    merge_some_pbc(dst, &incoming)
}

/// `pairtype(SomePBC, SomePBC).union` unions description sets and
/// nullability; `getFrozenPBCRepr` is FrozenDesc-only, so only a
/// multiple/nullable Frozen PBC is refused here.
fn merge_some_pbc(dst: &Variable, incoming: &SomeValue) -> Result<bool, TyperError> {
    let mut slot = dst.annotation.borrow_mut();
    match slot.as_ref() {
        None => {
            *slot = Some(Rc::new(incoming.clone()));
            Ok(true)
        }
        Some(existing) => match crate::annotator::model::union(existing.as_ref(), incoming) {
            Ok(merged) => {
                if is_multiple_frozen_pbc(&merged) {
                    return Err(multiple_frozen_pbc_unsupported());
                }
                if merged != **existing {
                    *slot = Some(Rc::new(merged));
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            Err(e) => Err(TyperError::message(format!(
                "{e}; MultipleFrozenPBCRepr is unsupported on this path (getFrozenPBCRepr)"
            ))),
        },
    }
}

fn merge_value_type(
    dst: &Variable,
    src_ty: ValueType,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    merge_binding(dst, Incoming::Flat(src_ty), bookkeeper)
}

/// Op-result binding (`annrpython.py consider_op` → `setbinding`): the
/// op's annotation is recomputed, not unioned with a second source.
/// `infer_op_type` is a `ValueType` projection with no flags or classdef,
/// so an existing instance annotation that projects to the same type is
/// what the op already produced and is kept.
fn merge_op_result(
    var: &Variable,
    incoming: Incoming,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    if let Incoming::Flat(ty) = &incoming
        && matches!(
            read_binding_some(var).as_deref(),
            Some(SomeValue::Instance(_))
        )
        && read_binding(var) == declared_ref_valuetype(ty.clone(), bookkeeper)
    {
        return Ok(false);
    }
    // Op-result only (`annrpython.py` `consider_op` → `setbinding`):
    // a recompute of `op.type(v)` may feed Flat `Ref(None)` (`result_ty`)
    // after `unaryop.py` `type_SomeObject` stored `SomeTypeOf`. Links
    // and merges do not take this skip.
    if let Incoming::Flat(ValueType::Ref(None)) = &incoming
        && matches!(
            read_binding_some(var).as_deref(),
            Some(SomeValue::TypeOf(_) | SomeValue::Type(_))
        )
    {
        return Ok(false);
    }
    merge_binding(var, incoming, bookkeeper)
}

/// Join `incoming` into `var.annotation`. Instance unions go through
/// `union` (`annrpython.py mergeinputargs`, `binaryop.py
/// pairtype(SomeInstance, SomeInstance).union`) so `can_be_None` is
/// kept. No common base stores the classdef-less root instance
/// (`rclass.py getinstancerepr(None)`). An empty slot keeps `SomeNone`;
/// `SomeNone` then joins any `noneify` shell in either order via
/// `model::union` (`binaryop.py pairtype(SomeObject, SomeNone).union`
/// / `pairtype(SomeNone, SomeObject).union` → `obj.noneify()`).
fn merge_binding(
    var: &Variable,
    incoming: Incoming,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    match incoming {
        Incoming::Flat(ty) => {
            if is_integer_family_flat(&ty)
                && read_binding_some(var)
                    .as_deref()
                    .is_some_and(is_integer_family_shell)
                && let Some(shell) = valuetype_to_someshell(&ty)
            {
                merge_integer_family_binding(var, Rc::new(shell), bookkeeper)
            } else {
                merge_flat(var, ty, bookkeeper)
            }
        }
        Incoming::Annotation(sv) => {
            if matches!(sv.as_ref(), SomeValue::None_(_)) {
                return merge_none_incoming(var, sv);
            }
            if let Some(existing) = read_binding_some(var)
                && matches!(existing.as_ref(), SomeValue::None_(_))
            {
                return store_annotation_union(var, existing.as_ref(), sv.as_ref());
            }
            match sv.as_ref() {
                // `SomeException` is the instance annotation `flowin` gives a
                // raise link's value (`intersection(SomeException, s_case)`);
                // it unions with a `SomeInstance` (`binaryop.py
                // pairtype(SomeException, SomeInstance).union`).
                SomeValue::Instance(_) | SomeValue::Exception(_) => match read_binding_some(var) {
                    None => {
                        *var.annotation.borrow_mut() = Some(sv.clone());
                        Ok(true)
                    }
                    Some(existing)
                        if matches!(
                            existing.as_ref(),
                            SomeValue::Instance(_) | SomeValue::Exception(_)
                        ) =>
                    {
                        Ok(merge_instance_pair(var, existing.as_ref(), sv.as_ref()))
                    }
                    Some(_) => merge_flat(var, somevalue_to_valuetype(&sv), bookkeeper),
                },
                SomeValue::TypeOf(_) | SomeValue::Type(_) => {
                    merge_type_shaped_binding(var, sv, bookkeeper)
                }
                SomeValue::PBC(_)
                    if crate::annotator::model::is_some_constant_type(sv.as_ref()) =>
                {
                    merge_type_shaped_binding(var, sv, bookkeeper)
                }
                SomeValue::Integer(_) | SomeValue::Bool(_) => {
                    merge_integer_family_binding(var, sv, bookkeeper)
                }
                SomeValue::String(_)
                | SomeValue::Char(_)
                | SomeValue::UnicodeString(_)
                | SomeValue::UnicodeCodePoint(_) => merge_str_family_binding(var, sv, bookkeeper),
                SomeValue::Ptr(_) => merge_ptr_family_binding(var, sv, bookkeeper),
                _ => merge_flat(var, somevalue_to_valuetype(&sv), bookkeeper),
            }
        }
    }
}

/// Incoming `SomeNone` (`bookkeeper.py immutablevalue(None)` → `s_None`).
/// Empty slot keeps `SomeNone`; `SomeNone` ∪ `SomeNone` is identity;
/// any other bound shell goes through `union` → `noneify`.
fn merge_none_incoming(var: &Variable, sv: Rc<SomeValue>) -> Result<bool, TyperError> {
    match read_binding_some(var) {
        None => {
            *var.annotation.borrow_mut() = Some(sv);
            Ok(true)
        }
        Some(existing) if matches!(existing.as_ref(), SomeValue::None_(_)) => Ok(false),
        Some(existing) => store_annotation_union(var, existing.as_ref(), sv.as_ref()),
    }
}

/// `annotator::model::union` (`binaryop.py pairtype(SomeObject, SomeNone)
/// .union` / `pairtype(SomeNone, SomeObject).union`). A `noneify` failure
/// (`SomeInteger.noneify` → `SomeObject.noneify`) is `UnionError`.
fn store_annotation_union(
    var: &Variable,
    existing: &SomeValue,
    incoming: &SomeValue,
) -> Result<bool, TyperError> {
    match crate::annotator::model::union(existing, incoming) {
        Ok(u) if u != *existing => {
            stamp_someptr_lltype(var, &u);
            *var.annotation.borrow_mut() = Some(Rc::new(u));
            Ok(true)
        }
        Ok(_) => Ok(false),
        Err(_) => {
            let current = somevalue_to_valuetype(existing);
            let ty = somevalue_to_valuetype(incoming);
            Err(TyperError::message(format!(
                "UnionError: {current:?} ∪ {ty:?} at {} \
                 (binaryop.py pairtype(SomeObject, SomeNone).union)",
                var.name()
            )))
        }
    }
}

/// `bookkeeper.immutablevalue(None)` is `s_None` (`SomeNone()`), including
/// `FunctionGraph::push_const_none` (`Constant(None)`, `NoneRepr`).
fn option_payload_const_none_incoming(kind: &OpKind) -> Option<Incoming> {
    matches!(kind, OpKind::ConstNone).then_some(Incoming::Annotation(Rc::new(s_none())))
}

fn is_str_family_shell(sv: &SomeValue) -> bool {
    matches!(
        sv,
        SomeValue::String(_)
            | SomeValue::Char(_)
            | SomeValue::UnicodeString(_)
            | SomeValue::UnicodeCodePoint(_)
    )
}

fn is_integer_family_shell(sv: &SomeValue) -> bool {
    matches!(sv, SomeValue::Integer(_) | SomeValue::Bool(_))
}

fn is_integer_family_flat(ty: &ValueType) -> bool {
    matches!(ty, ValueType::Int | ValueType::Unsigned | ValueType::Bool)
}

/// `binaryop.py` `pairtype(SomeInteger, SomeInteger).union`. `SomeBool`
/// is a `SomeInteger` subclass so Bool joins here too. Flat `Int`
/// shells as `SomeInteger::default()` (`nonneg=false`); a signed value
/// that is not proven nonneg still UnionErrors against Unsigned.
fn merge_integer_family_binding(
    var: &Variable,
    incoming: Rc<SomeValue>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    match read_binding_some(var) {
        None => {
            *var.annotation.borrow_mut() = Some(incoming);
            Ok(true)
        }
        Some(existing) if is_integer_family_shell(existing.as_ref()) => {
            match crate::annotator::model::union(existing.as_ref(), incoming.as_ref()) {
                Ok(u) if u != *existing => {
                    *var.annotation.borrow_mut() = Some(Rc::new(u));
                    Ok(true)
                }
                Ok(_) => Ok(false),
                Err(_) => {
                    let current = somevalue_to_valuetype(&existing);
                    let ty = somevalue_to_valuetype(&incoming);
                    Err(TyperError::message(format!(
                        "UnionError: {current:?} ∪ {ty:?} at {} \
                         (binaryop.py pairtype(SomeInteger, SomeInteger).union)",
                        var.name()
                    )))
                }
            }
        }
        Some(existing) if matches!(existing.as_ref(), SomeValue::Ptr(_)) => {
            union_ptr_object(var, existing.as_ref(), incoming.as_ref())
        }
        Some(_) => merge_flat(var, somevalue_to_valuetype(&incoming), bookkeeper),
    }
}

/// `llannotation.py` `pairtype(SomePtr, SomePtr).union`. Distinct
/// `ll_ptrtype` is `UnionError`; a non-Ptr cell goes through
/// `merge_flat` (`pairtype(SomeObject, SomeObject).union`).
fn merge_ptr_family_binding(
    var: &Variable,
    incoming: Rc<SomeValue>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    match read_binding_some(var) {
        None => {
            stamp_someptr_lltype(var, incoming.as_ref());
            *var.annotation.borrow_mut() = Some(incoming);
            Ok(true)
        }
        Some(existing) if matches!(existing.as_ref(), SomeValue::Ptr(_)) => {
            // `consider_op` / `setbinding` recomputes the op result.
            // `llannotation.py pairtype(SomePtr, SomePtr).union` returns a
            // fresh non-constant `SomePtr(p1.ll_ptrtype)` (UnionError on
            // different types). `annrpython.py mergeinputargs` /
            // `model.py unionof` keep the old cell only when the union
            // equals it: same `ll_ptrtype` and the same constness/const
            // value stay unchanged (a recomputed `ann_nullptr`
            // `immutablevalue` must not churn); otherwise rebind through
            // `model::union`. Independently minted nullptr constants
            // compare equal through `_abstract_ptr.__eq__`.
            if let (SomeValue::Ptr(existing_ptr), SomeValue::Ptr(incoming_ptr)) =
                (existing.as_ref(), incoming.as_ref())
                && existing_ptr.ll_ptrtype == incoming_ptr.ll_ptrtype
                && someptr_same_const(existing_ptr, incoming_ptr)
            {
                return Ok(false);
            }
            match crate::annotator::model::union(existing.as_ref(), incoming.as_ref()) {
                Ok(u) if u != *existing => {
                    stamp_someptr_lltype(var, &u);
                    *var.annotation.borrow_mut() = Some(Rc::new(u));
                    Ok(true)
                }
                Ok(_) => Ok(false),
                Err(_) => {
                    let current = somevalue_to_valuetype(&existing);
                    let ty = somevalue_to_valuetype(&incoming);
                    Err(TyperError::message(format!(
                        "UnionError: {current:?} ∪ {ty:?} at {} \
                         (llannotation.py pairtype(SomePtr, SomePtr).union)",
                        var.name()
                    )))
                }
            }
        }
        Some(existing) if is_integer_family_shell(existing.as_ref()) => {
            union_ptr_object(var, existing.as_ref(), incoming.as_ref())
        }
        Some(_) => merge_flat(var, somevalue_to_valuetype(&incoming), bookkeeper),
    }
}

/// `llannotation.py` `pairtype(SomePtr, SomeObject).union`.
/// `history.getkind` of `Ptr(FuncType)` is `'int'`, so the flat
/// discriminator is Int, but the shells still UnionError.
fn union_ptr_object(
    var: &Variable,
    existing: &SomeValue,
    incoming: &SomeValue,
) -> Result<bool, TyperError> {
    match crate::annotator::model::union(existing, incoming) {
        Ok(u) if u != *existing => {
            stamp_someptr_lltype(var, &u);
            *var.annotation.borrow_mut() = Some(Rc::new(u));
            Ok(true)
        }
        Ok(_) => Ok(false),
        Err(_) => {
            let current = somevalue_to_valuetype(existing);
            let ty = somevalue_to_valuetype(incoming);
            Err(TyperError::message(format!(
                "UnionError: {current:?} ∪ {ty:?} at {} \
                 (llannotation.py pairtype(SomePtr, SomeObject).union)",
                var.name()
            )))
        }
    }
}

/// `binaryop.py` `pairtype(SomeString, SomeString).union` /
/// `pairtype(SomeChar, SomeString).union`. `bookkeeper.py`
/// `immutablevalue` of a `str` constant lands here as `SomeString` /
/// `SomeChar` instead of flattening through `somevalue_to_valuetype`.
fn merge_str_family_binding(
    var: &Variable,
    incoming: Rc<SomeValue>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    match read_binding_some(var) {
        None => {
            *var.annotation.borrow_mut() = Some(incoming);
            Ok(true)
        }
        Some(existing) if is_str_family_shell(existing.as_ref()) => {
            match crate::annotator::model::union(existing.as_ref(), incoming.as_ref()) {
                Ok(u) if u != *existing => {
                    *var.annotation.borrow_mut() = Some(Rc::new(u));
                    Ok(true)
                }
                Ok(_) => Ok(false),
                Err(_) => merge_flat(var, ValueType::Str, bookkeeper),
            }
        }
        Some(_) => merge_flat(var, ValueType::Str, bookkeeper),
    }
}

fn is_type_shaped(sv: &SomeValue) -> bool {
    matches!(sv, SomeValue::TypeOf(_) | SomeValue::Type(_))
}

/// `binaryop.py pairtype(SomeTypeOf, SomeTypeOf)` merges `is_type_of`;
/// `pairtype(SomeType, SomeType)` / `pairtype(SomeType, SomeConstantType)`
/// / `pairtype(SomeConstantType, SomeType)` are owned by `annotator::union`.
/// Call that first when it already has the arm (PBC ∪ PBC).
fn union_type_shaped(existing: &SomeValue, incoming: &SomeValue) -> Result<SomeValue, TyperError> {
    if let Ok(u) = crate::annotator::model::union(existing, incoming) {
        return Ok(u);
    }
    if let (SomeValue::TypeOf(a), SomeValue::TypeOf(b)) = (existing, incoming) {
        let mut vars = a.is_type_of.clone();
        for v in &b.is_type_of {
            if !vars.iter().any(|e| e == v) {
                vars.push(Rc::clone(v));
            }
        }
        let mut result = SomeTypeOf::new(vars);
        if a.is_constant() && b.is_constant() && a.base.const_box == b.base.const_box {
            result.base.const_box = a.base.const_box.clone();
        }
        return Ok(SomeValue::TypeOf(result));
    }
    Err(TyperError::message(format!(
        "UnionError: type-shaped {existing:?} ∪ {incoming:?} \
         (binaryop.py pairtype(SomeTypeOf, SomeTypeOf) / pairtype(SomeType, SomeType))"
    )))
}

/// `binaryop.py` `pairtype(SomeObject, SomeObject).union`.
fn union_into_binding(
    var: &Variable,
    existing: &SomeValue,
    incoming: &SomeValue,
) -> Result<bool, TyperError> {
    match crate::annotator::model::union(existing, incoming) {
        Ok(u) if u != *existing => {
            *var.annotation.borrow_mut() = Some(Rc::new(u));
            Ok(true)
        }
        Ok(_) => Ok(false),
        Err(_) => {
            let current = somevalue_to_valuetype(existing);
            let ty = somevalue_to_valuetype(incoming);
            Err(TyperError::message(format!(
                "UnionError: {current:?} ∪ {ty:?} at {} \
                 (binaryop.py pairtype(SomeObject, SomeObject).union)",
                var.name()
            )))
        }
    }
}

fn merge_type_shaped_binding(
    var: &Variable,
    incoming: Rc<SomeValue>,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    match read_binding_some(var) {
        None => {
            *var.annotation.borrow_mut() = Some(incoming);
            Ok(true)
        }
        Some(existing)
            if is_type_shaped(existing.as_ref())
                || crate::annotator::model::is_some_constant_type(existing.as_ref()) =>
        {
            let merged = union_type_shaped(existing.as_ref(), incoming.as_ref())?;
            if merged != *existing {
                *var.annotation.borrow_mut() = Some(Rc::new(merged));
                Ok(true)
            } else {
                Ok(false)
            }
        }
        Some(existing) if matches!(existing.as_ref(), SomeValue::Impossible) => {
            merge_flat(var, somevalue_to_valuetype(&incoming), bookkeeper)
        }
        // `binaryop.py` has no `pairtype(SomeType, SomeInstance)` /
        // `pairtype(SomeTypeOf, SomeInstance)`; the mix is
        // `pairtype(SomeObject, SomeObject).union` → UnionError.
        // Flattening through `somevalue_to_valuetype` would shell
        // `Ref(None)` and let `SomeInstance` absorb it.
        Some(existing) => union_into_binding(var, existing.as_ref(), incoming.as_ref()),
    }
}

/// `SomeObject.__eq__` on `const` uses `_abstract_ptr.__eq__` (null-null)
/// is equal). Flow-space `Constant` keys an `LLPtr` by Hashable identity;
/// independently minted `ann_nullptr` cells still match as the same nullptr.
fn someptr_same_const(
    a: &crate::annotator::model::SomePtr,
    b: &crate::annotator::model::SomePtr,
) -> bool {
    match (&a.base.const_box, &b.base.const_box) {
        (None, None) => true,
        (Some(ca), Some(cb)) => match (&ca.value, &cb.value) {
            (ConstValue::LLPtr(pa), ConstValue::LLPtr(pb)) => {
                pa._TYPE == pb._TYPE && pa.as_ref() == pb.as_ref()
            }
            _ => ca == cb,
        },
        _ => false,
    }
}

fn merge_instance_pair(var: &Variable, existing: &SomeValue, incoming_sv: &SomeValue) -> bool {
    match crate::annotator::model::union(existing, incoming_sv) {
        Ok(u) => {
            if u != *existing {
                *var.annotation.borrow_mut() = Some(Rc::new(u));
                true
            } else {
                false
            }
        }
        Err(_) => {
            let can_be_none = match (existing, incoming_sv) {
                (SomeValue::Instance(a), SomeValue::Instance(b)) => a.can_be_none || b.can_be_none,
                _ => false,
            };
            let root =
                SomeValue::Instance(SomeInstance::new(None, can_be_none, Default::default()));
            if root != *existing {
                *var.annotation.borrow_mut() = Some(Rc::new(root));
                true
            } else {
                false
            }
        }
    }
}

fn merge_flat(
    var: &Variable,
    ty: ValueType,
    bookkeeper: Option<&Rc<Bookkeeper>>,
) -> Result<bool, TyperError> {
    let ty = declared_ref_valuetype(ty, bookkeeper);
    // Incoming `Unknown` is bottom (empty source): `union(x, bottom) = x`.
    if matches!(ty, ValueType::Unknown) {
        return Ok(false);
    }
    // Flat `Int` / `Unsigned` / `Bool` into a live Integer/Bool shell
    // keeps `nonneg` via `pairtype(SomeInteger, SomeInteger).union`.
    // `valuetype_to_someshell(Int)` is `nonneg=false`.
    if is_integer_family_flat(&ty)
        && read_binding_some(var)
            .as_deref()
            .is_some_and(is_integer_family_shell)
        && let Some(shell) = valuetype_to_someshell(&ty)
    {
        return merge_integer_family_binding(var, Rc::new(shell), bookkeeper);
    }
    let incoming = shell_for(&ty, bookkeeper);
    // Existing `SomeNone` ∪ a later concrete (`annrpython.py
    // mergeinputargs`; `binaryop.py pairtype(SomeNone, SomeObject).union`).
    // A Flat `Str` after an Option-payload `None` is this reverse of
    // `merge_none_incoming`.
    if let Some(existing) = read_binding_some(var)
        && matches!(existing.as_ref(), SomeValue::None_(_))
        && let Some(incoming_sv) = incoming.as_ref()
    {
        return store_annotation_union(var, existing.as_ref(), incoming_sv);
    }
    if let (Some(existing), Some(incoming_sv)) = (read_binding_some(var), incoming.as_ref())
        && matches!(existing.as_ref(), SomeValue::Instance(_))
        && matches!(incoming_sv, SomeValue::Instance(_))
    {
        Ok(merge_instance_pair(var, existing.as_ref(), incoming_sv))
    } else {
        let current = read_binding(var);
        let merged = union_type(&current, &ty);
        if merged == current {
            // `somevalue_to_valuetype` projects `TypeOf` / `Type` to
            // `Ref(None)`, so a classless instance is the same flat
            // type. `binaryop.py` `pairtype(SomeObject, SomeObject).union`
            // still raises.
            if let Some(existing) = read_binding_some(var)
                && matches!(existing.as_ref(), SomeValue::TypeOf(_) | SomeValue::Type(_))
                && let Some(incoming_sv) = incoming.as_ref()
            {
                return union_into_binding(var, existing.as_ref(), incoming_sv);
            }
            Ok(false)
        } else if matches!(merged, ValueType::Unknown)
            && !matches!(current, ValueType::Unknown)
            && !matches!(ty, ValueType::Unknown)
        {
            // `union_type` `_` arm: two bound concretes. Upstream
            // `binaryop.py` `pairtype(SomeObject, SomeObject).union`
            // raises `UnionError(obj1, obj2)`.
            Err(TyperError::message(format!(
                "UnionError: {current:?} ∪ {ty:?} at {} (binaryop.py pairtype(SomeObject, SomeObject).union)",
                var.name()
            )))
        } else {
            setbinding_with(var, merged, bookkeeper);
            Ok(true)
        }
    }
}

fn const_value_type(value: &ConstValue) -> ValueType {
    match value {
        ConstValue::Int(_)
        | ConstValue::RInt(_, _, _)
        | ConstValue::SpecTag(_)
        | ConstValue::AddressOffset(_)
        | ConstValue::InheritanceId { .. }
        | ConstValue::Vtable { .. }
        | ConstValue::LLAddress(_)
        | ConstValue::AddressAsInt(_)
        | ConstValue::UniChar(_) => ValueType::Int,
        // `bookkeeper.py immutablevalue`: a bool constant is `SomeBool`.
        ConstValue::Bool(_) => ValueType::Bool,
        ConstValue::UInt(_) => ValueType::Unsigned,
        ConstValue::Int128(_) => ValueType::Int128,
        ConstValue::UInt128(_) => ValueType::UInt128,
        // `lltype.typeOf` of a prebuilt long raises OverflowError; this
        // function has no error channel, same as Placeholder.
        ConstValue::Long(_) => ValueType::Unknown,
        ConstValue::Float(_) | ConstValue::LongFloat(_) => ValueType::Float,
        ConstValue::SingleFloat(_) => ValueType::SingleFloat,
        ConstValue::Placeholder => ValueType::Unknown,
        // `bookkeeper.py immutablevalue` `issubclass(tp, str)` →
        // `SomeString` / `SomeChar`. Link constants take that shell
        // when a bookkeeper is present (`incoming_from_link_arg`);
        // the flat fallback is `Str` (`rstr.py` one string type).
        ConstValue::ByteStr(_) | ConstValue::UniStr(_) => ValueType::Str,
        // RPython `Constant(None)` is annotated as `SomeNone`
        // (`rpython/annotator/annrpython.py annotation immutablevalue(None)`
        // → `SomeNone()` per `annotator/model.py`), distinct from
        // `SomeInteger` / `SomeString`.  Pyre's `ValueType` lacks a
        // dedicated `SomeNone` variant, so collapse to `Ref` — the
        // closest match for the dominant downstream consumer where
        // None flows into a `Ptr` target and the rtyper emits
        // `inputconst(Ptr, None)` per `pairtype(NoneRepr, Repr).
        // convert_from_to` (`rpython/rtyper/rnone.py`).  For the
        // `Constant(None) → NoneRepr` target case (where the rtyper
        // returns `inputconst(Void, None)` per `rnone.py`),
        // construction sites such as `set_return` write the target
        // repr onto `Constant.concretetype`; the rtyping-layer
        // projection at `legacy_resolve::link_arg_concrete_type` then
        // honours that hint to materialise `Void` without forcing
        // every None through the annotation layer as `Void`.
        ConstValue::None
        | ConstValue::Atom(_)
        | ConstValue::Dict(_)
        | ConstValue::Tuple(_)
        | ConstValue::List(_)
        | ConstValue::Graphs(_)
        | ConstValue::LowLevelType(_)
        | ConstValue::Code(_)
        | ConstValue::Function(_)
        | ConstValue::HostObject(_)
        | ConstValue::ErrorCarrierClass
        | ConstValue::Opaque(_) => ValueType::Ref(None),
        // `history.getkind` of `Ptr(FuncType)` is `'int'` (`FuncType._gckind
        // == 'raw'`). GC and other raw pointees stay `Ref` here.
        ConstValue::LLPtr(p) => match &p._TYPE.TO {
            crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Func(_) => ValueType::Int,
            _ => ValueType::Ref(None),
        },
        // Bare-constant repr selection after annotation: one FrozenDesc
        // (`getFrozenPBCRepr` → `SingleFrozenPBCRepr`).
        // `SingleFrozenPBCRepr.lowleveltype` is `Void`; `history.getkind(Void)`
        // is `"void"`. `follow_link` does not build the annotation shell
        // from this arm (`valuetype_to_someshell(Void)` is BOTTOM); it
        // writes `bookkeeper.immutablevalue` (`SomePBC`).
        ConstValue::Repr(_) | ConstValue::Desc(_) => ValueType::Void,
    }
}

/// Infer the output type of an operation from its inputs.
///
/// RPython equivalent: annotator dispatch (e.g., `annotate_int_add`
/// returns `SomeInteger()`).
/// `rstr.py` `mallocstr` → `malloc(STR, n)` → `Ptr(STR)` / `SomeString`.
#[allow(non_snake_case)]
fn malloc_owner_is_str(
    owner: &str,
    TYPE: Option<&crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
) -> bool {
    if crate::front::mir::is_str_family_class_root(owner)
        || crate::front::mir::is_rstr_str_layout_declaration(owner)
    {
        return true;
    }
    let Some(t) = TYPE else {
        return false;
    };
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    let name = match t {
        LowLevelType::Struct(s) => s._name.as_str(),
        LowLevelType::Ptr(p) => match &p.TO {
            PtrTarget::Struct(s) => s._name.as_str(),
            _ => return false,
        },
        _ => return false,
    };
    crate::front::mir::is_str_family_class_root(name)
        || crate::front::mir::is_rstr_str_layout_declaration(name)
}

fn malloc_new_result_type(owner: &str) -> ValueType {
    if malloc_owner_is_str(owner, None) {
        ValueType::Str
    } else {
        ValueType::Ref(Some(owner.to_string()))
    }
}

fn infer_op_type(kind: &OpKind) -> ValueType {
    match kind {
        OpKind::Input { ty, .. } => ty.clone(),
        OpKind::ConstInt(_) | OpKind::ConstFnAddr { .. } | OpKind::ConstVtable { .. } => {
            ValueType::Int
        }
        OpKind::ConstUInt(_) => ValueType::Unsigned,
        OpKind::ConstInt128(_) => ValueType::Int128,
        OpKind::ConstSingleFloat(_) => ValueType::SingleFloat,
        OpKind::ConstUInt128(_) => ValueType::UInt128,
        OpKind::ConstBool(_) => ValueType::Bool,
        // `_we_are_jitted` symbolic carries its own concretetype
        // (`Bool` for `we_are_jitted() -> bool`).
        OpKind::ConstSymbolic { ty, .. } => ty.clone(),
        OpKind::ConstFloat(_) => ValueType::Float,
        // rstr `Ptr(STR)` (`rstr.py` `StringRepr.convert_const`).
        OpKind::ConstStr(_) => ValueType::Str,
        // Wrapped immortal `W_UnicodeObject` (Python str), not rstr.
        // Singleton instance pointer (unit-variant PBC).  The legacy
        // annotator sees this as a plain ref-typed value; concrete
        // class identity stays in the `HostObject` carrier itself.
        OpKind::ConstInternedStr(_)
        | OpKind::ConstRef(_)
        | OpKind::ConstPrebuilt { .. }
        | OpKind::ConstRefNull
        | OpKind::ConstRefAddr(_) => {
            ValueType::Ref(None)
        }
        // The annotator `None` constant is `Void`-typed (`concretetype =
        // lltype.Void`), not a ref.  Only reaches the legacy annotator in a
        // graph that drops before `decompose_slice_args` consumes the
        // getslice `stop` operand (which discards it for `[start:]`).
        OpKind::ConstNone => ValueType::Void,
        OpKind::RawLoad { item_ty, .. } | OpKind::GcLoadIndexed { item_ty, .. } => {
            item_ty.clone()
        }
        OpKind::LoadThroughPtr { raw, .. } => {
            crate::model::load_through_ptr_item_ty(raw.as_ref())
        }
        OpKind::RawStore { .. } => ValueType::Void,
        OpKind::FieldRead { ty, .. } => ty.clone(),
        OpKind::FieldWrite { .. } => ValueType::Void,
        // `rstr.py` `mallocstr` → `malloc(STR, n)` → `Ptr(STR)` /
        // `SomeString`. A str-family owner is `Str`, not `Ref(PyObject)`.
        OpKind::New { owner, .. } => malloc_new_result_type(owner),
        OpKind::NewWithVtable { owner, .. } => malloc_new_result_type(owner),
        // Fixed-size `lltype.malloc(T, flavor='raw')` returns a Signed
        // address except str-family TYPE/owner (`mallocstr`). Immortal
        // `alloc_varsize_with_gc_header_immortal` of a STR is dest-Str
        // after the Call (`malloc_varsize` → `llmemory.GCREF`, then
        // `GCRefRepr.convert_from_to`). `lltype.free` returns nothing.
        OpKind::RawMalloc { owner, TYPE, .. } => {
            if malloc_owner_is_str(owner, TYPE.as_ref()) {
                ValueType::Str
            } else {
                ValueType::Int
            }
        }
        OpKind::RawFree { .. } => ValueType::Void,
        // `new_array_clear` yields a `Ref` to the freshly allocated,
        // zero-cleared items array (`Ptr(GcArray(OBJECTPTR))`).
        OpKind::NewArray { .. } | OpKind::NewArrayClear { .. } => ValueType::Ref(None),
        // `newlist_clear` yields a `Ref` to the freshly allocated
        // resizable-list `GcStruct` header (the `"list"` struct).
        OpKind::NewListClear { .. } => ValueType::Ref(None),
        OpKind::ArrayRead { item_ty, .. } => item_ty.clone(),
        OpKind::ArrayLen { .. } => ValueType::Int,
        OpKind::ArrayWrite { .. } => ValueType::Void,
        OpKind::InteriorFieldRead { item_ty, .. } => item_ty.clone(),
        OpKind::InteriorFieldWrite { .. } => ValueType::Void,
        OpKind::InteriorPtrExpose { ty, .. } => ty.clone(),
        OpKind::StoreThroughPtr { .. } => ValueType::Void,
        // Frontend `DecodedConst::Str` is `Call(["__str_const", text])`
        // (`is_str_const_define`) with `result_ty: Ref(None)` (`getkind`
        // of rstr `Ptr(STR)` is `'r'`). Upstream that value is a bare
        // Constant; `bookkeeper.py immutablevalue` `issubclass(tp, str)`
        // → `SomeString`. `rstr.py` `StringRepr.convert_const`.
        OpKind::Call { .. } if crate::model::is_str_const_define(kind) => ValueType::Str,
        OpKind::Call {
            result_ty,
            target,
            args,
            ..
        } => {
            // When `result_ty` is `Ref(Some(root))` and the dest is
            // str-family, return `Str` (`is_str_family_class_root`;
            // `rstr.py` one string type). `Ref(None)` of a non-literal
            // callee stays `Ref` — residual `'r'` needs the callee
            // graph (`cutover.rs` `declared_return_annotation`).
            if let ValueType::Ref(Some(root)) = result_ty
                && crate::front::mir::is_str_family_class_root(root)
            {
                return ValueType::Str;
            }
            if result_ty != &ValueType::Unknown {
                return result_ty.clone();
            }
            infer_call_result_type(target, args)
        }
        OpKind::GuardTrue { .. } | OpKind::GuardFalse { .. } => ValueType::Void,
        OpKind::VableFieldRead { ty, .. } => ty.clone(),
        OpKind::VableFieldWrite { .. } => ValueType::Void,
        OpKind::VableArrayRead { item_ty, .. } => item_ty.clone(),
        OpKind::VableArrayWrite { .. } => ValueType::Void,
        // `arraylen_vable/rdd>i` — a length is a `Signed`, never the
        // element kind.
        OpKind::VableArrayLen { .. } => ValueType::Int,
        OpKind::UnaryOp {
            op,
            operand,
            result_ty,
        } if op == "same_as" => {
            if result_ty != &ValueType::Unknown {
                result_ty.clone()
            } else {
                read_binding(operand)
            }
        }
        // `hint(v, ...)` returns `v` unchanged — `rlib/jit.py:hint` is
        // identity at the annotation level, so the result carries the
        // operand's type (the same dispatch as `same_as`).
        OpKind::Hint { value, .. } => read_binding(value),
        // RPython `rfloat.py:rtype_neg` / `intop.py:rtype_neg`: `neg`
        // preserves the operand's lowleveltype (Float vs Int).  Pyre's
        // pre-jtransform graph emits a single `OpKind::UnaryOp` op="neg"
        // for both kinds, so resolve from the operand annotation when
        // `result_ty` is still Unknown.  Without this, `-z` where `z:
        // f64` annotates to Int (the previous default), which then
        // poisons every downstream phi-merge inputarg via union(Int,
        // Float) → Unknown (`rtyper.py setconcretetype` has no default).
        OpKind::UnaryOp {
            op,
            operand,
            result_ty,
        } if op == "neg" => {
            if result_ty != &ValueType::Unknown {
                result_ty.clone()
            } else {
                // RPython `intop.rtype_neg` / `rfloat.rtype_neg` dispatch
                // on the operand `SomeValue`'s lowleveltype.  Read the
                // orthodox `Variable.annotation` cell so a Float operand
                // keeps its Float result; absent/Unknown-cleared
                // operands default to Int matching the historical
                // `.types.get(...).unwrap_or(Int)` semantics for the
                // dominant "operand not yet annotated" case.
                read_binding_some(operand)
                    .map(|s| somevalue_to_valuetype(&s))
                    .unwrap_or(ValueType::Int)
            }
        }
        OpKind::BinOp { result_ty, .. } | OpKind::UnaryOp { result_ty, .. } => {
            if result_ty != &ValueType::Unknown {
                result_ty.clone()
            } else {
                ValueType::Int // Arithmetic defaults to Int
            }
        }
        OpKind::VableForce { .. }
        | OpKind::Live { .. }
        | OpKind::GuardValue { .. }
        | OpKind::JitDebug { .. }
        | OpKind::AssertGreen { .. }
        | OpKind::RecordKnownResult { .. }
        // jtransform.py — `record_quasiimmut_field` has no result.
        | OpKind::RecordQuasiImmutField { .. }
        | OpKind::JitForceQuasiImmutable { .. }
        // jtransform.py:1707,1718 — jit_merge_point / loop_header have no
        // result; upstream emits them with `op1 = SpaceOperation(..., None)`.
        | OpKind::JitMergePoint { .. }
        | OpKind::LoopHeader { .. } => ValueType::Void,
        OpKind::CurrentTraceLength => ValueType::Int,
        // `jit.isconstant` / `jit.isvirtual` are declared at
        // `rlib/jit.py` returning `NonConstant(False)` — a
        // Python `bool`.  RPython annotates them as `SomeBool`, not
        // `SomeInteger`.
        OpKind::IsConstant { .. } | OpKind::IsVirtual { .. } => ValueType::Bool,
        // `isinstance(x, T)` is semantically a `bool`; the carried
        // `result_ty` is only a constructor hint and may be left as
        // `Unknown` by frontends that did not set it explicitly.
        // Returning `Unknown` here widens phi merges and degrades
        // downstream typing; enforce `Bool` directly so the inferred
        // type matches `rclass.py InstanceRepr.rtype_isinstance`'s
        // `LowLevelType::Bool` result.
        OpKind::IsInstance { .. } => ValueType::Bool,
        // The class pointer, as the hint ops carry it.
        OpKind::GuardClass { .. } => ValueType::Int,
        OpKind::IndirectCall { result_ty, .. } => result_ty.clone(),
        OpKind::CallElidable { result_kind, .. }
        | OpKind::CallResidual { result_kind, .. }
        | OpKind::CallMayForce { result_kind, .. }
        | OpKind::InlineCall { result_kind, .. }
        | OpKind::RecursiveCall { result_kind, .. }
        | OpKind::ConditionalCallValue { result_kind, .. } => kind_char_to_value_type(*result_kind),
        OpKind::ConditionalCall { .. } => ValueType::Void,
        OpKind::Abort { .. } => ValueType::Unknown,
        // `newtuple` yields a `Ref` to the freshly allocated tuple
        // object (RPython `SomeTuple` lowers to `Ptr<GcStruct>`).
        OpKind::NewTuple { .. } => ValueType::Ref(None),
        // `newlist` yields a `Ref` to the freshly allocated list object
        // (RPython `SomeList` lowers to `Ptr<GcStruct>`).
        OpKind::NewList { .. } => ValueType::Ref(None),
        // `getslice` yields a `Ref` to the freshly copied list object
        // (RPython `SomeList` lowers to `Ptr<GcStruct>`).
        OpKind::GetSlice { .. } => ValueType::Ref(None),
        OpKind::ExtendWithCharp { .. } => ValueType::Void,
        // Already-lowered blackhole opnames (`strlen` / `strgetitem` /
        // `newstr` / …).  Spine B plants these from `jtransform_opname`;
        // Skip-spine string helpers and `__string_byte_getitem` /
        // `__strlen` rewrites plant the same opnames on Spine A so
        // `pyre_cpu` `bh_str*` can see a `W_UnicodeObject`.  The result
        // kind is a function of the opname.
        OpKind::LoweredBlackholeOp { opname, .. } => match opname.as_str() {
            "strlen" | "unicodelen" | "strgetitem" | "unicodegetitem" => ValueType::Int,
            // `n <= m < p`, a bool in the signed register bank.
            "int_between" => ValueType::Bool,
            // `llop.threadlocalref_addr` RESULTTYPE is Address;
            // `history.getkind` of Address is `'int'`.
            "threadlocalref_addr" => ValueType::Int,
            "newstr" | "newunicode" => ValueType::Ref(None),
            "strsetitem" | "unicodesetitem" | "copystrcontent" | "copyunicodecontent" => {
                ValueType::Void
            }
            _ => ValueType::Unknown,
        },
        // `LoadStatic` carries the declared `ValueType` of the static
        // directly (extracted from the `syn::Item::Static.ty` at
        // `register::extract_static_decls`).
        OpKind::LoadStatic { ty, .. } => ty.clone(),
    }
}

fn kind_char_to_value_type(kind: char) -> ValueType {
    match kind {
        'i' => ValueType::Int,
        'r' => ValueType::Ref(None),
        'f' => ValueType::Float,
        'v' => ValueType::Void,
        _ => ValueType::Unknown,
    }
}

fn infer_call_result_type(
    target: &crate::model::CallTarget,
    args: &[crate::model::LinkArg],
) -> ValueType {
    if crate::call::is_int_arithmetic_target(target) {
        return ValueType::Int;
    }
    // Same synthetic as `is_str_const_define`, for a `result_ty: Unknown`
    // call that did not take the dedicated arm.
    if matches!(
        target,
        CallTarget::FunctionPath { segments, .. }
            if args.is_empty() && segments.len() == 2 && segments[0] == "__str_const"
    ) {
        return ValueType::Str;
    }
    ValueType::Unknown
}

/// Merge two annotations (RPython `unionof()`).
///
/// `Unknown` is identity here (bottom / unbound). The `_` arm is the
/// conflict of two bound concretes; [`merge_flat`] reports
/// `binaryop.py` `pairtype(SomeObject, SomeObject).union` as `UnionError`.
fn union_type(a: &ValueType, b: &ValueType) -> ValueType {
    if a == b {
        return a.clone();
    }
    match (a, b) {
        (ValueType::Unknown, other) | (other, ValueType::Unknown) => {
            if other == &ValueType::Unknown {
                ValueType::Unknown
            } else {
                other.clone()
            }
        }
        (ValueType::Ref(_), ValueType::Ref(_)) => ValueType::Ref(None),
        // SomeBool ⊂ SomeInteger: `pair(SomeBool, SomeInteger).union`
        // resolves by inheritance to `pair(SomeInteger, SomeInteger).union`
        // (`binaryop.py`; there is no `pairtype(SomeBool, SomeInteger)`
        // override).  SomeBool is `nonneg=True, unsigned=False,
        // knowntype=bool` (`model.py`); bool→int is normalised at
        // `binaryop.py`.  Against signed Int the same-signedness
        // branch returns SomeInteger(knowntype=int) = Int.  Against Unsigned
        // (`unsigned=True, nonneg=True, knowntype=r_uint`) the differing-
        // signedness branch reaches `elif t1 is int` with `int1.nonneg ==
        // True`, so NO UnionError fires and `knowntype = r_uint` →
        // SomeInteger(unsigned) = Unsigned (`binaryop.py`).  The
        // UnionError at `binaryop.py` is reserved for SIGNED Int
        // (`nonneg=False`) ∪ Unsigned — the `(Int, Unsigned)` case left to
        // the `_` arm below.
        (ValueType::Bool, ValueType::Int) | (ValueType::Int, ValueType::Bool) => ValueType::Int,
        (ValueType::Bool, ValueType::Unsigned) | (ValueType::Unsigned, ValueType::Bool) => {
            ValueType::Unsigned
        }
        _ => ValueType::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        CallTarget, ExitSwitch, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, ValueType,
        VecFieldPart, exception_exitcase, overflowerror_exitcase,
    };

    #[test]
    fn shell_for_str_family_ref_is_somestring_even_with_struct_rows() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::model::{SomeString, SomeValue, union};
        let bk = Rc::new(Bookkeeper::new());
        let mut fields = crate::front::StructFieldRegistry::default();
        fields.fields.insert(
            "string::String".to_string(),
            vec![
                ("cap".to_string(), "usize".to_string()),
                ("ptr".to_string(), "*mut u8".to_string()),
                ("len".to_string(), "usize".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));
        let shell = shell_for(
            &ValueType::Ref(Some("string::String".to_string())),
            Some(&bk),
        )
        .expect("str-family Ref must project");
        let SomeValue::String(s) = &shell else {
            panic!(
                "str-family Ref must stay SomeString when String has struct rows, got {shell:?}"
            );
        };
        assert!(
            !s.inner.no_nul,
            "str-family Ref is SomeString(no_nul=False) (SomeString.__init__ default)"
        );
        let s_new = SomeValue::String(SomeString::new(false, false));
        let joined = union(&shell, &s_new).expect("str-family Ref must union with String::new()");
        assert!(
            matches!(joined, SomeValue::String(_)),
            "str-family Ref ∪ String::new() must stay SomeString, got {joined:?}"
        );
    }

    #[test]
    fn annotates_const_int() {
        let mut graph = FunctionGraph::new("test");
        let entry = graph.startblock;
        let v_var = graph
            .push_op_var(entry, OpKind::ConstInt(42), true)
            .unwrap();
        graph.set_return(entry, Some(v_var.clone()));

        annotate(&graph);
        assert_eq!(read_binding(&v_var), ValueType::Int);
    }

    #[test]
    fn const_repr_predicts_single_frozen_pbc_void() {
        // `SingleFrozenPBCRepr.lowleveltype` is `Void` (`rpbc.py`).
        let repr = ConstValue::Repr(crate::flowspace::model::ReprConst::new(
            crate::translator::rtyper::rint::signed_repr(),
        ));
        assert_eq!(const_value_type(&repr), ValueType::Void);
    }

    #[test]
    fn classed_non_freeze_input_is_instance_not_void() {
        // `*const ExecutionContext` is a classed pointer, not a freeze
        // PBC. Leftover Input must carry the ClassDef so rtype is GcRef
        // (`rclass.py` InstanceRepr), matching two-phase, not Void.
        use crate::front::StructFieldRegistry;

        let bk = Rc::new(Bookkeeper::new());
        let interned = bk.intern_class_by_qualname("Q2ExecCtx");
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2ExecCtx".to_string(),
            vec![("topframeref".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let _ = bk.getuniqueclassdef(&interned).expect("classdef");

        let mut graph = FunctionGraph::new("classed_non_freeze_input");
        let entry = graph.startblock;
        let ctx_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "execution_context".into(),
                    ty: ValueType::Ref(Some("Q2ExecCtx".into())),
                    class_root: Some("Q2ExecCtx".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(ctx_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&ctx_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.classdef.is_some(), "classed Input must keep ClassDef");
            }
            other => panic!("expected classed SomeInstance, got {other:?}"),
        }
        assert_eq!(
            read_binding(&ctx_var),
            ValueType::Ref(Some("Q2ExecCtx".into()))
        );
    }

    #[test]
    fn raw_const_ptr_input_is_instance_not_void() {
        // `*const T` Input spelling is the intern key. A freeze class
        // unique-interns Void (`rpbc.py` `getFrozenPBCRepr`); the live
        // pointer-word argument is SomeInstance (`llannotation.py`
        // `lltype_to_annotation`).
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = Rc::new(Bookkeeper::new());
        // Freeze harvest names the class; intern fill's Input key is
        // the pointer word (`*const T`).
        let interned = bk.intern_class_by_qualname("*const Q2ExecCtx");
        bk.set_freeze_classes(HashMap::from([("Q2ExecCtx".to_string(), true)]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "*const Q2ExecCtx".to_string(),
            vec![("topframeref".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk.getuniqueclassdef(&interned).expect("classdef");
        bk.intern_prebuilt_instance(0x4000, &classdef)
            .expect("unique intern of pointer-word ClassDef");

        let mut graph = FunctionGraph::new("raw_const_ptr_input");
        let entry = graph.startblock;
        let ctx_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "execution_context".into(),
                    ty: ValueType::Ref(Some("*const Q2ExecCtx".into())),
                    class_root: Some("*const Q2ExecCtx".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(ctx_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&ctx_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.classdef.is_some(), "*const Input must keep ClassDef");
            }
            other => panic!("expected classed SomeInstance, got {other:?}"),
        }
        assert_ne!(read_binding(&ctx_var), ValueType::Void);
    }

    #[test]
    fn raw_mut_ptr_gc_varsize_input_is_someptr_not_rclass_instance() {
        // `dealloc_typed_items_block(block: *mut TypedItemsBlock)` compares
        // its Input formal against `ll_prebuilt_empty_int_items_block()`
        // (`Ptr(GcStruct TypedItemsBlock)`). The legacy walker must annotate
        // the `*mut TypedItemsBlock` Input as `SomePtr(Ptr(GcStruct))` instead
        // of interning a synthetic `*mut TypedItemsBlock` ClassDef.
        use crate::front::StructFieldRegistry;
        use crate::translator::rtyper::lltypesystem::lltype::{GcKind, PtrTarget};

        let owner = "TypedItemsBlock";
        let owner_id = majit_ir::descr::StructId::from_canonical(owner);
        let _ids =
            crate::test_support::register_struct_ids_serialized(std::collections::HashMap::from([
                (owner.to_string(), Some(owner_id)),
            ]));

        let bk = Rc::new(Bookkeeper::new());
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            owner.to_string(),
            vec![
                ("capacity".to_string(), "usize".to_string()),
                ("items".to_string(), "[u64; 0]".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));

        let mut cc = crate::call::CallControl::new();
        cc.set_struct_layout(
            owner_id,
            crate::call::StructLayout {
                size: 8,
                align: 8,
                gckind: GcKind::Gc,
                repr_transparent: false,
                fields: vec![
                    crate::call::StructFieldLayout {
                        name: "capacity".into(),
                        offset: 0,
                        size: 8,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                    crate::call::StructFieldLayout {
                        name: "items".into(),
                        offset: 8,
                        size: 0,
                        flag: majit_ir::descr::ArrayFlag::Unsigned,
                        field_type: majit_ir::value::Type::Int,
                        rank: None,
                    },
                ],
                host: None,
                ll_struct: std::cell::RefCell::new(None),
                ll_struct_by_args: std::cell::RefCell::new(std::collections::HashMap::new()),
            },
        );
        bk.set_struct_layouts(cc.struct_layouts_handle());

        let mut graph = FunctionGraph::new("dealloc_typed_items_block");
        let entry = graph.startblock;
        let block_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "block".into(),
                    ty: ValueType::Ref(Some("*mut TypedItemsBlock".into())),
                    class_root: Some("*mut TypedItemsBlock".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(block_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));

        match read_binding_some(&block_var).as_deref() {
            Some(SomeValue::Ptr(ptr)) => match &ptr.ll_ptrtype.TO {
                PtrTarget::Struct(st) => {
                    assert_eq!(st._name, owner);
                    assert_eq!(st._gckind, GcKind::Gc);
                }
                other => panic!("expected Ptr(GcStruct), got {other:?}"),
            },
            other => panic!("expected SomePtr for *mut TypedItemsBlock, got {other:?}"),
        }
        assert!(
            !bk.struct_root_classes()
                .contains_key("*mut TypedItemsBlock"),
            "must not mint a synthetic *mut TypedItemsBlock ClassDef"
        );
    }

    #[test]
    fn classed_freeze_live_input_is_instance_not_pbc() {
        // Unique intern of a freeze class is MixLevel `self` only
        // (`annlowlevel.py` `MixLevelHelperAnnotator`). A live
        // class-spelling Input is SomeInstance so leftover does not
        // union PBC ∪ Instance (`rpbc.py` `getFrozenPBCRepr`).
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = Rc::new(Bookkeeper::new());
        let interned = bk.intern_class_by_qualname("Q2ExecCtx");
        bk.set_freeze_classes(HashMap::from([("Q2ExecCtx".to_string(), true)]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2ExecCtx".to_string(),
            vec![("topframeref".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk.getuniqueclassdef(&interned).expect("classdef");
        bk.intern_prebuilt_instance(0x4000, &classdef)
            .expect("unique intern of freeze class");

        let mut graph = FunctionGraph::new("eval_loop_jit_portal");
        let entry = graph.startblock;
        let ctx_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "ec".into(),
                    ty: ValueType::Ref(Some("Q2ExecCtx".into())),
                    class_root: Some("Q2ExecCtx".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(ctx_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&ctx_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(
                    inst.classdef.is_some(),
                    "live freeze-class Input keeps ClassDef"
                );
            }
            other => panic!("expected live SomeInstance, got {other:?}"),
        }
        assert_ne!(read_binding(&ctx_var), ValueType::Void);
    }

    #[test]
    fn runtime_self_pointer_word_stays_instance_with_frozen_prebuilt() {
        // One registered prebuilt does not identify a live self argument.
        use crate::front::StructFieldRegistry;
        use std::collections::HashMap;

        let bk = Rc::new(Bookkeeper::new());
        // Unique intern is the freeze class, not the `*const T` intern key.
        let interned = bk.intern_class_by_qualname("Q2ExecCtx");
        let _ptr = bk.intern_class_by_qualname("*const Q2ExecCtx");
        bk.set_freeze_classes(HashMap::from([("Q2ExecCtx".to_string(), true)]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2ExecCtx".to_string(),
            vec![("topframeref".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let classdef = bk.getuniqueclassdef(&interned).expect("classdef");
        bk.intern_prebuilt_instance(0x4000, &classdef)
            .expect("unique intern of freeze class");

        let mut graph = FunctionGraph::new("mixlevel_self_ptr");
        let entry = graph.startblock;
        let self_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("*const Q2ExecCtx".into())),
                    class_root: Some("*const Q2ExecCtx".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(self_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        assert!(matches!(
            read_binding_some(&self_var).as_deref(),
            Some(SomeValue::Instance(_))
        ));
        assert_ne!(read_binding(&self_var), ValueType::Void);
    }

    #[test]
    fn mixlevel_self_of_raising_freeze_guard_is_instance() {
        // `executioncontext.py` `ExecutionContext._freeze_` raises.
        // A UserFunction `_freeze_` without harvest is not FrozenDesc
        // (`bookkeeper.py` `immutablevalue` `assert x._freeze_() is True`).
        // Leftover MixLevel `self` is SomeInstance (`llannotation.py`
        // `lltype_to_annotation`).
        use crate::flowspace::model::{ConstValue, Constant, GraphFunc, HostObject};
        use crate::front::StructFieldRegistry;

        let bk = Rc::new(Bookkeeper::new());
        let interned = bk.intern_class_by_qualname("Q2LiveCtx");
        let globals = Constant::new(ConstValue::Dict(std::sync::Arc::new(
            indexmap::IndexMap::new(),
        )));
        interned.class_set(
            "_freeze_",
            ConstValue::HostObject(HostObject::new_user_function(GraphFunc::new(
                "Q2LiveCtx._freeze_",
                globals,
            ))),
        );
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2LiveCtx".to_string(),
            vec![("topframeref".to_string(), "i64".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let _ = bk.getuniqueclassdef(&interned).expect("classdef");

        let mut graph = FunctionGraph::new("gettopframe");
        let entry = graph.startblock;
        let self_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("Q2LiveCtx".into())),
                    class_root: Some("Q2LiveCtx".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(self_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&self_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.classdef.is_some(), "live MixLevel self keeps ClassDef");
            }
            other => panic!("expected SomeInstance, got {other:?}"),
        }
        assert_ne!(read_binding(&self_var), ValueType::Void);
    }

    #[test]
    fn mixlevel_self_str_family_stays_somestring() {
        // rstr `STR` (`rstr.py`) leftover MixLevel `self` is SomeString
        // even when intern has a Wtf8 / String ClassDef.
        use crate::front::StructFieldRegistry;

        let bk = Rc::new(Bookkeeper::new());
        let interned = bk.intern_class_by_qualname("string::String");
        let mut fields = StructFieldRegistry::default();
        fields.fields.insert(
            "string::String".to_string(),
            vec![
                ("cap".to_string(), "usize".to_string()),
                ("ptr".to_string(), "*mut u8".to_string()),
                ("len".to_string(), "usize".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(fields));
        let _ = bk.getuniqueclassdef(&interned).expect("string classdef");

        let mut graph = FunctionGraph::new("str_mixlevel_self");
        let entry = graph.startblock;
        let self_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("string::String".into())),
                    class_root: Some("string::String".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(self_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&self_var).as_deref() {
            Some(SomeValue::String(_)) => {}
            other => panic!("expected leftover str-family SomeString, got {other:?}"),
        }
        assert_eq!(read_binding(&self_var), ValueType::Str);
    }

    #[test]
    fn option_string_input_is_not_option_instance() {
        // Intern has a ClassDef for `option::Option<String>`
        // (`__discriminant`). Leftover Input noneifies to the payload
        // (`model.py` `SomeObject.noneify`); SomeInstance(Option) ∪ Str
        // is `unwrap_or_default` UnionError.
        use crate::front::StructFieldRegistry;

        let bk = Rc::new(Bookkeeper::new());
        let interned = bk.intern_class_by_qualname("option::Option<String>");
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "option::Option<String>".to_string(),
            vec![
                ("__discriminant".to_string(), "u32".to_string()),
                ("__pos_0".to_string(), "String".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));
        let _ = bk.getuniqueclassdef(&interned).expect("option classdef");

        let mut graph = FunctionGraph::new("option_string_input");
        let entry = graph.startblock;
        let opt_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("option::Option<String>".into())),
                    class_root: Some("option::Option<String>".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(opt_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&opt_var).as_deref() {
            Some(SomeValue::String(_)) => {}
            other => panic!("expected SomeString noneify, got {other:?}"),
        }
        assert_eq!(read_binding(&opt_var), ValueType::Str);
    }

    #[test]
    fn option_box_input_peels_to_pointee_instance() {
        // `Option<Box<T>>` is T can_be_None (`llannotation.py`
        // `lltype_to_annotation` / `model.py` noneify).
        use crate::front::StructFieldRegistry;

        let bk = Rc::new(Bookkeeper::new());
        let ctx = bk.intern_class_by_qualname("Q2BoxCtx");
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2BoxCtx".to_string(),
            vec![("previous".to_string(), "Option<Box<Q2BoxCtx>>".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let _ = bk.getuniqueclassdef(&ctx).expect("ctx classdef");

        let mut graph = FunctionGraph::new("option_box_input");
        let entry = graph.startblock;
        let ctx_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "ctx".into(),
                    ty: ValueType::Ref(Some("Option<Box<Q2BoxCtx>>".into())),
                    class_root: Some("Option<Box<Q2BoxCtx>>".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(ctx_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&ctx_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.classdef.is_some(), "peeled T must keep ClassDef");
                assert!(inst.can_be_none, "Option<Box<T>> is can_be_None");
            }
            other => panic!("expected SomeInstance(Q2BoxCtx) can_be_None, got {other:?}"),
        }
    }

    #[test]
    fn supplied_frozen_receiver_fieldread_is_void_some_pbc() {
        // Dual-gate FieldRead of a freeze nested field
        // (`unaryop.py` SomePBC.getattr / `pbc_getattr` /
        // `FrozenDesc.s_read_attribute`). `getFrozenPBCRepr` →
        // `SingleFrozenPBCRepr` (`rpbc.py`) is Void.
        use crate::annotator::model::SomeObjectTrait;
        use crate::front::StructFieldRegistry;
        use crate::model::FieldDescriptor;
        use std::collections::HashMap;

        let bk = Rc::new(Bookkeeper::new());
        let interned = bk.intern_class_by_qualname("Q2FreezeFieldHost");
        let _nested = bk.intern_class_by_qualname("Q2FreezeFieldCache");
        bk.set_freeze_classes(HashMap::from([
            ("Q2FreezeFieldHost".to_string(), true),
            ("Q2FreezeFieldCache".to_string(), true),
        ]));
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2FreezeFieldHost".to_string(),
            vec![("fromcache".to_string(), "Q2FreezeFieldCache".to_string())],
        );
        reg.fields.insert(
            "Q2FreezeFieldCache".to_string(),
            Vec::<(String, String)>::new(),
        );
        bk.set_struct_fields(Rc::new(reg));
        bk.note_prebuilt_ptr_field(0x4000, "fromcache", 0x4100);
        let classdef = bk.getuniqueclassdef(&interned).expect("classdef");
        let supplied = bk
            .intern_prebuilt_instance(0x4000, &classdef)
            .expect("intern");

        let mut graph = FunctionGraph::new("freeze_fieldread");
        let entry = graph.startblock;
        let self_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("Q2FreezeFieldHost".into())),
                    class_root: Some("Q2FreezeFieldHost".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        *self_var.annotation.borrow_mut() = Some(Rc::new(supplied));
        let field_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: self_var,
                    field: FieldDescriptor::new("fromcache", Some("Q2FreezeFieldHost".into())),
                    ty: ValueType::Ref(Some("Q2FreezeFieldCache".into())),
                    pure: true,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(field_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&field_var).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert!(pbc.is_constant());
                assert_eq!(pbc.descriptions.len(), 1);
            }
            other => panic!("expected unique interned SomePBC field, got {other:?}"),
        }
        assert_eq!(read_binding(&field_var), ValueType::Void);
    }

    #[test]
    fn option_box_fieldread_dest_has_pointee_classdef() {
        // `Option<Box<T>>` is `Ptr` to T (`llannotation.py`
        // `lltype_to_annotation` / `model.py` `SomeObject.noneify`).
        // FieldRead dest must carry T's ClassDef so a later getattr of
        // T's fields (`_lsprof` `ProfilerContext.previous`) is
        // `SomeInstance.getattr`, not classdef-less.
        use crate::front::StructFieldRegistry;
        use crate::model::FieldDescriptor;

        let bk = Rc::new(Bookkeeper::new());
        let host = bk.intern_class_by_qualname("Q2BoxHost");
        let ctx = bk.intern_class_by_qualname("Q2BoxCtx");
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2BoxHost".to_string(),
            vec![("ctx".to_string(), "Option<Box<Q2BoxCtx>>".to_string())],
        );
        reg.fields.insert(
            "Q2BoxCtx".to_string(),
            vec![("previous".to_string(), "Option<Box<Q2BoxCtx>>".to_string())],
        );
        bk.set_struct_fields(Rc::new(reg));
        let _ = bk.getuniqueclassdef(&host).expect("host classdef");
        let _ = bk.getuniqueclassdef(&ctx).expect("ctx classdef");

        let mut graph = FunctionGraph::new("option_box_fieldread");
        let entry = graph.startblock;
        let self_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("Q2BoxHost".into())),
                    class_root: Some("Q2BoxHost".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let ctx_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: self_var,
                    field: FieldDescriptor::new("ctx", Some("Q2BoxHost".into())),
                    ty: ValueType::Ref(Some("Option<Box<Q2BoxCtx>>".into())),
                    pure: true,
                },
                true,
            )
            .unwrap();
        let prev_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: ctx_var.clone(),
                    field: FieldDescriptor::new("previous", Some("Q2BoxCtx".into())),
                    ty: ValueType::Ref(Some("Option<Box<Q2BoxCtx>>".into())),
                    pure: true,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(prev_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&ctx_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.classdef.is_some(), "ctx dest must have classdef");
                assert!(inst.can_be_none, "Option<Box<T>> is can_be_None");
            }
            other => panic!("expected SomeInstance(Q2BoxCtx), got {other:?}"),
        }
        match read_binding_some(&prev_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(
                    inst.classdef.is_some(),
                    "previous dest must have classdef, got classdef-less"
                );
            }
            other => panic!("expected SomeInstance previous, got {other:?}"),
        }
    }

    #[test]
    fn enum_variant_fieldread_uses_descriptor_owner_without_generalizing_base() {
        // The legacy baseline sees the pre-cast enum base on `base`, while
        // the real flow graph has narrowed it to the descriptor's variant.
        // Looking up the payload on the base would call
        // `ClassDef::generalize_attr` and move the variant-only attribute
        // onto the base after real annotation/rtyping has fixed its reader.
        use crate::front::StructFieldRegistry;

        let bk = Rc::new(Bookkeeper::new());
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2Cache".to_string(),
            vec![("__discriminant".to_string(), "i64".to_string())],
        );
        reg.fields.insert(
            "Q2Cache::Strategy".to_string(),
            vec![("__pos_0".to_string(), "Q2Retained".to_string())],
        );
        reg.fields.insert(
            "Q2Retained".to_string(),
            Vec::<crate::front::semantic::FieldRow>::new(),
        );
        bk.set_struct_fields(Rc::new(reg));
        let base = bk
            .getuniqueclassdef_for_struct_root("Q2Cache")
            .expect("enum base");
        let variant = bk
            .getuniqueclassdef_for_struct_root("Q2Cache::Strategy")
            .expect("enum variant");
        assert!(variant.borrow().issubclass(&base));
        assert!(!base.borrow().attrs.contains_key("__pos_0"));

        let mut graph = FunctionGraph::new("variant_payload_fieldread");
        let entry = graph.startblock;
        let base_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "cache".into(),
                    ty: ValueType::Ref(Some("Q2Cache".into())),
                    class_root: Some("Q2Cache".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let payload = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: base_var,
                    field: FieldDescriptor::new("__pos_0", Some("Q2Cache::Strategy".into())),
                    ty: ValueType::Ref(Some("Q2Retained".into())),
                    pure: true,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(payload.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));

        assert!(
            !base.borrow().attrs.contains_key("__pos_0"),
            "legacy FieldRead must not promote a variant payload onto the enum base"
        );
        match read_binding_some(&payload).as_deref() {
            Some(SomeValue::Instance(inst)) => assert!(
                inst.classdef
                    .as_ref()
                    .is_some_and(|cd| cd.borrow().name == "Q2Retained")
            ),
            other => panic!("expected retained payload instance, got {other:?}"),
        }
    }

    #[test]
    fn classed_instance_integer_fieldread_stays_int() {
        // FieldRead of an integer field of a classed instance stays Int
        // (`rclass.py` / `jtransform.py rewrite_op_getfield` kind comes
        // from the field's lltype). `W_HKEY.hkey` is `*mut c_void`
        // (`type HKEY = *mut c_void`); `history.getkind` of that raw
        // Ptr is `'int'`. An unregistered pointee (`*mut TlsConnection`)
        // projects a classdef-less SomeInstance (`project_struct_field_
        // type_raw_ptr_to_unregistered_pointee_is_classdef_less`). Incoming
        // getattr must not introduce Ref where the legacy walker had Int
        // (`as_hkey` UnionError Ref(None) ∪ Int).
        use crate::annotator::classdesc::Attribute;
        use crate::annotator::model::SomeInstance;
        use crate::front::StructFieldRegistry;
        use crate::model::FieldDescriptor;

        let bk = Rc::new(Bookkeeper::new());
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2HkeyHost".to_string(),
            vec![
                ("n".to_string(), "i64".to_string()),
                ("hkey".to_string(), "*mut UndeclaredHandle".to_string()),
            ],
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("Q2HkeyHost")
            .expect("host classdef");
        let s_hkey = ClassDef::s_getattr(&cd, "hkey", &Default::default()).ok();
        if !matches!(
            s_hkey.as_ref(),
            Some(SomeValue::Instance(_)) | Some(SomeValue::Ptr(_))
        ) {
            // FORCE / intern of a raw handle can land Integer; the
            // as_hkey overlay is a classdef-less Instance (`llannotation.py`
            // `pairtype(SomePtr, SomeObject).union`).
            let mut cd_mut = cd.borrow_mut();
            let attr = cd_mut
                .attrs
                .entry("hkey".to_string())
                .or_insert_with(|| Attribute::new("hkey"));
            attr.s_value = SomeValue::Instance(SomeInstance::new(
                None,
                true,
                std::collections::BTreeMap::new(),
            ));
        }
        let s_hkey = ClassDef::s_getattr(&cd, "hkey", &Default::default())
            .expect("getattr of raw handle field");
        assert!(
            matches!(s_hkey, SomeValue::Instance(_) | SomeValue::Ptr(_)),
            "s_getattr of raw handle is Ref-kind, got {s_hkey:?}"
        );

        let mut graph = FunctionGraph::new("integer_fieldread");
        let entry = graph.startblock;
        let self_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("Q2HkeyHost".into())),
                    class_root: Some("Q2HkeyHost".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let n_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: self_var.clone(),
                    field: FieldDescriptor::new("n", Some("Q2HkeyHost".into())),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .unwrap();
        let hkey_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: self_var,
                    field: FieldDescriptor::new("hkey", Some("Q2HkeyHost".into())),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(hkey_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        assert_eq!(
            read_binding(&n_var),
            ValueType::Int,
            "i64 FieldRead dest must stay Int"
        );
        assert_eq!(
            read_binding(&hkey_var),
            ValueType::Int,
            "raw handle FieldRead dest must stay Int, got {:?}",
            read_binding_some(&hkey_var)
        );
    }

    #[test]
    fn classed_instance_voidp_fieldread_phi_nullptr_is_someptr() {
        // `as_hkey`: FieldRead of `W_HKEY.hkey` (`type HKEY = *mut c_void`,
        // `history.getkind` of that raw Ptr is `'int'`) unions with
        // `Ok(core::ptr::null_mut())` lowered as `cast_int_to_ptr(VOIDP, 0)`
        // (`rffi.py` `VOIDP` / `lltype.py` `ann_cast_int_to_ptr`).
        // `register_struct_fields_with_layout` FORCE-shells the Int-kind
        // field as SomeInteger; leftover `someinstance_fieldread_incoming`
        // must not overlay that Integer onto the VOIDP dest
        // (`raw_ptr_annotation_incoming` rebuilds `SomePtr` from the stamp).
        use crate::front::StructFieldRegistry;
        use crate::model::FieldDescriptor;
        use crate::translator::rtyper::lltypesystem::rffi::VOIDP;

        let bk = Rc::new(Bookkeeper::new());
        let mut reg = StructFieldRegistry::default();
        reg.fields.insert(
            "Q2VoidpHkeyHost".to_string(),
            vec![("hkey".to_string(), "*mut core::ffi::c_void".to_string())],
        );
        crate::annotator::classdesc::register_struct_fields_with_layout(
            "Q2VoidpHkeyHost",
            &[("hkey".to_string(), ValueType::Int)],
            Some(&[("hkey".to_string(), "*mut core::ffi::c_void".to_string())]),
        );
        bk.set_struct_fields(Rc::new(reg));
        let cd = bk
            .getuniqueclassdef_for_struct_root("Q2VoidpHkeyHost")
            .expect("host classdef");
        let s_hkey = ClassDef::s_getattr(&cd, "hkey", &Default::default())
            .expect("getattr of VOIDP handle field");
        assert!(
            matches!(s_hkey, SomeValue::Integer(_) | SomeValue::Ptr(_)),
            "FORCE/intern of an Int-kind raw handle is Integer or SomePtr, got {s_hkey:?}"
        );

        let mut graph = FunctionGraph::new("voidp_hkey_phi");
        let pred_field = graph.create_block();
        let pred_null = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let self_var = graph
            .push_op_var(
                pred_field,
                OpKind::Input {
                    name: "self".into(),
                    ty: ValueType::Ref(Some("Q2VoidpHkeyHost".into())),
                    class_root: Some("Q2VoidpHkeyHost".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let hkey_var = graph
            .push_op_var(
                pred_field,
                OpKind::FieldRead {
                    base: self_var,
                    field: FieldDescriptor::new("hkey", Some("Q2VoidpHkeyHost".into())),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .unwrap();
        hkey_var.set_concretetype(Some((*VOIDP).clone()));
        let null_var = graph
            .push_op_var(
                pred_null,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "rpython",
                        "rtyper",
                        "lltypesystem",
                        "lltype",
                        "cast_int_to_ptr",
                    ]),
                    args: vec![
                        LinkArg::from(ConstValue::LowLevelType(Box::new((*VOIDP).clone()))),
                        LinkArg::from(ConstValue::Int(0)),
                    ],
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_field, pred_null);
        graph.set_goto(pred_field, join, vec![hkey_var]);
        graph.set_goto(pred_null, join, vec![null_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, Some(&bk)).expect(
            "VOIDP FieldRead ∪ cast_int_to_ptr(VOIDP, 0) must not UnionError Ref(None) ∪ Int",
        );
        assert!(
            matches!(read_binding_some(&phi).as_deref(), Some(SomeValue::Ptr(_))),
            "phi is SomePtr(VOIDP), got {:?}",
            read_binding_some(&phi)
        );
    }

    fn repr_const(
        handle: &std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr>,
    ) -> ConstValue {
        ConstValue::Repr(crate::flowspace::model::ReprConst::new(
            std::sync::Arc::clone(handle),
        ))
    }

    fn branch_start_to_preds(
        graph: &mut FunctionGraph,
        pred1: crate::model::BlockId,
        pred2: crate::model::BlockId,
    ) {
        let cond = graph
            .push_op_var(
                graph.startblock,
                OpKind::Input {
                    name: "switch".into(),
                    ty: ValueType::Bool,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_branch(graph.startblock, cond, pred1, vec![], pred2, vec![]);
    }

    fn two_pred_const_phi(
        left: ConstValue,
        right: ConstValue,
    ) -> (FunctionGraph, crate::flowspace::model::Variable) {
        let mut graph = FunctionGraph::new("repr_phi");
        let pred1 = graph.create_block();
        let pred2 = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        branch_start_to_preds(&mut graph, pred1, pred2);
        graph.set_goto_mixed(
            pred1,
            join,
            vec![LinkArg::Const(crate::flowspace::model::Constant::new(left))],
        );
        graph.set_goto_mixed(
            pred2,
            join,
            vec![LinkArg::Const(crate::flowspace::model::Constant::new(
                right,
            ))],
        );
        graph.set_return(join, Some(phi.clone()));
        (graph, phi)
    }

    #[test]
    fn same_repr_const_phi_is_void_some_pbc() {
        use crate::annotator::model::SomeObjectTrait;
        use crate::translator::rtyper::rmodel::VoidRepr;

        let handle: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let (graph, phi) = two_pred_const_phi(repr_const(&handle), repr_const(&handle));
        annotate_inner(&graph, None).expect("same ReprConst is SingleFrozenPBCRepr");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert_eq!(pbc.descriptions.len(), 1);
                assert!(pbc.is_constant());
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Void);
        assert!(!matches!(
            read_binding_some(&phi).as_deref(),
            Some(SomeValue::Impossible)
        ));
    }

    #[test]
    fn distinct_repr_const_phi_is_typer_error() {
        use crate::translator::rtyper::rmodel::VoidRepr;

        let handle_a: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let handle_b: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let (graph, _phi) = two_pred_const_phi(repr_const(&handle_a), repr_const(&handle_b));
        let err = annotate_inner(&graph, None).expect_err("distinct ReprConst merge");
        let msg = err.to_string();
        assert!(
            msg.contains("MultipleFrozenPBCRepr"),
            "error should name MultipleFrozenPBCRepr, got {msg}"
        );
        assert!(
            msg.contains("getFrozenPBCRepr"),
            "error should cite getFrozenPBCRepr, got {msg}"
        );
    }

    #[test]
    fn repr_const_mixed_with_non_repr_is_typer_error() {
        use crate::translator::rtyper::rmodel::VoidRepr;

        let handle: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let (graph, _phi) = two_pred_const_phi(repr_const(&handle), ConstValue::Int(1));
        let err = annotate_inner(&graph, None).expect_err("Repr mixed with non-Repr");
        let msg = err.to_string();
        assert!(
            msg.contains("MultipleFrozenPBCRepr"),
            "error should name MultipleFrozenPBCRepr, got {msg}"
        );
        assert!(
            msg.contains("getFrozenPBCRepr"),
            "error should cite getFrozenPBCRepr, got {msg}"
        );
    }

    #[test]
    fn unreachable_pred_distinct_repr_is_accepted() {
        // `follow_link` / `complete_pending_blocks` never union a
        // startblock-unreachable predecessor into the dest annotation.
        use crate::translator::rtyper::rmodel::VoidRepr;

        let handle_a: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let handle_b: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let mut graph = FunctionGraph::new("unreachable_repr_phi");
        let entry = graph.startblock;
        let pred2 = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        graph.set_goto_mixed(
            entry,
            join,
            vec![LinkArg::Const(crate::flowspace::model::Constant::new(
                repr_const(&handle_a),
            ))],
        );
        graph.set_goto_mixed(
            pred2,
            join,
            vec![LinkArg::Const(crate::flowspace::model::Constant::new(
                repr_const(&handle_b),
            ))],
        );
        graph.set_return(join, Some(phi_args[0].clone()));
        refuse_merged_frozen_pbc_reprs(&graph).expect("unreachable distinct Repr does not join");
    }

    #[test]
    fn repr_const_and_same_singleton_variable_merge() {
        use crate::annotator::model::SomeObjectTrait;
        use crate::translator::rtyper::rmodel::VoidRepr;

        let handle: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let c = repr_const(&handle);
        let bk = Rc::new(Bookkeeper::new());
        let s_pbc = bk
            .immutablevalue(&c)
            .expect("immutablevalue of Repr is SomePBC");

        let mut graph = FunctionGraph::new("repr_const_and_var");
        let pred1 = graph.create_block();
        let pred2 = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();

        let src_var = graph.alloc_value_var();
        *src_var.annotation.borrow_mut() = Some(Rc::new(s_pbc));

        branch_start_to_preds(&mut graph, pred1, pred2);
        graph.set_goto_mixed(
            pred1,
            join,
            vec![LinkArg::Const(crate::flowspace::model::Constant::new(c))],
        );
        graph.set_goto(pred2, join, vec![src_var]);
        graph.set_return(join, Some(phi.clone()));

        annotate_inner(&graph, Some(&bk)).expect("same singleton SomePBC merge");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert_eq!(pbc.descriptions.len(), 1);
                assert!(pbc.is_constant());
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn hint_keeps_single_frozen_pbc() {
        use crate::translator::rtyper::rmodel::VoidRepr;

        let handle: std::sync::Arc<dyn crate::translator::rtyper::rmodel::Repr> =
            std::sync::Arc::new(VoidRepr::new());
        let bk = Rc::new(Bookkeeper::new());
        let s_pbc = bk
            .immutablevalue(&repr_const(&handle))
            .expect("immutablevalue of Repr is SomePBC");

        let mut graph = FunctionGraph::new("hint_pbc");
        let entry = graph.startblock;
        let value = graph.alloc_value_var();
        *value.annotation.borrow_mut() = Some(Rc::new(s_pbc));
        let result = graph
            .push_op_var(
                entry,
                OpKind::Hint {
                    value: value.clone(),
                    kind: crate::hints::HintKind::Promote,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result.clone()));

        annotate_inner(&graph, Some(&bk)).expect("hint keeps SomePBC");
        match read_binding_some(&result).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert_eq!(pbc.descriptions.len(), 1);
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
        assert!(!matches!(
            read_binding_some(&result).as_deref(),
            Some(SomeValue::Impossible)
        ));
        assert_eq!(read_binding(&result), ValueType::Void);
    }

    #[test]
    fn two_function_pbc_phi_merges_descriptions() {
        // `pairtype(SomePBC, SomePBC).union` unions FunctionDesc sets;
        // `getFrozenPBCRepr` is FrozenDesc-only (`FunctionsPBCRepr` later).
        use crate::annotator::description::FunctionDesc;
        use crate::annotator::model::SomePBC;
        use crate::flowspace::argument::Signature;
        use std::cell::RefCell;

        let bk = Rc::new(Bookkeeper::new());
        let function_pbc = |name: &str| {
            SomeValue::PBC(SomePBC::new(
                vec![DescEntry::function(Rc::new(RefCell::new(
                    FunctionDesc::new(
                        bk.clone(),
                        None,
                        name,
                        Signature::new(vec![], None, None),
                        None,
                        None,
                    ),
                )))],
                false,
            ))
        };

        let mut graph = FunctionGraph::new("fn_pbc_phi");
        let pred1 = graph.create_block();
        let pred2 = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();

        let src_a = graph.alloc_value_var();
        *src_a.annotation.borrow_mut() = Some(Rc::new(function_pbc("f1")));
        let src_b = graph.alloc_value_var();
        *src_b.annotation.borrow_mut() = Some(Rc::new(function_pbc("f2")));

        branch_start_to_preds(&mut graph, pred1, pred2);
        graph.set_goto(pred1, join, vec![src_a]);
        graph.set_goto(pred2, join, vec![src_b]);
        graph.set_return(join, Some(phi.clone()));

        annotate_inner(&graph, Some(&bk)).expect("function PBC union must propagate");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert_eq!(pbc.descriptions.len(), 2);
            }
            other => panic!("expected SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn annotates_field_read_type() {
        let mut graph = FunctionGraph::new("test");
        let entry = graph.startblock;
        let base_var = graph.alloc_value_var();
        let v_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: base_var,
                    field: crate::model::FieldDescriptor::new("x", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(v_var.clone()));

        annotate(&graph);
        assert_eq!(read_binding(&v_var), ValueType::Int);
    }

    #[test]
    fn host_niche_string_fieldread_is_nullable_somestring() {
        let mut graph = FunctionGraph::new("host_niche_field");
        let entry = graph.startblock;
        let base_var = graph.alloc_value_var();
        let v_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: base_var,
                    field: FieldDescriptor::new("kwargname", Some("Signature".into()))
                        .with_vec_part(VecFieldPart::HostNicheWord),
                    ty: ValueType::Str,
                    pure: true,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(v_var.clone()));

        annotate(&graph);
        assert_eq!(read_binding(&v_var), ValueType::Str);
        match read_binding_some(&v_var).as_deref() {
            Some(SomeValue::String(s)) => assert!(
                s.inner.can_be_none,
                "HostNicheWord FieldRead is SomeString(can_be_None=True), got {s:?}"
            ),
            other => panic!("expected nullable SomeString, got {other:?}"),
        }
    }

    #[test]
    fn annotates_call_with_int_args() {
        let mut graph = FunctionGraph::new("test");
        let entry = graph.startblock;
        let a_var = graph.push_op_var(entry, OpKind::ConstInt(1), true).unwrap();
        let b_var = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
        let result_var = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["w_int_add"]),
                    args: crate::model::call_args(vec![a_var.clone(), b_var.clone()]),
                    result_ty: ValueType::Unknown,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result_var.clone()));

        annotate(&graph);
        assert_eq!(read_binding(&a_var), ValueType::Int);
        assert_eq!(read_binding(&b_var), ValueType::Int);
        assert_eq!(read_binding(&result_var), ValueType::Int);
    }

    #[test]
    fn annotates_path_like_int_helper_call() {
        let mut graph = FunctionGraph::new("test");
        let entry = graph.startblock;
        let a_var = graph.push_op_var(entry, OpKind::ConstInt(1), true).unwrap();
        let b_var = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
        let result_var = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["crate", "math", "w_int_add"]),
                    args: crate::model::call_args(vec![a_var, b_var]),
                    result_ty: ValueType::Unknown,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result_var.clone()));

        annotate(&graph);
        assert_eq!(read_binding(&result_var), ValueType::Int);
    }

    #[test]
    fn propagates_across_blocks_via_phi() {
        // Test cross-block annotation propagation through Link args → inputargs
        let mut graph = FunctionGraph::new("phi_test");
        let entry = graph.startblock;

        // Entry: produce an Int value
        let val_var = graph
            .push_op_var(entry, OpKind::ConstInt(42), true)
            .unwrap();

        // Create target block with one inputarg (Phi node)
        let (target, phi_args) = graph.create_block_with_arg_vars(1);
        let phi_var = phi_args[0].clone();

        // Link: entry → target, passing val as the Phi arg
        graph.set_goto(entry, target, vec![val_var]);
        graph.set_return(target, Some(phi_var.clone()));

        annotate(&graph);
        // Phi should inherit Int from val via Link propagation
        assert_eq!(
            read_binding(&phi_var),
            ValueType::Int,
            "Phi node should receive Int annotation from Link args"
        );
    }

    /// A canraise block `entry` whose exits are the normal link and one
    /// raise link per `cases`, each to its own block.
    fn canraise_graph(
        name: &str,
        raising: impl FnOnce(&mut FunctionGraph) -> Option<OpKind>,
        cases: Vec<ExitCase>,
    ) -> (FunctionGraph, Vec<Variable>) {
        let mut graph = FunctionGraph::new(name);
        let entry = graph.startblock;
        if let Some(kind) = raising(&mut graph) {
            graph.push_op_var(entry, kind, true);
        }
        let normal = graph.create_block();
        graph.set_return(normal, None);
        let mut links = vec![Link::from_variables(&graph, vec![], normal, None)];
        let mut exc_values = Vec::new();
        for case in cases {
            let (handler, args) = graph.create_block_with_arg_vars(1);
            graph.set_return(handler, None);
            let etype = graph.alloc_value_var();
            let evalue = graph.alloc_value_var();
            exc_values.push(args[0].clone());
            links.push(
                Link::from_variables(&graph, vec![evalue.clone()], handler, Some(case))
                    .extravars(Some(LinkArg::Value(etype)), Some(LinkArg::Value(evalue))),
            );
        }
        graph.set_control_flow_metadata(entry, Some(ExitSwitch::LastException), links);
        (graph, exc_values)
    }

    #[test]
    fn a_raise_link_after_a_catch_all_is_not_followed() {
        // `flowin`: `except Exception` takes all of `get_exception`, so
        // `s_exception` is `s_ImpossibleValue` and the loop breaks before
        // the `StopIteration` link.
        let (graph, handlers) = canraise_graph(
            "catch_all_first",
            |_| None,
            vec![
                exception_exitcase(),
                ExitCase::Const(ConstValue::builtin("StopIteration")),
            ],
        );
        let followed = annotate(&graph);
        assert_eq!(
            followed.followed[graph.startblock.0],
            vec![true, true, false]
        );
        assert_eq!(
            read_binding(&handlers[0]),
            ValueType::Ref(Some("Exception".to_string()))
        );
        assert!(read_binding_some(&handlers[1]).is_none());
    }

    #[test]
    fn setbinding_annotation_replaces_with_a_containing_value() {
        // `annrpython.py setbinding`: the new annotation is assigned, not
        // unioned, once it contains the old one.
        let mut graph = FunctionGraph::new("setbinding_replaces");
        let v = graph.alloc_value_var();
        let nonneg = Rc::new(SomeValue::Integer(SomeInteger::new(true, false)));
        let signed = Rc::new(SomeValue::Integer(SomeInteger::new(false, false)));
        assert!(setbinding_annotation(&v, nonneg.clone()));
        assert!(!setbinding_annotation(&v, nonneg));
        assert!(setbinding_annotation(&v, signed.clone()));
        assert_eq!(read_binding_some(&v), Some(signed));
    }

    #[test]
    #[should_panic(expected = "non-monotone re-binding")]
    fn setbinding_annotation_refuses_a_value_that_drops_the_old_one() {
        let mut graph = FunctionGraph::new("setbinding_refuses");
        let v = graph.alloc_value_var();
        setbinding_annotation(
            &v,
            Rc::new(SomeValue::Integer(SomeInteger::new(false, false))),
        );
        setbinding_annotation(
            &v,
            Rc::new(SomeValue::Integer(SomeInteger::new(true, false))),
        );
    }

    #[test]
    fn an_ovf_raise_link_takes_only_overflowerror() {
        // `add_ovf.can_only_throw = [OverflowError]`: `get_exception` is
        // `SomeException([OverflowError])`, the `OverflowError` link takes
        // all of it, and the `Exception` link after it is not followed.
        let mut operands = Vec::new();
        let (graph, handlers) = canraise_graph(
            "add_ovf_raise",
            |graph| {
                let entry = graph.startblock;
                for _ in 0..2 {
                    let v = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    *v.annotation.borrow_mut() =
                        Some(Rc::new(SomeValue::Integer(SomeInteger::new(false, false))));
                    graph.push_inputarg_var(entry, v.clone());
                    operands.push(v);
                }
                Some(OpKind::BinOp {
                    op: "add_ovf".to_string(),
                    lhs: operands[0].clone(),
                    rhs: operands[1].clone(),
                    result_ty: ValueType::Int,
                })
            },
            vec![overflowerror_exitcase(), exception_exitcase()],
        );
        let entry = graph.startblock;
        let followed = annotate(&graph);
        assert_eq!(followed.followed[entry.0], vec![true, true, false]);
        // `intersection(SomeException, SomeInstance)` keeps a
        // `SomeException` of the caught classdefs.
        assert!(
            matches!(
                read_binding_some(&handlers[0]).as_deref(),
                Some(SomeValue::Exception(_))
            ),
            "{:?}",
            read_binding_some(&handlers[0])
        );
        assert!(read_binding_some(&handlers[1]).is_none());
    }

    #[test]
    fn raise_link_propagates_exception_pair_with_special_types() {
        // `annrpython.py follow_raise_link` binds the type slot with
        // `typeof([v_last_exc_value])` (`SomeTypeOf`). After rtyping,
        // `setup_block_entry` / `_convert_link` stamp `CLASSTYPE` whose
        // `getkind` is Signed.
        use super::super::legacy_resolve;
        use crate::codewriter::type_state::ConcreteType;

        let mut graph = FunctionGraph::new("raise_link");
        let entry = graph.startblock;
        let exc_block = graph.exceptblock;
        let (etype_var, evalue_var) = {
            let inputargs = &graph.block(exc_block).inputargs;
            (inputargs[0].clone(), inputargs[1].clone())
        };
        let last_exception_var = graph.alloc_value_var();
        let last_exc_value_var = graph.alloc_value_var();
        graph.set_control_flow_metadata(
            entry,
            Some(ExitSwitch::LastException),
            vec![
                Link::from_variables(
                    &graph,
                    vec![last_exception_var.clone(), last_exc_value_var.clone()],
                    exc_block,
                    Some(exception_exitcase()),
                )
                .extravars(
                    Some(LinkArg::Value(last_exception_var.clone())),
                    Some(LinkArg::Value(last_exc_value_var.clone())),
                ),
            ],
        );

        annotate(&graph);
        assert!(
            matches!(
                read_binding_some(&last_exception_var).as_deref(),
                Some(SomeValue::TypeOf(_))
            ),
            "last_exception annotation is typeof([last_exc_value])"
        );
        assert_eq!(read_binding(&last_exception_var), ValueType::Ref(None));
        // `follow_raise_link(graph, link, s_matching_exc)`: the raising op
        // carries no `can_only_throw`, so `get_exception` is
        // `SomeInstance(Exception)` and `except Exception` catches all of it.
        assert_eq!(
            read_binding(&last_exc_value_var),
            ValueType::Ref(Some("Exception".to_string()))
        );
        assert!(
            matches!(
                read_binding_some(&etype_var).as_deref(),
                Some(SomeValue::TypeOf(_))
            ),
            "exceptblock[0] annotation is SomeTypeOf"
        );
        assert_eq!(read_binding(&etype_var), ValueType::Ref(None));
        assert_eq!(
            read_binding(&evalue_var),
            ValueType::Ref(Some("Exception".to_string()))
        );

        legacy_resolve::resolve_types(&graph, &std::collections::HashSet::new());
        assert_eq!(
            FunctionGraph::concretetype_of(&last_exception_var),
            ConcreteType::Signed,
            "raise-link seed overrides TypeOf projection with CLASSTYPE kind"
        );
        assert_eq!(
            FunctionGraph::concretetype_of(&etype_var),
            ConcreteType::Signed
        );
        assert_eq!(
            FunctionGraph::concretetype_of(&evalue_var),
            ConcreteType::GcRef
        );
        assert_eq!(
            FunctionGraph::concretetype_of(&last_exc_value_var),
            ConcreteType::GcRef
        );
    }

    #[test]
    fn canraise_and_push_type_of_union_etype_as_typeof() {
        // Mixed exceptblock phi: a canraise `LastException` edge
        // (`follow_raise_link` typeof) and a `push_type_of` raise edge.
        // The `type` Call carries no pre-seeded annotation (`flowcontext.py
        // exc_from_raise` emits `op.type(w_value)`); the walker binds
        // `typeof([v])` (`unaryop.py type_SomeObject`). Both write
        // `SomeTypeOf`; `pairtype(SomeTypeOf, SomeTypeOf)` unions
        // `is_type_of`. `setup_block_entry` still stamps exceptblock[0] Signed.
        use super::super::legacy_resolve;
        use crate::codewriter::type_state::ConcreteType;

        let mut graph = FunctionGraph::new("mixed_raise_typeof");
        let entry = graph.startblock;
        let exc_block = graph.exceptblock;
        let raise_block = graph.create_block();
        let (etype_var, evalue_var) = {
            let inputargs = &graph.block(exc_block).inputargs;
            (inputargs[0].clone(), inputargs[1].clone())
        };
        let last_exception_var = graph.alloc_value_var();
        let last_exc_value_var = graph.alloc_value_var();
        let inst = graph
            .push_op_var(raise_block, OpKind::ConstRefNull, true)
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, raise_block, inst);
        let type_result = graph
            .block(raise_block)
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Call { target, .. } if target == &CallTarget::function_path(["type"]) => {
                    op.result.clone()
                }
                _ => None,
            })
            .expect("push_type_of emits op.type");
        assert!(
            type_result.annotation.borrow().is_none(),
            "front end does not pre-seed type() annotation"
        );
        graph.set_control_flow_metadata(
            entry,
            Some(ExitSwitch::LastException),
            vec![
                Link::from_variables(&graph, vec![], raise_block, None),
                Link::from_variables(
                    &graph,
                    vec![last_exception_var.clone(), last_exc_value_var.clone()],
                    exc_block,
                    Some(exception_exitcase()),
                )
                .extravars(
                    Some(LinkArg::Value(last_exception_var.clone())),
                    Some(LinkArg::Value(last_exc_value_var.clone())),
                ),
            ],
        );

        annotate_inner(&graph, None).expect("canraise TypeOf ∪ push_type_of TypeOf");
        assert!(
            matches!(
                read_binding_some(&type_result).as_deref(),
                Some(SomeValue::TypeOf(_))
            ),
            "walker binds type() as SomeTypeOf (`unaryop.py type_SomeObject`)"
        );
        assert!(
            matches!(
                read_binding_some(&etype_var).as_deref(),
                Some(SomeValue::TypeOf(_))
            ),
            "exceptblock[0] stays SomeTypeOf across both raise edges"
        );
        assert_eq!(read_binding(&evalue_var), ValueType::Ref(None));

        legacy_resolve::resolve_types(&graph, &std::collections::HashSet::new());
        assert_eq!(
            FunctionGraph::concretetype_of(&etype_var),
            ConcreteType::Signed,
            "exceptblock[0] is CLASSTYPE kind whether the incoming was \
             canraise or push_type_of"
        );
        assert_eq!(
            FunctionGraph::concretetype_of(&evalue_var),
            ConcreteType::GcRef
        );
    }

    #[test]
    fn raise_link_etype_typeof_names_dest_evalue() {
        // `follow_raise_link` dest `typeof(renaming[v_last_exc_value])`
        // names the exceptblock value inputarg, not the source
        // `last_exc_value`.
        let mut graph = FunctionGraph::new("raise_link_dest_typeof");
        let entry = graph.startblock;
        let exc_block = graph.exceptblock;
        let (etype_var, evalue_var) = {
            let inputargs = &graph.block(exc_block).inputargs;
            (inputargs[0].clone(), inputargs[1].clone())
        };
        let last_exception_var = graph.alloc_value_var();
        let last_exc_value_var = graph.alloc_value_var();
        graph.set_control_flow_metadata(
            entry,
            Some(ExitSwitch::LastException),
            vec![
                Link::from_variables(
                    &graph,
                    vec![last_exception_var.clone(), last_exc_value_var.clone()],
                    exc_block,
                    Some(exception_exitcase()),
                )
                .extravars(
                    Some(LinkArg::Value(last_exception_var.clone())),
                    Some(LinkArg::Value(last_exc_value_var.clone())),
                ),
            ],
        );

        annotate(&graph);
        match read_binding_some(&etype_var).as_deref() {
            Some(SomeValue::TypeOf(t)) => {
                assert_eq!(
                    t.is_type_of.iter().map(|v| v.as_ref()).collect::<Vec<_>>(),
                    vec![&evalue_var]
                );
                assert_ne!(t.is_type_of[0].as_ref(), &last_exc_value_var);
            }
            other => panic!("exceptblock type is dest typeof, got {other:?}"),
        }
    }

    #[test]
    fn link_renames_typeof_to_dest_var() {
        // Block A computes `t = type(v)`; link A→B passes `(v, t)`.
        // `apply_renaming` rewrites `is_type_of` onto B's `v` inputarg.
        let mut graph = FunctionGraph::new("link_rename_typeof");
        let entry = graph.startblock;
        let v = graph
            .push_op_var(entry, OpKind::ConstRefNull, true)
            .unwrap();
        let t = crate::front::exc_from_raise::push_type_of(&mut graph, entry, v.clone());
        let (b, b_args) = graph.create_block_with_arg_vars(2);
        let b_v = b_args[0].clone();
        let b_t = b_args[1].clone();
        graph.set_goto(entry, b, vec![v, t]);
        graph.set_return(b, Some(b_t.clone()));

        annotate(&graph);
        match read_binding_some(&b_t).as_deref() {
            Some(SomeValue::TypeOf(tof)) => {
                assert_eq!(
                    tof.is_type_of
                        .iter()
                        .map(|var| var.as_ref())
                        .collect::<Vec<_>>(),
                    vec![&b_v]
                );
            }
            other => panic!("B.t is renamed SomeTypeOf, got {other:?}"),
        }
    }

    #[test]
    fn link_typeof_var_not_on_link_is_sometype() {
        // Same as `link_renames_typeof_to_dest_var` but the link passes
        // only `t`. `apply_renaming` of `typeof([])` is `SomeType`.
        let mut graph = FunctionGraph::new("link_typeof_stripped");
        let entry = graph.startblock;
        let v = graph
            .push_op_var(entry, OpKind::ConstRefNull, true)
            .unwrap();
        let t = crate::front::exc_from_raise::push_type_of(&mut graph, entry, v);
        let (b, b_args) = graph.create_block_with_arg_vars(1);
        let b_t = b_args[0].clone();
        graph.set_goto(entry, b, vec![t]);
        graph.set_return(b, Some(b_t.clone()));

        annotate(&graph);
        assert!(
            matches!(read_binding_some(&b_t).as_deref(), Some(SomeValue::Type(_))),
            "typeof([]) is SomeType when the is_type_of var is not on the link"
        );
    }

    #[test]
    fn typeof_phi_nullable_class_pbc_is_union_error() {
        // `unaryop.py type_SomeObject` → `SomeTypeOf`. A nullable class
        // PBC is a plain `SomePBC` (`SomePBC.noneify`), not
        // `SomeConstantType`. `pairtype(SomeObject, SomeObject).union`
        // is UnionError.
        use crate::annotator::classdesc::ClassDesc;
        use crate::annotator::model::SomePBC;
        use crate::flowspace::model::HostObject;

        let bk = Rc::new(Bookkeeper::new());
        let pyobj = HostObject::new_class("C", vec![]);
        let classdesc =
            ClassDesc::new(&bk, pyobj, Some("C".to_string()), None, None).expect("ClassDesc::new");
        let nullable = SomeValue::PBC(SomePBC::new(vec![DescEntry::Class(classdesc)], true));

        let mut graph = FunctionGraph::new("typeof_nullable_class_pbc_phi");
        let pred_type = graph.create_block();
        let pred_pbc = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let inst = graph
            .push_op_var(pred_type, OpKind::ConstRefNull, true)
            .unwrap();
        let type_result = crate::front::exc_from_raise::push_type_of(&mut graph, pred_type, inst);
        let src_pbc = graph.alloc_value_var();
        *src_pbc.annotation.borrow_mut() = Some(Rc::new(nullable));
        branch_start_to_preds(&mut graph, pred_type, pred_pbc);
        graph.set_goto(pred_type, join, vec![type_result]);
        graph.set_goto(pred_pbc, join, vec![src_pbc]);
        graph.set_return(join, Some(phi_args[0].clone()));
        let err = annotate_inner(&graph, Some(&bk))
            .expect_err("SomeTypeOf ∪ nullable class PBC is UnionError");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    fn typeof_flat_ref_phi_graph(type_pred_is_true: bool) -> FunctionGraph {
        // Join of `type(v)` (`SomeTypeOf`) and a classless
        // `Input { ty: Ref(None) }` (`SomeInstance`). `set_branch`
        // walks the false link first.
        let mut graph = FunctionGraph::new("typeof_flat_ref_phi");
        let pred_type = graph.create_block();
        let pred_inst = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let inst = graph
            .push_op_var(pred_type, OpKind::ConstRefNull, true)
            .unwrap();
        let type_result = crate::front::exc_from_raise::push_type_of(&mut graph, pred_type, inst);
        let src_inst = graph
            .push_op_var(
                pred_inst,
                OpKind::Input {
                    name: "obj".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        if type_pred_is_true {
            branch_start_to_preds(&mut graph, pred_type, pred_inst);
        } else {
            branch_start_to_preds(&mut graph, pred_inst, pred_type);
        }
        graph.set_goto(pred_type, join, vec![type_result]);
        graph.set_goto(pred_inst, join, vec![src_inst]);
        graph.set_return(join, Some(phi_args[0].clone()));
        graph
    }

    #[test]
    fn typeof_phi_with_flat_ref_instance_is_union_error() {
        // `binaryop.py` has no `pairtype(SomeTypeOf, SomeInstance)`;
        // the mix is `pairtype(SomeObject, SomeObject).union`.
        for type_pred_is_true in [true, false] {
            let graph = typeof_flat_ref_phi_graph(type_pred_is_true);
            let err = annotate_inner(&graph, None)
                .expect_err("SomeTypeOf ∪ classless Input Ref(None) is UnionError");
            assert!(
                err.to_string().contains("UnionError"),
                "type_pred_is_true={type_pred_is_true} annotate_inner error: {err}"
            );
        }
    }

    #[test]
    fn type_op_rewalk_keeps_typeof() {
        // `annrpython.py` `consider_op` → `setbinding` recomputes the
        // `type()` result. A second walk of the same block must keep
        // `SomeTypeOf` (`unaryop.py` `type_SomeObject`).
        // False link first (`pred_bool`) stores `SomeBool`; the Int
        // predecessor widens the phi and reschedules the body.
        let mut graph = FunctionGraph::new("type_op_rewalk");
        let pred_int = graph.create_block();
        let pred_bool = graph.create_block();
        let (body, phi_args) = graph.create_block_with_arg_vars(1);
        let int_var = graph
            .push_op_var(pred_int, OpKind::ConstInt(1), true)
            .unwrap();
        let bool_var = graph
            .push_op_var(pred_bool, OpKind::ConstBool(true), true)
            .unwrap();
        let inst = graph.push_op_var(body, OpKind::ConstRefNull, true).unwrap();
        let type_result = crate::front::exc_from_raise::push_type_of(&mut graph, body, inst);
        branch_start_to_preds(&mut graph, pred_int, pred_bool);
        graph.set_goto(pred_int, body, vec![int_var]);
        graph.set_goto(pred_bool, body, vec![bool_var]);
        graph.set_return(body, Some(phi_args[0].clone()));
        annotate_inner(&graph, None).expect("type() rewalk keeps SomeTypeOf");
        assert!(
            matches!(
                read_binding_some(&type_result).as_deref(),
                Some(SomeValue::TypeOf(_))
            ),
            "rewalked type() stays SomeTypeOf"
        );
        assert_eq!(read_binding(&phi_args[0]), ValueType::Int);
    }

    #[test]
    fn propagates_float_return_into_returnblock() {
        let mut graph = FunctionGraph::new("float_return");
        let entry = graph.startblock;
        let base_var = graph.alloc_value_var();
        let result_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: base_var,
                    field: crate::model::FieldDescriptor::new("floatval", None),
                    ty: ValueType::Float,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result_var.clone()));

        annotate(&graph);
        let ret_var = graph.block(graph.returnblock).inputargs[0].clone();
        assert_eq!(read_binding(&result_var), ValueType::Float);
        assert_eq!(read_binding(&ret_var), ValueType::Float);
    }

    #[test]
    fn synthetic_void_return_carries_void_concretetype() {
        // `set_return(_, None)` wires `LinkArg::Const(Constant(None,
        // concretetype=Void))` (`flowcontext.py RETURN_VALUE`).
        // `bookkeeper.immutablevalue(None)` is `s_None`; `NoneRepr.lowleveltype`
        // is Void (`rnone.py`). The rtyping-layer projection at
        // [`super::legacy_resolve::link_arg_concrete_type`] honours the
        // construction-site `concretetype=Void` (`pairtype(Repr, NoneRepr)
        // .convert_from_to` → `inputconst(Void, None)`).
        use super::super::legacy_resolve;
        let mut graph = FunctionGraph::new("void_return");
        let entry = graph.startblock;
        graph.set_return(entry, None);

        annotate(&graph);
        let ret_var = graph.block(graph.returnblock).inputargs[0].clone();
        assert_eq!(
            read_binding(&ret_var),
            ValueType::Void,
            "annotation-layer SomeNone is NoneRepr Void",
        );

        legacy_resolve::resolve_types(&graph, &std::collections::HashSet::new());
        assert_eq!(
            FunctionGraph::concretetype_of(&ret_var),
            crate::codewriter::type_state::ConcreteType::Void,
            "rtyping-layer projection honours Constant.concretetype=Void from set_return",
        );
    }

    #[test]
    fn union_bool_unsigned_is_unsigned() {
        // `binaryop.py:189-201`: SomeBool(nonneg=True) ∪ SomeInteger(unsigned)
        // reaches `elif t1 is int` with `int1.nonneg == True`, so no
        // UnionError fires and `knowntype = r_uint` → Unsigned.
        assert_eq!(
            union_type(&ValueType::Bool, &ValueType::Unsigned),
            ValueType::Unsigned
        );
        assert_eq!(
            union_type(&ValueType::Unsigned, &ValueType::Bool),
            ValueType::Unsigned
        );
    }

    #[test]
    fn union_bool_int_is_int() {
        assert_eq!(
            union_type(&ValueType::Bool, &ValueType::Int),
            ValueType::Int
        );
        assert_eq!(
            union_type(&ValueType::Int, &ValueType::Bool),
            ValueType::Int
        );
        assert_eq!(
            const_value_type(&ConstValue::Long(malachite_bigint::BigInt::from(1) << 200)),
            ValueType::Unknown
        );
        assert_eq!(const_value_type(&ConstValue::Bool(true)), ValueType::Bool);
        assert_eq!(
            union_type(&const_value_type(&ConstValue::Bool(false)), &ValueType::Int),
            ValueType::Int
        );
    }

    #[test]
    fn union_int_unsigned_stays_unknown() {
        // `binaryop.py:191`: signed Int (`nonneg=False`) ∪ Unsigned raises
        // UnionError — the coarse enum widens it to Unknown.
        assert_eq!(
            union_type(&ValueType::Int, &ValueType::Unsigned),
            ValueType::Unknown
        );
        assert_eq!(
            union_type(&ValueType::Unsigned, &ValueType::Int),
            ValueType::Unknown
        );
    }

    fn instance_is_nullable(var: &Variable) -> bool {
        matches!(
            read_binding_some(var).as_deref(),
            Some(SomeValue::Instance(inst)) if inst.can_be_none
        )
    }

    /// `annrpython.py mergeinputargs` unions `SomeInstance` shells so a
    /// nullable classed annotation is not rebound through a non-nullable
    /// `setbinding` shell (`binaryop.py pairtype(SomeInstance,
    /// SomeInstance).union` keeps `can_be_None`).
    #[test]
    fn merge_binding_nullable_instance_stays_nullable() {
        use crate::annotator::classdesc::ClassDef;

        let bk = Rc::new(Bookkeeper::new());
        let _host = bk.intern_class_by_qualname("bytecode::CodeObject");
        let classdef = bk
            .classdef_for_known_struct_root("bytecode::CodeObject")
            .unwrap_or_else(|| ClassDef::new_standalone("bytecode::CodeObject", None));
        let mut graph = FunctionGraph::new("nullable_instance_merge");
        let seed =
            |graph: &mut FunctionGraph| {
                let var = graph.alloc_value_var();
                *var.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(
                    SomeInstance::new(Some(classdef.clone()), true, Default::default()),
                )));
                var
            };
        let v_none = seed(&mut graph);
        merge_binding(&v_none, Incoming::Flat(ValueType::Ref(None)), Some(&bk)).unwrap();
        assert!(
            instance_is_nullable(&v_none),
            "Ref(None) join keeps can_be_None"
        );
        let v_root = seed(&mut graph);
        merge_binding(
            &v_root,
            Incoming::Flat(ValueType::Ref(Some("bytecode::CodeObject".into()))),
            Some(&bk),
        )
        .unwrap();
        assert!(
            instance_is_nullable(&v_root),
            "Ref(Some(root)) join keeps can_be_None"
        );
    }

    /// Op-result re-inference keeps flags (`annrpython.py consider_op`
    /// `setbinding`); a same-class flat shell on a link intersects them
    /// (`binaryop.py pairtype(SomeInstance, SomeInstance).union`).
    #[test]
    fn op_result_keeps_flags_link_flat_intersects_them() {
        use crate::annotator::classdesc::ClassDef;

        let bk = Rc::new(Bookkeeper::new());
        let _host = bk.intern_class_by_qualname("bytecode::CodeObject");
        let classdef = bk
            .classdef_for_known_struct_root("bytecode::CodeObject")
            .unwrap_or_else(|| ClassDef::new_standalone("bytecode::CodeObject", None));
        let mut flags = std::collections::BTreeMap::new();
        flags.insert("access_directly".to_string(), true);
        let mut graph = FunctionGraph::new("op_result_keeps_flags");
        let seed =
            |graph: &mut FunctionGraph| {
                let var = graph.alloc_value_var();
                *var.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(
                    SomeInstance::new(Some(classdef.clone()), false, flags.clone()),
                )));
                var
            };
        let name = classdef.borrow().name.clone();

        // (a) op-result re-inference keeps the existing instance annotation.
        let var = seed(&mut graph);
        let before = read_binding_some(&var);
        let changed = merge_op_result(
            &var,
            Incoming::Flat(ValueType::Ref(Some(name.clone()))),
            Some(&bk),
        )
        .unwrap();
        assert!(!changed);
        let after = read_binding_some(&var);
        match (&before, &after) {
            (Some(a), Some(b)) => {
                assert!(Rc::ptr_eq(a, b) || a == b);
            }
            _ => panic!("op-result merge must keep the existing annotation"),
        }

        // (b) same keep with no bookkeeper.
        let var2 = seed(&mut graph);
        let changed = merge_op_result(
            &var2,
            Incoming::Flat(ValueType::Ref(Some(name.clone()))),
            None,
        )
        .unwrap();
        assert!(!changed);
        match read_binding_some(&var2).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(
                    inst.classdef
                        .as_ref()
                        .is_some_and(|cd| Rc::ptr_eq(cd, &classdef)),
                    "classdef must stay"
                );
                assert_eq!(inst.flags.get("access_directly"), Some(&true));
            }
            other => panic!("expected flagged instance, got {other:?}"),
        }

        // (c) a link-join flat shell intersects flags (keeps a flag only
        // when both sides have it).
        let var3 = seed(&mut graph);
        let changed =
            merge_binding(&var3, Incoming::Flat(ValueType::Ref(Some(name))), Some(&bk)).unwrap();
        assert!(changed);
        match read_binding_some(&var3).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(
                    inst.classdef
                        .as_ref()
                        .is_some_and(|cd| Rc::ptr_eq(cd, &classdef)),
                    "classdef must stay"
                );
                assert!(
                    inst.flags.is_empty(),
                    "flat shell has no flags, union drops them; got {:?}",
                    inst.flags
                );
            }
            other => panic!("expected instance with empty flags, got {other:?}"),
        }
    }

    #[test]
    fn link_keeps_nullable_source() {
        use crate::annotator::classdesc::ClassDef;

        let bk = Rc::new(Bookkeeper::new());
        let _host = bk.intern_class_by_qualname("bytecode::CodeObject");
        let classdef = bk
            .classdef_for_known_struct_root("bytecode::CodeObject")
            .unwrap_or_else(|| ClassDef::new_standalone("bytecode::CodeObject", None));
        let mut graph = FunctionGraph::new("link_keeps_nullable");
        let entry = graph.startblock;
        let name = classdef.borrow().name.clone();
        let src = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "v".into(),
                    ty: ValueType::Ref(Some(name)),
                    class_root: Some("bytecode::CodeObject".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        *src.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(SomeInstance::new(
            Some(classdef.clone()),
            true,
            Default::default(),
        ))));
        let (target, phi_args) = graph.create_block_with_arg_vars(1);
        let phi_var = phi_args[0].clone();
        graph.set_goto(entry, target, vec![src]);
        graph.set_return(target, Some(phi_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&phi_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.can_be_none);
                assert!(
                    inst.classdef
                        .as_ref()
                        .is_some_and(|cd| Rc::ptr_eq(cd, &classdef))
                );
            }
            other => panic!("expected nullable instance of cd, got {other:?}"),
        }
    }

    #[test]
    fn none_const_joins_instance_as_nullable() {
        use crate::annotator::classdesc::ClassDef;
        use crate::flowspace::model::Constant;

        let bk = Rc::new(Bookkeeper::new());
        let _host = bk.intern_class_by_qualname("bytecode::CodeObject");
        let classdef = bk
            .classdef_for_known_struct_root("bytecode::CodeObject")
            .unwrap_or_else(|| ClassDef::new_standalone("bytecode::CodeObject", None));
        let mut graph = FunctionGraph::new("none_const_join");
        let pred1 = graph.create_block();
        let pred2 = graph.create_block();
        let inst = graph.alloc_value_var();
        *inst.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(SomeInstance::new(
            Some(classdef.clone()),
            false,
            Default::default(),
        ))));
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi_var = phi_args[0].clone();
        branch_start_to_preds(&mut graph, pred1, pred2);
        graph.set_goto(pred1, join, vec![inst]);
        graph.set_goto_mixed(
            pred2,
            join,
            vec![LinkArg::Const(Constant::new(ConstValue::None))],
        );
        graph.set_return(join, Some(phi_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&phi_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.can_be_none);
                assert!(
                    inst.classdef
                        .as_ref()
                        .is_some_and(|cd| Rc::ptr_eq(cd, &classdef))
                );
            }
            other => panic!("expected nullable instance of cd, got {other:?}"),
        }
    }

    /// Empty slot keeps `SomeNone`; a later instance (or flat `Ref`)
    /// joins it in either arrival order (`annrpython.py mergeinputargs`
    /// → `model.unionof`; `binaryop.py pairtype(SomeNone,
    /// SomeInstance).union` → `noneify`).
    #[test]
    fn none_first_then_instance_is_nullable_instance() {
        use crate::annotator::classdesc::ClassDef;

        let bk = Rc::new(Bookkeeper::new());
        let _host = bk.intern_class_by_qualname("bytecode::CodeObject");
        let classdef = bk
            .classdef_for_known_struct_root("bytecode::CodeObject")
            .unwrap_or_else(|| ClassDef::new_standalone("bytecode::CodeObject", None));
        let mut graph = FunctionGraph::new("none_first_then_instance");
        let var = graph.alloc_value_var();
        let none = Incoming::Annotation(Rc::new(SomeValue::None_(SomeNone::new())));
        merge_binding(&var, none, Some(&bk)).unwrap();
        match read_binding_some(&var).as_deref() {
            Some(SomeValue::None_(_)) => {}
            other => panic!("empty slot keeps SomeNone, got {other:?}"),
        }
        let inst = Incoming::Annotation(Rc::new(SomeValue::Instance(SomeInstance::new(
            Some(classdef.clone()),
            false,
            Default::default(),
        ))));
        merge_binding(&var, inst, Some(&bk)).unwrap();
        match read_binding_some(&var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.can_be_none);
                assert!(
                    inst.classdef
                        .as_ref()
                        .is_some_and(|cd| Rc::ptr_eq(cd, &classdef))
                );
            }
            other => panic!("expected nullable instance of cd, got {other:?}"),
        }

        let var2 = graph.alloc_value_var();
        merge_binding(
            &var2,
            Incoming::Annotation(Rc::new(SomeValue::None_(SomeNone::new()))),
            Some(&bk),
        )
        .unwrap();
        merge_binding(&var2, Incoming::Flat(ValueType::Ref(None)), Some(&bk)).unwrap();
        match read_binding_some(&var2).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.can_be_none);
            }
            other => panic!("expected nullable instance after flat Ref, got {other:?}"),
        }
    }

    /// `binaryop.py pairtype(SomeObject, SomeNone).union` /
    /// `pairtype(SomeNone, SomeObject).union` → `obj.noneify()`.
    /// `SomeString.noneify` sets `can_be_None=True`; `SomeInteger.noneify`
    /// raises (`SomeObject.noneify`).
    #[test]
    fn merge_binding_string_joins_none_via_noneify() {
        use crate::annotator::model::SomeString;

        let mut graph = FunctionGraph::new("string_joins_none");
        let var = graph.alloc_value_var();
        merge_binding(
            &var,
            Incoming::Annotation(Rc::new(SomeValue::String(SomeString::new(false, false)))),
            None,
        )
        .unwrap();
        merge_binding(
            &var,
            Incoming::Annotation(Rc::new(SomeValue::None_(SomeNone::new()))),
            None,
        )
        .unwrap();
        match read_binding_some(&var).as_deref() {
            Some(SomeValue::String(s)) => assert!(s.can_be_none()),
            other => panic!("expected SomeString(can_be_None), got {other:?}"),
        }

        let var2 = graph.alloc_value_var();
        merge_binding(
            &var2,
            Incoming::Annotation(Rc::new(SomeValue::None_(SomeNone::new()))),
            None,
        )
        .unwrap();
        merge_binding(
            &var2,
            Incoming::Annotation(Rc::new(SomeValue::String(SomeString::new(false, false)))),
            None,
        )
        .unwrap();
        match read_binding_some(&var2).as_deref() {
            Some(SomeValue::String(s)) => assert!(s.can_be_none()),
            other => panic!("expected SomeString(can_be_None) reverse, got {other:?}"),
        }
    }

    #[test]
    fn merge_binding_instance_then_none_is_nullable_instance() {
        use crate::annotator::classdesc::ClassDef;

        let bk = Rc::new(Bookkeeper::new());
        let _host = bk.intern_class_by_qualname("bytecode::CodeObject");
        let classdef = bk
            .classdef_for_known_struct_root("bytecode::CodeObject")
            .unwrap_or_else(|| ClassDef::new_standalone("bytecode::CodeObject", None));
        let mut graph = FunctionGraph::new("instance_then_none");
        let var = graph.alloc_value_var();
        merge_binding(
            &var,
            Incoming::Annotation(Rc::new(SomeValue::Instance(SomeInstance::new(
                Some(classdef.clone()),
                false,
                Default::default(),
            )))),
            Some(&bk),
        )
        .unwrap();
        merge_binding(
            &var,
            Incoming::Annotation(Rc::new(SomeValue::None_(SomeNone::new()))),
            Some(&bk),
        )
        .unwrap();
        match read_binding_some(&var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(inst.can_be_none);
                assert!(
                    inst.classdef
                        .as_ref()
                        .is_some_and(|cd| Rc::ptr_eq(cd, &classdef))
                );
            }
            other => panic!("expected nullable instance of cd, got {other:?}"),
        }
    }

    #[test]
    fn merge_binding_int_then_none_is_union_error() {
        use crate::annotator::model::SomeInteger;

        let mut graph = FunctionGraph::new("int_then_none");
        let var = graph.alloc_value_var();
        merge_binding(
            &var,
            Incoming::Annotation(Rc::new(SomeValue::Integer(SomeInteger::new(false, false)))),
            None,
        )
        .unwrap();
        let err = merge_binding(
            &var,
            Incoming::Annotation(Rc::new(SomeValue::None_(SomeNone::new()))),
            None,
        )
        .unwrap_err();
        let text = err.to_string();
        assert!(
            text.contains("UnionError"),
            "SomeInteger.noneify raises UnionError, got {text}"
        );
    }

    /// `result_exc.rs materialize_call_arg_constant` stamps
    /// `ConstNone` + `GcRef` for Option-payload `None` (`bookkeeper.py
    /// immutablevalue(None)` → `s_None`). `emit_unit` /
    /// `AggregateShape::Void` keep Void (`rnone.py` `NoneRepr`).
    #[test]
    fn const_none_gcref_annotates_somenone_unit_stays_void() {
        let mut graph = FunctionGraph::new("const_none_payload");
        let entry = graph.startblock;
        let payload = graph.push_op_var(entry, OpKind::ConstNone, true).unwrap();
        FunctionGraph::set_concretetype_of_inline(&payload, crate::model::ConcreteType::GcRef);
        graph.set_return(entry, Some(payload.clone()));
        annotate(&graph);
        match read_binding_some(&payload).as_deref() {
            Some(SomeValue::None_(_)) => {}
            other => panic!("GcRef ConstNone annotates SomeNone, got {other:?}"),
        }

        let mut graph2 = FunctionGraph::new("const_none_unit");
        let entry2 = graph2.startblock;
        let unit = graph2.push_const_none(entry2);
        graph2.set_return(entry2, Some(unit.clone()));
        annotate(&graph2);
        assert_eq!(
            read_binding(&unit),
            ValueType::Void,
            "unit ConstNone stays Void (NoneRepr)"
        );
    }

    #[test]
    fn transform_dead_code_twice_keeps_the_surviving_link() {
        // `transform.py transform_dead_code` keys `links_followed` by
        // link, so a second run leaves the survivor alone even though
        // pruning moved it from exit 1 to exit 0.
        use crate::model::{ExitCase, ExitSwitch, Link};

        let mut graph = FunctionGraph::new("tdc_twice_constant_true_switch");
        let entry = graph.startblock;
        let false_arm = graph.create_block();
        let true_arm = graph.create_block();
        let flag = graph
            .push_op_var(entry, OpKind::ConstBool(true), true)
            .unwrap();
        graph.block_mut(entry).exitswitch = Some(ExitSwitch::Value(flag));
        let false_link =
            Link::from_variables(&graph, vec![], false_arm, Some(ExitCase::Bool(false)))
                .with_llexitcase_from_exitcase();
        let true_link = Link::from_variables(&graph, vec![], true_arm, Some(ExitCase::Bool(true)))
            .with_llexitcase_from_exitcase();
        graph.closeblock(entry, vec![false_link, true_link]);
        graph.set_return(false_arm, None);
        graph.set_return(true_arm, None);

        let mut followed = annotate(&graph);
        let bk = Rc::new(Bookkeeper::new());
        transform_dead_code_after_annotate(&mut graph, &mut followed, &bk);
        transform_dead_code_after_annotate(&mut graph, &mut followed, &bk);
        let exits = &graph.block(entry).exits;
        assert_eq!(exits.len(), 1, "exits after two runs: {exits:?}");
        assert_eq!(exits[0].target, true_arm);
    }

    #[test]
    fn jit_merge_point_none_bool_switch_does_not_union_loop_phi() {
        // `ExtEnterLeaveMarker.compute_result_annotation` is `s_None`.
        // `SomeNone.bool_behavior` is constant False; `annrpython.py flowin`
        // keeps that exit. The Some arm's continue must not mix ConstNone
        // into the unsigned loop phi (`Unsigned ∪ Ref(None)`).
        use crate::model::{ExitCase, ExitSwitch, Link};

        let mut graph = FunctionGraph::new("marker_none_bool_switch");
        let entry = graph.startblock;
        let acc = graph.alloc_value_var();
        FunctionGraph::set_concretetype_of_inline(&acc, crate::model::ConcreteType::Signed);
        graph.push_inputarg_var(entry, acc);
        let none_body = graph.create_block();
        let some_arm = graph.create_block();

        let receiver = graph
            .push_op_var(entry, OpKind::ConstRefNull, true)
            .unwrap();
        let opt = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::method(
                        "jit_merge_point",
                        Some("TupleHashJitDriver".into()),
                    ),
                    args: crate::model::call_args(vec![receiver]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let disc = graph
            .push_op_var(
                entry,
                OpKind::UnaryOp {
                    op: "bool".into(),
                    operand: opt,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.block_mut(entry).exitswitch = Some(ExitSwitch::Value(disc));
        let none_link =
            Link::from_variables(&graph, vec![], none_body, Some(ExitCase::Bool(false)))
                .with_llexitcase_from_exitcase();
        let some_link = Link::from_variables(&graph, vec![], some_arm, Some(ExitCase::Bool(true)))
            .with_llexitcase_from_exitcase();
        graph.closeblock(entry, vec![none_link, some_link]);
        graph.set_goto_mixed(
            none_body,
            entry,
            vec![LinkArg::Const(Constant::new(ConstValue::Int(1)))],
        );
        graph.set_goto_mixed(
            some_arm,
            entry,
            vec![LinkArg::Const(Constant::new(ConstValue::None))],
        );

        annotate_inner(&graph, None).expect(
            "marker s_None / bool False must drop the Some-arm continue before the loop phi",
        );
        let phi = &graph.block(entry).inputargs[0];
        assert!(
            is_integer_family_flat(&read_binding(phi))
                || matches!(
                    read_binding_some(phi).as_deref(),
                    Some(SomeValue::Integer(_))
                ),
            "loop phi stays integer-family, got {:?}",
            read_binding_some(phi)
        );
        assert!(
            graph.block(some_arm).inputargs.iter().all(|v| {
                v.annotation.borrow().is_none() || matches!(read_binding(v), ValueType::Unknown)
            }),
            "Some arm must stay unannotated after the constant-False prune"
        );
    }

    #[test]
    fn every_registered_driver_marker_is_s_none() {
        // `JitDriver._make_extregistryentries`: `jit_merge_point` and
        // `can_enter_jit` are `ExtEnterLeaveMarker`, `loop_header` is
        // `ExtLoopHeader`; each `compute_result_annotation` is `s_None`.
        let marker = |name: &str, receiver: &str| OpKind::Call {
            target: CallTarget::method(name, Some(receiver.into())),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Bool,
        };
        for name in ["jit_merge_point", "can_enter_jit", "loop_header"] {
            let incoming = jit_marker_none_incoming(&marker(name, "TupleHashJitDriver"));
            assert!(
                matches!(
                    incoming,
                    Some(Incoming::Annotation(ref s)) if matches!(s.as_ref(), SomeValue::None_(_))
                ),
                "{name} is s_None"
            );
        }
        assert!(
            jit_marker_none_incoming(&marker("can_enter_jit", "NotADriver")).is_none(),
            "a marker name on an unregistered receiver is not a marker"
        );
    }

    #[test]
    fn integer_constant_keeps_its_value_without_a_bookkeeper() {
        // `bookkeeper.py immutablevalue(int)`: `SomeInteger(nonneg = x >= 0)`
        // with `result.const = x`; `r_uint` is the unsigned shell.
        for (value, nonneg, unsigned) in [
            (ConstValue::Int(-3), false, false),
            (ConstValue::Int(5), true, false),
            (ConstValue::UInt(7), true, true),
        ] {
            let Incoming::Annotation(s) = integer_const_incoming(&value, None) else {
                panic!("{value:?} is an annotation");
            };
            let SomeValue::Integer(si) = s.as_ref() else {
                panic!("{value:?} is SomeInteger, got {s:?}");
            };
            assert_eq!(si.nonneg, nonneg, "{value:?} nonneg");
            assert_eq!(si.unsigned, unsigned, "{value:?} unsigned");
            assert_eq!(s.const_(), Some(&value), "{value:?} keeps its constant");
        }
    }

    fn bound_var(graph: &mut FunctionGraph, sv: SomeValue) -> Variable {
        let entry = graph.startblock;
        let v = graph
            .push_op_var(entry, OpKind::ConstRefNull, true)
            .unwrap();
        *v.annotation.borrow_mut() = Some(Rc::new(sv));
        v
    }

    fn folded_bool(incoming: Option<Incoming>) -> Option<bool> {
        match incoming? {
            Incoming::Annotation(sv) => match sv.const_() {
                Some(ConstValue::Bool(b)) => Some(*b),
                _ => None,
            },
            Incoming::Flat(_) => None,
        }
    }

    #[test]
    fn instance_bool_and_is_none_follow_can_be_none() {
        // `SomeInstance.bool_behavior`: const True unless can_be_None.
        // `binaryop.py is__default`: `is_(x, None)` is const False when x
        // cannot be None; `consider_op` blocks a SomeImpossibleValue arg.
        let mut graph = FunctionGraph::new("instance_bool_is_none");
        let entry = graph.startblock;
        let inst = |can_be_none| {
            SomeValue::Instance(SomeInstance::new(None, can_be_none, Default::default()))
        };
        let sure = bound_var(&mut graph, inst(false));
        let maybe = bound_var(&mut graph, inst(true));
        let impossible = bound_var(&mut graph, SomeValue::Impossible);
        let none = graph.push_const_none(entry);
        *none.annotation.borrow_mut() = Some(Rc::new(s_none()));
        let bool_of = |operand: &Variable| OpKind::UnaryOp {
            op: "bool".into(),
            operand: operand.clone(),
            result_ty: ValueType::Int,
        };
        let is_ = |lhs: &Variable, rhs: &Variable| OpKind::BinOp {
            op: "is_".into(),
            lhs: lhs.clone(),
            rhs: rhs.clone(),
            result_ty: ValueType::Int,
        };
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&bool_of(&sure))),
            Some(true)
        );
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&bool_of(&maybe))),
            None
        );
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&is_(&sure, &none))),
            Some(false)
        );
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&is_(&none, &sure))),
            Some(false)
        );
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&is_(&maybe, &none))),
            None
        );
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&is_(&impossible, &none))),
            None
        );
        // A `ValueType::Str` shell and a `SomePtr` say nothing about NULL:
        // `p.is_null()` on either stays a runtime test.
        let string = bound_var(
            &mut graph,
            SomeValue::String(crate::annotator::model::SomeString::new(false, false)),
        );
        let ptr = bound_var(
            &mut graph,
            crate::annotator::bookkeeper::gcref_ptr_annotation(),
        );
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&is_(&string, &none))),
            None
        );
        assert_eq!(
            folded_bool(bool_and_none_compare_incoming(&is_(&ptr, &none))),
            None
        );
    }

    #[test]
    fn is_none_switch_narrows_the_operand_on_each_link() {
        // `binaryop.py is__default` `bind`: the false branch knows `x` is
        // `nonnoneify()`d, the true branch that it is `s_None`.
        // `annrpython.py follow_link` passes `pair(s_out, s_constraint)
        // .improve()`, so `bool(x)` after the false link is const True.
        let mut graph = FunctionGraph::new("is_none_narrows");
        let entry = graph.startblock;
        let x = graph.alloc_value_var();
        *x.annotation.borrow_mut() = Some(Rc::new(SomeValue::Instance(SomeInstance::new(
            None,
            true,
            Default::default(),
        ))));
        graph.push_inputarg_var(entry, x.clone());
        let none = graph.push_const_none(entry);
        let is_none = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".into(),
                    lhs: x.clone(),
                    rhs: none,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        let (none_arm, none_args) = graph.create_block_with_arg_vars(1);
        let (some_arm, some_args) = graph.create_block_with_arg_vars(1);
        graph.set_branch(
            entry,
            is_none,
            none_arm,
            vec![x.clone()],
            some_arm,
            vec![x.clone()],
        );
        let truth = graph
            .push_op_var(
                some_arm,
                OpKind::UnaryOp {
                    op: "bool".into(),
                    operand: some_args[0].clone(),
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(some_arm, Some(truth.clone()));
        let falsity = graph
            .push_op_var(
                none_arm,
                OpKind::UnaryOp {
                    op: "bool".into(),
                    operand: none_args[0].clone(),
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(none_arm, Some(falsity.clone()));

        annotate_inner(&graph, None).expect("is_ switch annotates");
        assert!(
            matches!(
                read_binding_some(&some_args[0]).as_deref(),
                Some(SomeValue::Instance(inst)) if !inst.can_be_none
            ),
            "false link passes x.nonnoneify(), got {:?}",
            read_binding_some(&some_args[0])
        );
        assert!(
            matches!(
                read_binding_some(&none_args[0]).as_deref(),
                Some(SomeValue::None_(_))
            ),
            "true link passes s_None, got {:?}",
            read_binding_some(&none_args[0])
        );
        assert_eq!(
            read_binding_some(&truth).and_then(|s| s.const_().cloned()),
            Some(ConstValue::Bool(true)),
        );
        assert_eq!(
            read_binding_some(&falsity).and_then(|s| s.const_().cloned()),
            Some(ConstValue::Bool(false)),
        );
    }

    #[test]
    fn exitcase_key_follows_python_dict_equality() {
        // `knowntypedata.get(link.exitcase, {})`: `1 == True`, `2` matches
        // neither truth key.
        let mut graph = FunctionGraph::new("exitcase_key");
        let target = graph.create_block();
        let link = |case| Link::from_variables(&graph, vec![], target, Some(case));
        assert_eq!(
            exitcase_key(&link(ExitCase::Const(ConstValue::Int(1))), false),
            Some(ExitCaseKey::Bool(true))
        );
        assert_eq!(
            exitcase_key(&link(ExitCase::Const(ConstValue::UInt(0))), false),
            Some(ExitCaseKey::Bool(false))
        );
        assert_eq!(
            exitcase_key(&link(ExitCase::Const(ConstValue::Int(2))), false),
            None
        );
        assert_eq!(
            exitcase_key(&link(ExitCase::Const(ConstValue::Int(2))), true),
            Some(ExitCaseKey::Int(2))
        );
        assert_eq!(
            exitcase_key(&link(ExitCase::Bool(true)), true),
            Some(ExitCaseKey::Int(1))
        );
    }

    #[test]
    fn impossible_constraint_ignores_the_link() {
        // `annrpython.py follow_link`: `if s_out == s_ImpossibleValue:
        // ignore_link = True`, so the link is not in `links_followed` and
        // its target gets no binding. `s_None.nonnoneify()` is impossible.
        let mut graph = FunctionGraph::new("impossible_constraint");
        let entry = graph.startblock;
        let x = graph.alloc_value_var();
        *x.annotation.borrow_mut() = Some(Rc::new(s_none()));
        graph.push_inputarg_var(entry, x.clone());
        let (target, args) = graph.create_block_with_arg_vars(1);
        graph.set_goto(entry, target, vec![x.clone()]);
        graph.set_return(target, None);
        let link = graph.block(entry).exits[0].clone();
        let mut constraints = HashMap::new();
        constraints.insert(Rc::new(x.clone()), s_none().nonnoneify());
        let mut owned = None;
        assert_eq!(
            follow_link(&graph, &link, &constraints, None, &mut owned).unwrap(),
            None
        );
        assert!(read_binding_some(&args[0]).is_none());
    }

    #[test]
    fn declared_ref_shell_is_can_be_none_unless_the_spelling_is_non_null() {
        // A declared type names no producer: the front end peels
        // `*mut PyObject` to the bare root, so only `&T` / `Box<T>` /
        // `NonNull<T>` rule NULL out (`SomeInstance.bool_behavior`).
        let can_be_none = |ty: ValueType| match shell_for(&ty, None) {
            Some(SomeValue::Instance(inst)) => inst.can_be_none,
            other => panic!("{ty:?} must shell as SomeInstance, got {other:?}"),
        };
        assert!(can_be_none(ValueType::Ref(None)));
        assert!(can_be_none(ValueType::Ref(Some(
            "pyobject::PyObject".to_string()
        ))));
        assert!(can_be_none(ValueType::Ref(Some(
            "*mut pyobject::PyObject".to_string()
        ))));
        assert!(!can_be_none(ValueType::Ref(Some(
            "&pyobject::PyObject".to_string()
        ))));
        assert!(!can_be_none(ValueType::Ref(Some(
            "Box<pyobject::PyObject>".to_string()
        ))));
    }

    #[test]
    fn jit_merge_point_is_none_is_constant_true() {
        // `rnone.py rtype_is_None` of `none_repr` is `Constant(True)`.
        // `push_niche_is_some` is `is_(opt, None)`; after peel the
        // switch is that True for a marker None.
        let mut graph = FunctionGraph::new("marker_is_none");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(entry, OpKind::ConstRefNull, true)
            .unwrap();
        let opt = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::method(
                        "jit_merge_point",
                        Some("TupleHashJitDriver".into()),
                    ),
                    args: crate::model::call_args(vec![receiver]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let none = graph.push_const_none(entry);
        let is_none = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".into(),
                    lhs: opt,
                    rhs: none,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(is_none.clone()));
        annotate(&graph);
        match read_binding_some(&is_none).as_deref() {
            Some(sv @ SomeValue::Bool(_)) => {
                assert!(
                    sv.is_constant(),
                    "is_(s_None, None) is constant, got {sv:?}"
                );
                assert_eq!(sv.const_(), Some(&ConstValue::Bool(true)));
            }
            other => panic!("is_(s_None, None) is SomeBool const true, got {other:?}"),
        }
    }

    #[test]
    fn hint_and_same_as_none_stay_somenone() {
        // `unaryop.py SomeObject.hint` returns the operand annotation.
        // `same_as` with unknown `result_ty` is the same identity.
        let mut graph = FunctionGraph::new("hint_same_as_none");
        let entry = graph.startblock;
        let none = graph.push_const_none(entry);
        let hinted = graph
            .push_op_var(
                entry,
                OpKind::Hint {
                    value: none.clone(),
                    kind: crate::hints::HintKind::Promote,
                },
                true,
            )
            .unwrap();
        let same = graph
            .push_op_var(
                entry,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: none,
                    result_ty: ValueType::Unknown,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(hinted.clone()));
        annotate(&graph);
        match read_binding_some(&hinted).as_deref() {
            Some(SomeValue::None_(_)) => {}
            other => panic!("Hint(None) is SomeNone, got {other:?}"),
        }
        match read_binding_some(&same).as_deref() {
            Some(SomeValue::None_(_)) => {}
            other => panic!("same_as(None, Unknown result_ty) is SomeNone, got {other:?}"),
        }
    }

    #[test]
    fn is_none_none_is_constant_true() {
        let mut graph = FunctionGraph::new("is_none_none");
        let entry = graph.startblock;
        let a = graph.push_const_none(entry);
        let b = graph.push_const_none(entry);
        let is_ = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".into(),
                    lhs: a,
                    rhs: b,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(is_.clone()));
        annotate(&graph);
        match read_binding_some(&is_).as_deref() {
            Some(sv @ SomeValue::Bool(_)) => {
                assert!(sv.is_constant(), "is_(None, None) is constant, got {sv:?}");
                assert_eq!(sv.const_(), Some(&ConstValue::Bool(true)));
            }
            other => panic!("is_(None, None) is SomeBool const true, got {other:?}"),
        }
    }

    #[test]
    fn is_none_int_zero_is_constant_false() {
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("is_none_int");
        let entry = graph.startblock;
        let none = graph.push_const_none(entry);
        let zero = graph.push_op_var(entry, OpKind::ConstInt(0), true).unwrap();
        let is_ = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".into(),
                    lhs: none,
                    rhs: zero,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(is_.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&is_).as_deref() {
            Some(sv @ SomeValue::Bool(_)) => {
                assert!(
                    sv.is_constant(),
                    "is_(None, Int(0)) is constant, got {sv:?}"
                );
                assert_eq!(sv.const_(), Some(&ConstValue::Bool(false)));
            }
            other => panic!("is_(None, Int(0)) is SomeBool const false, got {other:?}"),
        }
    }

    #[test]
    fn is_s_none_void_variable_that_is_not_s_none_is_not_constant() {
        // `SingleFrozenPBCRepr.lowleveltype` is Void (`rpbc.py`). A live
        // Void Input is not `s_None`; `is__default` is constant only when
        // both annotations are constants.
        let mut graph = FunctionGraph::new("is_none_void_var");
        let entry = graph.startblock;
        let none = graph.push_const_none(entry);
        let void_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "v".into(),
                    ty: ValueType::Void,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let is_none = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "is_".into(),
                    lhs: none,
                    rhs: void_var,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(is_none.clone()));
        annotate(&graph);
        match read_binding_some(&is_none).as_deref() {
            Some(sv @ SomeValue::Bool(_)) => {
                assert!(
                    !sv.is_constant(),
                    "is_(s_None, Void-not-s_None) must not be constant, got {sv:?}"
                );
            }
            Some(other) => assert!(
                !other.is_constant(),
                "is_(s_None, Void-not-s_None) must not be constant, got {other:?}"
            ),
            None => {}
        }
    }

    #[test]
    fn jit_merge_point_on_unregistered_receiver_is_not_s_none() {
        let mut graph = FunctionGraph::new("unregistered_marker");
        let entry = graph.startblock;
        let receiver = graph
            .push_op_var(entry, OpKind::ConstRefNull, true)
            .unwrap();
        let opt = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::method("jit_merge_point", Some("SomeOtherType".into())),
                    args: crate::model::call_args(vec![receiver]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(opt.clone()));
        annotate(&graph);
        assert!(
            !operand_is_s_none(&opt),
            "unregistered jit_merge_point must not annotate s_None, got {:?}",
            read_binding_some(&opt)
        );
    }

    #[test]
    fn constant_bool_false_switch_follows_int_zero_exit() {
        use crate::model::{ExitCase, ExitSwitch, Link};

        let mut graph = FunctionGraph::new("bool_false_int_switch");
        let entry = graph.startblock;
        let sw = graph
            .push_op_var(entry, OpKind::ConstBool(false), true)
            .unwrap();
        let zero_arm = graph.create_block();
        let one_arm = graph.create_block();
        graph.block_mut(entry).exitswitch = Some(ExitSwitch::Value(sw));
        let zero_link = Link::from_variables(
            &graph,
            vec![],
            zero_arm,
            Some(ExitCase::Const(ConstValue::Int(0))),
        )
        .with_llexitcase_from_exitcase();
        let one_link = Link::from_variables(
            &graph,
            vec![],
            one_arm,
            Some(ExitCase::Const(ConstValue::Int(1))),
        )
        .with_llexitcase_from_exitcase();
        graph.closeblock(entry, vec![zero_link, one_link]);
        let z = graph
            .push_op_var(zero_arm, OpKind::ConstInt(0), true)
            .unwrap();
        let o = graph
            .push_op_var(one_arm, OpKind::ConstInt(1), true)
            .unwrap();
        graph.set_return(zero_arm, Some(z));
        graph.set_return(one_arm, Some(o));
        annotate(&graph);
        assert!(
            graph.block(zero_arm).operations.iter().any(|op| {
                op.result
                    .as_ref()
                    .is_some_and(|v| v.annotation.borrow().is_some())
            }),
            "False == 0 must follow the Int(0) exit"
        );
        assert!(
            graph.block(one_arm).operations.iter().all(|op| {
                op.result
                    .as_ref()
                    .map(|v| v.annotation.borrow().is_none())
                    .unwrap_or(true)
            }),
            "False == 0 must not follow the Int(1) exit"
        );
    }

    #[test]
    fn constant_int_zero_switch_follows_bool_false_exit() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::model::{ExitCase, ExitSwitch, Link};

        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("int_zero_bool_switch");
        let entry = graph.startblock;
        let sw = graph.push_op_var(entry, OpKind::ConstInt(0), true).unwrap();
        let false_arm = graph.create_block();
        let true_arm = graph.create_block();
        graph.block_mut(entry).exitswitch = Some(ExitSwitch::Value(sw));
        let false_link =
            Link::from_variables(&graph, vec![], false_arm, Some(ExitCase::Bool(false)))
                .with_llexitcase_from_exitcase();
        let true_link = Link::from_variables(&graph, vec![], true_arm, Some(ExitCase::Bool(true)))
            .with_llexitcase_from_exitcase();
        graph.closeblock(entry, vec![false_link, true_link]);
        let z = graph
            .push_op_var(false_arm, OpKind::ConstInt(0), true)
            .unwrap();
        let o = graph
            .push_op_var(true_arm, OpKind::ConstInt(1), true)
            .unwrap();
        graph.set_return(false_arm, Some(z));
        graph.set_return(true_arm, Some(o));
        annotate_with_bookkeeper(&graph, Some(&bk));
        assert!(
            graph.block(false_arm).operations.iter().any(|op| {
                op.result
                    .as_ref()
                    .is_some_and(|v| v.annotation.borrow().is_some())
            }),
            "0 == False must follow the Bool(false) exit"
        );
        assert!(
            graph.block(true_arm).operations.iter().all(|op| {
                op.result
                    .as_ref()
                    .map(|v| v.annotation.borrow().is_none())
                    .unwrap_or(true)
            }),
            "0 == False must not follow the Bool(true) exit"
        );
    }

    #[test]
    fn typed_null_raw_phi_keeps_raw_class() {
        use std::collections::HashSet;

        let bk = Rc::new(Bookkeeper::new());
        bk.set_raw_alloc_flavor_structs(HashSet::from(["X".to_string()]));
        let classdef = bk
            .getuniqueclassdef_for_struct_root("X")
            .expect("raw-flavor classdef");
        let mut graph = FunctionGraph::new("typed_null_raw_phi");
        let pred1 = graph.create_block();
        let pred2 = graph.create_block();
        let x_var = graph
            .push_op_var(
                pred1,
                OpKind::Input {
                    name: "x".into(),
                    ty: ValueType::Ref(Some("X".into())),
                    class_root: Some("X".into()),
                    param: None,
                },
                true,
            )
            .unwrap();
        let null_var = graph.push_null_raw_ptr_with_spelling(pred2, Some("X"));
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi_var = phi_args[0].clone();
        branch_start_to_preds(&mut graph, pred1, pred2);
        graph.set_goto(pred1, join, vec![x_var]);
        graph.set_goto(pred2, join, vec![null_var]);
        graph.set_return(join, Some(phi_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&phi_var).as_deref() {
            Some(SomeValue::Instance(inst)) => {
                assert!(
                    inst.classdef
                        .as_ref()
                        .is_some_and(|cd| Rc::ptr_eq(cd, &classdef))
                );
                assert!(inst.can_be_none);
            }
            other => panic!("expected nullable instance of X, got {other:?}"),
        }
    }

    /// `Option<fn>` Input is `SomePtr(Ptr(FuncType))` (`ann_nullptr`),
    /// not `s_None` / `NoneRepr` Void.
    #[test]
    fn option_fn_input_annotates_as_someptr() {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};

        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("takes_option_fn");
        let entry = graph.startblock;
        let f_var = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "func".to_string(),
                    ty: ValueType::Int,
                    class_root: Some("Option<fn>".to_string()),
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(f_var.clone()));
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&f_var).as_deref() {
            Some(sv) if somevalue_is_fn_ptr(sv) => {}
            other => panic!("Option<fn> Input is SomePtr(FuncType), got {other:?}"),
        }
        match f_var.concretetype() {
            Some(LowLevelType::Ptr(ref p)) if matches!(p.TO, PtrTarget::Func(_)) => {}
            other => panic!("Option<fn> Input stamps Ptr(FuncType), got {other:?}"),
        }
    }

    /// Int-banked `Option<ProfileFunc>` Input stays the interned family
    /// PBC (`executioncontext.py` `setllprofile`; `rpbc.py`
    /// `FunctionsPBCRepr`) after `fn_ptr_annotation_incoming`.
    #[test]
    fn legacy_profilefunc_input_stays_nullable_pbc() {
        use crate::annotator::description::FunctionDesc;
        use crate::flowspace::argument::Signature;
        use std::cell::RefCell;

        let bk = Rc::new(Bookkeeper::new());
        let desc = Rc::new(RefCell::new(FunctionDesc::new(
            bk.clone(),
            None,
            "hook_a",
            Signature::new(Vec::<String>::new(), None, None),
            None,
            None,
        )));
        bk.set_profilefunc_family(
            vec![DescEntry::function(desc)],
            vec!["hook_a".into()],
            vec!["Option<fn(i64) -> i64>".into(), "fn(i64) -> i64".into()],
        );

        let mut graph = FunctionGraph::new("store_profilefunc");
        let entry = graph.startblock;
        let kind = OpKind::Input {
            name: "func".to_string(),
            ty: ValueType::Int,
            class_root: Some("option::Option<fn(i64) -> i64>".to_string()),
            param: None,
        };
        let f_var = graph.push_op_var(entry, kind.clone(), true).unwrap();
        graph.set_return(entry, Some(f_var.clone()));
        match fn_ptr_annotation_incoming(Some(&bk), &f_var, &kind) {
            Some(Incoming::Annotation(sv)) => match sv.as_ref() {
                SomeValue::PBC(pbc) => {
                    assert!(
                        pbc.can_be_none,
                        "ProfileFunc Input is SomePBC.noneify, can_be_None"
                    );
                    assert_eq!(pbc.descriptions.len(), 1);
                }
                other => panic!("ProfileFunc Input binds nullable family PBC, got {other:?}"),
            },
            Some(Incoming::Flat(ty)) => {
                panic!("fn_ptr_annotation_incoming binds Annotation, got Flat({ty:?})")
            }
            None => panic!("fn_ptr_annotation_incoming binds Annotation, got None"),
        }
        annotate_with_bookkeeper(&graph, Some(&bk));
        match read_binding_some(&f_var).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert!(pbc.can_be_none, "bound ProfileFunc Input stays can_be_None");
                assert_eq!(pbc.descriptions.len(), 1);
            }
            other => panic!("bound ProfileFunc Input stays nullable family PBC, got {other:?}"),
        }
    }

    /// Untyped `null_fn` annotates as constant `SomePtr` (`ann_nullptr`).
    /// A spelled `fn` / `Option<fn>` null is `s_None`.
    #[test]
    fn typed_null_fn_annotates_as_constant_someptr() {
        use crate::annotator::model::SomeObjectTrait;

        let bk = Rc::new(Bookkeeper::new());
        let mut untyped = FunctionGraph::new("typed_null_fn_untyped");
        let entry = untyped.startblock;
        let null_var = untyped.push_null_fn_ptr_with_spelling(entry, None);
        untyped.set_return(entry, Some(null_var.clone()));
        annotate_with_bookkeeper(&untyped, Some(&bk));
        match read_binding_some(&null_var).as_deref() {
            Some(sv @ SomeValue::Ptr(_)) => {
                assert!(
                    somevalue_is_fn_ptr(sv) && sv.is_constant(),
                    "untyped null_fn must be immutablevalue SomePtr(FuncType), got {sv:?}"
                );
            }
            other => panic!("untyped: expected constant SomePtr, got {other:?}"),
        }

        let mut spelled = FunctionGraph::new("typed_null_fn_spelled");
        let entry = spelled.startblock;
        let null_var = spelled.push_null_fn_ptr_with_spelling(entry, Some("fn() -> i64"));
        spelled.set_return(entry, Some(null_var.clone()));
        annotate_with_bookkeeper(&spelled, Some(&bk));
        match read_binding_some(&null_var).as_deref() {
            Some(sv @ SomeValue::None_(_)) => {
                assert!(sv.is_constant(), "spelled null_fn is s_None, got {sv:?}");
            }
            other => panic!("spelled: expected constant s_None, got {other:?}"),
        }
    }

    /// A join of spelled `null_fn` (`s_None`) with a function-PBC
    /// noneifies (`binaryop.py` `pairtype(SomeObject, SomeNone)`). Two
    /// identical `s_None` constants stay constant.
    #[test]
    fn typed_null_fn_join_drops_constant_unless_both_sides_match() {
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::annotator::model::{SomeObjectTrait, SomePBC};
        use crate::flowspace::argument::Signature;
        use std::cell::RefCell;

        let bk = Rc::new(Bookkeeper::new());
        let spelling = "fn() -> i64";
        let s_fn = SomeValue::PBC(SomePBC::new(
            vec![DescEntry::function(Rc::new(RefCell::new(
                FunctionDesc::new(
                    bk.clone(),
                    None,
                    "f",
                    Signature::new(vec![], None, None),
                    None,
                    None,
                ),
            )))],
            false,
        ));

        let mixed = {
            let mut graph = FunctionGraph::new("typed_null_fn_mixed_join");
            let pred_const = graph.create_block();
            let pred_live = graph.create_block();
            let null_var = graph.push_null_fn_ptr_with_spelling(pred_const, Some(spelling));
            let live_var = graph.alloc_value_var();
            *live_var.annotation.borrow_mut() = Some(Rc::new(s_fn.clone()));
            let (join, phi_args) = graph.create_block_with_arg_vars(1);
            let phi_var = phi_args[0].clone();
            branch_start_to_preds(&mut graph, pred_const, pred_live);
            graph.set_goto(pred_const, join, vec![null_var]);
            graph.set_goto(pred_live, join, vec![live_var]);
            graph.set_return(join, Some(phi_var.clone()));
            annotate_with_bookkeeper(&graph, Some(&bk));
            phi_var
        };
        match read_binding_some(&mixed).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert!(pbc.can_be_none, "s_None ∪ PBC noneifies, got {pbc:?}");
            }
            other => panic!("expected noneified SomePBC join, got {other:?}"),
        }

        let identical = {
            let mut graph = FunctionGraph::new("typed_null_fn_identical_join");
            let pred1 = graph.create_block();
            let pred2 = graph.create_block();
            let null1 = graph.push_null_fn_ptr_with_spelling(pred1, Some(spelling));
            let null2 = graph.push_null_fn_ptr_with_spelling(pred2, Some(spelling));
            let (join, phi_args) = graph.create_block_with_arg_vars(1);
            let phi_var = phi_args[0].clone();
            branch_start_to_preds(&mut graph, pred1, pred2);
            graph.set_goto(pred1, join, vec![null1]);
            graph.set_goto(pred2, join, vec![null2]);
            graph.set_return(join, Some(phi_var.clone()));
            annotate_with_bookkeeper(&graph, Some(&bk));
            phi_var
        };
        match read_binding_some(&identical).as_deref() {
            Some(sv @ SomeValue::None_(_)) => {
                assert!(
                    sv.is_constant(),
                    "join of two identical spelled null_fn constants must stay s_None, got {sv:?}"
                );
            }
            other => panic!("expected constant s_None join, got {other:?}"),
        }
    }

    /// A 0-arg `fn_const_segments` Call annotates as `SomePBC([FunctionDesc])`
    /// (`bookkeeper.py` `immutablevalue` / `getdesc` of the registry host).
    /// Join with spelled `null_fn` (`s_None`) is `SomePBC(can_be_None=True)`
    /// (`model.py` `SomePBC.noneify`).
    #[test]
    fn fn_const_incoming_is_somepbc_and_join_with_spelled_null_fn_noneifies() {
        use crate::flowspace::model::{GraphFunc, HostObject};

        let bk = Rc::new(Bookkeeper::new());
        let gf = GraphFunc::new(
            "fn_const_callee",
            crate::flowspace::model::Constant::new(ConstValue::Dict(Default::default())),
        );
        let host = HostObject::new_user_function(gf);
        bk.getdesc(&host).expect("FunctionDesc in descs");

        let mut incoming_graph = FunctionGraph::new("fn_const_incoming");
        let entry = incoming_graph.startblock;
        let fn_var = incoming_graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        crate::model::FN_CONST_HEAD,
                        "fn_const_callee",
                    ]),
                    args: crate::model::call_args(vec![]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        incoming_graph.set_return(entry, Some(fn_var.clone()));
        annotate_with_bookkeeper(&incoming_graph, Some(&bk));
        match read_binding_some(&fn_var).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert!(!pbc.can_be_none, "fn_const dest is SomePBC, got {pbc:?}");
                assert_eq!(pbc.descriptions.len(), 1);
            }
            other => panic!("fn_const dest expected SomePBC, got {other:?}"),
        }
        assert_eq!(
            read_binding(&fn_var),
            ValueType::Int,
            "FunctionsPBCRepr Ptr(FuncType) word is Int"
        );

        let mixed = {
            let mut graph = FunctionGraph::new("fn_const_null_fn_join");
            let pred_fn = graph.create_block();
            let pred_none = graph.create_block();
            let fn_var = graph
                .push_op_var(
                    pred_fn,
                    OpKind::Call {
                        target: CallTarget::function_path([
                            crate::model::FN_CONST_HEAD,
                            "fn_const_callee",
                        ]),
                        args: crate::model::call_args(vec![]),
                        result_ty: ValueType::Int,
                    },
                    true,
                )
                .unwrap();
            let null_var = graph.push_null_fn_ptr_with_spelling(pred_none, Some("fn() -> i64"));
            let (join, phi_args) = graph.create_block_with_arg_vars(1);
            let phi_var = phi_args[0].clone();
            branch_start_to_preds(&mut graph, pred_fn, pred_none);
            graph.set_goto(pred_fn, join, vec![fn_var]);
            graph.set_goto(pred_none, join, vec![null_var]);
            graph.set_return(join, Some(phi_var.clone()));
            annotate_with_bookkeeper(&graph, Some(&bk));
            phi_var
        };
        match read_binding_some(&mixed).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert!(
                    pbc.can_be_none,
                    "s_None ∪ fn_const PBC noneifies, got {pbc:?}"
                );
            }
            other => panic!("expected noneified SomePBC join, got {other:?}"),
        }
        assert_eq!(read_binding(&mixed), ValueType::Int);
    }

    /// Residual-only nested FunDecl `c::parent#2::f`: the descriptor's
    /// GraphFunc name is the short leaf `f`, the constant names the
    /// FunDecl identity. Select by `FunctionDesc.funcobj_keys`
    /// (`bookkeeper.py Bookkeeper.getdesc`), not by scanning short names.
    #[test]
    fn fn_const_residual_nested_identity_annotates_somepbc() {
        use crate::flowspace::argument::Signature;
        use crate::flowspace::model::GraphFunc;
        use crate::translator::rtyper::call_registry::{CallRegistry, FunctionPathKey};

        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(Rc::clone(&bk));
        let identity_path = crate::parse::CallPath::from_segments(["c", "parent#2", "f"]);
        let identity = FunctionPathKey::from(&identity_path);
        let harvest = FunctionPathKey::from_segments(["parent", "f"]);
        let gf = GraphFunc::new(
            "f",
            crate::flowspace::model::Constant::new(ConstValue::Dict(Default::default())),
        );
        registry.get_or_register_with_func(
            identity,
            Signature::new(vec!["x".into()], None, None),
            gf,
        );
        registry.alias(harvest, &FunctionPathKey::from(&identity_path));

        let mut incoming_graph = FunctionGraph::new("fn_const_residual_nested");
        let entry = incoming_graph.startblock;
        let fn_var = incoming_graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::FunctionPath {
                        segments: vec![
                            crate::model::FN_CONST_HEAD.to_string(),
                            "parent".to_string(),
                            "f".to_string(),
                        ],
                        resolved_path: Some(identity_path),
                        fun_decl_id: None,
                        specialization: crate::parse::GraphSpecialization::Regular,
                        is_closure_body: false,
                    },
                    args: crate::model::call_args(vec![]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        incoming_graph.set_return(entry, Some(fn_var.clone()));
        annotate_with_bookkeeper(&incoming_graph, Some(&bk));
        match read_binding_some(&fn_var).as_deref() {
            Some(SomeValue::PBC(pbc)) => {
                assert!(
                    !pbc.can_be_none,
                    "residual fn_const dest is SomePBC, got {pbc:?}"
                );
                assert_eq!(pbc.descriptions.len(), 1);
            }
            other => panic!("residual nested fn_const dest expected SomePBC, got {other:?}"),
        }
    }

    /// Harvest and owner/leaf of one FunDecl identity resolve to one
    /// HostObject (`bookkeeper.py Bookkeeper.getdesc`).
    #[test]
    fn fn_const_registered_host_one_host_for_foreign_method_identity() {
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::call_registry::CallRegistry;
        use crate::translator::rtyper::cutover::register_foreign_opaque_method_externals;

        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(Rc::clone(&bk));
        let identity =
            crate::parse::CallPath::from_segments(["num_bigint", "bigint", "<Impl>", "add"]);
        let harvest = vec![
            "bigint".to_string(),
            "BigInt".to_string(),
            "add".to_string(),
        ];
        let owner_leaf = vec![
            "num_bigint".to_string(),
            "bigint".to_string(),
            "BigInt".to_string(),
            "add".to_string(),
        ];
        let signature = Signature::new(vec!["self".to_string(), "rhs".to_string()], None, None);
        register_foreign_opaque_method_externals(
            &registry,
            &[
                (harvest, signature.clone(), ValueType::Int, identity.clone()),
                (owner_leaf, signature, ValueType::Int, identity.clone()),
            ],
        );
        let host = fn_const_registered_host(&bk, &identity)
            .expect("one FunDecl identity selects one HostObject");
        let again = fn_const_registered_host(&bk, &identity).expect("repeat");
        assert_eq!(host, again);
    }

    /// Two hosts share a crate-stripped suffix; the constant's exact
    /// FunDecl identity selects the matching host (`CallRegistry::lookup`).
    #[test]
    fn fn_const_registered_host_exact_identity_beats_shared_stripped_suffix() {
        use crate::flowspace::argument::Signature;
        use crate::local_crates::with_local_crate_root;
        use crate::translator::rtyper::call_registry::{CallRegistry, FunctionPathKey};

        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(Rc::clone(&bk));
        let signature = Signature::new(vec!["x".to_string()], None, None);
        let a = registry.get_or_register(
            FunctionPathKey::from_segments(["host_a", "mod", "f"]),
            signature.clone(),
        );
        let b = registry.get_or_register(
            FunctionPathKey::from_segments(["host_b", "mod", "f"]),
            signature,
        );
        with_local_crate_root("crate_a", || {
            a.function_desc.borrow_mut().record_funcobj_key(
                FunctionPathKey::from_segments(["crate_a", "mod", "f"]).shared_path(),
            );
        });
        with_local_crate_root("crate_b", || {
            b.function_desc.borrow_mut().record_funcobj_key(
                FunctionPathKey::from_segments(["crate_b", "mod", "f"]).shared_path(),
            );
        });
        let identity = crate::parse::CallPath::from_segments(["crate_a", "mod", "f"]);
        // Lookup under `crate_a` so a stripped-suffix intersection
        // (`call_registry_funcobj_spellings`) would also hit B's
        // `mod::f` row. Exact FunDecl identity must still pick A.
        with_local_crate_root("crate_a", || {
            let host = fn_const_registered_host(&bk, &identity)
                .expect("exact FunDecl identity selects the matching host");
            assert_eq!(host, a.host_object);
            assert_ne!(host, b.host_object);
        });
    }

    /// Descriptor records `mod::f`; the local crate root is `crate_a`.
    /// Constant `crate_a::mod::f` is the same item (`CallRegistry::lookup`
    /// / `local_crate_same_item_path`).
    #[test]
    fn fn_const_registered_host_local_crate_alias_of_stripped_key() {
        use crate::flowspace::argument::Signature;
        use crate::local_crates::with_local_crate_root;
        use crate::translator::rtyper::call_registry::{CallRegistry, FunctionPathKey};

        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(Rc::clone(&bk));
        let signature = Signature::new(vec!["x".to_string()], None, None);
        let entry =
            registry.get_or_register(FunctionPathKey::from_segments(["mod", "f"]), signature);
        with_local_crate_root("crate_a", || {
            let identity = crate::parse::CallPath::from_segments(["crate_a", "mod", "f"]);
            let host = fn_const_registered_host(&bk, &identity)
                .expect("local crate alias of recorded mod::f");
            assert_eq!(host, entry.host_object);
        });
    }

    /// A harvested foreign crate root is not a local-crate alias.
    #[test]
    fn fn_const_registered_host_foreign_root_is_not_an_alias() {
        use crate::flowspace::argument::Signature;
        use crate::local_crates::with_local_crate_root;
        use crate::translator::rtyper::call_registry::{CallRegistry, FunctionPathKey};

        let bk = Rc::new(Bookkeeper::new());
        let registry = CallRegistry::new(Rc::clone(&bk));
        let signature = Signature::new(vec!["x".to_string()], None, None);
        let _entry =
            registry.get_or_register(FunctionPathKey::from_segments(["mod", "f"]), signature);
        with_local_crate_root("crate_a", || {
            let identity = crate::parse::CallPath::from_segments(["other_crate", "mod", "f"]);
            assert!(
                fn_const_registered_host(&bk, &identity).is_none(),
                "foreign crate root is not an alias of recorded mod::f"
            );
        });
    }

    fn builtin_code_fn_spelling() -> &'static str {
        "fn(&[PyObjectRef]) -> Result<PyObjectRef, PyError>"
    }

    fn startup_fn_spelling() -> &'static str {
        "fn(PyObjectRef, *const PyExecutionContext) -> Result<(), PyError>"
    }

    fn someptr_ll(sv: &SomeValue) -> &crate::translator::rtyper::lltypesystem::lltype::Ptr {
        match sv {
            SomeValue::Ptr(p) => &p.ll_ptrtype,
            other => panic!("expected SomePtr, got {other:?}"),
        }
    }

    fn fn_ptr_func_type(
        sv: &SomeValue,
    ) -> &crate::translator::rtyper::lltypesystem::lltype::FuncType {
        use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
        match &someptr_ll(sv).TO {
            PtrTarget::Func(ft) => ft,
            other => panic!("expected Ptr(FuncType), got {other:?}"),
        }
    }

    /// Typed `null_fn` ∪ a function-PBC is noneified PBC (`s_None` ∪
    /// `SomePBC`). FieldRead dests are no longer forced `SomePtr`.
    #[test]
    fn typed_null_fn_phi_fn_fieldread_is_someptr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::annotator::model::SomePBC;
        use crate::flowspace::argument::Signature;
        use std::cell::RefCell;

        let spelling = builtin_code_fn_spelling();
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("typed_null_fn_phi_fn_fieldread");
        let pred_null = graph.create_block();
        let pred_field = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let null_var = graph.push_null_fn_ptr_with_spelling(pred_null, Some(spelling));
        let field_var = graph.alloc_value_var();
        *field_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::PBC(SomePBC::new(
            vec![DescEntry::function(Rc::new(RefCell::new(
                FunctionDesc::new(
                    bk.clone(),
                    None,
                    "builtin_code_func",
                    Signature::new(vec![], None, None),
                    None,
                    None,
                ),
            )))],
            false,
        ))));
        branch_start_to_preds(&mut graph, pred_null, pred_field);
        graph.set_goto(pred_null, join, vec![null_var.clone()]);
        graph.set_goto(pred_field, join, vec![field_var.clone()]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, Some(&bk)).expect("typed null_fn ∪ function PBC");
        let phi_sv = read_binding_some(&phi).expect("phi annotated");
        let null_sv = read_binding_some(&null_var).expect("null_fn annotated");
        assert!(
            matches!(null_sv.as_ref(), SomeValue::None_(_)),
            "spelled null_fn is s_None, got {:?}",
            null_sv
        );
        match phi_sv.as_ref() {
            SomeValue::PBC(pbc) => assert!(pbc.can_be_none, "s_None ∪ PBC noneifies"),
            other => panic!("phi is noneified SomePBC, got {other:?}"),
        }
    }

    /// Typed `null_fn` ∪ a planted function-PBC (Call dests are no
    /// longer forced `SomePtr`).
    #[test]
    fn typed_null_fn_phi_fn_call_is_someptr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::annotator::model::SomePBC;
        use crate::flowspace::argument::Signature;
        use std::cell::RefCell;

        let spelling = builtin_code_fn_spelling();
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("typed_null_fn_phi_fn_call");
        let pred_null = graph.create_block();
        let pred_call = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let null_var = graph.push_null_fn_ptr_with_spelling(pred_null, Some(spelling));
        let call_var = graph.alloc_value_var();
        *call_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::PBC(SomePBC::new(
            vec![DescEntry::function(Rc::new(RefCell::new(
                FunctionDesc::new(
                    bk.clone(),
                    None,
                    "builtin_code_get",
                    Signature::new(vec![], None, None),
                    None,
                    None,
                ),
            )))],
            false,
        ))));
        branch_start_to_preds(&mut graph, pred_null, pred_call);
        graph.set_goto(pred_null, join, vec![null_var.clone()]);
        graph.set_goto(pred_call, join, vec![call_var.clone()]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, Some(&bk)).expect("typed null_fn ∪ function PBC");
        let phi_sv = read_binding_some(&phi).expect("phi annotated");
        match phi_sv.as_ref() {
            SomeValue::PBC(pbc) => assert!(pbc.can_be_none, "s_None ∪ PBC noneifies"),
            other => panic!("phi is noneified SomePBC, got {other:?}"),
        }
    }

    /// Typed `null_fn` ∪ `ConstInt(-1)` stays `UnionError`
    /// (`SomeInteger.noneify`).
    #[test]
    fn typed_null_fn_phi_constint_neg1_is_union_error() {
        use crate::annotator::bookkeeper::Bookkeeper;
        let spelling = builtin_code_fn_spelling();
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("typed_null_fn_phi_constint");
        let pred_null = graph.create_block();
        let pred_int = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let null_var = graph.push_null_fn_ptr_with_spelling(pred_null, Some(spelling));
        let int_var = graph
            .push_op_var(pred_int, OpKind::ConstInt(-1), true)
            .unwrap();
        branch_start_to_preds(&mut graph, pred_null, pred_int);
        graph.set_goto(pred_null, join, vec![null_var]);
        graph.set_goto(pred_int, join, vec![int_var]);
        graph.set_return(join, Some(phi));
        let err = annotate_inner(&graph, Some(&bk)).expect_err("typed null_fn ∪ ConstInt(-1)");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    /// `Result<(), PyError>` with the exception carrier is `Void` on the
    /// `stamp_fn_ptr` lltype (`fn_ptr_result_lltype`). Spelled `null_fn`
    /// is `s_None` and noneifies a function-PBC.
    #[test]
    fn typed_null_fn_phi_startup_fn_fieldread_is_void_result() {
        use crate::annotator::bookkeeper::{Bookkeeper, fn_ptr_somevalue_for_spelling_in};
        use crate::annotator::description::{DescEntry, FunctionDesc};
        use crate::annotator::model::SomePBC;
        use crate::flowspace::argument::Signature;
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        use std::cell::RefCell;

        let spelling = startup_fn_spelling();
        let bk = Rc::new(Bookkeeper::new());
        bk.set_exception_carrier("error::PyErrorObject");
        bk.alias_exception_carrier_handle("error::PyError");
        let sv = fn_ptr_somevalue_for_spelling_in(spelling, Some(bk.as_ref()))
            .expect("fn spelling lltype");
        assert_eq!(
            fn_ptr_func_type(&sv).result,
            LowLevelType::Void,
            "carrier Result<(), E> is Void (`fn_ptr_result_lltype`)"
        );
        let mut graph = FunctionGraph::new("typed_null_fn_phi_startup");
        let pred_null = graph.create_block();
        let pred_field = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let null_var = graph.push_null_fn_ptr_with_spelling(pred_null, Some(spelling));
        let field_var = graph.alloc_value_var();
        *field_var.annotation.borrow_mut() = Some(Rc::new(SomeValue::PBC(SomePBC::new(
            vec![DescEntry::function(Rc::new(RefCell::new(
                FunctionDesc::new(
                    bk.clone(),
                    None,
                    "startup",
                    Signature::new(vec![], None, None),
                    None,
                    None,
                ),
            )))],
            false,
        ))));
        branch_start_to_preds(&mut graph, pred_null, pred_field);
        graph.set_goto(pred_null, join, vec![null_var.clone()]);
        graph.set_goto(pred_field, join, vec![field_var.clone()]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, Some(&bk)).expect("typed null_fn ∪ function PBC");
        let phi_sv = read_binding_some(&phi).expect("phi annotated");
        let null_sv = read_binding_some(&null_var).expect("null_fn annotated");
        assert!(
            matches!(null_sv.as_ref(), SomeValue::None_(_)),
            "spelled null_fn is s_None, got {:?}",
            null_sv
        );
        match phi_sv.as_ref() {
            SomeValue::PBC(pbc) => assert!(pbc.can_be_none, "s_None ∪ PBC noneifies"),
            other => panic!("phi is noneified SomePBC, got {other:?}"),
        }
    }

    #[test]
    fn back_edge_chain_longer_than_sweep_cap_reaches_fixpoint() {
        // `complete_pending_blocks` drains until the pending set is
        // empty. Storage order walks startblock then later-created
        // blocks, so a 25-hop chain against that order needs more than
        // the old 20-sweep cap for the back edge to annotate the first
        // block.
        let mut graph = FunctionGraph::new("long_back_edge");
        let (header, header_args) = graph.create_block_with_arg_vars(1);
        let header_phi = header_args[0].clone();
        let mut chain: Vec<(crate::model::BlockId, crate::flowspace::model::Variable)> = Vec::new();
        for _ in 0..25 {
            let (id, args) = graph.create_block_with_arg_vars(1);
            chain.push((id, args[0].clone()));
        }
        let seed = graph
            .push_op_var(graph.startblock, OpKind::ConstInt(42), true)
            .unwrap();
        graph.set_goto(graph.startblock, chain[24].0, vec![seed]);
        for i in (1..25).rev() {
            graph.set_goto(chain[i].0, chain[i - 1].0, vec![chain[i].1.clone()]);
        }
        graph.set_goto(chain[0].0, header, vec![chain[0].1.clone()]);
        graph.set_return(header, Some(header_phi.clone()));

        annotate(&graph);
        assert_eq!(
            read_binding(&header_phi),
            ValueType::Int,
            "back-edge into the first chain block must reach fixpoint"
        );
    }

    #[test]
    fn unscheduled_block_receives_no_binding() {
        let mut graph = FunctionGraph::new("orphan_block");
        let entry = graph.startblock;
        let v_var = graph.push_op_var(entry, OpKind::ConstInt(1), true).unwrap();
        graph.set_return(entry, Some(v_var.clone()));

        let orphan = graph.create_block();
        let orphan_var = graph
            .push_op_var(orphan, OpKind::ConstInt(99), true)
            .unwrap();

        annotate(&graph);
        assert_eq!(read_binding(&v_var), ValueType::Int);
        assert_eq!(
            read_binding(&orphan_var),
            ValueType::Unknown,
            "a block never scheduled from the startblock stays unannotated"
        );
        assert!(
            orphan_var.annotation.borrow().is_none(),
            "an unreached slot stays empty (bottom)"
        );
    }

    #[test]
    fn int_float_phi_is_union_error() {
        // Direct slot: Int then Float. Empty is bottom; `union_type` of
        // two bound concretes is the `_` arm, and `merge_flat` reports
        // `binaryop.py` `pairtype(SomeObject, SomeObject).union` as
        // `UnionError`.
        let mut scratch = FunctionGraph::new("scratch");
        let slot = scratch.alloc_value_var();
        assert!(
            slot.annotation.borrow().is_none(),
            "unreached slot is bottom"
        );
        assert!(merge_flat(&slot, ValueType::Int, None).unwrap());
        let err = merge_flat(&slot, ValueType::Float, None).expect_err("Int ∪ Float is UnionError");
        assert!(
            err.to_string().contains("UnionError"),
            "merge_flat error: {err}"
        );
        assert_eq!(read_binding(&slot), ValueType::Int);

        let bound = scratch.alloc_value_var();
        assert!(merge_flat(&bound, ValueType::Int, None).unwrap());
        assert!(
            !merge_flat(&bound, ValueType::Unknown, None).unwrap(),
            "incoming Unknown (unbound source) into a bound slot is a no-op"
        );
        assert_eq!(read_binding(&bound), ValueType::Int);

        // Worklist: diamond Int/Float into one phi. `complete_pending_blocks`
        // drains until `merge_flat` raises UnionError.
        let mut graph = FunctionGraph::new("int_float_phi");
        let pred_int = graph.create_block();
        let pred_float = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let int_var = graph
            .push_op_var(pred_int, OpKind::ConstInt(1), true)
            .unwrap();
        let float_var = graph
            .push_op_var(pred_float, OpKind::ConstFloat(1.0f64.to_bits()), true)
            .unwrap();
        branch_start_to_preds(&mut graph, pred_int, pred_float);
        graph.set_goto(pred_int, join, vec![int_var]);
        graph.set_goto(pred_float, join, vec![float_var]);
        graph.set_return(join, Some(phi));

        let err = annotate_inner(&graph, None).expect_err("Int ∪ Float phi is UnionError");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    #[test]
    fn unsigned_and_str_same_shell_union_ok_signedness_mix_is_union_error() {
        // `binaryop.py` `pairtype(SomeInteger, SomeInteger).union` of two
        // `unsigned=True` integers succeeds. `read_binding` must report
        // `Unsigned` so a second incoming is not a false `Int ∪ Unsigned`.
        let mut scratch = FunctionGraph::new("scratch_unsigned_str");
        let unsigned_slot = scratch.alloc_value_var();
        assert!(merge_flat(&unsigned_slot, ValueType::Unsigned, None).unwrap());
        assert!(
            !merge_flat(&unsigned_slot, ValueType::Unsigned, None).unwrap(),
            "Unsigned ∪ Unsigned is identity"
        );
        assert_eq!(read_binding(&unsigned_slot), ValueType::Unsigned);

        // `binaryop.py` `pairtype(SomeString, SomeString).union` succeeds.
        let str_slot = scratch.alloc_value_var();
        assert!(merge_flat(&str_slot, ValueType::Str, None).unwrap());
        assert!(
            !merge_flat(&str_slot, ValueType::Str, None).unwrap(),
            "Str ∪ Str is identity"
        );
        assert_eq!(read_binding(&str_slot), ValueType::Str);

        // Signed `SomeInteger` (`nonneg=False`) ∪ unsigned is
        // `binaryop.py` UnionError (`pairtype(SomeInteger, SomeInteger).union`).
        let mix = scratch.alloc_value_var();
        assert!(merge_flat(&mix, ValueType::Int, None).unwrap());
        let err =
            merge_flat(&mix, ValueType::Unsigned, None).expect_err("Int ∪ Unsigned is UnionError");
        assert!(
            err.to_string().contains("UnionError"),
            "merge_flat error: {err}"
        );
        assert_eq!(read_binding(&mix), ValueType::Int);
    }

    #[test]
    fn const_int_nonneg_phi_unsigned_is_unsigned() {
        // `bookkeeper.py immutablevalue(int)` → `SomeInteger(nonneg = x >= 0)`.
        // `binaryop.py` `pairtype(SomeInteger, SomeInteger).union` of
        // nonneg signed ∪ unsigned wins `knowntype=r_uint`.
        let mut graph = FunctionGraph::new("const_int_phi_unsigned");
        let pred_const = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let const_var = graph
            .push_op_var(pred_const, OpKind::ConstInt(2), true)
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_const, pred_unsigned);
        graph.set_goto(pred_const, join, vec![const_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("ConstInt(2) ∪ Unsigned");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn arraylen_phi_unsigned_is_unsigned() {
        // `unaryop.py` `SomeObject.len` → `SomeInteger(nonneg=True)`.
        let mut graph = FunctionGraph::new("arraylen_phi_unsigned");
        let pred_len = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let base = graph
            .push_op_var(
                pred_len,
                OpKind::Input {
                    name: "arr".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let len_var = graph
            .push_op_var(
                pred_len,
                OpKind::ArrayLen {
                    base,
                    array_type_id: None,
                    array: None,
                    nolength: false,
                    gckind: crate::model::ArrayGcKind::Gc,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_len, pred_unsigned);
        graph.set_goto(pred_len, join, vec![len_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("ArrayLen ∪ Unsigned");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn same_as_nonneg_int_phi_unsigned_is_unsigned() {
        // `unaryop.py` `same_as` keeps the operand; `bind_array_view_len_in_block`
        // plants `same_as` with `result_ty: Int`.
        let mut graph = FunctionGraph::new("same_as_phi_unsigned");
        let pred_len = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let const_var = graph
            .push_op_var(pred_len, OpKind::ConstInt(2), true)
            .unwrap();
        let same_var = graph
            .push_op_var(
                pred_len,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: const_var,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_len, pred_unsigned);
        graph.set_goto(pred_len, join, vec![same_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("same_as ConstInt(2) ∪ Unsigned");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn string_byte_getitem_phi_unsigned_is_unsigned() {
        // Spine A `strgetitem` is Call `__string_byte_getitem`
        // (`unaryop.py` `SomeChar.ord` → `SomeInteger(nonneg=True)`).
        let mut graph = FunctionGraph::new("strgetitem_phi_unsigned");
        let pred_get = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let get_var = graph
            .push_op_var(
                pred_get,
                OpKind::Call {
                    target: CallTarget::function_path(["__string_byte_getitem"]),
                    args: vec![],
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_get, pred_unsigned);
        graph.set_goto(pred_get, join, vec![get_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("__string_byte_getitem ∪ Unsigned");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn const_int_negative_phi_const_uint_is_union_error() {
        // `binaryop.py` `pairtype(SomeInteger, SomeInteger).union`:
        // signed `nonneg=False` ∪ unsigned is UnionError.
        let mut graph = FunctionGraph::new("const_int_neg_phi_uint");
        let pred_signed = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let signed_var = graph
            .push_op_var(pred_signed, OpKind::ConstInt(-1), true)
            .unwrap();
        let unsigned_var = graph
            .push_op_var(pred_unsigned, OpKind::ConstUInt(0), true)
            .unwrap();
        branch_start_to_preds(&mut graph, pred_signed, pred_unsigned);
        graph.set_goto(pred_signed, join, vec![signed_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi));
        let err = annotate_inner(&graph, None).expect_err("ConstInt(-1) ∪ ConstUInt(0)");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    #[test]
    fn link_const_int_zero_into_unsigned_slot_ok() {
        // `bookkeeper.py immutablevalue(int)` of `0` is nonneg; union
        // with Unsigned wins unsigned (`pairtype(SomeInteger, SomeInteger).union`).
        use crate::flowspace::model::Constant;
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("link_const_int_zero");
        let pred_unsigned = graph.create_block();
        let pred_const = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_unsigned, pred_const);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_goto_mixed(
            pred_const,
            join,
            vec![LinkArg::Const(Constant::new(ConstValue::Int(0)))],
        );
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, Some(&bk)).expect("link ConstValue::Int(0) ∪ Unsigned");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn link_integer_constants_go_through_immutablevalue() {
        // `annrpython.py annotation`: a link Constant is
        // `bookkeeper.immutablevalue(value)`. A machine-range long is
        // `SomeInteger(nonneg = x >= 0)` holding `int(x)`; a larger one
        // raises "seeing a prebuilt long".
        use crate::flowspace::model::Constant;
        let link_const = |value: ConstValue| {
            let mut graph = FunctionGraph::new("link_numeric_const");
            let (join, phi_args) = graph.create_block_with_arg_vars(1);
            let phi = phi_args[0].clone();
            graph.set_goto_mixed(
                graph.startblock,
                join,
                vec![LinkArg::Const(Constant::new(value))],
            );
            graph.set_return(join, Some(phi.clone()));
            (annotate_inner(&graph, None), phi)
        };
        use malachite_bigint::BigInt;
        let (res, phi) = link_const(ConstValue::Long(BigInt::from(5)));
        res.expect("Long(5) is a machine int");
        match read_binding_some(&phi).as_deref() {
            Some(s @ SomeValue::Integer(i)) => {
                assert!(i.nonneg && !i.unsigned, "Long(5) is a nonneg int: {i:?}");
                assert_eq!(s.const_(), Some(&ConstValue::Int(5)));
            }
            other => panic!("Long(5) is SomeInteger, got {other:?}"),
        }
        let (res, phi) = link_const(ConstValue::Int128(-2));
        res.expect("i128 constant");
        match read_binding_some(&phi).as_deref() {
            Some(s @ SomeValue::Integer(i)) => {
                assert!(!i.nonneg, "Int128(-2) is signed: {i:?}");
                assert_eq!(s.const_(), Some(&ConstValue::Int128(-2)));
            }
            other => panic!("Int128 is SomeInteger, got {other:?}"),
        }
        let (res, _) = link_const(ConstValue::Long(BigInt::from(u64::MAX)));
        let err = res.expect_err("a long past maxint is rejected");
        assert!(
            err.to_string().contains("seeing a prebuilt long"),
            "error: {err}"
        );
    }

    #[test]
    fn const_str_phi_with_str_call_is_somestring() {
        // `rstr.py` `StringRepr.convert_const`: `ConstStr` is `Ptr(STR)`.
        // `infer_op_type(Call { result_ty: Str })` copies `Str`.
        // `binaryop.py` `pairtype(SomeString, SomeString).union`.
        let mut graph = FunctionGraph::new("const_str_phi");
        let pred_const = graph.create_block();
        let pred_call = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let const_var = graph
            .push_op_var(pred_const, OpKind::ConstStr(b"object".to_vec()), true)
            .unwrap();
        let call_var = graph
            .push_op_var(
                pred_call,
                OpKind::Call {
                    target: CallTarget::function_path(["w_type_get_name"]),
                    args: vec![],
                    result_ty: ValueType::Str,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_const, pred_call);
        graph.set_goto(pred_const, join, vec![const_var]);
        graph.set_goto(pred_call, join, vec![call_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("ConstStr ∪ Call Str");
        assert!(
            matches!(
                read_binding_some(&phi).as_deref(),
                Some(SomeValue::String(_))
            ),
            "phi is SomeString, got {:?}",
            read_binding_some(&phi)
        );
        assert_eq!(read_binding(&phi), ValueType::Str);
    }

    #[test]
    fn str_const_call_ref_none_joins_str_slot() {
        // Frontend `DecodedConst::Str` is `Call(["__str_const", text],
        // result_ty: Ref(None))` (`is_str_const_define`). Upstream that
        // value is a bare Constant; `bookkeeper.py immutablevalue`
        // `issubclass(tp, str)` → `SomeString`.
        let mut graph = FunctionGraph::new("str_const_call_phi");
        let pred_const = graph.create_block();
        let pred_str = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let const_var = graph
            .push_op_var(
                pred_const,
                OpKind::Call {
                    target: CallTarget::function_path(["__str_const", "eq"]),
                    args: vec![],
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let str_var = graph
            .push_op_var(
                pred_str,
                OpKind::Input {
                    name: "op".into(),
                    ty: ValueType::Str,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_const, pred_str);
        graph.set_goto(pred_const, join, vec![const_var]);
        graph.set_goto(pred_str, join, vec![str_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("__str_const Ref(None) ∪ Str");
        assert!(
            matches!(
                read_binding_some(&phi).as_deref(),
                Some(SomeValue::String(_))
            ),
            "phi is SomeString, got {:?}",
            read_binding_some(&phi)
        );
        assert_eq!(read_binding(&phi), ValueType::Str);
    }

    #[test]
    fn bytestr_link_const_joins_str_slot() {
        // `bookkeeper.py immutablevalue` `issubclass(tp, str)` →
        // `SomeString` / `SomeChar`.
        use crate::flowspace::model::Constant;
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("bytestr_link");
        let pred_str = graph.create_block();
        let pred_const = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let str_var = graph
            .push_op_var(
                pred_str,
                OpKind::Input {
                    name: "op".into(),
                    ty: ValueType::Str,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_str, pred_const);
        graph.set_goto(pred_str, join, vec![str_var]);
        graph.set_goto_mixed(
            pred_const,
            join,
            vec![LinkArg::Const(Constant::new(ConstValue::byte_str("eq")))],
        );
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, Some(&bk)).expect("ByteStr ∪ Str");
        assert!(
            matches!(
                read_binding_some(&phi).as_deref(),
                Some(SomeValue::String(_) | SomeValue::Char(_))
            ),
            "slot is SomeString/SomeChar, got {:?}",
            read_binding_some(&phi)
        );
        assert_eq!(read_binding(&phi), ValueType::Str);
    }

    #[test]
    fn str_family_ref_unions_with_str() {
        // `declared_ref_valuetype` rewrites str-family `Ref(Some(root))`
        // to `Str` (`is_str_family_class_root`; `rstr.py` one string type).
        let mut scratch = FunctionGraph::new("scratch_str_family_ref");
        let slot = scratch.alloc_value_var();
        assert!(merge_flat(&slot, ValueType::Str, None).unwrap());
        assert!(
            !merge_flat(&slot, ValueType::Ref(Some("string::String".into())), None).unwrap(),
            "str-family Ref ∪ Str is identity"
        );
        assert!(
            !merge_flat(&slot, ValueType::Ref(Some("path::PathBuf".into())), None).unwrap(),
            "PathBuf Ref ∪ Str is identity (`rpath.py` s_Str0 / `rstr.py` one string type)"
        );
        assert_eq!(read_binding(&slot), ValueType::Str);
        assert!(
            matches!(
                read_binding_some(&slot).as_deref(),
                Some(SomeValue::String(_))
            ),
            "slot stays SomeString, got {:?}",
            read_binding_some(&slot)
        );
    }

    #[test]
    fn object_ref_union_str_is_union_error() {
        // `binaryop.py` `pairtype(SomeObject, SomeObject).union`.
        let mut scratch = FunctionGraph::new("scratch_pyobject_str");
        let mix = scratch.alloc_value_var();
        assert!(merge_flat(&mix, ValueType::Str, None).unwrap());
        let err = merge_flat(
            &mix,
            ValueType::Ref(Some("pyobject::PyObject".into())),
            None,
        )
        .expect_err("PyObject Ref ∪ Str is UnionError");
        assert!(
            err.to_string().contains("UnionError"),
            "merge_flat error: {err}"
        );
        assert_eq!(read_binding(&mix), ValueType::Str);
    }

    #[test]
    fn str_family_malloc_phi_is_str() {
        // `rstr.py` `mallocstr` → `malloc(STR, n)` → `Ptr(STR)` /
        // `SomeString`. `try_alloc_bytes_block` Managed GC New ∪ immortal
        // STR RawMalloc.
        let mut graph = FunctionGraph::new("try_alloc_bytes_block_shape");
        let pred_gc = graph.create_block();
        let pred_immortal = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let gc_var = graph
            .push_op_var(
                pred_gc,
                OpKind::New {
                    owner: "unicodeobject::Utf8Str".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        let immortal_var = graph
            .push_op_var(
                pred_immortal,
                OpKind::raw_malloc_with_flags(
                    "unicodeobject::Utf8Str",
                    None,
                    false,
                    true,
                    false,
                    vec![],
                    None,
                ),
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_gc, pred_immortal);
        graph.set_goto(pred_gc, join, vec![gc_var]);
        graph.set_goto(pred_immortal, join, vec![immortal_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("STR New ∪ STR RawMalloc");
        assert_eq!(read_binding(&phi), ValueType::Str);
        assert!(
            matches!(
                read_binding_some(&phi).as_deref(),
                Some(SomeValue::String(_))
            ),
            "phi is SomeString, got {:?}",
            read_binding_some(&phi)
        );
    }

    #[test]
    fn object_new_phi_str_is_union_error() {
        // A real `PyObject` New ∪ Str is still UnionError
        // (`binaryop.py` `pairtype(SomeObject, SomeObject).union`).
        let mut graph = FunctionGraph::new("pyobject_new_phi_str");
        let pred_obj = graph.create_block();
        let pred_str = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let obj_var = graph
            .push_op_var(
                pred_obj,
                OpKind::New {
                    owner: "pyobject::PyObject".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        let str_var = graph
            .push_op_var(pred_str, OpKind::ConstStr(b"x".to_vec()), true)
            .unwrap();
        branch_start_to_preds(&mut graph, pred_obj, pred_str);
        graph.set_goto(pred_obj, join, vec![obj_var]);
        graph.set_goto(pred_str, join, vec![str_var]);
        graph.set_return(join, Some(phi));
        let err = annotate_inner(&graph, None).expect_err("PyObject New ∪ Str is UnionError");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    #[test]
    fn fatlen_fieldread_phi_unsigned_is_unsigned() {
        // `unaryop.py` `SomeObject.len` / `SomeString.len` →
        // `SomeInteger(nonneg=True)`. Slice `FatLen` is that count
        // (`rlist.py` `ll_length`).
        let mut graph = FunctionGraph::new("fatlen_phi_unsigned");
        let pred_len = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let base = graph
            .push_op_var(
                pred_len,
                OpKind::Input {
                    name: "window".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let len_var = graph
            .push_op_var(
                pred_len,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new("as_bytes", None)
                        .with_vec_part(VecFieldPart::FatLen),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_len, pred_unsigned);
        graph.set_goto(pred_len, join, vec![len_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("FieldRead FatLen ∪ Unsigned");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn size_fieldread_phi_unsigned_is_union_error() {
        // A signed field that is not a length stays `nonneg=False`
        // (`binaryop.py` `pairtype(SomeInteger, SomeInteger).union`).
        let mut graph = FunctionGraph::new("size_phi_unsigned");
        let pred_size = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let base = graph
            .push_op_var(
                pred_size,
                OpKind::Input {
                    name: "sub".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let size_var = graph
            .push_op_var(
                pred_size,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new("size", None),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_size, pred_unsigned);
        graph.set_goto(pred_size, join, vec![size_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi));
        let err = annotate_inner(&graph, None).expect_err("FieldRead size ∪ Unsigned");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    #[test]
    fn fatmeta_fieldread_is_signed_not_nonneg() {
        // `FatMeta` is the `&dyn Trait` metadata word (`rtuple.py`
        // `TupleRepr.rtype_getitem` of `two_word_fat_struct`), not
        // `unaryop.py` `SomeObject.len`. Flat `Int` is
        // `SomeInteger()` (`nonneg=False`).
        let mut graph = FunctionGraph::new("fatmeta_signed");
        let entry = graph.startblock;
        let base = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "slot".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let meta_var = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new("slot", None).with_vec_part(VecFieldPart::FatMeta),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(meta_var.clone()));
        annotate_inner(&graph, None).expect("FieldRead FatMeta");
        match read_binding_some(&meta_var).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(!i.nonneg, "FatMeta is not a length, got {i:?}");
                assert!(!i.unsigned, "FatMeta stays signed, got {i:?}");
            }
            other => panic!("FatMeta is signed SomeInteger, got {other:?}"),
        }
    }

    #[test]
    fn fatmeta_fieldread_phi_unsigned_is_union_error() {
        // `FatMeta` keeps the element's signed `SomeInteger`
        // (`rtuple.py` `TupleRepr.rtype_getitem`). Joining with
        // unsigned is `binaryop.py`
        // `pairtype(SomeInteger, SomeInteger).union`.
        let mut graph = FunctionGraph::new("fatmeta_phi_unsigned");
        let pred_meta = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let base = graph
            .push_op_var(
                pred_meta,
                OpKind::Input {
                    name: "slot".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let meta_var = graph
            .push_op_var(
                pred_meta,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new("slot", None).with_vec_part(VecFieldPart::FatMeta),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_meta, pred_unsigned);
        graph.set_goto(pred_meta, join, vec![meta_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi));
        let err = annotate_inner(&graph, None).expect_err("FieldRead FatMeta ∪ Unsigned");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    #[test]
    fn binop_add_const_and_len_phi_unsigned_is_unsigned() {
        // `binaryop.py` `add = _clone(union, [])` (`integer_union`).
        // `ConstInt(1)` is nonneg (`bookkeeper.py immutablevalue`);
        // FatLen is `SomeObject.len`. Their union stays nonneg.
        let mut graph = FunctionGraph::new("binop_add_phi_unsigned");
        let pred_add = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let base = graph
            .push_op_var(
                pred_add,
                OpKind::Input {
                    name: "window".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let len_var = graph
            .push_op_var(
                pred_add,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new("as_bytes", None)
                        .with_vec_part(VecFieldPart::FatLen),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let one = graph
            .push_op_var(pred_add, OpKind::ConstInt(1), true)
            .unwrap();
        let add_var = graph
            .push_op_var(
                pred_add,
                OpKind::BinOp {
                    op: "add".into(),
                    lhs: one,
                    rhs: len_var,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_add, pred_unsigned);
        graph.set_goto(pred_add, join, vec![add_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("BinOp add(ConstInt(1), FatLen) ∪ Unsigned");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn binop_sub_len_and_const_phi_unsigned_is_union_error() {
        // `binaryop.py` `sub` (`integer_sub`) returns
        // `SomeInteger(knowntype=restype)` with nonneg False.
        let mut graph = FunctionGraph::new("binop_sub_phi_unsigned");
        let pred_sub = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let base = graph
            .push_op_var(
                pred_sub,
                OpKind::Input {
                    name: "window".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let len_var = graph
            .push_op_var(
                pred_sub,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new("as_bytes", None)
                        .with_vec_part(VecFieldPart::FatLen),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        let one = graph
            .push_op_var(pred_sub, OpKind::ConstInt(1), true)
            .unwrap();
        let sub_var = graph
            .push_op_var(
                pred_sub,
                OpKind::BinOp {
                    op: "sub".into(),
                    lhs: len_var,
                    rhs: one,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_sub, pred_unsigned);
        graph.set_goto(pred_sub, join, vec![sub_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi));
        let err =
            annotate_inner(&graph, None).expect_err("BinOp sub(FatLen, ConstInt(1)) ∪ Unsigned");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    #[test]
    fn binop_add_two_equal_constants_is_not_constant() {
        // `binaryop.py` `_clone(union, [])`: add/mul/xor allocate a
        // fresh `SomeInteger` and never copy `const`.
        let bk = Rc::new(Bookkeeper::new());
        for op in ["add", "mul", "xor"] {
            let mut graph = FunctionGraph::new(format!("binop_{op}_two_const"));
            let entry = graph.startblock;
            let lhs = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
            let rhs = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
            let result = graph
                .push_op_var(
                    entry,
                    OpKind::BinOp {
                        op: op.into(),
                        lhs,
                        rhs,
                        result_ty: ValueType::Int,
                    },
                    true,
                )
                .unwrap();
            graph.set_return(entry, Some(result.clone()));
            annotate_inner(&graph, Some(&bk)).unwrap_or_else(|e| panic!("{op}(2, 2): {e}"));
            match read_binding_some(&result).as_deref() {
                Some(SomeValue::Integer(i)) => {
                    assert!(
                        !i.is_constant(),
                        "{op}(2, 2) must drop operand const, got {i:?}"
                    );
                    assert!(i.nonneg, "{op}(2, 2) is nonneg, got {i:?}");
                }
                other => panic!("{op}(2, 2) is SomeInteger, got {other:?}"),
            }
        }
    }

    #[test]
    fn binop_add_two_bools_is_integer() {
        // `pairtype(SomeInteger, SomeInteger)` add is `_clone(union)`;
        // `rarithmetic.py` `compute_restype(bool, bool)` is `int`.
        use crate::annotator::model::KnownType;
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("binop_add_two_bools");
        let entry = graph.startblock;
        let lhs = graph
            .push_op_var(entry, OpKind::ConstBool(true), true)
            .unwrap();
        let rhs = graph
            .push_op_var(entry, OpKind::ConstBool(true), true)
            .unwrap();
        let result = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "add".into(),
                    lhs,
                    rhs,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result.clone()));
        annotate_inner(&graph, Some(&bk)).expect("bool + bool");
        match read_binding_some(&result).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert_eq!(i.base.knowntype, KnownType::Int);
                assert!(i.nonneg, "bool+bool is nonneg, got {i:?}");
            }
            other => panic!("bool + bool is SomeInteger(Int), got {other:?}"),
        }
    }

    #[test]
    fn binop_and_two_bools_is_bool() {
        // `pairtype(SomeBool, SomeBool).and_` returns `SomeBool`.
        let bk = Rc::new(Bookkeeper::new());
        let mut graph = FunctionGraph::new("binop_and_two_bools");
        let entry = graph.startblock;
        let lhs = graph
            .push_op_var(entry, OpKind::ConstBool(true), true)
            .unwrap();
        let rhs = graph
            .push_op_var(entry, OpKind::ConstBool(true), true)
            .unwrap();
        let result = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "and".into(),
                    lhs,
                    rhs,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result.clone()));
        annotate_inner(&graph, Some(&bk)).expect("bool and bool");
        match read_binding_some(&result).as_deref() {
            Some(SomeValue::Bool(_)) => {}
            other => panic!("bool and bool is SomeBool, got {other:?}"),
        }
    }

    #[test]
    fn binop_xor_two_true_constants_is_false() {
        // `pairtype(SomeBool, SomeBool).xor` folds `const ^ const`.
        // `ConstBool` ops do not go through `immutablevalue`, so the
        // operands are seeded the way `bookkeeper.py immutablevalue`
        // stamps `const_box` on a bool constant.
        let bk = Rc::new(Bookkeeper::new());
        let s_true = bk
            .immutablevalue(&ConstValue::Bool(true))
            .expect("immutablevalue of true");
        let mut graph = FunctionGraph::new("binop_xor_two_true");
        let entry = graph.startblock;
        let lhs = graph.alloc_value_var();
        let rhs = graph.alloc_value_var();
        *lhs.annotation.borrow_mut() = Some(Rc::new(s_true.clone()));
        *rhs.annotation.borrow_mut() = Some(Rc::new(s_true));
        let result = graph
            .push_op_var(
                entry,
                OpKind::BinOp {
                    op: "xor".into(),
                    lhs,
                    rhs,
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(result.clone()));
        annotate_inner(&graph, Some(&bk)).expect("true ^ true");
        match read_binding_some(&result).as_deref() {
            Some(sv @ SomeValue::Bool(_)) => {
                assert!(sv.is_constant(), "true ^ true is constant, got {sv:?}");
                assert_eq!(sv.const_(), Some(&ConstValue::Bool(false)));
            }
            other => panic!("true ^ true is SomeBool const false, got {other:?}"),
        }
    }

    #[test]
    fn same_as_unsigned_of_integer_sub_phi_constint1_is_unsigned() {
        // `rarithmetic.py` `r_uint(x)` / `ForTypeEntry.compute_result_annotation`
        // → `SomeInteger(knowntype=r_uint)`. `parse_format` `rep as usize`
        // after `integer_sub` (`c - b'0'`) phis the else-arm `1`.
        let mut graph = FunctionGraph::new("same_as_uint_of_sub");
        let pred_cast = graph.create_block();
        let pred_one = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let c = graph
            .push_op_var(pred_cast, OpKind::ConstInt(i64::from(b'5')), true)
            .unwrap();
        let zero = graph
            .push_op_var(pred_cast, OpKind::ConstInt(i64::from(b'0')), true)
            .unwrap();
        let sub_var = graph
            .push_op_var(
                pred_cast,
                OpKind::BinOp {
                    op: "sub".into(),
                    lhs: c,
                    rhs: zero,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let same_var = graph
            .push_op_var(
                pred_cast,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: sub_var,
                    result_ty: ValueType::Unsigned,
                },
                true,
            )
            .unwrap();
        let one = graph
            .push_op_var(pred_one, OpKind::ConstInt(1), true)
            .unwrap();
        branch_start_to_preds(&mut graph, pred_cast, pred_one);
        graph.set_goto(pred_cast, join, vec![same_var]);
        graph.set_goto(pred_one, join, vec![one]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("same_as Unsigned of integer_sub ∪ ConstInt(1)");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.unsigned, "unsigned won, got {i:?}");
            }
            other => panic!("phi is SomeInteger unsigned, got {other:?}"),
        }
        assert_eq!(read_binding(&phi), ValueType::Unsigned);
    }

    #[test]
    fn same_as_int_of_signed_nonneg_keeps_nonneg() {
        // Same signedness copies (`unaryop.py` identity);
        // `bind_array_view_len_in_block` plants `same_as` with
        // `result_ty: Int`.
        let mut graph = FunctionGraph::new("same_as_int_keeps_nonneg");
        let entry = graph.startblock;
        let const_var = graph.push_op_var(entry, OpKind::ConstInt(2), true).unwrap();
        let same_var = graph
            .push_op_var(
                entry,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: const_var,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(same_var.clone()));
        annotate_inner(&graph, None).expect("same_as Int of signed nonneg");
        match read_binding_some(&same_var).as_deref() {
            Some(SomeValue::Integer(i)) => {
                assert!(i.nonneg, "nonneg preserved, got {i:?}");
                assert!(!i.unsigned, "signedness unchanged, got {i:?}");
            }
            other => panic!("same_as is signed nonneg SomeInteger, got {other:?}"),
        }
        assert_eq!(read_binding(&same_var), ValueType::Int);
    }

    #[test]
    fn same_as_int_of_unsigned_phi_unsigned_is_union_error() {
        // `builtin.py` `rarith_intmask` → `SomeInteger()` (signed,
        // nonneg False). `binaryop.py` `pairtype(SomeInteger,
        // SomeInteger).union` rejects signed nonneg=False ∪ unsigned.
        let mut graph = FunctionGraph::new("same_as_int_of_uint");
        let pred_cast = graph.create_block();
        let pred_unsigned = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let unsigned_src = graph
            .push_op_var(
                pred_cast,
                OpKind::Input {
                    name: "u".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let same_var = graph
            .push_op_var(
                pred_cast,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: unsigned_src,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let unsigned_var = graph
            .push_op_var(
                pred_unsigned,
                OpKind::Input {
                    name: "n".into(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_cast, pred_unsigned);
        graph.set_goto(pred_cast, join, vec![same_var]);
        graph.set_goto(pred_unsigned, join, vec![unsigned_var]);
        graph.set_return(join, Some(phi));
        let err = annotate_inner(&graph, None).expect_err("same_as Int of Unsigned ∪ Unsigned");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    fn stamp_ccharp(var: &Variable) {
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
        var.set_concretetype(Some((*CCHARP).clone()));
    }

    fn unsigned_ccharp_fieldread(
        graph: &mut FunctionGraph,
        block: crate::model::BlockId,
        field: &str,
    ) -> Variable {
        let base = graph
            .push_op_var(
                block,
                OpKind::Input {
                    name: "obj".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let ptr = graph
            .push_op_var(
                block,
                OpKind::FieldRead {
                    base,
                    field: FieldDescriptor::new(field, None),
                    ty: ValueType::Unsigned,
                    pure: false,
                },
                true,
            )
            .unwrap();
        stamp_ccharp(&ptr);
        ptr
    }

    #[test]
    fn raw_malloc_phi_u8_fieldread_is_someptr() {
        // `ann_malloc` / `raw_alloc_ptr_somevalue` → `SomePtr(CCHARP)`.
        // `tuple_field_value_type("*mut u8")` stamps the same `CCHARP`.
        // `llannotation.py` `pairtype(SomePtr, SomePtr).union`.
        let mut graph = FunctionGraph::new("raw_malloc_phi_u8");
        let pred_malloc = graph.create_block();
        let pred_field = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let malloc_var = graph
            .push_op_var(
                pred_malloc,
                OpKind::raw_malloc_with_flags("alloc::raw", None, false, true, false, vec![], None),
                true,
            )
            .unwrap();
        let field_var = unsigned_ccharp_fieldread(&mut graph, pred_field, "cpy_ref");
        branch_start_to_preds(&mut graph, pred_malloc, pred_field);
        graph.set_goto(pred_malloc, join, vec![malloc_var]);
        graph.set_goto(pred_field, join, vec![field_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("RawMalloc ∪ *mut u8 FieldRead");
        assert!(
            matches!(read_binding_some(&phi).as_deref(), Some(SomeValue::Ptr(_))),
            "phi is SomePtr, got {:?}",
            read_binding_some(&phi)
        );
    }

    #[test]
    fn ccharp_nullptr_phi_u8_fieldread_is_someptr() {
        // `ann_cast_int_to_ptr` → `SomePtr(CCHARP)` (`emit_ccharp_nullptr`
        // Call `lltype.cast_int_to_ptr`).
        use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
        let mut graph = FunctionGraph::new("ccharp_nullptr_phi_u8");
        let pred_null = graph.create_block();
        let pred_field = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let null_var = graph
            .push_op_var(
                pred_null,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "rpython",
                        "rtyper",
                        "lltypesystem",
                        "lltype",
                        "cast_int_to_ptr",
                    ]),
                    args: vec![
                        LinkArg::from(ConstValue::LowLevelType(Box::new((*CCHARP).clone()))),
                        LinkArg::from(ConstValue::Int(0)),
                    ],
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let field_var = unsigned_ccharp_fieldread(&mut graph, pred_field, "cpy_ref");
        branch_start_to_preds(&mut graph, pred_null, pred_field);
        graph.set_goto(pred_null, join, vec![null_var]);
        graph.set_goto(pred_field, join, vec![field_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("cast_int_to_ptr ∪ *mut u8 FieldRead");
        assert!(
            matches!(read_binding_some(&phi).as_deref(), Some(SomeValue::Ptr(_))),
            "phi is SomePtr, got {:?}",
            read_binding_some(&phi)
        );
    }

    #[test]
    fn voidp_cast_phi_stamped_call_is_someptr() {
        // `ann_cast_int_to_ptr(VOIDP, int)` ∪ an extern `*mut c_void`
        // return stamped VOIDP (`stamp_raw_c_void_ptr`).
        use crate::translator::rtyper::lltypesystem::rffi::VOIDP;
        let mut graph = FunctionGraph::new("voidp_cast_phi_call");
        let pred_cast = graph.create_block();
        let pred_call = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let cast_var = graph
            .push_op_var(
                pred_cast,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "rpython",
                        "rtyper",
                        "lltypesystem",
                        "lltype",
                        "cast_int_to_ptr",
                    ]),
                    args: vec![
                        LinkArg::from(ConstValue::LowLevelType(Box::new((*VOIDP).clone()))),
                        LinkArg::from(ConstValue::Int(0)),
                    ],
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let call_var = graph
            .push_op_var(
                pred_call,
                OpKind::Call {
                    target: CallTarget::function_path(["fdopen"]),
                    args: vec![],
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        call_var.set_concretetype(Some((*VOIDP).clone()));
        branch_start_to_preds(&mut graph, pred_cast, pred_call);
        graph.set_goto(pred_cast, join, vec![cast_var]);
        graph.set_goto(pred_call, join, vec![call_var]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("cast_int_to_ptr(VOIDP) ∪ VOIDP Call");
        assert!(
            matches!(read_binding_some(&phi).as_deref(), Some(SomeValue::Ptr(_))),
            "phi is SomePtr, got {:?}",
            read_binding_some(&phi)
        );
    }

    #[test]
    fn constint_neg1_phi_u8_fieldread_is_union_error() {
        // `SomeInteger` ∪ `SomePtr` (`pairtype(SomeObject, SomeObject).union`).
        let mut graph = FunctionGraph::new("constint_neg1_phi_u8");
        let pred_int = graph.create_block();
        let pred_field = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let int_var = graph
            .push_op_var(pred_int, OpKind::ConstInt(-1), true)
            .unwrap();
        let field_var = unsigned_ccharp_fieldread(&mut graph, pred_field, "cpy_ref");
        branch_start_to_preds(&mut graph, pred_int, pred_field);
        graph.set_goto(pred_int, join, vec![int_var]);
        graph.set_goto(pred_field, join, vec![field_var]);
        graph.set_return(join, Some(phi));
        let err = annotate_inner(&graph, None).expect_err("ConstInt(-1) ∪ *mut u8 FieldRead");
        assert!(
            err.to_string().contains("UnionError"),
            "annotate_inner error: {err}"
        );
    }

    #[test]
    fn raw_malloc_typed_gcarray_is_someptr_of_ptr_type() {
        // `ann_malloc` → `SomePtr(Ptr(s_T.const))`. A phi of two mallocs
        // of the same TYPE is `pairtype(SomePtr, SomePtr).union`.
        use crate::translator::rtyper::lltypesystem::lltype::{Array, LowLevelType, Ptr};
        let array_ll = LowLevelType::Array(Box::new(Array::gc(LowLevelType::Signed)));
        let expected = Ptr::from_container_type(array_ll.clone()).expect("GcArray ptr");
        let mut graph = FunctionGraph::new("raw_malloc_typed_gcarray");
        let entry = graph.startblock;
        let malloc_var = graph
            .push_op_var(
                entry,
                OpKind::raw_malloc_with_flags(
                    "alloc::raw",
                    Some(array_ll.clone()),
                    false,
                    true,
                    false,
                    vec![],
                    None,
                ),
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(malloc_var.clone()));
        annotate_inner(&graph, None).expect("typed RawMalloc");
        match read_binding_some(&malloc_var).as_deref() {
            Some(SomeValue::Ptr(p)) => {
                assert_eq!(p.ll_ptrtype, expected, "ll_ptrtype is Ptr(GcArray)");
            }
            other => panic!("typed RawMalloc is SomePtr, got {other:?}"),
        }

        let mut graph = FunctionGraph::new("raw_malloc_typed_phi");
        let pred_a = graph.create_block();
        let pred_b = graph.create_block();
        let (join, phi_args) = graph.create_block_with_arg_vars(1);
        let phi = phi_args[0].clone();
        let a = graph
            .push_op_var(
                pred_a,
                OpKind::raw_malloc_with_flags(
                    "alloc::raw",
                    Some(array_ll.clone()),
                    false,
                    true,
                    false,
                    vec![],
                    None,
                ),
                true,
            )
            .unwrap();
        let b = graph
            .push_op_var(
                pred_b,
                OpKind::raw_malloc_with_flags(
                    "alloc::raw",
                    Some(array_ll),
                    false,
                    true,
                    false,
                    vec![],
                    None,
                ),
                true,
            )
            .unwrap();
        branch_start_to_preds(&mut graph, pred_a, pred_b);
        graph.set_goto(pred_a, join, vec![a]);
        graph.set_goto(pred_b, join, vec![b]);
        graph.set_return(join, Some(phi.clone()));
        annotate_inner(&graph, None).expect("phi of two typed RawMalloc");
        match read_binding_some(&phi).as_deref() {
            Some(SomeValue::Ptr(p)) => {
                assert_eq!(p.ll_ptrtype, expected, "phi ll_ptrtype is Ptr(GcArray)");
            }
            other => panic!("phi is SomePtr, got {other:?}"),
        }
    }
}
