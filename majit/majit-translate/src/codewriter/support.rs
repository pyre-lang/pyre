//! Codewriter helpers shared by `call.py`, `jtransform.py`, etc.
//!
//! Translated from `rpython/jit/codewriter/support.py`. The pieces that
//! pyre actually consumes live here as line-by-line ports; the bulk of
//! `support.py` (`LLtypeHelpers`, `OOtypeHelpers`, RPython annotator
//! glue, `get_send_oopspec`) is RPython-internal and has no Rust
//! counterpart.  `parse_oopspec` / `normalize_opargs` are ported as
//! pure helper functions ([`parse_oopspec`] / [`normalize_opargs`])
//! and consumed by [`decode_builtin_call`] when argnames are
//! registered via `CallControl::mark_oopspec_argnames`.
//!
//! [`INLINE_CALLS_TO`] mirrors `support.py inline_calls_to`
//! verbatim — the four entries upstream's `find_all_graphs` BFS seeds
//! so the inliner can always reach `int_abs` / `int_floordiv` /
//! `int_mod` / `ll_math.ll_math_sqrt`.  The host graphs are
//! `_ll_1_int_abs` / `_ll_2_int_floordiv` / `_ll_2_int_mod` /
//! `_ll_1_ll_math_ll_math_sqrt` (`ll_math.py ll_math_sqrt`, the
//! `support.py` alias of that function object);
//! the BFS seed pushes those canonical paths.
//!
//! [`builtin_func_for_spec`] is a line-by-line port of
//! `support.py:767-808`. The RPython algorithm — cache lookup, list-or-dict
//! discriminator, helper resolution through [`setup_extra_builtin`],
//! `need_result_type` prepend, c_func construction, cache write — is
//! reproduced in the same step order. The annotator-only edges
//! (`MixLevelHelperAnnotator.constfunc`, `lltype_to_annotation`,
//! `annmodel.SomePBC`) collapse to structural no-ops: pyre's helpers are
//! concrete `extern "C"` function pointers registered through
//! [`crate::codewriter::call::CallControl::register_function_fnaddr`]
//! and resolved by canonical `_ll_<n>_<name>` lookup, so there is no
//! per-call graph materialisation. The returned [`BuiltinFuncSpec`]
//! bundles `(fnaddr, LIST_OR_DICT, need_result_type)` — pyre's analogue
//! of upstream's `(c_func, LIST_OR_DICT)` plus the side-channel
//! attribute. The cache lives behind [`CallControl::lookup_builtin_func_for_spec_cache`] /
//! [`CallControl::cache_builtin_func_for_spec`] (RPython
//! `rtyper._builtin_func_for_spec_cache`).
//!
//! [`setup_extra_builtin`] mirrors `support.py` verbatim — the
//! same `_ll_<n>_<name>` template, the same `build` prefix when `extra`
//! is supplied, the same KeyError fallback (pyre collapses
//! `globals()[name]` / `getattr(LLtypeHelpers, name).im_func` to a single
//! canonical fnaddr lookup, because pyre's helper namespace is flat).
//!
//! [`decode_builtin_call`] mirrors `support.py` line by line.
//! Upstream walks `op.args[0].value._obj` to read the helper's
//! `.oopspec` attribute (the spec string set by `@rlib.jit.oopspec`);
//! pyre has no `_obj` analogue on a Rust function pointer, so the
//! lookup goes through `CallControl::get_oopspec` — the registry
//! populated at translation time from `#[oopspec(...)]` attributes
//! and the static `jit.*` bindings `lib.rs`'s
//! `analyze_pipeline_from_module_paths` registers.  The lookup is the structural
//! mirror of upstream's `_obj.<callable>.oopspec` access: same
//! information, different host vehicle.

use std::collections::{HashMap, HashSet};

use crate::codewriter::call::CallControl;
use crate::codewriter::jtransform::{JitMarkerKey, jit_marker_key_from_target};
use crate::codewriter::strfind::specialized_helper_leaf;
use crate::codewriter::type_state::ConcreteType;
use crate::flowspace::model::{ConstValue, Variable};
use crate::inline::{op_variable_refs, remap_op_kind};
use crate::model::{BlockId, FunctionGraph, LinkArg, OpKind, SpaceOperation, ValueType, getkind};
use crate::parse::CallPath;
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

use majit_ir::value::Type;

/// `jit/metainterp/warmspot.py find_jit_merge_points`, restricted to one graph.
pub(crate) fn find_jit_merge_point(
    graph: &FunctionGraph,
    driver_roots: &[String],
) -> Option<(BlockId, usize)> {
    let mut found = None;
    for block in &graph.blocks {
        for (index, op) in block.operations.iter().enumerate() {
            let is_merge_point = matches!(
                &op.kind,
                OpKind::Call { target, .. }
                    if jit_marker_key_from_target(target, driver_roots) == Some(JitMarkerKey::JitMergePoint)
            );
            if !is_merge_point {
                continue;
            }
            assert!(
                found.is_none(),
                "found several jit_merge_points in the same graph"
            );
            found = Some((block.id, index));
        }
    }
    found
}

/// `jit/codewriter/support.py sort_vars`.
pub(crate) fn sort_vars(args: &[Variable]) -> Vec<Variable> {
    // The split runs before the rtyper publishes every concretetype.  An
    // Unknown has no upstream `getkind()` ordering yet, so assigning it the
    // Ref key can spuriously move a later-known Int in front of it and report
    // a bogus JitDriver declaration-order error.  Keep the declaration order
    // until the types are authoritative; the typed codewriter pass performs
    // the real register-bank validation afterwards.
    if args
        .iter()
        .any(|var| FunctionGraph::concretetype_of(var) == ConcreteType::Unknown)
    {
        return args.to_vec();
    }
    let mut sorted = args.to_vec();
    sorted.sort_by_key(|var| match FunctionGraph::concretetype_of(var) {
        ConcreteType::Signed => 1,
        ConcreteType::GcRef => 2,
        ConcreteType::Float => 3,
        ConcreteType::Unknown => unreachable!("Unknown returned above"),
        ConcreteType::Void => panic!("support.py sort_vars: Void must be filtered first"),
    });
    sorted
}

/// `jit/codewriter/support.py decode_hp_hint_args`.
pub(crate) fn decode_hp_hint_args(
    marker_args: &[Variable],
    numgreens: usize,
    numreds: usize,
    graph_name: &str,
) -> (Vec<Variable>, Vec<Variable>) {
    assert!(
        marker_args.len() >= numgreens,
        "jit_merge_point marker has fewer operands than declared greens"
    );
    let (greens, reds) = marker_args.split_at(numgreens);
    assert_eq!(reds.len(), numreds);

    let sort_and_check = |args: &[Variable], is_green: bool| {
        let vars: Vec<Variable> = args
            .iter()
            .filter(|var| FunctionGraph::concretetype_of(var) != ConcreteType::Void)
            .cloned()
            .collect();
        if is_green {
            assert_eq!(
                vars.len(),
                args.len(),
                "not supported so far: 'greens' variables contain Void"
            );
        }
        let sorted = sort_vars(&vars);
        let bank = if is_green { "greens" } else { "reds" };
        assert_eq!(
            vars, sorted,
            "You have to reorder the variables named in the JitDriver (both the 'greens' and \
             'reds' independently). They must be sorted like this: first all the integer-like, \
             then all the pointer-like, and finally the floats.\ngraph={graph_name} {bank}\nGot: {:?}\nExpected: {:?}",
            vars, sorted
        );
        vars
    };
    (sort_and_check(greens, true), sort_and_check(reds, false))
}

/// `jit/codewriter/support.py split_before_jit_merge_point`.
pub(crate) fn split_before_jit_merge_point(
    graph: &mut FunctionGraph,
    mut portalblock: BlockId,
    portalopindex: usize,
    numgreens: usize,
    numreds: usize,
    driver_roots: &[String],
) -> BlockId {
    if portalopindex > 0 {
        portalblock = crate::unsimplify::split_block(graph, portalblock, portalopindex, None);
    }
    let marker = graph
        .block(portalblock)
        .operations
        .first()
        .expect("split portal block must start with jit_merge_point")
        .clone();
    let OpKind::Call { target, args, .. } = marker.kind else {
        panic!("split portal block must start with jit_merge_point")
    };
    assert_eq!(
        jit_marker_key_from_target(&target, driver_roots),
        Some(JitMarkerKey::JitMergePoint),
        "split portal block must start with jit_merge_point"
    );
    let marker_args = crate::model::call_arg_vars(
        args.get(1..)
            .expect("jit_merge_point method call must carry its receiver"),
    );
    let (greens, reds) = decode_hp_hint_args(&marker_args, numgreens, numreds, &graph.name);
    let mut linkargs = greens;
    linkargs.extend(reds);
    crate::unsimplify::split_block(graph, portalblock, 0, Some(&linkargs))
}

/// `warmspot.py rewrite_jit_merge_point`.
///
/// The copied portal keeps the loop that starts at `jit_merge_point`.
/// The original graph, the one callers still inline, keeps only the
/// operations that produce the marker arguments and then
/// `return portal_runner(*args)`. `guess_call_kind` classifies that
/// direct call as `recursive` because the callee is
/// `jitdriver_sd.portal_runner_ptr` (`call.py`).
pub(crate) fn rewrite_jit_merge_point(
    graph: &mut FunctionGraph,
    portal_runner: &crate::parse::CallPath,
    numgreens: usize,
    numreds: usize,
    driver_roots: &[String],
) {
    let (block, index) = find_jit_merge_point(graph, driver_roots)
        .expect("rewrite_jit_merge_point: jit_merge_point missing from original portal");
    let marker = graph.block(block).operations[index].clone();
    let OpKind::Call { args, .. } = marker.kind else {
        panic!("rewrite_jit_merge_point: jit_merge_point must be a call");
    };
    let marker_args = crate::model::call_arg_vars(
        args.get(1..)
            .expect("jit_merge_point method call must carry its receiver"),
    );
    let (greens, reds) = decode_hp_hint_args(&marker_args, numgreens, numreds, &graph.name);
    let mut call_args = greens;
    call_args.extend(reds);
    let return_input = graph.block(graph.returnblock).inputargs.first().cloned();
    // `warmspot.py rewrite_jit_merge_point`: `v_result.concretetype = PORTALFUNC.RESULT`.
    // `getkind(Unsigned) == 'int'` is the register bank only; the annotator still
    // distinguishes `r_uint` (`binaryop.py pairtype(SomeInteger, SomeInteger).union`).
    // The returnblock cell may already hold the getkind-canonical `Signed`
    // (register bank), which is not PORTALFUNC.RESULT. Bool and unsigned
    // also recover from the value the return block already receives.
    let portal_result_ll = return_input.as_ref().and_then(Variable::concretetype);
    let unsigned_result_token = |token: Option<&str>| {
        token.and_then(crate::front::mir::int_result_token_kind) == Some(false)
    };
    let result_ty = match portal_result_ll.as_ref() {
        Some(LowLevelType::Unsigned | LowLevelType::UnsignedLongLong) => {
            crate::model::ValueType::Unsigned
        }
        _ if unsigned_result_token(graph.return_type.as_deref()) => {
            crate::model::ValueType::Unsigned
        }
        _ => match return_input.as_ref().map(FunctionGraph::concretetype_of) {
            Some(ConcreteType::Signed) => {
                let produced = return_input
                    .as_ref()
                    .and_then(|var| producer_input_type(graph, var));
                match produced.as_ref().map(|(ty, _)| ty) {
                    Some(ty @ (ValueType::Unsigned | ValueType::Bool)) => ty.clone(),
                    _ => crate::model::ValueType::Int,
                }
            }
            Some(ConcreteType::GcRef) => crate::model::ValueType::Ref(None),
            Some(ConcreteType::Float) => crate::model::ValueType::Float,
            Some(ConcreteType::Void) => crate::model::ValueType::Void,
            // Pre-rtyper `returnvar` has no concretetype: `PORTALFUNC.RESULT`
            // is then the portal's declared source result type. A fixture
            // graph leaves `return_type` empty and returns void.
            Some(ConcreteType::Unknown) | None => match graph.return_type.as_deref() {
                None | Some("()") => crate::model::ValueType::Void,
                Some(token) if unsigned_result_token(Some(token)) => {
                    crate::model::ValueType::Unsigned
                }
                Some(token) if crate::front::mir::int_result_token_kind(token) == Some(true) => {
                    crate::model::ValueType::Int
                }
                Some("bool") => crate::model::ValueType::Bool,
                Some("f32" | "f64") => crate::model::ValueType::Float,
                Some(_) => crate::model::ValueType::Ref(None),
            },
        },
    };
    let result = if matches!(result_ty, crate::model::ValueType::Void) {
        None
    } else {
        let ty = match result_ty {
            crate::model::ValueType::Int
            | crate::model::ValueType::Unsigned
            | crate::model::ValueType::Bool => ConcreteType::Signed,
            crate::model::ValueType::Ref(_) => ConcreteType::GcRef,
            crate::model::ValueType::Float => ConcreteType::Float,
            _ => unreachable!("non-void result_ty matched above"),
        };
        Some(if matches!(result_ty, crate::model::ValueType::Unsigned) {
            let var = Variable::new();
            var.set_concretetype(Some(match portal_result_ll {
                Some(ll @ (LowLevelType::Unsigned | LowLevelType::UnsignedLongLong)) => ll,
                _ => LowLevelType::Unsigned,
            }));
            var
        } else {
            graph.alloc_value_var_with_type(ty)
        })
    };
    graph.block_mut(block).operations.truncate(index);
    // The ticker `continue` above `jit_merge_point` stays reachable, so
    // `look_inside_graph` would decline the stub (`loop-without-unroll_safe`)
    // and `find_all_graphs` would never inline it. `split_graph_and_record_jitdriver`
    // already stamped `unroll_safe` on the shared func; keep the stub marked
    // if a fixture graph reached this rewrite without that stamp.
    if !graph.func.unroll_safe {
        graph.push_hint("unroll_safe");
    }
    // `warmspot.py rewrite_jit_merge_point`: `direct_call(Constant(
    // portal_runner_ptr), *args)` after rtyping. The CallPath is the
    // registered `portal_runner`. This site is injected after annotate
    // and rtype, so `default_specialize` / `call_specialization` never
    // see it. `result_ty` and the green/red vars are the rtyped
    // `PORTALFUNC` types (`returnblock` / marker args).
    graph.block_mut(block).operations.push(SpaceOperation {
        result: result.clone(),
        kind: OpKind::Call {
            target: crate::model::CallTarget::function_path(portal_runner.segments.clone()),
            args: crate::model::call_args(call_args),
            result_ty,
        },
    });
    graph.set_return(block, result);
}

/// `warmspot.py WarmRunnerDesc.rewrite_jit_merge_points`.
///
/// Per driver: `rewrite_jit_merge_point` on `_jit_merge_point_in`, then
/// the EvalFn origportal transplant. Called after
/// `CodeWriter::run_two_phase_prepass` and before `drain_pending_graphs`,
/// matching `WarmRunnerDesc.__init__` (rewrite after rtyping, before
/// `codewriter.make_jitcodes`). A graph already rewritten (no marker)
/// is skipped so a test that rewrites then calls `make_jitcodes` is
/// idempotent.
pub(crate) fn rewrite_jit_merge_points(call_control: &mut CallControl, driver_roots: &[String]) {
    let drivers: Vec<(
        crate::parse::CallPath,
        Option<crate::parse::CallPath>,
        usize,
        usize,
    )> = call_control
        .jitdrivers_sd()
        .iter()
        .filter(|jd| jd.portal_graph != jd.jit_merge_point_in)
        .map(|jd| {
            (
                jd.jit_merge_point_in.clone(),
                jd.portal_runner.clone(),
                jd.greens.len(),
                jd.numreds.unwrap_or(jd.reds.len()),
            )
        })
        .collect();
    for (orig, runner, numgreens, numreds) in drivers {
        let Some(runner) = runner else {
            continue;
        };
        let Some(original) = call_control.function_graphs_mut().get_mut(&orig) else {
            continue;
        };
        if find_jit_merge_point(original, driver_roots).is_none() {
            continue;
        }
        rewrite_jit_merge_point(original, &runner, numgreens, numreds, driver_roots);
    }
    rewrite_eval_override_graphs(call_control);
}

/// Origportal-for-EvalFn: rewrite the registered-override graph so a
/// no-resume call of `(frame, None)` is a `direct_call` of
/// `portal_runner_ptr` with greens/reds read off dest's frame formal.
///
/// Same shape as `rewrite_jit_merge_point`, applied to the EvalFn graph
/// callers invoke. Identified by `discover_eval_override_graphs` (the
/// registrar's `FnDef` argument), not a function path. The process-eval
/// driver is the spec with a portal runner, a `"frame"` virtualizable,
/// and a `"frame"` red.
///
/// The portal's rewritten origportal keeps the loop-header prefix that
/// produces the marker args (GC reload, ticker). Copying that body onto
/// EvalFn makes `bytecode_for_address(eval_with_jit)` a looped helper
/// walk. This pass keeps dest's formals and materializes only the
/// portal_runner arguments from dest's frame: FieldRead at most one hop
/// from the frame formal, residual Calls, and the unique phi of those.
/// Look-inside Calls expand to that producer (started-frame `last_instr+1`
/// for `next_instr`); cloning one lets the inliner walk a discriminant-only
/// enum payload and panics `fielddescrof`.
pub(crate) fn rewrite_eval_override_graphs(call_control: &mut CallControl) {
    let overrides = call_control.eval_override_graphs().to_vec();
    if overrides.is_empty() {
        return;
    }
    // Process-eval driver: split origportal (`portal_graph !=
    // _jit_merge_point_in`) with a portal_runner, a `"frame"` virtualizable,
    // and a `"frame"` red (`JitDriverSpec` of `eval_loop_jit`).
    let Some((portal, numgreens)) = call_control.jitdrivers_sd().iter().find_map(|jd| {
        if jd.portal_graph != jd.jit_merge_point_in
            && jd.portal_runner.is_some()
            && jd.virtualizables.iter().any(|name| name == "frame")
            && jd.reds.iter().any(|name| name == "frame")
        {
            Some((jd.jit_merge_point_in.clone(), jd.greens.len()))
        } else {
            None
        }
    }) else {
        return;
    };
    let Some(original) = call_control.function_graphs().get(&portal) else {
        return;
    };
    let calls_runner = original.blocks.iter().any(|block| {
        block
            .operations
            .iter()
            .any(|op| call_target_is_portal_runner(call_control, &op.kind))
    });
    if !calls_runner {
        return;
    }
    let origportal = crate::model::copygraph(&original);
    drop(original);
    let mut rewritten = Vec::new();
    for path in &overrides {
        if path == &portal {
            continue;
        }
        let Some(dest_graph) = call_control.function_graphs().get(path) else {
            continue;
        };
        let mut dest = crate::model::copygraph(&dest_graph);
        drop(dest_graph);
        if !rewrite_eval_override_graph(&mut dest, &origportal, numgreens, call_control) {
            continue;
        }
        if let Some(slot) = call_control.function_graphs_mut().get_mut(path) {
            *slot = dest;
            rewritten.push(path.clone());
        }
    }
    for path in rewritten {
        call_control.register_helper_graph(path);
    }
}

fn call_target_is_portal_runner(call_control: &CallControl, kind: &OpKind) -> bool {
    match kind {
        OpKind::Call { target, .. } => call_control.target_to_path(target).is_some_and(|path| {
            call_control
                .jitdriver_sd_from_portal_runner_ptr(&path)
                .is_some()
        }),
        _ => false,
    }
}

fn find_portal_runner_call(
    call_control: &CallControl,
    graph: &FunctionGraph,
) -> Option<(crate::model::CallTarget, Vec<LinkArg>, ValueType)> {
    for block in &graph.blocks {
        for op in &block.operations {
            if call_target_is_portal_runner(call_control, &op.kind)
                && let OpKind::Call {
                    target,
                    args,
                    result_ty,
                } = &op.kind
            {
                return Some((target.clone(), args.clone(), result_ty.clone()));
            }
        }
    }
    None
}

fn defining_op<'a>(graph: &'a FunctionGraph, var: &Variable) -> Option<&'a SpaceOperation> {
    graph.blocks.iter().find_map(|block| {
        block
            .operations
            .iter()
            .find(|op| op.result.as_ref() == Some(var))
    })
}

/// Variable phi sources of `var`, excluding self-loops. A Const link arg
/// beside a Variable source is a second arm (`None => false`); that mix
/// is not a unique producer.
fn phi_var_sources(graph: &FunctionGraph, var: &Variable) -> Option<Vec<Variable>> {
    let mut sources: Vec<Variable> = Vec::new();
    let mut saw_const = false;
    for block in &graph.blocks {
        let Some(index) = block.inputargs.iter().position(|input| input == var) else {
            continue;
        };
        for pred in &graph.blocks {
            for exit in &pred.exits {
                if exit.target != block.id {
                    continue;
                }
                match exit.args.get(index) {
                    Some(LinkArg::Value(src)) if src != var => {
                        if !sources.iter().any(|seen| seen == src) {
                            sources.push(src.clone());
                        }
                    }
                    Some(LinkArg::Const(_)) => saw_const = true,
                    _ => {}
                }
            }
        }
    }
    if saw_const && !sources.is_empty() {
        return None;
    }
    (!sources.is_empty()).then_some(sources)
}

fn kind_is_linear_producer(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::ConstInt(_)
            | OpKind::ConstUInt(_)
            | OpKind::ConstInt128(_)
            | OpKind::ConstUInt128(_)
            | OpKind::ConstBool(_)
            | OpKind::ConstFloat(_)
            | OpKind::ConstSingleFloat(_)
            | OpKind::ConstRef(_)
            | OpKind::ConstRefNull
            | OpKind::ConstNone
            | OpKind::ConstRefAddr(_)
            | OpKind::ConstFnAddr { .. }
            | OpKind::ConstStr(_)
            | OpKind::ConstInternedStr(_)
            | OpKind::ConstSymbolic { .. }
            | OpKind::FieldRead { .. }
            | OpKind::UnaryOp { .. }
            | OpKind::BinOp { .. }
            | OpKind::Hint { .. }
    )
}

struct MaterializeCtx<'a> {
    dest: &'a mut FunctionGraph,
    dest_frame: &'a Variable,
    dest_block: BlockId,
    frame_vars: &'a HashSet<Variable>,
    map: &'a mut HashMap<Variable, Variable>,
    hop0: &'a mut HashSet<Variable>,
    call_control: &'a CallControl,
}

/// Portal greens/reds are fields of dest's frame, or one hop through a
/// frame field (debugdata → `is_being_profiled`). A deeper FieldRead is a
/// nested object's payload (`code_ptr` → names → `Cow::Owned.__pos_0`);
/// cloning that panics `fielddescrof` on a discriminant-only layout.
fn field_read_is_frame_derived(ctx: &MaterializeCtx<'_>, mapped_base: &Variable) -> bool {
    mapped_base == ctx.dest_frame || ctx.hop0.contains(mapped_base)
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable Variable identity; concretetype/name cells do not participate"
)]
fn materialize_portal_arg(
    ctx: &mut MaterializeCtx<'_>,
    orig: &FunctionGraph,
    var: &Variable,
    depth: usize,
    allow_clone_look_inside: bool,
) -> Option<Variable> {
    if let Some(mapped) = ctx.map.get(var) {
        return Some(mapped.clone());
    }
    if ctx.frame_vars.contains(var) {
        ctx.map.insert(var.clone(), ctx.dest_frame.clone());
        return Some(ctx.dest_frame.clone());
    }
    if depth > 32 {
        return None;
    }
    if let Some(op) = defining_op(orig, var) {
        if matches!(op.kind, OpKind::Input { .. }) {
            return None;
        }
        if let OpKind::Call { .. } = &op.kind {
            return materialize_call_producer(ctx, orig, var, op, depth, allow_clone_look_inside);
        }
        if !kind_is_linear_producer(&op.kind) {
            return None;
        }
        if let OpKind::FieldRead { base, .. } = &op.kind {
            let mapped_base =
                materialize_portal_arg(ctx, orig, base, depth + 1, allow_clone_look_inside)?;
            if !field_read_is_frame_derived(ctx, &mapped_base) {
                return None;
            }
            let remap = |operand: &Variable| {
                ctx.map
                    .get(operand)
                    .cloned()
                    .unwrap_or_else(|| operand.clone())
            };
            let kind = remap_op_kind(&op.kind, &remap);
            let result = ctx
                .dest
                .alloc_value_var_with_type(FunctionGraph::concretetype_of(var));
            result.set_concretetype(var.concretetype());
            ctx.dest
                .push_op_with_result_var(ctx.dest_block, kind, result.clone());
            if &mapped_base == ctx.dest_frame {
                ctx.hop0.insert(result.clone());
            }
            ctx.map.insert(var.clone(), result.clone());
            return Some(result);
        }
        for operand in op_variable_refs(&op.kind) {
            materialize_portal_arg(ctx, orig, &operand, depth + 1, allow_clone_look_inside)?;
        }
        let remap = |operand: &Variable| {
            ctx.map
                .get(operand)
                .cloned()
                .unwrap_or_else(|| operand.clone())
        };
        let kind = remap_op_kind(&op.kind, &remap);
        let result = ctx
            .dest
            .alloc_value_var_with_type(FunctionGraph::concretetype_of(var));
        result.set_concretetype(var.concretetype());
        ctx.dest
            .push_op_with_result_var(ctx.dest_block, kind, result.clone());
        ctx.map.insert(var.clone(), result.clone());
        return Some(result);
    }
    let sources = phi_var_sources(orig, var)?;
    let mut unique: Option<Variable> = None;
    for src in sources {
        let Some(mapped) =
            materialize_portal_arg(ctx, orig, &src, depth + 1, allow_clone_look_inside)
        else {
            continue;
        };
        if let Some(prev) = &unique {
            if prev != &mapped {
                return None;
            }
        } else {
            unique = Some(mapped);
        }
    }
    let mapped = unique?;
    ctx.map.insert(var.clone(), mapped.clone());
    Some(mapped)
}

fn clone_call_op(
    ctx: &mut MaterializeCtx<'_>,
    orig: &FunctionGraph,
    var: &Variable,
    op: &SpaceOperation,
    depth: usize,
) -> Option<Variable> {
    for operand in op_variable_refs(&op.kind) {
        materialize_portal_arg(ctx, orig, &operand, depth + 1, false)?;
    }
    let remap = |operand: &Variable| {
        ctx.map
            .get(operand)
            .cloned()
            .unwrap_or_else(|| operand.clone())
    };
    let kind = remap_op_kind(&op.kind, &remap);
    let result = ctx
        .dest
        .alloc_value_var_with_type(FunctionGraph::concretetype_of(var));
    result.set_concretetype(var.concretetype());
    ctx.dest
        .push_op_with_result_var(ctx.dest_block, kind, result.clone());
    ctx.map.insert(var.clone(), result.clone());
    Some(result)
}

fn materialize_call_producer(
    ctx: &mut MaterializeCtx<'_>,
    orig: &FunctionGraph,
    var: &Variable,
    op: &SpaceOperation,
    depth: usize,
    allow_clone_look_inside: bool,
) -> Option<Variable> {
    let OpKind::Call { target, args, .. } = &op.kind else {
        return None;
    };
    let Some(path) = ctx.call_control.target_to_path(target) else {
        return if allow_clone_look_inside {
            clone_call_op(ctx, orig, var, op, depth)
        } else {
            None
        };
    };
    if ctx
        .call_control
        .jitdriver_sd_from_portal_runner_ptr(&path)
        .is_some()
    {
        return None;
    }
    let callee = ctx.call_control.function_graphs().get(&path);
    let look_inside = callee.as_ref().and_then(|graph| graph.func.jit_look_inside);
    if look_inside == Some(false) || callee.is_none() {
        return clone_call_op(ctx, orig, var, op, depth);
    }
    let callee = callee.unwrap();
    let call_vars = crate::model::call_arg_vars(args);
    let callee_inputs = callee.block(callee.startblock).inputargs.clone();
    if callee_inputs.len() != call_vars.len() {
        return if allow_clone_look_inside {
            clone_call_op(ctx, orig, var, op, depth)
        } else {
            None
        };
    }
    for (input, arg) in callee_inputs.iter().zip(call_vars.iter()) {
        let mapped = materialize_portal_arg(ctx, orig, arg, depth + 1, false)?;
        ctx.map.insert(input.clone(), mapped);
    }
    let Some(ret) = callee.block(callee.returnblock).inputargs.first() else {
        return if allow_clone_look_inside {
            clone_call_op(ctx, orig, var, op, depth)
        } else {
            None
        };
    };
    if let Some(expanded) = materialize_portal_arg(ctx, callee.as_ref(), ret, depth + 1, false) {
        ctx.map.insert(var.clone(), expanded.clone());
        return Some(expanded);
    }
    if allow_clone_look_inside {
        clone_call_op(ctx, orig, var, op, depth)
    } else {
        None
    }
}

/// Keep `dest`'s identity and startblock formals. Emit greens/reds from
/// dest's frame, then `direct_call` of `portal_runner` (`rewrite_jit_merge_point`
/// applied to the EvalFn graph).
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable Variable identity; concretetype/name cells do not participate"
)]
pub(crate) fn rewrite_eval_override_graph(
    dest: &mut FunctionGraph,
    origportal: &FunctionGraph,
    numgreens: usize,
    call_control: &CallControl,
) -> bool {
    let Some((target, runner_args, result_ty)) = find_portal_runner_call(call_control, origportal)
    else {
        return false;
    };
    let dest_inputs = dest.block(dest.startblock).inputargs.clone();
    let dest_input_ops: Vec<SpaceOperation> = dest
        .block(dest.startblock)
        .operations
        .iter()
        .filter(|op| matches!(op.kind, OpKind::Input { .. }))
        .cloned()
        .collect();
    let Some(dest_frame) = dest_inputs.first().cloned() else {
        return false;
    };

    let mut frame_vars: HashSet<Variable> = HashSet::new();
    if let Some(orig_frame) = origportal.block(origportal.startblock).inputargs.first() {
        frame_vars.insert(orig_frame.clone());
    }
    let runner_vars = crate::model::call_arg_vars(&runner_args);
    if let Some(frame_red) = runner_vars.get(numgreens) {
        frame_vars.insert(frame_red.clone());
    }

    let mut stub = FunctionGraph::new(dest.name.clone());
    stub.source_identity = dest.source_identity.clone();
    stub.fun_decl_id = dest.fun_decl_id;
    stub.identity = dest.identity.clone();
    stub.owner_root = dest.owner_root.clone();
    stub.notes = dest.notes.clone();
    stub.return_type = dest.return_type.clone();
    stub.return_class_root = dest.return_class_root.clone();
    stub.return_can_be_none = dest.return_can_be_none;
    stub.return_is_str = dest.return_is_str;
    stub.return_container_root = dest.return_container_root.clone();
    stub.residual_return_type = dest.residual_return_type.clone();
    stub.hints = dest.hints.clone();
    stub.specialization = dest.specialization;
    // Keep `FunctionGraph::new`'s `access_directly = false` and empty
    // `access_directly_inputs`. Copying dest's flags would hint
    // dest_frame and mint an AccessDirect cachedgraph of
    // portal_runner_ptr, which is outside `jit_graphs`.
    stub.return_flags = dest.return_flags;
    stub.func = dest.func.clone();
    stub.block_mut(stub.startblock).inputargs = dest_inputs;
    stub.block_mut(stub.startblock).operations = dest_input_ops;

    let dest_block = stub.startblock;
    let mut map: HashMap<Variable, Variable> = HashMap::new();
    let mut hop0: HashSet<Variable> = HashSet::new();
    for frame_var in &frame_vars {
        map.insert(frame_var.clone(), dest_frame.clone());
    }

    let mut call_args: Vec<Variable> = Vec::with_capacity(runner_vars.len());
    for arg in &runner_vars {
        let mut ctx = MaterializeCtx {
            dest: &mut stub,
            dest_frame: &dest_frame,
            dest_block,
            frame_vars: &frame_vars,
            map: &mut map,
            hop0: &mut hop0,
            call_control,
        };
        let Some(mapped) = materialize_portal_arg(&mut ctx, origportal, arg, 0, true) else {
            return false;
        };
        call_args.push(mapped);
    }

    let result = if matches!(result_ty, ValueType::Void) {
        None
    } else {
        let ty = match result_ty {
            ValueType::Int | ValueType::Unsigned | ValueType::Bool => ConcreteType::Signed,
            ValueType::Float => ConcreteType::Float,
            _ => ConcreteType::GcRef,
        };
        Some(stub.alloc_value_var_with_type(ty))
    };
    stub.block_mut(dest_block).operations.push(SpaceOperation {
        result: result.clone(),
        kind: OpKind::Call {
            target,
            args: crate::model::call_args(call_args),
            result_ty,
        },
    });
    stub.set_return(dest_block, result);
    stub.project_policy_hints();
    if !stub.func.unroll_safe {
        stub.push_hint("unroll_safe");
    }
    *dest = stub;
    true
}

/// The split portal's start block is a fresh parameter list (the
/// marker's greens, then reds). `split_block` copies those variables
/// and does not move the original `OpKind::Input` ops, so the
/// annotator has neither an Input op nor a `Variable.annotation`.
/// Emit one Input per new inputarg, typed from the pre-split producer
/// and, for reds, the driver's red-type name. Flagged merge-point reds
/// are bound next by `inherit_split_portal_access_directly`.
///
/// `extra_declared` is the original-graph `ValueType` of each startblock
/// formal (greens then reds) when `red_kinds` does not cover autoreds
/// extras. Declared-red drivers leave it empty so `green_kinds`/`red_kinds`
/// stay the seed, matching `warmspot.py split_graph_and_record_jitdriver`
/// on a driver that already named its reds.
///
/// `warmspot.py split_graph_and_record_jitdriver` records
/// `_portal_args_s = [s_binding(v) for v in args]` off the marker
/// operands. Loop-carried reds are header phis (`unsimplify.py`
/// `split_block` inputargs) with no producing op; falling back to
/// `Ref(None)` unions `SomeInteger` with `SomeObject`. Recover the
/// kind from `Variable.concretetype`, the phi predecessors, then the
/// declared banks. `history.py getkind` of Unsigned primitives and
/// Address is `'int'` (the JIT bank); the annotator still distinguishes
/// `r_uint` from signed (`binaryop.py` `pairtype(SomeInteger,
/// SomeInteger).union`). A usize original (`pin_roots`,
/// `RootScope.save_point`) seeds Unsigned so `mergeinputargs` matches
/// the predecessor. Loop-carried `i: i64` seeds Int from its ConstInt
/// pred. `interp_jit.py` `next_instr = r_uint(...)` is rewritten
/// Unsigned by green name. A signed first green (`listobject.py`
/// `strategy_type`) stays Int.
pub(crate) fn seed_split_portal_input_ops(
    graph: &mut FunctionGraph,
    start: BlockId,
    green_names: &[String],
    green_kinds: &[Type],
    red_kinds: &[Type],
    red_types: &[String],
    extra_declared: &[ValueType],
) {
    let inputs = graph.block(start).inputargs.clone();
    let existing_ops = graph.block(start).operations.clone();
    // `unsimplify.py split_block` copies live vars (`Variable.copy`).
    // `split_before_jit_merge_point` splits twice, so the immediate
    // predecessor of the portal start may carry a copy of a loop-header
    // phi rather than the phi itself. Walk every predecessor.
    let original_rows: Vec<Vec<Variable>> = graph
        .blocks
        .iter()
        .flat_map(|block| {
            block
                .exits
                .iter()
                .filter(|exit| exit.target == start)
                .map(|exit| {
                    exit.args
                        .iter()
                        .filter_map(LinkArg::as_variable)
                        .cloned()
                        .collect::<Vec<_>>()
                })
        })
        .collect();
    let declared: Vec<ValueType> = green_kinds
        .iter()
        .chain(red_kinds.iter())
        .copied()
        .filter(|kind| *kind != Type::Void)
        .map(ir_type_to_valuetype)
        .collect();
    let declared_reds = red_kinds.iter().filter(|kind| **kind != Type::Void).count();
    let red_start = inputs.len().saturating_sub(declared_reds);
    let mut seeded = Vec::with_capacity(inputs.len());
    for (index, var) in inputs.iter().enumerate() {
        let original_candidates: Vec<&Variable> = original_rows
            .iter()
            .filter_map(|vars| vars.get(index))
            .collect();
        let produced = original_candidates
            .iter()
            .find_map(|orig| producer_input_type(graph, orig));
        let (mut ty, mut class_root) = seed_input_type(
            graph,
            &existing_ops,
            var,
            &original_candidates,
            produced,
            declared.get(index).or_else(|| extra_declared.get(index)),
        );
        // `interp_jit.py` `next_instr = r_uint(self.last_instr)`. The JIT
        // bank is Int; the annotator is Unsigned. `listobject.py`
        // `strategy_type` is a signed discriminant and must stay Int.
        if index == 0
            && ty == ValueType::Int
            && green_names.first().map(String::as_str) == Some("next_instr")
        {
            ty = ValueType::Unsigned;
        }
        if class_root.is_none()
            && let ValueType::Ref(Some(root)) = &ty
        {
            class_root = Some(root.clone());
        }
        if class_root.is_none() && index >= red_start {
            class_root = red_types.get(index - red_start).cloned();
        }
        seeded.push(SpaceOperation {
            result: Some(var.clone()),
            kind: OpKind::Input {
                name: var.name_prefix(),
                ty,
                class_root,
                param: None,
            },
        });
    }
    let block = graph.block_mut(start);
    seeded.append(&mut block.operations);
    block.operations = seeded;
}

/// JIT kinds of autodetected reds when every operand has a known bank.
/// Empty when any red is still unresolved, so the seed walk infers
/// per input rather than padding with `Ref(None)`.
pub(crate) fn ir_kinds_for_seed(graph: &FunctionGraph, reds: &[Variable]) -> Vec<Type> {
    let kinds: Vec<Type> = reds
        .iter()
        .filter_map(|var| ir_kind_known(graph, var))
        .collect();
    if kinds.len() == reds.len() {
        kinds
    } else {
        Vec::new()
    }
}

fn seed_input_type(
    graph: &FunctionGraph,
    existing_ops: &[SpaceOperation],
    var: &Variable,
    originals: &[&Variable],
    produced: Option<(ValueType, Option<String>)>,
    declared: Option<&ValueType>,
) -> (ValueType, Option<String>) {
    let class_root = produced.as_ref().and_then(|(_, cr)| cr.clone());
    let ty = match produced.as_ref().map(|(t, _)| t.clone()) {
        Some(t) => t,
        None => originals
            .iter()
            .find_map(|orig| valuetype_from_variable(orig))
            .or_else(|| {
                originals
                    .iter()
                    .find_map(|orig| valuetype_via_phi_preds(graph, orig))
            })
            .or_else(|| declared.cloned())
            .or_else(|| infer_from_ops(existing_ops, var))
            .unwrap_or(ValueType::Ref(None)),
    };
    (ty, class_root)
}

fn ir_kind_known(graph: &FunctionGraph, var: &Variable) -> Option<Type> {
    let ty = producer_input_type(graph, var)
        .map(|(t, _)| t)
        .or_else(|| valuetype_from_variable(var))
        .or_else(|| valuetype_via_phi_preds(graph, var))?;
    Some(match ty {
        ValueType::Float => Type::Float,
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder | ValueType::State => {
            Type::Ref
        }
        ValueType::Void => Type::Void,
        _ => Type::Int,
    })
}

fn valuetype_from_variable(var: &Variable) -> Option<ValueType> {
    let ll = var.concretetype()?;
    // Annotator signedness, not the JIT bank: `history.py getkind` of
    // Unsigned primitives is `'int'`, but `binaryop.py`
    // `pairtype(SomeInteger, SomeInteger).union` still distinguishes
    // `r_uint` from signed. A usize original (`pin_roots`,
    // `RootScope.save_point`) must seed Unsigned so `mergeinputargs`
    // matches the predecessor.
    if matches!(ll, LowLevelType::Unsigned) {
        return Some(ValueType::Unsigned);
    }
    match getkind(&ll) {
        ConcreteType::Signed => Some(ValueType::Int),
        ConcreteType::GcRef => Some(ValueType::Ref(None)),
        ConcreteType::Float => Some(ValueType::Float),
        ConcreteType::Void => Some(ValueType::Void),
        ConcreteType::Unknown => None,
    }
}

fn valuetype_via_phi_preds(graph: &FunctionGraph, var: &Variable) -> Option<ValueType> {
    let mut visited = HashSet::new();
    valuetype_via_phi_preds_rec(graph, var, &mut visited)
}

fn valuetype_via_phi_preds_rec(
    graph: &FunctionGraph,
    var: &Variable,
    visited: &mut HashSet<u64>,
) -> Option<ValueType> {
    if !visited.insert(var.id()) {
        return None;
    }
    let mut found: Option<ValueType> = None;
    for block in &graph.blocks {
        let Some(slot) = block.inputargs.iter().position(|input| input == var) else {
            continue;
        };
        for pred in &graph.blocks {
            for exit in &pred.exits {
                if exit.target != block.id {
                    continue;
                }
                let Some(arg) = exit.args.get(slot) else {
                    continue;
                };
                let Some(ty) = linkarg_valuetype_rec(graph, arg, visited) else {
                    continue;
                };
                match &found {
                    None => found = Some(ty),
                    Some(prev) if types_agree(prev, &ty) => {
                        // Mixed Int/Unsigned preds stay Int:
                        // `binaryop.py` signedness proof, `history.py`
                        // `getkind` `'int'` for Unsigned primitives.
                        match (prev, &ty) {
                            (ValueType::Unsigned, ValueType::Int)
                            | (ValueType::Int, ValueType::Unsigned) => {
                                found = Some(ValueType::Int);
                            }
                            _ if matches!(ty, ValueType::Unsigned) => {
                                found = Some(ValueType::Unsigned);
                            }
                            _ => {}
                        }
                    }
                    Some(_) => return None,
                }
            }
        }
        if found.is_some() {
            return found;
        }
    }
    found
}

fn types_agree(a: &ValueType, b: &ValueType) -> bool {
    match (a, b) {
        (
            ValueType::Int | ValueType::Unsigned | ValueType::Bool,
            ValueType::Int | ValueType::Unsigned | ValueType::Bool,
        ) => true,
        (ValueType::Float, ValueType::Float) => true,
        (ValueType::Ref(_), ValueType::Ref(_)) => true,
        (ValueType::Void, ValueType::Void) => true,
        _ => a == b,
    }
}

fn linkarg_valuetype_rec(
    graph: &FunctionGraph,
    arg: &LinkArg,
    visited: &mut HashSet<u64>,
) -> Option<ValueType> {
    match arg {
        LinkArg::Value(var) => producer_input_type(graph, var)
            .map(|(t, _)| t)
            .or_else(|| valuetype_from_variable(var))
            .or_else(|| valuetype_via_phi_preds_rec(graph, var, visited)),
        LinkArg::Const(c) => match &c.value {
            ConstValue::Int(_) => Some(ValueType::Int),
            ConstValue::UInt(_) => Some(ValueType::Unsigned),
            ConstValue::Bool(_) => Some(ValueType::Bool),
            ConstValue::Float(_) => Some(ValueType::Float),
            ConstValue::None | ConstValue::ByteStr(_) => Some(ValueType::Ref(None)),
            _ => None,
        },
    }
}

fn infer_from_ops(ops: &[SpaceOperation], var: &Variable) -> Option<ValueType> {
    for op in ops {
        match &op.kind {
            OpKind::BinOp {
                lhs,
                rhs,
                result_ty,
                ..
            } if lhs == var || rhs == var => {
                if matches!(
                    result_ty,
                    ValueType::Int | ValueType::Unsigned | ValueType::Bool | ValueType::Float
                ) {
                    return Some(result_ty.clone());
                }
            }
            OpKind::UnaryOp {
                operand, result_ty, ..
            } if operand == var => {
                if matches!(
                    result_ty,
                    ValueType::Int | ValueType::Unsigned | ValueType::Bool | ValueType::Float
                ) {
                    return Some(result_ty.clone());
                }
            }
            _ => {}
        }
    }
    None
}

fn ir_type_to_valuetype(kind: Type) -> ValueType {
    match kind {
        Type::Int => ValueType::Int,
        Type::Ref => ValueType::Ref(None),
        Type::Float => ValueType::Float,
        Type::Void => ValueType::Void,
    }
}

/// Type of `var` for a split-portal Input formal.
///
/// A producing op (including a function-formal `Input`) yields its result
/// type. `split_before_jit_merge_point` forcelink vars are often block
/// inputargs (`split_block` phi copies), so incoming links are followed
/// until a producer or a `LinkArg::Const` gives a type. `warmspot.py
/// split_graph_and_record_jitdriver` copies an already-annotated graph
/// and does not re-seed these formals.
pub(crate) fn producer_input_type(
    graph: &FunctionGraph,
    var: &Variable,
) -> Option<(ValueType, Option<String>)> {
    let mut visited = HashSet::new();
    producer_input_type_rec(graph, var, &mut visited)
}

fn producer_input_type_rec(
    graph: &FunctionGraph,
    var: &Variable,
    visited: &mut HashSet<u64>,
) -> Option<(ValueType, Option<String>)> {
    if !visited.insert(var.id()) {
        return None;
    }
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            return op_produced_input_type(op);
        }
    }
    for block in &graph.blocks {
        let Some(slot) = block.inputargs.iter().position(|input| input == var) else {
            continue;
        };
        for pred in &graph.blocks {
            for exit in &pred.exits {
                if exit.target != block.id {
                    continue;
                }
                let Some(arg) = exit.args.get(slot) else {
                    continue;
                };
                let found = match arg {
                    LinkArg::Value(incoming) => producer_input_type_rec(graph, incoming, visited),
                    LinkArg::Const(constant) => constant_input_type(constant),
                };
                if found.is_some() {
                    return found;
                }
            }
        }
    }
    None
}

fn op_produced_input_type(op: &SpaceOperation) -> Option<(ValueType, Option<String>)> {
    match &op.kind {
        OpKind::Input { ty, class_root, .. } => Some((ty.clone(), class_root.clone())),
        OpKind::FieldRead { ty, .. } | OpKind::VableFieldRead { ty, .. } => {
            Some((ty.clone(), None))
        }
        OpKind::Call { result_ty, .. }
        | OpKind::IndirectCall { result_ty, .. }
        | OpKind::BinOp { result_ty, .. }
        | OpKind::UnaryOp { result_ty, .. } => Some((result_ty.clone(), None)),
        OpKind::ConstInt(_) | OpKind::ConstFnAddr { .. } | OpKind::ConstVtable { .. } => {
            Some((ValueType::Int, None))
        }
        OpKind::ConstUInt(_) => Some((ValueType::Unsigned, None)),
        OpKind::ConstBool(_) => Some((ValueType::Bool, None)),
        OpKind::ConstFloat(_) => Some((ValueType::Float, None)),
        _ => None,
    }
}

fn constant_input_type(
    constant: &crate::flowspace::model::Constant,
) -> Option<(ValueType, Option<String>)> {
    match &constant.value {
        ConstValue::Int(_) | ConstValue::Long(_) => Some((ValueType::Int, None)),
        ConstValue::UInt(_) => Some((ValueType::Unsigned, None)),
        ConstValue::Int128(_) => Some((ValueType::Int128, None)),
        ConstValue::UInt128(_) => Some((ValueType::UInt128, None)),
        ConstValue::Bool(_) => Some((ValueType::Bool, None)),
        ConstValue::Float(_) => Some((ValueType::Float, None)),
        ConstValue::SingleFloat(_) => Some((ValueType::SingleFloat, None)),
        _ => None,
    }
}

/// `support.py inline_calls_to`.
///
/// `(oopspec_name, ll_args, ll_res)` triples whose graphs the BFS
/// seeds so the optimizer can always look inside.  Mirrors upstream
/// line by line.
pub static INLINE_CALLS_TO: &[(&str, &[Type], Type)] = &[
    ("int_abs", &[Type::Int], Type::Int),
    ("int_floordiv", &[Type::Int, Type::Int], Type::Int),
    ("int_mod", &[Type::Int, Type::Int], Type::Int),
    ("ll_math.ll_math_sqrt", &[Type::Float], Type::Float),
];

/// `support.py decode_builtin_call(op)`.
///
/// Line-by-line port.  Upstream:
///
/// ```python
/// def decode_builtin_call(op):
///     if op.opname == 'direct_call':
///         fnobj = op.args[0].value._obj
///         opargs = op.args[1:]
///         return get_call_oopspec_opargs(fnobj, opargs)
///     elif op.opname == 'gc_identityhash':
///         return get_identityhash_oopspec(op)
///     elif op.opname == 'gc_id':
///         return get_gcid_oopspec(op)
///     else:
///         raise ValueError(op.opname)
/// ```
///
/// Returns `(oopspec_name, opargs)`, mirroring the upstream 2-tuple.
///
/// `fnobj = op.args[0].value._obj` → `get_call_oopspec_opargs`:
/// upstream pulls the spec string off the callee function pointer's
/// metadata (`ll_func.oopspec`).  Pyre's `OpKind::Call` does not carry
/// the funcptr as args[0]; the equivalent metadata lives on
/// [`CallControl`] under [`CallControl::mark_oopspec`] (the registry
/// `lib.rs`'s `analyze_pipeline_from_module_paths` populates from `#[oopspec(...)]`
/// attributes and static jit.* bindings).  The lookup goes through
/// [`CallControl::get_oopspec`] — same information as
/// `op.args[0].value._obj.oopspec`, different host vehicle.  The spec
/// string is split at `(` to extract the bare name, matching
/// upstream's `parse_oopspec` first step (`support.py
/// operation_name, args = ll_func.oopspec.split('(', 1)`).
///
/// `opargs = op.args[1:]`: upstream drops the funcptr at args[0] and
/// returns the trailing positional args, then `normalize_opargs`
/// permutes / injects constants according to the placeholder pattern
/// in the spec string.  Pyre's `OpKind::Call::args` already excludes
/// the funcptr (the target is carried in `target: CallTarget`).
///
/// Strict-parity port: when `CallControl::get_oopspec_argnames(target)`
/// returns `Some(argnames)`, invoke the full [`parse_oopspec`] +
/// [`normalize_opargs`] line-by-line port.  When `None`, fall back to
/// bare-name extraction + positional forwarding — pyre's `lib.rs` jit.*
/// bindings have no `(...)` pattern, so no argname lookup is needed.
///
/// Return type is `Vec<NormalizedArg>` (not `Vec<Variable>`): a slot
/// may be a passthrough `Pass(Variable)`, a `ConstInt(i64)` /
/// `ConstFloat(u64)` injection, or an original `op.args` `Constant`
/// (`NormalizedArg::Constant`). `jtransform.rs::handle_builtin_call`
/// mints fresh Variables for constant slots at the residual-call site.
///
/// `gc_identityhash` / `gc_id` arrive as [`OpKind::LoweredBlackholeOp`]
/// (`effect_graph_from_rtyped_helper`). The arms below delegate to
/// [`get_identityhash_oopspec`] / [`get_gcid_oopspec`], matching
/// `support.py decode_builtin_call`.
///
/// **Panics** when the call has no registered oopspec — upstream's
/// `parse_oopspec` raises `AttributeError` at `ll_func.oopspec` when
/// the wrapper carries no `oopspec` attribute.  Callers must only
/// invoke `decode_builtin_call` after the call has been classified
/// as a builtin (mirroring `jtransform.py` gating through
/// `handle_builtin_call`), at which point the oopspec attribute is
/// guaranteed by the `@oopspec` decorator that promoted the helper
/// to a builtin in the first place.
pub fn decode_builtin_call(
    op: &SpaceOperation,
    call_control: &CallControl,
) -> (String, Vec<NormalizedArg>) {
    match &op.kind {
        // `support.py:756-759`: op.opname == 'direct_call' → resolve via fnobj
        OpKind::Call { target, args, .. } => {
            let args = crate::model::call_arg_vars(args);
            let args: &[crate::flowspace::model::Variable] = &args;
            // `support.py decode_builtin_call fnobj = op.args[0].value._obj` →
            // `:759 get_call_oopspec_opargs(fnobj, opargs)` →
            // `:707 operation_name, args = ll_func.oopspec.split('(', 1)`.
            // Pyre's analogue: the spec string is registered on the
            // target via `mark_oopspec` (rlib/jit.py `@oopspec(spec)`
            // semantics); the bare name is the part before `(`.
            let spec = call_control.get_oopspec(target).unwrap_or_else(|| {
                panic!(
                    "decode_builtin_call: target {target:?} carries no \
                     oopspec registration.  Upstream `support.py:707 \
                     operation_name, args = ll_func.oopspec.split('(', 1)` \
                     raises `AttributeError` on the same condition.  \
                     Callers must classify the call as a builtin via \
                     `CallControl::call_kind` before invoking \
                     `decode_builtin_call`, mirroring \
                     `jtransform.py:484 handle_builtin_call`'s upstream gating.",
                )
            });
            // `support.py operation_name, args = ll_func.oopspec.split('(', 1)`
            // → `:726 get_call_oopspec_opargs` → `:727
            // oopspec, argtuple = parse_oopspec(fnobj)`.
            //
            // Strict-parity port: when the target's argnames are
            // registered (`CallControl::mark_oopspec_argnames`),
            // invoke the full [`parse_oopspec`] + [`normalize_opargs`]
            // pair.  When no argnames are registered (the dominant
            // case today — the `lib.rs` jit.* bindings are bare dotted
            // names with no `(...)` pattern, so argname info is not
            // needed), fall back to the bare-name split and forward
            // `args` positionally (wrapped in `NormalizedArg::Pass`).
            match call_control.get_oopspec_argnames(target) {
                Some(argnames) if spec.contains('(') => {
                    let argname_refs: Vec<&str> = argnames.iter().map(String::as_str).collect();
                    let (oopspec_name, argtuple) = parse_oopspec(&spec, &argname_refs);
                    let normalized = normalize_opargs(&argtuple, args);
                    (oopspec_name, normalized)
                }
                _ => {
                    // `support.py decode_builtin_call opargs = op.args[1:]`: pyre's
                    // `OpKind::Call::args` already excludes the funcptr
                    // so the positional args flow through directly,
                    // wrapped as `Pass(Variable)` for the uniform return
                    // shape — matches `normalize_opargs()`'s pass-through
                    // behaviour when no argnames metadata exists.
                    //
                    // A bare spec (`lib.rs` jit.* bindings overwrite the
                    // harvested `jit.isconstant(value)` to `jit.isconstant`)
                    // has no `(...)` pattern. `parse_oopspec` would return an
                    // empty argtuple, so leftover `oopspec_argnames` must not
                    // take this arm.
                    let oopspec_name = spec.split('(').next().unwrap_or(&spec).trim().to_string();
                    let opargs: Vec<NormalizedArg> = args
                        .iter()
                        .map(|var| NormalizedArg::Pass(var.clone()))
                        .collect();
                    (oopspec_name, opargs)
                }
            }
        }
        // `support.py decode_builtin_call`: `gc_identityhash` /
        // `gc_id` → `get_identityhash_oopspec` / `get_gcid_oopspec`.
        OpKind::LoweredBlackholeOp { opname, .. } if opname == "gc_identityhash" => {
            get_identityhash_oopspec(op)
        }
        OpKind::LoweredBlackholeOp { opname, .. } if opname == "gc_id" => get_gcid_oopspec(op),
        // `support.py decode_builtin_call`: `raise ValueError(op.opname)`
        _ => panic!(
            "decode_builtin_call: ValueError(op.opname) — upstream \
             `support.py:765 raise ValueError(op.opname)`.  Pyre OpKind \
             variant {:?} has no decode arm; if this is a newly emitted \
             op the corresponding `rewrite_op_<name>` must be ported and \
             an arm added here.",
            op.kind,
        ),
    }
}

/// `support.py get_identityhash_oopspec`: `('gc_identityhash', op.args)`.
pub fn get_identityhash_oopspec(op: &SpaceOperation) -> (String, Vec<NormalizedArg>) {
    (
        "gc_identityhash".to_string(),
        spaceop_args_as_normalized(op),
    )
}

/// `support.py get_gcid_oopspec`: `('gc_id', op.args)`.
pub fn get_gcid_oopspec(op: &SpaceOperation) -> (String, Vec<NormalizedArg>) {
    ("gc_id".to_string(), spaceop_args_as_normalized(op))
}

/// MixLevelHelperAnnotator.constfunc of `support.py` `_ll_1_gc_identityhash`
/// / `_ll_1_gc_id`. The helper body is the single llop
/// (`lltype.identityhash` / `llop.gc_id`). `canraise.py`
/// `RaiseAnalyzer.analyze_simple_operation` reads
/// `LL_OPERATIONS[op.opname].canraise`; `lloperation.py` `LLOp` with
/// `canmallocgc=True` adds `(MemoryError,)`, so `call.py` `_canraise`
/// answers `"mem"`.
///
/// `arg_lltype` is `v.concretetype` of the llop operand
/// (`builtin_func_for_spec` `args_s = [lltype_to_annotation(v) for v in
/// ll_args]`). Two pointer types therefore get two helper graphs.
pub fn gc_identity_helper_graph(
    helper_name: &str,
    llop: &str,
    arg_lltype: &LowLevelType,
) -> FunctionGraph {
    let mut graph = FunctionGraph::new(helper_name).with_source_identity(helper_name);
    let x = graph
        .push_op_var(
            graph.startblock,
            OpKind::Input {
                name: "x".into(),
                ty: ValueType::Ref(None),
                class_root: None,
                param: None,
            },
            true,
        )
        .expect("support.py _ll_1_gc_identityhash / _ll_1_gc_id takes one pointer");
    x.set_concretetype(Some(arg_lltype.clone()));
    let result = graph
        .push_op_var(
            graph.startblock,
            OpKind::LoweredBlackholeOp {
                opname: llop.to_string(),
                args: crate::model::call_args(vec![x]),
            },
            true,
        )
        .expect("support.py _ll_1_gc_identityhash / _ll_1_gc_id returns the llop result");
    FunctionGraph::set_concretetype_of_inline(&result, ConcreteType::Signed);
    graph.set_return(graph.startblock, Some(result));
    graph
}

/// `op.args` for a lowered llop (`OpKind::LoweredBlackholeOp`).
///
/// `support.py get_identityhash_oopspec` / `get_gcid_oopspec` return
/// `op.args` (Variables and Constants) unchanged. A Constant of any
/// type is `NormalizedArg::Constant` holding that Constant; it is
/// not dropped (`call_arg_vars`) and not rewritten as ConstInt /
/// ConstFloat (those arms are `normalize_opargs` literal injections).
fn spaceop_args_as_normalized(op: &SpaceOperation) -> Vec<NormalizedArg> {
    match &op.kind {
        OpKind::LoweredBlackholeOp { args, .. } => args
            .iter()
            .map(|arg| match arg {
                LinkArg::Value(var) => NormalizedArg::Pass(var.clone()),
                LinkArg::Const(c) => NormalizedArg::Constant(c.clone()),
            })
            .collect(),
        other => panic!(
            "get_identityhash_oopspec/get_gcid_oopspec: expected LoweredBlackholeOp, got {other:?}"
        ),
    }
}

/// `support.py class Index` — placeholder for a positional
/// arg.  `normalize_opargs` walks an `argtuple` and replaces each
/// `Index(n)` with `opargs[n]` (passthrough), while non-Index entries
/// become constant injections.  Pyre's pure-function port emits this
/// enum from [`parse_oopspec`].
#[derive(Debug, Clone, PartialEq)]
pub enum NormalizeSlot {
    /// `support.py argname2index[argname] = Index(n)` — positional
    /// passthrough.  `n` is the 0-based slot in the callee's
    /// argname list.
    Index(usize),
    /// `support.py argtuple = eval(args, argname2index)` — integer
    /// literal injection.  Upstream wraps as `Constant(obj,
    /// lltype.Signed)`.  Pyre uses this slot only for genuine
    /// `lltype.Signed`-tagged constants: integer literals parsed by
    /// [`parse_literal_slot`] hit this variant exclusively.  Char
    /// literals (`'a'`) panic in the parser per the comment on
    /// [`parse_literal_slot`] — RPython's `lltype.Char` has no
    /// pyre IR analogue and conflating it with `lltype.Signed`
    /// would be a deviation.
    ConstInt(i64),
    /// `support.py argtuple = eval(args, argname2index)` — float
    /// literal injection (e.g. `1.5`, `2.0e3`).  Upstream wraps as
    /// `Constant(obj, lltype.Float)`.  Stored as the f64 bit pattern
    /// to keep `PartialEq` / `Hash` derivable (`history.py:265
    /// ConstFloat.getfloatstorage`).
    ConstFloat(u64),
}

/// `support.py normalize_opargs` return-shape.
///
/// Upstream returns a list where each entry is either an existing
/// `Variable` / `Constant` (`opargs[obj.n]`) or a fresh
/// `Constant(obj, lltype.typeOf(obj))`.  Pyre splits the cases
/// into a discriminated enum so callers (`decode_builtin_call` and
/// downstream) can decide how to materialise constants — pyre's
/// injected literals are `OpKind::ConstInt` SSA ops whose creation
/// needs graph-builder access at the callsite; an original `op.args`
/// Constant is held as-is.
#[derive(Debug, Clone, PartialEq)]
pub enum NormalizedArg {
    /// `support.py result.append(opargs[obj.n])` — pass an
    /// existing `Variable` through verbatim (upstream `Hlvalue::Variable`
    /// at `flowspace/model.py` identity).
    Pass(crate::flowspace::model::Variable),
    /// `support.py result.append(opargs[obj.n])` when `opargs[n]` is a
    /// Constant; also `get_identityhash_oopspec` / `get_gcid_oopspec`
    /// returning `op.args` Constants unchanged.
    Constant(crate::flowspace::model::Constant),
    /// `support.py result.append(Constant(obj, lltype.Signed))`
    /// — caller materialises an `OpKind::ConstInt(v)` op carrying
    /// this value.
    ConstInt(i64),
    /// `support.py result.append(Constant(obj, lltype.Float))`
    /// — caller materialises an `OpKind::ConstFloat(bits)` op
    /// carrying this value (`bits` is the f64 bit pattern).
    ConstFloat(u64),
}

/// `support.py parse_oopspec(fnobj)` — pure-function port.
///
/// ```python
/// def parse_oopspec(fnobj):
///     FUNCTYPE = lltype.typeOf(fnobj)
///     ll_func = fnobj._callable
///     nb_args = len(FUNCTYPE.ARGS)
///     argnames = ll_func.__code__.co_varnames[:nb_args]
///     # parse the oopspec and fill in the arguments
///     operation_name, args = ll_func.oopspec.split('(', 1)
///     assert args.endswith(')')
///     args = args[:-1] + ','     # trailing comma to force tuple syntax
///     if args.strip() == ',':
///         args = '()'
///     nb_args = len(argnames)
///     argname2index = dict(zip(argnames, [Index(n) for n in range(nb_args)]))
///     argtuple = eval(args, argname2index)
///     return operation_name, argtuple
/// ```
///
/// Pyre's port takes `spec` (the `ll_func.oopspec` string registered
/// via `mark_oopspec`) and `argnames` (the callee's positional parameter
/// names, registered via `mark_oopspec_argnames`) and returns
/// `(operation_name, argtuple)` matching the upstream 2-tuple.
///
/// **Deviation** vs upstream `eval(args, argname2index)`:
/// the inner expression is parsed by a narrow comma-split + per-slot
/// literal recogniser ([`parse_literal_slot`]), NOT by a full Python
/// `eval`.  The slots pyre recognises are exactly:
///   - identifier (resolves to `Index(n)`),
///   - integer literal,
///   - float literal containing `.`, `e`, or `E` (`1.5`, `2.0e3`).
///
/// Every other slot form upstream's `eval` would accept panics here:
/// char literals (`'a'`, `'\n'`, `'\x41'`), string literals
/// (`'foo'`), nested-tuple expressions, arithmetic / boolean sub-
/// expressions, and any other Python expression.  All current
/// upstream `@oopspec(...)` decorations under `rpython/` use only
/// identifier / integer / float literals (`grep -rn "@oopspec" rpython/`
/// found zero `'<char>'` slot patterns); broaden the recogniser only
/// when a real upstream decoration introduces a new slot kind, and
/// at that point port the matching `NormalizeSlot::ConstChar(u8)` /
/// `ConstStr(String)` variant + matching `OpKind::ConstChar` /
/// `OpKind::ConstStr` materialisation so the constant carries the
/// upstream `lltype.Char` / `lltype.Ptr(STR)` tag — speculative
/// `ConstInt(byte)` fallback is NOT acceptable strict-parity
/// because `lltype.Char` ≠ `lltype.Signed`.
///
/// The spec-has-no-`(` case (a structural divergence from upstream's
/// `.split('(', 1)` which would raise ValueError) returns an empty
/// `argtuple` with the bare spec as `operation_name`.  This handles
/// pyre's `lib.rs` jit.* bare-name registrations gracefully.
pub fn parse_oopspec(spec: &str, argnames: &[&str]) -> (String, Vec<NormalizeSlot>) {
    // `support.py operation_name, args = ll_func.oopspec.split('(', 1)`
    let (operation_name, args_part) = match spec.split_once('(') {
        Some((name, rest)) => (name.trim().to_string(), rest),
        None => return (spec.trim().to_string(), Vec::new()),
    };
    // `support.py assert args.endswith(')')`
    let inner = match args_part.strip_suffix(')') {
        Some(stripped) => stripped,
        None => panic!(
            "parse_oopspec: spec {spec:?} is missing the closing `)`.  \
             Upstream `support.py:708` asserts `args.endswith(')')`."
        ),
    };
    // `support.py args = args[:-1] + ','` — trailing-comma tuple syntax.
    // `support.py:710-711 if args.strip() == ',': args = '()'`
    let trimmed = inner.trim();
    if trimmed.is_empty() {
        return (operation_name, Vec::new());
    }
    // `support.py nb_args = len(argnames)`
    // `support.py argname2index = dict(zip(argnames, [Index(n) for n in range(nb_args)]))`
    let argname2index: std::collections::HashMap<&str, usize> = argnames
        .iter()
        .enumerate()
        .map(|(n, name)| (*name, n))
        .collect();
    // `support.py argtuple = eval(args, argname2index)`
    //
    // Pyre's narrow expression parser: comma-split, then per-slot
    // resolve as identifier (→ `Index(n)`) or Python literal.  Empty
    // slots (e.g. `"foo(x,)"` after the trailing-comma append from
    // upstream :709) are ignored — they mirror the Python tuple
    // syntax that lets `(x,)` produce a 1-tuple.
    let argtuple: Vec<NormalizeSlot> = trimmed
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| parse_literal_slot(s, &argname2index, spec, argnames))
        .collect();
    (operation_name, argtuple)
}

/// Per-slot resolver for `parse_oopspec` — mirrors the
/// `argname2index`-backed `eval` resolution one cell at a time.
///
/// Resolution order matches Python literal precedence:
///   - bound identifier (`argname2index[s]`) → `Index(n)`
///   - integer literal → `ConstInt(i64)`
///   - float literal (contains `.`, `e`, or `E`) → `ConstFloat(bits)`
///   - anything else → panic.  Notably **char literals** (`'a'`,
///     `'\n'`, `'\x41'`) panic here even though upstream `eval`
///     accepts them: RPython tags such constants `lltype.Char`,
///     which has no `ConcreteType` variant in pyre — the
///     `Constant('a', lltype.Char)` ≠ `Constant(97, lltype.Signed)`
///     identity is load-bearing for descr-typed dispatch, and a
///     `ConstInt(byte)` fallback would be a speculative deviation
///     with no upstream basis in the current `rpython/` source.
fn parse_literal_slot(
    s: &str,
    argname2index: &std::collections::HashMap<&str, usize>,
    spec: &str,
    argnames: &[&str],
) -> NormalizeSlot {
    if let Some(n) = argname2index.get(s) {
        return NormalizeSlot::Index(*n);
    }
    // Integer literal — must be tried before float because `"42"`
    // parses successfully both as `i64` and `f64`, and `Constant(42,
    // lltype.typeOf(42))` upstream yields `lltype.Signed` not Float.
    if let Ok(n) = s.parse::<i64>() {
        return NormalizeSlot::ConstInt(n);
    }
    // Float literal — `1.5`, `2.0e3`, `.5`, `inf`, etc.
    if (s.contains('.') || s.contains('e') || s.contains('E'))
        && let Ok(f) = s.parse::<f64>()
    {
        return NormalizeSlot::ConstFloat(f.to_bits());
    }
    panic!(
        "parse_oopspec: slot {s:?} in spec {spec:?} is neither a known argname \
         (one of {argnames:?}) nor a supported literal (int / float).  \
         Upstream `support.py:714 eval(args, argname2index)` would additionally \
         accept char literals (`lltype.Char`), string literals (`lltype.Ptr(STR)`), \
         and nested-tuple literals.  Pyre has no `ConcreteType` variant for any \
         of those, so a faithful port requires landing the matching variant \
         (`NormalizeSlot::ConstChar` / `ConstStr` / ...) + materialisation site \
         at `jtransform.rs::handle_builtin_call` BEFORE the upstream `@oopspec(...)` \
         decoration that needs it can be honoured.  Speculative `ConstInt(byte)` \
         fallbacks for char literals are NOT strict parity — `lltype.Char` ≠ \
         `lltype.Signed`."
    );
}

/// `support.py normalize_opargs(argtuple, opargs)` — pure-function port.
///
/// ```python
/// def normalize_opargs(argtuple, opargs):
///     result = []
///     for obj in argtuple:
///         if isinstance(obj, Index):
///             result.append(opargs[obj.n])
///         else:
///             result.append(Constant(obj, lltype.typeOf(obj)))
///     return result
/// ```
///
/// Pyre's [`NormalizedArg`] enum splits the two cases so the caller can
/// decide how to materialise the constant injection (pyre's constants
/// are `OpKind::ConstInt` SSA ops whose creation needs graph-builder
/// access at the residual-call callsite, not here).
pub fn normalize_opargs(
    argtuple: &[NormalizeSlot],
    opargs: &[crate::flowspace::model::Variable],
) -> Vec<NormalizedArg> {
    argtuple
        .iter()
        .map(|slot| match slot {
            // `support.py if isinstance(obj, Index):
            //                        result.append(opargs[obj.n])`
            NormalizeSlot::Index(n) => NormalizedArg::Pass(opargs[*n].clone()),
            // `support.py else: result.append(Constant(obj, lltype.typeOf(obj)))`
            // — one branch per lltype Constant flavour.
            NormalizeSlot::ConstInt(v) => NormalizedArg::ConstInt(*v),
            NormalizeSlot::ConstFloat(bits) => NormalizedArg::ConstFloat(*bits),
        })
        .collect()
}

/// `support.py:782-794 need_result_type` flag.
///
/// In upstream this is an attribute set on the wrapper function
/// (e.g. `LLtypeHelpers._ll_1_dict_keys.need_result_type = True` or
/// `= 'exact'`).  Pyre cannot read attributes off a function pointer,
/// so the flag is co-registered alongside the fnaddr when the host
/// has a helper that needs it.  The discriminator is:
///
/// * [`NeedResultType::No`] — `getattr(impl, 'need_result_type', False)` is False.
/// * [`NeedResultType::Approx`] — flag is truthy and not exactly `'exact'`
///   (upstream `:786 if impl.need_result_type != 'exact': ll_restype = ll_restype.TO`).
/// * [`NeedResultType::Exact`] — flag is exactly `'exact'`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NeedResultType {
    No,
    Approx,
    Exact,
}

/// `support.py builtin_func_for_spec` cache key tuple
/// (`(oopspec_name, tuple(ll_args), ll_res, extrakey)`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BuiltinFuncSpecCacheKey {
    pub oopspec_name: String,
    pub ll_args: Vec<Type>,
    pub ll_res: Type,
    pub extrakey: Option<String>,
    /// Real `ll_args` cells (`support.py builtin_func_for_spec` keys on
    /// `tuple(ll_args)`). Empty when the caller has no richer lltype tuple.
    /// Distinguishes `Ptr(STR)` from `Ptr(UNICODE)` where the erased ABI
    /// `Type`s coincide, and function-pointer / same-named struct cells
    /// that share a `lltype_nameof` label.
    pub ll_arg_lltypes: Vec<LowLevelType>,
}

/// `support.py builtin_func_for_spec` return value.
///
/// Upstream returns the 2-tuple `(c_func, LIST_OR_DICT)` where `c_func`
/// is a `Constant` whose `.value._obj` is a `_ptr` carrying both the
/// translated graph and the function pointer.  Pyre's analog surfaces:
///
/// * [`Self::impl_name`] — canonical `_ll_<n>_<name>` identifier produced
///   by [`setup_extra_builtin`].  Mirrors upstream's `impl.func_name`
///   (the wrapper looked up from `globals()` / `LLtypeHelpers`).
/// * [`Self::fnaddr`] — host-bound `extern "C"` function pointer
///   resolved through `setup_extra_builtin` (which panics if no
///   registration exists, mirroring `support.py:687-690` raise).
/// * [`Self::list_or_dict`] — the LIST_OR_DICT discriminator from
///   `support.py:776-779`.
/// * [`Self::need_result_type`] — `need_result_type` side-channel
///   attribute (`support.py:782-794`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuiltinFuncSpec {
    pub impl_name: String,
    pub oopspec_name: String,
    pub ll_args: Vec<Type>,
    pub ll_res: Type,
    pub list_or_dict: Type,
    pub fnaddr: i64,
    pub need_result_type: NeedResultType,
}

/// `support.py:683-693 setup_extra_builtin(rtyper, oopspec_name, nb_args, extra=None)`.
///
/// Line-by-line port.  The upstream Python:
///
/// ```python
/// def setup_extra_builtin(rtyper, oopspec_name, nb_args, extra=None):
///     name = '_ll_%d_%s' % (nb_args, oopspec_name.replace('.', '_'))
///     if extra is not None:
///         name = 'build' + name
///     try:
///         wrapper = globals()[name]
///     except KeyError:
///         wrapper = getattr(LLtypeHelpers, name).im_func
///     if extra is not None:
///         wrapper = wrapper(*extra)
///     return wrapper
/// ```
///
/// Pyre returns the `(canonical_name, fnaddr, need_result_type)` triple
/// because the `wrapper` upstream concept (a Python function object
/// carrying both an address and a `.need_result_type` attribute) does
/// not exist in Rust — those two pieces of data have to be surfaced
/// explicitly.
///
/// Resolution: pyre helpers are registered through
/// `register_function_fnaddr(CallPath::from_segments([canonical_name]))`
/// before the codewriter pipeline starts; this function reads that
/// registry.  The KeyError / `getattr(LLtypeHelpers, name).im_func`
/// fallback upstream walks two namespaces (module globals + class
/// dict); pyre's namespace is flat so a single lookup suffices.
///
/// **Panics** when the host has not registered a fnaddr under the
/// canonical name.  This mirrors `support.py:687-690` which raises
/// `AttributeError` from `getattr(LLtypeHelpers, name).im_func` when
/// both `globals()[name]` and `LLtypeHelpers.<name>` lookups fail.
/// Upstream never observes this raise in practice because every
/// helper named in `support.py` exists; pyre's host equivalents
/// (`pyre-interpreter::jit_trace_fnaddrs`) MUST register the
/// canonical name for any helper the codewriter pipeline asks for.
/// The strict panic is what lets `setup_extra_builtin` act as a
/// helper-existence invariant; weaker forms (returning `None`)
/// would let unbound helpers flow silently into placeholder fnaddrs
/// downstream and mask real wiring gaps.
pub fn setup_extra_builtin(
    call_control: Option<&CallControl>,
    oopspec_name: &str,
    nb_args: usize,
    extra: Option<&[String]>,
    extrakey: Option<&str>,
    ll_arg_types: Option<&[LowLevelType]>,
) -> (String, i64, NeedResultType) {
    // `support.py:684`: name = '_ll_%d_%s' % (nb_args, oopspec_name.replace('.', '_'))
    let mut name = format!("_ll_{}_{}", nb_args, oopspec_name.replace('.', "_"));
    // `support.py`: if extra is not None: name = 'build' + name
    if extra.is_some() {
        name = format!("build{}", name);
    }
    // `annlowlevel.py LowLevelAnnotatorPolicy.default_specialize` labels
    // the mix-level graph `name__<argtypes>`. When the caller supplies
    // the real lltype tuple, resolve that specialized leaf so STR and
    // UNICODE do not share a host fnaddr.
    if let Some(types) = ll_arg_types {
        name = specialized_helper_leaf(&name, types);
    }
    // `support.py:687-690`:
    //   try:
    //       wrapper = globals()[name]
    //   except KeyError:
    //       wrapper = getattr(LLtypeHelpers, name).im_func
    //
    // Pyre's flat namespace lookup against the host-registered fnaddr
    // table.  An unregistered canonical name is a wiring bug —
    // upstream would raise `AttributeError` at the inner `getattr`
    // (the `im_func` attribute access on a missing class attribute);
    // pyre panics so the same failure surfaces loudly at codewriter
    // setup time instead of corrupting silently.
    let cc = call_control.expect(
        "setup_extra_builtin: call_control is required for a strict lookup; \
         upstream `support.py:687-690` resolves the wrapper through the rtyper-bound \
         `LLtypeHelpers` namespace, which pyre exposes via `CallControl::lookup_function_fnaddr`.",
    );
    // `support.py`: if extra is not None: wrapper = wrapper(*extra)
    //
    // Upstream calls the resolved wrapper as a Python factory to
    // produce the specialized helper.  Pyre cannot run a Rust
    // function pointer as a factory (no runtime codegen, no
    // annotator to drive specialisation); hosts pre-register the
    // specialised fnaddr per `(canonical_name, extrakey)` pair via
    // [`CallControl::register_builtin_factory`], and the lookup
    // happens BEFORE the generic `lookup_function_fnaddr` fallback
    // so the specialised binding wins.  When `extra.is_some()` and
    // no factory specialisation is registered, the fallback still
    // tries the build-prefixed canonical name (matching upstream's
    // KeyError-then-getattr two-step structure), letting a host that
    // pre-builds a single specialisation register under the same
    // canonical key without paying for the factory-registry layer.
    let factory_hit = match (extra, extrakey) {
        (Some(_), Some(k)) => cc.lookup_builtin_factory(&name, k),
        // `support.py assert (extra is None) == (extrakey is None)`
        // is checked at the `builtin_func_for_spec` boundary; both
        // None here means the upstream `wrapper(*extra)` step is
        // skipped, and both Some without a registered factory falls
        // through to the canonical-name lookup below.
        _ => None,
    };
    let fnaddr = factory_hit.unwrap_or_else(|| {
        let canonical = CallPath::from_segments([name.as_str()]);
        cc.lookup_function_fnaddr(&canonical).unwrap_or_else(|| {
            panic!(
                "setup_extra_builtin: canonical helper `{name}` is not registered. \
                 Upstream `support.py:687-690` raises `AttributeError` at \
                 `getattr(LLtypeHelpers, name).im_func` when both `globals()[name]` \
                 and `LLtypeHelpers.<name>` lookups fail.  Pyre's host \
                 (`pyre-interpreter::jit_trace_fnaddrs` or equivalent) must register \
                 this helper under that exact canonical name before the codewriter \
                 pipeline invokes `builtin_func_for_spec({oopspec_name:?}, ...)`.",
            )
        })
    });
    // `need_result_type`: upstream reads `getattr(impl, 'need_result_type', False)`.
    // Pyre cannot reach into a function pointer; the flag is co-registered
    // through `CallControl::lookup_need_result_type` against the same
    // canonical name.  Unregistered canonical names default to
    // `NeedResultType::No`, matching `getattr(..., 'need_result_type', False)`'s
    // missing-attribute fallback.
    let need_result_type = cc
        .lookup_need_result_type(&name)
        .unwrap_or(NeedResultType::No);
    // `support.py:693`: return wrapper
    (name, fnaddr, need_result_type)
}

/// `support.py:767-808 builtin_func_for_spec(rtyper, oopspec_name, ll_args, ll_res, extra=None, extrakey=None)`.
///
/// Line-by-line port.  Upstream Python:
///
/// ```python
/// def builtin_func_for_spec(rtyper, oopspec_name, ll_args, ll_res,
///                           extra=None, extrakey=None):
///     assert (extra is None) == (extrakey is None)
///     key = (oopspec_name, tuple(ll_args), ll_res, extrakey)
///     try:
///         return rtyper._builtin_func_for_spec_cache[key]
///     except (KeyError, AttributeError):
///         pass
///     args_s = [lltype_to_annotation(v) for v in ll_args]
///     if '.' not in oopspec_name:    # 'newxxx' operations
///         LIST_OR_DICT = ll_res
///     else:
///         LIST_OR_DICT = ll_args[0]
///     s_result = lltype_to_annotation(ll_res)
///     impl = setup_extra_builtin(rtyper, oopspec_name, len(args_s), extra)
///     if getattr(impl, 'need_result_type', False):
///         ...                       # prepend SomePBC([desc]) to args_s
///     if hasattr(rtyper, 'annotator'):  # regular case
///         mixlevelann = MixLevelHelperAnnotator(rtyper)
///         c_func = mixlevelann.constfunc(impl, args_s, s_result)
///         mixlevelann.finish()
///     else:
///         # for testing only
///         c_func = Constant(oopspec_name,
///                           lltype.Ptr(lltype.FuncType(ll_args, ll_res)))
///     if not hasattr(rtyper, '_builtin_func_for_spec_cache'):
///         rtyper._builtin_func_for_spec_cache = {}
///     rtyper._builtin_func_for_spec_cache[key] = (c_func, LIST_OR_DICT)
///     return c_func, LIST_OR_DICT
/// ```
///
/// Pyre's `call_control` is the `rtyper` analog: it owns the
/// persistent fnaddr registry and the
/// `_builtin_func_for_spec_cache`.
///
/// **Caveat re: `call_control=None`**: upstream's testing-only
/// branch (`support.py:800-803`) does not need an annotator — it
/// constructs a placeholder `Constant(oopspec_name,
/// Ptr(FuncType(...)))` whose only consumer is the test that
/// inspects the spec name + arg types.  Pyre's structural divergence:
/// `setup_extra_builtin` always needs `call_control` for the strict
/// fnaddr lookup (`support.py globals()[name]` /
/// `LLtypeHelpers.<name>.im_func` maps to
/// `CallControl::lookup_function_fnaddr` in pyre, and no Rust analog
/// of the symbolic Python identifier exists without a registry).
/// `setup_extra_builtin(None, ...)` therefore **panics** at the
/// `expect()` site, NOT returning a stub — current pyre callers
/// always supply a real `&CallControl`.  When a testing-only path
/// appears, port the upstream stub by returning `(canonical_name,
/// symbolic_fnaddr_for_path(...), NeedResultType::No)` from
/// `setup_extra_builtin` and having `builtin_func_for_spec` skip the
/// cache write (already handled).
pub fn builtin_func_for_spec(
    call_control: Option<&CallControl>,
    oopspec_name: &str,
    ll_args: &[Type],
    ll_res: Type,
    extra: Option<&[String]>,
    extrakey: Option<&str>,
    ll_arg_types: Option<&[LowLevelType]>,
) -> BuiltinFuncSpec {
    // `support.py`: assert (extra is None) == (extrakey is None).
    // The workspace defines no `[profile.release]`, so `debug_assertions`
    // is off in the profile that actually runs the codewriter (the
    // `pyre-jit-trace` build script) — a `debug_assert_eq!` here would be
    // compiled out of every shipping build, unlike the sibling
    // `support.py:708` port below, which panics unconditionally.
    assert_eq!(
        extra.is_none(),
        extrakey.is_none(),
        "support.py:769 — extra and extrakey must be supplied together",
    );

    // `support.py builtin_func_for_spec`: key = (oopspec_name, tuple(ll_args), ll_res, extrakey).
    let ll_arg_lltypes = match ll_arg_types {
        Some(types) => types.to_vec(),
        None => Vec::new(),
    };
    let key = BuiltinFuncSpecCacheKey {
        oopspec_name: oopspec_name.to_string(),
        ll_args: ll_args.to_vec(),
        ll_res,
        extrakey: extrakey.map(String::from),
        ll_arg_lltypes,
    };

    // `support.py:771-774`: try: return rtyper._builtin_func_for_spec_cache[key]
    //                       except (KeyError, AttributeError): pass
    if let Some(cc) = call_control
        && let Some(cached) = cc.lookup_builtin_func_for_spec_cache(&key)
    {
        return cached;
    }

    // `support.py:775`: args_s = [lltype_to_annotation(v) for v in ll_args]
    //
    // Pyre has no annotator; `ll_args` are carried verbatim through
    // the returned spec.  Upstream's `args_s` is consumed by
    // `mixlevelann.constfunc(impl, args_s, s_result)`, which has no
    // Rust counterpart.

    // `support.py:776-779`: LIST_OR_DICT discriminator.
    let list_or_dict = if !oopspec_name.contains('.') {
        // 'newxxx' operations
        ll_res
    } else {
        // dotted name (list / dict family, ll_math.*)
        debug_assert!(
            !ll_args.is_empty(),
            "support.py:779 — dotted oopspec name `{oopspec_name}` requires ll_args[0]",
        );
        ll_args[0]
    };

    // `support.py:780`: s_result = lltype_to_annotation(ll_res)
    // (no annotator surface in pyre; `ll_res` flows verbatim into the
    // returned spec)

    // `support.py:781`: impl = setup_extra_builtin(rtyper, oopspec_name, len(args_s), extra)
    //
    // `extrakey` is threaded as well so the factory-registry lookup
    // (`wrapper(*extra)` analog) can pick the right specialised
    // fnaddr — upstream's wrapper is invoked with `extra` itself, and
    // pyre's analog uses the host-supplied `extrakey` as the
    // matching cache discriminator.
    let (impl_name, fnaddr, need_result_type) = setup_extra_builtin(
        call_control,
        oopspec_name,
        ll_args.len(),
        extra,
        extrakey,
        ll_arg_types,
    );

    // `support.py:782-794`: if getattr(impl, 'need_result_type', False):
    //                           if hasattr(rtyper, 'annotator'):
    //                               bk = rtyper.annotator.bookkeeper
    //                               ll_restype = ll_res
    //                               if impl.need_result_type != 'exact':
    //                                   ll_restype = ll_restype.TO
    //                               desc = bk.getdesc(ll_restype)
    //                           else:
    //                               class TestingDesc(object): ...
    //                               desc = TestingDesc()
    //                           args_s.insert(0, annmodel.SomePBC([desc]))
    //
    // The SomePBC prepended on `args_s` is annotator-only state: it
    // tells the annotator that the wrapper's first argument is a
    // pointer-to-type constant.  Pyre carries the same information on
    // the returned spec via `need_result_type`; downstream residual-call
    // emitters that handle `Approx` / `Exact` are responsible for
    // prepending the type-tag arg when materialising the call.  No
    // INLINE_CALLS_TO entry sets the flag, so this arm is structural
    // until the dict-iter helpers land.
    let _ = need_result_type;

    // `support.py:796-803`: c_func construction.
    //   if hasattr(rtyper, 'annotator'):   # regular case
    //       mixlevelann = MixLevelHelperAnnotator(rtyper)
    //       c_func = mixlevelann.constfunc(impl, args_s, s_result)
    //       mixlevelann.finish()
    //   else:                              # for testing only
    //       c_func = Constant(oopspec_name,
    //                         lltype.Ptr(lltype.FuncType(ll_args, ll_res)))
    //
    // Pyre always lands on the regular case: `setup_extra_builtin`
    // above resolved the host-bound `fnaddr`, which mirrors what
    // upstream's `mixlevelann.constfunc` materialises (the function
    // pointer half of the resulting Constant).  The testing-only
    // upstream branch (`Constant(oopspec_name, lltype.Ptr(...))` with
    // no real graph behind it) corresponds to a deliberate
    // host-config decision pyre does not exercise — the strict
    // panic in `setup_extra_builtin` prevents reaching this point
    // with an unbound helper.  No separate graph materialisation
    // happens because pyre cannot run the RPython annotator over a
    // Rust impl; hosts that want the BFS to look inside the helper
    // additionally call `register_function_graph` against the same
    // canonical `CallPath`.
    let spec = BuiltinFuncSpec {
        impl_name,
        oopspec_name: oopspec_name.to_string(),
        ll_args: ll_args.to_vec(),
        ll_res,
        list_or_dict,
        fnaddr,
        need_result_type,
    };

    // `support.py:805-807`: if not hasattr(rtyper, '_builtin_func_for_spec_cache'):
    //                           rtyper._builtin_func_for_spec_cache = {}
    //                       rtyper._builtin_func_for_spec_cache[key] = (c_func, LIST_OR_DICT)
    //
    // Pyre's cache lives on `CallControl` and is unconditionally
    // initialised at construction time (no `hasattr` guard needed —
    // the field is always present).  Cache writes happen behind a
    // `RefCell` so the read-only `call_control: Option<&CallControl>`
    // signature stays parity with upstream's `rtyper` parameter shape.
    if let Some(cc) = call_control {
        cc.cache_builtin_func_for_spec(key, spec.clone());
    }

    // `support.py:809`: return c_func, LIST_OR_DICT
    spec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_vars_preserves_declaration_order_while_any_type_is_unknown() {
        let mut graph = FunctionGraph::new("unknown_sort");
        let unresolved = graph.alloc_value_var_with_type(ConcreteType::Unknown);
        let integer = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let reference = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let declared = vec![unresolved, integer, reference];
        assert_eq!(sort_vars(&declared), declared);
    }

    #[test]
    fn sort_vars_orders_fully_typed_register_banks() {
        let mut graph = FunctionGraph::new("typed_sort");
        let reference = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let float = graph.alloc_value_var_with_type(ConcreteType::Float);
        let integer = graph.alloc_value_var_with_type(ConcreteType::Signed);
        assert_eq!(
            sort_vars(&[reference.clone(), float.clone(), integer.clone()]),
            vec![integer, reference, float]
        );
    }

    #[test]
    fn inline_calls_to_matches_upstream_four_entries() {
        // `support.py inline_calls_to` parity — exactly the four
        // upstream entries, in upstream order.  `find_all_graphs_bfs`
        // seeds all four when their bodies are registered.
        assert_eq!(INLINE_CALLS_TO.len(), 4);
        assert_eq!(INLINE_CALLS_TO[0].0, "int_abs");
        assert_eq!(INLINE_CALLS_TO[0].1, &[Type::Int]);
        assert_eq!(INLINE_CALLS_TO[0].2, Type::Int);
        assert_eq!(INLINE_CALLS_TO[1].0, "int_floordiv");
        assert_eq!(INLINE_CALLS_TO[1].1, &[Type::Int, Type::Int]);
        assert_eq!(INLINE_CALLS_TO[1].2, Type::Int);
        assert_eq!(INLINE_CALLS_TO[2].0, "int_mod");
        assert_eq!(INLINE_CALLS_TO[2].1, &[Type::Int, Type::Int]);
        assert_eq!(INLINE_CALLS_TO[2].2, Type::Int);
        assert_eq!(INLINE_CALLS_TO[3].0, "ll_math.ll_math_sqrt");
        assert_eq!(INLINE_CALLS_TO[3].1, &[Type::Float]);
        assert_eq!(INLINE_CALLS_TO[3].2, Type::Float);
    }

    #[test]
    fn setup_extra_builtin_renders_canonical_name() {
        // `support.py name = '_ll_%d_%s' % (nb_args, oopspec_name.replace('.', '_'))`.
        // Register stub fnaddrs so the strict-panic resolution succeeds —
        // the test is purely about the name template, not the lookup.
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_2_int_mod"]), 1);
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_1_int_abs"]), 2);
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_1_ll_math_ll_math_sqrt"]), 3);
        let (name, _, _) = setup_extra_builtin(Some(&cc), "int_mod", 2, None, None, None);
        assert_eq!(name, "_ll_2_int_mod");
        let (name, _, _) = setup_extra_builtin(Some(&cc), "int_abs", 1, None, None, None);
        assert_eq!(name, "_ll_1_int_abs");
        let (name, _, _) =
            setup_extra_builtin(Some(&cc), "ll_math.ll_math_sqrt", 1, None, None, None);
        // `.` → `_` per `support.py .replace('.', '_')`
        assert_eq!(name, "_ll_1_ll_math_ll_math_sqrt");
    }

    #[test]
    fn setup_extra_builtin_prepends_build_when_extra_supplied() {
        // `support.py if extra is not None: name = 'build' + name`
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["build_ll_0_dict_make"]), 1);
        let extra: Vec<String> = vec!["foo".to_string()];
        let (name, _, _) =
            setup_extra_builtin(Some(&cc), "dict_make", 0, Some(&extra), Some("foo"), None);
        assert_eq!(name, "build_ll_0_dict_make");
    }

    #[test]
    fn setup_extra_builtin_resolves_host_registered_fnaddr() {
        let mut cc = CallControl::new();
        // Host registers under the canonical `_ll_<n>_<name>` form per
        // `support.py:684` template.
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_2_int_mod"]), 0xdead_beef);
        let (_, fnaddr, _) = setup_extra_builtin(Some(&cc), "int_mod", 2, None, None, None);
        assert_eq!(fnaddr, 0xdead_beef);
    }

    #[test]
    #[should_panic(expected = "canonical helper `_ll_2_int_mod` is not registered")]
    fn setup_extra_builtin_panics_when_canonical_unregistered() {
        // `support.py`: when both `globals()[name]` and
        // `getattr(LLtypeHelpers, name).im_func` lookups miss, RPython
        // raises `AttributeError`.  Pyre mirrors the raise via panic so
        // missing wiring surfaces loudly at setup time.
        let cc = CallControl::new();
        let _ = setup_extra_builtin(Some(&cc), "int_mod", 2, None, None, None);
    }

    #[test]
    fn setup_extra_builtin_reads_need_result_type_registry() {
        // `support.py`: `getattr(impl, 'need_result_type', False)`.
        // Pyre's host registers the flag against the canonical name; the
        // setup_extra_builtin lookup must observe it.
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_1_dict_keys"]), 0x44);
        cc.register_need_result_type("_ll_1_dict_keys", NeedResultType::Approx);
        let (_, _, ty) = setup_extra_builtin(Some(&cc), "dict_keys", 1, None, None, None);
        assert_eq!(ty, NeedResultType::Approx);
    }

    #[test]
    fn setup_extra_builtin_uses_factory_registry_when_extra_supplied() {
        // `support.py wrapper = wrapper(*extra)`: pyre's
        // factory registry returns the specialised fnaddr that the
        // host pre-built for `(canonical_name, extrakey)`.  The
        // generic `build_ll_2_dict_iter` canonical-name fallback is
        // intentionally bound to a different address so the test
        // distinguishes which path won — the factory match must
        // shadow the fallback.
        const FALLBACK: i64 = 0xfa11_bac1;
        const SPECIAL: i64 = 0xcafe_5e11;
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["build_ll_2_dict_iter"]), FALLBACK);
        cc.register_builtin_factory("build_ll_2_dict_iter", "Ptr(STR)", SPECIAL);
        let extra: Vec<String> = vec!["Ptr(STR)".to_string()];
        let (_, fnaddr, _) = setup_extra_builtin(
            Some(&cc),
            "dict_iter",
            2,
            Some(&extra),
            Some("Ptr(STR)"),
            None,
        );
        assert_eq!(fnaddr, SPECIAL);
    }

    #[test]
    fn setup_extra_builtin_factory_falls_back_to_canonical_when_unregistered() {
        // `support.py:691-692` after the wrapper itself is found via
        // `globals()[name]`: pyre falls back to the generic
        // canonical-name fnaddr when no `(canonical, extrakey)`
        // specialisation is registered, matching the pre-factory
        // workaround pattern.
        const FALLBACK: i64 = 0xfa11_bac1;
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["build_ll_2_dict_iter"]), FALLBACK);
        let extra: Vec<String> = vec!["Ptr(STR)".to_string()];
        let (_, fnaddr, _) = setup_extra_builtin(
            Some(&cc),
            "dict_iter",
            2,
            Some(&extra),
            Some("Ptr(STR)"),
            None,
        );
        assert_eq!(fnaddr, FALLBACK);
    }

    #[test]
    fn builtin_func_for_spec_no_dot_uses_ll_res_as_list_or_dict() {
        // `support.py:776-777`: if '.' not in oopspec_name: LIST_OR_DICT = ll_res
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_1_int_abs"]), 0x11);
        let spec = builtin_func_for_spec(
            Some(&cc),
            "int_abs",
            &[Type::Int],
            Type::Int,
            None,
            None,
            None,
        );
        assert_eq!(spec.oopspec_name, "int_abs");
        assert_eq!(spec.impl_name, "_ll_1_int_abs");
        assert_eq!(spec.ll_args, &[Type::Int]);
        assert_eq!(spec.ll_res, Type::Int);
        assert_eq!(spec.list_or_dict, Type::Int);
        assert_eq!(spec.fnaddr, 0x11);
        assert_eq!(spec.need_result_type, NeedResultType::No);
    }

    #[test]
    fn builtin_func_for_spec_dotted_name_uses_first_arg_as_list_or_dict() {
        // `support.py:778-779`: dotted name → LIST_OR_DICT = ll_args[0]
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(
            CallPath::from_segments(["_ll_1_ll_math_ll_math_sqrt"]),
            0x22,
        );
        let spec = builtin_func_for_spec(
            Some(&cc),
            "ll_math.ll_math_sqrt",
            &[Type::Float],
            Type::Float,
            None,
            None,
            None,
        );
        assert_eq!(spec.list_or_dict, Type::Float);
        assert_eq!(spec.impl_name, "_ll_1_ll_math_ll_math_sqrt");
    }

    #[test]
    fn builtin_func_for_spec_resolves_host_registered_canonical_fnaddr() {
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_2_int_mod"]), 0xdead_beef);
        let spec = builtin_func_for_spec(
            Some(&cc),
            "int_mod",
            &[Type::Int, Type::Int],
            Type::Int,
            None,
            None,
            None,
        );
        assert_eq!(spec.fnaddr, 0xdead_beef);
    }

    #[test]
    fn builtin_func_for_spec_caches_repeated_calls() {
        // `support.py:771-774` + `:805-807`: the second call returns
        // the cached spec.  Use a controlled fnaddr that we can flip
        // after the first call to confirm the second call reads from
        // the cache rather than re-resolving.
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_2_int_mod"]), 0x1111);
        let first = builtin_func_for_spec(
            Some(&cc),
            "int_mod",
            &[Type::Int, Type::Int],
            Type::Int,
            None,
            None,
            None,
        );
        assert_eq!(first.fnaddr, 0x1111);
        // Mutate the underlying registry; cache should shield the
        // second call from observing the update.
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_2_int_mod"]), 0x2222);
        let second = builtin_func_for_spec(
            Some(&cc),
            "int_mod",
            &[Type::Int, Type::Int],
            Type::Int,
            None,
            None,
            None,
        );
        assert_eq!(second.fnaddr, 0x1111);
    }

    #[test]
    fn builtin_func_for_spec_cache_keyed_on_extrakey() {
        // `support.py:770` key tuple includes extrakey — distinct
        // extrakeys must produce distinct cache entries even when
        // every other field matches.
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["build_ll_2_int_mod"]), 0xaaaa);
        let extra_a: Vec<String> = vec!["a".to_string()];
        let extra_b: Vec<String> = vec!["b".to_string()];
        let spec_a = builtin_func_for_spec(
            Some(&cc),
            "int_mod",
            &[Type::Int, Type::Int],
            Type::Int,
            Some(&extra_a),
            Some("a"),
            None,
        );
        let spec_b = builtin_func_for_spec(
            Some(&cc),
            "int_mod",
            &[Type::Int, Type::Int],
            Type::Int,
            Some(&extra_b),
            Some("b"),
            None,
        );
        // Both produce the `build_ll_2_int_mod` canonical name (extra
        // is_some → 'build' prefix) and the same fnaddr, but the cache
        // tracks them under distinct keys for upstream-parity dedup.
        assert_eq!(spec_a.impl_name, "build_ll_2_int_mod");
        assert_eq!(spec_b.impl_name, "build_ll_2_int_mod");
        assert_eq!(spec_a.fnaddr, 0xaaaa);
        assert_eq!(spec_b.fnaddr, 0xaaaa);
    }

    #[test]
    #[should_panic(expected = "extra and extrakey must be supplied together")]
    fn builtin_func_for_spec_rejects_mismatched_extra_extrakey() {
        // `support.py assert (extra is None) == (extrakey is None)`
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments(["_ll_1_int_abs"]), 0xa);
        let extra: Vec<String> = vec!["a".to_string()];
        let _ = builtin_func_for_spec(
            Some(&cc),
            "int_abs",
            &[Type::Int],
            Type::Int,
            Some(&extra),
            None,
            None,
        );
    }

    #[test]
    fn builtin_func_for_spec_cache_keyed_on_str_vs_unicode_ll_args() {
        // `support.py builtin_func_for_spec` keys on `tuple(ll_args)`.
        // The graph label (`specialized_helper_leaf`) stays separate from
        // that key. STR vs UNICODE must not share a cache entry or impl_name.
        use crate::translator::rtyper::lltypesystem::rstr::{STRPTR, UNICODEPTR};

        let str_args = [STRPTR.clone(), STRPTR.clone()];
        let uni_args = [UNICODEPTR.clone(), UNICODEPTR.clone()];
        let str_label = specialized_helper_leaf("_ll_2_str_eq_nonnull", &str_args);
        let uni_label = specialized_helper_leaf("_ll_2_str_eq_nonnull", &uni_args);
        assert_ne!(
            BuiltinFuncSpecCacheKey {
                oopspec_name: "str.eq_nonnull".to_string(),
                ll_args: vec![Type::Ref, Type::Ref],
                ll_res: Type::Int,
                extrakey: None,
                ll_arg_lltypes: str_args.to_vec(),
            },
            BuiltinFuncSpecCacheKey {
                oopspec_name: "str.eq_nonnull".to_string(),
                ll_args: vec![Type::Ref, Type::Ref],
                ll_res: Type::Int,
                extrakey: None,
                ll_arg_lltypes: uni_args.to_vec(),
            }
        );
        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments([str_label.as_str()]), 0x1000);
        cc.register_function_fnaddr(CallPath::from_segments([uni_label.as_str()]), 0x2000);
        let spec_str = builtin_func_for_spec(
            Some(&cc),
            "str.eq_nonnull",
            &[Type::Ref, Type::Ref],
            Type::Int,
            None,
            None,
            Some(&str_args),
        );
        let spec_uni = builtin_func_for_spec(
            Some(&cc),
            "str.eq_nonnull",
            &[Type::Ref, Type::Ref],
            Type::Int,
            None,
            None,
            Some(&uni_args),
        );
        assert_ne!(spec_str.impl_name, spec_uni.impl_name);
        assert_ne!(spec_str.fnaddr, spec_uni.fnaddr);
        assert_eq!(spec_str.impl_name, str_label);
        assert_eq!(spec_uni.impl_name, uni_label);
        assert_eq!(spec_str.fnaddr, 0x1000);
        assert_eq!(spec_uni.fnaddr, 0x2000);
    }

    #[test]
    fn builtin_func_for_spec_cache_keyed_on_gc_identityhash_ptr_lltype() {
        // `support.py builtin_func_for_spec` keys on `tuple(ll_args)`.
        // Two `gc_identityhash` operands with distinct pointer lltypes
        // (`OBJECTPTR` vs `GCREF`) produce two cache entries; repeating
        // the same lltype reuses the first. The helper graph input is
        // that operand lltype, not a fixed unqualified GcRef.
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let object_args = [OBJECTPTR.clone()];
        let gcref_args = [GCREF.clone()];
        assert_ne!(object_args[0], gcref_args[0]);
        let object_label = specialized_helper_leaf("_ll_1_gc_identityhash", &object_args);
        let gcref_label = specialized_helper_leaf("_ll_1_gc_identityhash", &gcref_args);
        assert_ne!(object_label, gcref_label);

        let object_graph =
            gc_identity_helper_graph(object_label.as_str(), "gc_identityhash", &object_args[0]);
        let gcref_graph =
            gc_identity_helper_graph(gcref_label.as_str(), "gc_identityhash", &gcref_args[0]);
        let object_input = object_graph.block(object_graph.startblock).operations[0]
            .result
            .as_ref()
            .expect("helper Input x");
        let gcref_input = gcref_graph.block(gcref_graph.startblock).operations[0]
            .result
            .as_ref()
            .expect("helper Input x");
        assert_eq!(object_input.concretetype(), Some(object_args[0].clone()));
        assert_eq!(gcref_input.concretetype(), Some(gcref_args[0].clone()));
        assert_ne!(object_input.concretetype(), gcref_input.concretetype());

        let mut cc = CallControl::new();
        cc.register_function_fnaddr(CallPath::from_segments([object_label.as_str()]), 0x18411);
        cc.register_function_fnaddr(CallPath::from_segments([gcref_label.as_str()]), 0x18412);
        let spec_object = builtin_func_for_spec(
            Some(&cc),
            "gc_identityhash",
            &[Type::Ref],
            Type::Int,
            None,
            None,
            Some(&object_args),
        );
        let spec_gcref = builtin_func_for_spec(
            Some(&cc),
            "gc_identityhash",
            &[Type::Ref],
            Type::Int,
            None,
            None,
            Some(&gcref_args),
        );
        assert_ne!(spec_object.impl_name, spec_gcref.impl_name);
        assert_eq!(spec_object.impl_name, object_label);
        assert_eq!(spec_gcref.impl_name, gcref_label);
        assert_eq!(spec_object.fnaddr, 0x18411);
        assert_eq!(spec_gcref.fnaddr, 0x18412);

        cc.register_function_fnaddr(CallPath::from_segments([object_label.as_str()]), 0x9999);
        let spec_object_again = builtin_func_for_spec(
            Some(&cc),
            "gc_identityhash",
            &[Type::Ref],
            Type::Int,
            None,
            None,
            Some(&object_args),
        );
        assert_eq!(spec_object_again.fnaddr, 0x18411);
        assert_eq!(spec_object_again.impl_name, spec_object.impl_name);
    }

    // ───────── `decode_builtin_call` tests ─────────

    fn make_call_op(
        target: crate::model::CallTarget,
        num_args: usize,
    ) -> (SpaceOperation, Vec<crate::flowspace::model::Variable>) {
        let arg_vars: Vec<crate::flowspace::model::Variable> = (0..num_args)
            .map(|_| crate::flowspace::model::Variable::new())
            .collect();
        let op = SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target,
                args: crate::model::call_args(arg_vars.clone()),
                result_ty: crate::model::ValueType::Int,
            },
        };
        (op, arg_vars)
    }

    #[test]
    fn decode_builtin_call_returns_registered_oopspec_and_positional_args() {
        // `support.py operation_name, args = ll_func.oopspec.split('(', 1)`:
        // bare-name spec entries (e.g. the `lib.rs` jit.* bindings)
        // resolve to the spec value itself, no `(` stripping needed.
        let mut cc = CallControl::new();
        let path = CallPath::from_segments(["jit", "isconstant"]);
        cc.mark_oopspec(path.clone(), "jit.isconstant".to_string());
        let (op, args) = make_call_op(
            crate::model::CallTarget::function_path(["jit", "isconstant"]),
            2,
        );
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "jit.isconstant");
        assert_eq!(
            opargs,
            vec![
                NormalizedArg::Pass(args[0].clone()),
                NormalizedArg::Pass(args[1].clone()),
            ]
        );
    }

    #[test]
    fn decode_builtin_call_bare_spec_forwards_args_even_with_argnames() {
        // `lib.rs` overwrites a harvested `jit.isconstant(value)` to the
        // bare `jit.isconstant` while `oopspec_argnames` can remain.
        // `parse_oopspec` of a bare spec returns an empty argtuple;
        // `_handle_jit_call` still reads `args[0]`.
        let mut cc = CallControl::new();
        let path = CallPath::from_segments(["jit", "isconstant"]);
        cc.mark_oopspec(path.clone(), "jit.isconstant".to_string());
        cc.mark_oopspec_argnames(path, vec!["value".to_string()]);
        let (op, args) = make_call_op(
            crate::model::CallTarget::function_path(["jit", "isconstant"]),
            1,
        );
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "jit.isconstant");
        assert_eq!(opargs, vec![NormalizedArg::Pass(args[0].clone())]);
    }

    #[test]
    fn decode_builtin_call_strips_arg_pattern_from_spec_name() {
        // `support.py ll_func.oopspec.split('(', 1)`: when the spec
        // carries the placeholder pattern (e.g. `"int.py_mod(x, y)"`),
        // the operation name is the prefix before `(`.  Without
        // argname registration the positional flow forwards args as
        // `NormalizedArg::Pass`.
        let mut cc = CallControl::new();
        cc.mark_oopspec(
            CallPath::from_segments(["int", "py_mod"]),
            "int.py_mod(x, y)".to_string(),
        );
        let (op, args) = make_call_op(
            crate::model::CallTarget::function_path(["int", "py_mod"]),
            2,
        );
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "int.py_mod");
        assert_eq!(
            opargs,
            vec![
                NormalizedArg::Pass(args[0].clone()),
                NormalizedArg::Pass(args[1].clone()),
            ]
        );
    }

    #[test]
    #[should_panic(expected = "carries no oopspec registration")]
    fn decode_builtin_call_panics_when_target_has_no_oopspec_registration() {
        // `support.py:707 ll_func.oopspec.split(...)` raises
        // `AttributeError` when the wrapper has no `oopspec`.  Pyre
        // mirrors via panic so callers gating on `CallKind::Builtin`
        // (per `jtransform.py handle_builtin_call`) catch wiring
        // gaps loudly.
        let cc = CallControl::new();
        let (op, _args) = make_call_op(
            crate::model::CallTarget::function_path(["some", "unregistered"]),
            0,
        );
        let _ = decode_builtin_call(&op, &cc);
    }

    #[test]
    #[should_panic(expected = "ValueError(op.opname)")]
    fn decode_builtin_call_panics_on_non_call_opkind() {
        // `support.py decode_builtin_call raise ValueError(op.opname)`: any opname
        // outside {direct_call, gc_identityhash, gc_id} raises.  Pyre
        // mirrors the raise via panic.  IndirectCall is included
        // because upstream does NOT have an `indirect_call` arm
        // (the previous pyre `_ => None` for IndirectCall was a
        // deviation; this test pins the corrected behaviour).
        let cc = CallControl::new();
        let op = SpaceOperation {
            result: None,
            kind: OpKind::IndirectCall {
                funcptr: crate::flowspace::model::Variable::new(),
                args: vec![],
                graphs: None,
                family_key: None,
                result_ty: crate::model::ValueType::Int,
            },
        };
        let _ = decode_builtin_call(&op, &cc);
    }

    fn make_llop(opname: &str) -> (SpaceOperation, crate::flowspace::model::Variable) {
        let arg = crate::flowspace::model::Variable::new();
        let op = SpaceOperation {
            result: None,
            kind: OpKind::LoweredBlackholeOp {
                opname: opname.to_string(),
                args: crate::model::call_args(vec![arg.clone()]),
            },
        };
        (op, arg)
    }

    #[test]
    fn decode_builtin_call_gc_identityhash_returns_oopspec_and_args() {
        // `support.py get_identityhash_oopspec` → `('gc_identityhash', op.args)`.
        let cc = CallControl::new();
        let (op, arg) = make_llop("gc_identityhash");
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "gc_identityhash");
        assert_eq!(opargs, vec![NormalizedArg::Pass(arg)]);
    }

    #[test]
    fn decode_builtin_call_gc_id_returns_oopspec_and_args() {
        // `support.py get_gcid_oopspec` → `('gc_id', op.args)`.
        let cc = CallControl::new();
        let (op, arg) = make_llop("gc_id");
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "gc_id");
        assert_eq!(opargs, vec![NormalizedArg::Pass(arg)]);
    }

    fn gcref_constant() -> crate::flowspace::model::Constant {
        use crate::translator::rtyper::lltypesystem::lltype::nullptr;
        use crate::translator::rtyper::rclass::{OBJECT, OBJECTPTR};
        let ptr = nullptr(OBJECT.clone()).expect("nullptr(OBJECT)");
        crate::flowspace::model::Constant::with_concretetype(
            crate::flowspace::model::ConstValue::LLPtr(Box::new(ptr)),
            OBJECTPTR.clone(),
        )
    }

    fn make_llop_const(opname: &str, c: crate::flowspace::model::Constant) -> SpaceOperation {
        SpaceOperation {
            result: None,
            kind: OpKind::LoweredBlackholeOp {
                opname: opname.to_string(),
                args: vec![LinkArg::Const(c)],
            },
        }
    }

    #[test]
    fn decode_builtin_call_gc_identityhash_returns_constant_gcref() {
        // `support.py get_identityhash_oopspec` → `('gc_identityhash', op.args)`
        // including a Constant GCREF.
        let cc = CallControl::new();
        let c = gcref_constant();
        let op = make_llop_const("gc_identityhash", c.clone());
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "gc_identityhash");
        assert_eq!(opargs, vec![NormalizedArg::Constant(c)]);
    }

    #[test]
    fn decode_builtin_call_gc_id_returns_constant_gcref() {
        // `support.py get_gcid_oopspec` → `('gc_id', op.args)`
        // including a Constant GCREF.
        let cc = CallControl::new();
        let c = gcref_constant();
        let op = make_llop_const("gc_id", c.clone());
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "gc_id");
        assert_eq!(opargs, vec![NormalizedArg::Constant(c)]);
    }

    // ── `parse_oopspec` + `normalize_opargs` pure-function ports ────

    #[test]
    fn parse_oopspec_returns_bare_name_when_spec_has_no_paren() {
        // `support.py ll_func.oopspec.split('(', 1)` raises
        // ValueError upstream when there's no `(`.  Pyre's port
        // gracefully handles the bare-name registrations at
        // `lib.rs` (`"jit.isconstant"` etc.) by returning an
        // empty argtuple.
        let (name, argtuple) = super::parse_oopspec("jit.isconstant", &["value"]);
        assert_eq!(name, "jit.isconstant");
        assert!(argtuple.is_empty());
    }

    #[test]
    fn parse_oopspec_returns_empty_argtuple_for_empty_paren_body() {
        // `support.py:710-711 if args.strip() == ',': args = '()'` —
        // empty parenthesised body yields an empty argtuple.
        let (name, argtuple) = super::parse_oopspec("foo()", &[]);
        assert_eq!(name, "foo");
        assert!(argtuple.is_empty());
    }

    #[test]
    fn parse_oopspec_resolves_positional_identifiers_to_index_slots() {
        // `support.py argname2index = dict(zip(argnames, [Index(n) for n in
        // range(nb_args)])); argtuple = eval(args, argname2index)` — the
        // dominant case where the spec's identifiers match the callee's
        // parameter names in order.
        let (name, argtuple) = super::parse_oopspec("int.py_mod(x, y)", &["x", "y"]);
        assert_eq!(name, "int.py_mod");
        assert_eq!(
            argtuple,
            vec![
                super::NormalizeSlot::Index(0),
                super::NormalizeSlot::Index(1)
            ]
        );
    }

    #[test]
    fn parse_oopspec_permutes_args_when_identifier_order_differs() {
        // `support.py:713-714` — if the spec lists identifiers in a
        // different order than the callee declares them, the eval
        // result is a permuted Index sequence.
        let (name, argtuple) = super::parse_oopspec("foo(y, x)", &["x", "y"]);
        assert_eq!(name, "foo");
        assert_eq!(
            argtuple,
            vec![
                super::NormalizeSlot::Index(1),
                super::NormalizeSlot::Index(0)
            ]
        );
    }

    #[test]
    fn parse_oopspec_injects_integer_literal_as_const_int_slot() {
        // `support.py argtuple = eval(args, argname2index)` —
        // literals that don't match an argname pass through as
        // `Constant(obj, lltype.typeOf(obj))`.  Pyre's narrow port
        // accepts integer literals.
        let (name, argtuple) = super::parse_oopspec("foobar(2, c, i)", &["c", "i"]);
        assert_eq!(name, "foobar");
        assert_eq!(
            argtuple,
            vec![
                super::NormalizeSlot::ConstInt(2),
                super::NormalizeSlot::Index(0),
                super::NormalizeSlot::Index(1),
            ]
        );
    }

    #[test]
    #[should_panic(expected = "missing the closing `)`")]
    fn parse_oopspec_panics_on_unclosed_paren() {
        // `support.py assert args.endswith(')')` — mirror the
        // upstream AssertionError with a Rust panic.
        super::parse_oopspec("foo(x", &["x"]);
    }

    #[test]
    #[should_panic(expected = "is neither a known argname")]
    fn parse_oopspec_panics_on_unknown_non_integer_slot() {
        // `support.py eval(args, argname2index)` would accept
        // `"z"` only if it's bound in argname2index; otherwise eval
        // raises NameError.  Pyre's port panics with a more
        // informative message citing the eval gap.
        super::parse_oopspec("foo(z)", &["x", "y"]);
    }

    #[test]
    fn normalize_opargs_passes_through_index_slots() {
        // `support.py if isinstance(obj, Index):
        //                        result.append(opargs[obj.n])` — identity
        // pass for positional placeholders.
        let argtuple = vec![
            super::NormalizeSlot::Index(0),
            super::NormalizeSlot::Index(1),
        ];
        let v0 = crate::flowspace::model::Variable::new();
        let v1 = crate::flowspace::model::Variable::new();
        let opargs = vec![v0.clone(), v1.clone()];
        let normalized = super::normalize_opargs(&argtuple, &opargs);
        assert_eq!(
            normalized,
            vec![
                super::NormalizedArg::Pass(v0),
                super::NormalizedArg::Pass(v1),
            ]
        );
    }

    #[test]
    fn normalize_opargs_permutes_and_injects_constants() {
        // Combined: permutation (Index(1) before Index(0)) + literal
        // injection (`Constant(7, ...)` upstream → `ConstInt(7)` pyre).
        let argtuple = vec![
            super::NormalizeSlot::ConstInt(7),
            super::NormalizeSlot::Index(1),
            super::NormalizeSlot::Index(0),
        ];
        let v100 = crate::flowspace::model::Variable::new();
        let v200 = crate::flowspace::model::Variable::new();
        let opargs = vec![v100.clone(), v200.clone()];
        let normalized = super::normalize_opargs(&argtuple, &opargs);
        assert_eq!(
            normalized,
            vec![
                super::NormalizedArg::ConstInt(7),
                super::NormalizedArg::Pass(v200),
                super::NormalizedArg::Pass(v100),
            ]
        );
    }

    #[test]
    fn decode_builtin_call_uses_normalize_opargs_when_argnames_registered() {
        // End-to-end: with `mark_oopspec_argnames`, the full-port
        // branch in `decode_builtin_call` fires, parsing `(y, x)`
        // and permuting the positional opargs accordingly.
        let mut cc = CallControl::new();
        let path = CallPath::from_segments(["my_helper"]);
        cc.mark_oopspec(path.clone(), "myop(y, x)".to_string());
        cc.mark_oopspec_argnames(path, vec!["x".to_string(), "y".to_string()]);
        let (op, args) = make_call_op(crate::model::CallTarget::function_path(["my_helper"]), 2);
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "myop");
        // Argname `y` → Index(1) → opargs[1] = args[1]
        // Argname `x` → Index(0) → opargs[0] = args[0]
        assert_eq!(
            opargs,
            vec![
                NormalizedArg::Pass(args[1].clone()),
                NormalizedArg::Pass(args[0].clone()),
            ]
        );
    }

    #[test]
    fn decode_builtin_call_ordereddict_lookup_injects_flag_and_reorders() {
        // trampoline: `(d, key, hash, flag)`, oopspec
        // `ordereddict.lookup(d, key, hash, 0)` (`FLAG_LOOKUP`).
        let mut cc = CallControl::new();
        let path = CallPath::from_segments(["ll_dict_lookup_trampoline"]);
        cc.mark_oopspec(
            path.clone(),
            "ordereddict.lookup(d, key, hash, 0)".to_string(),
        );
        cc.mark_oopspec_argnames(
            path,
            vec![
                "d".to_string(),
                "key".to_string(),
                "hash".to_string(),
                "flag".to_string(),
            ],
        );
        let (op, args) = make_call_op(
            crate::model::CallTarget::function_path(["ll_dict_lookup_trampoline"]),
            4,
        );
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "ordereddict.lookup");
        assert_eq!(
            opargs,
            vec![
                NormalizedArg::Pass(args[0].clone()),
                NormalizedArg::Pass(args[1].clone()),
                NormalizedArg::Pass(args[2].clone()),
                NormalizedArg::ConstInt(0),
            ]
        );
    }

    #[test]
    fn decode_builtin_call_ordereddict_lookup_follows_inst_leaf() {
        let mut cc = CallControl::new();
        let path = CallPath::from_segments(["rordereddict", "ll_dict_lookup_trampoline"]);
        cc.mark_oopspec(
            path.clone(),
            "ordereddict.lookup(d, key, hash, 0)".to_string(),
        );
        cc.mark_oopspec_argnames(
            path,
            vec![
                "d".to_string(),
                "key".to_string(),
                "hash".to_string(),
                "flag".to_string(),
            ],
        );
        let (op, args) = make_call_op(
            crate::model::CallTarget::function_path([
                "pyre_object",
                "rordereddict",
                "ll_dict_lookup_trampoline__inst_i64__Pmut_Spyre__object_Cpyobject_CPyObject",
            ]),
            4,
        );
        crate::local_crates::with_local_crate_root("pyre_object", || {
            let (name, opargs) = decode_builtin_call(&op, &cc);
            assert_eq!(name, "ordereddict.lookup");
            assert_eq!(
                opargs,
                vec![
                    NormalizedArg::Pass(args[0].clone()),
                    NormalizedArg::Pass(args[1].clone()),
                    NormalizedArg::Pass(args[2].clone()),
                    NormalizedArg::ConstInt(0),
                ]
            );
        });
    }

    #[test]
    fn decode_builtin_call_emits_const_int_slot_for_integer_literal() {
        // Mirrors `test_support.py test_decode_builtin_call_nomethod`:
        //   `myfoobar(i, marker, c)` with `oopspec = 'foobar(2, c, i)'`.
        //   `decode_builtin_call(op)` returns `("foobar", [Constant(2),
        //   vc, vi])`.  Pyre's `NormalizedArg::ConstInt(2)` is the
        //   analogue of upstream's `Constant(2, Signed)` — the caller
        //   (`jtransform.rs::handle_builtin_call`) materialises a
        //   `OpKind::ConstInt(2)` op at the residual-call site.
        let mut cc = CallControl::new();
        let path = CallPath::from_segments(["foobar"]);
        cc.mark_oopspec(path.clone(), "foobar(2, c, i)".to_string());
        cc.mark_oopspec_argnames(
            path,
            vec!["i".to_string(), "marker".to_string(), "c".to_string()],
        );
        let (op, args) = make_call_op(crate::model::CallTarget::function_path(["foobar"]), 3);
        let (name, opargs) = decode_builtin_call(&op, &cc);
        assert_eq!(name, "foobar");
        assert_eq!(
            opargs,
            vec![
                NormalizedArg::ConstInt(2),
                NormalizedArg::Pass(args[2].clone()),
                NormalizedArg::Pass(args[0].clone()),
            ]
        );
    }

    #[test]
    #[should_panic(expected = "is neither a known argname")]
    fn parse_oopspec_rejects_char_literal_per_strict_parity() {
        // RPython upstream's `eval(args, argname2index)` would produce
        // `Constant('a', lltype.Char)` — a `lltype.Char`-tagged
        // constant.  Pyre has no `ConcreteType::Char` variant, and
        // `lltype.Char` ≠ `lltype.Signed`, so a `ConstInt(byte)`
        // fallback would be a speculative deviation.
        // `parse_literal_slot` must panic on char literals until
        // `NormalizeSlot::ConstChar(u8)` + `OpKind::ConstChar` land.
        // Confirmed by `grep -rn '@oopspec' rpython/` returning zero
        // char-literal slot patterns in current upstream — no
        // production decoration is blocked by this panic.
        let _ = super::parse_oopspec("foo('a', x)", &["x"]);
    }

    #[test]
    fn parse_oopspec_recognises_float_literal() {
        // `Constant(1.5, lltype.Float)` upstream → pyre's
        // `NormalizeSlot::ConstFloat(bits)` carrying the f64 bit pattern.
        let (name, argtuple) = super::parse_oopspec("foo(1.5, x)", &["x"]);
        assert_eq!(name, "foo");
        assert_eq!(
            argtuple,
            vec![
                super::NormalizeSlot::ConstFloat(1.5f64.to_bits()),
                super::NormalizeSlot::Index(0),
            ]
        );
    }

    #[test]
    fn parse_oopspec_recognises_float_scientific_literal() {
        // `2.0e3` is a Python float literal upstream `eval` accepts.
        let (name, argtuple) = super::parse_oopspec("foo(2.0e3)", &[]);
        assert_eq!(name, "foo");
        assert_eq!(
            argtuple,
            vec![super::NormalizeSlot::ConstFloat(2000.0f64.to_bits())]
        );
    }

    #[test]
    fn normalize_opargs_emits_const_float_for_float_slot() {
        let argtuple = vec![
            super::NormalizeSlot::ConstFloat(3.25f64.to_bits()),
            super::NormalizeSlot::Index(0),
        ];
        let v7 = crate::flowspace::model::Variable::new();
        let opargs = vec![v7.clone()];
        let normalized = super::normalize_opargs(&argtuple, &opargs);
        assert_eq!(
            normalized,
            vec![
                super::NormalizedArg::ConstFloat(3.25f64.to_bits()),
                super::NormalizedArg::Pass(v7),
            ]
        );
    }

    #[test]
    fn seed_split_portal_types_loop_carried_int_from_phi_preds() {
        use crate::model::Link;

        let mut graph = FunctionGraph::new("list_extend_portal_portal");
        let green_int = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let green_ref = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let phi = graph.alloc_value_var();
        let header = graph.startblock;
        graph.block_mut(header).inputargs = vec![phi.clone()];

        let entry = graph.create_block();
        let zero = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph.block_mut(entry).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstInt(0),
        });
        let to_header = Link::from_variables(&graph, vec![zero], header, None);
        graph.recloseblock(entry, vec![to_header]);

        let start = graph.create_block();
        let g2 = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let r2 = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let i2 = graph.alloc_value_var();
        graph.block_mut(start).inputargs = vec![g2, r2, i2];
        let to_start = Link::from_variables(&graph, vec![green_int, green_ref, phi], start, None);
        graph.recloseblock(header, vec![to_start]);

        seed_split_portal_input_ops(
            &mut graph,
            start,
            &["strategy_type".into(), "greenkey".into()],
            &[Type::Int, Type::Ref],
            &[],
            &[],
            &[],
        );
        let OpKind::Input { ty, .. } = &graph.block(start).operations[2].kind else {
            panic!("third formal must be a seeded Input");
        };
        assert_eq!(ty, &ValueType::Int);
    }

    #[test]
    fn seed_split_portal_types_loop_carried_int_across_two_splits() {
        use crate::model::Link;

        // `split_before_jit_merge_point` splits twice. The portal
        // startblock's predecessor then carries a copy of the header
        // phi, not the phi whose ConstInt pred lives on the entry.
        let mut graph = FunctionGraph::new("list_extend_portal_portal");
        let phi = graph.alloc_value_var();
        let header = graph.startblock;
        graph.block_mut(header).inputargs = vec![phi.clone()];

        let entry = graph.create_block();
        let zero = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph.block_mut(entry).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstInt(0),
        });
        let to_header = Link::from_variables(&graph, vec![zero], header, None);
        graph.recloseblock(entry, vec![to_header]);

        let mid = graph.create_block();
        let phi_copy = phi.copy();
        graph.block_mut(mid).inputargs = vec![phi_copy.clone()];
        let to_mid = Link::from_variables(&graph, vec![phi], mid, None);
        graph.recloseblock(header, vec![to_mid]);

        let start = graph.create_block();
        let g2 = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let r2 = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let i2 = graph.alloc_value_var();
        graph.block_mut(start).inputargs = vec![g2, r2, i2];
        let green_int = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let green_ref = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let to_start =
            Link::from_variables(&graph, vec![green_int, green_ref, phi_copy], start, None);
        graph.recloseblock(mid, vec![to_start]);

        seed_split_portal_input_ops(
            &mut graph,
            start,
            &["strategy_type".into(), "greenkey".into()],
            &[Type::Int, Type::Ref],
            &[],
            &[],
            &[],
        );
        let OpKind::Input { ty, .. } = &graph.block(start).operations[2].kind else {
            panic!("third formal must be a seeded Input");
        };
        assert_eq!(ty, &ValueType::Int);
    }

    #[test]
    fn seed_split_portal_types_usize_original_unsigned() {
        use crate::model::Link;

        // `pin_roots` / `RootScope.save_point` are usize. The portal
        // startblock predecessor carries that Unsigned; seeding Int
        // unions `Unsigned ∪ Int` at `mergeinputargs`.
        let mut graph = FunctionGraph::new("list_extend_portal_portal");
        let phi = graph.alloc_value_var();
        phi.set_concretetype(Some(LowLevelType::Unsigned));
        let header = graph.startblock;
        graph.block_mut(header).inputargs = vec![phi.clone()];

        let entry = graph.create_block();
        let zero = graph.alloc_value_var();
        zero.set_concretetype(Some(LowLevelType::Unsigned));
        graph.block_mut(entry).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstUInt(0),
        });
        let to_header = Link::from_variables(&graph, vec![zero], header, None);
        graph.recloseblock(entry, vec![to_header]);

        let mid = graph.create_block();
        let phi_copy = phi.copy();
        graph.block_mut(mid).inputargs = vec![phi_copy.clone()];
        let to_mid = Link::from_variables(&graph, vec![phi], mid, None);
        graph.recloseblock(header, vec![to_mid]);

        let start = graph.create_block();
        let g2 = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let r2 = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let i2 = graph.alloc_value_var();
        graph.block_mut(start).inputargs = vec![g2, r2, i2];
        let green_int = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let green_ref = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let to_start =
            Link::from_variables(&graph, vec![green_int, green_ref, phi_copy], start, None);
        graph.recloseblock(mid, vec![to_start]);

        seed_split_portal_input_ops(
            &mut graph,
            start,
            &["strategy_type".into(), "greenkey".into()],
            &[Type::Int, Type::Ref],
            &[],
            &[],
            &[],
        );
        let OpKind::Input { ty, .. } = &graph.block(start).operations[2].kind else {
            panic!("third formal must be a seeded Input");
        };
        assert_eq!(ty, &ValueType::Unsigned);
    }

    #[test]
    fn seed_split_portal_keeps_signed_first_green() {
        use crate::model::Link;

        let mut graph = FunctionGraph::new("list_extend_portal_portal");
        let strategy = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let prefix = graph.startblock;
        graph.block_mut(prefix).operations.push(SpaceOperation {
            result: Some(strategy.clone()),
            kind: OpKind::ConstInt(1),
        });

        let start = graph.create_block();
        let strategy2 = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph.block_mut(start).inputargs = vec![strategy2];
        let to_start = Link::from_variables(&graph, vec![strategy], start, None);
        graph.recloseblock(prefix, vec![to_start]);

        seed_split_portal_input_ops(
            &mut graph,
            start,
            &["strategy_type".into()],
            &[Type::Int],
            &[],
            &[],
            &[],
        );
        let OpKind::Input { ty, .. } = &graph.block(start).operations[0].kind else {
            panic!("first formal must be a seeded Input");
        };
        assert_eq!(ty, &ValueType::Int);
    }

    #[test]
    fn seed_split_portal_types_next_instr_unsigned() {
        use crate::model::Link;

        // `interp_jit.py` `next_instr = r_uint(self.last_instr)`. The JIT
        // bank is Int; the portal startblock is Unsigned.
        let mut graph = FunctionGraph::new("eval_loop_jit_portal");
        let next_instr = graph.alloc_value_var_with_type(ConcreteType::Signed);
        let prefix = graph.startblock;
        graph.block_mut(prefix).operations.push(SpaceOperation {
            result: Some(next_instr.clone()),
            kind: OpKind::ConstInt(0),
        });

        let start = graph.create_block();
        let next2 = graph.alloc_value_var_with_type(ConcreteType::Signed);
        graph.block_mut(start).inputargs = vec![next2];
        let to_start = Link::from_variables(&graph, vec![next_instr], start, None);
        graph.recloseblock(prefix, vec![to_start]);

        seed_split_portal_input_ops(
            &mut graph,
            start,
            &["next_instr".into()],
            &[Type::Int],
            &[],
            &[],
            &[],
        );
        let OpKind::Input { ty, .. } = &graph.block(start).operations[0].kind else {
            panic!("first formal must be a seeded Input");
        };
        assert_eq!(ty, &ValueType::Unsigned);
    }

    fn rewrite_jit_merge_point_portal_fixture(unsigned_result: bool) -> FunctionGraph {
        let (result_ll, return_token, result_vt, index_ll, index_vt) = if unsigned_result {
            (
                LowLevelType::Unsigned,
                "u64",
                ValueType::Unsigned,
                LowLevelType::Unsigned,
                ValueType::Unsigned,
            )
        } else {
            (
                LowLevelType::Signed,
                "i64",
                ValueType::Int,
                LowLevelType::Signed,
                ValueType::Int,
            )
        };
        let mut graph = FunctionGraph::new("tuple_hash_portal").with_return_type(return_token);
        let start = graph.startblock;
        let acc = graph
            .push_op_var(
                start,
                OpKind::Input {
                    name: "acc".into(),
                    ty: result_vt,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        acc.set_concretetype(Some(result_ll.clone()));
        let i = graph
            .push_op_var(
                start,
                OpKind::Input {
                    name: "i".into(),
                    ty: index_vt.clone(),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        i.set_concretetype(Some(index_ll.clone()));
        let len = graph
            .push_op_var(
                start,
                OpKind::Input {
                    name: "len".into(),
                    ty: index_vt,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        len.set_concretetype(Some(index_ll));
        graph.block_mut(start).inputargs = vec![acc.clone(), i.clone(), len.clone()];
        let cmp = graph
            .push_op_var(
                start,
                OpKind::BinOp {
                    op: "lt".into(),
                    lhs: i.clone(),
                    rhs: len.clone(),
                    result_ty: ValueType::Bool,
                },
                true,
            )
            .unwrap();
        let marker = graph.create_block();
        let early = graph.create_block();
        graph.set_branch(start, cmp, marker, vec![], early, vec![]);
        let receiver = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        graph.block_mut(marker).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: crate::model::CallTarget::method(
                    "jit_merge_point",
                    Some("PyPyJitDriver".into()),
                ),
                args: crate::model::call_args(vec![receiver, acc.clone(), i, len]),
                result_ty: ValueType::Void,
            },
        });
        graph.set_return(early, Some(acc));
        graph.block(graph.returnblock).inputargs[0].set_concretetype(Some(result_ll));
        graph
    }

    fn injected_portal_runner_call(graph: &FunctionGraph) -> &SpaceOperation {
        graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .find(|op| match &op.kind {
                OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath { segments, .. },
                    ..
                } => segments.as_slice() == ["portal_runner"],
                _ => false,
            })
            .expect("injected portal_runner Call")
    }

    #[test]
    fn rewrite_jit_merge_point_keeps_unsigned_portal_result() {
        let mut graph = rewrite_jit_merge_point_portal_fixture(true);
        let roots = ["PyPyJitDriver".to_string()];
        rewrite_jit_merge_point(
            &mut graph,
            &CallPath::from_segments(["portal_runner"]),
            0,
            3,
            &roots,
        );
        let call = injected_portal_runner_call(&graph);
        let OpKind::Call { result_ty, .. } = &call.kind else {
            panic!("injected op must be a Call");
        };
        assert_eq!(result_ty, &ValueType::Unsigned);
        assert_eq!(
            call.result.as_ref().and_then(Variable::concretetype),
            Some(LowLevelType::Unsigned)
        );
        crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(&graph, None);
    }

    #[test]
    fn rewrite_jit_merge_point_u64_token_overrides_getkind_signed_returnblock() {
        let mut graph = rewrite_jit_merge_point_portal_fixture(true);
        graph.block(graph.returnblock).inputargs[0].set_concretetype(Some(LowLevelType::Signed));
        rewrite_jit_merge_point(
            &mut graph,
            &CallPath::from_segments(["portal_runner"]),
            0,
            3,
            &["PyPyJitDriver".to_string()],
        );
        let call = injected_portal_runner_call(&graph);
        let OpKind::Call { result_ty, .. } = &call.kind else {
            panic!("injected op must be a Call");
        };
        assert_eq!(result_ty, &ValueType::Unsigned);
        assert_eq!(
            call.result.as_ref().and_then(Variable::concretetype),
            Some(LowLevelType::Unsigned),
        );
        crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(&graph, None);
    }

    #[test]
    fn rewrite_jit_merge_point_keeps_signed_portal_result() {
        let mut graph = rewrite_jit_merge_point_portal_fixture(false);
        let roots = ["PyPyJitDriver".to_string()];
        rewrite_jit_merge_point(
            &mut graph,
            &CallPath::from_segments(["portal_runner"]),
            0,
            3,
            &roots,
        );
        let call = injected_portal_runner_call(&graph);
        let OpKind::Call { result_ty, .. } = &call.kind else {
            panic!("injected op must be a Call");
        };
        assert_eq!(result_ty, &ValueType::Int);
        assert_eq!(
            call.result.as_ref().and_then(Variable::concretetype),
            Some(LowLevelType::Signed)
        );
        crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(&graph, None);
    }
}
