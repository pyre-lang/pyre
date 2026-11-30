//! Indexed `Vec::with_capacity(n)` + `for i in 0..n { v.push(src[i]) }`
//! → `rlist.py` `ll_copy`: `ll_newemptylist` then `ll_extend`.
//!
//! A counted append loop is a back-edge. `policy.py` `look_inside_graph`
//! declines that graph unless `_jit_unroll_safe_`. The interpreter helper
//! that spells this idiom has no such hint, so the walker residualizes the
//! whole callee (private slice ABI, no generated adapter). `<[T]>::to_vec`
//! of a one-word object GcArray already emits `VecOp::NewEmpty` then
//! `VecOp::Extend` (`ll_vec_extend_r`, `l2` the GcArray word). This pass
//! rewrites the same body pattern onto that residual so the callee is
//! loop-free and the walker looks inside. Recognition is the ops, not a
//! helper name.

use crate::flowspace::model::{ConstValue, Variable};
use crate::front::iter_next::{is_iter_next_segments, is_iter_op_segments};
use crate::front::mir::resolve_to_producer_op;
use crate::model::{
    BlockId, CallTarget, ExitCase, ExitSwitch, FunctionGraph, LinkArg, OpKind, SpaceOperation,
    ValueType,
};
use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_for_path, vec_helper_path};

/// Rewrite every `NewHint(len(src))` + `0..n` append-copy loop of a
/// one-word object GcArray into `NewEmpty` + `Extend(src)`. Returns the
/// number of sites rewritten.
pub(crate) fn rewire_indexed_gcarray_copy_loops(graph: &mut FunctionGraph) -> usize {
    let sites = collect_sites(graph);
    let mut rewritten = 0usize;
    for site in sites {
        if apply_site(graph, &site) {
            rewritten += 1;
        }
    }
    rewritten
}

struct CopySite {
    newhint_block: usize,
    newhint_op: usize,
    vec: Variable,
    kind: VecItemKind,
    src_array: Variable,
    after_target: BlockId,
    after_args: Vec<LinkArg>,
}

fn collect_sites(graph: &FunctionGraph) -> Vec<CopySite> {
    let mut sites = Vec::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        for (oi, op) in block.operations.iter().enumerate() {
            let Some(site) = match_newhint_copy(graph, bi, oi, op) else {
                continue;
            };
            sites.push(site);
        }
    }
    sites
}

fn match_newhint_copy(
    graph: &FunctionGraph,
    bi: usize,
    oi: usize,
    op: &SpaceOperation,
) -> Option<CopySite> {
    let (kind, n, vec) = newhint_of(op)?;
    if kind != VecItemKind::Ref {
        return None;
    }
    if oi + 1 != graph.blocks[bi].operations.len() {
        return None;
    }
    if graph.blocks[bi].exits.len() != 1 || graph.blocks[bi].exitswitch.is_some() {
        return None;
    }
    let src_array = arraylen_base(graph, &n)?;
    let appends: Vec<(usize, usize, Variable, Variable)> = graph
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(abi, ab)| {
            ab.operations
                .iter()
                .enumerate()
                .filter_map(move |(aoi, aop)| {
                    let (dest, item) = append_of(aop, kind)?;
                    Some((abi, aoi, dest, item))
                })
        })
        .filter(|(_, _, dest, _)| can_reach(graph, dest, &vec))
        .collect();
    if appends.len() != 1 {
        return None;
    }
    let (append_bi, _, dest, item) = &appends[0];
    let (read_base, index) = arrayread_of(graph, item)?;
    if !src_aliases(graph, &read_base, &src_array) {
        return None;
    }
    if !can_reach(graph, dest, &vec) {
        return None;
    }
    let next_var = peel_casts(graph, &index);
    let next_op = producer_op(graph, &next_var)?;
    let it = iter_next_receiver(next_op)?;
    let next_result = next_op.result.clone()?;
    let (next_bi, _) = resolve_to_producer_op(graph, &next_result)?;
    let next_block = graph.blocks.iter().find(|b| b.id == next_bi)?;
    if !matches!(next_block.exitswitch, Some(ExitSwitch::LastException)) {
        return None;
    }
    if next_block.exits.len() != 2 {
        return None;
    }
    let stop = next_block
        .exits
        .iter()
        .find(|link| is_stopiteration_link(link))?;
    let range = iter_range(graph, &it)?;
    let (start, stop_n) = range_bounds(graph, &range)?;
    if !is_zero(graph, &start) {
        return None;
    }
    if !can_reach(graph, &stop_n, &n) && !can_reach(graph, &n, &stop_n) {
        return None;
    }
    if !next_block
        .exits
        .iter()
        .any(|link| link.target.0 == *append_bi || reaches_block(graph, link.target.0, *append_bi))
    {
        return None;
    }
    Some(CopySite {
        newhint_block: bi,
        newhint_op: oi,
        vec: vec.clone(),
        kind,
        src_array: src_array.clone(),
        after_target: stop.target,
        after_args: stop.args.clone(),
    })
}

fn apply_site(graph: &mut FunctionGraph, site: &CopySite) -> bool {
    let Some(src_live) = materialize_src(graph, site.newhint_block, &site.src_array) else {
        return false;
    };
    let Some(mapped) = map_after_args(
        graph,
        site.newhint_block,
        &site.vec,
        &src_live,
        &site.after_args,
    ) else {
        return false;
    };
    let empty_target =
        CallTarget::function_path(vec_helper_path(VecOp::NewEmpty, site.kind).split("::"));
    let extend_target =
        CallTarget::function_path(vec_helper_path(VecOp::Extend, site.kind).split("::"));
    {
        let op = &mut graph.blocks[site.newhint_block].operations[site.newhint_op];
        op.kind = OpKind::Call {
            target: empty_target,
            args: Vec::new(),
            result_ty: ValueType::Int,
        };
    }
    graph.blocks[site.newhint_block]
        .operations
        .push(SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: extend_target,
                args: crate::model::call_args(vec![site.vec.clone(), src_live]),
                result_ty: ValueType::Void,
            },
        });
    graph.set_goto_mixed(BlockId(site.newhint_block), site.after_target, mapped);
    true
}

fn newhint_of(op: &SpaceOperation) -> Option<(VecItemKind, Variable, Variable)> {
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        args,
        ..
    } = &op.kind
    else {
        return None;
    };
    let (vec_op, kind) = vec_helper_for_path(&segments.join("::"))?;
    if vec_op != VecOp::NewHint || args.len() != 1 {
        return None;
    }
    Some((kind, args[0].clone().into_variable(), op.result.clone()?))
}

fn append_of(op: &SpaceOperation, kind: VecItemKind) -> Option<(Variable, Variable)> {
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        args,
        ..
    } = &op.kind
    else {
        return None;
    };
    let (vec_op, k) = vec_helper_for_path(&segments.join("::"))?;
    if vec_op != VecOp::Append || k != kind || args.len() != 2 {
        return None;
    }
    Some((
        args[0].clone().into_variable(),
        args[1].clone().into_variable(),
    ))
}

fn arraylen_base(graph: &FunctionGraph, n: &Variable) -> Option<Variable> {
    match &producer_op(graph, n)?.kind {
        OpKind::ArrayLen {
            base,
            nolength,
            gckind,
            ..
        } if !*nolength && matches!(gckind, crate::model::ArrayGcKind::Gc) => Some(base.clone()),
        _ => None,
    }
}

fn arrayread_of(graph: &FunctionGraph, item: &Variable) -> Option<(Variable, Variable)> {
    match &producer_op(graph, item)?.kind {
        OpKind::ArrayRead {
            base,
            index,
            nolength,
            gckind,
            ..
        } if !*nolength && matches!(gckind, crate::model::ArrayGcKind::Gc) => {
            Some((base.clone(), index.clone()))
        }
        _ => None,
    }
}

fn iter_next_receiver(op: &SpaceOperation) -> Option<Variable> {
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        args,
        ..
    } = &op.kind
    else {
        return None;
    };
    if !is_iter_next_segments(segments) || args.len() != 1 {
        return None;
    }
    Some(args[0].clone().into_variable())
}

fn iter_range(graph: &FunctionGraph, it: &Variable) -> Option<Variable> {
    let mut stack = vec![it.clone()];
    let mut seen: Vec<u64> = Vec::new();
    while let Some(v) = stack.pop() {
        if seen.contains(&v.id()) {
            continue;
        }
        seen.push(v.id());
        if let Some(op) = direct_producer(graph, &v) {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if is_iter_op_segments(segments) && !args.is_empty() {
                return Some(args[0].clone().into_variable());
            }
        }
        for block in &graph.blocks {
            let Some(pos) = block.inputargs.iter().position(|a| a.id() == v.id()) else {
                continue;
            };
            for pred in &graph.blocks {
                for link in &pred.exits {
                    if link.target != block.id {
                        continue;
                    }
                    if let Some(LinkArg::Value(src)) = link.args.get(pos) {
                        stack.push(src.clone());
                    }
                }
            }
        }
    }
    None
}

fn direct_producer<'a>(graph: &'a FunctionGraph, var: &Variable) -> Option<&'a SpaceOperation> {
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .find(|op| op.result.as_ref() == Some(var))
}

fn range_bounds(graph: &FunctionGraph, range: &Variable) -> Option<(Variable, Variable)> {
    let op = producer_op(graph, range)?;
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        args,
        ..
    } = &op.kind
    else {
        return None;
    };
    if segments.last().map(String::as_str) != Some(crate::runtime_names::shims::RANGE)
        || args.len() != 2
    {
        return None;
    }
    Some((
        args[0].clone().into_variable(),
        args[1].clone().into_variable(),
    ))
}

fn is_zero(graph: &FunctionGraph, var: &Variable) -> bool {
    match producer_op(graph, var).map(|op| &op.kind) {
        Some(OpKind::ConstInt(0) | OpKind::ConstUInt(0)) => true,
        _ => false,
    }
}

fn is_stopiteration_link(link: &crate::model::Link) -> bool {
    matches!(
        &link.exitcase,
        Some(ExitCase::Const(c)) if *c == ConstValue::builtin("StopIteration")
    )
}

fn producer_op<'a>(graph: &'a FunctionGraph, var: &Variable) -> Option<&'a SpaceOperation> {
    let (block_id, idx) = resolve_to_producer_op(graph, var)?;
    graph
        .blocks
        .iter()
        .find(|block| block.id == block_id)?
        .operations
        .get(idx)
}

fn is_identity_call(target: &CallTarget) -> bool {
    let CallTarget::FunctionPath { segments, .. } = target else {
        return false;
    };
    segments.last().map(String::as_str) == Some(crate::runtime_names::shims::CAST_INSTANCE)
}

fn peel_casts(graph: &FunctionGraph, var: &Variable) -> Variable {
    let mut current = var.clone();
    let mut seen: Vec<u64> = Vec::new();
    loop {
        if seen.contains(&current.id()) {
            return current;
        }
        seen.push(current.id());
        let Some(op) = producer_op(graph, &current) else {
            return current;
        };
        match &op.kind {
            OpKind::Call { target, args, .. } if is_identity_call(target) && !args.is_empty() => {
                current = args[0].clone().into_variable();
            }
            OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                current = operand.clone();
            }
            _ => return current,
        }
    }
}

fn can_reach(graph: &FunctionGraph, start: &Variable, target: &Variable) -> bool {
    let mut stack = vec![start.clone()];
    let mut seen: Vec<u64> = Vec::new();
    while let Some(v) = stack.pop() {
        if v == *target {
            return true;
        }
        if seen.contains(&v.id()) {
            continue;
        }
        seen.push(v.id());
        if let Some(op) = producer_op(graph, &v) {
            match &op.kind {
                OpKind::Call { target, args, .. }
                    if is_identity_call(target) && !args.is_empty() =>
                {
                    stack.push(args[0].clone().into_variable());
                    continue;
                }
                OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                    stack.push(operand.clone());
                    continue;
                }
                _ => {}
            }
        }
        for block in &graph.blocks {
            let Some(pos) = block.inputargs.iter().position(|a| a.id() == v.id()) else {
                continue;
            };
            for pred in &graph.blocks {
                for link in &pred.exits {
                    if link.target != block.id {
                        continue;
                    }
                    if let Some(LinkArg::Value(src)) = link.args.get(pos) {
                        stack.push(src.clone());
                    }
                }
            }
        }
    }
    false
}

fn src_aliases(graph: &FunctionGraph, a: &Variable, b: &Variable) -> bool {
    let a = peel_casts(graph, a);
    let b = peel_casts(graph, b);
    can_reach(graph, &a, &b) || can_reach(graph, &b, &a)
}

fn reaches_block(graph: &FunctionGraph, from: usize, to: usize) -> bool {
    let mut stack = vec![from];
    let mut seen: Vec<usize> = Vec::new();
    while let Some(b) = stack.pop() {
        if b == to {
            return true;
        }
        if seen.contains(&b) {
            continue;
        }
        seen.push(b);
        for link in &graph.blocks[b].exits {
            stack.push(link.target.0);
        }
    }
    false
}

fn live_vars(graph: &FunctionGraph, block: usize) -> Vec<Variable> {
    let mut live = graph.blocks[block].inputargs.clone();
    for op in &graph.blocks[block].operations {
        if let Some(result) = &op.result {
            live.push(result.clone());
        }
    }
    live
}

fn materialize_src(graph: &mut FunctionGraph, block: usize, wanted: &Variable) -> Option<Variable> {
    if live_vars(graph, block).iter().any(|v| v == wanted) {
        return Some(wanted.clone());
    }
    let peeled = peel_casts(graph, wanted);
    let live_alias = live_vars(graph, block)
        .into_iter()
        .find(|v| src_aliases(graph, v, &peeled))?;
    if live_alias == *wanted {
        return Some(live_alias);
    }
    let Some(op) = producer_op(graph, wanted).cloned() else {
        return Some(live_alias);
    };
    let OpKind::Call {
        target,
        args,
        result_ty,
    } = op.kind
    else {
        return Some(live_alias);
    };
    if !is_identity_call(&target) || args.is_empty() {
        return Some(live_alias);
    }
    let mut replay_args = args;
    replay_args[0] = LinkArg::Value(live_alias);
    let result = graph.alloc_value_var();
    graph.blocks[block].operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::Call {
            target,
            args: replay_args,
            result_ty,
        },
    });
    Some(result)
}

fn map_after_args(
    graph: &FunctionGraph,
    block: usize,
    vec: &Variable,
    src_live: &Variable,
    after_args: &[LinkArg],
) -> Option<Vec<LinkArg>> {
    let mut mapped = Vec::with_capacity(after_args.len());
    for arg in after_args {
        match arg {
            LinkArg::Const(c) => mapped.push(LinkArg::Const(c.clone())),
            LinkArg::Value(v) if can_reach(graph, v, vec) || can_reach(graph, vec, v) => {
                mapped.push(LinkArg::Value(vec.clone()));
            }
            LinkArg::Value(v) if src_aliases(graph, v, src_live) => {
                let live = live_vars(graph, block)
                    .into_iter()
                    .find(|lv| src_aliases(graph, lv, v))?;
                mapped.push(LinkArg::Value(live));
            }
            LinkArg::Value(v) => {
                let live = live_vars(graph, block)
                    .into_iter()
                    .find(|lv| can_reach(graph, lv, v) || can_reach(graph, v, lv))?;
                mapped.push(LinkArg::Value(live));
            }
        }
    }
    Some(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ArrayGcKind, FunctionGraph, Link};

    fn helper_target(op: VecOp, kind: VecItemKind) -> CallTarget {
        CallTarget::function_path(vec_helper_path(op, kind).split("::"))
    }

    fn arraylen(base: &Variable) -> OpKind {
        OpKind::ArrayLen {
            base: base.clone(),
            array_type_id: Some("majit::object_ref_gcarray".into()),
            array: None,
            nolength: false,
            gckind: ArrayGcKind::Gc,
        }
    }

    fn arrayread(base: &Variable, index: &Variable) -> OpKind {
        OpKind::ArrayRead {
            base: base.clone(),
            index: index.clone(),
            item_ty: ValueType::Ref(None),
            array_type_id: Some("majit::object_ref_gcarray".into()),
            array: None,
            nolength: false,
            gckind: ArrayGcKind::Gc,
            pure: false,
        }
    }

    fn copy_loop_graph() -> FunctionGraph {
        let mut g = FunctionGraph::new("indexed_gcarray_copy");
        let start = g.startblock;
        let src = g.alloc_value_var();
        g.block_mut(start).inputargs.push(src.clone());
        let n = g.push_op_var(start, arraylen(&src), true).unwrap();
        let vec = g
            .push_op_var(
                start,
                OpKind::Call {
                    target: helper_target(VecOp::NewHint, VecItemKind::Ref),
                    args: crate::model::call_args(vec![n.clone()]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let (range_b, range_ins) = g.create_block_with_arg_vars(3);
        let zero = g.push_op_var(range_b, OpKind::ConstUInt(0), true).unwrap();
        let range = g
            .push_op_var(
                range_b,
                OpKind::Call {
                    target: CallTarget::function_path([crate::runtime_names::shims::RANGE]),
                    args: crate::model::call_args(vec![zero, range_ins[1].clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let it = g
            .push_op_var(
                range_b,
                OpKind::Call {
                    target: CallTarget::function_path(["core", "slice", "iter"]),
                    args: crate::model::call_args(vec![range]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (header, h_ins) = g.create_block_with_arg_vars(3);
        let next = g
            .push_op_var(
                header,
                OpKind::Call {
                    target: CallTarget::function_path(["__iter_next"]),
                    args: crate::model::call_args(vec![h_ins[2].clone()]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        let (body, b_ins) = g.create_block_with_arg_vars(4);
        let item = g
            .push_op_var(body, arrayread(&b_ins[0], &b_ins[3]), true)
            .unwrap();
        g.block_mut(body).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: helper_target(VecOp::Append, VecItemKind::Ref),
                args: crate::model::call_args(vec![b_ins[1].clone(), item]),
                result_ty: ValueType::Void,
            },
        });
        g.set_goto(start, range_b, vec![src, n, vec.clone()]);
        g.set_goto(
            range_b,
            header,
            vec![range_ins[0].clone(), range_ins[2].clone(), it],
        );
        let mut stop = Link::new_mixed(
            vec![LinkArg::Value(h_ins[1].clone())],
            g.returnblock,
            Some(ExitCase::Const(ConstValue::builtin("StopIteration"))),
        )
        .with_llexitcase_from_exitcase();
        stop.last_exception = Some(LinkArg::Value(g.alloc_value_var()));
        stop.last_exc_value = Some(LinkArg::Value(g.alloc_value_var()));
        let normal = Link::new_mixed(
            vec![
                LinkArg::Value(h_ins[0].clone()),
                LinkArg::Value(h_ins[1].clone()),
                LinkArg::Value(h_ins[2].clone()),
                LinkArg::Value(next),
            ],
            body,
            None,
        );
        g.set_control_flow_metadata(header, Some(ExitSwitch::LastException), vec![normal, stop]);
        g.set_goto(
            body,
            header,
            vec![b_ins[0].clone(), b_ins[1].clone(), b_ins[2].clone()],
        );
        g
    }

    fn count_leaf(g: &FunctionGraph, leaf: &str) -> usize {
        g.blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.last().map(String::as_str) == Some(leaf)
                )
            })
            .count()
    }

    #[test]
    fn rewrite_indexed_copy_loop_to_newempty_extend() {
        let mut g = copy_loop_graph();
        assert_eq!(rewire_indexed_gcarray_copy_loops(&mut g), 1);
        crate::model::clear_unreachable_blocks(&mut g);
        assert_eq!(count_leaf(&g, "ll_vec_newemptylist_r"), 1);
        assert_eq!(count_leaf(&g, "ll_vec_extend_r"), 1);
        assert_eq!(count_leaf(&g, "ll_vec_newlist_hint_r"), 0);
        assert_eq!(count_leaf(&g, "ll_vec_append_r"), 0);
        assert_eq!(count_leaf(&g, "__majit_range"), 0);
        assert_eq!(count_leaf(&g, "__iter_next"), 0);
        let live_backedge = g.blocks.iter().any(|b| {
            b.exits.iter().any(|link| {
                link.target.0 < g.blocks.len()
                    && g.blocks[link.target.0].operations.iter().any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::Call {
                                target: CallTarget::FunctionPath { segments, .. },
                                ..
                            } if is_iter_next_segments(segments)
                        )
                    })
            })
        });
        assert!(
            !live_backedge,
            "copy loop must lose its back-edge\n{}",
            g.dump()
        );
    }

    #[test]
    fn rewrite_declines_a_second_append() {
        let mut g = copy_loop_graph();
        let body = g
            .blocks
            .iter()
            .find(|b| {
                b.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if segments.last().map(String::as_str) == Some("ll_vec_append_r")
                    )
                })
            })
            .map(|b| b.id)
            .expect("append body");
        let dest = g.block(body).inputargs[1].clone();
        let extra = g.alloc_value_var();
        g.block_mut(body).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: helper_target(VecOp::Append, VecItemKind::Ref),
                args: crate::model::call_args(vec![dest, extra]),
                result_ty: ValueType::Void,
            },
        });
        assert_eq!(rewire_indexed_gcarray_copy_loops(&mut g), 0);
        assert_eq!(count_leaf(&g, "ll_vec_newlist_hint_r"), 1);
        assert_eq!(count_leaf(&g, "ll_vec_append_r"), 2);
    }
}
