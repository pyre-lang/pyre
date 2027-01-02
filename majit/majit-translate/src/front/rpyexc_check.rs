//! `v = f(..); if rpyexc_occurred() { .. }` → the exception exits of `f`.
//!
//! ## Positioning
//!
//! `rpython/translator/exceptiontransform.py`
//! `ExceptionTransformer.gen_exc_check` turns the exception link of a call
//! into this test for a backend with no exception edges. A Rust function
//! that calls a raising `fn(..) -> i64` callback spells the test itself.
//! The JIT works on the graph before that transform (`codewriter.py`
//! `transform_graph_to_jitcode` reads `c_last_exception` exits), so this
//! pass restores the link.
//!
//! The test cannot stay in a jitcode: a residual call that raises leaves
//! its exception to the `catch_exception` that follows it
//! (`pyjitpl.py` `handle_possible_exception`, `blackhole.py`
//! `handle_exception_in_frame`), and with no such exit it unwinds the frame
//! before the test runs.
//!
//! ## The rewrite (`rewire_rpyexc_checks`)
//!
//! Block A ends in a call and has one plain exit to B. B holds only the
//! `rpyexc_occurred()` call and forwards to C, which switches on the result.
//! A gets `LastException` exits: normal → the false arm, `Exception` → the
//! true arm. Bind an immediate rpyexc_fetch to the caught value via the
//! link, retaining the conversion from the exception word to its W value.
//! Other handlers implement the low-level checked-call ABI. Restore the
//! caught word on their incoming edge for the eventual exception fetch.
//!
//! A failed call defines no result on the exception edge. If the handler
//! consumes a sentinel, its value must come from the source or from
//! exceptiontransform.py error_value, never from the result's type.

use std::collections::HashMap;

use crate::flowspace::model::{ConstValue, Constant, Variable};
use crate::model::{
    ExitCase, ExitSwitch, FunctionGraph, Link, LinkArg, OpKind, exception_exitcase,
    last_exception_for_exitcase,
};
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;

/// The exception state test of the interpreter
/// (`pyre_object::interp_exceptions::rpyexc_occurred`).
const RPYEXC_OCCURRED: [&str; 2] = ["interp_exceptions", "rpyexc_occurred"];

fn is_rpyexc_occurred(kind: &OpKind) -> bool {
    let OpKind::Call { target, args, .. } = kind else {
        return false;
    };
    args.is_empty()
        && target.path_segments().is_some_and(|segments| {
            segments.len() >= RPYEXC_OCCURRED.len()
                && segments[segments.len() - RPYEXC_OCCURRED.len()..]
                    .iter()
                    .eq(RPYEXC_OCCURRED.iter())
        })
}

/// flatten.py insert_renamings copies the caught word into the handler's
/// register. The exception state has already been cleared by the catch.
fn binds_exception(graph: &FunctionGraph, raised: &Link) -> bool {
    let block = graph.block(raised.target);
    let Some(op) = block.operations.first() else {
        return false;
    };
    let OpKind::Call { target, args, .. } = &op.kind else {
        return false;
    };
    args.is_empty()
        && target.path_segments().is_some_and(|path| {
            path.into_iter()
                .eq(["pyre_object", "interp_exceptions", "rpyexc_fetch"])
        })
}

struct CheckSite {
    call_block: usize,
    normal: Link,
    raised: Link,
}

fn substitute(args: &[LinkArg], map: &HashMap<Variable, LinkArg>) -> Vec<LinkArg> {
    args.iter()
        .map(|arg| match arg {
            LinkArg::Value(var) => map.get(var).cloned().unwrap_or_else(|| arg.clone()),
            LinkArg::Const(_) => arg.clone(),
        })
        .collect()
}

fn typed_const(value: ConstValue, concretetype: LowLevelType) -> LinkArg {
    LinkArg::from(Constant::with_concretetype(value, concretetype))
}

fn find_site(graph: &FunctionGraph, call_block: usize) -> Option<CheckSite> {
    let a = &graph.blocks[call_block];
    let call = a.operations.last()?;
    let OpKind::Call { .. } = &call.kind else {
        return None;
    };
    let ([to_check], None) = (a.exits.as_slice(), &a.exitswitch) else {
        return None;
    };
    let b = &graph.blocks[to_check.target.0];
    let [check] = b.operations.as_slice() else {
        return None;
    };
    if to_check.exitcase.is_some() || !is_rpyexc_occurred(&check.kind) {
        return None;
    }
    let occurred = check.result.clone()?;
    let ([to_switch], None) = (b.exits.as_slice(), &b.exitswitch) else {
        return None;
    };
    let mut at_c: HashMap<Variable, LinkArg> = HashMap::new();
    let at_b: HashMap<Variable, LinkArg> = b
        .inputargs
        .iter()
        .cloned()
        .zip(to_check.args.iter().cloned())
        .collect();
    // The switch may sit in B itself or behind one forwarding link.
    let c = &graph.blocks[to_switch.target.0];
    for (input, arg) in c.inputargs.iter().zip(&to_switch.args) {
        at_c.insert(
            input.clone(),
            substitute(std::slice::from_ref(arg), &at_b)[0].clone(),
        );
    }
    let is_flag =
        |var: &Variable| matches!(at_c.get(var), Some(LinkArg::Value(value)) if *value == occurred);
    let tested = match c.operations.as_slice() {
        [] => None,
        [op] => {
            let OpKind::UnaryOp {
                op: name, operand, ..
            } = &op.kind
            else {
                return None;
            };
            if name != "bool" || !is_flag(operand) {
                return None;
            }
            Some(op.result.clone()?)
        }
        _ => return None,
    };
    let Some(ExitSwitch::Value(switch)) = &c.exitswitch else {
        return None;
    };
    if tested.as_ref() != Some(switch) && !is_flag(switch) {
        return None;
    }
    let [first, second] = c.exits.as_slice() else {
        return None;
    };
    let (raised, normal) = match (&first.exitcase, &second.exitcase) {
        (Some(ExitCase::Bool(true)), Some(ExitCase::Bool(false))) => (first, second),
        (Some(ExitCase::Bool(false)), Some(ExitCase::Bool(true))) => (second, first),
        _ => return None,
    };
    let arm = |link: &Link, flag: bool| {
        let mut map = at_c.clone();
        if let Some(tested) = &tested {
            map.insert(
                tested.clone(),
                typed_const(ConstValue::Bool(flag), LowLevelType::Bool),
            );
        }
        substitute(&link.args, &map)
            .into_iter()
            .map(|arg| match &arg {
                LinkArg::Value(var) if *var == occurred => {
                    typed_const(ConstValue::Bool(flag), LowLevelType::Bool)
                }
                _ => arg,
            })
            .collect::<Vec<_>>()
    };
    let normal_args = arm(normal, false);
    let raised_args = arm(raised, true);
    if let Some(result) = &call.result
        && raised_args
            .iter()
            .any(|arg| arg.as_variable() == Some(result))
    {
        return None;
    }
    Some(CheckSite {
        call_block,
        normal: Link::new_mixed(normal_args, normal.target, None),
        raised: Link::new_mixed(raised_args, raised.target, Some(exception_exitcase())),
    })
}

/// Rewrite every `rpyexc_occurred()` test that directly follows a call.
/// Returns the number of rewritten calls.
pub(crate) fn rewire_rpyexc_checks(graph: &mut FunctionGraph) -> usize {
    if !graph
        .blocks
        .iter()
        .any(|b| matches!(b.operations.as_slice(), [op] if is_rpyexc_occurred(&op.kind)))
    {
        return 0;
    }
    // MIR threads even a discarded call result through the branch. Remove
    // dead link columns first (simplify.py transform_dead_op_vars), so only
    // a real use of the failed result prevents the exception-edge rewrite.
    crate::model::prune_dead_phis(graph);
    let sites: Vec<CheckSite> = (0..graph.blocks.len())
        .filter_map(|block| find_site(graph, block))
        .collect();
    let count = sites.len();
    for site in sites {
        let CheckSite {
            call_block,
            normal,
            mut raised,
        } = site;
        let last_exception =
            last_exception_for_exitcase(&exception_exitcase(), || graph.alloc_value_var());
        raised.last_exception = Some(last_exception);
        let caught = LinkArg::Value(graph.alloc_value_var());
        raised.last_exc_value = Some(caught.clone());
        // Renaming a shared input would also change unrelated predecessors.
        if binds_exception(graph, &raised)
            && graph
                .blocks
                .iter()
                .flat_map(|b| &b.exits)
                .filter(|exit| exit.target == raised.target)
                .count()
                == 1
        {
            let input = graph.alloc_value_var();
            graph.push_inputarg_var(raised.target, input.clone());
            raised.args.push(caught);
            let op = &mut graph.block_mut(raised.target).operations[0];
            let OpKind::Call { target, args, .. } = &mut op.kind else {
                unreachable!()
            };
            *target = crate::model::CallTarget::function_path([
                "pyre_object",
                "interp_exceptions",
                "rpyexc_value",
            ]);
            args.push(LinkArg::Value(input));
        } else {
            // flatten.py generate_last_exc puts the caught word in this
            // continuation's register. The native checked ABI returns a
            // status and leaves the exception in exc_data for its caller
            // (exceptiontransform.py rpyexc_restore_exception).
            let (handler, mut inputs) = graph.create_block_with_arg_vars(raised.args.len() + 1);
            let value = inputs.pop().unwrap();
            graph.push_op_var(
                handler,
                OpKind::Call {
                    target: crate::model::CallTarget::function_path([
                        "pyre_interpreter",
                        "runtime_ops",
                        "rpyexc_restore_exception",
                    ]),
                    args: vec![LinkArg::Value(value)],
                    result_ty: crate::model::ValueType::Void,
                },
                false,
            );
            graph.set_goto(handler, raised.target, inputs);
            raised.target = handler;
            raised.args.push(caught);
        }
        let call_block = graph.blocks[call_block].id;
        graph.set_control_flow_metadata(
            call_block,
            Some(ExitSwitch::LastException),
            vec![normal, raised],
        );
    }
    if count != 0 {
        crate::model::clear_unreachable_blocks(graph);
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BlockId, CallTarget, ValueType, call_args};
    use crate::parse::GraphSpecialization;

    fn call(path: &[&str], args: Vec<Variable>, result_ty: ValueType) -> OpKind {
        OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: path.iter().map(|segment| segment.to_string()).collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: call_args(args),
            result_ty,
        }
    }

    /// `h = hash(); if rpyexc_occurred() { sink(h) } else { keep(h) }`.
    fn checked_hash(result_ty: ValueType) -> (FunctionGraph, BlockId, BlockId, BlockId) {
        let mut graph = FunctionGraph::new("checked_hash");
        let a = graph.startblock;
        let hash = graph
            .push_op_var(a, call(&["space_hash_w"], vec![], result_ty), true)
            .unwrap();
        let (b, b_in) = graph.create_block_with_arg_vars(1);
        let (c, c_in) = graph.create_block_with_arg_vars(2);
        let (raised, _) = graph.create_block_with_arg_vars(1);
        let (kept, _) = graph.create_block_with_arg_vars(1);
        graph.set_goto(a, b, vec![hash]);
        let occurred = graph
            .push_op_var(
                b,
                call(
                    &["pyre_object", "interp_exceptions", "rpyexc_occurred"],
                    vec![],
                    ValueType::Bool,
                ),
                true,
            )
            .unwrap();
        graph.set_goto(b, c, vec![b_in[0].clone(), occurred]);
        graph.set_branch(
            c,
            c_in[1].clone(),
            raised,
            vec![c_in[0].clone()],
            kept,
            vec![c_in[0].clone()],
        );
        for block in [raised, kept] {
            let ret = graph.returnblock;
            graph.set_goto(block, ret, graph.block(block).inputargs.clone());
        }
        (graph, a, raised, kept)
    }

    #[test]
    fn a_check_after_a_call_becomes_its_exception_exit() {
        let (mut graph, a, raised, kept) = checked_hash(ValueType::Int);
        let c = graph
            .blocks
            .iter_mut()
            .find(|b| b.exits.len() == 2)
            .unwrap();
        c.exits
            .iter_mut()
            .find(|e| e.target == raised)
            .unwrap()
            .args[0] = typed_const(ConstValue::Int(-7), LowLevelType::Signed);
        assert_eq!(rewire_rpyexc_checks(&mut graph), 1);
        let block = graph.block(a);
        assert_eq!(block.exitswitch, Some(ExitSwitch::LastException));
        let [normal, exc] = block.exits.as_slice() else {
            panic!("two exits: {}", graph.dump());
        };
        let result = block.operations.last().unwrap().result.clone().unwrap();
        assert_eq!(
            (normal.target, normal.args.as_slice()),
            (kept, &[LinkArg::Value(result)][..])
        );
        let handler = graph.block(exc.target);
        assert_eq!(handler.exits[0].target, raised);
        assert_eq!(exc.args.last(), exc.last_exc_value.as_ref());
        let OpKind::Call { target, args, .. } = &handler.operations[0].kind else {
            panic!()
        };
        assert_eq!(
            target.path_segments().unwrap().last().copied(),
            Some("rpyexc_restore_exception")
        );
        assert_eq!(args[0].as_variable(), handler.inputargs.last());
        assert_eq!(
            handler.exits[0].args[0].as_variable(),
            handler.inputargs.first()
        );
        assert!(exc.catches_all_exceptions());
        assert!(
            matches!(&exc.args[0], LinkArg::Const(sentinel) if sentinel.value == ConstValue::Int(-7)),
            "the raised arm takes no call result: {:?}",
            exc.args
        );
        assert!(
            !graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(|op| is_rpyexc_occurred(&op.kind)),
            "the test is gone: {}",
            graph.dump()
        );
    }

    #[test]
    fn handler_fetch_uses_the_caught_word() {
        let (mut graph, a, raised, _) = checked_hash(ValueType::Int);
        let c = graph
            .blocks
            .iter_mut()
            .find(|b| b.exits.len() == 2)
            .unwrap();
        c.exits
            .iter_mut()
            .find(|e| e.target == raised)
            .unwrap()
            .args
            .clear();
        graph.block_mut(raised).inputargs.clear();
        let value = graph
            .push_op_var(
                raised,
                call(
                    &["pyre_object", "interp_exceptions", "rpyexc_fetch"],
                    vec![],
                    ValueType::Ref(None),
                ),
                true,
            )
            .unwrap();
        graph.set_goto(raised, graph.returnblock, vec![value]);
        assert_eq!(rewire_rpyexc_checks(&mut graph), 1);
        let edge = &graph.block(a).exits[1];
        assert_eq!(edge.args.first(), edge.last_exc_value.as_ref());
        let handler = graph.block(raised);
        let OpKind::Call { target, args, .. } = &handler.operations[0].kind else {
            panic!()
        };
        assert_eq!(
            target.path_segments().unwrap().last().copied().unwrap(),
            "rpyexc_value"
        );
        assert_eq!(args[0].as_variable(), handler.inputargs.first());
    }

    #[test]
    fn an_integer_result_on_the_raised_arm_has_no_assumed_sentinel() {
        let (mut graph, ..) = checked_hash(ValueType::Int);
        assert_eq!(rewire_rpyexc_checks(&mut graph), 0);
    }

    #[test]
    fn a_reference_result_read_by_the_raised_arm_keeps_the_check() {
        let (mut graph, ..) = checked_hash(ValueType::Ref(None));
        assert_eq!(rewire_rpyexc_checks(&mut graph), 0);
    }
}
