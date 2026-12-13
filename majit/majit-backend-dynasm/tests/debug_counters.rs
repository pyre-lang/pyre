//! `x86/test/test_runner.py` `TestDebuggingAssembler.test_debugger_on`:
//! compile a small loop with `_debug` on, run it, and check the `'l'`
//! counter equals the number of times the LABEL is entered.

mod common;

use majit_backend::{Backend, JitCellToken};
use majit_backend_dynasm::runner::DynasmBackend;
use majit_ir::forwarding::bound_operand_from_opref;
use majit_ir::{
    CompileArena, InputArg, Op, OpCode, OpRc, OpRef, Type, Value, make_loop_target_descr,
};

fn compile_add_until_five(backend: &mut DynasmBackend) -> JitCellToken {
    let arena = CompileArena::new();
    let rb = |r| bound_operand_from_opref(r, &arena);
    let token = JitCellToken::new(1);
    let inputargs = vec![InputArg::from_type_rc(Type::Int, 0)];
    let loop_descr = make_loop_target_descr(token.number() as u64, false);

    let label_op = Op::new(OpCode::Label, &[rb(OpRef::input_arg_int(0))]);
    label_op.pos().set(OpRef::void_op(100));
    label_op.setdescr(loop_descr.clone());

    let add_op = Op::new(
        OpCode::IntAdd,
        &[rb(OpRef::input_arg_int(0)), rb(OpRef::const_int(1))],
    );
    add_op.pos().set(OpRef::int_op(1));

    let lt_op = Op::new(
        OpCode::IntLt,
        &[rb(OpRef::int_op(1)), rb(OpRef::const_int(5))],
    );
    lt_op.pos().set(OpRef::int_op(2));

    let guard_op = Op::new(OpCode::GuardTrue, &[rb(OpRef::int_op(2))]);
    guard_op.pos().set(OpRef::void_op(3));
    guard_op.set_fail_arg_types(vec![Type::Int]);
    guard_op.setfailargs(vec![rb(OpRef::int_op(1))].into());

    let jump_op = Op::new(OpCode::Jump, &[rb(OpRef::int_op(1))]);
    jump_op.pos().set(OpRef::void_op(4));
    jump_op.setdescr(loop_descr);

    let ops_rc: Vec<OpRc> = vec![label_op, add_op, lt_op, guard_op, jump_op]
        .into_iter()
        .map(OpRc::new)
        .collect();
    common::rebind_trace_arg_boxes(&inputargs, &ops_rc);
    backend
        .compile_loop(&inputargs, &ops_rc, &token)
        .expect("compile_loop");
    token
}

#[test]
fn loop_label_counter_equals_iteration_count_when_debug_on() {
    let mut backend = DynasmBackend::new();
    backend.attach_default_test_descrs();
    backend.setup_once();
    backend.set_debug(true);

    let token = compile_add_until_five(&mut backend);
    // 0→1→2→3→4→5: LABEL is entered 5 times, then the guard fails.
    let n = 5;
    let frame = backend.execute_token(&token, &[Value::Int(0)]);
    assert!(!backend.get_latest_descr(&frame).is_finish());
    assert_eq!(backend.get_int_value(&frame, 0), 5);

    let counters = backend.get_loop_run_counters();
    let label_counts: Vec<i64> = counters
        .iter()
        .filter(|(tp, _, _)| *tp == b'l')
        .map(|(_, _, i)| *i)
        .collect();
    assert_eq!(label_counts, vec![n], "l counters: {counters:?}");
    assert!(
        counters.iter().any(|(tp, _, i)| *tp == b'e' && *i == 1),
        "entry counter: {counters:?}"
    );

    let mut off = DynasmBackend::new();
    off.attach_default_test_descrs();
    off.setup_once();
    off.set_debug(false);
    let token = compile_add_until_five(&mut off);
    let frame = off.execute_token(&token, &[Value::Int(0)]);
    assert_eq!(off.get_int_value(&frame, 0), 5);
    assert!(
        off.get_loop_run_counters().is_empty(),
        "debug off must not register counters: {:?}",
        off.get_loop_run_counters()
    );
    assert!(off.get_all_loop_runs().is_empty());
}
