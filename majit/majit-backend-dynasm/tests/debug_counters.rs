//! `x86/test/test_runner.py` `TestDebuggingAssembler.test_debugger_on`:
//! compile a small loop with `_debug` on, run it, and check the `'l'`
//! counter equals the number of times the LABEL is entered.

mod common;

use std::sync::atomic::Ordering;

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

    let n_counters = backend.loop_run_counters_len();
    let mut label_counts = Vec::new();
    let mut saw_entry_one = false;
    for i in 0..n_counters {
        let c = backend.get_loop_run_counters(i);
        let count = c.i.load(Ordering::Relaxed);
        if c.type_ == b'l' {
            label_counts.push(count);
        }
        if c.type_ == b'e' && count == 1 {
            saw_entry_one = true;
        }
    }
    assert_eq!(label_counts, vec![n], "l counters");
    assert!(saw_entry_one, "entry counter");

    let runs = backend.get_all_loop_runs();
    assert_eq!(runs.len(), n_counters);
    for (i, run) in runs.iter().enumerate() {
        let c = backend.get_loop_run_counters(i);
        assert_eq!(run.type_, c.type_);
        assert_eq!(run.number, c.number);
        assert_eq!(run.counter, c.i.load(Ordering::Relaxed));
    }

    let mut off = DynasmBackend::new();
    off.attach_default_test_descrs();
    off.setup_once();
    off.set_debug(false);
    let token = compile_add_until_five(&mut off);
    let frame = off.execute_token(&token, &[Value::Int(0)]);
    assert_eq!(off.get_int_value(&frame, 0), 5);
    assert_eq!(
        off.loop_run_counters_len(),
        0,
        "debug off must not register counters"
    );
    assert!(off.get_all_loop_runs().is_empty());
}

#[test]
fn finish_once_resets_every_counter_i_to_zero() {
    let mut backend = DynasmBackend::new();
    backend.attach_default_test_descrs();
    backend.setup_once();
    backend.set_debug(true);

    let token = compile_add_until_five(&mut backend);
    let frame = backend.execute_token(&token, &[Value::Int(0)]);
    assert_eq!(backend.get_int_value(&frame, 0), 5);

    let n = backend.loop_run_counters_len();
    assert!(n > 0);
    assert!(
        (0..n).any(|i| backend.get_loop_run_counters(i).i.load(Ordering::Relaxed) > 0),
        "expected a live counter before finish_once"
    );

    backend.finish_once();
    for i in 0..n {
        assert_eq!(
            backend.get_loop_run_counters(i).i.load(Ordering::Relaxed),
            0,
            "counter {i} not reset"
        );
    }
}
