//! Bridges and redirections installed while other threads run the code they
//! overwrite. Own process: the GIL-disabled mode is process-global and
//! one-way.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use majit_backend::{Backend, JitCellToken, make_resume_guard_descr_typed};
use majit_gc::{gc_sync, rgil, shadow_stack};
use majit_ir::descr::make_finish_descr;
use majit_ir::operand::Operand;
use majit_ir::{
    CompileArena, DescrRef, InputArg, InputArgRc, Op, OpCode, OpRc, OpRef, Type, Value,
};

use super::TestBackend;

const WORKERS: usize = 3;
const ROUNDS: i64 = 40;
const INPUT: i64 = 7;
const BRIDGE_ADDEND: i64 = 100;
const REDIRECT_ADDEND: i64 = 1000;

fn op(opcode: OpCode, args: &[Operand], pos: OpRef) -> OpRc {
    let op = OpRc::new(Op::new(opcode, args));
    op.pos().set(pos);
    op
}

fn finish(result: Operand, pos: u32) -> OpRc {
    let op = op(OpCode::Finish, &[result], OpRef::void_op(pos));
    op.setdescr(make_finish_descr(0, vec![Type::Int]));
    op
}

/// `i1 = int_add(i0, addend)` / `finish(i1)`.
fn add_and_finish(addend: i64, arena: &CompileArena) -> (Vec<InputArgRc>, Vec<OpRc>) {
    let i0 = InputArg::new_int_rc(0);
    let add = op(
        OpCode::IntAdd,
        &[
            Operand::from_bound_inputarg(&i0),
            Operand::from_opref_in(OpRef::const_int(addend), arena),
        ],
        OpRef::int_op(10),
    );
    let finish = finish(Operand::from_bound_op(&add), 11);
    (vec![i0], vec![add, finish])
}

/// `guard_true(i0 == 1) [i0]` / `finish(i0)`. [`INPUT`] fails the guard.
fn compile_guarded(backend: &TestBackend, token: &JitCellToken) -> DescrRef {
    let arena = CompileArena::new();
    let i0 = InputArg::new_int_rc(0);
    let arg = Operand::from_bound_inputarg(&i0);
    let eq = op(
        OpCode::IntEq,
        &[
            arg.clone(),
            Operand::from_opref_in(OpRef::const_int(1), &arena),
        ],
        OpRef::int_op(1),
    );
    let guard = op(
        OpCode::GuardTrue,
        &[Operand::from_bound_op(&eq)],
        OpRef::void_op(2),
    );
    let descr = make_resume_guard_descr_typed(vec![Type::Int]);
    guard.set_fail_arg_types(vec![Type::Int]);
    guard.setfailargs(vec![arg.clone()].into());
    guard.setdescr(descr.clone());
    let finish = finish(arg, 3);
    backend
        .compile_loop(&[i0], &[eq, guard, finish], token)
        .expect("compile the guarded loop");
    descr
}

fn compile_add(backend: &TestBackend, token: &JitCellToken, addend: i64) {
    let arena = CompileArena::new();
    let (inputargs, ops) = add_and_finish(addend, &arena);
    backend
        .compile_loop(&inputargs, &ops, token)
        .expect("compile the replacement loop");
}

fn attach_bridge(backend: &TestBackend, token: &JitCellToken, guard: &DescrRef) {
    let arena = CompileArena::new();
    let (inputargs, ops) = add_and_finish(BRIDGE_ADDEND, &arena);
    backend
        .compile_bridge(guard.as_fail_descr().unwrap(), &inputargs, &ops, token)
        .expect("compile the bridge");
}

fn register_mutator() {
    shadow_stack::register_mutator();
    gc_sync::register_thread();
}

/// 0: the guard failed, 1: its bridge ran, 2: the entry was redirected.
fn stage_of(backend: &TestBackend, token: &JitCellToken) -> usize {
    let frame = backend.execute_token(token, &[Value::Int(INPUT)]);
    let value = backend.get_int_value(&frame, 0);
    let finished = backend.get_latest_descr(&frame).is_finish();
    match (value - INPUT, finished) {
        (0, false) => 0,
        (BRIDGE_ADDEND, true) => 1,
        (REDIRECT_ADDEND, true) => 2,
        other => panic!("compiled code returned {other:?}"),
    }
}

/// Wait until every worker has completed `runs` more executions.
fn let_workers_run(completed: &[AtomicUsize], runs: usize) {
    let start: Vec<usize> = completed
        .iter()
        .map(|c| c.load(Ordering::Acquire))
        .collect();
    let _outside = gc_sync::before_external_block();
    let t0 = Instant::now();
    while completed
        .iter()
        .zip(&start)
        .any(|(c, s)| c.load(Ordering::Acquire) < s + runs)
    {
        assert!(t0.elapsed() < Duration::from_secs(30), "a worker stopped");
        thread::yield_now();
    }
}

#[test]
fn code_is_patched_while_other_threads_run_it() {
    rgil::disable_gil();
    register_mutator();
    let backend = Arc::new(TestBackend::new());
    backend.attach_default_test_descrs();

    for round in 0..ROUNDS {
        let token = Arc::new(JitCellToken::new(round * 2));
        let guard = compile_guarded(&backend, &token);
        let replacement = JitCellToken::new(round * 2 + 1);
        compile_add(&backend, &replacement, REDIRECT_ADDEND);

        let done = Arc::new(AtomicBool::new(false));
        let completed: Arc<Vec<AtomicUsize>> =
            Arc::new((0..WORKERS).map(|_| AtomicUsize::new(0)).collect());
        let workers: Vec<_> = (0..WORKERS)
            .map(|worker| {
                let (backend, token) = (backend.clone(), token.clone());
                let (done, completed) = (done.clone(), completed.clone());
                thread::spawn(move || {
                    register_mutator();
                    let mut stage = 0;
                    while !done.load(Ordering::Acquire) {
                        let now = stage_of(&backend, &token);
                        assert!(now >= stage, "stage {stage} was followed by {now}");
                        stage = now;
                        completed[worker].fetch_add(1, Ordering::Release);
                        gc_sync::safepoint_poll();
                    }
                    gc_sync::gc_thread_die();
                    stage
                })
            })
            .collect();

        let_workers_run(&completed, 3);
        attach_bridge(&backend, &token, &guard);
        assert_eq!(stage_of(&backend, &token), 1);
        let_workers_run(&completed, 3);
        backend
            .redirect_call_assembler(&token, &replacement)
            .expect("redirect");
        assert_eq!(stage_of(&backend, &token), 2);
        let_workers_run(&completed, 3);
        done.store(true, Ordering::Release);

        let _outside = gc_sync::before_external_block();
        for worker in workers {
            assert_eq!(worker.join().unwrap(), 2);
        }
    }
    gc_sync::gc_thread_die();
}
