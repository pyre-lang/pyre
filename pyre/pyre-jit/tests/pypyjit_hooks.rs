//! End-to-end tests for `pypyjit` compile, bridge, abort, and
//! `trace_too_long` hooks (`pypy/module/pypyjit/test/test_jit_hook.py`).

use std::sync::Mutex;

use pyre_interpreter::pyframe::PyFrame;
use pyre_interpreter::{Mode, alloc_execution_context, compile_source_with_filename};
use pyre_jit::eval::init_jit_hooks;

static PYPYJIT_HOOK_TEST_LOCK: Mutex<()> = Mutex::new(());

fn run_py_on_worker(source: impl Into<String>, filename: &'static str) {
    let source = source.into();
    let _lock = PYPYJIT_HOOK_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            static INIT: std::sync::Once = std::sync::Once::new();
            INIT.call_once(|| {
                pyre_module::register();
                pyre_interpreter::importing::install_builtin_modules();
                init_jit_hooks();
            });
            let ec = alloc_execution_context();
            pyre_interpreter::call::set_last_exec_ctx(ec.as_mut_ptr());
            let code = compile_source_with_filename(&source, Mode::Exec, filename)
                .expect("compile failed");
            let mut frame = PyFrame::new_with_context(code, ec).expect("frame setup failed");
            if let Err(e) = frame.run() {
                panic!(
                    "python execution failed: {:?} ({})",
                    e.kind,
                    e.message_text()
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn pypyjit_compile_hook_loop_bridge_and_options() {
    const EXPECT_OP_OFFSETS: bool = cfg!(all(
        feature = "dynasm",
        not(feature = "cranelift"),
        not(target_arch = "wasm32"),
    ));
    let source = format!(
        "EXPECT_OP_OFFSETS = {}\n{}",
        if EXPECT_OP_OFFSETS { "True" } else { "False" },
        r#"
import pypyjit

pypyjit.releaseall()
pypyjit.set_param("default")
pypyjit.set_param(threshold=10, trace_eagerness=5)
events = []
inside_hook = [False]
reentered = [False]
try:
    def hook(info):
        if inside_hook[0]:
            reentered[0] = True
        inside_hook[0] = True
        try:
            events.append(info)
            # Non-reentrancy: running a hot loop inside the hook must not recurse.
            s = 0
            for j in range(30):
                s += j
            return s
        finally:
            inside_hook[0] = False

    pypyjit.set_compile_hook(hook)

    def f(n):
        acc = 0
        for i in range(n):
            if i < 40:
                acc += i
            else:
                acc -= i
        return acc

    f(120)
    assert not reentered[0], "compile hook must not be reentrant"
    loops = [e for e in events if e.type == "loop" and e.jitdriver_name == "pypyjit"]
    assert loops, (
        f"expected at least one loop compile event, got {events!r}, "
        f"counters={pypyjit.get_stats_snapshot().counters!r}"
    )
    li = loops[0]
    assert isinstance(li, pypyjit.JitLoopInfo), f"type={type(li)}"
    assert isinstance(li.greenkey, tuple) and len(li.greenkey) == 3, f"gk={li.greenkey!r}"
    assert li.greenkey[0].co_name == "f", f"co_name={li.greenkey[0]!r}"
    assert isinstance(li.greenkey[1], int), f"gk1={li.greenkey[1]!r}"
    assert isinstance(li.greenkey[2], bool), f"gk2={li.greenkey[2]!r}"
    assert isinstance(li.loop_no, int), f"loop_no={li.loop_no!r}"
    assert li.asmaddr > 0 and li.asmlen > 0, f"asmaddr={li.asmaddr!r} asmlen={li.asmlen!r}"
    assert isinstance(li.operations, list) and len(li.operations) > 0, f"ops={li.operations!r}"
    assert any(isinstance(op, pypyjit.ResOperation) for op in li.operations), f"ops={li.operations!r}"
    dmps = [op for op in li.operations if isinstance(op, pypyjit.DebugMergePoint)]
    if dmps:
        dmp = dmps[0]
        assert dmp.jitdriver_name == "pypyjit", dmp.jitdriver_name
        assert dmp.pycode.co_name == "f", dmp.pycode
        assert isinstance(dmp.bytecode_no, int), dmp.bytecode_no
        assert isinstance(dmp.call_depth, int), dmp.call_depth
        assert isinstance(dmp.call_id, int), dmp.call_id
        assert isinstance(dmp.greenkey, tuple) and len(dmp.greenkey) == 3, dmp.greenkey
    guards = [op for op in li.operations if isinstance(op, pypyjit.GuardOp)]
    assert guards, f"expected GuardOp entries in {li.operations!r}"
    assert isinstance(guards[0].hash, int), guards[0].hash
    assert isinstance(guards[0].name, str) and guards[0].name.startswith("guard_"), guards[0].name
    assert isinstance(guards[0].offset, int), guards[0].offset
    if EXPECT_OP_OFFSETS:
        assert any(op.offset > 0 for op in li.operations if op.name != "debug_merge_point"), (
            f"expected non-zero op offsets on dynasm, got {[op.offset for op in li.operations]!r}"
        )
    assert isinstance(repr(li.operations[0]), str), repr(li.operations[0])
    assert any(repr(op).startswith("debug_merge_point(") for op in dmps) or not dmps, dmps
    guard_repr = repr(guards[0])
    assert guard_repr.startswith("guard_"), guard_repr
    assert "descr=" in guard_repr and guard_repr.index("descr=") < guard_repr.index(")"), guard_repr
    try:
        _ = li.bridge_no
        assert False, "expected TypeError for loop bridge_no"
    except TypeError:
        pass

    bridges = [e for e in events if e.type == "bridge"]
    assert bridges, (
        f"expected at least one bridge compile event, got {[e.type for e in events]!r}, "
        f"counters={pypyjit.get_stats_snapshot().counters!r}"
    )
    br = bridges[0]
    assert br.greenkey is None, f"br.greenkey={br.greenkey!r}"
    assert isinstance(br.bridge_no, int), f"br.bridge_no={br.bridge_no!r}"

    # operations=False omits the wrapped op list.
    events.clear()
    pypyjit.set_compile_hook(hook, operations=False)
    def g(n):
        s = 0
        for i in range(n):
            s += i * 2
        return s
    g(40)
    assert events, "expected compile hook event with operations=False"
    assert all(e.operations is None for e in events), f"expected None ops, got {[e.operations for e in events]!r}"

    # Exceptions inside hook are written as unraisable and clear in_recursion.
    calls = []
    def bad_hook(info):
        calls.append(info.type)
        raise RuntimeError("boom inside jit hook")
    pypyjit.set_compile_hook(bad_hook)
    def h1(n):
        s = 0
        for i in range(n):
            s += i + 1
        return s
    def h2(n):
        s = 0
        for i in range(n):
            s += i + 2
        return s
    h1(40)
    h2(40)
    assert len(calls) >= 2, f"expected hook to stay armed after error, got {calls!r}"

    # Hook that clears itself and raises still writes unraisable cleanly.
    self_clear = []
    def clearing_hook(info):
        self_clear.append(info.type)
        pypyjit.set_compile_hook(None)
        raise RuntimeError("boom after self-clear")
    pypyjit.set_compile_hook(clearing_hook)
    def h3(n):
        s = 0
        for i in range(n):
            s += i + 3
        return s
    h3(40)
    assert len(self_clear) == 1, f"expected single call after self-clear, got {self_clear!r}"
finally:
    pypyjit.set_compile_hook(None)
    pypyjit.set_param("default")
    pypyjit.releaseall()
"#,
    );
    run_py_on_worker(source, "pypyjit_compile_hook_test.py");
}

#[test]
fn pypyjit_abort_and_trace_too_long_hooks() {
    run_py_on_worker(
        r#"
import pypyjit

pypyjit.releaseall()
pypyjit.set_param("default")
pypyjit.set_param(threshold=5, trace_limit=250, function_threshold=1)
aborts = []
too_long = []
try:
    def on_abort(jd_name, greenkey, reason, operations):
        aborts.append((jd_name, greenkey, reason, operations))

    def on_too_long(jd_name, greenkey):
        too_long.append((jd_name, greenkey))

    pypyjit.set_abort_hook(on_abort)
    pypyjit.set_trace_too_long_hook(on_too_long)

    def driver(n):
        def big_body(x):
            acc = x
            for j in range(15):
                acc = acc + j
                acc = acc ^ (j + 1)
                acc = acc + (j * 2)
                acc = acc - (j // 2)
            return acc

        s = 0
        for k in range(n):
            s += big_body(k)
        return s

    driver(30)
    assert aborts, (
        f"expected abort hook to fire for trace_limit=250, "
        f"counters={pypyjit.get_stats_snapshot().counters!r}"
    )
    jd_name, gk, reason, ops = aborts[0]
    assert jd_name == "pypyjit", jd_name
    assert isinstance(gk, tuple) and len(gk) == 3, gk
    assert reason == "ABORT_TOO_LONG", reason
    assert isinstance(ops, list) and len(ops) > 0, ops
    assert too_long, (
        f"expected on_trace_too_long to fire, aborts={[(a[0], a[1], a[2], len(a[3])) for a in aborts]!r}, "
        f"counters={pypyjit.get_stats_snapshot().counters!r}"
    )
    tl_jd, tl_gk = too_long[0]
    assert tl_jd == "pypyjit", tl_jd
    assert isinstance(tl_gk, tuple) and len(tl_gk) == 3, tl_gk

    # A loop that is too long without an inlined callee to blame is cut into
    # segments. Every compiled segment also ends in an abort.
    def long_loop(n):
        s = 0
        for k in range(n):
            s = s + k
            s = (s ^ 3) + (s & 4) - (k | 3)
            s = (s ^ 4) + (s & 5) - (k | 4)
            s = (s ^ 5) + (s & 6) - (k | 5)
            s = (s ^ 6) + (s & 7) - (k | 6)
            s = (s ^ 7) + (s & 8) - (k | 7)
            s = (s ^ 8) + (s & 9) - (k | 8)
            s = (s ^ 9) + (s & 10) - (k | 9)
            s = (s ^ 10) + (s & 11) - (k | 10)
            s = (s ^ 11) + (s & 12) - (k | 11)
            s = (s ^ 12) + (s & 13) - (k | 12)
            s = (s ^ 13) + (s & 14) - (k | 13)
            s = (s ^ 14) + (s & 15) - (k | 14)
            s = (s ^ 15) + (s & 16) - (k | 15)
            s = (s ^ 16) + (s & 17) - (k | 16)
            s = (s ^ 17) + (s & 18) - (k | 17)
            s = (s ^ 18) + (s & 19) - (k | 18)
            s = (s ^ 19) + (s & 20) - (k | 19)
            s = (s ^ 20) + (s & 21) - (k | 20)
            s = (s ^ 21) + (s & 22) - (k | 21)
            s = (s ^ 22) + (s & 23) - (k | 22)
            s = (s ^ 23) + (s & 24) - (k | 23)
            s = (s ^ 24) + (s & 25) - (k | 24)
            s = (s ^ 25) + (s & 26) - (k | 25)
            s = (s ^ 26) + (s & 27) - (k | 26)
            s = (s ^ 27) + (s & 28) - (k | 27)
            s = (s ^ 28) + (s & 29) - (k | 28)
            s = (s ^ 29) + (s & 30) - (k | 29)
            s = (s ^ 30) + (s & 31) - (k | 30)
            s = (s ^ 31) + (s & 32) - (k | 31)
            s = (s ^ 32) + (s & 33) - (k | 32)
        return s

    del aborts[:]
    long_loop(60)
    segmented = [a for a in aborts if a[2] == "ABORT_SEGMENTED_TRACE"]
    assert segmented, (
        f"expected on_abort for a segmented loop, aborts={[(a[1], a[2], len(a[3])) for a in aborts]!r}, "
        f"counters={pypyjit.get_stats_snapshot().counters!r}"
    )
    assert isinstance(segmented[0][1], tuple) and len(segmented[0][1]) == 3, segmented[0][1]
    assert len(segmented[0][3]) > 0
finally:
    pypyjit.set_abort_hook(None)
    pypyjit.set_trace_too_long_hook(None)
    pypyjit.set_param("default")
    pypyjit.releaseall()
"#,
        "pypyjit_abort_hook_test.py",
    );
}

/// The hook runs Python code, so another thread can compile meanwhile.
#[test]
fn pypyjit_compile_hook_waits_for_a_thread_that_compiles() {
    run_py_on_worker(
        r#"
import _thread
import pypyjit

pypyjit.releaseall()
pypyjit.set_param("default")
pypyjit.set_param(threshold=10, trace_eagerness=5)

def countdown(n):
    s = 1
    while n:
        s = (s * 5 + n) & 0xffff
        n -= 1
    return s

def add_up(n):
    s = 0
    for i in range(n):
        s = (s + i * 3) & 0xffff
    return s

waited = []

def worker(finished):
    try:
        countdown(300)
    finally:
        finished.release()

def hook(info):
    if waited:
        return
    waited.append(False)
    finished = _thread.allocate_lock()
    finished.acquire()
    _thread.start_new_thread(worker, (finished,))
    waited[0] = finished.acquire(timeout=60)

try:
    pypyjit.set_compile_hook(hook)
    add_up(300)
finally:
    pypyjit.set_compile_hook(None)
    pypyjit.set_param("default")
assert waited == [True], waited
"#,
        "<pypyjit-hook-thread-test>",
    );
}
