//! Internal `PYRE_GIL=0` switch: `sys._is_gil_enabled`, `sys.flags.gil`,
//! threaded allocation, and compiled code that several threads run at once.

// `pyre-dynasm` is `required-features = ["dynasm"]`, so under
// `--no-default-features` the binary does not exist and `CARGO_BIN_EXE_…` is
// unset — which would be a compile error rather than a skip. Compile this file
// to nothing in that configuration instead.

use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

/// The dynasm-backend `pyre` binary cargo built for this test.
const PYRE: &str = env!("CARGO_BIN_EXE_pyre-dynasm");

const GIL_STATUS: &str = "import sys; print(sys._is_gil_enabled(), sys.flags.gil)\n";

const THREADED_ALLOC: &str = r#"
import threading

def work(tid):
    acc = 0
    items = []
    for i in range(20000):
        s = str(i)
        t = (tid, i)
        items.append((i, s, t))
        acc += i + len(s) + t[0] + t[1]
    return acc

expected = 0
for i in range(4):
    expected += work(i)
res = [None] * 4

def run(i):
    res[i] = work(i)

threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(sum(res), expected)
"#;

// A function-entry door and a back-edge door (jd0), and the `tuple.hash`
// driver's loop over a 40-item tuple.
const JIT_LOOP: &str = r#"
def f(n):
    return n + 1

s = 0
for _ in range(3000):
    s = f(s)
t = tuple(range(40))
h = 0
for _ in range(3000):
    h ^= hash(t)
print(s)
"#;

fn pyre_command() -> Command {
    let mut command = Command::new(PYRE);
    for flag in [
        "MAJIT_STATS",
        "MAJIT_LOG",
        "PYRE_MC_DIAG",
        "PYRE_GC_DIAG",
        "PYRE_FBW_SPEC_CENSUS",
        "PYRE_CELL_CENSUS",
        "PYRE_FBW_DEPTH_CENSUS",
        "PYRE_GIL",
    ] {
        command.env_remove(flag);
    }
    command
}

fn stdout_of(args: &[&str], env: &[(&str, &str)]) -> String {
    let mut command = pyre_command();
    command.args(args);
    for (key, value) in env {
        command.env(key, value);
    }
    let out = command.output().expect("spawn pyre-dynasm");
    report_success(&out)
}

fn stdout_of_source_timeout(name: &str, source: &str, env: &[(&str, &str)], secs: u64) -> String {
    let mut path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    path.push(name);
    std::fs::write(&path, source).expect("write the program under test");
    let mut command = pyre_command();
    command.arg(&path);
    for (key, value) in env {
        command.env(key, value);
    }
    command.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn pyre-dynasm");
    let deadline = Instant::now() + Duration::from_secs(secs);
    while child.try_wait().expect("query child status").is_none() {
        if Instant::now() >= deadline {
            let _ = child.kill();
            let output = child.wait_with_output().expect("reap hung child");
            panic!(
                "timed out after {secs}s\n--- stdout ---\n{}\n--- stderr ---\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let out = child.wait_with_output().expect("reap child");
    report_success(&out)
}

fn report_success(out: &Output) -> String {
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let report = format!(
        "exited {:?}\n--- stdout ---\n{stdout}\n--- stderr ---\n{}",
        out.status,
        stderr.lines().rev().take(40).collect::<Vec<_>>().join("\n"),
    );
    assert!(!stderr.contains("panicked at"), "{report}");
    assert!(out.status.success(), "{report}");
    stdout.trim().to_string()
}

#[test]
fn default_env_reports_gil_enabled() {
    assert_eq!(stdout_of(&["-c", GIL_STATUS], &[]), "True 1");
}

#[test]
fn pyre_gil_zero_reports_gil_disabled() {
    assert_eq!(
        stdout_of(&["-c", GIL_STATUS], &[("PYRE_GIL", "0")]),
        "False 0"
    );
}

#[test]
fn pyre_gil_zero_threaded_alloc_checksum_matches_serial() {
    let out = stdout_of_source_timeout(
        "gil_env_switch_threaded.py",
        THREADED_ALLOC,
        &[("PYRE_GIL", "0")],
        120,
    );
    let mut parts = out.split_whitespace();
    let threaded = parts.next().expect("threaded sum");
    let serial = parts.next().expect("serial sum");
    assert_eq!(threaded, serial, "{out}");
    assert!(parts.next().is_none(), "{out}");
}

#[cfg(unix)]
#[test]
fn pyre_gil_zero_serializes_signal_actions_with_worker_tickers() {
    let source = r#"
import signal
import threading
import time

handled = 0
results = [None] * 4

def handle_usr1(signum, frame):
    global handled
    handled += 1

def run(tid):
    x = 0
    for _ in range(2_000_000):
        x += 1
    results[tid] = x

workers = [threading.Thread(target=run, args=(tid,)) for tid in range(4)]
for worker in workers:
    worker.start()
signal.signal(signal.SIGUSR1, handle_usr1)
for _ in range(200):
    signal.raise_signal(signal.SIGUSR1)
    time.sleep(0.001)
for worker in workers:
    worker.join()
print(handled, sum(results))
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_signal_actions.py",
            source,
            &[("PYRE_GIL", "0")],
            120,
        ),
        "200 8000000"
    );
}

#[cfg(unix)]
#[test]
fn pyre_gil_zero_signal_handler_does_not_block_worker_ticker() {
    let source = r#"
import os
import signal
import threading

started = False
done = False

def handle_usr1(signum, frame):
    global started
    started = True
    while not done:
        pass

def run():
    global done
    while not started:
        pass
    x = 0
    for _ in range(300_000):
        x += 1
    done = True

signal.signal(signal.SIGUSR1, handle_usr1)
worker = threading.Thread(target=run)
worker.start()
os.kill(os.getpid(), signal.SIGUSR1)
worker.join()
print("ok")
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_signal_handler_worker_ticker.py",
            source,
            &[("PYRE_GIL", "0")],
            60,
        ),
        "ok"
    );
}

#[cfg(unix)]
#[test]
fn pyre_gil_zero_signal_action_runs_while_worker_finalizer_blocks() {
    let source = r#"
import gc
import os
import signal
import threading
import time

ev = threading.Event()
finalizer_started = False
started = threading.Lock()
started.acquire()
main_waits = False
finalizer_on_worker = False
wait_result = None
worker = None

class C:
    def __del__(self):
        global finalizer_started, finalizer_on_worker, wait_result
        if finalizer_started:
            return
        finalizer_on_worker = threading.current_thread() is worker
        finalizer_started = True
        started.release()
        wait_result = ev.wait(30)

def handle_usr1(signum, frame):
    ev.set()

def run():
    gc.collect()
    while not main_waits:
        time.sleep(0.001)
    time.sleep(0.1)
    while not finalizer_started:
        obj = C()
        obj.cycle = obj
        del obj
        gc.collect_step()

signal.signal(signal.SIGUSR1, handle_usr1)
worker = threading.Thread(target=run)
worker.start()
# A thread blocked in acquire runs no bytecode, so no finalizer either.
main_waits = True
started.acquire()
os.kill(os.getpid(), signal.SIGUSR1)
worker.join()
print(wait_result if finalizer_on_worker else "wrong-thread")
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_signal_during_worker_finalizer.py",
            source,
            &[("PYRE_GIL", "0")],
            60,
        ),
        "True"
    );
}

#[cfg(unix)]
#[test]
fn pyre_gil_zero_call_entry_survives_collections_of_other_threads() {
    // The first calls take the action lock at entry, and the signals keep that
    // lock busy, so calls can wait for it while the workers collect.
    let source = r#"
import gc
import os
import signal
import threading
import time

stop = False

def callee(a, b):
    return a + b

def handle(signum, frame):
    pass

def collect():
    while not stop:
        gc.collect_step()

def poke():
    while not stop:
        os.kill(os.getpid(), signal.SIGUSR1)
        time.sleep(0.0002)

signal.signal(signal.SIGUSR1, handle)
workers = [threading.Thread(target=f) for f in (collect, collect, poke)]
for w in workers:
    w.start()
deadline = time.monotonic() + 3
total = 0
while time.monotonic() < deadline:
    for i in range(200):
        total = callee(i, 1)
stop = True
for w in workers:
    w.join()
print(total)
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_call_entry_collections.py",
            source,
            &[("PYRE_GIL", "0"), ("PYPY_GC_NURSERY", "256k")],
            60,
        ),
        "200"
    );
}

#[test]
fn pyre_gil_zero_workers_run_finalizers_concurrently() {
    // Plain flags polled with `time.sleep`, not `threading.Event`: a finalizer
    // may be dispatched on a thread that is inside `Event.wait` holding the
    // condition's lock, and an `Event.set` in that finalizer would then wait
    // on its own thread.
    let source = r#"
import gc
import threading
import time

state = {"started": False, "released": False, "waiter_dropped": False,
         "setter_dropped": False}
results = []

def wait_for(key, seconds=50):
    deadline = time.monotonic() + seconds
    while not state[key]:
        if time.monotonic() > deadline:
            return False
        time.sleep(0.001)
    return True

class Waiter:
    def __del__(self):
        state["started"] = True
        results.append(wait_for("released"))

class Setter:
    def __del__(self):
        state["released"] = True

def wait_in_finalizer():
    obj = Waiter()
    obj.cycle = obj
    del obj
    state["waiter_dropped"] = True
    if not wait_for("setter_dropped"):
        return
    gc.collect()

def release_other_finalizer():
    if not wait_for("waiter_dropped"):
        return
    obj = Setter()
    obj.cycle = obj
    del obj
    state["setter_dropped"] = True
    if not wait_for("started"):
        return
    gc.collect()

workers = [
    threading.Thread(target=wait_in_finalizer),
    threading.Thread(target=release_other_finalizer),
]
for worker in workers:
    worker.start()
for worker in workers:
    worker.join()
if results == [True] and state["released"]:
    print("ok")
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_concurrent_finalizers.py",
            source,
            &[("PYRE_GIL", "0")],
            60,
        ),
        "ok"
    );
}

/// `loops_compiled=` from the `MAJIT_STATS=1` summary on stderr.
fn loops_compiled_running(source_name: &str, source: &str, env: &[(&str, &str)]) -> u64 {
    let mut path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    path.push(source_name);
    std::fs::write(&path, source).expect("write the program under test");
    let mut command = pyre_command();
    command.arg(&path).env("MAJIT_STATS", "1");
    for (key, value) in env {
        command.env(key, value);
    }
    let out = command.output().expect("spawn pyre-dynasm");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(report_success(&out), "3000");
    stderr
        .split_whitespace()
        .find_map(|word| word.strip_prefix("loops_compiled="))
        .unwrap_or_else(|| panic!("no loops_compiled= in stderr:\n{stderr}"))
        .parse()
        .expect("loops_compiled count")
}

#[test]
fn pyre_gil_zero_threads_read_the_closed_type_table() {
    let source = r#"
import gc
import threading

barrier = threading.Barrier(8)
lengths = []

def read():
    barrier.wait()
    lengths.append(len(gc.get_typeids_list()))

threads = [threading.Thread(target=read) for _ in range(8)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(len(lengths), len(set(lengths)))
"#;
    for jit in ["0", "1"] {
        let env = [("PYRE_GIL", "0"), ("PYRE_JIT", jit)];
        assert_eq!(
            stdout_of_source_timeout("typeids_threads", source, &env, 60),
            "8 1",
            "PYRE_JIT={jit}"
        );
    }
}

#[test]
fn pyre_gil_zero_compiles_loops() {
    for (name, env) in [
        ("gil_env_switch_jit_loop_on.py", &[][..]),
        ("gil_env_switch_jit_loop_off.py", &[("PYRE_GIL", "0")][..]),
    ] {
        assert!(loops_compiled_running(name, JIT_LOOP, env) > 0, "{name}");
    }
}

/// Four threads run one loop that calls the same function. The small nursery
/// makes them collect often.
#[test]
fn pyre_gil_zero_threads_share_one_compiled_loop() {
    let source = r#"
import threading

def f(n):
    return n * 3 % 1009

def work(k):
    s = k
    for i in range(30000):
        s = (s + f(i)) % 100003
    return s

results = [None] * 4

def run(i):
    results[i] = work(i)

threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(results == [work(i) for i in range(4)])
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_shared_loop.py",
            source,
            &[("PYRE_GIL", "0"), ("PYPY_GC_NURSERY", "256K")],
            120,
        ),
        "True"
    );
}

/// The loop is compiled before the first thread starts, so it has to stop
/// running the append body without the list lock when the threads appear.
#[test]
fn pyre_gil_zero_compiled_list_append_and_pop_keep_every_item() {
    let source = r#"
import threading

shared = [0] * 8

def work(n):
    for i in range(n):
        shared.append(i)
        shared.pop()

work(5000)
for _ in range(15):
    threads = [threading.Thread(target=work, args=(40000,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
print(len(shared))
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_list_append_pop.py",
            source,
            &[("PYRE_GIL", "0")],
            120,
        ),
        "8"
    );
}

#[test]
fn pyre_gil_zero_dict_stores_from_four_threads_keep_every_item() {
    let source = r#"
import threading

for r in range(300):
    d = {}
    b = threading.Barrier(4)
    def work(i):
        b.wait()
        if r % 3 == 0:
            d[i] = i
        elif r % 3 == 1:
            d["k%d" % i] = i
        else:
            d[(i, "t")] = i
    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if len(d) != 4 or sorted(d.values()) != [0, 1, 2, 3]:
        raise SystemExit("fail %d %r" % (r, d))
print("ok")
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_dict_stores.py",
            source,
            &[("PYRE_GIL", "0")],
            120,
        ),
        "ok"
    );
}

/// Adding an attribute takes the lock of the class. A trace that is given up
/// inside that helper must not leave the lock taken.
#[test]
fn pyre_gil_zero_tracing_an_attribute_store_releases_the_class_lock() {
    let source = r#"
import threading

class Point:
    def __init__(self, i):
        self.x = i
        self.y = i if i % 11 else str(i)

done = []

def work():
    for i in range(20000):
        Point(i)
    done.append(1)

threads = [threading.Thread(target=work) for _ in range(2)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(len(done))
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_attribute_store.py",
            source,
            &[("PYRE_GIL", "0")],
            60,
        ),
        "2"
    );
}

/// Each thread traces and compiles a loop of its own at the same time.
#[test]
fn pyre_gil_zero_threads_compile_different_loops() {
    let source = r#"
import threading

SRC = """
def g{0}(n):
    a = []
    t = 0
    for i in range(n):
        a.append((i, str(i)))
        t += len(a[-1][1]) + a[-1][0]
        if i % 7 == {0}:
            a = []
    return t
"""
ns = {}
for i in range(6):
    exec(SRC.format(i), ns)
results = [None] * 6

def run(i):
    results[i] = ns["g%d" % i](20000)

threads = [threading.Thread(target=run, args=(i,)) for i in range(6)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(results == [sum(len(str(k)) + k for k in range(20000))] * 6)
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_different_loops.py",
            source,
            &[("PYRE_GIL", "0")],
            120,
        ),
        "True"
    );
}

/// An exception raised in compiled code stays with the thread that raised it.
#[test]
fn pyre_gil_zero_compiled_code_keeps_exceptions_per_thread() {
    let source = r#"
import threading

class E(Exception):
    pass

def bad(i, k):
    if i % 3 == 0:
        raise E(k * 1000000 + i)
    return i

def work(k):
    wrong = 0
    for i in range(30000):
        try:
            bad(i, k)
        except E as e:
            if e.args[0] != k * 1000000 + i:
                wrong += 1
    return wrong

results = [None] * 4

def run(k):
    results[k] = work(k)

threads = [threading.Thread(target=run, args=(k,)) for k in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(results)
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_exceptions.py",
            source,
            &[("PYRE_GIL", "0")],
            120,
        ),
        "[0, 0, 0, 0]"
    );
}

/// A module global changes while other threads run code that folded its value.
#[test]
fn pyre_gil_zero_invalidates_compiled_code_of_other_threads() {
    let source = r#"
import threading
import time

K = 1
stop = False
results = [None] * 3

def work(i):
    last = 0
    ordered = True
    while not stop:
        k = K
        if k < last:
            ordered = False
        last = k
    results[i] = (ordered, K)

threads = [threading.Thread(target=work, args=(i,)) for i in range(3)]
for thread in threads:
    thread.start()
for n in range(2, 100):
    K = n
    time.sleep(0.002)
stop = True
for thread in threads:
    thread.join()
print(results == [(True, 99)] * 3)
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_invalidation.py",
            source,
            &[("PYRE_GIL", "0")],
            120,
        ),
        "True"
    );
}

/// `ticks` moves only while the C call is in progress if the compiled call
/// releases the GIL.
#[cfg(all(unix, feature = "pyre-module"))]
#[test]
fn compiled_cffi_call_releases_the_gil() {
    let source = r#"
import threading
import _cffi_backend as b

usleep = b.load_library(None, 0).load_function(
    b.new_function_type((b.new_primitive_type("unsigned int"),),
                        b.new_primitive_type("int")), "usleep")
ticks = [0]
stop = False
go = threading.Event()

def spin():
    go.wait()
    while not stop:
        ticks[0] += 1

def call(delays):
    moved = 0
    for delay in delays:
        before = ticks[0]
        usleep(delay)
        moved = ticks[0] - before
    return moved

thread = threading.Thread(target=spin)
thread.start()
call([1] * 5000)
go.set()
moved = call([1, 1, 1000000])
stop = True
thread.join()
print(moved > 1000 or moved)
"#;
    assert_eq!(
        stdout_of_source_timeout("gil_jit_cffi_call.py", source, &[], 120),
        "True"
    );
}

#[test]
fn pyre_gil_zero_novable_drivers_and_settrace() {
    let source = r#"
import sys
import threading

t = threading.Thread(target=lambda: None)
t.start()
t.join()

items = []
items.extend(iter(range(10)))
evens = list(filter(lambda x: x % 2 == 0, items))
unpacked = list(x * 2 for x in evens)
sys.settrace(lambda f, e, a: None)
sys.settrace(None)
print(len(items), evens, unpacked)
"#;
    assert_eq!(
        stdout_of_source_timeout(
            "gil_env_switch_novable_and_settrace.py",
            source,
            &[("PYRE_GIL", "0")],
            60,
        ),
        "10 [0, 2, 4, 6, 8] [0, 4, 8, 12, 16]"
    );
}

#[test]
fn default_gil_jit_runs_hot_loops_on_python_threads() {
    let source = r#"
import threading
import time

results = [None] * 5

def hot_loop(tid):
    value = tid
    for i in range(3000):
        time.sleep(0)
        value = (value * 33 + i) & 0x7fffffff
    results[tid] = value

threads = [threading.Thread(target=hot_loop, args=(tid,)) for tid in range(4)]
for thread in threads:
    thread.start()
hot_loop(4)
for thread in threads:
    thread.join()

expected = []
for tid in range(5):
    value = tid
    for i in range(3000):
        value = (value * 33 + i) & 0x7fffffff
    expected.append(value)

print(results == expected, results)
"#;
    assert_eq!(
        stdout_of_source_timeout("gil_jit_python_threads.py", source, &[], 120),
        "True [1998120260, 1521445957, 1044771654, 568097351, 91423048]"
    );
}

/// Threads sharing one compiled loop that resumes an inlined generator each
/// iteration. Every guard failure inside the generator level resumes that
/// level against the entering thread's own execution context.
#[test]
fn default_gil_jit_runs_one_generator_loop_on_python_threads() {
    let source = r#"
import threading

def bits(num):
    while num:
        b = num & (~num + 1)
        yield b
        num ^= b

def gen_work():
    total = 0
    for _ in range(200):
        for i in range(256):
            for b in bits(i):
                total += b
    return total

results = []
threads = [threading.Thread(target=lambda: results.append(gen_work())) for _ in range(2)]
for thread in threads:
    thread.start()
results.append(gen_work())
for thread in threads:
    thread.join()

print(results == [32640 * 200] * 3, results)
"#;
    assert_eq!(
        stdout_of_source_timeout("gil_jit_generator_threads.py", source, &[], 120),
        "True [6528000, 6528000, 6528000]"
    );
}
