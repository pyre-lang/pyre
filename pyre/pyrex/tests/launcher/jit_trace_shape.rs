//! Pins the trace SHAPE a hot loop compiles to, read from the `MAJIT_LOG` dump.
//! One test also checks which calls such a loop records.
//!
//! `loops_compiled` counts *compiles*, and a straight-line FINISH trace is one
//! of them — so it reads `1` for a peeled loop and `1` for a program that
//! compiled no loop at all. Nothing else in the tree distinguishes the two:
//! `pyre/check.py`'s jit-stats gate compares counters, and an equality gate
//! cannot fire on `1 -> 1`. The trace dump is the only instrument that can, and
//! it needs no new counter because the emitter already labels each artifact.
//!
//! Only three dump headers identify a shape. The generic before/after headers
//! occur on every compile path and are rejected explicitly by [`classify`].
//!
//! | header | what it tells you |
//! |---|---|
//! | `--- peeled trace (assembled) ---`      | loop, peeled   |
//! | `--- simple loop trace (after opt) ---` | loop, unpeeled |
//! | `--- finish trace (...) ---`            | **flat** — straight line, no loop |
//! | `--- trace (before opt) ---`             | generic; rejected |
//! | `--- trace (after opt) ---`              | generic; rejected |
//!
//! The test locates the transition within a declared window instead of pinning
//! a trip count, because the hotness threshold and loop-body size can change.
//!
//! The scan is linear because a binary search would require compilation to be
//! monotone in `n`. When the boundary leaves the window, the test says so.
//!
//! Do not invoke Cargo from this test: the parent `cargo test` holds the target
//! directory lock. `CARGO_BIN_EXE_pyre-dynasm` supplies the binary Cargo already
//! built for this integration test.

// `pyre-dynasm` is `required-features = ["dynasm"]`, so under
// `--no-default-features` the binary does not exist and `CARGO_BIN_EXE_…` is
// unset — which would be a compile error rather than a skip. Compile this file
// to nothing in that configuration instead.

use std::process::Command;
use std::sync::OnceLock;

/// The dynasm-backend `pyre` binary cargo built for this test. See the module
/// doc: resolving it this way rather than building it is what keeps the test
/// from deadlocking against its own parent cargo.
const PYRE: &str = env!("CARGO_BIN_EXE_pyre-dynasm");

/// Trip counts scanned to locate the boundary, inclusive.
///
/// The window must straddle the transition: it needs at least one `n` below the
/// boundary that compiles nothing, and at least one above it. Both edges are
/// checked at run time (see `locate`), because a window that no longer
/// straddles the boundary would otherwise report its own edge as the answer.
const WINDOW_LO: u32 = 1030;
const WINDOW_HI: u32 = 1050;

/// What one scan observed. Fields are observations, not assertions — the tests
/// do the asserting, so a failure message can show what was actually seen.
struct Boundary {
    /// Smallest `n` in the window that compiled anything at all.
    n: u32,
    shape_at_n: Shape,
    shape_above: Shape,
    loops_at_n: Option<u64>,
    loops_above: Option<u64>,
    headers_at_n: Vec<String>,
    headers_above: Vec<String>,
}

/// The shape of the artifact a run compiled, as named by the dump itself.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Shape {
    /// Straight-line FINISH trace: no loop was compiled.
    Flat,
    Peeled,
    SimpleLoop,
    /// Nothing was compiled at all — distinct from `Flat`, which DID compile.
    None,
}

/// Classify a run's stderr by the dump's own artifact-kind header.
///
/// Generic before/after headers are ignored because every compile path emits
/// them and they carry no shape information.
fn classify(stderr: &str) -> Shape {
    let mut shape = Shape::None;
    for line in stderr.lines() {
        let s = if line.starts_with("--- peeled trace") {
            Shape::Peeled
        } else if line.starts_with("--- simple loop trace") {
            Shape::SimpleLoop
        } else if line.starts_with("--- finish trace") {
            Shape::Flat
        } else {
            continue;
        };
        // A loop header wins over a finish header: a peeled loop also emits
        // finish traces for its bridges once guards start failing.
        if shape == Shape::None || matches!(s, Shape::Peeled | Shape::SimpleLoop) {
            shape = s;
        }
    }
    shape
}

/// Every artifact-kind header a run emitted, for failure messages. Includes the
/// generic ones precisely so a failure shows what WAS there.
fn headers(stderr: &str) -> Vec<String> {
    stderr
        .lines()
        .filter(|l| l.starts_with("--- "))
        .map(str::to_owned)
        .collect()
}

fn loops_compiled(stderr: &str) -> Option<u64> {
    stderr
        .split_whitespace()
        .filter_map(|t| t.strip_prefix("loops_compiled="))
        .last()
        .and_then(|v| v.parse().ok())
}

/// Spawn `pyre-dynasm -c src` with the trace dump and stats env vars and
/// return `(stdout, stderr)`. The process must succeed; the source is in the
/// failure message so a probe still names the program that failed.
fn run_source(src: &str) -> (String, String) {
    let out = Command::new(PYRE)
        .args(["-c", src])
        .env("MAJIT_LOG", "1")
        .env("MAJIT_STATS", "1")
        .output()
        .expect("spawn pyre-dynasm");
    assert!(
        out.status.success(),
        "probe exited {:?}\nsource:\n{src}\nstderr tail:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
            .lines()
            .rev()
            .take(20)
            .collect::<Vec<_>>()
            .join("\n"),
    );
    (
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Run a bare `while` loop of `n` trips and return the run's stderr. A bare
/// loop is the smallest thing that can peel, with no calls to complicate the
/// trace; `-c` keeps the probe out of the filesystem, so parallel tests cannot
/// race on a shared scratch file.
fn run_probe(n: u32) -> String {
    // A raw string, NOT a `\`-continued one: Rust's line continuation strips
    // the next line's leading whitespace, which would silently dedent `i += 1`
    // out of the loop body and change the program being measured.
    let src = format!(
        r#"
def f(n):
    s = 0
    i = 0
    while i < n:
        s += i
        i += 1
    return s

print(f({n}))
"#
    );
    run_source(&src).1
}

/// Scan the window and return the first trip count that compiles anything,
/// together with what it and its successor produced.
///
/// Panics only when the window can no longer answer the question — never
/// because the boundary moved *within* it. Those two cases are different and
/// the messages say which.
fn locate() -> Boundary {
    let mut first = None;
    for n in WINDOW_LO..=WINDOW_HI {
        let err = run_probe(n);
        if classify(&err) != Shape::None {
            first = Some((n, err));
            break;
        }
    }

    let (n, err_at_n) = first.unwrap_or_else(|| {
        panic!(
            "no trip count in [{WINDOW_LO},{WINDOW_HI}] compiled anything at all. \
             The boundary has left the window from ABOVE, or compilation is off \
             in this build. Widen the window and re-derive; do not delete the \
             assert."
        )
    });

    // Require observations on both sides; otherwise the result is merely a
    // window edge rather than a located transition.
    assert!(
        n > WINDOW_LO,
        "the window floor n={WINDOW_LO} already compiles, so the boundary is at \
         or below it and this scan never saw the non-compiling side. Lower \
         WINDOW_LO and re-derive.",
    );
    assert!(
        n < WINDOW_HI,
        "the boundary landed on the window ceiling n={WINDOW_HI}, so there is no \
         n+1 left to compare against. Raise WINDOW_HI and re-derive.",
    );

    let err_above = run_probe(n + 1);

    // Reported, not asserted: this is the movable fact.
    println!(
        "[jit_trace_shape] located boundary: n={n} flat / n={} peeled",
        n + 1
    );

    Boundary {
        n,
        shape_at_n: classify(&err_at_n),
        shape_above: classify(&err_above),
        loops_at_n: loops_compiled(&err_at_n),
        loops_above: loops_compiled(&err_above),
        headers_at_n: headers(&err_at_n),
        headers_above: headers(&err_above),
    }
}

/// One scan shared by both tests — the scan is ~20 subprocess runs and both
/// tests need the same observation.
fn boundary() -> &'static Boundary {
    static BOUNDARY: OnceLock<Boundary> = OnceLock::new();
    BOUNDARY.get_or_init(locate)
}

#[test]
fn first_compiling_trip_count_is_flat_and_the_next_one_peels() {
    let b = boundary();

    assert_eq!(
        b.shape_at_n,
        Shape::Flat,
        "THE TRACE SHAPE AT THE BOUNDARY CHANGED — re-derive it, do not delete \
         or widen this assert.\n\
         n={} is the first trip count in [{WINDOW_LO},{WINDOW_HI}] that compiled \
         anything, so it should be the FLAT cell — the threshold trips with the \
         loop already exhausted, the tracer never sees a back edge, and the tail \
         is recorded as a straight line. It classified as {:?} instead.\n\
         What to do: run the recipe in the WINDOW_LO doc above, confirm which \
         trip counts now produce which shapes, and update the recorded boundary \
         in that doc. If the JIT legitimately no longer emits a flat cell at \
         all, update the test to document the new transition.\n\
         headers at n={}: {:?}",
        b.n,
        b.shape_at_n,
        b.n,
        b.headers_at_n,
    );
    assert_eq!(
        b.shape_above,
        Shape::Peeled,
        "THE TRACE SHAPE ABOVE THE BOUNDARY CHANGED — re-derive it, do not \
         delete or widen this assert.\n\
         n={} was expected to compile a peeled loop but classified as {:?}. \
         The flat cell at n={} was found as expected, so the boundary itself is \
         intact and only the shape above it moved — check the peeler before \
         assuming the threshold slid.\n\
         headers at n={}: {:?}",
        b.n + 1,
        b.shape_above,
        b.n,
        b.n + 1,
        b.headers_above,
    );
}

#[test]
fn loops_compiled_cannot_tell_the_two_shapes_apart() {
    let b = boundary();

    // The equality below is meaningful only when the two runs have different
    // shapes; otherwise it compares a shape with itself.
    assert!(
        b.shape_at_n != b.shape_above,
        "n={} and n={} both compiled {:?}, so there is no shape change here for \
         a counter to be blind TO. This test cannot say anything until the \
         shapes differ.",
        b.n,
        b.n + 1,
        b.shape_at_n,
    );

    let flat_n = b
        .loops_at_n
        .expect("no loops_compiled at the flat trip count");
    let peeled_n = b
        .loops_above
        .expect("no loops_compiled at the peeled trip count");

    // Both sides must actually have compiled something, or the equality below
    // is satisfied by two zeros and asserts nothing.
    assert!(
        flat_n > 0 && peeled_n > 0,
        "one side compiled nothing (flat={flat_n}, peeled={peeled_n}); this \
         test's equality would then hold vacuously",
    );
    assert_eq!(
        flat_n,
        peeled_n,
        "loops_compiled is expected to be BLIND to the shape change at \
         n={} -> {}, but it moved {flat_n} -> {peeled_n}.\n\
         If a counter now distinguishes flat from peeled, `pyre/check.py`'s \
         jit-stats gate can see shape regressions and the note beside \
         JITSTATS_SNAPSHOT_FIELDS saying it cannot should be revisited.",
        b.n,
        b.n + 1,
    );
}

/// LIST_APPEND in a short list comprehension over ASCII strings is traced
/// by descending `w_list_append_inner`. If the tracer declines that descent
/// it records the whole append as one residual call with no result, which
/// the `MAJIT_LOG` dump prints as `CallMayForceN`. The program still prints
/// the right answer and the counters `check.py` compares do not change.
/// `strs` starts from `SizeListStrategy`; `filt` from `EmptyListStrategy`.
#[test]
fn list_comprehension_append_is_traced_through_its_body() {
    let defs = r#"
def strs(n):
    t = 0
    s = ("a", "b", "c")
    for i in range(n):
        t += len([x for x in s])
    return t

def filt(n):
    t = 0
    s = ("a", "b", "c")
    for i in range(n):
        t += len([x for x in s if x is not None])
    return t
"#;
    for name in ["strs", "filt"] {
        let src = format!("{defs}\nprint({name}(4000))\n");
        let (stdout, stderr) = run_source(&src);
        assert_eq!(
            stdout.trim(),
            "12000",
            "{name} succeeded but stdout, trimmed, was {stdout:?}; expected 12000",
        );
        let shape = classify(&stderr);
        assert!(
            matches!(shape, Shape::Peeled | Shape::SimpleLoop),
            "{name} classified as {shape:?}; expected Peeled or SimpleLoop so \
             the CallMayForceN check is not vacuously true of a run that \
             compiled nothing",
        );
        let offending: Vec<&str> = stderr
            .lines()
            .filter(|line| line.contains("CallMayForceN"))
            .collect();
        assert!(
            offending.is_empty(),
            "{name}: the append was recorded as a residual call\n{}",
            offending
                .iter()
                .take(5)
                .map(|line| line.chars().take(200).collect::<String>())
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
}

/// `list(sys._getframe().f_locals.values())` appends through
/// `frame_locals_proxy::proxy_list_append`. The wrapper is looked inside
/// and `w_list_append` records as native stores. If the tracer declines
/// that look-inside, the dump's assembled loop keeps a residual call:
/// void `w_list_append` as `CallMayForceN`, or the wrapper returning the
/// list as `CallMayForceR` with `arg_classes: "rr"`.
#[test]
fn frame_locals_values_append_is_traced_through_its_body() {
    let src = r#"
import sys
def collect(n):
    t = 0
    a = 1
    b = 2
    c = 3
    d = 4
    e = 5
    for i in range(n):
        t += len(list(sys._getframe().f_locals.values()))
    return t
print(collect(4000))
"#;
    let (stdout, stderr) = run_source(src);
    assert_eq!(
        stdout.trim(),
        "32000",
        "collect succeeded but stdout, trimmed, was {stdout:?}; expected 32000",
    );
    let shape = classify(&stderr);
    assert!(
        matches!(shape, Shape::Peeled | Shape::SimpleLoop),
        "collect classified as {shape:?}; expected Peeled or SimpleLoop so \
         the residual-append check is not vacuously true of a run that \
         compiled nothing",
    );
    let assembled: Vec<&str> = {
        let mut lines = Vec::new();
        let mut in_assembled = false;
        for line in stderr.lines() {
            if line.starts_with("--- peeled trace (assembled)")
                || line.starts_with("--- simple loop trace (after opt)")
            {
                in_assembled = true;
                continue;
            }
            if line.starts_with("--- ") {
                in_assembled = false;
                continue;
            }
            if in_assembled {
                lines.push(line);
            }
        }
        lines
    };
    let offending: Vec<&str> = assembled
        .iter()
        .copied()
        .filter(|line| {
            line.contains("CallMayForceN")
                || (line.contains("CallMayForceR") && line.contains(r#"arg_classes: "rr""#))
        })
        .collect();
    assert!(
        offending.is_empty(),
        "the append was recorded as a residual call\n{}",
        offending
            .iter()
            .take(5)
            .map(|line| line.chars().take(200).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n"),
    );
}

/// `CallMayForce*` lines in a peeled or simple-loop dump, so a finish-trace
/// residual (`print`) is not a false positive.
fn optimized_loop_call_may_force(stderr: &str) -> Vec<String> {
    let mut in_loop = false;
    let mut hits = Vec::new();
    for line in stderr.lines() {
        if line.starts_with("--- ") {
            in_loop =
                line.starts_with("--- peeled trace") || line.starts_with("--- simple loop trace");
            continue;
        }
        if in_loop && line.contains("CallMayForce") {
            hits.push(line.chars().take(200).collect());
        }
    }
    hits
}

/// A hot `s.__add__(i)` / `y.__mul__(1.0)` enters `BuiltinCode2.fastcall_2`,
/// so the optimized loop has no residual `CallMayForce`. `int.__add__(1.5, 2)`
/// raises `receiver_mismatch` with the same TypeError before and inside the
/// loop: the foreign-receiver error lives in the fastfunc body.
#[test]
fn builtin_fastfunc_2_call_is_traced_through_its_body() {
    let int_src = r#"
def f(n):
    s = 0
    i = 0
    while i < n:
        s = s.__add__(i)
        i += 1
    return s

print(f(4000))
"#;
    let (stdout, stderr) = run_source(int_src);
    assert_eq!(
        stdout.trim(),
        "7998000",
        "int.__add__ succeeded but stdout, trimmed, was {stdout:?}; expected 7998000",
    );
    let shape = classify(&stderr);
    assert!(
        matches!(shape, Shape::Peeled | Shape::SimpleLoop),
        "int.__add__ classified as {shape:?}; expected Peeled or SimpleLoop so \
         the CallMayForce check is not vacuously true of a run that compiled nothing",
    );
    let offending = optimized_loop_call_may_force(&stderr);
    assert!(
        offending.is_empty(),
        "int.__add__: the call was recorded as a residual CallMayForce\n{}",
        offending.join("\n"),
    );

    let float_src = r#"
def f(n):
    y = 1.5
    i = 0
    while i < n:
        y = y.__mul__(1.0)
        i += 1
    return y

print(f(4000))
"#;
    let (stdout, stderr) = run_source(float_src);
    assert_eq!(
        stdout.trim(),
        "1.5",
        "float.__mul__ succeeded but stdout, trimmed, was {stdout:?}; expected 1.5",
    );
    let shape = classify(&stderr);
    assert!(
        matches!(shape, Shape::Peeled | Shape::SimpleLoop),
        "float.__mul__ classified as {shape:?}; expected Peeled or SimpleLoop so \
         the CallMayForce check is not vacuously true of a run that compiled nothing",
    );
    let offending = optimized_loop_call_may_force(&stderr);
    assert!(
        offending.is_empty(),
        "float.__mul__: the call was recorded as a residual CallMayForce\n{}",
        offending.join("\n"),
    );

    let typeerror_src = r#"
def boom():
    try:
        int.__add__(1.5, 2)
    except TypeError as e:
        return str(e)
    raise SystemExit("expected TypeError")

cold = boom()
i = 0
hot = None
while i < 4000:
    hot = boom()
    i += 1
if cold != hot:
    raise SystemExit("mismatch: %r vs %r" % (cold, hot))
print(cold)
"#;
    let (stdout, stderr) = run_source(typeerror_src);
    assert!(
        !stdout.trim().is_empty(),
        "int.__add__(1.5, 2) printed no TypeError message",
    );
    let shape = classify(&stderr);
    assert!(
        matches!(shape, Shape::Peeled | Shape::SimpleLoop),
        "int.__add__(1.5, 2) classified as {shape:?}; expected Peeled or SimpleLoop \
         so the TypeError comparison is not only the interpreter path",
    );
}

/// A bound zero-argument call passes the receiver as the sole argument of
/// `BuiltinCode1.fastcall_1`. Compare with hash() outside the compiled loop
/// so this also works when the hash value differs between runtimes.
#[test]
fn builtin_fastfunc_1_hash_is_traced_through_its_body() {
    for receiver in ["(1, 2)", "frozenset((1, 2))"] {
        let src = format!(
            r#"
def f(x, n):
    s = 0
    i = 0
    while i < n:
        s ^= x.__hash__()
        i += 1
    return s == hash(x)

print(f({receiver}, 4001))
"#
        );
        let (stdout, stderr) = run_source(&src);
        assert_eq!(stdout.trim(), "True", "{receiver}");
        let shape = classify(&stderr);
        assert!(
            matches!(shape, Shape::Peeled | Shape::SimpleLoop),
            "{receiver}.__hash__ compiled as {shape:?}",
        );
        let offending = optimized_loop_call_may_force(&stderr);
        assert!(
            offending.is_empty(),
            "{receiver}.__hash__ left residual calls\n{}",
            offending.join("\n"),
        );
    }
}

/// A macro-generated fastfunc must return the normalized bytes across the
/// JIT boundary. Losing the payload made encodings.search_function look up
/// the empty name when unpickling a latin1 payload.
#[test]
fn builtin_fastfunc_1_preserves_normalized_encoding() {
    let (stdout, stderr) = run_source(
        r#"
from _codecs import _normalize_encoding
def f(name, expected):
    for i in range(4000):
        result = _normalize_encoding(name)
        if result != expected:
            return i, result
    return result

print(f('latin1', 'latin1'))
print(f('  UTF ...8!', 'UTF_...8'))
"#,
    );
    assert_eq!(stdout.lines().collect::<Vec<_>>(), ["latin1", "UTF_...8"]);
    assert!(matches!(
        classify(&stderr),
        Shape::Peeled | Shape::SimpleLoop
    ));
}
