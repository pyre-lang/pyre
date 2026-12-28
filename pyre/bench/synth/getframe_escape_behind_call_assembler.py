# pyre-check: max-pypy-ratio=25
# Native backends read 7.0-9.4x on dynasm (macOS, ubuntu-24.04, windows) and
# 9.1-12.2x on cranelift; the ceiling is about twice the slowest reading.
# Generatorentry guards compile bridges the way `compile.py handle_fail` does.
# pyre-check: jitstats-band=bridges_compiled=1,guard_failures=8
# The native backends read 10 loops / 15 bridges / 73943. The first bridge of
# `run_gen` descends `FrameLocalsProxy.locals_plus_value` (`unroll_safe`) for
# `frame.f_locals[name]`. Its name comparison is a guard, and `gen` looks up
# two names in turn, so the guard fails for the second one and gets a bridge
# of its own. The `run_rec` entry trace descends the call to `rec` through
# `call_builtin_code_positional` instead of a residual CALL_MAY_FORCE, as the
# oracle's `run_rec` loop records the nested `rec -> step -> rec` frames
# (`pycode.py PyCode.funcrun`; the oracle reads 8 loops / 15 bridges).
# All other counters are identical. One TY_NONE guard's `must_compile` crosses the
# threshold a second time only after its `JitCounter` slot decays.
# `decay_all_counters` runs on minor collections (`counter.py`), so the
# allocation done while compiling the previous bridge decides whether the
# force at `LoadFastBorrow` closes a loop (`reached_loop_header` ->
# `compile_loop`) or finishes an entry bridge.
# Regression oracle: a callee entered through a CALL_ASSEMBLER fold reads a
# local out of a frame the trace is being recorded for, forcing it.  The
# recording stops there and execution goes on from behind the call, with the
# call's result, in every frame the recording had open -- never from in front
# of the call, and never in the outermost frame alone.
#
#   rec  -- `rec` and `step` call each other; the recursive call is folded
#           while both are inlined levels of the loop in `run_rec`, and the
#           innermost `rec` reads `step`'s and `rec`'s locals;
#   gen  -- a generator with several yields is resumed by the `for` in
#           `run_gen`, and its body reads the locals of that loop's frame.
#
# The call counter must equal what an interpreter counts, and the checksums
# over the results and the forced locals match.
import sys

N = 36000
SWITCH = 17000

calls = [0]
seen = [0]


def force(where, name, on):
    # Count, and when selected read a local out of the named frame above.
    calls[0] += 1
    if on:
        frame = sys._getframe(1)
        while frame.f_code.co_name != where:
            frame = frame.f_back
        seen[0] += frame.f_locals[name]


def step(d, i, on):
    k = d * 2 + i
    r = rec(d - 1, i, on)
    return r + k


def rec(d, i, on):
    if d == 0:
        force('step', 'k', on)
        force('rec', 'd', on)
        return i
    x = step(d, i, on)
    return x + d


def run_rec(n):
    acc = 0
    for i in range(n):
        acc += rec(3, i, i >= SWITCH and i % 7 == 0)
    return acc


def gen(i, on):
    yield i
    force('run_gen', 'i', on)
    yield i + 1
    force('run_gen', 'acc', on)
    yield i + 2


def run_gen(n):
    acc = 0
    for i in range(n):
        for v in gen(i, i >= 5 and i % 2 == 0):
            acc += v
    return acc % 1000003


def report(label, fn):
    calls[0] = 0
    seen[0] = 0
    print(label, fn(N), calls[0], seen[0] % 1000003)


def _age_out_of_nursery():
    # Promote live W_Code (GUARD_VALUE / make_a_counter_per_value, keyed by
    # address) out of the nursery before the measured loops. A minor that
    # moves a young object inside the failure burst splits the count, and
    # `decay_all_counters` (counter.py invoke_after_minor_collection) then
    # decides whether a TY_NONE guard's second `must_compile` compiles a
    # bridge. cranelift core has no gc; 2100 discarded ~16 KB tuples (below
    # large_object_threshold) are the same eight minors at check.py's 4 MB
    # nursery. 600 were two, and left `run_rec`'s failure burst on a decay
    # boundary. Three per iteration keep the loop below the threshold of 1039.
    try:
        import gc as _gc
        # Eight minors: one leaves a 1 MB run's `run_rec` compile on a
        # 32-minor decay boundary (`invoke_after_minor_collection`). Eight
        # shifts that remainder off 0.
        i = 0
        while i < 8:
            _gc.collect(0)
            i += 1
        return
    except ImportError:
        pass
    i = 0
    while i < 700:
        dropped = (None,) * 2000
        dropped = (None,) * 2000
        dropped = (None,) * 2000
        i += 1


def _stop_counter_decay():
    # `decay_all_counters` runs after every 32nd minor (counter.py
    # `invoke_after_minor_collection`) and at every trace start (warmstate.py
    # `bound_reached`). A decay from a minor that lands while `run_rec`'s
    # guards are counting up to `trace_eagerness` moves guard_failures.
    # Startup and the first `gen` pass allocate enough to bring the 32nd minor
    # there, so the decay stops once that pass is over. `run_gen`'s guards reach
    # `trace_eagerness` early in the pass, long before a 32nd minor at the 4 MB
    # nursery check.py pins. It cannot stop earlier:
    # the decay at the trace starts of the first `gen` pass keeps
    # `run_gen`'s outer loop under the loop threshold, and with decay=0 from
    # the start that loop compiles an eleventh trace.
    try:
        import pypyjit
    except ImportError:
        return
    pypyjit.set_param("decay=0")


def main():
    # `gen` first: with `rec` ahead of it no recording of `run_gen` meets the
    # force.
    _age_out_of_nursery()
    report('gen', run_gen)
    _stop_counter_decay()
    report('rec', run_rec)
    # A second pass enters the loops and bridges the first one compiled.
    report('gen', run_gen)
    report('rec', run_rec)


main()
