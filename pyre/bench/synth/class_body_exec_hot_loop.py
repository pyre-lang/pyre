# The exec loop's GUARD_VALUE on `FrameDebugData.w_locals` has one counter per
# failing value (`compile.py` `AbstractResumeGuardDescr.make_a_counter_per_value`
# / `must_compile` hash the failing Ref). The dict subclass and the OrderedDict
# are the two owners of that loop. Those two namespace objects are reused
# across repeats so the counters stay keyed on the same addresses; a fresh
# exec namespace per repeat made bridges follow GC address reuse.
# STORE_NAME into either owner traces `space.setitem`, whose `__setitem__`
# lookup promotes the instance map (`mapdict.py` `_get_mapdict_map`
# `jit.promote(self.map)`). The loop traced for one owner fails that
# GUARD_VALUE for the other on every entry until each failure site reaches
# trace_eagerness=200 and compiles a bridge: 8 loops / 2 bridges,
# guard_failures=412. The oracle compiles 4 loops / 5 bridges; its exec loop
# carries `guard_value` on `W_DictObjectUserDictWeakrefable.inst_map` and its
# first bridge leaves that guard.
# A class body and an `exec(code, ns)` body are the two frames that receive
# their namespace through `setdictscope`, and both route a hot loop through the
# JIT portal.
#
# What this file gates in a release build is the namespace read: `exec` accepts
# any namespace that passes `PyDict_Check`, so the dict subclass and the
# OrderedDict below are both legal, and neither carries the raw `W_DictObject`
# layout that the tracer read namespace lengths and callee globals through.
# Reading them that way faulted, and this workload segfaults without the
# guards.  A fresh class namespace per repeat has the recorded trace looked up
# again against a length that cannot be read.
#
# These frames also read a Ref static virtualizable field for LOAD_NAME /
# STORE_NAME, which is what makes them the shapes that reach
# `check_synchronized_virtualizable`; a function-frame loop reads no Ref vable
# field and never looks.  Mirroring a static vable field into the shadow
# without flushing it back left the live frame behind and tripped that check on
# `last_instr` -- but the check is `debug_assertions`-gated and the values stay
# correct without it, so that half is not observable here.  It needs a debug
# build, which this suite does not run; the gate for it is
# `class_body_and_exec_loops_keep_the_vable_shadow_synchronized` in
# pyre-jit's `gc_stress` test binary.
#
# The lowered threshold lets each 200-iteration body compile in one entry.
# Every repeat still uses a fresh class namespace, so compiled code rechecks
# that owner; the exec owners stay the same two objects so the per-value
# counters do not follow the GC.
import collections

try:
    import gc
except ImportError:
    # A build without the `gc` module keeps the unpinned schedule.
    gc = None

try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

N = 12000
REPEAT = 3


def class_body_while():
    class C:
        i = 0
        total = 0
        while i < N:
            total += i
            i += 1

    return C.total


def class_body_for():
    class C:
        total = 0
        for i in range(N):
            total += i

    return C.total


CODE = compile(
    "total = 0\ni = 0\nwhile i < N:\n    total += i\n    i += 1\n",
    "<exec-ns>",
    "exec",
)


class NS(dict):
    pass


def exec_into(ns):
    ns["N"] = N
    exec(CODE, ns)
    return ns["total"]


def main():
    checksum = 0
    ns = NS()
    od = collections.OrderedDict()
    # The per-value counters hash the namespace address, so a minor
    # collection that moves `ns` or `od` out of the nursery mid-run restarts
    # their count (guard_failures 412 -> 527 where the 4MB nursery fills
    # inside the exec bursts). Collect once so both are old before any loop.
    if gc is not None:
        gc.collect()
    for _ in range(REPEAT):
        checksum += class_body_while()
        checksum += class_body_for()
        checksum += exec_into(ns)
        checksum += exec_into(od)
    print(checksum)


main()
