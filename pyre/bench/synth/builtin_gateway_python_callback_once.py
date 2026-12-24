# pyre-check: max-pypy-ratio=12
# pyre-check: jitstats-band=guard_failures=232
# Every backend reads guard_failures 7791 (16 loops, 23 bridges) at check.py's
# 4MB PYPY_GC_NURSERY pin. The 16th loop is the `use_contains` function-entry
# trace, which PyPy compiles too. `_warmup_use_int` compiles the `use_int`
# function-entry the same way before the measured loops. The `use_contains` exception bridge reads the
# GUARD_EXCEPTION carrier's `exc_object` and guards both classes, as the
# oracle's `guard_exception(ConstClass(OperationError))` bridge reads
# `OperationError` fields (`error.py get_w_value`); its failures spread over
# those guards and one later bridge no longer reaches the threshold.
# `use_subscript`, whose `table[k]` is one residual call, gets no
# function-entry trace, as in PyPy, whose entry bridges here are
# `use_contains`, `use_int`, `use_map` and `use_str`.
# Tracing use_contains can encounter a forcing callback during its residual
# compare_value_from_tag and leave through ABORT_ESCAPE
# (`pyjitpl.py MetaInterp.vable_after_residual_call`). PyPy 8 also records one
# such escape with function_threshold=200 or 1700; entry-tracing timing decides
# whether it encounters that callback. The checksums still require each callback
# to run exactly once. Frame-chain links retain the runtime force operation
# even when recording sees a plain frame: `virtualref.py force_virtual_if_necessary`
# also accepts a JitVirtualRef on later entries. The internal force guard must
# retain the enclosing CALL-entry image until getframe produces its result.
# The wasm guest runs the minor-GC schedule off its allocation
# volume, and moving the builtin module from each ExecutionContext to the
# object space changed that volume. The band covers guard_failures only. The
# width is the 7522 -> 7754 distance.
# macOS reads 3.3x on dynasm and 7.0x on cranelift.
# Regression oracle: a builtin that calls back into Python -- a dict subscript
# into `__hash__` then `__eq__`, `in` over a list into `__eq__`, `int` into
# `__int__`, `str` into `__str__`, `map` into its function -- runs that
# callback exactly once per call, whatever the JIT does with the call that
# carries it.  When the
# guard behind the call fails, the frame goes on from behind the callback,
# never from in front of it.
#
# Every callback counts itself.  For the first SWITCH iterations it does
# nothing else, so the loops compile on the plain path; after that each
# iteration selects one kind of callback and one behaviour for it:
#   raise -- `Boom` leaves the callback and is caught by a `try` around the
#            builtin, in an inlined callee (`use_*`) or in the looping frame
#            itself (`same_frame`);
#   frame -- the callback reads a local out of the frame that called the
#            builtin, forcing it (`use_*` only).
#
# The five counters must equal what an interpreter counts, and the
# checksums over the results, the caught values and the forced locals match.
import sys

N = 3600
# After the looping frame compiles (threshold 1039), the True-return
# GuardTrue on inlined `k in items` needs ~200 failures (`trace_eagerness`)
# before SWITCH introduces RAISE/FRAME GuardClass traffic that collides
# with it in the JitCounter (`compile.py AbstractResumeGuardDescr.must_compile`).
# (2200 - 1039) / 4 True-contains exceeds that window.
SWITCH = 2200

PLAIN, RAISE, FRAME = 0, 1, 2
K_HASH, K_EQ, K_INT, K_STR, K_MAP = 0, 1, 2, 3, 4

calls = [0, 0, 0, 0, 0]
seen = [0]
selected = [-1, PLAIN]


class Boom(Exception):
    pass


def hit(kind):
    calls[kind] += 1
    if selected[0] != kind:
        return
    mode = selected[1]
    if mode == RAISE:
        raise Boom(kind, calls[kind])
    if mode == FRAME:
        # hit <- the dunder <- the frame that called the builtin
        seen[0] += sys._getframe(2).f_locals['i'] * (kind + 1)


class Probe:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        hit(K_HASH)
        return self.v & 3

    def __eq__(self, other):
        hit(K_EQ)
        return self.v == other.v

    def __int__(self):
        hit(K_INT)
        return self.v + 20

    def __str__(self):
        hit(K_STR)
        return 'p' * (self.v + 1)


def mapped(x):
    hit(K_MAP)
    return x + 30


def pick(i, frame_ok):
    if i < SWITCH:
        selected[0] = -1
        selected[1] = PLAIN
        return
    j = i - SWITCH
    selected[0] = j % 5
    mode = (j // 5) % 3
    if mode == FRAME and not frame_ok:
        mode = RAISE
    selected[1] = mode


def caught(e):
    return e.args[0] * 1000 + e.args[1]


def use_subscript(table, k, i):
    try:
        return table[k]
    except Boom as e:
        return caught(e)


def use_contains(items, k, i):
    try:
        return k in items
    except Boom as e:
        return caught(e)


def use_int(k, i):
    try:
        return int(k)
    except Boom as e:
        return caught(e)


def use_str(k, i):
    try:
        return len(str(k))
    except Boom as e:
        return caught(e)


def use_map(k, i):
    try:
        return sum(map(mapped, (k.v, i & 1)))
    except Boom as e:
        return caught(e)


def fresh():
    # Four keys with four different hashes, so a subscript compares the probe
    # with exactly one stored key; three list items, the match last.
    selected[0] = -1
    selected[1] = PLAIN
    table = {Probe(0): 10, Probe(1): 11, Probe(2): 12, Probe(3): 13}
    calls[:] = [0, 0, 0, 0, 0]
    seen[0] = 0
    return table, [Probe(100), Probe(101), Probe(2)]


def through_callee(n):
    table, items = fresh()
    k = Probe(0)
    acc = 0
    for i in range(n):
        k.v = i & 3
        pick(i, True)
        acc += use_subscript(table, k, i) * 5
        acc += use_contains(items, k, i) * 7
        acc += use_int(k, i) * 11
        acc += use_str(k, i) * 13
        acc += use_map(k, i) * 17
    selected[0] = -1
    return acc


def same_frame(n):
    table, items = fresh()
    k = Probe(0)
    acc = 0
    for i in range(n):
        k.v = i & 3
        pick(i, False)
        try:
            acc += table[k] * 5
        except Boom as e:
            acc += caught(e)
        try:
            acc += (k in items) * 7
        except Boom as e:
            acc += caught(e)
        try:
            acc += int(k) * 11
        except Boom as e:
            acc += caught(e)
        try:
            acc += len(str(k)) * 13
        except Boom as e:
            acc += caught(e)
        try:
            acc += sum(map(mapped, (k.v, i & 1))) * 17
        except Boom as e:
            acc += caught(e)
    selected[0] = -1
    return acc


def report(label, fn):
    print(label, fn(N), calls, seen[0])


def _warmup_use_contains():
    # Compile the residual `use_contains` function-entry before the measured
    # loops. Extra PLAIN iterations (SWITCH=2200) would otherwise inline it
    # and drop the 16th loop. The mix is the measured one (`k.v = i & 3`)
    # so the entry specialises to False; outer counts stay under the loop
    # threshold (1039) so the warmup itself does not compile. `fresh`
    # resets `calls` / `seen`.
    items = [Probe(100), Probe(101), Probe(2)]
    k = Probe(0)
    i = 0
    while i < 400:
        k.v = i & 3
        use_contains(items, k, i)
        use_contains(items, k, i)
        use_contains(items, k, i)
        i += 1


def _warmup_use_int():
    # Same reason as `_warmup_use_contains`: compile the `use_int`
    # function-entry before the measured loops; with residual key
    # callbacks the PLAIN iterations would otherwise inline it and drop
    # its entry bridge. `k.v = i & 3` is the measured mix; outer counts
    # stay under the loop threshold (1039).
    k = Probe(0)
    i = 0
    while i < 400:
        k.v = i & 3
        use_int(k, i)
        use_int(k, i)
        use_int(k, i)
        i += 1


def main():
    _warmup_use_contains()
    _warmup_use_int()
    report('callee', through_callee)
    report('same', same_frame)
    # A second pass enters the loops and bridges the first one compiled.
    report('callee', through_callee)
    report('same', same_frame)
    print('exc', sys.exc_info()[0])


main()
