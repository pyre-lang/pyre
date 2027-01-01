# pyre-check: trace-shape=_compute_keys_for_sorting:present=CallAssemblerR
# Regression oracle: a guard of an assembler-called callee fails while an outer
# trace is still recording, and the bridge traced from that guard runs the
# callee to its return.  The return value belongs to the caller as it is.
# Resuming the callee from the guard instead runs the traced region again and
# applies its effects twice.
#
# The outer trace is the loop of `drive`; `sorted` is a residual call in it, so
# `key` enters compiled code while the recorder is open.  `walk` calls itself
# through the assembler and appends to `log` on the way in and on the way out,
# so a repeated region leaves extra entries.
#
# decay=0 so that a 32-minor JitCounter decay cannot land between two ticks of
# these small thresholds; its place follows the allocation of each backend.
# Ask for an assembler call at the first repeated walk greenkey. Counting
# helper frames used to stop inlining before the recursive call. With
# pyjitpl.py _opimpl_recursive_call counting only matching portal frames,
# the default permits the trace to run out of space before it gets there.
try:
    import pypyjit
except ImportError:
    pass
else:
    pypyjit.set_param(
        "threshold=2,function_threshold=3,trace_eagerness=2,decay=0,max_unroll_recursion=1"
    )

log = []


def walk(n, k):
    log.append(n)
    if n == 0:
        r = 0
    elif n % 3 == k:
        r = walk(n - 1, k) + 1
    else:
        r = walk(n - 1, k)
    log.append(-n)
    return r


def key(n):
    return walk(n % 7, n % 5)


def drive(m):
    total = 0
    for i in range(m):
        total += sorted(range(i, i + 4), key=key)[0]
    return total


for m in range(10, 22):
    del log[:]
    total = drive(m)
    want = sum(2 * (x % 7 + 1) for i in range(m) for x in range(i, i + 4))
    print(m, total, len(log) - want)
