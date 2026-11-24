# pyre-check: max-pypy-ratio=24
# `{i, *base}` compiles to BUILD_SET + SET_UPDATE; one GUARD_VALUE then fails
# for trace_eagerness=200 and compiles the bridge. Jitcounter decay
# (`counter.py` `JitCounter.decay_all_counters`, every 32 minor collections)
# used to land inside that window and move the count with nursery traffic.
# `decay=0` pins guard_failures=200 on dynasm, cranelift and wasm at every
# nursery. N/ITERS are sized to prove the opcode compiles and to drive the
# compiled loop thousands of times, not to race pypy. The ceiling is 15% over
# the widest gated reading (macos dynasm 20.9x).
try:
    import pypyjit

    pypyjit.set_param("decay=0")
except ImportError:
    pass

N = 1440
ITERS = 500


def run(n, base):
    # `{i, *base}` compiles to BUILD_SET + SET_UPDATE in a while-loop body.
    # Before SET_UPDATE was lowered, its abort_permanent marker declined
    # the whole loop.
    total = 0
    i = 0
    while i < n:
        s = {i, *base}
        total += len(s)
        i += 1
    return total


def main():
    base = [10, 20, 30]
    total = 0
    for _ in range(ITERS):
        total += run(N, base)
    print(total)


main()
