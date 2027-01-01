# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=loop:_compute_keys_for_sorting,entry-bridge:walk
# Keep the default recursion budget here. The companion
# nested_call_assembler_bridge_finish pins an assembler call instead.
# The sorting driver can inline the entire recursive key. Decoding constant
# operands and skipping trace callbacks must leave that trace below the
# segmenting threshold. Each invocation contributes one push and one pop.
import sys

if sys.implementation.name in ("pyre", "pypy"):
    import pypyjit
    pypyjit.set_param("threshold=2,function_threshold=3,trace_eagerness=2,decay=0")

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
    assert len(log) == want, (m, len(log), want)
    assert total == (51, 64, 77, 90, 103, 117, 132, 150, 168, 186, 205, 226)[m - 10]

# Some translated PyPy builds abort in get_stats_snapshot. Use jit-summary
# for the external oracle and check the actual compiler counters in pyre.
if sys.implementation.name == "pyre":
    counters = pypyjit.get_stats_snapshot().counters
    assert counters["ABORT_TOO_LONG"] == 0, counters
    assert counters["ABORT_SEGMENTED_TRACE"] == 0, counters

print("PASS")
