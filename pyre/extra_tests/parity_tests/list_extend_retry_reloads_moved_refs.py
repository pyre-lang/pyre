# CPython-suite gap: needs a trace to start on the merge point right after a
# guard failure, with a collection inside the traced iteration.
# parity-tests reason: `list(iterator)` continues at its merge point after a
# guard failure, and that decision can trace an iteration. `next` then moves the
# iterator and the list, so the drain has to go on with their new addresses.
# parity-env: PYPY_GC_NURSERY=16384
# parity-env: MAJIT_GC_NURSERY_POISON=1

try:
    from pypyjit import set_param
except ImportError:

    def set_param(*args, **kwargs):
        pass


SWITCH = 5
PAD = "x" * 1500


def drain(threshold, tail):
    # A fresh type is a fresh green key, so every round compiles its own loops.
    class Map(map):
        pass

    set_param("threshold=%d,function_threshold=100000,trace_eagerness=100000" % threshold)
    limit = 10**9

    def item(i):
        return i if i < limit else PAD + str(i)

    # Compile the loop for a list of ints.
    for _ in range(3):
        assert list(Map(item, range(4 * threshold))) == list(range(4 * threshold))

    # Item SWITCH changes the list strategy, which fails a guard in that loop.
    # Some round reaches the threshold of the new strategy on that very retry.
    limit = SWITCH
    n = SWITCH + tail
    expected = [item(i) for i in range(n)]
    for round in range(2 * threshold // tail + 8):
        got = list(Map(item, range(n)))
        assert got == expected, (threshold, tail, round, len(got))


for threshold in range(8, 21):
    for tail in (2, 3, 4, 5):
        drain(threshold, tail)
print("OK")
