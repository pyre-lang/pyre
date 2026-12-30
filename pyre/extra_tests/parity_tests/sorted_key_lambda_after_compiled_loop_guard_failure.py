# CPython-suite gap: test_sort / test.test_heapq nsmallest keyed sort.
# After a compiled sortkey loop, leftover execute_frame of the key must
# restore the recursion slots from frame-locals; a shadow-stack pin left
# above the blackhole arg-list span panics ListRootGuard depth=end+1.
# parity-tests reason: two keyed sorts of 2000 tuples; the second hits
# compiled sortkey blackhole resume of the key lambda.
#
# The compiled sortkey loop also folds the module globals the key reads.
# `compile.py` `record_loop_or_bridge` registers every loop with the
# quasi-immutable fields it folded, so a rebound global invalidates the loop.
# parity-tests reason: the global is rebound between sorts that already run
# compiled; no suite test does that.

"""A keyed sort after a compiled sortkey loop returns the sorted list."""

data = [(i % 17, i) for i in range(2000)]
xs = sorted(data, key=lambda x: x[0])
assert xs == sorted(data, key=lambda x: x[0])

SIGN = 1


def signed(n):
    return n * SIGN


numbers = list(range(400))
for sign in (1, -1, 1, -1):
    globals()["SIGN"] = sign
    for _ in range(12):
        first = sorted(numbers, key=signed)[0]
    assert first == (0 if sign == 1 else 399), (sign, first)
print("OK")
