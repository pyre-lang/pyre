# CPython-suite gap: test.test_heapq TestHeapPython.test_naive_nbest /
# test_naive_nworst.  After the pure-Python heapq loop, `heap.sort()` leaves
# the list unsorted from the assertion's view (same multiset, heap layout).
#
# parity-tests reason: two ways a traced `list.sort()` can be lost.
#
# 1. Residual `IntegerListStrategy.sort` / `IntSort` used to TimSort the
#    `GcArray` storage through a raw view.  Raw stores are not in the call's
#    write effects (`WriteAnalyzer.analyze_simple_operation`), so the heap
#    cache kept pre-sort `getarrayitem` values across the call and a compiled
#    `list.__eq__` reused them.  `TimSort` now writes `self.list[i] = x` on the
#    storage.  The suite runs on fixed seeds below reach that shape.
#
# 2. `lst.sort()` with no `key=` / `reverse=` reaches `sort_list_in_place_obj`
#    with both keyword slots holding the gateway's NULL holes.  A trace
#    recording that call must still execute it, as `pyjitpl.py`
#    `do_residual_call` executes every residual call it records.  In `t` the
#    recording bridge (its loop exit) then aborts inside a nested call, and the
#    blackhole resumes forward from the walk's state; a call that was recorded
#    but not executed leaves the list unsorted.  `test_heapq` reaches this only
#    on some random data, so `t` builds it deterministically.

import io
import os
import random
import unittest

from test import test_heapq as T


class LT:
    def __init__(self, x):
        self.x = x

    def __lt__(self, other):
        return self.x > other.x


def heapify_user_ordered_after_tuple_versions():
    # Compile `heapq.py` `heapify` on 2-tuples then 3-tuples. A later
    # user-ordered list takes a compiled bridge at the item-type guard
    # inside `_siftup`. FOR_ITER must still see the `reversed(range(n//2))`
    # iterator, not `n//2` (`blackhole.py` `bhimpl_goto_if_not*` /
    # `resume.py` `capture_resumedata`).
    for n in (2, 10, 100, 400, 999):
        T.py_heapq.heapify([(i, -i) for i in range(n)])
    for k in range(200):
        T.py_heapq.heapify([(i, k) for i in range(100)])
    for n in (2, 10, 100, 400, 999):
        T.py_heapq.heapify([(i, -i, i) for i in range(n)])
    random.seed(3)
    data = [LT(random.random()) for _ in range(100)]
    T.py_heapq.heapify(data)


heapify_user_ordered_after_tuple_versions()


def run_seed(seed):
    random.seed(seed)
    names = ["TestErrorHandlingC", "TestHeapC", "TestHeapPython"]
    suite = unittest.TestSuite(
        unittest.defaultTestLoader.loadTestsFromTestCase(getattr(T, n))
        for n in names
    )
    result = unittest.TextTestRunner(
        verbosity=0, stream=open(os.devnull, "w")
    ).run(suite)
    if not result.wasSuccessful():
        failed = [t.id() for t, _ in result.failures]
        errored = [t.id() for t, _ in result.errors]
        raise AssertionError("seed %s fail %s err %s" % (seed, failed, errored))


def inner():
    s = io.StringIO()
    s.write("x")
    return s.getvalue()


def outer():
    return inner()


def t(data):
    heap = []
    for x in data:
        heap.append(x)
        if len(heap) > 5:
            heap.pop()
    heap.sort()
    outer()
    return heap


run_seed(2)
run_seed(3)

for k in range(300):
    h = t([(j * 37 + k) % 11 for j in range(40)])
    assert h == sorted(h), (k, h)

# Tuple ordering finds the first items that differ (identity, then `==`) and
# asks those two for the order; equal prefixes order by length.
def check_tuple_order():
    import operator

    class Tup(tuple):
        pass

    class Odd:
        def __eq__(self, other):
            return False
        def __lt__(self, other):
            return "lt"
        __gt__ = __le__ = __ge__ = __lt__
        __hash__ = None

    nan = float("nan")
    odd = Odd()
    numbers = [0, 1, -1, 2**62, 2**70, True, 0.0, -0.0, 1.5, nan, float("inf")]
    texts = ["", "a", "b", "\u00e9"]
    values = [(), (1,), (1, 2, 3), (1, 2, 4), (1, 2), ((1, 2), 3), ((1, 3), 3),
              Tup((1, 2)), Tup((0, 5)), (None, 1), (None, 2), (odd, 1), (b"a", 1), (b"b", 0)]
    values += [(x, y) for x in numbers for y in (0, 1, 2.0, nan)]
    values += [(x, y) for x in texts for y in (0, "z")]
    for op in (operator.lt, operator.le, operator.gt, operator.ge):
        for a in values:
            for b in values:
                try:
                    want = op(len(a), len(b))
                    for x, y in zip(a, b):
                        if not (x is y or x == y):
                            want = op(x, y)
                            break
                except TypeError:
                    want = TypeError
                try:
                    got = op(a, b)
                except TypeError:
                    got = TypeError
                assert got == want and type(got) is type(want), (op, a, b, got, want)
    ints = [(i * 7919 % 101, i) for i in range(3000)]
    floats = [(i * 7919 % 101 / 4, -i * 0.5) for i in range(3000)]
    for rows in (ints, floats, [(str(a), b) for a, b in ints]):
        rows = sorted(rows)
        assert all(a[0] < b[0] or a[0] == b[0] and a[1] < b[1] for a, b in zip(rows, rows[1:]))


check_tuple_order()

print("OK")
