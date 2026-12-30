# pyre-check: pypy-diverges[AssertionError]: 3.15 `_PyEval_SliceIndex` dropped "or None"; pypy 3.11 still emits it; pypy3 has no list.__sizeof__ (AttributeError)
# CPython-suite gap: bound conversion (int subclass, bigint clamp, rewritten
# TypeError) and lock-free conversion vs the copy stripe are not in the suite.
# parity-tests reason: `_eval_slice_index` is `space.getindex_w`; the list copy
# lock starts after conversion.

"""BINARY_SLICE bound conversion, then the list-copy lock.

`sliceobject.py` `_eval_slice_index` calls `space.getindex_w`. Exact ints,
int subclasses, and values that overflow a machine word must slice the same
way; a bound with no `__index__` raises the rewritten TypeError.

The list copy takes its stripe only after those conversions. An `__index__`
that waits for another thread to mutate this list must return, because that
worker needs the same lock the copy later takes.
"""

import os
import threading
import time

N = 4000
WATCHDOG_S = 12


class MyInt(int):
    pass


class Idx:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


def expect_typeerror(fn):
    try:
        fn()
    except TypeError as exc:
        assert str(exc) == (
            "slice indices must be integers or have an __index__ method"
        )
        return
    raise AssertionError("expected TypeError")


def bound_conversion():
    xs = [0, 1, 2, 3, 4]
    assert xs[1:4] == [1, 2, 3]
    huge = 10**100
    assert xs[huge:] == []
    assert xs[-huge:] == [0, 1, 2, 3, 4]
    assert xs[MyInt(1) : MyInt(4)] == [1, 2, 3]
    expect_typeerror(lambda: xs[1.5:2])
    expect_typeerror(lambda: xs[object():2])


def publish_threads():
    done = threading.Event()

    def mark():
        done.set()

    thread = threading.Thread(target=mark)
    thread.start()
    thread.join()


def warmup_list_slice():
    xs = list(range(8))
    total = 0
    for i in range(N):
        total += len(xs[Idx(1) : Idx(4)])
    return total


def slice_index_waits_for_append():
    started = threading.Event()
    proceed = threading.Event()
    lst = list(range(5))

    class BlockingIdx:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            started.set()
            assert proceed.wait(timeout=5), "mutator did not run"
            return self.value

    def mutator():
        assert started.wait(timeout=5), "slice bound did not start"
        lst.append(99)
        proceed.set()

    worker = threading.Thread(target=mutator, daemon=True)
    worker.start()
    result = lst[BlockingIdx(1) : 4]
    worker.join(timeout=5)
    assert not worker.is_alive(), "mutator still blocked on the list lock"
    assert result == [1, 2, 3]


def watchdog():
    time.sleep(WATCHDOG_S)
    os._exit(2)


bound_conversion()
threading.Thread(target=watchdog, daemon=True).start()
publish_threads()
assert warmup_list_slice() == 3 * N
slice_index_waits_for_append()

# AbstractUnwrappedStrategy.deleteslice: compact then one tail shrink.
l = list(range(20))
del l[::3]
print(l)
assert l == [1, 2, 4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19]
l = list(range(20))
del l[15:2:-2]
print(l)
assert l == [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 17, 18, 19]
l = list(range(20))
del l[::-1]
print(l)
assert l == []


_B = [].__sizeof__()


def _slots(lst):
    return (lst.__sizeof__() - _B) // 8


class EmptyHint:
    def __init__(self, hint):
        self.hint = hint

    def __iter__(self):
        return self

    def __next__(self):
        raise StopIteration

    def __length_hint__(self):
        return self.hint


# list_extend_iter_lock_held cuts an unused reservation back with list_resize:
# an allocation of LIST_SMALL_ALLOCATED (32) or fewer is kept, a larger one is freed.
small = []
small.extend(EmptyHint(32))
small.append(1)
big = []
big.extend(EmptyHint(100))
big.append(1)
print("empty-hint", _slots(small), _slots(big))

l = [1]
l.pop()
print("pop1", _slots(l))
l = [1]
l.remove(1)
print("remove1", _slots(l))
l = [1]
l[:] = []
print("setslice-empty", _slots(l))
l = [1]
del l[0]
print("delitem1", _slots(l))
l = [1, 2]
del l[::-1]
print("del-reversed", _slots(l))
l = [1, 2]
del l[::1]
print("del-step1", _slots(l))
l = []
l.extend(EmptyHint(32))
l.clear()
print("eh32-clear", _slots(l))
l = []
l.extend(EmptyHint(32))
l.sort()
print("eh32-sort", _slots(l))
l = []
l.extend(EmptyHint(32))
l.extend([1.5])
print("eh32-ext-float", _slots(l))

dest = []
before = dest.__sizeof__()
grew = []


class Hinted:
    def __iter__(self):
        def gen():
            grew.append(dest.__sizeof__() > before)
            yield 1

        return gen()

    def __length_hint__(self):
        return 32


dest.extend(Hinted())
print(grew[0])
assert grew[0]


# `listobject.py descr_setitem`, the slice arm, in a compiled loop. Every
# receiver keeps its storage strategy, switches it, or resizes.
def assign_slices(n):
    ints = [0] * 10
    floats = [0.5] * 6
    objs = ["", None, 2, 3, 4]
    texts = ["a", "b", "c", "d"]
    mixed = [1, 2, 3, 4]
    sized = [7, 8, 9]
    errors = 0
    for i in range(n):
        ints[2:5] = [i, i + 1, i + 2]
        ints[-2:] = [i, -i]
        ints[1::4] = [i, i, i]
        ints[6:4:-1] = [i + 6, i + 5]
        floats[1:3] = [i * 0.5, 1.5]
        objs[1:3] = [floats, i]
        texts[::2] = ["x", "y"]
        mixed[1:3] = [i, 2.5]
        mixed[:] = [1, 2, 3, 4]
        sized[1:2] = [i, i]
        sized[1:3] = [i]
        sized[3:1] = [5]
        sized[3:] = []
        ints[::-1] = ints
        ints[:] = ints
        try:
            ints[::3] = [i, i]
        except ValueError as exc:
            errors += 1
            message = str(exc)
    return ints, floats, objs[2], texts, mixed, sized, errors, message


got = assign_slices(5000)
print(got)
assert got == (
    [4999, 4999, 4998, 5005, 5004, 5001, 5000, 4999, 4999, 4998],
    [0.5, 2499.5, 1.5, 0.5, 0.5, 0.5],
    4999,
    ["x", "b", "y", "d"],
    [1, 2, 3, 4],
    [7, 4999, 9],
    5000,
    "attempt to assign sequence of size 2 to extended slice of size 4",
)


class OwnIterList(list):
    def __iter__(self):
        return iter([7, 8, 9])


class OwnIterTuple(tuple):
    def __iter__(self):
        return iter([7, 8, 9])


class NoIterator:
    def __iter__(self):
        raise TypeError("mine")


class FailingIterator:
    def __iter__(self):
        return self

    def __next__(self):
        raise TypeError("later")


class Truncates:
    def __init__(self, target):
        self.target = target

    def __iter__(self):
        del self.target[2:]
        return iter("xy")


def assign_other_sources(n):
    for _ in range(n):
        out = []
        for source in (OwnIterList([1, 2]), OwnIterTuple((1, 2)), (4, 5, 6), {3: 0, 2: 0, 1: 0}):
            target = [0] * 5
            target[::2] = source
            out.append(target)
            target = [0] * 3
            target[1:2] = source
            out.append(target)
        target = [1, 2, 3, 4]
        target[1:4] = Truncates(target)
        out.append(target)
        for source in (3, None, NoIterator(), FailingIterator()):
            for key in (slice(0, 1), slice(None), slice(None, None, 2)):
                try:
                    [0, 0][key] = source
                except TypeError as exc:
                    out.append(str(exc))
    return out


got = assign_other_sources(1200)
print(got)
wanted = "must assign iterable to extended slice"
assert got == [
    [7, 0, 8, 0, 9],
    [0, 7, 8, 9, 0],
    [7, 0, 8, 0, 9],
    [0, 7, 8, 9, 0],
    [4, 0, 5, 0, 6],
    [0, 4, 5, 6, 0],
    [3, 0, 2, 0, 1],
    [0, 3, 2, 1, 0],
    [1, "x", "y"],
] + [wanted] * 9 + ["later"] * 3
print("OK")


def assign_list_to_itself():
    for items in (
        [1, 2, 3],
        [1.5, 2.5, 3.5],
        [1, 2.5, 3],
        ["a", "b", "c"],
        [b"a", b"b", b"c"],
        [None, [], ()],
    ):
        for _ in range(300):
            work = items[:]
            work[::1] = work
            assert work == items, work
            work[0:3] = work
            assert work == items, work
            work[::-1] = work
            assert work == items[::-1], work


assign_list_to_itself()


def assign_between_item_types():
    ints = [1, 2, 3]
    floats = [0.5, 1.5, 2.5]
    donors = {
        "int": [7, 8, 9],
        "float": [7.5, 8.5, 9.5],
        "mixed": [7, 8.5, 9],
        "big": [2**60, 2**61, 2**62],
        "str": ["x", "y", "z"],
        "range": list(range(5, 8)),
        "step": list(range(9, 3, -2)),
    }
    for name, donor in donors.items():
        kept = donor[:]
        for start in (ints, floats):
            for i in range(300):
                work = start * 2
                work[1:4] = donor
                assert work == start[:1] + kept + start[1:], (name, work)
                assert [type(x) for x in work[1:4]] == [type(x) for x in kept]
                assert [type(x) for x in work[4:]] == [type(x) for x in start[1:]]
                work = start * 2
                work[::2] = donor
                assert work[::2] == kept, (name, work)
                assert work[1::2] == (start * 2)[1::2], (name, work)
                work[4::-2] = donor
                assert work[::2] == kept[::-1], (name, work)
                try:
                    work[::3] = donor
                except ValueError as e:
                    assert "sequence of size 3 to extended slice of size 2" in str(e)
                else:
                    assert False
                assert donor == kept, (name, donor)


assign_between_item_types()


def reads_around_a_slice_store():
    """The length, the item type and the items are read again after the store."""
    makers = {
        "int": lambda i: i,
        "float": lambda i: i + 0.5,
        "bytes": lambda i: b"%d" % i,
        "str": lambda i: str(i),
        "object": lambda i: (i,),
    }
    for name, make in makers.items():
        work = [make(-1)] * 8
        before = make(-1)
        for i in range(N):
            assert work[2] == before, (name, i, work)
            work[2:5] = [make(i), make(i + 1), make(i + 2)]
            before = make(i)
            assert work[2] == before and work[3] == make(i + 1), (name, i, work)
            assert work[4] == make(i + 2) and len(work) == 8, (name, i, work)

        last = make(-7)
        work = [make(1), make(2), last]
        for i in range(N):
            work[1:2] = [make(i), make(i), make(i + 1)]
            assert len(work) == 5 and work[3] == make(i + 1), (name, i, work)
            assert work[-1] == last, (name, i, work)
            work[1:4] = [make(i + 7)]
            assert len(work) == 3 and work[1] == make(i + 7), (name, i, work)
            assert work[-1] == last, (name, i, work)

        work = [make(0), make(1), make(2)]
        for i in range(N):
            work[0:2] = [i, i + 1]
            assert work[1] == i + 1, (name, i, work)
            work[0:2] = [make(i), make(i + 3)]
            assert work[1] == make(i + 3) and work[2] == make(2), (name, i, work)

        work = [make(0), make(1), make(2)]
        for i in range(N):
            donor = [make(i), make(i + 1)]
            work[0:2] = donor
            donor[0] = make(-3)
            assert work[0] == make(i) and donor[0] == make(-3), (name, i, work)


reads_around_a_slice_store()
