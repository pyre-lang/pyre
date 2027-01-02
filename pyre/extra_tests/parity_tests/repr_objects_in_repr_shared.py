# CPython-suite gap: CPython has no `__pypy__.objects_in_repr`.
# parity-tests reason: pins the shared identity-dict mid-repr set
# (`objspace.py get_objects_in_repr`) used by list, dict, dict views, set
# and deque repr.

"""Container repr shares one identity dict with `__pypy__.objects_in_repr`."""

import gc
import io
import sys
import threading
import types
from collections import OrderedDict, deque

a = []
a.append(a)
assert repr(a) == "[[...]]"

d = {}
d[1] = d
assert repr(d) == "{1: {...}}"

dq = deque()
dq.append(dq)
assert repr(dq) == "deque([[...]])"

dv = {}
dv[0] = dv.values()
assert repr(dv.values()) == "dict_values([dict_values([...])])"

od = OrderedDict()
od[1] = od
assert "..." in repr(od)

lst = []
dct = {1: lst}
lst.append(dct)
assert repr(lst) == "[{1: [...]}]"
assert repr(dct) == "{1: [{...}]}"

nested = 0
for _ in range(300):
    nested = [nested]
assert repr(nested).startswith("[")

marker = RuntimeError("boom")


class Bad:
    def __repr__(self):
        gc.collect()
        raise marker


try:
    repr([{1: Bad()}])
    raise AssertionError("expected RuntimeError")
except RuntimeError as e:
    assert e is marker

entered = threading.Event()
entered_again = threading.Event()
release = threading.Event()
results = [None, None]


class Blocker:
    def __repr__(self):
        if entered.is_set():
            entered_again.set()
        else:
            entered.set()
        assert release.wait(5), "timeout waiting to leave repr"
        return "B"


shared = [Blocker()]


def worker_one():
    results[0] = repr(shared)


def worker_two():
    results[1] = repr(shared)


thread_one = threading.Thread(target=worker_one)
thread_one.start()
assert entered.wait(5)
thread_two = threading.Thread(target=worker_two)
thread_two.start()
assert entered_again.wait(5), "the other thread did not enter repr while the first was still in it"
release.set()
thread_one.join(timeout=5)
thread_two.join(timeout=5)
assert results[0] == "[B]"
assert results[1] == "[B]"

if sys.implementation.name == "cpython":
    print("OK")
    raise SystemExit

import __pypy__

seen = []
holder = []


class Helper:
    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def __repr__(self):
        seen.append(holder[0] in __pypy__.objects_in_repr())
        return "H"


def assert_recorded(factory, expected=True):
    global seen, holder
    seen = []
    holder = []
    container = factory(Helper())
    holder.append(container)
    repr(container)
    assert seen == [expected], (factory, seen)
    assert len(__pypy__.objects_in_repr()) == 0


assert_recorded(lambda h: [h])
assert_recorded(lambda h: {0: h})
assert_recorded(lambda h: {h})
assert_recorded(lambda h: frozenset([h]))
assert_recorded(lambda h: deque([h]))
assert_recorded(lambda h: {0: h}.values())

r = __pypy__.objects_in_repr()
for o, expected in (
    ({}, "{}"),
    ({1: 2}, "{...}"),
    ([], "[]"),
    ([1], "[1]"),
    ([1.5], "[1.5]"),
    ([1, 1.5], "[1, 1.5]"),
    (['a'], "[...]"),
    ((1,), "(1,)"),
    (set(), "set(...)"),
    (deque(), "[...]"),
    ({}.keys(), "..."),
    (types.SimpleNamespace(a=1), "namespace(a=1)"),
    (io.BufferedReader(io.BytesIO()), "<_io.BufferedReader>"),
):
    r[o] = 1
    assert repr(o) == expected, (o, repr(o), expected)
    del r[o]


class D(dict):
    pass


assert_recorded(lambda h: D({0: h}))
assert_recorded(lambda h: (h,), expected=False)
assert_recorded(lambda h: types.SimpleNamespace(h=h), expected=False)


class Clearer:
    def __repr__(self):
        __pypy__.objects_in_repr().clear()
        return "C"


assert repr([Clearer()]) == "[C]"
assert len(__pypy__.objects_in_repr()) == 0

# `object.__repr__` names the type of a receiver whose own type overrides it.
for value in (3, 1.5, "s", (1,), [1], None):
    prefix = f"<{type(value).__name__} object at 0x"
    assert object.__repr__(value).startswith(prefix), object.__repr__(value)

print("OK")
