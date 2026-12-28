# CPython-suite gap: `test_unpack_ex` pins these `{**x}` errors but its row
# stays FAIL for parser messages, so nothing gates them; it never covers
# `f(**x)` on a raising `keys`, nor `dict.update` / `dict()` on `BrokenKeys`.
# pyre-check: pypy-diverges[AssertionError]: pypy3 binds `seq_or_map` as a keyword on
# `dict.__init__` / `dict.update`; 3.15 `dict(iterable, /, **kwargs)` stores
# the name as a key (`dict(seq_or_map={'x': 1})` is `{'seq_or_map': {'x': 1}}`).
#
# parity-tests reason: `_DICT_UPDATE` and `_PyEval_FormatKwargsError` rewrite
# an `AttributeError` to a mapping TypeError only when `keys` is absent
# (`PyObject_HasAttrWithError`). `PyMapping_Keys` / `method_output_as_list`
# replace a TypeError from GetIter of the `keys()` result with
# `%T.keys() must return an iterable, not %T`.
class D1:
    def keys(self):
        raise AttributeError("some error")


class I:
    def __iter__(self):
        return self

    def __next__(self):
        raise AttributeError("some error")


class D2:
    def keys(self):
        return I()


class D3:
    def keys(self):
        return ["key"]

    def __getitem__(self, k):
        raise AttributeError("some error")


class BrokenKeys:
    def keys(self):
        return 1


class OnlyKeys:
    def keys(self):
        return ["key"]


class TupleKeys:
    def keys(self):
        return ("k",)

    def __getitem__(self, k):
        return 2


class GenKeys:
    def keys(self):
        yield "k"

    def __getitem__(self, k):
        return 2


def f(**k):
    return k


def show(kind, name, thunk):
    try:
        result = thunk()
    except Exception as e:
        print(kind, name, type(e).__name__, str(e))
    else:
        print(kind, name, "ok", result)


def run(name, o):
    show("{**o}", name, lambda o=o: {**o})
    show("{'a': 1, **o}", name, lambda o=o: {"a": 1, **o})
    show("f(**o)", name, lambda o=o: f(**o))
    show("f(x=1, **o)", name, lambda o=o: f(x=1, **o))
    show("{}.update(o)", name, lambda o=o: {}.update(o))
    show("dict(o)", name, lambda o=o: dict(o))


run("D1", D1())
run("D2", D2())
run("D3", D3())
run("BrokenKeys", BrokenKeys())
run("OnlyKeys", OnlyKeys())
run("int", int())
run("list", [])
show("{**o}", "TupleKeys", lambda: {**TupleKeys()})
show("f(**o)", "TupleKeys", lambda: f(**TupleKeys()))
show("{**o}", "GenKeys", lambda: {**GenKeys()})
show("f(**o)", "GenKeys", lambda: f(**GenKeys()))
# [3.15-spec] ours posonly seq_or_map ↔ pypy keyword-binding —
# `dict(seq_or_map=...)` / `dict.update(seq_or_map=...)` store the name as a key.
assert dict(seq_or_map={"x": 1}) == {"seq_or_map": {"x": 1}}
assert dict({}, seq_or_map=1) == {"seq_or_map": 1}
d = {}
d.update(seq_or_map=2)
assert d == {"seq_or_map": 2}
try:
    dict({}, {})
except TypeError as e:
    assert str(e) == "dict expected at most 1 argument, got 2", e
else:
    raise AssertionError("two-arg constructor succeeded")


# `a, b = o` / `UNPACK_SEQUENCE`: `_PyEval_UnpackIterableStackRef` rewrites the
# TypeError only when the type has no `__iter__` and is not a sequence; pypy3
# rewrites every TypeError raised while unpacking.
N = 3000


class Failing:
    """Yields one item, then raises `error`; without one, a second item."""

    def __init__(self, error):
        self.error = error

    def __iter__(self):
        yield 1
        if self.error is not None:
            raise self.error
        yield 2


class NoIterator:
    def __iter__(self):
        raise TypeError("no iterator")


class NotIterable:
    __iter__ = None


class WrongIterator:
    def __iter__(self):
        return 5


def unpack_type_errors():
    """Only a TypeError about a non-iterable is replaced."""
    seen = {}
    for i in range(N):
        for value in (
            Failing((None, TypeError("late"), KeyError("late"))[i % 3]),
            NoIterator() if i % 2 else [i, i],
            NotIterable() if i % 5 == 0 else (i, i),
            WrongIterator(),
            i if i % 5 == 1 else map(abs, (i, i)),
        ):
            try:
                a, b = value
                outcome = "ok" if (a, b) in ((1, 2), (i, i)) else (a, b)
            except (TypeError, KeyError) as e:
                outcome = str(e)
            seen[outcome] = seen.get(outcome, 0) + 1
    assert seen == {
        "ok": N // 3 + N // 2 + 2 * (N - N // 5),
        "late": N // 3,
        "'late'": N // 3,
        "no iterator": N // 2,
        "'NotIterable' object is not iterable": N // 5,
        "WrongIterator.__iter__() must return an iterator, not int": N,
        "cannot unpack non-iterable int object": N // 5,
    }, seen


unpack_type_errors()


# `in` on `__contains__ = None`; pypy3 calls the None.
class Refused(list):
    __contains__ = None


try:
    1 in Refused()
except TypeError as e:
    assert str(e) == "'Refused' object is not a container", e
else:
    raise AssertionError("Refused is a container")

print("OK")
