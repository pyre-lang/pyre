# pyre-check: pypy-diverges[AssertionError]: `_unpackiterable_unknown_length` and `listview` ask for `__length_hint__`; 3.15 `PySequence_Tuple`, `_PyDict_FromKeys`, and `_PyEval_UnpackIterableStackRef` iterate without one (`UNPACK_EX` still builds the rest with `PySequence_List`, which does ask).
#
# CPython-suite gap: no test records the `__iter__` / `__next__` / `__length_hint__` order of
# `a, *b, c = it`, `f(*it)`, `tuple(it)`, or `dict.fromkeys(it)`.
#
# parity-tests reason: a raising `__length_hint__` is observable on `UNPACK_EX` only; the other
# three consumers must not ask. PyPy's `space.fixedview` always asks.

class It:
    def __init__(self, n=4, other=False): self.i = 0; self.n = n; self.other = other
    def __iter__(self):
        log.append('iter'); return iter([1, 2, 3, 4]) if self.other else self
    def __next__(self):
        self.i += 1
        if self.i > self.n: log.append('stop'); raise StopIteration
        log.append('n'); return self.i
    def __length_hint__(self): log.append('HINT'); return 3
class Bad(It):
    def __length_hint__(self): log.append('HINT'); raise ValueError('hint')
class D(dict): pass
def ex(x): a, *b, c = x; return a, b, c
def st(x): return (lambda *a: a)(*x)
cases = [('unpack_ex', ex), ('call*', st), ('tuple', tuple), ('fromkeys', dict.fromkeys), ('sub', D.fromkeys)]
got = []
for name, fn in cases:
    for label, mk in [('self', It), ('other', lambda: It(other=True)), ('short', lambda: It(1)), ('bad', Bad)]:
        log = []
        try: r = fn(mk())
        except Exception as e: r = type(e).__name__ + ': ' + str(e)
        line = f'{name:9} {label:5} {" ".join(log)} -> {r}'
        print(line)
        got.append(line)
expected = [
    "unpack_ex self  iter n iter HINT n n n stop -> (1, [2, 3], 4)",
    "unpack_ex other iter -> (1, [2, 3], 4)",
    "unpack_ex short iter n iter HINT stop -> ValueError: not enough values to unpack (expected at least 2, got 1)",
    "unpack_ex bad   iter n iter HINT -> ValueError: hint",
    "call*     self  iter n n n n stop -> (1, 2, 3, 4)",
    "call*     other iter -> (1, 2, 3, 4)",
    "call*     short iter n stop -> (1,)",
    "call*     bad   iter n n n n stop -> (1, 2, 3, 4)",
    "tuple     self  iter n n n n stop -> (1, 2, 3, 4)",
    "tuple     other iter -> (1, 2, 3, 4)",
    "tuple     short iter n stop -> (1,)",
    "tuple     bad   iter n n n n stop -> (1, 2, 3, 4)",
    "fromkeys  self  iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
    "fromkeys  other iter -> {1: None, 2: None, 3: None, 4: None}",
    "fromkeys  short iter n stop -> {1: None}",
    "fromkeys  bad   iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
    "sub       self  iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
    "sub       other iter -> {1: None, 2: None, 3: None, 4: None}",
    "sub       short iter n stop -> {1: None}",
    "sub       bad   iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
]
assert got == expected


# builtin_descr_iter_not_space_iter:
# the suite has no test of super().__iter__() or BASE.__iter__(self) in the
# `__iter__` of a builtin subclass. A builtin `__iter__` that calls iter() on its
# receiver finds the override of the subclass again and never returns. The suite
# also does not call the `__iter__` of a memoryview or of a dict view directly.
def builtin_descr_iter_not_space_iter():
    import collections

    cases = (
        (str, "\u00e9"),
        (str, "ab"),
        (bytes, b"ab"),
        (bytearray, b"ab"),
        (list, [1, 2]),
        (tuple, (1, 2)),
        (set, {1}),
        (frozenset, {1}),
        (dict, {1: 2}),
        (frozendict, {1: 2}),
        (collections.deque, [1, 2]),
    )
    for BASE, value in cases:
        class Plain(BASE):
            pass

        # not BASE(value): the iterator of an exact ASCII str has its own type
        expected_type = type(iter(Plain(value)))
        expected_list = list(iter(BASE(value)))

        class SuperSub(BASE):
            calls = 0

            def __iter__(self):
                type(self).calls += 1
                return super().__iter__()

        class DirectSub(BASE):
            calls = 0

            def __iter__(self):
                type(self).calls += 1
                return BASE.__iter__(self)

        for Sub in (SuperSub, DirectSub):
            Sub.calls = 0
            obj = Sub(value)
            it = iter(obj)
            assert Sub.calls == 1, (BASE, Sub.calls)
            assert type(it) is expected_type, (BASE, type(it), expected_type)
            assert list(it) == expected_list, (BASE, list(it), expected_list)
            iter(obj)
            assert Sub.calls == 2, (BASE, Sub.calls)

    class PlainStr(str):
        pass

    assert type(iter(PlainStr("ab"))) is type(iter("\u00e9"))
    assert type(iter("ab")) is not type(iter("\u00e9"))

    m = memoryview(b"abcd")
    assert type(m.__iter__()) is type(iter(m))
    released = memoryview(b"abcd")
    released.release()
    for view, error in (
        (m.cast("B", shape=[2, 2]), NotImplementedError),
        (m.cast("i", shape=[]), TypeError),
        (released, ValueError),
    ):
        for call in (iter, type(view).__iter__):
            try:
                call(view)
            except error:
                pass
            else:
                assert False, (view, call)

    d = {1: 2}
    for view in (d.keys(), d.values(), d.items()):
        try:
            type(view).__iter__(5)
        except TypeError as e:
            assert repr(type(view).__name__) in str(e), e
        else:
            assert False, view
    # GenericAlias.__getattribute__ forwards `__iter__` to the origin, so the
    # GenericAlias iterator is the type's slot, type(ga).__iter__(ga).
    ga = list[int]
    assert type(type(ga).__iter__(ga)) is type(iter(ga))


builtin_descr_iter_not_space_iter()
print("OK")
