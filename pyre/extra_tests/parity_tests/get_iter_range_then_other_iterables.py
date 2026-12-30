# CPython-suite gap: the suite does not run one hot `for` loop and one hot
# list comprehension over a `range` thousands of times and then feed the same
# code objects a list, a tuple, a user `__iter__`, a dict and other ranges.
# parity-tests reason: the trace specialises GET_ITER on the receiver being an
# exact `range`; that test has to be a guard in the trace, or a later
# non-range receiver is read through the range layout.
#
# listcomp_range_then_other_iterables:
# the suite does not run one hot list comprehension over a `range` thousands of times and
# then feed the same code object a list, a tuple, a user iterator, a dict, a generator,
# and other ranges. a single-generator comprehension compiles to BUILD_LIST 0 + LIST_APPEND,
# which sizes the list from the iterator's length hint. The hint differs per receiver kind
# (exact, absent, raising), and one traced code object has to stay correct across all of

def f(x):
    t = 0
    for i in x:
        t += i
    return t

class It:
    def __iter__(self):
        return iter((7, 8))

r = range(5)
objs = [r] * 4000 + [[1, 2, 3], (4, 5), It(), {6: 0}, r, range(2, 6), range(0, 9, 3)] * 300
s = 0
k = 0
n = len(objs)
while k < n:
    s += f(objs[k])
    k += 1
assert s == 60700, s

def g(x):
    return [i for i in x]
s = 0
k = 0
while k < n:
    s += len(g(objs[k])) + sum(g(objs[k]))
    k += 1
assert s == 86700, s

def listcomp_range_then_other_iterables():
    def g(x):
        return [i for i in x]


    class It:
        def __iter__(self):
            return iter((7, 8))


    class HintRaise:
        def __iter__(self):
            return self

        def __next__(self):
            raise StopIteration

        def __length_hint__(self):
            raise ValueError("x")


    class Gen:
        def __iter__(self):
            yield 1
            yield 2


    r = range(5)
    objs = [r] * 4000 + [
        [1, 2, 3],
        (4, 5),
        It(),
        {6: 0},
        r,
        range(2, 6),
        range(0, 9, 3),
        HintRaise(),
        Gen(),
    ] * 300
    s = 0
    k = 0
    n = len(objs)
    while k < n:
        s += len(g(objs[k])) + sum(g(objs[k]))
        k += 1
    assert s == 88200, s
listcomp_range_then_other_iterables()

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
