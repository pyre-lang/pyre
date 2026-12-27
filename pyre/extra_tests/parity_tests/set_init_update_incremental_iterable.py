# CPython-suite gap: the suite never asserts that set()/frozenset()/set.__init__/
# set.update/SET_UPDATE stop advancing the iterable on the first unhashable item
# or exception and keep earlier items inserted, or that issubset/issuperset
# return True on self-identity.
# parity-tests reason: pyre drained the whole iterable via collect_iterable
# before inserting; PyPy's _update_from_iterable alternates space.next and
# w_set.add element by element, and descr_issubset/descr_issuperset short-circuit
# on self-identity.

def check_unhashable_stops(label, fn, target=None):
    log = []

    def gen():
        log.append("y1")
        yield 1
        log.append("y2")
        yield []
        log.append("after")
        yield 2

    try:
        fn(gen())
    except TypeError:
        pass
    else:
        raise AssertionError(f"{label}: expected TypeError")
    assert log == ["y1", "y2"], (label, log)
    if target is not None:
        assert target == {1}, (label, target)


def check_raising_keeps_prefix(label, fn, target):
    log = []

    def gen():
        log.append("y1")
        yield 1
        log.append("y2")
        raise ValueError("boom")

    try:
        fn(gen())
    except ValueError as e:
        assert str(e) == "boom", (label, e)
    else:
        raise AssertionError(f"{label}: expected ValueError")
    assert log == ["y1", "y2"], (label, log)
    assert target == {1}, (label, target)


def check_infinite_stops(label, fn):
    def inf():
        yield 1
        yield []
        while True:
            yield 2

    try:
        fn(inf())
    except TypeError:
        pass
    else:
        raise AssertionError(f"{label}: expected TypeError")


# 1. Unhashable element stops iteration and preserves earlier insertions.
check_unhashable_stops("set", set)
check_unhashable_stops("frozenset", frozenset)
s_init = set()
check_unhashable_stops("set.__init__", s_init.__init__, s_init)
s_upd = set()
check_unhashable_stops("set.update", s_upd.update, s_upd)
check_unhashable_stops("SET_UPDATE", lambda g: {*g})

# 2. Exception raised after yielding preserves earlier insertions.
s_init_err = set()
check_raising_keeps_prefix("set.__init__ raise", s_init_err.__init__, s_init_err)
s_upd_err = set()
check_raising_keeps_prefix("set.update raise", s_upd_err.update, s_upd_err)

# 3. Infinite generator stops immediately on the unhashable element.
check_infinite_stops("inf set", set)
check_infinite_stops("inf frozenset", frozenset)
check_infinite_stops("inf __init__", set().__init__)
check_infinite_stops("inf update", set().update)
check_infinite_stops("inf SET_UPDATE", lambda g: {*g})

# 4. intersection() stops early and keeps the unwrapped unhashable TypeError.
log_inter = []


def gen_inter():
    log_inter.append("y1")
    yield 1
    log_inter.append("y2")
    yield []
    log_inter.append("after")
    yield 2


try:
    {1, 2}.intersection(gen_inter())
except TypeError as e:
    assert "unhashable type" in str(e), str(e)
    assert "cannot use" not in str(e), str(e)
else:
    raise AssertionError("intersection: expected TypeError")
assert log_inter == ["y1", "y2"], log_inter

# 5. Dict-view iterator keeps backing dict alive across allocating hashing.
class AllocKey:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        # Allocate temporary objects during hashing to trigger nursery traffic.
        _ = [i for i in range(16)]
        return self.v

    def __eq__(self, other):
        return isinstance(other, AllocKey) and self.v == other.v


d = {AllocKey(i): str(i) * 8 for i in range(32)}
assert len(set(d.keys())) == 32
su = set()
su.update(d.keys())
assert len(su) == 32

# 6. Hot loop exercising compiled traces for set(gen), s.update(gen), and {*gen}.
total = 0
for i in range(2000):
    def pair(x=i):
        yield x
        yield x + 1

    s1 = set(pair())
    s2 = set()
    s2.update(pair())
    s3 = {*pair()}
    total += len(s1) + len(s2) + len(s3)
assert total == 2000 * 6

# 7. descr_issubset / descr_issuperset self-identity short-circuit.
for sample in (
    set(),
    {1, 2},
    {float("nan")},
    frozenset(),
    frozenset({1, 2}),
    frozenset({float("nan")}),
):
    assert sample.issubset(sample) is True
    assert sample.issuperset(sample) is True
e1 = frozenset(x for x in ())
e2 = frozenset(x for x in ())
assert e1.issubset(e2) is True
assert e1.issuperset(e2) is True


class EmptyFS(frozenset):
    pass


ef = EmptyFS()
assert ef.issubset(ef) is True
assert ef.issuperset(ef) is True
assert ef.issubset(e1) is True
assert ef.issuperset(e1) is True

# 8. W_SetObject._descr_update with 0, 1, 5, and 6 operands (both sides of
# UNROLL_CUTOFF = 5 for loop_unrolling_heuristic).
multi_total = 0
for i in range(1000):
    m0 = {i}
    m0.update()
    m1 = {i}
    m1.update({i + 1})
    m5 = {i}
    m5.update({i + 1}, [i + 2], (i + 3,), {i + 4}, [i + 5])
    m6 = {i}
    m6.update({i + 1}, [i + 2], (i + 3,), {i + 4}, [i + 5], (i + 6,))
    multi_total += len(m0) + len(m1) + len(m5) + len(m6)
assert multi_total == 1000 * (1 + 2 + 6 + 7), multi_total
print("OK")
