# CPython-suite gap: test_set does not exercise every pair of PyPy's internal
# set strategies (Empty, 0-length non-empty, Int, Bytes, Ascii, Identity,
# Object) across == and !=, nor reentrant __eq__ clear/discard mutations on
# strategy-dispatched equality.
# parity-tests reason: SetStrategy.equals dispatches across Empty, 0-length
# non-empty, Integer, Bytes, Ascii, Identity, Object, and frozenset pairs,
# including incompatible same-length sets and reentrant __eq__ mutations.


class ObjKey:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        return self.v

    def __eq__(self, other):
        if isinstance(other, ObjKey):
            return self.v == other.v
        return self.v == other


class IdentKey:
    pass


class ClearSelfOnEq:
    def __init__(self, v, target):
        self.v = v
        self.target = target

    def __hash__(self):
        return self.v

    def __eq__(self, other):
        if self.target is not None:
            t = self.target
            self.target = None
            t.clear()
        return self.v == other


class DiscardSelfOnEq:
    def __init__(self, v, target, item):
        self.v = v
        self.target = target
        self.item = item

    def __hash__(self):
        return self.v

    def __eq__(self, other):
        if self.target is not None:
            t = self.target
            self.target = None
            t.discard(self.item)
        return self.v == other


def emptied(s):
    s -= s
    return s


def make_sets():
    ident_a = IdentKey()
    ident_b = IdentKey()
    return [
        set(),
        frozenset(),
        emptied({1, 2}),
        emptied({b"a", b"b"}),
        emptied({"a", "b"}),
        {1, 2},
        frozenset({1, 2}),
        {1, 3},
        {b"a", b"b"},
        {b"a", b"c"},
        {"a", "b"},
        {"a", "c"},
        {ident_a, ident_b},
        {ident_a, IdentKey()},
        {ObjKey(1), ObjKey(2)},
        {ObjKey(1), ObjKey(3)},
        {1, "a"},
        {True, 2},
    ]


# 1. Pairwise == and != across all strategy combinations and set/frozenset.
sets = make_sets()
for a in sets:
    for b in sets:
        eq = a == b
        ne = a != b
        assert eq == (not ne)
        if len(a) != len(b):
            assert not eq
        else:
            expected = all(x in b for x in a)
            assert eq == expected

# 2. Same-length incompatible strategies never compare equal (and stay distinct).
assert {1, 2} != {b"a", b"b"}
assert {1, 2} != {"a", "b"}
assert {b"a", b"b"} != {"a", "b"}
assert {1, 2} != {IdentKey(), IdentKey()}
assert {b"a", b"b"} != {IdentKey(), IdentKey()}
assert {"a", "b"} != {IdentKey(), IdentKey()}

# 3. bool/int equality across strategies and 0-length non-empty equality.
assert {1, 2} == {True, 2}
assert frozenset({0, 1}) == {False, True}
assert emptied({1, 2}) == set() == frozenset() == emptied({"a"}) == emptied({b"b"})

# 4. NaN identity equality inside sets (pypy3 interns float("nan") literals).
nan1 = float("nan")
nan2 = float("nan")
assert {nan1} == {nan1}
assert ({nan1} == {nan2}) is (nan1 is nan2)

# 5. Non-set operands return False / True for == / !=.
for other in ([1, 2], (1, 2), {1: None, 2: None}, "12", 12, None):
    assert ({1, 2} == other) is False
    assert ({1, 2} != other) is True
    assert (frozenset({1, 2}) == other) is False
    assert (frozenset({1, 2}) != other) is True

# 6. Reentrant clear() and discard() on self during __eq__ (cross-oracle agreement).
s1 = {1, 2}
s2 = {ClearSelfOnEq(1, s1), 2}
assert (s1 == s2) is True
assert s1 == set()

s3 = {1, 2}
s4 = {DiscardSelfOnEq(1, s3, 2), 2}
assert (s3 == s4) is True
assert s3 == {1}

print("OK")
