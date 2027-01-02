# CPython-suite gap: test_set does not exercise every pair of PyPy's internal
# set strategies (Empty, Int, Bytes, Ascii, Identity, Object) across - and
# difference, nor verify stored-digest reuse and reentrant __hash__/__eq__
# clears during strategy-dispatched differences.
# parity-tests reason: SetStrategy.difference dispatches on strategy pairs
# (unwrapped same-strategy, incompatible-strategy copy, and wrapped
# cross-strategy); observable results, zero-rehash same-strategy behavior,
# base-type preservation, and reentrant callback safety must match CPython
# and PyPy.
"""Parity checks for SetStrategy.difference / - / __sub__ / __rsub__."""


class ObjKey:
    hash_calls = 0

    def __init__(self, v):
        self.v = v

    def __hash__(self):
        ObjKey.hash_calls += 1
        return hash(self.v)

    def __eq__(self, other):
        if isinstance(other, ObjKey):
            return self.v == other.v
        return self.v == other


class IdKey:
    pass


class MySet(set):
    pass


class MyFrozen(frozenset):
    pass


# 1. All pairs across Empty, Int, Bytes, Ascii, Identity, Object.
def make_sets():
    o1, o2, o3 = IdKey(), IdKey(), IdKey()
    return [
        set(),
        {1, 2, 3},
        {2, 4},
        {b"a", b"b"},
        {b"b", b"c"},
        {"a", "b"},
        {"b", "c"},
        {o1, o2},
        {o2, o3},
        {ObjKey(1), ObjKey("a"), ObjKey(b"a")},
        {ObjKey(2), ObjKey("b"), ObjKey(b"b")},
        {1, True, 0, False},
    ]


left_sets = make_sets()
right_sets = make_sets()
for a in left_sets:
    for b in right_sets:
        expected = {x for x in a if x not in b}
        res = a - b
        assert type(res) is set
        assert res == expected
        res_m = a.difference(b)
        assert type(res_m) is set
        assert res_m == expected

        fa = frozenset(a)
        fb = frozenset(b)
        r_ff = fa - fb
        assert type(r_ff) is frozenset
        assert r_ff == expected
        r_fs = fa - b
        assert type(r_fs) is frozenset
        assert r_fs == expected
        r_sf = a - fb
        assert type(r_sf) is set
        assert r_sf == expected


# 2. Same-strategy self difference including NaN (identity equality in sets).
nan = float("nan")
s_nan = {nan, 1}
assert (s_nan - s_nan) == set()
assert (s_nan.difference(s_nan)) == set()
s_int = {1, 2, 3}
assert (s_int - s_int) == set()
s_bytes = {b"a", b"b"}
assert (s_bytes - s_bytes) == set()
s_ascii = {"a", "b"}
assert (s_ascii - s_ascii) == set()
id1, id2 = IdKey(), IdKey()
s_id = {id1, id2}
assert (s_id - s_id) == set()


# 3. Same-strategy ObjectSetStrategy reuses stored hashes (0 __hash__ calls).
ObjKey.hash_calls = 0
oa = {ObjKey(1), ObjKey(2), ObjKey(3)}
ob = {ObjKey(2), ObjKey(4)}
ObjKey.hash_calls = 0
oc = oa - ob
assert ObjKey.hash_calls == 0
assert oc == {1, 3}


# 4. Incompatible strategies keep left intact without losing elements.
assert ({1, 2} - {"a", "b"}) == {1, 2}
assert ({1, 2} - {b"a", b"b"}) == {1, 2}
assert ({b"a", b"b"} - {"a", "b"}) == {b"a", b"b"}
assert ({1, 2} - set()) == {1, 2}
assert ({id1, id2} - {1, 2}) == {id1, id2}


# 5. Compatible cross-strategy differences including bool/int equality.
assert ({1, 2, 3} - {ObjKey(2)}) == {1, 3}
assert ({ObjKey(1), ObjKey(2), ObjKey(3)} - {2}) == {1, 3}
assert ({b"a", b"b"} - {ObjKey(b"b")}) == {b"a"}
assert ({"a", "b"} - {ObjKey("b")}) == {"a"}
assert ({id1, id2} - {ObjKey(id2)}) == {id1}
assert ({True, 2} - {ObjKey(1)}) == {2}
assert ({ObjKey(True), ObjKey(2)} - {1}) == {2}
assert ({1, 2} - {True}) == {2}
assert ({False, 2} - {0}) == {2}


# 6. EmptySetStrategy left and right preserve left's base type.
r1 = set() - {1, 2}
assert type(r1) is set and r1 == set()
r2 = frozenset() - {1, 2}
assert type(r2) is frozenset and r2 == frozenset()
r3 = set() - frozenset([1, 2])
assert type(r3) is set and r3 == set()
r4 = frozenset() - frozenset([1, 2])
assert type(r4) is frozenset and r4 == frozenset()
r5 = {1, 2} - set()
assert type(r5) is set and r5 == {1, 2}
r6 = frozenset([1, 2]) - set()
assert type(r6) is frozenset and r6 == frozenset([1, 2])


# 7. Subclasses, __sub__ / __rsub__, NotImplemented, and TypeError.
ms = MySet({1, 2, 3})
mf = MyFrozen({1, 2, 3})
assert type(ms - {2}) is set and (ms - {2}) == {1, 3}
assert type({1, 2, 3} - ms) is set and ({1, 2, 3} - ms) == set()
assert type(mf - {2}) is frozenset and (mf - {2}) == frozenset({1, 3})
assert type({1, 2, 3} - mf) is set and ({1, 2, 3} - mf) == set()
assert type(ms.difference()) is set and ms.difference() == {1, 2, 3}
assert type(mf.difference()) is frozenset and mf.difference() == frozenset({1, 2, 3})
assert set.__sub__(ms, [1]) is NotImplemented
assert frozenset.__sub__(mf, [1]) is NotImplemented
assert set.__rsub__(ms, [1]) is NotImplemented
assert frozenset.__rsub__(mf, [1]) is NotImplemented
assert set.__rsub__({2}, {1, 2, 3}) == {1, 3}
assert type(frozenset.__rsub__(frozenset({2}), {1, 2, 3})) is set
assert type(set.__rsub__({2}, frozenset({1, 2, 3}))) is frozenset
for bad in ([1], (1,), {1: None}, "1"):
    try:
        _ = {1, 2} - bad
    except TypeError:
        pass
    else:
        raise AssertionError(f"expected TypeError for set - {type(bad)}")


# 8. difference() with 0, 1, and multiple iterable/set/dict arguments.
assert {1, 2, 3}.difference() == {1, 2, 3}
assert {1, 2, 3}.difference([2]) == {1, 3}
assert {1, 2, 3}.difference([2], {3}, {1: "x"}) == set()
assert frozenset({1, 2, 3}).difference([2], {3}) == frozenset({1})
assert {1, 2, 3}.difference(range(2), (x for x in (3,))) == {2}


# 9. Reentrant clear during __eq__ in obj - obj and obj - int.
class ClearLeftOnEq:
    def __init__(self, v, target):
        self.v = v
        self.target = target

    def __hash__(self):
        return hash(self.v)

    def __eq__(self, other):
        self.target.clear()
        return self.v == other


left_oo = set()
left_oo.add(ClearLeftOnEq(1, left_oo))
left_oo.add(ClearLeftOnEq(2, left_oo))
right_oo = {ObjKey(1), ObjKey(3)}
res_oo = left_oo - right_oo
# CPython returns set(); PyPy reads w_set.strategy after clear() (set()).
assert isinstance(res_oo, set) and len(res_oo) <= 1
assert left_oo == set()

left_oi = set()
left_oi.add(ClearLeftOnEq(1, left_oi))
left_oi.add(ClearLeftOnEq(2, left_oi))
res_oi = left_oi - {1, 3}
assert isinstance(res_oi, set) and len(res_oi) <= 1
assert left_oi == set()


# 10. Reentrant clear of right during __eq__ in int - obj.
class ClearRightOnEq:
    def __init__(self, v, target):
        self.v = v
        self.target = target

    def __hash__(self):
        return hash(self.v)

    def __eq__(self, other):
        self.target.clear()
        return self.v == other


right_io = set()
right_io.add(ClearRightOnEq(1, right_io))
right_io.add(ClearRightOnEq(2, right_io))
res_io = {1, 2, 3} - right_io
# CPython returns {1, 2, 3}; PyPy's wrapped walk excludes 1 before right.clear() ({2, 3}).
assert isinstance(res_io, set) and {2, 3}.issubset(res_io) and len(res_io) <= 3
assert right_io == set()


# 11. Reentrant clear of left during __hash__ in obj - int.
class ClearLeftOnHash:
    def __init__(self, v, target):
        self.v = v
        self.target = target
        self.armed = False

    def __hash__(self):
        if self.armed:
            self.target.clear()
        return hash(self.v)

    def __eq__(self, other):
        return self.v == other


k1 = ClearLeftOnHash(1, None)
k2 = ClearLeftOnHash(2, None)
left_h = {k1, k2}
k1.target = left_h
k2.target = left_h
k1.armed = True
k2.armed = True
res_h = left_h - {2}
# CPython reuses cached hashes ({1}, len(left_h)==2); PyPy re-hashes and clears left_h.
assert isinstance(res_h, set) and len(res_h) <= 1


# 12. Exception propagation from __eq__ (and __hash__ only when re-hashed).
class BoomEq:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        return hash(self.v)

    def __eq__(self, other):
        raise ValueError("eq boom")


try:
    _ = {BoomEq(1)} - {1}
except ValueError as e:
    assert str(e) == "eq boom"
else:
    raise AssertionError("expected ValueError from __eq__")


# 13. Hot loop over Int, Bytes, and Ascii sets.
total = 0
for i in range(2000):
    total += len({i, i + 1} - {i + 1, i + 2})
    total += len({b"a", b"b"} - {b"b", b"c"})
    total += len({"a", "b"} - {"b", "c"})
assert total == 2000 * 3


# 14. In-place difference_update / -= across strategy pairs (small-=big, big-=small, self-=self).
for a in make_sets():
    for b in make_sets():
        expected = {x for x in a if x not in b}
        s1 = set(a)
        s1 -= b
        assert s1 == expected
        s2 = set(a)
        s2.difference_update(b)
        assert s2 == expected
    s_self = set(a)
    s_self -= s_self
    assert s_self == set()
    s_self2 = set(a)
    s_self2.difference_update(s_self2)
    assert s_self2 == set()

# Small -= big (uses _difference_base over captured storage) and big -= small
# (walks captured other) with reentrant clear during __eq__.
s_small = set()
s_small.add(ClearLeftOnEq(1, s_small))
s_small.add(ClearLeftOnEq(2, s_small))
s_small -= {ObjKey(1), ObjKey(3), ObjKey(4)}
# CPython returns set(); PyPy keeps the live Empty strategy (set()).
assert s_small == set()

s_diff = set()
s_diff.add(ObjKey(1))
s_diff.add(ObjKey(2))
r_diff = s_diff - {ClearLeftOnEq(1, s_diff), ObjKey(3), ObjKey(4)}
assert r_diff == set() and s_diff == set()

s_big = {ObjKey(1), ObjKey(2), ObjKey(3)}
s_other = set()
s_other.add(ClearRightOnEq(1, s_other))
s_other.add(ClearRightOnEq(2, s_other))
s_big -= s_other
# CPython returns {2, 3}; PyPy walks the captured table ({3}).
assert isinstance(s_big, set) and 3 in s_big and len(s_big) <= 2 and s_other == set()

print("OK")
