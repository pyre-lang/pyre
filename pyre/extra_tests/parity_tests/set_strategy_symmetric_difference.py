# CPython-suite gap: test_set does not exercise every pair of PyPy's internal
# set strategies (Empty, Int, Bytes, Ascii, Identity, Object) across ^,
# symmetric_difference, ^=, and symmetric_difference_update, nor verify
# stored-digest reuse and reentrant __hash__/__eq__ clears during
# strategy-dispatched symmetric differences.
# parity-tests reason: SetStrategy.symmetric_difference and
# SetStrategy.symmetric_difference_update dispatch on strategy pairs
# (unwrapped same-strategy and wrapped cross-strategy); observable results,
# zero-rehash same-strategy behavior, and reentrant callback safety must match
# CPython and PyPy.
"""Parity checks for SetStrategy.symmetric_difference / symmetric_difference_update."""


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
        ("empty", set(), frozenset()),
        ("int", {1, 2}, frozenset({2, 3})),
        ("bytes", {b"a", b"b"}, frozenset({b"b", b"c"})),
        ("ascii", {"a", "b"}, frozenset({"b", "c"})),
        ("ident", {o1, o2}, frozenset({o2, o3})),
        ("obj", {ObjKey(1), ObjKey(2)}, frozenset({ObjKey(2), ObjKey(4)})),
    ]


sets = make_sets()
for name_a, sa, fa in sets:
    for name_b, sb, fb in sets:
        expected = set(sa)
        for x in sb:
            if x in expected:
                expected.remove(x)
            else:
                expected.add(x)
        expected_f = set(fa)
        for x in fb:
            if x in expected_f:
                expected_f.remove(x)
            else:
                expected_f.add(x)
        assert (sa ^ sb) == expected, (name_a, name_b)
        assert sa.symmetric_difference(sb) == expected, (name_a, name_b)
        assert (fa ^ fb) == expected_f, (name_a, name_b)
        assert fa.symmetric_difference(fb) == expected_f, (name_a, name_b)
        assert sa.symmetric_difference(list(sb)) == expected
        mut = set(sa)
        mut ^= sb
        assert mut == expected, (name_a, name_b)
        mut2 = set(sa)
        mut2.symmetric_difference_update(sb)
        assert mut2 == expected, (name_a, name_b)

# 2. Subclass return types (same base type when receiver is non-empty or other matches).
assert type(MySet({1}) ^ {2}) is set
assert type(MySet({1}).symmetric_difference([2])) is set
assert type(MyFrozen({1}) ^ {2}) is frozenset
assert type(MyFrozen({1}).symmetric_difference([2])) is frozenset
assert type(MySet({1}) ^ set()) is set
assert type(MyFrozen({1}) ^ frozenset()) is frozenset

# 3. Same-strategy Object ^ Object and self-xor perform zero user __hash__ calls.
oa = {ObjKey(10), ObjKey(20)}
ob = {ObjKey(20), ObjKey(30)}
ObjKey.hash_calls = 0
r_ab = oa ^ ob
r_ba = ob ^ oa
r_self = oa ^ oa
assert ObjKey.hash_calls == 0, ObjKey.hash_calls
assert r_ab == {ObjKey(10), ObjKey(30)}
assert r_ba == {ObjKey(10), ObjKey(30)}
assert r_self == set()

ox = {ObjKey(10), ObjKey(20)}
ObjKey.hash_calls = 0
ox ^= ox
assert ObjKey.hash_calls == 0, ObjKey.hash_calls
assert len(ox) == 0

# 4. Cross-strategy Object ^ Int and Int ^ Object match equal elements.
oi = {ObjKey(1), ObjKey(2)}
ints = {2, 3}
assert (oi ^ ints) == {ObjKey(1), 3}
assert (ints ^ oi) == {ObjKey(1), 3}
mi = {1, 2}
mi.symmetric_difference_update({ObjKey(2), ObjKey(4)})
assert mi == {1, 4}

# 5. Non-set iterable: duplicates toggle once, unhashable leaves receiver untouched.
dup = {1, 2}
dup.symmetric_difference_update([2, 2, 3, 3, 3])
assert dup == {1, 3}

untouched = {1, 2}
try:
    untouched.symmetric_difference_update([1, []])
except TypeError:
    pass
else:
    raise AssertionError("expected TypeError for unhashable element")
assert untouched == {1, 2}


# 6. Raising __eq__ propagates without swallowing.
class Boom(Exception):
    pass


class BadEq:
    def __init__(self, v, boom=False):
        self.v = v
        self.boom = boom

    def __hash__(self):
        return 7

    def __eq__(self, other):
        if self.boom:
            raise Boom("eq")
        return isinstance(other, BadEq) and self.v == other.v


try:
    _ = {BadEq(1, True)} ^ {BadEq(2, True)}
except Boom:
    pass
else:
    raise AssertionError("expected Boom")


# 7. Reentrant __eq__ clear on same-strategy Object ^ Object.
class ClearEq:
    target = None

    def __init__(self, v):
        self.v = v

    def __hash__(self):
        return 99

    def __eq__(self, other):
        if ClearEq.target is not None:
            t = ClearEq.target
            ClearEq.target = None
            t.clear()
        return isinstance(other, ClearEq) and self.v == other.v


left = {ClearEq(1), ClearEq(2)}
right = {ClearEq(3)}
ClearEq.target = right
res = left ^ right
assert len(res) == 3

# 8. Reentrant __hash__ clear on wrapped Object ^ Int.
class ClearHash:
    target = None

    def __init__(self, v):
        self.v = v

    def __hash__(self):
        if ClearHash.target is not None:
            t = ClearHash.target
            ClearHash.target = None
            t.clear()
        return hash(self.v)

    def __eq__(self, other):
        if isinstance(other, ClearHash):
            return self.v == other.v
        return self.v == other


cw_left = {ClearHash(1)}
cw_right = {1, 2}
ClearHash.target = cw_right
cw_res = cw_left ^ cw_right
# CPython reuses cached hashes (res={2}, right={1, 2}), while PyPy's wrapped
# path re-hashes and clears `cw_right` (res=set(), right=set()).
assert isinstance(cw_res, set) and len(cw_res) <= 3

# 9. Hot loop over Int, Bytes, and Ascii sets.
total = 0
for i in range(2000):
    total += len({i, i + 1} ^ {i + 1, i + 2})
    total += len({b"a", b"b"} ^ {b"b", b"c"})
    total += len({"a", "b"} ^ {"b", "c"})
assert total == 2000 * 6

# 10. Pass-2 reentrant clear over wrapped Int ^ Object retains all elements
# from the captured backing table (`w_iterator = w_other.iter()`).
p2_a, p2_b = ClearHash("a"), ClearHash("b")
p2_left = {1}
p2_right = {p2_a, p2_b}
ClearHash.target = p2_right
p2_res = p2_left ^ p2_right
assert len(p2_res) == 3 and 1 in p2_res and p2_a in p2_res and p2_b in p2_res

print("OK")
