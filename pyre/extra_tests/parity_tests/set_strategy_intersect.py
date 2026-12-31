# CPython-suite gap: test_set does not exercise every pair of PyPy's internal
# set strategies (Empty, Int, Bytes, Ascii, Identity, Object) across &,
# intersection, &=, and intersection_update, nor verify stored-digest reuse,
# shorter-side object retention, and reentrant __hash__/__eq__ clears during
# strategy-dispatched intersections.
# parity-tests reason: SetStrategy.intersect and SetStrategy.intersect_update
# dispatch on strategy pairs (unwrapped same-strategy, incompatible fast exit,
# and wrapped cross-strategy); observable results, identity retention, and
# reentrant callback safety must match CPython and PyPy.


class ObjKey:
    hash_calls = 0

    def __init__(self, v, tag=None):
        self.v = v
        self.tag = tag

    def __hash__(self):
        ObjKey.hash_calls += 1
        return hash(self.v)

    def __eq__(self, other):
        if isinstance(other, ObjKey):
            return self.v == other.v
        return self.v == other


class BoomEq:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        return 17

    def __eq__(self, other):
        raise ValueError("eq boom")


# 1. All pairs across Empty, Int, Bytes, Ascii, Identity, Object (set & frozenset).
o1, o2, o3 = object(), object(), object()
groups = [
    (set(), frozenset()),
    ({1, 2}, frozenset({1, 2})),
    ({2, 3, 4}, frozenset({2, 3, 4})),
    ({b"a", b"b"}, frozenset({b"a", b"b"})),
    ({"a", "b"}, frozenset({"a", "b"})),
    ({o1, o2}, frozenset({o1, o2})),
    ({o2, o3}, frozenset({o2, o3})),
    ({(1, 2), (3, 4)}, frozenset({(1, 2), (3, 4)})),
]
expected_ref = [set(g[0]) for g in groups]
for i, gi in enumerate(groups):
    for j, gj in enumerate(groups):
        exp = expected_ref[i] & expected_ref[j]
        for a in gi:
            for b in gj:
                r1 = a & b
                assert r1 == exp and type(r1) is type(a), (a, b, r1, exp)
                r2 = a.intersection(b)
                assert r2 == exp and type(r2) is type(a), (a, b, r2, exp)
                if isinstance(a, set):
                    c = a.copy()
                    c &= b
                    assert c == exp and type(c) is set, (a, b, c, exp)
                    d = a.copy()
                    d.intersection_update(b)
                    assert d == exp and type(d) is set, (a, b, d, exp)

# 2. Self-intersection.
for s in [set(), {1, 2}, {b"a"}, {"x"}, {o1}, {ObjKey(1)}]:
    assert (s & s) == s
    c = s.copy()
    c &= c
    assert c == s
fs = frozenset({1, 2})
assert (fs & fs) == fs and isinstance(fs & fs, frozenset)

# 3. Same-strategy Object & Object reuses stored digests without rehashing.
oa = {ObjKey(10), ObjKey(20)}
ob = {ObjKey(10), ObjKey(20), ObjKey(30)}
ObjKey.hash_calls = 0
r_ab = oa & ob
r_ba = ob & oa
assert ObjKey.hash_calls == 0, ObjKey.hash_calls
assert r_ab == {10, 20}
assert r_ba == {10, 20}

# 4. Equal-but-distinct objects retain the shorter operand's object.
# On an equal-length tie, CPython keeps the right operand while PyPy keeps left.
a1, a2 = ObjKey(1, "a1"), ObjKey(2, "a2")
b1, b2, b3 = ObjKey(1, "b1"), ObjKey(2, "b2"), ObjKey(3, "b3")
assert next(iter({a1, a2} & {b1, b2, b3})) is a1
assert next(iter({b1, b2, b3} & {a1, a2})) is a1 or next(iter({b1, b2, b3} & {a1, a2})) is a2
tie_l = ObjKey(5, "L")
tie_r = ObjKey(5, "R")
tie_item = next(iter({tie_l} & {tie_r}))
assert tie_item is tie_l or tie_item is tie_r

# 5. Raising __eq__ propagates from & and intersection_update.
ea = {BoomEq(1)}
eb = {BoomEq(2)}
for fn in (lambda: ea & eb, lambda: ea.intersection(eb), lambda: ea.copy().intersection_update(eb)):
    try:
        fn()
    except ValueError as e:
        assert str(e) == "eq boom", e
    else:
        raise AssertionError("expected ValueError")

# 6. Reentrant __eq__ clearing both sets mid-intersection stays safe.
eq_armed = False
left_box = []
right_box = []


class ClearOnEq:
    def __init__(self, tag):
        self.tag = tag

    def __hash__(self):
        return 42

    def __eq__(self, other):
        if eq_armed:
            left_box[0].clear()
            right_box[0].clear()
        return self.tag == other.tag


left_box.append({ClearOnEq(1), ClearOnEq(2)})
right_box.append({ClearOnEq(1), ClearOnEq(2)})
eq_armed = True
res = left_box[0] & right_box[0]
assert isinstance(res, set)
eq_armed = False

# 7. Reentrant __hash__ clearing destination set during wrapped intersection.
hash_armed = False
hash_right_box = []


class ClearOnHash:
    def __hash__(self):
        if hash_armed:
            hash_right_box[0].clear()
        return hash(1)

    def __eq__(self, other):
        return other == 1


k = ClearOnHash()
hash_left = {k}
hash_right_box.append({1, 2})
hash_armed = True
r_hash = hash_left & hash_right_box[0]
hash_armed = False
assert len(r_hash) == 1 and next(iter(r_hash)) is k

# 8. Hot loop over Int, Bytes, and Ascii intersections.
total = 0
a_int, b_int = {1, 2, 3}, {2, 3, 4}
a_str, b_str = {"a", "b"}, {"b", "c"}
a_bytes, b_bytes = {b"x", b"y"}, {b"y", b"z"}
for _ in range(2000):
    total += len(a_int & b_int)
    total += len(a_int & a_str)
    total += len(a_str & b_str)
    total += len(a_bytes & b_bytes)
    total += len(a_bytes & a_str)
assert total == 2000 * 4


# 9. In-place `&=` dispatches directly through `intersect_update`, without
# invoking a subclass `__len__` override.
class BoomLen(set):
    def __len__(self):
        raise RuntimeError("__len__ called")


boom = BoomLen({1, 2, 3})
boom &= {2, 3, 4}
assert 2 in boom and 3 in boom and 1 not in boom and 4 not in boom
print("OK")
