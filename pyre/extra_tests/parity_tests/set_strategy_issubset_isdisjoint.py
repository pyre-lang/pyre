# CPython-suite gap: test_set does not exercise every pair of PyPy's internal
# set strategies (Empty, Int, Bytes, Ascii, Identity, Object) across issubset,
# issuperset, rich comparisons, and isdisjoint, or clear sets reentrantly
# inside __eq__ during a same-strategy Object probe.
# parity-tests reason: SetStrategy.issubset and SetStrategy.isdisjoint dispatch
# on strategy pairs (unwrapped same-strategy, incompatible fast exit, and
# wrapped cross-strategy); both the cross-strategy results and reentrant
# callback safety must match CPython and PyPy.


class ObjKey:
    hash_calls = 0

    def __init__(self, v):
        self.v = v

    def __hash__(self):
        ObjKey.hash_calls += 1
        return hash(self.v)

    def __eq__(self, other):
        return self.v == other


class BoomEq:
    def __init__(self, v):
        self.v = v

    def __hash__(self):
        return 17

    def __eq__(self, other):
        raise ValueError("eq boom")


def check_pair(a, b, exp_sub, exp_disj):
    assert a.issubset(b) is exp_sub, (a, b)
    assert b.issuperset(a) is exp_sub, (a, b)
    assert (a <= b) is exp_sub, (a, b)
    assert (b >= a) is exp_sub, (a, b)
    assert (a < b) is (exp_sub and len(a) < len(b)), (a, b)
    assert (b > a) is (exp_sub and len(a) < len(b)), (a, b)
    assert (a == b) is (exp_sub and len(a) == len(b)), (a, b)
    assert (a != b) is not (exp_sub and len(a) == len(b)), (a, b)
    assert a.isdisjoint(b) is exp_disj, (a, b)
    assert b.isdisjoint(a) is exp_disj, (a, b)


# 1. All pairs across Empty, Int, Bytes, Ascii, Identity, Object (set & frozenset).
o1, o2 = object(), object()
groups = [
    (set(), frozenset()),
    ({1, 2}, frozenset({1, 2})),
    ({1, 2, 3}, frozenset({1, 2, 3})),
    ({b"a", b"b"}, frozenset({b"a", b"b"})),
    ({"a", "b"}, frozenset({"a", "b"})),
    ({o1, o2}, frozenset({o1, o2})),
    ({(1, 2), (3, 4)}, frozenset({(1, 2), (3, 4)})),
]
expected_ref = [set(g[0]) for g in groups]
for i, gi in enumerate(groups):
    for j, gj in enumerate(groups):
        exp_sub = expected_ref[i].issubset(expected_ref[j])
        exp_disj = expected_ref[i].isdisjoint(expected_ref[j])
        for a in gi:
            for b in gj:
                check_pair(a, b, exp_sub, exp_disj)

# 2. Cross-strategy equal elements (Int vs Object with custom __eq__).
k1, k2 = ObjKey(1), ObjKey(2)
s_int = {1, 2}
s_obj = {k1, k2}
s_obj_big = {ObjKey(1), ObjKey(2), ObjKey(3)}
check_pair(s_int, s_obj, True, False)
check_pair(s_obj, s_int, True, False)
check_pair(s_int, s_obj_big, True, False)
assert s_obj.issubset(s_obj_big) is True
assert s_obj.isdisjoint(s_obj_big) is False

# 3. Same-strategy Object vs Object reuses stored digests without rehashing.
oa = {ObjKey(10), ObjKey(20)}
ob = {ObjKey(10), ObjKey(20), ObjKey(30)}
ObjKey.hash_calls = 0
assert oa.issubset(ob) is True
assert oa.isdisjoint(ob) is False
assert ObjKey.hash_calls == 0, ObjKey.hash_calls

# 4. Raising __eq__ propagates from subset and isdisjoint probes.
ea = {BoomEq(1)}
eb = {BoomEq(2)}
for fn in (lambda: ea.issubset(eb), lambda: ea.isdisjoint(eb), lambda: ea <= eb):
    try:
        fn()
    except ValueError as e:
        assert str(e) == "eq boom", e
    else:
        raise AssertionError("expected ValueError")

# 5. Reentrant __eq__ clearing both sets mid-walk stays safe.
armed = False
left_box = []
right_box = []


class ClearOnEq:
    def __init__(self, tag):
        self.tag = tag

    def __hash__(self):
        return 42

    def __eq__(self, other):
        if armed:
            left_box[0].clear()
            right_box[0].clear()
        return self.tag == other.tag


left_box.append({ClearOnEq(1), ClearOnEq(2)})
right_box.append({ClearOnEq(1), ClearOnEq(2)})
armed = True
res_sub = left_box[0].issubset(right_box[0])
assert isinstance(res_sub, bool)

armed = False
left_box[0] = {ClearOnEq(1), ClearOnEq(2)}
right_box[0] = {ClearOnEq(3), ClearOnEq(4)}
armed = True
res_disj = left_box[0].isdisjoint(right_box[0])
assert isinstance(res_disj, bool)
armed = False

# 6. Hot loop over Int, Bytes, and Ascii sets.
total = 0
a_int, b_int = {1, 2, 3}, {1, 2, 3, 4}
a_str, b_str = {"a", "b"}, {"a", "b", "c"}
a_bytes, b_bytes = {b"x"}, {b"x", b"y"}
for _ in range(2000):
    total += int(a_int.issubset(b_int))
    total += int(a_int.isdisjoint(a_str))
    total += int(a_str.issubset(b_str))
    total += int(a_bytes.issubset(b_bytes))
    total += int(a_bytes.isdisjoint(a_str))
assert total == 2000 * 5

# 7. Reentrant __hash__ clearing destination set during wrapped probe.
hash_armed = False
hash_right_box = []


class ClearOnHash:
    def __hash__(self):
        if hash_armed:
            hash_right_box[0].clear()
        return hash(1)

    def __eq__(self, other):
        return other == 1


hash_left = {ClearOnHash()}
hash_right_box.append({1})
hash_armed = True
assert hash_left.issubset(hash_right_box[0]) is True

hash_armed = False
hash_right_box[0] = {1}
hash_armed = True
assert hash_left.isdisjoint(hash_right_box[0]) is False
hash_armed = False
print("OK")
