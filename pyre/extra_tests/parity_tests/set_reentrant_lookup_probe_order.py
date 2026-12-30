# CPython-suite gap: test_set does not assert the exact __eq__ probe order
# after deleting and reinserting colliding keys into a set, nor that a raising
# __eq__ on the reused deletion slot fires before later colliding entries.
# parity-tests reason: RPython's rdict.ll_dict_lookup /
# rordereddict.ll_dict_lookup follow the hash index probe sequence (so a
# reinserted key occupying a deleted slot is compared before surviving entries
# in that collision chain) rather than walking entries in insertion order.

log = []


class K:
    def __init__(self, name, h=5, boom=False):
        self.name = name
        self.h = h
        self.boom = boom

    def __hash__(self):
        return self.h

    def __eq__(self, other):
        log.append((self.name, other.name))
        if self.boom:
            raise ValueError(f"boom:{self.name}")
        return False


a, b, c, d, q = K("a"), K("b"), K("c"), K("d"), K("q")
s = {a, b, c}
s.remove(a)
s.add(d)
sq = {q}

# 1. Membership probe order.
log.clear()
assert (q in s) is False
assert log == [("d", "q"), ("b", "q"), ("c", "q")], log

# 2. Same-strategy issubset and isdisjoint probe order.
log.clear()
assert sq.issubset(s) is False
assert log == [("d", "q"), ("b", "q"), ("c", "q")], log

log.clear()
assert sq.isdisjoint(s) is True
assert log == [("d", "q"), ("b", "q"), ("c", "q")], log

# 3. discard probe order.
log.clear()
s.discard(q)
assert log == [("d", "q"), ("b", "q"), ("c", "q")], log

# 4. Raising __eq__ on d stops before b and c are compared.
d_boom = K("d", boom=True)
s2 = {a, b, c}
s2.remove(a)
s2.add(d_boom)
log.clear()
try:
    _ = q in s2
except ValueError as e:
    assert str(e) == "boom:d", e
else:
    raise AssertionError("expected ValueError")
assert log == [("d", "q")], log

# 5. add probe order (mutates s, so run last).
log.clear()
s.add(q)
assert log == [("d", "q"), ("b", "q"), ("c", "q")], log
print("OK")
