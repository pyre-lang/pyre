# CPython-suite gap: no test builds enough dict subclass instances to compile
# the loop and then checks each instance's own mapping and slots.
# parity-tests reason: the mapping of a dict subclass instance is stored through
# the instance map, so a hot constructor call traces the slot store of a fresh
# instance. Further slots, slot values whose type changes, and a class with
# `__del__` take the other branches of the same allocation and store.

import gc


class D(dict):
    pass


class S(dict):
    __slots__ = ("a", "b")


class Attr(dict):
    def __init__(self, i):
        self["key"] = i
        self.first = i
        self.second = i + 0.5


def build(cls, n):
    kept = []
    for i in range(n):
        d = cls()
        if i % 500 == 0:
            d[i] = i
            kept.append(d)
    return kept


for cls in (D, S, D):
    kept = build(cls, 6000)
    assert [dict(d) for d in kept] == [{i: i} for i in range(0, 6000, 500)]
    assert all(type(d) is cls for d in kept)


def slots(n):
    kept = []
    for i in range(n):
        s = S()
        s.a = i
        # The slot holds an int, a float and an object in turn.
        s.b = i if i < n // 3 else (i / 2 if i < 2 * n // 3 else str(i))
        s[i] = s.a
        if i % 700 == 0:
            kept.append((i, s))
    return kept


for i, s in slots(9000):
    assert s.a == i and dict(s) == {i: i}
    assert s.b == (i if i < 3000 else (i / 2 if i < 6000 else str(i)))


def attrs(n):
    last = None
    for i in range(n):
        last = Attr(i)
        assert last["key"] == last.first == i
        assert last.second == i + 0.5
    return last


assert vars(attrs(6000)) == {"first": 5999, "second": 5999.5}


def first_attribute(cls, n):
    # The attribute store follows the slot store with nothing in between.
    total = 0
    for i in range(n):
        d = cls()
        d.a = i
        total += d.a
    return total


for cls in (D, S):
    assert first_attribute(cls, 6000) == sum(range(6000))


class WithDel(dict):
    count = 0

    def __del__(self):
        type(self).count += 1


build(WithDel, 6000)
for _ in range(3):
    gc.collect()
assert WithDel.count == 6000, WithDel.count

print("OK")
