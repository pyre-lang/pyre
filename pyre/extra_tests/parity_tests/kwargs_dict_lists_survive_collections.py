# CPython-suite gap: test_dict and test_extcall check the contents of `**kwargs`
# dicts, but do not collect while such a dict grows, shrinks or is copied.
# parity-tests reason: the storage of a `**kwargs` dict is two GC lists, which
# must keep every key with its value across resizes and collections.
# The keys and values of a `**kwargs` dict stay paired while the dict grows,
# shrinks, is copied and changes strategy, with collections in between.
import gc


class Value:
    def __init__(self, n):
        self.n = n


def collect(**kw):
    return kw


def forward(**kw):
    return collect(**kw)


def names(count):
    return ["key%d" % i for i in range(count)]


def check(d, expected):
    assert [(k, v.n) for k, v in d.items()] == expected
    for k, n in expected:
        assert d[k].n == n


for count in (0, 1, 4, 5, 8, 9, 15, 16, 17, 40):
    src = {name: Value(i) for i, name in enumerate(names(count))}
    expected = [(name, i) for i, name in enumerate(names(count))]
    d = forward(**src)
    del src
    gc.collect()
    check(d, expected)

    copy = d.copy()
    d["extra"] = Value(-1)
    gc.collect()
    check(copy, expected)
    check(d, expected + [("extra", -1)])

    popped = [d.popitem() for _ in range(count + 1)]
    gc.collect()
    assert [(k, v.n) for k, v in popped] == [("extra", -1)] + expected[::-1]
    assert not d
    try:
        d.popitem()
    except KeyError:
        pass
    else:
        raise AssertionError("popitem on an empty dict")

    for name in names(count):
        d[name] = Value(len(d))
    check(d, expected)

    copy.clear()
    copy["again"] = Value(7)
    check(copy, [("again", 7)])


def grow(d):
    for i in range(6):
        d["grow%d" % i] = Value(i)
    return d


# Old dicts that receive young keys and values.
kept = [collect(first=Value(i)) for i in range(50)]
gc.collect()
for d in kept:
    grow(d)
junk = [[i] * 20 for i in range(20000)]
gc.collect()
for i, d in enumerate(kept):
    check(d, [("first", i)] + [("grow%d" % j, j) for j in range(6)])

# A key that is not a str moves every pair to the object strategy.
d = collect(a=Value(1), b=Value(2))
d[3] = Value(3)
check(d, [("a", 1), ("b", 2), (3, 3)])


def hot(n):
    total = 0
    for i in range(n):
        d = collect(a=i, b=1, c=2, d=3, e=4)
        d["a"] = i + 1
        total += d["a"] + d["e"] + len(d)
    return total


assert hot(20000) == sum(i + 1 + 4 + 5 for i in range(20000))
print("OK")
