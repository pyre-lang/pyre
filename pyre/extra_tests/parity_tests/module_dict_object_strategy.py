# CPython-suite gap: module tests omit non-string keys and mixed-key order
# across PyPy's ModuleDictStrategy exit.
# parity-tests reason: this directly targets the PyPy/pyre module-dict storage
# transition and its unified object-strategy operations.

"""One ModuleDictStrategy exit preserves non-str CRUD and unified ordering."""

builtins = __builtins__
mapping = builtins.__dict__ if hasattr(builtins, "__dict__") else builtins
assert isinstance(mapping, dict)

keys = ("__parity_module_a", -99887766, "__parity_module_b", None)
later = (-99887765, "__parity_module_c")
try:
    # The integer triggers the strategy switch between two string inserts.
    for key, value in zip(keys, (1, "one", 3, "none")):
        mapping[key] = value
    assert list(mapping.items())[-4:] == [
        (keys[0], 1),
        (keys[1], "one"),
        (keys[2], 3),
        (keys[3], "none"),
    ]

    mapping[keys[1]] = "ONE"
    assert mapping[keys[1]] == "ONE"
    assert mapping.pop(keys[1]) == "ONE"
    assert keys[1] not in mapping
    del mapping[keys[3]]
    assert keys[3] not in mapping

    # Later inserts share one order regardless of key type; popitem is LIFO.
    mapping[later[0]] = 4
    mapping[later[1]] = 5
    assert mapping.popitem() == (later[1], 5)
    assert mapping.popitem() == (later[0], 4)
    assert mapping.popitem() == (keys[2], 3)
    assert mapping.popitem() == (keys[0], 1)
finally:
    for key in keys + later:
        mapping.pop(key, None)


class CountingHashKey:
    calls = 0

    def __hash__(self):
        CountingHashKey.calls += 1
        return 12345

    def __eq__(self, other):
        return self is other


class Instance:
    pass


instance = Instance()
instance.attr = 1

# setdefault hashes a key its strategy does not hold once, both on the call
# that switches the dict to the object strategy and on later calls after the
# switch: a fresh module dict, the typed strategies, and an instance __dict__.
for label, target in (
    ("module", type(builtins)("__parity_module_setdefault").__dict__),
    ("str", {"a": 1}),
    ("int", {1: 1}),
    ("bytes", {b"a": 1}),
    ("identity", {Instance(): 1}),
    ("instance", instance.__dict__),
):
    first, second = CountingHashKey(), CountingHashKey()
    observed = []
    for key, value in ((first, 1), (second, 2), (first, 3)):
        CountingHashKey.calls = 0
        observed.append((target.setdefault(key, value), CountingHashKey.calls))
    assert observed == [(1, 1), (2, 1), (1, 1)], (label, observed)

# setdefault with a key of the strategy's own type answers the stored value or
# stores the default, returning the default object itself; a module-global
# rewritten in place keeps answering its current value.
own_module = type(builtins)("__parity_module_setdefault_own")
own_module.__dict__["counter"] = 1
own_module.__dict__["counter"] = 2
identity_key = Instance()
for label, target, key, present, expected in (
    ("module", own_module.__dict__, "fresh", "counter", 2),
    ("str", {"a": 1}, "fresh", "a", 1),
    ("int", {1: 1}, 7, 1, 1),
    ("bytes", {b"a": 1}, b"fresh", b"a", 1),
    ("identity", {identity_key: 1}, Instance(), identity_key, 1),
):
    default = [label]
    assert target.setdefault(present, default) == expected, label
    assert target.setdefault(key, default) is default, label
    assert target.setdefault(key, [label]) is default, label
    assert target[key] is default, label
    assert len(target) >= 2, label


# A table created inside a compiled loop holds its key callbacks, so the
# stores that follow in the same iteration can hash and compare.
def build_in_a_hot_loop(n):
    total = 0
    for i in range(n):
        d = {None: i, "?": i}
        s = set()
        s.add((1,))
        s.add("a")
        total += len(d) + len(s) + d[None] - d["?"]
    return total


assert build_in_a_hot_loop(5000) == 20000


# A dict iterator compares the length, then notices a replaced key only once it
# has produced as many keys as it started with. `popitem` and `clear` give the
# slots back, so refilling after them is not an error; a keyed delete is.
def iterate(d, mutate, at):
    out = []
    try:
        for i, key in enumerate(d):
            out.append(key)
            if i == at:
                mutate(d, key)
    except RuntimeError as e:
        out.append(str(e))
    return out


def replace_current(d, key):
    del d[key]
    d["new"] = 0


def replace_last(d, key):
    last, _ = d.popitem()
    d[last * 2] = 0


def refill(d, key):
    items = list(d.items())
    d.clear()
    d.update(items)


def exhausted_stays_exhausted(d):
    it = iter(d)
    list(it)
    d["new"] = 0
    return next(it, "stop"), it.__length_hint__()


def size_error_is_sticky(d):
    it = iter(d)
    next(it)
    d["new"] = 0
    seen = []
    for _ in range(2):
        try:
            next(it)
        except RuntimeError as e:
            seen.append(str(e))
        d.pop("new", None)
    return seen, it.__length_hint__()


for source in ({"a": 1, "b": 2, "c": 3}, {1: 1, 2: 2, 3: 3}, {(1,): 1, 2: 2, "c": 3}):
    print(iterate(dict(source), replace_current, 0))
    print(iterate(dict(source), replace_current, 2))
    print(iterate(dict(source), replace_last, 0))
    print(iterate(dict(source), refill, 0))
    print(exhausted_stays_exhausted(dict(source)))
    print(size_error_is_sticky(dict(source)))


# A lookup with another key type can rebuild the table without the slots of
# deleted keys. The walk goes on behind the entry it produced last.
class Unequal:
    def __init__(self, key):
        self.hash = hash(key)

    def __hash__(self):
        return self.hash

    def __eq__(self, other):
        return False


def switch_during_iteration(keys, switch, make_iter):
    d = {key: str(i) for i, key in enumerate(keys)}
    del d[keys[0]]
    del d[keys[1]]
    it = make_iter(d)
    out = [next(it)]
    switch(d, keys[3])
    out.extend(it)
    return out


objects = [object() for _ in range(6)]
for keys in ([1, 2, 3, 4, 5, 6], list("abcdef"), [b"a", b"b", b"c", b"d", b"e", b"f"], objects):
    expected = [(key, str(i)) for i, key in enumerate(keys)][2:]
    for switch in (lambda d, key: d.get(Unequal(key)), lambda d, key: d.get(1.5)):
        assert switch_during_iteration(keys, switch, iter) == [k for k, _ in expected]
        assert switch_during_iteration(keys, switch, lambda d: iter(d.values())) == [v for _, v in expected]
        assert switch_during_iteration(keys, switch, lambda d: iter(d.items())) == expected
        assert switch_during_iteration(keys, switch, reversed) == [k for k, _ in reversed(expected)]


# The values come from the current table. A key iterator over the old one would
# also miss a key added after the switch.
def replace_after_switch(keys, make_iter):
    d = {key: str(i) for i, key in enumerate(keys)}
    it = make_iter(d)
    out = [next(it)]
    d.get(Unequal(keys[1]))
    d[keys[1]] = "new"
    out.extend(it)
    return out


for keys in ([1, 2, 3], list("abc"), [b"a", b"b", b"c"], objects[:3]):
    print(replace_after_switch(keys, lambda d: iter(d.values())))
    assert replace_after_switch(keys, lambda d: reversed(d.values())) == ["2", "new", "0"]
    assert replace_after_switch(keys, lambda d: iter(d.items())) == [(keys[0], "0"), (keys[1], "new"), (keys[2], "2")]
    assert replace_after_switch(keys, lambda d: reversed(d.items())) == [(keys[2], "2"), (keys[1], "new"), (keys[0], "0")]


# A key of another type rebuilds a table of str keys and the walk keeps its
# position in it. An insertion that fails does not.
def insert_during_iteration(deleted, make_iter):
    d = {key: str(i) for i, key in enumerate("abcde")}
    for key in deleted:
        del d[key]
    it = make_iter(d)
    out = [next(it)]
    del d["abcde"[len(deleted)]]
    d[1] = "new"
    try:
        out.extend(it)
    except RuntimeError as e:
        out.append(str(e))
    return out


def fail_to_insert(deleted):
    d = {key: str(i) for i, key in enumerate("abcde")}
    for key in deleted:
        del d[key]
    it = iter(d)
    out = [next(it)]
    try:
        d[[]] = 0
    except TypeError:
        pass
    out.extend(it)
    return out


for deleted in ("", "a", "ab"):
    print(insert_during_iteration(deleted, iter))
    print(insert_during_iteration(deleted, lambda d: iter(d.values())))
    print(insert_during_iteration(deleted, lambda d: iter(d.items())))
    print(fail_to_insert(deleted))

for deleted in ("", "a"):
    print(insert_during_iteration(deleted, reversed))
    print(insert_during_iteration(deleted, lambda d: reversed(d.values())))
    print(insert_during_iteration(deleted, lambda d: reversed(d.items())))


# A key replaced before the walk reaches it is no error, also when the new key
# or a lookup changes the strategy. `at` entries come out before the change.
def add_other_type(d, key):
    del d[3]
    d[b"new"] = 0


def switch_then_replace(d, key):
    d.get(Unequal(2))
    del d[3]
    d[4] = 0


def replace_then_switch(d, key):
    del d[3]
    d[4] = 0
    d.get(Unequal(2))


def replace_produced_then_switch(d, key):
    del d[1]
    d[4] = 0
    d.get(Unequal(2))


def pop_last_then_switch(d, key):
    d.popitem()
    d["new"] = 0


def refill_other_type(d, key):
    d.clear()
    d.update({"a": 0, "b": 1, "c": 2})


for mutate in (
    add_other_type,
    switch_then_replace,
    replace_then_switch,
    replace_produced_then_switch,
    pop_last_then_switch,
    refill_other_type,
):
    for at in range(3):
        print(mutate.__name__, at, iterate({1: 1, 2: 2, 3: 3}, mutate, at))

print("OK")
