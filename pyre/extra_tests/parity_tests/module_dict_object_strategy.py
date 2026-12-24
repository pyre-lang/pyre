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

print("OK")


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
    d.popitem()
    d["new"] = 0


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
