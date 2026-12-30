# CPython-suite gap: the suite builds large dict literals, but not in a loop hot
# enough to be compiled, where the table is still virtual when it grows.
# parity-tests reason: a literal with more keys than the first table holds makes
# the trace copy a virtual array of entries into a larger one.
"""A dict literal in a hot loop: its table grows, loses entries, and escapes."""


def grown_once(i):
    d = {"a": i, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7, "i": 8}
    return d["a"] + d["h"] + d["i"] + len(d)


def grown_and_reindexed(i):
    d = {"a": i, "b": 1, "c": 2, "d": 3, "e": 4, "f": 5,
         "g": 6, "h": 7, "i": 8, "j": 9, "k": 10, "l": 11}
    return d["a"] + d["h"] + d["l"] + len(d)


def grown_then_escapes(i):
    d = {"a": i, "b": [i], "c": 2, "d": 3, "e": 4, "f": 5, "g": 6, "h": 7, "i": 8}
    if i % 97 == 0:
        return sum(len(k) for k in d) + d["b"][0]
    return d["b"][0]


def deleted(i):
    d = {"a": i, "b": 2}
    del d["a"]
    d["c"] = i
    return d["c"] + len(d) + ("a" in d) + sum(1 for _ in d)


def missing(i):
    d = {"a": i}
    try:
        return d["q"]
    except KeyError as e:
        return len(e.args[0]) + d["a"]


def check(function, expected):
    for i in range(3000):
        assert function(i) == expected(i), (function.__name__, i, function(i))


check(grown_once, lambda i: i + 7 + 8 + 9)
check(grown_and_reindexed, lambda i: i + 7 + 11 + 12)
check(grown_then_escapes, lambda i: i + 9 if i % 97 == 0 else i)
check(deleted, lambda i: i + 4)
check(missing, lambda i: i + 1)
print("OK")
