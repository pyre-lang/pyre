# CPython-suite gap: test_dictcomps checks small comprehensions once; no test
# repeats an int key after the comprehension loop has been compiled.
# parity-tests reason: `MAP_ADD` on an int-strategy dict overwrites
# `entries[i].value` of an existing key. A store that misses that field leaves
# the old value, or replaces the key, without raising.


def comprehension(keys):
    return {k: i for i, k in enumerate(keys)}


def statement(keys):
    d = {}
    i = 0
    for k in keys:
        d[k] = i
        i += 1
    return d


def comprehension_str_values(keys):
    return {k: str(i) for i, k in enumerate(keys)}


def check(label, keys):
    got = comprehension(keys)
    want = statement(keys)
    assert len(got) == len(want), (label, len(got), len(want))
    assert list(got) == list(want), (label, "keys", list(got)[:8], list(want)[:8])
    for k in want:
        assert got[k] == want[k], (label, k, got[k], want[k])
    strs = comprehension_str_values(keys)
    assert list(strs) == list(want), (label, "str keys", list(strs)[:8])
    for k in want:
        assert strs[k] == str(want[k]), (label, k, strs[k], want[k])


# The loop is compiled while the key is already present.
for distinct in (1, 7, 500):
    check("overwrite %d" % distinct, [i % distinct for i in range(8000)])

# The loop is compiled while every key is new; the keys then repeat, more than
# once so that a damaged entry is also looked up again.
for distinct in (1500, 3000):
    check("insert then repeat %d" % distinct, [i % distinct for i in range(distinct * 4 + 5)])

# Negative keys, and a run of new keys after the repeats.
check("negative", [-(i % 1500) - 1 for i in range(6000)])
check("grow after repeat", [i % 1500 for i in range(4000)] + list(range(1500, 6000)))

print("OK")
