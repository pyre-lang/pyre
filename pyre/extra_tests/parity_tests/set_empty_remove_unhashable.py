# pyre-check: pypy-diverges[AssertionError]: pypy3's EmptySetStrategy.remove answers without hashing, so set().remove([]) is KeyError and set().discard([]) is None there
# CPython-suite gap: `test_set` asserts TypeError for an unhashable `remove`
# and `discard` only on a populated set, so it never reaches the empty set.
#
# An empty set hashes the key before answering remove, discard and
# membership, the same as a populated one.
#
# parity-tests reason: the empty arm silently answered instead of raising.
#
# The second half repeats each operation in a loop long enough to compile: the
# message names the container in every iteration, and an error raised by
# `__eq__` is left as it is.


def outcome(fn, arg):
    try:
        return repr(fn(arg))
    except Exception as e:
        return type(e).__name__


for s in (set(), {1}, {"a"}):
    for name in ("remove", "discard", "__contains__"):
        got = outcome(getattr(s, name), [])
        assert got == "TypeError", (len(s), name, got)

s = {1}
s.remove(1)
assert outcome(s.remove, []) == "TypeError"
assert outcome(s.discard, {}) == "TypeError"

# A set argument is retried as a frozenset and stays a miss.
assert outcome(set().remove, {1}) == "KeyError"
assert outcome(set().discard, {1}) == "None"

LOOP = """
def loop(n):
    messages = {}
    for i in range(n):
        try:
            %s
        except TypeError as e:
            message = str(e)
            messages[message] = messages.get(message, 0) + 1
    return messages
"""


class RaisingEq:
    def __hash__(self):
        return 1

    def __eq__(self, other):
        raise TypeError("eq")


stored = RaisingEq()
env = {
    "bad": [],
    "probe": RaisingEq(),
    "d": {},
    "s": set(),
    "one_key": {stored: 1},
    "one_element": {stored},
}
statements = {
    "dict key": [
        "d[bad] = 1",
        "d[bad]",
        "del d[bad]",
        "bad in d",
        "d.get(bad)",
        "d.setdefault(bad, 1)",
        "{bad: 1}",
        "[1 for _ in (1,) if {bad: 1}]",
        "{x: 1 for x in (bad,)}",
    ],
    "set element": [
        "s.add(bad)",
        "bad in s",
        "s.discard(bad)",
        "s.remove(bad)",
        "{bad}",
        "{x for x in (bad,)}",
    ],
    "eq": [
        "one_key[probe] = 1",
        "one_key[probe]",
        "del one_key[probe]",
        "probe in one_element",
        "one_element.add(probe)",
    ],
}
try:
    env["fd"] = frozendict({1: 2})
except NameError:
    pass
else:
    statements["frozendict key"] = ["fd[bad]"]

for operand, sources in statements.items():
    if operand == "eq":
        message = "eq"
    else:
        message = "cannot use 'list' as a %s (unhashable type: 'list')" % operand
    for source in sources:
        namespace = dict(env)
        exec(LOOP % source, namespace)
        got = namespace["loop"](3000)
        assert got == {message: 3000}, (source, got)

print("OK")
