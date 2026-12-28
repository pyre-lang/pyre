# CPython-suite gap: `test_tuple` hashes nested tuples once each, never inside
# a loop long enough to be compiled, so a call that reaches the wrong entry
# point only in compiled code goes unnoticed there.
#
# parity-tests reason: the element's `__hash__` is an interpreter-level
# function reached through the type's method table, so the compiled tuple hash
# calls it by the address the table stores.


def nested(n):
    for i in range(n):
        key = ((i, 2),)
        assert hash(key) == hash(((i, 2),)), i
    return hash(((7, 2),))


def as_members(n):
    seen = set()
    table = {}
    for i in range(n):
        key = (("name", i & 3),)
        seen.add(key)
        table[key] = i
    return sorted(seen), sorted(table)


print(nested(5000) == hash(((7, 2),)))
print(as_members(5000))
print("OK")
