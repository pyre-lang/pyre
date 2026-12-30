# CPython-suite gap: the minor collection has to start while the elements are
# copied into the new frozenset, which only a tiny nursery arranges.
# parity-tests reason: pins that `intersection`, `symmetric_difference` and the
# set-to-frozenset lookup use the frozenset at its new address.
# parity-env: PYPY_GC_NURSERY=64k
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""A new frozenset survives a collection that runs while it is filled."""


def results(n):
    left = frozenset(["a", "b", "c"])
    right = frozenset(["b", "c", "d"])
    for i in range(n):
        pad = (None,) * (i % 7)
        assert left.intersection(right) == {"b", "c"}, i
        assert left.symmetric_difference(right) == {"a", "d"}, i
        assert len(pad) == i % 7


def lookups(n):
    table = {frozenset(["a", "b"])}
    probe = {"a", "b"}
    for i in range(n):
        pad = (None,) * (i % 7)
        assert probe in table, i
        assert len(pad) == i % 7


results(20000)
lookups(20000)
print("OK")
