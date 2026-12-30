# pyre-check: pypy-diverges[NameError]: pypy3 implements 3.11, which has no `frozendict` builtin
# CPython-suite gap: the minor collection has to start in the store of the
# mapping into the new instance, which only a tiny nursery and allocations of
# varying size arrange.
# parity-tests reason: pins that `dict.__new__` and `frozendict.__new__` return
# the instance at its new address when the slot store collects.
# parity-env: PYPY_GC_NURSERY=64k
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""A dict subclass instance survives a collection that runs while it is created."""


class D(dict):
    pass


class F(frozendict):
    pass


def make(cls, n):
    keep = [None] * 8
    for i in range(n):
        pad = (None,) * (i % 7) + (i,)
        d = cls()
        assert type(d) is cls, i
        d.tag = i
        keep[i & 7] = d
        old = keep[(i + 1) & 7]
        assert old is None or old.tag == i - 7
        assert pad[-1] == i
    return d.tag


assert make(D, 30000) == 29999
assert make(F, 30000) == 29999
print("OK")
