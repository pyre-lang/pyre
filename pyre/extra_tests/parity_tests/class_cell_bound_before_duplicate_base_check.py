# pyre-check: pypy-diverges[AssertionError]: PyPy stores the class cell before W_TypeObject.__init__, so a __slots__ iterator and a failed __qualname__ see it bound; 3.15 binds it after reading __slots__ and the qualname, before the duplicate-base check.
# CPython-suite gap: test_super and test_descr never read a class body's
# __class__ cell from a __slots__ iterator or after a class statement that
# failed.
# parity-tests reason: type.__new__ binds __classcell__ after reading
# __slots__ and __qualname__ and before it rejects a duplicate base.

"""type.__new__ binds the class cell between __slots__ and the base checks."""

CELLS = []


def cell_value():
    try:
        return CELLS[-1]().__name__
    except NameError:
        return None


class Base:
    pass


for meta in ({}, {"metaclass": type}):
    seen = []

    def slots():
        seen.append(cell_value())
        yield "a"

    try:

        class E(Base, Base, **meta):
            CELLS.append(lambda: __class__)
            __slots__ = slots()

    except TypeError as e:
        assert "duplicate base class" in str(e), str(e)
    else:
        raise AssertionError("duplicate base accepted")
    assert seen == [None], (meta, seen)
    assert cell_value() == "E", (meta, cell_value())

    try:

        class Q(**meta):
            CELLS.append(lambda: __class__)
            __qualname__ = 3

    except TypeError:
        pass
    else:
        raise AssertionError("non-str __qualname__ accepted")
    assert cell_value() is None, (meta, cell_value())

print("OK")
