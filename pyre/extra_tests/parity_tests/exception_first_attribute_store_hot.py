# CPython-suite gap: no test stores the first instance attribute on enough
# fresh exception objects of each layout to compile the store and then checks
# the dict, reduce, delete, class-attribute, slots, raise, and keep-alive
# paths of that store.
# parity-tests reason: the first store of a new attribute on a fresh exception
# (`class A(ValueError): def __init__(self, x): self.x = x`) goes through
# `getdict` and `make_instance_dict`; a second attribute, a store after
# construction, `__dict__`, `__reduce__`, `del`, a class attribute, `__slots__`,
# raise/catch, and many live instances take other branches.

N = 3000


def drive(make, check):
    last = None
    for i in range(N):
        last = make(i)
        if i % 499 == 0:
            check(last, i)
    check(last, N - 1)


class ValueAttr(ValueError):
    def __init__(self, x):
        self.x = x


class KeyAttr(KeyError):
    def __init__(self, x):
        self.x = x


class StopAttr(StopIteration):
    def __init__(self, x):
        self.x = x


class ImportAttr(ImportError):
    def __init__(self, x):
        self.x = x


class TwoAttr(ValueError):
    def __init__(self, x):
        self.x = x
        self.y = x + 1


class ClassMarker(ValueError):
    marker = 7

    def __init__(self, x):
        assert self.marker == 7
        self.x = x
        self.marker = x


class SlotAttr(KeyError):
    __slots__ = ("x",)

    def __init__(self, x):
        self.x = x


class Plain(ValueError):
    pass


def one_attr(cls):
    def check(e, i):
        assert type(e) is cls, type(e)
        assert e.x == i, e.x
        assert e.args == (i,), e.args

    drive(lambda i: cls(i), check)


def construct_and_read(cls):
    total = 0
    for i in range(N):
        total += cls(i).x
    assert total == sum(range(N)), total


def two_attrs():
    def check(e, i):
        assert e.x == i and e.y == i + 1
        assert e.__dict__ == {"x": i, "y": i + 1}

    drive(lambda i: TwoAttr(i), check)


def after_construction():
    def make(i):
        e = ValueAttr(i)
        e.z = i + 2
        return e

    def check(e, i):
        assert e.x == i and e.z == i + 2
        assert e.__dict__["z"] == i + 2

    drive(make, check)


def dict_identity():
    def check(e, i):
        d = e.__dict__
        assert d is e.__dict__
        assert d == {"x": i}, d

    drive(lambda i: ValueAttr(i), check)


def reduce_without_attributes():
    def check(e, i):
        r = e.__reduce__()
        assert r[0] is Plain
        assert r[1] == (i,), r[1]
        if len(r) > 2:
            state = r[2]
            assert not state, state

    drive(lambda i: Plain(i), check)


def reduce_with_attributes():
    def check(e, i):
        r = e.__reduce__()
        assert r[0] is ValueAttr
        assert r[1] == (i,), r[1]
        assert len(r) > 2
        state = r[2]
        assert state["x"] == i, state

    drive(lambda i: ValueAttr(i), check)


def delete_attr():
    for i in range(N):
        e = ValueAttr(i)
        del e.x
        try:
            e.x
        except AttributeError:
            pass
        else:
            raise AssertionError("expected AttributeError")
        assert "x" not in e.__dict__


def class_attr_shadow():
    def check(e, i):
        assert e.x == i
        assert e.marker == i
        assert ClassMarker.marker == 7

    drive(lambda i: ClassMarker(i), check)


def slots():
    def check(e, i):
        assert type(e) is SlotAttr
        assert e.x == i
        assert e.args == (i,)

    drive(lambda i: SlotAttr(i), check)


def raised():
    total = 0
    for i in range(N):
        try:
            raise ValueAttr(i)
        except ValueAttr as e:
            total += e.x
    assert total == sum(range(N)), total


def kept_alive():
    held = []
    for i in range(200):
        held.append(ValueAttr(i))
    for i, e in enumerate(held):
        assert e.x == i, (i, e.x)
        assert e.__dict__["x"] == i


one_attr(ValueAttr)
one_attr(KeyAttr)
one_attr(StopAttr)
one_attr(ImportAttr)
construct_and_read(ValueAttr)
construct_and_read(KeyAttr)
construct_and_read(ImportAttr)
two_attrs()
after_construction()
dict_identity()
reduce_without_attributes()
reduce_with_attributes()
delete_attr()
class_attr_shadow()
slots()
raised()
kept_alive()
print("OK")
