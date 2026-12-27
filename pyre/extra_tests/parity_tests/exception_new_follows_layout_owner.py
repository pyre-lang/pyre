# CPython-suite gap: test_exceptions does not list a fieldless exception before a
# base that adds instance fields and then read those fields back.
# parity-tests reason: checks constructor results and __new__ refusals, not JIT counters.
# pyre-check: pypy-diverges[TypeError]: pins BaseException.__new__(cls) accepting a class whose base adds instance fields (pypy3: "is not safe, use V.__new__()")

"""The base that adds instance fields allocates a multiply-inheriting exception."""


def make(first, second):
    return type("V", (first, second), {})


FIELDLESS = (ValueError, TypeError, RuntimeError, KeyError, Exception)

FIELDS = (
    (StopIteration, (1, 2), {"value": 1}),
    (OSError, (1, 2), {"errno": 1, "strerror": 2, "filename": None}),
    (ImportError, ("m",), {"msg": "m", "name": None, "path": None}),
    (NameError, ("m",), {"name": None}),
    (AttributeError, ("m",), {"name": None, "obj": None}),
    (SystemExit, (1, 2), {"code": (1, 2)}),
    (SyntaxError, ("m",), {"msg": "m", "lineno": None, "text": None}),
)


def check(exc, args, fields):
    assert exc.args == args, (type(exc).__mro__, exc.args)
    for name, value in fields.items():
        got = getattr(exc, name)
        assert got == value, (type(exc).__mro__, name, got)


def fields_survive():
    for first in FIELDLESS:
        for second, args, fields in FIELDS:
            if issubclass(second, first):
                continue
            cls = make(first, second)
            sub = type("Sub", (cls,), {})
            slotted = type("Slotted", (first, second), {"__slots__": ("extra",)})
            for c in (cls, sub, slotted):
                kept = [c(*args) for _ in range(20)]
                pressure = [[i] for i in range(200)]
                assert pressure[-1] == [199]
                for exc in kept:
                    check(exc, args, fields)
                    assert type(exc) is c


def groups():
    cls = make(ValueError, BaseExceptionGroup)
    inner = [ValueError(1)]
    exc = cls("m", inner)
    assert exc.message == "m"
    assert exc.exceptions == (inner[0],)


def user_new_delegates():
    class V(ValueError, StopIteration):
        def __new__(cls, *args):
            return super().__new__(cls, *args)

    check(V(1, 2), (1, 2), {"value": 1})


def explicit_new():
    for second in (StopIteration, ImportError, NameError, AttributeError, SystemExit):
        cls = make(ValueError, second)
        for owner in (ValueError, Exception, BaseException, second):
            exc = owner.__new__(cls, 1)
            assert type(exc) is cls
            assert exc.args == (1,)
        assert type(BaseException.__new__(second, 1)) is second


def super_new_refused():
    # `super()` finds `ValueError.__new__`, which is another constructor.
    class V(ValueError, OSError):
        def __new__(cls, *args):
            return super().__new__(cls, *args)

    try:
        V(2, "m")
    except TypeError as e:
        assert str(e) == "ValueError.__new__(V) is not safe, use OSError.__new__()", str(e)
    else:
        raise AssertionError("super().__new__ was not refused")

    # The class inherits the Python `__new__` of `P`, which `V.__new__` hides.
    class P(OSError):
        def __new__(cls, *args):
            return super().__new__(cls, *args)

    cls = make(ValueError, P)
    try:
        cls(2, "m")
    except TypeError as e:
        assert str(e) == "ValueError.__new__(V) is not safe, use OSError.__new__()", str(e)
    else:
        raise AssertionError("ValueError.__new__ was not refused")
    assert make(P, ValueError)(2, "m").errno == 2

    # A builtin `__new__` in the class body does not replace the constructor.
    class X(ValueError, OSError):
        __new__ = ValueError.__new__

    assert X(2, "m").errno == 2


def memory_error_new():
    for owner, cls in (
        (Exception, MemoryError),
        (Exception, make(MemoryError, ValueError)),
        (ValueError, make(MemoryError, ValueError)),
        (MemoryError, make(ValueError, MemoryError)),
        (MemoryError, make(MemoryError, StopIteration)),
    ):
        try:
            owner.__new__(cls, 1)
        except TypeError as e:
            assert "is not safe" in str(e), str(e)
        else:
            raise AssertionError((owner, cls.__mro__))
    assert MemoryError.__new__(make(MemoryError, ValueError), 1).args == (1,)
    assert ValueError.__new__(make(ValueError, MemoryError), 1).args == (1,)
    assert make(MemoryError, StopIteration)(1).value == 1

    # `E` comes first and brings the constructor of `Exception`, although the
    # MRO reaches `MemoryError.__new__` before `Exception.__new__`.
    class E(Exception):
        pass

    cls = make(E, MemoryError)
    assert cls(1).args == Exception.__new__(cls, 1).args == (1,)
    assert make(type("F", (MemoryError,), {}), ValueError)(1).args == (1,)


def hot():
    class V(ValueError, StopIteration):
        pass

    total = 0
    for i in range(3000):
        neighbour = [i]
        try:
            raise V(i)
        except ValueError as exc:
            total += exc.value
        assert neighbour == [i]
    assert total == 3000 * 2999 // 2


fields_survive()
groups()
user_new_delegates()
hot()
explicit_new()
super_new_refused()
memory_error_new()
print("OK")
