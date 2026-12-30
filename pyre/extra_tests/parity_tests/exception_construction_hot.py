# CPython-suite gap: no test builds enough exceptions of each layout to compile
# the constructor call and then checks the fields of every kind.
# parity-tests reason: the builtin `__new__` and `__init__` of an exception are
# traced per layout, alone and below a Python `__init__`; a subclass, another
# argument count, a replaced `__init__` and one that raises take other branches.

import sys

N = 4000


def drive(make, check):
    last = None
    for i in range(N):
        last = make(i)
        if i % 499 == 0:
            check(last, i)
    check(last, N - 1)


class Plain(Exception):
    pass


class Quiet(Exception):
    def __init__(self, a):
        pass


class Stores(Exception):
    def __init__(self, a, b=7):
        self.a = a
        self.b = b


class Forwards(ValueError):
    def __init__(self, a):
        super().__init__(a, "extra")
        self.a = a


class Stop(StopIteration):
    pass


class StopInit(StopIteration):
    def __init__(self, a):
        super().__init__(a + 1)


class Imp(ImportError):
    pass


class Name(NameError):
    pass


class Attr(AttributeError):
    pass


class Os(OSError):
    pass


class Exit(SystemExit):
    pass


class Slots(KeyError):
    __slots__ = ("tag",)

    def __init__(self, a):
        self.tag = a


class Mixed(ValueError, StopIteration):
    pass


def same(cls, *extra):
    def check(e, i):
        assert type(e) is cls, type(e)
        assert e.args == (i,) + extra, e.args
        assert e.__cause__ is None and e.__context__ is None
        assert e.__traceback__ is None and e.__suppress_context__ is False

    return check


def builtin_classes():
    for cls in (
        BaseException, Exception, EOFError, ArithmeticError, ZeroDivisionError,
        TypeError, ValueError, KeyError, IndexError, RuntimeError,
        StopAsyncIteration, OverflowError, NotImplementedError, AssertionError,
        LookupError, UnicodeError, GeneratorExit, KeyboardInterrupt,
        RecursionError, MemoryError, ReferenceError, SystemError, Plain,
    ):
        drive(lambda i: cls(i), same(cls))
    drive(lambda i: ValueError(i, "x", None), same(ValueError, "x", None))
    drive(lambda i: Plain(i, 1, 2, 3, 4, 5, 6, 7), same(Plain, 1, 2, 3, 4, 5, 6, 7))


def layouts_with_fields():
    def stop(cls, shift=0):
        def check(e, i):
            assert type(e) is cls
            assert e.args == (i + shift,) and e.value == i + shift

        return check

    drive(lambda i: StopIteration(i), stop(StopIteration))
    drive(lambda i: Stop(i), stop(Stop))
    drive(lambda i: StopInit(i), stop(StopInit, 1))
    drive(lambda i: Mixed(i), stop(Mixed))

    def empty_stop(e, i):
        assert e.args == () and e.value is None

    drive(lambda i: StopIteration(), empty_stop)

    def imp(cls, msg):
        def check(e, i):
            assert type(e) is cls
            assert e.name is None and e.path is None
            assert sys.version_info < (3, 12) or e.name_from is None
            assert e.msg == (i if msg else None), e.msg

        return check

    for cls in (ImportError, ModuleNotFoundError, Imp):
        drive(lambda i: cls(i), imp(cls, True))
        drive(lambda i: cls(i, 2), imp(cls, False))

    def named(cls, *fields):
        def check(e, i):
            same(cls)(e, i)
            for field in fields:
                assert getattr(e, field) is None

        return check

    for cls in (NameError, UnboundLocalError, Name):
        drive(lambda i: cls(i), named(cls, "name"))
    for cls in (AttributeError, Attr):
        drive(lambda i: cls(i), named(cls, "name", "obj"))

    def os_error(e, i):
        assert e.args == (2, i) and e.errno == 2 and e.strerror == i
        assert e.filename is None

    drive(lambda i: Os(2, i), os_error)
    drive(lambda i: OSError(2, i), os_error)

    def exit_code(e, i):
        assert e.code == i and e.args == (i,)

    drive(lambda i: SystemExit(i), exit_code)
    drive(lambda i: Exit(i), exit_code)

    def exit_pair(e, i):
        assert e.code == (i, 1) and e.args == (i, 1)

    drive(lambda i: Exit(i, 1), exit_pair)

    def syntax(e, i):
        assert e.msg == i and e.args == (i,) and e.lineno is None

    drive(lambda i: SyntaxError(i), syntax)


def python_init():
    drive(lambda i: Quiet(i), same(Quiet))

    def stored(e, i):
        same(Stores)(e, i)
        assert e.a == i and e.b == 7 and e.__dict__ == {"a": i, "b": 7}

    drive(lambda i: Stores(i), stored)

    def stored_kw(e, i):
        assert e.args == (i,) and e.a == i and e.b == i + 1

    drive(lambda i: Stores(i, b=i + 1), stored_kw)

    def forwarded(e, i):
        assert e.args == (i, "extra") and e.a == i

    drive(lambda i: Forwards(i), forwarded)

    def slot(e, i):
        assert e.args == (i,) and e.tag == i

    drive(lambda i: Slots(i), slot)


def raised():
    total = 0
    for i in range(N):
        try:
            raise Stores(i)
        except Exception as e:
            assert e.__traceback__.tb_next is None
            total += e.a + e.args[0]
        try:
            raise Quiet(i) from None
        except Quiet as e:
            assert e.__suppress_context__
            total += e.args[0]
    assert total == 3 * sum(range(N)), total


def init_replaced():
    class Changes(Exception):
        def __init__(self, a):
            self.a = a

    seen = []
    for i in range(N):
        if i == N // 2:
            Changes.__init__ = lambda self, a: setattr(self, "a", -a)
        if i == N - 100:
            del Changes.__init__
        e = Changes(i)
        assert e.args == (i,)
        seen.append(getattr(e, "a", None))
    assert seen[N // 2 - 1] == N // 2 - 1
    assert seen[N // 2] == -(N // 2)
    assert seen[N - 101] == -(N - 101) and seen[N - 100] is None


def init_raises():
    class Refuses(Exception):
        def __init__(self, a):
            if a % 3 == 0:
                raise KeyError(a)
            super().__init__(-a)

    hits = total = 0
    for i in range(N):
        try:
            total += Refuses(i).args[0]
        except KeyError as e:
            assert e.args == (i,)
            hits += 1
    assert hits == len(range(0, N, 3))
    assert total == -sum(i for i in range(N) if i % 3)


def errors():
    for cls in (StopIteration, ImportError, NameError, AttributeError, SystemExit):
        for _ in range(300):
            try:
                cls.__init__()
            except TypeError:
                pass
            else:
                raise AssertionError(cls)
        for _ in range(300):
            try:
                cls(bogus=1)
            except TypeError:
                pass
            else:
                raise AssertionError(cls)


builtin_classes()
layouts_with_fields()
python_init()
raised()
init_replaced()
init_raises()
errors()
print("OK")
