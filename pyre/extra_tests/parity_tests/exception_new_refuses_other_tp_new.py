# CPython-suite gap: test_exceptions does not call __new__ of one builtin exception
# for a class that takes its constructor from another one.
# parity-tests reason: checks constructor selection and __new__ refusals, not JIT counters.

"""`__new__` refuses a class that inherits another exception's constructor."""


def make(first, second):
    return type("V", (first, second), {})


def refuses(owner, cls, *args):
    try:
        exc = owner.__new__(cls, *args)
    except TypeError as e:
        assert "is not safe, use %s.__new__()" % cls.__name__ in str(e), str(e)
    else:
        raise AssertionError((owner, cls.__mro__, exc))


INNER = [ValueError(1)]
FIELDLESS = (ValueError, KeyError, RuntimeError, Exception)


def builtin_classes():
    for cls in (OSError, FileNotFoundError, BlockingIOError):
        for owner in (Exception, BaseException):
            refuses(owner, cls, 2, "m")
    for cls in (BaseExceptionGroup, ExceptionGroup):
        refuses(BaseException, cls, "m", INNER)
        # The refusal comes before the check of the arguments.
        refuses(BaseException, cls)
    assert type(OSError.__new__(FileNotFoundError, 2, "m")) is FileNotFoundError
    assert type(Exception.__new__(ValueError, 1)) is ValueError


def multiple_bases():
    for first in FIELDLESS:
        for second, args in ((OSError, (2, "m")), (BaseExceptionGroup, ("m", INNER))):
            for bases in ((first, second), (second, first)):
                if issubclass(bases[1], bases[0]):
                    continue
                cls = make(*bases)
                for c in (cls, type("Sub", (cls,), {})):
                    for owner in (first, Exception, BaseException):
                        refuses(owner, c, *args)
                    assert type(second.__new__(c, *args)) is c
                    assert type(c(*args)) is c


def user_new():
    class W(OSError, ValueError):
        def __new__(cls, *args):
            return super().__new__(cls, *args)

    assert W(2, "m").errno == 2


def hot():
    class V(ValueError, OSError):
        pass

    class G(Exception, BaseExceptionGroup):
        pass

    total = 0
    for i in range(3000):
        neighbour = [i]
        try:
            raise V(i, "m")
        except ValueError as exc:
            total += exc.errno
        assert G("m", INNER).exceptions == (INNER[0],)
        assert neighbour == [i]
    assert total == 3000 * 2999 // 2


def hot_refusal():
    refused = 0
    for i in range(3000):
        try:
            BaseException.__new__(OSError, i)
        except TypeError:
            refused += 1
    assert refused == 3000


def bases_change_in_a_hot_loop():
    class A(ValueError):
        pass

    class B(KeyError):
        pass

    class C(A):
        pass

    class P:
        pass

    class Q:
        pass

    class R(P):
        pass

    def accepted(new, cls, args, bases):
        n = 0
        for i in range(6000):
            if i == 4000:
                cls.__bases__ = bases
            try:
                new(cls, *args)
                n += 1
            except TypeError as exc:
                assert "is not a subtype of" in str(exc), exc
        return n

    # Without a `__new__` of its own, `ValueError.__new__` is the one of
    # `BaseException`, which accepts both bases.
    expected = 4000 if "__new__" in ValueError.__dict__ else 6000
    assert accepted(ValueError.__new__, C, (1,), (B,)) == expected
    assert accepted(KeyError.__new__, C, (1,), (B,)) == 6000
    # `object` stays on the MRO.
    assert accepted(object.__new__, R, (), (Q,)) == 6000

    def direct(cls):
        n = 0
        for i in range(6000):
            if i == 4000:
                cls.__bases__ = (A,)
            try:
                KeyError.__new__(cls, i)
                n += 1
            except TypeError:
                pass
        return n

    assert direct(C) == expected


builtin_classes()
multiple_bases()
user_new()
hot()
hot_refusal()
bases_change_in_a_hot_loop()
print("OK")
