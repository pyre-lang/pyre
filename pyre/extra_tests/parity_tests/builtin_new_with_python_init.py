# CPython-suite gap: no test builds such a class often enough to compile the call, then changes `__init__`, raises or returns a value from it.
# parity-tests reason: `__new__` and `__init__` of one class call are traced as separate bodies, so a deopt between them must keep the instance.
"""A class with a builtin `__new__` and a Python `__init__`, built in a hot loop."""

N = 3000


def make(base):
    class C(base):
        def __init__(self, a, b=7):
            self.a = a
            self.b = b

    return C


def new_args(base):
    # The builtin `__new__` sees the same arguments as `__init__`.
    if base in (tuple, list, set, frozenset, bytearray):
        return lambda i: (i, i + 1)
    if base is str:
        return lambda i: "s%d" % i
    if base is float:
        return lambda i: i + 0.5
    if base is dict:
        return lambda i: {i: i}
    return lambda i: i


def attributes():
    for base in (
        list, tuple, set, frozenset, dict, int, float, str, bytearray,
        Exception, ValueError, KeyError, StopIteration, OSError, ImportError,
        AttributeError, SystemExit, MemoryError,
    ):
        C = make(base)
        arg = new_args(base)
        kept = []
        for i in range(N):
            x = C(arg(i))
            assert type(x) is C, (base, i)
            assert x.a == arg(i) and x.b == 7, (base, i, x.a, x.b)
            if i % 500 == 0:
                kept.append((i, x))
        for i, x in kept:
            assert x.a == arg(i), (base, i)
            if issubclass(base, BaseException):
                # `OSError.__new__` leaves `args` to an overridden `__init__`.
                want = () if base is OSError else (i,)
                assert x.args == want, (base, i, x.args)
            elif base in (tuple, frozenset, int, float, str):
                assert x == base(arg(i)), (base, i, x)
            else:
                # The builtin `__init__` that fills these did not run.
                assert len(x) == 0, (base, i, x)


def init_raises():
    class E(ValueError):
        def __init__(self, i):
            self.i = i
            if i % 7 == 0:
                raise KeyError(i)

    built = failed = 0
    for i in range(N):
        try:
            e = E(i)
        except KeyError as err:
            assert err.args == (i,)
            failed += 1
        else:
            assert e.i == i
            built += 1
    assert (built, failed) == (N - (N + 6) // 7, (N + 6) // 7), (built, failed)


def init_returns_a_value():
    class L(list):
        def __init__(self, i):
            if i >= 2000:
                return 5

    ok = refused = 0
    for i in range(N):
        try:
            L(i)
            ok += 1
        except TypeError as err:
            assert "__init__() should return None" in str(err), err
            refused += 1
    assert (ok, refused) == (2000, N - 2000), (ok, refused)


def init_changes_in_the_loop():
    class T(tuple):
        def __init__(self, a):
            self.tag = "first"

    def second(self, a):
        self.tag = "second"

    tags = []
    for i in range(N):
        if i == 2000:
            T.__init__ = second
        if i == 2500:
            del T.__init__
        tags.append(getattr(T((i,)), "tag", None))
    assert tags == ["first"] * 2000 + ["second"] * 500 + [None] * 500


def base_changes_in_the_loop():
    class A(list):
        def __init__(self, a):
            self.who = "A"

    class B(list):
        def __init__(self, a):
            self.who = "B"

    class C(A):
        pass

    who = []
    for i in range(N):
        if i == 2000:
            C.__bases__ = (B,)
        who.append(C(()).who)
    assert who == ["A"] * 2000 + ["B"] * 1000


def super_init():
    class L(list):
        def __init__(self, items, name):
            super().__init__(items)
            self.name = name

    class E(OSError):
        def __init__(self, code, text):
            super().__init__(code, text)
            self.twice = code * 2

    total = 0
    for i in range(N):
        x = L((i, 1), "n")
        assert x == [i, 1] and x.name == "n", (i, x)
        e = E(i, "m")
        assert (e.errno, e.strerror, e.twice, e.args) == (i, "m", i * 2, (i, "m"))
        total += e.errno
    assert total == N * (N - 1) // 2


def branch_in_init():
    class E(Exception):
        def __init__(self, i):
            if i % 3 == 0:
                self.kind = "three"
            elif i % 5 == 0:
                self.kind = "five"
            else:
                self.kind = i

    for i in range(N):
        want = "three" if i % 3 == 0 else "five" if i % 5 == 0 else i
        assert E(i).kind == want, i


def raised_and_caught():
    class E(ValueError):
        def __init__(self, i):
            self.i = i

    total = 0
    for i in range(N):
        try:
            raise E(i)
        except ValueError as err:
            assert err.__context__ is None and err.args == (i,)
            total += err.i
    assert total == N * (N - 1) // 2

    # A context the constructor stored itself stays when nothing replaces it.
    class F(ValueError):
        def __init__(self, ctx):
            self.__context__ = ctx

    ctx = KeyError("k")
    for i in range(N):
        try:
            raise F(ctx)
        except ValueError as err:
            assert err.__context__ is ctx


def escapes_from_init():
    seen = []

    class E(Exception):
        def __init__(self, i):
            seen.append(self)
            self.i = i

    for i in range(N):
        e = E(i)
        assert seen[-1] is e and seen[i].i == i
    assert len(set(map(id, seen))) == N


def signature_shapes():
    class V(list):
        def __init__(self, *args):
            self.n = args

    class K(int):
        def __new__(cls, v, extra=None):
            return int.__new__(cls, v)

        def __init__(self, v, extra=None):
            self.extra = extra

    for i in range(N):
        assert V(()).n == ((),)
        k = K(i, i + 1)
        assert k == i and k.extra == i + 1

    class W(tuple):
        def __init__(self, a, b):
            pass

    for i in range(N):
        try:
            W((i,))
        except TypeError as err:
            assert "missing 1 required positional argument: 'b'" in str(err), err
        else:
            raise AssertionError(i)


for case in (
    attributes,
    init_raises,
    init_returns_a_value,
    init_changes_in_the_loop,
    base_changes_in_the_loop,
    super_init,
    branch_in_init,
    raised_and_caught,
    escapes_from_init,
    signature_shapes,
):
    case()
print("OK")
