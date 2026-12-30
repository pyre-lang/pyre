# CPython-suite gap: attribute tests do not pin name and obj of an AttributeError an accessor raises in a compiled loop.
# parity-tests reason: pins e.name and e.obj of an accessor's AttributeError after a mixed warmup.
# pyre-check: pypy-diverges[AssertionError]: an accessor's AttributeError gets no name and obj
"""AttributeError from an inlined accessor keeps the looked-up name and the receiver."""

try:
    import pypyjit

    pypyjit.set_param("threshold=13,function_threshold=17,trace_eagerness=2")
except ImportError:
    pass

N = 6000


class Data:
    def __get__(self, obj, owner):
        if obj is None:
            return self
        if obj.n % 3 == 0:
            raise AttributeError("inner")
        return "v"

    def __set__(self, obj, value):
        raise AttributeError("set")


class NonData:
    def __get__(self, obj, owner):
        n = obj.n if obj is not None else owner.ns[0]
        if n % 3 == 0:
            raise AttributeError("inner")
        return "v"


class LoopData:
    def __get__(self, obj, owner):
        if obj is None:
            return self
        acc = 0
        for k in range(2):
            acc += k
        if obj.n % 3 == 0:
            raise AttributeError("inner")
        return "v"

    def __set__(self, obj, value):
        raise AttributeError("set")


class Named:
    def __get__(self, obj, owner):
        if obj is None:
            return self
        if obj.n % 3 == 0:
            raise AttributeError("inner", name="own", obj=None)
        return "v"

    def __set__(self, obj, value):
        raise AttributeError("set")


class ValueErr:
    def __get__(self, obj, owner):
        if obj is None:
            return self
        if obj.n % 3 == 0:
            exc = ValueError("inner")
            obj.saved = exc
            raise exc
        return "v"

    def __set__(self, obj, value):
        raise AttributeError("set")


class Meta(type):
    @property
    def mp(cls):
        if cls.ns[0] % 3 == 0:
            raise AttributeError("inner")
        return "v"


class C(metaclass=Meta):
    ns = [0]
    d = Data()
    nd = NonData()
    loop_d = LoopData()
    named = Named()
    ve = ValueErr()

    def __init__(self):
        self.n = 0
        self.saved = None

    @property
    def p(self):
        if self.n % 3 == 0:
            raise AttributeError("inner")
        return "v"


class G:
    def __init__(self):
        self.n = 0

    def __getattr__(self, name):
        if self.n % 3 == 0:
            raise AttributeError("inner")
        return "v"


class StraightGet:
    def __get__(self, obj, owner):
        if obj is None:
            return self
        return obj._q


class GD:
    def __init__(self):
        self.n = 0

    def _q(self, name):
        if self.n % 3 == 0:
            raise AttributeError("inner")
        return "v"

    __getattr__ = StraightGet()


class BranchGet:
    def __get__(self, obj, owner):
        if obj is None:
            return self
        if obj.n % 3 == 0:
            raise AttributeError("inner")
        return obj._q


class GB:
    def __init__(self):
        self.n = 0

    def _q(self, name):
        if self.n % 5 == 0:
            raise AttributeError("inner")
        return "v"

    __getattr__ = BranchGet()


def expect_inner(exc, receiver, name):
    assert exc.name == name, (exc.name, name)
    assert exc.obj is receiver
    assert str(exc) == "inner"


def data_loop():
    h = C()
    for i in range(1, N):
        h.n = i
        try:
            v = h.d
        except AttributeError as e:
            expect_inner(e, h, "d")
        else:
            assert v == "v"


def nondatadescr_loop():
    h = C()
    for i in range(1, N):
        h.n = i
        try:
            v = h.nd
        except AttributeError as e:
            expect_inner(e, h, "nd")
        else:
            assert v == "v"


def class_nondatadescr_loop():
    for i in range(1, N):
        C.ns[0] = i
        try:
            v = C.nd
        except AttributeError as e:
            expect_inner(e, C, "nd")
        else:
            assert v == "v"


def metaclass_property_loop():
    for i in range(1, N):
        C.ns[0] = i
        try:
            v = C.mp
        except AttributeError as e:
            expect_inner(e, C, "mp")
        else:
            assert v == "v"


def builtin_getattr_loop():
    h = C()
    for i in range(1, N):
        h.n = i
        try:
            v = getattr(h, "d")
        except AttributeError as e:
            expect_inner(e, h, "d")
        else:
            assert v == "v"


def getattr_hook_loop():
    h = G()
    for i in range(1, N):
        h.n = i
        try:
            v = h.q
        except AttributeError as e:
            expect_inner(e, h, "q")
        else:
            assert v == "v"


def getattr_through_get_loop():
    h = GD()
    for i in range(1, N):
        h.n = i
        try:
            v = h.q
        except AttributeError as e:
            expect_inner(e, h, "q")
        else:
            assert v == "v"


def getattr_through_branching_get_loop():
    h = GB()
    for i in range(1, N):
        h.n = i
        try:
            v = h.q
        except AttributeError as e:
            expect_inner(e, h, "q")
        else:
            assert v == "v"


def looping_data_loop():
    h = C()
    for i in range(1, N):
        h.n = i
        try:
            v = h.loop_d
        except AttributeError as e:
            expect_inner(e, h, "loop_d")
        else:
            assert v == "v"


def named_stays_loop():
    h = C()
    for i in range(1, N):
        h.n = i
        try:
            v = h.named
        except AttributeError as e:
            assert e.name == "own"
            assert str(e) == "inner"
        else:
            assert v == "v"


def value_error_loop():
    h = C()
    for i in range(1, N):
        h.n = i
        try:
            v = h.ve
        except ValueError as e:
            assert e is h.saved
        else:
            assert v == "v"


def exact_property_loop():
    h = C()
    for i in range(1, N):
        h.n = i
        try:
            v = h.p
        except AttributeError as e:
            assert type(e) is AttributeError
            assert str(e) == "inner"
        else:
            assert v == "v"


data_loop()
nondatadescr_loop()
class_nondatadescr_loop()
metaclass_property_loop()
builtin_getattr_loop()
getattr_hook_loop()
getattr_through_get_loop()
getattr_through_branching_get_loop()
looping_data_loop()
named_stays_loop()
value_error_loop()
exact_property_loop()
print("OK")
