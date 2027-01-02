# CPython-suite gap: no suite test reads these attribute shapes often enough to
# compile them, and each one leaves the traced body on a rare iteration.
# parity-tests reason: this is a JIT attribute-protocol regression.

try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

import sys
from collections import namedtuple

N = 6000


class Missing:
    pass


class Data:
    def __get__(self, obj, owner=None):
        return obj.inner.x

    def __set__(self, obj, value):
        obj.inner.x = value


class NonData:
    def __get__(self, obj, owner=None):
        return obj.inner.x


class Base:
    data = Data()
    nondata = NonData()

    def __init__(self, v=0, *, w=5):
        self.v = v
        self.w = w
        self.inner = Missing()

    @property
    def branch(self):
        if self.v % 3 == 0:
            raise AttributeError("branch")
        return self.v

    @branch.setter
    def branch(self, value):
        if value % 3 == 0:
            raise ValueError(value)
        self.v = value

    @property
    def nested(self):
        return self.inner.x

    @staticmethod
    def static(a, b=2):
        return a * b


class Hooked(Base):
    def __getattr__(self, name):
        return "hook:" + name


def read(obj, kind):
    if kind == 0:
        return obj.branch
    if kind == 1:
        return obj.nested
    if kind == 2:
        return obj.data
    if kind == 3:
        return obj.nondata
    return getattr(obj, "nested")


NAMES = ("branch", "nested", "data", "nondata", "nested")


# An AttributeError out of the getter reaches `__getattr__`, and only then.
def getters(cls, kind):
    obj = cls()
    for i in range(N):
        obj.v = i
        if i % 3:
            obj.inner.x = i
            want = i
        else:
            obj.inner = Missing()
            want = "hook:" + NAMES[kind] if cls is Hooked else None
        try:
            got = read(obj, kind)
        except AttributeError:
            got = None
        assert got == want, (cls, kind, i, got, want)


for cls in (Base, Hooked):
    for kind in range(len(NAMES)):
        getters(cls, kind)


# A module looks for `__getattr__` in its own dict.
class Module(type(sys)):
    data = Data()
    nondata = NonData()
    nested = Base.nested


def setters():
    obj = Base()
    failed = []
    for i in range(N):
        try:
            obj.branch = i
        except ValueError as e:
            failed.append(e.args[0])
        else:
            assert obj.v == i
    assert failed == list(range(0, N, 3))


setters()


def modules():
    mod = Module("mod")
    mod.__getattr__ = "hook:".__add__
    for name in ("data", "nondata", "nested"):
        read = eval("lambda obj: (obj.%s, getattr(obj, %r))" % (name, name))
        for i in range(N):
            mod.inner = Missing()
            want = "hook:" + name
            if i % 3:
                mod.inner.x = want = i
            assert read(mod) == (want, want), (name, i)

    # Hits train the loop; the miss leaves it inside the module's fallback.
    plain = Module("plain")
    plain.a = 1
    names = ["a"] * 9 + ["zz"]
    for i in range(N // 10):
        assert [hasattr(plain, name) for name in names] == [True] * 9 + [False], i
        assert [getattr(plain, name, 2) for name in names] == [1] * 9 + [2], i


modules()


# `getattr` with a default, `hasattr` and `setattr` through a name that is
# sometimes absent.
def by_name(cls):
    obj = cls()
    hooked = cls is Hooked
    for i in range(N):
        if i % 3:
            setattr(obj, "extra", i)
        else:
            obj.__dict__.pop("extra", None)
        marker = [i]
        got = getattr(obj, "extra", marker)
        want = i if i % 3 else ("hook:extra" if hooked else marker)
        assert got is want or got == want, (cls, i, got)
        assert hasattr(obj, "extra") == (hooked or i % 3 != 0), (cls, i)
        assert hasattr(obj, "nested") == hooked


by_name(Base)
by_name(Hooked)


# The omitted parameters of `__init__` come from the live function.
def construct():
    total = 0
    for i in range(N):
        if i == N // 2:
            Base.__init__.__defaults__ = (7,)
        elif i == 3 * N // 4:
            Base.__init__.__kwdefaults__ = {"w": 11}
        obj = Base()
        total += obj.v * 100 + obj.w
    return total


assert construct() == N * 5 + N // 2 * 700 + N // 4 * 6
assert sum(Base().static(i) for i in range(N)) == N * (N - 1)


class Key:
    def __init__(self, n):
        self.n = n

    def __hash__(self):
        return -1 if self.n % 5 == 0 else self.n


def hashes():
    key = Key(0)
    for i in range(N):
        key.n = i
        assert hash(key) == (-2 if i % 5 == 0 else i)


hashes()


class Point(namedtuple("Point", "x y")):
    __slots__ = ()

    @property
    def total(self):
        return self.x + self.y


class Meta(type):
    def __instancecheck__(cls, obj):
        return obj == 4


class Four(metaclass=Meta):
    pass


def classes():
    values = (Point(1, 2), 4, "s", 2.5)
    seen = [0, 0, 0, 0]
    for i in range(N):
        value = values[i % 4]
        if isinstance(value, (Point, Four, str)):
            seen[i % 4] += 1
        if i % 4 == 0:
            assert value.x == 1 and value.total == 3
            assert getattr(value, "z", None) is None
    assert seen == [N // 4, N // 4, N // 4, 0], seen


classes()


# `from m import name` turns the getter's AttributeError into the
# `sys.modules` lookup, then ImportError.
def imports():
    def fget(self):
        if self.v % 3 == 0:
            raise AttributeError("name")
        return self.v

    class Call:
        def __call__(self, obj):
            return fget(obj)

    class Package:
        __name__ = "fake"
        name = property(fget)
        call = property(Call())

    fake = sys.modules["fake"] = Package()
    sys.modules["fake.name"] = "submodule"
    failed = 0
    for i in range(N):
        fake.v = i
        from fake import name

        assert name == (i if i % 3 else "submodule"), (i, name)
        try:
            from fake import call
        except ImportError:
            failed += 1
        else:
            assert call == i
    assert failed == N // 3


imports()


# A slot of a builtin subclass: read, unset read, delete, delete of an unset
# slot. `P.__doc__` lives in the property itself, not in slot storage.
def slots():
    class L(list):
        __slots__ = ("a",)

    class P(property):
        __slots__ = ("__doc__",)

    for cls, name in ((L, "a"), (P, "__doc__")):
        obj = cls()
        missed = 0
        for i in range(N):
            setattr(obj, name, i)
            assert getattr(obj, name) == i
            delattr(obj, name)
            for access in (getattr, delattr):
                try:
                    access(obj, name)
                except AttributeError:
                    missed += 1
        assert missed == 2 * N, (name, missed)


slots()
for args in ((3, 4), ("s", int)):
    for name in ("__instancecheck__", "__subclasscheck__"):
        try:
            getattr(type, name)(*args)
        except TypeError as e:
            assert "'type' object" in str(e), e
        else:
            raise AssertionError(name)


class OnlySet:
    def __set__(self, obj, value):
        pass


class M(type):
    @property
    def p(cls):
        return cls.__name__

    @property
    def q(cls):
        raise AttributeError("q")

    def __getattr__(cls, name):
        return "hook " + name

    @property
    def __annotations__(cls):
        return "meta"

    d = OnlySet()


class C(metaclass=M):
    d = "own"


def meta():
    p = q = annotations = d = name = None
    for _ in range(N):
        p = C.p
        q = C.q
        annotations = C.__annotations__
        d = C.d
        name = C.__name__
    print(p, q, annotations, d, name)


meta()


# A metaclass data descriptor wins even over an explicit class entry.
# The default type getset still owns a separate lazy cache for each class.
class Annotated(metaclass=M):
    __annotations__ = {"x": int}


class Plain:
    __annotations__ = {"x": int}


class Child(Plain):
    pass


assert Annotated.__annotations__ == "meta"
assert getattr(Annotated, "__annotations__") == "meta"
assert type.__getattribute__(Annotated, "__annotations__") == "meta"
assert Plain.__annotations__ == {"x": int}
assert Child.__annotations__ == {}
assert Child.__annotations__ is Child.__annotations__
print("OK")
