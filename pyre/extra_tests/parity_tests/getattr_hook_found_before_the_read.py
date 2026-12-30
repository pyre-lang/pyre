# CPython-suite gap: no test changes __getattr__ while the read it belongs to is running.
# pyre-check: pypy-diverges[AssertionError]: `_handle_getattribute` looks `__getattr__` up after the read raised, so
# pypy3 calls the hook the read installed; `slot_tp_getattr_hook` takes the hook before it calls `__getattribute__`.
# parity-tests reason: the hook is the one the type had before the read, in the interpreter and in a compiled loop.

import types

LOOPS = 3000


def old(self, name):
    return "old"


def new(self, name):
    return "new"


def install(cls, other, obj):
    cls.__getattr__ = new


def delete(cls, other, obj):
    del cls.__getattr__


def retype(cls, other, obj):
    obj.__class__ = other


class Data:
    def __init__(self, fire):
        self.fire = fire

    def __get__(self, obj, owner=None):
        self.fire(obj)
        raise AttributeError("inner")

    def __set__(self, obj, value):
        pass


class NonData:
    def __init__(self, fire):
        self.fire = fire

    def __get__(self, obj, owner=None):
        self.fire(obj)
        raise AttributeError("inner")


def read(obj, name):
    try:
        return getattr(obj, name)
    except AttributeError as e:
        return "raised " + str(e)


def changed_by_the_read(change, kind, base, make, has_hook=True):
    """The answer of a read that applies `change` to the receiver's type."""
    box = []

    def fire(obj):
        change(box[0], box[1], receiver)

    def raising(obj, *args):
        fire(obj)
        raise AttributeError("inner")

    name = "\udc80" if kind.startswith("surrogate") else "x"
    if kind.endswith("getattribute"):
        ns = {"__getattribute__": raising}
    elif kind.endswith("property"):
        ns = {name: property(raising)}
    elif kind.endswith("nondata"):
        ns = {name: NonData(fire)}
    else:
        ns = {name: Data(fire)}
    hooks = {"__getattr__": old} if has_hook else {}
    box.append(type(base)("C", (base,), dict(ns, **hooks)))
    box.append(type(base)("D", (base,), dict(ns, __getattr__=new)))
    receiver = make(box[0])
    return read(receiver, name)


RECEIVERS = [
    (object, lambda cls: cls(),
     ("property", "data", "nondata", "getattribute",
      "surrogate property", "surrogate data", "surrogate getattribute")),
    (type, lambda cls: cls("K", (), {}), ("property", "data", "nondata", "getattribute")),
    (types.ModuleType, lambda cls: cls("m"), ("property", "getattribute")),
]

for base, make, kinds in RECEIVERS:
    for kind in kinds:
        where = (base.__name__, kind)
        got = changed_by_the_read(install, kind, base, make, has_hook=False)
        # A module phrases its own miss when a property raised.
        assert got.startswith("raised "), (where, "installed", got)
        got = changed_by_the_read(install, kind, base, make)
        assert got == "old", (where, "replaced", got)
        got = changed_by_the_read(delete, kind, base, make)
        assert got == "old", (where, "deleted", got)
        if base is not types.ModuleType:
            got = changed_by_the_read(retype, kind, base, make)
            assert got == "old", (where, "retyped", got)


# The hook is bound to the type the receiver has when it is called.
class Bound:
    def __get__(self, obj, owner=None):
        return lambda name: (name, owner.__name__)


class After:
    pass


class Before:
    __getattr__ = Bound()

    @property
    def x(self):
        self.__class__ = After
        raise AttributeError("inner")


for _ in range(LOOPS):
    got = read(Before(), "x")
    assert got == ("x", "After"), got


# In a compiled loop: the read changes the hook once, late.
class Late:
    step = 0

    @property
    def x(self):
        if Late.step == LOOPS:
            Late.__getattr__ = new
            raise AttributeError("inner")
        return "value"


def late(obj):
    seen = []
    for step in range(2 * LOOPS):
        Late.step = step
        got = read(obj, "x")
        if got != "value":
            seen.append((step, got))
    return seen


got = late(Late())
assert got == [(LOOPS, "raised inner")], got


# A replaced hook answers the next read, for a loop compiled with the old one.
class Attrs:
    data = Data(lambda obj: None)
    nondata = NonData(lambda obj: None)

    @property
    def prop(self):
        raise AttributeError("inner")


class Meta(type):
    data = Data(lambda obj: None)
    nondata = NonData(lambda obj: None)

    @property
    def prop(cls):
        raise AttributeError("inner")


class OfMeta(metaclass=Meta):
    pass


def answers(obj, name):
    seen = set()
    for _ in range(LOOPS):
        try:
            seen.add(getattr(obj, name))
        except Exception as e:
            seen.add((type(e).__name__, str(e)))
    return seen


def hook(tag):
    return lambda self, name: (tag, name)


not_callable = ("TypeError", "'NoneType' object is not callable")
for owner, obj in ((Attrs, Attrs()), (Meta, OfMeta)):
    for name in ("prop", "data", "nondata", "missing"):
        for value, want in (
            (hook(0), (0, name)),
            (hook(1), (1, name)),
            (None, not_callable),
            (hook(2), (2, name)),
        ):
            owner.__getattr__ = value
            got = answers(obj, name)
            assert got == {want}, (owner.__name__, name, want, got)
        del owner.__getattr__
        got = answers(obj, name)
        assert len(got) == 1 and next(iter(got))[0] == "AttributeError", (name, got)

print("OK")
