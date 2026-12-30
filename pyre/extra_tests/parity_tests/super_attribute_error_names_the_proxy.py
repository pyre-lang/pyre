# CPython-suite gap: test_exceptions checks AttributeError.name and .obj for plain objects, not for a read through super().
# pyre-check: pypy-diverges[AssertionError]: `W_Super.getattribute` has its own `space.get`, so pypy3 leaves name and obj None.
# parity-tests reason: `PyObject_GetAttr` fills name and obj of an AttributeError raised below a super() read, once.


class Base:
    @property
    def plain(self):
        raise AttributeError("inner")

    @property
    def named(self):
        raise AttributeError("inner", name="n0", obj=1)


class Derived(Base):
    @property
    def plain(self):
        return super().plain

    def implicit(self):
        return super().plain

    def explicit(self):
        return super(Derived, self).plain

    def through(self, proxy):
        return proxy.plain

    def builtin(self, proxy):
        return getattr(proxy, "plain")

    def already_named(self):
        return super().named


def raised(call, loops):
    seen = set()
    for _ in range(loops):
        try:
            call()
        except AttributeError as e:
            seen.add((e.name, type(e.obj).__name__, str(e)))
    return seen


d = Derived()
proxy = super(Derived, d)
for loops in (1, 5000):
    for label, call in (
        ("implicit", d.implicit),
        ("explicit", d.explicit),
        ("through", lambda: d.through(proxy)),
        ("builtin", lambda: d.builtin(proxy)),
        ("nested property", lambda: d.plain),
    ):
        got = raised(call, loops)
        assert got == {("plain", "super", "inner")}, (label, loops, got)
    got = raised(d.already_named, loops)
    assert got == {("n0", "int", "inner")}, (loops, got)

try:
    proxy.plain
except AttributeError as e:
    assert e.obj is proxy

print("OK")
