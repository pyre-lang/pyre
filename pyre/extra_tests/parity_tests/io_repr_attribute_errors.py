# CPython-suite gap: test_io checks a name that is absent, set, or raises ValueError; not other errors, a wrapper's own `name`, or a getter that calls repr
# parity-tests reason: buffered name lookup is outside the recursion guard; TextIOWrapper reads name on itself and hides only ValueError
# pyre-check: pypy-diverges[AssertionError]: PyPy hides every Exception raised by the name and mode getters, 3.15 only ValueError from name
import io

class OwnValueError(ValueError):
    pass

BASES = (io.BufferedReader, io.BufferedWriter, io.BufferedRandom, io.TextIOWrapper)
HIDE = (AttributeError, ValueError, UnicodeDecodeError("utf-8", b"", 0, 1, "r"), OwnValueError)

def make(base, **ns):
    cls = type(base.__name__ + "S", (base,), ns)
    if base is io.TextIOWrapper:
        return cls(io.BytesIO(b"x"), encoding="utf-8")
    return cls(io.BytesIO(b"x"))

def boom(exc):
    def get(self):
        raise exc() if isinstance(exc, type) else exc
    return property(get)

class Cycle:
    def __init__(self, stream):
        self.stream = stream
    def __repr__(self):
        return repr(self.stream)

def expect(obj, exc):
    try:
        repr(obj)
    except exc as err:
        return err
    raise AssertionError(exc)

for base in BASES:
    assert "name='own'" in repr(make(base, name=property(lambda self: "own")))
    for exc in HIDE:
        assert "name=" not in repr(make(base, name=boom(exc)))
    for exc in (NameError, RuntimeError, KeyboardInterrupt):
        obj = make(base, name=boom(exc))
        expect(obj, exc)
        type(obj).name = "after"
        assert "name='after'" in repr(obj)
    n = [0]
    def deep(self, n=n):
        n[0] += 1
        if n[0] <= 2:
            repr(self)
        return "deep"
    obj = make(base, name=property(deep))
    if base is io.TextIOWrapper:
        err = expect(obj, RuntimeError)
        assert str(err) == "reentrant call inside %s.__repr__" % type(obj).__name__
    else:
        assert "deep" in repr(obj)
    err = expect(make(base, name=property(lambda self: Cycle(self))), RuntimeError)
    assert str(err) == "reentrant call inside %s.__repr__" % (base.__name__ + "S")

assert "mode='own'" in repr(make(io.TextIOWrapper, mode=property(lambda self: "own")))
assert "mode=" not in repr(make(io.TextIOWrapper, mode=boom(AttributeError)))
for exc in (ValueError, NameError, RuntimeError, KeyboardInterrupt):
    expect(make(io.TextIOWrapper, mode=boom(exc)), exc)
t = io.TextIOWrapper(io.BytesIO(b"x"), encoding="utf-8")
t.detach()
assert "name=" not in repr(t)
class B(io.BytesIO):
    @property
    def name(self):
        raise ZeroDivisionError
expect(io.TextIOWrapper(B(), encoding="utf-8"), ZeroDivisionError)
print("OK")
