# CPython-suite gap: no test changes a Pickler from a reducer or a persistent_id hook of its own dump
# parity-tests reason: save reads dispatch_table, memo, fast and bin of the pickler, not copies made when dump starts
# pyre-check: pypy-diverges[AssertionError]: PyPy has no Pickler.bin
import io
import pickle
import struct
import warnings


class Item:
    pass


def table(value):
    return {Item: lambda item: (int, (value,))}


assert hasattr(pickle.Pickler(io.BytesIO()), "bin")


def run(obj, fn):
    out = io.BytesIO()
    p = pickle.Pickler(out, 2)
    p.dispatch_table = {Item: lambda item: fn(p, item)}
    p.dump(obj)
    return out.getvalue()


def raises(exc, op, msg=None):
    try:
        op()
    except exc as e:
        assert msg is None or str(e) == msg, str(e)
        return True
    return False


L = []
assert run([Item(), Item()], lambda p, i: setattr(p, "dispatch_table", table(2)) or (int, (1,))) == b"\x80\x02]q\x00(c__builtin__\nlong\nq\x01K\x01\x85q\x02Rq\x03h\x01K\x02\x85q\x04Rq\x05e."
assert run([Item(), Item()], lambda p, i: delattr(p, "dispatch_table") or (int, (1,))) == b"\x80\x02]q\x00(c__builtin__\nlong\nq\x01K\x01\x85q\x02Rq\x03c__main__\nItem\nq\x04)\x81q\x05e."
Hook = type("Hook", (pickle.Pickler,), {"persistent_id": property(lambda self: (setattr(self, "dispatch_table", table(3)), lambda obj: None)[1])})
out = io.BytesIO()
Hook(out, 2).dump(Item())
assert out.getvalue() == b"\x80\x02c__builtin__\nlong\nq\x00K\x03\x85q\x01Rq\x02."
cleared = b"\x80\x02]q\x00(]q\x01c__builtin__\nlong\nq\x00K\t\x85q\x01Rq\x02]q\x03e."
assert run([L, Item(), L], lambda p, i: p.clear_memo() or (int, (9,))) == cleared
assert run([L, Item(), L], lambda p, i: setattr(p, "memo", {}) or (int, (9,))) == cleared
assert run([L, Item(), L, L], lambda p, i: setattr(p, "fast", 1) or (int, (9,))) == b"\x80\x02]q\x00(]q\x01c__builtin__\nlong\nK\t\x85Rh\x01h\x01e."
assert run([Item(), 1, 1 << 40, (), [1, 2], {1: 2, 3: 4}], lambda p, i: setattr(p, "bin", 0) or (int, (9,))) == b"\x80\x02]q\x00(c__builtin__\nlong\np1\nI9\n\x85p2\nRp3\nI1\n\x8a\x06\x00\x00\x00\x00\x00\x01)(lp4\n(I1\nI2\ne(dp5\n(I1\nI2\nI3\nI4\nue."
p = pickle.Pickler.__new__(pickle.Pickler)
out = io.BytesIO()
assert raises(ValueError, lambda: pickle.Pickler.__init__(p, out, 4, buffer_callback=len))
p.dump(1)
assert out.getvalue() == b"\x80\x04K\x01."
p.persistent_id = lambda obj: "id" if obj == 1 else None
out = io.BytesIO()
pickle.Pickler.__init__(p, out, 2)
p.dump(1)
assert out.getvalue() == b"\x80\x02K\x01."


class Bad:
    def __bool__(self):
        raise NameError("n")


out = io.BytesIO()
p = pickle.Pickler(out, 2)
p.persistent_id = lambda obj: "id" if obj == 1 else None
assert raises(NameError, lambda: pickle.Pickler.__init__(p, io.BytesIO(), 2, fix_imports=Bad()))
p.dump(1)
assert out.getvalue() == b"\x80\x02X\x02\x00\x00\x00idq\x00Q."
p = pickle.Pickler.__new__(pickle.Pickler)
x = "k"
p.memo = {id(x): (0, x)}
pickle.Pickler.__init__(p, io.BytesIO(), 2)
assert len(p.memo.copy()) == 1
assert raises(TypeError, lambda: pickle.Pickler.__init__(p, object()))
pickle.Pickler.__init__(p, io.BytesIO(), 2)
assert len(p.memo.copy()) == 0
P = type("P", (pickle.Pickler,), {"__init__": lambda self, *a: None})
U = type("U", (pickle.Unpickler,), {"__init__": lambda self, *a: None})
assert raises(pickle.PicklingError, lambda: P(io.BytesIO()).dump(1), "Pickler.__init__() was not called by P.__init__()")
assert raises(pickle.UnpicklingError, lambda: U(io.BytesIO()).load(), "Unpickler.__init__() was not called by U.__init__()")


class F:
    write = None


assert raises(TypeError, lambda: pickle.dump(1, F()), "'NoneType' object is not callable")
assert raises(TypeError, lambda: pickle.Pickler(F()).dump(1), "'NoneType' object is not callable")
p = pickle.Pickler(io.BytesIO()); o = [1]; p.dump(o)
assert p.memo.copy() == {id(o): (0, o)}
p.memo = {1: (-1, o)}
assert p.memo.copy() == {id(o): (-1, o)}
p.memo = {1: (0, o), 2: (300, o)}
assert p.memo.copy() == {id(o): (300, o)}
out = io.BytesIO(); p = pickle.Pickler(out, 2); p.memo = {1: (0, o), 2: (300, o)}; p.dump([o, []])
assert out.getvalue() == b"\x80\x02]q\x01(j,\x01\x00\x00]q\x02e."
p = pickle.Pickler(io.BytesIO(), 2); p.memo = {1: (2**32, o)}
assert raises(pickle.PicklingError, lambda: p.dump(o), "memo id too large for LONG_BINGET")
out = io.BytesIO(); p = pickle.Pickler(out, 0); p.memo = {1: (2**32, o)}; p.dump(o)
assert out.getvalue() == b"g4294967296\n."


class Idx:
    def __int__(self):
        return 5

    def __index__(self):
        return 0


for attr in ("bin", "fast"):
    p = pickle.Pickler(io.BytesIO(), 2)
    setattr(p, attr, Idx())
    assert getattr(p, attr) == 0
    for v, want in ((1 << 32, 0), ((1 << 32) | 1, 1)):
        if struct.calcsize("l") == 8:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                setattr(p, attr, v)
            assert getattr(p, attr) == want
            assert len(w) == 1 and w[0].category is RuntimeWarning and str(w[0].message) == "Truncation of value to int"
        else:
            assert raises(OverflowError, lambda: setattr(p, attr, v), "Python int too large to convert to C long")
    assert raises(TypeError, lambda: setattr(p, attr, 1.5), "'float' object cannot be interpreted as an integer")
    assert raises(OverflowError, lambda: setattr(p, attr, 2 ** 70), "Python int too large to convert to C long")
print("OK")
