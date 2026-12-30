# CPython-suite gap: no test checks which methods of the file an Unpickler calls, or a read() that returns no bytes
# parity-tests reason: load uses peek, readinto and readline of the file, and rejects a result that is not a buffer
# pyre-check: pypy-diverges[AssertionError]: PyPy calls read and readline only
import io
import pickle


class File:
    def __init__(self, data, hooks=("read", "readline", "peek"), **over):
        self.buf = io.BufferedReader(io.BytesIO(data))
        self.log, self.over, self.hooks = [], over, hooks

    def __getattr__(self, name):
        if name not in self.hooks:
            raise AttributeError(name)

        def meth(*a):
            self.log.append(("readinto", type(a[0]).__name__, len(a[0])) if name == "readinto" else ((name, *a) if a else name))
            if name + "_exc" in self.over:
                raise self.over[name + "_exc"]
            return self.over[name] if name in self.over else getattr(self.buf, name)(*a)

        return meth


def load(f):
    return pickle.Unpickler(f).load()


def raises(exc, op, msg=None):
    try:
        op()
    except exc as e:
        assert msg is None or str(e) == msg, str(e)
        return True
    return False


def no_peek(data, **over):
    return File(data, hooks=("read", "readline"), **over)


def into(data, **over):
    return File(data, hooks=("read", "readline", "readinto"), **over)


for p in (0, 2, 5):
    one = pickle.dumps([1, "a"], p)
    f = File(one * 2)
    u = pickle.Unpickler(f)
    v1, v2 = u.load(), u.load()
    n = len(one)
    assert f.log == [("peek", 131072), ("read", n), ("read", n)]
    assert v1 == [1, "a"] == v2 and f.buf.tell() == 2 * n

one = pickle.dumps([1, "a"], 2)
f = File(one, peek_exc=NotImplementedError())
assert load(f) == [1, "a"] and f.log[0] == ("peek", 131072) and f.log.count(("peek", 131072)) == 1
assert raises(NameError, lambda: load(File(one, peek_exc=NameError("n"))))
assert load(File(one, peek=b"")) == [1, "a"]
assert raises(TypeError, lambda: load(File(one, peek=None)), "a bytes-like object is required, not 'NoneType'")
f = no_peek(pickle.dumps([1, "a"], 0))
assert load(f) == [1, "a"] and "readline" in f.log
assert raises(pickle.UnpicklingError, lambda: load(no_peek(pickle.dumps([1, "a"], 0), readline=b"")), "pickle data was truncated")
data = pickle.dumps(b"x" * 200000, 3)
f = into(data)
assert load(f) == b"x" * 200000 and ("readinto", "memoryview", 200000) in f.log
assert raises(ValueError, lambda: load(into(data, readinto=-1)), "readinto() returned negative size")
assert raises(pickle.UnpicklingError, lambda: load(into(data, readinto=0)), "pickle data was truncated")
assert raises(TypeError, lambda: load(into(data, readinto=None)))
for val in ("N", None, 5):
    assert raises(TypeError, lambda v=val: load(no_peek(b"", read=v)), "a bytes-like object is required, not '%s'" % type(val).__name__)
assert raises(EOFError, lambda: load(no_peek(b"", read=b"")))
assert load(no_peek(b"", read=bytearray(b"N."))) is None
assert load(no_peek(b"", read=memoryview(b"N."))) is None
assert pickle.loads(b"N.") is pickle.loads(bytearray(b"N.")) is pickle.loads(memoryview(b"N.")) is pickle.loads(b"N.xx") is None
assert raises(EOFError, lambda: pickle.loads(b""))
assert raises(pickle.UnpicklingError, lambda: pickle.loads(b"K"))
assert raises(TypeError, lambda: pickle.loads("N."))
u = pickle.Unpickler.__new__(pickle.Unpickler)
u.persistent_load = lambda pid: pid
assert raises(TypeError, lambda: pickle.Unpickler.__init__(u, io.BytesIO(), buffers=42))
pickle.Unpickler.__init__(u, io.BytesIO(b"\x80\x02U\x02idQ."))
assert raises(pickle.UnpicklingError, u.load)


class UE(pickle.UnpicklingError):
    pass


class NI(NotImplementedError):
    pass


class Pay:
    def __init__(self):
        self.n = 1

    def read(self, n):
        if self.n:
            self.n = 0
            return b"K"
        raise UE("u")

    def readline(self):
        return b""


assert raises(EOFError, lambda: load(no_peek(b"", read_exc=UE("u"))), "Ran out of input")
assert raises(UE, lambda: load(Pay()))
assert raises(EOFError, lambda: load(File(one, peek_exc=UE("pk"))), "Ran out of input")
assert load(File(one, peek_exc=NI("no"))) == [1, "a"]


class B:
    def __bool__(self):
        raise KeyError("bool")


assert raises(KeyError, lambda: pickle.loads("s", fix_imports=B(), encoding=1))
assert raises(KeyError, lambda: pickle.Unpickler(1, fix_imports=B(), encoding=1))
body = b"K\x01.K\x02."
data = b"\x80\x04\x95" + len(body).to_bytes(8, "little") + body + b"K\x03."
for src in (no_peek(data), io.BytesIO(data)):
    u = pickle.Unpickler(src)
    assert u.load() == 1 and u.load() == 2 and u.load() == 3
    assert raises(EOFError, u.load, "Ran out of input")
print("OK")
