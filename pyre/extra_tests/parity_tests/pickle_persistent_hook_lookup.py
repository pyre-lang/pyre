# CPython-suite gap: no test has a persistent_id or persistent_load whose getter raises, or counts the lookups
# parity-tests reason: dump and load read their hook once, at the start, and never hide an error of the getter
# pyre-check: pypy-diverges[AssertionError]: PyPy reads persistent_load at each opcode and hides the getter's errors
import io
import pickle

TWO_IDS = b"\x80\x04K\x01QK\x02Q\x86."


def boom(exc):
    def get(self):
        raise exc
    return property(get)


def raised(operation):
    try:
        operation()
    except Exception as err:
        return err
    return None


for exc in (NameError("n"), AttributeError("a"), RuntimeError("r")):
    pickler = type("P", (pickle.Pickler,), {"persistent_id": boom(exc)})
    assert raised(lambda: pickler(io.BytesIO()).dump(1)) is exc
    unpickler = type("U", (pickle.Unpickler,), {"persistent_load": boom(exc)})
    for data in (pickle.dumps(1), TWO_IDS):
        assert raised(lambda: unpickler(io.BytesIO(data)).load()) is exc

lookups = []


class Counting(pickle.Unpickler):
    @property
    def persistent_load(self):
        lookups.append("load")
        return lambda pid: -pid


assert Counting(io.BytesIO(TWO_IDS)).load() == (-1, -2)
assert lookups == ["load"]


class Super(pickle.Pickler):
    def persistent_id(self, obj):
        seen.append(obj)
        return super().persistent_id(obj)


# An instance override counts, also None and another pickler's base method.
seen = []
out = io.BytesIO()
Super(out).dump([1])
assert seen == [[1], 1] and pickle.loads(out.getvalue()) == [1]
out = io.BytesIO()
pickler = pickle.Pickler(out)
pickler.persistent_id = None
assert isinstance(raised(lambda: pickler.dump(1)), TypeError)
pickler.persistent_id = pickle.Pickler(io.BytesIO()).persistent_id
assert pickler.dump([1]) is None
del pickler.persistent_id
assert pickler.dump([1]) is None

unpickler = pickle.Unpickler(io.BytesIO(TWO_IDS * 2))
unpickler.persistent_load = lambda pid: pid + 1
assert unpickler.load() == (2, 3)
del unpickler.persistent_load
assert isinstance(raised(unpickler.load), pickle.UnpicklingError)
print("OK")
