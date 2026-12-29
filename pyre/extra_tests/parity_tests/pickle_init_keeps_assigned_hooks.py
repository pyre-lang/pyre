# CPython-suite gap: no test assigns a hook before super().__init__(), repeats __init__, or counts the dispatch_table lookups
# parity-tests reason: only a repeated __init__ clears the hooks, and __init__ reads dispatch_table once
# pyre-check: pypy-diverges[AssertionError]: PyPy's Pickler.__init__ drops the hooks assigned before it
import io
import pickle


class Item:
    pass


def table(value):
    return {Item: lambda item: (int, (value,))}


def dumped(pickler, out, obj):
    pickler.dump(obj)
    return out.getvalue()


def raises(exc, operation):
    try:
        operation()
    except exc:
        return True
    return False


class EarlyPickler(pickle.Pickler):
    def __init__(self, file):
        self.dispatch_table = table(7)
        self.persistent_id = lambda obj: "id" if obj == 1 else None
        super().__init__(file, 2)


class EarlyUnpickler(pickle.Unpickler):
    def __init__(self, file):
        self.persistent_load = lambda pid: ("loaded", pid)
        super().__init__(file)


out = io.BytesIO()
data = dumped(EarlyPickler(out), out, [1, Item()])
assert b"\x00id" in data
assert EarlyUnpickler(io.BytesIO(data)).load() == [("loaded", "id"), 7]

# A repeated __init__ clears them, also when it fails.
out = io.BytesIO()
pickler = EarlyPickler(out)
pickle.Pickler.__init__(pickler, out, 2)
assert not hasattr(pickler, "dispatch_table")
assert dumped(pickler, out, 1) == b"\x80\x02K\x01."
assert raises(TypeError, lambda: pickle.Pickler.__init__(pickler, object()))
assert raises(pickle.PicklingError, lambda: pickler.dump(1))
unpickler = EarlyUnpickler(io.BytesIO())
pickle.Unpickler.__init__(unpickler, io.BytesIO(data))
assert raises(pickle.UnpicklingError, unpickler.load)

lookups = []


class Counting(pickle.Pickler):
    @property
    def dispatch_table(self):
        lookups.append(raises(RuntimeError, lambda: self.dump(1)))
        return table(8)


out = io.BytesIO()
pickler = Counting(out)
assert lookups == [True]
assert pickle.loads(dumped(pickler, out, Item())) == 8
pickler.dump(Item())
assert lookups == [True]


class Failing(pickle.Pickler):
    @property
    def dispatch_table(self):
        raise NameError("n")


assert raises(NameError, lambda: Failing(io.BytesIO()))

pickler = pickle.Pickler(io.BytesIO())
assert raises(AttributeError, lambda: delattr(pickler, "dispatch_table"))
pickler.dispatch_table = table(9)
del pickler.dispatch_table
assert not hasattr(pickler, "dispatch_table")
print("OK")
