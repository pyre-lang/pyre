# CPython-suite gap: test_ctypes never frees a callback and creates another, and
# never resurrects one.
# parity-tests reason: a refcounting implementation frees the thunk at once; a
# collector has to find the dead callback, also in a cycle.
# pyre-check: pypy-diverges[AssertionError]: its CFuncPtr is written in Python and has a `__del__`
import ctypes
import gc
import weakref

PROTO = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)
assert not hasattr(PROTO, "__del__")


def address(callback):
    return ctypes.cast(callback, ctypes.c_void_p).value


# The address of a freed thunk is used again.
def plain():
    return PROTO(lambda x: x + 1)


def cyclic():
    def call(x):
        return callback is not None and x + 1

    callback = PROTO(call)
    return callback


for make in plain, cyclic:
    addresses = set()
    for _ in range(40):
        callback = make()
        assert callback(1) == 2
        addresses.add(address(callback))
        dead = weakref.ref(callback)
        del callback
        gc.collect()
        assert dead() is None, make
    assert len(addresses) < 40, make


# A callback that its `__del__` resurrects still works, and it is finalized once.
saved = []


class Resurrected(PROTO):
    _flags_ = PROTO._flags_
    _argtypes_ = PROTO._argtypes_
    _restype_ = PROTO._restype_

    def __del__(self, append=saved.append):
        append(self)


callback = Resurrected(lambda x: x + 2)
native = PROTO(address(callback))
assert native(1) == 3
del callback
gc.collect()
assert len(saved) == 1, saved
gc.collect()
others = [plain() for _ in range(8)]
assert address(saved[0]) not in map(address, others)
assert native(1) == 3
assert saved[0](1) == 3
assert bool(saved[0])
del native, saved[:]
gc.collect()
assert saved == [], saved

# A callback can drop the thunk that runs it, where an attribute of the function
# holds the thunk.  It is not freed before the call returns.
def drops_itself(x):
    if hasattr(callback, "_thunk"):
        del callback._thunk
    gc.collect()
    others.extend(plain() for _ in range(8))
    return x + 4


others.clear()
callback = PROTO(drops_itself)
running = address(callback)
native = PROTO(running)
assert native(1) == 5
assert len(others) == 8
assert running not in map(address, others)

# These callbacks are alive when the interpreter exits.
at_exit = Resurrected(lambda x: x), cyclic()
print("OK")
