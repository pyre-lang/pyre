# CPython-suite gap: test_ctypes calls back from a foreign thread but does not check per-thread state in the callback.
# parity-tests reason: a thread that foreign code created needs its own ExecutionContext, and a later thread with the same thread id must not see the state of a finished one.
# pyre-check: requires-modules=_ctypes
import ctypes
import functools
import os
import sys
import _thread
from contextvars import ContextVar

if os.name == "nt":
    print("OK")
    raise SystemExit

try:
    libc = ctypes.CDLL(None)
    pthread_create = libc.pthread_create
    pthread_join = libc.pthread_join
except (AttributeError, OSError):
    print("OK")
    raise SystemExit

CALLBACK = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p)
pthread_create.argtypes = [
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.c_void_p,
    CALLBACK,
    ctypes.c_void_p,
]
pthread_create.restype = ctypes.c_int
pthread_join.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
pthread_join.restype = ctypes.c_int

loc = _thread._local()
loc.tag = "main"
var = ContextVar("var", default="unset")
var.set("main")

tags = []
values = []
errors = []


@CALLBACK
def callback(_arg):
    try:
        tags.append(getattr(loc, "tag", None))
        loc.tag = "foreign"
        assert loc.tag == "foreign"
        values.append(var.get())
        var.set("foreign")
        assert var.get() == "foreign"
        assert _thread.get_ident() in sys._current_frames()
    except BaseException as e:
        errors.append(e)
    return 0


for _ in range(6):
    handle = ctypes.c_void_p()
    err = pthread_create(ctypes.byref(handle), None, callback, None)
    assert err == 0, err
    err = pthread_join(handle, None)
    assert err == 0, err

assert not errors, errors
assert tags == [None] * 6, tags
assert values == ["unset"] * 6, values
assert loc.tag == "main"
assert var.get() == "main"

# No Python frame is active on the thread when `__init__` runs again.
seen = []


class Tagged(_thread._local):
    def __init__(self, *, tag):
        seen.append(tag)
        self.size = len(tag)


tagged = Tagged(tag="abc")
read_size = CALLBACK(functools.partial(getattr, tagged, "size"))
handle = ctypes.c_void_p()
err = pthread_create(ctypes.byref(handle), None, read_size, None)
assert err == 0, err
err = pthread_join(handle, None)
assert err == 0, err
assert seen == ["abc", "abc"], seen
print("OK")
