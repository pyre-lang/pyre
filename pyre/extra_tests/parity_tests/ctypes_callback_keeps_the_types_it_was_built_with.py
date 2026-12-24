# CPython-suite gap: test_ctypes assigns `argtypes` and `restype` to foreign
# functions, never to a callback that C code calls afterwards.
# parity-tests reason: the thunk read the attributes on every call from C, so a
# longer `argtypes` read past the arguments the C caller had passed.
# pyre-check: pypy-diverges[AssertionError]: it frees the string a callback returns
import ctypes
import gc
from ctypes import CFUNCTYPE, c_char_p, c_double, c_int, c_void_p, c_wchar_p, cast

PROTO = CFUNCTYPE(c_int, c_int, c_int)
seen = []


def record(*args):
    seen.append(args)
    return 7


callback = PROTO(record)
native = PROTO(cast(callback, c_void_p).value)
for attribute, value in (
    ("argtypes", [c_int]),
    ("argtypes", [c_double, c_int]),
    ("argtypes", [c_int] * 8),
    ("argtypes", None),
    ("restype", None),
    ("restype", c_double),
):
    setattr(callback, attribute, value)
    assert native(1, 2) == 7, (attribute, value)
    assert seen.pop() == (1, 2), (attribute, value)

# The string a callback returns lives until the callback returns another one.
for result_type, value in ((c_char_p, b"a result"), (c_wchar_p, "a result")):
    proto = CFUNCTYPE(result_type)
    returns_string = proto(lambda: value * 3)
    address = CFUNCTYPE(c_void_p)(cast(returns_string, c_void_p).value)()
    gc.collect()
    [bytearray(64) for _ in range(1000)]
    assert cast(address, result_type).value == value * 3
print("OK")
