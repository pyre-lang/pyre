# pyre-check: platforms=win32
# pyre-check: requires-modules=_ctypes
# pyre-check: pypy-diverges[AssertionError]: `COMError.__init__` is a Python method there, with
# that method's message for a wrong argument count.
# CPython-suite gap: `test_win32.py` builds a plain `COMError`, whose stores run
# no Python code.
#
# parity-tests reason: `COMError.__init__` stores four attributes. A subclass
# `__setattr__` runs on each store and can move the instance, so the next store
# has to go to its new address. The stores start with `args`.
import gc

from _ctypes import COMError

names = []


class Error(COMError):
    def __setattr__(self, name, value):
        names.append(name)
        junk = [[i] for i in range(3000)]
        gc.collect()
        super().__setattr__(name, value)


for i in range(20):
    e = Error(i, ["text", i], ("descr", i))
    assert names == ["args", "hresult", "text", "details"], names
    names.clear()
    assert e.args == (i, ["text", i], ("descr", i)), e.args
    assert (e.hresult, e.text, e.details) == e.args

for wrong in ((), (1, 2), (1, 2, 3, 4)):
    try:
        COMError(*wrong)
    except TypeError as e:
        expected = "COMError() takes exactly 3 arguments (%d given)" % len(wrong)
        assert str(e) == expected, e
    else:
        raise AssertionError(wrong)
print("OK")
