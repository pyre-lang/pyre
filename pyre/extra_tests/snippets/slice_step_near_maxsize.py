# pyre-check: gate=1
# CPython-suite gap: no test assigns to a memoryview slice whose step is close
# to sys.maxsize and whose start is not 0.
#
# The index after the last item does not fit in a machine word, so the loop has
# to run for the length of the slice (`memoryobject.py
# W_MemoryView.descr_setitem`).
import array
import sys

STEPS = (sys.maxsize, sys.maxsize - 1, -sys.maxsize, -sys.maxsize - 1)

for step in STEPS:
    data = bytearray(b"abcdef")
    memoryview(data)[1::step] = b"X"
    assert data == b"aXcdef", (step, data)
    try:
        memoryview(data)[1::step] = b"XYZ"
    except ValueError:
        pass
    else:
        raise AssertionError(step)
    assert data == b"aXcdef", (step, data)
    for seq in (
        [1, 2, 3],
        [1.0, 2.0, 3.0],
        ["a", "b", "c"],
        [b"a", b"b", b"c"],
        [1, "b", None],
        (1, 2, 3),
        "abc",
        b"abc",
        bytearray(b"abc"),
        array.array("i", [1, 2, 3]),
    ):
        assert list(seq[1::step]) == [seq[1]], (step, seq)

print("OK")
