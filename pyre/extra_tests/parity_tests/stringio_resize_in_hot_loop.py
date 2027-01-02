# CPython-suite gap: test_memoryio exercises truncation and sparse writes
# separately, without repeatedly crossing a trace boundary between them.
# parity-tests reason: a borrow of UnicodeIO.data must keep the storage box
# alive as the vector shrinks and grows again. Positions count code points.
from io import StringIO


def exercise(stream):
    for i in range(5000):
        stream.truncate(1)
        stream.seek(2 + (i & 1))
        stream.write("🌱")
        expected = "한" + "\x00" * (1 + (i & 1)) + "🌱"
        assert stream.getvalue() == expected
        assert stream.tell() == len(expected)


exercise(StringIO("한글"))
print("OK")
