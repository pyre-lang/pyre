# pyre-check: pypy-diverges[AssertionError]: pins the length the OSError names, -1 for a count that is no index; pypy3 words it without the numbers and lets a TypeError through
# CPython-suite gap: no suite test interrupts a raw write more than once in one flush or returns a count that is no index.
# parity-tests reason: this guards the retry and the error of both writing buffered classes.

import io


class RawStream(io.RawIOBase):
    def __init__(self, results):
        self.results = list(results)
        self.writes = []

    def writable(self):
        return True

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, *args):
        return 0

    def tell(self):
        return 0

    def write(self, data):
        self.writes.append(bytes(data))
        result = self.results.pop(0) if self.results else len(data)
        if isinstance(result, BaseException):
            raise result
        return result


def flush(cls, *results):
    raw = RawStream(results)
    buf = cls(raw)
    buf.write(b"abc")
    try:
        buf.flush()
    except Exception as e:
        return type(e), str(e), len(raw.writes)
    finally:
        raw.results = []
    return raw.writes


def invalid(length):
    message = f"raw write() returned invalid length {length} (should have been between 0 and 3)"
    return OSError, message, 1


for cls in (io.BufferedWriter, io.BufferedRandom):
    assert flush(cls, InterruptedError(4, "x")) == [b"abc"] * 2
    assert flush(cls, *[InterruptedError(4, "x")] * 3) == [b"abc"] * 4
    assert flush(cls, OSError(5, "io")) == (OSError, "[Errno 5] io", 1)
    assert flush(cls, 99) == invalid(99)
    for result in (-1, 10**100, -(10**100), "a", 1.5):
        assert flush(cls, result) == invalid(-1), result

print("OK")
