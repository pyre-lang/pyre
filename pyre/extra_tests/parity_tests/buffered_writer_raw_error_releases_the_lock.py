# CPython-suite gap: test_io's reentrant-write test reaches this only when the
# raw error lands in a compiled loop, which depends on signal timing.
# parity-tests reason: the lock is released by a cleanup on the exception link
# of an inlined body, which the codewriter can drop without any other sign.
"""A raw `write` that raises leaves the buffered writer unlocked."""

import io


class Raw(io.RawIOBase):
    def __init__(self, limit):
        self.calls = 0
        self.limit = limit

    def writable(self):
        return True

    def write(self, data):
        self.calls += 1
        if self.calls == self.limit:
            raise ValueError("raw write failed")
        return len(data)


def write_until_error(writer):
    while True:
        writer.write(b"xy")
        writer.flush()


for limit in (1, 3000):
    raw = Raw(limit)
    writer = io.BufferedWriter(raw)
    try:
        write_until_error(writer)
    except ValueError as exc:
        assert str(exc) == "raw write failed"
    else:
        assert False, "the raw error is lost"
    assert raw.calls == limit
    writer.flush()
    writer.write(b"tail")
    writer.close()
    assert writer.closed

print("OK")
