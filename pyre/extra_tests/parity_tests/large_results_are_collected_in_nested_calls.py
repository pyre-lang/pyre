# CPython-suite gap: no suite test drops 256 KiB bytes/str results from a
# function nested several calls deep, so a non-collecting allocator that
# only reclaims at function-exit would not be observed.
# parity-tests reason: large bytes/str results must go through mallocstr so
# a nested loop that drops them stays bounded.
# parity-env: PYPY_GC_NURSERY=8M

"""Large bytes/str results from nested calls must be collected.

Each operation below returns a 256 KiB object from a function four calls
deep. The caller drops the result every iteration. If those allocations
never collect, RSS grows without bound.

`PYPY_GC_NURSERY` pins the nursery. `allocate_nursery` sets the first-major
floor to `nursery * major_collection_threshold`, and
`best_nursery_size_for_L2cache` takes half of the cache it reads, so on a
host with a large last-level cache that floor alone is above the limit
checked below.
"""

import os
import sys
import tempfile
from io import BytesIO

try:
    import resource
except ImportError:
    resource = None

N = 256 * 1024
ITERS = 4800


def drive(op, first, last):
    def a():
        def b():
            def c():
                def d():
                    return op()

                return d()

            return c()

        return b()

    for _ in range(ITERS):
        result = a()
        assert len(result) == N
        assert result[0] == first
        assert result[-1] == last


payload = b"\x01" + (b"\x00" * (N - 2)) + b"\x02"
ba = bytearray(payload)
mv = memoryview(ba)
bio = BytesIO(payload)
text = "a" + ("b" * (N - 2)) + "c"
left = payload[: N // 2]
right = payload[N // 2 :]

drive(lambda: bytes(N), 0, 0)
drive(lambda: bytes(ba), payload[0], payload[-1])
drive(lambda: mv.tobytes(), payload[0], payload[-1])


def bytesio_read():
    bio.seek(0)
    return bio.read()


drive(bytesio_read, payload[0], payload[-1])
drive(lambda: bio.getvalue(), payload[0], payload[-1])
drive(lambda: b"".join((left, right)), payload[0], payload[-1])
drive(lambda: text.encode(), ord("a"), ord("c"))
drive(lambda: payload.decode(), "\x01", "\x02")
drive(lambda: "xy" * (N // 2), "x", "y")

fd, path = tempfile.mkstemp()
try:
    os.write(fd, payload)

    def os_read_once():
        os.lseek(fd, 0, os.SEEK_SET)
        return os.read(fd, N)

    drive(os_read_once, payload[0], payload[-1])

    f = open(path, "rb")
    try:

        def buffered_read_once():
            f.seek(0)
            return f.read()

        drive(buffered_read_once, payload[0], payload[-1])
    finally:
        f.close()
finally:
    os.close(fd)
    os.unlink(path)

if resource is not None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    maxrss_unit = 1 if sys.platform == "darwin" else 1024
    assert rss * maxrss_unit < 700 * 1024 * 1024, rss * maxrss_unit

print("OK")
