# Regression oracle: closing a buffered object takes the buffer lock before it
# calls the raw object.  When the trace descends into `close` and stops at that
# call, the lock is already held, so the rest of `close` runs on from there.
# Running `close` again from its entry takes the lock a second time and raises
# `RuntimeError: reentrant call`.
#
# The raw objects are in memory, so the fixture needs no file.
import io


def readwrite():
    f = io.BufferedRandom(io.BytesIO())
    f.write(b"x" * 10)
    f.seek(0)
    f.close()
    return f.closed


def write():
    f = io.BufferedWriter(io.BytesIO())
    f.write(b"x" * 10)
    f.close()
    return f.closed


def read():
    f = io.BufferedReader(io.BytesIO(b"x" * 10))
    n = len(f.read())
    f.seek(0)
    f.close()
    return n


def run(one, n):
    total = 0
    for _ in range(n):
        total += one()
    return total


print(run(readwrite, 2500))
print(run(write, 2500))
print(run(read, 2500))
