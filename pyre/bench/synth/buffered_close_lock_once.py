# Regression oracle: closing a buffered object takes the buffer lock before it
# calls the raw object.  When the trace descends into `close` and stops at that
# call, the lock is already held, so the rest of `close` runs on from there.
# Running `close` again from its entry takes the lock a second time and raises
# `RuntimeError: reentrant call`.
#
# The raw objects are in memory, so the fixture needs no file.
import io

# decay=0 so a 200-tick guard window cannot straddle a 32-minor JitCounter
# decay; the minor count differs between backends.
try:
    import pypyjit

    pypyjit.set_param("decay=0")
except ImportError:
    pass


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


# The guard on `one` counts its failures under the function's address, so a
# collection that moves a young function restarts the count. Fill the nursery
# from one call, with no loop to compile, to move them first.
("x " * 400000).split()

print(run(readwrite, 2500))
print(run(write, 2500))
print(run(read, 2500))
