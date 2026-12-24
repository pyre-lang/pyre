# Regression oracle: a guard fails inside a helper that has an open root
# bracket, and the walk that resumes there closes the bracket. The root stack
# is then cut below the entries the tracer pushed for its own walk, so the
# walk's code object must not live in one of those entries. When it did, the
# `with` block ran under the wrong code object and released the lock twice:
# `RuntimeError: cannot release un-acquired lock`.
try:
    import pypyjit
    pypyjit.set_param("threshold=50,function_threshold=80,trace_eagerness=10")
except ImportError:
    pass

import _thread
import io


class Shared:
    def __init__(self, file, lock):
        self._file = file
        self._pos = 0
        self._lock = lock

    def seek(self):
        with self._lock:
            self._file.seek(self._pos)
            return 1


def run(make, n):
    lock = _thread.RLock()
    total = 0
    for _ in range(n):
        file = make()
        shared = Shared(file, lock)
        for _ in range(4):
            total += shared.seek()
            if lock._recursion_count():
                raise SystemError("lock still held")
        file.close()
    return total


print(run(lambda: io.BufferedRandom(io.BytesIO(b"x" * 4000)), 1500))
