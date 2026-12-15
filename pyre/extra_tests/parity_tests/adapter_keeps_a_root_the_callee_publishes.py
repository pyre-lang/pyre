# CPython-suite gap: the stale root needs a collection inside the
# `return_trace` hook of a frame the blackhole resumes with an error pending,
# which only a tiny nursery puts there.
# parity-tests reason: pins the generated residual adapter of
# `PyError::pin`: its own root bracket closed below the slot `pin` published
# for the caller, a collection then skipped that slot, and `reload` handed back
# the error's pre-collection address.
# parity-env: PYPY_GC_NURSERY=64k
"""A blackhole resume of `execute_frame` with a pending error keeps that error rooted."""


class SV(StopIteration, ValueError):
    pass


class MixedStop:
    def __init__(self, n, stop_type):
        self.n = n
        self.stop_type = stop_type

    def __iter__(self):
        return self

    def __next__(self):
        if self.n <= 0:
            raise self.stop_type("done")
        self.n -= 1
        return self.n


for i in range(1200):
    got = list(MixedStop(3, SV))
    assert got == [2, 1, 0], (i, got)

print("OK")
