# CPython-suite gap: the caller frame has to be virtual when the blackhole
# leaves its callee, and the collection has to land on the force of it.
#
# parity-tests reason: `__next__` raises out of a frame that compiled code
# inlined into a virtual caller. Leaving it forces the caller's virtual
# reference, which allocates the frame and can move the reference itself, so
# `forced` has to be read at the new address.
# parity-env: MAJIT_GC_STRESS_TRACE_ALLOC=1
# parity-env: MAJIT_GC_NURSERY_POISON=1
# parity-env: PYPY_GC_NURSERY=256K
try:
    from pypyjit import set_param
except ImportError:

    def set_param(*args, **kwargs):
        pass


log = []


class N:
    def __init__(self, x):
        self.x = x

    def __iter__(self):
        return self

    def __next__(self):
        log.append(self.x)
        self.x += 1
        if self.x > 22:
            raise StopIteration
        return self.x


def f(x):
    t = 0
    for a, b in zip(N(x), (5, 6, 7)):
        t += a * b
    return t


def caller(i, c=0):
    if c > 0:
        i = i + c
    return f(i)


def loop(n):
    out = []
    for i in range(n):
        out.append(caller(i))
    return out


def expected(i):
    return sum((i + k + 1) * m for k, m in enumerate((5, 6, 7)) if i + k + 1 <= 22)


set_param("threshold=3,function_threshold=3,trace_eagerness=2,trace_limit=6000")
for i, got in enumerate(loop(40)):
    assert got == expected(i), (i, got, expected(i))
print("OK")
