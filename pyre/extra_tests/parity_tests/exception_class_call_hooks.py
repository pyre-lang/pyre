# CPython-suite gap: raise tests do not hot-loop a class whose metaclass or finalizer is Python code.
# parity-tests reason: counts metaclass `__call__` and `__del__` runs of exceptions built in compiled loops.
"""`raise C`, `raise C()` and `C()` run the metaclass `__call__` and `__del__` every time."""

import gc

try:
    import pypyjit

    pypyjit.set_param("threshold=13,function_threshold=17,trace_eagerness=2")
except ImportError:
    pass

N = 3000
calls = 0
finalized = 0


class Meta(type):
    def __call__(cls, *args):
        global calls
        calls += 1
        return type.__call__(cls, *args)


class Counted(Exception, metaclass=Meta):
    pass


class QuietMeta(type):
    pass


class Quiet(Exception, metaclass=QuietMeta):
    pass


class Finalized(Exception):
    def __del__(self):
        global finalized
        finalized += 1


def raise_class(cls, n):
    caught = 0
    for _ in range(n):
        try:
            raise cls
        except cls:
            caught += 1
    return caught


def raise_call(cls, n):
    caught = 0
    for _ in range(n):
        try:
            raise cls()
        except cls:
            caught += 1
    return caught


def build(cls, n):
    for _ in range(n):
        cls()
    return n


def fresh(function):
    return type(function)(function.__code__.replace(), globals())


for loop in (raise_class, raise_call, build):
    calls = 0
    assert fresh(loop)(Counted, N) == N
    assert calls == N, (loop.__name__, calls)

    finalized = 0
    assert fresh(loop)(Finalized, N) == N
    for _ in range(5):
        gc.collect()
    assert finalized == N, (loop.__name__, finalized)

    # A `__call__` added to the metaclass after the loop is compiled.
    run = fresh(loop)
    assert run(Quiet, N) == N
    calls = 0
    QuietMeta.__call__ = Meta.__call__
    assert run(Quiet, N) == N
    assert calls == N, (loop.__name__, calls)
    del QuietMeta.__call__

print("OK")
