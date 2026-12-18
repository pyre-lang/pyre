# Nested `@contextmanager` `__exit__` does `next(self.gen)`, which raises
# StopIteration into `except StopIteration: return False`. Catch compensation
# records `GETFIELD_GC(ec.sys_exc_value)` + `SETFIELD_GC(exc.w_context)` as
# IR (`error.py record_context` / `executioncontext.py sys_exc_info`), so a
# same-frame caught raise stays virtual when the handler does not observe it.
#
# Expected: N
# No `max-pypy-ratio`: this is a shape oracle, not a workload.
from contextlib import contextmanager

N = 20000


@contextmanager
def inner():
    yield


@contextmanager
def outer():
    with inner():
        yield


def main():
    n = 0
    i = 0
    while i < N:
        with outer():
            n = n + 1
        i = i + 1
    print(n)


main()
