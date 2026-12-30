# pyre-check: max-pypy-ratio=4
# The loops store through getset descriptors whose setter is a plain
# function pointer on the descriptor (`GetSetProperty.fset` in
# `pypy/interpreter/typedef.py`); each store must be traced into, not
# left as a residual call.
# Upstream runs 20000000 iterations in 0.03-0.05 s on CI, which is close to
# the startup noise of the gate; three times as many give about 0.12 s.
N = 60000000


def set_name(func, name, n):
    i = 0
    while i < n:
        func.__name__ = name
        i = i + 1


def set_doc(func, doc, n):
    i = 0
    while i < n:
        func.__doc__ = doc
        i = i + 1


def set_cause(exc, n):
    i = 0
    while i < n:
        exc.__cause__ = None
        i = i + 1


class E(Exception):
    pass


def f():
    pass


def main():
    exc = E()
    set_name(f, "hot", N)
    set_doc(f, "doc", N)
    set_cause(exc, N)
    print(f.__name__, f.__doc__, exc.__cause__, exc.__suppress_context__)


main()
