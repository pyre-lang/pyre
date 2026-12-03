# pyre-check: max-pypy-ratio=8
# FOR_ITER over zip(list, range) and zip(list). `W_Zip.next_w` records
# `space.next` (`descroperation.py next`) in `zip_two_tuple_next`; exact
# list/range iterator arms record their descr_next guards.

try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

N = 400000
L = list(range(1, 65))
R = 64


def hot(n):
    s = 0
    i = 0
    while i < n:
        for a, b in zip(L, range(R)):
            s += a + b
        for (a,) in zip(L):
            s += a
        i += 1
    return s


print(hot(N))
