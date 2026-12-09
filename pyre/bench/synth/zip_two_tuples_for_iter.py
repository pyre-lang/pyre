# pyre-check: max-pypy-ratio=8
# FOR_ITER over zip. The outer `zip()` constructor records `W_Zip___new__` /
# `build_iterators_from_args` the way `range()` records `W_Range.descr_new`,
# for two iterables and for one (`len(args_w)==1`, `w_list_new_one`).
# `W_Zip.next_w` records `space.next` (`descroperation.py next`) for tuple,
# list and range iterators; an exhausted zip is matched on `w_type` by
# `pyopcode.py FOR_ITER` without normalizing its StopIteration.

try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

N = 400000
T1 = tuple(range(1, 65))
T2 = tuple(range(10, 650, 10))
L = list(range(1, 65))


def hot(n):
    s = 0
    i = 0
    while i < n:
        for a, b in zip(T1, T2):
            s += a * b
        for a, b in zip(L, range(64)):
            s += a + b
        for (a,) in zip(L):
            s += a
        i += 1
    return s


print(hot(N))
