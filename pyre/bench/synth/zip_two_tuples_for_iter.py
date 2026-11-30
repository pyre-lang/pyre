# pyre-check: max-pypy-ratio=11
# FOR_ITER over zip of two tuples records `W_Zip.next_w` (`zip_two_tuple_next`).
# The outer `zip()` constructor records `W_Zip___new__` / `build_iterators_from_args`
# (`w_zip_new_two`) the way `range()` records `W_Range.descr_new`.

try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

N = 400000
T1 = tuple(range(1, 65))
T2 = tuple(range(10, 650, 10))


def hot(n):
    s = 0
    i = 0
    while i < n:
        for a, b in zip(T1, T2):
            s += a * b
        i += 1
    return s


print(hot(N))
