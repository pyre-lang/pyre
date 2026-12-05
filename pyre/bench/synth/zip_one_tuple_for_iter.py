# pyre-check: max-pypy-ratio=8
# FOR_ITER over zip of one tuple. The outer `zip()` constructor records
# `W_Zip___new__` / `build_iterators_from_args` at `len(args_w)==1` via
# `w_list_new_one` (`rlist.py ll_newlist` / `jtransform.py do_fixed_newlist`).
# Length-1 `W_Zip.next_w` records `space.next` (`descroperation.py next`) plus
# `w_tuple_new_one` in the same `zip_two_tuple_next` leaf as the two-tuple fixture.

try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

N = 400000
T = tuple(range(1, 65))


def hot(n):
    s = 0
    i = 0
    while i < n:
        for (a,) in zip(T):
            s += a
        i += 1
    return s


print(hot(N))
