# pyre-check: max-pypy-ratio=1.0
# pyre-check: skip-cpython
# pyre-check: trace-shape=main:present=CallMayForceN,absent=CallMayForceR
# Integer list setslice (per-strategy ops).  Exercises W_ListObject slice
# assignment: lst[a:b] = [...] stays in Integer strategy when the new items are
# plain ints, rather than falling back to Object.  The trace guards the
# strategy, compares the bounds with the length, builds the source list and
# calls `strategy.setslice` (call_may_force_n).

N = 46999728


def main():
    lst = [0] * 10
    i = 0
    while i < N:
        lst[2:5] = [i, i + 1, i + 2]
        i = i + 1
    print(lst)


main()
