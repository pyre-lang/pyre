# pyre-check: max-pypy-ratio=4
# An instance of an `int` subclass that does not escape needs no allocation:
# `allocate_instance` sets the map of a virtual object and tests
# `w_subtype.hasuserdel` on a constant type.  A write-barrier call or a type
# field read left in the loop forces the instance on every iteration.


class C(int):
    pass


def run(n):
    total = 0
    for i in range(n):
        total += C(i)
    return total


print(run(250000000))
