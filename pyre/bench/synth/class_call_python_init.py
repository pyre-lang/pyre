# pyre-check: trace-shape=both:absent=CallMayForceR,defaults:absent=CallMayForceR
# `C(x)` is inlined for a class with a Python `__new__` and a Python `__init__`,
# and for an `__init__` that leaves parameters to their defaults: neither loop
# keeps the class call as a residual.


class Both:
    def __new__(cls, a):
        return object.__new__(cls)

    def __init__(self, a):
        self.a = a


class Defaults:
    def __init__(self, a, b=1, *, c=2):
        self.total = a + b + c


def both(n):
    total = 0
    for i in range(n):
        total += Both(i).a
    return total


def defaults(n):
    total = 0
    for i in range(n):
        total += Defaults(i).total
    return total


print(both(1000000))
print(defaults(1000000))
