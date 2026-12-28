# pyre-check: trace-shape=keyword:absent=CallMayForceR,defaulted:absent=CallMayForceR,star:absent=CallMayForceR,mapping:absent=CallMayForceR
# `C(a=i)`, `C(*args)` and `C(**kwargs)` bind the frame of a Python `__init__`
# the way a call of a function does: no loop keeps the class call as a
# residual.


class C:
    def __init__(self, a, b=1):
        self.total = a + b


class K:
    def __init__(self, a, *, b=2):
        self.total = a + b


def keyword(n):
    total = 0
    for i in range(n):
        total += C(a=i, b=2).total
    return total


def defaulted(n):
    total = 0
    for i in range(n):
        total += C(a=i).total + K(i, b=3).total
    return total


def star(n):
    total = 0
    args = (3, 4)
    for i in range(n):
        total += C(*args).total
    return total


def mapping(n):
    total = 0
    kwargs = {"a": 5}
    for i in range(n):
        total += C(**kwargs).total
    return total


print(keyword(1000000))
print(defaulted(1000000))
print(star(1000000))
print(mapping(1000000))
