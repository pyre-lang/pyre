# pyre-check: trace-shape=lists:absent=CallMayForceR,ints:absent=CallMayForceR
# `C(x)` for a class with a builtin `__new__` and a Python `__init__` is inlined:
# neither loop keeps the class call as a residual.


class L(list):
    def __init__(self, a):
        self.a = a


class N(int):
    def __init__(self, a):
        self.a = a


def lists(n):
    total = 0
    for i in range(n):
        total += L(()).a is not None
    return total


def ints(n):
    total = 0
    for i in range(n):
        total += N(i).a
    return total


print(lists(1000000))
print(ints(1000000))
