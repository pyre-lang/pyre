# pyre-check: trace-shape=method:absent=CallMayForceR,defaulted:absent=CallMayForceR,packed:absent=CallMayForceR
# `f(*args)` is inlined for a method, for parameters the tuple leaves to their
# defaults, and for a `*args` callee.


class C:
    def m(self, a):
        return a


def g(a, b=2):
    return a + b


def h(*rest):
    return rest[0]


def method(n):
    total = 0
    o = C()
    args = (1,)
    for i in range(n):
        total += o.m(*args)
    return total


def defaulted(n):
    total = 0
    args = (1,)
    for i in range(n):
        total += g(*args)
    return total


def packed(n):
    total = 0
    args = (1, 2, 3)
    for i in range(n):
        total += h(*args)
    return total


print(method(1000000))
print(defaulted(1000000))
print(packed(1000000))
