# pyre-check: max-pypy-ratio=2.7
# A hot `getattr(type, name)` loop rides along: the trace enters
# `operation.getattr` and the read resolves through the class MRO under the
# version tag. A residual `getattr` measures 13x on that loop alone.
N = 152863600


class Counter:
    def __init__(self, base):
        self.value = base

    def add(self, x):
        self.value = self.value + x
        return self.value


def main():
    c = Counter(3)
    i = 0
    acc = 0
    while i < N:
        acc = acc + c.add(i & 7)
        i = i + 1
    print(acc + c.value)


main()


class Holder:
    tag = 13


def hot_type_getattr(n):
    """Hot `getattr(type, name)`."""
    s = 0
    i = 0
    while i < n:
        s += getattr(Holder, "tag")
        i += 1
    return s


print(hot_type_getattr(20000000))
