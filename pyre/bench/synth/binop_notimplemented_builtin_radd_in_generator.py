# A Python `__add__` on an int subclass answers NotImplemented inside a
# generator's `yield a + b`, and the reflected method is the builtin
# `int.__radd__`: the operator falls back to its residual call once, without
# re-walking the helper and without losing a yield.


class A(int):
    def __add__(self, other):
        return NotImplemented


class B(int):
    pass


def gen(a, b, n):
    for i in range(n):
        yield a + b


def main():
    t = 0
    for v in gen(A(3), B(4), 3000):
        t += v
    print(t)


main()
