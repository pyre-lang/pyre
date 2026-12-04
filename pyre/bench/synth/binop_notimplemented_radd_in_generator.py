# A Python `__add__` answers NotImplemented inside a generator's `yield a + b`;
# the reflected `__radd__` must run in the same walk, and the switch to a real
# forward result must take the NotImplemented guard.


class A:
    def __init__(self):
        self.answer = NotImplemented

    def __add__(self, other):
        return self.answer


class B:
    def __radd__(self, other):
        return 100


def gen(a, b, n):
    for i in range(n):
        if i == 2500:
            a.answer = 7
        yield a + b


def main():
    a = A()
    b = B()
    t = 0
    for v in gen(a, b, 3000):
        t += v
    print(t)


main()
