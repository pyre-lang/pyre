# A Python `__add__` answers NotImplemented in a hot loop; the reflected
# `__radd__` runs after a NotImplemented guard, and the switch to a real
# forward result must take that guard.


class A:
    def __init__(self):
        self.answer = NotImplemented

    def __add__(self, other):
        return self.answer


class B:
    def __radd__(self, other):
        return 100


def main():
    a = A()
    b = B()
    t = 0
    for i in range(3000):
        if i == 2500:
            a.answer = 7
        t += a + b
    print(t)


main()
