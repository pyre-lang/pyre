# CPython-suite gap: `test_enumerate` fills lists this way, but the order of its
# tests decides whether the second iterator meets a loop compiled for the first.
# parity-tests reason: a guard failure in the compiled `list()` drain continues
# the drain at its merge point. That has to use no native stack per failure, or
# a list of a few thousand items raises RecursionError.

N = 9995


class Indexed:
    def __getitem__(self, i):
        if i >= N:
            raise IndexError
        return i


class Counter:
    def __init__(self):
        self.i = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= N:
            raise StopIteration
        self.i += 1
        return self.i - 1


class Broken(Counter):
    def __next__(self):
        if self.i == N - 5:
            raise ValueError(self.i)
        return Counter.__next__(self)


expected = [(i, i) for i in range(N)]
# The first drain compiles the loop. The others fail a guard on every item.
for source in (Indexed, Counter, Counter, Indexed):
    assert list(enumerate(source())) == expected, source

items = ["head"]
items.extend(enumerate(Counter()))
assert items == ["head"] + expected

# An error raised after thousands of failures keeps the items before it.
items = []
try:
    items.extend(enumerate(Broken()))
except ValueError as e:
    assert e.args == (N - 5,), e.args
else:
    raise AssertionError("ValueError not raised")
assert items == expected[: N - 5], len(items)
print("OK")
