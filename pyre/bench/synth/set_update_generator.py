# set.update over a generator, a user iterator whose __next__ writes
# self.i, and an iterator that raises mid-drain. update_set_driver
# (`_update_from_iterable`) adds each space.next result before the next
# next(); a user __hash__ that raises StopIteration must escape.


class CountingIter:
    def __init__(self, n):
        self.i = 0
        self.n = n
        self.nexts = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.nexts += 1
        i = self.i
        if i >= self.n:
            raise StopIteration
        self.i = i + 1
        return i


class RaisingIter:
    def __init__(self, n, boom):
        self.i = 0
        self.n = n
        self.boom = boom

    def __iter__(self):
        return self

    def __next__(self):
        i = self.i
        if i == self.boom:
            raise ValueError("mid")
        if i >= self.n:
            raise StopIteration
        self.i = i + 1
        return i


class HashStop:
    def __init__(self, n):
        self.n = n

    def __hash__(self):
        if self.n == 3000:
            raise StopIteration
        return self.n

    def __eq__(self, other):
        return type(other) is HashStop and self.n == other.n


def gen(n):
    i = 0
    while i < n:
        yield i
        i += 1


s = set()
s.update(gen(20000))
print(len(s), sum(s))

it = CountingIter(20000)
s2 = set()
s2.update(it)
print(len(s2), sum(s2), it.i, it.nexts)

s3 = set()
caught = None
try:
    s3.update(RaisingIter(20000, 7000))
except ValueError as e:
    caught = type(e).__name__
print(caught, len(s3), sum(s3), max(s3))

s4 = set()
caught = None
try:
    s4.update(HashStop(i) for i in range(3001))
except StopIteration as e:
    caught = type(e).__name__
print(caught, len(s4))

it5 = CountingIter(5000)
s5 = set()
s5.update(it5)
print(it5.nexts - it5.n)

s6 = set(CountingIter(6000))
print(len(s6), sum(s6))

s7 = set()


def mixed():
    i = 0
    while i < 9000:
        if i < 4000:
            yield i
        else:
            yield "k%d" % i
        i += 1


s7.update(mixed())
n_int = 0
n_str = 0
for x in s7:
    if type(x) is int:
        n_int += 1
    else:
        n_str += 1
print(n_int, n_str)

s8 = set()
s8.update(CountingIter(4000))
s8.update(CountingIter(4000))
s8.update(CountingIter(4000))
print(len(s8))
