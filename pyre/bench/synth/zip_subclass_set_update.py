# pyre-check: max-pypy-ratio=24
# A zip subclass with no sub-iterators. W_Zip.iterator_greenkey returns
# None; JitCell.comparekey / hash_whatever accept that null green (hash 0).
# set.update, list.extend and sum(filter(None, z)) must still start.

N = 20000


class Z(zip):
    def __init__(self):
        self.i = 0
        self.n = N

    def __next__(self):
        i = self.i
        if i >= self.n:
            raise StopIteration
        self.i = i + 1
        return i


s = set()
s.update(Z())
print(len(s), sum(s))

xs = []
xs.extend(Z())
print(len(xs), sum(xs))

print(sum(filter(None, Z())))
