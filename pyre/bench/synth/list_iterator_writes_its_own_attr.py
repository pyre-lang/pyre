# list(it), [*it] and list.extend(it) drain an iterator whose __next__ writes
# its own instance attribute. The write is a setfield into the unboxed storage
# reached through the map, so the loop only closes when the field positions of
# the map's descriptors match the ones the translator assigned
# (`heaptracker.py` `get_fielddescr_index_in`).


class It:
    def __init__(self, n):
        self.i = 0
        self.n = n

    def __iter__(self):
        return self

    def __next__(self):
        i = self.i
        if i >= self.n:
            raise StopIteration
        self.i = i + 1
        return i


def drain_list(n):
    return list(It(n))


def drain_star(n):
    return [*It(n)]


def drain_extend(n):
    out = []
    out.extend(It(n))
    return out


N = 400000
for drain in (drain_list, drain_star, drain_extend):
    r = drain(N)
    print(drain.__name__, len(r), r[0], r[-1], sum(r))
