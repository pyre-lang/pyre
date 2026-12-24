# `EmptySetStrategy.add` installs a concrete strategy and adds the first item;
# every later add of the same type goes through that strategy's `add`
# (`setobject.py AbstractUnwrappedSetStrategy.add`, `d[key] = None`).
# The traced loop must keep both mutations: two adds give a set of two,
# and a three-item set display gives a set of three.


def main(n):
    total = 0
    for i in range(n):
        s = set()
        s.add(i)
        s.add(i + 1)
        assert len(s) == 2
        assert i in s and i + 1 in s

        t = {i, i + 1, i + 2}
        assert len(t) == 3
        assert i in t and i + 1 in t and i + 2 in t
        total += len(s) + len(t)
    print(total)


main(300000)
