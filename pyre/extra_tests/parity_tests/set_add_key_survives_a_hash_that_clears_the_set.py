# pyre-check: pypy-diverges[AssertionError]: pypy3 3.11 writes the key into the storage it
# captured before calling __hash__ (setobject.py AbstractUnwrappedSetStrategy.add),
# so a __hash__ that clears the set loses the key; 3.15 inserts into the live
# table and keeps it.
#
# CPython-suite gap: test_set mutates a set from __eq__ during lookup but not
# from __hash__ during add, and never checks the set afterwards.
# parity-tests reason: set.add hashes before it reads the strategy storage;
# the key must land in the storage that is live after __hash__ returns.


class ClearOnFirstHash:
    def __init__(self, target):
        self.target = target
        self.calls = 0

    def __hash__(self):
        self.calls += 1
        if self.calls == 1:
            self.target.clear()
        return 1

    def __eq__(self, other):
        return self is other


def add_one(seed):
    s = set(seed)
    key = ClearOnFirstHash(s)
    s.add(key)
    return len(s), key in s


def main():
    bad = []
    seeds = ([1, 2, 3], ["a", "b"], [b"x"], [1.5, 2.5], [object()])
    for i in range(400):
        for seed in seeds:
            got = add_one(seed)
            if got != (1, True):
                bad.append((i, type(seed[0]).__name__, got))
    assert not bad, bad[:5]
    print("OK")


main()
