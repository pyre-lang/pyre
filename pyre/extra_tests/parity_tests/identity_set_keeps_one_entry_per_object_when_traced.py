# CPython-suite gap: test_set and test_dict check uniqueness for a handful of
# keys at interpreter speed; they never insert the same identity-hashed
# instance thousands of times after the loop has been compiled.
# parity-tests reason: a traced residual lookup of IdentitySetKey takes the
# key word, so `{x for x in [o]*4000}` keeps one entry per object. The same
# word ABI covers identity, type, bytes, str, int, eq-hashed, mixed, float,
# and tuple keys through set(), update, add, membership, dict store,
# fromkeys, frozenset, set/dict comprehensions, and discard+add.


class Plain:
    pass


class EqHashed:
    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return self.value == other.value

    def __hash__(self):
        return hash(self.value)


def check(case, got, want):
    assert got == want, "%s: %s != %s" % (case, got, want)


plain = [Plain() for _ in range(3)]
kinds = {
    "ident": plain,
    "type": [int, str, Plain],
    "bytes": [b"a", b"b", b"c"],
    "str": ["a", "b", "é"],
    "int": [1, 2, 3],
    "obj": [EqHashed(1), EqHashed(2), EqHashed(3)],
    "mixed": [1, "a", 2.5],
    "float": [1.5, 2.5, 3.5],
    "tuple": [(1,), (2,), (3,)],
}

for name, keys in kinds.items():
    repeated = [keys[i % 3] for i in range(4000)]
    for round_i in range(3):
        case = "%s round %d" % (name, round_i)
        built = set(repeated)
        check("%s set()" % case, len(built), 3)
        updated = set()
        updated.update(iter(repeated))
        check("%s update" % case, len(updated), 3)
        added = set()
        for item in repeated:
            added.add(item)
        check("%s add" % case, len(added), 3)
        found = sum(item in added for item in repeated)
        check("%s in" % case, found, 4000)
        counts = {}
        for item in repeated:
            counts[item] = counts.get(item, 0) + 1
        check("%s dict" % case, len(counts), 3)
        check("%s cnt" % case, sum(counts.values()), 4000)
        fromkeys = dict.fromkeys(repeated)
        check("%s fromkeys" % case, len(fromkeys), 3)
        frozen = frozenset(iter(repeated))
        check("%s frozenset" % case, len(frozen), 3)
        setcomp = {item for item in repeated}
        check("%s setcomp" % case, len(setcomp), 3)
        dictcomp = {item: 1 for item in repeated}
        check("%s dictcomp" % case, len(dictcomp), 3)
        for item in repeated:
            added.discard(item)
            added.add(item)
        check("%s discard" % case, len(added), 3)

print("OK")
