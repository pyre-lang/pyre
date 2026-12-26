# pyre-check: pypy-diverges[ValueError]: `setobject.py descr_isdisjoint` lists the
# operand, `descr_issuperset` and `descr_issubset` build a set from it, so an iterator that
# raises after the deciding element raises there. 3.15 stops at that element
# (set_isdisjoint_impl, set_issuperset_impl, set_issubset_impl), and difference_update removes
# elements as they come (set_difference_update_internal).
#
# CPython-suite gap: test_set passes these methods finite iterables that never
# raise, and does not look at the set after a failed difference_update.
# parity-tests reason: collecting the operand first hangs on an endless
# iterable and drops the removals made before an error.


def counting(log, last):
    for i in range(last):
        log.append(i)
        yield i
    raise ValueError("past the end")


def endless():
    i = 0
    while True:
        yield i
        i += 1


log = []
print({2, 9}.isdisjoint(counting(log, 5)), log)
log = []
print({0, 1}.issuperset(counting(log, 5)), log)
log = []
print({0, 1}.issubset(counting(log, 5)), log)
some = frozenset({0, 1})
print(some.isdisjoint(endless()), some.issuperset(endless()), some.issubset(endless()))

target, log = {0, 1, 7}, []
try:
    target.difference_update(counting(log, 2))
except ValueError as error:
    print(error, sorted(target), log)

names = ("isdisjoint", "issuperset", "issubset", "difference", "difference_update")
for name, operand in [(name, [i, []]) for name in names for i in (5, 6)]:
    try:
        print(name, getattr({5}, name)(operand))
    except TypeError as error:
        print(name, error)


class Colliding:
    compared = 0

    def __hash__(self):
        return 7

    def __eq__(self, other):
        Colliding.compared += 1
        return False


# The lengths alone decide these, so no element is compared.
longer, shorter = {Colliding(), Colliding()}, {Colliding()}
Colliding.compared = 0
print(longer.issubset(shorter), shorter.issuperset(longer), Colliding.compared)


def hot(rounds):
    total = 0
    for i in range(rounds):
        target = {i, i + 1, i + 2}
        total += target.isdisjoint([i + 5, i + 2, i]) + target.issuperset([i, i + 1])
        total += target.issubset([i, i + 1, i + 2, i + 3])
        target.difference_update([i, i + 9])
        total += len(target)
    return total


print(hot(3000))
print("OK")
