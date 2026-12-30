# CPython-suite gap: comprehension tests cannot exercise pyre's FOR_ITER JIT gate.
# parity-tests reason: this guards call-bearing comprehension trace admission.
# pyre-check: pypy-diverges[MemoryError]: pypy3 allocates the list of a comprehension over range(10**13) before the element raises

import random
from operator import itemgetter

# A comprehension whose body calls a user Python function accumulates through
# LIST_APPEND. `randrange` executes `_operator.index` on its bound, and while
# that was booked as a body effect the mid-body walk abort refused the consumed
# item's delivery, the legacy replay resumed at the next iteration, and the
# element was lost. Only lengths are asserted, so the check holds whatever
# values the generator produces.
random.seed(1234)
for trial in range(400):
    size = random.randrange(50)
    data = [random.randrange(25) for _ in range(size)]
    assert len(data) == size, (trial, size, len(data))

# The same shape spelled as a statement loop, and one where the accumulator is
# a local rather than the comprehension's own temporary.
for trial in range(200):
    size = trial % 50
    collected = []
    for _ in range(size):
        collected.append(random.randrange(25))
    assert len(collected) == size, (trial, size, len(collected))


class Payload:
    def __init__(self, value):
        self.value = value


def handled(items):
    out = []
    seen = []
    for index in items:
        try:
            items[index + 100]
        except IndexError:
            out.extend([str(Payload(value * 3 + 1)) for value in range(1)])
        seen.append(len(range(index)))
        out.append(index)
    return len(out), len(seen)


items = [index % 5 for index in range(60)]
for _ in range(400):
    assert handled(items) == (120, 60)

# A guard switching itemgetter from its scalar arm to its internal
# comprehension must retain the item already consumed by FOR_ITER.
single = itemgetter(0)
value = ("B", -260)
for _ in range(20_000):
    single(value)
multiple = itemgetter(1, 0)
for _ in range(20_000):
    assert multiple(value) == (-260, "B")

print("OK")


# A comprehension with one generator and no filter allocates its list for the
# length of an exact builtin container. The size is a hint only: a source of
# another type is never asked for its length, a source that shrinks or an
# element that raises leaves no trace of it, and the list takes any item later.
length_calls = []


class CountedList(list):
    def __len__(self):
        length_calls.append("len")
        return 3


class CountedDict(dict):
    def __len__(self):
        length_calls.append("len")
        return 3


class Hinted:
    def __iter__(self):
        return iter(range(3))

    def __len__(self):
        length_calls.append("len")
        return 5

    def __length_hint__(self):
        length_calls.append("hint")
        return 5


def fail_at_four(value):
    if value == 4:
        raise KeyError(value)
    return value


def sized_comprehensions():
    out = []
    for source in (
        [],
        [1, 2],
        (1, 2.5),
        range(5),
        range(0),
        range(10**30, 10**30 + 2),
        "ab",
        {1: 2},
        CountedList([1, 2]),
        Hinted(),
        CountedDict({1: 2}),
        {1: 2}.keys(),
        {1: 2}.values(),
        {1: 2}.items(),
        CountedDict({1: 2}).items(),
        {3},
        frozenset({3}),
        "\xe9\u20ac",
        b"ab",
        bytearray(b"ab"),
        iter([1, 2]),
    ):
        out.append([x for x in source])
        out.append([str(x) for x in source])
        out.append([x for x in source if x])
        out.append([[y for y in (x, x)] for x in source])
    shrinking = [1, 2, 3]
    out.append([shrinking.pop() for _ in shrinking])
    for length in (6, 10**13, 2**63 - 1, 2**70):
        try:
            [fail_at_four(x) for x in range(length)]
        except KeyError as error:
            out.append(repr(error))
    mixed = [x for x in range(3)]
    mixed.append("s")
    mixed.extend([1.5])
    mixed.insert(0, None)
    out.append(mixed)
    return out


first = sized_comprehensions()
assert first[12:15] == [[0, 1, 2, 3, 4], ["0", "1", "2", "3", "4"], [1, 2, 3, 4]], first
assert first[36:39] == [[0, 1, 2], ["0", "1", "2"], [1, 2]], first
assert first[-6:] == [[3, 2]] + ["KeyError(4)"] * 4 + [[None, 0, 1, 2, "s", 1.5]], first
assert first[56:59] == [[(1, 2)], ["(1, 2)"], [(1, 2)]], first
for _ in range(3000):
    assert sized_comprehensions() == first
assert length_calls == [], length_calls[:4]
