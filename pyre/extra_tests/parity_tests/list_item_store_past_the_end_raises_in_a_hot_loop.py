# CPython-suite gap: `list_tests.test_setitem` stores past the end once, from
# interpreted code; no test compiles the store first and leaves the range later.
#
# parity-tests reason: a compiled `items[i] = v` guards the index against the
# length. When that guard fails, execution continues inside the list's own
# store, and the IndexError has to come out of there.
#
# pyre-check: pypy-diverges[AssertionError]: pypy3 3.11 reports "list index out
# of range" for the store; this pins "list assignment index out of range".

MESSAGE = "list assignment index out of range"


def store(items, indices, value):
    misses = 0
    message = None
    a, b, c = 3, 5, 7
    total = 0
    for i in indices:
        try:
            items[i] = value
        except IndexError as e:
            misses += 1
            message = str(e)
            assert message == MESSAGE, message
        total += a + b * c + i
    return misses, message, total, a, b, c


HOT = [k % 10 for k in range(5000)]

for make in (
    lambda: [0] * 10,
    lambda: [1.5] * 10,
    lambda: ["a", None] * 5,
    lambda: list(range(10)),
):
    items = make()
    value = items[0]
    expected = 5000 * (3 + 5 * 7) + sum(HOT)
    assert store(items, HOT, value) == (0, None, expected, 3, 5, 7)
    assert items == [value] * 10
    for outside in (10, -11, 1000):
        indices = HOT[:]
        for p in range(2000, 5000, 3):
            indices[p] = outside
        items = make()
        expected = 5000 * (3 + 5 * 7) + sum(indices)
        result = store(items, indices, value)
        assert result == (1000, MESSAGE, expected, 3, 5, 7), result
        assert items == [value] * 10


def fill(items, value):
    i = 0
    while True:
        items[i] = value
        i += 1


for size in (3000, 3001, 5000):
    items = [0] * size
    try:
        fill(items, 4)
    except IndexError as e:
        assert str(e) == MESSAGE, e
    assert items == [4] * size

print("OK")
