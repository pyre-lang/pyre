# pyre-check: gate=1
# `__alloc__` counts the header of the bytes object that holds the storage, and
# is 0 while there is no storage.
header = b"".__sizeof__()

value = bytearray()
assert value.__alloc__() == 0, value.__alloc__()
allocations = []
for item in range(20):
    value.append(item)
    allocations.append(value.__alloc__() - header)
assert allocations == [1, 2, 3, 4, 5, 6, 7, 8] + [16] * 8 + [25] * 4, allocations

del value[:5]
assert value.__alloc__() - header == 25, value.__alloc__()
value.clear()
assert value.__alloc__() == 0, value.__alloc__()


class Sub(bytearray):
    pass


sub = Sub(b"abc")
assert sub.__alloc__() - header == 3, sub.__alloc__()
assert sub.__sizeof__() == Sub.__basicsize__ + sub.__alloc__(), sub.__sizeof__()

# Taking less than what stays only moves the start; otherwise the rest is copied
# to a storage of its size.
for count, expected in (3, 10), (5, 5), (7, 3):
    value = bytearray(10)
    assert value.take_bytes(count) == bytes(count)
    assert value.__alloc__() - header == expected, (count, value.__alloc__())

# A shrink below half of the storage, or a growth by more than one eighth,
# is exact.
value = bytearray(100)
allocations = []
for size in 50, 49, 55, 56, 90, 0, 3:
    value.resize(size)
    allocations.append(value.__alloc__() and value.__alloc__() - header)
assert allocations == [100, 49, 67, 67, 90, 0, 3], allocations

# The items of an exact list or tuple go to a storage of their number; any other
# iterable is appended item by item.  An item that is no exact int takes the
# same way, so its `__index__` can change the list.
for items, expected in (
    (list(range(10)), 10),
    (tuple(range(10)), 10),
    ([], 0),
    (iter(range(10)), 16),
    ([True] * 10, 16),
):
    value = bytearray(items)
    assert (value.__alloc__() and value.__alloc__() - header) == expected, items


class Appends:
    def __index__(self):
        items.append(7)
        return 5


items = [1, 2]
items += [Appends(), 9]
assert bytearray(items) == bytes([1, 2, 5, 9, 7])
for items in [1, 300], (1, 1 << 70), [-1]:
    try:
        bytearray(items)
    except ValueError as exc:
        assert str(exc) == "byte must be in range(0, 256)", exc
    else:
        raise AssertionError(items)
