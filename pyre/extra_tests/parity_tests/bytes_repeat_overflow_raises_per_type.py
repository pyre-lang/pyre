# CPython-suite gap: test_bytes.test_repeat accepts either OverflowError or
# MemoryError for `b * sys.maxsize` and `b *= sys.maxsize` ("Shouldn't bytes
# and bytearray agree on what to raise?"), so it cannot tell the two apart.
# parity-tests reason: bytes repeat checks the product before the elidable
# ll_str_mul and raises OverflowError; bytearray repeat follows rlist.py
# ll_mul / ll_inplace_mul and raises MemoryError, in place or not.
# pyre-check: pypy-diverges[AssertionError]: rstr.py ll_str_mul turns the ovfcheck into
# MemoryError, so pypy3 raises MemoryError for `bytes * sys.maxsize` as well.

"""bytes and bytearray repetition raise their own error for an oversized product."""

import sys


def raised(fn):
    try:
        fn()
    except (OverflowError, MemoryError) as e:
        return type(e).__name__, str(e)
    return None


def imul(v, n):
    v *= n


# descr_mul's branches: empty, the operand itself, one byte, several bytes.
b = b"ab"
assert b * 0 == b"" and b * -3 == b"", (b * 0, b * -3)
assert b * 1 is b
assert b"x" * 5 == b"xxxxx", b"x" * 5
assert b * 3 == b"ababab", b * 3

result = raised(lambda: b"ab" * sys.maxsize)
assert result == ("OverflowError", "repeated bytes are too long"), result
result = raised(lambda: imul(b"ab", sys.maxsize))
assert result == ("OverflowError", "repeated bytes are too long"), result
# Fits a Py_ssize_t but cannot be allocated.
result = raised(lambda: b"ab" * (sys.maxsize // 2))
assert result is not None and result[0] == "MemoryError", result


# One byte repeats through ll_char_mul. The caught MemoryError must not stay
# pending for the operations after it, traced or not.
def caught_then_continue(one, two, rounds):
    caught = 0
    for i in range(rounds):
        try:
            if i & 1:
                one * sys.maxsize
            else:
                two * (sys.maxsize // 2)
        except MemoryError:
            caught += 1
        assert (two * 3)[1:4] == b"bab"
        assert two + one == b"aba"
        assert str(i) + "x" == f"{i}x"
    return caught


assert caught_then_continue(b"a", b"ab", 5000) == 5000

for n in (sys.maxsize, sys.maxsize // 2):
    result = raised(lambda: bytearray(b"ab") * n)
    assert result is not None and result[0] == "MemoryError", (n, result)
    ba = bytearray(b"ab")
    result = raised(lambda: imul(ba, n))
    assert result is not None and result[0] == "MemoryError", (n, result)
    assert ba == bytearray(b"ab"), ba


# `list *= n` resizes the list, which reserves more slots than it fills;
# `list * n` makes a list with exactly the slots it needs.
def slots(items):
    return (items.__sizeof__() - [].__sizeof__()) // tuple.__itemsize__


def repeated(base, n, times):
    for _ in range(times):
        items = base[:]
        items *= n
    return items, base * n


for base in (
    [1, 2, 3],
    [1.5, 2.5, 3.5],
    ["a", "b", "c"],
    [b"a", b"b", b"c"],
    [None, (), 1],
    list(range(3)),
    [],
):
    for n in (-1, 0, 1, 2, 3, 40):
        items, fresh = repeated(base, n, 1500)
        assert items == fresh == [x for _ in range(n) for x in base], (base, n)
        print(n, len(items), slots(items), slots(fresh))

# A count without `__index__` is a TypeError of the method itself.
for count in ("a", 1.5, None):
    try:
        print([1].__imul__(count))
    except TypeError as e:
        print(e)

print("OK")
