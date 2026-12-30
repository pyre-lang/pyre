# pyre-check: max-pypy-ratio=40
# In-place list repeat (`list *= n`) and concatenation (`list += x`) parity.
# CPython and PyPy both mutate the list in place (listobject descr_inplace_mul,
# descr_inplace_add), so the list object identity is preserved; only `*` and `+`
# produce a fresh list.  check.py's oracle is PyPy, which agrees with CPython
# here.


def drive():
    out = []

    # `*=` repeats in place: same object, repeated contents.
    x = [1, 2]
    y = x
    x *= 3
    out.append(("repeat", x, x is y))

    # `*= 0` empties in place.
    z = [9, 8, 7]
    zid = z
    z *= 0
    out.append(("zero", z, z is zid))

    # A negative count empties in place too.
    n = [1, 2, 3]
    nid = n
    n *= -4
    out.append(("negative", n, n is nid))

    # `*= 1` is a no-op that keeps identity and contents.
    o = [5, 6]
    oid = o
    o *= 1
    out.append(("one", o, o is oid))

    # The repeat is observable through an alias.
    a = [0]
    b = a
    a *= 4
    out.append(("alias", b))

    # `__imul__` is exposed on the list type.
    out.append(("has_imul", hasattr([1], "__imul__")))

    # `*= n` accepts any object with __index__, not just int/long.
    class Count:
        def __index__(self):
            return 3

    ix = [7]
    ix_id = ix
    ix *= Count()
    out.append(("index_obj", ix, ix is ix_id))

    # Drive a hot loop so a compiled trace exercises the in-place repeat.
    total = 0
    k = 0
    while k < 480000:
        h = [k, k + 1]
        h *= 3
        total += len(h)
        k += 1
    out.append(("hot", total))

    # One loop per storage strategy; the range switches to the integer one.
    for name, base in (
        ("float", [1.5, 2.5]),
        ("str", ["a", "b"]),
        ("bytes", [b"a", b"b"]),
        ("object", [None, (1,)]),
        ("range", list(range(3))),
    ):
        total = 0
        k = 0
        while k < 5000:
            h = base.copy()
            alias = h
            h *= 3
            if h is alias:
                total += len(h)
            k += 1
        out.append((name, total, h, base))

    # A length no list can have leaves the list alone.  The type is not
    # printed: `1 << 62` is an index on a 64-bit host only.
    for count in (1 << 62, 1 << 70):
        big = [1, 2]
        try:
            big *= count
        except (MemoryError, OverflowError):
            out.append(("too_long", big))

    return out


for row in drive():
    print(row)


# In-place list concatenation (`list += iterable`).  listobject.py
# descr_inplace_add extends the list and returns it, so an alias sees the new
# items and a rejected operand leaves the list alone.
def drive_iadd():
    out = []

    # The donor can be the list itself or any iterable.
    x = [1, 2]
    y = x
    x += x
    x += (3,)
    x += range(4, 6)
    x += (c for c in "ab")
    out.append(("iadd", y, x is y))

    try:
        x += 1
    except TypeError as e:
        out.append(("not_iterable", str(e), x is y, len(y)))
    try:
        list.__iadd__((), [])
    except TypeError:
        out.append(("receiver", "TypeError"))

    # One loop per storage strategy; the last pair mixes two of them.
    for name, base, donor in (
        ("int", [1, 2, 3], [4, 5, 6]),
        ("float", [1.5, 2.5], [3.5]),
        ("str", ["a", "b"], ["c"]),
        ("object", [None, (1,)], [(2,)]),
        ("int_str", [1, 2], ["x"]),
    ):
        total = 0
        k = 0
        while k < 5000:
            h = base.copy()
            alias = h
            h += donor
            if h is alias:
                total += len(h)
            k += 1
        out.append((name, total, h, base))
    return out


for row in drive_iadd():
    print(row)
