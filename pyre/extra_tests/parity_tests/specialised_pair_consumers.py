# CPython-suite gap: tuple consumers do not cover PyPy specialised-pair layouts.
# parity-tests reason: this targets PyPy/pyre pair storage, JIT guards, and consumers.

"""Index, unpack, compare, and materialize every specialised pair shape."""

BIG = (1 << 4095) + (1 << 2001) + 0x123456789
N = 3000


class Index:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


class Pair(tuple):
    def __len__(self):
        return 99

    def __getitem__(self, index):
        return 7


def produced_pairs():
    """One consumer site alternates ii, oo-long, oo-float, and mixed pairs."""
    checksum = 0
    for i in range(N):
        kind = i & 3
        if kind == 0:
            pair = divmod(i + 7919, 97)
        elif kind == 1:
            pair = divmod(BIG + i, (1 << 755) + 0xABCDEF)
        elif kind == 2:
            pair = (i + 0.5, i + 1.5)
        else:
            pair = (i, "x")
        first, second = pair
        assert len(pair) == 2
        assert pair[0] is first and pair[-1] is second
        checksum ^= int(first) & 0xFFFF
        checksum ^= (int(second) if not isinstance(second, str) else len(second)) & 0xFFFF
    return checksum


def index_guards():
    checksum = 0
    keys = (0, 1, -1, -2, True, False, Index(0), Index(1))
    for i in range(N):
        pair = (i, i * 7 + 3)
        checksum ^= pair[keys[i & 7]]
        assert pair[:] == pair and pair[0:1] == (i,)
        try:
            pair[2]
        except IndexError:
            pass
        else:
            raise AssertionError("pair[2] did not raise")
    return checksum


def other_consumers():
    ii = (11, 22)
    oo = ("ab", "cd")
    ff = (1.5, 2.5)
    nested = ((1, 2), (3, 4))
    for _ in range(N):
        assert ii == (11, 22) and ii < (11, 23)
        assert 11 in ii and 33 not in ii and "ab" in oo
        assert ff <= (1.5, 2.5)
        a, b = nested
        assert a[1] == 2 and b[0] == 3
        odd = Pair(ii)
        assert len(odd) == 99 and odd[0] == 7


def identity():
    x = float("0.125")
    y = float("0.25")
    assert x is not y
    same = (x, x)
    distinct = (x, y)
    assert same[0] is x and same[1] is x and same[0] is same[1]
    assert distinct[0] is x and distinct[1] is y and distinct[0] is not distinct[1]


def one_tuple_class():
    """The pair layouts share `tuple`'s class instead of adding classes."""
    named_tuple = [c for c in object.__subclasses__() if c.__name__ == "tuple"]
    assert named_tuple == [tuple], named_tuple
    for i in range(N):
        kind = i & 3
        if kind == 0:
            pair = (i, i + 1)
        elif kind == 1:
            pair = (i + 0.5, i + 1.5)
        elif kind == 2:
            pair = (i, "x")
        else:
            pair = Pair((i, i + 1))
        expected = Pair if kind == 3 else tuple
        assert type(pair) is expected and pair.__class__ is expected


class Named(tuple):
    pass


class Swapped(tuple):
    def __iter__(self):
        return iter(("swapped", len(self)))


def unpack_two(value):
    """One UNPACK_SEQUENCE site for every receiver shape below."""
    first, second = value
    return first, second


def unpack_sources():
    """The site is compiled for int pairs, then the shape and the length move."""
    for i in range(N):
        assert unpack_two((i, i + 1)) == (i, i + 1)
    kept = [object(), object()]
    for value in (
        (0.5, 1.5),
        tuple(kept),
        Named(kept),
        kept,
        iter(kept),
        "ab",
        {"a": 1, "b": 2},
        (x for x in kept),
    ):
        expected = list("ab") if isinstance(value, (str, dict)) else kept
        if value == (0.5, 1.5):
            expected = value
        for _ in range(3):
            first, second = unpack_two(value)
            assert first is expected[0] and second is expected[1]
            if not isinstance(value, (tuple, list, str, dict)):
                break
    for _ in range(N):
        assert unpack_two(Swapped(kept)) == ("swapped", 2)
        assert unpack_two(Swapped((1, 2, 3))) == ("swapped", 3)
    short = "not enough values to unpack (expected 2, got %d)"
    for value, message in (
        ((), short % 0),
        ((1,), short % 1),
        (Named((1,)), short % 1),
        ([1], short % 1),
        (iter([1]), short % 1),
        ((1, 2, 3), "too many values to unpack (expected 2"),
        (Named((1, 2, 3)), "too many values to unpack (expected 2"),
        ([1, 2, 3], "too many values to unpack (expected 2"),
        (iter([1, 2, 3]), "too many values to unpack (expected 2"),
    ):
        try:
            unpack_two(value)
        except ValueError as e:
            assert str(e).startswith(message), (value, e)
        else:
            raise AssertionError("unpacked %r" % (value,))
    for value in (5, None, object()):
        try:
            unpack_two(value)
        except TypeError as e:
            assert str(e).startswith("cannot unpack non-iterable "), e
        else:
            raise AssertionError("unpacked %r" % (value,))


class Yielding:
    def __init__(self, *items):
        self.items = items

    def __iter__(self):
        for item in self.items:
            yield item


def unpack_fresh_iterators():
    """The iterator is born in the loop that drains it."""
    total = 0
    for i in range(N):
        a, b = Yielding(i, 1)
        c, d = map(abs, (-i, b))
        e, f = [c, d]
        assert a == c == e == i and b == d == f == 1
        try:
            a, b = Yielding(*range(i % 4))
            total += b
        except ValueError:
            total += 10
    assert total == N // 4 * (1 + 10 * 3), total


def unpack_lengths():
    """Tuples of each arity, unpacked in the loop that built them."""
    total = 0
    for i in range(N):
        () = ()
        (a,) = (i,)
        b, c, d = i, i + 1.5, str(i)
        e, f, g, h = (i, a, b, c)
        assert a == b == e == f == g == i and h is c and d == str(i)
        try:
            a, b = (i, i, i) if i % 100 == 99 else (i, i + 1)
            total += b - a
        except ValueError:
            total += 1000
    assert total == N - N // 100 + 1000 * (N // 100)


def starred():
    """UNPACK_EX splits every receiver shape the same way."""
    for i in range(N):
        a, *b = (i, i + 1)
        assert a == i and b == [i + 1]
        *a, b = [i, i + 1, i + 2]
        assert a == [i, i + 1] and b == i + 2
        a, *b, c = Named((i, i * 2))
        assert a == i and b == [] and c == i * 2
        a, b, *c, d = Swapped("xyz"), i, *range(3)
        assert len(a) == 3 and b == i and c == [0, 1] and d == 2
        a, *b = Swapped((i, i, i))
        assert a == "swapped" and b == [3]
        *a, b = SwappedList([i])
        assert a == ["swapped"] and b == 1


class SwappedList(list):
    def __iter__(self):
        return iter(("swapped", len(self)))


class Hinted:
    def __init__(self, hint):
        self.hint = hint
        self.asked = 0
        self.left = 3

    def __iter__(self):
        return self

    def __next__(self):
        if not self.left:
            raise StopIteration
        self.left -= 1
        return self.left

    def __length_hint__(self):
        self.asked += 1
        return self.hint()


def starred_length_hint():
    """UNPACK_EX sizes its list by the hint; UNPACK_SEQUENCE never asks."""
    source = Hinted(lambda: 3)
    a, *b = source
    assert a == 2 and b == [1, 0] and source.asked == 1
    source = Hinted(lambda: 3)
    a, b, c = source
    assert (a, b, c) == (2, 1, 0) and source.asked == 0
    source = Hinted(lambda: 1 // 0)
    try:
        a, *b = source
    except ZeroDivisionError:
        pass
    else:
        raise AssertionError("the hint did not raise")


class Saver:
    """A pair built for a call argument is looked up by its type there."""

    def __init__(self):
        self.memo = {}

    def save(self, obj):
        if self.memo.get(id(obj)) is not None:
            return
        t = type(obj)
        f = self.dispatch.get(t)
        assert f is not None, (t, t is type(obj))
        f(self, obj)

    def save_reduce(self, func, args, obj=None):
        self.save(func)
        self.save(args)

    def save_bytes(self, obj):
        if not obj:
            self.save_reduce(bytes, (), obj=obj)
        else:
            self.save_reduce(len, (str(obj, "latin1"), "latin1"), obj=obj)

    def save_tuple(self, obj):
        for item in obj:
            self.save(item)

    def save_atom(self, obj):
        pass

    dispatch = {
        bytes: save_bytes,
        tuple: save_tuple,
        str: save_atom,
        type: save_atom,
        type(len): save_atom,
    }


def pair_type_dispatch():
    for _ in range(N):
        for s in (b"", b"xyz", b"xyz" * 100):
            Saver().save((s, s))
            Saver().save((bytes(s), (s, "x")))


class Stops(ValueError, StopIteration):
    pass


class Raising:
    def __init__(self, error):
        self.error = error
        self.left = 1

    def __iter__(self):
        return self

    def __next__(self):
        if self.left:
            self.left = 0
            return 1
        raise self.error


def unpack_named_handler(source):
    """The handler cannot raise, so its `del error` cleanup is unreachable."""
    try:
        a, b = source
    except ValueError as error:
        return 1
    except KeyError as error:
        return 3
    return a + b


def empty_try():
    try:
        pass
    except ValueError:
        return 1
    return 2


def unpack_in_named_handler():
    total = 0
    for i in range(N):
        total += unpack_named_handler(iter((i, 2)))
        total += unpack_named_handler(zip((i,), (1,)) if i % 5 == 0 else iter((1, 2)))
        total += unpack_named_handler(map(int, ("1", "2" if i % 3 else "x")))
        total += unpack_named_handler(Raising(KeyError() if i % 2 else Stops()))
        total += empty_try()
    return total


def expected_in_named_handler():
    total = 0
    for i in range(N):
        total += i + 2
        total += 1 if i % 5 == 0 else 3
        total += 3 if i % 3 else 1
        total += 3 if i % 2 else 1
        total += 2
    return total


class LtOnly:
    """`eq` is by identity; `<` allocates and counts its calls."""

    calls = 0

    def __init__(self, value):
        self.value = value

    def __lt__(self, other):
        LtOnly.calls += 1
        return [self.value, "x" * 20] < [other.value, "y"]


class RaisingEq:
    def __eq__(self, other):
        raise ZeroDivisionError("eq")


def orderings():
    """`_compare_tuples` over every pair of layouts, and as a sort key that
    wraps the slots of an ii / ff pair on each comparison."""
    nan = float("nan")
    pairs = [
        (1000, 2000), (1000, 2001), (1000.0, 2000.0), (1000.0, 2000.5),
        (1000, 2000.0), (1000, True), (1000,), (1000, 2000, 0), (), (BIG, 1000),
        (nan, 1.0), (nan, 2.0), (-0.0, 1.0), (0.0, 1.0), Pair((1000, 2000)),
    ]
    bits = []
    for a in pairs:
        for b in pairs:
            bits.append("".join("01"[r] for r in (a < b, a <= b, a > b, a >= b, a == b, a != b)))
    print(" ".join(bits))

    n = 20000
    ints = [(i * 7919 % 1009 + 1000, i + 1000) for i in range(n)]
    ints.sort()
    assert ints == sorted(ints, key=lambda p: p[0] * 1000000 + p[1])
    assert all(ints[i] < ints[i + 1] for i in range(n - 1))
    floats = [(i * 7919 % 1009 + 0.5, i + 0.25) for i in range(n)]
    floats.sort(reverse=True)
    assert all(floats[i] > floats[i + 1] for i in range(n - 1))
    objects = [(LtOnly(i * 7919 % 2003), i) for i in range(2003)]
    objects.sort()
    assert [p[0].value for p in objects] == list(range(2003))
    assert LtOnly.calls > 2003
    for bad in ((RaisingEq(), 1), (RaisingEq(), 1, 2)):
        try:
            bad < (3, 4)
        except ZeroDivisionError as error:
            assert str(error) == "eq"
        else:
            raise AssertionError("eq did not raise")
    try:
        (1000, "a") < (1000, 5)
    except TypeError as error:
        print(error)


class Truth:
    def __init__(self, value):
        self.value = value

    def __bool__(self):
        Counted.calls["bool"] += 1
        return self.value


class Counted:
    """Every comparison is counted, so a call run twice or skipped shows."""

    calls = {"eq": 0, "lt": 0, "gt": 0, "bool": 0}

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        Counted.calls["eq"] += 1
        if self.value == 777:
            raise ValueError("eq")
        same = self.value == other.value
        return Truth(same) if self.value % 3 == 0 else same

    def __lt__(self, other):
        Counted.calls["lt"] += 1
        if self.value == 1500:
            raise KeyError("lt")
        return self.value < other.value

    def __gt__(self, other):
        Counted.calls["gt"] += 1
        return "yes" if self.value > other.value else ""


def orderings_in_hot_loop(make, fixed):
    total = errors = 0
    for i in range(3000):
        pair = make(i)
        try:
            if pair < fixed:
                total += 1
            if pair > fixed:
                total += 10
            if (i % 7, pair) <= (3, fixed):
                total += 100
        except (ValueError, KeyError, TypeError) as error:
            errors += 1
            total += len(str(error))
    print(total, errors, Counted.calls)


produced_pairs()
index_guards()
assert unpack_in_named_handler() == expected_in_named_handler()
unpack_sources()
unpack_fresh_iterators()
unpack_lengths()
starred()
starred_length_hint()
other_consumers()
one_tuple_class()
pair_type_dispatch()
for _ in range(N):
    identity()
orderings()
orderings_in_hot_loop(lambda i: (Counted(i), i), (Counted(1000), 5))
orderings_in_hot_loop(lambda i: (i % 3, Counted(i % 50)), (1, Counted(25)))
orderings_in_hot_loop(lambda i: (Counted(i % 5), Counted(i % 11), i), (Counted(2), Counted(4), 1500))
orderings_in_hot_loop(lambda i: (i, "x") if i % 500 else ("s", i), (1000, "x"))
orderings_in_hot_loop(lambda i: (i % 4, i * 1.5), (2, float("nan")))
orderings_in_hot_loop(lambda i: ((i % 3, (i % 5, Counted(i % 9))), 1), ((1, (2, Counted(4))), 0))
orderings_in_hot_loop(lambda i: tuple(range(i % 14)), (0, 1, 2, 3, 4, 5, 6))
print("OK")
