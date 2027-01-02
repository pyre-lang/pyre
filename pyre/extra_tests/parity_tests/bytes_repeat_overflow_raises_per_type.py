# CPython-suite gap: test_bytes.test_repeat accepts either OverflowError or
# MemoryError for `b * sys.maxsize` and `b *= sys.maxsize` ("Shouldn't bytes
# and bytearray agree on what to raise?"), so it cannot tell the two apart.
# parity-tests reason: bytes repeat checks the product before the elidable
# ll_str_mul and raises OverflowError; bytearray repeat follows rlist.py
# ll_mul / ll_inplace_mul and raises MemoryError, in place or not.
# pyre-check: pypy-diverges[AssertionError]: rstr.py ll_str_mul turns the ovfcheck into
# MemoryError, so pypy3 raises MemoryError for `bytes * sys.maxsize` as well.
#
# text_and_byte_methods_in_a_compiled_loop:
# no suite test runs these methods hot enough to compile, and the suite checks
# neither the identity of an unchanged result nor the order in which an argument
# error and a held buffer export are reported.
# pins the traced bodies of the `str`, `bytes` and `bytearray` methods: the wrap of
# a cut or padded block, the fill argument, `join` over a subclass that overrides
# `__iter__`, and the export check of a bytearray resize.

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


def text_and_byte_methods_in_a_compiled_loop():
    class Text(str):
        pass

    class Raw(bytes):
        pass

    class Pieces(list):
        def __iter__(self):
            return iter([self[1], self[0]])

    class PieceTuple(tuple):
        def __iter__(self):
            return iter([self[1], self[0]])

    a, wide, sub = "a,b,c", "\u00e9,b,\u00fc", Text(" a,b ")
    b, rawsub, ba = b"a,b,c", Raw(b" a,b "), bytearray(b" a,b ")
    cases = [
        (lambda: (a.strip("ac"), wide.strip("\u00e9"), sub.strip()), (",b,", ",b,\u00fc", "a,b")),
        (lambda: "\x1f x\u2003".strip(), "x"),
        (lambda: (a.partition(","), wide.rpartition(",")), (("a", ",", "b,c"), ("\u00e9,b", ",", "\u00fc"))),
        (lambda: (a.partition("q"), a.rpartition("q")), ((a, "", ""), ("", "", a))),
        (lambda: (a.removeprefix("a,"), wide.removesuffix("\u00fc")), ("b,c", "\u00e9,b,")),
        (lambda: (a.replace(",", "\u00e9"), wide.replace("\u00e9", "")), ("a\u00e9b\u00e9c", ",b,\u00fc")),
        (lambda: (a.replace("", "-", 2), a.replace(",", "", 1)), ("-a-,b,c", "ab,c")),
        (lambda: (a.center(8, "*"), wide.ljust(7), a.rjust(7, "\u00e9")), ("*a,b,c**", "\u00e9,b,\u00fc  ", "\u00e9\u00e9a,b,c")),
        (lambda: ("-12".zfill(5), "+\u00e9".zfill(4), "".zfill(2)), ("-0012", "+00\u00e9", "00")),
        (lambda: (a.upper(), wide.upper(), "ABC".lower(), "\u00dfx".title()), ("A,B,C", "\u00c9,B,\u00dc", "abc", "Ssx")),
        (lambda: (",".join(["x", "y"]), ",".join(Pieces("xy")), ",".join(PieceTuple("xy"))), ("x,y", "y,x", "y,x")),
        (lambda: (a.split(","), wide.rsplit(",", 1), sub.split()), (["a", "b", "c"], ["\u00e9,b", "\u00fc"], ["a,b"])),
        (lambda: (b.strip(b"ac"), rawsub.strip(), ba.strip(), b"\x1f x\x0b".strip()), (b",b,", b"a,b", b"a,b", b"\x1f x")),
        (lambda: (b.partition(b","), ba.rpartition(b",")), ((b"a", b",", b"b,c"), (b" a", b",", b"b "))),
        (lambda: (b.find(b","), b.rfind(b",", 0, -2), b.count(b",", 2), b.find(b"", 9), b.index(98)), (1, 1, 1, -1, 2)),
        (lambda: (b.startswith(b"b", 2), b.endswith(b"b", 0, 3), b.startswith(b"", 6), b.endswith((b"x", b"c"))), (True, True, False, True)),
        (lambda: (b.replace(b",", b"--"), ba.replace(b" ", b"")), (b"a--b--c", b"a,b")),
        (lambda: (b.center(8, b"*"), b.ljust(7, bytearray(b"-")), ba.rjust(7), b"-1".zfill(4)), (b"*a,b,c**", b"a,b,c--", b"   a,b ", b"-001")),
        (lambda: (b.removeprefix(b"a,"), b.removesuffix(b",c"), rawsub.removeprefix(b"")), (b"b,c", b"a,b", b" a,b ")),
        (lambda: (b",".join([b"x", b"y"]), b",".join([b"x", bytearray(b"y")]), b",".join(Pieces([b"x", b"y"]))), (b"x,y", b"x,y", b"y,x")),
        (lambda: (b.upper(), b"ABC".lower(), b.hex(), b.hex(":", 2)), (b"A,B,C", b"abc", "612c622c63", "61:2c62:2c63")),
        (lambda: (b.decode(), b"\xc3\xa9".decode("utf-8"), b"\xff".decode("utf-8", "replace")), (a, "\u00e9", "\ufffd")),
        (lambda: ("\u00e9".join(["x", "y", "z"]), "\u00e9".join(["xy"]), ",".join([]), "-".join("xyz")), ("x\u00e9y\u00e9z", "xy", "", "x-y-z")),
        (lambda: ("-".join({"x"}), "-".join(("x", "\u00e9")), "-".join(["\u00e9", "y"]), "".join(iter("xy"))), ("x", "x-\u00e9", "\u00e9-y", "xy")),
        (lambda: (b"".join([b"x", b"yz"]), b"--".join([b"x"]), b",".join([]), b"-".join((b"x", rawsub))), (b"xyz", b"x", b"", b"x- a,b ")),
        (lambda: (b.find(b"b,"), b.rfind(b"b,"), b.rfind(b","), b.rfind(b"q"), b.rfind(b"", 1, 3), b.count(b",c"), b.count(b"")), (2, 2, 3, -1, 3, 1, 6)),
        (lambda: (wide.replace("", "-"), wide.replace("", "-", 3), a.replace("b,", "xyz"), "aaa".replace("aa", "b"), "aaa".replace("a", "", 2)), ("-\u00e9-,-b-,-\u00fc-", "-\u00e9-,-b,\u00fc", "a,xyzc", "ba", "a")),
        (lambda: (b.replace(b"", b"-"), b.replace(b"", b"-", 2), b"\xc3\xa9".replace(b"", b"."), b.replace(b"b,", b""), b.replace(b",", b";", 1)), (b"-a-,-b-,-c-", b"-a-,b,c", b".\xc3.\xa9.", b"a,c", b"a;b,c")),
        (lambda: [(c.isdigit(), c.isdecimal(), c.isnumeric(), c.isalpha(), c.isalnum(), c.isspace()) for c in ("5", "\u00b2", "\u00bd", "\u00e9", "\u2003", "\ud800", "")], [(True, True, True, False, True, False), (True, False, True, False, True, False), (False, False, True, False, True, False), (False, False, False, True, True, False), (False, False, False, False, False, True), (False,) * 6, (False,) * 6]),
        (lambda: ("12".isdigit(), "1a".isdigit(), "\u00e9b".isalpha(), " \u2003".isspace(), "a ".isalnum()), (True, False, True, True, False)),
        (lambda: [(c.isdigit(), c.isalpha(), c.isalnum(), c.isspace(), c.isupper(), c.islower()) for c in (b"5", b"Z", b"z", b"\x0b", b"\x1f", b"\xe9", b"", bytearray(b"Q"))], [(True, False, True, False, False, False), (False, True, True, False, True, False), (False, True, True, False, False, True), (False, False, False, True, False, False), (False,) * 6, (False,) * 6, (False,) * 6, (False, True, True, False, True, False)]),
    ]
    for index, (fn, expected) in enumerate(cases):
        for _ in range(2500):
            got = fn()
            if got != expected:
                raise AssertionError((index, got, expected))
        assert repr(got) == repr(expected) or index in (12, 13, 16, 17), (index, got, expected)

    # An unchanged exact receiver is the result; a subclass gives the base type.
    for _ in range(2500):
        assert a.strip() is a and a.center(2) is a and a.removeprefix("") is a
        assert b.strip() is b and b.ljust(2) is b and b.removeprefix(b"") is b and b.zfill(1) is b
        assert a.expandtabs() is a and a.replace(a, a) is a
        assert b.translate(None) is b and b.translate(None, b"q") is b and rawsub.translate(None) is not rawsub
        assert type(sub.center(2)) is str and type(rawsub.ljust(2)) is bytes
        assert ba.ljust(2) is not ba and ba.strip(b"q") is not ba

    for fn, message in [
        (lambda: "ab".center(5, "--"), "The fill character must be exactly one character long"),
        (lambda: "ab".ljust(1, b"-"), "The fill character must be a unicode character, not bytes"),
        (lambda: b"ab".rjust(5, b"--"), "rjust(): argument 2 must be a byte string of length 1, not a bytes object of length 2"),
        (lambda: b"ab".center(5, Raw(b"--")), "center(): argument 2 must be a byte string of length 1, not a bytes object of length 2"),
        (lambda: b"ab".center(1, "-"), "center() argument 2 must be a byte string of length 1, not str"),
        (lambda: "ab".upper(1), "str.upper() takes no arguments (1 given)"),
    ]:
        try:
            fn()
        except TypeError as e:
            assert str(e) == message, (str(e), message)
        else:
            raise AssertionError(message)

    for fn in [
        lambda: "ab".center(2**80), lambda: "ab".replace("a", "b", 2**80), lambda: b"ab".zfill(-(2**80)),
        lambda: b"ab".replace(b"a", b"b", 2**80), lambda: bytearray(b"ab").pop(2**80),
    ]:
        try:
            fn()
        except OverflowError as e:
            assert str(e) == "Python int too large to convert to C ssize_t", str(e)
        else:
            raise AssertionError("OverflowError expected")

    # An error of the iterator is raised before the first item is checked.
    def failing(item):
        yield item
        raise KeyError(item)

    for sep in ("-", b"-"):
        try:
            sep.join(failing(1))
        except KeyError:
            pass
        else:
            raise AssertionError(sep)

    # The arguments of a bytearray method are converted before the resize that a
    # live export refuses.
    held = bytearray(b"ab")
    with memoryview(held):
        for fn, error in [
            (lambda: held.append("x"), TypeError),
            (lambda: held.append(256), ValueError),
            (lambda: held.append(1), BufferError),
            (lambda: held.insert(None, 1), TypeError),
            (lambda: held.insert(0, 1), BufferError),
            (lambda: held.remove(120), ValueError),
            (lambda: held.remove(97), BufferError),
            (lambda: held.pop(9), IndexError),
            (lambda: held.pop(), BufferError),
            (lambda: held.clear(), BufferError),
        ]:
            try:
                fn()
            except (TypeError, ValueError, IndexError, BufferError) as e:
                assert type(e) is error, (type(e), error)
            else:
                raise AssertionError(error)
        assert held == b"ab"

    def mutate(rounds):
        data = bytearray()
        total = 0
        for i in range(rounds):
            data.append(i & 127)
            data.insert(0, 200)
            data.extend(b"xy")
            data.remove(200)
            total += data.pop() + data.pop(0)
            data.reverse()
        return total, len(data), bytes(data[:3])

    assert mutate(3000) == (722880, 3000, b'x75'), mutate(3000)


text_and_byte_methods_in_a_compiled_loop()
print("OK")
