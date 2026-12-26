# pyre-check: pypy-diverges[AssertionError]: pypy3 accepts a tuple subclass as
# `__match_args__` and a str subclass inside it, and quotes the type name.
# CPython-suite gap: test_patma checks the exception types of these errors, not
# their messages, and has no attribute name with a lone surrogate.
# parity-tests reason: pins which `__match_args__` values MATCH_CLASS accepts
# and what its errors say, cold and in a traced loop.
"""A class pattern takes an exact tuple of exact strings from __match_args__."""


class TupleSub(tuple):
    pass


class StrSub(str):
    pass


def one(subject, C):
    match subject:
        case C(a):
            return a
    return "no match"


def two(subject, C):
    match subject:
        case C(a, b):
            return a, b
    return "no match"


def bare(subject, C):
    match subject:
        case C():
            return "matched"
    return "no match"


def make(match_args, **attributes):
    cls = type("C", (), {"__match_args__": match_args})
    subject = cls()
    for name, value in attributes.items():
        setattr(subject, name, value)
    return subject, cls


def result(function, subject, cls):
    try:
        return function(subject, cls)
    except TypeError as e:
        return str(e)


surrogate = "\udc80"
with_surrogate = make((surrogate,), **{surrogate: 7})
twice_surrogate = make((surrogate, surrogate), **{surrogate: 7})
quoted = make(("it's", "it's"), **{"it's": 5})
subclassed = make(TupleSub(("x",)), x=1)
string_subclass = make((StrSub("x"),), x=1)
number = make((3,))
a_list = make(["x"], x=1)
missing = make(("x",))

for _ in range(300):
    assert result(one, *with_surrogate) == 7
    assert result(one, *missing) == "no match"
    assert result(one, 5, int) == 5

    got = result(two, *twice_surrogate)
    assert got == "C() got multiple sub-patterns for attribute '\\udc80'", ascii(got)
    got = result(two, *quoted)
    assert got == 'C() got multiple sub-patterns for attribute "it\'s"', got
    got = result(one, *subclassed)
    assert got == "C.__match_args__ must be a tuple (got TupleSub)", got
    got = result(one, *a_list)
    assert got == "C.__match_args__ must be a tuple (got list)", got
    got = result(one, *string_subclass)
    assert got == "__match_args__ elements must be strings (got StrSub)", got
    got = result(one, *number)
    assert got == "__match_args__ elements must be strings (got int)", got
    got = result(bare, 5, 5)
    assert got == "class pattern must refer to a class", got
    got = result(two, 5, int)
    assert got == "int() accepts 1 positional sub-pattern (2 given)", got
print("OK")
