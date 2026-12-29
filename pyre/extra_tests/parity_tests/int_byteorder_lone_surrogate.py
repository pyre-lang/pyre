# CPython-suite gap: test_long checks the byteorder argument only with the two
# accepted spellings and with plain ASCII junk, so nothing in the suite passes a
# string that has no UTF-8 encoding.
# parity-tests reason: the ValueError and its text are identical on CPython 3.14
# and PyPy 7.3.20, so all three runtimes are asserted against the same literal.

"""A byteorder that is not valid UTF-8 is rejected, not fatal.

``int.to_bytes`` and ``int.from_bytes`` compare their byteorder argument
against the literals ``"little"`` and ``"big"``.  Reading that argument as
``&str`` cannot represent a lone surrogate, so the projection has to be the
fallible one: an unrepresentable string simply matches neither literal and
takes the same arm as ``"middle"``.  Taking the infallible projection instead
ends the process before any Python-level handler runs, which no amount of
``except`` around the call can recover from.

The surrogate is built with ``chr`` rather than a literal escape so that the
string really is a lone surrogate at runtime and not a source-level artefact.
"""

import sys

LONE = chr(0xD800)


def rejects(fn):
    try:
        fn()
    except ValueError as exc:
        return str(exc)
    raise AssertionError("byteorder was accepted")


EXPECTED = "byteorder must be either 'little' or 'big'"

# The argument really is unrepresentable: it survives as a str and has no
# UTF-8 encoding, which is the whole precondition of this test.
assert isinstance(LONE, str) and len(LONE) == 1
try:
    LONE.encode("utf-8")
except UnicodeEncodeError:
    pass
else:
    raise AssertionError("expected a lone surrogate to be unencodable")

# Both accepted spellings still work, so the fallible read did not change the
# answer on the path that matches.
assert (1).to_bytes(2, "little") == b"\x01\x00"
assert (1).to_bytes(2, "big") == b"\x00\x01"
assert int.from_bytes(b"\x01\x02", "little") == 513
assert int.from_bytes(b"\x01\x02", "big") == 258

# An unrepresentable byteorder is rejected exactly like an unrecognised one.
for label, call in [
    ("to_bytes", lambda: (1).to_bytes(2, LONE)),
    ("from_bytes", lambda: int.from_bytes(b"\x01\x02", LONE)),
    ("to_bytes keyword", lambda: (1).to_bytes(2, byteorder=LONE)),
    ("from_bytes keyword", lambda: int.from_bytes(b"\x01\x02", byteorder=LONE)),
]:
    got = rejects(call)
    assert got == EXPECTED, f"{label}\n  expected {EXPECTED!r}\n  got      {got!r}"

# ... and an ordinary unrecognised spelling still reports the same thing, so
# the two arms have not drifted apart.
assert rejects(lambda: (1).to_bytes(2, "middle")) == EXPECTED

# Text with a lone surrogate is no number: the parser's own ValueError shows the
# source.  pypy3 raises UnicodeEncodeError for float() and complex().
if sys.implementation.name != "pypy":
    for fn, text, message in [
        (int, LONE, "invalid literal for int() with base 10: '\\ud800'"),
        (float, LONE, "could not convert string to float: '\\ud800'"),
        (float, "1" + LONE, "could not convert string to float: '1\\ud800'"),
        (float, "\u0661.5" + LONE, "could not convert string to float: '\u0661.5\\ud800'"),
        (complex, "1" + LONE, "complex() arg is a malformed string"),
        (complex, "1_" + LONE, "could not convert string to complex: '1_\\ud800'"),
    ]:
        try:
            fn(text)
        except ValueError as exc:
            assert type(exc) is ValueError, type(exc)
            assert str(exc) == message, ascii(str(exc))
        else:
            raise AssertionError(f"{fn.__name__} accepted {ascii(text)}")


# A traced conversion reads the same text: ASCII text is used as it is, other
# digits are normalized first.
def convert_in_a_hot_loop(ascii_text, digits):
    for _ in range(3000):
        assert int(ascii_text, 16) == 0x15
        assert int(digits, 16) == 0x15
        assert int(ascii_text) == int(digits) == 15
        assert float(ascii_text) == float(digits) == 15.0
        assert complex(ascii_text) == complex(digits) == 15


convert_in_a_hot_loop("15", "1\u0665")

print("OK")
