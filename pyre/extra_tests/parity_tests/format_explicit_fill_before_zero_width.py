# CPython-suite gap: format tests never pin a space fill before a leading
# zero in the width, so `format(65, " >05")` is never asserted.
# parity-tests reason: a `0` before the width sets fill and alignment only
# when the spec has no explicit fill.  A complex presentation type is
# checked before zero padding and '=' alignment.

CASES = [
    (65, " >05c", "    A"),
    (65, " <05c", "A    "),
    (65, "05c", "0000A"),
    (65, " >05", "   65"),
    (65, " =05", "   65"),
    (65, "x>05", "xxx65"),
    (65, ">05", "00065"),
    (65, "05", "00065"),
    (65, " 05", " 0065"),
    (6.5, " >08.2f", "    6.50"),
    (6.5, " ^09", "   6.5   "),
    (6.5, "08.2f", "00006.50"),
    (65, " >05x", "   41"),
    (65, " >#07x", "   0x41"),
    ("a", " >05", "    a"),
    ("a", "x>05", "xxxxa"),
    ("a", " <05", "a    "),
    ("a", "x^06.1s", "xxaxxx"),
    ("\udc80", "x>05", "xxxx\udc80"),
    ("a", "05", "a0000"),
    (1 + 2j, " >020", "              (1+2j)"),
]

for value, spec, expected in CASES:
    assert format(value, spec) == expected, (value, spec, format(value, spec))

ERRORS = [
    (1 + 2j, "05d", "Unknown format code 'd' for object of type 'complex'"),
    (1 + 2j, "=5d", "Unknown format code 'd' for object of type 'complex'"),
    (1 + 2j, "=5", "'=' alignment flag is not allowed in complex format specifier"),
]

for value, spec, message in ERRORS:
    try:
        format(value, spec)
    except ValueError as exc:
        assert str(exc) == message, (value, spec, str(exc))
    else:
        raise AssertionError((value, spec))

print("OK")
