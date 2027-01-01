# CPython-suite gap: codec lookup caches the result after the first search.
# parity-tests reason: exercise the normalization return value on every JIT
# iteration, including the first trace and calls with different result lengths.
from encodings import normalize_encoding


def normalize(name):
    return normalize_encoding(name)


cases = (("latin1", "latin1"), ("utf-8", "utf_8"), (" a--B.c ", "a_B.c"), ("!", ""))
for i in range(2500):
    name, expected = cases[i % len(cases)]
    result = normalize(name)
    assert result == expected, (name, result, expected)

# A decoded STR keeps the original byte count and the validated character
# count. Exercise both lengths across the same compiled call.
samples = (b"", b"latin1", b"\xc3\xa9", b"a\xf0\x9f\x98\x80")
for i in range(2500):
    data = samples[i % len(samples)]
    text = data.decode("utf-8")
    assert len(text) == (0, 6, 1, 2)[i % len(samples)]
    assert text.encode("utf-8") == data
for data in (b"\xff", b"\xed\xa0\x80", b"a\xc3"):
    try:
        data.decode("utf-8")
    except UnicodeDecodeError as exc:
        assert exc.start == int(data.startswith(b"a"))
    else:
        raise AssertionError(data)
print("OK")
