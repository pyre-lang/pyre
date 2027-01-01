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
print("OK")
