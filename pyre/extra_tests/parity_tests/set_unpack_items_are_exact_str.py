# CPython-suite gap: the suite does not unpack one set often enough to run compiled unpacking code.
# parity-tests reason: traced unpacking wraps each stored key in a new str whose class word must be set.

S = set("%02d" % i for i in range(40))


def join_all(*items):
    return "|".join(items)


expected = "|".join(S)
for _ in range(400):
    assert join_all(*S) == expected

F = frozenset(S)
expected_f = "|".join(F)
for _ in range(400):
    assert join_all(*F) == expected_f

for _ in range(400):
    out = []
    out.extend(S)
    assert "|".join(out) == expected

print("OK")
