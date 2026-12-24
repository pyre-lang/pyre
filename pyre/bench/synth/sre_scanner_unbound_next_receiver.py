# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=refuse
# Unbound scanner `__next__` refuses a foreign receiver with one TypeError text,
# before and after the call is compiled.
import re

N = 5000
T = type(re.compile("a").scanner("a"))
EXPECTED = (
    "descriptor '__next__' requires a '_sre.SRE_Scanner' object but received a 'object'"
)


def refuse(n):
    refused = 0
    for _ in range(n):
        try:
            T.__next__(object())
        except TypeError as exc:
            if str(exc) == EXPECTED:
                refused += 1
    return refused


refused = refuse(N)
assert refused == N, (refused, N)
print("PASS")
