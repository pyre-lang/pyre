# CPython-suite gap: test.test_unparse _ftstring_helper quotes.sort.
# After a compiled sortkey loop recorded against a default-arg lambda
# (`funccall_1_slow`), a later sort whose key takes the FLATPYCALL arm
# (a different PyCode) must still wrap every item. GuardValue fail of
# Function.code leftover-bails from execute_frame; the portal must
# interpret that iteration rather than return as finished.
# parity-tests reason: default-arg heat then an identity key (different
# co_argcount) on the same list strategy; CustomKeySort.lt would
# SIGSEGV on a raw string if remaining items stayed unwrapped.

"""A FLATPYCALL sort key after a compiled default-arg sortkey loop wraps every item."""

N = 4000
quotes = ["'", '"', "'''", '"""']

for i in range(N):
    qs = list(quotes)
    s = "x'" if i % 2 == 0 else 'y"'
    qs.sort(key=lambda q, escaped=s: q[0] == escaped[-1])

seen = []


def identity(q):
    seen.append(q)
    return q


qs = list(quotes)
qs.sort(key=identity)
assert seen == quotes, seen
assert qs == sorted(quotes), qs
print("OK")
