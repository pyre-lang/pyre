# CPython-suite gap: no suite test runs a traced string allocation under a
# nursery small enough for the tracer's own buffers to collect inside it.
# parity-tests reason: this is a pyre/PyPy moving-GC regression gate.
# incminimark.py malloc_varsize stores the length before it returns, so a
# collection never copies a string whose length word is still unset.
# parity-env: PYPY_GC_NURSERY=4096

"""A string promoted while it is being built must keep room for its characters.

A module dict that holds a non-string key wraps the name of every attribute
stored through the module, so a traced store allocates a string. The allocation
was recorded as a bump followed by a separate length store. A minor collection
between the two copied the string at the size of length 0, and the characters
written afterwards ran over the header of the next old object.
"""

try:
    import pypyjit
except ImportError:
    pypyjit = None

import _codecs
import sys

mod = type(sys)("mod")
mod.__dict__[1] = 2


def store_names(count):
    keep = []
    for i in range(count):
        mod.a_long_attribute_name = i
        keep.append([i, i])
    return keep


if pypyjit is not None:
    pypyjit.set_param("threshold=1,function_threshold=1")

assert len(store_names(3000)) == 3000


# The helper builds its result piece by piece, so the string a traced call
# gets back is a fresh one, not the empty string the building started from.
# PyPy 3.11 has no `_codecs._normalize_encoding`.
def normalize_names(count):
    keep = []
    for i in range(count):
        keep.append(_codecs._normalize_encoding("Latin-1!x"))
    return keep


names = normalize_names(3000) if hasattr(_codecs, "_normalize_encoding") else []

# The imports of the interpreter shutdown must not be what this file tests.
if pypyjit is not None:
    pypyjit.set_param("off")

# Enough objects for a major collection to visit a damaged header.
hold = [[object() for _ in range(16)] for _ in range(4000)]
assert mod.a_long_attribute_name == 2999
assert all(name == "Latin_1_x" for name in names)
assert all(type(o) is object for row in hold for o in row)
print("OK")
