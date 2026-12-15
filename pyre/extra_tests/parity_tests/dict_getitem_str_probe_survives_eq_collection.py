# CPython-suite gap: keyword-only default tests never put a colliding non-str
# key in __kwdefaults__ and collect inside its __eq__ while the storage-level
# name probe is still walking the table.
# parity-tests reason: a __kwdefaults__ lookup probes an object-strategy dict
# by str name; a colliding non-str key's user __eq__ can collect, and the
# probe must not keep walking the moved table.

"""A __kwdefaults__ lookup probes an object-strategy dict by str name.

The table holds a non-str key whose hash collides with the parameter name, so
the str probe reaches a user __eq__. That comparison allocates enough to run
a minor collection. The probe must not keep walking the table after the
collection has moved it; a restarted lookup through the paranoia path answers
from the live entries.
"""


class Key:
    def __hash__(self):
        return hash("x")

    def __eq__(self, other):
        # Allocate enough to run a minor collection while the probe that
        # called this comparison is still walking the table.
        junk = [[i] for i in range(20000)]
        return False


def h(*, x=None):
    return x


for i in range(200):
    d = {Key(): 0}
    for j in range(8):
        d[j] = j
    d["x"] = i
    h.__kwdefaults__ = d
    assert h() == i, (h(), i)
print("OK")
