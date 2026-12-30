# CPython-suite gap: no suite test enters a compiled loop with another object
# in a local that was called in front of the loop.
# parity-tests reason: the call pins the local with a guard recorded before the
# loop header; the loop body must still read the local, not the pinned object.
"""A local called before a hot loop keeps its own value inside the loop."""

SOURCE = """
def same(obj):
    return obj

def scan(cls, names):
    cls()
    out = None
    for name in names:
        out = same(cls)
    return out
"""


class A:
    pass


class B:
    pass


# The empty calls make the function entry hot first, so the trace starts at the
# entry, crosses the call and closes at the loop header.
wrong = []
for warm in range(1600, 1620):
    namespace = {}
    exec(SOURCE, namespace)
    scan = namespace["scan"]
    for i in range(warm):
        scan(A, [])
    for i in range(300):
        scan(A, ["a", "b", "c", "d", "e", "f"])
    for i in range(50):
        if scan(B, ["a", "b", "c", "d", "e", "f"]) is not B:
            wrong.append(warm)
            break

assert not wrong, wrong
print("OK")
