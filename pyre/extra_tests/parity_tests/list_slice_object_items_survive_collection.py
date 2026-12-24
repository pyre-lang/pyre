# CPython-suite gap: `test_list` slices object lists under the default nursery
# size, so no collection falls inside the slice helper while it is traced.
# parity-tests reason: the object-strategy slice has to copy from one GC array
# to the other. With a native vector between them, a trace holds the vector as
# a plain integer, which a collection does not forward; the next read then
# takes its items from reclaimed memory. Where a collection falls depends on
# the trace, so the same code is compiled and traced several times over, in a
# small nursery whose reclaimed bytes are poisoned.
# parity-env: PYPY_GC_NURSERY=48k
# parity-env: MAJIT_GC_NURSERY_POISON=1

try:
    import pypyjit

    pypyjit.set_param("threshold=1,function_threshold=1")
except ImportError:
    pass

SOURCE = """
class Item:
    pass


def variable(items, low, high, step):
    return items[low:high:step]


def backward(items):
    return items[4:0:-2]


def prebuilt(items, bounds):
    return items[bounds]


PLAIN = slice(1, 5)
STEPPED = slice(0, 6, 2)

for _ in range(30):
    items = [Item() for _ in range(6)]
    for result, expected in (
        (variable(items, 1, 5, 1), (1, 2, 3, 4)),
        (variable(items, 1, 5, 2), (1, 3)),
        (variable(items, 5, 1, 1), ()),
        (backward(items), (4, 2)),
        (prebuilt(items, PLAIN), (1, 2, 3, 4)),
        (prebuilt(items, STEPPED), (0, 2, 4)),
    ):
        assert len(result) == len(expected), (len(result), expected)
        for got, index in zip(result, expected):
            assert got is items[index], index
"""

for round_ in range(10):
    exec(compile(SOURCE, "<round %d>" % round_, "exec"), {})

print("OK")
