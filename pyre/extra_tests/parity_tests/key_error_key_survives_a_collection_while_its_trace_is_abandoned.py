# CPython-suite gap: the collection has to start while an abandoned trace is
# finished between the store of the key and the call that builds the
# exception's argument list, which only a tiny nursery and a short trace limit
# arrange.
# parity-tests reason: pins that the argument list of a KeyError holds the key
# at its current address: a list kept outside the collected heap is not updated
# when the key moves.
# parity-env: PYPY_GC_NURSERY=64k
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""The key of a KeyError survives a collection that runs while the error is built."""

try:
    from pypyjit import set_param
except ImportError:

    def set_param(text):
        pass


SOURCE = """
def look(d, k):
    return d[k]

def missing(d, k):
    try:
        look(d, k)
    except KeyError as e:
        return e
"""


def check(limit, rounds):
    set_param("trace_limit=%d,threshold=1,function_threshold=1" % limit)
    keep = [None] * 8
    wrong = 0
    for i in range(rounds):
        # Fresh functions, so that every round starts a trace of its own.
        ns = {}
        exec(SOURCE, ns)
        missing = ns["missing"]
        # Strings of varying size move the point where the nursery is full.
        pad = "p" * (i * 24 % 1021) + str(i)
        for j in range(4):
            key = "key%d-%d" % (i, j)
            e = missing({}, key)
            keep[(i + j) % 8] = e
            wrong += e.args != (key,)
        assert pad.endswith(str(i))
    return wrong


for limit in range(46, 56, 2):
    wrong = check(limit, 100)
    assert wrong == 0, (limit, wrong)
print("OK")
