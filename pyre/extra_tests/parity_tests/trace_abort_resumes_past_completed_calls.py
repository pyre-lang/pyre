# CPython-suite gap: the trace has to end between two particular jitcode
# positions, which only a sweep of short trace limits arranges.
# parity-tests reason: pins the state a trace abort hands to the blackhole.
# A builtin call the trace inlined is complete once its result is written, so
# an abort in the next opcode must not run it again. A helper whose native
# result is wider than one register must run from its jitcode body.
"""An aborted trace neither repeats a finished call nor misreads a helper's result."""

try:
    import pypyjit
except ImportError:
    pypyjit = None


SOURCE = """
def repeat(seq):
    table = [0] * len(seq)
    return table

def delete(d, key):
    del d[key]
    return len(d)

def store(d, key):
    d[key] = key
    return d[key], key in d

def build(cls, seq):
    obj = cls(seq)
    return obj + obj

def pull(seq):
    out = []
    for item in (x for x in seq):
        out.append(item)
    return out
"""


def run(limit):
    if pypyjit is not None:
        pypyjit.set_param(
            "trace_limit=%d,threshold=1,function_threshold=1" % limit
        )
    ns = {}
    exec(SOURCE, ns)
    for i in range(4):
        seq = [limit, i, 3]
        key = (limit, i)
        assert ns["repeat"](seq) == [0, 0, 0], (limit, i)
        d = {key: 1, "other": 2, 3: 4}
        assert ns["delete"](d, key) == 2, (limit, i)
        assert ns["store"](d, key) == (key, True), (limit, i)
        assert ns["build"](list, seq) == seq + seq, (limit, i)
        assert ns["pull"](seq) == seq, (limit, i)


for limit in range(20, 260, 2):
    run(limit)
if pypyjit is not None:
    pypyjit.set_param("default")
print("OK")
