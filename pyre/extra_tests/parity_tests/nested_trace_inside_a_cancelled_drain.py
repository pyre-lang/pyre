# CPython-suite gap: `test_builtin` drains `filter` into a list, but never with
# a trace that is given up while the drain is running.
# parity-tests reason: the blackhole that finishes the abandoned trace starts a
# second one for the inner drain, and the two must not share frames.
"""An abort finishes its frames in the blackhole while another trace runs.

`list(filter(k, items))` drains one native loop from inside another, and
the predicate is Python code. When the outer loop's trace is given up, its
remaining frames still have to be executed, and executing them starts the
inner loop's trace. The inner attempt must not touch the outer one's frames.
"""

try:
    from pypyjit import set_param
except ImportError:
    def set_param(*args, **kwargs):
        pass

log = []


def keep(x):
    log.append(x)
    return x % 2


def drain(n):
    out = []
    for i in range(n):
        out.append(list(filter(keep, (i, 3, 4))))
    return out


def extend(n):
    out = []
    for i in range(n):
        row = [i]
        row.extend(filter(keep, (i, 3, 4)))
        out.append(row)
    return out


N = 12
for limit in (60, 100, 150, 200, 250, 300, 400, 1000, 6000):
    set_param("default")
    set_param(
        "threshold=3,function_threshold=1000000,trace_eagerness=1000000,"
        "trace_limit=%d" % limit
    )
    del log[:]
    kept = [[i, 3] if i % 2 else [3] for i in range(N)]
    assert drain(N) == kept, limit
    assert extend(N) == [[i] + row for i, row in enumerate(kept)], limit
    assert log == [x for i in range(N) for x in (i, 3, 4)] * 2, limit

set_param("default")
print("OK")
