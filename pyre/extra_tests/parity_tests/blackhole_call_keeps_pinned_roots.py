# CPython-suite gap: the abort has to land inside one interpreter helper and a
# minor collection has to follow before the blackhole reads the helper's roots
# back, which only a short trace limit and a tiny nursery arrange.
# parity-tests reason: pins the roots a callee leaves for its caller when the
# blackhole runs both. `funccall_result` pins its arguments through
# `RootScope::pin_roots` and reads them back through the returned index, so the
# residual call must leave those slots on the root stack.
# parity-env: PYPY_GC_NURSERY=64k
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""A builtin call's arguments survive a trace abort inside the call."""

try:
    import pypyjit
except ImportError:
    pypyjit = None


SOURCE = """
def check(obj, fill):
    pad = [obj] * fill
    if isinstance(obj, type):
        return None
    return obj, len(pad)
"""


def run(limit, fill):
    if pypyjit is not None:
        pypyjit.set_param(
            "trace_limit=%d,threshold=1,function_threshold=1" % limit
        )
    ns = {}
    exec(SOURCE, ns)
    check = ns["check"]
    for i in range(4):
        obj = [limit, fill, i]
        got, n = check(obj, fill)
        assert got is obj and n == fill, (limit, fill, i)
        assert got == [limit, fill, i], (limit, fill, i, got)


for limit in range(20, 120, 2):
    for fill in range(1, 1200, 60):
        run(limit, fill)
print("OK")
