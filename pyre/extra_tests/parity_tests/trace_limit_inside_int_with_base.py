# CPython-suite gap: no suite test lowers the trace limit, so none stops a trace inside a builtin.
# parity-tests reason: a trace that reaches its limit inside `int(s, base)` must still finish the call with its own result.

try:
    import pypyjit
except ImportError:
    pypyjit = None

SOURCE = """
def parse(s):
    return int(s, 16)


def combine(parts):
    n = 0
    for x in parts:
        n |= parse(x)
    return n
"""

for limit in range(20, 205, 5):
    if pypyjit is not None:
        pypyjit.set_param(f"trace_limit={limit},threshold=1,function_threshold=1")
    # New code objects, so each limit traces the call again.
    namespace = {}
    exec(SOURCE, namespace)
    for _ in range(20):
        result = namespace["combine"](["1", "2", "4", "8"])
        assert result == 15, (limit, result)

print("OK")
