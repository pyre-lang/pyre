# CPython-suite gap: the trace has to run out of its limit while a
# looked-inside call helper holds a published argument, which only a sweep
# of short trace limits arranges.
# parity-tests reason: pins that a trace-too-long abort inside a mapping
# pattern's `get` call keeps the helper's root slots alive for the blackhole
# that finishes the opcode. Tracer scopes that truncated the root stack on
# return left the blackhole reading slots past its top.
"""Mapping patterns over a dict subclass survive a trace that is too long."""

try:
    import pypyjit
except ImportError:
    pypyjit = None

SOURCE = """
class K:
    pass


class D(dict):
    def get(self, key, default=None):
        return dict.get(self, key, default)


def m(s):
    match s:
        case {K.A: x, K.B: y}:
            return (x, y)
    return ()
"""


def run(checksum):
    # Fresh code objects, so that every limit traces from a cold counter.
    namespace = {"__name__": "matcher"}
    exec(SOURCE, namespace)
    K = namespace["K"]
    D = namespace["D"]
    m = namespace["m"]
    for i in range(200):
        K.A = (i, i + 1)
        K.B = (i + 2, i + 3)
        s = D()
        s[K.A] = i
        s[K.B] = i + 7
        got = m(s)
        assert got == (i, i + 7), (i, got)
        checksum = (checksum * 31 + got[0] * 3 + got[1]) & 0xFFFFFFFF
        del s[K.B]
        got = m(s)
        assert got == (), (i, got)
    return checksum


checksum = 0
for limit in (40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 200, 300, 400, 600):
    if pypyjit is not None:
        pypyjit.set_param(
            "trace_limit=%d,threshold=1,function_threshold=1" % limit
        )
    checksum = run(checksum)
print(checksum)
print("OK")
