# CPython-suite gap: the collection has to land on MATCH_CLASS / str.join /
# f_locals.items while a host Vec of those pointers is still live, which
# only a tiny nursery and a short trace limit arrange.
# parity-tests reason: pins that class-pattern __match_args__, str.join
# items, and locals().items() are reached through GC-traced storage. A host
# Vec of those pointers is not a root, so a minor collection in a property
# or join append leaves stale pre-move words.
# parity-env: PYPY_GC_NURSERY=64k
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""Class patterns, str.join, and locals().items survive a minor collection."""

try:
    import pypyjit

    pypyjit.set_param("trace_limit=70,threshold=1,function_threshold=1")
except ImportError:
    pass


def mix(value):
    if isinstance(value, int):
        return value & 0xFFFFFFFF
    if isinstance(value, str):
        n = 0
        for ch in value:
            n = (n * 31 + ord(ch)) & 0xFFFFFFFF
        return n
    if isinstance(value, tuple):
        n = 0
        for item in value:
            n = (n * 31 + mix(item)) & 0xFFFFFFFF
        return n
    if isinstance(value, list):
        n = 0
        for item in value:
            n = (n * 31 + mix(item)) & 0xFFFFFFFF
        return n
    return 0


class MatchArgsMeta(type):
    @property
    def __match_args__(cls):
        return tuple("f%d" % i for i in range(6))


def _make_field(index):
    def getter(self):
        junk = [index] * 200
        keep = junk[0]
        return self._vals[index] + keep - index

    return property(getter)


class C(metaclass=MatchArgsMeta):
    def __init__(self, *vals):
        self._vals = vals

    f0 = _make_field(0)
    f1 = _make_field(1)
    f2 = _make_field(2)
    f3 = _make_field(3)
    f4 = _make_field(4)
    f5 = _make_field(5)


def class_positional(obj):
    match obj:
        case C(a, b, c, d, e, f):
            return (a, b, c, d, e, f)
    return ()


def class_keyword(obj):
    match obj:
        case C(f0=a, f1=b, f2=c, f3=d, f4=e, f5=f):
            return (a, b, c, d, e, f)
    return ()


def join_case(i):
    parts = []
    for n in range(8):
        parts.append("s%d-%d" % (i, n))
    return ",".join(parts)


def locals_case(i):
    alpha = "n%d" % i
    beta = i * 3
    got = dict(locals().items())
    return (mix(got["alpha"]) * 31 + mix(got["beta"]) + mix(got["i"])) & 0xFFFFFFFF


N = 400
cs_pos = 0
cs_kw = 0
cs_join = 0
cs_loc = 0
for i in range(N):
    obj = C(i, i + 1, i + 2, i + 3, i + 4, i + 5)
    got_pos = class_positional(obj)
    assert got_pos == (i, i + 1, i + 2, i + 3, i + 4, i + 5), (i, got_pos)
    cs_pos = (cs_pos * 31 + mix(got_pos)) & 0xFFFFFFFF
    got_kw = class_keyword(obj)
    assert got_kw == (i, i + 1, i + 2, i + 3, i + 4, i + 5), (i, got_kw)
    cs_kw = (cs_kw * 31 + mix(got_kw)) & 0xFFFFFFFF
    joined = join_case(i)
    cs_join = (cs_join * 31 + mix(joined)) & 0xFFFFFFFF
    cs_loc = (cs_loc * 31 + locals_case(i)) & 0xFFFFFFFF
print(cs_pos)
print(cs_kw)
print(cs_join)
print(cs_loc)
print("OK")
