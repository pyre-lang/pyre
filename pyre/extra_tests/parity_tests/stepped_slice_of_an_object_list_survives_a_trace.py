# CPython-suite gap: `test_list` takes stepped slices, but never while a trace
# that descends into the slice is being recorded under a moving collector.
#
# parity-tests reason: a stepped slice of a list that holds objects copies the
# items into a native vector first, through a residual call. The call's result
# is the address of that vector's header. A list object in its place has the
# header's words read out of the object, so the slice walks memory that holds
# no items. The other calls below take the same vector from a tuple, or from
# the rooted copy of one.
# parity-env: MAJIT_GC_STRESS_TRACE_ALLOC=1
# parity-env: MAJIT_GC_NURSERY_POISON=1
# parity-env: PYPY_GC_NURSERY=256K
try:
    from pypyjit import set_param
except ImportError:

    def set_param(*args, **kwargs):
        pass


def step(i, o):
    return o[0:5:2]


def step_back(i, o):
    return o[4::-2]


def match_keys(i, o):
    match {"k": i, "j": o}:
        case {"k": a, "j": b}:
            return [a, b[0]]


def exception_args(i, o):
    try:
        raise ValueError(i, o)
    except ValueError as e:
        return list(e.args)


CASES = {
    step: lambda i, o: [o[0], o[2], o[4]],
    step_back: lambda i, o: [o[4], o[2], o[0]],
    match_keys: lambda i, o: [i, o[0]],
    exception_args: lambda i, o: [i, o],
}


def loop(f, n):
    out = []
    for i in range(n):
        o = [str(i), None, (i,), {}, i * 1.5, "z"]
        out.append((o, f(i, o)))
    return out


for limit in (110, 200, 1000, 6000):
    set_param("default")
    set_param(
        "threshold=3,function_threshold=3,trace_eagerness=2,trace_limit=%d" % limit
    )
    for f, want in CASES.items():
        f.__code__ = f.__code__.replace()
        for i, (o, got) in enumerate(loop(f, 40)):
            assert got == want(i, o), (f.__name__, limit, i, got)
print("OK")
