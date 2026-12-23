# CPython-suite gap: the collection has to land on the tracer's own snapshot
# allocation, between a guard and the next use of an operand.
#
# parity-tests reason: recording a guard allocates and can move the operands
# the tracer is holding. Each case below has the tracer read an operand again
# after such a guard: the items of a star tuple, the iterables of `zip`, a
# module attribute, a number stored in an unboxed slot, and the tuple assigned
# to `args`.
# parity-env: MAJIT_GC_STRESS_TRACE_ALLOC=1
# parity-env: MAJIT_GC_NURSERY_POISON=1
# parity-env: PYPY_GC_NURSERY=256K
import sys
import types

try:
    from pypyjit import set_param
except ImportError:

    def set_param(*args, **kwargs):
        pass


def two(a, b):
    return (a, b)


def star_ints(i):
    t = (i,) + (i + 1,)
    return two(*t)


def star_objects(i):
    t = ([i],) + ([i + 1],)
    return two(*t)


# Read from a list, `zip` is no constant of the trace, so the call guards it.
CALLABLES = [zip]


def pair(i):
    return [i, i + 1]


def zip_result(i):
    make = CALLABLES[0]
    return list(make(pair(i), "ab"))


def zip_next(i):
    make = CALLABLES[0]
    return next(make(pair(i), pair(i)))


def module_attribute(i):
    m = types.ModuleType("m")
    m.f = [i]
    return m.f


class Slots:
    pass


def store_int(i):
    s = Slots()
    s.v = i
    s.v = i * 1000003
    return s.v


def store_float(i):
    s = Slots()
    s.v = i * 0.5
    s.v = i * 1.25
    return s.v


def store_args(i):
    e = ValueError()
    e.args = ([i], str(i), i * 0.5)
    return e.args


CASES = {
    star_ints: lambda i: (i, i + 1),
    star_objects: lambda i: ([i], [i + 1]),
    zip_result: lambda i: [(i, "a"), (i + 1, "b")],
    zip_next: lambda i: (i, i),
    module_attribute: lambda i: [i],
    store_int: lambda i: i * 1000003,
    store_float: lambda i: i * 1.25,
    store_args: lambda i: ([i], str(i), i * 0.5),
}


def loop(f, n):
    out = []
    for i in range(n):
        out.append(f(i))
    return out


names = sys.argv[1:]
set_param("threshold=3,function_threshold=3,trace_eagerness=2")
for f, want in CASES.items():
    if names and f.__name__ not in names:
        continue
    loop.__code__ = loop.__code__.replace()
    for i, got in enumerate(loop(f, 60)):
        assert got == want(i), (f.__name__, i, got)
print("OK")
