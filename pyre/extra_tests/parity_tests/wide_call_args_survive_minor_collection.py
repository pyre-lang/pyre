# CPython-suite gap: the collection has to land on a looked-inside n>4
# call helper while its argument list is still a live host buffer, which
# only a tiny nursery and a short trace limit arrange.
# parity-tests reason: pins that a >4-arity positional call's argument
# list is a GC-traced fixed array. A host Vec of those pointers is not a
# root, so a minor collection in the callee leaves stale pre-move words.
# parity-env: PYPY_GC_NURSERY=64k
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""Wide positional calls keep every argument alive across a minor collection."""

try:
    import pypyjit

    pypyjit.set_param("trace_limit=70,threshold=1,function_threshold=1")
except ImportError:
    pass


def plain6(a, b, c, d, e, f):
    return (a, b, c, d, e, f)


def plain7(a, b, c, d, e, f, g):
    return (a, b, c, d, e, f, g)


class Bound:
    def meth6(self, a, b, c, d, e, f):
        return (self, a, b, c, d, e, f)


class Desc:
    def __get__(self, obj, owner=None):
        def inner(a, b, c, d, e, f):
            return (obj, a, b, c, d, e, f)

        return inner


class HasDesc:
    m = Desc()


def mix(value):
    if isinstance(value, list):
        return value[0]
    if isinstance(value, tuple):
        return value[0] + value[1]
    if isinstance(value, str):
        return int(value)
    return 0


def add_received(cs, values):
    for value in values:
        cs = (cs * 31 + mix(value)) & 0xFFFFFFFF
    return cs


bound = Bound()
has_desc = HasDesc()
checksum = 0
for i in range(80):
    a = [i]
    b = (i, i)
    c = str(i)
    d = [i + 1]
    e = (i + 2, i + 2)
    f = str(i + 3)
    g = [i + 4]
    got6 = plain6(a, b, c, d, e, f)
    assert got6 == (a, b, c, d, e, f), (i, got6)
    checksum = add_received(checksum, got6)
    got7 = plain7(a, b, c, d, e, f, g)
    assert got7 == (a, b, c, d, e, f, g), (i, got7)
    checksum = add_received(checksum, got7)
    gotm = bound.meth6(a, b, c, d, e, f)
    assert gotm == (bound, a, b, c, d, e, f), (i, gotm)
    checksum = add_received(checksum, gotm[1:])
    gotd = has_desc.m(a, b, c, d, e, f)
    assert gotd == (has_desc, a, b, c, d, e, f), (i, gotd)
    checksum = add_received(checksum, gotd[1:])
    tmpl = "{}{}{}{}{}{}"
    fmt = str.format.__get__(tmpl)
    gotb = fmt(c, c, c, c, c, c)
    expected = tmpl.format(c, c, c, c, c, c)
    assert gotb == expected, (i, gotb, expected)
    checksum = add_received(checksum, (c, c, c, c, c, c))
print(checksum)
print("OK")
