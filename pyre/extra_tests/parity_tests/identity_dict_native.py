# CPython-suite gap: CPython has no `__pypy__.identity_dict`.
# parity-tests reason: pins interp-level `W_IdentityDict` identity keys,
# subclass allocation, and `objects_in_repr` construction that ignores a
# rebound module attribute.

"""Native `__pypy__.identity_dict` matches PyPy's interp-level class."""

import gc
import sys
import threading
import weakref

if sys.implementation.name == "cpython":
    print("OK")
    raise SystemExit

import __pypy__

identity_dict = __pypy__.identity_dict

assert identity_dict.__module__ == "builtins"
assert identity_dict.__name__ == "identity_dict"

a = [1]
b = [1]
d = identity_dict()
d[a] = "a"
d[b] = "b"
assert d[a] == "a" and d[b] == "b"
assert len(d) == 2
assert a in d and b in d

unhashable = {}
d[unhashable] = 7
assert d[unhashable] == 7
assert unhashable in d
del d[unhashable]
assert unhashable not in d
assert len(d) == 2

assert {id(k) for k in d.keys()} == {id(a), id(b)}
assert set(d.values()) == {"a", "b"}
d.clear()
assert len(d) == 0
assert d.keys() == []
assert d.values() == []

missing = []
assert d.get(missing) is None
assert d.get(missing, 3) == 3

try:
    _ = d[missing]
    raise AssertionError("missing getitem must raise KeyError")
except KeyError as e:
    assert e.args[0] is missing
try:
    del d[missing]
    raise AssertionError("missing delitem must raise KeyError")
except KeyError as e:
    assert e.args[0] is missing

# The key is the unnormalized value of the KeyError.
for key, args in ((None, ()), ((1, 2), (1, 2)), ((), ()), ("a", ("a",))):
    for op in (d.__getitem__, d.__delitem__):
        try:
            op(key)
            raise AssertionError("a missing key must raise KeyError")
        except KeyError as e:
            assert e.args == args, (key, e.args)
key_error = KeyError("z")
value_error = ValueError("z")
for op in (d.__getitem__, d.__delitem__):
    try:
        op(key_error)
        raise AssertionError("a missing key must raise KeyError")
    except KeyError as e:
        assert e is key_error
    try:
        op(value_error)
        raise AssertionError("a missing key must raise KeyError")
    except KeyError as e:
        assert e.args[0] is value_error

try:
    iter(d)
    raise AssertionError("iter(identity_dict) must raise TypeError")
except TypeError:
    pass
try:
    identity_dict(1)
    raise AssertionError("identity_dict(1) must raise TypeError")
except TypeError:
    pass
try:
    identity_dict(a=1)
    raise AssertionError("identity_dict(a=1) must raise TypeError")
except TypeError:
    pass
try:
    weakref.ref(d)
    raise AssertionError("weakref.ref(identity_dict) must raise TypeError")
except TypeError:
    pass


class WithAttr(identity_dict):
    pass


sub = WithAttr()
sub.marker = 1
assert sub.marker == 1
sub[a] = 9
assert sub[a] == 9


class WithNew(identity_dict):
    def __new__(cls, extra):
        obj = super().__new__(cls)
        obj.extra = extra
        return obj

    def __init__(self, extra):
        pass


wn = WithNew(42)
assert wn.extra == 42
wn[b] = 4
assert wn[b] == 4

keys = [[i] for i in range(200)]
big = identity_dict()
for k in keys:
    big[k] = k[0]
gc.collect()
assert len(big) == 200
for k in keys:
    assert k in big
    assert big[k] == k[0]
for k in keys[:190]:
    del big[k]
assert len(big) == 10
for k in keys[:190]:
    assert k not in big
for k in keys[190:]:
    assert k in big
    assert big[k] == k[0]

r1 = __pypy__.objects_in_repr()
r2 = __pypy__.objects_in_repr()
assert r1 is r2
assert type(r1) is identity_dict

holder = []
errors = []


def worker():
    try:
        import __pypy__ as pypy_mod

        pypy_mod.identity_dict = 123
        got = pypy_mod.objects_in_repr()
        holder.append(got)
        holder.append(type(got) is identity_dict)
        holder.append(pypy_mod.objects_in_repr() is got)
    except Exception as exc:
        errors.append(exc)


thread = threading.Thread(target=worker)
thread.start()
thread.join()
assert not errors, errors
assert holder[0] is not r1
assert holder[1] is True
assert holder[2] is True
assert __pypy__.objects_in_repr() is r1

print("OK")
