# CPython-suite gap: dict tests do not cover PyPy MapDict's non-exact-key transition.
# parity-tests reason: the remaining cases target PyPy/pyre MapDict storage only.

"""MapDict transitions must preserve non-exact-str key behavior."""

import sys
import types


class MyStr(str):
    pass


# MapDictStrategy (the live view behind an instance __dict__) has the same
# exact-str gate.  A shared attribute name from another instance must not
# cause a subclass key to collapse into that plain string.
class Holder:
    pass


seed = Holder()
seed.attr1 = 1
holder = Holder()
instance_key = MyStr("attr1")
holder.__dict__[instance_key] = 2
if sys.implementation.name == "cpython":
    # CPython 3.14.2's inline-values instance dictionary canonicalizes this
    # equal key into the shared exact-str attribute name and does not expose it
    # through the materialized dict view. PyPy's MapDictStrategy deliberately
    # takes the object-strategy path and preserves the subclass identity.
    assert holder.attr1 == 2
else:
    stored = next(iter(holder.__dict__))
    assert stored is instance_key
    assert type(stored) is MyStr

# The non-str MapDictStrategy leg devolves to ObjectDictStrategy and must keep
# the checked insertion contract across that transition.  Protocol-0 pickle's
# BUILD opcode exposes this by hashing a state key once in the state dict and
# again while assigning it into the new instance's __dict__.
class HashError(Exception):
    pass


class RaisingKey:
    remaining = 1

    def __hash__(self):
        if not self.remaining:
            raise HashError
        self.remaining -= 1
        return 42


raising_key = RaisingKey()
state = {raising_key: None}
try:
    Holder().__dict__[raising_key] = state[raising_key]
except HashError:
    pass
else:
    raise AssertionError("MapDictStrategy swallowed the key's __hash__ error")

# Lone-surrogate keys are WTF-8, not UTF-8: kwargs, setattr/getattr,
# exec dicts, and module globals must probe those bytes on both the
# interpreter and a traced loop.
sur = "\ud800"


def f(**kw):
    return kw[sur]


assert f(**{sur: 1}) == 1

obj = Holder()
setattr(obj, sur, 2)
assert getattr(obj, sur) == 2

class SurClass:
    pass


setattr(SurClass, sur, 2)
assert getattr(SurClass, sur) == 2

g = {}
exec("x = 1", g)
g[sur] = 3
assert g[sur] == 3

globals()[sur] = 4
assert globals()[sur] == 4

mod = types.ModuleType("sur_mod")
setattr(mod, sur, 5)
assert getattr(mod, sur) == 5
assert vars(mod)[sur] == 5

acc = 0
for _ in range(2000):
    acc += f(**{sur: 1})
    setattr(obj, sur, 2)
    acc += getattr(obj, sur)
    setattr(SurClass, sur, 2)
    acc += getattr(SurClass, sur)
    g[sur] = 3
    acc += g[sur]
    globals()[sur] = 4
    acc += globals()[sur]
assert acc == 2000 * (1 + 2 + 2 + 3 + 4)

# Module-dict surrogate key identity: `_wrapkey` wraps the stored `_utf8`
# (`celldict.py _wrapkey`); `is` for a 1-char key compares by value
# (`unicodeobject.py W_UnicodeObject.is_w`).
mod_sur_keys = [k for k in vars(mod) if k == sur]
assert len(mod_sur_keys) == 1
assert type(mod_sur_keys[0]) is str
assert next(k for k in vars(mod) if k == sur) is next(k for k in vars(mod) if k == sur)

# globals() surrogate get / set / del on a hot loop, still on the
# module strategy (no subclass key has switched it yet).
for _ in range(2000):
    globals()[sur] = 7
    assert globals()[sur] == 7
    del globals()[sur]
    assert sur not in globals()

# Collision compare: a stored custom `__eq__` must see `len("é") == 1`
# (`objspace.py newtext` counts code points, not UTF-8 bytes).
class Collide:
    last_len = None

    def __hash__(self):
        return hash("é")

    def __eq__(self, other):
        Collide.last_len = len(other)
        return False


probe = {}
probe[Collide()] = 1
assert probe.get("é") is None
assert Collide.last_len == 1

# A str-subclass key in globals() is not exact `str`
# (`try_unwrap_key`), so the module dict switches and keeps identity.
class GStr(str):
    pass


gkey = GStr("__gstr_key__")
globals()[gkey] = 99
got = next(k for k in globals() if k == "__gstr_key__")
assert got is gkey
assert globals()[gkey] == 99
assert globals()["__gstr_key__"] == 99
del globals()[gkey]

# Module-dict keys keep the caller's payload identity (`celldict.py`
# `setitem` stores `text_w(w_key)`; `_wrapkey` rewraps that block).
m = types.ModuleType("m")
d = m.__dict__
k = "".join(["ab", "cd"])
d[k] = 1
assert [x is k for x in d if x == k] == [True], "caller key identity kept"
s = "".join(["\ud800", "x"])
d[s] = 2
assert [x is s for x in d if x == s] == [True], "surrogate key identity kept"
m2 = types.ModuleType("m2")
d2 = m2.__dict__
k2 = "".join(["ab", "cd"])
d2[k2] = 1
assert next(x for x in d if x == "abcd") is not next(
    x for x in d2 if x == "abcd"
), "independent wraps per module dict"
d[1] = 0
del d[s]
assert s not in d, "deleted surrogate is gone"
delattr(m, "abcd")
assert not hasattr(m, "abcd"), "delattr dropped abcd"

# A subclass of bytes, int, float or str is not the exact type a typed
# strategy holds or rules out (`BytesDictStrategy.is_correct_type`,
# `EmptyDictStrategy.switch_to_correct_strategy`, `_never_equal_to_string`,
# `IntDictStrategy._never_equal_to`): its own `__hash__`/`__eq__` decide.
subclass_calls = []


def subclass_key(base, h, eq):
    class Key(base):
        def __hash__(self):
            subclass_calls.append("h")
            return h

        def __eq__(self, other):
            subclass_calls.append("eq")
            return eq

    return Key


DistinctBytes = subclass_key(bytes, 7, False)
for label, d in [("empty", {}), ("bytes", {b"a": 1})]:
    del subclass_calls[:]
    n = len(d)
    d[DistinctBytes(b"a")] = 2
    assert len(d) == n + 1, (label, len(d))
    assert DistinctBytes(b"a") not in d, label
    assert subclass_calls == ["h", "h", "eq"], (label, subclass_calls)

del subclass_calls[:]
equal_bytes = subclass_key(bytes, hash(b"a"), True)(b"z")
assert {b"a": 1}.setdefault(equal_bytes, 2) == 1
assert subclass_calls == ["h", "eq"], subclass_calls

for d, key in [
    ({"a": 1}, subclass_key(int, hash("a"), True)(5)),
    ({"a": 1}, subclass_key(float, hash("a"), True)(0.5)),
    ({1: 1}, subclass_key(bytes, 1, True)(b"q")),
    ({1: 1}, subclass_key(str, 1, True)("q")),
]:
    hits = 0
    for _ in range(2000):
        hits += d.get(key, 0)
    assert hits == 2000, (d, type(key).__mro__[1], hits)
    assert key in d

print("OK")
