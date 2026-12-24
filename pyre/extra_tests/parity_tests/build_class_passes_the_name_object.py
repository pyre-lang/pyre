# pyre-check: pypy-diverges[AssertionError]: pypy3's `__build_class__` does not check the name's type, so a non-str name
# fails later in `type()` with "type() argument 1 must be string, not int" instead of
# "__build_class__: name is not a string". pypy3's `type()` refuses a non-str namespace
# key (`_create_new_type` `text_w`) and re-hashes str-subclass keys, while CPython 3.15
# copies the namespace with cached hashes.
#
# CPython-suite gap: test_class and test_metaclass pass only exact str names
# to class statements, so a copied name object is invisible there.
# parity-tests reason: `__build_class__` hands the original name object to
# `__prepare__` and the metaclass (compiling.py `build_class`); only
# `type.__new__` converts it to text and rejects a lone surrogate. A copy
# made before that would lose the subclass identity and reject a surrogate
# name a custom metaclass accepts.

"""__build_class__ hands the original name object to __prepare__ and the metaclass."""

class S(str):
    pass

seen = []


def meta(name, bases, ns, **kw):
    seen.append((type(name), name))
    return name

n = S("X")
assert __build_class__(lambda: None, n, metaclass=meta) is n
assert seen == [(S, "X")]


class M(type):
    @classmethod
    def __prepare__(mcls, name, bases, **kw):
        seen.append(("prepare", name))
        return {}
    def __new__(mcls, name, bases, ns, **kw):
        seen.append(("new", name))
        return super().__new__(mcls, str(name), bases, ns)

seen.clear()
n2 = S("Y")
c = __build_class__(lambda: None, n2, metaclass=M)
assert c.__name__ == "Y"
assert [entry[0] for entry in seen] == ["prepare", "new"]
assert all(entry[1] is n2 for entry in seen)

# A lone surrogate reaches a custom metaclass; type() itself rejects it.
lone = "a\udcffb"
assert __build_class__(lambda: None, lone, metaclass=lambda n, b, ns: n) is lone
try:
    __build_class__(lambda: None, lone)
except UnicodeEncodeError:
    pass
else:
    raise AssertionError("type() accepted a lone surrogate name")

try:
    __build_class__(lambda: None, 5)
except TypeError as e:
    assert str(e) == "__build_class__: name is not a string", str(e)
else:
    raise AssertionError("non-str name accepted")

# `_PyDict_CopyAsDict` / `getiteritems_with_hash`: type() must not re-run
# a user `__hash__`. A dict literal of mixed keys is Object strategy and
# already hashed; a str-subclass key is hashed once when the literal is
# built (100) and must stay at that count through type().
import warnings
warnings.simplefilter("ignore")
n = [0]
class K:
    def __hash__(self):
        n[0] += 1
        if n[0] > 1: raise RuntimeError("boom")
        return 7
ns = {K(): 1, "a": 2}
n[0] = 0
Ck = type("Ck", (), ns)
print("ok", n[0], len([k for k in Ck.__dict__ if not isinstance(k, str)]))
assert n[0] == 0, n[0]
assert len([k for k in Ck.__dict__ if not isinstance(k, str)]) == 1
class S(str):
    def __hash__(self):
        n[0] += 100
        return str.__hash__(self)
n[0] = 0
D = type("D", (), {S("x"): 1})
print("S", n[0], D.x)
assert n[0] == 100, n[0]
assert D.x == 1

# Two non-str keys with equal hashes: the destination insert must not
# look the key up, so user `__eq__` does not run.
eq_n = [0]
class K:
    def __init__(self, v):
        self.v = v
    def __hash__(self):
        return 7
    def __eq__(self, o):
        eq_n[0] += 1
        return self is o
ns = {K(1): 1, K(2): 2, "a": 3}
eq_n[0] = 0
type("C", (), ns)
assert eq_n[0] == 0, eq_n[0]

print("OK")
