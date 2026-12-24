# CPython-suite gap: the suite never sets __defaults__ to a tuple longer than
# the function's positional parameter count, so nothing there distinguishes
# aligning the defaults at the tuple's head from aligning them at its tail.
# parity-tests reason: the divergence is silent — the call returns a value,
# just the wrong element of __defaults__ — so only a value check catches it.
# parity-env: MAJIT_GC_NURSERY_POISON=1
# pyre-check: pypy-diverges[AssertionError]: pins 3.14's storage-level kwdefaults lookup (count 0, raising(1)==3); pypy3 3.11 dispatches __getitem__ (count 3000, RuntimeError propagates)

"""__defaults__ longer than the positional parameters binds from its tail.

`argument.py` `_match_signature` computes `def_first = co_argcount -
len(defaults_w)` as a *signed* quantity and then reads `defaults_w[i -
def_first]`.  When `__defaults__` is longer than the positional parameters
`def_first` is negative, which shifts every read towards the end of the
tuple.  Clamping it at zero instead reads the head and silently binds the
wrong value.

`__defaults__` is writable, so the over-long tuple is reachable from plain
Python without any introspection trickery.
"""


def two(a, b):
    return a, b


two.__defaults__ = (100, 101, 102)

# The positional-only binder and the keyword binder must agree about the same
# call: both take defaults[1] and defaults[2], never defaults[0].
assert two() == (101, 102)
assert two(a=9) == (9, 102)
assert two(b=9) == (101, 9)
assert two(9) == (9, 102)

two.__defaults__ = (100, 101, 102, 103, 104)
assert two() == (103, 104)
assert two(a=9) == (9, 104)
assert two(b=9) == (103, 9)

# One default per parameter is the aligned case, and one fewer still binds the
# tail — the same rule, with def_first non-negative.
two.__defaults__ = (100, 101)
assert two(a=9) == (9, 101)
two.__defaults__ = (100,)
assert two(a=9) == (9, 100)


def three(a, b, c):
    return a, b, c


three.__defaults__ = (100, 101, 102, 103, 104)
assert three() == (102, 103, 104)
assert three(a=9) == (9, 103, 104)
assert three(c=9) == (102, 103, 9)

# Keyword-only defaults come from __kwdefaults__ by name and must be untouched
# by the positional alignment.
def kwonly(a, b, *, k=None):
    return a, b, k


kwonly.__defaults__ = (100, 101, 102)
kwonly.__kwdefaults__ = {"k": 200}
assert kwonly() == (101, 102, 200)
assert kwonly(k=9) == (101, 102, 9)

# Keyword-only defaults bind from the mapping's dict storage
# (`PyDict_GetItemRef` / `getitem_str` on the backing dict).  A subclass
# `__getitem__` does not run, and a raise there does not affect the call.
getitem_count = [0]


class CountDict(dict):
    def __getitem__(self, k):
        getitem_count[0] += 1
        return dict.__getitem__(self, k)


def counted(a, *, b=1):
    return a + b


counted.__kwdefaults__ = CountDict(b=2)
counted_ok = 0
for _ in range(3000):
    counted_ok += counted(1)
assert counted_ok == 9000
assert getitem_count[0] == 0, getitem_count[0]


class RaisingDict(dict):
    def __getitem__(self, k):
        raise RuntimeError("kwdefaults getitem")


def raising(a, *, b=1):
    return a + b


raising.__kwdefaults__ = RaisingDict(b=2)
assert raising(1) == 3


class K:
    def __hash__(self):
        return hash("x")

    def __eq__(self, o):
        raise ZeroDivisionError("eq")


def f(*, x=1):
    return x


f.__kwdefaults__ = {K(): 0, "y": 2}
try:
    f()
except ZeroDivisionError as exc:
    assert str(exc) == "eq", exc
else:
    raise AssertionError("kwonly default lookup swallowed colliding key __eq__")

for _ in range(2000):
    try:
        f()
    except ZeroDivisionError as exc:
        assert str(exc) == "eq", exc
    else:
        raise AssertionError("kwonly default lookup swallowed colliding key __eq__")

eq_count = 0


class Key:
    def __hash__(self):
        return hash("x")

    def __eq__(self, o):
        global eq_count
        eq_count += 1
        return False


def h(a, *, x):
    return a


h.__kwdefaults__ = {Key(): 0}

N = 3000
for i in range(N):
    try:
        h(a=i)
    except TypeError:
        pass
# The lookup count per call is not pinned: the 3.15.2 CI builds compare
# once per call on macOS and Windows and twice on Linux.  Every call has to
# reach `__eq__` at least once.
assert eq_count >= N, eq_count

# Missing positional is raised before a colliding __kwdefaults__ key's
# `__eq__` is consulted.
class K(str):
    def __hash__(self):
        return hash("b")

    def __eq__(self, o):
        raise RuntimeError("eq")


def f(a, *, b=1):
    return a, b


f.__kwdefaults__ = {K("x"): 5}
try:
    f()
except Exception as e:
    assert type(e).__name__ == "TypeError", type(e).__name__
else:
    raise AssertionError("missing positional was swallowed by kwdefaults __eq__")

# `ArgErrTooMany.getmsg` formats `num_args - num_defaults` and that difference
# is negative here.  It has to be reported as a negative number, not wrapped
# through an unsigned width.
def varkw(a, **kw):
    return a, kw


varkw.__defaults__ = (100, 101)
try:
    varkw(1, 2, 3, x=4)
except TypeError as exc:
    assert "takes from -1 to 1 positional arguments" in str(exc), exc
else:
    raise AssertionError("three positionals into a one-parameter function bound")

varkw.__defaults__ = (100, 101, 102)
try:
    varkw(1, 2, 3, x=4)
except TypeError as exc:
    assert "takes from -2 to 1 positional arguments" in str(exc), exc
else:
    raise AssertionError("three positionals into a one-parameter function bound")

# The same call compiled: the binder has a second copy on the traced path, and
# a loop long enough to compile reaches it.
def warm():
    for _ in range(50000):
        assert two(a=9) == (9, 100)
        assert three(c=9) == (102, 103, 9)


two.__defaults__ = (100,)
warm()


# Storing a two-element tuple as `defs_w` / `closure` builds a fresh list; a
# longer tuple shares its items.  The build can collect while the function, its
# globals or its code are still young, so the store has to use their moved
# addresses.
import types


def outer(v0, v1):
    def inner():
        return v0, v1

    return inner


def closure_of(n):
    freevars = ", ".join("v%d" % i for i in range(n))
    ns = {}
    exec(
        "def outer(%s):\n"
        "    def inner():\n"
        "        return (%s)\n"
        "    return inner\n" % (freevars, freevars),
        ns,
    )
    return ns["outer"](*range(n))


def young_functions(rounds, defaults, inner, expected):
    for i in range(rounds):
        young = types.FunctionType(two.__code__, globals())
        young.__defaults__ = defaults
        assert young.__defaults__ == defaults
        young = types.FunctionType(
            inner.__code__, {"i": i}, None, None, inner.__closure__
        )
        assert young.__globals__ == {"i": i}
        assert young() == expected


young_functions(60000, (1, 2), outer(3, 4), (3, 4))
young_functions(3000, tuple(range(300)), closure_of(200), tuple(range(200)))

print("OK")
