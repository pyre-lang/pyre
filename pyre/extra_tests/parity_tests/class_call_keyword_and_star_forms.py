# CPython-suite gap: no test calls a class with keywords, `*args` or `**kwargs` often enough to compile the call and then changes the binding.
# parity-tests reason: the instance is the result of the call and `__init__` runs exactly once per call, whichever argument form binds its frame.
"""`C(a=1)`, `C(*args)` and `C(**kwargs)` in a hot loop."""

N = 3000
LATE = N - 200

SCOPE = {"N": N, "LATE": LATE}


def make(source):
    """A fresh code object per case, so no loop is shared between them."""
    namespace = dict(SCOPE)
    exec(source, namespace)
    return namespace


# Each keyword shape binds the parameter it names.
CLASS = """
class C:
    count = 0
    def __init__(self, {params}):
        C.count += 1
        self.bound = ({names})
def run(k, t):
    out = []
    for i in range(N):
        out.append({call})
    assert all(type(c) is C for c in out)
    return [c.bound for c in out], C.count
"""

FORMS = [
    ("a", "a,", "C(a=i)", lambda i: (i,)),
    ("a, b=2", "a, b", "C(i, b=3)", lambda i: (i, 3)),
    ("a, b=2, c=5", "a, b, c", "C(i, c=i)", lambda i: (i, 2, i)),
    ("a, b", "a, b", "C(b=i, a=-i)", lambda i: (-i, i)),
    ("a, /, b", "a, b", "C(i, b=1)", lambda i: (i, 1)),
    ("a, *, b=7, c=8", "a, b, c", "C(a=i, c=9)", lambda i: (i, 7, 9)),
    ("*args, b=1", "args, b", "C(i, i, b=2)", lambda i: ((i, i), 2)),
    ("a, **kw", "a, kw", "C(i, x=1, y=i)", lambda i: (i, {"x": 1, "y": i})),
    ("a", "a,", "C(*t[:1])", lambda i: (10,)),
    ("a, b", "a, b", "C(*t)", lambda i: (10, 20)),
    ("a, b, c", "a, b, c", "C(i, *t)", lambda i: (i, 10, 20)),
    ("a, b, c=4", "a, b, c", "C(*t)", lambda i: (10, 20, 4)),
    ("a, b", "a, b", "C(**k)", lambda i: (1, 2)),
    ("a, b, c=4", "a, b, c", "C(**k)", lambda i: (1, 2, 4)),
    ("x, a, b", "x, a, b", "C(i, **k)", lambda i: (i, 1, 2)),
    ("x, y, a, b", "x, y, a, b", "C(*t, **k)", lambda i: (10, 20, 1, 2)),
    ("*args, **kw", "args, kw", "C(*t, **k)", lambda i: ((10, 20), {"a": 1, "b": 2})),
]

for params, names, call, expected in FORMS:
    run = make(CLASS.format(params=params, names=names, call=call))["run"]
    bound, count = run({"a": 1, "b": 2}, (10, 20))
    assert bound == [expected(i) for i in range(N)], call
    assert count == N, (call, count)


# `__init__` without a positional parameter: the instance is in `*args`.
swallow = make("""
class C:
    def __init__(*args, tag):
        args[0].tag = tag
        args[0].rest = args[1:]
def run():
    total = 0
    for i in range(N):
        c = C(i, tag=i)
        assert type(c) is C and c.rest == (i,)
        total += c.tag
    return total
""")["run"]
assert swallow() == sum(range(N))


# The result of `__init__` is checked after the loop is compiled.
for call in ("C(a=i)", "C(*(i,))", "C(**{'a': i})"):
    namespace = make("""
class C:
    def __init__(self, a):
        return None if a < LATE else a
def run():
    for i in range(N):
        try:
            c = %s
            assert type(c) is C
        except TypeError as exc:
            return i, str(exc)
""" % call)
    stop, message = namespace["run"]()
    assert stop == LATE, (call, stop)
    assert message.startswith("__init__() should return None"), message


# A binding error that starts late names the class's `__init__`.
ERRORS = [
    ("C(**k)", "k['zz'] = 1", "C.__init__() got an unexpected keyword argument 'zz'"),
    ("C(**k)", "del k['a']", "C.__init__() missing 1 required positional argument: 'a'"),
    ("C(*t)", "t = ()", "C.__init__() missing 1 required positional argument: 'a'"),
    ("C(*t)", "t = (1, 2)", "C.__init__() takes 2 positional arguments but 3 were given"),
    ("C(i, **k)", "", "C.__init__() got multiple values for argument 'a'"),
    ("C(i, a=1)", "", "C.__init__() got multiple values for argument 'a'"),
    ("C(b=1)", "", "C.__init__() got an unexpected keyword argument 'b'"),
]
for call, change, message in ERRORS:
    namespace = make("""
class C:
    def __init__(self, a):
        self.a = a
def run(k, t):
    good = 0
    errors = []
    for i in range(N):
        if i == LATE:
            %s
        try:
            %s
            good += 1
        except TypeError as exc:
            errors.append(str(exc))
    return good, errors
""" % (change or "pass", call))
    good, errors = namespace["run"]({"a": 1}, (1,))
    assert good == (LATE if change else 0), (call, change, good)
    assert set(errors) == {message}, (call, change, set(errors))
    assert len(errors) == N - good


# `__init__`, its defaults and `__new__` are replaced while the loop runs.
rebind = make("""
class C:
    def __init__(self, a, b=1, *, c=2):
        self.v = (a, b, c)
def other(self, a, b=5, *, c=6):
    self.v = (b, a, c)
def new(cls, *args, **kw):
    made.append(1)
    return object.__new__(cls)
made = []
def run():
    seen = []
    for i in range(N):
        if i == N - 400:
            C.__init__.__defaults__ = (10,)
        elif i == N - 300:
            C.__init__.__kwdefaults__["c"] = 20
        elif i == N - 200:
            C.__init__ = other
        elif i == N - 100:
            C.__new__ = new
        v = C(a=0).v
        if not seen or seen[-1] != v:
            seen.append(v)
    return seen, len(made)
""")["run"]
assert rebind() == ([(0, 1, 2), (0, 10, 2), (0, 10, 20), (5, 0, 6)], 100)


# An exception from the body leaves no instance behind and runs once.
for call in ("C(a=i)", "C(*(i,))", "C(**{'a': i})"):
    namespace = make("""
runs = []
class C:
    def __init__(self, a):
        runs.append(a)
        if a >= LATE and a %% 2:
            raise KeyError(a)
def run():
    caught = []
    for i in range(N):
        c = None
        try:
            c = %s
        except KeyError as exc:
            assert c is None
            caught.append(exc.args[0])
    return caught, runs
""" % call)
    caught, runs = namespace["run"]()
    assert caught == [i for i in range(LATE, N) if i % 2]
    assert runs == list(range(N))


# The arguments and the instance survive collections made by the body.
survive = make("""
import gc
class C:
    def __init__(self, a, *, b):
        self.junk = [[a] for _ in range(8)]
        if a[0] % 500 == 0:
            gc.collect()
        self.pair = (a, b)
def run():
    for i in range(N):
        c = C([i], b=[i + 1])
        d = C(*([i],), **{"b": [i + 2]})
        assert c.pair == ([i], [i + 1]) and d.pair == ([i], [i + 2]), i
    return True
""")["run"]
assert survive()

print("OK")
