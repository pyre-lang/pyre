# CPython-suite gap: no test calls a class that has a Python `__new__` with keywords, `*args` or `**kwargs` often enough to compile the call.
# parity-tests reason: `__new__` and `__init__` each bind the same call arguments and each run exactly once per call, wherever the compiled call is left.
"""`C(a=1)`, `C(*args)` and `C(**kwargs)` with a Python `__new__`, in a hot loop."""

N = 3000
LATE = N - 200


def make(source):
    """A fresh code object per case, so no loop is shared between them."""
    namespace = {"N": N, "LATE": LATE}
    exec(source, namespace)
    return namespace


CALLS = [
    ("C(a=i)", lambda i: (i, 2)),
    ("C(i, b=3)", lambda i: (i, 3)),
    ("C(b=i, a=-i)", lambda i: (-i, i)),
    ("C(*t)", lambda i: (10, 20)),
    ("C(i, *t[:1])", lambda i: (i, 10)),
    ("C(**k)", lambda i: (1, 5)),
    ("C(*t[:1], **{'b': i})", lambda i: (10, i)),
]

# `__new__` names the parameters, or takes them all.
for new_params in ("cls, a, b=2", "cls, *args, **kw"):
    for init in (True, False):
        if not init and "args" in new_params:
            continue
        for call, expected in CALLS:
            run = make("""
class C:
    news = inits = 0
    def __new__(%s):
        C.news += 1
        self = object.__new__(cls)
        %s
        return self
%s
def run(k, t):
    out = []
    for i in range(N):
        out.append(%s)
    assert all(type(c) is C for c in out)
    return [c.v for c in out], C.news, C.inits
""" % (new_params, "pass" if init else "self.v = (a, b)", """
    def __init__(self, a, b=2):
        C.inits += 1
        self.v = (a, b)
""" if init else "", call))["run"]
            values, news, inits = run({"a": 1, "b": 5}, (10, 20))
            assert values == [expected(i) for i in range(N)], (new_params, call)
            assert (news, inits) == (N, N if init else 0), (new_params, call, news, inits)


# `__new__` starts returning another type late: `__init__` stops running.
for call in ("C(a=i)", "C(*(i,))", "C(**{'a': i})"):
    run = make("""
inits = []
class C:
    def __new__(cls, a):
        return object.__new__(cls) if a < LATE else a
    def __init__(self, a):
        inits.append(a)
def run():
    kept = 0
    for i in range(N):
        kept += type(%s) is C
    return kept, inits
""" % call)["run"]
    kept, inits = run()
    assert kept == LATE and inits == list(range(LATE)), (call, kept, len(inits))


# An instance of a subclass gets the subclass's `__init__`, with the keywords.
run = make("""
class C:
    def __new__(cls, a, b=0):
        return object.__new__(D if a >= LATE else C)
    def __init__(self, a, b=0):
        self.v = ("C", a, b)
class D(C):
    def __init__(self, b, a):
        self.v = ("D", a, b)
def run():
    return [C(a=i, b=1).v for i in range(N)]
""")["run"]
assert run() == [("D" if i >= LATE else "C", i, 1) for i in range(N)]


# Either half raises late; neither runs twice.
for half in ("new", "init"):
    for call in ("C(a=i)", "C(*(i,))", "C(**{'a': i})"):
        run = make("""
news = []
inits = []
class C:
    def __new__(cls, a):
        news.append(a)
        if %r == "new" and a >= LATE and a %% 2:
            raise KeyError(a)
        return object.__new__(cls)
    def __init__(self, a):
        inits.append(a)
        if %r == "init" and a >= LATE and a %% 2:
            raise KeyError(a)
def run():
    caught = []
    for i in range(N):
        try:
            %s
        except KeyError as exc:
            caught.append(exc.args[0])
    return caught, news, inits
""" % (half, half, call))["run"]
        caught, news, inits = run()
        odd = [i for i in range(LATE, N) if i % 2]
        assert caught == odd, (half, call)
        assert news == list(range(N)), (half, call)
        assert inits == [i for i in range(N) if half == "init" or i not in set(odd)]


# `__init__` refuses a keyword that `__new__` accepts.
run = make("""
class C:
    news = 0
    def __new__(cls, **kw):
        C.news += 1
        return object.__new__(cls)
    def __init__(self, a=0):
        pass
def run():
    errors = set()
    for i in range(N):
        try:
            C(b=i)
        except TypeError as exc:
            errors.add(str(exc))
    return errors, C.news
""")["run"]
assert run() == ({"C.__init__() got an unexpected keyword argument 'b'"}, N)


# The arguments survive a collection made by `__new__`.
run = make("""
import gc
class C:
    def __new__(cls, a, *, b):
        junk = [[a] for _ in range(8)]
        if a[0] % 500 == 0:
            gc.collect()
        return object.__new__(cls)
    def __init__(self, a, *, b):
        self.pair = (a, b)
def run():
    for i in range(N):
        assert C([i], b=[i + 1]).pair == ([i], [i + 1]), i
        assert C(*([i],), **{"b": [i + 2]}).pair == ([i], [i + 2]), i
    return True
""")["run"]
assert run()

print("OK")
