# CPython-suite gap: no test makes a star call of a method, or of a function that has defaults or `*args`, often enough to compile it and then changes the tuple.
# parity-tests reason: the tuple's length and layout decide the binding, so a compiled call has to notice when either changes.
"""`f(*args)` for a method, for missing defaults and for a `*args` callee; `f(**d)` whose callee changes."""

N = 3000
LATE = N - 200


def make(source):
    """A fresh code object per case, so no loop is shared between them."""
    namespace = {"N": N, "LATE": LATE}
    exec(source, namespace)
    return namespace


SOURCE = """
class C:
    tag = "C"
    def one(self, a): return (self.tag, a)
    def two(self, a, b=5): return (self.tag, a, b)
    def pair(self, a, b): return (self.tag, a, b)
    def rest(self, *a): return (self.tag, a)
    def all(*a): return (a[0].tag, a[1:])
    def __call__(self, a, b=6): return (self.tag, a, b)
def f(a, b=7, c=8): return (a, b, c)
def g(*a): return a
def h(a, *b, c=9): return (a, b, c)
def z(): return "z"
def run(t, late):
    o = C()
    bound = o.two
    out = []
    for i in range(N):
        if i == LATE:
            t = late
        try:
            out.append({call})
        except TypeError as exc:
            out.append(str(exc))
    return out
"""

INTS = (1, 2)
MIXED = ("x", 2.5)
# (call, tuple of the hot part, its result, tuple of the late part, its result)
CASES = [
    ("o.one(*t)", (1,), ("C", 1), ("s",), ("C", "s")),
    ("o.one(*t)", (1,), ("C", 1), (), "C.one() missing 1 required positional argument: 'a'"),
    ("o.two(*t)", (1,), ("C", 1, 5), INTS, ("C", 1, 2)),
    ("o.two(*t)", INTS, ("C", 1, 2), (1,), ("C", 1, 5)),
    ("o.pair(*t)", INTS, ("C", 1, 2), MIXED, ("C", "x", 2.5)),
    ("o.pair(*t)", MIXED, ("C", "x", 2.5), INTS, ("C", 1, 2)),
    ("bound(*t)", (1,), ("C", 1, 5), INTS, ("C", 1, 2)),
    ("C.two(o, *t)", (1,), ("C", 1, 5), INTS, ("C", 1, 2)),
    ("o(*t)", (1,), ("C", 1, 6), INTS, ("C", 1, 2)),
    ("o.rest(*t)", INTS, ("C", INTS), (), ("C", ())),
    ("o.rest(*t)", (), ("C", ()), MIXED, ("C", MIXED)),
    ("o.all(*t)", INTS, ("C", INTS), (1, 2, 3), ("C", (1, 2, 3))),
    ("f(*t)", (1,), (1, 7, 8), INTS, (1, 2, 8)),
    ("f(*t)", INTS, (1, 2, 8), (1, 2, 3), (1, 2, 3)),
    ("f(*t)", (1,), (1, 7, 8), (1, 2, 3, 4), "f() takes from 1 to 3 positional arguments but 4 were given"),
    ("f(*t, **{'c': 0})", (1,), (1, 7, 0), INTS, (1, 2, 0)),
    ("g(*t)", (), (), INTS, INTS),
    ("g(*t)", INTS, INTS, MIXED, MIXED),
    ("g(*t)", (1, 2, 3), (1, 2, 3), (4,), (4,)),
    ("g(*t)", tuple(range(40)), tuple(range(40)), (4,), (4,)),
    ("h(*t)", (1,), (1, (), 9), INTS, (1, (2,), 9)),
    ("h(*t)", (1, 2, 3), (1, (2, 3), 9), (), "h() missing 1 required positional argument: 'a'"),
    ("z(*t)", (), "z", (1,), "z() takes 0 positional arguments but 1 was given"),
]

for call, hot, hot_result, late, late_result in CASES:
    out = make(SOURCE.format(call=call))["run"](hot, late)
    assert out[:LATE] == [hot_result] * LATE, (call, hot, out[0])
    assert out[LATE:] == [late_result] * (N - LATE), (call, late, out[-1])


# A tuple built in the loop, and one from a subclass with its own iterator.
built = make("""
class Twice(tuple):
    def __iter__(self):
        for item in tuple.__iter__(self):
            yield item
            yield item
class C:
    def m(self, *a): return len(a), a[0]
def run():
    o = C()
    twice = Twice((1, 2))
    total = 0
    for i in range(N):
        n, first = o.m(*(i, i + 1, i + 2))
        assert n == 3 and first == i
        n, first = o.m(*([i],))
        assert n == 1 and first == [i]
        n, first = o.m(*(twice if i >= LATE else (1, 2)))
        total += n
    return total
""")["run"]
assert built() == 2 * LATE + 4 * (N - LATE)


# The defaults are read at the call.
defaults = make("""
class C:
    def m(self, a, b=1): return b
def run():
    o = C()
    t = (0,)
    seen = []
    for i in range(N):
        if i == LATE:
            C.m.__defaults__ = (2,)
        elif i == LATE + 100:
            C.m = lambda self, a, b=3: b
        b = o.m(*t)
        if not seen or seen[-1] != b:
            seen.append(b)
    return seen
""")["run"]
assert defaults() == [1, 2, 3]

# `**d` calls whose callee changes after the loop is compiled: the call starts
# again from the CALL, so its result is the new callee's result or error.
# Check every iteration. A bad guard exit can return the names/values pair
# just once, before the next call overwrites it with the correct result.
kwargs_callee_change = make("""
def add(a, b): return a + b
def sub(a, b): return a - b
def posonly(a, /, b): return a * b
def other(a, c): return a * c
def loop(n, f, d, expected):
    for i in range(n):
        try:
            r = f(**d)
        except TypeError:
            r = "TypeError"
        assert r == expected, (i, r, expected)
def run():
    d = {"a": 7, "b": 2}
    for f, expected in ((add, 9), (posonly, "TypeError"), (sub, 5),
                        (other, "TypeError"), (add, 9)):
        loop(N, f, d, expected)
""")["run"]
kwargs_callee_change()


# A traced **mapping must not replay keys() or __getitem__ when unpacking
# raises or the same call site switches between a mapping and a dict.
kwargs_mapping = make("""
class Mapping:
    def __init__(self):
        self.calls = self.reads = 0
    def keys(self):
        self.calls += 1
        return ["a", "b"]
    def __getitem__(self, name):
        self.reads += 1
        if name == "b" and self.calls % 5 == 0:
            raise ValueError(name)
        return self.calls if name == "a" else 2
def add(a, b):
    return a + b
def loop(d):
    total = 0
    for i in range(N):
        try:
            total += add(**d)
        except ValueError:
            total -= 1
    return total
def run():
    d = Mapping()
    for start in (0, N):
        assert loop(d) == sum(i + 2 if i % 5 else -1
                              for i in range(start + 1, start + N + 1))
        assert (d.calls, d.reads) == (start + N, 2 * (start + N))
        assert loop({"a": 7, "b": 3}) == 10 * N
""")["run"]
kwargs_mapping()


# A keyword that is not a string is a TypeError for an ordinary class, also
# before `_ast` is imported.
class Plain:
    pass


try:
    Plain(**{1: 2})
except TypeError:
    pass
else:
    raise AssertionError("Plain(**{1: 2})")

print("OK")
