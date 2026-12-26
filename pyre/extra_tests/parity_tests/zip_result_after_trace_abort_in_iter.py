# CPython-suite gap: `test_builtin` calls zip() on user iterables under the
# default trace limit, so no trace runs out inside `__iter__`.
# parity-tests reason: zip() calls `__iter__` from a helper that returns the list
# of iterators. A trace that grows past trace_limit inside `__iter__` must still
# make zip() return a zip object, and must run `__iter__` once per argument.
try:
    import pypyjit
except ImportError:
    pypyjit = None

SOURCE = """
class Pair:
    def __init__(self, seen):
        self.seen = seen
    def __iter__(self):
        self.seen.append(1)
        return iter((1, 2))
def caller(arg):
    r = zip(arg, arg)
    return type(r) is zip and list(r) == [(1, 1), (2, 2)]
"""

failures = []
for limit in range(8, 80):
    if pypyjit is not None:
        pypyjit.set_param("trace_limit=%d,threshold=1,function_threshold=1" % limit)
    namespace = {}
    exec(compile(SOURCE, "<zip %d>" % limit, "exec"), namespace)
    for i in range(3):
        seen = []
        good = namespace["caller"](namespace["Pair"](seen))
        if not good or len(seen) != 2:
            failures.append((limit, i, good, len(seen)))

# A generator body that iterates a zip is walked inside its consumer's trace.
# Every pair is taken once whichever trace gives up, and an iterator that ends
# or raises first keeps its place.
GENEXPR = """
class Raises:
    def __init__(self, n):
        self.n = n
    def __iter__(self):
        return self
    def __next__(self):
        if not self.n:
            raise KeyError("stop")
        self.n -= 1
        return self.n
def caller():
    a = [i * 0.5 for i in range(30)]
    b = tuple(range(40))
    total = sum(x * y for x, y in zip(a, b))
    tail = iter(b)
    short = [y - x for x, y in zip(a[:7], tail)]
    pairs = [p for p in (q for q in zip(b, a))]
    got = []
    try:
        for v in (x + y for x, y in zip(b, Raises(9))):
            got.append(v)
    except KeyError as e:
        got.append(e.args)
    return total, len(short), next(tail), pairs == [(i, i * 0.5) for i in range(30)], got
"""
expected = (4277.5, 7, 7, True, [8] * 9 + [("stop",)])
for limit in list(range(20, 400, 9)) + [6000]:
    if pypyjit is not None:
        pypyjit.set_param("trace_limit=%d,threshold=3,function_threshold=3" % limit)
    namespace = {}
    exec(compile(GENEXPR, "<genexpr %d>" % limit, "exec"), namespace)
    for i in range(4):
        got = namespace["caller"]()
        if got != expected:
            failures.append(("genexpr", limit, i, got))

# A generator body that calls a function: a trace that gives up while the call
# is being set up must not take the next item from the body's own iterator.
CALLS = """
def add(t, x):
    return t + x
def body(n):
    for i in range(n):
        yield add(100, i)
def closure(n):
    t = 0
    def step(x):
        nonlocal t
        t += x
        return t
    for i in range(n):
        yield step(i)
def caller():
    return [x for x in body(12)], [x for x in closure(12)]
"""
expected = (list(range(100, 112)), [i * (i + 1) // 2 for i in range(12)])
for limit in range(60, 200):
    if pypyjit is not None:
        pypyjit.set_param("trace_limit=%d,threshold=2,function_threshold=2" % limit)
    namespace = {}
    exec(compile(CALLS, "<calls %d>" % limit, "exec"), namespace)
    for i in range(3):
        got = namespace["caller"]()
        if got != expected:
            failures.append(("calls", limit, i, got))
if pypyjit is not None:
    pypyjit.set_param("default")
assert not failures, (len(failures), failures[:6])
print("OK")
