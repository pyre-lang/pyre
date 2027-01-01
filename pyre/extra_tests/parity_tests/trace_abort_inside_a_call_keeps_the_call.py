# CPython-suite gap: `test_importlib`, `test_keywordonlyarg` and `test_zip`
# make these calls, but under the JIT's default trace limit no trace runs out
# between the start of a call and the callee's first instruction.
#
# parity-tests reason: before a traced call enters its callee it reads omitted
# keyword-only defaults, binds keywords and `**kwargs`, and, for `zip`, runs
# each iterable's `__iter__`. A trace that reaches `trace_limit` inside one of
# those steps has to go on with the call. Taking the step's own value for the
# call's result hands the caller a default, a scope array or a list of
# iterators, and the callee never runs. `isinstance` and `in` convert what the
# dunder returned, a first dunder that answers `NotImplemented` hands the
# operator to the second, and a finished `a[0]` must not run again. The limits
# below put the abort at every point of each call.
#
# A bridge that starts at an exception guard records the exception together
# with a snapshot, and the snapshot allocates. A small nursery makes that
# allocation collect, and the poison makes a stale exception address fail.
# parity-env: PYPY_GC_NURSERY=32K
# parity-env: MAJIT_GC_NURSERY_POISON=1
try:
    from pypyjit import set_param
except ImportError:

    def set_param(*args, **kwargs):
        pass


SHAPES = {
    "kwonly defaults": (
        "def f(x, y=None, *, flag=False, tag='t'):\n"
        "    log.append(x)\n"
        "    return (x, y, flag, tag)\n",
        "f(i, n)",
        lambda i, n: (i, n, False, "t"),
    ),
    "kwonly int default": (
        "def f(x, *, a=5, b=6):\n"
        "    log.append(x)\n"
        "    return (x, a, b)\n"
        "f.__kwdefaults__['a'] = 9\n",
        "f(i)",
        lambda i, n: (i, 9, 6),
    ),
    "assigned kwdefaults": (
        "def f(x, *, a=0, b=0):\n"
        "    log.append(x)\n"
        "    return (x, a, b)\n"
        "f.__kwdefaults__ = {'a': 7, 'b': 8}\n",
        "f(i)",
        lambda i, n: (i, 7, 8),
    ),
    "one keyword, one default": (
        "def f(x, *, a=1, b=2):\n"
        "    log.append(x)\n"
        "    return (x, a, b)\n",
        "f(i, b=i)",
        lambda i, n: (i, 1, i),
    ),
    "collected keywords": (
        "def f(x, **k):\n"
        "    log.append(x)\n"
        "    return (x, k)\n",
        "f(i, p=i, q=2)",
        lambda i, n: (i, {"p": i, "q": 2}),
    ),
    "default and collected keyword": (
        "def f(x, *, a=1, **k):\n"
        "    log.append(x)\n"
        "    return (x, a, k)\n",
        "f(i, q=2)",
        lambda i, n: (i, 1, {"q": 2}),
    ),
    "zip of a Python iterable": (
        "class It:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "    def __iter__(self):\n"
        "        log.append(self.x)\n"
        "        return iter((self.x, 1))\n",
        "list(zip(It(i), (3, 4)))",
        lambda i, n: [(i, 3), (1, 4)],
    ),
    "isinstance through __instancecheck__": (
        "class M(type):\n"
        "    def __instancecheck__(cls, x):\n"
        "        log.append(x)\n"
        "        return x % 3\n"
        "class C(metaclass=M):\n"
        "    pass\n",
        "isinstance(i, C)",
        lambda i, n: i % 3 != 0,
    ),
    "in through __contains__": (
        "class C:\n"
        "    def __contains__(self, x):\n"
        "        log.append(x)\n"
        "        return [x] * (x % 3)\n"
        "c = C()\n",
        "i in c",
        lambda i, n: i % 3 != 0,
    ),
    "add that falls back to __radd__": (
        "class A:\n"
        "    def __add__(self, other):\n"
        "        return NotImplemented\n"
        "class B:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "    def __radd__(self, other):\n"
        "        log.append(self.x)\n"
        "        return self.x + 1\n"
        "a = A()\n",
        "a + B(i)",
        lambda i, n: i + 1,
    ),
    "== that falls back to the other operand": (
        "class A:\n"
        "    def __eq__(self, other):\n"
        "        return NotImplemented\n"
        "class B:\n"
        "    def __init__(self, x):\n"
        "        self.x = x\n"
        "    def __eq__(self, other):\n"
        "        log.append(self.x)\n"
        "        return self.x + 1\n"
        "a = A()\n",
        "a == B(i)",
        lambda i, n: i + 1,
    ),
    "an item of the argument tuple": (
        "class C:\n"
        "    def __enter__(self):\n"
        "        return 5\n"
        "    def __exit__(self, *a):\n"
        "        log.append(5 if a[0] is None else -1)\n"
        "        return True\n"
        "c = C()\n"
        "def f(x):\n"
        "    log.append(x)\n"
        "    with c as v:\n"
        "        return v + x + log.pop() - x\n"
        "    return 'suppressed'\n",
        "(f(i), log.pop(), log.append(i))[:2]",
        lambda i, n: (5 + i, 5),
    ),
}
LOOP = """
log = []
%s
def loop(n):
    out = []
    for i in range(n):
        out.append(%s)
    return out
"""

N = 16
failures = []
for name, (define, call, want) in SHAPES.items():
    source = LOOP % (define, call)
    expected = [want(i, N) for i in range(N)]
    for limit in range(6, 200, 3):
        set_param("default")
        set_param(
            "threshold=3,function_threshold=3,trace_eagerness=2,trace_limit=%d" % limit
        )
        # New code objects for every limit, so that each one is traced again.
        ns = {}
        exec(source, ns)
        try:
            got = ns["loop"](N)
        except Exception as e:
            failures.append((name, limit, repr(e)))
            continue
        if got != expected:
            failures.append((name, limit, "results"))
        if ns["log"] != list(range(N)):
            failures.append((name, limit, "calls", len(ns["log"])))
assert not failures, (len(failures), failures[:5])
print("OK")
