# CPython-suite gap: no test changes `__init__` from inside a builtin `__new__` while the class call is being traced.
# parity-tests reason: `__init__` is looked up after `__new__` returns, and no guard between them may run `__new__` again.
"""Python code run by a builtin `__new__` changes the `__init__` that follows.

`int.__new__` calls `__int__` on its argument. The change is made once per
run, at each of the iterations around the one where the loop is recorded and
at one long after it is compiled. `__new__` runs once per call in every case.
"""

N = 1200

SOURCE = """
calls = 0
log = []


class I(int):
    def __init__(self, v, d=1):
        log.append((v.i, "a", d))


def other(self, v, d=1):
    log.append((v.i, "b", d))


class V:
    def __init__(self, i):
        self.i = i

    def __int__(self):
        global calls
        calls += 1
        if self.i == AT:
            CHANGE
        return self.i


def run():
    for i in range(N):
        I(V(i))


run()
"""

CHANGES = [
    ("I.__init__ = other", ("b", 1)),
    ("I.__init__.__code__ = other.__code__", ("b", 1)),
    ("I.__init__.__defaults__ = (7,)", ("a", 7)),
    ("del I.__init__", None),
]

for change, after in CHANGES:
    for at in [*range(1036, 1044), N - 50]:
        g = {"N": N, "AT": at}
        exec(SOURCE.replace("CHANGE", change), g)
        want = [(i, "a", 1) for i in range(at)]
        if after is not None:
            want += [(i, *after) for i in range(at, N)]
        assert g["calls"] == N, (change, at, g["calls"])
        assert g["log"] == want, (change, at)

print("OK")
