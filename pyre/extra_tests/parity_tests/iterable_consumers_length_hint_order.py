# pyre-check: pypy-diverges[AssertionError]: `_unpackiterable_unknown_length` and `listview` ask for `__length_hint__`; 3.15 `PySequence_Tuple`, `_PyDict_FromKeys`, and `_PyEval_UnpackIterableStackRef` iterate without one (`UNPACK_EX` still builds the rest with `PySequence_List`, which does ask).
#
# CPython-suite gap: no test records the `__iter__` / `__next__` / `__length_hint__` order of
# `a, *b, c = it`, `f(*it)`, `tuple(it)`, or `dict.fromkeys(it)`.
#
# parity-tests reason: a raising `__length_hint__` is observable on `UNPACK_EX` only; the other
# three consumers must not ask. PyPy's `space.fixedview` always asks.

class It:
    def __init__(self, n=4, other=False): self.i = 0; self.n = n; self.other = other
    def __iter__(self):
        log.append('iter'); return iter([1, 2, 3, 4]) if self.other else self
    def __next__(self):
        self.i += 1
        if self.i > self.n: log.append('stop'); raise StopIteration
        log.append('n'); return self.i
    def __length_hint__(self): log.append('HINT'); return 3
class Bad(It):
    def __length_hint__(self): log.append('HINT'); raise ValueError('hint')
class D(dict): pass
def ex(x): a, *b, c = x; return a, b, c
def st(x): return (lambda *a: a)(*x)
cases = [('unpack_ex', ex), ('call*', st), ('tuple', tuple), ('fromkeys', dict.fromkeys), ('sub', D.fromkeys)]
got = []
for name, fn in cases:
    for label, mk in [('self', It), ('other', lambda: It(other=True)), ('short', lambda: It(1)), ('bad', Bad)]:
        log = []
        try: r = fn(mk())
        except Exception as e: r = type(e).__name__ + ': ' + str(e)
        line = f'{name:9} {label:5} {" ".join(log)} -> {r}'
        print(line)
        got.append(line)
expected = [
    "unpack_ex self  iter n iter HINT n n n stop -> (1, [2, 3], 4)",
    "unpack_ex other iter -> (1, [2, 3], 4)",
    "unpack_ex short iter n iter HINT stop -> ValueError: not enough values to unpack (expected at least 2, got 1)",
    "unpack_ex bad   iter n iter HINT -> ValueError: hint",
    "call*     self  iter n n n n stop -> (1, 2, 3, 4)",
    "call*     other iter -> (1, 2, 3, 4)",
    "call*     short iter n stop -> (1,)",
    "call*     bad   iter n n n n stop -> (1, 2, 3, 4)",
    "tuple     self  iter n n n n stop -> (1, 2, 3, 4)",
    "tuple     other iter -> (1, 2, 3, 4)",
    "tuple     short iter n stop -> (1,)",
    "tuple     bad   iter n n n n stop -> (1, 2, 3, 4)",
    "fromkeys  self  iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
    "fromkeys  other iter -> {1: None, 2: None, 3: None, 4: None}",
    "fromkeys  short iter n stop -> {1: None}",
    "fromkeys  bad   iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
    "sub       self  iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
    "sub       other iter -> {1: None, 2: None, 3: None, 4: None}",
    "sub       short iter n stop -> {1: None}",
    "sub       bad   iter n n n n stop -> {1: None, 2: None, 3: None, 4: None}",
]
assert got == expected
print("OK")
