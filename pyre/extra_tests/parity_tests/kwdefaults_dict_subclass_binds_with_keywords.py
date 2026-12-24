# CPython-suite gap: no CPython test assigns a dict subclass to
# `__kwdefaults__` and then calls the function with a keyword argument.
#
# parity-tests reason: a call that passes keywords binds its arguments on a
# different path from one that passes none. Both have to find an omitted
# keyword-only default in a dict subclass, and both read the stored entries
# without calling the subclass's `__getitem__`.
#
# pyre-check: pypy-diverges[RuntimeError]: reads a missing default with `space.getitem`, which calls the subclass's `__getitem__`, and looks defaults up before it reports a missing positional argument.


class Plain(dict):
    pass


class Overriding(dict):
    def __getitem__(self, key):
        return "from __getitem__"

    def __missing__(self, key):
        return "from __missing__"


def f(x, *, a=1, b=2):
    return (x, a, b)


def outcome(call):
    try:
        return call()
    except TypeError as e:
        return str(e)


CALLS = [
    lambda: f(0),
    lambda: f(0, a=1),
    lambda: f(0, **{"a": 1}),
    lambda: f(*(0,), a=1),
    lambda: f.__call__(0, a=1),
    lambda: f(a=1),
]

for kind in (dict, Plain, Overriding):
    for entries in ({"a": 5, "b": 9}, {"a": 5}):
        f.__kwdefaults__ = kind(entries)
        print(kind.__name__, sorted(entries), [outcome(call) for call in CALLS])


# A missing positional argument is reported before any default is looked up.
class Colliding:
    def __hash__(self):
        return hash("b")

    def __eq__(self, other):
        raise RuntimeError("compared")


f.__kwdefaults__ = {Colliding(): 0}
print(outcome(lambda: f(a=1)))
for call in (lambda: f(0, a=1), lambda: f(0, **{"a": 1})):
    try:
        print(call())
    except RuntimeError as e:
        print("RuntimeError", e)

print("OK")
