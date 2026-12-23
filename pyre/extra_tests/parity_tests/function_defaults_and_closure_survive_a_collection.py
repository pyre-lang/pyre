# CPython-suite gap: `test_funcattrs` sets defaults and builds functions from
# cells, but too few times for a collection to land inside the allocation.
# parity-tests reason: the list the defaults or the closure is copied into can
# collect, and the function, code and globals move under the pending store.
"""Building the defaults or closure list allocates, and the function moves.

`f.__defaults__ = t` copies the tuple's items into a new list and stores it on
the function; `types.FunctionType(code, globals, name, defaults, closure)`
copies the closure cells before the function exists. Either copy can collect,
so the store has to reach the function, code and globals where they are then.
"""

import types


def template(a, b=0, c=0):
    return (a, b, c, tag)


tag = "module"


def make_cell(value):
    def inner():
        return value
    return inner.__closure__[0]


def reads_cell():
    value = None

    def inner(x, y=0):
        return (x, y, value, tag)
    return inner.__code__


INNER = reads_cell()


def set_defaults(rounds):
    keep = []
    for i in range(rounds):
        f = types.FunctionType(template.__code__, {"tag": i})
        f.__defaults__ = (i, i + 1)
        keep.append(f)
        if len(keep) == 64:
            for j, g in enumerate(keep):
                k = i - 63 + j
                assert g(7) == (7, k, k + 1, k), (k, g(7))
            del keep[:]


def set_closure(rounds):
    keep = []
    for i in range(rounds):
        keep.append(types.FunctionType(
            INNER, {"tag": i}, "inner", (float(i),), (make_cell([i]),)))
        if len(keep) == 64:
            for j, g in enumerate(keep):
                k = i - 63 + j
                assert g(7) == (7, float(k), [k], k), (k, g(7))
            del keep[:]


set_defaults(64 * 1000)
set_closure(64 * 1000)
print("OK")
