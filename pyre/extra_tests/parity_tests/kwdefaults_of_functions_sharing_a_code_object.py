# CPython-suite gap: the suite calls functions with keyword-only defaults, but
# never changes the shape of `__kwdefaults__` under a call site that is already
# hot, and does not count how often the callee ran.
# parity-tests reason: this is a JIT resume regression. A guard that failed in
# argument binding resumed after the call, so the callee never ran.
"""One hot call site calls functions that share a code object.

Partway through the loop `__kwdefaults__` stops having the shape the loop
started with: a key that is not a str, a key with its own `__eq__`, or no
value for the keyword-only argument. Argument binding then leaves the compiled
loop in the middle of a call. That call must still run the function exactly
once, over the arguments bound so far, or raise the binding error once.
"""

import types

COUNT = 3600
SWITCH = 2400
calls = [0]


def loop(functions, picks, out):
    for i in range(COUNT):
        try:
            out[i] = functions[picks[i]](i, y=i, u=1)
        except TypeError as e:
            out[i] = str(e)


def loop_without_extra_keyword(functions, picks, out):
    for i in range(COUNT):
        try:
            out[i] = functions[picks[i]](i, y=i)
        except TypeError as e:
            out[i] = str(e)


def loop_mapping(functions, picks, out):
    for i in range(COUNT):
        try:
            out[i] = functions[picks[i]](i, **{"y": i, "u": 1})
        except TypeError as e:
            out[i] = str(e)


def loop_many_keywords(functions, picks, out):
    for i in range(COUNT):
        try:
            out[i] = functions[picks[i]](
                i, y=i, u=1, a=0, b=0, c=0, d=0, e=0, f=0, g=0, h=0, j=0, k=0, l=0, n=0, o=0
            )
        except TypeError as e:
            out[i] = str(e)


def loop_positional(functions, picks, out):
    for i in range(COUNT):
        try:
            out[i] = functions[picks[i]](i)
        except TypeError as e:
            out[i] = str(e)


def run(name, before, after, hot=loop):
    # Each case gets its own loop code, so no case runs another one's trace.
    code = hot.__code__.replace(co_name="loop_" + name)
    out = [None] * COUNT
    calls[0] = 0
    picks = [i % 4 + 4 * (i >= SWITCH) for i in range(COUNT)]
    functions = [before() for _ in range(4)] + [after() for _ in range(4)]
    types.FunctionType(code, globals())(functions, picks, out)
    return out


def clone(function, kwdefaults):
    copy = types.FunctionType(
        function.__code__, globals(), function.__name__, None, function.__closure__
    )
    copy.__kwdefaults__ = kwdefaults
    return copy


def check(name, out, expected):
    for i, value in enumerate(out):
        want = expected(i)
        assert value == want, (name, i, value, want)


def body(m, *, y, z, **kw):
    calls[0] += 1
    return m, y, z, kw.get("u")


def generator(m, *, y, z, **kw):
    calls[0] += 1
    yield m
    yield z


def make_closure():
    outer = "outer"

    def closure(m, *, y, z, **kw):
        calls[0] += 1
        return (lambda: (m, z, outer))()

    return closure


closure = make_closure()


def mixed(z):
    return {5: 1, "z": z}


def z_of(i):
    return 1 if i < SWITCH else 2


# The function runs once per call and its own result comes back.
for name, kwdefaults in (("int_key", mixed(2)), ("bytes_key", {b"z": 1, "z": 2})):
    out = run(name, lambda: clone(body, {"z": 1}), lambda: clone(body, dict(kwdefaults)))
    check(name, out, lambda i: (i, i, z_of(i), 1))
    assert calls[0] == COUNT, (name, calls[0])

out = run(
    "no_extra_keyword",
    lambda: clone(body, {"z": 1}),
    lambda: clone(body, mixed(2)),
    loop_without_extra_keyword,
)
check("no_extra_keyword", out, lambda i: (i, i, z_of(i), None))
assert calls[0] == COUNT, calls[0]

# A function whose frame is not simply run and returned from.
out = run(
    "generator", lambda: clone(generator, {"z": 1}), lambda: clone(generator, mixed(2))
)
check("generator", [list(g) for g in out], lambda i: [i, z_of(i)])
assert calls[0] == COUNT, calls[0]

out = run("closure", lambda: clone(closure, {"z": 1}), lambda: clone(closure, mixed(2)))
check("closure", out, lambda i: (i, z_of(i), "outer"))
assert calls[0] == COUNT, calls[0]


# The receiver is bound as the first argument.
def method(self, m, *, y, z, **kw):
    calls[0] += 1
    return self, m, z


out = run(
    "bound_method",
    lambda: types.MethodType(clone(method, {"z": 1}), "self"),
    lambda: types.MethodType(clone(method, mixed(2)), "self"),
)
check("bound_method", out, lambda i: ("self", i, z_of(i)))
assert calls[0] == COUNT, calls[0]


# Two classes would leave the loop on the type of the instance, before the
# binding. One instance whose `__kwdefaults__` dict changes in place does not.
instance_defaults = {"z": 1}


class Callable:
    def __call__(self, m, *, y, z, **kw):
        calls[0] += 1
        if m == SWITCH - 1:
            instance_defaults[5] = 1
            instance_defaults["z"] = 2
        return self, m, z

    __call__.__kwdefaults__ = instance_defaults


instance = Callable()
out = run("instance", lambda: instance, lambda: instance)
check("instance", out, lambda i: (instance, i, z_of(i)))
assert calls[0] == COUNT, calls[0]

# No value for `z`: the error names the function, and nothing runs.
MISSING = "body() missing 1 required keyword-only argument: 'z'"
out = run("missing", lambda: clone(body, {"z": 1}), lambda: clone(body, {"w": 1}))
check("missing", out, lambda i: (i, i, 1, 1) if i < SWITCH else MISSING)
assert calls[0] == SWITCH, calls[0]


# Binding compares such a key once per call, and calls no `__hash__`.
class Key:
    hashed = compared = 0

    def __hash__(self):
        Key.hashed += 1
        return hash("z")

    def __eq__(self, other):
        Key.compared += 1
        return other == "z"


# A TypeError out of `__eq__` is not a binding error: its text stays as it is.
class Raising(Key):
    __hash__ = Key.__hash__

    def __eq__(self, other):
        Key.compared += 1
        raise TypeError("no comparison")


for hot in (loop, loop_mapping, loop_many_keywords):
    for key, ran in ((Key, COUNT), (Raising, SWITCH)):
        name = hot.__name__ + "_" + key.__name__
        Key.hashed = Key.compared = 0
        out = run(name, lambda: clone(body, {"z": 1}), lambda: clone(body, {key(): 2}), hot)
        after = (lambda i: (i, i, 2, 1)) if key is Key else (lambda i: "no comparison")
        check(name, out, lambda i: (i, i, 1, 1) if i < SWITCH else after(i))
        assert calls[0] == ran, (name, calls[0])
        counts = Key.hashed, Key.compared
        assert counts == (4, COUNT - SWITCH), (name, counts)


# A comparison that assigns `__code__` leaves the running call alone: it goes on
# with the code it started with, and the next call gets the new one.
def other(m, *, y, z, **kw):
    calls[0] += 1
    return "other", m, z


class Swapping:
    def __init__(self):
        self.codes = [other.__code__, body.__code__]

    def __hash__(self):
        return hash("z")

    def __eq__(self, name):
        self.codes.reverse()
        self.function.__code__ = self.codes[1]
        return name == "z"


def swapping():
    key = Swapping()
    key.function = clone(body, {key: 2})
    return key.function


def after_swaps(i):
    # Each of the four functions is called every fourth time.
    return ("other", i, 2) if (i - SWITCH) // 4 % 2 else (i, i, 2, 1)


out = run("swapped_code", lambda: clone(body, {"z": 1}), swapping)
check("swapped_code", out, lambda i: (i, i, 1, 1) if i < SWITCH else after_swaps(i))
assert calls[0] == COUNT, calls[0]


# One function all the time, so the call can be inlined.
def positional(m, *, y, z):
    calls[0] += 1
    return m, y, z


for key, ran in ((Key, COUNT), (Raising, 0)):
    name = "positional_" + key.__name__
    one = clone(positional, {key(): 2, "y": 7})
    Key.compared = 0
    out = run(name, lambda: one, lambda: one, loop_positional)
    check(name, out, lambda i: (i, 7, 2) if ran else "no comparison")
    assert (calls[0], Key.compared) == (ran, COUNT), (name, calls[0], Key.compared)

print("OK")
