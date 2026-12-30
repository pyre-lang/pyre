# CPython-suite gap: test_generators drives next/send on short scripts and
# does not hot-loop `next(g)`, `g.__next__()`, and `g.send(x)` on one-yield,
# two-yield, sending, and raising generators.
# parity-tests reason: a compiled loop that resumes a generator through those
# three gateways must keep the generator's frame inlined and produce the same
# sums, StopIteration value, and exception type as the interpreter.
# A later section covers `yield from` into a raising delegate, with a handler
# around the `yield from` and with the caller catching, and recursive
# `yield from` that raises RecursionError.

N = 5000


def one_yield():
    i = 0
    while True:
        yield i
        i += 1


def two_yields():
    i = 0
    while True:
        yield i
        yield -i
        i += 1


def echo():
    v = 0
    while True:
        x = yield v
        v = v + 1 if x is None else x


def raiser():
    yield 1
    yield 2
    yield 3
    raise ValueError(7)


def finite():
    yield 10
    yield 20
    return 99


def sum_next(make):
    g = make()
    s = 0
    for _ in range(N):
        s += next(g)
    return s


def sum_dunder(make):
    g = make()
    s = 0
    for _ in range(N):
        s += g.__next__()
    return s


def sum_send_none(make):
    g = make()
    s = 0
    for _ in range(N):
        s += g.send(None)
    return s


assert (
    (sum_next(one_yield), sum_dunder(one_yield), sum_send_none(one_yield))
    == (12497500, 12497500, 12497500)
)
assert (
    (sum_next(two_yields), sum_dunder(two_yields), sum_send_none(two_yields))
    == (0, 0, 0)
)

g = echo()
next(g)
s = 0
for i in range(N):
    s += next(g)
g = echo()
g.__next__()
t = 0
for i in range(N):
    t += g.__next__()
g = echo()
next(g)
u = 0
for i in range(N):
    u += g.send(i)
assert (s, t, u) == (12502500, 12502500, 12497500)

g = finite()
s = 0
try:
    while True:
        s += next(g)
except StopIteration as e:
    assert (s, e.value, g.gi_frame is None) == (30, 99, True)

g = raiser()
s = 0
name = None
try:
    for _ in range(N):
        s += next(g)
except Exception as e:
    name = type(e).__name__
assert (s, name, g.gi_frame is None) == (6, "ValueError", True)


def inner(n):
    yield n
    if n % 3 == 0:
        raise ValueError(n)


def catching():
    n = 0
    while n < 20000:
        try:
            yield from inner(n)
        except ValueError as e:
            yield e.args[0]
        n += 1


s = 0
for v in catching():
    s += v
assert s == 266653333


def forwarding(n):
    yield from inner(n)


s_ok = 0
s_err = 0
for n in range(20000):
    try:
        for v in forwarding(n):
            s_ok += v
    except ValueError as e:
        s_err += e.args[0]
assert (s_ok, s_err) == (199990000, 66663333)


def h(n):
    yield n
    yield from h(n + 1)


for _ in range(3):
    try:
        list(h(0))
        raise AssertionError
    except RecursionError:
        pass
print("OK")
