# CPython-suite gap: test_generators drives next/send on short scripts and
# does not hot-loop `next(g)`, `g.__next__()`, and `g.send(x)` on one-yield,
# two-yield, sending, and raising generators.
# parity-tests reason: a compiled loop that resumes a generator through those
# three gateways must keep the generator's frame inlined and produce the same
# sums, StopIteration value, and exception type as the interpreter.
# A later section covers `yield from` into a raising delegate, with a handler
# around the `yield from` and with the caller catching, and recursive
# `yield from` that raises RecursionError.
# The last section calls a generator, coroutine and async generator function from
# its own body: the call returns a new object and does not run the body.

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

def count_down(n):
    if n:
        for x in count_down(n - 1):
            yield x
    yield n


def walk(node):
    if node is not None:
        for x in walk(node[0]):
            yield x
        yield node[1]
        for x in walk(node[2]):
            yield x


def build(lo, hi):
    if lo >= hi:
        return None
    mid = (lo + hi) // 2
    return build(lo, mid), mid, build(mid + 1, hi)


async def depth(n):
    if n:
        return await depth(n - 1) + 1
    return 0


async def async_count_down(n):
    if n:
        async for x in async_count_down(n - 1):
            yield x
    yield n


async def collect(n):
    result = []
    async for x in async_count_down(n):
        result.append(x)
    return result


def drive(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("the coroutine suspended")


TREE = build(0, 15)
for _ in range(2000):
    seen = []
    for x in count_down(1):
        seen.append(x)
    assert seen == [0, 1], seen
    seen = []
    for x in count_down(3):
        seen.append(x)
    assert seen == [0, 1, 2, 3], seen
    seen = []
    for x in walk(TREE):
        seen.append(x)
    assert seen == list(range(15)), seen
    assert drive(depth(5)) == 5
    assert drive(collect(3)) == [0, 1, 2, 3]
print("OK")
