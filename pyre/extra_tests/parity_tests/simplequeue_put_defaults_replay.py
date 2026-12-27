# CPython-suite gap: test_queue reaches this only through
# `CSimpleQueueTest.test_reentrancy`, which reads as a finalizer-ordering test
# and reports it as a 10000-element list diff -- it names neither the replayed
# call nor the argument shape that causes it.
# parity-tests reason: the defect is a miscompile, so it needs a fixture that
# runs the loop hot on both backends and checks a count that the interpreter
# and the compiled trace must agree on. The `__new__` calls pin the same
# agreement for the class test in front of a builtin constructor.

"""A hot loop must call its producer exactly once per iteration.

`SimpleQueue.put` is declared `put(item, block=True, timeout=None)`; the two
trailing arguments are accepted and ignored, because an unbounded queue never
blocks. Writing `put(v)` therefore leaves the call site to fill both defaults
in, and that is the shape this guards.

When such a call is compiled into a hot loop, the call feeding it must not be
re-executed. `Counter.next` is deliberately side-effecting, so a replay shows
up twice over: as a producer count that exceeds the iteration count, and as a
value that is generated but never queued -- which shifts every later result by
one rather than reordering a pair.

A plain function call in the producer position does not reproduce it; the call
has to go through the method path, which is why this uses a bound method.

The count is small enough to stay fast and large enough for the loop to be
compiled and left at least once.
"""

import queue

LIMIT = 1500


class Counter:
    def __init__(self):
        self.n = 0

    def next(self):
        value = self.n
        self.n += 1
        return value


def main():
    q = queue.SimpleQueue()
    counter = Counter()
    results = []

    while True:
        q.put(counter.next())
        results.append(q.get())
        if results[-1] >= LIMIT:
            break

    assert counter.n == len(results), (
        "the producer ran more often than the loop body",
        counter.n,
        len(results),
    )
    expected = list(range(LIMIT + 1))
    assert results == expected, (
        "a produced value never reached the queue",
        next(
            (i, results[i], expected[i])
            for i in range(len(results))
            if results[i] != expected[i]
        ),
    )



def put_through_callee(q, value):
    q.put(value, block=True)


def feed(q, counter, limit):
    """Make the same calls from a generator body and from its callee.

    The loop that consumes this inlines the generator body, so the argument
    binder of each `put` runs below a frame that is itself inlined. The call is
    resumed once the binder has returned, and must neither bind nor put twice.
    """
    for _ in range(limit):
        q.put(counter.next())
        q.put(counter.next(), block=True)
        put_through_callee(q, counter.next())
        yield q.get()


def generator_main():
    q = queue.SimpleQueue()
    counter = Counter()
    results = []
    for value in feed(q, counter, LIMIT):
        results.append(value)
        results.append(q.get())
        results.append(q.get())
    assert q.empty()
    assert counter.n == 3 * LIMIT, ("the producer ran again", counter.n)
    assert results == list(range(3 * LIMIT)), "a value was lost or put twice"


class Foreign:
    pass


class OwnDict(dict):
    pass


class OwnError(ValueError):
    pass


REFUSAL = "(Foreign): Foreign is not a subtype of "


def dict_new(cls):
    return dict.__new__(cls)


def error_new(cls):
    return ValueError.__new__(cls, 1)


def foreign_from_the_start():
    """The class test of a builtin `__new__` runs before the compiled body."""
    for _ in range(LIMIT):
        try:
            result = tuple.__new__(Foreign, ())
        except TypeError as e:
            assert REFUSAL in str(e), e
        else:
            raise AssertionError(type(result))
        try:
            result = dict.__new__(cls=dict)
        except TypeError:
            pass
        else:
            raise AssertionError(type(result))


def foreign_after_warmup():
    """A loop compiled for one class leaves for another one."""
    for new, owner, own in (
        (dict_new, dict, OwnDict),
        (error_new, ValueError, OwnError),
    ):
        for cls in (owner, own, Foreign, own, Foreign):
            for _ in range(LIMIT):
                try:
                    result = new(cls)
                except TypeError as e:
                    assert cls is Foreign and REFUSAL in str(e), e
                else:
                    assert cls is not Foreign and type(result) is cls, type(result)


main()
generator_main()
foreign_from_the_start()
foreign_after_warmup()
print("OK")
