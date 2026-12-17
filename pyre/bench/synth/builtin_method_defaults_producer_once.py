# pyre-check: max-pypy-ratio=16
# pyre-check: requires-modules=_queue
# A hot loop must call its producer exactly once per iteration when the
# consumer is a bound method whose trailing defaults the binder fills.
#
# `SimpleQueue.put(item, block=True, timeout=None)` is the builtin shape;
# `Sink.put` is the same signature on a plain Python method.  Both are
# called as `put(counter.next())` so the two defaults stay with the binder.
# `Counter.next` is side-effecting: a guard / resume / declined wrapper
# walk that re-enters at or before that call shows up as a producer count
# past the iteration count (`cut_declined_subwalk` / `do_residual_call` /
# `make_result_of_lastop`).
import queue

LIMIT = 1500


class Counter:
    def __init__(self):
        self.n = 0

    def next(self):
        value = self.n
        self.n += 1
        return value


class Sink:
    def __init__(self):
        self.items = []

    def put(self, item, block=True, timeout=None):
        self.items.append(item)

    def get(self):
        return self.items.pop(0)


def run(put, get, limit):
    counter = Counter()
    results = []
    while True:
        put(counter.next())
        results.append(get())
        if results[-1] >= limit:
            break
    assert counter.n == len(results), (
        "the producer ran more often than the loop body",
        counter.n,
        len(results),
    )
    expected = list(range(limit + 1))
    assert results == expected, (
        "a produced value never reached the sink",
        next(
            (i, results[i], expected[i])
            for i in range(len(results))
            if results[i] != expected[i]
        ),
    )
    return counter.n, len(results), results[0], results[-1]


def _age_out_of_nursery():
    # Promote live W_Code / bound-method targets (GUARD_VALUE /
    # make_a_counter_per_value, keyed by address) out of the nursery before
    # the measured loops. A minor collection inside the 200-failure bridge
    # burst moves a still-young target and restarts its counter (e.g. 404 ->
    # 526 at a 4 MiB nursery with cold __pycache__).
    try:
        import gc as _gc

        _gc.collect(0)
        return
    except ImportError:
        pass
    i = 0
    while i < 600:
        dropped = (None,) * 2000
        i += 1


def main():
    q = queue.SimpleQueue()
    sink = Sink()
    _age_out_of_nursery()
    print(*run(q.put, q.get, LIMIT))
    print(*run(sink.put, sink.get, LIMIT))


main()
