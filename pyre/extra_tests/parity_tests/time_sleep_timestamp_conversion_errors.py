# pyre-check: requires-modules=select,_queue,_lsprof
# pyre-check: pypy-diverges[AssertionError]: pypy3's `timestamp_w` reports "timestamp is nan"
# and "timestamp %R too large to convert to C _PyTime_t", and its unchecked
# `sec * SECS_TO_NS` wraps `2**63//10**9+1` into a negative nanosecond count
# that then raises ValueError "sleep length must be non-negative". Its other
# timeouts go through `space.float_w` or `space.int`.
#
# CPython-suite gap: `test_time` only checks the overflow message through
# `_testinternalcapi._PyTime_FromSecondsObject`
# (`test_FromSecondsObject_float_overflow_message`), which pyre does not have.
# The suites of the other callers do not pass NaN, an infinity or an object
# that has only `__index__`, and none checks the order of `poll()` results.
#
# parity-tests reason: every function that takes a time or a timeout converts
# it to an int64 nanosecond count before anything else.  So NaN is a ValueError
# and a value outside `_PyTime_t` is OverflowError, including an integer whose
# seconds fit in i64 but whose nanoseconds do not, and `__index__` is tried
# before `__float__`.
import _lsprof
import _thread
import faulthandler
import os
import queue
import select
import signal
import sys
import time


def raises(exc, fn, *args, match=None):
    try:
        fn(*args)
    except exc as e:
        if match is not None:
            assert str(e) == match, (fn, args, str(e))
    else:
        raise AssertionError((fn, args, "did not raise", exc))


raises(ValueError, time.sleep, float("nan"), match="Invalid value NaN (not a number)")
raises(OverflowError, time.sleep, 2**80, match="timestamp out of range for C PyTime_t")
raises(OverflowError, time.sleep, -2**80, match="timestamp out of range for C PyTime_t")
raises(OverflowError, time.sleep, 1e300, match="timestamp out of range for C PyTime_t")
raises(OverflowError, time.sleep, -1e300, match="timestamp out of range for C PyTime_t")
raises(OverflowError, time.sleep, 1e20, match="timestamp out of range for C PyTime_t")
raises(
    OverflowError,
    time.sleep,
    2**63 // 10**9 + 1,
    match="timestamp out of range for C PyTime_t",
)
raises(ValueError, time.sleep, -1, match="sleep length must be non-negative")
# A float is rounded away from zero, so a tiny negative one stays negative.
raises(ValueError, time.sleep, -1e-12, match="sleep length must be non-negative")


class Index:
    def __index__(self):
        return 0

    def __float__(self):
        raise ZeroDivisionError


class Overflowing:
    def __index__(self):
        raise OverflowError("replaced")


assert time.sleep(Index()) is None
raises(
    OverflowError,
    time.sleep,
    Overflowing(),
    match="timestamp out of range for C PyTime_t",
)
assert time.sleep(0) is None


# The auditing event carries the unconverted argument, and comes first.
events = []


def hook(event, args):
    if event == "time.sleep":
        events.append(args)


sys.addaudithook(hook)
time.sleep(0)
raises(ValueError, time.sleep, -1)
raises(TypeError, time.sleep, "0", match="must be real number, not str")
assert events == [(0,), (-1,), ("0",)], events


class IndexFloat(float):
    def __index__(self):
        return 0


class OnlyFloat:
    def __float__(self):
        return 0.0


class OnlyInt:
    def __int__(self):
        return 0


class Failing:
    def __index__(self):
        raise TypeError("mine")


def check_conversion(name, call, not_a_number=None):
    """`call` with each value the shared conversion refuses or accepts."""
    out_of_range = "timestamp out of range for C PyTime_t"
    for value in (float("inf"), float("-inf"), 1e300, -1e300, 2**70, -(2**70)):
        raises(OverflowError, call, value, match=out_of_range)
    raises(OverflowError, call, Overflowing(), match=out_of_range)
    raises(ValueError, call, float("nan"), match="Invalid value NaN (not a number)")
    not_a_number = not_a_number or "must be real number, not {}"
    raises(TypeError, call, OnlyInt(), match=not_a_number.format("OnlyInt"))
    raises(TypeError, call, "0", match=not_a_number.format("str"))
    for value in (Index(), IndexFloat(-5.0), OnlyFloat()):
        try:
            call(value)
        except Exception as e:
            raise AssertionError((name, type(value).__name__, repr(e)))


def acquire_lock(timeout):
    return _thread.allocate_lock().acquire(True, timeout)


def acquire_rlock(timeout):
    return _thread.RLock().acquire(True, timeout)


for acquire in (acquire_lock, acquire_rlock):
    check_conversion(acquire.__name__, acquire)
    raises(OverflowError, acquire, 1e10, match="timestamp out of range for C PyTime_t")
    raises(TypeError, acquire, Failing(), match="mine")
    for value in (-2, -0.5, -1e-12):
        raises(
            ValueError,
            acquire,
            value,
            match="timeout value must be a non-negative number",
        )
    assert acquire(-1) and acquire(-1.0)
# The timeout is converted for a non-blocking call too.
raises(
    ValueError,
    _thread.allocate_lock().acquire,
    False,
    float("nan"),
    match="Invalid value NaN (not a number)",
)
raises(
    ValueError,
    _thread.allocate_lock().acquire,
    False,
    0,
    match="can't specify a timeout for a non-blocking call",
)


def join(timeout):
    gate = _thread.allocate_lock()
    gate.acquire()
    handle = _thread.start_joinable_thread(gate.acquire)
    try:
        handle.join(timeout)
        return handle.is_done()
    finally:
        gate.release()
        handle.join()


check_conversion("join", join)
assert not join(0) and not join(1e-9)


# A negative timeout waits for the end of the thread.
def join_short_thread(timeout):
    handle = _thread.start_joinable_thread(lambda: time.sleep(0.05))
    handle.join(timeout)
    return handle.is_done()


assert join_short_thread(-1) and join_short_thread(-0.5) and join_short_thread(None)


def queue_get(timeout):
    q = queue.SimpleQueue()
    q.put(1)
    return q.get(True, timeout)


check_conversion("queue", queue_get)
raises(TypeError, queue_get, Failing(), match="mine")
raises(ValueError, queue_get, -1, match="'timeout' must be a non-negative number")
# Rounded up to 0.
assert queue_get(-1e-12) == 1

raises(
    ValueError,
    faulthandler.dump_traceback_later,
    0,
    match="timeout must be greater than 0",
)


def dump_later(timeout):
    with open(os.devnull, "w") as file:
        try:
            faulthandler.dump_traceback_later(timeout, file=file)
        except ValueError as e:
            # `check_conversion` passes objects that stand for 0.
            if str(e) != "timeout must be greater than 0":
                raise
        finally:
            faulthandler.cancel_dump_traceback_later()


check_conversion("dump_traceback_later", dump_later)
order = []


class Later:
    def __index__(self):
        order.append("timeout")
        return 60


class Flag:
    def __init__(self, name):
        self.name = name

    def __bool__(self):
        order.append(self.name)
        return False


with open(os.devnull, "w") as file:
    faulthandler.dump_traceback_later(Later(), Flag("repeat"), file, Flag("exit"))
    faulthandler.cancel_dump_traceback_later()
    # Rounded up to a microsecond.
    faulthandler.dump_traceback_later(1e-12, file=file)
    faulthandler.cancel_dump_traceback_later()
assert order == ["repeat", "exit", "timeout"], order

real_or_none = "timeout must be a real number or None, not {}"
if hasattr(select, "poll"):
    check_conversion("select", lambda t: select.select([], [], [], t), real_or_none)
    raises(OverflowError, select.select, [], [], [], 2**40)
    for value in (-1, -0.5, -1e-12):
        raises(
            ValueError,
            select.select,
            [],
            [],
            [],
            value,
            match="timeout must be non-negative",
        )
    order = []

    class Fds:
        def __init__(self, name):
            self.name = name

        def __iter__(self):
            order.append(self.name)
            return iter(())

    class Timeout:
        def __float__(self):
            order.append("timeout")
            return 0.0

    select.select(Fds("r"), Fds("w"), Fds("x"), Timeout())
    assert order == ["timeout", "r", "w", "x"], order

    poll = select.poll()
    pipes = [os.pipe() for _ in range(8)]
    for r, w in pipes:
        os.write(w, b"x")
        poll.register(r, select.POLLIN)
    check_conversion("poll", poll.poll, real_or_none)
    # The ready descriptors come in the order of registration.
    fds = [r for r, _ in pipes]
    assert [fd for fd, _ in poll.poll(0)] == fds
    poll.modify(fds[3], select.POLLIN | select.POLLPRI)
    poll.unregister(fds[2])
    poll.register(fds[2], select.POLLIN)
    fds.append(fds.pop(2))
    for timeout in (0, None, -1, -0.5, 0.5, 2**31 - 1):
        assert [fd for fd, _ in poll.poll(timeout)] == fds, timeout
    # `ppoll()` takes more milliseconds than `poll()`.
    try:
        assert [fd for fd, _ in poll.poll(2**40)] == fds
        assert sys.platform != "darwin"
    except OverflowError as e:
        assert str(e) == "timeout is too large", e
    for r, w in pipes:
        os.close(r)
        os.close(w)
    # A fraction of a millisecond is waited for.
    started = time.monotonic()
    assert select.poll().poll(20.4) == []
    assert time.monotonic() - started >= 0.0204

if hasattr(signal, "setitimer"):

    def setitimer(seconds):
        signal.setitimer(signal.ITIMER_VIRTUAL, seconds)
        signal.setitimer(signal.ITIMER_VIRTUAL, 0)

    check_conversion("setitimer", setitimer)
    check_conversion(
        "setitimer interval",
        lambda t: signal.setitimer(signal.ITIMER_VIRTUAL, 0, t),
    )
    raises(signal.ItimerError, setitimer, -1)
    # Rounded up to a microsecond, so the timer is armed.
    signal.setitimer(signal.ITIMER_VIRTUAL, 100, 1e-9)
    assert signal.setitimer(signal.ITIMER_VIRTUAL, 0)[1] == 1e-6

if hasattr(time, "clock_settime"):

    # `CLOCK_MONOTONIC` cannot be set.
    def clock_settime(seconds):
        try:
            time.clock_settime(time.CLOCK_MONOTONIC, seconds)
        except OSError:
            return
        raise AssertionError("the monotonic clock was set")

    check_conversion("clock_settime", clock_settime)
    raises(
        TypeError,
        time.clock_settime,
        1.5,
        0,
        match="'float' object cannot be interpreted as an integer",
    )
    raises(
        OverflowError,
        time.clock_settime,
        2**40,
        0,
        match="signed integer is greater than maximum",
    )


# A C `int` argument passes on an OverflowError raised by `__index__`; a
# timeout replaces it (`check_conversion`).
class RaisesOverflow:
    def __index__(self):
        raise OverflowError("raised by __index__")


raises(
    OverflowError,
    _thread.interrupt_main,
    RaisesOverflow(),
    match="raised by __index__",
)
if hasattr(time, "clock_settime"):
    raises(
        OverflowError,
        time.clock_settime,
        RaisesOverflow(),
        0,
        match="raised by __index__",
    )


# Without a `timeunit` an external timer returns seconds.
def profile(step, timeunit):
    now = 0

    def timer():
        nonlocal now
        now += step
        return now

    def profiled():
        pass

    profiler = _lsprof.Profiler(timer, timeunit)
    profiler.enable(builtins=False)
    profiled()
    profiler.disable()
    (entry,) = [e for e in profiler.getstats() if e.code is profiled.__code__]
    return entry.totaltime


assert profile(0.5, 0.0) == 0.5
assert profile(1, 0.0) == 1.0
assert profile(1, 0.25) == 0.25

print("OK")
