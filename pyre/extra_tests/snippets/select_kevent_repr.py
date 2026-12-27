# pyre-check: gate=1
# pyre-check: platforms=darwin
# pyre-check: pypy-diverges: `interp_kqueue.py W_Kevent` registers no
# `__repr__`, so pypy3 prints the default `<select.kevent object at 0x...>`.
# CPython-suite gap: nothing in test_kqueue reprs a kevent, passes an integer
# wider than a C int, gives `control` two bad arguments at once, interrupts it
# after a slow changelist, drops a kqueue without closing it, gives the type a
# `__del__`, or measures the memory of dropped kevent and poll objects.
# parity-tests reason: pyre's `select.kevent` had no `__repr__` at all, so the
# six fields a caller sets were invisible in any log line or test failure that
# printed the object.

import gc
import os
import resource
import select
import signal
import sys
import time

default = select.kevent(0)
assert repr(default) == (
    "<select.kevent ident=0 filter=-1 flags=0x1 fflags=0x0 data=0x0 udata=0x0>"
), repr(default)

full = select.kevent(
    ident=7,
    filter=select.KQ_FILTER_WRITE,
    flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE,
    fflags=5,
    data=12345,
    udata=0xDEADBEEF,
)
assert repr(full) == (
    "<select.kevent ident=7 filter=-2 flags=0x5 fflags=0x5 data=0x3039"
    " udata=0xdeadbeef>"
), repr(full)

# `data` is spelled as a `long long`, so a negative one reads as its two's
# complement rather than with a sign.
negative = select.kevent(0, data=-1)
assert "data=0xffffffffffffffff" in repr(negative), repr(negative)


def raises(exc, func, *args, message=None):
    try:
        func(*args)
    except exc as e:
        assert message is None or str(e) == message, str(e)
        return
    raise AssertionError(f"{exc.__name__} not raised")


# `fd` and `maxevents` are C ints, not truncated to one.
too_large = "Python int too large to convert to C int"
raises(OverflowError, select.kqueue.fromfd, 2**32 + 7, message=too_large)
kq = select.kqueue()
for wide in (2**40, -(2**40), 2**70):
    raises(OverflowError, kq.control, None, wide, 0, message=too_large)


# They, and an integer timeout, are read through `__index__` alone.
class Index:
    def __init__(self, value=0):
        self.value = value

    def __index__(self):
        return self.value

    def __int__(self):
        return -5

    def __float__(self):
        raise ZeroDivisionError


class OnlyInt:
    def __int__(self):
        return 0


fd = os.dup(kq.fileno())
wrapped = select.kqueue.fromfd(Index(fd))
assert wrapped.fileno() == fd
wrapped.close()
assert kq.control(None, Index(), Index()) == []
raises(TypeError, select.kqueue.fromfd, OnlyInt())
raises(TypeError, kq.control, None, OnlyInt(), 0)


class BadTimeout:
    def __index__(self):
        raise ZeroDivisionError

    __float__ = __index__


# The timeout is converted before the changelist is iterated or checked.
raises(ZeroDivisionError, kq.control, [object()], 0, BadTimeout())
raises(ZeroDivisionError, kq.control, 5, 0, BadTimeout())
raises(
    TypeError,
    kq.control,
    [object()],
    0,
    0,
    message="changelist must be an iterable of select.kevent objects",
)
raises(TypeError, kq.control, 5, 0, 0, message="changelist is not iterable")
for timeout in (-1, -0.5, -1e-12):
    raises(
        ValueError,
        kq.control,
        5,
        0,
        timeout,
        message="timeout must be positive or None",
    )
for timeout in (float("inf"), float("-inf"), 1e10, 2**40, 2**70):
    raises(
        OverflowError,
        kq.control,
        5,
        0,
        timeout,
        message="timestamp out of range for C PyTime_t",
    )
raises(
    ValueError,
    kq.control,
    5,
    0,
    float("nan"),
    message="Invalid value NaN (not a number)",
)
for timeout, name in ((OnlyInt(), "OnlyInt"), ("0", "str")):
    raises(
        TypeError,
        kq.control,
        5,
        0,
        timeout,
        message=f"timeout must be a real number or None, not {name}",
    )
raises(ValueError, kq.control, 5, -1, BadTimeout())
assert kq.control([], 0, 0) == []


# The timeout runs from the end of the changelist, also when a signal
# interrupts the wait.
class SlowChangelist:
    def __iter__(self):
        time.sleep(0.4)
        signal.setitimer(signal.ITIMER_REAL, 0.1)
        self.read_at = time.monotonic()
        return iter(())


signal.signal(signal.SIGALRM, lambda signum, frame: None)
slow = SlowChangelist()
assert kq.control(slow, 1, 0.4) == []
waited = time.monotonic() - slow.read_at
assert waited > 0.35, waited
kq.close()


def open_fds():
    return len(os.listdir("/dev/fd"))


# A kqueue nothing names any more closes its descriptor.
def drop_kqueues():
    for _ in range(20):
        select.kqueue()


before = open_fds()
drop_kqueues()
gc.collect()
gc.collect()
assert open_fds() == before, (before, open_fds())


# A `__del__` set on the type runs once, while the descriptor is still open.
closed_in_del = []
select.kqueue.__del__ = lambda self: closed_in_del.append(self.closed)
drop_kqueues()
gc.collect()
gc.collect()
del select.kqueue.__del__
assert closed_in_del == [False] * 20, closed_in_del


# One reached only by the running `control` call stays open during it.
class CollectingTimeout:
    def __float__(self):
        gc.collect()
        gc.collect()
        return 0.0


assert select.kqueue().control([], 1, CollectingTimeout()) == []
r, w = os.pipe()
os.write(w, b"x")


# The same for the map of a `poll` object.
def ready(timeout):
    poll = select.poll()
    poll.register(r, select.POLLIN)
    return poll.poll(timeout)


assert ready(CollectingTimeout()) == [(r, select.POLLIN)]


# The descriptors registered with a dropped `poll` object are freed with it.
# The first rounds grow the heap to its working size.
def drop_registered_polls(count):
    for _ in range(count):
        poll = select.poll()
        for fd in range(64):
            poll.register(fd)
    gc.collect()
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


maxrss_unit = 1 if sys.platform == "darwin" else 1024
before = drop_registered_polls(5_000)
grown = (drop_registered_polls(20_000) - before) * maxrss_unit
assert grown < 8 << 20, grown

print("OK")
