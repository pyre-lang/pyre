# CPython-suite gap: test_threading_local checks arguments of a subclass `__init__`, not one that raises in a second thread.
# parity-tests reason: a failed `__init__` must leave no half-initialized dictionary in the per-thread cache.
# pyre-check: pypy-diverges[AssertionError]: pypy3 answers the next access from the dictionary that the failed `__init__` filled
import threading
import _thread

calls = []


class Local(_thread._local):
    def __init__(self):
        calls.append(1)
        self.half = len(calls)
        if len(calls) == 2:
            raise ValueError("boom")


x = Local()
errors = []
halves = []


def worker():
    try:
        x.half
    except BaseException as e:
        errors.append(e)
    try:
        halves.append(x.half)
    except BaseException as e:
        errors.append(e)


t = threading.Thread(target=worker)
t.start()
t.join()
assert len(errors) == 1, errors
assert isinstance(errors[0], ValueError)
assert str(errors[0]) == "boom"
assert halves == [3], halves
assert len(calls) == 3
print("OK")
