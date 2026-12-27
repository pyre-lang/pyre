# CPython-suite gap: test_threading and test_thread check `_thread.local`
# isolation, but do not grow a per-context list of locals past the shrink
# threshold while some of them die.
# parity-tests reason: `ExecutionContext._thread_local_objs` is a
# `WRefShrinkList`; dead weakrefs must be dropped at `_next_shrink` without
# dropping the locals the thread still holds.
import gc
import threading
import weakref
import _thread


class Value(object):
    def __init__(self, n):
        self.n = n


def create_batch(kept, value_refs, count=400):
    for i in range(count):
        loc = _thread._local()
        if i % 10 == 0:
            loc.n = i
            loc.v = Value(i)
            kept.append(loc)
            value_refs.append(weakref.ref(loc.v))
        if (i + 1) % 100 == 0:
            gc.collect()
    for loc in kept:
        assert loc.v.n == loc.n


kept = []
value_refs = []
errors = []


def worker():
    try:
        create_batch(kept, value_refs)
    except Exception as e:
        errors.append(e)


t = threading.Thread(target=worker)
t.start()
t.join()
assert not errors

gc.collect()
gc.collect()
for r in value_refs:
    assert r() is None
for loc in kept:
    assert not hasattr(loc, "v")
    assert not hasattr(loc, "n")

main_kept = []
main_refs = []
create_batch(main_kept, main_refs)
for loc in main_kept:
    assert loc.v.n == loc.n
for r in main_refs:
    assert r() is not None

print("OK")
