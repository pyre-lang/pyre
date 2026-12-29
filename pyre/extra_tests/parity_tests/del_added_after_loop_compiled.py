# pyre-check: pypy-diverges[AssertionError]: pypy3 warns that a `__del__` added to an existing type "will not be called" and never calls it
# CPython-suite gap: no test assigns `__del__` to an existing class and then
# instantiates it again from a loop that ran before the assignment.
# parity-tests reason: compiled code folds `W_TypeObject.hasuserdel`, so a
# `__del__` assigned after the loop was compiled must invalidate it; otherwise
# the instances created from then on never reach the finalizer queue.
import gc


def check(cls):
    hits = [0]

    def run(n):
        for _ in range(n):
            cls()

    def finalize(self):
        hits[0] += 1

    run(20000)
    gc.collect()
    assert hits[0] == 0, (cls.__name__, hits[0])
    cls.__del__ = finalize
    run(5000)
    for _ in range(5):
        gc.collect()
    assert hits[0] == 5000, (cls.__name__, hits[0])


class Plain:
    pass


class Slots:
    __slots__ = ("a",)


class Int(int):
    pass


class Dict(dict):
    pass


class Property(property):
    pass


for cls in (Plain, Slots, Int, Dict, Property):
    check(cls)

print("OK")
