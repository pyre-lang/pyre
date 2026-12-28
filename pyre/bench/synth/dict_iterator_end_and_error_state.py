# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=main
# An exhausted dict iterator stays exhausted, a size-change error stays, and a
# key deleted and re-inserted during a walk does not stop it.


class C:
    pass


def plain():
    return {"a": 1, "b": 2, "c": 3}


def ints():
    return {1: 1, 2: 2, 3: 3}


def objects():
    return {(1,): 1, "b": 2, 3: 3}


def instance():
    c = C()
    c.a = 1
    c.b = 2
    c.c = 3
    return c.__dict__


WALKS = (
    iter,
    lambda d: iter(d.values()),
    lambda d: iter(d.items()),
    reversed,
    lambda d: reversed(d.items()),
)


def step(it):
    try:
        next(it)
    except (StopIteration, RuntimeError) as e:
        return type(e).__name__, str(e)
    return "item", ""


SIZE = ("RuntimeError", "dictionary changed size during iteration")
KEYS = ("RuntimeError", "dictionary keys changed during iteration")
STOP = ("StopIteration", "")
ITEM = ("item", "")


def main(n):
    for _ in range(n):
        for make in (plain, ints, objects, instance):
            new = 9 if make is ints else "z"
            for walk in WALKS:
                d = make()
                it = walk(d)
                assert step(it) == ITEM
                d[new] = 0
                assert step(it) == SIZE
                del d[new]
                assert step(it) == SIZE
                assert it.__length_hint__() == 0

                d = make()
                it = walk(d)
                assert len(list(it)) == 3
                d[new] = 0
                assert step(it) == STOP
                assert it.__length_hint__() == 0
                assert it.__reduce__()[1] == ([],)


main(300)

for make in (plain, ints, objects):
    d = make()
    it = iter(d)
    first, second, third = d
    assert next(it) == first
    value = d.pop(second)
    d[second] = value
    assert list(it) == [third, second]

    # A new entry behind the last one handed out.
    d = make()
    it = iter(d)
    for _ in range(3):
        next(it)
    del d[third]
    d[third] = 0
    assert step(it) == KEYS
    assert step(it) == STOP

for walk in (iter, lambda d: iter(d.values()), lambda d: iter(d.items())):
    d = {0: 0}
    it = walk(d)
    next(it)
    del d[0]
    d[0] = 0
    assert step(it) == KEYS
    assert step(it) == STOP

d = plain()
it = iter(d)
d["z"] = 0
try:
    it.__reduce__()
except RuntimeError as e:
    assert str(e) == SIZE[1]
else:
    raise AssertionError("__reduce__ after a size change")

print("PASS")
