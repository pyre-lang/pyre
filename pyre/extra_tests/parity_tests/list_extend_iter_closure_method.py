# CPython-suite gap: no test fills a list from an iterator whose `__next__`
# calls a method with a closure while that call runs inside a residual call.
# parity-tests reason: the call helper that binds the arguments returns the new
# callee frame to its caller. It has to return the frame alone: only the
# caller decides between running it and wrapping it in a generator.

import gc


class Reader:
    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return self

    def readline(self):
        n = self.n
        step = lambda: self.n - 1
        if n <= 0:
            return None
        self.n = step()
        return n

    def __next__(self):
        line = self.readline()
        if line is None:
            raise StopIteration
        return line


gc.collect()
for n in (0, 1, 7, 5000):
    out = list(Reader(n))
    assert out == list(range(n, 0, -1)), (n, len(out))


# A `next` that fails before it runs any code: the error is made while the
# drain is traced, and has to come out as the exception.
class NoArguments:
    def __iter__(self):
        return self

    __next__ = lambda: 1


class NoGetter(NoArguments):
    __next__ = property()


for cls, error in ((NoArguments, TypeError), (NoGetter, AttributeError)):
    for drain in (list, lambda it: list(enumerate(it))):
        for _ in range(1500):
            try:
                drain(cls())
            except error:
                pass
            else:
                assert False, "no error"


# The same errors when the class changes while the drain runs, at each step
# around the one that is traced. The new `__next__` is the first function made
# from its code object, so its name strings are made there too: every round
# compiles the source again.
source = """
class Changing:
    i = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.i += 1
        if self.i == at:
            Changing.__next__ = NEXT
        if self.i > 4000:
            raise StopIteration
        return self.i
"""
for new_next, message in (
    ("lambda: 1", "takes 0 positional arguments but 1 was given"),
    ("lambda self, a: 1", "missing 1 required positional argument: 'a'"),
):
    for at in range(1034, 1047):
        namespace = {"at": at}
        exec(source.replace("NEXT", new_next), namespace)
        try:
            list(namespace["Changing"]())
        except TypeError as e:
            assert str(e) == "Changing.__next__.<locals>.<lambda>() " + message, str(e)
        else:
            assert False, at


# A set drained from bytes: the item of the iterator is read through a function
# pointer that has no address while the drain is traced.
def union(items):
    for _ in range(6000):
        result = {1, 2}.union(items)
    return result


for items in (b"ab", bytearray(b"ab")):
    assert union(items) == {1, 2, 97, 98}


# A tuple of five items or more is not appended item by item: an empty list
# takes the storage kind of all its items at once.  The reserved slots, and the
# storage kind after an append of another type, have to stay the same.
def slots(items):
    if not hasattr(items, "__sizeof__"):  # PyPy lists have no such method
        return None
    return (items.__sizeof__() - [].__sizeof__()) // tuple.__itemsize__


def fill(source, times):
    for _ in range(times):
        made = list(source)
        added = []
        added += source
        cleared = [1, 2, 3]
        cleared.clear()
        cleared.extend(source)
        behind = [None]
        behind += source
    return made, added, cleared, behind


for n in (4, 5, 6, 7, 101):
    for source in (
        tuple(range(n)),
        tuple(i + 0.5 for i in range(n)),
        tuple(str(i) for i in range(n)),
        tuple(b"%d" % i for i in range(n)),
        tuple((i,) for i in range(n)),
        tuple(range(n - 1)) + ("last",),
    ):
        made, added, cleared, behind = fill(source, 3000)
        print(n, [slots(x) for x in (made, added, cleared, behind)])
        for items in (made, added, cleared, behind[1:]):
            assert tuple(items) == source, (n, items)
            assert all(a is b for a, b in zip(items, source) if type(a) is tuple)
            items.append(None)
            assert tuple(items) == source + (None,), (n, items)
print("OK")
