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
print("OK")
