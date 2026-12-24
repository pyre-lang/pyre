# CPython-suite gap: exception context tests do not raise through a callee that
# was compiled on its own and called from another compiled loop.
# parity-tests reason: such a callee finishes with an exception whose instance
# was never built (`OperationError(w_type, None)`). The caller's trace must
# build it before storing `__context__`.

def callee(n):
    i = 0
    while i < n:
        i += 1
    return next(iter(()))


def caller(n):
    caught = 0
    last = None
    for _ in range(n):
        try:
            callee(3)
        except StopIteration as e:
            caught += 1
            last = e
    return caught, last


for n in (10, 3000, 3000):
    caught, last = caller(n)
    assert caught == n
    assert type(last) is StopIteration and last.args == () and last.value is None
    assert last.__context__ is None

try:
    raise KeyError("outer")
except KeyError as outer:
    caught, last = caller(3000)
    assert caught == 3000
    assert last.__context__ is outer
print("OK")
