# CPython-suite gap: no CPython test collects between the allocation of an exception's operand and its instance.
# parity-tests reason: this guards a moving-GC allocation invariant.
# parity-env: PYPY_GC_NURSERY=4096
# parity-env: MAJIT_GC_NURSERY_POISON=1

"""An exception built by the interpreter keeps the young objects it is given.

`attribute_error_with_context` holds the receiver and the name across the
allocation of the message and the args list; `stop_iteration_with_value` holds
the return value across the allocation of the args list. The nursery is small,
so a repeated body meets a collection at each of those allocations.
"""


class Missing:
    def __init__(self, tag):
        self.tag = tag


def generator(tag):
    yield
    return [tag, str(tag)]


for i in range(3000):
    receiver = Missing([i])
    try:
        receiver.absent
    except AttributeError as exc:
        assert exc.name == "absent", (i, exc.name)
        assert exc.obj is receiver, i
        assert receiver.tag == [i], i
        assert str(exc) == "'Missing' object has no attribute 'absent'", (i, exc)
    else:
        raise AssertionError(i)

    g = generator(i)
    g.send(None)
    try:
        g.send(None)
    except StopIteration as exc:
        assert exc.value == [i, str(i)], (i, exc.value)
        assert exc.args == ([i, str(i)],), (i, exc.args)
    else:
        raise AssertionError(i)

print("OK")
