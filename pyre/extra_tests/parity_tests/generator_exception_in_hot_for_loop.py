# CPython-suite gap: no suite test consumes a raising generator in a `for` loop often enough to compile it.
# parity-tests reason: an exception raised by a generator must leave the compiled `for` loop that consumes it; it is not the end of the iteration.


def boom(n):
    yield 1
    raise KeyError(n)


def caught_around_the_loop(n):
    count = 0
    for i in range(n):
        try:
            for x in boom(20):
                pass
        except KeyError as e:
            assert e.args == (20,)
            count += 1
    return count


def consume():
    for x in boom(20):
        pass
    return "exhausted"


def caught_in_the_caller(n):
    count = 0
    for i in range(n):
        try:
            consume()
        except KeyError as e:
            assert e.args == (20,)
            count += 1
    return count


def sometimes(i):
    yield i
    if i % 3 == 0:
        raise ValueError(i)


def raises_or_ends(n):
    raised = ended = 0
    for i in range(n):
        try:
            for x in sometimes(i):
                pass
            ended += 1
        except ValueError as e:
            assert e.args == (i,)
            raised += 1
    return raised, ended


print(caught_around_the_loop(4000))
print(caught_in_the_caller(4000))
print(raises_or_ends(6000))
print("OK")
