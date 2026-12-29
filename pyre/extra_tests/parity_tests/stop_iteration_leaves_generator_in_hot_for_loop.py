# CPython-suite gap: test_generator_stop checks the conversion once, never in a compiled loop.
# parity-tests reason: a StopIteration raised in a generator body must reach a compiled `for` loop as RuntimeError; it is not the end of the iteration.


class Stop(StopIteration):
    pass


class Other(Exception):
    def __init__(self, value):
        self.value = value


def raises(kind, value):
    yield value
    raise kind(value)


def leaks_from_next(value):
    yield value
    next(iter(()))


def count(make, n):
    converted = kept = ended = 0
    for i in range(n):
        try:
            for x in make(i):
                assert x == i
            ended += 1
        except RuntimeError as e:
            assert str(e) == "generator raised StopIteration", e
            assert isinstance(e.__cause__, StopIteration), e.__cause__
            assert e.__cause__ is e.__context__
            converted += 1
        except (KeyError, Other):
            kept += 1
    return converted, kept, ended


print(count(lambda i: raises(StopIteration, i), 4000))
print(count(lambda i: raises(Stop, i), 4000))
print(count(leaks_from_next, 4000))
print(count(lambda i: raises(KeyError, i), 4000))
# The class changes after the loop is compiled.
print(count(lambda i: raises(KeyError if i < 3000 else StopIteration, i), 6000))
print(count(lambda i: raises(Other if i < 3000 else Stop, i), 6000))
print(count(lambda i: raises((KeyError, StopIteration, Other, Stop)[i % 4], i), 6000))


def finished(kinds, n):
    for i in range(n):
        it = raises(kinds[i * len(kinds) // n], i)
        try:
            for x in it:
                assert x == i
            assert False, "the generator did not raise"
        except (KeyError, IndexError, RuntimeError):
            pass
        # A generator that raised is finished; it does not run again.
        assert it.gi_frame is None
        assert next(it, "end") == "end"


finished((KeyError, IndexError, StopIteration, Stop), 12000)
print("OK")
