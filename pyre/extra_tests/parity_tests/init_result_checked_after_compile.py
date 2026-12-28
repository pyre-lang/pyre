# pyre-check: pypy-diverges[AssertionError]: pins 3.15's "not 'int'" suffix of the TypeError; pypy3 stops at "should return None"
# CPython-suite gap: no test returns a value from `__init__` after the class call has been compiled for one that returned None.
# parity-tests reason: a compiled class call that saw `__init__` return None must still check later results.
"""`type.__call__` refuses an `__init__` result other than None in a compiled loop."""

N = 3000
log = []


class Returns:
    def __new__(cls, value):
        log.append("new")
        return object.__new__(cls)

    def __init__(self, value):
        log.append("init")
        return value


class ReturnsObjectNew:
    def __init__(self, value):
        log.append("init")
        return value


class ReturnsBuiltinNew(list):
    def __init__(self, value):
        log.append("init")
        return value[0]


# One code object per class: a loop shared by the three is compiled for the
# first of them.
RETURNS = """
def returns(values):
    messages = []
    for value in values:
        try:
            {0}(value)
        except TypeError as exc:
            messages.append(str(exc))
    return messages
"""

for cls in (Returns, ReturnsObjectNew, ReturnsBuiltinNew):
    values = [None] * N + [1, None, "x"] * 60
    if cls is ReturnsBuiltinNew:
        values = [[value] for value in values]
    exec(RETURNS.format(cls.__name__))
    log.clear()
    messages = returns(values)
    assert messages == [
        "__init__() should return None, not 'int'",
        "__init__() should return None, not 'str'",
    ] * 60, (cls, len(messages))
    assert log.count("init") == N + 180

print("OK")
