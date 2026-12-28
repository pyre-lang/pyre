# pyre-check: gate=1
# `raise`-style normalization of (class, tuple) passes the tuple's own items to
# the class; a subclass's __iter__ is not consulted.
import warnings

warnings.simplefilter("ignore")


class Items(tuple):
    def __iter__(self):
        raise AssertionError("__iter__ must not run")


def catch():
    try:
        yield
    except ValueError as e:
        yield e


gen = catch()
next(gen)
assert gen.throw(ValueError, Items((1, 2))).args == (1, 2)


# SyntaxError.__init__ replaces args and msg before it parses the details.
def reinit(details):
    e = SyntaxError("old", ("f", 1, 2, "t"))
    try:
        e.__init__("new", details)
    except TypeError as error:
        failure = str(error)
    else:
        failure = None
    assert e.args == ("new", details), e.args
    assert e.msg == "new", e.msg
    return e, failure


assert reinit(("f",))[1] == "function takes at least 4 arguments (1 given)"
assert (
    reinit(("f", 1, 2, "t", 3))[1]
    == "end_offset must be provided when end_lineno is provided"
)
e, failure = reinit(("f", 1, 2, "t", 3, 4, "meta"))
assert failure is None
assert (e.end_lineno, e.end_offset, e._metadata) == (3, 4, "meta")

# The constructor keeps the message it is given.
e = SyntaxError("Missing parentheses in call to 'exec'", ("f", 1, 1, "print 1"))
assert e.msg == "Missing parentheses in call to 'exec'"
