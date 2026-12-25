# CPython-suite gap: test_patma checks the exception types of these errors,
# not the class name in the message after __instancecheck__ renamed the class.
# parity-tests reason: pins that MATCH_CLASS reads the class name when it
# raises, after the checks that can run Python code.
"""A class pattern error names the class as it is called when it is raised."""


class Meta(type):
    def __instancecheck__(cls, instance):
        cls.__name__ = "Renamed"
        return True


def accepts_none(subject, P):
    match subject:
        case P(a):
            return a


def repeats_an_attribute(subject, P):
    match subject:
        case P(a, real=b):
            return a, b


def message(function, match_args):
    P = Meta("Original", (), {"__match_args__": match_args})
    try:
        function(1, P)
    except TypeError as e:
        return str(e)
    return None


for _ in range(300):
    got = message(accepts_none, ())
    assert got == "Renamed() accepts 0 positional sub-patterns (1 given)", got
    got = message(repeats_an_attribute, ("real",))
    assert got == "Renamed() got multiple sub-patterns for attribute 'real'", got
print("OK")
