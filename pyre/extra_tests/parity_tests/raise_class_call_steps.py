# CPython-suite gap: raise tests do not hot-loop a class operand whose constructor misbehaves.
# parity-tests reason: pins the order and the errors of the steps around the class call.
# pyre-check: pypy-diverges[AssertionError]: pypy3 calls the cause class before the raised class.
"""`raise C` and `raise C from D` in a compiled loop: call, result check, cause, normalize."""

try:
    import pypyjit

    pypyjit.set_param("threshold=13,function_threshold=17,trace_eagerness=2")
except ImportError:
    pass

N = 3000
log = []


class Plain(Exception):
    def __init__(self):
        log.append("Plain")


class Cause(Exception):
    def __init__(self):
        log.append("Cause")


class AnswersInt(Exception):
    def __new__(cls):
        log.append("AnswersInt")
        return 5


class AnswersOther(Exception):
    def __new__(cls):
        return ValueError("other")


def raise_plain():
    raise Plain


def raise_from_class():
    raise Plain from Cause


def raise_from_none():
    raise Plain from None


def raise_from_int():
    raise Plain from 42


def raise_int_from_class():
    raise 5 from Cause


def raise_answers_int():
    raise AnswersInt


def raise_answers_int_from_class():
    raise AnswersInt from Cause


def raise_answers_other():
    raise AnswersOther


def observe(fn):
    seen = set()
    for _ in range(N):
        log.clear()
        try:
            fn()
        except BaseException as exc:
            seen.add(
                (type(exc).__name__, type(exc.__cause__).__name__,
                 exc.__suppress_context__, tuple(log))
            )
    assert len(seen) == 1, (fn.__name__, seen)
    return seen.pop()


assert observe(raise_plain) == ("Plain", "NoneType", False, ("Plain",))
assert observe(raise_from_class) == ("Plain", "Cause", True, ("Plain", "Cause"))
assert observe(raise_from_none) == ("Plain", "NoneType", True, ("Plain",))
assert observe(raise_from_int) == ("TypeError", "NoneType", False, ("Plain",))
assert observe(raise_int_from_class) == ("TypeError", "NoneType", False, ())
assert observe(raise_answers_int) == ("TypeError", "NoneType", False, ("AnswersInt",))
assert observe(raise_answers_int_from_class) == (
    "TypeError", "NoneType", False, ("AnswersInt",)
)
assert observe(raise_answers_other) == ("TypeError", "NoneType", False, ())


class Counts(Exception):
    made = 0

    def __init__(self):
        # The guard on this branch fails inside the constructor that the raise calls.
        Counts.made += 1
        self.serial = Counts.made
        if Counts.made % 7 == 0:
            self.seventh = True


def count_sevenths():
    total = sevenths = 0
    for _ in range(N):
        try:
            raise Counts
        except Counts as exc:
            total += exc.serial
            if hasattr(exc, "seventh"):
                sevenths += 1
    return total, sevenths


assert count_sevenths() == (N * (N + 1) // 2, N // 7)
assert Counts.made == N


def raise_operand(value):
    try:
        raise value
    except Exception as exc:
        return exc


def alternate_class_and_instance():
    instance = KeyError("instance")
    for i in range(N):
        exc = raise_operand(instance if i % 3 == 0 else Plain)
        if i % 3 == 0:
            assert exc is instance
        else:
            assert type(exc) is Plain and exc is not instance
        instance.__traceback__ = None


alternate_class_and_instance()

print("OK")
