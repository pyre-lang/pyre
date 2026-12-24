# pyre-check: gate=1
# pyre-check: pypy-diverges: pins 3.14's "exception causes must derive from BaseException"; pypy3 appends ", not int", calls the cause class first, and asks `__subclasscheck__` before it sets the cause
# CPython-suite gap: test_raise.TestCause.test_invalid_cause raises
# `IndexError from 5`, whose class has no observable constructor, so no test
# sees whether the raised class is instantiated before the cause is rejected,
# and none raises a non-exception value with an invalid cause; and
# test_class_cause_nonexception_result covers a class cause that answers a
# list but not one that answers None, nor a bad raised value alongside one.
# parity-tests reason: pyre validated the cause where it normalized it, one
# step ahead of `set_cause`, and judged a called cause by the rule for an
# uncalled one; the shapes below are what those two are observable as.

"""`raise X from Y` runs X's constructor, then Y's, then `__subclasscheck__`.

`do_raise` instantiates the raised class before it looks at the cause, so a
raised value that is not an exception, or whose constructor raises, reports its
own error whatever the cause is.  An invalid cause is rejected after that, and
a cause constructor that raises propagates its exception instead of being read
as an absent cause.

A cause written as a class is judged by a second rule.  It has been called by
the time it is checked, so only an exception instance will do and the TypeError
names the class and what it answered; `None` passes only when it was written as
`from None`, which never reaches the call.

`_PyErr_SetObject` (`error.py OperationError.normalize_exception` in PyPy) then
asks `issubclass(type(value), cls)` through the metaclass and replaces the value
with `cls(value)` when the answer is false.

The raise runs hot so the JIT residual (`bh_normalize_raise_varargs_with_frame`)
and the tracer answer alongside the plain interpreter.
"""

ROUNDS = 400


class Raised(Exception):
    """Records that the raised class was instantiated."""

    constructed = 0

    def __init__(self, *args):
        Raised.constructed += 1
        super().__init__(*args)


class CauseThatRaises(Exception):
    def __init__(self, *args):
        raise ValueError("cause constructor")


class ConstructsList(BaseException):
    def __new__(*args, **kwargs):
        return ["mortal value"]


class ConstructsNone(BaseException):
    def __new__(*args, **kwargs):
        return None


def invalid_cause_still_builds_the_raised_class():
    """`raise Raised from 42` runs `Raised()`, then rejects the cause."""
    before = Raised.constructed
    try:
        raise Raised from 42
    except TypeError as error:
        message = str(error)
    else:
        raise AssertionError("an invalid cause must raise TypeError")
    assert Raised.constructed == before + 1, (
        f"the raised class was not instantiated ({before} -> {Raised.constructed})"
    )
    assert message == "exception causes must derive from BaseException", message


def a_bad_raised_value_reports_its_own_error():
    """`raise 5 from 42` is the value's TypeError, not the cause's."""
    try:
        raise 5 from 42
    except TypeError as error:
        message = str(error)
    else:
        raise AssertionError("raising a non-exception must raise TypeError")
    assert message == "exceptions must derive from BaseException", message


def a_cause_constructor_error_propagates():
    """`raise Raised from CauseThatRaises` is the constructor's ValueError."""
    before = Raised.constructed
    try:
        raise Raised from CauseThatRaises
    except ValueError as error:
        assert str(error) == "cause constructor", error
        assert Raised.constructed == before + 1
    except Exception as other:
        # Narrower than `BaseException` on purpose: a KeyboardInterrupt or a
        # SystemExit arriving here is the interpreter being asked to stop, not
        # this assertion failing, and it has to keep travelling.
        raise AssertionError(
            f"the cause constructor's error was swallowed: {type(other).__name__}"
        ) from None
    else:
        raise AssertionError("the cause constructor must propagate")


def valid_causes_are_unchanged():
    """The shapes that already worked keep working."""
    cause = KeyError("k")
    try:
        raise Raised("v") from cause
    except Raised as error:
        assert error.__cause__ is cause
        assert error.__suppress_context__ is True

    try:
        raise Raised("v") from None
    except Raised as error:
        assert error.__cause__ is None
        assert error.__suppress_context__ is True

    try:
        raise Raised("v") from KeyError
    except Raised as error:
        assert isinstance(error.__cause__, KeyError)


def a_class_cause_must_answer_an_exception():
    """A called cause is judged as an instance, and named in the TypeError."""
    for constructor, answered in ((ConstructsList, "list"), (ConstructsNone, "NoneType")):
        before = Raised.constructed
        try:
            raise Raised from constructor
        except TypeError as error:
            message = str(error)
        else:
            raise AssertionError(
                f"{constructor.__name__} answered a non-exception cause unchallenged"
            )
        assert message == (
            f"calling <class '__main__.{constructor.__name__}'> should have "
            f"returned an instance of BaseException, not <class '{answered}'>"
        ), message
        assert Raised.constructed == before + 1, (
            f"the raised class was not instantiated ({before} -> {Raised.constructed})"
        )


def a_bad_raised_value_outranks_a_bad_class_cause():
    """`raise 5 from ConstructsList` is still the value's TypeError."""
    try:
        raise 5 from ConstructsList
    except TypeError as error:
        message = str(error)
    else:
        raise AssertionError("raising a non-exception must raise TypeError")
    assert message == "exceptions must derive from BaseException", message


for _ in range(ROUNDS):
    invalid_cause_still_builds_the_raised_class()
    a_bad_raised_value_reports_its_own_error()
    a_cause_constructor_error_propagates()
    valid_causes_are_unchanged()
    a_class_cause_must_answer_an_exception()
    a_bad_raised_value_outranks_a_bad_class_cause()



class ValueThatRaises(Exception):
    def __init__(self):
        raise KeyError("value constructor")


class CountedCause(Exception):
    constructed = 0

    def __init__(self):
        CountedCause.constructed += 1


def value_raises_from_int():
    raise ValueThatRaises from 42


def value_raises_from_list():
    raise ValueThatRaises from ConstructsList


def value_raises_from_class():
    raise ValueThatRaises from CountedCause


def int_from_class():
    raise 5 from CountedCause


def the_value_constructor_error_outranks_the_cause():
    for _ in range(3000):
        for function in (
            value_raises_from_int, value_raises_from_list, value_raises_from_class
        ):
            try:
                function()
            except KeyError as error:
                assert error.args == ("value constructor",), error.args
                assert error.__cause__ is None, error.__cause__
        try:
            int_from_class()
        except TypeError as error:
            assert str(error) == "exceptions must derive from BaseException", error
    assert CountedCause.constructed == 0, CountedCause.constructed


the_value_constructor_error_outranks_the_cause()


class Meta(type):
    answer = True
    asked = []

    def __subclasscheck__(cls, subclass):
        Meta.asked.append((cls, subclass))
        if Meta.answer is None:
            raise LookupError("hook")
        return Meta.answer


class Hooked(Exception, metaclass=Meta):
    pass


class Plain(Exception):
    pass


def raise_instance():
    raise Hooked("x")


def raise_class():
    raise Hooked


def raise_with_cause():
    raise Hooked("x") from KeyError("cause")


def raise_handled_again():
    try:
        raise Hooked("x")
    except Exception as error:
        raise error


def raise_given(error):
    raise error


def raise_given_handled(error):
    try:
        raise error
    except Exception as again:
        raise again


def raise_with_bad_cause():
    raise Hooked("x") from 42


def caught(function, *args):
    Meta.asked.clear()
    try:
        function(*args)
    except Exception as error:
        return error
    raise AssertionError("expected an exception")


def the_metaclass_is_asked_once_per_raise(rounds):
    for _ in range(rounds):
        Meta.answer = True
        for function, asked in (
            (raise_instance, 1), (raise_class, 1), (raise_with_cause, 1),
            (raise_handled_again, 2),
        ):
            error = caught(function)
            assert type(error) is Hooked
            assert Meta.asked == [(Hooked, Hooked)] * asked, (function, Meta.asked)
        # The same raise site takes a class with the `type` metaclass too.
        for function, asked in ((raise_given, 1), (raise_given_handled, 2)):
            assert type(caught(function, Plain())) is Plain
            assert Meta.asked == []
            error = Hooked("x")
            assert caught(function, error) is error
            assert Meta.asked == [(Hooked, Hooked)] * asked, (function, Meta.asked)

        Meta.answer = False
        for function in (raise_instance, raise_class, raise_with_cause):
            error = caught(function)
            assert type(error) is Hooked and type(error.args[0]) is Hooked
            assert error.__cause__ is None and error.__suppress_context__ is False
            assert Meta.asked == [(Hooked, Hooked)], (function, Meta.asked)

        Meta.answer = None
        for function in (raise_instance, raise_class, raise_with_cause):
            error = caught(function)
            assert type(error) is LookupError and error.args == ("hook",), error
            assert error.__cause__ is None

        error = caught(raise_with_bad_cause)
        assert type(error) is TypeError and Meta.asked == [], (error, Meta.asked)


the_metaclass_is_asked_once_per_raise(3000)


class Unbuildable(Exception, metaclass=Meta):
    """Its instances build without arguments only."""

    def __init__(self, *args):
        if args:
            raise KeyError("normalize")


class AnswersList(Exception, metaclass=Meta):
    def __new__(cls, *args):
        return [1] if args else super().__new__(cls)


def raise_unbuildable():
    raise Unbuildable


def raise_answers_list():
    raise AnswersList()


def a_failed_normalization_adds_a_note(rounds):
    """`_PyErr_SetObject` notes the class and the value it could not wrap."""
    for _ in range(rounds):
        Meta.answer = False
        error = caught(raise_unbuildable)
        assert type(error) is KeyError and error.args == ("normalize",), error
        assert error.__notes__ == [
            "Normalization failed: type=Unbuildable args=Unbuildable()"
        ], error.__notes__
        error = caught(raise_answers_list)
        assert type(error) is TypeError
        assert error.__notes__ == [
            "Normalization failed: type=AnswersList args=AnswersList()"
        ], error.__notes__
        # An error of the hook is not a failed normalization.
        Meta.answer = None
        assert not hasattr(caught(raise_unbuildable), "__notes__")


a_failed_normalization_adds_a_note(1000)


def generator():
    yield


def throw(*args):
    suspended = generator()
    next(suspended)
    suspended.throw(*args)


def throw_normalizes_an_instance_through_the_metaclass():
    """`throw(cls, value)` asks for an exception value only, and adds no note."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        Meta.answer = False
        value = Hooked("x")
        error = caught(throw, Hooked, value)
        assert type(error) is Hooked and error.args == (value,), error.args
        assert Meta.asked == [(Hooked, Hooked)], Meta.asked
        error = caught(throw, Hooked, "x")
        assert type(error) is Hooked and error.args == ("x",), error.args
        assert Meta.asked == [], Meta.asked
        error = caught(throw, Unbuildable, Unbuildable())
        assert type(error) is KeyError and not hasattr(error, "__notes__")
        Meta.answer = True
        assert caught(throw, Hooked, value) is value


throw_normalizes_an_instance_through_the_metaclass()


class CollectingMeta(type):
    def __subclasscheck__(cls, subclass):
        # Enough allocation to collect the nursery and then reuse its space.
        for _ in range(30):
            garbage = [[index] for index in range(10000)]
        return len(garbage) == 10000


class Collecting(Exception, metaclass=CollectingMeta):
    pass


def a_thrown_traceback_survives_a_collection_in_the_hook():
    """The hook runs before the traceback is attached to the value."""
    import warnings

    def fail():
        raise KeyError("origin")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for _ in range(20):
            traceback = caught(fail).__traceback__
            error = caught(throw, Collecting, Collecting("x"), traceback)
            names = []
            entry = error.__traceback__
            while entry is not None:
                names.append(entry.tb_frame.f_code.co_name)
                entry = entry.tb_next
            assert names == ["caught", "throw", "generator", "caught", "fail"], names


a_thrown_traceback_survives_a_collection_in_the_hook()

print("OK")
