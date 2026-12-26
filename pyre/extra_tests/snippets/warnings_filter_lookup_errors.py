# pyre-check: gate=1
# How `_warnings` matches a filter and reads the attributes of `warnings`.
# test_warnings covers neither a str subclass or non-str `module`, nor a
# metaclass `__subclasscheck__`, nor a raising `warnings` attribute.
import sys
import types
import warnings

import _warnings


class patched_filters:
    """Replace the global filters; `catch_warnings` may use a context instead."""

    def __init__(self, *filters):
        self.filters = list(filters)

    def __enter__(self):
        self.saved = warnings.filters[:]
        warnings.filters[:] = self.filters

    def __exit__(self, *exc):
        warnings.filters[:] = self.saved


IGNORE_REST = ("ignore", None, Warning, None, 0)


def outcome(func, *args, **kwargs):
    try:
        func(*args, **kwargs)
    except Warning:
        return "matched"
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return "unmatched"


def explicit(entry, message="m", **kwargs):
    with patched_filters(entry, IGNORE_REST):
        return outcome(
            _warnings.warn_explicit, message, UserWarning, "f.py", 1, **kwargs
        )


# A plain str filter compares text: `__eq__` of a str subclass has no say.
class NeverEqual(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        return False


class AlwaysEqual(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        return True


class RaisingEqual(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        raise RuntimeError("__eq__ called")


by_module = ("error", None, Warning, "a", 0)
by_message = ("error", "a", Warning, None, 0)
assert explicit(by_module) == "unmatched"
assert explicit(by_module, module="a") == "matched"
assert explicit(by_module, module="b") == "unmatched"
assert explicit(by_module, module=NeverEqual("a")) == "matched"
assert explicit(by_module, module=AlwaysEqual("b")) == "unmatched"
assert explicit(by_module, module=RaisingEqual("a")) == "matched"
assert explicit(by_message, message=NeverEqual("a")) == "matched"

# ... and a value that is not a str cannot be compared.
assert explicit(by_module, module=5) == ("TypeError", "Can't compare str and int")
assert explicit(by_message, message=b"a") == (
    "TypeError",
    "Can't compare str and bytes",
)


# A `__name__` that is not a str is replaced before the filters see it.
def warn_from_module_named(name, filter_module):
    namespace = {"__name__": name, "_warnings": _warnings}
    with patched_filters(("error", None, Warning, filter_module, 0), IGNORE_REST):
        return outcome(exec, "_warnings.warn('x')", namespace)


assert warn_from_module_named(5, "a") == "unmatched"
assert warn_from_module_named(5, "<string>") == "matched"


# The category test is the full `issubclass`, metaclass override included.
class AcceptAll(type):
    def __subclasscheck__(cls, subclass):
        return True


class RaisingCheck(type):
    def __subclasscheck__(cls, subclass):
        raise RuntimeError("__subclasscheck__ called")


class Unrelated(UserWarning, metaclass=AcceptAll):
    pass


class Broken(UserWarning, metaclass=RaisingCheck):
    pass


assert explicit(("error", None, Unrelated, None, 0)) == "matched"
assert explicit(("error", None, Broken, None, 0)) == (
    "RuntimeError",
    "__subclasscheck__ called",
)


# Only an AttributeError makes an attribute of `warnings` count as absent.
class MissingAttribute(AttributeError):
    pass


class FakeWarnings(types.ModuleType):
    failing = None
    error = None

    def __getattribute__(self, name):
        if name == FakeWarnings.failing:
            raise FakeWarnings.error("no " + name)
        return getattr(warnings, name)


def with_failing_attribute(name, error, action):
    entries = [(action, None, Warning, None, 0)] if action else []
    shown = []
    real_show = warnings._showwarnmsg
    real_default = warnings.defaultaction
    with patched_filters(*entries):
        warnings._showwarnmsg = shown.append
        warnings.defaultaction = "default"
        FakeWarnings.failing, FakeWarnings.error = name, error
        sys.modules["warnings"] = FakeWarnings("warnings")
        try:
            text = "%s %s" % (name, error.__name__)
            result = outcome(_warnings.warn_explicit, text, UserWarning, "f.py", 1)
        finally:
            sys.modules["warnings"] = warnings
            warnings._showwarnmsg = real_show
            warnings.defaultaction = real_default
    return result, len(shown)


for name, action in [
    ("filters", "always"),
    ("defaultaction", None),
    ("onceregistry", "once"),
    ("_showwarnmsg", "always"),
    ("WarningMessage", "always"),
]:
    raised = with_failing_attribute(name, RuntimeError, action)
    assert raised == (("RuntimeError", "no " + name), 0), (name, raised)

for error in (AttributeError, MissingAttribute):
    for name, action in [
        ("filters", "always"),
        ("defaultaction", None),
        ("onceregistry", "once"),
    ]:
        absent = with_failing_attribute(name, error, action)
        assert absent == ("unmatched", 1), (name, error, absent)
    assert with_failing_attribute("WarningMessage", error, "always") == (
        ("RuntimeError", "unable to get warnings.WarningMessage"),
        0,
    )

print("warnings filter lookup errors ok")
