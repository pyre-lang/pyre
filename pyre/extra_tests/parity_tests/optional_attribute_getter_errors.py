# CPython-suite gap: no test has an optional attribute whose getter raises NameError
# parity-tests reason: an optional attribute is absent only on AttributeError; NameError is close to it and was hidden too
# pyre-check: pypy-diverges[AssertionError]: PyPy reads every Exception of the getter as a missing attribute
import array
import io
import pickle


class MissingAttribute(AttributeError):
    pass


def boom(exc):
    def get(self):
        raise exc
    return property(get)


def outcome(operation, exc):
    try:
        operation(exc)
    except Exception as err:
        return type(err)
    return None


def reduce_ex(exc):
    object.__reduce_ex__(type("C", (), {"__reduce__": boom(exc)})(), 2)


def array_dict(exc):
    cls = type("A", (array.array,), {"__dict__": boom(exc)})
    array.array.__reduce_ex__(cls("b", b"a"), 2)


def dispatch_table(exc):
    cls = type("P", (pickle.Pickler,), {"dispatch_table": boom(exc)})
    cls(io.BytesIO()).dump(object())


for operation in (reduce_ex, array_dict, dispatch_table):
    for exc in (NameError("n"), UnboundLocalError("u"), RuntimeError("r")):
        assert outcome(operation, exc) is type(exc), (operation, exc)
    for exc in (AttributeError("a"), MissingAttribute("m")):
        assert outcome(operation, exc) is None, (operation, exc)
print("OK")
