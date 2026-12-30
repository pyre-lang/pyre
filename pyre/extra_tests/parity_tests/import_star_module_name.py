# CPython-suite gap: no test imports * from an object without __name__
# parity-tests reason: `from m import *` reads __name__ only to report a name that is not a str
# pyre-check: pypy-diverges[AttributeError]: PyPy reads __name__ before the first name
import sys


def import_star(module):
    sys.modules["m"] = module
    namespace = {}
    exec("from m import *", namespace)
    del namespace["__builtins__"]
    return namespace


class Nameless:
    a = 5

    def __init__(self, **attributes):
        self.__dict__.update(attributes)


assert import_star(Nameless(__all__=["a"])) == {"a": 5}
assert import_star(Nameless(b=6, _c=7)) == {"b": 6}
for name, message in (("mod", "Item in mod.__all__ must be str, not int"),
                      (7, "module __name__ must be a string, not int")):
    try:
        import_star(Nameless(__all__=["a", 1], __name__=name))
    except TypeError as err:
        assert str(err) == message, err
    else:
        raise AssertionError(name)
try:
    import_star(Nameless(__all__=[1]))
except AttributeError as err:
    assert err.name == "__name__"
else:
    raise AssertionError("missing __name__ was not reported")
print("OK")
