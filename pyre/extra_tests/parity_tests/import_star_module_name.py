# CPython-suite gap: no test imports * from an object without __name__ or with an __all__ that is not a list or tuple
# parity-tests reason: `from m import *` reads __all__ by index, and __name__ only to report a name that is not a str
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


class DD(dict):
    pass


class GetItem:
    def __getitem__(self, i):
        return ["a", "b"][i]


class IT:
    def __iter__(self):
        return iter(["a"])


class L(list):
    def __iter__(self):
        return iter(["x"])


class IE(IndexError):
    pass


class UntilIE:
    def __getitem__(self, i):
        if i == 0:
            return "a"
        raise IE()


class K:
    def keys(self):
        return 5


class KeysFive:
    def __getattribute__(self, name):
        if name == "__dict__":
            return K()
        raise AttributeError(name)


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
for module, expect, err, message in (
        (Nameless(__all__="ab", a=5, b=6), {"a": 5, "b": 6}, None, None),
        (Nameless(__all__={"a"}), None, TypeError, "'set' object does not support indexing"),
        (Nameless(__all__=iter(["a"])), None, TypeError,
         "'list_iterator' object does not support indexing"),
        (Nameless(__all__={"a": 1}), None, TypeError, "dict is not a sequence"),
        (Nameless(__all__=DD()), None, KeyError, "0"),
        (Nameless(__all__=GetItem(), a=5, b=6), {"a": 5, "b": 6}, None, None),
        (Nameless(__all__=IT()), None, TypeError, "'IT' object does not support indexing"),
        (Nameless(__all__=L(["a"]), a=5), {"a": 5}, None, None),
        (Nameless(__all__=UntilIE(), a=5), {"a": 5}, None, None),
        (KeysFive(), None, TypeError, "K.keys() must return an iterable, not int"),
        ):
    try:
        got = import_star(module)
    except Exception as e:
        assert type(e) is err and str(e) == message, (type(e), e, err, message)
    else:
        assert err is None and got == expect, got
# Skipping a private key must advance the index before reading the next
# key, including a key appended by the preceding attribute lookup.
exported = ["_private", "a"]


class Live:
    def keys(self):
        return exported


class Star:
    def __getattribute__(self, name):
        if name == "__dict__":
            return Live()
        if name == "a":
            exported.extend(["_also_private", "b"])
            return 1
        if name == "b":
            return 2
        raise AttributeError(name)


assert import_star(Star()) == {"a": 1, "b": 2}
print("OK")
