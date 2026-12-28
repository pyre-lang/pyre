# pyre-check: gate=1
# A constructor slot reached through a class that does not derive from the
# slot's owner must refuse the receiver before reading its layout.


def refused(make, *fragments):
    try:
        make()
    except TypeError as e:
        for fragment in fragments:
            assert fragment in str(e), (fragment, str(e))
    else:
        raise AssertionError(f"{make} accepted a foreign receiver")


for base in (
    BaseException,
    ValueError,
    StopIteration,
    SystemExit,
    SyntaxError,
    ImportError,
    AttributeError,
    NameError,
    OSError,
    UnicodeEncodeError,
    UnicodeDecodeError,
    UnicodeTranslateError,
):
    plain = type("Plain", (), {"__init__": base.__init__})
    for args in ((), (1,), ("a", b"b", 0, 1, "r")):
        refused(lambda: plain(*args), "received a 'Plain'")
    refused(lambda: plain(name=1), "received a 'Plain'")


class PlainNew:
    __new__ = BaseException.__new__


refused(lambda: PlainNew(1), "PlainNew")


class DictInitOnList(list):
    __init__ = dict.__init__


refused(DictInitOnList, "requires a 'dict'", "received a 'DictInitOnList'")


# A receiver of the owning type still reaches the body.
class Derived(OSError):
    __init__ = OSError.__init__


assert Derived(2, "x").errno == 2


class Text(ValueError):
    __init__ = BaseException.__init__


assert Text(1, 2).args == (1, 2)
