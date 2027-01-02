# CPython-suite gap: test_exceptions covers attribute assignment, but not
# repeated calls to the unbound descriptor on a subclass with an override.
# parity-tests reason: the direct setter must validate before writing the
# context slot and leave the independent suppression flag alone.
class Error(Exception):
    __context__ = "override"


def exercise(exc, other):
    context = BaseException.__dict__["__context__"]
    for i in range(5000):
        value = other if i & 1 else None
        context.__set__(exc, value)
        assert context.__get__(exc) is value
    try:
        context.__set__(exc, 1)
    except TypeError as err:
        assert str(err) == "exception context must be None or derive from BaseException"
    else:
        raise AssertionError("invalid context accepted")
    assert context.__get__(exc) is other
    assert exc.__context__ == "override"
    assert not exc.__suppress_context__


exercise(Error(), ValueError())
print("OK")
