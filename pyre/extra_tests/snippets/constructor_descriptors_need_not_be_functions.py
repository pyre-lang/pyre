# pyre-check: gate=1
# `W_TypeObject.descr_call` hands `__new__` and `__init__` to
# `call_obj_args`, which accepts any object.


class NotCallable:
    __new__ = 42


for _ in range(3):
    try:
        NotCallable()
    except TypeError as e:
        assert str(e) == "'int' object is not callable", e
    else:
        raise AssertionError("calling an int must fail")


class BadInit:
    __init__ = "text"


try:
    BadInit(1)
except TypeError as e:
    assert str(e) == "'str' object is not callable", e
else:
    raise AssertionError("calling a str must fail")


class Callable:
    def __call__(self, *args, **kwargs):
        return args, kwargs


class NewInstance:
    __new__ = Callable()


assert NewInstance(1, 2, k=3) == ((NewInstance, 1, 2), {"k": 3})


class NewClass:
    __new__ = dict


class NewPartial:
    __new__ = staticmethod(Callable().__call__)


assert NewPartial(4) == ((NewPartial, 4), {})
