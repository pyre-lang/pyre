# CPython-suite gap: test_weakref exercises proxy attribute access through the
# proxy type's own __setattr__ / __delattr__, never through object.__setattr__
# or object.__delattr__ on the proxy.
# parity-tests reason: space.setattr / Object.descr__setattr__ must not force a
# weakref proxy; only proxy_typedef_dict __setattr__ / __delattr__ force the
# referent. object.__setattr__(proxy, ...) must raise AttributeError and leave
# the referent unchanged.

"""object.__setattr__ on a weakref proxy does not write the referent."""

import weakref


def catch(fn):
    try:
        fn()
    except Exception as exc:
        return type(exc).__name__, str(exc)
    raise AssertionError("expected an exception")


def report(label, obj, p):
    p.x = 1
    setattr(p, "y", 2)
    print(label, "store", obj.x, obj.y)
    del p.x
    print(label, "del", hasattr(obj, "x"), hasattr(obj, "y"))
    type(p).__setattr__(p, "w", 4)
    print(label, "type_setattr", obj.w)
    name, message = catch(lambda: object.__setattr__(p, "z", 3))
    print(label, "object_setattr", name, message)
    print(label, "z_on_referent", hasattr(obj, "z"))
    name, message = catch(lambda: object.__delattr__(p, "y"))
    print(label, "object_delattr", name, message)
    print(label, "y_on_referent", hasattr(obj, "y"), getattr(obj, "y", None))
    setattr(p, "\udc80", 5)
    print(label, "surrogate_setattr", getattr(obj, "\udc80"))
    name, _message = catch(lambda: object.__setattr__(p, "\udc80", 6))
    print(label, "surrogate_object_setattr", name)
    print(
        label,
        "surrogate_on_referent",
        hasattr(obj, "\udc80"),
        getattr(obj, "\udc80", None),
    )


class Plain:
    pass


class Callable:
    def __call__(self):
        return 0


plain = Plain()
callable_obj = Callable()
plain_proxy = weakref.proxy(plain)
callable_proxy = weakref.proxy(callable_obj)
report("plain", plain, plain_proxy)
report("callable", callable_obj, callable_proxy)
print("OK")
