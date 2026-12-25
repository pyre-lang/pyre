# CPython-suite gap: exception tests do not hot-loop flattened slots after bare-class raises.
# parity-tests reason: pins slot defaults and live payloads without distorting synth jitstats.
#
# raise_bare_class_bridge_identity:
# exception tests do not alternate bare exception classes at one hot raise site after a
# guard bridge has compiled. a bridge must keep the normalized exception instance distinct
# from the bare class operand that produced it.

"""Bare-class raise initializes every flattened exception slot."""

import sys


def stop_iteration():
    raise StopIteration


def name_error():
    raise NameError


def attribute_error():
    raise AttributeError


def import_error():
    raise ImportError

def caught(fn, exc_type):
    try:
        fn()
    except exc_type as exc:
        return exc
    raise AssertionError("expected exception")


payload = None


def stop_value():
    raise StopIteration(payload)


def import_value():
    raise ImportError(payload)


def module_not_found():
    raise ModuleNotFoundError


def file_not_found():
    raise FileNotFoundError


def unbound_local():
    raise UnboundLocalError


def missing_attribute(obj):
    return obj.missing


def value_error():
    raise ValueError


def attribute_value():
    raise AttributeError("attr message")


def name_value():
    raise NameError("name message")


def import_pair():
    raise ImportError("import message", "second")


def check_user_layout_and_missing_attr():
    for cls, fn in (
        (ModuleNotFoundError, module_not_found),
        (FileNotFoundError, file_not_found),
        (UnboundLocalError, unbound_local),
    ):
        exc = caught(fn, cls)
        assert type(exc) is cls and exc.args == ()
        exc.marker = "user-layout"
        assert exc.marker == "user-layout"
        assert exc.__dict__["marker"] == "user-layout"
    probe = type("Probe", (), {})()
    try:
        missing_attribute(probe)
    except AttributeError as attr_miss:
        assert attr_miss.name == "missing" and attr_miss.obj is probe
    else:
        raise AssertionError("expected AttributeError")


check_user_layout_and_missing_attr()
for _ in range(3000):
    stop = caught(stop_iteration, StopIteration)
    assert stop.value is None and stop.args == ()
    assert stop.__cause__ is None and stop.__context__ is None
    assert stop.__suppress_context__ is False and stop.__traceback__ is not None
    name = caught(name_error, NameError)
    assert name.name is None and name.args == ()
    attr = caught(attribute_error, AttributeError)
    assert (attr.name, attr.obj, attr.args) == (None, None, ())
    imp = caught(import_error, ImportError)
    assert (imp.name, imp.path, imp.msg, imp.args) == (None, None, None, ())
    missing = caught(module_not_found, ModuleNotFoundError)
    assert (missing.name, missing.path, missing.msg, missing.args) == (None, None, None, ())
    check_user_layout_and_missing_attr()
    assert caught(value_error, ValueError).args == ()
    attr = caught(attribute_value, AttributeError)
    assert (attr.args, attr.name, attr.obj) == (("attr message",), None, None)
    name = caught(name_value, NameError)
    assert (name.args, name.name) == (("name message",), None)
    imp = caught(import_pair, ImportError)
    assert (imp.args, imp.name, imp.path, imp.msg) == (
        ("import message", "second"), None, None, None
    )
    assert caught(stop_value, StopIteration).value is None
    assert caught(import_value, ImportError).msg is None

for payload in range(3000):
    stop = caught(stop_value, StopIteration)
    assert stop.value == payload and stop.args == (payload,)
    text = str(payload)
    payload = text
    imp = caught(import_value, ImportError)
    assert imp.msg == text and imp.args == (text,)

cause = ValueError("cause")
for _ in range(3000):
    try:
        raise StopIteration from cause
    except StopIteration as stop:
        assert stop.__cause__ is cause and stop.__suppress_context__ is True
        assert stop.value is None
    try:
        raise ValueError("outer")
    except ValueError as outer:
        try:
            raise StopIteration
        except StopIteration as inner:
            assert inner.__context__ is outer and inner.value is None

def raise_bare_class_bridge_identity():
    N = 200000


    class UserError(Exception):
        pass


    def raise_it(cls):
        raise cls


    def probe(cls):
        caught = 0
        last = None
        i = 0
        while i < N:
            try:
                raise_it(cls)
            except BaseException as exc:
                caught += 1
                last = exc
            i += 1
        assert caught == N, (cls, caught)
        assert type(last) is cls, (cls, type(last))
        return last


    # Order is the condition: a class the bare-class raise fold accepts, then one it
    # declines, then a second accepted class not yet seen at this site.
    for exception_class in (ValueError, UserError, RuntimeError):
        probe(exception_class)
raise_bare_class_bridge_identity()


class InitSide(Exception):
    def __init__(self, *a):
        self.marker = "init"


class NewSide(Exception):
    def __new__(cls, *a):
        obj = super().__new__(cls)
        obj.marker = "new"
        return obj


def raise_init_side():
    raise InitSide


def raise_new_side():
    raise NewSide


assert getattr(caught(raise_init_side, InitSide), "marker", None) == "init"
assert getattr(caught(raise_new_side, NewSide), "marker", None) == "new"
for _ in range(3000):
    assert getattr(caught(raise_init_side, InitSide), "marker", None) == "init"
    assert getattr(caught(raise_new_side, NewSide), "marker", None) == "new"


class InitRaises(Exception):
    calls = 0

    def __init__(self):
        InitRaises.calls += 1
        raise RuntimeError("init-boom")


class NewRaises(Exception):
    calls = 0

    def __new__(cls):
        NewRaises.calls += 1
        raise RuntimeError("new-boom")


def raising_ctor_tb_names(exc):
    names = []
    tb = exc.__traceback__
    while tb is not None:
        names.append(tb.tb_frame.f_code.co_name)
        tb = tb.tb_next
    return names


def raise_init_raises():
    raise InitRaises


def raise_new_raises():
    raise NewRaises


def check_raising_ctor(fn, cls, ctor_name, msg, n=3000):
    cls.calls = 0
    last = None
    for _ in range(n):
        try:
            fn()
        except RuntimeError as exc:
            last = exc
        except Exception as exc:
            raise AssertionError("%s: expected RuntimeError, got %r" % (cls, type(exc)))
    assert cls.calls == n, (cls, cls.calls, n)
    assert type(last) is RuntimeError, type(last)
    assert last.args == (msg,), last.args
    assert str(last) == msg, str(last)
    names = raising_ctor_tb_names(last)
    assert ctor_name in names, names
    assert fn.__name__ in names, names


check_raising_ctor(raise_init_raises, InitRaises, "__init__", "init-boom")
check_raising_ctor(raise_new_raises, NewRaises, "__new__", "new-boom")

UNBOUND_LOCAL_MSG = (
    "local variable 'x' referenced before assignment"
    if sys.implementation.name == "pypy"
    else "cannot access local variable 'x' where it is not associated with a value"
)


def _unbound_frame_lineno(exc, func):
    tb = exc.__traceback__
    while tb is not None:
        if tb.tb_frame.f_code is func.__code__:
            return tb.tb_lineno
        tb = tb.tb_next
    raise AssertionError("no traceback frame for %s" % func.__name__)


def load_fast_check_unbound():
    x = 1
    del x
    return x


def delete_fast_never_assigned():
    del x


def delete_fast_already_deleted():
    x = 1
    del x
    del x


def load_fast_check_inside_handler():
    try:
        raise ValueError("outer")
    except ValueError:
        x = 1
        del x
        return x


UNBOUND_FREE_MSG = (
    "free variable 'x' referenced before assignment in enclosing scope"
    if sys.implementation.name == "pypy"
    else "cannot access free variable 'x' where it is not associated with a value"
    " in enclosing scope"
)


def load_deref_unbound_argument_cell(first=0, x=1):
    inner = lambda: (first, x)
    del x
    return x


def load_deref_unbound_cell():
    # `before` and `x` are cells that are no arguments, so the name lookup has
    # to skip `first`, which shares its argument slot.
    def outer(first):
        before = 2
        inner = lambda: (first, before, x)
        return x
        x = 1

    return outer(0)


def delete_deref_unbound_cell():
    inner = lambda: x
    del x


def make_unbound_free():
    def load_deref_unbound_free():
        return first, x

    first = 1
    x = 1
    del x
    return load_deref_unbound_free


def check_hot_unbound_deref(fn, exc_type, message, name, n=3000):
    last = None
    for _ in range(n):
        try:
            fn()
        except NameError as exc:
            last = exc
        else:
            raise AssertionError("%s: expected %s" % (fn.__name__, exc_type))
    assert type(last) is exc_type, type(last)
    assert str(last) == message, str(last)
    assert last.args == (message,), last.args
    if sys.implementation.name != "pypy":
        assert last.name == name, last.name


def check_hot_unbound(fn, line_delta, context_type=None, n=3000):
    last = None
    for _ in range(n):
        try:
            fn()
        except UnboundLocalError as exc:
            last = exc
        else:
            raise AssertionError("%s: expected UnboundLocalError" % fn.__name__)
    assert type(last) is UnboundLocalError, type(last)
    assert str(last) == UNBOUND_LOCAL_MSG, str(last)
    assert last.args == (UNBOUND_LOCAL_MSG,), last.args
    assert last.name is None
    assert _unbound_frame_lineno(last, fn) == fn.__code__.co_firstlineno + line_delta
    if context_type is None:
        assert last.__context__ is None
    else:
        assert type(last.__context__) is context_type, type(last.__context__)


for unbound_cell in (
    load_deref_unbound_argument_cell,
    load_deref_unbound_cell,
    delete_deref_unbound_cell,
):
    check_hot_unbound_deref(unbound_cell, UnboundLocalError, UNBOUND_LOCAL_MSG, None)
check_hot_unbound_deref(make_unbound_free(), NameError, UNBOUND_FREE_MSG, "x")
check_hot_unbound(load_fast_check_unbound, 3)
check_hot_unbound(delete_fast_never_assigned, 1)
check_hot_unbound(delete_fast_already_deleted, 3)
check_hot_unbound(load_fast_check_inside_handler, 6, context_type=ValueError)


def load_global_undefined():
    return undefined_global_name


undefined_names = set()
for _ in range(3000):
    try:
        load_global_undefined()
    except NameError as exc:
        undefined_names.add((type(exc), exc.name, str(exc)))
assert undefined_names == {
    (NameError, "undefined_global_name", "name 'undefined_global_name' is not defined")
}, undefined_names

print("OK")
