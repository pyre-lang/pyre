# CPython-suite gap: no test reads __annotations__ or __dict__ through a __getattribute__ of a metaclass or a module subclass.
# parity-tests reason: the __getattribute__ of the receiver's type sees every name, and __getattr__ follows every kind of read.

import types


def slot(self, name):
    return ("slot", name)


class Meta(type):
    __getattribute__ = slot


class C(metaclass=Meta):
    pass


class Plain:
    pass


class Mod(Plain, types.ModuleType):
    __getattribute__ = slot


class Exc(Exception):
    __getattribute__ = slot


class List(list):
    __getattribute__ = slot


def read_all():
    m, e, l = Mod("m"), Exc(), List()
    for i in range(3000):
        assert C.__annotations__ == ("slot", "__annotations__")
        assert C.__dict__ == ("slot", "__dict__")
        assert C.__name__ == ("slot", "__name__")
        assert C.x == ("slot", "x")
        assert m.__dict__ == ("slot", "__dict__")
        assert m.x == ("slot", "x")
        assert e.__dict__ == ("slot", "__dict__")
        assert e.args == ("slot", "args")
        assert l.__dict__ == ("slot", "__dict__")
        assert l.append == ("slot", "append")


read_all()


class HookMeta(type):
    def __getattr__(cls, name):
        return ("hook", name)

    @property
    def raises(cls):
        raise AttributeError("raises")


class D(metaclass=HookMeta):
    pass


def read_metaclass_hook():
    for i in range(3000):
        assert D.missing == ("hook", "missing")
        assert D.raises == ("hook", "raises")
        assert D.__abstractmethods__ == ("hook", "__abstractmethods__")
        assert hasattr(D, "missing")
        assert getattr(D, "missing", None) == ("hook", "missing")


read_metaclass_hook()


class HookMod(types.ModuleType):
    def __getattr__(self, name):
        return ("class hook", name)


def module_hook(name):
    if name == "declined":
        raise AttributeError(name)
    return ("module hook", name)


def read_module_hooks():
    plain, both = HookMod("plain"), HookMod("both")
    both.__getattr__ = module_hook
    for i in range(3000):
        assert plain.missing == ("class hook", "missing")
        assert both.missing == ("module hook", "missing")
        assert both.declined == ("class hook", "declined")


read_module_hooks()


class Instance:
    pass


for receiver in (object(), Instance(), Instance, types.ModuleType("m"), [], len):
    for i in range(300):
        assert getattr(receiver, "zzz", None) is None
        assert not hasattr(receiver, "zzz")
        try:
            receiver.zzz
        except AttributeError as e:
            message, name, same = str(e), e.name, e.obj is receiver
        else:
            assert False, "no AttributeError"
    print(message, name, same)
print("OK")
