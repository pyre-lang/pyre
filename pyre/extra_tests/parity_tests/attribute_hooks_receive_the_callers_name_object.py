# CPython-suite gap: test_builtin and test_descr check the name's value in
# `__setattr__` / `__delattr__` / `__getattr__`, never that it is the caller's
# own object.
# parity-tests reason: objspace.py StdObjSpace.setattr / delattr / getattr hand
# `w_name` itself to the user hook.

"""`setattr` / `delattr` / `getattr` pass the name object to a user hook."""


class Hooked:
    def __setattr__(self, name, value):
        seen.append(name)

    def __delattr__(self, name):
        seen.append(name)


class Meta(type):
    def __setattr__(cls, name, value):
        seen.append(name)

    def __delattr__(cls, name):
        seen.append(name)


class WithMeta(metaclass=Meta):
    pass


seen = []
# Built at run time, so no interned copy of either name exists.
for name in ("".join(["run", "time", "_name"]), "".join(["lone", "\udc80"])):
    for target in (Hooked(), WithMeta):
        for _ in range(3000):
            seen.clear()
            setattr(target, name, 1)
            delattr(target, name)
            assert len(seen) == 2
            assert seen[0] is name
            assert seen[1] is name


def getattr_hooks():
    import types

    def record(self, name):
        seen.append(name)

    def record_and_miss(self, name):
        seen.append(name)
        raise AttributeError(name)

    def failing(self):
        raise AttributeError("inner")

    hook = {"__getattr__": record}
    # The hook runs after a miss, after a property that raises, and after a
    # `__getattribute__` override that raises.
    after_property = {"__getattr__": record, "run_time_name": property(failing)}
    both = {"__getattribute__": record_and_miss, "__getattr__": record}
    override = {"__getattribute__": record}
    targets = []
    for base in (object, tuple, Exception):
        for body, calls in ((hook, 1), (after_property, 1), (override, 1), (both, 2)):
            targets.append((type("A", (base,), dict(body))(), calls))
    for body, calls in ((hook, 1), (override, 1), (both, 2)):
        targets.append((type("M", (type,), dict(body))("C", (), {}), calls))
        targets.append((type("Mod", (types.ModuleType,), dict(body))("m"), calls))
    module = types.ModuleType("m")
    module.__getattr__ = lambda name: seen.append(name)
    targets.append((module, 1))
    reads = (getattr, lambda o, n: getattr(o, n, None), hasattr)
    for name in ("".join(["run", "_time", "_name"]), "".join(["lone", "\udc80"])):
        for target, calls in targets:
            for read in reads:
                for _ in range(300):
                    seen.clear()
                    read(target, name)
                    assert len(seen) == calls, (target, read)
                    assert all(n is name for n in seen), (target, read)


getattr_hooks()
print("OK")
