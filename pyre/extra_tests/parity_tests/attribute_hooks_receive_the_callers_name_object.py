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


def opcode_hooks():
    # `LOAD_ATTR`, `STORE_ATTR` and `DELETE_ATTR` pass the `co_names` item of the running code.
    import types

    class Raising:
        def __get__(self, obj, cls):
            raise AttributeError("no")

    class RaisingData(Raising):
        def __set__(self, obj, value):
            pass

    def record_and_miss(self, name):
        seen.append(name)
        raise AttributeError("no")

    def record(self, name, *value):
        seen.append(name)

    def failed_load(target, name, count):
        inner = hasattr(type(vars(type(target)).get(name)), "__get__")
        for _ in range(count):
            try:
                target.placeholder
            except AttributeError as e:
                # PyPy leaves `name` unset for an error of a descriptor.
                assert e.name is name or (inner and e.name is None), target
            else:
                assert False

    def hooked_load(target, name, count):
        for _ in range(count):
            seen.clear()
            target.placeholder
            assert len(seen) == 1 and seen[0] is name, target

    def failed_method(target, name, count):
        for _ in range(count):
            try:
                target.placeholder()
            except AttributeError as e:
                assert e.name is name, target
            else:
                assert False

    def hooked_method(target, name, count):
        for _ in range(count):
            seen.clear()
            target.placeholder()
            assert len(seen) == 1 and seen[0] is name, target

    def failed_store(target, name, count):
        for _ in range(count):
            try:
                target.placeholder = 1
            except AttributeError as e:
                assert e.name is name and e.obj is target, target
            else:
                assert False

    def failed_delete(target, name, count):
        for _ in range(count):
            try:
                del target.placeholder
            except AttributeError as e:
                assert e.name is name and e.obj is target, target
            else:
                assert False

    def record_method(self, name):
        seen.append(name)
        return int

    def hooked_store(target, name, count):
        for _ in range(count):
            seen.clear()
            target.placeholder = 1
            assert len(seen) == 1 and seen[0] is name, target

    def hooked_delete(target, name, count):
        for _ in range(count):
            seen.clear()
            del target.placeholder
            assert len(seen) == 1 and seen[0] is name, target

    def run(loop, attr, body):
        # Built at run time, so the code object interns this string itself.
        name = "".join(["opcode", "_name_", attr])
        code = loop.__code__
        names = tuple(name if n == "placeholder" else n for n in code.co_names)
        code = code.replace(co_names=names)
        body = {name if k == "placeholder" else k: v for k, v in body.items()}
        target = type("A", (), body)()
        item = code.co_names[names.index(name)]
        types.FunctionType(code, loop.__globals__)(target, item, 3000)
        assert code.co_names[names.index(name)] is item

    run(failed_load, "absent", {})
    run(failed_load, "nondata", {"placeholder": Raising()})
    run(failed_load, "data", {"placeholder": RaisingData()})
    run(failed_load, "getattr", {"__getattr__": record_and_miss})
    run(hooked_load, "getattr_ok", {"__getattr__": record})
    run(hooked_load, "getattribute_ok", {"__getattribute__": record})
    run(failed_method, "method_absent", {})
    run(hooked_method, "method_getattr", {"__getattr__": record_method})
    run(hooked_method, "method_getattribute", {"__getattribute__": record_method})
    run(hooked_store, "setattr", {"__setattr__": record})
    run(hooked_delete, "delattr", {"__delattr__": record})
    run(failed_store, "store_absent", {"__slots__": ()})
    run(failed_delete, "delete_absent", {})
    run(failed_delete, "delete_absent_slots", {"__slots__": ()})


opcode_hooks()


def failed_default_lookups():
    # The error of a default lookup carries the name object of the call.
    import sys
    import types

    class Meta(type):
        pass

    class C(metaclass=Meta):
        def method(self):
            return super()

    class Slots:
        __slots__ = ("slot",)

    def function():
        pass

    receivers = (C(), C, Slots(), Exception(), types.ModuleType("m"), 3, (), function, len, C().method, C().method(), None)
    calls = (
        getattr,
        object.__getattribute__,
        lambda o, n: object.__setattr__(o, n, 1),
        object.__delattr__,
    )
    for name in ("".join(["absent", "_name"]), "".join(["lone", "\udc81"])):
        for receiver in receivers:
            for call in calls:
                for _ in range(100):
                    try:
                        call(receiver, name)
                    except AttributeError as e:
                        if e.name is None and call is getattr and isinstance(receiver, types.ModuleType):
                            # PyPy leaves `name` unset for the error of a module.
                            assert sys.implementation.name == "pypy"
                        else:
                            assert e.name is name, (receiver, call)
                    except TypeError:
                        # `object.__setattr__` and `object.__delattr__` refuse a type.
                        assert receiver is C and call is not getattr
                    else:
                        object.__delattr__(receiver, name)


failed_default_lookups()
print("OK")
