# CPython-suite gap: test_builtin and test_descr check the name's value in
# `__setattr__` / `__delattr__`, never that it is the caller's own object.
# parity-tests reason: objspace.py StdObjSpace.setattr / delattr hand `w_name`
# itself to the user hook.

"""`setattr` / `delattr` pass the name object through to a user hook."""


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
print("OK")
