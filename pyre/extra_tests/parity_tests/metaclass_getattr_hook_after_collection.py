# CPython-suite gap: descriptor tests do not force a collection inside a
# metaclass descriptor `__get__` before the metaclass `__getattr__` runs.
# parity-tests reason: a heap metaclass must still be found for `__getattr__`
# after its descriptor `__get__` has run a minor collection.
# parity-env: MAJIT_GC_NURSERY_POISON=1

"""A metaclass `__getattr__` still runs after its descriptor `__get__` collects."""


def data_get(self, obj, owner):
    _ = "x" * 8000
    raise AttributeError("inner")


def data_set(self, obj, value):
    raise AttributeError("inner")


def nonddata_get(self, obj, owner):
    _ = "x" * 8000
    raise AttributeError("inner")


def meta_getattr(self, name):
    return name


Data = type("Data", (), {"__get__": data_get, "__set__": data_set})
NonData = type("NonData", (), {"__get__": nonddata_get})

wrong = 0
for i in range(800):
    A = type(
        "A",
        (type,),
        {"__getattr__": meta_getattr, "p": Data(), "q": NonData()},
    )
    o = A("C", (), {})
    try:
        v = o.p
    except Exception:
        wrong += 1
    else:
        if v != "p":
            wrong += 1
    try:
        v = getattr(o, "p")
    except Exception:
        wrong += 1
    else:
        if v != "p":
            wrong += 1
    try:
        v = o.q
    except Exception:
        wrong += 1
    else:
        if v != "q":
            wrong += 1
    try:
        v = getattr(o, "q")
    except Exception:
        wrong += 1
    else:
        if v != "q":
            wrong += 1

assert wrong == 0, wrong
print("OK")
