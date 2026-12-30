# CPython-suite gap: a class takes the MRO its base has, not one computed again from `__bases__`.
# parity-tests reason: pins the inherited MRO without inflating the synth protocol gate.

"""The MRO a metaclass's `mro()` gave a class is what its subclasses extend."""


class Extra:
    tag = "extra"


class Meta(type):
    def mro(cls):
        if cls.__name__ == "Base":
            return [cls, Extra, object]
        return type.mro(cls)


class Base(metaclass=Meta):
    pass


class Mixin:
    pass


class Single(Base):
    pass


class Several(Mixin, Base):
    pass


class Deeper(Single):
    pass


for cls, want in (
    (Base, [Base, Extra, object]),
    (Single, [Single, Base, Extra, object]),
    (Several, [Several, Mixin, Base, Extra, object]),
    (Deeper, [Deeper, Single, Base, Extra, object]),
):
    assert list(cls.__mro__) == want, cls.__mro__
    if cls is not Base:
        assert type.mro(cls) == want, type.mro(cls)
    assert cls.tag == "extra"
    assert cls().tag == "extra"

# `type.mro` reads `__bases__`, which do not name `Extra`.
assert type.mro(Base) == [Base, object]

print("OK")
