# CPython-suite gap: no test registers a coder that takes only the object
# parity-tests reason: an omitted errors argument is not passed to a registered coder; passing "strict" breaks a one-argument coder
import codecs

tails = []


def one(x):
    if isinstance(x, str):
        return (b"k", 1)
    return ("k", 1)


def many(*args):
    tails.append(args[1:])
    if isinstance(args[0], str):
        return (b"k", 1)
    return ("k", 1)


def search(name):
    if name == "zzone":
        return codecs.CodecInfo(one, one, name=name)
    if name == "zzmany":
        return codecs.CodecInfo(many, many, name=name)
    return None


codecs.register(search)


def omitted(n):
    return [
        "a".encode(n),
        b"a".decode(n),
        bytes("a", n),
        bytearray("a", n),
        str(b"a", n),
    ]


def explicit(n, e):
    return [
        "a".encode(n, e),
        b"a".decode(n, e),
        bytes("a", n, e),
        bytearray("a", n, e),
        str(b"a", n, e),
    ]


got = omitted("zzone")
assert got[0] == b"k"
assert got[1] == "k"
assert got[2] == b"k"
assert got[3] == bytearray(b"k")
assert got[4] == "k"

tails.clear()
got = omitted("zzmany")
assert got[0] == b"k"
assert got[1] == "k"
assert got[2] == b"k"
assert got[3] == bytearray(b"k")
assert got[4] == "k"
assert tails == [(), (), (), (), ()]

for e in ("strict", "ignore"):
    for call in (
        lambda e=e: "a".encode("zzone", e),
        lambda e=e: b"a".decode("zzone", e),
        lambda e=e: bytes("a", "zzone", e),
        lambda e=e: bytearray("a", "zzone", e),
        lambda e=e: str(b"a", "zzone", e),
    ):
        try:
            call()
        except TypeError:
            pass
        else:
            raise AssertionError("expected TypeError")

    tails.clear()
    got = explicit("zzmany", e)
    assert got[0] == b"k"
    assert got[1] == "k"
    assert got[2] == b"k"
    assert got[3] == bytearray(b"k")
    assert got[4] == "k"
    assert tails == [(e,), (e,), (e,), (e,), (e,)]

print("OK")
