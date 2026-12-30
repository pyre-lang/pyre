# CPython-suite gap: no test checks the identity of what a registered encoder returned
# parity-tests reason: str.encode and bytes(str, encoding) answer the encoder's own bytes object; a copy looks equal and hides it
# pyre-check: pypy-diverges[AssertionError]: PyPy copies a bytes subclass in bytes(str, encoding) and refuses a bytearray
import codecs
import warnings


class B(bytes):
    pass


class C(bytes):
    pass


kept_sub = B(b"k")
kept_exact = bytes([107, 200])
kept_arr = bytearray(b"k")


def encode_sub(obj, errors="strict"):
    return (kept_sub, 1)


def encode_exact(obj, errors="strict"):
    return (kept_exact, 1)


def encode_arr(obj, errors="strict"):
    return (kept_arr, 1)


def encode_int(obj, errors="strict"):
    return (5, 1)


def decode(obj, errors="strict"):
    return ("a", 1)


def search(name):
    if name == "zzsub":
        return codecs.CodecInfo(encode_sub, decode, name=name)
    if name == "zzexact":
        return codecs.CodecInfo(encode_exact, decode, name=name)
    if name == "zzarr":
        return codecs.CodecInfo(encode_arr, decode, name=name)
    if name == "zzint":
        return codecs.CodecInfo(encode_int, decode, name=name)
    return None


codecs.register(search)

for n, kept in (("zzsub", kept_sub), ("zzexact", kept_exact)):
    assert "a".encode(n) is kept
    assert "a".encode(n, "ignore") is kept
    assert bytes("a", n) is kept

c = C("a", "zzsub")
assert type(c) is C
assert c == b"k"

ba = bytearray("a", "zzsub")
assert type(ba) is bytearray
assert ba == b"k"

warn_text = (
    "encoder zzarr returned bytearray instead of bytes; "
    "use codecs.encode() to encode to arbitrary types"
)
for call in (lambda: "a".encode("zzarr"), lambda: bytes("a", "zzarr")):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
        assert type(result) is bytes
        assert result == b"k"
        assert len(caught) == 1
        assert issubclass(caught[0].category, RuntimeWarning)
        assert str(caught[0].message) == warn_text

try:
    "a".encode("zzint")
except TypeError as e:
    assert (
        str(e)
        == "'zzint' encoder returned 'int' instead of 'bytes'; use codecs.encode() to encode to arbitrary types"
    )
else:
    raise AssertionError("expected TypeError")

print("OK")
