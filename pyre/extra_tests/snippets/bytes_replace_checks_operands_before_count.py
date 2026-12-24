# pyre-check: gate=1
"""`bytes.replace` rejects a bad `old`/`new` before it coerces `count`.

The clinic signature converts the two buffers ahead of the integer, so a
non-bytes-like operand raises `TypeError` without ever reaching the third
argument's `__index__`.  The payload slices are still taken after the
coercion, because a `bytearray` operand resized there reallocates the buffer
they point into.
"""


class Counter:
    def __init__(self):
        self.calls = 0

    def __index__(self):
        self.calls += 1
        return 1


for receiver in (b"abcabc", bytearray(b"abcabc")):
    for old, new in ((1, b"z"), (b"a", 2), (None, None)):
        count = Counter()
        try:
            receiver.replace(old, new, count)
        except TypeError as exc:
            print(type(receiver).__name__, type(exc).__name__, exc)
        else:
            print(type(receiver).__name__, "no error")
        print("  __index__ calls:", count.calls)


class Grow:
    def __init__(self, target):
        self.target = target

    def __index__(self):
        self.target += b"Q" * 64
        return 2


target = bytearray(b"abcabcabc")
print(target.replace(b"a", b"zz", Grow(target)))
print(len(target))

# Operand acquisition: every bytes / bytearray operand is one `PyBUF_SIMPLE`
# request (`space.buffer_w(w_obj, space.BUF_SIMPLE)`), so a Python `__buffer__`
# is asked, its `__release_buffer__` runs before the operation returns, and a
# strided or released view is refused.  test_bytes covers none of these.
import array
import binascii
import codecs
import gc
import io
import marshal
import os
import pickle
import re
import struct


class Exporter:
    def __init__(self, data=b"xy"):
        self.data = data
        self.released = 0

    def __buffer__(self, flags):
        return memoryview(self.data)

    def __release_buffer__(self, view):
        self.released += 1


class BytesExporter(bytes):
    def __buffer__(self, flags):
        return memoryview(b"xy")


class Raising:
    def __buffer__(self, flags):
        raise KeyError("no")

    def __iter__(self):
        return iter([1, 2])


def iadd(x):
    b = bytearray(b"q")
    b += x
    return b


def extend(x):
    b = bytearray(b"q")
    b.extend(x)
    return b


def assign(x):
    b = bytearray(b"qwe")
    b[1:2] = x
    return b


def write_fd(x):
    r, w = os.pipe()
    try:
        return os.write(w, x)
    finally:
        os.close(r)
        os.close(w)


def error(f, x):
    try:
        f(x)
    except Exception as e:
        return type(e), str(e)
    raise AssertionError("accepted")


def strided():
    return memoryview(b"x-y-")[::2]


def released():
    view = memoryview(b"xy")
    view.release()
    return view


accepts = [
    (lambda x: b"q" + x, b"qxy"),
    (lambda x: bytearray(b"q") + x, bytearray(b"qxy")),
    (iadd, bytearray(b"qxy")),
    (extend, bytearray(b"qxy")),
    (assign, bytearray(b"qxye")),
    (lambda x: b",".join([b"a", x]), b"a,xy"),
    (lambda x: str(x, "latin1"), "xy"),
    (lambda x: int.from_bytes(x, "big"), 0x7879),
    (lambda x: b"xayyx".strip(x), b"a"),
    (lambda x: b"axyb".replace(x, b"!"), b"a!b"),
    (lambda x: b"a!b".replace(b"!", x), b"axyb"),
    (lambda x: b"axyb".partition(x)[::2], (b"a", b"b")),
    (lambda x: b"axb".translate(None, x), b"ab"),
    (binascii.hexlify, b"7879"),
    (lambda x: marshal.loads(marshal.dumps(x)), b"xy"),
    (write_fd, 2),
]
for operation, expected in accepts:
    exporter = Exporter()
    assert operation(exporter) == expected, expected
    assert exporter.released == 1, expected
    assert operation(pickle.PickleBuffer(b"xy")) == expected, expected
for index in (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13):
    operation, expected = accepts[index]
    assert operation(BytesExporter(b"ab")) == expected, expected
assert b"<%b>" % Exporter() == b"<xy>"
assert b"<%b>" % strided() == b"<xy>"
assert assign(strided()) == bytearray(b"qxye")
assert int(Exporter(b"12")) == 12
assert float(Exporter(b"1.5")) == 1.5

NOT_CONTIGUOUS = (BufferError, "memoryview: underlying buffer is not C-contiguous")
for operation in (
    lambda x: int.from_bytes(x, "big"),
    lambda x: b"xayyx".strip(x),
    lambda x: b"axyb".replace(x, b"!"),
    binascii.hexlify,
    marshal.loads,
    write_fd,
):
    assert error(operation, strided()) == NOT_CONTIGUOUS
    assert error(operation, pickle.PickleBuffer(strided())) == NOT_CONTIGUOUS

# These operations answer any failed acquisition with a TypeError of their own.
for view in (strided(), released()):
    for operation, message in (
        (lambda x: b"q" + x, "can't concat memoryview to bytes"),
        (lambda x: bytearray(b"q") + x, "can't concat memoryview to bytearray"),
        (iadd, "can't concat memoryview to bytearray"),
        (extend, "can't set bytearray slice from memoryview"),
        (
            lambda x: b",".join([b"a", x]),
            "sequence item 1: expected a bytes-like object, memoryview found",
        ),
        (
            lambda x: str(x, "latin1"),
            "decoding to str: need a bytes-like object, memoryview found",
        ),
        (
            int,
            "int() argument must be a string, a bytes-like object or a real "
            "number, not 'memoryview'",
        ),
        (
            float,
            "float() argument must be a string or a real number, not 'memoryview'",
        ),
        (
            io.BytesIO(b"zz").readinto,
            "readinto() argument must be read-write bytes-like object, not memoryview",
        ),
        (
            lambda x: struct.pack_into("B", x, 0, 1),
            "pack_into() argument 2 must be read-write bytes-like object, "
            "not memoryview",
        ),
    ):
        assert error(operation, view) == (TypeError, message), error(operation, view)
    assert error(marshal.dumps, view) == (ValueError, "unmarshallable object")
assert error(marshal.loads, None) == (
    TypeError,
    "a bytes-like object is required, not 'NoneType'",
)

# An exporter whose `__buffer__` raises is not iterated instead.
assert error(extend, Raising()) == (
    TypeError,
    "can't set bytearray slice from Raising",
)
assert error(assign, Raising()) == (KeyError, "'no'")
assert error(lambda x: int.from_bytes(x, "big"), Raising()) == (KeyError, "'no'")

# `from_bytes` reads the export of a multi-byte, 0-dim or N-D view, not its
# elements.
assert int.from_bytes(memoryview(array.array("H", [1, 2])), "little") == int.from_bytes(
    array.array("H", [1, 2]).tobytes(), "little"
)
assert int.from_bytes(memoryview(b"\1\2\3\4").cast("B", (2, 2)), "big") == 0x01020304
assert int.from_bytes(memoryview(b"x").cast("B", ()), "big") == 0x78


# `__radd__` is offered before the operand is acquired, and a `bytes` subclass's
# own `__add__` before either.
class Reflected(Exporter):
    def __radd__(self, other):
        return "radd"


class Adding(bytes):
    def __add__(self, other):
        return "add"


assert b"q" + Reflected() == "radd"
assert bytearray(b"q") + Reflected() == "radd"
assert Adding(b"q") + memoryview(b"xy") == "add"
assert Adding(b"q") + Reflected() == "add"

RESIZE = (BufferError, "Existing exports of data: object cannot be re-sized")


# The receiver's exports are checked once the operand is in hand, so a view the
# operand's own Python code takes meanwhile is honoured, and an empty operand
# resizes nothing.
class Exporting:
    def __init__(self, target):
        self.target = target
        self.view = None

    def __buffer__(self, flags):
        self.view = memoryview(self.target)
        return memoryview(b"xy")


def exporting_items(target, views):
    yield 1
    views.append(memoryview(target))
    yield 2


for operation in (bytearray.__iadd__, bytearray.extend):
    target = bytearray(b"abc")
    operand = Exporting(target)
    assert error(lambda x: operation(target, x), operand) == RESIZE
    assert bytes(operand.view) == b"abc"
target = bytearray(b"abc")
views = []
assert error(target.extend, exporting_items(target, views)) == RESIZE
assert bytes(views[0]) == b"abc"
target += b""
target.extend(b"")
assert target == b"abc"


# Acquiring a Python exporter can collect, so the arguments read after it are
# the objects the caller passed.
class Collecting(Exporter):
    def __buffer__(self, flags):
        gc.collect()
        return memoryview(self.data)


class One:
    def __index__(self):
        return 1


def fresh(text):
    return "".join(list(text))


for _ in range(20):
    assert str(Collecting(), fresh("latin1"), fresh("strict")) == "xy"
    assert codecs.escape_decode(Collecting(), fresh("strict")) == (b"xy", 2)
    assert binascii.hexlify(Collecting(), bytes([45]), One()) == b"78-79"
    assert binascii.b2a_uu(Collecting(), backtick=One()) == binascii.b2a_uu(
        b"xy", backtick=True
    )
    assert binascii.a2b_qp(Collecting(), header=One()) == b"xy"
    assert binascii.crc32(Collecting(), One()) == binascii.crc32(b"xy", 1)
    assert binascii.crc_hqx(Collecting(), One()) == binascii.crc_hqx(b"xy", 1)
    table = Collecting(bytes(range(256)))
    assert b"axb".translate(table, bytes(bytearray(b"x"))) == b"ab"
    pattern = re.compile(b"x")
    assert pattern.split(Collecting(b"axbxc"), One()) == [b"a", b"bxc"]
    assert pattern.sub(bytes([33]), Collecting(b"axbxc"), One()) == b"a!bxc"


# A bytes-like whose own `__add__` declines is not concatenated behind its back.
class Declines(bytes):
    def __add__(self, other):
        return NotImplemented


class DeclinesArray(bytearray):
    def __add__(self, other):
        return NotImplemented


for left in (Declines(b"a"), DeclinesArray(b"a")):
    for right in (b"b", memoryview(b"b"), 5):
        assert error(lambda x: left + x, right) == (
            TypeError,
            "unsupported operand type(s) for +: '%s' and '%s'"
            % (type(left).__name__, type(right).__name__),
        )


# The receiver is read after the operand's `__buffer__` has run.
class Rewrites(bytes):
    def __buffer__(self, flags):
        target[:] = b"b"
        return memoryview(self[:])


for name, expected in (
    ("strip", bytearray(b"b")),
    ("lstrip", bytearray(b"b")),
    ("rstrip", bytearray(b"b")),
    ("split", [bytearray(b"b")]),
    ("rsplit", [bytearray(b"b")]),
    ("partition", (bytearray(b"b"), bytearray(), bytearray())),
    ("rpartition", (bytearray(), bytearray(), bytearray(b"b"))),
):
    target = bytearray(b"a")
    assert getattr(target, name)(Rewrites(b"a")) == expected, name
target = bytearray(b"a")
assert target.translate(Rewrites(bytes(range(256)))) == b"b"
target = bytearray(b"a")
assert target.translate(None, Rewrites(b"a")) == b"b"


# An address taken through a PickleBuffer outlives the PickleBuffer's release.
try:
    import _cffi_backend
except ImportError:
    pass
else:
    char_array = _cffi_backend.new_array_type(
        _cffi_backend.new_pointer_type(_cffi_backend.new_primitive_type("char")), None
    )
    storage = bytearray(8)
    wrapper = pickle.PickleBuffer(storage)
    cdata = _cffi_backend.from_buffer(char_array, wrapper)
    wrapper.release()
    assert error(storage.extend, b"x") == (
        BufferError,
        "Existing exports of data: object cannot be re-sized",
    )
    _cffi_backend.release(cdata)
    storage.extend(b"x")
