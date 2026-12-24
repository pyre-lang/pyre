# CPython-suite gap: no CPython test stores attributes, slots, weakrefs or __del__ on zlib/mmap/_random/_lsprof/_cffi_backend subclass instances.
# parity-tests reason: typedef.py _getusercls mapdict storage on those module layouts; output matches pypy3.
#
# descriptor_module_subclass_slots:
# test_descr does not check that a subclass of staticmethod, classmethod, or module keeps
# an ordinary attribute in __dict__ and leaves a __slots__ name out of it. typedef.py
# _getusercls adds MapdictStorageMixin. The base typedef is hasdict, so the attribute
# stays in the typed dict.
#
# list_subclass_slots:
# slots tests omit instance-owned slots on a native list subclass. this targets PyPy/pyre
# native-subclass storage layout.
#
# function_ctype_cif_descr_is_freed:
# unique function ctypes allocate a raw cif_descr. An array argument decays to
# a pointer, so arities of interned int must differ or the cache returns one
# type. Dropping them and collecting must free the descr (`W_CTypeFunc.__del__`);
# a later callback call must still work. A weakref counts how many types died.

"""Subclass instances of the module types that accept subclassing.

`typedef.py` `_getusercls` allocates them with mapdict storage. Exact
instances keep the base layout and refuse arbitrary attributes.
"""

import gc
import mmap
import sys
import weakref
import zlib
import _lsprof
import _random

# The reference has no `_cffi_backend`, and its zlib objects are not base types.
IS_CPYTHON = sys.implementation.name == "cpython"
if not IS_CPYTHON:
    import _cffi_backend

COMPRESS_TYPE = type(zlib.compressobj())
DECOMPRESS_TYPE = type(zlib.decompressobj())


def exc_name(fn):
    try:
        fn()
    except Exception as e:
        return type(e).__name__
    else:
        return "ok"


def compress_ok(x):
    return zlib.decompress(x.compress(b"hello") + x.flush()) == b"hello"


def decompress_ok(x):
    return x.decompress(zlib.compress(b"hello")) == b"hello"


def mmap_ok(x):
    x.write(b"abcd")
    x.seek(0)
    return x.read(4) == b"abcd"


def random_ok(x):
    return x.random() == _random.Random(1).random()


def profiler_ok(x):
    x.enable()
    x.disable()
    return True


def ffi_ok(x):
    return x.sizeof("int") == 4


def make_compress(cls):
    if cls is COMPRESS_TYPE:
        return zlib.compressobj()
    return cls()


def make_decompress(cls):
    if cls is DECOMPRESS_TYPE:
        return zlib.decompressobj()
    return cls()


def check(label, base, make, method):
    exact = make(base)
    assert exc_name(lambda: setattr(exact, "attr", 1)) == "AttributeError", label

    if IS_CPYTHON and base in (COMPRESS_TYPE, DECOMPRESS_TYPE):
        return

    class S(base):
        pass

    x = make(S)
    setattr(x, "attr", 1)
    got = x.attr
    reflected = x.__dict__["attr"]
    del x.attr
    missing = exc_name(lambda: x.attr)
    gone = "attr" in x.__dict__
    alive = weakref.ref(x)() is x
    assert type(x) is S and isinstance(x, base), label
    assert (got, reflected, missing, gone) == (1, 1, "AttributeError", False), label
    assert alive, label
    assert method(x), label

    class Sl(base):
        __slots__ = ("a",)

    s = make(Sl)
    setattr(s, "a", 2)
    slot = s.a

    def slots_del():
        del s.a

    assert type(s) is Sl and isinstance(s, base), label
    assert slot == 2, label
    assert exc_name(slots_del) == "ok", label
    assert exc_name(lambda: s.a) == "AttributeError", label
    assert exc_name(lambda: setattr(s, "z", 1)) == "AttributeError", label
    assert exc_name(lambda: s.__dict__) == "AttributeError", label
    assert method(s), label

    seen = []

    class D(base):
        def __del__(self):
            seen.append(label)

    def spawn():
        obj = make(D)
        return weakref.ref(obj)

    ref = spawn()
    gc.collect()
    assert ref() is None and seen == [label], (label, seen)


check("compress", COMPRESS_TYPE, make_compress, compress_ok)
check("decompress", DECOMPRESS_TYPE, make_decompress, decompress_ok)
check("mmap", mmap.mmap, lambda cls: cls(-1, 16), mmap_ok)
check("random", _random.Random, lambda cls: cls(1), random_ok)
check("profiler", _lsprof.Profiler, lambda cls: cls(), profiler_ok)
if not IS_CPYTHON:
    check("ffi", _cffi_backend.FFI, lambda cls: cls(), ffi_ok)

def descriptor_module_subclass_slots():
    """User subclasses of staticmethod, classmethod and module.

    typedef.py `_getusercls` gives each a MapdictStorageMixin. The base typedef
    is hasdict, so an ordinary attribute stays in the typed `__dict__` and a
    `__slots__` name does not.
    """

    import gc
    import types


    def exc_name(fn):
        try:
            fn()
        except Exception as e:
            return type(e).__name__
        else:
            return "ok"


    def plain(label, base, make, operate):
        class S(base):
            pass

        x = make(S)
        x.b = 3
        got = x.b
        in_dict = "b" in x.__dict__
        del x.b
        missing = exc_name(lambda: x.b)
        gone = "b" in x.__dict__
        print(
            "plain",
            label,
            type(x) is S,
            isinstance(x, base),
            got,
            in_dict,
            missing,
            gone,
            operate(x),
        )


    def slots(label, base, make, operate):
        class S(base):
            __slots__ = ("a",)

        x = make(S)
        x.a = 2
        got = x.a
        in_dict = "a" in x.__dict__
        del x.a
        missing = exc_name(lambda: x.a)
        gone = "a" in x.__dict__
        print(
            "slots",
            label,
            type(x) is S,
            isinstance(x, base),
            got,
            in_dict,
            missing,
            gone,
            operate(x),
        )


    def finalizer(label, base, make):
        seen = []

        class D(base):
            def __del__(self):
                seen.append(label)

        def spawn():
            make(D)

        spawn()
        gc.collect()
        print("del", label, seen)


    def bind_len(x):
        class C:
            f = x

        return C.f("ab")


    def make_sm(cls):
        return cls(len)


    def make_cm(cls):
        return cls(lambda cls, s: len(s))


    def make_mod(cls):
        return cls("modname")


    def operate_mod(x):
        return x.__name__


    for label, base, make, operate in (
        ("staticmethod", staticmethod, make_sm, bind_len),
        ("classmethod", classmethod, make_cm, bind_len),
        ("module", types.ModuleType, make_mod, operate_mod),
    ):
        plain(label, base, make, operate)
        slots(label, base, make, operate)
        finalizer(label, base, make)
descriptor_module_subclass_slots()

def list_subclass_slots():
    """Native list subclasses keep PyPy's instance-owned slot storage."""

    class SlottedList(list):
        __slots__ = ("first", "second")


    value = SlottedList([1, 2, 3])
    assert not hasattr(value, "__dict__")

    try:
        value.first
    except AttributeError:
        pass
    else:
        raise AssertionError("an unassigned list-subclass slot must be unbound")

    value.first = "alpha"
    value.second = ["beta"]
    assert value.first == "alpha"
    assert value.second == ["beta"]

    del value.first
    try:
        value.first
    except AttributeError:
        pass
    else:
        raise AssertionError("a deleted list-subclass slot must be unbound")
list_subclass_slots()


def function_ctype_cif_descr_is_freed():
    """Dropped function ctypes free their raw cif_descr; a later call still works."""
    new_function_type = _cffi_backend.new_function_type
    new_primitive_type = _cffi_backend.new_primitive_type
    new_void_type = _cffi_backend.new_void_type
    callback = _cffi_backend.callback

    int_type = new_primitive_type("int")
    void = new_void_type()
    n = 300
    refs = []
    k = 1
    while k <= n:
        # Each arity is its own intern key; an array argument would decay
        # to one pointer type and the cache would return a single ctype.
        ft = new_function_type(tuple(int_type for _ in range(k)), void)
        refs.append(weakref.ref(ft))
        del ft
        k += 1
    gc.collect()
    gc.collect()
    b_int = new_primitive_type("int")
    b_func = new_function_type((b_int,), b_int)
    called = callback(b_func, lambda x: x + 1)
    got = called(41)
    dead = sum(r() is None for r in refs)
    assert dead == n, (dead, n)
    assert got == 42


def as_long_index_miss_survives_collection():
    """`as_long` / `as_unsigned_long_long` convert once; the miss inspects
    that OperationError. The operand must be re-read after that collecting
    error (`gct_direct_call`). `__index__` allocates so the nursery moves.
    """
    ffi = _cffi_backend.FFI()

    class Idx:
        def __index__(self):
            _ = [0] * 64
            return 7

    junk = []
    i = 0
    while i < 400:
        junk.append([0] * 64)
        obj = Idx()
        assert int(ffi.cast("long", obj)) == 7
        assert int(ffi.cast("unsigned long long", obj)) == 7
        i += 1
        if i % 50 == 0:
            del junk[:]
            gc.collect()


if not IS_CPYTHON:
    function_ctype_cif_descr_is_freed()
    as_long_index_miss_survives_collection()
print("OK")
