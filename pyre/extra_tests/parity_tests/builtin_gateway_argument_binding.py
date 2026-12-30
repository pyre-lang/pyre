# CPython-suite gap: clinic/gateway binding for missing required slots,
# explicit None vs omission on code.replace, constructor keyword rejection,
# duplicate named+positional wording, and positional-only counts is spread
# across many tests that never pin these exact calls together.
#
# parity-tests reason: Arguments._match_signature fills required slots or
# raises ArgErrMissing; an explicit None in code.replace is a supplied
# value (pycode.py replace); array.array and _SSLContext/MemoryBIO reject
# unexpected keywords; clinic reports a duplicate as
# "argument for fname() given by name ('x') and position (n)" with n
# counted without the receiver. gc.get_objects validates generation,
# then returns every object for any accepted value.
#
# pyre-check: pypy-diverges[AssertionError]: pypy3 words _sre.compile() as Pattern.__new__
# missing three arguments; str.split(" ", sep=",") as "takes no keyword
# arguments"; array.array as "does not take keyword arguments";
# _opcode.stack_effect(opcode=1) succeeds; start_new_thread takes no
# keywords in the text signature but pypy still binds some names
# differently; ssl.SSLContext.__new__ accepts unexpected keywords;
# gc.get_objects(generation) raises NotImplementedError for a
# non-None generation.

import sys


def reject(fn, message=None):
    try:
        fn()
    except TypeError as err:
        if message is not None:
            assert str(err) == message, err
        return str(err)
    raise AssertionError("expected TypeError")


def missing_sre_compile_names_pattern():
    import _sre

    reject(_sre.compile, "compile() missing required argument 'pattern' (pos 1)")


def code_replace_explicit_none_is_supplied():
    code = (lambda: None).__code__
    reject(lambda: code.replace(co_filename=None))
    reject(lambda: code.replace(co_consts=None))
    reject(lambda: code.replace(co_argcount=None))
    assert code.replace(co_name="x").co_name == "x"


def code_replace_rejects_positionals():
    code = (lambda: None).__code__
    reject(lambda: code.replace(1), "replace() takes no positional arguments")


def array_new_rejects_keywords_for_the_exact_type():
    import array

    reject(
        lambda: array.array.__new__(array.array, "i", unexpected=1),
        "array.array() takes no keyword arguments",
    )


def ssl_constructors_reject_unexpected_keywords():
    import _ssl

    ctx = _ssl._SSLContext
    reject(lambda: ctx.__new__(ctx, _ssl.PROTOCOL_TLS_CLIENT, unexpected=1))
    bio = _ssl.MemoryBIO
    reject(lambda: bio.__new__(bio, unexpected=1))


def split_duplicate_reports_position_without_self():
    reject(
        lambda: "a b".split(" ", sep=","),
        "argument for split() given by name ('sep') and position (1)",
    )


def str_duplicate_encoding_is_clinic_wording():
    reject(
        lambda: str(b"x", "utf-8", encoding="ascii"),
        "argument for str() given by name ('encoding') and position (2)",
    )


def missing_required_abs_and_len():
    reject(lambda: abs())
    reject(lambda: len())


def missing_required_signature_slots():
    import cmath
    import functools
    import math
    import unicodedata

    reject(lambda: compile(), "compile() missing required argument 'source' (pos 1)")
    reject(lambda: open(), "open() missing required argument 'file' (pos 1)")
    reject(lambda: round(), "round() missing required argument 'number' (pos 1)")
    reject(lambda: pow(), "pow() missing required argument 'base' (pos 1)")
    reject(lambda: getattr())
    reject(lambda: getattr(1))
    reject(lambda: sum())
    reject(lambda: math.log())
    reject(lambda: math.isclose())
    reject(lambda: math.isclose(1))
    reject(lambda: functools.reduce())
    reject(lambda: functools.reduce(max))
    assert "a b".split() == ["a", "b"]
    assert (1).to_bytes() == b"\x01"
    assert enumerate(["a", "b"]).__next__() == (0, "a")
    assert list(zip([1], [2])) == [(1, 2)]
    assert list(map(lambda x: x + 1, [1])) == [2]
    lst = [2, 1]
    lst.sort()
    assert lst == [1, 2]
    assert math.log(1.0) == 0.0
    assert math.isclose(1.0, 1.0)
    assert math.perm(5) == 120
    assert math.prod([2, 3]) == 6
    z = cmath.log(1 + 0j)
    assert z.real == 0.0 and z.imag == 0.0
    assert cmath.isclose(1 + 0j, 1 + 0j)
    assert unicodedata.digit("1") == 1
    assert unicodedata.name("A") == "LATIN CAPITAL LETTER A"


def opcode_stack_effect_opcode_is_positional_only():
    import _opcode

    reject(lambda: _opcode.stack_effect(opcode=1))


def thread_start_new_thread_is_positional_only():
    import _thread

    reject(
        lambda: _thread.start_new_thread(function=lambda: None, args=()),
    )


def select_select_is_positional_only():
    import select

    reject(lambda: select.select(rlist=[], wlist=[], xlist=[]))
    # `interp_select.py select(..., w_timeout=None)` — three fd lists
    # bind timeout as None (block). A zero timeout is the non-blocking form.
    # Winsock rejects a call with all three lists empty.
    if sys.platform != "win32":
        assert select.select([], [], [], 0) == ([], [], [])


def posix_stat_omitted_kwonly_uses_defaults():
    import os

    os.stat(".")


def omitted_int_and_subclass_zero():
    assert int() == 0

    class _ZeroSentinel(int):
        pass

    assert _ZeroSentinel() == 0


def omitted_gc_generation_and_stats():
    import gc

    gc.collect()
    gc.get_objects()
    gc.get_stats()

    class Sentinel:
        pass

    sentinel = Sentinel()
    print("none", any(obj is sentinel for obj in gc.get_objects()))
    print("-1", any(obj is sentinel for obj in gc.get_objects(-1)))
    for generation in (0, 1, 2):
        print("list", generation, isinstance(gc.get_objects(generation), list))
    for generation in (3, -2, "x"):
        try:
            gc.get_objects(generation)
        except Exception as exc:
            print("err", generation, type(exc).__name__, str(exc))
    if sys.implementation.name == "pyre":
        assert any(obj is sentinel for obj in gc.get_objects(1))


def contextvar_omitted_default_is_absent():
    from _contextvars import ContextVar

    var = ContextVar("x")
    assert var.get(1) == 1
    var_none = ContextVar("y", default=None)
    assert var_none.get() is None


def ffi_dlopen_omitted_flags():
    # The reference interpreter has no `_cffi_backend`. `dlopen(None)` names the
    # running process; the Windows `rdynload.dlopen` raises "cannot use None".
    if sys.implementation.name == "cpython" or sys.platform == "win32":
        return
    from _cffi_backend import FFI

    FFI().dlopen(None)


def omitted_bool_and_cell_contents():
    assert bool() is False
    from types import CellType

    cell = CellType()
    try:
        cell.cell_contents
    except ValueError:
        pass
    else:
        raise AssertionError("empty cell must raise ValueError")


def omitted_binascii_and_crc32_defaults():
    import binascii

    assert binascii.a2b_base64(b"YQ==") == b"a"
    assert binascii.b2a_base64(b"a") == b"YQ==\n"
    assert isinstance(binascii.crc32(b"x"), int)


def omitted_zlib_decompressor_wbits():
    import zlib

    zlib._ZlibDecompressor()


def omitted_socket_init_optionals():
    import _socket

    s = _socket.socket()
    s.close()


def omitted_create_dynamic_file():
    import _imp
    import types

    spec = types.SimpleNamespace(name="no_such_ext", origin="no_such_ext")
    try:
        _imp.create_dynamic(spec)
    except ImportError:
        pass


def fork_exec_omitted_allow_vfork_default():
    if sys.platform == "win32":
        return
    import _posixsubprocess

    # 22 positionals omit trailing `allow_vfork` (`Function.defs_w`).
    # Invalid `args` must TypeError on the value, not "takes exactly".
    try:
        _posixsubprocess.fork_exec(
            123,
            [b"exe"],
            True,
            (),
            None,
            [b"env"],
            -1,
            -1,
            -1,
            -1,
            1,
            2,
            3,
            4,
            True,
            True,
            0,
            False,
            [],
            0,
            -1,
            None,
        )
    except TypeError as err:
        assert "takes exactly" not in str(err), err
    else:
        raise AssertionError("expected TypeError")


def posix_spawn_omitted_sigset_defaults_are_empty():
    import os
    import sys

    spawn = getattr(os, "posix_spawn", None)
    if spawn is None:
        return
    # clinic: `setsigmask=()`, `setsigdef=()`, `file_actions=()`. Omitted
    # keywords must bind those empty tuples, not None.
    pid = spawn(sys.executable, [sys.executable, "-c", "pass"], os.environ)
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0


def pickle_dumps_omitted_kwonly_defaults():
    import pickle

    assert pickle.loads(pickle.dumps(1)) == 1


def bytesio_omitted_read_size_is_all():
    import io

    # `interp_bytesio.py` `read_w(w_size=None)` / `convert_size`: omitted
    # size is None and reads the rest of the buffer (`Function.defs_w`).
    buf = io.BytesIO()
    buf.write(b"hello")
    buf.seek(0)
    assert buf.read() == b"hello"
    buf = io.BytesIO(b"hello")
    assert buf.read(1) == b"h"
    assert buf.read() == b"ello"
    assert io.BytesIO().getvalue() == b""
    assert io.BytesIO(b"ab").readline() == b"ab"


def itertools_product_and_batched_omitted_kwonly():
    import itertools

    assert list(itertools.product("ab", "cd")) == [
        ("a", "c"),
        ("a", "d"),
        ("b", "c"),
        ("b", "d"),
    ]
    assert list(itertools.batched("abcdef", 2)) == [("a", "b"), ("c", "d"), ("e", "f")]
    assert list(itertools.accumulate([1, 2, 3])) == [1, 3, 6]
    assert list(itertools.zip_longest("ab", "c")) == [("a", "c"), ("b", None)]


def structseq_omitted_dict_and_function_name():
    import os

    st = os.stat(".")
    assert type(st)(tuple(st))
    import types

    def inner():
        pass

    fn = types.FunctionType(inner.__code__, {})
    assert fn.__name__ == "inner"


def register_at_fork_omitted_before_is_absent():
    import os

    if not hasattr(os, "register_at_fork"):
        return
    os.register_at_fork(after_in_child=lambda: None)
    reject(lambda: os.register_at_fork(before=None))
    reject(lambda: os.register_at_fork(1), "register_at_fork() takes no positional arguments")


def omitted_sys_exit_defaults_to_none():
    import sys

    try:
        sys.exit()
    except SystemExit as err:
        assert err.code is None
    else:
        raise AssertionError("expected SystemExit")
    reject(lambda: sys.exit(unexpected=1))


def omitted_set_asyncgen_hooks():
    import sys

    sys.set_asyncgen_hooks()


def contextvar_missing_name_is_exact_arity():
    from _contextvars import ContextVar

    reject(
        lambda: ContextVar(),
        "ContextVar() takes exactly 1 positional argument (0 given)",
    )


def unicodedata_and_cmath_signatures():
    import cmath
    import unicodedata

    for owner, prefix in (
        (unicodedata, "unicodedata"),
        (unicodedata.ucd_3_2_0, "UCD"),
    ):
        reject(
            lambda: owner.category(),
            f"{prefix}.category() takes exactly one argument (0 given)",
        )
        reject(lambda: owner.category(chr="A"), f"{prefix}.category() takes no keyword arguments")
        reject(lambda: owner.digit(), "digit expected at least 1 argument, got 0")
        reject(lambda: owner.digit("1", 2, 3), "digit expected at most 2 arguments, got 3")
        reject(lambda: owner.normalize("NFC"), "normalize expected 2 arguments, got 1")
        reject(lambda: owner.normalize("BAD", 1), "normalize() argument 2 must be str, not int")
        reject(lambda: owner.normalize(1, 1), "normalize() argument 1 must be str, not int")
        reject(
            lambda: owner.is_normalized("BAD", 1),
            "is_normalized() argument 2 must be str, not int",
        )
        assert owner.digit("7") == 7
        assert owner.digit("x", None) is None
        assert owner.name("A") == "LATIN CAPITAL LETTER A"
    assert [str(s) for s in unicodedata.iter_graphemes("abc", 1)] == ["b", "c"]
    reject(lambda: cmath.sin(), "cmath.sin() takes exactly one argument (0 given)")
    reject(lambda: cmath.log(), "log expected at least 1 argument, got 0")
    reject(lambda: cmath.rect(1), "rect expected 2 arguments, got 1")
    reject(lambda: cmath.isclose(1), "isclose() missing required argument 'b' (pos 2)")
    assert cmath.log(8, 2) == cmath.log(8) / cmath.log(2)
    assert cmath.isclose(1, 1 + 1e-10) and not cmath.isclose(1, 2)
    assert cmath.isclose(b=1, a=1.5, abs_tol=1)

    class FloatAndIndex:
        def __float__(self):
            return 2.0

        def __index__(self):
            return 7

    class BadComplex:
        def __complex__(self):
            return 3

    assert cmath.isclose(FloatAndIndex(), 2)
    reject(lambda: cmath.sqrt("x"), "must be real number, not str")
    reject(lambda: cmath.isclose(1, None), "must be real number, not NoneType")
    reject(
        lambda: cmath.sqrt(BadComplex()),
        f"{BadComplex.__qualname__}.__complex__() must return a complex, not int",
    )


def positional_only_signatures_word_the_count():
    import _random
    import _thread
    import binascii
    from collections import deque

    reject(lambda: _thread.get_ident(1), "_thread.get_ident() takes no arguments (1 given)")
    reject(lambda: _thread.get_ident(x=1), "_thread.get_ident() takes no keyword arguments")
    reject(
        lambda: _thread.get_ident(1, x=1),
        "_thread.get_ident() takes no keyword arguments",
    )
    random = _random.Random()
    reject(lambda: random.getstate(1), "Random.getstate() takes no arguments (1 given)")
    items = deque()
    reject(lambda: items.append(), "deque.append() takes exactly one argument (0 given)")
    reject(lambda: items.append(1, 2), "deque.append() takes exactly one argument (2 given)")
    reject(lambda: items.append(item=1), "deque.append() takes no keyword arguments")
    reject(lambda: items.insert(1), "insert expected 2 arguments, got 1")
    reject(lambda: items.rotate(1, 2), "rotate expected at most 1 argument, got 2")
    reject(lambda: items.rotate(None), "'NoneType' object cannot be interpreted as an integer")
    items.extend((1, 2, 3))
    items.rotate()
    assert list(items) == [3, 1, 2]
    assert deque.rotate.__text_signature__ == "($self, n=1, /)"
    reject(lambda: bin(), "bin() takes exactly one argument (0 given)")
    reject(lambda: bin(1, 2), "bin() takes exactly one argument (2 given)")
    reject(lambda: items.clear(1), "deque.clear() takes no arguments (1 given)")
    reject(lambda: items.__len__(1), "expected 0 arguments, got 1")
    reject(lambda: binascii.crc_hqx(b""), "crc_hqx expected 2 arguments, got 1")
    reject(lambda: binascii.crc32(), "crc32 expected at least 1 argument, got 0")
    reject(lambda: binascii.crc32(b"", 0, 0), "crc32 expected at most 2 arguments, got 3")
    reject(
        lambda: binascii.crc32(b"", None),
        "'NoneType' object cannot be interpreted as an integer",
    )
    view = memoryview(bytearray(1))
    reject(
        lambda: view.__release_buffer__(),
        "__release_buffer__ expected 1 argument, got 0",
    )
    reject(lambda: view.__delitem__(), "expected 1 argument, got 0")
    for count in (0, 1, 3, 12):
        reject(
            lambda: filter(*[None] * count),
            f"filter expected 2 arguments, got {count}",
        )


def time_argument_conversions():
    import errno
    import os
    import time

    class Index:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            return self.value

        def __float__(self):
            return 100.0

    class BadIndex:
        def __index__(self):
            raise KeyError("index")

    assert time.gmtime(Index(9)).tm_sec == 9
    assert time.gmtime(-0.5).tm_sec == 59
    reject(lambda: time.gmtime("x"), "must be real number, not str")
    for convert in (time.gmtime, time.localtime, time.ctime):
        for value, message in (
            (float("nan"), "Invalid value NaN (not a number)"),
            (2**70, "timestamp out of range for platform time_t"),
        ):
            try:
                convert(value)
            except (ValueError, OverflowError) as e:
                assert str(e) == message, e
            else:
                raise AssertionError(value)
        try:
            convert(BadIndex())
        except KeyError:
            pass
        else:
            raise AssertionError("the error of __index__ was replaced")

    nine = (2020, 1, 1, 0, 0, 0, 0, 1, 0)
    needs_tuple = "Tuple or struct_time argument required"
    for name, convert in (
        ("asctime", time.asctime),
        ("mktime", time.mktime),
        ("strftime", lambda t: time.strftime("%Y", t)),
    ):
        for value in (None, "x", 1, list(nine)):
            reject(lambda: convert(value), needs_tuple)
        for value in (nine[:8], nine + ("UTC",), nine + ("UTC", 0)):
            reject(lambda: convert(value), f"{name}(): illegal time tuple argument")
        reject(
            lambda: convert((2020, 1.5) + nine[2:]),
            "'float' object cannot be interpreted as an integer",
        )
        assert convert((Index(2020),) + nine[1:]) == convert(nine)
    # Only strftime and asctime check the ranges; mktime normalises the fields.
    for day_of_week in (-5, 2**31 - 1):
        odd = nine[:6] + (day_of_week,) + nine[7:]
        for convert in (time.asctime, lambda t: time.strftime("%a", t)):
            try:
                convert(odd)
            except ValueError as e:
                assert str(e) == "day of week out of range", e
            else:
                raise AssertionError(day_of_week)
        assert time.mktime(odd) == time.mktime(nine)
    month_zero = (2020, 0) + nine[2:]
    assert time.asctime(month_zero) == time.asctime(nine)
    assert time.mktime(month_zero) == time.mktime((2019, 12) + nine[2:])
    assert time.mktime(nine[:2] + (0,) + nine[3:]) == time.mktime((2019, 12, 31) + nine[3:])
    try:
        time.get_clock_info("time\0")
    except ValueError as e:
        assert str(e) == "embedded null character", e
    else:
        raise AssertionError("a NUL in the clock name was accepted")
    reject(lambda: time.strftime(None), "strftime() argument 1 must be str, not None")
    reject(
        lambda: time.get_clock_info(None),
        "get_clock_info() argument 1 must be str, not None",
    )
    assert time.sleep.__text_signature__.endswith(", object, /)")

    if os.name != "posix":
        return
    # The C library names the zone of `gmtime`: "UTC" or "GMT".
    utc = time.gmtime(0)
    assert time.strftime("%Z", utc) == utc.tm_zone
    local = tuple(time.localtime(0))
    assert time.strftime("%Z", time.struct_time(local + ("ABC", 0))) == "ABC"
    clock = time.CLOCK_REALTIME
    assert time.clock_gettime.__text_signature__ == "($module, clk_id, /)"
    assert time.clock_gettime(Index(clock)) > 0
    assert time.clock_getres(Index(clock)) > 0
    for read in (time.clock_gettime, time.clock_gettime_ns):
        reject(lambda: read(None), "clk_id should be integer, not NoneType")
        reject(lambda: read(2**70), "clk_id should be integer, not int")
        reject(lambda: read(BadIndex()), "clk_id should be integer, not BadIndex")
    for read in (time.clock_gettime, time.clock_gettime_ns, time.clock_getres):
        try:
            read(9999)
        except OSError as e:
            assert (e.errno, e.args[1]) == (errno.EINVAL, os.strerror(errno.EINVAL)), e
        else:
            raise AssertionError("an unknown clock was read")
    if hasattr(time, "clock_settime_ns"):
        # The error of the value's `__index__` is raised before the clock is set.
        class Overflows:
            def __index__(self):
                raise error

        error = OverflowError("own")
        try:
            time.clock_settime_ns(-1, Overflows())
        except OverflowError as e:
            assert e is error, e
        else:
            raise AssertionError("clock_settime_ns accepted the value")
    reject(
        lambda: time.clock_getres("x"),
        "'str' object cannot be interpreted as an integer",
    )


def thread_function_arguments():
    import _thread

    make = _thread._make_thread_handle
    reject(make, "_thread._make_thread_handle() takes exactly one argument (0 given)")
    for value in (None, "x", 1.5):
        reject(lambda: make(value), "ident must be an integer")
    for value, message in (
        (-1, "can't convert negative int to unsigned"),
        (-(2**70), "can't convert negative int to unsigned"),
        (2**70, "int too big to convert"),
    ):
        try:
            make(value)
        except OverflowError as e:
            assert str(e) == message, e
        else:
            raise AssertionError(value)

    def nothing():
        pass

    start = _thread.start_joinable_thread
    reject(lambda: start(1, 2), "thread function must be callable")
    reject(lambda: start(nothing, 1), "'handle' must be a _ThreadHandle")
    start(nothing).join()
    start(function=nothing, handle=None, daemon=False).join()
    reject(lambda: _thread.start_new_thread(nothing, 1), "2nd arg must be a tuple")
    reject(
        lambda: _thread.start_new_thread(nothing, (), None),
        "optional 3rd arg must be a dictionary",
    )
    reject(lambda: _thread._count(1), "_thread._count() takes no arguments (1 given)")
    reject(
        lambda: _thread._excepthook(1),
        "_thread.excepthook argument type must be ExceptHookArgs",
    )


def gc_function_arguments():
    import gc

    assert gc.set_threshold.__text_signature__ is None
    assert gc.isenabled.__text_signature__ == "($module, /)"
    assert gc.set_debug.__text_signature__ == "($module, flags, /)"
    assert gc.is_tracked.__text_signature__ == "($module, obj, /)"
    assert gc.is_finalized.__text_signature__ == "($module, obj, /)"
    reject(lambda: gc.isenabled(1), "gc.isenabled() takes no arguments (1 given)")
    reject(lambda: gc.get_count(x=1), "gc.get_count() takes no keyword arguments")
    reject(gc.is_tracked, "gc.is_tracked() takes exactly one argument (0 given)")
    reject(lambda: gc.is_tracked(obj=1), "gc.is_tracked() takes no keyword arguments")
    reject(lambda: gc.set_debug(flags=0), "gc.set_debug() takes no keyword arguments")
    reject(lambda: gc.get_referents(x=1), "gc.get_referents() takes no keyword arguments")

    class Threshold:
        def __init__(self, value):
            self.value = value

        def __index__(self):
            gc.collect()
            return self.value

    old = gc.get_threshold()
    try:
        gc.set_threshold(*map(Threshold, (700, 11, 12)))
        assert gc.get_threshold() == (700, 11, 12)
        gc.set_threshold(701)
        assert gc.get_threshold() == (701, 11, 12)
        count_error = "gc.set_threshold requires 1 to 3 arguments"
        reject(gc.set_threshold, count_error)
        reject(lambda: gc.set_threshold(1, 2, 3, 4), count_error)
        reject(lambda: gc.set_threshold(threshold0=1))
        reject(
            lambda: gc.set_threshold(1, None),
            "'NoneType' object cannot be interpreted as an integer",
        )
        for value in (2**31, 2**70):
            try:
                gc.set_threshold(1, value)
            except OverflowError:
                pass
            else:
                raise AssertionError(value)
        assert gc.get_threshold() == (701, 11, 12)
    finally:
        gc.set_threshold(*old)

    debug = gc.get_debug()
    for value in (2**31, 2**70):
        try:
            gc.set_debug(value)
        except OverflowError as err:
            assert str(err) == "Python int too large to convert to C int", err
        else:
            raise AssertionError(value)
    assert gc.get_debug() == debug


missing_sre_compile_names_pattern()
code_replace_explicit_none_is_supplied()
code_replace_rejects_positionals()
array_new_rejects_keywords_for_the_exact_type()
ssl_constructors_reject_unexpected_keywords()
split_duplicate_reports_position_without_self()
str_duplicate_encoding_is_clinic_wording()
missing_required_abs_and_len()
missing_required_signature_slots()
opcode_stack_effect_opcode_is_positional_only()
thread_start_new_thread_is_positional_only()
select_select_is_positional_only()
posix_stat_omitted_kwonly_uses_defaults()
omitted_int_and_subclass_zero()
omitted_gc_generation_and_stats()
contextvar_omitted_default_is_absent()
ffi_dlopen_omitted_flags()
omitted_bool_and_cell_contents()
omitted_binascii_and_crc32_defaults()
omitted_zlib_decompressor_wbits()
omitted_socket_init_optionals()
omitted_create_dynamic_file()
fork_exec_omitted_allow_vfork_default()
posix_spawn_omitted_sigset_defaults_are_empty()
pickle_dumps_omitted_kwonly_defaults()
bytesio_omitted_read_size_is_all()
register_at_fork_omitted_before_is_absent()
itertools_product_and_batched_omitted_kwonly()
structseq_omitted_dict_and_function_name()
omitted_sys_exit_defaults_to_none()
omitted_set_asyncgen_hooks()
contextvar_missing_name_is_exact_arity()
positional_only_signatures_word_the_count()
unicodedata_and_cmath_signatures()
time_argument_conversions()
thread_function_arguments()
gc_function_arguments()
print("OK")
