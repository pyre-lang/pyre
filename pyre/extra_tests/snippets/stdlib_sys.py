# pyre-check: gate=1
import os
import subprocess
import sys

from testutils import assert_raises

assert os.path.isabs(sys.executable) and os.path.exists(sys.executable), sys.executable
print(sys.argv)
assert sys.argv[0].endswith(".py")

assert (
    sys.platform == "linux"
    or sys.platform == "darwin"
    or sys.platform == "win32"
    or sys.platform == "wasi"
    or sys.platform == "unknown"
)

if hasattr(sys, "_framework"):
    assert type(sys._framework) is str

assert isinstance(sys.builtin_module_names, tuple)
assert "sys" in sys.builtin_module_names

assert isinstance(sys.implementation.name, str)
assert isinstance(sys.implementation.cache_tag, str)

assert sys.getfilesystemencoding() == "utf-8"
assert sys.getfilesystemencodeerrors().startswith("surrogate")

assert sys.byteorder == "little" or sys.byteorder == "big"

assert isinstance(sys.flags, tuple)
assert type(sys.flags).__name__ == "flags"
assert type(sys.flags.optimize) is int
assert sys.flags[3] == sys.flags.optimize
assert sys.maxunicode == 1114111


# Tracing:

events = []


def trc(frame, event, arg):
    fn_name = frame.f_code.co_name
    events.append((fn_name, event, arg))
    print("trace event:", fn_name, event, arg)


def demo(x):
    if x > 0:
        demo(x - 1)


sys.settrace(trc)
demo(5)
sys.settrace(None)

assert ("demo", "call", None) in events

assert sys.exc_info() == (None, None, None)

try:
    1 / 0
except ZeroDivisionError as exc:
    exc_info = sys.exc_info()
    assert exc_info[0] == type(exc) == ZeroDivisionError
    assert exc_info[1] == exc


# Recursion:


def recursive_call(n):
    if n > 0:
        recursive_call(n - 1)


sys.setrecursionlimit(200)
assert sys.getrecursionlimit() == 200

with assert_raises(RecursionError):
    recursive_call(300)

if sys.platform.startswith("win"):
    winver = sys.getwindowsversion()
    print(f"winver: {winver} {winver.platform_version}")

    # the biggest value of wSuiteMask (https://docs.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-osversioninfoexa#members).
    all_masks = (
        0x00000004
        | 0x00000400
        | 0x00004000
        | 0x00000080
        | 0x00000002
        | 0x00000040
        | 0x00000200
        | 0x00000100
        | 0x00000001
        | 0x00000020
        | 0x00002000
        | 0x00000010
        | 0x00008000
        | 0x00020000
    )

    # We really can't test if the results are correct, so it just checks for meaningful value
    assert winver.major > 6
    assert winver.minor >= 0
    assert winver.build > 0
    assert winver.platform == 2
    assert isinstance(winver.service_pack, str)
    assert 0 <= winver.suite_mask <= all_masks
    assert 1 <= winver.product_type <= 3

    # XXX if platform_version is implemented correctly, this'll break on compatibility mode or a build without manifest
    # these fields can mismatch in CPython
    assert winver.major == winver.platform_version[0]
    assert winver.minor == winver.platform_version[1]
    # assert winver.build == winver.platform_version[2]

# test int_max_str_digits getter and setter

assert sys.get_int_max_str_digits() == 4300
sys.set_int_max_str_digits(640)
assert sys.get_int_max_str_digits() == 640
sys.set_int_max_str_digits(0)
assert sys.get_int_max_str_digits() == 0

with assert_raises(ValueError):
    sys.set_int_max_str_digits(1)

sys.set_int_max_str_digits(1000)
assert sys.get_int_max_str_digits() == 1000

# Test the PYTHONSAFEPATH environment variable
code = "import sys; print(sys.flags.safe_path)"
env = dict(os.environ)
env.pop("PYTHONSAFEPATH", None)
args = (sys.executable, "-P", "-c", code)

proc = subprocess.run(args, stdout=subprocess.PIPE, universal_newlines=True, env=env)
assert proc.stdout.rstrip() == "True", proc
assert proc.returncode == 0, proc


def safe_path_flag(env, *opts):
    proc = subprocess.run(
        (sys.executable, *opts, "-c", code),
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc
    return proc.stdout.rstrip()


# The variable alone enables safe path; it is a presence flag, so any non-empty
# value counts and an empty one is treated as unset.
env["PYTHONSAFEPATH"] = "1"
assert safe_path_flag(env) == "True"
env["PYTHONSAFEPATH"] = "0"
assert safe_path_flag(env) == "True"
env["PYTHONSAFEPATH"] = ""
assert safe_path_flag(env) == "False"

# -E ignores every PYTHON* variable, but an explicit -P still wins.
env["PYTHONSAFEPATH"] = "1"
assert safe_path_flag(env, "-E") == "False"
assert safe_path_flag(env, "-E", "-P") == "True"

assert sys._getframemodulename() == "__main__", sys._getframemodulename()

# PyPy's `vm.getsizeof(space, w_object, w_default=None)` accepts one or two
# positional arguments. The reference interpreter likewise rejects every
# excess argument.
with assert_raises(TypeError):
    sys.getsizeof()

with assert_raises(TypeError):
    sys.getsizeof(object(), 1, 2)

with assert_raises(TypeError):
    sys.getsizeof("x", 1, 2)

# `sys.getsizeof` adds a pre-header the object's type asks for, read off the
# type's flags rather than off the object's current tracked state: two
# managed-prefix words for a heap instance with a managed dict or weakref slot,
# and a two-word PyGC_Head for a type the collector tracks.
#
# The PyGC_Head half exists only in a build that has a global interpreter lock.
# Without one the collector keeps its bits in the object header, so the header
# a tracked type already carries covers it and the pre-header charges nothing;
# `Py_GIL_DISABLED` is the config var that names which of the two layouts the
# running build was compiled with.
import sysconfig

pointer_size = (sys.maxsize.bit_length() + 7) // 8
gc_head = 0 if sysconfig.get_config_var("Py_GIL_DISABLED") else 2 * pointer_size
managed_prefix = 2 * pointer_size


class SizeofPlain:
    pass


class SizeofSlotted:
    __slots__ = ("a",)


class SizeofWeakSlot:
    __slots__ = ("__weakref__",)


def sizeof_function():
    pass


def sizeof_generator():
    yield 1


import weakref as sizeof_weakref

no_preheader = [
    object(), None, Ellipsis, NotImplemented, 5, 2**300, True, 1.5, 1j,
    "abc", b"abc", bytearray(b"a"), range(3), sizeof_function.__code__,
    int, type, object,
]
gc_only = [
    [], (), (1,), {1: 2}, {1}, frozenset({1}), slice(1), memoryview(b"ab"),
    map(str, []), filter(None, []), zip(), enumerate([]), reversed([]), sys,
    sizeof_function, sizeof_generator(), len, list.append, object.__init__,
    property(), staticmethod(sizeof_function), classmethod(sizeof_function),
    sizeof_weakref.ref(SizeofPlain()), SizeofPlain, SizeofSlotted(),
]
gc_and_managed = [SizeofPlain(), SizeofWeakSlot()]

for expected, group in (
    (0, no_preheader),
    (gc_head, gc_only),
    (gc_head + managed_prefix, gc_and_managed),
):
    for obj in group:
        actual = sys.getsizeof(obj) - type(obj).__sizeof__(obj)
        assert actual == expected, (type(obj).__name__, actual, expected)


class NegativeSizeof:
    def __sizeof__(self):
        return -1


class NonIntegerSizeof:
    def __sizeof__(self):
        return "x"


with assert_raises(ValueError):
    sys.getsizeof(NegativeSizeof())
with assert_raises(TypeError):
    sys.getsizeof(NonIntegerSizeof())
assert sys.getsizeof([], 123) == sys.getsizeof([])


def test_getframemodulename():
    return sys._getframemodulename()


def test_getframemodulename_one_up():
    return sys._getframemodulename(1)


assert sys._getframemodulename() == __name__
assert test_getframemodulename() == __name__
assert test_getframemodulename_one_up() == __name__

# The module name reported for a frame `depth` levels up is that frame's
# `globals["__name__"]`, and a depth past the bottom of the stack reports None.
depth = 0
while True:
    try:
        walked = sys._getframe(depth)
    except ValueError:
        break
    assert sys._getframemodulename(depth) == walked.f_globals["__name__"]
    depth += 1
assert sys._getframemodulename(depth) is None

# The post-decrement `depth-- > 0` test fails immediately for a negative depth,
# so a negative walks zero frames rather than off the stack.
assert sys._getframemodulename(-1) == __name__
assert sys._getframemodulename(depth=0) == __name__

with assert_raises(TypeError):
    sys._getframemodulename(0, depth=0)
with assert_raises(TypeError):
    sys._getframemodulename("0")
with assert_raises(TypeError):
    sys._getframemodulename(0.0)

# `sys__getframemodulename_impl` reads the module off the frame's function
# object (`PyFunction_GetModule`). A frame here follows `pyframe.py`'s layout,
# which carries `pycode` and `w_globals` but no link back to the function, so
# the name comes from `globals["__name__"]` — the value `__module__` is
# initialised from. The two answers part only for a `__module__` reassigned
# after definition, which is why that case is not asserted.
