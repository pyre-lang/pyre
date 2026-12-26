# pyre-check: skip-cpython
# pyre-check: requires-modules=_cffi_backend
# pyre-check: skip-platforms=win32
# Characters of a `bytes` object copied into C memory from a compiled loop:
# a `char *` and a `_Bool *` argument, an array initializer, a slice
# assignment and `memmove`. Each result is checked on every iteration. In
# traced code a string is its object, so a copy that starts from an address
# computed there reads the object header instead of the characters.
#
# `_cffi_backend` is not a CPython builtin, so pypy alone is the oracle. No
# `max-pypy-ratio`: the libffi call dominates the time, as in
# `cffi_lib_attr_cell`.
import _cffi_backend as b

N = 3000
CHAR = b.new_primitive_type("char")
CHAR_P = b.new_pointer_type(CHAR)
CHAR_A = b.new_array_type(CHAR_P, None)
BOOL_P = b.new_pointer_type(b.new_primitive_type("_Bool"))
SIZE_T = b.new_primitive_type("size_t")
INT = b.new_primitive_type("int")
lib = b.load_library(None, 0)
strlen = lib.load_function(b.new_function_type((CHAR_P,), SIZE_T), "strlen")
strlen_bool = lib.load_function(b.new_function_type((BOOL_P,), SIZE_T), "strlen")
strcmp = lib.load_function(b.new_function_type((CHAR_P, CHAR_P), INT), "strcmp")


def argument(value):
    wrong = 0
    for _ in range(N):
        if strlen(value) != len(value):
            wrong += 1
    return wrong


def bool_argument(value):
    wrong = 0
    for _ in range(N):
        if strlen_bool(value) != len(value):
            wrong += 1
    return wrong


def two_arguments(left, right):
    wrong = 0
    for _ in range(N):
        if strcmp(left, right) != 0:
            wrong += 1
    return wrong


def initializer(value):
    wrong = 0
    for _ in range(N):
        if b.string(b.newp(CHAR_A, value)) != value:
            wrong += 1
    return wrong


def slice_assignment(value):
    target = b.newp(CHAR_A, 32)
    n = len(value)
    wrong = 0
    for _ in range(N):
        target[0:n] = b"\xff" * n
        target[0:n] = value
        if b.string(target) != value:
            wrong += 1
    return wrong


def move(value):
    target = b.newp(CHAR_A, 32)
    n = len(value)
    wrong = 0
    for _ in range(N):
        target[0] = b"\xff"
        b.memmove(target, value, n)
        if b.string(target) != value:
            wrong += 1
    return wrong


print("argument", argument(b"abcdefghij"))
print("bool argument", bool_argument(b"\x01\x01\x01"))
print("two arguments", two_arguments(b"klmnop", b"klmnop"))
print("initializer", initializer(b"qrstuv"))
print("slice assignment", slice_assignment(b"wxyz01"))
print("memmove", move(b"234567"))
