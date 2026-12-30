# pyre-check: pypy-diverges[AssertionError]: PyPy accepts a subclass of str or bytes as a TypeIgnore tag, and converts a nested If before its position.
# CPython-suite gap: test_ast does not build a Module whose body and type_ignores are both invalid, a TypeIgnore with a bytes tag, or a nested If with an invalid lineno.
# parity-tests reason: these pin the order and the accepted types of the object conversion.

import ast


def expect_compile(tree, err, message):
    try:
        compile(tree, "<x>", "exec")
    except err as exc:
        assert str(exc) == message, str(exc)
        return
    raise AssertionError(f"expected {err.__name__}: {message!r}")


expect_compile(
    ast.Module(body=[1], type_ignores=[2]),
    TypeError,
    'required field "lineno" missing from stmt',
)

for tag in ("x", b"x", "\udc80"):
    got = compile(
        ast.Module(body=[], type_ignores=[ast.TypeIgnore(1, tag)]),
        "<x>",
        "exec",
        ast.PyCF_ONLY_AST,
    ).type_ignores[0].tag
    assert got == tag
    assert type(got) is type(tag)

got = compile(
    ast.Module(body=[], type_ignores=[ast.TypeIgnore(-1, "x")]),
    "<x>",
    "exec",
    ast.PyCF_ONLY_AST,
)
assert got.type_ignores[0].lineno == -1


class StrSub(str):
    pass


class BytesSub(bytes):
    pass


for tag in (StrSub("x"), BytesSub(b"x"), None, 5):
    expect_compile(
        ast.Module(body=[], type_ignores=[ast.TypeIgnore(1, tag)]),
        TypeError,
        "AST string must be of type str",
    )

inner = ast.If(
    test=ast.Constant(True, lineno=1, col_offset=0),
    body=[3],
    orelse=[],
    lineno="x",
    col_offset=0,
)
outer = ast.If(
    test=ast.Constant(True, lineno=1, col_offset=0),
    body=[ast.Pass(lineno=1, col_offset=0)],
    orelse=[inner],
    lineno=1,
    col_offset=0,
)
expect_compile(
    ast.Module(body=[outer], type_ignores=[]),
    ValueError,
    "invalid integer value: 'x'",
)

print("OK")
