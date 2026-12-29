# pyre-check: pypy-diverges[AssertionError]: the last case pins that `CO_NEWLOCALS` is not
# read; pypy3 gives such a function a locals mapping of its own.
# CPython-suite gap: exec tests reuse a code object across namespaces but never
# make either copy hot enough to be compiled.
# parity-tests reason: this guards pyre's LOAD_GLOBAL module-cell fold, which
# has a namespace to pin only because the JIT records one.

"""One code object, two namespaces, both hot.

`pycode.py frame_stores_global` publishes the FIRST globals dictionary on the
code object; a frame whose globals differ carries the override in its own
`debugdata` (`pyframe.py get_w_globals`).  The warm key is `(code, pc)`, so the
loop compiled for the first namespace is the loop the second namespace's frame
enters, and the module-cell fold behind `LOAD_GLOBAL` has to test the live
frame rather than the namespace it recorded.

Each module reads a different `G`, so a fold bound to the recording namespace
answers with the other module's value (or a mixture, once one iteration deopts).
Both totals are exact multiples of their own `G`, and neither is a multiple of
the other's, so a wrong fold cannot produce a passing number.
"""

SRC = """
def hot():
    t = 0
    for _ in range(60000):
        t += G
    return t
"""

code = compile(SRC, "<shared>", "exec")

import sys

# `type(sys)` rather than `types.ModuleType`: the wasm backend's stdlib does
# not carry `types`, and the class is the same object either way.
module_type = type(sys)
m1 = module_type("shared_globals_m1")
m2 = module_type("shared_globals_m2")
m1.G = 1
m2.G = 2
sys.modules["shared_globals_m1"] = m1
sys.modules["shared_globals_m2"] = m2

exec(code, m1.__dict__)
exec(code, m2.__dict__)

# Interleaved, so the second namespace enters the loop the first one compiled
# and vice versa, and so a deopt in either direction is retried while hot.
for round_ in range(6):
    a = m1.hot()
    b = m2.hot()
    assert a == 60000, f"round {round_}: shared_globals_m1.hot() = {a}"
    assert b == 120000, f"round {round_}: shared_globals_m2.hot() = {b}"

# Rebinding through one namespace must not reach the other.
m1.G = 10
assert m1.hot() == 600000, m1.hot()
assert m2.hot() == 120000, m2.hot()


# Module-level code called as a function: its locals mapping is its globals
# (`initialize_frame_scopes`), so every name it stores lands in the mapping of
# the function that ran.  A small threshold makes the caller inline the callee,
# and the branches leave the inlined body and resume it after a guard failure.
try:
    import pypyjit
except ImportError:
    pypyjit = None
else:
    pypyjit.set_param("threshold=5,function_threshold=7,trace_eagerness=2")

function_type = type(lambda: None)


def helper(v):
    if v % 7 == 0:
        return v // 7
    return v + 1


def drive(f):
    for _ in range(400):
        f()


def step(f):
    f()


def drive_nested(f):
    for _ in range(400):
        step(f)


UNOPTIMIZED = {
    "m = n * 2\n": {"m": 800},
    "if n % 5 == 0:\n    a = n\nelse:\n    b = n\n": {"a": 400, "b": 399},
    "for k in range(6):\n"
    "    if (k + n) % 4 == 0:\n        a = k + n\n    else:\n        b = k\n": {
        "a": 404,
        "b": 5,
        "k": 5,
    },
    "try:\n    if n % 5 == 0:\n        raise ValueError\n    a = n\n"
    "except ValueError:\n    b = n\n": {"a": 399, "b": 400},
    "x = helper(n)\ny = helper(x)\nif x % 3 == 0:\n    z = x\n": {
        "x": 401,
        "y": 402,
        "z": 57,
    },
    "v = n if n % 9 else 1.5\nw = v + 1\n": {"v": 400, "w": 401},
    "tmp = n\nif n % 4 == 0:\n    q = tmp\ndel tmp\n": {"q": 400},
}
for source, stored in UNOPTIMIZED.items():
    for driver in (drive, drive_nested):
        # The first namespace is the one the code object publishes; the second
        # function reads and stores through its own.
        module_code = compile("n = n + 1\n" + source, "<module code>", "exec")
        for _ in range(2):
            namespace = {"n": 0, "helper": helper}
            driver(function_type(module_code, namespace))
            namespace.pop("__builtins__", None)
            expected = {"n": 400, "helper": helper, **stored}
            assert namespace == expected, (source, driver.__name__, namespace)

# The code object of a class body has the same flags.  PyPy 3.11 passes the
# locals mapping of a class body as an argument, so it has no such call.
module_code = compile("class C:\n    n = n + 1\n    m = n * 2\n", "<class body>", "exec")
class_code = next(c for c in module_code.co_consts if hasattr(c, "co_code"))
if class_code.co_argcount == 0:
    for driver in (drive, drive_nested):
        for _ in range(2):
            namespace = {"n": 0, "__name__": "body"}
            driver(function_type(class_code, namespace))
            assert (namespace["n"], namespace["m"]) == (400, 800), (driver.__name__, namespace)

# `CO_NEWLOCALS` does not give a function without `CO_OPTIMIZED` a locals
# mapping of its own.  A mapping that the caller passes stays separate.
CO_NEWLOCALS = 0x0002
module_code = compile(
    "n = n + 1\nsame = locals() is globals()\n"
    "if n % 5 == 0:\n    a = n\nelse:\n    b = n\n",
    "<module code>",
    "exec",
)
module_code = module_code.replace(co_flags=module_code.co_flags | CO_NEWLOCALS)
namespace, mapping = {"n": 0}, {}
exec(module_code, namespace, mapping)
assert (namespace["n"], mapping) == (0, {"n": 1, "same": False, "b": 1}), (namespace, mapping)
namespace = {"n": 0}
exec(module_code, namespace)
assert (namespace["n"], namespace["same"]) == (1, True), namespace
for driver in (drive, drive_nested):
    for _ in range(2):
        namespace = {"n": 0}
        driver(function_type(module_code, namespace))
        namespace.pop("__builtins__", None)
        expected = {"n": 400, "same": True, "a": 400, "b": 399}
        assert namespace == expected, ("CO_NEWLOCALS", driver.__name__, namespace)

if pypyjit is not None:
    pypyjit.set_param("default")

print("OK")
