# CPython-suite gap: no suite test changes a caller's cell from the globals
# mapping while `exec` or `eval` looks for `__builtins__` in it.
# parity-tests reason: this guards the order of the locals capture and that lookup.
#
# `exec` and `eval` without namespaces capture the caller's locals before they
# look for `__builtins__` in the globals. A globals mapping whose methods run
# Python code during that lookup cannot change what was captured.
import types


class Globals(dict):
    hook = None

    def _run_hook(self, key):
        if key == "__builtins__" and Globals.hook is not None:
            Globals.hook()

    def __contains__(self, key):
        self._run_hook(key)
        return dict.__contains__(self, key)

    def setdefault(self, key, default=None):
        self._run_hook(key)
        return dict.setdefault(self, key, default)


def with_eval():
    x = "before"

    def change():
        nonlocal x
        x = "after"

    Globals.hook = change
    seen = eval("x")
    Globals.hook = None
    return seen


def with_exec():
    x = "before"
    out = []

    def change():
        nonlocal x
        x = "after"

    Globals.hook = change
    exec("out.append(x)")
    Globals.hook = None
    return out


for func, expected in ((with_eval, "before"), (with_exec, ["before"])):
    seen = types.FunctionType(func.__code__, Globals(globals()))()
    assert seen == expected, (func.__name__, seen)

print("OK")
