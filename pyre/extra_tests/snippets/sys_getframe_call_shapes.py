# pyre-check: gate=1
# Call-shape contract for `sys._getframe` after `BuiltinCode1` registration
# (`vm.py _getframe` `@unwrap_spec(depth=int)` → `fast_natural_arity = 1`).
import sys

failures = []


def note(ok, msg):
    if not ok:
        failures.append(msg)


def f():
    try:
        frame = sys._getframe()
        note(frame.f_code is f.__code__, "sys._getframe() did not return f's frame")
    except Exception as exc:
        failures.append(f"sys._getframe() raised {type(exc).__name__}: {exc}")
    try:
        frame = sys._getframe(0)
        note(frame.f_code is f.__code__, "sys._getframe(0) did not return f's frame")
    except Exception as exc:
        failures.append(f"sys._getframe(0) raised {type(exc).__name__}: {exc}")


def g():
    def inner():
        try:
            frame = sys._getframe(1)
            note(frame.f_code is g.__code__, "sys._getframe(1) did not return g's frame")
        except Exception as exc:
            failures.append(f"sys._getframe(1) raised {type(exc).__name__}: {exc}")

    inner()


def expect(exc_type, call, label):
    try:
        call()
    except exc_type:
        return
    except Exception as exc:
        failures.append(
            f"{label} raised {type(exc).__name__}: {exc} (expected {exc_type.__name__})"
        )
        return
    failures.append(f"{label} did not raise {exc_type.__name__}")


f()
g()
expect(TypeError, lambda: sys._getframe(1, 2), "sys._getframe(1, 2)")
expect(TypeError, lambda: sys._getframe(depth=1), "sys._getframe(depth=1)")
expect(ValueError, lambda: sys._getframe(-1), "sys._getframe(-1)")

if failures:
    raise AssertionError("\n".join(failures))
