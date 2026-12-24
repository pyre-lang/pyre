# pyre-check: gate=1
# Call-shape contract for `sys._getframe` after `BuiltinCode1` registration
# (`vm.py _getframe` `@unwrap_spec(depth=int)` → `fast_natural_arity = 1`).
import sys


def outer():
    def inner():
        return sys._getframe(), sys._getframe(0), sys._getframe(-1), sys._getframe(1)

    codes = [frame.f_code for frame in inner()]
    assert codes == [inner.__code__] * 3 + [outer.__code__], codes


outer()
for label, exc_type, call in [
    ("(1, 2)", TypeError, lambda: sys._getframe(1, 2)),
    ("(depth=1)", TypeError, lambda: sys._getframe(depth=1)),
]:
    try:
        call()
    except exc_type:
        continue
    raise AssertionError(f"sys._getframe{label} did not raise {exc_type.__name__}")
