# pyre-check: pypy-diverges[SyntaxError]: `exec` on pypy3 compiles the source before it checks the namespaces, so the invalid source is reported first
# CPython-suite gap: no suite test passes `exec` or `eval` an invalid namespace
# together with an invalid source, or changes a caller's cell from a warning
# raised while the source is compiled.
# parity-tests reason: this guards that both namespaces are checked, and the
# implicit locals captured, before the source is looked at.
import warnings


def error_type(func, *args):
    try:
        func(*args)
    except TypeError:
        return "TypeError"
    return None


def seen_after_a_compile_warning(run):
    x = "before"

    def show(*args, **kwargs):
        nonlocal x
        x = "after"

    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = show
        if run is eval:
            out.append(eval("(x, 1 is 1)[0]"))
        else:
            exec("out.append((x, 1 is 1)[0])")
    # The warning did run, after the locals were captured.
    assert x == "after"
    return out


assert error_type(eval, "1+", 5) == "TypeError"
assert error_type(eval, "1+", {}, 5) == "TypeError"
assert seen_after_a_compile_warning(eval) == ["before"]

assert error_type(exec, "1+", 5) == "TypeError"
assert error_type(exec, "1+", {}, 5) == "TypeError"
assert seen_after_a_compile_warning(exec) == ["before"]

print("OK")
