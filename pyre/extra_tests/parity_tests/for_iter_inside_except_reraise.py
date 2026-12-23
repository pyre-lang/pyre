# CPython-suite gap: the suite does not run a hot user-defined iterator to
# exhaustion inside an `except` body and then re-raise the handled exception
# with a bare `raise`.
# parity-tests reason: FOR_ITER consumes a StopIteration, and the frame state
# on the consuming edge must keep naming the exception the enclosing handler
# caught -- otherwise the bare `raise` re-raises the loop's own exhaustion
# signal instead of the handled exception.

try:
    import pypyjit

    pypyjit.set_param("threshold=1,function_threshold=1")
except ImportError:
    pass


class It:
    """A user-defined iterator, so FOR_ITER takes the instance `__next__` route."""

    def __init__(self, n):
        self.n = n

    def __iter__(self):
        return self

    def __next__(self):
        if self.n <= 0:
            raise StopIteration
        self.n -= 1
        return self.n


def bare_reraise(n):
    """The bare `raise` sits in the handler body, uncovered by any other try."""
    try:
        raise ValueError("outer")
    except ValueError:
        for _ in It(n):
            pass
        raise


def bare_reraise_nested(n):
    """Two handlers deep: the innermost handled exception wins."""
    try:
        raise KeyError("outer")
    except KeyError:
        try:
            raise IndexError("inner")
        except IndexError:
            for _ in It(n):
                pass
            raise


def reraise_by_name(n):
    """The named-exception control: `raise e` never reads the frame's pair."""
    try:
        raise ValueError("outer")
    except ValueError as e:
        for _ in It(n):
            pass
        raise e


def propagate_from_handler(n):
    """A fresh raise out of the handler chains the handled exception as context."""
    try:
        raise ValueError("outer")
    except ValueError:
        for _ in It(n):
            pass
        raise TypeError("fresh")


def caught(fn, n):
    try:
        fn(n)
    except BaseException as e:  # noqa: BLE001 - the defect swaps the exception type
        context = type(e.__context__).__name__ if e.__context__ is not None else None
        return (type(e).__name__, str(e), context)
    return ("no exception", "", None)


def context_name(exc):
    if exc is None or exc.__context__ is None:
        return None
    return type(exc.__context__).__name__


def hot_raise_catch_loop(n):
    """A hot raise+catch traced at top level."""
    last = None
    for _ in range(n):
        try:
            raise TypeError("inner")
        except TypeError as e:
            last = e
    return last


def hot_raise_e(raised, to_raise):
    """`raise e` inside a handler. `to_raise` may or may not be the handled exception."""
    try:
        raise raised
    except Exception:
        raise to_raise


for _ in range(3000):
    # An empty loop body and a non-empty one reach the exhaustion edge with
    # different stack depths, so exercise both.
    for count in (0, 3):
        assert caught(bare_reraise, count) == ("ValueError", "outer", None)
        assert caught(bare_reraise_nested, count) == ("IndexError", "inner", "KeyError")
        assert caught(reraise_by_name, count) == ("ValueError", "outer", None)
        assert caught(propagate_from_handler, count) == (
            "TypeError",
            "fresh",
            "ValueError",
        )

# Trace the raise+catch loop outside any generator: `__context__` is None.
for _ in range(3000):
    top_level = hot_raise_catch_loop(8)
    assert context_name(top_level) is None, context_name(top_level)

# Trace `raise e` while e is the handled exception (no self-context).
same = IndexError("same")
for _ in range(3000):
    try:
        hot_raise_e(same, same)
    except IndexError as e:
        assert context_name(e) is None, context_name(e)

# Enter the compiled `raise e` when e is not the handled exception.
try:
    hot_raise_e(IndexError("handled"), TypeError("other"))
    raise AssertionError("hot_raise_e did not raise")
except TypeError as e:
    assert context_name(e) == "IndexError", context_name(e)


# Pre-set `__context__` kept vs unset filled at one catch site
# (`error.py chain_exceptions` / `chain_context_would_write`).
def catch_preset_vs_unset(n):
    kept = 0
    filled = 0
    try:
        raise KeyError("active")
    except KeyError:
        for _ in range(n):
            preset = TypeError("preset")
            preset.__context__ = ValueError("kept")
            unset = TypeError("unset")
            try:
                raise preset
            except TypeError as e:
                if e.__context__ is not None:
                    kept += 1
            try:
                raise unset
            except TypeError as e:
                if type(e.__context__).__name__ == "KeyError":
                    filled += 1
    return kept, filled


# No active handler: a pre-set `__context__` is left as-is.
_preset = TypeError("preset")
_preset.__context__ = ValueError("kept")
try:
    raise _preset
except TypeError as e:
    assert type(e.__context__).__name__ == "ValueError", context_name(e)

assert catch_preset_vs_unset(3000) == (3000, 3000), catch_preset_vs_unset(3000)


# `raise e` of the active exception itself (`chain_exceptions` skips self).
def raise_e_of_handled(n):
    none_ctx = 0
    for _ in range(n):
        try:
            raise ValueError("outer")
        except ValueError as e:
            try:
                raise e
            except ValueError as inner:
                if inner.__context__ is None:
                    none_ctx += 1
    return none_ctx


assert raise_e_of_handled(3000) == 3000, raise_e_of_handled(3000)


# A context cycle is broken every iteration (`error.py _break_context_cycle`).
def cycle_broken_every_iter(n):
    broken = 0
    for _ in range(n):
        a = ValueError("a")
        b = TypeError("b")
        a.__context__ = b
        try:
            raise a
        except ValueError:
            try:
                raise b
            except TypeError as e:
                if e.__context__ is a and a.__context__ is None:
                    broken += 1
    return broken


assert cycle_broken_every_iter(3000) == 3000, cycle_broken_every_iter(3000)


# One raise site, an instance built in the loop, and a `__context__` that is
# pre-set in one half of the iterations: a trace recorded over the pre-set half
# must still chain the active exception in the other half.
def built_preset_varies(presets):
    chained = 0
    lost = 0
    for preset in presets:
        try:
            raise ValueError("active")
        except ValueError as active:
            built = KeyError("built")
            if preset is not None:
                built.__context__ = preset
            try:
                raise built
            except KeyError as e:
                if e.__context__ is None:
                    lost += 1
                elif preset is None and e.__context__ is active:
                    chained += 1
    return chained, lost


_marker = RuntimeError("marker")
for _presets in (
    [_marker] * 3000 + [None] * 3000,
    [None] * 3000 + [_marker] * 3000,
    [None, _marker] * 3000,
):
    assert built_preset_varies(_presets) == (3000, 0), built_preset_varies(_presets)


# One raise site of a built instance: raised again while it is itself the
# active exception, or replaced by a new exception that must chain it.
def built_raised_twice(replace_flags):
    kept = 0
    chained = 0
    for replace in replace_flags:
        built = KeyError("built")
        try:
            raise built
        except KeyError as active:
            try:
                if replace:
                    raise ValueError("new")
                raise built
            except ValueError as e:
                chained += e.__context__ is active
            except KeyError as e:
                kept += e.__context__ is None
    return kept, chained


for _flags in ([0] * 3000 + [1] * 3000, [1] * 3000 + [0] * 3000, [0, 1] * 3000):
    assert built_raised_twice(_flags) == (3000, 3000), built_raised_twice(_flags)


# The same with no active exception: whatever was assigned stays.
def built_context_alone(contexts):
    same = 0
    for context in contexts:
        built = KeyError("built")
        built.__context__ = context
        try:
            raise built
        except KeyError as e:
            same += e.__context__ is context
    return same


for _contexts in ([None] * 3000 + [_marker] * 3000, [_marker] * 3000 + [None] * 3000):
    assert built_context_alone(_contexts) == 6000, built_context_alone(_contexts)


# A cause that `raise x from cause` rejects: the TypeError chains the active
# exception, and the value that was never raised keeps no context.
def rejected_cause(n):
    count = 0
    for _ in range(n):
        built = ValueError("built")
        try:
            raise KeyError("active")
        except KeyError as active:
            try:
                raise built from 42
            except TypeError as e:
                count += (
                    e.__context__ is active
                    and built.__context__ is None
                    and built.__cause__ is None
                )
    return count


assert rejected_cause(3000) == 3000, rejected_cause(3000)


def swallow():
    try:
        raise ValueError("inner")
    except ValueError as e:
        return e


def gen_handled_context(n):
    """Yield swallowed exceptions while this generator's handler is live."""
    try:
        raise KeyError("outer")
    except KeyError:
        for _ in range(n):
            yield swallow()


# A raise caught while a generator's handler is live must chain that
# handled exception (`executioncontext.py sys_exc_info` /
# `_get_topmost_exception`).
for _ in range(3000):
    got = list(gen_handled_context(8))
    assert len(got) == 8
    for e in got:
        assert type(e.__context__).__name__ == "KeyError", context_name(e)


# The cases above need `threshold=1`. Defect 1 is `t143-ctx2`: a same-frame
# `//` catch under a live generator must chain `_get_topmost_exception`
# (`executioncontext.py sys_exc_info`). Default threshold, not a one-shot
# trace: `plain` / `g` / `outer` / `drive` match that script.
try:
    pypyjit.set_param("default")
except NameError:
    pass


def ctx2_f(i):
    try:
        1 // (i - i)
    except ZeroDivisionError as z:
        c = z.__context__
        return 0 if c is None else 1


def ctx2_plain(n):
    s = 0
    for i in range(n):
        if i % 4 == 0:
            try:
                raise KeyError(i)
            except KeyError:
                s += ctx2_f(i) * 10
        else:
            s += ctx2_f(i)
    return s


def ctx2_g(n):
    for i in range(n):
        if i % 3 == 0:
            try:
                raise KeyError(i)
            except KeyError:
                yield ctx2_f(i)
        else:
            yield ctx2_f(i)


def ctx2_outer(n):
    try:
        raise IndexError
    except IndexError:
        return sum(ctx2_g(n))


def ctx2_h(i):
    try:
        1 // (i - i)
    except ZeroDivisionError as z:
        return type(z.__context__).__name__


def ctx2_gen2(n):
    try:
        raise LookupError
    except LookupError:
        for i in range(n):
            yield ctx2_h(i)


def ctx2_drive(n):
    out = {}
    for i in range(n):
        if i % 2:
            v = ctx2_h(i)
        else:
            v = next(ctx2_gen2(1))
        out[v] = out.get(v, 0) + 1
    return sorted(out.items())


assert ctx2_plain(20000) == 50000, ctx2_plain(20000)
assert sum(ctx2_g(20000)) == 6667, sum(ctx2_g(20000))
assert ctx2_outer(20000) == 20000, ctx2_outer(20000)
assert ctx2_drive(20000) == [("LookupError", 10000), ("NoneType", 10000)], ctx2_drive(
    20000
)


# t143-ctx3: compiled `f` must chain a later active handler
# (`executioncontext.py sys_exc_info`) without baking the first-phase empty
# GETFIELD.
def ctx3_f(i):
    try:
        1 // (i - i)
    except ZeroDivisionError as z:
        c = z.__context__
        return 0 if c is None else 1


def ctx3_phase_empty_then_active(n):
    s = 0
    for i in range(n):
        s += ctx3_f(i)
    t = 0
    try:
        raise KeyError
    except KeyError:
        for i in range(n):
            t += ctx3_f(i)
    return s, t


def ctx3_phase_active_then_empty(n):
    t = 0
    try:
        raise KeyError
    except KeyError:
        for i in range(n):
            t += ctx3_f(i)
    s = 0
    for i in range(n):
        s += ctx3_f(i)
    return t, s


def ctx3_g(n):
    for i in range(n):
        yield ctx3_f(i)


def ctx3_phase_gen(n):
    a = sum(ctx3_g(n))
    try:
        raise KeyError
    except KeyError:
        b = sum(ctx3_g(n))
    return a, b


assert ctx3_phase_empty_then_active(20000) == (0, 20000), ctx3_phase_empty_then_active(
    20000
)
assert ctx3_phase_active_then_empty(20000) == (20000, 0), ctx3_phase_active_then_empty(
    20000
)
assert ctx3_phase_gen(20000) == (0, 20000), ctx3_phase_gen(20000)

print("OK")
