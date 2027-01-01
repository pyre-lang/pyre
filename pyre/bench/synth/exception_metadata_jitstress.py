# pyre-check: max-pypy-ratio=10
# pyre-check: jitstats-band=guard_failures=8
# At check.py's 4MiB nursery pin cranelift reads 2225 and dynasm 2222 (each
# stable); other nursery sizes read 2216-2219 on both. The spread is where a
# 32-minor `decay_all_counters` generation (`counter.py`
# `invoke_after_minor_collection`) lands inside the 200-tick window of the
# `returns_through_finally` `i % 3` guard, which moves with the cranelift
# compile path's nursery allocation. `PYRE_JIT=decay=0` gives 2216 on both.
# Locals for except-as stop the module-dict `version?` revoke storm
# (`celldict.py notify_version_watchers`), so pypy compiles these
# sections. `run()`'s `for` deletes the `except E as e` name and then
# reads it. That `LOAD_FAST_CHECK` null arm raises `UnboundLocalError`
# (`pyopcode.py` `LOAD_FAST` / `_load_fast_failed`) and the tracer
# follows the `raise` into the `except NameError` handler. Output
# matches pypy, including `name_cleared`. macOS arm64 dynasm reads 2.8–2.9x.
# JIT-stress twin of exception_metadata_hot: `pypyjit.set_param` lowers the
# trace/function thresholds to 1 so recording fires on the earliest iterations
# of every section rather than only after the ~1600-iteration warmup. That
# forces the recording pass onto each traceback/context/exc_info shape on every
# run and every backend — the param hook reaches the wasm guest, which sees no
# environment — turning the historically platform-dependent recording-path
# coverage of these shapes into a deterministic check. The output is identical
# to exception_metadata_hot; only the thresholds and iteration count differ.
#
# CPython (the oracle) has no `pypyjit`; PyPy and pyre do. Guarding the import
# keeps the output identical across all three while the thresholds only bind
# where a JIT exists.
import sys

try:
    import pypyjit

    pypyjit.set_param("threshold=1,function_threshold=1")
except ImportError:
    pass

N = 600000


def out(key, value):
    print(f"{key} = {value}")


def thrower(i):
    raise KeyError(i)


def returns_through_finally(i):
    try:
        if i % 3 == 0:
            raise ValueError(i)
        return "ok"
    except ValueError:
        return "caught"
    finally:
        pass


def run():
    # Same-frame raise/except: the handler sees a traceback, anchored at this
    # frame and at one line. Bindings stay local: a module-level `except E as e`
    # is STORE_NAME + DELETE_NAME every iteration and revokes function-entry
    # traces that folded a LOAD_GLOBAL from this module
    # (`celldict.py notify_version_watchers`).
    same_frame_tb = 0
    tb_linenos = set()
    tb_frame_is_self = 0
    for i in range(N):
        try:
            raise ValueError(i)
        except ValueError as e:
            traceback = e.__traceback__
            same_frame_tb += traceback is not None
            tb_linenos.add(traceback.tb_lineno)
            tb_frame_is_self += traceback.tb_frame is sys._getframe()
    out("same_frame_tb", same_frame_tb)
    out("same_frame_tb_lineno_count", len(tb_linenos))
    out("same_frame_tb_frame_is_self", tb_frame_is_self)

    # Cross-frame raise: the traceback spans the helper frame and this one.
    cross_frame_depths = set()
    for i in range(N):
        try:
            thrower(i)
        except KeyError as e:
            depth = 0
            traceback = e.__traceback__
            while traceback is not None:
                depth += 1
                traceback = traceback.tb_next
            cross_frame_depths.add(depth)
    out("cross_frame_tb_depths", sorted(cross_frame_depths))

    # Raising inside a handler chains exactly one __context__ link — an implicit
    # chain that keeps growing would show up here as a larger set.
    context_lengths = set()
    for i in range(N):
        try:
            try:
                raise ValueError(i)
            except ValueError:
                raise TypeError(i)
        except TypeError as e:
            length = 0
            context = e.__context__
            seen = set()
            while context is not None and id(context) not in seen:
                seen.add(id(context))
                length += 1
                context = context.__context__
            context_lengths.add(length)
    out("context_chain_lengths", sorted(context_lengths))

    # `raise ... from ...` sets __cause__ and suppresses the context.
    cause_ok = 0
    for i in range(N):
        try:
            try:
                raise ValueError(i)
            except ValueError as cause:
                raise TypeError(i) from cause
        except TypeError as e:
            cause_ok += isinstance(e.__cause__, ValueError) and e.__suppress_context__
    out("cause_ok", cause_ok)

    # sys.exc_info reports the handled exception inside the handler and nothing
    # once it has been left.
    exc_info_inside = 0
    exc_info_after_none = 0
    for i in range(N):
        try:
            raise ValueError(i)
        except ValueError:
            info = sys.exc_info()
            exc_info_inside += info[0] is ValueError and info[1].args == (i,) and info[2] is not None
        exc_info_after_none += sys.exc_info() == (None, None, None)
    out("exc_info_inside", exc_info_inside)
    out("exc_info_after_none", exc_info_after_none)

    # The handler binds the raised object itself and unbinds the name on exit.
    raised_identity = 0
    name_cleared = 0
    for i in range(N):
        raised = ValueError(i)
        try:
            raise raised
        except ValueError as e:
            raised_identity += e is raised
        try:
            e
        except NameError:
            name_cleared += 1
    out("raised_identity", raised_identity)
    out("name_cleared", name_cleared)

    # A bare re-raise keeps the original traceback rather than restarting it.
    reraise_depths = set()
    for i in range(N):
        try:
            try:
                thrower(i)
            except KeyError:
                raise
        except KeyError as e:
            depth = 0
            traceback = e.__traceback__
            while traceback is not None:
                depth += 1
                traceback = traceback.tb_next
            reraise_depths.add(depth)
    out("reraise_tb_depths", sorted(reraise_depths))

    # return-from-except under a finally.
    finally_counts = {}
    for i in range(N):
        result = returns_through_finally(i)
        finally_counts[result] = finally_counts.get(result, 0) + 1
    out("finally_counts", sorted(finally_counts.items()))


run()
