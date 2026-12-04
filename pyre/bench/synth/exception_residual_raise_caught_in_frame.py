# pyre-check: max-pypy-ratio=11
# ubuntu dynasm 3.9x, cranelift 9.3x; floor 2.75x.
# A frame that catches an exception a residual call raised contributes its own
# traceback node, including once its `except` is reached from inside its own
# compiled trace.
#
# walk()'s SubRaise arm scans the raising frame for a `catch_exception/L` and
# jumps straight into the handler, so the handler ends up inside the trace and
# the frame never surfaces an error the interpreter could record a node from.
# Unless the trace carries the record itself, the chain comes out one frame
# short once the loop is compiled while the pre-compile iterations stay correct.
#
# The raise sites are builtin containers, so each one is a residual call rather
# than an inlined callee.
# Stay below a major-collection boundary: at 145455 iterations the same
# Cranelift trace recorded 600 guards locally, 610 on macOS CI and 612 on
# Linux CI. Changing only PYPY_GC_MIN from 1 GiB to 512 MiB reproduces a
# guard-count change locally; at 50000 both native backends retain the
# existing 4 loops / 2 bridges / 600 guards at 512 MiB, 1 GiB and 8 GiB.
# The hot exception handlers and traceback walks still run 50000 times.
N = 50000

try:
    import pypyjit
except ImportError:
    pypyjit = None

if pypyjit is not None:
    # JitCounter.__init__ decays warmup counters after 32 minor collections;
    # its shared timetable also makes bridge warmup depend on heap layout.
    # This fixture checks traceback frames, so use JitCounter.set_decay(0)
    # and WarmEnterState.set_param_trace_eagerness(1): the first failure at
    # each exception site compiles its bridge. Across nursery sizes and all
    # three backends this gives four loops, three bridges and three failures.
    pypyjit.set_param("decay=0,trace_eagerness=1")


def names(traceback):
    out = []
    while traceback is not None:
        out.append(traceback.tb_frame.f_code.co_name)
        traceback = traceback.tb_next
    return tuple(out)


def missing_key(d, i):
    try:
        return d[i]
    except KeyError as e:
        return names(e.__traceback__)


def bad_index(seq, i):
    try:
        return seq[i]
    except IndexError as e:
        return names(e.__traceback__)


def bad_convert(s):
    try:
        return int(s)
    except ValueError as e:
        return names(e.__traceback__)


# names() is entered with tracebacks of two frames, so its trace's
# `guard_value` on the frame's code object fails on every call for the other
# one until a bridge is attached. That failure counter is keyed on the failing
# value, the code object's address. A code object still in the nursery moves at
# the next minor collection and restarts the count under a new key, so
# guard_failures followed the collection schedule: 600 at a 4096K nursery, 650
# at 4600K, 746 at 4700K, 874 at 4800K. Allocating past the nursery here ages
# every code object before the loop runs; the count is then 600 from 1M to 12M.
# Each tuple is dropped as soon as it is built, so nothing is copied out of the
# nursery, and a tuple repeat fills its items without a per-item call: building
# 4000 lists of 500 items instead cost 0.1s on the ubuntu runner.
all(map((None,).__mul__, [500] * 4000))
d = {}
seq = []
key_shapes = set()
index_shapes = set()
convert_shapes = set()
for i in range(N):
    key_shapes.add(missing_key(d, i))
    index_shapes.add(bad_index(seq, i))
    convert_shapes.add(bad_convert("x"))
print("key    ", sorted(key_shapes))
print("index  ", sorted(index_shapes))
print("convert", sorted(convert_shapes))
