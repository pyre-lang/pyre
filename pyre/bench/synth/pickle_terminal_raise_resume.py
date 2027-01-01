# pyre-check: trace-shape=<module>:present=GetarrayitemGcR,entry-bridge:load_global:max=GuardNonnull:4
# `load_global` inlines `readline` twice and `find_class` once.  Each `readline`
# leaves two GuardNonnull, on the list item it reads and on the line it returns;
# `find_class` leaves none.
# Function.call_args now enters every application-level callee through the
# recursive portal, matching PyPy's PyCode.funcrun -> PyFrame.run chain.  The
# oracle reaches 446 loops / 4 bridges in this pure-Python pickle workload;
# pyre reaches 66 / 0, so suppressing those entry traces to recover
# the old timing would move away from the oracle.  wasm materializes the traces
# as separate modules, while this fixture also retains 450 host residual calls.
# pyre-check: jitstats-band=fbw_blackhole_adopted_single_frame=1,fbw_blackhole_adopted_multi_frame=1
# The blackhole adoptions split between single- and multi-frame by host;
# darwin dynasm reads 5/1 (single/multi). loops
# and bridges stay exact.
# The attribute fold, 690 firings across the corpus and undeclared. Pure-Python
# pickle drives it 122 times here, more than any other fixture.  It also reaches
# `builtin_getattr`, which a corpus census found no other fixture firing: once
# here, out of 77 consultations.
# Pure-Python pickle terminates its unpickler loop by raising the private
# `_Stop` exception from `load_stop`.  The JIT's after-residual guard snapshot
# must resume from the emitted post-call `-live-` anchor even though the
# semantic Python fallthrough is past the end of `load_stop`; replaying from
# the call pops the result a second time.
# The list getitem path records the list-strategy guard
# (`W_ListObject.descr_getitem` -> strategy `getitem`); its failures on
# other-strategy lists are part of guard_failures.
#
# Import pickle (and the codecs its protocol 0/1 `save_bytes` loads) before
# dropping the thresholds, so no import runs at `function_threshold=1`.
# Protocol 0/1 `save_bytes` loads `encodings.latin_1` and
# `encodings.raw_unicode_escape`. A post-drop import would compile
# importlib functions that depend on the first `sys.meta_path` finder
# (`_pypy_abi3_tags.install` / `_Abi3TagsFinder`) and on whether the
# nursery kept `_blocking_on`'s weakly held `_List` alive
# (`_WeakValueDictionary.KeyedRef`); pypy3 shows the same nursery
# dependence. The subject loops below still compile pickle's own
# `save`/`load_*` entries at threshold 1.
import pickle
import encodings.latin_1
import encodings.raw_unicode_escape

# Finish the import nursery before lowering the thresholds. On wasm even
# the length of PYTHONPYCACHEPREFIX shifts a minor collection across the
# measured guards (1104 or 1105 failures with the same 66 loops). A full
# collection changes which loops compile. The core build has no gc module.
try:
    import gc
except ImportError:
    pass
else:
    gc.collect(0)

try:
    import pypyjit

    # Several `save`/`load` traces run past the limit, and the bytecode the cut
    # lands on decides which method gets its own entry trace. A wasm trace is a
    # few ops longer than the 64-bit one, so the limit must sit away from such
    # a step. With forwarded Results split after cleanup, 5985 cuts past
    # the memoize and save_global entries. Samples from 5780 through 5900
    # on dynasm retain both entries and the original guard count.
    pypyjit.set_param("threshold=1,function_threshold=1,trace_limit=5840")
except ImportError:
    pass


checksum = 0
for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
    # Keep every protocol and terminal `_Stop` path hot without turning this
    # resume regression into a separate polymorphic-trace stress test.
    for value in range(8):
        original = bytes([value & 0xFF]) * (1 + value // 256)
        payload = pickle._dumps(original, protocol)
        restored = pickle._loads(payload)
        if restored != original:
            raise AssertionError((protocol, value, restored, original))
        checksum += len(restored) + restored[0]

print("checksum =", checksum)
