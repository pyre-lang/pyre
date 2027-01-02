# pyre-check: requires-modules=math
# A core cranelift build has no `pyre-module`, so it has no `math`.
# Skip that build by the missing module. A build that links `math` still runs.
# pyre-check: jitstats-band=guard_failures=12
# pyre-check: trace-shape=run:present=FloatAbs,present=0.425,present=FloatAdd
# CI run 53062147630 measured 715 guard failures on both macOS backends,
# 735 on Linux Dynasm, 734 on Wasm and 753 on Windows Dynasm. Preserve
# the existing 12-count band within each build instead of widening it.
# The loop over `cdf(invcdf(p))` reads each lambda's closure cell, a heap
# short box whose receiver is another short box.  The loop's own close adds
# that box to the LABEL through `ExtendedShortPreambleBuilder`; a bridge back
# onto the loop must carry it too, or its JUMP is one arg short of the LABEL.
# The sample crosses the central and tail branches of normal_dist_inv_cdf_impl.
# BuiltinCode.funcrun_obj exposes that arithmetic to the tracer. Restricting p
# to the central interval removes the extra bridge and entry loop.
from statistics import NormalDist


def make_pair():
    nd = NormalDist(0.0, 1.0)
    cdf = lambda t: nd.cdf(t)
    invcdf = lambda t: nd.inv_cdf(t)
    return cdf, invcdf


def check(first, second, places):
    if first == second:
        return 0
    if round(abs(first - second), places) == 0:
        return 0
    return 1


def run(cdf, invcdf):
    parr = [i / 1000 + 5 / 10000 for i in range(1000)]
    bad = 0
    for _ in range(2):
        for p in parr:
            bad += check(cdf(invcdf(p)), p, 11)
    return bad


cdf, invcdf = make_pair()
print("bad =", run(cdf, invcdf))
