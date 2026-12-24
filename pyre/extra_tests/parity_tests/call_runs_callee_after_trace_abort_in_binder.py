# CPython-suite gap: `test_call` and `test_extcall` bind keyword-only defaults and
# `**kw` under the default trace limit, so no trace runs out while the arguments
# are bound.
# parity-tests reason: a trace that grows past trace_limit while the walker binds
# a call's arguments must resume at the call. Resuming after it gives the caller
# the binder helper's return value and never runs the callee. Where the limit
# falls depends on the length of the recorded trace, so several limits are tried.
try:
    import pypyjit
except ImportError:
    pypyjit = None

SHAPES = {
    "keyword-only default":
        ("def callee(seen, *, o='DEFAULT'):\n    seen.append(1)\n    return 7\n",
         "callee(seen)"),
    "keyword collected by **kw":
        ("def callee(seen, **kw):\n    seen.append(1)\n    return 7\n",
         "callee(seen, z=1)"),
}

failures = []
for name, (definition, call) in SHAPES.items():
    source = definition + (
        "def caller(seen):\n    r = %s\n    return type(r) is int and r == 7\n" % call)
    for limit in range(8, 64):
        if pypyjit is not None:
            pypyjit.set_param("trace_limit=%d,threshold=1,function_threshold=1" % limit)
        namespace = {}
        exec(compile(source, "<%s %d>" % (name, limit), "exec"), namespace)
        for i in range(3):
            seen = []
            good = namespace["caller"](seen)
            if not good or len(seen) != 1:
                failures.append((name, limit, i, len(seen)))
if pypyjit is not None:
    pypyjit.set_param("default")
assert not failures, (len(failures), failures[:6])
print("OK")
