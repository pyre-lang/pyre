# CPython-suite gap: `test_keywordonlyarg` binds keyword-only arguments under the
# default trace limit, so no trace runs out while keywords are matched.
# parity-tests reason: a trace that stops inside the caller of `_match_keywords`
# runs it as a call, and the mapping it fills is a fixed-size list. The compiled
# function has to store into the items of that list. Stores that start at its
# length header hand each keyword-only parameter the value of the next one.
try:
    import pypyjit
except ImportError:
    pypyjit = None
SOURCE = """
def callee(name, location=None, *, loader=None, places=None):
    return loader, places
def caller(a, b):
    return callee('n', 'p', loader=a, places=b)
"""
failures = []
for limit in range(20, 200, 3):
    if pypyjit is not None:
        pypyjit.set_param("trace_limit=%d,threshold=1,function_threshold=1" % limit)
    ns = {}
    exec(compile(SOURCE, "<keyword only %d>" % limit, "exec"), ns)
    for i in range(6):
        got = ns["caller"]("L", "P")
        if got != ("L", "P"):
            failures.append((limit, i, got))
if pypyjit is not None:
    pypyjit.set_param("default")
assert not failures, (len(failures), failures[:6])
print("OK")
