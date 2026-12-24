# CPython-suite gap: `test_builtin` calls zip() on user iterables under the
# default trace limit, so no trace runs out inside `__iter__`.
# parity-tests reason: zip() calls `__iter__` from a helper that returns the list
# of iterators. A trace that grows past trace_limit inside `__iter__` must still
# make zip() return a zip object, and must run `__iter__` once per argument.
try:
    import pypyjit
except ImportError:
    pypyjit = None

SOURCE = """
class Pair:
    def __init__(self, seen):
        self.seen = seen
    def __iter__(self):
        self.seen.append(1)
        return iter((1, 2))
def caller(arg):
    r = zip(arg, arg)
    return type(r) is zip and list(r) == [(1, 1), (2, 2)]
"""

failures = []
for limit in range(8, 80):
    if pypyjit is not None:
        pypyjit.set_param("trace_limit=%d,threshold=1,function_threshold=1" % limit)
    namespace = {}
    exec(compile(SOURCE, "<zip %d>" % limit, "exec"), namespace)
    for i in range(3):
        seen = []
        good = namespace["caller"](namespace["Pair"](seen))
        if not good or len(seen) != 2:
            failures.append((limit, i, good, len(seen)))
if pypyjit is not None:
    pypyjit.set_param("default")
assert not failures, (len(failures), failures[:6])
print("OK")
