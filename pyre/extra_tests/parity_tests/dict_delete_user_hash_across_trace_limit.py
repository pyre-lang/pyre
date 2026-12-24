# CPython-suite gap: `test_dict` deletes keys with a user `__hash__` under the
# default trace limit, so no trace runs out between the `del` and the hash
# lookup it makes.
# parity-tests reason: when a trace grows too long inside the object-strategy
# delete helper, the blackhole finishes that helper and calls the hash lookup
# through its published address. That address has to return the boxed optional
# digest the helper reads next. The point where the limit falls depends on the
# length of the recorded trace, so several limits are tried, each on code that
# has not been compiled yet.

try:
    import pypyjit
except ImportError:
    pypyjit = None

SOURCE = """
class Key:
    def __init__(self, digest):
        self.digest = digest

    def __hash__(self):
        hashed.append(self.digest)
        return self.digest


def delete(d, key):
    a = 1
    b = 2
    del d[key]
    return a + b


for _ in range(200):
    keys = [Key(j) for j in range(4)]
    d = {key: 1 for key in keys}
    del hashed[:]
    for key in keys:
        assert delete(d, key) == 3
    assert not d
    assert hashed == [0, 1, 2, 3], hashed
"""

for limit in range(10, 101, 10):
    if pypyjit is not None:
        pypyjit.set_param(
            "trace_limit=%d,threshold=1,function_threshold=1" % limit
        )
    exec(compile(SOURCE, "<limit %d>" % limit, "exec"), {"hashed": []})

print("OK")
