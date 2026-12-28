# CPython-suite gap: `test_descr` raises these TypeErrors under the default trace
# limit, so no trace runs out while a message is being built.
# parity-tests reason: when a trace grows past trace_limit inside the builder of a
# TypeError message, the blackhole finishes the message. The class names it gets
# from the helpers it calls must be strings; reading anything else there raises
# MemoryError or prints garbage. Where the limit falls depends on the length of
# the recorded trace, so several limits are tried.
try:
    import pypyjit
except ImportError:
    pypyjit = None

SOURCE = """
class Left:
    pass


def run(count):
    left = Left()
    messages = set()
    for i in range(count):
        try:
            %s
        except TypeError as e:
            messages.add(str(e))
    return messages
"""

EXPRESSIONS = ["left + 1", "left < 1", "iter(left)", "len(left)", "left[0]"]

failures = []
for expression in EXPRESSIONS:
    source = SOURCE % expression
    expected = None
    for limit in [None, *range(20, 160, 2)]:
        if pypyjit is not None and limit is not None:
            pypyjit.set_param("trace_limit=%d,threshold=2" % limit)
        namespace = {}
        exec(compile(source, "<%s %s>" % (expression, limit), "exec"), namespace)
        try:
            messages = namespace["run"](1 if limit is None else 12)
        except MemoryError:
            messages = "MemoryError"
        if limit is None:
            expected = messages
            assert len(expected) == 1, expected
        elif messages != expected:
            failures.append((expression, limit, messages))
if pypyjit is not None:
    pypyjit.set_param("default")
assert not failures, (len(failures), failures[:6])
print("OK")
