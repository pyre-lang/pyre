# CPython-suite gap: the trace has to end between two particular jitcode
# positions, which only a sweep of short trace limits arranges.
# parity-tests reason: pins the state a trace abort hands to the blackhole.
# A builtin call the trace inlined is complete once its result is written, so
# an abort in the next opcode must not run it again. A helper whose native
# result is wider than one register must run from its jitcode body. An object the
# trace allocated must hold every field already stored into it: the operator
# BINARY_OP decoded, for one. An exception the trace caught must still be there
# for the handler that reads it next. A raise whose traceback entry the trace
# cannot record must not run the calls before it again.
"""A trace abort hands over finished calls, stored fields and the caught exception."""

import re._parser as sre_parse

try:
    import pypyjit
except ImportError:
    pypyjit = None


SOURCE = """
def repeat(seq):
    table = [0] * len(seq)
    return table

def repeat_type_call(seq):
    return [0] * int(3)

def repeat_method_call(seq):
    return [0] * {"k": 3}.get("k")

def repeat_subscript(seq):
    return [0] * tuple(seq)[2]

def delete(d, key):
    del d[key]
    return len(d)

def store(d, key):
    d[key] = key
    return d[key], key in d

def build(cls, seq):
    obj = cls(seq)
    return obj + obj

def pull(seq):
    out = []
    for item in (x for x in seq):
        out.append(item)
    return out

def drain(n):
    return list(map(abs, range(n)))
"""

REPEATS = ("repeat", "repeat_type_call", "repeat_method_call", "repeat_subscript")

OPERATORS = {
    "+": 7, "-": 3, "*": 10, "//": 2, "%": 1, "/": 2.5, "**": 25,
    "<<": 20, ">>": 1, "&": 0, "|": 7, "^": 7,
}
OPERATOR_SOURCE = "".join(
    "def op%d(a, b):\n    return a %s b\n" % (i, op)
    for i, op in enumerate(OPERATORS)
)


def run(limit):
    if pypyjit is not None:
        pypyjit.set_param(
            "trace_limit=%d,threshold=1,function_threshold=1" % limit
        )
    ns = {}
    exec(SOURCE, ns)
    exec(OPERATOR_SOURCE, ns)
    for i, (op, expected) in enumerate(OPERATORS.items()):
        for _ in range(3):
            assert ns["op%d" % i](5, 2) == expected, (limit, op)
    for i in range(8):
        assert ns["drain"](i) == [0, 1, 2, 3, 4, 5, 6, 7][:i], (limit, i)
    for i in range(4):
        seq = [limit, i, 3]
        key = (limit, i)
        for name in REPEATS:
            assert ns[name](seq) == [0, 0, 0], (limit, i, name)
        d = {key: 1, "other": 2, 3: 4}
        assert ns["delete"](d, key) == 2, (limit, i)
        assert ns["store"](d, key) == (key, True), (limit, i)
        assert ns["build"](list, seq) == seq + seq, (limit, i)
        assert ns["pull"](seq) == seq, (limit, i)


def parse(pattern):
    # `_escape` reads eight digits off the tokenizer, catches the ValueError of
    # `chr`, and raises. Read again, the tokenizer has no digit left.
    source = sre_parse.Tokenizer(pattern)
    out = []
    while True:
        this = source.next
        if this is None:
            break
        source.get()
        if this[0] == "\\":
            out.append(sre_parse._escape(source, this, None))
        else:
            out.append(this)
    return out


def raise_after_calls():
    if pypyjit is not None:
        pypyjit.set_param("threshold=3,function_threshold=9,trace_eagerness=1")
    assert parse("abcdef") == list("abcdef")
    for i in range(12):
        try:
            parse(r"a\U00110000b")
        except sre_parse.error as e:
            assert (e.msg, e.pos) == ("bad escape \\U00110000", 1), (i, e.msg, e.pos)
        else:
            raise AssertionError(i)
    if pypyjit is not None:
        pypyjit.set_param("default")


raise_after_calls()
for limit in range(4, 260, 2):
    run(limit)
if pypyjit is not None:
    pypyjit.set_param("default")
print("OK")
