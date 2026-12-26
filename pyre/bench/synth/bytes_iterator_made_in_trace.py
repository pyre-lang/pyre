# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=by_next,drain
# `iter(<bytes>)` stores the element function in the iterator
# (`iterobject.py W_StringIterObject.__init__` `self.getitem_fn = getitem_fn`),
# and `descr_next` calls it through that field. Once the `iter()` call is
# compiled, the trace writes the field and interpreted or residual code reads
# it back, so both sides must agree on what the pointer is. The end of the
# sequence is the visible case: the element function raises `IndexError` and
# `descr_next` turns it into `StopIteration`.
N = 6000


def by_next(seq):
    it = iter(seq)
    out = []
    for _ in range(4):
        try:
            out.append(next(it))
        except StopIteration:
            out.append("stop")
        except Exception as e:
            out.append(type(e).__name__)
    return out


def drain(seq):
    it = iter(seq)
    n = 0
    while True:
        try:
            next(it)
        except StopIteration:
            return n
        n += 1


def check(name, func, arg, expected):
    bad = 0
    for _ in range(N):
        try:
            got = func(arg)
        except Exception as e:
            got = type(e).__name__
        if got != expected:
            bad += 1
    print(name, bad)
    assert bad == 0


ABC = [97, 98, 99, "stop"]
check("next bytes", by_next, b"abc", ABC)
check("next bytearray", by_next, bytearray(b"abc"), ABC)
check("drain bytes", drain, b"abc", 3)
check("drain bytearray", drain, bytearray(b"abc"), 3)
check("sum bytes", sum, b"abc", 294)
check("sum bytearray", sum, bytearray(b"abc"), 294)
check("list bytes", list, b"abc", ABC[:3])
print("PASS")
