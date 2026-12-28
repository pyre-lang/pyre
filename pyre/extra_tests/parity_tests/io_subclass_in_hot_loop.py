# CPython-suite gap: test_argparse reaches these paths only through its many parser cases; this is the loops alone.
# parity-tests reason: instances of a builtin io type's subclass made in a traced loop must keep their type, and the assignment of the new object must not be lost when the trace stops inside `__init__`.

from io import BytesIO, StringIO, TextIOWrapper


class Plain(BytesIO):
    pass


class Bytes(BytesIO):
    def __init__(self, initial):
        super().__init__(initial.encode('utf-8'))


class Text(StringIO):
    def __init__(self, initial):
        super().__init__(initial)


class Buffer(TextIOWrapper):
    def __init__(self, initial, newline='\n'):
        super().__init__(BytesIO(initial.encode('utf-8')),
                         encoding='utf-8', newline=newline)


def build(cls, args, n):
    kept = []
    for i in range(n):
        b = cls(*args)
        if i % 100 == 0:
            kept.append(b)
    return kept, b


def build_direct(n):
    total = 0
    for _ in range(n):
        b = Buffer('ab')
        b.write('x')
        total += len(b.encoding)
        c = Bytes('ab')
        total += len(c.getvalue())
        d = Plain()
        total += len(d.getvalue())
    return total


for _ in range(3):
    for cls, args in ((Plain, ()), (Bytes, ('ab',)), (Text, ('ab',)), (Buffer, ('ab',))):
        kept, last = build(cls, args, 3000)
        assert all(type(k) is cls for k in kept) and type(last) is cls
        assert len({id(k) for k in kept + [last]}) == len(kept) + 1
    assert build_direct(3000) == 21000
print("OK")
