# CPython-suite gap: the operator tests check that `a + b` raises `TypeError`,
# but never read the message after the raising function has been compiled.
#
# parity-tests reason: the message starts with a literal and continues with the
# operator's symbol. The code generator for the JIT moved a constant left
# operand to the right for every `add`, the string one included, so a compiled
# loop raised "+unsupported operand type(s) for : 'A' and 'B'".
import operator


class A:
    pass


class B:
    pass


OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "@": operator.matmul,
    "//": operator.floordiv,
    "<<": operator.lshift,
    "+=": operator.iadd,
}


def add(a, b):
    return a + b


def messages(function, n):
    a, b = A(), B()
    seen = set()
    for _ in range(n):
        try:
            function(a, b)
        except TypeError as e:
            seen.add(str(e))
    return seen


for symbol, function in [("+", add), *OPERATORS.items()]:
    want = "unsupported operand type(s) for %s: 'A' and 'B'" % symbol
    got = messages(function, 1500)
    assert got == {want}, (symbol, got)
print("OK")
