# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=loop_except_star,loop_tstring,loop_pep695,loop_setup_annotations
# Exercises the F4 lowered opcodes inside hot JIT-compiled loops:
# CHECK_EG_MATCH + CALL_INTRINSIC_2(PrepReraiseStar), BUILD_INTERPOLATION +
# BUILD_TEMPLATE (PEP 750), CALL_INTRINSIC_1/2 + LOAD_FROM_DICT_OR_DEREF
# (PEP 695), and SETUP_ANNOTATIONS (PEP 563).
from __future__ import annotations

N = 2000


def loop_except_star():
    caught = 0
    for i in range(N):
        try:
            if i & 1:
                raise ExceptionGroup("g", [ValueError(i), TypeError(i)])
            else:
                raise ValueError(i)
        except* ValueError as eg:
            caught += len(eg.exceptions)
        except* TypeError as eg:
            caught += len(eg.exceptions)
    return caught


def loop_tstring():
    acc = 0
    for i in range(N):
        t = t"a={i} b={i!r:>3}"
        acc += len(t.strings) + len(t.interpolations)
        if i == 7:
            assert t.strings == ("a=", " b=", "")
            assert t.interpolations[0].value == 7
            assert t.interpolations[0].expression == "i"
            assert t.interpolations[0].conversion is None
            assert t.interpolations[0].format_spec == ""
            assert t.interpolations[1].value == 7
            assert t.interpolations[1].conversion == "r"
            assert t.interpolations[1].format_spec == ">3"
    return acc


def loop_pep695(outer):
    acc = 0
    for i in range(N):
        type Alias = list[int]

        def ident[T: int](x: T) -> T:
            return x

        class Box[U]:
            val: U = outer

        acc += ident(1) + len(ident.__type_params__) + len(Box.__type_params__)
        if i == 0:
            assert Alias.__name__ == "Alias"
            assert Box.val == outer
    return acc


def loop_setup_annotations():
    acc = 0
    for i in range(N):
        class Holder:
            x: int = i

        acc += Holder.x
    return acc


def main():
    c = loop_except_star()
    assert c == N + (N // 2), c

    t = loop_tstring()
    assert t == N * 5, t

    p = loop_pep695(42)
    assert p == N * 3, p

    a = loop_setup_annotations()
    assert a == N * (N - 1) // 2, a

    print("PASS")


main()
