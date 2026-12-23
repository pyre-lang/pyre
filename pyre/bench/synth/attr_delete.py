# pyre-check: max-pypy-ratio=165
N = 600000


class C:
    pass


class D:
    pass


def main():
    o = C()
    acc = 0
    i = 0
    while i < N:
        o.x = i
        acc = acc + o.x
        del o.x
        i = i + 1
    print(acc)


def readd_onto_moving_map():
    # `del y.a` re-adds b, then c. b lands on the terminator, so c's holder is
    # looked up from the map b left. The terminator's own c holder is an int
    # one of higher order, which `_find_branch_to_move_into` skips.
    y = D()
    y.a = 1
    y.b = 1
    y.c = "s"
    x = D()
    x.b = 1
    z = D()
    z.c = 1
    y.a = 2
    i = 0
    while i < N:
        y.a = i
        del y.a
        i = i + 1
    print(y.b, y.c, hasattr(y, "a"))


main()
readd_onto_moving_map()
