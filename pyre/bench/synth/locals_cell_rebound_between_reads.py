# pyre-check: trace-shape=rebound_between_reads:present=Jump
# Three `locals()` calls in ONE loop body, separated by two rebinds of the same
# cell.
#
# The expansion reads a cell slot as `getfield_gc_r(cell, Cell.contents)`, and the
# write between two of those reads is the `setfield_gc` STORE_DEREF records on the
# same field.  Each `locals()` must report the value the cell holds AT that point,
# so a read may be folded onto the store before it but never onto the read before
# that store.
#
# `total` is a sum of differences, so a read folded onto an earlier one drives it
# to zero rather than off by a constant.
N = 100000


def rebound_between_reads():
    c = 0

    def peek():
        return c

    total = 0
    for i in range(N):
        c = i
        a = locals()["c"]
        c = i + 3
        b = locals()["c"]
        c = i + 7
        e = locals()["c"]
        total += (b - a) + (e - b)
    return total, peek()


print(rebound_between_reads())
