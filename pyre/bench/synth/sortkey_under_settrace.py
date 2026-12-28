# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=loop:_compute_keys_for_sorting,entry-bridge:tracer
# list.sort under sys.settrace. The tracer enters executioncontext::_trace,
# which must lower Option::as_mut of the niche OperationError slot as
# identity so the walk does not residualize an unbound as_mut.
N = 3
SIZE = 2000


def tracer(f, e, a):
    return tracer


def main():
    import sys

    sys.settrace(tracer)
    acc = 0
    i = 0
    while i < N:
        xs = list(range(SIZE, 0, -1))
        xs.sort(key=lambda x: x)
        expected = list(range(1, SIZE + 1))
        if xs != expected:
            raise AssertionError(xs[:8], xs[-8:])
        acc += xs[0] + xs[-1]
        i += 1
    sys.settrace(None)
    print("checksum", acc)
    print("PASS")


main()
