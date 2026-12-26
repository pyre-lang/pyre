# `exec` and `eval` without namespaces read the caller's fast locals. In
# compiled code those live in registers, so the frame has to be forced first;
# otherwise the names resolve to the values the frame last wrote out.
N = 4000
READ_I = compile("i", "<read>", "eval")
APPEND_I = compile("out.append(i)", "<append>", "exec")


def eval_for(n):
    bad = 0
    for i in range(n):
        if eval(READ_I) != i:
            bad += 1
    return bad


def eval_while(n):
    bad = 0
    i = 0
    while i < n:
        if eval(READ_I) != i:
            bad += 1
        i += 1
    return bad


def eval_listcomp(n):
    seen = [eval(READ_I) for i in range(n)]
    return sum(k != v for k, v in enumerate(seen))


def eval_generator(n):
    def values():
        for i in range(n):
            yield eval(READ_I)

    return sum(k != v for k, v in enumerate(values()))


def exec_for(n):
    out = []
    for i in range(n):
        exec(APPEND_I)
    return sum(k != v for k, v in enumerate(out)) + (len(out) != n)


for run in (eval_for, eval_while, eval_listcomp, eval_generator, exec_for):
    print(run.__name__, run(N), run(N))
