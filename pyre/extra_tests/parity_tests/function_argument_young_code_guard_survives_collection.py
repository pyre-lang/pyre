# CPython-suite gap: `test_funcattrs` and `test_call` call long-lived functions,
# so no collection moves the code object while a call is being traced.
# parity-tests reason: tracing a call of a function that arrives as an argument
# guards its `code` field against the code object seen while tracing. The
# recorder flushes a pending guard first, which can collect and move a young
# code object, so the expected value has to be rooted before the flush. Every
# round calls a new function with a new code object, in a small nursery whose
# reclaimed bytes are poisoned.
# parity-env: PYPY_GC_NURSERY=48k
# parity-env: MAJIT_GC_NURSERY_POISON=1

try:
    import pypyjit

    pypyjit.set_param("threshold=1,function_threshold=1")
except ImportError:
    pass


def callee(x, i):
    return x, i


def caller(f, g, h, k, x, i):
    return f(x, i), g(x, i), h(x, i), k(x, i)


FunctionType = type(caller)
keep = []


def fresh(function, line):
    result = FunctionType(function.__code__.replace(co_firstlineno=line), globals())
    keep.append(result)
    return result


for i in range(600):
    traced = fresh(caller, i + 1)
    called = [fresh(callee, 4 * i + j + 1) for j in range(4)]
    pad = [object() for _ in range(i * 7 % 41)]
    x = object()
    for _ in range(3):
        for got, index in traced(*called, x, i):
            assert got is x and index == i, i

print("OK")
