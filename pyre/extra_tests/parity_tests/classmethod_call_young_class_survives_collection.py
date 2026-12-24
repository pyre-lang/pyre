# CPython-suite gap: `test_descr` calls classmethods through long-lived classes,
# so no collection moves the classmethod while a method load is being traced.
# parity-tests reason: tracing `C.cm(x)` reads the function out of the
# classmethod and records guards on it. Recording can collect, and a young
# class, classmethod and function then move; the walker has to reread each one
# from its root before it uses the address again. Every round builds a new
# class and traces it with a new code object, in a small nursery whose
# reclaimed bytes are poisoned.
# parity-env: PYPY_GC_NURSERY=48k
# parity-env: MAJIT_GC_NURSERY_POISON=1

try:
    import pypyjit

    pypyjit.set_param("threshold=1,function_threshold=1")
except ImportError:
    pass


def call(C):
    return C.cm(3)


FunctionType = type(call)
keep = []
for i in range(1200):
    traced = FunctionType(call.__code__.replace(co_firstlineno=i + 1), globals())
    keep.append(traced)
    pad = [object() for _ in range(i * 7 % 61)]

    def cm(cls, x, i=i):
        return cls, x + i

    C = type("C", (), {"cm": classmethod(cm)})
    for _ in range(3):
        cls, value = traced(C)
        assert cls is C and value == 3 + i, (i, cls, value)

print("OK")
