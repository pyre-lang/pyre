# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=entry-bridge:check_format_1,entry-bridge:subtest,loop:<module>
# A generator-based context manager with two yields, entered in a hot loop,
# recursive-calls the generatorentry portal from a sub-walk and must push the
# portal frame.

from contextlib import contextmanager

N = 2000


@contextmanager
def subtest(outcome=None):
    if outcome is None:
        yield
        return
    yield


def check_format_1(x):
    for mapper in bin, hex:
        got = mapper(x)
        with subtest():
            if int(got, 0) != x:
                raise AssertionError((got, x))
    return x


acc = 0
for i in range(N):
    acc += check_format_1(i)
print("PASS", acc)
