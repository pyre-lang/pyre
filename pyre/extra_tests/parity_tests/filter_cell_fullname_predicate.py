# CPython-suite gap: `test_unittest` only warms `TestLoader.getTestCaseNames`
# after hundreds of classes across the suite; running a single test file cold
# never compiles the `filter` portal (`filter_jitdriver_portal`) or exercises
# blackhole resume through `MAKE_CELL`, reversed-range `BUILD_STRING`, `popvalues`
# `Vec::reverse`, and `LOAD_COMMON_CONSTANT(any)` inside a single predicate.
#
# parity-tests reason: pins the warm JIT + blackhole resume path for closure
# cells (`w_cell_new` `NewWithVtable`), reversed-range `BUILD_STRING`, `popvalues`
# reborrowed `Vec::reverse`, and `LOAD_COMMON_CONSTANT(any)` in a fast
# standalone regression test.
"""Regression test for unittest.TestLoader.getTestCaseNames pattern:
list(filter(should, dir(cls))) with closure cell (MAKE_CELL / w_cell_new),
reversed-range BUILD_STRING, and LOAD_COMMON_CONSTANT(any) generator expression.
"""


class SampleCase:
    def test_1(self):
        pass

    def test_2(self):
        pass

    def helper(self):
        pass


class Loader:
    testMethodPrefix = "test"
    testNamePatterns = None

    def get_names(self, cls):
        def should(attrname):
            if not attrname.startswith(self.testMethodPrefix):
                return False
            testFunc = getattr(cls, attrname)
            if not callable(testFunc):
                return False
            fullName = "%s.%s.%s" % (cls.__module__, cls.__qualname__, attrname)
            return self.testNamePatterns is None or any(
                fullName == pattern for pattern in self.testNamePatterns
            )

        return list(filter(should, dir(cls)))


loader = Loader()
expected = loader.get_names(SampleCase)
assert expected == ["test_1", "test_2"], expected
for i in range(400):
    got = loader.get_names(SampleCase)
    assert got == expected, (i, got)

loader.testNamePatterns = ["%s.SampleCase.test_1" % SampleCase.__module__]
for i in range(400):
    got = loader.get_names(SampleCase)
    assert got == ["test_1"], (i, got)

# LOAD_COMMON_CONSTANT all/any must be the original builtins.all / builtins.any
# objects (`interp2app.get_function`). Rebinding builtins.all while the
# function globals still name the original must keep the inlined genexpr
# path (IS_OP holds); the wrapper must not run.
import builtins
import sys

real_all = builtins.all
real_any = builtins.any


def f_all(xs):
    return all(x > 0 for x in xs)


def f_any(xs):
    return any(x < 0 for x in xs)


f_all.__globals__["all"] = real_all
f_any.__globals__["any"] = real_any
all_wraps = []
any_wraps = []


def wrap_all(iterable):
    all_wraps.append(1)
    return real_all(iterable)


def wrap_any(iterable):
    any_wraps.append(1)
    return real_any(iterable)


builtins.all = wrap_all
builtins.any = wrap_any
ccalls = []


def prof(frame, event, arg):
    if event == "c_call":
        name = getattr(arg, "__name__", None)
        if name in ("all", "any"):
            ccalls.append(name)
    return prof


sys.setprofile(prof)
try:
    assert f_all([1, 2, 3]) is True
    assert f_any([1, 2, -1]) is True
    for _ in range(5000):
        assert f_all([1, 2, 3]) is True
finally:
    sys.setprofile(None)
builtins.all = real_all
builtins.any = real_any
del f_all.__globals__["all"]
del f_any.__globals__["any"]
assert all_wraps == [], all_wraps
assert any_wraps == [], any_wraps
assert ccalls == [], ccalls

print("OK")
