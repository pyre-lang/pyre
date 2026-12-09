# CPython-suite gap: `test_unittest` only warms `TestLoader.getTestCaseNames`
# after hundreds of classes across the suite; running a single test file cold
# never compiles the `filter` portal (`filter_jitdriver_portal`) or exercises
# blackhole resume through `MAKE_CELL`, reversed-range `BUILD_STRING`, `pop_n`
# `Vec::reverse`, and `LOAD_COMMON_CONSTANT(any)` inside a single predicate.
#
# parity-tests reason: pins the warm JIT + blackhole resume path for closure
# cells (`w_cell_new` `NewWithVtable`), reversed-range `BUILD_STRING`, `pop_n`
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

print("OK")
