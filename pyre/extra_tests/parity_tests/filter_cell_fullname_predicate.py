# unittest.loader.getTestCaseNames captures `fullName` in a genexpr, so
# the nested predicate has a cell. A filter trace that intern()s
# JitCode.constants_r must keep that pool forwarded across a minor
# (`id_or_identityhash` / `_find_shadow`).
# parity-tests reason: MAKE_CELL/STORE_DEREF inside a hot filter predicate.

"""Hot filter whose predicate stores a formatted name into a cell keeps every match."""


class T:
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
expected = loader.get_names(T)
bad = 0
for i in range(400):
    got = loader.get_names(T)
    if got != expected:
        bad += 1
        if bad <= 3:
            print(i, got)

print("bad", bad)
if bad != 0:
    raise SystemExit(1)
print("OK")
