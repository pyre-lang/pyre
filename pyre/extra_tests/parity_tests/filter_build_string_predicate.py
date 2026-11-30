# CPython-suite gap: unittest.loader.getTestCaseNames and argparse's
# ParserTesterMetaclass load through list(filter(should, dir(cls))) where
# the predicate formats a dotted name. A compiled skip loop that deopts
# into that true-path must yield the first matching name.
# parity-tests reason: BUILD_STRING inside a hot filter predicate.

"""Hot filter whose predicate concatenates str fragments keeps every match."""


class T:
    def test_1(self):
        pass

    def test_2(self):
        pass

    def helper(self):
        pass


def should(name):
    if not name.startswith("test"):
        return False
    attr = getattr(T, name, None)
    if attr is None or not callable(attr):
        return False
    formatted = "%s.%s.%s" % ("test", T.__name__, name)
    return formatted.startswith("test.")


expected = [n for n in dir(T) if should(n)]
bad = 0
for i in range(400):
    got = list(filter(should, dir(T)))
    if got != expected:
        bad += 1
        if bad <= 3:
            print(i, got)

print("bad", bad)
if bad != 0:
    raise SystemExit(1)
print("OK")
