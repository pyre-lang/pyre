# CPython-suite gap: unittest's `TestLoader.getTestCaseNames` predicate only
# loses its receiver when a minor collection lands on the traced `Arguments`
# allocation, which a single suite file rarely arranges.
# parity-tests reason: pins the positional words `Arguments::new` copies out
# of the value stack across the GC allocation a trace makes for the
# `Arguments` struct; with the vacated nursery poisoned, a word that was not
# published reaches `str.startswith` as a dead receiver.
# parity-env: MAJIT_GC_NURSERY_POISON=1
"""A bound builtin method called from a hot `filter` predicate keeps its receiver."""

names = ["test_1", "test_2", "helper", "__a", "__b", "__c", "__d", "__e"] * 4
patterns = ["a.b.test_1"]


def should(attrname):
    if not attrname.startswith("test"):
        return False
    full_name = "a.b." + attrname
    return full_name in patterns


for i in range(800):
    got = list(filter(should, [n + "" for n in names]))
    assert got == ["test_1"] * 4, (i, got)

print("OK")
