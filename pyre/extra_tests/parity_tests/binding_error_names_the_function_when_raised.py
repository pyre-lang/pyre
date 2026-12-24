# CPython-suite gap: the suite never renames a function while its arguments are
# being bound.
# parity-tests reason: the interpreter and compiled code bind keyword calls on
# different paths, and each formatted the name at its own time.
# pyre-check: pypy-diverges[AssertionError]: `PyCode.funcrun` reads the name before it binds
class Renaming(str):
    __hash__ = str.__hash__

    def __eq__(self, other):
        target.__qualname__ = "after"
        return False


def target(a, *, k):
    pass


target.__kwdefaults__ = {Renaming("k"): 1}


class C:
    method = target


bound = C().method
CALLS = {
    "positional": lambda: target(1),
    "keyword": lambda: target(a=1),
    "star": lambda: target(*(1,)),
    "star_keyword": lambda: target(**{"a": 1}),
    "bound": lambda: bound(),
}


def message(call):
    target.__qualname__ = "before"
    try:
        call()
    except TypeError as e:
        return str(e)


# Hot enough that the calls run compiled in the later rounds.
for name, call in CALLS.items():
    seen = {message(call) for _ in range(3000)}
    assert seen == {"after() missing 1 required keyword-only argument: 'k'"}, (name, seen)
print("OK")
