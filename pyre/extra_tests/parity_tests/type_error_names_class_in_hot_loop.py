# pyre-check: pypy-diverges[AssertionError]: `DescrOperation.iter` raises the fixed text "iter() returned non-iterator"; pins 3.15's message, which names the class.
# CPython-suite gap: `test_iter` and `test_descr` raise these TypeErrors a few
# times each, so no compiled loop builds their message.
# parity-tests reason: a TypeError raised in a compiled loop names the class of
# its operand by the qualified name the class has at that time.

COUNT = 3000
RENAME = 2000


class Outer:
    class NoNext:
        pass

    class BadIter:
        def __iter__(self):
            return NO_NEXT


NO_NEXT = Outer.NoNext()


def run_iter():
    messages = {}
    bad = Outer.BadIter()
    for i in range(COUNT):
        if i == RENAME:
            Outer.NoNext.__qualname__ = "Renamed.Class\xe9"
        try:
            iter(bad)
        except TypeError as e:
            key = str(e)
            messages[key] = messages.get(key, 0) + 1
    return messages


messages = run_iter()
assert sorted(messages.values()) == [COUNT - RENAME, RENAME], messages
(first, _), (second, _) = messages.items()
assert "NoNext" in first and "Renamed" not in first, first
assert first != second, second
assert Outer.NoNext.__qualname__ == "Renamed.Class\xe9"


class Plain:
    pass


def run_binary():
    messages = {}
    o = Plain()
    for i in range(COUNT):
        try:
            o + 1
        except TypeError as e:
            key = str(e)
            messages[key] = messages.get(key, 0) + 1
    return messages


messages = run_binary()
assert list(messages.values()) == [COUNT], messages
assert "'Plain'" in next(iter(messages)), messages


def run_new_types():
    names = []
    for i in range(COUNT):
        cls = type("Made%d" % i, (), {"__iter__": lambda self: self})
        try:
            iter(cls())
        except TypeError as e:
            names.append(("Made%d" % i) in str(e))
    return names


assert run_new_types() == [True] * COUNT
print("OK")
