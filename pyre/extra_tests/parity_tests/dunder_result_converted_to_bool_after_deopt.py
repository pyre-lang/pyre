# CPython-suite gap: `test_contains` and `test_isinstance` call the dunders a few
# times each, so no compiled `in` or `isinstance` leaves its loop.
# parity-tests reason: `in` and `isinstance` answer a bool whatever the dunder
# returned, also when a guard inside the compiled dunder fails or the class of
# its result changes.


class Truthy:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def __bool__(self):
        self.calls += 1
        return self.value


class BadLen:
    def __len__(self):
        return -1


class Container:
    def __init__(self):
        self.calls = 0

    def __contains__(self, item):
        self.calls += 1
        if item >= SWITCH:
            return ANSWER
        return True


class Results:
    def __init__(self, results):
        self.calls = 0
        self.results = results

    def __contains__(self, item):
        self.calls += 1
        return self.results[item]


class Meta(type):
    calls = 0

    def __instancecheck__(cls, obj):
        Meta.calls += 1
        if obj >= SWITCH:
            return ANSWER
        return True


class Checked(metaclass=Meta):
    pass


def run_in(count, container):
    seen = []
    for i in range(count):
        try:
            seen.append(i in container)
        except ValueError as e:
            seen.append(str(e))
    return seen


def run_isinstance(count):
    seen = []
    for i in range(count):
        try:
            seen.append(isinstance(i, Checked))
        except ValueError as e:
            seen.append(str(e))
    return seen


COUNT = 5000
SWITCH = 3000
truthy, falsy = Truthy(True), Truthy(False)
BAD = "__len__() should return >= 0"
for ANSWER, expected in [
    (5, True),
    (0, False),
    ("", False),
    ([1], True),
    (truthy, True),
    (falsy, False),
    (BadLen(), BAD),
]:
    wanted = [True] * SWITCH + [expected] * (COUNT - SWITCH)

    container = Container()
    assert run_in(COUNT, container) == wanted
    assert container.calls == COUNT

    container = Results([True] * SWITCH + [ANSWER] * (COUNT - SWITCH))
    assert run_in(COUNT, container) == wanted
    assert container.calls == COUNT

    container = Results([ANSWER] * COUNT)
    seen = run_in(COUNT, container)
    assert seen == [expected] * COUNT
    assert all(type(r) in (bool, str) for r in seen)
    assert container.calls == COUNT

    Meta.calls = 0
    seen = run_isinstance(COUNT)
    assert seen == wanted
    assert all(type(r) in (bool, str) for r in seen)
    assert Meta.calls == COUNT

# Every builtin container base dispatches to the override of its subclass.
for base in (list, tuple, str, dict, set, frozenset, bytes, bytearray):

    class Overridden(base):
        calls = 0

        def __contains__(self, item):
            Overridden.calls += 1
            return self is overridden and item

    class Refused(base):
        __contains__ = None

    overridden = Overridden()
    assert run_in(COUNT, overridden) == [False] + [True] * (COUNT - 1), base
    assert Overridden.calls == COUNT, base
    try:
        1 in Refused()
    except TypeError:
        pass
    else:
        raise AssertionError(base)

assert truthy.calls == falsy.calls == 2 * (COUNT - SWITCH) + COUNT + COUNT - SWITCH
print("OK")
