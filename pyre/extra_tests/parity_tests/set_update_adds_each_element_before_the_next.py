# `set.update`, `set.__init__`, `set.union` and `{*iterable}` add every element
# before they ask the iterator for the next one.
#
# CPython-suite gap: test_set checks that an iterator's exception propagates,
# not which elements the set holds afterwards, and never grows the iterated
# list from an element's __hash__.
# parity-tests reason: `setobject.py _update_from_iterable` is one next/add
# loop; collecting the iterable first loses elements silently.


def failing(log, how):
    for i in range(3):
        log.append(i)
        yield i
    if how == "raise":
        raise ValueError("stop here")
    yield []
    log.append("asked again")


def attempt(call, *args):
    try:
        call(*args)
    except (TypeError, ValueError) as error:
        return type(error).__name__
    return "no error"


def display(iterable):
    return {*iterable}


for how in ("raise", "unhashable"):
    for name in ("update", "__init__"):
        target, log = {100}, []
        print(how, name, attempt(getattr(target, name), failing(log, how)), sorted(target), log)
    for build in (set, frozenset, display):
        log = []
        print(how, build.__name__, attempt(build, failing(log, how)), log)


united, log = {100}, []
print("raise union", attempt(united.union, failing(log, "raise")), sorted(united), log)


class Growing:
    """Hashing an element appends one more to the list being iterated."""

    def __init__(self, source):
        self.source = source
        self.number = len(source)

    def __hash__(self):
        if len(self.source) < 6:
            self.source.append(Growing(self.source))
        return self.number


def growing_list():
    source = []
    source.append(Growing(source))
    return source


updated = set()
updated.update(growing_list())
initialised = set()
initialised.__init__(growing_list())
print(len(updated), len(initialised), len({*growing_list()}), len(set(growing_list())))


def reads_the_set(target):
    for i in range(3):
        yield len(target) * 10 + i


def hot(rounds):
    total = 0
    for _ in range(rounds):
        target = set()
        target.update(reads_the_set(target))
        total += sum(target) + len({*target, *range(4)})
    return total


print(hot(3000))
print("OK")
