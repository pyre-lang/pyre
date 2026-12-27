# CPython-suite gap: no test builds such a class often enough to compile the call, then changes `__init__`, its defaults or what `__new__` returns.
# parity-tests reason: both halves of one class call run exactly once and in order, whichever part of the compiled call stops matching.
"""`type.__call__` with a Python `__new__` and a Python `__init__` in a hot loop."""

N = 3000
LATE = N - 200

log = []


def counts():
    result = {}
    for entry in log:
        result[entry] = result.get(entry, 0) + 1
    return sorted(result.items())


class Plain:
    def __new__(cls, a, b=5):
        log.append("new")
        self = object.__new__(cls)
        self.n = a
        return self

    def __init__(self, a, b=5):
        log.append("init")
        self.total = self.n + a + b


def plain():
    total = 0
    for i in range(N):
        total += Plain(i).total + Plain(i, 1).total
    return total


log.clear()
assert plain() == sum(2 * i + 5 + 2 * i + 1 for i in range(N))
assert counts() == [("init", 2 * N), ("new", 2 * N)]


# The result of `__new__` changes class: a subclass runs its own `__init__`,
# an unrelated object runs none.
class Base:
    def __new__(cls, kind):
        log.append("new")
        if kind == 1:
            return object.__new__(Derived)
        if kind == 2:
            return [kind]
        if kind == 3:
            return None
        return object.__new__(cls)

    def __init__(self, kind):
        log.append("base")


class Derived(Base):
    def __init__(self, kind):
        log.append("derived")


def switching(kinds):
    seen = {}
    for kind in kinds:
        name = type(Base(kind)).__name__
        seen[name] = seen.get(name, 0) + 1
    return sorted(seen.items())


log.clear()
assert switching([0] * N + [1, 2, 3] * 60 + [0] * 5) == [
    ("Base", N + 5),
    ("Derived", 60),
    ("NoneType", 60),
    ("list", 60),
]
assert counts() == [("base", N + 5), ("derived", 60), ("new", N + 185)]


# `__init__` raises only late.
class Late:
    def __new__(cls, *args):
        log.append("new")
        return object.__new__(cls)

    def __init__(self, value, fail):
        log.append("init")
        if fail:
            raise KeyError(value)
        self.value = value


def late():
    caught = []
    for i in range(N):
        try:
            Late(i, i >= LATE and i % 3 == 0)
        except KeyError as exc:
            caught.append(exc.args[0])
    return caught


log.clear()
assert late() == [i for i in range(LATE, N) if i % 3 == 0]
assert counts() == [("init", N), ("new", N)]


# `__init__` is replaced while the loop runs, also from inside `__new__`.
class Rebound:
    def __new__(cls, i):
        log.append("new")
        if i == LATE:
            cls.__init__ = second
        return object.__new__(cls)

    def __init__(self, i):
        log.append("first")


def second(self, i):
    log.append("second")


def rebound():
    for i in range(N):
        Rebound(i)


log.clear()
rebound()
assert counts() == [("first", LATE), ("new", N), ("second", N - LATE)]


# The defaults and the code of `__init__` change.
class Defaults:
    def __new__(cls, i, step=None):
        log.append("new")
        if i == LATE:
            Defaults.__init__.__defaults__ = (70,)
        if i == LATE + 100:
            Defaults.__init__.__code__ = other_code.__code__
        return object.__new__(cls)

    def __init__(self, i, step=7):
        self.value = i + step


def other_code(self, i, step=0):
    self.value = -1


def defaults():
    return [Defaults(i).value for i in range(N)]


log.clear()
assert defaults() == [
    i + 7 if i < LATE else i + 70 if i < LATE + 100 else -1 for i in range(N)
]
assert counts() == [("new", N)]


# Defaults of `__init__` below `object.__new__` and below a builtin `__new__`.
class ObjectNewDefaults:
    def __init__(self, a, b=2, *, c=3):
        self.value = a + b + c


class ListDefaults(list):
    def __init__(self, a, b=2):
        self.value = a + b


def other_defaults():
    total = 0
    for i in range(N):
        if i == LATE:
            ObjectNewDefaults.__init__.__defaults__ = (20,)
            ObjectNewDefaults.__init__.__kwdefaults__ = {"c": 30}
            ListDefaults.__init__.__defaults__ = (200,)
        total += ObjectNewDefaults(i).value + ListDefaults(i).value
    return total


assert other_defaults() == sum(
    2 * i + (7 if i < LATE else 250) for i in range(N)
)


# `None` as an argument of a class with a builtin `__new__`.
class TakesNone(list):
    def __init__(self, value):
        self.value = value


def takes_none():
    return sum(TakesNone(None).value is None for _ in range(N))


assert takes_none() == N


# A loop in `__init__`, a nested construction and a missing argument.
class Node:
    def __new__(cls, depth):
        log.append("new")
        return object.__new__(cls)

    def __init__(self, depth):
        self.child = Node(depth - 1) if depth else None
        self.total = 0
        for k in range(depth):
            self.total += k


def nested():
    total = 0
    for i in range(N):
        total += Node(i % 4).total
    return total


log.clear()
assert nested() == sum(sum(range(i % 4)) for i in range(N))
assert counts() == [("new", sum(i % 4 + 1 for i in range(N)))]


def wrong_count():
    errors = 0
    for i in range(N):
        try:
            if i < LATE:
                Late(i, False)
            else:
                Late(i)
        except TypeError:
            errors += 1
    return errors


log.clear()
assert wrong_count() == N - LATE
assert counts() == [("init", LATE), ("new", N)]


# An exception subclass and a list subclass with their own `__new__`.
class Error(ValueError):
    def __new__(cls, code):
        log.append("new")
        return ValueError.__new__(cls, code)

    def __init__(self, code):
        log.append("init")
        self.code = code


class Stack(list):
    def __new__(cls, item):
        log.append("new")
        return list.__new__(cls)

    def __init__(self, item):
        log.append("init")
        self.append(item)


def builtin_bases():
    total = 0
    for i in range(N):
        try:
            raise Error(i)
        except Error as exc:
            total += exc.code + Stack(i)[0] + len(exc.args)
    return total


log.clear()
assert builtin_bases() == sum(2 * i + 1 for i in range(N))
assert counts() == [("init", 2 * N), ("new", 2 * N)]

print("OK")
