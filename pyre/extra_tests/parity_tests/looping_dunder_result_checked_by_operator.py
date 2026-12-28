# CPython-suite gap: no test runs a dunder that has a loop of its own often enough to compile the operator around it.
# parity-tests reason: the call of a compiled loop returns the dunder's raw result, and the operator's own check or conversion must still follow in the trace.
"""A dunder with a loop of its own: the operator still processes its result.

Each caller runs long enough to be compiled after the loop inside the dunder,
and the dunder counts its calls, so a call that runs twice is seen as well.
"""

N = 3000
SWITCH = 2000


class Counted:
    calls = 0
    n = 0


class Format(Counted):
    def __format__(self, spec):
        total = 0
        for k in range(60):
            total += k
        self.calls += 1
        return "a" if self.n < SWITCH else 5


def run_format():
    o = Format()
    text = errors = 0
    for i in range(N):
        o.n = i
        try:
            if f"{o:x}" == "a":
                text += 1
        except TypeError:
            errors += 1
    return text, errors, o.calls


class FormatNeverStr(Counted):
    def __format__(self, spec):
        total = 0
        for k in range(60):
            total += k
        self.calls += 1
        return 5


def run_format_never_str():
    o = FormatNeverStr()
    errors = 0
    for i in range(N):
        try:
            f"{o:x}"
        except TypeError:
            errors += 1
    return errors, o.calls


class Contains(Counted):
    def __contains__(self, item):
        total = 0
        for k in range(60):
            total += k
        self.calls += 1
        return self.n


def run_contains():
    o = Contains()
    exact = 0
    for i in range(N):
        o.n = i
        if (1 in o) is (i != 0):
            exact += 1
    return exact, o.calls


class Meta(type):
    calls = 0

    def __instancecheck__(cls, obj):
        total = 0
        for k in range(60):
            total += k
        Meta.calls += 1
        return obj


class Checked(metaclass=Meta):
    pass


def run_isinstance():
    exact = 0
    for i in range(N):
        if isinstance(i & 1, Checked) is bool(i & 1):
            exact += 1
    return exact, Meta.calls


class Length(Counted):
    def __len__(self):
        total = 0
        for k in range(60):
            total += k
        self.calls += 1
        return 3 if self.n < SWITCH else -1


def run_len():
    o = Length()
    threes = errors = 0
    for i in range(N):
        o.n = i
        try:
            if len(o) == 3:
                threes += 1
        except ValueError:
            errors += 1
    return threes, errors, o.calls


class Truth(Counted):
    def __bool__(self):
        total = 0
        for k in range(60):
            total += k
        self.calls += 1
        return True if self.n < SWITCH else 1


def run_bool():
    o = Truth()
    true = errors = 0
    for i in range(N):
        o.n = i
        try:
            if o:
                true += 1
        except TypeError:
            errors += 1
    return true, errors, o.calls


class Add(Counted):
    def __add__(self, other):
        total = 0
        for k in range(60):
            total += k
        self.calls += 1
        return other if self.n < SWITCH else NotImplemented


def run_add():
    o = Add()
    ones = errors = 0
    for i in range(N):
        o.n = i
        try:
            if o + 1 == 1:
                ones += 1
        except TypeError:
            errors += 1
    return ones, errors, o.calls


class New:
    news = inits = 0

    def __new__(cls, n):
        total = 0
        for k in range(60):
            total += k
        New.news += 1
        return object.__new__(cls)

    def __init__(self, n):
        New.inits += 1
        self.n = n


def run_new():
    good = 0
    for i in range(N):
        if New(i).n == i:
            good += 1
    return good, New.news, New.inits


class NewOther:
    def __new__(cls, n):
        total = 0
        for k in range(60):
            total += k
        if n < SWITCH:
            return object.__new__(Derived)
        return n


class Derived(NewOther):
    def __init__(self, n):
        self.n = n


def run_new_returns_other():
    derived = plain = 0
    for i in range(N):
        made = NewOther(i)
        if type(made) is Derived:
            if made.n == i:
                derived += 1
        elif made == i:
            plain += 1
    return derived, plain


class NewRaises:
    inits = 0

    def __new__(cls, n):
        total = 0
        for k in range(60):
            total += k
        if n >= SWITCH:
            raise KeyError(n)
        return object.__new__(cls)

    def __init__(self, n):
        NewRaises.inits += 1


def run_new_raises():
    errors = 0
    for i in range(N):
        try:
            NewRaises(i)
        except KeyError as e:
            if e.args == (i,):
                errors += 1
    return errors, NewRaises.inits


assert run_format() == (SWITCH, N - SWITCH, N)
assert run_format_never_str() == (N, N)
assert run_contains() == (N, N)
assert run_isinstance() == (N, N)
assert run_len() == (SWITCH, N - SWITCH, N)
assert run_bool() == (SWITCH, N - SWITCH, N)
assert run_add() == (SWITCH, N - SWITCH, N)
assert run_new() == (N, N, N)
assert run_new_returns_other() == (SWITCH, N - SWITCH)
assert run_new_raises() == (N - SWITCH, SWITCH)
print("OK")
