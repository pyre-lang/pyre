# CPython-suite gap: descriptor tests do not leave a compiled accessor body through each of its branches.
# parity-tests reason: pins results, side effects and tracebacks of accessors whose bodies branch.
"""Accessor bodies with branches, reached from LOAD_ATTR / STORE_ATTR in compiled loops."""

try:
    import pypyjit

    pypyjit.set_param("threshold=13,function_threshold=17,trace_eagerness=2")
except ImportError:
    pass

N = 3000


class Data:
    def __init__(self, step):
        self.step = step

    def __get__(self, obj, owner):
        if obj is None:
            return self
        obj.reads += 1
        if obj.n % self.step == 0:
            raise KeyError(obj.n)
        return obj.n

    def __set__(self, obj, value):
        obj.writes += 1
        if value % self.step == 0:
            raise ValueError(value)
        obj.stored = value


class NonData:
    def __get__(self, obj, owner):
        obj.reads += 1
        if obj.n % 5 == 0:
            return "five"
        elif obj.n % 7 == 0:
            raise IndexError(obj.n)
        return obj.n


class Base:
    @property
    def inherited(self):
        self.reads += 1
        if self.n % 11 == 0:
            raise RuntimeError(self.n)
        return self.n if self.n & 1 else -self.n


class Subject(Base):
    data = Data(3)
    nondata = NonData()

    def __init__(self):
        self.n = self.reads = self.writes = self.stored = 0

    @property
    def prop(self):
        self.reads += 1
        total = 0
        for k in range(self.n % 3):
            total += k + self.n
        if total % 2:
            raise ValueError
        return total

    @prop.setter
    def prop(self, value):
        self.writes += 1
        if value % 4 == 0:
            raise ValueError("four")
        self.stored = value

    @property
    def handled(self):
        try:
            if self.n % 2:
                raise KeyError
            return "even"
        except KeyError:
            return "odd"
        finally:
            self.reads += 1

    @property
    def inherited(self):
        if self.n % 13 == 0:
            return None
        return super().inherited


def model_prop(n):
    total = sum(k + n for k in range(n % 3))
    return ValueError if total % 2 else total


def model_inherited(n):
    if n % 13 == 0:
        return None
    if n % 11 == 0:
        return RuntimeError
    return n if n & 1 else -n


def model_nondata(n):
    if n % 5 == 0:
        return "five"
    return IndexError if n % 7 == 0 else n


def read_loop(name, model, reads_per_step=1):
    subject = Subject()
    source = (
        "def loop(s, out, n):\n"
        "    for i in range(1, n):\n"
        "        s.n = i\n"
        "        try:\n"
        "            out.append(s.%s)\n"
        "        except Exception as exc:\n"
        "            tb = exc.__traceback__\n"
        "            assert tb.tb_frame.f_code is loop.__code__ and tb.tb_next is not None\n"
        "            out.append(type(exc))\n" % name
    )
    namespace = {}
    exec(source, namespace)
    out = []
    namespace["loop"](subject, out, N)
    assert out == [model(i) for i in range(1, N)], name
    return subject


assert read_loop("prop", model_prop).reads == N - 1
assert read_loop("data", lambda n: n if n % 3 else KeyError).reads == N - 1
assert read_loop("nondata", model_nondata).reads == N - 1
assert read_loop("handled", lambda n: "odd" if n % 2 else "even").reads == N - 1
assert read_loop("inherited", model_inherited).reads == N - 1 - (N - 1) // 13


def write_data(subject):
    refused = 0
    for i in range(1, N):
        try:
            subject.data = i
        except ValueError as exc:
            assert exc.args == (i,)
            refused += 1
        else:
            assert subject.stored == i
    return refused


def write_prop(subject):
    refused = 0
    for i in range(1, N):
        try:
            subject.prop = i
        except ValueError as exc:
            assert exc.args == ("four",)
            refused += 1
        else:
            assert subject.stored == i
    return refused


subject = Subject()
assert write_data(subject) == (N - 1) // 3 and subject.writes == N - 1
subject = Subject()
assert write_prop(subject) == (N - 1) // 4 and subject.writes == N - 1


class Fallback:
    """An AttributeError from the getter reaches `__getattr__`."""

    n = 0

    @property
    def sometimes(self):
        if self.n % 3 == 0:
            raise AttributeError("sometimes")
        return self.n

    @property
    def always(self):
        raise AttributeError("always")

    @property
    def through_super(self):
        return super().through_super

    def __getattr__(self, name):
        return name


def fallback_loop(subject, n):
    for i in range(1, n):
        subject.n = i
        assert subject.sometimes == ("sometimes" if i % 3 == 0 else i)
        assert subject.always == "always"
        assert subject.through_super == "through_super"


fallback_loop(Fallback(), N)


def first(name):
    return "first", name


def second(name):
    return "second", name


class PicksHook:
    def __get__(self, obj, owner):
        if obj.n % 3 == 0:
            return first
        return second


class Hooked:
    n = 0
    __getattr__ = PicksHook()


def hooked_loop(subject, n):
    for i in range(1, n):
        subject.n = i
        assert subject.missing == ("second" if i % 3 else "first", "missing")


hooked_loop(Hooked(), N)

print("OK")
