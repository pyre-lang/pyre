# CPython-suite gap: no suite test counts an abort below an inlined operator dunder.
# parity-tests reason: an abort below an effectful `__init__` / `__len__` /
# `__bool__` / `__format__` must convert the continuation level in place;
# CALL replay runs the dunder twice. A post-return Len/Truth guard that
# later fails, and an invalid result seen while tracing, must continue in
# the operator tail rather than re-enter the dunder.
#
# operator_tail_fback_after_dunder:
# no suite test inspects f_back from __index__ after an inlined __len__ whose result later
# fails the operator-tail guard. a blackholed `__len__` that returns a non-int must run
# the Len tail's `space.index` with the dunder's caller as `f_back`, not the finished
# dunder frame. A mid-trace abort below the dunder must convert the continuation in place
# the same way `operator_tail_abort_below_dunder.py` does.
#
# operator_tail_nested_inline_caller:
# no suite test inlines a Python caller around an effectful operator dunder. a post-return
# operator-tail guard or abort under an already-inlined caller must keep the whole frame
# chain, and a collection inside the dunder must not leave the caller image stale.
#
# operator_dunder_calls_effectful_getitem:
# no suite test stores to an object from a `__getitem__` that an operator dunder
# calls while a generator is resumed by the hot loop. The store ends the inlining
# of the operator below the `__getitem__` helper frame; the operator must then run
# once, from its start, with every frame of the abandoned attempt left.
#
# operator_dunder_advances_existing_iterator, operator_dunder_iterates_new_instance,
# operator_dunder_refuses_inside_handler, operator_dunder_shrinks_existing_list:
# no suite test makes the hot loop drop an operator it had started to inline. What the
# dunder did until then (an iterator moved, an exception handled, a list reallocated)
# must be undone before the operator runs again.
#
# generator_body_builds_zip:
# no suite test builds a `zip` in a generator body the hot loop resumes.
#
# generator_body_binds_keywords:
# no suite test calls with keywords from a generator body the hot loop resumes. The
# binder runs as its own frame, and the caller's operands must still be live after it.

"""An abort below an effectful operator dunder does not re-run the effect."""

try:
    import pypyjit
except ImportError:
    pypyjit = None

if pypyjit is not None:
    pypyjit.set_param("threshold=1,function_threshold=1")

N = 4000
RARE = 997
SWITCH = N // 2


class Ctor:
    calls = 0

    def __init__(self, fail):
        Ctor.calls += 1
        if fail:
            raise ValueError("x")


class Len:
    calls = 0

    def __init__(self, fail):
        self.fail = fail

    def __len__(self):
        Len.calls += 1
        if self.fail:
            raise ValueError("x")
        return 1


class Truth:
    calls = 0

    def __init__(self, fail):
        self.fail = fail

    def __bool__(self):
        Truth.calls += 1
        if self.fail:
            raise ValueError("x")
        return True


class Format:
    calls = 0

    def __init__(self, fail):
        self.fail = fail

    def __format__(self, spec):
        Format.calls += 1
        if self.fail:
            raise ValueError("x")
        return "s"


def run(kind):
    kind.calls = 0
    raised = 0
    for i in range(N):
        fail = i % RARE == RARE - 1
        try:
            if kind is Ctor:
                Ctor(fail)
            elif kind is Len:
                len(Len(fail))
            elif kind is Truth:
                bool(Truth(fail))
            else:
                format(Format(fail), "s")
        except ValueError:
            raised += 1
    assert kind.calls == N, (kind.__name__, kind.calls, N)
    assert raised == N // RARE, (kind.__name__, raised, N // RARE)


run(Ctor)
run(Len)
run(Truth)
run(Format)


class LenNeg:
    calls = 0

    def __init__(self):
        self.n = 1

    def __len__(self):
        LenNeg.calls += 1
        return self.n


class LenNonInt:
    calls = 0

    def __init__(self):
        self.n = 1

    def __len__(self):
        LenNonInt.calls += 1
        return self.n


class TruthNonBool:
    calls = 0

    def __init__(self):
        self.out = True

    def __bool__(self):
        TruthNonBool.calls += 1
        return self.out


def run_compiled_invalid(kind, invalidate, expect_exc):
    kind.calls = 0
    obj = kind()
    raised = 0
    for i in range(N):
        if i == SWITCH:
            invalidate(obj)
        try:
            if kind is TruthNonBool:
                if obj:
                    pass
            else:
                len(obj)
        except expect_exc:
            raised += 1
    assert kind.calls == N, (kind.__name__, "compiled-invalid", kind.calls, N)
    assert raised == N - SWITCH, (kind.__name__, "compiled-invalid", raised, N - SWITCH)


run_compiled_invalid(LenNeg, lambda obj: setattr(obj, "n", -1), ValueError)
run_compiled_invalid(LenNonInt, lambda obj: setattr(obj, "n", object()), TypeError)
run_compiled_invalid(TruthNonBool, lambda obj: setattr(obj, "out", 1), TypeError)


class LenTracedNeg:
    calls = 0

    def __len__(self):
        LenTracedNeg.calls += 1
        return -1


class LenTracedNonInt:
    calls = 0

    def __len__(self):
        LenTracedNonInt.calls += 1
        return object()


class TruthTracedNonBool:
    calls = 0

    def __bool__(self):
        TruthTracedNonBool.calls += 1
        return 1


def run_traced_invalid(kind, consume, expect_exc):
    kind.calls = 0
    obj = kind()
    raised = 0
    for i in range(N):
        try:
            consume(obj)
        except expect_exc:
            raised += 1
    assert kind.calls == N, (kind.__name__, "traced-invalid", kind.calls, N)
    assert raised == N, (kind.__name__, "traced-invalid", raised, N)


def _if_obj(obj):
    if obj:
        return 1
    return 0


run_traced_invalid(LenTracedNeg, len, ValueError)
run_traced_invalid(LenTracedNonInt, len, TypeError)
run_traced_invalid(TruthTracedNonBool, _if_obj, TypeError)

def operator_tail_fback_after_dunder():
    """f_back after a blackholed operator dunder is the dunder's caller."""

    import sys

    N = 4000
    RARE = 997
    SWITCH = N // 2

    names = []

    class Idx:
        def __index__(self):
            fr = sys._getframe(0)
            assert fr.f_back is not None
            names.append(sys._getframe(1).f_code.co_name)
            return 1

    class Obj:
        calls = 0

        def __init__(self):
            self.n = 1
            self.fail = False

        def __len__(self):
            Obj.calls += 1
            if self.fail:
                raise ValueError("x")
            return self.n

    def driver():
        obj = Obj()
        raised = 0
        for i in range(N):
            obj.fail = i % RARE == RARE - 1
            if i == SWITCH:
                obj.n = Idx()
            try:
                len(obj)
            except ValueError:
                raised += 1
        return raised

    raised = driver()
    print(sorted(set(names)))
    print(Obj.calls, raised, len(names))
operator_tail_fback_after_dunder()

def operator_tail_nested_inline_caller():
    """Nested inlined caller around effectful operator dunders.

    A hot loop calls a Python function ``f`` so ``f`` is inlined. ``f`` then
    runs ``format``, ``len`` and ``bool`` on objects whose dunders are Python
    and have effects. After warmup the dunder result changes so the
    post-return guard fails and resumes in the operator tail still under
    ``f``; an invalid result raises in that tail and is caught outside ``f``.
    Each dunder allocates, so a minor collection can run inside the body.
    Effects run once per call.
    """

    N = 4000
    SWITCH = N // 2

    def churn():
        return [[i, i + 1] for i in range(64)]

    class Fmt:
        calls = 0

        def __init__(self):
            self.out = "s"

        def __format__(self, spec):
            Fmt.calls += 1
            churn()
            return self.out

    class LenObj:
        calls = 0

        def __init__(self):
            self.n = 1

        def __len__(self):
            LenObj.calls += 1
            churn()
            return self.n

    class TruthObj:
        calls = 0

        def __init__(self):
            self.out = True

        def __bool__(self):
            TruthObj.calls += 1
            churn()
            return self.out

    def f(fmt, ln, tr, spec):
        s = format(fmt, spec)
        n = len(ln)
        b = bool(tr)
        return s, n, b

    def run_phase(kind):
        Fmt.calls = 0
        LenObj.calls = 0
        TruthObj.calls = 0
        fmt = Fmt()
        ln = LenObj()
        tr = TruthObj()
        raised = 0
        last = None
        for i in range(N):
            if i == SWITCH:
                if kind == "fmt":
                    fmt.out = 42
                elif kind == "len":
                    ln.n = -1
                else:
                    tr.out = 1
            try:
                last = f(fmt, ln, tr, "s")
            except TypeError:
                raised += 1
            except ValueError:
                raised += 1
        return (
            Fmt.calls,
            LenObj.calls,
            TruthObj.calls,
            raised,
            last,
        )

    fmt_calls, fmt_len_calls, fmt_truth_calls, fmt_raised, fmt_last = run_phase("fmt")
    len_fmt_calls, len_calls, len_truth_calls, len_raised, len_last = run_phase("len")
    truth_fmt_calls, truth_len_calls, truth_calls, truth_raised, truth_last = run_phase(
        "truth"
    )

    print(fmt_calls, fmt_len_calls, fmt_truth_calls, fmt_raised, fmt_last)
    print(len_fmt_calls, len_calls, len_truth_calls, len_raised, len_last)
    print(truth_fmt_calls, truth_len_calls, truth_calls, truth_raised, truth_last)
operator_tail_nested_inline_caller()

def operator_dunder_calls_effectful_getitem():
    """An operator dunder subscripts an object whose `__getitem__` stores.

    ``Left.__add__`` returns either an int or ``NotImplemented``; the second
    falls back to ``Right.__radd__``. ``generated`` evaluates the operator in a
    generator the loop resumes, ``direct`` in the loop itself. The store runs
    once per operator in every combination.
    """

    N = 3000

    class Counter:
        def __init__(self):
            self.n = 0

        def __getitem__(self, key):
            self.n += 1
            return key

    class Left:
        def __init__(self, counter, answer):
            self.counter = counter
            self.answer = answer

        def __add__(self, other):
            self.counter[3]
            return self.answer

    class Right:
        def __radd__(self, other):
            return 100

    def generate(left, right, count):
        for _ in range(count):
            yield left + right

    def generated(left, right):
        total = 0
        for value in generate(left, right, N):
            total += value
        return total

    def direct(left, right):
        total = 0
        for _ in range(N):
            total += left + right
        return total

    for run in (generated, direct):
        for answer, expected in ((7, 7), (NotImplemented, 100)):
            counter = Counter()
            total = run(Left(counter, answer), Right())
            assert total == N * expected, (run.__name__, answer, total)
            assert counter.n == N, (run.__name__, answer, counter.n)
            print(run.__name__, total, counter.n)
operator_dunder_calls_effectful_getitem()
def operator_dunder_advances_existing_iterator():
    """An operator dunder takes one item from an iterator made before the loop.

    The dunder then calls a `__getitem__` that stores, so the operator is not
    inlined after all. The item taken while finding that out is not lost.
    """

    N = 3000

    class Counter:
        def __init__(self):
            self.n = 0

        def __getitem__(self, key):
            self.n += 1
            return key

    class Left:
        def __init__(self, counter, items):
            self.counter = counter
            self.items = items

        def __add__(self, other):
            for value in self.items:
                break
            self.counter[3]
            return value

    def numbers(count):
        for value in range(count):
            yield value

    def generate(left, count):
        for _ in range(count):
            yield left + 1

    def generated(left):
        last = -1
        for value in generate(left, N):
            assert value == last + 1, (value, last)
            last = value
        return last

    def direct(left):
        last = -1
        for _ in range(N):
            value = left + 1
            assert value == last + 1, (value, last)
            last = value
        return last

    count = N + 10
    makers = (
        ("generator", lambda: numbers(count)),
        ("list", lambda: iter(list(range(count)))),
        ("tuple", lambda: iter(tuple(range(count)))),
        ("range", lambda: iter(range(count))),
        ("reversed", lambda: reversed([count - 1 - i for i in range(count)])),
    )
    for run in (generated, direct):
        for name, make in makers:
            counter = Counter()
            items = make()
            assert run(Left(counter, items)) == N - 1, (run.__name__, name)
            assert next(items) == N, (run.__name__, name)
            assert counter.n == N, (run.__name__, name, counter.n)
            print(run.__name__, name, counter.n)
operator_dunder_advances_existing_iterator()

def operator_dunder_iterates_new_instance():
    """An operator dunder loops over an instance it creates."""

    class Two:
        def __init__(self):
            self.i = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.i += 1
            if self.i > 2:
                raise StopIteration
            return self.i

    class Left:
        def __add__(self, other):
            total = 0
            for value in Two():
                total += value
            return total

    def direct(left, count):
        total = 0
        for _ in range(count):
            total += left + 1
        return total

    print(direct(Left(), 3000))
operator_dunder_iterates_new_instance()

def operator_dunder_refuses_inside_handler():
    """An operator dunder calls a storing `__getitem__` in an `except` body.

    The exception it handles is not the caller's current exception.
    """

    import sys

    class Counter:
        def __init__(self):
            self.n = 0

        def __getitem__(self, key):
            self.n += 1
            return key

    class Left:
        def __init__(self, counter):
            self.counter = counter

        def __add__(self, other):
            try:
                raise ValueError(1)
            except ValueError:
                self.counter[3]
            return 7

    def idle(left, count):
        total = 0
        for _ in range(count):
            total += left + 1
            assert sys.exc_info() == (None, None, None), sys.exc_info()
            try:
                raise KeyError(1)
            except KeyError as error:
                assert error.__context__ is None, error.__context__
        return total

    def handling(left, count):
        total = 0
        for _ in range(count):
            try:
                raise KeyError(1)
            except KeyError as error:
                total += left + 1
                assert sys.exc_info()[1] is error, sys.exc_info()
        return total

    for run in (idle, handling):
        counter = Counter()
        assert run(Left(counter), 3000) == 21000, run.__name__
        assert counter.n == 3000, (run.__name__, counter.n)
        print(run.__name__, counter.n)
operator_dunder_refuses_inside_handler()

def operator_dunder_shrinks_existing_list():
    """An operator dunder pops an item its caller put in a list.

    The pop reallocates the list, and the dunder then calls a `__getitem__`
    that stores, so the operator is not inlined after all.
    """

    class Counter:
        def __init__(self):
            self.n = 0

        def __getitem__(self, key):
            self.n += 1
            return key

    class Left:
        def __init__(self, counter):
            self.counter = counter
            self.items = []

        def __add__(self, other):
            value = self.items.pop()
            self.counter[3]
            return value

    def emptied(left, count):
        for i in range(count):
            left.items.append(i)
            assert left + 1 == i, i
            assert left.items == [], (i, left.items)

    def halved(left, count):
        for i in range(count):
            left.items = [i] * 40
            del left.items[20:]
            assert left + 1 == i, i
            assert left.items == [i] * 19, (i, left.items)

    for run in (emptied, halved):
        counter = Counter()
        run(Left(counter), 3000)
        assert counter.n == 3000, (run.__name__, counter.n)
        print(run.__name__, counter.n)
operator_dunder_shrinks_existing_list()

def generator_body_builds_zip():
    """A resumed generator body builds a `zip`.

    The list is an argument: a generator with free variables is not resumed
    in the trace.
    """

    def with_zip(items, count):
        for i in range(count):
            for left, right in zip(items, items):
                break
            yield left + i

    def total(values):
        result = 0
        for value in values:
            result += value
        return result

    print(total(with_zip([3, 1, 2], 3000)))
generator_body_builds_zip()

def generator_body_binds_keywords():
    """A resumed generator body calls with keywords."""

    def add(a=1, b=2):
        return a + b

    def rest(a, *, b=1, **extra):
        return a + b + len(extra)

    class Scale:
        def __init__(self, by):
            self.by = by

        def apply(self, value, *, plus=0):
            return value * self.by + plus

    def with_defaults(call, count):
        for i in range(count):
            yield call(b=i)

    def with_extra(call, count):
        for i in range(count):
            yield call(i, b=2, c=3)

    def with_receiver(scale, count):
        for i in range(count):
            yield scale.apply(i, plus=1)

    def total(values):
        result = 0
        for value in values:
            result += value
        return result

    print(total(with_defaults(add, 3000)))
    print(total(with_extra(rest, 3000)))
    print(total(with_receiver(Scale(3), 3000)))
generator_body_binds_keywords()
print("OK")
