# CPython-suite gap: iterator consumers do not hot-loop mixed-MRO StopIteration subclasses.
# parity-tests reason: pins exhaustion classification without inflating the synth protocol gate.
# pyre-check: pypy-diverges[AssertionError]: yield-from StopIteration value is the slot (PropStop(5) with value property 99 -> 5; raising property -> no error); pypy3 getattr's the property

"""Iterator consumers recognize StopIteration through either MRO order."""

class SV(StopIteration, ValueError):
    pass


class VS(ValueError, StopIteration):
    pass


class MixedStop:
    def __init__(self, n, stop_type):
        self.n = n
        self.stop_type = stop_type

    def __iter__(self):
        return self

    def __next__(self):
        if self.n <= 0:
            raise self.stop_type("done")
        self.n -= 1
        return self.n


def consume_for(stop_type):
    result = []
    for value in MixedStop(3, stop_type):
        result.append(value)
    return result


def collect_args(*args):
    return args


# Hot `list()` of a user `__next__` that raises a StopIteration subclass.
# A compiled list_extend bridge that aborts empty after `next` has already
# run must not resume the guard (`resume_in_blackhole` would `next` again).
for i in range(1200):
    got = list(MixedStop(3, SV))
    assert got == [2, 1, 0], (i, got)


def keep_all(_value):
    return True


# Hot `list(filter(...))` is `unittest.loader.getTestCaseNames`
# (`list(filter(shouldIncludeMethod, dir(testCaseClass)))`). A first
# filter-portal trace that cancels after `space.next` must resume from
# the live framestack (`blackhole.py convert_and_run_from_pyjitpl`) and
# deliver `ContinueRunningNormally` reds through the portal runner
# (`warmspot.py handle_jitexception`).
for i in range(1200):
    got = list(filter(keep_all, MixedStop(3, SV)))
    assert got == [2, 1, 0], (i, got)


class DirFilterT:
    def test_a(self):
        pass

    def test_b(self):
        pass

    def helper(self):
        pass

    def test_c(self):
        pass


def should_test_name(n):
    return n.startswith("test")


_dir_filter_expected = [n for n in dir(DirFilterT) if n.startswith("test")]
for i in range(3000):
    got = list(filter(should_test_name, dir(DirFilterT)))
    assert got == _dir_filter_expected, (i, got)

for _ in range(3000):
    for stop_type in (SV, VS):
        assert list(MixedStop(3, stop_type)) == [2, 1, 0]
        assert tuple(MixedStop(3, stop_type)) == (2, 1, 0)
        assert sum(MixedStop(3, stop_type)) == 3
        assert next(MixedStop(0, stop_type), "done") == "done"
        assert consume_for(stop_type) == [2, 1, 0]
        assert max(MixedStop(3, stop_type)) == 2
        assert collect_args(*MixedStop(3, stop_type)) == (2, 1, 0)


class PropStop(StopIteration):
    @property
    def value(self):
        return 99


class ItProp:
    def __iter__(self):
        return self

    def __next__(self):
        raise PropStop(5)


def g_prop():
    return (yield from ItProp())


try:
    next(g_prop())
except StopIteration as e:
    assert e.value == 5, e.value
else:
    raise AssertionError('g_prop yielded')


class BadStop(StopIteration):
    @property
    def value(self):
        raise KeyError('boom')


class ItBad:
    def __iter__(self):
        return self

    def __next__(self):
        raise BadStop()


def g_bad():
    return (yield from ItBad())


try:
    next(g_bad())
except StopIteration as e:
    assert e.value is None, e.value
except Exception as e:
    raise AssertionError(f'expected no error from the property, got {type(e).__name__}: {e}')
else:
    raise AssertionError('g_bad yielded')


N_ZIP = 5000


class ZipCountIter:
    calls = 0

    def __iter__(self):
        ZipCountIter.calls += 1
        return iter((1,))


class ZipBadIter:
    calls = 0

    def __iter__(self):
        ZipBadIter.calls += 1
        raise ValueError("no")


def zip_noniterable_either_position():
    t = (1, 2)
    errs = 0
    for _ in range(N_ZIP):
        try:
            zip(5, t)
        except TypeError:
            errs += 1
        try:
            zip(t, 5)
        except TypeError:
            errs += 1
    assert errs == N_ZIP * 2, errs


def zip_raising_iter_either_position():
    t = (1, 2)
    errs = 0
    for _ in range(N_ZIP):
        try:
            zip(ZipBadIter(), t)
        except ValueError:
            errs += 1
        try:
            zip(t, ZipBadIter())
        except ValueError:
            errs += 1
    assert errs == N_ZIP * 2, errs


def zip_iter_call_counts():
    t = (1, 2)
    ZipCountIter.calls = 0
    ZipBadIter.calls = 0
    e_cb = e_bc = e_c5 = e_5c = 0
    for _ in range(N_ZIP):
        try:
            zip(ZipCountIter(), ZipBadIter())
        except ValueError:
            e_cb += 1
        try:
            zip(ZipBadIter(), ZipCountIter())
        except ValueError:
            e_bc += 1
        try:
            zip(ZipCountIter(), 5)
        except TypeError:
            e_c5 += 1
        try:
            zip(5, ZipCountIter())
        except TypeError:
            e_5c += 1
    # zip(C(), Bad()): C once, Bad once
    # zip(Bad(), C()): Bad once, C never
    # zip(C(), 5): C once
    # zip(5, C()): C never
    assert ZipCountIter.calls == N_ZIP * 2, ZipCountIter.calls
    assert ZipBadIter.calls == N_ZIP * 2, ZipBadIter.calls
    assert e_cb == N_ZIP, e_cb
    assert e_bc == N_ZIP, e_bc
    assert e_c5 == N_ZIP, e_c5
    assert e_5c == N_ZIP, e_5c


def zip_iter_call_counts_isolated_c_5():
    ZipCountIter.calls = 0
    errs = 0
    for _ in range(N_ZIP):
        try:
            zip(ZipCountIter(), 5)
        except TypeError:
            errs += 1
    assert ZipCountIter.calls == N_ZIP, ZipCountIter.calls
    assert errs == N_ZIP, errs


def zip_iter_call_counts_isolated_c_bad():
    ZipCountIter.calls = 0
    ZipBadIter.calls = 0
    errs = 0
    for _ in range(N_ZIP):
        try:
            zip(ZipCountIter(), ZipBadIter())
        except ValueError:
            errs += 1
    assert ZipCountIter.calls == N_ZIP, ZipCountIter.calls
    assert ZipBadIter.calls == N_ZIP, ZipBadIter.calls
    assert errs == N_ZIP, errs


zip_noniterable_either_position()
zip_raising_iter_either_position()
zip_iter_call_counts()
zip_iter_call_counts_isolated_c_5()
zip_iter_call_counts_isolated_c_bad()


N_RANGE = 5000


def range_typeerror_hot():
    errs = 0
    for _ in range(N_RANGE):
        try:
            range("x")
        except TypeError:
            errs += 1
        try:
            range(1, "x")
        except TypeError:
            errs += 1
        try:
            range(1, 2, "x")
        except TypeError:
            errs += 1
        try:
            range(1.5)
        except TypeError:
            errs += 1
    assert errs == N_RANGE * 4, errs


class RangeIndexRaises:
    calls = 0

    def __index__(self):
        RangeIndexRaises.calls += 1
        raise ValueError("no")


def range_index_raises_hot():
    RangeIndexRaises.calls = 0
    errs = 0
    for _ in range(N_RANGE):
        try:
            range(RangeIndexRaises())
        except ValueError:
            errs += 1
    assert errs == N_RANGE, errs
    assert RangeIndexRaises.calls == N_RANGE, RangeIndexRaises.calls


range_typeerror_hot()
range_index_raises_hot()


N_ZIP_ONE = 2000
T_ZIP_ONE = (1, 2, 3, 4)
L_ZIP_ONE = [1, 2, 3, 4]


def zip_one_tuple_hot():
    s = 0
    for _ in range(N_ZIP_ONE):
        for (a,) in zip(T_ZIP_ONE):
            s += a
    print("zip_one_tuple", s)


def zip_one_list_hot():
    s = 0
    for _ in range(N_ZIP_ONE):
        for (a,) in zip(L_ZIP_ONE):
            s += a
    print("zip_one_list", s)


def zip_one_gen_hot():
    s = 0
    for _ in range(N_ZIP_ONE):
        def g():
            yield 1
            yield 2
            yield 3
        for (a,) in zip(g()):
            s += a
    print("zip_one_gen", s)


class ZipUserBoom:
    def __init__(self, n, boom_at):
        self.n = n
        self.boom_at = boom_at
        self.i = 0
        self.calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.calls += 1
        if self.i == self.boom_at:
            raise ValueError("zip-user")
        if self.i >= self.n:
            raise StopIteration
        value = self.i
        self.i += 1
        return value


def zip_one_user_hot():
    s = 0
    calls = 0
    for _ in range(N_ZIP_ONE):
        it = ZipUserBoom(4, -1)
        for (a,) in zip(it):
            s += a
        calls += it.calls
    boom = ZipUserBoom(4, 2)
    errors = 0
    try:
        for (a,) in zip(boom):
            s += a
    except ValueError:
        errors += 1
    print("zip_one_user", s, calls, errors, boom.calls)


zip_one_tuple_hot()
zip_one_list_hot()
zip_one_gen_hot()
zip_one_user_hot()


def zip_tuple_and_list_hot():
    s = 0
    for _ in range(N_ZIP_ONE):
        for a, b in zip(T_ZIP_ONE, L_ZIP_ONE):
            s += a + b
    print("zip_tuple_and_list", s)


def zip_range_hot():
    s = 0
    for _ in range(N_ZIP_ONE):
        for (a,) in zip(range(4)):
            s += a
    print("zip_range", s)


class ZipUserIter:
    def __init__(self, n):
        self.n = n
        self.i = 0
        self.calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.calls += 1
        if self.i >= self.n:
            raise StopIteration
        value = self.i
        self.i += 1
        return value


def zip_user_iter_hot():
    s = 0
    calls = 0
    for _ in range(N_ZIP_ONE):
        it = ZipUserIter(4)
        for (a,) in zip(it):
            s += a
        calls += it.calls
    print("zip_user_iter", s, calls)


def zip_strict_mismatch_hot():
    shorter = 0
    longer = 0
    for _ in range(N_ZIP_ONE):
        try:
            for a, b in zip((1, 2, 3), (10, 20), strict=True):
                shorter += a + b
        except ValueError:
            shorter += 1
        try:
            for a, b in zip((1, 2), (10, 20, 30), strict=True):
                longer += a + b
        except ValueError:
            longer += 1
    print("zip_strict_mismatch", shorter, longer)


class ZipNextBoom:
    def __init__(self, n, boom_at):
        self.n = n
        self.boom_at = boom_at
        self.i = 0
        self.calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        self.calls += 1
        if self.i == self.boom_at:
            raise ValueError("zip-next")
        if self.i >= self.n:
            raise StopIteration
        value = self.i
        self.i += 1
        return value


def zip_raising_next_hot():
    boom = ZipNextBoom(4, 2)
    partner = ZipUserIter(4)
    errors = 0
    s = 0
    try:
        for a, b in zip(boom, partner):
            s += a + b
    except ValueError:
        errors += 1
    print("zip_raising_next", s, errors, boom.calls, partner.calls)


zip_tuple_and_list_hot()
zip_range_hot()
zip_user_iter_hot()
zip_strict_mismatch_hot()
zip_raising_next_hot()


import itertools


class ZipNextOverride(zip):
    def __next__(self):
        return 99


class MapNextOverride(map):
    def __next__(self):
        return 99


class FilterNextOverride(filter):
    def __next__(self):
        return 99


class RepeatNextOverride(itertools.repeat):
    def __next__(self):
        return 99


def zsub_once():
    z = ZipNextOverride([1, 2, 3])
    assert [next(z) for _ in range(3)] == [99, 99, 99]
    assert next(iter(ZipNextOverride([1]))) == 99
    m = MapNextOverride(lambda x: x, [1, 2, 3])
    assert [next(m) for _ in range(3)] == [99, 99, 99]
    f = FilterNextOverride(lambda x: True, [1, 2, 3])
    assert [next(f) for _ in range(3)] == [99, 99, 99]
    r = RepeatNextOverride(1)
    assert [next(r) for _ in range(3)] == [99, 99, 99]


def zsub_hot():
    for _ in range(3000):
        z = ZipNextOverride([1, 2, 3])
        assert [next(z) for _ in range(3)] == [99, 99, 99]
        m = MapNextOverride(lambda x: x, [1, 2, 3])
        assert [next(m) for _ in range(3)] == [99, 99, 99]
        f = FilterNextOverride(lambda x: True, [1, 2, 3])
        assert [next(f) for _ in range(3)] == [99, 99, 99]
        r = RepeatNextOverride(1)
        assert next(r) == 99


zsub_once()
zsub_hot()


# Hot `list(deque)` of ascii after TestBasic + copy_pickle compiles an
# Empty+deque Integer/Float entry. Guard-failure `ContinueRunningNormally`
# must re-enter the list_extend portal (`warmspot.py handle_jitexception`
# `portal_ptr`) so remaining items are not skip-duplicated as
# `['1','3','3']`.
from collections import deque

try:
    from test.test_deque import TestBasic, TestSubclass
except ImportError:
    TestBasic = None

if TestBasic is not None:
    _tb = TestBasic()
    for _m in [
        "test_index_bug_24913",
        "test_init",
        "test_insert",
        "test_insert_bug_26194",
        "test_iterator_pickle",
        "test_len",
        "test_long_steadystate_queue_popleft",
        "test_long_steadystate_queue_popright",
        "test_maxlen",
        "test_maxlen_attribute",
        "test_maxlen_zero",
        "test_mul",
        "test_pickle",
        "test_pickle_recursive",
        "test_remove",
        "test_repr",
        "test_reverse",
        "test_reversed",
    ]:
        getattr(_tb, _m)()
    TestSubclass().test_copy_pickle()
    _got = list(deque("123"))
    assert _got == ["1", "2", "3"], _got
    _d = deque("ghi")
    _d.append("j")
    _d.appendleft("f")
    _d.pop()
    _d.popleft()
    _got = list(_d)
    assert _got == ["g", "h", "i"], _got

print("OK")
