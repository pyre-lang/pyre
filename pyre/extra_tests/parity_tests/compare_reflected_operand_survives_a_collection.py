# CPython-suite gap: test_collections.validate_comparison reaches this only
# when a collection happens to land between the forward and reflected
# comparison calls.
# parity-tests reason: `_make_comparison_impl` / `_invoke_comparison` run the
# forward comparison then the reflected one.  The first call is arbitrary
# Python and can collect, so both operands and both resolved methods must
# travel through roots the collector forwards (`gctransform/shadowstack.py`
# `push_roots`/`pop_roots`) rather than addresses the second call reads
# afterwards.  A function born in a class body inside a function is
# nursery-allocated and moves too.
# parity-env: PYPY_GC_NURSERY=128k
# pyre-check: pypy-diverges[AssertionError]: pins 3.15 looking up the second comparison dunder after the first call returns NotImplemented; pypy3's _make_comparison_impl retrieves both before either call

"""A reflected comparison operand must survive a collection in the forward call.

`collections.abc.Set` comparison returns NotImplemented, so the other
operand's reflected method runs next.  Junk allocation in the loop fills
the nursery so that first call collects.
"""

import operator
from collections.abc import Set


def validate_comparison(instance):
    ops = ["lt", "gt", "le", "ge", "ne", "or", "and", "xor", "sub"]
    operators = {}
    for op in ops:
        name = "__" + op + "__"
        operators[name] = getattr(operator, name)

    class Other:
        def __init__(self):
            self.right_side = False

        def __eq__(self, other):
            self.right_side = True
            return True

        __lt__ = __eq__
        __gt__ = __eq__
        __le__ = __eq__
        __ge__ = __eq__
        __ne__ = __eq__
        __ror__ = __eq__
        __rand__ = __eq__
        __rxor__ = __eq__
        __rsub__ = __eq__

    for name, op in operators.items():
        if not hasattr(instance, name):
            continue
        other = Other()
        op(instance, other)
        assert other.right_side, name


class MySet(Set):
    def __contains__(self, x):
        return False

    def __len__(self):
        return 0

    def __iter__(self):
        return iter([])


n = 400
junk = []
for i in range(n):
    junk.append([i] * (i % 7))
    if len(junk) > 50:
        junk = []
    validate_comparison(MySet())


# A proper subtype's reflected method has priority even when it is not a
# plain function (a staticmethod, classmethod, or custom descriptor).
class A:
    def __lt__(self, other):
        return 'left'


class B(A):
    pass


B.__gt__ = staticmethod(lambda other: 'right')
assert (A() < B()) == 'right'


def _cmp_result(fn):
    try:
        return fn()
    except TypeError as e:
        return ("TypeError", str(e))


# Plain-function path: forward `__lt__` / `__eq__` mutates the reflected
# dunder and returns NotImplemented.  The second implementation is looked
# up after that call.
class BPlainDel:
    def __gt__(self, other):
        return "right-gt"


class APlainDel:
    def __lt__(self, other):
        del BPlainDel.__gt__
        return NotImplemented


assert _cmp_result(lambda: APlainDel() < BPlainDel()) == (
    "TypeError",
    "'<' not supported between instances of 'APlainDel' and 'BPlainDel'",
)


class BPlainRe:
    def __gt__(self, other):
        return "old-gt"


class APlainRe:
    def __lt__(self, other):
        BPlainRe.__gt__ = lambda self, other: "new-gt"
        return NotImplemented


assert (APlainRe() < BPlainRe()) == "new-gt"


class BPlainEqDel:
    def __eq__(self, other):
        return "right-eq"


class APlainEqDel:
    def __eq__(self, other):
        del BPlainEqDel.__eq__
        return NotImplemented


assert (APlainEqDel() == BPlainEqDel()) is False


class BPlainEqRe:
    def __eq__(self, other):
        return "old-eq"


class APlainEqRe:
    def __eq__(self, other):
        BPlainEqRe.__eq__ = lambda self, other: "new-eq"
        return NotImplemented


assert (APlainEqRe() == BPlainEqRe()) == "new-eq"


# (a) non-plain forward descriptor: staticmethod and callable instance.
class BSmDel:
    def __gt__(self, other):
        return "right-gt"


class ASmDel:
    @staticmethod
    def __lt__(other):
        del BSmDel.__gt__
        return NotImplemented


assert _cmp_result(lambda: ASmDel() < BSmDel()) == (
    "TypeError",
    "'<' not supported between instances of 'ASmDel' and 'BSmDel'",
)


class BSmRe:
    def __gt__(self, other):
        return "old-gt"


class ASmRe:
    @staticmethod
    def __lt__(other):
        BSmRe.__gt__ = lambda self, other: "new-gt"
        return NotImplemented


assert (ASmRe() < BSmRe()) == "new-gt"


class BCiDel:
    def __gt__(self, other):
        return "right-gt"


class _LtDel:
    def __call__(self, other):
        del BCiDel.__gt__
        return NotImplemented


class ACiDel:
    __lt__ = _LtDel()


assert _cmp_result(lambda: ACiDel() < BCiDel()) == (
    "TypeError",
    "'<' not supported between instances of 'ACiDel' and 'BCiDel'",
)


class BCiRe:
    def __gt__(self, other):
        return "old-gt"


class _LtRe:
    def __call__(self, other):
        BCiRe.__gt__ = lambda self, other: "new-gt"
        return NotImplemented


class ACiRe:
    __lt__ = _LtRe()


assert (ACiRe() < BCiRe()) == "new-gt"


class BEqDel:
    def __eq__(self, other):
        return "right-eq"


class AEqDel:
    @staticmethod
    def __eq__(other):
        del BEqDel.__eq__
        return NotImplemented


assert (AEqDel() == BEqDel()) is False


class BEqRe:
    def __eq__(self, other):
        return "old-eq"


class AEqRe:
    @staticmethod
    def __eq__(other):
        BEqRe.__eq__ = lambda self, other: "new-eq"
        return NotImplemented


assert (AEqRe() == BEqRe()) == "new-eq"


# (b) proper-subclass right operand: reflected method runs first and
# mutates the left type's forward dunder.
class ASubDel:
    def __lt__(self, other):
        return "left-lt"


class BSubDel(ASubDel):
    def __gt__(self, other):
        del ASubDel.__lt__
        return NotImplemented


assert _cmp_result(lambda: ASubDel() < BSubDel()) == (
    "TypeError",
    "'<' not supported between instances of 'ASubDel' and 'BSubDel'",
)


class ASubRe:
    def __lt__(self, other):
        return "left-lt"


class BSubRe(ASubRe):
    def __gt__(self, other):
        ASubRe.__lt__ = lambda self, other: "new-lt"
        return NotImplemented


assert (ASubRe() < BSubRe()) == "new-lt"


class ASubSm:
    def __lt__(self, other):
        return "left-lt"


class BSubSm(ASubSm):
    @staticmethod
    def __gt__(other):
        del ASubSm.__lt__
        return NotImplemented


assert _cmp_result(lambda: ASubSm() < BSubSm()) == (
    "TypeError",
    "'<' not supported between instances of 'ASubSm' and 'BSubSm'",
)


class ASubEqDel:
    def __eq__(self, other):
        return "left-eq"


class BSubEqDel(ASubEqDel):
    def __eq__(self, other):
        del ASubEqDel.__eq__
        return NotImplemented


assert (ASubEqDel() == BSubEqDel()) is False


class ASubEqRe:
    def __eq__(self, other):
        return "left-eq"


class BSubEqRe(ASubEqRe):
    def __eq__(self, other):
        ASubEqRe.__eq__ = lambda self, other: "new-eq"
        return NotImplemented


assert (ASubEqRe() == BSubEqRe()) == "new-eq"


# (c) builtin-layout subclass operands.
class JIntDel(int):
    def __gt__(self, other):
        return "right-gt"


class IIntDel(int):
    def __lt__(self, other):
        del JIntDel.__gt__
        return NotImplemented


assert (IIntDel(5) < JIntDel(3)) is False


class JIntRe(int):
    def __gt__(self, other):
        return "old-gt"


class IIntRe(int):
    def __lt__(self, other):
        JIntRe.__gt__ = lambda self, other: "new-gt"
        return NotImplemented


assert (IIntRe(5) < JIntRe(3)) == "new-gt"


class JIntSmDel(int):
    def __gt__(self, other):
        return "right-gt"


class IIntSmDel(int):
    @staticmethod
    def __lt__(other):
        del JIntSmDel.__gt__
        return NotImplemented


assert (IIntSmDel(5) < JIntSmDel(3)) is False


class JIntSmRe(int):
    def __gt__(self, other):
        return "old-gt"


class IIntSmRe(int):
    @staticmethod
    def __lt__(other):
        JIntSmRe.__gt__ = lambda self, other: "new-gt"
        return NotImplemented


assert (IIntSmRe(5) < JIntSmRe(3)) == "new-gt"


class ISubIntDel(int):
    def __lt__(self, other):
        return "left-lt"


class JSubIntDel(ISubIntDel):
    def __gt__(self, other):
        del ISubIntDel.__lt__
        return NotImplemented


assert (ISubIntDel(5) < JSubIntDel(3)) is False


class ISubIntRe(int):
    def __lt__(self, other):
        return "left-lt"


class JSubIntRe(ISubIntRe):
    def __gt__(self, other):
        ISubIntRe.__lt__ = lambda self, other: "new-lt"
        return NotImplemented


assert (ISubIntRe(5) < JSubIntRe(3)) == "new-lt"


# Descriptor path: `__get__` mutates the reflected dunder and raises
# AttributeError, which counts as NotImplemented.  Any other exception
# propagates.
def _failing_binding(exc, mutate):
    class Reflected:
        def __gt__(self, other):
            return "right-gt"

    class Binding:
        def __get__(self, obj, owner=None):
            mutate(Reflected)
            raise exc("bind")

    class Forward:
        __lt__ = Binding()

    return Forward() < Reflected()


def _rebind_gt(cls):
    cls.__gt__ = lambda self, other: "new-gt"


def _delete_gt(cls):
    del cls.__gt__


assert _failing_binding(AttributeError, _rebind_gt) == "new-gt"
assert _cmp_result(lambda: _failing_binding(AttributeError, _delete_gt)) == (
    "TypeError",
    "'<' not supported between instances of 'Forward' and 'Reflected'",
)
try:
    _failing_binding(ValueError, _rebind_gt)
except ValueError as e:
    assert str(e) == "bind"
else:
    raise AssertionError("ValueError from the binding was swallowed")


# 3000-iteration variants so the JIT path runs.
class BLoopPlain:
    def __gt__(self, other):
        return "right-gt"


_saved_gt_plain = BLoopPlain.__gt__


class ALoopPlain:
    def __lt__(self, other):
        del BLoopPlain.__gt__
        return NotImplemented


class BLoopSm:
    def __gt__(self, other):
        return "right-gt"


_saved_gt_sm = BLoopSm.__gt__


class ALoopSm:
    @staticmethod
    def __lt__(other):
        del BLoopSm.__gt__
        return NotImplemented


class ALoopSub:
    def __lt__(self, other):
        return "left-lt"


_saved_lt_sub = ALoopSub.__lt__


class BLoopSub(ALoopSub):
    def __gt__(self, other):
        ALoopSub.__lt__ = lambda self, other: "new-lt"
        return NotImplemented


class ILoopInt(int):
    def __lt__(self, other):
        return "left-lt"


_saved_lt_int = ILoopInt.__lt__


class JLoopInt(ILoopInt):
    def __gt__(self, other):
        del ILoopInt.__lt__
        return NotImplemented


for i in range(3000):
    BLoopPlain.__gt__ = _saved_gt_plain
    assert _cmp_result(lambda: ALoopPlain() < BLoopPlain()) == (
        "TypeError",
        "'<' not supported between instances of 'ALoopPlain' and 'BLoopPlain'",
    )
    BLoopSm.__gt__ = _saved_gt_sm
    assert _cmp_result(lambda: ALoopSm() < BLoopSm()) == (
        "TypeError",
        "'<' not supported between instances of 'ALoopSm' and 'BLoopSm'",
    )
    ALoopSub.__lt__ = _saved_lt_sub
    assert (ALoopSub() < BLoopSub()) == "new-lt"
    ILoopInt.__lt__ = _saved_lt_int
    assert (ILoopInt(5) < JLoopInt(3)) is False

print("OK")
