# A new instance of a builtin subclass starts with its type's terminator as
# the map (`mapdict.py` `user_setup`).  Storing an attribute the class also
# defines guards on that map, so an allocator that leaves the map for the store
# to fill compiles a loop whose guard fails on every iteration.
#
# No loop here has a bridge.
import weakref


class Str(str):
    a = "class"


class Bytes(bytes):
    a = "class"


class ByteArray(bytearray):
    a = "class"


class List(list):
    a = "class"


class Tuple(tuple):
    a = "class"


class Set(set):
    a = "class"


class FrozenSet(frozenset):
    a = "class"


class Ref(weakref.ref):
    a = "class"


class Target:
    pass


def store(n, cls, arg):
    total = 0
    for i in range(n):
        obj = cls(arg)
        obj.a = "s"
        obj.b = i
        total += len(obj.a) + obj.b
    return total


TEMPLATE = store.__code__
target = Target()
for cls, arg in (
    (Str, "ab"),
    (Bytes, b"ab"),
    (ByteArray, b"ab"),
    (List, (1, 2)),
    (Tuple, (1, 2)),
    (Set, (1, 2)),
    (FrozenSet, (1, 2)),
    (Ref, target),
):
    # One code object per class: each loop sees one class only.
    code = TEMPLATE.replace(co_name="store_" + cls.__name__)
    print(cls.__name__, type(store)(code, globals())(20000, cls, arg))
