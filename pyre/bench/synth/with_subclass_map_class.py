# pyre-check: max-pypy-ratio=100
# LOAD_SPECIAL `__enter__`/`__exit__` and LOAD_ATTR method lookup on a user
# instance must pin the map (`mapdict.py BaseUserClassMapdict.getclass` /
# `MapdictStorageMixin._get_mapdict_map`). GuardClass alone is the shared
# `INSTANCE_USER_TYPE` payload and would reuse the wrong constant descriptor
# across subclasses. Exact output is the checksum of which methods ran.
try:
    import pypyjit

    pypyjit.set_param("threshold=20,function_threshold=20")
except ImportError:
    pass

WARM = 64
N = 72000


class A:
    def __enter__(self):
        self.n = 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.n += 10
        return False


class B:
    def __enter__(self):
        self.n = 2
        return self

    def __exit__(self, exc_type, exc, tb):
        self.n += 20
        return False


def alternating_with(a, b, n):
    total = 0
    i = 0
    while i < WARM:
        with a:
            pass
        total += a.n
        i += 1
    i = 0
    while i < n:
        x = a if (i & 1) == 0 else b
        with x:
            pass
        total += x.n
        i += 1
    return total


def class_reassign_with(x, n):
    total = 0
    i = 0
    while i < n:
        with x:
            pass
        total += x.n
        x.__class__ = B if x.__class__ is A else A
        i += 1
    return total


class DA:
    def m(self):
        return 3


class DB:
    def m(self):
        return 4


def _devolve(obj):
    i = 0
    while i < 90:
        setattr(obj, "a%d" % i, i)
        i += 1


def devolved_load_attr(a, b, n):
    total = 0
    i = 0
    while i < n:
        obj = a if (i & 1) == 0 else b
        total += obj.m()
        i += 1
    return total


# `must_compile` keys a failing ref GUARD_VALUE by the object's address
# (compile.py `lltype.cast_ptr_to_int`). Create the receivers and their maps
# first and fill the nursery, so a minor collection does not move them or the
# classes mid-warm-up and restart their counters at a point set by the startup
# allocation: without it, guard_failures reads up to 811 instead of 612 where
# the 4MB nursery fills inside a loop. `split` allocates outside any trace, and
# unlike `gc.collect` it is there in a build without `pyre-module`.
a, b, x = A(), B(), A()
for obj in (a, b, x):
    with obj:
        pass
x.__class__ = B
x.__class__ = A
da, db = DA(), DB()
_devolve(da)
_devolve(db)
("xy " * 200000).split()

print(
    alternating_with(a, b, N)
    + class_reassign_with(x, N)
    + devolved_load_attr(da, db, N)
)
