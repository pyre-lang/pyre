# Lookup of type(callable).__call__ through call_args, including the
# arity-1 call_function_1 path used by filter/map and exception constructors.
# Cold then hot (>= 3000 iterations). Deterministic.
N = 3000


class MetaCall(type):
    def __call__(cls, x):
        return ("meta", cls.__name__, x)


class C(metaclass=MetaCall):
    pass


import enum


class Color(enum.Enum):
    RED = 1
    BLUE = 2


class ExcMeta(type):
    def __call__(cls, *args):
        inst = type.__call__(cls, *args)
        return inst


class MetaErr(Exception, metaclass=ExcMeta):
    pass


class Callable:
    def __call__(self, x):
        return x + 1


class NotCallable:
    pass


class HasStaticCall:
    @staticmethod
    def __call__(x):
        return ("static", x)


class Plain:
    def __init__(self, a=0, b=0):
        self.a = a
        self.b = b


class KwMeta(type):
    def __call__(cls, *args, **kw):
        return ("kwmeta", args, tuple(sorted(kw.items())))


class KwC(metaclass=KwMeta):
    pass


def is_even(x):
    return x % 2 == 0


print("meta", C(7))
print("meta-filter", list(filter(C, range(4))))
print("filter-even", sum(filter(is_even, range(N))))
print("meta-hot", len(list(map(C, range(N)))))

print("enum", Color(1) is Color.RED, Color(1).name)
print("enum-hot", sum(1 for i in range(N) if Color(1) is Color.RED))
print("enum-map", [m.name for m in map(Color, (1, 2))])

try:
    raise MetaErr("msg")
except MetaErr as e:
    print("raise", type(e).__name__, e.args)

zdiv = 0
last = None
for _ in range(N):
    try:
        1 // 0
    except ZeroDivisionError as e:
        zdiv += 1
        last = (type(e).__name__, e.args)
# `1 // 0` args text differs across oracles; print the type and that
# args is a one-str tuple whose text names zero.
print(
    "zdiv",
    zdiv,
    last[0],
    tuple(
        "zero" if isinstance(a, str) and a.endswith("zero") else a
        for a in last[1]
    ),
)

obj = Callable()
print("inst", obj(7))
print("inst-hot", sum(obj(1) for _ in range(N)))

inst_only = NotCallable()
inst_only.__call__ = lambda x: x
try:
    inst_only(1)
    print("inst-dict ok")
except TypeError as e:
    print("inst-dict", type(e).__name__)

print("static", HasStaticCall()(9))

p = Plain(a=1, b=2)
print("plain", p.a, p.b)
print("kwmeta", KwC(x=1, b=2))
