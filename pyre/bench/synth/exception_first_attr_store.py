# First store of a new attribute on a fresh exception instance
# (`interp_exceptions.py` `getdict` / `mapdict.py` `make_instance_dict`):
# a Python `__init__` that does `self.x = x` below the builtin `__new__`,
# and the same store after `raise` / `except`.
#
# No loop here has a bridge.


class A(ValueError):
    def __init__(self, x):
        self.x = x


def store_init(n):
    t = 0
    for i in range(n):
        t += A(i).x
    return t


def raise_attr(n):
    t = 0
    for i in range(n):
        try:
            raise A(i)
        except A as e:
            t += e.x
    return t


N = 200000
print(store_init(N), raise_attr(N))
