# Calling an exception class traces the builtin `__new__` of its layout and
# then `__init__` (`interp_exceptions.py` `descr_new_base_exception` and
# `descr_init`): a Python `__init__` below a builtin `__new__`, and the builtin
# `__init__` of the classes that have fields of their own.
#
# No loop here has a bridge.


class Quiet(Exception):
    def __init__(self, a):
        pass


class Forwards(ValueError):
    def __init__(self, a):
        super().__init__(a, 1)


class Stop(StopIteration):
    pass


class Imp(ImportError):
    pass


def quiet(n):
    t = 0
    for i in range(n):
        t += Quiet(i).args[0]
    return t


def forwards(n):
    t = 0
    for i in range(n):
        t += len(Forwards(i).args)
    return t


def stop(n):
    t = 0
    for i in range(n):
        t += StopIteration(i).value + Stop(i).value
    return t


def imp(n):
    t = 0
    for i in range(n):
        t += ImportError(i).msg + Imp(i).msg
    return t


def syntax(n):
    t = 0
    for i in range(n):
        t += SyntaxError(i).msg
    return t


N = 200000
print(quiet(N), forwards(N), stop(N), imp(N), syntax(N))
