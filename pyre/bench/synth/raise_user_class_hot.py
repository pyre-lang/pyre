# pyre-check: skip-cpython
# `raise C` of a user exception class, without a call. The class call is part of
# the trace like any other call, so the instance stays virtual when the handler
# does not keep it. `accessor` reaches the same raise through a property whose
# body branches.
N = 60000000


class E(Exception):
    pass


class Subject:
    limit = 3

    @property
    def value(self):
        if self.limit > 2:
            raise E
        return self.limit


def raise_it():
    raise E


def same_frame(n):
    caught = 0
    for i in range(n):
        try:
            raise E
        except E:
            caught += 1
    return caught


def callee(n):
    caught = 0
    for i in range(n):
        try:
            raise_it()
        except Exception:
            caught += 1
    return caught


def accessor(n):
    subject = Subject()
    caught = 0
    for i in range(n):
        try:
            subject.value
        except E:
            caught += 1
    return caught


print(same_frame(N))
print(callee(N))
print(accessor(N))
