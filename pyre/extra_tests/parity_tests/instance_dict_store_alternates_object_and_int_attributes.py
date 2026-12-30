# CPython-suite gap: only test_uuid reaches this shape, through the attribute
# setters of `unittest.mock`, and it reports it as a wrong timestamp.
# parity-tests reason: one hot `self.__dict__[name] = value` writes both object
# and int attributes; the compiled store must keep testing which kind it has.


class M:
    def __init__(self):
        d = self.__dict__
        d["a"] = 7
        d["called"] = False
        d["args"] = None
        d["count"] = 0


def store(self, name, value):
    self.__dict__[name] = value


m = M()
for i in range(3000):
    store(m, "called", True)
    store(m, "args", (i,))
    store(m, "count", i)
    if m.a != 7 or m.count != i or m.called is not True:
        break
assert (i, m.a, m.called, m.args, m.count) == (2999, 7, True, (2999,), 2999)
print("OK")
