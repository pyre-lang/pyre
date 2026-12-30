# CPython-suite gap: no test pins UnpicklingError messages for empty-stack STOP, MARK, POP, SETITEMS and DICT, or FROZENSET element TypeError/NameError
# parity-tests reason: stack underflow, missing MARK, odd-count SETITEMS/DICT, and FROZENSET element errors use the v3.15.0 messages
# pyre-check: pypy-diverges[AssertionError]: PyPy's messages differ
import gc
import io
import _pickle


class H:
    def __hash__(self):
        raise NameError("h")


class E:
    def __hash__(self):
        return 1

    def __eq__(self, other):
        raise NameError("e")


def raises(data, msg, exc=_pickle.UnpicklingError):
    try:
        _pickle.loads(data)
    except exc as e:
        assert str(e) == msg, str(e)
        return
    assert False, "did not raise"


for data, msg in (
    (b"(N}u.", "unpickling stack underflow"),
    (b"}(Nu.", "odd number of items for SETITEMS"),
    (b"(NNNd.", "odd number of items for DICT"),
    (b"Ne.", "could not find MARK"),
    (b"1.", "could not find MARK"),
    (b"0.", "unpickling stack underflow"),
    (b"2.", "unpickling stack underflow"),
    (b"N\x86.", "unpickling stack underflow"),
    (b"(\x90.", "unpickling stack underflow"),
    (b"N(\x94.", "unexpected MARK found"),
    (b"N(.", "unexpected MARK found"),
    (b".", "unpickling stack underflow"),
):
    raises(data, msg)

assert _pickle.loads(b"N(0.") is None
assert _pickle.loads(b"\x8f(\x90.") == set()
assert _pickle.loads(b"(\x91.") == frozenset()
assert _pickle.loads(b"}(u.") == {}

raises(
    b"(]\x91.",
    "cannot use 'list' as a set element (unhashable type: 'list')",
    TypeError,
)
raises(b"(c__main__\nH\n)\x81\x91.", "h", NameError)
raises(b"(c__main__\nE\n)\x81c__main__\nE\n)\x81\x91.", "e", NameError)
assert _pickle.loads(b"(K\x01K\x01\x91.") == frozenset((1,))

x = []
o = {
    "a": [1, (2, 3, 4, 5), {6, 7}, frozenset((8,))],
    "b": [x, x],
    "c": {i: [i] * 3 for i in range(1500)},
}
for p in range(6):
    r = _pickle.loads(_pickle.dumps(o, p))
    assert r == o
    assert r["b"][0] is r["b"][1]

u = _pickle.Unpickler(io.BytesIO(b"N."))
assert isinstance(gc.get_referents(u), list)
u.load()
assert isinstance(gc.get_referents(u), list)

print("OK")
