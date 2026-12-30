# pyre-check: pypy-diverges[ModuleNotFoundError]: calls _suggestions, an extension module that PyPy does not have
# CPython-suite gap: `test_traceback` calls `_generate_suggestions` too rarely
# for a collection to fall inside the call.
# parity-tests reason: copying the candidates allocates an array, and that
# allocation can move the wrong name, which is a new string. The length of the
# list changes so that the nursery fills at different points of the call.
import _suggestions

names = ["candidate_number_%d" % i for i in range(700)]
lists = [names[:n] for n in range(100, 700, 7)]

for i in range(4000):
    wrong_name = "".join(["x", str(i)])
    result = _suggestions._generate_suggestions(lists[i % len(lists)], wrong_name)
    assert result is None, (wrong_name, result)

print("OK")
