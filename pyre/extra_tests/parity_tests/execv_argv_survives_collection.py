# CPython-suite gap: `test_os` passes no path-like object followed by new
# strings to `execv`.
# parity-tests reason: `__fspath__` allocates and can collect, which moves the
# strings of the argument list that are not converted yet.
# parity-env: PYPY_GC_NURSERY=262144
import os


class Path:
    def __fspath__(self):
        return "".join(["p", str(len([0] * 300))])


path = Path()
for i in range(400):
    argv = []
    for k in range(40 + i % 40):
        argv.append(path)
        argv.append("".join(["a", str(k)]))
    try:
        os.execv("/nonexistent/program", argv)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("execv returned")

print("OK")
