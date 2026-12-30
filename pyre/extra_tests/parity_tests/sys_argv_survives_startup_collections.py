# CPython-suite gap: no suite test starts an interpreter that collects during
# argv setup.
# parity-tests reason: the decoded arguments and the pending list must be
# rooted until `sys` takes them.

import os
import subprocess
import sys

args = ["arg%05d" % i for i in range(3000)]
env = os.environ.copy()
env["PYPY_GC_NURSERY"] = "1"
env["PYPY_GC_NURSERY_DEBUG"] = "1"
done = subprocess.run(
    [
        sys.executable,
        "-c",
        "import sys; print(len(sys.argv)); print(sys.argv[1:] == ['arg%05d' % i for i in range(3000)])",
        *args,
    ],
    env=env,
    capture_output=True,
    text=True,
)
assert done.returncode == 0, (done.returncode, done.stderr)
assert done.stdout.split() == ["3001", "True"]
print("OK")
