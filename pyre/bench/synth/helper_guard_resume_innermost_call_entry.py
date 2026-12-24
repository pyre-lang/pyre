# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=entry-bridge:isfunction
# pyre-check: requires-modules=_tokenize
# A guard inside a looked-inside helper must not resume its Python caller
# as a dest-cleared after-CALL leftover.
import pypyjit

pypyjit.set_param("threshold=-1,function_threshold=100")
from unittest.mock import create_autospec

N = 40


class A:
    def a(self):
        pass

    foo = "foo bar baz"
    bar = foo


A.B = A


def hot(n):
    for i in range(n):
        mock = create_autospec(A)
        mock()
        mock.a()
        assert mock.a.call_count == 1, (i, mock.a.call_count)
        mock.B.a()
        mock.foo.lower()


hot(N)
print("PASS")
