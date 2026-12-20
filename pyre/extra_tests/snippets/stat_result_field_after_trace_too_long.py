# pyre-check: gate=1
# After a TraceTooLong forward blackhole resume, `os.stat(...).st_mode`
# must still be the integer structseq field.
try:
    import pypyjit

    pypyjit.set_param("trace_limit=70,threshold=1,function_threshold=1")
except ImportError:
    pass

import os

st = os.stat(__file__)
assert isinstance(st.st_mode, int)
assert st.st_mode == os.stat(__file__)[0]
