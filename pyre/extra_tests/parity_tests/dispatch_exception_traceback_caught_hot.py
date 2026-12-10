# CPython-suite gap: traceback tests do not require catches after a
# generated dispatch loop compiles or its caught CALL bridge runs.
# parity-tests reason: the caught frame must attach exactly once after
# replacing synthetic traceback compensation with the traced preamble.

def direct(n):
    for i in range(n):
        try:
            raise ValueError(i)
        except ValueError as exc:
            tb = exc.__traceback__
            assert tb is not None
            assert tb.tb_frame.f_code is direct.__code__
            assert tb.tb_lineno == direct.__code__.co_firstlineno + 3
            assert tb.tb_next is None

def leaf(i):
    raise LookupError(i)

def caller(n):
    for i in range(n):
        try:
            leaf(i)
        except LookupError as exc:
            tb = exc.__traceback__
            assert tb is not None
            assert tb.tb_frame.f_code is caller.__code__
            assert tb.tb_lineno == caller.__code__.co_firstlineno + 3
            tb = tb.tb_next
            assert tb is not None
            assert tb.tb_frame.f_code is leaf.__code__
            assert tb.tb_lineno == leaf.__code__.co_firstlineno + 1
            assert tb.tb_next is None

direct(4000)
caller(4000)
print("OK")
