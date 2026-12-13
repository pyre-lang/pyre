# CPython-suite gap: test_sys_settrace does not require an exception event
# on every iteration after this interpreter's generated dispatch compiles.
# parity-tests reason: a caught opcode error must execute the traced
# handle_operation_error attach-tb preamble on every hot-loop iteration.
import sys

events = []

def tracer(frame, event, arg):
    if frame.f_code is target.__code__ and event == "exception":
        events.append((arg[0], frame.f_lineno))
    return tracer

def target(n):
    caught = 0
    sys.settrace(tracer)
    sys._getframe().f_trace = tracer
    try:
        for _ in range(n):
            try:
                1 // 0
            except ZeroDivisionError:
                caught += 1
    finally:
        sys.settrace(None)
    return caught

assert target(4000) == 4000
assert len(events) == 4000, len(events)
assert all(kind is ZeroDivisionError for kind, _ in events)
assert {line for _, line in events} == {target.__code__.co_firstlineno + 7}
print("OK")
