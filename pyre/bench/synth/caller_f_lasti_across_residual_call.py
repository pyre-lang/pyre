# pyre-check: selfcheck
# pyre-check: selfcheck-compiles=entry-bridge:refused_inline
# A caller's `f_lasti`, read from inside a callee the trace leaves RESIDUAL,
# names the `CALL` the caller is suspended at. The stored `last_instr` is a
# dispatch coordinate one word before the next instruction, which lies in the
# cache words of that `CALL`; `PyFrame::executing_instr` converts it.
#
# The read forces the caller, so every recording of `main` aborts
# (`vable_after_residual_call` -> `ABORT_ESCAPE`), 19 times here and on pypy3,
# and `main` stays interpreted. Only the callee is compiled.
import opcode
import sys

N = 20000


def refused_inline():
    acc = 0
    for _ in range(1):
        acc += 1
    return sys._getframe(1).f_lasti


def main():
    seen = {}
    for i in range(N):
        v = refused_inline()
        seen[v] = seen.get(v, 0) + 1
    offsets = sorted(seen)
    print("f_lasti values:", [(o, seen[o]) for o in offsets])
    if len(offsets) != 1:
        print(f"FAIL caller f_lasti diverged across the compile: {offsets}")
        return 1
    # Stability alone is not the property under guard: a regression that
    # consistently reports the WRONG opcode reads as one offset too.  The
    # reverted widening answered 42, the `LOAD_GLOBAL` that pushes
    # `refused_inline`, instead of the `CALL` that entered it.  So decode the
    # caller's own bytecode at the offset and require the CALL itself.
    #
    # `refused_inline()` is the only zero-argument call in `main`, so the
    # oparg pins WHICH call: `seen.get(v, 0)` is 2, `range`/`sorted` are 1.
    off = offsets[0]
    code = main.__code__.co_code
    op, oparg = code[off], code[off + 1]
    if op != opcode.opmap["CALL"] or oparg != 0:
        print(
            f"FAIL caller f_lasti {off} names {opcode.opname[op]} arg={oparg}, "
            "not the zero-argument CALL of refused_inline"
        )
        return 1
    print("PASS")
    return 0


sys.exit(main())
