# pyre-check: max-pypy-ratio=14
# CI on 3b9ab41becc reads 5.3-9.2x on macos, 11.8x (dynasm) and 12.0x
# (cranelift) on ubuntu, 5.7x on windows; the earlier 31-39x cranelift
# readings (#2600) are gone. 14 is 15% over the slowest reading (12.0x).
"""Self-recursive CALL_ASSEMBLER exception unwind regression.

The raise happens while evaluating a tail call's accumulator argument.  It
must cross several suspended copies of the same JIT frame before the outer
handler sees it; the normal recursive-call return slot must never be consumed.
"""

MODULUS = 2_147_483_647


def check(value):
    if value == 0:
        raise ZeroDivisionError("self-recursive unwind")
    return (100 // value) % MODULUS


def recur(depth, accumulator):
    if depth <= 0:
        return accumulator
    return recur(depth - 1, (accumulator + check(depth - 2)) % MODULUS)


checksum = 0
for iteration in range(68_000):
    try:
        checksum = (checksum + recur(iteration % 8, 0)) % MODULUS
    except ZeroDivisionError:
        checksum = (checksum + 17) % MODULUS

print(checksum)
