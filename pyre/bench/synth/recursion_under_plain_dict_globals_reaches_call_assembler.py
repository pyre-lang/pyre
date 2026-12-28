# pyre-check: max-pypy-ratio=12
#
# Floor is 12 / 4 = 3x. The name lookup passes the name's own `STR` to the
# dict strategy, which takes the run from 5.2G to 3.15G instructions. CI
# measured dynasm 4.7x (ubuntu) and 7.1x (windows) and cranelift 6.5x with
# that; local macOS arm64 dynasm is 3.9x.
# Before the recursive call folded to CALL_ASSEMBLER here, the same workload
# ran about 8x slower than that, past this ceiling.
#
# A self-recursive function defined and driven in code executed with a
# plain `{}` as globals.  Its `LOAD_GLOBAL` cannot fold to a constant, so
# the walker runs the globals lookup as a residual; an executed residual
# earlier in the body must not stop the recursive call at the inline bound
# from becoming a `CALL_ASSEMBLER`.
#
# Without that, every recursive call past the bound re-entered the portal
# through a residual call, ~60x slower than the same code under a module
# dict.
SRC = '''
def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

total = 0
for i in range(30):
    total += fib(i)
'''


def main():
    g = {}
    exec(compile(SRC, "<fib>", "exec"), g)
    print(g["total"])


main()
