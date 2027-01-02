# The list-extension driver contributes 201 failures. With setattr traced
# through the builtin gateway, main enters compiled code and its FOR_ITER
# exits once at index REPEAT, accounting for the last guard failure.
# pyre-check: max-pypy-ratio=4
# The measured reading stays under 4, so the ceiling is 4.
# At the 100 it was recorded with, the loop never reached the JIT --
# `loops_compiled=0` on every backend -- and pypy's side sat on the
# execution floor, so the gate compared startup. At 1600 the loop compiles
# and pypy's own execution is a measurement.
#
# `dir()` lists its names through the list_extend jitdriver
# (`_do_extend_from_iterable`).  Its greens are the strategy and the iterator
# type, so every list built from an iterator before this point -- interpreter
# startup included, which differs per platform -- advances the same counter,
# and the trace starts wherever the threshold-th item falls.  With the
# fixture's short `dir()` lists that position cycled through the list, and
# the loop and bridge counts cycled with it (3/1, 3/2 or 4/3 by how many
# items startup had already counted).  `W` below is long enough to reach the
# threshold in one call, so the trace is compiled from the middle of a plain
# ASCII-name list before the measured walks start.

import sys

W = type(sys)('w')
for _i in range(1500):
    setattr(W, 'w%d' % _i, 0)
dir(W)

S1 = '\udc81'            # lone surrogate name
S2 = '\udc84'            # another lone surrogate name


class C:
    pass


# The walks are repeated so the measured body is larger than the process
# startup floor; only the last round's answers are printed, so the output is
# identical to a single round.
REPEAT = 1600


def main():
    for _ in range(REPEAT):
        # Module global named by a lone surrogate appears in dir(module).
        setattr(sys, S1, 1)
        dm = dir(sys)
        mod_s1 = S1 in dm
        mod_argv = 'argv' in dm

        # Type attribute named by a surrogate appears in dir(type).
        setattr(C, S2, 3)
        dt = dir(C)
        type_s2 = S2 in dt

        # Instance attribute named by a surrogate appears in dir(instance),
        # alongside the surrogate name inherited from the type.
        c = C()
        setattr(c, S1, 4)
        dc = dir(c)
        inst_s1 = S1 in dc
        inst_s2 = S2 in dc

        # dir() output stays sorted with surrogate names present.
        type_sorted = dt == sorted(dt)

    print('mod_s1', mod_s1)
    print('mod_argv', mod_argv)
    print('type_s2', type_s2)
    print('inst_s1', inst_s1)
    print('inst_s2', inst_s2)
    print('type_sorted', type_sorted)


main()
