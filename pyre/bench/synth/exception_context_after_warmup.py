# Implicit `__context__` after the loop has compiled: a raise with no handled
# exception leaves `__context__` None; the same raise inside `except` chains
# to the outer exception. `pyopcode.py handle_bytecode` records this via
# `operr.record_context` (`sys_exc_info`, then `chain_exceptions` only when a
# handled exception exists) in the catch landing.
#   A: warmup, then the call sits in `except KeyError as outer`
#   B: same, with the outer exception handled inside a generator
#   C: bare `raise` inside `except` keeps `__context__` None
# Deterministic. Prints one line per section.
N = 3000

log = []


def f(i):
    log.append(i)
    1 // 0


def section_a():
    none_count = 0
    outer_count = 0
    i = 0
    while i < N:
        try:
            f(i)
        except ZeroDivisionError as e:
            if e.__context__ is None:
                none_count += 1
        i += 1
    while i < N * 2:
        try:
            raise KeyError
        except KeyError as outer:
            try:
                f(i)
            except ZeroDivisionError as e:
                if e.__context__ is outer:
                    outer_count += 1
        i += 1
    print("A", len(log) == N * 2, none_count, outer_count)


def section_b():
    blog = []

    def fb(i):
        blog.append(i)
        1 // 0

    none_count = 0
    i = 0
    while i < N:
        try:
            fb(i)
        except ZeroDivisionError as e:
            if e.__context__ is None:
                none_count += 1
        i += 1

    def g():
        try:
            raise KeyError
        except KeyError as outer:
            yield
            n = N
            while n < N * 2:
                try:
                    fb(n)
                except ZeroDivisionError as e:
                    yield e.__context__ is outer
                n += 1

    gen = g()
    next(gen)
    outer_count = 0
    while True:
        try:
            if next(gen):
                outer_count += 1
        except StopIteration:
            break
    print("B", len(blog) == N * 2, none_count, outer_count)


def section_c():
    none_count = 0
    i = 0
    while i < N:
        try:
            try:
                raise ValueError
            except ValueError:
                raise
        except ValueError as e:
            if e.__context__ is None:
                none_count += 1
        i += 1
    print("C", none_count)


section_a()
section_b()
section_c()
