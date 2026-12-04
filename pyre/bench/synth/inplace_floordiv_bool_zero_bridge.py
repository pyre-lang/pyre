# A bridge recorded after the warm-up loop must raise ZeroDivisionError for
# `acc //= False` and `acc %= False`; the nested `binary_value` call carries a
# `BinaryOperator` discriminant that must not be read as a compact BINARY tag.

def run_floordiv():
    acc = 0
    for i in range(3000):
        try:
            if i >= 2000:
                acc //= False
        except ZeroDivisionError:
            acc += 100
        acc += 1
    return acc


def run_mod():
    acc = 0
    for i in range(3000):
        try:
            if i >= 2000:
                acc %= False
        except ZeroDivisionError:
            acc += 100
        acc += 1
    return acc


print(run_floordiv(), run_mod())
