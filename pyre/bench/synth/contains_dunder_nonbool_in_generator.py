# A user `__contains__` returning a non-bool, inlined from a generator body
# driven from the caller's loop. The operator converts the result to a bool in
# the same trace, so `__contains__` never gets a trace of its own.

class Bag:
    def __init__(self, k):
        self.k = k
    def __contains__(self, x):
        return x % self.k

def gen(n):
    for i in range(n):
        yield (3 in Bag(i % 4 + 2))

def main():
    t = 0
    for v in gen(3000):
        t += v
    print(t)

main()
