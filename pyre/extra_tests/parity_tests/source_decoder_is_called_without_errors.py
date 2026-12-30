# CPython-suite gap: no test registers a source decoder that takes only the object
# parity-tests reason: a coding cookie's decoder is called without errors; passing "strict" breaks a one-argument decoder
import codecs

lengths = []


def decode(*args):
    lengths.append(len(args))
    return (bytes(args[0]).decode("utf-8"), len(args[0]))


def encode(x):
    return (x.encode("utf-8"), len(x))


def search(name):
    if name == "zzsrcdec":
        return codecs.CodecInfo(encode, decode, name=name)
    return None


codecs.register(search)

ns = {}
exec(compile(b"# coding: zzsrcdec\nx = 1\n", "f", "exec"), ns)
assert ns["x"] == 1
assert lengths
assert all(n == 1 for n in lengths)
print("OK")
