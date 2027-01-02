# pyre-check: platforms=linux
# pyre-check: requires-modules=_socket
# pyre-check: pypy-diverges[AttributeError]: PyPy's _socket lacks VMADDR_CID_LOCAL.
# CPython-suite gap: BasicVSOCKTest doubles the default buffer sizes, which
# fit in a C int, and checks the constants only if the kernel allows VSOCK.
# parity-tests reason: sock_setsockopt accepts a 64-bit __index__ value and
# sock_getsockopt returns an unsigned integer even above the signed range.
import socket

assert socket.VMADDR_CID_LOCAL == 1


class Limit:
    def __index__(self):
        return (1 << 63) + 17


class AnyCID:
    def __index__(self):
        return socket.VMADDR_CID_ANY


try:
    sock = socket.socket(socket.AF_VSOCK, socket.SOCK_STREAM)
except OSError:
    # Linux can expose the constants without a usable VSOCK transport.
    pass
else:
    with sock:
        # ThreadedVSOCKSocketStreamTest skips WSL. Binding the wildcard
        # exercises both address conversions without a loopback transport.
        sock.bind((AnyCID(), socket.VMADDR_PORT_ANY))
        cid, port = sock.getsockname()
        assert cid == socket.VMADDR_CID_ANY
        assert 0 <= port < socket.VMADDR_PORT_ANY
        level = socket.AF_VSOCK
        option = socket.SO_VM_SOCKETS_BUFFER_MAX_SIZE
        sock.setsockopt(level, option, Limit())
        assert sock.getsockopt(level, option) == (1 << 63) + 17
        try:
            sock.getsockopt(level, option, 8)
        except OSError as exc:
            assert str(exc) == "getsockopt string buffer not allowed"
        else:
            raise AssertionError("VSOCK accepted a string buffer")
        try:
            sock.setsockopt(level, option, b"bytes")
        except TypeError as exc:
            assert str(exc) == "setsockopt() argument 3 for AF_VSOCK must be an int (got bytes)"
        else:
            raise AssertionError("VSOCK accepted bytes")

print("OK")
