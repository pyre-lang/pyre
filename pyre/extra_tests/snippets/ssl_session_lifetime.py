# pyre-check: gate=1
# pyre-check: requires-modules=_ssl
# PyPy _stdssl.SSLSession.__new__ retains ssl.ctx as self._ctx. A session
# must keep its Python context alive after the original connection is gone.
import ctypes
import gc
import mmap
import os
import select
import socket
import ssl
import sys
import tempfile
import threading
import time
import weakref

try:
    import resource
except ImportError:
    resource = None

CERT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "..", "..", "lib-python", "3", "test", "certdata", "keycert3.pem",
)


def session_and_context_ref(version):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    context.minimum_version = context.maximum_version = version
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(CERT)
    incoming, outgoing, peer_incoming, peer_outgoing = (
        ssl.MemoryBIO() for _ in range(4)
    )
    client = context.wrap_bio(incoming, outgoing, server_hostname="localhost")
    server = server_context.wrap_bio(peer_incoming, peer_outgoing, server_side=True)
    done = [False, False]
    for _ in range(32):
        for index, connection in enumerate((client, server)):
            try:
                connection.do_handshake()
                done[index] = True
            except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
                pass
        for output, target in ((outgoing, peer_incoming), (peer_outgoing, incoming)):
            data = output.read()
            if data:
                target.write(data)
        if all(done):
            return client.session, weakref.ref(context)
    raise AssertionError("handshake stalled")


for version in (ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3):
    session, context_ref = session_and_context_ref(version)
    assert session is not None
    gc.collect()
    gc.collect()
    assert context_ref() is not None
    assert session.time > 0 and session.timeout > 0
    del session
    gc.collect()
    gc.collect()
    assert context_ref() is None


def raised(function, *args):
    try:
        function(*args)
    except Exception as error:
        return type(error), str(error)
    raise AssertionError("no exception")


def contexts():
    client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client.check_hostname = False
    client.verify_mode = ssl.CERT_NONE
    client.maximum_version = ssl.TLSVersion.TLSv1_2
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(CERT)
    return client, server


def connections(client_context, server_context, client_owner=None):
    bios = [ssl.MemoryBIO() for _ in range(4)]
    client = client_context._wrap_bio(
        bios[0], bios[1], False, "localhost", owner=client_owner
    )
    server = server_context._wrap_bio(bios[2], bios[3], True, None)
    return client, server, bios


def handshake(client, server, bios):
    done = [False, False]
    for _ in range(32):
        for index, connection in enumerate((client, server)):
            try:
                connection.do_handshake()
                done[index] = True
            except (ssl.SSLWantReadError, ssl.SSLWantWriteError):
                pass
        for output, target in ((bios[1], bios[2]), (bios[3], bios[0])):
            data = output.read()
            if data:
                target.write(data)
        if all(done):
            return
    raise AssertionError("handshake stalled")


class Owner:
    pass


def set_owner(connection, value):
    connection.owner = value


def set_context(connection, value):
    connection.context = value


def set_session(connection, value):
    connection.session = value


client_context, server_context = contexts()
client, server, bios = connections(client_context, server_context)
assert client.owner is None
owner = Owner()
client.owner = owner
assert client.owner is owner
gc.collect()
assert weakref.getweakrefcount(owner) == 1
del owner
gc.collect()
assert client.owner is None
owner = Owner()
for value, name in ((3, "int"), (None, "NoneType")):
    client.owner = owner
    assert raised(set_owner, client, value) == (
        TypeError, f"cannot create weak reference to '{name}' object")
    assert client.owner is None
del owner


def wrap_bio(context, server_side, **kwargs):
    bios = [ssl.MemoryBIO() for _ in range(2)]
    return context._wrap_bio(*bios, server_side, None, **kwargs)


# Construction assigns the owner and then the session through the setters.
assert wrap_bio(client_context, False, owner=None, session=None).owner is None
for kwargs in ({"owner": 3}, {"owner": 3, "session": 3}):
    assert raised(lambda: wrap_bio(client_context, False, **kwargs)) == (
        TypeError, "cannot create weak reference to 'int' object")
assert raised(lambda: wrap_bio(client_context, False, session=3)) == (
    TypeError, "Value is not a SSLSession.")
error, _ = raised(lambda: wrap_bio(server_context, False, session=3))
assert error is ssl.SSLError
for value in (3, None):
    assert raised(set_context, client, value) == (
        TypeError, "The value must be a SSLContext")
    assert raised(set_session, client, value) == (
        TypeError, "Value is not a SSLSession.")

# Both contexts hand the callback the connection's owner, or the connection
# itself when nothing owns it.
seen = []
client_context._msg_callback = lambda connection, *_: seen.append(connection)
server_context.sni_callback = lambda connection, *_: seen.append(connection)
client, server, bios = connections(client_context, server_context)
handshake(client, server, bios)
assert client in seen and server in seen
assert all(connection in (client, server) for connection in seen)
session = client.session
assert raised(set_session, client, session) == (
    ValueError, "Cannot set session after handshake.")

seen.clear()
client, server, bios = connections(client_context, server_context)
owner, server_owner = Owner(), Owner()
client.owner, server.owner = owner, server_owner
client.session = session
handshake(client, server, bios)
assert owner in seen and server_owner in seen
assert all(connection in (owner, server_owner) for connection in seen)
assert client.session_reused

other, _, _ = connections(*contexts())
assert raised(set_session, other, session) == (
    ValueError, "Session refers to a different SSLContext.")
client_context._msg_callback = None

# The context check comes first, so the server connection shares the context.
both = ssl.SSLContext(ssl.PROTOCOL_TLS)
both.check_hostname = False
both.verify_mode = ssl.CERT_NONE
both.maximum_version = ssl.TLSVersion.TLSv1_2
both.load_cert_chain(CERT)
client, server, bios = connections(both, both)
handshake(client, server, bios)
_, server, _ = connections(both, both)
for assign in (
    lambda: set_session(server, client.session),
    lambda: wrap_bio(both, True, session=client.session),
):
    assert raised(assign) == (
        ValueError, "Cannot set session for server-side SSLSocket.")



class Exporter:
    """A buffer whose release collects and records what it can observe."""

    def __init__(self, observe):
        self.data = bytearray(b"payload")
        self.observe = observe
        self.released = []

    def __len__(self):
        return len(self.data)

    def __buffer__(self, flags):
        return memoryview(self.data)

    def __release_buffer__(self, view):
        view.release()
        gc.collect()
        self.released.append(self.observe())


# The buffer is released after the operation, whether it fails or not.
bios = [ssl.MemoryBIO() for _ in range(4)]
client = client_context._wrap_bio(bios[0], bios[1], False)
server = both._wrap_bio(bios[2], bios[3], True)
handshake(client, server, bios)
bios[1].read()
exporter = Exporter(lambda: bios[1].pending > 0)
assert client.write(exporter) == 7
assert exporter.released == [True]
bios[2].write(bios[1].read())
exporter = Exporter(server.pending)
assert server.read(3, exporter) == 3
assert exporter.data == b"payload" and exporter.released == [4]
exporter = Exporter(server.pending)
assert server.read(0, exporter) == 4
assert exporter.data == b"loadoad" and exporter.released == [0]
# A buffer inside a larger one keeps its place.
rows = ((ctypes.c_ubyte * 4) * 2)()
client.write(b"abcd")
bios[2].write(bios[1].read())
assert server.read(4, rows[1]) == 4
assert bytes(rows) == b"\0\0\0\0abcd"
# A read touches the plaintext it returns, however much it asks for.
client.write(b"abcd")
bios[2].write(bios[1].read())
if resource is not None:
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert server.read(1 << 30) == b"abcd"
    grown = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before
    assert grown < (1 << 29 if sys.platform == "darwin" else 1 << 19)
else:
    assert server.read(1 << 20) == b"abcd"
for arguments, expected in (
    ((), (TypeError, "_ssl._SSLSocket.read requires 1 to 2 arguments")),
    ((1, bytearray(1), 1), (TypeError, "_ssl._SSLSocket.read requires 1 to 2 arguments")),
    (("a",), (TypeError, "'str' object cannot be interpreted as an integer")),
    ((1 << 70,), (OverflowError, "Python int too large to convert to C ssize_t")),
    ((1, None), (TypeError, "read() argument 2 must be read-write bytes-like object, not None")),
    ((1, b"a"), (TypeError, "read() argument 2 must be read-write bytes-like object, not bytes")),
):
    assert raised(lambda: server.read(*arguments)) == expected
assert raised(server.write, "a") == (
    TypeError, "a bytes-like object is required, not 'str'")
# The size of the buffer stands in for a size that is not positive, and must fit
# in a C int.
with mmap.mmap(-1, 1 << 31) as large:
    assert raised(lambda: server.read(0, large)) == (
        OverflowError, "maximum length can't fit in a C 'int'")
# After the transport ends without a close_notify, a read of no bytes raises too.
bios[2].write_eof()
for arguments in ((1,), (0,), (1, bytearray())):
    assert raised(lambda: server.read(*arguments))[0] is ssl.SSLEOFError

# The socket argument is a real socket. A collected socket and a closed one
# are both gone.
for value, name in ((1, "int"), (None, "None"), (Owner(), "Owner")):
    assert raised(lambda: client_context._wrap_socket(value, False)) == (
        TypeError,
        f"_wrap_socket() argument 'sock' must be _socket.socket, not {name}")
    assert raised(lambda: client_context._wrap_bio(value, value, False)) == (
        TypeError,
        f"_wrap_bio() argument 'incoming' must be _ssl.MemoryBIO, not {name}")
for close in (False, True):
    transport, peer = socket.socketpair()
    connection = client_context._wrap_socket(transport, False)
    if close:
        transport.close()
    else:
        del transport
        gc.collect()
    for operation in (
        connection.do_handshake,
        lambda: connection.read(0),
        lambda: connection.read(1),
        lambda: connection.write(b"x"),
        connection.shutdown,
    ):
        try:
            operation()
        except ssl.SSLError as error:
            assert error.errno == 0
            assert error.strerror.startswith("Underlying socket connection gone")
        else:
            raise AssertionError("the socket is gone")
    # The arguments are converted before the socket is looked at.
    for operation, expected in (
        (lambda: connection.write(object()), TypeError),
        (lambda: connection.read(1, object()), TypeError),
        (lambda: connection.read(-1), ValueError),
    ):
        assert raised(operation)[0] is expected
    # The error outlives the collection that the release of the buffer makes.
    for operation in (connection.write, lambda data: connection.read(1, data)):
        exporter = Exporter(lambda: None)
        kind, message = raised(operation, exporter)
        assert kind is ssl.SSLError and "Underlying socket connection gone" in message
        assert exporter.released == [None]
    peer.close()

# An operation looks at the socket first, so a finished connection sees that it
# was closed. The message callback keeps each record in Python.
both._msg_callback = lambda *args: None
transport, peer = socket.socketpair()
transport.setblocking(False)
peer.setblocking(False)
client = both._wrap_socket(transport, False)
server = both._wrap_socket(peer, True)
for steps in (
    [client.do_handshake, server.do_handshake],
    [client.shutdown, server.shutdown],
):
    while steps:
        for step in steps[:]:
            try:
                step()
            except ssl.SSLWantReadError:
                continue
            steps.remove(step)
assert client.shutdown() is transport
assert server.shutdown() is peer
transport.close()
for operation in (client.do_handshake, lambda: client.read(0), client.shutdown):
    try:
        operation()
    except ssl.SSLError as error:
        assert error.strerror.startswith("Underlying socket connection gone")
    else:
        raise AssertionError("the socket is closed")
peer.close()


def nonblocking_pair():
    transports = socket.socketpair()
    for transport in transports:
        transport.setblocking(False)
        for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
            transport.setsockopt(socket.SOL_SOCKET, option, 8192)
    return (*transports, both._wrap_socket(transports[0], False),
            both._wrap_socket(transports[1], True))


def when_ready(operation, *args):
    # What one side sends reaches the other at the pace of the transport.
    deadline = time.monotonic() + 20
    while True:
        try:
            return operation(*args)
        except ssl.SSLWantReadError:
            assert time.monotonic() < deadline, "the peer sends nothing"
            time.sleep(0.001)


def take(connection, size):
    received = bytearray()
    while len(received) < size:
        received += when_ready(connection.read, 1 << 16)
    return bytes(received)


def write_early(client, server):
    # A write completes the handshake first.
    deadline = time.monotonic() + 20
    while True:
        try:
            assert client.write(b"early") == 5
            break
        except ssl.SSLWantReadError:
            assert time.monotonic() < deadline, "handshake stalled"
        try:
            server.do_handshake()
        except ssl.SSLWantReadError:
            time.sleep(0.001)
    assert take(server, 5) == b"early"


def finish(write, reader):
    received = b""
    deadline = time.monotonic() + 20
    while True:
        try:
            written = write()
            return written, received + take(reader, written - len(received))
        except ssl.SSLWantWriteError:
            assert time.monotonic() < deadline, "the write does not finish"
        try:
            received += reader.read(1 << 16)
        except ssl.SSLWantReadError:
            time.sleep(0.001)


# A write that raised is repeated with the same data, or more, and goes on where
# it stopped. The records are made one at a time, so the rest comes from the
# data of the repetition. The data is more than any transport holds.
first = bytes(range(251)) * 4200
for callback in (None, lambda *args: None):
    both._msg_callback = callback
    for second in (first, first + b"more" * 5000, first[::-1]):
        transport, peer, client, server = nonblocking_pair()
        write_early(client, server)
        assert raised(client.write, first)[0] is ssl.SSLWantWriteError
        # The blocked write does not hold a read up.
        assert server.write(b"answer") == 6
        assert when_ready(client.read, 100) == b"answer"
        written, received = finish(lambda: client.write(second), server)
        assert written == len(second) == len(received)
        taken = 0
        while received[:taken + 16384] == first[:taken + 16384] and taken < len(first):
            taken += 16384
        assert taken > 0 and received[taken:] == second[taken:]
        assert client.write(b"next") == 4 and take(server, 4) == b"next"
        # Every wait of an operation counts toward its timeout.
        transport.settimeout(0.05)
        assert raised(client.read, 1) == (TimeoutError, "The read operation timed out")
        assert raised(client.write, first) == (
            TimeoutError, "The write operation timed out")
        # The alert is small: when it still fits, the answer is what is missing.
        error, message = raised(client.shutdown)
        assert error is TimeoutError
        assert message in (
            "The write operation timed out", "The read operation timed out")
        transport.close()
        peer.close()
    for shorter in (first[:100], b""):
        transport, peer, client, server = nonblocking_pair()
        write_early(client, server)
        assert raised(client.write, first)[0] is ssl.SSLWantWriteError
        error, message = raised(client.write, shorter)
        assert error is ssl.SSLError
        assert message.startswith("[SSL: BAD_LENGTH] bad length")
        transport.close()
        peer.close()
    transport, peer, client, server = nonblocking_pair()
    transport.settimeout(0.05)
    assert raised(client.do_handshake)[1].endswith("The handshake operation timed out")
    transport.close()
    peer.close()

# A callback that takes longer than the timeout does not keep a record from a
# transport that is ready.
both._msg_callback = None
transport, peer, client, server = nonblocking_pair()
write_early(client, server)
transport.settimeout(0.05)
both._msg_callback = lambda *args: time.sleep(0.1)
assert client.write(b"late") == 4
both._msg_callback = None
assert take(server, 4) == b"late" and server.write(b"answer") == 6
select.select([transport], [], [], 20)
both._msg_callback = lambda *args: time.sleep(0.1)
assert client.read(6) == b"answer"
transport.close()
peer.close()
transport, peer, client, server = nonblocking_pair()
transport.settimeout(0.05)
assert raised(client.do_handshake)[1].endswith("The handshake operation timed out")
peer.settimeout(20)
assert peer.recv(1) == b"\x16"
transport.close()
peer.close()


# A read completes the handshake first, on both sides, also when a message
# callback keeps it out of the released region.
def read_first(reader, callback):
    client_context, server_context = contexts()
    context = client_context if reader == 0 else server_context
    events = []
    if callback:
        context._msg_callback = lambda *args: events.append(args[1])
    transports = socket.socketpair()
    for transport in transports:
        transport.settimeout(20)
    pair = [
        client_context.wrap_socket(transports[0], do_handshake_on_connect=False),
        server_context.wrap_socket(
            transports[1], server_side=True, do_handshake_on_connect=False
        ),
    ]
    writer = pair[1 - reader]
    echoed = []

    def write():
        writer.sendall(b"hello")
        echoed.append(writer.recv(5))

    thread = threading.Thread(target=write)
    thread.start()
    data = pair[reader].recv(5)
    pair[reader].sendall(data)
    thread.join()
    for connection in pair:
        connection.close()
    assert (data, echoed) == (b"hello", [b"hello"])
    assert bool(events) == callback


for reader in (0, 1):
    for callback in (False, True):
        read_first(reader, callback)

# The memory for the result comes first: a read that cannot have it asks nothing
# of the connection.
client_context, server_context = contexts()
client, _, bios = connections(client_context, server_context)
assert raised(client.read, 1 << 62) == (MemoryError, "")
assert raised(client.read, sys.maxsize) == (OverflowError, "byte string is too large")
assert bios[1].pending == 0
assert raised(client.read, 5)[0] is ssl.SSLWantReadError
assert bios[1].pending > 0

# A fatal alert of the peer is the reason of the error.
for alert, reason in (
    (40, "SSLV3_ALERT_HANDSHAKE_FAILURE"),
    (42, "SSLV3_ALERT_BAD_CERTIFICATE"),
    (46, "SSLV3_ALERT_CERTIFICATE_UNKNOWN"),
    (48, "TLSV1_ALERT_UNKNOWN_CA"),
    (112, "TLSV1_UNRECOGNIZED_NAME"),
    (120, "TLSV1_ALERT_NO_APPLICATION_PROTOCOL"),
    (129, None),
):
    client, _, bios = connections(client_context, server_context)
    assert raised(client.do_handshake)[0] is ssl.SSLWantReadError
    bios[0].write(bytes((21, 3, 3, 0, 2, 2, alert)))
    try:
        client.do_handshake()
    except ssl.SSLError as error:
        assert (error.errno, error.library, error.reason) == (1, "SSL", reason)
    else:
        raise AssertionError("the alert is fatal")

# The name of the server is looked up in the subjectAltName, or in the common
# name when that has no DNS name.
NOSAN = os.path.join(os.path.dirname(CERT), "nosan.pem")


def verify(cert, hostname, host_flags=None):
    client_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_context.load_verify_locations(
        os.path.join(os.path.dirname(CERT), "pycacert.pem")
    )
    client_context.verify_flags &= ~ssl.VERIFY_X509_STRICT
    if host_flags is not None:
        client_context._host_flags = host_flags
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_context.load_cert_chain(cert)
    pair = [ssl.MemoryBIO() for _ in range(4)]
    client = client_context.wrap_bio(pair[0], pair[1], server_hostname=hostname)
    server = server_context.wrap_bio(pair[1], pair[0], server_side=True)
    for _ in range(8):
        try:
            client.do_handshake()
            return None
        except ssl.SSLWantReadError:
            pass
        except ssl.SSLCertVerificationError as error:
            assert error.reason == "CERTIFICATE_VERIFY_FAILED"
            assert error.verify_message in str(error)
            return error.verify_code, error.verify_message
        try:
            server.do_handshake()
        except ssl.SSLWantReadError:
            pass
    raise AssertionError("handshake stalled")


def mismatch(hostname):
    return 62, f"Hostname mismatch, certificate is not valid for '{hostname}'."


assert verify(CERT, "localhost") is None
assert verify(CERT, "example.org") == mismatch("example.org")
assert verify(CERT, "127.0.0.1") == (
    64, "IP address mismatch, certificate is not valid for '127.0.0.1'."
)
assert verify(NOSAN, "nosan") is None
assert verify(NOSAN, "localhost") == mismatch("localhost")
assert verify(NOSAN, "nosan", 0x20) == mismatch("nosan")

context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
assert context._host_flags == 4 and context.hostname_checks_common_name
context.hostname_checks_common_name = False
assert context._host_flags == 0x24
context._host_flags = -1
assert context._host_flags == 2**32 - 1
assert raised(setattr, context, "_host_flags", 1.5) == (
    TypeError, "'float' object cannot be interpreted as an integer"
)

# A connection that failed does not wait for its peer again.
def outcome(operation, *args):
    try:
        return operation(*args)
    except ssl.SSLError as error:
        return type(error), error.reason


def bio_pair(client_context, server_context):
    pair = [ssl.MemoryBIO() for _ in range(4)]
    return (
        client_context.wrap_bio(pair[0], pair[1], server_hostname="localhost"),
        server_context.wrap_bio(pair[2], pair[3], server_side=True),
        *pair,
    )


def exchange(client, server, to_client, from_client, to_server, from_server):
    # The first error of each side that is not a request for more data.
    errors = {}
    for _ in range(4):
        for name, connection in (("client", client), ("server", server)):
            result = outcome(connection.do_handshake)
            if result not in (None, (ssl.SSLWantReadError, None)):
                errors.setdefault(name, result)
            to_server.write(from_client.read())
            to_client.write(from_server.read())
    return errors


def client_side(trusted=True):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.verify_flags &= ~ssl.VERIFY_X509_STRICT
    if trusted:
        context.load_verify_locations(ROOT)
    return context


def server_side():
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(CERT)
    return context


ROOT = os.path.join(os.path.dirname(CERT), "pycacert.pem")
WANT_READ = ssl.SSLWantReadError, None
FAILED = ssl.SSLEOFError, None
CLOSED = ssl.SSLZeroReturnError, None
FIRST_EOF = ssl.SSLEOFError, "UNEXPECTED_EOF_WHILE_READING"
IN_INIT = ssl.SSLError, "SHUTDOWN_WHILE_IN_INIT"


def assert_ended(connection, alert):
    assert outcome(connection.do_handshake) == (CLOSED if alert else FAILED)
    assert outcome(connection.read, 5) == (b"" if alert else FAILED)
    assert outcome(connection.read, 5, bytearray(5)) == (0 if alert else FAILED)
    assert outcome(connection.write, b"x") == (CLOSED if alert else FAILED)
    assert outcome(connection.unwrap) == IN_INIT


# The peer refuses the handshake.
client, server, *bios = bio_pair(client_side(), server_side())
assert outcome(client.do_handshake) == WANT_READ
bios[0].write(bytes([21, 3, 3, 0, 2, 2, 40]))
assert outcome(client.do_handshake) == (ssl.SSLError, "SSLV3_ALERT_HANDSHAKE_FAILURE")
assert_ended(client, True)
# This side refuses the certificate, and the peer is told.
client, server, *bios = bio_pair(client_side(False), server_side())
assert exchange(client, server, *bios) == {
    "client": (ssl.SSLCertVerificationError, "CERTIFICATE_VERIFY_FAILED"),
    "server": (ssl.SSLError, "TLSV1_ALERT_UNKNOWN_CA"),
}
assert_ended(client, False)
assert_ended(server, True)
# The server refuses a client without a certificate. In TLS 1.3 the client has
# finished its handshake by then.
strict = server_side()
strict.verify_mode = ssl.CERT_REQUIRED
strict.load_verify_locations(ROOT)
client, server, *bios = bio_pair(client_side(), strict)
assert exchange(client, server, *bios)["server"] == (
    ssl.SSLError, "PEER_DID_NOT_RETURN_A_CERTIFICATE")
assert outcome(client.read, 5) == (ssl.SSLError, "TLSV13_ALERT_CERTIFICATE_REQUIRED")
assert_ended(client, True)
assert_ended(server, False)
# The server name callback refuses the name.
picky = server_side()
picky.sni_callback = lambda *args: ssl.ALERT_DESCRIPTION_UNRECOGNIZED_NAME
client, server, *bios = bio_pair(client_side(), picky)
assert exchange(client, server, *bios)["client"] == (
    ssl.SSLError, "TLSV1_UNRECOGNIZED_NAME")
assert_ended(client, True)
assert_ended(server, False)
# The transport ends. Only the first error tells that it was seen now.
for finished in (False, True):
    client, server, *bios = bio_pair(client_side(), server_side())
    if finished:
        assert exchange(client, server, *bios) == {}
    bios[0].write_eof()
    if finished:
        assert outcome(client.write, b"x") == 1
        assert outcome(client.unwrap) == FIRST_EOF
    else:
        assert outcome(client.do_handshake) == FIRST_EOF
    assert_ended(client, False)
# Nothing is shut down before the handshake is done, and nothing is sent.
client, server, *bios = bio_pair(client_side(), server_side())
for connection in (client, server):
    assert outcome(connection.unwrap) == IN_INIT
assert bios[1].pending == 0
assert outcome(client.do_handshake) == WANT_READ
assert outcome(client.unwrap) == IN_INIT
assert exchange(client, server, *bios) == {}

context = client_side()
for ciphers in ("nope", "", "ALL:!ALL"):
    try:
        context.set_ciphers(ciphers)
    except ssl.SSLError as error:
        assert error.args == ("No cipher can be selected.",)
        assert not hasattr(error, "library") and not hasattr(error, "reason")
    else:
        raise AssertionError("no cipher is left")
assert raised(server_side().set_ecdh_curve, "nope") == (
    ValueError, "unknown elliptic curve name 'nope'")
assert raised(server_side().set_ecdh_curve, b"nope") == (
    ValueError, "unknown elliptic curve name b'nope'")


# Certificates that are not trusted, on both sides.
SELF_SIGNED = os.path.join(os.path.dirname(CERT), "keycert.pem")
CHAIN = CERT, ROOT


def certificates(context, names):
    if isinstance(names, str):
        return context.load_cert_chain(names)
    directory = tempfile.mkdtemp()
    path = os.path.join(directory, "chain.pem")
    try:
        with open(path, "w") as file:
            for name in names:
                with open(name) as source:
                    file.write(source.read() + "\n")
        context.load_cert_chain(path)
    finally:
        os.remove(path)
        os.rmdir(directory)


def verified(names, trusted, client_certificate, version, flags=0, mode=ssl.CERT_REQUIRED):
    client_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    client_context.check_hostname = False
    client_context.maximum_version = version
    server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    if client_certificate:
        client_context.verify_mode = ssl.CERT_NONE
        server_context.load_cert_chain(CERT)
        if names:
            certificates(client_context, names)
        context = server_context
    else:
        certificates(server_context, names)
        context = client_context
    context.verify_mode = mode
    context.verify_flags = flags
    if trusted:
        context.load_verify_locations(trusted)
    client, server, *bios = bio_pair(client_context, server_context)
    own, peer = (server, client) if client_certificate else (client, server)
    result = alert = None
    for _ in range(4):
        for connection in (client, server):
            try:
                connection.do_handshake()
            except ssl.SSLWantReadError:
                pass
            except ssl.SSLError as error:
                if connection is own:
                    result = result or (
                        getattr(error, "verify_code", None),
                        getattr(error, "verify_message", error.reason),
                    )
                else:
                    alert = alert or error.reason
            bios[2].write(bios[1].read())
            bios[0].write(bios[3].read())
    if result and alert is None:
        # The client of TLS 1.3 was done before the server looked.
        try:
            peer.read(1)
        except ssl.SSLError as error:
            alert = error.reason
    if result:
        assert own.version() is None and peer.version() is None
        tls13 = version == ssl.TLSVersion.TLSv1_3
        assert (own.cipher() is not None) == tls13, own.cipher()
    else:
        assert own.version() == peer.version() == own.cipher()[1]
    return result, alert


UNKNOWN = "TLSV1_ALERT_UNKNOWN_CA"
for version in (ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3):
    for client_certificate in (False, True):
        for names, trusted, expected in (
            (SELF_SIGNED, None, (18, "self-signed certificate")),
            (SELF_SIGNED, ROOT, (18, "self-signed certificate")),
            (CERT, None, (20, "unable to get local issuer certificate")),
            (CERT, SELF_SIGNED, (20, "unable to get local issuer certificate")),
            # The alert goes out when the rejected flight is a long one too.
            (CHAIN, None, (19, "self-signed certificate in certificate chain")),
            (CHAIN, SELF_SIGNED, (19, "self-signed certificate in certificate chain")),
        ):
            assert verified(names, trusted, client_certificate, version) == (
                expected, UNKNOWN), (names, trusted, client_certificate, version)
        for names, trusted in ((SELF_SIGNED, SELF_SIGNED), (CERT, ROOT), (CHAIN, ROOT)):
            args = names, trusted, client_certificate, version
            assert verified(*args) == (None, None), args
            # A revocation check without a CRL fails for clients as well.
            assert verified(*args, flags=ssl.VERIFY_CRL_CHECK_LEAF) == (
                (3, "unable to get certificate CRL"), UNKNOWN), args
    # A server without a trusted certificate still asks for one.
    for trusted in (None, ROOT):
        assert verified(None, trusted, True, version)[0] == (
            None, "PEER_DID_NOT_RETURN_A_CERTIFICATE")
        assert verified(None, trusted, True, version, mode=ssl.CERT_OPTIONAL) == (None, None)
    assert verified(CERT, None, True, version, mode=ssl.CERT_OPTIONAL) == (
        (20, "unable to get local issuer certificate"), UNKNOWN)

# `read` returns the data of one record, and leaves the records behind it in the
# MemoryBIO. One that the client refuses is an error of the `read` that reaches
# it, and the client answers it with an alert.
for version in (ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3):
    for sizes in ((10,), (10, 20, 30), (16384, 10), (16384, 16384, 10), (100, 16384, 10)):
        for damaged in (False, True):
            context = client_side()
            context.maximum_version = version
            client, server, *bios = bio_pair(context, server_side())
            assert exchange(client, server, *bios) == {}
            to_client, from_client, to_server, from_server = bios
            assert outcome(client.read, 1) == (ssl.SSLWantReadError, None)
            for size in sizes:
                server.write(b"x" * size)
            records = bytearray(from_server.read())
            records[-1] ^= damaged
            to_client.write(records)
            case = version, sizes, damaged
            for size in sizes[:-1]:
                assert client.read(65536) == b"x" * size, case
                assert to_client.pending > 0, case
            if damaged:
                assert outcome(client.read, 65536)[0] is ssl.SSLError, case
                to_server.write(from_client.read())
                assert outcome(server.read, 1) == (
                    ssl.SSLError, "SSLV3_ALERT_BAD_RECORD_MAC"), case
            else:
                assert client.read(65536) == b"x" * sizes[-1], case
                assert to_client.pending == 0, case
                assert outcome(client.read, 1) == (ssl.SSLWantReadError, None), case

# A record that cannot be read names the reason. A peer that does not speak TLS
# is not sent an alert. OpenSSL before 3.2 has another reason for the length.
UNREADABLE = (
    (b"GET / HTTP/1.0\r\n\r\n", ("HTTP_REQUEST",), False),
    (b"POST / HTTP/1.0\r\n\r\n", ("HTTP_REQUEST",), False),
    (b"CONNECT localhost:443 HTTP/1.0\r\n\r\n", ("HTTPS_PROXY_REQUEST",), False),
    (b"HTTP/1.0 200 OK\r\n\r\n", ("WRONG_VERSION_NUMBER",), False),
    (b"\x16\x05\x03\x00\x05abcde", ("WRONG_VERSION_NUMBER",), False),
    (b"\x63\x03\x03\x00\x05abcde", ("UNEXPECTED_MESSAGE",), True),
    (b"\x17\x03\x03\x00\x05abcde", ("UNEXPECTED_MESSAGE",), True),
    (b"\x16\x03\x03\xff\xffab", ("RECORD_LAYER_FAILURE", "PACKET_LENGTH_TOO_LONG"), True),
)
for server_first in (False, True):
    for junk, reasons, alerted in UNREADABLE:
        client, server, *bios = bio_pair(client_side(), server_side())
        to_client, from_client, to_server, from_server = bios
        assert outcome(client.do_handshake) == (ssl.SSLWantReadError, None)
        from_client.read()
        connection, incoming, outgoing = (
            (server, to_server, from_server) if server_first
            else (client, to_client, from_client)
        )
        incoming.write(junk)
        case = server_first, junk
        error, reason = outcome(connection.do_handshake)
        assert error is ssl.SSLError and reason in reasons, (case, error, reason)
        assert (outgoing.read()[:1] == b"\x15") == alerted, case

# `unwrap` does not drop data that nobody has read, and nothing is written after
# it.
for version in (ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3):
    for sizes, taken in (((10,), 4), ((10,), 10), ((10, 20), 10), ((10, 20), 4)):
        for closed in (False, True):
            context = client_side()
            context.maximum_version = version
            client, server, *bios = bio_pair(context, server_side())
            assert exchange(client, server, *bios) == {}
            to_client, from_client, to_server, from_server = bios
            assert outcome(client.read, 1) == (ssl.SSLWantReadError, None)
            for size in sizes:
                server.write(b"x" * size)
            if closed:
                assert outcome(server.unwrap) == (ssl.SSLWantReadError, None)
            to_client.write(from_server.read())
            assert len(client.read(taken)) == taken
            case = version, sizes, taken, closed
            if taken < sum(sizes):
                assert outcome(client.unwrap) == (
                    ssl.SSLError, "APPLICATION_DATA_AFTER_CLOSE_NOTIFY"), case
                assert client.pending() == 0, case
                assert outcome(client.read, 1) == (ssl.SSLEOFError, None), case
                assert outcome(client.write, b"x") == (ssl.SSLEOFError, None), case
                continue
            if closed:
                assert client.unwrap() is None, case
            else:
                assert outcome(client.unwrap) == (ssl.SSLWantReadError, None), case
            assert outcome(client.write, b"x") == (
                ssl.SSLError, "PROTOCOL_IS_SHUTDOWN"), case
            assert outcome(client.read, 1)[0] is (
                ssl.SSLZeroReturnError if closed else ssl.SSLWantReadError), case

# A CA, a certificate of it with serial 16, one with a critical extension that
# nobody knows, and two CRLs of version 1: an empty one and one with serial 16.
CA = """\
-----BEGIN CERTIFICATE-----
MIIBTDCB86ADAgECAgEBMAoGCCqGSM49BAMCMA0xCzAJBgNVBAMMAmNhMCAXDTI2
MTIyOTEyMjgwMVoYDzIxMjYxMjA1MTIyODAxWjANMQswCQYDVQQDDAJjYTBZMBMG
ByqGSM49AgEGCCqGSM49AwEHA0IABOW12e1FwjMfOzAuWFPhnZYT/xr4qSAGf2JB
P7LFnMmorNSWvbIx9fpBUgRXfQtei0ZJtwbCGHES0xL/wymJXI2jQjBAMA8GA1Ud
EwEB/wQFMAMBAf8wHQYDVR0OBBYEFFxJ3gSC6mfCSY+ya2kfeQUVB9vfMA4GA1Ud
DwEB/wQEAwIBBjAKBggqhkjOPQQDAgNIADBFAiEAmEnk+EEB1LLBkwtZkRO7/Avb
gXRqUagh5Fwu5jF+AZ0CIDZ7xKLaj580Tzv7TyMYaFuB2nZqLtkcHc4YBftAqtrk
-----END CERTIFICATE-----
"""
LEAF = """\
-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgN/EeniiILhyxtVqr
/sOnhSGJVseMxTMqIH/IbMHfgG+hRANCAAS5Oa6p0KRMKVx67Ka4Vxln66VcNWNJ
kj0HGOz0hERFUo5XqmFM3MeJYho5KEnE3rmC0zNEhmTEbIfxkQWjiF5u
-----END PRIVATE KEY-----
-----BEGIN CERTIFICATE-----
MIIBSjCB8aADAgECAgEQMAoGCCqGSM49BAMCMA0xCzAJBgNVBAMMAmNhMCAXDTI2
MTIyOTEyMjgwMVoYDzIxMjYxMjA1MTIyODAxWjAUMRIwEAYDVQQDDAlsb2NhbGhv
c3QwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAAS5Oa6p0KRMKVx67Ka4Vxln66Vc
NWNJkj0HGOz0hERFUo5XqmFM3MeJYho5KEnE3rmC0zNEhmTEbIfxkQWjiF5uozkw
NzAUBgNVHREEDTALgglsb2NhbGhvc3QwHwYDVR0jBBgwFoAUXEneBILqZ8JJj7Jr
aR95BRUH298wCgYIKoZIzj0EAwIDSAAwRQIhAJRcxkXzrdLZDyUZoaUi0oldGcau
QAIV0yz5gwDmXfsjAiAyIJ2qarVwfstPt2TyrMoOH+S1sZXaRdhn27SA45Pbyw==
-----END CERTIFICATE-----
"""
UNKNOWN_CRITICAL = """\
-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgXQB59wxz/OsLcYLR
RXDkiQoxvCXtdMK+G2TaL6lTLnihRANCAATp3O+Y9Ggz+4IilpD07Xs9PxX7iIdw
I8eoDHpAk5lQoyA+Dq6JIH9nsGuKE5gP1v6DCVKK55yryPx4p+nz9sXJ
-----END PRIVATE KEY-----
-----BEGIN CERTIFICATE-----
MIIBWTCCAQCgAwIBAgIBETAKBggqhkjOPQQDAjANMQswCQYDVQQDDAJjYTAgFw0y
NjEyMjkxMjI4MDFaGA8yMTI2MTIwNTEyMjgwMVowFDESMBAGA1UEAwwJbG9jYWxo
b3N0MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE6dzvmPRoM/uCIpaQ9O17PT8V
+4iHcCPHqAx6QJOZUKMgPg6uiSB/Z7BrihOYD9b+gwlSiuecq8j8eKfp8/bFyaNI
MEYwFAYDVR0RBA0wC4IJbG9jYWxob3N0MB8GA1UdIwQYMBaAFFxJ3gSC6mfCSY+y
a2kfeQUVB9vfMA0GBCoDBAUBAf8EAgUAMAoGCCqGSM49BAMCA0cAMEQCIHI29jrg
IoBPpqE0wFKc9fV9aYWD+4TpEAwFkyyr8HQlAiAPL+84wGBw0btlrXc88hwpLURj
uYS33KHkAdpS2qbDjg==
-----END CERTIFICATE-----
"""
NONE_REVOKED = """\
-----BEGIN X509 CRL-----
MIGTMDswCgYIKoZIzj0EAwIwDTELMAkGA1UEAwwCY2EXDTI2MTIyOTEyMjgwMVoY
DzIxMjUwNzIzMTIyODAxWjAKBggqhkjOPQQDAgNIADBFAiEAqPk/sGpLvrsniEtT
VbDty582NWpr0K56R5Aedk2kK0YCID8Z/XEcTAsOvcm3H1Zf11+Bn+J1xMhro+un
tzeOkk9p
-----END X509 CRL-----
"""
REVOKED = """\
-----BEGIN X509 CRL-----
MIGoMFEwCgYIKoZIzj0EAwIwDTELMAkGA1UEAwwCY2EXDTI2MTIyOTEyMjgwMVoY
DzIxMjUwNzIzMTIyODAxWjAUMBICARAXDTI2MDEwMTAwMDAwMFowCgYIKoZIzj0E
AwIDRwAwRAIgdN9g9wkthJ7YBzMJvTDZsKU82MkbFW65O3uao7cwRa8CIClASxB4
NmOWVuJxvWWZJ0eNqI56Lka0ub5FL8nMFfMY
-----END X509 CRL-----
"""
LEAF_FLAG = ssl.VERIFY_CRL_CHECK_LEAF
CHAIN_FLAG = ssl.VERIFY_CRL_CHECK_CHAIN

def verify_leaf(trusted, pem, crl, flags, code, alert, case):
    """The client that accepts the chain `pem`, unless it answers with `code`."""
    with tempfile.TemporaryDirectory() as directory:
        chain, crls = (os.path.join(directory, name) for name in ("chain", "crls"))
        with open(chain, "w") as file:
            file.write(pem)
        server_context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        server_context.load_cert_chain(chain)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.maximum_version = ssl.TLSVersion.TLSv1_2
        context.load_verify_locations(cadata=trusted)
        context.verify_flags = flags
        if crl is not None:
            with open(crls, "w") as file:
                file.write(crl)
            context.load_verify_locations(crls)
    client, server, to_client, from_client, to_server, from_server = bio_pair(
        context, server_context)
    if code is None:
        assert exchange(client, server, to_client, from_client,
                        to_server, from_server) == {}, case
        return client
    assert outcome(client.do_handshake) == (ssl.SSLWantReadError, None)
    to_server.write(from_client.read())
    assert outcome(server.do_handshake) == (ssl.SSLWantReadError, None)
    to_client.write(from_server.read())
    try:
        client.do_handshake()
    except ssl.SSLCertVerificationError as error:
        assert error.verify_code == code, (case, error)
    else:
        raise AssertionError(case)
    to_server.write(from_client.read())
    assert outcome(server.do_handshake) == (ssl.SSLError, alert), case


for pem, crl, flags, code, alert in (
    (LEAF, None, 0, None, None),
    (LEAF, NONE_REVOKED, 0, None, None),
    (LEAF, REVOKED, 0, None, None),
    (LEAF, None, LEAF_FLAG, 3, "TLSV1_ALERT_UNKNOWN_CA"),
    (LEAF, NONE_REVOKED, LEAF_FLAG, None, None),
    (LEAF, NONE_REVOKED, CHAIN_FLAG, None, None),
    (LEAF, REVOKED, LEAF_FLAG, 23, "SSLV3_ALERT_CERTIFICATE_REVOKED"),
    (LEAF, REVOKED, CHAIN_FLAG, 23, "SSLV3_ALERT_CERTIFICATE_REVOKED"),
    (UNKNOWN_CRITICAL, None, 0, 34, "SSLV3_ALERT_CERTIFICATE_UNKNOWN"),
    (UNKNOWN_CRITICAL, REVOKED, CHAIN_FLAG, 34, "SSLV3_ALERT_CERTIFICATE_UNKNOWN"),
):
    case = crl, flags, code
    accepted = verify_leaf(CA, pem, crl, flags, code, alert, case)
    assert accepted is None or len(accepted.get_verified_chain()) == 2, case

# The certificate below an intermediate one, and variants of the intermediate one
# with the same name and key: one that the CA did not sign, one that has expired,
# and one that may not sign certificates. The CRLs are of the CA, for the first of
# them, and an empty one of the intermediate one. The old CA has the key of the CA.
BELOW = """\
-----BEGIN CERTIFICATE-----
MIIBNzCB3qADAgECAgEVMAoGCCqGSM49BAMCMBAxDjAMBgNVBAMMBWludGVyMCAX
DTI2MTIyOTIyMzMzNVoYDzIxMjYxMjA1MjIzMzM1WjAUMRIwEAYDVQQDDAlsb2Nh
bGhvc3QwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAAQTIWuYNuyIwi2G+HzJXR3R
9CrS2D08tfqmceLjBd/jYsUWt4BKZEL7yG1z1A4gr2cEuJyHlVesyA3a4+1YhF5r
oyMwITAfBgNVHSMEGDAWgBSdFQ42lF5ep3BuieJFYYFMvlGNsTAKBggqhkjOPQQD
AgNIADBFAiEAiJJGum/6slEfEFyNRSoxaxyRTpYvG5wu+B17K/8z6y0CIG4MODAO
3IT5YkzhSyOq8IWgCS1RBa7ZWvhcrwDrvc46
-----END CERTIFICATE-----
-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgYIZRYCNb3ATqQgTc
X/NpJqYI+HxGY+T3/Va23CZfsl2hRANCAAQTIWuYNuyIwi2G+HzJXR3R9CrS2D08
tfqmceLjBd/jYsUWt4BKZEL7yG1z1A4gr2cEuJyHlVesyA3a4+1YhF5r
-----END PRIVATE KEY-----
"""
INTER = """\
-----BEGIN CERTIFICATE-----
MIIBcjCCARegAwIBAgIBETAKBggqhkjOPQQDAjANMQswCQYDVQQDDAJjYTAgFw0y
NjEyMjkyMjMyNDVaGA8yMTI2MTIwNTIyMzI0NVowEDEOMAwGA1UEAwwFaW50ZXIw
WTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAASuWLezwfg7tMhubTT3bellJGme9vIv
ao+o9A0SuOxk3PQuaS8wkNJDP+tXjlKu2g+/dofowAtLVCxFtwym3PQdo2MwYTAP
BgNVHRMBAf8EBTADAQH/MB0GA1UdDgQWBBSdFQ42lF5ep3BuieJFYYFMvlGNsTAf
BgNVHSMEGDAWgBRcSd4EgupnwkmPsmtpH3kFFQfb3zAOBgNVHQ8BAf8EBAMCAQYw
CgYIKoZIzj0EAwIDSQAwRgIhAOCOGqlz5bOikKVGGkoH5OK1w2pmEb/hBkjUPV/u
UxgbAiEAwpBgKc0sKvIYHc5tUPuTR2odh/SuMQs657zkZnDesZY=
-----END CERTIFICATE-----
"""
UNSIGNED = """\
-----BEGIN CERTIFICATE-----
MIIBcTCCARegAwIBAgIBEjAKBggqhkjOPQQDAjANMQswCQYDVQQDDAJjYTAgFw0y
NjEyMjkyMjMyNDVaGA8yMTI2MTIwNTIyMzI0NVowEDEOMAwGA1UEAwwFaW50ZXIw
WTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAASuWLezwfg7tMhubTT3bellJGme9vIv
ao+o9A0SuOxk3PQuaS8wkNJDP+tXjlKu2g+/dofowAtLVCxFtwym3PQdo2MwYTAP
BgNVHRMBAf8EBTADAQH/MB0GA1UdDgQWBBSdFQ42lF5ep3BuieJFYYFMvlGNsTAf
BgNVHSMEGDAWgBRcSd4EgupnwkmPsmtpH3kFFQfb3zAOBgNVHQ8BAf8EBAMCAQYw
CgYIKoZIzj0EAwIDSAAwRQIgDO/tePY4Ol5Ly9On1+y5krTWKvvFuI7wziIcDTGJ
z5ECIQC4bBK8Dmac/nMhUy86SunIZUwXbzm0Smp91yQhk/rztA==
-----END CERTIFICATE-----
"""
EXPIRED = """\
-----BEGIN CERTIFICATE-----
MIIBbjCCARWgAwIBAgIBEzAKBggqhkjOPQQDAjANMQswCQYDVQQDDAJjYTAeFw0y
MDAxMDEwMDAwMDBaFw0yMTAxMDEwMDAwMDBaMBAxDjAMBgNVBAMMBWludGVyMFkw
EwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAErli3s8H4O7TIbm00923pZSRpnvbyL2qP
qPQNErjsZNz0LmkvMJDSQz/rV45SrtoPv3aH6MALS1QsRbcMptz0HaNjMGEwDwYD
VR0TAQH/BAUwAwEB/zAdBgNVHQ4EFgQUnRUONpReXqdwboniRWGBTL5RjbEwHwYD
VR0jBBgwFoAUXEneBILqZ8JJj7JraR95BRUH298wDgYDVR0PAQH/BAQDAgEGMAoG
CCqGSM49BAMCA0cAMEQCIB4Ac2W3T5Th+YrRLn23SHc0qR4FtmYzLyjoWkoYcoss
AiAUlfaZHSHw6+08FdZDI2FzLZYuftDXgo5PEC3Pka8oGQ==
-----END CERTIFICATE-----
"""
NO_SIGNING = """\
-----BEGIN CERTIFICATE-----
MIIBcjCCARegAwIBAgIBFDAKBggqhkjOPQQDAjANMQswCQYDVQQDDAJjYTAgFw0y
NjEyMjkyMjMyNDVaGA8yMTI2MTIwNTIyMzI0NVowEDEOMAwGA1UEAwwFaW50ZXIw
WTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAASuWLezwfg7tMhubTT3bellJGme9vIv
ao+o9A0SuOxk3PQuaS8wkNJDP+tXjlKu2g+/dofowAtLVCxFtwym3PQdo2MwYTAP
BgNVHRMBAf8EBTADAQH/MB0GA1UdDgQWBBSdFQ42lF5ep3BuieJFYYFMvlGNsTAf
BgNVHSMEGDAWgBRcSd4EgupnwkmPsmtpH3kFFQfb3zAOBgNVHQ8BAf8EBAMCB4Aw
CgYIKoZIzj0EAwIDSQAwRgIhAIqSiu6VNIGye3s53vajRtcTf2HBwsqdw4Mlu+bs
Qi6XAiEAxNCk7Z3k6uGIGZhlRq5tXTZCIhcNGA95nJxV+Ijf3S0=
-----END CERTIFICATE-----
"""
OLD_CA = """\
-----BEGIN CERTIFICATE-----
MIIBSjCB8aADAgECAgEBMAoGCCqGSM49BAMCMA0xCzAJBgNVBAMMAmNhMB4XDTIw
MDEwMTAwMDAwMFoXDTIxMDEwMTAwMDAwMFowDTELMAkGA1UEAwwCY2EwWTATBgcq
hkjOPQIBBggqhkjOPQMBBwNCAATltdntRcIzHzswLlhT4Z2WE/8a+KkgBn9iQT+y
xZzJqKzUlr2yMfX6QVIEV30LXotGSbcGwhhxEtMS/8MpiVyNo0IwQDAPBgNVHRMB
Af8EBTADAQH/MB0GA1UdDgQWBBRcSd4EgupnwkmPsmtpH3kFFQfb3zAOBgNVHQ8B
Af8EBAMCAQYwCgYIKoZIzj0EAwIDSAAwRQIgaFPnXFnf1jg5rNXSnHB9eOuge1XJ
QMnYTLf0YYYmVdQCIQDOMAtbfV1HhNMCQueS00Qg72p24xtoxzu8wnOZBk2Gwg==
-----END CERTIFICATE-----
"""
INTER_REVOKED = """\
-----BEGIN X509 CRL-----
MIGqMFEwCgYIKoZIzj0EAwIwDTELMAkGA1UEAwwCY2EXDTI2MTIyOTIyMzI0NVoY
DzIxMjYxMjA1MjIzMjQ1WjAUMBICAREXDTI2MDEwMTAwMDAwMFowCgYIKoZIzj0E
AwIDSQAwRgIhANpw6TAP9ICP86WAxtr2jLNQKrt2Xzm5q4Ems/YVhFxLAiEAp59c
3P1kyZa3kqd//E6hMQaizxzwsJ1jtw5+41tZq2k=
-----END X509 CRL-----
-----BEGIN X509 CRL-----
MIGXMD4wCgYIKoZIzj0EAwIwEDEOMAwGA1UEAwwFaW50ZXIXDTI2MTIyOTIyMzI0
NVoYDzIxMjYxMjA1MjIzMjQ1WjAKBggqhkjOPQQDAgNJADBGAiEAjuKoujhZuEv/
IPQgxcKWX0MPvxt3GgXcofwxMeGmUP0CIQCjI/aCQTgTUEnUWgDSd0rEUqeKfxGd
6mNpJPDUB3O9Og==
-----END X509 CRL-----
"""

# One path is chosen, and everything is checked on it. Another certificate that
# the peer sent does not help a path that fails.
for case, (trusted, sent, crl, flags, code, alert, path) in enumerate((
    (CA, (INTER,), None, 0, None, None, (INTER, CA)),
    (CA, (INTER,), INTER_REVOKED, CHAIN_FLAG, 23, "SSLV3_ALERT_CERTIFICATE_REVOKED", ()),
    (CA, (UNSIGNED, INTER), INTER_REVOKED, CHAIN_FLAG, 7, "TLSV1_ALERT_DECRYPT_ERROR", ()),
    (CA, (UNSIGNED, INTER), None, 0, 7, "TLSV1_ALERT_DECRYPT_ERROR", ()),
    (CA, (INTER, UNSIGNED), None, 0, None, None, (INTER, CA)),
    (CA, (EXPIRED,), None, 0, 10, "SSLV3_ALERT_CERTIFICATE_EXPIRED", ()),
    (CA, (EXPIRED, INTER), None, 0, None, None, (INTER, CA)),
    (CA, (NO_SIGNING,), None, 0, 79, "TLSV1_ALERT_UNKNOWN_CA", ()),
    (CA, (NO_SIGNING, INTER), None, 0, 79, "TLSV1_ALERT_UNKNOWN_CA", ()),
    (CA + EXPIRED, (INTER,), None, 0, 10, "SSLV3_ALERT_CERTIFICATE_EXPIRED", ()),
    (CA + UNSIGNED, (INTER,), None, 0, 7, "TLSV1_ALERT_DECRYPT_ERROR", ()),
    (OLD_CA, (INTER,), None, 0, 10, "SSLV3_ALERT_CERTIFICATE_EXPIRED", ()),
    (OLD_CA + CA, (INTER,), None, 0, None, None, (INTER, CA)),
)):
    accepted = verify_leaf(trusted, BELOW + "".join(sent), crl, flags, code, alert, case)
    assert accepted is None or accepted.get_verified_chain()[1:] == [
        ssl.PEM_cert_to_DER_cert(certificate) for certificate in path], case

# The ciphers that both sides have are known from the hello of the client on.
client_context, server_context = client_side(), server_side()
client_context.maximum_version = ssl.TLSVersion.TLSv1_2
client_context.set_ciphers("ECDHE-RSA-AES128-GCM-SHA256:ECDHE-RSA-AES256-GCM-SHA384")
server_context.set_ciphers("ECDHE-RSA-AES256-GCM-SHA384:ECDHE-RSA-AES128-GCM-SHA256")
client, server, to_client, from_client, to_server, from_server = bio_pair(
    client_context, server_context)
assert outcome(client.do_handshake) == (ssl.SSLWantReadError, None)
assert client.shared_ciphers() is None and server.shared_ciphers() is None
to_server.write(from_client.read())
assert outcome(server.do_handshake) == (ssl.SSLWantReadError, None)
assert client.shared_ciphers() is None
assert [(name, bits) for name, _, bits in server.shared_ciphers()] == [
    ("ECDHE-RSA-AES256-GCM-SHA384", 256), ("ECDHE-RSA-AES128-GCM-SHA256", 128)]

# A context keeps the ciphers in the order of its cipher string, and the server
# picks by its own order unless OP_CIPHER_SERVER_PREFERENCE is off.
AES128, AES256 = "ECDHE-RSA-AES128-GCM-SHA256", "ECDHE-RSA-AES256-GCM-SHA384"
for client_order, server_order, preference, expected in (
    ((AES128, AES256), (AES256, AES128), True, AES256),
    ((AES128, AES256), (AES256, AES128), False, AES128),
    ((AES256, AES128), (AES128, AES256), True, AES128),
    ((AES256, AES128), (AES128, AES256), False, AES256),
):
    client_context, server_context = client_side(), server_side()
    client_context.maximum_version = ssl.TLSVersion.TLSv1_2
    for context, order in (client_context, client_order), (server_context, server_order):
        context.set_ciphers(":".join(order))
        ciphers = context.get_ciphers()
        assert [cipher["name"] for cipher in ciphers] == [
            "TLS_AES_256_GCM_SHA384", "TLS_CHACHA20_POLY1305_SHA256",
            "TLS_AES_128_GCM_SHA256", *order]
        assert {cipher["digest"] for cipher in ciphers} == {None}
    if not preference:
        server_context.options &= ~ssl.OP_CIPHER_SERVER_PREFERENCE
    ends = bio_pair(client_context, server_context)
    assert exchange(*ends) == {}
    assert ends[0].cipher()[0] == ends[1].cipher()[0] == expected

# A server that refuses a hello tells why, and answers it with an alert.
TLS12, TLS13 = ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3
ECDSA = "ecdsa_secp256r1_sha256"


def refused(reason, alert, versions=(TLS12, TLS12), server_versions=(TLS12, TLS13),
            certificate=True, ciphers=None, sigalgs=(None, None), groups=None):
    client_context = client_side()
    server_context = server_side() if certificate else ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    client_context.minimum_version, client_context.maximum_version = versions
    server_context.minimum_version, server_context.maximum_version = server_versions
    for index, context in enumerate((client_context, server_context)):
        if ciphers:
            context.set_ciphers(ciphers[index])
        if sigalgs[index]:
            context.set_server_sigalgs(sigalgs[index])
        if groups:
            context.set_groups(groups[index])
    events = []
    server_context._msg_callback = lambda *args: events.append(args)
    client, server, to_client, from_client, to_server, from_server = bio_pair(
        client_context, server_context)
    assert outcome(client.do_handshake) == WANT_READ
    to_server.write(from_client.read())
    assert outcome(server.do_handshake) == (ssl.SSLError, reason)
    answer = from_server.read()
    assert answer == bytes((21, 3, 3, 0, 2, 2, alert)), (reason, answer)
    assert events[-1][1] == "write" and events[-1][-1] == answer[-2:], (reason, events)
    assert server.cipher() is None
    to_client.write(answer)
    names = {40: "SSLV3_ALERT_HANDSHAKE_FAILURE", 70: "TLSV1_ALERT_PROTOCOL_VERSION"}
    assert outcome(client.do_handshake) == (ssl.SSLError, names[alert])
    assert outcome(server.do_handshake) == FAILED


refused("NO_SHARED_CIPHER", 40, ciphers=("AES128", "AES256"))
refused("NO_SHARED_CIPHER", 40, ciphers=("ECDHE-ECDSA-AES128-GCM-SHA256", "DEFAULT"))
refused("NO_SHARED_CIPHER", 40, sigalgs=(ECDSA, None))
refused("NO_SHARED_CIPHER", 40, groups=("prime256v1", "secp384r1"))
refused("NO_SHARED_CIPHER", 40, certificate=False)
refused("NO_SHARED_CIPHER", 40, (TLS12, TLS13), certificate=False)
refused("NO_SUITABLE_SIGNATURE_ALGORITHM", 40, sigalgs=(None, ECDSA))
refused("NO_SUITABLE_SIGNATURE_ALGORITHM", 40, (TLS13, TLS13), sigalgs=(ECDSA, None))
refused("NO_SUITABLE_SIGNATURE_ALGORITHM", 40, (TLS13, TLS13), sigalgs=(None, ECDSA))
refused("NO_SUITABLE_KEY_SHARE", 40, (TLS12, TLS13), groups=("prime256v1", "secp384r1"))
refused("UNSUPPORTED_PROTOCOL", 70, server_versions=(TLS13, TLS13))
refused("UNSUPPORTED_PROTOCOL", 70, (TLS13, TLS13), (TLS12, TLS12))
refused("UNSUPPORTED_PROTOCOL", 70, (TLS13, TLS13), certificate=False)
refused("UNSUPPORTED_PROTOCOL", 70, (TLS12, TLS13), (TLS13, TLS13), certificate=False)

for curve, expected in (
    (1, (TypeError, "expected str, bytes or os.PathLike object, not int")),
    (None, (TypeError, "expected str, bytes or os.PathLike object, not NoneType")),
    ("a\0b", (ValueError, "embedded null byte")),
    ("nope", (ValueError, "unknown elliptic curve name 'nope'")),
    (b"nope", (ValueError, "unknown elliptic curve name b'nope'")),
):
    try:
        server_side().set_ecdh_curve(curve)
    except (TypeError, ValueError) as error:
        assert (type(error), str(error)) == expected, curve
    else:
        raise AssertionError(curve)

print("OK")
