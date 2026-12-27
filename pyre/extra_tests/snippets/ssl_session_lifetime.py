# pyre-check: gate=1
# pyre-check: requires-modules=_ssl
# PyPy _stdssl.SSLSession.__new__ retains ssl.ctx as self._ctx. A session
# must keep its Python context alive after the original connection is gone.
import ctypes
import gc
import os
import socket
import ssl
import weakref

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

print("OK")
