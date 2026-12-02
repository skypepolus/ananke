"""A gateway's native protocol (moirai/NATIVE_PROTOCOL.md) from the dashboard's side: frames over its Unix socket.

A gateway that serves a socket is named by a target, `unix:PATH` (with `?conversation=ID` to filter its events), where an
HTTP gateway is `http://HOST:PORT`. Length-prefixed JSON, one exchange per connection; standard library only.
"""
from __future__ import annotations

import json
import socket
import struct

PREFIX = "unix:"
PROTOCOL = 1
MAX_FRAME = 32 * 1024 * 1024


class NativeError(Exception):
    """The gateway refused: `code` is the protocol's, `error` the whole error object."""

    def __init__(self, error):
        error = error if isinstance(error, dict) else {}
        super().__init__(str(error.get("message") or "the gateway failed"))
        self.code = error.get("code")
        self.error = error


def is_target(target):
    return isinstance(target, str) and target.startswith(PREFIX)


def split(target):
    """(socket path, query) of a `unix:` target."""
    path, _, query = target[len(PREFIX):].partition("?")
    return path, query


def _read_exactly(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            raise ConnectionError("the gateway closed the connection")
        data.extend(chunk)
    return bytes(data)


class Exchange:
    """One request frame out, then frames in until the gateway closes. `sock` is there to be shut down by whoever must
    wake a reader blocked in `frame`."""

    def __init__(self, path, request, timeout=None):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.sock.settimeout(10)
            self.sock.connect(path)
            body = json.dumps(dict({"v": PROTOCOL}, **request), ensure_ascii=False,
                              separators=(",", ":")).encode("utf-8")
            self.sock.sendall(struct.pack(">I", len(body)) + body)
            self.sock.settimeout(timeout)
        except OSError:
            self.close()
            raise

    def frame(self):
        """The next frame, or None when the gateway has closed the connection."""
        header = self.sock.recv(4)
        if not header:
            return None
        if len(header) < 4:
            header += _read_exactly(self.sock, 4 - len(header))
        length = struct.unpack(">I", header)[0]
        if not 0 < length <= MAX_FRAME:
            raise ValueError("the gateway sent a bad frame")
        return json.loads(_read_exactly(self.sock, length).decode("utf-8"))

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def call(path, request, timeout=30.0):
    """The reply of a unary operation, or NativeError. A gateway that is not there is an OSError."""
    exchange = Exchange(path, request, timeout)
    try:
        frame = exchange.frame()
    finally:
        exchange.close()
    if frame is None:
        raise ConnectionError("the gateway closed the connection")
    if not frame.get("ok"):
        raise NativeError(frame.get("error"))
    return frame


def events(path, conversation=None, opened=None, stop=None, poll=1.0):
    """Yields the event objects of the gateway (`{"event": "gateway", "type": ..., ...}`) until it closes the connection
    or `stop` is set. `opened(exchange)` is called once the subscription exists."""
    import select
    request = {"op": "events.subscribe"}
    if conversation:
        request["conversation"] = conversation
    exchange = Exchange(path, request)
    try:
        first = exchange.frame()
        if first is None or first.get("event") != "subscribed":
            raise NativeError((first or {}).get("error"))
        if opened is not None:
            opened(exchange)
        while stop is None or not stop.is_set():
            if not select.select([exchange.sock], [], [], poll)[0]:
                continue
            frame = exchange.frame()
            if frame is None:
                return
            if frame.get("event") == "gateway":
                yield frame
    finally:
        exchange.close()
