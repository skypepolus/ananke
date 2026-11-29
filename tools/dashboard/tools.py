"""Following the tool calls a gateway publishes (GET /v1/moirai/events), for the terminal and the window.

A gateway publishes `tool_call` and `tool_result` events while it runs a model's MCP tool calls and history searches
(moirai/README.md, "Tool calls"). Nothing is recorded: what is shown is what arrives while the dashboard is
connected, and only when the user has switched the display on (`settings.set_display`).
"""
from __future__ import annotations

import collections
import json
import re
import shlex
import socket
import threading
import urllib.error
import urllib.request

from . import procs

DEFAULT_PORT = 8080
KEEP = 200
RETRY_SECONDS = 2.0


class FeedError(Exception):
    pass


def _flatten(roots):
    stack, found = list(roots), []
    while stack:
        node = stack.pop()
        found.append(node)
        stack += node["children"]
    return found


def _port_of(command):
    """(host, port) a gateway's command line says it listens on: --host and --port, else the configuration's."""
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    options = {}
    for index, word in enumerate(words[:-1]):
        if word in ("--host", "--port", "--config"):
            options[word] = words[index + 1]
    host, port = options.get("--host"), options.get("--port")
    if (host is None or port is None) and options.get("--config"):
        try:
            with open(options["--config"], encoding="utf-8") as source:
                config = json.load(source)
            host = host or config.get("host")
            port = port or config.get("port")
        except (OSError, ValueError):
            pass
    try:
        number = int(port) if port is not None else DEFAULT_PORT
    except ValueError:
        number = DEFAULT_PORT
    host = host if host and host not in ("0.0.0.0", "::") else "127.0.0.1"
    return host, number


def gateways(name, installation_paths):
    """The gateways running against installation `name` (its paths: {"moirae", "moirai"}): [{"pid", "host",
    "port", "url"}], oldest first."""
    found = procs.snapshot({name: installation_paths}, measure=False)[name]["roots"]
    result = []
    for node in sorted(_flatten(found), key=lambda n: n["pid"]):
        if node["kind"] != "gateway":
            continue
        host, port = _port_of(node["command"])
        result.append({"pid": node["pid"], "host": host, "port": port, "url": "http://%s:%d" % (host, port)})
    return result


def events_url(base, conversation=None):
    url = base.rstrip("/") + "/v1/moirai/events"
    if conversation:
        if not re.fullmatch(r"[0-9A-Fa-f]{16}", conversation):
            raise FeedError("a conversation ID is 16 hexadecimal digits")
        url += "?conversation=" + conversation.upper()
    return url


def parse_stream(lines):
    """Yields (event name, data) from the lines (bytes or str) of a server-sent event stream."""
    name = data = None
    for raw in lines:
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        line = line.rstrip("\r\n")
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            try:
                data = json.loads(line[5:].strip())
            except ValueError:
                data = None
        elif not line:
            if data is not None and isinstance(data, dict):
                yield name or data.get("type", ""), data
            name = data = None


def is_tool_event(event):
    return event.get("type") in ("tool_call", "tool_result")


def format_event(event):
    """One line for an event: the time, the call's number, the tool and what it was given or answered."""
    clock = str(event.get("time", ""))[11:19]
    number = event.get("call", "?")
    tool = event.get("tool", "?")
    if event.get("type") == "tool_call":
        return "%s > #%s %s %s" % (clock, number, tool, event.get("arguments", ""))
    status = "ok  " if event.get("ok") else "FAIL"
    return "%s %s #%s %s %.2fs %s" % (clock, status, number, tool, float(event.get("seconds", 0)),
                                        event.get("result", ""))


def follow(url, handler, token=None, stop=None, timeout=30.0, opened=None):
    """Reads one connection's events into `handler(event_name, data)` until it ends or `stop` is set.

    `opened(response)` is called once the gateway has accepted the connection. The gateway sends a comment every 15
    seconds, so a silence longer than `timeout` is a dead connection.
    """
    request = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
    if token:
        request.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if opened is not None:
            opened(response)
        for name, data in parse_stream(response):
            handler(name, data)
            if stop is not None and stop.is_set():
                return


def _abort(response):
    """Ends a read of `response` that another thread is blocked in: closing the file would not wake it, but shutting
    the socket down gives it end-of-file."""
    sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class ToolFeed(threading.Thread):
    """A background reader of one gateway's tool-call events; reconnects until stopped."""

    def __init__(self, url, token=None, keep=KEEP):
        super().__init__(name="ananke-tool-feed", daemon=True)
        self.url = url
        self.token = token
        self.events = collections.deque(maxlen=keep)
        self.status = "connecting"
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._response = None

    def _handle(self, name, data):
        if is_tool_event(data):
            with self._lock:
                self.events.append(data)

    def _opened(self, response):
        self._response = response
        self.status = "connected"

    def snapshot(self):
        with self._lock:
            return list(self.events), self.status

    def stop(self):
        self._halt.set()
        _abort(self._response)

    def run(self):
        while not self._halt.is_set():
            try:
                self.status = "connecting"
                follow(self.url, self._handle, self.token, self._halt, opened=self._opened)
                self.status = "disconnected"
            except urllib.error.HTTPError as error:
                self.status = "refused: HTTP %d%s" % (error.code, " (a bearer token is needed)" if error.code in
                                                      (401, 403) else "")
            except (OSError, ValueError, urllib.error.URLError) as error:
                self.status = "not connected: %s" % getattr(error, "reason", error)
            self._response = None
            self._halt.wait(RETRY_SECONDS)
