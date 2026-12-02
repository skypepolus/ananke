"""Following the tool calls a gateway publishes (its native `events.subscribe`, or GET /v1/moirai/events), for the terminal
and the window.

A gateway publishes `tool_call` and `tool_result` events while it runs a model's MCP tool calls and history searches
(moirai/README.md, "Tool calls"). Nothing is recorded: what is shown is what arrives while the dashboard is
connected, and only when the user has switched the display on (`settings.set_display`).
"""
from __future__ import annotations

import collections
import json
import os
import re
import shlex
import socket
import threading
import urllib.error
import urllib.request

from . import native, procs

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


def proxies(name, installation_paths):
    """The OpenAI proxies running against installation `name`: [{"pid", "host", "port", "url"}], oldest first."""
    found = procs.snapshot({name: installation_paths}, measure=False)[name]["roots"]
    result = []
    for node in sorted(_flatten(found), key=lambda n: n["pid"]):
        if node["kind"] == "proxy":
            host, port = _port_of(node["command"])
            result.append({"pid": node["pid"], "host": host, "port": port, "url": "http://%s:%d" % (host, port)})
    return result


def _socket_of(command, moirai_root):
    """The native socket a gateway's command line says it serves, or None: `--socket PATH`, or `--socket` alone (the default,
    under its MOIRAI_PATH), else the configuration's `socket` (a path or "default")."""
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    value = None
    for index, word in enumerate(words):
        if word == "--socket":
            following = words[index + 1] if index + 1 < len(words) else "-"
            value = following if not following.startswith("-") else "default"
        elif word == "--config" and value is None and index + 1 < len(words):
            try:
                with open(words[index + 1], encoding="utf-8") as source:
                    value = json.load(source).get("socket")
            except (OSError, ValueError, AttributeError):
                pass
    if not value:
        return None
    if value == "default":
        return str(os.path.join(str(moirai_root), "run", "moirai.sock"))
    return _expand(value)


def _expand(path):
    """`~/.moirai` and the like, as the gateway reads them: under the suite home when there is one."""
    from . import suite
    for tree in (".moirae", ".moirai", ".ananke"):
        if path == "~/" + tree or path.startswith("~/" + tree + "/"):
            return str(suite.tree(tree) / path[len("~/" + tree) + 1:])
    return os.path.expanduser(path)


def gateways(name, installation_paths):
    """The gateways running against installation `name` (its paths: {"moirae", "moirai"}): [{"pid", "host", "port", "url",
    "socket", "target"}], oldest first. `url` is the HTTP address; `socket` the native socket the gateway serves, or None;
    `target` what to follow and answer through: `unix:SOCKET` when there is one, else the URL."""
    found = procs.snapshot({name: installation_paths}, measure=False)[name]["roots"]
    result = []
    for node in sorted(_flatten(found), key=lambda n: n["pid"]):
        if node["kind"] != "gateway":
            continue
        host, port = _port_of(node["command"])
        path = _socket_of(node["command"], installation_paths.get("moirai", ""))
        url = "http://%s:%d" % (host, port)
        result.append({"pid": node["pid"], "host": host, "port": port, "url": url, "socket": path,
                       "target": native.PREFIX + path if path else url})
    return result


def events_url(base, conversation=None):
    """Where a gateway's events are, for `follow`: its HTTP stream, or `unix:PATH?conversation=ID` for a socket."""
    if conversation and not re.fullmatch(r"[0-9A-Fa-f]{16}", conversation):
        raise FeedError("a conversation ID is 16 hexadecimal digits")
    if native.is_target(base):
        return base.split("?")[0] + ("?conversation=" + conversation.upper() if conversation else "")
    url = base.rstrip("/") + "/v1/moirai/events"
    if conversation:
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
    return event.get("type") in ("tool_call", "tool_result", "approval_request", "approval_decided")


def _base(url):
    """The gateway's own address from the URL of its event stream (or itself)."""
    if native.is_target(url):
        return url.split("?")[0]
    return url.split("/v1/moirai/", 1)[0].rstrip("/")


def _native_call(base, request):
    path = native.split(base)[0]
    try:
        return native.call(path, request)
    except native.NativeError as error:
        raise FeedError("the gateway answered %s: %s" % (error.code or "an error", error)) from None
    except (OSError, ValueError) as error:
        raise FeedError("cannot reach the gateway at %s: %s" % (path, error)) from None


def _gateway_call(base, method, path, body=None, token=None, timeout=30.0):
    request = urllib.request.Request(
        _base(base) + path, None if body is None else json.dumps(body).encode(), method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    if token:
        request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        message = error.reason
        try:
            message = json.loads(error.read())["error"]["message"]
        except (ValueError, KeyError, TypeError):
            pass
        suffix = " (a bearer token is needed)" if error.code in (401, 403) else ""
        raise FeedError("the gateway answered HTTP %d: %s%s" % (error.code, message, suffix)) from None
    except (OSError, ValueError, urllib.error.URLError) as error:
        raise FeedError("cannot reach the gateway at %s: %s" % (_base(base), getattr(error, "reason", error))) from None


def list_approvals(base, token=None):
    """The questions whether a client's tool call may run that wait for an answer: [{"id", "conversation", "tool",
    "summary", "detail", "can_suspend", ...}], oldest first."""
    if native.is_target(base):
        return _native_call(base, {"op": "approval.list"})["approvals"]
    return _gateway_call(base, "GET", "/v1/moirai/approvals", token=token)["approvals"]


DECISIONS = ("approve", "deny", "suspend")


def answer_approval(base, approval_id, decision, token=None, by="dashboard"):
    """Answers a question: approve, deny, or suspend (approve, and the model is stopped while the command runs). The
    first answer wins; one that came too late is an error saying what the answer was."""
    if decision not in DECISIONS:
        raise FeedError("an answer is approve, deny or suspend")
    if not re.fullmatch(r"[0-9A-Fa-f]{16}", approval_id or ""):
        raise FeedError("an approval ID is 16 hexadecimal digits")
    if native.is_target(base):
        return _native_call(base, {"op": "approval.decide", "id": approval_id.upper(), "decision": decision,
                                   "by": by})["approval"]
    return _gateway_call(base, "POST", "/v1/moirai/approvals/" + approval_id.upper(),
                         {"decision": decision, "by": by}, token)


def format_approval(entry):
    """One line for a question: its ID, the tool and what it asks."""
    return "%s %s %s" % (entry.get("id", "?"), entry.get("tool", "?"), entry.get("summary", ""))


def format_compaction(event):
    """One line for a conversation's compaction that goes on: what it does now and for how long."""
    phase, part, parts = event.get("phase"), event.get("part", 1), event.get("parts", 1)
    if phase == "summarizing":
        what = ("summarizing, part %d of %d" % (part, parts) if event.get("mode") == "runs" and parts > 1
                else "the model summarizes the conversation")
        if event.get("tokens"):
            what += " (%d pieces)" % event["tokens"]
    else:
        what = {"starting": "starting a new session", "reading": "the new session reads the summary"}.get(phase, phase)
    return "compacting %s: %s, %.0f s" % (str(event.get("conversation", "?"))[:8], what, float(event.get("seconds", 0)))


def format_event(event):
    """One line for an event: the time, the call's number, the tool and what it was given or answered."""
    clock = str(event.get("time", ""))[11:19]
    number = event.get("call", "?")
    tool = event.get("tool", "?")
    if event.get("type") == "approval_request":
        return "%s ? asks %s%s" % (clock, format_approval(event), "  (can suspend the model)" if event.get("can_suspend") else "")
    if event.get("type") == "approval_decided":
        return "%s ? answered %s: %s%s" % (clock, event.get("approval", "?"), event.get("state", "?"),
                                          " by " + event["by"] if event.get("by") else "")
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
    if native.is_target(url):
        path, query = native.split(url)
        conversation = query.partition("conversation=")[2] or None
        for frame in native.events(path, conversation, opened, stop):
            handler(frame.get("type", ""), {key: value for key, value in frame.items() if key != "event"})
        return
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
    sock = getattr(response, "sock", None) or getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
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
        self.approvals = {}    # the questions waiting for an answer, by ID
        self.compactions = {}  # the conversations being compacted, by ID: the latest event of each
        self.status = "connecting"
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._response = None

    def _handle(self, name, data):
        if data.get("type") == "compaction_progress":
            with self._lock:
                if data.get("phase") in ("done", "failed"):
                    self.compactions.pop(data.get("conversation"), None)
                else:
                    self.compactions[data.get("conversation")] = data
        elif is_tool_event(data):
            with self._lock:
                self.events.append(data)
                if data.get("type") == "approval_request":
                    self.approvals[data.get("approval")] = data
                elif data.get("type") == "approval_decided":
                    self.approvals.pop(data.get("approval"), None)

    def _opened(self, response):
        self._response = response
        self.status = "connected"
        try:    # the questions that were asked before this connection
            found = list_approvals(self.url, self.token)
        except FeedError:
            return
        with self._lock:
            for entry in found:
                self.approvals.setdefault(entry["id"], dict(entry, approval=entry["id"]))

    def compacting(self):
        """The compactions that go on, oldest first: each is its latest `compaction_progress` event."""
        with self._lock:
            return list(self.compactions.values())

    def pending(self):
        """The questions waiting for an answer, oldest first."""
        with self._lock:
            return list(self.approvals.values())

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
            except native.NativeError as error:
                self.status = "refused: %s" % error
            except (OSError, ValueError, urllib.error.URLError) as error:
                self.status = "not connected: %s" % getattr(error, "reason", error)
            self._response = None
            self._halt.wait(RETRY_SECONDS)
