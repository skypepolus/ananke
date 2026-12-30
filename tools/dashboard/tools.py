"""Following the reasoning, tool calls and compaction progress a gateway publishes.

A gateway publishes bounded `reasoning` chunks, `tool_call` / `tool_result` events and `compaction_progress`
while it runs a model.
Nothing is recorded: what is shown is what arrives while the dashboard is connected, and only when the user has switched
the display on (`settings.set_display`).
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import threading

from . import native, procs, settings

DEFAULT_PROXY_PORT = settings.DEFAULT_PROXY_PORT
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
    """(host, port) a proxy's command line says it listens on: --host and --port, else the configuration's."""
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
        number = int(port) if port is not None else DEFAULT_PROXY_PORT
    except ValueError:
        number = DEFAULT_PROXY_PORT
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


def _model_of(command):
    """The model selected in the gateway's launch config."""
    return procs._gateway_model(command)


def _expand(path):
    """`~/.moirai` and the like, as the gateway reads them: under the suite home when there is one."""
    from . import suite
    for tree in (".moirae", ".moirai", ".ananke"):
        if path == "~/" + tree or path.startswith("~/" + tree + "/"):
            return str(suite.tree(tree) / path[len("~/" + tree) + 1:])
    return os.path.expanduser(path)


def default_socket(moirai_root):
    return str(os.path.join(str(moirai_root), "run", "moirai.sock"))


def gateways(name, installation_paths):
    """The gateways running against installation `name`: pid, socket, target and selected model, oldest first."""
    found = procs.snapshot({name: installation_paths}, measure=False)[name]["roots"]
    result = []
    for node in sorted(_flatten(found), key=lambda n: n["pid"]):
        if node["kind"] != "gateway":
            continue
        path = _socket_of(node["command"], installation_paths.get("moirai", "")) or default_socket(
            installation_paths.get("moirai", ""))
        active = next((
            child for child in _flatten([node])
            if child.get("kind") == "engine" and child.get("model")
        ), None)
        result.append({
            "pid": node["pid"], "socket": path, "target": native.PREFIX + path,
            "model": active.get("model") if active else None,
            "precision": active.get("precision") if active else None,
            "default_model": node.get("default_model") or _model_of(node["command"]),
        })
    return result


def events_target(target, conversation=None):
    """Where a gateway's events are, for `follow`: `unix:PATH`, with `?conversation=ID` for one conversation's."""
    if conversation and not re.fullmatch(r"[0-9A-Fa-f]{16}", conversation):
        raise FeedError("a conversation ID is 16 hexadecimal digits")
    target = _target(target)
    return target.split("?")[0] + ("?conversation=" + conversation.upper() if conversation else "")


def _target(target):
    """`unix:PATH`, from that or a bare socket path."""
    if native.is_target(target):
        return target
    if isinstance(target, str) and target.startswith("/"):
        return native.PREFIX + target
    raise FeedError("a gateway is named by its socket, unix:PATH (%s)" % target)


def is_tool_event(event):
    return event.get("type") in (
        "reasoning", "tool_call", "tool_result", "compaction_progress", "context_usage",
        "approval_request", "approval_decided")


def _native_call(base, request):
    path = native.split(base)[0]
    try:
        return native.call(path, request)
    except native.NativeError as error:
        raise FeedError("the gateway answered %s: %s" % (error.code or "an error", error)) from None
    except (OSError, ValueError) as error:
        raise FeedError("cannot reach the gateway at %s: %s" % (path, error)) from None


def native_admin():
    explicit = os.environ.get("ANANKE_ADMIN")
    if explicit:
        if not os.path.isfile(explicit) or not os.access(explicit, os.X_OK):
            raise FeedError("ANANKE_ADMIN is not executable: %s" % explicit)
        return explicit
    root = os.environ.get("MOIRAI_PATH")
    if not root and os.environ.get("MYTH_OF_ER_HOME"):
        root = os.path.join(os.environ["MYTH_OF_ER_HOME"], ".moirai")
    if not root:
        root = os.path.join(os.path.expanduser("~"), ".moirai")
    candidates = [Path(root) / "bin" / "ananke-admin"]
    candidates.append(Path(__file__).resolve().parents[2] / "build" / "ananke-admin")
    return next((str(path) for path in candidates if path.is_file() and os.access(path, os.X_OK)), None)


def _admin_approval_call(target, decision=None, approval_id=None):
    executable = native_admin()
    if executable is None:
        return None
    path = native.split(_target(target))[0]
    arguments = [executable, "approvals", "--socket", path, "--json"]
    if decision:
        arguments.extend(["--" + decision, approval_id])
    try:
        result = subprocess.run(arguments, text=True, capture_output=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise FeedError("cannot run native approval backend: %s" % error) from None
    if result.returncode:
        raise FeedError(result.stderr.strip() or "native approval backend exited %d" % result.returncode)
    try:
        reply = json.loads(result.stdout)
        return reply["approval" if decision else "approvals"]
    except (ValueError, KeyError, TypeError) as error:
        raise FeedError("invalid native approval reply: %s" % error) from None


def list_approvals(target):
    """The questions whether a client's tool call may run that wait for an answer: [{"id", "conversation", "tool",
    "summary", "detail", "can_suspend", ...}], oldest first."""
    result = _admin_approval_call(target)
    return result if result is not None else _native_call(_target(target), {"op": "approval.list"})["approvals"]


DECISIONS = ("approve", "deny", "suspend")


def answer_approval(target, approval_id, decision, by="dashboard"):
    """Answers a question: approve, deny, or suspend (approve, and the model is stopped while the command runs). The
    first answer wins; one that came too late is an error saying what the answer was."""
    if decision not in DECISIONS:
        raise FeedError("an answer is approve, deny or suspend")
    if not re.fullmatch(r"[0-9A-Fa-f]{16}", approval_id or ""):
        raise FeedError("an approval ID is 16 hexadecimal digits")
    if by == "dashboard":
        result = _admin_approval_call(target, decision, approval_id)
        if result is not None:
            return result
    return _native_call(_target(target), {"op": "approval.decide", "id": approval_id.upper(), "decision": decision,
                                          "by": by})["approval"]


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

def format_context(event):
    """One line for the real token usage of the active engine session."""
    used = int(event.get("used_tokens", 0))
    total = int(event.get("context_tokens", 0))
    return "context %s: %.1f%% (%d / %d tokens)%s" % (
        str(event.get("conversation", "?"))[-4:], float(event.get("percent", 0)),
        used, total, " " + event["model"] if event.get("model") else "")


def format_event(event):
    """One compact line for live model activity."""
    clock = str(event.get("time", ""))[11:19]
    if event.get("type") == "compaction_progress":
        return "%s %s" % (clock, format_compaction(event))
    if event.get("type") == "context_usage":
        return "%s %s" % (clock, format_context(event))
    number = event.get("call", "?")
    tool = event.get("tool", "?")
    if event.get("type") == "approval_request":
        return "%s ? asks %s%s" % (clock, format_approval(event), "  (can suspend the model)" if event.get("can_suspend") else "")
    if event.get("type") == "approval_decided":
        return "%s ? answered %s: %s%s" % (clock, event.get("approval", "?"), event.get("state", "?"),
                                          " by " + event["by"] if event.get("by") else "")
    if event.get("type") == "reasoning":
        text = " ".join(str(event.get("text", "")).split())
        label = "compaction reasoning" if event.get("purpose") == "compaction" else "reasoning"
        return "%s ~ %s [%s] %s" % (
            clock, label, str(event.get("conversation", "?"))[-4:], text)
    if event.get("type") == "tool_call":
        owner = "client " if event.get("owner") == "client" else ""
        return "%s > %s#%s %s %s" % (clock, owner, number, tool, event.get("arguments", ""))
    status = "ok  " if event.get("ok") else "FAIL"
    return "%s %s #%s %s %.2fs %s" % (clock, status, number, tool, float(event.get("seconds", 0)),
                                        event.get("result", ""))


def follow(target, handler, stop=None, opened=None):
    """Reads one connection's events into `handler(event_name, data)` until it ends or `stop` is set.

    `target` is `unix:PATH`, with `?conversation=ID` to follow one conversation. `opened(exchange)` is called once the
    gateway has accepted the subscription.
    """
    path, query = native.split(_target(target))
    conversation = query.partition("conversation=")[2] or None
    for frame in native.events(path, conversation, opened, stop):
        handler(frame.get("type", ""), {key: value for key, value in frame.items() if key != "event"})


def _abort(exchange):
    """Ends a read of `exchange` that another thread is blocked in: closing the socket would not wake it, but shutting
    it down gives it end-of-file."""
    sock = getattr(exchange, "sock", None)
    if sock is None:
        return
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


class ToolFeed(threading.Thread):
    """A background reader of one gateway's live model events; reconnects until stopped."""

    def __init__(self, target, keep=KEEP):
        super().__init__(name="ananke-tool-feed", daemon=True)
        self.target = target
        self.events = collections.deque(maxlen=keep)
        self.approvals = {}    # the questions waiting for an answer, by ID
        self.compactions = {}  # the conversations being compacted, by ID: the latest event of each
        self.context = None    # latest real engine-context usage
        self.status = "connecting"
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._exchange = None

    def _handle(self, name, data):
        if data.get("type") == "context_usage":
            with self._lock:
                self.context = data
        elif data.get("type") == "compaction_progress":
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

    def _opened(self, exchange):
        self._exchange = exchange
        self.status = "connected"
        try:    # the questions that were asked before this connection
            found = list_approvals(self.target)
        except FeedError:
            return
        with self._lock:
            for entry in found:
                self.approvals.setdefault(entry["id"], dict(entry, approval=entry["id"]))

    def compacting(self):
        """The compactions that go on, oldest first: each is its latest `compaction_progress` event."""
        with self._lock:
            return list(self.compactions.values())

    def latest_context(self):
        with self._lock:
            return self.context

    def pending(self):
        """The questions waiting for an answer, oldest first."""
        with self._lock:
            return list(self.approvals.values())

    def snapshot(self):
        with self._lock:
            return list(self.events), self.status

    def stop(self):
        self._halt.set()
        _abort(self._exchange)

    def run(self):
        while not self._halt.is_set():
            try:
                self.status = "connecting"
                follow(self.target, self._handle, self._halt, opened=self._opened)
                self.status = "disconnected"
            except native.NativeError as error:
                self.status = "refused: %s" % error
            except (OSError, ValueError, FeedError) as error:
                self.status = "not connected: %s" % error
            self._exchange = None
            self._halt.wait(RETRY_SECONDS)
