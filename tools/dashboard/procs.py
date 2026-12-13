"""The processes of each installation, as trees, with the memory they hold.

A proxy (`moirai-proxy`, the OpenAI-compatible front of a gateway) is a root of its own, and so is a gateway (`moirai` or
`python -m moirai`), the root of a tree: it starts an engine's session tools, input and
output frontends and the backend, and its MCP servers. An engine started by hand has no gateway and is a root of its
own. A process belongs to the installation whose MOIRAE_PATH it was started with (the default tree when it has none),
or, for the engines, whose `session/` holds the `--session-id` they were given.

RSS says little about an engine: its weights are Metal buffers, not resident pages of the process. The footprint
macOS reports (`footprint`, which counts the graphics memory a process holds) is what is shown, with RSS beside it.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import struct
import subprocess
from pathlib import Path

ENGINE = re.compile(r"^(\S*/)?\w[\w.-]*_(backend|input_frontend|output_frontend|session_create|shutdown)$")
GATEWAY = re.compile(r"^(\S*/)?moirai$")
PROXY = re.compile(r"^(\S*/)?moirai-proxy$")
MCP = re.compile(r"^(\S*/)?moirai-(timers|clock|reflection|history)$")
WORKER = re.compile(r"^(?:\S*/)?er-(?:state|native|proxy)-(?:worker|client)$")
PYTHON = re.compile(r"^(\S*/)?python[\d.]*$", re.IGNORECASE)
SESSION_ID = re.compile(r"--session-id\s+([0-9A-Fa-f]{16})")


def _ps():
    """[(pid, ppid, rss_kb, elapsed, command)] of every process of this user."""
    out = subprocess.run(["ps", "-U", str(os.getuid()), "-o", "pid=,ppid=,rss=,etime=,command="],
                         capture_output=True, text=True, timeout=20).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) == 5 and parts[0].isdigit():
            rows.append((int(parts[0]), int(parts[1]), int(parts[2]), parts[3], parts[4]))
    return rows


def _environment(pid):
    """MOIRAE_PATH, MOIRAI_PATH and MYTH_OF_ER_HOME of a process, from `ps eww` (readable for one's own processes)."""
    out = subprocess.run(["ps", "eww", "-p", str(pid), "-o", "command="], capture_output=True, text=True,
                         timeout=10).stdout
    found = {}
    for name in ("MOIRAE_PATH", "MOIRAI_PATH", "MYTH_OF_ER_HOME"):
        match = re.search(r"(?:^|\s)%s=(\S+)" % name, out)
        if match:
            found[name] = match.group(1)
    return found


def footprints(pids):
    """{pid: {"footprint": bytes, "graphics": bytes}} from `footprint`; processes it cannot read are left out."""
    if not pids:
        return {}
    result = {}
    for start in range(0, len(pids), 40):
        chunk = pids[start:start + 40]
        command = ["footprint", "--format", "bytes"]
        for pid in chunk:
            command += ["-p", str(pid)]
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            return result
        current = None
        for line in out.splitlines():
            head = re.match(r"^.+? \[(\d+)\]: .*Footprint: (\d+) B", line)
            if head:
                current = int(head.group(1))
                result[current] = {"footprint": int(head.group(2)), "graphics": 0}
                continue
            row = re.match(r"^\s*(\d+) B\s+\d+ B\s+\d+ B\s+\d+\s+(.+?)\s*$", line)
            if row and current is not None and row.group(2).startswith("IOAccelerator"):
                result[current]["graphics"] += int(row.group(1))
    return result


def kind_of(command):
    """"gateway", "proxy", "engine", "mcp" or "" for a command line."""
    words = command.split()
    if not words:
        return ""
    program = words[0]
    if WORKER.match(program):
        return "worker"
    if MCP.match(program):
        return "mcp"
    if ENGINE.match(program):
        return "engine"
    if GATEWAY.match(program):
        return "gateway"
    if PROXY.match(program):
        return "proxy"
    if PYTHON.match(program):
        # python -m moirai ..., or a script of the history and reflection MCP servers
        for index, word in enumerate(words[1:], 1):
            if word == "-m" and index + 1 < len(words):
                module = words[index + 1]
                return "gateway" if module == "moirai" else "proxy" if module in ("moirai.proxy", "moirai_proxy.proxy") else ""
            if not word.startswith("-"):
                if os.path.basename(word) in ("moirai_proxy_main.py", "moirai-proxy"):    # what the installed launcher runs
                    return "proxy"
                return "mcp" if re.search(r"(history|reflection)_mcp", word) else ""
    return ""


def _gateway_model(command):
    """The default model in a running gateway's --config, or None when it cannot be read."""
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    for index, word in enumerate(words):
        if word != "--config" or index + 1 >= len(words):
            continue
        try:
            with open(words[index + 1], encoding="utf-8") as source:
                model = json.load(source).get("default_model")
            return model if isinstance(model, str) and model else None
        except (OSError, ValueError, AttributeError):
            return None
    return None


def _engine_model(command, moirae_root):
    """The model and precision recorded by the engine session."""
    match = SESSION_ID.search(command)
    if not match:
        return None, None
    try:
        data = (Path(moirae_root) / "session" / match.group(1).upper() /
                "context.meta").read_bytes()
    except OSError:
        return None, None
    if len(data) < 16 or data[:8] != b"MOIRAE01":
        return None, None
    version, size = struct.unpack_from("<II", data, 8)
    if version != 4 or size > 1024 or size < 96 or len(data) < size:
        return None, None
    data = data[:size]
    # The version-4 session metadata ends in model[64] and precision[32].
    try:
        model = data[size - 96:size - 32].split(b"\0", 1)[0].decode("utf-8", "strict")
        precision = data[size - 32:size].split(b"\0", 1)[0].decode("utf-8", "strict")
    except UnicodeError:
        return None, None
    return (model or None), (precision or None)


def _contains(root, path):
    root = os.path.realpath(root)
    path = os.path.realpath(path)
    return path == root or path.startswith(root.rstrip("/") + "/")


def snapshot(installations, measure=True):
    """Process trees by installation.

    `installations` maps a name to {"moirae": path, "moirai": path}; the one named "default" takes the processes that
    carry neither MOIRAE_PATH nor MYTH_OF_ER_HOME. Returns {name: {"roots": [node], "footprint": bytes, "rss": bytes, "count": n}}, a node being
    {"pid", "name", "kind", "rss", "elapsed", "command", "footprint", "graphics", "children": [node]}.
    """
    rows = _ps()
    by_pid = {pid: (ppid, rss, etime, command) for pid, ppid, rss, etime, command in rows}
    relevant = {pid for pid, (_, _, _, command) in by_pid.items() if kind_of(command)}
    sessions = {name: {e for e in _session_ids(trees["moirae"])} for name, trees in installations.items()}

    owner = {}
    for pid in relevant:
        command = by_pid[pid][3]
        match = SESSION_ID.search(command)
        name = None
        if match:
            for installation, ids in sessions.items():
                if match.group(1).upper() in ids:
                    name = installation
        if name is None:
            environment = _environment(pid) if kind_of(command) in ("gateway", "proxy", "mcp", "worker") else {}
            path = environment.get("MOIRAE_PATH")
            if not path and environment.get("MYTH_OF_ER_HOME"):
                path = environment["MYTH_OF_ER_HOME"].rstrip("/") + "/.moirae"    # the tree it takes without MOIRAE_PATH
            if path:
                for installation, trees in installations.items():
                    if _contains(trees["moirae"], path):
                        name = installation
            elif "default" in installations:
                name = "default"
        if name is not None:
            owner[pid] = name

    # A child that is a member of the same installation hangs under its parent when that is one too.
    children = {}
    for pid in owner:
        children.setdefault(by_pid[pid][0], []).append(pid)
    measured = footprints(sorted(owner)) if measure else {}

    def node(pid):
        ppid, rss, etime, command = by_pid[pid]
        info = measured.get(pid, {})
        kind = kind_of(command)
        model = precision = None
        if kind == "engine":
            model, precision = _engine_model(
                command, installations[owner[pid]]["moirae"])
        return {"pid": pid, "name": os.path.basename(command.split()[0]) if command else "", "kind": kind_of(command),
                "rss": rss * 1024, "elapsed": etime, "command": command,
                "model": model, "precision": precision,
                "default_model": _gateway_model(command) if kind == "gateway" else None,
                "footprint": info.get("footprint", rss * 1024), "graphics": info.get("graphics", 0),
                "measured": pid in measured, "children": [node(c) for c in sorted(children.get(pid, []))]}

    result = {name: {"roots": [], "footprint": 0, "rss": 0, "count": 0} for name in installations}
    for pid, name in sorted(owner.items()):
        if owner.get(by_pid[pid][0]) == name:
            continue    # reached through its parent
        tree = node(pid)
        result[name]["roots"].append(tree)
    for entry in result.values():
        stack = list(entry["roots"])
        while stack:
            current = stack.pop()
            entry["footprint"] += current["footprint"]
            entry["rss"] += current["rss"]
            entry["count"] += 1
            stack += current["children"]
    return result


def _session_ids(moirae_root):
    try:
        return {e.name.upper() for e in os.scandir(os.path.join(moirae_root, "session")) if len(e.name) == 16}
    except OSError:
        return set()
