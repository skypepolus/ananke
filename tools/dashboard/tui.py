"""The terminal dashboard (curses).

    python3 tools/ananke_dash.py tui

Keys: up/down select, r auto-refresh on/off, i refresh interval, g refresh now, c clone the default installation
into a sandbox, a attach a sandbox, d detach, f forget, o export the selected installation's conversations and
settings, l import an export into a new sandbox, p edit the default system prompt, m turn a built-in MCP server
on or off, x show how to run a gateway by hand, u start a gateway for the selected installation (detached; it keeps running
when the dashboard quits) and h stop it, s conversations (e edits the system prompt of one that no
gateway has open), v the questions a client asks the gateway whether its tool calls may run (y approves, n denies, s approves and stops the model meanwhile), w set the port of the OpenAI proxy that u starts beside the gateway (8888 unless set; off for none; h stops both), A switch the gateway allocator between system and Proteus, z cycle the idle suspend of a model that waits for its client's tool results (off, 60, 120, 300, 600 s), Z toggle stopping the model after every client tool-call reply, Y toggle stopping the model after every turn,
t show or hide the realtime reasoning and tool calls of the selected installation's gateway (followed through its native
socket), n the models that can be installed (i installs one after
you accept its license, k cancels), q quit.
"""
from __future__ import annotations

import curses
import os
import shlex
import subprocess
import tempfile
import time

from . import api, disk, procs, registry, sessions, settings, tools
from . import install as installing
from . import clone as cloning
from . import gateway as gatewaying
from . import transfer
from .cli import human

INTERVALS = (1, 2, 5, 10)
SCAN_EVERY = 20.0    # seconds between reads of the trees when only the processes are refreshing


class State:
    """What the screen shows: the last readings, the selection and the message line."""

    def __init__(self, home=None):
        self.home = home
        self.scan = {"installations": []}
        self.processes = {}
        self.selected = 0
        self.auto = True
        self.interval = 2
        self.message = ""
        self.scanned = 0.0
        self.refreshed = 0.0
        self.view = "main"          # "main", "sessions", "models" or "approvals"
        self.approvals = []         # the questions waiting for an answer (view "approvals")
        self.approval = 0
        self.approvals_read = 0.0
        self.models = []
        self.model = 0
        self.job = None             # the InstallJob while weights are being installed
        self.queued = []            # installs that follow it: (installation, model, precisions, license ID)
        self.job_model = self.job_target = ""
        self.feed = None            # the ToolFeed while the display is on and a gateway runs
        self.feed_url = None
        self.feed_note = ""
        self.conversations = []
        self.conversation = 0

    def names(self):
        return [e["name"] for e in self.scan["installations"]]

    def current(self):
        entries = self.scan["installations"]
        return entries[self.selected] if 0 <= self.selected < len(entries) else None

    def read_scan(self):
        self.scan = api.snapshot(self.home, with_processes=False)
        self.scanned = time.time()
        self.selected = min(self.selected, max(0, len(self.scan["installations"]) - 1))

    def read_processes(self):
        live = {e["name"]: _paths(e, self.home) for e in self.scan["installations"]
                if e["state"] in ("default", "attached")}
        self.processes = procs.snapshot(live)
        self.refreshed = time.time()

    def refresh(self, force=False):
        if force or not self.scan["installations"] or time.time() - self.scanned > SCAN_EVERY:
            self.read_scan()
        self.read_processes()
        self.sync_feed()

    def sync_feed(self):
        """Keeps one connection to the gateway while its live activity display is on."""
        entry = self.current()
        wanted = None
        if entry is not None and (entry.get("settings") or {}).get("tool_calls") and entry["state"] in (
                "default", "attached"):
            try:
                running = api.gateways(entry["name"], self.home)
            except (registry.RegistryError, OSError):
                running = []
            wanted = running[0]["target"] if running else None
            self.feed_note = "" if running else "no gateway is running against %s" % entry["name"]
        else:
            self.feed_note = ""
        if wanted != self.feed_url:
            if self.feed is not None:
                self.feed.stop()
            self.feed = None
            self.feed_url = wanted
            if wanted:
                self.feed = tools.ToolFeed(wanted)
                self.feed.start()

    def close(self):
        if self.feed is not None:
            self.feed.stop()
            self.feed = None
        if self.job is not None and self.job.is_alive():
            self.job.cancel()
            self.job.join(timeout=30)

    def poll_job(self):
        """Notices that the install has ended: says how, and rescans what is installed."""
        if self.job is None or self.job.is_alive():
            return
        state = self.job.state()
        self.message = ("! install of %s failed: %s" % (self.job_model, state["error"]) if state["error"] else
                        "install of %s cancelled" % self.job_model if state["cancelled"] else
                        "installed %s into %s" % (self.job_model, self.job_target))
        self.job = None
        failed = bool(state["error"] or state["cancelled"])
        while self.queued and not failed:
            target, model, precisions, accept = self.queued.pop(0)
            try:
                self.job = api.start_install(target, model, precisions, accept, None, False, self.home)
            except (registry.RegistryError, installing.InstallError, OSError) as error:
                self.message += "; ! %s was not installed: %s" % (model, error)
                continue
            self.job_model, self.job_target = model, target
            self.message += "; installing %s next" % model
            break
        if failed:
            self.queued = []
        self.read_scan()
        if self.view == "models":
            self.read_models()

    def read_models(self):
        entry = self.current()
        try:
            self.models = api.models(entry["name"], self.home) if entry is not None else []
        except (registry.RegistryError, OSError) as error:
            self.models, self.message = [], "! %s" % error
        self.model = min(self.model, max(0, len(self.models) - 1))


def _paths(entry, home):
    if entry["name"] == "default":
        return api.default_install(home)
    sandbox = registry.get(entry["name"])
    return {"moirae": sandbox.moirae, "moirai": sandbox.moirai}


def _fit(text, width):
    return text if len(text) <= width else text[:max(0, width - 1)] + "…"


def _process_lines(node, depth, out, width):
    out.append((_fit("%s%-8s %6d  %10s  rss %9s  %s" % ("  " * depth, node["kind"], node["pid"],
                                                          human(node["footprint"]), human(node["rss"]),
                                                          node["name"]), width), ""))
    for child in node["children"]:
        _process_lines(child, depth + 1, out, width)


def _running_model(group):
    stack = list(group.get("roots", [])) if group else []
    while stack:
        node = stack.pop()
        if node.get("kind") == "engine" and node.get("model"):
            return node["model"]
        stack.extend(node.get("children", []))
    return None


def _gateway_default(group):
    stack = list(group.get("roots", [])) if group else []
    while stack:
        node = stack.pop()
        if node.get("kind") == "gateway" and node.get("default_model"):
            return node["default_model"]
        stack.extend(node.get("children", []))
    return None


def render(state, width, height):
    """The screen as [(text, attribute)]; attribute is "", "title", "selected", "dim", "warn" or "ok"."""
    if state.view == "sessions":
        return _render_sessions(state, width, height)
    if state.view == "models":
        return _render_models(state, width, height)
    if state.view == "approvals":
        return _render_approvals(state, width, height)
    return _render_main(state, width, height)


def _read_approvals(state):
    """Reads the questions waiting at the selected installation's gateway into the state."""
    entry = state.current()
    try:
        state.approvals = api.approvals(entry["name"], home=state.home)
        state.approval = max(0, min(state.approval, len(state.approvals) - 1))
    except (registry.RegistryError, tools.FeedError) as error:
        state.approvals = []
        state.message = "! %s" % error
    state.approvals_read = time.time()


def _answer_approval(state, decision):
    """Answers the selected question (approve, deny or suspend) and reads the list again."""
    item = state.approvals[state.approval]
    try:
        done = api.answer_approval(state.current()["name"], item["id"], decision, home=state.home)
        state.message = "%s: %s" % (done["id"], done["state"])
    except (registry.RegistryError, tools.FeedError) as error:
        state.message = "! %s" % error
    _read_approvals(state)


def _render_approvals(state, width, height):
    entry = state.current()
    lines = [(_fit(" Questions waiting for an answer at the gateway of %s (%d)" % (
        entry["name"] if entry else "-", len(state.approvals)), width), "title"), ("", "")]
    for index, item in enumerate(state.approvals[:max(1, height - 12)]):
        chosen = index == state.approval
        lines.append((_fit("%s %s" % (">" if chosen else " ", tools.format_approval(item)), width),
                      "selected" if chosen else ""))
    if not state.approvals:
        lines.append(("   nothing waits: a client started with --approvals gateway (or both) asks here", "dim"))
    elif 0 <= state.approval < len(state.approvals):
        item = state.approvals[state.approval]
        lines.append(("", ""))
        lines.append((_fit(" conversation %s%s" % (item["conversation"], "   [can suspend the model]"
                                                    if item["can_suspend"] else ""), width), "dim"))
        for text in (item["detail"].splitlines() or [])[:max(1, height - 16)]:
            lines.append((_fit("   " + text, width), "dim"))
    lines.append(("", ""))
    lines.append((_fit(" " + state.message, width), "warn" if state.message.startswith("!") else "ok"))
    return _footer(state, width, height, lines, " up/down select  y approve  n deny  s approve and suspend the model  g refresh  q back")


def _bar(fraction, width=30):
    filled = int(width * max(0.0, min(1.0, fraction)))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _job_lines(state, width):
    """The running install as two lines (none when nothing is installing)."""
    if state.job is None:
        return []
    progress = state.job.state()
    return [(_fit(" installing %s into %s  %s %3d%%" % (state.job_model, state.job_target,
                                                        _bar(progress["overall"]), round(100 * progress["overall"])),
                  width), "ok"),
            (_fit("   %s   (k cancels)" % installing.describe(progress), width), "dim")]


def _render_models(state, width, height):
    entry = state.current()
    lines = [(_fit(" Models for %s: weights streamed from Hugging Face into %s" % (
        entry["name"] if entry else "-", entry["path"] if entry else "-"), width), "title")]
    lines += _job_lines(state, width) or [("", "")]
    lines.append((_fit("   %-30s %-14s %-24s %s" % ("model", "installed", "license", "download"), width), "dim"))
    for index, item in enumerate(state.models):
        sizes = item.get("sizes") or {}
        text = "%s %-30s %-14s %-24s %s" % (">" if index == state.model else " ", item["name"],
                                            ",".join(item["installed"]) or "-", item["license"],
                                            "%.0f GiB" % (sizes["download"] / 1024 ** 3) if sizes.get("download") else "")
        lines.append((_fit(text, width), "selected" if index == state.model else ""))
    if 0 <= state.model < len(state.models):
        item = state.models[state.model]
        lines.append(("", ""))
        lines.append((_fit(" %s at %s" % (item["repo_url"], item["revision"][:10]), width), ""))
        lines.append((_fit(" license %s: %s" % (item["license"], item["license_url"] or item["repo_url"]), width), ""))
        sizes = item.get("sizes") or {}
        if item["kind"] == "qwen35":
            lines.append((_fit(" FP16 %.1f GiB, Q4_K_M %.1f GiB, vision %.1f GiB; the checkpoint is streamed, never stored" % (
                sizes["fp16"] / 1024 ** 3, sizes["q4_k_m"] / 1024 ** 3, sizes["vision"] / 1024 ** 3), width), "dim"))
            if not item.get("quantizer"):
                lines.append((" Q4_K_M needs moirae_quantize (make moirae_quantize in moirae)", "warn"))
        elif item["kind"] == "gguf":
            lines.append((_fit(
                " Q4_K weights %.1f GiB + tokenizer AOT %.1f MiB; the official %.1f GiB GGUF is streamed, never stored" % (
                    sizes["q4_k"] / 1024 ** 3, sizes["vocabulary"] / 1024 ** 2,
                    sizes["download"] / 1024 ** 3),
                width), "dim"))
            lines.append((" tokenizer and detokenizer included; engine and vision are not part of this stage", "warn"))
        elif "q4_k_m" in item["precisions"] and not item.get("quantizer"):
            lines.append((" Q4_K_M needs moirae_quantize (make moirae_quantize in moirae)", "warn"))
    return _footer(state, width, height, lines, " up/down select  i install  k cancel  g refresh  q back")


def _footer(state, width, height, lines, keys):
    """The lines, a message line and the key hints (one line, or several when `keys` is a tuple)."""
    rows = (keys,) if isinstance(keys, str) else tuple(keys)
    room = max(1, height - 1 - len(rows))
    body = lines[:room]
    while len(body) < room:
        body.append(("", ""))
    body.append((_fit(" " + state.message, width), "warn" if state.message.startswith("!") else "ok"))
    body.extend((_fit(row, width), "title") for row in rows)
    return body[:height]


def _settings_line(entry):
    info = entry.get("settings") or {}
    chosen = ("none on" if not info.get("builtin_mcp") else ", ".join(info["builtin_mcp"])) if info.get("managed") \
        else "not chosen (the configuration file decides)"
    idle = info.get("idle_suspend_seconds") or 0
    quota = info.get("disk_quota_gib") or 0
    return "   system prompt: %s    built-in MCP: %s    live activity: %s    allocator: %s    idle suspend: %s    tool-call stop: %s    every-turn stop: %s    disk quota: %s    proxy: %s" % (
        "set" if info.get("prompt") else "none", chosen, "shown" if info.get("tool_calls") else "hidden",
        info.get("allocator") or settings.DEFAULT_ALLOCATOR,
        "%d s" % idle if idle else "off", "on" if info.get("stop_on_tool_call") else "off",
        "on" if info.get("stop_on_every_turn") else "off",
        "%g GiB" % quota if quota else "none",
        "port %d" % info["proxy_port"] if info.get("proxy_port") else "none")


def _render_sessions(state, width, height):
    entry = state.current()
    lines = [(_fit(" Conversations of %s (%d shown)" % (entry["name"] if entry else "-", len(state.conversations)),
                   width), "title"), ("", "")]
    lines.append((_fit("   %-16s %-8s %4s  %-26s %s" % ("id", "state", "msgs", "model", "title"), width), "dim"))
    room = max(1, height - 12)
    first = max(0, min(state.conversation - room + 1, len(state.conversations) - room))
    for index in range(first, min(len(state.conversations), first + room)):
        item = state.conversations[index]
        chosen = index == state.conversation
        text = "%s %-16s %-8s %4d  %-26s %s" % (">" if chosen else " ", item["id"],
                                                 "open" if item["active"] else ("editable" if item["editable"] else "fixed"),
                                                 item["messages"], item["model"][:26], item["title"])
        lines.append((_fit(text, width), "selected" if chosen else ("" if item["editable"] else "dim")))
    if not state.conversations:
        lines.append(("   no conversations", "dim"))
    lines.append(("", ""))
    if 0 <= state.conversation < len(state.conversations):
        item = state.conversations[state.conversation]
        lines.append((_fit(" system prompt: %s" % (item["system"].replace("\n", " ") or "none"), width), ""))
        if item["reason"]:
            lines.append((_fit(" cannot be edited: %s" % item["reason"], width), "warn"))
        else:
            lines.append((" e edits it; the next turn replays the conversation into a new engine session", "dim"))
    return _footer(state, width, height, lines, " up/down select  e edit system prompt  g refresh  q back")


def _render_main(state, width, height):
    lines = []
    clock = time.strftime("%H:%M:%S", time.localtime(state.refreshed)) if state.refreshed else "-"
    auto = "auto-refresh %ds" % state.interval if state.auto else "auto-refresh off"
    lines.append((_fit(" Ananke dashboard    %s    updated %s" % (auto, clock), width), "title"))
    lines += _job_lines(state, width) or [("", "")]
    lines.append((_fit("   %-14s %-9s %6s %5s %10s %6s %10s  %s" % ("installation", "state", "models", "conv.", "weights",
                                                                  "procs", "footprint", "path"), width), "dim"))
    for index, entry in enumerate(state.scan["installations"]):
        moirae = entry.get("moirae") or {}
        models = moirae.get("models", [])
        processes = state.processes.get(entry["name"], {"count": 0, "footprint": 0})
        marker = ">" if index == state.selected else " "
        text = "%s  %-14s %-9s %6s %5s %10s %6s %10s  %s" % (
            marker, entry["name"], entry["state"], len(models) if moirae else "-",
            (entry.get("moirai") or {}).get("conversations", "-"),
            human(sum(m["aot_bytes"] for m in models)) if moirae else "-",
            processes["count"] or "-", human(processes["footprint"]) if processes["count"] else "-", entry["path"])
        attr = "selected" if index == state.selected else ("warn" if entry["state"] == "missing" else "")
        lines.append((_fit(text, width), attr))
    lines.append(("", ""))
    entry = state.current()
    if entry is not None:
        lines.append((_fit(" %s  (%s)%s" % (entry["name"], entry["state"],
                                           "  cloned from %s" % entry["cloned_from"] if entry["cloned_from"] else ""),
                           width), "title"))
        if entry["state"] == "missing":
            lines.append(("   the directory is not reachable: is its volume mounted?", "warn"))
        elif entry["state"] == "detached":
            lines.append(("   detached: press a to attach it again, f to forget it", "dim"))
        moirae = entry.get("moirae")
        lines.append((_fit(_settings_line(entry), width), ""))
        if moirae:
            lines.append((_fit("   models (%s, %d session(s), %d conversation(s))" % (
                moirae["path"], moirae["sessions"], entry["moirai"]["conversations"]), width), "dim"))
            for model in moirae["models"]:
                note = ""
                if model["broken"]:
                    note = "  BROKEN LINK" + ("S" if model["broken"] > 1 else "")
                elif model["linked"]:
                    note = "  linked"
                lines.append((_fit("     %-30s %-17s %10s%s" % (model["name"], ",".join(model["precisions"]) or "-",
                                                                human(model["aot_bytes"]), note), width),
                              "warn" if model["broken"] else ""))
        processes = state.processes.get(entry["name"])
        lines.append(("", ""))
        running_model = _running_model(processes)
        if running_model:
            lines.append((_fit("   loaded model: %s" % running_model, width), "ok"))
        else:
            lines.append((_fit(
                "   no model loaded; gateway default: %s" %
                (_gateway_default(processes) or "unknown"), width), "dim"))
        if processes and processes["count"]:
            lines.append((_fit("   processes: %d, footprint %s (rss %s)" % (
                processes["count"], human(processes["footprint"]), human(processes["rss"])), width), "dim"))
            for root in processes["roots"]:
                _process_lines(root, 2, lines, width)
        else:
            lines.append(("   no process runs here", "dim"))
        if (entry.get("settings") or {}).get("tool_calls"):
            lines.append(("", ""))
            events, status = state.feed.snapshot() if state.feed is not None else ([], state.feed_note or "off")
            lines.append((_fit("   model activity (%s)" % status, width), "dim"))
            usage = state.feed.latest_context() if state.feed is not None else None
            if usage:
                lines.append((_fit("     " + tools.format_context(usage), width), ""))
            compactions = state.feed.compacting() if state.feed is not None else []
            for compaction in compactions:
                lines.append((_fit("     " + tools.format_compaction(compaction), width), "warn"))
            room = max(3, height - len(lines) - 4)
            for event in events[-room:]:
                text = "     " + tools.format_event(event)
                lines.append((_fit(text, width), "warn" if event.get("type") == "tool_result" and not event.get("ok")
                              else ""))
            if not events and not usage and not compactions:
                lines.append(("     nothing yet: the display shows activity received while it is open", "dim"))
    return _footer(state, width, height, lines,
                   (" c clone a attach d detach f forget o export l import p prompt m mcp s convs t activity n models",
                    " u start h stop w proxy A allocator z idle Z tool-stop Y every-turn b quota v approvals q quit r auto i rate g refresh"))


def _prompt(screen, label, default=""):
    height, width = screen.getmaxyx()
    curses.curs_set(1)
    curses.echo()
    screen.move(height - 2, 0)
    screen.clrtoeol()
    screen.addstr(height - 2, 1, _fit(label + " ", width - 2))
    screen.refresh()
    screen.timeout(-1)
    try:
        raw = screen.getstr(height - 2, min(len(label) + 2, width - 2), 200).decode("utf-8", "replace").strip()
    except KeyboardInterrupt:
        raw = ""
    curses.noecho()
    curses.curs_set(0)
    return raw or default


def _confirm(screen, question):
    return _prompt(screen, question + " [y/N]").lower() in ("y", "yes")


def _act(state, screen, key):
    entry = state.current()
    try:
        if key == ord("c"):
            name = _prompt(screen, "clone the default into a sandbox named:")
            if not name:
                return
            path = _prompt(screen, "at (an absolute path, perhaps on external storage):")
            if not path:
                return

            def progress(done, total, text):
                state.message = "cloning %d/%d %s" % (done, total, text)
                screen.addstr(screen.getmaxyx()[0] - 3, 1, _fit(state.message, screen.getmaxyx()[1] - 2))
                screen.refresh()
            summary = api.clone_default(name, path, progress=progress, home=state.home)
            state.message = "cloned: %d file(s) copied (%s), %d linked (%s)" % (
                summary["copied"], human(summary["copied_bytes"]), summary["linked"], human(summary["linked_bytes"]))
            state.refresh(force=True)
        elif key == ord("a"):
            if entry is not None and entry["state"] in ("detached", "missing"):
                registry_entry = registry.get(entry["name"])
                api.attach_sandbox(str(registry_entry.path), entry["name"])
                state.message = "attached %s" % entry["name"]
            else:
                path = _prompt(screen, "attach the sandbox at:")
                if not path:
                    return
                sandbox = api.attach_sandbox(path)
                state.message = "attached %s at %s" % (sandbox.name, sandbox.path)
            state.refresh(force=True)
        elif key == ord("o") and entry is not None:
            destination = _prompt(screen, "export %s to (an absolute path; end it in .tar.gz for one file):"
                                  % entry["name"])
            if not destination:
                return
            summary = api.export_installation(entry["name"], destination, archive=destination.endswith(".tar.gz"),
                                              home=state.home)
            state.message = "exported %d conversation(s)%s to %s%s" % (
                summary["conversations"], " and the settings" if summary["settings"] else "", summary["destination"],
                " (%d not exported: %s)" % (len(summary["skipped"]), summary["skipped"][0]["reason"])
                if summary["skipped"] else "")
        elif key == ord("l"):
            source = _prompt(screen, "import the export at:")
            if not source:
                return
            info = api.inspect_export(source, state.home)
            lacks = ", ".join(item["name"] for item in info["missing_models"])
            if not _confirm(screen, "%d conversation(s)%s%s; import into a new sandbox?" % (
                    len(info["conversations"]), ", settings" if any(info["settings"].values()) else "",
                    "; this Mac lacks " + lacks if lacks else "")):
                return
            name = _prompt(screen, "the new sandbox's name:")
            path = _prompt(screen, "at (an absolute path):") if name else ""
            if not path:
                return
            summary = api.import_export(source, name, path, home=state.home)
            state.message = "imported %d conversation(s) into %s%s" % (
                summary["conversations"], name, "; warning: " + "; ".join(summary["warnings"])
                if summary["warnings"] else "")
            state.refresh(force=True)
        elif key == ord("u") and entry is not None:
            if entry["state"] not in ("default", "attached"):
                state.message = "! %s is %s; attach it first" % (entry["name"], entry["state"])
                return
            available = api.gateway_models(entry["name"], state.home)
            model = _prompt(screen, "default model (%s):" % ", ".join(available["models"][:3]
                                                                      + (["..."] if len(available["models"]) > 3 else [])),
                            available["default"])
            state.message = "starting the gateway (this can take a few seconds)..."
            screen.addstr(screen.getmaxyx()[0] - 3, 1, _fit(state.message, screen.getmaxyx()[1] - 2))
            screen.refresh()
            info = api.start_gateway(entry["name"], model, home=state.home)
            state.message = "gateway %s on socket %s (pid %d); log: %s" % (
                "ready" if info["ready"] else "starting", info["socket"], info["pid"], info["log"])
            if info.get("proxy"):
                state.message += "; proxy at %s/v1 (pid %d)" % (info["proxy"]["url"], info["proxy"]["pid"])
            elif info.get("proxy_error"):
                state.message += "; ! no proxy: %s" % info["proxy_error"]
            state.refresh(force=True)
        elif key == ord("h") and entry is not None:
            running = api.gateways(entry["name"], state.home)
            if running and _confirm(screen, "stop the gateway on %s (pid %d)%s?" % (
                    running[0]["socket"], running[0]["pid"], " and its proxy" if api.proxies(entry["name"], state.home) else "")):
                result = api.stop_gateway(entry["name"], home=state.home)
                state.message = ("stopped the gateway" if not result["running"] else
                                 "! pid %s is still stopping; try again" % result["running"][0])
                state.refresh(force=True)
            elif not running:
                state.message = "no gateway is running against %s" % entry["name"]
        elif key == ord("d") and entry is not None and entry["name"] != "default":
            try:
                api.detach_sandbox(entry["name"], home=state.home)
            except registry.RegistryError as error:
                if "running" in str(error) and _confirm(screen, "%s; detach anyway?" % error):
                    api.detach_sandbox(entry["name"], force=True, home=state.home)
                else:
                    raise
            state.message = "detached %s (its files stay)" % entry["name"]
            state.refresh(force=True)
        elif key == ord("f") and entry is not None and entry["name"] != "default":
            if _confirm(screen, "forget %s? (its files stay)" % entry["name"]):
                api.forget_sandbox(entry["name"])
                state.message = "forgot %s" % entry["name"]
                state.refresh(force=True)
        elif key == ord("p") and entry is not None:
            old = api.settings_view(entry["name"], state.home)["prompt"]
            new = _edit_text(screen, old)
            if new != old:
                state.message = ("default system prompt saved for %s; new conversations get it" if
                                 api.set_default_prompt(entry["name"], new, state.home) else
                                 "default system prompt of %s removed") % entry["name"]
                state.read_scan()
            else:
                state.message = "system prompt unchanged"
        elif key == ord("m") and entry is not None:
            view = api.settings_view(entry["name"], state.home)
            answer = _prompt(screen, "toggle built-in MCP: c clock, t timers, r reflection:")[:1].lower()
            server = {"c": "clock", "t": "timers", "r": "reflection"}.get(answer)
            if server is None:
                return
            api.set_builtin_mcp(entry["name"], {server: not view["builtin_mcp"][server]["on"]}, home=state.home)
            state.message = "%s is now %s for %s (a gateway reads this when it starts)" % (
                server, "off" if view["builtin_mcp"][server]["on"] else "on", entry["name"])
            state.read_scan()
        elif key == ord("n") and entry is not None:
            if entry["state"] not in ("default", "attached"):
                state.message = "! %s is %s; attach it to install models there" % (entry["name"], entry["state"])
            else:
                state.view, state.model, state.message = "models", 0, ""
                state.read_models()
        elif key == ord("t") and entry is not None:
            on = not (entry.get("settings") or {}).get("tool_calls")
            api.set_tool_display(entry["name"], on, state.home)
            state.message = "live model activity %s for %s" % ("on" if on else "off", entry["name"])
            state.read_scan()
            state.sync_feed()
        elif key == ord("A") and entry is not None:
            view = api.settings_view(entry["name"], state.home)
            after = "system" if view["allocator"] == "proteus" else "proteus"
            api.set_allocator(entry["name"], after, state.home)
            state.message = "gateway allocator %s for %s (applies to the next gateway start)" % (
                after, entry["name"])
            state.read_scan()
        elif key == ord("z") and entry is not None:
            steps = (0, 60, 120, 300, 600)
            now = (entry.get("settings") or {}).get("idle_suspend_seconds") or 0
            after = steps[(steps.index(now) + 1) % len(steps)] if now in steps else steps[1]
            api.set_idle_suspend(entry["name"], after, state.home)
            state.message = "idle suspend %s for %s (applies when a gateway is started here)" % (
                "off" if not after else "after %d s" % after, entry["name"])
            state.read_scan()
        elif key == ord("Z") and entry is not None:
            before = bool((entry.get("settings") or {}).get("stop_on_tool_call"))
            api.set_stop_on_tool_call(entry["name"], not before, state.home)
            state.message = "stop on every tool call %s for %s (applies on the next gateway start)" % (
                "on" if not before else "off", entry["name"])
            state.read_scan()
        elif key == ord("Y") and entry is not None:
            before = bool((entry.get("settings") or {}).get("stop_on_every_turn"))
            api.set_stop_on_every_turn(entry["name"], not before, state.home)
            state.message = "stop on every turn %s for %s (applies on the next gateway start)" % (
                "on" if not before else "off", entry["name"])
            state.read_scan()
        elif key == ord("b") and entry is not None:
            answer = _prompt(screen, "disk quota in GiB (off for none, empty to see the usage):").lower()
            if answer:
                gib = 0 if answer == "off" else float(answer)
                api.set_disk_quota(entry["name"], int(gib) if gib == int(gib) else gib, state.home)
                state.read_scan()
            view = api.disk_view(entry["name"], state.home)
            quota = human(view["quota_bytes"]) if view["quota_bytes"] else "none"
            state.message = "%s keeps %s on disk (KV caches %s, %d archived); quota %s%s" % (
                entry["name"], human(view["total"]), human(view["caches"]), view["archived"], quota,
                "; collected when a gateway starts here, or run: ananke_dash.py disk %s --collect" % entry["name"]
                if view["over"] else "")
        elif key == ord("w") and entry is not None:
            answer = _prompt(screen, "port of the OpenAI proxy that u starts beside the gateway (off for none):").lower()
            if answer:
                port = api.set_proxy_port(entry["name"], 0 if answer == "off" else int(answer), state.home)
                state.read_scan()
                state.message = ("no proxy will start beside the gateway of %s" % entry["name"] if not port else
                                 "a proxy on port %d will start beside the next gateway of %s" % (port, entry["name"]))
        elif key == ord("v") and entry is not None:
            state.view, state.approval, state.message = "approvals", 0, ""
            _read_approvals(state)
        elif key == ord("x") and entry is not None:
            api.gateway_environment(entry["name"], state.home)
            state.message = "run: ananke_dash.py run %s -- moirai --config FILE   (or python -m moirai ...)" % entry["name"]
        elif key == ord("s") and entry is not None:
            state.conversations = api.conversations(entry["name"], 200, state.home)
            state.conversation = 0
            state.view = "sessions"
            state.message = ""
    except (registry.RegistryError, cloning.CloneError, settings.SettingsError, sessions.SessionError,
            transfer.TransferError, gatewaying.GatewayError, disk.DiskError, ValueError, OSError) as error:
        state.message = "! %s" % error


def _edit_text(screen, text):
    """Lets the user edit `text` in $VISUAL or $EDITOR (vi when neither is set) and returns the result."""
    editor = shlex.split(os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi")
    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as handle:
        handle.write(text)
    try:
        curses.def_prog_mode()
        curses.endwin()
        try:
            status = subprocess.call(editor + [handle.name])
        finally:
            curses.reset_prog_mode()
            screen.refresh()
        if status != 0:
            raise settings.SettingsError("the editor exited with status %d; nothing was changed" % status)
        with open(handle.name, encoding="utf-8") as source:
            return source.read()
    except (OSError, UnicodeDecodeError) as error:
        raise settings.SettingsError("cannot use the editor: %s" % error)
    finally:
        try:
            os.unlink(handle.name)
        except OSError:
            pass


def _install_selected(state, screen):
    """i in the models list: ask what to install and for the license, then start the install."""
    entry = state.current()
    if not (0 <= state.model < len(state.models)) or entry is None:
        return
    item = state.models[state.model]
    try:
        if state.job is not None:
            state.message = "! %s is being installed; k cancels it" % state.job_model
            return
        precisions = None
        if item["kind"] == "qwen35":
            answer = _prompt(screen, "precision: 1 FP16, 2 Q4_K_M (made from FP16), 3 both [2]:")[:1] or "2"
            precisions = {"1": ["fp16"], "2": ["q4_k_m"], "3": ["fp16", "q4_k_m"]}.get(answer)
            if precisions is None:
                return
        elif item["kind"] == "sharded":
            answer = _prompt(
                screen, "precision: %s [%s]:" %
                (", ".join(item["precisions"]), item["precisions"][0])) or item["precisions"][0]
            if answer not in item["precisions"]:
                state.message = "! precision is %s" % ", ".join(item["precisions"])
                return
            precisions = [answer]
        check = api.install_preflight(entry["name"], item["name"], precisions, False, state.home)
        if check["problems"]:
            state.message = "! %s" % check["problems"][0]
            return
        if check["warnings"] and not _confirm(screen, "%s. Install anyway?" % check["warnings"][0]):
            state.message = "nothing was installed"
            return
        if not _confirm(screen, "accept the %s license of %s (%s)?" % (
                item["license"], item["repo_id"], item["license_url"] or item["repo_url"])):
            state.message = "license not accepted; nothing was installed"
            return
        state.queued = []
        for companion in item.get("companions", []):
            other = next((m for m in state.models if m["name"] == companion["name"]), None)
            if other and _confirm(screen, "also install %s (%s)? Its license is %s (%s)" % (
                    companion["name"], companion["why"], other["license"], other["license_url"] or other["repo_url"])):
                state.queued.append((entry["name"], other["name"], None, other["license"]))
        state.job = api.start_install(entry["name"], item["name"], precisions, item["license"], None, False, state.home)
        state.job_model, state.job_target = item["name"], entry["name"]
        state.message = "installing %s into %s%s" % (item["name"], entry["name"],
                                                     "; %s follows" % state.queued[0][1] if state.queued else "")
    except (registry.RegistryError, installing.InstallError, OSError) as error:
        state.message = "! %s" % error


def _act_session(state, screen):
    """e in the conversation list: edit the selected conversation's system prompt."""
    entry = state.current()
    if not (0 <= state.conversation < len(state.conversations)):
        return
    item = state.conversations[state.conversation]
    try:
        if not item["editable"]:
            state.message = "! cannot be edited: %s" % item["reason"]
            return
        old = api.conversation_prompt(entry["name"], item["id"], state.home)
        new = _edit_text(screen, old)
        if new == old:
            state.message = "system prompt unchanged"
        else:
            api.set_conversation_prompt(entry["name"], item["id"], new, state.home)
            state.message = "changed; the next turn of %s replays the conversation" % item["id"]
        state.conversations = api.conversations(entry["name"], 200, state.home)
    except (registry.RegistryError, settings.SettingsError, sessions.SessionError, OSError) as error:
        state.message = "! %s" % error


# The keys of the main view that _act handles; the loop in run() sends only these there (tests check the two agree).
ACT_KEYS = tuple(ord(letter) for letter in "cadfpmxstnoluhzvbwA")


def run(home=None):
    return curses.wrapper(_main, home)


def _main(screen, home):
    curses.curs_set(0)
    curses.use_default_colors()
    colors = {}
    if curses.has_colors():
        for number, (name, foreground, background) in enumerate((
                ("title", curses.COLOR_BLACK, curses.COLOR_CYAN), ("warn", curses.COLOR_YELLOW, -1),
                ("ok", curses.COLOR_GREEN, -1), ("dim", curses.COLOR_BLUE, -1)), 1):
            curses.init_pair(number, foreground, background)
            colors[name] = curses.color_pair(number)
    attributes = {"title": colors.get("title", curses.A_REVERSE), "selected": curses.A_REVERSE,
                  "dim": colors.get("dim", curses.A_DIM), "warn": colors.get("warn", curses.A_BOLD),
                  "ok": colors.get("ok", 0), "": 0}
    state = State(home)
    state.refresh(force=True)
    while True:
        height, width = screen.getmaxyx()
        screen.erase()
        for row, (text, attr) in enumerate(render(state, width - 1, height)):
            if row < height:
                try:
                    screen.addstr(row, 0, text.ljust(width - 1) if attr in ("title", "selected") else text,
                                  attributes.get(attr, 0))
                except curses.error:
                    pass
        screen.refresh()
        screen.timeout(500 if state.feed is not None or state.job is not None else
                       (int(state.interval * 1000) if state.auto else -1))
        key = screen.getch()
        state.poll_job()
        if state.view == "models":
            if key in (ord("q"), 27):
                state.view = "main"
            elif key == curses.KEY_UP:
                state.model = max(0, state.model - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                state.model = min(len(state.models) - 1, state.model + 1)
            elif key == ord("i"):
                _install_selected(state, screen)
            elif key == ord("k"):
                if state.job is not None:
                    state.job.cancel()
                    state.message = "cancelling %s; its partial files are removed" % state.job_model
            elif key == ord("g"):
                state.read_models()
            continue
        if state.view == "approvals":
            if key in (ord("q"), 27):
                state.view = "main"
                state.message = ""
            elif key in (curses.KEY_UP, ord("k")):
                state.approval = max(0, state.approval - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                state.approval = min(len(state.approvals) - 1, state.approval + 1)
            elif key in (ord("y"), ord("n"), ord("s")) and state.approvals:
                _answer_approval(state, {ord("y"): "approve", ord("n"): "deny", ord("s"): "suspend"}[key])
            elif key == ord("g") or time.time() - state.approvals_read >= 2:
                _read_approvals(state)
            continue
        if state.view == "sessions":
            if key in (ord("q"), 27):
                state.view = "main"
                state.message = ""
            elif key in (curses.KEY_UP, ord("k")):
                state.conversation = max(0, state.conversation - 1)
            elif key in (curses.KEY_DOWN, ord("j")):
                state.conversation = min(len(state.conversations) - 1, state.conversation + 1)
            elif key == ord("e"):
                _act_session(state, screen)
            elif key == ord("g"):
                entry = state.current()
                try:
                    state.conversations = api.conversations(entry["name"], 200, state.home)
                    state.message = "refreshed"
                except (registry.RegistryError, OSError) as error:
                    state.message = "! %s" % error
            continue
        if key in (ord("q"), 27):
            state.close()
            return 0
        if key == -1:
            if state.auto and time.time() - state.refreshed >= state.interval:
                state.refresh()    # a timeout only redraws while the tool-call feed asks for faster ticks
        elif key in (curses.KEY_UP, ord("k")):
            state.selected = max(0, state.selected - 1)
            state.sync_feed()
        elif key in (curses.KEY_DOWN, ord("j")):
            state.selected = min(len(state.names()) - 1, state.selected + 1)
            state.sync_feed()
        elif key == ord("r"):
            state.auto = not state.auto
            state.message = "auto-refresh %s" % ("on" if state.auto else "off")
        elif key == ord("i"):
            state.interval = INTERVALS[(INTERVALS.index(state.interval) + 1) % len(INTERVALS)]
            state.message = "refresh every %d s" % state.interval
        elif key == ord("g"):
            state.refresh(force=True)
            state.message = "refreshed"
        elif key in ACT_KEYS:
            _act(state, screen, key)
        elif key == curses.KEY_RESIZE:
            pass
