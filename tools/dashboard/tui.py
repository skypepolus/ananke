"""The terminal dashboard (curses).

    python3 tools/ananke_dash.py tui

Keys: up/down select, r auto-refresh on/off, i refresh interval, g refresh now, c clone the default installation
into a sandbox, a attach a sandbox, d detach, f forget, q quit.
"""
from __future__ import annotations

import curses
import time

from . import api, procs, registry
from . import clone as cloning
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


def render(state, width, height):
    """The screen as [(text, attribute)]; attribute is "", "title", "selected", "dim", "warn" or "ok"."""
    lines = []
    clock = time.strftime("%H:%M:%S", time.localtime(state.refreshed)) if state.refreshed else "-"
    auto = "auto-refresh %ds" % state.interval if state.auto else "auto-refresh off"
    lines.append((_fit(" Ananke dashboard    %s    updated %s" % (auto, clock), width), "title"))
    lines.append(("", ""))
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
        if processes and processes["count"]:
            lines.append((_fit("   processes: %d, footprint %s (rss %s)" % (
                processes["count"], human(processes["footprint"]), human(processes["rss"])), width), "dim"))
            for root in processes["roots"]:
                _process_lines(root, 2, lines, width)
        else:
            lines.append(("   no process runs here", "dim"))
    body = lines[:max(1, height - 2)]
    while len(body) < height - 2:
        body.append(("", ""))
    body.append((_fit(" " + state.message, width), "warn" if state.message.startswith("!") else "ok"))
    body.append((_fit(" up/down select  r auto  i interval  g refresh  c clone  a attach  d detach  f forget  q quit",
                      width), "title"))
    return body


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
    except (registry.RegistryError, cloning.CloneError, OSError) as error:
        state.message = "! %s" % error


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
        screen.timeout(int(state.interval * 1000) if state.auto else -1)
        key = screen.getch()
        if key in (ord("q"), 27):
            return 0
        if key == -1:
            state.refresh()
        elif key in (curses.KEY_UP, ord("k")):
            state.selected = max(0, state.selected - 1)
        elif key in (curses.KEY_DOWN, ord("j")):
            state.selected = min(len(state.names()) - 1, state.selected + 1)
        elif key == ord("r"):
            state.auto = not state.auto
            state.message = "auto-refresh %s" % ("on" if state.auto else "off")
        elif key == ord("i"):
            state.interval = INTERVALS[(INTERVALS.index(state.interval) + 1) % len(INTERVALS)]
            state.message = "refresh every %d s" % state.interval
        elif key == ord("g"):
            state.refresh(force=True)
            state.message = "refreshed"
        elif key in (ord("c"), ord("a"), ord("d"), ord("f")):
            _act(state, screen, key)
        elif key == curses.KEY_RESIZE:
            pass
