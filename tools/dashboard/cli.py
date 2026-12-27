"""The dashboard's command line: JSON for other programs, and the terminal dashboard.

    python3 tools/ananke_dash.py status [--json] [--no-processes]
    python3 tools/ananke_dash.py processes [--json]
    python3 tools/ananke_dash.py clone NAME PATH
    python3 tools/ananke_dash.py attach PATH [--name NAME] [--force]
    python3 tools/ananke_dash.py detach NAME [--force]
    python3 tools/ananke_dash.py forget NAME
    python3 tools/ananke_dash.py settings NAME [--json]
    python3 tools/ananke_dash.py prompt NAME get|set|clear [--file F | --text T]
    python3 tools/ananke_dash.py mcp NAME on|off SERVER... [--force]
    python3 tools/ananke_dash.py env NAME [--json]
    python3 tools/ananke_dash.py run NAME -- COMMAND [ARGS...]
    python3 tools/ananke_dash.py sessions NAME [--json] [--limit N]
    python3 tools/ananke_dash.py session-prompt NAME ID get|set|clear [--file F | --text T]
    python3 tools/ananke_dash.py display NAME on|off
    python3 tools/ananke_dash.py approvals NAME [--approve ID | --deny ID | --suspend ID] [--url unix:SOCKET]
    python3 tools/ananke_dash.py idle-suspend NAME SECONDS|off
    python3 tools/ananke_dash.py stop-on-tool-call NAME on|off
    python3 tools/ananke_dash.py stop-on-every-turn NAME on|off
    python3 tools/ananke_dash.py allocator NAME system|proteus
    python3 tools/ananke_dash.py disk NAME [--quota GIB|off] [--collect [--dry-run]] [--archives] [--restore ID] [--json]
    python3 tools/ananke_dash.py gateways NAME [--json]
    python3 tools/ananke_dash.py start NAME [--host ADDR] [--model ID] [--config FILE] [--proxy-port N | --no-proxy] [--json]
    python3 tools/ananke_dash.py proxy NAME PORT|off
    python3 tools/ananke_dash.py proxies NAME [--json]
    python3 tools/ananke_dash.py stop NAME [--force]
    python3 tools/ananke_dash.py log NAME [--lines N]
    python3 tools/ananke_dash.py gateway-models NAME [--json]
    python3 tools/ananke_dash.py tools NAME [--url unix:SOCKET] [--conversation ID] [--json] [--count N]
    python3 tools/ananke_dash.py models [NAME] [--json]
    python3 tools/ananke_dash.py preflight NAME MODEL [--precision P]... [--force] [--json]
    python3 tools/ananke_dash.py install NAME MODEL [--precision P]... [--accept-license ID] [--quantizer PATH] [--force]
    python3 tools/ananke_dash.py export NAME DEST [--archive] [--no-conversations] [--no-settings]
    python3 tools/ananke_dash.py inspect SOURCE [--json]
    python3 tools/ananke_dash.py import SOURCE NAME PATH
    python3 tools/ananke_dash.py tui
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys

from . import api, registry, sessions, settings
from . import clone as cloning
from . import install as installing
from . import gateway as gatewaying
from . import tools as toolfeed
from . import transfer


def _progress(done, total, text):
    if sys.stderr.isatty():
        sys.stderr.write("\r%d/%d %s\033[K" % (done, total, text[-60:]))


def _progress_end():
    if sys.stderr.isatty():
        sys.stderr.write("\n")


def human(n):
    """A size in binary units (1 KiB = 1,024 bytes), written as such: the window shows the same."""
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            return ("%d %s" % (n, unit)) if unit == "B" else "%.1f %s" % (n, unit)
        n /= 1024.0


def _export_text(info):
    lines = ["export of %s, made %s%s" % (info["source"] or "?", info["created"], "  (archive)" if info["archive"] else "")]
    lines.append("  %d conversation(s)" % len(info["conversations"]))
    for item in info["conversations"][:20]:
        lines.append("    %s  %3d msg  %-24s %s" % (item["id"], item["messages"], item["model"][:24], item["title"]))
    if len(info["conversations"]) > 20:
        lines.append("    ... and %d more" % (len(info["conversations"]) - 20))
    for item in info["skipped"]:
        lines.append("  skipped %s: %s" % (item["id"], item["reason"]))
    settings_in = info["settings"]
    lines.append("  settings: %s" % (", ".join(k for k in ("toml", "prompt") if settings_in.get(k)) or "none"))
    for item in info["missing_models"]:
        lines.append("  this Mac lacks %s%s" % (item["name"], " (%s)" % ", ".join(item["precisions"])
                                                  if item["precisions"] else ""))
    return "\n".join(lines)


def _status_text(data):
    lines = []
    for entry in data["installations"]:
        head = "%-14s %-9s %s" % (entry["name"], entry["state"], entry["path"])
        lines.append(head)
        if "moirae" in entry:
            for model in entry["moirae"]["models"]:
                lines.append("    %-28s %-18s %9s%s" % (model["name"], ",".join(model["precisions"]) or "-",
                                                         human(model["aot_bytes"]),
                                                         "  (%d linked)" % model["linked"] if model["linked"] else ""))
            lines.append("    sessions %d, conversations %d%s" % (
                entry["moirae"]["sessions"], entry["moirai"]["conversations"],
                ", %d BROKEN LINK(S)" % entry["moirae"]["broken"] if entry["moirae"]["broken"] else ""))
        processes = data.get("processes", {}).get(entry["name"])
        if processes and processes["count"]:
            lines.append("    %d process(es), footprint %s" % (processes["count"], human(processes["footprint"])))
    return "\n".join(lines)


def _tree_text(data):
    lines = []

    def show(node, depth):
        lines.append("%s%-8s %6d  %9s (rss %s)  %s" % ("  " * depth, node["kind"], node["pid"], human(node["footprint"]),
                                                        human(node["rss"]), node["name"]))
        for child in node["children"]:
            show(child, depth + 1)

    for name, entry in data.get("processes", {}).items():
        if entry["count"]:
            lines.append("%s: %d process(es), footprint %s" % (name, entry["count"], human(entry["footprint"])))
            for root in entry["roots"]:
                show(root, 1)
    return "\n".join(lines) or "no Moirae or Moirai process is running"


def _text_source(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--file", help="read the text from this file (with `set`; default: standard input)")
    group.add_argument("--text", help="the text itself (with `set`)")


def _text(args):
    """The prompt text for `set`: --text, --file, or standard input when it is piped."""
    if args.text is not None:
        return args.text
    if args.file:
        try:
            with open(args.file, encoding="utf-8") as source:
                return source.read()
        except (OSError, UnicodeDecodeError) as error:
            raise settings.SettingsError("cannot read %s: %s" % (args.file, error))
    if sys.stdin.isatty():
        raise settings.SettingsError("give --text or --file, or pipe the text in")
    return sys.stdin.read()


def _settings_text(view):
    lines = ["%s" % view["name"], "  system prompt: %s" % (
        "%d characters in %s" % (len(view["prompt"]), view["prompt_file"]) if view["prompt"].strip() else "none")]
    lines.append("  OpenAI proxy beside the gateway: %s" % (
        "on port %d" % view["proxy_port"] if view.get("proxy_port") else "none"))
    lines.append("  Gateway allocator: %s%s" % (
        view["allocator"], "" if view["allocator"] == "system" or view["proteus_available"] else
        " (Proteus is not installed)"))
    lines.append("  built-in MCP (%s):" % ("chosen" if view["managed"] else "not chosen: the configuration file decides"))
    for server, info in view["builtin_mcp"].items():
        lines.append("    %-11s %-3s %s" % (server, "on" if info["on"] else "off",
                                            "" if info["installed"] else "(program not installed)"))
    lines.append("  environment:")
    lines += ["    %s=%s" % item for item in view["environment"].items()]
    return "\n".join(lines)


def _models_text(found):
    lines = []
    for item in found:
        sizes = item.get("sizes") or {}
        note = "  %.0f GiB download" % (sizes["download"] / 1024 ** 3) if sizes.get("download") else ""
        lines.append("%-30s %-9s %-18s %s%s" % (item["name"], ",".join(item["installed"]) or "-",
                                                 item["license"], item["repo_id"], note))
    return "\n".join(lines)


def _preflight_text(result):
    """The disk and memory lines of a preflight, and its problems and warnings."""
    disk, memory = result["disk"], result["memory"]
    if disk["needed"] is None:
        lines = ["disk:   %s free under %s (the size of this model is known when its download starts, "
                 "and the install stops if it does not fit)" % (human(disk["free"]), disk["path"])]
    elif disk["needed"] == 0:
        lines = ["disk:   nothing to write (already installed); %s free under %s" % (human(disk["free"]), disk["path"])]
    else:
        lines = ["disk:   %s needed, %s free under %s%s" % (
            human(disk["needed"]), human(disk["free"]), disk["path"], "" if disk["ok"] else "  -- NOT ENOUGH")]
    if memory["runs"]:
        for precision, run in memory["runs"].items():
            lines.append("memory: %s needs about %s to run, this Mac has %s%s" % (
                precision, human(run["needed"]), human(memory["physical"]),
                "" if run["ok"] else "  -- TOO LITTLE TO RUN IT HERE"))
    else:
        lines.append("memory: this Mac has %s (what the model needs to run is not estimated)" % human(memory["physical"]))
    return "\n".join(lines)


def _install(args):
    """Installs a model, drawing the installer's progress, and cancelling it cleanly on Ctrl-C."""
    import time
    entry = api.find_model(args.name, args.model)
    accepted = args.accept_license
    if not accepted:
        if not sys.stdin.isatty():
            raise installing.InstallError("%s is under the %s license (%s): read it, then give --accept-license %s" % (
                entry["repo_id"], entry["license"], entry["license_url"] or entry["repo_url"], entry["license"]))
        print("%s is under the %s license." % (entry["repo_id"], entry["license"]))
        print("  model: %s\n  license: %s" % (entry["repo_url"], entry["license_url"] or entry["repo_url"]))
        if input("Accept it, for downloading and converting these weights for your own use? [y/N] ").strip().lower() \
                not in ("y", "yes"):
            raise installing.InstallError("the license was not accepted")
        accepted = entry["license"]
    check = api.install_preflight(args.name, args.model, args.precision, args.force)
    if not args.json:
        print(_preflight_text(check), file=sys.stderr)
    job = api.start_install(args.name, args.model, args.precision, accepted, args.quantizer, args.force)
    tty = sys.stderr.isatty() and not args.json
    last = None
    try:
        while job.is_alive():
            time.sleep(0.5)
            state = job.state()
            if args.json:
                print(json.dumps(state))
                sys.stdout.flush()
            elif tty:
                sys.stderr.write("\r%3d%%  %s\033[K" % (round(100 * state["overall"]), installing.describe(state)[:100]))
                sys.stderr.flush()
            else:
                key = (state["phase"], int(state["fraction"] * 10))    # a line per phase and per tenth of it
                if key != last:
                    print(installing.describe(state))
                    last = key
    except KeyboardInterrupt:
        job.cancel()
        job.join(timeout=60)
        if tty:
            sys.stderr.write("\n")
        print("ananke_dash: cancelled; the partly written files were removed", file=sys.stderr)
        return 130
    job.join()
    state = job.state()
    if tty:
        sys.stderr.write("\n")
    if args.json:
        print(json.dumps(state))
    if state["error"]:
        print("ananke_dash: install failed: %s" % state["error"], file=sys.stderr)
        return 1
    if not args.json:
        print("installed %s into %s" % (args.model, args.name))
    return 0


def _approvals(args):
    """Lists the pending questions of a gateway's clients, or answers one."""
    chosen = [(decision, ident) for decision, ident in (("approve", args.approve), ("deny", args.deny),
                                                          ("suspend", args.suspend)) if ident]
    if chosen:
        entry = api.answer_approval(args.name, chosen[0][1], chosen[0][0], args.url)
        print(json.dumps(entry) if args.json else "%s: %s" % (entry["id"], entry["state"]))
        return 0
    found = api.approvals(args.name, args.url)
    if args.json:
        print(json.dumps(found, indent=1))
        return 0
    from . import tools
    for entry in found:
        print(tools.format_approval(entry) + ("   [can suspend the model]" if entry["can_suspend"] else ""))
        for line in entry["detail"].splitlines()[:12]:
            print("    " + line)
    if not found:
        print("no question is waiting for an answer")
    return 0


def _follow_tools(args):
    """Prints a gateway's model activity as it arrives, until interrupted (or --count events)."""
    from . import tools
    url = args.url
    if not url:
        running = api.gateways(args.name)
        if not running:
            raise registry.RegistryError("no gateway is running against %s (give --url to follow another)" % args.name)
        url = running[0]["target"]
    seen = [0]

    def show(name, event):
        if not tools.is_tool_event(event):
            return
        print(json.dumps(event) if args.json else tools.format_event(event))
        sys.stdout.flush()
        seen[0] += 1
        if args.count and seen[0] >= args.count:
            raise StopIteration

    try:
        tools.follow(tools.events_target(url, args.conversation), show,
                     opened=lambda exchange: print("following %s" % url, file=sys.stderr, flush=True))
    except StopIteration:
        return 0
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, tools.native.NativeError, tools.FeedError) as error:
        print("ananke_dash: cannot follow %s: %s" % (url, error), file=sys.stderr)
        return 1
    return 0


def _disk(args):
    """The `disk` command: set the quota, collect, list archives, restore, or show the usage."""
    from . import disk
    try:
        if args.quota is not None:
            gib = 0 if args.quota == "off" else float(args.quota)
            gib = int(gib) if gib == int(gib) else gib
            api.set_disk_quota(args.name, gib)
            print("disk quota %s for %s (a gateway started from the dashboard applies it)"
                  % ("off" if not gib else "%s GiB" % gib, args.name))
        if args.restore:
            restored = api.restore_archive(args.name, args.restore)
            print("restored %s: %s" % (restored["id"], ", ".join(restored["directories"])))
        if args.collect:
            result = api.collect_disk(args.name, args.dry_run)
            if args.json:
                print(json.dumps(result, indent=1))
            else:
                verb = "would " if args.dry_run else ""
                print("%s: %s on disk, quota %s" % (args.name, human(result["before"]), human(result["quota"])))
                print("%sremove the KV caches of %d session(s), %sarchive %d conversation(s); %s afterwards%s" % (
                    verb, len(result["caches"]), verb, len(result["archived"]), human(result["after"]),
                    "; still %s over the quota (nothing is deleted automatically)" % human(result["over"])
                    if result["over"] else ""))
                for identifier, reason in sorted(result["skipped"].items()):
                    print("  left alone: %s (%s)" % (identifier, reason))
            return 0
        if args.archives:
            found = api.disk_archives(args.name)
            if args.json:
                print(json.dumps(found, indent=1))
            else:
                for item in found:
                    print("%s  %s" % (item["id"], human(item["bytes"])))
                if not found:
                    print("no archived conversations")
            return 0
        view = api.disk_view(args.name)
        if args.json:
            print(json.dumps(view, indent=1))
        else:
            print("%s keeps %s on disk (KV caches %s, archives %s); %d conversation(s), %d engine session(s), %d archived"
                  % (args.name, human(view["total"]), human(view["caches"]), human(view["archives"]),
                     view["conversations"], view["engine_sessions"], view["archived"]))
            print("quota: %s%s" % (human(view["quota_bytes"]) if view["quota_bytes"] else "none",
                                   "; %s over" % human(view["over"]) if view["over"] else ""))
    except (disk.DiskError, settings.SettingsError, registry.RegistryError, ValueError) as error:
        print("ananke: %s" % error, file=sys.stderr)
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", help="the directory of the sandbox registry (default ~/.ananke, or $ANANKE_HOME)")
    sub = parser.add_subparsers(dest="command", required=True)
    status = sub.add_parser("status", help="the installations and what they hold")
    status.add_argument("--json", action="store_true")
    status.add_argument("--no-processes", action="store_true")
    status.add_argument("--files", action="store_true", help="with the file list of every model")
    processes = sub.add_parser("processes", help="the process trees and their memory")
    processes.add_argument("--json", action="store_true")
    clone = sub.add_parser("clone", help="clone the default installation into a new sandbox")
    clone.add_argument("name")
    clone.add_argument("path")
    export = sub.add_parser("export", help="write a sandbox's conversations and settings to a folder or .tar.gz")
    export.add_argument("name")
    export.add_argument("destination")
    export.add_argument("--archive", action="store_true", help="write a .tar.gz file instead of a folder")
    export.add_argument("--no-conversations", action="store_true")
    export.add_argument("--no-settings", action="store_true")
    inspect = sub.add_parser("inspect", help="what an export holds, and which of its models this Mac lacks")
    inspect.add_argument("source")
    inspect.add_argument("--json", action="store_true")
    importing = sub.add_parser("import", help="import an export into a new sandbox (a clone of the default)")
    importing.add_argument("source")
    importing.add_argument("name")
    importing.add_argument("path")
    attach = sub.add_parser("attach", help="register (or re-attach) the sandbox at a path")
    attach.add_argument("path")
    attach.add_argument("--name")
    attach.add_argument("--force", action="store_true", help="accept a path too long for the engines' sockets")
    detach = sub.add_parser("detach", help="mark a sandbox detached (its files stay)")
    detach.add_argument("name")
    detach.add_argument("--force", action="store_true", help="even while its processes run")
    forget = sub.add_parser("forget", help="remove a sandbox's registration (its files stay)")
    forget.add_argument("name")
    sub.add_parser("tui", help="the terminal dashboard")
    start = sub.add_parser("start", help="start a gateway (moirai) for an installation, with its settings")
    start.add_argument("name")
    start.add_argument("--host", default=gatewaying.DEFAULT_HOST, help="the address the OpenAI proxy listens on (the "
                       "gateway itself has no network listener)")
    start.add_argument("--model", help="the default model ID (see gateway-models); the first installed by default")
    start.add_argument("--config", help="use this configuration instead of one made from the installed models")
    front = start.add_mutually_exclusive_group()
    front.add_argument("--proxy-port", type=int, metavar="N", help="start the OpenAI proxy (moirai-proxy) on this port "
                       "(default: the port saved with `proxy NAME PORT`, else 8888)")
    front.add_argument("--no-proxy", action="store_true", help="start no proxy, whatever is saved")
    start.add_argument("--json", action="store_true")
    allocator = sub.add_parser("allocator", help="select system malloc or Proteus for the next gateway process tree")
    allocator.add_argument("name")
    allocator.add_argument("value", choices=settings.ALLOCATORS)
    proxy = sub.add_parser("proxy", help="save the port of the OpenAI proxy started beside this installation's gateway")
    proxy.add_argument("name")
    proxy.add_argument("port", help="a port number, or off")
    proxies = sub.add_parser("proxies", help="the OpenAI proxies running against an installation")
    proxies.add_argument("name")
    proxies.add_argument("--json", action="store_true")
    stop = sub.add_parser("stop", help="stop the gateway of an installation (and with it its engines) and its proxy")
    stop.add_argument("name")
    stop.add_argument("--force", action="store_true", help="kill a gateway that does not stop in 30 seconds")
    log = sub.add_parser("log", help="the end of the log of the gateway started by this dashboard")
    log.add_argument("name")
    log.add_argument("--lines", type=int, default=40)
    served = sub.add_parser("gateway-models", help="the models a gateway on an installation could serve")
    served.add_argument("name")
    served.add_argument("--json", action="store_true")
    show = sub.add_parser("settings", help="the system prompt, built-in MCP selection and gateway environment")
    show.add_argument("name")
    show.add_argument("--json", action="store_true")
    prompt = sub.add_parser("prompt", help="the default system prompt copied into new conversations")
    prompt.add_argument("name")
    prompt.add_argument("action", choices=("get", "set", "clear"))
    _text_source(prompt)
    mcp = sub.add_parser("mcp", help="turn built-in MCP servers on or off")
    mcp.add_argument("name")
    mcp.add_argument("action", choices=("on", "off"))
    mcp.add_argument("servers", nargs="+", metavar="SERVER", help="one of: " + ", ".join(settings.BUILTIN))
    mcp.add_argument("--force", action="store_true", help="even if the program is not installed")
    env = sub.add_parser("env", help="the variables that point a gateway at an installation")
    env.add_argument("name")
    env.add_argument("--json", action="store_true")
    run = sub.add_parser("run", help="run a command (a gateway) in an installation's environment")
    run.add_argument("name")
    run.add_argument("words", nargs=argparse.REMAINDER, metavar="-- COMMAND", help="the command and its arguments")
    listing = sub.add_parser("sessions", help="the conversations of an installation")
    listing.add_argument("name")
    listing.add_argument("--json", action="store_true")
    listing.add_argument("--limit", type=int, default=100, help="the newest N (0: all)")
    session_prompt = sub.add_parser("session-prompt", help="the system prompt of one conversation that no gateway has open")
    session_prompt.add_argument("name")
    session_prompt.add_argument("id")
    session_prompt.add_argument("action", choices=("get", "set", "clear"))
    _text_source(session_prompt)
    display = sub.add_parser("display", help="switch the realtime model-activity display on or off")
    display.add_argument("name")
    display.add_argument("state", choices=("on", "off"))
    idle = sub.add_parser("idle-suspend", help="stop a Qwen model that waits this long for its client's tool results, "
                          "when memory is short (applies to the next gateway the dashboard starts)")
    idle.add_argument("name")
    idle.add_argument("seconds", help="whole seconds, or off")
    stop_on_tool = sub.add_parser(
        "stop-on-tool-call",
        help="stop a Qwen model as every client tool-call reply completes (applies to the next gateway start)")
    stop_on_tool.add_argument("name")
    stop_on_tool.add_argument("state", choices=("on", "off"))
    stop_on_every_turn = sub.add_parser(
        "stop-on-every-turn",
        help="stop a Qwen model after every completed turn (applies to the next gateway start)")
    stop_on_every_turn.add_argument("name")
    stop_on_every_turn.add_argument("state", choices=("on", "off"))
    quota = sub.add_parser("disk", help="what an installation keeps on disk against its quota, and what is done when it is over")
    quota.add_argument("name")
    quota.add_argument("--quota", metavar="GIB", help="set the quota, in GiB (off: none)")
    quota.add_argument("--collect", action="store_true", help="bring it under the quota: the least recently used KV caches "
                       "go first, then whole conversations are archived; nothing is deleted")
    quota.add_argument("--dry-run", action="store_true", help="with --collect: say what would be done")
    quota.add_argument("--archives", action="store_true", help="list the archived conversations")
    quota.add_argument("--restore", metavar="ID", help="put an archived conversation back")
    quota.add_argument("--json", action="store_true")
    running = sub.add_parser("gateways", help="the gateways running against an installation")
    running.add_argument("name")
    running.add_argument("--json", action="store_true")
    follow = sub.add_parser("tools", help="follow reasoning and tool calls of a running gateway as they happen")
    follow.add_argument("name")
    follow.add_argument("--url", help="the gateway's socket, unix:PATH (default: the first gateway running against the "
                        "installation)")
    follow.add_argument("--conversation", help="only this conversation")
    follow.add_argument("--json", action="store_true", help="one JSON event per line")
    follow.add_argument("--count", type=int, default=0, help="stop after N events (default: until interrupted)")
    ask = sub.add_parser("approvals", help="the questions a client asks whether its tool calls may run, and the answers")
    ask.add_argument("name")
    ask.add_argument("--url", help="the gateway's socket, unix:PATH (default: the first gateway running against the "
                     "installation)")
    ask.add_argument("--json", action="store_true")
    answer = ask.add_mutually_exclusive_group()
    answer.add_argument("--approve", metavar="ID", help="let the call run")
    answer.add_argument("--deny", metavar="ID", help="refuse the call")
    answer.add_argument("--suspend", metavar="ID", help="let the command run, with the model stopped meanwhile")
    catalog = sub.add_parser("models", help="the models that can be installed, and what is installed")
    catalog.add_argument("name", nargs="?", default="default", help="the installation (default: default)")
    catalog.add_argument("--json", action="store_true")
    check = sub.add_parser("preflight", help="whether the disk and memory can take a model, before installing it")
    check.add_argument("name", help="the installation")
    check.add_argument("model")
    check.add_argument("--precision", action="append", help="a model precision, for example fp16, q4_k or q4_k_m")
    check.add_argument("--force", action="store_true", help="as if rebuilding files that are already installed")
    check.add_argument("--json", action="store_true")
    fetch = sub.add_parser("install", help="stream a model's weights from Hugging Face into an installation")
    fetch.add_argument("name", help="the installation")
    fetch.add_argument("model")
    fetch.add_argument("--precision", action="append", help="a model precision, for example fp16, q4_k or q4_k_m")
    fetch.add_argument("--accept-license", metavar="ID", help="the model's license ID, which you have read")
    fetch.add_argument("--quantizer", help="moirae_quantize, for q4_k_m")
    fetch.add_argument("--force", action="store_true", help="rebuild files that are already installed")
    fetch.add_argument("--json", action="store_true", help="one JSON progress state per line")
    args = parser.parse_args(argv)
    if args.home:
        import os
        os.environ["ANANKE_HOME"] = args.home

    try:
        if args.command == "status":
            data = api.snapshot(with_processes=not args.no_processes, files=args.files)
            print(json.dumps(data, indent=1) if args.json else _status_text(data))
        elif args.command == "processes":
            data = api.snapshot(with_processes=True)
            if args.json:
                print(json.dumps(data["processes"], indent=1))
            else:
                print(_tree_text(data))
        elif args.command == "clone":
            summary = api.clone_default(args.name, args.path, progress=_progress)
            _progress_end()
            print(json.dumps(summary))
        elif args.command == "export":
            contents = tuple(item for item, skip in (("conversations", args.no_conversations),
                                                     ("settings", args.no_settings)) if not skip)
            summary = api.export_installation(args.name, args.destination, contents, args.archive,
                                              progress=_progress)
            _progress_end()
            print(json.dumps(summary))
        elif args.command == "inspect":
            info = api.inspect_export(args.source)
            print(json.dumps(info, indent=1) if args.json else _export_text(info))
        elif args.command == "import":
            summary = api.import_export(args.source, args.name, args.path, progress=_progress)
            _progress_end()
            print(json.dumps(summary))
        elif args.command == "attach":
            print(json.dumps(api.attach_sandbox(args.path, args.name, args.force).to_dict()))
        elif args.command == "detach":
            print(json.dumps(api.detach_sandbox(args.name, args.force).to_dict()))
        elif args.command == "forget":
            print(json.dumps(api.forget_sandbox(args.name).to_dict()))
        elif args.command == "start":
            info = api.start_gateway(args.name, args.model, args.config, proxy_port=0 if args.no_proxy else args.proxy_port,
                                     host=args.host)
            if args.json:
                print(json.dumps(info))
            else:
                print("gateway %s on socket %s (pid %d, log %s)" % ("ready" if info["ready"] else "starting", info["socket"],
                                                                     info["pid"], info["log"]))
                if info["proxy"]:
                    print("proxy %s at %s/v1 (pid %d, log %s)" % ("ready" if info["proxy"]["ready"] else "starting",
                                                                   info["proxy"]["url"], info["proxy"]["pid"],
                                                                   info["proxy"]["log"]))
                if info["proxy_error"]:
                    print("ananke_dash: no proxy: %s" % info["proxy_error"], file=sys.stderr)
        elif args.command == "proxy":
            port = 0 if args.port == "off" else int(args.port)
            port = api.set_proxy_port(args.name, port)
            print("no proxy beside the gateway of %s" % args.name if not port else
                  "a proxy on port %d beside the gateway of %s (the next one started from the dashboard)" % (port, args.name))
        elif args.command == "allocator":
            value = api.set_allocator(args.name, args.value)
            print("gateway allocator %s for %s (the next gateway started from the dashboard)" % (value, args.name))
        elif args.command == "proxies":
            found = api.proxies(args.name)
            if args.json:
                print(json.dumps(found, indent=1))
            else:
                for item in found:
                    print("pid %d  %s" % (item["pid"], item["url"]))
                if not found:
                    print("no proxy is running against %s" % args.name)
        elif args.command == "stop":
            result = api.stop_gateway(args.name, args.force)
            if result["running"]:
                print("ananke_dash: still running after 30 seconds: pid %s (use --force to kill)" % (
                    ", ".join(map(str, result["running"]))), file=sys.stderr)
                return 1
            print("stopped pid %s" % ", ".join(map(str, result["stopped"])))
        elif args.command == "log":
            sys.stdout.write(api.gateway_log(args.name, args.lines))
        elif args.command == "gateway-models":
            found = api.gateway_models(args.name)
            if args.json:
                print(json.dumps(found))
            else:
                for model in found["models"]:
                    print("%s%s" % (model, "  (default)" if model == found["default"] else ""))
        elif args.command == "settings":
            view = api.settings_view(args.name)
            if args.json:
                print(json.dumps(view, indent=1))
            else:
                print(_settings_text(view))
        elif args.command == "prompt":
            if args.action == "get":
                sys.stdout.write(api.settings_view(args.name)["prompt"])
            else:
                text = "" if args.action == "clear" else _text(args)
                print("system prompt %s" % ("set" if api.set_default_prompt(args.name, text) else "cleared"))
        elif args.command == "mcp":
            changes = {server: args.action == "on" for server in args.servers}
            selection = api.set_builtin_mcp(args.name, changes, args.force)
            print("built-in MCP: " + (", ".join(s for s in settings.BUILTIN if selection[s]) or "none"))
        elif args.command == "env":
            variables = api.gateway_environment(args.name)
            if args.json:
                print(json.dumps(variables, indent=1))
            else:
                for key, value in variables.items():
                    print("export %s=%s" % (key, shlex.quote(value)))
        elif args.command == "run":
            api.run_gateway(args.name, args.words[1:] if args.words[:1] == ["--"] else args.words)
        elif args.command == "sessions":
            found = api.conversations(args.name, args.limit)
            if args.json:
                print(json.dumps(found, indent=1))
            else:
                for item in found:
                    print("%s  %-8s %3d msg  %-28s %s%s" % (
                        item["id"], "open" if item["active"] else ("editable" if item["editable"] else "fixed"),
                        item["messages"], item["model"][:28], item["title"],
                        "" if item["editable"] else "   [%s]" % item["reason"]))
        elif args.command == "session-prompt":
            if args.action == "get":
                sys.stdout.write(api.conversation_prompt(args.name, args.id))
            else:
                text = "" if args.action == "clear" else _text(args)
                changed = api.set_conversation_prompt(args.name, args.id, text)
                print("system prompt %s; the next turn replays the conversation" % ("changed" if changed else
                                                                                   "unchanged"))
        elif args.command == "display":
            print("live model activity %s for %s" %
                  ("on" if api.set_tool_display(args.name, args.state == "on") else "off", args.name))
        elif args.command == "idle-suspend":
            seconds = 0 if args.seconds == "off" else int(args.seconds)
            seconds = api.set_idle_suspend(args.name, seconds)
            print("idle suspend %s for %s (a gateway started from the dashboard applies it)"
                  % ("off" if not seconds else "after %d s" % seconds, args.name))
        elif args.command == "stop-on-tool-call":
            enabled = api.set_stop_on_tool_call(args.name, args.state == "on")
            print("stop on every tool call %s for %s (a gateway started from the dashboard applies it)"
                  % ("on" if enabled else "off", args.name))
        elif args.command == "stop-on-every-turn":
            enabled = api.set_stop_on_every_turn(args.name, args.state == "on")
            print("stop on every turn %s for %s (a gateway started from the dashboard applies it)"
                  % ("on" if enabled else "off", args.name))
        elif args.command == "disk":
            return _disk(args)
        elif args.command == "gateways":
            found = api.gateways(args.name)
            if args.json:
                print(json.dumps(found, indent=1))
            else:
                for item in found:
                    print("pid %d  %s" % (item["pid"], item["target"]))
                if not found:
                    print("no gateway is running against %s" % args.name)
        elif args.command == "tools":
            return _follow_tools(args)
        elif args.command == "approvals":
            return _approvals(args)
        elif args.command == "models":
            found = api.models(args.name)
            if args.json:
                print(json.dumps(found, indent=1))
            else:
                print(_models_text(found))
        elif args.command == "preflight":
            result = api.install_preflight(args.name, args.model, args.precision, args.force)
            if args.json:
                print(json.dumps(result, indent=1))
            else:
                print(_preflight_text(result))
                for text in result["problems"]:
                    print("problem: %s" % text)
                for text in result["warnings"]:
                    print("warning: %s" % text)
            return 1 if result["problems"] and not args.json else 0   # the JSON carries its problems itself
        elif args.command == "install":
            return _install(args)
        elif args.command == "tui":
            from . import tui
            return tui.run()
    except (registry.RegistryError, cloning.CloneError, settings.SettingsError, sessions.SessionError,
            installing.InstallError, transfer.TransferError, gatewaying.GatewayError, toolfeed.FeedError) as error:
        print("ananke_dash: %s" % error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
