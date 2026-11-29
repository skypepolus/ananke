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
    python3 tools/ananke_dash.py tui
"""
from __future__ import annotations

import argparse
import json
import shlex
import sys

from . import api, registry, sessions, settings
from . import clone as cloning


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return ("%d %s" % (n, unit)) if unit == "B" else "%.1f %s" % (n, unit)
        n /= 1024.0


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
    lines.append("  built-in MCP (%s):" % ("chosen" if view["managed"] else "not chosen: the configuration file decides"))
    for server, info in view["builtin_mcp"].items():
        lines.append("    %-11s %-3s %s" % (server, "on" if info["on"] else "off",
                                            "" if info["installed"] else "(program not installed)"))
    lines.append("  environment:")
    lines += ["    %s=%s" % item for item in view["environment"].items()]
    return "\n".join(lines)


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
            def progress(done, total, text):
                if sys.stderr.isatty():
                    sys.stderr.write("\r%d/%d %s\033[K" % (done, total, text[-60:]))
            summary = api.clone_default(args.name, args.path, progress=progress)
            if sys.stderr.isatty():
                sys.stderr.write("\n")
            print(json.dumps(summary))
        elif args.command == "attach":
            print(json.dumps(api.attach_sandbox(args.path, args.name, args.force).to_dict()))
        elif args.command == "detach":
            print(json.dumps(api.detach_sandbox(args.name, args.force).to_dict()))
        elif args.command == "forget":
            print(json.dumps(api.forget_sandbox(args.name).to_dict()))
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
        elif args.command == "tui":
            from . import tui
            return tui.run()
    except (registry.RegistryError, cloning.CloneError, settings.SettingsError, sessions.SessionError) as error:
        print("ananke_dash: %s" % error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
