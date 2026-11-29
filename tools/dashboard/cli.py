"""The dashboard's command line: JSON for other programs, and the terminal dashboard.

    python3 tools/ananke_dash.py status [--json] [--no-processes]
    python3 tools/ananke_dash.py processes [--json]
    python3 tools/ananke_dash.py clone NAME PATH
    python3 tools/ananke_dash.py attach PATH [--name NAME] [--force]
    python3 tools/ananke_dash.py detach NAME [--force]
    python3 tools/ananke_dash.py forget NAME
    python3 tools/ananke_dash.py tui
"""
from __future__ import annotations

import argparse
import json
import sys

from . import api, registry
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
        elif args.command == "tui":
            from . import tui
            return tui.run()
    except (registry.RegistryError, cloning.CloneError) as error:
        print("ananke_dash: %s" % error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
