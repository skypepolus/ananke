"""The dashboard's operations, shared by the terminal and the native front ends.

Everything a front end shows or does goes through here, and the command line (`cli.py`) puts the same data out as
JSON for the SwiftUI application, so the two front ends never disagree.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import clone as cloning
from . import procs, registry, scan


def default_install(home=None):
    """The default installation: ~/.moirae and ~/.moirai, whatever MOIRAE_PATH or MOIRAI_PATH say."""
    home = Path(home) if home else Path.home()
    return {"moirae": home / ".moirae", "moirai": home / ".moirai"}


def installations(home=None):
    """name -> {"moirae": Path, "moirai": Path} for the default and every registered sandbox."""
    result = {"default": default_install(home)}
    for sandbox in registry.sandboxes():
        result[sandbox.name] = {"moirae": sandbox.moirae, "moirai": sandbox.moirai}
    return result


def _state(sandbox):
    if not sandbox.attached:
        return "detached"
    return "attached" if sandbox.present else "missing"


def snapshot(home=None, with_processes=True, measure=True, files=False):
    """Every installation, what it holds and (optionally) the memory of its processes.

    `files=False` leaves each model's file list out, which is most of the data and not needed to refresh a view.
    """
    trees = installations(home)
    entries = []
    for name, paths in trees.items():
        sandbox = None if name == "default" else registry.get(name)
        state = "default" if sandbox is None else _state(sandbox)
        entry = {"name": name, "state": state, "path": str(paths["moirae"]) if sandbox is None else str(sandbox.path),
                 "cloned_from": "" if sandbox is None else sandbox.cloned_from,
                 "created": "" if sandbox is None else sandbox.created}
        if state in ("default", "attached"):
            entry.update(scan.installation(paths["moirae"], paths["moirai"]))
            if not files:
                for model in entry["moirae"]["models"]:
                    model.pop("files", None)
        entries.append(entry)
    result = {"time": time.time(), "installations": entries}
    if with_processes:
        live = {e["name"]: trees[e["name"]] for e in entries if e["state"] in ("default", "attached")}
        result["processes"] = procs.snapshot(live, measure=measure)
    return result


def processes_busy(name, home=None):
    """The processes of installation `name`, flattened (empty when none runs)."""
    trees = installations(home)
    if name not in trees:
        raise registry.RegistryError("no sandbox named %s is registered" % name)
    roots = procs.snapshot({name: trees[name]}, measure=False)[name]["roots"]
    flat, stack = [], list(roots)
    while stack:
        node = stack.pop()
        flat.append(node)
        stack += node["children"]
    return flat


def clone_default(name, destination, progress=None, home=None):
    paths = default_install(home)
    return cloning.clone(paths["moirae"], paths["moirai"], destination, name, progress=progress)


def attach_sandbox(path, name=None, force=False):
    return registry.attach(path, name, force=force)


def detach_sandbox(name, force=False, home=None):
    """Detaches a sandbox; refused while any of its processes runs, unless `force`."""
    busy = processes_busy(name, home)
    if busy and not force:
        raise registry.RegistryError("%d process(es) of %s are running (first: pid %d %s); stop them first"
                                     % (len(busy), name, busy[0]["pid"], busy[0]["name"]))
    return registry.detach(name)


def forget_sandbox(name):
    return registry.forget(name)
