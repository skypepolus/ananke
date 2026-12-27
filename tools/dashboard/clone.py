"""Cloning an installation into a sandbox: programs are copied, AOT files (the weights) are linked.

A clone holds its own copy of every program and kernel library, so it can be changed or rebuilt without touching the
original, and symbolic links to the original's AOT files, which are tens of gigabytes. Sessions, conversations and
the source checkpoints under models/ are not cloned; the sandbox starts with none. Links are absolute, so a sandbox
on external storage keeps working for as long as the original stays where it is (the dashboard shows a broken one).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

from . import registry, scan


class CloneError(Exception):
    pass


def _plan(source_bin):
    """(relative path, 'copy' or 'link') of every file under a bin/ directory."""
    plan = []
    for path in scan._walk(source_bin):
        if path.name == ".DS_Store":
            continue
        try:
            size = os.stat(path).st_size
        except OSError:
            continue    # a broken link in the original is not carried over
        plan.append((path.relative_to(source_bin), "link" if scan.is_aot(path.name, size) else "copy"))
    return plan


def clone(source_moirae, source_moirai, destination, name, progress=None, register=True):
    """Clones the trees at `source_*` into `destination`/moirae and /moirai, and registers it as `name`.

    `progress(done, total, text)` is called after each file. Returns a summary dictionary. The destination must not
    exist or must be empty; a failure leaves nothing registered (and removes what this call created).
    """
    registry.check_name(name)
    destination = Path(os.path.normpath(Path(destination).expanduser()))
    if not destination.is_absolute():
        raise CloneError("the destination must be an absolute path")
    if any(s.name == name for s in registry.sandboxes()):
        raise CloneError("a sandbox named %s is already registered" % name)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise CloneError("%s exists and is not empty" % destination)
    too_long = registry.socket_path_too_long(destination)
    if too_long:
        raise CloneError("the path is too long for the engines' sockets (%d of %d characters); use a shorter one"
                         % (too_long, registry.SOCKET_LIMIT))
    source_moirae, source_moirai = Path(source_moirae), Path(source_moirai)
    if not (source_moirae / "bin").is_dir() and not (source_moirai / "bin").is_dir():
        raise CloneError("there is nothing installed to clone")

    work = []   # (source file, target file, mode)
    for source, target_root in ((source_moirae, destination / "moirae"), (source_moirai, destination / "moirai")):
        if (source / "bin").is_dir():
            work += [(source / "bin" / rel, target_root / "bin" / rel, mode) for rel, mode in _plan(source / "bin")]
        if (source / "weights").is_dir():
            work += [(source / "weights" / p.name, target_root / "weights" / p.name, "link")
                     for p in sorted((source / "weights").iterdir()) if p.is_file()]

    created_destination = not destination.exists()
    summary = {"copied": 0, "linked": 0, "copied_bytes": 0, "linked_bytes": 0, "destination": str(destination)}
    try:
        for tree, source in (("moirae", source_moirae), ("moirai", source_moirai)):
            for sub in ("bin", "session") + (("weights", "models") if tree == "moirae" else ()):
                (destination / tree / sub).mkdir(parents=True, exist_ok=True)
            os.chmod(destination / tree / "session", 0o700)    # the gateways refuse a session directory others can read
        for done, (source, target, mode) in enumerate(work, 1):
            target.parent.mkdir(parents=True, exist_ok=True)
            size = os.stat(source).st_size
            if mode == "link":
                os.symlink(os.path.realpath(source), target)
                summary["linked"] += 1
                summary["linked_bytes"] += size
            else:
                shutil.copy2(source, target)
                summary["copied"] += 1
                summary["copied_bytes"] += size
            if progress:
                progress(done, len(work), str(target.relative_to(destination)))
        registry.write_marker(destination, name, cloned_from="default")
        if register:
            registry.attach(destination, name, cloned_from="default")
    except BaseException as error:
        # Only what this call made: links and copies go, the original is never touched.
        if created_destination:
            shutil.rmtree(destination, ignore_errors=True)
        else:
            for child in destination.iterdir():
                shutil.rmtree(child, ignore_errors=True) if child.is_dir() and not child.is_symlink() else child.unlink()
        if isinstance(error, (OSError, registry.RegistryError)):
            raise CloneError(str(error)) from error
        raise
    return summary
