"""What an installation keeps on disk, a quota on it, and what is done when it is over.

An installation keeps, besides its weights and programs (the machine's, made again from the model's repository):

    <moirai>/session/<ID>/       a conversation: its record (conversation.json), its summary, the index of its history
    <moirae>/session/<ID>/       an engine session: its token history, its metadata, and the KV cache and state checkpoint
                                 (attention.kv, mamba.state) that save a restart from reading the history again
    ~/.ananke/archive/<name>/    conversations that were archived

A conversation links to the engine sessions it ran in (`links` in its record). A *group* is a conversation with its engine
sessions, or an engine session no conversation links to. A group's last use is the newest modification time of its files.

The quota is one limit on all of it (`[disk] quota_gib`, settings.py). When what is kept is over it, the least recently
used groups go first, in this order, and never anything that is in use:

  1. their KV cache and checkpoint, which only save a replay of the token history (the engines do this too, up to the limit
     the dashboard gives them, `MOIRAE_KV_CACHE_LIMIT_BYTES`);
  2. the whole group, archived as one compressed file: the conversation's directory and its engine sessions' directories
     (without their caches), which `restore` unpacks again where they were, so that the conversation goes on as before;
  3. nothing more: a deletion is never automatic. What is still over the quota is reported.

A group is in use when a gateway holds its conversation (`conversation.lock`), a backend runs on one of its engine sessions
(`backend.lock`), its record is not closed cleanly or has a turn pending, or it was used in the last ten minutes.
"""
from __future__ import annotations

import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import tempfile
import time
from pathlib import Path

from . import registry

SESSION_ID = re.compile(r"^[0-9A-Fa-f]{16}$")
CACHE_FILES = ("attention.kv", "mamba.state")
MANIFEST = "archive.json"
FORMAT = "ananke-session-archive"
SUFFIX = ".tar.gz"
RECENT_SECONDS = 600
MAX_ARCHIVE_FILES = 200_000


class DiskError(Exception):
    pass


def archive_directory(name):
    return registry.home() / "archive" / name


def _allocated(path):
    try:
        info = os.lstat(path)
    except OSError:
        return 0, 0.0
    return info.st_blocks * 512, info.st_mtime


def _tree(path):
    """(bytes on disk, newest modification time) of a directory's files, links not followed."""
    total, newest = 0, 0.0
    stack = [str(path)]
    while stack:
        current = stack.pop()
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                stack.append(entry.path)
                continue
            size, modified = _allocated(entry.path)
            total += size
            newest = max(newest, modified)
    return total, newest


def _read_record(record):
    """(status, pending, [engine session IDs]) of a conversation's record; the status is None when it cannot be read."""
    try:
        with open(record, encoding="utf-8") as source:
            data = json.load(source)
    except (OSError, ValueError):
        return None, False, []
    if not isinstance(data, dict):
        return None, False, []
    found = []
    for link in data.get("links") or ():
        identifier = link.get("id") if isinstance(link, dict) else None
        if isinstance(identifier, str) and SESSION_ID.match(identifier):
            found.append(identifier.upper())
    return data.get("status"), bool(data.get("pending")), found


def scan(name, moirai_root, moirae_root):
    """The groups an installation keeps, least recently used first, and the totals, in bytes on disk.

    {"groups": [{"id", "kind": "conversation"|"engine", "path", "bytes", "cache_bytes", "used", "engines": [ID, ...],
                 "status", "pending"}],
     "archives": bytes, "total": bytes, "cache": bytes, "engine_paths": {ID: path}}
    """
    moirai_sessions = Path(moirai_root) / "session"
    moirae_sessions = Path(moirae_root) / "session"
    engines = {}
    try:
        for entry in os.scandir(moirae_sessions):
            if SESSION_ID.match(entry.name) and entry.is_dir(follow_symlinks=False):
                size, newest = _tree(entry.path)
                cache = sum(_allocated(os.path.join(entry.path, file))[0] for file in CACHE_FILES)
                engines[entry.name.upper()] = {"path": entry.path, "bytes": size, "cache": cache, "used": newest}
    except OSError:
        pass
    groups, claimed = [], set()
    try:
        entries = [e for e in os.scandir(moirai_sessions) if SESSION_ID.match(e.name) and e.is_dir(follow_symlinks=False)]
    except OSError:
        entries = []
    for entry in entries:
        record = os.path.join(entry.path, "conversation.json")
        if not os.path.exists(record):
            continue
        status, pending, linked = _read_record(record)
        size, newest = _tree(entry.path)
        group = {"id": entry.name.upper(), "kind": "conversation", "path": entry.path, "bytes": size, "cache_bytes": 0,
                 "used": newest, "engines": [], "status": status, "pending": pending}
        for identifier in linked:
            engine = engines.get(identifier)
            if engine is not None and identifier not in claimed:
                claimed.add(identifier)
                group["engines"].append(identifier)
                group["bytes"] += engine["bytes"]
                group["cache_bytes"] += engine["cache"]
                group["used"] = max(group["used"], engine["used"])
        groups.append(group)
    for identifier, engine in engines.items():
        if identifier not in claimed:
            groups.append({"id": identifier, "kind": "engine", "path": engine["path"], "bytes": engine["bytes"],
                           "cache_bytes": engine["cache"], "used": engine["used"], "engines": [identifier],
                           "status": None, "pending": False})
    groups.sort(key=lambda group: group["used"])
    archives = 0
    try:
        archives = sum(_allocated(entry.path)[0] for entry in os.scandir(archive_directory(name)) if entry.is_file())
    except OSError:
        pass
    total = sum(group["bytes"] for group in groups) + archives
    return {"groups": groups, "archives": archives, "total": total,
            "cache": sum(group["cache_bytes"] for group in groups), "engine_paths": {i: e["path"] for i, e in engines.items()}}


def _locked(path, name):
    """Whether something holds the lock file `name` in directory `path` (it cannot be taken without waiting)."""
    try:
        descriptor = os.open(os.path.join(path, name), os.O_RDWR | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(descriptor)
    return False


def in_use(group, engine_paths, now=None):
    """Why a group may not be touched (a sentence), or "" when it may."""
    now = time.time() if now is None else now
    if group["kind"] == "conversation" and _locked(group["path"], "conversation.lock"):
        return "a gateway has the conversation open"
    for identifier in group["engines"]:
        if _locked(engine_paths.get(identifier, ""), "backend.lock"):
            return "a backend runs on its engine session"
    if now - group["used"] < RECENT_SECONDS:
        return "it was used in the last %d minutes" % (RECENT_SECONDS // 60)
    return ""


def archivable(group):
    """Why a group is not archived (a sentence), or "" when it may be: only a conversation, closed cleanly."""
    if group["kind"] != "conversation":
        return "an engine session no conversation links to"
    if group["status"] != "clean":
        return "it is not closed cleanly"
    if group["pending"]:
        return "it has an unfinished turn"
    return ""


def kv_limit(quota_bytes, report):
    """The most disk the engines may keep for KV caches and checkpoints under a quota, for MOIRAE_KV_CACHE_LIMIT_BYTES:
    what is left after everything else (at least one byte, since 0 means no limit to them)."""
    return max(quota_bytes - (report["total"] - report["cache"]), 1)


def _remove_caches(group, engine_paths):
    freed = 0
    for identifier in group["engines"]:
        for file in CACHE_FILES:
            path = os.path.join(engine_paths[identifier], file)
            size = _allocated(path)[0]
            try:
                os.unlink(path)
            except OSError:
                continue
            freed += size
    return freed


def _members(group, engine_paths):
    """[(path on disk, name in the archive)] of a group: every file of its directories, the caches left out."""
    found = []
    roots = [(group["path"], "moirai/" + group["id"])] if group["kind"] == "conversation" else []
    roots += [(engine_paths[i], "moirae/" + i) for i in group["engines"]]
    for root, prefix in roots:
        for current, directories, files in os.walk(root, followlinks=False):
            directories[:] = [d for d in directories if not os.path.islink(os.path.join(current, d))]
            relative = os.path.relpath(current, root)
            for file in files:
                if file in CACHE_FILES and prefix.startswith("moirae/"):
                    continue
                path = os.path.join(current, file)
                if os.path.islink(path) or not os.path.isfile(path):
                    continue
                found.append((path, prefix + ("" if relative == "." else "/" + relative) + "/" + file))
    return found


def _digest(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def archive(name, group, engine_paths):
    """Packs a group into <archive>/<ID>.tar.gz, checks the file by reading it back against the originals, and only then
    removes the group's directories. Returns the bytes the archive takes. Raises DiskError (or OSError) and leaves the group whole
    when anything fails or the group is in use."""
    reason = in_use(group, engine_paths) or archivable(group)
    if reason:
        raise DiskError("%s is not archived: %s" % (group["id"], reason))
    directory = archive_directory(name)
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    target = directory / (group["id"] + SUFFIX)
    if target.exists():
        raise DiskError("%s already exists" % target)
    held = []
    try:
        # Hold the locks while the group is packed and removed, so that no gateway or backend takes it meanwhile.
        for path, lock in [(group["path"], "conversation.lock")] + [(engine_paths[i], "backend.lock") for i in group["engines"]]:
            lock_path = os.path.join(path, lock)
            descriptor = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            held.append(descriptor)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise DiskError("%s is in use" % group["id"])
        members = _members(group, engine_paths)
        if len(members) > MAX_ARCHIVE_FILES:
            raise DiskError("%s has too many files to archive" % group["id"])
        manifest = {"format": FORMAT, "version": 1, "id": group["id"], "engines": group["engines"], "created": time.time(),
                    "files": {archive_name: {"sha256": _digest(path), "bytes": os.path.getsize(path)}
                              for path, archive_name in members}}
        descriptor, temporary = tempfile.mkstemp(prefix=".archive-", dir=str(directory))
        os.close(descriptor)
        try:
            with tarfile.open(temporary, "w:gz") as bundle:
                data = json.dumps(manifest, indent=1).encode("utf-8")
                info = tarfile.TarInfo(MANIFEST)
                info.size, info.mtime, info.mode = len(data), int(time.time()), 0o600
                bundle.addfile(info, io.BytesIO(data))
                for path, archive_name in members:
                    bundle.add(path, arcname=archive_name, recursive=False)
            with tarfile.open(temporary, "r:gz") as bundle:    # read back against what was written
                names = {member.name for member in bundle.getmembers()}
                if names != set(manifest["files"]) | {MANIFEST}:
                    raise DiskError("the archive of %s does not list what it should" % group["id"])
                for archive_name, entry in manifest["files"].items():
                    source = bundle.extractfile(archive_name)
                    hasher = hashlib.sha256()
                    for block in iter(lambda: source.read(1 << 20), b""):
                        hasher.update(block)
                    if hasher.hexdigest() != entry["sha256"]:
                        raise DiskError("the archive of %s does not read back as written" % group["id"])
            with open(temporary, "rb") as written:
                os.fsync(written.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, target)
        except BaseException:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise
        for path in [group["path"]] + [engine_paths[i] for i in group["engines"]]:
            shutil.rmtree(path, ignore_errors=True)
        return _allocated(target)[0]
    finally:
        for descriptor in held:
            os.close(descriptor)


def collect(name, quota_bytes, moirai_root, moirae_root, dry_run=False, now=None):
    """Brings what the installation keeps under `quota_bytes` as far as it can without deleting anything.

    Returns {"quota", "before", "after", "caches": [ID...], "archived": [ID...], "skipped": {ID: reason},
    "over": bytes still over the quota}. With `dry_run` nothing is changed and the lists say what would be.
    """
    report = scan(name, moirai_root, moirae_root)
    paths = report["engine_paths"]
    total = report["total"]
    result = {"quota": quota_bytes, "before": total, "caches": [], "archived": [], "skipped": {}}
    if quota_bytes <= 0 or total <= quota_bytes:
        result.update(after=total, over=0)
        return result
    for group in report["groups"]:    # least recently used first
        if total <= quota_bytes:
            break
        if group["cache_bytes"] == 0:
            continue
        busy = in_use(group, paths, now)
        if busy and busy != "it was used in the last %d minutes" % (RECENT_SECONDS // 60):
            result["skipped"][group["id"]] = busy
            continue
        # A cache goes whatever its age: only a running backend (or an open conversation) holds it.
        freed = group["cache_bytes"] if dry_run else _remove_caches(group, paths)
        total -= freed
        group["bytes"] -= freed
        group["cache_bytes"] = 0
        result["caches"].append(group["id"])
    for group in report["groups"]:
        if total <= quota_bytes:
            break
        reason = in_use(group, paths, now) or archivable(group)
        if reason:
            result["skipped"].setdefault(group["id"], reason)
            continue
        if dry_run:
            freed = group["bytes"]    # less what the archive takes; the real figure is known only when it is written
            total -= freed
        else:
            try:
                kept = archive(name, group, paths)
            except (DiskError, OSError, tarfile.TarError) as error:    # the group is whole whenever this is raised
                result["skipped"][group["id"]] = str(error)
                continue
            total -= group["bytes"] - kept
        result["archived"].append(group["id"])
    result.update(after=max(total, 0), over=max(total - quota_bytes, 0))
    return result


def archives(name):
    """The archives of an installation: [{"id", "bytes", "created", "file"}], oldest first."""
    found = []
    try:
        entries = list(os.scandir(archive_directory(name)))
    except OSError:
        return []
    for entry in entries:
        if entry.is_file() and entry.name.endswith(SUFFIX) and SESSION_ID.match(entry.name[:-len(SUFFIX)]):
            info = entry.stat()
            found.append({"id": entry.name[:-len(SUFFIX)], "bytes": info.st_blocks * 512, "created": info.st_mtime,
                          "file": entry.path})
    found.sort(key=lambda item: item["created"])
    return found


def restore(name, session_id, moirai_root, moirae_root):
    """Unpacks an archive where its directories were; the conversation goes on as before (its engine sessions read their
    history again, as their caches are not kept). Refuses when a directory is already there. Removes the archive."""
    if not SESSION_ID.match(session_id or ""):
        raise DiskError("an archive's ID is 16 hexadecimal digits")
    source = archive_directory(name) / (session_id.upper() + SUFFIX)
    if not source.is_file():
        raise DiskError("no archive of %s" % session_id.upper())
    roots = {"moirai": Path(moirai_root) / "session", "moirae": Path(moirae_root) / "session"}
    with tarfile.open(source, "r:gz") as bundle:
        try:
            manifest = json.loads(bundle.extractfile(MANIFEST).read())
        except (KeyError, ValueError, AttributeError):
            raise DiskError("%s is not an archive of a session" % source)
        if manifest.get("format") != FORMAT or not isinstance(manifest.get("files"), dict):
            raise DiskError("%s is not an archive of a session" % source)
        targets = set()
        for archive_name in manifest["files"]:
            parts = archive_name.split("/")
            if (len(parts) < 3 or parts[0] not in roots or not SESSION_ID.match(parts[1])
                    or any(part in ("", ".", "..") for part in parts) or archive_name.startswith("/")):
                raise DiskError("%s holds a name that is not a session file: %s" % (source, archive_name))
            targets.add((parts[0], parts[1]))
        for root, identifier in sorted(targets):
            if (roots[root] / identifier).exists():
                raise DiskError("%s/%s already exists; it is not overwritten" % (roots[root], identifier))
        written = []
        try:
            for archive_name, entry in manifest["files"].items():
                parts = archive_name.split("/")
                destination = roots[parts[0]].joinpath(*parts[1:])
                destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                hasher = hashlib.sha256()
                handle = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                written.append(destination)
                with os.fdopen(handle, "wb") as target:
                    member = bundle.extractfile(archive_name)
                    for block in iter(lambda: member.read(1 << 20), b""):
                        hasher.update(block)
                        target.write(block)
                if hasher.hexdigest() != entry["sha256"]:
                    raise DiskError("%s does not read back as it was archived" % archive_name)
        except BaseException:
            for root, identifier in targets:
                shutil.rmtree(roots[root] / identifier, ignore_errors=True)
            raise
    source.unlink()
    return {"id": session_id.upper(), "directories": sorted("%s/%s" % pair for pair in targets)}
