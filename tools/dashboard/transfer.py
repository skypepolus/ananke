"""Exporting an installation's conversations and settings, and importing them into a new sandbox.

Attach and detach register a folder where it is and leave its files alone. Export and import move what a person made
(their conversations and settings) to another place, as one bundle that a sandbox on another Mac or drive can take up.

A bundle is a folder, or the same files in a `.tar.gz`:

    export.json                              what is in it, and a checksum of every other file
    conversations/<ID>/conversation.json     each conversation, as the gateways keep it
    settings/settings.toml, settings/system.txt   the installation's settings and default system prompt

Weights, programs, engine sessions and the history index are not in it: they are the machine's, tens of gigabytes
and more, and are made again from the model's repository. An import makes a new sandbox like a clone (programs
copied, weights linked to the ones this Mac already has) and puts the bundle in it, and the manifest says which models
the conversations used, so what this Mac is missing can be told. A conversation's links to its engine sessions are
kept for their model names but cleared of their revision and digest, which makes a gateway replay the conversation
into a new engine session on its next turn (as after an edit of its system prompt).

Only conversations no gateway has open, closed cleanly and with nothing pending, are exported; the others are listed
as skipped, with the reason.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath

from . import clone as cloning
from . import registry, scan, sessions, settings, tomlio

FORMAT = "ananke-export"
VERSION = 1
MANIFEST = "export.json"
CONTENTS = ("conversations", "settings")
ARCHIVE_SUFFIX = ".tar.gz"
MAX_FILE_BYTES = 512 * 1024 ** 2      # one conversation
MAX_BUNDLE_BYTES = 8 * 1024 ** 3      # everything in an archive, once unpacked
MAX_FILES = 200_000
_ID = re.compile(r"^[0-9A-F]{16}$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class TransferError(Exception):
    pass


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _read_private(path, limit=MAX_FILE_BYTES):
    """The bytes of a regular file of the user's, refusing links and anything over `limit`."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as error:
        raise TransferError("cannot read %s: %s" % (path, error.strerror or error))
    with os.fdopen(descriptor, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise TransferError("%s is not a regular file" % path)
        data = source.read(limit + 1)
    if len(data) > limit:
        raise TransferError("%s is larger than %d MiB" % (path, limit // 1024 ** 2))
    return data


def _write_private(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())


def _why_not_exported(directory, data):
    if sessions._locked(directory):
        return "a gateway has it open"
    if data.get("status") != "clean":
        return "it is not closed (a gateway has it open, or it ended uncleanly)"
    if data.get("pending"):
        return "it has an unfinished turn"
    if not data.get("complete", True):
        return "it is a legacy conversation"
    return ""


def _last_model(data):
    links = [link for link in data.get("links", []) if isinstance(link, dict)]
    identity = links[-1].get("identity") if links else None
    return identity.get("model", "") if isinstance(identity, dict) and isinstance(identity.get("model"), str) else ""


# ---- export ---------------------------------------------------------------------------------------------------

def export_installation(name, moirai_root, moirae_root, destination, contents=CONTENTS, archive=False, progress=None):
    """Exports installation `name`'s conversations and/or settings to `destination` (a new folder, or with `archive` a
    new `.tar.gz` file). `progress(done, total, text)` is called after each file. Returns a summary dictionary."""
    contents = tuple(dict.fromkeys(contents))
    if not contents or any(item not in CONTENTS for item in contents):
        raise TransferError("what to export is %s" % " and/or ".join(CONTENTS))
    destination = Path(os.path.normpath(Path(destination).expanduser()))
    if not destination.is_absolute():
        raise TransferError("the destination must be an absolute path")
    if archive and not destination.name.endswith(ARCHIVE_SUFFIX):
        destination = destination.with_name(destination.name + ARCHIVE_SUFFIX)
    if archive and destination.exists():
        raise TransferError("%s already exists" % destination)
    if not archive and destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise TransferError("%s exists and is not empty" % destination)

    root = sessions._root(moirai_root)
    work = []          # (relative path in the bundle, source file)
    conversations, skipped = [], []
    if "conversations" in contents and root.is_dir():
        for entry in sorted(os.scandir(root), key=lambda item: item.name):
            if not (_ID.match(entry.name) and entry.is_dir(follow_symlinks=False)):
                continue
            record = Path(entry.path) / "conversation.json"
            if not record.is_file():
                continue    # an engine session's directory, or a conversation that was never saved
            session_id = entry.name
            data = sessions._read(record)
            if data is None:
                skipped.append({"id": session_id, "reason": "its record is unreadable"})
                continue
            reason = _why_not_exported(Path(entry.path), data)
            if reason:
                skipped.append({"id": session_id, "reason": reason})
                continue
            work.append(("conversations/%s/conversation.json" % session_id, record))
            conversations.append({"id": session_id, "title": sessions._title(data), "model": _last_model(data),
                                  "messages": len(data["messages"]), "modified": os.stat(record).st_mtime})
    has_prompt = has_toml = False
    if "settings" in contents:
        if settings.toml_path(name).is_file():
            work.append(("settings/settings.toml", settings.toml_path(name)))
            has_toml = True
        if settings.prompt_path(name).is_file():
            work.append(("settings/system.txt", settings.prompt_path(name)))
            has_prompt = True
    if not work:
        raise TransferError("there is nothing to export (no conversation that can be exported, and no settings)")

    manifest = {"format": FORMAT, "version": VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source": name, "contents": list(contents), "conversations": conversations, "skipped": skipped,
                "models": [{"name": model["name"], "precisions": model["precisions"]}
                           for model in scan.models(moirae_root)],
                "settings": {"toml": has_toml, "prompt": has_prompt}, "files": {}}
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".ananke-export-", dir=destination.parent))
    try:
        for done, (relative, source) in enumerate(work, 1):
            data = _read_private(source)
            if relative.startswith("conversations/") and relative.endswith("conversation.json"):
                _check_record(json.loads(data.decode("utf-8")), relative.split("/")[1])
            manifest["files"][relative] = {"size": len(data), "sha256": _sha256(data)}
            _write_private(stage / relative, data)
            if progress:
                progress(done, len(work), relative)
        _write_private(stage / MANIFEST, json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8"))
        for directory, names, _ in os.walk(stage):
            os.chmod(directory, 0o700)
        if archive:
            partial = destination.with_name(destination.name + ".partial")
            with tarfile.open(partial, "w:gz") as bundle:
                for path in sorted(stage.rglob("*")):
                    info = bundle.gettarinfo(str(path), arcname=path.relative_to(stage).as_posix())
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    info.mode = 0o700 if info.isdir() else 0o600
                    info.mtime = int(time.time())
                    if info.isdir():
                        bundle.addfile(info)
                    else:
                        with open(path, "rb") as content:
                            bundle.addfile(info, content)
            os.chmod(partial, 0o600)
            os.replace(partial, destination)
        else:
            if destination.exists():
                destination.rmdir()
            os.replace(stage, destination)
            stage = None
    except (OSError, ValueError) as error:
        raise TransferError(str(error)) from error
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        partial = destination.with_name(destination.name + ".partial")
        if archive and partial.exists():
            partial.unlink()
    return {"destination": str(destination), "archive": archive, "conversations": len(conversations),
            "skipped": skipped, "settings": has_toml or has_prompt,
            "bytes": sum(item["size"] for item in manifest["files"].values())}


def _check_record(data, session_id):
    """A conversation record the gateways would take: the fields they require, of the right types."""
    required = {"version", "id", "title", "complete", "pending", "pending_user", "replayable", "status", "messages",
                "links"}
    valid = (isinstance(data, dict) and required.issubset(data) and data["version"] == 1 and data["id"] == session_id
             and (data["title"] is None or isinstance(data["title"], str))
             and data["status"] in ("active", "clean") and isinstance(data["messages"], list)
             and isinstance(data["links"], list) and type(data["pending"]) is bool
             and type(data["replayable"]) is bool and type(data["complete"]) is bool
             and (data["pending_user"] is None or isinstance(data["pending_user"], str))
             and data["pending"] == (data["pending_user"] is not None)
             and all(isinstance(m, dict) and isinstance(m.get("content"), str)
                     and m.get("role") in ("system", "developer", "user", "assistant") for m in data["messages"])
             and all(isinstance(link, dict) and isinstance(link.get("identity"), dict)
                     and isinstance(link.get("id"), str) and _ID.match(link["id"]) for link in data["links"])
             and len({link["id"] for link in data["links"]}) == len(data["links"]))
    if not valid:
        raise TransferError("conversation %s is not a valid conversation record" % session_id)


# ---- opening a bundle -----------------------------------------------------------------------------------------

class Bundle:
    """An export, opened for reading: `.root` is the folder that holds it and `.manifest` its checked manifest. Use it
    as a context manager; an archive is unpacked into a private temporary folder that is removed on exit."""

    def __init__(self, source):
        self.source = Path(os.path.normpath(Path(source).expanduser()))
        self._temporary = None
        self.root = self.source
        try:
            if self.source.is_dir():
                pass
            elif self.source.is_file():
                self._temporary = tempfile.TemporaryDirectory(prefix="ananke-import-")
                self.root = Path(self._temporary.name)
                self._unpack()
            else:
                raise TransferError("%s does not exist" % self.source)
            self.manifest = self._verify()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def _unpack(self):
        """Writes the archive's files under `root`, refusing anything but plain files below it."""
        total = count = 0
        try:
            with tarfile.open(self.source, "r:*") as bundle:
                for member in bundle:
                    name = PurePosixPath(member.name)
                    if member.isdir():
                        continue
                    if not member.isreg():
                        raise TransferError("the archive holds %s, which is not a plain file" % member.name)
                    if name.is_absolute() or ".." in name.parts or not name.parts:
                        raise TransferError("the archive holds %s, which is outside the bundle" % member.name)
                    count += 1
                    total += member.size
                    if count > MAX_FILES or total > MAX_BUNDLE_BYTES or member.size > MAX_FILE_BYTES:
                        raise TransferError("the archive is larger than an export can be")
                    target = self.root.joinpath(*name.parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    source = bundle.extractfile(member)
                    with open(target, "wb") as out:
                        shutil.copyfileobj(source, out)
        except (tarfile.TarError, EOFError, OSError) as error:
            raise TransferError("%s is not a readable export: %s" % (self.source, error)) from error

    def _verify(self):
        """Reads the manifest and checks every file against it; refuses a bundle with a file it does not list."""
        try:
            manifest = json.loads(_read_private(self.root / MANIFEST, 4 * 1024 ** 2).decode("utf-8"))
        except (TransferError, ValueError) as error:
            raise TransferError("%s is not an export (no readable %s)" % (self.source, MANIFEST)) from error
        if (not isinstance(manifest, dict) or manifest.get("format") != FORMAT
                or not isinstance(manifest.get("files"), dict) or not isinstance(manifest.get("conversations"), list)):
            raise TransferError("%s is not an export" % self.source)
        if manifest.get("version") != VERSION:
            raise TransferError("this export is version %s; this dashboard reads version %d" % (
                manifest.get("version"), VERSION))
        listed = manifest["files"]
        for relative, info in listed.items():
            parts = PurePosixPath(relative).parts
            if (not isinstance(info, dict) or not parts or ".." in parts or relative.startswith("/")
                    or not _SHA.match(str(info.get("sha256")))):
                raise TransferError("the manifest lists a file it should not: %s" % relative)
            if _sha256(_read_private(self.root.joinpath(*parts))) != info["sha256"]:
                raise TransferError("%s does not match its checksum: the export is damaged" % relative)
        present = {path.relative_to(self.root).as_posix() for path in self.root.rglob("*") if path.is_file()}
        extra = present - set(listed) - {MANIFEST}
        if extra:
            raise TransferError("the export holds a file its manifest does not list: %s" % sorted(extra)[0])
        for item in manifest["conversations"]:
            if (not isinstance(item, dict) or not _ID.match(str(item.get("id")))
                    or "conversations/%s/conversation.json" % item["id"] not in listed):
                raise TransferError("the manifest lists a conversation it holds no file for")
        return manifest


def inspect_bundle(source, moirae_root=None):
    """What an export holds, and (with `moirae_root`, the tree an import would take its weights from) which of its
    models that tree lacks: {"source", "created", "contents", "conversations", "skipped", "settings", "models",
    "missing_models"}."""
    with Bundle(source) as bundle:
        manifest = bundle.manifest
    models = [item for item in manifest.get("models", []) if isinstance(item, dict) and isinstance(item.get("name"), str)]
    missing = inspect_missing(manifest, moirae_root) if moirae_root is not None else []
    return {"source": manifest.get("source", ""), "created": manifest.get("created", ""),
            "contents": manifest.get("contents", []), "conversations": manifest["conversations"],
            "skipped": manifest.get("skipped", []), "settings": manifest.get("settings", {}),
            "models": models, "missing_models": missing,
            "archive": Path(source).expanduser().is_file()}


# ---- import ---------------------------------------------------------------------------------------------------

def import_bundle(source, name, destination, source_moirae, source_moirai, progress=None):
    """Makes the sandbox `name` at `destination` (as a clone of the installation at `source_*`: programs copied, weights
    linked) and puts the export at `source` into it. Returns what was done, and what is missing."""
    registry.check_name(name)
    with Bundle(source) as bundle:
        manifest = bundle.manifest
        # Everything that can be refused is checked before the sandbox is made.
        prompt = None
        if manifest.get("settings", {}).get("prompt"):
            try:
                prompt = (bundle.root / "settings" / "system.txt").read_bytes().decode("utf-8")
                settings.check_prompt(prompt)
            except (OSError, UnicodeDecodeError, settings.SettingsError) as error:
                raise TransferError("the export's system prompt is not usable: %s" % error) from error
        toml = None
        if manifest.get("settings", {}).get("toml"):
            try:
                toml = tomlio.loads((bundle.root / "settings" / "settings.toml").read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, tomlio.TomlError) as error:
                raise TransferError("the export's settings are not usable: %s" % error) from error
        records = []
        for item in manifest["conversations"]:
            data = json.loads((bundle.root / "conversations" / item["id"] / "conversation.json").read_text("utf-8"))
            _check_record(data, item["id"])
            if data["status"] != "clean" or data["pending"]:
                raise TransferError("conversation %s was not closed when it was exported" % item["id"])
            records.append(data)

        destination = Path(os.path.normpath(Path(destination).expanduser()))
        summary = cloning.clone(source_moirae, source_moirai, destination, name, progress=progress, register=False)
        try:
            session_root = destination / "moirai" / "session"
            for data in records:
                for link in data["links"]:
                    link["revision"] = None    # replayed into a new engine session on the next turn
                    link["digest"] = None
                    link["identity"]["engine_root"] = str(destination / "moirae" / "session")   # not the source's
                directory = session_root / data["id"]
                directory.mkdir(mode=0o700)
                _write_private(directory / "conversation.json",
                               json.dumps(data, ensure_ascii=True, sort_keys=True).encode("utf-8"))
            registry.attach(destination, name, cloned_from="default")
        except BaseException:
            shutil.rmtree(destination, ignore_errors=True)
            raise

    warnings = _restore_settings(name, destination / "moirai", prompt, toml)
    missing = inspect_missing(manifest, destination / "moirae")
    summary.update(conversations=len(records), settings=bool(prompt is not None or toml is not None),
                   missing_models=missing, warnings=warnings, name=name)
    return summary


def inspect_missing(manifest, moirae_root):
    have = {model["name"]: set(model["precisions"]) for model in scan.models(moirae_root)}
    missing = []
    for item in manifest.get("models", []):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        precisions = [p for p in item.get("precisions", []) if p not in have.get(item["name"], set())]
        if item["name"] not in have or precisions:
            missing.append({"name": item["name"], "precisions": precisions or item.get("precisions", [])})
    return missing


def _restore_settings(name, moirai_root, prompt, toml):
    """Gives the new sandbox the exported settings, or the default's when the export has none (as a clone has). A
    built-in server that was on in the export but whose program this sandbox lacks is left off, and said so."""
    warnings = []
    if prompt is None and toml is None:
        settings.copy(settings.DEFAULT, name)
        return warnings
    if prompt is not None:
        settings.set_prompt(name, prompt)
    if toml is not None:
        settings._write(settings.toml_path(name), tomlio.dumps(toml).encode("utf-8"))
        present = settings.installed(moirai_root)
        chosen = settings.load(name)["builtin_mcp"]
        off = {server: False for server in settings.BUILTIN if chosen.get(server) and not present[server]}
        if off:
            settings.set_builtin(name, off)
            warnings.append("built-in MCP %s was on in the export but is not installed here, so it is off" % (
                ", ".join(sorted(off))))
    return warnings
