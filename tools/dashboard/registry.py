"""The sandboxes the dashboard knows, one TOML file each under ~/.ananke (or $ANANKE_HOME, or .ananke under $MYTH_OF_ER_HOME).

A sandbox is a directory with the two trees Moirae and Moirai keep, `moirae/` (MOIRAE_PATH) and `moirai/`
(MOIRAI_PATH), which may be on external storage. Its file `<name>.toml` says where it is and whether it is
attached; detaching keeps the file (so the sandbox is remembered, and can be attached again when its volume is
back) and `forget` removes it. Nothing here ever deletes a sandbox's own files.
"""
from __future__ import annotations

import datetime
import os
import re
from pathlib import Path

from . import suite, tomlio

NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
RESERVED = {"default"}
MARKER = "ananke-sandbox.toml"   # inside the sandbox directory: its name, origin and creation time
# A Unix socket path may hold 103 characters on macOS; the longest the engines bind is below the session
# directory of a tree.
SOCKET_SUFFIX = "/session/0123456789ABCDEF/backend.sock"
SOCKET_LIMIT = 103


class RegistryError(Exception):
    pass


def home():
    """$ANANKE_HOME, else .ananke under $MYTH_OF_ER_HOME, else ~/.ananke."""
    configured = os.environ.get("ANANKE_HOME")
    if configured:
        return Path(configured).expanduser()
    try:
        return suite.tree(".ananke")
    except suite.SuiteHomeError as error:
        raise RegistryError(str(error)) from None


class Sandbox:
    def __init__(self, name, path, attached=True, created="", cloned_from="", file=None):
        self.name, self.path, self.attached = name, Path(path), attached
        self.created, self.cloned_from, self.file = created, cloned_from, file

    @property
    def moirae(self):
        return self.path / "moirae"

    @property
    def moirai(self):
        return self.path / "moirai"

    @property
    def present(self):
        """True when the directory is reachable (an external volume may be unmounted)."""
        return self.path.is_dir()

    def to_dict(self):
        return {"name": self.name, "path": str(self.path), "attached": self.attached,
                "created": self.created, "cloned_from": self.cloned_from}


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def check_name(name):
    if not NAME.match(name or "") or name.lower() in RESERVED:
        raise RegistryError("a sandbox name is 1 to 64 letters, digits, dots, dashes or underscores, starting with "
                            "a letter or digit, and is not 'default'")


def socket_path_too_long(path):
    """The length of the longest socket path an engine would bind under the tree `path`/moirae, when over the limit."""
    length = len(str(Path(path) / "moirae")) + len(SOCKET_SUFFIX)
    return length if length > SOCKET_LIMIT else 0


def _write(sandbox):
    home().mkdir(parents=True, exist_ok=True)
    target = home() / (sandbox.name + ".toml")
    temporary = target.with_suffix(".toml.tmp")
    temporary.write_text(tomlio.dumps({
        "name": sandbox.name, "path": str(sandbox.path), "attached": sandbox.attached,
        "created": sandbox.created, "cloned_from": sandbox.cloned_from}), encoding="utf-8")
    os.replace(temporary, target)
    sandbox.file = target


def load(file):
    data = tomlio.loads(Path(file).read_text(encoding="utf-8"))
    return Sandbox(str(data.get("name") or Path(file).stem), data.get("path", ""), bool(data.get("attached", True)),
                   str(data.get("created", "")), str(data.get("cloned_from", "")), Path(file))


def sandboxes():
    """Every registered sandbox, by name. A file that cannot be read is skipped."""
    found = []
    if home().is_dir():
        for file in sorted(home().glob("*.toml")):
            try:
                found.append(load(file))
            except (OSError, tomlio.TomlError, ValueError):
                continue
    return found


def get(name):
    for sandbox in sandboxes():
        if sandbox.name == name:
            return sandbox
    raise RegistryError("no sandbox named %s is registered" % name)


def write_marker(path, name, cloned_from=""):
    (Path(path) / MARKER).write_text(tomlio.dumps({"name": name, "created": _now(), "cloned_from": cloned_from}),
                                     encoding="utf-8")


def read_marker(path):
    try:
        return tomlio.loads((Path(path) / MARKER).read_text(encoding="utf-8"))
    except (OSError, tomlio.TomlError):
        return {}


def attach(path, name=None, cloned_from="", force=False):
    """Registers the sandbox at `path` (or marks a registered one attached) and returns it."""
    path = Path(path).expanduser()
    if not path.is_absolute():
        raise RegistryError("the sandbox path must be absolute")
    path = Path(os.path.normpath(path))
    if not path.is_dir():
        raise RegistryError("%s is not a directory (is its volume mounted?)" % path)
    if not ((path / "moirae").is_dir() or (path / "moirai").is_dir()):
        raise RegistryError("%s holds neither a moirae/ nor a moirai/ tree" % path)
    marker = read_marker(path)
    name = name or marker.get("name") or path.name
    check_name(name)
    if not force and socket_path_too_long(path):
        raise RegistryError("the path is too long for the engines' sockets (%d of %d characters); use a shorter one"
                            % (socket_path_too_long(path), SOCKET_LIMIT))
    existing = {s.name: s for s in sandboxes()}
    for other in existing.values():
        if other.path == path and other.name != name:
            raise RegistryError("%s is already registered as %s" % (path, other.name))
    previous = existing.get(name)
    if previous is not None and previous.path != path and previous.attached and previous.present:
        raise RegistryError("a sandbox named %s is attached at %s" % (name, previous.path))
    sandbox = Sandbox(name, path, True, previous.created if previous else marker.get("created") or _now(),
                      cloned_from or (previous.cloned_from if previous else marker.get("cloned_from", "")))
    _write(sandbox)
    return sandbox


def detach(name):
    """Marks the sandbox detached; the caller has checked that nothing of it runs. Its files stay."""
    sandbox = get(name)
    sandbox.attached = False
    _write(sandbox)
    return sandbox


def forget(name):
    """Removes the registration (never the sandbox's files)."""
    sandbox = get(name)
    if sandbox.file is not None:
        sandbox.file.unlink()
    return sandbox
