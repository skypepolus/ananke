"""The conversations of a Moirai tree, and editing the system prompt of one that is not in use.

A conversation is `<moirai>/session/<16 hex>/conversation.json`, owned by the gateway that has it open through an
exclusive lock on `conversation.lock` (moirai/conversation.py and src/coord.c). The dashboard may rewrite one only
while it can take that lock itself, which means no gateway has the conversation open, and while the conversation
can be replayed: the edited prompt reaches the model by replaying the conversation into a new engine session, so a
conversation that cannot be replayed (tool calls, model-specific control tokens, an unfinished turn) is refused.

An edit changes the first message (the system message) and clears the revision and digest of every engine link, so
that neither gateway resumes an engine session that has seen the old prompt.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import tempfile
from pathlib import Path

from . import settings

SESSION_ID = re.compile(r"^[0-9A-Fa-f]{16}$")
# A picture or video in a user message is a marker (moirai/images.py): two private-use characters around a 32-digit name,
# of a video when it begins with "v".
_PICTURE = re.compile("\ue002([0-9a-fv])[0-9a-f]{31}\ue003")
_UNPRINTABLE = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\ue000-\uf8ff\ufff9-\ufffc]")
REPLAY_CONTROLS = ("think", "/think", "<think>", "</think>")   # reasoning markers, which every template that replays accepts


class SessionError(Exception):
    pass


def _root(moirai_root):
    return Path(moirai_root) / "session"


def _read(path):
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        with os.fdopen(descriptor, "r", encoding="utf-8") as source:
            data = json.load(source)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and isinstance(data.get("messages"), list) else None


def _locked(directory):
    """Whether a gateway holds the conversation open (its lock cannot be taken)."""
    try:
        descriptor = os.open(directory / "conversation.lock", os.O_RDWR | os.O_NOFOLLOW)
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


def blocker(data):
    """Why the conversation's system prompt cannot be edited, or "" when it can."""
    if data.get("status") != "clean":
        return "it is not closed (a gateway has it open, or it ended uncleanly)"
    if data.get("pending"):
        return "it has an unfinished turn"
    if not data.get("complete", True):
        return "it is a legacy conversation"
    if not data.get("replayable", True):
        return "it cannot be replayed, so a new prompt could not reach the model"
    for message in data["messages"]:
        if not isinstance(message, dict):
            return "its record is malformed"
        if message.get("tool_events"):
            return "it holds tool calls, which a replay cannot reproduce"
        if [c for c in message.get("controls") or () if c not in REPLAY_CONTROLS]:
            return "it holds model-specific control tokens, which a replay cannot reproduce"
    return ""


def _system(data):
    messages = data["messages"]
    if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
        content = messages[0].get("content")
        return content if isinstance(content, str) else ""
    return ""


def _readable(text):
    """`text` on one line, a picture or video marker as a word and no character a window cannot show."""
    text = _PICTURE.sub(lambda match: "[video] " if match.group(1) == "v" else "[picture] ", text)
    return " ".join(_UNPRINTABLE.sub("", text).split())


def _title(data):
    if isinstance(data.get("title"), str) and data["title"]:
        return _readable(data["title"])[:60]
    for message in data["messages"]:
        if isinstance(message, dict) and message.get("role") == "user" and isinstance(message.get("content"), str):
            return _readable(message["content"])[:60]
    return ""


def conversations(moirai_root, limit=100):
    """The newest `limit` conversations (all when 0): id, title, model, message count, modified time, whether a
    gateway has it open, the first 120 characters of its system prompt, and why it cannot be edited ("" if it can)."""
    root = _root(moirai_root)
    try:
        entries = [e for e in os.scandir(root) if SESSION_ID.match(e.name) and e.is_dir(follow_symlinks=False)]
    except OSError:
        return []
    stamped = []
    for entry in entries:
        try:
            stamped.append((os.stat(os.path.join(entry.path, "conversation.json")).st_mtime, entry))
        except OSError:
            continue    # an engine session's directory, or a conversation that was never saved
    stamped.sort(key=lambda pair: pair[0], reverse=True)
    result = []
    for modified, entry in stamped[:limit or None]:
        data = _read(os.path.join(entry.path, "conversation.json"))
        if data is None:
            continue
        links = [link for link in data.get("links", []) if isinstance(link, dict)]
        identity = links[-1].get("identity") if links else None
        active = _locked(Path(entry.path))
        reason = "a gateway has it open" if active else blocker(data)
        result.append({"id": entry.name.upper(), "title": _title(data), "modified": modified,
                       "model": identity.get("model", "") if isinstance(identity, dict) else "",
                       "messages": len(data["messages"]), "active": active, "system": _system(data)[:120],
                       "editable": not reason, "reason": reason})
    return result


def get_system(moirai_root, session_id):
    data = _read(_root(moirai_root) / _check(session_id) / "conversation.json")
    if data is None:
        raise SessionError("no conversation %s" % session_id)
    return _system(data)


def _check(session_id):
    if not isinstance(session_id, str) or not SESSION_ID.match(session_id):
        raise SessionError("a conversation ID is 16 hexadecimal digits")
    return session_id.upper()


def set_system(moirai_root, session_id, text):
    """Replaces (or, for blank `text`, removes) the system prompt of an idle, replayable conversation."""
    settings.check_prompt(text)
    session_id = _check(session_id)
    root = _root(moirai_root)
    directory = root / session_id
    if not (directory / "conversation.json").is_file():
        raise SessionError("no conversation %s" % session_id)
    descriptors = []
    try:
        # The same locks a gateway takes (moirai/conversation.py): a shared one on the root, which a maintenance
        # run holds exclusively, and an exclusive one on the conversation.
        for path, mode in ((root / ".maintenance.lock", fcntl.LOCK_SH), (directory / "conversation.lock", fcntl.LOCK_EX)):
            try:
                descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            except OSError as error:
                raise SessionError("cannot open %s: %s" % (path.name, error))
            descriptors.append(descriptor)
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
                raise SessionError("%s must be a private file of yours" % path.name)
            try:
                fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SessionError("a gateway or a maintenance run has %s open" % (
                    "the conversation" if path.name == "conversation.lock" else "the session store"))
        data = _read(directory / "conversation.json")
        if data is None:
            raise SessionError("conversation %s is unreadable" % session_id)
        reason = blocker(data)
        if reason:
            raise SessionError("conversation %s cannot be edited: %s" % (session_id, reason))
        messages = data["messages"]
        has = bool(messages) and isinstance(messages[0], dict) and messages[0].get("role") == "system"
        if not text.strip(" \t\r\n"):
            if has:
                del messages[0]
            else:
                return False
        elif has:
            if messages[0].get("content") == text:
                return False
            messages[0] = {"role": "system", "content": text}
        else:
            messages.insert(0, {"role": "system", "content": text})
        for link in data.get("links", []):
            if isinstance(link, dict):
                link["revision"] = None
                link["digest"] = None
        _save(directory, data)
        return True
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def _save(directory, data):
    descriptor, temporary = tempfile.mkstemp(prefix=".conversation-", dir=directory)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as target:
            json.dump(data, target, ensure_ascii=True, sort_keys=True)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, directory / "conversation.json")
        directory_descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
