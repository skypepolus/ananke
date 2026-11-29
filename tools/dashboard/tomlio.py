"""A reader and writer for the small subset of TOML the dashboard's files use.

Flat keys and one level of [tables]; values are strings, integers, floats, booleans and arrays of those.
Python 3.9's standard library has no TOML reader, and the dashboard must run on it, so the files are read
and written here (tests/test_dashboard_tomlio.py compares the reader with tomllib where that exists).
"""
from __future__ import annotations

import re

_ESCAPES = {"\\": "\\", '"': '"', "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}
_KEY = re.compile(r"^[A-Za-z0-9_-]+$")


class TomlError(ValueError):
    pass


def _parse_string(text, i):
    """The basic string starting at text[i] == '"': (value, index after it)."""
    out = []
    i += 1
    while i < len(text):
        c = text[i]
        if c == '"':
            return "".join(out), i + 1
        if c == "\\":
            i += 1
            if i >= len(text):
                break
            e = text[i]
            if e in _ESCAPES:
                out.append(_ESCAPES[e])
            elif e in "uU":
                n = 4 if e == "u" else 8
                out.append(chr(int(text[i + 1:i + 1 + n], 16)))
                i += n
            else:
                raise TomlError("bad escape \\%s" % e)
        else:
            out.append(c)
        i += 1
    raise TomlError("unterminated string")


def _parse_value(text, i):
    while i < len(text) and text[i] in " \t":
        i += 1
    if i >= len(text):
        raise TomlError("missing value")
    c = text[i]
    if c == '"':
        return _parse_string(text, i)
    if c == "'":
        j = text.index("'", i + 1)
        return text[i + 1:j], j + 1
    if c == "[":
        items = []
        i += 1
        while True:
            while i < len(text) and text[i] in " \t\n":
                i += 1
            if i >= len(text):
                raise TomlError("unterminated array")
            if text[i] == "]":
                return items, i + 1
            value, i = _parse_value(text, i)
            items.append(value)
            while i < len(text) and text[i] in " \t\n":
                i += 1
            if i < len(text) and text[i] == ",":
                i += 1
    j = i
    while j < len(text) and text[j] not in ",] \t#\n":
        j += 1
    word = text[i:j]
    if word == "true":
        return True, j
    if word == "false":
        return False, j
    try:
        return int(word.replace("_", ""), 0 if word[:2] in ("0x", "0o", "0b") else 10), j
    except ValueError:
        pass
    try:
        return float(word.replace("_", "")), j
    except ValueError:
        raise TomlError("bad value %r" % word) from None


def loads(text):
    data, table = {}, None
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            if line.startswith("["):
                name = line.strip("[] \t")
                if not _KEY.match(name) or line.startswith("[["):
                    raise TomlError("unsupported table header")
                table = data.setdefault(name, {})
                continue
            key, equals, rest = line.partition("=")
            key = key.strip()
            if key.startswith('"') and key.endswith('"') and len(key) > 1:
                key = key[1:-1]
            elif not _KEY.match(key):
                raise TomlError("bad key %r" % key)
            if not equals:
                raise TomlError("expected key = value")
            value, end = _parse_value(rest.strip(), 0)
            tail = rest.strip()[end:].strip()
            if tail and not tail.startswith("#"):
                raise TomlError("unexpected text after the value")
            (table if table is not None else data)[key] = value
        except (TomlError, ValueError) as error:
            raise TomlError("line %d: %s" % (number, error)) from None
    return data


def _format(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        escaped = (value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
                   .replace("\t", "\\t").replace("\r", "\\r"))
        return '"%s"' % "".join(c if ord(c) >= 0x20 and ord(c) != 0x7F else "\\u%04x" % ord(c) for c in escaped)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_format(v) for v in value) + "]"
    raise TypeError("cannot write %r as TOML" % type(value).__name__)


def dumps(data):
    lines = [k + " = " + _format(v) for k, v in data.items() if not isinstance(v, dict)]
    for name, table in data.items():
        if isinstance(table, dict):
            lines += ["", "[%s]" % name] + [k + " = " + _format(v) for k, v in table.items()]
    return "\n".join(lines).lstrip("\n") + "\n"
