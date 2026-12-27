"""The suite's own home, $MYTH_OF_ER_HOME.

An absolute path that stands in for the user's home directory for the suite's trees: `.moirae`, `.moirai` and `.ananke`
are found under it when it is set, and under `~` when it is not. It lets a whole installation (programs, models,
conversations, the dashboard's own files) live in one directory, so that the quick start can be rehearsed, or a test run,
on the machine and the account in use. The gateway and the engines read the same variable (moirai/moirai/paths.py,
moirai/src/suite_path.h, moirae/include/moirae_paths.h). The specific variables (MOIRAE_PATH, MOIRAI_PATH, ANANKE_HOME)
still win over it.
"""
from __future__ import annotations

import os
from pathlib import Path


class SuiteHomeError(ValueError):
    pass


def home():
    """$MYTH_OF_ER_HOME as a Path, or None when it is unset or empty. A value that is not absolute is an error, never
    replaced by the real home."""
    value = os.environ.get("MYTH_OF_ER_HOME")
    if not value:
        return None
    if not os.path.isabs(value):
        raise SuiteHomeError("MYTH_OF_ER_HOME must be an absolute path, not %r" % value)
    return Path(os.path.normpath(value))


def tree(name):
    """`name` (".moirae", ".moirai" or ".ananke") under the suite home, or else under the user's home."""
    return (home() or Path.home()) / name
