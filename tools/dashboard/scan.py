"""What an installation (a Moirae tree and a Moirai tree) holds, read from the files and never from a running process."""
from __future__ import annotations

import os
import re
from pathlib import Path

HEX16 = re.compile(r"^[0-9A-Fa-f]{16}$")
PRECISIONS = ("fp16", "q8_0", "q4_k_m")
# An AOT file is what a converter wrote for an engine to map: weights, vocabularies, vision towers.
AOT_SUFFIXES = ("_aot.bin", ".aot")
LARGE = 256 * 1024 * 1024   # a file this big in bin/ is treated as an AOT even if it is not named like one


def is_aot(name, size=0):
    return name.endswith(AOT_SUFFIXES) or size >= LARGE


def file_kind(name, executable, size=0):
    if is_aot(name, size):
        return "aot"
    if name.endswith(".metallib"):
        return "kernels"
    return "program" if executable else "other"


def describe(path, base):
    """One file under bin/: its size (a link's target's), kind, and whether it is a link, and where to."""
    info = {"path": str(path.relative_to(base)), "link": "", "broken": False}
    try:
        status = os.lstat(path)
    except OSError:
        info.update(size=0, kind="other", broken=True)
        return info
    link = os.path.islink(path)
    if link:
        info["link"] = os.readlink(path)
        try:
            status = os.stat(path)
        except OSError:
            info.update(size=0, kind=file_kind(path.name, False), broken=True)
            return info
    info["size"] = status.st_size
    info["kind"] = file_kind(path.name, bool(status.st_mode & 0o111) and not path.is_dir(), status.st_size)
    return info


def _walk(base):
    stack, found = [base], []
    while stack:
        directory = stack.pop()
        try:
            entries = sorted(os.scandir(directory), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                stack.append(path)
            else:
                found.append(path)
    return found


# Some models keep their AOT weights outside bin/: MiniLM and RWKV-7 are
# streamed into <root>/weights/ (see model_registry.py). Their names map to
# the family directory under bin/ that carries their programs.
TOP_LEVEL_WEIGHTS = {
    "all-MiniLM-L6-v2.aot": "minilm",
}


def top_level_weight_family(name):
    if name in TOP_LEVEL_WEIGHTS:
        return TOP_LEVEL_WEIGHTS[name]
    if name.startswith("rwkv7-") and name.endswith(".aot"):
        return "rwkv7"
    return None


def models(root):
    """The model families under <root>/bin, each with its files, precisions and sizes.

    Top-level weights under <root>/weights/ are folded into the family that
    owns them, so a model whose weights live outside bin/ (MiniLM, RWKV-7)
    still reports its AOT size instead of 0."""
    root = Path(root)
    bin_dir = root / "bin"
    families = {}
    if bin_dir.is_dir():
        for path in _walk(bin_dir):
            parts = path.relative_to(bin_dir).parts
            if len(parts) < 2 or parts[-1] == ".DS_Store":
                continue    # a loose file in bin/ belongs to no model
            family = families.setdefault(parts[0], {"name": parts[0], "files": []})
            family["files"].append(describe(path, bin_dir / parts[0]))
    weights_dir = root / "weights"
    if weights_dir.is_dir():
        for path in sorted(weights_dir.iterdir(), key=lambda p: p.name):
            try:
                mode = os.lstat(path).st_mode
            except OSError:
                continue
            if not (os.path.isfile(path) or os.path.islink(path)) or not is_aot(path.name):
                continue
            family_name = top_level_weight_family(path.name)
            if family_name is None:
                continue
            family = families.setdefault(family_name, {"name": family_name, "files": []})
            family["files"].append(describe(path, root))
    if not families:
        return []
    result = []
    for name, family in sorted(families.items()):
        files = family["files"]
        precisions = sorted({Path(f["path"]).parts[-2] for f in files
                             if f["kind"] == "aot" and len(Path(f["path"]).parts) > 1
                             and Path(f["path"]).parts[-2] in PRECISIONS}, key=PRECISIONS.index)
        result.append({
            "name": name,
            "precisions": precisions,
            "programs": sum(1 for f in files if f["kind"] == "program"),
            "aot": sum(1 for f in files if f["kind"] == "aot"),
            "aot_bytes": sum(f["size"] for f in files if f["kind"] == "aot"),
            "linked": sum(1 for f in files if f["kind"] == "aot" and f["link"]),
            "broken": sum(1 for f in files if f["broken"]),
            "own_bytes": sum(f["size"] for f in files if not f["link"]),
            "files": files,
        })
    return result


def count_sessions(directory):
    try:
        return sum(1 for e in os.scandir(directory) if HEX16.match(e.name) and e.is_dir(follow_symlinks=False))
    except OSError:
        return 0


def moirae(root):
    root = Path(root)
    found = models(root)
    weights = []
    if (root / "weights").is_dir():
        weights = [describe(p, root / "weights") for p in sorted((root / "weights").iterdir()) if p.is_file()]
    source_models = sorted(e.name for e in os.scandir(root / "models") if e.is_dir()) if (root / "models").is_dir() else []
    return {"path": str(root), "exists": root.is_dir(), "models": found, "weights": weights,
            "sources": source_models, "sessions": count_sessions(root / "session"),
            "broken": sum(m["broken"] for m in found) + sum(1 for w in weights if w["broken"])}


def moirai(root):
    root = Path(root)
    programs = []
    if (root / "bin").is_dir():
        programs = [d for d in (describe(p, root / "bin") for p in sorted((root / "bin").iterdir()) if p.is_file())
                    if d["kind"] == "program"]
    return {"path": str(root), "exists": root.is_dir(), "programs": programs,
            "conversations": count_sessions(root / "session")}


def installation(moirae_root, moirai_root):
    return {"moirae": moirae(moirae_root), "moirai": moirai(moirai_root)}
