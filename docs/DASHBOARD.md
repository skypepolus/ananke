# Ananke dashboard

A terminal and a native macOS window over one core (`tools/dashboard/`). They show the default installation
(`~/.moirae`, `~/.moirai`) and the sandboxes registered under `~/.ananke/`, and manage the sandboxes.

Phase 1 (this document) covers the registry, attach and detach, cloning, and process-tree memory. System prompts and
built-in MCP switches (phase 2), and realtime tool calls and streaming AOT installation (phase 3) are not built yet.

## Running

```bash
python3 tools/ananke_dash.py tui                  # terminal dashboard (curses)
swift run --package-path app/AnankeDashboard --scratch-path /tmp/ananke-swift   # native window
python3 tools/ananke_dash.py status [--json]      # what the windows show, as text or JSON
```

The core needs only the Python standard library (3.9 or later). The window finds `tools/ananke_dash.py` by walking up
from its executable; set `ANANKE_DASH_SCRIPT` to name it and `ANANKE_PYTHON` to choose the interpreter. Keep SwiftPM's
build directory (`--scratch-path`) out of a synced folder such as OneDrive.

Terminal keys: up/down select, `r` auto-refresh on/off, `i` interval (1, 2, 5, 10 s), `g` refresh now, `c` clone,
`a` attach, `d` detach, `f` forget, `q` quit.

## Commands

| Command | Effect |
| --- | --- |
| `status [--json] [--no-processes] [--files]` | installations, their models, sessions and process memory |
| `processes [--json]` | process trees of every installation with footprint and RSS |
| `clone NAME PATH` | clone the default installation into a new sandbox at `PATH` |
| `attach PATH [--name NAME] [--force]` | register a sandbox (or attach a detached one again) |
| `detach NAME [--force]` | mark a sandbox detached; refused while its processes run, unless `--force` |
| `forget NAME` | remove the registration |
| `tui` | the terminal dashboard |

`--home DIR` (or `$ANANKE_HOME`) replaces `~/.ananke`. Failures print `ananke_dash: <reason>` and exit 1.

## Sandboxes

A sandbox is a directory holding `moirae/` and `moirai/` trees laid out like `~/.moirae` and `~/.moirai`. Run a
gateway against it with `MOIRAE_PATH=<sandbox>/moirae` and `MOIRAI_PATH=<sandbox>/moirai`.

**Clone.** Programs, kernel libraries and gateway binaries are copied. AOT files (names ending `_aot.bin` or `.aot`, or
any file of 256 MiB or more) and `weights/*` become absolute symbolic links to the default's files; cloning a clone
links to the original, not to the clone. Sessions, conversations and `models/` are not carried over. A failed clone
removes what it made and registers nothing. A clone on external storage still reads its weights from the default's
volume.

**Registry.** `~/.ananke/<name>.toml` holds `name`, `path`, `attached`, `created` and `cloned_from`; the file is
replaced atomically. The sandbox also carries `ananke-sandbox.toml` at its root, so a sandbox moved to another machine
or path re-registers under the same name with `attach`.

**Attach, detach, forget.** Detaching only marks the registration: files stay. A sandbox that is attached but whose
directory is unreachable (an unmounted volume) shows as `missing`, and is usable again when the volume returns. Forget
removes the registration and never the files. An attach is refused when the path is already registered under another
name, or the name is attached elsewhere.

**Socket paths.** macOS limits a Unix socket path to 104 bytes, and an engine binds
`<sandbox>/moirae/session/<16 hex>/backend.sock`. Clone and attach refuse a sandbox path that would exceed the limit
(`--force` overrides it for attach).

## Memory

Metal engines keep their weights in GPU buffers, so `ps` RSS is a fraction of what they hold. The dashboard reports
the footprint macOS gives (`footprint`, which includes the graphics memory) and shows RSS beside it. Processes are
grouped into trees under their gateway and attributed to an installation by `--session-id` (found in the installation's
`session/`) or by `MOIRAE_PATH` in their environment; processes with neither belong to the default installation. The
terminal rereads processes at the chosen interval and the trees every 20 s.

## Tests

`tests/test_dashboard.py` (part of `make test`) covers the TOML codec (against `tomllib` where available), the
registry, scanning, cloning, process attribution with fake `ps` and `footprint` output, the command line and the
terminal rendering.
