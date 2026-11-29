# Ananke dashboard

A terminal and a native macOS window over one core (`tools/dashboard/`). They show the default installation
(`~/.moirae`, `~/.moirai`) and the sandboxes registered under `~/.ananke/`, and manage the sandboxes.

Phases 1 and 2 are built: the registry, attach and detach, cloning, process-tree memory, the default system prompt,
the system prompt of idle conversations, and the built-in MCP selection. Realtime tool calls and streaming AOT
installation (phase 3) are not built yet.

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
| `settings NAME [--json]` | the default system prompt, built-in MCP selection and gateway environment |
| `prompt NAME get\|set\|clear [--file F \| --text T]` | the default system prompt (`set` reads standard input when piped) |
| `mcp NAME on\|off SERVER... [--force]` | built-in MCP servers: `clock`, `timers`, `reflection` |
| `env NAME [--json]` | the variables that point a gateway at the installation, as `export` lines |
| `run NAME -- COMMAND...` | run a command (a gateway) in that environment |
| `sessions NAME [--json] [--limit N]` | the newest conversations and which can be edited |
| `session-prompt NAME ID get\|set\|clear [--file F \| --text T]` | the system prompt of one conversation |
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

## Settings and conversations (phase 2)

Settings belong to an installation, named `default` or by its sandbox, and are kept beside the registry, never in it:

```text
~/.ananke/settings/<name>.toml          [builtin_mcp] clock = true, timers = false, reflection = false
~/.ananke/settings/<name>.system.txt    the default system prompt
```

A clone starts with a copy of the default's settings; forgetting a sandbox leaves its settings. Neither gateway reads
these files. The dashboard hands them over in the environment (`env`, or `run`, which starts a command with it):

| Variable | Set when | Effect (moirai/README.md, "Settings from the ananke dashboard") |
| --- | --- | --- |
| `MOIRAE_PATH`, `MOIRAI_PATH` | always | the installation's trees |
| `MOIRAI_DEFAULT_SYSTEM_FILE` | a prompt is set | opens every new managed conversation that has no system message; read per conversation, so an edit applies at once |
| `MOIRAI_BUILTIN_MCP` | a selection was saved | exactly the listed built-in servers are on; before any selection the gateway's configuration file decides |

Turning a server on is refused while `moirai-<name>` is not installed in `<moirai>/bin` (`make install`, `--force`
overrides). `timers` needs wake-ups, which only the Python gateway has; the C gateway refuses to start with it on.

**Conversations.** `sessions` lists the newest conversations of an attached installation. One can be edited when no
gateway has it open (the dashboard must be able to take its `conversation.lock`, as a gateway does, and the shared
lock on the session store) and when it can be replayed: closed cleanly, no unfinished turn, replayable, no tool calls
and no control tokens except the reasoning markers. An edit rewrites the first message (inserts, replaces or, for
blank text, removes the system message) and clears the revision and digest of the conversation's engine links, so the
next turn replays the whole conversation into a new engine session; that costs as much as reading it again. The
dashboard never edits a conversation a gateway is using, and a gateway never sees a half-written record (the file is
replaced atomically).

In the terminal: `p` edits the default prompt in `$VISUAL` or `$EDITOR` (`vi` otherwise), `m` toggles a built-in
server, `s` opens the conversation list (`e` edits one, `q` returns), `x` shows the `run` command. In the window the
Settings and Conversations tabs do the same, with a field for the prompt and a copy button for the environment.

## Tests

`tests/test_dashboard.py` and `tests/test_dashboard_settings.py` (part of `make test`) cover the TOML codec (against
`tomllib` where available), the registry, scanning, cloning, process attribution with fake `ps` and `footprint`
output, the command line, the terminal rendering, the settings and the conversation edits (locks, refusals, links). The
moirai tests `DefaultSystemTests` and `DashboardEditTests` (in `tests/test_gateway.py`) run against both gateways to
check that they apply the prompt, accept an edited conversation and replay it.
