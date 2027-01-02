./ananke/docs/DASHBOARD.md# Ananke dashboard

A terminal and a native macOS window over one core (`tools/dashboard/`). They show the default installation
(`~/.moirae`, `~/.moirai`) and the sandboxes registered under `~/.ananke/`, and manage the sandboxes.

All three phases are built: the registry, attach and detach, cloning, process-tree memory (phase 1); the default
system prompt, the system prompt of idle conversations and the built-in MCP selection (phase 2); realtime model
activity and streaming installation of model weights (phase 3).

## Running

```bash
make build/ananke-tui                            # Python-free terminal dashboard
build/ananke-tui                                 # preferred terminal dashboard
python3 tools/ananke_dash.py tui                  # legacy Python dashboard
make build/ananke-approvals                       # experimental native approval view
build/ananke-approvals --socket /absolute/path/to/moirai.sock
swift run --package-path app/AnankeDashboard --scratch-path /tmp/ananke-swift   # native window
python3 tools/ananke_dash.py status [--json]      # what the windows show, as text or JSON
```

The installed window and native terminal dashboard do not start Python for the
supported dashboard flow. Root `make install`, `make upgrade` and `make upgrade-app`
have no Python prerequisite from a clean checkout, but they rebuild Moirae's
Metal kernels and therefore need full Xcode plus its separately downloaded
`MetalToolchain` component. If the root preflight says the Metal compiler is
missing, run `xcodebuild -downloadComponent MetalToolchain`, then verify with
`xcrun --sdk macosx metal --version`, `xcrun --sdk macosx --find metallib` and
root `make check`. Python is needed only for tests, reference tooling, and
unsupported legacy model families. The legacy
Python dashboard needs only the standard library (3.9 or later); set `ANANKE_DASH_SCRIPT`
and `ANANKE_PYTHON` only to enable its fallback. Keep SwiftPM's
build directory (`--scratch-path`) out of a synced folder such as OneDrive.

To have an application you can open from Finder (and put in `~/Applications`), run
`app/AnankeDashboard/bundle.sh [OUTPUT_DIR]`. It builds the release executable and wraps it in `AnankeDashboard.app`
(ad-hoc signed; the first time macOS may ask you to confirm with right-click, Open). The bundle remembers `ananke-admin` and `ANANKE_HOME`/`MYTH_OF_ER_HOME` when set
while it is built, so it works from anywhere. A window started by `swift run` is not an application to macOS, so assistive tools and the Dock do not see it;
the bundle is.

Terminal keys: up/down (or `k`/`j`) select, `r` auto-refresh on/off, `i` interval (1, 2, 5, 10 s), `g` refresh
now, `c` clone, `a` attach, `d` detach, `f` forget, `o` export, `l` import, `p` default prompt, `m` built-in
MCP, `s` conversations, `t` live-activity display, `n` list models, uppercase `I` install, `u` start a gateway, `h`
stop it, `w` proxy setting, uppercase `A` gateway allocator, `z` idle suspend, uppercase `Z` stop on every tool call,
`b` disk quota, `v` approvals, `x` cancel an active install, and `q`
cancel an active install and quit.

## Commands

The legacy CLI exposes every row below. `ananke-admin` exposes the native rows
and the explicitly named native commands; the native TUI and installed Swift
window use those forms for supported flows.

| Command | Effect |
| --- | --- |
| `status [--json] [--no-processes] [--files]` | installations, their models, sessions and process memory |
| `processes [--json]` | process trees of every installation with footprint and RSS |
| `clone NAME PATH` | clone the default installation into a new sandbox at `PATH` |
| `attach PATH [--name NAME] [--force]` | register a sandbox (or attach a detached one again) |
| `detach NAME [--force]` | mark a sandbox detached; refused while its processes run, unless `--force` |
| `forget NAME` | remove the registration |
| `export NAME DEST [--archive] [--no-conversations] [--no-settings]` | write the conversations and settings of `NAME` to a new folder, or with `--archive` a `.tar.gz` |
| `inspect SOURCE [--json]` | what an export holds, and which of its models this Mac lacks |
| `import SOURCE NAME PATH` | make a new sandbox like `clone` and put an export's conversations and settings in it |
| `settings NAME [--json]` | the default system prompt, built-in MCP selection and gateway environment |
| `prompt NAME get\|set\|clear [--file F \| --text T]` | the default system prompt (`set` reads standard input when piped) |
| `mcp NAME on\|off SERVER... [--force]` | built-in MCP servers: `clock`, `timers`, `reflection` |
| `env NAME [--json]` | the variables that point a gateway at the installation, as `export` lines |
| `run NAME -- COMMAND...` | run a command (a gateway) in that environment |
| `proxy NAME PORT\|off` | save the port of the OpenAI proxy that `start` starts beside the gateway (see "Starting a gateway") |
| `allocator NAME system\|proteus` | select the allocator for the next gateway and its engine workers |
| `proxies NAME [--json]` | the OpenAI proxies running against an installation |
| `start NAME [--host ADDR] [--model ID] [--config FILE] [--proxy-port N \| --no-proxy] [--json]` | start a detached gateway for the installation, with its settings (see "Starting a gateway") |
| `stop NAME [--force]` | stop the installation's gateway (SIGTERM, which lets it shut its engines down; `--force` kills its remaining process group after 30 s) |
| `log NAME [--lines N]` | the end of the log of the gateway the dashboard started |
| `gateway-models NAME [--json]` | the models a gateway on the installation could serve |
| `sessions NAME [--json] [--limit N]` | the newest conversations and which can be edited |
| `session-prompt NAME ID get\|set\|clear [--file F \| --text T]` | the system prompt of one conversation |
| `display NAME on\|off` | the realtime model-activity display option |
| `idle-suspend NAME SECONDS\|off` | stop a Qwen model that has waited this long for its client's tool results when memory is short (see "Starting a gateway") |
| `stop-on-tool-call NAME on\|off` | stop a Qwen model after every client tool-call reply and resume when results arrive |
| `disk NAME [--quota GIB\|off] [--collect [--dry-run]] [--archives] [--restore ID] [--json]` | the disk quota of an installation: show what it keeps, set the quota, bring it under the quota, list or restore archived conversations (see "Disk quota") |
| `gateways NAME [--json]` | the gateways running against an installation, with their sockets and launch-config model (`{pid, socket, model, target}`) |
| `tools NAME [--url unix:SOCKET] [--conversation ID] [--json] [--count N]` | follow a gateway's reasoning, tool calls and compaction progress as they happen |
| `approvals --socket PATH [--approve ID \| --deny ID \| --suspend ID] [--json]` | list pending tool-approval questions, or answer one |
| `models [NAME] [--json]` | the models that can be installed, and what `NAME` already holds |
| `preflight NAME MODEL [--precision P]... [--force] [--json]` | whether the disk and memory can take an install, before it starts (exit status 1 when the disk cannot, in text form) |
| `install NAME MODEL [--precision P]... [--accept-license ID] [--quantizer PATH] [--force] [--json]` | stream a model's weights into `NAME` |
| `ananke-admin install NAME MODEL [--precision P]... --accept-license ID [--quantizer PATH] [--force] --json` | native job management for Qwen3.8 (ordinary or 512K YaRN Q4), Granite 30B Extended Q4, and MiniLM: streams normalized progress and forwards cancellation |
| `ananke-admin clone NAME PATH` | native clone of the default installation |
| `ananke-admin export NAME DEST [--archive]` | native conversation/settings export |
| `ananke-admin inspect SOURCE --json` | inspect a folder or safe `.tar.gz` export |
| `ananke-admin import SOURCE NAME PATH` | native verified import into a cloned sandbox |
| `tui` | the terminal dashboard |

For the legacy Python CLI, `--home DIR` (or `$ANANKE_HOME`) replaces
`~/.ananke`. For `ananke-admin` and the native TUI, `--home DIR` is the suite
home: the registry is `$DIR/.ananke` and the default installation is
`$DIR/.moirae` plus `$DIR/.moirai`. `$MYTH_OF_ER_HOME` has the latter meaning
for both implementations, which is the isolated rehearsal layout in
QUICKSTART.md. Command failures are written to standard error and normally exit
1.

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

## Starting a gateway

The window (Settings tab, **Gateway** box), the terminal (`u`, `h`) and the command line (`start`, `stop`, `log`) start
and stop the gateway (`<moirai>/bin/moirai`, which serves a Unix socket and no HTTP) of an installation, and the OpenAI proxy beside it; the default installation or any
attached sandbox can run one. The installed Swift window uses the native `ananke-admin` binary for status/process
inventory, sandbox operations, settings, gateway/proxy start/stop, logs and gateway discovery.
While a gateway is running, both dashboards display the engine model and
precision actually loaded for its current client session. The gateway's
launch-config model is shown separately as its default. This matters for
OpenAI clients that explicitly send a `model` value: an explicit client value
is honored even when it differs from the gateway default. Process and gateway
status JSON therefore carry `model`, `precision`, and `default_model`.
Attach/detach/forget and settings mutations route to the native admin in the
Swift window. Tool events, conversation listing and approval list/answer use
the gateway's Unix socket.
For Qwen3.8 (including its 512K YaRN profile), both Granite 4.2 30B Extended Q4 profiles, Muse Glimmer 1.5, and MiniLM, the native admin starts and observes
`ananke-aot-install` when it is present and executable. The Granite entries
share installed weights; select `granite-4.2-30b-512k-kivi8-g128-q4_k_m`
for 524,288 active tokens and a 95.5 GiB runtime estimate. A model's green
precision badge means its AOT weights are present. Granite and Muse profiles also
report `runtime_available`; when weights exist without the matching engine
frontends/backend, Settings explains that the suite needs `make upgrade`.
The model appears in Settings' default-model picker only after the runtime is
present. Finishing an AOT install or pressing **Refresh** reloads this list;
if the running app itself was replaced by an upgrade, reopen it. The native TUI and
installed Swift window use this path directly. The legacy Python dashboard
falls back to Python for unsupported model families. The Muse text, vision,
vocabulary and controls artifacts are all converted by the C streaming
installer; Python and NumPy are no longer part of its install path.
The native TUI supports these native installs from its model
prompt. Clone/export/import use the same native admin path. Other models and
legacy archive/file-edit operations remain Python-backed.

Approval listing and decisions use the shared C dashboard core through
`ananke-admin approvals --socket PATH --json` when the native admin is
available; both the window and the current Python TUI use it. Add
`--approve ID`, `--deny ID`, or `--suspend ID` to answer. If the native admin
is unavailable, the existing frontend socket implementation remains in use.
An explicitly configured `ANANKE_ADMIN` must be executable. Rebuild and
reinstall the admin when upgrading; older binaries do not support this command.
The C API is declared in `ananke/include/ananke_dashboard.h` and built as
`build/libananke-dashboard.a`. `ananke-tui` uses the native
admin and approval view without Python for status/inventory of the default
installation and registered sandboxes, and for their gateway/proxy start/stop,
quota collection, conversation listing, prompt editing and approvals. It finds these binaries beside
itself when invoked by path, or on `PATH` when invoked by name. `ANANKE_ADMIN`
overrides the admin and selects the approval view beside that binary (or on
`PATH` for a bare name). Its `--home` selects an absolute suite home (not the registry
directory). It lists sandboxes and their inventory, including attached, detached
and missing states. The native TUI shows the Qwen3.8, Granite 4.2 30B
Extended Q4, and MiniLM catalog and runs
native preflight checks before an install. Its process count covers gateways
and proxies, not engine processes. Starting runs the native
quota collector first, removes eligible caches, creates verified session
archives when needed, and passes the remaining cache allowance to the engines.
The legacy terminal dashboard remains Python-backed for unsupported model
families and reference tooling. The conversation view uses `s`, lists editability from the
record and its lock, and edits a replayable idle session with `e`. Prompt
editing uses `VISUAL`, then `EDITOR`, then `vi`;
arguments are parsed without shell expansion. `a`, `d`, and `f` attach, detach,
and forget sandboxes; `m`, `t`, `A`, `z`, `b`, and `w` edit MCP, tool display,
gateway allocator, idle suspend, quota, and proxy settings. `ananke-approvals` is also
available as a standalone view.
The default installation's system prompt is also read and written by the
shared C core; the window and existing TUI use native writes when the admin
is available. Sandbox prompt edits and prompts containing NUL still use the
Python backend only in the legacy dashboard. Native install jobs and archive
operations are available through `ananke-admin`. The native registry reader
scans registrations by declared name, including differently named TOML files,
and is used by `ananke-admin status/processes` and `ananke-tui`.

Starting:

1. makes a configuration with `moirai --discover --prefix <moirae>` for the models the installation holds, with the
   chosen model as its default, in `<ANANKE_HOME>/gateway/NAME.json` (replaced at every start; `--config FILE` uses
   your own instead);
2. refuses when a gateway already runs against the installation, or when `moirai --check-config` rejects the configuration;
3. starts `moirai --config FILE --socket SOCKET` detached (its own session, no terminal), where SOCKET is
   `<MOIRAI_PATH>/run/moirai.sock` (where `moirai-chat` and the dashboard find it) or the `socket` your own configuration
   names; a path over the 103 bytes a Unix socket holds is refused with a message that says so. The environment is the
   installation's: its `MOIRAE_PATH` and `MOIRAI_PATH`, the settings chosen in the dashboard (default system prompt,
   built-in MCP servers) and `ANANKE_CHAT_TEMPLATES`, which points at this checkout's `chat_templates.json` (a gateway
   otherwise looks for it relative to the directory it runs in; a value you set yourself is kept). When the saved
   allocator is `proteus`, `DYLD_INSERT_LIBRARIES` points at
   `<MOIRAI_PATH>/lib/libproteus-cr3.dylib`; the engine worker processes inherit it from the gateway;
4. waits up to 20 s until the socket answers the native `hello` and `ready`, and reports the socket, the process ID and the
   log, `<ANANKE_HOME>/logs/NAME.gateway.log` (private, appended to, and cut back to its last 512 KiB when it passes 4 MiB);
5. with an OpenAI proxy (the default), starts `moirai-proxy --socket <the gateway's socket> --host H --port P --reasoning field` the same way
   (detached, the installation environment, its log `NAME.proxy.log`) and waits up to 10 s for its `/health`.
   The dashboard removes only the selected Proteus preload from the proxy environment, so the proxy stays on system malloc.

**The proxy beside the gateway.** The proxy (moirai/README.md, "OpenAI proxy") is what Chatbox and other OpenAI clients
should talk to: it keeps each chat in a conversation of the gateway, so a long chat is compacted and not refused and
going back to a chat is quick. The proxy is on by default, on port 8888; the port is saved per installation (`[proxy] port` in its settings; `0` is the
saved choice of none): the window's **Start the OpenAI proxy beside the gateway** switch and port, `w` in the terminal, `proxy NAME PORT|off` on the
command line. Dashboard starts use `--reasoning field`, so Qwen's reasoning boundary is carried in `reasoning_content`
instead of exposing a literal `</think>` in the visible answer. `start` uses the saved port; `--proxy-port N` overrides
it for one start and `--no-proxy` leaves it out. A
proxy that was **asked for** on the command line is refused with the gateway when its port is in use or when the proxy is not installed; one that is only
**saved** (or the default) is reported (`proxy_error`, a warning on the command line, a note in the terminal) and the gateway starts
without it. The proxy is found by its command line like the gateway (`proxies NAME`; the process tree shows it as
`proxy`), and `stop`, the window's Stop and `h` stop it first and then the gateway. The window uses a force fallback, so a
gateway that cannot finish model shutdown within 30 seconds has its detached process group killed rather than leaving an
engine or output frontend orphaned. The process tree identifies the C runtimes' spawned connection/state processes as
`worker` nodes. The command-line `stop` reports remaining PIDs unless `--force` is supplied.

**Gateway allocator.** The Swift Settings tab's **Use Proteus for the gateway
process tree** switch, uppercase `A` in the terminal, and
`allocator NAME system|proteus` select the allocator persisted in
`[gateway] allocator`. The choice applies to the next dashboard start, not a
gateway that is already running. System malloc is the default. Selecting
Proteus requires `<MOIRAI_PATH>/lib/libproteus-cr3.dylib`; the root umbrella
`make install` builds and installs that library. The preload reaches the
Moirai gateway and the engine processes it starts, but not the separately
started OpenAI proxy.

**Stopping an idle model.** A coding client (`moirai-chat --workspace`) that runs its tools can leave the model waiting a
long time with its memory held. The setting `[memory] idle_suspend_seconds` (window: Settings tab, Gateway box; terminal:
`z` cycles off, 60, 120, 300 and 600 s; command line: `idle-suspend NAME SECONDS|off`; **default off**) is written into the
configuration the dashboard makes at a start, as `pressure_suspend.client_tool_idle_seconds` of every Qwen model (see
moirai/README.md): after that many seconds without the client's results, and only while macOS memory is under pressure,
the gateway stops the model's engine, and the client's next message starts it again, from the checkpoint that the engine
keeps of its state and its KV cache (a few seconds, whatever the length of the conversation; an engine without a
checkpoint, as with a picture in the conversation, reads the whole history again). Other models are left alone, and it
does not apply to a configuration you pass with `--config`.

**Stopping after every tool call.** The independent `[memory] stop_on_tool_call` option
(window: **Stop a model upon every tool call**; terminal: `Z` toggles it; command line:
`stop-on-tool-call NAME on|off`; **default off**) is written as
`pressure_suspend.client_tool_stop_on_call` for every Qwen model. The gateway first
delivers the complete tool-call reply, then cleanly stops the engine regardless of memory
pressure. The next client message resumes the same engine session from its checkpoint and
submits the tool results. This is useful for slow or interactive tools that need model
memory freed between every batch of calls. A reply may contain several calls; they are one
batch and cause one stop. The option does not apply to gateway-owned MCP calls and does not
change a running gateway until it is restarted.

**Stopping upon every turn.** The independent `[memory] stop_on_every_turn` option
(window: **Stop a model upon every turn**; terminal: `Y` toggles it; command line:
`stop-on-every-turn NAME on|off`; **default off**) is written as
`pressure_suspend.client_tool_stop_on_every_turn` for every Qwen model. The gateway
delivers the complete reply, then cleanly stops the engine after every completed
managed turn, whether or not it called a tool, regardless of memory pressure. The
next message resumes the same engine session from its checkpoint. It does not
apply to gateway-owned MCP calls and does not change a running gateway until it is
restarted.

**Disk quota.** An installation keeps conversations (`moirai/session`), engine sessions with their KV caches and checkpoints
(`moirae/session`, a 256K Qwen conversation holds up to 16 GiB of KV cache) and the archives below. The setting
`[disk] quota_gib` (window: Gateway box, with **Collect now**; terminal: `b` asks for GiB, `off`, or nothing to show the
usage; command line: `disk NAME --quota GIB|off`; **default none**) is one limit on all of it, in bytes on disk. Over it,
`disk NAME --collect` (and every gateway start from the dashboard) goes in this order, least recently used first, and
stops as soon as the installation is under:

1. the KV caches and checkpoints (`attention.kv`, `mamba.state`) are removed; the session stays and its next request reads
   the history again, as without a checkpoint;
2. a whole conversation, with the engine sessions it links, is archived to one file, `<ANANKE_HOME>/archive/NAME/ID.tar.gz`
   (a manifest with the SHA-256 of every file, no caches): the file is written beside, read back against the originals,
   and only then are the directories removed. `disk NAME --restore ID` unpacks it again (it refuses to replace a
   directory that exists, and removes the archive once the files are back).

Nothing is ever deleted: archives count toward the quota, and what stays over is reported. Left alone are a conversation
a gateway has open (its `conversation.lock` is held) and an engine session with a running backend (`backend.lock`). A
conversation that was not closed cleanly or has an unfinished turn loses its caches but is not archived, nor is one used
in the last 10 minutes. A group is a conversation and its linked engine sessions; an engine session no conversation links
to is one by itself and only loses its caches. The gateway the dashboard starts gets `MOIRAE_KV_CACHE_LIMIT_BYTES` set to what the quota leaves after everything
that is not a cache, so its engines keep their checkpoints within it as they are written (`--dry-run` shows what a
collection would do).

The gateway keeps running when the dashboard closes. The window and the terminal find it from its process (so one
started by hand shows up too) and **Stop** works on it either way. Stopping interrupts a conversation in progress; the
engine loads on the first request, not at start, so a started gateway uses almost no memory until used. There is one
gateway per installation; start another installation's proxy on another port (its gateway has its own socket).

## Export and import

Attach and detach move a registration; export and import move what a person made. `export NAME DEST` writes the
conversations and settings of an installation (the default or a sandbox) to a bundle, which `import` takes up in a
new sandbox on this Mac or another. The window has Export and Import buttons in the toolbar and the terminal dashboard
has `o` and `l`; the Import sheet shows what the export holds, and which of its models this Mac lacks, before it
imports.

A bundle is a folder, or the same files in a `.tar.gz` (`--archive`):

```
export.json                              what is in it, and the SHA-256 and size of every other file
conversations/<ID>/conversation.json     each conversation, as the gateways keep it
settings/settings.toml, settings/system.txt   all dashboard settings and the default system prompt
```

Weights, programs, timers, wake-ups, reflection state, engine sessions and the history index are not in it: they
belong to the machine and are made again from a model's repository. The manifest lists the models the conversations
used, and `inspect` (and the import) say which of them this Mac does not have.

- **Which conversations.** Only those no gateway has open, closed cleanly, with no turn pending and in the current
  record format. The others are listed in the manifest and the summary with the reason they were skipped.
- **Import.** Always into a new, registered sandbox, made like a clone (programs copied, weights linked to this Mac's).
  Everything that can be refused is checked first (version, checksums, every conversation against the gateways' own
  validation, the settings), so a refused import leaves nothing behind; a failure part-way removes the new sandbox.
  An archive is unpacked into a private temporary folder and only plain files are accepted: no links, devices, absolute
  paths or `..`.
- **Continuing a conversation.** An imported conversation keeps its model labels, but its links to engine sessions are
  cleared of their revision and digest and point into the new sandbox, so the gateway replays the whole conversation
  into a new engine session on its next turn (as after a prompt edit) and a model that is installed here continues
  it. One whose model is missing can be read but not continued until the model is installed.
- **Settings.** A built-in MCP server that was on in the export but whose program is not installed here is turned off,
  and the import says so. An export without settings leaves the new sandbox with the default's, as a clone has.
- **Privacy.** Bundles hold every message, so their folders and files are private (`0700`, `0600`); keep archives
  where you would keep the conversations.

## Memory

Sizes are binary and written so: 1 KiB is 1,024 bytes and 1 GiB is 1,073,741,824 (a GiB is about 7% more than a decimal GB). The window, the terminal and the command line all use KiB, MiB, GiB and TiB.

Metal engines keep their weights in GPU buffers, so `ps` RSS is a fraction of what they hold. The dashboard reports
the footprint macOS gives (`footprint`, which includes the graphics memory) and shows RSS beside it. Processes are
grouped into trees under their gateway and attributed to an installation by `--session-id` (found in the installation's
`session/`) or by `MOIRAE_PATH` in their environment; processes with neither belong to the default installation. The
terminal rereads processes at the chosen interval and the trees every 20 s.

## Settings and conversations (phase 2)

Settings belong to an installation, named `default` or by its sandbox, and are kept beside the registry, never in it:

```text
~/.ananke/settings/<name>.toml          [builtin_mcp] clock = true, timers = false, reflection = false
                                        [display] tool_calls = true
                                        [memory] idle_suspend_seconds = 120
                                        [disk] quota_gib = 200
                                        [proxy] port = 8888 (0 turns the proxy off)
                                        [gateway] allocator = "system" (or "proteus")
~/.ananke/settings/<name>.system.txt    the default system prompt
```

A root `make install` one-time-seeds `default.system.txt` from the checkout's
`AGENTS.md`. It records initialization privately so a later edit or intentional
clear is preserved by subsequent installs. Root `make upgrade` never changes
prompt state.

A clone starts with a copy of the default's settings; forgetting a sandbox leaves its settings. Neither gateway reads
these files. The dashboard hands them over in the environment (`env`, or `run`, which starts a command with it):

| Variable | Set when | Effect (moirai/README.md, "Settings from the ananke dashboard") |
| --- | --- | --- |
| `MOIRAE_PATH`, `MOIRAI_PATH` | always | the installation's trees |
| `MOIRAI_DEFAULT_SYSTEM_FILE` | a prompt is set | opens every new managed conversation that has no system message; read per conversation, so an edit applies at once |
| `MOIRAI_BUILTIN_MCP` | a selection was saved | exactly the listed built-in servers are on; before any selection the gateway's configuration file decides |
| `DYLD_INSERT_LIBRARIES` (macOS) / `LD_PRELOAD` (other POSIX) | gateway allocator is `proteus` | preloads `<MOIRAI_PATH>/lib/libproteus-cr3` for the gateway process tree |

Whatever else is in the dashboard's own environment goes to the gateway unchanged, and from the gateway to the engine
backends it starts. An engine's own switches arrive that way: `MOIRAE_QWEN_MAX_GEN_TOKENS`, the ceiling on a reply's
length (8,192 generated tokens by default, reasoning included), set in the environment the dashboard is started with,
holds for the backends of a gateway started after that. `moirai-chat`'s environment is not read for it.

Turning a server on is refused while `moirai-<name>` is not installed in `<moirai>/bin` (`make install`, `--force`
overrides). `timers` brings the gateway's wake-up scheduler with it (`wakeups`), in either gateway.

**Conversations.** `sessions` lists the newest conversations of an attached installation. One can be edited when no
gateway has it open (the dashboard must be able to take its `conversation.lock`, as a gateway does, and the shared
lock on the session store) and when it can be replayed: closed cleanly, no unfinished turn, replayable, no tool calls
and no control tokens except the reasoning markers. An edit rewrites the first message (inserts, replaces or, for
blank text, removes the system message) and clears the revision and digest of the conversation's engine links, so the
next turn replays the whole conversation into a new engine session; that costs as much as reading it again. The
dashboard never edits a conversation a gateway is using, and a gateway never sees a half-written record (the file is
replaced atomically).

In the terminal: `p` edits the default prompt in `$VISUAL` or `$EDITOR` (`vi` otherwise), `m` toggles a built-in
server, uppercase `A` selects the gateway allocator, `s` opens the conversation list (`e` edits one, `q` returns), `x`
shows the `run` command. In the window the
Settings and Conversations tabs do the same, with a field for the prompt and a copy button for the environment.

## Realtime model activity (phase 3)

Both gateways publish bounded `reasoning` chunks while a model thinks, plus a `tool_call` for client-owned requests,
a `tool_call`/`tool_result` pair for every MCP tool call and history search, and `compaction_progress` while a
managed native conversation is summarized (moirai/README.md, "Conversation compaction"). The first reasoning text is
published immediately; later text is flushed within 100 ms or at 2,000 bytes.
The display is an option, kept per installation in `~/.ananke/settings/<name>.toml` (`[display] tool_calls = true`,
which `display NAME on` sets and neither gateway reads). While it is on and a gateway runs against the installation,
the dashboard holds one persistent connection to that gateway's native `events.subscribe` stream and lists reasoning,
calls and compaction without polling a conversation file (the questions of "approvals" travel the same way). After
each completed managed turn the gateway also publishes `context_usage` from the engine's actual history offsets; the
Activity tab shows a percentage meter and used/limit token counts: the
terminal under the processes (`t` switches it), the window in its Activity tab. Repeated compaction updates replace the
current phase's row; `failed` is red. It reports compactions from native managed clients and from OpenAI proxy
turns alike. Reasoning is shown as speculative intermediate output,
not as the final answer. With the display off nothing connects. `tools NAME` does the same on a command line and
`gateways NAME` shows how the
gateway is found: its explicit `--socket PATH`, or `<MOIRAI_PATH>/run/moirai.sock` when the option is omitted, else the
`socket` of its configuration, else the default. `--url` of `tools` and `approvals` takes `unix:SOCKET`.

A line is the clock time, the call's number and the tool; a client-owned call is labeled `client`. The call shows its
arguments, and a gateway-run result shows its outcome (`ok` or `FAIL`), the seconds it took and the result's text, each
cut to 2,000 bytes:

```text
13:40:02 > #3 local/echo {"text":"hello"}
13:40:02 ok   #3 local/echo 0.12s {"content":[{"type":"text","text":"echo: hello"}],"isError":false}
```

The terminal view also lists the compactions that go on, from the gateway's `compaction_progress` events, above the calls
(`compacting 4C70BAA1: summarizing, part 2 of 3 (120 pieces), 41 s`); a line goes when the compaction is done or
fails. The window does not show them yet.

Only activity received while the display is connected is shown. The full model output record stays in the conversation,
but ephemeral reasoning does not. Reaching the socket needs the gateway's own user, so there is no token.

## Approvals

A client that runs the model's tools (`moirai-chat --workspace`) can ask the gateway whether an edit or a command may
run (`--approvals gateway` or `both`; moirai/README.md, "Approvals from the dashboard"). The dashboard shows what is
waiting, with the command or the diff, and answers:

- the window: the **Activity** tab has a "Waiting for your answer" box above the feed, with **Approve**, **Approve and stop
  the model meanwhile** (for a command) and **Deny**. It is fed by the same connection as the tool-call display, so
  switch **Show live model activity** on;
- the terminal: `v` opens the questions of the selected installation's gateway; `y` approves, `n` denies and `s` approves
  and stops the model meanwhile;
- the command line: `approvals NAME` lists them (with the detail), and `--approve ID`, `--deny ID` or `--suspend ID`
  answers one. `--url` is as for `tools`.

The first answer wins, whether it comes from here or from the client's own terminal; a question nobody answers waits
(the client decides how long). Approvals travel through the gateway's socket, so whoever can reach it (its own user) can
answer; a client takes them only when it was started to.

## Installing models (phase 3)

`models NAME` lists what the model installers can install and what the installation already holds; the terminal
(`n`) and the window (Models tab) show the same list. `install NAME MODEL` downloads model weights from Hugging Face
into the installation's `moirae/` tree. Qwen and the sharded models are converted from range reads; MiniLM is
downloaded in full before conversion:

| Model | Precisions | Written to |
| --- | --- | --- |
| `qwen3.8-27b`, `qwen3.5-27b` | `fp16`, `q4_k_m` | `bin/<model>/fp16/`, `bin/<model>/q4_k_m/`, the vision tower and the vocabulary beside them: what the engines read |
| `qwen3.8-27b-512k-q4_k_m` | `q4_k_m` | the standard `bin/qwen3.8-27b/q4_k_m/` weights, vision tower and vocabulary; only the engine/session binaries are a separate 512K profile |
| `muse-glimmer-1.5-30b` | `q4_k` | the streamed text weights, `muse_vocab_aot.bin`, `muse_glimmer_vision_aot.bin`, `models/muse-glimmer-1.5-30b/muse_tokens.c` and `tokenizer.json`; `muse_all` supplies the multimodal backend and input/output/session programs |
| `muse-glimmer-1.5-30b-kivi8-g128-q4_k` | `q4_k` | the same Muse assets and manifest; `muse_kivi8_g128_q4_k` supplies a separate experimental runtime with packed global K/V and FP16 sliding windows |
| `muse-glimmer-1.5-30b-w4a8-q4_k` | `q4_k` | the same Muse assets and manifest; `muse_w4a8_q4_k` supplies a separate runtime that multiplies INT8 activation codes by the INT4 weights, as Meta's engine does: faster prompts, further from the reference than the other two (Moirae's `PERFORMANCE.md`) |
| `granite-4.2-30b` | `fp16`, `q8_0`, `q4_k_m` | `bin/granite-4.2/30b/<precision>/qwen_weights_aot.bin`, plus the shared vocabulary; used by ordinary and 512K profiles |
| the sharded models (Codestral, Granite-H, DeepSeek, Kanana, RWKV-7) | `fp16`, `q8_0` | `weights/<model>-<precision>.aot` and `models/<model>/` |
| MiniLM, TinyRoBERTa | (fixed) | `weights/<model>.aot` and `models/<model>/` |

Muse's 202,048-entry vocabulary is a text encoder/detokenizer asset, not an
execution engine. Its o200k/`inkling2` split is compiled from the 13 MiB GGUF
metadata header; the 2,048 special IDs are emitted as a C control/decode table.
The native installer has fixed Unicode 13 tables; only the development
tokenizer oracle needs a matching Python Unicode database. The frontend
handles Spark reasoning, user, commentary and ATEM tool recipients. The Q4_K
backend accepts text, images and video. Managed Muse conversations compact at 50% of the 1M context. Granite
30B KIVI-8 does so at 50% of its 512K context, and `/compact` can force
either checkpoint earlier. The
Models list and disk preflight
check the manifest's `vision_sha256` and `tokenizer_sha256`; the [corrected
Q4_1 projector](../README.md) has the same size as its predecessor. Install
again without forcing a full conversion to replace only stale assets.

**Companion models.** A Qwen model offers `all-MiniLM-L6-v2`, the embedder of history search, until it is installed
(`models --json` lists it under `companions`). The window's install sheet has an "Also install" switch and the terminal asks
after the license; the companion is installed when the model has been, with its own license (Apache-2.0), and is dropped if
the first install fails or is cancelled. With the embedder installed and its program built (`make minilm`, which the root
`make` does), `moirai --discover` gives every Qwen model `history_memory`, so managed conversations can search their own
history (moirai/README.md, "History search for Qwen3.8").

**License first.** Nothing starts until the model's license has been accepted. The terminal shows the license and its
link and asks; the window shows them with a link and a switch that must be on; `install` refuses without
`--accept-license ID`, which must be the model's own license ID. The installer records the acceptance in the model's
`aot-manifest.json` on successful publication. Native installs take a per-model
lock and publish the manifest last. MiniLM verifies the manifest, output hash
and runtime metadata before reporting an existing install as complete.
Qwen verifies required metadata hashes and AOT structure, recorded sizes and
SHA-256 hashes. A mismatch stops the install; move the affected file aside
before retrying. Older manifests without AOT hashes are upgraded using the
existing structurally valid files as a baseline, which cannot verify their
original contents. These hashes do not authenticate the manifest itself.

**Qwen3.5-architecture models.** The checkpoint (about 52 GiB for a 27B model) is read with range requests, never stored,
so a pinned revision of the repository is converted straight to the FP16 AOT file (50.1 GiB), with the vision tower
(0.9 GiB) and the vocabulary. Q4_K_M (15.1 GiB) is packed directly from BF16 source chunks; it never needs a temporary
FP16 AOT. The native installer contains the K-quant encoder. The Python fallback streams rounded FP16 chunks through
`moirae_quantize --stream`, found as `--quantizer`, `$MOIRAE_QUANTIZE`, `<prefix>/bin/moirae_quantize` or the sibling
`moirae/build/`. Asking for Q4_K_M alone leaves no FP16 file behind (an FP16 file that was there stays).
A valid installed file is kept unless `--force`; invalid or incomplete files
are rebuilt. The install needs free disk space for what it writes, about 53 GiB
for FP16 alone, 18 GiB for Q4_K_M alone, and 68 GiB when both precisions are requested; see "Before it starts" below. Streaming
was checked against the real repositories: the headers and tensors read over the network equal the local files', and
the vision tower matches the local converter. The native vocabulary matches
the Python 3.9 converter's Unicode 13 tables, but not Python 3.12's Unicode 15
tables. A 52 GiB stream took 36
minutes at the 25 MB/s (decimal, as networks count) measured on this machine (parallel range requests did not help); the time is the connection's.

**Progress and cancelling.** The native installer and `aot_install.py --progress-json` emit JSON events that the
dashboard uses for phase and progress display. `ananke-admin install` turns
these events into the UI state stream and forwards SIGINT/SIGTERM to the
installer process group, preserving cleanup. Qwen conversion reports tensor progress for FP16 and Q4_K_M.
Native MiniLM conversion reports completed tensors and emits one completion event.
Cancelling (`x` in the native terminal, Cancel in the window, Ctrl-C in `install`) requests the installer to stop.
An interrupted native MiniLM conversion removes its partial output. `q` in the native terminal also cancels a running
install and waits for cleanup before exiting.

**Before it starts.** `preflight NAME MODEL` (and the install sheet of the window, and uppercase `I` in the terminal) checks
the machine before anything is downloaded, and `install` runs the same check and stops on a problem:

- *Disk:* the free space under the installation's `moirae/` against what the install writes (and what it still needs
  for a file that is already installed: nothing). For Qwen3.5-architecture models and Muse 1.5 this is known in
  advance; Muse needs about 16.7 GiB for its 14.6 GiB weight AOT, 26.4 MiB tokenizer/detokenizer AOT and margin,
  and a forced rebuild temporarily holds old and new assets. The other sharded models are sized by the Hub when they start (their checkpoint, or 60% of
  it for `q8_0`, plus 2 GiB), and the installer stops there if the disk cannot take it, before it streams a byte; the
  window says the size is not known yet.
  A disk shortage is a problem: the window disables Install and the terminal and `install` refuse.
- *Memory:* the physical memory against what running each chosen precision needs, by the engine's own rule
  (`moirae/include/moirae_memory.h`: mapped weights plus reserved buffers must not exceed it). For Qwen3.8 and Qwen3.5 that is
  the file plus 5 GiB reserved at a 64K context (about 55 GiB for FP16 and 20 GiB for Q4_K_M; an engine built with a
  larger limit, as one is on a Mac with plenty of memory, reserves 4 GiB more for each doubling, and the check does not
  know the limit of the build). This is a warning, not a stop: the files can be made on one Mac and run on another. It is not
  estimated for the other models.

## Tests

`tests/test_dashboard.py`, `tests/test_dashboard_settings.py`, `tests/test_dashboard_tools.py`,
`tests/test_dashboard_transfer.py`, `tests/test_dashboard_gateway.py`,
`tests/test_dashboard_install.py`, `tests/test_dashboard_disk.py` and `tests/test_dashboard_suite.py` cover the TOML codec (against
`tomllib` where available), the registry, scanning, cloning, process attribution with fake `ps` and `footprint`
output, the command line, the terminal rendering, the settings and the conversation edits (locks, refusals, links),
the event-stream client (against a local server, with reconnecting, refusals and a prompt stop) and install jobs
(against a stub installer: progress, failure and a cancel that lets the installer clean up). The installer's own test
builds a tiny Qwen3.5-architecture checkpoint, serves it through a fake Hub and checks that what is streamed is
byte for byte what the converters write from the files. The moirai tests `DefaultSystemTests` and `DashboardEditTests`
(in `tests/test_gateway.py`) and `tests/test_tool_events.py` run against both gateways to check that they apply the
prompt, accept an edited conversation or an imported one and replay it, and publish the same tool-call events, which the dashboard's
`tools` command reads.

The native pseudo-terminal coverage in `tests/test_dashboard_tui.c` checks
startup, refresh, install progress and cancellation, unsupported-operation
messages, prompt edits, and editor failure through `ananke-tui`;
`tests/test_admin.c` covers the shared native
operations. `tests/test_dashboard_settings.py` compares native conversation
listing and prompt edits with the Python oracle, including locks, replay
blockers, Unicode, image markers, and NUL refusal. The Ananke `make test`
target runs `test-admin` and `test-tui`, all eight
dashboard modules above, and `tests/test_aot_install_qwen35.py`. The quota
suite also invokes `ananke-admin disk default --collect --json` and restores the
native archive with the Python oracle.

For scripts, the native quota command is
`ananke-admin disk NAME --collect --json`. It uses the saved installation quota
and has the same cache-first, archive-second policy as Python `disk --collect`.
