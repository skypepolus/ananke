"""The dashboard's operations, shared by the terminal and the native front ends.

Everything a front end shows or does goes through here, and the command line (`cli.py`) puts the same data out as
JSON for the SwiftUI application, so the two front ends never disagree.
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from . import clone as cloning
from . import disk, gateway, install, procs, registry, scan, sessions, settings, suite, tools, transfer


def default_install(home=None):
    """The default installation: ~/.moirae and ~/.moirai, or .moirae and .moirai under $MYTH_OF_ER_HOME when that is
    set (suite.py), whatever MOIRAE_PATH or MOIRAI_PATH say."""
    try:
        base = Path(home) if home else (suite.home() or Path.home())
    except suite.SuiteHomeError as error:
        raise registry.RegistryError(str(error)) from None
    return {"moirae": base / ".moirae", "moirai": base / ".moirai"}


def installations(home=None):
    """name -> {"moirae": Path, "moirai": Path} for the default and every registered sandbox."""
    result = {"default": default_install(home)}
    for sandbox in registry.sandboxes():
        result[sandbox.name] = {"moirae": sandbox.moirae, "moirai": sandbox.moirai}
    return result


def _state(sandbox):
    if not sandbox.attached:
        return "detached"
    return "attached" if sandbox.present else "missing"


def snapshot(home=None, with_processes=True, measure=True, files=False):
    """Every installation, what it holds and (optionally) the memory of its processes.

    `files=False` leaves each model's file list out, which is most of the data and not needed to refresh a view.
    """
    trees = installations(home)
    entries = []
    for name, paths in trees.items():
        sandbox = None if name == "default" else registry.get(name)
        state = "default" if sandbox is None else _state(sandbox)
        entry = {"name": name, "state": state, "path": str(paths["moirae"]) if sandbox is None else str(sandbox.path),
                 "cloned_from": "" if sandbox is None else sandbox.cloned_from,
                 "created": "" if sandbox is None else sandbox.created, "settings": settings.summary(name)}
        if state in ("default", "attached"):
            entry.update(scan.installation(paths["moirae"], paths["moirai"]))
            if not files:
                for model in entry["moirae"]["models"]:
                    model.pop("files", None)
        entries.append(entry)
    result = {"time": time.time(), "installations": entries}
    if with_processes:
        live = {e["name"]: trees[e["name"]] for e in entries if e["state"] in ("default", "attached")}
        result["processes"] = procs.snapshot(live, measure=measure)
    return result


def processes_busy(name, home=None):
    """The processes of installation `name`, flattened (empty when none runs)."""
    trees = installations(home)
    if name not in trees:
        raise registry.RegistryError("no sandbox named %s is registered" % name)
    roots = procs.snapshot({name: trees[name]}, measure=False)[name]["roots"]
    flat, stack = [], list(roots)
    while stack:
        node = stack.pop()
        flat.append(node)
        stack += node["children"]
    return flat


def clone_default(name, destination, progress=None, home=None):
    paths = default_install(home)
    summary = cloning.clone(paths["moirae"], paths["moirai"], destination, name, progress=progress)
    settings.copy(settings.DEFAULT, name)    # a clone starts with the default's system prompt and MCP selection
    return summary


def export_installation(name, destination, contents=transfer.CONTENTS, archive=False, progress=None, home=None):
    """Exports `name`'s conversations and settings to a folder (or, with `archive`, a .tar.gz); see transfer.py."""
    paths = _paths(name, home)
    return transfer.export_installation(name, paths["moirai"], paths["moirae"], destination, contents, archive,
                                        progress)


def inspect_export(source, home=None):
    """What an export holds, and which of its models the default installation lacks."""
    return transfer.inspect_bundle(source, default_install(home)["moirae"])


def import_export(source, name, destination, progress=None, home=None):
    """Imports an export into a new sandbox, cloned from the default installation like `clone_default`."""
    paths = default_install(home)
    return transfer.import_bundle(source, name, destination, paths["moirae"], paths["moirai"], progress)


def attach_sandbox(path, name=None, force=False):
    return registry.attach(path, name, force=force)


def detach_sandbox(name, force=False, home=None):
    """Detaches a sandbox; refused while any of its processes runs, unless `force`."""
    busy = processes_busy(name, home)
    if busy and not force:
        raise registry.RegistryError("%d process(es) of %s are running (first: pid %d %s); stop them first"
                                     % (len(busy), name, busy[0]["pid"], busy[0]["name"]))
    return registry.detach(name)


def forget_sandbox(name):
    return registry.forget(name)


# ---- settings, gateway environment, conversations -------------------------------------------------------------

def _paths(name, home=None):
    trees = installations(home)
    if name not in trees:
        raise registry.RegistryError("no sandbox named %s is registered" % name)
    return trees[name]


def settings_view(name, home=None):
    """What the dashboard shows and edits for one installation."""
    paths = _paths(name, home)
    state = settings.load(name)
    present = settings.installed(paths["moirai"])
    proteus = settings.proteus_library(paths["moirai"])
    return {"name": name, "prompt": settings.get_prompt(name), "prompt_file": str(settings.prompt_path(name)),
            "max_prompt_bytes": settings.MAX_PROMPT_BYTES, "managed": state["managed"],
            "builtin_mcp": {server: {"on": state["builtin_mcp"][server], "installed": present[server]}
                            for server in settings.BUILTIN},
            "tool_calls": state["display"]["tool_calls"],
            "idle_suspend_seconds": state["memory"]["idle_suspend_seconds"],
            "stop_on_tool_call": state["memory"]["stop_on_tool_call"],
            "stop_on_every_turn": state["memory"]["stop_on_every_turn"],
            "disk_quota_gib": state["disk"]["quota_gib"], "proxy_port": state["proxy"]["port"],
            "allocator": state["gateway"]["allocator"], "proteus_available": proteus is not None,
            "proteus_library": str(proteus) if proteus else str(settings.proteus_path(paths["moirai"])),
            "environment": settings.environment(name, paths["moirae"], paths["moirai"])}


def set_proxy_port(name, port, home=None):
    """Sets the port of the OpenAI proxy started beside a gateway (0: none); it applies to the next gateway started."""
    _paths(name, home)
    return settings.set_proxy_port(name, port)


def set_allocator(name, allocator, home=None):
    """Selects the allocator used by the next gateway process tree."""
    paths = _paths(name, home)
    return settings.set_allocator(name, allocator, paths["moirai"])


def proxies(name, home=None):
    """The OpenAI proxies running against installation `name`."""
    return tools.proxies(name, _paths(name, home))


def set_idle_suspend(name, seconds, home=None):
    """Sets the idle time after which a Qwen conversation waiting for its client's tool results has its model stopped
    when memory is short (0: off). It applies to the gateway configuration the dashboard writes next."""
    _paths(name, home)
    return settings.set_idle_suspend(name, seconds)


def set_stop_on_tool_call(name, enabled, home=None):
    """Stops the Qwen model after every client tool-call reply for this installation's next gateway."""
    _paths(name, home)
    return settings.set_stop_on_tool_call(name, enabled)


def set_stop_on_every_turn(name, enabled, home=None):
    """Stops the Qwen model after every completed turn for this installation's next gateway."""
    _paths(name, home)
    return settings.set_stop_on_every_turn(name, enabled)


def set_disk_quota(name, gib, home=None):
    """Sets the quota, in GiB (0: none), on what installation `name` keeps on disk; see disk.py."""
    _paths(name, home)
    return settings.set_quota(name, gib)


def disk_view(name, home=None):
    """What the installation keeps on disk against its quota: bytes on disk, in all and of KV caches, archives, the number
    of conversations and archives, and how far over the quota it is (0 when it is under or has none)."""
    paths = _paths(name, home)
    report = disk.scan(name, paths["moirai"], paths["moirae"])
    quota = settings.quota_bytes(name)
    return {"name": name, "quota_bytes": quota, "total": report["total"], "caches": report["cache"],
            "archives": report["archives"], "conversations": sum(g["kind"] == "conversation" for g in report["groups"]),
            "engine_sessions": len(report["engine_paths"]), "archived": len(disk.archives(name)),
            "over": max(report["total"] - quota, 0) if quota else 0}


def collect_disk(name, dry_run=False, home=None):
    """Brings what installation `name` keeps under its quota, as disk.collect says; nothing is deleted."""
    paths = _paths(name, home)
    quota = settings.quota_bytes(name)
    if not quota:
        raise disk.DiskError("%s has no disk quota; set one first" % name)
    return disk.collect(name, quota, paths["moirai"], paths["moirae"], dry_run)


def disk_archives(name, home=None):
    _paths(name, home)
    return disk.archives(name)


def restore_archive(name, session_id, home=None):
    paths = _paths(name, home)
    return disk.restore(name, session_id, paths["moirai"], paths["moirae"])


def set_tool_display(name, on, home=None):
    """Switches the realtime reasoning/tool-call display on or off for an installation."""
    _paths(name, home)
    return settings.set_display(name, on)


def models(name, home=None):
    """The installable models, with what is installed in installation `name`."""
    paths = _paths(name, home)
    return install.catalog(paths["moirae"], paths["moirai"])


def find_model(name, model, home=None):
    return install.find(_paths(name, home)["moirae"], model)


def install_preflight(name, model, precisions=None, force=False, home=None):
    """Whether installation `name` has the disk space, and this Mac the memory, for `model` (see install.preflight)."""
    return install.preflight(_paths(name, home)["moirae"], model, precisions, force)


def start_install(name, model, precisions, accept, quantizer=None, force=False, home=None):
    """Starts installing `model` into installation `name` (an InstallJob); `accept` is the model's license ID."""
    paths = _paths(name, home)
    if name != settings.DEFAULT and _state(registry.get(name)) != "attached":
        raise registry.RegistryError("%s is not attached" % name)
    native_installer = paths["moirai"] / "bin" / "ananke-aot-install"
    use_native = model in (
        "qwen3.8-27b", "qwen3.8-27b-512k-q4_k_m",
        "granite-4.2-30b-512k-q4_k_m",
        "muse-glimmer-1.5-30b",
        "all-MiniLM-L6-v2",
    ) and \
                 native_installer.is_file() and os.access(native_installer, os.X_OK)
    return install.start(model, paths["moirae"], precisions, accept, quantizer, force,
                         native_installer if use_native else None)


def gateways(name, home=None):
    """The gateways running against installation `name`, including the model selected in the launch config."""
    return tools.gateways(name, _paths(name, home))


def _gateway_target(name, target, home):
    if target:
        return target
    running = gateways(name, home)
    if not running:
        raise registry.RegistryError("no gateway is running against %s (give --url to use another)" % name)
    return running[0]["target"]


def approvals(name, url=None, home=None):
    """The questions a client has asked the gateway about its tool calls, which wait for an answer."""
    return tools.list_approvals(_gateway_target(name, url, home))


def answer_approval(name, approval_id, decision, url=None, home=None):
    """Approves, denies or approves-and-suspends (`decision` approve, deny, suspend) a client's tool call."""
    return tools.answer_approval(_gateway_target(name, url, home), approval_id, decision)


def tool_feed(name, home=None):
    """A started ToolFeed on the installation's first gateway (stop it with .stop()), or an error."""
    running = gateways(name, home)
    if not running:
        raise registry.RegistryError("no gateway is running against %s" % name)
    feed = tools.ToolFeed(running[0]["target"])
    feed.start()
    return feed


def set_default_prompt(name, text, home=None):
    _paths(name, home)
    if name == "default":
        data = settings.check_prompt(text)
        if b"\0" not in data:
            try:
                executable = tools.native_admin()
            except tools.FeedError as error:
                raise settings.SettingsError(str(error)) from None
            if executable:
                environment = dict(os.environ, ANANKE_HOME=os.path.abspath(registry.home()))
                try:
                    result = subprocess.run([executable, "prompt", name, "set"], input=data,
                                            capture_output=True, env=environment, timeout=15)
                except (OSError, subprocess.TimeoutExpired) as error:
                    raise settings.SettingsError("cannot run native prompt backend: %s" % error) from None
                if result.returncode:
                    raise settings.SettingsError(result.stderr.decode("utf-8", errors="replace").strip()
                                                 or "native prompt backend exited %d" % result.returncode)
                if result.stdout == b"system prompt set\n":
                    return True
                if result.stdout == b"system prompt cleared\n":
                    return False
                raise settings.SettingsError("invalid native prompt backend reply")
    return settings.set_prompt(name, text)


def set_builtin_mcp(name, changes, force=False, home=None):
    paths = _paths(name, home)
    return settings.set_builtin(name, changes, paths["moirai"], force)


def gateway_environment(name, home=None):
    """The variables that run a gateway against installation `name` with its settings (only an attached
    sandbox, or the default, can run one)."""
    paths = _paths(name, home)
    if name != settings.DEFAULT:
        sandbox = registry.get(name)
        if _state(sandbox) != "attached":
            raise registry.RegistryError("%s is %s; attach it first" % (name, _state(sandbox)))
    environment = settings.environment(name, paths["moirae"], paths["moirai"])
    quota = settings.quota_bytes(name)
    if quota:    # the engines keep their KV caches to what the quota leaves after everything else
        environment["MOIRAE_KV_CACHE_LIMIT_BYTES"] = str(disk.kv_limit(quota, disk.scan(name, paths["moirai"],
                                                                                         paths["moirae"])))
    return environment


def _gateway_paths(name, home):
    paths = _paths(name, home)
    environment = dict(os.environ, **gateway_environment(name, home))
    return paths, environment


def _require_gateway_allocator(name, paths):
    if (settings.load(name)["gateway"]["allocator"] == "proteus"
            and not settings.proteus_library(paths["moirai"])):
        raise settings.SettingsError("Proteus is selected but is not installed at %s"
                                     % settings.proteus_path(paths["moirai"]))


def gateway_models(name, home=None):
    """The models a gateway on installation `name` could serve: {"default": ID, "models": [ID, ...]}."""
    paths, environment = _gateway_paths(name, home)
    return gateway.models(paths["moirae"], paths["moirai"], environment)


def start_gateway(name, model=None, config=None, home=None, proxy_port=None, host=gateway.DEFAULT_HOST):
    """Starts a detached gateway on installation `name`, with its settings; see gateway.start. It serves the native socket
    only; the OpenAI proxy that starts beside it, on `host` and `proxy_port`, is the one network listener. `proxy_port`
    is the installation's `[proxy] port` setting (8888 unless it says otherwise) when it is None (0: none)."""
    paths, environment = _gateway_paths(name, home)
    _require_gateway_allocator(name, paths)
    running = gateways(name, home)
    if running:
        raise gateway.GatewayError("a gateway already runs against %s (pid %d, socket %s); stop it first "
                                  "(ananke-admin stop %s, with --force if it is wedged)" % (
            name, running[0]["pid"], running[0]["socket"], name))
    collected = None
    if settings.quota_bytes(name):    # over the quota, the least recently used go before a gateway starts
        try:
            collected = collect_disk(name, False, home)
        except disk.DiskError:
            pass
        environment = gateway_environment(name, home)    # the KV limit is what the quota leaves after the collection
    saved = proxy_port is None
    if saved:
        proxy_port = settings.load(name)["proxy"]["port"]
    started = gateway.start(name, paths["moirae"], paths["moirai"], environment, host, model, config,
                            proxy_port=proxy_port or None, proxy_optional=saved)
    if collected and (collected["caches"] or collected["archived"]):
        started["disk"] = collected
    return started


def stop_gateway(name, force=False, home=None):
    """Stops the OpenAI proxies, then the gateways, of installation `name`; returns {"stopped": [pid...], "running":
    [pid...]}."""
    running = gateways(name, home)
    fronts = proxies(name, home)
    if not running and not fronts:
        raise gateway.GatewayError("no gateway is running against %s" % name)
    stopped = gateway.stop([item["pid"] for item in fronts], force=force) if fronts else {"stopped": [], "running": []}
    result = gateway.stop([item["pid"] for item in running], force=force) if running else {"stopped": [], "running": []}
    return {"stopped": stopped["stopped"] + result["stopped"], "running": stopped["running"] + result["running"]}


def gateway_log(name, lines=40, home=None):
    _paths(name, home)
    return gateway.tail(name, lines)


def run_gateway(name, command, home=None):
    """Replaces this process with `command`, run in the environment of installation `name`."""
    if not command:
        raise registry.RegistryError("no command to run")
    paths = _paths(name, home)
    _require_gateway_allocator(name, paths)
    environment = dict(os.environ, **gateway_environment(name, home))
    try:
        os.execvpe(command[0], command, environment)
    except OSError as error:
        raise registry.RegistryError("cannot run %s: %s" % (command[0], error))


def conversations(name, limit=100, home=None):
    paths = _paths(name, home)
    if name != settings.DEFAULT and _state(registry.get(name)) != "attached":
        raise registry.RegistryError("%s is not attached" % name)
    return sessions.conversations(paths["moirai"], limit)


def conversation_prompt(name, session_id, home=None):
    return sessions.get_system(_paths(name, home)["moirai"], session_id)


def set_conversation_prompt(name, session_id, text, home=None):
    return sessions.set_system(_paths(name, home)["moirai"], session_id, text)
