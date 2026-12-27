"""Per-installation settings the dashboard owns: the default system prompt and the built-in MCP servers.

They live beside the sandbox registry, never in it (the registry reads only `~/.ananke/*.toml`):

    ~/.ananke/settings/<name>.toml          [builtin_mcp] clock = true, timers = false, reflection = false
                                            [memory] idle_suspend_seconds = 120   (absent or 0: off)
                                                      stop_on_tool_call = false
                                                      stop_on_every_turn = false
                                            [disk] quota_gib = 200                (absent or 0: no quota; disk.py)
                                            [proxy] port = 8081                   (absent: 8888; 0: no OpenAI proxy beside the gateway)
                                            [gateway] allocator = "proteus"        (absent or "system": system malloc)
    ~/.ananke/settings/<name>.system.txt    the default system prompt (absent: none)

`<name>` is `default` for the default installation or a sandbox's name. The gateways read them from their
environment, which `environment()` builds: MOIRAI_DEFAULT_SYSTEM_FILE points at the prompt file, so an edit applies
to the next new conversation of a running gateway, and MOIRAI_BUILTIN_MCP lists the built-in servers that are on
(moirai/settings.py and moirai/src/settings.c define both). A `[builtin_mcp]` section that was never written leaves
MOIRAI_BUILTIN_MCP unset, which leaves a gateway's configuration file alone.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import registry, tomlio

BUILTIN = ("clock", "timers", "reflection")
MAX_PROMPT_BYTES = 64 * 1024
MAX_IDLE_SUSPEND = 24 * 60 * 60
# Idle-model suspension is opt-in: a newly initialized installation leaves it off.
DEFAULT_IDLE_SUSPEND = 0
DEFAULT_STOP_ON_TOOL_CALL = False
DEFAULT_STOP_ON_EVERY_TURN = False
DEFAULT_PROXY_PORT = 8888
ALLOCATORS = ("system", "proteus")
DEFAULT_ALLOCATOR = "system"
MAX_QUOTA_GIB = 1_000_000
DEFAULT = "default"
# The chat-template catalog a gateway needs; it only looks for it beside a checkout, from the directory it runs in.
CATALOG = Path(__file__).resolve().parents[2] / "chat_templates.json"


class SettingsError(Exception):
    pass


def directory():
    return registry.home() / "settings"


def check_name(name):
    if name != DEFAULT:
        registry.check_name(name)
    return name


def toml_path(name):
    return directory() / (check_name(name) + ".toml")


def prompt_path(name):
    return directory() / (check_name(name) + ".system.txt")


def _write(path, data):
    """Writes bytes to `path` privately and atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def _data(name):
    try:
        return tomlio.loads(toml_path(name).read_text(encoding="utf-8"))
    except (OSError, tomlio.TomlError):
        return {}


def load(name):
    """{"managed": bool, "builtin_mcp": {server: bool}, "display": {"tool_calls": bool}, "memory":
    {"idle_suspend_seconds": int, "stop_on_tool_call": bool, "stop_on_every_turn": bool},
    "disk": {"quota_gib": number}, "proxy": {"port": int},
    "gateway": {"allocator": "system"|"proteus"}}; `managed` is whether the MCP selection was ever saved. Idle suspend is
    off until explicitly set; 0 is off. The proxy port is DEFAULT_PROXY_PORT until it is set; 0 is none."""
    selection = {server: False for server in BUILTIN}
    managed = False
    data = _data(name)
    section = data.get("builtin_mcp")
    if isinstance(section, dict):
        managed = True
        for server in BUILTIN:
            selection[server] = section.get(server) is True
    display = data.get("display")
    memory = data.get("memory")
    disk = data.get("disk")
    quota = disk.get("quota_gib") if isinstance(disk, dict) else 0
    idle = memory.get("idle_suspend_seconds") if isinstance(memory, dict) else None
    stop_on_tool_call = (
        memory.get("stop_on_tool_call") is True
        if isinstance(memory, dict) else DEFAULT_STOP_ON_TOOL_CALL)
    stop_on_every_turn = (
        memory.get("stop_on_every_turn") is True
        if isinstance(memory, dict) else DEFAULT_STOP_ON_EVERY_TURN)
    section = data.get("proxy")
    proxy = section.get("port") if isinstance(section, dict) else None
    section = data.get("gateway")
    allocator = section.get("allocator") if isinstance(section, dict) else DEFAULT_ALLOCATOR
    if allocator not in ALLOCATORS:
        allocator = DEFAULT_ALLOCATOR
    if type(proxy) is not int or not 0 <= proxy <= 65535:
        proxy = DEFAULT_PROXY_PORT    # not set, or not a usable port; an explicit 0 is the choice of none
    if type(idle) is not int or not 0 <= idle <= MAX_IDLE_SUSPEND:
        idle = DEFAULT_IDLE_SUSPEND    # not set, or not a usable number
    return {"managed": managed, "builtin_mcp": selection,
            "display": {"tool_calls": isinstance(display, dict) and display.get("tool_calls") is True},
            "memory": {"idle_suspend_seconds": idle, "stop_on_tool_call": stop_on_tool_call,
                       "stop_on_every_turn": stop_on_every_turn},
            "disk": {"quota_gib": quota if type(quota) in (int, float) and 0 < quota <= MAX_QUOTA_GIB else 0},
            "proxy": {"port": proxy},
            "gateway": {"allocator": allocator}}


def proteus_path(moirai_root):
    """The Proteus interposer installed beside Moirai, even when it is not present."""
    extension = ".dylib" if sys.platform == "darwin" else ".so"
    return Path(moirai_root) / "lib" / ("libproteus-cr3" + extension)


def proteus_library(moirai_root):
    """The readable installed Proteus library, or None."""
    path = proteus_path(moirai_root)
    return path if path.is_file() and os.access(path, os.R_OK) else None


def preload_variable():
    return "DYLD_INSERT_LIBRARIES" if sys.platform == "darwin" else "LD_PRELOAD"


def set_allocator(name, allocator, moirai_root):
    """Selects system malloc or the installed Proteus interposer for the next gateway process tree."""
    if allocator not in ALLOCATORS:
        raise SettingsError("the gateway allocator is system or proteus")
    if allocator == "proteus" and not proteus_library(moirai_root):
        raise SettingsError("Proteus is not installed (missing %s; run make install)" % proteus_path(moirai_root))
    data = _data(name)
    data["gateway"] = {"allocator": allocator}
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return allocator


def allocator_environment(name, moirai_root, environment):
    """Adds the selected allocator preload to a copy of `environment`, when available."""
    result = dict(environment)
    if load(name)["gateway"]["allocator"] != "proteus":
        return result
    library = proteus_library(moirai_root)
    if library is None:
        return result
    variable = preload_variable()
    previous = result.get(variable) or os.environ.get(variable, "")
    entries = [entry for entry in previous.split(":") if entry and entry != str(library)]
    result[variable] = ":".join([str(library)] + entries)
    return result


def proxy_environment(moirai_root, environment):
    """Removes only this installation's Proteus interposer; the separately started proxy stays on system malloc."""
    result = dict(environment)
    variable = preload_variable()
    value = result.get(variable)
    library = str(proteus_path(moirai_root))
    if value:
        entries = [entry for entry in value.split(":") if entry and entry != library]
        if entries:
            result[variable] = ":".join(entries)
        else:
            result.pop(variable, None)
    return result


def set_idle_suspend(name, seconds):
    """Sets after how many seconds without the client's tool results a Qwen conversation's model is stopped when
    memory is short (0: never). It applies to the configuration the dashboard writes for the next gateway it starts."""
    if type(seconds) is not int or not 0 <= seconds <= MAX_IDLE_SUSPEND:
        raise SettingsError("the idle time is a whole number of seconds from 0 (off) to %d" % MAX_IDLE_SUSPEND)
    data = _data(name)
    current = data.get("memory")
    memory = dict(current) if isinstance(current, dict) else {}
    memory["idle_suspend_seconds"] = seconds
    data["memory"] = memory
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return seconds


def set_stop_on_tool_call(name, enabled):
    """Stops a Qwen engine as each client tool-call reply completes (False: off for newly started gateways)."""
    if type(enabled) is not bool:
        raise SettingsError("stop on tool call is true or false")
    data = _data(name)
    current = data.get("memory")
    memory = dict(current) if isinstance(current, dict) else {}
    memory["stop_on_tool_call"] = enabled
    data["memory"] = memory
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return enabled


def set_stop_on_every_turn(name, enabled):
    """Stops a Qwen engine after every completed turn (False: off for newly started gateways)."""
    if type(enabled) is not bool:
        raise SettingsError("stop on every turn is true or false")
    data = _data(name)
    current = data.get("memory")
    memory = dict(current) if isinstance(current, dict) else {}
    memory["stop_on_every_turn"] = enabled
    data["memory"] = memory
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return enabled


def set_proxy_port(name, port):
    """Sets the port of the OpenAI proxy that the dashboard starts beside a gateway (0: none, written out so that it is
    not the default, 8888, that an absent setting means). It applies to the next gateway started from the dashboard."""
    if type(port) is not int or not 0 <= port <= 65535:
        raise SettingsError("the proxy port is a number from 1 to 65535, or 0 for no proxy")
    data = _data(name)
    data["proxy"] = {"port": port}
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return port


def set_quota(name, gib):
    """Sets the quota on what the installation keeps on disk (conversations, engine sessions, KV caches, archives; see
    disk.py), in GiB (a number above 0; 0 is no quota). It is applied when a gateway is started from the dashboard and when
    `disk collect` runs."""
    if isinstance(gib, bool) or not isinstance(gib, (int, float)) or not 0 <= gib <= MAX_QUOTA_GIB:
        raise SettingsError("the quota is a number of GiB from 0 (none) to %d" % MAX_QUOTA_GIB)
    data = _data(name)
    data["disk"] = {"quota_gib": gib}
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return gib


def quota_bytes(name):
    return int(load(name)["disk"]["quota_gib"] * 1024 ** 3)


def apply_to_config(name, config):
    """Puts this installation's client-tool suspension policies into `config` for Qwen3.5-style models.

    Returns `config`. Nothing is changed while both policies are off.
    """
    memory = load(name)["memory"]
    seconds = memory["idle_suspend_seconds"]
    stop_on_tool_call = memory["stop_on_tool_call"]
    stop_on_every_turn = memory["stop_on_every_turn"]
    if not seconds and not stop_on_tool_call and not stop_on_every_turn:
        return config
    try:
        catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return config
    for model, model_config in config.get("models", {}).items():
        template = model_config.get("chat_template", model) if isinstance(model_config, dict) else None
        if isinstance(catalog.get(template), dict) and catalog[template].get("style") == "qwen3_5":
            pressure = model_config.get("pressure_suspend")
            fields = dict(pressure if isinstance(pressure, dict) else {})
            if seconds:
                fields["client_tool_idle_seconds"] = seconds
            if stop_on_tool_call:
                fields["client_tool_stop_on_call"] = True
            if stop_on_every_turn:
                fields["client_tool_stop_on_every_turn"] = True
            model_config["pressure_suspend"] = fields
    return config


def set_display(name, tool_calls):
    """Switches the realtime model-activity display (the dashboard's own option, not a gateway's) on or off."""
    data = _data(name)
    data["display"] = {"tool_calls": bool(tool_calls)}
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return bool(tool_calls)


def installed(moirai_root):
    """Which built-in MCP programs `make install` has put in <moirai>/bin."""
    bin_dir = Path(moirai_root) / "bin"
    return {server: os.access(bin_dir / ("moirai-" + server), os.X_OK) and (bin_dir / ("moirai-" + server)).is_file()
            for server in BUILTIN}


def set_builtin(name, changes, moirai_root=None, force=False):
    """Turns built-in servers on or off (`changes` is {server: bool}) and returns the new selection.

    Turning one on is refused while its program is not installed, unless `force`.
    """
    unknown = [server for server in changes if server not in BUILTIN]
    if unknown:
        raise SettingsError("unknown built-in MCP server %s (known: %s)" % (", ".join(unknown), ", ".join(BUILTIN)))
    if moirai_root is not None and not force:
        present = installed(moirai_root)
        for server, on in changes.items():
            if on and not present[server]:
                raise SettingsError("%s is not installed under %s/bin (make build/moirai-%s, then make install)"
                                    % ("moirai-" + server, moirai_root, server))
    current = load(name)["builtin_mcp"]
    current.update(changes)
    data = _data(name)
    data["builtin_mcp"] = current
    _write(toml_path(name), tomlio.dumps(data).encode("utf-8"))
    return current


def get_prompt(name):
    try:
        return prompt_path(name).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ""
    except (OSError, UnicodeDecodeError) as error:
        raise SettingsError("cannot read the system prompt: %s" % error)


def check_prompt(text):
    if not isinstance(text, str):
        raise SettingsError("a system prompt is text")
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError:
        raise SettingsError("a system prompt must be valid Unicode text")
    if len(data) > MAX_PROMPT_BYTES:
        raise SettingsError("a system prompt is at most %d bytes (this one has %d)" % (MAX_PROMPT_BYTES, len(data)))
    return data


def set_prompt(name, text):
    """Saves the default system prompt; blank text removes it. Returns whether one is set now."""
    data = check_prompt(text)
    path = prompt_path(name)
    if not text.strip(" \t\r\n"):
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return False
    _write(path, data)
    return True


def has_prompt(name):
    try:
        return bool(prompt_path(name).read_text(encoding="utf-8").strip(" \t\r\n"))
    except (OSError, UnicodeDecodeError):
        return False


def environment(name, moirae_root, moirai_root):
    """The environment that points a gateway at this installation and applies its settings."""
    result = {"MOIRAE_PATH": str(moirae_root), "MOIRAI_PATH": str(moirai_root)}
    if "ANANKE_CHAT_TEMPLATES" not in os.environ and CATALOG.is_file():
        result["ANANKE_CHAT_TEMPLATES"] = str(CATALOG)
    if has_prompt(name):
        result["MOIRAI_DEFAULT_SYSTEM_FILE"] = str(prompt_path(name))
    state = load(name)
    if state["managed"]:
        result["MOIRAI_BUILTIN_MCP"] = ",".join(server for server in BUILTIN if state["builtin_mcp"][server])
    return allocator_environment(name, moirai_root, result)


def summary(name):
    state = load(name)
    return {"prompt": has_prompt(name), "managed": state["managed"], "tool_calls": state["display"]["tool_calls"],
            "idle_suspend_seconds": state["memory"]["idle_suspend_seconds"],
            "stop_on_tool_call": state["memory"]["stop_on_tool_call"],
            "stop_on_every_turn": state["memory"]["stop_on_every_turn"],
            "disk_quota_gib": state["disk"]["quota_gib"], "proxy_port": state["proxy"]["port"],
            "allocator": state["gateway"]["allocator"],
            "builtin_mcp": [server for server in BUILTIN if state["builtin_mcp"][server]]}


def copy(source, target):
    """Copies one installation's settings to another's (a clone starts with its source's)."""
    for path_of in (toml_path, prompt_path):
        try:
            data = path_of(source).read_bytes()
        except OSError:
            continue
        _write(path_of(target), data)
