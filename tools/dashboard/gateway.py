"""Starting and stopping a gateway (`moirai`) for an installation.

The gateway is started detached, in the installation's environment (its paths and the settings chosen in the
dashboard), with a configuration made by `moirai --discover` for exactly the models that installation holds. It keeps
running when the dashboard closes; a gateway started by hand is found and stopped the same way, because the
dashboard recognises gateways by their command line and environment (see procs.py and tools.gateways).

    <ANANKE_HOME>/gateway/<name>.json         the configuration of the last start (replaced at every start)
    <ANANKE_HOME>/logs/<name>.gateway.log     what the gateway wrote (appended to; trimmed when it grows large)
    <ANANKE_HOME>/logs/<name>.proxy.log       the same for the OpenAI proxy that is started beside it

A proxy (`moirai-proxy`, moirai/README.md "OpenAI proxy") is started after the gateway when a port is asked for (the
installation's `[proxy] port` setting, or the caller's), in front of the gateway's native socket. It is a process of its
own, found and stopped by its command line like the gateway, and it outlives the dashboard too.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import registry, settings

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
MAX_LOG_BYTES = 4 * 1024 * 1024
KEEP_LOG_BYTES = 512 * 1024


class GatewayError(Exception):
    pass


_children = {}    # pid -> Popen, so that a gateway this process started is reaped when it ends


def config_path(name):
    settings.check_name(name)
    return registry.home() / "gateway" / (name + ".json")


def log_path(name):
    settings.check_name(name)
    return registry.home() / "logs" / (name + ".gateway.log")


def proxy_log_path(name):
    settings.check_name(name)
    return registry.home() / "logs" / (name + ".proxy.log")


def proxy_program(moirai_root):
    path = Path(moirai_root) / "bin" / "moirai-proxy"
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise GatewayError("the proxy is not installed (no %s); `make -C moirai install` puts it there" % path)
    return path


def program(moirai_root):
    path = Path(moirai_root) / "bin" / "moirai"
    if not (path.is_file() and os.access(path, os.X_OK)):
        raise GatewayError("the gateway is not installed (no %s); build it with `make -C moirai install`" % path)
    return path


def _private_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _write_private(path, data):
    _private_dir(path.parent)
    temporary = path.with_name(path.name + ".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)


def _run(command, environment):
    try:
        return subprocess.run(command, env=environment, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        raise GatewayError("cannot run %s: %s" % (command[0], error))


def _first_line(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[0] if lines else ""


def discover(moirae_root, moirai_root, environment):
    """The configuration `moirai --discover` makes for the models installed under `moirae_root`."""
    done = _run([str(program(moirai_root)), "--discover", "--prefix", str(moirae_root)], environment)
    if done.returncode != 0:
        raise GatewayError(_first_line(done.stderr) or "no model is installed under %s" % moirae_root)
    try:
        config = json.loads(done.stdout)
    except ValueError:
        raise GatewayError("the gateway's model discovery printed something that is not JSON")
    if not isinstance(config, dict) or not isinstance(config.get("models"), dict) or not config["models"]:
        raise GatewayError("no model is installed under %s (install one first)" % moirae_root)
    return config


def suggest_port(host=DEFAULT_HOST, start=DEFAULT_PORT):
    """The first port from `start` that nothing listens on (`start` itself when none of the next 100 is free)."""
    for port in range(start, start + 100):
        if port_free(host, port):
            return port
    return start


def models(moirae_root, moirai_root, environment):
    """{"default": ID, "models": [ID, ...], "port": N} of what a gateway on this installation could serve, and the
    first free port from 8080 to listen on."""
    config = discover(moirae_root, moirai_root, environment)
    return {"default": config.get("default_model", ""), "models": sorted(config["models"]),
            "port": suggest_port()}


def make_config(name, moirae_root, moirai_root, environment, model=None):
    """Writes this installation's configuration (every installed model; `model` is the default) and returns its path."""
    config = discover(moirae_root, moirai_root, environment)
    if model:
        if model not in config["models"]:
            raise GatewayError("%s is not installed here (installed: %s)" % (model, ", ".join(sorted(config["models"]))))
        config["default_model"] = model
    settings.apply_to_config(name, config)
    path = config_path(name)
    _write_private(path, json.dumps(config, indent=2).encode("utf-8"))
    return path


def port_free(host, port):
    probe = socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


SOCKET_LIMIT = 103    # a Unix socket path may hold this many characters on macOS


def _socket_for(moirai_root, config):
    """The native socket a gateway started for `config` serves: the default one under `moirai_root`, so that the dashboard,
    `moirai-chat` and the proxy find it. None when the path would be too long to bind, or the configuration names its own."""
    try:
        with open(config, encoding="utf-8") as source:
            if json.load(source).get("socket"):
                return None
    except (OSError, ValueError, AttributeError):
        pass
    path = os.path.join(str(moirai_root), "run", "moirai.sock")
    return path if len(path) <= SOCKET_LIMIT else None


def _healthy(host, port):
    try:
        with urllib.request.urlopen("http://%s:%d/health" % (host if ":" not in host else "[%s]" % host, port),
                                    timeout=1) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError, ValueError):
        return False


def _open_log(name, path=None):
    path = path or log_path(name)
    _private_dir(path.parent)
    try:
        if path.stat().st_size > MAX_LOG_BYTES:
            data = path.read_bytes()[-KEEP_LOG_BYTES:]
            _write_private(path, data[data.find(b"\n") + 1:])
    except OSError:
        pass
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    return descriptor, path


def tail(name, lines=40):
    """The last `lines` lines of the gateway log of installation `name` (empty when it has none)."""
    try:
        data = log_path(name).read_bytes()[-256 * 1024:]
    except OSError:
        return ""
    return "\n".join(data.decode("utf-8", "replace").splitlines()[-max(1, lines):]) + "\n" if data else ""


def start_proxy(name, moirai_root, environment, sock, host, port, wait=10.0):
    """Starts the OpenAI proxy in front of the gateway's native socket `sock`, detached, and waits until it answers
    /health (or `wait` seconds). Returns {"pid", "host", "port", "url", "log", "ready"}."""
    binary = proxy_program(moirai_root)
    descriptor, log = _open_log(name, proxy_log_path(name))
    arguments = [str(binary), "--socket", sock, "--host", host, "--port", str(port)]
    try:
        os.write(descriptor, ("\n--- %s: %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(arguments))).encode("utf-8"))
        process = subprocess.Popen(arguments, env=environment, stdin=subprocess.DEVNULL, stdout=descriptor,
                                   stderr=descriptor, start_new_session=True)
    except OSError as error:
        raise GatewayError("cannot start %s: %s" % (binary, error))
    finally:
        os.close(descriptor)
    _children[process.pid] = process
    ready = False
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if process.poll() is not None:
            tail = "".join(log.read_text(encoding="utf-8", errors="replace").splitlines(True)[-3:]).strip()
            raise GatewayError("the proxy stopped at once (exit %d): %s" % (process.returncode, " | ".join(tail.splitlines())))
        if _healthy(host, port):
            ready = True
            break
        time.sleep(0.2)
    return {"pid": process.pid, "host": host, "port": port, "url": "http://%s:%d" % (host, port), "log": str(log),
            "ready": ready}


def start(name, moirae_root, moirai_root, environment, port=DEFAULT_PORT, host=DEFAULT_HOST, model=None, config=None,
          wait=20.0, proxy_port=None, proxy_optional=False):
    """Starts a gateway for installation `name`, detached, and waits until it answers /health (or `wait` seconds).

    `environment` is the full process environment. With `proxy_port` an OpenAI proxy is started beside it, on `host`; with
    `proxy_optional` (a port that came from a saved setting) a proxy that cannot be started is reported in "proxy_error"
    and the gateway starts without it, where an explicit request for one is refused.
    Returns {"pid", "host", "port", "url", "socket" (the native socket, or None), "config", "log", "ready", "proxy" (what
    start_proxy returns, or None), "proxy_error" (why there is none, when one was asked for)}.
    """
    if not isinstance(port, int) or not 1 <= port <= 65535:
        raise GatewayError("the port is a number from 1 to 65535")
    if not host:
        raise GatewayError("the host is an address such as %s" % DEFAULT_HOST)
    binary = program(moirai_root)
    if config:
        config = Path(config).expanduser()
        if not config.is_file():
            raise GatewayError("%s is not a file" % config)
        config = config.resolve()
        if model:
            raise GatewayError("--model chooses the default of a generated configuration; edit %s instead" % config)
    else:
        config = make_config(name, moirae_root, moirai_root, environment, model)
    if not port_free(host, port):
        raise GatewayError("port %d on %s is in use (another gateway, perhaps); choose another port" % (port, host))
    sock = _socket_for(moirai_root, config)
    proxy_error = None
    if proxy_port:
        try:
            if not isinstance(proxy_port, int) or not 1 <= proxy_port <= 65535:
                raise GatewayError("the proxy port is a number from 1 to 65535")
            proxy_program(moirai_root)
            if proxy_port == port:
                raise GatewayError("the proxy and the gateway cannot both listen on port %d" % port)
            if not port_free(host, proxy_port):
                raise GatewayError("port %d on %s is in use; choose another port for the proxy" % (proxy_port, host))
            if sock is None:
                raise GatewayError("the proxy needs the gateway's native socket, and this gateway has none (its path would "
                                   "be too long, or its configuration names one); start it without a proxy")
        except GatewayError as error:
            if not proxy_optional:
                raise
            proxy_error, proxy_port = str(error), None
    checked = _run([str(binary), "--config", str(config), "--check-config"], environment)
    if checked.returncode != 0:
        raise GatewayError(_first_line(checked.stderr) or _first_line(checked.stdout) or "the configuration is refused")

    descriptor, log = _open_log(name)
    try:
        arguments = [str(binary), "--config", str(config), "--host", host, "--port", str(port)]
        if sock:
            arguments.append("--socket")    # the default path, which is `sock`
        os.write(descriptor, ("\n--- %s: %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(arguments))).encode("utf-8"))
        process = subprocess.Popen(arguments, env=environment, stdin=subprocess.DEVNULL, stdout=descriptor, stderr=descriptor,
                                   start_new_session=True)
    except OSError as error:
        raise GatewayError("cannot start %s: %s" % (binary, error))
    finally:
        os.close(descriptor)
    _children[process.pid] = process
    ready = False
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise GatewayError("the gateway stopped at once (exit %d): %s" % (
                process.returncode, " | ".join(tail(name, 3).splitlines())))
        if _healthy(host, port):
            ready = True
            break
        time.sleep(0.2)
    result = {"pid": process.pid, "host": host, "port": port, "url": "http://%s:%d" % (host, port), "socket": sock,
              "config": str(config), "log": str(log), "ready": ready, "proxy": None, "proxy_error": proxy_error}
    if proxy_port:
        try:
            result["proxy"] = start_proxy(name, moirai_root, environment, sock, host, proxy_port)
        except GatewayError as error:    # the gateway runs: say why there is no proxy, and leave it
            result["proxy_error"] = str(error)
    return result


def _alive(pid):
    child = _children.get(pid)
    if child is not None:    # a child of this process stays a zombie until it is waited for
        if child.poll() is not None:
            del _children[pid]
            return False
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stop(pids, timeout=30.0, force=False):
    """Stops the gateways `pids` with SIGTERM (which lets a gateway shut its engines down) and waits up to `timeout`
    seconds; with `force`, a gateway still running then is killed. Returns {"stopped": [...], "running": [...]}."""
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            raise GatewayError("cannot stop process %d (it belongs to another user)" % pid)
    deadline = time.monotonic() + timeout
    remaining = list(pids)
    while remaining and time.monotonic() < deadline:
        remaining = [pid for pid in remaining if _alive(pid)]
        if remaining:
            time.sleep(0.2)
    if remaining and force:
        for pid in remaining:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.5)
        remaining = [pid for pid in remaining if _alive(pid)]
    return {"stopped": [pid for pid in pids if pid not in remaining], "running": remaining}
