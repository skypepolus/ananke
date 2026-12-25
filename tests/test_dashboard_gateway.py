import io
import json
import os
from pathlib import Path
import signal
import socket
import stat
import sys
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, gateway, registry, settings, tui  # noqa: E402
from test_dashboard import HomeCase, make_installation  # noqa: E402

STUB = '''#!%s
import json, os, signal, socket, struct, sys
arguments = sys.argv[1:]
def value(flag):
    return arguments[arguments.index(flag) + 1]
if "--discover" in arguments:
    if os.environ.get("STUB_NO_MODELS"):
        print("moirai: no installed models found under " + value("--prefix"), file=sys.stderr)
        sys.exit(1)
    models = {"alpha": {}, "beta": {}}
    if os.environ.get("STUB_QWEN"):
        models["qwen3.8-27b-q4_k_m"] = {"chat_template": "qwen3.8-27b"}
    print(json.dumps({"default_model": "alpha", "session_root": value("--prefix") + "/session", "models": models}))
    sys.exit(0)
if "--check-config" in arguments:
    if os.environ.get("STUB_BAD_CONFIG"):
        print("moirai: model alpha contains a missing or non-executable command", file=sys.stderr)
        sys.exit(2)
    sys.exit(0)
print("stub gateway, MOIRAI_PATH=%%s, catalog=%%s, config=%%s, allocator=%%s" %% (
    os.environ.get("MOIRAI_PATH"), os.environ.get("ANANKE_CHAT_TEMPLATES"), value("--config"),
    os.environ.get("DYLD_INSERT_LIBRARIES") or os.environ.get("LD_PRELOAD")), flush=True)
if os.environ.get("STUB_CRASH"):
    print("boom", flush=True)
    sys.exit(3)
if os.environ.get("STUB_IGNORE_TERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if os.environ.get("STUB_CHILD_PID"):
    child = os.fork()
    if child == 0:
        while True:
            signal.pause()
    with open(os.environ["STUB_CHILD_PID"], "w") as target:
        target.write(str(child))
def frames(connection):
    header = connection.recv(4)
    if len(header) < 4:
        return None
    body = b""
    while len(body) < struct.unpack(">I", header)[0]:
        body += connection.recv(65536)
    return json.loads(body)
path = value("--socket")
os.makedirs(os.path.dirname(path), exist_ok=True)
if os.path.exists(path):
    os.unlink(path)
server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
server.bind(path)
server.listen(8)
while True:
    connection, _ = server.accept()
    request = frames(connection)
    reply = {"ok": True, "v": 1, "ready": True} if request else {"ok": False}
    body = json.dumps(reply).encode()
    connection.sendall(struct.pack(">I", len(body)) + body)
    connection.close()
''' % sys.executable


PROXY_STUB = '''#!%s
import http.server, os, sys
arguments = sys.argv[1:]
def value(flag):
    return arguments[arguments.index(flag) + 1]
print("stub proxy", " ".join(arguments),
      "allocator=" + str(os.environ.get("DYLD_INSERT_LIBRARIES") or os.environ.get("LD_PRELOAD")),
      flush=True)
if os.environ.get("STUB_PROXY_CRASH"):
    sys.exit(3)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def log_message(self, *a):
        pass
http.server.HTTPServer((value("--host"), int(value("--port"))), Handler).serve_forever()
''' % sys.executable


def free_port():
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


class GatewayCase(HomeCase):
    def setUp(self):
        super().setUp()
        self.home = self.root / "home"
        self.home.mkdir()
        moirae, moirai = make_installation(self.root / "staging", ("m",))
        moirae.rename(self.home / ".moirae")
        moirai.rename(self.home / ".moirai")
        self.moirai = self.home / ".moirai"
        program = self.moirai / "bin" / "moirai"
        program.write_text(STUB)
        program.chmod(0o755)
        self.proxy_program = self.moirai / "bin" / "moirai-proxy"
        self.proxy_program.write_text(PROXY_STUB)
        self.proxy_program.chmod(0o755)
        api.set_proxy_port("default", 0, self.home)    # no proxy unless a test asks for one (the default is 8888)
        self.started = []
        self.addCleanup(self.kill_started)

    def kill_started(self):
        for pid in self.started:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except (ProcessLookupError, ChildProcessError):
                pass

    def start(self, **options):
        info = api.start_gateway("default", home=self.home, **options)
        self.started.append(info["pid"])
        if info.get("proxy"):
            self.started.append(info["proxy"]["pid"])
        return info

    def reachable(self, port):
        return gateway._healthy("127.0.0.1", port)

    def answers(self, info):
        return gateway._answers(info["socket"])

    def run_cli(self, *argv):
        out = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch.object(api, "default_install", lambda home=None: {
                "moirae": self.home / ".moirae", "moirai": self.moirai}):
            code = cli.main(list(argv))
        return code, out.getvalue()


class StartStopTest(GatewayCase):
    def test_models_come_from_discovery(self):
        found = api.gateway_models("default", self.home)
        self.assertEqual((found["default"], found["models"]), ("alpha", ["alpha", "beta"]))
        self.assertNotIn("port", found)
        with mock.patch.dict(os.environ, {"STUB_NO_MODELS": "1"}):
            with self.assertRaisesRegex(gateway.GatewayError, "no installed models"):
                api.gateway_models("default", self.home)
        (self.moirai / "bin" / "moirai").unlink()
        with self.assertRaisesRegex(gateway.GatewayError, "make -C moirai install"):
            api.gateway_models("default", self.home)

    def test_start_runs_a_detached_gateway_with_the_installations_settings_then_stops_it(self):
        info = self.start(model="beta")
        self.assertTrue(info["ready"])
        self.assertTrue(self.answers(info))
        self.assertEqual(sorted(info), ["config", "log", "pid", "proxy", "proxy_error", "ready", "socket"])
        config = json.loads(Path(info["config"]).read_text())
        self.assertEqual(config["default_model"], "beta")
        self.assertEqual(stat.S_IMODE(Path(info["config"]).stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(Path(info["config"]).parent.stat().st_mode), 0o700)
        log = Path(info["log"]).read_text()
        self.assertNotIn("--port", log)
        self.assertNotIn("--host", log)
        self.assertIn("MOIRAI_PATH=%s" % self.moirai, log)      # the environment of the installation
        self.assertEqual(info["socket"], str(self.moirai / "run" / "moirai.sock"))
        self.assertIn("--socket %s" % info["socket"], log)
        self.assertIn("catalog=%s" % (Path(__file__).resolve().parents[1] / "chat_templates.json"), log)    # found from any directory
        self.assertEqual(stat.S_IMODE(Path(info["log"]).stat().st_mode), 0o600)
        self.assertEqual(os.getsid(info["pid"]), info["pid"])    # its own session: it outlives the dashboard
        result = gateway.stop([info["pid"]])
        self.assertEqual(result, {"stopped": [info["pid"]], "running": []})
        self.assertFalse(self.answers(info))

    def test_the_native_socket_is_the_default_one_unless_the_configuration_names_one_or_the_path_is_too_long(self):
        config = Path(self.moirai) / "c.json"
        config.write_text("{}")
        self.assertEqual(gateway.socket_for("/m/.moirai", config), "/m/.moirai/run/moirai.sock")
        with self.assertRaisesRegex(gateway.GatewayError, "too long"):
            gateway.socket_for("/m/" + "d" * 100, config)
        config.write_text(json.dumps({"socket": "/elsewhere/g.sock"}))
        self.assertEqual(gateway.socket_for("/m/.moirai", config), "/elsewhere/g.sock")
        config.write_text(json.dumps({"socket": "default"}))
        self.assertEqual(gateway.socket_for("/m/.moirai", config), "/m/.moirai/run/moirai.sock")

    @mock.patch.dict(os.environ, {"STUB_QWEN": "1"})
    def test_the_configuration_carries_the_idle_suspend_for_qwen_models_only(self):
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertNotIn("pressure_suspend", config["models"]["qwen3.8-27b-q4_k_m"])
        self.assertNotIn("pressure_suspend", config["models"]["alpha"])
        gateway.stop([info["pid"]])
        api.set_idle_suspend("default", 0, self.home)
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertNotIn("pressure_suspend", config["models"]["qwen3.8-27b-q4_k_m"])
        gateway.stop([info["pid"]])
        api.set_stop_on_tool_call("default", True, self.home)
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertEqual(config["models"]["qwen3.8-27b-q4_k_m"]["pressure_suspend"],
                         {"client_tool_stop_on_call": True})
        self.assertNotIn("pressure_suspend", config["models"]["alpha"])
        gateway.stop([info["pid"]])
        api.set_stop_on_tool_call("default", False, self.home)
        api.set_idle_suspend("default", 90, self.home)
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertEqual(config["models"]["qwen3.8-27b-q4_k_m"]["pressure_suspend"],
                         {"client_tool_idle_seconds": 90})
        self.assertNotIn("pressure_suspend", config["models"]["alpha"])
        gateway.stop([info["pid"]])
        api.set_idle_suspend("default", 0, self.home)
        api.set_stop_on_every_turn("default", True, self.home)
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertEqual(config["models"]["qwen3.8-27b-q4_k_m"]["pressure_suspend"],
                         {"client_tool_stop_on_every_turn": True})
        self.assertNotIn("pressure_suspend", config["models"]["alpha"])
        gateway.stop([info["pid"]])
        api.set_stop_on_every_turn("default", False, self.home)

    @unittest.skipUnless(sys.platform == "darwin", "macOS preload variables")
    def test_proteus_preload_reaches_the_gateway_tree_but_not_the_proxy(self):
        library = settings.proteus_path(self.moirai)
        library.parent.mkdir(parents=True, exist_ok=True)
        library.symlink_to("/usr/lib/libffi-trampolines.dylib")
        api.set_allocator("default", "proteus", self.home)
        info = self.start(proxy_port=free_port())
        self.assertIn("allocator=%s" % library, Path(info["log"]).read_text())
        self.assertNotIn("allocator=%s" % library, Path(info["proxy"]["log"]).read_text())
        gateway.stop([info["proxy"]["pid"]])
        gateway.stop([info["pid"]])
        library.unlink()
        with self.assertRaisesRegex(settings.SettingsError, "Proteus is selected"):
            self.start()
        api.set_allocator("default", "system", self.home)

    def test_refusals_leave_nothing_running(self):
        with self.assertRaisesRegex(gateway.GatewayError, "not installed here"):
            self.start(model="gamma")
        with mock.patch.dict(os.environ, {"STUB_BAD_CONFIG": "1"}):
            with self.assertRaisesRegex(gateway.GatewayError, "missing or non-executable"):
                self.start()
        with mock.patch.dict(os.environ, {"STUB_CRASH": "1"}):
            with self.assertRaisesRegex(gateway.GatewayError, "stopped at once.*boom"):
                self.start()
        self.assertEqual(self.started, [])

    def test_a_second_start_is_refused_while_one_runs(self):
        with mock.patch.object(api, "gateways", return_value=[{"pid": 7, "socket": "/s", "target": "unix:/s"}]):
            with self.assertRaisesRegex(gateway.GatewayError, "already runs"):
                self.start()
            with mock.patch.object(gateway, "stop", return_value={"stopped": [7], "running": []}) as stopped:
                self.assertEqual(api.stop_gateway("default", home=self.home)["stopped"], [7])
                stopped.assert_called_once_with([7], force=False)
        with mock.patch.object(api, "gateways", return_value=[]):
            with self.assertRaisesRegex(gateway.GatewayError, "no gateway is running"):
                api.stop_gateway("default", home=self.home)

    def test_a_gateway_that_ignores_sigterm_needs_force(self):
        with mock.patch.dict(os.environ, {"STUB_IGNORE_TERM": "1"}):
            info = self.start()
        result = gateway.stop([info["pid"]], timeout=1.0)
        self.assertEqual(result["running"], [info["pid"]])
        result = gateway.stop([info["pid"]], timeout=1.0, force=True)
        self.assertEqual(result, {"stopped": [info["pid"]], "running": []})

    def test_force_stops_the_gateway_process_group(self):
        child_file = self.home / "gateway-child.pid"
        with mock.patch.dict(os.environ, {
            "STUB_IGNORE_TERM": "1",
            "STUB_CHILD_PID": str(child_file),
        }):
            info = self.start()
        child = int(child_file.read_text())
        result = gateway.stop([info["pid"]], timeout=0.5, force=True)
        self.assertEqual(result, {"stopped": [info["pid"]], "running": []})
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            time.sleep(.05)
        else:
            os.kill(child, signal.SIGKILL)
            self.fail("the gateway's child survived --force")

    def test_only_an_attached_sandbox_can_run_one(self):
        make_installation(self.root / "box", ("m",))
        registry.attach(self.root / "box", "box")
        registry.detach("box")
        with self.assertRaisesRegex(registry.RegistryError, "detached"):
            api.start_gateway("box", home=self.home)


class ProxyTest(GatewayCase):
    def stop(self, info, *argv):
        """Stops what `info` started. A stub gateway is a script, which the process list does not know as a gateway."""
        with mock.patch.object(api, "gateways", return_value=[{"pid": info["pid"], "socket": info["socket"], "target": "unix:" + info["socket"]}]):
            return api.stop_gateway("default", home=self.home) if not argv else self.run_cli("stop", "default")

    def test_a_proxy_starts_beside_the_gateway_on_the_port_asked_for_and_stops_with_it(self):
        proxy = free_port()
        info = self.start(proxy_port=proxy)
        self.assertTrue(info["ready"])
        self.assertEqual((info["proxy"]["port"], info["proxy"]["ready"], info["proxy_error"]), (proxy, True, None))
        self.assertTrue(self.reachable(proxy))
        log = Path(info["proxy"]["log"]).read_text()
        self.assertIn("--socket %s" % info["socket"], log, "in front of the gateway's native socket")
        self.assertIn("--port %d" % proxy, log)
        self.assertIn("--reasoning field", log,
                      "OpenAI clients get reasoning as a field instead of a literal </think> tag")
        self.assertEqual(Path(info["proxy"]["log"]).name, "default.proxy.log")
        self.assertEqual([item["pid"] for item in api.proxies("default", self.home)], [info["proxy"]["pid"]])
        result = self.stop(info)
        self.assertEqual(sorted(result["stopped"]), sorted([info["pid"], info["proxy"]["pid"]]))
        self.assertEqual(result["running"], [])
        self.assertFalse(self.reachable(proxy) or self.answers(info))

    def test_the_port_is_8888_until_one_is_saved_and_zero_is_the_choice_of_none(self):
        self.assertEqual(settings.DEFAULT_PROXY_PORT, 8888)
        (settings.toml_path("default")).unlink(missing_ok=True)
        self.assertEqual(api.settings_view("default", self.home)["proxy_port"], 8888)
        self.assertEqual(api.set_proxy_port("default", 0, self.home), 0)
        self.assertEqual(api.settings_view("default", self.home)["proxy_port"], 0)
        self.assertEqual(api.set_proxy_port("default", 9000, self.home), 9000)
        self.assertEqual(api.settings_view("default", self.home)["proxy_port"], 9000)
        with self.assertRaisesRegex(Exception, "from 1 to 65535"):
            api.set_proxy_port("default", 70000, self.home)

    def test_the_saved_port_is_used_unless_the_start_says_otherwise(self):
        saved = free_port()
        api.set_proxy_port("default", saved, self.home)
        info = self.start()
        self.assertEqual(info["proxy"]["port"], saved)
        self.stop(info)
        info = self.start(proxy_port=0)
        self.assertIsNone(info["proxy"], "--no-proxy beats what is saved")
        self.stop(info)
        self.assertEqual(api.set_proxy_port("default", 0, self.home), 0)
        self.assertIsNone(self.start()["proxy"])

    def test_a_proxy_that_was_asked_for_must_be_possible_and_one_that_is_only_saved_may_not_be(self):
        taken = socket.socket()
        taken.bind(("127.0.0.1", 0))
        self.addCleanup(taken.close)
        busy = taken.getsockname()[1]
        for options, message in (({"proxy_port": busy}, "is in use"), ({"proxy_port": 70000}, "from 1 to 65535")):
            with self.subTest(options=options), self.assertRaisesRegex(gateway.GatewayError, message):
                self.start(**options)
        self.assertEqual(api.gateways("default", self.home), [], "nothing was left running")
        self.proxy_program.unlink()
        with self.assertRaisesRegex(gateway.GatewayError, "the proxy is not installed"):
            self.start(proxy_port=free_port())
        self.proxy_program.write_text(PROXY_STUB)
        self.proxy_program.chmod(0o755)
        api.set_proxy_port("default", busy, self.home)    # saved, and in use: the gateway starts without it
        info = self.start()
        self.assertTrue(info["ready"])
        self.assertIsNone(info["proxy"])
        self.assertIn("is in use", info["proxy_error"])

    def test_a_proxy_that_stops_at_once_is_reported_and_leaves_the_gateway_running(self):
        with mock.patch.dict(os.environ, {"STUB_PROXY_CRASH": "1"}):
            info = self.start(proxy_port=free_port())
        self.assertTrue(info["ready"])
        self.assertIsNone(info["proxy"])
        self.assertIn("the proxy stopped at once (exit 3)", info["proxy_error"])

    def test_the_command_line_saves_a_port_starts_with_it_and_lists_it(self):
        proxy = free_port()
        code, out = self.run_cli("proxy", "default", str(proxy))
        self.assertEqual(code, 0)
        self.assertIn("port %d" % proxy, out)
        code, out = self.run_cli("settings", "default")
        self.assertIn("OpenAI proxy beside the gateway: on port %d" % proxy, out)
        code, out = self.run_cli("start", "default", "--json")
        info = json.loads(out)
        self.started += [info["pid"], info["proxy"]["pid"]]
        self.assertEqual((code, info["proxy"]["port"]), (0, proxy))
        code, out = self.run_cli("proxies", "default", "--json")
        self.assertEqual([item["port"] for item in json.loads(out)], [proxy])
        code, out = self.stop(info, "cli")
        self.assertEqual(code, 0)
        self.assertEqual(out.count(str(info["proxy"]["pid"])), 1, out)
        code, out = self.run_cli("proxy", "default", "off")
        self.assertIn("no proxy", out)
        code, out = self.run_cli("proxies", "default")
        self.assertIn("no proxy is running", out)


class KindTest(unittest.TestCase):
    def test_a_proxy_is_known_by_its_command_line(self):
        from dashboard import procs
        for command in ("/h/.moirai/bin/moirai-proxy --port 8081",
                        "/usr/bin/python3 /h/.moirai/lib/moirai-proxy/moirai_proxy_main.py --port 8081",
                        "/usr/bin/python3 -m moirai.proxy --socket /s --port 8081",
                        "python3.12 -m moirai_proxy.proxy --port 1"):
            self.assertEqual(procs.kind_of(command), "proxy", command)
        self.assertEqual(procs.kind_of("/usr/bin/python3 -m moirai --config c.json"), "gateway")
        self.assertEqual(procs.kind_of("/usr/bin/python3 -m http.server"), "")


class LogTest(GatewayCase):
    def test_tail_and_trimming(self):
        self.assertEqual(api.gateway_log("default", 5, self.home), "")
        path = gateway.log_path("default")
        path.parent.mkdir(parents=True)
        path.write_text("".join("line %d\n" % n for n in range(100)))
        self.assertEqual(api.gateway_log("default", 3, self.home), "line 97\nline 98\nline 99\n")
        path.write_bytes(b"x" * 80 + b"\n" + (b"y" * 99 + b"\n") * (gateway.MAX_LOG_BYTES // 100 + 1))
        descriptor, _ = gateway._open_log("default")
        os.close(descriptor)
        self.assertLessEqual(path.stat().st_size, gateway.KEEP_LOG_BYTES)
        self.assertTrue(path.read_bytes().startswith(b"y"))      # trimmed at a line boundary


class CommandLineTest(GatewayCase):
    def test_start_log_models_and_stop(self):
        code, out = self.run_cli("gateway-models", "default")
        self.assertEqual((code, out), (0, "alpha  (default)\nbeta\n"))
        code, out = self.run_cli("gateway-models", "default", "--json")
        self.assertNotIn("port", json.loads(out))
        code, out = self.run_cli("start", "default", "--json")
        info = json.loads(out)
        self.started.append(info["pid"])
        self.assertEqual((code, info["ready"], info["socket"]), (0, True, str(self.moirai / "run" / "moirai.sock")))
        code, out = self.run_cli("log", "default", "--lines", "2")
        self.assertIn("stub gateway", out)
        with mock.patch.object(api, "gateways", return_value=[{"pid": info["pid"], "socket": info["socket"],
                                                              "target": "unix:" + info["socket"]}]):
            code, out = self.run_cli("stop", "default")
        self.assertEqual((code, out), (0, "stopped pid %d\n" % info["pid"]))
        code, _ = self.run_cli("stop", "default")
        self.assertEqual(code, 1)


class TuiTest(GatewayCase):
    def state(self):
        state = tui.State(self.home)
        state.scan = {"installations": [{"name": "default", "state": "default"}]}
        state.refresh = lambda force=False: None
        return state

    def test_u_starts_and_h_stops(self):
        state, screen = self.state(), mock.MagicMock()
        screen.getmaxyx.return_value = (24, 100)
        answers = iter(["beta"])
        with mock.patch.object(tui, "_prompt", lambda screen, label, default="": next(answers) or default):
            tui._act(state, screen, ord("u"))
        self.assertIn("gateway ready on socket %s" % (self.moirai / "run" / "moirai.sock"), state.message)
        pid = int(state.message.split("pid ")[1].split(")")[0])
        self.started.append(pid)
        running = [{"pid": pid, "socket": "/s", "target": "unix:/s"}]
        with mock.patch.object(api, "gateways", return_value=running), mock.patch.object(tui, "_confirm", return_value=True):
            tui._act(state, screen, ord("h"))
        self.assertEqual(state.message, "stopped the gateway")
        with mock.patch.object(api, "gateways", return_value=[]):
            tui._act(state, screen, ord("h"))
        self.assertIn("no gateway is running", state.message)


if __name__ == "__main__":
    unittest.main()
