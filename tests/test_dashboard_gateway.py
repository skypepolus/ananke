import io
import json
import os
from pathlib import Path
import signal
import socket
import stat
import sys
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, gateway, registry, settings, tui  # noqa: E402
from test_dashboard import HomeCase, make_installation  # noqa: E402

STUB = '''#!%s
import json, os, signal, sys, http.server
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
print("stub gateway, MOIRAI_PATH=%%s, catalog=%%s, config=%%s" %% (
    os.environ.get("MOIRAI_PATH"), os.environ.get("ANANKE_CHAT_TEMPLATES"), value("--config")), flush=True)
if os.environ.get("STUB_CRASH"):
    print("boom", flush=True)
    sys.exit(3)
if os.environ.get("STUB_IGNORE_TERM"):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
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
        options.setdefault("port", free_port())
        info = api.start_gateway("default", home=self.home, **options)
        self.started.append(info["pid"])
        return info

    def reachable(self, port):
        return gateway._healthy("127.0.0.1", port)


class StartStopTest(GatewayCase):
    def test_models_come_from_discovery(self):
        found = api.gateway_models("default", self.home)
        self.assertEqual((found["default"], found["models"]), ("alpha", ["alpha", "beta"]))
        taken = socket.socket()
        taken.bind(("127.0.0.1", 0))
        self.addCleanup(taken.close)
        busy = taken.getsockname()[1]
        self.assertEqual(gateway.suggest_port(start=busy), busy + 1 if gateway.port_free("127.0.0.1", busy + 1)
                         else gateway.suggest_port(start=busy))
        self.assertNotEqual(gateway.suggest_port(start=busy), busy)
        with mock.patch.dict(os.environ, {"STUB_NO_MODELS": "1"}):
            with self.assertRaisesRegex(gateway.GatewayError, "no installed models"):
                api.gateway_models("default", self.home)
        (self.moirai / "bin" / "moirai").unlink()
        with self.assertRaisesRegex(gateway.GatewayError, "make -C moirai install"):
            api.gateway_models("default", self.home)

    def test_start_runs_a_detached_gateway_with_the_installations_settings_then_stops_it(self):
        info = self.start(model="beta")
        self.assertTrue(info["ready"])
        self.assertTrue(self.reachable(info["port"]))
        config = json.loads(Path(info["config"]).read_text())
        self.assertEqual(config["default_model"], "beta")
        self.assertEqual(stat.S_IMODE(Path(info["config"]).stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(Path(info["config"]).parent.stat().st_mode), 0o700)
        log = Path(info["log"]).read_text()
        self.assertIn("--port %d" % info["port"], log)
        self.assertIn("MOIRAI_PATH=%s" % self.moirai, log)      # the environment of the installation
        self.assertEqual(info["socket"], str(self.moirai / "run" / "moirai.sock"))
        self.assertIn("--socket", log.split("--port %d" % info["port"], 1)[1].split("\n", 1)[0])    # the native socket too
        self.assertIn("catalog=%s" % (Path(__file__).resolve().parents[1] / "chat_templates.json"), log)    # found from any directory
        self.assertEqual(stat.S_IMODE(Path(info["log"]).stat().st_mode), 0o600)
        self.assertEqual(os.getsid(info["pid"]), info["pid"])    # its own session: it outlives the dashboard
        result = gateway.stop([info["pid"]])
        self.assertEqual(result, {"stopped": [info["pid"]], "running": []})
        self.assertFalse(self.reachable(info["port"]))

    def test_the_native_socket_is_the_default_one_unless_it_cannot_be_or_the_configuration_names_one(self):
        config = Path(self.moirai) / "c.json"
        config.write_text("{}")
        self.assertEqual(gateway._socket_for("/m/.moirai", config), "/m/.moirai/run/moirai.sock")
        self.assertIsNone(gateway._socket_for("/m/" + "d" * 100, config), "a path the engines could not bind")
        config.write_text(json.dumps({"socket": "/elsewhere/g.sock"}))
        self.assertIsNone(gateway._socket_for("/m/.moirai", config))

    @mock.patch.dict(os.environ, {"STUB_QWEN": "1"})
    def test_the_configuration_carries_the_idle_suspend_for_qwen_models_only(self):
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertEqual(config["models"]["qwen3.8-27b-q4_k_m"]["pressure_suspend"],
                         {"client_tool_idle_seconds": settings.DEFAULT_IDLE_SUSPEND})    # on unless turned off
        self.assertNotIn("pressure_suspend", config["models"]["alpha"])
        gateway.stop([info["pid"]])
        api.set_idle_suspend("default", 0, self.home)
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertNotIn("pressure_suspend", config["models"]["qwen3.8-27b-q4_k_m"])
        gateway.stop([info["pid"]])
        api.set_idle_suspend("default", 90, self.home)
        info = self.start()
        config = json.loads(Path(info["config"]).read_text())
        self.assertEqual(config["models"]["qwen3.8-27b-q4_k_m"]["pressure_suspend"], {"client_tool_idle_seconds": 90})
        self.assertNotIn("pressure_suspend", config["models"]["alpha"])

    def test_refusals_leave_nothing_running(self):
        with self.assertRaisesRegex(gateway.GatewayError, "not installed here"):
            self.start(model="gamma")
        with self.assertRaisesRegex(gateway.GatewayError, "1 to 65535"):
            self.start(port=70000)
        taken = socket.socket()
        taken.bind(("127.0.0.1", 0))
        self.addCleanup(taken.close)
        with self.assertRaisesRegex(gateway.GatewayError, "in use"):
            self.start(port=taken.getsockname()[1])
        with mock.patch.dict(os.environ, {"STUB_BAD_CONFIG": "1"}):
            with self.assertRaisesRegex(gateway.GatewayError, "missing or non-executable"):
                self.start()
        with mock.patch.dict(os.environ, {"STUB_CRASH": "1"}):
            with self.assertRaisesRegex(gateway.GatewayError, "stopped at once.*boom"):
                self.start()
        self.assertEqual(self.started, [])

    def test_a_second_start_is_refused_while_one_runs(self):
        with mock.patch.object(api, "gateways", return_value=[{"pid": 7, "url": "http://127.0.0.1:1"}]):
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

    def test_only_an_attached_sandbox_can_run_one(self):
        make_installation(self.root / "box", ("m",))
        registry.attach(self.root / "box", "box")
        registry.detach("box")
        with self.assertRaisesRegex(registry.RegistryError, "detached"):
            api.start_gateway("box", home=self.home)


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
    def run_cli(self, *argv):
        out = io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch.object(api, "default_install", lambda home=None: {
                "moirae": self.home / ".moirae", "moirai": self.moirai}):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def test_start_log_models_and_stop(self):
        code, out = self.run_cli("gateway-models", "default")
        self.assertEqual((code, out), (0, "alpha  (default)\nbeta\n"))
        code, out = self.run_cli("gateway-models", "default", "--json")
        self.assertGreaterEqual(json.loads(out)["port"], 8080)
        port = free_port()
        code, out = self.run_cli("start", "default", "--port", str(port), "--json")
        info = json.loads(out)
        self.started.append(info["pid"])
        self.assertEqual((code, info["ready"], info["url"]), (0, True, "http://127.0.0.1:%d" % port))
        code, out = self.run_cli("log", "default", "--lines", "2")
        self.assertIn("stub gateway", out)
        with mock.patch.object(api, "gateways", return_value=[{"pid": info["pid"], "url": info["url"]}]):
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
        answers = iter(["beta", str(free_port())])
        with mock.patch.object(tui, "_prompt", lambda screen, label, default="": next(answers) or default):
            tui._act(state, screen, ord("u"))
        self.assertIn("gateway ready at http://127.0.0.1:", state.message)
        pid = int(state.message.split("pid ")[1].split(")")[0])
        self.started.append(pid)
        running = [{"pid": pid, "url": "http://127.0.0.1:1"}]
        with mock.patch.object(api, "gateways", return_value=running), mock.patch.object(tui, "_confirm", return_value=True):
            tui._act(state, screen, ord("h"))
        self.assertEqual(state.message, "stopped the gateway")
        with mock.patch.object(api, "gateways", return_value=[]):
            tui._act(state, screen, ord("h"))
        self.assertIn("no gateway is running", state.message)


if __name__ == "__main__":
    unittest.main()
