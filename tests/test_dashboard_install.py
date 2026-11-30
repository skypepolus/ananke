import io
import json
import os
from pathlib import Path
import signal
import stat
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from dashboard import api, cli, install  # noqa: E402
from test_dashboard import HomeCase  # noqa: E402

STUB = '''#!/usr/bin/env python3
import json, os, signal, sys, time
marker = sys.argv[1]
def emit(**event):
    print(json.dumps(event), flush=True)
def stopped(number, frame):
    open(marker, "w").write("cleaned")    # what the installer does on SIGTERM: remove its partial files
    sys.exit(143)
signal.signal(signal.SIGTERM, stopped)
mode = sys.argv[2]
emit(event="plan", phases=["metadata", "weights", "quantize"])
emit(event="phase", phase="metadata", message="Downloading metadata")
print("converter noise that is not an event", flush=True)
emit(event="phase", phase="weights", message="Streaming")
for step in range(1, 5):
    emit(event="progress", label="tensor %d/4 x" % step, current=step, total=4)
    if mode == "hang" and step == 2:
        open(marker + ".started", "w").write("1")
        time.sleep(60)
if mode == "fail":
    emit(event="error", message="the connection dropped")
    sys.stderr.write("aot-install: the connection dropped\\n")
    sys.exit(1)
emit(event="phase", phase="quantize", message="Making the Q4_K_M weights")
emit(event="heartbeat", phase="quantize", seconds=4)
emit(event="done")
'''


class JobTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.stub = Path(self.directory.name) / "stub.py"
        self.stub.write_text(STUB)
        self.marker = str(Path(self.directory.name) / "marker")

    def job(self, mode):
        job = install.InstallJob([sys.executable, str(self.stub), self.marker, mode])
        job.start()
        return job

    def test_a_good_install_moves_through_its_phases(self):
        job = self.job("ok")
        job.join(timeout=20)
        state = job.state()
        self.assertTrue(state["finished"])
        self.assertEqual((state["error"], state["phase"], state["step"], state["steps"]), ("", "quantize", 3, 3))
        self.assertEqual(state["overall"], 1.0)
        self.assertEqual(install.describe(state), "done")
        self.assertEqual(state["seconds"], 4)

    def test_the_state_in_the_middle(self):
        job = install.InstallJob([sys.executable, str(self.stub), self.marker, "hang"])
        job.start()
        deadline = time.time() + 20
        while not os.path.exists(self.marker + ".started") and time.time() < deadline:
            time.sleep(0.05)
        time.sleep(0.2)
        state = job.state()
        self.assertEqual((state["phase"], state["step"], state["steps"]), ("weights", 2, 3))
        self.assertEqual((state["current"], state["total"], state["label"]), (2, 4, "tensor 2/4 x"))
        self.assertAlmostEqual(state["fraction"], 0.5)
        # weights are the biggest share: past the metadata and half of the weights, but nowhere near done
        self.assertGreater(state["overall"], 0.3)
        self.assertLess(state["overall"], 0.6)
        self.assertEqual(install.describe(state), "streaming FP16 weights (2/3): 50% tensor 2/4 x")
        job.cancel()
        job.join(timeout=20)

    def test_a_failure_carries_its_message(self):
        job = self.job("fail")
        job.join(timeout=20)
        state = job.state()
        self.assertEqual(state["error"], "the connection dropped")
        self.assertFalse(state["finished"])
        self.assertEqual(install.describe(state), "failed: the connection dropped")
        self.assertIn("connection dropped", " ".join(state["log"]))

    def test_cancel_lets_the_installer_clean_up(self):
        job = self.job("hang")
        deadline = time.time() + 20
        while not os.path.exists(self.marker + ".started") and time.time() < deadline:
            time.sleep(0.05)
        job.cancel()
        job.join(timeout=20)
        self.assertFalse(job.is_alive())
        self.assertEqual(Path(self.marker).read_text(), "cleaned")
        state = job.state()
        self.assertTrue(state["cancelled"])
        self.assertEqual(state["error"], "")
        self.assertEqual(install.describe(state), "cancelled")

    def test_a_program_that_cannot_start(self):
        job = install.InstallJob([str(Path(self.directory.name) / "missing")])
        job.start()
        job.join(timeout=5)
        self.assertIn("cannot start", job.state()["error"])


class CommandTest(unittest.TestCase):
    def test_the_license_must_be_the_models_own(self):
        with self.assertRaisesRegex(install.InstallError, "has not been accepted"):
            install.command("qwen3.8-27b", "/p", ["fp16"], None)
        with self.assertRaisesRegex(install.InstallError, "for mit"):
            install.command("qwen3.8-27b", "/p", ["fp16"], "mit")
        with self.assertRaisesRegex(install.InstallError, "unknown model"):
            install.command("nope", "/p", [], "mit")
        arguments = install.command("qwen3.8-27b", "/p", ["fp16", "q4_k_m"], "apache-2.0", "/q", True)
        self.assertEqual(arguments[2:], ["qwen3.8-27b", "--prefix", "/p", "--accept-license", "apache-2.0",
                                         "--progress-json", "--precision", "fp16", "--precision", "q4_k_m",
                                         "--quantizer", "/q", "--force"])

    def test_the_catalog_says_what_is_installed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            family = root / "bin" / "qwen3.5-27b"
            (family / "q4_k_m").mkdir(parents=True)
            (family / "q4_k_m" / "qwen3_5_weights_aot.bin").write_bytes(b"x")
            manifest = root / "models" / "granite-4.0-h-small"
            manifest.mkdir(parents=True)
            (manifest / "aot-manifest.json").write_text(json.dumps({"precision": "q8_0"}))
            (root / "weights").mkdir()
            (root / "weights" / "mamba-codestral-7b-fp16.aot").write_bytes(b"x")
            (root / "weights" / "mamba-codestral-7b-q8_0.aot").write_bytes(b"x")
            found = {item["name"]: item for item in install.catalog(root)}
        self.assertEqual(found["mamba-codestral-7b"]["installed"], ["fp16", "q8_0"])
        self.assertEqual(found["qwen3.5-27b"]["installed"], ["q4_k_m"])
        self.assertEqual(found["qwen3.8-27b"]["installed"], [])
        self.assertEqual(found["granite-4.0-h-small"]["installed"], ["q8_0"])
        self.assertEqual(found["qwen3.8-27b"]["precisions"], ["fp16", "q4_k_m"])
        self.assertEqual(found["qwen3.8-27b"]["license_url"], "https://www.apache.org/licenses/LICENSE-2.0")
        self.assertGreater(found["qwen3.8-27b"]["sizes"]["download"], 50 * 10 ** 9)
        self.assertEqual(len(found), len(install.installer_module().MODELS)
                         + len(install.installer_module().SHARDED_MODELS)
                         + len(install.installer_module().QWEN35_MODELS))


class CliInstallTest(HomeCase):
    def run_cli(self, *args, stdin=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err):
            if stdin is None:
                code = cli.main(list(args))
            else:
                with mock.patch("sys.stdin", io.StringIO(stdin)), mock.patch("builtins.input", return_value=stdin):
                    code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def stub_job(self, mode):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        stub = Path(directory.name) / "stub.py"
        stub.write_text(STUB)
        job = install.InstallJob([sys.executable, str(stub), str(Path(directory.name) / "m"), mode])
        job.start()
        return job

    def test_refused_without_the_license(self):
        code, _, err = self.run_cli("install", "default", "qwen3.8-27b")
        self.assertEqual(code, 1)
        self.assertIn("--accept-license apache-2.0", err)

    def test_it_asks_on_a_terminal_and_only_a_yes_counts(self):
        out, err = io.StringIO(), io.StringIO()
        fake_stdin = mock.Mock()
        fake_stdin.isatty.return_value = True
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err), mock.patch("sys.stdin", fake_stdin), \
                mock.patch("builtins.input", return_value="n"), \
                mock.patch.object(api, "start_install") as start:
            code = cli.main(["install", "default", "qwen3.8-27b"])
        self.assertEqual(code, 1)
        start.assert_not_called()
        self.assertIn("license was not accepted", err.getvalue())
        self.assertIn("https://www.apache.org/licenses/LICENSE-2.0", out.getvalue())
        with mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()), \
                mock.patch("sys.stdin", fake_stdin), mock.patch("builtins.input", return_value="y"), \
                mock.patch.object(api, "start_install", return_value=self.stub_job("ok")) as start:
            self.assertEqual(cli.main(["install", "default", "qwen3.8-27b"]), 0)
        self.assertEqual(start.call_args.args[3], "apache-2.0")

    def test_a_good_install_and_a_failed_one(self):
        with mock.patch.object(api, "start_install", return_value=self.stub_job("ok")) as start:
            code, out, _ = self.run_cli("install", "default", "qwen3.8-27b", "--accept-license", "apache-2.0",
                                        "--precision", "fp16", "--json")
        self.assertEqual(code, 0)
        last = json.loads(out.splitlines()[-1])
        self.assertTrue(last["finished"])
        self.assertEqual(start.call_args.args[:4], ("default", "qwen3.8-27b", ["fp16"], "apache-2.0"))
        with mock.patch.object(api, "start_install", return_value=self.stub_job("fail")):
            code, out, err = self.run_cli("install", "default", "qwen3.8-27b", "--accept-license", "apache-2.0")
        self.assertEqual(code, 1)
        self.assertIn("the connection dropped", err)

    def test_interrupt_cancels_the_job(self):
        job = self.stub_job("hang")
        real_sleep = time.sleep

        def sleeper(seconds):
            real_sleep(0.3)
            if os.path.exists(str(Path(job.arguments[2]).parent / "m.started")):
                raise KeyboardInterrupt

        with mock.patch.object(api, "start_install", return_value=job), mock.patch("time.sleep", sleeper):
            code, _, err = self.run_cli("install", "default", "qwen3.8-27b", "--accept-license", "apache-2.0")
        self.assertEqual(code, 130)
        self.assertIn("cancelled", err)
        self.assertTrue(job.state()["cancelled"])
        self.assertEqual((Path(job.arguments[2]).parent / "m").read_text(), "cleaned")

    def test_models_lists_what_is_installed(self):
        code, out, _ = self.run_cli("models", "default", "--json")
        self.assertEqual(code, 0)
        names = [item["name"] for item in json.loads(out)]
        self.assertIn("qwen3.8-27b", names)
        self.assertIn("granite-4.0-h-small", names)
        code, out, _ = self.run_cli("models", "nope")
        self.assertEqual(code, 1)


class TuiModelsTest(HomeCase):
    def state(self):
        from dashboard import tui
        state = tui.State(self.root)
        state.scan = {"installations": [{
            "name": "default", "state": "default", "path": "/m", "cloned_from": "",
            "settings": {"prompt": False, "managed": False, "builtin_mcp": [], "tool_calls": False},
            "moirae": None, "moirai": None}]}
        state.models = install.catalog(self.root)
        state.view = "models"
        return tui, state

    def text(self, tui, state, width=110, height=30):
        return "\n".join(t for t, _ in tui.render(state, width, height))

    def test_the_list_shows_license_and_sizes(self):
        tui, state = self.state()
        text = self.text(tui, state)
        self.assertIn("Models for default", text)
        self.assertIn("qwen3.8-27b", text)
        self.assertIn("56 GB", text)
        self.assertIn("license apache-2.0: https://www.apache.org/licenses/LICENSE-2.0", text)
        self.assertIn("never stored", text)
        self.assertEqual(len(tui.render(state, 110, 30)), 30)
        self.assertTrue(all(len(t) <= 110 for t, _ in tui.render(state, 110, 30)))

    def test_the_installing_state_is_drawn_on_both_screens(self):
        tui, state = self.state()
        job = mock.Mock()
        job.state.return_value = dict(install.InstallJob([]).state(), phase="weights", phase_name="streaming FP16 weights",
                                      step=3, steps=5, current=288, total=707, label="tensor 288/707 x",
                                      fraction=0.4, overall=0.35)
        state.job, state.job_model, state.job_target = job, "qwen3.8-27b", "default"
        for view in ("models", "main"):
            state.view = view
            text = self.text(tui, state)
            self.assertIn("installing qwen3.8-27b into default", text)
            self.assertIn("35%", text)
            self.assertIn("streaming FP16 weights (3/5): 40% tensor 288/707 x", text)

    def test_install_asks_for_the_precision_and_the_license(self):
        tui, state = self.state()
        state.model = [m["name"] for m in state.models].index("qwen3.8-27b")
        with mock.patch.object(tui, "_prompt", return_value="3"), mock.patch.object(tui, "_confirm", return_value=False), \
                mock.patch.object(api, "start_install") as start:
            tui._install_selected(state, mock.Mock())
        start.assert_not_called()
        self.assertIn("not accepted", state.message)
        job = mock.Mock()
        with mock.patch.object(tui, "_prompt", return_value="3"), mock.patch.object(tui, "_confirm", return_value=True), \
                mock.patch.object(api, "start_install", return_value=job) as start:
            tui._install_selected(state, mock.Mock())
        self.assertEqual(start.call_args.args[:4], ("default", "qwen3.8-27b", ["fp16", "q4_k_m"], "apache-2.0"))
        self.assertIs(state.job, job)
        with mock.patch.object(tui, "_prompt", return_value="1"), mock.patch.object(api, "start_install") as start:
            tui._install_selected(state, mock.Mock())    # one install at a time
        start.assert_not_called()
        self.assertIn("is being installed", state.message)

    def test_a_finished_job_is_reported_and_the_lists_reread(self):
        tui, state = self.state()
        job = mock.Mock()
        job.is_alive.return_value = False
        job.state.return_value = {"error": "", "cancelled": False}
        state.job, state.job_model, state.job_target = job, "qwen3.8-27b", "default"
        with mock.patch.object(state, "read_scan") as scan, mock.patch.object(state, "read_models") as models:
            state.poll_job()
        self.assertEqual(state.message, "installed qwen3.8-27b into default")
        self.assertIsNone(state.job)
        scan.assert_called_once()
        models.assert_called_once()
        state.job = job
        job.state.return_value = {"error": "the connection dropped", "cancelled": False}
        with mock.patch.object(state, "read_scan"), mock.patch.object(state, "read_models"):
            state.poll_job()
        self.assertEqual(state.message, "! install of qwen3.8-27b failed: the connection dropped")

    def test_closing_cancels_a_running_install(self):
        tui, state = self.state()
        job = mock.Mock()
        job.is_alive.return_value = True
        state.job = job
        state.close()
        job.cancel.assert_called_once()
        job.join.assert_called_once()


if __name__ == "__main__":
    unittest.main()
