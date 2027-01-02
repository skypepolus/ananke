import io
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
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

    def test_native_admin_job_streams_progress_and_cancels_cleanly(self):
        root = Path(self.directory.name)
        moirai = root / ".moirai"
        moirae = root / ".moirae"
        installer = moirai / "bin" / "ananke-aot-install"
        installer.parent.mkdir(parents=True)
        installer.write_text('''#!/usr/bin/env python3
import json, os, signal, sys, time
marker = os.environ["INSTALL_MARKER"]
def emit(**event):
    print(json.dumps(event), flush=True)
def stopped(number, frame):
    open(marker, "w").write("cleaned")
    raise SystemExit(143)
signal.signal(signal.SIGTERM, stopped)
emit(event="plan", phases=["metadata", "weights"])
emit(event="phase", phase="weights", message="Streaming")
emit(event="progress", label="tensor 1", current=1, total=2)
open(marker + ".started", "w").write("1")
time.sleep(60)
''')
        installer.chmod(0o755)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(root), MOIRAE_PATH=str(moirae),
                           MOIRAI_PATH=str(moirai), INSTALL_MARKER=self.marker,
                           INSTALL_MODE="hang")
        process = subprocess.Popen([admin, "install", "default", "qwen3.8-27b",
                                    "--accept-license", "apache-2.0", "--json"],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, env=environment, start_new_session=True)
        states = []
        deadline = time.time() + 20
        while not os.path.exists(self.marker + ".started") and time.time() < deadline:
            time.sleep(0.05)
        if process.poll() is not None:
            out, err = process.communicate()
            self.fail("native installer exited %d: stdout=%r stderr=%r" %
                      (process.returncode, out, err))
        self.assertTrue(os.path.exists(self.marker + ".started"))
        os.killpg(process.pid, signal.SIGTERM)
        out, err = process.communicate(timeout=20)
        states += [json.loads(line) for line in out.splitlines() if line]
        self.assertEqual(process.returncode, 130)
        self.assertTrue(states[-1]["cancelled"])
        self.assertEqual(Path(self.marker).read_text(), "cleaned")

    def test_native_admin_job_completes_with_final_json_state(self):
        root = Path(self.directory.name)
        moirai, moirae = root / ".moirai", root / ".moirae"
        installer = moirai / "bin" / "ananke-aot-install"
        installer.parent.mkdir(parents=True)
        installer.write_text('''#!/bin/sh
printf '%s\\n' '{"event":"plan","phases":["metadata","finish"]}'
printf '%s\\n' '{"event":"phase","phase":"finish","message":"Finishing"}'
printf '%s\\n' '{"event":"done"}'
''')
        installer.chmod(0o755)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(root), MOIRAE_PATH=str(moirae),
                           MOIRAI_PATH=str(moirai))
        completed = subprocess.run([admin, "install", "default", "all-MiniLM-L6-v2",
                                    "--accept-license", "apache-2.0", "--json"],
                                   env=environment, capture_output=True, text=True, check=True)
        states = [json.loads(line) for line in completed.stdout.splitlines()]
        self.assertTrue(states[-1]["finished"])
        self.assertEqual(states[-1]["overall"], 1.0)
        self.assertEqual(states[-1]["error"], "")

    def test_native_catalog_and_preflight_match_supported_python_entries(self):
        root = Path(self.directory.name)
        moirai, moirae = root / ".moirai", root / ".moirae"
        (moirae / "bin").mkdir(parents=True)
        native_installer = moirai / "bin" / "ananke-aot-install"
        native_installer.parent.mkdir(parents=True)
        native_installer.write_text("#!/bin/sh\nexit 0\n")
        native_installer.chmod(0o755)
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        environment = dict(os.environ, MYTH_OF_ER_HOME=str(root), MOIRAE_PATH=str(moirae),
                           MOIRAI_PATH=str(moirai))
        completed = subprocess.run([admin, "models", "default", "--json"], env=environment,
                                   capture_output=True, text=True, check=True)
        native = {item["name"]: item for item in json.loads(completed.stdout)}
        python = {item["name"]: item for item in install.catalog(moirae, moirai)
                  if item["name"] in (
                      "qwen3.8-27b", "qwen3.8-27b-512k-q4_k_m",
                      "qwen3.8-27b-512k-kivi8-g128-q4_k_m",
                      "granite-4.2-30b-512k-q4_k_m",
                      "granite-4.2-30b-512k-kivi8-g128-q4_k_m",
                      "muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b-kivi8-g128-q4_k",
                      "muse-glimmer-1.5-30b-w4a8-q4_k",
                      "all-MiniLM-L6-v2")}
        self.assertEqual(native, python)
        completed = subprocess.run([admin, "preflight", "default", "qwen3.8-27b",
                                    "--precision", "q4_k_m", "--json"],
                                   env=environment, capture_output=True, text=True, check=True)
        native = json.loads(completed.stdout)
        python = install.preflight(moirae, "qwen3.8-27b", ["q4_k_m"])
        self.assertEqual(native["disk"], python["disk"])
        self.assertEqual(native["memory"], python["memory"])
        completed = subprocess.run(
            [admin, "preflight", "default", "muse-glimmer-1.5-30b",
             "--precision", "q4_k", "--json"],
            env=environment, capture_output=True, text=True, check=True)
        native = json.loads(completed.stdout)
        python = install.preflight(
            moirae, "muse-glimmer-1.5-30b", ["q4_k"])
        self.assertEqual(native["disk"], python["disk"])
        self.assertEqual(native["memory"], python["memory"])
        for model in ("qwen3.8-27b-512k-q4_k_m", "qwen3.8-27b-512k-kivi8-g128-q4_k_m"):
            with self.subTest(model=model):
                completed = subprocess.run(
                    [admin, "preflight", "default", model, "--json"],
                    env=environment, capture_output=True, text=True, check=True)
                native = json.loads(completed.stdout)
                python = install.preflight(moirae, model, None)
                self.assertEqual(native["disk"], python["disk"])
                self.assertEqual(native["memory"], python["memory"])
        for model, reserve in (("granite-4.2-30b-512k-q4_k_m", 70),
                               ("granite-4.2-30b-512k-kivi8-g128-q4_k_m", 79)):
            with self.subTest(model=model):
                completed = subprocess.run(
                    [admin, "preflight", "default", model, "--json"],
                    env=environment, capture_output=True, text=True, check=True)
                native = json.loads(completed.stdout)
                python = install.preflight(moirae, model, None)
                self.assertEqual(native["disk"]["needed"], python["disk"]["needed"])
                self.assertEqual(native["memory"], python["memory"])
                self.assertEqual(native["memory"]["runs"]["q4_k_m"]["needed"],
                                 17717919744 + reserve * 1024 ** 3)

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

    def test_qwen38_command_can_use_the_native_installer(self):
        with tempfile.TemporaryDirectory() as directory:
            native = Path(directory) / "ananke-aot-install"
            native.write_bytes(b"x")
            native.chmod(0o755)
            arguments = install.command("qwen3.8-27b", "/p", ["q4_k_m"], "apache-2.0",
                                        native_installer=native)
            self.assertEqual(arguments, [str(native), "qwen3.8-27b", "--prefix", "/p",
                                         "--accept-license", "apache-2.0", "--progress-json",
                                         "--precision", "q4_k_m"])
            with self.assertRaisesRegex(install.InstallError, "supports only"):
                install.command("qwen3.5-27b", "/p", ["fp16"], "apache-2.0", native_installer=native)
            arguments = install.command("all-MiniLM-L6-v2", "/p", ["fp32"], "apache-2.0",
                                        native_installer=native)
            granite = install.command(
                "granite-4.2-30b-512k-q4_k_m", "/p", ["q4_k_m"],
                "apache-2.0", native_installer=native)
            qwen_512 = install.command(
                "qwen3.8-27b-512k-q4_k_m", "/p", ["q4_k_m"],
                "apache-2.0", native_installer=native)
            muse = install.command(
                "muse-glimmer-1.5-30b", "/p", ["q4_k"],
                "apache-2.0", native_installer=native)
        self.assertEqual(arguments, [str(native), "all-MiniLM-L6-v2", "--prefix", "/p",
                                     "--accept-license", "apache-2.0", "--progress-json",
                                     "--precision", "fp32"])
        self.assertEqual(granite, [
            str(native), "granite-4.2-30b-512k-q4_k_m", "--prefix", "/p",
            "--accept-license", "apache-2.0", "--progress-json",
            "--precision", "q4_k_m"])
        self.assertEqual(qwen_512, [
            str(native), "qwen3.8-27b-512k-q4_k_m", "--prefix", "/p",
            "--accept-license", "apache-2.0", "--progress-json",
            "--precision", "q4_k_m"])
        self.assertEqual(muse, [
            str(native), "muse-glimmer-1.5-30b", "--prefix", "/p",
            "--accept-license", "apache-2.0", "--progress-json",
            "--precision", "q4_k"])

    def test_preflight_compares_the_disk_and_memory_with_what_the_install_needs(self):
        installer = install.installer_module()
        sizes = installer.QWEN35_MODELS["qwen3.8-27b"]["sizes"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(installer, "_free_bytes", return_value=10 * 1024 ** 4), \
                    mock.patch.object(installer, "physical_memory", return_value=128 * 1024 ** 3):
                both = install.preflight(root, "qwen3.8-27b", ["fp16", "q4_k_m"])
            # Both requested files are streamed directly, alongside vision and the margin.
            self.assertEqual(both["disk"]["needed"],
                             sizes["fp16"] + sizes["q4_k_m"] + sizes["vision"] + installer.DISK_MARGIN)
            self.assertEqual((both["problems"], both["warnings"]), ([], []))
            self.assertEqual(both["memory"]["runs"]["q4_k_m"]["needed"], sizes["q4_k_m"] + installer.QWEN35_RUN_RESERVE)
            # Q4_K_M alone needs only its output and the margin.
            with mock.patch.object(installer, "_free_bytes", return_value=18 * 10 ** 9), \
                    mock.patch.object(installer, "physical_memory", return_value=16 * 1024 ** 3):
                short = install.preflight(root, "qwen3.8-27b", ["q4_k_m"])
            self.assertFalse(short["disk"]["ok"])
            self.assertIn("free disk", short["problems"][0])
            self.assertIn("can be installed but not run here", short["warnings"][0])   # 20 GiB on a 16 GiB Mac
            # What is installed needs nothing.
            family = root / "bin" / "qwen3.8-27b"
            for path in (family / "fp16" / installer.QWEN35_WEIGHTS, family / "q4_k_m" / installer.QWEN35_WEIGHTS,
                         family / installer.QWEN35_VISION, family / installer.QWEN35_VOCAB):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            with mock.patch.object(installer, "_free_bytes", return_value=1):
                self.assertEqual(install.preflight(root, "qwen3.8-27b", ["q4_k_m"])["problems"], [])
            # A model the installer sizes from the Hub when it starts is not estimated here.
            other = install.preflight(root, "granite-4.0-h-small", ["fp16"])
            self.assertIsNone(other["disk"]["needed"])
            with self.assertRaises(install.InstallError):
                install.preflight(root, "no-such-model")

    def test_an_install_that_does_not_fit_is_refused_before_anything_starts(self):
        installer = install.installer_module()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(installer, "_free_bytes", return_value=10 * 10 ** 9), \
                mock.patch.object(install, "InstallJob") as job:
            with self.assertRaises(install.InstallError) as refused:
                install.start("qwen3.8-27b", Path(directory), ["fp16"], "apache-2.0")
            self.assertIn("free disk", str(refused.exception))
            job.assert_not_called()

    def test_muse_upgrade_detects_same_size_stale_projector(self):
        name = "muse-glimmer-1.5-30b"
        installer = install.installer_module()
        spec = installer.MUSE_MODELS[name]
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        moirae = root / ".moirae"
        env = dict(os.environ, MYTH_OF_ER_HOME=str(root), MOIRAE_PATH=str(moirae),
                   MOIRAI_PATH=str(root / ".moirai"))
        admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
        family, model = moirae / "bin" / name, moirae / "models" / name
        (family / "q4_k").mkdir(parents=True)
        model.mkdir(parents=True)
        (family / "q4_k" / spec["weights_file"]).write_bytes(b"text")
        (family / spec["vocabulary_file"]).write_bytes(b"vocab")
        (family / spec["vision_file"]).write_bytes(b"vision")
        (model / spec["controls_file"]).write_bytes(b"controls")
        (model / spec["tokenizer_file"]).write_bytes(b'{"tiny":true}')
        cases = (
            ("0" * 64, spec["tokenizer_sha256"], [],
             spec["sizes"]["vision"] + len(b"vision")),
            (spec["vision_aot_sha256"], spec["tokenizer_sha256"], ["q4_k"], 0),
            (spec["vision_aot_sha256"], "0" * 64, [],
             spec["sizes"]["vocabulary"] + spec["sizes"]["controls"] +
             spec["sizes"]["tokenizer"] + len(b"vocab") +
             len(b"controls") + len(b'{"tiny":true}')),
        )
        for digest, tokenizer_digest, installed, outputs in cases:
            with self.subTest(digest=digest, tokenizer=tokenizer_digest):
                (model / "aot-manifest.json").write_text(json.dumps({
                    "repo_id": spec["repo_id"], "revision": spec["revision"],
                    "aot_sha256": "text", "vocab_sha256": "vocab", "controls_sha256": "controls",
                    "tokenizer_sha256": tokenizer_digest,
                    "vision_sha256": digest,
                }))
                catalog = json.loads(subprocess.check_output(
                    [admin, "models", "default", "--json"], env=env))
                for profile in (name, "muse-glimmer-1.5-30b-kivi8-g128-q4_k", "muse-glimmer-1.5-30b-w4a8-q4_k"):
                    self.assertEqual(next(item["installed"] for item in catalog if item["name"] == profile), installed)
                    self.assertEqual(install.find(moirae, profile)["installed"], installed)
                    native = json.loads(subprocess.check_output(
                        [admin, "preflight", "default", profile, "--precision", "q4_k", "--json"], env=env))
                    needed = outputs + (installer.DISK_MARGIN if outputs else 0)
                    self.assertEqual(native["disk"]["needed"], needed)
                    self.assertEqual(install.preflight(moirae, profile, ["q4_k"])["disk"]["needed"], needed)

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
            granite = root / "bin" / "granite-4.2" / "30b" / "q4_k_m"
            granite.mkdir(parents=True)
            (granite / "qwen_weights_aot.bin").write_bytes(b"x")
            muse = root / "bin" / "muse-glimmer-1.5-30b" / "q4_k"
            muse.mkdir(parents=True)
            (muse / "muse_glimmer_weights_aot.bin").write_bytes(b"x")
            (muse.parent / "muse_vocab_aot.bin").write_bytes(b"x")
            (muse.parent / "muse_glimmer_vision_aot.bin").write_bytes(b"x")
            controls = root / "models" / "muse-glimmer-1.5-30b"
            controls.mkdir(parents=True)
            (controls / "muse_tokens.c").write_text("tokens")
            spec = install.installer_module().MUSE_MODELS["muse-glimmer-1.5-30b"]
            (controls / spec["tokenizer_file"]).write_text("{}")
            (controls / "aot-manifest.json").write_text(json.dumps({
                "vision_sha256": spec["vision_aot_sha256"],
                "tokenizer_sha256": spec["tokenizer_sha256"]}))
            found = {item["name"]: item for item in install.catalog(root)}
        self.assertEqual(found["mamba-codestral-7b"]["installed"], ["fp16", "q8_0"])
        self.assertEqual(found["qwen3.5-27b"]["installed"], ["q4_k_m"])
        self.assertEqual(found["qwen3.8-27b"]["installed"], [])
        self.assertEqual(found["qwen3.8-27b-512k-q4_k_m"]["installed"], [])
        self.assertEqual(found["qwen3.8-27b-512k-q4_k_m"]["precisions"], ["q4_k_m"])
        self.assertEqual(found["granite-4.0-h-small"]["installed"], ["q8_0"])
        self.assertEqual(found["qwen3.8-27b"]["precisions"], ["fp16", "q4_k_m"])
        self.assertEqual(found["qwen3.8-27b"]["license_url"], "https://www.apache.org/licenses/LICENSE-2.0")
        self.assertEqual(found["granite-4.2-30b"]["installed"], ["q4_k_m"])
        self.assertEqual(found["granite-4.2-30b"]["precisions"],
                         ["fp16", "q8_0", "q4_k_m"])
        self.assertEqual(
            found["granite-4.2-30b-512k-q4_k_m"]["installed"],
            ["q4_k_m"])
        self.assertEqual(
            found["granite-4.2-30b-512k-q4_k_m"]["precisions"],
            ["q4_k_m"])
        kivi = found["granite-4.2-30b-512k-kivi8-g128-q4_k_m"]
        self.assertEqual(kivi["installed"], ["q4_k_m"])
        self.assertEqual(kivi["precisions"], ["q4_k_m"])
        self.assertFalse(kivi["runtime_available"])
        self.assertEqual(found["muse-glimmer-1.5-30b"]["installed"], ["q4_k"])
        self.assertEqual(found["muse-glimmer-1.5-30b"]["precisions"], ["q4_k"])
        self.assertFalse(found["muse-glimmer-1.5-30b"]["text_assets_only"])
        for profile in ("muse-glimmer-1.5-30b-kivi8-g128-q4_k", "muse-glimmer-1.5-30b-w4a8-q4_k"):
            self.assertEqual(found[profile]["installed"], ["q4_k"])
            self.assertFalse(found[profile]["runtime_available"])
        self.assertGreater(found["qwen3.8-27b"]["sizes"]["download"], 50 * 10 ** 9)
        # A Qwen model offers the embedder of history search until it is installed.
        self.assertEqual([c["name"] for c in found["qwen3.8-27b"]["companions"]], ["all-MiniLM-L6-v2"])
        self.assertNotIn("companions", found["granite-4.0-h-small"])
        (root / "models" / "all-MiniLM-L6-v2").mkdir(parents=True)
        (root / "models" / "all-MiniLM-L6-v2" / "aot-manifest.json").write_text(json.dumps({"precision": "fp32"}))
        again = {item["name"]: item for item in install.catalog(root)}
        self.assertEqual(again["qwen3.8-27b"]["companions"], [])
        self.assertEqual(len(found), len(install.installer_module().MODELS)
                         + len(install.installer_module().SHARDED_MODELS)
                         + len(install.installer_module().QWEN35_MODELS)
                         + len(install.installer_module().MUSE_MODELS))

    def test_granite_runtime_readiness_is_distinct_from_installed_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "bin/granite-4.2/30b/q4_k_m/qwen_weights_aot.bin"
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"x")
            kivi = "granite-4.2-30b-512k-kivi8-g128-q4_k_m"

            def entry():
                return next(item for item in install.catalog(root) if item["name"] == kivi)

            self.assertEqual(entry()["installed"], ["q4_k_m"])
            self.assertFalse(entry()["runtime_available"])
            profile = root / "bin/granite-4.2/30b-512k-kivi8-g128"
            for name in ("granite_session_create", "granite_input_frontend",
                         "granite_output_frontend", "granite_shutdown"):
                path = profile / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("#!/bin/sh\n")
                path.chmod(0o755)
            backend = profile / "q4_k_m"
            backend.mkdir(parents=True, exist_ok=True)
            executable = backend / "granite_backend"
            executable.write_text("#!/bin/sh\n")
            executable.chmod(0o755)
            (backend / "granite_kernels.metallib").write_bytes(b"x")
            self.assertTrue(entry()["runtime_available"])

    def test_qwen_kivi_requires_its_own_runtime_but_reuses_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = "qwen3.8-27b-512k-kivi8-g128-q4_k_m"
            weights = root / "bin/qwen3.8-27b/q4_k_m/qwen3_5_weights_aot.bin"
            weights.parent.mkdir(parents=True)
            weights.touch()
            runtime = root / "bin/qwen3.8-27b-512k-kivi8-g128/q4_k_m"
            runtime.mkdir(parents=True)
            for tool in ("qwen3_5_session_create", "qwen3_5_input_frontend", "qwen3_5_output_frontend",
                         "qwen3_5_shutdown", "qwen3_5_backend"):
                (runtime / tool).touch(mode=0o755)
            admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
            env = dict(os.environ, MOIRAE_PATH=str(root), MYTH_OF_ER_HOME=str(root))
            for ready in (False, True):
                if ready:
                    (runtime / "qwen3_5_kernels.metallib").touch()
                native = json.loads(subprocess.check_output([admin, "models", "default", "--json"], env=env))
                for entries in (native, install.catalog(root)):
                    entry = next(item for item in entries if item["name"] == model)
                    self.assertEqual(entry["installed"], ["q4_k_m"])
                    self.assertEqual(entry["runtime_available"], ready)
                    self.assertEqual(entry["precisions"], ["q4_k_m"])

    def test_muse_profiles_require_their_own_programs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            admin = Path(__file__).resolve().parents[1] / "build" / "ananke-admin"
            env = dict(os.environ, MOIRAE_PATH=str(root), MYTH_OF_ER_HOME=str(root))
            profiles = ("muse-glimmer-1.5-30b-kivi8-g128", "muse-glimmer-1.5-30b-w4a8")
            for index, profile in enumerate(profiles):
                runtime = root / "bin" / profile / "q4_k"
                runtime.mkdir(parents=True)
                for tool in ("muse_session_create", "muse_input_frontend", "muse_output_frontend",
                             "muse_shutdown", "muse_glimmer_backend"):
                    (runtime / tool).touch(mode=0o755)
                for ready in (False, True):
                    if ready:
                        (runtime / "muse_glimmer_kernels.metallib").touch()
                    catalog = json.loads(subprocess.check_output([admin, "models", "default", "--json"], env=env))
                    for entries in (catalog, install.catalog(root)):
                        found = {item["name"]: item for item in entries}
                        self.assertEqual(found[profile + "-q4_k"]["runtime_available"], ready)
                        self.assertFalse(found["muse-glimmer-1.5-30b"]["runtime_available"])
                        # A profile's programs make no other profile runnable.
                        for earlier in profiles[:index]:
                            self.assertTrue(found[earlier + "-q4_k"]["runtime_available"])
                        for later in profiles[index + 1:]:
                            self.assertFalse(found[later + "-q4_k"]["runtime_available"])


class CliInstallTest(HomeCase):
    def run_cli(self, *args, stdin=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdout", out), mock.patch("sys.stderr", err), \
                mock.patch("sys.stdin", io.StringIO(stdin or "")):
            if stdin is None:
                code = cli.main(list(args))
            else:
                with mock.patch("builtins.input", return_value=stdin):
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

    def test_the_cli_preflight_reports_in_text_and_json(self):
        installer = install.installer_module()
        with mock.patch.object(installer, "_free_bytes", return_value=5 * 10 ** 9), \
                mock.patch.object(installer, "physical_memory", return_value=16 * 1024 ** 3):
            status, text, _ = self.run_cli("preflight", "default", "qwen3.8-27b", "--precision", "q4_k_m", "--force")
            json_status, json_text, _ = self.run_cli("preflight", "default", "qwen3.8-27b", "--precision", "q4_k_m",
                                                     "--force", "--json")
        self.assertEqual(status, 1)                 # the text form's status says it cannot be installed
        self.assertIn("NOT ENOUGH", text)
        self.assertIn("TOO LITTLE TO RUN IT HERE", text)
        self.assertIn("problem: this install needs", text)
        self.assertEqual(json_status, 0)            # the JSON form carries its problems, for the window to read
        self.assertFalse(json.loads(json_text)["disk"]["ok"])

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
        self.assertIn("52 GiB", text)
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

    def test_a_companion_is_installed_after_the_model_when_asked_for(self):
        tui, state = self.state()
        state.model = [m["name"] for m in state.models].index("qwen3.8-27b")
        first, second = mock.Mock(), mock.Mock()
        with mock.patch.object(tui, "_prompt", return_value="2"), mock.patch.object(tui, "_confirm", return_value=True), \
                mock.patch.object(api, "start_install", return_value=first):
            tui._install_selected(state, mock.Mock())
        self.assertEqual(state.queued, [("default", "all-MiniLM-L6-v2", None, "apache-2.0")])
        self.assertIn("all-MiniLM-L6-v2 follows", state.message)
        first.is_alive.return_value = False
        first.state.return_value = {"error": "", "cancelled": False}
        with mock.patch.object(api, "start_install", return_value=second) as start, \
                mock.patch.object(state, "read_scan"), mock.patch.object(state, "read_models"):
            state.poll_job()
        self.assertEqual(start.call_args.args[:4], ("default", "all-MiniLM-L6-v2", None, "apache-2.0"))
        self.assertIs(state.job, second)
        self.assertEqual(state.job_model, "all-MiniLM-L6-v2")
        self.assertEqual(state.queued, [])
        # A failed install drops what was to follow it.
        state.queued = [("default", "all-MiniLM-L6-v2", None, "apache-2.0")]
        second.is_alive.return_value = False
        second.state.return_value = {"error": "the connection dropped", "cancelled": False}
        with mock.patch.object(api, "start_install") as start, mock.patch.object(state, "read_scan"), \
                mock.patch.object(state, "read_models"):
            state.poll_job()
        start.assert_not_called()
        self.assertEqual(state.queued, [])
        # Declined, nothing is queued.
        state.job = None
        with mock.patch.object(tui, "_prompt", return_value="2"), \
                mock.patch.object(tui, "_confirm", side_effect=lambda screen, question: "also install" not in question), \
                mock.patch.object(api, "start_install", return_value=first):
            tui._install_selected(state, mock.Mock())
        self.assertEqual(state.queued, [])

    def test_install_stops_on_a_disk_shortage_and_asks_before_a_memory_shortage(self):
        tui, state = self.state()
        state.model = [m["name"] for m in state.models].index("qwen3.8-27b")
        short_disk = {"problems": ["this install needs about 17 GB of free disk under /x and 3 GB is available"],
                      "warnings": []}
        with mock.patch.object(tui, "_prompt", return_value="2"), mock.patch.object(tui, "_confirm") as confirm, \
                mock.patch.object(api, "install_preflight", return_value=short_disk), \
                mock.patch.object(api, "start_install") as start:
            tui._install_selected(state, mock.Mock())
        start.assert_not_called()
        confirm.assert_not_called()      # no license is asked for an install that cannot happen
        self.assertIn("free disk", state.message)
        small_memory = {"problems": [], "warnings": ["q4_k_m needs about 22 GB of memory to run and this Mac has 16 GB"]}
        questions = []
        with mock.patch.object(tui, "_prompt", return_value="2"), \
                mock.patch.object(tui, "_confirm", side_effect=lambda _s, text: questions.append(text) or False), \
                mock.patch.object(api, "install_preflight", return_value=small_memory), \
                mock.patch.object(api, "start_install") as start:
            tui._install_selected(state, mock.Mock())
        start.assert_not_called()
        self.assertEqual(len(questions), 1)
        self.assertIn("Install anyway?", questions[0])
        self.assertIn("nothing was installed", state.message)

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
