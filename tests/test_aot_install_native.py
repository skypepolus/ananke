import fcntl
import hashlib
import json
import os
import signal
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


PROGRAM = Path(__file__).resolve().parents[1] / "build" / "ananke-aot-install"
ADMIN = PROGRAM.with_name("ananke-admin")
MINILM_DRIVER = PROGRAM.with_name("minilm-native-test")
QWEN_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
GRANITE_MODEL = "granite-4.2-30b-512k-q4_k_m"
GRANITE_KIVI_MODEL = "granite-4.2-30b-512k-kivi8-g128-q4_k_m"
GRANITE_ASSET = "granite-4.2-30b"
GRANITE_REVISION = "9e668ce1c538387ef24d3644e9b0606647762636"
QWEN_512K_MODEL = "qwen3.8-27b-512k-q4_k_m"


class NativeQwenInstallTests(unittest.TestCase):
    def run_installer(self, *arguments):
        return subprocess.run([str(PROGRAM), *map(str, arguments)], text=True,
                              capture_output=True)

    def write_asset(self, path):
        if path.name == ".q4-fp16-temporary":
            path.write_bytes(b"marker")
        elif path.name == "qwen_vocab_aot.bin":
            path.write_bytes(struct.pack("<4sIIQQQQQQ", b"AOTV", 2, 1, 1, 60, 60, 60, 64, 60) + b"data")
        else:
            path.write_bytes(struct.pack("<4sIIIQQ", b"AOTW", 1, 1, 0, 97, 0) +
                             struct.pack("<40sIIQQ", b"tensor", 0, 1, 96, 1) + b"x")

    def write_qwen_metadata(self, directory):
        model = Path(directory) / "models" / "qwen3.8-27b"
        model.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ("config.json", "tokenizer.json"):
            (model / name).write_text("{}")
            hashes[name] = hashlib.sha256((model / name).read_bytes()).hexdigest()
        family = Path(directory) / "bin" / "qwen3.8-27b"
        installed = {}
        for label, name in (
                ("fp16", "fp16/qwen3_5_weights_aot.bin"),
                ("q4_k_m", "q4_k_m/qwen3_5_weights_aot.bin"),
                ("vision", "qwen3_5_vision_aot.bin"),
                ("vocabulary", "qwen_vocab_aot.bin")):
            path = family / name
            if path.exists():
                installed[label] = {"path": str(path.relative_to(directory)),
                                    "bytes": path.stat().st_size,
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        (model / "aot-manifest.json").write_text(json.dumps({
            "repo_id": "Qwen/Qwen3.8-27B", "revision": QWEN_REVISION,
            "license": "apache-2.0", "license_accepted": True,
            "source_sha256": hashes, "installed": installed,
        }))

    def write_granite_metadata(self, directory):
        model = Path(directory) / "models" / GRANITE_ASSET
        model.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for name in ("config.json", "tokenizer.json"):
            (model / name).write_text("{}")
            hashes[name] = hashlib.sha256((model / name).read_bytes()).hexdigest()
        family = Path(directory) / "bin" / "granite-4.2" / "30b"
        q4 = family / "q4_k_m" / "qwen_weights_aot.bin"
        vocabulary = family / "qwen_vocab_aot.bin"
        q4.parent.mkdir(parents=True, exist_ok=True)
        vocabulary.parent.mkdir(parents=True, exist_ok=True)
        self.write_asset(q4)
        self.write_asset(vocabulary)
        (model / "aot-manifest.json").write_text(json.dumps({
            "repo_id": "ibm-granite/granite-4.2-30b",
            "revision": GRANITE_REVISION, "license": "apache-2.0",
            "license_accepted": True, "precision": "q4_k_m",
            "source_sha256": hashes,
            "aot_sha256": hashlib.sha256(q4.read_bytes()).hexdigest(),
            "vocabulary_sha256":
                hashlib.sha256(vocabulary.read_bytes()).hexdigest(),
        }))

    def test_a_license_must_be_accepted_before_network_access(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_installer(
                "qwen3.8-27b", "--prefix", directory, "--precision", "q4_k_m", "--progress-json")
        self.assertEqual(result.returncode, 1)
        event = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(event["event"], "error")
        self.assertIn("not accepted", event["message"])

    def test_an_existing_q4_install_is_a_native_no_op(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for relative in (
                    "q4_k_m/qwen3_5_weights_aot.bin",
                    "qwen3_5_vision_aot.bin",
                    "qwen_vocab_aot.bin"):
                path = family / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            result = self.run_installer(
                "qwen3.8-27b", "--prefix", directory, "--accept-license", "apache-2.0",
                "--precision", "q4_k_m", "--progress-json")
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual([event["event"] for event in events], ["phase", "done"])
        self.assertEqual(events[0]["phase"], "finish")

    def test_muse_is_a_supported_native_model_before_network_access(self):
        for model in ("muse-glimmer-1.5-30b", "muse-glimmer-1.5-30b-kivi8-g128-q4_k",
                      "muse-glimmer-1.5-30b-w4a8-q4_k"):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as directory:
                no_license = self.run_installer(
                    model, "--prefix", directory, "--precision", "q4_k", "--progress-json")
                wrong_precision = self.run_installer(
                    model, "--prefix", directory, "--accept-license", "apache-2.0",
                    "--precision", "q4_k_m", "--progress-json")
                self.assertEqual(no_license.returncode, 1)
                self.assertIn("not accepted", json.loads(no_license.stdout.splitlines()[-1])["message"])
                self.assertEqual(wrong_precision.returncode, 1)
                self.assertIn("comes in q4_k", json.loads(wrong_precision.stdout.splitlines()[-1])["message"])

    def test_extended_qwen_q4_is_a_native_no_op_over_shared_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for relative in (
                    "q4_k_m/qwen3_5_weights_aot.bin",
                    "qwen3_5_vision_aot.bin",
                    "qwen_vocab_aot.bin"):
                path = family / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            for model in (QWEN_512K_MODEL, "qwen3.8-27b-512k-kivi8-g128-q4_k_m"):
                with self.subTest(model=model):
                    result = self.run_installer(
                        model, "--prefix", directory,
                        "--accept-license", "apache-2.0", "--progress-json")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    events = [json.loads(line) for line in result.stdout.splitlines()]
                    self.assertEqual([event["event"] for event in events], ["phase", "done"])
                    self.assertEqual(events[0]["phase"], "finish")

    def test_granite_extended_q4_install_is_native_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_granite_metadata(directory)
            for model in (GRANITE_MODEL, GRANITE_KIVI_MODEL):
                with self.subTest(model=model):
                    result = self.run_installer(
                        model, "--prefix", directory,
                        "--accept-license", "apache-2.0",
                        "--precision", "q4_k_m", "--progress-json")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    events = [json.loads(line) for line in result.stdout.splitlines()]
                    self.assertEqual([event["event"] for event in events], ["phase", "done"])
                    self.assertEqual(events[0]["phase"], "finish")
                    self.assertIn(model + " is already installed", events[0]["message"])

    def test_granite_kivi_respects_the_shared_asset_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_granite_metadata(directory)
            lock_path = Path(directory) / "models/granite-4.2-30b/.install.lock"
            with lock_path.open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = self.run_installer(
                    GRANITE_KIVI_MODEL, "--prefix", directory,
                    "--accept-license", "apache-2.0", "--progress-json")
            self.assertEqual(result.returncode, 1)
            self.assertIn("lock", json.loads(result.stdout.splitlines()[-1])["message"])

    def test_admin_installs_granite_through_the_native_installer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            moirae, moirai = root / ".moirae", root / ".moirai"
            self.write_granite_metadata(moirae)
            installed = moirai / "bin" / "ananke-aot-install"
            installed.parent.mkdir(parents=True)
            installed.write_bytes(PROGRAM.read_bytes())
            installed.chmod(0o755)
            result = subprocess.run([
                str(ADMIN), "install", "default", GRANITE_MODEL,
                "--accept-license", "apache-2.0", "--json",
            ], env=dict(os.environ, MYTH_OF_ER_HOME=directory),
               text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertTrue(events[-1]["finished"])
        self.assertEqual(events[-1]["error"], "")

    def test_granite_native_install_rejects_other_precisions_before_network(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_installer(
                GRANITE_MODEL, "--progress-json", "--prefix", directory,
                "--accept-license", "apache-2.0",
                "--precision", "fp16")
        self.assertEqual(result.returncode, 1)
        self.assertIn(
            "comes in q4_k_m",
            json.loads(result.stdout.splitlines()[-1])["message"])

    def test_corrupt_granite_q4_is_restreamed_directly(self):
        with tempfile.TemporaryDirectory() as directory:
            self.write_granite_metadata(directory)
            q4 = (Path(directory) / "bin" / "granite-4.2" / "30b" /
                  "q4_k_m" / "qwen_weights_aot.bin")
            q4.write_bytes(q4.read_bytes()[:-1] + b"y")
            process = subprocess.Popen([
                str(PROGRAM), GRANITE_MODEL, "--progress-json", "--prefix", directory,
                "--accept-license", "apache-2.0",
                "--quantizer", str(Path(directory) / "missing"),
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                plan = json.loads(process.stdout.readline())
                self.assertEqual(plan["phases"], ["metadata", "weights_q4_k_m"])
            finally:
                if process.poll() is None:
                    process.terminate()
                process.communicate(timeout=10)

    def test_qwen_direct_q4_does_not_require_a_quantizer(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for relative in (
                    "fp16/qwen3_5_weights_aot.bin",
                    "qwen3_5_vision_aot.bin",
                    "qwen_vocab_aot.bin"):
                path = family / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            process = subprocess.Popen([
                str(PROGRAM), "qwen3.8-27b", "--prefix", directory,
                "--accept-license", "apache-2.0", "--precision", "q4_k_m",
                "--quantizer", str(Path(directory) / "missing"),
                "--progress-json",
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                plan = json.loads(process.stdout.readline())
                self.assertEqual(plan["phases"],
                                 ["metadata", "weights_q4_k_m"])
            finally:
                if process.poll() is None:
                    process.terminate()
                process.communicate(timeout=10)

    def test_a_resumed_no_op_removes_marked_temporary_fp16(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for relative in (
                    "fp16/qwen3_5_weights_aot.bin",
                    "q4_k_m/qwen3_5_weights_aot.bin",
                    "qwen3_5_vision_aot.bin",
                    "qwen_vocab_aot.bin",
                    ".q4-fp16-temporary"):
                path = family / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            result = self.run_installer(
                "qwen3.8-27b", "--prefix", directory, "--accept-license", "apache-2.0",
                "--precision", "q4_k_m", "--progress-json")
            self.assertFalse((family / "fp16/qwen3_5_weights_aot.bin").exists())
            self.assertFalse((family / ".q4-fp16-temporary").exists())
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_requesting_fp16_preserves_marked_fp16_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for name in ("fp16/qwen3_5_weights_aot.bin", "q4_k_m/qwen3_5_weights_aot.bin",
                         "qwen3_5_vision_aot.bin", "qwen_vocab_aot.bin", ".q4-fp16-temporary"):
                path = family / name
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            result = self.run_installer(
                "qwen3.8-27b", "--prefix", directory, "--precision", "fp16",
                "--accept-license", "apache-2.0", "--progress-json")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((family / "fp16/qwen3_5_weights_aot.bin").exists())
            self.assertFalse((family / ".q4-fp16-temporary").exists())

    def test_minilm_license_and_incomplete_output(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.run_installer(
                "all-MiniLM-L6-v2", "--prefix", directory, "--progress-json")
            self.assertEqual(result.returncode, 1)
            event = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(event["event"], "error")
            self.assertIn("not accepted", event["message"])

            output = Path(directory) / "weights" / "all-MiniLM-L6-v2.aot"
            output.parent.mkdir(parents=True)
            output.write_bytes(b"installed")
            model = Path(directory) / "models" / "all-MiniLM-L6-v2"
            model.mkdir(parents=True)
            (model / "aot-manifest.json").mkdir()
            result = self.run_installer(
                "all-MiniLM-L6-v2", "--prefix", directory,
                "--accept-license", "apache-2.0", "--progress-json")
            self.assertEqual(result.returncode, 1)
            event = json.loads(result.stdout.splitlines()[-1])
            self.assertEqual(event["event"], "error")
            self.assertIn("manifest", event["message"])

    def test_qwen_incomplete_install_does_not_report_success(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for name in ("q4_k_m/qwen3_5_weights_aot.bin",
                         "qwen3_5_vision_aot.bin", "qwen_vocab_aot.bin"):
                path = family / name
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            model = Path(directory) / "models" / "qwen3.8-27b"
            model.mkdir(parents=True)
            (model / "aot-manifest.json").mkdir()
            result = self.run_installer(
                "qwen3.8-27b", "--prefix", directory, "--precision", "q4_k_m",
                "--accept-license", "apache-2.0", "--progress-json")
            self.assertEqual(result.returncode, 1)
            self.assertIn("manifest", json.loads(result.stdout.splitlines()[-1])["message"])

    def test_qwen_changed_weight_size_is_not_a_no_op(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for name in ("q4_k_m/qwen3_5_weights_aot.bin",
                         "qwen3_5_vision_aot.bin", "qwen_vocab_aot.bin"):
                path = family / name
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            (family / "q4_k_m/qwen3_5_weights_aot.bin").write_bytes(b"bad")
            result = self.run_installer(
                "qwen3.8-27b", "--prefix", directory, "--precision", "q4_k_m",
                "--quantizer", str(Path(directory) / "missing"),
                "--accept-license", "apache-2.0", "--progress-json")
            self.assertEqual(result.returncode, 1)
            self.assertIn("cannot verify checksum", json.loads(result.stdout.splitlines()[-1])["message"])

    def test_corrupt_q4_does_not_discard_marked_fp16(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for name in ("fp16/qwen3_5_weights_aot.bin", "q4_k_m/qwen3_5_weights_aot.bin",
                         "qwen3_5_vision_aot.bin", "qwen_vocab_aot.bin", ".q4-fp16-temporary"):
                path = family / name
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            q4 = family / "q4_k_m/qwen3_5_weights_aot.bin"
            q4.write_bytes(b"X" + q4.read_bytes()[1:])
            result = self.run_installer(
                "qwen3.8-27b", "--prefix", directory, "--precision", "q4_k_m",
                "--quantizer", str(Path(directory) / "missing"),
                "--accept-license", "apache-2.0", "--progress-json")
            self.assertEqual(result.returncode, 1)
            self.assertIn("cannot verify checksum", json.loads(result.stdout.splitlines()[-1])["message"])
            self.assertTrue((family / "fp16/qwen3_5_weights_aot.bin").exists())
            self.assertTrue((family / ".q4-fp16-temporary").exists())

    def test_same_size_q4_payload_corruption_is_not_a_no_op(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for name in ("fp16/qwen3_5_weights_aot.bin", "q4_k_m/qwen3_5_weights_aot.bin",
                         "qwen3_5_vision_aot.bin", "qwen_vocab_aot.bin"):
                path = family / name
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            q4 = family / "q4_k_m/qwen3_5_weights_aot.bin"
            q4.write_bytes(q4.read_bytes()[:-1] + b"y")
            for options in ((), ("--force",)):
                with self.subTest(options=options):
                    result = self.run_installer(
                        "qwen3.8-27b", "--prefix", directory, "--precision", "q4_k_m",
                        "--quantizer", str(Path(directory) / "missing"),
                        "--accept-license", "apache-2.0", "--progress-json", *options)
                    self.assertEqual(result.returncode, 1)
                    self.assertIn("cannot verify checksum",
                                  json.loads(result.stdout.splitlines()[-1])["message"])
                    self.assertTrue((Path(directory) / "models/qwen3.8-27b/aot-manifest.json").is_file())

    def test_legacy_manifest_reuses_assets_but_requires_metadata_upgrade(self):
        with tempfile.TemporaryDirectory() as directory:
            family = Path(directory) / "bin" / "qwen3.8-27b"
            for name in ("q4_k_m/qwen3_5_weights_aot.bin",
                         "qwen3_5_vision_aot.bin", "qwen_vocab_aot.bin"):
                path = family / name
                path.parent.mkdir(parents=True, exist_ok=True)
                self.write_asset(path)
            self.write_qwen_metadata(directory)
            manifest = Path(directory) / "models/qwen3.8-27b/aot-manifest.json"
            data = json.loads(manifest.read_text())
            for record in data["installed"].values():
                del record["sha256"]
            manifest.write_text(json.dumps(data))
            process = subprocess.Popen(
                [str(PROGRAM), "qwen3.8-27b", "--prefix", directory, "--precision", "q4_k_m",
                 "--quantizer", str(Path(directory) / "missing"),
                 "--accept-license", "apache-2.0", "--progress-json"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                plan = json.loads(process.stdout.readline())
                self.assertEqual(plan["event"], "plan")
                self.assertEqual(plan["phases"], ["metadata"])
            finally:
                if process.poll() is None:
                    process.terminate()
                process.communicate(timeout=10)

    def test_concurrent_install_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "models" / "all-MiniLM-L6-v2"
            model.mkdir(parents=True)
            with (model / ".install.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = self.run_installer(
                    "all-MiniLM-L6-v2", "--prefix", directory,
                    "--accept-license", "apache-2.0", "--progress-json")
            self.assertEqual(result.returncode, 1)
            self.assertIn("lock", json.loads(result.stdout.splitlines()[-1])["message"])


class NativeMiniLMConverterTests(unittest.TestCase):
    def prepare(self, directory, shape, offsets):
        root = Path(directory)
        config = {
            "model_type": "bert", "hidden_size": 384, "intermediate_size": 1536,
            "num_hidden_layers": 6, "num_attention_heads": 12, "vocab_size": 30522,
            "max_position_embeddings": 512, "type_vocab_size": 2, "hidden_act": "gelu",
            "layer_norm_eps": 1e-12, "position_embedding_type": "absolute",
        }
        (root / "config.json").write_text(json.dumps(config))
        pooling = root / "1_Pooling"
        pooling.mkdir()
        (pooling / "config.json").write_text(json.dumps({
            "pooling_mode_mean_tokens": True, "pooling_mode_cls_token": False,
            "pooling_mode_max_tokens": False, "pooling_mode_mean_sqrt_len_tokens": False,
        }))
        header = json.dumps({
            "embeddings.word_embeddings.weight": {
                "dtype": "F32", "shape": shape, "data_offsets": offsets,
            },
        }).encode()
        (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
        return root / "output.aot"

    def test_rejects_wrong_shape_zero_dimension_and_malformed_offsets(self):
        for shape, offsets in (
                ([384, 30522], [0, 30522 * 384 * 4]),
                ([0, 384], [0, 0]),
                ([30522, 384], ["0", 30522 * 384 * 4]),
                ([30522, 384], [100, 0])):
            with self.subTest(shape=shape, offsets=offsets), tempfile.TemporaryDirectory() as directory:
                output = self.prepare(directory, shape, offsets)
                result = subprocess.run([str(MINILM_DRIVER), directory, str(output)],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn("embeddings.word_embeddings.weight", result.stderr)
                self.assertFalse(output.exists())

    def test_cancelled_conversion_removes_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.prepare(directory, [30522, 384], [0, 30522 * 384 * 4])
            result = subprocess.run([str(MINILM_DRIVER), directory, str(output), "--cancel"],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 1)
            self.assertIn("cancelled", result.stderr)
            self.assertFalse(output.exists())

    def test_sigterm_during_conversion_removes_partial_output(self):
        with tempfile.TemporaryDirectory() as directory:
            size = 30522 * 384 * 4
            output = self.prepare(directory, [30522, 384], [0, size])
            source = Path(directory) / "model.safetensors"
            with source.open("ab") as file:
                file.truncate(file.tell() + size)
            process = subprocess.Popen([str(MINILM_DRIVER), directory, str(output), "--pause"],
                                       text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                self.assertEqual(process.stdout.readline().strip(), "first tensor")
                _, status = os.waitpid(process.pid, os.WUNTRACED)
                self.assertTrue(os.WIFSTOPPED(status))
                os.kill(process.pid, signal.SIGTERM)
                os.kill(process.pid, signal.SIGCONT)
                _, stderr = process.communicate(timeout=10)
                self.assertEqual(process.returncode, 1)
                self.assertIn("cancelled", stderr)
                self.assertFalse(output.exists())
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()


if __name__ == "__main__":
    unittest.main()
