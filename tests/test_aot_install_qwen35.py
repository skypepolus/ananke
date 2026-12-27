"""The Qwen3.5-architecture installer (tools/aot_install.py install_qwen35): streams a checkpoint through a provider
and must write exactly what the converters write from the local files."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import sys
import tempfile
import unittest
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS / "qwen35_export"))

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    from tiny_checkpoint import make_checkpoint, make_vision_checkpoint
except ImportError:      # the converter tests need torch and transformers too
    make_checkpoint = None

SPEC = importlib.util.spec_from_file_location("aot_install", TOOLS / "aot_install.py")
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)

REVISION = "0123456789abcdef0123456789abcdef01234567"


class LocalProvider:
    """What HubShardProvider offers, over a directory (and a record of what was asked of it)."""

    def __init__(self, spec, files, directory):
        self.directory = directory
        self.opened = []

    def header(self, name):
        with open(self.directory / name, "rb") as shard:
            (length,) = struct.unpack("<Q", shard.read(8))
            return 8 + length, json.loads(shard.read(length))

    def open(self, name):
        self.opened.append(name)
        return open(self.directory / name, "rb")


@unittest.skipIf(make_checkpoint is None, "torch and transformers are needed to build a checkpoint")
class Qwen35InstallTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.hub = Path(cls.temporary.name) / "hub"
        cls.hub.mkdir()
        make_checkpoint(cls.hub)
        vision = Path(cls.temporary.name) / "vision"
        vision.mkdir()
        make_vision_checkpoint(vision)
        # One checkpoint with both, as the released ones are: the vision shard joins the index and the config.
        shutil.copy(vision / "model.safetensors", cls.hub / "model-vision.safetensors")
        with open(vision / "model.safetensors", "rb") as shard:
            (length,) = struct.unpack("<Q", shard.read(8))
            names = [n for n in json.loads(shard.read(length)) if n != "__metadata__"]
        index = json.loads((cls.hub / "model.safetensors.index.json").read_text())
        index["weight_map"].update({name: "model-vision.safetensors" for name in names})
        (cls.hub / "model.safetensors.index.json").write_text(json.dumps(index))
        config = json.loads((cls.hub / "config.json").read_text())
        config["vision_config"] = json.loads((vision / "config.json").read_text())["vision_config"]
        (cls.hub / "config.json").write_text(json.dumps(config))
        for small in ("tokenizer.json", "tokenizer_config.json", "LICENSE", "chat_template.jinja"):
            (cls.hub / small).write_text("{} " + small)
        cls.files = {}
        for path in sorted(cls.hub.iterdir()):
            lfs = path.suffix == ".safetensors" or path.name == "tokenizer.json"
            cls.files[path.name] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest() if lfs else None,
                                    "size": path.stat().st_size}
        text = INSTALLER._converter(TOOLS / "qwen35_export/convert_safetensors_aot.py")
        vision_converter = INSTALLER._converter(TOOLS / "qwen35_export/convert_vision_aot.py")
        cls.expected_text = Path(cls.temporary.name) / "text.aot"
        cls.expected_q4 = Path(cls.temporary.name) / "text-q4.aot"
        cls.expected_vision = Path(cls.temporary.name) / "vision.aot"
        text.convert(cls.hub, cls.expected_text)
        cls.reference_quantizer = Path(cls.temporary.name) / "quantizer.py"
        cls.reference_quantizer.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "kind, values = sys.argv[2], int(sys.argv[4])\n"
            "data = sys.stdin.buffer.read()\n"
            "if len(data) != values * 2: raise SystemExit('wrong input size')\n"
            "sys.stdout.buffer.write(bytes(values // 256 * "
            "(144 if kind == 'q4_k' else 210)))\n")
        cls.reference_quantizer.chmod(stat.S_IRWXU)
        text.convert(
            cls.hub, cls.expected_q4, precision="q4_k_m",
            quantizer=cls.reference_quantizer)
        vision_converter.convert(cls.hub, cls.expected_vision)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.prefix = Path(self.scratch.name) / "moirae"
        self.providers = []
        self.events = []
        spec = dict(INSTALLER.QWEN35_MODELS["qwen3.8-27b"], repo_id="Qwen/Tiny", revision=REVISION, family="tiny",
                    sizes={"fp16": 10_000_000, "q4_k_m": 3_000_000, "vision": 1_000_000})
        quantizer = Path(self.scratch.name) / "quantize.sh"
        shutil.copyfile(self.reference_quantizer, quantizer)
        quantizer.chmod(stat.S_IRWXU)
        self.quantizer = str(quantizer)

        def download(url, destination, expected):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.hub / url.rsplit("/", 1)[1], destination)

        def provider(spec_, files):
            self.providers.append(LocalProvider(spec_, files, self.hub))
            return self.providers[-1]

        def vocabulary(tokenizer, output):
            Path(output).write_bytes(b"VOCABULARY " + Path(tokenizer).read_bytes())

        patches = [
            mock.patch.dict(INSTALLER.QWEN35_MODELS, {"tiny": spec}),
            mock.patch.object(INSTALLER, "_hub_manifest", return_value=(
                {"sha": REVISION, "cardData": {"license": "apache-2.0"}}, self.files)),
            mock.patch.object(INSTALLER, "_download", side_effect=download),
            mock.patch.object(INSTALLER, "HubShardProvider", side_effect=provider),
            mock.patch.object(INSTALLER, "_run_vocab_converter", side_effect=vocabulary),
            mock.patch.object(INSTALLER, "EVENTS", self.events.append),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def install(self, precisions=("fp16",), **options):
        INSTALLER.install_qwen35("tiny", self.prefix, {"apache-2.0"}, precisions, quantizer=self.quantizer, **options)

    def family(self):
        return self.prefix / "bin" / "tiny"

    def test_streamed_weights_are_what_the_converters_write_from_files(self):
        self.install(("fp16", "q4_k_m"))
        family = self.family()
        self.assertEqual((family / "fp16" / "qwen3_5_weights_aot.bin").read_bytes(), self.expected_text.read_bytes())
        self.assertEqual((family / "qwen3_5_vision_aot.bin").read_bytes(), self.expected_vision.read_bytes())
        self.assertEqual((family / "q4_k_m" / "qwen3_5_weights_aot.bin").read_bytes(), self.expected_q4.read_bytes())
        self.assertTrue((family / "qwen_vocab_aot.bin").read_bytes().startswith(b"VOCABULARY"))
        opened = {name for provider in self.providers for name in provider.opened}
        self.assertTrue(opened and all(name.endswith(".safetensors") for name in opened))    # only shards, by range
        self.assertFalse(list(self.prefix.glob(".aot-downloads*")))
        self.assertFalse([p for p in family.rglob(".*") if p.is_file()])
        manifest = json.loads((self.prefix / "models" / "tiny" / "aot-manifest.json").read_text())
        self.assertEqual((manifest["revision"], manifest["license_accepted"]), (REVISION, True))
        self.assertEqual(sorted(manifest["installed"]), ["fp16", "q4_k_m", "vision", "vocabulary"])
        self.assertTrue((self.prefix / "models" / "tiny" / "config.json").is_file())

    def test_events_follow_the_phases(self):
        self.install(("fp16", "q4_k_m"))
        plan = next(e for e in self.events if e["event"] == "plan")
        self.assertEqual(plan["phases"], [
            "metadata", "vocabulary", "weights", "weights_q4_k_m", "vision"])
        phases = [e["phase"] for e in self.events if e["event"] == "phase"]
        self.assertEqual(phases, [
            "metadata", "vocabulary", "weights", "weights_q4_k_m", "vision",
            "finish"])
        progress = [e for e in self.events if e["event"] == "progress" and e["label"].startswith("tensor")]
        self.assertTrue(progress)
        self.assertEqual(progress[-1]["current"], progress[-1]["total"])

    def test_q4_alone_leaves_no_fp16_behind(self):
        self.install(("q4_k_m",))
        self.assertTrue((self.family() / "q4_k_m" / "qwen3_5_weights_aot.bin").is_file())
        self.assertFalse((self.family() / "fp16").exists())

    def test_installed_files_are_kept(self):
        self.install(("fp16", "q4_k_m"))
        before = {p: p.stat().st_mtime_ns for p in self.family().rglob("*") if p.is_file()}
        self.events.clear()
        self.install(("fp16", "q4_k_m"))
        self.assertEqual([e["message"] for e in self.events if e["event"] == "phase"], ["tiny is already installed"])
        self.assertEqual({p: p.stat().st_mtime_ns for p in self.family().rglob("*") if p.is_file()}, before)
        self.install(("fp16",), force=True)
        self.assertNotEqual((self.family() / "fp16" / "qwen3_5_weights_aot.bin").stat().st_mtime_ns,
                            before[self.family() / "fp16" / "qwen3_5_weights_aot.bin"])

    def test_an_existing_fp16_is_quantized_and_kept(self):
        self.install(("fp16",))
        self.install(("q4_k_m",))
        self.assertTrue((self.family() / "fp16" / "qwen3_5_weights_aot.bin").is_file())
        self.assertTrue((self.family() / "q4_k_m" / "qwen3_5_weights_aot.bin").is_file())

    def test_refusals_come_before_any_download(self):
        with self.assertRaisesRegex(ValueError, "not accepted"):
            INSTALLER.install_qwen35("tiny", self.prefix, set(), ("fp16",))
        with self.assertRaisesRegex(ValueError, "comes in"):
            self.install(("q8_0",))
        with mock.patch.object(INSTALLER, "find_quantizer", return_value=None), \
                self.assertRaisesRegex(ValueError, "moirae_quantize"):
            self.install(("q4_k_m",))
        with mock.patch.object(INSTALLER, "_free_bytes", return_value=1000), \
                self.assertRaisesRegex(ValueError, "free disk"):
            self.install(("fp16",))
        INSTALLER._download.assert_not_called()
        self.assertFalse((self.prefix / "bin").exists())

    def test_a_changed_repository_license_is_refused(self):
        INSTALLER._hub_manifest.return_value = ({"sha": REVISION, "cardData": {"license": "other"}}, self.files)
        with self.assertRaisesRegex(ValueError, "license changed"):
            self.install()

    def test_a_failure_leaves_nothing_half_written(self):
        real = INSTALLER._converter

        class Failing:
            @staticmethod
            def convert(input_dir, output, **options):
                Path(output).write_bytes(b"half")
                raise RuntimeError("the connection dropped")

        def converter(path):
            return Failing if "convert_safetensors_aot" in str(path) else real(path)

        with mock.patch.object(INSTALLER, "_converter", side_effect=converter), \
                self.assertRaisesRegex(RuntimeError, "dropped"):
            self.install()
        leftovers = [p for p in self.prefix.rglob("*") if p.is_file() and "tiny/fp16" in str(p)]
        self.assertEqual(leftovers, [])
        self.assertFalse((self.prefix / ".aot-downloads").exists())

    def test_the_command_line_prints_json_events(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            INSTALLER.main(["tiny", "--prefix", str(self.prefix), "--accept-license", "apache-2.0",
                            "--precision", "fp16", "--precision", "q4_k_m", "--quantizer", self.quantizer,
                            "--progress-json"])
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith("{")]
        kinds = [e["event"] for e in events]
        self.assertEqual(kinds[0], "plan")
        self.assertEqual(kinds[-1], "done")
        self.assertIn("progress", kinds)
        self.assertTrue((self.family() / "q4_k_m" / "qwen3_5_weights_aot.bin").is_file())

    def test_the_command_line_reports_a_refusal_as_an_event(self):
        out = io.StringIO()
        stdin = mock.Mock()
        stdin.isatty.return_value = True
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()), \
                mock.patch.object(INSTALLER.sys, "stdin", stdin), \
                mock.patch("builtins.input") as prompt:
            with self.assertRaises(SystemExit) as stopped:
                INSTALLER.main(["tiny", "--prefix", str(self.prefix), "--progress-json"])
        prompt.assert_not_called()
        self.assertEqual(stopped.exception.code, 1)
        events = [json.loads(line) for line in out.getvalue().splitlines() if line.startswith("{")]
        self.assertEqual(events[-1]["event"], "error")
        self.assertIn("not accepted", events[-1]["message"])

    def test_the_quantizer_must_succeed(self):
        Path(self.quantizer).write_text("#!/bin/sh\necho nope >&2\nexit 3\n")
        with self.assertRaisesRegex(RuntimeError, "K-quant stream failed"):
            self.install(("q4_k_m",))
        self.assertFalse((self.family() / "q4_k_m" / "qwen3_5_weights_aot.bin").exists())


class InstallerCommandTest(unittest.TestCase):
    def test_the_qwen_models_are_known_and_pinned(self):
        for name, spec in INSTALLER.QWEN35_MODELS.items():
            self.assertRegex(spec["revision"], r"^[0-9a-f]{40}$")
            self.assertEqual(spec["family"], spec.get("asset_model", name))
            self.assertIn("config.json", spec["runtime_files"])
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                INSTALLER.main(["mamba-codestral-7b", "--precision", "q4_k_m"])
            with self.assertRaises(SystemExit):
                INSTALLER.main(["qwen3.8-27b", "--precision", "q8_0"])
            with self.assertRaises(SystemExit):
                INSTALLER.main(["qwen3.8-27b-512k-q4_k_m", "--precision", "fp16"])

    def test_extended_qwen_reuses_the_standard_asset_family_and_33_gib_reserve(self):
        spec = INSTALLER.QWEN35_MODELS["qwen3.8-27b-512k-q4_k_m"]
        self.assertEqual(spec["family"], "qwen3.8-27b")
        self.assertEqual(spec["asset_model"], "qwen3.8-27b")
        self.assertEqual(spec["precisions"], ("q4_k_m",))
        self.assertEqual(
            INSTALLER.qwen35_run_memory(spec, "q4_k_m"),
            spec["sizes"]["q4_k_m"] + 33 * 1024 ** 3)
        with tempfile.TemporaryDirectory() as prefix, \
                self.assertRaisesRegex(ValueError, "comes in q4_k_m"):
            INSTALLER.preflight(
                "qwen3.8-27b-512k-q4_k_m", ["fp16"], prefix)

    def test_the_quantizer_is_found_by_flag_environment_or_prefix(self):
        with tempfile.TemporaryDirectory() as scratch:
            program = Path(scratch) / "bin" / "moirae_quantize"
            program.parent.mkdir()
            program.write_text("#!/bin/sh\n")
            program.chmod(0o755)
            with mock.patch.dict(os.environ, {"MOIRAE_QUANTIZE": ""}):
                self.assertEqual(INSTALLER.find_quantizer(scratch), str(program))
                self.assertEqual(INSTALLER.find_quantizer("/nowhere", str(program)), str(program))
            with mock.patch.dict(os.environ, {"MOIRAE_QUANTIZE": str(program)}):
                self.assertEqual(INSTALLER.find_quantizer("/nowhere"), str(program))

    def test_clip_of_progress_events(self):
        events = []
        with mock.patch.object(INSTALLER, "EVENTS", events.append):
            for step in range(1, 1000):
                INSTALLER._progress("download", step, 1000)
            INSTALLER._progress("download", 1000, 1000)
        self.assertLess(len(events), 400)
        self.assertEqual(events[-1]["current"], 1000)


if __name__ == "__main__":
    unittest.main()
