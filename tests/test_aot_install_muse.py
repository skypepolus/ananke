import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SPEC = importlib.util.spec_from_file_location("aot_install_muse", TOOLS / "aot_install.py")
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)
CONVERTER_SPEC = importlib.util.spec_from_file_location(
    "muse_converter_contract", TOOLS / "muse_export/convert_gguf_aot.py")
CONVERTER = importlib.util.module_from_spec(CONVERTER_SPEC)
CONVERTER_SPEC.loader.exec_module(CONVERTER)
VOCAB_SPEC = importlib.util.spec_from_file_location(
    "muse_vocab_contract", TOOLS / "muse_export/convert_gguf_vocab.py")
VOCAB = importlib.util.module_from_spec(VOCAB_SPEC)
VOCAB_SPEC.loader.exec_module(VOCAB)
VISION_SPEC = importlib.util.spec_from_file_location(
    "muse_vision_contract",
    TOOLS / "muse_export/convert_mmproj_aot.py")
VISION_CONVERTER = importlib.util.module_from_spec(VISION_SPEC)
VISION_SPEC.loader.exec_module(VISION_CONVERTER)
REVISION = "0123456789abcdef0123456789abcdef01234567"


class MuseInstallerTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.prefix = Path(self.scratch.name) / "moirae"
        self.payload = b"official Q4_K bytes"
        self.spec = {
            "repo_id": "Meta/Tiny-Muse-GGUF",
            "revision": REVISION,
            "license": "apache-2.0",
            "precisions": ("q4_k",),
            "file": "tiny.gguf",
            "file_sha256": hashlib.sha256(self.payload).hexdigest(),
            "file_bytes": len(self.payload),
            "mmproj_file": "tiny-mmproj.gguf",
            "mmproj_sha256": hashlib.sha256(b"VISION SOURCE").hexdigest(),
            "mmproj_bytes": len(b"VISION SOURCE"),
            "download_bytes": len(self.payload) + len(b"VISION SOURCE"),
            "sizes": {
                "q4_k": 7, "vocabulary": 5, "controls": 3,
                "tokenizer": 8, "vision": 6},
            "family": "tiny-muse",
            "weights_file": "muse_glimmer_weights_aot.bin",
            "vocabulary_file": "muse_vocab_aot.bin",
            "controls_file": "muse_tokens.c",
            "tokenizer_file": "tokenizer.json",
            "vision_file": "muse_glimmer_vision_aot.bin",
            "vocabulary_sha256": hashlib.sha256(b"VOCAB").hexdigest(),
            "controls_sha256": hashlib.sha256(b"SRC").hexdigest(),
            "tokenizer_sha256": hashlib.sha256(b'{"ok":1}').hexdigest(),
            "runtime_files": (),
        }
        self.files = {
            "tiny.gguf": {
                "sha256": self.spec["file_sha256"],
                "size": self.spec["file_bytes"],
            },
            "tiny-mmproj.gguf": {
                "sha256": self.spec["mmproj_sha256"],
                "size": self.spec["mmproj_bytes"],
            },
        }
        self.events = []
        provider = object()
        self.provider = provider
        source_bytes = len(self.payload)

        class WeightConverter:
            @staticmethod
            def convert(output, source_name, provider=None, progress=None):
                assert source_name == "tiny.gguf"
                Path(output).write_bytes(b"MUSEAOT")
                progress("token_embd.weight", 1, 1)
                return types.SimpleNamespace(
                    size_bytes=7,
                    sha256=hashlib.sha256(b"MUSEAOT").hexdigest(),
                    tensor_count=1,
                    source_bytes=source_bytes)

        class VocabConverter:
            @staticmethod
            def convert(output, source_name, provider=None):
                assert source_name == "tiny.gguf"
                Path(output).write_bytes(b"VOCAB")
                return types.SimpleNamespace(
                    vocab_size=5,
                    vocab_sha256=hashlib.sha256(b"VOCAB").hexdigest(),
                    controls_size=3,
                    controls_sha256=hashlib.sha256(b"SRC").hexdigest(),
                    vocab_count=2,
                    control_count=1,
                    control_source="SRC",
                    tokenizer_size=8,
                    tokenizer_sha256=hashlib.sha256(b'{"ok":1}').hexdigest(),
                    tokenizer_source='{"ok":1}')

        class VisionConverter:
            @staticmethod
            def convert(
                    output, source_name, provider=None, progress=None):
                assert source_name == "tiny-mmproj.gguf"
                Path(output).write_bytes(b"VISION")
                progress("v.patch_embd.weight", 1, 1)
                return types.SimpleNamespace(
                    size_bytes=6,
                    sha256=hashlib.sha256(b"VISION").hexdigest(),
                    tensor_count=1,
                    source_bytes=len(b"VISION SOURCE"))

        def converter(path):
            if "convert_gguf_vocab" in str(path):
                return VocabConverter
            if "convert_mmproj_aot" in str(path):
                return VisionConverter
            return WeightConverter

        patches = [
            mock.patch.dict(INSTALLER.MUSE_MODELS, {"tiny-muse": self.spec}),
            mock.patch.object(INSTALLER, "_hub_manifest", return_value=(
                {"sha": REVISION, "cardData": {"license": "apache-2.0"}}, self.files)),
            mock.patch.object(INSTALLER, "HubShardProvider", return_value=provider),
            mock.patch.object(INSTALLER, "_converter", side_effect=converter),
            mock.patch.object(INSTALLER, "_free_bytes", return_value=64 * 1024 ** 3),
            mock.patch.object(INSTALLER, "EVENTS", self.events.append),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def install(self, **options):
        INSTALLER.install_muse(
            "tiny-muse", self.prefix, {"apache-2.0"}, ("q4_k",), **options)

    def test_streams_one_pinned_gguf_into_weights_and_tokenizer_assets(self):
        self.install()
        output = self.prefix / "bin/tiny-muse/q4_k/muse_glimmer_weights_aot.bin"
        self.assertEqual(output.read_bytes(), b"MUSEAOT")
        self.assertEqual((output.parent.parent / "muse_vocab_aot.bin").read_bytes(), b"VOCAB")
        self.assertEqual(
            (output.parent.parent / "muse_glimmer_vision_aot.bin").read_bytes(),
            b"VISION")
        self.assertEqual((self.prefix / "models/tiny-muse/muse_tokens.c").read_text(), "SRC")
        self.assertEqual((self.prefix / "models/tiny-muse/tokenizer.json").read_text(), '{"ok":1}')
        self.assertTrue(INSTALLER.HubShardProvider.called)
        manifest = json.loads(
            (self.prefix / "models/tiny-muse/aot-manifest.json").read_text())
        self.assertTrue(manifest["streamed_weights"])
        self.assertTrue(manifest["streamed_tokenizer"])
        self.assertTrue(manifest["streamed_vision"])
        self.assertFalse(manifest["text_assets_only"])
        self.assertEqual(manifest["tokenizer"]["vocab_size"], 202048)
        self.assertEqual(manifest["tokenizer"]["control_tokens"], 2048)
        self.assertEqual(manifest["source_sha256"], self.spec["file_sha256"])
        self.assertEqual(
            sorted(manifest["installed"]),
            ["controls", "q4_k", "tokenizer", "vision", "vocabulary"])
        self.assertEqual(
            manifest["vision_source_sha256"], self.spec["mmproj_sha256"])
        self.assertEqual(manifest["aot_sha256"],
                         hashlib.sha256(b"MUSEAOT").hexdigest())
        self.assertEqual(
            [event["phase"] for event in self.events if event["event"] == "phase"],
            ["metadata", "weights_q4_k", "vision", "vocabulary", "finish"])
        self.assertFalse(list(self.prefix.rglob("*.part")))
        self.assertFalse([path for path in output.parent.iterdir()
                          if path.name.startswith(".")])

    def test_installer_and_converter_pin_the_same_official_artifact(self):
        spec = INSTALLER.MUSE_MODELS["muse-glimmer-1.5-30b"]
        self.assertEqual(spec["repo_id"], CONVERTER.OFFICIAL_REPOSITORY)
        self.assertEqual(spec["revision"], CONVERTER.OFFICIAL_REVISION)
        self.assertEqual(spec["file"], CONVERTER.OFFICIAL_GGUF)
        self.assertEqual(
            spec["download_bytes"],
            CONVERTER.OFFICIAL_GGUF_SIZE + spec["mmproj_bytes"])
        self.assertEqual(spec["file_sha256"], CONVERTER.OFFICIAL_GGUF_SHA256)
        self.assertEqual(spec["sizes"]["q4_k"], CONVERTER.OFFICIAL_AOT_SIZE)
        self.assertRegex(spec["mmproj_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(spec["sizes"]["vision"], 3851386880)
        self.assertEqual(
            spec["vision_aot_sha256"], VISION_CONVERTER.OFFICIAL_AOT_SHA256)
        self.assertEqual(spec["sizes"]["vocabulary"], VOCAB.OFFICIAL_VOCAB_SIZE)
        self.assertEqual(spec["sizes"]["controls"], VOCAB.OFFICIAL_CONTROLS_SIZE)
        self.assertEqual(spec["vocabulary_sha256"], VOCAB.OFFICIAL_VOCAB_SHA256)
        self.assertEqual(spec["controls_sha256"], VOCAB.OFFICIAL_CONTROLS_SHA256)
        self.assertEqual(spec["sizes"]["tokenizer"], VOCAB.OFFICIAL_TOKENIZER_SIZE)
        self.assertEqual(spec["tokenizer_sha256"], VOCAB.OFFICIAL_TOKENIZER_SHA256)

    def test_installed_weights_are_kept_without_a_new_hub_request(self):
        self.install()
        output = self.prefix / "bin/tiny-muse/q4_k/muse_glimmer_weights_aot.bin"
        stamp = output.stat().st_mtime_ns
        INSTALLER._hub_manifest.reset_mock()
        self.install()
        self.assertEqual(output.stat().st_mtime_ns, stamp)
        INSTALLER._hub_manifest.assert_not_called()

    def test_weights_only_manifest_is_upgraded_without_restreaming_weights(self):
        output = self.prefix / "bin/tiny-muse/q4_k/muse_glimmer_weights_aot.bin"
        output.parent.mkdir(parents=True)
        output.write_bytes(b"MUSEAOT")
        model = self.prefix / "models/tiny-muse"
        model.mkdir(parents=True)
        (model / "aot-manifest.json").write_text(json.dumps({
            "repo_id": self.spec["repo_id"],
            "revision": self.spec["revision"],
            "aot_sha256": hashlib.sha256(b"MUSEAOT").hexdigest(),
        }))
        stamp = output.stat().st_mtime_ns
        check = INSTALLER.preflight(
            "tiny-muse", ["q4_k"], self.prefix, force=False)
        self.assertEqual(
            check["disk"]["needed"],
            6 + 5 + 3 + 8 + INSTALLER.DISK_MARGIN)
        self.install()
        self.assertEqual(output.stat().st_mtime_ns, stamp)
        paths = [str(call.args[0]) for call in INSTALLER._converter.call_args_list]
        self.assertTrue(any("convert_gguf_vocab" in path for path in paths))
        self.assertTrue(any("convert_mmproj_aot" in path for path in paths))

    def test_refuses_changed_lfs_metadata_before_converting(self):
        files = dict(self.files)
        files["tiny.gguf"] = dict(files["tiny.gguf"], sha256="0" * 64)
        INSTALLER._hub_manifest.return_value = (
            {"sha": REVISION, "cardData": {"license": "apache-2.0"}}, files)
        with self.assertRaisesRegex(ValueError, "metadata changed"):
            self.install()
        INSTALLER._converter.assert_not_called()

    def test_command_defaults_to_q4_k_and_reports_json(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            INSTALLER.main([
                "tiny-muse", "--prefix", str(self.prefix),
                "--accept-license", "apache-2.0", "--progress-json"])
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(events[0]["precisions"], ["q4_k"])
        self.assertEqual(events[-1]["event"], "done")

    def test_official_cli_delegates_streaming_to_native_c(self):
        with mock.patch.object(
                INSTALLER, "native_installer",
                return_value="/native/ananke-aot-install"), \
                mock.patch.object(
                    INSTALLER.os, "execv",
                    side_effect=SystemExit(7)) as execute:
            with self.assertRaisesRegex(SystemExit, "7"):
                INSTALLER.main([
                    "muse-glimmer-1.5-30b",
                    "--prefix", str(self.prefix),
                    "--accept-license", "apache-2.0",
                    "--precision", "q4_k",
                    "--force", "--progress-json",
                ])
        execute.assert_called_once_with(
            "/native/ananke-aot-install",
            [
                "/native/ananke-aot-install",
                "muse-glimmer-1.5-30b",
                "--prefix", str(self.prefix),
                "--accept-license", "apache-2.0",
                "--precision", "q4_k",
                "--force", "--progress-json",
            ])

    def test_preflight_counts_a_rebuilt_output_twice(self):
        output = self.prefix / "bin/tiny-muse/q4_k/muse_glimmer_weights_aot.bin"
        output.parent.mkdir(parents=True)
        output.write_bytes(b"1234567")
        result = INSTALLER.preflight(
            "tiny-muse", ["q4_k"], self.prefix, force=True)
        self.assertEqual(
            result["disk"]["needed"],
            7 + 6 + 5 + 3 + 8 + 7 + INSTALLER.DISK_MARGIN)
        result = INSTALLER.preflight(
            "tiny-muse", ["q4_k"], self.prefix, force=False)
        self.assertEqual(
            result["disk"]["needed"],
            7 + 6 + 5 + 3 + 8 + 7 + INSTALLER.DISK_MARGIN,
            "an output without its manifest is still being rebuilt")


if __name__ == "__main__":
    unittest.main()
