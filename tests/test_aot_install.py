import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


from test_tinyroberta_converter import MODULE as tinyroberta
import importlib.util


SPEC = importlib.util.spec_from_file_location(
    "aot_install", Path(__file__).resolve().parents[1] / "tools/aot_install.py")
INSTALLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSTALLER)

GRANITE_SPEC = importlib.util.spec_from_file_location(
    "granite_h_converter",
    Path(__file__).resolve().parents[1] /
    "tools/granite_h_export/convert_safetensors_aot.py")
GRANITE = importlib.util.module_from_spec(GRANITE_SPEC)
GRANITE_SPEC.loader.exec_module(GRANITE)


class FakeResponse:
    def __init__(self, data, status=200, content_range=None):
        self.data = io.BytesIO(data)
        self.status = status
        self.headers = {"Content-Length": str(len(data))}
        if content_range:
            self.headers["Content-Range"] = content_range

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.data.close()

    def read(self, size=-1):
        return self.data.read(size)


class FailingResponse(FakeResponse):
    def __init__(self, data, fail_after):
        super().__init__(data)
        self.fail_after = fail_after
        self.read_bytes = 0

    def read(self, size=-1):
        if self.read_bytes >= self.fail_after:
            raise OSError("simulated connection loss")
        if size < 0:
            size = self.fail_after - self.read_bytes
        else:
            size = min(size, self.fail_after - self.read_bytes)
        raw = super().read(size)
        self.read_bytes += len(raw)
        return raw


class AotInstallTests(unittest.TestCase):
    def test_download_writes_checksum_verified_file(self):
        data = b"checkpoint bytes"
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "model.safetensors"
            with mock.patch.object(INSTALLER, "urlopen",
                                   return_value=FakeResponse(data)) as open_url:
                INSTALLER._download(
                    "https://example/model.safetensors", output,
                    hashlib.sha256(data).hexdigest())
            self.assertEqual(output.read_bytes(), data)
            self.assertTrue(open_url.call_args.args[0].headers["Range"].startswith("bytes=0-"))

    def test_download_rejects_bad_checksum(self):
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "model.safetensors"
            with mock.patch.object(INSTALLER, "urlopen",
                                   return_value=FakeResponse(b"bad")):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    INSTALLER._download("https://example/model.safetensors", output, "0" * 64)

    def test_download_resumes_partial_file(self):
        data = b"checkpoint bytes"
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "model.safetensors"
            partial = Path(str(output) + ".part")
            partial.write_bytes(data[:5])
            response = FakeResponse(data[5:], status=206,
                                    content_range="bytes 5-%d/%d" % (len(data) - 1,
                                                                      len(data)))
            with mock.patch.object(INSTALLER, "urlopen", return_value=response) as open_url:
                INSTALLER._download(
                    "https://example/model.safetensors", output,
                    hashlib.sha256(data).hexdigest())
            self.assertEqual(output.read_bytes(), data)
            self.assertEqual(open_url.call_args.args[0].headers["Range"], "bytes=5-")

    def test_complete_cached_download_skips_network(self):
        data = b"checkpoint bytes"
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "model.safetensors"
            output.write_bytes(data)
            with mock.patch.object(INSTALLER, "urlopen") as open_url:
                INSTALLER._download(
                    "https://example/model.safetensors", output,
                    hashlib.sha256(data).hexdigest())
            open_url.assert_not_called()

    def test_download_resumes_after_midstream_failure(self):
        data = b"abcdefghijklmnopqrstuvwxyz"
        with tempfile.TemporaryDirectory() as name:
            output = Path(name) / "model.safetensors"
            first = FailingResponse(data, 7)
            second = FakeResponse(data[7:], status=206,
                                  content_range="bytes 7-%d/%d" % (len(data) - 1,
                                                                    len(data)))
            with mock.patch.object(INSTALLER, "urlopen",
                                   side_effect=[first, second]) as open_url, \
                    mock.patch.object(INSTALLER.time, "sleep"):
                INSTALLER._download(
                    "https://example/model.safetensors", output,
                    hashlib.sha256(data).hexdigest(), retries=2)
            self.assertEqual(output.read_bytes(), data)
            self.assertEqual(open_url.call_args_list[1].args[0].headers["Range"],
                             "bytes=7-")

    def test_remote_shard_reads_ranges_without_storing_file(self):
        data = b"0123456789abcdefghijklmnopqrstuvwxyz"
        with mock.patch.object(INSTALLER, "_fetch_range",
                               side_effect=lambda _url, start, count:
                               data[start:start + count]) as fetch:
            source = INSTALLER.RemoteShard("https://example/shard", len(data))
            self.assertEqual(source.seek(5), 5)
            self.assertEqual(source.read(10), data[5:15])
            fetch.assert_called_once_with("https://example/shard", 5, 10)

    def test_range_reader_rejects_ignored_offset(self):
        with mock.patch.object(INSTALLER, "urlopen",
                               return_value=FakeResponse(b"0123456789", status=200)):
            with self.assertRaisesRegex(OSError, "ignored range request"):
                INSTALLER._fetch_range("https://example/shard", 5, 4, retries=1)

    def test_hub_shard_provider_reads_safetensors_header_remotely(self):
        header = json.dumps({"tensor": {"dtype": "F32", "shape": [1],
                                      "data_offsets": [0, 4]}}).encode()
        raw = len(header).to_bytes(8, "little") + header + b"\0\0\0\0"
        spec = {"repo_id": "org/model", "revision": "abc"}
        provider = INSTALLER.HubShardProvider(
            spec, {"shard.safetensors": {"size": len(raw), "sha256": "x"}})
        with mock.patch.object(INSTALLER, "_fetch_range",
                               side_effect=lambda _url, start, count:
                               raw[start:start + count]):
            data_start, parsed = provider.header("shard.safetensors")
        self.assertEqual(data_start, 8 + len(header))
        self.assertEqual(parsed["tensor"]["shape"], [1])

    def test_granite_layout_accepts_remote_shard_headers(self):
        provider = mock.Mock()
        provider.header.return_value = (12, {
            "weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
        expected = lambda: {"weight": ("result", [1], GRANITE.F32)}
        with mock.patch.dict(GRANITE.MODELS, {"remote-test": ({}, expected)}):
            with tempfile.TemporaryDirectory() as name:
                (Path(name) / "model.safetensors.index.json").write_text(
                    '{"weight_map":{"weight":"shard.safetensors"}}')
                entries = GRANITE.layout(Path(name), model="remote-test",
                                         provider=provider)
        provider.header.assert_called_once_with("shard.safetensors")
        self.assertEqual(entries[0]["target"], "result")
        self.assertFalse((Path(name) / "shard.safetensors").exists())

    def test_codestral_stream_reference_contract(self):
        spec = INSTALLER.SHARDED_MODELS["mamba-codestral-7b"]
        self.assertEqual(spec["revision"],
                         "4f086c08c1e0f07bdc50ca25125dbbf7475d21da")
        self.assertEqual(spec["license"], "apache-2.0")
        self.assertEqual(spec["converter_model"], "codestral-mamba")

    def test_granite_30b_installer_uses_the_shared_engine_layout(self):
        spec = INSTALLER.SHARDED_MODELS["granite-4.2-30b"]
        self.assertEqual(spec["revision"],
                         "9e668ce1c538387ef24d3644e9b0606647762636")
        self.assertEqual(spec["converter_kind"], "granite")
        self.assertIn("q4_k_m", spec["precisions"])
        profile = INSTALLER.SHARDED_MODELS[
            "granite-4.2-30b-512k-q4_k_m"]
        self.assertEqual(profile["asset_model"], "granite-4.2-30b")
        self.assertEqual(profile["precisions"], ("q4_k_m",))

    def test_gemma4_sharded_installer_entry_and_dispatch(self):
        spec = INSTALLER.SHARDED_MODELS["gemma-4-31B-it"]
        self.assertEqual(spec["revision"],
                         "842da3794eaa0b77d5f08bae87a17459d91ff475")
        self.assertEqual(spec["converter_kind"], "gemma4")
        self.assertEqual(spec["output_dir"], "bin/gemma-4-31b")
        self.assertEqual(spec["weights_file"], "gemma_weights_aot.bin")
        self.assertEqual(spec["vocabulary_file"], "gemma_vocab_aot.bin")
        self.assertEqual(spec["precisions"], ("fp16", "q8_0", "q4_k_m"))
        self.assertEqual(spec["sizes"]["q4_k_m"], 18688819200)

        with tempfile.TemporaryDirectory() as directory:
            metadata = {"sha": spec["revision"],
                        "cardData": {"license": "apache-2.0"}}
            files = {
                "model.safetensors.index.json": {"sha256": "index", "size": 20},
                "shard.safetensors": {"sha256": "s" * 64, "size": 100},
            }
            for relative in spec["runtime_files"]:
                files.setdefault(relative, {"sha256": None, "size": 10})
            converter = mock.Mock()

            def convert(_source, output, *args, **kwargs):
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"aot")

            converter.convert.side_effect = convert

            def download(_url, destination, _expected):
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.name == "model.safetensors.index.json":
                    destination.write_text(
                        '{"weight_map":{"tensor":"shard.safetensors"}}')
                else:
                    destination.write_bytes(b"metadata")

            def vocab_converter(_source, output):
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"vocab")
                return output.stat().st_size

            with mock.patch.object(INSTALLER, "_hub_manifest",
                                   return_value=(metadata, files)), \
                    mock.patch.object(INSTALLER, "_download",
                                      side_effect=download), \
                    mock.patch.object(INSTALLER, "_converter",
                                      return_value=converter), \
                    mock.patch.object(INSTALLER, "_run_vocab_converter",
                                      side_effect=vocab_converter), \
                    mock.patch.object(INSTALLER, "_free_bytes",
                                      return_value=1 << 40):
                INSTALLER.install_sharded("gemma-4-31B-it", Path(directory),
                                          {"apache-2.0"}, precision="q8_0")
            converter.convert.assert_called_once()
            self.assertTrue((Path(directory) / "bin" / "gemma-4-31b" / "q8_0"
                             / "gemma_weights_aot.bin").is_file())
            self.assertTrue((Path(directory) / "bin" / "gemma-4-31b"
                             / "gemma_vocab_aot.bin").is_file())

    def test_install_requires_exact_license(self):
        with tempfile.TemporaryDirectory() as name:
            with self.assertRaisesRegex(ValueError, "license apache-2.0 not accepted"):
                INSTALLER.install(
                    "all-MiniLM-L6-v2", Path(name), set())

    def test_complete_granite_q4_install_needs_no_network_or_quantizer(self):
        spec = INSTALLER.SHARDED_MODELS["granite-4.2-30b"]
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            weights = (prefix / spec["output_dir"] / "q4_k_m" /
                       spec["weights_file"])
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"aot")
            vocabulary = prefix / spec["output_dir"] / "qwen_vocab_aot.bin"
            vocabulary.write_bytes(b"vocab")
            model_dir = prefix / "models" / "granite-4.2-30b"
            model_dir.mkdir(parents=True)
            (model_dir / "aot-manifest.json").write_text("{}")
            with mock.patch.object(INSTALLER, "_hub_manifest") as manifest, \
                    mock.patch.object(INSTALLER, "find_quantizer") as quantizer:
                INSTALLER.install_sharded(
                    "granite-4.2-30b", prefix, {"apache-2.0"}, "q4_k_m")
                INSTALLER.main(["granite-4.2-30b-512k-kivi8-g128-q4_k_m",
                                "--prefix", directory, "--accept-license", "apache-2.0"])
            manifest.assert_not_called()
            quantizer.assert_not_called()

    def test_sharded_manifest_requires_pinned_lfs_hashes(self):
        spec = INSTALLER.SHARDED_MODELS["mamba-codestral-7b"]
        manifest = {"sha": spec["revision"], "cardData": {"license": "apache-2.0"}}
        files = {"model.safetensors.index.json": {"sha256": None, "size": 10}}

        def download(_url, destination, _expected):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text('{"weight_map":{"tensor":"shard.safetensors"}}')

        with tempfile.TemporaryDirectory() as name, \
                mock.patch.object(INSTALLER, "_hub_manifest",
                                  return_value=(manifest, files)), \
                mock.patch.object(INSTALLER, "_download", side_effect=download):
            with self.assertRaisesRegex(ValueError, "missing verified LFS"):
                INSTALLER.install_sharded(
                    "mamba-codestral-7b", Path(name), {"apache-2.0"})

    def test_sharded_installer_dispatches_each_converter_family(self):
        cases = (
            ("deepseek-v2-lite-chat", "deepseek-v2-model-license"),
            ("kanana-2-30b-a3b-instruct", "kanana-license"),
            ("deepseek-r1-distill-qwen-32b", "mit"),
        )
        for name, license_id in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                spec = INSTALLER.SHARDED_MODELS[name]
                metadata = {"sha": spec["revision"],
                            "cardData": {"license": "other" if license_id != "mit"
                                        else "mit"}}
                files = {
                    "model.safetensors.index.json": {"sha256": "index", "size": 20},
                    "shard.safetensors": {"sha256": "s" * 64, "size": 100},
                }
                for relative in spec["runtime_files"]:
                    files.setdefault(relative, {"sha256": None, "size": 10})
                converter = mock.Mock()

                def convert(_source, output, *args, **kwargs):
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(b"aot")

                converter.convert.side_effect = convert

                def download(_url, destination, _expected):
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.name == "model.safetensors.index.json":
                        destination.write_text(
                            '{"weight_map":{"tensor":"shard.safetensors"}}')
                    else:
                        destination.write_bytes(b"metadata")

                with mock.patch.object(INSTALLER, "_hub_manifest",
                                       return_value=(metadata, files)), \
                        mock.patch.object(INSTALLER, "_download",
                                          side_effect=download), \
                        mock.patch.object(INSTALLER, "_converter",
                                          return_value=converter):
                    INSTALLER.install_sharded(name, Path(directory), {license_id})
                converter.convert.assert_called_once()

    def test_sharded_granite_q4_streams_and_quantizes_in_the_engine_directory(self):
        name, license_id = "granite-4.2-30b", "apache-2.0"
        spec = INSTALLER.SHARDED_MODELS[name]
        metadata = {"sha": spec["revision"], "cardData": {"license": license_id}}
        files = {
            "model.safetensors.index.json": {"sha256": "index", "size": 20},
            "shard.safetensors": {"sha256": "s" * 64, "size": 100},
        }
        for relative in spec["runtime_files"]:
            files.setdefault(relative, {"sha256": None, "size": 10})
        converter = mock.Mock()
        converter.base = mock.Mock()
        converter.base.EXPECTED_CONFIG = {}
        converter.SIZES = {"30b": {"num_hidden_layers": 64}}

        def convert(_source, output, *args, **kwargs):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"aot")

        converter.base.convert.side_effect = convert

        def download(_url, destination, _expected):
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.name == "model.safetensors.index.json":
                destination.write_text(
                    '{"weight_map":{"tensor":"shard.safetensors"}}')
            else:
                destination.write_bytes(b"metadata")

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(INSTALLER, "_hub_manifest",
                                  return_value=(metadata, files)), \
                mock.patch.object(INSTALLER, "_download",
                                  side_effect=download), \
                mock.patch.object(INSTALLER, "_converter",
                                  return_value=converter), \
                mock.patch.object(INSTALLER, "_run_vocab_converter",
                                  side_effect=lambda _source, output:
                                  Path(output).write_bytes(b"vocab")), \
                mock.patch.object(INSTALLER, "find_quantizer",
                                  return_value="/tmp/moirae_quantize"), \
                mock.patch.object(INSTALLER, "_free_bytes",
                                  return_value=100 * 1024 ** 3):
            INSTALLER.install_sharded(
                name, Path(directory), {license_id}, "q4_k_m")
            output = (Path(directory) / "bin" / "granite-4.2" / "30b" /
                      "q4_k_m" / "qwen_weights_aot.bin")
            self.assertTrue(output.is_file())
            self.assertTrue((Path(directory) / "bin" / "granite-4.2" / "30b" /
                             "qwen_vocab_aot.bin").is_file())
            converter.base.convert.assert_called_once()
            self.assertEqual(converter.base.PRECISION, "q4_k_m")
            self.assertEqual(
                converter.base.convert.call_args.kwargs["quantizer"],
                "/tmp/moirae_quantize")

    def test_sharded_installer_refuses_an_install_the_disk_cannot_hold_before_streaming(self):
        name, license_id = "deepseek-v2-lite-chat", "deepseek-v2-model-license"
        spec = INSTALLER.SHARDED_MODELS[name]
        gigabyte = 10 ** 9
        files = {"model.safetensors.index.json": {"sha256": "index", "size": 20},
                 "shard.safetensors": {"sha256": "s" * 64, "size": 50 * gigabyte}}
        for relative in spec["runtime_files"]:
            files.setdefault(relative, {"sha256": None, "size": 10})

        def download(_url, destination, _expected):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text('{"weight_map":{"tensor":"shard.safetensors"}}'
                                   if destination.name == "model.safetensors.index.json" else "metadata")

        for precision, free, fits in (("fp16", 40 * gigabyte, False), ("q8_0", 40 * gigabyte, True)):
            with self.subTest(precision=precision), tempfile.TemporaryDirectory() as directory:
                converter = mock.Mock()
                converter.convert.side_effect = lambda _s, output, *a, **k: Path(output).write_bytes(b"aot")
                with mock.patch.object(INSTALLER, "_hub_manifest", return_value=(
                        {"sha": spec["revision"], "cardData": {"license": "other"}}, files)), \
                        mock.patch.object(INSTALLER, "_download", side_effect=download), \
                        mock.patch.object(INSTALLER, "_converter", return_value=converter), \
                        mock.patch.object(INSTALLER, "_free_bytes", return_value=free):
                    if fits:
                        INSTALLER.install_sharded(name, Path(directory), {license_id}, precision)
                        converter.convert.assert_called_once()
                    else:
                        with self.assertRaisesRegex(ValueError, "free disk"):
                            INSTALLER.install_sharded(name, Path(directory), {license_id}, precision)
                        converter.convert.assert_not_called()

    def test_rwkv_installer_streams_monolithic_checkpoint_and_tokenizer(self):
        name = "rwkv7-1.5b-20260805"
        spec = INSTALLER.SHARDED_MODELS[name]
        metadata = {"sha": spec["revision"],
                    "cardData": {"license": "apache-2.0"}}
        files = {
            "model.safetensors": {
                "sha256": spec["files"]["model.safetensors"],
                "size": 3055418240,
            },
        }
        for relative in spec["runtime_files"]:
            files[relative] = {
                "sha256": spec["files"].get(relative),
                "size": 20,
            }
        weight_converter = mock.Mock()
        tokenizer_converter = mock.Mock()

        def convert_weights(_source, output, *args, **kwargs):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"aot")

        def convert_tokenizer(_source, output):
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"trie")
            return 4

        weight_converter.convert.side_effect = convert_weights
        tokenizer_converter.convert.side_effect = convert_tokenizer

        def download(_url, destination, _expected):
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(b"metadata")

        def converter(path):
            if path == spec["converter"]:
                return weight_converter
            if path == spec["tokenizer_converter"]:
                return tokenizer_converter
            self.fail("unexpected converter")

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(INSTALLER, "_hub_manifest",
                                  return_value=(metadata, files)), \
                mock.patch.object(INSTALLER, "_download",
                                  side_effect=download), \
                mock.patch.object(INSTALLER, "_converter",
                                  side_effect=converter):
            INSTALLER.install_sharded(
                name, Path(directory), {"apache-2.0"}
            )
            self.assertTrue((Path(directory) / "models" / name /
                             "tokenizer.aot").exists())
        args = weight_converter.convert.call_args.args
        self.assertEqual(args[4], spec["files"]["model.safetensors"])
        tokenizer_converter.convert.assert_called_once()

    def test_converter_reports_tensor_progress(self):
        progress = []
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            from safetensors.numpy import save_file
            import numpy as np
            import json

            config = dict(tinyroberta.CONFIG)
            (root / "config.json").write_text(json.dumps(config))
            tensors = {name: np.zeros(shape, dtype=np.float32)
                       for name, shape in tinyroberta.tensors()}
            save_file(tensors, str(root / "model.safetensors"))
            tinyroberta.convert(
                root, root / "weights.aot",
                lambda name, done, count: progress.append((name, done, count)))
        self.assertEqual(len(progress), len(list(tinyroberta.tensors())))
        self.assertEqual(progress[-1][1:], (len(progress), len(progress)))


if __name__ == "__main__":
    unittest.main()
