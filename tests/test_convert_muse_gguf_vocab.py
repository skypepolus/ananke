import hashlib
import importlib.util
import json
import types
import tempfile
import unittest
from pathlib import Path
from unittest import mock


TOOLS = Path(__file__).resolve().parents[1] / "tools"
SPEC = importlib.util.spec_from_file_location(
    "convert_muse_gguf_vocab", TOOLS / "muse_export/convert_gguf_vocab.py")
CONVERT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CONVERT)


def metadata():
    tokens = ["ordinary-%d" % token_id for token_id in range(200000)]
    tokens += ["<|control-%d|>" % token_id for token_id in range(2048)]
    return {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "inkling2",
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.token_type": [1] * 200000 + [3] * 2048,
        "tokenizer.ggml.merges": ["a b"] * 439802,
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.add_sep_token": False,
        "tokenizer.ggml.bos_token_id": 200000,
        "tokenizer.ggml.eos_token_id": 200001,
        "tokenizer.ggml.eot_token_id": 200008,
        "tokenizer.ggml.padding_token_id": 200018,
    }


class MuseVocabConverterTests(unittest.TestCase):
    def test_defines_exact_inkling2_byte_level_pipeline(self):
        definition = CONVERT.tokenizer_definition(types.SimpleNamespace(metadata=metadata()))
        self.assertEqual(len(definition["model"]["vocab"]), 200000)
        self.assertEqual(len(definition["model"]["merges"]), 439802)
        self.assertTrue(definition["model"]["ignore_merges"])
        self.assertFalse(definition["model"]["byte_fallback"])
        stages = definition["pre_tokenizer"]["pretokenizers"]
        self.assertEqual([stage["type"] for stage in stages], ["Split", "ByteLevel"])
        self.assertEqual(stages[0]["pattern"]["Regex"], CONVERT.INKLING2_PATTERN)
        self.assertFalse(stages[1]["use_regex"])
        added = definition["added_tokens"]
        self.assertEqual((added[0]["id"], added[-1]["id"]), (200000, 202047))
        self.assertTrue(all(item["special"] for item in added))

    def test_rejects_another_pre_tokenizer_or_wrong_token_types(self):
        values = metadata()
        values["tokenizer.ggml.pre"] = "gpt2"
        with self.assertRaisesRegex(ValueError, "gpt2/inkling2"):
            CONVERT.tokenizer_definition(types.SimpleNamespace(metadata=values))
        values = metadata()
        values["tokenizer.ggml.token_type"][1] = 3
        with self.assertRaisesRegex(ValueError, "ordinary tokens"):
            CONVERT.tokenizer_definition(types.SimpleNamespace(metadata=values))

    def test_conversion_uses_only_the_gguf_header_and_writes_both_artifacts(self):
        class Source:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        source = Source()
        fake = types.SimpleNamespace(metadata=metadata())
        vocabulary = b"AOTV"
        controls = {"<|control|>": 200000}
        tokenizer_bytes = json.dumps(
            CONVERT.tokenizer_definition(fake),
            ensure_ascii=False, separators=(",", ":")).encode()
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(CONVERT, "_source", return_value=(source, 1234)), \
                mock.patch.object(CONVERT, "GGUF", return_value=fake) as reader, \
                mock.patch.object(CONVERT, "validate_muse"), \
                mock.patch.object(CONVERT, "OFFICIAL_GGUF_SIZE", 1234), \
                mock.patch.object(CONVERT, "OFFICIAL_VOCAB_SIZE", 4), \
                mock.patch.object(CONVERT, "OFFICIAL_VOCAB_SHA256",
                                  hashlib.sha256(vocabulary).hexdigest()), \
                mock.patch.object(CONVERT, "OFFICIAL_CONTROLS_SIZE", 6), \
                mock.patch.object(CONVERT, "OFFICIAL_CONTROLS_SHA256",
                                  hashlib.sha256(b"SOURCE").hexdigest()), \
                mock.patch.object(
                    CONVERT, "OFFICIAL_TOKENIZER_SIZE", len(tokenizer_bytes)), \
                mock.patch.object(
                    CONVERT, "OFFICIAL_TOKENIZER_SHA256",
                    hashlib.sha256(tokenizer_bytes).hexdigest()), \
                mock.patch.object(CONVERT.unicodedata, "unidata_version",
                                  "13.0.0"), \
                mock.patch.object(CONVERT, "compile_vocabulary",
                                  return_value=(vocabulary, controls)), \
                mock.patch.object(CONVERT, "render_control_tokens_source",
                                  return_value="SOURCE"):
            output = Path(directory) / "muse_vocab.aot"
            source_output = Path(directory) / "muse_tokens.c"
            result = CONVERT.convert("model.gguf", output,
                                     provider=object(), controls_output=source_output)
            self.assertTrue(source.closed)
            reader.assert_called_once_with(
                source, 1234, 1024 * 1024,
                capture_tokenizer=True)
            self.assertEqual(output.read_bytes(), vocabulary)
            self.assertEqual(source_output.read_text(), "SOURCE")
            self.assertEqual(result.vocab_sha256, hashlib.sha256(vocabulary).hexdigest())
            self.assertEqual(result.controls_sha256, hashlib.sha256(b"SOURCE").hexdigest())
            self.assertEqual((result.vocab_count, result.control_count), (200000, 1))
            self.assertEqual(json.loads(result.tokenizer_source)["model"]["vocab"]["ordinary-0"], 0)

    def test_official_tokenizer_artifacts_are_pinned(self):
        self.assertEqual(CONVERT.OFFICIAL_VOCAB_SIZE, 27656192)
        self.assertRegex(CONVERT.OFFICIAL_VOCAB_SHA256, r"^[0-9a-f]{64}$")
        self.assertEqual(CONVERT.OFFICIAL_CONTROLS_SIZE, 122614)
        self.assertRegex(CONVERT.OFFICIAL_CONTROLS_SHA256, r"^[0-9a-f]{64}$")
        self.assertEqual(CONVERT.OFFICIAL_TOKENIZER_SIZE, 10560633)
        self.assertRegex(CONVERT.OFFICIAL_TOKENIZER_SHA256, r"^[0-9a-f]{64}$")

    def test_refuses_a_different_unicode_database_before_reading_gguf(self):
        with mock.patch.object(CONVERT.unicodedata, "unidata_version", "15.1.0"), \
                mock.patch.object(CONVERT, "_source") as source, \
                self.assertRaisesRegex(ValueError, "Unicode 13.0"):
            CONVERT.convert("model.gguf", "/tmp/not-written.aot")
        source.assert_not_called()


if __name__ == "__main__":
    unittest.main()
