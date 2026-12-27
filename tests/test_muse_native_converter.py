"""The native Muse converters are byte-compatible with the Python oracles."""

import importlib.util
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "ananke-muse"
sys.path.insert(0, str(ROOT / "tools/qwen_export"))


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TEXT_TEST = load(
    "muse_native_text_fixture",
    ROOT / "tests/test_convert_muse_gguf_aot.py")
TEXT_PYTHON = load(
    "muse_native_text_oracle",
    ROOT / "tools/muse_export/convert_gguf_aot.py")
VISION_TEST = load(
    "muse_native_vision_fixture",
    ROOT / "tests/test_convert_muse_mmproj_aot.py")
VISION_PYTHON = load(
    "muse_native_vision_oracle",
    ROOT / "tools/muse_export/convert_mmproj_aot.py")
VOCAB_PYTHON = load(
    "muse_native_vocab_oracle",
    ROOT / "tools/qwen_export/convert_vocab_aot.py")
MUSE_VOCAB = load(
    "muse_native_vocab_spec",
    ROOT / "tools/muse_export/convert_gguf_vocab.py")


def gguf_string(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def gguf_value(value):
    if isinstance(value, str):
        return struct.pack("<I", 8) + gguf_string(value)
    if isinstance(value, bool):
        return struct.pack("<IB", 7, value)
    return struct.pack("<II", 4, value)


def tokenizer_gguf(path):
    tokens = [
        "ordinary-%d" % token for token in range(200000)
    ] + [
        "<|control-%d|>" % token for token in range(2048)
    ]
    token_types = [1] * 200000 + [3] * 2048
    metadata = {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "inkling2",
        "tokenizer.ggml.add_bos_token": True,
        "tokenizer.ggml.add_eos_token": False,
        "tokenizer.ggml.add_sep_token": False,
        "tokenizer.ggml.bos_token_id": 200000,
        "tokenizer.ggml.eos_token_id": 200001,
        "tokenizer.ggml.eot_token_id": 200008,
        "tokenizer.ggml.padding_token_id": 200018,
    }
    encoded = b"".join(
        gguf_string(key) + gguf_value(value)
        for key, value in metadata.items())
    encoded += (
        gguf_string("tokenizer.ggml.tokens") +
        struct.pack("<IIQ", 9, 8, len(tokens)) +
        b"".join(gguf_string(token) for token in tokens))
    encoded += (
        gguf_string("tokenizer.ggml.token_type") +
        struct.pack("<IIQ", 9, 5, len(token_types)) +
        struct.pack("<%dI" % len(token_types), *token_types))
    encoded += (
        gguf_string("tokenizer.ggml.merges") +
        struct.pack("<IIQ", 9, 8, 0))
    table = (
        gguf_string("dummy") +
        struct.pack("<I", 1) +
        struct.pack("<Q", 1) +
        struct.pack("<IQ", 0, 0))
    header = bytearray(
        b"GGUF" +
        struct.pack("<IQQ", 3, 1, len(metadata) + 3) +
        encoded + table)
    data_start = (len(header) + 31) & ~31
    header.extend(b"\0" * (data_start - len(header)))
    path.write_bytes(header + b"\0\0\0\0")
    return tokens


def tokenizer_definition(tokens):
    return {
        "version": "1.0",
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": MUSE_VOCAB.INKLING2_PATTERN,
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": {
                token: index
                for index, token in enumerate(tokens[:200000])
            },
            "merges": [],
        },
        "added_tokens": [
            {
                "id": 200000 + index,
                "content": token,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for index, token in enumerate(tokens[200000:])
        ],
    }


class MuseNativeConverterTests(unittest.TestCase):
    def run_converter(self, *arguments):
        result = subprocess.run(
            [str(NATIVE), *map(str, arguments)],
            capture_output=True, text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_text_aot_matches_the_python_oracle_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, expected, actual = (
                root / "text.gguf",
                root / "python.aot",
                root / "native.aot",
            )
            TEXT_TEST.write_gguf(source)
            TEXT_PYTHON.convert(
                source, expected, validate=False,
                chunk_bytes=37, header_buffer=23)
            self.run_converter(
                "text", source, actual, "--skip-validation")
            self.assertEqual(actual.read_bytes(), expected.read_bytes())

    def test_refuses_to_overwrite_the_source_file(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.gguf"
            TEXT_TEST.write_gguf(source)
            before = source.read_bytes()
            result = subprocess.run(
                [str(NATIVE), "text", source, source,
                 "--skip-validation"],
                capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("same file", result.stderr)
            self.assertEqual(source.read_bytes(), before)

    def test_vision_aot_matches_the_python_oracle_byte_for_byte(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, expected, actual = (
                root / "vision.gguf",
                root / "python.aot",
                root / "native.aot",
            )
            VISION_TEST.write_gguf(source)
            VISION_PYTHON.convert(
                source, expected, validate=False, chunk_bytes=34)
            self.run_converter(
                "vision", source, actual, "--skip-validation")
            self.assertEqual(actual.read_bytes(), expected.read_bytes())

    def test_vocabulary_and_controls_match_the_python_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.gguf"
            tokens = tokenizer_gguf(source)
            expected, controls = VOCAB_PYTHON.compile_vocabulary(
                tokenizer_definition(tokens))
            expected_controls = (
                VOCAB_PYTHON.render_control_tokens_source(
                    controls,
                    "tools/muse_export/convert_gguf_vocab.py",
                    "muse_tokens.h").encode())
            definition = tokenizer_definition(tokens)
            expected_tokenizer = json.dumps(
                definition, ensure_ascii=False,
                separators=(",", ":")).encode()
            actual = root / "vocabulary.aot"
            actual_controls = root / "muse_tokens.c"
            actual_tokenizer = root / "tokenizer.json"
            self.run_converter(
                "vocabulary", source, actual, actual_controls,
                actual_tokenizer, "--skip-validation")
            self.assertEqual(actual.read_bytes(), expected)
            self.assertEqual(
                actual_controls.read_bytes(), expected_controls)
            self.assertEqual(
                actual_tokenizer.read_bytes(), expected_tokenizer)


if __name__ == "__main__":
    unittest.main()
