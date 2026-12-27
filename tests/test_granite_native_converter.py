"""The native Granite converter is byte-compatible with the Python development oracle."""
import json
import importlib.util
import struct
import subprocess
import sys
import tempfile
import unittest
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "ananke-qwen35"
sys.path.insert(0, str(ROOT / "tools" / "qwen_export"))
sys.path.insert(0, str(ROOT / "tools" / "granite_export"))
converter_path = ROOT / "tools" / "granite_export" / "convert_safetensors_aot.py"
converter_spec = importlib.util.spec_from_file_location(
    "granite_direct_converter", converter_path)
assert converter_spec is not None and converter_spec.loader is not None
granite = importlib.util.module_from_spec(converter_spec)
converter_spec.loader.exec_module(granite)
from convert_vocab_aot import get_byte_decoder  # noqa: E402


class NativeGraniteConverterTests(unittest.TestCase):
    def make_checkpoint(self, root):
        config = {
            "architectures": ["GraniteForCausalLM"],
            "model_type": "granite",
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "vocab_size": 256,
            "rms_norm_eps": 1e-5,
            "attention_bias": False,
            "mlp_bias": False,
            "tie_word_embeddings": False,
            "attention_multiplier": 0.0078125,
            "embedding_multiplier": 1.0,
            "logits_scaling": 1.0,
            "residual_multiplier": 1.0,
            "rope_theta": 50000000,
        }
        (root / "config.json").write_text(json.dumps(config))
        tensors = {
            "model.embed_tokens.weight": (256, 64),
            "model.norm.weight": (64,),
            "lm_head.weight": (256, 64),
        }
        for layer in range(config["num_hidden_layers"]):
            prefix = f"model.layers.{layer}."
            tensors.update({
                prefix + "input_layernorm.weight": (64,),
                prefix + "post_attention_layernorm.weight": (64,),
                prefix + "self_attn.q_proj.weight": (64, 64),
                prefix + "self_attn.k_proj.weight": (32, 64),
                prefix + "self_attn.v_proj.weight": (32, 64),
                prefix + "self_attn.o_proj.weight": (64, 64),
                prefix + "mlp.gate_proj.weight": (128, 64),
                prefix + "mlp.up_proj.weight": (128, 64),
                prefix + "mlp.down_proj.weight": (64, 128),
            })

        header, payload = {}, bytearray()
        for index, (name, shape) in enumerate(tensors.items()):
            values = np.arange(np.prod(shape), dtype=np.float32) + index * 0.25
            bf16 = (values.view("<u4") >> 16).astype("<u2")
            raw = bf16.tobytes()
            start = len(payload)
            payload.extend(raw)
            header[name] = {
                "dtype": "BF16",
                "shape": list(shape),
                "data_offsets": [start, start + len(raw)],
            }
        encoded = json.dumps(header, separators=(",", ":")).encode()
        shard = "model-00001-of-00001.safetensors"
        (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
        (root / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: shard for name in tensors},
        }))
        granite.base.EXPECTED_CONFIG = dict(config)
        granite.base.PRECISION = "fp16"
        granite.base.TENSORS_PER_LAYER = 9
        return config

    def test_language_model_output_matches_the_python_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root)
            expected, actual = root / "expected.aot", root / "actual.aot"
            granite.base.convert(root, expected, 4096)
            subprocess.run(
                [str(NATIVE), "granite-test", str(root), str(actual)],
                check=True,
            )
            self.assertEqual(actual.read_bytes(), expected.read_bytes())

    def test_direct_q4_k_m_matches_fp16_then_quantization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root)
            fp16 = root / "fp16.aot"
            expected = root / "expected.aot"
            native = root / "native.aot"
            python = root / "python.aot"
            subprocess.run(
                [str(NATIVE), "granite-test", str(root), str(fp16)],
                check=True,
            )
            quantizer = ROOT.parent / "moirae" / "build" / "moirae_quantize"
            subprocess.run(
                [str(quantizer), "--input", str(fp16), "--output", str(expected)],
                check=True)
            subprocess.run(
                [str(NATIVE), "granite-test-q4", str(root), str(native)],
                check=True,
            )
            granite.base.PRECISION = "q4_k_m"
            granite.base.convert(
                root, python, 4096, quantizer=quantizer)
            self.assertEqual(native.read_bytes(), expected.read_bytes())
            self.assertEqual(python.read_bytes(), expected.read_bytes())

    def test_production_entrypoint_rejects_non_30b_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root)
            actual = root / "actual.aot"
            result = subprocess.run(
                [str(NATIVE), "granite", str(root), str(actual)],
                text=True, capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("configuration", result.stderr)
            self.assertFalse(actual.exists())

    def test_byte_level_vocabulary_matches_the_python_oracle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            decoder = get_byte_decoder()
            chars = {value[0]: char for char, value in decoder.items()}
            vocab = {chars[byte]: byte for byte in range(256)}
            vocab["ab"] = 256
            tokenizer = {
                "version": "1.0",
                "added_tokens": [{
                    "id": 257, "content": "<eos>", "single_word": False,
                    "lstrip": False, "rstrip": False,
                    "normalized": False, "special": True,
                }],
                "normalizer": None,
                "pre_tokenizer": {
                    "type": "ByteLevel", "add_prefix_space": False,
                    "trim_offsets": True, "use_regex": True,
                },
                "model": {
                    "type": "BPE", "dropout": None, "unk_token": None,
                    "continuing_subword_prefix": "",
                    "end_of_word_suffix": "", "fuse_unk": False,
                    "byte_fallback": False, "ignore_merges": False,
                    "vocab": vocab, "merges": [["a", "b"]],
                },
            }
            source = root / "tokenizer.json"
            source.write_text(json.dumps(tokenizer))
            expected, actual = root / "expected.aot", root / "actual.aot"
            controls = root / "tokens.c"
            subprocess.run([
                sys.executable,
                str(ROOT / "tools" / "qwen_export" /
                    "convert_vocab_aot.py"),
                "--input", str(source), "--output", str(expected),
                "--control-tokens-output", str(controls),
            ], check=True, capture_output=True, text=True)
            subprocess.run([
                str(NATIVE), "vocabulary", str(source), str(actual),
            ], check=True)
            expected_bytes, actual_bytes = expected.read_bytes(), actual.read_bytes()
            expected_vocab = struct.unpack_from(
                "<4sIIQQQQQQ", expected_bytes)
            actual_vocab = struct.unpack_from(
                "<4sIIQQQQQQ", actual_bytes)
            self.assertEqual(actual_vocab, expected_vocab)
            self.assertEqual(
                actual_bytes[:actual_vocab[4]],
                expected_bytes[:expected_vocab[4]])
            for start, end in (
                    (actual_vocab[4], actual_vocab[5]),
                    (actual_vocab[5], actual_vocab[6]),
                    (actual_vocab[6], actual_vocab[8])):
                self.assertEqual(
                    actual_bytes[start:end],
                    expected_bytes[
                        expected_vocab[4] + start - actual_vocab[4]:
                        expected_vocab[4] + end - actual_vocab[4]])

            def tokenizer_header(data, vocab_header):
                start = vocab_header[8]
                return struct.unpack_from("<4s15I", data, start)

            expected_tokenizer = tokenizer_header(
                expected_bytes, expected_vocab)
            actual_tokenizer = tokenizer_header(actual_bytes, actual_vocab)
            self.assertEqual(actual_tokenizer[:7], expected_tokenizer[:7])
            merge_start = actual_tokenizer[7]
            merge_size = actual_tokenizer[3] * 16
            self.assertEqual(
                actual_bytes[actual_vocab[8] + merge_start:
                             actual_vocab[8] + merge_start + merge_size + 1024],
                expected_bytes[expected_vocab[8] + expected_tokenizer[7]:
                               expected_vocab[8] + expected_tokenizer[7] +
                               merge_size + 1024])
            if unicodedata.unidata_version == "13.0.0":
                self.assertEqual(actual_bytes, expected_bytes)


if __name__ == "__main__":
    unittest.main()
