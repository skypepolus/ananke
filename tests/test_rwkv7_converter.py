import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rwkv7_export",
    ROOT / "tools/rwkv7_export/convert_safetensors_aot.py",
)
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


def small_config():
    return {
        "architectures": ["Rwkv7ForCausalLM"],
        "model_type": "rwkv7",
        "hidden_size": 8,
        "num_hidden_layers": 2,
        "intermediate_size": 16,
        "num_heads": 2,
        "head_dim": 4,
        "a_low_rank_dim": 2,
        "decay_low_rank_dim": 3,
        "gate_low_rank_dim": 5,
        "v_low_rank_dim": 4,
        "vocab_size": 11,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "tie_word_embeddings": False,
        "norm_bias": True,
        "norm_eps": 1e-5,
        "dtype": "bfloat16",
        "use_cache": True,
        "wkv_implementation": "eager",
        "wkv_state_dtype": "float32",
    }


def safetensors(tensors, bit_pattern=None):
    cursor = 0
    header = {}
    payload = bytearray()
    for name, shape in tensors.items():
        elements = int(np.prod(shape))
        values = (
            np.full(elements, bit_pattern, dtype="<u2")
            if bit_pattern is not None
            else np.arange(elements, dtype="<u2")
        )
        header[name] = {
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [cursor, cursor + elements * 2],
        }
        payload.extend(values.tobytes())
        cursor += elements * 2
    encoded = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    padding = (-len(encoded)) % 8
    encoded += b" " * padding
    return struct.pack("<Q", len(encoded)) + encoded + payload


class Rwkv7ExportTests(unittest.TestCase):
    def test_product_contract_has_exact_layout(self):
        config = dict(EXPORT.CONTRACT)
        EXPORT.validate_config(config)
        tensors = EXPORT.expected_tensors(config)
        self.assertEqual(len(tensors), 798)
        self.assertEqual(
            tensors["rwkv7.blocks.23.att.w1"][1], [2048, 96]
        )
        self.assertEqual(
            tensors["rwkv7.blocks.0.ln0.weight"][1], [2048]
        )

    def test_product_contract_rejects_wrong_shape_setting(self):
        config = dict(EXPORT.CONTRACT)
        config["v_low_rank_dim"] = 32
        with self.assertRaisesRegex(ValueError, "v_low_rank_dim"):
            EXPORT.validate_config(config)

    def test_conversion_is_deterministic_and_streamed_from_bf16(self):
        config = small_config()
        expected = EXPORT.expected_tensors(config)
        fingerprint = hashlib.sha256(b"fixture").hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            (root / "model.safetensors").write_bytes(
                safetensors(
                    {name: shape for name, (_, shape) in expected.items()},
                    bit_pattern=0x3F80,
                )
            )
            first, second = root / "first.aot", root / "second.aot"
            EXPORT.convert(
                root, first, chunk_mib=1,
                source_fingerprint=fingerprint, strict=False,
            )
            EXPORT.convert(
                root, second, chunk_mib=1,
                source_fingerprint=fingerprint, strict=False,
            )
            self.assertEqual(first.read_bytes(), second.read_bytes())
            _, metadata = EXPORT.parse_aot_header(first)
            self.assertEqual(len(metadata["tensors"]), len(expected))
            values, _ = EXPORT.parse_aot_header(first)
            self.assertEqual(
                metadata["tensors"][0]["offset"], values[5]
            )
            self.assertEqual(
                metadata["state"]["wkv_shape"], [2, 2, 4, 4]
            )
            self.assertEqual(metadata["source_model_sha256"], fingerprint)
            self.assertTrue(
                all(entry["size"] % 2 == 0 for entry in metadata["tensors"])
            )

    def test_q8_quantizes_only_dense_projection_matrices(self):
        config = small_config()
        expected = EXPORT.expected_tensors(config)
        fingerprint = hashlib.sha256(b"fixture").hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            (root / "model.safetensors").write_bytes(
                safetensors(
                    {name: shape for name, (_, shape) in expected.items()},
                    bit_pattern=0x3F80,
                )
            )
            output = root / "q8.aot"
            EXPORT.convert(
                root, output, chunk_mib=1, precision="q8_0",
                source_fingerprint=fingerprint, strict=False,
            )
            _, metadata = EXPORT.parse_aot_header(output)
            kinds = {entry["name"]: entry["type"]
                     for entry in metadata["tensors"]}
            self.assertEqual(
                kinds["blk.0.attn.key.weight"], "q8_0"
            )
            self.assertEqual(
                kinds["blk.1.ffn.value.weight"], "q8_0"
            )
            self.assertEqual(kinds["output.weight"], "fp16")
            self.assertEqual(kinds["blk.0.attn.w1"], "fp16")

    def test_q8_rejects_ineligible_tensor_rank(self):
        entries = EXPORT.sorted_entries({
            "source": {
                "target": "blk.0.attn.x_r",
                "shape": [1, 1, 32],
                "elements": 32,
            },
        }, "q8_0")
        self.assertEqual(entries[0]["type"], EXPORT.FP16)

    def test_conversion_rejects_missing_tensor(self):
        config = small_config()
        expected = EXPORT.expected_tensors(config)
        del expected["rwkv7.blocks.1.att.x_a"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(config))
            (root / "model.safetensors").write_bytes(
                safetensors({name: shape for name, (_, shape) in expected.items()})
            )
            convert = lambda: EXPORT.convert(
                root, root / "out.aot",
                source_fingerprint=hashlib.sha256(b"x").hexdigest(),
                strict=False,
            )
            with self.assertRaisesRegex(ValueError, "missing tensor"):
                convert()

    def test_manifest_pins_product_checkpoint(self):
        manifest = json.loads(
            (ROOT / "tools/rwkv7_export/models.json").read_text()
        )["rwkv7-1.5b-20260805"]
        self.assertEqual(manifest["revision"],
                         "bfb3a69a63e6681f729651c357f13ce0c774ea9c")
        self.assertEqual(
            manifest["files"]["model.safetensors"],
            "84ccbb857c84e00cefc48b233937ada79c411e491df25fb21aed23237f39a14f",
        )
        self.assertEqual(
            manifest["files"]["release-manifest.json"],
            "f6eed5699eccb32b2a701cbf74ee4c01ee3ec25d8f1141b2e97abb591d0a9686",
        )


if __name__ == "__main__":
    unittest.main()
