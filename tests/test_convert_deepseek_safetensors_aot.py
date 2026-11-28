import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None


ROOT = Path(__file__).resolve().parents[1]
CONVERTER_PATH = ROOT / "tools/qwen_export/convert_deepseek_safetensors_aot.py"


@unittest.skipIf(np is None, "numpy is required for the Safetensors converter test")
class ConvertDeepSeekSafetensorsAotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("converter", CONVERTER_PATH)
        cls.converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.converter)

    def make_source_names(self):
        names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
        suffixes = [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.weight",
            "self_attn.v_proj.bias",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]
        for layer in range(64):
            names.extend(f"model.layers.{layer}.{suffix}" for suffix in suffixes)
        return names

    def write_fixture(self, directory):
        config = dict(self.converter.EXPECTED_CONFIG)
        (directory / "config.json").write_text(json.dumps(config))
        names = self.make_source_names()
        header = {"__metadata__": {"format": "pt"}}
        payload = bytearray()
        for index, name in enumerate(names):
            start = len(payload)
            value = np.array([1.5 + index], dtype="<f4")
            payload.extend((value.view("<u4") >> 16).astype("<u2").tobytes())
            header[name] = {"dtype": "BF16", "shape": [1], "data_offsets": [start, start + 2]}
        encoded_header = json.dumps(header, separators=(",", ":")).encode()
        shard = directory / "model-00001-of-000001.safetensors"
        shard.write_bytes(struct.pack("<Q", len(encoded_header)) + encoded_header + payload)
        (directory / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {name: shard.name for name in names}
        }))

    def test_converts_bf16_and_maps_tensor_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            self.write_fixture(directory)
            output = directory / "weights.aot"
            self.converter.convert(directory, output, 1024)

            with output.open("rb") as file:
                magic, version, count, _, total_size, _ = struct.unpack("<4sIIIQQ", file.read(32))
                entries = [
                    struct.unpack("<40sIIQQ", file.read(64))
                    for _ in range(count)
                ]
                file.seek(next(entry[3] for entry in entries if entry[0].startswith(b"blk.0.attn_q.weight")))
                matrix_value = struct.unpack("<e", file.read(2))[0]
                file.seek(next(entry[3] for entry in entries if entry[0].startswith(b"blk.0.attn_norm.weight")))
                norm_value = struct.unpack("<f", file.read(4))[0]

            self.assertEqual(magic, b"AOTW")
            self.assertEqual(version, 1)
            self.assertEqual(count, 771)
            self.assertEqual(total_size % 16384, 0)
            self.assertEqual(matrix_value, 6.5)
            self.assertEqual(norm_value, 4.5)
            self.assertTrue(all(entry[3] % 16384 == 0 for entry in entries))

    def fp8_module(self):
        spec = importlib.util.spec_from_file_location("converter_fp8", CONVERTER_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.EXPECTED_CONFIG = {"num_hidden_layers": 1}
        module.TENSORS_PER_LAYER = 9
        return module

    def write_fp8_fixture(self, directory, scales=True):
        bf16 = lambda value: (np.array([value], dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes()
        tensors = {"model.embed_tokens.weight": ("BF16", [1], bf16(1.5)),
                   "model.norm.weight": ("BF16", [1], bf16(1.5)),
                   "lm_head.weight": ("BF16", [1], bf16(1.5)),
                   "model.layers.0.input_layernorm.weight": ("BF16", [1], bf16(1.5)),
                   "model.layers.0.post_attention_layernorm.weight": ("BF16", [1], bf16(1.5))}
        for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            prefix = f"model.layers.0.{name}"
            # 1.0, 2.0, -1.0 and 0.0 in FP8 E4M3.
            tensors[prefix + ".weight"] = ("F8_E4M3", [2, 2], bytes([0x38, 0x40, 0xB8, 0x00]))
            if scales:
                tensors[prefix + ".weight_scale_inv"] = ("BF16", [], bf16(0.5))
            tensors[prefix + ".activation_scale"] = ("BF16", [], bf16(0.25))
        header, payload = {"__metadata__": {"format": "pt"}}, bytearray()
        for name, (dtype, shape, data) in tensors.items():
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(data)]}
            payload.extend(data)
        encoded = json.dumps(header, separators=(",", ":")).encode()
        shard = directory / "model-00001-of-000001.safetensors"
        shard.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
        (directory / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {name: shard.name for name in tensors}}))
        (directory / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))

    def test_fp8_matrices_are_dequantized_with_their_scale(self):
        converter = self.fp8_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            self.write_fp8_fixture(directory)
            output = directory / "weights.aot"
            converter.convert(directory, output, 1024)
            with output.open("rb") as file:
                count = struct.unpack("<4sIIIQQ", file.read(32))[2]
                entries = [struct.unpack("<40sIIQQ", file.read(64)) for _ in range(count)]
                self.assertEqual(count, 3 + 9)
                file.seek(next(entry[3] for entry in entries if entry[0].startswith(b"blk.0.attn_q.weight")))
                self.assertEqual(struct.unpack("<4e", file.read(8)), (0.5, 1.0, -0.5, 0.0))

    def test_fp8_matrix_without_a_scale_is_rejected(self):
        converter = self.fp8_module()
        with tempfile.TemporaryDirectory() as temp_dir:
            directory = Path(temp_dir)
            self.write_fp8_fixture(directory, scales=False)
            with self.assertRaisesRegex(ValueError, "weight_scale_inv"):
                converter.convert(directory, directory / "weights.aot", 1024)


if __name__ == "__main__":
    unittest.main()
