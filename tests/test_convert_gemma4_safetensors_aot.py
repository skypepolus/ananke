"""Gemma 4 31B text-only converter tests on a tiny synthetic checkpoint.

The converter's expected configuration is patched to small dimensions (the
real 31B shapes are covered by the shape validation), so the tests exercise
the tensor mapping, the sliding/full asymmetry (v_proj only on sliding
layers), the FP32 norms, the vision-tower skip and each precision path.
"""

import importlib.util
import json
import struct
import subprocess
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys_path = __import__("sys").path
sys_path.insert(0, str(ROOT / "tools" / "qwen_export"))

converter_path = ROOT / "tools" / "gemma4_export" / "convert_safetensors_aot.py"
spec = importlib.util.spec_from_file_location("gemma4_converter", converter_path)
assert spec is not None and spec.loader is not None
gemma4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gemma4)
import q8_0  # noqa: E402
import kquant  # noqa: E402

SMALL_TEXT_CONFIG = {
    "model_type": "gemma4_text",
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_global_key_value_heads": 1,
    "head_dim": 32,
    "global_head_dim": 64,
    "vocab_size": 512,
    "rms_norm_eps": 1e-06,
    "sliding_window": 16,
    "tie_word_embeddings": True,
    "attention_k_eq_v": True,
    "enable_moe_block": False,
    "num_kv_shared_layers": 0,
    "use_double_wide_mlp": False,
    "hidden_size_per_layer_input": 0,
    "hidden_activation": "gelu_pytorch_tanh",
    "final_logit_softcapping": 30.0,
}


def layer_tensors(layer, sliding):
    hidden, mlp = SMALL_TEXT_CONFIG["hidden_size"], SMALL_TEXT_CONFIG["intermediate_size"]
    head_dim = SMALL_TEXT_CONFIG["head_dim"] if sliding else SMALL_TEXT_CONFIG["global_head_dim"]
    kv_heads = SMALL_TEXT_CONFIG["num_key_value_heads"] if sliding else \
        SMALL_TEXT_CONFIG["num_global_key_value_heads"]
    heads = SMALL_TEXT_CONFIG["num_attention_heads"]
    tensors = {
        "input_layernorm.weight": (hidden,),
        "post_attention_layernorm.weight": (hidden,),
        "pre_feedforward_layernorm.weight": (hidden,),
        "post_feedforward_layernorm.weight": (hidden,),
        "layer_scalar": (1,),
        "self_attn.q_proj.weight": (heads * head_dim, hidden),
        "self_attn.k_proj.weight": (kv_heads * head_dim, hidden),
        "self_attn.o_proj.weight": (hidden, heads * head_dim),
        "self_attn.q_norm.weight": (head_dim,),
        "self_attn.k_norm.weight": (head_dim,),
        "mlp.gate_proj.weight": (mlp, hidden),
        "mlp.up_proj.weight": (mlp, hidden),
        "mlp.down_proj.weight": (hidden, mlp),
    }
    if sliding:
        tensors["self_attn.v_proj.weight"] = (kv_heads * head_dim, hidden)
    return {f"model.language_model.layers.{layer}.{name}": shape
            for name, shape in tensors.items()}


class Gemma4ConverterTests(unittest.TestCase):
    def setUp(self):
        self._saved = (gemma4.EXPECTED_TEXT_CONFIG, gemma4.EXPECTED_ROPE, gemma4.PRECISION)
        gemma4.EXPECTED_TEXT_CONFIG = dict(SMALL_TEXT_CONFIG)
        gemma4.EXPECTED_ROPE = gemma4.EXPECTED_ROPE  # unchanged by the patch
        gemma4.PRECISION = "fp16"
        self.addCleanup(self._restore)

    def _restore(self):
        gemma4.EXPECTED_TEXT_CONFIG, gemma4.EXPECTED_ROPE, gemma4.PRECISION = self._saved

    def make_checkpoint(self, root, extra=None):
        config = {
            "architectures": ["Gemma4ForConditionalGeneration"],
            "model_type": "gemma4",
            "tie_word_embeddings": True,
            "text_config": {**SMALL_TEXT_CONFIG,
                            "layer_types": ["sliding_attention", "full_attention"],
                            "rope_parameters": gemma4.EXPECTED_ROPE},
        }
        (root / "config.json").write_text(json.dumps(config))
        tensors = {
            "model.language_model.embed_tokens.weight": (SMALL_TEXT_CONFIG["vocab_size"],
                                                         SMALL_TEXT_CONFIG["hidden_size"]),
            "model.language_model.norm.weight": (SMALL_TEXT_CONFIG["hidden_size"],),
        }
        tensors.update(layer_tensors(0, sliding=True))
        tensors.update(layer_tensors(1, sliding=False))
        tensors["model.vision_tower.encoder.layers.0.dummy.weight"] = (4, 4)
        if extra:
            tensors.update(extra)
        header, payload, values = {}, bytearray(), {}
        for index, (name, shape) in enumerate(tensors.items()):
            # Values exact in FP16 after the BF16 round trip (and small, so
            # Q8_0 blocks have a small scale), so checks are exact or tight.
            values[name] = (np.arange(np.prod(shape), dtype=np.float32) % 32 - 16) * 0.03125
            bf16 = (values[name].view("<u4") >> 16).astype("<u2")
            raw = bf16.tobytes()
            start = len(payload)
            payload.extend(raw)
            header[name] = {"dtype": "BF16", "shape": list(shape),
                            "data_offsets": [start, start + len(raw)]}
        encoded = json.dumps(header, separators=(",", ":")).encode()
        shard = "model-00001-of-00001.safetensors"
        (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
        (root / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {name: shard for name in tensors}}))
        return values

    @staticmethod
    def read_aot(path):
        data = Path(path).read_bytes()
        magic, version, count, _flags, total, _reserved = struct.unpack_from("<4sIIIQQ", data, 0)
        assert magic == b"AOTW" and version == 1
        entries = {}
        for index in range(count):
            name, type_id, _pad, offset, size = struct.unpack_from(
                "<40sIIQQ", data, 32 + index * 64)
            entries[name.rstrip(b"\0").decode()] = (type_id, offset, size, data[offset:offset + size])
        return entries, total, len(data)

    def convert(self, root, output, precision, quantizer=None):
        gemma4.PRECISION = precision
        gemma4.convert(root, output, 4096, quantizer=quantizer)

    def test_fp16_layout_and_values(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = self.make_checkpoint(root)
            output = root / "out.aot"
            self.convert(root, output, "fp16")
            entries, total, size = self.read_aot(output)
            self.assertEqual(total, size)
            # 2 globals + 14 sliding + 13 full (no v_proj on the full layer).
            self.assertEqual(len(entries), 29)
            self.assertIn("blk.0.attn_v.weight", entries)
            self.assertNotIn("blk.1.attn_v.weight", entries)
            self.assertNotIn("output.weight", entries)  # tied embeddings
            self.assertEqual(entries["token_embd.weight"][0], 1)  # FP16
            for name in ("output_norm.weight", "blk.0.attn_norm.weight",
                         "blk.0.q_norm.weight", "blk.1.k_norm.weight",
                         "blk.0.layer_scalar", "blk.1.layer_scalar"):
                self.assertEqual(entries[name][0], 0, name)  # FP32
            # Norm values round-trip exactly through FP32.
            got = np.frombuffer(entries["blk.0.attn_norm.weight"][3], dtype="<f4")
            np.testing.assert_array_equal(got, values["model.language_model.layers.0.input_layernorm.weight"])
            scalar = np.frombuffer(entries["blk.1.layer_scalar"][3], dtype="<f4")
            np.testing.assert_array_equal(scalar, values["model.language_model.layers.1.layer_scalar"])
            # A matrix decodes to the FP16 rounding of the BF16 source.
            got = np.frombuffer(entries["blk.0.attn_q.weight"][3], dtype="<f2").astype("<f4")
            np.testing.assert_array_equal(
                got, values["model.language_model.layers.0.self_attn.q_proj.weight"].astype("<f2").astype("<f4"))
            # Embeddings and a full-layer projection keep their shapes.
            self.assertEqual(entries["token_embd.weight"][2],
                             512 * 256 * 2)
            self.assertEqual(entries["blk.1.attn_q.weight"][2], 128 * 256 * 2)

    def test_q8_0_types_and_round_trip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = self.make_checkpoint(root)
            output = root / "out.aot"
            self.convert(root, output, "q8_0")
            entries, _, _ = self.read_aot(output)
            for name, (type_id, _, size, _) in entries.items():
                if name.endswith("norm.weight") or name.endswith("layer_scalar"):
                    self.assertEqual(type_id, 0, name)
                else:
                    self.assertEqual(type_id, q8_0.GGML_TYPE_Q8_0, name)
                    self.assertEqual(size % q8_0.BLOCK_BYTES, 0, name)
                    self.assertEqual(size, q8_0.quantized_bytes(size // q8_0.BLOCK_BYTES * q8_0.BLOCK_VALUES), name)
            got = q8_0.dequantize(entries["blk.0.ffn_down.weight"][3])
            expected = values["model.language_model.layers.0.mlp.down_proj.weight"]
            self.assertLess(np.max(np.abs(got - expected)), 0.01)

    def test_q4_k_m_types(self):
        quantizer = ROOT.parent / "moirae" / "build" / "moirae_quantize"
        if not quantizer.is_file():
            self.skipTest("moirae_quantize not built")
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root)
            output = root / "out.aot"
            self.convert(root, output, "q4_k_m", quantizer=quantizer)
            entries, _, _ = self.read_aot(output)
            # Tied embedding doubles as lm_head: Q6_K, not Q4_K.
            self.assertEqual(entries["token_embd.weight"][0], kquant.GGML_TYPE_Q6_K)
            # Norms and layer_scalar stay FP32; matrices are K-quant.
            for name, (type_id, _, size, _) in entries.items():
                if name.endswith("norm.weight") or name.endswith("layer_scalar"):
                    self.assertEqual(type_id, 0, name)
                else:
                    self.assertIn(type_id, (kquant.GGML_TYPE_Q4_K, kquant.GGML_TYPE_Q6_K), name)
                    self.assertEqual(size % kquant.BLOCK_BYTES[type_id], 0, name)
            # Every matrix follows the shared Q4_K_M policy (tied embedding
            # as the output matrix); the wide-tensor Q6_K promotion only
            # applies to the first/last eighth of a 60-layer model.
            for name, (type_id, _, _, _) in entries.items():
                if name.endswith("norm.weight") or name.endswith("layer_scalar"):
                    continue
                count = entries[name][2] * 256 // kquant.BLOCK_BYTES[type_id]
                self.assertEqual(type_id, kquant.tensor_type(name, count, 2, False), name)

    def test_provider_streaming_matches_local(self):
        class LocalProvider:
            def header(self, shard_name):
                path = self.root / shard_name
                with path.open("rb") as file:
                    data_start = 8 + struct.unpack("<Q", file.read(8))[0]
                    header = json.loads(file.read(data_start - 8))
                return data_start, header

            def open(self, shard_name):
                return (self.root / shard_name).open("rb")

        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root)
            local, streamed = root / "local.aot", root / "streamed.aot"
            self.convert(root, local, "fp16")
            gemma4.PRECISION = "fp16"
            provider = LocalProvider()
            provider.root = root
            gemma4.convert(root, streamed, 4096, provider=provider)
            self.assertEqual(local.read_bytes(), streamed.read_bytes())

    def test_unknown_tensor_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root, extra={"model.language_model.layers.0.unknown.weight": (2,)})
            with self.assertRaises(ValueError):
                self.convert(root, root / "out.aot", "fp16")

    def test_config_mismatch_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root)
            config = json.loads((root / "config.json").read_text())
            config["text_config"]["hidden_size"] = 512
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaises(ValueError):
                self.convert(root, root / "out.aot", "fp16")

    def test_full_layer_v_proj_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root, extra={
                "model.language_model.layers.1.self_attn.v_proj.weight": (64, 256)})
            with self.assertRaises(ValueError):
                self.convert(root, root / "out.aot", "fp16")


if __name__ == "__main__":
    unittest.main()