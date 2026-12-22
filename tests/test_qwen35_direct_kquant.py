"""Direct Qwen Q4_K_M conversion matches the legacy FP16 quantization path."""

import json
import importlib.util
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build" / "ananke-qwen35"
QUANTIZER = ROOT.parent / "moirae" / "build" / "moirae_quantize"
converter_path = ROOT / "tools" / "qwen35_export" / "convert_safetensors_aot.py"
converter_spec = importlib.util.spec_from_file_location(
    "qwen35_direct_converter", converter_path)
assert converter_spec is not None and converter_spec.loader is not None
converter = importlib.util.module_from_spec(converter_spec)
converter_spec.loader.exec_module(converter)
convert = converter.convert


def make_checkpoint(root):
    text = {
        "model_type": "qwen3_5_text",
        "hidden_act": "silu",
        "attn_output_gate": True,
        "attention_bias": False,
        "tie_word_embeddings": False,
        "vocab_size": 1024,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "layer_types": ["linear_attention", "full_attention"],
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 2],
            "mrope_interleaved": True,
        },
    }
    (root / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5",
        "tie_word_embeddings": False,
        "text_config": text,
    }))
    prefix = "model.language_model."
    tensors = {
        prefix + "embed_tokens.weight": (1024, 64),
        prefix + "norm.weight": (64,),
        "lm_head.weight": (1024, 64),
    }
    for layer, kind in enumerate(text["layer_types"]):
        part = f"{prefix}layers.{layer}."
        tensors.update({
            part + "input_layernorm.weight": (64,),
            part + "post_attention_layernorm.weight": (64,),
            part + "mlp.gate_proj.weight": (128, 64),
            part + "mlp.up_proj.weight": (128, 64),
            part + "mlp.down_proj.weight": (64, 128),
        })
        if kind == "full_attention":
            tensors.update({
                part + "self_attn.q_proj.weight": (256, 64),
                part + "self_attn.k_proj.weight": (64, 64),
                part + "self_attn.v_proj.weight": (64, 64),
                part + "self_attn.o_proj.weight": (64, 128),
                part + "self_attn.q_norm.weight": (32,),
                part + "self_attn.k_norm.weight": (32,),
            })
        else:
            linear = part + "linear_attn."
            tensors.update({
                linear + "in_proj_qkv.weight": (128, 64),
                linear + "in_proj_z.weight": (64, 64),
                linear + "out_proj.weight": (64, 64),
                linear + "in_proj_a.weight": (4, 64),
                linear + "in_proj_b.weight": (4, 64),
                linear + "conv1d.weight": (128, 1, 4),
                linear + "A_log": (4,),
                linear + "dt_bias": (4,),
                linear + "norm.weight": (16,),
            })
    header, payload = {}, bytearray()
    for index, (name, shape) in enumerate(tensors.items()):
        values = np.arange(np.prod(shape), dtype=np.float32) / 64.0 + index * 0.25
        raw = (values.view("<u4") >> 16).astype("<u2").tobytes()
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [start, start + len(raw)],
        }
    encoded = json.dumps(header, separators=(",", ":")).encode()
    (root / "model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + payload)


class Qwen35DirectKquantTests(unittest.TestCase):
    def test_native_and_python_direct_q4_match_legacy_quantization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            make_checkpoint(root)
            fp16 = root / "fp16.aot"
            expected = root / "expected.aot"
            native = root / "native.aot"
            python_fp16 = root / "python-fp16.aot"
            python_q4 = root / "python-q4.aot"
            subprocess.run(
                [str(NATIVE), "text", str(root), str(fp16)], check=True)
            subprocess.run(
                [str(QUANTIZER), "--input", str(fp16), "--output", str(expected)],
                check=True)
            subprocess.run(
                [str(NATIVE), "text-q4", str(root), str(native)], check=True)
            convert(root, python_fp16, precision="fp16", chunk_values=256)
            convert(
                root, python_q4, precision="q4_k_m", chunk_values=256,
                quantizer=QUANTIZER)
            self.assertEqual(python_fp16.read_bytes(), fp16.read_bytes())
            self.assertEqual(native.read_bytes(), expected.read_bytes())
            self.assertEqual(python_q4.read_bytes(), expected.read_bytes())


if __name__ == "__main__":
    unittest.main()
