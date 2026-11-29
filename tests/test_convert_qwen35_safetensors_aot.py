import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
except ImportError as error:  # optional: the Hugging Face stack
    raise unittest.SkipTest(f"needs numpy, torch, safetensors and transformers: {error}")

TOOLS = Path("tools/qwen35_export")
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, "tools/qwen_export")


def load(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


convert = load("convert_safetensors_aot")
reference = load("reference")

TEXT = dict(
    vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
    num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=16,
    linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4, tie_word_embeddings=False,
    layer_types=["linear_attention"] * 3 + ["full_attention"], max_position_embeddings=256, rms_norm_eps=1e-6,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                     "mrope_section": [1, 1, 2], "mrope_interleaved": True})
PROMPT = [5, 17, 3, 250, 9, 41, 100, 2]


def make_checkpoint(directory):
    """A random small model, rounded to bf16, saved the way the released checkpoint is laid out."""
    torch.manual_seed(7)
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**TEXT))
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("A_log"):
                parameter.copy_(torch.log(torch.empty_like(parameter).uniform_(0.5, 4.0)))
            elif name.endswith("linear_attn.norm.weight"):
                parameter.copy_(1.0 + torch.randn_like(parameter) * 0.1)
            elif name.endswith("dt_bias") or name.endswith("norm.weight"):
                parameter.copy_(torch.randn_like(parameter) * 0.2)
            else:
                parameter.copy_(torch.randn_like(parameter) * 0.15)
            parameter.copy_(parameter.bfloat16().float())
    state = {("model.language_model." + name[len("model."):] if name.startswith("model.") else name):
             tensor.bfloat16().contiguous() for name, tensor in model.state_dict().items()}
    state["model.visual.patch_embed.proj.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    state["mtp.fc.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    names = sorted(state)
    halves = {"model-00001-of-00002.safetensors": names[:len(names) // 2],
              "model-00002-of-00002.safetensors": names[len(names) // 2:]}
    weight_map = {}
    for shard, members in halves.items():
        save_file({name: state[name] for name in members}, str(directory / shard), metadata={"format": "pt"})
        weight_map.update({name: shard for name in members})
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    config = dict(TEXT, attn_output_gate=True, attention_bias=False, hidden_act="silu",
                  model_type="qwen3_5_text", partial_rotary_factor=0.25, mtp_num_hidden_layers=1)
    (directory / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "tie_word_embeddings": False, "text_config": config}))
    return model.eval()


class Qwen35ConverterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        cls.model = make_checkpoint(root)
        cls.dims = convert.Dimensions(json.loads((root / "config.json").read_text()))
        cls.outputs = {}
        for precision in ("fp16", "q8_0"):
            path = root / f"{precision}.aot"
            convert.convert(root, path, precision, chunk_values=4096)
            cls.outputs[precision] = path
        cls.weights = reference.load_weights(cls.outputs["fp16"], cls.dims)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_only_the_language_model_is_written(self):
        expected = {target.name for target in convert.build_targets(self.dims, None)}
        self.assertEqual(set(self.weights), expected)
        self.assertEqual(sum(name.endswith("ssm_conv1d.weight") for name in expected), 3)
        self.assertEqual(sum(name.endswith("attn_gate.weight") for name in expected), 1)
        self.assertTrue(all(len(name) < 40 for name in expected))

    def test_norms_hold_one_plus_the_weight_and_the_query_and_gate_are_split(self):
        state = self.model.state_dict()
        np.testing.assert_array_equal(self.weights["blk.2.attn_norm.weight"],
                                      (state["model.layers.2.input_layernorm.weight"] + 1).numpy())
        np.testing.assert_array_equal(self.weights["blk.3.attn_q_norm.weight"],
                                      (state["model.layers.3.self_attn.q_norm.weight"] + 1).numpy())
        q_proj = state["model.layers.3.self_attn.q_proj.weight"].reshape(4, 2, 32, 64)
        np.testing.assert_array_equal(self.weights["blk.3.attn_q.weight"], q_proj[:, 0].reshape(128, 64).numpy())
        np.testing.assert_array_equal(self.weights["blk.3.attn_gate.weight"], q_proj[:, 1].reshape(128, 64).numpy())
        np.testing.assert_allclose(self.weights["blk.0.ssm_decay"],
                                   -np.exp(state["model.layers.0.linear_attn.A_log"].numpy()), rtol=1e-6)
        np.testing.assert_array_equal(self.weights["blk.0.ssm_conv1d.weight"],
                                      state["model.layers.0.linear_attn.conv1d.weight"].reshape(128, 4).numpy())

    def test_the_reference_forward_pass_reproduces_the_hugging_face_logits(self):
        with torch.no_grad():
            expected = self.model(torch.tensor([PROMPT])).logits[0].numpy()
        actual = reference.forward(PROMPT, self.weights, self.dims)
        self.assertGreater(np.abs(expected).max(), 0.05, "the random model must give non-trivial logits")
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=2e-4)

    def test_q8_0_is_smaller_and_within_its_block_error_and_matches_the_fp16_copy_of_its_values(self):
        root = Path(self.directory.name)
        self.assertLess(self.outputs["q8_0"].stat().st_size, self.outputs["fp16"].stat().st_size)
        quantized = reference.load_weights(self.outputs["q8_0"], self.dims)
        for name, exact in self.weights.items():
            if name.endswith(".weight") and exact.ndim == 2 and "ssm_conv1d" not in name \
                    and not name.endswith(("ssm_alpha.weight", "ssm_beta.weight")):
                blocks = exact.reshape(-1, 32)
                bound = np.abs(blocks).max(axis=1, keepdims=True) * (1 / 254 + 1 / 1024) + 1e-7  # rounding, and the FP16 scale
                self.assertTrue((np.abs(quantized[name].reshape(-1, 32) - blocks) <= bound).all(), name)
        convert.convert(root, root / "as16.aot", "q8_0-as-fp16", chunk_values=4096)
        as_fp16 = reference.load_weights(root / "as16.aot", self.dims)
        for name, values in quantized.items():
            np.testing.assert_allclose(as_fp16[name], values, rtol=1e-3, atol=1e-6, err_msg=name)

    def test_other_architectures_are_refused(self):
        config = json.loads((Path(self.directory.name) / "config.json").read_text())
        for key, value in (("attn_output_gate", False), ("hidden_act", "gelu"), ("model_type", "qwen2")):
            broken = json.loads(json.dumps(config))
            broken["text_config"][key] = value
            with self.assertRaisesRegex(ValueError, key):
                convert.Dimensions(broken)
        tied = dict(config, tie_word_embeddings=True)
        tied["text_config"] = dict(config["text_config"], tie_word_embeddings=True)
        with self.assertRaisesRegex(ValueError, "tie_word_embeddings"):
            convert.Dimensions(tied)

    def test_a_tensor_of_the_wrong_shape_is_refused(self):
        with tempfile.TemporaryDirectory() as other:
            root = Path(other)
            make_checkpoint(root)
            config = json.loads((root / "config.json").read_text())
            config["text_config"]["intermediate_size"] = 256
            (root / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "shape"):
                convert.convert(root, root / "bad.aot")


if __name__ == "__main__":
    unittest.main()
