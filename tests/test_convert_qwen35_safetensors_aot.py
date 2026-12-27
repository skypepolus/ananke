import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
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
tiny = load("tiny_checkpoint")
make_checkpoint, PROMPT = tiny.make_checkpoint, tiny.PROMPT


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

    def test_multimodal_rotary_positions_and_replaced_embeddings_match_hugging_face(self):
        # Two images between text; the tiny model's rotary sections are [1, 1, 2].
        kinds = [0, 0, 1, 1, 1, 1, 0, 1, 1, 0]
        grids = [(1, 4, 4), (1, 2, 4)]
        positions = reference.mrope_positions(kinds, grids)
        tokens = np.array([5, 17] + [0] * 4 + [250] + [0] * 2 + [3])
        vectors = np.random.default_rng(2).normal(size=(6, self.dims.hidden)).astype(np.float32)
        vectors = torch.from_numpy(vectors).bfloat16().float().numpy()
        overrides = {index: vectors[n] for n, index in enumerate(i for i, kind in enumerate(kinds) if kind)}
        with torch.no_grad():
            embedded = self.model.get_input_embeddings()(torch.from_numpy(tokens)[None]).clone()
            for index, vector in overrides.items():
                embedded[0, index] = torch.from_numpy(vector)
            expected = self.model(inputs_embeds=embedded,
                                  position_ids=torch.from_numpy(positions.T)[:, None, :]).logits[0].numpy()
        actual = reference.forward(tokens, self.weights, self.dims, positions, overrides)
        text_only = reference.forward(tokens, self.weights, self.dims)
        self.assertGreater(np.abs(actual - text_only).max(), 0.01, "the positions and embeddings must matter")
        np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=3e-4)

    def test_the_positions_of_a_sequence_follow_get_rope_index(self):
        from types import SimpleNamespace

        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        host = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
        host.get_vision_position_ids = lambda *arguments, **keywords: Qwen3_5Model.get_vision_position_ids(
            host, *arguments, **keywords)
        for kinds, grids in (([0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 0], [(1, 4, 4), (1, 2, 4)]),
                             ([1, 1, 1], [(1, 2, 6)]),
                             ([0, 0, 0], []),
                             ([0] + [1] * 6 + [0], [(1, 6, 4)])):
            with self.subTest(kinds=kinds):
                expected, delta = Qwen3_5Model.get_rope_index(
                    host, torch.zeros(1, len(kinds), dtype=torch.long), torch.tensor([kinds]),
                    image_grid_thw=torch.tensor(grids) if grids else None)
                actual = reference.mrope_positions(kinds, grids)
                np.testing.assert_array_equal(actual.T, expected[:, 0].numpy())
                self.assertEqual(int(actual.max()) + 1 - len(kinds), int(delta[0, 0]))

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

    def test_yarn_configuration_is_accepted_but_requires_its_original_length(self):
        config = json.loads((Path(self.directory.name) / "config.json").read_text())
        yarn = dict(config["text_config"]["rope_parameters"])
        yarn.update(rope_type="yarn", factor=2.0,
                    original_max_position_embeddings=262144)
        config["text_config"]["rope_parameters"] = yarn
        dimensions = convert.Dimensions(config)
        self.assertEqual(dimensions.rope_type, "yarn")
        self.assertEqual(dimensions.rope_factor, 2.0)
        yarn.pop("original_max_position_embeddings")
        config["text_config"]["rope_parameters"] = yarn
        with self.assertRaisesRegex(ValueError, "original_max_position_embeddings"):
            convert.Dimensions(config)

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
