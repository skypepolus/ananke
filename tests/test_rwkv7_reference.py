import importlib.util
from pathlib import Path
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "rwkv7_reference",
    ROOT / "tools/rwkv7_export/reference.py",
)
REFERENCE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REFERENCE)
COMPARE_SPEC = importlib.util.spec_from_file_location(
    "rwkv7_compare",
    ROOT / "tools/rwkv7_export/compare_oracles.py",
)
COMPARE = importlib.util.module_from_spec(COMPARE_SPEC)
COMPARE_SPEC.loader.exec_module(COMPARE)


CONFIG = {
    "hidden_size": 4,
    "num_hidden_layers": 2,
    "intermediate_size": 8,
    "num_heads": 2,
    "head_dim": 2,
    "a_low_rank_dim": 2,
    "decay_low_rank_dim": 2,
    "gate_low_rank_dim": 3,
    "v_low_rank_dim": 2,
    "vocab_size": 7,
    "bos_token_id": 0,
    "eos_token_id": 0,
    "pad_token_id": 0,
    "norm_eps": 1e-5,
}


class Weights:
    def __init__(self, tensors):
        self.config = CONFIG
        self.tensors = tensors


def synthetic_model():
    rng = np.random.default_rng(1729)
    tensors = {}

    def add(name, shape, scale=0.08):
        tensors[name] = rng.normal(0, scale, shape).astype(np.float16)

    add("token_embd.weight", (7, 4))
    add("output.weight", (7, 4))
    add("output_norm.weight", (4,), 0.2)
    add("output_norm.bias", (4,), 0.0)
    for layer in range(2):
        if layer == 0:
            add("blk.0.pre_norm.weight", (4,), 0.2)
            add("blk.0.pre_norm.bias", (4,), 0.0)
        for suffix in ("attn_norm", "ffn_norm"):
            add(f"blk.{layer}.{suffix}.weight", (4,), 0.2)
            add(f"blk.{layer}.{suffix}.bias", (4,), 0.0)
        for vector in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g",
                       "w0", "a0", "v0", "k_k", "k_a"):
            add(f"blk.{layer}.attn.{vector}", (1, 1, 4), 0.1)
        add(f"blk.{layer}.attn.w1", (4, 2))
        add(f"blk.{layer}.attn.w2", (2, 4))
        add(f"blk.{layer}.attn.a1", (4, 2))
        add(f"blk.{layer}.attn.a2", (2, 4))
        add(f"blk.{layer}.attn.v1", (4, 2))
        add(f"blk.{layer}.attn.v2", (2, 4))
        add(f"blk.{layer}.attn.g1", (4, 3))
        add(f"blk.{layer}.attn.g2", (3, 4))
        for projection in ("receptance", "key", "value", "output"):
            add(f"blk.{layer}.attn.{projection}.weight", (4, 4))
        add(f"blk.{layer}.attn.r_k", (2, 2), 0.0)
        add(f"blk.{layer}.attn.ln_x.weight", (4,), 0.2)
        add(f"blk.{layer}.attn.ln_x.bias", (4,), 0.0)
        add(f"blk.{layer}.ffn.x_k", (1, 1, 4), 0.1)
        add(f"blk.{layer}.ffn.key.weight", (8, 4))
        add(f"blk.{layer}.ffn.value.weight", (4, 8))
    return REFERENCE.RWKV7Reference(Weights(tensors))


class Rwkv7ReferenceTests(unittest.TestCase):
    def test_wkv_update_matches_generalized_delta_rule(self):
        matrix = np.arange(8, dtype=np.float32).reshape(2, 2, 2) / 10
        decay = np.array([[0.8, 0.7], [0.9, 0.6]], dtype=np.float32)
        normalized_key = np.array([[0.6, 0.8], [1.0, 0.0]], dtype=np.float32)
        gate_a = np.array([[0.2, 0.4], [0.3, 0.5]], dtype=np.float32)
        value = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        key = np.array([[0.5, -0.5], [0.25, 0.75]], dtype=np.float32)
        actual = REFERENCE.RWKV7Reference.wkv_update(
            matrix, decay, normalized_key, gate_a, value, key
        )
        for head in range(2):
            expected = matrix[head] * decay[head][None, :]
            expected += matrix[head] @ (
                -normalized_key[head, :, None]
                @ (normalized_key[head] * gate_a[head])[None, :]
            )
            expected += value[head, :, None] @ key[head, None, :]
            np.testing.assert_allclose(actual[head], expected, rtol=0, atol=0)

    def test_continuation_preserves_exact_recurrent_state(self):
        whole = synthetic_model()
        for token in (1, 2, 3, 4):
            whole_logits = whole.step(token)
        whole_state = whole.state.copy()

        resumed = synthetic_model()
        resumed.step(1)
        resumed.step(2)
        saved = resumed.state.copy()
        resumed.state = saved
        resumed_logits = resumed.step(3)
        resumed_logits = resumed.step(4)

        np.testing.assert_array_equal(resumed_logits, whole_logits)
        np.testing.assert_array_equal(resumed.state.channel, whole_state.channel)
        np.testing.assert_array_equal(
            resumed.state.time_shift, whole_state.time_shift
        )
        np.testing.assert_array_equal(
            resumed.state.time_matrix, whole_state.time_matrix
        )

    def test_reset_matches_fresh_session(self):
        reused = synthetic_model()
        reused.step(5)
        reused.step(6)
        reused.state.reset()
        actual = reused.step(3)

        fresh = synthetic_model()
        expected = fresh.step(3)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            reused.state.time_matrix, fresh.state.time_matrix
        )

    def test_greedy_generation_matches_stepwise_argmax(self):
        model = synthetic_model()
        prompt_logits = model.step(1)
        generated = []
        logits = prompt_logits
        expected_state = None
        for _ in range(4):
            token = int(np.argmax(logits))
            generated.append(token)
            logits = model.step(token)
            expected_state = model.state.copy()

        regenerated = synthetic_model()
        actual = regenerated.generate([1], 4)
        self.assertEqual(actual, generated)
        np.testing.assert_array_equal(
            regenerated.state.time_matrix, expected_state.time_matrix
        )

    def test_oracle_capture_records_selected_state_and_logits(self):
        model = synthetic_model()
        trace = []
        logits = model.step(1, trace=trace, trace_layer=1)
        event = REFERENCE.oracle_event(
            model, 1, logits, trace, 1, [0, 2]
        )
        self.assertEqual(event["hidden_layer"], 1)
        self.assertEqual(len(event["hidden_values"]), 4)
        self.assertEqual(len(event["hidden_sha256"]), 64)
        self.assertEqual(len(event["state_matrix_values"]), 8)
        self.assertEqual(len(event["state_matrix_sha256"]), 64)
        self.assertTrue({"0", "2", str(int(np.argmax(logits)))}.issubset(
            event["logits"]
        ))

    def test_oracle_comparison_requires_exact_greedy_ids(self):
        model = synthetic_model()
        trace = []
        logits = model.step(1, trace=trace, trace_layer=0)
        event = REFERENCE.oracle_event(model, 1, logits, trace, 0, [0])
        reference = {
            "prompt_token_ids": [1],
            "generated_token_ids": [],
            "events": [event],
        }
        official = {
            "prompt_token_ids": [1],
            "generated_token_ids": [],
            "events": [dict(event)],
        }
        self.assertEqual(COMPARE.compare(reference, official), 1)
        official["events"][0]["argmax"] += 1
        with self.assertRaisesRegex(ValueError, "greedy token diverged"):
            COMPARE.compare(reference, official)


if __name__ == "__main__":
    unittest.main()
