#!/usr/bin/env python3
"""Granite 4.2 TransMLA conversion math and tensor contract."""

import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "granite_transmla_export",
    ROOT / "tools/granite_export/convert_transmla_safetensors_aot.py",
)
transmla = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(transmla)


class GraniteTransMLAExportTests(unittest.TestCase):
    def test_rope_rotation_preserves_pre_rope_scores(self):
        torch.manual_seed(7)
        heads, kv_heads, head_dim, hidden = 4, 2, 8, 12
        freqfold = 2
        key_outputs = [
            torch.randn(2, 5, kv_heads * head_dim),
            torch.randn(2, 3, kv_heads * head_dim),
        ]
        basis = transmla.rope_basis(
            key_outputs, kv_heads, head_dim, freqfold
        )
        key_weight = torch.randn(kv_heads * head_dim, hidden)
        rotated_key_weight = transmla.rotate_k_weight(
            key_weight, basis, kv_heads, head_dim, freqfold
        )
        key_up = transmla.repeated_k_up(
            heads, kv_heads, head_dim
        )
        rotated_key_up = transmla.rotate_k_up(
            key_up, basis, heads, kv_heads, head_dim, freqfold
        )
        hidden_state = torch.randn(6, hidden)
        query = torch.randn(heads, head_dim)
        old_key = (
            hidden_state @ key_weight.mT
        )
        new_key = (
            hidden_state @ rotated_key_weight.mT
        )
        old_query = torch.einsum(
            "hd,hdc->hc",
            query,
            key_up.reshape(heads, head_dim, -1),
        )
        new_query = torch.einsum(
            "hd,hdc->hc",
            query,
            rotated_key_up.reshape(heads, head_dim, -1),
        )
        for head in range(heads):
            old = (
                old_query[head] @ old_key.mT
            )
            new = (
                new_query[head] @ new_key.mT
            )
            torch.testing.assert_close(new, old, rtol=2e-4, atol=2e-4)

    def test_layer_conversion_has_exactly_half_size_cache(self):
        torch.manual_seed(11)
        heads, kv_heads, head_dim = 4, 2, 4
        hidden, rank, rope_dim = 8, 7, 2
        q = torch.randn(heads * head_dim, hidden)
        key = torch.randn(kv_heads * head_dim, hidden)
        value = torch.randn(kv_heads * head_dim, hidden)
        key_outputs = [torch.randn(1, 16, kv_heads * head_dim)]
        value_outputs = [
            torch.randn(1, 16, kv_heads * head_dim)
        ]
        q_mla, kv_a, kv_b, stats = transmla.convert_layer(
            q,
            key,
            value,
            key_outputs,
            value_outputs,
            heads,
            kv_heads,
            head_dim,
            rank,
            rope_dim,
            2,
            True,
        )
        self.assertEqual(q_mla.shape, (heads * 6, hidden))
        self.assertEqual(kv_a.shape, (rank + rope_dim, hidden))
        self.assertEqual(kv_b.shape, (heads * 8, rank))
        self.assertEqual(rank + rope_dim, 9)
        self.assertTrue(0 <= stats["joint_retained_energy"] <= 1.00001)

    def test_full_rank_conversion_reconstructs_rotated_k_and_v(self):
        torch.manual_seed(19)
        heads, kv_heads, head_dim = 4, 2, 4
        hidden, rope_dim, rank = 8, 2, 14
        freqfold = 2
        q_weight = torch.randn(heads * head_dim, hidden)
        k_weight = torch.randn(kv_heads * head_dim, hidden)
        v_weight = torch.randn(kv_heads * head_dim, hidden)
        key_outputs = [
            torch.randn(2, 8, kv_heads * head_dim)
        ]
        value_outputs = [
            torch.randn(2, 8, kv_heads * head_dim)
        ]
        q_mla, kv_a, kv_b, _ = transmla.convert_layer(
            q_weight,
            k_weight,
            v_weight,
            key_outputs,
            value_outputs,
            heads,
            kv_heads,
            head_dim,
            rank,
            rope_dim,
            freqfold,
            True,
        )
        basis = transmla.rope_basis(
            key_outputs, kv_heads, head_dim, freqfold,
            head_dim // rope_dim
        )
        rotated_key_weight = transmla.rotate_k_weight(
            k_weight,
            basis,
            kv_heads,
            head_dim,
            freqfold,
            head_dim // rope_dim,
        )
        hidden_state = torch.randn(6, hidden)
        projected = hidden_state @ kv_a.mT
        reconstructed = projected[:, :rank] @ kv_b.mT
        reconstructed = reconstructed.reshape(
            -1, heads, head_dim * 2
        )
        query = (
            hidden_state @ q_mla.mT
        ).reshape(-1, heads, head_dim + rope_dim)
        rope_key = projected[:, rank:]
        original_query = (
            hidden_state @ q_weight.mT
        ).reshape(-1, heads, head_dim)
        original_key = (
            hidden_state @ k_weight.mT
        ).reshape(-1, kv_heads, head_dim)
        expected_k = (
            hidden_state @ rotated_key_weight.mT
        ).reshape(-1, kv_heads, head_dim)
        k_up = transmla.rotate_k_up(
            transmla.repeated_k_up(heads, kv_heads, head_dim),
            basis,
            heads,
            kv_heads,
            head_dim,
            freqfold,
            head_dim // rope_dim,
        ).reshape(heads, head_dim, -1)
        expected_k = torch.einsum(
            "tc,hdc->thd",
            hidden_state @ rotated_key_weight[rope_dim:].mT,
            k_up[:, :, rope_dim:],
        )
        expected_v = (
            hidden_state @ v_weight.mT
        ).reshape(-1, kv_heads, head_dim)
        for head in range(heads):
            kv_head = head // (heads // kv_heads)
            torch.testing.assert_close(
                reconstructed[:, head, :head_dim],
                expected_k[:, head],
                rtol=2e-3,
                atol=2e-3,
            )
            torch.testing.assert_close(
                reconstructed[:, head, head_dim:],
                expected_v[:, kv_head],
                rtol=2e-3,
                atol=2e-3,
            )
            transformed_score = (
                query[:, head, :head_dim] *
                reconstructed[:, head, :head_dim]
            ).sum(dim=-1) + (
                query[:, head, head_dim:] * rope_key
            ).sum(dim=-1)
            original_score = (
                original_query[:, head] *
                original_key[:, kv_head]
            ).sum(dim=-1)
            torch.testing.assert_close(
                transformed_score,
                original_score,
                rtol=4e-3,
                atol=4e-3,
            )
        self.assertEqual(q_mla.shape, (heads * 6, hidden))

    def test_care_factorizes_activation_space_and_allocates_ranks(self):
        torch.manual_seed(23)
        dimension, rank = 20, 5
        x = torch.randn(128, dimension)
        weight = torch.randn(dimension, 11)
        values = x @ weight
        _, vectors = transmla.activation_spectrum(values)
        down, up, error = transmla.care_factors(
            [x], [values], vectors, rank, 1e-3
        )
        reconstructed = x @ down @ up
        self.assertEqual(down.shape, (dimension, rank))
        self.assertEqual(up.shape, (rank, values.shape[1]))
        self.assertLess(
            error,
            0.35,
            "CARE should preserve the dominant calibration subspace",
        )
        spectra = [
            torch.tensor(
                [8, 7, 6, 5, 4, 3, 2, 1, 0.5],
                dtype=torch.float32,
            ),
            torch.tensor(
                [8, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
                dtype=torch.float32,
            ),
            torch.tensor(
                [8, 7, 6, 1, 0.9, 0.8, 0.7, 0.6, 0.5],
                dtype=torch.float32,
            ),
        ]
        ranks = transmla.allocate_ranks(
            spectra, average_rank=5, minimum_rank=3, maximum_rank=8
        )
        self.assertEqual(sum(ranks), 15)
        self.assertLess(ranks[1], ranks[0])
        self.assertGreaterEqual(ranks[2], 3)
        prepared = [
            {
                "k_singular_values": torch.tensor(
                    [256.0] + [1.0] * 895
                ),
                "v_singular_values": torch.tensor(
                    [256.0] * 4 + [1.0] * 1020
                ),
            },
            {
                "k_singular_values": torch.tensor(
                    [256.0, 255.0, 254.0] + [1.0] * 893
                ),
                "v_singular_values": torch.tensor(
                    [256.0, 255.0] + [1.0] * 1022
                ),
            },
        ]
        pairs = transmla.allocate_care_ranks(
            prepared, average_rank=320
        )
        self.assertEqual(sum(map(sum, pairs)), 1280)
        self.assertTrue(all(sum(pair) <= 896 for pair in pairs))

    def test_int8_budget_adapts_k_and_v_without_padding(self):
        flat = torch.ones(1024)
        steep = torch.linspace(1, 0.01, 1024)
        layers = [
            {"k_singular_values": flat[:896], "v_singular_values": steep},
            {"k_singular_values": steep[:896], "v_singular_values": flat},
        ]
        ranks = transmla.allocate_care_ranks(layers, 896, layer_budget=1792)
        self.assertGreater(ranks[0][0], ranks[1][0])
        for k, v in ranks:
            self.assertEqual(k + v + 128 * 2, 2048)
            self.assertLessEqual(k, 896)
            self.assertLessEqual(v, 1024)

    def test_projected_int8_uses_original_weights_and_folds_scales(self):
        torch.manual_seed(53)
        heads, groups, width, hidden = 4, 2, 4, 24
        q = torch.randn(heads * width, hidden)
        k, v = torch.randn(2, groups * width, hidden)
        fit = torch.randn(1, 16, hidden)
        prepared = transmla.prepare_care_layer(
            q, k, v, [fit @ k.mT], [fit @ v.mT], heads, groups, width, 2, 2
        )
        x = torch.randn(8, hidden)
        for quantized in (False, True):
            _, a, bk, bv, stats = transmla.project_care_layer(
                prepared, 6, 8, quantized
            )
            projected = x @ a.float().mT
            if quantized:
                calibration = fit @ a.float().mT
                peaks = calibration[..., :14].abs().amax(dim=1)
                torch.testing.assert_close(peaks, torch.full_like(peaks, 127), atol=0.2, rtol=0)
                projected[:, :14] = projected[:, :14].round().clamp(-127, 127)
            self.assertEqual(stats["cache_bytes_per_token"], 18 if quantized else 32)
            torch.testing.assert_close(
                projected[:, 14:], x @ prepared["rotated_k"][:2].mT,
                rtol=0.002, atol=0.005,
            )
            for latent, up, weight, samples, basis, expand in (
                (projected[:, :6], bk, prepared["rotated_k"][2:],
                 prepared["k_nope"], prepared["k_vectors"], prepared["k_up_nope"]),
                (projected[:, 6:14], bv, v,
                 prepared["value"], prepared["v_vectors"], prepared["v_up"]),
            ):
                reference = x @ weight.mT @ basis
                if quantized:
                    scale = (samples @ basis).abs().amax(dim=0) / 127
                    reference = (reference / scale).round().clamp(-127, 127) * scale
                expected = reference @ basis.mT @ expand.mT
                relative = (latent @ up.float().mT - expected).norm() / expected.norm()
                self.assertLess(relative, 0.01 if quantized else 0.001)

    def test_care_full_rank_preserves_expanded_k_and_v(self):
        torch.manual_seed(29)
        heads, kv_heads, head_dim = 4, 2, 4
        hidden, rope_dim, freqfold = 12, 2, 2
        rank_k = kv_heads * head_dim - rope_dim
        rank_v = kv_heads * head_dim
        q_weight = torch.randn(heads * head_dim, hidden)
        k_weight = torch.randn(kv_heads * head_dim, hidden)
        v_weight = torch.randn(kv_heads * head_dim, hidden)
        inputs = [torch.randn(1, 96, hidden)]
        keys = [
            (
                inputs[0] @ k_weight.mT
            ).reshape(1, -1, kv_heads * head_dim)
        ]
        values = [
            (
                inputs[0] @ v_weight.mT
            ).reshape(1, -1, kv_heads * head_dim)
        ]
        prepared = transmla.prepare_care_layer(
            q_weight,
            k_weight,
            v_weight,
            keys,
            values,
            heads,
            kv_heads,
            head_dim,
            rope_dim,
            freqfold,
        )
        _, kv_a, kv_b_k, kv_b_v, stats = (
            transmla.convert_care_layer(
                prepared,
                inputs,
                rank_k,
                rank_v,
                1e-3,
            )
        )
        x = inputs[0].reshape(-1, hidden)
        latent = x @ kv_a.mT
        actual_k = (
            latent[:, :rank_k] @ kv_b_k.mT
        ).reshape(-1, heads, head_dim)
        actual_v = (
            latent[:, rank_k:rank_k + rank_v] @ kv_b_v.mT
        ).reshape(-1, heads, head_dim)
        expected_k = (
            prepared["k_nope"] @ prepared["k_up_nope"].mT
        ).reshape(-1, heads, head_dim)
        expected_v = (
            prepared["value"] @ prepared["v_up"].mT
        ).reshape(-1, heads, head_dim)
        torch.testing.assert_close(
            actual_k, expected_k, rtol=2e-3, atol=2e-3
        )
        torch.testing.assert_close(
            actual_v, expected_v, rtol=2e-3, atol=2e-3
        )
        self.assertLess(stats["k_activation_error"], 0.01)
        self.assertLess(stats["v_activation_error"], 0.01)

    def test_granite_8b_contract_is_a_half_cache_profile(self):
        rank, rope_dim = 896, 128
        self.assertEqual(rank + rope_dim, 1024)
        self.assertEqual((rank + rope_dim) * 2, 2048)
        ranks = [(448, 448)] * 40
        entries = transmla.output_entries(ranks, rope_dim)
        self.assertEqual(len(entries), 403)
        shapes = dict(entries)
        self.assertEqual(shapes["blk.0.attn_q.weight"], (8192, 4096))
        self.assertEqual(shapes["blk.0.attn_kv_a.weight"], (1024, 4096))
        self.assertEqual(shapes["blk.0.attn_kv_b_k.weight"], (4096, 448))
        self.assertEqual(shapes["blk.0.attn_kv_b_v.weight"], (4096, 448))
        config = dict(transmla.MODEL)
        config.pop("head_dim")
        transmla.validate_config(config)

    def test_writer_emits_complete_page_aligned_aot(self):
        small = {
            "hidden_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "intermediate_size": 6,
            "vocab_size": 8,
        }
        rank_k, rank_v, rope_dim = 2, 2, 1
        ranks = [(rank_k, rank_v)]

        class FakeSource:
            tensors = {
                "model.embed_tokens.weight": torch.randn(8, 4),
                "model.norm.weight": torch.randn(4),
                "lm_head.weight": torch.randn(8, 4),
                "model.layers.0.input_layernorm.weight":
                    torch.randn(4),
                "model.layers.0.self_attn.o_proj.weight":
                    torch.randn(4, 4),
                "model.layers.0.post_attention_layernorm.weight":
                    torch.randn(4),
                "model.layers.0.mlp.gate_proj.weight":
                    torch.randn(6, 4),
                "model.layers.0.mlp.up_proj.weight":
                    torch.randn(6, 4),
                "model.layers.0.mlp.down_proj.weight":
                    torch.randn(4, 6),
            }

            def get(self, name):
                return self.tensors[name]

        transformed = {
            (0, "attn_q.weight"): torch.randn(6, 4),
            (0, "attn_kv_a.weight"): torch.randn(5, 4),
            (0, "attn_kv_b_k.weight"): torch.randn(4, 2),
            (0, "attn_kv_b_v.weight"): torch.randn(4, 2),
        }
        with mock.patch.dict(transmla.MODEL, small, clear=True):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "granite.aot"
                transmla.write_aot(
                    output, FakeSource(), transformed, ranks, rope_dim
                )
                raw = output.read_bytes()
        magic, version, count, _, total, _ = struct.unpack(
            "<4sIIIQQ", raw[:32]
        )
        self.assertEqual((magic, version, count), (b"AOTW", 1, 13))
        self.assertEqual(total, len(raw))
        for index in range(count):
            entry = raw[32 + index * 64:32 + (index + 1) * 64]
            offset, size = struct.unpack("<QQ", entry[48:64])
            self.assertEqual(offset % 16384, 0)
            self.assertLessEqual(offset + size, total)


if __name__ == "__main__":
    unittest.main()
