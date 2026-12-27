#!/usr/bin/env python3
"""Export one real RWKV-7 block as a native Metal fixture."""

import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import RWKV7Reference, RWKV7Weights  # noqa: E402


WEIGHTS = (
    "x_r", "x_w", "x_k", "x_v", "x_a", "x_g",
    "w0", "w1", "w2", "a0", "a1", "a2",
    "g1", "g2", "v0", "v1", "v2",
    "k_k", "k_a", "r_k", "receptance.weight", "key.weight",
    "value.weight", "ln_x.weight", "ln_x.bias", "output.weight",
)


def write_array(directory, name, value, dtype):
    np.asarray(value, dtype=dtype, order="C").tofile(directory / f"{name}.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aot", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--token-id", type=int, default=33155)
    parser.add_argument("--layer", type=int, default=6)
    args = parser.parse_args()
    model = RWKV7Reference(RWKV7Weights(args.aot))
    config = model.config
    if not 0 <= args.layer < config["num_hidden_layers"]:
        raise SystemExit("layer is outside the model")
    captured = {}
    attention = model.attention
    feed_forward = model.feed_forward
    layer_norm = model.layer_norm
    attention_norm_weight = model.tensor(
        f"blk.{args.layer}.attn_norm.weight"
    )

    def capture(x, layer, first_value, state):
        if layer != args.layer:
            return attention(x, layer, first_value, state)
        captured.update({
            "x": x.copy(),
            "first_value": first_value.copy(),
            "previous": state.time_shift[layer].copy(),
            "state": state.time_matrix[layer].copy(),
        })
        output, next_first = attention(x, layer, first_value, state)
        captured.update({
            "output": output.copy(),
            "next_first": next_first.copy(),
            "next_state": state.time_matrix[layer].copy(),
        })
        return output, next_first

    def capture_channel(x, layer, state):
        if layer != args.layer:
            return feed_forward(x, layer, state)
        captured.update({
            "block_residual": x.copy(),
            "previous_channel": state.channel[layer].copy(),
        })
        output = feed_forward(x, layer, state)
        captured.update({
            "block_output": output.copy(),
            "next_channel": state.channel[layer].copy(),
        })
        return output

    def capture_layer_norm(value, weight, bias, epsilon):
        if np.array_equal(weight, attention_norm_weight) and \
                "block_input" not in captured:
            captured["block_input"] = np.asarray(value).copy()
        return layer_norm(value, weight, bias, epsilon)

    model.attention = capture
    model.feed_forward = capture_channel
    model.layer_norm = capture_layer_norm
    model.step(args.token_id)
    if "output" not in captured:
        raise SystemExit("selected layer was not executed")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    hidden = config["hidden_size"]
    dimensions = (
        hidden,
        config["intermediate_size"],
        config["num_heads"],
        config["head_dim"],
        config["decay_low_rank_dim"],
        config["a_low_rank_dim"],
        config["gate_low_rank_dim"],
        config["v_low_rank_dim"],
        int(args.layer != 0),
    )
    (args.output_dir / "dimensions.bin").write_bytes(
        struct.pack("<9If", *dimensions, config["norm_eps"])
    )
    for name in (
        "x", "first_value", "previous", "state", "output",
        "next_first", "next_state", "block_input", "block_residual",
        "previous_channel", "block_output", "next_channel",
    ):
        write_array(
            args.output_dir, name, captured[name], np.float32
        )
    prefix = f"blk.{args.layer}.attn."
    for name in WEIGHTS:
        safe_name = name.replace(".", "_")
        write_array(
            args.output_dir, safe_name,
            model.tensor(prefix + name), np.float16
        )
    block_prefix = f"blk.{args.layer}."
    for name in (
        "attn_norm.weight", "attn_norm.bias",
        "ffn_norm.weight", "ffn_norm.bias",
        "ffn.x_k", "ffn.key.weight", "ffn.value.weight",
    ):
        safe_name = name.replace(".", "_")
        write_array(
            args.output_dir, safe_name,
            model.tensor(block_prefix + name), np.float16
        )
    (args.output_dir / "fixture.json").write_text(
        json.dumps({
            "token_id": args.token_id,
            "layer": args.layer,
            "use_value_mix": args.layer != 0,
        }, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
