#!/usr/bin/env python3
"""Convert the vision tower of a Qwen3.5-architecture checkpoint (Qwen3.8-27B) into Moirae AOT weights.

The language model is written by convert_safetensors_aot.py; this writes the part it skips, the
model.visual.* tensors, to a file of its own (qwen3_5_vision_aot.bin) in the same AOT container, so the
text weights and their quantization stay as they are. Everything is FP16 (matrices) or FP32 (biases and
norms): the tower is small (about 0.8 GB), and fc2 of each block has 4304 inputs, which is not a multiple
of the 32 that Q8_0 blocks need.

Tensor names (v.blk.N.* for block N):

  v.patch_embd.weight   [hidden, 3 * temporal * patch * patch]   the Conv3d, flattened as c, t, y, x
  v.patch_embd.bias     [hidden]
  v.pos_embd.weight     [grid * grid, hidden]                    the learned position table
  v.blk.N.ln1.weight/bias, v.blk.N.ln2.weight/bias             [hidden]
  v.blk.N.attn_qkv.weight [3 * hidden, hidden], .bias          rows laid out as q, k, v, each by head
  v.blk.N.attn_out.weight [hidden, hidden], .bias
  v.blk.N.ffn_up.weight   [intermediate, hidden], .bias        (linear_fc1)
  v.blk.N.ffn_down.weight [hidden, intermediate], .bias        (linear_fc2)
  v.merger.norm.weight/bias [hidden]
  v.merger.fc1.weight   [hidden * merge^2, hidden * merge^2], .bias
  v.merger.fc2.weight   [out_hidden, hidden * merge^2], .bias
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_safetensors_aot as text  # noqa: E402

DEFAULT_ROPE_THETA = 10000.0


class VisionDimensions:
    """The sizes of the vision tower, from the `vision_config` of config.json."""

    def __init__(self, config):
        vision = config.get("vision_config")
        if not isinstance(vision, dict):
            raise ValueError("config.json has no vision_config")
        try:
            self.depth = int(vision["depth"])
            self.hidden = int(vision["hidden_size"])
            self.intermediate = int(vision["intermediate_size"])
            self.heads = int(vision["num_heads"])
            self.channels = int(vision.get("in_channels", 3))
            self.patch = int(vision["patch_size"])
            self.temporal = int(vision.get("temporal_patch_size", 2))
            self.merge = int(vision.get("spatial_merge_size", 2))
            self.out_hidden = int(vision["out_hidden_size"])
            self.positions = int(vision["num_position_embeddings"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"vision_config is incomplete: {error}") from error
        if vision.get("deepstack_visual_indexes"):
            raise ValueError("deepstack visual features are not supported")
        if vision.get("hidden_act", "gelu_pytorch_tanh") != "gelu_pytorch_tanh":
            raise ValueError("only the gelu_pytorch_tanh activation is supported")
        self.grid = int(round(self.positions ** 0.5))
        rope = vision.get("rope_parameters") or {}
        self.rope_theta = float(rope.get("rope_theta", DEFAULT_ROPE_THETA))
        if self.grid * self.grid != self.positions:
            raise ValueError("num_position_embeddings is not a square")
        if self.hidden % self.heads or (self.hidden // self.heads) % 4:
            raise ValueError("the head size must be a multiple of 4 for the 2D rotary embedding")
        self.head_dim = self.hidden // self.heads
        self.patch_values = self.channels * self.temporal * self.patch * self.patch
        self.merged = self.hidden * self.merge * self.merge

    def as_dict(self):
        return dict(vars(self))


def build_targets(dims, checkpoint):
    """The tensors of the vision AOT file, each with a producer of its float32 values."""
    targets = []

    def add(name, kind, shape, source, source_shape=None):
        expected = list(source_shape or shape)
        if checkpoint is not None and checkpoint.shape(source) != expected:
            raise ValueError(f"{source} has shape {checkpoint.shape(source)}, expected {expected}")

        def produce(chunk_values):
            if checkpoint is None:
                raise ValueError("no checkpoint")
            yield from checkpoint.stream(source, chunk_values)

        targets.append(text.Target(name, kind, shape, produce))

    visual = "model.visual."
    add("v.patch_embd.weight", "matrix", [dims.hidden, dims.patch_values], visual + "patch_embed.proj.weight",
        [dims.hidden, dims.channels, dims.temporal, dims.patch, dims.patch])
    add("v.patch_embd.bias", "f32", [dims.hidden], visual + "patch_embed.proj.bias")
    add("v.pos_embd.weight", "matrix", [dims.positions, dims.hidden], visual + "pos_embed.weight")
    for block in range(dims.depth):
        source = f"{visual}blocks.{block}."
        for norm, name in (("norm1", "ln1"), ("norm2", "ln2")):
            add(f"v.blk.{block}.{name}.weight", "f32", [dims.hidden], f"{source}{norm}.weight")
            add(f"v.blk.{block}.{name}.bias", "f32", [dims.hidden], f"{source}{norm}.bias")
        for name, module, shape in (
                ("attn_qkv", "attn.qkv", [3 * dims.hidden, dims.hidden]),
                ("attn_out", "attn.proj", [dims.hidden, dims.hidden]),
                ("ffn_up", "mlp.linear_fc1", [dims.intermediate, dims.hidden]),
                ("ffn_down", "mlp.linear_fc2", [dims.hidden, dims.intermediate])):
            add(f"v.blk.{block}.{name}.weight", "matrix", shape, f"{source}{module}.weight")
            add(f"v.blk.{block}.{name}.bias", "f32", [shape[0]], f"{source}{module}.bias")
    add("v.merger.norm.weight", "f32", [dims.hidden], visual + "merger.norm.weight")
    add("v.merger.norm.bias", "f32", [dims.hidden], visual + "merger.norm.bias")
    add("v.merger.fc1.weight", "matrix", [dims.merged, dims.merged], visual + "merger.linear_fc1.weight")
    add("v.merger.fc1.bias", "f32", [dims.merged], visual + "merger.linear_fc1.bias")
    add("v.merger.fc2.weight", "matrix", [dims.out_hidden, dims.merged], visual + "merger.linear_fc2.weight")
    add("v.merger.fc2.bias", "f32", [dims.out_hidden], visual + "merger.linear_fc2.bias")
    return targets


def convert(input_dir, output, chunk_values=32 * 1024 * 1024, progress=None, provider=None):
    """Writes the vision AOT file and returns its VisionDimensions."""
    import struct

    input_dir, output = Path(input_dir), Path(output)
    dims = VisionDimensions(text.load_json(input_dir / "config.json"))
    checkpoint = text.Checkpoint(input_dir, provider)
    targets = build_targets(dims, checkpoint)
    offset = text.align_offset(text.HEADER_SIZE + len(targets) * text.TENSOR_ENTRY_SIZE)
    for target in targets:
        target.type = text.target_type(target, "fp16", dims.depth)
        target.offset, target.size = offset, text.stored_size(target, "fp16", dims.depth)
        offset = text.align_offset(offset + target.size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as destination:
        destination.write(struct.pack("<4sIIIQQ", b"AOTW", 1, len(targets), 0, offset, 0))
        for target in targets:
            destination.write(struct.pack("<40sIIQQ", target.name.encode("ascii").ljust(40, b"\0"),
                                          target.type, 0, target.offset, target.size))
        position = destination.tell()
        for index, target in enumerate(targets, 1):
            destination.write(b"\0" * (target.offset - position))
            written = 0
            for values in target.produce(chunk_values):
                data = text.encode(values, target, "fp16")
                destination.write(data)
                written += len(data)
            if written != target.size:
                raise ValueError(f"{target.name}: wrote {written} bytes, expected {target.size}")
            position = destination.tell()
            if progress is not None:
                progress(target.name, index, len(targets))
        destination.write(b"\0" * (offset - position))
    return dims


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    def progress(name, index, total):
        if index % 50 == 0 or index == total:
            print(f"  {index}/{total} {name}", file=sys.stderr)

    try:
        convert(args.input_dir, args.output, progress=progress)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output}")


if __name__ == "__main__":
    main()
