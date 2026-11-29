#!/usr/bin/env python3
"""A float32 NumPy forward pass of the Qwen3.5 vision tower, read from Moirai AOT vision weights.

This is the specification the Metal tower is checked against, and it holds the image arithmetic the input
frontend has to reproduce: how an image is resized, normalized and cut into patches, which patches the
learned position table is interpolated for, and the 2D rotary angles. Slow and meant for short inputs.

    python3 vision_reference.py --weights qwen3_5_vision_aot.bin --config config.json --image picture.png
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import convert_safetensors_aot as text  # noqa: E402
import convert_vision_aot as convert  # noqa: E402

IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
LAYER_NORM_EPS = 1e-6


def load_weights(path, dims):
    """Tensors of a vision AOT file as float32, shaped as the converter's targets are."""
    data = np.memmap(path, dtype="u1", mode="r")
    magic, version, count, _, _, _ = struct.unpack_from("<4sIIIQQ", data, 0)
    if magic != b"AOTW" or version != 1:
        raise ValueError("not a Moirae AOT weights file")
    shapes = {target.name: target.shape for target in convert.build_targets(dims, None)}
    weights = {}
    for index in range(count):
        name, kind, _, offset, size = struct.unpack_from(
            "<40sIIQQ", data, text.HEADER_SIZE + index * text.TENSOR_ENTRY_SIZE)
        name = name.rstrip(b"\0").decode("ascii")
        raw = bytes(data[offset:offset + size])
        dtype = "<f4" if kind == text.GGML_TYPE_F32 else "<f2"
        weights[name] = np.frombuffer(raw, dtype=dtype).astype(np.float32).reshape(shapes[name])
    return weights


# ---- the image, as the processor makes it -------------------------------------------------------

def smart_resize(height, width, factor, min_pixels, max_pixels):
    """The size an image is resized to: multiples of `factor`, within the pixel limits, same proportions."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    new_height = round(height / factor) * factor
    new_width = round(width / factor) * factor
    if new_height * new_width > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        new_height = max(factor, math.floor(height / beta / factor) * factor)
        new_width = max(factor, math.floor(width / beta / factor) * factor)
    elif new_height * new_width < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        new_height = math.ceil(height * beta / factor) * factor
        new_width = math.ceil(width * beta / factor) * factor
    return new_height, new_width


def patchify(pixels, dims):
    """Patches of an RGB image already resized to a multiple of patch * merge: float32 [H, W, 3] in 0..255.

    Returns [grid_h * grid_w, patch_values] (normalized; the frame repeated over the temporal patch) in the
    order the tower reads them: 2x2 blocks of neighbouring patches together, as the processor writes them.
    """
    height, width, _ = pixels.shape
    patch, merge = dims.patch, dims.merge
    if height % (patch * merge) or width % (patch * merge):
        raise ValueError("the image size must be a multiple of patch * merge")
    mean = np.asarray(IMAGE_MEAN, np.float32)
    std = np.asarray(IMAGE_STD, np.float32)
    normalized = (pixels.astype(np.float32) / 255.0 - mean) / std            # [H, W, C]
    grid_h, grid_w = height // patch, width // patch
    blocks = normalized.transpose(2, 0, 1).reshape(
        3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
    blocks = blocks.transpose(1, 4, 2, 5, 0, 3, 6)                           # by, bx, my, mx, c, y, x
    patches = np.repeat(blocks[:, :, :, :, :, None], dims.temporal, axis=5)  # the one frame in every slot
    return np.ascontiguousarray(patches.reshape(grid_h * grid_w, dims.patch_values)), grid_h, grid_w


def block_order_positions(grid_h, grid_w, merge):
    """(row, column) of each patch, in the 2x2-block order the patches are stored in."""
    rows, cols = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
    shape = (grid_h // merge, merge, grid_w // merge, merge)
    rows = rows.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)
    cols = cols.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)
    return rows, cols


def interpolate_positions(table, grid_h, grid_w, dims):
    """The learned position table (a square grid) resampled to this image's grid, bilinear with the corners
    aligned, for each patch in block order. [grid_h * grid_w, hidden]."""
    side = dims.grid

    def taps(index, size):
        source = index * (side - 1) / max(size - 1, 1)
        low = np.floor(source).astype(np.int64)
        fraction = (source - low).astype(np.float32)
        return np.stack([np.clip(low, 0, side - 1), np.clip(low + 1, 0, side - 1)], 1), \
            np.stack([1 - fraction, fraction], 1)

    rows, cols = block_order_positions(grid_h, grid_w, dims.merge)
    row_taps, row_weights = taps(rows.astype(np.float32), grid_h)
    col_taps, col_weights = taps(cols.astype(np.float32), grid_w)
    out = np.zeros((rows.size, dims.hidden), np.float32)
    for i in range(2):
        for j in range(2):
            out += (row_weights[:, i] * col_weights[:, j])[:, None] * \
                table[row_taps[:, i] * side + col_taps[:, j]]
    return out


def rotary(grid_h, grid_w, dims):
    """cos and sin [patches, head_dim] of the 2D rotary embedding, for patches in block order.

    Half of the rotated width follows the row and half the column: frequencies of the row, then of the
    column, repeated once more for the second half of the head (the rotate-half layout).
    """
    spatial = dims.head_dim // 2
    inverse = 1.0 / (dims.rope_theta ** (np.arange(0, spatial, 2, dtype=np.float32) / spatial))
    rows, cols = block_order_positions(grid_h, grid_w, dims.merge)
    angles = np.concatenate([rows[:, None] * inverse, cols[:, None] * inverse], axis=1).astype(np.float32)
    angles = np.concatenate([angles, angles], axis=1)
    return np.cos(angles), np.sin(angles)


# ---- the tower ------------------------------------------------------------------------------------

def layer_norm(x, weight, bias):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    return centered / np.sqrt((centered * centered).mean(axis=-1, keepdims=True) + LAYER_NORM_EPS) * weight + bias


def gelu_tanh(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_exact(x):
    return 0.5 * x * (1.0 + np.frompyfunc(math.erf, 1, 1)(x / math.sqrt(2.0)).astype(np.float32))


def rotate_half(x):
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def encode(patches, grid_h, grid_w, weights, dims, frames=1):
    """Image features [frames * grid_h * grid_w / merge^2, out_hidden] of patches [frames * grid_h * grid_w, ...].

    Each frame attends only to itself.
    """
    count = patches.shape[0]
    per_frame = grid_h * grid_w
    x = patches @ weights["v.patch_embd.weight"].T + weights["v.patch_embd.bias"]
    x = x + np.tile(interpolate_positions(weights["v.pos_embd.weight"], grid_h, grid_w, dims), (frames, 1))
    cos, sin = rotary(grid_h, grid_w, dims)
    cos, sin = np.tile(cos, (frames, 1))[:, None, :], np.tile(sin, (frames, 1))[:, None, :]
    scale = 1.0 / math.sqrt(dims.head_dim)
    for block in range(dims.depth):
        prefix = f"v.blk.{block}."
        h = layer_norm(x, weights[prefix + "ln1.weight"], weights[prefix + "ln1.bias"])
        qkv = h @ weights[prefix + "attn_qkv.weight"].T + weights[prefix + "attn_qkv.bias"]
        q, k, v = qkv.reshape(count, 3, dims.heads, dims.head_dim).transpose(1, 0, 2, 3)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        out = np.empty_like(q)
        for first in range(0, count, per_frame):
            window = slice(first, first + per_frame)
            scores = np.einsum("ihd,jhd->hij", q[window], k[window]) * scale
            scores -= scores.max(axis=-1, keepdims=True)
            weightsum = np.exp(scores)
            weightsum /= weightsum.sum(axis=-1, keepdims=True)
            out[window] = np.einsum("hij,jhd->ihd", weightsum, v[window])
        x = x + out.reshape(count, -1) @ weights[prefix + "attn_out.weight"].T + weights[prefix + "attn_out.bias"]
        h = layer_norm(x, weights[prefix + "ln2.weight"], weights[prefix + "ln2.bias"])
        h = gelu_tanh(h @ weights[prefix + "ffn_up.weight"].T + weights[prefix + "ffn_up.bias"])
        x = x + h @ weights[prefix + "ffn_down.weight"].T + weights[prefix + "ffn_down.bias"]
    x = layer_norm(x, weights["v.merger.norm.weight"], weights["v.merger.norm.bias"])
    x = x.reshape(-1, dims.merged)
    x = gelu_exact(x @ weights["v.merger.fc1.weight"].T + weights["v.merger.fc1.bias"])
    return x @ weights["v.merger.fc2.weight"].T + weights["v.merger.fc2.bias"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path, help="an image already a multiple of 32 on both sides")
    parser.add_argument("--output", type=Path, help="write the features as .npy")
    args = parser.parse_args()
    from PIL import Image

    dims = convert.VisionDimensions(json.loads(args.config.read_text()))
    weights = load_weights(args.weights, dims)
    pixels = np.asarray(Image.open(args.image).convert("RGB"))
    patches, grid_h, grid_w = patchify(pixels, dims)
    features = encode(patches, grid_h, grid_w, weights, dims)
    print(f"grid {grid_h}x{grid_w}: {features.shape[0]} tokens of {features.shape[1]}, "
          f"mean {features.mean():.4f}, std {features.std():.4f}")
    if args.output:
        np.save(args.output, features)


if __name__ == "__main__":
    main()
