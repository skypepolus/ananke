#!/usr/bin/env python3
"""Stream Muse Glimmer's INT4 mmproj GGUF into FP16/FP32 Moirae vision AOT.

The official mmproj keeps Q/K/output/MLP-up matrices in Q4_1, V/down matrices
in Q8_0, and projector matrices in BF16. This converter preserves F32
norms/biases and dequantizes the matrices losslessly onto their published
quantization grid, then stores FP16 values for the Metal vision tower. No
re-quantization and no full file-sized intermediate is used.
"""

import argparse
import hashlib
import os
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_gguf_aot import (
    AOT_ENTRY,
    AOT_HEADER,
    CHUNK_BYTES,
    GGUF,
    PAGE_SIZE,
    Tensor,
    _source,
    align,
)


OFFICIAL_MMPROJ = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
OFFICIAL_MMPROJ_SIZE = 1664293760
OFFICIAL_MMPROJ_SHA256 = (
    "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"
)
OFFICIAL_AOT_SIZE = 3851386880
OFFICIAL_AOT_SHA256 = (
    "d302adf711b5892d3cdc042be439254b48885847a1ef0e1c90332d7607c822d4"
)

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_1 = 3
GGML_Q8_0 = 8
GGML_BF16 = 30
TYPES = {
    GGML_F32: (1, 4),
    GGML_F16: (1, 2),
    GGML_Q4_1: (32, 20),
    GGML_Q8_0: (32, 34),
    GGML_BF16: (1, 2),
}

VISION_METADATA = {
    "general.architecture": "clip",
    "clip.vision.attention.head_count": 16,
    "clip.vision.block_count": 50,
    "clip.vision.embedding_length": 1536,
    "clip.vision.feed_forward_length": 8960,
    "clip.vision.image_mean": [0.5, 0.5, 0.5],
    "clip.vision.image_size": 896,
    "clip.vision.image_std": [0.5, 0.5, 0.5],
    "clip.vision.patch_size": 14,
    "clip.vision.projection_dim": 6656,
    "clip.vision.projector_type": "muse-glimmer-1.5",
    "clip.vision.spatial_merge_size": 2,
}


@dataclass(frozen=True)
class VisionLayout:
    source: Tensor
    output_type: int
    size_bytes: int
    offset: int


@dataclass(frozen=True)
class VisionConversion:
    sha256: str
    size_bytes: int
    tensor_count: int
    source_bytes: int


def muse_vision_inventory():
    """Exact 810-tensor inventory in the official Muse 1.5 mmproj."""
    expected = {
        "v.patch_embd.weight": (4, 14 * 14 * 3 * 1536, GGML_F32),
        "v.patch_embd.weight.1": (4, 14 * 14 * 3 * 1536, GGML_F32),
        "v.pre_ln.bias": (1, 1536, GGML_F32),
        "v.pre_ln.weight": (1, 1536, GGML_F32),
        "v.position_embd.weight": (2, 1536 * 1024, GGML_F32),
        "v.post_ln.bias": (1, 1536, GGML_F32),
        "v.post_ln.weight": (1, 1536, GGML_F32),
        "mm.0.weight": (2, 6144 * 4096, GGML_BF16),
        "mm.1.weight": (2, 4096 * 4096, GGML_BF16),
        "mm.2.weight": (2, 4096 * 6656, GGML_BF16),
    }
    suffixes = {
        "attn_k.bias": (1, 1536, GGML_F32),
        "attn_k.weight": (2, 1536 * 1536, GGML_Q4_1),
        "attn_out.bias": (1, 1536, GGML_F32),
        "attn_out.weight": (2, 1536 * 1536, GGML_Q4_1),
        "attn_q.bias": (1, 1536, GGML_F32),
        "attn_q.weight": (2, 1536 * 1536, GGML_Q4_1),
        "attn_v.bias": (1, 1536, GGML_F32),
        "attn_v.weight": (2, 1536 * 1536, GGML_Q8_0),
        "ln1.bias": (1, 1536, GGML_F32),
        "ln1.weight": (1, 1536, GGML_F32),
        "ln2.bias": (1, 1536, GGML_F32),
        "ln2.weight": (1, 1536, GGML_F32),
        "ffn_up.bias": (1, 8960, GGML_F32),
        "ffn_up.weight": (2, 1536 * 8960, GGML_Q4_1),
        "ffn_down.bias": (1, 1536, GGML_F32),
        "ffn_down.weight": (2, 8960 * 1536, GGML_Q8_0),
    }
    for block in range(50):
        for suffix, descriptor in suffixes.items():
            expected["v.blk.%d.%s" % (block, suffix)] = descriptor
    return expected


def validate_muse_vision(gguf):
    if gguf.size != OFFICIAL_MMPROJ_SIZE:
        raise ValueError("source size is not the pinned Muse 1.5 mmproj")
    expected = muse_vision_inventory()
    for key, value in VISION_METADATA.items():
        if gguf.metadata.get(key) != value:
            raise ValueError(
                "Muse vision metadata %s changed: %r" %
                (key, gguf.metadata.get(key)))
    epsilon = gguf.metadata.get(
        "clip.vision.attention.layer_norm_epsilon")
    if epsilon is None or abs(epsilon - 1e-5) > 1e-9:
        raise ValueError(
            "Muse vision layer normalization epsilon changed: %r" %
            (epsilon,))
    actual = {tensor.name: tensor for tensor in gguf.tensors}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(
            "Muse vision tensor inventory mismatch: missing %d%s, extra %d%s" %
            (len(missing), " (%s)" % ", ".join(missing[:3]) if missing else "",
             len(extra), " (%s)" % ", ".join(extra[:3]) if extra else ""))
    for name, (rank, values, source_type) in expected.items():
        tensor = actual[name]
        if (len(tensor.shape) != rank or tensor.values != values or
                tensor.ggml_type != source_type):
            raise ValueError(
                "%s has shape/type %r/%d, expected rank %d, %d values, type %d" %
                (name, tensor.shape, tensor.ggml_type, rank, values,
                 source_type))


def _output_type(tensor):
    source_type = tensor.ggml_type
    if (source_type == GGML_F32 and
            tensor.name in (
                "v.patch_embd.weight", "v.patch_embd.weight.1",
                "v.position_embd.weight")):
        return GGML_F16
    if source_type == GGML_F32:
        return GGML_F32
    if source_type in (GGML_F16, GGML_Q4_1, GGML_Q8_0, GGML_BF16):
        return GGML_F16
    raise ValueError("unsupported Muse vision source type %d" % source_type)


def _layout(tensors):
    result = []
    offset = align(AOT_HEADER.size + len(tensors) * AOT_ENTRY.size)
    for tensor in tensors:
        output_type = _output_type(tensor)
        width = 4 if output_type == GGML_F32 else 2
        size = tensor.values * width
        result.append(VisionLayout(tensor, output_type, size, offset))
        offset = align(offset + size)
    return result, offset


def _half(raw):
    return np.frombuffer(raw, dtype="<f2")


def _bf16(raw):
    values = np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
    return values.view("<f4")


def _q4_1_blocks(raw):
    data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
    scales = data[:, 0:2].copy().view("<f2").astype("<f4")
    minimums = data[:, 2:4].copy().view("<f2").astype("<f4")
    packed = data[:, 4:20]
    low = packed & 0x0f
    high = packed >> 4
    quantized = np.empty((len(data), 32), dtype="<f4")
    quantized[:, 0::2] = low
    quantized[:, 1::2] = high
    return quantized * scales + minimums


def _q8_0_blocks(raw):
    data = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    scales = data[:, 0:2].copy().view("<f2").astype("<f4")
    values = data[:, 2:].view("<i1").astype("<f4")
    return values * scales


def _copy_tensor(source, destination, digest, tensor, chunk_bytes):
    source.seek(tensor.data_offset)
    source_type = tensor.ggml_type
    values_per_chunk = (
        32 * max(1, chunk_bytes // 34)
        if source_type in (GGML_Q4_1, GGML_Q8_0)
        else max(1, chunk_bytes // TYPES[source_type][1])
    )
    remaining = tensor.values
    while remaining:
        values = min(remaining, values_per_chunk)
        if source_type == GGML_Q4_1:
            values -= values % 32
            raw_bytes = values // 32 * 20
        elif source_type == GGML_Q8_0:
            values -= values % 32
            raw_bytes = values // 32 * 34
        else:
            raw_bytes = values * TYPES[source_type][1]
        raw = source.read(raw_bytes)
        if len(raw) != raw_bytes:
            raise ValueError("short read from %s" % tensor.name)
        if source_type == GGML_F32:
            encoded = (
                np.frombuffer(raw, dtype="<f4").astype("<f2").tobytes()
                if _output_type(tensor) == GGML_F16 else raw)
        elif source_type == GGML_F16:
            encoded = raw
        elif source_type == GGML_BF16:
            encoded = _bf16(raw).astype("<f2").tobytes()
        elif source_type == GGML_Q4_1:
            encoded = _q4_1_blocks(raw).astype("<f2").tobytes()
        elif source_type == GGML_Q8_0:
            encoded = _q8_0_blocks(raw).astype("<f2").tobytes()
        else:
            raise ValueError("unsupported Muse vision type %d" % source_type)
        destination.write(encoded)
        digest.update(encoded)
        remaining -= values


def convert(source_name, output, provider=None, chunk_bytes=CHUNK_BYTES,
            header_buffer=1024 * 1024, validate=True, progress=None):
    if chunk_bytes <= 0:
        raise ValueError("payload chunk size must be positive")
    output = Path(output)
    source, source_size = _source(source_name, provider)
    try:
        gguf = GGUF(source, source_size, header_buffer)
        if validate:
            validate_muse_vision(gguf)
        layout, total_size = _layout(gguf.tensors)
        if validate and total_size != OFFICIAL_AOT_SIZE:
            raise ValueError(
                "Muse vision AOT layout is %d bytes, expected %d" %
                (total_size, OFFICIAL_AOT_SIZE))
        digest = hashlib.sha256()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as destination:
            header = AOT_HEADER.pack(
                b"AOTW", 1, len(layout), 0, total_size, 0)
            destination.write(header)
            digest.update(header)
            for item in layout:
                encoded_name = item.source.name.encode("ascii")
                if len(encoded_name) >= 40:
                    raise ValueError(
                        "Muse vision tensor name is too long: %s" %
                        item.source.name)
                entry = AOT_ENTRY.pack(
                    encoded_name.ljust(40, b"\0"), item.output_type,
                    len(item.source.shape), item.offset, item.size_bytes)
                destination.write(entry)
                digest.update(entry)
            position = destination.tell()
            source_bytes = 0
            for index, item in enumerate(layout, 1):
                padding = b"\0" * (item.offset - position)
                destination.write(padding)
                digest.update(padding)
                _copy_tensor(
                    source, destination, digest, item.source, chunk_bytes)
                source_bytes += item.source.size_bytes
                position = destination.tell()
                if progress is not None:
                    progress(item.source.name, index, len(layout))
            padding = b"\0" * (total_size - position)
            destination.write(padding)
            digest.update(padding)
            destination.flush()
            os.fsync(destination.fileno())
        if output.stat().st_size != total_size:
            raise ValueError("Muse vision AOT has the wrong final size")
        return VisionConversion(
            digest.hexdigest(), total_size, len(layout), source_bytes)
    finally:
        source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=16)
    parser.add_argument("--skip-validation", action="store_true")
    arguments = parser.parse_args()

    def progress(name, done, total):
        if done % 50 == 0 or done == total:
            print("%d/%d %s" % (done, total, name))

    handle, temporary = tempfile.mkstemp(
        prefix=".%s-" % arguments.output.name, dir=arguments.output.parent)
    os.close(handle)
    temporary = Path(temporary)
    try:
        result = convert(
            arguments.input, temporary,
            chunk_bytes=arguments.chunk_mib * 1024 * 1024,
            validate=not arguments.skip_validation, progress=progress)
        os.replace(temporary, arguments.output)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(
        "Export completed: %s (%d tensors, sha256 %s)" %
        (arguments.output, result.tensor_count, result.sha256))


if __name__ == "__main__":
    main()
