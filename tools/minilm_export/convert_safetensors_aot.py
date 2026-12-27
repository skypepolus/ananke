#!/usr/bin/env python3
"""Convert all-MiniLM-L6-v2 Safetensors into native FP32 weights."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np
from safetensors import safe_open


MAGIC = b"MINILM01"
HEADER = struct.Struct("<8sII32s16s")
CONFIG = {
    "model_type": "bert",
    "hidden_size": 384,
    "intermediate_size": 1536,
    "num_hidden_layers": 6,
    "num_attention_heads": 12,
    "vocab_size": 30522,
    "max_position_embeddings": 512,
    "type_vocab_size": 2,
    "hidden_act": "gelu",
    "layer_norm_eps": 1e-12,
    "position_embedding_type": "absolute",
}


def tensors():
    yield "embeddings.word_embeddings.weight", (30522, 384)
    yield "embeddings.position_embeddings.weight", (512, 384)
    yield "embeddings.token_type_embeddings.weight", (2, 384)
    yield "embeddings.LayerNorm.weight", (384,)
    yield "embeddings.LayerNorm.bias", (384,)
    for layer in range(6):
        prefix = "encoder.layer.%d." % layer
        for projection in ("query", "key", "value"):
            yield prefix + "attention.self." + projection + ".weight", (384, 384)
            yield prefix + "attention.self." + projection + ".bias", (384,)
        yield prefix + "attention.output.dense.weight", (384, 384)
        yield prefix + "attention.output.dense.bias", (384,)
        yield prefix + "attention.output.LayerNorm.weight", (384,)
        yield prefix + "attention.output.LayerNorm.bias", (384,)
        yield prefix + "intermediate.dense.weight", (1536, 384)
        yield prefix + "intermediate.dense.bias", (1536,)
        yield prefix + "output.dense.weight", (384, 1536)
        yield prefix + "output.dense.bias", (384,)
        yield prefix + "output.LayerNorm.weight", (384,)
        yield prefix + "output.LayerNorm.bias", (384,)


def convert(model_dir, output, progress=None):
    model_dir, output = Path(model_dir), Path(output)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    for key, expected in CONFIG.items():
        if config.get(key) != expected:
            raise ValueError("unsupported model configuration: " + key)
    pooling = json.loads((model_dir / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
    if (pooling.get("pooling_mode_mean_tokens") is not True
            or pooling.get("pooling_mode_cls_token") is not False
            or pooling.get("pooling_mode_max_tokens") is not False
            or pooling.get("pooling_mode_mean_sqrt_len_tokens") is not False):
        raise ValueError("model must use mean pooling")
    source_path = model_dir / "model.safetensors"
    if source_path.resolve() == output.resolve():
        raise ValueError("output must not overwrite the source model")
    digest = hashlib.sha256()
    with source_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    fd, temporary = tempfile.mkstemp(prefix=".minilm-", dir=output.parent)
    try:
        with os.fdopen(fd, "wb") as target, safe_open(str(source_path), framework="numpy") as source:
            target.write(HEADER.pack(MAGIC, 2, 0, digest.digest(), bytes(16)))
            payload_digest = hashlib.sha256()
            items = list(tensors())
            for index, (name, shape) in enumerate(items, 1):
                tensor = source.get_tensor(name)
                if tensor.shape != shape or tensor.dtype != np.float32:
                    raise ValueError("invalid tensor shape or dtype: " + name)
                if not np.isfinite(tensor).all():
                    raise ValueError("non-finite tensor: " + name)
                data = np.asarray(tensor, dtype="<f4", order="C").tobytes()
                target.write(data)
                payload_digest.update(data)
                if progress is not None:
                    progress(name, index, len(items))
            target.seek(0)
            target.write(HEADER.pack(MAGIC, 2, 0, digest.digest(), payload_digest.digest()[:16]))
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        convert(args.model_dir, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, "minilm converter: %s\n" % error)


if __name__ == "__main__":
    main()
