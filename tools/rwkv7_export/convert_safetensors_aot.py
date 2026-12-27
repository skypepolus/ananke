#!/usr/bin/env python3
"""Validate and export an official RWKV-7 Safetensors checkpoint as RWKV AOT."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import q8_0  # noqa: E402


PAGE = 16384
PRELUDE_SIZE = 64
FORMAT_MAGIC = b"RWKVAOT7"
FORMAT_VERSION = 1
CONVERTER_VERSION = "rwkv7-aot-1"
FP16 = 1
Q8_0 = q8_0.GGML_TYPE_Q8_0
Q8_SUFFIXES = (
    ".attn.receptance.weight",
    ".attn.key.weight",
    ".attn.value.weight",
    ".attn.output.weight",
    ".ffn.key.weight",
    ".ffn.value.weight",
)

CONTRACT = {
    "architectures": ["Rwkv7ForCausalLM"],
    "model_type": "rwkv7",
    "hidden_size": 2048,
    "num_hidden_layers": 24,
    "intermediate_size": 8192,
    "num_heads": 32,
    "head_dim": 64,
    "a_low_rank_dim": 96,
    "decay_low_rank_dim": 96,
    "gate_low_rank_dim": 256,
    "v_low_rank_dim": 64,
    "vocab_size": 65536,
    "bos_token_id": 0,
    "eos_token_id": 0,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
    "norm_bias": True,
    "norm_eps": 1e-5,
    "dtype": "bfloat16",
    "use_cache": True,
    "wkv_implementation": "eager",
    "wkv_state_dtype": "float32",
}


def align(value):
    return (value + PAGE - 1) & -PAGE


def json_file(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error


def validate_config(config, strict=True):
    expected = CONTRACT if strict else config
    if not isinstance(config, dict):
        raise ValueError("RWKV-7 config must be a JSON object")
    if strict:
        for key, value in expected.items():
            if config.get(key) != value:
                raise ValueError(
                    f"unsupported config: {key}={config.get(key)!r}, "
                    f"expected {value!r}"
                )
    for key in (
        "hidden_size", "num_hidden_layers", "intermediate_size", "num_heads",
        "head_dim", "a_low_rank_dim", "decay_low_rank_dim",
        "gate_low_rank_dim", "v_low_rank_dim", "vocab_size",
    ):
        if not isinstance(config.get(key), int) or config[key] <= 0:
            raise ValueError(f"invalid config value for {key}")
    if config["hidden_size"] != config["num_heads"] * config["head_dim"]:
        raise ValueError("hidden_size must equal num_heads * head_dim")


def expected_tensors(config):
    """Return source tensor name -> (AOT name, shape)."""
    hidden = config["hidden_size"]
    layers = config["num_hidden_layers"]
    intermediate = config["intermediate_size"]
    heads = config["num_heads"]
    head_dim = config["head_dim"]
    vocab = config["vocab_size"]
    tensors = {
        "head.weight": ("output.weight", [vocab, hidden]),
        "rwkv7.emb.weight": ("token_embd.weight", [vocab, hidden]),
        "rwkv7.ln_out.bias": ("output_norm.bias", [hidden]),
        "rwkv7.ln_out.weight": ("output_norm.weight", [hidden]),
    }
    common = {
        "att.a0": ("attn.a0", [1, 1, hidden]),
        "att.a1": ("attn.a1", [hidden, config["a_low_rank_dim"]]),
        "att.a2": ("attn.a2", [config["a_low_rank_dim"], hidden]),
        "att.g1": ("attn.g1", [hidden, config["gate_low_rank_dim"]]),
        "att.g2": ("attn.g2", [config["gate_low_rank_dim"], hidden]),
        "att.k_a": ("attn.k_a", [1, 1, hidden]),
        "att.k_k": ("attn.k_k", [1, 1, hidden]),
        "att.key.weight": ("attn.key.weight", [hidden, hidden]),
        "att.ln_x.bias": ("attn.ln_x.bias", [hidden]),
        "att.ln_x.weight": ("attn.ln_x.weight", [hidden]),
        "att.output.weight": ("attn.output.weight", [hidden, hidden]),
        "att.r_k": ("attn.r_k", [heads, head_dim]),
        "att.receptance.weight": ("attn.receptance.weight", [hidden, hidden]),
        "att.v0": ("attn.v0", [1, 1, hidden]),
        "att.v1": ("attn.v1", [hidden, config["v_low_rank_dim"]]),
        "att.v2": ("attn.v2", [config["v_low_rank_dim"], hidden]),
        "att.value.weight": ("attn.value.weight", [hidden, hidden]),
        "att.w0": ("attn.w0", [1, 1, hidden]),
        "att.w1": ("attn.w1", [hidden, config["decay_low_rank_dim"]]),
        "att.w2": ("attn.w2", [config["decay_low_rank_dim"], hidden]),
        "att.x_a": ("attn.x_a", [1, 1, hidden]),
        "att.x_g": ("attn.x_g", [1, 1, hidden]),
        "att.x_k": ("attn.x_k", [1, 1, hidden]),
        "att.x_r": ("attn.x_r", [1, 1, hidden]),
        "att.x_v": ("attn.x_v", [1, 1, hidden]),
        "att.x_w": ("attn.x_w", [1, 1, hidden]),
        "ffn.key.weight": ("ffn.key.weight", [intermediate, hidden]),
        "ffn.value.weight": ("ffn.value.weight", [hidden, intermediate]),
        "ffn.x_k": ("ffn.x_k", [1, 1, hidden]),
        "ln1.bias": ("attn_norm.bias", [hidden]),
        "ln1.weight": ("attn_norm.weight", [hidden]),
        "ln2.bias": ("ffn_norm.bias", [hidden]),
        "ln2.weight": ("ffn_norm.weight", [hidden]),
    }
    for layer in range(layers):
        for suffix, (target, shape) in common.items():
            tensors[f"rwkv7.blocks.{layer}.{suffix}"] = (
                f"blk.{layer}.{target}", shape
            )
        if layer == 0:
            tensors["rwkv7.blocks.0.ln0.bias"] = (
                "blk.0.pre_norm.bias", [hidden]
            )
            tensors["rwkv7.blocks.0.ln0.weight"] = (
                "blk.0.pre_norm.weight", [hidden]
            )
    return tensors


def shard_header(path):
    with path.open("rb") as source:
        raw = source.read(8)
        if len(raw) != 8:
            raise ValueError(f"short Safetensors header in {path}")
        length = struct.unpack("<Q", raw)[0]
        if length == 0 or length > path.stat().st_size - 8:
            raise ValueError(f"invalid Safetensors header length in {path}")
        try:
            header = json.loads(source.read(length))
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid Safetensors JSON in {path}") from error
    return 8 + length, header


def checkpoint_sources(input_dir, provider):
    index_path = input_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json_file(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError("Safetensors index is missing weight_map")
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_name = "model.safetensors"
        shard_names = [shard_name]
        weight_map = None
        shard = input_dir / shard_name
        if provider is None and not shard.exists():
            raise ValueError(f"missing checkpoint file {shard}")
    return shard_names, weight_map


def source_entry(source_name, item, expected, shard_name, path, data_start):
    if source_name not in expected:
        raise ValueError(f"unexpected tensor {source_name}")
    if not isinstance(item, dict) or item.get("dtype") != "BF16":
        dtype = item.get("dtype") if isinstance(item, dict) else None
        raise ValueError(f"unsupported dtype for {source_name}: {dtype!r}")
    wanted_shape = expected[source_name][1]
    if item.get("shape") != wanted_shape:
        raise ValueError(
            f"invalid shape for {source_name}: {item.get('shape')!r}, "
            f"expected {wanted_shape!r}"
        )
    offsets = item.get("data_offsets")
    elements = 1
    for dimension in wanted_shape:
        elements *= dimension
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or offsets[1] - offsets[0] != elements * 2
    ):
        raise ValueError(f"invalid payload offsets for {source_name}")
    return {
        "target": expected[source_name][0],
        "shape": wanted_shape,
        "elements": elements,
        "shard": shard_name,
        "path": path,
        "data_start": data_start,
        "offset": offsets[0],
    }


def source_tensors(input_dir, expected, provider=None):
    shard_names, weight_map = checkpoint_sources(input_dir, provider)
    result = {}
    for shard_name in shard_names:
        shard_entries = source_shard_tensors(
            input_dir, expected, shard_name, weight_map, provider
        )
        duplicates = set(result).intersection(shard_entries)
        if duplicates:
            raise ValueError(f"duplicate tensor {min(duplicates)}")
        result.update(shard_entries)
    missing = sorted(set(expected) - set(result))
    if missing:
        raise ValueError(f"missing tensor {missing[0]}")
    return result


def source_shard_tensors(input_dir, expected, shard_name, weight_map, provider):
    if provider is not None:
        data_start, header = provider.header(shard_name)
        path = None
    else:
        path = input_dir / shard_name
        data_start, header = shard_header(path)
    if not isinstance(header, dict):
        raise ValueError(f"invalid Safetensors header in {shard_name}")
    result = {}
    for source_name, item in header.items():
        if source_name == "__metadata__":
            continue
        if weight_map is not None and weight_map.get(source_name) != shard_name:
            raise ValueError(f"index mismatch for tensor {source_name}")
        result[source_name] = source_entry(
            source_name, item, expected, shard_name, path, data_start
        )
    return result


def write_tensor(sources, destination, entry, chunk_bytes, provider=None):
    path = entry["path"]
    if provider is not None:
        source = provider.open(entry["shard"])
    elif path not in sources:
        source = sources[path] = path.open("rb")
    else:
        source = sources[path]
    try:
        source.seek(entry["data_start"] + entry["offset"])
        remaining = entry["elements"] * 2
        while remaining:
            raw = source.read(min(remaining, chunk_bytes))
            if not raw or len(raw) % 2:
                raise ValueError(f"short payload for {entry['source']}")
            fp32 = (
                np.frombuffer(raw, dtype="<u2").astype("<u4") << 16
            ).view("<f4")
            if entry["type"] == Q8_0:
                destination.write(q8_0.quantize(fp32).tobytes())
            else:
                destination.write(fp32.astype("<f2").tobytes())
            remaining -= len(raw)
    finally:
        if provider is not None:
            source.close()


def validate_fingerprint(source_fingerprint):
    if not source_fingerprint or len(source_fingerprint) != 64:
        raise ValueError("source fingerprint must be a SHA-256 hex digest")
    try:
        int(source_fingerprint, 16)
    except ValueError as error:
        raise ValueError("source fingerprint must be a SHA-256 hex digest") from error


def sorted_entries(tensors, precision):
    entries = []
    for source_name in sorted(tensors, key=lambda name: tensors[name]["target"]):
        entry = dict(tensors[source_name])
        entry["source"] = source_name
        quantized = (
            precision == "q8_0"
            and entry["target"].endswith(Q8_SUFFIXES)
        )
        entry["type"] = Q8_0 if quantized else FP16
        entry["size"] = (
            q8_0.quantized_bytes(entry["elements"])
            if quantized else entry["elements"] * 2
        )
        entries.append(entry)
    return entries


def state_contract(config):
    state = {
        "token_dtype": "float32",
        "token_shape": [config["num_hidden_layers"], 2, config["hidden_size"]],
        "token_bytes": (
            config["num_hidden_layers"] * 2 * config["hidden_size"] * 4
        ),
        "wkv_dtype": config.get("wkv_state_dtype", "float32"),
        "wkv_shape": [
            config["num_hidden_layers"], config["num_heads"],
            config["head_dim"], config["head_dim"],
        ],
        "wkv_bytes": (
            config["num_hidden_layers"] * config["num_heads"]
            * config["head_dim"] * config["head_dim"] * 4
        ),
    }
    if state["wkv_dtype"] != "float32":
        raise ValueError("RWKV-7 WKV state must use float32")
    return state


def model_metadata(config, entries, precision, source_fingerprint, data_offset):
    cursor = data_offset
    table = []
    for entry in entries:
        table.append({
            "name": entry["target"],
            "source_name": entry["source"],
            "type": "q8_0" if entry["type"] == Q8_0 else "fp16",
            "shape": entry["shape"],
            "offset": cursor,
            "size": entry["size"],
        })
        cursor += entry["size"]
    return {
        "architecture": "rwkv7",
        "contract_version": 1,
        "converter_version": CONVERTER_VERSION,
        "model": {
            key: config.get(key)
            for key in (
                "hidden_size", "num_hidden_layers", "intermediate_size",
                "num_heads", "head_dim", "a_low_rank_dim",
                "decay_low_rank_dim", "gate_low_rank_dim", "v_low_rank_dim",
                "vocab_size", "bos_token_id", "eos_token_id", "pad_token_id",
                "norm_eps",
            )
        },
        "precision": precision,
        "source_model_sha256": source_fingerprint.lower(),
        "state": state_contract(config),
        "tensors": table,
    }


def convert(input_dir, output, chunk_mib=64, precision="fp16",
            source_fingerprint=None, provider=None, progress=None, strict=True):
    if precision not in ("fp16", "q8_0"):
        raise ValueError("RWKV-7 supports fp16 and q8_0 conversion")
    if chunk_mib <= 0:
        raise ValueError("chunk-mib must be positive")
    validate_fingerprint(source_fingerprint)
    config = json_file(input_dir / "config.json")
    validate_config(config, strict)
    entries = sorted_entries(
        source_tensors(input_dir, expected_tensors(config), provider),
        precision,
    )
    metadata = model_metadata(
        config, entries, precision, source_fingerprint, PRELUDE_SIZE
    )
    previous_offset = -1
    data_offset = 0
    while data_offset != previous_offset:
        previous_offset = data_offset
        metadata = model_metadata(
            config, entries, precision, source_fingerprint, data_offset
        )
        encoded = json.dumps(
            metadata, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        data_offset = align(PRELUDE_SIZE + len(encoded))
    file_size = data_offset + sum(entry["size"] for entry in entries)
    file_size = align(file_size)

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as destination:
        destination.write(struct.pack(
            "<8sIIQQQQQ8s", FORMAT_MAGIC, FORMAT_VERSION, 0,
            PRELUDE_SIZE, len(encoded), data_offset, file_size,
            len(entries), b"\0" * 8,
        ))
        destination.write(encoded)
        destination.write(b"\0" * (data_offset - destination.tell()))
        sources = {}
        try:
            for index, entry in enumerate(entries, 1):
                write_tensor(
                    sources, destination, entry, chunk_mib * 1024 * 1024,
                    provider,
                )
                if progress is not None:
                    progress(entry["target"], index, len(entries))
        finally:
            for source in sources.values():
                source.close()
        destination.write(b"\0" * (file_size - destination.tell()))
    return len(entries), file_size


def parse_aot_header(path):
    with path.open("rb") as source:
        prelude = source.read(PRELUDE_SIZE)
        if len(prelude) != PRELUDE_SIZE:
            raise ValueError("short RWKV AOT prelude")
        values = struct.unpack("<8sIIQQQQQ8s", prelude)
        if values[0] != FORMAT_MAGIC or values[1] != FORMAT_VERSION:
            raise ValueError("not a supported RWKV AOT file")
        metadata_offset, metadata_size = values[3], values[4]
        source.seek(metadata_offset)
        metadata_raw = source.read(metadata_size)
    try:
        metadata = json.loads(metadata_raw)
    except json.JSONDecodeError as error:
        raise ValueError("invalid RWKV AOT metadata") from error
    return values, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument(
        "--source-fingerprint", required=True,
        help="SHA-256 of the pinned model.safetensors source",
    )
    parser.add_argument(
        "--precision", choices=("fp16", "q8_0"), default="fp16"
    )
    args = parser.parse_args()
    try:
        count, size = convert(
            args.input_dir, args.output, args.chunk_mib, args.precision,
            args.source_fingerprint,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output} ({count} tensors, {size / 1e9:.3f} GB)")


if __name__ == "__main__":
    main()
