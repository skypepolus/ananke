#!/usr/bin/env python3
"""Convert Gemma 4 31B-it text weights from BF16 Safetensors to Moirae AOT.

Text-only export: the vision tower (model.vision_tower.* and
model.embed_vision.*) is skipped, as are any audio tensors.  The checkpoint
ties the embeddings, so there is no separate lm_head: token_embd.weight serves
both roles, and the Q4_K_M policy therefore treats it as the output matrix
(has_output=False, so it is quantized Q6_K rather than Q4_K).

Every layer keeps the Gemma-4-specific tensors the engine needs: four RMSNorms
(input, post-attention, pre-feedforward, post-feedforward), a scalar
layer_scalar, per-head q/k norms, and a v_proj only on sliding-attention
layers.  Full-attention layers reuse the K projection as V (the engine applies
the weightless v-norm).  Norms and layer_scalar stay FP32; projections and the
embedding are written FP16, Q8_0, or Q4_K_M (the latter via moirae_quantize).

AOT header layout matches the other converters: "AOTW", version 1, then
64-byte entries (40-byte name, type, padding, offset, size), tensors sorted by
name and page-aligned.  The target names are read by name by the engine, so
the sorted order does not matter.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError as error:
    raise SystemExit(
        "numpy is required for BF16-to-FP16 conversion; install "
        "tools/qwen_export/requirements.txt first."
    ) from error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen_export"))
import q8_0  # noqa: E402  (same repository, qwen_export directory)
import kquant  # noqa: E402

PAGE_SIZE_BYTES = 16384
HEADER_SIZE = 32
TENSOR_ENTRY_SIZE = 64
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
PRECISIONS = ("fp16", "q8_0", "q8_0-as-fp16", "q4_k_m")
PRECISION = "fp16"

# The 31B-it text configuration.  Anything else needs engine changes and is
# rejected rather than silently mis-converted.
EXPECTED_TEXT_CONFIG = {
    "model_type": "gemma4_text",
    "hidden_size": 5376,
    "intermediate_size": 21504,
    "num_hidden_layers": 60,
    "num_attention_heads": 32,
    "num_key_value_heads": 16,
    "num_global_key_value_heads": 4,
    "head_dim": 256,
    "global_head_dim": 512,
    "vocab_size": 262144,
    "rms_norm_eps": 1e-06,
    "sliding_window": 1024,
    "tie_word_embeddings": True,
    "attention_k_eq_v": True,
    "enable_moe_block": False,
    "num_kv_shared_layers": 0,
    "use_double_wide_mlp": False,
    "hidden_size_per_layer_input": 0,
    "hidden_activation": "gelu_pytorch_tanh",
    "final_logit_softcapping": 30.0,
}
EXPECTED_ROPE = {
    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
    "full_attention": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 1000000.0,
        "rope_type": "proportional",
    },
}
# Tensor names that belong to parts of the checkpoint this converter drops.
SKIPPED_PREFIXES = ("model.vision_tower.", "model.embed_vision.", "model.audio_tower.")


def align_offset(offset: int) -> int:
    return (offset + PAGE_SIZE_BYTES - 1) & ~(PAGE_SIZE_BYTES - 1)


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read JSON from {path}: {error}") from error


def validate_config(config: dict) -> list[str]:
    if config.get("architectures") != ["Gemma4ForConditionalGeneration"]:
        raise ValueError(f"Unsupported architectures: {config.get('architectures')!r}")
    if config.get("model_type") != "gemma4":
        raise ValueError(f"Unsupported model_type: {config.get('model_type')!r}")
    if config.get("tie_word_embeddings") is not True:
        raise ValueError("Gemma 4 31B conversion expects tied word embeddings")
    text = config.get("text_config")
    if not isinstance(text, dict):
        raise ValueError("config.json has no text_config")
    for key, expected in EXPECTED_TEXT_CONFIG.items():
        if text.get(key) != expected:
            raise ValueError(
                f"Unsupported text_config value {key}: expected {expected!r}, "
                f"got {text.get(key)!r}"
            )
    if text.get("rope_parameters") != EXPECTED_ROPE:
        raise ValueError(f"Unsupported rope_parameters: {text.get('rope_parameters')!r}")
    layer_types = text.get("layer_types")
    if (not isinstance(layer_types, list) or len(layer_types) != text["num_hidden_layers"]
            or any(t not in ("sliding_attention", "full_attention") for t in layer_types)):
        raise ValueError("text_config.layer_types must list 60 sliding/full attention types")
    return layer_types


def target_and_shape(source_name: str, layer_types: list[str]):
    """Map a text tensor name to (target name, expected shape, is_matrix)."""
    if source_name == "model.language_model.embed_tokens.weight":
        return "token_embd.weight", [EXPECTED_TEXT_CONFIG["vocab_size"],
                                      EXPECTED_TEXT_CONFIG["hidden_size"]], True
    if source_name == "model.language_model.norm.weight":
        return "output_norm.weight", [EXPECTED_TEXT_CONFIG["hidden_size"]], False

    prefix = "model.language_model.layers."
    if not source_name.startswith(prefix):
        raise ValueError(f"Unsupported tensor name: {source_name}")
    remainder = source_name[len(prefix):]
    layer_text, separator, suffix = remainder.partition(".")
    if not separator or not layer_text.isdecimal():
        raise ValueError(f"Unsupported tensor name: {source_name}")
    layer = int(layer_text)
    if not 0 <= layer < EXPECTED_TEXT_CONFIG["num_hidden_layers"]:
        raise ValueError(f"Layer index out of range: {source_name}")

    hidden = EXPECTED_TEXT_CONFIG["hidden_size"]
    mlp = EXPECTED_TEXT_CONFIG["intermediate_size"]
    heads = EXPECTED_TEXT_CONFIG["num_attention_heads"]
    if layer_types[layer] == "sliding_attention":
        head_dim = EXPECTED_TEXT_CONFIG["head_dim"]
        kv_heads = EXPECTED_TEXT_CONFIG["num_key_value_heads"]
    else:
        head_dim = EXPECTED_TEXT_CONFIG["global_head_dim"]
        kv_heads = EXPECTED_TEXT_CONFIG["num_global_key_value_heads"]
    suffixes = {
        "input_layernorm.weight": ("attn_norm.weight", [hidden], False),
        "post_attention_layernorm.weight": ("post_attn_norm.weight", [hidden], False),
        "pre_feedforward_layernorm.weight": ("pre_ffn_norm.weight", [hidden], False),
        "post_feedforward_layernorm.weight": ("post_ffn_norm.weight", [hidden], False),
        "layer_scalar": ("layer_scalar", [1], False),
        "self_attn.q_proj.weight": ("attn_q.weight", [heads * head_dim, hidden], True),
        "self_attn.k_proj.weight": ("attn_k.weight", [kv_heads * head_dim, hidden], True),
        "self_attn.o_proj.weight": ("attn_output.weight", [hidden, heads * head_dim], True),
        "self_attn.q_norm.weight": ("q_norm.weight", [head_dim], False),
        "self_attn.k_norm.weight": ("k_norm.weight", [head_dim], False),
        "mlp.gate_proj.weight": ("ffn_gate.weight", [mlp, hidden], True),
        "mlp.up_proj.weight": ("ffn_up.weight", [mlp, hidden], True),
        "mlp.down_proj.weight": ("ffn_down.weight", [hidden, mlp], True),
    }
    if suffix not in suffixes:
        # v_proj exists only on sliding layers; anywhere else it is a wrong
        # checkpoint, not a tensor to guess about.
        if suffix == "self_attn.v_proj.weight" and layer_types[layer] == "sliding_attention":
            return f"blk.{layer}.attn_v.weight", [kv_heads * head_dim, hidden], True
        raise ValueError(f"Unsupported tensor name: {source_name}")
    target, shape, matrix = suffixes[suffix]
    return f"blk.{layer}.{target}", shape, matrix


def read_safetensors_header(path: Path) -> dict:
    with path.open("rb") as file:
        raw_size = file.read(8)
        if len(raw_size) != 8:
            raise ValueError(f"{path} has no Safetensors header size")
        header_size = struct.unpack("<Q", raw_size)[0]
        if header_size == 0 or header_size > path.stat().st_size - 8:
            raise ValueError(f"{path} has an invalid Safetensors header size")
        try:
            header = json.loads(file.read(header_size))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} has invalid Safetensors JSON") from error
    if (header.get("__metadata__") or {}).get("format", "pt") != "pt":
        raise ValueError(f"{path} is not a PyTorch Safetensors file")
    return header


def header_data_start(path: Path) -> int:
    with path.open("rb") as file:
        return 8 + struct.unpack("<Q", file.read(8))[0]


def read_layout(input_dir: Path, layer_types: list[str], provider=None) -> list[dict]:
    index = load_json(input_dir / "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("model.safetensors.index.json has no weight_map")

    headers: dict[str, tuple[Path, int | None, dict]] = {}
    layout = []
    for source_name, shard_name in weight_map.items():
        if not isinstance(source_name, str) or not isinstance(shard_name, str):
            raise ValueError("Safetensors weight_map contains a non-string entry")
        if source_name.startswith(SKIPPED_PREFIXES):
            continue  # Vision (and any audio) tensors are out of scope.
        shard_path = input_dir / shard_name
        if shard_name not in headers:
            if provider is not None:
                data_start, header = provider.header(shard_name)
                headers[shard_name] = (shard_path, data_start, header)
            elif not shard_path.is_file():
                raise ValueError(f"Missing indexed shard: {shard_path}")
            else:
                headers[shard_name] = (shard_path, None, read_safetensors_header(shard_path))
        shard_path, data_start, header = headers[shard_name]
        source = header.get(source_name)
        if not isinstance(source, dict):
            raise ValueError(f"{source_name} is absent from {shard_name}")
        if source.get("dtype") != "BF16":
            raise ValueError(f"{source_name} must be BF16, got {source.get('dtype')!r}")
        shape = source.get("shape")
        offsets = source.get("data_offsets")
        if (not isinstance(shape, list) or not all(isinstance(v, int) and v > 0 for v in shape)
                or not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(v, int) for v in offsets)):
            raise ValueError(f"{source_name} has invalid Safetensors metadata")
        target, expected_shape, matrix = target_and_shape(source_name, layer_types)
        if shape != expected_shape:
            raise ValueError(f"{source_name} has shape {shape}, expected {expected_shape}")
        element_count = 1
        for dimension in shape:
            element_count *= dimension
        if offsets[1] - offsets[0] != element_count * 2:
            raise ValueError(f"{source_name} has an inconsistent BF16 byte size")
        layout.append({
            "source_name": source_name,
            "target_name": target,
            "shard_path": shard_path,
            "data_start": data_start,
            "source_offset": offsets[0],
            "source_size": offsets[1] - offsets[0],
            "values": element_count,
            "matrix": matrix,
        })

    targets = [entry["target_name"] for entry in layout]
    if len(targets) != len(set(targets)):
        raise ValueError("Multiple source tensors map to the same Moirae tensor")
    sliding = sum(1 for t in layer_types if t == "sliding_attention")
    full = len(layer_types) - sliding
    expected = 2 + sliding * 14 + full * 13  # v_proj only on sliding layers
    if len(layout) != expected:
        raise ValueError(f"Expected {expected} text tensors, found {len(layout)}")
    return sorted(layout, key=lambda entry: entry["target_name"])


def convert_values(fp32, matrix: bool):
    if not matrix:
        return fp32.astype("<f4")
    if PRECISION in ("fp16", "q4_k_m"):
        return fp32.astype("<f2")
    converted = q8_0.quantize(fp32)
    if PRECISION == "q8_0-as-fp16":
        converted = q8_0.dequantize(converted).astype("<f2")
    return converted


def value_chunks(source, entry: dict, chunk_bytes: int):
    data_start = entry.get("data_start")
    if data_start is None:
        data_start = header_data_start(entry["shard_path"])
    source.seek(data_start + entry["source_offset"])
    remaining = entry["source_size"]
    while remaining:
        raw = source.read(min(remaining, chunk_bytes))
        if len(raw) != min(remaining, chunk_bytes):
            raise ValueError(f"Short read for {entry['source_name']}")
        bf16 = np.frombuffer(raw, dtype="<u2")
        yield (bf16.astype("<u4") << 16).view("<f4")
        remaining -= len(raw)


def write_converted_tensor(source, destination, entry: dict, chunk_bytes: int,
                           quantizer=None) -> None:
    if entry["type"] in (kquant.GGML_TYPE_Q4_K, kquant.GGML_TYPE_Q6_K):
        kquant.write_quantized(
            destination, value_chunks(source, entry, chunk_bytes),
            entry["values"], entry["type"], quantizer)
        return
    for values in value_chunks(source, entry, chunk_bytes):
        destination.write(convert_values(values, entry["matrix"]).tobytes())


def convert(input_dir: Path, output: Path, chunk_bytes: int,
            provider=None, quantizer=None, progress=None) -> None:
    if chunk_bytes <= 0 or chunk_bytes % (2 * q8_0.BLOCK_VALUES):
        raise ValueError("chunk size must be a positive multiple of 64 bytes")
    layer_types = validate_config(load_json(input_dir / "config.json"))
    layout = read_layout(input_dir, layer_types, provider)
    if PRECISION == "q4_k_m" and not quantizer:
        raise ValueError("q4_k_m conversion needs moirae_quantize")

    current_offset = align_offset(HEADER_SIZE + len(layout) * TENSOR_ENTRY_SIZE)
    for entry in layout:
        entry["offset"] = current_offset
        if not entry["matrix"]:
            entry["type"] = GGML_TYPE_F32
            entry["target_size"] = entry["values"] * 4
        elif PRECISION == "q8_0":
            entry["type"] = q8_0.GGML_TYPE_Q8_0
            entry["target_size"] = q8_0.quantized_bytes(entry["values"])
        elif PRECISION == "q4_k_m":
            # has_output=False: the tied embedding doubles as lm_head.
            entry["type"] = kquant.tensor_type(
                entry["target_name"], entry["values"],
                EXPECTED_TEXT_CONFIG["num_hidden_layers"], False)
            entry["target_size"] = kquant.stored_bytes(entry["type"], entry["values"])
        else:
            entry["type"] = GGML_TYPE_F16
            entry["target_size"] = entry["values"] * 2
        current_offset = align_offset(current_offset + entry["target_size"])

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb", buffering=0) as destination:
        destination.write(struct.pack("<4sIIIQQ", b"AOTW", 1, len(layout), 0, current_offset, 0))
        for entry in layout:
            name = entry["target_name"].encode("ascii")
            if len(name) >= 40:
                raise ValueError(f"Moirae tensor name is too long: {entry['target_name']}")
            destination.write(struct.pack(
                "<40sIIQQ",
                name.ljust(40, b"\0"),
                entry["type"],
                0,
                entry["offset"],
                entry["target_size"],
            ))

        current_position = destination.tell()
        sources = {}
        try:
            for index, entry in enumerate(layout, 1):
                padding = entry["offset"] - current_position
                destination.write(b"\0" * padding)
                if provider is not None:
                    source = provider.open(entry["shard_path"].name)
                    try:
                        write_converted_tensor(
                            source, destination, entry, chunk_bytes, quantizer)
                    finally:
                        source.close()
                else:
                    source = sources.get(entry["shard_path"])
                    if source is None:
                        source = entry["shard_path"].open("rb")
                        sources[entry["shard_path"]] = source
                    write_converted_tensor(source, destination, entry, chunk_bytes, quantizer)
                current_position = destination.tell()
                if progress is not None:
                    progress(entry["target_name"], index, len(layout))
            destination.write(b"\0" * (current_offset - current_position))
        finally:
            for source in sources.values():
                source.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", required=True, type=Path,
                        help="directory holding config.json and the safetensors shards")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--chunk-mib", type=int, default=64)
    parser.add_argument("--precision", choices=PRECISIONS, default="fp16",
                        help="matrix format; q8_0-as-fp16 writes the Q8_0 values as FP16 "
                             "for testing")
    parser.add_argument("--quantizer", type=Path,
                        help="moirae_quantize, required for direct q4_k_m conversion")
    args = parser.parse_args()
    global PRECISION
    PRECISION = args.precision
    try:
        convert(args.input_dir, args.output, args.chunk_mib * 1024 * 1024,
                quantizer=args.quantizer)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Conversion failed: {error}") from error
    print(f"Export completed: {args.output}")


if __name__ == "__main__":
    main()